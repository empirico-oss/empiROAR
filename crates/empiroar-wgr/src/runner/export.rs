//! Partitioned LOCO offset export.
//!
//! Writes one Hive partition per sample set, phenotype, and chromosome,
//! then folds failed and gated phenotypes into the cohort export record.

use super::gates::{gated_phenotype_result, quantitative_floor_result};
use super::schema::{wgr_partitioned_schema, wgr_write_options};
use crate::entities::*;
use crate::traits::*;
use arrow::array::{Float64Array, StringArray};
use arrow::record_batch::RecordBatch;
use empiroar_storage::partition_columns;
use log::{debug, info};
use std::collections::HashMap;
use std::sync::Arc;
use uuid::Uuid;

use super::DefaultWgrRunner;

impl LocoExporter for DefaultWgrRunner {
    #[cfg_attr(
    feature = "otel",
    tracing::instrument(
        skip_all,
        fields(sample_set_id = %sample_set_id, root_dir = %root_dir),
        name = "wgr.export_partitioned_loco_offsets"
    )
)]
    fn export_partitioned_loco_offsets_with(
        &self,
        loco_offsets: &LocoOffsets,
        sample_set_id: &str,
        root_dir: &str,
        config: &WgrConfig,
        timing: &WgrTiming,
        storage: &dyn empiroar_storage::StorageBackend,
        failed_phenotypes: &[WgrFailedPhenotype],
        per_phenotype_convergence: &HashMap<String, L1ConvergenceMetadata>,
        export_context: &WgrExportContext,
        options: &LocoExportOptions,
    ) -> Result<CohortExportRecord, WgrError> {
        info!(
            "Exporting partitioned LOCO offsets for sample_set_id={}",
            sample_set_id
        );
        info!("   Root directory: {}", root_dir);

        // Declared once for every partition written below: the in-file schema,
        // the partition columns, and the encoding policy.
        let table = wgr_partitioned_schema();
        let write_options = wgr_write_options();

        // Canonical chrom gate at the write boundary (mirrors the GWAS preflight
        // choke point). See `validate_loco_offsets_canonical`.
        Self::validate_loco_offsets_canonical(loco_offsets)?;

        let n_samples = self.master_sample_ids.len();
        let resolved_run_id = config.annotations.resolve_run_id().to_string();

        // Use precomputed covariate info (Tell-Don't-Ask: no repo call during export)
        let (actual_covariate_list, n_covariates, dropped_covariates) = &self.covariate_validation;

        let inputs = WgrInputs {
            genotype_file_path: config.genotype_file_path.clone(),
            phenotype_file_path: config.phenotype_file_path.clone(),
            covariate_file_path: config.covariate_file_path.clone(),
            output_path: root_dir.to_string(),
            // The orchestrator merges every cohort's entry onto the run inputs.
            variant_list_sources: Vec::new(),
        };
        let variant_list_source = options.variant_list_source.clone();

        let parameters = WgrParameters {
            cv_folds: config.cv_folds,
            variants_per_block: config.variants_per_block,
            // The selected effective count, verbatim: the
            // facade mapping resolved `runtime.threads` into a non-optional
            // count, so the run metadata records exactly what the run used —
            // no `num_cpus` re-default here that could disagree with the
            // budget that sized the pool.
            num_threads: config.num_threads,
            n_covariates: *n_covariates,
            write_mode: config.write_mode.to_string(),
            covariate_list: actual_covariate_list.clone(),
            gram_strategy: Some(format!("{:?}", config.gram_strategy)),
            emit_fold_assignments: if config.emit_fold_assignments {
                Some(true)
            } else {
                None
            },
            allow_missing_covariates: config.allow_missing_covariates,
            min_case_count: config.case_count_gate.min_cases,
            min_case_count_overrides: if config.case_count_gate.case_overrides.is_empty() {
                None
            } else {
                Some(
                    config
                        .case_count_gate
                        .case_overrides
                        .iter()
                        .map(|(id, value)| (id.clone(), *value))
                        .collect(),
                )
            },
            min_control_count: config.case_count_gate.min_controls,
            min_qt_samples: config.quantitative_sample_floor.get(),
            min_control_count_overrides: if config.case_count_gate.control_overrides.is_empty() {
                None
            } else {
                Some(
                    config
                        .case_count_gate
                        .control_overrides
                        .iter()
                        .map(|(id, value)| (id.clone(), *value))
                        .collect(),
                )
            },
        };
        let dropped_covariates = dropped_covariates.clone();

        // Collect per-phenotype results
        let mut phenotype_results = Vec::new();
        let mut processed_phenotype_ids = Vec::new();

        // Process each phenotype sequentially
        for (phenotype_id, chromosome_offsets) in &loco_offsets.predictions {
            empiroar_core::cancel::check_cancelled()?;
            info!("   Processing phenotype: {}", phenotype_id);
            let trait_type = loco_offsets.trait_type(phenotype_id).as_str();

            // Sort chromosomes in natural order and collect as Vec
            let mut sorted_chromosomes: Vec<String> = chromosome_offsets.keys().cloned().collect();
            sorted_chromosomes.sort_by(|a, b| {
                empiroar_core::chromosome::sort_key(a).cmp(&empiroar_core::chromosome::sort_key(b))
            });

            // Use IndexMap to maintain insertion order (which will be our sorted order)
            let mut offsets_rel_paths = indexmap::IndexMap::new();

            // Process each chromosome in sorted order
            for chromosome in sorted_chromosomes {
                empiroar_core::cancel::check_cancelled()?;
                let offsets = &chromosome_offsets[&chromosome];

                // Partition values in emit order. The shared writer builds the
                // segments (so the null-sentinel and charset rules stay
                // consistent with every other write site); `partition_rel_path`
                // is computed here only because run metadata records it.
                // `chrom` is canonical-validated up front (see the gate at the
                // top of this method), so propagate any residual charset error
                // rather than panicking.
                let partition_values = [
                    (partition_columns::SAMPLE_SET_ID, Some(sample_set_id)),
                    (partition_columns::CHROM, Some(chromosome.as_str())),
                    (partition_columns::PHENOTYPE_ID, Some(phenotype_id.as_str())),
                ];
                let partition_rel_path = table
                    .partition_path(&partition_values)
                    .map_err(|e| WgrError::IoError(e.to_string()))?;

                // Generate unique filename. UUID rather than a part index
                // because incremental multi-run appends must not collide.
                let filename = format!("offsets-{}.parquet", Uuid::new_v4());

                // Collect data for this chromosome-phenotype pair. sample_set_id,
                // phenotype_id, and chrom are not accumulated here because they
                // are encoded in the partitioned directory path (built above)
                // and are stripped from the physical file body.
                let mut sample_ids_vec = Vec::new();
                let mut loco_values_vec = Vec::new();

                for (sample_idx, &offset_value) in offsets.iter().enumerate() {
                    // Skip samples with NaN offsets (missing for this phenotype
                    // in the union intersection). This ensures the output row count
                    // matches an independent per-phenotype run.
                    if sample_idx < n_samples && offset_value.is_finite() {
                        sample_ids_vec.push(self.master_sample_ids[sample_idx].clone());
                        loco_values_vec.push(offset_value);
                    }
                }

                // Create Arrow arrays for the physical (in-file) columns only;
                // the partition columns are reconstructed by readers from the
                // directory path.
                let trait_type_array = Arc::new(StringArray::from_iter_values(
                    std::iter::repeat_n(trait_type, sample_ids_vec.len()),
                ));
                let sample_id_array = Arc::new(StringArray::from(sample_ids_vec));
                let loco_value_array = Arc::new(Float64Array::from(loco_values_vec));
                let record_batch = RecordBatch::try_new(
                    table.physical().clone(),
                    vec![sample_id_array, loco_value_array, trait_type_array],
                )
                .map_err(|e| {
                    WgrError::ComputationError(format!("Failed to create record batch: {}", e))
                })?;

                let outcome = empiroar_parquet::write_parquet_table(
                    storage,
                    empiroar_parquet::TableWrite {
                        root: root_dir,
                        subdir: None,
                        partition: &partition_values,
                        file_name: &filename,
                        write_mode: config.write_mode,
                    },
                    &table,
                    std::slice::from_ref(&record_batch),
                    &write_options,
                )
                .map_err(|e| WgrError::IoError(e.to_string()))?;

                let empiroar_parquet::WriteOutcome::Written { path, rows, .. } = outcome else {
                    // append-skip-existing against a populated partition.
                    debug!(
                        "Skipping existing partition (append-skip-existing mode): {}",
                        partition_rel_path
                    );
                    continue;
                };
                info!("     Wrote {} records to {}", rows, path);

                // Track relative path for metadata
                let offsets_rel_path = format!("{}/{}", partition_rel_path, filename);
                offsets_rel_paths.insert(chromosome.clone(), offsets_rel_path);
            }

            // Look up per-phenotype counts from export context
            let pheno_counts = export_context.per_phenotype_counts.get(phenotype_id);
            let n_non_null_samples = pheno_counts.map(|c| c.non_null_count).unwrap_or(n_samples);
            let pheno_n_cases = pheno_counts.and_then(|c| c.n_cases);
            let pheno_n_controls = pheno_counts.and_then(|c| c.n_controls);

            let missingness_rate = Some(1.0 - n_non_null_samples as f64 / n_samples as f64);
            let (valid_per_fold, missing_per_fold) = timing
                .per_phenotype_fold_info
                .get(phenotype_id)
                .cloned()
                .unwrap_or_default();

            let n_missing_samples = n_samples - n_non_null_samples;
            let convergence = per_phenotype_convergence.get(phenotype_id).cloned();
            let status = match convergence.as_ref() {
                Some(c) if c.has_partial_convergence() => WgrPhenotypeRunStatus::OkWithCaveat,
                _ => WgrPhenotypeRunStatus::Ok,
            };
            phenotype_results.push(WgrPhenotypeResult {
                phenotype_id: phenotype_id.clone(),
                status,
                n_non_null_samples,
                n_cases: pheno_n_cases,
                n_controls: pheno_n_controls,
                offsets_rel_paths,
                level0_cache_rel_paths: None,
                cpu_time_level_0_seconds: timing
                    .per_phenotype_cpu_time_level0_seconds
                    .get(phenotype_id)
                    .copied(),
                cpu_time_gram_matrix_seconds: timing
                    .per_phenotype_cpu_time_gram_matrix_seconds
                    .get(phenotype_id)
                    .copied(),
                cpu_time_preprocess_seconds: timing
                    .per_phenotype_cpu_time_preprocess_seconds
                    .get(phenotype_id)
                    .copied(),
                duration_level_1_seconds: timing
                    .per_phenotype_level1_seconds
                    .get(phenotype_id)
                    .copied(),
                error_message: None,
                error_stage: None,
                missingness_rate,
                valid_per_fold,
                missing_per_fold,
                dimensions: Some(PhenotypeDimensions {
                    n_valid_samples: n_non_null_samples,
                    n_missing_samples,
                    projection_xt_shape: [*n_covariates, n_non_null_samples],
                }),
                convergence,
            });
            processed_phenotype_ids.push(phenotype_id.clone());
        }

        // Append results for failed phenotypes. Keep `failed_phenotypes`
        // intact so we can fold it into the WgrErrorSummary below.
        for fp in failed_phenotypes {
            phenotype_results.push(WgrPhenotypeResult {
                phenotype_id: fp.phenotype_id.clone(),
                status: WgrPhenotypeRunStatus::Failed,
                n_non_null_samples: 0,
                n_cases: None,
                n_controls: None,
                offsets_rel_paths: indexmap::IndexMap::new(),
                level0_cache_rel_paths: None,
                cpu_time_level_0_seconds: None,
                cpu_time_gram_matrix_seconds: None,
                cpu_time_preprocess_seconds: None,
                duration_level_1_seconds: None,
                error_message: Some(fp.error_message()),
                error_stage: Some(fp.stage.serde_name().to_string()),
                missingness_rate: None,
                valid_per_fold: Vec::new(),
                missing_per_fold: Vec::new(),
                dimensions: None,
                convergence: None,
            });
        }

        for gated in &options.gated_phenotypes {
            let n_non_null = export_context
                .per_phenotype_counts
                .get(&gated.phenotype_id)
                .map(|counts| counts.non_null_count)
                .unwrap_or(0);
            phenotype_results.push(gated_phenotype_result(gated, n_non_null));
        }
        for skipped in &options.quantitative_floor_skips {
            phenotype_results.push(quantitative_floor_result(skipped));
        }

        // Write fold assignments TSV if any phenotype captured folds.
        let fold_assignments_rel_path = crate::fold_io::write_fold_assignments_tsv(
            storage,
            root_dir,
            &resolved_run_id,
            sample_set_id,
            &timing.per_phenotype_fold_sample_ids,
        )?;
        if let Some(ref rel_path) = fold_assignments_rel_path {
            info!(
                "     Wrote fold assignments to {}",
                storage.join_path(root_dir, rel_path)
            );
        }

        let is_shared = config.gram_strategy == GramStrategy::SharedCorrected;
        let level0_dimensions =
            crate::metadata::build_level0_dimensions(config, timing, n_samples, *n_covariates);

        let error_summary = crate::metadata::build_wgr_error_summary(
            sample_set_id,
            failed_phenotypes,
            &phenotype_results,
            &options.gated_phenotypes,
            &options.quantitative_floor_skips,
        );

        let sample_set_inputs = crate::metadata::WgrSampleSetInputs {
            sample_set_id: sample_set_id.to_string(),
            sample_count: export_context.genotype_file_sample_count,
            intersected_sample_count: n_samples,
            phenotype_sample_counts: export_context.sample_set_phenotype_counts.clone(),
            output_partition_root: root_dir.to_string(),
            sample_set_source_path: options.sample_set_source_path.clone(),
            fold_assignments_rel_path,
            phenotype_results,
            variant_qc: options.variant_qc.clone(),
            covariate_missingness: export_context.covariate_missingness.clone(),
        };

        let timing_summary = crate::metadata::WgrTimingSummary {
            data_loading_seconds: Some(timing.data_loading_time_seconds),
            duration_level_0_seconds: Some(timing.duration_level_0_seconds),
            duration_level_1_seconds: Some(timing.duration_level_1_seconds),
            level0_block_duration_seconds_min: Some(timing.level0_block_duration_seconds_min),
            level0_block_duration_seconds_max: Some(timing.level0_block_duration_seconds_max),
            level0_block_duration_seconds_avg: Some(timing.level0_block_duration_seconds_avg),
            shared_preprocess_time_seconds: if is_shared {
                Some(timing.shared_preprocess_time_seconds)
            } else {
                None
            },
            shared_gram_time_seconds: if is_shared {
                Some(timing.shared_gram_time_seconds)
            } else {
                None
            },
        };
        info!("Partitioned LOCO offset export complete");
        Ok(CohortExportRecord {
            sample_set: sample_set_inputs,
            timing: timing_summary,
            dimensions: level0_dimensions,
            reporting: crate::metadata::WgrReporting {
                dropped_covariates,
                error_summary,
            },
            parameters,
            inputs,
            phenotype_ids_processed: processed_phenotype_ids,
            variant_list_source,
        })
    }
}
