//! Level 0 genotype scan, block ridge, and variant planning.
//!
//! Owns the block loop, the pooled matrix conversion, and the planning pass
//! that scales the lambda grid. Level 1 orchestration calls these methods
//! and does not re-enter the scan.

use super::level0_spill::{
    cap_low_mem_malloc_arenas, level0_block_from_owned_ridge, level0_decode_scope,
    level0_spill_run_dir, map_prefetched_blocks, parquet_genotype_coding,
    parquet_genotype_repository, remap_bitmap, resolved_wgr_level0_prefetch_depth, spill_file_path,
    LowMemLevel0, PrefetchedLevel0Block,
};
use super::matrix_pool::matrix_bytes;
use crate::entities::*;
use crate::level0_spill::Level0SpillWriter;
use crate::loco_generator::{
    CompactPredictionBlock, Level0BlockResult, LocoGenerator, PhenotypeFoldMetadata,
    PhenotypeValidSamples, SharedCVFoldAssignment,
};
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{fill_matrix_columns_for_dataset, DatasetGenotypeCoding};
use empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use empiroar_runtime::allocator::release_freed_pages;
use log::info;
use ndarray::{Array1, Array2};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use super::DefaultWgrRunner;

/// One planning block after the cohort filter and the called-monomorphic rule.
struct PlanningClassification {
    screen: crate::cohort::VariantScreen,
    /// Ids the selection plan decoded. Empty when a cohort filter owns the
    /// kept set: the screen already named those survivors.
    planned_ids: Vec<String>,
    called_monomorphic: std::collections::HashSet<String>,
}

impl PlanningClassification {
    fn merge(mut self, other: Self) -> Self {
        self.screen = self.screen.merge(other.screen);
        self.planned_ids.extend(other.planned_ids);
        self.called_monomorphic.extend(other.called_monomorphic);
        self
    }
}

impl Default for PlanningClassification {
    fn default() -> Self {
        Self {
            screen: crate::cohort::VariantScreen::default(),
            planned_ids: Vec::new(),
            called_monomorphic: std::collections::HashSet::new(),
        }
    }
}

/// Apply the cohort filter, when there is one, and name called-monomorphic
/// sites on the same decoded rows.
///
/// The filter skips a row its allowlist does not contain, so a constant site
/// outside that list is not named here either. `fit_scope` is the fitted
/// sample set in master-index space, the same bitmap the block decode uses.
/// The variance rule reads dosages inside that set: a site that varies only
/// in a dropped sample is constant on the rows the ridge sees. An unfiltered
/// scan names every id so a drop can build the survivor set, then discards
/// those names when nothing is dropped. A row whose orientation cannot be
/// decoded is left for the fit rather than dropped as monomorphic.
fn classify_planned_variants(
    filter: Option<&crate::cohort::CohortVariantFilter>,
    ctx: empiroar_variant_ops::VariantQcGenotypeContext,
    variants: &[ETXRoaringGenotype],
    scratch: &mut ETXRoaringGenotype,
    fit_scope: &croaring::Bitmap,
) -> PlanningClassification {
    let mut classified = PlanningClassification::default();
    // QC counts the genotype sample set, which can be a superset of the
    // fitted ids. The complement stays the panel. The monomorphic rule below
    // is the only consumer of `fit_scope`.
    if let Some(filter) = filter {
        classified.screen = filter.screen(ctx, variants, scratch);
    }
    for variant in variants {
        if filter.is_some_and(|filter| !filter.admits_variant_id(&variant.variant_id)) {
            continue;
        }
        if filter.is_none() {
            classified.planned_ids.push(variant.variant_id.clone());
        }
        let genotype = match ctx
            .coding
            .alt_coded_for_analysis_within(variant, fit_scope, scratch)
        {
            Ok(view) => view.genotype(),
            Err(_) => continue,
        };
        if called_dosages_have_zero_variance_in_scope(
            &genotype.hets,
            &genotype.encoded_homs,
            &genotype.missings,
            fit_scope,
        ) {
            classified
                .called_monomorphic
                .insert(variant.variant_id.clone());
        }
    }
    classified
}

/// Called-dosage variance inside `fit_scope`.
///
/// REGENIE step 1 refuses a site whose called dosages have zero variance.
/// Empiroar excludes that site from Level 0 instead of aborting. An
/// all-missing fitted set is not this drop. A site that is constant only
/// after mean imputation, while the called dosages vary, stays.
///
/// Counts use bitmap cardinality. The zero-variance comparison is
/// [`called_sum_of_squares_is_zero_variance`].
fn called_dosages_have_zero_variance_in_scope(
    hets: &croaring::Bitmap,
    encoded_homs: &croaring::Bitmap,
    missing: &croaring::Bitmap,
    fit_scope: &croaring::Bitmap,
) -> bool {
    let n_fit = fit_scope.cardinality() as usize;
    if n_fit == 0 {
        return false;
    }
    let n_missing = missing.and_cardinality(fit_scope) as usize;
    let n_called = n_fit.saturating_sub(n_missing);
    // A carrier that is also missing is not called. Subtract that overlap
    // from the fitted-set intersection instead of cloning each class or
    // walking every fitted sample.
    let mut missing_in_fit = missing.clone();
    missing_in_fit.and_inplace(fit_scope);
    let mut sum = 0u64;
    let mut ssq = 0u64;
    let mut add = |bitmap: &croaring::Bitmap, dosage: u64| {
        let n = bitmap
            .and_cardinality(fit_scope)
            .saturating_sub(bitmap.and_cardinality(&missing_in_fit));
        sum += dosage * n;
        ssq += dosage * dosage * n;
    };
    add(hets, 1);
    add(encoded_homs, 2);
    crate::loco_generator::called_sum_of_squares_is_zero_variance(n_called, sum, ssq)
}

/// Carriers the Level 0 ridge drop and the matrix fill both read.
///
/// The genotype is alt-coded on `decode_scope`, then reindexed into the
/// fitted sample order. Orientation flags are cleared so densify fills those
/// bitmaps directly. Leaving the flip set would complement the row again
/// against the fitted length, and a dropped sample's hom-alt class would
/// land on a kept row.
struct PreparedLevel0Variant {
    genotype: ETXRoaringGenotype,
    missing: croaring::Bitmap,
}

fn prepare_level0_variant(
    variant: ETXRoaringGenotype,
    genotype_coding: DatasetGenotypeCoding,
    decode_scope: &croaring::Bitmap,
    sample_filter: &empiroar_genotype_io::genetic_entity_repo::CachedSampleFilter,
) -> Result<PreparedLevel0Variant, WgrError> {
    let mut genotype = genotype_coding
        .into_alt_coded_for_analysis_within(variant, decode_scope)
        .map_err(WgrError::GenotypeCodingMismatch)?
        .into_genotype();
    genotype.set_encoded_allele_is_alt(true);
    genotype.set_encoded_allele_flip(false);
    let missing = remap_bitmap(&genotype.missings, sample_filter);
    sample_filter.apply_to_genotype(&mut genotype);
    Ok(PreparedLevel0Variant { genotype, missing })
}

/// Which of the dataset's variants enter Level 0.
pub(super) enum Level0Selection<'a> {
    All,
    Survivors(&'a std::collections::HashSet<String>),
    Plan(&'a VariantSelectionPlan),
}

impl DefaultWgrRunner {
    pub(crate) fn build_fold_assignment(
        &self,
        n_samples: usize,
    ) -> Result<SharedCVFoldAssignment, WgrError> {
        SharedCVFoldAssignment::new(n_samples, 5)
    }

    /// Process all phenotypes across all blocks in a single pass, sharing genotype I/O
    /// across phenotypes. Dispatches to the appropriate gram computation strategy:
    /// - `Independent`: per-phenotype preprocessing and gram matrix (exact).
    /// - `SharedCorrected`: shared gram with per-phenotype analytical corrections.
    ///
    /// Returns results keyed by phenotype ID.
    pub(crate) fn stream_and_process_level0_blocks_all_phenotypes(
        &self,
        sample_set_id: &str,
        block_size: usize,
        preprocessed_phenotypes: &[(
            &str,
            Arc<Array1<f64>>,
            Arc<crate::preprocessing::PrecomputedProjectionMatrix>,
            Arc<PhenotypeValidSamples>,
        )],
        total_variants: usize,
        gram_strategy: GramStrategy,
        shared_projection: Option<Arc<crate::preprocessing::PrecomputedProjectionMatrix>>,
        prefetch_depth: usize,
        num_threads: usize,
    ) -> Result<HashMap<String, Vec<Level0BlockResult>>, WgrError> {
        info!(
            "Starting multi-phenotype Level 0 block processing (block_size={}, phenotypes={}, gram_strategy={:?})",
            block_size,
            preprocessed_phenotypes.len(),
            gram_strategy
        );
        #[cfg(not(feature = "otel"))]
        let _ = sample_set_id;

        let genotype_repo = self.genotype_repository.as_ref().ok_or_else(|| {
            WgrError::InvalidInput("No genotype repository configured".to_string())
        })?;

        let master_sample_ids = Arc::new(self.master_sample_ids.clone());
        let n_samples = self.master_sample_ids.len();
        let decode_scope = level0_decode_scope(genotype_repo.as_ref(), &self.master_sample_ids)?;

        // An empty plan is omitted so an unfiltered run plans exactly as
        // before. A filtered cohort plans against its survivor ids, counting
        // `block_size` in survivors so each block holds the same variants a
        // panel physically reduced to those survivors would. Called-monomorphic
        // sites are already off this plan.
        let fit_plan = self.level0_fit_selection_plan();
        let mut request = BlockPlanRequest::new(block_size)
            .with_decode_scope(&decode_scope)
            .count_selected_variants(true);
        if let Some(plan) = fit_plan.as_ref() {
            request = request.with_selection_plan(plan);
        }
        let decode_io_at_start = DecodeIoSnapshot::capture();
        let block_metadata = genotype_repo
            .plan_blocks(&request)
            .map_err(|e| WgrError::InvalidInput(format!("Failed to get block metadata: {}", e)))?;
        let genotype_coding = parquet_genotype_coding(genotype_repo.as_ref())?;
        let sample_filter = parquet_genotype_repository(genotype_repo.as_ref())?
            .build_sample_filter(&self.master_sample_ids);

        let num_blocks = block_metadata.len();
        info!(
            "{} blocks to process for {} phenotypes",
            num_blocks,
            preprocessed_phenotypes.len()
        );

        let lambda_grid = Arc::new(LocoGenerator::generate_regenie_lambda_grid_l0_static(
            total_variants,
        ));

        // Common phenotype data (needed by both strategies).
        let pheno_arcs: Vec<(
            String,
            Arc<Array1<f64>>,
            Arc<crate::preprocessing::PrecomputedProjectionMatrix>,
            Arc<PhenotypeValidSamples>,
        )> = preprocessed_phenotypes
            .iter()
            .map(|(id, arc, proj, vs)| {
                (
                    id.to_string(),
                    Arc::clone(arc),
                    Arc::clone(proj),
                    Arc::clone(vs),
                )
            })
            .collect();

        // Fold assignment + per-phenotype fold metadata.
        // When loaded per-phenotype folds are present, build fold metadata from
        // them (direct_fold_grams = true). Otherwise, SharedCorrected uses
        // union-level folds; Independent uses no shared fold metadata.
        let (fold_assignment, fold_metadata_owned): (
            Option<Arc<SharedCVFoldAssignment>>,
            Vec<Arc<PhenotypeFoldMetadata>>,
        ) = if let Some(ref loaded_folds) = self.loaded_per_phenotype_folds {
            let fa = Arc::new(self.build_fold_assignment(n_samples)?);
            let fm: Vec<Arc<PhenotypeFoldMetadata>> = preprocessed_phenotypes
                .iter()
                .map(|(id, _, _, vs)| {
                    let meta = match loaded_folds.get(*id) {
                        Some(loaded) => PhenotypeFoldMetadata::from_loaded_fold_data(
                            id,
                            &loaded.valid_indices_per_fold,
                            &loaded.cv_sizes,
                            vs,
                            n_samples,
                        )?,
                        None => PhenotypeFoldMetadata::new(vs, &fa),
                    };
                    Ok::<_, WgrError>(Arc::new(meta))
                })
                .collect::<Result<Vec<_>, _>>()?;
            (Some(fa), fm)
        } else if gram_strategy == GramStrategy::SharedCorrected {
            let fa = Arc::new(self.build_fold_assignment(n_samples)?);
            let fm: Vec<Arc<PhenotypeFoldMetadata>> = preprocessed_phenotypes
                .iter()
                .map(|(_, _, _, vs)| Arc::new(PhenotypeFoldMetadata::new(vs, &fa)))
                .collect();
            (Some(fa), fm)
        } else {
            (None, Vec::new())
        };

        let shared_proj_arc = shared_projection;

        use rayon::prelude::*;
        #[cfg(feature = "otel")]
        let gram_strategy_label = match gram_strategy {
            GramStrategy::Independent => "independent",
            GramStrategy::SharedCorrected => "shared_corrected",
        };

        let parallel_start = Instant::now();

        let run_block = |block_index: usize,
                         global_start_snp: usize,
                         global_end_snp: usize,
                         block_variants: Vec<ETXRoaringGenotype>|
         -> Result<Vec<(String, Level0BlockResult)>, WgrError> {
            empiroar_core::cancel::check_cancelled()?;
            let block_total_start = Instant::now();

            if block_variants.is_empty() {
                return Err(WgrError::InvalidInput(format!(
                    "Empty block {}",
                    block_index
                )));
            }

            let pheno_refs: Vec<(
                &str,
                &Arc<Array1<f64>>,
                &crate::preprocessing::PrecomputedProjectionMatrix,
                &PhenotypeValidSamples,
            )> = pheno_arcs
                .iter()
                .map(|(id, arc, proj, vs)| (id.as_str(), arc, proj.as_ref(), vs.as_ref()))
                .collect();

            let compute_start = Instant::now();
            let block_results = Self::process_single_block_level0_multi_phenotype_static(
                block_index,
                block_variants,
                &master_sample_ids,
                &pheno_refs,
                global_start_snp,
                global_end_snp,
                &lambda_grid,
                gram_strategy,
                shared_proj_arc.as_deref(),
                fold_assignment.as_deref(),
                &fold_metadata_owned,
                genotype_coding,
                &decode_scope,
                &sample_filter,
            )?;
            let compute_seconds = compute_start.elapsed().as_secs_f64();
            let block_total_seconds = block_total_start.elapsed().as_secs_f64();
            #[cfg(not(feature = "otel"))]
            let _ = (compute_seconds, block_total_seconds);

            #[cfg(feature = "otel")]
            {
                empiroar_runtime::telemetry::record_wgr_level0_block_duration(
                    sample_set_id,
                    gram_strategy_label,
                    "compute_total",
                    compute_seconds,
                );
                empiroar_runtime::telemetry::record_wgr_level0_block_duration(
                    sample_set_id,
                    gram_strategy_label,
                    "block_total",
                    block_total_seconds,
                );
            }

            Ok(block_results)
        };

        // Depth 0/1: the par_iter schedule. Depth >= 2: bounded decode-ahead
        // producer feeding parallel Level 0 compute.
        let all_block_results: Vec<Vec<(String, Level0BlockResult)>> =
            match resolved_wgr_level0_prefetch_depth(prefetch_depth, num_threads) {
                None => block_metadata
                    .par_iter()
                    .map(
                        |block| -> Result<Vec<(String, Level0BlockResult)>, WgrError> {
                            let block_variants =
                                ParquetGenotypeRepository::process_block_from_metadata(block)
                                    .map_err(|e| {
                                        WgrError::InvalidInput(format!(
                                            "Failed to load block {}: {}",
                                            block.block_index, e
                                        ))
                                    })?;
                            run_block(
                                block.block_index,
                                block.global_start_snp,
                                block.global_end_snp,
                                block_variants,
                            )
                        },
                    )
                    .collect::<Result<Vec<_>, _>>()?,
                Some(depth) => map_prefetched_blocks(
                    block_metadata,
                    depth,
                    num_threads,
                    |block| {
                        let block_index = block.block_index;
                        let global_start_snp = block.global_start_snp;
                        let global_end_snp = block.global_end_snp;
                        let variants =
                            ParquetGenotypeRepository::process_block_from_metadata(block).map_err(
                                |e| -> Box<dyn std::error::Error + Send + Sync> {
                                    e.to_string().into()
                                },
                            )?;
                        Ok(PrefetchedLevel0Block {
                            block_index,
                            global_start_snp,
                            global_end_snp,
                            variants,
                        })
                    },
                    |decoded| {
                        run_block(
                            decoded.block_index,
                            decoded.global_start_snp,
                            decoded.global_end_snp,
                            decoded.variants,
                        )
                    },
                )?,
            };

        let decode = DecodeIoSnapshot::capture().delta(&decode_io_at_start);
        info!("{}", decode.summary_line());

        let parallel_time = parallel_start.elapsed().as_secs_f64();

        info!(
            "   Parallel processing completed: {} blocks in {:.2}s ({:.2}s per block average)",
            num_blocks,
            parallel_time,
            if num_blocks == 0 {
                0.0
            } else {
                parallel_time / num_blocks as f64
            }
        );

        // Transpose: blocks x phenotypes -> phenotypes x blocks
        let mut per_phenotype_results: HashMap<String, Vec<Level0BlockResult>> = HashMap::new();
        for pheno_results in all_block_results {
            for (pheno_id, block_result) in pheno_results {
                per_phenotype_results
                    .entry(pheno_id)
                    .or_default()
                    .push(block_result);
            }
        }

        // Sort each phenotype's results by block_index
        for results in per_phenotype_results.values_mut() {
            results.sort_by_key(|r| r.block_info.block_index);
        }

        Ok(per_phenotype_results)
    }

    /// One genotype pass that spills each trait's Level 0 blocks.
    ///
    /// Does not call `stream_and_process_level0_blocks_all_phenotypes`. The
    /// block loop is sequential so one dense matrix is live. Shared-corrected
    /// computes the block gram once as the sum of its fold grams on the run's
    /// Rayon pool, then fits and spills one trait before the next. `all_direct`
    /// uses one row-panel product instead of the fold grams. The trait loop is
    /// sequential. The CLI caps
    /// glibc arenas before the thread pool starts so worker heaps do not stack
    /// on the live block. Independent fits traits one at a time. A trait that
    /// residualizes the live block is followed by a zeroed re-densify. The
    /// correction path keeps the shared fold grams and clones one fold into
    /// the solve.
    pub(crate) fn stream_level0_low_mem(
        &self,
        sample_set_id: &str,
        block_size: usize,
        preprocessed_phenotypes: &[(
            &str,
            Arc<Array1<f64>>,
            Arc<crate::preprocessing::PrecomputedProjectionMatrix>,
            Arc<PhenotypeValidSamples>,
        )],
        total_variants: usize,
        gram_strategy: GramStrategy,
        shared_projection: Option<Arc<crate::preprocessing::PrecomputedProjectionMatrix>>,
        spill_dir: &Path,
        run_id: &str,
    ) -> Result<LowMemLevel0, WgrError> {
        let _ = sample_set_id;
        if preprocessed_phenotypes.is_empty() {
            return Err(WgrError::InvalidInput("No phenotypes to spill".to_string()));
        }
        info!(
            "WGR_PHASE level0_schedule=low_mem genotype_scans=1 phenotypes={} rayon_threads={}",
            preprocessed_phenotypes.len(),
            rayon::current_num_threads()
        );

        let genotype_repo = self.genotype_repository.as_ref().ok_or_else(|| {
            WgrError::InvalidInput("No genotype repository configured".to_string())
        })?;
        let n_samples = self.master_sample_ids.len();
        let decode_scope = level0_decode_scope(genotype_repo.as_ref(), &self.master_sample_ids)?;
        let fit_plan = self.level0_fit_selection_plan();
        let mut request = BlockPlanRequest::new(block_size)
            .with_decode_scope(&decode_scope)
            .count_selected_variants(true);
        if let Some(plan) = fit_plan.as_ref() {
            request = request.with_selection_plan(plan);
        }
        let block_metadata = genotype_repo
            .plan_blocks(&request)
            .map_err(|e| WgrError::InvalidInput(format!("Failed to get block metadata: {}", e)))?;
        let genotype_coding = parquet_genotype_coding(genotype_repo.as_ref())?;
        let sample_filter = parquet_genotype_repository(genotype_repo.as_ref())?
            .build_sample_filter(&self.master_sample_ids);
        let lambda_grid = LocoGenerator::generate_regenie_lambda_grid_l0_static(total_variants);
        if lambda_grid.is_empty() {
            return Err(WgrError::ConfigError(
                "Level 0 lambda grid is empty; cannot open a spill".to_string(),
            ));
        }

        let run_dir = level0_spill_run_dir(spill_dir, run_id, sample_set_id);
        std::fs::create_dir_all(&run_dir).map_err(|e| {
            WgrError::IoError(format!(
                "Failed to create Level 0 spill directory {}: {e}",
                run_dir.display()
            ))
        })?;

        let mut writers = Vec::with_capacity(preprocessed_phenotypes.len());
        let mut spill_paths = HashMap::with_capacity(preprocessed_phenotypes.len());
        let mut seen_paths: HashMap<std::path::PathBuf, &str> = HashMap::new();
        for (index, (id, phenotype, _, _)) in preprocessed_phenotypes.iter().enumerate() {
            let path = spill_file_path(&run_dir, index, id);
            if let Some(other_id) = seen_paths.get(&path) {
                return Err(WgrError::ConfigError(format!(
                    "Level 0 spill path {} collides for phenotypes {other_id} and {id}",
                    path.display()
                )));
            }
            if spill_paths.contains_key(*id) {
                return Err(WgrError::ConfigError(format!(
                    "Level 0 spill already opened for phenotype {id}"
                )));
            }
            seen_paths.insert(path.clone(), *id);
            let writer = Level0SpillWriter::create(&path, phenotype.len(), lambda_grid.len())?;
            writers.push(writer);
            spill_paths.insert((*id).to_string(), path);
        }

        let (fold_assignment, fold_metadata_owned): (
            Option<SharedCVFoldAssignment>,
            Vec<PhenotypeFoldMetadata>,
        ) = if let Some(ref loaded_folds) = self.loaded_per_phenotype_folds {
            let fa = self.build_fold_assignment(n_samples)?;
            let fm = preprocessed_phenotypes
                .iter()
                .map(|(id, _, _, vs)| {
                    let meta = match loaded_folds.get(*id) {
                        Some(loaded) => PhenotypeFoldMetadata::from_loaded_fold_data(
                            id,
                            &loaded.valid_indices_per_fold,
                            &loaded.cv_sizes,
                            vs,
                            n_samples,
                        )?,
                        None => PhenotypeFoldMetadata::new(vs, &fa),
                    };
                    Ok::<_, WgrError>(meta)
                })
                .collect::<Result<Vec<_>, _>>()?;
            (Some(fa), fm)
        } else if gram_strategy == GramStrategy::SharedCorrected {
            let fa = self.build_fold_assignment(n_samples)?;
            let fm = preprocessed_phenotypes
                .iter()
                .map(|(_, _, _, vs)| PhenotypeFoldMetadata::new(vs, &fa))
                .collect();
            (Some(fa), fm)
        } else {
            (None, Vec::new())
        };

        // The tile is the per-trait missing-sample and predict gather. The
        // shared gram is `row_panel_dsyrk` only for `all_direct`. The
        // correction path sums fold grams from `compute_gram_matrices_parallel`
        // (`whole_block_shared_gram`).
        let tile_rows = 512.min(n_samples).max(1);
        let fold_gram = crate::loco_generator::FoldGram::Tiled { tile_rows };
        let mut live_block_high_water_bytes = 0u64;
        let master_sample_ids = &self.master_sample_ids;
        // Second call is a no-op if the CLI already capped arenas. Tests that
        // enter here without the CLI still need the cap before worker allocs.
        cap_low_mem_malloc_arenas();

        for block in &block_metadata {
            empiroar_core::cancel::check_cancelled()?;
            let block_variants = ParquetGenotypeRepository::process_block_from_metadata(block)
                .map_err(|e| {
                    WgrError::InvalidInput(format!(
                        "Failed to load block {}: {}",
                        block.block_index, e
                    ))
                })?;
            if block_variants.is_empty() {
                return Err(WgrError::InvalidInput(format!(
                    "Empty block {}",
                    block.block_index
                )));
            }
            Self::process_single_block_level0_low_mem(
                block.block_index,
                block_variants,
                master_sample_ids,
                preprocessed_phenotypes,
                block.global_start_snp,
                block.global_end_snp,
                &lambda_grid,
                gram_strategy,
                shared_projection.as_deref(),
                fold_assignment.as_ref(),
                &fold_metadata_owned,
                genotype_coding,
                &decode_scope,
                &sample_filter,
                fold_gram,
                &mut writers,
                &mut live_block_high_water_bytes,
            )?;
        }

        let mut spill_bytes = 0u64;
        let mut block_count = 0u64;
        for writer in writers {
            let stats = writer.finish()?;
            spill_bytes = spill_bytes.saturating_add(stats.bytes);
            block_count = block_count.max(stats.block_count);
        }
        let spilled = LowMemLevel0 {
            spill_paths,
            n_union: preprocessed_phenotypes
                .first()
                .map(|(_, phenotype, _, _)| phenotype.len())
                .unwrap_or(0),
            n_lambdas: lambda_grid.len(),
            block_count,
            spill_bytes,
            genotype_scans: 1,
            live_block_high_water_bytes,
            spill_dir: run_dir,
        };
        info!(
            "level0_spill genotype_scans={} spill_bytes={} live_block_high_water_bytes={} phenotypes={} path={}",
            spilled.genotype_scans,
            spilled.spill_bytes,
            spilled.live_block_high_water_bytes,
            preprocessed_phenotypes.len(),
            spilled.spill_dir.display()
        );
        Ok(spilled)
    }

    /// Densify one block without the matrix pool, then ridge every trait.
    ///
    /// The dense matrix is a local `Array2` and drops when this returns. The
    /// next block is not decoded until the caller drops that result. Each
    /// trait's predictions are appended and dropped before the next trait
    /// starts, so the spill writer sees one live trait matrix.
    fn process_single_block_level0_low_mem(
        block_idx: usize,
        variants: Vec<ETXRoaringGenotype>,
        master_sample_ids: &[String],
        phenotypes: &[(
            &str,
            Arc<Array1<f64>>,
            Arc<crate::preprocessing::PrecomputedProjectionMatrix>,
            Arc<PhenotypeValidSamples>,
        )],
        global_start_snp: usize,
        global_end_snp: usize,
        lambda_grid: &[f64],
        gram_strategy: GramStrategy,
        shared_projection: Option<&crate::preprocessing::PrecomputedProjectionMatrix>,
        fold_assignment: Option<&SharedCVFoldAssignment>,
        fold_metadata: &[PhenotypeFoldMetadata],
        genotype_coding: DatasetGenotypeCoding,
        decode_scope: &croaring::Bitmap,
        sample_filter: &empiroar_genotype_io::genetic_entity_repo::CachedSampleFilter,
        fold_gram: crate::loco_generator::FoldGram,
        writers: &mut [Level0SpillWriter],
        live_block_high_water_bytes: &mut u64,
    ) -> Result<(), WgrError> {
        let block_start = Instant::now();
        if variants.is_empty() {
            return Err(WgrError::InvalidInput(format!(
                "Empty variant block at index {}",
                block_idx
            )));
        }
        let chromosome = empiroar_core::chromosome::from_variant_id(&variants[0].variant_id)
            .map(|c| c.into_owned())
            .ok_or_else(|| {
                WgrError::InvalidInput(format!(
                    "Invalid variant ID format: {}",
                    variants[0].variant_id
                ))
            })?;
        let mut variant_missingness = Vec::with_capacity(variants.len());
        let mut block_variants = Vec::with_capacity(variants.len());
        for variant in variants {
            let prepared =
                prepare_level0_variant(variant, genotype_coding, decode_scope, sample_filter)?;
            variant_missingness.push(prepared.missing);
            block_variants.push(prepared.genotype);
        }
        let variants = block_variants;
        let n_fit = variants.len();

        let mut block_matrix = Array2::zeros((master_sample_ids.len(), variants.len()));
        crate::sparse_carrier::densify_variants_into_matrix(
            &variants,
            master_sample_ids.len(),
            &mut block_matrix,
            DatasetGenotypeCoding::STANDARD,
            master_sample_ids.len() as u32,
        )?;
        // A complete Independent trait with no covariates residualizes this
        // matrix. Keep the decoded block only when another trait still has
        // to see the raw dosages. One trait drops it before ridge.
        let restore_between_traits =
            gram_strategy == GramStrategy::Independent && phenotypes.len() > 1;
        let variants = if restore_between_traits {
            Some(variants)
        } else {
            None
        };
        // The decoded block is gone. Return its pages before ridge allocates
        // fold tiles, or those pages stay in the high-water mark.
        release_freed_pages();
        *live_block_high_water_bytes = (*live_block_high_water_bytes)
            .max(matrix_bytes(block_matrix.nrows(), block_matrix.ncols()));
        if writers.len() != phenotypes.len() {
            return Err(WgrError::ComputationError(format!(
                "Level 0 block {block_idx} has {} spill writers, expected {}",
                writers.len(),
                phenotypes.len()
            )));
        }

        let block_label = format!("{chromosome}:{block_idx}");
        match gram_strategy {
            GramStrategy::Independent => {
                let fold_refs: Vec<Option<&PhenotypeFoldMetadata>> = if fold_metadata.is_empty() {
                    vec![None; phenotypes.len()]
                } else {
                    fold_metadata.iter().map(Some).collect()
                };
                for (trait_index, ((id, phenotype, projection, valid), writer)) in
                    phenotypes.iter().zip(writers.iter_mut()).enumerate()
                {
                    let result = LocoGenerator::fit_trait_on_live_block(
                        &mut block_matrix,
                        id,
                        phenotype.as_ref(),
                        projection.as_ref(),
                        valid.as_ref(),
                        &variant_missingness,
                        fold_refs[trait_index],
                        lambda_grid,
                        &block_label,
                        true,
                    )?;
                    if restore_between_traits && trait_index + 1 < phenotypes.len() {
                        // Sparse fill writes het, alt-hom, and missing only.
                        // A homozygous-reference row keeps the previous trait's
                        // residual unless the matrix is zeroed first.
                        block_matrix.fill(0.0);
                        crate::sparse_carrier::densify_variants_into_matrix(
                            variants
                                .as_deref()
                                .expect("decoded block kept for the next trait"),
                            master_sample_ids.len(),
                            &mut block_matrix,
                            DatasetGenotypeCoding::STANDARD,
                            master_sample_ids.len() as u32,
                        )?;
                    }
                    let block_time = block_start.elapsed().as_millis();
                    let _ = fold_gram;
                    writer.append(level0_block_from_owned_ridge(
                        &chromosome,
                        block_idx,
                        global_start_snp,
                        global_end_snp,
                        n_fit,
                        block_time,
                        result,
                    ))?;
                }
            }
            GramStrategy::SharedCorrected => {
                let proj = shared_projection.ok_or_else(|| {
                    WgrError::ConfigError(
                        "SharedCorrected strategy requires a shared projection matrix".to_string(),
                    )
                })?;
                let fa = fold_assignment.ok_or_else(|| {
                    WgrError::ConfigError(
                        "SharedCorrected strategy requires a shared fold assignment".to_string(),
                    )
                })?;
                // One shared gram, then one trait at a time. `visit` appends
                // and returns before the next trait is fitted.
                let pheno_refs: Vec<(
                    &str,
                    &Array1<f64>,
                    &PhenotypeValidSamples,
                    &PhenotypeFoldMetadata,
                )> = phenotypes
                    .iter()
                    .zip(fold_metadata.iter())
                    .map(|((id, arc_pheno, _proj, vs), fm)| {
                        (*id, arc_pheno.as_ref(), vs.as_ref(), fm)
                    })
                    .collect();
                LocoGenerator::for_each_shared_corrected_phenotype(
                    &mut block_matrix,
                    proj,
                    &pheno_refs,
                    lambda_grid,
                    fa,
                    &block_label,
                    fold_gram,
                    |trait_index, result| {
                        let block_time = block_start.elapsed().as_millis();
                        writers[trait_index].append(level0_block_from_owned_ridge(
                            &chromosome,
                            block_idx,
                            global_start_snp,
                            global_end_snp,
                            n_fit,
                            block_time,
                            result,
                        ))
                    },
                )?;
            }
        }
        drop(block_matrix);
        Ok(())
    }

    /// Process a single block for multiple phenotypes, sharing genotype loading.
    /// Dispatches to the appropriate gram computation method based on `gram_strategy`.
    /// Returns one `Level0BlockResult` per phenotype, in input order.
    fn process_single_block_level0_multi_phenotype_static(
        block_idx: usize,
        variants: Vec<ETXRoaringGenotype>,
        master_sample_ids: &Arc<Vec<String>>,
        phenotypes: &[(
            &str,
            &Arc<Array1<f64>>,
            &crate::preprocessing::PrecomputedProjectionMatrix,
            &PhenotypeValidSamples,
        )],
        global_start_snp: usize,
        global_end_snp: usize,
        lambda_grid: &Arc<Vec<f64>>,
        gram_strategy: GramStrategy,
        shared_projection: Option<&crate::preprocessing::PrecomputedProjectionMatrix>,
        fold_assignment: Option<&SharedCVFoldAssignment>,
        fold_metadata: &[Arc<PhenotypeFoldMetadata>],
        genotype_coding: DatasetGenotypeCoding,
        decode_scope: &croaring::Bitmap,
        sample_filter: &empiroar_genotype_io::genetic_entity_repo::CachedSampleFilter,
    ) -> Result<Vec<(String, Level0BlockResult)>, WgrError> {
        let block_start = Instant::now();

        // BLAS threading is process policy, not a block-local decision: the
        // run funnels apply the resolved `blas.threads` through the checked
        // owner before any work, so a block must not
        // configure it behind that policy's back.
        if variants.is_empty() {
            return Err(WgrError::InvalidInput(format!(
                "Empty variant block at index {}",
                block_idx
            )));
        }

        let chromosome = empiroar_core::chromosome::from_variant_id(&variants[0].variant_id)
            .map(|c| c.into_owned())
            .ok_or_else(|| {
                WgrError::InvalidInput(format!(
                    "Invalid variant ID format: {}",
                    variants[0].variant_id
                ))
            })?;

        // Extract per-variant genotype missingness bitmaps once (used downstream by
        // per-phenotype compact imputation). Planning already dropped a
        // called-monomorphic site, so this fit does not classify again.
        let mut variant_missingness = Vec::with_capacity(variants.len());
        let mut block_variants = Vec::with_capacity(variants.len());
        for variant in variants {
            let prepared =
                prepare_level0_variant(variant, genotype_coding, decode_scope, sample_filter)?;
            variant_missingness.push(prepared.missing);
            block_variants.push(prepared.genotype);
        }
        let variants = block_variants;
        let n_fit = variants.len();

        let sparse_views = crate::sparse_carrier::build_sparse_variant_views(&variants);
        let decode_dispatch_path = crate::sparse_carrier::select_decode_dispatch_path(
            &sparse_views,
            master_sample_ids.len(),
        );

        // Convert variants to matrix once (or defer densification to the sparse
        // path boundary), then dispatch to ridge.
        let mut block_matrix = match decode_dispatch_path {
            crate::sparse_carrier::DecodeDispatchPath::DenseMatrix => {
                Self::convert_variants_to_matrix_pooled(
                    &variants,
                    master_sample_ids,
                    DatasetGenotypeCoding::STANDARD,
                    master_sample_ids.len() as u32,
                )?
            }
            crate::sparse_carrier::DecodeDispatchPath::SparseCarrierFirst => {
                let mut matrix =
                    super::matrix_pool::get_pooled_matrix(master_sample_ids.len(), variants.len());
                crate::sparse_carrier::densify_variants_into_matrix(
                    &variants,
                    master_sample_ids.len(),
                    &mut matrix,
                    DatasetGenotypeCoding::STANDARD,
                    master_sample_ids.len() as u32,
                )?;
                matrix
            }
        };
        drop(variants);

        // Dispatch based on gram strategy. Each branch assembles exactly the
        // data its compute function needs.
        let ridge_results = match gram_strategy {
            GramStrategy::Independent => {
                let pheno_refs: Vec<(
                    &str,
                    &Array1<f64>,
                    &crate::preprocessing::PrecomputedProjectionMatrix,
                    &PhenotypeValidSamples,
                )> = phenotypes
                    .iter()
                    .map(|(id, arc_pheno, proj, vs)| (*id, arc_pheno.as_ref(), *proj, *vs))
                    .collect();
                let fold_refs: Vec<Option<&PhenotypeFoldMetadata>> = if fold_metadata.is_empty() {
                    vec![None; phenotypes.len()]
                } else {
                    fold_metadata.iter().map(|fm| Some(fm.as_ref())).collect()
                };

                let block_label = format!("{}:{}", chromosome, block_idx);
                LocoGenerator::compute_block_ridge_multi_phenotype(
                    &block_matrix.view(),
                    &pheno_refs,
                    lambda_grid.as_ref(),
                    &variant_missingness,
                    &fold_refs,
                    &block_label,
                    crate::loco_generator::FoldGram::Select,
                )?
            }
            GramStrategy::SharedCorrected => {
                let proj = shared_projection.ok_or_else(|| {
                    WgrError::ConfigError(
                        "SharedCorrected strategy requires a shared projection matrix".to_string(),
                    )
                })?;
                let fa = fold_assignment.ok_or_else(|| {
                    WgrError::ConfigError(
                        "SharedCorrected strategy requires a shared fold assignment".to_string(),
                    )
                })?;
                let pheno_refs: Vec<(
                    &str,
                    &Array1<f64>,
                    &PhenotypeValidSamples,
                    &PhenotypeFoldMetadata,
                )> = phenotypes
                    .iter()
                    .zip(fold_metadata.iter())
                    .map(|((id, arc_pheno, _proj, vs), fm)| {
                        (*id, arc_pheno.as_ref(), *vs, fm.as_ref())
                    })
                    .collect();

                let block_label = format!("{}:{}", chromosome, block_idx);
                LocoGenerator::compute_block_ridge_shared_corrected(
                    &mut block_matrix,
                    proj,
                    &pheno_refs,
                    lambda_grid.as_ref(),
                    fa,
                    &block_label,
                    crate::loco_generator::FoldGram::Select,
                    None,
                )?
            }
        };

        let block_time = block_start.elapsed().as_millis();

        // Return block matrix to pool for reuse (zeroed on next checkout).
        super::matrix_pool::return_matrix_to_pool(block_matrix);

        // Assemble Level0BlockResult for each phenotype
        let mut results = Vec::with_capacity(phenotypes.len());
        for result in ridge_results {
            let block_info = crate::loco_generator::Level0Block {
                chromosome: chromosome.clone(),
                block_index: block_idx,
                start_snp: global_start_snp,
                end_snp: global_end_snp,
                n_snps: n_fit,
            };

            results.push((
                result.phenotype_id,
                Level0BlockResult {
                    block_info,
                    predictions: CompactPredictionBlock::new(
                        result.prediction_row_indices,
                        result.predictions,
                        result.n_union_samples,
                    ),
                    block_duration_ms: block_time,
                    phenotype_level0_time_ms: result.phenotype_time_ms,
                    gram_matrix_time_ms: result.gram_time_ms,
                    preprocess_time_ms: result.preprocess_time_ms,
                    shared_preprocess_time_ms: result.shared_preprocess_time_ms,
                    shared_gram_time_ms: result.shared_gram_time_ms,
                },
            ));
        }

        Ok(results)
    }

    /// MEMORY POOLED: Matrix conversion with reusable memory allocation
    ///
    /// Uses memory pool to avoid repeated 3.4GB allocations per block.
    /// This is a wrapper around the static version that uses pooled memory.
    pub fn convert_variants_to_matrix_pooled(
        variants: &[ETXRoaringGenotype],
        master_sample_ids: &[String],
        coding: DatasetGenotypeCoding,
        master_n_samples: u32,
    ) -> Result<Array2<f64>, WgrError> {
        let n_samples = master_sample_ids.len();
        let n_variants = variants.len();

        if n_variants == 0 {
            return Err(WgrError::InvalidInput("No variants to convert".to_string()));
        }

        // MEMORY OPTIMIZATION: Get reusable matrix from pool
        let mut matrix = super::matrix_pool::get_pooled_matrix(n_samples, n_variants);

        // Convert using the same optimized logic but with pooled matrix
        Self::convert_variants_to_matrix_inplace(
            variants,
            master_sample_ids,
            &mut matrix,
            coding,
            master_n_samples,
        )?;

        Ok(matrix)
    }

    /// ULTRA-OPTIMIZED: Direct matrix filling with zero intermediate allocations
    ///
    /// BREAKTHROUGH OPTIMIZATIONS:
    /// 1. Parallel bitmap processing with sequential matrix assembly
    /// 2. Bulk bitmap operations with vectorized assignments
    /// 3. Thread-safe parallel processing without data races
    /// 4. Eliminates ALL temporary memory allocations in hot paths
    /// 5. Uses most efficient ndarray indexing patterns
    ///
    pub fn convert_variants_to_matrix_static(
        variants: &[ETXRoaringGenotype],
        master_sample_ids: &[String],
        coding: DatasetGenotypeCoding,
        master_n_samples: u32,
    ) -> Result<Array2<f64>, WgrError> {
        let n_samples = master_sample_ids.len();
        let n_variants = variants.len();

        if n_variants == 0 {
            return Err(WgrError::InvalidInput("No variants to convert".to_string()));
        }

        // BREAKTHROUGH: Initialize matrix with optimal memory layout
        let mut matrix = Array2::<f64>::zeros((n_samples, n_variants));

        // Convert using in-place logic
        Self::convert_variants_to_matrix_inplace(
            variants,
            master_sample_ids,
            &mut matrix,
            coding,
            master_n_samples,
        )?;

        Ok(matrix)
    }

    /// IN-PLACE CONVERSION: Core bitmap-to-matrix conversion logic
    ///
    /// Performs the actual conversion logic that can be used with any matrix
    /// (pooled or freshly allocated).
    ///
    /// OPTIMIZATION: Sequential column writes (simple, no mutex overhead).
    /// With block-level parallelism, sequential variant conversion is sufficient.
    fn convert_variants_to_matrix_inplace(
        variants: &[ETXRoaringGenotype],
        master_sample_ids: &[String],
        matrix: &mut Array2<f64>,
        coding: DatasetGenotypeCoding,
        master_n_samples: u32,
    ) -> Result<(), WgrError> {
        let n_samples = master_sample_ids.len();
        if matrix.nrows() != n_samples || matrix.ncols() != variants.len() {
            return Err(WgrError::InvalidInput(format!(
                "Matrix shape mismatch in conversion: got {}x{}, expected {}x{}",
                matrix.nrows(),
                matrix.ncols(),
                n_samples,
                variants.len()
            )));
        }

        fill_matrix_columns_for_dataset(matrix, variants, coding, master_n_samples)
            .map_err(WgrError::GenotypeCodingMismatch)
    }

    /// Mean-center a phenotype array, skipping NaN values.
    /// Finite values are centered to zero mean; NaN positions are preserved.
    pub(crate) fn nan_aware_mean_center(phenotype: &Array1<f64>) -> Array1<f64> {
        let (finite_sum, finite_count) =
            phenotype.iter().fold((0.0f64, 0usize), |(sum, count), &v| {
                if v.is_finite() {
                    (sum + v, count + 1)
                } else {
                    (sum, count)
                }
            });
        let mean = if finite_count > 0 {
            finite_sum / finite_count as f64
        } else {
            0.0
        };
        phenotype.mapv(|v| if v.is_finite() { v - mean } else { f64::NAN })
    }

    /// Selection plan the Level 0 fit should pass to `plan_blocks`.
    fn level0_fit_selection_plan(&self) -> Option<VariantSelectionPlan> {
        match self.level0_selection() {
            Level0Selection::All => None,
            Level0Selection::Survivors(ids) => Some(VariantSelectionPlan::new(
                None,
                Vec::new(),
                Some(ids.iter().cloned().collect()),
            )),
            Level0Selection::Plan(plan) => Some(plan.clone()),
        }
    }

    /// The variants the Level 0 fit plans against.
    ///
    /// Unfiltered: the shared allowlist plan, or every variant when it is
    /// empty so planning matches the request. Filtered: the planning-pass
    /// survivor ids. Chromosomes are never on this plan:
    /// `--target-chromosomes` selects LOCO partitions after a whole-genome fit.
    pub(super) fn level0_selection(&self) -> Level0Selection<'_> {
        if let Some(ids) = &self.filtered_variant_ids {
            Level0Selection::Survivors(ids)
        } else if self.selection_plan.has_any_filter() {
            Level0Selection::Plan(&self.selection_plan)
        } else {
            Level0Selection::All
        }
    }

    /// Decode the variants Level 0 would plan, drop called-monomorphic sites
    /// from that list, and return how many remain.
    ///
    /// Must run before the lambda grid is built: the grid scales every penalty
    /// by the number of variants that enter Level 0, and `plan_blocks` later
    /// cuts `--block-size` on this same list. A site is dropped when its
    /// called dosages have zero variance (`ssq * n' == sum^2`). An all-missing
    /// site stays. A site that is constant only after mean imputation stays.
    /// The scan does not abort the run.
    ///
    /// A cohort filter, when attached, is the same decode. Its survivor ids
    /// are then intersected with the monomorphic drop, so a user-requested
    /// constant site does not re-enter the plan. Sites the user asked to keep
    /// for any other reason stay. With no filter and no called-monomorphic
    /// site the selection is left as it was, and the count is the repository
    /// total an unfiltered run already used.
    ///
    /// The sample set on a filter is the genotype master index. This planning
    /// decode must not pass a sample filter: `process_block_from_metadata`
    /// reindexes bitmaps into that filter, and `evaluate` would then count the
    /// wrong samples. The monomorphic rule uses the fitted sample set, the
    /// same bitmap `level0_decode_scope` builds for the block decode. A site
    /// that varies only in a dropped sample is constant on the rows the ridge
    /// sees and leaves the plan.
    ///
    /// Blocks are row-group aligned so the shared allowlist's id pushdown
    /// applies to every segment; block composition does not matter here.
    pub(crate) fn plan_filtered_variant_ids(
        &mut self,
        block_size: usize,
        prefetch_depth: usize,
        num_threads: usize,
    ) -> Result<usize, WgrError> {
        use rayon::prelude::*;

        let genotype_repo = self.genotype_repository.as_ref().ok_or_else(|| {
            WgrError::InvalidInput("No genotype repository configured".to_string())
        })?;
        let mut request = BlockPlanRequest::new(block_size).row_group_aligned(true);
        // Scan the list the fit would have planned, before this exclusion.
        // A QC survivor set is not known yet; the filter evaluates it below.
        if self.selection_plan.has_any_filter() {
            request = request.with_selection_plan(&self.selection_plan);
        }
        let block_metadata = genotype_repo.plan_blocks(&request).map_err(|e| {
            WgrError::InvalidInput(format!("Failed to plan filtered blocks: {}", e))
        })?;

        let repo = parquet_genotype_repository(genotype_repo.as_ref())?;
        let coding = parquet_genotype_coding(genotype_repo.as_ref())?;
        let fit_scope = level0_decode_scope(genotype_repo.as_ref(), &self.master_sample_ids)?;
        let n_panel = repo.metadata.sample_ids.len();
        let panel_variant_count = repo.metadata.total_entity_count as u64;
        let filter = self.variant_filter.as_ref();
        let ctx = empiroar_variant_ops::VariantQcGenotypeContext::new(coding, n_panel as u32);

        let decode_io_at_start = DecodeIoSnapshot::capture();
        let classified = match resolved_wgr_level0_prefetch_depth(prefetch_depth, num_threads) {
            None => block_metadata
                .par_iter()
                .map_init(
                    || ETXRoaringGenotype::new(String::new()),
                    |scratch, block| -> Result<PlanningClassification, WgrError> {
                        empiroar_core::cancel::check_cancelled()?;
                        let variants = ParquetGenotypeRepository::process_block_from_metadata(
                            block,
                        )
                        .map_err(|e| {
                            WgrError::InvalidInput(format!(
                                "Failed to load block {} during variant planning: {}",
                                block.block_index, e
                            ))
                        })?;
                        Ok(classify_planned_variants(
                            filter, ctx, &variants, scratch, &fit_scope,
                        ))
                    },
                )
                .try_reduce(PlanningClassification::default, |a, b| Ok(a.merge(b)))?,
            Some(depth) => {
                let parts = map_prefetched_blocks(
                    block_metadata,
                    depth,
                    num_threads,
                    |block| {
                        ParquetGenotypeRepository::process_block_from_metadata(block).map_err(
                            |e| -> Box<dyn std::error::Error + Send + Sync> {
                                e.to_string().into()
                            },
                        )
                    },
                    |variants| {
                        empiroar_core::cancel::check_cancelled()?;
                        let mut scratch = ETXRoaringGenotype::new(String::new());
                        Ok(classify_planned_variants(
                            filter,
                            ctx,
                            &variants,
                            &mut scratch,
                            &fit_scope,
                        ))
                    },
                )?;
                parts
                    .into_iter()
                    .fold(PlanningClassification::default(), |a, b| a.merge(b))
            }
        };
        let decode = DecodeIoSnapshot::capture().delta(&decode_io_at_start);
        info!("Level 0 planning {}", decode.summary_line());

        if let Some(filter) = filter {
            let screened = classified
                .screen
                .finish(filter, panel_variant_count)
                .map_err(WgrError::InvalidInput)?;
            if screened.kept_ids.is_empty() {
                return Err(WgrError::InvalidInput(format!(
                    "Variant filter kept 0 of {panel_variant_count} variants"
                )));
            }
            let mut kept = screened.kept_ids;
            let before = kept.len();
            kept.retain(|id| !classified.called_monomorphic.contains(id));
            let kept_count = kept.len();
            if kept_count == 0 {
                return Err(WgrError::InvalidInput(format!(
                    "Variant filter kept 0 of {panel_variant_count} variants after excluding {} called-monomorphic site(s)",
                    classified.called_monomorphic.len()
                )));
            }
            if kept_count != before {
                info!(
                    "Excluding {} called-monomorphic site(s) from the Level 0 variant list",
                    before - kept_count
                );
            }
            info!("Variant filter kept {kept_count} of {panel_variant_count} variants for Level 0");
            self.filtered_variant_ids = Some(Arc::new(kept));
            self.variant_filter_stats = Some(screened.stats);
            return Ok(kept_count);
        }

        let dropped = classified.called_monomorphic.len();
        // No user list and no constant site: leave the selection empty so
        // `plan_blocks` counts stored rows, and scale by the repository total.
        // The collected ids are dropped with `classified`.
        if dropped == 0 && !self.selection_plan.has_any_filter() {
            return Ok(repo.metadata.total_entity_count);
        }
        if dropped > 0 {
            info!("Excluding {dropped} called-monomorphic site(s) from Level 0 planning");
        }
        let kept = classified
            .planned_ids
            .into_iter()
            .filter(|id| !classified.called_monomorphic.contains(id))
            .collect::<std::collections::HashSet<_>>();
        let kept_count = kept.len();
        if kept_count == 0 {
            return Err(WgrError::InvalidInput(
                "Every planned Level 0 site has called dosages of zero variance".to_string(),
            ));
        }
        // A user allowlist with no constant site already plans against
        // `selection_plan`. Replacing it with the same ids would copy the
        // set and change nothing the block cut sees.
        if dropped > 0 {
            self.filtered_variant_ids = Some(Arc::new(kept));
        }
        Ok(kept_count)
    }

    pub fn level0_genotype_matrix_for_ids(
        genotype_repository: Arc<dyn GenotypeRepository>,
        sample_ids: &[String],
        block_size: usize,
    ) -> Result<Array2<f64>, WgrError> {
        let runner = Self::new().with_genotype_ids(genotype_repository, sample_ids.to_vec());
        runner.level0_genotype_matrix(block_size)
    }

    fn level0_genotype_matrix(&self, block_size: usize) -> Result<Array2<f64>, WgrError> {
        let genotype_repo = self.genotype_repository.as_ref().ok_or_else(|| {
            WgrError::InvalidInput("No genotype repository configured".to_string())
        })?;
        let repo = parquet_genotype_repository(genotype_repo.as_ref())?;
        let decode_scope = level0_decode_scope(genotype_repo.as_ref(), &self.master_sample_ids)?;
        let sample_filter = repo.build_sample_filter(&self.master_sample_ids);
        let coding = parquet_genotype_coding(genotype_repo.as_ref())?;
        let request = BlockPlanRequest::new(block_size).with_decode_scope(&decode_scope);
        let decode_io_at_start = DecodeIoSnapshot::capture();
        let block_metadata = genotype_repo
            .plan_blocks(&request)
            .map_err(|e| WgrError::InvalidInput(format!("Failed to get block metadata: {}", e)))?;
        let mut columns = Vec::new();
        for block in &block_metadata {
            let variants = ParquetGenotypeRepository::process_block_from_metadata(block)
                .map_err(|e| WgrError::InvalidInput(e.to_string()))?;
            let mut remapped = Vec::with_capacity(variants.len());
            for variant in variants {
                remapped.push(
                    prepare_level0_variant(variant, coding, &decode_scope, &sample_filter)?
                        .genotype,
                );
            }
            let matrix = Self::convert_variants_to_matrix_static(
                &remapped,
                &self.master_sample_ids,
                DatasetGenotypeCoding::STANDARD,
                self.master_sample_ids.len() as u32,
            )?;
            columns.push(matrix);
        }
        let decode = DecodeIoSnapshot::capture().delta(&decode_io_at_start);
        info!("{}", decode.summary_line());
        if columns.is_empty() {
            return Ok(Array2::zeros((self.master_sample_ids.len(), 0)));
        }
        let ncols: usize = columns.iter().map(|matrix| matrix.ncols()).sum();
        let mut out = Array2::zeros((self.master_sample_ids.len(), ncols));
        let mut offset = 0;
        for matrix in columns {
            let width = matrix.ncols();
            out.slice_mut(ndarray::s![.., offset..offset + width])
                .assign(&matrix);
            offset += width;
        }
        Ok(out)
    }

    pub fn plan_filtered_variant_ids_for_test(
        &mut self,
        block_size: usize,
        prefetch_depth: usize,
        num_threads: usize,
    ) -> Result<Vec<String>, WgrError> {
        self.plan_filtered_variant_ids(block_size, prefetch_depth, num_threads)?;
        Ok(self
            .filtered_variant_ids
            .as_ref()
            .map(|ids| ids.iter().cloned().collect())
            .unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        called_dosages_have_zero_variance_in_scope, classify_planned_variants, level0_decode_scope,
        prepare_level0_variant, DefaultWgrRunner,
    };
    use crate::cohort::CohortVariantFilter;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
    use empiroar_genotype_io::genetic_entity_repo::{
        BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
    };
    use empiroar_genotype_io::parquet_utils::DatasetCodingMetadata;
    use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
    use empiroar_identity::sample_utils::SampleSet as IdentitySampleSet;
    use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
    use ndarray::Array2;
    use std::sync::Arc;

    fn make_variant(id: &str, hets: &[u32], homs: &[u32], missings: &[u32]) -> ETXRoaringGenotype {
        let mut v = ETXRoaringGenotype::new(id.to_string());
        v.hets.add_many(hets);
        v.encoded_homs.add_many(homs);
        v.missings.add_many(missings);
        v
    }

    fn assert_matrices_equal(a: &Array2<f64>, b: &Array2<f64>) {
        assert_eq!(a.dim(), b.dim());
        for (lhs, rhs) in a.iter().zip(b.iter()) {
            assert!(
                (lhs - rhs).abs() < 1e-12,
                "matrix mismatch: lhs={} rhs={}",
                lhs,
                rhs
            );
        }
    }

    /// Twelve sites, the seventh called-monomorphic, block size 10.
    ///
    /// Planning must omit that site before the cut, so the chromosome is
    /// 10+1. Cutting the full list and dropping the column afterwards would
    /// plan 10+2, which is the block split REGENIE does not fit.
    #[test]
    fn planning_omits_a_called_monomorphic_site_before_the_block_cut() {
        let n_sites = 12usize;
        let constant_at = 6usize;
        let samples: Vec<String> = (0..4).map(|i| format!("s{i}")).collect();
        let variants: Vec<ETXRoaringGenotype> = (0..n_sites)
            .map(|site| {
                let id = format!("chr1:{}:A:T", 1000 + site);
                if site == constant_at {
                    // Called dosage 0 on every sample. Not all-missing.
                    return make_variant(&id, &[], &[], &[]);
                }
                make_variant(&id, &[site as u32 % 4], &[], &[])
            })
            .collect();
        let temp = tempfile::tempdir().expect("temp dir");
        let path = temp.path().join("panel.roar");
        ParquetGenotypeRepository::build_dataset(&variants, samples.clone())
            .output_path(path.to_str().unwrap())
            .description("called-monomorphic planning")
            .rows_per_batch(n_sites)
            .threads(1)
            .build()
            .expect("panel");
        let repo = Arc::new(ParquetGenotypeRepository::new(&path).expect("open panel"));
        let mut runner = DefaultWgrRunner::new().with_genotype_ids(repo.clone(), samples);
        let kept = runner
            .plan_filtered_variant_ids(10, 0, 1)
            .expect("planning");
        assert_eq!(kept, n_sites - 1, "the constant site still scales the grid");
        let plan = runner
            .level0_fit_selection_plan()
            .expect("the constant site must leave an id plan");
        let blocks = repo
            .plan_blocks(
                &BlockPlanRequest::new(10)
                    .with_selection_plan(&plan)
                    .count_selected_variants(true),
            )
            .expect("block cut");
        let sizes: Vec<usize> = blocks.iter().map(|block| block.total_variants).collect();
        assert_eq!(sizes, vec![10, 1], "planned {sizes:?}, want 10+1");
        let decoded: Vec<String> = blocks
            .iter()
            .flat_map(|block| {
                ParquetGenotypeRepository::process_block_from_metadata(block)
                    .expect("decode")
                    .into_iter()
                    .map(|row| row.variant_id)
            })
            .collect();
        assert_eq!(decoded.len(), n_sites - 1);
        assert!(
            !decoded
                .iter()
                .any(|id| id == &variants[constant_at].variant_id),
            "the called-monomorphic site re-entered the plan: {decoded:?}"
        );
    }

    /// A user allowlist is intersected, not replaced. The constant site
    /// leaves; the other requested site stays, including one that is constant
    /// only after mean imputation.
    #[test]
    fn planning_drops_a_called_monomorphic_site_from_a_user_allowlist() {
        let samples: Vec<String> = (0..4).map(|i| format!("s{i}")).collect();
        let varying = make_variant("chr1:1000:A:T", &[0], &[], &[]);
        let constant = make_variant("chr1:2000:A:T", &[], &[], &[]);
        // Dosage 0 and 1 among called samples. Mean imputation would fill the
        // missing row; the called dosages still vary, so the site stays.
        let imputed_only = make_variant("chr1:3000:A:T", &[0], &[], &[1]);
        let outside = make_variant("chr1:4000:A:T", &[1], &[], &[]);
        let variants = vec![
            varying.clone(),
            constant.clone(),
            imputed_only.clone(),
            outside,
        ];
        let temp = tempfile::tempdir().expect("temp dir");
        let path = temp.path().join("panel.roar");
        ParquetGenotypeRepository::build_dataset(&variants, samples.clone())
            .output_path(path.to_str().unwrap())
            .description("allowlist intersection")
            .rows_per_batch(variants.len())
            .threads(1)
            .build()
            .expect("panel");
        let repo = Arc::new(ParquetGenotypeRepository::new(&path).expect("open panel"));
        let requested = vec![
            varying.variant_id.clone(),
            constant.variant_id.clone(),
            imputed_only.variant_id.clone(),
        ];
        let mut runner = DefaultWgrRunner::new()
            .with_genotype_ids(repo, samples)
            .with_selection_plan(VariantSelectionPlan::new(None, Vec::new(), Some(requested)));
        let kept = runner
            .plan_filtered_variant_ids(10, 0, 1)
            .expect("planning");
        assert_eq!(kept, 2);
        let plan = runner.level0_fit_selection_plan().expect("fit plan");
        let ids = plan.variant_id_set().expect("id set");
        assert!(ids.contains(&varying.variant_id));
        assert!(ids.contains(&imputed_only.variant_id));
        assert!(!ids.contains(&constant.variant_id));
    }

    /// The only carrier sits in a sample the fit drops. Planning must use the
    /// fitted sample set, or the site stays in the lambda grid while the ridge
    /// sees a constant column.
    #[test]
    fn planning_drops_a_site_that_is_constant_only_on_the_fitted_sample_set() {
        let panel: Vec<String> = (0..4).map(|i| format!("s{i}")).collect();
        let fitted = vec!["s0".to_string(), "s1".to_string(), "s2".to_string()];
        // Het only at master index 3. Called dosages on s0..s2 are all 0.
        let dropped_carrier = make_variant("chr1:1000:A:T", &[3], &[], &[]);
        // Het at master index 0. Still varies inside the fitted set.
        let fitted_carrier = make_variant("chr1:2000:A:T", &[0], &[], &[]);
        let variants = vec![dropped_carrier.clone(), fitted_carrier.clone()];
        let temp = tempfile::tempdir().expect("temp dir");
        let path = temp.path().join("panel.roar");
        ParquetGenotypeRepository::build_dataset(&variants, panel)
            .output_path(path.to_str().unwrap())
            .description("fitted-set monomorphic planning")
            .rows_per_batch(variants.len())
            .threads(1)
            .build()
            .expect("panel");
        let repo = Arc::new(ParquetGenotypeRepository::new(&path).expect("open panel"));
        let mut runner = DefaultWgrRunner::new().with_genotype_ids(repo.clone(), fitted.clone());
        let kept = runner
            .plan_filtered_variant_ids(10, 0, 1)
            .expect("planning");
        assert_eq!(
            kept, 1,
            "a site constant on the fitted set still scales the grid"
        );
        let plan = runner
            .level0_fit_selection_plan()
            .expect("the dropped-carrier site must leave an id plan");
        let ids = plan.variant_id_set().expect("id set");
        assert!(ids.contains(&fitted_carrier.variant_id));
        assert!(
            !ids.contains(&dropped_carrier.variant_id),
            "planning kept a site whose only carrier is outside the fit"
        );

        // The same site varies on the full panel, so an unfiltered plan keeps it.
        let mut full = DefaultWgrRunner::new()
            .with_genotype_ids(repo, (0..4).map(|i| format!("s{i}")).collect());
        assert_eq!(
            full.plan_filtered_variant_ids(10, 0, 1).expect("full plan"),
            2
        );
    }

    /// A flipped row stores the minor homozygote. Planning and the ridge must
    /// use the decoded fitted dosages, and densify must not complement that
    /// row a second time.
    ///
    /// Panel s0..s3, fitted s1..s3. Stored alternate-hom is s1 only, so the
    /// decoded dosages on the fitted set are 0, 2, 2. Leaving the flip set
    /// would densify 2, 0, 0.
    #[test]
    fn flipped_row_is_classified_from_decoded_fitted_dosages() {
        let panel: Vec<String> = (0..4).map(|i| format!("s{i}")).collect();
        let mut flipped = make_variant("chr1:1000:A:T", &[], &[1], &[]);
        flipped.set_encoded_allele_is_alt(true);
        flipped.set_encoded_allele_flip(true);
        let variants = vec![flipped];
        let temp = tempfile::tempdir().expect("temp dir");
        let path = temp.path().join("panel.roar");
        let coding = DatasetCodingMetadata::new(false, true, None);
        ParquetGenotypeRepository::build_dataset(&variants, panel.clone())
            .output_path(path.to_str().unwrap())
            .description("flipped-row planning")
            .rows_per_batch(1)
            .threads(1)
            .coding(coding)
            .build()
            .expect("panel");
        let repo = Arc::new(ParquetGenotypeRepository::new(&path).expect("open panel"));
        let fitted = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];
        let loaded = ParquetGenotypeRepository::process_block_from_metadata(
            &repo
                .plan_blocks(&BlockPlanRequest::new(10))
                .expect("blocks")[0],
        )
        .expect("decode")
        .into_iter()
        .next()
        .expect("row");
        assert!(
            loaded.encoded_allele_flip(),
            "the fixture must round-trip the flip flag"
        );

        let scope = level0_decode_scope(repo.as_ref(), &fitted).expect("scope");
        let filter = repo.build_sample_filter(&fitted);
        let ctx = empiroar_variant_ops::VariantQcGenotypeContext::new(
            DatasetGenotypeCoding::from_metadata(true),
            panel.len() as u32,
        );
        let mut scratch = ETXRoaringGenotype::new(String::new());
        let classified = classify_planned_variants(
            None,
            ctx,
            std::slice::from_ref(&loaded),
            &mut scratch,
            &scope,
        );
        assert!(
            !classified.called_monomorphic.contains(&loaded.variant_id),
            "planning treated a varying flipped row as called-monomorphic"
        );

        let prepared = prepare_level0_variant(
            loaded,
            DatasetGenotypeCoding::from_metadata(true),
            &scope,
            &filter,
        )
        .expect("prepare");
        assert!(
            !prepared.genotype.encoded_allele_flip(),
            "a prepared row must not still request a complement"
        );
        let mut fit = croaring::Bitmap::new();
        fit.add_many(&[0, 1, 2]);
        assert!(
            !called_dosages_have_zero_variance_in_scope(
                &prepared.genotype.hets,
                &prepared.genotype.encoded_homs,
                &prepared.missing,
                &fit,
            ),
            "ridge carriers treated a varying flipped row as called-monomorphic"
        );

        let mut matrix = Array2::zeros((fitted.len(), 1));
        crate::sparse_carrier::densify_variants_into_matrix(
            std::slice::from_ref(&prepared.genotype),
            fitted.len(),
            &mut matrix,
            DatasetGenotypeCoding::STANDARD,
            fitted.len() as u32,
        )
        .expect("densify");
        let dosages: Vec<f64> = matrix.column(0).iter().copied().collect();
        assert_eq!(
            dosages,
            vec![0.0, 2.0, 2.0],
            "densify did not keep the decoded fitted dosages"
        );
    }

    fn bitmap(indices: &[u32]) -> croaring::Bitmap {
        let mut out = croaring::Bitmap::new();
        out.add_many(indices);
        out
    }

    fn fit_of(n: u32) -> croaring::Bitmap {
        let mut fit = croaring::Bitmap::new();
        fit.add_range(0..n);
        fit
    }

    /// The production cardinality rule, including a carrier past the fit.
    #[test]
    fn zero_variance_in_scope_matches_regenie_called_dosages() {
        let fit = fit_of(8);
        let empty = bitmap(&[]);
        let called_missing = bitmap(&[0, 1]);
        let all_het = bitmap(&[2, 3, 4, 5, 6, 7]);
        let one_het = bitmap(&[2]);
        let all_missing = bitmap(&[0, 1, 2, 3, 4, 5, 6, 7]);
        let outside = bitmap(&[9]);
        // All reference, two missing. Called dosages are constant 0.
        assert!(called_dosages_have_zero_variance_in_scope(
            &empty,
            &empty,
            &called_missing,
            &fit,
        ));
        // All heterozygous among called samples. MAC is not zero.
        assert!(called_dosages_have_zero_variance_in_scope(
            &all_het,
            &empty,
            &called_missing,
            &fit,
        ));
        // All alternate among called samples.
        assert!(called_dosages_have_zero_variance_in_scope(
            &empty,
            &all_het,
            &called_missing,
            &fit,
        ));
        // Called dosages 0 and 1. A site constant only after mean imputation stays.
        assert!(!called_dosages_have_zero_variance_in_scope(
            &one_het,
            &empty,
            &called_missing,
            &fit,
        ));
        // No called sample. Not the REGENIE refusal.
        assert!(!called_dosages_have_zero_variance_in_scope(
            &empty,
            &empty,
            &all_missing,
            &fit,
        ));
        // A carrier past the fit does not count. The fitted called dosages stay 0.
        assert!(called_dosages_have_zero_variance_in_scope(
            &outside, &empty, &empty, &fit,
        ));
        // A called het inside the fit, plus a carrier past it, still varies.
        assert!(!called_dosages_have_zero_variance_in_scope(
            &one_het, &outside, &empty, &fit,
        ));
    }

    /// A carrier bit that is also missing does not count.
    #[test]
    fn overlapping_carrier_and_missing_does_not_count_as_called() {
        let fit = fit_of(4);
        let empty = bitmap(&[]);
        let overlap = bitmap(&[0]);
        assert!(called_dosages_have_zero_variance_in_scope(
            &overlap, &empty, &overlap, &fit,
        ));
        let called_het = bitmap(&[0, 1]);
        assert!(!called_dosages_have_zero_variance_in_scope(
            &called_het,
            &empty,
            &overlap,
            &fit,
        ));
    }

    /// All-missing on the fitted set is not a called-monomorphic drop. A
    /// flipped row that is constant after decode is. Missingness that removes
    /// the only fitted carrier is.
    #[test]
    fn planning_classifies_all_missing_and_decoded_constant_sites() {
        let panel: Vec<String> = (0..4).map(|i| format!("s{i}")).collect();
        let all_missing = make_variant("chr1:1000:A:T", &[], &[], &[0, 1, 2, 3]);
        let mut flipped_constant = make_variant("chr1:2000:A:T", &[], &[], &[]);
        flipped_constant.set_encoded_allele_is_alt(true);
        flipped_constant.set_encoded_allele_flip(true);
        // Its only carrier, s1, was masked, which stores s1 as missing and in
        // no carrier class. The called fitted dosages (s2, s3) are all 0.
        let missing_carrier = make_variant("chr1:3000:A:T", &[], &[], &[1]);
        let variants = vec![
            all_missing.clone(),
            flipped_constant.clone(),
            missing_carrier.clone(),
        ];
        let temp = tempfile::tempdir().expect("temp dir");
        let path = temp.path().join("panel.roar");
        ParquetGenotypeRepository::build_dataset(&variants, panel.clone())
            .output_path(path.to_str().unwrap())
            .description("planning edge cases")
            .rows_per_batch(variants.len())
            .threads(1)
            .coding(DatasetCodingMetadata::new(false, true, None))
            .build()
            .expect("panel");
        let repo = Arc::new(ParquetGenotypeRepository::new(&path).expect("open panel"));
        let loaded = ParquetGenotypeRepository::process_block_from_metadata(
            &repo
                .plan_blocks(&BlockPlanRequest::new(10))
                .expect("blocks")[0],
        )
        .expect("decode");
        let fitted = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];
        let scope = level0_decode_scope(repo.as_ref(), &fitted).expect("scope");
        let ctx = empiroar_variant_ops::VariantQcGenotypeContext::new(
            DatasetGenotypeCoding::from_metadata(true),
            panel.len() as u32,
        );
        let mut scratch = ETXRoaringGenotype::new(String::new());
        let classified = classify_planned_variants(None, ctx, &loaded, &mut scratch, &scope);
        assert!(
            !classified
                .called_monomorphic
                .contains(&all_missing.variant_id),
            "all-missing on the fitted set was dropped"
        );
        assert!(
            classified
                .called_monomorphic
                .contains(&flipped_constant.variant_id),
            "a flipped row constant after decode stayed in the plan"
        );
        assert!(
            classified
                .called_monomorphic
                .contains(&missing_carrier.variant_id),
            "a site whose only fitted carrier is missing stayed in the plan"
        );
    }

    /// QC counts the genotype sample set. A flipped row whose only alt call
    /// sits outside the fitted ids still has MAC on that larger set, so
    /// min_mac keeps it. The monomorphic rule, on the fitted ids, drops it.
    #[test]
    fn qc_keeps_a_flipped_site_that_is_constant_on_the_fitted_set() {
        let panel: Vec<String> = (0..4).map(|i| format!("s{i}")).collect();
        let mut flipped = make_variant("chr1:1000:A:T", &[], &[0], &[]);
        flipped.set_encoded_allele_is_alt(true);
        flipped.set_encoded_allele_flip(true);
        let variants = vec![flipped];
        let temp = tempfile::tempdir().expect("temp dir");
        let path = temp.path().join("panel.roar");
        ParquetGenotypeRepository::build_dataset(&variants, panel.clone())
            .output_path(path.to_str().unwrap())
            .description("qc versus fit scope")
            .rows_per_batch(1)
            .threads(1)
            .coding(DatasetCodingMetadata::new(false, true, None))
            .build()
            .expect("panel");
        let repo = Arc::new(ParquetGenotypeRepository::new(&path).expect("open panel"));
        let fitted = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];
        let mut thresholds = SampleSetVariantQcConfig::default();
        thresholds.min_mac = Some(1);
        let cohort = crate::cohort::WgrCohort {
            sample_set: IdentitySampleSet::from_indices(&[0, 1, 2, 3], "panel".to_string()),
            source_path: None,
            variant_qc: thresholds,
            variant_allowlist: None,
            variant_list_filter_source: None,
            variant_list_source: None,
        };
        let mut runner = DefaultWgrRunner::new()
            .with_genotype_ids(repo, fitted)
            .with_variant_filter(CohortVariantFilter::from_cohort(&cohort));
        let err = runner
            .plan_filtered_variant_ids(10, 0, 1)
            .expect_err("QC keeps the site and the fitted set then drops it");
        assert!(
            err.to_string().contains("called-monomorphic"),
            "unexpected planning error: {err}"
        );
    }

    #[test]
    fn matrix_conversion_imputes_missing_with_non_missing_mean() {
        let master_ids: Vec<String> = (0..6).map(|i| format!("s{i}")).collect();
        let variants = vec![
            make_variant("v1", &[1, 4], &[3], &[5]),
            make_variant("v2", &[2], &[0], &[1, 3]),
        ];

        let matrix = DefaultWgrRunner::convert_variants_to_matrix_static(
            &variants,
            &master_ids,
            DatasetGenotypeCoding::STANDARD,
            master_ids.len() as u32,
        )
        .expect("matrix conversion should succeed");

        // v1: non-missing values => [0,1,2,1,0] mean = 0.8, missing at idx=5.
        assert!((matrix[[5, 0]] - 0.8).abs() < 1e-12);
        // v2: non-missing values => [2,0,1,0] mean = 0.75, missings at idx=1,3.
        assert!((matrix[[1, 1]] - 0.75).abs() < 1e-12);
        assert!((matrix[[3, 1]] - 0.75).abs() < 1e-12);
    }

    #[test]
    fn sparse_carrier_densify_matches_dense_conversion() {
        let master_ids: Vec<String> = (0..10).map(|i| format!("s{i}")).collect();
        let variants = vec![
            make_variant("v1", &[1, 2, 5], &[9], &[8]),
            make_variant("v2", &[3], &[0, 7], &[4, 6]),
            make_variant("v3", &[2, 4], &[], &[]),
        ];

        let dense = DefaultWgrRunner::convert_variants_to_matrix_static(
            &variants,
            &master_ids,
            DatasetGenotypeCoding::STANDARD,
            master_ids.len() as u32,
        )
        .expect("dense conversion should succeed");

        let mut sparse_matrix = Array2::<f64>::zeros((master_ids.len(), variants.len()));
        crate::sparse_carrier::densify_variants_into_matrix(
            &variants,
            master_ids.len(),
            &mut sparse_matrix,
            DatasetGenotypeCoding::STANDARD,
            master_ids.len() as u32,
        )
        .expect("sparse densify should succeed");

        assert_matrices_equal(&dense, &sparse_matrix);
    }

    #[test]
    #[ignore = "Micro-benchmark smoke test for decode matrix paths"]
    fn benchmark_sparse_densify_vs_dense_conversion_smoke() {
        let n_samples = 20_000usize;
        let n_variants = 256usize;
        let master_ids: Vec<String> = (0..n_samples).map(|i| format!("s{i}")).collect();

        let mut variants = Vec::with_capacity(n_variants);
        for v in 0..n_variants {
            let mut hets = Vec::new();
            let mut homs = Vec::new();
            let mut missings = Vec::new();
            for i in 0..n_samples {
                if i % 257 == (v % 257) {
                    hets.push(i as u32);
                } else if i % 997 == (v % 997) {
                    homs.push(i as u32);
                } else if i % 1201 == (v % 1201) {
                    missings.push(i as u32);
                }
            }
            variants.push(make_variant(&format!("v{v}"), &hets, &homs, &missings));
        }

        let dense_start = std::time::Instant::now();
        let dense = DefaultWgrRunner::convert_variants_to_matrix_static(
            &variants,
            &master_ids,
            DatasetGenotypeCoding::STANDARD,
            n_samples as u32,
        )
        .expect("dense conversion should succeed");
        let dense_ms = dense_start.elapsed().as_millis();

        let mut sparse_matrix = Array2::<f64>::zeros((n_samples, n_variants));
        let sparse_start = std::time::Instant::now();
        crate::sparse_carrier::densify_variants_into_matrix(
            &variants,
            n_samples,
            &mut sparse_matrix,
            DatasetGenotypeCoding::STANDARD,
            n_samples as u32,
        )
        .expect("sparse densify should succeed");
        let sparse_ms = sparse_start.elapsed().as_millis();

        assert_matrices_equal(&dense, &sparse_matrix);
        eprintln!(
            "decode_dispatch_bench dense_ms={} sparse_carrier_ms={}",
            dense_ms, sparse_ms
        );
    }
}
