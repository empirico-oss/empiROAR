//! Private steps of `VariantFilterRunner::execute`.
//!
//! Output planning, streaming write, partial-mapping record, and success
//! finalization. The public `execute` entry stays on the parent.

use std::collections::HashSet;
use std::error::Error;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::sync_channel;
use std::sync::Arc;
use std::time::Instant;

use croaring::Bitmap;
use log::info;

use super::metadata::write_filtered_metadata_with_provenance;
use super::producer::run_producer;
use super::sink::read_existing_output_metadata;
use super::sink::{writer_stop, ChunkSink, FilterPipeline, ProcessedRow, WritePlan, WriterStop};
use super::{
    check_cancelled, dataset_coding_of, ExistingOutputMetadata, FilterProvenance, FilterStatsInfo,
    FilteringResult, InputContext, SinkResult, VariantFilterRunner, ALLOWLIST_DECODE_BLOCK_ROWS,
    DECODE_PREFETCH_DEPTH, WRITER_ABORTED, WRITER_GONE,
};
use crate::convert_filters::{ConvertVariantFilter, FilterCriteria};
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};
use empiroar_genotype_io::parquet_utils::{make_genotypes_schema, ChromosomeFileMapping};
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use empiroar_identity::variant_source::{
    InlineIds, ResolvedVariantList, SampleSetBinding, VariantSourceResolver,
};
use empiroar_storage::{StorageBackend, WriteMode};

impl VariantFilterRunner {
    pub(super) fn prepare_output_plan(
        &self,
        storage: &dyn StorageBackend,
    ) -> Result<WritePlan, Box<dyn Error>> {
        info!("Validating output path...");
        info!(
            "  - Genotype compression: {}",
            self.config.genotype_compression
        );
        self.validate_output_path()?;

        storage
            .create_dir_all(&self.config.output_path)
            .map_err(|e| {
                format!(
                    "Failed to create output path '{}': {}",
                    self.config.output_path, e
                )
            })?;

        let existing_metadata = read_existing_output_metadata(storage, &self.config.output_path)?;

        let mut skip_chroms = HashSet::new();
        if self.write_mode == WriteMode::AppendSkipExisting {
            if let Some(existing) = existing_metadata.as_ref() {
                for mapping in &existing.file_mappings {
                    skip_chroms.insert(mapping.chrom.clone());
                }
            }
        }

        info!(
            "Write plan: mode={}, metadata_exists={}",
            self.write_mode,
            existing_metadata.is_some()
        );

        Ok(WritePlan {
            existing_metadata,
            skip_chroms,
        })
    }

    pub(super) fn load_input_context(
        &self,
        input_repo: &ParquetGenotypeRepository,
        existing_output_metadata: Option<&ExistingOutputMetadata>,
    ) -> Result<InputContext, Box<dyn Error>> {
        info!("Loading input dataset from: {}", self.config.input_path);
        let source_sample_ids = input_repo.metadata.sample_ids.clone();
        let original_sample_count = source_sample_ids.len();
        info!(
            "Loaded dataset with {} samples and {} variants",
            original_sample_count, input_repo.metadata.total_entity_count
        );

        let (filtered_sample_ids, include_count, exclude_count, excluded_ids) =
            self.resolve_sample_filtering(&source_sample_ids)?;
        if let Some(existing) = existing_output_metadata {
            if self.write_mode == WriteMode::AppendSkipExisting
                && existing.sample_ids != filtered_sample_ids
            {
                return Err(
                    "append-skip-existing requires output dataset sample_ids to match the current filtered sample set."
                        .into(),
                );
            }
        }

        let qc_sample_ids =
            self.resolve_qc_sample_set(&source_sample_ids, &filtered_sample_ids, &excluded_ids)?;

        Ok(InputContext {
            original_sample_count,
            source_sample_ids,
            filtered_sample_ids,
            include_count,
            exclude_count,
            qc_sample_ids,
            coding: input_repo.metadata.coding(),
        })
    }

    pub(super) fn build_filter_pipeline(
        &self,
        input_repo: &ParquetGenotypeRepository,
        input_context: &InputContext,
        variant_list: Option<&ResolvedVariantList>,
    ) -> Result<FilterPipeline, Box<dyn Error>> {
        let loaded_variant_ids = self.variant_id_allowlist(variant_list);

        let count_ids = input_context
            .qc_sample_ids
            .as_deref()
            .unwrap_or(input_context.filtered_sample_ids.as_slice());
        let variant_filter = ConvertVariantFilter::new_with_variant_ids(
            loaded_variant_ids.clone(),
            self.config.thresholds(),
            self.config.min_hwe_pvalue,
            Some(count_ids),
            &input_context.source_sample_ids,
        )?;

        let regions = (!self.config.regions.is_empty()).then(|| {
            self.config
                .regions
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
        });
        // A region-only run still writes filter stats and provenance.
        let criteria = match variant_filter.as_ref() {
            Some(filter) => {
                let mut criteria = filter.get_filter_criteria();
                criteria.variant_list_file = self.config.variant_list_file.clone();
                criteria.regions = regions;
                Some(criteria)
            }
            None => regions.map(|regions| FilterCriteria {
                regions: Some(regions),
                ..FilterCriteria::default()
            }),
        };

        let selection_plan = (loaded_variant_ids.is_some() || !self.config.regions.is_empty())
            .then(|| {
                VariantSelectionPlan::new(
                    None,
                    self.config.regions.clone(),
                    loaded_variant_ids
                        .as_ref()
                        .map(|ids| ids.iter().cloned().collect()),
                )
            });

        let needs_sample_remap =
            input_context.filtered_sample_ids != input_context.source_sample_ids;
        let sample_filter = if needs_sample_remap {
            Some(Arc::new(
                input_repo.build_sample_filter(&input_context.filtered_sample_ids),
            ))
        } else {
            None
        };

        Ok(FilterPipeline {
            variant_filter: variant_filter.map(Arc::new),
            sample_filter,
            criteria,
            selection_plan,
        })
    }

    pub(super) fn run_streaming_pipeline(
        &self,
        input_repo: &dyn GenotypeRepository,
        pipeline: &FilterPipeline,
        decode_scope: &Bitmap,
        write_plan: WritePlan,
        storage: Arc<dyn StorageBackend>,
        input_context: &InputContext,
    ) -> Result<SinkResult, Box<dyn Error>> {
        let layout = self.config.shard_write_options();
        let sink = ChunkSink::new(
            self.config.output_path.clone(),
            layout,
            Arc::clone(&storage),
            make_genotypes_schema(),
            write_plan,
            self.write_mode,
        );
        // Part size is the writer threshold. It is not the decode block.
        // An allowlist uses one row group per block: `row_group_aligned` treats
        // the request size as a lower bound, so a part-sized request would
        // decode several row groups into each of the prefetch and channel slots.
        // `count_selected_variants` stays off. It rewrites the planned row count
        // and would make the opened-row denominator the selected count.
        // Position-pruned row groups never enter the plan. Opened-row rejection
        // counts are the stored footer count minus the rows the RowFilter returns.
        let allowlist = pipeline
            .selection_plan
            .as_ref()
            .is_some_and(|plan| plan.variant_id_set().is_some());
        let block_size = if allowlist {
            ALLOWLIST_DECODE_BLOCK_ROWS
        } else {
            (self.config.rows_per_batch * self.config.batches_per_file).max(1)
        };
        let request = BlockPlanRequest::new(block_size)
            .with_selection_plan_opt(pipeline.selection_plan.as_ref())
            .with_decode_scope(decode_scope)
            .row_group_aligned(allowlist);
        let block_metadata = input_repo.plan_blocks(&request)?;

        // Offload the sink (parquet write + zstd re-compress + object I/O) to a
        // dedicated thread so decode/filter of later blocks overlaps the write
        // of earlier ones. The producer streams filtered rows over a bounded
        // channel. `abort` tells the writer to keep mappings for parts already
        // finalized and drop the open part. A normal close returns the sink result.
        let (writer_tx, writer_rx) =
            sync_channel::<Vec<ProcessedRow>>(DECODE_PREFETCH_DEPTH.max(1));
        let abort = Arc::new(AtomicBool::new(false));
        let writer_abort = Arc::clone(&abort);
        let writer_handle = std::thread::spawn(move || -> Result<SinkResult, WriterStop> {
            let mut sink = sink;
            while let Ok(processed) = writer_rx.recv() {
                if let Err((message, mappings)) = sink.sink_processed(processed) {
                    // The error already harvested uploaded parts. Drop the open
                    // part: a footer without a mapping is overwritten by append
                    // resume.
                    return Err(WriterStop {
                        message,
                        finalized_mappings: mappings,
                    });
                }
            }
            if writer_abort.load(Ordering::SeqCst) {
                Err(writer_stop(WRITER_ABORTED.to_string(), sink))
            } else {
                // A close that fails after an earlier part was uploaded must
                // still return that part's mapping. Dropping it makes append
                // resume treat the chromosome as absent and overwrite the part.
                match sink.close_keeping_finalized() {
                    Ok(sink_result) => Ok(sink_result),
                    Err((message, mappings)) => Err(WriterStop {
                        message,
                        finalized_mappings: mappings,
                    }),
                }
            }
        });

        let produce_result = run_producer(
            &writer_tx,
            input_repo,
            pipeline,
            &dataset_coding_of(input_context),
            decode_scope,
            block_metadata,
            block_size,
        );

        // Signal the writer to finalize-for-cancellation before releasing the
        // channel, so the "abort" flag is visible once `recv` observes the
        // closed channel (store is sequenced-before the sender drop).
        if produce_result.is_err() {
            abort.store(true, Ordering::SeqCst);
        }
        drop(writer_tx);

        let writer_result = writer_handle
            .join()
            .map_err(|_| -> Box<dyn Error> { "variant-filter writer thread panicked".into() })?;

        let stop = match produce_result {
            Ok(()) => match writer_result {
                Ok(sink_result) => return Ok(sink_result),
                Err(stop) => stop,
            },
            Err(produce_err) => {
                // When production failed only because the writer died first, the
                // producer's error is the generic `WRITER_GONE` send failure;
                // surface the writer's concrete error instead.
                match writer_result {
                    Err(stop)
                        if produce_err.to_string().as_str() == WRITER_GONE
                            && stop.message != WRITER_ABORTED =>
                    {
                        stop
                    }
                    Err(stop) if produce_err.to_string().as_str() != WRITER_GONE => WriterStop {
                        message: produce_err.to_string(),
                        finalized_mappings: stop.finalized_mappings,
                    },
                    _ => WriterStop {
                        message: produce_err.to_string(),
                        finalized_mappings: Vec::new(),
                    },
                }
            }
        };
        // A chromosome change already finalized the previous part. Record that
        // mapping before returning the error so an append resume skips the
        // chromosome. The description marks the write as unfinished.
        if let Err(record_err) = self.record_finalized_mappings(
            input_context,
            pipeline.criteria.clone(),
            &stop.finalized_mappings,
            storage.as_ref(),
        ) {
            return Err(format!(
                "{}; partial output was not recorded: {record_err}",
                stop.message
            )
            .into());
        }
        Err(stop.message.into())
    }

    /// Write mappings a failed run already finalized. No-op when nothing was
    /// finalized, which is a failure before the first completed part.
    fn record_finalized_mappings(
        &self,
        input_context: &InputContext,
        criteria: Option<FilterCriteria>,
        mappings: &[ChromosomeFileMapping],
        storage: &dyn StorageBackend,
    ) -> Result<(), Box<dyn Error>> {
        if mappings.is_empty() {
            return Ok(());
        }
        let provenance = self.partial_provenance(input_context, criteria);
        write_filtered_metadata_with_provenance(
            storage,
            &self.config.output_path,
            &input_context.filtered_sample_ids,
            &format!(
                "{} (partial output; run did not finish)",
                self.config.description
            ),
            provenance,
            None,
            mappings.to_vec(),
            input_context.coding,
            self.write_mode,
        )?;
        Ok(())
    }

    fn partial_provenance(
        &self,
        input_context: &InputContext,
        criteria: Option<FilterCriteria>,
    ) -> FilterProvenance {
        FilterProvenance {
            source_path: self.config.input_path.clone(),
            original_sample_count: input_context.original_sample_count,
            filtered_sample_count: input_context.filtered_sample_ids.len(),
            include_samples_file: self.config.include_samples_file.clone(),
            include_samples_count: input_context.include_count,
            exclude_samples_file: self.config.exclude_samples_file.clone(),
            exclude_samples_count: input_context.exclude_count,
            variant_qc_criteria: criteria,
            qc_samples_file: self.config.qc_samples_file.clone(),
            variant_filter_stats: None,
            filtered_at_utc: chrono::Utc::now().to_rfc3339(),
            package_version: empiroar_runtime::package_version().to_string(),
        }
    }

    pub(super) fn finalize(
        &self,
        input_context: InputContext,
        criteria: Option<FilterCriteria>,
        sink_result: SinkResult,
        storage: Arc<dyn StorageBackend>,
        start_time: Instant,
    ) -> Result<FilteringResult, Box<dyn Error>> {
        // Sink close can block while finishing a valid footer. Recheck at the
        // publication boundary before committing success metadata.
        check_cancelled()?;
        let SinkResult {
            mappings: new_file_mappings,
            stats: aggregated_stats,
            total_written_new,
            skipped_existing,
        } = sink_result;
        let has_variant_filters = criteria.is_some();

        if total_written_new == 0
            && !(self.write_mode == WriteMode::AppendSkipExisting && skipped_existing > 0)
        {
            // A `sample` run reaches this path when its selection keeps nothing;
            // point at the sampling knobs rather than the QC filter criteria.
            if let Some(prov) = &self.config.sample_provenance {
                if let Some(p) = prov.requested_fraction {
                    return Err(format!(
                        "No variants were sampled: Bernoulli --fraction {} kept 0 of {} \
                         input variants. Raise --fraction or change --seed.",
                        p, prov.total_variants
                    )
                    .into());
                }
                return Err(format!(
                    "No variants were sampled: --count selected 0 of {} input variants. \
                     Raise --count or check the input dataset.",
                    prov.total_variants
                )
                .into());
            }
            return Err("No variants remain after filtering. Check filter criteria.".into());
        }

        let provenance = FilterProvenance {
            source_path: self.config.input_path.clone(),
            original_sample_count: input_context.original_sample_count,
            filtered_sample_count: input_context.filtered_sample_ids.len(),
            include_samples_file: self.config.include_samples_file.clone(),
            include_samples_count: input_context.include_count,
            exclude_samples_file: self.config.exclude_samples_file.clone(),
            exclude_samples_count: input_context.exclude_count,
            variant_qc_criteria: criteria,
            qc_samples_file: self.config.qc_samples_file.clone(),
            variant_filter_stats: if has_variant_filters {
                Some(FilterStatsInfo::from(&aggregated_stats))
            } else {
                None
            },
            filtered_at_utc: chrono::Utc::now().to_rfc3339(),
            package_version: empiroar_runtime::package_version().to_string(),
        };

        // Commit this run's new mappings race-free via CAS; the
        // commit re-reads fresh state on each attempt, merges via the shared
        // `merge_metadata_state`, and returns the authoritative post-merge count
        // derived from deduped `row_count`. Deriving there (single merge
        // authority) is what makes re-runs idempotent — re-committing the same
        // part paths converges rather than double-counting.
        let coding = input_context.coding;
        // Complete sample provenance (if this is a `sample` run) from the
        // write mappings: the selected count and its per-chromosome breakdown
        // are only known once rows have landed.
        let sample_provenance = self.config.sample_provenance.clone().map(|mut sp| {
            let mut by_chrom: std::collections::BTreeMap<String, usize> =
                std::collections::BTreeMap::new();
            for mapping in &new_file_mappings {
                *by_chrom.entry(mapping.chrom.clone()).or_default() += mapping.row_count;
            }
            sp.selected_count = total_written_new;
            sp.selected_by_chrom = by_chrom;
            sp
        });

        let total_variants_output = write_filtered_metadata_with_provenance(
            storage.as_ref(),
            &self.config.output_path,
            &input_context.filtered_sample_ids,
            &self.config.description,
            provenance,
            sample_provenance,
            new_file_mappings,
            coding,
            self.write_mode,
        )?;
        let total_input = if has_variant_filters {
            aggregated_stats.total_input
        } else {
            total_variants_output
        };

        let elapsed = start_time.elapsed();
        Ok(FilteringResult {
            total_samples_input: input_context.original_sample_count,
            total_samples_output: input_context.filtered_sample_ids.len(),
            total_variants_input: total_input,
            total_variants_output,
            filter_stats: if has_variant_filters {
                Some(aggregated_stats)
            } else {
                None
            },
            elapsed_seconds: elapsed.as_secs_f64(),
        })
    }

    /// Resolve `--variant-list` (a file, an `ld-prune` root, or one of its
    /// partitions; local or remote). `None` without a list, or when in-memory
    /// ids (e.g. `sample` count mode) take precedence, so no list is read.
    pub(super) fn resolve_variant_list(
        &self,
    ) -> Result<Option<Arc<ResolvedVariantList>>, Box<dyn Error>> {
        if self.config.variant_ids.is_some() {
            return Ok(None);
        }
        let Some(value) = self.config.variant_list_file.as_deref() else {
            return Ok(None);
        };
        check_cancelled()?;
        let list = VariantSourceResolver::for_value(value, "--variant-list")?.resolve(
            value,
            &SampleSetBinding::Cohort,
            InlineIds::Rejected,
            "--variant-list",
        )?;
        check_cancelled()?;
        Ok(Some(list))
    }

    pub(super) fn variant_id_allowlist(
        &self,
        variant_list: Option<&ResolvedVariantList>,
    ) -> Option<HashSet<String>> {
        match (&self.config.variant_ids, variant_list) {
            (Some(ids), _) => Some(ids.clone()),
            (None, Some(list)) => Some(list.id_strs().map(str::to_string).collect()),
            (None, None) => None,
        }
    }
}
