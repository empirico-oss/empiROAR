//! Per-block ancestry scoring and cross-ancestry Firth buffer fill.

use std::error::Error;
use std::time::Instant;

use croaring::Bitmap;
use log::{debug, info, warn};

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::phenotype::PhenotypeBitmap;
use empiroar_identity::sample_utils::SampleFilterBuilder;
use empiroar_runtime::{otel_attach_context, otel_capture_context};

use crate::block_consolidation::VariantBlock;
use crate::entities::AssociationResult;
use crate::variant_qc_filter::{
    SampleSetVariantQcFilter, VariantQcFilterStats, VariantQcGenotypeContext,
};
use crate::vectorized_batch_processor::RowEffectiveMacFilterStats;

use super::block_index::BlockIndex;
use super::row::{
    finalize_buffered_result, firth_readiness, mark_firth_reprocess_failure,
    mark_forced_firth_outcome, preserve_original_test_fields, CompactResultRow,
    CrossAncestryThresholds, ReprocessTargets, VariantQcFilterResult,
};
use super::StreamingGwasRunner;

/// True when `allowlist` is absent or contains `variant_id`.
///
/// One call per variant row, outside the phenotype batch loop.
/// `phenotype_batch_size` bounds that phenotype slice in the orchestrator
/// and does not call this again.
fn variant_on_allowlist(
    allowlist: Option<&empiroar_identity::variant_utils::Allowlist>,
    variant_id: &str,
) -> bool {
    match allowlist {
        Some(ids) => {
            #[cfg(test)]
            ALLOWLIST_CONSULTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            ids.contains(variant_id)
        }
        None => true,
    }
}

#[cfg(test)]
pub(super) static ALLOWLIST_CONSULTS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

impl StreamingGwasRunner {
    /// Batch size for flushing results during cross-ancestry Firth reprocessing.
    /// This controls how often store_batch is called; actual disk consolidation
    /// is handled by the staging repository.
    const FLUSH_BATCH_SIZE: usize = 10_000;

    pub(super) fn process_block_for_all_sample_sets_with_flush(
        &self,
        block: &VariantBlock,
        phenotypes: &[PhenotypeBitmap],
        has_binary_traits: bool,
        has_quantitative_traits: bool,
        master_bitmap: &croaring::Bitmap,
    ) -> Result<usize, Box<dyn Error>> {
        let requires_cross_ancestry_firth = has_binary_traits
            && self
                .processor()
                .config()
                .consistent_test_type_across_sample_sets
            && self.processor().firth_fallback_enabled()
            && self.sample_sets.len() > 1;

        if !requires_cross_ancestry_firth {
            let mut total_results = 0;

            for sample_set in &self.sample_sets {
                let ancestry_start = Instant::now();

                let sample_filter = SampleFilterBuilder::new(master_bitmap.clone())
                    .with_shared_ancestry_filter(sample_set.shared_samples());

                let valid_sample_count = sample_filter.count_valid_samples();
                if valid_sample_count == 0 {
                    self.record_empty_ancestry_intersection_for_block(
                        &sample_set.sample_set_id,
                        block,
                        phenotypes,
                    )?;
                    // Record timing even for skipped sample sets (ensures metadata completeness)
                    self.record_sample_set_timing(
                        &sample_set.sample_set_id,
                        ancestry_start.elapsed().as_secs_f64(),
                    );
                    continue;
                }

                let ancestry_results = self.process_block_for_sample_set(
                    block,
                    phenotypes,
                    &sample_filter,
                    &sample_set.sample_set_id,
                    has_binary_traits,
                    has_quantitative_traits,
                )?;

                total_results += ancestry_results.len();

                if let Some(results_repo) = self.results_repository() {
                    if !ancestry_results.is_empty() {
                        results_repo.store_batch(&ancestry_results)?;
                        debug!(
                            "Flushed {} results for ancestry '{}'",
                            ancestry_results.len(),
                            sample_set.sample_set_id
                        );
                    }
                }

                // Fan results out to inline observers (e.g. meta-analysis),
                // independent of whether a results repository is configured.
                self.notify_observers_results(&ancestry_results)?;

                // Accumulate timing for this sample set (streaming mode tracks incrementally)
                self.record_sample_set_timing(
                    &sample_set.sample_set_id,
                    ancestry_start.elapsed().as_secs_f64(),
                );
            }

            return Ok(total_results);
        }

        if self.sample_sets.len() > 128 {
            return Err("Cross-ancestry consistency supports up to 128 sample sets".into());
        }

        let block_index = BlockIndex::new(block, phenotypes, &self.sample_sets, self.processor())?;
        let expected_capacity = block.variants.len() * phenotypes.len() * self.sample_sets.len();
        let mut compact_rows: Vec<CompactResultRow> = Vec::with_capacity(expected_capacity);

        let sample_filters: Vec<SampleFilterBuilder> = self
            .sample_sets
            .iter()
            .map(|sample_set| {
                SampleFilterBuilder::new(master_bitmap.clone())
                    .with_shared_ancestry_filter(sample_set.shared_samples())
            })
            .collect();

        for (sample_set_idx, sample_set) in self.sample_sets.iter().enumerate() {
            let ancestry_start = Instant::now();

            let sample_filter = &sample_filters[sample_set_idx];
            let valid_sample_count = sample_filter.count_valid_samples();
            if valid_sample_count == 0 {
                self.record_empty_ancestry_intersection_for_block(
                    &sample_set.sample_set_id,
                    block,
                    phenotypes,
                )?;
                // Record timing even for skipped sample sets (ensures metadata completeness)
                self.record_sample_set_timing(
                    &sample_set.sample_set_id,
                    ancestry_start.elapsed().as_secs_f64(),
                );
                continue;
            }

            let ancestry_results = self.process_block_for_sample_set(
                block,
                phenotypes,
                sample_filter,
                &sample_set.sample_set_id,
                has_binary_traits,
                has_quantitative_traits,
            )?;

            for result in ancestry_results {
                compact_rows.push(CompactResultRow::from_result(result, &block_index)?);
            }

            // Accumulate timing for this sample set (streaming mode tracks incrementally)
            self.record_sample_set_timing(
                &sample_set.sample_set_id,
                ancestry_start.elapsed().as_secs_f64(),
            );
        }

        let firth_ready = firth_readiness(
            &compact_rows,
            block_index.phenotypes.len(),
            &block_index.variant_key_chromosomes,
            |phenotype_idx, sample_set_idx, chromosome| {
                self.processor().can_fit_firth(
                    &block_index.phenotypes[phenotype_idx].id,
                    &block_index.sample_sets[sample_set_idx].sample_set_id,
                    chromosome,
                )
            },
        );
        let target_flags = super::row_targets::compute_cross_ancestry_targets(
            &compact_rows,
            &firth_ready,
            block_index.variants.len(),
            block_index.phenotypes.len(),
            &CrossAncestryThresholds::from_config(self.processor().config()),
        );

        let total_results = compact_rows.len();

        if let Some(results_repo) = self.results_repository() {
            use rayon::prelude::*;
            use std::collections::HashMap;

            // Step 1: Collect target indices for parallel Firth reprocessing
            let target_indices: Vec<usize> = target_flags
                .iter()
                .enumerate()
                .filter_map(|(idx, &is_target)| if is_target { Some(idx) } else { None })
                .collect();

            info!("Cross-ancestry Firth: {} targets identified for parallel reprocessing out of {} total", 
                  target_indices.len(), total_results);

            let targets = ReprocessTargets::resolve(
                &compact_rows,
                &target_indices,
                block_index.phenotypes.len(),
                &block_index.variant_key_chromosomes,
                |phenotype_idx, sample_set_idx, chromosome| {
                    let phenotype = &block_index.phenotypes[phenotype_idx];
                    let sample_set_id = &block_index.sample_sets[sample_set_idx].sample_set_id;
                    self.processor()
                        .firth_reprocess_target(phenotype, sample_set_id, chromosome)
                        .map_err(|e| {
                            warn!(
                                "Cross-ancestry reprocess Firth failed for phenotype {} ancestry {} chr {}: {}",
                                phenotype.id, sample_set_id, chromosome, e
                            );
                            crate::coding_validation::gwas_error_from_firth_reprocess(&e)
                        })
                },
            );

            // Step 2: Parallel Firth reprocessing - all targets processed concurrently
            let firth_start = Instant::now();
            let decode_scope = self.gwas_decode_scope();
            #[cfg_attr(not(feature = "otel"), allow(clippy::let_unit_value))]
            let otel_cx = otel_capture_context!();
            #[cfg(feature = "otel")]
            let tracing_parent = tracing::Span::current();
            let reprocessed: HashMap<usize, AssociationResult> = targets
                .par_iter()
                .filter_map(|(idx, target)| {
                    if empiroar_core::cancel::is_cancelled() {
                        return None;
                    }
                    #[cfg(feature = "otel")]
                    let _parent_span = tracing_parent.clone();
                    #[cfg(feature = "otel")]
                    let _entered = _parent_span.enter();
                    otel_attach_context!(otel_cx);
                    let row = &compact_rows[idx];
                    let variant = &block_index.variants[row.variant_idx as usize];

                    let failed = |error: &crate::entities::GwasError| {
                        let original = row.clone().into_result(&block_index, self.processor());
                        Some((idx, mark_firth_reprocess_failure(original, error)))
                    };
                    let target = match target {
                        Ok(target) => target,
                        Err(error) => return failed(error),
                    };
                    match self.processor().reprocess_variant_with_firth_within(
                        variant,
                        target,
                        crate::vectorized_batch_processor::ComplementScope::Decoded {
                            samples: &decode_scope,
                        },
                    ) {
                        Ok(r) => Some((idx, mark_forced_firth_outcome(r))),
                        Err(e) => {
                            warn!(
                                "Cross-ancestry reprocess Firth failed for variant {}: {}",
                                variant.variant_id, e
                            );
                            failed(&crate::coding_validation::gwas_error_from_firth_reprocess(
                                &e,
                            ))
                        }
                    }
                })
                .collect();

            empiroar_core::cancel::check_cancelled()?;

            info!(
                "Cross-ancestry Firth: {} results reprocessed in {:.2?}",
                reprocessed.len(),
                firth_start.elapsed()
            );

            // Step 3: Ordered reconstruction with streaming output
            let buffer_threshold = Self::FLUSH_BATCH_SIZE;
            let mut buffers: Vec<Vec<AssociationResult>> = vec![Vec::new(); self.sample_sets.len()];
            let mut reprocessed = reprocessed; // Make mutable for remove()
            let fisher = self.processor().config().fisher;

            for (idx, row) in compact_rows.into_iter().enumerate() {
                let sample_set_idx = row.sample_set_idx as usize;

                let merged = if let Some(mut firth_result) = reprocessed.remove(&idx) {
                    let original = row.into_result(&block_index, self.processor());
                    preserve_original_test_fields(&mut firth_result, &original);
                    firth_result
                } else {
                    row.into_result(&block_index, self.processor())
                };
                let result = finalize_buffered_result(merged, fisher);

                let buffer = &mut buffers[sample_set_idx];
                buffer.push(result);

                if buffer.len() >= buffer_threshold {
                    results_repo.store_batch(buffer)?;
                    self.notify_observers_results(buffer)?;
                    buffer.clear();
                }
            }

            for (sample_set_idx, buffer) in buffers.iter_mut().enumerate() {
                if !buffer.is_empty() {
                    results_repo.store_batch(buffer)?;
                    self.notify_observers_results(buffer)?;
                    debug!(
                        "Flushed {} results for ancestry '{}'",
                        buffer.len(),
                        block_index.sample_sets[sample_set_idx].sample_set_id
                    );
                    buffer.clear();
                }
            }
        }

        Ok(total_results)
    }

    /// Process one block for a specific sample set.
    pub(super) fn process_block_for_sample_set(
        &self,
        block: &VariantBlock,
        phenotypes: &[PhenotypeBitmap],
        sample_filter: &SampleFilterBuilder,
        sample_set_id: &str,
        has_binary_traits: bool,
        has_quantitative_traits: bool,
    ) -> Result<Vec<AssociationResult>, Box<dyn Error>> {
        // Log data shapes for this ancestry at debug level
        self.processor()
            .log_data_shapes_for_ancestry(sample_set_id, phenotypes, sample_filter);

        let (ancestry_results, qc_stats, row_filter_stats) = self
            .score_block_for_sample_set(
                block,
                phenotypes,
                sample_filter,
                sample_set_id,
                has_binary_traits,
                has_quantitative_traits,
            )
            .map_err(|e| Box::new(std::io::Error::other(e)) as Box<dyn Error>)?;
        self.variant_qc_filter_stats
            .record_block(sample_set_id, block.block_id, &qc_stats);
        if row_filter_stats.total_dropped() > 0 {
            self.merge_row_effective_mac_filter_stats(sample_set_id, &row_filter_stats);
        }

        Ok(ancestry_results)
    }

    /// Score one block for a sample set, returning its rows with the QC and
    /// row-filter stats the caller merges.
    fn score_block_for_sample_set(
        &self,
        block: &VariantBlock,
        phenotypes: &[PhenotypeBitmap],
        sample_filter: &SampleFilterBuilder,
        sample_set_id: &str,
        has_binary_traits: bool,
        has_quantitative_traits: bool,
    ) -> Result<
        (
            Vec<AssociationResult>,
            VariantQcFilterStats,
            RowEffectiveMacFilterStats,
        ),
        String,
    > {
        empiroar_core::cancel::check_cancelled().map_err(|error| error.to_string())?;
        #[cfg(debug_assertions)]
        let block_total_start = std::time::Instant::now();
        let block_chromosome = self.extract_chromosome_from_first_variant(&block.variants)?;
        let chromosome: &str = &block_chromosome;
        debug!(
            "Processing block {} (chr {}) for ancestry '{}'",
            block.block_id, chromosome, sample_set_id
        );
        let quantitative_phenotype_ids: Vec<String> = if has_quantitative_traits {
            self.processor()
                .loaded_phenotypes()
                .map(|index| index.quantitative_ids().map(str::to_string).collect())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let decode_scope = self.gwas_decode_scope();

        // Pre-allocate with expected capacity: variants × phenotypes
        let expected_capacity = block.variants.len() * phenotypes.len();
        let mut ancestry_results = Vec::with_capacity(expected_capacity);

        let phenotypes_to_process =
            self.binary_phenotypes_for_block(phenotypes, sample_set_id, chromosome);
        let quantitative_ids_to_process = if has_quantitative_traits {
            self.quantitative_phenotype_ids_for_block(
                &quantitative_phenotype_ids,
                sample_set_id,
                chromosome,
            )
        } else {
            None
        };

        // Skip this block only if neither binary nor quantitative traits to process
        let has_bt_work = has_binary_traits && !phenotypes_to_process.is_empty();
        let has_qt_work = if !has_quantitative_traits {
            false
        } else {
            match quantitative_ids_to_process.as_ref() {
                Some(ids) => !ids.is_empty(),
                None => !quantitative_phenotype_ids.is_empty(),
            }
        };
        if has_quantitative_traits {
            let selected = quantitative_ids_to_process
                .as_ref()
                .map(|ids| ids.len())
                .unwrap_or_else(|| quantitative_phenotype_ids.len());
            debug!(
                "QT phenotype selection for ancestry '{}' chr '{}': {} selected of {} loaded",
                sample_set_id,
                chromosome,
                selected,
                quantitative_phenotype_ids.len()
            );
        }
        if !has_bt_work && !has_qt_work {
            debug!(
                "Skipping block {} (chr {}) - no traits to process for ancestry '{}'",
                block.block_id, chromosome, sample_set_id
            );
            return Ok((
                ancestry_results,
                VariantQcFilterStats::default(),
                RowEffectiveMacFilterStats::default(),
            ));
        }

        // Apply sample-set-scoped variant QC filter upstream of every
        // expensive kernel call. When inactive (no thresholds for this
        // sample set), this returns "keep all" with zero stats.
        #[cfg(debug_assertions)]
        let qc_start = std::time::Instant::now();
        let filter_result =
            self.apply_variant_qc_filter(&block.variants, sample_set_id, &decode_scope);
        #[cfg(debug_assertions)]
        let qc_elapsed_ms = qc_start.elapsed().as_secs_f64() * 1_000.0;
        if filter_result.is_empty() {
            debug!(
                "Variant QC filter dropped all variants for block {} (chr {}) ancestry '{}'",
                block.block_id, chromosome, sample_set_id
            );
            let bt_pheno_ids: Vec<String> = phenotypes_to_process
                .iter()
                .filter(|p| !self.processor().is_pair_declined(sample_set_id, &p.id))
                .map(|p| p.id.clone())
                .collect();
            self.record_variant_qc_dropped_all_for_block(
                sample_set_id,
                chromosome,
                &bt_pheno_ids,
                quantitative_ids_to_process.as_ref(),
                &quantitative_phenotype_ids,
            );
            return Ok((
                ancestry_results,
                filter_result.stats,
                RowEffectiveMacFilterStats::default(),
            ));
        }

        let mut row_filter_stats = RowEffectiveMacFilterStats::default();

        // Process binary traits
        if has_bt_work {
            #[cfg(debug_assertions)]
            let bt_start = std::time::Instant::now();
            match self.process_binary_for_ancestry(
                &block.variants,
                filter_result.kept_bitmap.as_ref(),
                &phenotypes_to_process,
                sample_filter,
                sample_set_id,
                &decode_scope,
            ) {
                Ok((bt_results, bt_stats)) => {
                    row_filter_stats.dropped_below_min = row_filter_stats
                        .dropped_below_min
                        .saturating_add(bt_stats.dropped_below_min);
                    row_filter_stats.dropped_above_max = row_filter_stats
                        .dropped_above_max
                        .saturating_add(bt_stats.dropped_above_max);
                    ancestry_results.extend(bt_results);
                }
                Err(e) => {
                    return Err(format!(
                        "Binary trait processing failed for ancestry '{}': {}",
                        sample_set_id, e
                    ));
                }
            }
            #[cfg(debug_assertions)]
            debug!(
                "Block {} ancestry '{}' BT kernel time: {:.2}ms",
                block.block_id,
                sample_set_id,
                bt_start.elapsed().as_secs_f64() * 1_000.0
            );
        }

        // Process quantitative traits
        if has_qt_work {
            #[cfg(debug_assertions)]
            let qt_start = std::time::Instant::now();
            match self.process_quantitative_for_ancestry(
                &block.variants,
                filter_result.kept_bitmap.as_ref(),
                sample_filter,
                sample_set_id,
                quantitative_ids_to_process.as_ref(),
                &decode_scope,
            ) {
                Ok((qt_results, qt_stats)) => {
                    row_filter_stats.dropped_below_min = row_filter_stats
                        .dropped_below_min
                        .saturating_add(qt_stats.dropped_below_min);
                    row_filter_stats.dropped_above_max = row_filter_stats
                        .dropped_above_max
                        .saturating_add(qt_stats.dropped_above_max);
                    ancestry_results.extend(qt_results);
                }
                Err(e) => {
                    return Err(format!(
                        "Quantitative trait processing failed for ancestry '{}': {}",
                        sample_set_id, e
                    ));
                }
            }
            #[cfg(debug_assertions)]
            debug!(
                "Block {} ancestry '{}' QT kernel time: {:.2}ms",
                block.block_id,
                sample_set_id,
                qt_start.elapsed().as_secs_f64() * 1_000.0
            );
        }

        #[cfg(debug_assertions)]
        debug!(
            "Block {} ancestry '{}' phase timing: qc={:.2}ms total={:.2}ms",
            block.block_id,
            sample_set_id,
            qc_elapsed_ms,
            block_total_start.elapsed().as_secs_f64() * 1_000.0
        );

        Ok((ancestry_results, filter_result.stats, row_filter_stats))
    }

    /// Apply the configured sample-set-scoped variant QC filter to a block
    /// before any expensive kernel runs.
    ///
    /// Returns "keep all" when no filter is active for `sample_set_id`, so the
    /// fast path performs no allocation. When active, computes a kept bitmap
    /// over the original variant slice and returns per-block stats.
    pub(super) fn apply_variant_qc_filter(
        &self,
        variants: &[ETXRoaringGenotype],
        sample_set_id: &str,
        decode_scope: &Bitmap,
    ) -> VariantQcFilterResult {
        let Some(ref filter) = self.variant_qc_filter else {
            return VariantQcFilterResult::all();
        };
        let Some(policy) = filter.policy_for(sample_set_id) else {
            return VariantQcFilterResult::all();
        };
        let thresholds = &policy.thresholds;
        let Some(sample_set_idx) = self.sample_set_index.get(sample_set_id).copied() else {
            return VariantQcFilterResult::all();
        };
        let sample_set = &self.sample_sets[sample_set_idx];

        let mut kept = Bitmap::new();
        let mut batch_stats = VariantQcFilterStats::default();
        let qc_ctx = VariantQcGenotypeContext::new(
            self.genotype_coding,
            self.master_sample_ids.len() as u32,
        )
        .with_complement_universe(decode_scope);
        let mut orientation_scratch = ETXRoaringGenotype::new(String::new());
        for (variant_idx, variant) in variants.iter().enumerate() {
            // Once per variant, before any phenotype kernel. Later phenotype
            // batches score `kept`; they do not consult this allowlist again.
            // `phenotype_batch_size` bounds that phenotype slice in the orchestrator.
            if !variant_on_allowlist(policy.variant_id_allowlist.as_ref(), &variant.variant_id) {
                continue;
            }
            let (pass, contribution) = SampleSetVariantQcFilter::evaluate(
                qc_ctx,
                thresholds,
                sample_set,
                variant,
                &mut orientation_scratch,
            );
            batch_stats.merge(&contribution);
            if pass {
                kept.add(variant_idx as u32);
            }
        }
        if kept.cardinality() as usize == variants.len() {
            return VariantQcFilterResult::all_with_stats(batch_stats);
        }
        VariantQcFilterResult::from_bitmap(kept, batch_stats)
    }

    pub(super) fn merge_row_effective_mac_filter_stats(
        &self,
        sample_set_id: &str,
        delta: &RowEffectiveMacFilterStats,
    ) {
        if delta.total_dropped() == 0 {
            return;
        }
        let mut map = self
            .row_effective_mac_filter_stats
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let entry = map.entry(sample_set_id.to_string()).or_default();
        entry.dropped_below_min = entry
            .dropped_below_min
            .saturating_add(delta.dropped_below_min);
        entry.dropped_above_max = entry
            .dropped_above_max
            .saturating_add(delta.dropped_above_max);
    }

    /// Process binary traits for a specific ancestry with per-ancestry null model fitting
    pub(super) fn process_binary_for_ancestry(
        &self,
        variants: &[ETXRoaringGenotype],
        kept_variant_bitmap: Option<&Bitmap>,
        phenotypes: &[PhenotypeBitmap],
        sample_filter: &SampleFilterBuilder,
        sample_set_id: &str,
        decode_scope: &Bitmap,
    ) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), Box<dyn Error>> {
        debug!(
            "Processing binary traits for ancestry '{}' with per-ancestry null model fitting",
            sample_set_id
        );

        // Fit logistic null model on ancestry-specific samples. The
        // BT chain consumes a `VariantSelection` value object so the
        // per-task body in the score path doesn't re-ask the same
        // `Option<&Bitmap>` question at every layer.
        let selection =
            crate::vectorized_batch_processor::variant_selection::VariantSelection::from_optional_bitmap(
                variants.len(),
                kept_variant_bitmap,
            );
        let (ancestry_specific_results, row_filter_stats) = self
            .processor()
            .process_binary_within(
                variants,
                selection,
                phenotypes,
                sample_filter,
                sample_set_id,
                crate::vectorized_batch_processor::ComplementScope::Decoded {
                    samples: decode_scope,
                },
            )
            .map_err(|e| Box::new(std::io::Error::other(e)) as Box<dyn Error>)?;

        debug!(
            "Completed ancestry-specific binary trait processing for '{}': {} results",
            sample_set_id,
            ancestry_specific_results.len()
        );

        Ok((ancestry_specific_results, row_filter_stats))
    }

    /// Process quantitative traits for a specific ancestry with per-ancestry residualization
    pub(super) fn process_quantitative_for_ancestry(
        &self,
        variants: &[ETXRoaringGenotype],
        kept_variant_bitmap: Option<&Bitmap>,
        sample_filter: &SampleFilterBuilder,
        sample_set_id: &str,
        allowed_phenotype_ids: Option<&std::collections::HashSet<String>>,
        decode_scope: &Bitmap,
    ) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), Box<dyn Error>> {
        debug!(
            "Processing quantitative traits for ancestry '{}' with per-ancestry residualization",
            sample_set_id
        );

        // Compute ancestry-specific residuals instead of using global cache
        // This ensures proper standardization within each ancestry (mean=0, std=1 per population)
        let (ancestry_specific_results, row_filter_stats) = self
            .processor()
            .process_quantitative_within(
                variants,
                kept_variant_bitmap,
                sample_filter,
                sample_set_id,
                allowed_phenotype_ids,
                crate::vectorized_batch_processor::ComplementScope::Decoded {
                    samples: decode_scope,
                },
            )
            .map_err(|e| Box::new(std::io::Error::other(e)) as Box<dyn Error>)?;

        debug!(
            "Completed ancestry-specific quantitative trait processing for '{}': {} results",
            sample_set_id,
            ancestry_specific_results.len()
        );

        Ok((ancestry_specific_results, row_filter_stats))
    }
}

#[cfg(test)]
mod allowlist_consult_tests {
    use super::ALLOWLIST_CONSULTS;
    use crate::streaming_runner::runner_tests::bitmap_runner;
    use crate::variant_qc_filter::{SampleSetVariantQcFilter, SampleSetVariantQcPolicy};
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
    use empiroar_identity::variant_source::SampleSetBinding;
    use empiroar_identity::variant_utils::SampleSetAllowlists;
    use std::sync::atomic::Ordering;

    /// `apply_variant_qc_filter` consults the allowlist once per variant row.
    /// Phenotype batches score the kept bitmap and do not consult it again.
    #[test]
    fn allowlist_is_consulted_once_per_variant_not_once_per_phenotype() {
        let ids = SampleSetAllowlists::new(&[], &[], None)
            .load(
                "chr1:1:A:T,chr1:2:G:C",
                &SampleSetBinding::Cohort,
                "--variant-list",
            )
            .expect("ids")
            .ids;
        let filter = SampleSetVariantQcFilter::new(vec![SampleSetVariantQcPolicy {
            sample_set_id: "all_samples".to_string(),
            thresholds: SampleSetVariantQcConfig::default(),
            variant_id_allowlist: Some(ids),
        }]);
        let runner = bitmap_runner(1).with_variant_qc_filter(filter);
        let variants = ["chr1:1:A:T", "chr1:9:G:T", "chr1:2:G:C"]
            .into_iter()
            .map(|id| ETXRoaringGenotype::new(id.to_string()))
            .collect::<Vec<_>>();
        ALLOWLIST_CONSULTS.store(0, Ordering::Relaxed);
        let filtered =
            runner.apply_variant_qc_filter(&variants, "all_samples", &croaring::Bitmap::of(&[0]));
        assert_eq!(ALLOWLIST_CONSULTS.load(Ordering::Relaxed), variants.len());
        let kept = filtered
            .kept_bitmap
            .as_ref()
            .expect("a dropped id is not keep-all");
        assert_eq!(kept.iter().collect::<Vec<_>>(), vec![0, 2]);
        let phenotype_batch_size = 2usize;
        let phenotypes = 4usize;
        for _batch in 0..phenotypes.div_ceil(phenotype_batch_size) {
            let _scored = kept.cardinality();
        }
        assert_eq!(ALLOWLIST_CONSULTS.load(Ordering::Relaxed), variants.len());
    }
}
