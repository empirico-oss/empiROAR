//! Public process and precompute entry points.
//!
//! Each function is the body of the matching method on
//! [`super::VectorizedBatchProcessor`]. The parent method forwards here so
//! the original method path stays valid. Batch sizes, rayon scope, and cache
//! identity are unchanged.

use std::error::Error;
use std::sync::Arc;

use croaring::Bitmap;
use ndarray::{Array1, Array2};

use super::null_model;
use super::orchestration;
use super::phenotype_index::{AlignedQuantitative, LoadedPhenotypeIndex};
use super::quantitative;
use super::score_path;
use super::shared;
use super::variant_selection;
use super::{
    AssociationResult, ETXRoaringGenotype, NullModel, PhenotypeBitmap, RowEffectiveMacFilterStats,
    SampleFilterBuilder, VectorizedBatchProcessor,
};

/// Process variant block with contiguous memory layout
///
/// This is the main optimization that demonstrates the cache-friendly approach
/// using ContiguousBlock structure for improved memory access patterns.
pub(super) fn process_variant_block_optimized(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    phenotypes: &[PhenotypeBitmap],
) -> Result<Vec<AssociationResult>, Box<dyn Error>> {
    orchestration::process_variant_block_optimized(processor, variants, phenotypes)
}

/// Process multiple batches concurrently using all available CPU cores
pub(super) fn process_batches_concurrent(
    processor: &VectorizedBatchProcessor,
    variant_batches: Vec<Vec<ETXRoaringGenotype>>,
    phenotypes: &[PhenotypeBitmap],
) -> Result<Vec<AssociationResult>, Box<dyn Error>> {
    orchestration::process_batches_concurrent(processor, variant_batches, phenotypes)
}

/// Precompute null models for all phenotypes
///
/// When LOCO offsets are available, this becomes a no-op since null models
/// are computed on-demand per chromosome. Otherwise, precomputes phenotype-only
/// Precompute null models for all phenotypes using per-phenotype valid samples
/// Each phenotype is processed individually with its own valid sample set,
/// allowing phenotypes with different missing patterns to be processed correctly.
pub(super) fn precompute_null_models(
    processor: &VectorizedBatchProcessor,
    phenotypes: &[PhenotypeBitmap],
) -> Result<(), Box<dyn Error>> {
    null_model::precompute_null_models(processor, phenotypes)
}

/// Align raw quantitative phenotypes onto the master sample index.
///
/// Pure with respect to processor state: returns the aligned map without
/// mutating the processor. The caller is expected to assemble a
/// [`LoadedPhenotypeIndex`] from the returned map plus its binary cache and
/// publish the index via
/// [`VectorizedBatchProcessorBuilder::with_loaded_phenotypes`].
pub(super) fn align_quantitative_phenotypes(
    processor: &VectorizedBatchProcessor,
    raw_quantitative_phenotypes: &std::collections::HashMap<String, (Array1<f64>, Vec<bool>)>,
    original_sample_ids: &[String],
) -> Result<AlignedQuantitative, Box<dyn Error>> {
    quantitative::align_quantitative_phenotypes(
        &processor.master_sample_ids,
        raw_quantitative_phenotypes,
        original_sample_ids,
    )
}

/// Read-only view of the unified phenotype index.
pub(super) fn loaded_phenotypes(
    processor: &VectorizedBatchProcessor,
) -> Option<&LoadedPhenotypeIndex> {
    processor.loaded_phenotypes.as_ref()
}

/// Replace the phenotype payloads kept for the scan.
///
/// The previous index stays resident while the new one is built and drops
/// only once it is installed. A caller that ends a slice calls
/// [`release_slice`] first so the two never coexist.
pub(super) fn replace_loaded_phenotypes(
    processor: &mut VectorizedBatchProcessor,
    index: LoadedPhenotypeIndex,
) {
    processor.loaded_phenotypes = Some(index);
}

/// Drop the loaded phenotypes, so a finished slice's payloads are freed
/// before the next slice allocates its own.
pub(super) fn release_slice(processor: &mut VectorizedBatchProcessor) {
    processor.loaded_phenotypes = None;
}

/// Covariate design matrix aligned to `master_sample_ids`. Falls back to a
/// shared intercept-only matrix when no covariates are configured. The
/// fallback is materialized once and reused, so callers borrow rather than
/// allocate per invocation.
pub(super) fn covariates_or_intercept(processor: &VectorizedBatchProcessor) -> &Array2<f64> {
    match processor.covariate_matrix.as_ref() {
        Some(matrix) => matrix,
        None => processor
            .intercept_only_covariates
            .get_or_init(|| Array2::ones((processor.master_sample_ids.len(), 1))),
    }
}

/// Quantitative ancestry kernel whose complement is restricted to `scope`.
pub(super) fn process_quantitative_within(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    kept_variant_bitmap: Option<&Bitmap>,
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
    allowed_phenotype_ids: Option<&std::collections::HashSet<String>>,
    scope: shared::ComplementScope<'_>,
) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String> {
    quantitative::process_quantitative_within(
        processor,
        variants,
        kept_variant_bitmap,
        sample_filter,
        sample_set_id,
        allowed_phenotype_ids,
        scope,
    )
}

/// Process binary traits with ancestry-specific null model fitting.
///
/// The null model is fitted within the ancestry's sample set, not globally:
/// 1. Restrict to the ancestry's samples.
/// 2. Fit the logistic null model on those samples only.
/// 3. Align LOCO offsets to the ancestry-specific sample indices.
/// 4. Run the score test with the ancestry-fitted null model.
pub(super) fn process_binary_with_ancestry_null_model(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    selection: variant_selection::VariantSelection<'_>,
    phenotypes: &[PhenotypeBitmap],
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
) -> Result<Vec<AssociationResult>, String> {
    let master_n = u32::try_from(processor.master_sample_ids.len()).unwrap_or(u32::MAX);
    processor
        .process_binary_within(
            variants,
            selection,
            phenotypes,
            sample_filter,
            sample_set_id,
            shared::ComplementScope::Master {
                master_n_samples: master_n,
            },
        )
        .map(|(rows, _stats)| rows)
}

/// Binary ancestry kernel whose complement is restricted to `scope`.
///
/// A scoped decode passes the sample-set union. A full decode passes
/// [`vectorized_batch_processor::shared::ComplementScope::Master`].
pub(super) fn process_binary_within(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    selection: variant_selection::VariantSelection<'_>,
    phenotypes: &[PhenotypeBitmap],
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
    scope: shared::ComplementScope<'_>,
) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String> {
    orchestration::process_binary_within(
        processor,
        variants,
        selection,
        phenotypes,
        sample_filter,
        sample_set_id,
        scope,
    )
}

/// Log data shapes for specific ancestry processing (for debugging)
pub(super) fn log_data_shapes_for_ancestry(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
    phenotypes: &[PhenotypeBitmap],
    sample_filter: &SampleFilterBuilder,
) {
    orchestration::log_data_shapes_for_ancestry(processor, sample_set_id, phenotypes, sample_filter)
}

/// Check if LOCO offsets are available
pub(super) fn has_loco_offsets(processor: &VectorizedBatchProcessor) -> bool {
    processor.loco.is_some()
}

/// Get performance statistics
pub(super) fn get_performance_stats(processor: &VectorizedBatchProcessor) -> String {
    orchestration::get_performance_stats(processor)
}

/// Simple cache lookup for precomputed null models (PERFORMANCE OPTIMIZED)
///
/// This replaces expensive on-demand computation with fast cache retrieval.
/// Null models should already be precomputed outside blocks per ancestry/phenotype/chromosome.
pub(super) fn get_precomputed_null_model(
    processor: &VectorizedBatchProcessor,
    phenotype: &PhenotypeBitmap,
    chromosome: &str,
    sample_set_id: &str,
    use_firth_penalty: bool,
) -> Result<Arc<NullModel>, String> {
    null_model::get_precomputed_null_model(
        processor,
        phenotype,
        chromosome,
        sample_set_id,
        use_firth_penalty,
    )
}

/// Unified LOCO coverage filter for a single ancestry.
///
/// Classifies every binary and quantitative phenotype against the set's
/// per-pair coverage rules (see `SetCoverage::classify`) and:
///   - returns indices of binary phenotypes with `Sufficient` coverage,
///   - records one `LocoSkip` failure record per `(sample_set,
///     phenotype, chromosome)` for every `Missing` pair (binary or
///     quantitative) through the run-shared recorder,
///   - declines each `Missing` pair so the QT residual loop and the block
///     selectors share the same skip decision.
///
/// Performance: O((B + Q) × C) lookups per ancestry over counts the source
/// took once per set. Called once per ancestry per pass, off the variant hot
/// path.
pub(super) fn filter_phenotypes_with_loco_for_ancestry(
    processor: &VectorizedBatchProcessor,
    binary_phenotypes: &[&PhenotypeBitmap],
    quantitative_ids: &[String],
    sample_set_id: &str,
    required_chromosomes: &[String],
    ancestry: &Bitmap,
    min_samples: usize,
) -> Result<orchestration::LocoCoverageFilterOutcome, crate::loco_offset_repo::LocoCoverageError> {
    orchestration::filter_phenotypes_with_loco_for_ancestry(
        processor,
        binary_phenotypes,
        quantitative_ids,
        sample_set_id,
        required_chromosomes,
        ancestry,
        min_samples,
    )
}

/// Decline every binary phenotype whose null model would be fit on a
/// constant response in `sample_set_id`. Returns the phenotypes left to
/// fit. See [`orchestration::decline_degenerate_binary_phenotypes`].
pub(super) fn decline_degenerate_binary_phenotypes<'a>(
    processor: &VectorizedBatchProcessor,
    binary_phenotypes: &'a [PhenotypeBitmap],
    sample_set_id: &str,
    ancestry_bitmap: Option<&Bitmap>,
    required_chromosomes: &[String],
) -> Vec<&'a PhenotypeBitmap> {
    orchestration::decline_degenerate_binary_phenotypes(
        processor,
        binary_phenotypes,
        sample_set_id,
        ancestry_bitmap,
        required_chromosomes,
    )
}

/// Main entry point for processing variants with binary phenotypes.
/// Uses unified sample filtering and optimized test selection. The
/// caller passes a `VariantSelection` so the BT chain answers
/// "which variants are in this batch?" once at the boundary instead of
/// unwrapping the same `Option<&Bitmap>` at every layer.
pub(super) fn process_variants_with_sample_filter(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    selection: variant_selection::VariantSelection<'_>,
    phenotypes: &[PhenotypeBitmap],
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
) -> Result<Vec<AssociationResult>, String> {
    orchestration::process_variants_with_sample_filter(
        processor,
        variants,
        selection,
        phenotypes,
        sample_filter,
        sample_set_id,
    )
}

/// ZERO-ALLOCATION score computation directly from bitmaps
///
/// This completely eliminates vector creation by computing score/information
/// directly from bitmap iteration with inline genotype lookup
/// Single-pass optimized binary trait processing eliminating double-loop architecture
///
/// BREAKTHROUGH OPTIMIZATION: Eliminates O(V×P×S) redundant linear searches with single O(V×P) pass
///
/// Previous architecture processed each variant twice:
/// 1. Classification phase: O(V×P) to determine test types
/// 2. Processing phase: O(S×V×P) with expensive string-based linear searches
///
/// New architecture processes each variant-phenotype pair exactly once in parallel with direct access.
/// Performance improvement: 20-40× faster for large datasets (50K+ variants, 100+ phenotypes).
pub(super) fn process_variants_optimized(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    selection: variant_selection::VariantSelection<'_>,
    phenotypes: &[PhenotypeBitmap],
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
) -> Result<Vec<AssociationResult>, String> {
    score_path::process_variants_optimized_with_row_filter_stats(
        processor,
        variants,
        selection,
        phenotypes,
        sample_filter,
        sample_set_id,
    )
    .map(|(rows, _stats)| rows)
}

pub(super) fn process_variants_optimized_with_row_filter_stats(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    selection: variant_selection::VariantSelection<'_>,
    phenotypes: &[PhenotypeBitmap],
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String> {
    score_path::process_variants_optimized_with_row_filter_stats(
        processor,
        variants,
        selection,
        phenotypes,
        sample_filter,
        sample_set_id,
    )
}
