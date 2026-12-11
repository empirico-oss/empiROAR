//! Processor construction, eligible-cache identity, and run accessors.
//!
//! Each function is the body of the matching method on
//! [`super::VectorizedBatchProcessor`]. The parent method forwards here so
//! existing call sites stay valid. Cache identity equality is unchanged.

use std::collections::HashMap;
use std::error::Error;
use std::sync::{Arc, Mutex};

use log::warn;

use croaring::Bitmap;
use dashmap::DashMap;
use ndarray::{Array1, Array2};

use super::cache::CacheKey;
use super::cache_key::{AncestryBitmapId, CovariateEligibleCacheKey};
use super::phenotype_index::{AlignedQuantitative, LoadedPhenotypeIndex};
use super::shared::SampleSetTestTimingAccumulator;
#[cfg(test)]
use super::FeScoreRowMode;
use super::{
    cache_lifecycle, null_model, orchestration, preflight_record, process, shared,
    variant_selection,
};
use super::{
    AssociationResult, DatasetGenotypeCoding, ETXRoaringGenotype, HarmonizationCoding, NullModel,
    PhenotypeBitmap, RowEffectiveMacFilterStats, SampleFilterBuilder, VariantIdentity,
    VectorizedBatchConfig, VectorizedBatchProcessor, VectorizedBatchProcessorBuilder,
};

/// Test-only: open the score path for a table the default cell threshold
/// would send to Fisher.
#[cfg(test)]
pub(crate) fn set_min_cell_count_threshold_for_test(
    processor: &mut VectorizedBatchProcessor,
    threshold: u32,
) {
    processor.config.set_min_cell_count_threshold(threshold);
}

/// Test-only: set the inclusive sparse-correction MAC ceiling. `0` disables
/// the route.
#[cfg(test)]
pub(crate) fn set_fet_max_mac_for_test(processor: &mut VectorizedBatchProcessor, max_mac: u32) {
    let (_, max_emcc) = processor.config.fisher.sparse_ceilings_for_test();
    processor.config.fisher = processor
        .config
        .fisher
        .with_sparse_fallback(max_mac, max_emcc);
}

/// Test-only: set the inclusive sparse-correction expected-min-cell ceiling.
/// `0` disables the route.
#[cfg(test)]
pub(crate) fn set_fet_max_emcc_for_test(processor: &mut VectorizedBatchProcessor, max_emcc: f64) {
    let (max_mac, _) = processor.config.fisher.sparse_ceilings_for_test();
    processor.config.fisher = processor
        .config
        .fisher
        .with_sparse_fallback(max_mac, max_emcc);
}

/// Test-only: open the solver path on a fixture whose allele count is
/// within the production ceilings.
#[cfg(test)]
pub(crate) fn disable_correction_bounds_for_test(processor: &mut VectorizedBatchProcessor) {
    processor.config.fisher = processor.config.fisher.with_sparse_fallback(0, 0.0);
}

/// Test-only: force the companion Fisher column so a skip can reuse it.
#[cfg(test)]
pub(crate) fn set_fe_score_row_mode_for_test(
    processor: &mut VectorizedBatchProcessor,
    mode: FeScoreRowMode,
) {
    processor.config.fe_score_row_mode = mode;
}

/// Test-only: every Fisher opportunity declines, so a test can prove a
/// call site honors a decline.
#[cfg(test)]
pub(crate) fn decline_every_fisher_opportunity_for_test(processor: &mut VectorizedBatchProcessor) {
    processor.config.fisher = processor.config.fisher.declining_for_test();
}

/// Access ordered master sample IDs used for alignment
pub fn master_sample_ids(processor: &VectorizedBatchProcessor) -> &[String] {
    &processor.master_sample_ids
}

/// Access covariate matrix for debugging purposes.
pub fn covariate_matrix(processor: &VectorizedBatchProcessor) -> Option<&Array2<f64>> {
    processor.covariate_matrix.as_ref()
}

/// Master sample indices with a complete covariate row: the mask supplied
/// with the design matrix, or every master sample when there is none.
pub fn covariate_present_mask(processor: &VectorizedBatchProcessor) -> &Bitmap {
    &processor.covariate_present
}

pub(super) fn lock_covariate_eligible_cache(
    processor: &VectorizedBatchProcessor,
) -> std::sync::MutexGuard<'_, HashMap<CovariateEligibleCacheKey, Arc<Bitmap>>> {
    processor
        .covariate_eligible_cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Eligible bitmap for this sample set and ancestry allocation.
///
/// Returns a cloned `Arc`; the mutex is not held after return and is not
/// held while `null_model_eligible_samples` scans. A hit clones the Arc
/// and does not rescan covariate rows. The key is the sample-set id plus
/// the shared ancestry allocation (`None` is its own key). A different
/// allocation with equal contents misses and recomputes; it does not
/// return the first bitmap. Phenotype missingness and LOCO are not part
/// of the key or the value. Clearing the sample set drops cache entries
/// only; an outstanding Arc keeps its bitmap until scoring finishes.
///
/// `before_insert`, when set, runs after a miss is computed and before the
/// second lock. Tests use it to overlap two inserts; production passes
/// `None`.
pub(crate) fn covariate_eligible_samples(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
    ancestry: Option<&Arc<Bitmap>>,
) -> Arc<Bitmap> {
    covariate_eligible_samples_with_insert_hook(processor, sample_set_id, ancestry, None)
}

pub(crate) fn covariate_eligible_samples_with_insert_hook(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
    ancestry: Option<&Arc<Bitmap>>,
    before_insert: Option<&dyn Fn()>,
) -> Arc<Bitmap> {
    let key = CovariateEligibleCacheKey::new(
        sample_set_id,
        ancestry.map(|bitmap| AncestryBitmapId::of(Arc::clone(bitmap))),
    );
    {
        let cache = lock_covariate_eligible_cache(processor);
        if let Some(eligible) = cache.get(&key) {
            return Arc::clone(eligible);
        }
    }
    let eligible = Arc::new(null_model::null_model_eligible_samples(
        processor,
        ancestry.map(|bitmap| bitmap.as_ref()),
    ));
    if let Some(before_insert) = before_insert {
        before_insert();
    }
    let mut cache = lock_covariate_eligible_cache(processor);
    if let Some(winner) = cache.get(&key) {
        return Arc::clone(winner);
    }
    cache.insert(key, Arc::clone(&eligible));
    eligible
}

pub(super) fn clear_covariate_eligible_cache(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
) {
    lock_covariate_eligible_cache(processor).retain(|key, _| key.sample_set_id != sample_set_id);
}

/// Internal constructor from a [`VectorizedBatchProcessorBuilder`].
///
/// This is the only path that populates a `VectorizedBatchProcessor`; the
/// builder is the only public surface. The two-step (Builder, then
/// `build()`) keeps post-construction mutation off the processor type:
/// once built, the four optional inputs (LOCO repo, covariates, loaded
/// phenotypes, variant metadata) are immutable.
pub(crate) fn from_builder(
    builder: VectorizedBatchProcessorBuilder,
) -> Result<VectorizedBatchProcessor, Box<dyn Error>> {
    let VectorizedBatchProcessorBuilder {
        master_sample_ids,
        config,
        recorder,
        string_interner,
        loco,
        covariates,
        covariate_column_names,
        loaded_phenotypes,
        genotype_coding,
    } = builder;

    if loco
        .as_ref()
        .is_some_and(|source| !source.master().matches(&master_sample_ids))
    {
        return Err(
            "LOCO offsets are aligned to a different master sample index than the processor".into(),
        );
    }

    // Create full sample bitmap for efficient intersection operations
    let mut full_sample_set = Bitmap::new();
    for (idx, _) in master_sample_ids.iter().enumerate() {
        full_sample_set.add(idx as u32);
    }
    let (covariate_matrix, covariate_present) = match covariates {
        Some((matrix, present)) => {
            let matrix = match matrix.is_standard_layout() {
                true => matrix,
                false => matrix.as_standard_layout().into_owned(),
            };
            (Some(matrix), present)
        }
        None => (None, full_sample_set.clone()),
    };

    // Initialize Firth processor for fallback scenarios
    let firth_config = crate::firth::FirthConfig::default();
    let firth_processor = Some(crate::streaming_firth::StreamingFirthProcessor::new(
        firth_config,
    ));

    Ok(VectorizedBatchProcessor {
        master_sample_ids: Arc::new(master_sample_ids),
        full_sample_set,
        config,
        slice_null_fits: Default::default(),
        preflight_remediations: Arc::new(DashMap::new()),
        firth_processor,
        loco,
        loco_fit_plan: Default::default(),
        covariate_matrix,
        covariate_present,
        covariate_column_names,
        loaded_phenotypes,
        genotype_coding,
        cached_ancestry_residuals: Arc::new(DashMap::new()),
        cached_ancestry_indices: Arc::new(DashMap::new()),
        cached_ancestry_sample_ids: Arc::new(DashMap::new()),
        qt_slice_groups: Default::default(),
        bt_slice_projections: Default::default(),
        projection_designs: Default::default(),
        chromosome_scope: Default::default(),
        variant_metadata: std::sync::RwLock::new(None),
        string_interner,
        sample_set_test_timing: Arc::new(DashMap::new()),
        error_recorder: recorder,
        declined: Arc::default(),
        intercept_only_covariates: std::sync::OnceLock::new(),
        #[cfg(test)]
        firth_gathers: Default::default(),
        #[cfg(test)]
        forced_score_computation_error: Default::default(),
        covariate_eligible_cache: Mutex::new(HashMap::new()),
    })
}

pub fn genotype_coding(processor: &VectorizedBatchProcessor) -> DatasetGenotypeCoding {
    processor.genotype_coding
}

pub fn harmonization_coding(
    processor: &VectorizedBatchProcessor,
    master_n_samples: u32,
) -> HarmonizationCoding {
    HarmonizationCoding::new(processor.genotype_coding, master_n_samples)
}

/// Record a per-triplet genotype coding mismatch in the error ledger.
pub(crate) fn record_variant_coding_mismatch(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
    phenotype_id: &str,
    chromosome: &str,
    mismatch: &empiroar_core::genotype_orientation::VariantCodingMismatch,
) {
    crate::coding_validation::record_coding_mismatch_triplet(
        processor.error_recorder.as_ref(),
        &processor.string_interner,
        sample_set_id,
        phenotype_id,
        chromosome,
        mismatch,
    );
}

/// Borrow the shared recorder so submodules (orchestration, score path,
/// quantitative path) can record without re-fetching the Arc.
#[inline]
pub(crate) fn error_recorder(
    processor: &VectorizedBatchProcessor,
) -> &Arc<crate::entities::GwasErrorRecorder> {
    &processor.error_recorder
}

/// Record a partial-LOCO-coverage event from a `(n_before, n_after)`
/// cardinality delta. No-op when `n_after >= n_before`. The helper owns
/// both the "did coverage shrink?" decision and the value-object layout
/// so orchestrators (BT score-path, BT Firth-reprocess, QT) collapse to
/// one call site shape; recording flows through the run-shared ledger.
#[inline]
pub fn record_loco_coverage_delta(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
    phenotype_id: &str,
    chromosome: &str,
    n_before: u32,
    n_after: u32,
) {
    if n_after >= n_before {
        return;
    }
    let interner = &processor.string_interner;
    let triplet = crate::entities::GwasWorkUnit::new(
        interner.intern(sample_set_id),
        interner.intern(phenotype_id),
        interner.intern(chromosome),
    );
    crate::error_ledger::record_partial_loco_coverage(
        processor.error_recorder.as_ref(),
        &triplet,
        crate::entities::LocoCoverageNumerics {
            n_cohort_eligible: n_before,
            n_loco_missing: n_before - n_after,
        },
    );
    warn!(
        "LOCO partial coverage: sample_set='{sample_set_id}' phenotype='{phenotype_id}' chromosome='{chromosome}' \
         dropped {dropped}/{total} cohort samples lacking offsets",
        dropped = n_before - n_after,
        total = n_before,
    );
}

/// Decline a quantitative pair and remember the complete-sample count
/// the runner already computed. The runner ledger records the diagnostic.
pub(crate) fn decline_quantitative_floor(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
    phenotype_id: &str,
    observed: usize,
    floor: usize,
) {
    processor.declined.note_quantitative_floor(
        sample_set_id,
        phenotype_id,
        u32::try_from(observed).unwrap_or(u32::MAX),
        u32::try_from(floor).unwrap_or(u32::MAX),
    );
}

pub(crate) fn quantitative_floor_count(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
    phenotype_id: &str,
) -> Option<(u32, u32)> {
    processor
        .declined
        .quantitative_floor(sample_set_id, phenotype_id)
}

/// Mark `(sample_set_id, phenotype_id)` as declined on every chromosome.
/// Idempotent.
#[inline]
pub(crate) fn decline_pair(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
    phenotype_id: &str,
) {
    processor.declined.decline_pair(sample_set_id, phenotype_id);
}

/// Return `true` when the pair was declined. Hot-path callers use this to
/// short-circuit before any null model fit or residualization.
#[inline]
pub(crate) fn is_pair_declined(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
    phenotype_id: &str,
) -> bool {
    processor
        .declined
        .is_pair_declined(sample_set_id, phenotype_id)
}

/// Record that the standard null model for this work converged into no
/// model a score test can use, in the fits that serve `chromosome`: one
/// chromosome under LOCO and every chromosome otherwise.
pub(crate) fn record_unusable_null_model(
    processor: &VectorizedBatchProcessor,
    phenotype_id: &str,
    sample_set_id: &str,
    chromosome: &str,
    reason: &str,
) {
    if let Some(fits) = processor.null_fits(chromosome) {
        fits.unusable.insert(
            null_model_cache_key("standard", phenotype_id, sample_set_id),
            Arc::from(reason),
        );
    }
}

/// `true` when this run fits Firth null models and falls back to Firth:
/// a Firth backend exists and the run selected Firth
/// (`--binary-correction firth`).
pub(crate) fn firth_fallback_enabled(processor: &VectorizedBatchProcessor) -> bool {
    processor.firth_processor.is_some()
        && processor.config.enable_firth_fallback
        && processor.config.firth_pvalue_threshold > 0.0
}

/// `true` when both the standard and the Firth null models for this work
/// are cached, so a Firth fit can run on any of its variants. A failed or
/// unusable fit, or a Firth null precompute that failed, leaves one absent.
///
/// Under LOCO a chromosome the open scope does not serve has no fits here,
/// which only a block spanning a boundary reaches: a planned block whose rows
/// decode off its plan, scored by a run that seals nothing. Its rows
/// stay reprocess targets, so the reprocess fails visibly instead of keeping
/// a score row the block scored on its first chromosome.
pub(crate) fn can_fit_firth(
    processor: &VectorizedBatchProcessor,
    phenotype_id: &str,
    sample_set_id: &str,
    chromosome: &str,
) -> bool {
    let Some(fits) = processor.null_fits(chromosome) else {
        return true;
    };
    ["standard", "firth"].into_iter().all(|model_type| {
        fits.models.contains_key(&null_model_cache_key(
            model_type,
            phenotype_id,
            sample_set_id,
        ))
    })
}

/// Why the standard null model for this work is unusable, when it is.
pub(crate) fn unusable_null_model_reason(
    processor: &VectorizedBatchProcessor,
    phenotype_id: &str,
    sample_set_id: &str,
    chromosome: &str,
) -> Option<Arc<str>> {
    processor
        .null_fits(chromosome)?
        .unusable
        .get(&null_model_cache_key(
            "standard",
            phenotype_id,
            sample_set_id,
        ))
        .map(|reason| Arc::clone(reason.value()))
}

/// Intern a string through the run-shared interner. Returns the same
/// `Arc<str>` handle every collaborator (ledger, projection cache,
/// counting repo) sees for the same logical string.
#[inline]
pub fn intern(processor: &VectorizedBatchProcessor, s: &str) -> Arc<str> {
    processor.string_interner.intern(s)
}

/// Borrow the shared interner so other collaborators (e.g. the
/// error ledger) can intern strings against the same identity
/// table. Returned as an `Arc` clone, not a reference, so callers can
/// cheaply hand it to background workers.
#[inline]
pub fn string_interner(
    processor: &VectorizedBatchProcessor,
) -> Arc<crate::string_interner::StringInterner> {
    Arc::clone(&processor.string_interner)
}

/// Get a reference to the processor configuration
pub fn config(processor: &VectorizedBatchProcessor) -> &VectorizedBatchConfig {
    &processor.config
}

/// Summed phenotype-chunk nanoseconds for one sample set. Does not touch
/// null models or other compute caches.
pub(crate) fn phenotype_chunk_ns(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
) -> std::collections::HashMap<String, u64> {
    processor
        .sample_set_test_timing
        .get(sample_set_id)
        .map(|acc| acc.phenotype_chunk_ns())
        .unwrap_or_default()
}

/// Remove only this sample set's phenotype-chunk counters. The accumulator
/// entry stays, and null models, projections, Firth offsets, and QT packs
/// are left in place.
pub(crate) fn clear_phenotype_chunk_ns(processor: &VectorizedBatchProcessor, sample_set_id: &str) {
    if let Some(acc) = processor.sample_set_test_timing.get(sample_set_id) {
        acc.clear_phenotype_chunk_ns();
    }
}

/// Record one phenotype chunk into the sample-set accumulator. Test-only:
/// production writes go through the score-path timing guard, and that
/// method is `pub(super)` on the accumulator.
#[cfg(test)]
pub(crate) fn record_phenotype_chunk_for_test(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
    phenotype_id: &str,
    duration: std::time::Duration,
) {
    processor
        .get_or_create_test_timing_accumulator(sample_set_id)
        .add_phenotype_chunk(phenotype_id, duration);
}

/// Insert a placeholder null model so a snapshot test can show the timing
/// copy does not evict compute caches. Not a fitted model.
#[cfg(test)]
pub(crate) fn insert_placeholder_null_model_for_test(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
    phenotype_id: &str,
) {
    use crate::entities::NullModel;
    use crate::logistic_null_model_fit::{DenseIndexMap, LogisticNullFit};

    let fit = LogisticNullFit {
        residuals: Array1::<f64>::zeros(1),
        weights: Array1::<f64>::from_elem(1, 0.25),
        inv_xt_w_x: Array2::<f64>::eye(1),
        dense_indexing: DenseIndexMap::identity(1),
        diagnostics: Default::default(),
        kept_columns: None,
    };
    processor.slice_null_fits.models.insert(
        null_model_cache_key("standard", phenotype_id, sample_set_id),
        Arc::new(NullModel::Logistic(fit)),
    );
}

/// Cached null-model count, for tests of the pass-end cache clear.
#[cfg(test)]
pub(crate) fn null_model_count_for_test(processor: &VectorizedBatchProcessor) -> usize {
    processor.slice_null_fits.models.len()
}

#[inline]
pub(super) fn get_or_create_test_timing_accumulator(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
) -> Arc<SampleSetTestTimingAccumulator> {
    cache_lifecycle::get_or_create_test_timing_accumulator(processor, sample_set_id)
}

pub fn clear_sample_set_caches(processor: &VectorizedBatchProcessor, sample_set_id: &str) {
    cache_lifecycle::clear_sample_set_caches(processor, sample_set_id);
}

#[inline]
pub(super) fn null_model_cache_key(
    model_type: &str,
    phenotype_id: &str,
    sample_set_id: &str,
) -> CacheKey {
    preflight_record::null_model_cache_key(model_type, phenotype_id, sample_set_id)
}

#[inline]
pub(crate) fn covariate_preflight_enabled(processor: &VectorizedBatchProcessor) -> bool {
    preflight_record::covariate_preflight_enabled(processor)
}

pub(crate) fn record_preflight_remediation(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
    phenotype_id: &str,
    kind: crate::covariate_preflight::PreflightFailureKind,
    outcome: crate::covariate_preflight::RemediationOutcome,
    dropped_columns: Vec<usize>,
) {
    preflight_record::record_preflight_remediation(
        processor,
        sample_set_id,
        phenotype_id,
        kind,
        outcome,
        dropped_columns,
    )
}

#[cfg(test)]
pub(crate) fn preflight_remediations_sorted(
    processor: &VectorizedBatchProcessor,
) -> Vec<(
    (String, String),
    crate::covariate_preflight::PreflightRemediationRecord,
)> {
    preflight_record::preflight_remediations_sorted(processor)
}

pub(crate) fn preflight_remediation_views(
    processor: &VectorizedBatchProcessor,
) -> Vec<crate::covariate_preflight::PreflightRemediationView> {
    preflight_record::preflight_remediation_views(processor)
}

#[inline]
pub fn record_firth_precompute_failure(
    processor: &VectorizedBatchProcessor,
    phenotype_id: &str,
    sample_set_id: &str,
    chromosome: &str,
    error: &str,
) {
    preflight_record::record_firth_precompute_failure(
        processor,
        phenotype_id,
        sample_set_id,
        chromosome,
        error,
    )
}

#[inline]
pub(super) fn clear_firth_precompute_failure(
    processor: &VectorizedBatchProcessor,
    phenotype_id: &str,
    sample_set_id: &str,
    chromosome: &str,
) {
    preflight_record::clear_firth_precompute_failure(
        processor,
        phenotype_id,
        sample_set_id,
        chromosome,
    )
}

#[inline]
pub(super) fn get_firth_precompute_failure_reason(
    processor: &VectorizedBatchProcessor,
    phenotype_id: &str,
    sample_set_id: &str,
    chromosome: &str,
) -> Option<String> {
    preflight_record::get_firth_precompute_failure_reason(
        processor,
        phenotype_id,
        sample_set_id,
        chromosome,
    )
}

#[inline]
pub(crate) fn get_variant_metadata(
    processor: &VectorizedBatchProcessor,
    variant_id: &str,
) -> VariantIdentity {
    preflight_record::get_variant_metadata(processor, variant_id)
}

pub(crate) fn variant_chromosome(
    processor: &VectorizedBatchProcessor,
    variant_id: &str,
) -> Result<Arc<str>, String> {
    preflight_record::variant_chromosome(processor, variant_id)
}

pub(crate) fn variant_identity(
    processor: &VectorizedBatchProcessor,
    variant_id: &str,
) -> Result<VariantIdentity, String> {
    preflight_record::variant_identity(processor, variant_id)
}

pub(crate) fn set_variant_metadata(
    processor: &VectorizedBatchProcessor,
    metadata: Arc<HashMap<String, VariantIdentity>>,
) {
    preflight_record::set_variant_metadata(processor, metadata)
}

pub fn process_variant_block_optimized(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    phenotypes: &[PhenotypeBitmap],
) -> Result<Vec<AssociationResult>, Box<dyn Error>> {
    process::process_variant_block_optimized(processor, variants, phenotypes)
}

pub fn process_batches_concurrent(
    processor: &VectorizedBatchProcessor,
    variant_batches: Vec<Vec<ETXRoaringGenotype>>,
    phenotypes: &[PhenotypeBitmap],
) -> Result<Vec<AssociationResult>, Box<dyn Error>> {
    process::process_batches_concurrent(processor, variant_batches, phenotypes)
}

pub fn precompute_null_models(
    processor: &VectorizedBatchProcessor,
    phenotypes: &[PhenotypeBitmap],
) -> Result<(), Box<dyn Error>> {
    process::precompute_null_models(processor, phenotypes)
}

pub fn align_quantitative_phenotypes(
    processor: &VectorizedBatchProcessor,
    raw_quantitative_phenotypes: &std::collections::HashMap<String, (Array1<f64>, Vec<bool>)>,
    original_sample_ids: &[String],
) -> Result<AlignedQuantitative, Box<dyn Error>> {
    process::align_quantitative_phenotypes(
        processor,
        raw_quantitative_phenotypes,
        original_sample_ids,
    )
}

pub fn loaded_phenotypes(processor: &VectorizedBatchProcessor) -> Option<&LoadedPhenotypeIndex> {
    process::loaded_phenotypes(processor)
}

pub(super) fn replace_loaded_phenotypes(
    processor: &mut VectorizedBatchProcessor,
    index: LoadedPhenotypeIndex,
) {
    process::replace_loaded_phenotypes(processor, index)
}

pub(crate) fn covariates_or_intercept(processor: &VectorizedBatchProcessor) -> &Array2<f64> {
    process::covariates_or_intercept(processor)
}

pub(crate) fn process_quantitative_within(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    kept_variant_bitmap: Option<&Bitmap>,
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
    allowed_phenotype_ids: Option<&std::collections::HashSet<String>>,
    scope: shared::ComplementScope<'_>,
) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String> {
    process::process_quantitative_within(
        processor,
        variants,
        kept_variant_bitmap,
        sample_filter,
        sample_set_id,
        allowed_phenotype_ids,
        scope,
    )
}

pub fn process_binary_with_ancestry_null_model(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    selection: variant_selection::VariantSelection<'_>,
    phenotypes: &[PhenotypeBitmap],
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
) -> Result<Vec<AssociationResult>, String> {
    process::process_binary_with_ancestry_null_model(
        processor,
        variants,
        selection,
        phenotypes,
        sample_filter,
        sample_set_id,
    )
}

pub(crate) fn process_binary_within(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    selection: variant_selection::VariantSelection<'_>,
    phenotypes: &[PhenotypeBitmap],
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
    scope: shared::ComplementScope<'_>,
) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String> {
    process::process_binary_within(
        processor,
        variants,
        selection,
        phenotypes,
        sample_filter,
        sample_set_id,
        scope,
    )
}

pub fn log_data_shapes_for_ancestry(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
    phenotypes: &[PhenotypeBitmap],
    sample_filter: &SampleFilterBuilder,
) {
    process::log_data_shapes_for_ancestry(processor, sample_set_id, phenotypes, sample_filter)
}

pub fn has_loco_offsets(processor: &VectorizedBatchProcessor) -> bool {
    process::has_loco_offsets(processor)
}

pub fn get_performance_stats(processor: &VectorizedBatchProcessor) -> String {
    process::get_performance_stats(processor)
}

pub(super) fn get_precomputed_null_model(
    processor: &VectorizedBatchProcessor,
    phenotype: &PhenotypeBitmap,
    chromosome: &str,
    sample_set_id: &str,
    use_firth_penalty: bool,
) -> Result<Arc<NullModel>, String> {
    process::get_precomputed_null_model(
        processor,
        phenotype,
        chromosome,
        sample_set_id,
        use_firth_penalty,
    )
}

pub(crate) fn filter_phenotypes_with_loco_for_ancestry(
    processor: &VectorizedBatchProcessor,
    binary_phenotypes: &[&PhenotypeBitmap],
    quantitative_ids: &[String],
    sample_set_id: &str,
    required_chromosomes: &[String],
    ancestry: &Bitmap,
    min_samples: usize,
) -> Result<orchestration::LocoCoverageFilterOutcome, crate::loco_offset_repo::LocoCoverageError> {
    process::filter_phenotypes_with_loco_for_ancestry(
        processor,
        binary_phenotypes,
        quantitative_ids,
        sample_set_id,
        required_chromosomes,
        ancestry,
        min_samples,
    )
}

pub(crate) fn decline_degenerate_binary_phenotypes<'a>(
    processor: &VectorizedBatchProcessor,
    binary_phenotypes: &'a [PhenotypeBitmap],
    sample_set_id: &str,
    ancestry_bitmap: Option<&Bitmap>,
    required_chromosomes: &[String],
) -> Vec<&'a PhenotypeBitmap> {
    process::decline_degenerate_binary_phenotypes(
        processor,
        binary_phenotypes,
        sample_set_id,
        ancestry_bitmap,
        required_chromosomes,
    )
}

pub fn process_variants_with_sample_filter(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    selection: variant_selection::VariantSelection<'_>,
    phenotypes: &[PhenotypeBitmap],
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
) -> Result<Vec<AssociationResult>, String> {
    process::process_variants_with_sample_filter(
        processor,
        variants,
        selection,
        phenotypes,
        sample_filter,
        sample_set_id,
    )
}

pub(super) fn process_variants_optimized(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    selection: variant_selection::VariantSelection<'_>,
    phenotypes: &[PhenotypeBitmap],
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
) -> Result<Vec<AssociationResult>, String> {
    process::process_variants_optimized(
        processor,
        variants,
        selection,
        phenotypes,
        sample_filter,
        sample_set_id,
    )
}

pub(super) fn process_variants_optimized_with_row_filter_stats(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    selection: variant_selection::VariantSelection<'_>,
    phenotypes: &[PhenotypeBitmap],
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String> {
    process::process_variants_optimized_with_row_filter_stats(
        processor,
        variants,
        selection,
        phenotypes,
        sample_filter,
        sample_set_id,
    )
}
