//! Vectorized Batch GWAS Processor
//!
//! This module implements a high-performance vectorized approach to GWAS processing
//! that operates on entire batches of variants simultaneously using matrix operations
//! and concurrent batch processing.

use croaring::Bitmap;
use dashmap::DashMap;
pub(crate) use log::{debug, info, warn};
use ndarray::{Array1, Array2};

use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::cache_optimized_blocks::{compute_common_valid_samples_batch, ContiguousBlock};
use super::eligible_cohort::PhenotypeEligibleCohort;
use super::entities::NullModel;
use super::entities::{
    AssociationResult, BinaryAlleleCounts, BinaryContingencyTable, GwasError, GwasErrorKind,
    RegressionType, VariantPhenotypePair,
};
use super::firth::FirthRegression;
use super::loco_offset_repo::{LocoOffsetRepository, LocoSource};
use super::logistic_null_model_fit::LogisticNullFit;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{DatasetGenotypeCoding, HarmonizationCoding};
use empiroar_core::phenotype::PhenotypeBitmap;
use empiroar_identity::sample_utils::{SampleFilterBuilder, SampleSet};
use empiroar_runtime::{otel_attach_context, otel_capture_context};
use libm;

mod binary_score;
mod builder;
mod cache;
mod cache_key;
mod cache_lifecycle;
mod config;
mod correction_bounds;
mod declined_work;
mod firth_block_state;
mod firth_path;
mod fisher_exact;
mod fisher_fallback;
pub(crate) use fisher_fallback::{CorrectionKind, FisherFallback};
mod fisher_policy;
pub(crate) use fisher_policy::{
    FisherDecision, FisherHeadline, FisherOpportunity, FEW_SAMPLES_FISHER_FLOOR,
};
pub(crate) mod null_model;
pub(crate) use null_model::null_model_eligible_samples;

mod accessors;
mod chromosome_scope;
mod chunk_planner;
mod orchestration;
mod phenotype_index;
mod preflight_record;
mod process;
pub(crate) mod quantitative;
pub(super) use quantitative::QtTraitGroups;
mod score_path;
mod scratch;
mod shared;

pub(crate) use shared::ComplementScope;
mod spa_path;
mod variant_identity;
pub(crate) mod variant_selection;

pub use builder::VectorizedBatchProcessorBuilder;
use cache::CacheKey;
use cache_key::CovariateEligibleCacheKey;
pub use config::{z_threshold_from_pvalue, FeScoreRowMode, VectorizedBatchConfig};
use firth_block_state::FirthBlockState;
pub(crate) use firth_path::FirthReprocessTarget;
pub use phenotype_index::{AlignedQuantitative, LoadedPhenotypeIndex};
#[cfg(test)]
pub(crate) use score_path::{
    projection_builds, spy_projection_builds, take_projection_builds, ProjectionBuild,
};
pub(crate) use scratch::PrecomputedProjection;
#[cfg(test)]
pub(super) use scratch::{
    assert_reused_scratch_matches_fresh, gapped_master, gapped_masters, ProjectionDesign,
};
pub(super) use scratch::{
    BinaryRegressionScratch, FirthCarrierScratch, QtAncestryResidual, QtPrecomputedPack,
    RowsByMaster, BINARY_REGRESSION_SCRATCH, NOT_IN_PROJECTION,
};
use shared::SampleSetTestTimingAccumulator;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RowEffectiveMacFilterStats {
    pub dropped_below_min: u64,
    pub dropped_above_max: u64,
}

impl RowEffectiveMacFilterStats {
    #[inline]
    pub fn total_dropped(&self) -> u64 {
        self.dropped_below_min + self.dropped_above_max
    }

    #[inline]
    fn record(&mut self, decision: shared::EffectiveMacFilterDecision) {
        match decision {
            shared::EffectiveMacFilterDecision::Pass => {}
            shared::EffectiveMacFilterDecision::BelowMin => {
                self.dropped_below_min = self.dropped_below_min.saturating_add(1);
            }
            shared::EffectiveMacFilterDecision::AboveMax => {
                self.dropped_above_max = self.dropped_above_max.saturating_add(1);
            }
        }
    }
}

#[inline]
fn check_statistical_task_head() -> Result<(), String> {
    if empiroar_core::cancel::is_cancelled() {
        Err(empiroar_core::cancel::CANCELLED_MESSAGE.to_string())
    } else {
        Ok(())
    }
}

pub(crate) use variant_identity::VariantIdentity;

/// Entries of the processor's per-slice derived caches.
#[cfg(test)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SliceCacheCounts {
    pub(crate) bt_slice_projections: usize,
    pub(crate) qt_slice_groups: usize,
    pub(crate) cached_ancestry_residuals: usize,
}

/// Vectorized batch processor that operates on matrices of variants
pub struct VectorizedBatchProcessor {
    master_sample_ids: Arc<Vec<String>>,
    full_sample_set: Bitmap,
    config: VectorizedBatchConfig,
    /// Null fits without LOCO, one per `(phenotype, sample set)` for the
    /// slice. Consumers receive `Arc<NullModel>` clones, so block setup,
    /// `gather_firth_null` and `firth_reprocess_target` read one fit. LOCO
    /// fits live in the [`chromosome_scope::ChromosomeScope`].
    slice_null_fits: chromosome_scope::NullFits,
    /// Covariate-preflight outcomes for the run metadata, keyed per
    /// `(sample_set_id, phenotype_id)` (LOCO chromosomes collapse to one entry —
    /// the classification is reported once per pair). Each record carries the
    /// pathology, the disposition (remediated / unrescuable / detect-only skip),
    /// and the dropped design-matrix columns. Populated only when
    /// `covariate_preflight_auto_remediate` is on and the precompute classified
    /// a pair's covariate-only design as unfittable; **empty otherwise**. The
    /// per-`(sample_set, phenotype, chromosome)` ledger fan-out is recorded
    /// inline at the decision site, not from this map.
    preflight_remediations:
        Arc<DashMap<(String, String), crate::covariate_preflight::PreflightRemediationRecord>>,
    firth_processor: Option<super::streaming_firth::StreamingFirthProcessor>,
    /// The run's LOCO offsets. Each chromosome scope reads the slice's
    /// offsets on its chromosome from it. Its master index was checked
    /// against `master_sample_ids` at build, so lookups compare its token.
    loco: Option<Arc<LocoSource>>,
    /// Under LOCO, the slice's binary phenotypes per set, fit into each
    /// chromosome scope as it opens. A scope open takes one snapshot, so its
    /// read list and its fits come from the same plan and no lock is held
    /// while either runs; a plan change copies the plan only while a
    /// snapshot is alive.
    loco_fit_plan: Mutex<Arc<null_model::LocoFitPlan>>,
    /// Optional full covariate matrix X (n_samples x p), aligned to master_sample_ids.
    /// First column MUST be intercept (all 1.0). Remaining columns are covariates.
    /// Row-major, as the quantitative carrier walk reads it.
    /// Set once via [`VectorizedBatchProcessorBuilder::with_covariates`].
    covariate_matrix: Option<Array2<f64>>,
    /// Master indices whose `covariate_matrix` row is filled. Every master
    /// sample when there is no covariate matrix.
    covariate_present: Bitmap,
    /// Design-matrix column names (`["intercept", <covariates in design order>...]`),
    /// the authoritative index→name map for reporting covariate-preflight
    /// `dropped_covariates`. Set once via
    /// [`VectorizedBatchProcessorBuilder::with_covariate_column_names`].
    covariate_column_names: Option<Vec<String>>,
    /// Single source of truth for loaded phenotypes (BT bitmaps + aligned QT
    /// values) used by both manifest construction in the runner and the
    /// per-block kernels here. Set once via
    /// [`VectorizedBatchProcessorBuilder::with_loaded_phenotypes`].
    /// See [`LoadedPhenotypeIndex`].
    loaded_phenotypes: Option<LoadedPhenotypeIndex>,

    /// Cached ancestry-specific residuals to avoid repeated preprocessing (PERFORMANCE OPTIMIZATION)
    /// Maps (phenotype_id, ancestry_id) -> Arc<QtAncestryResidual>
    /// Using Arc makes cache retrievals nearly free (just increments ref count)
    /// This eliminates O(A×P) redundant residualization across blocks/chromosomes
    cached_ancestry_residuals:
        std::sync::Arc<dashmap::DashMap<(String, String), Arc<QtAncestryResidual>>>,

    /// Cached ancestry sample indices to avoid repeated bitmap iteration (PERFORMANCE OPTIMIZATION)
    /// Maps ancestry_id -> Arc<Vec<sample_indices>>
    /// Using Arc makes cache retrievals cheap (no vector copy)
    /// This eliminates redundant bitmap-to-vector conversions across blocks
    cached_ancestry_indices: std::sync::Arc<dashmap::DashMap<String, Arc<Vec<usize>>>>,

    /// Cached ancestry sample ID strings to avoid repeated String allocations (PERFORMANCE OPTIMIZATION)
    /// Maps ancestry_id -> Arc<Vec<String>>
    /// This eliminates expensive Vec<String> allocations for LOCO repository lookups
    cached_ancestry_sample_ids: std::sync::Arc<dashmap::DashMap<String, Arc<Vec<String>>>>,

    /// QT trait groups without LOCO. They do not depend on the chromosome, so
    /// one set per sample set serves the whole slice until a block scores
    /// another phenotype set. LOCO groups live in the
    /// [`chromosome_scope::ChromosomeScope`].
    qt_slice_groups: chromosome_scope::QtGroups,
    /// Binary projections without LOCO, one per `(phenotype, sample set)`
    /// for the slice. LOCO projections live in the
    /// [`chromosome_scope::ChromosomeScope`].
    bt_slice_projections: chromosome_scope::BtProjections,
    projection_designs: scratch::ProjectionDesigns,
    chromosome_scope: chromosome_scope::OpenChromosomeScope,

    /// Pre-computed variant identity lookup to avoid repeated string parsing.
    /// Maps variant_id -> [`VariantIdentity`] (interned chrom, position, and
    /// the stored-allele handle when the identity pass had one), sourced from
    /// the decoded parquet columns rather than parsed from `variant_id` (which
    /// may be an RSID). The chromosome is interned once at cache-build time so
    /// result rows clone an `Arc<str>` instead of re-interning per result.
    /// Per-block scratch: the runner
    /// replaces it on every block via [`Self::set_variant_metadata`]. Not part
    /// of the builder's typestate input because the lifecycle is "replace per
    /// block", not "set once at construction".
    variant_metadata: std::sync::RwLock<Option<Arc<HashMap<String, VariantIdentity>>>>,

    /// Shared string interner for repeated identifiers (sample_set_id,
    /// chromosome, phenotype_id) appearing on every result row and inside
    /// every triplet-keyed cache. Owned by the runner so the error
    /// ledger and the processor consult the same identity table; do not
    /// allocate a second interner here.
    string_interner: Arc<crate::string_interner::StringInterner>,
    /// Per-sample-set aggregate timing accumulators for binary test execution.
    sample_set_test_timing: Arc<DashMap<String, Arc<SampleSetTestTimingAccumulator>>>,
    /// Run-shared triplet error recorder. The processor records LOCO
    /// partial coverage, null-model fit failures, and missing-precomputed-null
    /// drops here so the runner-owned ledger is the single source of
    /// triplet-keyed identity for the entire run.
    error_recorder: Arc<super::entities::GwasErrorRecorder>,

    /// `(sample_set_id, phenotype_id)` pairs declined on every chromosome
    /// before any null model is fit. Written once per ancestry before its
    /// blocks run; block setup and the quantitative residualization loop read
    /// it, so they share one skip decision.
    declined: Arc<declined_work::DeclinedWork>,

    /// Intercept-only design used when no covariate matrix is configured.
    /// Built at most once for the processor lifetime and shared by every
    /// path that needs a covariate matrix fallback, so the hot QT loops
    /// borrow a single matrix instead of allocating `Array2::ones` per call.
    intercept_only_covariates: std::sync::OnceLock<Array2<f64>>,
    /// Firth null gathers this processor attempted.
    #[cfg(test)]
    firth_gathers: std::sync::atomic::AtomicUsize,
    /// Detail of one forced `score_computation` error, taken by the next
    /// score on whichever worker runs it. Per processor, so concurrent tests
    /// cannot take each other's.
    #[cfg(test)]
    forced_score_computation_error: Mutex<Option<String>>,

    /// Covariate-eligible planner mask, shared by `Arc`. The mutex covers
    /// lookup and insert only. The key is the sample-set id plus the shared
    /// ancestry allocation, so two different ancestry bitmaps under one id
    /// do not share an entry. Phenotype missingness and LOCO are not in the
    /// mask. `clear_sample_set_caches` drops every entry for that sample set;
    /// outstanding Arcs keep their bitmap until scoring finishes.
    covariate_eligible_cache: Mutex<HashMap<CovariateEligibleCacheKey, Arc<Bitmap>>>,

    genotype_coding: DatasetGenotypeCoding,
}

impl VectorizedBatchProcessor {
    #[inline(always)]
    fn dot_unrolled(lhs: &[f64], rhs: &[f64]) -> f64 {
        binary_score::dot_unrolled(lhs, rhs)
    }
    #[inline(always)]
    fn mat_vec_mul_into(inv_xtwx: &Array2<f64>, x: &[f64], out: &mut [f64]) {
        binary_score::mat_vec_mul_into(inv_xtwx, x, out);
    }
    #[inline(always)]
    fn accumulate_bitmap_xtwg(
        bitmap: &Bitmap,
        master_to_projection: &[u32],
        weights: &[f64],
        covariate_rows: &[f64],
        n_covars: usize,
        genotype_scale: f64,
        xtwg: &mut [f64],
    ) -> usize {
        binary_score::accumulate_bitmap_xtwg(
            bitmap,
            master_to_projection,
            weights,
            covariate_rows,
            n_covars,
            genotype_scale,
            xtwg,
        )
    }
    #[inline(always)]
    fn accumulate_bitmap_contribution(
        bitmap: &Bitmap,
        master_to_projection: &[u32],
        weights: &[f64],
        residuals: &[f64],
        covariate_rows: &[f64],
        n_covars: usize,
        genotype_scale: f64,
        xtwg: &mut [f64],
        carrier_score: &mut f64,
        carrier_info: &mut f64,
    ) -> usize {
        binary_score::accumulate_bitmap_contribution(
            bitmap,
            master_to_projection,
            weights,
            residuals,
            covariate_rows,
            n_covars,
            genotype_scale,
            xtwg,
            carrier_score,
            carrier_info,
        )
    }
    #[cfg(test)]
    pub(crate) fn set_min_cell_count_threshold_for_test(&mut self, threshold: u32) {
        accessors::set_min_cell_count_threshold_for_test(self, threshold)
    }
    #[cfg(test)]
    pub(crate) fn set_fet_max_mac_for_test(&mut self, max_mac: u32) {
        accessors::set_fet_max_mac_for_test(self, max_mac)
    }
    #[cfg(test)]
    pub(crate) fn set_fet_max_emcc_for_test(&mut self, max_emcc: f64) {
        accessors::set_fet_max_emcc_for_test(self, max_emcc)
    }
    #[cfg(test)]
    pub(crate) fn disable_correction_bounds_for_test(&mut self) {
        accessors::disable_correction_bounds_for_test(self)
    }
    #[cfg(test)]
    pub(crate) fn set_fe_score_row_mode_for_test(&mut self, mode: FeScoreRowMode) {
        accessors::set_fe_score_row_mode_for_test(self, mode)
    }
    /// Makes the next score this processor runs fail with `score_computation`
    /// carrying `detail`. Consumed once.
    #[cfg(test)]
    pub(crate) fn force_score_computation_error_for_test(&self, detail: impl Into<String>) {
        *self
            .forced_score_computation_error
            .lock()
            .expect("forced score error slot") = Some(detail.into());
    }
    #[cfg(test)]
    fn take_forced_score_computation_error(&self) -> Option<String> {
        self.forced_score_computation_error
            .lock()
            .expect("forced score error slot")
            .take()
    }
    #[cfg(test)]
    pub(crate) fn decline_every_fisher_opportunity_for_test(&mut self) {
        accessors::decline_every_fisher_opportunity_for_test(self)
    }
    pub fn master_sample_ids(&self) -> &[String] {
        accessors::master_sample_ids(self)
    }
    pub fn covariate_matrix(&self) -> Option<&Array2<f64>> {
        accessors::covariate_matrix(self)
    }
    pub fn covariate_present_mask(&self) -> &Bitmap {
        accessors::covariate_present_mask(self)
    }
    pub(crate) fn covariate_eligible_samples(
        &self,
        sample_set_id: &str,
        ancestry: Option<&Arc<Bitmap>>,
    ) -> Arc<Bitmap> {
        accessors::covariate_eligible_samples(self, sample_set_id, ancestry)
    }
    #[cfg(test)]
    pub(crate) fn covariate_eligible_samples_with_insert_hook(
        &self,
        sample_set_id: &str,
        ancestry: Option<&Arc<Bitmap>>,
        before_insert: Option<&dyn Fn()>,
    ) -> Arc<Bitmap> {
        accessors::covariate_eligible_samples_with_insert_hook(
            self,
            sample_set_id,
            ancestry,
            before_insert,
        )
    }
    fn clear_covariate_eligible_cache(&self, sample_set_id: &str) {
        accessors::clear_covariate_eligible_cache(self, sample_set_id)
    }
    pub(crate) fn from_builder(
        builder: VectorizedBatchProcessorBuilder,
    ) -> Result<Self, Box<dyn Error>> {
        accessors::from_builder(builder)
    }
    pub fn genotype_coding(&self) -> DatasetGenotypeCoding {
        accessors::genotype_coding(self)
    }
    pub fn harmonization_coding(&self, master_n_samples: u32) -> HarmonizationCoding {
        accessors::harmonization_coding(self, master_n_samples)
    }
    pub(crate) fn record_variant_coding_mismatch(
        &self,
        sample_set_id: &str,
        phenotype_id: &str,
        chromosome: &str,
        mismatch: &empiroar_core::genotype_orientation::VariantCodingMismatch,
    ) {
        accessors::record_variant_coding_mismatch(
            self,
            sample_set_id,
            phenotype_id,
            chromosome,
            mismatch,
        )
    }
    pub(crate) fn error_recorder(&self) -> &Arc<super::entities::GwasErrorRecorder> {
        accessors::error_recorder(self)
    }
    pub fn record_loco_coverage_delta(
        &self,
        sample_set_id: &str,
        phenotype_id: &str,
        chromosome: &str,
        n_before: u32,
        n_after: u32,
    ) {
        accessors::record_loco_coverage_delta(
            self,
            sample_set_id,
            phenotype_id,
            chromosome,
            n_before,
            n_after,
        )
    }
    pub(crate) fn decline_quantitative_floor(
        &self,
        sample_set_id: &str,
        phenotype_id: &str,
        observed: usize,
        floor: usize,
    ) {
        accessors::decline_quantitative_floor(self, sample_set_id, phenotype_id, observed, floor)
    }
    pub(crate) fn quantitative_floor_count(
        &self,
        sample_set_id: &str,
        phenotype_id: &str,
    ) -> Option<(u32, u32)> {
        accessors::quantitative_floor_count(self, sample_set_id, phenotype_id)
    }
    pub(crate) fn decline_pair(&self, sample_set_id: &str, phenotype_id: &str) {
        accessors::decline_pair(self, sample_set_id, phenotype_id)
    }
    pub(crate) fn is_pair_declined(&self, sample_set_id: &str, phenotype_id: &str) -> bool {
        accessors::is_pair_declined(self, sample_set_id, phenotype_id)
    }
    pub(crate) fn record_unusable_null_model(
        &self,
        phenotype_id: &str,
        sample_set_id: &str,
        chromosome: &str,
        reason: &str,
    ) {
        accessors::record_unusable_null_model(self, phenotype_id, sample_set_id, chromosome, reason)
    }
    pub(crate) fn firth_fallback_enabled(&self) -> bool {
        accessors::firth_fallback_enabled(self)
    }
    pub(crate) fn can_fit_firth(
        &self,
        phenotype_id: &str,
        sample_set_id: &str,
        chromosome: &str,
    ) -> bool {
        accessors::can_fit_firth(self, phenotype_id, sample_set_id, chromosome)
    }
    pub(crate) fn unusable_null_model_reason(
        &self,
        phenotype_id: &str,
        sample_set_id: &str,
        chromosome: &str,
    ) -> Option<Arc<str>> {
        accessors::unusable_null_model_reason(self, phenotype_id, sample_set_id, chromosome)
    }
    pub fn intern(&self, s: &str) -> Arc<str> {
        accessors::intern(self, s)
    }
    pub fn string_interner(&self) -> Arc<crate::string_interner::StringInterner> {
        accessors::string_interner(self)
    }
    pub fn config(&self) -> &VectorizedBatchConfig {
        accessors::config(self)
    }
    pub(crate) fn phenotype_chunk_ns(
        &self,
        sample_set_id: &str,
    ) -> std::collections::HashMap<String, u64> {
        accessors::phenotype_chunk_ns(self, sample_set_id)
    }
    pub(crate) fn clear_phenotype_chunk_ns(&self, sample_set_id: &str) {
        accessors::clear_phenotype_chunk_ns(self, sample_set_id)
    }
    #[cfg(test)]
    pub(crate) fn record_phenotype_chunk_for_test(
        &self,
        sample_set_id: &str,
        phenotype_id: &str,
        duration: std::time::Duration,
    ) {
        accessors::record_phenotype_chunk_for_test(self, sample_set_id, phenotype_id, duration)
    }
    #[cfg(test)]
    pub(crate) fn insert_placeholder_null_model_for_test(
        &self,
        sample_set_id: &str,
        phenotype_id: &str,
    ) {
        accessors::insert_placeholder_null_model_for_test(self, sample_set_id, phenotype_id)
    }
    #[cfg(test)]
    pub(crate) fn null_model_count_for_test(&self) -> usize {
        accessors::null_model_count_for_test(self)
    }
    /// Sample sets the LOCO fit plan holds, for tests of the slice teardown.
    #[cfg(test)]
    pub(crate) fn loco_planned_set_count_for_test(&self) -> usize {
        self.loco_fit_plan_snapshot().planned_set_count()
    }
    /// Entries of the per-slice derived caches, for tests of the slice
    /// teardown.
    #[cfg(test)]
    pub(crate) fn slice_cache_counts_for_test(&self) -> SliceCacheCounts {
        SliceCacheCounts {
            bt_slice_projections: self.bt_slice_projections.len(),
            qt_slice_groups: self.qt_slice_groups.len(),
            cached_ancestry_residuals: self.cached_ancestry_residuals.len(),
        }
    }
    fn get_or_create_test_timing_accumulator(
        &self,
        sample_set_id: &str,
    ) -> Arc<SampleSetTestTimingAccumulator> {
        accessors::get_or_create_test_timing_accumulator(self, sample_set_id)
    }
    pub fn clear_sample_set_caches(&self, sample_set_id: &str) {
        accessors::clear_sample_set_caches(self, sample_set_id)
    }
    /// Replace the open chromosome scope with one for `chromosome`, the
    /// stored spelling. Under LOCO the previous scope's offsets are released
    /// first, then each set's surviving phenotypes' offsets on `chromosome`
    /// are read into the new scope and the planned null models are fit
    /// there, for the `(sample set, phenotype)` pairs `scores` keeps: a pair
    /// it drops is not scored on `chromosome`, so it costs no read and no
    /// fit. With binary phenotypes loaded, a listed set with no plan is
    /// refused: the scope would score its pairs with no null model.
    pub(crate) fn open_chromosome_scope(
        &self,
        chromosome: &str,
        scores: impl Fn(&str, &str) -> bool,
    ) -> Result<(), Box<dyn Error>> {
        self.chromosome_scope.close();
        let chromosome = variant_identity::key_chromosome(chromosome).into_owned();
        let Some(source) = &self.loco else {
            self.chromosome_scope.open(chromosome, None);
            return Ok(());
        };
        let plan = self.loco_fit_plan_snapshot();
        self.require_planned_sets(source, &plan, &chromosome)?;
        let phenotypes_by_set = self.loco_read_list(source, &plan, &scores);
        let read_start = Instant::now();
        let offsets = source.read(&phenotypes_by_set, &chromosome)?;
        let read_time = read_start.elapsed();
        self.chromosome_scope
            .open(chromosome.clone(), Some(offsets));
        let fit_start = Instant::now();
        let models = null_model::fit_loco_null_models_in_scope(self, &plan, &scores)?;
        info!(
            "LOCO {chromosome}: offsets of {} (set, phenotype) pair(s) read in {read_time:.2?}; \
             {models} null model(s) fit in {:.2?}",
            phenotypes_by_set
                .iter()
                .map(|(_, phenotypes)| phenotypes.len())
                .sum::<usize>(),
            fit_start.elapsed()
        );
        Ok(())
    }
    /// With binary phenotypes loaded, every listed set needs a plan entry,
    /// possibly empty, before a scope opens.
    fn require_planned_sets(
        &self,
        source: &LocoSource,
        plan: &null_model::LocoFitPlan,
        chromosome: &str,
    ) -> Result<(), String> {
        if !self
            .loaded_phenotypes()
            .is_some_and(|index| index.has_binary())
        {
            return Ok(());
        }
        match source
            .sample_set_ids()
            .into_iter()
            .find(|sample_set_id| !plan.has_set(sample_set_id))
        {
            Some(unplanned) => Err(format!(
                "internal error: a LOCO scope opened on '{chromosome}' with binary phenotypes \
                 loaded and no null fits planned for sample set '{unplanned}'"
            )),
            None => Ok(()),
        }
    }
    /// Per listed set, the phenotypes a scope reads offsets for, sorted: the
    /// binary ones planned for fitting, which passed the case-count gate and
    /// coverage, and the loaded quantitative ones not declined for the set.
    /// Sorted so that a read key does not depend on the order a phenotype
    /// map iterates in, which differs between the rounds that share a cache.
    /// Only the pairs `scores` keeps are read.
    fn loco_read_list(
        &self,
        source: &LocoSource,
        plan: &null_model::LocoFitPlan,
        scores: &dyn Fn(&str, &str) -> bool,
    ) -> Vec<(String, Vec<String>)> {
        let quantitative: Vec<&str> = self
            .loaded_phenotypes()
            .map(|index| index.quantitative_ids().collect())
            .unwrap_or_default();
        source
            .sample_set_ids()
            .into_iter()
            .map(|sample_set_id| {
                let mut phenotypes: Vec<String> = plan
                    .phenotype_ids(sample_set_id)
                    .chain(
                        quantitative
                            .iter()
                            .copied()
                            .filter(|id| !self.is_pair_declined(sample_set_id, id)),
                    )
                    .filter(|id| scores(sample_set_id, id))
                    .map(str::to_owned)
                    .collect();
                phenotypes.sort_unstable();
                phenotypes.dedup();
                (sample_set_id.to_string(), phenotypes)
            })
            .collect()
    }
    /// The LOCO offsets on `chromosome`, held by the open scope. A chromosome
    /// the scope does not serve is read once into it, which only a block
    /// spanning a boundary needs: a planned block whose rows decode off its
    /// plan, scored by a run that seals nothing.
    fn loco_offsets(&self, chromosome: &str) -> Result<Arc<LocoOffsetRepository>, String> {
        let source = self
            .loco
            .as_ref()
            .ok_or("internal error: LOCO offsets requested without LOCO")?;
        let scope = self.chromosome_scope.current().ok_or_else(|| {
            format!(
                "internal error: no chromosome scope is open for LOCO offsets on '{chromosome}'"
            )
        })?;
        scope.loco_offsets(chromosome, || {
            let phenotypes_by_set =
                self.loco_read_list(source, &self.loco_fit_plan_snapshot(), &|_, _| true);
            source.read(&phenotypes_by_set, chromosome)
        })
    }
    /// The current LOCO fit plan, with the lock released on return.
    fn loco_fit_plan_snapshot(&self) -> Arc<null_model::LocoFitPlan> {
        Arc::clone(&self.loco_fit_plan.lock().unwrap_or_else(|e| e.into_inner()))
    }
    /// Token of the LOCO offsets' master index.
    fn loco_master(&self) -> Option<super::loco_offset_store::MasterToken> {
        self.loco.as_ref().map(|source| source.master().token())
    }
    pub(crate) fn close_chromosome_scope(&self) {
        self.chromosome_scope.close()
    }
    /// Where `chromosome`'s QT trait groups are kept.
    fn qt_group_home(&self, chromosome: &str) -> Result<chromosome_scope::QtGroupHome<'_>, String> {
        self.pair_home(&self.qt_slice_groups, chromosome, "quantitative groups")
    }
    /// Where `chromosome`'s binary projections are kept.
    fn projection_home(
        &self,
        chromosome: &str,
    ) -> Result<chromosome_scope::ProjectionHome<'_>, String> {
        self.pair_home(&self.bt_slice_projections, chromosome, "binary projections")
    }
    /// The fits that serve `chromosome`: the slice's without LOCO, the open
    /// scope's with it. `None` under LOCO when no open scope serves
    /// `chromosome`, which a block spanning a boundary reaches.
    fn null_fits(&self, chromosome: &str) -> Option<chromosome_scope::NullFitsHome<'_>> {
        use chromosome_scope::NullFitsHome;
        if self.loco.is_none() {
            return Some(NullFitsHome::Slice(&self.slice_null_fits));
        }
        let scope = self.chromosome_scope.current()?;
        scope
            .serves(chromosome)
            .then_some(NullFitsHome::Scope(scope))
    }
    /// LOCO state needs an open scope: without one every block would
    /// rebuild it, so that is an error.
    fn pair_home<'a, T>(
        &'a self,
        slice: &'a chromosome_scope::PairCache<T>,
        chromosome: &str,
        what: &str,
    ) -> Result<chromosome_scope::PairHome<'a, T>, String> {
        use chromosome_scope::PairHome;
        if self.loco.is_none() {
            return Ok(PairHome::Slice(slice));
        }
        let scope = self.chromosome_scope.current().ok_or_else(|| {
            format!("internal error: no chromosome scope is open for LOCO {what} on '{chromosome}'")
        })?;
        Ok(if scope.serves(chromosome) {
            PairHome::Scope(scope)
        } else {
            PairHome::Transient
        })
    }
    #[cfg(test)]
    fn chromosome_scope(&self) -> Option<Arc<chromosome_scope::ChromosomeScope>> {
        self.chromosome_scope.current()
    }
    #[cfg(test)]
    pub(crate) fn chromosome_scope_is_open(&self) -> bool {
        self.chromosome_scope.current().is_some()
    }
    fn null_model_cache_key(model_type: &str, phenotype_id: &str, sample_set_id: &str) -> CacheKey {
        accessors::null_model_cache_key(model_type, phenotype_id, sample_set_id)
    }
    pub(crate) fn covariate_preflight_enabled(&self) -> bool {
        accessors::covariate_preflight_enabled(self)
    }
    pub(crate) fn record_preflight_remediation(
        &self,
        sample_set_id: &str,
        phenotype_id: &str,
        kind: crate::covariate_preflight::PreflightFailureKind,
        outcome: crate::covariate_preflight::RemediationOutcome,
        dropped_columns: Vec<usize>,
    ) {
        accessors::record_preflight_remediation(
            self,
            sample_set_id,
            phenotype_id,
            kind,
            outcome,
            dropped_columns,
        )
    }
    #[cfg(test)]
    pub(crate) fn preflight_remediations_sorted(
        &self,
    ) -> Vec<(
        (String, String),
        crate::covariate_preflight::PreflightRemediationRecord,
    )> {
        accessors::preflight_remediations_sorted(self)
    }
    pub(crate) fn preflight_remediation_views(
        &self,
    ) -> Vec<crate::covariate_preflight::PreflightRemediationView> {
        accessors::preflight_remediation_views(self)
    }
    pub fn record_firth_precompute_failure(
        &self,
        phenotype_id: &str,
        sample_set_id: &str,
        chromosome: &str,
        error: &str,
    ) {
        accessors::record_firth_precompute_failure(
            self,
            phenotype_id,
            sample_set_id,
            chromosome,
            error,
        )
    }
    fn clear_firth_precompute_failure(
        &self,
        phenotype_id: &str,
        sample_set_id: &str,
        chromosome: &str,
    ) {
        accessors::clear_firth_precompute_failure(self, phenotype_id, sample_set_id, chromosome)
    }
    fn get_firth_precompute_failure_reason(
        &self,
        phenotype_id: &str,
        sample_set_id: &str,
        chromosome: &str,
    ) -> Option<String> {
        accessors::get_firth_precompute_failure_reason(
            self,
            phenotype_id,
            sample_set_id,
            chromosome,
        )
    }
    pub(crate) fn get_variant_metadata(&self, variant_id: &str) -> VariantIdentity {
        accessors::get_variant_metadata(self, variant_id)
    }
    /// Canonical decoded chromosome of a block row
    /// ([`VariantIdentity::key_chrom`]): the key for LOCO offsets, null
    /// models, and ledger records, never the value written into a result
    /// row. Errors when the runner's identity cache lacks the row.
    /// `variant_id` is parsed only when no cache is installed (a processor
    /// driven without the runner); a burden or composite id names no
    /// chromosome, so that path resolves it to `"unknown"`.
    pub(crate) fn variant_chromosome(&self, variant_id: &str) -> Result<Arc<str>, String> {
        accessors::variant_chromosome(self, variant_id)
    }
    /// [`Self::variant_chromosome`]'s strict lookup for the whole identity.
    /// Rows take [`VariantIdentity::chrom`]; keys take `key_chrom`.
    pub(crate) fn variant_identity(&self, variant_id: &str) -> Result<VariantIdentity, String> {
        accessors::variant_identity(self, variant_id)
    }
    pub(crate) fn set_variant_metadata(&self, metadata: Arc<HashMap<String, VariantIdentity>>) {
        accessors::set_variant_metadata(self, metadata)
    }
    pub fn process_variant_block_optimized(
        &self,
        variants: &[ETXRoaringGenotype],
        phenotypes: &[PhenotypeBitmap],
    ) -> Result<Vec<AssociationResult>, Box<dyn Error>> {
        accessors::process_variant_block_optimized(self, variants, phenotypes)
    }
    pub fn process_batches_concurrent(
        &self,
        variant_batches: Vec<Vec<ETXRoaringGenotype>>,
        phenotypes: &[PhenotypeBitmap],
    ) -> Result<Vec<AssociationResult>, Box<dyn Error>> {
        accessors::process_batches_concurrent(self, variant_batches, phenotypes)
    }
    pub(crate) fn precompute_null_models(
        &self,
        phenotypes: &[PhenotypeBitmap],
    ) -> Result<(), Box<dyn Error>> {
        accessors::precompute_null_models(self, phenotypes)
    }
    pub fn align_quantitative_phenotypes(
        &self,
        raw_quantitative_phenotypes: &std::collections::HashMap<String, (Array1<f64>, Vec<bool>)>,
        original_sample_ids: &[String],
    ) -> Result<AlignedQuantitative, Box<dyn Error>> {
        accessors::align_quantitative_phenotypes(
            self,
            raw_quantitative_phenotypes,
            original_sample_ids,
        )
    }
    pub fn loaded_phenotypes(&self) -> Option<&LoadedPhenotypeIndex> {
        accessors::loaded_phenotypes(self)
    }
    /// Install `index`. The previous index stays resident while `index` is
    /// built and drops only once `index` is installed; a caller ending a
    /// slice calls [`Self::release_slice`] first so the two never coexist.
    pub(crate) fn replace_loaded_phenotypes(&mut self, index: LoadedPhenotypeIndex) {
        accessors::replace_loaded_phenotypes(self, index)
    }
    /// Drop the finished slice's loaded phenotypes before the next slice
    /// loads.
    pub(crate) fn release_slice(&mut self) {
        process::release_slice(self)
    }
    pub(crate) fn covariates_or_intercept(&self) -> &Array2<f64> {
        accessors::covariates_or_intercept(self)
    }
    pub(crate) fn process_quantitative_within(
        &self,
        variants: &[ETXRoaringGenotype],
        kept_variant_bitmap: Option<&Bitmap>,
        sample_filter: &SampleFilterBuilder,
        sample_set_id: &str,
        allowed_phenotype_ids: Option<&std::collections::HashSet<String>>,
        scope: shared::ComplementScope<'_>,
    ) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String> {
        accessors::process_quantitative_within(
            self,
            variants,
            kept_variant_bitmap,
            sample_filter,
            sample_set_id,
            allowed_phenotype_ids,
            scope,
        )
    }
    pub fn process_binary_with_ancestry_null_model(
        &self,
        variants: &[ETXRoaringGenotype],
        selection: variant_selection::VariantSelection<'_>,
        phenotypes: &[PhenotypeBitmap],
        sample_filter: &SampleFilterBuilder,
        sample_set_id: &str,
    ) -> Result<Vec<AssociationResult>, String> {
        accessors::process_binary_with_ancestry_null_model(
            self,
            variants,
            selection,
            phenotypes,
            sample_filter,
            sample_set_id,
        )
    }
    pub(crate) fn process_binary_within(
        &self,
        variants: &[ETXRoaringGenotype],
        selection: variant_selection::VariantSelection<'_>,
        phenotypes: &[PhenotypeBitmap],
        sample_filter: &SampleFilterBuilder,
        sample_set_id: &str,
        scope: shared::ComplementScope<'_>,
    ) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String> {
        accessors::process_binary_within(
            self,
            variants,
            selection,
            phenotypes,
            sample_filter,
            sample_set_id,
            scope,
        )
    }
    pub fn log_data_shapes_for_ancestry(
        &self,
        sample_set_id: &str,
        phenotypes: &[PhenotypeBitmap],
        sample_filter: &SampleFilterBuilder,
    ) {
        accessors::log_data_shapes_for_ancestry(self, sample_set_id, phenotypes, sample_filter)
    }
    /// Fit `sample_set_id`'s binary null models: for the slice now without
    /// LOCO, or in each chromosome scope as it opens with LOCO.
    pub(crate) fn fit_null_models(
        &self,
        phenotypes: &[PhenotypeBitmap],
        sample_set_id: &str,
        ancestry_bitmap: Option<&Bitmap>,
        genetic_data_chromosomes: Option<&std::collections::HashSet<String>>,
    ) -> Result<(), Box<dyn Error>> {
        null_model::fit_null_models(
            self,
            phenotypes,
            sample_set_id,
            ancestry_bitmap,
            genetic_data_chromosomes,
        )
    }
    pub fn has_loco_offsets(&self) -> bool {
        accessors::has_loco_offsets(self)
    }
    /// Whether any null model of `sample_set_id` is stored: the slice's, or
    /// the open scope's under LOCO.
    #[cfg(test)]
    pub(crate) fn has_null_models_for_ancestry(&self, sample_set_id: &str) -> bool {
        self.slice_null_fits.has_sample_set(sample_set_id)
            || self.chromosome_scope.current().is_some_and(|scope| {
                self.null_fits(scope.chromosome())
                    .is_some_and(|fits| fits.has_sample_set(sample_set_id))
            })
    }
    /// What forced Firth reprocessing of the pair on `chromosome` reads,
    /// resolved once per block for all of the pair's targets.
    pub(crate) fn firth_reprocess_target<'a>(
        &self,
        phenotype: &'a PhenotypeBitmap,
        sample_set_id: &str,
        chromosome: &str,
    ) -> Result<FirthReprocessTarget<'a>, super::coding_validation::FirthReprocessError> {
        firth_path::firth_reprocess_target(self, phenotype, sample_set_id, chromosome)
    }
    pub(crate) fn reprocess_variant_with_firth_within(
        &self,
        variant: &ETXRoaringGenotype,
        target: &FirthReprocessTarget<'_>,
        scope: shared::ComplementScope<'_>,
    ) -> Result<AssociationResult, super::coding_validation::FirthReprocessError> {
        firth_path::reprocess_variant_with_firth(self, variant, target, scope)
    }
    pub fn get_performance_stats(&self) -> String {
        accessors::get_performance_stats(self)
    }
    fn get_precomputed_null_model(
        &self,
        phenotype: &PhenotypeBitmap,
        chromosome: &str,
        sample_set_id: &str,
        use_firth_penalty: bool,
    ) -> Result<Arc<NullModel>, String> {
        accessors::get_precomputed_null_model(
            self,
            phenotype,
            chromosome,
            sample_set_id,
            use_firth_penalty,
        )
    }
    /// The projection the score path kept for one pair on `chromosome`.
    #[cfg(test)]
    pub(crate) fn cached_score_projection(
        &self,
        phenotype_id: &str,
        sample_set_id: &str,
        chromosome: &str,
    ) -> Option<Arc<PrecomputedProjection>> {
        self.projection_home(chromosome)
            .ok()?
            .get(phenotype_id, sample_set_id)
    }
    pub(crate) fn filter_phenotypes_with_loco_for_ancestry(
        &self,
        binary_phenotypes: &[&PhenotypeBitmap],
        quantitative_ids: &[String],
        sample_set_id: &str,
        required_chromosomes: &[String],
        ancestry: &Bitmap,
        min_samples: usize,
    ) -> Result<orchestration::LocoCoverageFilterOutcome, crate::loco_offset_repo::LocoCoverageError>
    {
        accessors::filter_phenotypes_with_loco_for_ancestry(
            self,
            binary_phenotypes,
            quantitative_ids,
            sample_set_id,
            required_chromosomes,
            ancestry,
            min_samples,
        )
    }
    pub(crate) fn decline_degenerate_binary_phenotypes<'a>(
        &self,
        binary_phenotypes: &'a [PhenotypeBitmap],
        sample_set_id: &str,
        ancestry_bitmap: Option<&Bitmap>,
        required_chromosomes: &[String],
    ) -> Vec<&'a PhenotypeBitmap> {
        accessors::decline_degenerate_binary_phenotypes(
            self,
            binary_phenotypes,
            sample_set_id,
            ancestry_bitmap,
            required_chromosomes,
        )
    }
    pub fn process_variants_with_sample_filter(
        &self,
        variants: &[ETXRoaringGenotype],
        selection: variant_selection::VariantSelection<'_>,
        phenotypes: &[PhenotypeBitmap],
        sample_filter: &SampleFilterBuilder,
        sample_set_id: &str,
    ) -> Result<Vec<AssociationResult>, String> {
        accessors::process_variants_with_sample_filter(
            self,
            variants,
            selection,
            phenotypes,
            sample_filter,
            sample_set_id,
        )
    }
    fn process_variants_optimized(
        &self,
        variants: &[ETXRoaringGenotype],
        selection: variant_selection::VariantSelection<'_>,
        phenotypes: &[PhenotypeBitmap],
        sample_filter: &SampleFilterBuilder,
        sample_set_id: &str,
    ) -> Result<Vec<AssociationResult>, String> {
        accessors::process_variants_optimized(
            self,
            variants,
            selection,
            phenotypes,
            sample_filter,
            sample_set_id,
        )
    }
    fn process_variants_optimized_with_row_filter_stats(
        &self,
        variants: &[ETXRoaringGenotype],
        selection: variant_selection::VariantSelection<'_>,
        phenotypes: &[PhenotypeBitmap],
        sample_filter: &SampleFilterBuilder,
        sample_set_id: &str,
    ) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String> {
        accessors::process_variants_optimized_with_row_filter_stats(
            self,
            variants,
            selection,
            phenotypes,
            sample_filter,
            sample_set_id,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{
        check_statistical_task_head, shared::EffectiveMacFilterDecision, RowEffectiveMacFilterStats,
    };
    use rayon::prelude::*;

    #[test]
    fn queued_statistical_tasks_stop_at_their_task_heads() {
        if !crate::test_support::rerun_in_fresh_process(
            module_path!(),
            "queued_statistical_tasks_stop_at_their_task_heads",
        ) {
            return;
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                empiroar_core::cancel::reset_cancel();
            }
        }
        let _reset = Reset;
        let started = std::sync::atomic::AtomicUsize::new(0);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();

        let result = pool.install(|| {
            (0..32usize)
                .into_par_iter()
                .map(|_| -> Result<(), String> {
                    check_statistical_task_head()?;
                    let prior = started.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if prior == 0 {
                        empiroar_core::cancel::request_cancel();
                    }
                    Ok(())
                })
                .collect::<Result<Vec<_>, _>>()
        });

        assert!(empiroar_core::cancel::is_cancelled_message(
            &result.expect_err("queued tasks must return cancellation")
        ));
        assert_eq!(started.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn row_effective_mac_filter_stats_record_tracks_decisions() {
        let mut stats = RowEffectiveMacFilterStats::default();
        stats.record(EffectiveMacFilterDecision::Pass);
        stats.record(EffectiveMacFilterDecision::BelowMin);
        stats.record(EffectiveMacFilterDecision::AboveMax);
        stats.record(EffectiveMacFilterDecision::BelowMin);

        assert_eq!(stats.dropped_below_min, 2);
        assert_eq!(stats.dropped_above_max, 1);
        assert_eq!(stats.total_dropped(), 3);
    }

    fn processor() -> super::VectorizedBatchProcessor {
        super::VectorizedBatchProcessorBuilder::new(
            vec!["s0".to_string()],
            super::VectorizedBatchConfig::default(),
            std::sync::Arc::new(crate::error_ledger::NoOpGwasRecorder),
            super::DatasetGenotypeCoding::STANDARD,
        )
        .build()
        .expect("processor")
    }

    #[test]
    fn variant_chromosome_refuses_a_row_missing_from_an_installed_cache() {
        let processor = processor();
        let cached = super::VariantIdentity {
            chrom: std::sync::Arc::from("7"),
            key_chrom: std::sync::Arc::from("chr7"),
            position: 5001,
            alleles: None,
        };
        processor.set_variant_metadata(std::sync::Arc::new(
            [("gene:GENE1:MASK:TX:0.01".to_string(), cached)].into(),
        ));

        assert_eq!(
            processor
                .variant_chromosome("gene:GENE1:MASK:TX:0.01")
                .expect("cached row")
                .as_ref(),
            "chr7"
        );
        let error = processor
            .variant_chromosome("gene:GENE2:MASK:TX:0.01")
            .expect_err("no parse fallback once a cache is installed");
        assert!(error.contains("gene:GENE2:MASK:TX:0.01"), "{error}");
    }

    #[test]
    fn variant_chromosome_parses_the_id_without_a_runner_cache() {
        let chromosome = processor()
            .variant_chromosome("chr9:1234:A:T")
            .expect("no cache installed");
        assert_eq!(chromosome.as_ref(), "chr9");
    }
}
