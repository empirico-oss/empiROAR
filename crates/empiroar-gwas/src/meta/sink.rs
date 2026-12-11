//! Synchronous, single-threaded meta-analysis core.
//!
//! [`MetaSink`] owns the per-block pivot, the aggregator, the min-cohorts
//! filter, the partitioned [`crate::results_repo::ResultsRepository<MetaResult>`],
//! and the run-end counters. Its API is the single seam every meta source
//! drives:
//!
//! - [`MetaSink::accept`] — pivot one batch of [`MetaInputRow`]s.
//! - [`MetaSink::flush_block`] — drain the pivot through the aggregator and
//!   write the resulting [`MetaResult`]s to the repository.
//! - [`MetaSink::publish_partitions`] — flush the pending block, then
//!   publish the named `(phenotype, chrom)` partitions.
//! - [`MetaSink::finalize`] — flush any pending block, finalize the
//!   repository, and return the run-end counters.
//!
//! No clock, no thread, no mpsc. The streaming GWAS path wraps `MetaSink` in
//! [`crate::meta::inline_observer::MetaBlockObserver`] (mpsc + worker
//! thread + clock); the offline replay path drives it synchronously from a
//! [`crate::meta::parquet_source::ParquetGwasResultsSource`].
//!
//! Write path (streaming): the production `StagingResultsRepository` offloads
//! Parquet encode + I/O to its own background writer thread, so `store_batch`
//! is a group-and-handoff, not a blocking write. Combined with the inline
//! observer's bounded channel, this keeps meta write latency from throttling
//! the GWAS compute thread.
//!
//! Resident-memory invariant: the pivot holds one entry per distinct
//! `(variant, phenotype)` seen since the last drain, each carrying up to
//! `n_cohorts` [`MetaContribution`]s:
//!
//! ```text
//! pivot_bytes ~= (block_variants * n_phenotypes)
//!                * (size_of::<MetaContribution>() * n_cohorts + key_overhead)
//! ```
//!
//! `key_overhead` is per-key, not per-contribution: the two key `Arc<str>`s
//! plus the value's chrom `Arc<str>` and position. Storing chrom/position once
//! per key (rather than on every `MetaContribution`) keeps the
//! `size_of::<MetaContribution>() * n_cohorts` term lean, which dominates for
//! multi-cohort variants.
//!
//! Because the streaming runner drains at every block boundary (see
//! `notify_observers_block_complete`), `block_variants` is bounded by the GWAS
//! block size (default 20k) rather than a whole chromosome, so peak pivot
//! memory is independent of chromosome length on the streaming path.
//!
//! The offline replay path drains once per `(chrom, phenotype)` group, so its
//! `block_variants` term is one chromosome's variants for one phenotype, not
//! the streaming block size. This is inherent (see
//! `parquet_source`'s "Parallelism and memory" for why a partial-group flush
//! would be incorrect); the replay reader bounds only its transient Arrow
//! buffer, not the pivot.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::meta::aggregator::VariantMetaAggregator;
use crate::meta::cohort_resolver::CohortResolver;
use crate::meta::contribution::CohortAdmission;
use crate::meta::debug_timing::MetaDebugTimer;
use crate::meta::input_row::MetaInputRow;
use crate::meta::regression_allowlist::RegressionAllowlist;
use crate::meta::result_record::{HeterogeneityStatus, MetaResult};
use crate::results_repo::ResultsRepository;
use empiroar_results::StagingResultsRepository;

mod pivot;
mod write;

pub(in crate::meta) use pivot::pool_variant;

#[cfg(test)]
#[path = "sink/tests.rs"]
mod tests;

#[cfg(test)]
pub(in crate::meta) use tests::RecordingSink;

/// Counters the sink owns. The sidecar copies the ones
/// [`crate::meta::metadata::MetaRunContext::payload`] lists. A field that
/// payload does not copy stays in the completion log.
#[derive(Debug, Clone, Default)]
pub struct MetaCounters {
    pub n_meta_records: u64,
    pub n_skipped_min_cohorts: u64,
    pub n_dropped_bad_se: u64,
    /// Count of per-cohort rows that carried a finite effect estimate but no
    /// usable standard error, so they could not enter the pool. A Fisher's
    /// exact row with no stored SE and no invertible statistic is one case.
    /// Counted at the pivot (before aggregation) so a rare-variant class that
    /// silently fails to pool is observable rather than invisible.
    pub n_dropped_no_usable_se: u64,
    /// Count of Fisher-exact rows with a non-degenerate 2x2 whose odds ratio
    /// saturated to 0 or infinity, making `beta = ln(OR)` non-finite. Counted
    /// only after the type list admits `FisherExact` and the cell-count and
    /// MAC gates have admitted the row. A default run excludes those rows
    /// earlier, so this counter stays 0.
    pub n_dropped_saturated_fisher_exact: u64,
    /// Count of per-cohort rows whose emitted headline is null (the kind
    /// describes the terminal test, or the in-memory p is non-finite). Not
    /// instruments; counted at the pivot so a finite score beta on a failed
    /// row is not reported as a missing effect.
    pub n_dropped_null_headline: u64,
    /// Count of duplicate per-cohort contributions dropped before pooling.
    /// A single `(phenotype, variant)` should have at most one contribution
    /// per cohort; extra rows for the same `cohort_idx` (e.g. replay against a
    /// non-compacted or legacy `append-naive` GWAS tree, or retry-duplicated rows)
    /// are collapsed to one so a cohort is never inverse-variance weighted
    /// twice. Duplicates for a given variant recompute the same statistics, so
    /// the retained row carries identical values; each dropped row is counted
    /// here.
    pub n_dropped_duplicate_cohort: u64,
    /// Subset of `n_dropped_duplicate_cohort` where the dropped row carried a
    /// `beta`/`se` that differed from the retained row for the same
    /// `cohort_idx`. The value-preservation premise behind the duplicate
    /// collapse (duplicates recompute identical statistics) does not hold for
    /// these rows: the duplicate with the smallest standard error, then the
    /// smallest beta, survives. Nonzero only under output-directory reuse
    /// across GWAS runs that produced different statistics for the same
    /// variant (legacy `append-naive` output).
    pub n_duplicate_cohort_divergent: u64,
    pub n_heterogeneity_computed: u64,
    pub n_heterogeneity_undefined_low_k: u64,
    pub n_heterogeneity_undefined_invalid_numeric: u64,
    /// Firth rows whose pooling SE was `|beta| / sqrt(chi_square)`, overriding
    /// a present stored SE. Not a separate drop reason.
    pub n_firth_se_recomputed: u64,
    /// Firth rows whose chi-square was at or below the floor and whose finite
    /// stored SE was kept.
    pub n_firth_se_wald_fallback: u64,
    /// Firth rows with no usable SE: no chi-square above the floor and no
    /// finite positive stored SE. Also counted in `n_dropped_no_usable_se`.
    pub n_firth_se_dropped: u64,
    /// Rows whose `min_cell_count` was below the run's per-cohort gate.
    /// Not a contribution. A saturated table or a Firth arm is not also
    /// counted.
    pub n_excluded_low_mcc: u64,
    /// Otherwise-poolable rows whose `min_cell_count` was below
    /// [`CohortAdmission::min_mcc`]. The first failed predicate wins, so a
    /// row that also fails MAC is counted only here.
    pub n_dropped_min_mcc: u64,
    /// Otherwise-poolable rows whose minor allele count was below
    /// [`CohortAdmission::min_mac`]. Counted only when MCC admitted the row.
    pub n_dropped_min_mac: u64,
    /// Fisher's exact rows dropped because the p-inversion had no usable SE.
    /// Also counted in `n_dropped_no_usable_se`.
    pub n_dropped_fisher_se_from_p: u64,
    /// Rows whose `regression_type` is outside the run's allow-list. Not a
    /// contribution. A Fisher's exact SE arm is not also counted.
    pub n_dropped_regression_type: u64,
    /// Replay cells whose `regression_type` was null, blank, or not a known
    /// label. Those rows are [`crate::entities::RegressionType::None`].
    /// Discover still opens the file. Inline never increments this: a
    /// computed result always has a known type.
    pub n_unrecognized_regression_type: u64,
    /// Admitted contributors whose `effect_allele` differed from the
    /// reference: the allele of the lowest-`cohort_idx` contributor of that
    /// variant, chosen when the variant is pooled. Not pooled, and beta is
    /// not flipped. A row that failed an earlier gate is not counted here.
    pub n_allele_mismatch: u64,
    /// Rows with a null or empty `effect_allele` that cleared every other
    /// per-row gate. Not a contribution. A row an earlier gate drops is
    /// counted there instead.
    pub n_dropped_no_allele: u64,
    /// Whether the list this sink was built with admits `None`. Stamped once
    /// in [`MetaSink::new`]. The warning reads this field so it cannot
    /// describe a different list than the one that counted the rows. Not a
    /// sidecar field. Public because `MetaCounters` is a field struct the
    /// sidecar tests build by name; the sink is the production writer.
    pub regression_list_admits_none: bool,
    /// Cohorts with an admitted contribution, per phenotype. Read only
    /// through the run's metadata payload.
    pub(crate) cohort_coverage: CohortCoverage,
}

/// Per phenotype, the cohorts that contributed at least one admitted row to
/// a pooled variant, counted before the minimum-cohort gate. One bit per
/// `cohort_idx`; [`MAX_COHORTS`] is 64.
///
/// The pivot drains variants in hash order, so phenotypes interleave: one
/// hash lookup per pooled variant, sorted once when rendered.
///
/// [`MAX_COHORTS`]: crate::meta::sink_builder::MAX_COHORTS
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct CohortCoverage(ahash::AHashMap<Arc<str>, u64>);

const _: () = assert!(crate::meta::sink_builder::MAX_COHORTS <= u64::BITS as usize);

impl CohortCoverage {
    /// Add the cohorts in `cohort_bits` to `phenotype_id`.
    pub(in crate::meta) fn observe(&mut self, phenotype_id: &Arc<str>, cohort_bits: u64) {
        match self.0.get_mut(&**phenotype_id) {
            Some(seen) => *seen |= cohort_bits,
            None => {
                self.0.insert(Arc::clone(phenotype_id), cohort_bits);
            }
        }
    }

    fn merge_from(&mut self, other: &Self) {
        for (phenotype_id, &cohort_bits) in &other.0 {
            self.observe(phenotype_id, cohort_bits);
        }
    }

    /// Each observed phenotype, in id order, against `cohorts` in
    /// `cohort_idx` order.
    pub(crate) fn per_phenotype(
        &self,
        cohorts: &[String],
    ) -> Vec<crate::meta::metadata::PhenotypeCohorts> {
        let mut sorted: Vec<(&str, u64)> = self
            .0
            .iter()
            .map(|(phenotype_id, &cohort_bits)| (&**phenotype_id, cohort_bits))
            .collect();
        sorted.sort_unstable_by_key(|&(phenotype_id, _)| phenotype_id);
        sorted
            .into_iter()
            .map(|(phenotype_id, cohort_bits)| {
                let contributed = |idx: usize| cohort_bits & (1u64 << idx) != 0;
                crate::meta::metadata::PhenotypeCohorts {
                    phenotype_id: phenotype_id.to_string(),
                    n_cohorts_contributing: cohort_bits.count_ones(),
                    cohorts_missing: cohorts
                        .iter()
                        .enumerate()
                        .filter(|&(idx, _)| !contributed(idx))
                        .map(|(_, cohort)| cohort.clone())
                        .collect(),
                }
            })
            .collect()
    }
}

impl MetaCounters {
    /// Count one emitted meta record and its heterogeneity status.
    pub(in crate::meta) fn count_record(&mut self, record: &MetaResult) {
        self.n_meta_records += 1;
        match record.heterogeneity_status {
            HeterogeneityStatus::Computed => self.n_heterogeneity_computed += 1,
            HeterogeneityStatus::UndefinedLowK => self.n_heterogeneity_undefined_low_k += 1,
            HeterogeneityStatus::UndefinedInvalidNumeric => {
                self.n_heterogeneity_undefined_invalid_numeric += 1
            }
        }
    }

    /// Add another group's counters. Replay merges only after that group
    /// returns `Ok`. A cancelled group is not added.
    pub(crate) fn merge_from(&mut self, other: &Self) {
        self.n_meta_records += other.n_meta_records;
        self.n_skipped_min_cohorts += other.n_skipped_min_cohorts;
        self.n_dropped_bad_se += other.n_dropped_bad_se;
        self.n_dropped_no_usable_se += other.n_dropped_no_usable_se;
        self.n_dropped_saturated_fisher_exact += other.n_dropped_saturated_fisher_exact;
        self.n_dropped_null_headline += other.n_dropped_null_headline;
        self.n_dropped_duplicate_cohort += other.n_dropped_duplicate_cohort;
        self.n_duplicate_cohort_divergent += other.n_duplicate_cohort_divergent;
        self.n_heterogeneity_computed += other.n_heterogeneity_computed;
        self.n_heterogeneity_undefined_low_k += other.n_heterogeneity_undefined_low_k;
        self.n_heterogeneity_undefined_invalid_numeric +=
            other.n_heterogeneity_undefined_invalid_numeric;
        self.n_firth_se_recomputed += other.n_firth_se_recomputed;
        self.n_firth_se_wald_fallback += other.n_firth_se_wald_fallback;
        self.n_firth_se_dropped += other.n_firth_se_dropped;
        self.n_excluded_low_mcc += other.n_excluded_low_mcc;
        self.n_dropped_min_mcc += other.n_dropped_min_mcc;
        self.n_dropped_min_mac += other.n_dropped_min_mac;
        self.n_dropped_fisher_se_from_p += other.n_dropped_fisher_se_from_p;
        self.n_dropped_regression_type += other.n_dropped_regression_type;
        self.n_unrecognized_regression_type += other.n_unrecognized_regression_type;
        self.n_allele_mismatch += other.n_allele_mismatch;
        self.n_dropped_no_allele += other.n_dropped_no_allele;
        self.cohort_coverage.merge_from(&other.cohort_coverage);
    }

    /// Emit one aggregate warning when a contributing cohort named a
    /// different `effect_allele` than the lowest cohort of that variant.
    /// Called at run end by both drivers. The pool does not log per row.
    pub fn warn_if_allele_mismatch(&self) {
        if self.n_allele_mismatch > 0 {
            log::warn!(
                "Meta-analysis: {} contributing cohort row(s) named a different effect_allele \
                 than the lowest contributing cohort and were not pooled. Beta was not flipped \
                 and alleles were not harmonized.",
                self.n_allele_mismatch,
            );
        }
    }

    /// Emit one aggregate warning when rows were dropped for a null or empty
    /// `effect_allele`. Called at run end by both drivers.
    pub fn warn_if_dropped_no_allele(&self) {
        if self.n_dropped_no_allele > 0 {
            log::warn!(
                "Meta-analysis: {} row(s) had a null or empty effect_allele and were not pooled.",
                self.n_dropped_no_allele,
            );
        }
    }

    /// Emit one aggregate warning when the run collapsed divergent duplicate
    /// per-cohort contributions. Single source of truth for the wording and
    /// threshold, called at run end by both the inline and replay drivers so
    /// the pure `dedup_collapse_cohorts` pass stays free of I/O policy.
    pub fn warn_if_duplicate_cohort_divergent(&self) {
        if self.n_duplicate_cohort_divergent > 0 {
            log::warn!(
                "Meta-analysis: {} duplicate per-cohort contribution(s) carried divergent beta/se; \
                 the duplicate with the smallest standard error, then the smallest beta, was \
                 pooled. This indicates output-directory reuse across differing GWAS runs.",
                self.n_duplicate_cohort_divergent,
            );
        }
    }

    /// Sentence the replay completion log prints for a blank or unknown cell.
    /// Tests assert this text. Replay is the only caller.
    #[must_use]
    pub fn unrecognized_regression_type_warning(&self) -> Option<String> {
        if self.n_unrecognized_regression_type == 0 {
            return None;
        }
        let fate = if self.regression_list_admits_none {
            "This run names None. A row that clears the cell-count and MAC gates is pooled when it has a finite beta and a finite positive SE. A row that clears those gates but has no usable SE is counted in dropped_no_usable_se and is not pooled. A row that clears those gates but has no finite beta is not pooled and increments no drop counter. A row that fails an earlier gate is counted there instead."
        } else {
            "This run's type list does not include None. A row is counted in dropped_regression_type only after the cell-count and MAC gates admit it. A row that fails an earlier gate is counted there instead, and is not pooled."
        };
        Some(format!(
            "Meta-analysis: {} GWAS row(s) had a blank or unknown regression_type; each is read as None. {fate}",
            self.n_unrecognized_regression_type,
        ))
    }

    /// One warning when replay read a null, blank, or unknown
    /// `regression_type` cell. Those rows are `None`. Discover does not fail.
    ///
    /// The drop sentence is true only when the list this sink was built with
    /// excludes `None`. A list that names `None` pools a row only when it has
    /// a finite beta and a finite positive SE. Replay is the only caller:
    /// inline never increments the count.
    pub fn warn_if_unrecognized_regression_type(&self) {
        if let Some(message) = self.unrecognized_regression_type_warning() {
            log::warn!("{message}");
        }
    }
}

/// Minimum-cohort gate applied before emitting a meta row.
#[derive(Debug, Clone, Copy)]
pub struct MinCohortFilter {
    pub min_cohorts: usize,
    pub require_all_cohorts: bool,
    /// Total cohort count from the resolver; required when
    /// `require_all_cohorts` is set.
    pub n_cohorts: usize,
}

impl MinCohortFilter {
    /// Decision for a per-variant contribution group of size `n_observed`.
    #[inline]
    pub fn admits(&self, n_observed: usize) -> bool {
        if n_observed < self.min_cohorts {
            return false;
        }
        if self.require_all_cohorts && n_observed != self.n_cohorts {
            return false;
        }
        true
    }
}

/// Append-skip-existing prune over the meta partition key
/// `(phenotype_id, chrom)`.
///
/// Meta's partition axis has no cohort dimension, so a run resuming into a
/// populated output must drop whole `(phenotype, chrom)` groups, not single
/// rows. This owns that decision as a value object (the meta analogue of
/// pheno-assoc's `SkipExistingFilter`): the sink builder fills it from its
/// output scan or from the pairs a caller already scanned, and
/// [`MetaSink::accept`] consults it per row before the pivot.
#[derive(Debug, Default, Clone)]
pub(crate) struct MetaSkipSet {
    /// Chromosomes by phenotype. A `BTreeMap`/`BTreeSet` pair gives an
    /// allocation-free membership check (`BTreeSet<String>::contains(&str)`
    /// borrows), so the per-row drop does not build a `(String, String)`
    /// key per row.
    chroms_by_phenotype: BTreeMap<String, BTreeSet<String>>,
}

impl MetaSkipSet {
    /// Build the prune set from `(phenotype_id, chrom)` pairs — the pair list
    /// the sink builder's output scan returns for `append-skip-existing`.
    pub(crate) fn from_pairs(pairs: impl IntoIterator<Item = (String, String)>) -> Self {
        let mut chroms_by_phenotype = BTreeMap::<String, BTreeSet<String>>::new();
        for (phenotype_id, chrom) in pairs {
            chroms_by_phenotype
                .entry(phenotype_id)
                .or_default()
                .insert(chrom);
        }
        Self {
            chroms_by_phenotype,
        }
    }

    /// Whether the `(phenotype_id, chrom)` partition must not be written.
    #[inline]
    pub(crate) fn contains(&self, phenotype_id: &str, chrom: &str) -> bool {
        self.chroms_by_phenotype
            .get(phenotype_id)
            .is_some_and(|chroms| chroms.contains(chrom))
    }
}

/// Synchronous meta-analysis core. Owns the pivot, aggregator, filter,
/// counters, and partitioned repository.
///
/// Single-threaded by design. The streaming GWAS path wraps a `MetaSink` in
/// an mpsc-fed worker thread; the replay path drives it directly. Both
/// converge on [`MetaSink::finalize`] and produce a [`MetaRunOutcome`] for
/// the metadata writer.
pub struct MetaSink {
    pub(super) aggregator: Arc<dyn VariantMetaAggregator>,
    pub(super) resolver: Arc<CohortResolver>,
    pub(super) filter: MinCohortFilter,
    pub(super) repo: Arc<dyn ResultsRepository<MetaResult>>,
    /// Present when [`crate::meta::sink_builder::MetaSinkBuilder`] built the
    /// sink. Replay uses it for `on_partition_complete`.
    pub(super) staging_repo: Option<Arc<StagingResultsRepository<MetaResult>>>,
    pub(super) pivot: pivot::VariantPivot,
    pub(super) out_batch: Vec<MetaResult>,
    pub(super) counters: MetaCounters,
    /// Per-cohort minimum cell count. `0` admits every row.
    pub(super) min_cohort_mcc: u32,
    /// Row gates applied after the null-headline and `min_cohort_mcc` checks
    /// and before [`MetaContribution::classify`] builds a contribution. The
    /// builder default is [`CohortAdmission::OFF`] so an unupdated test sink
    /// keeps the off admission. Production wiring always sets the configured
    /// policy.
    pub(super) cohort_admission: CohortAdmission,
    /// Regression types that may receive a weight. [`MetaSink::new`] takes
    /// the list. Production passes [`RegressionAllowlist::DEFAULT`].
    pub(super) regression_types: RegressionAllowlist,
    /// `(phenotype_id, chrom)` partitions already on disk under
    /// `append-skip-existing`. [`Self::accept`] drops their rows before the
    /// pivot so nothing stages for a partition the run must not write; this
    /// is the guard for the inline path, whose rows stream straight from the
    /// GWAS runner. Empty under the other write modes.
    pub(super) skip: MetaSkipSet,
    pub(super) debug_timer: MetaDebugTimer,
    /// Monotonic block counter so the debug-timing report can pin the
    /// slowest blocks to a stable identifier.
    pub(super) block_id: u64,
}

impl MetaSink {
    pub(crate) fn new(
        aggregator: Arc<dyn VariantMetaAggregator>,
        resolver: Arc<CohortResolver>,
        filter: MinCohortFilter,
        repo: Arc<dyn ResultsRepository<MetaResult>>,
        regression_types: RegressionAllowlist,
    ) -> Self {
        Self {
            aggregator,
            resolver,
            filter,
            repo,
            staging_repo: None,
            pivot: pivot::VariantPivot::new(),
            out_batch: Vec::new(),
            counters: MetaCounters {
                regression_list_admits_none: regression_types
                    .admits(&crate::entities::RegressionType::None),
                ..MetaCounters::default()
            },
            min_cohort_mcc: 5,
            cohort_admission: CohortAdmission::OFF,
            regression_types,
            skip: MetaSkipSet::default(),
            debug_timer: MetaDebugTimer::new(8),
            block_id: 0,
        }
    }

    /// Per-cohort cell-count gate. The default is `5`. A test that pins a
    /// formula rather than the gate passes `0`. Direct `MetaSink::new`
    /// callers share this default with the builder.
    pub(crate) fn with_min_cohort_mcc(mut self, min_cohort_mcc: u32) -> Self {
        self.min_cohort_mcc = min_cohort_mcc;
        self
    }

    /// Per-row MCC and MAC gates. The constructor default is
    /// [`CohortAdmission::OFF`].
    pub(crate) fn with_cohort_admission(mut self, admission: CohortAdmission) -> Self {
        self.cohort_admission = admission;
        self
    }

    /// Append-skip-existing prune, as computed by
    /// [`crate::meta::sink_builder::MetaSinkBuilder::build`] from its output
    /// scan. The constructor default is empty (write everything); the builder
    /// is the only production caller.
    pub(crate) fn with_skipped_partitions(mut self, skip: MetaSkipSet) -> Self {
        self.skip = skip;
        self
    }

    pub(crate) fn with_staging_repo(
        mut self,
        repo: Arc<StagingResultsRepository<MetaResult>>,
    ) -> Self {
        self.staging_repo = Some(repo);
        self
    }

    /// Number of declared cohorts, read from the sink's own resolver. The
    /// inline observer derives its bounded-channel capacity from this so the
    /// bound tracks cohort count without a second source of truth.
    pub(crate) fn n_cohorts(&self) -> usize {
        self.resolver.len()
    }

    /// Aggregator the replay window uses. Replay does not share this sink's pivot.
    pub(crate) fn aggregator(&self) -> Arc<dyn VariantMetaAggregator> {
        Arc::clone(&self.aggregator)
    }

    /// Cohort identity the replay window classifies against.
    pub(crate) fn resolver(&self) -> Arc<CohortResolver> {
        Arc::clone(&self.resolver)
    }

    /// Min-cohort gate. Copied into each replay window.
    pub(crate) fn filter(&self) -> MinCohortFilter {
        self.filter
    }

    /// Regression types that may enter the pool.
    pub(crate) fn regression_types(&self) -> &RegressionAllowlist {
        &self.regression_types
    }

    /// Per-cohort cell-count gate copied into each replay window.
    pub(crate) fn min_cohort_mcc(&self) -> u32 {
        self.min_cohort_mcc
    }

    /// Per-row MCC and MAC gates copied into each replay window.
    pub(crate) fn cohort_admission(&self) -> CohortAdmission {
        self.cohort_admission
    }

    /// Repository the replay scheduler writes through. `Send + Sync`.
    pub(crate) fn repo(&self) -> Arc<dyn ResultsRepository<MetaResult>> {
        Arc::clone(&self.repo)
    }

    /// Concrete staging repository, when this sink was built by
    /// [`crate::meta::sink_builder::MetaSinkBuilder`]. Replay calls
    /// `on_partition_complete` on it. A test sink that injected a trait
    /// object has none; finalize still compacts.
    pub(crate) fn staging_repo(&self) -> Option<Arc<StagingResultsRepository<MetaResult>>> {
        self.staging_repo.clone()
    }

    /// Run-end counters. The reject-reason table reads these after `accept`.
    #[cfg(test)]
    pub(crate) fn counters(&self) -> &MetaCounters {
        &self.counters
    }

    pub(crate) fn counters_mut(&mut self) -> &mut MetaCounters {
        &mut self.counters
    }

    /// Pivot one batch of rows. Iterator-based so columnar sources can pass
    /// `impl Iterator` without an intermediate `Vec`. The streaming path
    /// converts `&[AssociationResult]` to `MetaInputRow` on the worker
    /// stack and passes the resulting `map(...)` directly.
    ///
    /// Rows targeting a skipped partition (append-skip-existing) are
    /// dropped before the pivot, so nothing stages for a partition the run
    /// must not write.
    pub(crate) fn accept<'a, I: IntoIterator<Item = MetaInputRow<'a>>>(&mut self, rows: I) {
        let g = self.debug_timer.start();
        for row in rows {
            if self
                .skip
                .contains(row.phenotype_id.as_ref(), row.chrom.as_ref())
            {
                continue;
            }
            self.pivot.accept(
                &row,
                &self.resolver,
                &mut self.counters,
                self.min_cohort_mcc,
                self.cohort_admission,
                &self.regression_types,
            );
        }
        self.debug_timer.stop("pivot.accept", g);
    }
}

/// Operator-facing prefix for the offline replay meta-analysis path's
/// soft-fail warning. The phrase reflects the replay contract: there is no
/// upstream GWAS this run; the partial Parquet output is what we managed
/// to compute before the error.
pub const REPLAY_SOFT_FAIL_PREFIX: &str =
    "Meta-analysis replay soft-failed; partial Parquet output remains on disk";

/// Unified summary value object both modes return; turned into the sidecar
/// report by [`crate::meta::metadata::MetaRunContext::report`].
#[derive(Debug, Clone, Default)]
pub struct MetaRunOutcome {
    pub counters: MetaCounters,
    /// Streaming worker durations. `None` for the synchronous replay path,
    /// which has no per-message timing.
    pub durations: Option<crate::meta::inline_observer::MetaWorkerDurations>,
    /// `Some` when the worker failed; the run is then `status = failed`.
    pub error_message: Option<String>,
}

impl MetaRunOutcome {
    pub fn ok(counters: MetaCounters) -> Self {
        Self {
            counters,
            ..Self::default()
        }
    }

    pub fn failed(counters: MetaCounters, error_message: String) -> Self {
        Self {
            counters,
            durations: None,
            error_message: Some(error_message),
        }
    }

    /// Operator-facing soft-fail warning when the run did not complete
    /// cleanly. Returns `None` for `Ok` outcomes. `prefix` is a
    /// mode-specific phrase ("GWAS results are complete but meta output is
    /// incomplete", "partial Parquet output remains on disk", etc.) so
    /// streaming and replay handlers share one helper without diverging
    /// on the boilerplate around the message.
    pub fn soft_fail_message(&self, prefix: &str) -> Option<String> {
        self.error_message
            .as_deref()
            .map(|message| format!("{prefix}: {message}"))
    }
}
