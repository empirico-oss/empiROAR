//! Verbose, temporary cost attribution for the pheno-assoc engine.
//!
//! `PhenoAssocTiming` reports four wall-clock numbers, and `fit_seconds` is a
//! single bucket covering block IO, covariate screening, cohort assembly, linear
//! algebra, IRLS, and staging writes. That is enough to say a run was slow and
//! not enough to say why. This module attributes that bucket.
//!
//! # Feature gating
//!
//! When `pheno-assoc-profiling` is **disabled** (the default) every public item
//! is zero-sized and every method is an `#[inline(always)]` no-op, so call sites
//! need no `cfg` gates and optimised builds carry no cost and no extra symbols.
//! Mirrors [`empiroar_variant_ops::variant_qc_timing`]'s established shape.
//!
//! When **enabled**, the profiler accumulates phase nanoseconds, per-axis
//! distributions, and a bounded top-N slowest-pair list, and snapshots them into
//! the run metadata's `profile` object.
//!
//! # Contention is the design constraint
//!
//! The per-pair path runs on every rayon worker: 10k pairs locally, ~838k in
//! production. Folding into shared atomics per pair would put every worker on
//! the same cache lines that many times and make the instrument the bottleneck.
//! So the per-pair type ([`PairPhaseNanos`]) is a plain-`u64` `Copy` struct with
//! no synchronisation at all, workers accumulate into a worker-local
//! [`ChunkProfile`], and the fold into shared state happens **once per
//! predictor** -- `responses.len()` times fewer contended writes.
//! `Instant::now()` is ~20-25 ns, so five phases cost ~125 ns against a ~130 ms
//! pair: about one part in a million.
//!
//! # What these numbers can and cannot attribute
//!
//! - Per-pair phase sums are **aggregate CPU time across workers**, not wall
//!   clock. They are expected to exceed `fit_seconds` by up to the worker count.
//! - Block-load time is measured on the prefetch helper thread and therefore
//!   **overlaps** the fit it runs behind. It must never be subtracted from
//!   `fit_seconds`. The separately-reported *stall* (time the fit loop waited on
//!   `join`) is the part that actually cost wall clock.
//! - A column takes part in many pairs (the streaming loop re-reads the inner
//!   axis once per outer block), so a distribution entry's `total_ns` is a sum
//!   over all of them. Per-fit cost is `total_ns / pairs`, never `total_ns`.
//!
//! This module is intended to be deleted once the bottlenecks it finds are
//! fixed.

/// Which streamed axis a block load belongs to.
///
/// Both axes stream through the same [`crate::pheno_assoc::streaming`] code, so
/// the axis has to be supplied by the caller to keep the two apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProfileAxis {
    Predictor,
    Response,
}

// `ProfileGuard` is deliberately not re-exported: call sites obtain one from
// `PhenoAssocProfiler::start` / `PairPhaseNanos::start` and hand it straight back,
// never naming the type, which is what keeps them free of `cfg` gates.
#[cfg(not(feature = "pheno-assoc-profiling"))]
pub(crate) use disabled::{ChunkProfile, PairPhaseNanos, PhenoAssocProfiler};

#[cfg(feature = "pheno-assoc-profiling")]
pub(crate) use enabled::{ChunkProfile, PairPhaseNanos, PhenoAssocProfiler};

#[cfg(not(feature = "pheno-assoc-profiling"))]
mod disabled {
    use empiroar_results::StagingFinalizeProfile;

    use super::ProfileAxis;
    use crate::pheno_assoc::contingency::SeparationStatus;
    use crate::pheno_assoc::metadata::PhenoAssocProfile;

    /// Opaque start token. Zero-sized when profiling is off.
    #[derive(Debug, Clone, Copy)]
    pub(crate) struct ProfileGuard;

    /// Per-pair phase nanoseconds. Zero-sized when profiling is off, so every
    /// `record_*` call in the pair fitter compiles away entirely.
    #[derive(Debug, Default, Clone, Copy)]
    pub(crate) struct PairPhaseNanos;

    impl PairPhaseNanos {
        #[inline(always)]
        pub(crate) fn start() -> ProfileGuard {
            ProfileGuard
        }

        #[inline(always)]
        pub(crate) fn record_cohort(&mut self, _guard: ProfileGuard) {}

        #[inline(always)]
        pub(crate) fn record_fill(&mut self, _guard: ProfileGuard) {}

        #[inline(always)]
        pub(crate) fn record_residualize(&mut self, _guard: ProfileGuard) {}

        #[inline(always)]
        pub(crate) fn record_correlation(&mut self, _guard: ProfileGuard) {}

        #[inline(always)]
        pub(crate) fn record_regression(&mut self, _guard: ProfileGuard, _logistic: bool) {}

        #[inline(always)]
        pub(crate) fn record_irls(&mut self, _iterations: u32, _step_halvings: u32) {}

        #[inline(always)]
        pub(crate) fn record_separation(&mut self, _status: Option<SeparationStatus>) {}

        #[inline(always)]
        pub(crate) fn record_fisher(&mut self, _guard: ProfileGuard, _support: u32) {}

        #[inline(always)]
        pub(crate) fn record_gate_decline(&mut self, _logistic: bool) {}
    }

    /// Chunk-local accumulator. Zero-sized when profiling is off.
    #[derive(Debug, Default)]
    pub(crate) struct ChunkProfile;

    impl ChunkProfile {
        #[inline(always)]
        pub(crate) fn new() -> Self {
            Self
        }

        #[inline(always)]
        pub(crate) fn add_pair(&mut self, _predictor: &str, _response: &str, _p: PairPhaseNanos) {}

        #[inline(always)]
        pub(crate) fn record_store_batch(&mut self, _guard: ProfileGuard, _rows: usize) {}
    }

    /// No-op profiler used when `pheno-assoc-profiling` is disabled.
    #[derive(Debug, Default)]
    pub(crate) struct PhenoAssocProfiler;

    impl PhenoAssocProfiler {
        #[inline(always)]
        pub(crate) fn new() -> Self {
            Self
        }

        #[inline(always)]
        pub(crate) fn start() -> ProfileGuard {
            ProfileGuard
        }

        #[inline(always)]
        pub(crate) fn record_block_load(&self, _axis: ProfileAxis, _g: ProfileGuard, _cols: usize) {
        }

        #[inline(always)]
        pub(crate) fn record_block_stall(&self, _axis: ProfileAxis, _guard: ProfileGuard) {}

        #[inline(always)]
        pub(crate) fn record_screen(&self, _guard: ProfileGuard, _cache_hit: bool) {}

        /// Takes the split as a closure, not a value, so the `O(n_master)` walk
        /// that produces it is never executed in a default build. Passing
        /// `(u64, u64)` would have made the caller pay for a statistic this arm
        /// discards -- at production shape, `n_master` per response per block
        /// visit.
        #[inline(always)]
        pub(crate) fn record_response_split<F>(&self, _response: &str, _split: F)
        where
            F: FnOnce() -> (u64, u64),
        {
        }

        #[inline(always)]
        pub(crate) fn record_block_shape(&self, _predictors: usize, _responses: usize, _mc: usize) {
        }

        #[inline(always)]
        pub(crate) fn fold_chunk(&self, _chunk: ChunkProfile) {}

        /// Always `None` when disabled, so the metadata field is omitted and the
        /// sidecar serialises byte-identically to a pre-instrumentation build.
        #[inline(always)]
        pub(crate) fn snapshot(
            &self,
            _staging: &StagingFinalizeProfile,
        ) -> Option<PhenoAssocProfile> {
            None
        }

        #[inline(always)]
        pub(crate) fn distribution_json(&self) -> Option<String> {
            None
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn disabled_profiler_surface_is_callable_and_yields_nothing() {
            // Registers the symbols and proves the whole call surface used by the
            // engine compiles and runs without `cfg` gates in the default build.
            let profiler = PhenoAssocProfiler::new();
            let guard = PhenoAssocProfiler::start();
            profiler.record_block_load(ProfileAxis::Predictor, guard, 512);
            profiler.record_block_stall(ProfileAxis::Response, guard);
            profiler.record_screen(guard, true);
            profiler.record_response_split("r", || (10, 20));
            profiler.record_block_shape(512, 10, 16);

            let mut pair: PairPhaseNanos = Default::default();
            pair.record_cohort(PairPhaseNanos::start());
            pair.record_fill(PairPhaseNanos::start());
            pair.record_residualize(PairPhaseNanos::start());
            pair.record_correlation(PairPhaseNanos::start());
            pair.record_regression(PairPhaseNanos::start(), true);
            pair.record_irls(7, 2);
            pair.record_separation(Some(SeparationStatus::Complete));
            pair.record_fisher(PairPhaseNanos::start(), 1_234);
            pair.record_gate_decline(true);

            let mut chunk = ChunkProfile::new();
            chunk.add_pair("p", "r", pair);
            chunk.record_store_batch(PhenoAssocProfiler::start(), 10);
            profiler.fold_chunk(chunk);

            assert!(profiler
                .snapshot(&StagingFinalizeProfile::default())
                .is_none());
            assert!(profiler.distribution_json().is_none());
        }

        /// The response split costs one pass over every master sample, and in a
        /// default build nothing consumes it. Taking it as a closure is what
        /// makes that cost disappear rather than merely go unread, so this
        /// asserts the closure is *never called* -- the regression it guards is
        /// someone "simplifying" the signature back to `(cases, controls)`,
        /// which reintroduces an `n_master * n_responses * outer_blocks` walk
        /// that no build has any use for.
        #[test]
        fn a_disabled_profiler_never_evaluates_the_response_split() {
            let profiler = PhenoAssocProfiler::new();
            let mut called = false;
            profiler.record_response_split("r", || {
                called = true;
                (10, 20)
            });
            assert!(
                !called,
                "the split closure must not run when profiling is disabled"
            );
        }
    }
}

#[cfg(feature = "pheno-assoc-profiling")]
mod enabled {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;
    use std::time::Instant;

    use super::ProfileAxis;
    use empiroar_results::StagingFinalizeProfile;

    use crate::pheno_assoc::contingency::SeparationStatus;
    use crate::pheno_assoc::metadata::{
        PhenoAssocAxisCost, PhenoAssocBlockIoProfile, PhenoAssocFinalizeProfile,
        PhenoAssocGateProfile, PhenoAssocIterationHistogram, PhenoAssocPairPhaseProfile,
        PhenoAssocProfile, PhenoAssocSaturationProfile, PhenoAssocScreenProfile,
        PhenoAssocSlowPair, PhenoAssocStagingProfile,
    };

    /// How many slowest pairs to retain. Bounded so production's ~838k pairs
    /// cannot grow this without limit.
    const SLOW_PAIR_CAPACITY: usize = 50;

    /// Saturating `Duration` -> ns, mirroring `SampleSetTestTimingAccumulator`'s
    /// helper so the two accumulators round-trip identically.
    #[inline]
    fn elapsed_ns(guard: ProfileGuard) -> u64 {
        guard.start.elapsed().as_nanos().min(u64::MAX as u128) as u64
    }

    #[inline]
    fn add_ns(target: &AtomicU64, ns: u64) {
        target.fetch_add(ns, Ordering::Relaxed);
    }

    /// Start token for a timed span. `Drop` is deliberately not implemented: a
    /// forgotten `record_*` should be a visible logic error, not a silent zero.
    #[derive(Debug, Clone, Copy)]
    pub(crate) struct ProfileGuard {
        start: Instant,
    }

    /// One pair's phase nanoseconds.
    ///
    /// Plain `u64`s and `Copy`: this crosses the per-pair path, which is the one
    /// place synchronisation would be measurable.
    #[derive(Debug, Default, Clone, Copy)]
    pub(crate) struct PairPhaseNanos {
        pub(crate) cohort_ns: u64,
        pub(crate) fill_ns: u64,
        pub(crate) residualize_ns: u64,
        pub(crate) correlation_ns: u64,
        pub(crate) regression_ns: u64,
        /// Time in the Fisher preflight kernel, kept out of `regression_ns`.
        ///
        /// Its own counter because the kernel walks the hypergeometric support, so
        /// its cost scales with the margins rather than being a per-table
        /// constant. Folded into `regression_ns` it would be unmeasurable, and it
        /// is the number that decides whether a support cap is worth adding.
        pub(crate) fisher_ns: u64,
        /// Support size of the table this pair's screen walked, or 0 if it did not
        /// run. Paired with `fisher_ns` this yields ns-per-iteration, which is the
        /// only way to project the kernel's cost at other margins.
        pub(crate) fisher_support: u64,
        /// Whether the preflight gate declined this pair.
        pub(crate) gate_declined: bool,
        /// Whether that decline was on the logistic path. Meaningless unless
        /// `gate_declined`; kept a plain `bool` rather than folded into an
        /// `Option` so the struct stays `Copy` and `Default`.
        pub(crate) gate_declined_logistic: bool,
        pub(crate) is_logistic: bool,
        pub(crate) irls_iterations: u32,
        pub(crate) irls_step_halvings: u32,
        /// This pair's separation class, for the iteration histogram's cross-tab.
        ///
        /// Three-valued rather than `Option<SeparationStatus>` so the type stays
        /// `Copy` and `Default`: `Unmeasured` is a linear pair (nothing to
        /// attribute), while `Unclassified` is a *logistic* pair with a
        /// quantitative axis, so no 2x2 table exists. Collapsing those two would
        /// make the histogram's `pairs` totals stop reconciling with the logistic
        /// pair count.
        pub(crate) separation: PairSeparation,
    }

    /// Separation class of one pair as recorded for cost attribution.
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum PairSeparation {
        /// Not a logistic pair; contributes to no histogram bucket.
        #[default]
        Unmeasured,
        /// Logistic, but at least one axis is quantitative so there is no
        /// cross-tab to read.
        Unclassified,
        Ordinary,
        Quasi,
        Complete,
        /// A constant axis. Bucketed with `unclassified` in the reported histogram:
        /// like a quantitative axis, it is a pair the pre-check does not act on, and
        /// giving it its own class would add a row that answers no question the
        /// histogram exists to answer.
        Degenerate,
    }

    impl PairPhaseNanos {
        #[inline]
        pub(crate) fn start() -> ProfileGuard {
            ProfileGuard {
                start: Instant::now(),
            }
        }

        #[inline]
        pub(crate) fn record_cohort(&mut self, guard: ProfileGuard) {
            self.cohort_ns += elapsed_ns(guard);
        }

        #[inline]
        pub(crate) fn record_fill(&mut self, guard: ProfileGuard) {
            self.fill_ns += elapsed_ns(guard);
        }

        #[inline]
        pub(crate) fn record_residualize(&mut self, guard: ProfileGuard) {
            self.residualize_ns += elapsed_ns(guard);
        }

        #[inline]
        pub(crate) fn record_correlation(&mut self, guard: ProfileGuard) {
            self.correlation_ns += elapsed_ns(guard);
        }

        #[inline]
        pub(crate) fn record_regression(&mut self, guard: ProfileGuard, logistic: bool) {
            self.regression_ns += elapsed_ns(guard);
            self.is_logistic = logistic;
        }

        #[inline]
        pub(crate) fn record_irls(&mut self, iterations: u32, step_halvings: u32) {
            self.irls_iterations += iterations;
            self.irls_step_halvings += step_halvings;
        }

        /// Credit the Fisher preflight kernel's time and the support it walked.
        #[inline]
        pub(crate) fn record_fisher(&mut self, guard: ProfileGuard, support: u32) {
            self.fisher_ns += elapsed_ns(guard);
            self.fisher_support += u64::from(support);
        }

        /// Mark this pair as declined by the preflight gate.
        ///
        /// `logistic` is taken here rather than read from `is_logistic` because the
        /// decline is recorded *before* `record_regression` on some paths, and
        /// relying on field ordering to make one counter agree with another is the
        /// kind of coupling that silently mis-attributes a whole run.
        #[inline]
        pub(crate) fn record_gate_decline(&mut self, logistic: bool) {
            self.gate_declined = true;
            self.gate_declined_logistic = logistic;
        }

        /// Record the pair's separation class. `None` means the pair is logistic
        /// but has no 2x2 table (a quantitative axis).
        #[inline]
        pub(crate) fn record_separation(&mut self, status: Option<SeparationStatus>) {
            self.separation = match status {
                None => PairSeparation::Unclassified,
                Some(SeparationStatus::None) => PairSeparation::Ordinary,
                Some(SeparationStatus::Quasi) => PairSeparation::Quasi,
                Some(SeparationStatus::Complete) => PairSeparation::Complete,
                // A constant axis is not separation and is not rejected by the
                // pre-check, so crediting it to the separated class would inflate
                // the very number that measures the pre-check's reach.
                Some(SeparationStatus::Degenerate) => PairSeparation::Degenerate,
            };
        }

        /// Total measured phase time for this pair.
        #[inline]
        pub(crate) fn total_ns(&self) -> u64 {
            self.cohort_ns
                + self.fill_ns
                + self.residualize_ns
                + self.correlation_ns
                + self.regression_ns
                // Included, or the reported phase split would not sum to the
                // per-pair total -- and this profile's whole claim is about where
                // the time went. The Fisher kernel runs on every estimable 2x2,
                // not only when a gate is configured to read its p.
                + self.fisher_ns
        }
    }

    /// Per-axis-column cost, accumulated across every pair that column took part
    /// in.
    ///
    /// There is deliberately no "visits" field. The streaming loop re-reads the
    /// inner axis once per outer block, so a column is fit repeatedly -- but
    /// `pairs` already counts every one of those fits, and `total_ns / pairs` is
    /// the unambiguous per-fit cost. A separate visit counter would have to mean
    /// different things on the two axes (predictors are partitioned across rayon
    /// chunks; responses appear in every chunk) and would invite exactly the
    /// misreading it was meant to prevent.
    #[derive(Debug, Default, Clone, Copy)]
    struct AxisCost {
        pairs: u64,
        total_ns: u64,
        max_ns: u64,
        irls_iterations: u64,
        logistic_pairs: u64,
    }

    impl AxisCost {
        fn add(&mut self, pair: &PairPhaseNanos) {
            let ns = pair.total_ns();
            self.pairs += 1;
            self.total_ns += ns;
            self.max_ns = self.max_ns.max(ns);
            self.irls_iterations += u64::from(pair.irls_iterations);
            if pair.is_logistic {
                self.logistic_pairs += 1;
            }
        }

        fn merge(&mut self, other: &AxisCost) {
            self.pairs += other.pairs;
            self.total_ns += other.total_ns;
            self.max_ns = self.max_ns.max(other.max_ns);
            self.irls_iterations += other.irls_iterations;
            self.logistic_pairs += other.logistic_pairs;
        }
    }

    /// A retained slow pair.
    #[derive(Debug, Clone)]
    struct SlowPair {
        predictor_id: String,
        response_id: String,
        phases: PairPhaseNanos,
    }

    /// Worker-local accumulator for one predictor's pairs.
    ///
    /// A worker creates one per predictor, accumulates that predictor's whole
    /// response loop into it with no synchronization at all, and folds it into the
    /// shared profiler exactly once. So the shared atomics and mutexes are touched
    /// once per predictor rather than once per pair -- `responses.len()` times
    /// cheaper, which at production shape is the difference between ~8.4k folds
    /// and ~838k.
    #[derive(Debug, Default)]
    pub(crate) struct ChunkProfile {
        pairs: u64,
        phases: PairPhaseNanos,
        per_predictor: HashMap<String, AxisCost>,
        per_response: HashMap<String, AxisCost>,
        slow_pairs: Vec<SlowPair>,
        store_batch_ns: u64,
        store_batch_calls: u64,
        store_batch_rows: u64,
        iteration_histogram: PhenoAssocIterationHistogram,
        gate: PhenoAssocGateProfile,
    }

    impl ChunkProfile {
        pub(crate) fn new() -> Self {
            Self::default()
        }

        /// Credit one fitted pair to the chunk.
        pub(crate) fn add_pair(&mut self, predictor: &str, response: &str, pair: PairPhaseNanos) {
            self.pairs += 1;
            self.phases.cohort_ns += pair.cohort_ns;
            self.phases.fill_ns += pair.fill_ns;
            self.phases.residualize_ns += pair.residualize_ns;
            self.phases.correlation_ns += pair.correlation_ns;
            self.phases.regression_ns += pair.regression_ns;
            self.phases.fisher_ns += pair.fisher_ns;
            self.phases.fisher_support += pair.fisher_support;
            self.phases.irls_iterations += pair.irls_iterations;
            self.phases.irls_step_halvings += pair.irls_step_halvings;

            // Bucket by separation class. Rejected-by-pre-check pairs land here
            // too, at zero iterations, which is what makes the before/after
            // comparison legible: the `separated` row's `iterations` collapsing to
            // ~0 while its `pairs` stays put is exactly the intended effect.
            let buckets = match pair.separation {
                PairSeparation::Unmeasured => None,
                PairSeparation::Unclassified | PairSeparation::Degenerate => {
                    Some(&mut self.iteration_histogram.unclassified)
                }
                PairSeparation::Ordinary => Some(&mut self.iteration_histogram.ordinary),
                PairSeparation::Quasi => Some(&mut self.iteration_histogram.quasi_separated),
                PairSeparation::Complete => Some(&mut self.iteration_histogram.separated),
            };
            if let Some(buckets) = buckets {
                buckets.add(pair.irls_iterations, pair.gate_declined);
            }

            // Counted here as well as in the histogram above, because that one is
            // logistic-only: a declined *linear* pair reaches no bucket, so without
            // this the gate's reach on the quantitative path -- the coverage the 2x2
            // screen never had -- would be invisible.
            if pair.gate_declined {
                if pair.gate_declined_logistic {
                    self.gate.declined_logistic += 1;
                } else {
                    self.gate.declined_linear += 1;
                }
            }

            self.per_predictor
                .entry(predictor.to_string())
                .or_default()
                .add(&pair);
            self.per_response
                .entry(response.to_string())
                .or_default()
                .add(&pair);

            self.slow_pairs.push(SlowPair {
                predictor_id: predictor.to_string(),
                response_id: response.to_string(),
                phases: pair,
            });
            if self.slow_pairs.len() > SLOW_PAIR_CAPACITY * 2 {
                trim_slow_pairs(&mut self.slow_pairs);
            }
        }

        pub(crate) fn record_store_batch(&mut self, guard: ProfileGuard, rows: usize) {
            self.store_batch_ns += elapsed_ns(guard);
            self.store_batch_calls += 1;
            self.store_batch_rows += rows as u64;
        }
    }

    /// Keep only the slowest [`SLOW_PAIR_CAPACITY`] entries.
    fn trim_slow_pairs(pairs: &mut Vec<SlowPair>) {
        pairs.sort_by(|a, b| b.phases.total_ns().cmp(&a.phases.total_ns()));
        pairs.truncate(SLOW_PAIR_CAPACITY);
    }

    /// Per-axis block IO counters.
    #[derive(Debug, Default)]
    struct AxisIo {
        load_ns: AtomicU64,
        loads: AtomicU64,
        columns: AtomicU64,
        stall_ns: AtomicU64,
        stalls: AtomicU64,
    }

    /// Run-scoped shared profiler.
    #[derive(Debug, Default)]
    pub(crate) struct PhenoAssocProfiler {
        predictor_io: AxisIo,
        response_io: AxisIo,

        pairs: AtomicU64,
        cohort_ns: AtomicU64,
        fill_ns: AtomicU64,
        residualize_ns: AtomicU64,
        correlation_ns: AtomicU64,
        regression_ns: AtomicU64,
        fisher_ns: AtomicU64,
        fisher_support_total: AtomicU64,
        irls_iterations: AtomicU64,
        irls_step_halvings: AtomicU64,

        screen_ns: AtomicU64,
        screen_calls: AtomicU64,
        screen_cache_hits: AtomicU64,

        gate_declined_logistic: AtomicU64,
        gate_declined_linear: AtomicU64,

        store_batch_ns: AtomicU64,
        store_batch_calls: AtomicU64,
        store_batch_rows: AtomicU64,

        blocks: AtomicU64,
        predictor_block_cols_total: AtomicU64,
        predictor_block_cols_min: AtomicU64,
        min_chunk_total: AtomicU64,

        per_predictor: Mutex<HashMap<String, AxisCost>>,
        per_response: Mutex<HashMap<String, AxisCost>>,
        response_cases: Mutex<HashMap<String, (u64, u64)>>,
        slow_pairs: Mutex<Vec<SlowPair>>,
        iteration_histogram: Mutex<PhenoAssocIterationHistogram>,
    }

    impl PhenoAssocProfiler {
        pub(crate) fn new() -> Self {
            Self {
                // Tracked as a running minimum, so it must not start at zero.
                predictor_block_cols_min: AtomicU64::new(u64::MAX),
                ..Default::default()
            }
        }

        #[inline]
        pub(crate) fn start() -> ProfileGuard {
            ProfileGuard {
                start: Instant::now(),
            }
        }

        fn axis(&self, axis: ProfileAxis) -> &AxisIo {
            match axis {
                ProfileAxis::Predictor => &self.predictor_io,
                ProfileAxis::Response => &self.response_io,
            }
        }

        /// Time spent materialising a block. Runs on the prefetch helper thread
        /// for every block after the first, so this **overlaps** the fit and is
        /// not subtractable from `fit_seconds`.
        pub(crate) fn record_block_load(
            &self,
            axis: ProfileAxis,
            guard: ProfileGuard,
            columns: usize,
        ) {
            let io = self.axis(axis);
            add_ns(&io.load_ns, elapsed_ns(guard));
            io.loads.fetch_add(1, Ordering::Relaxed);
            io.columns.fetch_add(columns as u64, Ordering::Relaxed);
        }

        /// Time the fit loop blocked on the prefetch `join`. Unlike
        /// [`Self::record_block_load`] this **did** cost wall clock: it is the
        /// rayon pool sitting idle waiting for IO.
        pub(crate) fn record_block_stall(&self, axis: ProfileAxis, guard: ProfileGuard) {
            let io = self.axis(axis);
            add_ns(&io.stall_ns, elapsed_ns(guard));
            io.stalls.fetch_add(1, Ordering::Relaxed);
        }

        /// One covariate-screen call. `cache_hit` distinguishes the memoised
        /// revisit from the real screen, so the cache's value is visible.
        pub(crate) fn record_screen(&self, guard: ProfileGuard, cache_hit: bool) {
            add_ns(&self.screen_ns, elapsed_ns(guard));
            self.screen_calls.fetch_add(1, Ordering::Relaxed);
            if cache_hit {
                self.screen_cache_hits.fetch_add(1, Ordering::Relaxed);
            }
        }

        /// Case/control split for a response, so a slow response is explainable
        /// (BT cost tracks case count through IRLS iterations).
        ///
        /// `split` is a closure evaluated only on the first sighting of
        /// `response`. Two reasons, and both are why the signature is not
        /// `(cases, controls)`:
        ///
        /// - Producing the split walks every master sample. The disabled arm of
        ///   this module drops the closure unevaluated, so a default build does
        ///   not pay for a statistic it discards.
        /// - The inner streamed axis is re-read once per outer block, so a
        ///   response is visited up to `ceil(n_outer / block_size)` times. The
        ///   split is a property of the column, identical on every visit, so
        ///   only the first one does the work -- mirroring
        ///   `CovariateScreenCache`, which memoises the other per-response
        ///   quantity for the same reason.
        pub(crate) fn record_response_split<F>(&self, response: &str, split: F)
        where
            F: FnOnce() -> (u64, u64),
        {
            let mut cases = self
                .response_cases
                .lock()
                .expect("pheno-assoc profiler poisoned");
            // `contains_key` before `split()` rather than `or_insert_with`: the
            // entry API would need the owned `String` key built on every visit,
            // and the point here is that a revisit does no work.
            if cases.contains_key(response) {
                return;
            }
            cases.insert(response.to_string(), split());
        }

        /// Block geometry, for the "is the pool starved?" question. A predictor
        /// block narrower than the pool cannot saturate it however fast the fits
        /// are.
        pub(crate) fn record_block_shape(
            &self,
            predictors: usize,
            _responses: usize,
            min_chunk: usize,
        ) {
            self.blocks.fetch_add(1, Ordering::Relaxed);
            self.predictor_block_cols_total
                .fetch_add(predictors as u64, Ordering::Relaxed);
            self.min_chunk_total
                .fetch_add(min_chunk as u64, Ordering::Relaxed);
            self.predictor_block_cols_min
                .fetch_min(predictors as u64, Ordering::Relaxed);
        }

        /// Fold a finished chunk into shared state. The only place per-pair data
        /// crosses a synchronisation boundary.
        pub(crate) fn fold_chunk(&self, chunk: ChunkProfile) {
            self.pairs.fetch_add(chunk.pairs, Ordering::Relaxed);
            add_ns(&self.cohort_ns, chunk.phases.cohort_ns);
            add_ns(&self.fill_ns, chunk.phases.fill_ns);
            add_ns(&self.residualize_ns, chunk.phases.residualize_ns);
            add_ns(&self.correlation_ns, chunk.phases.correlation_ns);
            add_ns(&self.regression_ns, chunk.phases.regression_ns);
            add_ns(&self.fisher_ns, chunk.phases.fisher_ns);
            self.fisher_support_total
                .fetch_add(chunk.phases.fisher_support, Ordering::Relaxed);
            self.irls_iterations
                .fetch_add(u64::from(chunk.phases.irls_iterations), Ordering::Relaxed);
            self.irls_step_halvings.fetch_add(
                u64::from(chunk.phases.irls_step_halvings),
                Ordering::Relaxed,
            );

            add_ns(&self.store_batch_ns, chunk.store_batch_ns);
            self.store_batch_calls
                .fetch_add(chunk.store_batch_calls, Ordering::Relaxed);
            self.store_batch_rows
                .fetch_add(chunk.store_batch_rows, Ordering::Relaxed);

            merge_axis(&self.per_predictor, chunk.per_predictor);
            merge_axis(&self.per_response, chunk.per_response);

            self.gate_declined_logistic
                .fetch_add(chunk.gate.declined_logistic, Ordering::Relaxed);
            self.gate_declined_linear
                .fetch_add(chunk.gate.declined_linear, Ordering::Relaxed);

            self.iteration_histogram
                .lock()
                .expect("pheno-assoc profiler poisoned")
                .merge(&chunk.iteration_histogram);

            let mut slow = self
                .slow_pairs
                .lock()
                .expect("pheno-assoc profiler poisoned");
            slow.extend(chunk.slow_pairs);
            if slow.len() > SLOW_PAIR_CAPACITY * 2 {
                trim_slow_pairs(&mut slow);
            }
        }

        pub(crate) fn snapshot(
            &self,
            staging: &StagingFinalizeProfile,
        ) -> Option<PhenoAssocProfile> {
            let pairs = self.pairs.load(Ordering::Relaxed);
            let blocks = self.blocks.load(Ordering::Relaxed);
            Some(PhenoAssocProfile {
                pairs_measured: pairs,
                block_io: PhenoAssocBlockIoProfile {
                    predictor_load_seconds: secs(&self.predictor_io.load_ns),
                    predictor_loads: self.predictor_io.loads.load(Ordering::Relaxed),
                    predictor_columns_loaded: self.predictor_io.columns.load(Ordering::Relaxed),
                    predictor_stall_seconds: secs(&self.predictor_io.stall_ns),
                    response_load_seconds: secs(&self.response_io.load_ns),
                    response_loads: self.response_io.loads.load(Ordering::Relaxed),
                    response_columns_loaded: self.response_io.columns.load(Ordering::Relaxed),
                    response_stall_seconds: secs(&self.response_io.stall_ns),
                },
                pair_phases: PhenoAssocPairPhaseProfile {
                    cohort_seconds: secs(&self.cohort_ns),
                    fill_seconds: secs(&self.fill_ns),
                    residualize_seconds: secs(&self.residualize_ns),
                    correlation_seconds: secs(&self.correlation_ns),
                    regression_seconds: secs(&self.regression_ns),
                    fisher_seconds: secs(&self.fisher_ns),
                    fisher_support_total: self.fisher_support_total.load(Ordering::Relaxed),
                    irls_iterations: self.irls_iterations.load(Ordering::Relaxed),
                    irls_step_halvings: self.irls_step_halvings.load(Ordering::Relaxed),
                    // Omitted entirely on a run with no logistic pairs, so four
                    // zero blocks cannot be read as a measured result.
                    iteration_histogram: match self.iteration_histogram.lock() {
                        Ok(hist) if !hist.is_empty() => Some(hist.clone()),
                        _ => None,
                    },
                },
                screening: PhenoAssocScreenProfile {
                    screen_seconds: secs(&self.screen_ns),
                    screen_calls: self.screen_calls.load(Ordering::Relaxed),
                    screen_cache_hits: self.screen_cache_hits.load(Ordering::Relaxed),
                },
                // Omitted when the gate declined nothing, so a run with no gate
                // does not emit zeros that read as "the gate found nothing to
                // decline". Whether a gate was configured at all is recorded in the
                // parameters block, which is the right place for it.
                correlation_gate: Some(PhenoAssocGateProfile {
                    declined_logistic: self.gate_declined_logistic.load(Ordering::Relaxed),
                    declined_linear: self.gate_declined_linear.load(Ordering::Relaxed),
                })
                .filter(|gate| !gate.is_empty()),
                staging: PhenoAssocStagingProfile {
                    store_batch_seconds: secs(&self.store_batch_ns),
                    store_batch_calls: self.store_batch_calls.load(Ordering::Relaxed),
                    store_batch_rows: self.store_batch_rows.load(Ordering::Relaxed),
                    staged_files_written: Some(staging.staged_files_written),
                    staged_rows_written: Some(staging.staged_rows_written),
                    mean_rows_per_staged_file: Some(staging.mean_rows_per_staged_file()),
                    finalize: Some(PhenoAssocFinalizeProfile {
                        writer_join_seconds: staging.writer_join_seconds,
                        pending_compaction_seconds: staging.pending_compaction_seconds,
                        wait_for_compactions_seconds: staging.wait_for_compactions_seconds,
                        final_compaction_seconds: staging.final_compaction_seconds,
                        coordinator_shutdown_seconds: staging.coordinator_shutdown_seconds,
                        cleanup_seconds: staging.cleanup_seconds,
                        total_seconds: staging.total_seconds,
                    }),
                },
                saturation: PhenoAssocSaturationProfile {
                    rayon_threads: rayon::current_num_threads() as u64,
                    blocks_fit: blocks,
                    mean_predictor_block_columns: mean(
                        self.predictor_block_cols_total.load(Ordering::Relaxed),
                        blocks,
                    ),
                    min_predictor_block_columns: match self
                        .predictor_block_cols_min
                        .load(Ordering::Relaxed)
                    {
                        u64::MAX => 0,
                        v => v,
                    },
                    mean_min_chunk: mean(self.min_chunk_total.load(Ordering::Relaxed), blocks),
                },
            })
        }

        /// The per-axis distribution and slowest-pair list, as pretty JSON.
        ///
        /// Deliberately a separate artifact rather than a metadata field: at
        /// production width this is thousands of entries, which does not belong
        /// in a run-metadata envelope that other tooling parses.
        pub(crate) fn distribution_json(&self) -> Option<String> {
            let responses = self.response_cases.lock().ok()?;
            let per_response = self.per_response.lock().ok()?;
            let per_predictor = self.per_predictor.lock().ok()?;
            let mut slow = self.slow_pairs.lock().ok()?.clone();
            trim_slow_pairs(&mut slow);

            let response_rows: Vec<PhenoAssocAxisCost> = per_response
                .iter()
                .map(|(id, cost)| {
                    let (cases, controls) = responses.get(id).copied().unwrap_or((0, 0));
                    axis_row(id, cost, Some(cases), Some(controls))
                })
                .collect();
            let predictor_rows: Vec<PhenoAssocAxisCost> = per_predictor
                .iter()
                .map(|(id, cost)| axis_row(id, cost, None, None))
                .collect();

            let doc = serde_json::json!({
                "note": "Temporary pheno-assoc cost distribution. total_seconds is \
                         aggregate CPU summed across rayon workers, not wall clock. A column \
                         appears in many pairs (the streaming loop re-reads the inner axis \
                         once per outer block), so per-fit cost is total_seconds / pairs, \
                         reported as mean_pair_seconds.",
                "per_response": sorted_desc(response_rows),
                "per_predictor": sorted_desc(predictor_rows),
                "slowest_pairs": slow
                    .iter()
                    .map(|p| PhenoAssocSlowPair {
                        predictor_id: p.predictor_id.clone(),
                        response_id: p.response_id.clone(),
                        total_seconds: ns_to_secs(p.phases.total_ns()),
                        cohort_seconds: ns_to_secs(p.phases.cohort_ns),
                        fill_seconds: ns_to_secs(p.phases.fill_ns),
                        residualize_seconds: ns_to_secs(p.phases.residualize_ns),
                        correlation_seconds: ns_to_secs(p.phases.correlation_ns),
                        regression_seconds: ns_to_secs(p.phases.regression_ns),
                        is_logistic: p.phases.is_logistic,
                        irls_iterations: u64::from(p.phases.irls_iterations),
                        irls_step_halvings: u64::from(p.phases.irls_step_halvings),
                    })
                    .collect::<Vec<_>>(),
            });
            serde_json::to_string_pretty(&doc).ok()
        }
    }

    fn axis_row(
        id: &str,
        cost: &AxisCost,
        cases: Option<u64>,
        controls: Option<u64>,
    ) -> PhenoAssocAxisCost {
        PhenoAssocAxisCost {
            id: id.to_string(),
            pairs: cost.pairs,
            total_seconds: ns_to_secs(cost.total_ns),
            max_pair_seconds: ns_to_secs(cost.max_ns),
            mean_pair_seconds: if cost.pairs > 0 {
                ns_to_secs(cost.total_ns) / cost.pairs as f64
            } else {
                0.0
            },
            irls_iterations: cost.irls_iterations,
            logistic_pairs: cost.logistic_pairs,
            n_cases: cases,
            n_controls: controls,
        }
    }

    fn sorted_desc(mut rows: Vec<PhenoAssocAxisCost>) -> Vec<PhenoAssocAxisCost> {
        rows.sort_by(|a, b| {
            b.total_seconds
                .partial_cmp(&a.total_seconds)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        rows
    }

    fn merge_axis(target: &Mutex<HashMap<String, AxisCost>>, source: HashMap<String, AxisCost>) {
        let mut guard = target.lock().expect("pheno-assoc profiler poisoned");
        for (id, cost) in source {
            guard.entry(id).or_default().merge(&cost);
        }
    }

    #[inline]
    fn ns_to_secs(ns: u64) -> f64 {
        ns as f64 / 1e9
    }

    #[inline]
    fn secs(counter: &AtomicU64) -> f64 {
        ns_to_secs(counter.load(Ordering::Relaxed))
    }

    #[inline]
    fn mean(total: u64, n: u64) -> f64 {
        if n == 0 {
            0.0
        } else {
            total as f64 / n as f64
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Build a pair with known phase values, bypassing the clock so the
        /// arithmetic is asserted exactly rather than against real timings.
        fn pair(total_each: u64, logistic: bool, iters: u32) -> PairPhaseNanos {
            PairPhaseNanos {
                cohort_ns: total_each,
                fill_ns: total_each,
                residualize_ns: total_each,
                correlation_ns: total_each,
                regression_ns: total_each,
                // The screen is off in this fixture, which is the default path.
                // Tests that care about Fisher cost set these explicitly.
                fisher_ns: 0,
                fisher_support: 0,
                gate_declined: false,
                gate_declined_logistic: false,
                is_logistic: logistic,
                irls_iterations: iters,
                irls_step_halvings: 1,
                separation: if logistic {
                    PairSeparation::Ordinary
                } else {
                    PairSeparation::Unmeasured
                },
            }
        }

        #[test]
        fn pair_total_sums_the_five_phases() {
            assert_eq!(pair(10, false, 0).total_ns(), 50);
        }

        #[test]
        fn fold_accumulates_phases_and_counts_across_chunks() {
            let profiler = PhenoAssocProfiler::new();
            for _ in 0..3 {
                let mut chunk = ChunkProfile::new();
                chunk.add_pair("p1", "r1", pair(100, true, 7));
                profiler.fold_chunk(chunk);
            }
            let snap = profiler
                .snapshot(&StagingFinalizeProfile::default())
                .expect("enabled profiler snapshots");
            assert_eq!(snap.pairs_measured, 3);
            // 3 pairs x 100 ns in each of five phases.
            assert!((snap.pair_phases.cohort_seconds - 300e-9).abs() < 1e-15);
            assert!((snap.pair_phases.regression_seconds - 300e-9).abs() < 1e-15);
            assert_eq!(snap.pair_phases.irls_iterations, 21);
            assert_eq!(snap.pair_phases.irls_step_halvings, 3);
        }

        #[test]
        fn repeated_fits_of_one_column_accumulate_across_folds() {
            // The inner axis is re-read once per outer block, so the same column is
            // fit repeatedly and across several folds. Each fit must add to the
            // column's total rather than replace it, and the reported per-fit cost
            // must be the mean over `pairs` -- conflating the sum with the per-fit
            // cost is the misreading this pins.
            let profiler = PhenoAssocProfiler::new();
            for _ in 0..4 {
                let mut chunk = ChunkProfile::new();
                chunk.add_pair("pred_a", "resp_a", pair(50, false, 0));
                profiler.fold_chunk(chunk);
            }
            let json = profiler
                .distribution_json()
                .expect("enabled profiler emits a distribution");
            let doc: serde_json::Value = serde_json::from_str(&json).unwrap();
            let row = &doc["per_predictor"][0];
            assert_eq!(row["pairs"], 4, "every fold's fit must be counted");
            // 4 pairs x (5 phases x 50 ns) = 1000 ns.
            let total: f64 = row["total_seconds"].as_f64().unwrap();
            assert!((total - 1000e-9).abs() < 1e-15, "total was {total}");
            let mean: f64 = row["mean_pair_seconds"].as_f64().unwrap();
            assert!((mean - 250e-9).abs() < 1e-15, "mean was {mean}");
            // max is per-pair, so it must stay at one pair's cost, not the sum.
            let max: f64 = row["max_pair_seconds"].as_f64().unwrap();
            assert!((max - 250e-9).abs() < 1e-15, "max was {max}");
        }

        #[test]
        fn slow_pair_list_is_bounded_and_keeps_the_slowest() {
            let profiler = PhenoAssocProfiler::new();
            let mut chunk = ChunkProfile::new();
            // Ascending cost, far more than the retention cap.
            for i in 1..=(SLOW_PAIR_CAPACITY * 5) {
                chunk.add_pair(&format!("p{i}"), "r", pair(i as u64, false, 0));
            }
            profiler.fold_chunk(chunk);
            let json = profiler.distribution_json().unwrap();
            let doc: serde_json::Value = serde_json::from_str(&json).unwrap();
            let slow = doc["slowest_pairs"].as_array().unwrap();
            assert_eq!(slow.len(), SLOW_PAIR_CAPACITY, "retention must be bounded");
            // The most expensive pair must survive the trimming.
            let worst = (SLOW_PAIR_CAPACITY * 5) as u64 * 5;
            let top: f64 = slow[0]["total_seconds"].as_f64().unwrap();
            assert!((top - ns_to_secs(worst)).abs() < 1e-15);
            // And the list must be ordered slowest-first.
            let second: f64 = slow[1]["total_seconds"].as_f64().unwrap();
            assert!(top >= second);
        }

        #[test]
        fn response_case_counts_join_onto_the_distribution() {
            let profiler = PhenoAssocProfiler::new();
            profiler.record_response_split("resp_a", || (1234, 5678));
            let mut chunk = ChunkProfile::new();
            chunk.add_pair("pred_a", "resp_a", pair(10, true, 3));
            profiler.fold_chunk(chunk);
            let json = profiler.distribution_json().unwrap();
            let doc: serde_json::Value = serde_json::from_str(&json).unwrap();
            let row = &doc["per_response"][0];
            assert_eq!(row["id"], "resp_a");
            assert_eq!(row["n_cases"], 1234);
            assert_eq!(row["n_controls"], 5678);
            assert_eq!(row["irls_iterations"], 3);
            assert_eq!(row["logistic_pairs"], 1);
        }

        /// The inner streamed axis is re-read once per outer block, so this is
        /// called repeatedly for the same response. The split is a property of
        /// the column, so every visit after the first must be a lookup: without
        /// the memo the `O(n_master)` walk runs `ceil(n_outer / block_size)`
        /// times per response for a number that cannot have changed.
        #[test]
        fn a_revisited_response_does_not_recompute_its_split() {
            let profiler = PhenoAssocProfiler::new();
            let mut walks = 0u32;
            for _ in 0..5 {
                profiler.record_response_split("resp_a", || {
                    walks += 1;
                    (7, 11)
                });
            }
            assert_eq!(walks, 1, "only the first sighting may walk the column");

            // And the memoised value is the one that reaches the artifact.
            let mut chunk = ChunkProfile::new();
            chunk.add_pair("pred_a", "resp_a", pair(10, true, 3));
            profiler.fold_chunk(chunk);
            let json = profiler.distribution_json().unwrap();
            let doc: serde_json::Value = serde_json::from_str(&json).unwrap();
            assert_eq!(doc["per_response"][0]["n_cases"], 7);
            assert_eq!(doc["per_response"][0]["n_controls"], 11);
        }

        /// Two different responses must each get their own split: a memo keyed
        /// too coarsely (or an early return that skips the insert) would report
        /// the first response's counts for every column on the axis.
        #[test]
        fn distinct_responses_keep_distinct_splits() {
            let profiler = PhenoAssocProfiler::new();
            profiler.record_response_split("resp_a", || (1, 2));
            profiler.record_response_split("resp_b", || (30, 40));
            let mut chunk = ChunkProfile::new();
            chunk.add_pair("pred_a", "resp_a", pair(10, true, 1));
            chunk.add_pair("pred_a", "resp_b", pair(10, true, 1));
            profiler.fold_chunk(chunk);

            let json = profiler.distribution_json().unwrap();
            let doc: serde_json::Value = serde_json::from_str(&json).unwrap();
            let rows = doc["per_response"].as_array().unwrap();
            let split_for = |id: &str| -> (u64, u64) {
                let row = rows
                    .iter()
                    .find(|r| r["id"] == id)
                    .unwrap_or_else(|| panic!("{id} missing from the distribution"));
                (
                    row["n_cases"].as_u64().unwrap(),
                    row["n_controls"].as_u64().unwrap(),
                )
            };
            assert_eq!(split_for("resp_a"), (1, 2));
            assert_eq!(split_for("resp_b"), (30, 40));
        }

        #[test]
        fn block_io_separates_load_from_stall_and_axes() {
            let profiler = PhenoAssocProfiler::new();
            profiler.record_block_load(ProfileAxis::Predictor, PhenoAssocProfiler::start(), 512);
            profiler.record_block_stall(ProfileAxis::Response, PhenoAssocProfiler::start());
            let snap = profiler
                .snapshot(&StagingFinalizeProfile::default())
                .unwrap();
            assert_eq!(snap.block_io.predictor_loads, 1);
            assert_eq!(snap.block_io.predictor_columns_loaded, 512);
            assert_eq!(
                snap.block_io.response_loads, 0,
                "a predictor load must not be credited to the response axis"
            );
            assert!(snap.block_io.response_stall_seconds >= 0.0);
        }

        #[test]
        fn saturation_min_block_width_is_a_real_minimum() {
            let profiler = PhenoAssocProfiler::new();
            profiler.record_block_shape(512, 10, 16);
            profiler.record_block_shape(64, 10, 2);
            let snap = profiler
                .snapshot(&StagingFinalizeProfile::default())
                .unwrap();
            assert_eq!(snap.saturation.blocks_fit, 2);
            assert_eq!(
                snap.saturation.min_predictor_block_columns, 64,
                "the sentinel start value must not leak into the reported minimum"
            );
            assert!((snap.saturation.mean_predictor_block_columns - 288.0).abs() < 1e-9);
        }

        #[test]
        fn screening_cache_hits_are_counted_separately() {
            let profiler = PhenoAssocProfiler::new();
            profiler.record_screen(PhenoAssocProfiler::start(), false);
            profiler.record_screen(PhenoAssocProfiler::start(), true);
            profiler.record_screen(PhenoAssocProfiler::start(), true);
            let snap = profiler
                .snapshot(&StagingFinalizeProfile::default())
                .unwrap();
            assert_eq!(snap.screening.screen_calls, 3);
            assert_eq!(snap.screening.screen_cache_hits, 2);
        }

        /// A linear decline must reach the gate profile, because the iteration
        /// histogram cannot hold it: that histogram is bucketed by IRLS iteration
        /// count, so an OLS pair has no bucket at all.
        ///
        /// This is the counter the swap made necessary. The 2x2 screen could never
        /// decline a quantitative pair, so a logistic-only count was complete; the
        /// correlation gate reaches the OLS path, and without this its entire reach
        /// on a quantitative run would be invisible except as wall clock.
        #[test]
        fn a_linear_decline_is_counted_where_the_iteration_histogram_cannot_hold_it() {
            let profiler = PhenoAssocProfiler::new();
            let mut chunk = ChunkProfile::new();
            let mut linear: PairPhaseNanos = Default::default();
            linear.record_gate_decline(false);
            chunk.add_pair("p", "r", linear);
            profiler.fold_chunk(chunk);

            let snap = profiler
                .snapshot(&StagingFinalizeProfile::default())
                .unwrap();
            let gate = snap
                .correlation_gate
                .expect("a decline must be reported somewhere");
            assert_eq!(gate.declined_linear, 1);
            assert_eq!(gate.declined_logistic, 0);
            assert!(
                snap.pair_phases.iteration_histogram.is_none(),
                "and the histogram stays empty, since a linear pair has no \
                 separation class to bucket -- which is exactly why this counter \
                 exists"
            );
        }

        /// The two paths are counted apart. A logistic decline avoids up to
        /// `MAX_ITER` passes over the cohort; a linear one avoids a single direct
        /// solve. A combined total would mis-size the gate on any mixed run, which
        /// is what a phenotype-vs-phenotype grid with both column types is.
        #[test]
        fn logistic_and_linear_declines_are_counted_separately() {
            let profiler = PhenoAssocProfiler::new();
            let mut chunk = ChunkProfile::new();
            for _ in 0..3 {
                let mut logistic = classified(0, PairSeparation::Ordinary);
                logistic.record_gate_decline(true);
                chunk.add_pair("p", "r", logistic);
            }
            let mut linear: PairPhaseNanos = Default::default();
            linear.record_gate_decline(false);
            chunk.add_pair("p", "r2", linear);
            profiler.fold_chunk(chunk);

            let snap = profiler
                .snapshot(&StagingFinalizeProfile::default())
                .unwrap();
            let gate = snap.correlation_gate.expect("declines were recorded");
            assert_eq!(gate.declined_logistic, 3);
            assert_eq!(gate.declined_linear, 1);
            // The logistic ones also reach the histogram, cross-tabulated against
            // separation class, which is where "did the gate fire on pairs IRLS
            // would have bailed out of cheaply anyway" gets answered.
            let hist = snap
                .pair_phases
                .iteration_histogram
                .expect("logistic pairs were recorded");
            assert_eq!(hist.ordinary.screened, 3);
            assert_eq!(hist.ordinary.pairs, 3);
        }

        /// A run whose gate declined nothing must omit the field rather than emit
        /// zeros. Zeros would read as a measured "the gate found nothing to
        /// decline", which is a different claim from "no gate ran" -- and the
        /// parameters block, not this one, is where that distinction lives.
        #[test]
        fn a_run_with_no_declines_omits_the_gate_profile() {
            let profiler = PhenoAssocProfiler::new();
            let mut chunk = ChunkProfile::new();
            chunk.add_pair("p", "r", classified(7, PairSeparation::Ordinary));
            profiler.fold_chunk(chunk);
            assert!(
                profiler
                    .snapshot(&StagingFinalizeProfile::default())
                    .unwrap()
                    .correlation_gate
                    .is_none(),
                "an ungated run must not report a measured zero"
            );
        }

        #[test]
        fn store_batch_rows_reveal_write_amplification() {
            // The staging repo splits a batch by response_id, so rows-per-call is
            // the number this instrument exists to expose: it should track
            // `staged_files_written`, and a divergence means a batch spanned more
            // than one response partition.
            let profiler = PhenoAssocProfiler::new();
            let mut chunk = ChunkProfile::new();
            chunk.record_store_batch(PhenoAssocProfiler::start(), 10);
            chunk.record_store_batch(PhenoAssocProfiler::start(), 10);
            profiler.fold_chunk(chunk);
            let snap = profiler
                .snapshot(&StagingFinalizeProfile::default())
                .unwrap();
            assert_eq!(snap.staging.store_batch_calls, 2);
            assert_eq!(snap.staging.store_batch_rows, 20);
        }

        /// A pair with a known separation class and iteration count, for the
        /// histogram tests below.
        fn classified(iters: u32, separation: PairSeparation) -> PairPhaseNanos {
            PairPhaseNanos {
                irls_iterations: iters,
                is_logistic: true,
                separation,
                ..Default::default()
            }
        }

        /// The cross-tab is the whole point of the histogram: iterations spent on a
        /// separated pair are waste (no estimate exists), while iterations on an
        /// ordinary pair are the solver working. A histogram that pooled them would
        /// size neither fix.
        #[test]
        fn iterations_are_bucketed_separately_per_separation_class() {
            let profiler = PhenoAssocProfiler::new();
            let mut chunk = ChunkProfile::new();
            chunk.add_pair("p", "r1", classified(4, PairSeparation::Ordinary));
            chunk.add_pair("p", "r2", classified(8, PairSeparation::Ordinary));
            chunk.add_pair("p", "r3", classified(15, PairSeparation::Quasi));
            chunk.add_pair("p", "r4", classified(50, PairSeparation::Complete));
            chunk.add_pair("p", "r5", classified(7, PairSeparation::Unclassified));
            profiler.fold_chunk(chunk);

            let snap = profiler
                .snapshot(&StagingFinalizeProfile::default())
                .expect("enabled profiler snapshots");
            let hist = snap
                .pair_phases
                .iteration_histogram
                .expect("logistic pairs were recorded");

            assert_eq!(hist.ordinary.pairs, 2);
            assert_eq!(hist.ordinary.iters_1_5, 1);
            assert_eq!(hist.ordinary.iters_6_10, 1);
            assert_eq!(hist.ordinary.iterations, 12);
            assert_eq!(hist.quasi_separated.iters_11_20, 1);
            assert_eq!(hist.separated.iters_at_cap, 1);
            assert_eq!(
                hist.separated.iterations, 50,
                "the at-cap pair's cost must be attributable to the separated class"
            );
            assert_eq!(
                hist.unclassified.pairs, 1,
                "a logistic pair with a quantitative axis has no 2x2 table and must \
                 not be silently counted as ordinary"
            );
        }

        /// A linear pair has no iteration to attribute, so it must contribute to no
        /// bucket at all — otherwise the histogram's `pairs` totals stop
        /// reconciling with the run's logistic pair count.
        #[test]
        fn linear_pairs_contribute_to_no_histogram_bucket() {
            let profiler = PhenoAssocProfiler::new();
            let mut chunk = ChunkProfile::new();
            chunk.add_pair("p", "r", classified(0, PairSeparation::Unmeasured));
            profiler.fold_chunk(chunk);

            let snap = profiler
                .snapshot(&StagingFinalizeProfile::default())
                .unwrap();
            assert!(
                snap.pair_phases.iteration_histogram.is_none(),
                "a run with no logistic pair must omit the histogram rather than \
                 emit four zero blocks that read as a measured result"
            );
        }

        /// The buckets must fold across chunks, since each worker accumulates its
        /// own and folds once per predictor.
        #[test]
        fn histogram_buckets_accumulate_across_folds() {
            let profiler = PhenoAssocProfiler::new();
            for _ in 0..3 {
                let mut chunk = ChunkProfile::new();
                chunk.add_pair("p", "r", classified(50, PairSeparation::Complete));
                profiler.fold_chunk(chunk);
            }
            let hist = profiler
                .snapshot(&StagingFinalizeProfile::default())
                .unwrap()
                .pair_phases
                .iteration_histogram
                .unwrap();
            assert_eq!(hist.separated.pairs, 3);
            assert_eq!(hist.separated.iters_at_cap, 3);
            assert_eq!(hist.separated.iterations, 150);
        }

        /// Bucket edges are load-bearing for cross-run comparison, so pin every
        /// boundary rather than a sample from the middle of each range.
        #[test]
        fn bucket_boundaries_are_pinned() {
            let profiler = PhenoAssocProfiler::new();
            let mut chunk = ChunkProfile::new();
            // One pair at each edge of each bucket.
            for iters in [0u32, 5, 6, 10, 11, 20, 21, 49, 50] {
                chunk.add_pair("p", "r", classified(iters, PairSeparation::Ordinary));
            }
            profiler.fold_chunk(chunk);
            let b = profiler
                .snapshot(&StagingFinalizeProfile::default())
                .unwrap()
                .pair_phases
                .iteration_histogram
                .unwrap()
                .ordinary;
            assert_eq!(b.iters_1_5, 2, "0 and 5");
            assert_eq!(b.iters_6_10, 2, "6 and 10");
            assert_eq!(b.iters_11_20, 2, "11 and 20");
            assert_eq!(b.iters_21_49, 2, "21 and 49");
            assert_eq!(b.iters_at_cap, 1, "50");
            assert_eq!(b.pairs, 9);
        }

        /// After Phase 1 a separated pair is rejected before IRLS, so its class
        /// stays `separated` while its iteration count collapses to zero. That
        /// signature — `pairs` unchanged, `iterations` ~0, `iters_at_cap` 0 — is how
        /// the fix is verified from a profiled run, so it is pinned here.
        #[test]
        fn a_precheck_rejected_pair_is_counted_as_separated_at_zero_iterations() {
            let profiler = PhenoAssocProfiler::new();
            let mut chunk = ChunkProfile::new();
            chunk.add_pair("p", "r", classified(0, PairSeparation::Complete));
            profiler.fold_chunk(chunk);
            let hist = profiler
                .snapshot(&StagingFinalizeProfile::default())
                .unwrap()
                .pair_phases
                .iteration_histogram
                .unwrap();
            assert_eq!(hist.separated.pairs, 1, "the pair is still counted");
            assert_eq!(hist.separated.iterations, 0, "but cost nothing");
            assert_eq!(hist.separated.iters_at_cap, 0);
            assert_eq!(hist.separated.iters_1_5, 1);
        }

        #[test]
        fn empty_profiler_snapshots_zeros_without_dividing_by_zero() {
            let snap = PhenoAssocProfiler::new()
                .snapshot(&StagingFinalizeProfile::default())
                .unwrap();
            assert_eq!(snap.pairs_measured, 0);
            assert_eq!(snap.saturation.blocks_fit, 0);
            assert_eq!(snap.saturation.mean_predictor_block_columns, 0.0);
            assert_eq!(snap.saturation.min_predictor_block_columns, 0);
            assert_eq!(snap.saturation.mean_min_chunk, 0.0);
        }
    }
}
