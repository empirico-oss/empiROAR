//! The per-pair fit unit (Tell-Don't-Ask).
//!
//! A `PairFitter` borrows the shared (possibly normalized) covariate design,
//! the precomputed covariate-valid mask, and views of one predictor and one
//! response column. It is told `fit()` and returns a fully-composed
//! `PhenoAssocResult` combining regression and correlation. It performs no
//! I/O, so it is unit-testable with in-memory arrays.

use empiroar_regression::{covariate_residualize, CovariateResidualization, PValueFloor};
use empiroar_runtime::run_errors::ErrorKind;
use ndarray::{Array1, Array2};

use crate::correlation::{correlation_bundle, CorrelationBundle};
use crate::pheno_assoc::cohort::CompleteCaseCohort;
use crate::pheno_assoc::contingency::ContingencyTable;
use crate::pheno_assoc::correlation_gate::{
    CorrelationGate, CorrelationGateVerdict, GateStatistics,
};
use crate::pheno_assoc::model::{
    AssocModel, FitException, LinearModel, LogisticModel, ModelKind, ModelOutcome,
};
use crate::pheno_assoc::profiling::PairPhaseNanos;
use crate::pheno_assoc::results::PhenoAssocResult;
use crate::pheno_assoc::self_covariate::PairSelfExclusion;
use crate::pheno_common::{ColumnKind, PhenoErrorKind};

/// Everything a single (predictor, response) fit needs. Borrows so the caller
/// (the streaming engine) owns the loaded columns and covariate matrix.
pub struct PairFitter<'a> {
    pub predictor_id: &'a str,
    pub response_id: &'a str,
    pub sample_set_id: &'a str,
    /// Detected response type. Reported on the row and the *source* of the model
    /// choice: [`Self::model_kind`] projects it through
    /// [`ModelKind::for_response`] rather than being stored beside it, so the
    /// column and the regression cannot disagree about whether the response is
    /// binary. (The same move `estimator` / `odds_ratio` already made.)
    pub response_kind: ColumnKind,

    /// Predictor values in master sample order (normalized if QT + configured;
    /// a binary predictor is a raw 0/1 column and never normalized).
    pub predictor: &'a Array1<f64>,
    /// Predictor missing mask in master order.
    pub predictor_missing: &'a [bool],
    /// Detected predictor type. Reported on the row and used to decide whether
    /// predictor case/control counts are meaningful; it does not change the
    /// regression, since a 0/1 predictor already enters the design as a numeric
    /// column.
    pub predictor_kind: ColumnKind,
    /// Predictor provenance (pre-normalization), reported so a z-scored `beta`
    /// can be returned to raw predictor units.
    pub predictor_mean: Option<f64>,
    pub predictor_sd: Option<f64>,

    /// Response values in master sample order (normalized if QT + configured).
    pub response: &'a Array1<f64>,
    /// Response missing mask in master order.
    pub response_missing: &'a [bool],
    /// Response provenance (pre-normalization), reported so a z-scored `beta` can
    /// be returned to raw response units. Master-scoped for the same reason the
    /// predictor pair is; see [`PhenoAssocResult::response_mean`].
    pub response_mean: Option<f64>,
    pub response_sd: Option<f64>,

    /// Covariate matrix in master order: rows = master samples, columns =
    /// covariates (WITHOUT intercept). Empty (0 columns) for intercept-only.
    pub covariates: &'a Array2<f64>,
    /// Per-master-sample covariate-valid mask (precomputed once per sample-set).
    pub covariate_valid: &'a [bool],
    /// Which `covariates` columns to fit, ascending, when screening dropped
    /// some. `None` fits every column and is the only value the flag-off path
    /// ever passes, so that path assembles the design exactly as before.
    pub kept_covariate_indices: Option<&'a [usize]>,
    /// Covariate columns this pair must drop because they *are* the pair's own
    /// predictor/response (always on, no flag). Composed on top of
    /// `kept_covariate_indices` rather than replacing it; see
    /// [`CovariateSelection`] for the index-space and ordering reasoning.
    pub(crate) self_excluded_covariates: PairSelfExclusion,

    /// Minimum complete-case cohort size below which the pair is skipped.
    pub min_samples: usize,
    /// Whether logistic falls back to OLS on IRLS failure.
    pub logistic_ols_fallback: bool,
    /// The preflight gate: per-statistic thresholds above which the pair's
    /// regression is skipped and a `preflight_screened` row emitted. Every term
    /// disabled ([`CorrelationGate::disabled`], the default) declines nothing.
    ///
    /// Applies on both model paths, unlike the 2x2 screen it replaced: the
    /// statistics it reads exist for a quantitative response too.
    pub correlation_gate: CorrelationGate,
    /// Reporting floor for every p-value column on the row. Estimates and test
    /// statistics are never floored, so the unfloored p stays recoverable.
    pub p_value_floor: PValueFloor,
}

/// Case/control counts for the binary columns of a pair, over the pair's
/// complete-case cohort. Each side is `None` when that axis is quantitative.
///
/// Grouped into one value object so the counts travel together instead of as
/// four positional `Option<u32>` arguments that are trivial to transpose.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct CaseControlCounts {
    response_cases: Option<u32>,
    response_controls: Option<u32>,
    predictor_cases: Option<u32>,
    predictor_controls: Option<u32>,
    /// The joint 2x2 cross-tab, present only when **both** axes are binary. The
    /// marginals above are recoverable from it, but it is not recoverable from
    /// them -- the joint distribution is what carries the separation verdict.
    ///
    /// `None` when either axis is quantitative, which is what makes the
    /// separation pre-check no-op on that path rather than guess.
    contingency: Option<ContingencyTable>,
}

/// Everything decidable about a pair before any model is fitted.
///
/// Grouped into one value object so the verdicts travel together: their
/// *ordering* is load-bearing (separation outranks the gate, and is evaluated
/// first because a separated pair has no finite estimate to be worth deciding
/// about), and loose `Option`s would let a caller reconstruct them in the wrong
/// order.
///
/// # Only the reported Fisher p leaves this struct
///
/// The gate reads a *narrower* Fisher term than the row reports (see
/// [`gate_may_read_fisher_p`]), and that narrower value is deliberately **not** a
/// field: it is consumed by the gate inside [`PairFitter::prefit_verdicts`] and
/// has no other legitimate reader. Carrying both would present a caller with two
/// interchangeable-looking `Option<f64>`s and invite reporting the gated one, or
/// gating on the reported one — the latter being the regression that would
/// relabel every constant-axis pair `preflight_screened`.
///
/// [`Default`] is the no-verdict case: the pair is fitted, and no statistic was
/// read from a cross-tab it does not have.
#[derive(Debug, Clone, Default)]
struct PrefitVerdicts {
    /// Complete separation read off the cross-tab, as the `RegressionError` the
    /// existing fallback policy already classifies. `None` for every pair that is
    /// not binary-on-binary.
    presumed_separation: Option<empiroar_regression::RegressionError>,
    /// The **reported** `fisher_p` column: two-sided Fisher's exact p for every
    /// binary-on-binary pair, independent of the gate's configuration and of the
    /// table's shape. `None` only when there is no table (see
    /// [`fisher_exact_p`]).
    fisher_p: Option<f64>,
    /// The gate's decision, when the gate ran and **declined**. `None` both when
    /// the gate is off and when it passed the pair.
    ///
    /// Only the decline is carried because a passing verdict has nothing left to
    /// say: every statistic the gate reads is already an unconditional column on
    /// the row, so a fitted pair reports the numbers that cleared it either way.
    /// The screen this replaced had to carry its passing verdict, because
    /// `fisher_p` existed *only* as the screen's byproduct.
    gate_decline: Option<CorrelationGateVerdict>,
}

/// The six correlation columns of a result row, already projected out of a
/// [`CorrelationBundle`] into the row's `Option` fields.
///
/// Projecting once here lets the unadjusted correlation ride onto *both* a
/// success row and a failure row through the same code path: the unadjusted
/// Pearson result depends only on the raw cohort vectors, so a regression (or
/// covariate-residualization) failure must not discard it. The adjusted axis is
/// present only when a usable covariate residualization produced it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct CorrelationFields {
    r_unadjusted: Option<f64>,
    r2_unadjusted: Option<f64>,
    p_unadjusted: Option<f64>,
    r_adjusted: Option<f64>,
    r2_adjusted: Option<f64>,
    p_adjusted: Option<f64>,
}

impl CorrelationFields {
    /// No correlation at all (e.g. the cohort was too small to assemble the
    /// vectors). Every column is null.
    fn empty() -> Self {
        Self::default()
    }

    /// Project a computed bundle. A `Err` bundle (even the unadjusted Pearson
    /// could not be produced) yields all-null; otherwise the unadjusted columns
    /// are always populated and the adjusted columns follow the bundle's
    /// adjusted axis (present when applicable or successfully adjusted, null
    /// when unavailable).
    fn from_bundle(
        bundle: Result<CorrelationBundle, empiroar_regression::RegressionError>,
    ) -> Self {
        let Ok(bundle) = bundle else {
            return Self::empty();
        };
        let (r_adjusted, r2_adjusted, p_adjusted) = match bundle.adjusted.stat() {
            Some(adj) => (Some(adj.r), Some(adj.r2), Some(adj.p_value)),
            None => (None, None, None),
        };
        Self {
            r_unadjusted: Some(bundle.unadjusted.r),
            r2_unadjusted: Some(bundle.unadjusted.r2),
            p_unadjusted: Some(bundle.unadjusted.p_value),
            r_adjusted,
            r2_adjusted,
            p_adjusted,
        }
    }
}

#[path = "pair_fitter_buffers.rs"]
mod pair_fitter_buffers;
#[path = "pair_fitter_prefit.rs"]
mod pair_fitter_prefit;

pub(crate) use pair_fitter_buffers::PairFitBuffers;
use pair_fitter_buffers::{fill_logistic_design, CovariateSelection};
use pair_fitter_prefit::{gate_may_read_fisher_p, measured_fisher_p, separation_precheck};

impl PairFitter<'_> {
    /// The regression this pair runs, projected from the response's detected type.
    ///
    /// Derived rather than stored beside [`Self::response_kind`] so the reported
    /// `response_type` column and the model that ran cannot disagree — the same
    /// reason `odds_ratio` is derived from `estimator` rather than set alongside
    /// it. [`ModelKind::for_response`] stays the one-way projection its doc comment
    /// describes; nothing here gains an inverse.
    #[inline]
    fn model_kind(&self) -> ModelKind {
        ModelKind::for_response(self.response_kind)
    }

    /// Fit the pair and produce one result row (finite estimates or an
    /// error-stamped row). Never returns `Err`; failures become rows with
    /// `error_kind` set so absence-vs-failure stays explicit.
    ///
    /// Allocates fresh cohort buffers; prefer [`Self::fit_with_buffers`] on hot
    /// paths. Test-only: the production scheduler always supplies buffers.
    #[cfg(test)]
    pub fn fit(&self) -> PhenoAssocResult {
        let mut buffers = PairFitBuffers::new(self.covariates.nrows(), self.covariates.ncols());
        self.fit_with_buffers(&mut buffers)
    }

    /// Fit using caller-owned reusable buffers (no per-pair heap allocation on
    /// the linear path; logistic reuses the wide-design buffer).
    ///
    /// Discards the phase timings; see [`Self::fit_with_buffers_profiled`] when
    /// the caller wants them. Test-only: the production scheduler calls the
    /// profiled form directly so it can record the timings.
    #[cfg(test)]
    pub(crate) fn fit_with_buffers(&self, buffers: &mut PairFitBuffers) -> PhenoAssocResult {
        self.fit_with_buffers_profiled(buffers).0
    }

    /// Fit and return the per-phase timings alongside the row.
    ///
    /// The timings come back by value rather than being written into shared state
    /// because this runs on every rayon worker for every pair: [`PairPhaseNanos`]
    /// is a plain-`u64` `Copy` struct with no synchronization, and the caller
    /// folds it into shared counters once per rayon chunk. Under a default build
    /// the type is zero-sized and every `record_*` call compiles away.
    pub(crate) fn fit_with_buffers_profiled(
        &self,
        buffers: &mut PairFitBuffers,
    ) -> (PhenoAssocResult, PairPhaseNanos) {
        // `Default::default()` rather than `PairPhaseNanos::default()`: the type is
        // a ZST unit struct in a default build, where the latter trips
        // `clippy::default_constructed_unit_structs`, and a plain `PairPhaseNanos`
        // literal would not compile in the profiling build where it has fields.
        let mut phases: PairPhaseNanos = Default::default();

        let cohort_guard = PairPhaseNanos::start();
        buffers.rebuild_cohort(
            self.predictor_missing,
            self.response_missing,
            self.covariate_valid,
        );
        phases.record_cohort(cohort_guard);
        let n = buffers.complete_case.n();

        let counts = self.case_control_counts(&buffers.complete_case);

        if n < self.min_samples {
            // Below the minimum the cohort vectors are not even assembled, so
            // there is no correlation to carry — the row is a pure failure.
            // Cohort time is still credited: rebuilding it is what discovered the
            // cohort was too small, and it is real work.
            //
            // The cross-tab statistic is *not* withheld here. It is read straight
            // off the table tallied above rather than from `prefit_verdicts`, which
            // has not run at this point; the table is complete regardless of how
            // small the cohort is, and withholding it would make "the cohort is
            // below the minimum" indistinguishable from "this pair has no 2x2". A
            // reader who wants to discount it has `n_samples` and `error_kind` on
            // the same row.
            let fisher_p = measured_fisher_p(counts.contingency, &mut phases);
            return (
                self.failure_row(
                    n as u32,
                    counts,
                    CorrelationFields::empty(),
                    PhenoErrorKind::InsufficientSamples,
                    format!("complete-case n = {n} < min {}", self.min_samples),
                    fisher_p,
                ),
                phases,
            );
        }

        // Assemble the covariate-only design Z = [1, covariates...] and the
        // predictor/response vectors on the cohort rows, each as its own
        // contiguous buffer. Contiguity matters: every hot-path consumer
        // (`covariate_residualize`'s `Z'y` gemv and `sum x^2` scale, and
        // `pearson`) iterates the predictor, so keeping it a tight vector
        // rather than a strided column of a wide design is SIMD/cache friendly.
        // The wide design `[Z, predictor]` is materialized only for the
        // logistic (IRLS) path; the OLS/FWL path reads its slope straight from
        // the covariate residualization and never needs it.
        let (residualization, corr) = {
            let fill_guard = PairPhaseNanos::start();
            let (cov_design, predictor, y) = buffers.fill_cohort(
                self.predictor,
                self.response,
                self.covariates,
                CovariateSelection::new(self.kept_covariate_indices, self.self_excluded_covariates),
            );
            phases.record_fill(fill_guard);

            let residualize_guard = PairPhaseNanos::start();
            let residualization = covariate_residualize(cov_design, predictor, y);
            phases.record_residualize(residualize_guard);

            // `correlation_bundle` owns the adjusted-axis decision and reads the
            // covariate width from the residualization itself, so the covariate
            // count is not passed (and cannot diverge from what was factorized).
            let correlation_guard = PairPhaseNanos::start();
            let corr = correlation_bundle(
                predictor,
                y,
                residualization.as_ref().ok(),
                self.p_value_floor,
            );
            phases.record_correlation(correlation_guard);
            (residualization, corr)
        };

        // Pre-fit verdicts, resolved before the regression so the Fisher kernel's
        // cost is attributed to its own phase counter rather than absorbed into
        // `regression_ns` — which would make the one number that decides whether a
        // support cap is warranted unreadable.
        //
        // The gate reads the correlation bundle computed just above rather than
        // recomputing anything: its whole cost advantage is that every statistic it
        // consults has already been paid for by this point.
        let prefit = self.prefit_verdicts(counts.contingency, corr.as_ref(), &mut phases);
        // Held before `prefit` is consumed by the dispatch below, because this
        // column describes the pair's 2x2 rather than the fit's outcome: it rides
        // onto a fitted row, a declined row, and a failure row alike. The
        // *reported* value, which is populated for every table (see
        // `fisher_exact_p`) — not `prefit.gate_eligible_fisher_p`, which is
        // narrower on purpose.
        let fisher_p = prefit.fisher_p;

        let regression_guard = PairPhaseNanos::start();
        let regression = match &residualization {
            Ok(resid) => self.dispatch_regression(resid, prefit, buffers),
            Err(resid_err) => Err(resid_err.clone()),
        };
        phases.record_regression(
            regression_guard,
            matches!(self.model_kind(), ModelKind::Logistic),
        );
        if let Ok(ModelOutcome::Fitted(est)) = regression.as_ref() {
            phases.record_irls(est.irls_iterations, est.irls_step_halvings);
        }
        // A declined pair is credited as declined rather than as a 0-iteration
        // fit: both are cheap, but only one of them is a pair we chose not to
        // spend on, and the whole point of the counter is to size that choice.
        //
        // The model kind travels with it because a logistic decline avoids up to
        // `MAX_ITER` passes over the cohort while a linear one avoids a single
        // direct solve. Equal counts on the two axes are very unequal savings, so
        // a combined total would mis-size the gate on any mixed run.
        if matches!(regression.as_ref(), Ok(ModelOutcome::Screened(_))) {
            phases.record_gate_decline(matches!(self.model_kind(), ModelKind::Logistic));
        }
        // Separation status is recorded for every logistic pair, including the
        // ones the pre-check rejected (which is where the interesting count is:
        // those are the pairs that burn the iteration cap). Linear pairs
        // are excluded because they have no iteration count to attribute.
        if matches!(self.model_kind(), ModelKind::Logistic) {
            phases.record_separation(counts.contingency.map(ContingencyTable::separation_status));
        }

        // The correlation is independent of whether the regression converged:
        // the unadjusted Pearson result needs only the raw cohort vectors, so
        // it must survive onto a failure row rather than being dropped when the
        // regression (or covariate residualization) fails.
        let correlation = CorrelationFields::from_bundle(corr);

        let row = match regression {
            Ok(ModelOutcome::Screened(verdict)) => {
                self.screened_row(n as u32, counts, correlation, verdict, fisher_p)
            }
            Ok(ModelOutcome::Fitted(est)) => {
                // Read before `est.exception` is moved out below.
                let odds_ratio = est.odds_ratio();
                // Format an exception row's `error_details` identically to a
                // failure row (`"{prefix}: {detail}"`) so both carry the
                // underlying cause and downstream parsing is uniform.
                let (error_kind, error_details) = match self.row_exception(est.exception) {
                    Some(exc) => (
                        Some(exc.kind.serde_name().to_string()),
                        Some(format!("{}: {}", exc.kind.stable_prefix(), exc.detail)),
                    ),
                    None => (None, None),
                };
                // An exact OLS fallback — residual error indistinguishable from
                // roundoff, so the 0/1 response is a deterministic function of
                // the 0/1 predictor — has `se = 0` and a p-value at the
                // reporting floor. That is the strongest hit a consumer can
                // rank, for a fit with no finite MLE. Withhold every column a
                // rank, filter, or plot reads. Counts, `fisher_p`, and the
                // fallback label stay: they are the audit trail, and `fisher_p`
                // on an empty cell locates the empty cell. An empty cell whose
                // OLS residual is real (predictor = 1 only on controls) does
                // not set `numerically_exact`, so its finite slope is reported.
                //
                // Gated on the fallback label, not on exactness alone. A
                // quantitative exact fit is a real slope of a real linear
                // model and is reported. A quasi-separated fallback still has
                // residual error, so `numerically_exact` is false and its
                // finite probability-scale estimate is reported too.
                let withhold = est.numerically_exact
                    && error_kind.as_deref()
                        == Some(PhenoErrorKind::LogisticOlsFallback.serde_name());
                let report_estimate = !withhold;
                let report_correlation = if withhold {
                    CorrelationFields::empty()
                } else {
                    correlation
                };
                PhenoAssocResult {
                    response_id: self.response_id.to_string(),
                    predictor_id: self.predictor_id.to_string(),
                    sample_set_id: self.sample_set_id.to_string(),
                    p_value: report_estimate.then_some(est.stat.p_value),
                    beta: report_estimate.then_some(est.stat.beta),
                    standard_error: report_estimate.then_some(est.stat.se),
                    n_samples: n as u32,
                    n_response_cases: counts.response_cases,
                    n_response_controls: counts.response_controls,
                    test_type: self.model_kind().test_type(),
                    // Read off the estimate rather than re-derived from
                    // `model_kind` + `exception`: the model that ran is the only
                    // thing that knows which solver produced `beta`, and this is
                    // the one row shape where the two can legitimately disagree
                    // (a requested-logistic pair reporting a linear-probability
                    // coefficient).
                    estimator: report_estimate.then_some(est.estimator),
                    response_type: self.response_kind,
                    predictor_type: self.predictor_kind,
                    // Derived from the estimator, so the two columns cannot
                    // disagree about whether this coefficient is on the log-odds
                    // scale (see `RegressionEstimate::odds_ratio`).
                    odds_ratio: report_estimate.then_some(odds_ratio).flatten(),
                    test_statistic: report_estimate.then_some(est.stat.statistic),
                    // Populated for every binary-on-binary pair, so the marginal
                    // statistic always sits beside the adjusted estimate. Null only
                    // when there is no 2x2 at all, never because no screen ran and
                    // never because of the table's shape.
                    fisher_p,
                    n_predictor_cases: counts.predictor_cases,
                    n_predictor_controls: counts.predictor_controls,
                    r_unadjusted: report_correlation.r_unadjusted,
                    r2_unadjusted: report_correlation.r2_unadjusted,
                    p_unadjusted: report_correlation.p_unadjusted,
                    r_adjusted: report_correlation.r_adjusted,
                    r2_adjusted: report_correlation.r2_adjusted,
                    p_adjusted: report_correlation.p_adjusted,
                    response_mean: self.response_mean,
                    response_sd: self.response_sd,
                    predictor_mean: self.predictor_mean,
                    predictor_sd: self.predictor_sd,
                    error_kind,
                    error_details,
                }
            }
            Err(err) => {
                let kind = PhenoErrorKind::from_regression_failure(&err);
                // A failure row carries `fisher_p` whenever the pair had a 2x2: the
                // statistic describes the cross-tab, not the fit, so a pair that
                // failed for an unrelated reason (a singular covariate design, say)
                // has a perfectly good marginal table. It rides onto a *separated*
                // row too; the caveat that a bimodal p there locates the empty cell
                // rather than measuring an association is an interpretation rule
                // stated in the docs, applied via `error_kind` on the same row, and
                // not expressed by erasing the value.
                self.failure_row(
                    n as u32,
                    counts,
                    correlation,
                    kind,
                    err.to_string(),
                    fisher_p,
                )
            }
        };
        (row, phases)
    }

    /// Resolve the single `error_kind` slot for a successful fit.
    ///
    /// # Exception precedence
    ///
    /// A row carries exactly one `error_kind`, and `RegressionEstimate` has one
    /// `exception` slot, so `SelfCovariateExcluded` and `LogisticOlsFallback`
    /// can contend: a binary response that is also a covariate loses that
    /// covariate here, and its IRLS may then still fall back to OLS.
    ///
    /// **The fit-time exception wins; self-exclusion yields.** Rationale:
    ///
    /// - The two caveats are not equally actionable. `LogisticOlsFallback` says
    ///   *the reported estimate is not the model you asked for* — the number's
    ///   interpretation changed. `SelfCovariateExcluded` says the design was
    ///   narrowed by one column, and the resulting estimate is the *correct*
    ///   one for that pair; the wrong answer is the one we would have produced
    ///   by keeping the column. Losing the more severe caveat to the more
    ///   benign one would be a real triage regression, and it would silently
    ///   deflate `logistic_ols_fallback` counts that already have consumers.
    /// - Self-exclusion is not lost when it yields: it is deterministic from the
    ///   covariate list and the pair's ids, so it is fully recoverable from the
    ///   run metadata's `self_covariate_exclusions` map (plus its own ledger
    ///   entry) without depending on the row's single slot. A fit-time IRLS
    ///   failure is *not* recoverable from metadata — it depends on the pair's
    ///   cohort — so the row is its only channel.
    ///
    /// The ledger records both kinds regardless (see
    /// `scheduler::record_self_exclusion`), so `exceptions_per_kind` stays
    /// complete even though the row surfaces only the winner.
    fn row_exception(&self, fit_exception: Option<FitException>) -> Option<FitException> {
        if let Some(exc) = fit_exception {
            return Some(exc);
        }
        if self.self_excluded_covariates.is_empty() {
            return None;
        }
        Some(FitException {
            kind: PhenoErrorKind::SelfCovariateExcluded,
            detail: self.self_exclusion_detail(),
        })
    }

    /// Human-readable cause for a self-exclusion row: which axis collided.
    ///
    /// Both axes are named when both collide, so a triage reader can tell a
    /// predictor collision from a response collision (the response case is the
    /// one that would be a silent wrong answer).
    fn self_exclusion_detail(&self) -> String {
        let excluded = self.self_excluded_covariates;
        match (excluded.predictor_collides(), excluded.response_collides()) {
            (true, true) => format!(
                "predictor '{}' and response '{}' are both covariates",
                self.predictor_id, self.response_id
            ),
            (true, false) => format!("predictor '{}' is a covariate", self.predictor_id),
            (false, true) => format!("response '{}' is a covariate", self.response_id),
            // Unreachable: the caller checks `is_empty` first.
            (false, false) => String::new(),
        }
    }

    /// Resolve everything decidable about the pair before any fit: the separation
    /// verdict, the Fisher p, and the gate's decision.
    ///
    /// Separated from [`Self::dispatch_regression`] so the Fisher kernel's cost
    /// lands in its own phase counter: the kernel walks the hypergeometric
    /// support, so its cost scales with the margins rather than being a per-table
    /// constant, and folding it into `regression_ns` would hide the one measurement
    /// that decides whether a support cap is worth adding.
    ///
    /// # Precedence, enforced by construction rather than documented
    ///
    /// Separation is decided first; then the gate reads a Fisher term restricted to
    /// the tables it may act on ([`gate_may_read_fisher_p`]) alongside the
    /// correlation terms. So the gate cannot see a pair a stronger verdict has
    /// claimed, and no call site has to remember the ordering.
    ///
    /// Only **one** of the two conditions that outrank the gate is enforced by the
    /// ordering: complete separation short-circuits the gate directly. A constant
    /// axis does *not* — an empty margin is a marginal degeneracy rather than
    /// separation, so `separation_precheck` yields `None` and the gate is consulted.
    /// It is kept off such a pair solely by [`gate_may_read_fisher_p`] withholding
    /// the term, which is why that predicate is separate from the reported column
    /// rather than the same call.
    ///
    /// The reported `fisher_p` is computed unconditionally, including on a separated
    /// pair, and is the one place the two predicates deliberately disagree.
    ///
    /// # Why this does not short-circuit on the linear path
    ///
    /// The screen this replaced returned early for `ModelKind::Linear`, because it
    /// read a 2x2 cross-tab that only exists when both axes are binary. The
    /// correlation gate reads the correlation bundle, which is computed for every
    /// pair, so a quantitative response is gateable — with the `fisher_p` term
    /// simply absent from its verdict. Only the cross-tab work is still
    /// binary-only, and that falls out of `contingency` being `None`.
    fn prefit_verdicts(
        &self,
        contingency: Option<ContingencyTable>,
        corr: Result<&CorrelationBundle, &empiroar_regression::RegressionError>,
        phases: &mut PairPhaseNanos,
    ) -> PrefitVerdicts {
        let presumed_separation = separation_precheck(contingency);
        // Computed for every table, separated or not. The kernel walk on a
        // separated pair is the only work this change adds: measured at 13.7 ns per
        // support iteration, ~34 us at production margins against a 17.9-26.1 ms
        // per-pair budget (0.13%). A constant-axis table's support collapses to a
        // single point, so that case is free.
        let fisher_p = measured_fisher_p(contingency, phases);
        // A separated pair is never offered to the gate: it has no finite estimate,
        // so "was the fit worth running" is not the question to ask about it, and
        // reporting a decline would delete the separation from the row.
        let gate_eligible_fisher_p = if presumed_separation.is_some() {
            None
        } else {
            fisher_p.filter(|_| gate_may_read_fisher_p(contingency))
        };
        let gate_decline = if presumed_separation.is_some() {
            None
        } else {
            self.correlation_gate
                .verdict(&GateStatistics::from_bundle(corr, gate_eligible_fisher_p))
                .filter(CorrelationGateVerdict::declines)
        };
        PrefitVerdicts {
            presumed_separation,
            fisher_p,
            gate_decline,
        }
    }

    /// Dispatch the regression by model kind against concrete impls, avoiding a
    /// per-pair `Box<dyn AssocModel>` allocation in the hot loop.
    ///
    /// `prefit` carries the cross-tab verdicts (see [`Self::prefit_verdicts`]),
    /// supplied to the model as *inputs* rather than short-circuiting here:
    /// `LogisticModel` owns the disposition policy for a logistic pair (see its
    /// field docs), and deciding at this call site would put a second policy in
    /// play.
    fn dispatch_regression(
        &self,
        residualization: &CovariateResidualization,
        prefit: PrefitVerdicts,
        buffers: &mut PairFitBuffers,
    ) -> Result<ModelOutcome, empiroar_regression::RegressionError> {
        match self.model_kind() {
            ModelKind::Linear => LinearModel {
                gate_decline: prefit.gate_decline,
            }
            .fit(
                residualization,
                buffers.cohort.cov_view(),
                buffers.cohort.y_view(),
                0,
                self.p_value_floor,
            ),
            ModelKind::Logistic => {
                let cov = buffers.cohort.cov_view();
                let pred = buffers.cohort.predictor_view();
                let design = fill_logistic_design(&mut buffers.logistic_x, cov, pred);
                LogisticModel {
                    ols_fallback: self.logistic_ols_fallback,
                    presumed_separation: prefit.presumed_separation,
                    gate_decline: prefit.gate_decline,
                }
                .fit(
                    residualization,
                    design.x,
                    buffers.cohort.y_view(),
                    design.predictor_col,
                    self.p_value_floor,
                )
            }
        }
    }

    /// Case/control counts for whichever axes are binary, over the pair's
    /// complete-case cohort, plus the joint 2x2 cross-tab when both are.
    ///
    /// Counted on the cohort (not the full master order) so the split always
    /// reconciles with `n_samples` on the same row. A quantitative axis yields
    /// `None` rather than a meaningless threshold count.
    ///
    /// # Why the binary-binary case is one fused walk
    ///
    /// When both axes are binary this would otherwise make two independent passes over the
    /// cohort, one per axis. Tallying the cross-tab instead visits each sample
    /// once and reads both values, and the four marginals fall out of the four
    /// joint cells by addition -- so the pair's *joint* distribution is obtained
    /// for strictly **less** work than the two marginals cost. The
    /// separation pre-check this enables is therefore free at the counting level;
    /// what it saves (up to `MAX_ITER` IRLS passes over the same cohort) is orders
    /// of magnitude larger than what it costs.
    ///
    /// The single-binary-axis cases keep their one-axis walk: there is no joint
    /// table to build, and forcing one would mean thresholding a continuous
    /// column at 0.5, which is exactly the meaningless count the `None`s avoid.
    fn case_control_counts(&self, cohort: &CompleteCaseCohort) -> CaseControlCounts {
        // Both axes read their own detected type, symmetrically. Re-deriving the
        // response side as `model_kind == Logistic` would be an inverse of
        // `ModelKind::for_response` that only stays correct while there is exactly
        // one model per response type.
        let response_binary = self.response_kind == ColumnKind::Binary;
        let predictor_binary = self.predictor_kind == ColumnKind::Binary;

        if response_binary && predictor_binary {
            let mut table = ContingencyTable::default();
            for &idx in cohort.iter() {
                table.add(self.predictor[idx], self.response[idx]);
            }
            return CaseControlCounts {
                // Marginals by addition over the joint cells, so they cannot
                // disagree with the table they are derived from.
                response_cases: Some(table.control_case + table.case_case),
                response_controls: Some(table.control_control + table.case_control),
                predictor_cases: Some(table.case_control + table.case_case),
                predictor_controls: Some(table.control_control + table.control_case),
                contingency: Some(table),
            };
        }

        let (response_cases, response_controls) = if response_binary {
            let (cases, controls) = count_binary(self.response, cohort);
            (Some(cases), Some(controls))
        } else {
            (None, None)
        };

        let (predictor_cases, predictor_controls) = if predictor_binary {
            let (cases, controls) = count_binary(self.predictor, cohort);
            (Some(cases), Some(controls))
        } else {
            (None, None)
        };

        CaseControlCounts {
            response_cases,
            response_controls,
            predictor_cases,
            predictor_controls,
            contingency: None,
        }
    }

    /// The row for a pair the preflight gate declined.
    ///
    /// A sibling of [`Self::failure_row`] rather than a call into it, because the
    /// two differ in exactly the way that matters: this one **keeps the
    /// correlation columns**. A declined row is the most useful place for them to
    /// survive — the row's whole message is "we did not fit this; here is what we
    /// know cheaply", and those columns are *the evidence the decision was made
    /// on*. Dropping them would leave a row asserting a judgement with nothing to
    /// check it against.
    ///
    /// Every estimate column is null: no model ran. That is what makes this a
    /// `Diagnostic` rather than an `Exception` (see [`PhenoErrorKind::PreflightScreened`]).
    fn screened_row(
        &self,
        n_samples: u32,
        counts: CaseControlCounts,
        correlation: CorrelationFields,
        verdict: CorrelationGateVerdict,
        fisher_p: Option<f64>,
    ) -> PhenoAssocResult {
        // The verdict writes its own justification, naming each term it consulted
        // with the value and threshold — so the decision is checkable from the row
        // alone, without knowing how the run was configured, and a term whose
        // statistic was unavailable is not cited as a reason.
        self.failure_row(
            n_samples,
            counts,
            correlation,
            PhenoErrorKind::PreflightScreened,
            verdict.decline_detail(),
            fisher_p,
        )
    }

    /// A row with every estimate null and `error_kind` set.
    ///
    /// `fisher_p` is the pair's 2x2 Fisher p when it has a table at all (see
    /// [`fisher_exact_p`]). It is a parameter rather than a
    /// [`CaseControlCounts`] field because that struct is a pure counting value
    /// object and a p-value would muddy it.
    fn failure_row(
        &self,
        n_samples: u32,
        counts: CaseControlCounts,
        correlation: CorrelationFields,
        kind: PhenoErrorKind,
        details: String,
        fisher_p: Option<f64>,
    ) -> PhenoAssocResult {
        PhenoAssocResult {
            response_id: self.response_id.to_string(),
            predictor_id: self.predictor_id.to_string(),
            sample_set_id: self.sample_set_id.to_string(),
            p_value: None,
            beta: None,
            standard_error: None,
            n_samples,
            n_response_cases: counts.response_cases,
            n_response_controls: counts.response_controls,
            test_type: self.model_kind().test_type(),
            // No solver ran, so there is no estimator to name — and naming the
            // one that *would* have run would break the column's contract that
            // `logistic_irls` implies a populated `odds_ratio`. `test_type` still
            // records which model was asked for, which is where that belongs.
            estimator: None,
            response_type: self.response_kind,
            predictor_type: self.predictor_kind,
            odds_ratio: None,
            test_statistic: None,
            fisher_p,
            n_predictor_cases: counts.predictor_cases,
            n_predictor_controls: counts.predictor_controls,
            r_unadjusted: correlation.r_unadjusted,
            r2_unadjusted: correlation.r2_unadjusted,
            p_unadjusted: correlation.p_unadjusted,
            r_adjusted: correlation.r_adjusted,
            r2_adjusted: correlation.r2_adjusted,
            p_adjusted: correlation.p_adjusted,
            // Column-level moments, so they survive every no-fit route — including
            // the min-samples early return, where no cohort vector is ever
            // assembled and a cohort-scoped statistic would have to be null.
            response_mean: self.response_mean,
            response_sd: self.response_sd,
            predictor_mean: self.predictor_mean,
            predictor_sd: self.predictor_sd,
            error_kind: Some(kind.serde_name().to_string()),
            error_details: Some(format!("{}: {details}", kind.stable_prefix())),
        }
    }
}

/// Split a 0/1 column into `(cases, controls)` over the cohort rows.
///
/// Binary columns are never z-scored, so the raw 0/1 encoding survives to here
/// and the 0.5 midpoint is an exact separator.
fn count_binary(values: &Array1<f64>, cohort: &CompleteCaseCohort) -> (u32, u32) {
    let mut cases = 0u32;
    let mut controls = 0u32;
    for &idx in cohort.iter() {
        if values[idx] > 0.5 {
            cases += 1;
        } else {
            controls += 1;
        }
    }
    (cases, controls)
}

#[cfg(test)]
#[path = "pair_fitter_tests.rs"]
mod tests;
