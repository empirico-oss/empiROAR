//! Model dispatch for the regression portion of a pair fit.
//!
//! `ModelKind` is the type-safe enum projected to the `test_type` column;
//! `AssocModel` is the trait each model implements. The `Logistic` model runs
//! IRLS and, when enabled, falls back to OLS on the 0/1 response for the
//! *recoverable* IRLS failures only ([`fallback_is_eligible`]), stamping
//! `PhenoErrorKind::LogisticOlsFallback`. This is the single OCP extension
//! point for future models (e.g. Firth), which share that same eligibility
//! decision.

use empiroar_regression::{
    logistic_coefficient_inference, logistic_irls, CoefficientStat, CovariateResidualization,
    PValueFloor, RegressionError,
};
use ndarray::{ArrayView1, ArrayView2};

use crate::pheno_assoc::correlation_gate::CorrelationGateVerdict;
use crate::pheno_assoc::results::{Estimator, TestType};
use crate::pheno_common::{ColumnKind, PhenoErrorKind};

/// Which regression the engine runs for a given response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    /// Quantitative response: OLS.
    Linear,
    /// Binary response: logistic IRLS (with optional OLS fallback).
    Logistic,
}

impl ModelKind {
    /// The model dictated by a response column's detected type.
    ///
    /// Only the *response* type selects the model. A binary predictor is a 0/1
    /// numeric column in the design matrix and does not change the regression;
    /// this projection is deliberately one-way so that stays explicit.
    #[inline]
    pub const fn for_response(kind: ColumnKind) -> Self {
        match kind {
            ColumnKind::Binary => ModelKind::Logistic,
            ColumnKind::Quantitative => ModelKind::Linear,
        }
    }

    /// The `test_type` value reported for a row fit by this model. Reflects
    /// the requested model; an OLS fallback for a requested logistic is
    /// recorded via `error_kind`, not here.
    #[inline]
    pub const fn test_type(self) -> TestType {
        match self {
            ModelKind::Linear => TestType::Linear,
            ModelKind::Logistic => TestType::Logistic,
        }
    }
}

/// An exception recorded while still producing a finite estimate, carrying the
/// domain kind and the underlying cause so a triage consumer can see *why* the
/// exception fired (e.g. which IRLS failure triggered the OLS fallback).
#[derive(Debug, Clone)]
pub struct FitException {
    pub kind: PhenoErrorKind,
    /// Underlying-cause detail (e.g. the IRLS `RegressionError` message).
    pub detail: String,
}

/// What a model produced for a pair: an estimate, or a declared decision not to
/// fit it.
///
/// # Why this is the trait's success type rather than a logistic-only channel
///
/// "Declined before fitting" is not an error — no estimate was attempted, so
/// there is nothing for a [`RegressionError`] to describe, and routing it through
/// one would be actively harmful: `RegressionError` feeds
/// [`fallback_is_eligible`], and since `logistic_ols_fallback` defaults **true**,
/// every declined pair would skip IRLS, fit OLS anyway, emit a real estimate, and
/// be mislabelled `logistic_ols_fallback`. That inflates a metric with existing
/// consumers and defeats the gate entirely.
///
/// Making it the *trait's* success type rather than a `LogisticModel` side channel
/// keeps the models substitutable: any model may decline a pair without the trait
/// signature lying about what a fit can return. That generality is load-bearing
/// rather than speculative — [`LinearModel`] constructs this arm too, since the
/// correlation gate reads statistics that exist for a quantitative response, unlike
/// the 2x2 screen it replaced.
#[derive(Debug, Clone)]
pub enum ModelOutcome {
    /// The model fitted the pair and estimated the predictor coefficient.
    Fitted(RegressionEstimate),
    /// The preflight gate declined the pair; no model was run.
    Screened(CorrelationGateVerdict),
}

/// The regression estimate for the predictor coefficient, plus any exception
/// stamped during fitting (e.g. an OLS fallback).
#[derive(Debug, Clone)]
pub struct RegressionEstimate {
    pub stat: CoefficientStat,
    /// `true` when this OLS estimate left no residual error, judged by the same
    /// rule the regression crate uses to report a divergent `t`.
    ///
    /// Load-bearing only on the logistic fallback. An exact OLS fit — residual
    /// error indistinguishable from the roundoff of cancelling it, which is
    /// the case where the 0/1 response is a deterministic function of the 0/1
    /// predictor — makes [`Self::stat`] the fabricated perfect hit (`se` of 0,
    /// a non-finite statistic, `p` at the reporting floor). The row builder
    /// withholds those numerics. An empty cell is not enough: predictor = 1
    /// only on controls is complete separation and still has residual error,
    /// so this stays `false` and the finite probability-scale slope is
    /// reported.
    ///
    /// Always `false` for [`Estimator::LogisticIrls`]: separation never returns
    /// an `Ok` fit from IRLS, and a quantitative exact fit is a real slope of a
    /// real linear model, which [`LinearModel`] reports as-is.
    pub numerically_exact: bool,
    /// Which solver produced [`Self::stat`], and so what scale its `beta` is on
    /// (see [`Estimator`]).
    ///
    /// Set by the model that ran rather than derived at the row-construction
    /// site: `LogisticModel` is the only thing that knows whether a given
    /// estimate came from IRLS or from its linear-probability fallback, and
    /// re-deriving that downstream from `exception` would put a second source of
    /// truth on the same fact.
    pub estimator: Estimator,
    /// Exception recorded while still producing a finite estimate (e.g.
    /// `LogisticOlsFallback`). `None` on a clean fit.
    pub exception: Option<FitException>,
    /// IRLS iterations consumed by this fit; `0` for OLS paths (linear, and the
    /// logistic OLS fallback, whose IRLS attempt produced no usable iterate).
    ///
    /// Surfaced because iterations per pair is the strongest single predictor of
    /// binary-response cost: `logistic_irls` already counts them but discards
    /// the number at the crate boundary.
    pub irls_iterations: u32,
    /// Step-halving attempts summed over those iterations. A high ratio to
    /// `irls_iterations` means the Newton step repeatedly overshot, which costs a
    /// full sigmoid + deviance evaluation per attempt.
    pub irls_step_halvings: u32,
}

impl RegressionEstimate {
    /// `exp(beta)` when the coefficient is on the log-odds scale; `None`
    /// otherwise.
    ///
    /// # Why this is derived rather than a stored field
    ///
    /// It was a field, set alongside `estimator` at each of the three
    /// construction sites. That made the invariant "an odds ratio is present
    /// exactly when the estimator is [`Estimator::LogisticIrls`]" a convention
    /// three call sites had to keep, and the convention is load-bearing: it is
    /// what makes `odds_ratio IS NOT NULL` and `estimator = 'logistic_irls'`
    /// interchangeable for a consumer stratifying `beta` by scale. A future model
    /// (Firth, say) that set one and forgot the other would produce rows where
    /// the two disagree, and nothing would catch it — both fields are plausible
    /// on their own.
    ///
    /// Deriving it from `estimator` makes that state unrepresentable instead of
    /// merely tested for, and leaves one place to change when a new estimator
    /// does report an odds ratio.
    #[inline]
    pub fn odds_ratio(&self) -> Option<f64> {
        match self.estimator {
            Estimator::LogisticIrls => Some(self.stat.beta.exp()),
            // Both OLS paths: a response-units slope and a probability-difference
            // slope. Exponentiating either would manufacture a number that looks
            // like an odds ratio and is not one.
            Estimator::Ols | Estimator::LinearProbability => None,
        }
    }
}

/// A regression model that estimates the predictor coefficient.
///
/// Implementors receive the shared [`CovariateResidualization`] (the single
/// per-pair covariate factorization, from which the Frisch-Waugh-Lovell slope
/// is read for OLS paths) and, for iterative fits, the full complete-case
/// design `X = [1, covariates..., predictor]` with `predictor_col` the last
/// index and the response `y`.
pub trait AssocModel {
    /// Fit and return the predictor-coefficient estimate, a declared decision not
    /// to fit the pair (see [`ModelOutcome`]), or a [`RegressionError`] when a fit
    /// was attempted and no estimate could be produced.
    ///
    /// `floor` is the reporting floor applied to the estimate's p-value only.
    fn fit(
        &self,
        residualization: &CovariateResidualization,
        x: ArrayView2<f64>,
        y: ArrayView1<f64>,
        predictor_col: usize,
        floor: PValueFloor,
    ) -> Result<ModelOutcome, RegressionError>;
}

/// OLS for quantitative responses; the slope is the Frisch-Waugh-Lovell slope
/// derived from the shared covariate residualization (no separate full-design
/// factorization).
///
/// Carries a gate verdict for the same reason [`LogisticModel`] does. The screen
/// this replaced could never reach here — it read a 2x2 cross-tab, which does not
/// exist unless both axes are binary, and a binary response selects the logistic
/// model — so the quantitative path was structurally unscreenable. The correlation
/// gate reads statistics that exist for **every** pair, so the OLS path is
/// gateable, with the `fisher_p` term simply absent.
#[derive(Debug, Default)]
pub struct LinearModel {
    /// A declining gate verdict; `Some` skips the slope computation. See
    /// [`LogisticModel::gate_decline`], which documents why this is an input
    /// rather than a call-site decision.
    pub gate_decline: Option<CorrelationGateVerdict>,
}

impl LinearModel {
    /// A model that computes the slope with no pre-established verdict.
    /// Test-only: production construction goes through `Default`/struct literals
    /// that carry a verdict.
    #[cfg(test)]
    pub fn new() -> Self {
        Self::default()
    }
}

impl AssocModel for LinearModel {
    fn fit(
        &self,
        residualization: &CovariateResidualization,
        _x: ArrayView2<f64>,
        _y: ArrayView1<f64>,
        _predictor_col: usize,
        floor: PValueFloor,
    ) -> Result<ModelOutcome, RegressionError> {
        if let Some(verdict) = self.gate_decline {
            return Ok(ModelOutcome::Screened(verdict));
        }
        let slope = residualization.predictor_slope(floor)?;
        Ok(ModelOutcome::Fitted(RegressionEstimate {
            stat: slope.stat,
            // Record the verdict the slope computed. The row builder withholds
            // numerics only when the fallback label is also set, so a
            // quantitative exact fit stays a reported slope.
            numerically_exact: slope.numerically_exact,
            // Plain OLS on a quantitative response, not the linear-probability
            // variant: this model is only selected for `ColumnKind::Quantitative`.
            estimator: Estimator::Ols,
            exception: None,
            // OLS is direct; there is no iteration to count.
            irls_iterations: 0,
            irls_step_halvings: 0,
        }))
    }
}

/// Whether a linear-probability substitute is a defensible answer for this
/// iterative-fit failure.
///
/// The fallback exists for a response that *does* vary but whose likelihood
/// IRLS could not locate an estimate on — the linear probability model then
/// reports a real, if differently-scaled, association. That is a narrower
/// condition than "IRLS returned `Err`":
///
/// - `NonConvergence`, `PerfectSeparation`: the estimate exists (or is at the
///   boundary) and the data carry signal; OLS on the 0/1 response substitutes.
/// - everything else: the pair is not estimable at all. Falling back stamps a
///   `Disposition::Exception` over what is a `Disposition::Failure`, and for a
///   constant response `predictor_slope` would additionally have produced a
///   `beta = 0 / se = 0 / p = 1` row that reads as a valid null result.
///
/// Exhaustive by construction: a new [`RegressionError`] variant fails to
/// compile here until someone chooses its disposition. That compile-time
/// forcing, not a fixed two-variant list, is the point of naming this.
///
/// Homed in this crate rather than on `RegressionError` because eligibility is
/// a pheno-analysis policy; `empiroar-regression` deliberately carries no
/// disposition and lets each consumer classify by matching variants.
const fn fallback_is_eligible(err: &RegressionError) -> bool {
    match err {
        RegressionError::NonConvergence(_) | RegressionError::PerfectSeparation(_) => true,
        RegressionError::ConstantResponse(_)
        | RegressionError::DegeneratePredictor(_)
        | RegressionError::DegenerateResponse(_)
        | RegressionError::Singular(_)
        | RegressionError::Dimension(_)
        | RegressionError::InsufficientSamples(_) => false,
    }
}

/// Logistic IRLS for binary responses, with an optional OLS fallback for the
/// recoverable IRLS failures (see [`fallback_is_eligible`]).
pub struct LogisticModel {
    /// Allow a fallback to OLS on the 0/1 response when IRLS fails
    /// recoverably. Non-recoverable failures propagate regardless.
    pub ols_fallback: bool,
    /// A separation verdict established *before* IRLS, from the pair's 2x2
    /// cross-tab (see `pheno_assoc::contingency`). `Some` short-circuits the
    /// solver.
    ///
    /// # Why the verdict enters here rather than at the call site
    ///
    /// This model owns the policy for "IRLS could not locate an estimate"
    /// ([`fallback_is_eligible`] and the fallback below). Rejecting a separated
    /// pair at the *call site* would bypass that policy, so a run configured with
    /// `logistic_ols_fallback = true` would get a bare `separation` failure for
    /// the pair the cross-tab caught while still getting a
    /// `logistic_ols_fallback` row for the pair IRLS catches on weight collapse —
    /// two dispositions for one condition, decided by which detector fired.
    /// Supplying the verdict as an input keeps exactly one policy: the pre-check
    /// only replaces *how* the separation was discovered, never what is done
    /// about it.
    pub presumed_separation: Option<RegressionError>,
    /// The preflight gate's decision to decline this pair, established before
    /// IRLS from statistics the pair fit already computed. `Some` skips the solver
    /// and emits a labelled non-result.
    ///
    /// Only a **declining** verdict is supplied. A passing one is dropped at the
    /// call site because it has nothing left to carry: every statistic the gate
    /// reads (`p_adjusted`, `p_unadjusted`, `fisher_p`) is already an unconditional
    /// column on the row, so a fitted pair reports the numbers that cleared it
    /// whether or not a gate was configured.
    ///
    /// Enters here for the same reason as [`Self::presumed_separation`]: this
    /// model owns the disposition policy for a logistic pair, and deciding at the
    /// call site would put two policies in play. It is deliberately **not** an
    /// `Option<RegressionError>` — see [`ModelOutcome`] for why that would fit
    /// OLS to every declined pair and mislabel it.
    ///
    /// Ordered strictly after `presumed_separation`: a separated pair is rejected
    /// regardless of what the gate thinks, because no finite estimate exists for
    /// it, which is a statement about the data rather than a decision about where
    /// to spend.
    pub gate_decline: Option<CorrelationGateVerdict>,
}

impl LogisticModel {
    /// A model that runs IRLS with no pre-established verdict — i.e. every pair
    /// that is not binary-on-binary, and every binary-on-binary pair whose
    /// cross-tab is fully populated and which the gate (if any) passed.
    ///
    /// Test-only: production construction goes through struct literals that set
    /// `presumed_separation` / `gate_decline` explicitly.
    #[cfg(test)]
    pub fn new(ols_fallback: bool) -> Self {
        Self {
            ols_fallback,
            presumed_separation: None,
            gate_decline: None,
        }
    }
}

impl AssocModel for LogisticModel {
    fn fit(
        &self,
        residualization: &CovariateResidualization,
        x: ArrayView2<f64>,
        y: ArrayView1<f64>,
        predictor_col: usize,
        floor: PValueFloor,
    ) -> Result<ModelOutcome, RegressionError> {
        // Separation outranks the gate. A separated pair has *no finite estimate*,
        // which is a statement about the data; a declined pair has one we chose not
        // to spend on. Reporting the weaker reason would lose the stronger one.
        if let Some(verdict) = self
            .gate_decline
            .filter(|_| self.presumed_separation.is_none())
        {
            return Ok(ModelOutcome::Screened(verdict));
        }
        // A cross-tab verdict is exactly as authoritative as IRLS discovering the
        // same thing at the iteration cap, so it enters the identical `Err` arm
        // below rather than a parallel path.
        let outcome = match self.presumed_separation.clone() {
            Some(separated) => Err(separated),
            None => logistic_irls(x, y, None),
        };
        match outcome {
            Ok(fit) => {
                let stat = logistic_coefficient_inference(&fit, predictor_col, floor)?;
                Ok(ModelOutcome::Fitted(RegressionEstimate {
                    stat,
                    numerically_exact: false,
                    estimator: Estimator::LogisticIrls,
                    exception: None,
                    irls_iterations: fit.iterations as u32,
                    irls_step_halvings: fit.step_halvings as u32,
                }))
            }
            Err(irls_err) => {
                if !self.ols_fallback || !fallback_is_eligible(&irls_err) {
                    return Err(irls_err);
                }
                // Linear probability model on the 0/1 response, reusing the
                // shared covariate residualization (FWL slope). The coefficient
                // is on the probability scale, so no odds ratio is reported.
                // Carry the IRLS failure message so the row records why the
                // fallback fired (separation vs non-convergence), not just that
                // it did.
                //
                // When the fallback *also* fails, the reported error stays the
                // IRLS one: that is the cause that classifies the pair, and
                // `predictor_slope`'s complaint is a consequence of the same
                // degeneracy. Propagating the slope error instead would relabel
                // e.g. a separated pair as `degenerate_response`, losing the
                // separation from both `error_kind` and `error_details` — the
                // discriminating detail this fallback exists to surface.
                let detail = irls_err.to_string();
                // The slope already decided whether the fit was exact, from the
                // sums of squares it formed. Reading that flag costs nothing
                // beyond the solve the fallback was going to run.
                let slope = residualization
                    .predictor_slope(floor)
                    .map_err(|slope_err| {
                        irls_err.with_context(&format!("OLS fallback also failed ({slope_err})"))
                    })?;
                Ok(ModelOutcome::Fitted(RegressionEstimate {
                    stat: slope.stat,
                    numerically_exact: slope.numerically_exact,
                    // The response is 0/1 here, so this is the linear
                    // probability model rather than plain OLS. The distinction is
                    // the row's only signal that `beta` is a probability
                    // difference and not the log-odds one a `test_type =
                    // logistic` row otherwise implies.
                    estimator: Estimator::LinearProbability,
                    exception: Some(FitException {
                        kind: PhenoErrorKind::LogisticOlsFallback,
                        detail,
                    }),
                    // The failed IRLS attempt's iteration count is not
                    // recoverable here (the error carries a message, not the
                    // fit), and the reported estimate came from OLS. Reporting
                    // zero keeps `irls_iterations` meaning "iterations behind the
                    // returned estimate" rather than silently mixing in work that
                    // produced nothing.
                    irls_iterations: 0,
                    irls_step_halvings: 0,
                }))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pheno_assoc::correlation_gate::{CorrelationGate, GateStatistics};
    use empiroar_regression::covariate_residualize;
    use ndarray::{Array1, Array2};

    /// Model tests assert exact estimates, so they run unfloored.
    const NO_FLOOR: PValueFloor = PValueFloor::none();

    /// The estimate behind a [`ModelOutcome`], failing loudly on a `Screened`.
    ///
    /// Every test using this asserts something about a *fit*, so a screened
    /// outcome is a test-setup error rather than a case to handle — the panic
    /// message says which, instead of an `unwrap` on a mismatched pattern.
    fn expect_fitted(outcome: ModelOutcome) -> RegressionEstimate {
        match outcome {
            ModelOutcome::Fitted(est) => est,
            ModelOutcome::Screened(verdict) => {
                panic!("expected a fit, got a screened pair: {verdict:?}")
            }
        }
    }

    /// An estimate carrying `beta`, for asserting the odds-ratio derivation over
    /// each estimator without needing a fixture that provokes that estimator.
    fn estimate_with(estimator: Estimator, beta: f64) -> RegressionEstimate {
        RegressionEstimate {
            stat: CoefficientStat {
                beta,
                se: 1.0,
                statistic: beta,
                p_value: 0.5,
                df: 10.0,
            },
            numerically_exact: false,
            estimator,
            exception: None,
            irls_iterations: 0,
            irls_step_halvings: 0,
        }
    }

    /// The published contract behind `estimator`: an odds ratio is present
    /// **exactly** when the coefficient is on the log-odds scale, so
    /// `odds_ratio IS NOT NULL` and `estimator = 'logistic_irls'` select the same
    /// rows and a consumer can use either to stratify `beta` by scale.
    ///
    /// Asserted over every variant rather than only the two a fixture reaches:
    /// this is the invariant a future estimator (Firth, say) is most likely to
    /// break, and the match in `odds_ratio` is exhaustive so adding a variant
    /// forces a decision here.
    #[test]
    fn an_odds_ratio_is_reported_exactly_for_the_log_odds_estimator() {
        for estimator in [
            Estimator::LogisticIrls,
            Estimator::Ols,
            Estimator::LinearProbability,
        ] {
            let est = estimate_with(estimator, 0.5);
            let expected = estimator == Estimator::LogisticIrls;
            assert_eq!(
                est.odds_ratio().is_some(),
                expected,
                "{} must {} report an odds ratio",
                estimator.label(),
                if expected { "" } else { "not" }
            );
        }
    }

    /// The odds ratio is `exp(beta)` on the log-odds scale, not some other
    /// monotone transform — a consumer reads it as an odds ratio directly.
    #[test]
    fn the_odds_ratio_is_the_exponentiated_log_odds_coefficient() {
        let est = estimate_with(Estimator::LogisticIrls, 0.5);
        let or = est.odds_ratio().expect("log-odds estimator reports one");
        assert!(
            (or - 0.5f64.exp()).abs() < 1e-12,
            "odds ratio must be exp(beta): {or}"
        );
    }

    /// A probability-scale coefficient must not be exponentiated into something
    /// that reads like an odds ratio. Pinned with a `beta` whose `exp` is a
    /// perfectly plausible odds ratio (~1.35), so the assertion fails loudly if
    /// the derivation ever stops discriminating on the estimator.
    #[test]
    fn a_probability_scale_coefficient_is_never_exponentiated() {
        let est = estimate_with(Estimator::LinearProbability, 0.3);
        assert_eq!(
            est.odds_ratio(),
            None,
            "exp(0.3) = 1.35 looks like a valid odds ratio, which is exactly why \
             manufacturing one here would be undetectable downstream"
        );
    }

    /// Full design `[1, predictor]` (intercept + predictor, no covariates).
    fn design_with_predictor(pred: &[f64]) -> Array2<f64> {
        let n = pred.len();
        let mut x = Array2::<f64>::zeros((n, 2));
        for i in 0..n {
            x[[i, 0]] = 1.0;
            x[[i, 1]] = pred[i];
        }
        x
    }

    /// Intercept-only covariate residualization for the no-covariate case.
    fn intercept_only_residualization(
        pred: &[f64],
        y: ArrayView1<f64>,
    ) -> CovariateResidualization {
        let n = pred.len();
        let mut z = Array2::<f64>::zeros((n, 1));
        for i in 0..n {
            z[[i, 0]] = 1.0;
        }
        let pred_a = Array1::from(pred.to_vec());
        covariate_residualize(z.view(), pred_a.view(), y).expect("residualize")
    }

    /// Only the response type selects the model: a binary response is logistic,
    /// a quantitative one linear. The predictor type is deliberately not an
    /// input here (a binary predictor is just a 0/1 design column).
    #[test]
    fn model_kind_is_selected_by_response_type_only() {
        assert_eq!(
            ModelKind::for_response(ColumnKind::Binary),
            ModelKind::Logistic
        );
        assert_eq!(
            ModelKind::for_response(ColumnKind::Quantitative),
            ModelKind::Linear
        );
    }

    #[test]
    fn linear_model_reports_slope() {
        let pred = [1.0, 2.0, 3.0, 4.0, 5.0];
        let y = Array1::from(vec![2.1, 3.9, 6.2, 7.8, 10.1]);
        let x = design_with_predictor(&pred);
        let resid = intercept_only_residualization(&pred, y.view());
        let est = expect_fitted(
            LinearModel::new()
                .fit(&resid, x.view(), y.view(), 1, NO_FLOOR)
                .expect("fit"),
        );
        assert_eq!(est.estimator, Estimator::Ols);
        assert!(est.odds_ratio().is_none());
        assert!(est.exception.is_none());
        assert!((est.stat.beta - 2.0).abs() < 0.2);
    }

    #[test]
    fn logistic_fallback_stamps_exception_on_separation() {
        // Fully separated design triggers IRLS failure; fallback yields a
        // finite OLS estimate with the exception stamped.
        let pred = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0, -2.5, 2.5];
        let y = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0]);
        let x = design_with_predictor(&pred);
        let resid = intercept_only_residualization(&pred, y.view());
        let model = LogisticModel::new(true);
        let est = expect_fitted(
            model
                .fit(&resid, x.view(), y.view(), 1, NO_FLOOR)
                .expect("fallback fit"),
        );
        // OLS fallback => the linear probability model, so no odds ratio. The
        // estimator names it, which is what lets a consumer tell this
        // probability-scale `beta` from the log-odds one a converged IRLS fit
        // reports under the same `test_type`. Read before `exception` is moved out.
        assert_eq!(est.estimator, Estimator::LinearProbability);
        assert!(est.odds_ratio().is_none());
        assert!(est.stat.beta.is_finite());

        let exception = est.exception.expect("fallback stamps an exception");
        assert_eq!(exception.kind, PhenoErrorKind::LogisticOlsFallback);
        // The detail must carry the *discriminating* IRLS cause verbatim (the
        // `RegressionError` Display), not merely a non-empty placeholder, so
        // triage can tell separation apart from non-convergence. The
        // near-separated design exhausts step-halving, so IRLS reports
        // non-convergence; assert that exact cause survives into the detail.
        let irls_err = logistic_irls(x.view(), y.view(), None)
            .expect_err("this design must fail IRLS to exercise the fallback");
        assert_eq!(
            exception.detail,
            irls_err.to_string(),
            "detail must be the underlying IRLS error verbatim"
        );
        assert!(
            matches!(irls_err, RegressionError::NonConvergence(_)),
            "the fixture's discriminating cause is non-convergence: {irls_err}"
        );
    }

    /// The eligibility decision, asserted directly over every
    /// `RegressionError` variant. Two of them (`Dimension`,
    /// `InsufficientSamples`) are awkward to provoke through a real IRLS
    /// fixture but trivial to pin as a decision — which is the payoff for
    /// naming the policy instead of inlining the match.
    #[test]
    fn only_unlocatable_estimates_are_fallback_eligible() {
        let ctx = || "ctx".to_string();
        for eligible in [
            RegressionError::NonConvergence(ctx()),
            RegressionError::PerfectSeparation(ctx()),
        ] {
            assert!(
                fallback_is_eligible(&eligible),
                "a varying response whose estimate IRLS could not locate is \
                 substitutable by a linear probability model: {eligible:?}"
            );
        }
        for ineligible in [
            RegressionError::ConstantResponse(ctx()),
            RegressionError::DegeneratePredictor(ctx()),
            RegressionError::DegenerateResponse(ctx()),
            RegressionError::Singular(ctx()),
            RegressionError::Dimension(ctx()),
            RegressionError::InsufficientSamples(ctx()),
        ] {
            assert!(
                !fallback_is_eligible(&ineligible),
                "an inestimable pair must stay a failure rather than being \
                 relabelled as a benign fallback exception: {ineligible:?}"
            );
        }
    }

    /// The reported defect: a case-free response was reported as a
    /// `logistic_ols_fallback` *exception* carrying `beta = 0 / se = 0 /
    /// p = 1.0`, when it is a hard `ConstantResponse` failure. With the
    /// fallback enabled (the production default) the error must propagate.
    #[test]
    fn logistic_fallback_does_not_swallow_a_constant_response() {
        let pred = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let y = Array1::from(vec![0.0; 6]);
        let x = design_with_predictor(&pred);
        let resid = intercept_only_residualization(&pred, y.view());
        let model = LogisticModel::new(true);
        let err = model
            .fit(&resid, x.view(), y.view(), 1, NO_FLOOR)
            .expect_err("a case-free response is not estimable");
        assert!(
            matches!(err, RegressionError::ConstantResponse(_)),
            "got {err:?}"
        );
    }

    /// When the OLS fallback is eligible but *itself* fails, the reported error
    /// must remain the IRLS cause. The fallback's own complaint is a symptom of
    /// the same degeneracy, so promoting it would relabel a separated or
    /// non-converged pair as a design problem and delete the discriminating
    /// cause from `error_kind`.
    ///
    /// The fixture makes both halves fail at once: the response is perfectly
    /// separated by the predictor (so IRLS fails eligibly) *and* is supplied as
    /// a covariate (so it residualizes to ~0 and `predictor_slope` returns
    /// `DegenerateResponse`). Before this was fixed the call returned
    /// `DegenerateResponse` with no trace of the separation.
    #[test]
    fn a_failing_ols_fallback_preserves_the_irls_cause() {
        let pred = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let y = Array1::from(vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
        let n = pred.len();

        // Covariate design [1, y]: the response is exactly a covariate, so its
        // residual is ~0 and the FWL slope is unidentifiable.
        let mut z = Array2::<f64>::zeros((n, 2));
        for i in 0..n {
            z[[i, 0]] = 1.0;
            z[[i, 1]] = y[i];
        }
        let pred_a = Array1::from(pred.to_vec());
        let resid = covariate_residualize(z.view(), pred_a.view(), y.view()).expect("residualize");

        // Full design [1, y, predictor] for IRLS.
        let mut x = Array2::<f64>::zeros((n, 3));
        for i in 0..n {
            x[[i, 0]] = 1.0;
            x[[i, 1]] = y[i];
            x[[i, 2]] = pred[i];
        }

        let irls_err = logistic_irls(x.view(), y.view(), None)
            .expect_err("the fixture must fail IRLS to reach the fallback");
        assert!(
            fallback_is_eligible(&irls_err),
            "the fixture must reach the fallback at all: {irls_err:?}"
        );
        assert!(
            resid.predictor_slope(PValueFloor::none()).is_err(),
            "the fixture must also make the fallback itself fail"
        );

        let err = LogisticModel::new(true)
            .fit(&resid, x.view(), y.view(), 2, NO_FLOOR)
            .expect_err("neither the logistic fit nor its fallback can succeed");
        assert_eq!(
            err.stable_name(),
            irls_err.stable_name(),
            "the IRLS cause must classify the row, not the fallback's symptom: \
             got {err:?}"
        );
        // Both causes are visible for triage: the IRLS one classifies, the
        // fallback's explains why no estimate was rescued.
        let message = err.to_string();
        assert!(
            message.contains("OLS fallback also failed"),
            "the message must record that the rescue was attempted: {message}"
        );
        assert!(
            message.contains("response has no residual variation"),
            "and why it did not work: {message}"
        );
    }

    /// A declining verdict for `LinearModel`, built through the real gate so the
    /// test cannot construct a state the gate would never produce.
    fn declining_verdict() -> CorrelationGateVerdict {
        let verdict = CorrelationGate::new(Some(0.10), Some(0.10), None)
            .verdict(&GateStatistics {
                adjusted_p: Some(0.80),
                unadjusted_p: Some(0.75),
                fisher_p: None,
            })
            .expect("the gate ran");
        assert!(verdict.declines(), "the fixture must actually decline");
        verdict
    }

    /// With no verdict supplied a linear pair is fitted, which is the default and
    /// the only thing the pre-gate code could do here.
    #[test]
    fn a_linear_model_with_no_verdict_reports_a_fitted_outcome() {
        let pred = [1.0, 2.0, 3.0, 4.0, 5.0];
        let y = Array1::from(vec![2.1, 3.9, 6.2, 7.8, 10.1]);
        let x = design_with_predictor(&pred);
        let resid = intercept_only_residualization(&pred, y.view());
        let outcome = LinearModel::new()
            .fit(&resid, x.view(), y.view(), 1, NO_FLOOR)
            .expect("fit");
        assert!(matches!(outcome, ModelOutcome::Fitted(_)));
    }

    /// **The quantitative path is gateable, and this is the inversion.**
    ///
    /// The Fisher screen could never reach `LinearModel`: it read a 2x2 cross-tab,
    /// which requires both axes binary, and a binary response selects
    /// `LogisticModel` — so a test pinned that a linear fit is *always*
    /// `Fitted`. The correlation gate reads statistics that exist for a
    /// quantitative response, so that structural exemption is gone, and OLS pairs
    /// can be declined like any other.
    ///
    /// This matters beyond symmetry: the quantitative input on hand
    /// (`qt_analytical_wide.parquet`, 955 phenotypes x 452,313 samples) is a real
    /// workload that the screen could not accelerate at all.
    #[test]
    fn a_linear_model_declines_when_the_gate_declines() {
        let pred = [1.0, 2.0, 3.0, 4.0, 5.0];
        let y = Array1::from(vec![2.1, 3.9, 6.2, 7.8, 10.1]);
        let x = design_with_predictor(&pred);
        let resid = intercept_only_residualization(&pred, y.view());

        let outcome = LinearModel {
            gate_decline: Some(declining_verdict()),
        }
        .fit(&resid, x.view(), y.view(), 1, NO_FLOOR)
        .expect("declining is a success, not an error");

        match outcome {
            ModelOutcome::Screened(verdict) => assert!(verdict.declines()),
            ModelOutcome::Fitted(est) => panic!(
                "the OLS path must honour the gate rather than fitting anyway: \
                 beta = {}",
                est.stat.beta
            ),
        }
    }

    /// A declining verdict skips IRLS and produces no estimate. The `Screened`
    /// arm rather than an `Err` is what keeps the pair out of
    /// [`fallback_is_eligible`] — see [`ModelOutcome`] for why routing it through
    /// `RegressionError` would fit OLS to every declined pair and mislabel it.
    #[test]
    fn a_logistic_model_declines_without_producing_an_estimate() {
        let pred = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0];
        let y = Array1::from(vec![0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0]);
        let x = design_with_predictor(&pred);
        let resid = intercept_only_residualization(&pred, y.view());

        let outcome = LogisticModel {
            // The production default, which is what makes this the discriminating
            // case: an `Err`-routed verdict would fall back to OLS here.
            ols_fallback: true,
            presumed_separation: None,
            gate_decline: Some(declining_verdict()),
        }
        .fit(&resid, x.view(), y.view(), 1, NO_FLOOR)
        .expect("declining is a success, not an error");

        assert!(
            matches!(outcome, ModelOutcome::Screened(_)),
            "a declined pair must not be relabelled as a fallback exception"
        );
    }

    /// Separation outranks the gate: a pair with no finite estimate is reported as
    /// separated even when the gate would have declined it.
    ///
    /// The ordering is not cosmetic. Both are pre-fit verdicts, but separation is a
    /// statement about the *data* (no estimate exists) while a decline is a
    /// statement about *spending* (one exists and we skipped it). Reporting the
    /// decline would delete the stronger finding, and would also hide the pairs the
    /// 2x2 pre-check exists to catch behind whatever the gate happened to think.
    #[test]
    fn separation_outranks_a_gate_decline() {
        let pred = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0, -2.5, 2.5];
        let y = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0]);
        let x = design_with_predictor(&pred);
        let resid = intercept_only_residualization(&pred, y.view());

        let err = LogisticModel {
            ols_fallback: false,
            presumed_separation: Some(RegressionError::PerfectSeparation("empty cell".into())),
            gate_decline: Some(declining_verdict()),
        }
        .fit(&resid, x.view(), y.view(), 1, NO_FLOOR)
        .expect_err("a separated pair has no estimate to report");
        assert!(
            matches!(err, RegressionError::PerfectSeparation(_)),
            "the separation must survive the gate's opinion: {err:?}"
        );
    }

    #[test]
    fn logistic_no_fallback_propagates_error() {
        let pred = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0, -2.5, 2.5];
        let y = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0]);
        let x = design_with_predictor(&pred);
        let resid = intercept_only_residualization(&pred, y.view());
        let model = LogisticModel::new(false);
        let err = model
            .fit(&resid, x.view(), y.view(), 1, NO_FLOOR)
            .unwrap_err();
        assert!(matches!(
            err,
            RegressionError::PerfectSeparation(_) | RegressionError::NonConvergence(_)
        ));
    }
}
