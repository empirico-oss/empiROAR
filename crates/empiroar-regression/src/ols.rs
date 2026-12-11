//! Ordinary least squares primitives.
//!
//! `ols_solve` fits `y ~ X` via the normal equations using an SVD
//! pseudo-inverse of `X'X` (robust to rank deficiency detection), and
//! `coefficient_inference` turns a fit into inference for one designated
//! coefficient. Both take array views and never take ownership of the caller's
//! data (crate rule: prefer views over cloning).

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use ndarray_linalg::cholesky::{CholeskyFactorized, CholeskyInplace, SolveC, UPLO};
use ndarray_linalg::SVD;

use crate::error::RegressionError;
use crate::stats::{two_sided_t_p, CoefficientStat, PValueFloor};

/// A fitted OLS model, retaining the pieces needed for coefficient inference.
///
/// `xtx_inv` is the (pseudo-)inverse of `X'X`; combined with the residual
/// variance it yields the coefficient covariance `sigma2 * (X'X)^-1`.
#[derive(Debug, Clone)]
pub struct OlsFit {
    /// Estimated coefficients, one per design column.
    pub beta: Array1<f64>,
    /// `(X'X)^-1` (Moore-Penrose pseudo-inverse via SVD).
    pub xtx_inv: Array2<f64>,
    /// Number of observations used in the fit.
    pub n_obs: usize,
    /// Number of design columns (rank of the design, counting the intercept).
    pub n_params: usize,
}

impl OlsFit {
    /// Fitted values `X * beta` for the design that produced this fit.
    #[inline]
    pub fn fitted(&self, x: ArrayView2<f64>) -> Array1<f64> {
        x.dot(&self.beta)
    }

    /// Residuals `y - X * beta`.
    #[inline]
    pub fn residuals(&self, x: ArrayView2<f64>, y: ArrayView1<f64>) -> Array1<f64> {
        &y - &self.fitted(x)
    }
}

/// Solve `y ~ X` by ordinary least squares.
///
/// Uses an SVD-based pseudo-inverse of `X'X` so a rank-deficient design is
/// detected (a singular value at or below the tolerance) rather than silently
/// producing garbage. Returns [`RegressionError::Singular`] when the design is
/// rank deficient, and [`RegressionError::InsufficientSamples`] when there are
/// no more observations than parameters.
pub fn ols_solve(x: ArrayView2<f64>, y: ArrayView1<f64>) -> Result<OlsFit, RegressionError> {
    let n_obs = x.nrows();
    let n_params = x.ncols();

    if y.len() != n_obs {
        return Err(RegressionError::Dimension(format!(
            "y has {} rows but X has {n_obs} rows",
            y.len()
        )));
    }
    if n_params == 0 {
        return Err(RegressionError::Dimension("design has no columns".into()));
    }
    if n_obs <= n_params {
        return Err(RegressionError::InsufficientSamples(format!(
            "{n_obs} observations for {n_params} parameters"
        )));
    }

    let xt = x.t();
    let xtx = xt.dot(&x);
    let xty = xt.dot(&y);

    let xtx_inv = pseudo_inverse_symmetric(&xtx)?;
    let beta = xtx_inv.dot(&xty);

    Ok(OlsFit {
        beta,
        xtx_inv,
        n_obs,
        n_params,
    })
}

/// Inference for the coefficient at column `col` of the design.
///
/// Computes the residual variance `sigma2 = RSS / (n - p)` and the coefficient
/// standard error `sqrt(sigma2 * (X'X)^-1[col, col])`, then a two-sided
/// Student-t p-value with `n - p` degrees of freedom, raised to `floor`.
///
/// Only the p-value is floored; `beta`, `se`, and `statistic` are exact, so the
/// unfloored p-value stays recoverable from the statistic and `df`.
///
/// An exact fit (no residual error) reports the limiting p-value rather than
/// dividing by a collapsed `se` — see [`ResidualFit`] and
/// [`exact_fit_inference`].
pub fn coefficient_inference(
    fit: &OlsFit,
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    col: usize,
    floor: PValueFloor,
) -> Result<CoefficientStat, RegressionError> {
    if col >= fit.n_params {
        return Err(RegressionError::Dimension(format!(
            "coefficient column {col} out of range for {} params",
            fit.n_params
        )));
    }

    let df = fit.n_obs as f64 - fit.n_params as f64;
    if df.is_nan() || df <= 0.0 {
        return Err(RegressionError::InsufficientSamples(format!(
            "residual df = {df}"
        )));
    }

    let residuals = fit.residuals(x, y);
    let rss: f64 = residuals.iter().map(|r| r * r).sum();
    let sigma2 = rss / df;

    let var_beta = sigma2 * fit.xtx_inv[[col, col]];
    if var_beta.is_nan() || var_beta < 0.0 {
        return Err(RegressionError::Singular(format!(
            "non-positive coefficient variance for column {col}"
        )));
    }
    let se = var_beta.sqrt();
    let beta = fit.beta[col];

    // Same rule as the FWL path, against this path's own reference: `rss` is
    // formed by cancelling `y` against its fitted values, so the variation it
    // cancelled from is the *centered* total sum of squares of `y`.
    // [`VariationScale`] already computes that in the corrected two-pass form,
    // so reuse it rather than adding a second, less careful summation.
    let reference_ss = VariationScale::of(y).total_variation();
    let (statistic, p_value) = if ResidualFit::new(rss, reference_ss, fit.n_obs).is_exact() {
        exact_fit_inference(beta, floor)
    } else {
        let t = beta / se;
        (t, two_sided_t_p(t, df, floor))
    };

    Ok(CoefficientStat {
        beta,
        se,
        statistic,
        p_value,
        df,
    })
}

/// Covariate residualization shared by the regression slope and the partial
/// correlation for one (predictor, response) pair (Frisch-Waugh-Lovell).
///
/// A single covariate-only design `Z = [1, covariates...]` is factorized once
/// via the Cholesky decomposition of `Z'Z` (`O(p^3)` with a small constant,
/// then `O(p^2)` per solve), and both responses are projected onto its
/// residual space by that shared factor. Downstream the regression slope on
/// the full design `[Z, predictor]` and the covariate-adjusted partial
/// correlation are both derived from these residuals, so a linear pair needs
/// one Cholesky factorization instead of three full designs.
#[derive(Debug, Clone)]
pub struct CovariateResidualization {
    /// Predictor residuals after regressing the predictor on `Z`.
    pub predictor_residual: Array1<f64>,
    /// Response residuals after regressing the response on `Z`.
    pub response_residual: Array1<f64>,
    /// Number of covariate-design columns (including the intercept).
    pub n_covariate_cols: usize,
    /// Variation reference for the raw predictor, so the slope can reject a
    /// predictor that is (numerically) constant or collinear with the covariate
    /// space via a relative tolerance rather than an absolute floor.
    predictor_scale: VariationScale,
    /// Variation reference for the raw response, so the slope and the partial
    /// correlation can reject a response with no residual variation after
    /// adjustment.
    response_scale: VariationScale,
}

/// The reference scale a residual sum of squares is judged against, captured
/// from a raw variable before residualization.
///
/// # Why centered, not `sum v^2`
///
/// A residual-variation guard must answer "is `resid_ss` distinguishable from
/// zero given the roundoff incurred computing it?". Roundoff in the
/// residualization is proportional to the variable's *spread*, not its
/// magnitude: an intercept in `Z` removes the mean exactly, so a large mean
/// offset contributes nothing to the residual yet would inflate an uncentered
/// `sum v^2` reference without bound.
///
/// Judging against `sum v^2` therefore makes the verdict depend on an additive
/// shift, which is not a property of the data. Measured: a healthy response
/// (`sd = 1`, `n = 500_000`) is accepted at mean `0` but rejected as degenerate
/// at mean `1e5` — the same data, shifted. Biobank-scale runs with
/// `--normalize-responses false` on raw-unit assays sit in exactly that regime,
/// where the failure mode is a *false* `DegenerateResponse` that silently
/// deletes real associations.
///
/// Centering fixes that, but only if *every* field is a spread. Both fields
/// here are: `centered_ss` and `max_abs_dev` scale as `k^2` and `|k|` under
/// `v -> k*v` and are unchanged under `v -> v + c`, so the composite verdict is
/// invariant to units and to offset — the two transformations that carry no
/// statistical meaning.
///
/// Holding one field to that standard is not enough. A variant of this
/// fix that keeps `max |v|` for the constant pre-gate, which left the *composite*
/// verdict offset-sensitive at larger magnitude: the gate's threshold grows as
/// `max|v|^2 * n^3 * EPS^2` while the data's variation grows only as `n`, so a
/// healthy `sd = 1` response was still falsely rejected once
/// `offset >= 1 / (n * EPSILON)` — measured at `1e12` for `n = 4000` and, worse
/// as cohorts grow, `1e11` for `n = 100_000`.
#[derive(Debug, Clone, Copy)]
struct VariationScale {
    /// `sum (v - mean)^2`: the variable's own total variation, and the
    /// reference a residual sum of squares is judged against.
    centered_ss: f64,
    /// `max |v - mean|`: the largest single deviation, i.e. the scale of the
    /// terms `centered_ss` is summed from. Used only to decide whether
    /// `centered_ss` is nothing but the roundoff of forming those terms, i.e.
    /// whether `v` is numerically constant.
    max_abs_dev: f64,
}

impl VariationScale {
    /// Capture the variation reference of a raw variable in one pass over the
    /// mean and one over the deviations (`max_abs_dev` and the correction term
    /// ride along with the second, so the pass count is unchanged).
    ///
    /// # Why two passes rather than a streaming (Welford) accumulation
    ///
    /// A one-pass `M2` accumulation looks like a free win. It is
    /// not: measured against a compensated reference at `n = 100_000`, Welford
    /// is *less* accurate here, and it loses precision along the offset axis
    /// this guard exists to be invariant to — relative error in `centered_ss` of
    /// `3.3e-11` at mean `1e6` and `1.1e-8` at mean `1e9`, versus `2.4e-15` and
    /// `5.3e-9` for the two-pass form. Since the verdict is
    /// `resid_ss > centered_ss * n * EPS`, error in `centered_ss` moves the
    /// accept/reject boundary by the same relative amount, so at `1e6` that is
    /// four orders of margin surrendered on the exact transformation the
    /// centered reference was introduced to neutralize. Those figures predate
    /// the correction term below, which only widens the gap in the two-pass
    /// form's favour.
    ///
    /// It is also slower, not faster: Welford's per-element `d / n` division
    /// serializes the loop, while both passes here vectorize. Measured at
    /// `opt-level=3`: 2.9x slower at `n = 4096` and 3.3x at `n = 500_000`. The
    /// "halve the hot-path traffic" intuition does not survive contact with a
    /// dependent division, and this reduction is negligible against the
    /// Cholesky solve it accompanies regardless.
    fn of(v: ArrayView1<f64>) -> Self {
        let n = v.len();
        if n == 0 {
            return Self {
                centered_ss: 0.0,
                max_abs_dev: 0.0,
            };
        }
        let sum: f64 = v.iter().sum();
        let mean = sum / n as f64;
        let mut sum_dev = 0.0;
        let mut sum_dev_sq = 0.0;
        let mut max_abs_dev = 0.0_f64;
        for &x in v.iter() {
            let d = x - mean;
            sum_dev += d;
            sum_dev_sq += d * d;
            max_abs_dev = max_abs_dev.max(d.abs());
        }
        // Corrected two-pass form. `mean` carries accumulation error, which
        // biases every deviation by the same amount, so `sum_dev_sq` retains
        // `n * bias^2` of pure roundoff; subtracting `sum_dev^2 / n` removes it.
        // This is what makes the constant verdict exact rather than tolerated:
        // for a raw constant at any magnitude the deviations are all equal, so
        // the correction cancels them to exactly 0 instead of leaving residue
        // that a threshold would then have to be inflated to cover.
        let centered_ss = (sum_dev_sq - sum_dev * sum_dev / n as f64).max(0.0);
        Self {
            centered_ss,
            max_abs_dev,
        }
    }

    /// The centered sum of squares, exposed as the reference a
    /// [`ResidualFit`] judges a residual against. Kept as a named accessor
    /// rather than a public field so the corrected two-pass form in
    /// [`Self::of`] stays the only way to compute it.
    #[inline]
    const fn total_variation(&self) -> f64 {
        self.centered_ss
    }

    /// Whether the variable itself is numerically constant, i.e. `centered_ss`
    /// is no larger than the roundoff of the centering that produced it.
    ///
    /// This gate cannot be folded into [`Self::admits`]: for a raw-constant
    /// nonzero variable `centered_ss` is exactly `0`, so a purely
    /// `centered_ss`-relative tolerance collapses to `0` and any float residue
    /// passes. It needs a reference that survives `centered_ss -> 0`, and
    /// `max_abs_dev` is that reference while remaining a spread — so the gate
    /// still fires on a true constant at every magnitude, without inheriting the
    /// offset sensitivity a `max |v|` reference carried.
    ///
    /// The bound: after the correction in [`Self::of`] the surviving error in a
    /// deviation is the rounding of the subtraction itself, up to
    /// `n * EPS * max_abs_dev`, so `n` such terms sum to at most
    /// `max_abs_dev^2 * n^3 * EPS^2` in squares. Measured, this is loose rather
    /// than tight: a true constant reaches `centered_ss == 0` exactly at every
    /// magnitude tested (`0` through `1e13`, `n` up to `100_000`), while
    /// `sd = 1` data offset to `1e15` stays four orders above the threshold. A
    /// constant variable has no variation for any residual to be relative *to*,
    /// so this is checked before [`Self::admits`].
    #[inline]
    fn is_constant(&self, n: usize) -> bool {
        let n = n as f64;
        let per_element_error = n * f64::EPSILON * self.max_abs_dev;
        self.centered_ss <= per_element_error * per_element_error * n
    }

    /// Whether `resid_ss` is meaningful variation relative to this scale.
    #[inline]
    fn admits(&self, resid_ss: f64, n: usize) -> bool {
        if self.is_constant(n) {
            return false;
        }
        resid_ss > self.centered_ss * n as f64 * f64::EPSILON && resid_ss > f64::MIN_POSITIVE
    }
}

/// Whether a fitted residual sum of squares is distinguishable from zero.
///
/// # Why this is not a comparison against a constant
///
/// A residual sum of squares is formed by cancellation — `s_yy - beta * s_xy`
/// on the FWL path, `sum (y - Xb)^2` on the full-design path — so for a fit
/// that is exact in real arithmetic it reaches bit-for-bit `0.0` only when the
/// cancelling terms happen to round identically. Whether they do depends on the
/// BLAS backend and on whether the compiler fused the multiply-add, neither of
/// which is a property of the data: the same fixture yields `sse = 0` on
/// macOS/Accelerate and `sse ~ 1e-13` on an x86-64-v3/MKL release build.
///
/// Comparing that against an absolute constant (the former `se > 1e-300`) puts
/// the threshold ~287 orders of magnitude below the residue, so the two hosts
/// take *different branches* and report opposite extremes — `p = 1.0` where the
/// cancellation was exact, `p = 0.0` where it was not — for identical input.
///
/// Judging `sse` against the variation it was computed from removes the host
/// from the decision, because both sides of the inequality then scale together.
/// Same relative form as [`VariationScale::admits`] and [`rank_tolerance`], so
/// every scale question in this module is answered the same way.
#[derive(Debug, Clone, Copy)]
struct ResidualFit {
    /// The fitted residual sum of squares under test.
    sse: f64,
    /// Total variation `sse` was computed from, i.e. the largest value it could
    /// have taken.
    ///
    /// This must be *centered* variation. A design with an intercept absorbs the
    /// response mean exactly, so `sse` is invariant to a pure mean offset while
    /// an uncentered `sum y^2` grows as `offset^2`. Using the uncentered form
    /// would let a large offset lift the threshold above a real residual and
    /// report a genuine association as a perfect fit — measured at
    /// `offset = 1e6` on a raw-unit response, the same failure mode
    /// [`VariationScale`] was already reshaped to avoid. A vector that is
    /// already residualized on an intercept has zero mean, so its raw
    /// `sum r^2` is centered by construction.
    reference_ss: f64,
    /// Number of observations, i.e. the number of roundoff contributions
    /// accumulated into `sse`.
    n: usize,
}

impl ResidualFit {
    #[inline]
    const fn new(sse: f64, reference_ss: f64, n: usize) -> Self {
        Self {
            sse,
            reference_ss,
            n,
        }
    }

    /// Whether the fit is exact to within the roundoff of computing it, i.e.
    /// `sse` is nothing but the residue of a cancellation.
    ///
    /// `n * EPSILON` is the standard bound on the relative error accumulated by
    /// an `n`-term floating-point summation, so `reference_ss * n * EPSILON` is
    /// the largest `sse` that carries no information. A `reference_ss` that is
    /// itself zero or non-finite leaves no scale to judge against, so the fit
    /// is called exact only when `sse` has collapsed outright.
    ///
    /// Both comparisons are `<=` against a non-`NaN` bound, so a `NaN` `sse`
    /// falls through to ordinary inference rather than being mistaken for a
    /// small one. There the p-value helpers already report `NaN` for a
    /// non-finite statistic, i.e. an undefined test rather than the most
    /// significant result possible.
    #[inline]
    fn is_exact(&self) -> bool {
        if !self.reference_ss.is_finite() || self.reference_ss <= 0.0 {
            return self.sse <= 0.0;
        }
        self.sse <= self.reference_ss * self.n as f64 * f64::EPSILON
    }
}

/// Inference for a coefficient whose fit left no residual error.
///
/// `t = beta / se` diverges as `se -> 0`, so the limiting two-sided p-value is
/// `0` and the reported value is that limit raised to `floor` — the same
/// treatment the correlation path gives a perfect fit, where `1 - r^2` is
/// clamped so `r = 1` reports the floor rather than `0`. A duplicated or
/// unit-rescaled phenotype paired against itself therefore reports one verdict
/// across both the regression and correlation columns of its row.
///
/// The statistic is reported as an infinite `t` carrying the sign of `beta`
/// rather than a large finite sentinel: any finite value would be either the
/// host-dependent `beta / se` this function exists to replace, or a magic
/// number that a consumer could mistake for a measurement.
///
/// A `beta` that is exactly `0` is the one case where the limit does not point
/// at significance — `0 / 0` has no sign and no magnitude — so it reports the
/// null verdict instead. On the FWL path the response guard makes this
/// unreachable (an exact fit at `beta = 0` requires `s_yy = 0`); on the
/// full-design path it is reachable, when the remaining columns already explain
/// the response exactly.
#[inline]
fn exact_fit_inference(beta: f64, floor: PValueFloor) -> (f64, f64) {
    if beta == 0.0 {
        return (0.0, 1.0);
    }
    (f64::INFINITY.copysign(beta), floor.apply(0.0))
}

/// Residualize `predictor` and `response` on the covariate-only design `cov`.
///
/// `cov` must include the intercept column when one is desired. Rank is
/// detected up front with a relative singular-value tolerance on the small
/// `p x p` Gram `Z'Z` (values-only SVD, no vectors), so a rank-deficient
/// covariate design still yields [`RegressionError::Singular`] with the same
/// tolerance as the full-design solver. The full-rank system is then solved
/// via a Cholesky factorization of `Z'Z` and two triangular solves — cheaper
/// and more stable than materializing an SVD pseudo-inverse, and the residual
/// projection `y - Z beta` is well conditioned because the projection onto
/// `col(Z)` is unique.
pub fn covariate_residualize(
    cov: ArrayView2<f64>,
    predictor: ArrayView1<f64>,
    response: ArrayView1<f64>,
) -> Result<CovariateResidualization, RegressionError> {
    let n_obs = cov.nrows();
    if predictor.len() != n_obs || response.len() != n_obs {
        return Err(RegressionError::Dimension(format!(
            "cov has {n_obs} rows but predictor/response have {}/{}",
            predictor.len(),
            response.len()
        )));
    }
    let n_cols = cov.ncols();
    if n_cols == 0 {
        return Err(RegressionError::Dimension(
            "covariate design has no columns".into(),
        ));
    }

    let zt = cov.t();
    let mut ztz = zt.dot(&cov);
    // SVD is used only as the rank gate (singular values, no U/V). It preserves
    // the exact relative-tolerance rank-deficiency semantics of the full-design
    // solver so a collinear covariate design fails identically on both paths.
    ensure_full_rank_symmetric(&ztz)?;
    // Cholesky is the numeric solver: Z'Z is SPD once full rank is established,
    // so this cannot fail for a well-formed Gram.
    ztz.cholesky_inplace(UPLO::Lower)
        .map_err(|e| RegressionError::Singular(format!("Cholesky failed: {e}")))?;
    let factor = CholeskyFactorized {
        factor: ztz.view(),
        uplo: UPLO::Lower,
    };
    // hat = Z (Z'Z)^-1 Z'; residual = y - hat y. Solve beta from the shared
    // Cholesky factor per response without materializing either the explicit
    // inverse or the n x n hat matrix: beta = (Z'Z)^-1 Z'y, resid = y - Zb.
    let residualize = |y: ArrayView1<f64>| -> Result<Array1<f64>, RegressionError> {
        let mut beta = zt.dot(&y);
        factor
            .solvec_inplace(&mut beta)
            .map_err(|e| RegressionError::Singular(format!("covariate solve failed: {e}")))?;
        Ok(&y - &cov.dot(&beta))
    };

    // Captured from the raw vectors, before residualization, so each axis is
    // judged against its own variation rather than its magnitude.
    let predictor_scale = VariationScale::of(predictor);
    let response_scale = VariationScale::of(response);

    Ok(CovariateResidualization {
        predictor_residual: residualize(predictor)?,
        response_residual: residualize(response)?,
        n_covariate_cols: n_cols,
        predictor_scale,
        response_scale,
    })
}

impl CovariateResidualization {
    /// Whether the predictor retains residual variation after covariate
    /// adjustment (the same rule as [`Self::predictor_slope`]'s
    /// `DegeneratePredictor` guard).
    #[inline]
    pub fn predictor_residual_has_variation(&self) -> bool {
        let r = self.predictor_residual.view();
        let ss: f64 = r.iter().map(|&v| v * v).sum();
        self.predictor_scale.admits(ss, r.len())
    }

    /// Whether the response retains residual variation after covariate
    /// adjustment. A response explained by the covariate design residualizes to
    /// ~0, so neither the partial correlation nor the FWL slope is identifiable
    /// — [`Self::predictor_slope`] applies the same rule as its
    /// `DegenerateResponse` guard.
    #[inline]
    pub fn response_residual_has_variation(&self) -> bool {
        let r = self.response_residual.view();
        let ss: f64 = r.iter().map(|&v| v * v).sum();
        self.response_scale.admits(ss, r.len())
    }

    /// Frisch-Waugh-Lovell slope of the predictor in the full model
    /// `response ~ [covariates, predictor]`, with its OLS standard error, t
    /// statistic, two-sided p-value, and whether that fit was numerically exact.
    ///
    /// The slope equals `<r_x, r_y> / <r_x, r_x>` and its inference uses the
    /// full-model residual degrees of freedom `n - (n_covariate_cols + 1)`,
    /// so the reported statistic is identical to fitting the full design and
    /// reading off the predictor coefficient — at one third of the linear
    /// algebra.
    ///
    /// The reported p-value is raised to `floor`; the slope, standard error,
    /// and t statistic are exact.
    ///
    /// When the fit is exact (the response is an affine function of the
    /// predictor, so no residual error remains) the t statistic diverges and
    /// the limiting p-value is reported — see [`ResidualFit`] and
    /// [`exact_fit_inference`].
    ///
    /// Returns [`RegressionError::DegeneratePredictor`] when the predictor has
    /// no residual variation after covariate adjustment (constant or collinear
    /// with the covariate design), and
    /// [`RegressionError::DegenerateResponse`] when the *response* has none —
    /// both leave the slope unidentifiable, and without the second guard the
    /// arithmetic below silently yields `beta = 0`, `se = 0`, `p = 1` (an
    /// estimate-shaped row carrying no estimate).
    pub fn predictor_slope(&self, floor: PValueFloor) -> Result<SlopeEstimate, RegressionError> {
        let r_x = self.predictor_residual.view();
        let r_y = self.response_residual.view();
        let n = r_x.len();

        // Each sum of squares is needed by its own guard *and* by the inference
        // below (`s_xx` for beta/se, `s_yy` for the SSE), so both reductions
        // feed two consumers and neither runs twice. Ordered so the predictor
        // guard can reject before the `s_yy` pass is paid for at all.
        let s_xx: f64 = r_x.iter().map(|&v| v * v).sum();

        // Relative rank-deficiency guard: a predictor collinear with the
        // covariate space residualizes to ~0, so its residual sum of squares is
        // negligible relative to its own total variation. Mirrors the relative
        // singular-value tolerance used for full-design rank detection, so a
        // constant/collinear predictor is rejected here rather than silently
        // yielding a huge slope from numerical noise.
        if !self.predictor_scale.admits(s_xx, n) {
            return Err(RegressionError::DegeneratePredictor(
                "predictor has no residual variation after covariate adjustment".into(),
            ));
        }
        // Symmetric guard on the response. Without it a response with no
        // residual variation (raw-constant, or fully explained by the
        // covariates) drives s_xy -> 0 and sse -> 0, so beta = 0 and se = 0,
        // and the exact-fit arm below reports (statistic, p) = (0, 1): a row
        // that looks like a null result but is an unidentifiable fit.
        let s_yy: f64 = r_y.iter().map(|&v| v * v).sum();
        if !self.response_scale.admits(s_yy, n) {
            return Err(RegressionError::DegenerateResponse(
                "response has no residual variation after covariate adjustment".into(),
            ));
        }
        let s_xy: f64 = r_x.iter().zip(r_y.iter()).map(|(&a, &b)| a * b).sum();
        let beta = s_xy / s_xx;

        let n_params = self.n_covariate_cols + 1;
        let df = n as f64 - n_params as f64;
        if df.is_nan() || df <= 0.0 {
            return Err(RegressionError::InsufficientSamples(format!(
                "residual df = {df}"
            )));
        }

        // SSE of the full model equals the residual-on-residual SSE:
        // sum r_y^2 - beta * <r_x, r_y>.
        let sse = (s_yy - beta * s_xy).max(0.0);
        let sigma2 = sse / df;
        let se = (sigma2 / s_xx).sqrt();

        // The exact-fit arm is reachable, and not rare: both axes carry
        // residual variation (the guards above passed) yet the
        // residual-on-residual regression leaves no error, so `sse` collapses.
        // The response being an exact affine function of the predictor is the
        // common cause — a duplicated or unit-rescaled phenotype paired against
        // itself — and seven pheno-assoc fixtures take it.
        //
        // The verdict is decided against `s_yy`, the variation `sse` was formed
        // by cancelling, rather than an absolute constant. See [`ResidualFit`]
        // for why the constant form made the answer depend on the BLAS backend.
        let numerically_exact = ResidualFit::new(sse, s_yy, n).is_exact();
        let (statistic, p_value) = if numerically_exact {
            exact_fit_inference(beta, floor)
        } else {
            let t = beta / se;
            (t, two_sided_t_p(t, df, floor))
        };

        Ok(SlopeEstimate {
            stat: CoefficientStat {
                beta,
                se,
                statistic,
                p_value,
                df,
            },
            numerically_exact,
        })
    }
}

/// An OLS slope plus whether the fit that produced it left no residual error.
///
/// The flag is the verdict [`ResidualFit`] already computed to choose between
/// a finite `t` and a divergent one. Returning it beside the coefficient lets
/// a caller withhold that divergent inference without walking the residuals a
/// second time, and without putting an OLS-only field on [`CoefficientStat`],
/// which logistic Wald inference also returns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlopeEstimate {
    /// The predictor coefficient and its inference.
    pub stat: CoefficientStat,
    /// `true` when `sse` was indistinguishable from the roundoff of cancelling
    /// it against the response's centered variation.
    pub numerically_exact: bool,
}

/// Relative singular-value tolerance for rank detection, scaled by the matrix
/// dimension (the common `rcond` convention). Singular values at or below this
/// are treated as numerically zero. One source of truth shared by the
/// pseudo-inverse solver and the covariate-residualization rank gate.
#[inline]
fn rank_tolerance(smax: f64, dim: usize) -> f64 {
    smax * (dim as f64) * f64::EPSILON
}

/// Return [`RegressionError::Singular`] when the symmetric matrix `m` is not of
/// full numerical rank, using a values-only SVD (no `U`/`V`). This is the cheap
/// rank gate in front of a Cholesky solve: it detects near-collinearity that a
/// bare Cholesky factorization can miss when Gram roundoff leaves a marginally
/// positive-definite matrix.
fn ensure_full_rank_symmetric(m: &Array2<f64>) -> Result<(), RegressionError> {
    let (_, s, _) = m
        .svd(false, false)
        .map_err(|e| RegressionError::Singular(format!("SVD failed: {e}")))?;
    let smax = s.iter().cloned().fold(0.0_f64, f64::max);
    if smax <= 0.0 {
        return Err(RegressionError::Singular("all singular values zero".into()));
    }
    let tol = rank_tolerance(smax, m.nrows().max(m.ncols()));
    let rank = s.iter().filter(|&&sv| sv > tol).count();
    if rank < s.len() {
        return Err(RegressionError::Singular(format!(
            "rank-deficient design (rank {rank} of {})",
            s.len()
        )));
    }
    Ok(())
}

/// Moore-Penrose pseudo-inverse of a symmetric matrix via SVD, with a relative
/// singular-value tolerance. Returns [`RegressionError::Singular`] when the
/// numerically effective rank is below full rank, so callers treat a
/// rank-deficient design as a failure rather than silently regularizing it.
fn pseudo_inverse_symmetric(m: &Array2<f64>) -> Result<Array2<f64>, RegressionError> {
    let (u_opt, s, vt_opt) = m
        .svd(true, true)
        .map_err(|e| RegressionError::Singular(format!("SVD failed: {e}")))?;
    let u = u_opt.ok_or_else(|| RegressionError::Singular("SVD returned no U".into()))?;
    let vt = vt_opt.ok_or_else(|| RegressionError::Singular("SVD returned no V^T".into()))?;

    let smax = s.iter().cloned().fold(0.0_f64, f64::max);
    if smax <= 0.0 {
        return Err(RegressionError::Singular("all singular values zero".into()));
    }
    let tol = rank_tolerance(smax, m.nrows().max(m.ncols()));

    let mut rank = 0usize;
    let s_inv = s.mapv(|sv| {
        if sv > tol {
            rank += 1;
            1.0 / sv
        } else {
            0.0
        }
    });
    if rank < s.len() {
        return Err(RegressionError::Singular(format!(
            "rank-deficient design (rank {rank} of {})",
            s.len()
        )));
    }

    // pinv(M) = V * diag(1/s) * U^T  for M = U * diag(s) * V^T.
    let v = vt.t();
    let scaled = &v * &s_inv; // broadcast over columns
    Ok(scaled.dot(&u.t()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference sums of squares and residue measured on the exact-fit
    /// fixture in the crate integration tests (`10 + 2*predictor` residualized
    /// on one covariate, `n = 10`).
    const FIXTURE_S_YY: f64 = 2.688_969_696_969_697_3e2;
    const FIXTURE_N: usize = 10;

    /// The negative control for the original defect. On macOS/Accelerate this
    /// fixture cancels to `sse == 0`; on the CI x86-64-v3/MKL release build the
    /// same fixture reported `se = 1.1e-8`, which inverts (through
    /// `sse = se^2 * df * s_xx`) to a residue of `5.7e-14`.
    ///
    /// Both must be judged exact. Under the former absolute `se > 1e-300` rule
    /// they were not: the first took the exact arm and reported `p = 1.0`, the
    /// second took the ordinary arm and reported `p = 0.0`. This is the
    /// assertion that would have caught that.
    #[test]
    fn the_host_dependent_residue_and_a_clean_zero_get_the_same_verdict() {
        let ci_residue = 5.693_893_333_333_334e-14;
        assert!(
            ResidualFit::new(0.0, FIXTURE_S_YY, FIXTURE_N).is_exact(),
            "bit-for-bit cancellation is an exact fit"
        );
        assert!(
            ResidualFit::new(ci_residue, FIXTURE_S_YY, FIXTURE_N).is_exact(),
            "the same fixture's residue on a different BLAS backend must reach \
             the same verdict, or the statistic depends on the host"
        );
    }

    /// The rule must still reject a residual that carries information, or it
    /// would report every fit as perfect. Measured on the same fixture, one
    /// response element perturbed: the crossover sits between `1e-6` and
    /// `1e-5`, and a `1e-5` perturbation leaves `sse = 5.7e-11`, two orders
    /// above the `6.0e-13` threshold — so the accept/reject boundary is nearly
    /// two orders clear of the largest observed roundoff residue.
    #[test]
    fn a_real_residual_is_not_called_exact() {
        let real_residual = 5.661_604_518_536_478e-11;
        assert!(
            !ResidualFit::new(real_residual, FIXTURE_S_YY, FIXTURE_N).is_exact(),
            "a residual two orders above the roundoff bound is real variation"
        );
    }

    /// The verdict must be invariant to the units of the response, which is the
    /// property an absolute constant cannot have: rescaling `y -> k*y` scales
    /// `sse` by `k^2` and `reference_ss` by `k^2`, so both sides of the
    /// inequality move together.
    #[test]
    fn the_verdict_is_invariant_to_response_units() {
        let residue = 5.693_893_333_333_334e-14;
        for k in [1e-6_f64, 1e-3, 1.0, 1e3, 1e6] {
            let scaled = ResidualFit::new(residue * k * k, FIXTURE_S_YY * k * k, FIXTURE_N);
            assert!(
                scaled.is_exact(),
                "rescaling the response by {k:e} must not change the verdict"
            );
        }
    }

    /// Without a positive reference there is no scale to be relative to, so the
    /// rule must not silently accept a positive residual as exact (which a bare
    /// `sse <= reference * n * EPS` would do only for `sse == 0`, but which a
    /// non-finite reference would make arbitrary).
    #[test]
    fn a_degenerate_reference_only_admits_a_zero_residual() {
        for reference in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                ResidualFit::new(0.0, reference, FIXTURE_N).is_exact(),
                "no residual at all is exact regardless of the reference"
            );
            assert!(
                !ResidualFit::new(1e-20, reference, FIXTURE_N).is_exact(),
                "a positive residual against a {reference} reference has no \
                 scale to be negligible against"
            );
        }
    }

    /// The reference must be centered variation, which is what makes the
    /// verdict invariant to a mean offset in the response. An intercept absorbs
    /// the offset exactly, so `sse` does not move, while an uncentered
    /// `sum y^2` grows as `offset^2`.
    ///
    /// The figures are measured on a 400-sample design with a real residual
    /// (`rss = 1.60e-1`, `t ~ 5.75e3`): at `offset = 1e6` the uncentered
    /// reference lifts the threshold to `3.55e1`, two orders *above* that
    /// residual, so a genuine association is reported as a perfect fit. This is
    /// the same defect [`VariationScale`] was reshaped to a centered reference
    /// to eliminate, and this test exists because the first draft of
    /// [`coefficient_inference`] reintroduced it.
    #[test]
    fn the_reference_must_be_centered_or_an_offset_fakes_a_perfect_fit() {
        let rss = 1.604_790_935_162_083_7e-1;
        let n = 400;
        let centered = 1.328_337_500_000_000_2e4;
        // The uncentered reference at offset 1e6 is dominated by n * offset^2.
        let uncentered_at_1e6 = centered + n as f64 * 1e6 * 1e6;

        assert!(
            !ResidualFit::new(rss, centered, n).is_exact(),
            "against centered variation a real residual stays real"
        );
        assert!(
            ResidualFit::new(rss, uncentered_at_1e6, n).is_exact(),
            "this is the defect being guarded against: an uncentered reference \
             at a large offset swallows the same residual, so the accessor \
             feeding this type must supply centered variation"
        );
    }

    /// A `NaN` residual is not a small one. `sse <= threshold` is false for
    /// `NaN`, so it falls through to ordinary inference where the p-value
    /// helpers already report `NaN` for a non-finite statistic — an undefined
    /// test, rather than the most significant result possible. Asserted on both
    /// branches, since the degenerate-reference branch compares differently.
    #[test]
    fn a_nan_residual_is_not_called_exact() {
        assert!(!ResidualFit::new(f64::NAN, FIXTURE_S_YY, FIXTURE_N).is_exact());
        assert!(!ResidualFit::new(f64::NAN, 0.0, FIXTURE_N).is_exact());
    }

    /// The limit of `t = beta / se` as `se -> 0` carries the sign of `beta`, so
    /// the direction of an exact relationship survives into the statistic.
    #[test]
    fn the_exact_fit_statistic_carries_the_sign_of_the_slope() {
        let floor = PValueFloor::default();
        assert_eq!(exact_fit_inference(2.0, floor).0, f64::INFINITY);
        assert_eq!(exact_fit_inference(-2.0, floor).0, f64::NEG_INFINITY);
        // The p-value is the limit, raised to the floor.
        assert_eq!(exact_fit_inference(2.0, floor).1, f64::MIN_POSITIVE);
        assert_eq!(exact_fit_inference(2.0, PValueFloor::none()).1, 0.0);
    }

    /// `0 / 0` has neither sign nor magnitude, so an exact fit at a zero slope
    /// is the null verdict rather than infinite significance.
    #[test]
    fn an_exact_fit_at_a_zero_slope_reports_the_null_verdict() {
        let (statistic, p_value) = exact_fit_inference(0.0, PValueFloor::default());
        assert_eq!(statistic, 0.0);
        assert_eq!(p_value, 1.0);
    }
}
