use croaring::Bitmap;
use empiroar_regression::covariate_preflight::NullFitVerdict;
use empiroar_regression::irls_kernel::{bernoulli_deviance, fill_weighted_design};
use ndarray::{Array1, Array2, Zip};
use ndarray_linalg::{Inverse, Solve};

use super::glm::{calculate_weights, matrix_vector_mul, sigmoid};
use log::debug;
use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

mod information;
use information::{DegenerateFit, NullFitInformation};

/// Lightweight counters describing how often the IRLS rescue paths fire.
///
/// Only the rare/fallback paths increment these atomics, so they add no
/// measurable overhead to the standard convergent path. They are meant for
/// debug logging, regression tests, and future surfacing through the GWAS
/// metadata layer when desired.
static IRLS_RESCUE_INVOCATIONS: AtomicU64 = AtomicU64::new(0);
static IRLS_RESCUE_SUCCEEDED: AtomicU64 = AtomicU64::new(0);
static IRLS_NEAR_OPTIMUM_ACCEPTS: AtomicU64 = AtomicU64::new(0);
static IRLS_HARD_FAILURES: AtomicU64 = AtomicU64::new(0);

/// Snapshot of IRLS rescue counters. Test-only observability: the counters
/// below are incremented by the production IRLS path, but nothing outside the
/// unit tests reads the aggregate.
#[cfg(test)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IrlsRescueCounts {
    pub rescue_invocations: u64,
    pub rescue_succeeded: u64,
    pub near_optimum_accepts: u64,
    pub hard_failures: u64,
}

/// Snapshot the global IRLS rescue counters. These are cumulative across the
/// process lifetime; subtract two snapshots to measure rescue activity for a
/// specific window of work.
#[cfg(test)]
pub fn snapshot_irls_rescue_counts() -> IrlsRescueCounts {
    IrlsRescueCounts {
        rescue_invocations: IRLS_RESCUE_INVOCATIONS.load(Ordering::Relaxed),
        rescue_succeeded: IRLS_RESCUE_SUCCEEDED.load(Ordering::Relaxed),
        near_optimum_accepts: IRLS_NEAR_OPTIMUM_ACCEPTS.load(Ordering::Relaxed),
        hard_failures: IRLS_HARD_FAILURES.load(Ordering::Relaxed),
    }
}

/// Mapping from master sample indices to the dense storage layout used inside
/// a fitted null model.
///
/// Encodes a single invariant: `master_to_dense[master_idx] == usize::MAX`
/// means "not present in the dense fit"; any other value is a valid dense
/// index into the fit's `weights` / `residuals` / `firth_offset` arrays. The
/// dense indices are dense and contiguous within `[0, n_dense)`.
///
/// This collapses a duplicated pair of `Option<HashMap<usize,
/// usize>>` and `Option<Vec<usize>>` fields into a single value object owned
/// by the fit, with a Bitmap view used to detect partial LOCO coverage at
/// orchestrator level.
#[derive(Debug, Clone)]
pub struct DenseIndexMap {
    master_to_dense: Vec<usize>,
}

impl DenseIndexMap {
    /// Build a dense indexing from the dense-order list of master indices
    /// retained in the fit. `final_indices[dense_idx] = master_idx`. The
    /// returned `master_to_dense` is sized to `max(final_indices) + 1` and
    /// initialized with `usize::MAX` sentinels.
    pub fn from_dense_indices(final_indices: &[usize]) -> Self {
        let max_master_idx = final_indices.iter().copied().max().unwrap_or(0);
        let mut master_to_dense = vec![usize::MAX; max_master_idx + 1];
        for (dense_idx, &master_idx) in final_indices.iter().enumerate() {
            master_to_dense[master_idx] = dense_idx;
        }
        Self { master_to_dense }
    }

    /// Identity mapping for fits whose arrays are already laid out in master
    /// sample space (e.g. fits produced directly by `fit_logistic_null` with
    /// no upstream sample selection). `master_to_dense[i] == i` for `i in 0..n`.
    pub fn identity(n: usize) -> Self {
        let master_to_dense = (0..n).collect();
        Self { master_to_dense }
    }

    /// Dense index for a master index, or `None` if the master index falls
    /// outside the fit's coverage.
    #[inline]
    pub fn dense_for(&self, master_idx: usize) -> Option<usize> {
        self.master_to_dense
            .get(master_idx)
            .copied()
            .filter(|&d| d != usize::MAX)
    }

    /// Bitmap of master indices retained in the dense fit. This is the
    /// LOCO-present∩covariate-present∩phenotype-present set used by both BT
    /// and BT-Firth orchestrators to detect partial LOCO coverage by
    /// intersecting against the per-row eligible cohort.
    pub fn present_master_indices(&self) -> Bitmap {
        let mut bitmap = Bitmap::new();
        for (master_idx, &dense_idx) in self.master_to_dense.iter().enumerate() {
            if dense_idx != usize::MAX {
                bitmap.add(master_idx as u32);
            }
        }
        bitmap
    }

    /// Iterate over `(master_idx, dense_idx)` pairs for present samples in
    /// ascending master-index order. Used by setup loops that need both
    /// indices simultaneously.
    pub fn iter(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.master_to_dense
            .iter()
            .enumerate()
            .filter_map(|(master_idx, &dense_idx)| {
                if dense_idx == usize::MAX {
                    None
                } else {
                    Some((master_idx, dense_idx))
                }
            })
    }
}

/// Represents the result of fitting a null logistic model
/// Contains necessary components for downstream score tests
///
/// The null model is logit(p) = Xβ, where:
/// - X is the n_samples × n_covariates matrix of covariates
/// - β is the n_covariates × 1 vector of coefficients
/// - p is the n_samples × 1 vector of predicted probabilities
///
/// This structure contains the components needed to efficiently residualize genotypes
/// for score tests without refitting the null model for each variant.
///
/// No orthonormal covariate basis is stored. The fit keeps the p×p inverse
/// `(X'WX)^-1`; with covariates, the score path pairs it with `X'r` (computed
/// per projection over the null-fit samples with usable weight, `w > 1e-10`)
/// so a variant's score and information need only sums of `X'Wg`, `g'r` and
/// `g'Wg` over the nonzero-dosage set (carriers and mean-imputed missing
/// calls).
#[derive(Debug, Clone)]
pub struct LogisticNullFit {
    /// Residuals from null model: y - p, where:
    /// - y is the binary phenotype vector (0/1) of shape [n_samples]
    /// - p is the predicted probabilities from null model of shape [n_samples]
    ///
    /// These residuals represent the difference between observed and expected values
    /// under the null model. They will be used in score test numerator: g'(y-p)
    pub residuals: Array1<f64>,

    /// Weights from null model: w = p(1-p), where p are predicted probabilities
    /// Shape: [n_samples]
    ///
    /// These weights represent the variance of each observation under the null model.
    /// Note: Weights are always positive and typically between 0 and 0.25,
    /// reaching maximum of 0.25 when p = 0.5
    pub weights: Array1<f64>,

    /// Inverse of X'WX. Shape: [n_covariates, n_covariates] (e.g. 26×26 = 5KB).
    ///
    /// It defines the covariate projection of a genotype vector `g`:
    /// `a = inv_xt_w_x * X'Wg` and `g_res = g - X a`.
    ///
    /// With covariates, the score path never forms `g_res`. It evaluates the
    /// same projection from carrier sums as `U = g'r - a'X'r` and
    /// `V = g'Wg - (X'Wg)'a`. The SPA path forms `X a` over the projection set.
    /// An N×p orthonormal basis (337K×26) is never stored.
    pub inv_xt_w_x: Array2<f64>,

    /// Mapping from master sample indices to the dense storage layout used
    /// by `weights` / `residuals`. Production fits built by the null-model
    /// precompute path carry an ancestry-specific mapping; fits produced
    /// directly from `fit_logistic_null` carry an identity mapping
    /// (`DenseIndexMap::identity(n_samples)`) so consumers always have a
    /// concrete view of which master samples participate in the fit.
    pub dense_indexing: DenseIndexMap,

    /// How IRLS converged for this fit. Lets callers distinguish a clean fit
    /// from a converged-but-degenerate (quasi-separated) one.
    pub diagnostics: NullFitDiagnostics,

    /// Which columns of the run-wide design matrix this fit was built on, in
    /// ascending order, when covariate preflight dropped one or more columns to
    /// remediate the pair. `None` is the identity design (every column kept) —
    /// the byte-identical default for flag-off and healthy pairs. The score-path
    /// projection reads this to gather the same columns out of the full covariate
    /// matrix, keeping its covariate rows dimensionally matched to `inv_xt_w_x`.
    pub kept_columns: Option<Vec<usize>>,
}

impl fmt::Display for LogisticNullFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "LogisticNullFit {{ n_samples: {} }}",
            self.residuals.len()
        )
    }
}

/// Diagnostics describing how a successful IRLS fit reached convergence.
///
/// A returned [`LogisticNullFit`] has positive weights (collapse is a hard
/// error), so these fields distinguish a clean fit from a converged-but-
/// degenerate one. `rescue_used` and `near_optimum_accepted` mark the fallback
/// paths a quasi-separated design tends to take; `max_weight` quantifies how
/// close the converged fit sits to weight collapse.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NullFitDiagnostics {
    /// Largest null-fit weight `max p(1-p)` at the converged beta. Strictly
    /// positive on a successful fit; values near zero mark a near-degenerate
    /// design.
    pub max_weight: f64,
    /// Set when the Levenberg-Marquardt damped rescue produced the accepted
    /// step at any iteration — a hallmark of quasi-separated designs.
    pub rescue_used: bool,
    /// Set when convergence was declared via the relaxed near-optimum
    /// acceptance rather than `max|score| < tol`.
    pub near_optimum_accepted: bool,
    /// IRLS iterations executed before convergence.
    pub iterations: usize,
}

/// Error type for logistic null model fitting operations.
///
/// Each variant is a distinct statistical or structural failure mode; callers
/// classify by matching variants, never by inspecting `Display` text.
#[derive(Debug)]
pub enum NullFitError {
    /// `(X'WX)` was singular or numerically not invertible (rank-deficient
    /// design).
    InversionError(String),
    /// Hard IRLS failure with collapsed weights and no rescue direction
    /// (perfect or near-perfect separation).
    PerfectSeparation(String),
    /// IRLS failed to converge for reasons not attributable to a single column
    /// (score-norm divergence or step-halving exhaustion).
    NonConvergence(String),
    /// Input dimensions were malformed.
    DimensionError(String),
    /// Response was constant (all values identical); carries the constant value.
    ConstantResponse(f64),
    /// IRLS converged, but the fitted probabilities sit so close to 0 or 1
    /// that the fit has almost no information left for a score test.
    Degenerate(DegenerateFit),
}

impl fmt::Display for NullFitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NullFitError::InversionError(msg) => write!(f, "Matrix inversion error: {}", msg),
            // Separation and non-convergence keep the "Model fitting error"
            // prefix so error-ledger detail strings stay stable.
            NullFitError::PerfectSeparation(msg) | NullFitError::NonConvergence(msg) => {
                write!(f, "Model fitting error: {}", msg)
            }
            NullFitError::DimensionError(msg) => write!(f, "Dimension mismatch: {}", msg),
            NullFitError::ConstantResponse(val) => {
                write!(f, "Response is constant (all values = {})", val)
            }
            NullFitError::Degenerate(fit) => write!(f, "Degenerate null model: {fit}"),
        }
    }
}

impl Error for NullFitError {}

/// Reduce this fitter's outcome to the fitter-agnostic
/// [`NullFitVerdict`](empiroar_regression::covariate_preflight::NullFitVerdict)
/// the covariate-preflight engine classifies.
///
/// This is the sole mapping site between the two taxonomies, and the `match` is
/// exhaustive on purpose: a new [`NullFitError`] variant fails to compile here
/// until it is deliberately mapped, so the taxonomies cannot drift.
pub fn null_fit_verdict(fit_result: &Result<LogisticNullFit, NullFitError>) -> NullFitVerdict {
    match fit_result {
        Err(NullFitError::InversionError(_)) => NullFitVerdict::Singular,
        Err(NullFitError::PerfectSeparation(_)) => NullFitVerdict::Separated,
        Err(NullFitError::NonConvergence(_)) => NullFitVerdict::NonConvergent,
        Err(NullFitError::ConstantResponse(_)) => NullFitVerdict::ConstantResponse,
        Err(NullFitError::DimensionError(_)) => NullFitVerdict::Malformed,
        Err(NullFitError::Degenerate(_)) => NullFitVerdict::Degenerate,
        Ok(fit) => NullFitVerdict::Converged {
            max_weight: fit.diagnostics.max_weight,
            rescue_used: fit.diagnostics.rescue_used,
            near_optimum_accepted: fit.diagnostics.near_optimum_accepted,
        },
    }
}

/// Fit null logistic model using IRLS algorithm.
///
/// On success returns the converged probabilities, weights, and a
/// [`NullFitDiagnostics`] snapshot describing how convergence was reached
/// (rescue usage, near-optimum acceptance, iteration count, final max weight).
fn fit_null_model(
    y: &Array1<f64>,
    x: &Array2<f64>,
    offset: Option<&Array1<f64>>,
) -> Result<(Array1<f64>, Array1<f64>, NullFitDiagnostics), NullFitError> {
    if y.len() != x.nrows() {
        return Err(NullFitError::DimensionError(format!(
            "Sample size mismatch: y has {} rows but X has {} rows",
            y.len(),
            x.nrows()
        )));
    }

    let y_min = y.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    let y_max = y.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));

    if (y_max - y_min).abs() < 1e-10 {
        return Err(NullFitError::ConstantResponse(y_min));
    }

    let n_samples = y.len();
    let n_covars = x.ncols();

    // Start the intercept at logit(mean y) - mean(offset), so the initial
    // linear predictor is centred at logit(mean y) under nonzero LOCO offsets. Without
    // this shift the IRLS starts off-centre and a non-MLE iterate can be
    // returned, which biases beta toward zero on cancellation-heavy variants.
    let n_ones = y.iter().filter(|&&yi| yi > 0.5).count() as f64;
    let prop_ones = n_ones / (n_samples as f64);
    let logit_mean_y = if prop_ones > 0.0 && prop_ones < 1.0 {
        (prop_ones / (1.0 - prop_ones)).ln()
    } else {
        0.0
    };
    let offset_mean = match offset {
        Some(off) if !off.is_empty() => off.iter().sum::<f64>() / off.len() as f64,
        _ => 0.0,
    };
    let mut beta = Array1::<f64>::zeros(n_covars);
    beta[0] = logit_mean_y - offset_mean;

    // Newton-Raphson (IRLS) for logistic regression with offset:
    //   * Newton step delta = (X'WX)^-1 * X'(y - p)
    //   * step-halving keeps probabilities strictly in (0, 1) and prefers
    //     deviance-decreasing updates. A tiny relative FP slack accepts
    //     no-change-within-rounding steps near the MLE; an LM-style damped
    //     rescue handles cases where the unmodified Newton step cannot make
    //     progress; and a final "near-optimum acceptance" prevents a hard
    //     failure when the score norm is already below a relaxed threshold.
    //   * Newton directions are max-step clamped before line search, to guard
    //     against large swings in one iteration.
    //   * consecutive score-norm increases trigger an early failure guard.
    //   * stop when max|score| < tol.
    //   * return the (p, w) at the converged beta. Tracking a "best by score
    //     norm" iterate returned a stale earlier state whose probabilities
    //     were closer to 0.5, which inflated downstream Fisher information.
    const MAX_ITER: usize = 50;
    const MAX_STEP_HALVING: usize = 25;
    /// If neither the standard Newton step nor the damped rescue can find a
    /// deviance-decreasing update, but the gradient is already this small,
    /// accept the current iterate as effectively converged. This is several
    /// orders of magnitude looser than `tol` and only fires on the fallback
    /// path; in practice it lets IRLS exit cleanly when subsequent steps
    /// would only flip noise bits in the deviance.
    const NEAR_OPTIMUM_TOL: f64 = 1e-5;
    /// Threshold below which the largest null-fit weight is treated as
    /// "weights have collapsed". When this fires, we skip the unmodified
    /// Newton step (whose direction is dominated by noise) and route
    /// directly to the damped rescue. Only if both rescue and near-optimum
    /// acceptance fail do we surface a perfect-separation error.
    const COLLAPSED_WEIGHT_THRESHOLD: f64 = 1e-6;
    /// Maximum absolute entry allowed in a Newton step direction before line
    /// search, to avoid large jumps.
    const MAX_NEWTON_STEP_ABS: f64 = 25.0;
    /// Consecutive score-norm increases before we abort early on a
    /// pathological trajectory.
    const MAX_CONSECUTIVE_SCORE_INCREASES: usize = 25;
    let tol = 1e-8;

    let x_t = x.t();

    let mut eta_init = matrix_vector_mul(x, &beta);
    if let Some(off) = offset {
        eta_init += off;
    }
    let mut p = sigmoid(&eta_init);
    let mut w = calculate_weights(&p);
    let mut dev_old = bernoulli_deviance(y.view(), p.view());
    drop(eta_init);

    // Reused per IRLS iteration as `wx[i, j] = x[i, j] * w[i]`. Pre-allocating
    // once and refilling in place avoids an `n_samples × n_covars` allocation
    // on every iteration, which dominates the inner loop at production
    // sample counts. The fill itself lives in `empiroar_regression::irls_kernel`
    // so this fitter and `logistic_irls` share one implementation.
    let mut wx = Array2::<f64>::zeros((n_samples, n_covars));

    let mut converged = false;
    let mut score_increase_streak = 0usize;
    let mut prev_score_norm = f64::INFINITY;
    // Per-fit diagnostic accumulators, scoped to this single fit.
    let mut rescue_used = false;
    let mut near_optimum_accepted = false;
    let mut iterations = 0usize;
    for iter_idx in 0..MAX_ITER {
        iterations = iter_idx + 1;
        let residual = y - &p;
        let score = x_t.dot(&residual);
        let score_norm = score.iter().fold(0.0_f64, |acc: f64, &x| acc.max(x.abs()));
        if score_norm < tol {
            converged = true;
            break;
        }
        if score_norm > prev_score_norm {
            score_increase_streak += 1;
        } else {
            score_increase_streak = 0;
        }
        if score_increase_streak > MAX_CONSECUTIVE_SCORE_INCREASES {
            IRLS_HARD_FAILURES.fetch_add(1, Ordering::Relaxed);
            if let Some(degenerate) = degenerate_iterate(y, x, offset, &beta, &w) {
                return Err(degenerate);
            }
            return Err(NullFitError::NonConvergence(format!(
                "IRLS score norm increased for {score_increase_streak} consecutive iterations (iter={iter_idx}, score_norm={score_norm:.2e}, prev_score_norm={prev_score_norm:.2e})"
            )));
        }

        let max_weight = w.iter().fold(0.0_f64, |max, &x| f64::max(max, x));
        let weights_collapsed = max_weight < COLLAPSED_WEIGHT_THRESHOLD;

        fill_weighted_design(wx.view_mut(), x.view(), w.view());
        let info = x_t.dot(&wx);

        // When weights are healthy, attempt the standard Newton step first.
        // If they have collapsed, the unmodified `(X'WX)^-1 X'(y-p)` step
        // is dominated by noise and almost certainly cannot decrease the
        // deviance, so we skip it and fall through to the damped rescue.
        let main_attempt = if weights_collapsed {
            None
        } else {
            let primary_delta = solve_newton_step(&info, &score, n_covars).map(|mut delta| {
                clamp_step_in_place(&mut delta, MAX_NEWTON_STEP_ABS);
                delta
            });
            primary_delta.as_ref().and_then(|delta| {
                try_step_halving_along_direction(
                    &beta,
                    delta,
                    x,
                    y,
                    offset,
                    dev_old,
                    MAX_STEP_HALVING,
                )
            })
        };

        let chosen = match main_attempt {
            Some(state) => Some(state),
            None => {
                IRLS_RESCUE_INVOCATIONS.fetch_add(1, Ordering::Relaxed);
                let rescue = try_damped_rescue_step(
                    &beta,
                    &score,
                    &info,
                    n_covars,
                    x,
                    y,
                    offset,
                    dev_old,
                    MAX_STEP_HALVING,
                    MAX_NEWTON_STEP_ABS,
                );
                if rescue.is_some() {
                    rescue_used = true;
                    IRLS_RESCUE_SUCCEEDED.fetch_add(1, Ordering::Relaxed);
                    debug!(
                        "IRLS rescue: damped Newton accepted at iter {} (score_norm={:.2e}, max_weight={:.2e})",
                        iter_idx, score_norm, max_weight
                    );
                }
                rescue
            }
        };

        match chosen {
            Some(state) => {
                beta = state.beta;
                p = state.p;
                w = state.w;
                dev_old = state.dev;
                prev_score_norm = score_norm;
            }
            None => {
                if score_norm < NEAR_OPTIMUM_TOL {
                    near_optimum_accepted = true;
                    IRLS_NEAR_OPTIMUM_ACCEPTS.fetch_add(1, Ordering::Relaxed);
                    debug!(
                        "IRLS near-optimum acceptance at iter {}: score_norm={:.2e} < {:.0e}",
                        iter_idx, score_norm, NEAR_OPTIMUM_TOL
                    );
                    converged = true;
                    break;
                }
                IRLS_HARD_FAILURES.fetch_add(1, Ordering::Relaxed);
                if weights_collapsed {
                    return Err(NullFitError::PerfectSeparation(format!(
                        "Perfect separation detected (weights near zero, no rescue direction at iter={iter_idx}, score_norm={score_norm:.2e})"
                    )));
                }
                if let Some(degenerate) = degenerate_iterate(y, x, offset, &beta, &w) {
                    return Err(degenerate);
                }
                return Err(NullFitError::NonConvergence(format!(
                    "IRLS step-halving failed to find a deviance-decreasing step (iter={iter_idx}, score_norm={score_norm:.2e})"
                )));
            }
        }
    }

    if !converged {
        debug!("IRLS reached MAX_ITER without score < tol; returning current state");
    }

    // Final separation diagnostic: if the converged fit has all-collapsed
    // weights, every downstream score test against this fit would carry
    // zero information. Surfacing the separation here lets callers route to
    // Fisher-exact-style fallbacks instead of materialising a useless fit.
    let final_max_weight = w.iter().fold(0.0_f64, |max, &x| f64::max(max, x));
    if final_max_weight < COLLAPSED_WEIGHT_THRESHOLD {
        return Err(NullFitError::PerfectSeparation(format!(
            "Perfect separation detected (final max_weight={:.2e})",
            final_max_weight
        )));
    }

    if let Some(degenerate) = degenerate_iterate(y, x, offset, &beta, &w) {
        return Err(degenerate);
    }

    let diagnostics = NullFitDiagnostics {
        max_weight: final_max_weight,
        rescue_used,
        near_optimum_accepted,
        iterations,
    };

    Ok((p, w, diagnostics))
}

/// `Some(NullFitError::Degenerate)` when the iterate `(beta, w)` keeps almost
/// no information for a score test. Checked on convergence and before any
/// non-convergence error, so how IRLS stopped does not decide whether a
/// collapsed fit is reported as degenerate.
fn degenerate_iterate(
    y: &Array1<f64>,
    x: &Array2<f64>,
    offset: Option<&Array1<f64>>,
    beta: &Array1<f64>,
    w: &Array1<f64>,
) -> Option<NullFitError> {
    let information = NullFitInformation::measure(y, w);
    debug!(
        "Null fit information: ratio={:.3e}, collapsed_weight_share={:.3}",
        information.information_ratio, information.collapsed_weight_share
    );
    if !information.is_degenerate() {
        return None;
    }
    let mut eta = matrix_vector_mul(x, beta);
    if let Some(off) = offset {
        eta += off;
    }
    Some(NullFitError::Degenerate(DegenerateFit::explain(
        information,
        x,
        beta,
        &eta,
    )))
}

/// State produced by an accepted IRLS step. Held briefly to commit back to
/// the outer `(beta, p, w, dev_old)` after the helper returns.
struct IrlsStepState {
    beta: Array1<f64>,
    p: Array1<f64>,
    w: Array1<f64>,
    dev: f64,
}

/// Solve the Newton step `H * delta = score`. On a singular factorisation,
/// retry once with a tiny diagonal jitter that preserves the search
/// direction; deeper rescue (damped retry) is handled by the caller.
fn solve_newton_step(
    info: &Array2<f64>,
    score: &Array1<f64>,
    n_covars: usize,
) -> Option<Array1<f64>> {
    if let Ok(delta) = info.clone().solve_into(score.clone()) {
        return Some(delta);
    }
    let mut info_retry = info.clone();
    for i in 0..n_covars {
        info_retry[[i, i]] += 1e-12 * info_retry[[i, i]].abs().max(1.0);
    }
    info_retry.solve_into(score.clone()).ok()
}

/// Step-halving along a fixed Newton direction. The standard rule is
/// "deviance must not increase"; we additionally allow a tiny relative FP
/// slack so that near the MLE, a step that is bit-for-bit equal in deviance
/// up to rounding is still accepted. This avoids spurious failures on
/// well-converged designs where consecutive deviances differ only in the
/// last few significant digits.
#[inline]
fn try_step_halving_along_direction(
    beta: &Array1<f64>,
    delta: &Array1<f64>,
    x: &Array2<f64>,
    y: &Array1<f64>,
    offset: Option<&Array1<f64>>,
    dev_old: f64,
    max_halving: usize,
) -> Option<IrlsStepState> {
    let dev_slack = 1e-12 * dev_old.abs().max(1.0);
    let mut step = 1.0_f64;
    for _ in 0..max_halving {
        let new_beta = beta + &(delta * step);
        let mut new_eta = matrix_vector_mul(x, &new_beta);
        if let Some(off) = offset {
            new_eta += off;
        }
        let new_p = sigmoid(&new_eta);
        if new_p.iter().all(|&pi| pi > 0.0 && pi < 1.0) {
            let new_dev = bernoulli_deviance(y.view(), new_p.view());
            if new_dev <= dev_old + dev_slack {
                let new_w = calculate_weights(&new_p);
                return Some(IrlsStepState {
                    beta: new_beta,
                    p: new_p,
                    w: new_w,
                    dev: new_dev,
                });
            }
        }
        step *= 0.5;
        if step < 1e-12 {
            break;
        }
    }
    None
}

/// Levenberg-Marquardt-style rescue step. When the unmodified Newton step
/// cannot produce a deviance-decreasing update, retry with growing Tikhonov
/// damping on the information matrix. Two damping levels are sufficient for
/// the cases we observe in practice and keep total worst-case work bounded
/// per IRLS iteration. The damping shrinks the effective step and biases
/// the direction toward steepest descent, which usually unsticks step
/// halving without changing the converged solution.
fn try_damped_rescue_step(
    beta: &Array1<f64>,
    score: &Array1<f64>,
    info: &Array2<f64>,
    n_covars: usize,
    x: &Array2<f64>,
    y: &Array1<f64>,
    offset: Option<&Array1<f64>>,
    dev_old: f64,
    max_halving: usize,
    max_step_abs: f64,
) -> Option<IrlsStepState> {
    let trace_per_dim =
        (0..n_covars).map(|i| info[[i, i]].abs()).sum::<f64>() / (n_covars as f64).max(1.0);
    let trace_per_dim = trace_per_dim.max(1.0);
    for &lambda_scale in &[1e-3_f64, 1e-1_f64] {
        let mut info_d = info.clone();
        let lambda = lambda_scale * trace_per_dim;
        for i in 0..n_covars {
            info_d[[i, i]] += lambda;
        }
        let delta = match info_d.solve_into(score.clone()) {
            Ok(d) => d,
            Err(_) => continue,
        };
        let mut delta = delta;
        clamp_step_in_place(&mut delta, max_step_abs);
        if let Some(state) =
            try_step_halving_along_direction(beta, &delta, x, y, offset, dev_old, max_halving)
        {
            return Some(state);
        }
    }
    None
}

/// Clamp a Newton direction to a configured max absolute coefficient value.
/// This is cheap (`O(p)`) and keeps IRLS updates in a stable region before
/// line search, especially for quasi-separated designs.
#[inline]
fn clamp_step_in_place(step: &mut Array1<f64>, max_abs: f64) {
    let current_max = step.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    if current_max > max_abs {
        let scale = max_abs / current_max;
        *step *= scale;
    }
}

/// Fit a null logistic model and prepare components for score test
pub fn fit_logistic_null(
    phenotypes: &Array1<f64>,
    covariates: &Array2<f64>,
    offset: Option<&Array1<f64>>,
) -> Result<LogisticNullFit, NullFitError> {
    // Validate inputs
    let n_samples = phenotypes.len();

    // Verify intercept column
    if covariates.ncols() < 1 {
        return Err(NullFitError::DimensionError(
            "Covariate matrix must include at least intercept column".to_string(),
        ));
    }

    // Verify first column is intercept
    for i in 0..n_samples {
        if (covariates[[i, 0]] - 1.0).abs() > 1e-10 {
            return Err(NullFitError::DimensionError(
                "First column of covariate matrix must be intercept (all 1's)".to_string(),
            ));
        }
    }

    if covariates.nrows() != n_samples {
        return Err(NullFitError::DimensionError(format!(
            "Sample size mismatch: phenotypes ({}) vs covariates ({})",
            n_samples,
            covariates.nrows()
        )));
    }
    if let Some(off) = offset {
        if off.len() != n_samples {
            return Err(NullFitError::DimensionError(format!(
                "Offset length ({}) must match sample size ({})",
                off.len(),
                n_samples
            )));
        }
    }

    // Ensure arrays are in standard layout for BLAS operations
    let phenotypes = if !phenotypes.is_standard_layout() {
        phenotypes.to_owned()
    } else {
        phenotypes.clone()
    };

    let covariates = if !covariates.is_standard_layout() {
        Array2::from_shape_vec(covariates.dim(), covariates.iter().copied().collect()).unwrap()
    } else {
        covariates.clone()
    };

    let (predictions, weights, diagnostics) = fit_null_model(&phenotypes, &covariates, offset)?;

    let residuals = phenotypes - &predictions;

    // sqrt(W) builds Z = sqrt(W) X so that X'WX = Z'Z. Weights <= 1e-10 are
    // zeroed, which removes those samples from X'WX.
    let sqrt_weights = weights.mapv(|w| if w > 1e-10 { w.sqrt() } else { 0.0 });

    // Build the weighted covariate matrix Z = sqrt(W) * X via row broadcasting,
    // so that X'WX = Z'Z. No orthonormal basis of Z is formed. The N x p
    // weighted design is allocated once per fit.
    let mut z_weighted = Array2::<f64>::zeros(covariates.dim());
    Zip::from(z_weighted.outer_iter_mut())
        .and(covariates.outer_iter())
        .and(&sqrt_weights)
        .for_each(|mut z_row, x_row, &sw_i| {
            Zip::from(&mut z_row).and(&x_row).for_each(|zv, &xv| {
                *zv = xv * sw_i;
            });
        });

    // Compute X'WX = (sqrt(W) X)^T (sqrt(W) X) into a 26 x 26 (or so) matrix
    // and invert. Storing only the inverse avoids the 337K x 26 orthonormal
    // basis a naive QR factorization would emit.
    let z_t = z_weighted.t();
    let xt_w_x = z_t.dot(&z_weighted);

    // Step 3: Invert X'WX to get (X'WX)^(-1)
    let inv_xt_w_x = match xt_w_x.inv() {
        Ok(inv) => inv,
        Err(e) => {
            return Err(NullFitError::InversionError(format!(
                "Failed to invert X'WX matrix: {}",
                e
            )))
        }
    };

    debug!(
        "Computed (X'WX)^(-1): {} × {} matrix (~{}KB vs ~{}MB for orthonormal basis)",
        inv_xt_w_x.nrows(),
        inv_xt_w_x.ncols(),
        (inv_xt_w_x.len() * 8) / 1024,
        (n_samples * covariates.ncols() * 8) / 1024 / 1024
    );

    Ok(LogisticNullFit {
        residuals,
        weights,
        inv_xt_w_x,
        dense_indexing: DenseIndexMap::identity(n_samples),
        diagnostics,
        // This low-level fitter fits whatever `covariates` it is handed and has
        // no view of the run-wide design matrix, so it cannot name the kept
        // columns in design coordinates. The standard-null wrapper, which knows
        // whether a reduced design was applied, sets this; here it is identity.
        kept_columns: None,
    })
}

#[cfg(test)]
mod irls_robustness_tests {
    use super::*;

    /// Build a synthetic logistic-regression design with a deterministic
    /// pseudo-random Bernoulli response. Mirrors the kind of design used in
    /// downstream score-test gold-standard tests. Requires `n_covariates >= 4`
    /// so the periodic basis (intercept, linear, sin, cos) always fits.
    fn synthetic_logistic_design(
        n_samples: usize,
        n_covariates: usize,
        eta_fn: impl Fn(usize, &Array2<f64>) -> f64,
    ) -> (Array1<f64>, Array2<f64>) {
        assert!(
            n_covariates >= 4,
            "synthetic_logistic_design requires at least 4 covariates"
        );
        let mut x = Array2::<f64>::zeros((n_samples, n_covariates));
        for i in 0..n_samples {
            x[[i, 0]] = 1.0;
            let t = (i as f64) / (n_samples as f64);
            x[[i, 1]] = t;
            x[[i, 2]] = (2.0 * std::f64::consts::PI * t).sin();
            x[[i, 3]] = (2.0 * std::f64::consts::PI * t).cos();
            if n_covariates > 4 {
                x[[i, 4]] = if i % 2 == 0 { 1.0 } else { 0.0 };
            }
            if n_covariates > 5 {
                x[[i, 5]] = ((i % 17) as f64) / 16.0;
            }
        }
        let mut y = Array1::<f64>::zeros(n_samples);
        for i in 0..n_samples {
            let eta = eta_fn(i, &x);
            let p = 1.0 / (1.0 + (-eta).exp());
            let u = ((i * 37 + 11) % 1000) as f64 / 1000.0;
            y[i] = if u < p { 1.0 } else { 0.0 };
        }
        (y, x)
    }

    /// This fitter's local two-log `bernoulli_deviance` was replaced by the
    /// shared `empiroar_regression::irls_kernel` one, which takes a one-log fast
    /// path for exact 0/1 responses. Step-halving accepts a step on a bare
    /// `new_dev <= dev_old + 1e-12 * |dev_old|` comparison, so any drift between
    /// the two forms could flip an accept/reject and silently move the converged
    /// fit. Phenotypes here are always exactly 0/1, and on that domain the fast
    /// path is bit-identical rather than merely close -- assert exact equality
    /// against the pre-refactor expression so a future edit to either arm that
    /// breaks that property fails here instead of perturbing GWAS betas.
    #[test]
    fn shared_deviance_kernel_is_bit_identical_to_prior_two_log_form() {
        fn prior_two_log_form(y: &Array1<f64>, p: &Array1<f64>) -> f64 {
            let mut acc = 0.0_f64;
            for (yi, pi) in y.iter().zip(p.iter()) {
                let pi_safe = pi.clamp(1e-15, 1.0 - 1e-15);
                acc += yi * pi_safe.ln() + (1.0 - yi) * (1.0 - pi_safe).ln();
            }
            -2.0 * acc
        }

        let (y, x) = synthetic_logistic_design(2000, 6, |i, x| {
            0.5 * x[[i, 1]] + 0.2 * x[[i, 2]] - 0.3 * x[[i, 5]]
        });
        let fit = fit_logistic_null(&y, &x, None).expect("design should fit");

        // Evaluate at the converged probabilities (recovered from `residuals =
        // y - p`), which is where step-halving does its comparisons and where
        // the arms must agree most precisely.
        let p = &y - &fit.residuals;
        assert_eq!(
            bernoulli_deviance(y.view(), p.view()),
            prior_two_log_form(&y, &p),
            "shared deviance kernel must reproduce the prior form exactly on 0/1 responses"
        );
    }

    #[test]
    fn fit_logistic_null_converges_on_well_conditioned_design() {
        let (y, x) = synthetic_logistic_design(2000, 4, |i, x| 0.5 * x[[i, 1]] + 0.2 * x[[i, 2]]);
        let fit = fit_logistic_null(&y, &x, None).expect("well-conditioned design should fit");
        assert_eq!(fit.weights.len(), y.len());
        let any_positive = fit.weights.iter().any(|&w| w > 0.01);
        assert!(any_positive, "expected non-trivial null-fit weights");
    }

    #[test]
    fn fit_logistic_null_recovers_under_fp_noise_near_optimum() {
        // Design that triggers the strict-monotone failure: 5000
        // samples, six covariates including periodic terms. Without the
        // FP-tolerant acceptance and rescue paths this design returned
        // `IRLS step-halving failed to find a deviance-decreasing step` from
        // a non-trivial fraction of starts.
        let (y, x) = synthetic_logistic_design(5000, 6, |i, x| {
            0.5 * x[[i, 1]] + 0.2 * x[[i, 2]] - 0.3 * x[[i, 5]]
        });
        // `Ok` is itself the no-hard-failure assertion: every site that bumps
        // `IRLS_HARD_FAILURES` returns `Err` on the same path, so a successful
        // fit cannot have recorded a hard failure. Comparing snapshots of the
        // process-global counters would instead observe increments from tests
        // running concurrently in this binary, which made this test flaky.
        let fit = fit_logistic_null(&y, &x, None)
            .expect("rescue path should keep this design convergent");
        assert_eq!(fit.weights.len(), y.len());
    }

    #[test]
    fn fit_logistic_null_rejects_constant_response() {
        let (_, x) = synthetic_logistic_design(200, 4, |_, _| 0.0);
        let y = Array1::<f64>::zeros(200);
        let result = fit_logistic_null(&y, &x, None);
        match result {
            Err(NullFitError::ConstantResponse(v)) => assert_eq!(v, 0.0),
            other => panic!("expected ConstantResponse, got {other:?}"),
        }
    }

    #[test]
    fn display_prefix_is_shared_across_fit_error_variants() {
        // Separation and non-convergence share the "Model fitting error" prefix
        // so error-ledger detail strings stay stable; the other variants keep
        // their distinct prefixes.
        assert_eq!(
            NullFitError::InversionError("Failed to invert X'WX matrix: bad".into()).to_string(),
            "Matrix inversion error: Failed to invert X'WX matrix: bad"
        );
        assert_eq!(
            NullFitError::PerfectSeparation(
                "Perfect separation detected (final max_weight=1.00e-9)".into()
            )
            .to_string(),
            "Model fitting error: Perfect separation detected (final max_weight=1.00e-9)"
        );
        assert_eq!(
            NullFitError::NonConvergence("IRLS step-halving failed".into()).to_string(),
            "Model fitting error: IRLS step-halving failed"
        );
        assert_eq!(
            NullFitError::DimensionError("oops".into()).to_string(),
            "Dimension mismatch: oops"
        );
        assert_eq!(
            NullFitError::ConstantResponse(0.0).to_string(),
            "Response is constant (all values = 0)"
        );
    }

    #[test]
    fn successful_fit_reports_healthy_diagnostics() {
        // A well-conditioned design converges cleanly with positive weights and
        // no need for the rescue/near-optimum fallback paths.
        let (y, x) = synthetic_logistic_design(2000, 4, |i, x| 0.5 * x[[i, 1]] + 0.2 * x[[i, 2]]);
        let fit = fit_logistic_null(&y, &x, None).expect("well-conditioned design should fit");
        assert!(
            fit.diagnostics.max_weight > 0.0,
            "expected a positive max weight, got {}",
            fit.diagnostics.max_weight
        );
        assert!(
            fit.diagnostics.iterations >= 1,
            "expected at least one IRLS iteration recorded"
        );
    }

    /// 69 cases in 1516 samples, with LOCO offsets of magnitude 10 to 16 that
    /// put every sample on its own label. The largest weight stays above the
    /// hard collapse threshold and IRLS converges, because every residual is
    /// already tiny, but `sum(w)` is a sliver of an intercept-only fit's.
    #[test]
    fn offsets_that_pin_every_label_are_refused_as_degenerate() {
        let (_, x) = synthetic_logistic_design(1516, 4, |_, _| 0.0);
        let y = Array1::from_shape_fn(1516, |i| f64::from(u8::from(i < 69)));
        let offset = Array1::from_shape_fn(1516, |i| {
            let magnitude = 10.0 + 6.0 * ((i * 37 + 11) % 100) as f64 / 100.0;
            if i < 69 {
                magnitude
            } else {
                -magnitude
            }
        });

        match fit_logistic_null(&y, &x, Some(&offset)) {
            Err(NullFitError::Degenerate(fit)) => {
                let information = fit.information();
                assert!(information.information_ratio < 1e-3, "{fit}");
                assert!(information.collapsed_weight_share > 0.99, "{fit}");
            }
            other => panic!("expected a degenerate fit, got {other:?}"),
        }
    }

    /// Larger offsets that pin every label only collapse the fit further, so
    /// none may escape as a plain non-convergence. At these magnitudes IRLS
    /// can stop on the step-halving guard before converging.
    #[test]
    fn offsets_that_pin_every_label_are_refused_at_every_magnitude() {
        let n = 200;
        let x = Array2::from_shape_fn((n, 2), |(i, j)| if j == 0 { 1.0 } else { i as f64 });
        let y = Array1::from_shape_fn(n, |i| f64::from(u8::from(i % 10 == 0)));
        for magnitude in [14.0, 18.0, 22.0, 26.0, 30.0, 40.0] {
            let offset = y.mapv(|yi| if yi > 0.5 { magnitude } else { -magnitude });
            match fit_logistic_null(&y, &x, Some(&offset)) {
                Err(NullFitError::Degenerate(_) | NullFitError::PerfectSeparation(_)) => {}
                other => panic!("magnitude {magnitude}: expected an unusable fit, got {other:?}"),
            }
        }
    }

    /// A covariate at OR 33 per SD is strong but leaves most of the information
    /// an intercept-only fit has, so the fit is kept.
    #[test]
    fn a_strong_covariate_keeps_enough_information() {
        let (y, x) = synthetic_logistic_design(5000, 4, |i, x| -3.0 + 12.0 * (x[[i, 1]] - 0.5));
        let fit = fit_logistic_null(&y, &x, None).expect("strong covariate design fits");
        let information = NullFitInformation::measure(&y, &fit.weights);
        assert!(information.information_ratio > 0.3, "{information:?}");
        assert!(information.collapsed_weight_share < 0.2, "{information:?}");
    }

    /// A rare trait (under 1%) whose risk rises tenfold per SD of a covariate.
    /// Most samples sit far below the case fraction, but not below 1% of it,
    /// so the fit is kept.
    #[test]
    fn a_rare_trait_with_a_strong_covariate_keeps_enough_information() {
        let (y, x) = synthetic_logistic_design(20_000, 4, |i, x| -7.5 + 8.0 * (x[[i, 1]] - 0.5));
        let fit = fit_logistic_null(&y, &x, None).expect("rare trait design fits");
        let information = NullFitInformation::measure(&y, &fit.weights);
        assert!(y.sum() < 0.01 * y.len() as f64, "cases: {}", y.sum());
        assert!(information.information_ratio > 0.3, "{information:?}");
        assert!(information.collapsed_weight_share < 0.2, "{information:?}");
    }

    #[test]
    fn a_small_healthy_cohort_keeps_enough_information() {
        let n = 40;
        let x = Array2::from_shape_fn(
            (n, 2),
            |(i, j)| if j == 0 { 1.0 } else { i as f64 / n as f64 },
        );
        let y = Array1::from_shape_fn(n, |i| f64::from(u8::from(i % 3 == 0)));
        let fit = fit_logistic_null(&y, &x, None).expect("small cohort fits");
        let information = NullFitInformation::measure(&y, &fit.weights);
        assert!(information.information_ratio > 0.3, "{information:?}");
        assert_eq!(information.collapsed_weight_share, 0.0, "{information:?}");
    }

    /// LOCO offsets with SD 2.5 that carry the true polygenic signal, so the
    /// response was drawn from them. That is a well-calibrated Level 1 model
    /// with large offsets, not an overfit one, and the fit is kept.
    #[test]
    fn large_calibrated_loco_offsets_keep_enough_information() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(11);
        let mut standard_normal = || {
            let u1: f64 = rng.gen::<f64>().max(f64::MIN_POSITIVE);
            let u2: f64 = rng.gen();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        };
        let n = 5000;
        let offset = Array1::from_shape_fn(n, |_| 2.5 * standard_normal());
        let (y, x) = synthetic_logistic_design(n, 4, |i, _| -3.0 + offset[i]);

        let fit = fit_logistic_null(&y, &x, Some(&offset)).expect("calibrated offsets fit");
        let information = NullFitInformation::measure(&y, &fit.weights);
        assert!(information.information_ratio > 0.3, "{information:?}");
        assert!(information.collapsed_weight_share < 0.2, "{information:?}");
    }
    #[test]
    fn solve_newton_step_recovers_from_singular_with_jitter() {
        // Construct an exactly-singular 2x2 information matrix; the jitter
        // retry should still yield a finite step.
        let info = Array2::from_shape_vec((2, 2), vec![1.0, 1.0, 1.0, 1.0]).unwrap();
        let score = Array1::from_vec(vec![1.0, 0.5]);
        let delta = solve_newton_step(&info, &score, 2)
            .expect("singular info should still yield a step via jitter");
        assert!(delta.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn try_step_halving_accepts_strict_decrease() {
        // Trivial intercept-only logistic problem with MLE > 0: y = [1, 1, 0]
        // pulls the intercept toward logit(2/3) ≈ 0.693, so a positive Newton
        // step from beta = 0 strictly decreases the deviance.
        let y = Array1::from_vec(vec![1.0, 1.0, 0.0]);
        let x = Array2::from_shape_vec((3, 1), vec![1.0, 1.0, 1.0]).unwrap();
        let beta = Array1::from_vec(vec![0.0]);
        let delta = Array1::from_vec(vec![0.5]);
        let dev_old = bernoulli_deviance(y.view(), Array1::from_vec(vec![0.5, 0.5, 0.5]).view());
        let state = try_step_halving_along_direction(&beta, &delta, &x, &y, None, dev_old, 5)
            .expect("strict step-halving should accept toward MLE");
        assert!(state.dev <= dev_old);
        assert!(state.p.iter().all(|&pi| pi > 0.0 && pi < 1.0));
    }

    #[test]
    fn try_step_halving_returns_none_when_direction_increases_deviance() {
        // Same trivial problem but direction is wrong (push away from MLE);
        // step-halving should fail to find an acceptance.
        let y = Array1::from_vec(vec![1.0, 0.0]);
        let x = Array2::from_shape_vec((2, 1), vec![1.0, 1.0]).unwrap();
        let beta = Array1::from_vec(vec![10.0]);
        let delta = Array1::from_vec(vec![5.0]);
        let p_at_beta = sigmoid(&matrix_vector_mul(&x, &beta));
        let dev_old = bernoulli_deviance(y.view(), p_at_beta.view());
        let state = try_step_halving_along_direction(&beta, &delta, &x, &y, None, dev_old, 8);
        assert!(
            state.is_none(),
            "wrong-direction step should not pass strict halving"
        );
    }

    #[test]
    fn snapshot_irls_rescue_counts_is_monotone() {
        // Sanity: counters never decrease across calls. Multiple test
        // threads can mutate them, but for monotonicity we only need
        // non-decreasing reads in this test thread.
        let a = snapshot_irls_rescue_counts();
        let b = snapshot_irls_rescue_counts();
        assert!(b.rescue_invocations >= a.rescue_invocations);
        assert!(b.rescue_succeeded >= a.rescue_succeeded);
        assert!(b.near_optimum_accepts >= a.near_optimum_accepts);
        assert!(b.hard_failures >= a.hard_failures);
    }

    /// Pins the GWAS half of the taxonomy bridge. `classify` does not see
    /// `NullFitError`, so the engine-side test can only cover verdict arms; without
    /// this, `NullFitError` -> `NullFitVerdict` would be the one link in the chain
    /// with no coverage, and a mis-wired arm would silently change which
    /// pathology the preflight reports.
    #[test]
    fn null_fit_verdict_maps_each_error_variant() {
        let cases = [
            (
                NullFitError::InversionError("x".into()),
                NullFitVerdict::Singular,
            ),
            (
                NullFitError::PerfectSeparation("x".into()),
                NullFitVerdict::Separated,
            ),
            (
                NullFitError::NonConvergence("x".into()),
                NullFitVerdict::NonConvergent,
            ),
            (
                NullFitError::DimensionError("x".into()),
                NullFitVerdict::Malformed,
            ),
            (
                NullFitError::ConstantResponse(0.0),
                NullFitVerdict::ConstantResponse,
            ),
            (
                NullFitError::Degenerate(DegenerateFit::default()),
                NullFitVerdict::Degenerate,
            ),
        ];
        for (error, expected) in cases {
            let described = format!("{error:?}");
            assert_eq!(
                null_fit_verdict(&Err(error)),
                expected,
                "{described} must map to {expected:?}"
            );
        }
    }

    /// An `Ok` fit must forward the three degeneracy signals verbatim; dropping or
    /// defaulting any of them would silently disable quasi-separation detection.
    #[test]
    fn null_fit_verdict_forwards_converged_diagnostics() {
        let (y, x) = synthetic_logistic_design(200, 4, |i, _| ((i % 3) as f64) - 1.0);
        let fit = fit_logistic_null(&y, &x, None).expect("healthy design must fit");
        let diagnostics = fit.diagnostics;

        assert_eq!(
            null_fit_verdict(&Ok(fit)),
            NullFitVerdict::Converged {
                max_weight: diagnostics.max_weight,
                rescue_used: diagnostics.rescue_used,
                near_optimum_accepted: diagnostics.near_optimum_accepted,
            }
        );
    }
}
