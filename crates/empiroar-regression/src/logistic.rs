//! Logistic regression via iteratively reweighted least squares (IRLS).
//!
//! `logistic_irls` fits `logit(p) = X * beta (+ offset)` and returns the
//! converged coefficients plus the Fisher information needed for coefficient
//! standard errors. `logistic_coefficient_inference` turns a fit into a
//! z-based inference for one designated coefficient.
//!
//! This is a self-contained fitter (no genotype/score-test coupling). It
//! mirrors the numerically stable conventions used elsewhere in the codebase:
//! step-halving on the Bernoulli deviance, a max-step clamp, and separation
//! detection via weight collapse. The limits are the constants below:
//! `MAX_ITER` (50), `MAX_STEP_HALVING` (25), `MAX_NEWTON_STEP_ABS` (25),
//! `CONVERGENCE_TOL` (`1e-8`), and `COLLAPSED_WEIGHT_THRESHOLD` (`1e-6`).

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use ndarray_linalg::{Inverse, Solve};

use crate::error::RegressionError;
use crate::irls_kernel::{bernoulli_deviance, fill_weighted_design};
use crate::stats::{two_sided_normal_p, CoefficientStat, PValueFloor};

/// A converged logistic fit, retaining the Fisher information inverse for
/// coefficient inference.
#[derive(Debug, Clone)]
pub struct LogisticFit {
    /// Estimated coefficients, one per design column.
    pub beta: Array1<f64>,
    /// Fitted probabilities `sigmoid(X beta + offset)`.
    pub probabilities: Array1<f64>,
    /// `(X' W X)^-1` at the converged beta (coefficient covariance).
    pub fisher_inv: Array2<f64>,
    /// Number of observations used in the fit.
    pub n_obs: usize,
    /// Number of design columns.
    pub n_params: usize,
    /// IRLS iterations executed before convergence.
    pub iterations: usize,
    /// Step-halving attempts summed across all iterations.
    ///
    /// Each attempt costs a full `sigmoid(X beta)` plus a deviance evaluation, so
    /// a fit with few iterations but many halvings is doing far more work than
    /// `iterations` alone suggests. Counted for cost attribution; it does not
    /// affect the estimate.
    pub step_halvings: usize,
}

const MAX_ITER: usize = 50;
const MAX_STEP_HALVING: usize = 25;
const MAX_NEWTON_STEP_ABS: f64 = 25.0;
const COLLAPSED_WEIGHT_THRESHOLD: f64 = 1e-6;
const CONVERGENCE_TOL: f64 = 1e-8;

#[inline]
fn sigmoid_scalar(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= -700.0 {
        return 0.0;
    }
    if x >= 700.0 {
        return 1.0;
    }
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(eta: &Array1<f64>) -> Array1<f64> {
    eta.mapv(sigmoid_scalar)
}

#[inline]
fn weights(p: &Array1<f64>) -> Array1<f64> {
    p.mapv(|pi| (pi * (1.0 - pi)).max(1e-10))
}

#[inline]
fn linear_predictor(
    x: ArrayView2<f64>,
    beta: &Array1<f64>,
    offset: Option<ArrayView1<f64>>,
) -> Array1<f64> {
    let mut eta = x.dot(beta);
    if let Some(off) = offset {
        eta += &off;
    }
    eta
}

#[inline]
fn clamp_step_in_place(step: &mut Array1<f64>, max_abs: f64) {
    let current_max = step.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if current_max > max_abs {
        *step *= max_abs / current_max;
    }
}

/// Fit `logit(p) = X beta (+ offset)` by IRLS.
///
/// The design `x` should include an intercept column if one is wanted. Returns
/// [`RegressionError::ConstantResponse`] for a constant `y`,
/// [`RegressionError::PerfectSeparation`] when weights collapse with no usable
/// step, [`RegressionError::NonConvergence`] on step-halving exhaustion, and
/// [`RegressionError::Singular`] when the Fisher information cannot be
/// inverted.
pub fn logistic_irls(
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    offset: Option<ArrayView1<f64>>,
) -> Result<LogisticFit, RegressionError> {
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
    if let Some(off) = offset {
        if off.len() != n_obs {
            return Err(RegressionError::Dimension(format!(
                "offset length {} must match {n_obs} observations",
                off.len()
            )));
        }
    }
    if n_obs <= n_params {
        return Err(RegressionError::InsufficientSamples(format!(
            "{n_obs} observations for {n_params} parameters"
        )));
    }

    let y_min = y.iter().cloned().fold(f64::INFINITY, f64::min);
    let y_max = y.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if (y_max - y_min).abs() < 1e-12 {
        return Err(RegressionError::ConstantResponse(format!(
            "all response values = {y_min}"
        )));
    }

    // Intercept-centred initialization: assumes column 0 is the intercept when
    // present; otherwise the zero start is fine.
    let n_ones = y.iter().filter(|&&yi| yi > 0.5).count() as f64;
    let prop = n_ones / n_obs as f64;
    let logit_mean = if prop > 0.0 && prop < 1.0 {
        (prop / (1.0 - prop)).ln()
    } else {
        0.0
    };
    let offset_mean = match offset {
        Some(off) if !off.is_empty() => off.iter().sum::<f64>() / off.len() as f64,
        _ => 0.0,
    };
    let mut beta = Array1::<f64>::zeros(n_params);
    beta[0] = logit_mean - offset_mean;

    let xt = x.t();
    let mut p = sigmoid(&linear_predictor(x, &beta, offset));
    let mut w = weights(&p);
    let mut dev_old = bernoulli_deviance(y, p.view());

    let mut iterations = 0usize;
    let mut step_halvings = 0usize;
    let mut converged = false;

    // Hoisted out of the IRLS loop: `W X` is fully overwritten each iteration,
    // so one buffer serves every iteration and the final Fisher information
    // below. Allocating it per iteration was the dominant per-iteration cost.
    let mut wx = Array2::<f64>::zeros((n_obs, n_params));

    for iter_idx in 0..MAX_ITER {
        iterations = iter_idx + 1;
        let residual = &y - &p;
        let score = xt.dot(&residual);
        let score_norm = score.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if score_norm < CONVERGENCE_TOL {
            converged = true;
            break;
        }

        let max_weight = w.iter().fold(0.0_f64, |m, &v| m.max(v));
        if max_weight < COLLAPSED_WEIGHT_THRESHOLD {
            return Err(RegressionError::PerfectSeparation(format!(
                "weights collapsed (max_weight={max_weight:.2e}) at iter {iter_idx}"
            )));
        }

        // Information matrix X' W X.
        fill_weighted_design(wx.view_mut(), x, w.view());
        let info = xt.dot(&wx);

        let mut delta = match info.clone().solve_into(score.clone()) {
            Ok(d) => d,
            Err(_) => {
                // One jittered retry preserving direction before giving up.
                let mut info_retry = info.clone();
                for i in 0..n_params {
                    info_retry[[i, i]] += 1e-12 * info_retry[[i, i]].abs().max(1.0);
                }
                match info_retry.solve_into(score.clone()) {
                    Ok(d) => d,
                    Err(_) => {
                        return Err(RegressionError::Singular(format!(
                            "information matrix singular at iter {iter_idx}"
                        )))
                    }
                }
            }
        };
        clamp_step_in_place(&mut delta, MAX_NEWTON_STEP_ABS);

        // Step-halving on the deviance, keeping probabilities strictly interior.
        let dev_slack = 1e-12 * dev_old.abs().max(1.0);
        let mut step = 1.0_f64;
        let mut accepted = false;
        for _ in 0..MAX_STEP_HALVING {
            step_halvings += 1;
            let new_beta = &beta + &(&delta * step);
            let new_p = sigmoid(&linear_predictor(x, &new_beta, offset));
            if new_p.iter().all(|&pi| pi > 0.0 && pi < 1.0) {
                let new_dev = bernoulli_deviance(y, new_p.view());
                if new_dev <= dev_old + dev_slack {
                    beta = new_beta;
                    w = weights(&new_p);
                    p = new_p;
                    dev_old = new_dev;
                    accepted = true;
                    break;
                }
            }
            step *= 0.5;
            if step < 1e-12 {
                break;
            }
        }
        if !accepted {
            return Err(RegressionError::NonConvergence(format!(
                "step-halving failed at iter {iter_idx} (score_norm={score_norm:.2e})"
            )));
        }
    }

    if !converged {
        // Reached MAX_ITER; accept the current iterate only if weights are
        // healthy, otherwise treat as non-convergence.
        let max_weight = w.iter().fold(0.0_f64, |m, &v| m.max(v));
        if max_weight < COLLAPSED_WEIGHT_THRESHOLD {
            return Err(RegressionError::PerfectSeparation(
                "weights collapsed at iteration cap".into(),
            ));
        }
    }

    // Fisher information X' W X at the converged beta, inverted for SEs. `w`
    // tracks the accepted iterate, so refilling the same buffer here reflects
    // the converged weights rather than whatever the last loop pass left.
    fill_weighted_design(wx.view_mut(), x, w.view());
    let info = xt.dot(&wx);
    let fisher_inv = info.inv().map_err(|e| {
        RegressionError::Singular(format!("Fisher information not invertible: {e}"))
    })?;

    Ok(LogisticFit {
        beta,
        probabilities: p,
        fisher_inv,
        n_obs,
        n_params,
        iterations,
        step_halvings,
    })
}

/// Inference for the coefficient at column `col` of a logistic fit.
///
/// The standard error is `sqrt(fisher_inv[col, col])`, the statistic is the
/// Wald z, and the p-value is the two-sided normal tail raised to `floor`.
/// Only the p-value is floored, so the unfloored value stays recoverable from
/// the z statistic.
pub fn logistic_coefficient_inference(
    fit: &LogisticFit,
    col: usize,
    floor: PValueFloor,
) -> Result<CoefficientStat, RegressionError> {
    if col >= fit.n_params {
        return Err(RegressionError::Dimension(format!(
            "coefficient column {col} out of range for {} params",
            fit.n_params
        )));
    }
    let var = fit.fisher_inv[[col, col]];
    if var.is_nan() || var < 0.0 {
        return Err(RegressionError::Singular(format!(
            "non-positive coefficient variance for column {col}"
        )));
    }
    let se = var.sqrt();
    let beta = fit.beta[col];
    // Deliberately NOT the relative `ResidualFit` rule the two OLS paths share.
    // A collapsed `se` here means the Fisher information *diverged*, which is
    // separation — caught upstream as `PerfectSeparation` — not an exact fit
    // with a small residual. There is no residual sum of squares on this path,
    // so there is no variation to form a relative criterion against; imposing
    // the same shape would mean inventing a reference rather than reusing one.
    let (statistic, p_value) = if se > 1e-300 {
        let z = beta / se;
        (z, two_sided_normal_p(z, floor))
    } else {
        (0.0, 1.0)
    };
    Ok(CoefficientStat {
        beta,
        se,
        statistic,
        p_value,
        // Logistic uses a large-sample normal approximation; report the
        // residual df for provenance but inference uses the normal tail.
        df: fit.n_obs as f64 - fit.n_params as f64,
    })
}
