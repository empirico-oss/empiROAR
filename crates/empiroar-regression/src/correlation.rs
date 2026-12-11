//! Pearson and partial-correlation primitives.
//!
//! `pearson` is the raw sample correlation with a Student-t p-value.
//! `partial_correlation` computes the correlation of two residual vectors
//! (predictor and response residualized on covariates via [`crate::ols_solve`],
//! i.e. Frisch-Waugh), reducing the degrees of freedom by the covariate count.

use ndarray::ArrayView1;

use crate::error::RegressionError;
use crate::stats::{two_sided_t_p, CorrelationStat, PValueFloor};

/// Pearson correlation between `x` and `y` with a two-sided t p-value raised to
/// `floor`.
///
/// Degrees of freedom are `n - 2`. Returns
/// [`RegressionError::ConstantResponse`] if either vector has zero variance,
/// and [`RegressionError::InsufficientSamples`] when `n < 3`.
///
/// A strong correlation over a large cohort drives `|t|` high enough to
/// underflow the t survival function to exactly `0` (this is what produced a
/// `p_unadjusted` of `0` for a true value near `1e-441`), so `floor` matters
/// most on this path. `r` and `r2` are never floored.
pub fn pearson(
    x: ArrayView1<f64>,
    y: ArrayView1<f64>,
    floor: PValueFloor,
) -> Result<CorrelationStat, RegressionError> {
    let n = x.len();
    if y.len() != n {
        return Err(RegressionError::Dimension(format!(
            "x has {n} elements but y has {}",
            y.len()
        )));
    }
    if n < 3 {
        return Err(RegressionError::InsufficientSamples(format!(
            "correlation needs at least 3 observations, got {n}"
        )));
    }

    let r = pearson_r(x, y)?;
    let df = n as f64 - 2.0;
    correlation_stat_from_r(r, df, floor)
}

/// Partial correlation from predictor/response residuals (both already
/// residualized on the same covariate design).
///
/// `n_covariates` is the number of covariate columns (excluding the intercept)
/// that were regressed out; the t degrees of freedom are `n - n_covariates -
/// 2`. When `n_covariates == 0` this reduces to the ordinary Pearson result on
/// the residuals.
///
/// This is a **partial** correlation (both axes residualized on the covariate
/// design), not a semi-partial / part correlation (only one axis residualized).
/// The two differ by a factor of `sqrt(1 - R2(y|Z))`, which is a common source
/// of apparent disagreement when comparing against other tools. The reported
/// p-value is raised to `floor`; `r` and `r2` are not.
pub fn partial_correlation(
    residual_x: ArrayView1<f64>,
    residual_y: ArrayView1<f64>,
    n_covariates: usize,
    floor: PValueFloor,
) -> Result<CorrelationStat, RegressionError> {
    let n = residual_x.len();
    if residual_y.len() != n {
        return Err(RegressionError::Dimension(format!(
            "residual_x has {n} elements but residual_y has {}",
            residual_y.len()
        )));
    }
    let min_n = n_covariates + 3;
    if n < min_n {
        return Err(RegressionError::InsufficientSamples(format!(
            "partial correlation needs at least {min_n} observations, got {n}"
        )));
    }

    let r = pearson_r(residual_x, residual_y)?;
    let df = n as f64 - n_covariates as f64 - 2.0;
    correlation_stat_from_r(r, df, floor)
}

#[inline]
fn pearson_r(x: ArrayView1<f64>, y: ArrayView1<f64>) -> Result<f64, RegressionError> {
    let n = x.len() as f64;
    let mean_x = x.iter().sum::<f64>() / n;
    let mean_y = y.iter().sum::<f64>() / n;

    let mut sxy = 0.0_f64;
    let mut sxx = 0.0_f64;
    let mut syy = 0.0_f64;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let dx = xi - mean_x;
        let dy = yi - mean_y;
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }

    if sxx <= 1e-300 || syy <= 1e-300 {
        return Err(RegressionError::ConstantResponse(
            "zero variance in a correlation input".into(),
        ));
    }
    Ok((sxy / (sxx.sqrt() * syy.sqrt())).clamp(-1.0, 1.0))
}

#[inline]
fn correlation_stat_from_r(
    r: f64,
    df: f64,
    floor: PValueFloor,
) -> Result<CorrelationStat, RegressionError> {
    let r2 = r * r;
    let p_value = if df > 0.0 {
        // t = r * sqrt(df / (1 - r^2)); guard the perfect-correlation case.
        let denom = (1.0 - r2).max(1e-300);
        let t = r * (df / denom).sqrt();
        two_sided_t_p(t, df, floor)
    } else {
        f64::NAN
    };
    Ok(CorrelationStat { r, r2, p_value, df })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    /// Build a predictor/response pair of length `n` whose Pearson correlation
    /// is approximately `target_r`, by mixing a shared signal with an
    /// orthogonal-in-expectation deterministic wobble. Deterministic so the
    /// test is not flaky.
    fn pair_with_correlation(n: usize, target_r: f64) -> (Array1<f64>, Array1<f64>) {
        let x: Vec<f64> = (0..n)
            .map(|i| ((i * 7919) % 1000) as f64 / 1000.0)
            .collect();
        let noise: Vec<f64> = (0..n).map(|i| ((i * 4703) % 997) as f64 / 997.0).collect();
        let y: Vec<f64> = x
            .iter()
            .zip(noise.iter())
            .map(|(&xi, &ni)| target_r * xi + (1.0 - target_r) * ni)
            .collect();
        (Array1::from(x), Array1::from(y))
    }

    /// The reported `p_unadjusted = 0` came from this path: a moderate
    /// correlation over a large cohort produces a `|t|` big enough to underflow
    /// the t survival function. Reproduce that, then show the floor fixes the
    /// reported value while leaving `r` and `r2` untouched.
    #[test]
    fn large_cohort_correlation_underflows_p_but_never_r() {
        // n and r chosen to land in the same regime as the reported row
        // (r ~ 0.21 over ~44k samples => |t| ~ 45).
        let n = 43_872;
        let (x, y) = pair_with_correlation(n, 0.9);

        let unfloored = pearson(x.view(), y.view(), PValueFloor::none()).expect("pearson");
        assert_eq!(
            unfloored.p_value, 0.0,
            "fixture must underflow (r = {}), or it guards nothing",
            unfloored.r
        );

        let floored = pearson(x.view(), y.view(), PValueFloor::default()).expect("pearson");
        assert_eq!(floored.p_value, f64::MIN_POSITIVE, "the p-value is floored");

        // The correlation itself is never clamped, so the true p-value stays
        // recoverable from r and df.
        assert_eq!(floored.r, unfloored.r);
        assert_eq!(floored.r2, unfloored.r2);
        assert_eq!(floored.df, unfloored.df);
    }

    /// A partial correlation shares the same p-value path, so it must be
    /// floored identically. Uses residual vectors directly (the API contract).
    #[test]
    fn partial_correlation_p_is_floored_on_the_same_path() {
        let n = 40_000;
        let (rx, ry) = pair_with_correlation(n, 0.9);

        let unfloored =
            partial_correlation(rx.view(), ry.view(), 3, PValueFloor::none()).expect("partial");
        assert_eq!(unfloored.p_value, 0.0, "fixture must underflow");

        let floored =
            partial_correlation(rx.view(), ry.view(), 3, PValueFloor::default()).expect("partial");
        assert_eq!(floored.p_value, f64::MIN_POSITIVE);
        assert_eq!(floored.r, unfloored.r);
        // The covariate count is charged against df on this path.
        assert_eq!(floored.df, n as f64 - 3.0 - 2.0);
    }

    /// A weak correlation yields an ordinary p-value that the floor must not
    /// touch, so the floor cannot be silently rescaling normal results.
    #[test]
    fn ordinary_p_values_are_unaffected_by_the_floor() {
        let n = 200;
        let (x, y) = pair_with_correlation(n, 0.2);

        let floored = pearson(x.view(), y.view(), PValueFloor::default()).expect("pearson");
        let unfloored = pearson(x.view(), y.view(), PValueFloor::none()).expect("pearson");
        assert_eq!(floored.p_value, unfloored.p_value);
        assert!(
            floored.p_value > 1e-300,
            "sanity: this fixture is nowhere near underflow ({})",
            floored.p_value
        );
    }

    /// A perfectly correlated pair drives `1 - r^2` to zero. The existing
    /// `max(1e-300)` guard keeps `t` finite; with the floor the reported p is
    /// the floor rather than `0`.
    #[test]
    fn perfect_correlation_reports_the_floor_not_zero() {
        let x = Array1::from(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let y = x.mapv(|v| 3.0 + 2.0 * v);

        let stat = pearson(x.view(), y.view(), PValueFloor::default()).expect("pearson");
        assert!((stat.r - 1.0).abs() < 1e-12, "r is 1 for an exact line");
        assert!(
            stat.p_value >= f64::MIN_POSITIVE,
            "a perfect correlation must not report p = 0, got {}",
            stat.p_value
        );
    }
}
