//! Statistical tail probabilities used across GWAS and meta-analysis.
//!
//! Single source of truth for chi-square and normal survival functions, replacing
//! ad-hoc `libm::erfc(...)` expressions.
//! All functions clamp the result to `P_FLOOR` to avoid downstream `log10(0)` issues
//! and to keep p-values strictly positive for sorted output.
//!
//! # Conventions
//!
//! - Inputs are `f64`; chi-square inputs are expected non-negative.
//! - `normal_two_sided` returns the two-tailed p-value `P(|Z| >= |z|) = erfc(|z|/sqrt(2))`.

use statrs::function::gamma::gamma_ur;
use std::f64::consts::SQRT_2;

/// Smallest p-value emitted by helpers; matches the convention in `score_log_reg.rs`
/// and elsewhere. Avoids exact zero in the output column,
/// which breaks `-log10(p)` plots and some downstream tools.
pub const P_FLOOR: f64 = 1e-308;

/// Chi-square survival function with arbitrary positive degrees of freedom.
///
/// `df` must be at least 1. For invalid numeric inputs this returns
/// [`P_FLOOR`] to keep downstream behavior stable and avoid NaN propagation.
#[inline]
pub fn chi2_sf(chi2: f64, df: u32) -> f64 {
    if df == 0 || !chi2.is_finite() || chi2 < 0.0 {
        return P_FLOOR;
    }
    if chi2 == 0.0 {
        return 1.0;
    }
    let shape = (df as f64) * 0.5;
    let x = chi2 * 0.5;
    let sf = gamma_ur(shape, x);
    sf.clamp(P_FLOOR, 1.0)
}

/// Two-sided normal tail probability: `P(|Z| >= |z|) = erfc(|z| / sqrt(2))`.
///
/// Result is clamped to `[P_FLOOR, 1.0]`.
#[inline]
pub fn normal_two_sided(z: f64) -> f64 {
    libm::erfc(z.abs() / SQRT_2).clamp(P_FLOOR, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use statrs::distribution::{ChiSquared, ContinuousCDF, Normal};

    /// Bound used when comparing against `statrs`. Both implementations use
    /// double-precision arithmetic; small ULP differences are expected.
    const TOL: f64 = 1e-10;

    fn statrs_chi2_sf(chi2: f64, df: f64) -> f64 {
        let dist = ChiSquared::new(df).unwrap();
        1.0 - dist.cdf(chi2)
    }

    fn statrs_normal_two_sided(z: f64) -> f64 {
        let n = Normal::new(0.0, 1.0).unwrap();
        2.0 * n.cdf(-z.abs())
    }

    #[test]
    fn chi2_sf_matches_statrs_for_multiple_df() {
        for &(chi2, df) in &[
            (0.1_f64, 1_u32),
            (1.0, 2),
            (3.84, 1),
            (7.2, 3),
            (10.0, 4),
            (25.0, 8),
        ] {
            let ours = chi2_sf(chi2, df);
            let oracle = statrs_chi2_sf(chi2, df as f64).max(P_FLOOR);
            assert!(
                (ours - oracle).abs() < TOL,
                "chi2={chi2}, df={df}: ours={ours} oracle={oracle}"
            );
        }
    }

    #[test]
    fn normal_two_sided_matches_statrs_for_typical_values() {
        for &z in &[0.0_f64, 0.5, 1.0, 1.96, 2.58, 4.0, 6.0, 8.0] {
            let ours = normal_two_sided(z);
            let oracle = statrs_normal_two_sided(z).max(P_FLOOR).min(1.0);
            assert!(
                (ours - oracle).abs() < TOL,
                "z={z}: ours={ours} oracle={oracle}"
            );
        }
    }

    #[test]
    fn normal_two_sided_is_symmetric_in_sign() {
        for &z in &[0.5_f64, 1.0, 2.0, 5.0] {
            assert_eq!(normal_two_sided(z), normal_two_sided(-z));
        }
    }

    #[test]
    fn normal_two_sided_at_zero_is_one() {
        assert!((normal_two_sided(0.0) - 1.0).abs() < TOL);
    }

    #[test]
    fn normal_two_sided_floors_at_p_floor() {
        // z = 50 underflows erfc; floored to P_FLOOR.
        assert_eq!(normal_two_sided(50.0), P_FLOOR);
    }
}
