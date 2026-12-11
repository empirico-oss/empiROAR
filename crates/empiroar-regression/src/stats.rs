//! Small distribution helpers shared by the regression and correlation
//! primitives. Kept pure and dependency-light so callers can compose them.

use std::error::Error;
use std::fmt;

use statrs::distribution::{ContinuousCDF, StudentsT};

/// A [`PValueFloor`] was requested with a value that is not a usable
/// probability floor.
///
/// Separate from `RegressionError`, which models *fit* failures: a rejected
/// floor is a configuration error raised before any fitting happens, so
/// conflating the two would force callers to match fit variants that can never
/// occur here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InvalidPValueFloor(f64);

impl fmt::Display for InvalidPValueFloor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "p-value floor must be a finite probability in (0, 1), got {}",
            self.0
        )
    }
}

impl Error for InvalidPValueFloor {}

/// Reporting floor for non-empirical p-values, mirroring PLINK 2's
/// `--output-min-p`.
///
/// A two-sided tail probability can be far smaller than `f64` can represent:
/// the smallest positive subnormal is `4.94e-324`, so a `|t|` beyond roughly 38
/// underflows the Student-t survival function to *exactly* `0`. Reporting `0`
/// breaks `-log10(p)` plots and any consumer that divides by a p-value, so the
/// floor substitutes the smallest value it will report instead.
///
/// The floor applies **only** to the reported p-value. `beta`,
/// `standard_error`, and the test statistic are never clamped, so the true
/// p-value always remains recoverable from the statistic and its degrees of
/// freedom — the same contract PLINK documents for `--output-min-p`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PValueFloor(f64);

impl PValueFloor {
    /// The default floor: the smallest *normal* `f64`.
    ///
    /// Deliberately not the smallest subnormal (`4.94e-324`). Subnormals carry
    /// progressively fewer significand bits and several readers and storage
    /// layers flush them to zero, which would defeat the point of the floor.
    /// `MIN_POSITIVE` is the smallest magnitude that still has full double
    /// precision.
    pub const DEFAULT: f64 = f64::MIN_POSITIVE;

    /// A floor at `min_p`, rejecting anything that is not a usable probability
    /// floor (non-finite, non-positive, or at/above 1 — the latter would clamp
    /// every p-value to significance).
    pub fn new(min_p: f64) -> Result<Self, InvalidPValueFloor> {
        if !min_p.is_finite() || min_p <= 0.0 || min_p >= 1.0 {
            return Err(InvalidPValueFloor(min_p));
        }
        Ok(Self(min_p))
    }

    /// No floor: [`Self::apply`] is the identity.
    ///
    /// Used by callers that must preserve exact historical values (GWAS), so
    /// adopting the floored signature is behavior-preserving for them.
    #[inline]
    pub const fn none() -> Self {
        Self(0.0)
    }

    /// The floor value itself, for reporting into run metadata.
    #[inline]
    pub const fn min_p(self) -> f64 {
        self.0
    }

    /// Raise `p` to the floor.
    ///
    /// `NaN` passes through unchanged: the p-value helpers return `NaN` for a
    /// non-finite statistic to mean "undefined", and flooring that to a tiny
    /// positive number would silently report an undefined test as the most
    /// significant result possible. (`f64::max` would do exactly that, since it
    /// discards `NaN` operands.)
    #[inline]
    pub fn apply(self, p: f64) -> f64 {
        if p.is_nan() {
            p
        } else {
            p.max(self.0)
        }
    }
}

impl Default for PValueFloor {
    #[inline]
    fn default() -> Self {
        Self(Self::DEFAULT)
    }
}

/// Inference for a single coefficient of a fitted model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoefficientStat {
    /// Point estimate of the coefficient.
    pub beta: f64,
    /// Standard error of `beta`.
    pub se: f64,
    /// Test statistic (t for OLS, z for logistic).
    pub statistic: f64,
    /// Two-sided p-value for the coefficient.
    pub p_value: f64,
    /// Residual degrees of freedom used for the p-value.
    pub df: f64,
}

/// Result of a correlation computation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorrelationStat {
    /// Correlation coefficient in [-1, 1].
    pub r: f64,
    /// `r^2`.
    pub r2: f64,
    /// Two-sided p-value for the null `r == 0`.
    pub p_value: f64,
    /// Degrees of freedom used for the p-value.
    pub df: f64,
}

/// Two-sided p-value for a standard-normal test statistic (`z`), raised to
/// `floor`.
///
/// `p = 2 * (1 - Phi(|z|)) = erfc(|z| / sqrt(2))`.
///
/// Pass [`PValueFloor::none()`] for the unfloored value. The floor is an
/// explicit parameter rather than crate state so this stays a pure function and
/// so `empiroar-regression` never depends on any caller's configuration.
#[inline]
pub fn two_sided_normal_p(z: f64, floor: PValueFloor) -> f64 {
    if !z.is_finite() {
        return f64::NAN;
    }
    floor.apply(libm::erfc(z.abs() / std::f64::consts::SQRT_2).clamp(0.0, 1.0))
}

/// `-log10 P(X >= chi2)`, X ~ chi-square(1), evaluated in log space so it stays
/// finite where the p-value underflows `f64` (chi2 above ~1400).
///
/// `NaN` passes through. `chi2 <= 0` is `+0.0` (the survival is 1). `+inf` is
/// `+inf`.
pub fn neg_log10_chi2_1df_sf(chi2: f64) -> f64 {
    if chi2.is_nan() {
        return f64::NAN;
    }
    if chi2 <= 0.0 {
        return 0.0;
    }
    if chi2.is_infinite() {
        return f64::INFINITY;
    }
    -ln_erfc((chi2 * 0.5).sqrt()) / std::f64::consts::LN_10
}

/// `ln erfc(x)`, finite for every finite `x` including where `erfc(x)`
/// underflows. `+inf` is `-inf`; `-inf` is `ln 2`.
fn ln_erfc(x: f64) -> f64 {
    if x < 26.0 {
        return libm::erfc(x).ln();
    }
    // ln erfc(x) = -x^2 - ln(x * sqrt(pi)) + ln(1 + sum_{n=1..6}
    // (-1)^n (2n-1)!! / (2 x^2)^n). Six terms match scipy log_ndtr to
    // <= 2.6e-16 relative at the underflow oracles.
    let x2 = x * x;
    let inv_two_x2 = 0.5 / x2;
    let mut series = 0.0;
    let mut term = 1.0;
    for n in 1..=6 {
        term *= -((2 * n - 1) as f64) * inv_two_x2;
        series += term;
    }
    -x2 - (x * std::f64::consts::PI.sqrt()).ln() + (1.0 + series).ln()
}

/// `ln P(Z > z)`, Z standard normal, finite for every finite `z`.
///
/// `NaN` passes through. `+inf` is `-inf`; `-inf` is `0`.
pub fn ln_norm_sf(z: f64) -> f64 {
    let x = z / std::f64::consts::SQRT_2;
    if z >= 0.0 {
        ln_erfc(x) - std::f64::consts::LN_2
    } else {
        (-0.5 * libm::erfc(-x)).ln_1p()
    }
}

/// The `x >= 0` with `ln P(X >= x) = ln_sf`, X ~ chi-square(1): the inverse of
/// the 1-df survival function taken in log space, so it stays accurate for
/// `ln_sf` far below `ln(f64::MIN_POSITIVE)`.
///
/// `NaN` passes through. `ln_sf >= 0` is `0`; `-inf` is `+inf`.
pub fn chi2_1df_from_ln_sf(ln_sf: f64) -> f64 {
    const MAX_NEWTON_STEPS: usize = 4;
    if ln_sf.is_nan() {
        return f64::NAN;
    }
    if ln_sf >= 0.0 {
        return 0.0;
    }
    if ln_sf == f64::NEG_INFINITY {
        return f64::INFINITY;
    }
    if ln_sf > NEAR_NULL_LN_SF {
        return chi2_1df_from_near_null_ln_sf(ln_sf);
    }
    // Solve ln erfc(x) = ln_sf for x = sqrt(chi2 / 2). Iterating on ln erfc
    // instead of ln_norm_sf avoids subtracting ln 2, which cancels most of the
    // bits of an ln_sf near 0. ln erfc is concave, so after at most one
    // overshoot Newton converges monotonically from above. ln(erfc(x)) only
    // resolves ~1e-16 absolute, so the residual test stops at that floor.
    let mut x =
        acklam_upper_tail_z(ln_sf - std::f64::consts::LN_2) * std::f64::consts::FRAC_1_SQRT_2;
    for _ in 0..MAX_NEWTON_STEPS {
        let ln_erfc_x = ln_erfc(x);
        let residual = ln_erfc_x - ln_sf;
        let slope = -std::f64::consts::FRAC_2_SQRT_PI * (-x * x - ln_erfc_x).exp();
        let step = residual / slope;
        x -= step;
        if step.abs() <= 1e-12 * x || residual.abs() <= f64::EPSILON {
            break;
        }
    }
    2.0 * x * x
}

/// `ln(erfc(x))` resolves ~1e-16 absolute, about `2e-16 / |ln_sf|` relative
/// in the chi-square. Above this `ln_sf` the inverse solves on `erf` instead.
const NEAR_NULL_LN_SF: f64 = -1e-3;

/// [`chi2_1df_from_ln_sf`] for `ln_sf` in `(NEAR_NULL_LN_SF, 0)`: Newton on
/// `erf(x) = 1 - sf`, with `1 - sf` from `expm1` so it keeps full relative
/// precision. The linear seed is within ~3e-7 relative, so three steps reach
/// rounding.
fn chi2_1df_from_near_null_ln_sf(ln_sf: f64) -> f64 {
    let target = -ln_sf.exp_m1();
    let mut x = 0.5 * std::f64::consts::PI.sqrt() * target;
    for _ in 0..3 {
        let slope = std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp();
        x -= (libm::erf(x) - target) / slope;
    }
    2.0 * x * x
}

/// Acklam's lower-tail rational approximation of the standard normal quantile,
/// negated to the upper tail and taken from `ln p` so it never underflows.
/// Relative error <= 1.15e-9 for p < 0.02425; a coarser seed above that.
fn acklam_upper_tail_z(ln_p: f64) -> f64 {
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    let q = (-2.0 * ln_p).sqrt();
    -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
        / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
}

/// Two-sided p-value for a Student-t statistic with `df` degrees of freedom,
/// raised to `floor`.
///
/// Falls back to the normal approximation when `df` is not a usable positive
/// value (guards against `df <= 0` from degenerate cohorts).
///
/// For large `|t|` the underlying survival function underflows to exactly `0`
/// (around `|t| > 38` at genome-scale `df`); `floor` is what keeps that from
/// reaching a result column. See [`PValueFloor`].
#[inline]
pub fn two_sided_t_p(t: f64, df: f64, floor: PValueFloor) -> f64 {
    if !t.is_finite() {
        return f64::NAN;
    }
    if df.is_nan() || df <= 0.0 {
        return two_sided_normal_p(t, floor);
    }
    match StudentsT::new(0.0, 1.0, df) {
        Ok(dist) => floor.apply((2.0 * dist.cdf(-t.abs())).clamp(0.0, 1.0)),
        Err(_) => two_sided_normal_p(t, floor),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `t` and `df` from the reported IL6 / Pulse_rate row whose
    /// `p_unadjusted` was written as exactly `0`.
    const UNDERFLOW_T: f64 = 45.453854169152635;
    const UNDERFLOW_DF: f64 = 43870.0;

    #[test]
    fn rejects_values_that_are_not_usable_probability_floors() {
        // `0` would be a no-op (use `none()` for that, explicitly), negatives
        // and non-finite values are meaningless, and `>= 1` would clamp every
        // p-value to significance.
        for bad in [
            0.0,
            -1e-10,
            -0.5,
            1.0,
            1.5,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert!(
                PValueFloor::new(bad).is_err(),
                "{bad} must be rejected as a p-value floor"
            );
        }
    }

    #[test]
    fn accepts_the_representable_probability_range() {
        for good in [f64::MIN_POSITIVE, 5e-324, 1e-300, 1e-20, 0.5, 0.999] {
            assert!(
                PValueFloor::new(good).is_ok(),
                "{good} is a valid p-value floor"
            );
        }
    }

    #[test]
    fn floor_raises_an_underflowed_p_but_leaves_larger_ones_alone() {
        let floor = PValueFloor::new(1e-300).expect("valid floor");
        assert_eq!(floor.apply(0.0), 1e-300, "a hard zero is raised");
        assert_eq!(floor.apply(1e-310), 1e-300, "below the floor is raised");
        // At or above the floor the value must be returned bit-identically:
        // the floor is a reporting clamp, not a rescaling.
        assert_eq!(floor.apply(1e-300), 1e-300);
        assert_eq!(floor.apply(1e-299), 1e-299);
        assert_eq!(floor.apply(0.5), 0.5);
        assert_eq!(floor.apply(1.0), 1.0);
    }

    /// `NaN` means "the test is undefined". Flooring it would report the most
    /// significant result possible for a test that never ran, and `f64::max`
    /// silently does exactly that, so this pins the explicit guard.
    #[test]
    fn floor_preserves_nan_rather_than_reporting_a_tiny_p() {
        let floor = PValueFloor::new(1e-300).expect("valid floor");
        assert!(floor.apply(f64::NAN).is_nan());
        assert!(PValueFloor::default().apply(f64::NAN).is_nan());
    }

    #[test]
    fn none_is_the_identity() {
        let none = PValueFloor::none();
        assert_eq!(none.apply(0.0), 0.0, "no floor leaves a hard zero alone");
        assert_eq!(none.apply(1e-320), 1e-320);
        assert_eq!(none.min_p(), 0.0);
    }

    #[test]
    fn default_is_the_smallest_normal_f64() {
        assert_eq!(PValueFloor::default().min_p(), f64::MIN_POSITIVE);
        // Deliberately not the smallest subnormal: subnormals lose significand
        // bits and some readers flush them to zero.
        assert!(PValueFloor::default().min_p() > 5e-324);
    }

    /// Regression test for the reported row: at this `t` the Student-t survival
    /// function underflows to exactly `0` (the true p-value is ~7.25e-441, far
    /// below the smallest representable `f64`). Unfloored that `0` reaches the
    /// result column; floored it becomes the floor.
    #[test]
    fn student_t_underflows_to_zero_without_a_floor_and_to_the_floor_with_one() {
        let unfloored = two_sided_t_p(UNDERFLOW_T, UNDERFLOW_DF, PValueFloor::none());
        assert_eq!(
            unfloored, 0.0,
            "this fixture must actually underflow, or the test guards nothing"
        );

        let floored = two_sided_t_p(UNDERFLOW_T, UNDERFLOW_DF, PValueFloor::default());
        assert_eq!(floored, f64::MIN_POSITIVE);
        assert!(floored > 0.0, "a floored p-value is usable in log space");
    }

    /// The floor must not perturb a p-value that is representable, even an
    /// extremely small one. The same row's `p_adjusted` (~6.03e-276) sits above
    /// the default floor and must pass through untouched.
    #[test]
    fn representable_tiny_p_values_are_not_perturbed_by_the_default_floor() {
        let t = 35.750869905935055;
        let floored = two_sided_t_p(t, UNDERFLOW_DF, PValueFloor::default());
        let unfloored = two_sided_t_p(t, UNDERFLOW_DF, PValueFloor::none());
        assert_eq!(
            floored, unfloored,
            "a representable p-value must be bit-identical with and without the floor"
        );
        assert!(floored > f64::MIN_POSITIVE);
        assert!(
            floored < 1e-270,
            "sanity: this is the tiny-but-representable regime"
        );
    }

    /// A non-finite statistic is undefined, not merely tiny, on both the t and
    /// normal paths.
    #[test]
    fn non_finite_statistics_stay_nan_on_both_paths() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(two_sided_t_p(bad, 10.0, PValueFloor::default()).is_nan());
            assert!(two_sided_normal_p(bad, PValueFloor::default()).is_nan());
        }
    }

    /// Non-positive `df` falls back to the normal approximation, and that
    /// fallback must honor the floor too (it is a separate return path).
    #[test]
    fn degenerate_df_falls_back_to_normal_and_still_honors_the_floor() {
        let floored = two_sided_t_p(UNDERFLOW_T, 0.0, PValueFloor::default());
        let normal = two_sided_normal_p(UNDERFLOW_T, PValueFloor::default());
        assert_eq!(floored, normal, "df <= 0 delegates to the normal tail");
        assert_eq!(
            floored,
            f64::MIN_POSITIVE,
            "the normal tail underflows here too and must be floored"
        );
    }

    /// The normal path underflows at a lower statistic than the t path; pin
    /// that it is floored rather than reaching a column as `0`.
    #[test]
    fn normal_tail_underflow_is_floored() {
        let z = 40.0;
        assert_eq!(two_sided_normal_p(z, PValueFloor::none()), 0.0);
        assert_eq!(
            two_sided_normal_p(z, PValueFloor::default()),
            f64::MIN_POSITIVE
        );
    }

    /// Oracle literals are scipy `-(ln 2 + log_ndtr(-sqrt(x))) / ln 10`.
    /// `chi2.logsf` itself returns `inf` at x = 1500, so it cannot be the oracle.
    #[test]
    fn neg_log10_chi2_1df_sf_matches_log_ndtr_where_p_underflows() {
        let oracles = [
            (1000.0, 218.745734104205),
            (1407.0, 307.19868312664374),
            (1500.0, 327.4072560441665),
            (2000.0, 436.043273716073),
            (1e4, 2173.5705128733703),
            (1e5, 21717.322159443946),
        ];
        for (chi2, expected) in oracles {
            let got = neg_log10_chi2_1df_sf(chi2);
            let rel = (got - expected).abs() / expected;
            assert!(
                rel <= 1e-13,
                "chi2 {chi2}: got {got}, expected {expected}, rel {rel:e}"
            );
        }
    }

    /// Where the survival function is still representable, the log-space tail
    /// must agree with `-log10(sf)` rather than invent a second answer.
    #[test]
    fn neg_log10_chi2_1df_sf_agrees_with_statrs_where_p_is_representable() {
        let dist = statrs::distribution::ChiSquared::new(1.0).expect("df");
        let mut chi2 = 0.01;
        while chi2 <= 1350.0 {
            let sf = dist.sf(chi2);
            assert!(sf > 0.0, "grid point {chi2} must still be representable");
            let expected = -sf.log10();
            let got = neg_log10_chi2_1df_sf(chi2);
            let scale = expected.abs().max(1.0);
            assert!(
                (got - expected).abs() <= 1e-10 * scale,
                "chi2 {chi2}: got {got}, expected {expected}"
            );
            chi2 *= 1.5;
        }
    }

    /// The direct `erfc` branch and the series branch meet at z = 26
    /// (chi2 = 1352). One ulp either side must stay monotone.
    #[test]
    fn neg_log10_chi2_1df_sf_is_monotone_across_the_series_seam() {
        let seam = 26.0 * 26.0 * 2.0;
        let below = seam - f64::EPSILON * seam;
        let above = seam + f64::EPSILON * seam;
        let low = neg_log10_chi2_1df_sf(below);
        let mid = neg_log10_chi2_1df_sf(seam);
        let high = neg_log10_chi2_1df_sf(above);
        assert!(low <= mid && mid <= high, "{low} {mid} {high}");
        assert!(
            (high - low).abs() < 1e-9,
            "one ulp either side of the seam must not jump: {low} vs {high}"
        );
    }

    /// mpmath at 50 digits: `-log10(erfc(sqrt(mpf(chi2) / 2)))`, on both
    /// sides of the `ln_erfc` switch at z = 26 (chi2 = 1352).
    #[test]
    fn neg_log10_chi2_1df_sf_matches_mpmath_across_the_series_seam() {
        let references = [
            (1_350.0, 294.812_323_213_499_3),
            (1_351.0, 295.029_631_007_471_6),
            (1_351.999_999_999_999_8, 295.246_938_682_822_5),
            (1_352.0, 295.246_938_682_822_5),
            (1_352.000_000_000_000_2, 295.246_938_682_822_6),
            (1_353.0, 295.464_246_239_727_2),
            (1_354.0, 295.681_553_678_360_3),
        ];
        for (chi2, expected) in references {
            let got = neg_log10_chi2_1df_sf(chi2);
            let rel = ((got - expected) / expected).abs();
            assert!(
                rel <= 1e-15,
                "chi2 {chi2}: got {got}, expected {expected}, rel {rel:e}"
            );
        }
    }

    #[test]
    fn neg_log10_chi2_1df_sf_edges() {
        assert_eq!(neg_log10_chi2_1df_sf(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(neg_log10_chi2_1df_sf(-1.0).to_bits(), 0.0_f64.to_bits());
        assert!(neg_log10_chi2_1df_sf(f64::NAN).is_nan());
        assert!(neg_log10_chi2_1df_sf(f64::INFINITY).is_infinite());
    }

    /// mpmath at 50 digits: `log(ncdf(-mpf(z)))`. 36.76955 and 36.76956
    /// straddle the `ln_erfc` series switch at z = 26 * sqrt(2).
    #[test]
    fn ln_norm_sf_matches_mpmath_across_body_and_tail() {
        let references = [
            (-5.0, -2.866516129637636e-7),
            (-1.0, -0.17275377902344988),
            (0.0, -std::f64::consts::LN_2),
            (1.0, -1.8410216450092636),
            (5.0, -15.064998393988725),
            (30.0, -454.3212439563432),
            (36.76955, -680.5242504738085),
            (36.76956, -680.5246184409217),
            (40.0, -804.6084420137538),
            (60.0, -1805.0135606805673),
            (200.0, -20006.21728089819),
        ];
        for (z, expected) in references {
            let got = ln_norm_sf(z);
            let rel = ((got - expected) / expected).abs();
            let tolerance = if expected > f64::MIN_POSITIVE.ln() {
                1e-14
            } else {
                1e-12
            };
            assert!(
                rel <= tolerance,
                "z {z}: got {got}, expected {expected}, rel {rel:e}"
            );
        }
    }

    #[test]
    fn ln_norm_sf_edges() {
        assert!(ln_norm_sf(f64::NAN).is_nan());
        assert_eq!(ln_norm_sf(f64::INFINITY), f64::NEG_INFINITY);
        assert_eq!(ln_norm_sf(f64::NEG_INFINITY), 0.0);
    }

    /// Near ln_sf = 0 the forward `ln(erfc(x))` resolves only ~1e-16
    /// absolute, so the bound is relative plus one epsilon.
    #[test]
    fn chi2_1df_from_ln_sf_round_trips_through_neg_log10_chi2_1df_sf() {
        let mut ln_sf = -1e-6;
        while ln_sf >= -1e5 {
            let back = -neg_log10_chi2_1df_sf(chi2_1df_from_ln_sf(ln_sf)) * std::f64::consts::LN_10;
            assert!(
                (back - ln_sf).abs() <= 1e-15 * ln_sf.abs() + f64::EPSILON,
                "ln_sf {ln_sf}: round trip {back}"
            );
            ln_sf *= 1.1;
        }
    }

    /// mpmath at 50 digits: `2 * erfinv(-expm1(mpf(ln_sf)))**2`.
    #[test]
    fn chi2_1df_from_ln_sf_matches_mpmath_near_the_null() {
        let references = [
            (-1e-3, 1.569_227_267_197_833_4e-6),
            (-1e-6, 1.570_794_756_000_308_4e-12),
            (-1e-9, 1.570_796_325_224_100_5e-18),
            (-1e-12, 1.570_796_326_793_325_8e-24),
            (-1e-15, 1.570_796_326_794_895_3e-30),
        ];
        for (ln_sf, expected) in references {
            let got = chi2_1df_from_ln_sf(ln_sf);
            let rel = ((got - expected) / expected).abs();
            assert!(
                rel <= 1e-12,
                "ln_sf {ln_sf}: got {got:e}, expected {expected:e}, rel {rel:e}"
            );
        }
    }

    #[test]
    fn chi2_1df_from_ln_sf_inverts_the_chi2_sf() {
        for chi2 in [0.5_f64, 3.84, 30.0, 1414.0, 4418.5, 1e5] {
            let got = chi2_1df_from_ln_sf(ln_erfc((chi2 * 0.5).sqrt()));
            let rel = ((got - chi2) / chi2).abs();
            assert!(rel <= 1e-12, "chi2 {chi2}: got {got}, rel {rel:e}");
        }
    }

    #[test]
    fn chi2_1df_from_ln_sf_edges() {
        assert!(chi2_1df_from_ln_sf(f64::NAN).is_nan());
        assert_eq!(chi2_1df_from_ln_sf(0.0), 0.0);
        assert_eq!(chi2_1df_from_ln_sf(1.0), 0.0);
        assert_eq!(chi2_1df_from_ln_sf(f64::NEG_INFINITY), f64::INFINITY);
    }
}
