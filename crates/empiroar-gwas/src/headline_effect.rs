//! Headline effect policy for a converged association row.
//!
//! SPA replaces headline beta with `sgn(U) * sqrt(chi_square_SPA) * SE` and
//! keeps the score SE. A converged Firth row keeps the MLE and stores the LRT
//! width. Neither decision sits inside a solver loop.

use crate::entities::{AssociationResult, RegressionType};
use crate::spa::SpaResult;

/// Write the SPA success fields onto a score row.
///
/// Returns the row unchanged when the stored SE is missing, non-finite, or
/// not strictly positive. Those rows cannot carry a p-matched beta, so they
/// stay score rows. Does not write `standard_error`, `score_beta`, or
/// `score_odds_ratio`. The written `odds_ratio` follows from the new `beta`
/// through [`AssociationResult::odds_ratio`].
#[inline]
pub(crate) fn apply_spa_success(
    mut score_result: AssociationResult,
    score_u: f64,
    spa_result: &SpaResult,
) -> AssociationResult {
    let Some(se) = score_result
        .standard_error
        .filter(|se| se.is_finite() && *se > 0.0)
    else {
        // The SPA p is usable, but a p-matched beta needs the stored score SE.
        // Leave the score headline in place. One line per process: this sits
        // on the per-variant path, and a repeated SE defect would otherwise
        // emit once per row.
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            log::debug!(
                "SPA correction discarded: stored standard error {:?} cannot carry a p-matched beta",
                score_result.standard_error
            );
        });
        return score_result;
    };
    score_result.spa_p_value = Some(spa_result.p_value());
    score_result.p_value = spa_result.p_value();
    score_result.chi_square = Some(spa_result.chi_square());
    score_result.beta = Some(spa_headline_beta(
        score_u,
        spa_result.chi_square(),
        f64::from(se),
    ));
    score_result.regression_type = RegressionType::SPA;
    score_result
}

/// SPA headline beta: `sgn(score_u) * sqrt(chi_square) * se`, stored as f32.
///
/// `se` is the standard error already stored on the row, widened from f32.
/// `sgn(0) = 0` (including `-0.0`). `chi_square == 0` yields `0`.
/// Non-finite or negative `chi_square` is not a domain of this function.
#[inline]
pub(crate) fn spa_headline_beta(score_u: f64, chi_square: f64, se: f64) -> f32 {
    debug_assert!(chi_square.is_finite() && chi_square >= 0.0);
    // Explicit zero test: `signum(-0.0)` is -1, which would leak a signed zero
    // into a zero score numerator.
    let sign = if score_u == 0.0 {
        0.0
    } else {
        score_u.signum()
    };
    (sign * chi_square.sqrt() * se) as f32
}

/// Chi-square at or below this floor keeps the curvature SE.
pub(crate) const CHI_SQUARE_FLOOR: f64 = 1e-8;

/// LRT-consistent Firth SE, stored as f32.
///
/// `|beta| / sqrt(chi_square)` when `chi_square` is finite and above
/// [`CHI_SQUARE_FLOOR`] and that quotient is a positive finite f32. At or
/// below the floor, and when chi-square is not finite, the finite curvature
/// SE. A stored beta of zero is the same failed inversion as any other
/// quotient that is not a positive finite f32: NaN. The writer treats that
/// NaN as non-convergence. `beta` and `wald_se` are the values already on
/// the row, widened from f32. A non-finite curvature SE is returned unchanged.
#[inline]
pub(crate) fn firth_lrt_standard_error(beta: f32, chi_square: f64, wald_se: f32) -> f32 {
    if !wald_se.is_finite() {
        return wald_se;
    }
    if chi_square.is_finite() && chi_square > CHI_SQUARE_FLOOR {
        let se = (f64::from(beta).abs() / chi_square.sqrt()) as f32;
        if se.is_finite() && se > 0.0 {
            return se;
        }
        return f32::NAN;
    }
    wald_se
}

/// True when `|beta/SE|` matches `sqrt(chi_square)` within relative 1e-6
/// (absolute floor so a near-zero chi-square does not false-fail).
///
/// Magnitude only. A negated headline beta also returns true. Callers that
/// need the sign compare it themselves. Test and oracle seam. Not called
/// from the hot path.
#[inline]
pub fn spa_beta_magnitude_matches_chi_square(beta: f32, chi_square: f64, se: f32) -> bool {
    if !beta.is_finite() || !chi_square.is_finite() || chi_square < 0.0 {
        return false;
    }
    if chi_square == 0.0 {
        return beta == 0.0;
    }
    if !se.is_finite() || se <= 0.0 {
        return false;
    }
    let z = f64::from(beta) / f64::from(se);
    let root = chi_square.sqrt();
    (z.abs() - root).abs() / root.abs().max(1.0) <= 1e-6
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spa_headline_positive_u_is_positive_root_times_se() {
        let chi_square = 4.0;
        let se = 0.25;
        let beta = spa_headline_beta(1.5, chi_square, se);
        assert!(beta > 0.0);
        assert_eq!(beta, (chi_square.sqrt() * se) as f32);
    }

    #[test]
    fn spa_headline_negative_u_negates_root_times_se() {
        let chi_square = 9.0;
        let se = 0.1;
        let beta = spa_headline_beta(-2.0, chi_square, se);
        assert!(beta < 0.0);
        assert_eq!(beta, (-chi_square.sqrt() * se) as f32);
    }

    #[test]
    fn spa_headline_zero_u_yields_zero() {
        assert_eq!(spa_headline_beta(0.0, 4.0, 0.5), 0.0);
    }

    #[test]
    fn spa_headline_negative_zero_u_yields_zero() {
        let beta = spa_headline_beta(-0.0, 4.0, 0.5);
        assert_eq!(beta, 0.0);
        assert!(beta.is_sign_positive());
    }

    #[test]
    fn spa_headline_zero_chi_square_yields_zero() {
        assert_eq!(spa_headline_beta(3.0, 0.0, 0.5), 0.0);
        assert_eq!(spa_headline_beta(-3.0, 0.0, 0.5), 0.0);
    }

    #[test]
    fn spa_headline_uses_widened_f32_se_not_a_fresh_f64_reciprocal() {
        // 1/sqrt(V) for a V that is not a perfect square, narrowed to f32
        // and widened again. The predicate must agree with that stored SE,
        // not with a fresh f64 `1/sqrt(V)`.
        let information = 7.0_f64;
        let se_f32 = (1.0 / information.sqrt()) as f32;
        let se = f64::from(se_f32);
        let chi_square = 6.25_f64;
        let beta = spa_headline_beta(2.5, chi_square, se);
        assert!(
            spa_beta_magnitude_matches_chi_square(beta, chi_square, se_f32),
            "stored f32 pair must match sqrt(chi_square) * widened SE"
        );
        let fresh = chi_square.sqrt() / information.sqrt();
        assert_ne!(
            se, fresh,
            "fixture SE must not be an exact f64 reciprocal of sqrt(V)"
        );
    }

    #[test]
    fn spa_beta_matches_rejects_non_finite_or_non_positive_inputs() {
        assert!(!spa_beta_magnitude_matches_chi_square(f32::NAN, 1.0, 0.1));
        assert!(!spa_beta_magnitude_matches_chi_square(0.1, f64::NAN, 0.1));
        assert!(!spa_beta_magnitude_matches_chi_square(0.1, -1.0, 0.1));
        assert!(!spa_beta_magnitude_matches_chi_square(0.1, 1.0, 0.0));
        assert!(!spa_beta_magnitude_matches_chi_square(0.1, 1.0, -0.1));
        assert!(!spa_beta_magnitude_matches_chi_square(0.1, 1.0, f32::NAN));
    }

    #[test]
    fn spa_beta_matches_zero_chi_square_only_when_beta_is_zero() {
        assert!(spa_beta_magnitude_matches_chi_square(0.0, 0.0, 0.25));
        assert!(!spa_beta_magnitude_matches_chi_square(0.01, 0.0, 0.25));
    }

    #[test]
    fn spa_beta_matches_signed_pair_and_rejects_a_score_scale_beta() {
        let se = 0.2_f32;
        let chi_square = 16.0_f64;
        let positive = spa_headline_beta(1.0, chi_square, f64::from(se));
        let negative = spa_headline_beta(-1.0, chi_square, f64::from(se));
        assert!(spa_beta_magnitude_matches_chi_square(
            positive, chi_square, se
        ));
        assert!(spa_beta_magnitude_matches_chi_square(
            negative, chi_square, se
        ));
        // Score-scale beta whose |z| is not the SPA root must fail.
        let score_beta = (0.5_f64 * f64::from(se)) as f32;
        assert!(!spa_beta_magnitude_matches_chi_square(
            score_beta, chi_square, se
        ));
    }

    #[test]
    fn spa_beta_matches_uses_absolute_floor_below_unit_root() {
        // Build beta from the f32 z the predicate divides. Casting
        // `root + 1e-6` to f32 can land just past the 1e-6 floor.
        let se = 1.0_f32;
        let chi_square = 0.25_f64;
        let root = chi_square.sqrt();
        let within = (f64::from(se) * (root + 0.5e-6)) as f32;
        let outside = (f64::from(se) * (root + 2e-6)) as f32;
        assert!(spa_beta_magnitude_matches_chi_square(
            within, chi_square, se
        ));
        assert!(!spa_beta_magnitude_matches_chi_square(
            outside, chi_square, se
        ));
        // Above unit root the denominator is the root, so the same absolute
        // miss is inside the relative bound and a 2e-5 miss is not.
        let large = 4.0_f64;
        let large_root = large.sqrt();
        assert!(spa_beta_magnitude_matches_chi_square(
            (f64::from(se) * (large_root + 1e-6)) as f32,
            large,
            se
        ));
        assert!(!spa_beta_magnitude_matches_chi_square(
            (f64::from(se) * (large_root + 2e-5)) as f32,
            large,
            se
        ));
    }

    fn score_row(se: Option<f32>) -> crate::entities::AssociationResult {
        use crate::entities::{
            AssociationResult, BinaryContingencyTable, ResultStatus, VariantPhenotypePair,
        };
        use std::sync::Arc;

        AssociationResult {
            variant_phenotype_pair: VariantPhenotypePair {
                variant_id: "chr1:100:A:G".to_string(),
                phenotype_id: Arc::from("phe"),
            },
            sample_set_id: Arc::from("ss"),
            chromosome: Arc::from("chr1"),
            position: 100,
            p_value: 0.2,
            score_p_value: Some(0.2),
            firth_p_value: None,
            spa_p_value: None,
            fe_p_value: None,
            error_details: None,
            error_kind: None,
            result_status: ResultStatus::Ok,
            score_beta: Some(0.11),
            firth_beta: None,
            score_odds_ratio: Some(0.11_f32.exp()),
            firth_odds_ratio: None,
            contingency_odds_ratio: None,
            beta: Some(0.11),
            standard_error: se,
            chi_square: Some(1.0),
            score_statistic: Some(1.5),
            score_variance: Some(4.0),
            regression_type: RegressionType::ScoreTest,
            table: BinaryContingencyTable {
                n_alt_cases: 5,
                n_alt_controls: 5,
                n_ref_cases: 20,
                n_ref_controls: 20,
                n: 50,
                n_cases: 25,
                n_controls: 25,
                n_alt_alleles: 10,
                n_ref_alleles: 40,
                min_cell_count: 5,
                n_gt_missing: 0,
            },
            forced_firth: None,
            forced_firth_attempted: None,
            genotype_recoded: None,
            reoriented: false,
            fisher_route: None,
            alleles: None,
        }
    }

    #[test]
    fn spa_headline_success_without_finite_se_stays_score_test() {
        let spa = SpaResult::from_ln_p(1e-6_f64.ln()).expect("valid p");
        for se in [None, Some(f32::NAN), Some(0.0), Some(-0.1)] {
            let row = apply_spa_success(score_row(se), 1.5, &spa);
            assert_eq!(row.regression_type, RegressionType::ScoreTest);
            assert_eq!(row.beta, row.score_beta);
            assert!(row.spa_p_value.is_none());
            assert_eq!(row.standard_error.map(f32::to_bits), se.map(f32::to_bits));
        }
    }

    #[test]
    fn spa_headline_success_with_se_writes_signed_beta_only() {
        let se = 0.25_f32;
        let spa = SpaResult::from_ln_p(1e-4_f64.ln()).expect("valid p");
        let before = score_row(Some(se));
        let score_beta = before.score_beta;
        let score_or = before.score_odds_ratio;
        let row = apply_spa_success(before, -2.0, &spa);
        assert_eq!(row.regression_type, RegressionType::SPA);
        assert_eq!(row.standard_error, Some(se));
        assert_eq!(row.score_beta, score_beta);
        assert_eq!(row.score_odds_ratio, score_or);
        assert_eq!(
            row.beta,
            Some(spa_headline_beta(-2.0, spa.chi_square(), f64::from(se)))
        );
        assert!(row.beta.unwrap() < 0.0);
    }

    fn lrt_pair_holds(beta: f32, standard_error: f32, chi_square: f64) -> bool {
        let z = f64::from(beta) / f64::from(standard_error);
        let target = chi_square.sqrt();
        (z.abs() - target).abs() / target.max(1.0) <= 1e-6
    }

    #[test]
    fn firth_lrt_standard_error_uses_stored_f32_beta_above_the_floor() {
        let beta = 0.1_f64 as f32 + f32::from_bits(1);
        let chi_square = 6.25_f64;
        let wald_se = 0.2_f32;
        let se = firth_lrt_standard_error(beta, chi_square, wald_se);
        assert!(
            se.is_finite() && se > 0.0,
            "LRT SE must be finite and positive, got {se}"
        );
        assert_ne!(se.to_bits(), wald_se.to_bits());
        assert!(
            lrt_pair_holds(beta, se, chi_square),
            "stored pair must satisfy the LRT invariant, beta={beta} se={se}"
        );
    }

    #[test]
    fn firth_lrt_standard_error_is_sign_invariant() {
        let chi_square = 4.0_f64;
        let wald_se = 0.15_f32;
        let positive = firth_lrt_standard_error(0.3, chi_square, wald_se);
        let negative = firth_lrt_standard_error(-0.3, chi_square, wald_se);
        assert_eq!(positive.to_bits(), negative.to_bits());
    }

    #[test]
    fn firth_lrt_standard_error_at_or_below_floor_keeps_finite_wald_se() {
        let beta = 0.25_f32;
        let wald_se = 0.08_f32;
        for chi_square in [0.0, CHI_SQUARE_FLOOR, CHI_SQUARE_FLOOR * 0.5, -1.0] {
            let se = firth_lrt_standard_error(beta, chi_square, wald_se);
            assert_eq!(
                se.to_bits(),
                wald_se.to_bits(),
                "chi_square={chi_square} must keep the Wald SE"
            );
            assert!(se > 0.0);
        }
    }

    #[test]
    fn firth_lrt_standard_error_returns_non_finite_wald_se_unchanged() {
        let beta = 0.4_f32;
        let chi_square = 9.0_f64;
        for wald_se in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let se = firth_lrt_standard_error(beta, chi_square, wald_se);
            assert_eq!(se.to_bits(), wald_se.to_bits());
        }
    }

    #[test]
    fn firth_lrt_standard_error_non_finite_chi_square_keeps_finite_wald_se() {
        let wald_se = 0.11_f32;
        for chi_square in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let se = firth_lrt_standard_error(0.2, chi_square, wald_se);
            assert_eq!(se.to_bits(), wald_se.to_bits());
        }
    }

    /// Above the floor, a cast that is not a positive finite f32 is not a
    /// stored width. Zero beta is the same arm: the inversion is 0.
    #[test]
    fn firth_lrt_standard_error_above_floor_without_positive_finite_width_is_nan() {
        let wald_se = 0.08_f32;
        let chi_square = CHI_SQUARE_FLOOR.next_up();
        assert!(chi_square > CHI_SQUARE_FLOOR);
        let zero = firth_lrt_standard_error(0.0, chi_square, wald_se);
        assert!(zero.is_nan());
        // |beta| / sqrt(chi2) underflows f32 (1e-46) and overflows it. The
        // curvature SE must not come back in its place.
        for (beta, chi) in [(0.1_f32, 1e90_f64), (1e38_f32, chi_square)] {
            let se = firth_lrt_standard_error(beta, chi, wald_se);
            assert!(se.is_nan(), "beta={beta} chi={chi} se={se}");
            assert_ne!(se.to_bits(), wald_se.to_bits());
        }
    }
}
