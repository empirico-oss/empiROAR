//! Composable, genotype-agnostic regression and correlation primitives.
//!
//! This foundational crate exposes narrow, borrow-based building blocks that
//! higher layers compose:
//!
//! - [`ols_solve`] / [`coefficient_inference`] — ordinary least squares and
//!   single-coefficient inference.
//! - [`covariate_residualize`] — a single covariate Cholesky factorization
//!   yielding the predictor/response residuals from which both the Frisch-Waugh
//!   slope and the partial correlation are derived (one factorization instead
//!   of three full designs per pair).
//! - [`logistic_irls`] / [`logistic_coefficient_inference`] — logistic
//!   regression via IRLS and single-coefficient Wald inference.
//! - [`pearson`] / [`partial_correlation`] — correlation with p-values,
//!   including covariate-adjusted (Frisch-Waugh) partial correlation.
//! - [`covariate_preflight`] — fitter-agnostic diagnosis and remediation of
//!   unfittable covariate designs (low contrast, rank deficiency, and separation).
//! - [`irls_kernel`] — the Bernoulli-deviance and weighted-design primitives on
//!   the logistic IRLS inner loop, shared with the GWAS null-model fitter so the
//!   two fitters cannot drift.
//! - [`fisher_exact_two_sided`] — two-sided Fisher's exact test on a 2x2 table,
//!   shared by the GWAS score path and the pheno-assoc preflight screen (both
//!   sibling crates, so neither can own it).
//!
//! All entry points take array views and never take ownership of the caller's
//! data. The crate intentionally has no run-error/telemetry dependencies;
//! consumers map [`RegressionError`] into their own taxonomies.

pub mod covariate_preflight;
pub mod irls_kernel;

mod correlation;
mod error;
mod fisher_exact;
mod logistic;
mod ols;
mod stats;

pub use correlation::{partial_correlation, pearson};
pub use error::RegressionError;
pub use fisher_exact::{
    fast_fisher_exact_p_value, fisher_exact_two_sided, fisher_exact_two_sided_neg_log10_p,
    fisher_support_size, ContingencyCounts,
};
pub use logistic::{logistic_coefficient_inference, logistic_irls, LogisticFit};
pub use ols::{
    coefficient_inference, covariate_residualize, ols_solve, CovariateResidualization, OlsFit,
    SlopeEstimate,
};
pub use stats::{
    chi2_1df_from_ln_sf, ln_norm_sf, neg_log10_chi2_1df_sf, two_sided_normal_p, two_sided_t_p,
    CoefficientStat, CorrelationStat, InvalidPValueFloor, PValueFloor,
};

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::{array, Array1, Array2};

    /// These tests assert exact statistical values, so they run unfloored: the
    /// floor must not perturb any p-value above it.
    const NO_FLOOR: PValueFloor = PValueFloor::none();

    fn design_with_intercept(cols: &[&[f64]]) -> Array2<f64> {
        let n = cols[0].len();
        let p = cols.len() + 1;
        let mut x = Array2::<f64>::zeros((n, p));
        for i in 0..n {
            x[[i, 0]] = 1.0;
            for (j, col) in cols.iter().enumerate() {
                x[[i, j + 1]] = col[i];
            }
        }
        x
    }

    #[test]
    fn ols_recovers_known_linear_relationship() {
        // y = 2 + 3*x exactly.
        let xcol = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let y = Array1::from(xcol.iter().map(|&x| 2.0 + 3.0 * x).collect::<Vec<_>>());
        let x = design_with_intercept(&[&xcol]);

        let fit = ols_solve(x.view(), y.view()).expect("fit");
        assert_abs_diff_eq!(fit.beta[0], 2.0, epsilon = 1e-9);
        assert_abs_diff_eq!(fit.beta[1], 3.0, epsilon = 1e-9);

        let stat = coefficient_inference(&fit, x.view(), y.view(), 1, NO_FLOOR).expect("inference");
        assert_abs_diff_eq!(stat.beta, 3.0, epsilon = 1e-9);
        // Perfect fit => ~zero residual variance => degenerate statistic, p=1.
        assert!(stat.se < 1e-6);
    }

    #[test]
    fn ols_inference_matches_hand_computed_slope_se() {
        // Simple regression with noise; compare slope SE to the closed form
        // se(b1) = sqrt( sigma2 / Sxx ), sigma2 = RSS/(n-2).
        let xcol = [1.0, 2.0, 3.0, 4.0, 5.0];
        let y = array![1.0, 1.9, 3.2, 3.9, 5.2];
        let x = design_with_intercept(&[&xcol]);
        let fit = ols_solve(x.view(), y.view()).expect("fit");
        let stat = coefficient_inference(&fit, x.view(), y.view(), 1, NO_FLOOR).expect("inference");

        // Hand-compute.
        let n = 5.0;
        let mean_x = 3.0;
        let sxx: f64 = xcol.iter().map(|&x| (x - mean_x).powi(2)).sum();
        let fitted: Vec<f64> = xcol
            .iter()
            .map(|&xi| fit.beta[0] + fit.beta[1] * xi)
            .collect();
        let rss: f64 = y
            .iter()
            .zip(fitted.iter())
            .map(|(&yi, &fi)| (yi - fi).powi(2))
            .sum();
        let sigma2 = rss / (n - 2.0);
        let expected_se = (sigma2 / sxx).sqrt();
        assert_abs_diff_eq!(stat.se, expected_se, epsilon = 1e-9);
        assert_abs_diff_eq!(stat.df, 3.0, epsilon = 1e-12);
    }

    #[test]
    fn ols_detects_rank_deficient_design() {
        // Two identical predictor columns => rank deficient.
        let col = [1.0, 2.0, 3.0, 4.0, 5.0];
        let mut x = Array2::<f64>::zeros((5, 3));
        for i in 0..5 {
            x[[i, 0]] = 1.0;
            x[[i, 1]] = col[i];
            x[[i, 2]] = col[i];
        }
        let y = Array1::from(col.to_vec());
        let err = ols_solve(x.view(), y.view()).unwrap_err();
        assert!(matches!(err, RegressionError::Singular(_)), "got {err:?}");
    }

    #[test]
    fn logistic_recovers_separated_direction_sign() {
        // Perfectly ordered but not fully separated: build a smooth logistic
        // response so IRLS converges and the slope sign is positive.
        let n = 400usize;
        let mut xcol = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let t = (i as f64 - n as f64 / 2.0) / (n as f64 / 4.0);
            xcol.push(t);
            let p = 1.0 / (1.0 + (-(0.8 * t)).exp());
            // Deterministic pseudo-random threshold.
            let u = ((i * 41 + 7) % 100) as f64 / 100.0;
            y.push(if u < p { 1.0 } else { 0.0 });
        }
        let x = design_with_intercept(&[&xcol]);
        let ya = Array1::from(y);
        let fit = logistic_irls(x.view(), ya.view(), None).expect("fit");
        assert!(
            fit.beta[1] > 0.0,
            "slope should be positive, got {}",
            fit.beta[1]
        );
        let stat = logistic_coefficient_inference(&fit, 1, NO_FLOOR).expect("inference");
        assert!(stat.se > 0.0 && stat.se.is_finite());
        assert!(stat.p_value >= 0.0 && stat.p_value <= 1.0);
    }

    /// The deviance used for step-halving takes a one-logarithm fast path for
    /// binary `y`. A fractional response exercises the general two-logarithm
    /// arm, and both must produce the same fit as the equivalent binary problem
    /// expressed with 0/1 values, so the optimization cannot silently change
    /// which step a fit accepts.
    #[test]
    fn logistic_deviance_fast_path_matches_general_form() {
        let n = 300usize;
        let mut xcol = Vec::with_capacity(n);
        let mut y_binary = Vec::with_capacity(n);
        for i in 0..n {
            let t = (i as f64 - n as f64 / 2.0) / (n as f64 / 4.0);
            xcol.push(t);
            let p = 1.0 / (1.0 + (-(0.7 * t)).exp());
            let u = ((i * 37 + 11) % 100) as f64 / 100.0;
            y_binary.push(if u < p { 1.0 } else { 0.0 });
        }
        let x = design_with_intercept(&[&xcol]);

        // Nudging y off the exact 0/1 values by an amount far below the
        // deviance slack routes it through the general arm; the fit must track.
        let y_frac = Array1::from(
            y_binary
                .iter()
                .map(|&v| if v > 0.5 { 1.0 - 1e-13 } else { 1e-13 })
                .collect::<Vec<_>>(),
        );
        let y_bin = Array1::from(y_binary);

        let fit_bin = logistic_irls(x.view(), y_bin.view(), None).expect("binary fit");
        let fit_frac = logistic_irls(x.view(), y_frac.view(), None).expect("fractional fit");

        assert_eq!(
            fit_bin.iterations, fit_frac.iterations,
            "both deviance arms must accept the same steps"
        );
        for (b, f) in fit_bin.beta.iter().zip(fit_frac.beta.iter()) {
            approx::assert_relative_eq!(b, f, epsilon = 1e-9);
        }
    }

    #[test]
    fn logistic_rejects_constant_response() {
        let xcol = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let x = design_with_intercept(&[&xcol]);
        let y = Array1::<f64>::zeros(6);
        let err = logistic_irls(x.view(), y.view(), None).unwrap_err();
        assert!(
            matches!(err, RegressionError::ConstantResponse(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn logistic_flags_perfect_separation() {
        // Fully separated: y = 0 for x<0, y = 1 for x>0. IRLS weights collapse.
        let xcol = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0, -2.5, 2.5];
        let x = design_with_intercept(&[&xcol]);
        let y = array![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0];
        let err = logistic_irls(x.view(), y.view(), None).unwrap_err();
        assert!(
            matches!(
                err,
                RegressionError::PerfectSeparation(_) | RegressionError::NonConvergence(_)
            ),
            "expected separation/non-convergence, got {err:?}"
        );
    }

    #[test]
    fn pearson_matches_known_value() {
        // Perfect positive correlation.
        let x = array![1.0, 2.0, 3.0, 4.0, 5.0];
        let y = array![2.0, 4.0, 6.0, 8.0, 10.0];
        let stat = pearson(x.view(), y.view(), NO_FLOOR).expect("pearson");
        assert_abs_diff_eq!(stat.r, 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(stat.r2, 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(stat.df, 3.0, epsilon = 1e-12);
    }

    #[test]
    fn pearson_negative_correlation() {
        let x = array![1.0, 2.0, 3.0, 4.0, 5.0];
        let y = array![5.0, 4.0, 3.0, 2.0, 1.0];
        let stat = pearson(x.view(), y.view(), NO_FLOOR).expect("pearson");
        assert_abs_diff_eq!(stat.r, -1.0, epsilon = 1e-12);
    }

    #[test]
    fn pearson_rejects_constant_input() {
        let x = array![1.0, 1.0, 1.0, 1.0];
        let y = array![1.0, 2.0, 3.0, 4.0];
        let err = pearson(x.view(), y.view(), NO_FLOOR).unwrap_err();
        assert!(
            matches!(err, RegressionError::ConstantResponse(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn partial_correlation_equals_frisch_waugh_residual_correlation() {
        // Build predictor and response that both depend on a covariate z, plus
        // an independent shared component. Residualize each on [1, z] and
        // confirm partial_correlation matches pearson of the residuals.
        let z = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let pred = [0.1, 1.2, 2.0, 2.9, 4.1, 5.2, 5.8, 7.3];
        let out = [1.0, 1.1, 3.0, 2.8, 5.2, 4.9, 7.1, 6.8];

        let design = design_with_intercept(&[&z]);
        let pred_a = Array1::from(pred.to_vec());
        let out_a = Array1::from(out.to_vec());

        let fit_pred = ols_solve(design.view(), pred_a.view()).expect("pred fit");
        let fit_out = ols_solve(design.view(), out_a.view()).expect("out fit");
        let res_pred = fit_pred.residuals(design.view(), pred_a.view());
        let res_out = fit_out.residuals(design.view(), out_a.view());

        let partial =
            partial_correlation(res_pred.view(), res_out.view(), 1, NO_FLOOR).expect("partial");
        let raw = pearson(res_pred.view(), res_out.view(), NO_FLOOR).expect("raw");
        // Same r; df differs (partial reduces by covariate count).
        assert_abs_diff_eq!(partial.r, raw.r, epsilon = 1e-12);
        assert_abs_diff_eq!(
            partial.df,
            res_pred.len() as f64 - 1.0 - 2.0,
            epsilon = 1e-12
        );
    }

    #[test]
    fn frisch_waugh_slope_matches_full_design_coefficient_inference() {
        // The FWL slope/SE/t/p derived from a single covariate residualization
        // must be numerically identical to fitting the full design and reading
        // off the predictor coefficient.
        let z1 = [0.3, 1.1, 2.4, 3.0, 4.7, 5.2, 6.1, 7.9, 8.3, 9.0];
        let z2 = [1.0, 0.4, 2.2, 1.1, 3.3, 2.0, 4.4, 3.1, 5.5, 4.2];
        let pred = [0.5, 1.4, 1.9, 3.2, 4.1, 5.0, 6.3, 7.1, 8.4, 9.2];
        let out = [1.1, 2.0, 2.9, 4.2, 4.8, 6.1, 6.9, 8.3, 8.8, 10.2];

        let n = pred.len();
        let full = {
            let mut x = Array2::<f64>::zeros((n, 4));
            for i in 0..n {
                x[[i, 0]] = 1.0;
                x[[i, 1]] = z1[i];
                x[[i, 2]] = z2[i];
                x[[i, 3]] = pred[i];
            }
            x
        };
        let y = Array1::from(out.to_vec());
        let full_fit = ols_solve(full.view(), y.view()).expect("full fit");
        let full_stat =
            coefficient_inference(&full_fit, full.view(), y.view(), 3, NO_FLOOR).expect("infer");

        let cov = {
            let mut z = Array2::<f64>::zeros((n, 3));
            for i in 0..n {
                z[[i, 0]] = 1.0;
                z[[i, 1]] = z1[i];
                z[[i, 2]] = z2[i];
            }
            z
        };
        let pred_a = Array1::from(pred.to_vec());
        let resid =
            covariate_residualize(cov.view(), pred_a.view(), y.view()).expect("residualize");
        let fwl_stat = resid.predictor_slope(NO_FLOOR).expect("slope").stat;

        assert_abs_diff_eq!(fwl_stat.beta, full_stat.beta, epsilon = 1e-9);
        assert_abs_diff_eq!(fwl_stat.se, full_stat.se, epsilon = 1e-9);
        assert_abs_diff_eq!(fwl_stat.statistic, full_stat.statistic, epsilon = 1e-9);
        assert_abs_diff_eq!(fwl_stat.p_value, full_stat.p_value, epsilon = 1e-9);
        assert_abs_diff_eq!(fwl_stat.df, full_stat.df, epsilon = 1e-12);
    }

    #[test]
    fn frisch_waugh_slope_rejects_constant_predictor() {
        // A constant predictor is collinear with the intercept: its residual
        // after covariate adjustment is ~0, so the slope is not identifiable.
        let z = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let pred = [1.0_f64; 8];
        let out = [1.0, 2.1, 2.9, 4.2, 4.8, 6.1, 6.9, 8.3];
        let cov = design_with_intercept(&[&z]);
        let resid = covariate_residualize(
            cov.view(),
            Array1::from(pred.to_vec()).view(),
            Array1::from(out.to_vec()).view(),
        )
        .expect("residualize");
        let err = resid.predictor_slope(NO_FLOOR).unwrap_err();
        assert!(
            matches!(err, RegressionError::DegeneratePredictor(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn frisch_waugh_slope_rejects_near_collinear_predictor() {
        // A varying predictor that is an exact linear combination of
        // covariates residualizes to ~0; the relative rank-deficiency guard
        // must reject it rather than amplifying numerical noise into a slope.
        let age = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let pc1 = [1.0, 0.4, 2.2, 1.1, 3.3, 2.0, 4.4, 3.1, 5.5, 4.2];
        let pred: Vec<f64> = age
            .iter()
            .zip(pc1.iter())
            .map(|(&a, &p)| 2.0 * a + 3.0 * p + 1e-12 * (a - p))
            .collect();
        let out = [1.1, 2.0, 2.9, 4.2, 4.8, 6.1, 6.9, 8.3, 8.8, 10.2];
        let cov = design_with_intercept(&[&age, &pc1]);
        let resid = covariate_residualize(
            cov.view(),
            Array1::from(pred).view(),
            Array1::from(out.to_vec()).view(),
        )
        .expect("residualize");
        let err = resid.predictor_slope(NO_FLOOR).unwrap_err();
        assert!(
            matches!(err, RegressionError::DegeneratePredictor(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn frisch_waugh_slope_accepts_non_collinear_predictor() {
        // Same covariates, but the predictor carries an independent component
        // large enough to survive the relative rank-deficiency guard.
        let age = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let pc1 = [1.0, 0.4, 2.2, 1.1, 3.3, 2.0, 4.4, 3.1, 5.5, 4.2];
        let pred: Vec<f64> = age
            .iter()
            .zip(pc1.iter())
            .map(|(&a, &p)| 2.0 * a + 3.0 * p + 0.1 * a * a)
            .collect();
        let out = [1.1, 2.0, 2.9, 4.2, 4.8, 6.1, 6.9, 8.3, 8.8, 10.2];
        let cov = design_with_intercept(&[&age, &pc1]);
        let resid = covariate_residualize(
            cov.view(),
            Array1::from(pred).view(),
            Array1::from(out.to_vec()).view(),
        )
        .expect("residualize");
        let stat = resid.predictor_slope(NO_FLOOR).expect("slope").stat;
        assert!(stat.beta.is_finite());
        assert!(stat.se.is_finite() && stat.se > 0.0);
    }

    #[test]
    fn frisch_waugh_slope_rejects_all_zero_predictor() {
        let z = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let pred = [0.0_f64; 8];
        let out = [1.0, 2.1, 2.9, 4.2, 4.8, 6.1, 6.9, 8.3];
        let cov = design_with_intercept(&[&z]);
        let resid = covariate_residualize(
            cov.view(),
            Array1::from(pred.to_vec()).view(),
            Array1::from(out.to_vec()).view(),
        )
        .expect("residualize");
        let err = resid.predictor_slope(NO_FLOOR).unwrap_err();
        assert!(
            matches!(err, RegressionError::DegeneratePredictor(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn covariate_residualize_rejects_rank_deficient_design() {
        // Two identical covariate columns make Z'Z rank deficient; the shared
        // values-only SVD rank gate must surface Singular rather than silently
        // producing garbage residuals.
        let col = [0.3, 1.1, 2.4, 3.0, 4.7, 5.2, 6.1, 7.9];
        let n = col.len();
        let mut cov = Array2::<f64>::zeros((n, 3));
        for i in 0..n {
            cov[[i, 0]] = 1.0;
            cov[[i, 1]] = col[i];
            cov[[i, 2]] = col[i];
        }
        let pred = Array1::from(col.to_vec());
        let out = Array1::from(col.iter().map(|&v| 2.0 * v).collect::<Vec<_>>());
        let err = covariate_residualize(cov.view(), pred.view(), out.view()).unwrap_err();
        assert!(matches!(err, RegressionError::Singular(_)), "got {err:?}");
    }

    #[test]
    fn frisch_waugh_partial_correlation_matches_separate_residualization() {
        // Residuals from the shared factorization must match residualizing each
        // response independently, so the partial correlation is unchanged.
        let z = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let pred = [0.1, 1.2, 2.0, 2.9, 4.1, 5.2, 5.8, 7.3];
        let out = [1.0, 1.1, 3.0, 2.8, 5.2, 4.9, 7.1, 6.8];
        let design = design_with_intercept(&[&z]);
        let pred_a = Array1::from(pred.to_vec());
        let out_a = Array1::from(out.to_vec());

        let fit_pred = ols_solve(design.view(), pred_a.view()).expect("pred fit");
        let fit_out = ols_solve(design.view(), out_a.view()).expect("out fit");
        let res_pred = fit_pred.residuals(design.view(), pred_a.view());
        let res_out = fit_out.residuals(design.view(), out_a.view());

        let shared =
            covariate_residualize(design.view(), pred_a.view(), out_a.view()).expect("shared");

        for i in 0..z.len() {
            assert_abs_diff_eq!(shared.predictor_residual[i], res_pred[i], epsilon = 1e-9);
            assert_abs_diff_eq!(shared.response_residual[i], res_out[i], epsilon = 1e-9);
        }
    }

    #[test]
    fn response_residual_has_no_variation_when_fully_explained_by_covariate() {
        let z = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let out: Vec<f64> = z.iter().map(|&zi| 3.0 + 2.0 * zi).collect();
        let pred = [5.0, 1.0, 4.0, 2.0, 7.0, 3.0, 6.0, 0.0];
        let design = design_with_intercept(&[&z]);
        let pred_a = Array1::from(pred.to_vec());
        let out_a = Array1::from(out);
        let shared =
            covariate_residualize(design.view(), pred_a.view(), out_a.view()).expect("shared");
        assert!(
            shared.predictor_residual_has_variation(),
            "predictor still varies after covariate adjustment"
        );
        assert!(
            !shared.response_residual_has_variation(),
            "response is an affine function of the covariate"
        );
    }

    /// Without the response guard this returned `Ok` with `beta = 0`,
    /// `se = 0`, `p = 1.0` — a row indistinguishable from a genuine null
    /// result. Case (a): the response is raw-constant.
    #[test]
    fn slope_rejects_raw_constant_response() {
        let z = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let pred = [0.1, 1.2, 2.0, 2.9, 4.1, 5.2, 5.8, 7.3];
        let out = [4.0_f64; 8];
        let cov = design_with_intercept(&[&z]);
        let resid = covariate_residualize(
            cov.view(),
            Array1::from(pred.to_vec()).view(),
            Array1::from(out.to_vec()).view(),
        )
        .expect("residualize");
        let err = resid.predictor_slope(NO_FLOOR).unwrap_err();
        assert!(
            matches!(err, RegressionError::DegenerateResponse(_)),
            "got {err:?}"
        );
    }

    /// Case (b): the response varies but is an affine function of the
    /// covariate, so it residualizes to ~0 while the predictor residual still
    /// varies. Reusing `ConstantResponse` here would misreport a response that
    /// demonstrably varies, which is why the variant is distinct.
    #[test]
    fn slope_rejects_response_fully_explained_by_covariates() {
        let z = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let out: Vec<f64> = z.iter().map(|&zi| 3.0 + 2.0 * zi).collect();
        let pred = [5.0, 1.0, 4.0, 2.0, 7.0, 3.0, 6.0, 0.0];
        let cov = design_with_intercept(&[&z]);
        let resid = covariate_residualize(
            cov.view(),
            Array1::from(pred.to_vec()).view(),
            Array1::from(out).view(),
        )
        .expect("residualize");
        assert!(
            resid.predictor_residual_has_variation(),
            "the predictor axis is fine; only the response is unidentifiable"
        );
        let err = resid.predictor_slope(NO_FLOOR).unwrap_err();
        assert!(
            matches!(err, RegressionError::DegenerateResponse(_)),
            "got {err:?}"
        );
    }

    /// A deterministic pseudo-random sequence, so the scale-sensitivity tests
    /// below are reproducible without pulling in an RNG dependency.
    fn pseudo_random(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                // xorshift64*, then map to roughly N(0, 1) via the mean of
                // uniforms; the distribution only has to be non-degenerate.
                let mut acc = 0.0;
                for _ in 0..4 {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    acc += (state >> 11) as f64 / (1u64 << 53) as f64;
                }
                acc - 2.0
            })
            .collect()
    }

    /// A residual-variation guard must judge a residual against the variable's
    /// own *variation*, never its *magnitude*. Adding a constant to a response
    /// changes no statistical property of the pair, so it must not change the
    /// verdict.
    ///
    /// This is a regression test for a real false-positive regime rather than a
    /// theoretical nicety. The guard scaled its tolerance by the
    /// uncentered `sum y^2`, so a large mean offset inflated the threshold
    /// without bound: at `n = 4000` a healthy `sd = 1` response was accepted at
    /// mean `0` but rejected as `DegenerateResponse` at mean `1e6` — the same
    /// data, shifted. Runs with `--normalize-responses false` on raw-unit
    /// assays sit exactly there, where the symptom is silently deleted
    /// associations rather than a visible error.
    #[test]
    fn slope_verdict_is_invariant_to_a_response_mean_offset() {
        let n = 4000;
        let z = pseudo_random(n, 0x1234);
        let noise = pseudo_random(n, 0xABCD);
        let pred = pseudo_random(n, 0x5EED);
        let cov = design_with_intercept(&[&z]);
        let pred_a = Array1::from(pred);

        let baseline = {
            let y = Array1::from(noise.clone());
            covariate_residualize(cov.view(), pred_a.view(), y.view())
                .expect("residualize")
                .predictor_slope(NO_FLOOR)
                .map(|estimate| estimate.stat)
                .expect("a varying response is identifiable at mean 0")
        };

        // Sweeps past `1 / (n * EPSILON) = 1.13e12`, the crossover of the
        // magnitude-scaled constant pre-gate, which the first fix leaves in place. Below
        // that boundary the defect is invisible, which is why the original
        // sweep stopped at `1e9` and guarded nothing.
        for offset in [1e2, 1e4, 1e5, 1e6, 1e9, 1e12, 1e13] {
            let y = Array1::from(noise.iter().map(|&v| v + offset).collect::<Vec<_>>());
            let stat = covariate_residualize(cov.view(), pred_a.view(), y.view())
                .expect("residualize")
                .predictor_slope(NO_FLOOR)
                .map(|estimate| estimate.stat)
                .unwrap_or_else(|e| {
                    panic!(
                        "shifting the response by {offset:e} must not make it \
                         degenerate; the slope is offset-invariant: {e:?}"
                    )
                });
            // The offset is absorbed by the intercept, so the slope itself is
            // unchanged up to the roundoff of representing y at that magnitude.
            // Storing y at `offset` quantizes it to `ulp(offset)`, and that
            // perturbation propagates into the slope; below `1e9` it is orders
            // under the relative bound, at `1e12` and above it dominates, so
            // the bound admits it rather than pretending the input survived
            // intact. It stays proportional to the mechanism, so it cannot
            // absorb a verdict change.
            let drift_bound = 1e-6 * baseline.beta.abs().max(1e-6) + f64::EPSILON * offset;
            assert!(
                (stat.beta - baseline.beta).abs() <= drift_bound,
                "beta drifted under a pure offset of {offset:e}: {} vs {}",
                stat.beta,
                baseline.beta
            );
        }
    }

    /// The `n` axis of the same defect, and the dangerous one: a
    /// magnitude-scaled constant pre-gate has threshold `max|v|^2 * n^3 * EPS^2`
    /// while the data's own variation grows only as `n`, so the false-rejection
    /// boundary `offset >= 1 / (n * EPSILON)` *falls* as the cohort grows —
    /// `1.13e12` at `n = 4000` but `4.50e10` at `n = 100_000`. Biobank-scale
    /// runs are the most exposed, not the least.
    #[test]
    fn slope_verdict_is_offset_invariant_at_biobank_scale() {
        let n = 100_000;
        let z = pseudo_random(n, 0x2468);
        let noise = pseudo_random(n, 0x1357);
        let pred = pseudo_random(n, 0x9BDF);
        let cov = design_with_intercept(&[&z]);
        let pred_a = Array1::from(pred);

        // 1e11 is above `1 / (n * EPSILON) = 4.50e10` here and below it at
        // `n = 4000`, so this case isolates the `n` scaling specifically.
        let y = Array1::from(noise.iter().map(|&v| v + 1e11).collect::<Vec<_>>());
        let stat = covariate_residualize(cov.view(), pred_a.view(), y.view())
            .expect("residualize")
            .predictor_slope(NO_FLOOR)
            .map(|estimate| estimate.stat)
            .unwrap_or_else(|e| {
                panic!(
                    "an sd = 1 response at n = {n} shifted by 1e11 carries full \
                     variation; rejecting it deletes real associations: {e:?}"
                )
            });
        assert!(
            stat.beta.is_finite() && stat.se > 0.0,
            "expected a usable estimate, got beta {} se {}",
            stat.beta,
            stat.se
        );
    }

    /// The counterpart guarantee: offset invariance must not have been bought
    /// by letting true degeneracy through. A raw-constant response has no
    /// variation at *any* magnitude, including magnitudes where its centered
    /// sum of squares is pure float noise rather than exactly zero.
    #[test]
    fn slope_rejects_a_constant_response_at_every_magnitude() {
        let n = 4000;
        let z = pseudo_random(n, 0x7777);
        let pred = pseudo_random(n, 0x8888);
        let cov = design_with_intercept(&[&z]);
        let pred_a = Array1::from(pred);

        // Extends past the magnitudes the offset sweep now admits as healthy,
        // so the two tests bracket the same region from opposite sides: varying
        // data at 1e12/1e13 must be accepted, constant data there rejected.
        //
        // 7.7 and 123456.789 are not incidental. Unlike the powers of ten they
        // have no exact f64 mean at these `n`, so their deviations are uniformly
        // nonzero roundoff — the case a spread-relative gate gets wrong unless
        // the centered sum of squares is corrected, because the noise then
        // scales with the reference and the ratio never trips. They fail against
        // a naive `max |v - mean|` gate and pass against the corrected form.
        for constant in [0.0, 1.0, 7.0, 7.7, 123456.789, 1e6, 1e9, 1e12, 1e13] {
            let y = Array1::from(vec![constant; n]);
            let err = covariate_residualize(cov.view(), pred_a.view(), y.view())
                .expect("residualize")
                .predictor_slope(NO_FLOOR)
                .map(|estimate| estimate.stat)
                .expect_err("a constant response is never identifiable");
            assert!(
                matches!(err, RegressionError::DegenerateResponse(_)),
                "constant {constant:e} must be DegenerateResponse, got {err:?}"
            );
        }
    }

    /// Collinearity detection must also be magnitude-independent: a response
    /// that is an exact affine function of the covariate residualizes to
    /// roundoff, and that roundoff grows with the response's magnitude. Pin
    /// that a large offset or a large slope does not lift the residual above
    /// the tolerance and turn an unidentifiable pair into a reported estimate.
    #[test]
    fn slope_rejects_a_collinear_response_at_every_magnitude() {
        let n = 4000;
        let z = pseudo_random(n, 0x9999);
        let pred = pseudo_random(n, 0xAAAA);
        let cov = design_with_intercept(&[&z]);
        let pred_a = Array1::from(pred);

        for (intercept, slope) in [(0.0, 1.0), (3.0, 2.0), (1e6, 2.0), (-5.0, 1e6)] {
            let y = Array1::from(z.iter().map(|&v| intercept + slope * v).collect::<Vec<_>>());
            let err = covariate_residualize(cov.view(), pred_a.view(), y.view())
                .expect("residualize")
                .predictor_slope(NO_FLOOR)
                .map(|estimate| estimate.stat)
                .expect_err("an affine function of the covariate has no residual");
            assert!(
                matches!(err, RegressionError::DegenerateResponse(_)),
                "y = {intercept:e} + {slope:e}*z must be DegenerateResponse, \
                 got {err:?}"
            );
        }
    }

    /// A response that is *nearly* explained by the covariates still carries a
    /// real, if small, residual. The guard must not round that away: high
    /// covariate `R^2` is a legitimate modelling situation, not degeneracy, and
    /// it must stay identifiable even at a large mean offset (the two
    /// conditions that compound into a false rejection).
    ///
    /// The noise levels here sit above the guard's resolution limit, which
    /// `slope_resolution_limit_is_relative_residual_variance` states exactly.
    #[test]
    fn slope_accepts_a_response_nearly_explained_by_covariates() {
        let n = 4000;
        let z = pseudo_random(n, 0xBBBB);
        let noise = pseudo_random(n, 0xCCCC);
        let pred = pseudo_random(n, 0xDDDD);
        let cov = design_with_intercept(&[&z]);
        let pred_a = Array1::from(pred);

        for offset in [0.0, 1e6] {
            for noise_sd in [1e-1, 1e-2, 1e-3, 1e-4] {
                let y = Array1::from(
                    z.iter()
                        .zip(noise.iter())
                        .map(|(&zi, &ni)| offset + 2.0 * zi + noise_sd * ni)
                        .collect::<Vec<_>>(),
                );
                let stat = covariate_residualize(cov.view(), pred_a.view(), y.view())
                    .expect("residualize")
                    .predictor_slope(NO_FLOOR)
                    .map(|estimate| estimate.stat)
                    .unwrap_or_else(|e| {
                        panic!(
                            "a response with genuine residual variation \
                             (noise sd {noise_sd:e}, offset {offset:e}) is \
                             identifiable: {e:?}"
                        )
                    });
                assert!(
                    stat.beta.is_finite() && stat.se.is_finite() && stat.se > 0.0,
                    "expected a usable estimate, got beta {} se {}",
                    stat.beta,
                    stat.se
                );
            }
        }
    }

    /// The guard's resolution limit, stated as a property rather than left for
    /// a caller to discover from a surprising `DegenerateResponse`.
    ///
    /// Because the tolerance is `centered_ss * n * EPS` and
    /// `resid_ss / centered_ss == 1 - R^2`, the response is rejected exactly
    /// when `1 - R^2 <= n * EPS`. So the limit is a *relative* residual
    /// variance, independent of the response's units and offset — which is the
    /// whole point of the centered reference. At `n = 4000` that is
    /// `R^2 > 1 - 8.9e-13`; a residual that small is at the level of the
    /// residualization's own roundoff, so refusing to report a slope from it is
    /// correct rather than conservative.
    ///
    /// Pinning the crossover both ways guards against a future retune silently
    /// widening the rejection band into legitimate high-`R^2` fits.
    #[test]
    fn slope_resolution_limit_is_relative_residual_variance() {
        let n = 4000;
        let z = pseudo_random(n, 0xEEEE);
        let noise = pseudo_random(n, 0xFFFF);
        let pred = pseudo_random(n, 0x1111);
        let cov = design_with_intercept(&[&z]);
        let pred_a = Array1::from(pred);

        let verdict = |noise_sd: f64, offset: f64| -> bool {
            let y = Array1::from(
                z.iter()
                    .zip(noise.iter())
                    .map(|(&zi, &ni)| offset + 2.0 * zi + noise_sd * ni)
                    .collect::<Vec<_>>(),
            );
            covariate_residualize(cov.view(), pred_a.view(), y.view())
                .expect("residualize")
                .predictor_slope(NO_FLOOR)
                .map(|estimate| estimate.stat)
                .is_ok()
        };

        // Comfortably above the limit: identifiable. Comfortably below: not.
        assert!(verdict(1e-4, 0.0), "1e-4 residual noise is resolvable");
        assert!(
            !verdict(1e-8, 0.0),
            "a residual at 1e-8 is below the roundoff of the residualization, \
             so no slope should be reported from it"
        );

        // The crossover is offset-invariant *for a signal the representation
        // can still hold*. This is the property the uncentered reference
        // violated, and it is the one that matters: a residual of 1e-4 at a
        // mean of 1e9 is far above `ulp(1e9) = 2.2e-7`, so the data is intact
        // and the verdict must not move.
        //
        // The invariance is deliberately not asserted below the representation
        // grid. At `noise = 1e-8` and offset `1e9` the signal is two orders
        // *under* `ulp(y)`, so it is destroyed when `y` is stored — measured:
        // the residual sum of squares inflates 152x, from 4.1e-13 to 6.1e-11,
        // and now describes roundoff rather than data. No tolerance rule can
        // recover a verdict about information that no longer exists, so
        // asserting invariance there would be asserting the impossible.
        for offset in [1e3, 1e6, 1e9] {
            assert!(
                verdict(1e-4, offset),
                "a 1e-4 residual is well above ulp(y) at offset {offset:e}, so \
                 it must stay identifiable"
            );
        }
    }

    /// An exact fit passes both degeneracy guards and still produces no usable
    /// inference, because the guards reject an axis with no residual
    /// *variation* — a different condition from a residual-on-residual fit with
    /// no *error*.
    ///
    /// This pins the reachability of the collapsed-`sse` region, which would
    /// otherwise be asserted away as unreachable legacy
    /// (`debug_assert!(se > 1e-300)`). It is not unreachable: when the response
    /// is an exact affine function of the *predictor* (a duplicated or
    /// unit-rescaled phenotype), both axes vary, both guards correctly pass,
    /// and `sse` collapses anyway. That assertion fails seven pheno-assoc
    /// tests.
    ///
    /// # What is asserted, and why not `se`
    ///
    /// `se` itself is not portable here and must not be pinned. `sse` is a
    /// cancellation subtraction, so it reaches exactly `0.0` only on
    /// bit-for-bit cancellation and `se = sqrt(sigma2 / s_xx)` amplifies any
    /// surviving residue: this fixture yields `se = 0` on macOS/Accelerate and
    /// `se = 1.1e-8` on the CI x86-64-v3/MKL release build. A variant of
    /// this test bounded `se/|beta|`, which tolerated that spread but still
    /// described a symptom rather than the contract.
    ///
    /// What must hold on every host is the *verdict*: `beta` is the exact slope
    /// and the p-value is the limit a divergent `t` implies. Under the former
    /// absolute `se > 1e-300` branch this fixture reported `p = 1.0` on one
    /// host and `p = 0.0` on the other — opposite extremes of the scale from
    /// identical input — so asserting the p-value is precisely what pins the
    /// fix.
    #[test]
    fn an_exact_fit_reports_the_limiting_p_value_on_every_host() {
        let z = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let pred = [5.0, 1.0, 4.0, 2.0, 7.0, 3.0, 6.0, 0.0, 9.0, 8.0];
        // The response varies and is not explained by `z`, so neither guard
        // fires; it *is* explained exactly by the predictor, so SSE collapses.
        let out: Vec<f64> = pred.iter().map(|&p| 10.0 + 2.0 * p).collect();

        let cov = design_with_intercept(&[&z]);
        let resid = covariate_residualize(
            cov.view(),
            Array1::from(pred.to_vec()).view(),
            Array1::from(out).view(),
        )
        .expect("residualize");

        assert!(
            resid.predictor_residual_has_variation(),
            "the predictor axis varies, so the predictor guard must not fire"
        );
        assert!(
            resid.response_residual_has_variation(),
            "the response axis varies, so the response guard must not fire: \
             this is exactly why the exact-fit region is not unreachable"
        );

        let slope = resid
            .predictor_slope(NO_FLOOR)
            .expect("both guards pass, so an estimate is returned");
        assert!(
            slope.numerically_exact,
            "the fixture is an exact affine copy, so the flag must say so"
        );
        let stat = slope.stat;

        // The slope is exact and portable: the response is 10 + 2*predictor.
        assert_abs_diff_eq!(stat.beta, 2.0, epsilon = 1e-9);

        // Unfloored, the limit of a divergent t is exactly 0 — not the `1.0`
        // the former absolute branch reported when the cancellation happened to
        // be exact.
        assert_eq!(
            stat.p_value, 0.0,
            "an exact fit reports the limiting p-value, unfloored"
        );
        assert_eq!(
            stat.statistic,
            f64::INFINITY,
            "t diverges as se -> 0, with the sign of a positive beta"
        );

        // The floor applies to this path like any other, so a configured floor
        // is what a consumer actually sees.
        let floored = resid
            .predictor_slope(PValueFloor::default())
            .expect("estimate")
            .stat;
        assert_eq!(floored.p_value, f64::MIN_POSITIVE);
        assert_eq!(floored.beta, stat.beta, "the floor never touches beta");
    }

    /// The full-design path must reach the same verdict as the FWL path, and
    /// must reach it for the same reason: a *relative* comparison against
    /// centered variation.
    ///
    /// The offset sweep is the part that matters. `coefficient_inference`
    /// computes its own reference, and the first draft used an uncentered
    /// `sum y^2`; an intercept absorbs a mean offset exactly, so `rss` does not
    /// move while that reference grows as `offset^2`. At `offset = 1e6` this
    /// fixture's real residual was swallowed and a `t ~ 5.75e3` association was
    /// reported as a perfect fit. Sweeping the offset is what catches that,
    /// because the correct answer is identical at every offset.
    #[test]
    fn full_design_inference_is_offset_invariant_and_agrees_with_the_fwl_path() {
        let n = 400;
        let xcol: Vec<f64> = (0..n).map(|i| (i as f64) / 40.0).collect();
        let mut x = Array2::<f64>::zeros((n, 2));
        for i in 0..n {
            x[[i, 0]] = 1.0;
            x[[i, 1]] = xcol[i];
        }

        // A resolvable residual, so "exact fit" is the wrong answer everywhere.
        // The sawtooth is not exactly orthogonal to the linear term, so it
        // biases beta slightly off 2.0; that is fine and deliberately not
        // asserted, because the property under test is that *nothing* moves
        // with the offset, not what the unbiased slope would be.
        let residual_of = |i: usize| 1e-2 * ((i % 7) as f64 - 3.0);
        let mut baseline: Option<(f64, f64)> = None;

        for offset in [0.0_f64, 1e3, 1e6, 1e9] {
            let y = Array1::from(
                (0..n)
                    .map(|i| offset + 2.0 * xcol[i] + residual_of(i))
                    .collect::<Vec<_>>(),
            );
            let fit = ols_solve(x.view(), y.view()).expect("fit");
            let stat =
                coefficient_inference(&fit, x.view(), y.view(), 1, NO_FLOOR).expect("inference");

            assert!(
                stat.statistic.is_finite(),
                "a residual of ~1.6e-1 is real variation, so the statistic must \
                 stay finite; at offset {offset:e} an uncentered reference \
                 reported it as a perfect fit"
            );
            assert!(stat.se > 0.0, "a real residual yields a positive se");

            // Both the estimate and the verdict are the same at every offset.
            // The tolerance is relative and loose because storing a 1e-2
            // residual on top of a 1e9 value costs real significand bits in
            // forming `y` itself — measured at 1.8e-6 relative on the
            // statistic, which is not what is under test. It is still nine
            // orders tighter than the failure being guarded against, where the
            // statistic moved from 5.75e3 to infinity.
            let (beta0, t0) = *baseline.get_or_insert((stat.beta, stat.statistic));
            assert_abs_diff_eq!(stat.beta, beta0, epsilon = beta0.abs() * 1e-5);
            assert_abs_diff_eq!(stat.statistic, t0, epsilon = t0.abs() * 1e-5);
        }
    }

    /// Both OLS paths must agree on an exact fit, not merely on ordinary fits.
    /// They compute `sse` differently (`s_yy - beta * s_xy` versus
    /// `sum (y - Xb)^2`) and derive their references differently, so agreement
    /// here is the property that keeps one code path's answer from depending on
    /// which entry point a caller used.
    #[test]
    fn both_ols_paths_report_the_same_exact_fit_verdict() {
        let z = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let pred = [5.0, 1.0, 4.0, 2.0, 7.0, 3.0, 6.0, 0.0, 9.0, 8.0];
        let out: Vec<f64> = pred.iter().map(|&p| 10.0 + 2.0 * p).collect();
        let n = pred.len();

        let mut full = Array2::<f64>::zeros((n, 3));
        for i in 0..n {
            full[[i, 0]] = 1.0;
            full[[i, 1]] = z[i];
            full[[i, 2]] = pred[i];
        }
        let y = Array1::from(out);
        let full_fit = ols_solve(full.view(), y.view()).expect("full fit");
        let full_stat = coefficient_inference(&full_fit, full.view(), y.view(), 2, NO_FLOOR)
            .expect("full inference");

        let cov = design_with_intercept(&[&z]);
        let fwl_stat =
            covariate_residualize(cov.view(), Array1::from(pred.to_vec()).view(), y.view())
                .expect("residualize")
                .predictor_slope(NO_FLOOR)
                .expect("fwl slope")
                .stat;

        assert_abs_diff_eq!(full_stat.beta, 2.0, epsilon = 1e-9);
        assert_abs_diff_eq!(fwl_stat.beta, full_stat.beta, epsilon = 1e-9);
        assert_eq!(
            fwl_stat.p_value, full_stat.p_value,
            "the two OLS entry points must not disagree on a perfect fit"
        );
        assert_eq!(fwl_stat.statistic, full_stat.statistic);
        assert_eq!(full_stat.p_value, 0.0, "unfloored, the limit is 0");
    }

    /// The reported verdict must agree with the correlation columns computed
    /// from the same residuals. A perfect relationship described as maximally
    /// significant by one half of the row and maximally *insignificant* by the
    /// other was the self-contradiction the absolute branch produced.
    #[test]
    fn an_exact_fit_agrees_with_the_partial_correlation_on_the_same_row() {
        let z = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let pred = [5.0, 1.0, 4.0, 2.0, 7.0, 3.0, 6.0, 0.0, 9.0, 8.0];
        // A duplicated phenotype: the response *is* the predictor, rescaled.
        let out: Vec<f64> = pred.iter().map(|&p| 10.0 + 2.0 * p).collect();

        let cov = design_with_intercept(&[&z]);
        let resid = covariate_residualize(
            cov.view(),
            Array1::from(pred.to_vec()).view(),
            Array1::from(out).view(),
        )
        .expect("residualize");

        let floor = PValueFloor::default();
        let slope = resid.predictor_slope(floor).expect("estimate").stat;
        // One covariate beyond the intercept, matching the slope's df bookkeeping.
        let corr = partial_correlation(
            resid.predictor_residual.view(),
            resid.response_residual.view(),
            1,
            floor,
        )
        .expect("partial correlation");

        assert_abs_diff_eq!(corr.r, 1.0, epsilon = 1e-12);
        assert_eq!(
            slope.p_value, corr.p_value,
            "the regression and correlation halves of the row must not \
             contradict each other for r = 1"
        );
    }

    #[test]
    fn partial_correlation_no_covariates_matches_pearson() {
        let x = array![1.0, 2.0, 1.5, 4.0, 3.2, 5.1];
        let y = array![2.1, 3.9, 3.0, 8.2, 6.1, 10.0];
        let partial = partial_correlation(x.view(), y.view(), 0, NO_FLOOR).expect("partial");
        let raw = pearson(x.view(), y.view(), NO_FLOOR).expect("pearson");
        assert_abs_diff_eq!(partial.r, raw.r, epsilon = 1e-12);
        assert_abs_diff_eq!(partial.df, raw.df, epsilon = 1e-12);
        assert_abs_diff_eq!(partial.p_value, raw.p_value, epsilon = 1e-12);
    }
}
