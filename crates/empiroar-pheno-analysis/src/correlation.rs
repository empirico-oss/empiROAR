//! Shared correlation primitive for pheno analyses.
//!
//! Thin domain wrapper over `empiroar_regression::{pearson,
//! partial_correlation}` producing both the unadjusted Pearson correlation and
//! the covariate-adjusted partial correlation (Frisch-Waugh: correlate the
//! predictor and response residuals after regressing each on the covariate
//! design). The adjusted correlation reuses the caller's shared
//! [`CovariateResidualization`] so the covariate design is factorized once per
//! pair rather than once per response.
//!
//! The adjusted axis is a **partial** correlation: *both* axes are residualized
//! on the covariate design. It is deliberately not a semi-partial (part)
//! correlation, which residualizes only one axis and is smaller by a factor of
//! `sqrt(1 - R2(y|Z))`. Because that factor depends only on the residualized
//! axis and the covariate design, a tool reporting semi-partials disagrees with
//! this one by a ratio that is *constant* across every pair sharing that axis --
//! the signature to look for when reconciling against another implementation.
//!
//! Consumed by the pheno-assoc engine now
//! and reusable by a future standalone pheno-correlation subcommand.

use empiroar_regression::{
    partial_correlation, pearson, CorrelationStat, CovariateResidualization, PValueFloor,
    RegressionError,
};
use ndarray::ArrayView1;

/// The covariate-adjusted axis of a [`CorrelationBundle`].
///
/// Three states rather than an `Option`, so the row can tell apart "adjustment
/// was not applicable" from "adjustment was attempted but could not be
/// produced". Both project to a null `r_adjusted` column today, but keeping the
/// distinction in the type keeps a residualization failure from being silently
/// indistinguishable from an intercept-only fit at the point where the decision
/// is made (rather than being flattened by a blind `Option`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AdjustedCorrelation {
    /// No covariates beyond the intercept, so there is nothing to adjust for:
    /// the adjusted axis equals the unadjusted Pearson result by construction.
    NotApplicable(CorrelationStat),
    /// A usable covariate residualization produced a partial correlation.
    Adjusted(CorrelationStat),
    /// Covariates were present but the adjusted correlation could not be
    /// produced: either the caller had no usable residualization (e.g. a
    /// singular covariate design) or the residuals were degenerate (constant
    /// after adjustment / too few residual degrees of freedom). The unadjusted
    /// result still stands.
    Unavailable,
}

impl AdjustedCorrelation {
    /// The correlation statistic when the adjusted axis is present (applicable
    /// or successfully adjusted); `None` when it is unavailable.
    #[inline]
    pub fn stat(self) -> Option<CorrelationStat> {
        match self {
            AdjustedCorrelation::NotApplicable(stat) | AdjustedCorrelation::Adjusted(stat) => {
                Some(stat)
            }
            AdjustedCorrelation::Unavailable => None,
        }
    }

    /// The statistic only when covariates were actually adjusted for.
    ///
    /// Narrower than [`Self::stat`], which also yields the `NotApplicable` case —
    /// where the reported value *is* the unadjusted Pearson result, because an
    /// intercept-only design has nothing to adjust. For **reporting** those are
    /// interchangeable (the adjusted columns of a covariate-free run should read
    /// like the unadjusted ones). For any caller that needs a second opinion
    /// *independent of the marginal association* they are not: `NotApplicable`
    /// would hand back the marginal statistic under an adjusted name.
    ///
    /// Use this wherever the adjustment itself is the point, e.g. the Fisher
    /// screen's rescue check.
    #[inline]
    pub fn covariate_adjusted_stat(self) -> Option<CorrelationStat> {
        match self {
            AdjustedCorrelation::Adjusted(stat) => Some(stat),
            AdjustedCorrelation::NotApplicable(_) | AdjustedCorrelation::Unavailable => None,
        }
    }
}

/// Unadjusted and covariate-adjusted correlation for one predictor/response
/// pair on a cohort.
///
/// The unadjusted Pearson correlation depends only on the raw cohort vectors,
/// so it is always present once the pair has enough observations. The adjusted
/// axis is a three-state [`AdjustedCorrelation`]: not-applicable (no
/// covariates), adjusted (a usable residualization produced a partial
/// correlation), or unavailable (covariates present but the adjustment could
/// not be produced). In every case the unadjusted result stands rather than
/// being discarded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorrelationBundle {
    /// Pearson correlation of predictor and response.
    pub unadjusted: CorrelationStat,
    /// Covariate-adjusted axis; see [`AdjustedCorrelation`].
    pub adjusted: AdjustedCorrelation,
}

/// Compute the correlation bundle for a predictor/response pair.
///
/// `predictor`/`response` are the raw cohort vectors (for the unadjusted
/// Pearson correlation). `residualization` is the shared
/// [`CovariateResidualization`] the caller already computed for the regression
/// slope (`None` when the caller could not produce one, e.g. a singular
/// covariate design); the covariate count is read from it
/// (`n_covariate_cols - 1`, excluding the intercept) rather than passed
/// separately, so there is a single source of truth for the covariate width and
/// no additional covariate factorization is done here.
///
/// The adjusted axis is resolved as follows:
/// - intercept-only design (`n_covariate_cols == 1`) →
///   [`AdjustedCorrelation::NotApplicable`] carrying the unadjusted result;
/// - covariates present with a usable residualization that yields a partial
///   correlation → [`AdjustedCorrelation::Adjusted`];
/// - covariates present but no residualization, or `partial_correlation`
///   itself fails (degenerate residual / insufficient residual df) →
///   [`AdjustedCorrelation::Unavailable`].
///
/// Returns `Err` only when even the unadjusted Pearson correlation cannot be
/// produced (too few observations or zero variance), so a residualization or
/// partial-correlation failure never drops the computable unadjusted result.
pub fn correlation_bundle(
    predictor: ArrayView1<f64>,
    response: ArrayView1<f64>,
    residualization: Option<&CovariateResidualization>,
    floor: PValueFloor,
) -> Result<CorrelationBundle, RegressionError> {
    let unadjusted = pearson(predictor, response, floor)?;

    let adjusted = match residualization {
        // No residualization at all: the caller could not factorize the
        // covariate design, so the adjusted axis is unavailable while the
        // unadjusted result stands.
        None => AdjustedCorrelation::Unavailable,
        Some(resid) => {
            // The residualization design always includes the intercept, so
            // `n_covariate_cols - 1` is the covariate count excluding it. This
            // is the single source of truth for the width; the caller does not
            // passes an independent count that could diverge.
            let n_covariates = resid.n_covariate_cols.saturating_sub(1);
            if n_covariates == 0 {
                AdjustedCorrelation::NotApplicable(unadjusted)
            } else if !resid.predictor_residual_has_variation()
                || !resid.response_residual_has_variation()
            {
                // Residualization succeeded but one axis has no meaningful
                // variation after adjustment (collinear with the covariate
                // space, or numerically ~0 on some platforms). The partial
                // correlation would be spurious noise; mark unavailable.
                AdjustedCorrelation::Unavailable
            } else {
                match partial_correlation(
                    resid.predictor_residual.view(),
                    resid.response_residual.view(),
                    n_covariates,
                    floor,
                ) {
                    Ok(stat) => AdjustedCorrelation::Adjusted(stat),
                    // A present residualization can still fail to yield a
                    // partial correlation (too few residual degrees of
                    // freedom). That is a genuine "unavailable", distinct from
                    // a missing residualization but projecting to the same null
                    // column.
                    Err(_) => AdjustedCorrelation::Unavailable,
                }
            }
        }
    };

    Ok(CorrelationBundle {
        unadjusted,
        adjusted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use empiroar_regression::covariate_residualize;
    use ndarray::{Array1, Array2};

    /// Correlation values are asserted exactly here, so these run unfloored.
    const NO_FLOOR: PValueFloor = PValueFloor::none();

    fn covariate_design(cov: &[f64]) -> Array2<f64> {
        let n = cov.len();
        let mut z = Array2::<f64>::zeros((n, 2));
        for i in 0..n {
            z[[i, 0]] = 1.0;
            z[[i, 1]] = cov[i];
        }
        z
    }

    /// An intercept-only residualization (no covariates beyond the intercept)
    /// makes the adjusted axis not-applicable and equal to the unadjusted
    /// Pearson result by construction.
    #[test]
    fn no_covariates_adjusted_is_not_applicable_and_equals_unadjusted() {
        let predictor = Array1::from(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let response = Array1::from(vec![1.1, 2.2, 2.9, 4.3, 4.8]);
        // Intercept-only design: one column, all ones.
        let mut z = Array2::<f64>::zeros((predictor.len(), 1));
        z.column_mut(0).fill(1.0);
        let resid =
            covariate_residualize(z.view(), predictor.view(), response.view()).expect("resid");
        let bundle = correlation_bundle(predictor.view(), response.view(), Some(&resid), NO_FLOOR)
            .expect("bundle");
        assert_eq!(
            bundle.adjusted,
            AdjustedCorrelation::NotApplicable(bundle.unadjusted),
            "intercept-only design has no covariate to adjust for"
        );
        let adjusted = bundle
            .adjusted
            .stat()
            .expect("not-applicable carries a stat");
        assert_abs_diff_eq!(adjusted.r, bundle.unadjusted.r, epsilon = 1e-12);
    }

    /// With covariates present but no usable residualization (e.g. the caller's
    /// covariate factorization failed on a singular design), the adjusted axis
    /// is `Unavailable` while the unadjusted Pearson result — which needs only
    /// the raw vectors — still stands. This keeps a residualization failure from
    /// silently discarding a computable correlation.
    #[test]
    fn missing_residualization_keeps_unadjusted_and_marks_adjusted_unavailable() {
        let predictor = Array1::from(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let response = Array1::from(vec![1.1, 2.2, 2.9, 4.3, 4.8]);
        let bundle =
            correlation_bundle(predictor.view(), response.view(), None, NO_FLOOR).expect("bundle");
        assert_eq!(
            bundle.adjusted,
            AdjustedCorrelation::Unavailable,
            "adjusted axis is unavailable without a residualization"
        );
        assert!(bundle.adjusted.stat().is_none());
        // The unadjusted result is the plain Pearson correlation of the inputs.
        let expected = pearson(predictor.view(), response.view(), NO_FLOOR).expect("pearson");
        assert_abs_diff_eq!(bundle.unadjusted.r, expected.r, epsilon = 1e-12);
    }

    #[test]
    fn adjusted_differs_from_unadjusted_when_covariate_drives_both() {
        // Covariate z drives both predictor and response; the raw correlation is
        // inflated by z, the adjusted correlation removes it.
        let z: [f64; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let predictor: Vec<f64> = z.iter().map(|&zi| zi + 0.05 * (zi * 1.3).sin()).collect();
        let response: Vec<f64> = z
            .iter()
            .map(|&zi| 2.0 * zi + 0.05 * (zi * 0.7).cos())
            .collect();
        let pred_a = Array1::from(predictor);
        let resp_a = Array1::from(response);
        let cov = covariate_design(&z);
        let resid =
            covariate_residualize(cov.view(), pred_a.view(), resp_a.view()).expect("residualize");
        let bundle = correlation_bundle(pred_a.view(), resp_a.view(), Some(&resid), NO_FLOOR)
            .expect("bundle");
        // Raw correlation near 1 (both ~linear in z); adjusted correlation is
        // much smaller after removing z.
        assert!(matches!(bundle.adjusted, AdjustedCorrelation::Adjusted(_)));
        let adjusted = bundle
            .adjusted
            .stat()
            .expect("adjusted present with residualization");
        assert!(bundle.unadjusted.r > 0.99);
        assert!(adjusted.r.abs() < bundle.unadjusted.r);
    }

    /// When the response is an exact affine function of the covariate, its
    /// residual has no meaningful variation and the adjusted axis must be
    /// unavailable even though the unadjusted Pearson and FWL slope can still
    /// be computed (predictor varies independently of the covariate).
    #[test]
    fn response_explained_by_covariate_marks_adjusted_unavailable() {
        let covariate = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let response: Vec<f64> = covariate.iter().map(|&z| 3.0 + 2.0 * z).collect();
        let predictor = [5.0, 1.0, 4.0, 2.0, 7.0, 3.0, 6.0, 0.0];
        let pred_a = Array1::from(predictor.to_vec());
        let resp_a = Array1::from(response);
        let cov = covariate_design(&covariate);
        let resid =
            covariate_residualize(cov.view(), pred_a.view(), resp_a.view()).expect("residualize");
        let bundle = correlation_bundle(pred_a.view(), resp_a.view(), Some(&resid), NO_FLOOR)
            .expect("bundle");
        assert_eq!(
            bundle.adjusted,
            AdjustedCorrelation::Unavailable,
            "response fully explained by covariate => no partial correlation"
        );
        assert!(bundle.unadjusted.r.is_finite());
    }
}
