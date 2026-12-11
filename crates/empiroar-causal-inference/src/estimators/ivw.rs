//! Inverse-variance weighted MR, fixed effect.
//!
//! # The estimator
//!
//! IVW is a weighted regression of the instrument-outcome effects on the
//! instrument-exposure effects, through the origin, weighted by the precision of
//! the outcome effects:
//!
//! ```text
//!   w_j    = 1 / se_y_j^2
//!   beta   = sum(w_j * bx_j * by_j) / sum(w_j * bx_j^2)
//!   se     = sqrt(1 / sum(w_j * bx_j^2))
//! ```
//!
//! Equivalently it is the inverse-variance-weighted mean of the per-instrument
//! Wald ratios `by_j / bx_j`, which is the form that makes the pleiotropy
//! assumption visible: every instrument is assumed to estimate the *same* causal
//! effect, and Cochran's Q measures how badly that assumption fits.
//!
//! The fixed-effect standard error takes the weights as exact, i.e. it assumes no
//! between-instrument heterogeneity. When Q says otherwise, the fixed-effect
//! interval is too narrow — which is why Q and I-squared are reported alongside
//! the estimate rather than left for the caller to ask about, and why a
//! random-effects sibling exists.
//!
//! # What this module is not
//!
//! It ignores LD between instruments (the generalized weighting that uses the LD
//! matrix is a separate method) and it handles one exposure. Multivariable IVW
//! needs a matrix solve, which belongs with the shared weighted-least-squares
//! primitive rather than being open-coded here.

use std::sync::Arc;

use ndarray::ArrayView1;
use statrs::distribution::{ChiSquared, ContinuousCDF};

use crate::data::MrDataset;
use crate::error::{CausalError, CausalErrorKind};
use crate::estimate::{ExposureEffect, InstrumentCounts, MrDiagnostics, MrEstimate};
use crate::estimator::MrEstimator;
use crate::method::MethodIdentity;
use crate::registry::{MethodHandle, MethodKind, MrMethodDescriptor, MrMethodParams};

pub const IVW_FE_METHOD_ID: &str = "ivw_fe";

/// Fixed-effect inverse-variance weighted MR.
#[derive(Debug, Clone, Copy)]
pub struct InverseVarianceFixedEffect {
    p_value_floor: empiroar_regression::PValueFloor,
    weak_instrument_f_threshold: f64,
}

impl InverseVarianceFixedEffect {
    pub fn new(params: &MrMethodParams) -> Self {
        InverseVarianceFixedEffect {
            p_value_floor: params.effective_p_value_floor(),
            weak_instrument_f_threshold: params.weak_instrument_f_threshold,
        }
    }
}

impl MethodIdentity for InverseVarianceFixedEffect {
    fn method_id(&self) -> &'static str {
        IVW_FE_METHOD_ID
    }
}

impl MrEstimator for InverseVarianceFixedEffect {
    fn fit(&self, data: &MrDataset<'_>) -> Result<MrEstimate, CausalError> {
        if data.n_exposures() != 1 {
            return Err(CausalError::InvalidParameter {
                method_id: IVW_FE_METHOD_ID,
                parameter: "exposures",
                detail: format!(
                    "fixed-effect IVW estimates one exposure at a time, got {}; \
                     multivariable IVW requires the generalized weighting",
                    data.n_exposures()
                ),
            });
        }
        if data.n_instruments() == 0 {
            return Err(CausalError::analysis(
                CausalErrorKind::InsufficientInstruments,
                "fixed-effect IVW needs at least one instrument",
            ));
        }

        let beta_exposure = data.beta_exposure();
        let bx = beta_exposure.column(0);
        let by = data.beta_outcome();
        let weights = data.outcome_weights();

        // sum(w * bx^2) is both the denominator of the point estimate and the
        // precision of the estimate, so it is computed once.
        let mut numerator = 0.0;
        let mut precision = 0.0;
        for j in 0..data.n_instruments() {
            let w = weights[j];
            numerator += w * bx[j] * by[j];
            precision += w * bx[j] * bx[j];
        }

        // Finiteness first, so a NaN precision is rejected rather than slipping
        // through a bare `precision <= 0.0` comparison, which is false for NaN.
        //
        // Not redundant with the beta-finiteness and SE-positivity validation on
        // `HarmonizedInstruments::new`, and should not be deleted as such: this
        // guard also covers a precision that *underflows to zero or overflows to
        // infinity from entirely finite inputs*, which assembly cannot see because
        // it depends on this sum over this weighting. The assembly checks rule out
        // bad inputs; this one rules out a bad result computed from good inputs.
        if !precision.is_finite() || precision <= 0.0 {
            return Err(CausalError::analysis(
                CausalErrorKind::DegenerateInstrumentSet,
                "every instrument has a zero exposure effect, so no causal ratio \
                 is identifiable",
            ));
        }

        let beta = numerator / precision;
        let se = (1.0 / precision).sqrt();

        let (q, q_p_value, i_squared) = cochran_q(bx, by, weights.view(), beta, self.p_value_floor);

        let mean_f = data.mean_f_statistic(0);
        let diagnostics = MrDiagnostics {
            heterogeneity_q: q,
            heterogeneity_p: q_p_value,
            i_squared,
            mean_f_statistic: Some(mean_f),
            ..Default::default()
        };

        let exposure_id: Arc<str> = data.exposure_ids()[0].clone();
        let estimate = MrEstimate::univariable(
            IVW_FE_METHOD_ID,
            ExposureEffect::from_wald(exposure_id, beta, se, self.p_value_floor),
            InstrumentCounts::all_used(data.n_instruments()),
            diagnostics,
        );

        // Weak instruments bias the estimate toward the confounded association,
        // so the caller is told rather than left to notice.
        //
        // Told twice, deliberately, because a log line and a result row reach
        // different audiences: the warning is for whoever is watching the run, and
        // the caveat is for whoever reads `mr_results` months later, which is the
        // one that has to survive. `WeakInstruments` is declared
        // `Disposition::Exception` — "a result row WAS emitted, with caveat" — so
        // recording it here is what makes weak-instrument fits countable in the
        // run-error ledger instead of only greppable in logs.
        if mean_f < self.weak_instrument_f_threshold {
            log::warn!(
                "{IVW_FE_METHOD_ID}: mean instrument F is {mean_f:.2}, below {:.2}; \
                 the estimate is subject to weak-instrument bias",
                self.weak_instrument_f_threshold
            );
            return Ok(estimate.with_caveat(CausalErrorKind::WeakInstruments));
        }

        Ok(estimate)
    }
}

/// Cochran's Q for heterogeneity across instrument-specific ratio estimates,
/// with its p-value and I-squared.
///
/// ```text
///   Q  = sum(w_j * (by_j - beta * bx_j)^2)
///   df = J - 1
///   I2 = max(0, (Q - df) / Q)
/// ```
///
/// Returns `None` for all three when `J == 1`: a single instrument has no
/// heterogeneity to measure, and reporting `Q = 0` there would read as
/// "homogeneous" when the truth is "untestable".
fn cochran_q(
    bx: ArrayView1<'_, f64>,
    by: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    beta: f64,
    floor: empiroar_regression::PValueFloor,
) -> (Option<f64>, Option<f64>, Option<f64>) {
    let j = bx.len();
    if j < 2 {
        return (None, None, None);
    }

    let q: f64 = (0..j)
        .map(|i| {
            let residual = by[i] - beta * bx[i];
            weights[i] * residual * residual
        })
        .sum();

    if !q.is_finite() {
        return (None, None, None);
    }

    let df = (j - 1) as f64;
    let p_value = ChiSquared::new(df)
        .ok()
        .map(|dist| floor.apply(1.0 - dist.cdf(q)));
    let i_squared = if q > 0.0 {
        Some(((q - df) / q).max(0.0))
    } else {
        Some(0.0)
    };

    (Some(q), p_value, i_squared)
}

fn build(params: &MrMethodParams) -> Result<MethodHandle, CausalError> {
    Ok(MethodHandle::Univariable(Arc::new(
        InverseVarianceFixedEffect::new(params),
    )))
}

pub const IVW_FE_DESCRIPTOR: MrMethodDescriptor = MrMethodDescriptor::new(
    IVW_FE_METHOD_ID,
    "mr_ivw_fe",
    MethodKind::Univariable,
    build,
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{ExposureAssociations, HarmonizedInstruments, OutcomeAssociations};
    use approx::assert_abs_diff_eq;
    use ndarray::{array, Array1, Array2};

    fn ids(names: &[&str]) -> Vec<Arc<str>> {
        names.iter().map(|n| Arc::from(*n)).collect()
    }

    fn instruments(
        bx: Vec<f64>,
        se_x: Vec<f64>,
        by: Vec<f64>,
        se_y: Vec<f64>,
    ) -> HarmonizedInstruments {
        let j = bx.len();
        let variants: Vec<Arc<str>> = (0..j)
            .map(|i| Arc::from(format!("1:{}:A:G", 100 + i).as_str()))
            .collect();
        HarmonizedInstruments::new(
            variants,
            ids(&["exposure"]),
            Arc::from("outcome"),
            ExposureAssociations::new(
                Array2::from_shape_vec((j, 1), bx).expect("shape"),
                Array2::from_shape_vec((j, 1), se_x).expect("shape"),
                Array2::from_shape_vec((j, 1), vec![10_000.0; j]).expect("shape"),
            )
            .expect("exposure shapes agree"),
            OutcomeAssociations::new(
                Array1::from_vec(by),
                Array1::from_vec(se_y),
                Array1::from_vec(vec![20_000.0; j]),
            )
            .expect("outcome shapes agree"),
        )
        .expect("valid instruments")
    }

    fn estimator() -> InverseVarianceFixedEffect {
        InverseVarianceFixedEffect::new(&MrMethodParams::default())
    }

    /// Every instrument implies exactly the same ratio, so IVW must return it
    /// regardless of the weights, and Q must be zero.
    #[test]
    fn perfectly_consistent_instruments_recover_their_common_ratio() {
        let instruments = instruments(
            vec![0.2, 0.4, 0.1],
            vec![0.02, 0.04, 0.01],
            vec![0.1, 0.2, 0.05],
            vec![0.01, 0.02, 0.005],
        );
        let estimate = estimator()
            .fit(&instruments.dataset(None))
            .expect("fit succeeds");

        let effect = estimate.sole_effect().expect("univariable");
        assert_abs_diff_eq!(effect.beta, 0.5, epsilon = 1e-12);
        assert_abs_diff_eq!(
            estimate.diagnostics.heterogeneity_q.expect("q"),
            0.0,
            epsilon = 1e-12
        );
        assert_abs_diff_eq!(
            estimate.diagnostics.i_squared.expect("i2"),
            0.0,
            epsilon = 1e-12
        );
    }

    /// Hand-computed against the closed form. Two instruments:
    ///   w      = [1/0.01^2, 1/0.02^2]           = [10000, 2500]
    ///   num    = 10000*0.2*0.1 + 2500*0.4*0.3   = 200 + 300   = 500
    ///   prec   = 10000*0.04    + 2500*0.16      = 400 + 400   = 800
    ///   beta   = 500 / 800                                    = 0.625
    ///   se     = sqrt(1/800)                                  = 0.0353553...
    #[test]
    fn the_point_estimate_and_standard_error_match_the_closed_form() {
        let instruments = instruments(
            vec![0.2, 0.4],
            vec![0.02, 0.04],
            vec![0.1, 0.3],
            vec![0.01, 0.02],
        );
        let estimate = estimator()
            .fit(&instruments.dataset(None))
            .expect("fit succeeds");
        let effect = estimate.sole_effect().expect("univariable");

        assert_abs_diff_eq!(effect.beta, 0.625, epsilon = 1e-12);
        assert_abs_diff_eq!(effect.se, (1.0_f64 / 800.0).sqrt(), epsilon = 1e-12);
        assert_abs_diff_eq!(effect.z, 0.625 / (1.0_f64 / 800.0).sqrt(), epsilon = 1e-9);
    }

    /// IVW is the precision-weighted mean of the per-instrument Wald ratios.
    /// Ratios here are 0.5 and 0.75; with weights w*bx^2 = [400, 400] the mean
    /// is 0.625, which is the same number the closed form gives.
    #[test]
    fn ivw_equals_the_precision_weighted_mean_of_the_wald_ratios() {
        let instruments = instruments(
            vec![0.2, 0.4],
            vec![0.02, 0.04],
            vec![0.1, 0.3],
            vec![0.01, 0.02],
        );
        let estimate = estimator()
            .fit(&instruments.dataset(None))
            .expect("fit succeeds");

        let ratios = [0.1 / 0.2, 0.3 / 0.4];
        let ratio_weights = [10_000.0 * 0.2 * 0.2, 2_500.0 * 0.4 * 0.4];
        let weighted_mean: f64 = ratios
            .iter()
            .zip(ratio_weights.iter())
            .map(|(r, w)| r * w)
            .sum::<f64>()
            / ratio_weights.iter().sum::<f64>();

        assert_abs_diff_eq!(
            estimate.sole_effect().expect("univariable").beta,
            weighted_mean,
            epsilon = 1e-12
        );
    }

    /// Scaling every outcome standard error by a constant leaves the point
    /// estimate untouched (the weights cancel) and scales the standard error by
    /// the same constant. This pins the weighting convention.
    #[test]
    fn scaling_every_outcome_standard_error_leaves_the_point_estimate_alone() {
        let base = instruments(
            vec![0.2, 0.4, 0.1],
            vec![0.02, 0.04, 0.01],
            vec![0.1, 0.3, 0.02],
            vec![0.01, 0.02, 0.01],
        );
        let scaled = instruments(
            vec![0.2, 0.4, 0.1],
            vec![0.02, 0.04, 0.01],
            vec![0.1, 0.3, 0.02],
            vec![0.02, 0.04, 0.02],
        );

        let a = estimator().fit(&base.dataset(None)).expect("fit succeeds");
        let b = estimator()
            .fit(&scaled.dataset(None))
            .expect("fit succeeds");

        let (ea, eb) = (
            a.sole_effect().expect("univariable"),
            b.sole_effect().expect("univariable"),
        );
        assert_abs_diff_eq!(ea.beta, eb.beta, epsilon = 1e-12);
        assert_abs_diff_eq!(eb.se, ea.se * 2.0, epsilon = 1e-12);
    }

    /// Flipping the effect allele for every instrument negates both the exposure
    /// and the outcome effect, so the ratio — and therefore the causal estimate —
    /// must be unchanged. This is the invariance harmonization exists to provide.
    #[test]
    fn flipping_every_instrument_leaves_the_estimate_unchanged() {
        let forward = instruments(
            vec![0.2, 0.4, 0.1],
            vec![0.02, 0.04, 0.01],
            vec![0.1, 0.3, 0.02],
            vec![0.01, 0.02, 0.01],
        );
        let flipped = instruments(
            vec![-0.2, -0.4, -0.1],
            vec![0.02, 0.04, 0.01],
            vec![-0.1, -0.3, -0.02],
            vec![0.01, 0.02, 0.01],
        );

        let a = estimator().fit(&forward.dataset(None)).expect("fit");
        let b = estimator().fit(&flipped.dataset(None)).expect("fit");
        assert_abs_diff_eq!(
            a.sole_effect().expect("univariable").beta,
            b.sole_effect().expect("univariable").beta,
            epsilon = 1e-12
        );
    }

    /// Heterogeneous ratios must produce a positive Q and a positive I-squared.
    #[test]
    fn heterogeneous_instruments_produce_positive_heterogeneity() {
        let instruments = instruments(
            vec![0.2, 0.2, 0.2],
            vec![0.01, 0.01, 0.01],
            // Ratios 0.5, 2.0, 4.0 — strongly inconsistent.
            vec![0.1, 0.4, 0.8],
            vec![0.01, 0.01, 0.01],
        );
        let estimate = estimator()
            .fit(&instruments.dataset(None))
            .expect("fit succeeds");

        let q = estimate.diagnostics.heterogeneity_q.expect("q");
        assert!(q > 0.0, "Q was {q}");
        assert!(estimate.diagnostics.i_squared.expect("i2") > 0.0);
        assert!(estimate.diagnostics.heterogeneity_p.expect("p") < 0.05);
    }

    /// A single instrument has no heterogeneity to measure. Reporting `Q = 0`
    /// would read as "homogeneous" when the truth is "untestable".
    #[test]
    fn a_single_instrument_reports_no_heterogeneity_rather_than_zero() {
        let instruments = instruments(vec![0.2], vec![0.02], vec![0.1], vec![0.01]);
        let estimate = estimator()
            .fit(&instruments.dataset(None))
            .expect("fit succeeds");

        assert_eq!(estimate.diagnostics.heterogeneity_q, None);
        assert_eq!(estimate.diagnostics.i_squared, None);
        assert_eq!(estimate.diagnostics.heterogeneity_p, None);
        assert_abs_diff_eq!(
            estimate.sole_effect().expect("univariable").beta,
            0.5,
            epsilon = 1e-12
        );
    }

    /// I-squared is floored at zero: when Q is below its degrees of freedom the
    /// negative raw value has no interpretation as a proportion.
    #[test]
    fn i_squared_is_floored_at_zero() {
        let instruments = instruments(
            vec![0.2, 0.4, 0.1],
            vec![0.02, 0.04, 0.01],
            vec![0.1, 0.2, 0.05],
            vec![0.01, 0.02, 0.005],
        );
        let estimate = estimator()
            .fit(&instruments.dataset(None))
            .expect("fit succeeds");
        assert_abs_diff_eq!(
            estimate.diagnostics.i_squared.expect("i2"),
            0.0,
            epsilon = 1e-12
        );
    }

    /// With no exposure effect there is no ratio to estimate, so this must fail
    /// rather than divide by zero and report an infinity.
    #[test]
    fn instruments_with_no_exposure_effect_are_rejected() {
        let instruments = instruments(
            vec![0.0, 0.0],
            vec![0.02, 0.04],
            vec![0.1, 0.3],
            vec![0.01, 0.02],
        );
        let err = estimator()
            .fit(&instruments.dataset(None))
            .expect_err("must reject");
        assert_eq!(err.kind(), Some(CausalErrorKind::DegenerateInstrumentSet));
    }

    /// A weakly instrumented fit still returns an estimate, but records the
    /// caveat so it reaches `mr_results.error_kind` and the run-error ledger
    /// rather than only a log line nobody greps months later.
    #[test]
    fn a_weakly_instrumented_fit_records_the_caveat_and_still_estimates() {
        // beta/se = 2, so F = 4 per instrument, below the default threshold of 10.
        let weak = instruments(
            vec![0.04, 0.08],
            vec![0.02, 0.04],
            vec![0.02, 0.04],
            vec![0.01, 0.02],
        );
        let estimate = estimator()
            .fit(&weak.dataset(None))
            .expect("weak instruments are a caveat, not a failure");

        assert_eq!(estimate.caveats, vec![CausalErrorKind::WeakInstruments]);
        assert!(
            estimate.diagnostics.mean_f_statistic.expect("reported") < 10.0,
            "{:?}",
            estimate.diagnostics.mean_f_statistic
        );
        // The estimate itself is untouched: an exception accompanies a result.
        assert!(estimate.sole_effect().expect("univariable").se.is_finite());
    }

    /// A well-instrumented fit records nothing, so `error_kind` stays a usable
    /// filter rather than being set on most rows.
    #[test]
    fn a_strongly_instrumented_fit_records_no_caveat() {
        let strong = instruments(
            vec![0.20, 0.40],
            vec![0.02, 0.04],
            vec![0.10, 0.20],
            vec![0.01, 0.02],
        );
        let estimate = estimator().fit(&strong.dataset(None)).expect("valid fit");
        assert!(estimate.caveats.is_empty());
        assert!(estimate.diagnostics.mean_f_statistic.expect("reported") >= 10.0);
    }

    /// Multivariable IVW needs a matrix solve that belongs with the shared
    /// weighted-least-squares primitive, so this method declines rather than
    /// silently estimating exposure 0 alone.
    #[test]
    fn more_than_one_exposure_is_declined_by_name() {
        let two = HarmonizedInstruments::new(
            ids(&["a", "b"]),
            ids(&["ldl", "bmi"]),
            Arc::from("cad"),
            ExposureAssociations::new(
                Array2::from_shape_vec((2, 2), vec![0.2, 0.1, 0.4, 0.2]).expect("shape"),
                Array2::from_shape_vec((2, 2), vec![0.02, 0.01, 0.04, 0.02]).expect("shape"),
                Array2::from_shape_vec((2, 2), vec![1.0, 1.0, 1.0, 1.0]).expect("shape"),
            )
            .expect("exposure shapes agree"),
            OutcomeAssociations::new(array![0.1, 0.2], array![0.01, 0.02], array![1.0, 1.0])
                .expect("outcome shapes agree"),
        )
        .expect("valid instruments");

        let err = estimator()
            .fit(&two.dataset(None))
            .expect_err("must decline");
        assert!(matches!(
            err,
            CausalError::InvalidParameter {
                method_id: "ivw_fe",
                parameter: "exposures",
                ..
            }
        ));
    }

    #[test]
    fn the_mean_f_statistic_is_reported() {
        let instruments = instruments(
            vec![0.2, 0.4],
            vec![0.02, 0.04],
            vec![0.1, 0.3],
            vec![0.01, 0.02],
        );
        let estimate = estimator()
            .fit(&instruments.dataset(None))
            .expect("fit succeeds");
        // Both instruments have bx/se = 10, so F = 100 each.
        assert_abs_diff_eq!(
            estimate.diagnostics.mean_f_statistic.expect("f"),
            100.0,
            epsilon = 1e-9
        );
    }

    #[test]
    fn the_descriptor_builds_a_univariable_handle() {
        let handle = IVW_FE_DESCRIPTOR
            .build(&MrMethodParams::default())
            .expect("builds");
        assert_eq!(handle.method_id(), IVW_FE_METHOD_ID);
        assert_eq!(handle.kind(), MethodKind::Univariable);
        assert!(!handle.requires_ld(), "plain IVW ignores LD");
    }

    /// A closed-form method must report `None` for convergence rather than
    /// `Some(true)`, which would imply an iteration that never happened.
    #[test]
    fn a_closed_form_fit_reports_no_convergence_flag() {
        let instruments = instruments(
            vec![0.2, 0.4],
            vec![0.02, 0.04],
            vec![0.1, 0.2],
            vec![0.01, 0.02],
        );
        let estimate = estimator()
            .fit(&instruments.dataset(None))
            .expect("fit succeeds");
        assert_eq!(estimate.diagnostics.converged, None);
        assert_eq!(estimate.diagnostics.iterations, None);
    }
}
