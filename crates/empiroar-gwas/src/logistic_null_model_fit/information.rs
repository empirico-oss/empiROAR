//! How much score-test information a converged logistic null fit retains.
//!
//! A score test's variance is `V = g_res' W g_res`. When the null fit pins most
//! fitted probabilities at 0 or 1, `W` collapses and `V` with it, so any
//! residual of order one produces an enormous `U^2 / V` for a variant with no
//! association. IRLS still reports convergence in that state, because the
//! score `X'(y - p)` is tiny once every `p` sits on its label. These measures
//! read the collapse off the fit itself, once per null model, before any
//! variant is scored.

use std::fmt;

use ndarray::{Array1, Array2, Axis};

/// Below this, `sum(w)` is too small a fraction of the `n * pi * (1 - pi)` an
/// intercept-only fit carries for a score test to be trusted. Healthy designs
/// with a covariate at OR 33 per SD or calibrated LOCO offsets with SD 2.5
/// measured 0.43 and 0.58; the fitter tests keep them above 0.3.
const MIN_INFORMATION_RATIO: f64 = 0.1;
/// A sample is collapsed when its weight is below this fraction of `pi * (1 - pi)`.
const COLLAPSED_WEIGHT_FRACTION: f64 = 1e-2;
/// Above this share of collapsed samples, most of the cohort carries no
/// information. Healthy designs measured at most 0.17.
const MAX_COLLAPSED_WEIGHT_SHARE: f64 = 0.5;

/// Information retained by one converged null fit, relative to an
/// intercept-only fit on the same response.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct NullFitInformation {
    /// `sum(w) / (n * pi * (1 - pi))`, with `pi` the case fraction.
    pub(super) information_ratio: f64,
    /// Share of samples whose weight is below 1% of `pi * (1 - pi)`.
    pub(super) collapsed_weight_share: f64,
}

impl NullFitInformation {
    /// Measure weights `w` fitted to response `y`. O(n).
    pub(super) fn measure(y: &Array1<f64>, w: &Array1<f64>) -> Self {
        let n = y.len() as f64;
        let case_fraction = y.iter().filter(|&&yi| yi > 0.5).count() as f64 / n;
        let null_weight = case_fraction * (1.0 - case_fraction);
        let collapsed_below = COLLAPSED_WEIGHT_FRACTION * null_weight;
        let collapsed = w.iter().filter(|&&wi| wi < collapsed_below).count() as f64;
        Self {
            information_ratio: w.sum() / (n * null_weight),
            collapsed_weight_share: collapsed / n,
        }
    }

    /// `true` when the fit has too little information left for a score test.
    /// A non-finite measure counts as degenerate.
    pub(super) fn is_degenerate(&self) -> bool {
        !(self.information_ratio >= MIN_INFORMATION_RATIO
            && self.collapsed_weight_share <= MAX_COLLAPSED_WEIGHT_SHARE)
    }
}

/// A fit refused as degenerate, with what drove it there. The linear
/// predictor and coefficient sizes are not criteria: healthy designs with a
/// strong covariate reach the same values. They say whether offsets or
/// covariates pinned the probabilities.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DegenerateFit {
    information: NullFitInformation,
    /// Largest `|eta|` over samples, LOCO offset included.
    max_abs_linear_predictor: f64,
    /// Largest `|beta_j| * sd(x_j)` over the non-intercept columns.
    max_abs_standardized_coefficient: f64,
}

impl DegenerateFit {
    /// `x` has the intercept in column 0; `eta = x beta + offset`.
    pub(super) fn explain(
        information: NullFitInformation,
        x: &Array2<f64>,
        beta: &Array1<f64>,
        eta: &Array1<f64>,
    ) -> Self {
        let max_abs_standardized_coefficient = x
            .std_axis(Axis(0), 0.0)
            .iter()
            .zip(beta.iter())
            .skip(1)
            .fold(0.0_f64, |acc, (sd, b)| acc.max((b * sd).abs()));
        Self {
            information,
            max_abs_linear_predictor: eta.iter().fold(0.0_f64, |acc, e| acc.max(e.abs())),
            max_abs_standardized_coefficient,
        }
    }

    #[cfg(test)]
    pub(super) fn information(&self) -> NullFitInformation {
        self.information
    }
}

impl fmt::Display for DegenerateFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "information_ratio={:.3e} (min {MIN_INFORMATION_RATIO}), \
             collapsed_weight_share={:.3} (max {MAX_COLLAPSED_WEIGHT_SHARE}), \
             max_abs_eta={:.1}, max_abs_standardized_beta={:.2}",
            self.information.information_ratio,
            self.information.collapsed_weight_share,
            self.max_abs_linear_predictor,
            self.max_abs_standardized_coefficient,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn information(ratio: f64, share: f64) -> NullFitInformation {
        NullFitInformation {
            information_ratio: ratio,
            collapsed_weight_share: share,
        }
    }

    #[test]
    fn an_intercept_only_fit_keeps_all_its_information() {
        let y = Array1::from_vec(vec![1.0, 0.0, 0.0, 0.0]);
        let w = Array1::from_elem(4, 0.25 * 0.75);

        let measured = NullFitInformation::measure(&y, &w);

        assert!((measured.information_ratio - 1.0).abs() < 1e-12);
        assert_eq!(measured.collapsed_weight_share, 0.0);
        assert!(!measured.is_degenerate());
    }

    #[test]
    fn either_collapse_signal_alone_marks_the_fit_degenerate() {
        assert!(information(0.05, 0.0).is_degenerate());
        assert!(information(0.9, 0.6).is_degenerate());
        assert!(!information(0.1, 0.5).is_degenerate());
        assert!(information(f64::NAN, 0.0).is_degenerate());
    }

    #[test]
    fn a_standardized_coefficient_scales_by_the_column_sd() {
        let x =
            Array2::from_shape_vec((4, 2), vec![1.0, 0.0, 1.0, 2.0, 1.0, 4.0, 1.0, 6.0]).unwrap();
        let beta = Array1::from_vec(vec![100.0, -0.5]);
        let eta = Array1::zeros(4);

        let explained = DegenerateFit::explain(information(0.0, 1.0), &x, &beta, &eta);

        assert!((explained.max_abs_standardized_coefficient - 0.5 * 5.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn the_largest_linear_predictor_counts_either_sign() {
        let x = Array2::ones((3, 1));
        let eta = Array1::from_vec(vec![3.0, -7.0, 1.0]);

        let explained = DegenerateFit::explain(information(0.0, 1.0), &x, &Array1::zeros(1), &eta);

        assert_eq!(explained.max_abs_linear_predictor, 7.0);
    }
}
