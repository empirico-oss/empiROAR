//! The per-sample and per-variant missingness rate model.
//!
//! Deliberately a pure value type with no RNG, no bitmaps and no I/O. The
//! decorator in [`crate::missingness`] owns *where* the randomness comes from and
//! *how* a mask is applied; this owns only the question "what is the probability
//! that a given genotype call is missing", which is the part with a real chance of
//! being modelled wrongly and therefore the part worth testing in isolation.

use crate::error::{Result, SimulationError};

/// Per-genotype missingness probability, composed from a per-variant and a
/// per-sample rate.
///
/// # Why two rates and not one
///
/// A real cohort loses calls for two independent reasons: an assay performs
/// badly at a locus (every sample suffers), and a sample is of poor quality
/// (every locus suffers). The two are configured separately — the per-variant
/// rate is what a rate table or a `Beta(a, b)` draw supplies per row, the
/// per-sample rate is the cohort-wide call-rate floor — so they are carried
/// separately here even though they collapse into one number per variant.
///
/// # Why the combination is `1 - (1-v)(1-s)`
///
/// The two causes are independent, so a call survives only if it survives both:
/// the probability of *not* being missing is the product of the two survival
/// probabilities. The two obvious alternatives are both wrong in ways that would
/// not be visible in a small fixture:
///
/// * `v + s` exceeds 1 for large rates and would have to be clamped, which
///   silently changes the model exactly where a stress test would put it.
/// * `v * s` makes either rate alone produce no missingness at all, so the
///   documented default of a uniform `missing_rate` with no per-sample rate would
///   emit a dataset with a 100% call rate.
///
/// With `s = 0` this reduces to exactly the per-variant rate, which is the
/// uniform model the issue specifies as the default.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MissingnessRates {
    variant_rate: f64,
    sample_rate: f64,
}

impl MissingnessRates {
    /// Both rates, each a probability in `[0, 1]`.
    pub fn new(variant_rate: f64, sample_rate: f64) -> Result<Self> {
        Ok(Self {
            variant_rate: checked_rate("per-variant missingness rate", variant_rate)?,
            sample_rate: checked_rate("per-sample missingness rate", sample_rate)?,
        })
    }

    /// The issue's default model: one rate applied to every genotype, with no
    /// per-sample component.
    pub fn uniform(variant_rate: f64) -> Result<Self> {
        Self::new(variant_rate, 0.0)
    }

    /// The same per-sample rate with this variant's own rate substituted.
    ///
    /// This is how a per-variant rate table or a `Beta(a, b)` draw is applied:
    /// the per-sample component is a property of the cohort and does not change
    /// row to row, so overriding only the variant term keeps the two concerns
    /// from being conflated at the call site.
    pub fn with_variant_rate(self, variant_rate: f64) -> Result<Self> {
        Self::new(variant_rate, self.sample_rate)
    }

    pub fn variant_rate(self) -> f64 {
        self.variant_rate
    }

    pub fn sample_rate(self) -> f64 {
        self.sample_rate
    }

    /// Probability that one genotype call is missing.
    pub fn genotype_probability(self) -> f64 {
        1.0 - (1.0 - self.variant_rate) * (1.0 - self.sample_rate)
    }

    /// True when this model can never mask anything.
    ///
    /// The decorator checks this to skip a row entirely rather than to draw from
    /// a degenerate distribution: at zero probability the geometric gap it samples
    /// is infinite, and a caller who passes `missing_rate = 0` deserves a
    /// bit-identical copy of the input rather than a rounding artefact.
    pub fn is_vacuous(self) -> bool {
        self.genotype_probability() <= 0.0
    }

    /// True when every call is missing. Not rejected — a fully-missing dataset is
    /// a legitimate thing to ask for when testing a missingness filter — but the
    /// decorator handles it directly, since the geometric gap is degenerate here
    /// too.
    pub fn is_total(self) -> bool {
        self.genotype_probability() >= 1.0
    }
}

/// A probability, or a [`SimulationError::Config`] naming which one was wrong.
///
/// `is_finite` is checked as well as the bounds, because `NaN` fails every
/// comparison: a `NaN` rate would pass a naive `!(r < 0.0 || r > 1.0)` guard and
/// then make every geometric draw produce a `NaN` gap, masking nothing and
/// reporting no error.
fn checked_rate(what: &str, rate: f64) -> Result<f64> {
    if !rate.is_finite() || !(0.0..=1.0).contains(&rate) {
        return Err(SimulationError::Config {
            detail: format!("{what} must be a probability in [0, 1], got {rate}"),
        });
    }
    Ok(rate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_rates_never_combine_past_certainty() {
        let rates = MissingnessRates::new(0.9, 0.9).expect("valid rates");
        // 1 - 0.1*0.1
        assert!((rates.genotype_probability() - 0.99).abs() < 1e-12);
        assert!(rates.genotype_probability() <= 1.0);
    }

    #[test]
    fn a_zero_sample_rate_reduces_to_the_variant_rate() {
        let rates = MissingnessRates::uniform(0.02).expect("valid rate");
        assert_eq!(rates.sample_rate(), 0.0);
        assert!((rates.genotype_probability() - 0.02).abs() < 1e-12);
    }

    /// Guards the additive/multiplicative confusion directly: under a `v * s`
    /// model this is zero, and the default uniform configuration would emit a
    /// dataset with no missingness at all.
    #[test]
    fn a_zero_variant_rate_still_drops_calls_at_the_sample_rate() {
        let rates = MissingnessRates::new(0.0, 0.05).expect("valid rates");
        assert!((rates.genotype_probability() - 0.05).abs() < 1e-12);
        assert!(!rates.is_vacuous());
    }

    #[test]
    fn only_two_zero_rates_are_vacuous() {
        assert!(MissingnessRates::new(0.0, 0.0).unwrap().is_vacuous());
        assert!(!MissingnessRates::new(1e-9, 0.0).unwrap().is_vacuous());
        assert!(!MissingnessRates::new(0.0, 1e-9).unwrap().is_vacuous());
    }

    #[test]
    fn either_rate_at_one_makes_every_call_missing() {
        assert!(MissingnessRates::new(1.0, 0.0).unwrap().is_total());
        assert!(MissingnessRates::new(0.0, 1.0).unwrap().is_total());
        assert!(!MissingnessRates::new(0.999, 0.0).unwrap().is_total());
    }

    #[test]
    fn a_rate_outside_the_unit_interval_is_rejected() {
        for bad in [-1e-9, 1.000_001, f64::INFINITY, f64::NAN] {
            assert!(
                matches!(
                    MissingnessRates::new(bad, 0.0),
                    Err(SimulationError::Config { .. })
                ),
                "variant rate {bad} must be rejected"
            );
            assert!(
                matches!(
                    MissingnessRates::new(0.0, bad),
                    Err(SimulationError::Config { .. })
                ),
                "sample rate {bad} must be rejected"
            );
        }
    }

    /// The error must name which of the two rates was wrong; "invalid rate" alone
    /// leaves a caller with two knobs to bisect.
    #[test]
    fn a_rejected_rate_names_the_component_it_came_from() {
        let err = MissingnessRates::new(0.5, 2.0).expect_err("sample rate is out of range");
        let rendered = err.to_string();
        assert!(rendered.contains("per-sample"), "got: {rendered}");
    }

    #[test]
    fn a_variant_override_keeps_the_cohort_wide_sample_rate() {
        let base = MissingnessRates::new(0.01, 0.03).expect("valid rates");
        let overridden = base.with_variant_rate(0.5).expect("valid override");
        assert_eq!(overridden.sample_rate(), 0.03);
        assert_eq!(overridden.variant_rate(), 0.5);
        assert_eq!(base.variant_rate(), 0.01, "the original is untouched");
    }

    #[test]
    fn an_invalid_variant_override_is_rejected() {
        let base = MissingnessRates::uniform(0.01).unwrap();
        assert!(matches!(
            base.with_variant_rate(1.5),
            Err(SimulationError::Config { .. })
        ));
    }
}
