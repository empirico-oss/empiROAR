//! The canonical summary-statistic row.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::alleles::AllelePair;

/// The scale `beta` is expressed on.
///
/// MR pools an exposure effect with an outcome effect, so the two must be on
/// compatible scales. Mixing a log-odds outcome with a linear exposure is valid
/// (the ratio is then a log-odds-per-unit-exposure), but mixing *unknown* with
/// anything is not checkable, which is why `Unknown` is a distinct value rather
/// than a default to `Linear`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffectScale {
    /// Binary-trait effect: `beta` is a log odds ratio.
    LogOdds,
    /// Quantitative-trait effect: `beta` is per-unit on the trait's own scale.
    Linear,
    /// The test type did not identify a scale.
    Unknown,
}

/// Which statistical test produced a row.
///
/// Parsed from the GWAS result schema's `regression_type` column. Two
/// consequences for MR, which is the whole reason the distinction is carried:
/// the effect scale ([`TestType::effect_scale`]), and whether a row's standard
/// error has to be recovered from its 2x2 table rather than read from the
/// `standard_error` column ([`TestType::se_is_derived_from_contingency`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TestType {
    LinearRegression,
    LogisticRegression,
    FirthRegression,
    ScoreTest,
    Spa,
    FisherExact,
    /// `regression_type` was absent, empty, or a label this crate does not know.
    Unknown,
}

impl TestType {
    /// Parse the `regression_type` column. Unrecognized labels become
    /// [`TestType::Unknown`] rather than an error: a newer writer emitting a
    /// label this reader predates should degrade to "scale unknown", not fail
    /// the whole run.
    ///
    /// The accepted spellings mirror `RegressionType::label` on the writer side.
    pub fn parse(label: &str) -> Self {
        match label {
            "LinearRegression" => TestType::LinearRegression,
            "LogisticRegression" => TestType::LogisticRegression,
            "FirthRegression" => TestType::FirthRegression,
            "ScoreTest" => TestType::ScoreTest,
            "SPA" => TestType::Spa,
            "FisherExact" => TestType::FisherExact,
            _ => TestType::Unknown,
        }
    }

    /// Stable lowercase label for the result schema's `*_test_type` columns.
    pub fn label(self) -> &'static str {
        match self {
            TestType::LinearRegression => "linear_regression",
            TestType::LogisticRegression => "logistic_regression",
            TestType::FirthRegression => "firth_regression",
            TestType::ScoreTest => "score_test",
            TestType::Spa => "spa",
            TestType::FisherExact => "fisher_exact",
            TestType::Unknown => "unknown",
        }
    }

    pub fn effect_scale(self) -> EffectScale {
        match self {
            TestType::LinearRegression => EffectScale::Linear,
            TestType::LogisticRegression
            | TestType::FirthRegression
            | TestType::ScoreTest
            | TestType::Spa
            | TestType::FisherExact => EffectScale::LogOdds,
            TestType::Unknown => EffectScale::Unknown,
        }
    }

    /// True when the row's standard error must be back-calculated from its 2x2
    /// contingency counts because the test itself produces no analytic SE.
    ///
    /// Fisher's exact yields a p-value and an odds ratio but no standard error,
    /// so the `standard_error` column is null on those rows. The log-odds-ratio
    /// SE from the 2x2 cells recovers a usable weight from the four cell counts.
    pub fn se_is_derived_from_contingency(self) -> bool {
        matches!(self, TestType::FisherExact)
    }
}

/// Whether the effect allele is the variant's ALT or its REF.
///
/// The LD matrix is signed against ALT. A source that knows which of the two
/// its effect allele is states it here, so a harmonizer never has to recover
/// ALT by parsing the variant id. `None` means the source does not know, and
/// the LD sign cannot be stated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffectOrientation {
    /// `alleles.effect()` is the variant's ALT allele.
    Alt,
    /// `alleles.effect()` is the variant's REF allele.
    Ref,
}

impl EffectOrientation {
    /// The orientation after [`SumstatRow::swapped_effect_allele`].
    ///
    /// `None` stays `None`: a swap cannot invent an orientation the source did
    /// not have.
    fn flipped(self) -> Self {
        match self {
            EffectOrientation::Alt => EffectOrientation::Ref,
            EffectOrientation::Ref => EffectOrientation::Alt,
        }
    }
}

/// One variant's association with one trait, canonicalized.
///
/// Plain data, like `MetaInputRow` on the meta path — validation belongs to
/// whoever constructs it. What is guaranteed by construction (because the
/// readers enforce it, and the estimators rely on it) is: `f64` throughout,
/// `se` positive and finite, alleles explicit, and `beta` referring to
/// [`SumstatRow::alleles`]`.effect()`.
///
/// Deriving `weight` here rather than in each estimator is deliberate: five
/// methods need inverse-variance weights and none of them should be the place a
/// `1.0 / se.powi(2)` typo lives.
#[derive(Debug, Clone, PartialEq)]
pub struct SumstatRow {
    /// Join key across traits. Opaque: alleles come from
    /// [`SumstatRow::alleles`], not from parsing this id. A CPRA id is still
    /// what an older file falls back to, but that parse happens at read time.
    pub variant_id: Arc<str>,
    pub chrom: Arc<str>,
    pub position: u32,
    /// The effect and other allele. `beta` refers to `alleles.effect()`.
    pub alleles: AllelePair,
    /// Which of ALT or REF [`SumstatRow::alleles`]`.effect()` is, when the
    /// source knows. The harmonizer measures the LD sign against this and
    /// drops the row when it is `None`.
    pub effect_orientation: Option<EffectOrientation>,
    pub beta: f64,
    /// Positive and finite. Rows whose SE is null, zero, or non-finite are
    /// dropped at read time rather than carried as `Option`, so that no
    /// estimator has to decide what an unweightable instrument means.
    pub se: f64,
    pub p_value: f64,
    /// Effect-allele frequency, where derivable. Needed to resolve palindromic
    /// variants; without it such variants must be dropped rather than guessed.
    pub eaf: Option<f64>,
    pub n_samples: u32,
    pub n_cases: Option<u32>,
    pub n_controls: Option<u32>,
    pub test_type: TestType,
}

impl SumstatRow {
    /// Inverse-variance weight, `1 / se^2`.
    #[inline]
    pub fn weight(&self) -> f64 {
        1.0 / (self.se * self.se)
    }

    /// Wald z statistic, `beta / se`.
    #[inline]
    pub fn z(&self) -> f64 {
        self.beta / self.se
    }

    /// The row with its effect allele swapped and `beta` negated.
    ///
    /// This is the single operation harmonization performs on a row, so it lives
    /// with the row: an EAF, if present, becomes `1 - eaf`. Forgetting that
    /// half is a classic harmonization bug, and it cannot be forgotten here.
    pub fn swapped_effect_allele(&self) -> SumstatRow {
        SumstatRow {
            alleles: self.alleles.swapped(),
            beta: -self.beta,
            eaf: self.eaf.map(|f| 1.0 - f),
            effect_orientation: self.effect_orientation.map(EffectOrientation::flipped),
            ..self.clone()
        }
    }

    /// True when this row can carry an inverse-variance weight.
    #[inline]
    pub fn is_weightable(&self) -> bool {
        self.beta.is_finite() && self.se.is_finite() && self.se > 0.0
    }
}

/// The columns instrument discovery needs, and nothing else.
///
/// A genome-wide significance scan touches every variant in a trait; projecting
/// effect sizes it is about to discard is the difference between reading three
/// columns and sixteen. The discovery paths (`GwasParquetSumstatSource::scan`,
/// meta replay) therefore leave [`VariantPValue::effect_size`] `None`.
///
/// `effect_size` exists for the *other* scan consumer: LD clumping wants a lead
/// variant's beta/OR carried through to its output row, but never uses it for
/// lead selection or membership. It is `Option` because most inputs either have
/// no effect column or a scan that does not project it; a source that maps one
/// (see the column-mapped clumping source) fills it in.
#[derive(Debug, Clone, PartialEq)]
pub struct VariantPValue {
    pub variant_id: Arc<str>,
    pub chrom: Arc<str>,
    pub position: u32,
    pub p_value: f64,
    /// Optional effect size (beta/OR) carried to consumers that report it, e.g.
    /// LD clumping's `lead_effect_size`. `None` on the MR discovery paths, which
    /// do not project an effect. Never used for weighting or selection.
    pub effect_size: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alleles::Allele;
    use approx::assert_abs_diff_eq;

    fn row() -> SumstatRow {
        SumstatRow {
            variant_id: Arc::from("1:1000:A:G"),
            chrom: Arc::from("1"),
            position: 1000,
            alleles: AllelePair::new(Allele::new("G"), Allele::new("A")),
            effect_orientation: Some(EffectOrientation::Alt),
            beta: 0.25,
            se: 0.05,
            p_value: 1e-8,
            eaf: Some(0.3),
            n_samples: 10_000,
            n_cases: Some(2_000),
            n_controls: Some(8_000),
            test_type: TestType::LogisticRegression,
        }
    }

    #[test]
    fn weight_is_inverse_variance() {
        assert_abs_diff_eq!(row().weight(), 400.0, epsilon = 1e-12);
    }

    #[test]
    fn z_is_beta_over_se() {
        assert_abs_diff_eq!(row().z(), 5.0, epsilon = 1e-12);
    }

    /// Swapping must negate the effect *and* mirror the frequency. A swap that
    /// leaves `eaf` alone silently corrupts palindromic resolution downstream.
    #[test]
    fn swapping_negates_beta_and_mirrors_the_frequency() {
        let swapped = row().swapped_effect_allele();
        assert_abs_diff_eq!(swapped.beta, -0.25, epsilon = 1e-12);
        assert_abs_diff_eq!(swapped.eaf.expect("eaf"), 0.7, epsilon = 1e-12);
        assert_eq!(swapped.alleles.effect(), &Allele::new("A"));
        assert_eq!(swapped.alleles.other(), &Allele::new("G"));
    }

    /// The orientation is part of the swap invariant: an ALT-oriented effect
    /// becomes REF-oriented, and a second swap restores it. Leaving the flag
    /// behind would make the LD sign disagree with the allele `beta` now refers to.
    #[test]
    fn swapping_the_effect_allele_flips_its_orientation() {
        let original = row();
        assert_eq!(original.effect_orientation, Some(EffectOrientation::Alt));

        let swapped = original.swapped_effect_allele();
        assert_eq!(swapped.effect_orientation, Some(EffectOrientation::Ref));
        assert_eq!(swapped.alleles.effect(), &Allele::new("A"));

        let twice = swapped.swapped_effect_allele();
        assert_eq!(twice.effect_orientation, Some(EffectOrientation::Alt));
        assert_eq!(twice.alleles, original.alleles);

        let unknown = SumstatRow {
            effect_orientation: None,
            ..original
        };
        assert_eq!(
            unknown.swapped_effect_allele().effect_orientation,
            None,
            "an unknown orientation stays unknown; a swap cannot invent one"
        );
    }

    /// The SE and the weight are unchanged by a swap: only the sign of the
    /// effect moves.
    #[test]
    fn swapping_preserves_the_weight() {
        let original = row();
        let swapped = original.swapped_effect_allele();
        assert_abs_diff_eq!(swapped.se, original.se, epsilon = 1e-12);
        assert_abs_diff_eq!(swapped.weight(), original.weight(), epsilon = 1e-12);
    }

    /// Two swaps restore the original row. The frequency is compared with a
    /// tolerance rather than exactly: `1 - (1 - 0.3)` is `0.30000000000000004`,
    /// so the mirror is its own inverse only up to rounding.
    #[test]
    fn swapping_twice_is_the_identity() {
        let original = row();
        let twice = original.swapped_effect_allele().swapped_effect_allele();

        assert_abs_diff_eq!(twice.beta, original.beta, epsilon = 1e-12);
        assert_abs_diff_eq!(
            twice.eaf.expect("eaf"),
            original.eaf.expect("eaf"),
            epsilon = 1e-12
        );
        assert_eq!(twice.alleles, original.alleles);
        assert_eq!(
            SumstatRow { eaf: None, ..twice },
            SumstatRow {
                eaf: None,
                ..original
            },
            "every field other than the rounded frequency must round-trip exactly"
        );
    }

    #[test]
    fn regression_type_labels_parse_to_their_scales() {
        assert_eq!(
            TestType::parse("LinearRegression").effect_scale(),
            EffectScale::Linear
        );
        for label in [
            "LogisticRegression",
            "FirthRegression",
            "ScoreTest",
            "SPA",
            "FisherExact",
        ] {
            assert_eq!(
                TestType::parse(label).effect_scale(),
                EffectScale::LogOdds,
                "{label}"
            );
        }
    }

    /// A writer emitting a label this reader predates must degrade to "scale
    /// unknown", not fail the run.
    #[test]
    fn unknown_regression_types_degrade_rather_than_fail() {
        assert_eq!(TestType::parse("SomeFutureTest"), TestType::Unknown);
        assert_eq!(TestType::parse(""), TestType::Unknown);
        assert_eq!(TestType::Unknown.effect_scale(), EffectScale::Unknown);
    }

    /// Fisher's exact is the only test whose SE is not analytic, so it is the
    /// only one the reader must back-calculate for.
    #[test]
    fn only_fisher_exact_needs_a_derived_standard_error() {
        assert!(TestType::FisherExact.se_is_derived_from_contingency());
        for test_type in [
            TestType::LinearRegression,
            TestType::LogisticRegression,
            TestType::FirthRegression,
            TestType::ScoreTest,
            TestType::Spa,
            TestType::Unknown,
        ] {
            assert!(!test_type.se_is_derived_from_contingency(), "{test_type:?}");
        }
    }

    #[test]
    fn non_finite_or_zero_standard_errors_are_not_weightable() {
        let mut r = row();
        r.se = 0.0;
        assert!(!r.is_weightable());
        r.se = f64::NAN;
        assert!(!r.is_weightable());
        r.se = 0.05;
        r.beta = f64::INFINITY;
        assert!(!r.is_weightable());
        assert!(row().is_weightable());
    }
}
