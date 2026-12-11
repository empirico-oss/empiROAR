//! Association result rows and the emitted headline p-value.
//!
//! Row quality is derived from the headline rule. Effect-allele labels stay
//! in the sibling orientation module; the contingency table stays on the
//! parent.

use std::fmt;
use std::sync::Arc;

use empiroar_core::variant_alleles::VariantAlleles;

use super::effect_allele::EffectAlleleOrientation;
use super::{
    BinaryContingencyTable, FisherDecision, FisherHeadline, FisherOpportunity, FisherRoute,
    GwasErrorKind, RegressionType, VariantPhenotypePair,
};

/// Headline `p_value` written to Parquet.
///
/// In-memory `AssociationResult.p_value` stays `f64` so numeric kernels do
/// not thread `Option`. Nullability is an emit concern. A non-finite
/// headline is null rather than NaN because the column is nullable.
///
/// A set `error_kind` nulls the headline only when it describes the terminal
/// test. [`GwasErrorKind::describes_terminal_test`] is that pairing: Fisher
/// promotion of a failed regression, and a Firth kind left on a row whose
/// terminal type is still Firth. A finished terminal test keeps its
/// headline — Fisher-only routes, a converged Firth fit after a failed SPA
/// correction, a score row whose Firth or SPA correction never replaced the
/// score test. Auxiliary method p-values are not passed through this function.
///
/// `ResultStatus::classify` uses the same rule, so a row whose emitted
/// headline is null is `Failed`. A kept headline with a set `error_kind` is
/// `OkWithCaveat`: usable, with the kind still on the row.
#[inline]
pub fn emitted_headline_p_value(
    p_value: f64,
    regression_type: &RegressionType,
    error_kind: Option<GwasErrorKind>,
) -> Option<f64> {
    if !p_value.is_finite() {
        return None;
    }
    if error_kind.is_some_and(|kind| kind.describes_terminal_test(regression_type)) {
        return None;
    }
    Some(p_value)
}

/// Self-describing row-quality discriminator.
///
/// Derived once at row finalisation from the emitted headline
/// ([`emitted_headline_p_value`]) so downstream consumers can filter on a
/// single field instead of re-deriving the truth table from
/// `(regression_type, error_kind, p_value.is_finite())`.
///
/// Not a Parquet column. `OkWithCaveat` is produced when the emitted
/// headline is finite and `error_kind` is set: the terminal test finished,
/// and the kind describes a method that is not that test.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ResultStatus {
    /// Emitted headline is finite and `error_kind` is `None`. The result is
    /// fully usable.
    #[default]
    Ok,
    /// Emitted headline is finite and `error_kind` is set. The terminal test
    /// finished; the kind records a method that did not replace it.
    OkWithCaveat,
    /// Emitted headline is null: the in-memory `p_value` is non-finite, or
    /// `error_kind` describes the terminal test. The row is not a rankable
    /// association.
    Failed,
}

impl ResultStatus {
    /// Single source of truth for the row-quality classification.
    ///
    /// Agrees with [`emitted_headline_p_value`]. A finite headline whose kind
    /// does not describe the terminal test is [`Self::OkWithCaveat`].
    #[inline]
    pub fn classify(
        p_value: f64,
        regression_type: RegressionType,
        error_kind: Option<GwasErrorKind>,
    ) -> Self {
        if emitted_headline_p_value(p_value, &regression_type, error_kind).is_none() {
            Self::Failed
        } else if error_kind.is_some() {
            Self::OkWithCaveat
        } else {
            Self::Ok
        }
    }

    #[inline]
    pub fn serde_name(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::OkWithCaveat => "ok_with_caveat",
            Self::Failed => "failed",
        }
    }

    pub fn from_serde_name(s: &str) -> Option<Self> {
        Some(match s {
            "ok" => Self::Ok,
            "ok_with_caveat" => Self::OkWithCaveat,
            "failed" => Self::Failed,
            _ => return None,
        })
    }
}

impl serde::Serialize for ResultStatus {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.serde_name())
    }
}

impl<'de> serde::Deserialize<'de> for ResultStatus {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = <&str>::deserialize(deserializer)?;
        Self::from_serde_name(s)
            .ok_or_else(|| serde::de::Error::custom(format!("unknown ResultStatus variant: {s}")))
    }
}

#[cfg(test)]
mod result_status_tests {
    use super::*;

    #[test]
    fn classify_finite_p_no_kind_is_ok() {
        assert_eq!(
            ResultStatus::classify(0.04, RegressionType::ScoreTest, None),
            ResultStatus::Ok
        );
    }

    #[test]
    fn classify_finite_p_with_kind_follows_the_terminal_test() {
        assert_eq!(
            ResultStatus::classify(
                0.04,
                RegressionType::ScoreTest,
                Some(GwasErrorKind::SpaCorrectionFailed)
            ),
            ResultStatus::OkWithCaveat
        );
        assert_eq!(
            ResultStatus::classify(
                0.04,
                RegressionType::ScoreTest,
                Some(GwasErrorKind::FirthNullModelUnavailable)
            ),
            ResultStatus::Failed
        );
        assert_eq!(
            ResultStatus::classify(
                0.04,
                RegressionType::FirthRegression,
                Some(GwasErrorKind::FirthNonConvergence)
            ),
            ResultStatus::Failed
        );
        assert_eq!(
            ResultStatus::classify(
                0.04,
                RegressionType::FisherExact,
                Some(GwasErrorKind::ScoreComputation)
            ),
            ResultStatus::Failed
        );
    }

    #[test]
    fn classify_nan_p_is_failed_regardless_of_kind() {
        assert_eq!(
            ResultStatus::classify(f64::NAN, RegressionType::ScoreTest, None),
            ResultStatus::Failed
        );
        assert_eq!(
            ResultStatus::classify(
                f64::NAN,
                RegressionType::FirthRegression,
                Some(GwasErrorKind::FirthFit)
            ),
            ResultStatus::Failed
        );
        assert_eq!(
            ResultStatus::classify(f64::INFINITY, RegressionType::ScoreTest, None),
            ResultStatus::Failed
        );
    }

    #[test]
    fn emitted_headline_is_null_when_error_kind_is_set_or_p_is_non_finite() {
        assert_eq!(
            emitted_headline_p_value(0.042, &RegressionType::ScoreTest, None),
            Some(0.042)
        );
        assert_eq!(
            emitted_headline_p_value(
                0.042,
                &RegressionType::FisherExact,
                Some(GwasErrorKind::ScoreComputation)
            ),
            None
        );
        assert_eq!(
            emitted_headline_p_value(f64::NAN, &RegressionType::ScoreTest, None),
            None
        );
        assert_eq!(
            emitted_headline_p_value(
                f64::NAN,
                &RegressionType::FisherExact,
                Some(GwasErrorKind::ScoreComputation)
            ),
            None
        );
    }

    /// A finished terminal test keeps its headline. A kind that names that
    /// same test, or a Fisher salvage of a failed regression, does not.
    #[test]
    fn emitted_headline_keeps_a_finished_test_and_nulls_a_failed_terminal_test() {
        assert_eq!(
            emitted_headline_p_value(
                0.04,
                &RegressionType::FisherExact,
                Some(GwasErrorKind::FisherFallbackInsufficientSamplesForRegression)
            ),
            Some(0.04)
        );
        // A missing null model under `--always-fisher-exact` keeps Fisher in
        // `fe_p_value` only: the companion never writes a headline.
        assert_eq!(
            emitted_headline_p_value(
                0.04,
                &RegressionType::FisherExact,
                Some(GwasErrorKind::FisherFallbackNoNullModelAvailable)
            ),
            None
        );
        assert_eq!(
            emitted_headline_p_value(
                0.004,
                &RegressionType::FirthRegression,
                Some(GwasErrorKind::SpaCorrectionFailed)
            ),
            Some(0.004)
        );
        for terminal in [RegressionType::ScoreTest, RegressionType::SPA] {
            assert_eq!(
                emitted_headline_p_value(
                    0.04,
                    &terminal,
                    Some(GwasErrorKind::FirthNullModelUnavailable)
                ),
                None,
                "a row that needed Firth and could not get it has no headline"
            );
        }
        assert_eq!(
            emitted_headline_p_value(
                0.04,
                &RegressionType::ScoreTest,
                Some(GwasErrorKind::SpaCorrectionFailed)
            ),
            Some(0.04)
        );
        assert_eq!(
            emitted_headline_p_value(
                0.04,
                &RegressionType::ScoreTest,
                Some(GwasErrorKind::FirthNonConvergence)
            ),
            Some(0.04)
        );
        assert_eq!(
            emitted_headline_p_value(
                f64::NAN,
                &RegressionType::FirthRegression,
                Some(GwasErrorKind::FirthNonConvergence)
            ),
            None
        );
        assert_eq!(
            emitted_headline_p_value(
                0.04,
                &RegressionType::FirthRegression,
                Some(GwasErrorKind::FirthFit)
            ),
            None
        );
    }

    #[test]
    fn serde_round_trips_for_every_variant() {
        for status in [
            ResultStatus::Ok,
            ResultStatus::OkWithCaveat,
            ResultStatus::Failed,
        ] {
            let json = serde_json::to_string(&status).unwrap();
            let parsed: ResultStatus = serde_json::from_str(&json).unwrap();
            assert_eq!(parsed, status);
        }
    }
}

/// Invert an odds ratio when re-orienting an effect from the cohort-minor
/// allele to the ALT allele. Saturation cases round-trip exactly:
/// `0.0 <-> INFINITY`; every other finite positive value maps to its
/// reciprocal `1.0 / o`. `NaN` is preserved.
#[inline]
fn invert_odds_ratio(or: f32) -> f32 {
    if or == 0.0 {
        f32::INFINITY
    } else if or.is_infinite() {
        0.0
    } else {
        1.0 / or
    }
}

/// Standardized result of association analysis
///
/// This structure contains the results of statistical association tests,
/// regardless of the method used. It provides a uniform interface for
/// downstream analysis and reporting.
///
/// Uses Arc<str> for sample_set_id and chromosome to reduce memory allocation
/// overhead when these values are shared across many results.
#[derive(Debug, Clone)]
pub struct AssociationResult {
    pub variant_phenotype_pair: VariantPhenotypePair,
    /// Sample set ID using Arc<str> for memory efficiency (shared across results)
    pub sample_set_id: Arc<str>,
    /// Chromosome using Arc<str> for memory efficiency (shared across results)
    pub chromosome: Arc<str>,
    /// Genomic position parsed from variant_id (format: chr:position:ref:alt)
    pub position: u32,
    pub p_value: f64,
    /// Score test p-value (always available)
    pub score_p_value: Option<f64>,
    /// Firth-corrected p-value (only available if Firth regression succeeded)
    pub firth_p_value: Option<f64>,
    /// SPA-corrected p-value (only available if SPA correction ran)
    pub spa_p_value: Option<f64>,
    /// Fisher's Exact test p-value (when contingency table analysis is used)
    pub fe_p_value: Option<f64>,
    /// Free-form display string. Format is
    /// `"{stable_prefix} ({detail})"` (or just `{stable_prefix}` when no
    /// detail is supplied). Display-only — not safely parseable; use
    /// `error_kind` for typed dispatch.
    pub error_details: Option<String>,
    /// Typed error kind for downstream counting/aggregation. `Some`
    /// iff this row carries an emission-time error annotation; the
    /// human-readable diagnostic remains in `error_details`. The two
    /// fields are kept in lockstep at every emission site by stamping a
    /// single [`GwasError`] onto both. Promotion via
    /// [`AssociationResult::finalize_with_fisher_fallback`] preserves
    /// this field so the upstream cause is never lost when Fisher takes
    /// over the in-memory headline. A set kind nulls the Parquet headline
    /// only when [`GwasErrorKind::describes_terminal_test`] is true for the
    /// row's terminal `regression_type`. A finished terminal test whose kind
    /// names a different method keeps a finite headline.
    pub error_kind: Option<GwasErrorKind>,
    /// Self-describing row-quality bit. Computed at finalisation from
    /// [`emitted_headline_p_value`]: `Failed` when the emitted headline is
    /// null (non-finite in-memory p, or the kind describes the terminal
    /// test); `OkWithCaveat` when the emitted headline is finite and
    /// `error_kind` is set; `Ok` when the headline is finite and
    /// `error_kind` is none. Not a Parquet column.
    pub result_status: ResultStatus,
    /// Score test beta coefficient. `Some` when a score test produced finite
    /// information, including a bound skip that later emits Fisher. `None` on
    /// a native Fisher row and on a failed score test.
    pub score_beta: Option<f32>,
    /// Firth regression beta coefficient. `Some` iff Firth converged.
    pub firth_beta: Option<f32>,
    /// Score test odds ratio = `exp(score_beta)`. `Some` when a score test
    /// produced finite information, including a bound skip that later emits
    /// Fisher. `None` on a native Fisher row and on a failed score test.
    pub score_odds_ratio: Option<f32>,
    /// Firth regression odds ratio = `exp(firth_beta)`. `Some` iff Firth
    /// converged.
    pub firth_odds_ratio: Option<f32>,
    /// Unadjusted 2x2 cross-product odds ratio computed from the row's
    /// contingency table. Populated on every binary path (Score, Firth,
    /// Fisher); `None` only for quantitative rows or genuinely degenerate
    /// cell configurations. Distinct from `score_odds_ratio` /
    /// `firth_odds_ratio`, which are covariate-adjusted regression
    /// estimates.
    pub contingency_odds_ratio: Option<f32>,
    /// Path-aggregated effect estimate for Display and downstream
    /// consumers: Firth beta when Firth converged (the MLE), else the SPA
    /// p-matched effect `sgn(U) * sqrt(chi_square_SPA) * SE` when SPA
    /// succeeded (`score_beta` still holds `U/V`), else score beta when the
    /// score test produced finite information, else `log(contingency OR)` for
    /// Fisher rows, else `None`.
    pub beta: Option<f32>,
    /// Standard error of the effect estimate. On a converged Firth row this
    /// is `|beta| / sqrt(chi_square)` when chi-square is above `1e-8` and
    /// that width is a positive finite f32. At or below that floor the row
    /// stays when the curvature SE is positive and finite. An inversion
    /// above the floor that is not a positive finite f32 is a
    /// non-convergence: no Firth headline and no standard error. A
    /// non-finite curvature SE is a non-convergence.
    pub standard_error: Option<f32>,
    /// 1-df chi-square backing the headline `p_value`: U²/V for a score test,
    /// the likelihood-ratio statistic for Firth, Wald z² for linear, and for
    /// SPA the chi-square whose 1-df tail is the unfloored SPA p, computed in
    /// log space. `None` for Fisher, for a
    /// non-finite headline that is not a withheld score row, and for a linear
    /// row whose standard error is too small to form z. A score row whose
    /// requested SPA correction failed below `--spa-pthresh` keeps U²/V
    /// so the failed correction can be inspected.
    pub chi_square: Option<f64>,
    /// Score test numerator: U = g_res' * (y-p)
    pub score_statistic: Option<f64>,
    /// Score test denominator/variance: V = g_res' * W * g_res
    pub score_variance: Option<f64>,
    pub regression_type: RegressionType,
    pub table: BinaryContingencyTable,
    /// Tri-state record of whether Firth produced this row under the
    /// consistent-test-type-across-sample-sets feature.
    ///
    /// - `None`: feature not enabled, or quantitative trait.
    /// - `Some(true)`: forced Firth produced this row.
    /// - `Some(false)`: consistent-test-type was active but this row is not
    ///   a forced Firth result. Reached either by being eligible-but-not-chosen
    ///   for forced Firth, or by forced Firth being attempted and Fisher
    ///   taking over via [`AssociationResult::finalize_with_fisher_fallback`].
    ///
    /// Pair this with [`Self::forced_firth_attempted`] for full intent +
    /// outcome. Write through [`Self::mark_forced_firth_succeeded`] or
    /// [`Self::mark_forced_firth_failed_for_fisher_fallback`] rather than
    /// assigning the field directly, to keep the two flags in lockstep.
    pub forced_firth: Option<bool>,
    /// Intent flag for the cross-ancestry forced-Firth reprocess pipeline.
    /// `Some(true)` when this row was selected for forced Firth, regardless
    /// of whether Firth actually produced the headline. Survives Fisher
    /// promotion via [`AssociationResult::finalize_with_fisher_fallback`].
    /// `None` for rows that were never selected for forced Firth.
    ///
    /// The only sanctioned write path is via the
    /// [`AssociationResult::mark_forced_firth_succeeded`] /
    /// [`AssociationResult::mark_forced_firth_failed_for_fisher_fallback`]
    /// methods, which set this field together with `forced_firth` so the
    /// two cannot drift.
    pub forced_firth_attempted: Option<bool>,
    /// Legacy cohort-minor flag. Not an output field.
    ///
    /// Production harmonization stamps `Some(false)`: BT and QT regress on
    /// stored ALT, and sparse Firth restores that orientation in the
    /// dispatcher before the row is emitted. `Some(true)` is the retired
    /// cohort-minor fit. [`Self::finalize_with_fisher_fallback`] still
    /// negates once if that flag is set and [`Self::reoriented`] is false.
    /// Setting it on a row the dispatcher already restored would flip the
    /// sign a second time.
    ///
    /// Excluded from every output surface: the parquet schema
    /// (`results_repo.rs` `ArrowResultRecord`), pyo3, the Python record, and
    /// `MetaInputRow::from_association`. The run-level
    /// `effect_allele_orientation` marker states the contract, not this bit.
    pub genotype_recoded: Option<bool>,
    /// Guard for the legacy finalize negation. Set `true` the first time
    /// that negation runs, so a row that passes through
    /// [`Self::finalize_with_fisher_fallback`] twice is not negated twice.
    /// Production rows never enter that path. Not an output field; excluded
    /// from all serialization surfaces (see [`Self::genotype_recoded`]).
    pub reoriented: bool,
    /// Rule that made this row `FisherExact`. Set when the policy emits, and
    /// again when finalize promotes a failed fit. Not a Parquet column. The
    /// sidecar `n_fisher_exact_by_route` is the public contract.
    pub fisher_route: Option<FisherRoute>,
    /// Stored roar labels of the tested row. `None` on a legacy shard, an
    /// RSID with no `ref`/`alt` columns, and the metadata-free id fallback.
    /// Never parsed out of `variant_id`: after reference alignment the id
    /// can disagree with the stored labels.
    ///
    /// One shared handle per variant. Cloning a result row bumps that
    /// refcount; it does not copy the labels.
    pub alleles: Option<Arc<VariantAlleles>>,
}

impl AssociationResult {
    /// Cross-ancestry forced Firth produced this row. Pair the outcome
    /// (`forced_firth`) with the intent (`forced_firth_attempted`) atomically
    /// so the two fields cannot drift across call sites.
    #[inline]
    pub fn mark_forced_firth_succeeded(&mut self) {
        self.forced_firth = Some(true);
        self.forced_firth_attempted = Some(true);
    }

    /// Cross-ancestry forced Firth was attempted but Firth could not produce
    /// the headline (Fisher will, via [`Self::finalize_with_fisher_fallback`]).
    /// Sets `forced_firth = Some(false)` because the row is eligible
    /// (consistent-test-type was active when the reprocess was queued) and is
    /// no longer a Firth result. `forced_firth_attempted = Some(true)`
    /// preserves the intent.
    #[inline]
    pub fn mark_forced_firth_failed_for_fisher_fallback(&mut self) {
        self.forced_firth = Some(false);
        self.forced_firth_attempted = Some(true);
    }

    /// Re-orient all allele-oriented output fields to the stored ALT allele.
    ///
    /// No-op unless the internal fit ran on the cohort-minor allele
    /// (`genotype_recoded == Some(true)`) AND reorientation has not already
    /// been applied (`!self.reoriented`). On the flipped path this:
    /// - negates `beta`, `score_beta`, `firth_beta` (effect direction flips);
    /// - inverts `score_odds_ratio`, `firth_odds_ratio` (`0 <-> INFINITY`,
    ///   else `1.0 / o`);
    /// - swaps the three contingency cell pairs on `self.table`
    ///   (`n_alt_cases <-> n_ref_cases`, `n_alt_controls <-> n_ref_controls`,
    ///   `n_alt_alleles <-> n_ref_alleles`);
    /// - recomputes `contingency_odds_ratio` from the swapped cells via
    ///   `self.table.odds_ratio()` (NOT by inverting the stored f32, to avoid
    ///   round-trip drift and to inherit the saturation/all-zero guards).
    ///
    /// `score_statistic` (signed U = g_res'(y-p)) and `score_variance` (V) are
    /// intentionally NOT reoriented: flipping the genotype negates U, but
    /// neither field is serialized (absent from `results_repo.rs` and `None`
    /// in `MetaInputRow`), so leaving them minor-oriented is invisible to
    /// output. If either is ever serialized, negate `score_statistic` here or
    /// document it as minor-oriented. `chi_square = U^2/V` and
    /// `standard_error` are sign-invariant and need no change.
    ///
    /// Private: reorientation is reached only through
    /// [`Self::finalize_with_fisher_fallback`], never called directly by an
    /// emit path.
    #[inline]
    fn reorient_to_alt(&mut self) {
        if self.genotype_recoded != Some(true) || self.reoriented {
            return;
        }
        self.reoriented = true;

        self.beta = self.beta.map(|b| -b);
        self.score_beta = self.score_beta.map(|b| -b);
        self.firth_beta = self.firth_beta.map(|b| -b);

        self.score_odds_ratio = self.score_odds_ratio.map(invert_odds_ratio);
        self.firth_odds_ratio = self.firth_odds_ratio.map(invert_odds_ratio);

        std::mem::swap(&mut self.table.n_alt_cases, &mut self.table.n_ref_cases);
        std::mem::swap(
            &mut self.table.n_alt_controls,
            &mut self.table.n_ref_controls,
        );
        std::mem::swap(&mut self.table.n_alt_alleles, &mut self.table.n_ref_alleles);

        self.contingency_odds_ratio = self.table.odds_ratio();
    }

    /// Null the in-memory headline of a score row whose requested SPA
    /// correction failed and whose score p is strictly below `threshold`.
    ///
    /// The caller passes `--spa-pthresh` when Firth is off. Returns `true`
    /// only on that hit. The score number stays in `score_p_value`. Beta,
    /// standard error, chi-square, and the method columns stay. `error_kind`
    /// is already `spa_correction_failed`. A clean score row, a converged SPA
    /// row, and a failed SPA row whose score p is at or above the threshold
    /// return `false` without writing. A non-finite score p does not enter:
    /// the comparison is a positive `<`. Equality at the threshold keeps the
    /// headline.
    #[inline]
    pub fn withdraw_failed_spa_score_headline(&mut self, threshold: f64) -> bool {
        if self.regression_type != RegressionType::ScoreTest {
            return false;
        }
        if self.error_kind != Some(GwasErrorKind::SpaCorrectionFailed) {
            return false;
        }
        let Some(score_p) = self.score_p_value else {
            return false;
        };
        if !(score_p < threshold) {
            return false;
        }
        self.p_value = f64::NAN;
        self.refresh_result_status();
        true
    }

    /// The terminal test's statistic stays, and the headline does not.
    ///
    /// True after [`Self::withdraw_failed_spa_score_headline`]: the reported
    /// test is still `ScoreTest`, the kind is `spa_correction_failed`, and
    /// the in-memory headline is non-finite. Finalize returns on this before
    /// it clears chi-square and before it promotes Fisher.
    #[inline]
    pub fn keeps_terminal_stats_without_headline(&self) -> bool {
        self.regression_type == RegressionType::ScoreTest
            && self.error_kind == Some(GwasErrorKind::SpaCorrectionFailed)
            && !self.p_value.is_finite()
    }

    /// Finalize a BT row for output. Idempotent.
    ///
    /// Invariant: when the in-memory headline `p_value` is non-finite (a
    /// regression failure), `fisher` emits for the failed fit, and a finite
    /// Fisher p exists ([`Self::promoted_fisher_p_value`]), promote Fisher to
    /// the terminal `regression_type` and copy that p into `fe_p_value` and
    /// the in-memory headline. Preserves `error_details`, `error_kind`, `score_*`,
    /// `firth_*`, `fe_p_value`, and `forced_firth_attempted` so consumers
    /// can still read upstream context. A preserved regression `error_kind`
    /// describes the failed test, so the promoted Fisher headline is null
    /// ([`emitted_headline_p_value`]) and the row is [`ResultStatus::Failed`].
    ///
    /// A score row that already withheld its headline
    /// ([`Self::keeps_terminal_stats_without_headline`]) is the exception:
    /// the reported test stays `ScoreTest`, chi-square stays, and a finite
    /// companion `fe_p_value` is not copied into the headline.
    ///
    /// `forced_firth` is preserved as a tri-state on promotion: an input of
    /// `Some(_)` becomes `Some(false)` (the consistent-test-type feature was
    /// active, but the row is no longer a Firth result), and `None` remains
    /// `None` (feature was off / quantitative; nothing to record).
    ///
    /// No-op when the headline is already finite (success row), when `fisher`
    /// declines the failed fit, or when no finite Fisher p exists (no
    /// companion and not a failed Firth fit) — the failure NaN stays so
    /// consumers can detect the unrecoverable row.
    #[inline]
    pub(crate) fn finalize_with_fisher_fallback(&mut self, fisher: FisherHeadline) {
        // Re-orient to ALT FIRST — before the finite-p early return below.
        // The early return covers the common success case (every QT row and
        // every successful BT row); placing reorientation after it would
        // silently skip nearly all output. The guard bit inside
        // `reorient_to_alt` keeps this idempotent across repeated finalize.
        self.reorient_to_alt();
        if self.p_value.is_finite() {
            self.result_status =
                ResultStatus::classify(self.p_value, self.regression_type.clone(), self.error_kind);
            return;
        }
        // A withheld score headline already names the failed correction.
        // Keep the score statistic and do not promote Fisher onto it.
        if self.keeps_terminal_stats_without_headline() {
            self.result_status =
                ResultStatus::classify(self.p_value, self.regression_type.clone(), self.error_kind);
            return;
        }
        // A non-finite headline is not backed by the statistic this row still
        // carries (a stale score value, or nothing). Clear it on every exit,
        // including Fisher promotion.
        self.chi_square = None;
        let FisherDecision::Emit { route, .. } =
            fisher.decide(FisherOpportunity::FailedFit { table: &self.table })
        else {
            self.refresh_result_status();
            return;
        };
        let Some(fe_p) = self.promoted_fisher_p_value() else {
            self.refresh_result_status();
            return;
        };
        self.fe_p_value = Some(fe_p);
        self.forced_firth = self.forced_firth.map(|_| false);
        self.adopt_fisher_headline(fe_p);
        self.stamp_fisher_route(route);
    }

    /// Fisher's p for a failed fit inside the ceilings: the companion when the
    /// run computed one, otherwise computed here for a failed Firth fit, so a
    /// default run computes Fisher's exact only for the rows it promotes.
    #[inline]
    fn promoted_fisher_p_value(&self) -> Option<f64> {
        match self.fe_p_value {
            Some(fe_p) => Some(fe_p),
            None if self.regression_type == RegressionType::FirthRegression => {
                Some(self.table.fisher_exact_p_value())
            }
            None => None,
        }
        .filter(|fe_p| fe_p.is_finite())
    }

    /// Record the rule that chose Fisher. A later emit replaces an earlier
    /// stamp: finalize is the terminal choice when it promotes.
    #[inline]
    pub(crate) fn stamp_fisher_route(&mut self, route: FisherRoute) {
        self.fisher_route = Some(route);
    }

    /// Makes `fe_p` the headline. Every Fisher headline is written here.
    ///
    /// A FisherExact row reports only the contingency effect: a leftover
    /// score or Firth beta, its width, or its chi-square would sit beside a
    /// Fisher label. `beta` is null when the contingency odds ratio is absent.
    /// The caller owns `contingency_odds_ratio`, the error fields, and
    /// `forced_firth`, which differ by route.
    #[inline]
    pub(crate) fn adopt_fisher_headline(&mut self, fe_p: f64) {
        self.fe_p_value = Some(fe_p);
        self.p_value = fe_p;
        self.regression_type = RegressionType::FisherExact;
        self.chi_square = None;
        self.beta = self.contingency_odds_ratio.map(|or| or.ln());
        self.standard_error = None;
        self.refresh_result_status();
    }

    /// `-log10` of the emitted headline, in log space.
    ///
    /// From `chi_square` where that statistic backs `p_value` (score, Firth,
    /// linear, SPA). From the 2x2 table for a Fisher row whose p underflowed.
    /// From `p_value` otherwise. `None` whenever the emitted
    /// headline is null ([`emitted_headline_p_value`]): the in-memory headline
    /// is non-finite, or `error_kind` describes the terminal test. Also `None`
    /// when a Fisher p of 0 has no usable table.
    pub(crate) fn neg_log10_p_value(&self) -> Option<f64> {
        if emitted_headline_p_value(self.p_value, &self.regression_type, self.error_kind).is_none()
        {
            return None;
        }
        let from_statistic = match self.regression_type {
            RegressionType::ScoreTest
            | RegressionType::FirthRegression
            | RegressionType::LinearRegression
            | RegressionType::SPA => self
                .chi_square
                .map(empiroar_regression::neg_log10_chi2_1df_sf),
            RegressionType::FisherExact if self.p_value < f64::MIN_POSITIVE => {
                self.table.fisher_exact_neg_log10_p()
            }
            RegressionType::FisherExact
            | RegressionType::LogisticRegression
            | RegressionType::None => None,
        };
        from_statistic.or_else(|| neg_log10(self.p_value))
    }

    /// Headline odds ratio, the `odds_ratio` column.
    ///
    /// `exp(beta)` on an SPA row, whose `beta` is the p-matched effect rather
    /// than `U/V`. On `FisherExact`, the contingency cross-product, which is
    /// `exp(beta)` when beta is the contingency log-odds. Otherwise the Firth
    /// odds ratio when Firth converged, else `exp(U/V)`, else the contingency
    /// cross-product.
    pub(crate) fn odds_ratio(&self) -> Option<f32> {
        match self.regression_type {
            RegressionType::SPA => self.beta.map(|beta| f64::from(beta).exp() as f32),
            RegressionType::FisherExact => self.contingency_odds_ratio,
            _ => self
                .firth_odds_ratio
                .or(self.score_odds_ratio)
                .or(self.contingency_odds_ratio),
        }
    }

    /// Recompute `result_status` from the row's current `p_value` /
    /// `error_kind`. Call after directly mutating either field outside
    /// of `finalize_with_fisher_fallback`.
    #[inline]
    pub fn refresh_result_status(&mut self) {
        self.result_status =
            ResultStatus::classify(self.p_value, self.regression_type.clone(), self.error_kind);
    }

    /// Which stored label the effect fields are relative to.
    ///
    /// Production rows report stored ALT. A legacy row still marked
    /// `genotype_recoded` and not yet passed through finalize reports the
    /// reference. That is the per-row reading of the run-level `"alt"`
    /// marker.
    #[inline]
    fn effect_allele_orientation(&self) -> EffectAlleleOrientation {
        if self.genotype_recoded == Some(true) && !self.reoriented {
            EffectAlleleOrientation::Ref
        } else {
            EffectAlleleOrientation::Alt
        }
    }

    #[inline]
    fn effect_and_other(&self) -> Option<(&str, &str)> {
        let alleles = self.alleles.as_deref()?;
        Some(self.effect_allele_orientation().effect_and_other(alleles))
    }

    /// The allele `beta`, the odds ratios, and `n_alt_*` are relative to.
    /// `None` when the identity pass had no stored labels.
    #[inline]
    pub fn effect_allele(&self) -> Option<&str> {
        self.effect_and_other().map(|(effect, _)| effect)
    }

    /// The allele the effect is contrasted with. `None` when
    /// [`Self::effect_allele`] is.
    #[inline]
    pub fn other_allele(&self) -> Option<&str> {
        self.effect_and_other().map(|(_, other)| other)
    }
}

fn neg_log10(p: f64) -> Option<f64> {
    if p == 0.0 {
        return None;
    }
    if p >= 1.0 {
        return Some(0.0);
    }
    Some(-p.log10())
}

impl fmt::Display for AssociationResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Variant: {}, Phenotype: {}, P-value: {:.6e}",
            self.variant_phenotype_pair.variant_id,
            self.variant_phenotype_pair.phenotype_id,
            self.p_value
        )?;

        // Show both score and Firth p-values if available
        if let Some(score_p) = self.score_p_value {
            write!(f, " (Score: {:.6e}", score_p)?;
            if let Some(firth_p) = self.firth_p_value {
                write!(f, ", Firth: {:.6e})", firth_p)?;
            } else {
                write!(f, ")")?;
            }
        }

        write!(f, ", ")?;

        if let Some(odds_ratio) = self.odds_ratio() {
            write!(f, "OR: {:.4}, ", odds_ratio)?;
        }

        if let Some(beta) = self.beta {
            write!(f, "Beta: {:.4}, ", beta)?;
        }

        if let Some(se) = self.standard_error {
            write!(f, "SE: {:.4}, ", se)?;
        }

        // Include cell counts from the contingency table
        write!(
            f,
            "Table [Alt/Ref]: Cases[{}/{}] Controls[{}/{}], ",
            self.table.n_alt_cases,
            self.table.n_ref_cases,
            self.table.n_alt_controls,
            self.table.n_ref_controls
        )?;

        write!(f, "Method: {:?}", self.regression_type)
    }
}

#[cfg(test)]
mod finalize_with_fisher_fallback_tests {
    use super::*;
    use std::sync::Arc;

    /// Effective MAC 101, one past the default `--fet-max-mac`.
    fn outside_the_ceilings(mut row: AssociationResult) -> AssociationResult {
        row.table.n_alt_alleles = 101;
        row.table.n_ref_alleles = 1000;
        row.table.n = 551;
        assert!(row.table.minor_allele_count() > crate::run::defaults::GWAS_FET_MAX_MAC);
        row
    }

    fn base_failure_row() -> AssociationResult {
        AssociationResult {
            variant_phenotype_pair: VariantPhenotypePair {
                variant_id: "chr1:1:A:G".to_string(),
                phenotype_id: Arc::from("phe"),
            },
            sample_set_id: Arc::from("pop"),
            chromosome: Arc::from("chr1"),
            position: 1,
            p_value: f64::NAN,
            score_p_value: Some(0.04),
            firth_p_value: Some(f64::NAN),
            spa_p_value: None,
            fe_p_value: None,
            error_details: Some("Firth failed: fit".to_string()),
            error_kind: Some(GwasErrorKind::FirthFit),
            result_status: ResultStatus::Ok,
            score_beta: Some(0.3_f32),
            firth_beta: None,
            score_odds_ratio: Some(1.2_f32),
            firth_odds_ratio: None,
            contingency_odds_ratio: Some(1.5_f32),
            beta: None,
            standard_error: None,
            chi_square: Some(4.0),
            score_statistic: Some(2.0),
            score_variance: Some(1.0),
            regression_type: RegressionType::FirthRegression,
            table: BinaryContingencyTable {
                n_alt_cases: 1,
                n_alt_controls: 1,
                n_ref_cases: 9,
                n_ref_controls: 9,
                n: 10,
                n_cases: 5,
                n_controls: 5,
                n_alt_alleles: 2,
                n_ref_alleles: 18,
                min_cell_count: 1,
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

    fn base_success_row() -> AssociationResult {
        let mut row = base_failure_row();
        row.p_value = 0.04;
        row.firth_p_value = Some(0.04);
        row.firth_beta = Some(0.31_f32);
        row.firth_odds_ratio = Some(1.36_f32);
        row.beta = Some(0.31_f32);
        row.standard_error = Some(0.05_f32);
        row.error_details = None;
        row.error_kind = None;
        row
    }

    fn failed_spa_score_row(score_p: f64) -> AssociationResult {
        let mut row = base_success_row();
        row.regression_type = RegressionType::ScoreTest;
        row.p_value = score_p;
        row.score_p_value = Some(score_p);
        row.firth_p_value = None;
        row.firth_beta = None;
        row.firth_odds_ratio = None;
        row.beta = Some(0.22_f32);
        row.standard_error = Some(0.08_f32);
        row.chi_square = Some(7.5);
        row.score_statistic = Some(1.5);
        row.score_variance = Some(0.3);
        row.score_odds_ratio = Some(0.22_f64.exp() as f32);
        row.error_kind = Some(GwasErrorKind::SpaCorrectionFailed);
        row.error_details = Some("SPA failed: correction".to_string());
        row.result_status = ResultStatus::OkWithCaveat;
        row
    }

    #[test]
    fn withdraw_then_finalize_keeps_score_stats_and_does_not_promote_fisher() {
        let mut row = failed_spa_score_row(0.01);
        row.fe_p_value = Some(0.4);
        let chi_square = row.chi_square;
        let beta = row.beta;
        let standard_error = row.standard_error;
        let score_p = row.score_p_value;
        let score_statistic = row.score_statistic;
        let score_variance = row.score_variance;
        let score_odds_ratio = row.score_odds_ratio;

        assert!(row.withdraw_failed_spa_score_headline(0.05));
        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert!(row.p_value.is_nan());
        assert_eq!(
            emitted_headline_p_value(row.p_value, &row.regression_type, row.error_kind),
            None
        );
        assert_eq!(row.neg_log10_p_value(), None);
        assert_eq!(row.regression_type, RegressionType::ScoreTest);
        assert_eq!(row.error_kind, Some(GwasErrorKind::SpaCorrectionFailed));
        assert_eq!(row.result_status, ResultStatus::Failed);
        assert_eq!(row.chi_square, chi_square);
        assert_eq!(row.beta, beta);
        assert_eq!(row.standard_error, standard_error);
        assert_eq!(row.score_p_value, score_p);
        assert_eq!(row.score_statistic, score_statistic);
        assert_eq!(row.score_variance, score_variance);
        assert_eq!(row.score_odds_ratio, score_odds_ratio);
        assert_eq!(row.fe_p_value, Some(0.4));
        assert_ne!(row.p_value, row.fe_p_value.unwrap());
    }

    #[test]
    fn withdraw_no_ops_at_the_threshold_without_the_kind_and_on_spa() {
        let mut at_threshold = failed_spa_score_row(0.05);
        assert!(!at_threshold.withdraw_failed_spa_score_headline(0.05));
        assert_eq!(at_threshold.p_value, 0.05);
        assert!(!at_threshold.keeps_terminal_stats_without_headline());

        let mut above = failed_spa_score_row(0.2);
        assert!(!above.withdraw_failed_spa_score_headline(0.05));
        assert_eq!(above.p_value, 0.2);

        let mut clean = failed_spa_score_row(0.01);
        clean.error_kind = None;
        clean.error_details = None;
        clean.result_status = ResultStatus::Ok;
        assert!(!clean.withdraw_failed_spa_score_headline(0.05));
        assert_eq!(clean.p_value, 0.01);
        assert_eq!(clean.error_kind, None);

        let mut spa = failed_spa_score_row(0.01);
        spa.regression_type = RegressionType::SPA;
        spa.spa_p_value = Some(1e-8);
        spa.p_value = 1e-8;
        assert!(!spa.withdraw_failed_spa_score_headline(0.05));
        assert_eq!(spa.p_value, 1e-8);
        assert_eq!(spa.regression_type, RegressionType::SPA);

        let mut missing_score_p = failed_spa_score_row(0.01);
        missing_score_p.score_p_value = None;
        assert!(!missing_score_p.withdraw_failed_spa_score_headline(0.05));
        assert_eq!(missing_score_p.p_value, 0.01);

        let mut non_finite_score_p = failed_spa_score_row(0.01);
        non_finite_score_p.score_p_value = Some(f64::NAN);
        assert!(!non_finite_score_p.withdraw_failed_spa_score_headline(0.05));
        assert_eq!(non_finite_score_p.p_value, 0.01);

        // A negative score p is strictly below the threshold. The comparison
        // is `score_p < threshold`, so this is not a no-op.
        let mut negative = failed_spa_score_row(-0.01);
        assert!(negative.withdraw_failed_spa_score_headline(0.05));
        assert!(!negative.p_value.is_finite());

        // +infinity is not strictly below the threshold, so the headline stays.
        let mut positive_infinity = failed_spa_score_row(f64::INFINITY);
        assert!(!positive_infinity.withdraw_failed_spa_score_headline(0.05));
        assert_eq!(positive_infinity.p_value, f64::INFINITY);
    }

    #[test]
    fn finalize_classifies_a_withheld_score_row_without_a_prior_refresh() {
        let mut row = failed_spa_score_row(0.01);
        row.p_value = f64::NAN;
        row.result_status = ResultStatus::Ok;
        row.fe_p_value = Some(0.4);

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert_eq!(row.result_status, ResultStatus::Failed);
        assert_eq!(row.regression_type, RegressionType::ScoreTest);
        assert_eq!(row.chi_square, Some(7.5));
        assert_eq!(row.fe_p_value, Some(0.4));
        assert_eq!(
            emitted_headline_p_value(row.p_value, &row.regression_type, row.error_kind),
            None
        );
        assert_eq!(row.neg_log10_p_value(), None);
    }

    #[test]
    fn finalize_clears_chi_square_on_fisher_promotion() {
        let mut row = base_failure_row();
        row.fe_p_value = Some(0.012);
        row.chi_square = Some(4.0);

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert_eq!(row.regression_type, RegressionType::FisherExact);
        assert_eq!(row.chi_square, None);
    }

    /// Outside the sparse ceilings a failed fit is not relabelled: it keeps
    /// its own test type and failure, a blank headline, and `fe_p_value`.
    #[test]
    fn finalize_does_not_promote_a_failed_fit_outside_the_ceilings() {
        let mut row = outside_the_ceilings(base_failure_row());
        let failed_type = row.regression_type.clone();
        row.fe_p_value = Some(0.012);
        row.chi_square = Some(4.0);

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert_eq!(row.regression_type, failed_type);
        assert!(!row.p_value.is_finite());
        assert_eq!(row.fe_p_value, Some(0.012));
        assert_eq!(row.chi_square, None);
        assert_eq!(row.result_status, ResultStatus::Failed);
    }

    #[test]
    fn finalize_clears_chi_square_on_nan_row() {
        let mut row = outside_the_ceilings(base_failure_row());
        row.fe_p_value = None;
        row.chi_square = Some(4.0);

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert!(row.p_value.is_nan());
        assert_eq!(row.chi_square, None);
    }

    #[test]
    fn finalize_no_op_on_success_row() {
        let mut row = base_success_row();
        row.fe_p_value = Some(0.07);
        let before = row.clone();

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert_eq!(row.p_value, before.p_value);
        assert_eq!(row.regression_type, before.regression_type);
        assert_eq!(row.fe_p_value, before.fe_p_value);
        assert_eq!(row.error_details, before.error_details);
        assert_eq!(row.beta, before.beta);
        assert_eq!(row.forced_firth, before.forced_firth);
    }

    #[test]
    fn finalize_no_op_when_fe_p_value_none_outside_the_ceilings() {
        let mut row = outside_the_ceilings(base_failure_row());
        assert!(row.fe_p_value.is_none());

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert!(row.p_value.is_nan());
        assert_eq!(row.regression_type, RegressionType::FirthRegression);
        assert_eq!(
            row.fe_p_value, None,
            "Fisher is not computed outside the ceilings"
        );
        assert_eq!(row.error_details.as_deref(), Some("Firth failed: fit"));
    }

    /// Without `--always-fisher-exact`, a failed Firth fit inside
    /// both ceilings has no companion, so finalize computes Fisher's exact
    /// for that row and relabels it. The failed test's `error_kind` stays, so
    /// the written headline is null.
    #[test]
    fn a_default_failed_firth_fit_inside_the_ceilings_computes_fisher_and_promotes() {
        let mut row = base_failure_row();
        assert!(row.fe_p_value.is_none());
        let expected = row.table.fisher_exact_p_value();
        assert!(expected.is_finite());

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert_eq!(row.regression_type, RegressionType::FisherExact);
        assert_eq!(row.fe_p_value, Some(expected));
        assert_eq!(row.fisher_route, Some(FisherRoute::FailedFit));
        assert_eq!(row.error_kind, Some(GwasErrorKind::FirthFit));
        assert_eq!(row.result_status, ResultStatus::Failed);
        assert_eq!(
            emitted_headline_p_value(row.p_value, &row.regression_type, row.error_kind),
            None
        );
    }

    /// Only a failed Firth fit gets a computed Fisher p. A score row without a
    /// companion has nothing to promote, even inside the ceilings.
    #[test]
    fn a_default_failed_score_row_inside_the_ceilings_is_not_given_fisher() {
        let mut row = base_failure_row();
        row.regression_type = RegressionType::ScoreTest;
        row.firth_p_value = None;
        row.error_kind = Some(GwasErrorKind::ScoreInsufficientInformation);

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert_eq!(row.regression_type, RegressionType::ScoreTest);
        assert_eq!(row.fe_p_value, None);
        assert!(row.p_value.is_nan());
        assert_eq!(row.fisher_route, None);
    }

    #[test]
    fn finalize_no_op_when_fe_p_value_nan() {
        let mut row = base_failure_row();
        row.fe_p_value = Some(f64::NAN);

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert!(row.p_value.is_nan());
        assert_eq!(row.regression_type, RegressionType::FirthRegression);
        assert!(row.fe_p_value.expect("fe_p_value preserved").is_nan());
    }

    #[test]
    fn finalize_promotes_when_failure_and_finite_fe() {
        let mut row = base_failure_row();
        row.fe_p_value = Some(0.012);

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert_eq!(row.p_value, 0.012);
        assert_eq!(row.regression_type, RegressionType::FisherExact);
        // Tri-state: input forced_firth = None stays None (no fabricated
        // Some on a row whose pipeline never had the feature on).
        assert_eq!(row.forced_firth, None);
        assert_eq!(row.score_p_value, Some(0.04));
        assert!(row.firth_p_value.expect("firth_p_value preserved").is_nan());
        assert_eq!(row.fe_p_value, Some(0.012));
        assert_eq!(row.error_details.as_deref(), Some("Firth failed: fit"));
        assert_eq!(row.fisher_route, Some(FisherRoute::FailedFit));
    }

    #[test]
    fn finalize_keeps_an_emit_stamp_on_an_already_fisher_row() {
        let mut row = base_success_row();
        row.regression_type = RegressionType::FisherExact;
        row.fe_p_value = Some(row.p_value);
        row.fisher_route = Some(FisherRoute::CalledCell);
        row.error_kind = Some(GwasErrorKind::FirthNonConvergence);

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert_eq!(row.fisher_route, Some(FisherRoute::CalledCell));
        assert_eq!(row.error_kind, Some(GwasErrorKind::FirthNonConvergence));
    }

    #[test]
    fn finalize_preserves_error_kind_on_promote() {
        // Fisher promotion swaps the headline p-value but the upstream
        // cause (here: FirthFit) must remain visible on the row so the
        // counting repo can still attribute the triplet to the original
        // category. Clearing error_kind on promote would cause
        // silent drift between the typed field and error_details.
        let mut row = base_failure_row();
        row.fe_p_value = Some(0.013);
        assert_eq!(row.error_kind, Some(GwasErrorKind::FirthFit));

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert_eq!(row.regression_type, RegressionType::FisherExact);
        assert_eq!(row.p_value, 0.013);
        assert_eq!(row.error_kind, Some(GwasErrorKind::FirthFit));
        assert_eq!(row.error_details.as_deref(), Some("Firth failed: fit"));
        assert_eq!(row.result_status, ResultStatus::Failed);
        assert_eq!(
            emitted_headline_p_value(row.p_value, &row.regression_type, row.error_kind),
            None,
            "a preserved Firth kind describes the promoted Fisher test and nulls the emitted headline"
        );
    }

    #[test]
    fn finalize_backfills_beta_from_contingency_or() {
        let mut row = base_failure_row();
        row.fe_p_value = Some(0.01);
        row.beta = None;
        row.contingency_odds_ratio = Some(1.5_f32);

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        let expected = (1.5_f64).ln() as f32;
        assert_eq!(row.beta, Some(expected));
    }

    #[test]
    fn finalize_replaces_a_leftover_beta_with_the_contingency_log_odds() {
        let mut row = base_failure_row();
        row.fe_p_value = Some(0.01);
        row.beta = Some(0.42_f32);
        row.standard_error = Some(0.15_f32);
        row.contingency_odds_ratio = Some(2.0_f32);

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert_eq!(row.regression_type, RegressionType::FisherExact);
        assert_eq!(row.beta, Some(2.0_f32.ln()));
        assert_eq!(row.odds_ratio(), Some(2.0_f32));
        assert_eq!(row.standard_error, None);
    }

    #[test]
    fn finalize_leaves_beta_none_when_no_contingency_or() {
        let mut row = base_failure_row();
        row.fe_p_value = Some(0.01);
        row.beta = None;
        row.contingency_odds_ratio = None;

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert_eq!(row.beta, None);
        assert_eq!(row.standard_error, None);
        assert_eq!(row.regression_type, RegressionType::FisherExact);
    }

    #[test]
    fn finalize_nulls_a_leftover_beta_when_no_contingency_or() {
        let mut row = base_failure_row();
        row.fe_p_value = Some(0.01);
        row.beta = Some(0.42_f32);
        row.standard_error = Some(0.15_f32);
        row.contingency_odds_ratio = None;

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert_eq!(row.regression_type, RegressionType::FisherExact);
        assert_eq!(row.beta, None);
        assert_eq!(row.standard_error, None);
        assert_eq!(row.odds_ratio(), None);
        assert_eq!(row.score_beta, Some(0.3));
    }

    #[test]
    fn finalize_preserves_forced_firth_tri_state_on_promote() {
        // Some(true) -> Some(false): the consistent-test-type feature was
        // active and Firth was attempted, but the row is no longer a
        // Firth result after Fisher promotion.
        let mut from_some_true = base_failure_row();
        from_some_true.fe_p_value = Some(0.01);
        from_some_true.forced_firth = Some(true);
        from_some_true.finalize_with_fisher_fallback(FisherHeadline::default());
        assert_eq!(from_some_true.forced_firth, Some(false));

        // Some(false) -> Some(false): row was eligible but not chosen,
        // and is still not a Firth result. Tri-state unchanged.
        let mut from_some_false = base_failure_row();
        from_some_false.fe_p_value = Some(0.01);
        from_some_false.forced_firth = Some(false);
        from_some_false.finalize_with_fisher_fallback(FisherHeadline::default());
        assert_eq!(from_some_false.forced_firth, Some(false));

        // None -> None: feature was off / quantitative trait. Do not
        // fabricate a Some on promotion.
        let mut from_none = base_failure_row();
        from_none.fe_p_value = Some(0.01);
        from_none.forced_firth = None;
        from_none.finalize_with_fisher_fallback(FisherHeadline::default());
        assert_eq!(from_none.forced_firth, None);

        // Failure rows that do not promote keep forced_firth verbatim.
        let mut not_promoted = outside_the_ceilings(base_failure_row());
        not_promoted.fe_p_value = None;
        not_promoted.forced_firth = Some(true);
        not_promoted.finalize_with_fisher_fallback(FisherHeadline::default());
        assert_eq!(not_promoted.forced_firth, Some(true));
    }

    #[test]
    fn finalize_preserves_forced_firth_attempted() {
        let mut row = base_failure_row();
        row.fe_p_value = Some(0.02);
        row.forced_firth = Some(true);
        row.forced_firth_attempted = Some(true);

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert_eq!(row.regression_type, RegressionType::FisherExact);
        // Tri-state: Some(true) input flips to Some(false) on promote.
        assert_eq!(row.forced_firth, Some(false));
        assert_eq!(row.forced_firth_attempted, Some(true));
    }

    /// Calls `finalize_with_fisher_fallback` directly on a failed Firth row.
    /// `a_declined_failed_score_row_keeps_its_companion_off_the_headline` in
    /// `score_path` reaches the same step through the processor.
    #[test]
    fn a_declined_failed_fit_keeps_a_finite_fe_p_value_off_the_headline() {
        let mut row = base_failure_row();
        row.fe_p_value = Some(0.012);

        row.finalize_with_fisher_fallback(FisherHeadline::default().declining_for_test());

        assert!(row.p_value.is_nan());
        assert_eq!(row.regression_type, RegressionType::FirthRegression);
        assert_eq!(row.fe_p_value, Some(0.012));
        assert_eq!(row.error_kind, Some(GwasErrorKind::FirthFit));
        assert_eq!(row.result_status, ResultStatus::Failed);
    }

    #[test]
    fn finalize_is_idempotent() {
        let mut once = base_failure_row();
        once.fe_p_value = Some(0.013);
        once.finalize_with_fisher_fallback(FisherHeadline::default());

        let mut twice = once.clone();
        twice.finalize_with_fisher_fallback(FisherHeadline::default());

        assert_eq!(once.p_value, twice.p_value);
        assert_eq!(once.regression_type, twice.regression_type);
        assert_eq!(once.beta, twice.beta);
        assert_eq!(once.forced_firth, twice.forced_firth);
        assert_eq!(once.error_details, twice.error_details);
    }

    #[test]
    fn mark_forced_firth_succeeded_sets_both_flags() {
        let mut row = base_failure_row();
        row.forced_firth = None;
        row.forced_firth_attempted = None;

        row.mark_forced_firth_succeeded();

        assert_eq!(row.forced_firth, Some(true));
        assert_eq!(row.forced_firth_attempted, Some(true));
    }

    #[test]
    fn mark_forced_firth_failed_for_fisher_fallback_sets_failure_state() {
        let mut row = base_failure_row();
        row.forced_firth = None;
        row.forced_firth_attempted = None;

        row.mark_forced_firth_failed_for_fisher_fallback();

        assert_eq!(row.forced_firth, Some(false));
        assert_eq!(row.forced_firth_attempted, Some(true));
    }

    fn ag_alleles() -> Arc<VariantAlleles> {
        Arc::new(VariantAlleles::new(Arc::from("A"), Arc::from("G")))
    }

    /// A flipped row that has been finalized reports the stored alternate
    /// as the effect allele. The label agrees with the reoriented beta.
    #[test]
    fn finalized_flipped_row_reports_alt_as_effect_allele() {
        let mut row = base_success_row();
        row.genotype_recoded = Some(true);
        row.alleles = Some(ag_alleles());
        row.beta = Some(-0.31);

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert!(row.reoriented);
        assert_eq!(row.effect_allele(), Some("G"));
        assert_eq!(row.other_allele(), Some("A"));
        assert_eq!(
            row.effect_allele_orientation(),
            EffectAlleleOrientation::Alt
        );
    }

    /// Before finalize, a flipped row's beta is still minor-oriented. The
    /// label must agree with that beta rather than with the stored alt.
    #[test]
    fn unfinalized_flipped_row_labels_the_minor_allele() {
        let mut row = base_success_row();
        row.genotype_recoded = Some(true);
        row.reoriented = false;
        row.alleles = Some(ag_alleles());

        assert_eq!(row.effect_allele(), Some("A"));
        assert_eq!(row.other_allele(), Some("G"));
        assert_eq!(
            row.effect_allele_orientation(),
            EffectAlleleOrientation::Ref
        );
    }

    /// A legacy shard and the metadata-free path carry no labels. The
    /// columns stay null; the id is not parsed.
    #[test]
    fn row_without_alleles_reports_null() {
        let mut row = base_success_row();
        row.variant_phenotype_pair.variant_id = "chr1:1:A:G".to_string();
        row.alleles = None;

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert_eq!(row.effect_allele(), None);
        assert_eq!(row.other_allele(), None);
    }

    #[test]
    fn mark_forced_firth_methods_are_idempotent() {
        let mut succeeded_once = base_failure_row();
        succeeded_once.mark_forced_firth_succeeded();
        let mut succeeded_twice = succeeded_once.clone();
        succeeded_twice.mark_forced_firth_succeeded();
        assert_eq!(succeeded_once.forced_firth, succeeded_twice.forced_firth);
        assert_eq!(
            succeeded_once.forced_firth_attempted,
            succeeded_twice.forced_firth_attempted
        );

        let mut failed_once = base_failure_row();
        failed_once.mark_forced_firth_failed_for_fisher_fallback();
        let mut failed_twice = failed_once.clone();
        failed_twice.mark_forced_firth_failed_for_fisher_fallback();
        assert_eq!(failed_once.forced_firth, failed_twice.forced_firth);
        assert_eq!(
            failed_once.forced_firth_attempted,
            failed_twice.forced_firth_attempted
        );
    }

    #[test]
    fn mark_forced_firth_methods_do_not_touch_other_fields() {
        let baseline = base_failure_row();

        let mut succeeded = baseline.clone();
        succeeded.mark_forced_firth_succeeded();
        assert_eq!(succeeded.sample_set_id, baseline.sample_set_id);
        assert!(succeeded.p_value.is_nan());
        assert_eq!(succeeded.score_p_value, baseline.score_p_value);
        assert_eq!(succeeded.error_details, baseline.error_details);
        assert_eq!(succeeded.regression_type, baseline.regression_type);

        let mut failed = baseline.clone();
        failed.mark_forced_firth_failed_for_fisher_fallback();
        assert_eq!(failed.sample_set_id, baseline.sample_set_id);
        assert!(failed.p_value.is_nan());
        assert_eq!(failed.score_p_value, baseline.score_p_value);
        assert_eq!(failed.error_details, baseline.error_details);
        assert_eq!(failed.regression_type, baseline.regression_type);
    }

    #[test]
    fn mark_forced_firth_methods_are_the_only_lockstep_write_path() {
        // Sanity contract: succeeded -> failed -> succeeded round-trip
        // produces consistent two-field state at each step. This guards
        // against any future code path attempting to mutate one field
        // without the other (compile would still allow it, but this test
        // checks that the methods themselves keep the pair in lockstep).
        let mut row = base_failure_row();

        row.mark_forced_firth_succeeded();
        assert_eq!(
            (row.forced_firth, row.forced_firth_attempted),
            (Some(true), Some(true))
        );

        row.mark_forced_firth_failed_for_fisher_fallback();
        assert_eq!(
            (row.forced_firth, row.forced_firth_attempted),
            (Some(false), Some(true))
        );

        row.mark_forced_firth_succeeded();
        assert_eq!(
            (row.forced_firth, row.forced_firth_attempted),
            (Some(true), Some(true))
        );
    }

    // --- ALT re-orientation (genotype_recoded / reorient_to_alt) ---------

    /// GUARDS the make-or-break placement: `reorient_to_alt` must run BEFORE
    /// the `p_value.is_finite()` early return in `finalize_with_fisher_fallback`.
    /// A finite-p success row with no Fisher fallback takes the early-return
    /// path; if reorientation were placed after it, this row would NOT be
    /// re-oriented. Every other reorientation test below exercises the
    /// Fisher-promotion path, so this is the only test that catches a
    /// mis-placed call.
    #[test]
    fn finalize_reorients_finite_p_success_row_without_fisher() {
        let mut row = base_success_row();
        row.fe_p_value = None; // no Fisher fallback available
        row.genotype_recoded = Some(true);
        assert!(row.p_value.is_finite());

        let before = row.clone();
        row.finalize_with_fisher_fallback(FisherHeadline::default());

        // Betas negated.
        assert_eq!(row.beta, before.beta.map(|b| -b));
        assert_eq!(row.score_beta, before.score_beta.map(|b| -b));
        assert_eq!(row.firth_beta, before.firth_beta.map(|b| -b));
        // Regression ORs inverted.
        assert_eq!(
            row.firth_odds_ratio,
            before.firth_odds_ratio.map(|o| 1.0 / o)
        );
        // Contingency cells swapped, so the ALT frequency is the complement.
        let before_aaf = before.table.allele_frequencies().overall.expect("defined");
        let after_aaf = row.table.allele_frequencies().overall.expect("defined");
        assert!(
            (after_aaf - (1.0 - before_aaf)).abs() < 1e-15,
            "got {after_aaf}"
        );
        assert_eq!(row.table.n_alt_cases, before.table.n_ref_cases);
        assert_eq!(row.table.n_ref_cases, before.table.n_alt_cases);
        assert_eq!(row.table.n_alt_alleles, before.table.n_ref_alleles);
        assert_eq!(row.table.n_ref_alleles, before.table.n_alt_alleles);
        // p-value untouched.
        assert_eq!(row.p_value, before.p_value);
        assert!(row.reoriented);
    }

    fn row_of(regression_type: RegressionType) -> AssociationResult {
        let mut row = base_success_row();
        row.regression_type = regression_type;
        row.p_value = 1e-8;
        row.chi_square = Some(32.0);
        row.error_kind = None;
        row.error_details = None;
        row
    }

    /// Score, Firth, Linear and SPA are non-null in both columns and derive
    /// neg_log10 from the chi-square; an SPA row without one falls back to p.
    /// Fisher is null chi-square with a finite neg_log10, including p == 0. A
    /// NaN row is null in both. p == 1 is +0.0. A score row whose p floored at
    /// 1e-308 still reports the chi-square tail, not 308.
    #[test]
    fn neg_log10_p_value_null_rules_per_regression_type() {
        for regression_type in [
            RegressionType::ScoreTest,
            RegressionType::FirthRegression,
            RegressionType::LinearRegression,
            RegressionType::SPA,
        ] {
            let row = row_of(regression_type.clone());
            assert!(row.chi_square.is_some(), "{regression_type:?}");
            let log10 = row.neg_log10_p_value().expect("chi-backed row");
            let expected = empiroar_regression::neg_log10_chi2_1df_sf(32.0);
            assert!(
                (log10 - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                "{regression_type:?}: {log10} vs {expected}"
            );
        }

        let mut spa = row_of(RegressionType::SPA);
        spa.p_value = 1e-6;
        spa.chi_square = None;
        let spa_log = spa.neg_log10_p_value().expect("spa without chi-square");
        assert_eq!(spa_log.to_bits(), (-(1e-6_f64).log10()).to_bits());

        let mut fisher = row_of(RegressionType::FisherExact);
        fisher.chi_square = None;
        fisher.p_value = 0.04;
        fisher.table.n_alt_cases = 5;
        fisher.table.n_alt_controls = 10;
        fisher.table.n_ref_cases = 8;
        fisher.table.n_ref_controls = 12;
        let fisher_log = fisher.neg_log10_p_value().expect("fisher");
        assert_eq!(fisher_log.to_bits(), (-0.04_f64.log10()).to_bits());

        let mut underflowed = fisher.clone();
        underflowed.p_value = 0.0;
        underflowed.table.n_alt_cases = 500;
        underflowed.table.n_alt_controls = 19_500;
        underflowed.table.n_ref_cases = 0;
        underflowed.table.n_ref_controls = 400_000;
        let rescued = underflowed.neg_log10_p_value().expect("underflowed fisher");
        let expected = 663.7123498248532;
        assert!((rescued - expected).abs() / expected <= 1e-10);

        let mut certain = fisher.clone();
        certain.p_value = 1.0;
        let zero = certain.neg_log10_p_value().expect("p = 1");
        assert_eq!(zero.to_bits(), 0.0_f64.to_bits());

        let mut failed = row_of(RegressionType::FirthRegression);
        failed.p_value = f64::NAN;
        failed.chi_square = None;
        assert_eq!(failed.neg_log10_p_value(), None);

        let mut extreme = row_of(RegressionType::ScoreTest);
        extreme.chi_square = Some(2000.0);
        extreme.p_value = 1e-308;
        let extreme_log = extreme.neg_log10_p_value().expect("extreme score");
        assert!((extreme_log - 436.043273716073).abs() / 436.043273716073 <= 1e-13);
        assert!(extreme_log > 400.0, "must not collapse to -log10(1e-308)");

        // A kind that describes the terminal test nulls the emitted headline,
        // so -log10 must not remain a rankable signal. A kind that describes
        // a different method leaves the terminal test's -log10 in place.
        let mut score_caveat = row_of(RegressionType::ScoreTest);
        score_caveat.error_kind = Some(GwasErrorKind::SpaCorrectionFailed);
        assert!(score_caveat.neg_log10_p_value().is_some());

        let mut firth_unavailable = row_of(RegressionType::ScoreTest);
        firth_unavailable.error_kind = Some(GwasErrorKind::FirthNullModelUnavailable);
        assert_eq!(firth_unavailable.neg_log10_p_value(), None);

        let mut firth_failed = row_of(RegressionType::FirthRegression);
        firth_failed.error_kind = Some(GwasErrorKind::FirthNonConvergence);
        assert!(firth_failed.chi_square.is_some());
        assert_eq!(firth_failed.neg_log10_p_value(), None);

        let mut linear_failed = row_of(RegressionType::LinearRegression);
        linear_failed.p_value = f64::NAN;
        linear_failed.error_kind = Some(GwasErrorKind::FirthNullModelUnavailable);
        assert_eq!(linear_failed.neg_log10_p_value(), None);

        let mut spa_caveat = spa.clone();
        spa_caveat.error_kind = Some(GwasErrorKind::SpaCorrectionFailed);
        assert!(spa_caveat.neg_log10_p_value().is_some());

        let mut fisher_salvage = fisher.clone();
        fisher_salvage.error_kind = Some(GwasErrorKind::ScoreComputation);
        assert!(fisher_salvage.p_value.is_finite());
        assert_eq!(fisher_salvage.neg_log10_p_value(), None);

        let mut fisher_primary = fisher.clone();
        fisher_primary.error_kind =
            Some(GwasErrorKind::FisherFallbackInsufficientSamplesForRegression);
        assert!(fisher_primary.neg_log10_p_value().is_some());

        let mut underflowed_salvage = underflowed.clone();
        underflowed_salvage.error_kind = Some(GwasErrorKind::ScoreComputation);
        assert_eq!(underflowed_salvage.neg_log10_p_value(), None);
    }

    #[test]
    fn reorient_negates_betas_inverts_ors_and_swaps_cells() {
        let mut row = base_success_row();
        row.fe_p_value = None;
        row.genotype_recoded = Some(true);
        row.score_odds_ratio = Some(2.0_f32);
        row.firth_odds_ratio = Some(4.0_f32);

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert_eq!(row.score_odds_ratio, Some(0.5_f32));
        assert_eq!(row.firth_odds_ratio, Some(0.25_f32));
        // contingency_odds_ratio recomputed from the swapped cells, and equals
        // odds_ratio() on the (now swapped) table — NOT an f32 inversion.
        assert_eq!(row.contingency_odds_ratio, row.table.odds_ratio());
    }

    fn score_scale_row() -> AssociationResult {
        let mut row = base_success_row();
        row.regression_type = RegressionType::ScoreTest;
        row.firth_p_value = None;
        row.firth_beta = None;
        row.firth_odds_ratio = None;
        row.fe_p_value = None;
        row.score_odds_ratio = Some(0.3_f64.exp() as f32);
        row.beta = row.score_beta;
        row
    }

    fn spa_success_row() -> AssociationResult {
        let mut row = score_scale_row();
        row.regression_type = RegressionType::SPA;
        row.spa_p_value = Some(row.p_value);
        row.beta = Some(0.21_f32);
        row
    }

    fn pre_spa_rescale_odds_ratio(row: &AssociationResult) -> Option<f32> {
        row.firth_odds_ratio
            .or(row.score_odds_ratio)
            .or(row.contingency_odds_ratio)
    }

    fn assert_odds_ratio_is_exp_beta(row: &AssociationResult) {
        let expected = f64::from(row.beta.expect("headline beta")).exp();
        let odds_ratio = f64::from(row.odds_ratio().expect("odds ratio"));
        assert!(
            (odds_ratio - expected).abs() <= 1e-6 * expected,
            "odds_ratio {odds_ratio} vs exp(beta) {expected}"
        );
    }

    #[test]
    fn odds_ratio_on_spa_row_is_exp_of_headline_beta() {
        let row = spa_success_row();
        assert_ne!(row.beta, row.score_beta);
        assert_odds_ratio_is_exp_beta(&row);
        assert_ne!(row.odds_ratio(), row.score_odds_ratio);
        assert_eq!(row.score_odds_ratio, Some(0.3_f64.exp() as f32));
    }

    #[test]
    fn odds_ratio_off_spa_keeps_firth_then_score_then_contingency() {
        let below_gate = score_scale_row();

        let mut spa_failed = score_scale_row();
        spa_failed.error_kind = Some(GwasErrorKind::SpaCorrectionFailed);

        let mut spa_then_firth = base_success_row();
        spa_then_firth.spa_p_value = Some(1e-5);

        let mut fisher_after_score = base_failure_row();
        fisher_after_score.fe_p_value = Some(0.01);
        fisher_after_score.finalize_with_fisher_fallback(FisherHeadline::default());

        let mut fisher_only = fisher_after_score.clone();
        fisher_only.score_odds_ratio = None;

        for row in [&below_gate, &spa_failed, &spa_then_firth] {
            assert_ne!(row.regression_type, RegressionType::SPA);
            assert_eq!(
                row.odds_ratio(),
                pre_spa_rescale_odds_ratio(row),
                "{:?} / {:?}",
                row.regression_type,
                row.error_kind
            );
        }
        assert_eq!(below_gate.odds_ratio(), below_gate.score_odds_ratio);
        assert_eq!(spa_then_firth.odds_ratio(), Some(1.36_f32));
        assert_eq!(
            fisher_after_score.regression_type,
            RegressionType::FisherExact
        );
        assert_eq!(
            fisher_after_score.odds_ratio(),
            fisher_after_score.contingency_odds_ratio
        );
        assert_ne!(
            fisher_after_score.odds_ratio(),
            fisher_after_score.score_odds_ratio
        );
        assert_eq!(fisher_only.odds_ratio(), fisher_only.contingency_odds_ratio);
    }

    #[test]
    fn reoriented_spa_row_keeps_odds_ratio_equal_to_exp_beta() {
        let mut row = spa_success_row();
        row.genotype_recoded = Some(true);
        let minor_oriented = f64::from(row.odds_ratio().expect("minor-oriented OR"));

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        assert!(row.reoriented);
        assert_eq!(row.regression_type, RegressionType::SPA);
        assert_eq!(row.beta, Some(-0.21_f32));
        assert_odds_ratio_is_exp_beta(&row);
        let alt_oriented = f64::from(row.odds_ratio().expect("ALT-oriented OR"));
        assert!((alt_oriented * minor_oriented - 1.0).abs() <= 1e-6);
        assert_ne!(row.odds_ratio(), row.score_odds_ratio);
    }

    #[test]
    fn reorient_or_saturation_round_trips_zero_and_infinity() {
        // 0.0 -> INFINITY
        let mut zero = base_success_row();
        zero.fe_p_value = None;
        zero.genotype_recoded = Some(true);
        zero.score_odds_ratio = Some(0.0_f32);
        zero.finalize_with_fisher_fallback(FisherHeadline::default());
        assert_eq!(zero.score_odds_ratio, Some(f32::INFINITY));

        // INFINITY -> 0.0
        let mut inf = base_success_row();
        inf.fe_p_value = None;
        inf.genotype_recoded = Some(true);
        inf.score_odds_ratio = Some(f32::INFINITY);
        inf.finalize_with_fisher_fallback(FisherHeadline::default());
        assert_eq!(inf.score_odds_ratio, Some(0.0_f32));
    }

    #[test]
    fn reorient_backfilled_beta_is_ln_of_alt_oriented_contingency_or() {
        // Fisher-promoted row: beta is backfilled from contingency_odds_ratio,
        // which reorient recomputes from the swapped cells FIRST. The backfill
        // must therefore read the ALT-oriented OR.
        let mut row = base_failure_row();
        row.fe_p_value = Some(0.01);
        row.beta = None;
        row.genotype_recoded = Some(true);

        row.finalize_with_fisher_fallback(FisherHeadline::default());

        let alt_or = row.table.odds_ratio().expect("contingency OR present");
        assert_eq!(row.beta, Some((alt_or as f64).ln() as f32));
        assert_eq!(row.regression_type, RegressionType::FisherExact);
    }

    #[test]
    fn reorient_is_idempotent_across_repeated_finalize() {
        let mut once = base_success_row();
        once.fe_p_value = None;
        once.genotype_recoded = Some(true);
        once.finalize_with_fisher_fallback(FisherHeadline::default());

        let mut twice = once.clone();
        twice.finalize_with_fisher_fallback(FisherHeadline::default());

        assert_eq!(once.beta, twice.beta);
        assert_eq!(once.score_beta, twice.score_beta);
        assert_eq!(once.firth_beta, twice.firth_beta);
        assert_eq!(once.score_odds_ratio, twice.score_odds_ratio);
        assert_eq!(once.firth_odds_ratio, twice.firth_odds_ratio);
        assert_eq!(once.contingency_odds_ratio, twice.contingency_odds_ratio);
        assert_eq!(once.table.n_alt_cases, twice.table.n_alt_cases);
        assert_eq!(once.table.n_ref_cases, twice.table.n_ref_cases);
        assert_eq!(once.table.n_alt_alleles, twice.table.n_alt_alleles);
        assert!(once.reoriented && twice.reoriented);
    }

    #[test]
    fn reorient_is_noop_when_not_flipped() {
        for flag in [None, Some(false)] {
            let mut row = base_success_row();
            row.fe_p_value = None;
            row.genotype_recoded = flag;
            let before = row.clone();

            row.finalize_with_fisher_fallback(FisherHeadline::default());

            assert_eq!(row.beta, before.beta);
            assert_eq!(row.score_odds_ratio, before.score_odds_ratio);
            assert_eq!(row.firth_odds_ratio, before.firth_odds_ratio);
            assert_eq!(row.table.n_alt_cases, before.table.n_alt_cases);
            assert_eq!(row.table.n_ref_cases, before.table.n_ref_cases);
            assert_eq!(row.table.n_alt_alleles, before.table.n_alt_alleles);
            assert!(
                !row.reoriented,
                "unflipped rows must not be marked reoriented"
            );
        }
    }

    #[test]
    fn reorient_does_not_change_fisher_p_value() {
        // Fisher p-value is swap-invariant: only sign/OR/cells change.
        let mut flipped = base_failure_row();
        flipped.fe_p_value = Some(0.0123);
        flipped.genotype_recoded = Some(true);
        flipped.finalize_with_fisher_fallback(FisherHeadline::default());

        let mut unflipped = base_failure_row();
        unflipped.fe_p_value = Some(0.0123);
        unflipped.genotype_recoded = Some(false);
        unflipped.finalize_with_fisher_fallback(FisherHeadline::default());

        assert_eq!(flipped.p_value, unflipped.p_value);
        assert_eq!(flipped.fe_p_value, unflipped.fe_p_value);
    }
}
