//! GWAS error taxonomy, row-level errors, and ledger aliases.
//!
//! Stable kinds, structured payloads, and the typed row error live here.
//! Ledger aliases are parameterized on the work-unit type defined here.

use std::sync::Arc;

use super::RegressionType;

/// Stable error kinds for GWAS, spanning per-row test exceptions, scope-level
/// failures, and informational diagnostics.
///
/// Implements [`empiroar_runtime::run_errors::ErrorKind`] so the GWAS ledger and summary
/// reuse the shared `empiroar_runtime::run_errors` machinery. `disposition()` is the
/// single source of truth for whether a kind produces a row (Exception),
/// suppresses one (Failure), or is purely informational (Diagnostic).
///
/// # Truth table
///
/// | Kind                                               | Disposition | regression_type at row | row.p_value finite? | brief                                                   |
/// |----------------------------------------------------|-------------|------------------------|---------------------|---------------------------------------------------------|
/// | FirthProcessorUnavailable                          | Exception   | FirthRegression -> Fisher (fe finite, inside ceilings) | depends on Fisher promotion | misconfig: enable_firth_fallback w/o Firth backend       |
/// | FirthMissingOffsets                                | Exception   | FirthRegression -> Fisher (inside ceilings) | depends             | no Firth null fit for the pair, or its key holds a standard fit |
/// | FirthOffsetPreparation                             | Exception   | FirthRegression -> Fisher (inside ceilings) | depends             | a projection sample has no finite Firth offset           |
/// | FirthFit                                           | Exception   | FirthRegression -> Fisher (inside ceilings) | depends             | Firth optimizer error mid-iteration                      |
/// | FirthNonConvergence                                | Exception   | FirthRegression -> Fisher (inside ceilings) | depends             | Firth iter cap reached                                   |
/// | FirthReprocess                                     | Exception   | FirthRegression -> Fisher (inside ceilings) | depends             | cross-ancestry forced-Firth reprocess failed             |
/// | ScoreInsufficientInformation                       | Exception   | ScoreTest (-> Fisher: Always, inside ceilings) | NaN unless promoted | |V| < 1e-10                                              |
/// | ScoreComputation                                   | Exception   | FisherExact                              | null (fe kept)      | score numerical error; always relabelled FisherExact, independent of the ceilings; written headline is null |
/// | FisherFallbackInsufficientSamplesForRegression     | Exception   | FisherExact                              | finite              | valid_count < 10                                         |
/// | FisherFallbackNoNullModelAvailable                 | Exception   | FisherExact                              | null (fe kept)      | Always-mode null-miss FisherOnly bundle                  |
/// | FirthNullModelUnavailable                          | Exception   | ScoreTest / SPA                          | null (score kept)   | Firth needed, but its per-triplet null fit failed        |
/// | FirthNullModelPrecomputeFailed                     | Failure     | n/a                                      | n/a                 | Firth-augmented null fit errored at precompute           |
/// | LocoSkip                                           | Failure     | n/a                                      | n/a                 | LOCO offsets missing for triplet                         |
/// | MissingPhenotypeInput                              | Failure     | n/a                                      | n/a                 | phenotype absent from input, or no sample has a value    |
/// | MissingPrecomputedNullModel                        | Failure     | n/a                                      | n/a                 | block setup couldn't get null fit                        |
/// | EmptyAncestryIntersection                          | Failure     | n/a                                      | n/a                 | sample filter \cap ancestry empty                        |
/// | StandardNullModelFitFailed                         | Failure     | n/a                                      | n/a                 | standard null fit errored at precompute                  |
/// | CovariatePreflightSkipped                          | Failure     | n/a                                      | n/a                 | preflight classified design unfittable; pair skipped     |
/// | FisherFallbackDegenerateNullModel                  | Exception   | FisherExact                              | null (fe kept)      | Always-mode FisherOnly bundle for an unusable null fit   |
/// | DegenerateNullModel                                | Failure     | n/a                                      | n/a                 | one class absent, or standard null fit unusable          |
/// | VariantQcDroppedAllInBlock                         | Failure     | n/a                                      | n/a                 | QC excluded every variant in the block                   |
/// | NoResultsEmitted                                   | Failure     | n/a                                      | n/a                 | drain-time synthesis for unmarked planned scopes         |
/// | PartialLocoCoverage                                | Diagnostic  | rows DO exist                            | finite (rows)       | LOCO trimmed cohort; rows survive                        |
/// | InsufficientCases                                  | Diagnostic  | n/a                                      | n/a                 | analyzed binary case count below the case-count gate     |
/// | QuantitativeSampleFloor                            | Diagnostic  | n/a                                      | n/a                 | quantitative complete samples below `--min-qt-samples`   |
/// | RegressionSkippedLowSampleBound                    | Exception   | FisherExact                              | finite              | required SPA or Firth correction was not attempted; Fisher is the terminal test |
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GwasErrorKind {
    FirthProcessorUnavailable,
    FirthMissingOffsets,
    FirthOffsetPreparation,
    FirthFit,
    FirthNonConvergence,
    FirthReprocess,
    ScoreInsufficientInformation,
    ScoreComputation,
    SpaCorrectionFailed,
    FisherFallbackInsufficientSamplesForRegression,
    FisherFallbackNoNullModelAvailable,
    /// Per-row stamp on a Fisher-only row of work whose standard null fit was
    /// unusable (`DegenerateNullModel` at precompute) under
    /// `--always-fisher-exact`. The Fisher p-value is kept in `fe_p_value`; the
    /// headline is null.
    FisherFallbackDegenerateNullModel,
    /// Per-row stamp on a score or SPA row whose p-value was below the Firth
    /// threshold when the per-triplet Firth null precompute had already
    /// failed. The headline is null; `score_p_value` keeps the number.
    FirthNullModelUnavailable,
    /// Triplet-level cause: Firth-augmented null fit errored at
    /// precompute time.
    FirthNullModelPrecomputeFailed,
    LocoSkip,
    MissingPhenotypeInput,
    EmptyAncestryIntersection,
    VariantQcDroppedAllInBlock,
    GenotypeCodingMismatch,
    MissingPrecomputedNullModel,
    StandardNullModelFitFailed,
    /// The covariate preflight phase classified this `(sample_set, phenotype
    /// [, chromosome])` covariate-only design as unfittable (separation / rank
    /// deficiency / inadequate samples) and skipped it before precompute, so it
    /// never produced a `StandardNullModelFitFailed` record.
    CovariatePreflightSkipped,
    /// A binary `(sample_set, phenotype)` pair has no logistic null model a
    /// score test can use, and is never score-tested. Either it has no cases
    /// or no controls among the samples its null model would be fit on
    /// (declined before any fit, since Fisher has nothing to compare either),
    /// or its standard null fit collapsed or kept almost no information
    /// (Firth is not fit; under `--always-fisher-exact` its rows are Fisher
    /// only and tagged `FisherFallbackDegenerateNullModel`).
    DegenerateNullModel,
    PartialLocoCoverage,
    NoResultsEmitted,
    /// Binary phenotype skipped before the null-model fit because its
    /// analyzed case count was below the case-count gate. Diagnostic: the
    /// run succeeded, and the pair writes no partition.
    InsufficientCases,
    /// Quantitative `(sample_set, phenotype)` pair skipped before
    /// residualization because its complete-sample count was below
    /// `--min-qt-samples`. Diagnostic: the run succeeded, and the pair
    /// writes no partition. A per-variant called-count miss writes no row
    /// and no ledger record.
    QuantitativeSampleFloor,
    /// A required SPA or Firth correction was not attempted because the row
    /// is within both `--fet-max-mac` and `--fet-max-emcc`. The terminal test is Fisher's
    /// exact, and this kind does not describe that test, so the Fisher
    /// headline stays rankable.
    RegressionSkippedLowSampleBound,
}

impl GwasErrorKind {
    /// Every kind in the taxonomy.
    ///
    /// Hand-maintained, so the kind tests pin it against an exhaustive match:
    /// adding a variant without listing it here fails to compile there rather
    /// than silently dropping the kind from the ledger checks.
    #[cfg(test)]
    const ALL: &[GwasErrorKind] = &[
        GwasErrorKind::FirthProcessorUnavailable,
        GwasErrorKind::FirthMissingOffsets,
        GwasErrorKind::FirthOffsetPreparation,
        GwasErrorKind::FirthFit,
        GwasErrorKind::FirthNonConvergence,
        GwasErrorKind::FirthReprocess,
        GwasErrorKind::ScoreInsufficientInformation,
        GwasErrorKind::ScoreComputation,
        GwasErrorKind::SpaCorrectionFailed,
        GwasErrorKind::FisherFallbackInsufficientSamplesForRegression,
        GwasErrorKind::FisherFallbackNoNullModelAvailable,
        GwasErrorKind::FisherFallbackDegenerateNullModel,
        GwasErrorKind::FirthNullModelUnavailable,
        GwasErrorKind::FirthNullModelPrecomputeFailed,
        GwasErrorKind::LocoSkip,
        GwasErrorKind::MissingPhenotypeInput,
        GwasErrorKind::EmptyAncestryIntersection,
        GwasErrorKind::VariantQcDroppedAllInBlock,
        GwasErrorKind::GenotypeCodingMismatch,
        GwasErrorKind::MissingPrecomputedNullModel,
        GwasErrorKind::StandardNullModelFitFailed,
        GwasErrorKind::CovariatePreflightSkipped,
        GwasErrorKind::DegenerateNullModel,
        GwasErrorKind::PartialLocoCoverage,
        GwasErrorKind::NoResultsEmitted,
        GwasErrorKind::InsufficientCases,
        GwasErrorKind::QuantitativeSampleFloor,
        GwasErrorKind::RegressionSkippedLowSampleBound,
    ];

    #[inline]
    pub fn stable_prefix(self) -> &'static str {
        match self {
            GwasErrorKind::FirthProcessorUnavailable => "Firth failed: processor unavailable",
            GwasErrorKind::FirthMissingOffsets => "Firth failed: missing offsets",
            GwasErrorKind::FirthOffsetPreparation => "Firth failed: offset preparation",
            GwasErrorKind::FirthFit => "Firth failed: fit",
            GwasErrorKind::FirthNonConvergence => "Firth failed: non-convergence",
            GwasErrorKind::FirthReprocess => "Firth failed: reprocess",
            GwasErrorKind::ScoreInsufficientInformation => "Score failed: insufficient information",
            GwasErrorKind::ScoreComputation => "Score failed: computation",
            GwasErrorKind::SpaCorrectionFailed => "SPA failed: correction",
            GwasErrorKind::FisherFallbackInsufficientSamplesForRegression => {
                "Fisher fallback: insufficient samples for regression"
            }
            GwasErrorKind::FisherFallbackNoNullModelAvailable => {
                "Fisher fallback: no null model available for phenotype-ancestry"
            }
            GwasErrorKind::FisherFallbackDegenerateNullModel => {
                "Fisher fallback: degenerate null model"
            }
            GwasErrorKind::FirthNullModelUnavailable => "Firth null model unavailable",
            GwasErrorKind::FirthNullModelPrecomputeFailed => "Firth null model precompute failed",
            GwasErrorKind::LocoSkip => "LOCO skip",
            GwasErrorKind::MissingPhenotypeInput => "Missing phenotype input",
            GwasErrorKind::EmptyAncestryIntersection => "Empty ancestry intersection",
            GwasErrorKind::VariantQcDroppedAllInBlock => "Variant QC dropped all variants in block",
            GwasErrorKind::GenotypeCodingMismatch => "Genotype coding mismatch",
            GwasErrorKind::MissingPrecomputedNullModel => "Missing precomputed null model",
            GwasErrorKind::StandardNullModelFitFailed => "Standard null model fit failed",
            GwasErrorKind::CovariatePreflightSkipped => "Covariate preflight skipped",
            GwasErrorKind::DegenerateNullModel => "Degenerate null model",
            GwasErrorKind::PartialLocoCoverage => "Partial LOCO coverage",
            GwasErrorKind::NoResultsEmitted => "No results emitted",
            GwasErrorKind::InsufficientCases => "Insufficient cases",
            GwasErrorKind::QuantitativeSampleFloor => "Quantitative sample floor",
            GwasErrorKind::RegressionSkippedLowSampleBound => {
                "Regression skipped: low sample bound"
            }
        }
    }

    /// True when this kind describes the test named by `terminal`, so the
    /// emitted headline must be null.
    ///
    /// Fisher promotion keeps the upstream regression kind and changes the
    /// terminal type to [`RegressionType::FisherExact`]. That Fisher number
    /// is a salvage of a failed regression, not the requested test. A
    /// Fisher-only row tagged `FisherFallbackDegenerateNullModel` is the same
    /// salvage: the regression could not run, and the Fisher p-value stays in
    /// `fe_p_value`.
    ///
    /// A Firth kind describes a row whose terminal type is still
    /// [`RegressionType::FirthRegression`]: the fit failed and was not
    /// restored to the pre-Firth test. The same kind on a restored
    /// `ScoreTest` or `SPA` row describes the abandoned fit, not the
    /// restored test, so the restored headline stays.
    ///
    /// `FirthNullModelUnavailable` is stamped only on a score or SPA row whose
    /// p-value fell below the Firth threshold, so the row needed Firth and
    /// could not get it. That score p-value is kept in `score_p_value`, not
    /// emitted as the headline.
    ///
    /// Every other kind records why a correction or a regression was not
    /// the terminal test. The terminal test's own p-value stays the headline.
    #[inline]
    pub fn describes_terminal_test(self, terminal: &RegressionType) -> bool {
        match self {
            Self::FirthNullModelUnavailable => {
                matches!(terminal, RegressionType::ScoreTest | RegressionType::SPA)
            }
            Self::ScoreComputation
            | Self::ScoreInsufficientInformation
            | Self::FisherFallbackNoNullModelAvailable
            | Self::FisherFallbackDegenerateNullModel
            | Self::FirthProcessorUnavailable
            | Self::FirthMissingOffsets
            | Self::FirthOffsetPreparation
            | Self::FirthFit
            | Self::FirthNonConvergence
            | Self::FirthReprocess
                if terminal == &RegressionType::FisherExact =>
            {
                true
            }
            Self::FirthProcessorUnavailable
            | Self::FirthMissingOffsets
            | Self::FirthOffsetPreparation
            | Self::FirthFit
            | Self::FirthNonConvergence
            | Self::FirthReprocess
                if terminal == &RegressionType::FirthRegression =>
            {
                true
            }
            _ => false,
        }
    }

    /// Stable serialization name (snake_case). The single source of
    /// truth for the JSON `kind` string and for the row's `error_kind`
    /// column.
    #[inline]
    pub fn serde_name(self) -> &'static str {
        match self {
            GwasErrorKind::FirthProcessorUnavailable => "firth_processor_unavailable",
            GwasErrorKind::FirthMissingOffsets => "firth_missing_offsets",
            GwasErrorKind::FirthOffsetPreparation => "firth_offset_preparation",
            GwasErrorKind::FirthFit => "firth_fit",
            GwasErrorKind::FirthNonConvergence => "firth_non_convergence",
            GwasErrorKind::FirthReprocess => "firth_reprocess",
            GwasErrorKind::ScoreInsufficientInformation => "score_insufficient_information",
            GwasErrorKind::ScoreComputation => "score_computation",
            GwasErrorKind::SpaCorrectionFailed => "spa_correction_failed",
            GwasErrorKind::FisherFallbackInsufficientSamplesForRegression => {
                "fisher_fallback_insufficient_samples_for_regression"
            }
            GwasErrorKind::FisherFallbackNoNullModelAvailable => {
                "fisher_fallback_no_null_model_available"
            }
            GwasErrorKind::FisherFallbackDegenerateNullModel => {
                "fisher_fallback_degenerate_null_model"
            }
            GwasErrorKind::FirthNullModelUnavailable => "firth_null_model_unavailable",
            GwasErrorKind::FirthNullModelPrecomputeFailed => "firth_null_model_precompute_failed",
            GwasErrorKind::LocoSkip => "loco_skip",
            GwasErrorKind::MissingPhenotypeInput => "missing_phenotype_input",
            GwasErrorKind::EmptyAncestryIntersection => "empty_ancestry_intersection",
            GwasErrorKind::VariantQcDroppedAllInBlock => "variant_qc_dropped_all_in_block",
            GwasErrorKind::GenotypeCodingMismatch => "genotype_coding_mismatch",
            GwasErrorKind::MissingPrecomputedNullModel => "missing_precomputed_null_model",
            GwasErrorKind::StandardNullModelFitFailed => "standard_null_model_fit_failed",
            GwasErrorKind::CovariatePreflightSkipped => "covariate_preflight_skipped",
            GwasErrorKind::DegenerateNullModel => "degenerate_null_model",
            GwasErrorKind::PartialLocoCoverage => "partial_loco_coverage",
            GwasErrorKind::NoResultsEmitted => "no_results_emitted",
            GwasErrorKind::InsufficientCases => "insufficient_cases",
            GwasErrorKind::QuantitativeSampleFloor => "quantitative_sample_floor",
            GwasErrorKind::RegressionSkippedLowSampleBound => "regression_skipped_low_sample_bound",
        }
    }

    /// Inverse of [`Self::serde_name`]. Used by `Deserialize`.
    pub fn from_serde_name(s: &str) -> Option<Self> {
        Some(match s {
            "firth_processor_unavailable" => Self::FirthProcessorUnavailable,
            "firth_missing_offsets" => Self::FirthMissingOffsets,
            "firth_offset_preparation" => Self::FirthOffsetPreparation,
            "firth_fit" => Self::FirthFit,
            "firth_non_convergence" => Self::FirthNonConvergence,
            "firth_reprocess" => Self::FirthReprocess,
            "score_insufficient_information" => Self::ScoreInsufficientInformation,
            "score_computation" => Self::ScoreComputation,
            "spa_correction_failed" => Self::SpaCorrectionFailed,
            "fisher_fallback_insufficient_samples_for_regression" => {
                Self::FisherFallbackInsufficientSamplesForRegression
            }
            "fisher_fallback_no_null_model_available" => Self::FisherFallbackNoNullModelAvailable,
            "fisher_fallback_degenerate_null_model" => Self::FisherFallbackDegenerateNullModel,
            "firth_null_model_unavailable" => Self::FirthNullModelUnavailable,
            "firth_null_model_precompute_failed" => Self::FirthNullModelPrecomputeFailed,
            "loco_skip" => Self::LocoSkip,
            "missing_phenotype_input" => Self::MissingPhenotypeInput,
            "empty_ancestry_intersection" => Self::EmptyAncestryIntersection,
            "variant_qc_dropped_all_in_block" => Self::VariantQcDroppedAllInBlock,
            "genotype_coding_mismatch" => Self::GenotypeCodingMismatch,
            "missing_precomputed_null_model" => Self::MissingPrecomputedNullModel,
            "standard_null_model_fit_failed" => Self::StandardNullModelFitFailed,
            "covariate_preflight_skipped" => Self::CovariatePreflightSkipped,
            "degenerate_null_model" => Self::DegenerateNullModel,
            "partial_loco_coverage" => Self::PartialLocoCoverage,
            "no_results_emitted" => Self::NoResultsEmitted,
            "insufficient_cases" => Self::InsufficientCases,
            "quantitative_sample_floor" => Self::QuantitativeSampleFloor,
            "regression_skipped_low_sample_bound" => Self::RegressionSkippedLowSampleBound,
            _ => return None,
        })
    }

    /// `true` iff this kind's [`Disposition`](empiroar_runtime::run_errors::Disposition) is
    /// `Exception`. Convenience for callers that want to gate on row-emitting kinds
    /// without bringing the trait in scope.
    #[inline]
    pub fn is_exception(self) -> bool {
        matches!(
            <Self as empiroar_runtime::run_errors::ErrorKind>::disposition(self),
            empiroar_runtime::run_errors::Disposition::Exception
        )
    }
}

impl empiroar_runtime::run_errors::ErrorKind for GwasErrorKind {
    fn disposition(self) -> empiroar_runtime::run_errors::Disposition {
        use empiroar_runtime::run_errors::Disposition;
        match self {
            GwasErrorKind::FirthProcessorUnavailable
            | GwasErrorKind::FirthMissingOffsets
            | GwasErrorKind::FirthOffsetPreparation
            | GwasErrorKind::FirthFit
            | GwasErrorKind::FirthNonConvergence
            | GwasErrorKind::FirthReprocess
            | GwasErrorKind::ScoreInsufficientInformation
            | GwasErrorKind::ScoreComputation
            | GwasErrorKind::SpaCorrectionFailed
            | GwasErrorKind::FisherFallbackInsufficientSamplesForRegression
            | GwasErrorKind::FisherFallbackNoNullModelAvailable
            | GwasErrorKind::FisherFallbackDegenerateNullModel
            | GwasErrorKind::FirthNullModelUnavailable => Disposition::Exception,
            GwasErrorKind::FirthNullModelPrecomputeFailed
            | GwasErrorKind::LocoSkip
            | GwasErrorKind::MissingPhenotypeInput
            | GwasErrorKind::EmptyAncestryIntersection
            | GwasErrorKind::VariantQcDroppedAllInBlock
            | GwasErrorKind::GenotypeCodingMismatch
            | GwasErrorKind::MissingPrecomputedNullModel
            | GwasErrorKind::StandardNullModelFitFailed
            | GwasErrorKind::CovariatePreflightSkipped
            | GwasErrorKind::DegenerateNullModel
            | GwasErrorKind::NoResultsEmitted => Disposition::Failure,
            GwasErrorKind::PartialLocoCoverage
            | GwasErrorKind::InsufficientCases
            | GwasErrorKind::QuantitativeSampleFloor => Disposition::Diagnostic,
            // The Fisher headline is the terminal test. The kind records why
            // the correction was not attempted, so the row is an exception
            // (it is emitted) and the headline stays rankable.
            GwasErrorKind::RegressionSkippedLowSampleBound => Disposition::Exception,
        }
    }

    fn serde_name(self) -> &'static str {
        Self::serde_name(self)
    }

    fn stable_prefix(self) -> &'static str {
        Self::stable_prefix(self)
    }
}

impl serde::Serialize for GwasErrorKind {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(GwasErrorKind::serde_name(*self))
    }
}

impl<'de> serde::Deserialize<'de> for GwasErrorKind {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = <&str>::deserialize(deserializer)?;
        Self::from_serde_name(s)
            .ok_or_else(|| serde::de::Error::custom(format!("unknown GwasErrorKind variant: {s}")))
    }
}

/// Operation-specific structured payload attached to certain error
/// records. Used as the `P` parameter of the generic
/// [`empiroar_runtime::run_errors::ErrorRecord`].
///
/// `Flat` is the default and is skipped from the JSON wire shape.
/// `LocoCoverage` is the structured payload attached to
/// [`GwasErrorKind::PartialLocoCoverage`] diagnostic records.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "payload_kind", rename_all = "snake_case")]
pub enum GwasErrorPayload {
    #[default]
    Flat,
    LocoCoverage(LocoCoverageNumerics),
    GenotypeCodingMismatch(empiroar_core::genotype_orientation::VariantCodingMismatch),
    /// Carried by `insufficient_cases` diagnostic records.
    ///
    /// `threshold` and `threshold_source` stay the case threshold so an
    /// older reader of a case skip still finds them. Both are absent when
    /// the case side did not fire. `gate` names the side that fired and is
    /// absent on a case-only record written before the control gate existed.
    CaseCountGate {
        n_cases: u32,
        n_controls: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        threshold: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        threshold_source: Option<empiroar_core::phenotype::ThresholdSource>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gate: Option<empiroar_core::phenotype::BinaryCountGateSide>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_control_count: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min_control_count_source: Option<empiroar_core::phenotype::ThresholdSource>,
    },
    /// Carried by `quantitative_sample_floor` diagnostic records.
    QuantitativeSampleFloor {
        n_complete: u32,
        min_qt_samples: u32,
    },
    /// Carried by `loco_skip` failure records.
    LocoSkip {
        cause: LocoSkipCause,
    },
}

/// Why a `(sample set, phenotype)` pair has no usable LOCO offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocoSkipCause {
    /// The set lists offsets for other pairs, but not this phenotype on
    /// every required chromosome.
    PartitionAbsent,
    /// Nothing under the set's search path matched any requested pair, or
    /// the set has no LOCO root.
    SearchPathEmpty,
    /// A partition exists on every required chromosome, but on at least one
    /// none of the set's samples appears in it: the offsets are keyed on
    /// other sample ids.
    NoSampleOverlap,
    /// Every partition exists, but too few of the set's samples have a
    /// finite offset (`--min-qt-samples`).
    BelowMinSamples,
}

impl LocoSkipCause {
    /// A missing offset (absent partition, empty search path, or no sample
    /// overlap), as opposed to a sparse partition.
    pub fn is_missing_offset(self) -> bool {
        !matches!(self, Self::BelowMinSamples)
    }
}

/// Typed error attached at the row emission site. Carries a
/// [`GwasErrorKind`] plus an optional free-form `detail` that becomes
/// the parenthesised tail of the row's `error_details` display string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GwasError {
    kind: GwasErrorKind,
    detail: Option<String>,
}

impl GwasError {
    #[inline]
    pub fn new(kind: GwasErrorKind, detail: Option<String>) -> Self {
        Self { kind, detail }
    }

    #[inline]
    pub fn from_kind(kind: GwasErrorKind) -> Self {
        Self { kind, detail: None }
    }

    #[inline]
    pub fn with_detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = Some(detail.into());
        self
    }

    /// Typed kind. Paired with [`Self::to_error_details`] at every
    /// emission site so the row's `error_kind` and `error_details` stay
    /// in lockstep.
    #[inline]
    pub fn kind(&self) -> GwasErrorKind {
        self.kind
    }

    #[inline]
    pub fn to_error_details(&self) -> String {
        let prefix = self.kind.stable_prefix();
        if let Some(detail) = self.detail.as_deref() {
            format!("{prefix} ({detail})")
        } else {
            prefix.to_string()
        }
    }
}

/// Identifier for a single (sample_set, phenotype, chromosome) work
/// unit -- the GWAS-side [`WorkUnit`] used by the shared error
/// taxonomy.
///
/// Strings are interned through the shared run-level interner so the
/// key is three pointer-sized [`Arc<str>`] handles. Equality and
/// hashing use the underlying string bytes so two keys constructed
/// from the same logical work unit via different code paths compare
/// equal even if they came through independent intern lookups. The
/// JSON serialisation emits a flat object with `sample_set_id`,
/// `phenotype_id`, and `chromosome` fields so it is directly the
/// `work_unit` field carried by every `ErrorRecord` in the GWAS
/// metadata.
///
/// [`WorkUnit`]: empiroar_runtime::run_errors::WorkUnit
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GwasWorkUnit {
    pub sample_set_id: Arc<str>,
    pub phenotype_id: Arc<str>,
    pub chromosome: Arc<str>,
}

impl GwasWorkUnit {
    #[inline]
    pub fn new(sample_set_id: Arc<str>, phenotype_id: Arc<str>, chromosome: Arc<str>) -> Self {
        Self {
            sample_set_id,
            phenotype_id,
            chromosome,
        }
    }
}

impl PartialEq for GwasWorkUnit {
    fn eq(&self, other: &Self) -> bool {
        *self.sample_set_id == *other.sample_set_id
            && *self.phenotype_id == *other.phenotype_id
            && *self.chromosome == *other.chromosome
    }
}

impl Eq for GwasWorkUnit {}

impl std::hash::Hash for GwasWorkUnit {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        (*self.sample_set_id).hash(state);
        (*self.phenotype_id).hash(state);
        (*self.chromosome).hash(state);
    }
}

/// Sub-block carried only by [`GwasErrorKind::PartialLocoCoverage`]
/// diagnostics. Every other category leaves this absent so the JSON
/// shape stays flat for the common case.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LocoCoverageNumerics {
    /// Cohort samples that survived the per-phenotype filters (cohort minus
    /// `phenotype.missing`) before LOCO membership is applied.
    pub n_cohort_eligible: u32,
    /// Subset of those samples that lacked a LOCO offset for this
    /// (sample_set, phenotype, chromosome) and were dropped from `n_samples`.
    pub n_loco_missing: u32,
}

/// GWAS-side error record: one entry in
/// [`GwasErrorSummary::exceptions`], `failures`, or `diagnostics`.
///
/// Re-exported via the generic [`empiroar_runtime::run_errors::ErrorRecord`] so
/// the row shape is identical to every other operation's records. The
/// per-record `payload` is [`GwasErrorPayload`], which carries
/// `LocoCoverageNumerics` for `partial_loco_coverage` diagnostic
/// records and is `Flat` for everything else.
pub type GwasErrorRecord =
    empiroar_runtime::run_errors::ErrorRecord<GwasWorkUnit, GwasErrorKind, GwasErrorPayload>;

/// GWAS-side concurrent error ledger.
///
/// Thin alias over [`empiroar_runtime::run_errors::ErrorLedger`] parameterised on
/// [`GwasWorkUnit`], [`GwasErrorKind`], and [`GwasErrorPayload`].
pub type GwasErrorLedger =
    empiroar_runtime::run_errors::ErrorLedger<GwasWorkUnit, GwasErrorKind, GwasErrorPayload>;

/// Trait object alias for sites that hold an
/// `Arc<GwasErrorRecorder>`.
pub type GwasErrorRecorder =
    dyn empiroar_runtime::run_errors::ErrorRecorder<GwasWorkUnit, GwasErrorKind, GwasErrorPayload>;

/// GWAS-side error summary written into `metadata.json::error_summary`.
pub type GwasErrorSummary =
    empiroar_runtime::run_errors::ErrorSummary<GwasWorkUnit, GwasErrorKind, GwasErrorPayload>;

/// GWAS-side aggregate counters carried by [`GwasErrorSummary`].
pub type GwasErrorTotals = empiroar_runtime::run_errors::ErrorTotals<GwasErrorKind>;

#[cfg(test)]
mod error_summary_tests {
    use super::*;
    use empiroar_runtime::run_errors::SummaryBuilder;

    fn analysis_key(ss: &str, p: &str, c: &str) -> GwasWorkUnit {
        GwasWorkUnit::new(Arc::from(ss), Arc::from(p), Arc::from(c))
    }

    #[test]
    fn empty_summary_has_no_records() {
        let summary = GwasErrorSummary::default();
        assert!(!summary.has_records());
        assert!(summary.is_empty());
    }

    #[test]
    fn flat_record_serde_omits_n_rows_for_failures_and_payload_for_flat() {
        let mut builder: SummaryBuilder<GwasWorkUnit, GwasErrorKind, GwasErrorPayload> =
            SummaryBuilder::new();
        builder.record_exception(
            analysis_key("EUR", "bt_T2D", "chr21"),
            GwasErrorKind::ScoreComputation,
            7,
            Some("Score failed: computation (singular)".to_string()),
        );
        builder.record_failure(
            analysis_key("EUR", "bt_T2D", "chr22"),
            GwasErrorKind::NoResultsEmitted,
            None,
        );
        let summary = builder.finish();
        let json = serde_json::to_string(&summary).unwrap();
        // Exception records carry n_rows.
        assert!(json.contains("\"n_rows\":7"));
        // Failure records omit n_rows on the wire.
        assert!(!json.contains("\"kind\":\"no_results_emitted\",\"n_rows\""));
        // Flat payload is suppressed.
        assert!(!json.contains("\"payload\""));
        assert!(json.contains("\"kind\":\"score_computation\""));
        assert!(json.contains("\"kind\":\"no_results_emitted\""));
    }

    #[test]
    fn loco_coverage_payload_serialises_for_partial_loco_coverage() {
        let mut builder: SummaryBuilder<GwasWorkUnit, GwasErrorKind, GwasErrorPayload> =
            SummaryBuilder::new();
        builder.record_diagnostic(
            analysis_key("EUR", "PHENO_1", "chr21"),
            GwasErrorKind::PartialLocoCoverage,
            GwasErrorPayload::LocoCoverage(LocoCoverageNumerics {
                n_cohort_eligible: 11_477,
                n_loco_missing: 37,
            }),
            None,
        );
        let summary = builder.finish();
        let json = serde_json::to_string(&summary).unwrap();
        assert!(json.contains("\"payload_kind\":\"loco_coverage\""));
        assert!(json.contains("\"n_loco_missing\":37"));
        assert!(json.contains("\"n_cohort_eligible\":11477"));
    }

    #[test]
    fn builder_buckets_records_into_three_disposition_arrays() {
        let mut builder: SummaryBuilder<GwasWorkUnit, GwasErrorKind, GwasErrorPayload> =
            SummaryBuilder::new();
        builder.record_exception(
            analysis_key("EUR", "bt_T2D", "chr21"),
            GwasErrorKind::ScoreComputation,
            142,
            Some("Score failed: computation (singular)".to_string()),
        );
        builder.record_failure(
            analysis_key("EUR", "bt_T2D", "chr22"),
            GwasErrorKind::NoResultsEmitted,
            None,
        );
        builder.record_diagnostic(
            analysis_key("EUR", "PHENO_1", "chr21"),
            GwasErrorKind::PartialLocoCoverage,
            GwasErrorPayload::LocoCoverage(LocoCoverageNumerics {
                n_cohort_eligible: 11_477,
                n_loco_missing: 37,
            }),
            None,
        );
        let summary = builder
            .with_work_units_planned(24)
            .with_work_units_with_results(9)
            .finish();

        assert_eq!(summary.totals.work_units_planned, 24);
        assert_eq!(summary.totals.work_units_with_results, 9);
        assert_eq!(summary.totals.n_rows_with_exceptions, 142);
        assert_eq!(summary.exceptions.len(), 1);
        assert_eq!(summary.failures.len(), 1);
        assert_eq!(summary.diagnostics.len(), 1);
        assert_eq!(
            summary.totals.exceptions_per_kind.get("score_computation"),
            Some(&142)
        );
        assert_eq!(
            summary.totals.failures_per_kind.get("no_results_emitted"),
            Some(&1)
        );
        assert_eq!(
            summary
                .totals
                .diagnostics_per_kind
                .get("partial_loco_coverage"),
            Some(&1)
        );
    }

    #[test]
    fn category_serde_round_trips_for_all_variants() {
        for category in [
            GwasErrorKind::FirthProcessorUnavailable,
            GwasErrorKind::FirthReprocess,
            GwasErrorKind::ScoreComputation,
            GwasErrorKind::FisherFallbackNoNullModelAvailable,
            GwasErrorKind::FisherFallbackDegenerateNullModel,
            GwasErrorKind::LocoSkip,
            GwasErrorKind::MissingPhenotypeInput,
            GwasErrorKind::EmptyAncestryIntersection,
            GwasErrorKind::VariantQcDroppedAllInBlock,
            GwasErrorKind::MissingPrecomputedNullModel,
            GwasErrorKind::StandardNullModelFitFailed,
            GwasErrorKind::CovariatePreflightSkipped,
            GwasErrorKind::DegenerateNullModel,
            GwasErrorKind::FirthNullModelPrecomputeFailed,
            GwasErrorKind::FirthNullModelUnavailable,
            GwasErrorKind::PartialLocoCoverage,
            GwasErrorKind::NoResultsEmitted,
            GwasErrorKind::InsufficientCases,
        ] {
            let serialized = serde_json::to_string(&category).unwrap();
            let parsed: GwasErrorKind = serde_json::from_str(&serialized).unwrap();
            assert_eq!(parsed, category);
        }
    }

    #[test]
    fn disposition_partitions_kinds_correctly() {
        use empiroar_runtime::run_errors::{Disposition, ErrorKind};
        let exception = [
            GwasErrorKind::FirthFit,
            GwasErrorKind::FirthReprocess,
            GwasErrorKind::ScoreComputation,
            GwasErrorKind::FisherFallbackNoNullModelAvailable,
            GwasErrorKind::FisherFallbackDegenerateNullModel,
            GwasErrorKind::FirthNullModelUnavailable,
        ];
        for c in exception {
            assert_eq!(
                c.disposition(),
                Disposition::Exception,
                "{c:?} -> Exception"
            );
            assert!(c.is_exception(), "{c:?} should report is_exception");
        }
        let failure = [
            GwasErrorKind::LocoSkip,
            GwasErrorKind::MissingPhenotypeInput,
            GwasErrorKind::NoResultsEmitted,
            GwasErrorKind::StandardNullModelFitFailed,
            GwasErrorKind::CovariatePreflightSkipped,
            GwasErrorKind::DegenerateNullModel,
            GwasErrorKind::FirthNullModelPrecomputeFailed,
        ];
        for c in failure {
            assert_eq!(c.disposition(), Disposition::Failure, "{c:?} -> Failure");
        }
        let diagnostic = [
            GwasErrorKind::PartialLocoCoverage,
            GwasErrorKind::InsufficientCases,
        ];
        for c in diagnostic {
            assert_eq!(
                c.disposition(),
                Disposition::Diagnostic,
                "{c:?} -> Diagnostic"
            );
        }
    }

    #[test]
    fn every_kind_is_listed_in_all_and_round_trips() {
        use empiroar_runtime::run_errors::{Disposition, ErrorKind};

        for kind in GwasErrorKind::ALL {
            match kind {
                GwasErrorKind::FirthProcessorUnavailable
                | GwasErrorKind::FirthMissingOffsets
                | GwasErrorKind::FirthOffsetPreparation
                | GwasErrorKind::FirthFit
                | GwasErrorKind::FirthNonConvergence
                | GwasErrorKind::FirthReprocess
                | GwasErrorKind::ScoreInsufficientInformation
                | GwasErrorKind::ScoreComputation
                | GwasErrorKind::SpaCorrectionFailed
                | GwasErrorKind::FisherFallbackInsufficientSamplesForRegression
                | GwasErrorKind::FisherFallbackNoNullModelAvailable
                | GwasErrorKind::FisherFallbackDegenerateNullModel
                | GwasErrorKind::FirthNullModelUnavailable
                | GwasErrorKind::FirthNullModelPrecomputeFailed
                | GwasErrorKind::LocoSkip
                | GwasErrorKind::MissingPhenotypeInput
                | GwasErrorKind::EmptyAncestryIntersection
                | GwasErrorKind::VariantQcDroppedAllInBlock
                | GwasErrorKind::GenotypeCodingMismatch
                | GwasErrorKind::MissingPrecomputedNullModel
                | GwasErrorKind::StandardNullModelFitFailed
                | GwasErrorKind::CovariatePreflightSkipped
                | GwasErrorKind::DegenerateNullModel
                | GwasErrorKind::PartialLocoCoverage
                | GwasErrorKind::NoResultsEmitted
                | GwasErrorKind::InsufficientCases
                | GwasErrorKind::QuantitativeSampleFloor
                | GwasErrorKind::RegressionSkippedLowSampleBound => {}
            }
            let serialized = serde_json::to_string(kind).unwrap();
            let parsed: GwasErrorKind = serde_json::from_str(&serialized).unwrap();
            assert_eq!(parsed, *kind);
            assert_eq!(
                GwasErrorKind::from_serde_name(kind.serde_name()),
                Some(*kind)
            );
            assert!(!kind.stable_prefix().is_empty());
        }
        assert_eq!(
            GwasErrorKind::InsufficientCases.serde_name(),
            "insufficient_cases"
        );
        assert_eq!(
            GwasErrorKind::InsufficientCases.stable_prefix(),
            "Insufficient cases"
        );
        assert_eq!(
            GwasErrorKind::InsufficientCases.disposition(),
            Disposition::Diagnostic
        );
    }

    #[test]
    fn quantitative_sample_floor_is_a_diagnostic_and_round_trips() {
        assert_eq!(
            GwasErrorKind::QuantitativeSampleFloor.serde_name(),
            "quantitative_sample_floor"
        );
        assert_eq!(
            empiroar_runtime::run_errors::ErrorKind::disposition(
                GwasErrorKind::QuantitativeSampleFloor
            ),
            empiroar_runtime::run_errors::Disposition::Diagnostic
        );
        let payload = GwasErrorPayload::QuantitativeSampleFloor {
            n_complete: 9,
            min_qt_samples: 10,
        };
        let json = serde_json::to_value(&payload).unwrap();
        assert_eq!(json["payload_kind"], "quantitative_sample_floor");
        assert_eq!(json["n_complete"], 9);
        assert_eq!(json["min_qt_samples"], 10);
        let parsed: GwasErrorPayload = serde_json::from_value(json).unwrap();
        assert_eq!(parsed, payload);
    }

    #[test]
    fn insufficient_cases_payload_round_trips_with_the_wgr_detail_shape() {
        use empiroar_core::phenotype::ThresholdSource;

        let payload = GwasErrorPayload::CaseCountGate {
            n_cases: 3,
            n_controls: 840,
            threshold: Some(10),
            threshold_source: Some(ThresholdSource::Override),
            gate: Some(empiroar_core::phenotype::BinaryCountGateSide::Case),
            min_control_count: None,
            min_control_count_source: None,
        };
        let json = serde_json::to_value(&payload).unwrap();
        assert_eq!(json["payload_kind"], "case_count_gate");
        assert_eq!(json["n_cases"], 3);
        assert_eq!(json["n_controls"], 840);
        assert_eq!(json["threshold"], 10);
        assert_eq!(json["threshold_source"], "override");
        let parsed: GwasErrorPayload = serde_json::from_value(json).unwrap();
        assert_eq!(parsed, payload);

        let mut builder: SummaryBuilder<GwasWorkUnit, GwasErrorKind, GwasErrorPayload> =
            SummaryBuilder::new();
        let detail =
            "Insufficient cases (n_cases=3 < min_case_count=10 from override; n_controls=840)";
        builder.record_diagnostic(
            analysis_key("AFR", "rare", "chr1"),
            GwasErrorKind::InsufficientCases,
            payload,
            Some(detail.to_string()),
        );
        let summary = builder.finish();
        assert_eq!(summary.diagnostics.len(), 1);
        assert!(summary.failures.is_empty());
        assert_eq!(
            summary.diagnostics[0].example_detail.as_deref(),
            Some(detail)
        );
    }

    #[test]
    fn triplet_key_equality_is_string_based() {
        // Two Arc<str> handles built independently from the same logical
        // string must hash and compare equal.
        let a = GwasWorkUnit::new(
            Arc::from("eur".to_string()),
            Arc::from("bt_T2D".to_string()),
            Arc::from("chr21".to_string()),
        );
        let b = GwasWorkUnit::new(
            Arc::from("eur".to_string()),
            Arc::from("bt_T2D".to_string()),
            Arc::from("chr21".to_string()),
        );
        assert_eq!(a, b);

        use std::collections::HashSet;
        let mut set = HashSet::new();
        set.insert(a);
        assert!(set.contains(&b));
    }

    #[test]
    fn test_gwas_failure_formatter_without_detail() {
        let failure = GwasError::from_kind(GwasErrorKind::FirthReprocess);
        assert_eq!(failure.to_error_details(), "Firth failed: reprocess");
    }

    #[test]
    fn test_gwas_failure_formatter_with_detail() {
        let failure = GwasError::new(
            GwasErrorKind::ScoreComputation,
            Some("singular projection matrix".to_string()),
        );
        assert_eq!(
            failure.to_error_details(),
            "Score failed: computation (singular projection matrix)"
        );
    }

    #[test]
    fn test_gwas_failure_formatter_score_and_fisher_categories() {
        let score_failure = GwasError::from_kind(GwasErrorKind::ScoreInsufficientInformation);
        let fisher_failure =
            GwasError::from_kind(GwasErrorKind::FisherFallbackNoNullModelAvailable);

        assert_eq!(
            score_failure.to_error_details(),
            "Score failed: insufficient information"
        );
        assert_eq!(
            fisher_failure.to_error_details(),
            "Fisher fallback: no null model available for phenotype-ancestry"
        );
    }
}
