//! Shared facade for all pheno-analysis engines.
//!
//! Owns the cross-cutting concerns every phenotype analysis needs: sample
//! intersection across inputs, phenotype/predictor/covariate loading, z-score
//! normalization, the [`PhenoErrorKind`] taxonomy (built on
//! `empiroar_runtime::run_errors`), and the default result Parquet writer
//! properties. Partitioned output itself is delegated to the shared
//! `empiroar_results` staging/compaction engine.
//!
//! Per AGENTS.md ("unify into a single value object"), the loaded-cohort value
//! object ([`LoadedInputs`]) is owned here; engines ask it for views rather
//! than maintaining duplicate caches.

use arrow::datatypes::Schema;
use empiroar_parquet::{DictionaryPolicy, ParquetWriteOptions};
use empiroar_regression::RegressionError;
use empiroar_runtime::run_errors::{Disposition, ErrorKind};
use ndarray::Array1;
use parquet::file::properties::WriterProperties;
use serde::{Deserialize, Serialize};

/// Stable error taxonomy for pheno analyses, implementing the shared
/// [`ErrorKind`] trait so records drain into the standard `error_summary`
/// metadata block exactly as GWAS/WGR do.
///
/// Exception kinds accompany a result row that still names a recoverable
/// condition (the row carries the kind in its `error_kind` column). A
/// `logistic_ols_fallback` row carries a finite estimate except when that
/// fallback was an exact fit, in which case the rankable numerics are null
/// and the label remains. Failure kinds mean no estimate was produced and the
/// kind names why.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhenoErrorKind {
    /// Logistic IRLS failed and the engine fell back to OLS on the 0/1
    /// response. The row keeps this label either way. When the fallback still
    /// has residual error it carries the finite probability-scale estimate;
    /// when the fit is numerically exact the rankable numerics are null.
    LogisticOlsFallback,
    /// The per-pair complete-case cohort was smaller than the configured
    /// minimum (or too small to fit). Failure: no estimate.
    InsufficientSamples,
    /// A predictor had no variation (or was collinear with covariates) over the
    /// cohort. Failure.
    ConstantPredictor,
    /// The response had no variation over the cohort (e.g. all 0 or all 1 for
    /// logistic). Failure.
    ConstantResponse,
    /// The response had no residual variation after covariate adjustment, so no
    /// slope was identifiable against it. Failure. Distinct from
    /// [`PhenoErrorKind::ConstantResponse`] because it also covers a response
    /// that varies but is fully explained by the covariates — calling that
    /// "constant" would misdirect triage.
    DegenerateResponse,
    /// Logistic IRLS hit (quasi-)perfect separation and no fallback applied.
    /// Failure.
    Separation,
    /// Iterative fitting failed to converge and no fallback applied. Failure.
    NonConvergence,
    /// The design was rank deficient / singular. Failure.
    SingularDesign,
    /// The pair's predictor or response is itself one of the covariates, so
    /// that covariate column was dropped from this pair's design. Exception:
    /// a finite row is still emitted, and it is the *correct* row — the
    /// alternative would have been an exactly collinear design.
    SelfCovariateExcluded,
    /// A cheap pre-fit test declined the pair, so no model was fitted. A row is
    /// emitted carrying what was known cheaply (the statistics the gate read and
    /// the correlation columns) with every estimate null. Diagnostic.
    ///
    /// # Why the mechanism class rather than the statistic
    ///
    /// Named for "a preflight screen declined this" rather than `FisherScreened`,
    /// so a second screen does not need a near-identical variant; `error_details`
    /// carries *which* statistics fired with what numbers.
    ///
    /// That has since paid off: the Fisher's-exact screen this variant was
    /// introduced for was replaced by the correlation gate
    /// (`pheno_assoc::correlation_gate`), which reads three statistics rather than
    /// one and covers the quantitative path the 2x2 screen could not. The variant,
    /// its `ALL` entry, its `Diagnostic` disposition, and every consumer keyed on
    /// its serde name were unaffected — only the `error_details` text changed.
    ///
    /// # Why `Diagnostic`
    ///
    /// Against the three contracts in `empiroar_runtime::run_errors::kind`:
    ///
    /// - Not `Failure`: that means "no result row was emitted", and a screened
    ///   pair does emit one. It would also be an alerting catastrophe —
    ///   `Failure` feeds `work_units_with_failures`, so a healthy run that
    ///   screened 700,000 of 838,000 pairs would report 700,000 failures.
    /// - Not `Exception`: exception kinds accompany a **finite** result row, and
    ///   both existing ones emit real estimates. A screened row has `p_value`,
    ///   `beta` and `standard_error` all null. It is not a caveated estimate; it
    ///   is a deliberate absence.
    /// - `Diagnostic` gives per-scope counts in `diagnostics_per_kind` and a
    ///   separate `work_units_with_diagnostics`, keeping screened pairs out of
    ///   both the failure and the exception aggregates. That is the correct
    ///   accounting.
    PreflightScreened,
}

impl PhenoErrorKind {
    /// Every kind in the taxonomy, backing [`pheno_error_kind_from_name`].
    ///
    /// Hand-maintained, so `every_kind_is_listed_in_all_and_round_trips` pins
    /// it against an exhaustive match: adding a variant without listing it here
    /// fails to compile there rather than silently dropping the kind from the
    /// error ledger.
    const ALL: [PhenoErrorKind; 10] = [
        PhenoErrorKind::LogisticOlsFallback,
        PhenoErrorKind::InsufficientSamples,
        PhenoErrorKind::ConstantPredictor,
        PhenoErrorKind::ConstantResponse,
        PhenoErrorKind::DegenerateResponse,
        PhenoErrorKind::Separation,
        PhenoErrorKind::NonConvergence,
        PhenoErrorKind::SingularDesign,
        PhenoErrorKind::SelfCovariateExcluded,
        PhenoErrorKind::PreflightScreened,
    ];

    /// Map a low-level [`RegressionError`] into the domain taxonomy for a
    /// failed fit (no fallback). Used when an estimate could not be produced.
    pub fn from_regression_failure(err: &RegressionError) -> Self {
        match err {
            RegressionError::Singular(_) => PhenoErrorKind::SingularDesign,
            RegressionError::ConstantResponse(_) => PhenoErrorKind::ConstantResponse,
            RegressionError::DegeneratePredictor(_) => PhenoErrorKind::ConstantPredictor,
            RegressionError::DegenerateResponse(_) => PhenoErrorKind::DegenerateResponse,
            RegressionError::PerfectSeparation(_) => PhenoErrorKind::Separation,
            RegressionError::NonConvergence(_) => PhenoErrorKind::NonConvergence,
            RegressionError::Dimension(_) => PhenoErrorKind::SingularDesign,
            RegressionError::InsufficientSamples(_) => PhenoErrorKind::InsufficientSamples,
        }
    }
}

impl ErrorKind for PhenoErrorKind {
    fn disposition(self) -> Disposition {
        match self {
            PhenoErrorKind::LogisticOlsFallback | PhenoErrorKind::SelfCovariateExcluded => {
                Disposition::Exception
            }
            PhenoErrorKind::PreflightScreened => Disposition::Diagnostic,
            PhenoErrorKind::InsufficientSamples
            | PhenoErrorKind::ConstantPredictor
            | PhenoErrorKind::ConstantResponse
            | PhenoErrorKind::DegenerateResponse
            | PhenoErrorKind::Separation
            | PhenoErrorKind::NonConvergence
            | PhenoErrorKind::SingularDesign => Disposition::Failure,
        }
    }

    fn serde_name(self) -> &'static str {
        match self {
            PhenoErrorKind::LogisticOlsFallback => "logistic_ols_fallback",
            PhenoErrorKind::InsufficientSamples => "insufficient_samples",
            PhenoErrorKind::ConstantPredictor => "constant_predictor",
            PhenoErrorKind::ConstantResponse => "constant_response",
            PhenoErrorKind::DegenerateResponse => "degenerate_response",
            PhenoErrorKind::Separation => "separation",
            PhenoErrorKind::NonConvergence => "non_convergence",
            PhenoErrorKind::SingularDesign => "singular_design",
            PhenoErrorKind::SelfCovariateExcluded => "self_covariate_excluded",
            PhenoErrorKind::PreflightScreened => "preflight_screened",
        }
    }

    fn stable_prefix(self) -> &'static str {
        match self {
            PhenoErrorKind::LogisticOlsFallback => "Logistic IRLS failed; fell back to OLS",
            PhenoErrorKind::InsufficientSamples => "Insufficient complete-case samples",
            PhenoErrorKind::ConstantPredictor => "Constant/collinear predictor",
            PhenoErrorKind::ConstantResponse => "Constant response",
            PhenoErrorKind::DegenerateResponse => "Response has no identifiable slope",
            PhenoErrorKind::Separation => "Perfect separation",
            PhenoErrorKind::NonConvergence => "Fit did not converge",
            PhenoErrorKind::SingularDesign => "Singular/rank-deficient design",
            PhenoErrorKind::SelfCovariateExcluded => {
                "Covariate excluded because it is the pair's own predictor/response"
            }
            PhenoErrorKind::PreflightScreened => "Screened out before fitting",
        }
    }
}

/// The detected type of a loaded phenotype column, on either axis.
///
/// Auto-typed once at load and carried on the column so downstream consumers
/// need not re-derive it: the response axis maps it to a regression model, the
/// predictor axis uses it to decide whether case/control counts are meaningful,
/// and both use it to suppress z-scoring of 0/1 indicators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColumnKind {
    /// 0/1 indicator column (case/control).
    Binary,
    /// Continuous column.
    Quantitative,
}

impl ColumnKind {
    /// Stable lowercase label used in the result schema's `*_type` columns.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            ColumnKind::Binary => "binary",
            ColumnKind::Quantitative => "quantitative",
        }
    }
}

/// A column aligned to the master sample order: the values plus a per-sample
/// missing mask, and the pre-normalization mean/sd retained for provenance
/// columns.
#[derive(Debug, Clone)]
pub struct AlignedColumn {
    /// Values aligned to master sample order. Entries where `missing[i]` is
    /// true are unspecified and must not be read.
    pub values: Array1<f64>,
    /// `missing[i] == true` when sample `i` has no value for this column.
    pub missing: Vec<bool>,
    /// Mean over non-missing samples, pre-normalization (`None` if all
    /// missing).
    pub mean: Option<f64>,
    /// Sample SD (ddof = 1) over non-missing samples, pre-normalization
    /// (`None` if fewer than 2 non-missing samples).
    pub sd: Option<f64>,
    /// Whether [`AlignedColumn::values`] were z-scored.
    ///
    /// Provenance only: the run metadata reports normalization per axis from the
    /// request (`NormalizeAxes`), so nothing in the fit path reads this back. Kept
    /// because it is the only per-column record of what `from_raw` actually did —
    /// `normalize: true` is a no-op when sd is degenerate — and the unit tests
    /// assert on it.
    #[cfg_attr(not(test), allow(dead_code))]
    pub normalized: bool,
}

impl AlignedColumn {
    /// Build from raw values + missing mask, computing provenance stats and
    /// optionally z-scoring the non-missing entries in place.
    pub fn from_raw(mut values: Array1<f64>, missing: Vec<bool>, normalize: bool) -> Self {
        let (mean, sd) = mean_sd_nonmissing(&values, &missing);
        let mut normalized = false;
        if normalize {
            if let (Some(m), Some(s)) = (mean, sd) {
                if s > 1e-12 {
                    for (i, v) in values.iter_mut().enumerate() {
                        if !missing[i] {
                            *v = (*v - m) / s;
                        }
                    }
                    normalized = true;
                }
            }
        }
        Self {
            values,
            missing,
            mean,
            sd,
            normalized,
        }
    }
}

/// Mean and sample SD (ddof = 1) over non-missing entries.
fn mean_sd_nonmissing(values: &Array1<f64>, missing: &[bool]) -> (Option<f64>, Option<f64>) {
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for (i, &v) in values.iter().enumerate() {
        if !missing[i] {
            sum += v;
            count += 1;
        }
    }
    if count == 0 {
        return (None, None);
    }
    let mean = sum / count as f64;
    if count < 2 {
        return (Some(mean), None);
    }
    let mut ss = 0.0_f64;
    for (i, &v) in values.iter().enumerate() {
        if !missing[i] {
            let d = v - mean;
            ss += d * d;
        }
    }
    let sd = (ss / (count as f64 - 1.0)).sqrt();
    (Some(mean), Some(sd))
}

/// Work-unit identifier for the shared error ledger: one per (predictor,
/// response) pair.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PhenoWorkUnit {
    predictor_id: String,
    response_id: String,
}

impl PhenoWorkUnit {
    pub fn new(predictor_id: &str, response_id: &str) -> Self {
        Self {
            predictor_id: predictor_id.to_string(),
            response_id: response_id.to_string(),
        }
    }
}

impl std::fmt::Display for PhenoWorkUnit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}~{}", self.predictor_id, self.response_id)
    }
}

/// Resolve a serde error-kind name back to the taxonomy, or `None` if unknown.
///
/// Backed by [`PhenoErrorKind::ALL`], which
/// `every_kind_is_listed_in_all_and_round_trips` pins against an exhaustive
/// match. This lookup is on the ledger-recording path
/// (`scheduler::record_row_error`), so an unlisted kind would silently vanish
/// from `errors_per_kind` rather than fail loudly.
pub fn pheno_error_kind_from_name(name: &str) -> Option<PhenoErrorKind> {
    PhenoErrorKind::ALL
        .into_iter()
        .find(|k| k.serde_name() == name)
}

/// Parquet write options for pheno-assoc output: ZSTD-3 with dictionary
/// encoding limited to the low-cardinality string columns, and float/integer
/// encodings derived from the schema.
///
/// This was `ZSTD(9)` and nothing else — no per-column encodings at all, and
/// dictionary encoding left on for *every* column by parquet-rs' default,
/// despite a doc comment claiming it was limited to the low-cardinality string
/// columns. Measured on 500,000 distinct rows of pheno-assoc-shaped output:
///
/// | configuration                          | size    | time  |
/// |----------------------------------------|---------|-------|
/// | old: ZSTD-9, no encodings, dictionary on | 52.4 MB | 4.49s |
/// | ZSTD-9 + derived + this allowlist        | 44.7 MB | 3.35s |
/// | ZSTD-3 + derived + this allowlist        | 44.7 MB | 2.31s |
///
/// So ZSTD-9 was buying 0.001% over ZSTD-3 while costing 45% more CPU: once
/// `BYTE_STREAM_SPLIT` separates the float byte planes there is little left for
/// a higher ZSTD level to find. Dropping to ZSTD-3 also aligns pheno with the
/// GWAS, meta, WGR, and genotype-shard writers, which all independently chose 3.
///
/// `predictor_id` is deliberately **not** in the allowlist: it is the varying
/// axis of this output (one row per predictor), so it is near-unique per file.
/// `test_type` / `response_type` / `error_kind` / `error_details` draw from small
/// fixed sets. `response_type` is the strongest candidate in the schema: the output
/// is partitioned on `response_id`, so it is *constant* across every row of a file.
///
/// `response_id` and `sample_set_id` are partition columns in the Hive path
/// only, absent from the physical schema, so listing them would be inert.
pub fn pheno_write_options() -> ParquetWriteOptions {
    ParquetWriteOptions::default().with_dictionary(DictionaryPolicy::OnlyColumns(
        ["test_type", "response_type", "error_kind", "error_details"]
            .iter()
            .map(|c| c.to_string())
            .collect(),
    ))
}

/// Default Parquet writer properties for pheno-assoc output.
///
/// Takes the schema because the per-column encodings are derived from it rather
/// than hand-listed.
pub fn default_pheno_writer_props(schema: &Schema) -> WriterProperties {
    pheno_write_options().build(schema)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn zscore_normalizes_nonmissing_only() {
        let values = array![1.0, 2.0, 3.0, 100.0];
        let missing = vec![false, false, false, true];
        let col = AlignedColumn::from_raw(values, missing, true);
        assert!(col.normalized);
        // mean of [1,2,3] = 2, sd (ddof=1) = 1.
        assert_abs_diff_eq!(col.mean.unwrap(), 2.0, epsilon = 1e-12);
        assert_abs_diff_eq!(col.sd.unwrap(), 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(col.values[0], -1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(col.values[1], 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(col.values[2], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn no_normalize_retains_raw_values_and_stats() {
        let values = array![10.0, 20.0, 30.0];
        let missing = vec![false, false, false];
        let col = AlignedColumn::from_raw(values, missing, false);
        assert!(!col.normalized);
        assert_abs_diff_eq!(col.values[0], 10.0, epsilon = 1e-12);
        assert_abs_diff_eq!(col.mean.unwrap(), 20.0, epsilon = 1e-12);
    }

    #[test]
    fn constant_column_is_not_normalized() {
        let values = array![5.0, 5.0, 5.0];
        let missing = vec![false, false, false];
        let col = AlignedColumn::from_raw(values, missing, true);
        // sd = 0 => cannot z-score; values retained.
        assert!(!col.normalized);
        assert_abs_diff_eq!(col.values[0], 5.0, epsilon = 1e-12);
    }

    #[test]
    fn error_kind_dispositions() {
        assert_eq!(
            PhenoErrorKind::LogisticOlsFallback.disposition(),
            Disposition::Exception
        );
        assert_eq!(
            PhenoErrorKind::InsufficientSamples.disposition(),
            Disposition::Failure
        );
        assert_eq!(
            PhenoErrorKind::LogisticOlsFallback.serde_name(),
            "logistic_ols_fallback"
        );
        // Self-covariate exclusion still emits a finite, correct row, so it is
        // an exception rather than a failure.
        assert_eq!(
            PhenoErrorKind::SelfCovariateExcluded.disposition(),
            Disposition::Exception
        );
        assert_eq!(
            PhenoErrorKind::SelfCovariateExcluded.serde_name(),
            "self_covariate_excluded"
        );
        assert_eq!(
            pheno_error_kind_from_name("self_covariate_excluded"),
            Some(PhenoErrorKind::SelfCovariateExcluded)
        );
    }

    /// The disposition argument for `PreflightScreened`, asserted as three
    /// separate claims because each rules out a different wrong answer.
    ///
    /// `Failure` is the dangerous one and it is wrong twice over: mechanically
    /// (`Failure` means "no result row was emitted", and a screened pair emits
    /// one) and operationally — `Failure` feeds `work_units_with_failures`, so a
    /// healthy run that screened 700,000 of 838,000 pairs would report 700,000
    /// failures to whatever watches that number.
    #[test]
    fn a_screened_pair_is_a_diagnostic_because_it_is_neither_a_failure_to_alert_on_nor_a_caveated_estimate(
    ) {
        let screened = PhenoErrorKind::PreflightScreened;
        assert_ne!(
            screened.disposition(),
            Disposition::Failure,
            "a screened pair DOES emit a row, and counting deliberate declines as \
             failures would make a healthy high-screen-rate run look catastrophic"
        );
        assert_ne!(
            screened.disposition(),
            Disposition::Exception,
            "an exception accompanies a *finite* estimate; a screened row has \
             p_value/beta/standard_error all null, which is a deliberate absence"
        );
        assert_eq!(screened.disposition(), Disposition::Diagnostic);
        assert_eq!(screened.serde_name(), "preflight_screened");
        assert_eq!(
            pheno_error_kind_from_name("preflight_screened"),
            Some(PhenoErrorKind::PreflightScreened),
            "it must resolve back or screened pairs vanish from the ledger"
        );
        // Both exception kinds stay exceptions. `SelfCovariateExcluded` always
        // emits a finite estimate. `LogisticOlsFallback` emits one unless the
        // fallback fit was numerically exact, in which case the row keeps the
        // label and nulls the rankable numerics — still an exception, because
        // reclassifying it would move those pairs out of the exception counts
        // consumers already read.
        for exception in [
            PhenoErrorKind::LogisticOlsFallback,
            PhenoErrorKind::SelfCovariateExcluded,
        ] {
            assert_eq!(exception.disposition(), Disposition::Exception);
        }
    }

    /// `PreflightScreened` is deliberately unreachable from a `RegressionError`:
    /// nothing was fitted, so there is no regression failure to map. Asserted over
    /// every variant rather than argued, because a future `from_regression_failure`
    /// arm would be the exact mistake that routes screened pairs into
    /// `fallback_is_eligible` and fits OLS to every one of them.
    #[test]
    fn no_regression_failure_maps_to_the_preflight_screen() {
        let ctx = || "ctx".to_string();
        for err in [
            RegressionError::NonConvergence(ctx()),
            RegressionError::PerfectSeparation(ctx()),
            RegressionError::ConstantResponse(ctx()),
            RegressionError::DegeneratePredictor(ctx()),
            RegressionError::DegenerateResponse(ctx()),
            RegressionError::Singular(ctx()),
            RegressionError::Dimension(ctx()),
            RegressionError::InsufficientSamples(ctx()),
        ] {
            assert_ne!(
                PhenoErrorKind::from_regression_failure(&err),
                PhenoErrorKind::PreflightScreened,
                "a declined pair is not a failed fit: {err:?}"
            );
        }
    }

    /// `pheno_error_kind_from_name` is on the ledger-recording path and returns
    /// `None` for an unlisted kind, which would silently drop it from
    /// `errors_per_kind`. The exhaustive match below is the forcing function:
    /// a new variant fails to compile here until it is added to
    /// [`PhenoErrorKind::ALL`] too.
    #[test]
    fn every_kind_is_listed_in_all_and_round_trips() {
        for kind in PhenoErrorKind::ALL {
            // Exhaustive by construction; the arm bodies are irrelevant.
            match kind {
                PhenoErrorKind::LogisticOlsFallback
                | PhenoErrorKind::InsufficientSamples
                | PhenoErrorKind::ConstantPredictor
                | PhenoErrorKind::ConstantResponse
                | PhenoErrorKind::DegenerateResponse
                | PhenoErrorKind::Separation
                | PhenoErrorKind::NonConvergence
                | PhenoErrorKind::SingularDesign
                | PhenoErrorKind::SelfCovariateExcluded
                | PhenoErrorKind::PreflightScreened => {}
            }
            assert_eq!(
                pheno_error_kind_from_name(kind.serde_name()),
                Some(kind),
                "{} must resolve back to its kind or it vanishes from the ledger",
                kind.serde_name()
            );
        }
        let names: std::collections::BTreeSet<_> =
            PhenoErrorKind::ALL.iter().map(|k| k.serde_name()).collect();
        assert_eq!(
            names.len(),
            PhenoErrorKind::ALL.len(),
            "serde names must be unique, or resolution is ambiguous"
        );
    }

    #[test]
    fn regression_error_maps_to_domain_kind() {
        assert_eq!(
            PhenoErrorKind::from_regression_failure(&RegressionError::PerfectSeparation(
                "x".into()
            )),
            PhenoErrorKind::Separation
        );
        // Classification is by variant, not by message text: a degenerate
        // predictor and a constant response map to distinct domain kinds
        // regardless of the human-readable context they carry.
        assert_eq!(
            PhenoErrorKind::from_regression_failure(&RegressionError::DegeneratePredictor(
                "irrelevant context".into()
            )),
            PhenoErrorKind::ConstantPredictor
        );
        assert_eq!(
            PhenoErrorKind::from_regression_failure(&RegressionError::ConstantResponse(
                "irrelevant context".into()
            )),
            PhenoErrorKind::ConstantResponse
        );
        // A response with no identifiable slope is a hard failure, and stays
        // distinct from `ConstantResponse`: it also covers a response that
        // varies but is fully explained by the covariates.
        assert_eq!(
            PhenoErrorKind::from_regression_failure(&RegressionError::DegenerateResponse(
                "irrelevant context".into()
            )),
            PhenoErrorKind::DegenerateResponse
        );
        assert_eq!(
            PhenoErrorKind::DegenerateResponse.disposition(),
            Disposition::Failure,
            "an unidentifiable slope produces no estimate, so it is never an \
             exception accompanying a finite row"
        );
    }

    /// Pheno-assoc was the only staged writer still on ZSTD-9 with no column
    /// encodings. The level matters for CPU rather than size here (measured:
    /// ZSTD-9 bought 0.001% over ZSTD-3 for 45% more time), so pin the level
    /// itself — a read-back test could not, since parquet stores no ZSTD level.
    #[test]
    fn compression_is_zstd_three_not_nine() {
        use parquet::basic::{Compression, ZstdLevel};
        use parquet::schema::types::ColumnPath;

        let schema = crate::pheno_assoc_physical_schema();
        let props = default_pheno_writer_props(&schema);
        assert_eq!(
            props.compression(&ColumnPath::from(vec!["p_value".to_string()])),
            Compression::ZSTD(ZstdLevel::try_new(3).expect("level 3 is valid")),
            "pheno was ZSTD-9, which cost CPU for no measurable size benefit"
        );
    }

    /// Every numeric column gets a derived encoding.
    #[test]
    fn numeric_columns_get_derived_encodings() {
        use arrow::datatypes::DataType;
        use parquet::basic::Encoding;
        use parquet::schema::types::ColumnPath;

        let schema = crate::pheno_assoc_physical_schema();
        let props = default_pheno_writer_props(&schema);
        let mut numeric = 0;
        for field in schema.fields() {
            let expected = match field.data_type() {
                DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                    Encoding::BYTE_STREAM_SPLIT
                }
                DataType::UInt32 => Encoding::DELTA_BINARY_PACKED,
                _ => continue,
            };
            numeric += 1;
            assert_eq!(
                props.encoding(&ColumnPath::from(vec![field.name().to_string()])),
                Some(expected),
                "column '{}'",
                field.name()
            );
        }
        // Guards the loop above against vacuously passing on an empty schema.
        // 5 UInt32 counts + 16 Float64 estimates; the binary-predictor work
        // took this from 16 to 18 by splitting the case/control counts
        // across the response and predictor axes, `fisher_p` made 19, and the
        // response axis's own `response_mean` / `response_sd` make 21.
        assert_eq!(numeric, 21, "pheno-assoc numeric column count");
    }

    /// The dictionary allowlist is what makes the derived float encodings
    /// reachable: parquet-rs treats a column encoding as the dictionary
    /// *fallback*, so leaving dictionary on everywhere (the default inherited from
    /// parquet-rs) would keep the high-cardinality
    /// columns dictionary-encoded and the `BYTE_STREAM_SPLIT` unused.
    #[test]
    fn dictionary_covers_only_the_repeating_string_columns() {
        use parquet::schema::types::ColumnPath;

        let schema = crate::pheno_assoc_physical_schema();
        let props = default_pheno_writer_props(&schema);
        let col = |n: &str| ColumnPath::from(vec![n.to_string()]);

        for enabled in ["test_type", "response_type", "error_kind", "error_details"] {
            assert!(
                props.dictionary_enabled(&col(enabled)),
                "{enabled} repeats within a partition"
            );
        }
        // The partition columns are not in the file at all, so there is nothing
        // for a dictionary entry to apply to.
        for absent in crate::pheno_assoc::PARTITION_COLUMNS {
            assert!(
                schema.field_with_name(absent).is_err(),
                "{absent} lives in the Hive path, not the file"
            );
        }
        // `predictor_id` is the varying axis of this output — one row per
        // predictor — so it is near-unique per file.
        for disabled in ["predictor_id", "p_value", "beta", "n_samples"] {
            assert!(
                !props.dictionary_enabled(&col(disabled)),
                "{disabled} must not be dictionary-encoded"
            );
        }
    }
}
