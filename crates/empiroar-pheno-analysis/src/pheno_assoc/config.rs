//! Configuration for the pheno-assoc engine (thin data container).

use empiroar_regression::PValueFloor;
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_storage::WriteMode;

use crate::pheno_assoc::correlation_gate::CorrelationGate;

/// Selection of columns from a wide phenotype-schema input: either an explicit
/// list, or all non-id columns when `None`.
pub type ColumnSelection = Option<Vec<String>>;

/// Inputs and options for a pheno-assoc run.
///
/// Plain data container mirroring the CLI/pyo3 surface; validation and I/O
/// happen in the engine, not here.
#[derive(Debug, Clone)]
pub struct PhenoAssocConfig {
    /// Directory of wide phenotype-schema parquet holding predictor columns.
    pub predictor_data_path: String,
    /// Directory of wide phenotype-schema parquet holding response columns.
    pub response_data_path: String,
    /// Optional covariate parquet directory; `None` => intercept-only design.
    pub covariate_data_path: Option<String>,
    /// Output root for partitioned result parquet.
    pub output_path: String,

    /// Subset of predictor columns; `None` => all non-id columns.
    pub predictors: ColumnSelection,
    /// Subset of response columns; `None` => all non-id columns.
    pub responses: ColumnSelection,
    /// Subset of covariate columns; `None` => all in covariate data.
    pub covariate_list: ColumnSelection,

    /// Shared sample id column name across all inputs.
    pub sample_id_column: String,
    /// Sample-set identifier for the (single) analyzed cohort.
    pub sample_set_id: String,

    /// Columns loaded per streamed block on each axis (predictor and response).
    /// This bounds resident memory (one response block + one predictor block +
    /// the shared covariate design), not parallelism: fitting fans the
    /// (predictor x response) product across the rayon pool, so throughput is
    /// independent of this value. Size it comfortably above the worker-thread
    /// count so a block always has enough predictors to keep the pool busy.
    ///
    /// The fit loop places the axis with fewer columns on the outside so the
    /// wider axis is not re-read once per block of the narrower axis.
    pub block_size: usize,
    /// Minimum per-pair complete-case cohort size; smaller pairs emit an
    /// error row. `None` => a small internal floor is used.
    pub min_samples: Option<usize>,
    /// z-score quantitative predictor columns when true.
    ///
    /// Independent of [`Self::normalize_responses`]: the two axes are symmetric
    /// wide-parquet inputs that can arrive on different scales (one already
    /// rank-inverse-normalized, the other raw), so a single run-wide flag could
    /// not express "standardize this axis but not that one". Binary columns are
    /// never z-scored on either axis, since that would destroy the case/control
    /// reading.
    pub normalize_predictors: bool,
    /// z-score quantitative response columns when true. See
    /// [`Self::normalize_predictors`].
    ///
    /// Only this axis changes `beta`'s units: a z-scored response puts `beta` in
    /// response-SD units.
    pub normalize_responses: bool,
    /// Fall back to OLS on the 0/1 response when logistic IRLS fails.
    pub logistic_ols_fallback: bool,
    /// Screen the covariate design per response column before fitting and drop
    /// the columns that make it unfittable (rank deficiency, plus separation for
    /// a binary response). Default off: every response then uses all covariate
    /// columns, which is the behavior without preflight.
    pub covariate_preflight_auto_remediate: bool,
    /// Allow samples with a missing covariate row or a non-finite used covariate
    /// value to be dropped from the analysis cohort. Default false: error if any
    /// sample in the sample set is incomplete on the used covariates.
    pub allow_missing_covariates: bool,
    /// Smallest p-value the run will report, mirroring PLINK 2's
    /// `--output-min-p`. `None` => [`PValueFloor::DEFAULT`].
    ///
    /// A two-sided tail probability below ~`4.94e-324` is not representable in
    /// `f64` and would otherwise be written as exactly `0`. Only reported
    /// p-values are floored; `beta`, `standard_error`, and `test_statistic`
    /// stay exact so the true p-value remains recoverable.
    pub output_min_p: Option<f64>,
    /// Preflight gate threshold on the **covariate-adjusted** correlation p: skip
    /// the regression for a pair whose adjusted `p >= T`. `None` => term disabled
    /// (the default).
    ///
    /// The strongest of the three terms, and the one to reach for first. Measured
    /// on a large biobank-scale binary-trait matrix, Spearman rho against the logistic `p` it gates is
    /// **0.9930**, versus 0.9049 for the unadjusted correlation and 0.8845 for
    /// Fisher's exact. At a matched 3,564 declines it loses 2 findings where the
    /// Fisher statistic loses 152.
    ///
    /// Absent for every pair of a **covariate-free** run, where there is nothing to
    /// adjust for. Such a gate declines nothing at all rather than falling back to
    /// the marginal statistic (see [`Self::correlation_gate_unadjusted_p`]), which
    /// is why the resolved gate is recorded in run metadata.
    pub correlation_gate_adjusted_p: Option<f64>,
    /// Preflight gate threshold on the unadjusted Pearson correlation p. `None` =>
    /// term disabled (the default).
    ///
    /// The term that still works when there are no covariates: the unadjusted
    /// correlation needs only the raw cohort vectors, so it is present for
    /// effectively every pair. Weaker than the adjusted term when both are
    /// available (rho 0.9049 vs 0.9930), because it cannot see through confounding
    /// — which is the mechanism behind the Fisher screen's measured loss.
    pub correlation_gate_unadjusted_p: Option<f64>,
    /// Preflight gate threshold on the 2x2 Fisher's exact p. `None` => term
    /// disabled (the default).
    ///
    /// Applies only to binary-on-binary pairs; absent for everything else. The
    /// weakest of the three (rho 0.8845) and the statistic a screen
    /// gated on alone, which makes that screen lossy. Retained as a term
    /// because it is exact on small cell counts, where the normal-theory
    /// correlation p is least trustworthy.
    pub correlation_gate_fisher_p: Option<f64>,

    /// Output write mode. Also governs the run sidecar for `annotations.run_id`.
    pub write_mode: WriteMode,
    /// Rayon worker thread count (0 => library default).
    pub num_threads: usize,
    /// Run id, description, and tags persisted on the envelope. A
    /// `None` run id is generated at run start and echoed on the summary.
    pub annotations: RunAnnotations,
    /// Sample resident-memory/CPU during the run and emit the summary into run
    /// metadata (required for perf-vs-baseline).
    pub resource_profile_enabled: bool,
    /// Sampling interval for the resource profiler.
    pub resource_profile_interval_seconds: f64,
    /// Optional path to write the raw resource-profile time series parquet.
    pub resource_profile_output_timeseries: Option<String>,
}

impl PhenoAssocConfig {
    /// Effective minimum per-pair cohort size (floors at 3 so correlation and
    /// a two-parameter regression are at least defined).
    pub fn effective_min_samples(&self) -> usize {
        self.min_samples.unwrap_or(0).max(3)
    }

    /// Effective reporting floor for p-values.
    ///
    /// Single source of the default, so the engine, the metadata sidecar, and
    /// the CLI cannot disagree about which floor a run used. An out-of-range
    /// `output_min_p` falls back to the default rather than failing the run:
    /// the CLI and pyo3 layers validate the value up front, so reaching here
    /// with a bad one would mean an internal caller built the config directly.
    pub fn effective_p_value_floor(&self) -> PValueFloor {
        match self.output_min_p {
            Some(min_p) => PValueFloor::new(min_p).unwrap_or_default(),
            None => PValueFloor::default(),
        }
    }

    /// The preflight gate this run uses, with each term's threshold validated
    /// independently.
    ///
    /// # Out-of-range degrades that term to off, not to a default
    ///
    /// `effective_p_value_floor` degrades an out-of-range value **to the default**.
    /// This degrades it **to off**, and the difference is not an oversight to be
    /// tidied away for consistency: a p-value floor is a reporting detail, so
    /// substituting the default is harmless, whereas this gate *discards results*.
    /// Silently applying some default threshold to a run whose configured one was
    /// nonsense would drop rows the operator never asked to drop. A lossy filter
    /// must fail safe by not filtering.
    ///
    /// Per term rather than all-or-nothing, because the terms are independent
    /// filters: one unusable number should not silently disable a gate the operator
    /// configured two valid thresholds for. Dropping every term degrades to "gate
    /// off", which is the same fail-safe direction.
    ///
    /// Each term accepts `(0, 1]` — upper bound **inclusive**, unlike the floor's
    /// `(0, 1)`. `1.0` declines only an exactly-null statistic, which is the
    /// deliberate compute-and-report-without-gating setting.
    pub fn effective_correlation_gate(&self) -> CorrelationGate {
        CorrelationGate::new(
            valid_gate_threshold(self.correlation_gate_adjusted_p),
            valid_gate_threshold(self.correlation_gate_unadjusted_p),
            valid_gate_threshold(self.correlation_gate_fisher_p),
        )
    }
}

/// A gate threshold that is a usable probability in `(0, 1]`, else `None`.
///
/// Shared by the three terms so they cannot drift apart on what they accept — the
/// gate's OR semantics only mean anything if every term reads its threshold the
/// same way.
#[inline]
fn valid_gate_threshold(threshold: Option<f64>) -> Option<f64> {
    threshold.filter(|t| t.is_finite() && *t > 0.0 && *t <= 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A config whose gate reads only the adjusted term, at `threshold`.
    fn config_with_adjusted_gate(threshold: Option<f64>) -> PhenoAssocConfig {
        PhenoAssocConfig {
            correlation_gate_adjusted_p: threshold,
            ..config(None)
        }
    }

    fn config(output_min_p: Option<f64>) -> PhenoAssocConfig {
        PhenoAssocConfig {
            predictor_data_path: "p".into(),
            response_data_path: "r".into(),
            covariate_data_path: None,
            output_path: "o".into(),
            predictors: None,
            responses: None,
            covariate_list: None,
            sample_id_column: "person_id".into(),
            sample_set_id: "all_samples".into(),
            block_size: 512,
            min_samples: None,
            normalize_predictors: true,
            normalize_responses: true,
            logistic_ols_fallback: true,
            covariate_preflight_auto_remediate: false,
            allow_missing_covariates: false,
            output_min_p,
            correlation_gate_adjusted_p: None,
            correlation_gate_unadjusted_p: None,
            correlation_gate_fisher_p: None,
            write_mode: WriteMode::ErrorIfExists,
            num_threads: 0,
            annotations: RunAnnotations::default(),
            resource_profile_enabled: false,
            resource_profile_interval_seconds: 10.0,
            resource_profile_output_timeseries: None,
        }
    }

    /// Omitting the flag must floor at the default rather than leaving runs
    /// unfloored, since reporting a hard `0` is the defect being fixed.
    #[test]
    fn omitted_output_min_p_uses_the_default_floor() {
        assert_eq!(
            config(None).effective_p_value_floor().min_p(),
            PValueFloor::DEFAULT
        );
    }

    #[test]
    fn explicit_output_min_p_is_honored() {
        assert_eq!(config(Some(1e-50)).effective_p_value_floor().min_p(), 1e-50);
    }

    /// The CLI and pyo3 layers reject out-of-range values, so an invalid one
    /// here means an internal caller built the config directly. Degrade to the
    /// default rather than panicking or silently disabling the floor.
    #[test]
    fn out_of_range_output_min_p_degrades_to_the_default() {
        for bad in [0.0, -1.0, 1.0, 2.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                config(Some(bad)).effective_p_value_floor().min_p(),
                PValueFloor::DEFAULT,
                "{bad} must fall back to the default floor"
            );
        }
    }

    /// Off is the default, and off must mean the gate is never consulted — not
    /// "every term compared against 1.0". An enabled gate here would make every
    /// run pay for a feature it did not ask for.
    #[test]
    fn an_omitted_gate_threshold_leaves_the_gate_off() {
        assert!(!config(None).effective_correlation_gate().is_enabled());
        assert_eq!(
            config(None).effective_correlation_gate(),
            CorrelationGate::disabled()
        );
    }

    #[test]
    fn each_gate_term_is_honored_independently() {
        let config = PhenoAssocConfig {
            correlation_gate_adjusted_p: Some(0.10),
            correlation_gate_unadjusted_p: Some(0.20),
            correlation_gate_fisher_p: Some(0.30),
            ..config(None)
        };
        assert_eq!(
            config.effective_correlation_gate(),
            CorrelationGate::new(Some(0.10), Some(0.20), Some(0.30)),
            "the three thresholds must not be conflated or reordered"
        );
    }

    /// The deliberate counterpart to
    /// `out_of_range_output_min_p_degrades_to_the_default` directly above, and the
    /// reason the two accessors differ.
    ///
    /// A p-value floor is a reporting detail, so degrading a bad one to the
    /// default is harmless. This gate *discards rows*, so degrading a bad
    /// threshold to some default would drop results the operator never asked to
    /// drop. A lossy filter fails safe by not filtering. Anyone "fixing" this for
    /// consistency with its neighbour fails here.
    #[test]
    fn an_out_of_range_gate_threshold_degrades_to_off_not_to_a_default() {
        for bad in [0.0, -1.0, 1.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                config_with_adjusted_gate(Some(bad)).effective_correlation_gate(),
                CorrelationGate::disabled(),
                "{bad} must disable the term rather than substituting a default"
            );
        }
        // 1.0 is IN range, unlike for the floor: it declines only an exactly-null
        // statistic, which is how a candidate threshold's loss rate gets measured
        // on real data before anyone gates on it.
        assert_eq!(
            config_with_adjusted_gate(Some(1.0)).effective_correlation_gate(),
            CorrelationGate::new(Some(1.0), None, None),
            "1.0 is the compute-but-never-gate setting, not an invalid value"
        );
    }

    /// Validation is **per term**: one unusable number must not take down the terms
    /// beside it.
    ///
    /// The alternative — reject the whole gate if any term is out of range — reads
    /// as the more cautious choice but is strictly worse. The operator asked for
    /// three filters and supplied two usable ones; silently running with none of
    /// them changes the result set far more than running with the two that parse.
    /// Both readings fail safe in the same direction (fewer rows dropped, never
    /// more), so the tie breaks toward honouring what was actually expressible.
    #[test]
    fn one_out_of_range_term_does_not_disable_the_others() {
        let gate = PhenoAssocConfig {
            correlation_gate_adjusted_p: Some(0.10),
            correlation_gate_unadjusted_p: Some(f64::NAN),
            correlation_gate_fisher_p: Some(0.30),
            ..config(None)
        }
        .effective_correlation_gate();
        assert_eq!(
            gate,
            CorrelationGate::new(Some(0.10), None, Some(0.30)),
            "the two valid terms survive and the unusable one is dropped"
        );
        assert!(gate.is_enabled());
    }
}
