//! Config-derived settings recorded before any input is opened.
//!
//! Paths, processing parameters, output layout, and the consistent-test-type
//! config fold into [`GwasRunSettings`]. [`GwasParameters::new`] is the only
//! constructor of the sidecar parameter object.

use empiroar_identity::variant_source::VariantListSourceProvenance;
use empiroar_repos::sample_intersection::GlobalSampleIntersection;
use empiroar_runtime::run_metadata::ResourceProfileSummary;
use empiroar_storage::WriteMode;

use super::qc::{CovariatePreflightMetadata, SampleSetInput, VariantFilteringMetadata};
use super::{GatedSampleSet, GwasInputs, GwasParameters};
use crate::resolved_strategy::ResolvedGwasStrategy;

/// Input file paths recorded in the payload.
#[derive(Debug, Clone)]
pub struct GwasInputPaths {
    pub genetic_data_path: String,
    pub phenotype_data_path: String,
    pub covariate_data_path: Option<String>,
    /// Resolved variant lists, one entry per analysis sample set. Empty when
    /// the run supplied no list. A failure before inputs open still carries
    /// the cohort-level CLI entry that settings snapshotted; prepare replaces
    /// that entry with the per-sample-set resolution once inputs open.
    pub variant_list_sources: Vec<VariantListSourceProvenance>,
}

impl GwasInputPaths {
    pub(super) fn into_inputs(self, output_path: String) -> GwasInputs {
        GwasInputs {
            genetic_data_path: self.genetic_data_path,
            phenotype_data_path: self.phenotype_data_path,
            covariate_data_path: self.covariate_data_path,
            output_path,
            variant_list_sources: self.variant_list_sources,
        }
    }
}

/// Processing parameters that drive null-model fitting, block sizing,
/// and Firth fallback gating.
#[derive(Debug, Clone)]
pub struct GwasProcessingParams {
    pub num_threads: usize,
    pub block_size: usize,
    pub min_cell_count_threshold: u32,
    pub firth_threshold: f64,
    pub trait_type: Option<String>,
    pub min_effective_mac_filter: Option<u32>,
    pub max_effective_mac_filter: Option<u32>,
    pub spa_enabled: bool,
    pub binary_correction: crate::binary_correction::BinaryCorrection,
    pub spa_pthresh: f64,
    pub fet_max_mac: u32,
    pub fet_max_emcc: f64,
    pub allow_missing_covariates: bool,
    pub allow_missing_loco_offsets: bool,
    /// `"lrt"` on a new run. `"wald"` is the token an older sidecar stored.
    pub firth_se: String,
    pub min_case_count: Option<u32>,
    pub min_case_count_overrides: Option<std::collections::BTreeMap<String, u32>>,
    pub min_control_count: Option<u32>,
    pub min_control_count_overrides: Option<std::collections::BTreeMap<String, u32>>,
    /// Carrier count at or above which a binary task is one variant. One
    /// phenotype counts its cohort; two or more share the block mask.
    pub common_carrier_threshold: u64,
    /// Quantitative complete-sample floor. Always present on a new run.
    pub min_qt_samples: u32,
}

impl Default for GwasProcessingParams {
    fn default() -> Self {
        Self {
            num_threads: 1,
            block_size: 1000,
            min_cell_count_threshold: crate::run::defaults::GWAS_MIN_CELL_COUNT,
            firth_threshold: crate::run::defaults::GWAS_FIRTH_THRESHOLD,
            trait_type: None,
            min_effective_mac_filter: None,
            max_effective_mac_filter: None,
            spa_enabled: false,
            binary_correction: crate::binary_correction::BinaryCorrection::Firth,
            spa_pthresh: 0.05,
            fet_max_mac: crate::run::defaults::GWAS_FET_MAX_MAC,
            fet_max_emcc: crate::run::defaults::GWAS_FET_MAX_EMCC,
            allow_missing_covariates: false,
            allow_missing_loco_offsets: false,
            firth_se: "lrt".to_string(),
            min_case_count: None,
            min_case_count_overrides: None,
            min_control_count: None,
            min_control_count_overrides: None,
            common_carrier_threshold: 1000,
            min_qt_samples: empiroar_core::phenotype::QUANTITATIVE_SAMPLE_FLOOR_DEFAULT,
        }
    }
}

/// Output configuration: partition columns, write mode, target chromosomes,
/// and the columns the run wrote.
#[derive(Debug, Clone)]
pub struct GwasOutputConfig {
    pub partition_columns: Option<Vec<String>>,
    pub write_mode: WriteMode,
    pub chromosomes: Vec<String>,
    /// [`crate::results_repo::GwasOutputSchema::recorded_columns`]: `None` for
    /// the full catalog.
    pub output_columns: Option<Vec<String>>,
}

/// Cross-ancestry "consistent test type" feature configuration.
#[derive(Debug, Clone)]
pub struct ConsistentTestTypeConfig {
    pub enabled: bool,
    pub mcc_threshold: u32,
    pub mac_threshold: u32,
    pub p_threshold: f64,
    pub trigger_mcc: u32,
}

impl Default for ConsistentTestTypeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mcc_threshold: 10,
            mac_threshold: 400,
            p_threshold: 0.05,
            trigger_mcc: crate::run::defaults::GWAS_CONSISTENT_TEST_TYPE_TRIGGER_MCC,
        }
    }
}

/// Run-level counters and the compute window that bounds per-sample-set
/// timing sanity checks. The envelope `duration_seconds` is the session's.
#[derive(Debug, Clone, Default)]
pub struct GwasRunMetrics {
    pub compute_seconds: f64,
    pub variants_processed_count: u64,
}

/// Runtime-derived artifacts that get folded into the metadata: stats
/// from the counting repo, per-sample-set timing snapshots, file count
/// overrides from the staging repo, and the per-sample-set inputs.
#[derive(Debug, Clone)]
pub struct GwasRunArtifacts {
    pub run_stats: crate::results_repo::RunStats,
    pub sample_set_inputs: Vec<SampleSetInput>,
    pub sample_set_timings: Option<std::collections::HashMap<String, f64>>,
    /// Summed per-task elapsed (worker) seconds of binary phenotype-major
    /// scoring tasks, keyed by sample set then phenotype. A phenotype that
    /// occupied every worker reports about `num_threads` times its wall time.
    /// `None` when the runner did not record chunk timings.
    pub phenotype_chunk_seconds:
        Option<std::collections::HashMap<String, std::collections::HashMap<String, f64>>>,
    pub compacted_file_counts: Option<std::collections::HashMap<String, u64>>,
}

/// Reporting-side data: optional resource profile, covariate inventory,
/// variant-filtering provenance, the error summary, and the executed slices.
#[derive(Debug, Clone, Default)]
pub struct GwasReporting {
    pub resource_profile: Option<ResourceProfileSummary>,
    pub covariate_list: Option<Vec<String>>,
    pub dropped_covariates: Vec<String>,
    pub variant_filtering: Option<VariantFilteringMetadata>,
    pub covariate_preflight: Option<CovariatePreflightMetadata>,
    pub error_summary: Option<crate::entities::GwasErrorSummary>,
    pub gated_sample_sets: Vec<GatedSampleSet>,
    /// The slices the scan ran; `None` when no scan completed a slice.
    pub executed_slices: Option<super::SchedulingExecuted>,
}

/// The config-derived part of the payload, known before any input is opened,
/// and the slice width decision made before the session runs.
#[derive(Debug, Clone)]
pub struct GwasRunSettings {
    pub output_root: String,
    pub paths: GwasInputPaths,
    pub processing: GwasProcessingParams,
    pub output: GwasOutputConfig,
    pub consistent_test_type: ConsistentTestTypeConfig,
    /// Strategy resolved from the same config. `None` in tests that construct
    /// settings by hand; a production run always sets it.
    pub resolved_strategy: Option<ResolvedGwasStrategy>,
    /// The slice width a `--phenotype-batch-size` or `--memory-budget` run
    /// chose before its scan. Set once that decision is made, after the
    /// budget opened its inputs; `None` for a one-pass run.
    pub scheduling: Option<super::SchedulingEstimate>,
}

/// Everything a finished run observed, composed once by the runner and
/// handed to [`gwas_run_report`].
#[derive(Debug, Clone)]
pub struct GwasMetadataInputs {
    pub settings: GwasRunSettings,
    pub metrics: GwasRunMetrics,
    pub artifacts: GwasRunArtifacts,
    pub reporting: GwasReporting,
    pub global_sample_intersection: GlobalSampleIntersection,
}

impl GwasParameters {
    /// The parameter object a sidecar would write for `settings` before any
    /// input is opened. The configured covariate list is `None` here; a
    /// finished run fills it from the columns the covariate file had.
    pub fn from_settings(settings: GwasRunSettings) -> Self {
        let GwasRunSettings {
            processing,
            output,
            consistent_test_type,
            ..
        } = settings;
        Self::new(processing, output, consistent_test_type, None)
    }

    pub(crate) fn new(
        processing: GwasProcessingParams,
        output: GwasOutputConfig,
        consistent_test_type: ConsistentTestTypeConfig,
        covariate_list: Option<Vec<String>>,
    ) -> Self {
        Self {
            num_threads: processing.num_threads,
            block_size: processing.block_size,
            min_cell_count_threshold: processing.min_cell_count_threshold,
            firth_threshold: processing.firth_threshold,
            trait_type: processing.trait_type,
            partition_columns: output.partition_columns,
            write_mode: output.write_mode.to_string(),
            covariate_list,
            chromosomes: output.chromosomes,
            consistent_test_type_across_sample_sets: consistent_test_type.enabled,
            consistent_test_type_mcc_threshold: consistent_test_type.mcc_threshold,
            consistent_test_type_mac_threshold: consistent_test_type.mac_threshold,
            consistent_test_type_p_threshold: consistent_test_type.p_threshold,
            consistent_test_type_trigger_mcc: Some(consistent_test_type.trigger_mcc),
            min_effective_mac_filter: processing.min_effective_mac_filter,
            max_effective_mac_filter: processing.max_effective_mac_filter,
            spa_enabled: processing.spa_enabled,
            binary_correction: Some(processing.binary_correction),
            spa_pthresh: processing.spa_pthresh,
            fet_max_mac: Some(processing.fet_max_mac),
            fet_max_emcc: Some(processing.fet_max_emcc),
            spa_fisher_below_mac: None,
            spa_fisher_below_emcc: None,
            firth_fisher_below_mac: None,
            firth_fisher_below_emcc: None,
            allow_missing_covariates: processing.allow_missing_covariates,
            allow_missing_loco_offsets: Some(processing.allow_missing_loco_offsets),
            output_columns: output.output_columns,
            firth_se: processing.firth_se,
            min_case_count: processing.min_case_count,
            min_case_count_overrides: processing.min_case_count_overrides,
            min_control_count: processing.min_control_count,
            min_control_count_overrides: processing.min_control_count_overrides,
            common_carrier_threshold: Some(processing.common_carrier_threshold),
            min_qt_samples: Some(processing.min_qt_samples),
        }
    }
}

#[cfg(test)]
mod case_count_payload_tests {
    use super::super::*;
    use super::*;
    use crate::entities::{GwasErrorKind, GwasErrorPayload, GwasWorkUnit};
    use empiroar_core::phenotype::ThresholdSource;
    use std::sync::Arc;

    /// The published schema is owned by another agent. This pins the Rust
    /// payload the sidecar writes: kind, closed case-count fields, and the
    /// detail string, without a schema round-trip.
    #[test]
    fn insufficient_cases_payload_serializes_the_closed_gate_fields() {
        let mut builder: empiroar_runtime::run_errors::SummaryBuilder<
            GwasWorkUnit,
            GwasErrorKind,
            GwasErrorPayload,
        > = empiroar_runtime::run_errors::SummaryBuilder::new();
        builder.record_diagnostic(
            GwasWorkUnit::new(Arc::from("AFR"), Arc::from("rare"), Arc::from("chr1")),
            GwasErrorKind::InsufficientCases,
            GwasErrorPayload::CaseCountGate {
                n_cases: 3,
                n_controls: 840,
                threshold: Some(10),
                threshold_source: Some(ThresholdSource::Override),
                gate: Some(empiroar_core::phenotype::BinaryCountGateSide::Case),
                min_control_count: None,
                min_control_count_source: None,
            },
            Some(
                "Insufficient cases (n_cases=3 < min_case_count=10 from override; n_controls=840)"
                    .to_string(),
            ),
        );
        let summary = builder
            .with_work_units_planned(1)
            .with_work_units_with_results(0)
            .finish();
        let json = serde_json::to_value(&summary).unwrap();
        let record = &json["diagnostics"][0];
        assert_eq!(record["kind"], "insufficient_cases");
        assert_eq!(record["payload"]["payload_kind"], "case_count_gate");
        assert_eq!(record["payload"]["n_cases"], 3);
        assert_eq!(record["payload"]["n_controls"], 840);
        assert_eq!(record["payload"]["threshold"], 10);
        assert_eq!(record["payload"]["threshold_source"], "override");
        assert_eq!(
            record["example_detail"],
            "Insufficient cases (n_cases=3 < min_case_count=10 from override; n_controls=840)"
        );
        assert!(json.get("failures").is_none());

        let mut processing = GwasProcessingParams::default();
        let unset = GwasParameters::new(
            processing.clone(),
            GwasOutputConfig {
                partition_columns: None,
                write_mode: empiroar_storage::WriteMode::ErrorIfExists,
                chromosomes: Vec::new(),
                output_columns: None,
            },
            ConsistentTestTypeConfig::default(),
            None,
        );
        let unset_json = serde_json::to_value(&unset).unwrap();
        assert!(unset_json.get("min_case_count").is_none());
        assert!(unset_json.get("min_case_count_overrides").is_none());

        processing.min_case_count = Some(10);
        processing.min_case_count_overrides =
            Some(std::collections::BTreeMap::from([("AFR".to_string(), 0)]));
        let set = GwasParameters::new(
            processing,
            GwasOutputConfig {
                partition_columns: None,
                write_mode: empiroar_storage::WriteMode::ErrorIfExists,
                chromosomes: Vec::new(),
                output_columns: None,
            },
            ConsistentTestTypeConfig::default(),
            None,
        );
        let set_json = serde_json::to_value(&set).unwrap();
        assert_eq!(set_json["min_case_count"], 10);
        assert_eq!(set_json["min_case_count_overrides"]["AFR"], 0);
    }
}
