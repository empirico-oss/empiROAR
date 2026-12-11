//! GWAS run metadata payload.
//!
//! [`gwas_run_report`] turns what a finished run observed into the
//! [`RunReport`] its [`empiroar_runtime::run_metadata::RunSession`] writes;
//! [`GwasRunMetadata::without_results`] is the payload of a run that produced
//! none.

use serde::{Deserialize, Serialize};

use empiroar_repos::sample_intersection::GlobalSampleIntersection;
use empiroar_runtime::run_metadata::RunKind;

use crate::resolved_strategy::ResolvedGwasStrategy;
use timings::failed_sample_sets_with_timings;

/// Input file paths for GWAS run
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GwasInputs {
    /// Path to genetic data
    pub genetic_data_path: String,
    /// Path to phenotype data
    pub phenotype_data_path: String,
    /// Optional path to covariate data
    pub covariate_data_path: Option<String>,
    /// Output path
    pub output_path: String,
    /// Variant lists the run read, one entry per analysis sample set.
    /// Omitted when no list was supplied. An older sidecar has no field.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub variant_list_sources: Vec<empiroar_identity::variant_source::VariantListSourceProvenance>,
}

/// GWAS run parameters
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GwasParameters {
    /// Number of threads used
    pub num_threads: usize,
    /// Block size (variants per block)
    pub block_size: usize,
    /// Minimum cell count threshold
    pub min_cell_count_threshold: u32,
    /// Firth regression p-value threshold
    pub firth_threshold: f64,
    /// Trait type (binary/quantitative or None for auto-detect)
    pub trait_type: Option<String>,
    /// Partition columns for output
    pub partition_columns: Option<Vec<String>>,
    /// Write mode for partitioned output
    pub write_mode: String,
    /// List of specific covariates used
    pub covariate_list: Option<Vec<String>>,
    /// Target chromosomes processed
    pub chromosomes: Vec<String>,
    /// Whether consistent test type across sample sets is enabled
    pub consistent_test_type_across_sample_sets: bool,
    /// MCC threshold for consistent test type eligibility
    pub consistent_test_type_mcc_threshold: u32,
    /// MAC threshold for consistent test type eligibility
    pub consistent_test_type_mac_threshold: u32,
    /// P-value threshold for consistent test type propagation
    pub consistent_test_type_p_threshold: f64,
    /// Called min cell count a row needs to trigger the consistent-test-type
    /// pass. Absent on a document written before the flag: that run used
    /// `min_cell_count_threshold`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consistent_test_type_trigger_mcc: Option<u32>,
    /// Optional lower bound for row-level effective MAC.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_effective_mac_filter: Option<u32>,
    /// Optional upper bound for row-level effective MAC.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_effective_mac_filter: Option<u32>,
    /// Whether SPA was selected for this run's binary score rows.
    #[serde(default)]
    pub spa_enabled: bool,
    /// `--binary-correction`: `firth`, `spa`, or `none`. Absent
    /// on a document written before the flag. Those runs applied Firth when
    /// `firth_threshold > 0` and SPA was off, and SPA when `spa_enabled`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary_correction: Option<crate::binary_correction::BinaryCorrection>,
    /// SPA trigger p-value threshold in (0, 1); maps to `spa_z_threshold` at runtime.
    /// Correction is attempted when `|z|` meets that threshold. Fisher replaces
    /// it when the row is within both `fet_max_mac` and `fet_max_emcc`.
    #[serde(default = "default_spa_pthresh")]
    pub spa_pthresh: f64,
    /// Inclusive effective minor allele count ceiling of the sparse-correction
    /// Fisher route, shared by SPA and Firth. The count is `min(ALT, REF)` on
    /// the emitted contingency table. `0` disables the route. Absent on a
    /// document written before the inclusive rule, which recorded the strict
    /// per-correction ceilings below instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fet_max_mac: Option<u32>,
    /// Inclusive expected-min-cell ceiling paired with `fet_max_mac`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fet_max_emcc: Option<f64>,
    /// Strict ceilings a document written before the inclusive rule recorded:
    /// Fisher replaced the correction only when MAC < `*_mac` and expected
    /// min cell < `*_emcc`. Read back and kept; a new run writes none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spa_fisher_below_mac: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spa_fisher_below_emcc: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub firth_fisher_below_mac: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub firth_fisher_below_emcc: Option<u32>,
    /// Whether samples with incomplete used covariates were dropped rather than
    /// treated as an error. Absent on older metadata rows.
    #[serde(default)]
    pub allow_missing_covariates: bool,
    /// Whether a requested pair with no LOCO offset partition was recorded
    /// as `loco_skip` rather than failing the run. `None` on older metadata
    /// rows, which recorded every such pair as `loco_skip`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_missing_loco_offsets: Option<bool>,
    /// Global case-count threshold. Absent when the gate was off.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_case_count: Option<u32>,
    /// Per-sample-set overrides, including a 0 that disables the gate.
    /// `BTreeMap` so the JSON key order is stable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_case_count_overrides: Option<std::collections::BTreeMap<String, u32>>,
    /// Global control-count threshold. Absent when that side was off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_control_count: Option<u32>,
    /// Per-sample-set control overrides. An override of 0 disables that side
    /// for the sample set. Absent when no override was set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_control_count_overrides: Option<std::collections::BTreeMap<String, u32>>,
    /// Logical column names this run wrote, in catalog order, partition keys
    /// included. Absent means every column this empiroar version writes, so a
    /// default run stays comparable after the catalog grows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_columns: Option<Vec<String>>,
    /// Formula stored on a converged Firth row. A new document writes
    /// `"lrt"`. An absent field deserializes as `"wald"`.
    #[serde(default = "default_firth_se_wald")]
    pub firth_se: String,
    /// Carrier count (hets + alternate homozygotes, not MAC) at or above which
    /// a binary phenotype-major task was one variant. One phenotype in the
    /// block counts carriers in that phenotype's cohort. Two or more share the
    /// block mask. Absent on a document written before the carrier-count
    /// planner, which sliced each block uniformly and isolated no variant. A
    /// document this version writes records 1000 when the flag is omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub common_carrier_threshold: Option<u64>,
    /// Quantitative complete-sample floor. Absent on a document written
    /// before the floor was recorded, which used a hardcoded floor of 10.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_qt_samples: Option<u32>,
}

fn default_firth_se_wald() -> String {
    "wald".to_string()
}

fn default_spa_pthresh() -> f64 {
    0.05
}

/// One ancestry whose every requested binary phenotype was gated.
///
/// `n_pairs` is the number of requested binary phenotypes the gate declined
/// in that ancestry. A quantitative id is not a pair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GatedSampleSet {
    pub sample_set_id: String,
    pub n_pairs: u32,
}

/// Analysis-specific payload for a GWAS run (envelope header is shared).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GwasRunMetadata {
    /// Global sample intersection: before/after counts across data sources
    pub global_sample_intersection: GlobalSampleIntersection,
    /// Input file paths
    pub inputs: GwasInputs,
    /// Run parameters
    pub parameters: GwasParameters,
    /// Total number of result rows across all sample sets
    pub total_results_count: u64,
    /// Number of variants entering analysis after global selection filters
    /// (target variants/chromosomes/intervals), before per-sample-set QC.
    pub variants_processed_count: u64,
    /// List of phenotype IDs processed
    pub phenotype_ids_processed: Vec<String>,
    /// List of sample set IDs processed
    pub sample_set_ids: Vec<String>,
    /// Total number of result files written
    pub results_file_count: u64,
    /// Per-sample-set metadata
    pub sample_sets: Vec<SampleSetMetadata>,
    /// Run-level error summary keyed by `GwasWorkUnit`
    /// (sample_set, phenotype, chromosome). Three disposition-typed
    /// arrays (`exceptions[]`, `failures[]`, `diagnostics[]`) plus
    /// derived totals. `None` on a clean run with nothing planned.
    pub error_summary: Option<super::entities::GwasErrorSummary>,
    /// Ancestries whose every requested binary phenotype was declined by
    /// the case or control gate, so the LOCO load was skipped. Absent when
    /// no ancestry was fully gated. The per-pair diagnostics stay in
    /// `error_summary.diagnostics`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gated_sample_sets: Vec<GatedSampleSet>,
    /// Covariate IDs that were requested but not found / not finite in
    /// the input data. Run-wide, not scope-keyed; lives at the top
    /// level for parity with the WGR metadata shape.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dropped_covariates: Vec<String>,
    /// Optional variant filtering/QC provenance and counters
    #[serde(skip_serializing_if = "Option::is_none")]
    pub variant_filtering: Option<VariantFilteringMetadata>,
    /// Optional covariate-preflight summary (present only when the phase ran).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub covariate_preflight: Option<CovariatePreflightMetadata>,
    /// Run-level statement of which allele the emitted `beta`/OR/contingency
    /// counts are oriented to. One of `"minor_legacy"` (pre-marker runs,
    /// recovered via the deserialize default below -- effect allele was the
    /// cohort-minor/REGENIE-ALLELE1 allele), `"pending"` (transitional marker
    /// stamped in the window between the metadata field landing and this
    /// enablement flip; treat as an unknown-vintage orientation, not a
    /// guarantee), or `"alt"` (emit is ALT-oriented -- the current value).
    /// Absent on deserialize (older metadata.json) resolves to
    /// `"minor_legacy"` via `default_orientation_sentinel` so old outputs
    /// are identifiable rather than silently assumed ALT-oriented.
    #[serde(default = "default_orientation_sentinel")]
    pub effect_allele_orientation: String,
    /// Resolved statistical path and the flags that did not affect it.
    /// Absent on a document written before this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_strategy: Option<ResolvedGwasStrategy>,
    /// The phenotype slice width chosen before the scan, the slices the scan
    /// ran, and the peak it sampled. Absent exactly when neither
    /// `--phenotype-batch-size` nor `--memory-budget` was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduling: Option<SchedulingMetadata>,
    /// Display text of the error that ended a `status = failed` run. Absent
    /// on a run that finished and on a document written before this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
}

/// Sidecar identity of a GWAS run: `metadata/gwas_run__{run_id}.jsonl`.
pub const GWAS_RUN: RunKind = RunKind::new("gwas", "gwas_run");

impl GwasRunMetadata {
    /// Payload of a run that wrote no results: the failed document, or a run
    /// whose every partition already existed. A sliced run's scheduling
    /// holds only the decision `settings` carries.
    pub fn without_results(settings: GwasRunSettings) -> Self {
        Self::without_results_with_timings(settings, &[], None)
    }

    /// Failed payload that still carries phenotype-chunk timings.
    ///
    /// `session.fail` writes `status` itself, so this payload only needs the
    /// timings on `sample_sets`. The rows use the same `phenotype_timings_for`
    /// filter as a finished report. A failure before prepare has no inputs
    /// and no timings, which is the empty document [`Self::without_results`]
    /// already writes. A sample set with timings and no matching input still
    /// gets a row, so a scored phenotype is not dropped.
    pub fn without_results_with_timings(
        settings: GwasRunSettings,
        sample_set_inputs: &[SampleSetInput],
        phenotype_chunk_seconds: Option<
            &std::collections::HashMap<String, std::collections::HashMap<String, f64>>,
        >,
    ) -> Self {
        let GwasRunSettings {
            output_root,
            paths,
            processing,
            output,
            consistent_test_type,
            resolved_strategy,
            scheduling,
        } = settings;
        let sample_sets =
            failed_sample_sets_with_timings(sample_set_inputs, phenotype_chunk_seconds);
        let sample_set_ids = sample_sets
            .iter()
            .map(|sample_set| sample_set.sample_set_id.clone())
            .collect();
        Self {
            global_sample_intersection: GlobalSampleIntersection::default(),
            inputs: paths.into_inputs(output_root),
            parameters: GwasParameters::new(processing, output, consistent_test_type, None),
            total_results_count: 0,
            variants_processed_count: 0,
            phenotype_ids_processed: Vec::new(),
            sample_set_ids,
            results_file_count: 0,
            sample_sets,
            error_summary: None,
            gated_sample_sets: Vec::new(),
            dropped_covariates: Vec::new(),
            variant_filtering: None,
            covariate_preflight: None,
            effect_allele_orientation: EFFECT_ALLELE_ORIENTATION_ALT.to_string(),
            resolved_strategy,
            scheduling: scheduling.map(|estimated| SchedulingMetadata::new(estimated, None, None)),
            error_message: None,
        }
    }

    /// This payload as the document of a run that `error` ended.
    pub(crate) fn failed_with(self, error: &dyn std::fmt::Display) -> Self {
        Self {
            error_message: Some(error.to_string()),
            ..self
        }
    }
}

/// `effect_allele_orientation` for runs written before the marker existed
/// (recovered via the deserialize default). Emitted effects are cohort-minor
/// (REGENIE ALLELE1) oriented.
pub(crate) const EFFECT_ALLELE_ORIENTATION_LEGACY: &str = "minor_legacy";
/// `effect_allele_orientation` stamped transitionally, before every emit path was
/// ALT-oriented. The current writer does not write it. Replay discover does not
/// read this field.
#[cfg(test)]
pub(crate) const EFFECT_ALLELE_ORIENTATION_PENDING: &str = "pending";
/// `effect_allele_orientation` once all emit paths are ALT-oriented.
pub(crate) const EFFECT_ALLELE_ORIENTATION_ALT: &str = "alt";

/// Deserialize default for [`GwasRunMetadata::effect_allele_orientation`] on
/// legacy metadata.json files written before this field existed. Such runs
/// predate the ALT re-orientation seam entirely, so their emitted effects are
/// cohort-minor (REGENIE ALLELE1) oriented -- `"minor_legacy"` flags them as
/// distinct from both `"pending"` and `"alt"`.
fn default_orientation_sentinel() -> String {
    EFFECT_ALLELE_ORIENTATION_LEGACY.to_string()
}

mod qc;
mod scheduling;
mod strategy;
mod summary;
mod timings;
#[cfg(test)]
#[path = "metadata/timings_tests.rs"]
mod timings_tests;

pub use qc::{
    build_default_input, build_multi_ancestry_inputs, finalize_variant_filtering_metadata,
    CovariatePreflightMetadata, CovariatePreflightRemediation, RowEffectiveMacFilterStatsMetadata,
    SampleSetInput, SampleSetInputSpec, SampleSetVariantQcMetadata, VariantFilteringMetadata,
    VariantQcFilterStatsMetadata, VariantQcThresholdsMetadata,
};
pub use scheduling::{
    BudgetEstimate, SchedulingEstimate, SchedulingExecuted, SchedulingMetadata, SchedulingObserved,
    SliceWidthSource,
};
pub use strategy::{
    ConsistentTestTypeConfig, GwasInputPaths, GwasMetadataInputs, GwasOutputConfig,
    GwasProcessingParams, GwasReporting, GwasRunArtifacts, GwasRunMetrics, GwasRunSettings,
};
pub use timings::{gwas_run_report, PhenotypeTiming, SampleSetMetadata};
