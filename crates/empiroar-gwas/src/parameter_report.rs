//! Resolved-parameter report for a GWAS invocation.
//!
//! Provenance is the occurrence set captured at the CLI or Python boundary.
//! A value that equals a documented default is still explicit when that name
//! is in the set. An empty set, the contract for a Rust-constructed
//! [`GwasConfig`], records every entry as default except
//! `consistent_test_type_p_threshold`, which is derived from `firth_threshold`
//! unless the operator passed it.
//!
//! Report names are the `analysis_specific.parameters` and
//! `analysis_specific.inputs` keys, plus the operator flags that do not land
//! in those objects. `return_results_in_memory` is an internal switch and is
//! absent. Annotation fields are absent. `num_threads` is included; its
//! occurrence name is `threads`, which the occurrence extractor excludes, so
//! the boundary sets [`GwasInvocation::threads_explicit`] beside the set.
//! `variant_list` records a path or the token `inline`, plus the loaded
//! count. The count is the id allowlist from prepare's one
//! `SampleSetAllowlists` load, passed in as `variant_list_id_count`. The
//! report does not resolve the source: a second load here would re-read a
//! file the scan already loaded, and storing the ids on the config is the
//! copy this removes. A display-only report that has not prepared passes
//! `None` and records no numeric count. The occurrence extractor does not
//! carry the argument, so the boundary sets
//! [`GwasInvocation::variant_list_source`] beside the set. The report
//! classifies that string before anything is stored or logged.

use std::collections::BTreeSet;

use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterReportError, ParameterSource,
};
use serde_json::{json, Value};

use crate::run::GwasConfig;

/// Clap field ids that are not independent report entries.
///
/// Process flags and annotations are excluded.
/// `--memory-budget` is not an always-present entry: the report records
/// `memory_budget` only when a budget was given, so a run without the flag
/// keeps its sidecar, and a budgeted run that fails before its budget is
/// decided (no `scheduling`) still names its budget.
pub const REPORT_ALLOWLIST: &[&str] = &[
    "run_id",
    "description",
    "tags",
    "threads",
    "log",
    "no_log",
    "quiet",
    "low_mem",
    "results_buffer_size",
    "async_io",
    "loco_offsets",
    "loco",
    "deprecated_min_n_alt_alleles_filter",
    "deprecated_max_n_alt_alleles_filter",
    "deprecated_min_cell_count",
    "memory_budget",
];

/// Report names that are not clap ids.
///
/// `firth_se` is the stored width token. Every new sidecar records `lrt`.
/// `partition_columns` is the Hive layout the writer always fills.
pub const DOCUMENTED_NON_CLAP: &[&str] = &["firth_se", "partition_columns"];

/// A resolved GWAS config plus the boundary's occurrence set.
///
/// `GwasConfig` literals name every field, so the set is not stored on the
/// config. A constructed config that never saw a boundary uses
/// [`GwasInvocation::from_config`]: an empty set and `threads_explicit = false`.
#[derive(Debug, Clone)]
pub struct GwasInvocation {
    pub config: GwasConfig,
    /// Canonical field names the operator passed. Not compared to defaults.
    pub explicit: BTreeSet<String>,
    pub source: ParameterSource,
    /// `--threads` / the Python `threads` keyword. The occurrence extractor
    /// excludes `threads`, so this is recorded beside the set.
    pub threads_explicit: bool,
    /// `--output-schema-allow-partial`. `GwasOutputSchema` does not retain
    /// the flag, and the resolved column list is the same with or without it.
    pub output_schema_allow_partial: bool,
    /// Raw `--variant-list`. `None` means no list was supplied. The
    /// report classifies this before storing it: an existing file stays its
    /// path, anything else becomes `inline`. The parsed ids are never stored.
    /// The log banner prints the classified value.
    pub variant_list_source: Option<String>,
    /// Id count from prepare's one load. `None` on a display report that
    /// has not prepared: the count is omitted rather than loaded again.
    pub variant_list_id_count: Option<usize>,
}

impl GwasInvocation {
    /// Rust-constructed config: every report entry is default or derived.
    pub fn from_config(config: GwasConfig) -> Self {
        Self {
            config,
            explicit: BTreeSet::new(),
            source: ParameterSource::Cli,
            threads_explicit: false,
            output_schema_allow_partial: false,
            variant_list_source: None,
            variant_list_id_count: None,
        }
    }

    pub fn parameter_report(&self) -> Result<ParameterReport, ParameterReportError> {
        parameter_report_with_count(
            &self.config,
            &self.explicit,
            self.source,
            self.threads_explicit,
            self.output_schema_allow_partial,
            self.variant_list_source.as_deref(),
            self.variant_list_id_count,
        )
    }
}

/// Build the report. `explicit` is the occurrence set; membership decides
/// origin. `threads_explicit` covers the excluded `threads` flag.
/// `variant_list_source` is the raw `--variant-list` argument. The report
/// classifies it before the value is stored or logged.
///
/// `variant_list_id_count` is prepare's allowlist length. `None` omits the
/// numeric count: this function does not resolve the source.
pub fn parameter_report(
    config: &GwasConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
    output_schema_allow_partial: bool,
    variant_list_source: Option<&str>,
    variant_list_id_count: Option<usize>,
) -> Result<ParameterReport, ParameterReportError> {
    parameter_report_with_count(
        config,
        explicit,
        source,
        threads_explicit,
        output_schema_allow_partial,
        variant_list_source,
        variant_list_id_count,
    )
}

fn parameter_report_with_count(
    config: &GwasConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
    output_schema_allow_partial: bool,
    variant_list_source: Option<&str>,
    variant_list_count: Option<usize>,
) -> Result<ParameterReport, ParameterReportError> {
    let mut builder = ParameterReportBuilder::new();
    builder = push_inputs(builder, config, explicit, source)?;
    builder = push_parameters(
        builder,
        config,
        explicit,
        source,
        threads_explicit,
        output_schema_allow_partial,
        variant_list_source,
        variant_list_count,
    )?;
    builder.build()
}

fn push_inputs(
    mut builder: ParameterReportBuilder,
    config: &GwasConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    // Sidecar key is `genetic_data_path`; the clap id is `genetic_data`.
    builder = push(
        builder,
        "genetic_data_path",
        ParameterKind::Input,
        json!(config.genetic_data_path),
        explicit.contains("genetic_data"),
        source,
    )?;
    builder = push(
        builder,
        "phenotype_data_path",
        ParameterKind::Input,
        json!(config.phenotype_data_path),
        explicit.contains("phenotype_data"),
        source,
    )?;
    builder = push(
        builder,
        "covariate_data_path",
        ParameterKind::Input,
        json!(config.covariate_data_path),
        explicit.contains("covariate_data"),
        source,
    )?;
    builder = push(
        builder,
        "output_path",
        ParameterKind::Input,
        json!(config.output_path),
        explicit.contains("output"),
        source,
    )?;
    Ok(builder)
}

fn push_parameters(
    mut builder: ParameterReportBuilder,
    config: &GwasConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
    output_schema_allow_partial: bool,
    variant_list_source: Option<&str>,
    variant_list_count: Option<usize>,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let p = ParameterKind::Parameter;
    builder = push(
        builder,
        "num_threads",
        p,
        json!(config.num_threads),
        threads_explicit,
        source,
    )?;
    builder = push(
        builder,
        "block_size",
        p,
        json!(config.block_size),
        explicit.contains("block_size"),
        source,
    )?;
    builder = push(
        builder,
        "min_cell_count_threshold",
        p,
        json!(config.min_cell_count_threshold),
        explicit.contains("fet_min_cell_count"),
        source,
    )?;
    builder = push(
        builder,
        "firth_threshold",
        p,
        json!(config.firth_threshold),
        explicit.contains("firth_threshold"),
        source,
    )?;
    builder = push(
        builder,
        "trait_type",
        p,
        json!(config.trait_type),
        explicit.contains("trait_type"),
        source,
    )?;
    // Always written by the sidecar writer; not a clap field.
    builder = builder.defaulted(
        "partition_columns",
        p,
        json!(empiroar_storage::partition_columns::gwas_partition_column_names()),
    )?;
    builder = push(
        builder,
        "write_mode",
        p,
        json!(config.write_mode.to_string()),
        explicit.contains("write_mode"),
        source,
    )?;
    builder = push(
        builder,
        "covariate_list",
        p,
        json!(config.covariate_list),
        explicit.contains("covariates"),
        source,
    )?;
    builder = push(
        builder,
        "chromosomes",
        p,
        json!(config.chromosomes),
        explicit.contains("target_chromosomes"),
        source,
    )?;
    builder = push(
        builder,
        "consistent_test_type_across_sample_sets",
        p,
        json!(config.consistent_test_type_across_sample_sets),
        explicit.contains("consistent_test_type_across_sample_sets"),
        source,
    )?;
    builder = push(
        builder,
        "consistent_test_type_mcc_threshold",
        p,
        json!(config.consistent_test_type_mcc_threshold),
        explicit.contains("consistent_test_type_mcc"),
        source,
    )?;
    builder = push(
        builder,
        "consistent_test_type_mac_threshold",
        p,
        json!(config.consistent_test_type_mac_threshold),
        explicit.contains("consistent_test_type_mac"),
        source,
    )?;
    // Copied from firth_threshold only when the operator omitted the flag.
    // Passing the flag, even at the same numeric value, is explicit.
    if explicit.contains("consistent_test_type_p_threshold") {
        builder = builder.explicit(
            "consistent_test_type_p_threshold",
            p,
            json!(config.consistent_test_type_p_threshold),
            source,
        )?;
    } else {
        builder = builder.derived(
            "consistent_test_type_p_threshold",
            p,
            json!(config.consistent_test_type_p_threshold),
            ["firth_threshold"],
        )?;
    }
    builder = push(
        builder,
        "consistent_test_type_trigger_mcc",
        p,
        json!(config.consistent_test_type_trigger_mcc),
        explicit.contains("consistent_test_type_trigger_mcc"),
        source,
    )?;
    builder = push(
        builder,
        "min_effective_mac_filter",
        p,
        json!(config.min_effective_mac_filter),
        explicit.contains("min_effective_mac_filter"),
        source,
    )?;
    builder = push(
        builder,
        "max_effective_mac_filter",
        p,
        json!(config.max_effective_mac_filter),
        explicit.contains("max_effective_mac_filter"),
        source,
    )?;
    builder = push(
        builder,
        "binary_correction",
        p,
        json!(config.binary_correction),
        explicit.contains("binary_correction"),
        source,
    )?;
    builder = builder.derived(
        "spa_enabled",
        p,
        json!(config.runs_spa()),
        ["binary_correction", "trait_type"],
    )?;
    builder = push(
        builder,
        "spa_pthresh",
        p,
        json!(config.spa_pthresh),
        explicit.contains("spa_pthresh"),
        source,
    )?;
    builder = push(
        builder,
        "fet_max_mac",
        p,
        json!(config.fet_max_mac),
        explicit.contains("fet_max_mac"),
        source,
    )?;
    builder = push(
        builder,
        "fet_max_emcc",
        p,
        json!(config.fet_max_emcc),
        explicit.contains("fet_max_emcc"),
        source,
    )?;
    builder = push(
        builder,
        "common_carrier_threshold",
        p,
        json!(config.common_carrier_threshold),
        explicit.contains("common_carrier_threshold"),
        source,
    )?;
    builder = push(
        builder,
        "min_qt_samples",
        p,
        json!(config.quantitative_sample_floor.get()),
        explicit.contains("min_qt_samples"),
        source,
    )?;
    builder = push(
        builder,
        "allow_missing_covariates",
        p,
        json!(config.allow_missing_covariates),
        explicit.contains("allow_missing_covariates"),
        source,
    )?;
    builder = push(
        builder,
        "allow_missing_loco_offsets",
        p,
        json!(config.allow_missing_loco_offsets),
        explicit.contains("allow_missing_loco_offsets"),
        source,
    )?;
    builder = push(
        builder,
        "output_columns",
        p,
        json!(config.output_schema.recorded_columns()),
        explicit.contains("output_schema"),
        source,
    )?;
    builder = push(builder, "firth_se", p, json!("lrt"), false, source)?;
    builder = push(
        builder,
        "min_case_count",
        p,
        json!(config.case_count_gate.min_cases),
        explicit.contains("min_case_count"),
        source,
    )?;
    let overrides = if config.case_count_gate.case_overrides.is_empty() {
        Value::Null
    } else {
        json!(config
            .case_count_gate
            .case_overrides
            .iter()
            .map(|(id, value)| (id.clone(), *value))
            .collect::<std::collections::BTreeMap<_, _>>())
    };
    builder = push(
        builder,
        "min_case_count_overrides",
        p,
        overrides,
        explicit.contains("min_case_count_override"),
        source,
    )?;
    builder = push(
        builder,
        "min_control_count",
        p,
        json!(config.case_count_gate.min_controls),
        explicit.contains("min_control_count"),
        source,
    )?;
    let control_overrides = if config.case_count_gate.control_overrides.is_empty() {
        Value::Null
    } else {
        json!(config
            .case_count_gate
            .control_overrides
            .iter()
            .map(|(id, value)| (id.clone(), *value))
            .collect::<std::collections::BTreeMap<_, _>>())
    };
    builder = push(
        builder,
        "min_control_count_overrides",
        p,
        control_overrides,
        explicit.contains("min_control_count_override"),
        source,
    )?;

    // Operator parameters that do not land in GwasParameters.
    builder = push(
        builder,
        "prefetch_depth",
        p,
        json!(config.prefetch_depth),
        explicit.contains("prefetch_depth"),
        source,
    )?;
    builder = push(
        builder,
        "prefetch_read_concurrency",
        p,
        json!(config.prefetch_read_concurrency),
        explicit.contains("prefetch_read_concurrency"),
        source,
    )?;
    builder = push(
        builder,
        "phenotype_batch_size",
        p,
        match config.phenotype_slicing.explicit_width() {
            Some(size) => json!(size.get()),
            None => Value::Null,
        },
        explicit.contains("phenotype_batch_size"),
        source,
    )?;
    // No default exists: a budget is always the caller's, so it is explicit
    // even on a constructed config without an occurrence set.
    if let crate::run::PhenotypeSlicing::Budget(budget) = config.phenotype_slicing {
        builder = builder.explicit("memory_budget", p, json!(budget.to_string()), source)?;
    }
    builder = push(
        builder,
        "phenotype_list",
        p,
        json!(config.phenotype_plan.requested()),
        explicit.contains("phenotype_list") || explicit.contains("phenotypes"),
        source,
    )?;
    builder = push(
        builder,
        "loco_root",
        p,
        json!(config.loco_root_config.global_default),
        explicit.contains("loco_root"),
        source,
    )?;
    let mut loco_overrides: Vec<(String, String)> = config
        .loco_root_config
        .sample_set_overrides
        .iter()
        .map(|(id, path)| (id.clone(), path.clone()))
        .collect();
    loco_overrides.sort();
    builder = push(
        builder,
        "loco_root_override",
        p,
        json!(loco_overrides),
        explicit.contains("loco_root_override"),
        source,
    )?;
    builder = push(
        builder,
        "firth_sparse_mac_threshold",
        p,
        json!(config.firth_sparse_mac_threshold),
        explicit.contains("firth_sparse_mac_threshold"),
        source,
    )?;
    builder = push(
        builder,
        "always_fisher_exact",
        p,
        json!(matches!(
            config.fe_score_row_mode,
            crate::FeScoreRowMode::Always
        )),
        explicit.contains("always_fisher_exact"),
        source,
    )?;
    builder = push(
        builder,
        "covariate_preflight_auto_remediate",
        p,
        json!(config.covariate_preflight_auto_remediate),
        explicit.contains("covariate_preflight_auto_remediate"),
        source,
    )?;
    builder = push(
        builder,
        "sample_set_config",
        p,
        json!(config.sample_set_config_file),
        explicit.contains("sample_set_config"),
        source,
    )?;
    builder = push(
        builder,
        "sample_set",
        p,
        json!(config.cli_sample_sets),
        explicit.contains("sample_set"),
        source,
    )?;
    builder = push(
        builder,
        "working_dir",
        p,
        json!(config.working_dir),
        explicit.contains("working_dir"),
        source,
    )?;
    builder = push(
        builder,
        "resource_profile",
        p,
        json!(config.resource_profile_enabled),
        explicit.contains("resource_profile"),
        source,
    )?;
    builder = push(
        builder,
        "resource_profile_interval",
        p,
        json!(config.resource_profile_interval_seconds),
        explicit.contains("resource_profile_interval"),
        source,
    )?;
    builder = push(
        builder,
        "resource_profile_output_timeseries",
        p,
        json!(config.resource_profile_output_timeseries),
        explicit.contains("resource_profile_output_timeseries"),
        source,
    )?;
    builder = push(
        builder,
        "sample_id_column",
        p,
        json!(config.sample_id_column),
        explicit.contains("sample_id_column"),
        source,
    )?;
    // The pool the staging repository runs. An omitted flag is the capped
    // thread count, not JSON null. An explicit 0 is clamped to 1.
    let compaction_workers =
        crate::run::resolve_compaction_workers(config.num_threads, config.num_compaction_workers);
    builder = if explicit.contains("num_compaction_workers") {
        builder.explicit(
            "num_compaction_workers",
            p,
            json!(compaction_workers),
            source,
        )?
    } else {
        builder.derived(
            "num_compaction_workers",
            p,
            json!(compaction_workers),
            ["num_threads"],
        )?
    };
    let qc = &config.variant_qc_cli_policy.global_defaults;
    builder = push(
        builder,
        "min_mac",
        p,
        json!(qc.min_mac),
        explicit.contains("min_mac"),
        source,
    )?;
    builder = push(
        builder,
        "max_mac",
        p,
        json!(qc.max_mac),
        explicit.contains("max_mac"),
        source,
    )?;
    builder = push(
        builder,
        "min_maf",
        p,
        json!(qc.min_maf),
        explicit.contains("min_maf"),
        source,
    )?;
    builder = push(
        builder,
        "max_maf",
        p,
        json!(qc.max_maf),
        explicit.contains("max_maf"),
        source,
    )?;
    builder = push(
        builder,
        "max_missing",
        p,
        json!(qc.max_missingness),
        explicit.contains("max_missing"),
        source,
    )?;
    builder = push(
        builder,
        "variant_list",
        p,
        variant_list_report_value(
            logged_variant_list_source(variant_list_source.or(config.variant_list.as_deref())),
            variant_list_count,
        ),
        explicit.contains("variant_list"),
        source,
    )?;
    builder = push_sorted_pairs(
        builder,
        "min_mac_override",
        explicit.contains("min_mac_override"),
        source,
        config
            .variant_qc_cli_policy
            .sample_set_overrides
            .iter()
            .filter_map(|(id, qc)| qc.min_mac.map(|value| (id.clone(), json!(value)))),
    )?;
    builder = push_sorted_pairs(
        builder,
        "max_mac_override",
        explicit.contains("max_mac_override"),
        source,
        config
            .variant_qc_cli_policy
            .sample_set_overrides
            .iter()
            .filter_map(|(id, qc)| qc.max_mac.map(|value| (id.clone(), json!(value)))),
    )?;
    builder = push_sorted_pairs(
        builder,
        "min_maf_override",
        explicit.contains("min_maf_override"),
        source,
        config
            .variant_qc_cli_policy
            .sample_set_overrides
            .iter()
            .filter_map(|(id, qc)| qc.min_maf.map(|value| (id.clone(), json!(value)))),
    )?;
    builder = push_sorted_pairs(
        builder,
        "max_maf_override",
        explicit.contains("max_maf_override"),
        source,
        config
            .variant_qc_cli_policy
            .sample_set_overrides
            .iter()
            .filter_map(|(id, qc)| qc.max_maf.map(|value| (id.clone(), json!(value)))),
    )?;
    builder = push_sorted_pairs(
        builder,
        "max_missing_override",
        explicit.contains("max_missing_override"),
        source,
        config
            .variant_qc_cli_policy
            .sample_set_overrides
            .iter()
            .filter_map(|(id, qc)| qc.max_missingness.map(|value| (id.clone(), json!(value)))),
    )?;
    builder = push_sorted_pairs(
        builder,
        "variant_list_override",
        explicit.contains("variant_list_override"),
        source,
        config
            .variant_qc_cli_policy
            .sample_set_overrides
            .iter()
            .filter_map(|(id, qc)| {
                qc.variant_list_filter
                    .as_deref()
                    .map(|value| (id.clone(), logged_list_argument(Some(value))))
            }),
    )?;
    builder = push(
        builder,
        "meta_output_dir",
        p,
        json!(config.meta_output_dir),
        explicit.contains("meta_output_dir"),
        source,
    )?;
    builder = push(
        builder,
        "meta_method",
        p,
        json!(config.meta_method),
        explicit.contains("meta_method"),
        source,
    )?;
    builder = push(
        builder,
        "meta_min_cohorts",
        p,
        json!(config.meta_min_cohorts),
        explicit.contains("meta_min_cohorts"),
        source,
    )?;
    builder = push(
        builder,
        "meta_min_cohort_mcc",
        p,
        json!(config.meta_min_cohort_mcc),
        explicit.contains("meta_min_cohort_mcc"),
        source,
    )?;
    builder = push(
        builder,
        "meta_min_mcc",
        p,
        json!(config.meta_cohort_admission.min_mcc()),
        explicit.contains("meta_min_mcc"),
        source,
    )?;
    builder = push(
        builder,
        "meta_min_mac",
        p,
        json!(config.meta_cohort_admission.min_mac()),
        explicit.contains("meta_min_mac"),
        source,
    )?;
    builder = push(
        builder,
        "meta_regression_types",
        p,
        json!(config.meta_regression_types.as_csv()),
        explicit.contains("meta_regression_types"),
        source,
    )?;
    builder = push(
        builder,
        "meta_require_all_cohorts",
        p,
        json!(config.meta_require_all_cohorts),
        explicit.contains("meta_require_all_cohorts"),
        source,
    )?;
    builder = push(
        builder,
        "meta_compaction_workers",
        p,
        json!(config.meta_compaction_workers),
        explicit.contains("meta_compaction_workers"),
        source,
    )?;
    let variant_covariates: Vec<&str> = config
        .conditioning_covariates
        .iter()
        .map(|covariate| covariate.variant_id.as_str())
        .collect();
    builder = push(
        builder,
        "variant_covariates",
        p,
        json!(variant_covariates),
        explicit.contains("variant_covariates"),
        source,
    )?;
    builder = push(
        builder,
        "output_schema_allow_partial",
        p,
        json!(output_schema_allow_partial),
        explicit.contains("output_schema_allow_partial"),
        source,
    )?;
    Ok(builder)
}

/// `[]` means no list was supplied. A caller that already holds ids and did
/// not pass a source string is not that case: recording `[]` would say the
/// run was unrestricted.
///
/// A source that names an existing file stays that path. Every other source,
/// including an inline id list, becomes `inline`. The banner prints this
/// value, so the ids themselves never reach the sidecar or the run log.
const INLINE_LIST: &str = "inline";

fn logged_variant_list_source(source: Option<&str>) -> Option<&str> {
    match source {
        Some(source) if list_argument_is_path(source) => Some(source),
        Some(_) => Some(INLINE_LIST),
        None => None,
    }
}

fn logged_list_argument(source: Option<&str>) -> Value {
    match logged_variant_list_source(source) {
        Some(source) => json!(source),
        None => Value::Null,
    }
}

fn list_argument_is_path(source: &str) -> bool {
    // A file and an ld-prune directory stay the path the user passed. A
    // comma-containing directory name is an inline list: recording that name
    // would put the ids in the log. A failed probe is `inline` too: embedding
    // the unchecked string is the failure this avoids.
    match empiroar_identity::variant_utils::variant_list_filter_source_marker(source) {
        Ok(marker) => marker == source,
        Err(_) => false,
    }
}

/// The `variant_list` value after prepare knows the id count.
///
/// Classifies the raw source the same way the display report does, then
/// records that count. The ids themselves are not in the value.
pub fn variant_list_count_value(source: Option<&str>, loaded_count: usize) -> Value {
    variant_list_report_value(logged_variant_list_source(source), Some(loaded_count))
}

fn variant_list_report_value(source: Option<&str>, loaded_count: Option<usize>) -> Value {
    match (source, loaded_count) {
        (Some(source), Some(count)) => json!({ "source": source, "count": count }),
        (Some(source), None) => json!({ "source": source, "count": Value::Null }),
        (None, Some(count)) if count > 0 => json!({ "source": Value::Null, "count": count }),
        (None, _) => json!([]),
    }
}

fn push(
    builder: ParameterReportBuilder,
    name: &str,
    kind: ParameterKind,
    value: Value,
    occurred: bool,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    if occurred {
        builder.explicit(name, kind, value, source)
    } else {
        builder.defaulted(name, kind, value)
    }
}

fn push_sorted_pairs(
    builder: ParameterReportBuilder,
    name: &str,
    occurred: bool,
    source: ParameterSource,
    pairs: impl IntoIterator<Item = (String, Value)>,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let mut pairs: Vec<(String, Value)> = pairs.into_iter().collect();
    pairs.sort_by(|left, right| left.0.cmp(&right.0));
    push(
        builder,
        name,
        ParameterKind::Parameter,
        json!(pairs
            .into_iter()
            .map(|(id, value)| (id, value))
            .collect::<serde_json::Map<_, _>>()),
        occurred,
        source,
    )
}

/// Sidecar parameter object built the same way the writer builds it, before
/// any input is opened. `covariate_list` is the configured list; the finished
/// payload may replace it with the columns the covariate file actually had.
#[cfg(test)]
mod settings_strategy_tests {
    use std::collections::BTreeSet;

    use super::gwas_run_settings_with_explicit;
    use crate::test_support::minimal_gwas_config;

    #[test]
    fn sidecar_settings_record_an_explicit_inert_flag() {
        let mut config = minimal_gwas_config("/out");
        config.spa_pthresh = 0.01;
        let mut explicit = BTreeSet::new();
        explicit.insert("spa_pthresh".to_string());
        let settings = gwas_run_settings_with_explicit(&config, &explicit);
        let strategy = settings.resolved_strategy.expect("strategy");
        assert!(strategy
            .inert_parameters
            .iter()
            .any(|name| name == "--spa-pthresh"));
        assert!(!strategy.meta_enabled);
        assert!(strategy.firth_fallback_enabled);
    }
}

pub fn parameters_from_config(config: &GwasConfig) -> crate::metadata::GwasParameters {
    crate::metadata::GwasParameters::from_settings(gwas_run_settings(config))
}

pub(crate) fn gwas_run_settings(config: &GwasConfig) -> crate::metadata::GwasRunSettings {
    gwas_run_settings_with_explicit(config, &std::collections::BTreeSet::new())
}

pub(crate) fn gwas_run_settings_with_explicit(
    config: &GwasConfig,
    explicit: &BTreeSet<String>,
) -> crate::metadata::GwasRunSettings {
    crate::metadata::GwasRunSettings {
        output_root: config.output_path.clone(),
        paths: crate::metadata::GwasInputPaths {
            genetic_data_path: config.genetic_data_path.clone(),
            phenotype_data_path: config.phenotype_data_path.clone(),
            covariate_data_path: config.covariate_data_path.clone(),
            variant_list_sources: config.variant_list_sources.clone(),
        },
        processing: crate::metadata::GwasProcessingParams {
            num_threads: config.num_threads,
            block_size: config.block_size,
            min_cell_count_threshold: config.min_cell_count_threshold,
            firth_threshold: config.firth_threshold,
            trait_type: config.trait_type.clone(),
            min_effective_mac_filter: config.min_effective_mac_filter,
            max_effective_mac_filter: config.max_effective_mac_filter,
            spa_enabled: config.runs_spa(),
            binary_correction: config.binary_correction,
            spa_pthresh: config.spa_pthresh,
            fet_max_mac: config.fet_max_mac,
            fet_max_emcc: config.fet_max_emcc,
            allow_missing_covariates: config.allow_missing_covariates,
            allow_missing_loco_offsets: config.allow_missing_loco_offsets,
            firth_se: "lrt".to_string(),
            min_case_count: config.case_count_gate.min_cases,
            min_case_count_overrides: if config.case_count_gate.case_overrides.is_empty() {
                None
            } else {
                Some(
                    config
                        .case_count_gate
                        .case_overrides
                        .iter()
                        .map(|(id, value)| (id.clone(), *value))
                        .collect(),
                )
            },
            common_carrier_threshold: config.common_carrier_threshold,
            min_qt_samples: config.quantitative_sample_floor.get(),
            min_control_count: config.case_count_gate.min_controls,
            min_control_count_overrides: if config.case_count_gate.control_overrides.is_empty() {
                None
            } else {
                Some(
                    config
                        .case_count_gate
                        .control_overrides
                        .iter()
                        .map(|(id, value)| (id.clone(), *value))
                        .collect(),
                )
            },
        },
        output: crate::metadata::GwasOutputConfig {
            partition_columns: Some(
                empiroar_storage::partition_columns::gwas_partition_column_names(),
            ),
            write_mode: config.write_mode,
            chromosomes: config.chromosomes.clone(),
            output_columns: config.output_schema.recorded_columns(),
        },
        consistent_test_type: crate::metadata::ConsistentTestTypeConfig {
            enabled: config.consistent_test_type_across_sample_sets,
            mcc_threshold: config.consistent_test_type_mcc_threshold,
            mac_threshold: config.consistent_test_type_mac_threshold,
            p_threshold: config.consistent_test_type_p_threshold,
            trigger_mcc: config.consistent_test_type_trigger_mcc,
        },
        resolved_strategy: Some(crate::resolved_strategy::from_config(config, explicit).strategy),
        scheduling: None,
    }
}

/// A valid v3 report for a runner this task does not own.
///
/// The gwas-family agent replaces each production call with that analysis's
/// own report. Tests may keep calling this.
pub fn placeholder_report() -> ParameterReport {
    ParameterReportBuilder::new()
        .defaulted(
            "placeholder",
            ParameterKind::Parameter,
            json!("gwas-family agent replaces this report"),
        )
        .expect("placeholder entry")
        .build()
        .expect("placeholder report")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run::defaults;
    use empiroar_runtime::parameter_report::{ParameterKind, ParameterOrigin, ParameterSource};

    fn config() -> GwasConfig {
        let mut config = crate::test_support::minimal_gwas_config("/tmp/out");
        config.genetic_data_path = "g.roar".to_string();
        config.phenotype_data_path = "p.parquet".to_string();
        config.firth_threshold = defaults::GWAS_FIRTH_THRESHOLD;
        config.consistent_test_type_p_threshold = config.firth_threshold;
        config.min_effective_mac_filter = Some(defaults::GWAS_MIN_EFFECTIVE_MAC_FILTER);
        config.meta_method = "IVW_FE".to_string();
        config.meta_min_cohorts = 2;
        config.meta_compaction_workers = 2;
        config.spa_pthresh = 0.05;
        config
    }

    fn entry<'a>(
        report: &'a ParameterReport,
        name: &str,
    ) -> &'a empiroar_runtime::parameter_report::ParameterEntry {
        report
            .entries()
            .iter()
            .find(|entry| entry.name() == name)
            .unwrap_or_else(|| panic!("missing {name}"))
    }

    /// `memory_budget` is an entry only when a budget was given, right after
    /// `phenotype_batch_size`, in the spelling that parses back, and is
    /// explicit even on a constructed config with no occurrence set.
    #[test]
    fn memory_budget_is_recorded_only_when_given() {
        let names = |report: &ParameterReport| -> Vec<String> {
            report
                .entries()
                .iter()
                .map(|entry| entry.name().to_string())
                .collect()
        };
        let unbudgeted = GwasInvocation::from_config(config())
            .parameter_report()
            .expect("report");
        assert!(!names(&unbudgeted).contains(&"memory_budget".to_string()));

        for (budget, value) in [("48", "48GiB"), ("auto", "auto")] {
            let mut budgeted = config();
            budgeted.phenotype_slicing =
                crate::run::PhenotypeSlicing::Budget(budget.parse().expect("budget"));
            let report = GwasInvocation::from_config(budgeted)
                .parameter_report()
                .expect("report");
            let recorded = entry(&report, "memory_budget");
            assert_eq!(recorded.value(), &json!(value));
            assert_eq!(recorded.origin(), ParameterOrigin::Explicit);
            let mut expected = names(&unbudgeted);
            let at = expected
                .iter()
                .position(|name| name == "phenotype_batch_size")
                .expect("phenotype_batch_size")
                + 1;
            expected.insert(at, "memory_budget".to_string());
            assert_eq!(names(&report), expected, "{budget}");
        }
    }

    #[test]
    fn empty_occurrence_set_is_default_or_derived() {
        let report = GwasInvocation::from_config(config())
            .parameter_report()
            .expect("report");
        for entry in report.entries() {
            match entry.kind() {
                ParameterKind::Parameter => {
                    assert_ne!(
                        entry.origin(),
                        ParameterOrigin::Explicit,
                        "{} must not be explicit without an occurrence",
                        entry.name()
                    );
                }
                ParameterKind::Input => {
                    assert_eq!(entry.origin(), ParameterOrigin::Default, "{}", entry.name());
                }
            }
        }
        let derived = entry(&report, "consistent_test_type_p_threshold");
        assert_eq!(derived.origin(), ParameterOrigin::Derived);
        assert_eq!(derived.derived_from(), &["firth_threshold".to_string()]);
        let correction = entry(&report, "binary_correction");
        assert_eq!(correction.origin(), ParameterOrigin::Default);
        assert_eq!(correction.value(), &json!("firth"));
        let spa = entry(&report, "spa_enabled");
        assert_eq!(spa.origin(), ParameterOrigin::Derived);
        assert_eq!(
            spa.derived_from(),
            &["binary_correction".to_string(), "trait_type".to_string()]
        );
        assert!(report
            .entries()
            .iter()
            .all(|entry| entry.name() != "return_results_in_memory"));
        assert_eq!(
            entry(&report, "meta_regression_types").value(),
            &json!(crate::meta::RegressionAllowlist::DEFAULT.as_csv())
        );
    }

    #[test]
    fn firth_threshold_at_the_default_value_stays_explicit() {
        let mut explicit = BTreeSet::new();
        explicit.insert("firth_threshold".to_string());
        let report = parameter_report(
            &config(),
            &explicit,
            ParameterSource::Cli,
            false,
            false,
            None,
            None,
        )
        .expect("report");
        let firth = entry(&report, "firth_threshold");
        assert_eq!(firth.origin(), ParameterOrigin::Explicit);
        assert_eq!(firth.source(), Some(ParameterSource::Cli));
        assert_eq!(firth.value(), &json!(defaults::GWAS_FIRTH_THRESHOLD));
        assert_eq!(
            entry(&report, "block_size").origin(),
            ParameterOrigin::Default
        );
    }

    #[test]
    fn explicit_binary_correction_records_the_request_and_derives_spa() {
        let mut explicit = BTreeSet::new();
        explicit.insert("binary_correction".to_string());
        let mut built = config();
        built.spa_pthresh = 0.05;
        built.binary_correction = crate::binary_correction::BinaryCorrection::Spa;
        let report = parameter_report(
            &built,
            &explicit,
            ParameterSource::Cli,
            false,
            false,
            None,
            None,
        )
        .expect("spa report");
        let correction = entry(&report, "binary_correction");
        assert_eq!(correction.origin(), ParameterOrigin::Explicit);
        assert_eq!(correction.value(), &json!("spa"));
        assert_eq!(entry(&report, "spa_enabled").value(), &json!(true));
    }

    #[test]
    fn passed_consistent_p_threshold_is_explicit_not_derived() {
        let mut explicit = BTreeSet::new();
        explicit.insert("firth_threshold".to_string());
        explicit.insert("consistent_test_type_p_threshold".to_string());
        let report = parameter_report(
            &config(),
            &explicit,
            ParameterSource::Python,
            false,
            false,
            None,
            None,
        )
        .expect("report");
        let derived = entry(&report, "consistent_test_type_p_threshold");
        assert_eq!(derived.origin(), ParameterOrigin::Explicit);
        assert_eq!(derived.source(), Some(ParameterSource::Python));
        assert!(derived.derived_from().is_empty());
    }

    #[test]
    fn to_json_keeps_the_report_without_logging() {
        let report = GwasInvocation::from_config(config())
            .parameter_report()
            .expect("report");
        let json = report.to_json();
        let names: Vec<&str> = json
            .as_array()
            .expect("array")
            .iter()
            .map(|entry| entry["name"].as_str().expect("name"))
            .collect();
        assert!(names.contains(&"firth_threshold"));
        assert!(names.contains(&"genetic_data_path"));
        assert!(json
            .as_array()
            .unwrap()
            .iter()
            .all(|entry| entry.get("source").is_none()));
    }

    #[test]
    fn parameter_values_match_the_sidecar_parameters_object() {
        let config = config();
        let report = GwasInvocation::from_config(config.clone())
            .parameter_report()
            .expect("report");
        // Field-by-field, not `Serialize`: several `GwasParameters` fields use
        // `skip_serializing_if`, so a JSON object would drop the absent ones.
        let parameters = parameters_from_config(&config);
        let expected = [
            ("num_threads", json!(parameters.num_threads)),
            ("block_size", json!(parameters.block_size)),
            (
                "min_cell_count_threshold",
                json!(parameters.min_cell_count_threshold),
            ),
            ("firth_threshold", json!(parameters.firth_threshold)),
            ("trait_type", json!(parameters.trait_type)),
            ("partition_columns", json!(parameters.partition_columns)),
            ("write_mode", json!(parameters.write_mode)),
            ("covariate_list", json!(parameters.covariate_list)),
            ("chromosomes", json!(parameters.chromosomes)),
            (
                "consistent_test_type_across_sample_sets",
                json!(parameters.consistent_test_type_across_sample_sets),
            ),
            (
                "consistent_test_type_mcc_threshold",
                json!(parameters.consistent_test_type_mcc_threshold),
            ),
            (
                "consistent_test_type_mac_threshold",
                json!(parameters.consistent_test_type_mac_threshold),
            ),
            (
                "consistent_test_type_p_threshold",
                json!(parameters.consistent_test_type_p_threshold),
            ),
            (
                "consistent_test_type_trigger_mcc",
                json!(parameters.consistent_test_type_trigger_mcc),
            ),
            (
                "min_effective_mac_filter",
                json!(parameters.min_effective_mac_filter),
            ),
            (
                "max_effective_mac_filter",
                json!(parameters.max_effective_mac_filter),
            ),
            ("spa_enabled", json!(parameters.spa_enabled)),
            ("binary_correction", json!(parameters.binary_correction)),
            ("spa_pthresh", json!(parameters.spa_pthresh)),
            ("fet_max_mac", json!(parameters.fet_max_mac)),
            ("fet_max_emcc", json!(parameters.fet_max_emcc)),
            (
                "common_carrier_threshold",
                json!(parameters.common_carrier_threshold),
            ),
            ("min_qt_samples", json!(parameters.min_qt_samples)),
            (
                "allow_missing_covariates",
                json!(parameters.allow_missing_covariates),
            ),
            (
                "allow_missing_loco_offsets",
                json!(parameters.allow_missing_loco_offsets),
            ),
            ("min_case_count", json!(parameters.min_case_count)),
            (
                "min_case_count_overrides",
                json!(parameters.min_case_count_overrides),
            ),
            ("min_control_count", json!(parameters.min_control_count)),
            (
                "min_control_count_overrides",
                json!(parameters.min_control_count_overrides),
            ),
            ("output_columns", json!(parameters.output_columns)),
            ("firth_se", json!(parameters.firth_se)),
        ];
        for (name, value) in expected {
            let entry = entry(&report, name);
            assert_eq!(entry.kind(), ParameterKind::Parameter, "{name}");
            assert_eq!(entry.value(), &value, "{name}");
        }
        let inputs = serde_json::to_value(crate::metadata::GwasInputs {
            genetic_data_path: config.genetic_data_path.clone(),
            phenotype_data_path: config.phenotype_data_path.clone(),
            covariate_data_path: config.covariate_data_path.clone(),
            output_path: config.output_path.clone(),
            variant_list_sources: config.variant_list_sources.clone(),
        })
        .expect("inputs");
        for (name, value) in inputs.as_object().expect("inputs") {
            assert_eq!(entry(&report, name).value(), value, "{name}");
        }
    }

    #[test]
    fn omitted_compaction_workers_stores_the_capped_pool() {
        let mut built = config();
        built.num_threads = 64;
        built.num_compaction_workers = None;
        let report = GwasInvocation::from_config(built)
            .parameter_report()
            .expect("report");
        let workers = entry(&report, "num_compaction_workers");
        assert_eq!(workers.origin(), ParameterOrigin::Derived);
        assert_eq!(workers.derived_from(), &["num_threads".to_string()]);
        assert_eq!(workers.value(), &json!(16));
    }

    #[test]
    fn explicit_zero_compaction_workers_is_stored_as_one() {
        let mut built = config();
        built.num_compaction_workers = Some(0);
        let mut explicit = BTreeSet::new();
        explicit.insert("num_compaction_workers".to_string());
        let report = parameter_report(
            &built,
            &explicit,
            ParameterSource::Cli,
            false,
            false,
            None,
            None,
        )
        .expect("report");
        let workers = entry(&report, "num_compaction_workers");
        assert_eq!(workers.origin(), ParameterOrigin::Explicit);
        assert_eq!(workers.value(), &json!(1));
    }

    #[test]
    fn threads_explicit_is_independent_of_the_occurrence_set() {
        let report = parameter_report(
            &config(),
            &BTreeSet::new(),
            ParameterSource::Cli,
            true,
            false,
            None,
            None,
        )
        .expect("report");
        assert_eq!(
            entry(&report, "num_threads").origin(),
            ParameterOrigin::Explicit
        );
        assert_eq!(
            entry(&report, "num_threads").source(),
            Some(ParameterSource::Cli)
        );
    }

    /// Report names the sidecar objects use, plus the operator flags that do
    /// not land in those objects. A new `GwasParameters` or `GwasInputs` field
    /// that is missing from the report fails here. `num_threads` is included.
    #[test]
    fn report_covers_sidecar_parameter_and_input_fields() {
        let config = config();
        let report = GwasInvocation::from_config(config.clone())
            .parameter_report()
            .expect("report");
        let names: std::collections::BTreeSet<&str> =
            report.entries().iter().map(|entry| entry.name()).collect();
        let parameters = serde_json::to_value(parameters_from_config(&config)).expect("parameters");
        for name in parameters.as_object().expect("object").keys() {
            assert!(names.contains(name.as_str()), "missing parameter {name}");
        }
        let inputs = serde_json::to_value(crate::metadata::GwasInputs {
            genetic_data_path: config.genetic_data_path.clone(),
            phenotype_data_path: config.phenotype_data_path.clone(),
            covariate_data_path: config.covariate_data_path.clone(),
            output_path: config.output_path.clone(),
            variant_list_sources: config.variant_list_sources.clone(),
        })
        .expect("inputs");
        for name in inputs.as_object().expect("inputs").keys() {
            assert!(names.contains(name.as_str()), "missing input {name}");
        }
        assert!(!names.contains("return_results_in_memory"));
        assert!(names.contains("num_threads"));
    }

    #[test]
    fn min_effective_mac_zero_is_explicit_when_the_flag_occurred() {
        let mut config = config();
        config.min_effective_mac_filter = None;
        let mut explicit = BTreeSet::new();
        explicit.insert("min_effective_mac_filter".to_string());
        let report = parameter_report(
            &config,
            &explicit,
            ParameterSource::Cli,
            false,
            false,
            None,
            None,
        )
        .expect("report");
        let entry = entry(&report, "min_effective_mac_filter");
        assert_eq!(entry.origin(), ParameterOrigin::Explicit);
        assert_eq!(entry.value(), &Value::Null);
    }

    fn variant_list_value(report: &ParameterReport) -> &Value {
        entry(report, "variant_list").value()
    }

    fn assert_logged_source_and_count(
        report: &ParameterReport,
        logged_source: &str,
        count: usize,
        absent: &[&str],
    ) {
        let value = variant_list_value(report);
        assert_eq!(value["source"], json!(logged_source));
        assert_eq!(value["count"], json!(count));
        assert!(value.as_object().is_some());
        assert!(value.as_array().is_none());
        let rendered = format!("{}{}", report.to_json(), report.format_banner("gwas", None));
        assert!(rendered.contains(logged_source), "{rendered}");
        assert!(rendered.contains(&count.to_string()), "{rendered}");
        for token in absent {
            assert!(
                !rendered.contains(token),
                "report or banner embedded {token}: {rendered}"
            );
        }
    }

    #[test]
    fn loaded_ids_without_a_source_record_a_null_source_and_the_count() {
        let mut invocation = GwasInvocation::from_config(config());
        invocation.variant_list_id_count = Some(12);
        let report = invocation.parameter_report().expect("report");
        assert_eq!(
            variant_list_value(&report),
            &json!({ "source": null, "count": 12 })
        );
    }

    #[test]
    fn omitted_variant_list_stays_an_empty_array() {
        let report = GwasInvocation::from_config(config())
            .parameter_report()
            .expect("report");
        assert_eq!(variant_list_value(&report), &json!([]));
    }

    #[test]
    fn file_backed_variant_list_records_path_and_count_not_ids() {
        let ids: Vec<String> = (0..12).map(|index| format!("chr1:{index}:A:T")).collect();
        let file = tempfile::NamedTempFile::new().expect("temp file");
        let path = file.path().to_str().expect("path").to_string();
        let mut invocation = GwasInvocation::from_config(config());
        invocation.variant_list_source = Some(path.clone());
        invocation.variant_list_id_count = Some(ids.len());
        let report = invocation.parameter_report().expect("report");
        let absent: Vec<&str> = ids.iter().map(String::as_str).collect();
        assert_logged_source_and_count(&report, &path, ids.len(), &absent);
    }

    #[test]
    fn inline_variant_list_records_inline_and_the_count_not_the_ids() {
        let raw = "chr3:1:A:T,chr3:2:G:C,chr3:3:C:A,chr3:4:T:G,chr3:5:A:C,chr3:6:G:T";
        let ids: Vec<&str> = raw.split(',').collect();
        let mut explicit = BTreeSet::new();
        explicit.insert("variant_list".to_string());
        let mut invocation = GwasInvocation::from_config(config());
        invocation.variant_list_source = Some(raw.to_string());
        invocation.variant_list_id_count = Some(ids.len());
        invocation.explicit = explicit;
        let report = invocation.parameter_report().expect("report");
        assert_logged_source_and_count(&report, "inline", ids.len(), &ids);
        assert!(variant_list_value(&report).as_array().is_none());
    }

    #[test]
    fn directory_source_is_logged_as_inline() {
        let dir = std::env::temp_dir().join(format!("empiroar_ids,extra_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("directory");
        let raw = dir.to_str().expect("utf8").to_string();
        let mut invocation = GwasInvocation::from_config(config());
        invocation.variant_list_source = Some(raw.clone());
        invocation.variant_list_id_count = Some(1);
        let report = invocation.parameter_report().expect("report");
        assert_logged_source_and_count(&report, "inline", 1, &[&raw, "chr9:1:A:T"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_file_shaped_source_is_logged_as_inline() {
        let raw = "/data/missing_variant_ids.txt";
        let mut invocation = GwasInvocation::from_config(config());
        invocation.variant_list_source = Some(raw.to_string());
        invocation.variant_list_id_count = Some(1);
        let report = invocation.parameter_report().expect("report");
        assert_logged_source_and_count(&report, "inline", 1, &[raw, "chr9:1:A:T"]);
    }

    #[test]
    fn output_schema_allow_partial_records_the_flag_the_boundary_applied() {
        let mut explicit = BTreeSet::new();
        explicit.insert("output_schema_allow_partial".to_string());
        let report = parameter_report(
            &config(),
            &explicit,
            ParameterSource::Cli,
            false,
            true,
            None,
            None,
        )
        .expect("report");
        let flag = entry(&report, "output_schema_allow_partial");
        assert_eq!(flag.origin(), ParameterOrigin::Explicit);
        assert_eq!(flag.value(), &json!(true));
        let omitted = parameter_report(
            &config(),
            &BTreeSet::new(),
            ParameterSource::Cli,
            false,
            false,
            None,
            None,
        )
        .expect("report");
        assert_eq!(
            entry(&omitted, "output_schema_allow_partial").value(),
            &json!(false)
        );
    }
}
