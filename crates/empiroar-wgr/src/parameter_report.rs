//! Resolved-parameter report for a WGR invocation.
//!
//! Provenance is the occurrence set captured at the CLI or Python boundary.
//! A value that equals a documented default is still explicit when that name
//! is in the set. An empty set, the contract for a Rust-constructed
//! [`SimpleWgrConfig`], records every entry as default. `min_samples` has no
//! analogue here; `cv_folds` is a fixed engine constant, not a clap field,
//! and is recorded as default. `n_covariates` is the count after the covariate
//! file is opened, so it is not in the pre-work report.
//!
//! Report names are the `analysis_specific.parameters` and
//! `analysis_specific.inputs` keys the failed-run payload fills before
//! inputs open, plus the operator flags that do not land in those objects.
//! `allow_missing_covariates`, `min_case_count`, and
//! `min_case_count_overrides` travel on `WgrRunSettings` so a failed sidecar
//! stores the same values as the report.
//! Annotation fields are absent. `num_threads` is included; its occurrence
//! name is `threads`, which the occurrence extractor excludes, so the
//! boundary sets [`WgrInvocation::threads_explicit`] beside the set.

use std::collections::{BTreeMap, BTreeSet};

use empiroar_core::phenotype::CaseCountGate;
use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterReportError, ParameterSource,
};
use serde_json::{json, Value};

use crate::entities::{WgrInputs, WgrParameters};
use crate::metadata::WgrRunSettings;
use crate::run::SimpleWgrConfig;

/// Clap field ids that are not independent report entries.
///
/// Process flags and annotations are excluded. `threads` is recorded as
/// `num_threads` from [`WgrInvocation::threads_explicit`].
pub const REPORT_ALLOWLIST: &[&str] = &[
    "run_id",
    "description",
    "tags",
    "threads",
    "log",
    "no_log",
    "quiet",
];

/// Sidecar names that are not clap fields.
///
/// `cv_folds` is fixed at 5 by the engine. `partition_columns` is the Hive
/// layout the writer always uses. Both are default.
pub const DOCUMENTED_NON_CLAP: &[&str] = &["cv_folds", "partition_columns"];

/// A resolved WGR config plus the boundary's occurrence set.
///
/// `SimpleWgrConfig` literals name every field, so the set is not stored on
/// the config. A constructed config that never saw a boundary uses
/// [`WgrInvocation::from_config`]: an empty set and `threads_explicit = false`.
#[derive(Debug, Clone)]
pub struct WgrInvocation {
    pub config: SimpleWgrConfig,
    pub gate: CaseCountGate,
    /// Canonical field names the operator passed. Not compared to defaults.
    pub explicit: BTreeSet<String>,
    pub source: ParameterSource,
    /// `--threads` / the Python `threads` keyword. The occurrence extractor
    /// excludes `threads`, so this is recorded beside the set.
    pub threads_explicit: bool,
}

impl WgrInvocation {
    /// Rust-constructed config: every report entry is default.
    pub fn from_config(config: SimpleWgrConfig, gate: CaseCountGate) -> Self {
        Self {
            config,
            gate,
            explicit: BTreeSet::new(),
            source: ParameterSource::Cli,
            threads_explicit: false,
        }
    }

    pub fn parameter_report(&self) -> Result<ParameterReport, ParameterReportError> {
        parameter_report(
            &self.config,
            &self.gate,
            &self.explicit,
            self.source,
            self.threads_explicit,
        )
    }
}

/// Build the report. `explicit` is the occurrence set; membership decides
/// origin. `threads_explicit` covers the excluded `threads` flag.
pub fn parameter_report(
    config: &SimpleWgrConfig,
    gate: &CaseCountGate,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
) -> Result<ParameterReport, ParameterReportError> {
    let mut builder = ParameterReportBuilder::new();
    builder = push_inputs(builder, config, explicit, source)?;
    builder = push_parameters(builder, config, gate, explicit, source, threads_explicit)?;
    builder.build()
}

fn push_inputs(
    mut builder: ParameterReportBuilder,
    config: &SimpleWgrConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let input = ParameterKind::Input;
    builder = push(
        builder,
        "genotype_file_path",
        input,
        json!(optional_path(&config.genetic_data_path)),
        explicit.contains("genetic_data"),
        source,
    )?;
    builder = push(
        builder,
        "phenotype_file_path",
        input,
        json!(optional_path(&config.phenotype_data_path)),
        explicit.contains("phenotype_data"),
        source,
    )?;
    builder = push(
        builder,
        "covariate_file_path",
        input,
        json!(optional_path(&config.covariate_data_path)),
        explicit.contains("covariate_data"),
        source,
    )?;
    builder = push(
        builder,
        "output_path",
        input,
        json!(config.output_path.trim_end_matches('/')),
        explicit.contains("output"),
        source,
    )?;
    Ok(builder)
}

fn push_parameters(
    mut builder: ParameterReportBuilder,
    config: &SimpleWgrConfig,
    gate: &CaseCountGate,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let p = ParameterKind::Parameter;
    let parameters = configured_parameters(config, gate);
    builder = push(
        builder,
        "num_threads",
        p,
        json!(parameters.num_threads),
        threads_explicit,
        source,
    )?;
    builder = push(
        builder,
        "variants_per_block",
        p,
        json!(parameters.variants_per_block),
        explicit.contains("block_size"),
        source,
    )?;
    // Fixed by the engine. Not a clap field, so an empty occurrence set is default.
    builder = builder.defaulted("cv_folds", p, json!(parameters.cv_folds))?;
    builder = push(
        builder,
        "write_mode",
        p,
        json!(parameters.write_mode),
        explicit.contains("write_mode"),
        source,
    )?;
    builder = push(
        builder,
        "covariate_list",
        p,
        json!(parameters.covariate_list),
        explicit.contains("covariates"),
        source,
    )?;
    builder = push(
        builder,
        "gram_strategy",
        p,
        json!(parameters.gram_strategy),
        explicit.contains("gram_strategy"),
        source,
    )?;
    builder = push(
        builder,
        "emit_fold_assignments",
        p,
        json!(parameters.emit_fold_assignments),
        explicit.contains("emit_fold_assignments"),
        source,
    )?;
    builder = push(
        builder,
        "allow_missing_covariates",
        p,
        json!(parameters.allow_missing_covariates),
        explicit.contains("allow_missing_covariates"),
        source,
    )?;
    builder = push(
        builder,
        "min_case_count",
        p,
        json!(parameters.min_case_count),
        explicit.contains("min_case_count"),
        source,
    )?;
    builder = push(
        builder,
        "min_case_count_overrides",
        p,
        json!(parameters.min_case_count_overrides),
        explicit.contains("min_case_count_override"),
        source,
    )?;
    builder = push(
        builder,
        "min_control_count",
        p,
        json!(parameters.min_control_count),
        explicit.contains("min_control_count"),
        source,
    )?;
    builder = push(
        builder,
        "min_control_count_overrides",
        p,
        json!(parameters.min_control_count_overrides),
        explicit.contains("min_control_count_override"),
        source,
    )?;
    builder = push(
        builder,
        "min_qt_samples",
        p,
        json!(parameters.min_qt_samples),
        explicit.contains("min_qt_samples"),
        source,
    )?;
    // Always written by the partitioned exporter; not a clap field.
    builder = builder.defaulted(
        "partition_columns",
        p,
        json!(["sample_set_id", "phenotype_id", "chrom"]),
    )?;

    builder = push(
        builder,
        "target_chromosomes",
        p,
        json!(config.chromosomes),
        explicit.contains("target_chromosomes"),
        source,
    )?;
    builder = push(
        builder,
        "variants",
        p,
        json!(config.variants),
        explicit.contains("variants"),
        source,
    )?;
    builder = push(
        builder,
        "phenotype_list",
        p,
        json!(config.target_phenotypes),
        explicit.contains("phenotype_list") || explicit.contains("phenotypes"),
        source,
    )?;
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
        "phenotype_batch_size",
        p,
        match config.phenotype_batch_size {
            Some(size) => json!(size.get()),
            None => Value::Null,
        },
        explicit.contains("phenotype_batch_size"),
        source,
    )?;
    let low_mem = matches!(
        config.level0_schedule,
        crate::entities::Level0Schedule::LowMem
    );
    builder = push(
        builder,
        "low_mem",
        p,
        json!(low_mem),
        explicit.contains("low_mem"),
        source,
    )?;
    builder = push(
        builder,
        "enable_level0_caching",
        p,
        json!(config.enable_level0_caching),
        explicit.contains("enable_level0_caching"),
        source,
    )?;
    builder = push(
        builder,
        "level0_cache_dir",
        p,
        json!(config.level0_cache_dir),
        explicit.contains("level0_cache_dir"),
        source,
    )?;
    builder = push(
        builder,
        "force_recompute_level0",
        p,
        json!(config.force_recompute_level0),
        explicit.contains("force_recompute_level0"),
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
    builder = push(
        builder,
        "sample_set_id",
        p,
        json!(config.sample_set_id),
        explicit.contains("sample_set_id"),
        source,
    )?;
    builder = push(
        builder,
        "sample_set_config",
        p,
        json!(config.sample_set_config),
        explicit.contains("sample_set_config"),
        source,
    )?;
    builder = push(
        builder,
        "sample_set",
        p,
        json!(config.sample_sets),
        explicit.contains("sample_set"),
        source,
    )?;
    let qc = &config.variant_qc.global_defaults;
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
        json!(qc.variant_list_filter),
        explicit.contains("variant_list"),
        source,
    )?;
    builder = push_sorted_pairs(
        builder,
        "min_mac_override",
        explicit.contains("min_mac_override"),
        source,
        config
            .variant_qc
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
            .variant_qc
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
            .variant_qc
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
            .variant_qc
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
            .variant_qc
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
            .variant_qc
            .sample_set_overrides
            .iter()
            .filter_map(|(id, qc)| {
                qc.variant_list_filter
                    .as_ref()
                    .map(|value| (id.clone(), json!(value)))
            }),
    )?;
    builder = push(
        builder,
        "load_fold_assignments",
        p,
        json!(config.load_fold_assignments_path),
        explicit.contains("load_fold_assignments"),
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
    Ok(builder)
}

fn optional_path(path: &str) -> Option<String> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Sidecar parameter object built the same way the failed-run payload builds
/// it, before any input is opened. `n_covariates` stays 0; the finished
/// payload replaces it with the columns the covariate file actually had.
/// `emit_fold_assignments` is `None` when false, matching that writer.
pub fn configured_parameters(config: &SimpleWgrConfig, gate: &CaseCountGate) -> WgrParameters {
    let settings = run_settings(config, gate);
    let payload = crate::metadata::failed_run_payload(configured_inputs(config), settings);
    payload.parameters
}

pub(crate) fn run_settings(config: &SimpleWgrConfig, gate: &CaseCountGate) -> WgrRunSettings {
    WgrRunSettings {
        num_threads: config.num_threads,
        variants_per_block: config.block_size,
        write_mode: config.write_mode,
        covariate_list: config.covariate_list.clone(),
        gram_strategy: config.gram_strategy,
        emit_fold_assignments: config.emit_fold_assignments,
        allow_missing_covariates: config.allow_missing_covariates,
        min_case_count: gate.min_cases,
        min_case_count_overrides: if gate.case_overrides.is_empty() {
            None
        } else {
            Some(
                gate.case_overrides
                    .iter()
                    .map(|(id, value)| (id.clone(), *value))
                    .collect(),
            )
        },
        min_control_count: gate.min_controls,
        min_control_count_overrides: if gate.control_overrides.is_empty() {
            None
        } else {
            Some(
                gate.control_overrides
                    .iter()
                    .map(|(id, value)| (id.clone(), *value))
                    .collect(),
            )
        },
        min_qt_samples: config.quantitative_sample_floor.get(),
    }
}

/// Sidecar inputs the failed-run payload records from the config.
pub fn configured_inputs(config: &SimpleWgrConfig) -> WgrInputs {
    WgrInputs {
        genotype_file_path: optional_path(&config.genetic_data_path),
        phenotype_file_path: optional_path(&config.phenotype_data_path),
        covariate_file_path: optional_path(&config.covariate_data_path),
        output_path: config.output_path.trim_end_matches('/').to_string(),
        // A failed run may not have opened the list. The finished sidecar
        // fills this after the cohort plan resolves it.
        variant_list_sources: Vec::new(),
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
    let mut sorted: BTreeMap<String, Value> = BTreeMap::new();
    for (id, value) in pairs {
        sorted.insert(id, value);
    }
    push(
        builder,
        name,
        ParameterKind::Parameter,
        json!(sorted),
        occurred,
        source,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entities::GramStrategy;
    use empiroar_runtime::parameter_report::{ParameterKind, ParameterOrigin, ParameterSource};
    use empiroar_storage::WriteMode;

    fn config() -> SimpleWgrConfig {
        SimpleWgrConfig {
            genetic_data_path: "g.roar".to_string(),
            phenotype_data_path: "p.parquet".to_string(),
            covariate_data_path: "c.parquet".to_string(),
            output_path: "/tmp/out".to_string(),
            num_threads: 1,
            target_phenotypes: vec!["y1".to_string()],
            chromosomes: Vec::new(),
            block_size: 1000,
            prefetch_depth: 0,
            phenotype_batch_size: None,
            enable_level0_caching: false,
            level0_cache_dir: None,
            force_recompute_level0: false,
            trait_type: None,
            sample_set_id: "all_samples".to_string(),
            sample_set_config: None,
            sample_sets: Vec::new(),
            variants: None,
            variant_qc: empiroar_variant_ops::VariantQcCliPolicy::default(),
            covariate_list: None,
            allow_missing_covariates: false,
            write_mode: WriteMode::ErrorIfExists,
            annotations: empiroar_runtime::run_metadata::RunAnnotations::default(),
            gram_strategy: GramStrategy::default(),
            emit_fold_assignments: false,
            load_fold_assignments_path: None,
            resource_profile_enabled: false,
            resource_profile_interval_seconds: 10.0,
            resource_profile_output_timeseries: None,
            sample_id_column: "person_id".to_string(),
            level0_schedule: crate::entities::Level0Schedule::InMemory,
            quantitative_sample_floor:
                empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(),
        }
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

    #[test]
    fn empty_occurrence_set_is_default_or_derived() {
        let report = WgrInvocation::from_config(config(), CaseCountGate::off())
            .parameter_report()
            .expect("report");
        for entry in report.entries() {
            assert_ne!(
                entry.origin(),
                ParameterOrigin::Explicit,
                "{} must not be explicit without an occurrence",
                entry.name()
            );
        }
        assert_eq!(
            entry(&report, "variants_per_block").origin(),
            ParameterOrigin::Default
        );
    }

    #[test]
    fn block_size_at_the_default_value_stays_explicit() {
        let mut explicit = BTreeSet::new();
        explicit.insert("block_size".to_string());
        let report = parameter_report(
            &config(),
            &CaseCountGate::off(),
            &explicit,
            ParameterSource::Cli,
            false,
        )
        .expect("report");
        let block = entry(&report, "variants_per_block");
        assert_eq!(block.origin(), ParameterOrigin::Explicit);
        assert_eq!(block.source(), Some(ParameterSource::Cli));
        assert_eq!(block.value(), &json!(1000));
        assert_eq!(
            entry(&report, "write_mode").origin(),
            ParameterOrigin::Default
        );
    }

    #[test]
    fn parameter_values_match_the_sidecar_parameters_object() {
        let config = config();
        let gate = CaseCountGate::off();
        let report = WgrInvocation::from_config(config.clone(), gate.clone())
            .parameter_report()
            .expect("report");
        let parameters = serde_json::to_value(configured_parameters(&config, &gate)).expect("json");
        let object = parameters.as_object().expect("object");
        for (name, value) in object {
            if name == "n_covariates" {
                continue;
            }
            let entry = entry(&report, name);
            assert_eq!(entry.kind(), ParameterKind::Parameter, "{name}");
            assert_eq!(entry.value(), value, "{name}");
        }
        let inputs = serde_json::to_value(configured_inputs(&config)).expect("inputs");
        for (name, value) in inputs.as_object().expect("inputs") {
            assert_eq!(entry(&report, name).kind(), ParameterKind::Input, "{name}");
            assert_eq!(entry(&report, name).value(), value, "{name}");
        }
        assert!(report
            .entries()
            .iter()
            .any(|entry| entry.name() == "num_threads"));
    }

    #[test]
    fn threads_explicit_is_independent_of_the_occurrence_set() {
        let report = parameter_report(
            &config(),
            &CaseCountGate::off(),
            &BTreeSet::new(),
            ParameterSource::Python,
            true,
        )
        .expect("report");
        assert_eq!(
            entry(&report, "num_threads").origin(),
            ParameterOrigin::Explicit
        );
        assert_eq!(
            entry(&report, "num_threads").source(),
            Some(ParameterSource::Python)
        );
    }

    #[test]
    fn to_json_keeps_the_report_without_logging() {
        let report = WgrInvocation::from_config(config(), CaseCountGate::off())
            .parameter_report()
            .expect("report");
        let json = report.to_json();
        let names: Vec<&str> = json
            .as_array()
            .expect("array")
            .iter()
            .map(|entry| entry["name"].as_str().expect("name"))
            .collect();
        assert!(names.contains(&"variants_per_block"));
        assert!(names.contains(&"genotype_file_path"));
        assert!(json
            .as_array()
            .unwrap()
            .iter()
            .all(|entry| entry.get("source").is_none()));
    }

    #[test]
    fn completed_session_document_is_schema_v3() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_str().expect("utf8").to_string();
        let mut config = config();
        config.output_path = root.clone();
        let invocation = WgrInvocation::from_config(config.clone(), CaseCountGate::off());
        let report = invocation.parameter_report().expect("report");
        let session = empiroar_runtime::run_metadata::RunSession::open(
            crate::metadata::WGR_RUN,
            empiroar_runtime::run_metadata::RunAnnotations::default(),
            &root,
            WriteMode::ErrorIfExists,
        )
        .expect("open")
        .with_parameter_report(report.clone());
        let run_id = session.run_id().as_str().to_string();
        report.log("wgr", Some(&run_id));
        session
            .run(
                |_| {
                    Ok::<_, empiroar_runtime::run_metadata::RunMetadataError>((
                        (),
                        empiroar_runtime::run_metadata::RunReport::ok(
                            crate::metadata::failed_run_payload(
                                configured_inputs(&config),
                                run_settings(&config, &CaseCountGate::off()),
                            ),
                        ),
                    ))
                },
                || unreachable!("work succeeds"),
            )
            .expect("run");
        let doc = empiroar_runtime::run_metadata::read_run_metadata(
            &empiroar_storage::LocalStorageBackend::new(),
            &root,
            crate::metadata::WGR_RUN,
            &run_id,
        )
        .expect("read");
        assert_eq!(doc["metadata_schema_version"], 3);
        assert_eq!(doc["parameter_resolution"], report.to_json());
        assert_eq!(doc["status"], "ok");
    }
}
