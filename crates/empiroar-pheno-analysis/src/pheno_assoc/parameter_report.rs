//! Resolved-parameter report for a pheno-assoc invocation.
//!
//! Provenance is the occurrence set captured at the CLI or Python boundary.
//! A value that equals a documented default is still explicit when that name
//! is in the set. An empty set, the contract for a Rust-constructed
//! [`PhenoAssocConfig`], records every entry as default.
//!
//! `min_samples` records the configured option. An omitted flag is `default`
//! (JSON null). `effective_min_samples` is the engine floor of 3 when that
//! flag was omitted, and is derived from `min_samples` only when the flag
//! occurred. Passing the flag, even when the floor is still 3, is explicit
//! on `min_samples` and derived on the effective value.
//!
//! Report names are the `analysis_specific.parameters` and
//! `analysis_specific.inputs` keys the failed-run payload fills before inputs
//! open, plus the operator flags that do not land in those objects.
//! `correlation_gate` is flattened to the three clap fields; the nested
//! object is derived from those fields. Annotation fields are absent.
//! `num_threads` is included; its occurrence name is `threads`, which the
//! occurrence extractor excludes, so the boundary sets
//! [`PhenoAssocInvocation::threads_explicit`] beside the set.

use std::collections::BTreeSet;

use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterReportError, ParameterSource,
};
use serde_json::{json, Value};

use crate::pheno_assoc::config::PhenoAssocConfig;
use crate::pheno_assoc::metadata::{
    NormalizeAxes, PhenoAssocGateParameters, PhenoAssocInputs, PhenoAssocParameters,
};

/// Clap field ids that are not independent report entries.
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
/// `correlation_gate` is the nested object. It is derived from the gate flags
/// that occurred, and `default` when none did. `effective_min_samples` is the
/// floored value, derived from `min_samples` only when that flag occurred.
/// `normalize_predictors` and `normalize_responses` are clap fields and are
/// also the flattened sidecar keys.
pub const DOCUMENTED_NON_CLAP: &[&str] = &["correlation_gate", "effective_min_samples"];

/// A resolved pheno-assoc config plus the boundary's occurrence set.
#[derive(Debug, Clone)]
pub struct PhenoAssocInvocation {
    pub config: PhenoAssocConfig,
    pub explicit: BTreeSet<String>,
    pub source: ParameterSource,
    pub threads_explicit: bool,
}

impl PhenoAssocInvocation {
    /// Rust-constructed config: every report entry is default.
    pub fn from_config(config: PhenoAssocConfig) -> Self {
        Self {
            config,
            explicit: BTreeSet::new(),
            source: ParameterSource::Cli,
            threads_explicit: false,
        }
    }

    pub fn parameter_report(&self) -> Result<ParameterReport, ParameterReportError> {
        parameter_report(
            &self.config,
            &self.explicit,
            self.source,
            self.threads_explicit,
        )
    }
}

/// Build the report. `explicit` is the occurrence set; membership decides origin.
pub fn parameter_report(
    config: &PhenoAssocConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
) -> Result<ParameterReport, ParameterReportError> {
    let mut builder = ParameterReportBuilder::new();
    builder = push_inputs(builder, config, explicit, source)?;
    builder = push_parameters(builder, config, explicit, source, threads_explicit)?;
    builder.build()
}

fn push_inputs(
    mut builder: ParameterReportBuilder,
    config: &PhenoAssocConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let input = ParameterKind::Input;
    let inputs = configured_inputs(config);
    builder = push(
        builder,
        "predictor_data_path",
        input,
        json!(inputs.predictor_data_path),
        explicit.contains("predictor_data"),
        source,
    )?;
    builder = push(
        builder,
        "response_data_path",
        input,
        json!(inputs.response_data_path),
        explicit.contains("response_data"),
        source,
    )?;
    builder = push(
        builder,
        "output_path",
        input,
        json!(inputs.output_path),
        explicit.contains("output"),
        source,
    )?;
    // Absent optional input is null. Passing the flag, even to an empty path
    // the config stores as None, is explicit.
    builder = push(
        builder,
        "covariate_data_path",
        input,
        json!(inputs.covariate_data_path),
        explicit.contains("covariate_data"),
        source,
    )?;
    Ok(builder)
}

fn push_parameters(
    mut builder: ParameterReportBuilder,
    config: &PhenoAssocConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let p = ParameterKind::Parameter;
    let parameters = configured_parameters(config);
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
        "block_size",
        p,
        json!(parameters.block_size),
        explicit.contains("block_size"),
        source,
    )?;
    // Configured option. Omitted is null (default). The sidecar stores the
    // floored effective value under `effective_min_samples`, derived from this
    // entry. Passing the flag, even when the floor is still 3, is explicit.
    builder = push(
        builder,
        "min_samples",
        p,
        json!(config.min_samples),
        explicit.contains("min_samples"),
        source,
    )?;
    builder = if explicit.contains("min_samples") {
        builder.derived(
            "effective_min_samples",
            p,
            json!(parameters.min_samples),
            ["min_samples"],
        )?
    } else {
        builder.defaulted("effective_min_samples", p, json!(parameters.min_samples))?
    };
    builder = push(
        builder,
        "normalize_predictors",
        p,
        json!(parameters.normalize_axes.predictors),
        explicit.contains("normalize_predictors"),
        source,
    )?;
    builder = push(
        builder,
        "normalize_responses",
        p,
        json!(parameters.normalize_axes.responses),
        explicit.contains("normalize_responses"),
        source,
    )?;
    builder = push(
        builder,
        "logistic_ols_fallback",
        p,
        json!(parameters.logistic_ols_fallback),
        explicit.contains("logistic_ols_fallback"),
        source,
    )?;
    builder = push(
        builder,
        "covariate_preflight_auto_remediate",
        p,
        json!(parameters.covariate_preflight_auto_remediate),
        explicit.contains("covariate_preflight_auto_remediate"),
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
        "output_min_p",
        p,
        json!(parameters.output_min_p),
        explicit.contains("output_min_p"),
        source,
    )?;
    builder = push(
        builder,
        "correlation_gate_adjusted_p",
        p,
        json!(config.correlation_gate_adjusted_p),
        explicit.contains("correlation_gate_adjusted_p"),
        source,
    )?;
    builder = push(
        builder,
        "correlation_gate_unadjusted_p",
        p,
        json!(config.correlation_gate_unadjusted_p),
        explicit.contains("correlation_gate_unadjusted_p"),
        source,
    )?;
    builder = push(
        builder,
        "correlation_gate_fisher_p",
        p,
        json!(config.correlation_gate_fisher_p),
        explicit.contains("correlation_gate_fisher_p"),
        source,
    )?;
    // Nested sidecar object. Derived only from the gate flags that occurred.
    // None occurred means the engine default (null), not a derivation from
    // absent flags. A flag that occurred stores the validated projection the
    // success payload writes, so an out-of-range threshold records "off".
    let gate_parents: Vec<&str> = [
        "correlation_gate_adjusted_p",
        "correlation_gate_unadjusted_p",
        "correlation_gate_fisher_p",
    ]
    .into_iter()
    .filter(|name| explicit.contains(*name))
    .collect();
    builder = if gate_parents.is_empty() {
        builder.defaulted("correlation_gate", p, Value::Null)?
    } else {
        builder.derived(
            "correlation_gate",
            p,
            json!(PhenoAssocGateParameters::from_gate(
                config.effective_correlation_gate()
            )),
            gate_parents,
        )?
    };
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
        "sample_id_column",
        p,
        json!(parameters.sample_id_column),
        explicit.contains("sample_id_column"),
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
        "predictors",
        p,
        json!(config.predictors),
        explicit.contains("predictors") || explicit.contains("predictor_list"),
        source,
    )?;
    builder = push(
        builder,
        "responses",
        p,
        json!(config.responses),
        explicit.contains("responses") || explicit.contains("response_list"),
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
        json!(clamped_profile_interval(
            config.resource_profile_interval_seconds
        )),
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
    Ok(builder)
}

/// Sidecar inputs the failed-run payload records from the config.
pub fn configured_inputs(config: &PhenoAssocConfig) -> PhenoAssocInputs {
    PhenoAssocInputs {
        predictor_data_path: config.predictor_data_path.clone(),
        response_data_path: config.response_data_path.clone(),
        output_path: config.output_path.clone(),
        covariate_data_path: config.covariate_data_path.clone(),
    }
}

/// Sidecar parameters the failed-run payload records from the config.
///
/// `correlation_gate` is absent here, matching `failed_run_payload`: a failed
/// run has not validated the gate. The report stores the success projection
/// when a gate flag occurred, and null when none did.
pub fn configured_parameters(config: &PhenoAssocConfig) -> PhenoAssocParameters {
    PhenoAssocParameters {
        num_threads: config.num_threads,
        block_size: config.block_size,
        min_samples: config.effective_min_samples(),
        normalize_axes: NormalizeAxes {
            predictors: config.normalize_predictors,
            responses: config.normalize_responses,
        },
        logistic_ols_fallback: config.logistic_ols_fallback,
        covariate_preflight_auto_remediate: config.covariate_preflight_auto_remediate,
        allow_missing_covariates: config.allow_missing_covariates,
        output_min_p: config.effective_p_value_floor().min_p(),
        correlation_gate: None,
        write_mode: config.write_mode.to_string(),
        sample_id_column: config.sample_id_column.clone(),
        covariate_list: config.covariate_list.clone(),
    }
}

/// The interval the profiler samples. Matches the CLI clamp: non-positive or
/// non-finite becomes 10s, and a positive value below 0.1s becomes 0.1s.
pub(crate) fn clamped_profile_interval(interval: f64) -> f64 {
    if interval.is_finite() && interval > 0.0 {
        interval.max(0.1)
    } else {
        10.0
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

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_runtime::parameter_report::{ParameterKind, ParameterOrigin, ParameterSource};
    use empiroar_runtime::run_metadata::RunAnnotations;
    use empiroar_storage::WriteMode;

    fn config() -> PhenoAssocConfig {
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
            output_min_p: None,
            correlation_gate_adjusted_p: None,
            correlation_gate_unadjusted_p: None,
            correlation_gate_fisher_p: None,
            write_mode: WriteMode::ErrorIfExists,
            num_threads: 1,
            annotations: RunAnnotations::default(),
            resource_profile_enabled: false,
            resource_profile_interval_seconds: 10.0,
            resource_profile_output_timeseries: None,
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
        let report = PhenoAssocInvocation::from_config(config())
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
        let effective = entry(&report, "effective_min_samples");
        assert_eq!(effective.origin(), ParameterOrigin::Default);
        assert!(effective.derived_from().is_empty());
        assert_eq!(effective.value(), &json!(3));
        assert_eq!(entry(&report, "min_samples").value(), &Value::Null);
        let gate = entry(&report, "correlation_gate");
        assert_eq!(gate.origin(), ParameterOrigin::Default);
        assert!(gate.derived_from().is_empty());
        assert_eq!(entry(&report, "covariate_data_path").value(), &Value::Null);
    }

    #[test]
    fn normalize_predictors_at_the_default_value_stays_explicit() {
        let mut explicit = BTreeSet::new();
        explicit.insert("normalize_predictors".to_string());
        let report =
            parameter_report(&config(), &explicit, ParameterSource::Cli, false).expect("report");
        let flag = entry(&report, "normalize_predictors");
        assert_eq!(flag.origin(), ParameterOrigin::Explicit);
        assert_eq!(flag.source(), Some(ParameterSource::Cli));
        assert_eq!(flag.value(), &json!(true));
        assert_eq!(
            entry(&report, "normalize_responses").origin(),
            ParameterOrigin::Default
        );
    }

    #[test]
    fn parameter_values_match_the_sidecar_parameters_object() {
        let config = config();
        let report = PhenoAssocInvocation::from_config(config.clone())
            .parameter_report()
            .expect("report");
        let parameters = serde_json::to_value(configured_parameters(&config)).expect("json");
        for (name, value) in parameters.as_object().expect("object") {
            if name == "min_samples" {
                assert_eq!(entry(&report, "effective_min_samples").value(), value);
                continue;
            }
            if name == "correlation_gate" {
                assert_eq!(entry(&report, name).value(), &Value::Null);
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
    fn short_resource_profile_interval_is_stored_as_the_sampled_floor() {
        let mut built = config();
        built.resource_profile_interval_seconds = 0.01;
        let mut explicit = BTreeSet::new();
        explicit.insert("resource_profile_interval".to_string());
        let report =
            parameter_report(&built, &explicit, ParameterSource::Cli, false).expect("report");
        let interval = entry(&report, "resource_profile_interval");
        assert_eq!(interval.origin(), ParameterOrigin::Explicit);
        assert_eq!(interval.value(), &json!(0.1));
    }

    #[test]
    fn occurred_gate_flag_stores_the_success_payload_projection() {
        let mut built = config();
        built.correlation_gate_adjusted_p = Some(0.05);
        let mut explicit = BTreeSet::new();
        explicit.insert("correlation_gate_adjusted_p".to_string());
        let report =
            parameter_report(&built, &explicit, ParameterSource::Cli, false).expect("report");
        let gate = entry(&report, "correlation_gate");
        assert_eq!(gate.origin(), ParameterOrigin::Derived);
        assert_eq!(
            gate.derived_from(),
            &["correlation_gate_adjusted_p".to_string()]
        );
        let expected = serde_json::to_value(PhenoAssocGateParameters::from_gate(
            built.effective_correlation_gate(),
        ))
        .expect("gate json");
        assert_eq!(gate.value(), &expected);
        assert_eq!(gate.value(), &json!({"adjusted_p": 0.05}));
    }

    #[test]
    fn out_of_range_gate_flag_records_the_gate_as_off() {
        let mut built = config();
        built.correlation_gate_adjusted_p = Some(2.0);
        let mut explicit = BTreeSet::new();
        explicit.insert("correlation_gate_adjusted_p".to_string());
        let report =
            parameter_report(&built, &explicit, ParameterSource::Cli, false).expect("report");
        let gate = entry(&report, "correlation_gate");
        assert_eq!(gate.origin(), ParameterOrigin::Derived);
        assert_eq!(gate.value(), &Value::Null);
        assert_eq!(
            entry(&report, "correlation_gate_adjusted_p").value(),
            &json!(2.0)
        );
    }

    #[test]
    fn threads_explicit_is_independent_of_the_occurrence_set() {
        let report = parameter_report(&config(), &BTreeSet::new(), ParameterSource::Cli, true)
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

    #[test]
    fn completed_session_document_is_schema_v3() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_str().expect("utf8").to_string();
        let mut config = config();
        config.output_path = root.clone();
        let report = parameter_report(&config, &BTreeSet::new(), ParameterSource::Cli, false)
            .expect("report");
        let session = empiroar_runtime::run_metadata::RunSession::open(
            crate::pheno_assoc::metadata::PHENO_ASSOC_RUN,
            RunAnnotations::default(),
            &root,
            WriteMode::ErrorIfExists,
        )
        .expect("open")
        .with_parameter_report(report.clone());
        let run_id = session.run_id().as_str().to_string();
        report.log("pheno-assoc", Some(&run_id));
        session
            .run(
                |_| {
                    Ok::<_, empiroar_runtime::run_metadata::RunMetadataError>((
                        (),
                        empiroar_runtime::run_metadata::RunReport::ok(
                            crate::pheno_assoc::metadata::failed_run_payload(&config),
                        ),
                    ))
                },
                || unreachable!("work succeeds"),
            )
            .expect("run");
        let doc = empiroar_runtime::run_metadata::read_run_metadata(
            &empiroar_storage::LocalStorageBackend::new(),
            &root,
            crate::pheno_assoc::metadata::PHENO_ASSOC_RUN,
            &run_id,
        )
        .expect("read");
        assert_eq!(doc["metadata_schema_version"], 3);
        assert_eq!(doc["parameter_resolution"], report.to_json());
        assert_eq!(
            doc["analysis_specific"]["parameters"]["min_samples"],
            json!(3)
        );
        assert_eq!(
            doc["parameter_resolution"]
                .as_array()
                .expect("resolution")
                .iter()
                .find(|entry| entry["name"] == "effective_min_samples")
                .expect("effective")["value"],
            json!(3)
        );
    }
}
