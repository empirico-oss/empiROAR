//! Resolved-parameter report for a pairwise-MR invocation.
//!
//! Provenance is the occurrence set captured at the facade. This crate does
//! not depend on `empiroar`, so the CLI stores the set on
//! [`CausalRunConfig::explicit`] and the source on
//! [`CausalRunConfig::parameter_source`]. A constructed config keeps the
//! `Default` empty set: every entry is default.
//!
//! An omitted `instrument_p_threshold` is `default`, even when the stored
//! value is the 5e-8 engine constant. Passing the flag, even at `5e-8`, is
//! explicit.
//! `pair_policy` is derived from the pair-selection flags that occurred, and
//! is default when none of them did. `num_threads` is
//! included; `threads` is excluded from the occurrence extractor, so the
//! facade sets [`CausalRunConfig::threads_explicit`].
//!
//! Input paths that are not fields of [`PairwiseMrInputSummary`] are still
//! reported: `gwas_results_path`, `trait_correlation_path`, and
//! `instrument_allowlist_path`. Absent optional paths are JSON null.

use std::collections::BTreeSet;

use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterReportError, ParameterSource,
};
use serde_json::{json, Value};

use super::config::PairwiseMrConfig;
use super::metadata::{parameters, PairwiseMrParameters};
use super::run_config::CausalRunConfig;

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
/// `pair_policy` is derived from the pair-selection flags.
/// `trait_correlation_floor_rejected` is derived from the floor flag.
/// `trait_correlation_supplied` and `instrument_allowlist` are facts the run
/// learns after opening files; the pre-work report uses the path entries.
pub const DOCUMENTED_NON_CLAP: &[&str] = &[
    "pair_policy",
    "trait_correlation_floor_rejected",
    "gwas_results_path",
    "trait_correlation_path",
    "instrument_allowlist_path",
];

/// Paths the facade knows before the engine opens them.
///
/// Not stored on [`CausalRunConfig`]: that struct is shared by every causal
/// stage, and these paths are pairwise-MR inputs.
#[derive(Debug, Clone, Default)]
pub struct MrInputPaths {
    pub gwas_results: String,
    pub trait_correlation: Option<String>,
    pub instrument_allowlist: Option<String>,
}

/// A resolved pairwise-MR config plus the boundary's occurrence set.
#[derive(Debug, Clone)]
pub struct MrInvocation {
    pub run: CausalRunConfig,
    pub config: PairwiseMrConfig,
    pub paths: MrInputPaths,
}

impl MrInvocation {
    pub fn parameter_report(&self) -> Result<ParameterReport, ParameterReportError> {
        parameter_report(&self.run, &self.config, &self.paths)
    }
}

/// Build the report from the config the facade stored the occurrence set on.
pub fn parameter_report(
    run: &CausalRunConfig,
    config: &PairwiseMrConfig,
    paths: &MrInputPaths,
) -> Result<ParameterReport, ParameterReportError> {
    let explicit = &run.explicit;
    let source = run.parameter_source;
    let mut builder = ParameterReportBuilder::new();
    builder = push_inputs(builder, run, paths, explicit, source)?;
    builder = push_parameters(builder, run, config, explicit, source)?;
    builder.build()
}

fn push_inputs(
    mut builder: ParameterReportBuilder,
    run: &CausalRunConfig,
    paths: &MrInputPaths,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let input = ParameterKind::Input;
    builder = push(
        builder,
        "output_path",
        input,
        json!(run.output_path),
        explicit.contains("output"),
        source,
    )?;
    builder = push(
        builder,
        "gwas_results_path",
        input,
        json!(paths.gwas_results),
        explicit.contains("gwas_results"),
        source,
    )?;
    builder = push(
        builder,
        "trait_correlation_path",
        input,
        json!(paths.trait_correlation),
        explicit.contains("trait_correlation"),
        source,
    )?;
    builder = push(
        builder,
        "instrument_allowlist_path",
        input,
        json!(paths.instrument_allowlist),
        explicit.contains("instrument_allowlist"),
        source,
    )?;
    builder = push(
        builder,
        "staging_dir",
        input,
        json!(run.staging_dir),
        explicit.contains("staging_dir"),
        source,
    )?;
    Ok(builder)
}

fn push_parameters(
    mut builder: ParameterReportBuilder,
    run: &CausalRunConfig,
    config: &PairwiseMrConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let p = ParameterKind::Parameter;
    let parameters = configured_parameters(run, config);
    builder = push(
        builder,
        "methods",
        p,
        json!(parameters.methods),
        explicit.contains("methods"),
        source,
    )?;
    let pair_parents: Vec<&str> = ["traits", "trait_list", "exposures", "outcomes", "pair_list"]
        .into_iter()
        .filter(|name| explicit.contains(*name))
        .collect();
    if pair_parents.is_empty() {
        builder = builder.defaulted("pair_policy", p, json!(parameters.pair_policy))?;
    } else {
        builder = builder.derived(
            "pair_policy",
            p,
            json!(parameters.pair_policy),
            pair_parents,
        )?;
    }
    builder = push(
        builder,
        "num_threads",
        p,
        json!(parameters.num_threads),
        run.threads_explicit,
        source,
    )?;
    builder = push(
        builder,
        "write_mode",
        p,
        json!(parameters.write_mode),
        explicit.contains("write_mode"),
        source,
    )?;
    if explicit.contains("instrument_p_threshold") {
        builder = builder.explicit(
            "instrument_p_threshold",
            p,
            json!(parameters.instrument_p_threshold),
            source,
        )?;
    } else {
        builder = builder.defaulted(
            "instrument_p_threshold",
            p,
            json!(parameters.instrument_p_threshold),
        )?;
    }
    builder = push(
        builder,
        "chromosomes",
        p,
        json!(parameters.chromosomes),
        explicit.contains("chromosomes"),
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
        "weak_instrument_f_threshold",
        p,
        json!(parameters.weak_instrument_f_threshold),
        explicit.contains("weak_instrument_f_threshold"),
        source,
    )?;
    builder = push(
        builder,
        "trait_correlation_floor",
        p,
        json!(parameters.trait_correlation_floor),
        explicit.contains("trait_correlation_floor"),
        source,
    )?;
    if explicit.contains("trait_correlation_floor") {
        builder = builder.derived(
            "trait_correlation_floor_rejected",
            p,
            json!(parameters.trait_correlation_floor_rejected),
            ["trait_correlation_floor"],
        )?;
    } else {
        builder = builder.defaulted(
            "trait_correlation_floor_rejected",
            p,
            json!(parameters.trait_correlation_floor_rejected),
        )?;
    }
    builder = push(
        builder,
        "decline_recording",
        p,
        json!(parameters.decline_recording),
        explicit.contains("decline_recording"),
        source,
    )?;
    builder = push(
        builder,
        "sample_set_id",
        p,
        json!(run.sample_set_id),
        explicit.contains("sample_set_id"),
        source,
    )?;
    builder = push(
        builder,
        "traits",
        p,
        Value::Null,
        explicit.contains("traits") || explicit.contains("trait_list"),
        source,
    )?;
    builder = push(
        builder,
        "resource_profile",
        p,
        json!(run.resource_profile_enabled),
        explicit.contains("resource_profile"),
        source,
    )?;
    builder = push(
        builder,
        "resource_profile_interval",
        p,
        json!(super::clamped_profile_interval(
            run.resource_profile_interval_seconds
        )),
        explicit.contains("resource_profile_interval"),
        source,
    )?;
    builder = push(
        builder,
        "resource_profile_output_timeseries",
        p,
        json!(run.resource_profile_output_timeseries),
        explicit.contains("resource_profile_output_timeseries"),
        source,
    )?;
    Ok(builder)
}

/// Sidecar parameters the failed-run payload records.
pub fn configured_parameters(
    run: &CausalRunConfig,
    config: &PairwiseMrConfig,
) -> PairwiseMrParameters {
    parameters(run, config)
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
    use crate::runner::config::PairwiseMrConfig;
    use empiroar_runtime::parameter_report::{ParameterKind, ParameterOrigin, ParameterSource};

    fn configs() -> (CausalRunConfig, PairwiseMrConfig) {
        let run = CausalRunConfig {
            output_path: "/tmp/out".to_string(),
            num_threads: 2,
            ..CausalRunConfig::default()
        };
        let mut config = PairwiseMrConfig::default();
        config.methods = vec!["ivw_fe".to_string()];
        (run, config)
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
        let (run, config) = configs();
        let report = parameter_report(&run, &config, &MrInputPaths::default()).expect("report");
        for entry in report.entries() {
            assert_ne!(
                entry.origin(),
                ParameterOrigin::Explicit,
                "{} must not be explicit without an occurrence",
                entry.name()
            );
        }
        let threshold = entry(&report, "instrument_p_threshold");
        assert_eq!(threshold.origin(), ParameterOrigin::Default);
        assert!(threshold.derived_from().is_empty());
        assert_eq!(threshold.value(), &json!(5e-8));
        let policy = entry(&report, "pair_policy");
        assert_eq!(policy.origin(), ParameterOrigin::Default);
        assert!(policy.derived_from().is_empty());
        assert_eq!(
            entry(&report, "trait_correlation_path").value(),
            &Value::Null
        );
    }

    #[test]
    fn short_resource_profile_interval_is_stored_as_the_sampled_floor() {
        let (mut run, config) = configs();
        run.resource_profile_interval_seconds = 0.01;
        run.explicit.insert("resource_profile_interval".to_string());
        let report = parameter_report(&run, &config, &MrInputPaths::default()).expect("report");
        let interval = entry(&report, "resource_profile_interval");
        assert_eq!(interval.origin(), ParameterOrigin::Explicit);
        assert_eq!(interval.value(), &json!(0.1));
    }

    #[test]
    fn non_positive_resource_profile_interval_is_stored_as_ten_seconds() {
        let (mut run, config) = configs();
        run.resource_profile_interval_seconds = 0.0;
        run.explicit.insert("resource_profile_interval".to_string());
        let report = parameter_report(&run, &config, &MrInputPaths::default()).expect("report");
        assert_eq!(
            entry(&report, "resource_profile_interval").value(),
            &json!(10.0)
        );
    }

    #[test]
    fn methods_at_the_default_value_stays_explicit() {
        let (mut run, config) = configs();
        run.explicit.insert("methods".to_string());
        run.parameter_source = ParameterSource::Cli;
        let report = parameter_report(&run, &config, &MrInputPaths::default()).expect("report");
        let methods = entry(&report, "methods");
        assert_eq!(methods.origin(), ParameterOrigin::Explicit);
        assert_eq!(methods.source(), Some(ParameterSource::Cli));
        assert_eq!(methods.value(), &json!(["ivw_fe"]));
        assert_eq!(
            entry(&report, "decline_recording").origin(),
            ParameterOrigin::Default
        );
    }

    #[test]
    fn passed_instrument_threshold_is_explicit() {
        let (mut run, config) = configs();
        run.explicit.insert("instrument_p_threshold".to_string());
        run.parameter_source = ParameterSource::Python;
        let report = parameter_report(&run, &config, &MrInputPaths::default()).expect("report");
        let threshold = entry(&report, "instrument_p_threshold");
        assert_eq!(threshold.origin(), ParameterOrigin::Explicit);
        assert_eq!(threshold.source(), Some(ParameterSource::Python));
    }

    #[test]
    fn parameter_values_match_the_sidecar_parameters_object() {
        let (run, config) = configs();
        let report = parameter_report(&run, &config, &MrInputPaths::default()).expect("report");
        let parameters = serde_json::to_value(configured_parameters(&run, &config)).expect("json");
        for (name, value) in parameters.as_object().expect("object") {
            let entry = entry(&report, name);
            assert_eq!(entry.kind(), ParameterKind::Parameter, "{name}");
            assert_eq!(entry.value(), value, "{name}");
        }
        assert_eq!(entry(&report, "output_path").kind(), ParameterKind::Input);
        assert_eq!(entry(&report, "output_path").value(), &json!("/tmp/out"));
        assert!(report
            .entries()
            .iter()
            .any(|entry| entry.name() == "num_threads"));
    }

    #[test]
    fn threads_explicit_is_independent_of_the_occurrence_set() {
        let (mut run, config) = configs();
        run.threads_explicit = true;
        let report = parameter_report(&run, &config, &MrInputPaths::default()).expect("report");
        assert_eq!(
            entry(&report, "num_threads").origin(),
            ParameterOrigin::Explicit
        );
    }

    #[test]
    fn completed_session_document_is_schema_v3() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_str().expect("utf8").to_string();
        let (mut run, config) = configs();
        run.output_path = root.clone();
        let paths = MrInputPaths {
            gwas_results: "gwas".to_string(),
            ..MrInputPaths::default()
        };
        let report = parameter_report(&run, &config, &paths).expect("report");
        let session = empiroar_runtime::run_metadata::RunSession::open(
            crate::runner::stage::PAIRWISE_MR_STAGE,
            empiroar_runtime::run_metadata::RunAnnotations::default(),
            &root,
            empiroar_storage::WriteMode::ErrorIfExists,
        )
        .expect("open")
        .with_parameter_report(report.clone());
        let run_id = session.run_id().as_str().to_string();
        report.log("experimental-mr", Some(&run_id));
        session
            .run(
                |_| {
                    Ok::<_, empiroar_runtime::run_metadata::RunMetadataError>((
                        (),
                        empiroar_runtime::run_metadata::RunReport::ok(
                            crate::runner::metadata::failed_pairwise_mr_payload(&run, &config),
                        ),
                    ))
                },
                || unreachable!("work succeeds"),
            )
            .expect("run");
        let doc = empiroar_runtime::run_metadata::read_run_metadata(
            &empiroar_storage::LocalStorageBackend::new(),
            &root,
            crate::runner::stage::PAIRWISE_MR_STAGE,
            &run_id,
        )
        .expect("read");
        assert_eq!(doc["metadata_schema_version"], 3);
        assert_eq!(doc["parameter_resolution"], report.to_json());
        assert_eq!(
            doc["analysis_specific"]["inputs"]["output_path"],
            json!(root)
        );
        assert_eq!(
            doc["analysis_specific"]["parameters"]["instrument_p_threshold"],
            json!(5e-8)
        );
    }
}
