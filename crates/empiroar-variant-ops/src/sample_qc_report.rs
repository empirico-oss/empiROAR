//! Resolved-parameter report for `sample-qc`.
//!
//! Provenance is the occurrence set captured at the CLI or Python boundary.
//! A value that equals a documented default is still explicit when that name
//! is in the set. An empty set, the contract for a Rust-constructed
//! [`crate::run::SampleQcConfig`], records every entry as default.
//!
//! Report names are the `analysis_specific.parameters` and
//! `analysis_specific.inputs` keys, plus operator flags that do not land in
//! those objects. Annotation fields are absent. `num_threads` is included;
//! its occurrence name is `threads`, which the occurrence extractor excludes,
//! so the boundary sets `threads_explicit` beside the set.

use std::collections::BTreeSet;

use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterReportError, ParameterSource,
};
use serde_json::{json, Value};

use crate::parameter_report::show_resolved_sample_sets;
use crate::run::SampleQcConfig;
use crate::run_metadata::sample_qc_payload;

/// Build the report. Membership in `explicit` decides origin.
pub fn sample_qc_parameter_report(
    config: &SampleQcConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
) -> Result<ParameterReport, ParameterReportError> {
    let mut builder = ParameterReportBuilder::new();
    builder = push_inputs(builder, config, explicit, source)?;
    builder = push_parameters(builder, config, explicit, source, threads_explicit)?;
    let report = builder.build()?;
    let mut active = vec![
        "genetic_data_path",
        "output_path",
        "variant_list_file",
        "chromosomes",
        "num_threads",
        "batch_size",
        "memory_mib",
        "write_mode",
        "all_samples",
    ];
    if show_resolved_sample_sets(&report, &config.sample_sets) {
        active.push("sample_sets");
    }
    report.with_active_mode("sample-qc", active)
}

fn push_inputs(
    mut builder: ParameterReportBuilder,
    config: &SampleQcConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let payload = sample_qc_payload(config, None);
    let input = ParameterKind::Input;
    builder = push(
        builder,
        "genetic_data_path",
        input,
        json!(payload.inputs.genetic_data_path),
        explicit.contains("genetic_data"),
        source,
    )?;
    builder = push(
        builder,
        "output_path",
        input,
        json!(payload.inputs.output_path),
        explicit.contains("output"),
        source,
    )?;
    builder = push(
        builder,
        "variant_list_file",
        input,
        json!(payload.inputs.variant_list_file),
        explicit.contains("variant_list"),
        source,
    )?;
    builder = push(
        builder,
        "chromosomes",
        input,
        if config.chromosomes.is_empty() {
            Value::Null
        } else {
            json!(config.chromosomes)
        },
        explicit.contains("chromosomes"),
        source,
    )?;
    Ok(builder)
}

fn push_parameters(
    mut builder: ParameterReportBuilder,
    config: &SampleQcConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let parameters = sample_qc_payload(config, None).parameters;
    let p = ParameterKind::Parameter;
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
        "batch_size",
        p,
        json!(parameters.batch_size),
        explicit.contains("batch_size"),
        source,
    )?;
    builder = push(
        builder,
        "memory_mib",
        p,
        json!(parameters.memory_mib),
        explicit.contains("sample_qc_memory_mib"),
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
    builder = push(
        builder,
        "sample_sets",
        p,
        json!(parameters.sample_sets),
        explicit.contains("sample_set") || explicit.contains("all_samples"),
        source,
    )?;
    // Operator flag that decides `sample_sets` but is not itself a sidecar key.
    // Named sets keep their path on the nested `sample_sets[].sample_file`.
    builder = push(
        builder,
        "all_samples",
        p,
        json!(config.sample_sets.iter().any(|set| set.all_samples)),
        explicit.contains("all_samples"),
        source,
    )?;
    Ok(builder)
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
