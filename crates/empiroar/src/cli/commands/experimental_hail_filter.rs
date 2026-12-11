//! CLI arg mapping for `empiroar experimental hail-filter`.
//!
//! The engine is reached through `empiroar_experimental`. This module builds
//! the parameter report and turns flags into [`HailFilterRequest`].

use std::error::Error;

use empiroar_experimental::hail_filter::{run_hail_filter, HailFilterRequest, HailFilterSummary};
use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterSource,
};
use empiroar_runtime::run_metadata::RunAnnotations;
use serde_json::{json, Value};

use super::super::args::HailFilterArgs;
use super::super::common::effective_thread_count;

pub(crate) fn parameter_report(
    args: &HailFilterArgs,
    threads: usize,
) -> Result<ParameterReport, Box<dyn Error>> {
    let source = if args.from_python {
        ParameterSource::Python
    } else {
        ParameterSource::Cli
    };
    let mut explicit = args.occurrences.clone();
    if args.threads_explicit {
        explicit.insert("threads".to_string());
    }
    let mut builder = ParameterReportBuilder::new();
    builder = push(
        builder,
        "hail_tables",
        ParameterKind::Input,
        json!(args.hail_tables),
        &explicit,
        source,
    )?;
    builder = push(
        builder,
        "output",
        ParameterKind::Input,
        json!(args.output),
        &explicit,
        source,
    )?;
    builder = push(
        builder,
        "p_threshold",
        ParameterKind::Parameter,
        json!(args.p_threshold),
        &explicit,
        source,
    )?;
    builder = push(
        builder,
        "sample_set_id",
        ParameterKind::Parameter,
        json!(args
            .sample_set_id
            .as_ref()
            .map(|values| values.join(","))
            .unwrap_or_default()),
        &explicit,
        source,
    )?;
    builder = push(
        builder,
        "callset",
        ParameterKind::Parameter,
        json!(args.callset.clone().unwrap_or_default()),
        &explicit,
        source,
    )?;
    builder = push(
        builder,
        "phenotype_id",
        ParameterKind::Parameter,
        json!(args
            .phenotype_id
            .as_ref()
            .map(|values| values.join(","))
            .unwrap_or_default()),
        &explicit,
        source,
    )?;
    builder = push_opt(
        builder,
        "chromosomes",
        ParameterKind::Parameter,
        args.chromosomes.clone().map(|value| json!(value)),
        &explicit,
        source,
    )?;
    builder = push_opt(
        builder,
        "where_expr",
        ParameterKind::Parameter,
        args.where_expr.clone().map(|value| json!(value)),
        &explicit,
        source,
    )?;
    builder = push_opt(
        builder,
        "gwas_results",
        ParameterKind::Input,
        args.gwas_results.clone().map(|value| json!(value)),
        &explicit,
        source,
    )?;
    builder = push_opt(
        builder,
        "gwas_sample_set",
        ParameterKind::Parameter,
        args.gwas_sample_set.clone().map(|value| json!(value)),
        &explicit,
        source,
    )?;
    builder = push(
        builder,
        "partition_by",
        ParameterKind::Parameter,
        json!(args.partition_by),
        &explicit,
        source,
    )?;
    builder = push(
        builder,
        "mac_min",
        ParameterKind::Parameter,
        json!(args.mac_min),
        &explicit,
        source,
    )?;
    builder = push(
        builder,
        "hit_thresholds",
        ParameterKind::Parameter,
        json!(args.hit_thresholds.clone().unwrap_or_else(|| {
            empiroar_experimental::hail_filter::DEFAULT_HIT_THRESHOLDS.to_string()
        })),
        &explicit,
        source,
    )?;
    builder = push(
        builder,
        "num_threads",
        ParameterKind::Parameter,
        json!(threads),
        &explicit,
        source,
    )?;
    Ok(builder.build()?)
}

pub(crate) fn execute_hail_filter(
    args: &HailFilterArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<HailFilterSummary, Box<dyn Error>> {
    let source = if args.from_python {
        ParameterSource::Python
    } else {
        ParameterSource::Cli
    };
    let mut explicit = args.occurrences.clone();
    if args.threads_explicit {
        explicit.insert("threads".to_string());
    }
    let request = HailFilterRequest {
        hail_tables: args.hail_tables.clone(),
        output: args.output.clone(),
        p_threshold: args.p_threshold,
        sample_set_id: args
            .sample_set_id
            .as_ref()
            .map(|values| values.join(","))
            .unwrap_or_default(),
        callset: args.callset.clone().unwrap_or_default(),
        phenotype_id: args
            .phenotype_id
            .as_ref()
            .map(|values| values.join(","))
            .unwrap_or_default(),
        chromosomes: args.chromosomes.clone(),
        where_expr: args.where_expr.clone(),
        gwas_results: args.gwas_results.clone().unwrap_or_default(),
        gwas_sample_set: args.gwas_sample_set.clone().unwrap_or_default(),
        partition_by: args.partition_by.clone(),
        write_mode: args.write_mode,
        threads: effective_thread_count(threads),
        annotations: RunAnnotations::try_from(&args.annotations)?,
        explicit,
        source,
        mac_min: args.mac_min,
        hit_thresholds: args.hit_thresholds.clone().unwrap_or_else(|| {
            empiroar_experimental::hail_filter::DEFAULT_HIT_THRESHOLDS.to_string()
        }),
    };
    Ok(run_hail_filter(request)?)
}

fn push(
    builder: ParameterReportBuilder,
    name: &str,
    kind: ParameterKind,
    value: Value,
    explicit: &std::collections::BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, Box<dyn Error>> {
    let occurred =
        explicit.contains(name) || (name == "num_threads" && explicit.contains("threads"));
    if occurred {
        Ok(builder.explicit(name, kind, value, source)?)
    } else {
        Ok(builder.defaulted(name, kind, value)?)
    }
}

fn push_opt(
    builder: ParameterReportBuilder,
    name: &str,
    kind: ParameterKind,
    value: Option<Value>,
    explicit: &std::collections::BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, Box<dyn Error>> {
    push(
        builder,
        name,
        kind,
        value.unwrap_or(Value::Null),
        explicit,
        source,
    )
}
