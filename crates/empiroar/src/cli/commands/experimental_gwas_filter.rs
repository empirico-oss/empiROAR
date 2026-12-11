//! CLI arg mapping for `empiroar experimental gwas-filter`.
//!
//! The engine is reached through `empiroar_experimental`. This module only
//! turns flags into a [`FilterPlan`] and the report inputs the sidecar records.

use std::error::Error;

use empiroar_experimental::gwas_filter::{
    preview_parameter_report, run_filter, FilterPlan, FilterReportInputs, GwasFilterSummary,
};
use empiroar_identity::phenotype_io::read_phenotype_ids_from_file;
use empiroar_runtime::parameter_report::{ParameterReport, ParameterSource};
use empiroar_runtime::run_metadata::RunAnnotations;

use super::super::args::GwasFilterArgs;
use super::super::common::effective_thread_count;

/// Parse a comma-separated list into a trimmed, non-empty selection.
fn parse_csv(raw: &Option<String>) -> Option<Vec<String>> {
    raw.as_ref().map(|value| {
        value
            .split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(str::to_string)
            .collect()
    })
}

fn resolve_phenotypes(args: &GwasFilterArgs) -> Result<Option<Vec<String>>, Box<dyn Error>> {
    let supplied = args.phenotypes.is_some() || args.phenotype_list.is_some();
    let mut ids = parse_csv(&args.phenotypes).unwrap_or_default();
    if let Some(path) = &args.phenotype_list {
        let from_file = read_phenotype_ids_from_file(path)
            .map_err(|error| format!("failed to read --phenotype-list '{path}': {error}"))?;
        ids.extend(from_file);
    }
    if ids.is_empty() {
        if supplied {
            return Err(
                "an empty --phenotypes or --phenotype-list selects nothing; omit both to scan every phenotype"
                    .into(),
            );
        }
        Ok(None)
    } else {
        Ok(Some(ids))
    }
}

/// `--partition-by ""` is a flat directory. The clap default is `phenotype_id`.
fn partition_by(raw: &str) -> Option<Vec<String>> {
    if raw.is_empty() {
        return Some(Vec::new());
    }
    Some(
        raw.split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(str::to_string)
            .collect(),
    )
}

pub(crate) fn parameter_report(
    args: &GwasFilterArgs,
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
    let plan = filter_plan(args, None)?;
    Ok(preview_parameter_report(
        &plan,
        args.phenotypes.as_deref(),
        args.phenotype_list.as_deref(),
        args.sample_set_id.as_deref(),
        args.chromosomes.as_deref(),
        args.where_expr.as_deref(),
        &args.partition_by,
        threads,
        &explicit,
        source,
    )?)
}

fn filter_plan(
    args: &GwasFilterArgs,
    phenotypes: Option<Vec<String>>,
) -> Result<FilterPlan, Box<dyn Error>> {
    let hits = args
        .hit_thresholds
        .as_deref()
        .unwrap_or(empiroar_experimental::gwas_filter::DEFAULT_HIT_THRESHOLDS);
    Ok(FilterPlan::validate_bounds(
        &args.gwas_results,
        &args.output,
        args.p_threshold,
        phenotypes,
        parse_csv(&args.sample_set_id),
        parse_csv(&args.chromosomes),
        args.where_expr.clone(),
        partition_by(&args.partition_by),
        args.mac_min,
        args.mcc_min,
        hits,
    )?)
}

pub(crate) fn execute_gwas_filter(
    args: &GwasFilterArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<GwasFilterSummary, Box<dyn Error>> {
    let phenotypes = resolve_phenotypes(args)?;
    let plan = filter_plan(args, phenotypes)?;
    let annotations = RunAnnotations::try_from(&args.annotations)?;
    let source = if args.from_python {
        ParameterSource::Python
    } else {
        ParameterSource::Cli
    };
    let mut explicit = args.occurrences.clone();
    if args.threads_explicit {
        explicit.insert("threads".to_string());
    }
    let inputs = FilterReportInputs {
        phenotypes: args.phenotypes.clone(),
        phenotype_list: args.phenotype_list.clone(),
        sample_set_id: args.sample_set_id.clone(),
        chromosomes: args.chromosomes.clone(),
        where_expr: args.where_expr.clone(),
        partition_by: Some(args.partition_by.clone()),
    };
    Ok(run_filter(
        &plan,
        annotations,
        args.write_mode,
        effective_thread_count(threads),
        &explicit,
        source,
        &inputs,
    )?)
}
