//! Dispatch for `empiroar experimental gwas-filter`.

use std::error::Error;

use empiroar_experimental::gwas_filter::GwasFilterSummary;

use super::args::GwasFilterArgs;
use super::commands;
use super::common::effective_thread_count;

/// The resolved parameter report. Does not open a run or a file.
pub fn parameter_report(
    args: &GwasFilterArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_runtime::parameter_report::ParameterReport, Box<dyn Error>> {
    commands::experimental_gwas_filter::parameter_report(args, effective_thread_count(threads))
}

pub fn run(
    args: &GwasFilterArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    execute(args, threads).map(|_| ())
}

pub(crate) fn execute(
    args: &GwasFilterArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<GwasFilterSummary, Box<dyn Error>> {
    commands::experimental_gwas_filter::execute_gwas_filter(args, threads)
}
