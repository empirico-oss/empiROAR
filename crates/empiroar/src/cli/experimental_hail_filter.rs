//! Dispatch for `empiroar experimental hail-filter`.

use std::error::Error;

use empiroar_experimental::hail_filter::HailFilterSummary;

use super::args::HailFilterArgs;
use super::commands;
use super::common::effective_thread_count;

/// The resolved parameter report. Does not open a run or a file.
pub fn parameter_report(
    args: &HailFilterArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_runtime::parameter_report::ParameterReport, Box<dyn Error>> {
    commands::experimental_hail_filter::parameter_report(args, effective_thread_count(threads))
}

pub fn run(
    args: &HailFilterArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    execute(args, threads).map(|_| ())
}

pub(crate) fn execute(
    args: &HailFilterArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<HailFilterSummary, Box<dyn Error>> {
    commands::experimental_hail_filter::execute_hail_filter(args, threads)
}
