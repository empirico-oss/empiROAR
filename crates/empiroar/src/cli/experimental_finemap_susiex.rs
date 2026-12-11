//! Dispatch for `empiroar experimental finemap-susiex`.

use std::error::Error;

use empiroar_experimental::finemap::susiex::SusiexSummary;

use super::args::FinemapSusiexArgs;
use super::commands;

pub fn parameter_report(
    args: &FinemapSusiexArgs,
    _threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_runtime::parameter_report::ParameterReport, Box<dyn Error>> {
    commands::experimental_finemap_susiex::parameter_report(args)
}

pub fn run(
    args: &FinemapSusiexArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    execute(args, threads).map(|_| ())
}

pub(crate) fn execute(
    args: &FinemapSusiexArgs,
    _threads: &empiroar_settings::Sourced<u32>,
) -> Result<SusiexSummary, Box<dyn Error>> {
    commands::experimental_finemap_susiex::execute_finemap_susiex(args)
}
