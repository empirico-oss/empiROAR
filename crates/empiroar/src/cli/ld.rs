//! Dispatch for `empiroar ld` (window-based pairwise LD report).

use std::error::Error;

use super::args::LdArgs;
use super::commands;

/// The report `run` logs and stores. Does not log.
pub fn parameter_report(
    args: &LdArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_runtime::parameter_report::ParameterReport, Box<dyn Error>> {
    commands::ld_parameter_report(args, threads)
}

pub fn run(args: &LdArgs, threads: &empiroar_settings::Sourced<u32>) -> Result<(), Box<dyn Error>> {
    commands::execute_ld_report(args, threads).map(|_| ())
}
