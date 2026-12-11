use std::error::Error;

use super::args::LdPruneArgs;
use super::commands;

/// The report `run` logs and stores. Does not log.
pub fn parameter_report(
    args: &LdPruneArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_runtime::parameter_report::ParameterReport, Box<dyn Error>> {
    let config = commands::ld_prune_config_from_args(args.clone(), threads)?;
    commands::ld_prune_parameter_report(&config)
}

pub fn run(
    args: &LdPruneArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    let config = commands::ld_prune_config_from_args(args.clone(), threads)?;
    commands::execute_ld_prune(config).map(|_| ())
}
