use std::error::Error;

use super::args::ProjectArgs;
use super::commands;

/// The report `run` logs and stores. Does not log.
pub fn parameter_report(
    args: &ProjectArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_runtime::parameter_report::ParameterReport, Box<dyn Error>> {
    let config = commands::projection_config_from_args(args.clone(), threads)?;
    let source = if args.from_python {
        empiroar_runtime::parameter_report::ParameterSource::Python
    } else {
        empiroar_runtime::parameter_report::ParameterSource::Cli
    };
    let invocation = crate::pca::PcaProjectInvocation {
        config,
        explicit: args.occurrences.clone(),
        source,
        threads_explicit: args.threads_explicit,
    };
    Ok(invocation.parameter_report()?)
}

pub fn run(
    args: &ProjectArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    let config = commands::projection_config_from_args(args.clone(), threads)?;
    let source = if args.from_python {
        empiroar_runtime::parameter_report::ParameterSource::Python
    } else {
        empiroar_runtime::parameter_report::ParameterSource::Cli
    };
    crate::pca::pc_project_with_occurrences(
        config,
        args.occurrences.clone(),
        source,
        args.threads_explicit,
    )?;
    Ok(())
}
