use std::error::Error;

use super::args::PcaArgs;
use super::commands;

/// The report `run` logs and stores. Does not log.
pub fn parameter_report(
    args: &PcaArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_runtime::parameter_report::ParameterReport, Box<dyn Error>> {
    let config = commands::pca_config_from_args(args.clone(), threads)?;
    let source = if args.from_python {
        empiroar_runtime::parameter_report::ParameterSource::Python
    } else {
        empiroar_runtime::parameter_report::ParameterSource::Cli
    };
    let invocation = crate::pca::PcaInvocation {
        config,
        explicit: args.occurrences.clone(),
        source,
        threads_explicit: args.threads_explicit,
    };
    Ok(invocation.parameter_report()?)
}

pub fn run(
    args: &PcaArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    let config = commands::pca_config_from_args(args.clone(), threads)?;
    // Skip fields stay empty unless a boundary filled them. CLI attach fills
    // them from argv. Python dispatch fills them from `explicit_parameters()`
    // before this runs. A constructed `PcaArgs` keeps the empty set.
    let source = if args.from_python {
        empiroar_runtime::parameter_report::ParameterSource::Python
    } else {
        empiroar_runtime::parameter_report::ParameterSource::Cli
    };
    crate::pca::run_pca_with_occurrences(
        config,
        args.occurrences.clone(),
        source,
        args.threads_explicit,
    )?;
    Ok(())
}
