use std::error::Error;

use super::args::SampleQcArgs;
use super::commands;

/// The report `run` logs and stores. Does not log.
pub fn parameter_report(
    args: &SampleQcArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_runtime::parameter_report::ParameterReport, Box<dyn Error>> {
    let config = commands::sample_qc_config_from_args(args.clone(), threads)?;
    let source = if args.from_python {
        empiroar_runtime::parameter_report::ParameterSource::Python
    } else {
        empiroar_runtime::parameter_report::ParameterSource::Cli
    };
    Ok(empiroar_variant_ops::sample_qc_parameter_report(
        &config,
        &args.occurrences,
        source,
        args.threads_explicit,
    )?)
}

pub fn run(
    args: &SampleQcArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    let config = commands::sample_qc_config_from_args(args.clone(), threads)?;
    let source = if args.from_python {
        empiroar_runtime::parameter_report::ParameterSource::Python
    } else {
        empiroar_runtime::parameter_report::ParameterSource::Cli
    };
    empiroar_variant_ops::run::execute_sample_qc_analysis_with_occurrences(
        config,
        args.occurrences.clone(),
        source,
        args.threads_explicit,
    )
}
