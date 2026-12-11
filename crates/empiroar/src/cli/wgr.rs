use std::error::Error;

use super::args::WgrArgs;
use super::commands;

/// The report `run` logs and stores. Does not log.
pub fn parameter_report(
    args: &WgrArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_runtime::parameter_report::ParameterReport, Box<dyn Error>> {
    let parsed = commands::wgr_config_from_args(args.clone(), threads)?;
    let source = if args.from_python {
        empiroar_runtime::parameter_report::ParameterSource::Python
    } else {
        empiroar_runtime::parameter_report::ParameterSource::Cli
    };
    Ok(empiroar_wgr::parameter_report(
        &parsed.config,
        &parsed.case_count_gate,
        &args.occurrences,
        source,
        args.threads_explicit,
    )?)
}

pub fn run(
    args: &WgrArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    let parsed = commands::wgr_config_from_args(args.clone(), threads)?;
    let source = if args.from_python {
        empiroar_runtime::parameter_report::ParameterSource::Python
    } else {
        empiroar_runtime::parameter_report::ParameterSource::Cli
    };
    empiroar_wgr::run_simple_wgr_with_occurrences(
        parsed.config,
        parsed.case_count_gate,
        args.occurrences.clone(),
        source,
        args.threads_explicit,
    )
}
