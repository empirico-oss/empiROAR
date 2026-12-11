//! Dispatch for `empiroar experimental multicombo`.

use std::error::Error;

use empiroar_experimental::multicombo;

use super::args::MulticomboArgs;
use super::commands::experimental_multicombo::multicombo_request_from_args;
use super::common::effective_thread_count;

pub fn parameter_report(
    args: &MulticomboArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_runtime::parameter_report::ParameterReport, Box<dyn Error>> {
    let request = multicombo_request_from_args(args, effective_thread_count(threads))?;
    Ok(multicombo::parameter_report(&request)?)
}

/// Refusals that must precede the run log, whose `{output}/logs/` would
/// otherwise be created inside an `--input` the run then refuses to touch.
pub(crate) fn refuse_before_log(args: &MulticomboArgs) -> Result<(), Box<dyn Error>> {
    Ok(multicombo::refuse_output_in_input(
        &args.input,
        &args.output,
    )?)
}

pub fn run(
    args: &MulticomboArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    let request = multicombo_request_from_args(args, effective_thread_count(threads))?;
    multicombo::run_multicombo(&request)?;
    Ok(())
}
