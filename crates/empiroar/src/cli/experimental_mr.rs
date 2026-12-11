//! Dispatch for `empiroar experimental mr` (pairwise Mendelian randomization).

use std::error::Error;

use empiroar_experimental::causal_inference::runner::PairwiseMrSummary;

use super::args::MrArgs;
use super::commands;

/// Binary CLI entry: run the stage and discard the summary value. The engine
/// assigns a run id (metadata sidecar filename) when none is provided.
/// The report `execute` logs and stores. Does not log.
pub fn parameter_report(
    args: &MrArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_runtime::parameter_report::ParameterReport, Box<dyn Error>> {
    let (run, config) = commands::mr_configs_from_args(args, threads)?;
    let paths = commands::mr_input_paths(args);
    Ok(empiroar_experimental::causal_inference::parameter_report(
        &run, &config, &paths,
    )?)
}

pub fn run(args: &MrArgs, threads: &empiroar_settings::Sourced<u32>) -> Result<(), Box<dyn Error>> {
    execute(args, threads).map(|_| ())
}

/// Embedder entry (e.g. the Python extension): returns the run summary, whose
/// `run_id` names the run-metadata sidecar.
pub(crate) fn execute(
    args: &MrArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<PairwiseMrSummary, Box<dyn Error>> {
    commands::execute_experimental_mr(args, threads)
}
