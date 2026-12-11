//! Dispatch for `empiroar pheno-assoc` (phenotype-phenotype association).

use std::error::Error;

use empiroar_pheno_analysis::PhenoAssocSummary;

use super::args::PhenoAssocArgs;
use super::commands;

/// Binary CLI entry: run the analysis and discard the summary value. The
/// engine assigns a run id (metadata sidecar filename) when none is provided.
/// The report `execute` logs and stores. Does not log.
pub fn parameter_report(
    args: &PhenoAssocArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_runtime::parameter_report::ParameterReport, Box<dyn Error>> {
    let config = commands::pheno_assoc_config_from_args(args.clone(), threads)?;
    let source = if args.from_python {
        empiroar_runtime::parameter_report::ParameterSource::Python
    } else {
        empiroar_runtime::parameter_report::ParameterSource::Cli
    };
    Ok(empiroar_pheno_analysis::parameter_report(
        &config,
        &args.occurrences,
        source,
        args.threads_explicit,
    )?)
}

pub fn run(
    args: &PhenoAssocArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    execute(args, threads).map(|_| ())
}

/// Embedder entry (e.g. the Python extension): returns the run summary, whose
/// `run_id` names the run-metadata sidecar.
pub(crate) fn execute(
    args: &PhenoAssocArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<PhenoAssocSummary, Box<dyn Error>> {
    commands::execute_pheno_assoc(args, threads)
}
