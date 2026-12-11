use std::error::Error;

use empiroar_experimental::burden::{run_burden, BurdenInvocation};
use empiroar_runtime::parameter_report::{ParameterReport, ParameterSource};

use super::args::BurdenArgs;
use super::commands;

fn invocation(
    args: &BurdenArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<BurdenInvocation, Box<dyn Error>> {
    let config = commands::burden_config_from_args(args.clone(), threads)?;
    let source = if args.from_python {
        ParameterSource::Python
    } else {
        ParameterSource::Cli
    };
    Ok(BurdenInvocation {
        config,
        num_threads: Some(super::common::effective_thread_count(threads)),
        explicit: args.occurrences.clone(),
        source,
        threads_explicit: args.threads_explicit,
    })
}

/// Build the burden report without logging.
///
/// [`run`] logs it once, with no run id. Burden writes no metadata file.
/// `num_threads` records the passed thread count; the aggregator does not
/// consume it.
pub fn parameter_report(
    args: &BurdenArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<ParameterReport, Box<dyn Error>> {
    Ok(invocation(args, threads)?.parameter_report()?)
}

pub fn run(
    args: &BurdenArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    let built = invocation(args, threads)?;
    let report = built.parameter_report()?;
    report.log("burden", args.annotations.run_id.as_deref());
    let summary = run_burden(built.config)?;
    log::info!(
        "Burden aggregation complete: {} definitions, {} pseudo-variants written",
        summary.definitions_loaded,
        summary.burdens_written
    );
    Ok(())
}
