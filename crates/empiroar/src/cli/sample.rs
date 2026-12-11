use std::error::Error;

use empiroar_experimental::sample::{run_sample, SampleInvocation};
use empiroar_runtime::parameter_report::{ParameterReport, ParameterSource};

use super::args::SampleArgs;
use super::commands;

fn invocation(
    args: &SampleArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<SampleInvocation, Box<dyn Error>> {
    let config = commands::sample_config_from_args(args.clone(), threads)?;
    let source = if args.from_python {
        ParameterSource::Python
    } else {
        ParameterSource::Cli
    };
    Ok(SampleInvocation {
        config,
        explicit: args.occurrences.clone(),
        source,
        threads_explicit: args.threads_explicit,
    })
}

/// Build the sample report without logging.
///
/// [`run`] logs it once, with no run id. Sample reuses the variant-filter
/// write path; that inner call does not log. The command writes no metadata
/// file.
pub fn parameter_report(
    args: &SampleArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<ParameterReport, Box<dyn Error>> {
    Ok(invocation(args, threads)?.parameter_report()?)
}

pub fn run(
    args: &SampleArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    let built = invocation(args, threads)?;
    let report = built.parameter_report()?;
    report.log("sample", args.annotations.run_id.as_deref());
    run_sample(built.config)
}
