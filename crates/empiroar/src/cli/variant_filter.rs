use std::error::Error;

use empiroar_runtime::parameter_report::{ParameterReport, ParameterSource};
use empiroar_variant_ops::VariantFilterInvocation;

use super::args::VariantFilterArgs;
use super::commands;

fn invocation(
    args: &VariantFilterArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<VariantFilterInvocation, Box<dyn Error>> {
    let config = commands::variant_filter_config_from_args(args.clone(), threads)?;
    let source = if args.from_python {
        ParameterSource::Python
    } else {
        ParameterSource::Cli
    };
    Ok(VariantFilterInvocation {
        config,
        explicit: args.occurrences.clone(),
        source,
        threads_explicit: args.threads_explicit,
    })
}

/// Build the variant-filter report without logging.
///
/// [`run`] logs it once, with no run id. The command writes no metadata file.
/// The inner filter engine does not log a second report.
pub fn parameter_report(
    args: &VariantFilterArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<ParameterReport, Box<dyn Error>> {
    Ok(invocation(args, threads)?.parameter_report()?)
}

pub fn run(
    args: &VariantFilterArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    let built = invocation(args, threads)?;
    let report = built.parameter_report()?;
    report.log("variant-filter", args.annotations.run_id.as_deref());
    empiroar_variant_ops::variant_filter::run_variant_filter(built.config)
}
