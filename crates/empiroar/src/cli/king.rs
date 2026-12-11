use std::error::Error;

use empiroar_genetic_utils::KingInvocation;
use empiroar_runtime::parameter_report::{ParameterReport, ParameterSource};

use super::args::KingArgs;
use super::commands;

fn invocation(
    args: &KingArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<KingInvocation, Box<dyn Error>> {
    let config = commands::king_config_from_args(args.clone(), threads)?;
    let source = if args.from_python {
        ParameterSource::Python
    } else {
        ParameterSource::Cli
    };
    Ok(KingInvocation {
        config,
        sample_list: args.sample_list.clone(),
        variants: args.variants.clone(),
        explicit: args.occurrences.clone(),
        source,
        threads_explicit: args.threads_explicit,
        rel_check: args.rel_check,
        concordance_check: args.concordance_check,
    })
}

/// Build the KING report without logging.
///
/// [`run`] logs it once. KING writes no metadata file. The banner names the
/// bound run id; the parameter report itself still omits run annotations.
pub fn parameter_report(
    args: &KingArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<ParameterReport, Box<dyn Error>> {
    Ok(invocation(args, threads)?.parameter_report()?)
}

pub fn run(
    args: &KingArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    let built = invocation(args, threads)?;
    built
        .parameter_report()?
        .log("king", args.annotations.run_id.as_deref());
    crate::pca::run_king(built.config, args.annotations.run_id.clone())?;
    Ok(())
}
