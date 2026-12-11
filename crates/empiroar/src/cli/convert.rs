use std::error::Error;

use empiroar_convert::{ConvertInvocation, ConvertReportFlags};
use empiroar_runtime::parameter_report::{ParameterReport, ParameterSource};

use super::args::ConvertArgs;
use super::commands;

fn clap_name<T: clap::ValueEnum>(value: T) -> String {
    value
        .to_possible_value()
        .map(|possible| possible.get_name().to_string())
        .unwrap_or_default()
}

/// The operator values the resolved config does not keep.
fn report_flags(args: &ConvertArgs) -> ConvertReportFlags {
    ConvertReportFlags::from_operator(
        args.optimize_layout,
        args.sample_set_config.clone(),
        args.sample_set.clone(),
        args.covariate_data.clone(),
        args.similarity_covariates.clone(),
        args.sample_id_column.clone(),
        args.ordering_strategy.clone(),
        clap_name(args.vcf_multiallelic),
        clap_name(args.vcf_symbolic_alt),
        clap_name(args.vcf_unknown_contig),
        clap_name(args.vcf_ploidy),
        clap_name(args.vcf_half_call),
        clap_name(args.vcf_index_cache),
        clap_name(args.vcf_remote_access),
        args.vcf_reference_check,
        clap_name(args.bgen_symbolic_allele),
        clap_name(args.bgen_index_cache),
        clap_name(args.bgen_remote_access),
        args.bgen_bits,
        clap_name(args.bgen_compression),
        clap_name(args.pgen_remote_access),
        args.trees_chroms.clone(),
        args.trees_allele_labelling.clone(),
        args.trees_alt_major_fraction,
        args.trees_alt_major_seed,
    )
}

fn invocation(
    args: &ConvertArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<ConvertInvocation, Box<dyn Error>> {
    let config = commands::convert_config_from_args(args.clone(), threads)?;
    let source = if args.from_python {
        ParameterSource::Python
    } else {
        ParameterSource::Cli
    };
    Ok(ConvertInvocation {
        config,
        flags: report_flags(args),
        explicit: args.occurrences.clone(),
        source,
        threads_explicit: args.threads_explicit,
    })
}

/// Build the convert report without logging.
///
/// A caller that disables logging uses this and keeps the returned report.
/// [`run`] logs it once, with no run id. Convert writes no metadata file.
pub fn parameter_report(
    args: &ConvertArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<ParameterReport, Box<dyn Error>> {
    Ok(invocation(args, threads)?.parameter_report()?)
}

pub fn run(
    args: &ConvertArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    let built = invocation(args, threads)?;
    let report = built.parameter_report()?;
    report.log("convert", args.annotations.run_id.as_deref());
    empiroar_convert::run_convert(built.config)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Rust-constructed config reports [`ConvertReportFlags::default`], so those
    /// values must be the clap defaults or the report states defaults the CLI
    /// never applies.
    #[test]
    fn report_flag_defaults_are_the_clap_defaults() {
        let args = ConvertArgs::for_plink_bed_triplet("out.roar", "x.bed", "x.bim", "x.fam");
        assert_eq!(
            format!("{:?}", report_flags(&args)),
            format!("{:?}", ConvertReportFlags::default())
        );
    }
}
