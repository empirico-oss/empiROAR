//! CLI arg mapping for `empiroar experimental finemap-susiex`.

use std::error::Error;

use empiroar_experimental::finemap::region::{parse_region_list, Region};
use empiroar_experimental::finemap::susiex::assemble::{
    AssembleOptions, SampleSizeMode, ZScoreSource,
};
use empiroar_experimental::finemap::susiex::{
    run_susiex, SampleSetSpec, SusiexParams, SusiexRequest, SusiexSummary,
};
use empiroar_identity::sample_set_config::{read_sample_ids_from_file, resolve_sample_set_configs};
use empiroar_runtime::parameter_report::{ParameterReport, ParameterSource};
use empiroar_runtime::run_metadata::RunAnnotations;

use super::super::args::{FinemapSusiexArgs, SusiexSampleSize, SusiexZScoreSource};

/// Sample set GWAS writes when no sample set is configured.
const IMPLICIT_SAMPLE_SET: &str = "all_samples";

fn resolve_regions(args: &FinemapSusiexArgs) -> Result<Vec<Region>, Box<dyn Error>> {
    let mut regions = args
        .region
        .iter()
        .map(|value| value.parse::<Region>())
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(path) = &args.region_file {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read --region-file '{path}': {e}"))?;
        regions
            .extend(parse_region_list(&text).map_err(|e| format!("--region-file '{path}' {e}"))?);
    }
    Ok(regions)
}

/// One spec per configured sample set; `read_ids` false skips the sample files
/// (the parameter report only needs the ids of the sets).
fn resolve_sample_sets(
    args: &FinemapSusiexArgs,
    read_ids: bool,
) -> Result<Vec<SampleSetSpec>, Box<dyn Error>> {
    let configs = resolve_sample_set_configs(args.sample_set_config.as_deref(), &args.sample_set)?;
    if configs.is_empty() {
        return Ok(vec![SampleSetSpec {
            sample_set_id: IMPLICIT_SAMPLE_SET.to_string(),
            sample_ids: None,
        }]);
    }
    configs
        .into_iter()
        .map(|config| {
            let sample_ids = if read_ids {
                Some(read_sample_ids_from_file(&config.sample_set_ids)?)
            } else {
                Some(Vec::new())
            };
            Ok(SampleSetSpec {
                sample_set_id: config.sample_set_id,
                sample_ids,
            })
        })
        .collect()
}

fn request(args: &FinemapSusiexArgs, read_ids: bool) -> Result<SusiexRequest, Box<dyn Error>> {
    let source = if args.from_python {
        ParameterSource::Python
    } else {
        ParameterSource::Cli
    };
    Ok(SusiexRequest {
        gwas_output: args.gwas_output.clone(),
        phenotype: args.phenotype.clone(),
        genetic_data: args.genetic_data.clone(),
        sample_sets: resolve_sample_sets(args, read_ids)?,
        regions: resolve_regions(args)?,
        params: SusiexParams {
            n_sig: args.n_sig as usize,
            level: args.level,
            min_purity: args.min_purity,
            pval_thresh: args.pval_thresh,
            max_iter: args.max_iter as usize,
            tol: args.tol,
            mult_step: args.mult_step,
        },
        assemble: AssembleOptions {
            maf: args.maf,
            z_source: match args.zscore_source {
                SusiexZScoreSource::BetaSe => ZScoreSource::BetaSe,
                SusiexZScoreSource::SignedP => ZScoreSource::SignedP,
            },
            sample_size: match args.sample_size {
                SusiexSampleSize::Max => SampleSizeMode::Max,
                SusiexSampleSize::Effective => SampleSizeMode::Effective,
            },
            low_case_emac: args.low_case_emac,
        },
        max_region_variants: args.max_region_variants as usize,
        region_concurrency: args.region_concurrency as usize,
        output: args.output.clone(),
        write_mode: args.write_mode,
        export_susiex_inputs: args.export_susiex_inputs.clone(),
        annotations: RunAnnotations::try_from(&args.annotations)?,
        explicit: args.occurrences.clone(),
        source,
    })
}

pub(crate) fn parameter_report(
    args: &FinemapSusiexArgs,
) -> Result<ParameterReport, Box<dyn Error>> {
    Ok(empiroar_experimental::finemap::susiex::parameter_report(
        &request(args, false)?,
    )?)
}

pub(crate) fn execute_finemap_susiex(
    args: &FinemapSusiexArgs,
) -> Result<SusiexSummary, Box<dyn Error>> {
    Ok(run_susiex(request(args, true)?)?)
}

#[cfg(test)]
mod tests {
    use clap::{Args, CommandFactory, Parser};

    use super::*;
    use crate::cli::args::RunAnnotationArgs;
    use crate::cli::commands::report_alignment::assert_alignment;

    #[derive(Parser)]
    struct FinemapSusiexParser {
        #[command(flatten)]
        args: FinemapSusiexArgs,
    }

    #[test]
    fn every_clap_field_has_a_report_entry() {
        let args = FinemapSusiexParser::try_parse_from([
            "finemap-susiex",
            "--gwas-output",
            "gwas",
            "--phenotype",
            "ldl",
            "--genetic-data",
            "cohort.roar",
            "--output",
            "out",
            "--region",
            "22:1-1000",
        ])
        .unwrap()
        .args;
        let report = parameter_report(&args).unwrap();
        let annotation_args = RunAnnotationArgs::augment_args(clap::Command::new("annotations"));
        let mut omitted: Vec<&str> = annotation_args
            .get_arguments()
            .map(|arg| arg.get_id().as_str())
            .collect();
        // Resolved into the `sample_set` and `region` entries.
        omitted.extend(["sample_set_config", "region_file"]);
        assert_alignment(
            &FinemapSusiexParser::command(),
            &report,
            &[],
            &omitted,
            &[],
            "FinemapSusiexArgs",
        );
    }
}
