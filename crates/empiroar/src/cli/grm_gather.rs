//! `grm-gather`: fold a scattered screen-refine GRM (`grm_part=*` parquet) into
//! a single flat GCTA sparse (`.grm.sp`) / SAIGE (`.mtx`) file.

use std::collections::BTreeSet;
use std::error::Error;

use empiroar_genetic_utils::{gather_scattered_sparse, GrmGatherInvocation, GrmOutputFormat};
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_runtime::parameter_report::{ParameterReport, ParameterSource};
use empiroar_storage::WriteMode;

use super::args::GrmGatherArgs;
use super::validate::{grm_output_formats, GRM_GATHER_OUTPUT_FORMATS};

fn parse_gather_formats(raw: &str) -> Result<Vec<GrmOutputFormat>, Box<dyn Error>> {
    let formats: BTreeSet<_> = grm_output_formats(raw, GRM_GATHER_OUTPUT_FORMATS)?
        .into_iter()
        .collect();
    Ok(formats.into_iter().collect())
}

/// Arg-derived inputs for one gather, resolved and validated up front (the
/// mapping twin of the other commands' `*_config_from_args`: pure arg→config
/// translation, no I/O). The gather has no thread pool of its own, and its
/// remote I/O consumes the storage policy the entry funnel accepted.
pub(crate) struct GrmGatherConfig {
    grm_input: String,
    genetic_data: String,
    output: String,
    sample_set_id: String,
    formats: Vec<GrmOutputFormat>,
    write_mode: WriteMode,
}

pub(crate) fn grm_gather_config_from_args(
    a: &GrmGatherArgs,
) -> Result<GrmGatherConfig, Box<dyn Error>> {
    Ok(GrmGatherConfig {
        grm_input: a.grm_input.clone(),
        genetic_data: a.genetic_data.clone(),
        output: a.output.clone(),
        sample_set_id: a.sample_set_id.clone(),
        formats: parse_gather_formats(&a.output_formats)?,
        write_mode: a.write_mode,
    })
}

fn invocation(
    args: &GrmGatherArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> GrmGatherInvocation {
    let source = if args.from_python {
        ParameterSource::Python
    } else {
        ParameterSource::Cli
    };
    GrmGatherInvocation {
        grm_input: args.grm_input.clone(),
        genetic_data: args.genetic_data.clone(),
        output: args.output.clone(),
        sample_set_id: args.sample_set_id.clone(),
        output_formats: args.output_formats.clone(),
        write_mode: args.write_mode,
        num_threads: Some(super::common::effective_thread_count(threads)),
        explicit: args.occurrences.clone(),
        source,
        threads_explicit: args.threads_explicit,
    }
}

/// Build the grm-gather report without logging.
///
/// [`run`] logs it once, with no run id. The command writes no metadata file.
/// Occurrences are the hand-captured set on [`GrmGatherArgs`]; this tool is
/// not in the generated occurrence table.
pub fn parameter_report(
    args: &GrmGatherArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<ParameterReport, Box<dyn Error>> {
    Ok(invocation(args, threads).parameter_report()?)
}

pub fn run(
    args: &GrmGatherArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    let report = parameter_report(args, threads)?;
    report.log("grm-gather", args.annotations.run_id.as_deref());
    let GrmGatherConfig {
        grm_input,
        genetic_data,
        output,
        sample_set_id,
        formats,
        write_mode,
    } = grm_gather_config_from_args(args)?;

    // The source dataset supplies the authoritative ordered sample-id list
    // (for .grm.id and the SAIGE sample-id sidecar). The gather asks for it
    // only after its write-mode and part-set checks pass, so a refused gather
    // never opens it. A remote roar dataset consumes the storage policy the
    // entry funnel accepted.
    let summary = gather_scattered_sparse(
        &grm_input,
        &output,
        &sample_set_id,
        &formats,
        write_mode,
        || {
            Ok(ParquetGenotypeRepository::new(&genetic_data)?
                .metadata
                .sample_ids)
        },
    )?;
    log::info!(
        "grm gather: {} cell(s) from {} part(s), {} sample(s) → {}",
        summary.cells,
        summary.parts_read,
        summary.n_samples,
        output
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_formats() {
        assert_eq!(
            parse_gather_formats("gcta-sp").unwrap(),
            vec![GrmOutputFormat::GctaSp]
        );
        // BTreeSet ordering is stable (SaigeMtx < GctaSp in enum decl order).
        let both = parse_gather_formats("gcta-sp,saige-mtx").unwrap();
        assert!(both.contains(&GrmOutputFormat::GctaSp));
        assert!(both.contains(&GrmOutputFormat::SaigeMtx));
    }

    #[test]
    fn rejects_parquet_and_gcta_bin() {
        assert!(parse_gather_formats("parquet").is_err());
        assert!(parse_gather_formats("gcta-bin").is_err());
    }

    #[test]
    fn rejects_empty() {
        assert!(parse_gather_formats("").is_err());
    }
}
