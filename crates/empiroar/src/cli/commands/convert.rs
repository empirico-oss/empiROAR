mod mode_matrix;

use crate::cli::args::{ConvertArgs, InputFormat, OutputFormat};
use std::error::Error;

use empiroar_convert::bgen_export::BgenExportSettings;
use empiroar_convert::bgen_ingest::BgenIngestSettings;
use empiroar_convert::pgen_ingest::PgenIngestSettings;
use empiroar_convert::run::ConvertConfig;
use empiroar_convert::trees_ingest::{TreesCliFlags, TreesIngestSettings};
use empiroar_convert::vcf_ingest::VcfIngestSettings;
use empiroar_convert::{ConvertInputFormat, ConvertOutputFormat};
use empiroar_core::hard_call_rule::HardCallChoice;

pub use empiroar_convert::{
    execute_plink_conversion, execute_roar_conversion, execute_roar_to_plink_export,
    execute_roar_to_tsv_export, execute_roar_to_vcf_export, execute_vcf_conversion,
};

/// `--hard-calls` with its threshold, or `None` when it was not given.
///
/// A threshold without `--hard-calls` is refused rather than ignored, as one
/// given with a rule that does not use it is.
fn hard_call_choice_from_args(a: &ConvertArgs) -> Result<Option<HardCallChoice>, Box<dyn Error>> {
    let Some(name) = a.hard_calls else {
        for (given, flag, rule) in [
            (
                a.hard_call_min_probability.is_some(),
                "--hard-call-min-probability",
                "probability",
            ),
            (
                a.hard_call_max_dosage_distance.is_some(),
                "--hard-call-max-dosage-distance",
                "dosage",
            ),
        ] {
            if given {
                return Err(format!(
                    "{flag} applies only to --hard-calls {rule}, and --hard-calls was not given"
                )
                .into());
            }
        }
        return Ok(None);
    };
    Ok(Some(HardCallChoice::from_parts(
        name,
        a.hard_call_min_probability,
        a.hard_call_max_dosage_distance,
    )?))
}

/// Resolve the VCF ingest settings from the CLI, validating them as a set.
fn vcf_settings_from_args(a: &ConvertArgs) -> Result<VcfIngestSettings, Box<dyn Error>> {
    use crate::vcf::VcfDecodeOptions;

    let settings = VcfIngestSettings {
        input: a.vcf.clone(),
        glob: a.vcf_glob.clone(),
        decode: VcfDecodeOptions {
            multiallelic: a.vcf_multiallelic,
            symbolic_alt: a.vcf_symbolic_alt,
            unknown_contig: a.vcf_unknown_contig,
            ploidy: a.vcf_ploidy,
            half_call: a.vcf_half_call,
            ..Default::default()
        },
        sidecar: a.vcf_index_cache,
        remote_access: a.vcf_remote_access,
        read_block_bytes: a.vcf_read_block_size,
        reference_check: a.vcf_reference_check,
    };
    // `pattern()` is the single home for the --vcf/--vcf-glob rules; calling it
    // here turns them into a startup error instead of a mid-run one. The decode
    // and hard-call rules are the ingest's, applied before it opens a shard.
    settings.pattern()?;
    Ok(settings)
}

/// Resolve the BGEN ingest settings from the CLI, validating them as a set.
fn bgen_settings_from_args(a: &ConvertArgs) -> Result<BgenIngestSettings, Box<dyn Error>> {
    use crate::bgen::BgenDecodeOptions;

    let settings = BgenIngestSettings {
        input: a.bgen.clone(),
        glob: a.bgen_glob.clone(),
        sample_file: a.bgen_sample.clone(),
        decode: BgenDecodeOptions {
            symbolic_allele: a.bgen_symbolic_allele,
            ..Default::default()
        },
        sidecar: a.bgen_index_cache,
        remote_access: a.bgen_remote_access,
        read_block_bytes: a.bgen_read_block_size,
    };
    // `pattern()` is the single home for the --bgen/--bgen-glob rules; calling it
    // here turns them into a startup error instead of a mid-run one. The decode
    // and hard-call rules are the ingest's, applied before it opens a shard.
    settings.pattern()?;
    Ok(settings)
}

/// Resolve the PGEN ingest settings from the CLI.
fn pgen_settings_from_args(a: &ConvertArgs) -> Result<PgenIngestSettings, Box<dyn Error>> {
    let settings = PgenIngestSettings {
        input: a.pgen.clone(),
        glob: a.pgen_glob.clone(),
        pvar: a.pgen_pvar.clone(),
        psam: a.pgen_psam.clone(),
        remote_access: a.pgen_remote_access,
        read_block_bytes: a.pgen_read_block_size,
    };
    // `pattern()` is the single home for the --pgen/--pgen-glob rules; calling it
    // here turns them into a startup error instead of a mid-run one.
    settings.pattern()?;
    Ok(settings)
}

/// Resolve the tree-sequence ingest settings from the CLI.
///
/// Every value is handed over as a string or a number and parsed inside
/// `empiroar-convert`, because the types they parse into — `ChromLayout`,
/// `PlanPolicy` — are `empiroar-trees`'s, and this facade has no edge to that
/// crate. See `empiroar_convert::trees_ingest` for why that edge is optional
/// and why the `--from trees` *value* is deliberately not gated along with it.
///
/// The remaining constraint on these flags is agreement, not availability. A
/// layout or policy value must *match* the reference report that the reference
/// pass wrote beside the FASTA; the plan fingerprint compares the two before a
/// genotype is decoded and a mismatch is a hard error, never a warning, because
/// a reference written under one policy and a dataset written under another are
/// silently misaligned rather than visibly broken. The flags exist so a CLI run
/// *can* match — a multi-chromosome ingest and a non-default reference are
/// otherwise unreachable from a command line — not so a mismatch can be
/// tolerated.
fn trees_settings_from_args(a: &ConvertArgs) -> Result<TreesIngestSettings, Box<dyn Error>> {
    let settings = TreesIngestSettings::from_cli(&TreesCliFlags {
        trees_path: a.trees.as_deref(),
        chroms: a.trees_chroms.as_deref(),
        allele_labelling: a.trees_allele_labelling.as_deref(),
        alt_major_fraction: a.trees_alt_major_fraction,
        alt_major_seed: a.trees_alt_major_seed,
        memory_ceiling_bytes: a.trees_memory_ceiling_bytes,
        reference_report: a.trees_reference_report.as_deref(),
    })?;
    // `path()` is the single home for the --trees rule; calling it here turns it
    // into a startup error instead of a mid-run one.
    settings.path()?;
    Ok(settings)
}

/// Resolve the BGEN export settings from the CLI.
fn bgen_export_settings_from_args(a: &ConvertArgs) -> Result<BgenExportSettings, Box<dyn Error>> {
    use crate::bgen::write::BgenWriteOptions;

    if a.bgen_bits == 0 || a.bgen_bits > 32 {
        return Err(format!(
            "--bgen-bits must be between 1 and 32, got {}; the specification stores each \
             probability in that many bits",
            a.bgen_bits
        )
        .into());
    }
    Ok(BgenExportSettings {
        write: BgenWriteOptions {
            compression: a.bgen_compression,
            bits: a.bgen_bits,
        },
    })
}

/// The layout optimization the arguments ask for, before any file is read.
fn layout_request(a: &ConvertArgs) -> empiroar_convert::optimize_layout::LayoutOptimizationRequest {
    empiroar_convert::optimize_layout::LayoutOptimizationRequest {
        optimize_layout: a.optimize_layout,
        sample_set_config: a.sample_set_config.clone(),
        sample_set: a.sample_set.clone(),
        covariate_data: a.covariate_data.clone(),
        similarity_covariates: a.similarity_covariates.clone(),
        sample_id_column: a.sample_id_column.clone(),
        ordering_strategy: a.ordering_strategy.clone(),
    }
}

pub fn convert_config_from_args(
    a: ConvertArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<ConvertConfig, Box<dyn Error>> {
    let input_path = a.input.clone();
    let concat_samples = a.concat_samples.clone();
    let concat_outer = a.concat_outer;
    let bed_glob = a.bed_glob.clone();
    let bed_path = a.bed.clone();
    let bim_path = a.bim.clone();
    let fam_path = a.fam.clone();

    let output_path = a.output.clone();
    let chromosomes = crate::cli::common::parse_chromosomes_from_opt(a.chromosomes.clone())?;
    let chromosomes = if chromosomes.is_empty() {
        None
    } else {
        Some(chromosomes)
    };
    let num_threads = crate::cli::common::effective_thread_count(threads);
    let rows_per_batch = a.rows_per_batch;
    let batches_per_file = a.batches_per_file;
    let genotype_compression = a.genotype_compression;
    let description = a
        .annotations
        .catalog_description(crate::cli::embed_defaults::CONVERT_DESCRIPTION);
    let write_mode = a.write_mode;
    let backup_metadata = a.backup_metadata;
    let working_dir = a.working_dir.clone();
    let variant_list_file = a.variant_list.clone();
    let min_mac = a.variant_qc.min_mac;
    let max_mac = a.variant_qc.max_mac;
    let min_maf = a.variant_qc.min_maf;
    let max_maf = a.variant_qc.max_maf;
    let max_missingness = a.variant_qc.max_missing;
    let min_hwe_pvalue = a.min_hwe;
    let filter_sample_set_file = a.filter_samples.clone();
    let exclude_sample_set_file = a.exclude_samples.clone();
    let resource_profile_enabled = a.resource_profile;
    let resource_profile_interval_seconds =
        crate::cli::common::clamped_resource_profile_interval(a.resource_profile_interval);
    let resource_profile_output_timeseries = a.resource_profile_output_timeseries.clone();

    let to = a.to;

    // One table decides what every mode accepts; see `mode_matrix`. Every export
    // reads the dataset at `--input`, so `--from` says nothing on those paths and
    // its rows match any value: clap has already collapsed "unset" into the
    // `plink` default by the time this runs, so there is no way to tell an
    // explicit `--from plink` from no flag at all.
    mode_matrix::validate(&a, a.from, to)?;
    let hard_calls = hard_call_choice_from_args(&a)?;

    // Only the ingest mode parses these: every other mode has already refused any
    // non-default `--vcf-*` flag via `reject_vcf_flags`, so there is no unusable
    // value left here for a wider match to catch.
    let vcf = match a.from {
        InputFormat::Vcf if to == OutputFormat::Roar => vcf_settings_from_args(&a)?,
        _ => VcfIngestSettings::default(),
    };
    let bgen = match a.from {
        InputFormat::Bgen if to == OutputFormat::Roar => bgen_settings_from_args(&a)?,
        _ => BgenIngestSettings::default(),
    };
    let bgen_export = match to {
        OutputFormat::Bgen => bgen_export_settings_from_args(&a)?,
        _ => BgenExportSettings::default(),
    };
    let pgen = match a.from {
        InputFormat::Pgen if to == OutputFormat::Roar => pgen_settings_from_args(&a)?,
        _ => PgenIngestSettings::default(),
    };
    let trees = match a.from {
        InputFormat::Trees if to == OutputFormat::Roar => trees_settings_from_args(&a)?,
        _ => TreesIngestSettings::default(),
    };

    let layout_optimization =
        empiroar_convert::optimize_layout::LayoutOptimization::resolve(&layout_request(&a))?;

    if !concat_samples.is_empty() {
        if a.reference.is_some() {
            return Err(
                "--reference cannot be used with --concat-samples: concat does not realign. \
                 Drop --reference; the output keeps the inputs' reference_used value."
                    .into(),
            );
        }
        if matches!(
            layout_optimization,
            empiroar_convert::optimize_layout::LayoutOptimization::Active(_)
        ) {
            return Err(
                "--optimize-layout cannot permute samples during --concat-samples. \
                 Concatenate first, then re-run `convert --from roar` with --sample-set \
                 if you need ancestry blocks."
                    .into(),
            );
        }
    }

    Ok(ConvertConfig {
        input_path,
        concat_samples,
        concat_outer,
        bed_path,
        bim_path,
        fam_path,
        bed_glob,
        from: match a.from {
            InputFormat::Plink => ConvertInputFormat::Plink,
            InputFormat::Roar => ConvertInputFormat::Roar,
            InputFormat::Vcf => ConvertInputFormat::Vcf,
            InputFormat::Bgen => ConvertInputFormat::Bgen,
            InputFormat::Pgen => ConvertInputFormat::Pgen,
            InputFormat::Trees => ConvertInputFormat::Trees,
        },
        to: match to {
            OutputFormat::Roar => ConvertOutputFormat::Roar,
            OutputFormat::Plink => ConvertOutputFormat::Plink,
            OutputFormat::Vcf => ConvertOutputFormat::Vcf,
            OutputFormat::Bgen => ConvertOutputFormat::Bgen,
            OutputFormat::Pgen => ConvertOutputFormat::Pgen,
            OutputFormat::Tsv => ConvertOutputFormat::Tsv,
        },
        output_path,
        chromosomes,
        num_threads,
        rows_per_batch,
        batches_per_file,
        genotype_compression,
        description,
        write_mode,
        backup_metadata,
        variant_list_file,
        min_mac,
        max_mac,
        min_maf,
        max_maf,
        max_missingness,
        min_hwe_pvalue,
        filter_sample_set_file,
        exclude_sample_set_file,
        working_dir,
        resource_profile_enabled,
        resource_profile_interval_seconds,
        resource_profile_output_timeseries,
        layout_optimization,
        reference_path: a.reference.clone(),
        reference_unaligned_variants: a.reference_unaligned_variants,
        bim_ref_allele: a.bim_ref_allele,
        ref_from_id: a.ref_from_id,
        embed_variant_qc: a.embed_variant_qc,
        embed_variant_qc_hwe: a.embed_variant_qc_hwe,
        hard_calls,
        vcf,
        bgen,
        bgen_export,
        pgen,
        trees,
    })
}
