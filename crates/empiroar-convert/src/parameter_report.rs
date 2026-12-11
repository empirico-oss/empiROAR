//! Resolved-parameter report for a convert invocation.
//!
//! Convert writes no sidecar. Provenance is the occurrence set captured at the
//! CLI or Python boundary. A value that equals a documented default is still
//! explicit when that name is in the set. An empty set, the contract for a
//! Rust-constructed [`ConvertConfig`], records every entry as default.
//!
//! Report names are the clap field ids. Annotation and process flags are
//! absent. `num_threads` is included; its occurrence name is `threads`, which
//! the occurrence extractor excludes, so the boundary sets
//! [`ConvertInvocation::threads_explicit`] beside the set.
//!
//! Layout, VCF, BGEN, PGEN, and tree-sequence flags are stored on the
//! invocation rather than recovered from the resolved config. Those configs
//! drop or rename the operator values once a mode is inactive, and the report
//! must still name every clap field.

use std::collections::BTreeSet;

use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterReportError, ParameterSource,
};
use serde_json::{json, Value};

use crate::run::{ConvertConfig, ConvertInputFormat, ConvertOutputFormat, ConvertOutputPlan};
use empiroar_core::hard_call_rule::HardCallChoice;

/// Clap field ids that are not independent report entries.
///
/// `run_id` and `description` are annotations. `threads` is recorded as
/// `num_threads`.
pub const REPORT_ALLOWLIST: &[&str] = &["run_id", "description", "threads"];

/// Operator values that the resolved [`ConvertConfig`] does not keep.
///
/// Defaults match the clap defaults, so a Rust-constructed config reports
/// them as default.
#[derive(Debug, Clone)]
pub struct ConvertReportFlags {
    pub optimize_layout: bool,
    pub sample_set_config: Option<String>,
    pub sample_set: Vec<String>,
    pub covariate_data: Option<String>,
    pub similarity_covariates: String,
    pub sample_id_column: String,
    pub ordering_strategy: String,
    pub vcf_multiallelic: String,
    pub vcf_symbolic_alt: String,
    pub vcf_unknown_contig: String,
    pub vcf_ploidy: String,
    pub vcf_half_call: String,
    pub vcf_index_cache: String,
    pub vcf_remote_access: String,
    pub vcf_reference_check: bool,
    pub bgen_symbolic_allele: String,
    pub bgen_index_cache: String,
    pub bgen_remote_access: String,
    pub bgen_bits: u8,
    pub bgen_compression: String,
    pub pgen_remote_access: String,
    pub trees_chroms: Option<String>,
    pub trees_allele_labelling: Option<String>,
    pub trees_alt_major_fraction: Option<f64>,
    pub trees_alt_major_seed: Option<u64>,
}

impl ConvertReportFlags {
    /// Operator spellings the resolved config does not keep.
    ///
    /// Enum values are the clap names (`split`, `error`, `zlib`), not Rust
    /// debug spellings.
    pub fn from_operator(
        optimize_layout: bool,
        sample_set_config: Option<String>,
        sample_set: Vec<String>,
        covariate_data: Option<String>,
        similarity_covariates: impl Into<String>,
        sample_id_column: impl Into<String>,
        ordering_strategy: impl Into<String>,
        vcf_multiallelic: impl Into<String>,
        vcf_symbolic_alt: impl Into<String>,
        vcf_unknown_contig: impl Into<String>,
        vcf_ploidy: impl Into<String>,
        vcf_half_call: impl Into<String>,
        vcf_index_cache: impl Into<String>,
        vcf_remote_access: impl Into<String>,
        vcf_reference_check: bool,
        bgen_symbolic_allele: impl Into<String>,
        bgen_index_cache: impl Into<String>,
        bgen_remote_access: impl Into<String>,
        bgen_bits: u8,
        bgen_compression: impl Into<String>,
        pgen_remote_access: impl Into<String>,
        trees_chroms: Option<String>,
        trees_allele_labelling: Option<String>,
        trees_alt_major_fraction: Option<f64>,
        trees_alt_major_seed: Option<u64>,
    ) -> Self {
        Self {
            optimize_layout,
            sample_set_config,
            sample_set,
            covariate_data,
            similarity_covariates: similarity_covariates.into(),
            sample_id_column: sample_id_column.into(),
            ordering_strategy: ordering_strategy.into(),
            vcf_multiallelic: vcf_multiallelic.into(),
            vcf_symbolic_alt: vcf_symbolic_alt.into(),
            vcf_unknown_contig: vcf_unknown_contig.into(),
            vcf_ploidy: vcf_ploidy.into(),
            vcf_half_call: vcf_half_call.into(),
            vcf_index_cache: vcf_index_cache.into(),
            vcf_remote_access: vcf_remote_access.into(),
            vcf_reference_check,
            bgen_symbolic_allele: bgen_symbolic_allele.into(),
            bgen_index_cache: bgen_index_cache.into(),
            bgen_remote_access: bgen_remote_access.into(),
            bgen_bits,
            bgen_compression: bgen_compression.into(),
            pgen_remote_access: pgen_remote_access.into(),
            trees_chroms,
            trees_allele_labelling,
            trees_alt_major_fraction,
            trees_alt_major_seed,
        }
    }
}

impl Default for ConvertReportFlags {
    fn default() -> Self {
        Self {
            optimize_layout: true,
            sample_set_config: None,
            sample_set: Vec::new(),
            covariate_data: None,
            similarity_covariates: "PC1,PC2,PC3,PC4".to_string(),
            sample_id_column: "person_id".to_string(),
            ordering_strategy: "hilbert".to_string(),
            vcf_multiallelic: "split".to_string(),
            vcf_symbolic_alt: "error".to_string(),
            vcf_unknown_contig: "error".to_string(),
            vcf_ploidy: "collapse".to_string(),
            vcf_half_call: "missing".to_string(),
            vcf_index_cache: "auto".to_string(),
            vcf_remote_access: "range".to_string(),
            vcf_reference_check: false,
            bgen_symbolic_allele: "error".to_string(),
            bgen_index_cache: "auto".to_string(),
            bgen_remote_access: "range".to_string(),
            bgen_bits: 8,
            bgen_compression: "zlib".to_string(),
            pgen_remote_access: "range".to_string(),
            trees_chroms: None,
            trees_allele_labelling: None,
            trees_alt_major_fraction: None,
            trees_alt_major_seed: None,
        }
    }
}

/// A resolved convert config plus the boundary's occurrence set.
///
/// `ConvertConfig` literals name every field, so the set is not stored on the
/// config. A constructed config that never saw a boundary uses
/// [`ConvertInvocation::from_config`].
#[derive(Debug)]
pub struct ConvertInvocation {
    pub config: ConvertConfig,
    pub flags: ConvertReportFlags,
    /// Canonical field names the operator passed. Not compared to defaults.
    pub explicit: BTreeSet<String>,
    pub source: ParameterSource,
    /// `--threads` / the Python `threads` keyword. The occurrence extractor
    /// excludes `threads`, so this is recorded beside the set.
    pub threads_explicit: bool,
}

impl ConvertInvocation {
    /// Rust-constructed config: every report entry is default.
    pub fn from_config(config: ConvertConfig) -> Self {
        Self {
            config,
            flags: ConvertReportFlags::default(),
            explicit: BTreeSet::new(),
            source: ParameterSource::Cli,
            threads_explicit: false,
        }
    }

    pub fn parameter_report(&self) -> Result<ParameterReport, ParameterReportError> {
        parameter_report(self)
    }
}

/// Build the report. Membership in `explicit` decides origin.
pub fn parameter_report(
    invocation: &ConvertInvocation,
) -> Result<ParameterReport, ParameterReportError> {
    let config = &invocation.config;
    let flags = &invocation.flags;
    let explicit = &invocation.explicit;
    let source = invocation.source;
    let mut builder = ParameterReportBuilder::new();

    builder = push(
        builder,
        "to",
        ParameterKind::Parameter,
        json!(output_name(config.to)),
        explicit.contains("to"),
        source,
    )?;
    builder = push(
        builder,
        "from",
        ParameterKind::Parameter,
        json!(input_name(config.from)),
        explicit.contains("from"),
        source,
    )?;
    builder = push_opt_input(builder, "input", &config.input_path, explicit, source)?;
    builder = push_opt_input(builder, "bed_glob", &config.bed_glob, explicit, source)?;
    builder = push_opt_input(builder, "bed", &config.bed_path, explicit, source)?;
    builder = push_opt_input(builder, "bim", &config.bim_path, explicit, source)?;
    builder = push_opt_input(builder, "fam", &config.fam_path, explicit, source)?;
    builder = push(
        builder,
        "output",
        ParameterKind::Input,
        json!(config.output_path),
        explicit.contains("output"),
        source,
    )?;
    builder = push(
        builder,
        "chromosomes",
        ParameterKind::Parameter,
        json!(config.chromosomes),
        explicit.contains("chromosomes"),
        source,
    )?;
    builder = push(
        builder,
        "write_mode",
        ParameterKind::Parameter,
        json!(config.write_mode.to_string()),
        explicit.contains("write_mode"),
        source,
    )?;
    builder = push(
        builder,
        "rows_per_batch",
        ParameterKind::Parameter,
        json!(config.rows_per_batch),
        explicit.contains("rows_per_batch"),
        source,
    )?;
    builder = push(
        builder,
        "batches_per_file",
        ParameterKind::Parameter,
        json!(config.batches_per_file),
        explicit.contains("batches_per_file"),
        source,
    )?;
    builder = push(
        builder,
        "genotype_compression",
        ParameterKind::Parameter,
        json!(config.genotype_compression.to_string()),
        explicit.contains("genotype_compression"),
        source,
    )?;
    builder = push(
        builder,
        "backup_metadata",
        ParameterKind::Parameter,
        json!(config.backup_metadata),
        explicit.contains("backup_metadata"),
        source,
    )?;
    builder = push_opt_input(
        builder,
        "variant_list",
        &config.variant_list_file,
        explicit,
        source,
    )?;
    builder = push_opt_param(builder, "min_mac", config.min_mac, explicit, source)?;
    builder = push_opt_param(builder, "max_mac", config.max_mac, explicit, source)?;
    builder = push_opt_param(builder, "min_maf", config.min_maf, explicit, source)?;
    builder = push_opt_param(builder, "max_maf", config.max_maf, explicit, source)?;
    builder = push_opt_param(
        builder,
        "max_missing",
        config.max_missingness,
        explicit,
        source,
    )?;
    builder = push_opt_param(builder, "min_hwe", config.min_hwe_pvalue, explicit, source)?;
    builder = push_opt_input(
        builder,
        "filter_samples",
        &config.filter_sample_set_file,
        explicit,
        source,
    )?;
    builder = push_opt_input(
        builder,
        "exclude_samples",
        &config.exclude_sample_set_file,
        explicit,
        source,
    )?;
    builder = push(
        builder,
        "concat_samples",
        ParameterKind::Input,
        json!(config.concat_samples),
        explicit.contains("concat_samples"),
        source,
    )?;
    builder = push(
        builder,
        "concat_outer",
        ParameterKind::Parameter,
        json!(config.concat_outer),
        explicit.contains("concat_outer"),
        source,
    )?;
    builder = push(
        builder,
        "working_dir",
        ParameterKind::Parameter,
        json!(config.working_dir),
        explicit.contains("working_dir"),
        source,
    )?;
    builder = push(
        builder,
        "resource_profile",
        ParameterKind::Parameter,
        json!(config.resource_profile_enabled),
        explicit.contains("resource_profile"),
        source,
    )?;
    builder = push(
        builder,
        "resource_profile_interval",
        ParameterKind::Parameter,
        json!(config.resource_profile_interval_seconds),
        explicit.contains("resource_profile_interval"),
        source,
    )?;
    builder = push_opt_input(
        builder,
        "resource_profile_output_timeseries",
        &config.resource_profile_output_timeseries,
        explicit,
        source,
    )?;
    builder = push(
        builder,
        "optimize_layout",
        ParameterKind::Parameter,
        json!(flags.optimize_layout),
        explicit.contains("optimize_layout"),
        source,
    )?;
    builder = push_layout(builder, flags, explicit, source)?;
    builder = push_opt_input(
        builder,
        "reference",
        &config.reference_path,
        explicit,
        source,
    )?;
    builder = push(
        builder,
        "reference_unaligned_variants",
        ParameterKind::Parameter,
        json!(config.reference_unaligned_variants.as_metadata_str()),
        explicit.contains("reference_unaligned_variants"),
        source,
    )?;
    builder = push(
        builder,
        "bim_ref_allele",
        ParameterKind::Parameter,
        json!(config.bim_ref_allele.as_metadata_str()),
        explicit.contains("bim_ref_allele"),
        source,
    )?;
    builder = push(
        builder,
        "ref_from_id",
        ParameterKind::Parameter,
        json!(config.ref_from_id),
        explicit.contains("ref_from_id"),
        source,
    )?;
    builder = push(
        builder,
        "embed_variant_qc",
        ParameterKind::Parameter,
        json!(config.embed_variant_qc),
        explicit.contains("embed_variant_qc"),
        source,
    )?;
    builder = push(
        builder,
        "embed_variant_qc_hwe",
        ParameterKind::Parameter,
        json!(config.embed_variant_qc_hwe),
        explicit.contains("embed_variant_qc_hwe"),
        source,
    )?;
    builder = push_hard_calls(builder, config, explicit, source)?;
    builder = push_vcf(builder, config, flags, explicit, source)?;
    builder = push_bgen(builder, config, flags, explicit, source)?;
    builder = push_pgen(builder, config, flags, explicit, source)?;
    builder = push_trees(builder, config, flags, explicit, source)?;
    builder = push(
        builder,
        "num_threads",
        ParameterKind::Parameter,
        json!(config.num_threads),
        invocation.threads_explicit,
        source,
    )?;
    let report = builder.build()?;
    let plan = ConvertOutputPlan::resolve(config);
    let mode = convert_mode_label(plan, config.from);
    let active = active_entries_for(plan, config, flags);
    report.with_active_mode(mode, active)
}

fn convert_mode_label(plan: ConvertOutputPlan, from: ConvertInputFormat) -> &'static str {
    match plan {
        ConvertOutputPlan::Export(ConvertOutputFormat::Plink) => "roar -> plink export",
        ConvertOutputPlan::Export(ConvertOutputFormat::Vcf) => "roar -> vcf export",
        ConvertOutputPlan::Export(ConvertOutputFormat::Bgen) => "roar -> bgen export",
        ConvertOutputPlan::Export(ConvertOutputFormat::Pgen) => "roar -> pgen export",
        ConvertOutputPlan::Export(ConvertOutputFormat::Tsv) => "roar -> tsv export",
        ConvertOutputPlan::Export(ConvertOutputFormat::Roar) | ConvertOutputPlan::RoarRewrite => {
            "roar -> roar rewrite"
        }
        ConvertOutputPlan::ConcatSamples => match from {
            ConvertInputFormat::Bgen => "bgen -> roar concat-samples",
            _ => "roar -> roar concat-samples",
        },
        ConvertOutputPlan::Ingest(ConvertInputFormat::Plink) => "plink -> roar ingest",
        ConvertOutputPlan::Ingest(ConvertInputFormat::Vcf) => "vcf -> roar ingest",
        ConvertOutputPlan::Ingest(ConvertInputFormat::Bgen) => "bgen -> roar ingest",
        ConvertOutputPlan::Ingest(ConvertInputFormat::Pgen) => "pgen -> roar ingest",
        ConvertOutputPlan::Ingest(ConvertInputFormat::Trees) => "trees -> roar ingest",
        ConvertOutputPlan::Ingest(ConvertInputFormat::Roar) => "roar -> roar rewrite",
    }
}

fn active_entries_for(
    plan: ConvertOutputPlan,
    config: &ConvertConfig,
    flags: &ConvertReportFlags,
) -> Vec<&'static str> {
    let mut active = vec!["to", "output", "chromosomes", "write_mode", "num_threads"];
    match plan {
        ConvertOutputPlan::Export(to) => {
            active.extend_from_slice(&["input", "variant_list", "filter_samples"]);
            match to {
                ConvertOutputFormat::Pgen | ConvertOutputFormat::Tsv => {
                    active.push("exclude_samples");
                }
                ConvertOutputFormat::Vcf => {
                    active.extend_from_slice(&["exclude_samples", "reference"]);
                }
                ConvertOutputFormat::Bgen => {
                    active.extend_from_slice(&["exclude_samples", "bgen_bits", "bgen_compression"]);
                }
                ConvertOutputFormat::Plink => {
                    active.extend_from_slice(&[
                        "min_mac",
                        "max_mac",
                        "min_maf",
                        "max_maf",
                        "max_missing",
                        "min_hwe",
                    ]);
                }
                ConvertOutputFormat::Roar => {}
            }
        }
        ConvertOutputPlan::RoarRewrite
        | ConvertOutputPlan::ConcatSamples
        | ConvertOutputPlan::Ingest(_) => {
            active.extend_from_slice(&[
                "from",
                "rows_per_batch",
                "batches_per_file",
                "genotype_compression",
                "backup_metadata",
                "working_dir",
                "resource_profile",
            ]);
            if config.resource_profile_enabled {
                active.extend_from_slice(&[
                    "resource_profile_interval",
                    "resource_profile_output_timeseries",
                ]);
            }
            if !matches!(plan, ConvertOutputPlan::ConcatSamples) {
                active.push("embed_variant_qc");
                if config.embed_variant_qc {
                    active.push("embed_variant_qc_hwe");
                }
                active.push("optimize_layout");
                if matches!(
                    config.layout_optimization,
                    crate::optimize_layout::LayoutOptimization::Active(_)
                ) {
                    active.extend_from_slice(&[
                        "ordering_strategy",
                        "sample_set_config",
                        "sample_set",
                        "covariate_data",
                    ]);
                    if flags.covariate_data.is_some() {
                        active.extend_from_slice(&["similarity_covariates", "sample_id_column"]);
                    }
                }
            }
            match plan {
                ConvertOutputPlan::RoarRewrite
                | ConvertOutputPlan::Ingest(ConvertInputFormat::Roar) => {
                    active.push("input");
                }
                ConvertOutputPlan::ConcatSamples => {
                    active.extend_from_slice(&["concat_samples", "concat_outer"]);
                    if config.from == ConvertInputFormat::Bgen {
                        push_active_bgen_ingest(&mut active);
                        push_active_hard_calls(config, &mut active);
                    } else {
                        active.push("input");
                    }
                }
                ConvertOutputPlan::Ingest(ConvertInputFormat::Plink) => {
                    active.extend_from_slice(&[
                        "bed",
                        "bim",
                        "fam",
                        "bed_glob",
                        "variant_list",
                        "filter_samples",
                        "min_mac",
                        "max_mac",
                        "min_maf",
                        "max_maf",
                        "max_missing",
                        "min_hwe",
                        "reference",
                        "bim_ref_allele",
                        "ref_from_id",
                    ]);
                    if config.reference_path.is_some()
                        || config.ref_from_id
                        || config.bim_ref_allele != empiroar_core::BimRefAllele::Unknown
                    {
                        active.push("reference_unaligned_variants");
                    }
                }
                ConvertOutputPlan::Ingest(ConvertInputFormat::Vcf) => {
                    active.extend_from_slice(&[
                        "vcf",
                        "vcf_glob",
                        "vcf_multiallelic",
                        "vcf_symbolic_alt",
                        "vcf_unknown_contig",
                        "vcf_ploidy",
                        "vcf_half_call",
                        "vcf_index_cache",
                        "vcf_remote_access",
                        "vcf_read_block_size",
                        "vcf_reference_check",
                    ]);
                    if flags.vcf_reference_check || config.reference_path.is_some() {
                        active.push("reference");
                    }
                    push_active_hard_calls(config, &mut active);
                }
                ConvertOutputPlan::Ingest(ConvertInputFormat::Bgen) => {
                    push_active_bgen_ingest(&mut active);
                    push_active_hard_calls(config, &mut active);
                }
                ConvertOutputPlan::Ingest(ConvertInputFormat::Pgen) => {
                    active.extend_from_slice(&[
                        "pgen",
                        "pgen_glob",
                        "pgen_pvar",
                        "pgen_psam",
                        "pgen_remote_access",
                        "pgen_read_block_size",
                    ]);
                    push_active_hard_calls(config, &mut active);
                }
                ConvertOutputPlan::Ingest(ConvertInputFormat::Trees) => {
                    active.extend_from_slice(&[
                        "trees",
                        "trees_chroms",
                        "trees_allele_labelling",
                        "trees_alt_major_fraction",
                        "trees_alt_major_seed",
                        "trees_memory_ceiling_bytes",
                        "trees_reference_report",
                        "reference",
                    ]);
                    if config.reference_path.is_some() {
                        active.push("reference_unaligned_variants");
                    }
                }
                ConvertOutputPlan::Export(_) => unreachable!("handled in outer match"),
            }
        }
    }
    active
}

fn push_active_bgen_ingest(active: &mut Vec<&'static str>) {
    active.extend_from_slice(&[
        "bgen",
        "bgen_glob",
        "bgen_sample",
        "bgen_symbolic_allele",
        "bgen_index_cache",
        "bgen_remote_access",
        "bgen_read_block_size",
    ]);
}

fn push_active_hard_calls(config: &ConvertConfig, active: &mut Vec<&'static str>) {
    active.push("hard_calls");
    match config.hard_calls {
        Some(HardCallChoice::Probability { .. }) => {
            active.push("hard_call_min_probability");
        }
        Some(HardCallChoice::Dosage { .. }) => {
            active.push("hard_call_max_dosage_distance");
        }
        Some(HardCallChoice::File) | None => {}
    }
}

fn push_layout(
    mut builder: ParameterReportBuilder,
    flags: &ConvertReportFlags,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    builder = push_opt_input(
        builder,
        "sample_set_config",
        &flags.sample_set_config,
        explicit,
        source,
    )?;
    builder = push(
        builder,
        "sample_set",
        ParameterKind::Parameter,
        json!(flags.sample_set),
        explicit.contains("sample_set"),
        source,
    )?;
    builder = push_opt_input(
        builder,
        "covariate_data",
        &flags.covariate_data,
        explicit,
        source,
    )?;
    builder = push(
        builder,
        "similarity_covariates",
        ParameterKind::Parameter,
        json!(flags.similarity_covariates),
        explicit.contains("similarity_covariates"),
        source,
    )?;
    builder = push(
        builder,
        "sample_id_column",
        ParameterKind::Parameter,
        json!(flags.sample_id_column),
        explicit.contains("sample_id_column"),
        source,
    )?;
    builder = push(
        builder,
        "ordering_strategy",
        ParameterKind::Parameter,
        json!(flags.ordering_strategy),
        explicit.contains("ordering_strategy"),
        source,
    )?;
    Ok(builder)
}

/// `--hard-calls` and the threshold its rule uses, as applied: a rule given
/// without its threshold reports the default it runs with. The threshold the
/// rule does not use is null.
fn push_hard_calls(
    mut builder: ParameterReportBuilder,
    config: &ConvertConfig,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    // Through the f32's shortest decimal, as `metadata.json` writes it: widening
    // the f32 itself would report 0.9 as 0.8999999761581421.
    let reported = |threshold: f32| -> f64 {
        threshold
            .to_string()
            .parse()
            .expect("an f32 prints as a decimal f64 parses")
    };
    let (min_probability, max_dosage_distance) = match config.hard_calls {
        Some(HardCallChoice::Probability { min_probability }) => {
            (Some(reported(min_probability)), None)
        }
        Some(HardCallChoice::Dosage {
            max_dosage_distance,
        }) => (None, Some(reported(max_dosage_distance))),
        Some(HardCallChoice::File) | None => (None, None),
    };
    builder = push_opt_param(
        builder,
        "hard_calls",
        config.hard_calls.map(|choice| choice.name()),
        explicit,
        source,
    )?;
    builder = push_opt_param(
        builder,
        "hard_call_min_probability",
        min_probability,
        explicit,
        source,
    )?;
    builder = push_opt_param(
        builder,
        "hard_call_max_dosage_distance",
        max_dosage_distance,
        explicit,
        source,
    )?;
    Ok(builder)
}

fn push_vcf(
    mut builder: ParameterReportBuilder,
    config: &ConvertConfig,
    flags: &ConvertReportFlags,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let vcf = &config.vcf;
    let p = ParameterKind::Parameter;
    builder = push_opt_input(builder, "vcf", &vcf.input, explicit, source)?;
    builder = push_opt_input(builder, "vcf_glob", &vcf.glob, explicit, source)?;
    builder = push(
        builder,
        "vcf_multiallelic",
        p,
        json!(flags.vcf_multiallelic),
        explicit.contains("vcf_multiallelic"),
        source,
    )?;
    builder = push(
        builder,
        "vcf_symbolic_alt",
        p,
        json!(flags.vcf_symbolic_alt),
        explicit.contains("vcf_symbolic_alt"),
        source,
    )?;
    builder = push(
        builder,
        "vcf_unknown_contig",
        p,
        json!(flags.vcf_unknown_contig),
        explicit.contains("vcf_unknown_contig"),
        source,
    )?;
    builder = push(
        builder,
        "vcf_ploidy",
        p,
        json!(flags.vcf_ploidy),
        explicit.contains("vcf_ploidy"),
        source,
    )?;
    builder = push(
        builder,
        "vcf_half_call",
        p,
        json!(flags.vcf_half_call),
        explicit.contains("vcf_half_call"),
        source,
    )?;
    builder = push(
        builder,
        "vcf_index_cache",
        p,
        json!(flags.vcf_index_cache),
        explicit.contains("vcf_index_cache"),
        source,
    )?;
    builder = push(
        builder,
        "vcf_remote_access",
        p,
        json!(flags.vcf_remote_access),
        explicit.contains("vcf_remote_access"),
        source,
    )?;
    builder = push(
        builder,
        "vcf_read_block_size",
        p,
        json!(vcf.read_block_bytes),
        explicit.contains("vcf_read_block_size"),
        source,
    )?;
    builder = push(
        builder,
        "vcf_reference_check",
        p,
        json!(flags.vcf_reference_check),
        explicit.contains("vcf_reference_check"),
        source,
    )?;
    Ok(builder)
}

fn push_bgen(
    mut builder: ParameterReportBuilder,
    config: &ConvertConfig,
    flags: &ConvertReportFlags,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let bgen = &config.bgen;
    let p = ParameterKind::Parameter;
    builder = push_opt_input(builder, "bgen", &bgen.input, explicit, source)?;
    builder = push_opt_input(builder, "bgen_glob", &bgen.glob, explicit, source)?;
    builder = push_opt_input(builder, "bgen_sample", &bgen.sample_file, explicit, source)?;
    builder = push(
        builder,
        "bgen_symbolic_allele",
        p,
        json!(flags.bgen_symbolic_allele),
        explicit.contains("bgen_symbolic_allele"),
        source,
    )?;
    builder = push(
        builder,
        "bgen_index_cache",
        p,
        json!(flags.bgen_index_cache),
        explicit.contains("bgen_index_cache"),
        source,
    )?;
    builder = push(
        builder,
        "bgen_remote_access",
        p,
        json!(flags.bgen_remote_access),
        explicit.contains("bgen_remote_access"),
        source,
    )?;
    builder = push(
        builder,
        "bgen_read_block_size",
        p,
        json!(bgen.read_block_bytes),
        explicit.contains("bgen_read_block_size"),
        source,
    )?;
    builder = push(
        builder,
        "bgen_bits",
        p,
        json!(flags.bgen_bits),
        explicit.contains("bgen_bits"),
        source,
    )?;
    builder = push(
        builder,
        "bgen_compression",
        p,
        json!(flags.bgen_compression),
        explicit.contains("bgen_compression"),
        source,
    )?;
    Ok(builder)
}

fn push_pgen(
    mut builder: ParameterReportBuilder,
    config: &ConvertConfig,
    flags: &ConvertReportFlags,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let pgen = &config.pgen;
    let p = ParameterKind::Parameter;
    builder = push_opt_input(builder, "pgen", &pgen.input, explicit, source)?;
    builder = push_opt_input(builder, "pgen_glob", &pgen.glob, explicit, source)?;
    builder = push_opt_input(builder, "pgen_pvar", &pgen.pvar, explicit, source)?;
    builder = push_opt_input(builder, "pgen_psam", &pgen.psam, explicit, source)?;
    builder = push(
        builder,
        "pgen_remote_access",
        p,
        json!(flags.pgen_remote_access),
        explicit.contains("pgen_remote_access"),
        source,
    )?;
    builder = push(
        builder,
        "pgen_read_block_size",
        p,
        json!(pgen.read_block_bytes),
        explicit.contains("pgen_read_block_size"),
        source,
    )?;
    Ok(builder)
}

fn push_trees(
    mut builder: ParameterReportBuilder,
    config: &ConvertConfig,
    flags: &ConvertReportFlags,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    let trees = &config.trees;
    builder = push_opt_input(builder, "trees", &trees.trees_path, explicit, source)?;
    builder = push_opt_param(
        builder,
        "trees_chroms",
        flags.trees_chroms.clone(),
        explicit,
        source,
    )?;
    builder = push_opt_param(
        builder,
        "trees_allele_labelling",
        flags.trees_allele_labelling.clone(),
        explicit,
        source,
    )?;
    builder = push_opt_param(
        builder,
        "trees_alt_major_fraction",
        flags.trees_alt_major_fraction,
        explicit,
        source,
    )?;
    builder = push_opt_param(
        builder,
        "trees_alt_major_seed",
        flags.trees_alt_major_seed,
        explicit,
        source,
    )?;
    builder = push_opt_param(
        builder,
        "trees_memory_ceiling_bytes",
        trees.memory_ceiling_bytes,
        explicit,
        source,
    )?;
    builder = push_opt_input(
        builder,
        "trees_reference_report",
        &trees.reference_report,
        explicit,
        source,
    )?;
    Ok(builder)
}

fn push_opt_input(
    builder: ParameterReportBuilder,
    name: &str,
    value: &Option<String>,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    push(
        builder,
        name,
        ParameterKind::Input,
        match value {
            Some(value) => json!(value),
            None => Value::Null,
        },
        explicit.contains(name),
        source,
    )
}

fn push_opt_param<T: serde::Serialize>(
    builder: ParameterReportBuilder,
    name: &str,
    value: Option<T>,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    push(
        builder,
        name,
        ParameterKind::Parameter,
        match value {
            Some(value) => json!(value),
            None => Value::Null,
        },
        explicit.contains(name),
        source,
    )
}

fn push(
    builder: ParameterReportBuilder,
    name: &str,
    kind: ParameterKind,
    value: Value,
    occurred: bool,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    if occurred {
        builder.explicit(name, kind, value, source)
    } else {
        builder.defaulted(name, kind, value)
    }
}

fn output_name(format: ConvertOutputFormat) -> &'static str {
    match format {
        ConvertOutputFormat::Roar => "roar",
        ConvertOutputFormat::Plink => "plink",
        ConvertOutputFormat::Vcf => "vcf",
        ConvertOutputFormat::Bgen => "bgen",
        ConvertOutputFormat::Pgen => "pgen",
        ConvertOutputFormat::Tsv => "tsv",
    }
}

fn input_name(format: ConvertInputFormat) -> &'static str {
    match format {
        ConvertInputFormat::Plink => "plink",
        ConvertInputFormat::Roar => "roar",
        ConvertInputFormat::Vcf => "vcf",
        ConvertInputFormat::Bgen => "bgen",
        ConvertInputFormat::Pgen => "pgen",
        ConvertInputFormat::Trees => "trees",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_runtime::parameter_report::{ParameterKind, ParameterOrigin, ParameterSource};

    fn config() -> ConvertConfig {
        ConvertConfig {
            input_path: None,
            concat_samples: Vec::new(),
            concat_outer: false,
            bed_path: Some("a.bed".to_string()),
            bim_path: Some("a.bim".to_string()),
            fam_path: Some("a.fam".to_string()),
            bed_glob: None,
            from: ConvertInputFormat::Plink,
            to: ConvertOutputFormat::Roar,
            output_path: "out.roar".to_string(),
            chromosomes: None,
            num_threads: 1,
            rows_per_batch: 1000,
            batches_per_file: 10,
            genotype_compression:
                empiroar_genotype_io::genotype_parquet_write::GenotypeColumnCompression::default(),
            description: "plink conversion".to_string(),
            write_mode: empiroar_storage::WriteMode::ErrorIfExists,
            backup_metadata: false,
            variant_list_file: None,
            min_mac: None,
            max_mac: None,
            min_maf: None,
            max_maf: None,
            max_missingness: None,
            min_hwe_pvalue: None,
            filter_sample_set_file: None,
            exclude_sample_set_file: None,
            working_dir: "/tmp/empiroar/convert".to_string(),
            resource_profile_enabled: false,
            resource_profile_interval_seconds: 10.0,
            resource_profile_output_timeseries: None,
            layout_optimization: crate::optimize_layout::LayoutOptimization::resolve(
                &crate::optimize_layout::LayoutOptimizationRequest {
                    optimize_layout: true,
                    sample_set_config: None,
                    sample_set: Vec::new(),
                    covariate_data: None,
                    similarity_covariates: "PC1,PC2,PC3,PC4".to_string(),
                    sample_id_column: "person_id".to_string(),
                    ordering_strategy: "hilbert".to_string(),
                },
            )
            .expect("layout"),
            reference_path: None,
            reference_unaligned_variants: empiroar_core::ReferenceUnalignedVariants::Keep,
            bim_ref_allele: empiroar_core::BimRefAllele::Unknown,
            ref_from_id: false,
            embed_variant_qc: false,
            embed_variant_qc_hwe: false,
            hard_calls: None,
            vcf: crate::vcf_ingest::VcfIngestSettings::default(),
            bgen: crate::bgen_ingest::BgenIngestSettings::default(),
            bgen_export: crate::bgen_export::BgenExportSettings::default(),
            pgen: crate::pgen_ingest::PgenIngestSettings::default(),
            trees: crate::trees_ingest::TreesIngestSettings::default(),
        }
    }

    fn entry<'a>(
        report: &'a ParameterReport,
        name: &str,
    ) -> &'a empiroar_runtime::parameter_report::ParameterEntry {
        report
            .entries()
            .iter()
            .find(|entry| entry.name() == name)
            .unwrap_or_else(|| panic!("missing {name}"))
    }

    #[test]
    fn empty_occurrence_set_is_default_or_derived() {
        let report = ConvertInvocation::from_config(config())
            .parameter_report()
            .expect("report");
        for item in report.entries() {
            assert_ne!(
                item.origin(),
                ParameterOrigin::Explicit,
                "{} must not be explicit without an occurrence",
                item.name()
            );
        }
        assert_eq!(entry(&report, "to").origin(), ParameterOrigin::Default);
        assert_eq!(entry(&report, "input").value(), &Value::Null);
        assert!(report
            .entries()
            .iter()
            .all(|item| item.name() != "description"));
        assert!(report.entries().iter().all(|item| item.name() != "run_id"));
    }

    #[test]
    fn rows_per_batch_at_the_default_value_stays_explicit() {
        let mut explicit = BTreeSet::new();
        explicit.insert("rows_per_batch".to_string());
        let mut invocation = ConvertInvocation::from_config(config());
        invocation.explicit = explicit;
        invocation.source = ParameterSource::Cli;
        let report = invocation.parameter_report().expect("report");
        let rows = entry(&report, "rows_per_batch");
        assert_eq!(rows.origin(), ParameterOrigin::Explicit);
        assert_eq!(rows.source(), Some(ParameterSource::Cli));
        assert_eq!(rows.value(), &json!(1000));
        assert_eq!(
            entry(&report, "batches_per_file").origin(),
            ParameterOrigin::Default
        );
    }

    #[test]
    fn export_format_is_reported_through_the_canonical_to_entry_only() {
        let mut config = config();
        config.to = ConvertOutputFormat::Plink;
        let mut invocation = ConvertInvocation::from_config(config);
        invocation.explicit.insert("to".to_string());
        let report = invocation.parameter_report().expect("report");
        let to = entry(&report, "to");
        assert_eq!(to.origin(), ParameterOrigin::Explicit);
        assert!(to.derived_from().is_empty());
        assert_eq!(to.value(), &json!("plink"));
        let json = report.to_json();
        let names: Vec<&str> = json
            .as_array()
            .expect("array")
            .iter()
            .filter_map(|row| row["name"].as_str())
            .collect();
        for retired in ["to_plink", "append_mode"] {
            assert!(!names.contains(&retired), "retired entry {retired}");
        }
    }

    #[test]
    fn to_json_keeps_the_report_without_logging() {
        let report = ConvertInvocation::from_config(config())
            .parameter_report()
            .expect("report");
        let json = report.to_json();
        let names: Vec<&str> = json
            .as_array()
            .expect("array")
            .iter()
            .map(|item| item["name"].as_str().expect("name"))
            .collect();
        assert!(names.contains(&"rows_per_batch"));
        assert!(names.contains(&"output"));
        assert!(names.contains(&"num_threads"));
        assert!(json
            .as_array()
            .unwrap()
            .iter()
            .all(|item| item.get("source").is_none()));
    }

    #[test]
    fn banner_names_convert_and_carries_no_run_id() {
        let report = ConvertInvocation::from_config(config())
            .parameter_report()
            .expect("report");
        let banner = report.format_banner("convert", None);
        assert!(banner.starts_with("convert parameters:"));
        assert!(banner.contains("convert inputs:"));
        assert!(!banner.contains("run_id="));
        assert!(banner.contains("rows_per_batch: 1000 [default]"));
    }

    #[test]
    fn logged_banner_does_not_create_a_metadata_directory() {
        let root = tempfile::tempdir().expect("tempdir");
        let mut built = config();
        built.output_path = root.path().join("out").to_string_lossy().into_owned();
        let report = ConvertInvocation::from_config(built)
            .parameter_report()
            .expect("report");
        report.log("convert", None);
        assert!(
            !root.path().join("metadata").exists(),
            "convert report log created a metadata directory"
        );
        assert!(!root.path().join("out").join("metadata").exists());
    }

    #[test]
    fn hard_calls_report_the_threshold_the_rule_applies() {
        let mut config = config();
        config.hard_calls = Some(HardCallChoice::Probability {
            min_probability: 0.9,
        });
        let mut invocation = ConvertInvocation::from_config(config);
        invocation.explicit.insert("hard_calls".to_string());
        let report = invocation.parameter_report().expect("report");

        let rule = entry(&report, "hard_calls");
        assert_eq!(rule.value(), &json!("probability"));
        assert_eq!(rule.origin(), ParameterOrigin::Explicit);
        let min_probability = entry(&report, "hard_call_min_probability");
        assert_eq!(min_probability.value(), &json!(0.9));
        assert_eq!(min_probability.origin(), ParameterOrigin::Default);
        assert_eq!(
            entry(&report, "hard_call_max_dosage_distance").value(),
            &Value::Null
        );
    }

    #[test]
    fn no_hard_calls_reports_every_hard_call_entry_as_null() {
        let report = ConvertInvocation::from_config(config())
            .parameter_report()
            .expect("report");
        for name in [
            "hard_calls",
            "hard_call_min_probability",
            "hard_call_max_dosage_distance",
        ] {
            assert_eq!(entry(&report, name).value(), &Value::Null, "{name}");
        }
    }

    #[test]
    fn threads_explicit_is_independent_of_the_occurrence_set() {
        let mut invocation = ConvertInvocation::from_config(config());
        invocation.threads_explicit = true;
        let report = invocation.parameter_report().expect("report");
        assert_eq!(
            entry(&report, "num_threads").origin(),
            ParameterOrigin::Explicit
        );
        assert_eq!(
            entry(&report, "num_threads").kind(),
            ParameterKind::Parameter
        );
    }

    #[test]
    fn roar_to_pgen_export_hides_pgen_ingest_and_roar_writer_options() {
        let mut cfg = config();
        cfg.to = ConvertOutputFormat::Pgen;
        cfg.input_path = Some("cohort.roar".to_string());
        cfg.output_path = "out/pgen_prefix".to_string();
        cfg.bed_path = None;
        cfg.bim_path = None;
        cfg.fam_path = None;

        let mut invocation = ConvertInvocation::from_config(cfg);
        invocation
            .explicit
            .extend(["to".to_string(), "input".to_string(), "output".to_string()]);
        let report = invocation.parameter_report().expect("report");
        assert_eq!(report.mode(), Some("roar -> pgen export"));

        let banner = report.format_active_banner("convert", Some("r1"));
        assert!(banner.contains("mode: roar -> pgen export"), "{banner}");
        assert!(
            banner.contains("Options in effect:\n    input: cohort.roar [explicit cli]\n    output: out/pgen_prefix [explicit cli]\n    to: pgen [explicit cli]"),
            "{banner}"
        );
        for forbidden in [
            "from:",
            "pgen_remote_access",
            "pgen_read_block_size",
            "pgen_pvar",
            "pgen_psam",
            "hard_calls",
            "bgen_",
            "vcf_",
            "trees_",
            "rows_per_batch",
            "batches_per_file",
            "genotype_compression",
            "optimize_layout",
            "ordering_strategy",
            "similarity_covariates",
        ] {
            assert!(
                !banner.contains(forbidden),
                "roar -> pgen export banner leaked '{forbidden}':\n{banner}"
            );
        }
    }

    #[test]
    fn roar_to_vcf_export_hides_ingest_flags_and_flags_explicit_bgen_bits_as_inactive() {
        let mut cfg = config();
        cfg.to = ConvertOutputFormat::Vcf;
        cfg.input_path = Some("cohort.roar".to_string());
        cfg.output_path = "out.vcf.gz".to_string();
        cfg.bed_path = None;
        cfg.bim_path = None;
        cfg.fam_path = None;

        let mut invocation = ConvertInvocation::from_config(cfg);
        invocation.source = ParameterSource::Python;
        invocation.explicit.extend([
            "to".to_string(),
            "input".to_string(),
            "output".to_string(),
            "bgen_bits".to_string(),
        ]);
        let report = invocation.parameter_report().expect("report");
        assert_eq!(report.mode(), Some("roar -> vcf export"));

        let banner = report.format_active_banner("convert", None);
        for forbidden in ["vcf_", "bgen_", "pgen_", "trees_", "from:"] {
            assert!(
                !banner.contains(forbidden),
                "roar -> vcf export banner leaked '{forbidden}':\n{banner}"
            );
        }
        let inactive: Vec<&str> = report
            .inactive_explicit_entries()
            .iter()
            .map(|e| e.name())
            .collect();
        assert_eq!(inactive, ["bgen_bits"]);
    }

    #[test]
    fn bgen_ingest_and_bgen_export_separate_reader_and_writer_options() {
        let mut ingest_cfg = config();
        ingest_cfg.from = ConvertInputFormat::Bgen;
        ingest_cfg.to = ConvertOutputFormat::Roar;
        ingest_cfg.bgen.input = Some("in.bgen".to_string());
        ingest_cfg.bed_path = None;
        ingest_cfg.bim_path = None;
        ingest_cfg.fam_path = None;
        let ingest_report = ConvertInvocation::from_config(ingest_cfg)
            .parameter_report()
            .expect("ingest report");
        assert_eq!(ingest_report.mode(), Some("bgen -> roar ingest"));
        assert!(ingest_report.is_active("bgen_symbolic_allele"));
        assert!(ingest_report.is_active("bgen_remote_access"));
        assert!(!ingest_report.is_active("bgen_bits"));
        assert!(!ingest_report.is_active("bgen_compression"));

        let mut export_cfg = config();
        export_cfg.to = ConvertOutputFormat::Bgen;
        export_cfg.input_path = Some("in.roar".to_string());
        export_cfg.output_path = "out.bgen".to_string();
        export_cfg.bed_path = None;
        export_cfg.bim_path = None;
        export_cfg.fam_path = None;
        let export_report = ConvertInvocation::from_config(export_cfg)
            .parameter_report()
            .expect("export report");
        assert_eq!(export_report.mode(), Some("roar -> bgen export"));
        assert!(export_report.is_active("bgen_bits"));
        assert!(export_report.is_active("bgen_compression"));
        assert!(!export_report.is_active("bgen_symbolic_allele"));
        assert!(!export_report.is_active("bgen_remote_access"));
        assert!(!export_report.is_active("from"));
    }

    #[test]
    fn pgen_to_roar_ingest_shows_pgen_reader_and_active_hard_call_threshold() {
        let mut cfg = config();
        cfg.from = ConvertInputFormat::Pgen;
        cfg.to = ConvertOutputFormat::Roar;
        cfg.pgen.input = Some("in/chr21".to_string());
        cfg.bed_path = None;
        cfg.bim_path = None;
        cfg.fam_path = None;
        cfg.hard_calls = Some(HardCallChoice::Dosage {
            max_dosage_distance: 0.1,
        });
        let mut invocation = ConvertInvocation::from_config(cfg);
        invocation.explicit.extend([
            "from".to_string(),
            "pgen".to_string(),
            "output".to_string(),
            "hard_calls".to_string(),
        ]);
        let report = invocation.parameter_report().expect("report");
        assert_eq!(report.mode(), Some("pgen -> roar ingest"));
        assert!(report.is_active("pgen_remote_access"));
        assert!(report.is_active("pgen_read_block_size"));
        assert!(report.is_active("hard_call_max_dosage_distance"));
        assert!(!report.is_active("hard_call_min_probability"));
        assert!(!report.is_active("ordering_strategy"));
        assert!(!report.is_active("similarity_covariates"));
    }
}
