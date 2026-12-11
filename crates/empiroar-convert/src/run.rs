//! Convert orchestration: config types and conversion entry points.

use std::collections::HashMap;
use std::error::Error;
use std::sync::Arc;

use log::{info, warn};

use empiroar_core::hard_call_rule::HardCallChoice;
use empiroar_genotype_io::genotype_parquet_write::{
    GenotypeColumnCompression, GenotypeShardWriteOptions,
};
use empiroar_genotype_io::parquet_utils::{
    read_existing_metadata_with_storage, write_metadata_run_metrics_with_storage,
    ChromosomeFileMapping, DatasetCodingMetadata, MetadataContribution, VariantSource,
};
use empiroar_runtime::resource_profile::{ResourceProfileConfig, ResourceProfileSession};
use empiroar_storage::{AdmittedWritePlan, UnsupportedWriteMode, WriteMode, WriteModeSupport};

use empiroar_genotype_io::parquet_utils::RoarGenotypeSource;

use crate::filter_refusal::{self, FilterFlag, RowFilterValues};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvertInputFormat {
    Plink,
    Roar,
    Vcf,
    Bgen,
    Pgen,
    /// An msprime/tskit tree sequence. Unconditional here even though the ingest
    /// itself is behind `empiroar-convert/trees`: a variant that came and went
    /// with a feature would make the generated CLI surface depend on the build
    /// configuration. A build without the reader refuses the direction by name
    /// (see `crate::trees_ingest`).
    Trees,
}

/// What `convert` writes.
///
/// `Roar` is the ingest direction — the historical default, and the only value
/// for which `from` means anything. Every other value is an export: it reads the
/// `.roar` dataset at `input_path` and emits the named format, so `from` is
/// ignored on those paths. It is ignored rather than refused because clap has
/// already collapsed an unset `--from` into its `plink` default before the CLI
/// could tell the two apart.
///
/// `Tsv` is the odd one out among the exports: it is an inspection view of a
/// handful of variants rather than an interchange container, so nothing reads it
/// back and it is bounded to a small selection (see `tsv_export`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvertOutputFormat {
    Roar,
    Plink,
    Vcf,
    Bgen,
    Pgen,
    Tsv,
}

impl ConvertInputFormat {
    fn flag(self) -> &'static str {
        match self {
            Self::Plink => "--from plink",
            Self::Roar => "--from roar",
            Self::Vcf => "--from vcf",
            Self::Bgen => "--from bgen",
            Self::Pgen => "--from pgen",
            Self::Trees => "--from trees",
        }
    }
}

impl ConvertOutputFormat {
    pub(crate) fn flag(self) -> &'static str {
        match self {
            Self::Roar => "--to roar",
            Self::Plink => "--to plink",
            Self::Vcf => "--to vcf",
            Self::Bgen => "--to bgen",
            Self::Pgen => "--to pgen",
            Self::Tsv => "--to tsv",
        }
    }
}

/// What one convert run writes, resolved from `--from`, `--to` and
/// `--concat-samples` before anything is opened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ConvertOutputPlan {
    /// A non-roar input written as a roar dataset.
    Ingest(ConvertInputFormat),
    /// A roar dataset rewritten as a roar dataset.
    RoarRewrite,
    /// Several cohorts concatenated on the sample axis into a fresh dataset.
    ConcatSamples,
    /// A roar dataset exported to another format. Never `Roar`.
    Export(ConvertOutputFormat),
}

impl ConvertOutputPlan {
    pub(crate) fn resolve(config: &ConvertConfig) -> Self {
        match (config.to, config.from) {
            (ConvertOutputFormat::Roar, ConvertInputFormat::Roar | ConvertInputFormat::Bgen)
                if !config.concat_samples.is_empty() =>
            {
                Self::ConcatSamples
            }
            (ConvertOutputFormat::Roar, ConvertInputFormat::Roar) => Self::RoarRewrite,
            (ConvertOutputFormat::Roar, from) => Self::Ingest(from),
            (to, _) => Self::Export(to),
        }
    }

    /// Admit `mode` for this plan. Ingest and the roar rewrite support every
    /// mode, per chromosome. A concat rewrites every chromosome it emits and an
    /// export is one file set, so neither has a unit to skip.
    pub(crate) fn admit(
        self,
        mode: WriteMode,
    ) -> Result<AdmittedWritePlan<Self>, UnsupportedWriteMode> {
        let support = match self {
            Self::Ingest(_) | Self::RoarRewrite => WriteModeSupport {
                overwrite: true,
                append_skip_existing: true,
            },
            Self::ConcatSamples | Self::Export(_) => WriteModeSupport {
                overwrite: true,
                append_skip_existing: false,
            },
        };
        support.admit(self, mode, "convert", self.scope())
    }

    fn scope(self) -> &'static str {
        match self {
            Self::Ingest(from) => from.flag(),
            Self::RoarRewrite => ConvertInputFormat::Roar.flag(),
            Self::ConcatSamples => "--concat-samples",
            Self::Export(to) => to.flag(),
        }
    }
}

#[derive(Debug)]
pub struct ConvertConfig {
    pub input_path: Option<String>,
    /// Additional cohorts concatenated on the sample axis, in flag order.
    ///
    /// Empty unless `--concat-samples` was set. For `--from roar` the ordered
    /// list is `input_path` (when present) followed by these roar datasets.
    /// For `--from bgen` each path is one BGEN sample set, and the first
    /// cohort is `bgen.input` when that is set. Only those two ingest modes
    /// honour a non-empty list.
    pub concat_samples: Vec<String>,
    /// Full outer join of variant sites. Samples from a cohort that lacks a
    /// site are stored as missing. Requires a non-empty `concat_samples`.
    pub concat_outer: bool,
    pub bed_path: Option<String>,
    pub bim_path: Option<String>,
    pub fam_path: Option<String>,
    pub bed_glob: Option<String>,
    pub from: ConvertInputFormat,
    pub to: ConvertOutputFormat,
    pub output_path: String,
    /// Optional chromosome subset this process owns. When `Some`, convert
    /// processes only these chromosomes and ignores the rest of the input,
    /// letting N processes split a disjoint chromosome set across the same
    /// output prefix. Empty/`None` means all
    /// chromosomes in the input.
    pub chromosomes: Option<Vec<String>>,
    pub num_threads: usize,
    pub rows_per_batch: usize,
    pub batches_per_file: usize,
    pub genotype_compression: GenotypeColumnCompression,
    pub description: String,
    pub write_mode: WriteMode,
    pub backup_metadata: bool,
    pub variant_list_file: Option<String>,
    pub min_mac: Option<u32>,
    pub max_mac: Option<u32>,
    pub min_maf: Option<f64>,
    pub max_maf: Option<f64>,
    pub max_missingness: Option<f64>,
    pub min_hwe_pvalue: Option<f64>,
    pub filter_sample_set_file: Option<String>,
    /// Sample ids to drop, applied after `filter_sample_set_file`.
    ///
    /// Row exports only (`--to vcf`, `--to bgen`, `--to tsv`): they write one
    /// record per variant over a cohort they renumber themselves. The CLI refuses
    /// the flag for every other mode rather than accepting it and ignoring it.
    pub exclude_sample_set_file: Option<String>,
    pub working_dir: String,
    pub resource_profile_enabled: bool,
    pub resource_profile_interval_seconds: f64,
    pub resource_profile_output_timeseries: Option<String>,
    /// Resolved layout-optimization outcome. `Disabled`/`NoOp` skip the
    /// reordering decorator; `Active(spec)` triggers it once the master
    /// sample list is known.
    pub layout_optimization: crate::optimize_layout::LayoutOptimization,
    /// Optional indexed FASTA for reference-aware allele alignment during PLINK ingest.
    pub reference_path: Option<String>,
    pub reference_unaligned_variants: empiroar_core::ReferenceUnalignedVariants,
    /// PLINK ingest only: which BIM column the caller asserts is the reference
    /// allele. `Unknown` (default) resolves orientation from the FASTA reference
    /// span; `A1`/`A2` trust the declared column (FASTA validates it). Consumed
    /// by `PlinkAlleleAligner`; the roar ingest path ignores it (roar already
    /// carries canonical orientation).
    pub bim_ref_allele: empiroar_core::BimRefAllele,
    /// PLINK ingest only: parse REF/ALT from the `chrom:pos:ref:alt` variant id
    /// and orient by it (validated against BIM alleles and FASTA). Takes
    /// precedence over `bim_ref_allele`.
    pub ref_from_id: bool,
    pub embed_variant_qc: bool,
    pub embed_variant_qc_hwe: bool,
    /// `--hard-calls` with its threshold: how genotype probabilities or dosages
    /// become hard calls. `None` when it was not given. `--from vcf`, `--from
    /// bgen` and `--from pgen` resolve it against what their input carries; every
    /// other mode refuses it.
    pub hard_calls: Option<HardCallChoice>,
    /// VCF ingest options. Inert unless `from == ConvertInputFormat::Vcf`.
    pub vcf: crate::vcf_ingest::VcfIngestSettings,
    /// BGEN ingest options. Inert unless `from == ConvertInputFormat::Bgen`.
    pub bgen: crate::bgen_ingest::BgenIngestSettings,
    /// BGEN export options. Inert unless `to == ConvertOutputFormat::Bgen`.
    pub bgen_export: crate::bgen_export::BgenExportSettings,
    /// PGEN ingest options. Inert unless `from == ConvertInputFormat::Pgen`.
    pub pgen: crate::pgen_ingest::PgenIngestSettings,
    /// Tree-sequence ingest options. Inert unless
    /// `from == ConvertInputFormat::Trees`.
    pub trees: crate::trees_ingest::TreesIngestSettings,
}

impl ConvertConfig {
    /// MAC, MAF, and missingness bounds as the shared value.
    pub fn thresholds(&self) -> empiroar_identity::variant_qc_thresholds::VariantQcThresholds {
        empiroar_identity::variant_qc_thresholds::VariantQcThresholds {
            min_mac: self.min_mac,
            max_mac: self.max_mac,
            min_maf: self.min_maf,
            max_maf: self.max_maf,
            max_missingness: self.max_missingness,
        }
    }

    /// Refuse `--hard-calls` for `mode`, whose input already holds only hard calls.
    pub(crate) fn reject_hard_calls(&self, mode: &str) -> Result<(), Box<dyn Error>> {
        match self.hard_calls {
            None => Ok(()),
            Some(choice) => Err(format!(
                "--hard-calls {} cannot be used with {mode}: its input already holds only hard \
                 calls. --hard-calls applies only to --from vcf, --from bgen and --from pgen.",
                choice.name()
            )
            .into()),
        }
    }

    /// The variant and sample filters this config sets, in help order.
    ///
    /// The one list every mode that cannot honour them refuses from, so a new
    /// filter field cannot be refused by one mode and silently ignored by another.
    pub(crate) fn row_filters(&self) -> Vec<FilterFlag> {
        RowFilterValues {
            variant_list: self.variant_list_file.as_deref(),
            min_mac: self.min_mac,
            max_mac: self.max_mac,
            min_maf: self.min_maf,
            max_maf: self.max_maf,
            max_missing: self.max_missingness,
            min_hwe: self.min_hwe_pvalue,
            filter_samples: self.filter_sample_set_file.as_deref(),
            exclude_samples: self.exclude_sample_set_file.as_deref(),
        }
        .given()
    }

    /// The flag names of [`Self::row_filters`].
    pub(crate) fn row_filter_flags(&self) -> Vec<&'static str> {
        self.row_filters()
            .into_iter()
            .map(|filter| filter.flag())
            .collect()
    }

    /// Refuse every row filter for `--from roar`, which rewrites a dataset's
    /// layout and leaves filtering to `variant-filter`.
    fn reject_roar_rewrite_filters(&self) -> Result<(), Box<dyn Error>> {
        let filters = self.row_filters();
        if filters.is_empty() {
            return Ok(());
        }
        Err(filter_refusal::roar_rewrite(
            self.input_path.as_deref(),
            &self.output_path,
            &filters,
            matches!(
                self.layout_optimization,
                crate::optimize_layout::LayoutOptimization::Active(_)
            ),
        )
        .into())
    }

    /// Refuse `--exclude-samples` for a mode that keeps samples by
    /// `--filter-samples` alone. `mode` is already quoted.
    pub(crate) fn reject_exclude_samples(&self, mode: &str) -> Result<(), Box<dyn Error>> {
        match self.exclude_sample_set_file {
            Some(_) => Err(filter_refusal::exclude_samples(mode).into()),
            None => Ok(()),
        }
    }

    pub fn shard_write_options(&self) -> GenotypeShardWriteOptions {
        GenotypeShardWriteOptions {
            rows_per_batch: self.rows_per_batch,
            batches_per_file: self.batches_per_file,
            genotype_compression: self.genotype_compression,
        }
    }

    /// Retain only the chromosomes this process owns.
    ///
    /// When `--chromosomes` is set (non-empty), drops every chromosome not in
    /// the requested subset so a process handles a disjoint slice of the input;
    /// otherwise leaves the list untouched. Preserves the caller's ordering of
    /// `chromosomes` — the subset is applied as a membership filter, not a
    /// reorder.
    ///
    /// Errors, leaving `chromosomes` untouched, when any requested chromosome
    /// is absent from the input or an alias spelling of one is present: in a
    /// fan-out that means a process was handed chromosomes it cannot convert
    /// (typo or bad shard assignment), which must fail loudly rather than
    /// produce a smaller output. `None`/empty subsets are a no-op and never
    /// error.
    pub(crate) fn retain_requested_chromosomes(
        &self,
        chromosomes: &mut Vec<String>,
    ) -> Result<(), Box<dyn Error>> {
        let Some(requested) = self.chromosomes.as_ref().filter(|r| !r.is_empty()) else {
            return Ok(());
        };
        let selection = empiroar_genotype_io::parquet_utils::resolve_chromosome_subset(
            requested,
            chromosomes.iter().map(String::as_str),
        )
        .map_err(|e| format!("--chromosomes: {e}"))?;
        chromosomes.retain(|chrom| selection.as_slice().contains(chrom));
        Ok(())
    }
}

/// Refuse a library call of an export entry whose config names another
/// direction, then run it through [`crate::run_convert`], which admits the
/// write mode and checks the target.
pub(crate) fn run_export_entry(
    config: ConvertConfig,
    to: ConvertOutputFormat,
    entry: &str,
) -> Result<(), Box<dyn Error>> {
    if config.to != to {
        return Err(format!("internal: {entry} called without {}", to.flag()).into());
    }
    crate::run_convert(config)
}

/// Roar → PLINK 1 export (`convert --to plink`).
pub fn execute_roar_to_plink_export(config: ConvertConfig) -> Result<(), Box<dyn Error>> {
    run_export_entry(
        config,
        ConvertOutputFormat::Plink,
        "execute_roar_to_plink_export",
    )
}

pub(crate) fn export_plink(config: ConvertConfig) -> Result<(), Box<dyn Error>> {
    use empiroar_genotype_io::plink_export::{PlinkExportConfig, PlinkExporter};
    use empiroar_variant_ops::convert_filters::ConvertVariantFilter;
    use std::sync::Arc;

    config.reject_hard_calls("--to plink")?;
    config.reject_exclude_samples("`--to plink`")?;
    let input_path = config
        .input_path
        .clone()
        .ok_or("internal: --to plink requires --input")?;

    let export = PlinkExportConfig {
        input_path: input_path.clone(),
        output_prefix: config.output_path.clone(),
        num_threads: config.num_threads,
        variant_list_file: config.variant_list_file.clone(),
        min_mac: config.min_mac,
        max_mac: config.max_mac,
        min_maf: config.min_maf,
        max_maf: config.max_maf,
        max_missingness: config.max_missingness,
        min_hwe_pvalue: config.min_hwe_pvalue,
        filter_sample_set_file: config.filter_sample_set_file.clone(),
        chromosomes: config.chromosomes.clone(),
    };

    let repo =
        empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository::new(&input_path)?;
    let sample_ids = repo.metadata.sample_ids.clone();
    // Same reader as the written cohort. Both keep an inline `#` and skip
    // only whole-line `#` and `//` comments.
    let filter_sample_ids = plink_export_qc_sample_ids(config.filter_sample_set_file.as_deref())?;
    let mut exporter = PlinkExporter::new(export);
    // The exporter reads and applies `--variant-list` itself, before decoding a
    // row, so the filter carries only the thresholds.
    if let Some(filter) = ConvertVariantFilter::new(
        None,
        config.thresholds(),
        config.min_hwe_pvalue,
        filter_sample_ids.as_deref(),
        &sample_ids,
    )? {
        exporter = exporter
            .with_variant_filter(Arc::new(filter)
                as Arc<dyn empiroar_genotype_io::variant_row_filter::VariantRowFilter>);
    }

    let result = exporter.execute()?;
    info!(
        "PLINK export complete: {} variants, {} samples, {:.2}s ({} {} {})",
        result.variants_written,
        result.sample_count,
        result.elapsed_seconds,
        result.bed_path,
        result.bim_path,
        result.fam_path
    );
    Ok(())
}

/// The `--filter-samples` ids the PLINK export's QC thresholds are counted
/// over. Same reader as the written cohort; sorted because the QC matcher
/// compares a sorted list, not because the written cohort is sorted.
pub(crate) fn plink_export_qc_sample_ids(
    path: Option<&str>,
) -> Result<Option<Vec<String>>, Box<dyn Error>> {
    Ok(path
        .map(empiroar_identity::sample_set_config::read_sample_ids_from_file)
        .transpose()?
        .map(|mut ids| {
            ids.sort_unstable();
            ids
        }))
}

/// Export a `.roar` dataset back to VCF/BCF (`convert --to vcf`).
///
/// The MAC/MAF/missingness/HWE filters are deliberately **not** wired through
/// here: the VCF exporter selects rows by variant id (`--variant-list`) only, and
/// silently ignoring a `--min-maf` the caller passed would be worse than
/// refusing it, so the CLI mode matrix rejects those flags for `--to vcf`
/// instead of this function dropping them.
pub fn execute_roar_to_vcf_export(config: ConvertConfig) -> Result<(), Box<dyn Error>> {
    run_export_entry(
        config,
        ConvertOutputFormat::Vcf,
        "execute_roar_to_vcf_export",
    )
}

pub(crate) fn export_vcf(config: ConvertConfig) -> Result<(), Box<dyn Error>> {
    config.reject_hard_calls("--to vcf")?;
    let input_path = config
        .input_path
        .clone()
        .ok_or("internal: --to vcf requires --input")?;

    let export = empiroar_vcf::VcfExportConfig {
        input_path,
        output_path: config.output_path.clone(),
        variant_list_file: config.variant_list_file.clone(),
        include_samples_file: config.filter_sample_set_file.clone(),
        exclude_samples_file: config.exclude_sample_set_file.clone(),
        num_threads: config.num_threads,
        // Encoding follows the output extension. `--to vcf` names the *direction*,
        // not the container: `.vcf`, `.vcf.gz` and `.bcf` are all reachable
        // through it, and an unrecognised extension is refused rather than
        // defaulting to 40 GB of uncompressed text.
        format: None,
        // Doubles as the `##reference` value and, via its `.fai`, the source of
        // `##contig` lengths.
        reference_path: config.reference_path.clone(),
        chromosomes: config.chromosomes.clone(),
    };

    // `run_export` would do this too, but it logs a five-line summary of its own;
    // driving the exporter directly keeps convert's export logging to the same
    // single line the PLINK direction emits.
    let result = empiroar_vcf::VcfExporter::new(export).execute()?;
    info!(
        "VCF export complete: {} variants written, {} skipped, {} samples, {:.2}s ({})",
        result.variants_written,
        result.variants_skipped,
        result.sample_count,
        result.elapsed_seconds,
        config.output_path
    );
    Ok(())
}

/// Export a `.roar` dataset to a long-format genotype table (`convert --to tsv`).
///
/// The QC filters are not wired through for the same reason as `--to vcf`: this
/// exporter selects rows by variant id and nothing else, so the CLI mode matrix
/// refuses them rather than this function dropping them silently.
pub fn execute_roar_to_tsv_export(config: ConvertConfig) -> Result<(), Box<dyn Error>> {
    run_export_entry(
        config,
        ConvertOutputFormat::Tsv,
        "execute_roar_to_tsv_export",
    )
}

pub(crate) fn export_tsv(config: ConvertConfig) -> Result<(), Box<dyn Error>> {
    use crate::tsv_export::{run_export, TsvExportConfig};

    config.reject_hard_calls("--to tsv")?;
    let input_path = config
        .input_path
        .clone()
        .ok_or("internal: --to tsv requires --input")?;

    let export = TsvExportConfig {
        input_path,
        output_path: config.output_path.clone(),
        variant_list_file: config.variant_list_file.clone(),
        include_samples_file: config.filter_sample_set_file.clone(),
        exclude_samples_file: config.exclude_sample_set_file.clone(),
        chromosomes: config.chromosomes.clone(),
    };

    let result = run_export(&export)?;
    info!(
        "TSV export complete: {} variant(s), {} sample(s), {} row(s), {:.2}s ({})",
        result.variants_written,
        result.sample_count,
        result.rows_written,
        result.elapsed_seconds,
        config.output_path
    );
    if result.variants_missing > 0 {
        info!(
            "{} requested variant id(s) were not in the dataset; see the warning above",
            result.variants_missing
        );
    }
    Ok(())
}

/// `convert --from roar --to roar`: a library entry over [`crate::run_convert`],
/// which admits the write mode.
pub fn execute_roar_conversion(config: ConvertConfig) -> Result<(), Box<dyn Error>> {
    if config.from != ConvertInputFormat::Roar || config.to != ConvertOutputFormat::Roar {
        return Err(
            "internal: execute_roar_conversion called without --from roar --to roar".into(),
        );
    }
    crate::run_convert(config)
}

/// Roar → roar conversion, optionally applying layout optimization.
///
/// Refuses every variant and sample filter rather than ignoring it: filtering a
/// roar dataset is `variant-filter`'s job.
///
/// Plans, claims and writes each chromosome through the same sharded writer as
/// every other ingest, so a rerun under `error-if-exists` refuses a chromosome
/// that already has parts, `append-skip-existing` writes only the missing ones,
/// and `overwrite` commits before it removes what it replaced. The output's
/// `metadata.json:sample_ids` matches the input's when `--optimize-layout=false`,
/// and matches the permutation's `ordered_ids()` otherwise.
pub(crate) fn rewrite_roar(config: ConvertConfig) -> Result<(), Box<dyn Error>> {
    use crate::convert::wrap_with_minor_encoding;
    use crate::optimize_layout::{LayoutOptimization, ReorderingGenotypeSource, SamplePermutation};
    use empiroar_genotype_io::parquet_utils::chromosome_write_plan::commit_replacing;
    use empiroar_genotype_io::parquet_utils::{GenotypeBatchSource, ParquetSerializingSource};

    config.reject_hard_calls("--from roar")?;
    config.reject_roar_rewrite_filters()?;
    empiroar_genotype_io::parquet_utils::qc_embedding::reject_if_embed_variant_qc_requested(
        config.embed_variant_qc,
        config.embed_variant_qc_hwe,
    )?;

    let start_time = std::time::Instant::now();
    let resource_profile_config = ResourceProfileConfig {
        enabled: config.resource_profile_enabled,
        interval: std::time::Duration::from_secs_f64(config.resource_profile_interval_seconds),
        output_timeseries_path: config.resource_profile_output_timeseries.clone(),
    };
    let resource_profile_session = ResourceProfileSession::start(resource_profile_config);

    let result = (|| -> Result<usize, Box<dyn Error>> {
        let input_path = config
            .input_path
            .as_ref()
            .ok_or_else(|| -> Box<dyn Error> {
                "convert --from roar requires --input/-i".into()
            })?;

        let output_storage = empiroar_storage::create_storage_backend(&config.output_path)
            .map_err(|e| -> Box<dyn Error> { e })?;

        let existing_metadata =
            read_existing_metadata_with_storage(&config.output_path, output_storage.as_ref())?;

        // Block size for the roar reader: align with rows_per_batch so each
        // next_batch call decodes roughly one block.
        let block_size = config.rows_per_batch.max(1);
        let roar_source = RoarGenotypeSource::new(input_path, block_size)?;
        let input_coding = roar_source.repository().metadata.coding();
        let input_spans = chromosome_spans(&roar_source.repository().metadata.file_mappings);
        let canonical_sample_ids = roar_source.get_sample_ids();
        let master_n_samples = canonical_sample_ids.len() as u32;

        let shared_permutation: Option<Arc<SamplePermutation>> = match &config.layout_optimization {
            LayoutOptimization::Disabled => None,
            LayoutOptimization::NoOp { reason } => {
                warn!("{}", reason);
                None
            }
            LayoutOptimization::Active(spec) => {
                let permutation = spec.build_permutation(&canonical_sample_ids)?;
                info!(
                    "Layout optimization active: strategy={}, output sample order length={}",
                    spec.strategy.name(),
                    permutation.ordered_ids().len()
                );
                Some(Arc::new(permutation))
            }
        };
        let output_sample_ids: Vec<String> = match shared_permutation.as_ref() {
            Some(p) => p.ordered_ids().to_vec(),
            None => canonical_sample_ids.clone(),
        };

        let mut chromosomes = roar_source.get_chromosomes();
        config.retain_requested_chromosomes(&mut chromosomes)?;

        // `RoarGenotypeSource::next_batch` is stateless random access, so one
        // source serves every chromosome worker and every concurrent window of
        // one chromosome.
        let encoded: Box<dyn GenotypeBatchSource> = wrap_with_minor_encoding(
            Box::new(roar_source),
            master_n_samples,
            input_coding.minor_allele_encoded,
        );
        let write = |source: &dyn VariantSource| {
            crate::sharded_write::write_chromosomes(
                &config,
                &chromosomes,
                source,
                |chrom| input_spans.get(chrom).copied(),
                existing_metadata.as_ref(),
                &config.shard_write_options(),
                output_storage.as_ref(),
            )
        };
        let summary = match shared_permutation {
            Some(permutation) => write(&ParquetSerializingSource::new(
                ReorderingGenotypeSource::wrap(encoded, permutation),
            ))?,
            None => write(&ParquetSerializingSource::new(encoded))?,
        };

        empiroar_core::cancel::check_cancelled()?;
        commit_replacing(
            &config.output_path,
            MetadataContribution {
                sample_ids: output_sample_ids,
                description: config.description.clone(),
                new_file_mappings: summary.file_mappings,
                duration_seconds: None,
                resource_profile: None,
                coding: DatasetCodingMetadata {
                    minor_allele_encoded: true,
                    ..input_coding
                },
            },
            config.write_mode,
            summary.replaced,
            output_storage.as_ref(),
        )?;

        Ok(summary.rows_written)
    })();

    let total_rows = match result {
        Ok(rows) => rows,
        Err(err) => {
            resource_profile_session.abort();
            return Err(err);
        }
    };

    let resource_profile_outcome = resource_profile_session.finish();
    empiroar_core::cancel::check_cancelled()?;
    let elapsed = start_time.elapsed();
    let output_storage = empiroar_storage::create_storage_backend(&config.output_path)
        .map_err(|e| -> Box<dyn Error> { e })?;
    write_metadata_run_metrics_with_storage(
        &config.output_path,
        elapsed.as_secs_f64(),
        resource_profile_outcome.summary,
        output_storage.as_ref(),
    )?;
    info!(
        "Roar → roar conversion complete in {:.2?}. Wrote {} variants.",
        elapsed, total_rows
    );
    Ok(())
}

/// Each chromosome's inclusive position span across `mappings`, which the
/// write planner compares with what the output already holds.
fn chromosome_spans(mappings: &[ChromosomeFileMapping]) -> HashMap<String, (u32, u32)> {
    let mut spans: HashMap<String, (u32, u32)> = HashMap::new();
    for mapping in mappings {
        spans
            .entry(mapping.chrom.clone())
            .and_modify(|(min, max)| {
                *min = (*min).min(mapping.min_pos);
                *max = (*max).max(mapping.max_pos);
            })
            .or_insert((mapping.min_pos, mapping.max_pos));
    }
    spans
}

/// A `ConvertConfig` with every field at an inert value.
///
/// Test-only, and shared across the crate's test modules: a config literal has
/// ~45 fields, and a copy per module is a copy per module to update whenever one
/// is added. Callers override the two or three they are actually about.
#[cfg(test)]
pub(crate) fn inert_config() -> ConvertConfig {
    ConvertConfig {
        input_path: None,
        concat_samples: Vec::new(),
        concat_outer: false,
        bed_path: None,
        bim_path: None,
        fam_path: None,
        bed_glob: None,
        from: ConvertInputFormat::Plink,
        to: ConvertOutputFormat::Roar,
        exclude_sample_set_file: None,
        output_path: String::new(),
        chromosomes: None,
        num_threads: 1,
        rows_per_batch: 1,
        batches_per_file: 1,
        genotype_compression: GenotypeColumnCompression::default(),
        description: String::new(),
        write_mode: WriteMode::ErrorIfExists,
        backup_metadata: false,
        variant_list_file: None,
        min_mac: None,
        max_mac: None,
        min_maf: None,
        max_maf: None,
        max_missingness: None,
        min_hwe_pvalue: None,
        filter_sample_set_file: None,
        working_dir: String::new(),
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
        layout_optimization: crate::optimize_layout::LayoutOptimization::Disabled,
        reference_path: None,
        reference_unaligned_variants: empiroar_core::ReferenceUnalignedVariants::Keep,
        bim_ref_allele: empiroar_core::BimRefAllele::Unknown,
        ref_from_id: false,
        embed_variant_qc: false,
        embed_variant_qc_hwe: false,
        hard_calls: None,
        vcf: Default::default(),
        bgen: Default::default(),
        bgen_export: Default::default(),
        pgen: Default::default(),
        trees: Default::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plink_ingest::execute_plink_conversion;
    use empiroar_core::hard_call_rule::{HardCallRule, SourceField};

    fn config_with_chromosomes(chromosomes: Option<Vec<String>>) -> ConvertConfig {
        ConvertConfig {
            chromosomes,
            ..inert_config()
        }
    }

    #[test]
    fn subset_retains_only_requested_chromosomes_preserving_order() {
        let config = config_with_chromosomes(Some(vec!["chr2".to_string(), "chr4".to_string()]));
        let mut chromosomes = vec![
            "chr1".to_string(),
            "chr2".to_string(),
            "chr3".to_string(),
            "chr4".to_string(),
        ];
        config
            .retain_requested_chromosomes(&mut chromosomes)
            .expect("a subset with matches must not error");
        // Membership filter: keeps requested chroms in the *input's* order.
        assert_eq!(chromosomes, vec!["chr2".to_string(), "chr4".to_string()]);
    }

    #[test]
    fn subset_none_or_empty_keeps_all_chromosomes() {
        let all = || vec!["chr1".to_string(), "chr2".to_string()];

        let mut chroms = all();
        config_with_chromosomes(None)
            .retain_requested_chromosomes(&mut chroms)
            .expect("None subset must not error");
        assert_eq!(chroms, all(), "None subset must not filter");

        let mut chroms = all();
        // An explicitly empty subset is treated the same as None (all chroms):
        // this is the shape the CLI produces from an absent --chromosomes flag.
        config_with_chromosomes(Some(Vec::new()))
            .retain_requested_chromosomes(&mut chroms)
            .expect("empty subset must not error");
        assert_eq!(chroms, all(), "empty subset must not filter");
    }

    #[test]
    fn subset_with_no_matching_chromosomes_errors() {
        // A process handed only chromosomes the input lacks (typo or bad shard
        // assignment) must fail loudly rather than commit an empty no-op.
        let config = config_with_chromosomes(Some(vec!["chrY".to_string()]));
        let mut chromosomes = vec!["chr1".to_string(), "chr2".to_string()];
        let err = config
            .retain_requested_chromosomes(&mut chromosomes)
            .expect_err("a subset matching nothing must error");
        assert_eq!(
            err.to_string(),
            "--chromosomes: 'chrY' is not in the dataset. \
             Dataset chromosomes: chr1, chr2."
        );
        assert_eq!(chromosomes, vec!["chr1", "chr2"], "list untouched on error");
    }

    #[test]
    fn subset_with_one_absent_chromosome_errors_instead_of_warning() {
        let config = config_with_chromosomes(Some(vec!["chr1".to_string(), "chrY".to_string()]));
        let mut chromosomes = vec!["chr1".to_string(), "chr2".to_string()];
        let err = config
            .retain_requested_chromosomes(&mut chromosomes)
            .expect_err("a partly absent subset must error");
        assert!(err.to_string().contains("'chrY'"), "{err}");
    }

    #[test]
    fn subset_rejects_an_alias_spelling_of_a_present_chromosome() {
        let config = config_with_chromosomes(Some(vec!["chr1".to_string()]));
        let mut chromosomes = vec!["1".to_string(), "chr2".to_string()];
        let err = config
            .retain_requested_chromosomes(&mut chromosomes)
            .expect_err("an alias spelling must not be silently dropped");
        assert!(
            err.to_string()
                .starts_with("--chromosomes: Dataset chromosome partitions are not canonical: 1."),
            "{err}"
        );
    }

    /// `--from roar` rewrites rows without calling them again, so the output
    /// carries the input's coding (re-encoded for minor alleles), including its
    /// `hard_calls` or their absence and a gene-burden entity type.
    fn roar_rewrite_coding(input_coding: DatasetCodingMetadata) -> DatasetCodingMetadata {
        use empiroar_core::genetic_utils::ETXRoaringGenotype;
        use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;

        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("input.roar").to_str().unwrap().to_owned();
        let output = dir.path().join("output.roar").to_str().unwrap().to_owned();
        let mut genotype = ETXRoaringGenotype::new("chr1:100:A:G".to_string());
        genotype.hets.add(0);
        ParquetGenotypeRepository::build_dataset(&[genotype], vec!["s0".into(), "s1".into()])
            .output_path(&input)
            .coding(input_coding)
            .build()
            .expect("input dataset");

        execute_roar_conversion(ConvertConfig {
            from: ConvertInputFormat::Roar,
            input_path: Some(input),
            output_path: output.clone(),
            working_dir: dir.path().to_str().unwrap().to_owned(),
            ..inert_config()
        })
        .expect("roar to roar");

        read_existing_metadata_with_storage(&output, &empiroar_storage::LocalStorageBackend::new())
            .expect("read metadata")
            .expect("metadata exists")
            .coding()
    }

    #[test]
    fn a_roar_rewrite_carries_the_input_coding() {
        let input = DatasetCodingMetadata {
            genetic_entity_type: empiroar_core::genetic_entity_type::GeneticEntityType::GeneBurden,
            ..DatasetCodingMetadata::TIER_C
                .with_hard_calls(Some(HardCallRule::file(SourceField::HardCallTrack)))
        };
        assert_eq!(
            roar_rewrite_coding(input),
            DatasetCodingMetadata {
                minor_allele_encoded: true,
                ..input
            }
        );
    }

    #[test]
    fn a_roar_rewrite_of_an_unrecorded_input_records_none() {
        assert_eq!(
            roar_rewrite_coding(DatasetCodingMetadata::TIER_C).hard_calls,
            None
        );
    }

    /// A hand-built config never passes the CLI's mode matrix, so the entry
    /// itself refuses every filter, by name, before it opens the input.
    #[test]
    fn a_roar_rewrite_refuses_every_row_filter_by_name() {
        let err = execute_roar_conversion(ConvertConfig {
            from: ConvertInputFormat::Roar,
            input_path: Some("/missing/in.roar".to_owned()),
            output_path: "out.roar".to_owned(),
            min_maf: Some(0.45),
            variant_list_file: Some("variants.txt".to_owned()),
            filter_sample_set_file: Some("keep.txt".to_owned()),
            ..inert_config()
        })
        .expect_err("filters must be refused");
        assert_eq!(
            err.to_string(),
            "--variant-list, --min-maf, --filter-samples cannot be used with `--from roar`: it \
             rewrites a roar dataset's layout and does not filter it. Filter with \
             `variant-filter` instead:\n    empiroar variant-filter -i /missing/in.roar -o \
             out.roar --variant-list variants.txt --min-maf 0.45 --include-samples keep.txt"
        );
    }

    /// Each filter field reaches the refusal under its own flag with its own
    /// value. The CLI pins the same text in
    /// `parse_convert_config_names_every_roar_filter_with_its_value`, so the two
    /// projections of the filter fields cannot drift apart.
    #[test]
    fn every_filter_field_reaches_the_roar_refusal_with_its_value() {
        let err = execute_roar_conversion(ConvertConfig {
            from: ConvertInputFormat::Roar,
            input_path: Some("in.roar".to_owned()),
            output_path: "out.roar".to_owned(),
            variant_list_file: Some("v.txt".to_owned()),
            min_mac: Some(1),
            max_mac: Some(2),
            min_maf: Some(0.1),
            max_maf: Some(0.4),
            max_missingness: Some(0.2),
            min_hwe_pvalue: Some(1e-6),
            filter_sample_set_file: Some("keep.txt".to_owned()),
            exclude_sample_set_file: Some("drop.txt".to_owned()),
            ..inert_config()
        })
        .expect_err("filters must be refused");
        assert_eq!(
            err.to_string(),
            "--variant-list, --min-mac, --max-mac, --min-maf, --max-maf, --max-missing, --min-hwe, \
             --filter-samples, --exclude-samples cannot be used with `--from roar`: it rewrites a \
             roar dataset's layout and does not filter it. Filter with `variant-filter` \
             instead:\n    empiroar variant-filter -i in.roar -o out.roar --variant-list v.txt \
             --min-mac 1 --max-mac 2 --min-maf 0.1 --max-maf 0.4 --max-missing 0.2 --min-hwe 1e-6 \
             --include-samples keep.txt --exclude-samples drop.txt"
        );
    }

    /// The PLINK entries keep samples by `--filter-samples` only; a library
    /// caller's exclude list is refused, not ignored.
    #[test]
    fn plink_entries_refuse_exclude_samples_by_name() {
        type Entry = fn(ConvertConfig) -> Result<(), Box<dyn Error>>;
        let entries: [(Entry, ConvertInputFormat, ConvertOutputFormat, &str); 2] = [
            (
                execute_plink_conversion,
                ConvertInputFormat::Plink,
                ConvertOutputFormat::Roar,
                "`--from plink`",
            ),
            (
                execute_roar_to_plink_export,
                ConvertInputFormat::Roar,
                ConvertOutputFormat::Plink,
                "`--to plink`",
            ),
        ];
        for (entry, from, to, mode) in entries {
            let err = entry(ConvertConfig {
                from,
                to,
                input_path: Some("/missing/in.roar".to_owned()),
                exclude_sample_set_file: Some("drop.txt".to_owned()),
                ..inert_config()
            })
            .expect_err("--exclude-samples must be refused");
            assert_eq!(
                err.to_string(),
                format!(
                    "--exclude-samples is not supported by {mode}; name the samples to keep \
                     with --filter-samples."
                )
            );
        }
    }

    /// Every public entry whose input already holds only hard calls refuses
    /// `--hard-calls` by name before it reads anything, so a library caller that
    /// skips `run_convert` cannot have the choice silently ignored.
    #[test]
    fn entries_that_read_only_hard_calls_refuse_hard_calls_by_name() {
        use empiroar_core::hard_call_rule::HardCallChoice;
        use ConvertInputFormat as In;
        use ConvertOutputFormat as Out;

        type Entry = fn(ConvertConfig) -> Result<(), Box<dyn Error>>;
        let entries: [(Entry, In, Out, usize, &str); 8] = [
            (
                execute_plink_conversion,
                In::Plink,
                Out::Roar,
                0,
                "--from plink",
            ),
            (
                execute_roar_conversion,
                In::Roar,
                Out::Roar,
                0,
                "--from roar",
            ),
            (crate::run_convert, In::Roar, Out::Roar, 2, "--from roar"),
            (
                execute_roar_to_plink_export,
                In::Roar,
                Out::Plink,
                0,
                "--to plink",
            ),
            (
                execute_roar_to_vcf_export,
                In::Roar,
                Out::Vcf,
                0,
                "--to vcf",
            ),
            (
                crate::execute_roar_to_bgen_export,
                In::Roar,
                Out::Bgen,
                0,
                "--to bgen",
            ),
            (
                crate::execute_roar_to_pgen_export,
                In::Roar,
                Out::Pgen,
                0,
                "--to pgen",
            ),
            (
                execute_roar_to_tsv_export,
                In::Roar,
                Out::Tsv,
                0,
                "--to tsv",
            ),
        ];
        for (entry, from, to, concat, mode) in entries {
            let config = ConvertConfig {
                from,
                to,
                input_path: Some("/missing/in.roar".to_owned()),
                concat_samples: (0..concat).map(|i| format!("/missing/{i}.roar")).collect(),
                hard_calls: Some(HardCallChoice::Probability {
                    min_probability: 0.9,
                }),
                ..inert_config()
            };
            assert_eq!(
                entry(config)
                    .expect_err("the choice must be refused")
                    .to_string(),
                format!(
                    "--hard-calls probability cannot be used with {mode}: its input already \
                     holds only hard calls. --hard-calls applies only to --from vcf, --from bgen \
                     and --from pgen."
                ),
                "{mode} ({concat} concat inputs)"
            );
        }
    }
}
