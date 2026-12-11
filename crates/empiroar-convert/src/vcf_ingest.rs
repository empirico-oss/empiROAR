//! VCF/BCF → roar ingest: the convert-side wiring around `empiroar-vcf`.
//!
//! `empiroar-vcf` knows how to make a shard set addressable by chromosome-local
//! ordinal and how to decode one record into three bitmaps. It deliberately knows
//! nothing about `ConvertConfig`, the parquet writer, `metadata.json`, or the
//! decorator stack. This module is the seam between them, and it is a thin one:
//! the VCF path reaches the *same* `write_chrom_partitions_*` writer, the same CAS
//! metadata commit, and the same `MinorEncodingSource` as PLINK does.
//!
//! # Why this path is shorter than the PLINK one
//!
//! `execute_triplet_conversion` loops shards *inside* each chromosome, advancing a
//! part-file cursor across them, because each PLINK triplet is its own
//! independently-addressed source. A [`VcfIngestPlan`] has already concatenated its
//! shards into one ordinal space per chromosome, so there is exactly one source and
//! one writer call per chromosome here — no cross-shard `file_idx` advancement
//! exists on this path to get wrong.
//!
//! # What ingest refuses rather than approximates
//!
//! Row-dropping filters (`--variant-list`, the MAC/MAF/missingness/HWE thresholds,
//! `--filter-samples`) are rejected for VCF input rather than applied. The plan's
//! anchor table counts *unfiltered* emitted rows, and the writer derives its work
//! plan from those counts; a decorator that dropped rows between the source and the
//! writer would leave the two disagreeing about what ordinal means, which is the
//! one failure mode in this design that surfaces as wrong data rather than an
//! error. Filtering VCF input properly means filtering at plan time so the anchors
//! agree, which is a separate change.

use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use log::{info, warn};

use empiroar_genotype_io::parquet_utils::{
    write_metadata_run_metrics_with_storage, DatasetCodingMetadata, GenotypeBatchSource,
    MetadataContribution, ParquetSerializingSource,
};
use empiroar_runtime::resource_profile::{
    write_resource_profile_timeseries, ResourceProfileConfig, ResourceProfileSession,
};
use empiroar_storage::StorageBackend;
use empiroar_vcf::{
    ReferenceSpans, RemoteAccess, SidecarPolicy, VcfDecodeOptions, VcfGenotypeSource,
    VcfIngestPlan, VcfIngestTally, VcfPlanOptions, VcfReferenceCheck,
};

use crate::run::ConvertConfig;

/// Where the per-run VCF decode tallies are written, beside `metadata.json`.
const INGEST_REPORT_FILE: &str = "vcf_ingest_report.json";

/// `embed_defaults::CONVERT_DESCRIPTION`, which this crate cannot name — the
/// facade depends on it, not the other way round. Pinned by
/// `the_vcf_ingest_path_recognises_the_default_description` in the facade's
/// `cli::args` tests.
/// Re-exported from [`crate::binary_ingest`], where it is shared with the other
/// binary ingest paths. Kept nameable here because callers already import it
/// from this module.
pub use crate::binary_ingest::PLINK_DEFAULT_DESCRIPTION;
use crate::binary_ingest::{reject_row_dropping_filters, roar_description};

/// Everything `--from vcf` needs that no other input format has.
///
/// Grouped into one struct rather than spread across `ConvertConfig` so the VCF
/// vocabulary stays in one place and the PLINK/roar paths never have to mention it.
#[derive(Debug, Clone, Default)]
pub struct VcfIngestSettings {
    /// A single shard (`--vcf`). Mutually exclusive with [`Self::glob`].
    pub input: Option<String>,
    /// A glob over shards of one cohort (`--vcf-glob`).
    pub glob: Option<String>,
    /// Genotype-decoding policy. Also fingerprinted into every sidecar, because it
    /// determines how many rows a record yields. Its hard-call rule is resolved
    /// by the plan from `ConvertConfig::hard_calls`.
    pub decode: VcfDecodeOptions,
    /// Row-anchor sidecar caching.
    pub sidecar: SidecarPolicy,
    /// How remote shard bytes are obtained.
    pub remote_access: RemoteAccess,
    /// Readahead window for ranged reads.
    pub read_block_bytes: usize,
    /// Compare each record's REF against `--reference` and report disagreements.
    pub reference_check: bool,
}

impl VcfIngestSettings {
    /// The one shard pattern this run reads, or an error naming what was wrong.
    pub fn pattern(&self) -> Result<&str, Box<dyn Error>> {
        crate::binary_ingest::resolve_singleton_or_glob(
            self.input.as_deref(),
            self.glob.as_deref(),
            "--vcf",
            "--vcf-glob",
            "--from vcf",
        )
    }
}

/// `FastaReferenceGenome` seen through the trait `empiroar-vcf` asks for.
///
/// The two traits are structurally identical; the duplication exists so
/// `empiroar-vcf` need not depend on `empiroar-convert`, which would close a crate
/// cycle. This is an impl on a concrete local type rather than the blanket
/// `impl<T: ReferenceGenome> ReferenceSpans for T` — the orphan rule forbids that,
/// since `ReferenceSpans` is foreign and `T` would be uncovered.
impl ReferenceSpans for crate::convert::FastaReferenceGenome {
    fn reference_span_at(&self, chrom: &str, pos: u32, len: usize) -> Option<String> {
        crate::convert::ReferenceGenome::reference_span_at(self, chrom, pos, len)
    }
}

/// Assemble the decorator stack the writer sees.
///
/// The order matters and mirrors the PLINK path deliberately: the reference check
/// observes rows exactly as the VCF declared them, minor encoding then decides
/// storage orientation, and sample reordering is last so it permutes whatever the
/// tier settled on. Keeping `wrap_with_minor_encoding` here — not skipping it
/// because VCF alleles are already authoritative — is what makes
/// `metadata.json:minor_allele_encoded` mean the same thing whatever the input
/// format was.
fn wrap_vcf_genotype_source(
    source: VcfGenotypeSource,
    reference: Option<Arc<dyn ReferenceSpans>>,
    tally: Arc<VcfIngestTally>,
    permutation: Option<Arc<crate::optimize_layout::SamplePermutation>>,
    master_n_samples: u32,
) -> Box<dyn GenotypeBatchSource> {
    use crate::convert::wrap_with_minor_encoding;
    use crate::optimize_layout::ReorderingGenotypeSource;

    let mut boxed: Box<dyn GenotypeBatchSource> = match reference {
        Some(reference) => Box::new(VcfReferenceCheck::wrap(source, reference, tally)),
        None => Box::new(source),
    };

    boxed = wrap_with_minor_encoding(boxed, master_n_samples, false);

    if let Some(perm) = permutation {
        boxed = Box::new(ReorderingGenotypeSource::wrap(boxed, perm));
    }

    boxed
}

/// VCF/BCF → roar conversion.
pub fn execute_vcf_conversion(config: ConvertConfig) -> Result<(), Box<dyn Error>> {
    empiroar_genotype_io::parquet_utils::qc_embedding::reject_if_embed_variant_qc_requested(
        config.embed_variant_qc,
        config.embed_variant_qc_hwe,
    )?;
    reject_row_dropping_filters(&config, "--from vcf")?;

    let start_time = Instant::now();
    let resource_profile_session = ResourceProfileSession::start(ResourceProfileConfig {
        enabled: config.resource_profile_enabled,
        interval: Duration::from_secs_f64(config.resource_profile_interval_seconds),
        output_timeseries_path: config.resource_profile_output_timeseries.clone(),
    });

    let result = ingest(&config);
    let total_rows = match result {
        Ok(rows) => rows,
        Err(err) => {
            resource_profile_session.abort();
            return Err(err);
        }
    };

    let resource_profile_outcome = resource_profile_session.finish();
    if let (Some(timeseries_path), Some(samples)) = (
        resource_profile_outcome.output_timeseries_path.as_deref(),
        resource_profile_outcome.samples.as_deref(),
    ) {
        let timeseries_result = empiroar_storage::create_storage_backend(timeseries_path)
            .map_err(|e| e.to_string())
            .and_then(|timeseries_storage| {
                write_resource_profile_timeseries(
                    samples,
                    timeseries_path,
                    timeseries_storage.as_ref(),
                )
                .map_err(|e| e.to_string())
            });
        if let Err(err) = timeseries_result {
            warn!(
                "Resource profile time series write failed; continuing without it: {}",
                err
            );
        }
    }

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
        "Conversion complete in {:.2?}. Wrote {} variants",
        elapsed, total_rows
    );
    Ok(())
}

/// The conversion proper, separated so the resource-profile session can be
/// finished on both the success and the failure path exactly once.
fn ingest(config: &ConvertConfig) -> Result<usize, Box<dyn Error>> {
    use crate::optimize_layout::{LayoutOptimization, SamplePermutation};

    let pattern = config.vcf.pattern()?;
    let input_storage: Arc<dyn StorageBackend> =
        empiroar_storage::create_storage_backend(pattern).map_err(|e| -> Box<dyn Error> { e })?;

    let plan_options = VcfPlanOptions {
        decode: config.vcf.decode.clone(),
        hard_calls: config.hard_calls,
        // The writer only ever asks for ordinals that are multiples of
        // `rows_per_batch`, so anchoring at exactly that stride means every request
        // lands on an anchor with nothing to skip.
        stride: config.rows_per_batch,
        sidecar: config.vcf.sidecar,
        remote_access: config.vcf.remote_access,
        read_block_bytes: config.vcf.read_block_bytes,
        working_dir: Some(PathBuf::from(&config.working_dir)),
    };

    info!("Converting VCF/BCF input to parquet format...");
    let plan = Arc::new(VcfIngestPlan::build(
        pattern,
        &plan_options,
        &input_storage,
    )?);
    let canonical_sample_ids = plan.sample_ids().to_vec();
    let hard_calls = plan.hard_calls();
    info!(
        "  - Inputs: {} shard(s) matching {pattern}, {} sample(s), {} chromosome(s); output: {}, threads: {}",
        plan.shards().len(),
        canonical_sample_ids.len(),
        plan.chromosomes().len(),
        config.output_path,
        config.num_threads,
    );
    info!("hard calls: {hard_calls}");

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

    let reference: Option<Arc<dyn ReferenceSpans>> =
        match (config.vcf.reference_check, config.reference_path.as_deref()) {
            (true, Some(path)) => Some(Arc::new(crate::convert::FastaReferenceGenome::open(path)?)),
            (true, None) => return Err("--vcf-reference-check requires --reference".into()),
            (false, Some(_)) => {
                warn!(
                    "--reference was supplied without --vcf-reference-check; VCF REF/ALT are \
                 already authoritative, so the FASTA is not consulted"
                );
                None
            }
            (false, None) => None,
        };

    let output_storage = empiroar_storage::create_storage_backend(&config.output_path)
        .map_err(|e| -> Box<dyn Error> { e })?;

    let existing_metadata =
        empiroar_genotype_io::parquet_utils::read_existing_metadata_with_storage(
            &config.output_path,
            output_storage.as_ref(),
        )?;

    let mut chromosomes = plan.chromosomes().to_vec();
    config.retain_requested_chromosomes(&mut chromosomes)?;

    // One source for the whole run: the plan already concatenated the shards, and
    // `GenotypeBatchSource` is `Sync` random access, so every chromosome worker
    // shares it rather than reopening the cohort per chromosome.
    let tally = Arc::new(VcfIngestTally::new());
    let genotype_source = wrap_vcf_genotype_source(
        VcfGenotypeSource::with_tally(Arc::clone(&plan), Arc::clone(&tally))?,
        reference,
        Arc::clone(&tally),
        shared_permutation,
        canonical_sample_ids.len() as u32,
    );
    let source = ParquetSerializingSource::new(genotype_source);

    let summary = crate::sharded_write::write_chromosomes(
        config,
        &chromosomes,
        &source,
        |chrom| plan.pos_span(chrom),
        existing_metadata.as_ref(),
        &config.shard_write_options(),
        output_storage.as_ref(),
    )?;
    let total_rows = summary.rows_written;
    let all_new_mappings = summary.file_mappings;

    empiroar_genotype_io::parquet_utils::chromosome_write_plan::commit_replacing(
        &config.output_path,
        MetadataContribution {
            sample_ids: output_sample_ids,
            description: roar_description(&config.description, "VCF/BCF"),
            new_file_mappings: all_new_mappings,
            duration_seconds: None,
            resource_profile: None,
            // `reference_used` records that a FASTA actually informed this
            // dataset, which on this path means the REF check ran — a `--reference`
            // supplied without `--vcf-reference-check` is never consulted (see the
            // decorator above) and must not be claimed here. Nothing on this path
            // is ever realigned, so there is no unaligned-variant policy to record.
            coding: DatasetCodingMetadata::new(
                config.vcf.reference_check && config.reference_path.is_some(),
                true,
                None,
            )
            .with_hard_calls(Some(hard_calls)),
        },
        config.write_mode,
        summary.replaced,
        output_storage.as_ref(),
    )?;

    let report = tally.snapshot(hard_calls, plan.skipped());
    info!("VCF ingest: {report}");
    if report.reference_check_was_vacuous() {
        warn!(
            "--vcf-reference-check answered for no rows at all: the FASTA's contig names \
             almost certainly do not match the cohort's"
        );
    }
    let report_path = output_storage.join_path(&config.output_path, INGEST_REPORT_FILE);
    output_storage
        .write_file(&report_path, serde_json::to_vec_pretty(&report)?)
        .map_err(|e| -> Box<dyn Error> { e })?;

    Ok(total_rows)
}
