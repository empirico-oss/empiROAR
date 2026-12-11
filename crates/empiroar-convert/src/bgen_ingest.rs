//! BGEN → roar ingest: the convert-side wiring around `empiroar-bgen`.
//!
//! `empiroar-bgen` knows how to make a shard set addressable by chromosome-local
//! ordinal and how to decode one variant block into three bitmaps. It
//! deliberately knows nothing about `ConvertConfig`, the parquet writer,
//! `metadata.json`, or the decorator stack. This module is the seam, and it is a
//! thin one: the BGEN path reaches the *same* per-chromosome fan-out, the same
//! CAS metadata commit, and the same `MinorEncodingSource` as PLINK and VCF do.
//!
//! # What ingest refuses rather than approximates
//!
//! Row-dropping filters (`--variant-list`, the MAC/MAF/missingness/HWE
//! thresholds, `--filter-samples`, `--exclude-samples`) are rejected for BGEN input rather than
//! applied. The plan's anchor table counts *unfiltered* emitted rows, and the
//! writer derives its work plan from those counts; a decorator that dropped rows
//! between the source and the writer would leave the two disagreeing about what
//! an ordinal means, which is the one failure mode in this design that surfaces
//! as wrong data rather than an error. Convert first, then filter with
//! `--from roar`.

use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use log::{info, warn};

use empiroar_bgen::report::ReportContext;
use empiroar_bgen::semantics::resolve_hard_calls;
use empiroar_bgen::{
    BgenDecodeOptions, BgenGenotypeSource, BgenIngestPlan, BgenIngestTally, BgenPlanOptions,
};
use empiroar_core::hard_call_rule::{HardCallChoice, HardCallRule};
use empiroar_genotype_io::parquet_utils::{
    write_metadata_run_metrics_with_storage, DatasetCodingMetadata, GenotypeBatchSource,
    MetadataContribution, ParquetSerializingSource,
};
use empiroar_genotype_io::sidecar::SidecarPolicy;
use empiroar_runtime::resource_profile::{
    write_resource_profile_timeseries, ResourceProfileConfig, ResourceProfileSession,
};
use empiroar_storage::shard_reader::RemoteAccess;
use empiroar_storage::{AdmittedWritePlan, StorageBackend};

use crate::binary_ingest::{reject_row_dropping_filters, roar_description};
use crate::run::{ConvertConfig, ConvertOutputPlan};

/// Where the per-run BGEN decode tallies are written, beside `metadata.json`.
const INGEST_REPORT_FILE: &str = "bgen_ingest_report.json";

/// How a hard-call refusal names a BGEN input, one shard or a concat cohort list.
const BGEN_INPUT: &str = "--from bgen";

/// Everything `--from bgen` needs that no other input format has.
///
/// Grouped into one struct rather than spread across `ConvertConfig` so the BGEN
/// vocabulary stays in one place and the PLINK/roar/VCF paths never mention it.
#[derive(Debug, Clone, Default)]
pub struct BgenIngestSettings {
    /// A single shard (`--bgen`). Mutually exclusive with [`Self::glob`].
    pub input: Option<String>,
    /// A glob over shards of one cohort (`--bgen-glob`).
    pub glob: Option<String>,
    /// An Oxford `.sample` file, required when the shards embed no identifiers.
    pub sample_file: Option<String>,
    /// Genotype-decoding policy. Also fingerprinted into every sidecar, because
    /// it determines which rows come out and what they say. Its hard-call rule
    /// is resolved from `--hard-calls` by [`execute_bgen_conversion`].
    pub decode: BgenDecodeOptions,
    /// Row-anchor sidecar caching.
    pub sidecar: SidecarPolicy,
    /// How remote shard bytes are obtained.
    pub remote_access: RemoteAccess,
    /// Readahead window for ranged reads.
    pub read_block_bytes: usize,
}

impl BgenIngestSettings {
    /// The one shard pattern this run reads, or an error naming what was wrong.
    ///
    /// `--bgen` and `--bgen-glob` are the same thing to the planner — a literal
    /// path is a glob that matches once — so they collapse here rather than in
    /// the planner, which then has a single input to reason about.
    pub fn pattern(&self) -> Result<&str, Box<dyn Error>> {
        match (self.input.as_deref(), self.glob.as_deref()) {
            (Some(_), Some(_)) => {
                Err("--bgen and --bgen-glob are mutually exclusive; pass one".into())
            }
            (Some(path), None) => Ok(path),
            (None, Some(pattern)) => Ok(pattern),
            (None, None) => Err("--from bgen requires --bgen or --bgen-glob".into()),
        }
    }

    /// The decode policy this run uses: `--hard-calls`, resolved against what a
    /// BGEN supplies, on top of [`Self::decode`]'s other policies.
    ///
    /// Every BGEN stores probabilities, so there is no default: a run without
    /// `--hard-calls` is refused with the rules a BGEN can supply.
    fn decode_options(
        &self,
        hard_calls: Option<HardCallChoice>,
    ) -> Result<BgenDecodeOptions, Box<dyn Error>> {
        Ok(BgenDecodeOptions {
            hard_calls: Some(resolve_hard_calls(BGEN_INPUT, hard_calls)?),
            ..self.decode.clone()
        })
    }
}

/// The rule `decode` applies, as provenance records it. The single-cohort
/// ingest and each `--concat-samples` cohort record this.
pub(crate) fn recorded_hard_calls(decode: &BgenDecodeOptions) -> Option<HardCallRule> {
    decode.hard_calls
}

/// Assemble the decorator stack the writer sees.
///
/// The order mirrors the PLINK and VCF paths deliberately: minor encoding
/// decides storage orientation, and sample reordering is last so it permutes
/// whatever the tier settled on. Keeping `wrap_with_minor_encoding` here — not
/// skipping it because BGEN alleles are already authoritative — is what makes
/// `metadata.json:minor_allele_encoded` mean the same thing whatever the input
/// format was.
///
/// There is no reference-check decorator on this path yet: BGEN allele 0 is REF
/// by definition, exactly as VCF REF/ALT are, so a FASTA has nothing to decide.
fn wrap_bgen_genotype_source(
    source: BgenGenotypeSource,
    permutation: Option<Arc<crate::optimize_layout::SamplePermutation>>,
    master_n_samples: u32,
) -> Box<dyn GenotypeBatchSource> {
    use crate::convert::wrap_with_minor_encoding;
    use crate::optimize_layout::ReorderingGenotypeSource;

    let mut boxed: Box<dyn GenotypeBatchSource> = Box::new(source);
    boxed = wrap_with_minor_encoding(boxed, master_n_samples, false);
    if let Some(permutation) = permutation {
        boxed = Box::new(ReorderingGenotypeSource::wrap(boxed, permutation));
    }
    boxed
}

/// BGEN → roar conversion, of one sample set or, with `--concat-samples`, of
/// several concatenated on the sample axis.
///
/// A concat goes through [`crate::run_convert`], which admits its write mode
/// and comes back through [`execute_bgen_concat`]. Both directions decode with
/// the options [`BgenIngestSettings::decode_options`] resolves in
/// [`with_resolved_decode`], before any input is opened, so no caller can reach
/// a BGEN decode without a rule.
pub fn execute_bgen_conversion(config: ConvertConfig) -> Result<(), Box<dyn Error>> {
    if !config.concat_samples.is_empty() {
        return crate::run_convert(config);
    }
    execute_single_bgen_conversion(with_resolved_decode(config)?)
}

/// `--from bgen --concat-samples`, once its write mode has been admitted.
pub(crate) fn execute_bgen_concat(
    config: ConvertConfig,
    admitted: &AdmittedWritePlan<ConvertOutputPlan>,
) -> Result<(), Box<dyn Error>> {
    crate::concat_samples::execute_concat_bgen_samples(with_resolved_decode(config)?, admitted)
}

fn with_resolved_decode(mut config: ConvertConfig) -> Result<ConvertConfig, Box<dyn Error>> {
    config.bgen.decode = config.bgen.decode_options(config.hard_calls)?;
    Ok(config)
}

fn execute_single_bgen_conversion(config: ConvertConfig) -> Result<(), Box<dyn Error>> {
    empiroar_genotype_io::parquet_utils::qc_embedding::reject_if_embed_variant_qc_requested(
        config.embed_variant_qc,
        config.embed_variant_qc_hwe,
    )?;
    reject_row_dropping_filters(&config, "--from bgen")?;

    let start_time = Instant::now();
    let resource_profile_session = ResourceProfileSession::start(ResourceProfileConfig {
        enabled: config.resource_profile_enabled,
        interval: Duration::from_secs_f64(config.resource_profile_interval_seconds),
        output_timeseries_path: config.resource_profile_output_timeseries.clone(),
    });

    let total_rows = match ingest(&config) {
        Ok(rows) => rows,
        Err(err) => {
            resource_profile_session.abort();
            return Err(err);
        }
    };

    let outcome = resource_profile_session.finish();
    if let (Some(path), Some(samples)) = (
        outcome.output_timeseries_path.as_deref(),
        outcome.samples.as_deref(),
    ) {
        let written = empiroar_storage::create_storage_backend(path)
            .map_err(|e| e.to_string())
            .and_then(|storage| {
                write_resource_profile_timeseries(samples, path, storage.as_ref())
                    .map_err(|e| e.to_string())
            });
        if let Err(err) = written {
            warn!("Resource profile time series write failed; continuing without it: {err}");
        }
    }

    let elapsed = start_time.elapsed();
    let output_storage = empiroar_storage::create_storage_backend(&config.output_path)
        .map_err(|e| -> Box<dyn Error> { e })?;
    write_metadata_run_metrics_with_storage(
        &config.output_path,
        elapsed.as_secs_f64(),
        outcome.summary.clone(),
        output_storage.as_ref(),
    )?;

    info!(
        "BGEN conversion complete: {total_rows} row(s) written in {:.2?}",
        elapsed
    );
    Ok(())
}

/// The conversion proper, separated so the resource-profile session is finished
/// on both the success and the failure path exactly once.
fn ingest(config: &ConvertConfig) -> Result<usize, Box<dyn Error>> {
    use crate::optimize_layout::{LayoutOptimization, SamplePermutation};

    let pattern = config.bgen.pattern()?;
    let input_storage: Arc<dyn StorageBackend> =
        empiroar_storage::create_storage_backend(pattern).map_err(|e| -> Box<dyn Error> { e })?;

    let plan_options = BgenPlanOptions {
        decode: config.bgen.decode.clone(),
        // The writer only ever asks for ordinals that are multiples of
        // `rows_per_batch`, so anchoring at exactly that stride means every
        // request lands on an anchor with nothing to skip.
        stride: config.rows_per_batch,
        sidecar: config.bgen.sidecar,
        remote_access: config.bgen.remote_access,
        read_block_bytes: config.bgen.read_block_bytes,
        working_dir: Some(PathBuf::from(&config.working_dir)),
        sample_file: config.bgen.sample_file.clone(),
    };

    info!("Converting BGEN input to parquet format...");
    let plan = Arc::new(BgenIngestPlan::build(
        pattern,
        &plan_options,
        &input_storage,
    )?);
    let canonical_sample_ids = plan.sample_ids().to_vec();
    info!(
        "  - Inputs: {} shard(s) matching {pattern}, {} sample(s), {} chromosome(s); output: \
         {}, threads: {}",
        plan.shards().len(),
        canonical_sample_ids.len(),
        plan.chromosomes().len(),
        config.output_path,
        config.num_threads,
    );

    if config.reference_path.is_some() {
        warn!(
            "--reference was supplied with --from bgen; BGEN allele 0 is REF by definition, so \
             the FASTA is not consulted"
        );
    }

    let shared_permutation: Option<Arc<SamplePermutation>> = match &config.layout_optimization {
        LayoutOptimization::Disabled => None,
        LayoutOptimization::NoOp { reason } => {
            warn!("{reason}");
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

    let output_storage = empiroar_storage::create_storage_backend(&config.output_path)
        .map_err(|e| -> Box<dyn Error> { e })?;
    let existing_metadata =
        empiroar_genotype_io::parquet_utils::read_existing_metadata_with_storage(
            &config.output_path,
            output_storage.as_ref(),
        )?;

    let mut chromosomes = plan.chromosomes().to_vec();
    config.retain_requested_chromosomes(&mut chromosomes)?;

    // One source for the whole run: the plan already concatenated the shards,
    // and `GenotypeBatchSource` is `Sync` random access, so every chromosome
    // worker shares it rather than reopening the cohort per chromosome.
    let tally = Arc::new(BgenIngestTally::new());
    let source = ParquetSerializingSource::new(wrap_bgen_genotype_source(
        BgenGenotypeSource::with_tally(Arc::clone(&plan), Arc::clone(&tally)),
        shared_permutation,
        canonical_sample_ids.len() as u32,
    ));

    let summary = crate::sharded_write::write_chromosomes(
        config,
        &chromosomes,
        &source,
        |chrom| plan.pos_span(chrom),
        existing_metadata.as_ref(),
        &config.shard_write_options(),
        output_storage.as_ref(),
    )?;

    empiroar_genotype_io::parquet_utils::chromosome_write_plan::commit_replacing(
        &config.output_path,
        MetadataContribution {
            sample_ids: output_sample_ids,
            description: roar_description(&config.description, "BGEN"),
            new_file_mappings: summary.file_mappings,
            duration_seconds: None,
            resource_profile: None,
            // Nothing on this path is realigned against a reference, so there is
            // no unaligned-variant policy to record and `reference_used` is
            // false however `--reference` was spelled.
            coding: DatasetCodingMetadata::new(false, true, None)
                .with_hard_calls(recorded_hard_calls(plan.decode_options())),
        },
        config.write_mode,
        summary.replaced,
        output_storage.as_ref(),
    )?;

    write_ingest_report(config, &plan, &tally, output_storage.as_ref())?;
    Ok(summary.rows_written)
}

/// Write `bgen_ingest_report.json` beside `metadata.json`.
///
/// Everything in it is invisible in the dataset afterwards: which rule turned a
/// probability distribution into a call, how many calls the floor declined to
/// make, whether the sample order was verified or assumed.
fn write_ingest_report(
    config: &ConvertConfig,
    plan: &BgenIngestPlan,
    tally: &BgenIngestTally,
    storage: &dyn StorageBackend,
) -> Result<(), Box<dyn Error>> {
    let stats = plan.stats();
    let report = tally.snapshot(ReportContext {
        options: plan.decode_options(),
        hard_calls: plan.hard_calls(),
        sample_identity: plan.sample_identity(),
        layouts: plan
            .shards()
            .iter()
            .map(|s| format!("{:?}", s.index.layout()))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect(),
        compressions: plan
            .shards()
            .iter()
            .map(|s| format!("{:?}", s.index.compression()))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect(),
        bit_depths: stats.bit_depths.clone(),
        variants_scanned: stats.variants,
        rows_emitted: stats.rows,
        multiallelic_sites: stats.multiallelic_sites,
        alts_skipped: stats.alts_skipped,
    });

    info!("BGEN ingest: {report}");
    // ROAR has no slot recording that a call was inferred from a probability
    // rather than asserted, so the only place it can be said is here.
    warn!(
        "{} row(s) were hard-called from probabilities by --hard-calls {}; roar stores three \
         bitmaps per variant and cannot record that a call was inferred rather than asserted",
        report.rows_unphased + report.rows_phased,
        report.hard_calls
    );
    if report.rows_phased > 0 {
        warn!(
            "{} row(s) came from phased blocks; phase is not representable in roar and was \
             discarded",
            report.rows_phased
        );
    }
    let path = storage.join_path(&config.output_path, INGEST_REPORT_FILE);
    storage
        .write_file(&path, serde_json::to_vec_pretty(&report)?)
        .map_err(|e| -> Box<dyn Error> { e })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A two-variant BGEN of three samples, `A0` to `A2`.
    fn write_bgen(path: &std::path::Path) {
        use croaring::Bitmap;
        use empiroar_bgen::write::{BgenWriteOptions, BgenWriter};

        let samples: Vec<String> = (0..3).map(|i| format!("A{i}")).collect();
        let storage: Arc<dyn StorageBackend> =
            Arc::new(empiroar_storage::LocalStorageBackend::new());
        let mut writer = BgenWriter::create(
            &path.to_string_lossy(),
            &samples,
            BgenWriteOptions {
                compression: empiroar_bgen::Compression::Zlib,
                bits: 8,
            },
            storage,
        )
        .unwrap();
        for position in [100, 200] {
            writer
                .write_variant(
                    "chr1",
                    position,
                    &format!("chr1:{position}:A:G"),
                    "A",
                    "G",
                    &Bitmap::of(&[1]),
                    &Bitmap::of(&[2]),
                    &Bitmap::new(),
                )
                .unwrap();
        }
        writer.finish().unwrap();
    }

    /// The writer sees the source through minor encoding and the layout
    /// permutation; the rule must survive both, as concat reads it from there.
    #[test]
    fn the_decorated_source_states_the_rule_its_plan_decodes_by() {
        use crate::optimize_layout::SamplePermutation;
        use empiroar_identity::sample_utils::SampleIndex;

        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("a.bgen");
        write_bgen(&path);
        let settings = BgenIngestSettings {
            sidecar: SidecarPolicy::Off,
            ..Default::default()
        };
        let decode = settings
            .decode_options(Some(HardCallChoice::Dosage {
                max_dosage_distance: 0.1,
            }))
            .unwrap();
        let storage: Arc<dyn StorageBackend> =
            Arc::new(empiroar_storage::LocalStorageBackend::new());
        let plan = BgenIngestPlan::build(
            &path.to_string_lossy(),
            &BgenPlanOptions {
                decode: decode.clone(),
                sidecar: SidecarPolicy::Off,
                ..Default::default()
            },
            &storage,
        )
        .unwrap();
        let ids: Vec<String> = plan.sample_ids().iter().rev().cloned().collect();
        let permutation = SamplePermutation::from_groups(
            vec![ids],
            &SampleIndex::from_owned(plan.sample_ids().to_vec()),
        )
        .unwrap();

        let wrapped = wrap_bgen_genotype_source(
            BgenGenotypeSource::open(Arc::new(plan)),
            Some(Arc::new(permutation)),
            3,
        );
        assert_eq!(wrapped.hard_calls(), decode.hard_calls);
        assert_eq!(recorded_hard_calls(&decode), decode.hard_calls);
    }
}
