//! PGEN → roar ingest: the convert-side wiring around `empiroar-pgen`.
//!
//! `empiroar-pgen` knows how to make a fileset addressable by chromosome-local
//! ordinal and how to decode one record into four-state hard calls. It
//! deliberately knows nothing about `ConvertConfig`, the parquet writer,
//! `metadata.json`, or the decorator stack. This module is the seam, and it is
//! thin: the PGEN path reaches the *same* per-chromosome fan-out, the same CAS
//! metadata commit, and the same `MinorEncodingSource` as PLINK, VCF and BGEN.
//!
//! The lifecycle around it — flag refusals, the resource-profile session, run
//! metrics — is shared with the other binary formats in [`crate::binary_ingest`].

use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;

use log::{info, warn};

use empiroar_genotype_io::parquet_utils::{
    DatasetCodingMetadata, GenotypeBatchSource, MetadataContribution, ParquetSerializingSource,
};
use empiroar_pgen::plan::warn_about_provisional_reference;
use empiroar_pgen::report::ReportContext;
use empiroar_pgen::{
    PgenGenotypeSource, PgenIngestPlan, PgenIngestTally, PgenPlanOptions, RemoteAccess,
};
use empiroar_storage::StorageBackend;

use crate::binary_ingest::{
    reject_row_dropping_filters, resolve_singleton_or_glob, roar_description, run_binary_ingest,
};
use crate::run::ConvertConfig;

/// Where the per-run PGEN decode tallies are written, beside `metadata.json`.
const INGEST_REPORT_FILE: &str = "pgen_ingest_report.json";

/// Everything `--from pgen` needs that no other input format has.
///
/// Grouped into one struct rather than spread across `ConvertConfig` so the
/// PGEN vocabulary stays in one place and the other paths never mention it.
#[derive(Debug, Clone, Default)]
pub struct PgenIngestSettings {
    /// A single `.pgen` (`--pgen`). Mutually exclusive with [`Self::glob`].
    pub input: Option<String>,
    /// A glob over the `.pgen` files of one cohort (`--pgen-glob`).
    pub glob: Option<String>,
    /// A `.pvar` that does not share its `.pgen`'s stem.
    pub pvar: Option<String>,
    /// A `.psam` that does not share its `.pgen`'s stem.
    pub psam: Option<String>,
    /// How remote bytes are obtained.
    pub remote_access: RemoteAccess,
    /// Readahead window for ranged reads.
    pub read_block_bytes: usize,
}

impl PgenIngestSettings {
    /// The one pattern this run reads, or an error naming what was wrong.
    pub fn pattern(&self) -> Result<&str, Box<dyn Error>> {
        resolve_singleton_or_glob(
            self.input.as_deref(),
            self.glob.as_deref(),
            "--pgen",
            "--pgen-glob",
            "--from pgen",
        )
    }
}

/// Assemble the decorator stack the writer sees.
///
/// The order mirrors the PLINK, VCF and BGEN paths deliberately: minor encoding
/// decides storage orientation, and sample reordering is last so it permutes
/// whatever the tier settled on. Keeping `wrap_with_minor_encoding` here — not
/// skipping it because a `.pvar` names REF and ALT explicitly — is what makes
/// `metadata.json:minor_allele_encoded` mean the same thing whatever the input
/// format was.
///
/// There is no reference-check decorator: a `.pvar`'s REF and ALT are
/// definitional in the same way a VCF's are, so a FASTA has nothing to decide.
fn wrap_pgen_genotype_source(
    source: Arc<PgenGenotypeSource>,
    permutation: Option<Arc<crate::optimize_layout::SamplePermutation>>,
    master_n_samples: u32,
) -> Box<dyn GenotypeBatchSource> {
    use crate::convert::wrap_with_minor_encoding;
    use crate::optimize_layout::ReorderingGenotypeSource;

    // `Arc`, not `Box`: an LD-compressed record patches the most recent non-LD
    // record, which can sit on the previous chromosome, so the whole file has to
    // be served by one source shared across the per-chromosome fan-out rather
    // than by one source per chromosome.
    let mut boxed: Box<dyn GenotypeBatchSource> = Box::new(source);
    boxed = wrap_with_minor_encoding(boxed, master_n_samples, false);
    if let Some(permutation) = permutation {
        boxed = Box::new(ReorderingGenotypeSource::wrap(boxed, permutation));
    }
    boxed
}

/// PGEN → roar conversion.
pub fn execute_pgen_conversion(config: ConvertConfig) -> Result<(), Box<dyn Error>> {
    reject_row_dropping_filters(&config, "--from pgen")?;
    run_binary_ingest(&config, "PGEN", ingest)
}

/// The conversion proper, wrapped by the shared run lifecycle.
fn ingest(config: &ConvertConfig) -> Result<usize, Box<dyn Error>> {
    use crate::optimize_layout::{LayoutOptimization, SamplePermutation};

    let pattern = config.pgen.pattern()?;
    let input_storage: Arc<dyn StorageBackend> =
        empiroar_storage::create_storage_backend(pattern).map_err(|e| -> Box<dyn Error> { e })?;

    let plan_options = PgenPlanOptions {
        remote_access: config.pgen.remote_access,
        read_block_bytes: config.pgen.read_block_bytes,
        working_dir: Some(PathBuf::from(&config.working_dir)),
        pvar: config.pgen.pvar.clone(),
        psam: config.pgen.psam.clone(),
        hard_calls: config.hard_calls,
    };

    info!("Converting PGEN input to parquet format...");
    let plan = Arc::new(PgenIngestPlan::build(
        pattern,
        &plan_options,
        &input_storage,
    )?);
    warn_about_provisional_reference(&plan);

    let canonical_sample_ids = plan.sample_ids().to_vec();
    info!(
        "  - Inputs: {} fileset(s) matching {pattern}, {} sample(s), {} chromosome(s), hard \
         calls: {}; output: {}, threads: {}",
        plan.shards().len(),
        canonical_sample_ids.len(),
        plan.chromosomes().len(),
        plan.hard_calls(),
        config.output_path,
        config.num_threads,
    );

    if config.reference_path.is_some() {
        warn!(
            "--reference was supplied with --from pgen; a .pvar names REF and ALT explicitly, so \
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

    let tally = Arc::new(PgenIngestTally::new());
    let source = ParquetSerializingSource::new(wrap_pgen_genotype_source(
        Arc::new(PgenGenotypeSource::with_tally(
            Arc::clone(&plan),
            Arc::clone(&tally),
        )),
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
            description: roar_description(&config.description, "PGEN"),
            new_file_mappings: summary.file_mappings,
            duration_seconds: None,
            resource_profile: None,
            // Nothing on this path is realigned against a reference, so there is
            // no unaligned-variant policy to record and `reference_used` is
            // false however `--reference` was spelled.
            coding: DatasetCodingMetadata::new(false, true, None)
                .with_hard_calls(Some(plan.hard_calls())),
        },
        config.write_mode,
        summary.replaced,
        output_storage.as_ref(),
    )?;

    write_ingest_report(config, &plan, &tally, output_storage.as_ref())?;
    Ok(summary.rows_written)
}

/// Write `pgen_ingest_report.json` beside `metadata.json`.
///
/// Everything in it is invisible in the dataset afterwards: which record
/// encodings the source used, how much of it was LD-compressed, and whether the
/// reference alleles were ever established against a reference genome.
fn write_ingest_report(
    config: &ConvertConfig,
    plan: &PgenIngestPlan,
    tally: &PgenIngestTally,
    storage: &dyn StorageBackend,
) -> Result<(), Box<dyn Error>> {
    let mut storage_modes: Vec<String> = plan
        .shards()
        .iter()
        .map(|shard| format!("{:?}", shard.header.mode()))
        .collect();
    storage_modes.sort();
    storage_modes.dedup();

    let report = tally.snapshot(ReportContext {
        storage_modes,
        shards: plan.shards().len(),
        reference_alleles_provisional: plan.any_provisional_ref(),
        hard_calls: plan.hard_calls(),
    });

    info!("PGEN ingest: {report}");

    let path = storage.join_path(&config.output_path, INGEST_REPORT_FILE);
    storage
        .write_file(&path, serde_json::to_vec_pretty(&report)?)
        .map_err(|e| -> Box<dyn Error> { e })?;
    Ok(())
}
