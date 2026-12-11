//! The `--from trees` ingest proper. See [`crate::trees_ingest`] for why it is
//! behind a feature.
//!
//! # The fingerprint check is not a warning
//!
//! A tree sequence carries no REF/ALT of its own: the decoder emits provisional
//! labels (ancestral as REF, derived as ALT) and a *synthetic* reference FASTA,
//! written by a separate pass, is what decides which of the two a row is actually
//! anchored on. That pass writes a [`ReferenceReport`] beside the FASTA carrying
//! the policy it drew under and a fingerprint over the plan it drew for.
//!
//! When `--reference` is supplied this module reads that report and runs
//! [`ReferenceReport::verify_plans`] against the plan *this* pass just built,
//! before a single genotype is decoded. A mismatch is a hard error. Continuing
//! would align row *n* against the base written for some other row: every REF/ALT
//! label after the divergence would be wrong, no downstream check could detect
//! it, and the dataset would look entirely normal. It is the only check on this
//! path whose absence produces silently wrong data rather than a visible failure,
//! which is why it is unconditional and why it runs before the FASTA is even
//! opened — the report is a few hundred bytes and the check is a hash compare, so
//! a divergence costs nothing to find, while opening the FASTA first would mmap a
//! contig-sized file only to reject it.
//!
//! # Why the reference FASTA must be local
//!
//! [`FastaReferenceGenome`] resolves a base by mmapping the file and indexing it,
//! which an object store cannot serve. The pass that *writes* the FASTA can write
//! a remote one (it spools and uploads), so the asymmetry is real and is rejected
//! here with a message that says so rather than surfacing as an mmap error on a
//! path that does not exist locally.

use std::error::Error;
use std::sync::Arc;
use std::time::Duration;

use log::{info, warn};

use empiroar_core::hard_call_rule::{HardCallRule, SourceField};
use empiroar_genotype_io::genotype_parquet_write::GenotypeShardWriteOptions;
use empiroar_genotype_io::parquet_utils::{
    DatasetCodingMetadata, GenotypeBatchSource, MetadataContribution, ParquetSerializingSource,
};
use empiroar_storage::is_remote;
use empiroar_trees::decode::budget::{BatchBudget, RowCostModel, TreeSeqFootprint};
use empiroar_trees::plan::chrom_plan::PlanSummary;
use empiroar_trees::plan::{PlannedCohort, RunIrregularities};
use empiroar_trees::reference_report::{report_uri_for, ReferenceReport};
use empiroar_trees::source::TreesGenotypeSource;
use empiroar_trees::StepTimings;

use crate::binary_ingest::{reject_row_dropping_filters, roar_description, run_binary_ingest};
use crate::convert::{
    wrap_with_minor_encoding, write_conversion_report_with_storage, AlleleAligner,
    ConversionReport, ConversionReportAccumulator, FastaReferenceGenome, PlinkAlleleAligner,
    ReferenceAligningSource, ReferenceGenome, ReferenceUnalignedVariants,
};
use crate::optimize_layout::{LayoutOptimization, ReorderingGenotypeSource, SamplePermutation};
use crate::run::ConvertConfig;

/// What one chromosome's Hive partition received.
#[derive(Debug, Clone, PartialEq)]
pub struct TreesChromWrite {
    pub chrom: String,
    /// Rows the source actually produced, which is fewer than the plan's row
    /// count when an unaligned-variant policy of `drop` removed rows.
    pub rows_written: u64,
    /// `part-<N>.parquet` files under `chrom=<chrom>/`.
    pub files_written: usize,
    /// Lowest position written, or `None` for a partition with no rows.
    pub min_pos: Option<u32>,
    pub max_pos: Option<u32>,
    /// Wall-clock seconds for this chromosome alone. Chromosomes are written
    /// concurrently, so these do not sum to the phase's elapsed time.
    pub seconds: f64,
}

/// What a `--from trees` ingest produced.
///
/// Returned rather than only logged because the plan-derived half of it — the row
/// and site counts, the per-chromosome fingerprints, the irregularities — is the
/// only record of what the run decided *before* it decoded anything, and it is
/// not recoverable from the dataset afterwards. A library caller reports it;
/// `execute_trees_conversion` discards it.
#[derive(Debug, Clone)]
pub struct TreesIngestOutcome {
    /// The `.trees` file the rows came from, as the loaded handle names it.
    pub trees_path: String,
    pub output_path: String,
    pub reference_fasta: Option<String>,
    /// Whether a reference actually informed the labels, as stamped into
    /// `metadata.json`. Derived from the stack that was built, never declared.
    pub reference_used: bool,
    pub minor_allele_encoded: bool,
    /// The policy that was in force, or `None` when no reference was consulted
    /// and nothing could be unaligned.
    pub unaligned_variants: Option<ReferenceUnalignedVariants>,
    /// Diploid individuals, which is the dataset's sample count.
    pub individuals: usize,
    /// One entry per written Hive partition, in write order.
    pub chroms: Vec<TreesChromWrite>,
    /// One entry per planned chromosome, including any that planned no rows.
    pub plans: Vec<PlanSummary>,
    pub rows_planned: u64,
    pub rows_written: u64,
    pub sites: u64,
    pub files_written: usize,
    /// The decode window the budget chose, which is also the parquet row-group
    /// size. Reported because it is the knob that explains a run's peak memory.
    pub rows_per_batch: usize,
    /// Threads the write ran on, and the reader count the budget divided by.
    pub threads: usize,
    /// Alignment tallies, or `None` when no reference was consulted.
    pub alignment: Option<ConversionReport>,
    /// Where those tallies were written, beside the dataset.
    pub conversion_report_path: Option<String>,
    pub irregularities: RunIrregularities,
    pub timings: StepTimings,
}

/// Tree sequence → roar conversion, reporting what it did.
///
/// `cohort` is an escape hatch for a caller that has *already* planned this tree
/// sequence — because it wrote a synthetic reference from that plan moments ago —
/// and wants both passes driven by one object rather than by two that happen to
/// agree. The fingerprint check still runs over the plan that is passed in: the
/// day it stops passing is the day the report and the plan have stopped meaning
/// the same thing, and that is worth failing on even where divergence should be
/// unrepresentable. `None` plans the file here, which is what the dispatch does.
pub fn run_trees_ingest(
    config: &ConvertConfig,
    cohort: Option<&PlannedCohort>,
) -> Result<TreesIngestOutcome, Box<dyn Error>> {
    reject_row_dropping_filters(config, "--from trees")?;
    // Before the resource-profile session starts, because a policy that cannot be
    // executed is a configuration error and not a run that failed. The range check
    // is `PlanPolicy`'s rather than restated here.
    config.trees.policy.validate()?;
    if let Some(fasta) = config.reference_path.as_deref() {
        reject_remote_reference(fasta)?;
    }

    let mut produced = None;
    run_binary_ingest(config, "tree sequence", |config| {
        let outcome = ingest(config, cohort)?;
        let rows = outcome.rows_written as usize;
        produced = Some(outcome);
        Ok(rows)
    })?;
    Ok(produced.expect("run_binary_ingest calls the ingest exactly once on its success path"))
}

/// The conversion proper, wrapped by the shared run lifecycle.
fn ingest(
    config: &ConvertConfig,
    prebuilt: Option<&PlannedCohort>,
) -> Result<TreesIngestOutcome, Box<dyn Error>> {
    let mut timings = StepTimings::new();

    let planned;
    let cohort = match prebuilt {
        Some(cohort) => cohort,
        None => {
            planned = PlannedCohort::load(
                config.trees.path()?,
                &config.trees.chroms,
                &config.trees.policy,
                &mut timings,
            )?;
            &planned
        }
    };

    // The pool size, not the chromosome count: the writer's intra-chromosome
    // fan-out and the per-chromosome one below share one pool, so the number of
    // batches alive at once is bounded by its thread count. Passing the chromosome
    // count would under-count a single-chromosome run by the whole pool.
    let threads = config.num_threads.max(1);
    let source = build_source(cohort, config.trees.memory_ceiling_bytes, threads)?;
    let rows_per_batch = source.rows_per_batch();
    // The one place the budget's figure becomes the writer's window width, so the
    // one place worth saying it out loud: it is the knob that explains a run's peak
    // memory, and a run that was killed is much easier to explain with it in the log.
    // A ceiling too small for its readers' cursors needs no warning here — it never
    // reaches this line, because `BatchBudget::new` refuses it above.
    info!(
        "{}; window width {rows_per_batch} rows over {threads} readers",
        source.budget()
    );

    let reference = match config.reference_path.as_deref() {
        Some(fasta) => Some(verified_reference(config, cohort, fasta, &mut timings)?),
        None => None,
    };

    let canonical_sample_ids = cohort.sample_ids();
    if canonical_sample_ids.is_empty() {
        return Err(format!(
            "the tree sequence at {} reports no samples; every genotype bitmap would be empty \
             and the dataset would be written with a zero exit code",
            cohort.handle().origin().display()
        )
        .into());
    }

    // Only chromosomes with rows. A chromosome the layout covers but that holds no
    // site produces no partition, and asking the writer for one would create an
    // empty `chrom=<x>/` directory that a reader would then have to tolerate.
    let mut chromosomes: Vec<String> = cohort
        .plans()
        .iter()
        .filter(|plan| plan.row_count() > 0)
        .map(|plan| plan.chrom().to_owned())
        .collect();
    config.retain_requested_chromosomes(&mut chromosomes)?;
    if chromosomes.is_empty() {
        return Err(format!(
            "no chromosome planned from {} has any row to write; the writer would commit an \
             empty dataset and exit successfully",
            cohort.handle().origin().display()
        )
        .into());
    }

    info!("Converting tree-sequence input to parquet format...");
    info!(
        "  - Input: {}, {} sample(s), {} chromosome(s), {} planned row(s); output: {}, threads: \
         {}",
        cohort.handle().origin().display(),
        canonical_sample_ids.len(),
        chromosomes.len(),
        cohort.rows(),
        config.output_path,
        threads,
    );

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

    let report = reference
        .is_some()
        .then(|| Arc::new(ConversionReportAccumulator::new()));
    let serializing = ParquetSerializingSource::new(wrap_trees_genotype_source(
        source,
        reference,
        report.clone(),
        config.reference_unaligned_variants,
        shared_permutation,
        canonical_sample_ids.len() as u32,
    ));

    let output_storage = empiroar_storage::create_storage_backend(&config.output_path)
        .map_err(|e| -> Box<dyn Error> { e })?;
    let existing_metadata =
        empiroar_genotype_io::parquet_utils::read_existing_metadata_with_storage(
            &config.output_path,
            output_storage.as_ref(),
        )?;

    // The source dictates its batch width rather than preferring one:
    // `TreesGenotypeSource` rejects a window wider than its budget instead of
    // shortening it, so `--rows-per-batch` cannot be honoured and the budget's
    // figure is substituted. Everything else in the options is the caller's.
    let options = GenotypeShardWriteOptions {
        rows_per_batch: rows_per_batch.max(1),
        batches_per_file: config.batches_per_file,
        genotype_compression: config.genotype_compression,
    };

    let summary = in_pool(threads, || {
        crate::sharded_write::write_chromosomes(
            config,
            &chromosomes,
            &serializing,
            |chrom| pos_span(cohort, chrom),
            existing_metadata.as_ref(),
            &options,
            output_storage.as_ref(),
        )
        .map_err(|e| e.to_string())
    })?;
    timings.record(
        "write_chroms",
        Duration::from_secs_f64(summary.elapsed_seconds),
    );
    // Recorded after the join so they survive the parallel fan-out; `write_chroms`
    // above is the phase's real elapsed time.
    for chrom in &summary.per_chrom {
        timings.record(
            format!("write_chrom.{}", chrom.chrom),
            Duration::from_secs_f64(chrom.seconds),
        );
    }

    // Derived from the stack that was actually composed rather than from an
    // argument: `reference_used` is the flag every downstream reader consults to
    // decide whether REF/ALT labels are trustworthy, and a caller-supplied claim
    // over an unaligned dataset is silently wrong data rather than an error.
    let coding = match config.reference_path.as_deref() {
        Some(_) => {
            DatasetCodingMetadata::new(true, true, Some(config.reference_unaligned_variants))
        }
        None => DatasetCodingMetadata::new(false, true, None),
    }
    .with_hard_calls(Some(HardCallRule::file(SourceField::Genotypes)));
    timings.time("commit_metadata", || -> Result<(), Box<dyn Error>> {
        empiroar_genotype_io::parquet_utils::chromosome_write_plan::commit_replacing(
            &config.output_path,
            MetadataContribution {
                sample_ids: output_sample_ids,
                description: roar_description(&config.description, "tree sequence"),
                new_file_mappings: summary.file_mappings.clone(),
                duration_seconds: None,
                resource_profile: None,
                coding,
            },
            config.write_mode,
            summary.replaced,
            output_storage.as_ref(),
        )?;
        Ok(())
    })?;

    // After the metadata commit, so a dataset that exists always has its report
    // beside it; a report written first would survive a failed write and describe
    // a dataset that is not there.
    let alignment = report.as_ref().map(|accumulator| accumulator.finish());
    let conversion_report_path = match &alignment {
        Some(report) => {
            timings.time(
                "write_conversion_report",
                || -> Result<(), Box<dyn Error>> {
                    write_conversion_report_with_storage(
                        &config.output_path,
                        config.reference_path.as_deref(),
                        report,
                        output_storage.as_ref(),
                    )?;
                    Ok(())
                },
            )?;
            info!(
                "Reference alignment: kept {}, skipped {}",
                report.total_kept, report.total_skipped
            );
            Some(output_storage.join_path(&config.output_path, "conversion_report.json"))
        }
        None => None,
    };

    let chroms: Vec<TreesChromWrite> = summary
        .per_chrom
        .iter()
        .map(|written| {
            let spans = || {
                summary
                    .file_mappings
                    .iter()
                    .filter(|m| m.chrom == written.chrom)
            };
            TreesChromWrite {
                chrom: written.chrom.clone(),
                rows_written: written.rows_written as u64,
                files_written: written.files_written,
                min_pos: spans().map(|m| m.min_pos).min(),
                max_pos: spans().map(|m| m.max_pos).max(),
                seconds: written.seconds,
            }
        })
        .collect();

    Ok(TreesIngestOutcome {
        trees_path: cohort.handle().origin().display().to_string(),
        output_path: config.output_path.clone(),
        reference_fasta: config.reference_path.clone(),
        reference_used: coding.reference_used,
        minor_allele_encoded: coding.minor_allele_encoded,
        unaligned_variants: config
            .reference_path
            .as_ref()
            .map(|_| config.reference_unaligned_variants),
        individuals: canonical_sample_ids.len(),
        rows_written: chroms.iter().map(|c| c.rows_written).sum(),
        files_written: chroms.iter().map(|c| c.files_written).sum(),
        chroms,
        plans: cohort.summaries(),
        rows_planned: cohort.rows(),
        sites: cohort.sites(),
        rows_per_batch,
        threads,
        alignment,
        conversion_report_path,
        irregularities: cohort.irregularities(),
        timings,
    })
}

/// Assemble the decorator stack the writer sees.
///
/// The order mirrors the PLINK, VCF, BGEN and PGEN paths deliberately: align
/// first so REF/ALT are settled, minor encoding next so storage orientation is
/// decided against the labels that survived, and sample reordering last so it
/// permutes whatever the tier settled on.
///
/// Reaching the production aligner rather than flipping alleles here is the point
/// of the whole direction: a site the synthetic reference wrote alt-major has to
/// become `VariantOrientation::Swapped` under *exactly* the semantics convert
/// uses, or a simulated cohort proves nothing about the alignment path it was
/// built to exercise.
///
/// [`PlinkAlleleAligner`] despite the name: the trees decoder emits the same
/// provisional labelling PLINK's does (ALT = the counted allele = the derived
/// state), and span matching against the FASTA is the only signal a synthetic
/// reference carries — there is no declared allele column and no orienting
/// variant id to trust.
///
/// Lifetime-parameterised because the innermost source borrows the tree sequence it
/// reads. Every decorator above it is generic over its inner source, so the whole
/// stack inherits the borrow and the whole stack is freed with the ingest — which is
/// what keeps a driver that ingests 22 chromosomes from holding 22 ARGs.
fn wrap_trees_genotype_source<'ts>(
    source: TreesGenotypeSource<'ts>,
    reference: Option<Arc<dyn ReferenceGenome>>,
    report: Option<Arc<ConversionReportAccumulator>>,
    unaligned_policy: ReferenceUnalignedVariants,
    permutation: Option<Arc<SamplePermutation>>,
    master_n_samples: u32,
) -> Box<dyn GenotypeBatchSource + 'ts> {
    let mut boxed: Box<dyn GenotypeBatchSource + 'ts> = Box::new(source);
    if let (Some(reference), Some(report)) = (reference, report) {
        let aligner: Arc<dyn AlleleAligner> = Arc::new(PlinkAlleleAligner::default());
        boxed = Box::new(ReferenceAligningSource::wrap(
            boxed,
            aligner,
            Some(reference),
            report,
            unaligned_policy,
        ));
    }
    // Applied on every path, aligned or not, exactly as the other four ingests do,
    // so `metadata.json:minor_allele_encoded` means the same thing whatever format
    // produced the dataset.
    boxed = wrap_with_minor_encoding(boxed, master_n_samples, false);
    if let Some(permutation) = permutation {
        boxed = Box::new(ReorderingGenotypeSource::wrap(boxed, permutation));
    }
    boxed
}

/// The source, with a budget sized for the parallelism the write will run at.
///
/// The source borrows `cohort`'s handle rather than cloning its `Arc`, so every tree
/// the read builds is freed when the source goes out of scope at the end of the
/// ingest instead of living as long as the process.
///
/// A stated ceiling that cannot pay for the loaded tree sequence, the readers'
/// resident cursors and a row each leaves as an error here, before any output object
/// is touched — and the tree sequence is the term that usually decides it, since a
/// chromosome-scale ARG's edge table is tens of gigabytes whatever the batch size.
///
/// Both arms charge the real tree sequence and not a figure derived from the cohort:
/// `with_tree_nodes` and `TreeSeqFootprint::of` on each, read off the one handle the
/// run will actually decode from. The cost model's own defaults are a single
/// coalesced tree and no file at all, which are precisely the terms a hard ceiling
/// cannot absorb, so a second source of truth here would understate exactly the runs
/// the ceiling exists for.
fn build_source(
    cohort: &PlannedCohort,
    memory_ceiling_bytes: Option<usize>,
    readers: usize,
) -> Result<TreesGenotypeSource<'_>, Box<dyn Error>> {
    let plans = cohort.plans().to_vec();
    // The cohort's own scan rather than a second one: it is a property of the
    // whole coordinate space, the plan pass already paid for it, and a source
    // built without it would call an isolated sample hom-ref.
    let isolation = Arc::clone(cohort.isolation_candidates());
    let source = match memory_ceiling_bytes.filter(|ceiling| *ceiling > 0) {
        Some(ceiling) => {
            let handle = cohort.handle();
            let cost = RowCostModel::neutral_coalescent(cohort.individuals())
                .with_tree_nodes(handle.num_nodes());
            TreesGenotypeSource::new(
                handle,
                plans,
                isolation,
                BatchBudget::new(cost, TreeSeqFootprint::of(handle), ceiling, readers)?,
            )?
        }
        None => {
            TreesGenotypeSource::with_neutral_budget(cohort.handle(), plans, isolation, readers)?
        }
    };
    Ok(source)
}

/// The cohort-wide inclusive position span of one chromosome, for the write
/// planner's overlap check.
///
/// Read off the plan, which already holds every position in ascending order, so
/// nothing is decoded to answer it.
fn pos_span(cohort: &PlannedCohort, chrom: &str) -> Option<(u32, u32)> {
    let plan = cohort.plans().iter().find(|plan| plan.chrom() == chrom)?;
    let positions = plan.positions();
    Some((*positions.first()?, *positions.last()?))
}

/// Read the reference report, prove it describes `cohort`'s plan, then open the
/// FASTA. In that order — see the module doc.
fn verified_reference(
    config: &ConvertConfig,
    cohort: &PlannedCohort,
    fasta_path: &str,
    timings: &mut StepTimings,
) -> Result<Arc<dyn ReferenceGenome>, Box<dyn Error>> {
    reject_remote_reference(fasta_path)?;
    // The report gets its own backend, derived from the FASTA path rather
    // than from the output: a local reference written once and reused
    // against many remote outputs is the ordinary case. The path is local
    // by construction (`reject_remote_reference` above), so the factory
    // never consults the storage-policy owner here.
    let reference_storage = empiroar_storage::create_storage_backend(fasta_path)
        .map_err(|e| -> Box<dyn Error> { e })?;
    let report_path = config
        .trees
        .reference_report
        .clone()
        .unwrap_or_else(|| report_uri_for(fasta_path));
    timings.time("verify_reference", || -> Result<(), Box<dyn Error>> {
        let report = ReferenceReport::read(&report_path, reference_storage.as_ref())?;
        report.verify_plans(cohort.plan_refs())?;
        Ok(())
    })?;
    let genome = timings.time("open_reference", || {
        FastaReferenceGenome::open(fasta_path).map_err(|e| -> Box<dyn Error> { Box::new(e) })
    })?;
    Ok(Arc::new(genome))
}

fn reject_remote_reference(fasta_path: &str) -> Result<(), Box<dyn Error>> {
    if is_remote(fasta_path) {
        return Err(format!(
            "--reference {fasta_path} is a remote object, but the aligner resolves a base by \
             mmapping the FASTA and cannot read one from an object store; copy it to a local \
             path first"
        )
        .into());
    }
    Ok(())
}

/// Run `f` on a rayon pool of `threads` workers.
///
/// Installed rather than assumed, and load-bearing rather than tidy: the decode
/// budget divides its memory ceiling by the reader count, and the figure it
/// divides by has to be the figure that actually runs. Sizing the budget for four
/// readers while sixteen ran would exceed the ceiling fourfold. The CLI has
/// already sized the global pool to `--threads`, so the common case takes the
/// early return and builds nothing.
///
/// The error crosses the pool boundary as a `String`: `rayon::install` requires a
/// `Send` return and `Box<dyn Error>` is not, while everything on this path
/// reports rather than matches. The two errors a caller *does* match on — the
/// fingerprint mismatch and the policy divergence — are raised before the write
/// starts and never enter the pool.
fn in_pool<T: Send>(
    threads: usize,
    f: impl FnOnce() -> Result<T, String> + Send,
) -> Result<T, Box<dyn Error>> {
    let run = || {
        if threads == rayon::current_num_threads() {
            return f();
        }
        match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
            Ok(pool) => pool.install(f),
            Err(e) => Err(format!(
                "could not build a rayon pool of {threads} thread(s): {e}"
            )),
        }
    };
    run().map_err(|e| -> Box<dyn Error> { e.into() })
}
