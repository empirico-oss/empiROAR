//! The per-chromosome write fan-out shared by every sharded ingest path.
//!
//! # Why this is one function rather than one per format
//!
//! What happens between "a source that can answer `next_batch`" and "a committed
//! set of part files" has nothing to do with the input format: plan every
//! chromosome against whatever is already on disk, then claim, skip the chunks a
//! resumed run has already done, and fan out across chromosomes with rayon.
//! Every line of it is about append semantics and concurrency.
//!
//! Written once per format, those semantics drift. The failure is quiet and
//! specific: one path forgets the `.claim` marker and two concurrent processes
//! write the same chromosome, or one forgets the skip check and a resumed run
//! duplicates rows it already has. Neither raises an error, and neither is
//! visible until someone counts rows in the output.

use std::error::Error;
use std::time::Instant;

use empiroar_genotype_io::genotype_parquet_write::GenotypeShardWriteOptions;
use empiroar_genotype_io::parquet_utils::{
    backup_metadata_with_storage, claim_chromosome,
    write_chrom_partitions_with_mappings_with_storage, ChromosomeFileMapping, ClaimOwner,
    ParquetDatasetMetadata, VariantSource,
};
use empiroar_storage::{StorageBackend, WriteMode};
use log::info;
use rayon::prelude::*;

use crate::run::ConvertConfig;
use empiroar_genotype_io::parquet_utils::chromosome_write_plan::{
    plan_chromosome_writes, ChromWritePlan, ChunkWriteAction, ReplacedChromosomes,
};

/// What one chromosome's Hive partition received.
///
/// Reported per chromosome rather than only in aggregate because the write is the
/// one phase whose cost is unevenly distributed — a 22-chromosome run spends most
/// of its tail on chr1 — and an ingest that reports what it did (the trees path
/// does, as a library call) has no other way to see it. The position span is not
/// repeated here: it is already in `file_mappings`, keyed by chromosome.
///
/// Only the trees ingest reads it, and that ingest is behind a feature; the
/// fan-out records it either way rather than growing a `cfg` of its own.
#[cfg_attr(not(feature = "trees"), allow(dead_code))]
pub(crate) struct ChromWriteFacts {
    pub chrom: String,
    pub rows_written: usize,
    pub files_written: usize,
    /// Wall clock for this chromosome alone. Chromosomes overlap, so these do not
    /// sum to [`ShardedWriteSummary::elapsed_seconds`].
    pub seconds: f64,
}

/// What one ingest produced across every chromosome it owned.
#[cfg_attr(not(feature = "trees"), allow(dead_code))]
pub(crate) struct ShardedWriteSummary {
    pub rows_written: usize,
    pub file_mappings: Vec<ChromosomeFileMapping>,
    /// One entry per chromosome, in the order they were requested.
    pub per_chrom: Vec<ChromWriteFacts>,
    /// Wall clock for the whole fan-out.
    pub elapsed_seconds: f64,
    /// Chromosomes an overwrite wrote beside their old parts; hand to
    /// [`commit_replacing`](empiroar_genotype_io::parquet_utils::chromosome_write_plan::commit_replacing).
    pub replaced: ReplacedChromosomes,
}

/// Every chromosome's write plan, made before anything is written.
///
/// Planning inside the write fan-out would interleave a refusal with writes:
/// by the time one chromosome refused, others would already have parts on disk
/// that no catalog references. Every path that writes a roar dataset plans
/// here first and writes only once every plan is made.
pub(crate) struct PlannedWrites<'a> {
    chromosomes: &'a [String],
    plans: Vec<ChromWritePlan>,
    /// Who the run stakes claims as under `append-skip-existing`. Planning
    /// reads the claims it will meet as this owner, so a chromosome the run
    /// itself started is resumed and another writer's is refused before any
    /// claim is staked; `None` for every other mode, which does not claim.
    claim_owner: Option<ClaimOwner>,
}

impl<'a> PlannedWrites<'a> {
    /// Plan each of `chromosomes` against `chunk_ranges[i]`, its position
    /// spans. One directory listing per chromosome, and the first refusal is
    /// returned before any byte is written.
    pub(crate) fn plan(
        config: &ConvertConfig,
        chromosomes: &'a [String],
        chunk_ranges: &[Vec<(u32, u32)>],
        existing_metadata: Option<&ParquetDatasetMetadata>,
        output_storage: &dyn StorageBackend,
    ) -> Result<Self, Box<dyn Error>> {
        // One owner for the whole run: a resumed run must recognise every
        // claim it staked, not some of them.
        let claim_owner =
            (config.write_mode == WriteMode::AppendSkipExisting).then(ClaimOwner::from_env);
        let plans = chromosomes
            .par_iter()
            .zip(chunk_ranges.par_iter())
            .map(|(chrom, ranges)| {
                plan_chromosome_writes(
                    &config.output_path,
                    chrom,
                    config.write_mode,
                    existing_metadata,
                    ranges,
                    claim_owner.as_ref(),
                    output_storage,
                )
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| -> Box<dyn Error> { e })?;
        Ok(Self {
            chromosomes,
            plans,
            claim_owner,
        })
    }

    /// The run's first writes: claim every chromosome under
    /// `append-skip-existing` and clear the uncommitted parts of an
    /// interrupted attempt of its own, then back up `metadata.json` when
    /// asked.
    ///
    /// Returns the chromosomes an overwrite is replacing, for
    /// [`commit_replacing`](empiroar_genotype_io::parquet_utils::chromosome_write_plan::commit_replacing).
    pub(crate) fn begin(
        &self,
        config: &ConvertConfig,
        existing_metadata: Option<&ParquetDatasetMetadata>,
        output_storage: &dyn StorageBackend,
    ) -> Result<ReplacedChromosomes, Box<dyn Error>> {
        if let Some(owner) = &self.claim_owner {
            // Claim every chromosome before clearing any: a refusal here
            // leaves earlier attempts' parts as they were.
            self.chromosomes
                .par_iter()
                .try_for_each(|chrom| {
                    claim_chromosome(&config.output_path, chrom, owner, output_storage)
                })
                .map_err(|e| -> Box<dyn Error> { e })?;
            self.chromosomes
                .par_iter()
                .zip(self.plans.par_iter())
                .try_for_each(|(chrom, plan)| {
                    plan.clear_uncommitted_parts(&config.output_path, chrom, output_storage)
                })
                .map_err(|e| -> Box<dyn Error> { e })?;
        }
        if config.backup_metadata && existing_metadata.is_some() {
            backup_metadata_with_storage(&config.output_path, output_storage)?;
        }
        let replaced = ReplacedChromosomes::default();
        for (chrom, plan) in self.chromosomes.iter().zip(&self.plans) {
            replaced.record(plan, chrom);
        }
        Ok(replaced)
    }

    /// Each chromosome with its plan, in the order they were planned.
    pub(crate) fn par_iter(
        &self,
    ) -> impl IndexedParallelIterator<Item = (&'a String, &ChromWritePlan)> + '_ {
        self.chromosomes.par_iter().zip(self.plans.par_iter())
    }
}

/// Write every chromosome in `chromosomes` from one shared source.
///
/// `pos_span` reports the cohort-wide inclusive position span for a chromosome,
/// which the write planner needs to decide whether this run's rows overlap
/// partitions already on disk. It is a closure rather than a trait method
/// because it is the *only* thing the fan-out needs from the plan, and a trait
/// for one function would be a seam with nothing behind it.
///
/// `options` is passed rather than read off `config` because the batch width is
/// not always the caller's to choose: `empiroar-trees` sizes its decode window
/// from a memory budget and *rejects* a wider one, so the trees path substitutes
/// the budget's figure for `--rows-per-batch`. Every other path passes
/// `config.shard_write_options()`.
///
/// One source serves every chromosome: `GenotypeBatchSource` is `Sync` random
/// access, so reopening the cohort per chromosome would re-pay the planning cost
/// for nothing.
pub(crate) fn write_chromosomes<F>(
    config: &ConvertConfig,
    chromosomes: &[String],
    source: &dyn VariantSource,
    pos_span: F,
    existing_metadata: Option<&ParquetDatasetMetadata>,
    options: &GenotypeShardWriteOptions,
    output_storage: &dyn StorageBackend,
) -> Result<ShardedWriteSummary, Box<dyn Error>>
where
    F: Fn(&str) -> Option<(u32, u32)>,
{
    let schema = empiroar_genotype_io::parquet_utils::make_genotypes_schema();
    let started = Instant::now();
    // One chunk per chromosome, not one per shard: the shards of a chromosome
    // are written through a single source in a single call, so there is no
    // smaller unit the planner could skip.
    let chunk_ranges: Vec<Vec<(u32, u32)>> = chromosomes
        .iter()
        .map(|chrom| pos_span(chrom).into_iter().collect())
        .collect();
    let planned = PlannedWrites::plan(
        config,
        chromosomes,
        &chunk_ranges,
        existing_metadata,
        output_storage,
    )?;
    let replaced = planned.begin(config, existing_metadata, output_storage)?;

    let per_chrom: Vec<(ChromWriteFacts, Vec<ChromosomeFileMapping>)> =
        empiroar_runtime::span_block!("convert.process_chromosomes", {
            #[cfg_attr(not(feature = "otel"), allow(clippy::let_unit_value))]
            let otel_cx = empiroar_runtime::otel_capture_context!();
            planned
                .par_iter()
                .map(|(chrom, write_plan)| {
                    empiroar_runtime::otel_attach_context!(otel_cx);
                    let chrom_started = Instant::now();
                    let facts = |rows_written, files_written| ChromWriteFacts {
                        chrom: chrom.clone(),
                        rows_written,
                        files_written,
                        seconds: chrom_started.elapsed().as_secs_f64(),
                    };

                    if write_plan
                        .chunk_actions
                        .first()
                        .is_some_and(|action| matches!(action, ChunkWriteAction::SkipExisting))
                    {
                        info!("chrom={chrom} already present in the output; skipping");
                        return Ok((facts(0, 0), Vec::new()));
                    }

                    let summary = write_chrom_partitions_with_mappings_with_storage(
                        &config.output_path,
                        chrom.as_str(),
                        write_plan.start_file_index,
                        schema.clone(),
                        source,
                        options,
                        output_storage,
                    )?;
                    Ok::<_, Box<dyn Error + Send + Sync>>((
                        facts(summary.rows_written, summary.files_written),
                        summary.file_mappings,
                    ))
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| -> Box<dyn Error> { e })?
        });

    Ok(ShardedWriteSummary {
        rows_written: per_chrom.iter().map(|(facts, _)| facts.rows_written).sum(),
        file_mappings: per_chrom
            .iter()
            .flat_map(|(_, mappings)| mappings.iter().cloned())
            .collect(),
        per_chrom: per_chrom.into_iter().map(|(facts, _)| facts).collect(),
        elapsed_seconds: started.elapsed().as_secs_f64(),
        replaced,
    })
}
