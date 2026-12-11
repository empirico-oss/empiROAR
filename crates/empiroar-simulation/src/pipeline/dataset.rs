//! Driving the rewrite's write stack over every chromosome, and committing once.
//!
//! One operation reaches this: [`super::missingness`]. The tree-sequence ingest
//! goes through `empiroar-convert`'s own `--from trees` fan-out along with every
//! other format.
//!
//! What is left is a chromosome loop and a metadata commit that duplicate
//! roughly what `empiroar_convert::sharded_write` does. That duplication is
//! deliberate and its reason is in [`crate::align`]: a mask is destructive and
//! its input is an ordinary `.roar` dataset, so it must not become a `convert`
//! flag. The cost of keeping it unavailable from `convert` is this file.
//!
//! [`DatasetWriteStack`] stays as the seam between the loop and the stack even
//! with one implementor, because it is what keeps the loop from reaching into
//! [`crate::align::WriteStack`]'s internals and is how the loop is tested
//! without a parquet writer.
//!
//! # Why one commit and not one per chromosome
//!
//! `commit_metadata_incremental_cas` is a compare-and-swap over the whole
//! `metadata.json`. Called once per chromosome it would work — it is idempotent and
//! retries — but every call re-reads and rewrites the entire mapping list, so an
//! N-chromosome run performs N CAS rounds against a document that grows with each
//! one, and a run that fails halfway leaves a committed dataset that claims to be
//! complete. Accumulating the mappings and committing once means the dataset
//! becomes visible only when every chromosome has been written.
//!
//! # Why chromosomes are written in parallel
//!
//! `write_chrom_partitions_with_mappings_with_storage` already parallelises the
//! part files *within* a chromosome over the global rayon pool, and documents that
//! this composes with a caller's per-chromosome `par_iter` without
//! oversubscription: the pool bounds total concurrency to its thread count either
//! way. So the outer `par_iter` here costs nothing in peak memory or thread count
//! and is what keeps a 22-chromosome run from serialising on its smallest
//! chromosomes at the tail. `empiroar-convert`'s VCF ingest drives the same writer
//! the same way.

use serde::{Deserialize, Serialize};

use empiroar_genotype_io::genotype_parquet_write::GenotypeShardWriteOptions;
use empiroar_genotype_io::parquet_utils::{
    commit_metadata_incremental_cas, ChromPartitionWriteResult, ChromosomeFileMapping,
    DatasetCodingMetadata, MetadataContribution,
};
use empiroar_storage::{apply_write_mode, StorageBackend, WriteMode};
use rayon::prelude::*;

use crate::align::WriteStack;
use crate::error::{Result, SimulationError};
use empiroar_trees::StepTimings;

/// Rows per batch when the caller names none.
pub const DEFAULT_ROWS_PER_BATCH: usize = 10_000;

/// Batches per part file when the caller names none.
pub const DEFAULT_BATCHES_PER_FILE: usize = 10;

/// Knobs that shape the written files rather than the data in them.
///
/// Every field is `Option` and every default is documented on the accessor that
/// resolves it, so a config deserialised from a partial JSON object gets the
/// documented behaviour rather than a zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WriteTuning {
    /// Worker threads. Defaults to [`rayon::current_num_threads`].
    ///
    /// Honoured by installing a rayon pool of this size around the write, so that
    /// the figure the batch budget divides by is the figure that actually runs.
    /// Setting this without installing a pool would size the budget for four
    /// readers while sixteen ran, and the memory ceiling would be exceeded
    /// fourfold.
    pub threads: Option<usize>,
    /// Rows per record batch, which is also the read window handed to the source.
    pub rows_per_batch: Option<usize>,
    /// Record batches per `part-<N>.parquet`.
    pub batches_per_file: Option<usize>,
}

impl WriteTuning {
    /// The parallelism to run at, and the reader count the batch budget divides by.
    pub fn resolved_threads(&self) -> usize {
        self.threads
            .filter(|t| *t > 0)
            .unwrap_or_else(rayon::current_num_threads)
            .max(1)
    }

    pub fn resolved_batches_per_file(&self) -> usize {
        self.batches_per_file
            .filter(|b| *b > 0)
            .unwrap_or(DEFAULT_BATCHES_PER_FILE)
    }

    pub fn resolved_rows_per_batch(&self) -> usize {
        self.rows_per_batch
            .filter(|r| *r > 0)
            .unwrap_or(DEFAULT_ROWS_PER_BATCH)
    }

    /// Shard options for a source that will serve any window.
    ///
    /// Which a ROAR reader will: the width is a read-ahead preference here, not a
    /// requirement of the source. `empiroar-convert`'s trees ingest is the caller
    /// with the opposite constraint, and it does not come through this type.
    pub fn shard_options(&self) -> GenotypeShardWriteOptions {
        GenotypeShardWriteOptions {
            rows_per_batch: self.resolved_rows_per_batch().max(1),
            batches_per_file: self.resolved_batches_per_file(),
            ..Default::default()
        }
    }

    /// Run `f` on a pool of [`WriteTuning::resolved_threads`] threads.
    ///
    /// Installed rather than assumed: inside `install` both this module's
    /// per-chromosome `par_iter` and the writer's intra-chromosome one use that
    /// pool, and `rayon::current_num_threads` reports its size — so the budget, the
    /// concurrency and the peak memory all refer to one number.
    ///
    /// A pool that cannot be built is a configuration failure, not something to
    /// paper over by running on the global pool: the caller asked for a bounded
    /// thread count and would silently get a different one.
    pub fn install<T>(&self, f: impl FnOnce() -> Result<T> + Send) -> Result<T>
    where
        T: Send,
    {
        let threads = self.resolved_threads();
        if threads == rayon::current_num_threads() {
            return f();
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| SimulationError::Config {
                detail: format!("could not build a rayon pool of {threads} thread(s): {e}"),
            })?;
        pool.install(f)
    }
}

/// What [`write_dataset`] needs of a composed stack.
///
/// Deliberately the subset of [`WriteStack`]'s surface that the chromosome loop
/// uses, and nothing about how the stack was built: the difference between one
/// stack and another is entirely in [`DatasetWriteStack::coding`], which each one
/// derives from what it actually composed rather than from an argument. `Sync`
/// because the loop shares one stack across chromosome workers.
pub trait DatasetWriteStack: Sync {
    /// The coding contract the stack implements, for `metadata.json`.
    fn coding(&self) -> DatasetCodingMetadata;
    /// Sample ids in bitmap-index order.
    fn sample_ids(&self) -> Vec<String>;
    /// Chromosomes with rows to write, in write order.
    fn chromosomes(&self) -> Vec<String>;
    fn variants_per_chrom(&self, chrom: &str) -> usize;
    /// Write one chromosome's part files starting at `start_file_index`.
    fn write_chrom(
        &self,
        base_path: &str,
        chrom: &str,
        start_file_index: usize,
        options: &GenotypeShardWriteOptions,
        storage: &dyn StorageBackend,
    ) -> Result<ChromPartitionWriteResult>;
}

impl DatasetWriteStack for WriteStack {
    fn coding(&self) -> DatasetCodingMetadata {
        WriteStack::coding(self)
    }

    fn sample_ids(&self) -> Vec<String> {
        WriteStack::sample_ids(self)
    }

    fn chromosomes(&self) -> Vec<String> {
        WriteStack::chromosomes(self)
    }

    fn variants_per_chrom(&self, chrom: &str) -> usize {
        WriteStack::variants_per_chrom(self, chrom)
    }

    fn write_chrom(
        &self,
        base_path: &str,
        chrom: &str,
        start_file_index: usize,
        options: &GenotypeShardWriteOptions,
        storage: &dyn StorageBackend,
    ) -> Result<ChromPartitionWriteResult> {
        WriteStack::write_chrom(self, base_path, chrom, start_file_index, options, storage)
    }
}

/// What one chromosome's Hive partition ended up holding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChromWriteSummary {
    pub chrom: String,
    /// Rows the source actually produced, which is fewer than the plan's row count
    /// when an unaligned-variant policy of `drop` removed rows.
    pub rows_written: u64,
    /// `part-<N>.parquet` files under `chrom=<chrom>/`.
    pub files_written: usize,
    /// Lowest position written, or `None` for a partition with no rows.
    pub min_pos: Option<u32>,
    pub max_pos: Option<u32>,
    /// Wall-clock seconds for this chromosome alone. Chromosomes overlap, so these
    /// do not sum to the phase's elapsed time.
    pub seconds: f64,
}

/// What a whole dataset write ended up holding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetWriteOutcome {
    pub output_path: String,
    pub sample_count: usize,
    /// One entry per chromosome that had rows to write, in write order.
    pub chroms: Vec<ChromWriteSummary>,
    pub rows_written: u64,
    pub files_written: usize,
    pub reference_used: bool,
    pub minor_allele_encoded: bool,
}

/// Where a dataset goes and how it is described.
pub struct DatasetWrite<'a> {
    pub output_path: &'a str,
    pub description: &'a str,
    pub options: GenotypeShardWriteOptions,
}

/// Write every chromosome of `stack` into `write.output_path` and commit once.
///
/// The output is always overwritten. Append modes are not offered because a plan
/// describes a whole cohort: half a cohort appended to another run's half is a
/// dataset whose bitmaps index two different sample orders, and there is no
/// partial state this crate produces that is worth resuming.
///
/// `start_file_index` is `0` for every chromosome. Part files live under
/// `chrom=<chrom>/`, so their indices are namespaced per chromosome and two
/// chromosomes both starting at `0` cannot collide — which is what makes the
/// per-chromosome fan-out safe, and is the same choice
/// `plan_chromosome_writes` makes for a chromosome that has no parts yet.
pub fn write_dataset(
    stack: &dyn DatasetWriteStack,
    write: &DatasetWrite<'_>,
    storage: &dyn StorageBackend,
    timings: &mut StepTimings,
) -> Result<DatasetWriteOutcome> {
    let sample_ids = stack.sample_ids();
    if sample_ids.is_empty() {
        return Err(SimulationError::Config {
            detail: format!(
                "the source for {} reports no samples; every genotype bitmap would be empty \
                 and the dataset would be written with a zero exit code",
                write.output_path
            ),
        });
    }

    // Only chromosomes with rows. A chromosome the plan covers but that holds no
    // site produces no partition, and asking the writer for one would create an
    // empty `chrom=<x>/` directory that a reader would then have to tolerate.
    let chroms: Vec<String> = stack
        .chromosomes()
        .into_iter()
        .filter(|chrom| stack.variants_per_chrom(chrom) > 0)
        .collect();
    if chroms.is_empty() {
        return Err(SimulationError::Config {
            detail: format!(
                "no chromosome has any row to write to {}; the writer would commit an empty \
                 dataset and exit successfully",
                write.output_path
            ),
        });
    }

    timings.time("prepare_output", || {
        apply_write_mode(storage, write.output_path, WriteMode::Overwrite).map_err(|e| {
            SimulationError::Io(std::io::Error::other(format!(
                "could not prepare {} for writing: {e}",
                write.output_path
            )))
        })
    })?;

    type ChromOutput = (ChromWriteSummary, Vec<ChromosomeFileMapping>);
    let written: Vec<ChromOutput> = timings.time("write_chroms", || {
        chroms
            .par_iter()
            .map(|chrom| {
                let started = std::time::Instant::now();
                let result =
                    stack.write_chrom(write.output_path, chrom, 0, &write.options, storage)?;
                let seconds = started.elapsed().as_secs_f64();
                let summary = ChromWriteSummary {
                    chrom: chrom.clone(),
                    rows_written: result.rows_written as u64,
                    files_written: result.files_written,
                    min_pos: result.file_mappings.iter().map(|m| m.min_pos).min(),
                    max_pos: result.file_mappings.iter().map(|m| m.max_pos).max(),
                    seconds,
                };
                Ok((summary, result.file_mappings))
            })
            .collect::<Result<Vec<ChromOutput>>>()
    })?;

    // Per-chromosome numbers recorded after the join so they survive the parallel
    // fan-out; `write_chroms` above is the phase's real elapsed time.
    for (summary, _) in &written {
        timings.record(
            format!("write_chrom.{}", summary.chrom),
            std::time::Duration::from_secs_f64(summary.seconds),
        );
    }

    let coding = stack.coding();
    let rows_written = written.iter().map(|(s, _)| s.rows_written).sum();
    let files_written = written.iter().map(|(s, _)| s.files_written).sum();
    let summaries: Vec<ChromWriteSummary> = written.iter().map(|(s, _)| s.clone()).collect();
    let mappings: Vec<ChromosomeFileMapping> = written
        .into_iter()
        .flat_map(|(_, mappings)| mappings)
        .collect();

    timings.time("commit_metadata", || -> Result<()> {
        commit_metadata_incremental_cas(
            write.output_path,
            MetadataContribution {
                sample_ids: sample_ids.clone(),
                description: write.description.to_owned(),
                new_file_mappings: mappings,
                duration_seconds: None,
                resource_profile: None,
                coding,
            },
            WriteMode::Overwrite,
            storage,
        )?;
        Ok(())
    })?;

    Ok(DatasetWriteOutcome {
        output_path: write.output_path.to_owned(),
        sample_count: sample_ids.len(),
        chroms: summaries,
        rows_written,
        files_written,
        reference_used: coding.reference_used,
        minor_allele_encoded: coding.minor_allele_encoded,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tuning_defaults_are_the_documented_ones() {
        let tuning = WriteTuning::default();
        let options = tuning.shard_options();
        assert_eq!(options.rows_per_batch, DEFAULT_ROWS_PER_BATCH);
        assert_eq!(options.batches_per_file, DEFAULT_BATCHES_PER_FILE);
        assert_eq!(tuning.resolved_threads(), rayon::current_num_threads());
    }

    #[test]
    fn a_named_batch_width_is_honoured() {
        let tuning = WriteTuning {
            rows_per_batch: Some(4096),
            ..Default::default()
        };
        assert_eq!(tuning.shard_options().rows_per_batch, 4096);
    }

    /// Zero is a value a JSON caller can send and a value that would make the
    /// writer divide by it, so it must resolve to the default rather than through.
    #[test]
    fn zero_valued_tuning_falls_back_to_the_defaults() {
        let tuning = WriteTuning {
            threads: Some(0),
            rows_per_batch: Some(0),
            batches_per_file: Some(0),
        };
        assert!(tuning.resolved_threads() >= 1);
        assert_eq!(
            tuning.shard_options().rows_per_batch,
            DEFAULT_ROWS_PER_BATCH
        );
        assert_eq!(
            tuning.shard_options().batches_per_file,
            DEFAULT_BATCHES_PER_FILE
        );
    }

    #[test]
    fn install_runs_on_a_pool_of_the_requested_size() {
        let tuning = WriteTuning {
            threads: Some(3),
            ..Default::default()
        };
        let observed = tuning
            .install(|| Ok(rayon::current_num_threads()))
            .expect("pool");
        assert_eq!(observed, 3);
    }

    #[test]
    fn tuning_deserialises_from_a_partial_object() {
        let tuning: WriteTuning = serde_json::from_str(r#"{"threads":2}"#).expect("deserialise");
        assert_eq!(tuning.threads, Some(2));
        assert_eq!(tuning.rows_per_batch, None);
    }
}
