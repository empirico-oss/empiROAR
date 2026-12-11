//! Chromosome parquet sink for a variant-filter run.
//!
//! One writer is hot. A chromosome change finalizes the previous part before
//! the next writer is inserted. The writer thread consumes processed rows.

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::sync::Arc;

use arrow::datatypes::Schema;
use parquet::arrow::ArrowWriter;

use super::{
    after_chromosome_finalized, check_cancelled, fail_part_upload_if_armed, ExistingOutputMetadata,
    FilteredDatasetMetadata,
};
use crate::convert_filters::{
    ConvertVariantFilter, FilterCriteria, FilterStats, FilterStatsAccumulator,
};
use empiroar_genotype_io::genotype_call_serialization::serializers::PortableGenotypeSerializer;
use empiroar_genotype_io::genotype_parquet_write::GenotypeShardWriteOptions;
use empiroar_genotype_io::parquet_utils::genotype_source::{
    genotype_batch_to_record_batch, GenotypeBatch,
};
use empiroar_genotype_io::parquet_utils::{
    claim_chromosome, ChromosomeFileMapping, ClaimOwner, OrientedVariantRow,
};
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use empiroar_storage::{StorageBackend, WriteMode};

/// Output of processing a single row in a parallel worker.
pub(super) struct ProcessedRow {
    /// A passing row after at most one remap. `None` when the row was rejected.
    pub(super) row: Option<OrientedVariantRow>,
    pub(super) stats: FilterStats,
}

#[derive(Clone)]
pub(super) struct WritePlan {
    pub(super) existing_metadata: Option<ExistingOutputMetadata>,
    pub(super) skip_chroms: HashSet<String>,
}

impl WritePlan {
    fn should_skip_chrom(&self, chrom: &str) -> bool {
        self.skip_chroms.contains(chrom)
    }
}

pub(super) struct FilterPipeline {
    pub(super) variant_filter: Option<Arc<ConvertVariantFilter>>,
    pub(super) sample_filter:
        Option<Arc<empiroar_genotype_io::genetic_entity_repo::CachedSampleFilter>>,
    /// Single source of truth for provenance; built once when the pipeline is
    /// constructed so `finalize` does not re-read the variant list file or
    /// reconstruct the filter.
    pub(super) criteria: Option<FilterCriteria>,
    /// Id allowlist and region intervals. An allowlist keeps row groups whole
    /// so the parquet `RowFilter` can skip non-matching genotype pages.
    /// Intervals prune row groups by position and are checked on decoded rows.
    pub(super) selection_plan: Option<VariantSelectionPlan>,
}

/// Construction parameters for a `ChromosomeWriter`. The sink owns the layout,
/// schema, and storage; the writer is told what it needs to act and asks for
/// nothing else.
struct WriterParams {
    chrom: String,
    dataset_root: String,
    output_dir: String,
    schema: Arc<Schema>,
    storage: Arc<dyn StorageBackend>,
    layout: GenotypeShardWriteOptions,
    next_file_idx: usize,
}

pub(super) struct ChunkSink {
    writers: HashMap<String, ChromosomeWriter>,
    schema: Arc<Schema>,
    output_path: String,
    layout: GenotypeShardWriteOptions,
    storage: Arc<dyn StorageBackend>,
    write_plan: WritePlan,
    /// Governs the cross-process claim: only `AppendSkipExisting` stakes a
    /// per-chromosome `.claim` marker before writing part files (see
    /// [`claim_chromosome`]). Other modes don't claim (`ErrorIfExists` relies on
    /// pre-existing-file errors, `Overwrite` is single-writer).
    write_mode: WriteMode,
    /// Identity recorded in every `.claim` marker this sink stakes. Resolved
    /// once at construction so all of a run's chromosomes carry the same owner,
    /// which is what lets an interrupted run re-claim its own chromosomes.
    claim_owner: ClaimOwner,
    stats: FilterStatsAccumulator,
    total_written_new: usize,
    skipped_existing: usize,
    /// Mappings from chromosomes already finalized. A chromosome change drops
    /// the writer, so its mappings have to land here before the writer is gone.
    closed_mappings: Vec<ChromosomeFileMapping>,
}

/// Output of `ChunkSink::close`. Contains only produced values; the runner
/// retains ownership of `Arc<dyn StorageBackend>` for the life of `execute()`.
pub(super) struct SinkResult {
    pub(super) mappings: Vec<ChromosomeFileMapping>,
    pub(super) stats: FilterStats,
    pub(super) total_written_new: usize,
    pub(super) skipped_existing: usize,
}

/// Streaming parquet writer for a single chromosome.
///
/// Invariants:
/// - At most one in-flight batch's worth of rows lives in `pending` at any
///   time. Bytes for previously flushed batches live only inside the
///   `ArrowWriter`'s internal compressed column-chunk state for the current
///   part file.
/// - `max_row_group_size` is set to `layout.rows_per_batch` on the underlying
///   `ArrowWriter`, so each `flush_batch` produces exactly one row group.
/// - `writers` holds the open chromosome only. A new chromosome must close
///   and drop the previous writer before the new one is inserted.
struct ChromosomeWriter {
    chrom: String,
    dataset_root: String,
    output_dir: String,
    storage: Arc<dyn StorageBackend>,
    schema: Arc<Schema>,
    layout: GenotypeShardWriteOptions,
    current_writer: Option<ArrowWriter<Vec<u8>>>,
    current_file_min_pos: Option<u32>,
    current_file_max_pos: Option<u32>,
    current_batches_in_file: usize,
    current_file_rows: usize,
    next_file_idx: usize,
    pending: Vec<OrientedVariantRow>,
    file_mappings: Vec<ChromosomeFileMapping>,
}

impl ChromosomeWriter {
    fn new(params: WriterParams) -> Self {
        let WriterParams {
            chrom,
            dataset_root,
            output_dir,
            schema,
            storage,
            layout,
            next_file_idx,
        } = params;
        Self {
            chrom,
            dataset_root,
            output_dir,
            storage,
            schema,
            pending: Vec::with_capacity(layout.rows_per_batch),
            layout,
            current_writer: None,
            current_file_min_pos: None,
            current_file_max_pos: None,
            current_batches_in_file: 0,
            current_file_rows: 0,
            next_file_idx,
            file_mappings: Vec::new(),
        }
    }

    fn push(&mut self, row: OrientedVariantRow) -> Result<(), Box<dyn Error>> {
        self.pending.push(row);
        if self.pending.len() >= self.layout.rows_per_batch {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn flush_batch(&mut self) -> Result<(), Box<dyn Error>> {
        if self.pending.is_empty() {
            return Ok(());
        }

        let mut batch_min_pos = u32::MAX;
        let mut batch_max_pos = 0u32;
        let oriented_rows: Vec<OrientedVariantRow> = self.pending.drain(..).collect();
        for row in &oriented_rows {
            let pos = row.metadata().pos;
            batch_min_pos = batch_min_pos.min(pos);
            batch_max_pos = batch_max_pos.max(pos);
        }

        let serializer = PortableGenotypeSerializer;
        let batch = genotype_batch_to_record_batch(
            &GenotypeBatch::new(oriented_rows),
            &serializer,
            self.schema.clone(),
        )
        .map_err(|e| format!("filtered batch cannot be written: {e}"))?;

        if self.current_writer.is_none() {
            let props = self.layout.writer_properties();
            self.current_writer = Some(ArrowWriter::try_new(
                Vec::new(),
                self.schema.clone(),
                Some(props),
            )?);
        }
        self.current_writer
            .as_mut()
            .expect("writer initialized above")
            .write(&batch)?;

        self.current_file_min_pos = Some(
            self.current_file_min_pos
                .map_or(batch_min_pos, |v| v.min(batch_min_pos)),
        );
        self.current_file_max_pos = Some(
            self.current_file_max_pos
                .map_or(batch_max_pos, |v| v.max(batch_max_pos)),
        );
        self.current_file_rows += batch.num_rows();
        self.current_batches_in_file += 1;

        if self.current_batches_in_file >= self.layout.batches_per_file {
            self.finalize_current_file()?;
        }

        Ok(())
    }

    fn finalize_current_file(&mut self) -> Result<(), Box<dyn Error>> {
        let Some(writer) = self.current_writer.take() else {
            return Ok(());
        };
        let parquet_bytes = writer.into_inner()?;
        // Fail before the bytes land. `file_mappings` still holds earlier
        // parts, and the taken writer is dropped with this error.
        fail_part_upload_if_armed(self.file_mappings.len())?;

        self.storage
            .create_dir_all(&self.output_dir)
            .map_err(|e| format!("Failed to create output dir '{}': {}", self.output_dir, e))?;
        let file_name = format!("part-{}.parquet", self.next_file_idx);
        let output_path = self.storage.join_path(&self.output_dir, &file_name);
        self.storage
            .write_file(&output_path, parquet_bytes)
            .map_err(|e| format!("Failed writing parquet '{}' to storage: {}", output_path, e))?;

        let min_pos = self.current_file_min_pos.take().unwrap_or(0);
        let max_pos = self.current_file_max_pos.take().unwrap_or(min_pos);
        let row_count = std::mem::take(&mut self.current_file_rows);
        self.file_mappings.push(ChromosomeFileMapping {
            chrom: self.chrom.clone(),
            min_pos,
            max_pos,
            file_path: relative_path_in_dataset(&self.dataset_root, &output_path),
            row_count,
        });
        self.current_batches_in_file = 0;
        self.next_file_idx += 1;
        Ok(())
    }

    /// Finish the open part. A failed upload still returns mappings for parts
    /// this writer already finalized. The open writer is dropped so a footer
    /// without a mapping is not left as the next resume's target.
    fn close_keeping_finalized(
        mut self,
    ) -> Result<Vec<ChromosomeFileMapping>, (String, Vec<ChromosomeFileMapping>)> {
        if !self.pending.is_empty() {
            if let Err(error) = self.flush_batch() {
                let mappings = self.discard_open_part();
                return Err((error.to_string(), mappings));
            }
        }
        if self.current_writer.is_some() {
            if let Err(error) = self.finalize_current_file() {
                let mappings = self.discard_open_part();
                return Err((error.to_string(), mappings));
            }
        }
        Ok(self.file_mappings)
    }

    /// Drop rows not yet accepted by the Parquet writer. Return mappings for
    /// parts already finalized so the caller can record them. The open part is
    /// left unfinished: a footer without a mapping is a part an append resume
    /// would overwrite.
    fn discard_open_part(mut self) -> Vec<ChromosomeFileMapping> {
        self.pending.clear();
        self.current_writer.take();
        self.file_mappings
    }
}

fn relative_path_in_dataset(dataset_root: &str, output_path: &str) -> String {
    let trimmed_root = dataset_root.trim_end_matches('/');
    output_path
        .strip_prefix(trimmed_root)
        .unwrap_or(output_path)
        .trim_start_matches('/')
        .to_string()
}

pub(super) fn read_existing_output_metadata(
    storage: &dyn StorageBackend,
    output_path: &str,
) -> Result<Option<ExistingOutputMetadata>, Box<dyn Error>> {
    let metadata_path = storage.join_path(output_path, "metadata.json");
    let exists = storage
        .file_exists(&metadata_path)
        .map_err(|e| format!("Failed to check metadata file '{}': {}", metadata_path, e))?;
    if !exists {
        return Ok(None);
    }

    let bytes = storage
        .read_file(&metadata_path)
        .map_err(|e| format!("Failed to read metadata '{}': {}", metadata_path, e))?;

    let filtered = serde_json::from_slice::<FilteredDatasetMetadata>(&bytes).map_err(|e| {
        format!(
            "Failed to parse metadata '{}' as FilteredDatasetMetadata: {}",
            metadata_path, e
        )
    })?;
    Ok(Some(ExistingOutputMetadata {
        sample_ids: filtered.sample_ids.clone(),
        file_mappings: filtered.file_mappings.clone(),
    }))
}

impl ChunkSink {
    pub(super) fn new(
        output_path: String,
        layout: GenotypeShardWriteOptions,
        storage: Arc<dyn StorageBackend>,
        schema: Arc<Schema>,
        write_plan: WritePlan,
        write_mode: WriteMode,
    ) -> Self {
        Self {
            writers: HashMap::new(),
            schema,
            output_path,
            layout,
            storage,
            write_plan,
            write_mode,
            claim_owner: ClaimOwner::from_env(),
            stats: FilterStatsAccumulator::new(),
            total_written_new: 0,
            skipped_existing: 0,
            closed_mappings: Vec::new(),
        }
    }

    pub(super) fn sink_processed(
        &mut self,
        processed: Vec<ProcessedRow>,
    ) -> Result<(), (String, Vec<ChromosomeFileMapping>)> {
        if let Err(error) = check_cancelled() {
            return Err((error.to_string(), self.harvest_finalized_mappings()));
        }
        for row in processed {
            self.stats.add(&row.stats);
            if let Some(oriented) = row.row {
                let chrom = oriented.metadata().chrom.clone();
                if self.write_plan.should_skip_chrom(&chrom) {
                    // The row already passed QC. Skipping the chromosome must
                    // not drop it from the counters. A no-QC run still counts
                    // the row as seen, matching the pre-skip accumulation.
                    if row.stats.total_input == 0 {
                        self.stats.add(&FilterStats {
                            total_input: 1,
                            passed: 1,
                            ..FilterStats::default()
                        });
                    }
                    self.skipped_existing += 1;
                    continue;
                }
                if let Err(error) = self.ensure_hot_writer(&chrom) {
                    return Err((error.to_string(), self.harvest_finalized_mappings()));
                }
                let writer = self
                    .writers
                    .get_mut(&chrom)
                    .expect("hot writer inserted above");
                if let Err(error) = writer.push(oriented) {
                    return Err((error.to_string(), self.harvest_finalized_mappings()));
                }
                self.total_written_new += 1;
            }
        }
        Ok(())
    }

    /// Mappings for parts already uploaded. Drops the open part so a later
    /// `close_partial` cannot publish a footer that has no mapping.
    fn harvest_finalized_mappings(&mut self) -> Vec<ChromosomeFileMapping> {
        let mut mappings = std::mem::take(&mut self.closed_mappings);
        for writer in self.writers.values_mut() {
            writer.pending.clear();
            writer.current_writer.take();
            mappings.extend(std::mem::take(&mut writer.file_mappings));
        }
        mappings
    }

    /// Keep one chromosome writer. A change finalizes the previous writer's
    /// partial part and drops that buffer before the new writer is inserted.
    /// `plan_blocks` emits a chromosome as one contiguous run, so a closed
    /// chromosome does not return and the next part index stays on the writer
    /// that was dropped. The claim is staked here, before the first part write,
    /// and only for a chromosome this run has not claimed.
    fn ensure_hot_writer(&mut self, chrom: &str) -> Result<(), Box<dyn Error>> {
        if self.writers.contains_key(chrom) {
            return Ok(());
        }
        self.close_other_writers(chrom)?;
        // A chromosome change already finalized the previous part. Stop before
        // staking a claim or opening a writer for the next chromosome.
        check_cancelled()?;
        if self.write_mode == WriteMode::AppendSkipExisting {
            claim_chromosome(
                &self.output_path,
                chrom,
                &self.claim_owner,
                self.storage.as_ref(),
            )
            .map_err(|e| -> Box<dyn Error> { e.to_string().into() })?;
        }
        let output_dir = self
            .storage
            .join_path(&self.output_path, &format!("chrom={chrom}"));
        // A fresh chromosome always starts at part-0; the writer increments
        // from here as its own row budget rolls within this run.
        let writer = ChromosomeWriter::new(WriterParams {
            chrom: chrom.to_string(),
            dataset_root: self.output_path.clone(),
            output_dir,
            schema: self.schema.clone(),
            storage: self.storage.clone(),
            layout: self.layout,
            next_file_idx: 0,
        });
        self.writers.insert(chrom.to_string(), writer);
        Ok(())
    }

    fn close_other_writers(&mut self, keep: &str) -> Result<(), Box<dyn Error>> {
        let stale: Vec<String> = self
            .writers
            .keys()
            .filter(|chrom| chrom.as_str() != keep)
            .cloned()
            .collect();
        for chrom in stale {
            if let Some(writer) = self.writers.remove(&chrom) {
                match writer.close_keeping_finalized() {
                    Ok(mappings) => self.closed_mappings.extend(mappings),
                    Err((message, mappings)) => {
                        // The previous chromosome's earlier parts are durable.
                        // Keep them so the caller records them before the error
                        // returns, then stop before opening the next writer.
                        self.closed_mappings.extend(mappings);
                        return Err(message.into());
                    }
                }
                after_chromosome_finalized();
            }
        }
        Ok(())
    }

    /// Close every writer. On failure, return mappings for parts already
    /// uploaded, including a previous chromosome and earlier parts of the
    /// writer that failed. The open part of the failing writer is dropped.
    pub(super) fn close_keeping_finalized(
        self,
    ) -> Result<SinkResult, (String, Vec<ChromosomeFileMapping>)> {
        let Self {
            writers,
            stats,
            total_written_new,
            skipped_existing,
            closed_mappings,
            ..
        } = self;
        let mut mappings = closed_mappings;
        for (_, writer) in writers {
            match writer.close_keeping_finalized() {
                Ok(writer_mappings) => mappings.extend(writer_mappings),
                Err((message, writer_mappings)) => {
                    mappings.extend(writer_mappings);
                    return Err((message, mappings));
                }
            }
        }
        Ok(SinkResult {
            mappings,
            stats: stats.get(),
            total_written_new,
            skipped_existing,
        })
    }

    /// Record parts already finalized, including a chromosome closed by a later
    /// chromosome's first row. Drop the open part. The returned mappings are
    /// written to `metadata.json` before the run returns its error, so append
    /// resume skips those chromosomes.
    fn close_partial(self) -> Result<SinkResult, Box<dyn Error>> {
        let Self {
            writers,
            stats,
            total_written_new,
            skipped_existing,
            closed_mappings,
            ..
        } = self;
        let mut mappings = closed_mappings;
        for (_, writer) in writers {
            mappings.extend(writer.discard_open_part());
        }
        Ok(SinkResult {
            mappings,
            stats: stats.get(),
            total_written_new,
            skipped_existing,
        })
    }
}

/// Writer-thread stop. `finalized_mappings` are parts already closed, including
/// a chromosome dropped when the next chromosome opened. The open part is absent.
pub(super) struct WriterStop {
    pub(super) message: String,
    pub(super) finalized_mappings: Vec<ChromosomeFileMapping>,
}

pub(super) fn writer_stop(message: String, sink: ChunkSink) -> WriterStop {
    match sink.close_partial() {
        Ok(partial) => WriterStop {
            message,
            finalized_mappings: partial.mappings,
        },
        Err(close_err) => WriterStop {
            message: format!("{message}; partial close failed: {close_err}"),
            finalized_mappings: Vec::new(),
        },
    }
}
