//! Row-count-bounded, Hive-partitioned streaming parquet output.
//!
//! [`ParallelParquetSink`](crate::ParallelParquetSink) writes one flat file for
//! an unbounded stream of batches. This module is its partitioned, size-bounded
//! sibling: it splits a stream into `<column>=<value>/part-NNNN.parquet` shards,
//! rolling a fresh part file every `shard_rows` rows within each partition.
//!
//! The motivating case is an engine whose per-partition output is unbounded
//! (e.g. an all-by-all LD window report, quadratic in window density): a single
//! flat file is awkward to store and to read incrementally, and one file per
//! partition can still be arbitrarily large. Capping rows per file keeps every
//! shard bounded regardless of how much a partition emits.
//!
//! # What this is *not*
//!
//! - Not the "one `data.parquet` per partition via staging + compaction" model
//!   (`empiroar-results`): that deliberately produces exactly one file per
//!   partition. This produces *many* row-bounded files per partition.
//! - Not [`write_parquet_table`](crate::write_parquet_table): that materializes
//!   a whole table in memory per file. This streams batches of unknown total
//!   length, so it never buffers more than the current batch.
//!
//! # Reuse
//!
//! Path segments come from
//! [`empiroar_storage::partition_encoding::build_partition_segment`] (validates
//! the value, never silently escapes it); part-file naming follows the shared
//! [`empiroar_storage::part_files`] `part-<index>.parquet` convention; writer
//! properties come from [`ParquetWriteOptions`]. The only logic original to this
//! module is rolling an [`ArrowWriter`] once a row threshold is crossed.
//!
//! # Concurrency
//!
//! Appends within one [`RollingShardWriter`] are serial by construction. Writers
//! share an acceptance read/write gate: writes and creation hold shared access,
//! while cancellation takes exclusive access and waits for active work.

use std::io;
use std::sync::{Arc, RwLock};

use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use empiroar_storage::output_spool::OutputSpool;
use empiroar_storage::part_files::PART_FILE_PREFIX;
use empiroar_storage::partition_encoding::build_partition_segment;
use empiroar_storage::{apply_write_mode, StorageBackend, WriteMode, WriteModeAction};
use parquet::arrow::arrow_writer::ArrowWriter;

use crate::options::ParquetWriteOptions;
use crate::parallel_sink::CancellationClose;

/// Zero-padding width for `part-NNNN.parquet` file names. Four digits keep the
/// common case (well under 10k shards per partition) lexically sortable; the
/// index is never truncated, so a partition that needs more shards still gets
/// correctly-numbered (just wider) names that
/// [`empiroar_storage::part_files::parse_part_index`] accepts.
const PART_INDEX_PAD: usize = 4;

/// A single-partition sink rooted at `<root>/<column>=<value>/`, handing out one
/// [`RollingShardWriter`] per distinct partition value.
///
/// The partition *column* is fixed for the sink; each value produces its own
/// directory. Because the value is encoded as a Hive path segment (a
/// directory), the in-file schema is unchanged — no partition column is added to
/// the row body.
pub struct PartitionedShardSink {
    root: String,
    storage: Arc<dyn StorageBackend>,
    column: String,
    schema: Arc<Schema>,
    options: ParquetWriteOptions,
    shard_rows: u64,
    write_mode: WriteMode,
    acceptance: Arc<RwLock<Acceptance>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Acceptance {
    Accepting,
    Stopped,
}

impl PartitionedShardSink {
    /// Create a sink writing `<root>/<column>=<value>/part-NNNN.parquet` shards.
    ///
    /// `shard_rows` is the per-file row cap and must be `> 0`. `root` is a local
    /// path or an object-store URI. Local parent directories are created when
    /// the first part file is opened; remote prefixes are implicit.
    ///
    /// # Errors
    ///
    /// Returns [`io::ErrorKind::InvalidInput`] if `shard_rows` is `0` (a zero
    /// cap has no well-defined rolling behavior).
    pub fn create(
        root: &str,
        storage: Arc<dyn StorageBackend>,
        column: &str,
        schema: Arc<Schema>,
        options: ParquetWriteOptions,
        shard_rows: u64,
    ) -> io::Result<Self> {
        Self::create_with_mode(
            root,
            storage,
            column,
            schema,
            options,
            shard_rows,
            WriteMode::ErrorIfExists,
        )
    }

    /// Create a sink that applies `write_mode` to each `column=value` directory
    /// before a writer is returned.
    ///
    /// [`WriteMode::AppendSkipExisting`] against a directory that already holds
    /// parquet returns [`io::ErrorKind::AlreadyExists`] and opens no writer, so
    /// the caller can leave that chromosome unread. [`WriteMode::Overwrite`]
    /// clears the directory first. A fresh directory always starts its shards
    /// at `part-00000000.parquet`; numbered parts beyond the first come only
    /// from this sink's own row-count rolling, never from a previous run.
    pub fn create_with_mode(
        root: &str,
        storage: Arc<dyn StorageBackend>,
        column: &str,
        schema: Arc<Schema>,
        options: ParquetWriteOptions,
        shard_rows: u64,
        write_mode: WriteMode,
    ) -> io::Result<Self> {
        if shard_rows == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "partitioned shard sink requires shard_rows > 0",
            ));
        }
        Ok(Self {
            root: root.to_string(),
            storage,
            column: column.to_string(),
            schema,
            options,
            shard_rows,
            write_mode,
            acceptance: Arc::new(RwLock::new(Acceptance::Accepting)),
        })
    }

    /// Open a rolling shard writer for one partition `value` under
    /// `<root>/<column>=<value>/`.
    ///
    /// The value is validated by
    /// [`build_partition_segment`]; an out-of-charset value is rejected with
    /// [`io::ErrorKind::InvalidInput`] rather than silently escaped into a path.
    ///
    /// # Errors
    ///
    /// Returns an error if `value` is not a legal partition value or the
    /// partition directory cannot be created.
    pub fn partition_writer(&self, value: &str) -> io::Result<RollingShardWriter> {
        let acceptance = self
            .acceptance
            .read()
            .map_err(|e| io::Error::other(format!("acceptance gate poisoned: {e}")))?;
        if *acceptance == Acceptance::Stopped {
            return Err(cancelled_write_error());
        }
        let segment = build_partition_segment(&self.column, value).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "invalid partition value '{value}' for column '{}': {e}",
                    self.column
                ),
            )
        })?;
        let dir = self.storage.join_path(&self.root, &segment);
        match apply_write_mode(self.storage.as_ref(), &dir, self.write_mode)
            .map_err(|e| io::Error::other(format!("write-mode preflight for {dir}: {e}")))?
        {
            WriteModeAction::Skip => {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!("partition already exists (append-skip-existing): {dir}"),
                ));
            }
            WriteModeAction::Proceed => {}
        }
        let writer = RollingShardWriter::with_accepting(
            dir,
            Arc::clone(&self.storage),
            Arc::clone(&self.schema),
            self.options.clone(),
            self.shard_rows,
            Arc::clone(&self.acceptance),
            0,
        );
        drop(acceptance);
        Ok(writer)
    }

    /// Prevent new partition writers and stop existing writers at their next
    /// batch or shard boundary.
    pub fn stop_accepting(&self) -> io::Result<()> {
        *self
            .acceptance
            .write()
            .map_err(|e| io::Error::other(format!("acceptance gate poisoned: {e}")))? =
            Acceptance::Stopped;
        Ok(())
    }
}

/// A row-count-bounded rolling writer over a single directory.
///
/// Rows are appended into the current shard until it reaches `shard_rows`, at
/// which point the current shard is closed and the next `part-<index>.parquet`
/// is opened. A batch larger than the remaining shard capacity is sliced at the
/// boundary (via [`RecordBatch::slice`], a zero-copy view), so `shard_rows` is a
/// real per-file cap rather than a soft target — even a single oversized batch
/// is split across as many shards as it needs.
///
/// This type is directory-agnostic: it can be used directly for a flat sharded
/// directory, or obtained per partition from [`PartitionedShardSink`]. It must
/// be finalized with [`Self::finish`], which closes the open shard.
pub struct RollingShardWriter {
    dir: String,
    storage: Arc<dyn StorageBackend>,
    schema: Arc<Schema>,
    options: ParquetWriteOptions,
    shard_rows: u64,
    writer: Option<ArrowWriter<OutputSpool>>,
    current_rows: u64,
    next_index: usize,
    acceptance: Arc<RwLock<Acceptance>>,
}

impl RollingShardWriter {
    /// Create a rolling writer that writes `part-NNNN.parquet` shards into `dir`.
    ///
    /// `dir` is a local directory or an object-store prefix. `shard_rows` is the
    /// per-file row cap. Parent directories for each part file are created when
    /// that part is opened.
    pub fn new(
        dir: String,
        storage: Arc<dyn StorageBackend>,
        schema: Arc<Schema>,
        options: ParquetWriteOptions,
        shard_rows: u64,
    ) -> Self {
        Self::with_accepting(
            dir,
            storage,
            schema,
            options,
            shard_rows,
            Arc::new(RwLock::new(Acceptance::Accepting)),
            0,
        )
    }

    fn with_accepting(
        dir: String,
        storage: Arc<dyn StorageBackend>,
        schema: Arc<Schema>,
        options: ParquetWriteOptions,
        shard_rows: u64,
        acceptance: Arc<RwLock<Acceptance>>,
        first_index: usize,
    ) -> Self {
        Self {
            dir,
            storage,
            schema,
            options,
            shard_rows,
            writer: None,
            current_rows: 0,
            next_index: first_index,
            acceptance,
        }
    }

    /// Schema every appended batch must match.
    pub fn schema(&self) -> &Arc<Schema> {
        &self.schema
    }

    /// Stop this writer and every writer obtained from the same partitioned
    /// sink at the next batch or shard boundary.
    pub fn stop_accepting(&self) -> io::Result<()> {
        *self
            .acceptance
            .write()
            .map_err(|e| io::Error::other(format!("acceptance gate poisoned: {e}")))? =
            Acceptance::Stopped;
        Ok(())
    }

    /// Append one completed batch, rolling shards as the row cap is reached.
    ///
    /// A zero-row batch is a no-op (it never opens a shard). The batch is
    /// written in slices so `shard_rows` is honored even for a batch larger than
    /// a whole shard.
    ///
    /// # Errors
    ///
    /// Returns an error if opening or writing a shard file fails.
    pub fn append_batch(&mut self, batch: &RecordBatch) -> io::Result<()> {
        let total = batch.num_rows();
        if total == 0 {
            return Ok(());
        }
        // Write the batch in slices, filling the current shard up to
        // `shard_rows` and rolling to a fresh part file whenever it is full.
        // `RecordBatch::slice` is a zero-copy view, so splitting a large batch
        // across shards does not re-materialize any data.
        let mut offset = 0usize;
        while offset < total {
            if self.writer.is_none() || self.current_rows >= self.shard_rows {
                self.roll()?;
            }
            let remaining_capacity = (self.shard_rows - self.current_rows) as usize;
            let take = remaining_capacity.min(total - offset).max(1);
            let slice = batch.slice(offset, take);
            let acceptance = Arc::clone(&self.acceptance);
            let active_write = acceptance
                .read()
                .map_err(|e| io::Error::other(format!("acceptance gate poisoned: {e}")))?;
            if *active_write == Acceptance::Stopped {
                return Err(cancelled_write_error());
            }
            let writer = self.writer.as_mut().expect("writer is open after roll");
            writer
                .write(&slice)
                .map_err(|e| io::Error::other(format!("failed to write shard batch: {e}")))?;
            drop(active_write);
            self.current_rows += take as u64;
            offset += take;
        }
        Ok(())
    }

    /// Finalize the writer, closing the currently-open shard (if any).
    ///
    /// A writer that never received a non-empty batch writes no files and closes
    /// cleanly, so an empty partition leaves no trailing zero-row shard.
    ///
    /// # Errors
    ///
    /// Returns an error if closing the open shard fails.
    pub fn finish(mut self) -> io::Result<()> {
        match self.close_open_shard()? {
            Acceptance::Accepting => Ok(()),
            Acceptance::Stopped => Err(cancelled_write_error()),
        }
    }

    /// Stop all writers sharing this sink and close this writer's current shard
    /// without representing the cancelled run as successful completion.
    pub fn close_for_cancellation(mut self) -> io::Result<CancellationClose> {
        self.stop_accepting()?;
        let acceptance = Arc::clone(&self.acceptance);
        let _active_close = acceptance
            .read()
            .map_err(|e| io::Error::other(format!("acceptance gate poisoned: {e}")))?;
        self.drop_open_shard_with_footer()?;
        Ok(CancellationClose::Cancelled)
    }

    /// Close the open shard (if any) and open a fresh `part-<index>.parquet`.
    fn roll(&mut self) -> io::Result<()> {
        let acceptance = Arc::clone(&self.acceptance);
        let active_roll = acceptance
            .read()
            .map_err(|e| io::Error::other(format!("acceptance gate poisoned: {e}")))?;
        if *active_roll == Acceptance::Stopped {
            return Err(cancelled_write_error());
        }
        self.publish_open_shard()?;
        let file_name = format!(
            "{PART_FILE_PREFIX}{index:0width$}.parquet",
            index = self.next_index,
            width = PART_INDEX_PAD,
        );
        let uri = self.storage.join_path(&self.dir, &file_name);
        let spool = OutputSpool::create(&uri, Arc::clone(&self.storage))?;
        let props = self.options.build(&self.schema);
        let writer = ArrowWriter::try_new(spool, Arc::clone(&self.schema), Some(props))
            .map_err(|e| io::Error::other(format!("failed to open shard writer: {e}")))?;
        self.writer = Some(writer);
        drop(active_roll);
        self.current_rows = 0;
        self.next_index += 1;
        Ok(())
    }

    fn close_open_shard(&mut self) -> io::Result<Acceptance> {
        let acceptance = Arc::clone(&self.acceptance);
        let active_close = acceptance
            .read()
            .map_err(|e| io::Error::other(format!("acceptance gate poisoned: {e}")))?;
        self.publish_open_shard()?;
        Ok(*active_close)
    }

    /// Write the parquet footer and publish the current shard (upload when remote).
    fn publish_open_shard(&mut self) -> io::Result<()> {
        if let Some(writer) = self.writer.take() {
            let spool = writer
                .into_inner()
                .map_err(|e| io::Error::other(format!("failed to close shard: {e}")))?;
            spool
                .finish()
                .map_err(|e| io::Error::other(format!("failed to publish shard: {e}")))?;
        }
        Ok(())
    }

    /// Write the parquet footer without publishing a remote object.
    fn drop_open_shard_with_footer(&mut self) -> io::Result<()> {
        if let Some(writer) = self.writer.take() {
            writer
                .into_inner()
                .map_err(|e| io::Error::other(format!("failed to close shard: {e}")))?;
        }
        Ok(())
    }
}

fn cancelled_write_error() -> io::Error {
    io::Error::new(
        io::ErrorKind::Interrupted,
        "parquet sink stopped accepting batches",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{ArrayRef, Float64Array, StringArray};
    use arrow::datatypes::{DataType, Field};
    use empiroar_storage::{InMemoryStorageBackend, LocalStorageBackend};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use std::collections::BTreeSet;
    use std::fs::File;
    use std::path::{Path, PathBuf};

    fn local() -> Arc<dyn StorageBackend> {
        Arc::new(LocalStorageBackend::new())
    }

    fn pair_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("variant1", DataType::Utf8, false),
            Field::new("variant2", DataType::Utf8, false),
            Field::new("r2", DataType::Float64, false),
        ]))
    }

    fn batch(schema: &Arc<Schema>, tag: &str, rows: usize) -> RecordBatch {
        let v1: ArrayRef = Arc::new(StringArray::from(
            (0..rows)
                .map(|i| format!("{tag}:a:{i}"))
                .collect::<Vec<_>>(),
        ));
        let v2: ArrayRef = Arc::new(StringArray::from(
            (0..rows)
                .map(|i| format!("{tag}:b:{i}"))
                .collect::<Vec<_>>(),
        ));
        let r2: ArrayRef = Arc::new(Float64Array::from(
            (0..rows).map(|i| i as f64).collect::<Vec<_>>(),
        ));
        RecordBatch::try_new(Arc::clone(schema), vec![v1, v2, r2]).expect("batch")
    }

    fn shard_files(dir: &Path) -> Vec<PathBuf> {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return Vec::new();
        };
        let mut files: Vec<PathBuf> = entries
            .map(|e| e.expect("entry").path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("parquet"))
            .collect();
        files.sort();
        files
    }

    fn read_rows(path: &Path) -> usize {
        let file = File::open(path).expect("open shard");
        ParquetRecordBatchReaderBuilder::try_new(file)
            .expect("reader")
            .build()
            .expect("build")
            .map(|b| b.expect("batch").num_rows())
            .sum()
    }

    /// A partition whose rows exceed the shard target rolls into multiple
    /// `part-NNNN.parquet` files, and every row survives.
    #[test]
    fn rolls_multiple_shards_and_preserves_all_rows() {
        let dir = tempfile::tempdir().expect("temp dir");
        let schema = pair_schema();
        let sink = PartitionedShardSink::create(
            &dir.path().to_string_lossy(),
            local(),
            "chrom",
            Arc::clone(&schema),
            Default::default(),
            250,
        )
        .expect("sink");

        let mut writer = sink.partition_writer("chr1").expect("writer");
        // 5 batches of 100 rows = 500 rows, target 250 -> at least 2 shards.
        for k in 0..5 {
            writer
                .append_batch(&batch(&schema, &format!("chr1_{k}"), 100))
                .expect("append");
        }
        writer.finish().expect("finish");

        let chrom_dir = dir.path().join("chrom=chr1");
        assert!(chrom_dir.is_dir(), "chrom=chr1 dir must exist");
        let files = shard_files(&chrom_dir);
        assert!(
            files.len() >= 2,
            "expected multiple shards for 500 rows at target 250, got {}",
            files.len()
        );
        // Names are the zero-padded part- convention, starting at 0000.
        let names: BTreeSet<String> = files
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert!(names.contains("part-0000.parquet"), "names: {names:?}");
        assert!(names.contains("part-0001.parquet"), "names: {names:?}");

        let total: usize = files.iter().map(|p| read_rows(p)).sum();
        assert_eq!(total, 500, "every appended row must land in some shard");
    }

    /// Rows larger than a single shard are still capped: a lone 1000-row batch
    /// with a 100-row target splits into 10 shards.
    #[test]
    fn single_oversized_batch_is_split_across_shards() {
        let dir = tempfile::tempdir().expect("temp dir");
        let schema = pair_schema();
        let sink = PartitionedShardSink::create(
            &dir.path().to_string_lossy(),
            local(),
            "chrom",
            Arc::clone(&schema),
            Default::default(),
            100,
        )
        .expect("sink");

        let mut writer = sink.partition_writer("chr1").expect("writer");
        writer
            .append_batch(&batch(&schema, "chr1", 1_000))
            .expect("append");
        writer.finish().expect("finish");

        let files = shard_files(&dir.path().join("chrom=chr1"));
        assert_eq!(files.len(), 10, "1000 rows at target 100 -> 10 shards");
        for f in &files {
            assert_eq!(read_rows(f), 100, "each shard is exactly the row cap");
        }
    }

    /// A run whose rows stay under the target still produces a single shard file
    /// (not zero files, not a rolled set).
    #[test]
    fn single_shard_when_under_target() {
        let dir = tempfile::tempdir().expect("temp dir");
        let schema = pair_schema();
        let sink = PartitionedShardSink::create(
            &dir.path().to_string_lossy(),
            local(),
            "chrom",
            Arc::clone(&schema),
            Default::default(),
            10_000,
        )
        .expect("sink");

        let mut writer = sink.partition_writer("chr2").expect("writer");
        writer
            .append_batch(&batch(&schema, "chr2", 100))
            .expect("append");
        writer.finish().expect("finish");

        let files = shard_files(&dir.path().join("chrom=chr2"));
        assert_eq!(files.len(), 1, "one shard expected for a small run");
        assert_eq!(read_rows(&files[0]), 100);
    }

    /// A writer that never receives a non-empty batch writes no files and closes
    /// cleanly.
    #[test]
    fn empty_partition_writes_no_files() {
        let dir = tempfile::tempdir().expect("temp dir");
        let schema = pair_schema();
        let sink = PartitionedShardSink::create(
            &dir.path().to_string_lossy(),
            local(),
            "chrom",
            Arc::clone(&schema),
            Default::default(),
            100,
        )
        .expect("sink");

        let mut writer = sink.partition_writer("chr3").expect("writer");
        writer
            .append_batch(&batch(&schema, "chr3", 0))
            .expect("append empty");
        writer.finish().expect("finish");

        let files = shard_files(&dir.path().join("chrom=chr3"));
        assert!(files.is_empty(), "an empty partition writes no shard files");
    }

    /// A zero row cap is rejected at construction (in release builds too),
    /// rather than producing undefined rolling behavior.
    #[test]
    fn rejects_zero_shard_rows() {
        let dir = tempfile::tempdir().expect("temp dir");
        match PartitionedShardSink::create(
            &dir.path().to_string_lossy(),
            local(),
            "chrom",
            pair_schema(),
            Default::default(),
            0,
        ) {
            Ok(_) => panic!("shard_rows == 0 must be rejected"),
            Err(e) => assert_eq!(e.kind(), io::ErrorKind::InvalidInput),
        }
    }

    /// An invalid partition value is rejected rather than silently escaped into
    /// a path.
    #[test]
    fn rejects_invalid_partition_value() {
        let dir = tempfile::tempdir().expect("temp dir");
        let sink = PartitionedShardSink::create(
            &dir.path().to_string_lossy(),
            local(),
            "chrom",
            pair_schema(),
            Default::default(),
            100,
        )
        .expect("sink");
        match sink.partition_writer("chr/../etc") {
            Ok(_) => panic!("an out-of-charset partition value must be rejected"),
            Err(e) => assert_eq!(e.kind(), io::ErrorKind::InvalidInput),
        }
    }

    /// Distinct partition values land in distinct `<column>=<value>/`
    /// directories.
    #[test]
    fn distinct_values_get_distinct_dirs() {
        let dir = tempfile::tempdir().expect("temp dir");
        let schema = pair_schema();
        let sink = PartitionedShardSink::create(
            &dir.path().to_string_lossy(),
            local(),
            "chrom",
            Arc::clone(&schema),
            Default::default(),
            1_000,
        )
        .expect("sink");

        for chrom in ["chr1", "chr2"] {
            let mut writer = sink.partition_writer(chrom).expect("writer");
            writer
                .append_batch(&batch(&schema, chrom, 50))
                .expect("append");
            writer.finish().expect("finish");
        }

        assert!(dir.path().join("chrom=chr1").is_dir());
        assert!(dir.path().join("chrom=chr2").is_dir());
    }

    #[test]
    fn cancellation_stops_later_partitions_batches_and_shards() {
        let dir = tempfile::tempdir().expect("temp dir");
        let schema = pair_schema();
        let sink = PartitionedShardSink::create(
            &dir.path().to_string_lossy(),
            local(),
            "chrom",
            Arc::clone(&schema),
            Default::default(),
            2,
        )
        .expect("sink");
        let mut writer = sink.partition_writer("chr1").expect("writer");
        writer
            .append_batch(&batch(&schema, "first", 2))
            .expect("first shard");

        sink.stop_accepting().expect("stop accepting");
        let batch_error = writer
            .append_batch(&batch(&schema, "later", 1))
            .expect_err("a later batch must not roll a new shard");
        assert_eq!(batch_error.kind(), io::ErrorKind::Interrupted);
        assert_eq!(
            writer
                .close_for_cancellation()
                .expect("close current shard"),
            CancellationClose::Cancelled
        );
        let partition_error = match sink.partition_writer("chr2") {
            Ok(_) => panic!("a later partition must not start"),
            Err(error) => error,
        };
        assert_eq!(partition_error.kind(), io::ErrorKind::Interrupted);

        let files = shard_files(&dir.path().join("chrom=chr1"));
        assert_eq!(files.len(), 1, "cancellation must prevent part-0001");
        assert_eq!(read_rows(&files[0]), 2, "the open shard remains readable");
        assert!(
            !dir.path().join("chrom=chr2").exists(),
            "a cancelled sink must not create the next partition"
        );
    }

    #[test]
    fn stopped_writer_cannot_use_success_finish() {
        let dir = tempfile::tempdir().expect("temp dir");
        let schema = pair_schema();
        let sink = PartitionedShardSink::create(
            &dir.path().to_string_lossy(),
            local(),
            "chrom",
            Arc::clone(&schema),
            Default::default(),
            10,
        )
        .expect("sink");
        let mut writer = sink.partition_writer("chr1").expect("writer");
        writer
            .append_batch(&batch(&schema, "first", 2))
            .expect("first batch");
        writer.stop_accepting().expect("stop accepting");

        let error = writer
            .finish()
            .expect_err("a stopped writer must not report successful completion");
        assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        assert_eq!(
            read_rows(&dir.path().join("chrom=chr1/part-0000.parquet")),
            2,
            "rejected success finish must still write the footer"
        );
    }

    #[test]
    fn cancellation_after_shard_close_prevents_next_shard_creation() {
        let dir = tempfile::tempdir().expect("temp dir");
        let schema = pair_schema();
        let sink = PartitionedShardSink::create(
            &dir.path().to_string_lossy(),
            local(),
            "chrom",
            Arc::clone(&schema),
            Default::default(),
            2,
        )
        .expect("sink");
        let mut writer = sink.partition_writer("chr1").expect("writer");
        writer
            .append_batch(&batch(&schema, "first", 2))
            .expect("first shard");

        writer.close_open_shard().expect("close current shard");
        writer.stop_accepting().expect("stop accepting");
        let error = writer
            .roll()
            .expect_err("cancellation during shard close must prevent the next shard");
        assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        assert_eq!(
            shard_files(&dir.path().join("chrom=chr1")).len(),
            1,
            "part-0001 must not be created"
        );
    }

    #[test]
    fn cancellation_wins_while_partition_creation_waits_for_the_gate() {
        let dir = tempfile::tempdir().expect("temp dir");
        let sink = PartitionedShardSink::create(
            &dir.path().to_string_lossy(),
            local(),
            "chrom",
            pair_schema(),
            Default::default(),
            10,
        )
        .expect("sink");

        let mut acceptance = sink.acceptance.write().expect("acceptance lock");
        std::thread::scope(|scope| {
            let pending = scope.spawn(|| sink.partition_writer("chr2"));
            *acceptance = Acceptance::Stopped;
            drop(acceptance);
            let error = match pending.join().expect("partition thread") {
                Ok(_) => panic!("partition creation must observe cancellation"),
                Err(error) => error,
            };
            assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        });
        assert!(!dir.path().join("chrom=chr2").exists());
    }

    #[test]
    fn cancellation_wins_while_shard_creation_waits_for_the_gate() {
        let dir = tempfile::tempdir().expect("temp dir");
        let schema = pair_schema();
        let sink = PartitionedShardSink::create(
            &dir.path().to_string_lossy(),
            local(),
            "chrom",
            Arc::clone(&schema),
            Default::default(),
            10,
        )
        .expect("sink");
        let mut writer = sink.partition_writer("chr1").expect("writer");
        let acceptance = Arc::clone(&writer.acceptance);
        let mut state = acceptance.write().expect("acceptance lock");

        std::thread::scope(|scope| {
            let pending = scope.spawn(|| writer.roll());
            *state = Acceptance::Stopped;
            drop(state);
            let error = pending
                .join()
                .expect("shard thread")
                .expect_err("shard creation must observe cancellation");
            assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        });
        assert!(shard_files(&dir.path().join("chrom=chr1")).is_empty());
    }

    #[test]
    fn stop_waits_for_active_partitioned_write_gate_then_rejects_next_batch() {
        let dir = tempfile::tempdir().expect("temp dir");
        let schema = pair_schema();
        let sink = PartitionedShardSink::create(
            &dir.path().to_string_lossy(),
            local(),
            "chrom",
            Arc::clone(&schema),
            Default::default(),
            10,
        )
        .expect("sink");
        let mut writer = sink.partition_writer("chr1").expect("writer");
        let acceptance = Arc::clone(&writer.acceptance);
        let active_write = acceptance.read().expect("active write gate");

        std::thread::scope(|scope| {
            let (started_tx, started_rx) = std::sync::mpsc::sync_channel(0);
            let (stopped_tx, stopped_rx) = std::sync::mpsc::sync_channel(0);
            let sink_ref = &sink;
            scope.spawn(move || {
                started_tx.send(()).expect("stop started");
                sink_ref.stop_accepting().expect("stop accepting");
                stopped_tx.send(()).expect("stop completed");
            });
            started_rx.recv().expect("stop thread started");
            assert!(
                stopped_rx.try_recv().is_err(),
                "stop must wait for the active write guard"
            );
            drop(active_write);
            stopped_rx
                .recv()
                .expect("stop completes after active write");
        });

        let error = writer
            .append_batch(&batch(&schema, "queued", 1))
            .expect_err("a batch queued behind stop must be rejected");
        assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        assert_eq!(
            writer.close_for_cancellation().expect("cancellation close"),
            CancellationClose::Cancelled
        );
        assert!(shard_files(&dir.path().join("chrom=chr1")).is_empty());
    }

    #[test]
    fn footer_close_participates_in_the_acceptance_barrier() {
        let dir = tempfile::tempdir().expect("temp dir");
        let schema = pair_schema();
        let sink = PartitionedShardSink::create(
            &dir.path().to_string_lossy(),
            local(),
            "chrom",
            Arc::clone(&schema),
            Default::default(),
            10,
        )
        .expect("sink");
        let mut writer = sink.partition_writer("chr1").expect("writer");
        writer
            .append_batch(&batch(&schema, "first", 1))
            .expect("append");
        let acceptance = Arc::clone(&writer.acceptance);
        let stop_barrier = acceptance.write().expect("stop barrier");

        std::thread::scope(|scope| {
            let (started_tx, started_rx) = std::sync::mpsc::sync_channel(0);
            let (closed_tx, closed_rx) = std::sync::mpsc::sync_channel(0);
            scope.spawn(move || {
                started_tx.send(()).expect("close started");
                writer.close_open_shard().expect("close shard");
                closed_tx.send(()).expect("close completed");
            });
            started_rx.recv().expect("close thread started");
            assert!(
                closed_rx.try_recv().is_err(),
                "footer close must wait behind stop_accepting's exclusive barrier"
            );
            drop(stop_barrier);
            closed_rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("footer close completes after the barrier");
        });

        assert_eq!(
            read_rows(&dir.path().join("chrom=chr1/part-0000.parquet")),
            1
        );
    }

    /// Remote publish must land each shard at the Hive object key, not a local
    /// `gs:` path. Cancellation of an in-flight shard must not upload it.
    #[test]
    fn remote_shards_publish_at_hive_keys_and_cancel_uploads_nothing() {
        let schema = pair_schema();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let root = "gs://bucket/out";
        let sink = PartitionedShardSink::create(
            root,
            Arc::clone(&storage) as Arc<_>,
            "chrom",
            Arc::clone(&schema),
            Default::default(),
            100,
        )
        .expect("sink");

        let mut writer = sink.partition_writer("chr1").expect("writer");
        writer
            .append_batch(&batch(&schema, "chr1", 50))
            .expect("append");
        writer.finish().expect("finish");

        let uri = "gs://bucket/out/chrom=chr1/part-0000.parquet";
        let bytes = storage.read_file(uri).expect("published shard");
        let rows: usize = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes))
            .expect("reader")
            .build()
            .expect("build")
            .map(|b| b.expect("batch").num_rows())
            .sum();
        assert_eq!(rows, 50);

        let storage = Arc::new(InMemoryStorageBackend::new());
        let sink = PartitionedShardSink::create(
            root,
            Arc::clone(&storage) as Arc<_>,
            "chrom",
            Arc::clone(&schema),
            Default::default(),
            100,
        )
        .expect("sink");
        let mut writer = sink.partition_writer("chr1").expect("writer");
        writer
            .append_batch(&batch(&schema, "chr1", 10))
            .expect("append");
        assert_eq!(
            writer.close_for_cancellation().expect("cancel"),
            CancellationClose::Cancelled
        );
        assert!(
            storage.snapshot().is_empty(),
            "a cancelled remote shard must not be uploaded"
        );
    }

    fn sink_with_mode(root: &str, mode: empiroar_storage::WriteMode) -> PartitionedShardSink {
        PartitionedShardSink::create_with_mode(
            root,
            local(),
            "chrom",
            pair_schema(),
            Default::default(),
            100,
            mode,
        )
        .expect("sink")
    }

    #[test]
    fn append_skip_existing_refuses_a_partition_that_already_holds_parquet() {
        let dir = tempfile::tempdir().expect("temp dir");
        let root = dir.path().to_string_lossy().to_string();
        let existing = dir.path().join("chrom=chr1");
        std::fs::create_dir_all(&existing).unwrap();
        let kept = existing.join("part-0000.parquet");
        std::fs::write(&kept, b"kept").unwrap();

        let sink = sink_with_mode(&root, empiroar_storage::WriteMode::AppendSkipExisting);
        let opened = sink.partition_writer("chr1");
        let Err(err) = opened else {
            panic!("skip must be reported before a writer is opened");
        };

        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&kept).unwrap(), b"kept");
    }

    #[test]
    fn overwrite_replaces_an_existing_partition_directory() {
        let dir = tempfile::tempdir().expect("temp dir");
        let root = dir.path().to_string_lossy().to_string();
        let existing = dir.path().join("chrom=chr1");
        std::fs::create_dir_all(&existing).unwrap();
        std::fs::write(existing.join("part-0000.parquet"), b"old").unwrap();
        std::fs::write(existing.join("notes.txt"), b"old").unwrap();

        let sink = sink_with_mode(&root, empiroar_storage::WriteMode::Overwrite);
        let mut writer = sink.partition_writer("chr1").expect("writer");
        writer
            .append_batch(&batch(&pair_schema(), "chr1", 1))
            .expect("append");
        writer.finish().expect("finish");

        assert!(!existing.join("notes.txt").exists());
        let files = shard_files(&existing);
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].file_name().unwrap(), "part-0000.parquet");
        assert_ne!(std::fs::read(&files[0]).unwrap(), b"old");
    }
}
