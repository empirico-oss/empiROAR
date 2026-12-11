//! Single-writer parquet sink shared across rayon workers.
//!
//! Owns one `ArrowWriter<File>` behind a `Mutex` so multiple producers can
//! push completed Arrow batches into the same output file. The mutex is
//! acquired only during the write call; batch construction stays lock-free.
//! This avoids the multi-producer race where each worker would otherwise
//! call `File::create` and silently truncate the others' output.
//!
//! This is the *streaming* counterpart to [`crate::write_parquet_table`]: use
//! it when the row count is unknown and batches arrive over time from several
//! threads. Use `write_parquet_table` when the whole table is already
//! materialized.
//!
//! The encoded stream is unbounded, so this cannot buffer the whole file and
//! call [`empiroar_storage::StorageBackend::write_file`]. It writes through
//! [`OutputSpool`]: a local URI is the file itself, a remote URI is staged
//! then uploaded on [`Self::close`]. Scheme dispatch stays in the spool.

use std::io;
use std::sync::{Arc, Mutex};

use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use empiroar_storage::output_spool::OutputSpool;
use empiroar_storage::StorageBackend;
use parquet::arrow::arrow_writer::ArrowWriter;

use crate::options::ParquetWriteOptions;

/// Concurrent parquet sink: one writer, many producers.
///
/// Lifetime: open with [`Self::create`], push batches via
/// [`Self::append_batch`] from any thread, close exactly once with
/// [`Self::close`]. `close` consumes `self`, so it cannot be called twice and
/// cannot be forgotten while the sink is still usable.
pub struct ParallelParquetSink {
    schema: Arc<Schema>,
    writer: Mutex<WriterState>,
}

struct WriterState {
    writer: ArrowWriter<OutputSpool>,
    acceptance: Acceptance,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Acceptance {
    Accepting,
    Stopped,
}

/// Typed result of closing a writer because its run was cancelled.
///
/// This is deliberately distinct from the `()` returned by a successful close,
/// so finalizing a valid footer cannot turn cancellation into domain success.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use = "closing a footer does not make a cancelled run successful"]
pub enum CancellationClose {
    Cancelled,
}

impl ParallelParquetSink {
    /// Open a fresh parquet file at `uri` with the given schema.
    ///
    /// `options` is applied once here to produce the writer properties, so
    /// compression and per-column encodings cover every batch appended later.
    /// Without options this would be parquet-rs' `UNCOMPRESSED` default with
    /// no encoding tuning for the whole file.
    ///
    /// `uri` is a local path or an object-store URI. Local writes land in
    /// place; remote writes stage then upload on [`Self::close`].
    pub fn create(
        uri: &str,
        storage: Arc<dyn StorageBackend>,
        schema: Arc<Schema>,
        options: &ParquetWriteOptions,
    ) -> io::Result<Self> {
        let spool = OutputSpool::create(uri, storage)?;
        let props = options.build(&schema);
        let writer = ArrowWriter::try_new(spool, Arc::clone(&schema), Some(props))
            .map_err(|e| io::Error::other(format!("Failed to create writer: {e}")))?;
        Ok(Self {
            schema,
            writer: Mutex::new(WriterState {
                writer,
                acceptance: Acceptance::Accepting,
            }),
        })
    }

    /// Schema of the output. Useful for callers that build batches from
    /// the same `Arc<Schema>` they configured the sink with.
    pub fn schema(&self) -> &Arc<Schema> {
        &self.schema
    }

    /// Push a completed batch into the writer. The mutex is held only for
    /// the duration of the parquet write call.
    pub fn append_batch(&self, batch: &RecordBatch) -> io::Result<()> {
        let mut state = self
            .writer
            .lock()
            .map_err(|e| io::Error::other(format!("writer mutex poisoned: {e}")))?;
        if state.acceptance == Acceptance::Stopped {
            return Err(cancelled_write_error());
        }
        state
            .writer
            .write(batch)
            .map_err(|e| io::Error::other(format!("Failed to write batch: {e}")))
    }

    /// Stop accepting batches after any write currently holding the mutex ends.
    ///
    /// This does not close the writer. Call [`Self::close_for_cancellation`] once
    /// producers have stopped so the open file receives a valid footer.
    pub fn stop_accepting(&self) -> io::Result<()> {
        self.writer
            .lock()
            .map_err(|e| io::Error::other(format!("writer mutex poisoned: {e}")))?
            .acceptance = Acceptance::Stopped;
        Ok(())
    }

    /// Finalize the parquet file and publish it. Must be called exactly once.
    ///
    /// Uses [`ArrowWriter::into_inner`] so the footer is written *and* the
    /// spool is handed back for upload. [`ArrowWriter::close`] would drop the
    /// spool and skip a remote PUT.
    pub fn close(self) -> io::Result<()> {
        let state = self
            .writer
            .into_inner()
            .map_err(|e| io::Error::other(format!("writer mutex poisoned: {e}")))?;
        let acceptance = state.acceptance;
        publish_writer(state.writer)?;
        if acceptance == Acceptance::Stopped {
            Err(cancelled_write_error())
        } else {
            Ok(())
        }
    }

    /// Stop accepting work and close the open writer without reporting success.
    ///
    /// The parquet footer is written so a local path stays readable. A remote
    /// URI is **not** uploaded: dropping the spool deletes the staging file.
    pub fn close_for_cancellation(self) -> io::Result<CancellationClose> {
        let mut state = self
            .writer
            .into_inner()
            .map_err(|e| io::Error::other(format!("writer mutex poisoned: {e}")))?;
        state.acceptance = Acceptance::Stopped;
        drop_writer_with_footer(state.writer)?;
        Ok(CancellationClose::Cancelled)
    }
}

/// Write the parquet footer and publish the spool (upload when remote).
fn publish_writer(writer: ArrowWriter<OutputSpool>) -> io::Result<()> {
    let spool = writer
        .into_inner()
        .map_err(|e| io::Error::other(format!("Failed to finalize writer: {e}")))?;
    spool
        .finish()
        .map_err(|e| io::Error::other(format!("Failed to publish output: {e}")))?;
    Ok(())
}

/// Write the parquet footer without publishing a remote object.
fn drop_writer_with_footer(writer: ArrowWriter<OutputSpool>) -> io::Result<()> {
    writer
        .into_inner()
        .map_err(|e| io::Error::other(format!("Failed to finalize writer: {e}")))?;
    Ok(())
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
    use crate::options::ParquetCompression;
    use arrow::array::{ArrayRef, Float64Array, StringArray};
    use arrow::datatypes::{DataType, Field};
    use empiroar_storage::{InMemoryStorageBackend, LocalStorageBackend};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use std::collections::HashSet;
    use std::fs::File;
    use std::path::Path;

    fn pair_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("variant", DataType::Utf8, false),
            Field::new("r2", DataType::Float64, false),
        ]))
    }

    fn local() -> Arc<dyn StorageBackend> {
        Arc::new(LocalStorageBackend::new())
    }

    fn open_local(
        path: &Path,
        schema: Arc<Schema>,
        options: &ParquetWriteOptions,
    ) -> ParallelParquetSink {
        ParallelParquetSink::create(&path.to_string_lossy(), local(), schema, options)
            .expect("sink must open")
    }

    /// One batch of `rows` rows, tagged with `tag` so a test can tell which
    /// producer wrote it.
    fn batch(schema: &Arc<Schema>, tag: &str, rows: usize) -> RecordBatch {
        let variants: ArrayRef = Arc::new(StringArray::from(
            (0..rows).map(|i| format!("{tag}:{i}")).collect::<Vec<_>>(),
        ));
        let r2: ArrayRef = Arc::new(Float64Array::from(
            (0..rows)
                .map(|i| i as f64 / rows as f64)
                .collect::<Vec<_>>(),
        ));
        RecordBatch::try_new(Arc::clone(schema), vec![variants, r2]).expect("batch")
    }

    fn read_back(path: &Path) -> Vec<RecordBatch> {
        let file = File::open(path).expect("output file must exist");
        ParquetRecordBatchReaderBuilder::try_new(file)
            .expect("parquet reader")
            .build()
            .expect("reader")
            .map(|b| b.expect("readable batch"))
            .collect()
    }

    /// The reason the sink exists: several threads appending to one file must
    /// all land in it. The failure this prevents is each worker calling
    /// `File::create` and truncating the others, so the assertion is that
    /// every producer's rows survive — not merely that the row count is right.
    #[test]
    fn concurrent_producers_all_land_in_one_file() {
        let schema = pair_schema();
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("ld.parquet");

        let producers = 8;
        let rows_each = 500;
        {
            let sink = open_local(&path, Arc::clone(&schema), &Default::default());
            std::thread::scope(|scope| {
                for p in 0..producers {
                    let sink = &sink;
                    let schema = &schema;
                    scope.spawn(move || {
                        sink.append_batch(&batch(schema, &format!("p{p}"), rows_each))
                            .expect("append must succeed");
                    });
                }
            });
            sink.close().expect("close must succeed");
        }

        let batches = read_back(&path);
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, producers * rows_each);

        let tags: HashSet<String> = batches
            .iter()
            .flat_map(|b| {
                b.column_by_name("variant")
                    .expect("variant")
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .expect("utf8")
                    .iter()
                    .map(|v| {
                        v.expect("non-null")
                            .split_once(':')
                            .expect("tagged id")
                            .0
                            .to_string()
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let expected: HashSet<String> = (0..producers).map(|p| format!("p{p}")).collect();
        assert_eq!(
            tags, expected,
            "every producer's rows must survive into the single output file"
        );
    }

    /// The sink takes writer options like every other write site.
    #[test]
    fn compression_is_configurable_and_on_by_default() {
        let schema = pair_schema();
        let dir = tempfile::tempdir().expect("temp dir");

        let write = |name: &str, options: &ParquetWriteOptions| -> u64 {
            let path = dir.path().join(name);
            let sink = open_local(&path, Arc::clone(&schema), options);
            // Repetitive, highly compressible content: the shape of a real LD
            // pair report, where variant ids share long prefixes.
            for _ in 0..20 {
                sink.append_batch(&batch(&schema, "chr1:12345:A:T", 1_000))
                    .expect("append");
            }
            sink.close().expect("close");
            std::fs::metadata(&path).expect("metadata").len()
        };

        let raw = write(
            "raw.parquet",
            &ParquetWriteOptions::default().with_compression(ParquetCompression::Uncompressed),
        );
        let zstd = write("zstd.parquet", &ParquetWriteOptions::default());

        assert!(
            zstd < raw,
            "the default options must compress: got {zstd} bytes vs {raw} uncompressed"
        );

        // Pin the codec in the footer, so a future default change is visible
        // rather than merely making the size assertion above pass by luck.
        let file = File::open(dir.path().join("zstd.parquet")).expect("open");
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("reader");
        let codec = builder
            .metadata()
            .row_group(0)
            .column(0)
            .compression()
            .to_string();
        assert!(codec.starts_with("ZSTD"), "expected ZSTD, got {codec}");
    }

    /// Batches are appended, not overwritten, and row order within a single
    /// producer is preserved.
    #[test]
    fn appended_batches_accumulate_in_order() {
        let schema = pair_schema();
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("seq.parquet");

        let sink = open_local(&path, Arc::clone(&schema), &Default::default());
        assert_eq!(sink.schema(), &schema, "schema accessor round-trips");
        sink.append_batch(&batch(&schema, "first", 3))
            .expect("append");
        sink.append_batch(&batch(&schema, "second", 2))
            .expect("append");
        sink.close().expect("close");

        let ids: Vec<String> = read_back(&path)
            .iter()
            .flat_map(|b| {
                b.column_by_name("variant")
                    .expect("variant")
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .expect("utf8")
                    .iter()
                    .map(|v| v.expect("non-null").to_string())
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(
            ids,
            ["first:0", "first:1", "first:2", "second:0", "second:1"]
        );
    }

    #[test]
    fn cancellation_close_writes_a_readable_footer_and_is_not_success() {
        let schema = pair_schema();
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("cancelled.parquet");
        let sink = open_local(&path, Arc::clone(&schema), &Default::default());
        sink.append_batch(&batch(&schema, "before-cancel", 3))
            .expect("first batch");

        let cancellation_close = sink.close_for_cancellation().expect("close footer");
        assert_eq!(cancellation_close, CancellationClose::Cancelled);

        let batches = read_back(&path);
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
    }

    #[test]
    fn stopped_sink_rejects_later_batches_before_close() {
        let schema = pair_schema();
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("stopped.parquet");
        let sink = open_local(&path, Arc::clone(&schema), &Default::default());
        sink.append_batch(&batch(&schema, "first", 2))
            .expect("first batch");

        sink.stop_accepting().expect("stop accepting");
        let error = sink
            .append_batch(&batch(&schema, "later", 2))
            .expect_err("later batch must not start");
        assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        assert_eq!(
            sink.close_for_cancellation().expect("close footer"),
            CancellationClose::Cancelled
        );

        let rows: usize = read_back(&path).iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, 2, "the rejected batch must not reach the writer");
    }

    #[test]
    fn stopped_sink_cannot_use_success_close() {
        let schema = pair_schema();
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("stopped-success.parquet");
        let sink = open_local(&path, Arc::clone(&schema), &Default::default());
        sink.append_batch(&batch(&schema, "first", 2))
            .expect("first batch");
        sink.stop_accepting().expect("stop accepting");

        let error = sink
            .close()
            .expect_err("a stopped sink must not report successful completion");
        assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        assert_eq!(
            read_back(&path)
                .iter()
                .map(RecordBatch::num_rows)
                .sum::<usize>(),
            2,
            "rejected success close must still write the footer"
        );
    }

    #[test]
    fn stop_waits_for_active_write_gate_then_rejects_the_next_batch() {
        let schema = pair_schema();
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("write-race.parquet");
        let sink = open_local(&path, Arc::clone(&schema), &Default::default());
        let active_write = sink.writer.lock().expect("writer gate");

        std::thread::scope(|scope| {
            let (stopped_tx, stopped_rx) = std::sync::mpsc::sync_channel(0);
            let sink_ref = &sink;
            scope.spawn(move || {
                sink_ref.stop_accepting().expect("stop accepting");
                stopped_tx.send(()).expect("report stopped");
            });
            assert!(
                stopped_rx.try_recv().is_err(),
                "stop must not overtake the active writer operation"
            );
            drop(active_write);
            stopped_rx.recv().expect("stop completes after write gate");
        });

        let error = sink
            .append_batch(&batch(&schema, "later", 1))
            .expect_err("next batch must be rejected");
        assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        assert_eq!(
            sink.close_for_cancellation().expect("close footer"),
            CancellationClose::Cancelled
        );
        read_back(&path);
    }

    fn read_remote_rows(storage: &InMemoryStorageBackend, uri: &str) -> usize {
        let bytes = storage.read_file(uri).expect("remote object must exist");
        ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes))
            .expect("reader")
            .build()
            .expect("build")
            .map(|b| b.expect("batch").num_rows())
            .sum()
    }

    /// Remote publish is the reason the sink takes a StorageBackend: close must
    /// upload a complete parquet object at the exact URI, not a local `gs:` path.
    #[test]
    fn remote_close_publishes_a_complete_parquet_at_the_uri() {
        let schema = pair_schema();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let uri = "gs://bucket/out/ld.parquet";
        let sink = ParallelParquetSink::create(
            uri,
            Arc::clone(&storage) as Arc<_>,
            Arc::clone(&schema),
            &Default::default(),
        )
        .expect("sink");
        sink.append_batch(&batch(&schema, "remote", 4))
            .expect("append");
        sink.close().expect("close");

        assert_eq!(read_remote_rows(&storage, uri), 4);
        let keys: Vec<String> = storage.snapshot().into_iter().map(|(k, _)| k).collect();
        assert_eq!(keys, vec![uri.to_string()]);
    }

    /// Cancellation must not look like a successful remote object.
    #[test]
    fn remote_cancellation_does_not_upload() {
        let schema = pair_schema();
        let storage = Arc::new(InMemoryStorageBackend::new());
        let uri = "gs://bucket/out/cancelled.parquet";
        let sink = ParallelParquetSink::create(
            uri,
            Arc::clone(&storage) as Arc<_>,
            Arc::clone(&schema),
            &Default::default(),
        )
        .expect("sink");
        sink.append_batch(&batch(&schema, "before-cancel", 3))
            .expect("append");
        assert_eq!(
            sink.close_for_cancellation().expect("close footer"),
            CancellationClose::Cancelled
        );
        assert!(
            storage.snapshot().is_empty(),
            "a cancelled remote run must not publish an object"
        );
    }
}
