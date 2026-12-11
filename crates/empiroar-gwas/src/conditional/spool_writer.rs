//! Transport for conditional-analysis output: bytes to a local path or an
//! object store, through one code path.
//!
//! Conditional writers go through this sink, so the output modes are not confined
//! to local paths. The destination is a URI
//! resolved by [`ConditionalOutputLayout`](super::layout::ConditionalOutputLayout)
//! and the sink is [`OutputSpool`], which writes straight through for a local
//! path and stages then uploads (multipart) for a remote one. That is the same
//! sink `--to bgen` and `--to pgen` export through, so this is reuse rather than
//! a second remote-write implementation.
//!
//! [`SpooledParquetWriter`] additionally exists because the lazy-open /
//! append-row-group / close-footer sequence was duplicated verbatim between the
//! per-round and summary writers. Both delegate here and keep only their
//! row-to-`RecordBatch` encoding.

use std::error::Error;
use std::io::Write;
use std::sync::Arc;

use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use empiroar_storage::output_spool::OutputSpool;
use empiroar_storage::StorageBackend;
use parquet::arrow::ArrowWriter;

/// Streaming parquet writer whose file becomes an object (or a local file) on
/// [`finish`](Self::finish).
///
/// The underlying [`ArrowWriter`] is created lazily on the first
/// [`append`](Self::append), so a run that produces no rows leaves nothing
/// behind — no empty object, and no directory for a local target. Each `append`
/// closes the current row group, so a round (or a locus) is a self-contained,
/// independently readable unit and the writer's buffer is released before the
/// next one arrives.
///
/// `finish` must be called explicitly: dropping the writer would leave a
/// footerless local file, and for a remote target would skip the upload
/// entirely. Reporting an upload failure is exactly why [`OutputSpool`] does not
/// finish itself in `Drop`.
pub(crate) struct SpooledParquetWriter {
    uri: String,
    storage: Arc<dyn StorageBackend>,
    schema: Arc<Schema>,
    props: parquet::file::properties::WriterProperties,
    writer: Option<ArrowWriter<OutputSpool>>,
}

impl SpooledParquetWriter {
    /// Target `uri` with `schema`. Nothing is opened until the first append.
    pub(crate) fn new(
        uri: &str,
        storage: Arc<dyn StorageBackend>,
        schema: Arc<Schema>,
        props: parquet::file::properties::WriterProperties,
    ) -> Self {
        Self {
            uri: uri.to_string(),
            storage,
            schema,
            props,
            writer: None,
        }
    }

    /// Append one batch as a self-contained row group. A zero-row batch is a
    /// no-op and does not open the destination.
    pub(crate) fn append(&mut self, batch: &RecordBatch) -> Result<(), Box<dyn Error>> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        if self.writer.is_none() {
            let spool = OutputSpool::create(&self.uri, Arc::clone(&self.storage))
                .map_err(|e| -> Box<dyn Error> { format!("opening '{}': {e}", self.uri).into() })?;
            self.writer = Some(ArrowWriter::try_new(
                spool,
                Arc::clone(&self.schema),
                Some(self.props.clone()),
            )?);
        }
        // Safe: set immediately above when previously None.
        let writer = self.writer.as_mut().unwrap();
        writer.write(batch)?;
        writer.flush()?;
        Ok(())
    }

    /// Write the parquet footer and publish the file, returning whether one was
    /// written at all.
    ///
    /// `into_inner` rather than `close`: the footer has to be written *and* the
    /// spool handed back so it can upload. `close` consumes the writer and
    /// returns only the file metadata, which would drop the spool unfinished and
    /// silently skip the upload for a remote destination.
    pub(crate) fn finish(mut self) -> Result<bool, Box<dyn Error>> {
        let Some(writer) = self.writer.take() else {
            return Ok(false);
        };
        let spool = writer.into_inner()?;
        spool
            .finish()
            .map_err(|e| -> Box<dyn Error> { format!("publishing '{}': {e}", self.uri).into() })?;
        Ok(true)
    }
}

/// Write `contents` to `uri` as a whole file, through the same local-or-remote
/// sink the parquet writers use.
///
/// Used for the conditional TSV artifacts, which are assembled in memory before
/// they are written (a summary is bounded by tracked variants x rounds; a
/// per-round TSV by one round's region variants).
pub(crate) fn write_text(
    uri: &str,
    contents: &str,
    storage: Arc<dyn StorageBackend>,
) -> Result<(), Box<dyn Error>> {
    let mut spool = OutputSpool::create(uri, storage)
        .map_err(|e| -> Box<dyn Error> { format!("opening '{uri}': {e}").into() })?;
    spool
        .write_all(contents.as_bytes())
        .map_err(|e| -> Box<dyn Error> { format!("writing '{uri}': {e}").into() })?;
    spool
        .finish()
        .map_err(|e| -> Box<dyn Error> { format!("publishing '{uri}': {e}").into() })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int32Array, StringArray};
    use arrow::datatypes::{DataType, Field};
    use empiroar_storage::{InMemoryStorageBackend, LocalStorageBackend};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("n", DataType::Int32, false),
        ]))
    }

    fn batch(ids: &[&str], ns: &[i32]) -> RecordBatch {
        RecordBatch::try_new(
            schema(),
            vec![
                Arc::new(StringArray::from(ids.to_vec())),
                Arc::new(Int32Array::from(ns.to_vec())),
            ],
        )
        .expect("batch")
    }

    fn props() -> parquet::file::properties::WriterProperties {
        empiroar_parquet::ParquetWriteOptions::default().build(&schema())
    }

    /// The end-to-end proof that a remote destination works: the bytes land at
    /// the exact object key, and the object is a complete parquet file (footer
    /// written by `into_inner`, uploaded by `finish`).
    #[test]
    fn remote_target_publishes_a_complete_parquet_at_the_exact_key() {
        let storage = Arc::new(InMemoryStorageBackend::new());
        let uri = "gs://bucket/out/part-00000000.parquet";

        let mut writer =
            SpooledParquetWriter::new(uri, Arc::clone(&storage) as Arc<_>, schema(), props());
        writer.append(&batch(&["a", "b"], &[1, 2])).expect("first");
        writer.append(&batch(&["c"], &[3])).expect("second");
        assert!(writer.finish().expect("finish"), "a file was written");

        let keys: Vec<String> = storage.snapshot().into_iter().map(|(k, _)| k).collect();
        assert_eq!(keys, vec![uri.to_string()]);

        let bytes = storage.read_file(uri).expect("read back");
        let builder =
            ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes)).expect("builder");
        assert_eq!(
            builder.metadata().num_row_groups(),
            2,
            "each append is flushed as its own row group"
        );
        let reader = builder.build().expect("reader");
        let rows: usize = reader.map(|b| b.expect("batch").num_rows()).sum();
        assert_eq!(rows, 3);
    }

    #[test]
    fn nothing_appended_writes_nothing() {
        let storage = Arc::new(InMemoryStorageBackend::new());
        let mut writer = SpooledParquetWriter::new(
            "gs://bucket/out/empty.parquet",
            Arc::clone(&storage) as Arc<_>,
            schema(),
            props(),
        );
        writer.append(&batch(&[], &[])).expect("empty batch");
        assert!(!writer.finish().expect("finish"));
        assert!(storage.snapshot().is_empty());
    }

    #[test]
    fn local_target_creates_parent_directories() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let path = tmp.path().join("nested/deeper/part.parquet");
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());

        let mut writer = SpooledParquetWriter::new(
            &path.to_string_lossy(),
            Arc::clone(&storage),
            schema(),
            props(),
        );
        writer.append(&batch(&["a"], &[1])).expect("append");
        assert!(writer.finish().expect("finish"));
        assert!(path.exists());
    }

    #[test]
    fn write_text_lands_at_the_exact_remote_key() {
        let storage = Arc::new(InMemoryStorageBackend::new());
        let uri = "s3://bucket/out/summary.tsv";
        write_text(uri, "a\tb\n1\t2\n", Arc::clone(&storage) as Arc<_>).expect("write");
        assert_eq!(storage.read_file(uri).expect("read"), b"a\tb\n1\t2\n");
    }
}
