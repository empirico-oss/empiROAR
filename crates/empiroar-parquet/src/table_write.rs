//! [`write_parquet_table`] — one fully materialized result table, one file, one
//! partition directory.
//!
//! This is the missing primitive for the workspace's second write shape. The
//! high-volume streaming shape (GWAS, meta, pheno-assoc, convert, variant
//! filter) already has three mature shared homes: the staging/compaction engine
//! in `empiroar-results`, genotype-io's chrom-partition writer plus metadata
//! CAS, and [`crate::ParallelParquetSink`]. The "small table, fully in memory,
//! one file per partition" shape had none, so nine sites hand-rolled it.

use crate::error::ParquetWriteError;
use crate::options::ParquetWriteOptions;
use crate::schema::PartitionedSchema;
use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use empiroar_storage::{apply_write_mode, StorageBackend, WriteMode, WriteModeAction};
use parquet::arrow::ArrowWriter;
use std::sync::Arc;

/// Where one table write goes, and how it treats an existing partition.
#[derive(Debug, Clone)]
pub struct TableWrite<'a> {
    /// Dataset root, e.g. the `--output` path.
    pub root: &'a str,
    /// Optional sub-directory naming the result kind, e.g. `"scores"`.
    pub subdir: Option<&'a str>,
    /// Partition column values in emit order. `None` writes the Hive null
    /// sentinel. Segments are built (and validated) by the writer, so a caller
    /// cannot bypass partition-value encoding.
    pub partition: &'a [(&'a str, Option<&'a str>)],
    /// File name within the partition directory, e.g. `"part-00000000.parquet"`.
    /// Five naming conventions coexist in the workspace; callers pass the string
    /// they already build.
    pub file_name: &'a str,
    pub write_mode: WriteMode,
}

/// What a table write did.
///
/// `Skipped` makes [`WriteMode::AppendSkipExisting`] explicit at the call site
/// instead of an early `Ok(())` buried in a match arm.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WriteOutcome {
    Written {
        /// Full path of the file written.
        path: String,
        rows: usize,
        /// Encoded size of the parquet file.
        bytes: usize,
    },
    Skipped,
}

/// A partition directory that has cleared write-mode policy and is waiting for
/// its batches.
///
/// Handed out by [`prepare_parquet_table`] so a caller can defer building an
/// expensive `RecordBatch` until it knows the write will actually happen. It
/// owns its resolved destination rather than borrowing the
/// [`PartitionedSchema`], so it can be returned across a helper boundary.
#[derive(Debug, Clone)]
pub struct PreparedTableWrite {
    dir: String,
    file_name: String,
    /// The in-file schema every batch must match.
    physical: Arc<Schema>,
}

/// Resolve the destination directory and apply write-mode policy, without
/// touching any data.
///
/// `Ok(None)` is [`WriteMode::AppendSkipExisting`] declining the write: the
/// caller returns without building its batches. `Ok(Some(_))` means the
/// directory exists and is ready, so
/// [`PreparedTableWrite::write`] is the only remaining step.
///
/// Splitting the preflight out is what lets a caller whose batch is expensive
/// to materialize — the sparse GRM triplet table sorts and copies `nnz` rows —
/// pay for it only when the file is really written. [`write_parquet_table`] is
/// this plus `write`, so both paths share one policy and one encoder.
pub fn prepare_parquet_table(
    storage: &dyn StorageBackend,
    spec: TableWrite<'_>,
    table: &PartitionedSchema,
) -> Result<Option<PreparedTableWrite>, ParquetWriteError> {
    debug_assert!(
        table
            .partition_columns()
            .iter()
            .all(|column| table.physical().field_with_name(column).is_err()),
        "PartitionedSchema must not carry a partition column in its in-file schema"
    );

    let mut dir = spec.root.trim_end_matches('/').to_string();
    if let Some(subdir) = spec.subdir {
        dir = storage.join_path(&dir, subdir);
    }
    if !spec.partition.is_empty() {
        let partition_path = table.partition_path(spec.partition)?;
        dir = storage.join_path(&dir, &partition_path);
    } else {
        table.check_partition_values(spec.partition)?;
    }

    if apply_write_mode(storage, &dir, spec.write_mode)? == WriteModeAction::Skip {
        return Ok(None);
    }

    Ok(Some(PreparedTableWrite {
        dir,
        file_name: spec.file_name.to_string(),
        physical: table.physical().clone(),
    }))
}

impl PreparedTableWrite {
    /// Prepare a write to one exact file, applying no write-mode policy.
    ///
    /// `storage` is the backend to create the directory through, `dir` the
    /// directory the file lands in (a trailing slash is trimmed, matching
    /// what [`prepare_parquet_table`] does with its root), `file_name` the
    /// file within it, and `table` the schema whose in-file part the batches
    /// must match. `table` must be unpartitioned: the destination is one
    /// caller-chosen file, so a declared partition column would have no Hive
    /// path segment to land in and would be silently dropped — the
    /// constructor rejects one with a `debug_assert!` (mirroring
    /// [`prepare_parquet_table`]'s schema guard), which the tests exercise
    /// because they run in debug builds. The directory is created (a no-op
    /// on object stores) and the slot returned; write through [`Self::write`]
    /// or [`Self::write_named`] with the same encoder and options as every
    /// other table write.
    ///
    /// This is the internal "write this exact file" shape:
    /// [`prepare_parquet_table`] decides policy against a whole partition
    /// directory before a write is prepared, which is not what an internal
    /// caller managing its own per-file collision rules wants. Callers here
    /// manage their own collisions per file (a re-run replaces
    /// `dir/file_name`), so **the caller owns collision policy for the
    /// file**: siblings in `dir` — parquet or not — are never refused,
    /// skipped, or cleared by this write.
    pub fn exact_file(
        storage: &dyn StorageBackend,
        dir: &str,
        file_name: &str,
        table: &PartitionedSchema,
    ) -> Result<Self, ParquetWriteError> {
        debug_assert!(
            table.partition_columns().is_empty(),
            "exact_file writes one unpartitioned file"
        );
        let dir = dir.trim_end_matches('/');
        storage
            .create_dir_all(dir)
            .map_err(|source| ParquetWriteError::Storage {
                context: format!("create {dir}"),
                source,
            })?;
        Ok(Self {
            dir: dir.to_string(),
            file_name: file_name.to_string(),
            physical: table.physical().clone(),
        })
    }

    /// Directory the write-mode preflight prepared, with no trailing slash.
    pub fn directory(&self) -> &str {
        &self.dir
    }

    /// File name [`Self::write`] uses inside [`Self::directory`].
    pub fn file_name(&self) -> &str {
        &self.file_name
    }

    /// Encode `batches` into one parquet file in the prepared directory.
    ///
    /// Every batch's schema must equal the in-file schema of the
    /// [`PartitionedSchema`] this slot was prepared from; a mismatch is a loud
    /// failure rather than a silent projection. Together with
    /// [`PartitionedSchema`]'s constructors and
    /// [`prepare_parquet_table`]'s partition-column checks, that makes
    /// "partition column accidentally written in-file" impossible without an
    /// error. Stripping inside the writer was considered and declined: no
    /// caller holds logical batches, so every one of them would have to
    /// synthesize a constant N-row column purely for the writer to discard, and
    /// a non-constant column could then be dropped silently. See
    /// [`PartitionedSchema::to_physical_batch`] for the opt-in safe-stripping
    /// path.
    ///
    /// An empty `batches` slice writes a valid zero-row file. Callers that want
    /// no-file-if-empty check before calling.
    ///
    /// Consumes the slot, so it writes exactly one file. Use
    /// [`PreparedTableWrite::write_named`] for a partition that holds several.
    pub fn write(
        self,
        storage: &dyn StorageBackend,
        batches: &[RecordBatch],
        options: &ParquetWriteOptions,
    ) -> Result<WriteOutcome, ParquetWriteError> {
        self.write_named(storage, &self.file_name, batches, options)
    }

    /// Encode `batches` into `file_name` inside the prepared directory.
    ///
    /// Borrows the slot rather than consuming it, so **one** write-mode
    /// preflight can serve **many** files in the same partition. That is the
    /// tiled shape: a GRM `grm_part=<P>/` directory holds one file per row band.
    /// Going through [`write_parquet_table`] per band instead would re-run the
    /// preflight each time, and under [`WriteMode::Overwrite`] the second band's
    /// preflight would `remove_dir_all` the first band that was just written.
    ///
    /// `file_name` overrides the name the slot was prepared with (which only
    /// [`PreparedTableWrite::write`] uses). Callers writing several files are
    /// responsible for giving each a distinct name; this does not check, because
    /// the same name is a legitimate overwrite-in-place for a retry.
    pub fn write_named(
        &self,
        storage: &dyn StorageBackend,
        file_name: &str,
        batches: &[RecordBatch],
        options: &ParquetWriteOptions,
    ) -> Result<WriteOutcome, ParquetWriteError> {
        for batch in batches {
            if batch.schema() != self.physical {
                return Err(crate::error::SchemaError::BatchSchemaMismatch {
                    expected: format!("{:?}", self.physical.fields()),
                    actual: format!("{:?}", batch.schema().fields()),
                }
                .into());
            }
        }

        let props = options.build(&self.physical);
        let mut buffer: Vec<u8> = Vec::new();
        let mut rows = 0usize;
        {
            let mut writer = ArrowWriter::try_new(&mut buffer, self.physical.clone(), Some(props))?;
            for batch in batches {
                writer.write(batch)?;
                rows += batch.num_rows();
            }
            writer.close()?;
        }
        let bytes = buffer.len();

        let path = storage.join_path(&self.dir, file_name);
        storage
            .write_file(&path, buffer)
            .map_err(|source| ParquetWriteError::Storage {
                context: format!("write {path}"),
                source,
            })?;

        log::info!("Wrote parquet table: {path} ({rows} rows, {bytes} bytes)");
        Ok(WriteOutcome::Written { path, rows, bytes })
    }
}

/// Write `batches` as a single parquet file into one partition directory,
/// applying write-mode policy first.
///
/// [`prepare_parquet_table`] followed by [`PreparedTableWrite::write`], for
/// callers whose batches are already in hand and cheap to build. Note the
/// consequence of that order: the batch-vs-schema check happens *after* the
/// write-mode preflight, so a schema mismatch in a partition that
/// [`WriteMode::AppendSkipExisting`] skips is not reported.
///
/// Three name-based checks, all cheap, span the two phases:
///
/// 1. `spec.partition`'s column names, as a set, equal
///    `table.partition_columns()` — catching both a value for an undeclared
///    column and a declared column with no value.
/// 2. No partition column appears in `table.physical()` — guaranteed by
///    [`PartitionedSchema`]'s constructors, so this is a debug assertion.
/// 3. Every batch's schema equals `table.physical()`.
pub fn write_parquet_table(
    storage: &dyn StorageBackend,
    spec: TableWrite<'_>,
    table: &PartitionedSchema,
    batches: &[RecordBatch],
    options: &ParquetWriteOptions,
) -> Result<WriteOutcome, ParquetWriteError> {
    match prepare_parquet_table(storage, spec, table)? {
        None => Ok(WriteOutcome::Skipped),
        Some(prepared) => prepared.write(storage, batches, options),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::SchemaError;
    use crate::options::ParquetCompression;
    use arrow::array::{Float64Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use empiroar_storage::InMemoryStorageBackend;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use std::path::Path;
    use std::sync::Arc;

    fn file_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("sample_id", DataType::Utf8, false),
            Field::new("value", DataType::Float64, false),
        ]))
    }

    fn table() -> PartitionedSchema {
        PartitionedSchema::from_file(file_schema(), &["sample_set_id"]).unwrap()
    }

    fn batch() -> RecordBatch {
        RecordBatch::try_new(
            file_schema(),
            vec![
                Arc::new(StringArray::from(vec!["s1", "s2"])),
                Arc::new(Float64Array::from(vec![1.5, 2.5])),
            ],
        )
        .unwrap()
    }

    fn spec<'a>(partition: &'a [(&'a str, Option<&'a str>)], mode: WriteMode) -> TableWrite<'a> {
        TableWrite {
            root: "/out",
            subdir: Some("scores"),
            partition,
            file_name: "part-00000000.parquet",
            write_mode: mode,
        }
    }

    #[test]
    fn writes_one_file_into_the_hive_partition_directory() {
        let storage = InMemoryStorageBackend::new();
        let partition = [("sample_set_id", Some("EUR"))];

        let outcome = write_parquet_table(
            &storage,
            spec(&partition, WriteMode::ErrorIfExists),
            &table(),
            &[batch()],
            &ParquetWriteOptions::default(),
        )
        .unwrap();

        let WriteOutcome::Written { path, rows, bytes } = outcome else {
            panic!("expected Written, got {outcome:?}");
        };
        assert_eq!(path, "/out/scores/sample_set_id=EUR/part-00000000.parquet");
        assert_eq!(rows, 2);
        assert!(bytes > 0);
        assert_eq!(storage.read_file(&path).unwrap().len(), bytes);
    }

    #[test]
    fn written_file_round_trips_with_the_declared_schema() {
        let storage = InMemoryStorageBackend::new();
        let partition = [("sample_set_id", Some("EUR"))];
        write_parquet_table(
            &storage,
            spec(&partition, WriteMode::ErrorIfExists),
            &table(),
            &[batch()],
            &ParquetWriteOptions::default(),
        )
        .unwrap();

        let bytes = storage
            .read_file("/out/scores/sample_set_id=EUR/part-00000000.parquet")
            .unwrap();
        let mut reader = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes))
            .unwrap()
            .build()
            .unwrap();
        let read = reader.next().unwrap().unwrap();
        assert_eq!(read.schema(), file_schema(), "no injected schema metadata");
        assert_eq!(read, batch(), "values survive ZSTD + derived encodings");
    }

    #[test]
    fn null_partition_value_uses_the_hive_sentinel() {
        let storage = InMemoryStorageBackend::new();
        let partition = [("sample_set_id", None)];

        let outcome = write_parquet_table(
            &storage,
            spec(&partition, WriteMode::ErrorIfExists),
            &table(),
            &[batch()],
            &ParquetWriteOptions::default(),
        )
        .unwrap();

        assert!(matches!(
            outcome,
            WriteOutcome::Written { ref path, .. }
                if path == "/out/scores/sample_set_id=__HIVE_DEFAULT_PARTITION__/part-00000000.parquet"
        ));
    }

    #[test]
    fn illegal_partition_value_is_rejected_before_writing() {
        let storage = InMemoryStorageBackend::new();
        let partition = [("sample_set_id", Some("a=b"))];

        let err = write_parquet_table(
            &storage,
            spec(&partition, WriteMode::ErrorIfExists),
            &table(),
            &[batch()],
            &ParquetWriteOptions::default(),
        )
        .unwrap_err();

        assert!(err.is_invalid_partition_value(), "got {err:?}");
        assert!(storage.snapshot().is_empty(), "nothing was written");
    }

    #[test]
    fn partition_values_must_match_the_declared_columns() {
        let storage = InMemoryStorageBackend::new();
        let partition = [("sampleset_id", Some("EUR"))];

        let err = write_parquet_table(
            &storage,
            spec(&partition, WriteMode::ErrorIfExists),
            &table(),
            &[batch()],
            &ParquetWriteOptions::default(),
        )
        .unwrap_err();

        assert!(
            matches!(
                err,
                ParquetWriteError::Schema(SchemaError::PartitionColumnSetMismatch { .. })
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn batch_schema_must_equal_the_declared_file_schema() {
        let storage = InMemoryStorageBackend::new();
        let partition = [("sample_set_id", Some("EUR"))];
        let other = Arc::new(Schema::new(vec![Field::new(
            "sample_id",
            DataType::Utf8,
            false,
        )]));
        let stray = RecordBatch::try_new(
            other,
            vec![Arc::new(StringArray::from(vec!["s1", "s2"])) as _],
        )
        .unwrap();

        let err = write_parquet_table(
            &storage,
            spec(&partition, WriteMode::ErrorIfExists),
            &table(),
            &[stray],
            &ParquetWriteOptions::default(),
        )
        .unwrap_err();

        assert!(
            err.to_string()
                .contains("batch schema does not match declared file schema"),
            "message: {err}"
        );
    }

    #[test]
    fn a_partition_column_cannot_be_declared_in_the_file_schema() {
        // The bug class this replaces: a column written both in the path and in
        // the file. Rejected at declaration time.
        let logical = Arc::new(Schema::new(vec![
            Field::new("sample_set_id", DataType::Utf8, false),
            Field::new("value", DataType::Float64, false),
        ]));
        assert!(matches!(
            PartitionedSchema::from_file(logical, &["sample_set_id"]).unwrap_err(),
            SchemaError::PartitionColumnInFileSchema { .. }
        ));
    }

    #[test]
    fn write_mode_policy_is_honored() {
        let storage = InMemoryStorageBackend::new();
        let partition = [("sample_set_id", Some("EUR"))];
        let options = ParquetWriteOptions::default();
        write_parquet_table(
            &storage,
            spec(&partition, WriteMode::ErrorIfExists),
            &table(),
            &[batch()],
            &options,
        )
        .unwrap();

        let err = write_parquet_table(
            &storage,
            spec(&partition, WriteMode::ErrorIfExists),
            &table(),
            &[batch()],
            &options,
        )
        .unwrap_err();
        assert!(
            matches!(err, ParquetWriteError::WriteMode(_)),
            "got {err:?}"
        );

        assert_eq!(
            write_parquet_table(
                &storage,
                spec(&partition, WriteMode::AppendSkipExisting),
                &table(),
                &[batch()],
                &options,
            )
            .unwrap(),
            WriteOutcome::Skipped
        );

        assert!(matches!(
            write_parquet_table(
                &storage,
                spec(&partition, WriteMode::Overwrite),
                &table(),
                &[batch()],
                &options,
            )
            .unwrap(),
            WriteOutcome::Written { .. }
        ));
    }

    #[test]
    fn prepare_yields_nothing_when_skip_existing_should_skip() {
        let storage = InMemoryStorageBackend::new();
        let partition = [("sample_set_id", Some("EUR"))];
        write_parquet_table(
            &storage,
            spec(&partition, WriteMode::ErrorIfExists),
            &table(),
            &[batch()],
            &ParquetWriteOptions::default(),
        )
        .unwrap();
        let before = storage
            .read_file("/out/scores/sample_set_id=EUR/part-00000000.parquet")
            .unwrap();

        let prepared = prepare_parquet_table(
            &storage,
            spec(&partition, WriteMode::AppendSkipExisting),
            &table(),
        )
        .unwrap();

        assert!(
            prepared.is_none(),
            "a skipped partition must not hand back a write slot"
        );
        assert_eq!(
            storage
                .read_file("/out/scores/sample_set_id=EUR/part-00000000.parquet")
                .unwrap(),
            before,
            "the existing file is untouched"
        );
    }

    #[test]
    fn prepared_slot_writes_the_same_file_as_the_eager_writer() {
        let storage = InMemoryStorageBackend::new();
        let partition = [("sample_set_id", Some("EUR"))];

        let outcome = prepare_parquet_table(
            &storage,
            spec(&partition, WriteMode::ErrorIfExists),
            &table(),
        )
        .unwrap()
        .expect("an absent partition must hand back a write slot")
        .write(&storage, &[batch()], &ParquetWriteOptions::default())
        .unwrap();

        let WriteOutcome::Written { path, rows, bytes } = outcome else {
            panic!("expected Written, got {outcome:?}");
        };
        assert_eq!(path, "/out/scores/sample_set_id=EUR/part-00000000.parquet");
        assert_eq!(rows, 2);
        assert_eq!(storage.read_file(&path).unwrap().len(), bytes);
    }

    /// The tiled shape: one preflight, many files in the one partition.
    #[test]
    fn write_named_puts_many_files_in_one_prepared_partition() {
        let storage = InMemoryStorageBackend::new();
        let partition = [("sample_set_id", Some("EUR"))];
        let options = ParquetWriteOptions::default();

        let slot =
            prepare_parquet_table(&storage, spec(&partition, WriteMode::Overwrite), &table())
                .unwrap()
                .expect("an absent partition must hand back a write slot");

        for name in ["band-000000000000.parquet", "band-000000001024.parquet"] {
            let outcome = slot
                .write_named(&storage, name, &[batch()], &options)
                .unwrap();
            assert!(matches!(
                outcome,
                WriteOutcome::Written { ref path, rows: 2, .. }
                    if path == &format!("/out/scores/sample_set_id=EUR/{name}")
            ));
        }

        let mut written: Vec<String> = storage
            .snapshot()
            .into_iter()
            .map(|(path, _)| path)
            .collect();
        written.sort();
        assert_eq!(
            written,
            vec![
                "/out/scores/sample_set_id=EUR/band-000000000000.parquet".to_string(),
                "/out/scores/sample_set_id=EUR/band-000000001024.parquet".to_string(),
            ],
            "both bands survive: the preflight ran once, not once per band"
        );
    }

    /// The regression `write_named` exists to prevent. Routing each band through
    /// the eager writer re-runs the preflight, and `Overwrite` then deletes the
    /// partition — including the bands already written.
    #[test]
    fn eager_writer_per_band_would_destroy_earlier_bands() {
        let storage = InMemoryStorageBackend::new();
        let partition = [("sample_set_id", Some("EUR"))];
        let options = ParquetWriteOptions::default();

        for name in ["band-000000000000.parquet", "band-000000001024.parquet"] {
            write_parquet_table(
                &storage,
                TableWrite {
                    root: "/out",
                    subdir: Some("scores"),
                    partition: &partition,
                    file_name: name,
                    write_mode: WriteMode::Overwrite,
                },
                &table(),
                &[batch()],
                &options,
            )
            .unwrap();
        }

        assert_eq!(
            storage.snapshot().len(),
            1,
            "second Overwrite preflight wiped the first band -- this is why the \
             tiled path needs one prepared slot instead"
        );
    }

    /// `write` is `write_named` with the slot's own file name, so the two paths
    /// cannot drift into producing different bytes or different destinations.
    #[test]
    fn write_matches_write_named_with_the_prepared_name() {
        let storage = InMemoryStorageBackend::new();
        let options = ParquetWriteOptions::default();

        let via_named = prepare_parquet_table(
            &storage,
            spec(&[("sample_set_id", Some("A"))], WriteMode::Overwrite),
            &table(),
        )
        .unwrap()
        .unwrap()
        .write_named(&storage, "part-00000000.parquet", &[batch()], &options)
        .unwrap();

        let via_write = prepare_parquet_table(
            &storage,
            spec(&[("sample_set_id", Some("B"))], WriteMode::Overwrite),
            &table(),
        )
        .unwrap()
        .unwrap()
        .write(&storage, &[batch()], &options)
        .unwrap();

        let (
            WriteOutcome::Written {
                rows: rn,
                bytes: bn,
                ..
            },
            WriteOutcome::Written {
                rows: rw,
                bytes: bw,
                ..
            },
        ) = (via_named, via_write)
        else {
            panic!("both writes should have happened");
        };
        assert_eq!((rn, bn), (rw, bw));
        assert_eq!(
            storage
                .read_file("/out/scores/sample_set_id=A/part-00000000.parquet")
                .unwrap(),
            storage
                .read_file("/out/scores/sample_set_id=B/part-00000000.parquet")
                .unwrap(),
            "identical bytes"
        );
    }

    /// The schema guard is on the shared encode path, so `write_named` enforces
    /// it too rather than only `write`.
    #[test]
    fn write_named_rejects_a_batch_that_is_not_the_file_schema() {
        let storage = InMemoryStorageBackend::new();
        let other = Arc::new(Schema::new(vec![Field::new(
            "sample_id",
            DataType::Utf8,
            false,
        )]));
        let stray = RecordBatch::try_new(
            other,
            vec![Arc::new(StringArray::from(vec!["s1", "s2"])) as _],
        )
        .unwrap();

        let err = prepare_parquet_table(
            &storage,
            spec(&[("sample_set_id", Some("EUR"))], WriteMode::Overwrite),
            &table(),
        )
        .unwrap()
        .unwrap()
        .write_named(
            &storage,
            "band-000000000000.parquet",
            &[stray],
            &ParquetWriteOptions::default(),
        )
        .unwrap_err();

        assert!(
            err.to_string()
                .contains("batch schema does not match declared file schema"),
            "message: {err}"
        );
    }

    #[test]
    fn prepare_rejects_an_illegal_partition_value_before_any_batch_exists() {
        let storage = InMemoryStorageBackend::new();
        let partition = [("sample_set_id", Some("a=b"))];

        let err = prepare_parquet_table(
            &storage,
            spec(&partition, WriteMode::ErrorIfExists),
            &table(),
        )
        .unwrap_err();

        assert!(err.is_invalid_partition_value(), "got {err:?}");
        assert!(storage.snapshot().is_empty(), "nothing was written");
    }

    #[test]
    fn compression_is_configurable_and_shrinks_output() {
        let storage = InMemoryStorageBackend::new();
        // Distinct values, so the win comes from the codec rather than from
        // dictionary encoding collapsing a constant column.
        let ids: Vec<String> = (0..4096).map(|i| format!("sample-{i:08}")).collect();
        let repetitive = RecordBatch::try_new(
            file_schema(),
            vec![
                Arc::new(StringArray::from(ids)),
                Arc::new(Float64Array::from(
                    (0..4096).map(|i| i as f64 / 8.0).collect::<Vec<f64>>(),
                )),
            ],
        )
        .unwrap();

        let uncompressed_partition = [("sample_set_id", Some("RAW"))];
        let raw = write_parquet_table(
            &storage,
            spec(&uncompressed_partition, WriteMode::Overwrite),
            &table(),
            std::slice::from_ref(&repetitive),
            &ParquetWriteOptions::default().with_compression(ParquetCompression::Uncompressed),
        )
        .unwrap();
        let zstd_partition = [("sample_set_id", Some("ZSTD"))];
        let compressed = write_parquet_table(
            &storage,
            spec(&zstd_partition, WriteMode::Overwrite),
            &table(),
            &[repetitive],
            &ParquetWriteOptions::default(),
        )
        .unwrap();

        let (WriteOutcome::Written { bytes: raw, .. }, WriteOutcome::Written { bytes: zstd, .. }) =
            (raw, compressed)
        else {
            panic!("both writes should have happened");
        };
        assert!(zstd < raw, "zstd {zstd} should beat uncompressed {raw}");
    }

    #[test]
    fn multiple_batches_become_one_file() {
        let storage = InMemoryStorageBackend::new();
        let partition = [("sample_set_id", Some("EUR"))];

        let outcome = write_parquet_table(
            &storage,
            spec(&partition, WriteMode::ErrorIfExists),
            &table(),
            &[batch(), batch()],
            &ParquetWriteOptions::default(),
        )
        .unwrap();

        assert!(matches!(outcome, WriteOutcome::Written { rows: 4, .. }));
        assert_eq!(storage.snapshot().len(), 1);
    }

    #[test]
    fn unpartitioned_tables_write_straight_into_the_root() {
        let storage = InMemoryStorageBackend::new();
        let unpartitioned = PartitionedSchema::from_file(file_schema(), &[]).unwrap();

        let outcome = write_parquet_table(
            &storage,
            TableWrite {
                root: "/out/",
                subdir: None,
                partition: &[],
                file_name: "clumps.parquet",
                write_mode: WriteMode::Overwrite,
            },
            &unpartitioned,
            &[batch()],
            &ParquetWriteOptions::default(),
        )
        .unwrap();

        assert!(matches!(
            outcome,
            WriteOutcome::Written { ref path, .. } if path == "/out/clumps.parquet"
        ));
    }

    /// Fails the occupancy probe used by write-mode preflight; other operations
    /// use real in-memory storage so a failed probe cannot silently publish output.
    struct FailingListBackend {
        inner: InMemoryStorageBackend,
    }

    impl FailingListBackend {
        fn new() -> Self {
            Self {
                inner: InMemoryStorageBackend::new(),
            }
        }
    }

    type StorageResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

    impl StorageBackend for FailingListBackend {
        fn list_directory(&self, path: &str) -> StorageResult<Vec<String>> {
            Err(format!("simulated listing failure for {path}").into())
        }

        fn write_file(&self, _path: &str, _data: Vec<u8>) -> StorageResult<()> {
            // Catch attempted writes even if no file would be published.
            panic!("write-mode preflight must stop before writing")
        }
        fn remove_dir_all(&self, path: &str) -> StorageResult<()> {
            self.inner.remove_dir_all(path)
        }
        fn remove_file(&self, path: &str) -> StorageResult<()> {
            self.inner.remove_file(path)
        }

        fn exists(&self, path: &str) -> StorageResult<bool> {
            self.inner.exists(path)
        }
        fn is_directory(&self, path: &str) -> StorageResult<bool> {
            self.inner.is_directory(path)
        }
        fn create_dir_all(&self, path: &str) -> StorageResult<()> {
            self.inner.create_dir_all(path)
        }
        fn supports_exact_file_removal(&self) -> bool {
            self.inner.supports_exact_file_removal()
        }
        fn read_file(&self, path: &str) -> StorageResult<Vec<u8>> {
            self.inner.read_file(path)
        }
        fn copy_file_to_local(
            &self,
            source_path: &str,
            destination_path: &Path,
        ) -> StorageResult<()> {
            self.inner.copy_file_to_local(source_path, destination_path)
        }
        fn file_exists(&self, path: &str) -> StorageResult<bool> {
            self.inner.file_exists(path)
        }
        fn has_parquet_files(&self, path: &str) -> StorageResult<bool> {
            // In-memory occupancy checks bypass list_directory, unlike the local
            // backend's fail-closed listing adapter, so inject the failure here.
            Err(format!("simulated listing failure for {path}").into())
        }
        fn join_path(&self, base: &str, component: &str) -> String {
            self.inner.join_path(base, component)
        }
        fn list_all_objects_with_prefix(&self, prefix: &str) -> StorageResult<Vec<String>> {
            self.inner.list_all_objects_with_prefix(prefix)
        }
    }

    /// A failed occupancy listing must fail every write mode and publish nothing.
    #[test]
    fn write_parquet_table_surfaces_an_occupancy_listing_failure_to_the_caller() {
        let dir = "/out/scores/sample_set_id=EUR";
        for mode in [
            WriteMode::ErrorIfExists,
            WriteMode::Overwrite,
            WriteMode::AppendSkipExisting,
        ] {
            let storage = FailingListBackend::new();
            let partition = [("sample_set_id", Some("EUR"))];

            let err = write_parquet_table(
                &storage,
                spec(&partition, mode),
                &table(),
                &[batch()],
                &ParquetWriteOptions::default(),
            )
            .expect_err(&format!(
                "mode {mode}: a failed occupancy listing must surface to the caller"
            ));

            match err {
                ParquetWriteError::WriteMode(empiroar_storage::WriteModeError::Storage {
                    context,
                    source,
                }) => {
                    assert_eq!(context, format!("stat {dir}"), "mode {mode}");
                    assert!(
                        source.to_string().contains("simulated listing failure"),
                        "mode {mode}: got {source}"
                    );
                }
                other => panic!("mode {mode}: expected write-mode Storage, got {other:?}"),
            }
            assert!(
                storage.inner.snapshot().is_empty(),
                "mode {mode}: nothing may be written"
            );
        }
    }

    /// The internal shape [`PreparedTableWrite::exact_file`] exists for: one
    /// file in a directory the caller already manages, where no write-mode
    /// policy may run — the resource-profile series beside run metadata and
    /// logs, a WGR cache directory holding one file per block, an LD-clump
    /// unit beside other units' files. Siblings must survive, and re-writing
    /// must replace exactly the named file.
    #[test]
    fn exact_file_replaces_only_the_target_among_siblings() {
        // Decode a written target back to (sample_id, value) rows in file
        // order, so the test asserts on content rather than on path names
        // and byte lengths alone.
        fn decoded_rows(storage: &InMemoryStorageBackend, path: &str) -> Vec<(String, f64)> {
            let file = storage.read_file(path).unwrap();
            let reader = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(file))
                .unwrap()
                .build()
                .unwrap();
            let mut rows = Vec::new();
            for batch in reader {
                let batch = batch.unwrap();
                let ids = batch
                    .column_by_name("sample_id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap();
                let values = batch
                    .column_by_name("value")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap();
                for row in 0..batch.num_rows() {
                    rows.push((ids.value(row).to_string(), values.value(row)));
                }
            }
            rows
        }

        let storage = InMemoryStorageBackend::new();
        // A populated directory: a parquet sibling, a non-parquet sibling
        // (run metadata), and a stale copy of the target a re-run replaces.
        storage
            .write_file("/out/sibling.parquet", b"sibling".to_vec())
            .unwrap();
        storage
            .write_file("/out/metadata.jsonl", b"metadata".to_vec())
            .unwrap();
        storage
            .write_file("/out/target.parquet", b"stale".to_vec())
            .unwrap();
        let unpartitioned = PartitionedSchema::from_file(file_schema(), &[]).unwrap();

        let first =
            PreparedTableWrite::exact_file(&storage, "/out", "target.parquet", &unpartitioned)
                .unwrap()
                .write(&storage, &[batch()], &ParquetWriteOptions::default())
                .unwrap();

        let WriteOutcome::Written {
            path, rows, bytes, ..
        } = first
        else {
            panic!("expected Written, got {first:?}");
        };
        assert_eq!(path, "/out/target.parquet");
        assert_eq!(rows, 2);
        // The target was replaced rather than written beside: it now holds
        // the encoded table, not the stale bytes.
        assert_eq!(storage.read_file(&path).unwrap().len(), bytes);
        assert_ne!(storage.read_file(&path).unwrap(), b"stale");
        // Decoding confirms the first write's rows are what replaced the
        // stale bytes — a length change alone would not prove that.
        assert_eq!(
            decoded_rows(&storage, &path),
            vec![("s1".to_string(), 1.5), ("s2".to_string(), 2.5)],
            "the first write put its own two rows into the target"
        );
        // Both siblings survive untouched — parquet and not.
        assert_eq!(
            storage.read_file("/out/sibling.parquet").unwrap(),
            b"sibling"
        );
        assert_eq!(
            storage.read_file("/out/metadata.jsonl").unwrap(),
            b"metadata"
        );

        // The second write carries distinct values, so decoding the target
        // afterwards can tell the three outcomes apart: replacement (exactly
        // these four rows), a stale target (the first write's two rows), or
        // an append onto the first write (six rows).
        let replacement = RecordBatch::try_new(
            file_schema(),
            vec![
                Arc::new(StringArray::from(vec!["s3", "s4"])),
                Arc::new(Float64Array::from(vec![3.5, 4.5])),
            ],
        )
        .unwrap();
        PreparedTableWrite::exact_file(&storage, "/out", "target.parquet", &unpartitioned)
            .unwrap()
            .write(
                &storage,
                &[batch(), replacement],
                &ParquetWriteOptions::default(),
            )
            .unwrap();

        // Replacement, proven by content: exactly the second write's four
        // rows — not 2 (the first write's file left in place) and not 6
        // (the writer appending to the previous file).
        assert_eq!(
            decoded_rows(&storage, "/out/target.parquet"),
            vec![
                ("s1".to_string(), 1.5),
                ("s2".to_string(), 2.5),
                ("s3".to_string(), 3.5),
                ("s4".to_string(), 4.5),
            ],
            "the second write replaced the first write's rows exactly"
        );
        assert_eq!(
            storage.read_file("/out/sibling.parquet").unwrap(),
            b"sibling"
        );
        assert_eq!(
            storage.read_file("/out/metadata.jsonl").unwrap(),
            b"metadata"
        );
        let mut names: Vec<String> = storage
            .snapshot()
            .into_iter()
            .map(|(path, _)| path)
            .collect();
        names.sort();
        assert_eq!(
            names,
            vec![
                "/out/metadata.jsonl".to_string(),
                "/out/sibling.parquet".to_string(),
                "/out/target.parquet".to_string(),
            ],
            "no policy ran, so nothing but the target was touched"
        );
    }

    /// The unpartitioned half of the exact-file contract. A partitioned
    /// schema names Hive segments this shape cannot honor — the destination
    /// is one caller-chosen file, so the segments would be silently dropped
    /// and the file would land in `dir` itself. The constructor refuses that
    /// misuse in debug, mirroring [`prepare_parquet_table`]'s own schema
    /// guard; the test is `debug_assertions`-gated because the guard is.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "exact_file writes one unpartitioned file")]
    fn exact_file_rejects_a_partitioned_table_in_debug() {
        let storage = InMemoryStorageBackend::new();
        // The module's shared `table()` fixture is the partitioned misuse.
        PreparedTableWrite::exact_file(&storage, "/out", "target.parquet", &table())
            .expect("a partitioned table must not hand back a write slot");
    }

    /// The constructor owns making the directory exist (a no-op on object
    /// stores) and normalizes a trailing slash, so the slot's directory
    /// matches what [`prepare_parquet_table`] would have produced.
    #[test]
    fn exact_file_creates_a_missing_directory_and_normalizes_a_trailing_slash() {
        let storage = InMemoryStorageBackend::new();
        let unpartitioned = PartitionedSchema::from_file(file_schema(), &[]).unwrap();

        let slot = PreparedTableWrite::exact_file(
            &storage,
            "/fresh/nested/",
            "series.parquet",
            &unpartitioned,
        )
        .unwrap();
        assert_eq!(slot.directory(), "/fresh/nested");
        assert_eq!(slot.file_name(), "series.parquet");

        let outcome = slot
            .write(&storage, &[batch()], &ParquetWriteOptions::default())
            .unwrap();

        assert!(matches!(
            outcome,
            WriteOutcome::Written { ref path, rows: 2, .. }
                if path == "/fresh/nested/series.parquet"
        ));
    }
}
