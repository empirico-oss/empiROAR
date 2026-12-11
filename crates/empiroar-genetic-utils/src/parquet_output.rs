//! Shared parquet output for the crate's `sample_set_id`-partitioned tables.
//!
//! PCA, projection, and GRM all emit the same shape: one fully materialized
//! table per result kind, written as a single file under
//! `<output>/<kind>/sample_set_id=<id>/`. Each of the three shares one
//! write-mode preflight and `ArrowWriter` plumbing, through
//! [`empiroar_parquet::prepare_parquet_table`].
//!
//! The preflight is exposed separately from the write so a caller builds its
//! `RecordBatch` only once the write is known to happen: the sparse-GRM triplet
//! table sorts and copies `nnz` rows, which an `append-skip-existing` re-run
//! would otherwise materialize and discard.

use std::sync::Arc;

use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use empiroar_parquet::{
    prepare_parquet_table, ParquetWriteError, ParquetWriteOptions, PartitionedSchema,
    PreparedTableWrite, TableWrite, WriteOutcome,
};
use empiroar_storage::{partition_columns::SAMPLE_SET_ID, StorageBackend, WriteMode};

/// File name used for the single part file each of these tables writes.
///
/// Fixed rather than derived: these tables are written once per run, and
/// readers (including this crate's own projection reader) address the file by
/// this exact name.
const PART_FILE_NAME: &str = "part-00000000.parquet";

/// Apply write-mode policy to `<root>/<kind>/sample_set_id=<id>/`.
///
/// `Ok(None)` means `append-skip-existing` declined the write, so the caller
/// must not build its batch. `file_schema` is the in-file schema: `sample_set_id`
/// lives only in the Hive path for every table here, and declaring it in-file is
/// rejected.
pub(crate) fn prepare_sample_set_table(
    storage: &dyn StorageBackend,
    root: &str,
    kind: &str,
    sample_set_id: &str,
    write_mode: WriteMode,
    file_schema: Arc<Schema>,
) -> Result<Option<PreparedTableWrite>, ParquetWriteError> {
    let table = PartitionedSchema::from_file(file_schema, &[SAMPLE_SET_ID])?;
    prepare_parquet_table(
        storage,
        TableWrite {
            root,
            subdir: Some(kind),
            partition: &[(SAMPLE_SET_ID, Some(sample_set_id))],
            file_name: PART_FILE_NAME,
            write_mode,
        },
        &table,
    )
}

/// Encode `batch` into the prepared partition directory.
///
/// `batch` must match the schema the slot was prepared with; the writer rejects
/// a mismatch rather than projecting silently.
///
/// `options` is per-table rather than fixed here: GRM tunes its dictionary
/// allowlist to the two sample-ID columns (see `grm::output::grm_write_options`),
/// while PCA and projection have no cardinality knowledge to state and keep the
/// default.
pub(crate) fn write_prepared_sample_set_table(
    storage: &dyn StorageBackend,
    prepared: PreparedTableWrite,
    batch: &RecordBatch,
    options: &ParquetWriteOptions,
) -> Result<WriteOutcome, ParquetWriteError> {
    prepared.write(storage, std::slice::from_ref(batch), options)
}

/// Encode several batches into the prepared partition directory.
///
/// An empty slice writes a valid zero-row file, same as [`PreparedTableWrite::write`].
#[allow(dead_code)] // streaming table writer still calls this on non-local backends
pub(crate) fn write_prepared_sample_set_batches(
    storage: &dyn StorageBackend,
    prepared: PreparedTableWrite,
    batches: &[RecordBatch],
    options: &ParquetWriteOptions,
) -> Result<WriteOutcome, ParquetWriteError> {
    prepared.write(storage, batches, options)
}
