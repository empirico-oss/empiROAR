//! Per-partition merge of staged parquet files into one published leaf.
//!
//! Staging files are encoded cheaply. This module re-encodes every batch with
//! the record type's own writer properties on the way to durable storage.

use std::error::Error;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use arrow::array::ArrayRef;
use arrow::compute::cast;
use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use log::{debug, warn};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::{EnabledStatistics, WriterProperties};

use empiroar_core::cancel::Cancelled;
use empiroar_parquet::{DictionaryPolicy, ParquetCompression, ParquetWriteOptions};
use empiroar_storage::StorageBackend;

use crate::compacted_file_name::CompactedFileName;
use crate::record::ArrowResultRecord;

use super::journal::PublicationJournal;
use super::writer::CancellationState;

/// Writer properties for a **staged** file, which is not the same artifact as the
/// final output and should not be encoded like one.
///
/// A staged file is written once by the background writer, read exactly once by
/// [`compact_partition`], and then unlinked. Nothing
/// ever queries it, so the two things the record type's own
/// [`ArrowResultRecord::writer_props`] buys — a small file on durable storage and
/// fast predicate pushdown — are both worthless here, while their cost (ZSTD
/// compression, dictionary construction, page statistics) is paid on the writer
/// thread that every `store_batch` funnels through.
///
/// So: LZ4 instead of ZSTD-3, no dictionary, no statistics. Measured on a
/// GWAS-shaped 10,000-row batch (20 columns, floats + ints + low-cardinality
/// strings), against the record type's real tuned properties including the
/// schema-derived `BYTE_STREAM_SPLIT` / `DELTA_BINARY_PACKED` encodings:
///
/// | staged-file properties              | size    | write   | read   |
/// |-------------------------------------|---------|---------|--------|
/// | record type's own (ZSTD-3 + dict)   | 1.00 MB | 5.21 ms | 1.27ms |
/// | this (LZ4, no dict, no stats)       | 1.24 MB | 1.87 ms | 1.06ms |
///
/// ~2.8x less writer-thread CPU per batch for 24% more transient local bytes
/// that are deleted seconds later. LZ4 rather than `UNCOMPRESSED` because the
/// bytes still cross a real filesystem: it is nearly as cheap as no compression
/// and keeps staging from inflating on a host where local disk is the scarce
/// resource (which is exactly why staging exists).
///
/// **This never reaches final output.** `compact_partition` re-encodes every
/// batch with `T::writer_props()` on the way to durable storage, so the final
/// file's compression, encodings, and statistics are unaffected — only the
/// throwaway intermediate changes. `cast_batch_to_schema` there already tolerates
/// a staged file whose column *types* differ; encoding was never part of the
/// contract between the two.
pub(super) fn staging_writer_props(schema: &Schema) -> WriterProperties {
    ParquetWriteOptions::default()
        .with_compression(ParquetCompression::Lz4)
        .with_dictionary(DictionaryPolicy::None)
        .with_statistics(EnabledStatistics::None)
        .build(schema)
}

/// Synthetic `chromosome` label for orphan-rescan compaction requests, which
/// span whatever partitions still had staged files at finalize regardless of
/// any chromosome dimension.
pub(super) const ORPHAN_RESCAN_LABEL: &str = "__orphan_rescan__";

pub(super) fn cast_batch_to_schema(
    batch: &RecordBatch,
    target_schema: &Arc<Schema>,
) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
    let source_schema = batch.schema();
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(target_schema.fields().len());

    for target_field in target_schema.fields() {
        let col_idx = source_schema.index_of(target_field.name())?;
        let array = batch.column(col_idx);

        if array.data_type() == target_field.data_type() {
            columns.push(array.clone());
        } else {
            columns.push(cast(array, target_field.data_type())?);
        }
    }

    Ok(RecordBatch::try_new(target_schema.clone(), columns)?)
}

/// `BufWriter` capacity for the local compacted file.
///
/// This bounds only the bytes waiting on a `write` syscall. It is not the
/// row-group bound. `ArrowWriter` still keeps the in-progress row group's
/// encoded pages in its default in-memory page store until that group
/// flushes. The reader emits its default batch (1,024 rows), so one staged
/// row group becomes several `write` calls.
pub(super) const COMPACT_WRITE_BUFFER_BYTES: usize = 256 * 1024;

/// Compact a single partition's batch files into one parquet file.
///
/// `file_name` names the target leaf inside the partition directory. If
/// that leaf already exists (a previous compaction, or a re-run with the
/// same name), this merges it with the new staging files; every *other*
/// leaf in the partition is neither read nor modified. Each source file
/// is read one batch at a time into a local sibling; the batch is dropped
/// before the next is decoded. The finished file is published through
/// [`StorageBackend::copy_file_from_local`], whose production adapters bound
/// the upload buffer. Holding every batch plus a `Vec<u8>` of the encoded
/// file is what made a chromosome finalize eligible for an external SIGKILL.
///
/// All batches are written using `file_schema`, the in-file schema the
/// repository was constructed with. Batches from older files whose column
/// types differ are cast to match. A file with extra columns is projected
/// down by name; a file missing a configured column errors. Writer
/// properties stay `T::writer_props()`, including its row-group size.
pub(super) fn compact_partition<T: ArrowResultRecord>(
    staging_partition_dir: &Path,
    partition_key: &str,
    final_output_dir: &str,
    final_storage: &Arc<dyn StorageBackend>,
    cancelled: &CancellationState,
    publication_journal: &PublicationJournal,
    file_schema: &Arc<Schema>,
    file_name: &CompactedFileName,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    check_not_cancelled(cancelled)?;
    // Read batch files IN ORDER (filenames are sequential).
    let mut batch_files: Vec<_> = fs::read_dir(staging_partition_dir)?
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.path()
                .extension()
                .map(|ext| ext == "parquet")
                .unwrap_or(false)
        })
        .collect();

    if batch_files.is_empty() {
        debug!("No batch files found in partition: {}", partition_key);
        return Ok(());
    }

    // Sort by filename to maintain order.
    batch_files.sort_by_key(|e| e.file_name());

    debug!(
        "Compacting {} batch files for partition {}",
        batch_files.len(),
        partition_key
    );

    let final_path = file_name.path(final_output_dir, partition_key);
    // The local sibling is always `data.parquet.tmp`, whatever the
    // published leaf is named: it is local-only scratch, and the
    // `.parquet.tmp` extension keeps it out of the batch scan above and
    // the orphan rescan alike. It lives next to the staged batches so
    // the journal and the upload read a local file, never a `Vec`.
    let compacted_tmp = staging_partition_dir.join("data.parquet.tmp");
    let previous_local = staging_partition_dir.join("previous.parquet");
    let _ = fs::remove_file(&compacted_tmp);
    let _ = fs::remove_file(&previous_local);

    check_not_cancelled(cancelled)?;
    let had_previous = final_storage.file_exists(&final_path)?;
    if had_previous {
        check_not_cancelled(cancelled)?;
        debug!(
            "Merging with existing final file for partition {} (re-compaction)",
            partition_key
        );
        final_storage.copy_file_to_local(&final_path, &previous_local)?;
    }

    let props = T::writer_props();
    let mut wrote_rows = false;
    let encode_result = (|| -> Result<(), Box<dyn Error + Send + Sync>> {
        check_not_cancelled(cancelled)?;
        let file = File::create(&compacted_tmp)?;
        let sink = BufWriter::with_capacity(COMPACT_WRITE_BUFFER_BYTES, file);
        let mut writer = ArrowWriter::try_new(sink, file_schema.clone(), Some(props))?;

        if had_previous {
            wrote_rows |=
                write_parquet_file_into(&previous_local, &mut writer, file_schema, cancelled)?;
        }
        for entry in &batch_files {
            wrote_rows |=
                write_parquet_file_into(&entry.path(), &mut writer, file_schema, cancelled)?;
        }
        writer.close()?;
        Ok(())
    })();

    if let Err(error) = encode_result {
        let _ = fs::remove_file(&compacted_tmp);
        let _ = fs::remove_file(&previous_local);
        return Err(error);
    }
    if !wrote_rows {
        let _ = fs::remove_file(&compacted_tmp);
        let _ = fs::remove_file(&previous_local);
        warn!(
            "No records found in batch files for partition: {}",
            partition_key
        );
        return Ok(());
    }

    check_not_cancelled(cancelled)?;
    let previous_for_journal = had_previous.then_some(previous_local.as_path());
    publication_journal.capture(&final_path, previous_for_journal)?;
    check_not_cancelled(cancelled)?;
    if let Err(upload_error) = final_storage.copy_file_from_local(&compacted_tmp, &final_path) {
        let rollback = rollback_final_upload(final_storage, &final_path, previous_for_journal);
        let _ = fs::remove_file(&compacted_tmp);
        let _ = fs::remove_file(&previous_local);
        return Err(match rollback {
            Ok(()) => format!("final upload failed and was rolled back: {}", upload_error).into(),
            Err(rollback_error) => format!(
                "final upload failed: {}; final upload rollback failed: {}",
                upload_error, rollback_error
            )
            .into(),
        });
    }
    if cancelled.is_cancelled() {
        let rolled_back = cancel_after_upload(final_storage, &final_path, previous_for_journal);
        let _ = fs::remove_file(&compacted_tmp);
        let _ = fs::remove_file(&previous_local);
        return Err(rolled_back);
    }

    debug!("Wrote: {}", final_path);
    #[cfg(feature = "test-hooks")]
    hold_before_commit(partition_key, cancelled);
    let _ = fs::remove_file(&compacted_tmp);

    // Mark staging files as consumed. Atomic rename to `.consumed` is the
    // preferred path because subsequent compaction and orphan-rescan
    // passes filter on `.parquet`, so renamed files cannot be re-merged
    // and produce duplicate rows. If rename fails we fall back to
    // `remove_file`; if both fail we log a warning and continue rather
    // than fail the partition. `previous_local` stays until this loop
    // finishes so a cancel here can still restore the object the run found.
    for entry in &batch_files {
        if cancelled.is_cancelled() {
            let rolled_back = cancel_after_upload(final_storage, &final_path, previous_for_journal);
            let _ = fs::remove_file(&previous_local);
            return Err(rolled_back);
        }
        let original = entry.path();
        let consumed = original.with_extension("consumed");
        if let Err(rename_err) = fs::rename(&original, &consumed) {
            if let Err(remove_err) = fs::remove_file(&original) {
                warn!(
                    "Failed to mark staging file consumed (rename={}, remove={}): {}",
                    rename_err,
                    remove_err,
                    original.display()
                );
            }
        }
    }

    if cancelled.is_cancelled() {
        let rolled_back = cancel_after_upload(final_storage, &final_path, previous_for_journal);
        let _ = fs::remove_file(&previous_local);
        return Err(rolled_back);
    }

    let _ = fs::remove_file(&previous_local);
    Ok(())
}

/// Stream one parquet file into `writer`, one row group at a time.
///
/// Returns whether any row was written. A batch whose schema differs from
/// `file_schema` is cast; a matching batch is written as read. The batch is
/// dropped before the next one is decoded.
pub(super) fn write_parquet_file_into<W: Write + Send>(
    path: &Path,
    writer: &mut ArrowWriter<W>,
    file_schema: &Arc<Schema>,
    cancelled: &CancellationState,
) -> Result<bool, Box<dyn Error + Send + Sync>> {
    check_not_cancelled(cancelled)?;
    let file = File::open(path)?;
    let mut reader = ParquetRecordBatchReaderBuilder::try_new(file)?.build()?;
    let mut wrote = false;
    loop {
        check_not_cancelled(cancelled)?;
        let Some(batch_result) = reader.next() else {
            break;
        };
        let batch = batch_result?;
        check_not_cancelled(cancelled)?;
        if batch.num_rows() == 0 {
            continue;
        }
        wrote = true;
        if batch.schema().fields() != file_schema.fields() {
            let cast_batch = cast_batch_to_schema(&batch, file_schema)?;
            writer.write(&cast_batch)?;
        } else {
            writer.write(&batch)?;
        }
    }
    Ok(wrote)
}

pub(super) fn check_not_cancelled(
    cancelled: &CancellationState,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    if cancelled.is_cancelled() {
        Err(Box::new(Cancelled))
    } else {
        Ok(())
    }
}

fn rollback_final_upload(
    final_storage: &Arc<dyn StorageBackend>,
    final_path: &str,
    previous_final: Option<&Path>,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    if let Some(previous) = previous_final {
        final_storage.copy_file_from_local(previous, final_path)
    } else {
        final_storage.remove_file(final_path)
    }
}

fn cancel_after_upload(
    final_storage: &Arc<dyn StorageBackend>,
    final_path: &str,
    previous_final: Option<&Path>,
) -> Box<dyn Error + Send + Sync> {
    match rollback_final_upload(final_storage, final_path, previous_final) {
        Ok(()) => Box::new(Cancelled),
        Err(error) => format!("final upload rollback failed after cancellation: {}", error).into(),
    }
}

/// Scan a staging directory for partition directories that still have parquet files.
pub(super) fn scan_staging_for_remaining_files(
    staging_dir: &Path,
) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
    let mut remaining_partitions = Vec::new();

    if !staging_dir.exists() {
        return Ok(remaining_partitions);
    }

    scan_partition_dir_recursive(staging_dir, "", &mut remaining_partitions)?;

    Ok(remaining_partitions)
}

/// Recursively scan for partition directories containing parquet files.
fn scan_partition_dir_recursive(
    dir: &Path,
    current_key: &str,
    remaining_partitions: &mut Vec<String>,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    if !dir.is_dir() {
        return Ok(());
    }

    let entries: Vec<_> = fs::read_dir(dir)?.filter_map(|e| e.ok()).collect();

    let has_parquet_files = entries.iter().any(|e| {
        e.path()
            .extension()
            .map(|ext| ext == "parquet")
            .unwrap_or(false)
    });

    if has_parquet_files && !current_key.is_empty() {
        remaining_partitions.push(current_key.to_string());
    }

    for entry in entries {
        let path = entry.path();
        if path.is_dir() {
            let dir_name = entry.file_name().to_string_lossy().to_string();
            if dir_name.contains('=') {
                let new_key = if current_key.is_empty() {
                    dir_name
                } else {
                    format!("{}/{}", current_key, dir_name)
                };
                scan_partition_dir_recursive(&path, &new_key, remaining_partitions)?;
            }
        }
    }

    Ok(())
}

/// Feature `test-hooks` only, and for SIGKILL tests only: names a
/// chromosome (any spelling) each of whose partition compactions waits right
/// after its leaf's atomic upload to the final path, before the staged
/// batches are marked consumed and before the journal entry is committed. A
/// sealed partition commits that entry when the compaction returns; an
/// unsealed one (compacted at finalize) at the run's journal discard. The
/// wait ends when the repository is cancelled, so a SIGTERM only releases
/// it.
#[cfg(feature = "test-hooks")]
const HOLD_BEFORE_COMMIT_ENV: &str = "EMPIROAR_TEST_HOLD_BEFORE_COMMIT";

#[cfg(feature = "test-hooks")]
fn hold_before_commit(partition_key: &str, cancelled: &CancellationState) {
    let Ok(held) = std::env::var(HOLD_BEFORE_COMMIT_ENV) else {
        return;
    };
    if !partition_is_on_chromosome(partition_key, &held) {
        return;
    }
    log::info!("Holding before committing {partition_key} until the repository is cancelled");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    while !cancelled.is_cancelled() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// Whether a hive partition key has a `chrom=` segment naming `chromosome`,
/// in any spelling. Built with tests too, so its test runs without
/// `test-hooks`; an ordinary build has no caller for it.
#[cfg(any(test, feature = "test-hooks"))]
fn partition_is_on_chromosome(partition_key: &str, chromosome: &str) -> bool {
    use empiroar_core::chromosome::canonical_or_given;
    let wanted = canonical_or_given(chromosome);
    partition_key
        .split('/')
        .filter_map(|segment| segment.strip_prefix("chrom="))
        .any(|chrom| canonical_or_given(chrom) == wanted)
}

#[cfg(test)]
mod hold_tests {
    use super::partition_is_on_chromosome;

    #[test]
    fn a_partition_matches_its_chromosome_in_any_spelling() {
        let key = "sample_set_id=pop0/phenotype_id=qt/chrom=chr2";
        assert!(partition_is_on_chromosome(key, "chr2"));
        assert!(partition_is_on_chromosome(key, "2"));
        assert!(partition_is_on_chromosome(
            "phenotype_id=qt/chrom=2",
            "chr2"
        ));
        assert!(!partition_is_on_chromosome(key, "chr21"));
        assert!(!partition_is_on_chromosome("phenotype_id=chr2", "chr2"));
    }
}
