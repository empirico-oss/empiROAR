//! Chromosome partition writers and part-file encoding.

use std::fs;
use std::io;
use std::sync::Arc;

use arrow::array::UInt32Array;
use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use empiroar_storage::{LocalStorageBackend, StorageBackend};
use parquet::arrow::arrow_writer::ArrowWriter as FileWriter;
use rayon::prelude::*;

use crate::genotype_parquet_write::GenotypeShardWriteOptions;
use empiroar_core::genetic_utils::ETXRoaringGenotype;

use super::dataset_metadata::{
    ChromPartitionWriteResult, ChromosomeFileMapping, DatasetCodingMetadata,
    ParquetFileWriteSummary,
};
use super::genotype_source::ParquetSerializingSource;
use super::genotype_sources::SliceGenotypeSource;
use super::metadata_io::{partition_err_to_io, storage_to_io_error, write_metadata_file};
use super::schema::make_genotypes_schema;
use super::VariantSource;

pub fn write_chrom_partitions_with_mappings(
    base_path: &str,
    chrom: &str,
    start_file_index: usize,
    schema: Arc<Schema>,
    source: &dyn VariantSource,
    options: &GenotypeShardWriteOptions,
) -> io::Result<ChromPartitionWriteResult> {
    write_chrom_partitions_with_mappings_with_storage(
        base_path,
        chrom,
        start_file_index,
        schema,
        source,
        options,
        &LocalStorageBackend::new(),
    )
}

pub fn write_chrom_partitions_with_mappings_with_storage(
    base_path: &str,
    chrom: &str,
    start_file_index: usize,
    schema: Arc<Schema>,
    source: &dyn VariantSource,
    options: &GenotypeShardWriteOptions,
    storage: &dyn StorageBackend,
) -> io::Result<ChromPartitionWriteResult> {
    let variants_per_chrom = source.get_variants_per_chrom(chrom);
    let rows_per_file = options.rows_per_batch * options.batches_per_file;
    let num_files = variants_per_chrom.div_ceil(rows_per_file);

    // Each file is a pure function of its `source_file_index`: it reads a
    // non-overlapping, file-aligned variant window and writes a
    // deterministically-named `part-{output_file_index}.parquet`. Nothing is
    // shared between iterations, so the files are produced concurrently. This
    // is the intra-chromosome parallel dimension: a single-chromosome
    // convert now fans out across cores instead of running on one. The global
    // rayon pool bounds total concurrency to the configured thread count, so
    // this composes with the per-chromosome `par_iter` in the convert runner
    // without oversubscription — and it caps peak memory (at most
    // `num_threads` file batches encode/compress at once).
    //
    // Determinism of successful output is independent of completion order:
    // file names are a pure function of the index, and the metadata writer
    // re-sorts `file_mappings` by (chrom, min_pos, file_path). Collecting into
    // `Result` short-circuits on the first error the reducer observes and
    // fails the whole write; when several files fail concurrently, *which*
    // error surfaces is not specified by rayon, but the write fails either way.
    let per_file: Vec<Option<ParquetFileWriteSummary>> = (0..num_files)
        .into_par_iter()
        .map(|local_file_idx| {
            empiroar_core::cancel::check_cancelled_io()?;
            let output_file_index = start_file_index + local_file_idx;
            write_parquet_file_with_summary_with_storage(
                base_path,
                chrom,
                output_file_index,
                local_file_idx,
                schema.clone(),
                source,
                options,
                storage,
            )
        })
        .collect::<io::Result<Vec<_>>>()?;

    let mut total_rows = 0;
    let mut files_written = 0;
    let mut file_mappings = Vec::new();
    for file_summary in per_file.into_iter().flatten() {
        total_rows += file_summary.rows_written;
        files_written += 1;
        file_mappings.push(ChromosomeFileMapping {
            chrom: chrom.to_string(),
            min_pos: file_summary.min_pos,
            max_pos: file_summary.max_pos,
            file_path: file_summary.relative_file_path,
            row_count: file_summary.rows_written,
        });
    }

    Ok(ChromPartitionWriteResult {
        rows_written: total_rows,
        files_written,
        // Every one of the `num_files` windows was assigned a part index, even
        // the ones that turned out empty and wrote nothing.
        indices_consumed: num_files,
        file_mappings,
    })
}

/// Write partitions for a single chromosome
pub fn write_chrom_partitions(
    base_path: &str,
    chrom: &str,
    start_file_index: usize,
    schema: Arc<Schema>,
    source: &dyn VariantSource,
    options: &GenotypeShardWriteOptions,
) -> io::Result<(usize, usize)> {
    let summary = write_chrom_partitions_with_mappings(
        base_path,
        chrom,
        start_file_index,
        schema,
        source,
        options,
    )?;
    Ok((summary.rows_written, summary.files_written))
}

/// Write a single Parquet file with N batches (row groups)
fn write_parquet_file_with_summary(
    base_path: &str,
    chrom: &str,
    output_file_index: usize,
    source_file_index: usize,
    schema: Arc<Schema>,
    source: &dyn VariantSource,
    options: &GenotypeShardWriteOptions,
) -> io::Result<Option<ParquetFileWriteSummary>> {
    write_parquet_file_with_summary_with_storage(
        base_path,
        chrom,
        output_file_index,
        source_file_index,
        schema,
        source,
        options,
        &LocalStorageBackend::new(),
    )
}

fn write_parquet_file_with_summary_with_storage(
    base_path: &str,
    chrom: &str,
    output_file_index: usize,
    source_file_index: usize,
    schema: Arc<Schema>,
    source: &dyn VariantSource,
    options: &GenotypeShardWriteOptions,
    storage: &dyn StorageBackend,
) -> io::Result<Option<ParquetFileWriteSummary>> {
    let batch_schema = schema.clone();
    let mut batches = (0..options.batches_per_file).map(move |group_idx| {
        let start = source_file_index * options.batches_per_file * options.rows_per_batch
            + group_idx * options.rows_per_batch;
        source.generate_batch(chrom, start, options.rows_per_batch, batch_schema.clone())
    });

    encode_part_file(
        base_path,
        chrom,
        output_file_index,
        schema,
        &mut batches,
        options,
        storage,
    )
}

/// Encode one `part-<N>.parquet` from a stream of record batches.
///
/// The single home for everything that defines a part file: the `chrom=<x>`
/// partition segment, the `part-<N>.parquet` name, the `pos` min/max scan that
/// feeds [`ChromosomeFileMapping`], the Parquet encode, the one
/// `storage.write_file` call, and the rule that a window contributing zero rows
/// writes **no file** and reports `Ok(None)`.
///
/// Batches are consumed lazily and written straight through to the encoder, so
/// at most one decoded batch is live at a time regardless of
/// `options.batches_per_file`. This matters for any source whose batches are
/// large: the previous shape collected all `batches_per_file` decoded batches
/// into a `Vec` and held them alive while the encoded buffer grew alongside,
/// multiplying peak memory by the batches-per-file factor.
///
/// Taking an iterator rather than pulling from a [`VariantSource`] by index is
/// what lets a random-access source (PLINK, an existing `.roar`) and a
/// sequential one share this routine.
///
/// The encoded file is still buffered whole before upload, because
/// [`StorageBackend::write_file`] takes an owned `Vec<u8>`.
pub fn encode_part_file(
    base_path: &str,
    chrom: &str,
    output_file_index: usize,
    schema: Arc<Schema>,
    batches: &mut dyn Iterator<Item = io::Result<RecordBatch>>,
    options: &GenotypeShardWriteOptions,
    storage: &dyn StorageBackend,
) -> io::Result<Option<ParquetFileWriteSummary>> {
    let chrom_segment =
        empiroar_storage::partition_encoding::build_partition_segment("chrom", chrom)
            .map_err(partition_err_to_io)?;
    let partition_dir = storage.join_path(base_path, &chrom_segment);
    storage
        .create_dir_all(&partition_dir)
        .map_err(storage_to_io_error)?;
    let file_path = storage.join_path(
        &partition_dir,
        &format!("part-{}.parquet", output_file_index),
    );

    let props = options.writer_properties();

    let mut total_rows = 0;
    let mut min_pos = u32::MAX;
    let mut max_pos = 0;

    let mut buffer = Vec::<u8>::new();
    {
        let mut writer = FileWriter::try_new(&mut buffer, schema.clone(), Some(props))
            .map_err(|e| io::Error::other(format!("Failed to create writer: {}", e)))?;

        empiroar_core::cancel::check_cancelled_io()?;
        for batch in batches {
            let batch = batch?;
            let batch_rows = batch.num_rows();
            total_rows += batch_rows;

            if batch_rows == 0 {
                continue;
            }

            let pos_column = batch.column_by_name("pos").ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "Missing 'pos' column")
            })?;
            let pos_array = pos_column
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Could not convert 'pos' column to UInt32Array",
                    )
                })?;
            for i in 0..pos_array.len() {
                let pos = pos_array.value(i);
                min_pos = min_pos.min(pos);
                max_pos = max_pos.max(pos);
            }

            writer
                .write(&batch)
                .map_err(|e| io::Error::other(format!("Failed to write batch: {}", e)))?;
        }
        empiroar_core::cancel::check_cancelled_io()?;

        if total_rows == 0 {
            // Drop the writer without finishing it: no footer, and no file is
            // written at all. An empty window must not leave a zero-row part
            // file behind, or the dataset gains a mapping-less file.
            return Ok(None);
        }

        writer
            .finish()
            .map_err(|e| io::Error::other(format!("Failed to finish writer: {}", e)))?;
    }
    empiroar_core::cancel::check_cancelled_io()?;
    storage
        .write_file(&file_path, buffer)
        .map_err(storage_to_io_error)?;
    empiroar_core::cancel::check_cancelled_io()?;

    let relative_file_path = format!("{}/part-{}.parquet", chrom_segment, output_file_index);
    Ok(Some(ParquetFileWriteSummary {
        rows_written: total_rows,
        min_pos: if min_pos == u32::MAX { 0 } else { min_pos },
        max_pos,
        relative_file_path,
    }))
}

/// Write a single Parquet file with N batches (row groups)
pub fn write_parquet_file(
    base_path: &str,
    chrom: &str,
    output_file_index: usize,
    source_file_index: usize,
    schema: Arc<Schema>,
    source: &dyn VariantSource,
    options: &GenotypeShardWriteOptions,
) -> io::Result<usize> {
    Ok(write_parquet_file_with_summary(
        base_path,
        chrom,
        output_file_index,
        source_file_index,
        schema,
        source,
        options,
    )?
    .map_or(0, |summary| summary.rows_written))
}

/// Writes all files in parallel across chromosomes and file indices
#[cfg_attr(
    feature = "otel",
    tracing::instrument(skip_all, name = "convert.write_partitions")
)]
pub fn write_all_partitions(
    base_path: &str,
    schema: Arc<Schema>,
    source: &dyn VariantSource,
    options: &GenotypeShardWriteOptions,
    num_threads: usize,
    description: &str,
    coding: DatasetCodingMetadata,
) -> io::Result<usize> {
    let rows_per_file = options.rows_per_batch * options.batches_per_file;

    println!("Writing partitions to {}", base_path);

    // Create base directory if it doesn't exist
    fs::create_dir_all(base_path)?;

    let work_items = empiroar_runtime::span_block!("convert.build_work_items", {
        let chromosomes = source.get_chromosomes();
        println!("  Chromosomes: {:?}", chromosomes);
        println!("  Rows per batch: {}", options.rows_per_batch);
        println!("  Batches per file: {}", options.batches_per_file);
        println!("  Using {} threads", num_threads);
        let mut items = Vec::new();
        for chrom in chromosomes {
            let variants_per_chrom = source.get_variants_per_chrom(&chrom);
            println!(
                "  Variants for chromosome {}: {}",
                chrom, variants_per_chrom
            );
            let num_files = variants_per_chrom.div_ceil(rows_per_file);
            println!("  Will write {} files for chromosome {}", num_files, &chrom);
            for file_index in 0..num_files {
                items.push((chrom.clone(), file_index));
            }
        }
        items
    });

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .unwrap();

    // Process all work items in parallel using the custom thread pool
    let total_rows = pool.install(|| {
        work_items
            .par_iter()
            .map(|(chrom, file_index)| {
                write_parquet_file(
                    base_path,
                    chrom,
                    *file_index,
                    *file_index,
                    schema.clone(),
                    source,
                    options,
                )
            })
            .try_reduce(|| 0, |a, b| Ok(a + b))
    })?;

    println!("Wrote {} total rows across all files", total_rows);

    empiroar_runtime::span_block!("convert.write_metadata", {
        write_metadata_file(base_path, source, total_rows, description, coding)?;
    });

    Ok(total_rows)
}

/// Internal function to write a slice of ETXRoaringGenotypes to a parquet dataset
///
/// This function is used internally by the genetic entity repository.
/// External users should use `ParquetGenotypeRepository::build_dataset()` builder pattern.
pub(crate) fn write_genotypes_to_parquet_dataset(
    genotypes: &[ETXRoaringGenotype],
    sample_ids: Vec<String>,
    output_path: &str,
    description: &str,
    rows_per_batch: Option<usize>,
    batches_per_file: Option<usize>,
    num_threads: Option<usize>,
    coding: DatasetCodingMetadata,
) -> io::Result<usize> {
    write_genotypes_to_parquet_dataset_filtered(
        genotypes,
        sample_ids,
        output_path,
        description,
        None, // No chromosome filter - include all chromosomes found
        rows_per_batch,
        batches_per_file,
        num_threads,
        coding,
    )
}

/// Internal function to write a slice of ETXRoaringGenotypes to a parquet dataset with optional chromosome filtering
///
/// This function is used internally by the genetic entity repository.
/// External users should use `ParquetGenotypeRepository::build_dataset()` builder pattern.
pub(crate) fn write_genotypes_to_parquet_dataset_filtered(
    genotypes: &[ETXRoaringGenotype],
    sample_ids: Vec<String>,
    output_path: &str,
    description: &str,
    chromosome_filter: Option<&[String]>,
    rows_per_batch: Option<usize>,
    batches_per_file: Option<usize>,
    num_threads: Option<usize>,
    coding: DatasetCodingMetadata,
) -> io::Result<usize> {
    // Create a SliceGenotypeSource from the genotypes with optional filtering
    let source = ParquetSerializingSource::new(SliceGenotypeSource::new_with_filter(
        genotypes,
        sample_ids,
        chromosome_filter,
    ));

    // Use defaults for optional parameters
    let write_options = GenotypeShardWriteOptions {
        rows_per_batch: rows_per_batch.unwrap_or(1000),
        batches_per_file: batches_per_file.unwrap_or(10),
        ..GenotypeShardWriteOptions::default()
    };
    let num_threads = num_threads.unwrap_or(4);

    // Create the schema
    let schema = make_genotypes_schema();

    // Write using the existing infrastructure
    write_all_partitions(
        output_path,
        schema,
        &source,
        &write_options,
        num_threads,
        description,
        coding,
    )
}
