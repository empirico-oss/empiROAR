//! WGR LOCO result schema, write options, and Level 0 cache column names.
//!
//! `make_wgr_schema`, `wgr_partitioned_schema`, and `wgr_physical_schema`
//! stay importable from `crate::runner`.

use empiroar_parquet::{
    DictionaryPolicy, ParquetWriteOptions, PartitionedSchema, PreparedTableWrite,
};
use empiroar_storage::partition_columns;
use parquet::file::properties::WriterProperties;
use std::path::Path;
use std::sync::Arc;

use crate::entities::WgrError;

use arrow::record_batch::RecordBatch;

/// Parquet write policy shared by every WGR output: LOCO offsets and the
/// Level 0 block cache.
///
/// ZSTD-3 with dictionary encoding only for the offsets' `trait_type`, a
/// single value per file; the cache schema has no such column, so its files
/// carry no dictionary. Per-column encodings are *not* listed here:
/// [`ParquetWriteOptions::build`] derives them from whichever schema it is
/// given, so `loco_offset` and `prediction_value` each get
/// `BYTE_STREAM_SPLIT` without anyone maintaining per-schema column lists.
pub fn wgr_write_options() -> ParquetWriteOptions {
    ParquetWriteOptions::default().with_dictionary(DictionaryPolicy::OnlyColumns(vec![
        TRAIT_TYPE_COLUMN.to_string(),
    ]))
}

/// The offsets column recording the trait type each phenotype was fitted as.
const TRAIT_TYPE_COLUMN: &str = "trait_type";

/// [`wgr_write_options`] applied to a concrete schema.
pub fn wgr_writer_properties(schema: &arrow::datatypes::Schema) -> WriterProperties {
    wgr_write_options().build(schema)
}

/// Chromosome column name in the Level 0 block cache, matching
/// [`make_wgr_schema`] and the rest of the workspace.
pub(crate) const LEVEL0_CHROM_COLUMN: &str = "chrom";

/// One Level 0 cache file: one row per (lambda, stored sample) of one block.
/// The block's chromosome and SNP range repeat on every row. Sample ids and
/// the phenotype id are not stored: rows are addressed by index into the
/// run's universe, and the phenotype is the file's directory.
pub(super) fn level0_cache_schema() -> Arc<arrow::datatypes::Schema> {
    use arrow::datatypes::{DataType, Field, Schema};
    Arc::new(Schema::new(vec![
        Field::new("sample_index", DataType::UInt32, false),
        Field::new("lambda_index", DataType::UInt32, false),
        Field::new("prediction_value", DataType::Float64, false),
        Field::new(LEVEL0_CHROM_COLUMN, DataType::Utf8, false),
        Field::new("block_index", DataType::UInt64, false),
        Field::new("start_snp", DataType::UInt64, false),
        Field::new("end_snp", DataType::UInt64, false),
        Field::new("n_snps", DataType::UInt64, false),
    ]))
}

pub fn make_wgr_schema() -> Arc<arrow::datatypes::Schema> {
    Arc::new(arrow::datatypes::Schema::new(vec![
        arrow::datatypes::Field::new("sample_set_id", arrow::datatypes::DataType::Utf8, false),
        arrow::datatypes::Field::new("sample_id", arrow::datatypes::DataType::Utf8, false),
        arrow::datatypes::Field::new("phenotype_id", arrow::datatypes::DataType::Utf8, false),
        arrow::datatypes::Field::new("chrom", arrow::datatypes::DataType::Utf8, false),
        arrow::datatypes::Field::new("loco_offset", arrow::datatypes::DataType::Float64, false),
        // Nullable: files written before the column existed read back as null.
        arrow::datatypes::Field::new(TRAIT_TYPE_COLUMN, arrow::datatypes::DataType::Utf8, true),
    ]))
}

/// Write one fully materialized cache table as a single local parquet file.
///
/// Used by the Level 0 block cache: unpartitioned single files sharing a
/// directory with many siblings, so this goes through
/// [`PreparedTableWrite::exact_file`]: no directory-level write-mode policy
/// runs, and the directory is never cleared or refused here. The caller owns
/// clearing; `write_level0_cache` removes a phenotype's manifest and directory
/// before writing its blocks.
///
/// Deliberately a [`LocalStorageBackend`] rather than
/// `create_storage_backend`: the matching read path
/// (`load_level0_cache`) uses `std::fs`, so allowing a remote cache
/// directory here would produce a cache nothing can read. Going through a
/// storage backend still buys ZSTD, schema-derived encodings, and the fsync
/// that raw `File::create` lacked.
pub(super) fn write_local_cache_table(
    output_dir: &Path,
    file_name: &str,
    batch: &RecordBatch,
) -> Result<(), WgrError> {
    let root = output_dir.to_str().ok_or_else(|| {
        WgrError::IoError(format!(
            "Cache directory path is not valid UTF-8: {}",
            output_dir.display()
        ))
    })?;
    let table = PartitionedSchema::from_file(batch.schema(), &[])
        .map_err(|e| WgrError::ComputationError(e.to_string()))?;

    let storage = empiroar_storage::LocalStorageBackend::new();
    PreparedTableWrite::exact_file(&storage, root, file_name, &table)
        .and_then(|prepared| {
            prepared.write(&storage, std::slice::from_ref(batch), &wgr_write_options())
        })
        .map_err(|e| WgrError::IoError(e.to_string()))?;
    Ok(())
}

/// The WGR LOCO result table: [`make_wgr_schema`] split into the partition
/// columns that live in the Hive path (`sample_set_id`, `phenotype_id`,
/// `chrom`) and the columns that live in the file.
///
/// Derived rather than declared. A hand-written in-file list alongside a
/// five-field logical schema would let adding a logical column silently miss
/// the physical one — no test, no compile error.
pub fn wgr_partitioned_schema() -> PartitionedSchema {
    PartitionedSchema::from_logical(
        make_wgr_schema(),
        &[
            partition_columns::SAMPLE_SET_ID,
            partition_columns::PHENOTYPE_ID,
            partition_columns::CHROM,
        ],
    )
    .expect("WGR logical schema declares all three partition columns as non-null Utf8")
}

/// Returns the physical Arrow schema for WGR LOCO offset result files.
///
/// This is [`make_wgr_schema`] minus the partition columns (`sample_set_id`,
/// `phenotype_id`, `chrom`), which are encoded in the Hive-style directory
/// path instead of the file body. Readers reconstruct these columns from the
/// path using the full/logical schema returned by [`make_wgr_schema`].
pub fn wgr_physical_schema() -> Arc<arrow::datatypes::Schema> {
    wgr_partitioned_schema().physical().clone()
}

#[cfg(test)]
mod tests {
    use super::{level0_cache_schema, wgr_writer_properties};
    use parquet::basic::{Compression, Encoding, ZstdLevel};
    use parquet::schema::types::ColumnPath;

    /// The cache file gets the shared policy from its own schema: the float
    /// column BYTE_STREAM_SPLIT, the integer columns DELTA_BINARY_PACKED, ZSTD-3.
    #[test]
    fn level0_cache_encoding_follows_its_schema() {
        let path = |c: &str| ColumnPath::new(vec![c.to_string()]);
        let props = wgr_writer_properties(&level0_cache_schema());

        assert_eq!(
            props.encoding(&path("prediction_value")),
            Some(Encoding::BYTE_STREAM_SPLIT)
        );
        assert_eq!(
            props.encoding(&path("sample_index")),
            Some(Encoding::DELTA_BINARY_PACKED)
        );
        assert_eq!(
            props.compression(&path("prediction_value")),
            Compression::ZSTD(ZstdLevel::try_new(3).unwrap())
        );
    }
}
