//! Parquet genotype dataset IO.
//!
//! Child modules own one responsibility each. Items that callers already import
//! from this module path are re-exported here.

use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use std::io;
use std::sync::Arc;

mod chromosome_claim;
pub mod chromosome_write_plan;
mod dataset_metadata;
pub mod genotype_source;
mod genotype_sources;
mod metadata_commit;
mod metadata_io;
pub(crate) mod oriented_variant_row;
mod partition_write;
pub mod qc_embedding;
mod roar_genotype_source;
mod scan;
mod schema;
pub mod variant_info;

pub use chromosome_claim::{claim_chromosome, ClaimOwner, CLAIM_OWNER_ENV};
pub(crate) use dataset_metadata::{drop_repeated_paths, repeated_paths_warning};
pub use dataset_metadata::{
    ordered_file_mappings, resolve_chromosome_subset, ChromPartitionWriteResult,
    ChromosomeFileMapping, DatasetCodingMetadata, FilteredMetadata, ParquetDatasetMetadata,
    ParquetFileWriteSummary,
};
pub use genotype_source::{
    genotype_batch_to_record_batch, orientation_from_record_batch_row, GenotypeBatch,
    GenotypeBatchSource, ParquetSerializingSource, VariantMetadata,
};
pub use genotype_sources::{PlinkGenotypeSource, SimulatedGenotypeSource, SliceGenotypeSource};
pub use metadata_commit::{
    apply_reference_used_inference, backup_metadata, backup_metadata_with_storage,
    check_position_overlaps, commit_metadata_cas, commit_metadata_incremental_cas,
    get_next_file_index, get_next_file_index_with_storage, merge_metadata_state,
    metadata_json_has_reference_used_field, parse_parquet_dataset_metadata, read_existing_metadata,
    read_existing_metadata_with_storage, write_filtered_metadata,
    write_filtered_metadata_with_storage, write_metadata_run_metrics_with_storage,
    MetadataContribution,
};
pub use metadata_io::{
    dedupe_and_sort_file_mappings, sort_file_mappings, write_metadata_file,
    write_metadata_file_incremental, write_metadata_file_incremental_with_storage,
};
pub use oriented_variant_row::OrientedVariantRow;
pub use partition_write::{
    encode_part_file, write_all_partitions, write_chrom_partitions,
    write_chrom_partitions_with_mappings, write_chrom_partitions_with_mappings_with_storage,
    write_parquet_file,
};
pub use roar_genotype_source::RoarGenotypeSource;
pub use scan::load_genotypes_from_parquet;
pub use schema::make_genotypes_schema;
pub use variant_info::{EmbeddedVariantQc, RoarVariantInfo};

pub(crate) use partition_write::{
    write_genotypes_to_parquet_dataset, write_genotypes_to_parquet_dataset_filtered,
};

/// Trait for variant data sources
pub trait VariantSource: Sync {
    /// Generate a batch of variant data.
    ///
    /// `Err` fails the whole write. An `Ok` batch with zero rows means the
    /// window is past the end of the chromosome, never that the read failed —
    /// see [`GenotypeBatchSource::next_batch`].
    fn generate_batch(
        &self,
        chrom: &str,
        start: usize,
        count: usize,
        schema: Arc<Schema>,
    ) -> io::Result<RecordBatch>;

    /// Get available chromosomes
    fn get_chromosomes(&self) -> Vec<String>;

    /// Get number of variants for a chromosome
    fn get_variants_per_chrom(&self, chrom: &str) -> usize;

    /// Get ordered list of sample IDs
    fn get_sample_ids(&self) -> Vec<String>;
}
