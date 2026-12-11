use std::error::Error;
use tempfile::TempDir;

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::VariantOrientation;
use empiroar_genotype_io::genetic_entity_repo::{
    GenotypeRepository, GenotypeWriter, ParquetGenotypeRepository,
};
use empiroar_genotype_io::genotype_parquet_write::GenotypeShardWriteOptions;
use empiroar_genotype_io::parquet_utils::{
    make_genotypes_schema, write_all_partitions, DatasetCodingMetadata, ParquetSerializingSource,
    SimulatedGenotypeSource, SliceGenotypeSource, VariantSource,
};
use empiroar_identity::variant_utils::VariantFilter;

// Helper function to create a temporary dataset for testing
fn create_test_dataset() -> (TempDir, String) {
    // Create a temporary directory
    let temp_dir = TempDir::new().expect("Failed to create temp dir");
    let dataset_path = temp_dir.path().to_str().unwrap().to_string();

    // Create a simulated variant source
    let source = ParquetSerializingSource::new(SimulatedGenotypeSource);

    // Create a schema for the data
    let schema = make_genotypes_schema();

    // Write a small dataset to the temp directory
    let write_options = GenotypeShardWriteOptions {
        rows_per_batch: 5,
        batches_per_file: 2,
        ..Default::default()
    };
    write_all_partitions(
        &dataset_path,
        schema,
        &source,
        &write_options,
        1,
        "Test Dataset",
        DatasetCodingMetadata::TIER_C,
    )
    .expect("Failed to write test dataset");

    (temp_dir, dataset_path)
}

// Stage files are included, not submodules, so this binary's test paths stay
// `genetic_entity_repo_test::<test>`. Included files share this module in
// both directions.
include!("repository_reads.rs");
include!("dataset_writes.rs");
include!("builder_fluency.rs");
include!("sample_filter.rs");
include!("chromosome_filter.rs");
