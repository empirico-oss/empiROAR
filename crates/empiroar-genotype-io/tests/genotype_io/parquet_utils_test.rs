use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use croaring::Bitmap;
use empiroar_core::genetic_utils;
use empiroar_core::genotype_orientation::VariantOrientation;
use empiroar_genotype_io::genotype_call_serialization::{
    GenotypeSerializer, PortableGenotypeSerializer,
};
use empiroar_runtime::run_metadata::ResourceProfileSummary;
use empiroar_storage::InMemoryStorageBackend;
use empiroar_storage::LocalStorageBackend;
use empiroar_storage::WriteMode;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tempfile::tempdir;

use empiroar_genotype_io::genotype_parquet_write::GenotypeShardWriteOptions;
// Import the modules we need to test
use empiroar_genotype_io::parquet_utils;
// Import the trait to bring its methods into scope
use empiroar_genotype_io::parquet_utils::ClaimOwner;
use empiroar_genotype_io::parquet_utils::VariantSource;

fn test_write_options(rows_per_batch: usize, batches_per_file: usize) -> GenotypeShardWriteOptions {
    GenotypeShardWriteOptions {
        rows_per_batch,
        batches_per_file,
        ..Default::default()
    }
}

struct CancelDuringFirstBatch {
    inner: parquet_utils::ParquetSerializingSource<parquet_utils::SimulatedGenotypeSource>,
    calls: AtomicUsize,
}

impl VariantSource for CancelDuringFirstBatch {
    fn generate_batch(
        &self,
        chrom: &str,
        start: usize,
        count: usize,
        schema: Arc<Schema>,
    ) -> io::Result<RecordBatch> {
        let batch = self.inner.generate_batch(chrom, start, count, schema);
        if batch.is_ok() && self.calls.fetch_add(1, Ordering::Relaxed) == 0 {
            empiroar_core::cancel::request_cancel();
        }
        batch
    }

    fn get_chromosomes(&self) -> Vec<String> {
        self.inner.get_chromosomes()
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        self.inner.get_variants_per_chrom(chrom)
    }

    fn get_sample_ids(&self) -> Vec<String> {
        self.inner.get_sample_ids()
    }
}

#[test]
fn chromosome_writer_finishes_batch_pass_before_reporting_cancellation() {
    const CHILD: &str = "EMPIROAR_CONVERT_WRITER_CANCEL_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "parquet_utils_test::chromosome_writer_finishes_batch_pass_before_reporting_cancellation",
            ])
            .env(CHILD, "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            empiroar_core::cancel::reset_cancel();
        }
    }
    let _reset = Reset;
    let dir = tempdir().unwrap();
    let source = CancelDuringFirstBatch {
        inner: parquet_utils::ParquetSerializingSource::new(parquet_utils::SimulatedGenotypeSource),
        calls: AtomicUsize::new(0),
    };

    let err = parquet_utils::write_chrom_partitions(
        dir.path().to_str().unwrap(),
        "chr1",
        0,
        parquet_utils::make_genotypes_schema(),
        &source,
        &test_write_options(2, 5),
    )
    .expect_err("writer must propagate cancellation");

    assert_eq!(err.kind(), io::ErrorKind::Interrupted);
    assert_eq!(source.calls.load(Ordering::Relaxed), 5);
    assert!(!dir.path().join("chrom=chr1/part-0.parquet").exists());
}

#[test]
fn test_simulated_variant_source() {
    let source =
        parquet_utils::ParquetSerializingSource::new(parquet_utils::SimulatedGenotypeSource);

    // Test chromosomes
    let chroms = source.get_chromosomes();
    assert_eq!(chroms.len(), 5);
    assert!(chroms.contains(&"chr1".to_string()));

    // Test variants per chromosome
    let variant_count = source.get_variants_per_chrom("chr1");
    assert_eq!(variant_count, 10);

    // Test sample IDs
    let sample_ids = source.get_sample_ids();
    assert_eq!(sample_ids.len(), 100);
    assert_eq!(sample_ids[0], "sample_1");

    // Test batch generation
    let schema = parquet_utils::make_genotypes_schema();
    let batch = source
        .generate_batch("chr1", 0, 10, schema.clone())
        .unwrap();

    assert_eq!(batch.num_rows(), 10);
    assert_eq!(batch.num_columns(), 9);
}

#[test]
fn test_genotype_serialization() {
    // Create a test genotype with some bits set
    let mut hets = Bitmap::new();
    hets.add(1);
    hets.add(5);

    let mut alt_homs = Bitmap::new();
    alt_homs.add(2);
    alt_homs.add(10);

    let mut missings = Bitmap::new();
    missings.add(7);

    let genotype = genetic_utils::ETXRoaringGenotype::from_bitmaps(
        "test_variant".to_string(),
        hets,
        alt_homs,
        missings,
        VariantOrientation::PROVISIONAL_PLINK,
    );

    // Serialize and then deserialize
    let serializer = PortableGenotypeSerializer;
    let serialized = serializer.serialize(&genotype).unwrap();
    assert!(!serialized.is_empty());

    // Use the internal function to deserialize
    let deserialized = serializer.deserialize(&serialized, "test_variant").unwrap();

    // Check that the deserialized data is correct
    assert_eq!(deserialized.variant_id, "test_variant");
    assert!(deserialized.hets.contains(1));
    assert!(deserialized.hets.contains(5));
    assert!(!deserialized.hets.contains(2));

    assert!(deserialized.encoded_homs.contains(2));
    assert!(deserialized.encoded_homs.contains(10));
    assert!(!deserialized.encoded_homs.contains(1));

    assert!(deserialized.missings.contains(7));
    assert!(!deserialized.missings.contains(1));
}

#[test]
fn test_write_read_parquet() -> io::Result<()> {
    // Create a temporary directory for our test
    let temp_dir = tempdir()?;
    let temp_path = temp_dir.path().to_str().unwrap();

    // Use the simulated variant source
    let source =
        parquet_utils::ParquetSerializingSource::new(parquet_utils::SimulatedGenotypeSource);
    let schema = parquet_utils::make_genotypes_schema();

    // Write a single parquet file
    let rows_written = parquet_utils::write_parquet_file(
        temp_path,
        "chr1",
        0, // output file index
        0, // source file index
        schema.clone(),
        &source,
        &test_write_options(5, 2),
    )?;

    // Should write up to 10 rows total for chr1 (or as many as we request)
    assert!(rows_written > 0);
    assert!(rows_written <= 10);

    // Check that the file exists
    let parquet_file_path = PathBuf::from(temp_path)
        .join("chrom=chr1")
        .join("part-0.parquet");
    assert!(parquet_file_path.exists());

    // Print file size to debug
    let file_size = fs::metadata(&parquet_file_path)?.len();
    println!("Parquet file size: {} bytes", file_size);

    // Read genotypes from the file
    let genotypes = parquet_utils::load_genotypes_from_parquet(&parquet_file_path)?;
    let genotypes_vec: Vec<_> = genotypes.collect();

    println!("Loaded {} genotypes from file", genotypes_vec.len());

    // Make sure we got some data
    assert!(
        !genotypes_vec.is_empty(),
        "No genotypes were loaded from the parquet file"
    );

    // Check number of genotypes - should match what was written
    assert_eq!(
        genotypes_vec.len(),
        rows_written,
        "Number of genotypes loaded ({}) doesn't match what was written ({})",
        genotypes_vec.len(),
        rows_written
    );

    // Check the first genotype
    let first_genotype = &genotypes_vec[0];
    assert!(
        first_genotype.variant_id.contains("chr1:"),
        "Expected variant ID to contain 'chr1:', got '{}'",
        first_genotype.variant_id
    );

    // Verify that the bitmaps contain the expected data
    assert!(
        !first_genotype.hets.is_empty(),
        "Expected heterozygous bitmap to contain data"
    );
    assert!(
        !first_genotype.encoded_homs.is_empty(),
        "Expected alt homozygous bitmap to contain data"
    );
    assert!(
        !first_genotype.missings.is_empty(),
        "Expected missings bitmap to contain data"
    );

    // Verify bitmap patterns based on our simulation logic
    assert!(
        first_genotype.hets.contains(1),
        "Sample 1 should be heterozygous"
    );
    assert!(
        first_genotype.encoded_homs.contains(2),
        "Sample 2 should be alt homozygous"
    );
    assert!(
        first_genotype.missings.contains(3),
        "Sample 3 should be missing"
    );
    assert!(
        !first_genotype.hets.contains(0),
        "Sample 0 should not be heterozygous"
    );

    Ok(())
}

#[test]
fn test_write_all_partitions() -> io::Result<()> {
    // Create a temporary directory for our test
    let temp_dir = tempdir()?;
    let temp_path = temp_dir.path().to_str().unwrap();

    // Use the simulated variant source
    let source =
        parquet_utils::ParquetSerializingSource::new(parquet_utils::SimulatedGenotypeSource);
    let schema = parquet_utils::make_genotypes_schema();

    // Write all partitions
    let total_rows = parquet_utils::write_all_partitions(
        temp_path,
        schema.clone(),
        &source,
        &test_write_options(5, 1),
        2,
        "Test dataset",
        parquet_utils::DatasetCodingMetadata::TIER_C,
    )?;

    // We should have 5 chromosomes with 10 variants each = 50 total rows
    assert_eq!(total_rows, 50);

    // Check that the metadata file exists
    let metadata_path = PathBuf::from(temp_path).join("metadata.json");
    assert!(metadata_path.exists());

    // Read and validate the metadata
    let metadata_file = File::open(metadata_path)?;
    let metadata: parquet_utils::ParquetDatasetMetadata =
        serde_json::from_reader(metadata_file).map_err(io::Error::other)?;

    assert_eq!(metadata.total_entity_count, 50);
    assert_eq!(metadata.total_sample_count, 100);
    assert_eq!(metadata.description, "Test dataset");

    // We should have 5 chromosomes, and each should have 2 files (10 variants per chrom / 5 rows per batch = 2 files)
    assert_eq!(metadata.file_mappings.len(), 10);

    Ok(())
}

// Helper function to create simulated PLINK files for testing
fn create_test_plink_files(dir: &Path) -> io::Result<(PathBuf, PathBuf, PathBuf)> {
    let bed_path = dir.join("test.bed");
    let bim_path = dir.join("test.bim");
    let fam_path = dir.join("test.fam");

    // Create a simple BIM file with 10 variants
    {
        let mut bim_file = File::create(&bim_path)?;
        // Format: chromosome, variant_id, genetic_distance, position, allele1, allele2
        writeln!(bim_file, "1\tchr1:1000:A:T\t0\t1000\tA\tT")?;
        writeln!(bim_file, "1\tchr1:1100:G:C\t0\t1100\tG\tC")?;
        writeln!(bim_file, "1\tchr1:1200:A:G\t0\t1200\tA\tG")?;
        writeln!(bim_file, "1\tchr1:1300:T:C\t0\t1300\tT\tC")?;
        writeln!(bim_file, "1\tchr1:1400:C:G\t0\t1400\tC\tG")?;
        writeln!(bim_file, "2\tchr2:2000:A:T\t0\t2000\tA\tT")?;
        writeln!(bim_file, "2\tchr2:2100:G:C\t0\t2100\tG\tC")?;
        writeln!(bim_file, "2\tchr2:2200:A:G\t0\t2200\tA\tG")?;
        writeln!(bim_file, "2\tchr2:2300:T:C\t0\t2300\tT\tC")?;
        writeln!(bim_file, "2\tchr2:2400:C:G\t0\t2400\tC\tG")?;
    }

    // Create a simple FAM file with 4 individuals
    {
        let mut fam_file = File::create(&fam_path)?;
        // Format: family_id, individual_id, father_id, mother_id, sex, phenotype
        writeln!(fam_file, "FAM1\tIND1\t0\t0\t1\t-9")?;
        writeln!(fam_file, "FAM1\tIND2\t0\t0\t2\t-9")?;
        writeln!(fam_file, "FAM2\tIND3\t0\t0\t1\t-9")?;
        writeln!(fam_file, "FAM2\tIND4\t0\t0\t2\t-9")?;
    }

    // Create a simple BED file with 10 variants x 4 individuals
    // For simplicity, we'll just create a minimal header and some random genotype data
    {
        let mut bed_file = File::create(&bed_path)?;

        // BED file magic numbers
        bed_file.write_all(&[0x6c, 0x1b, 0x01])?;

        // Each label lists sample 0 first. Sample 0 is the rightmost pair.
        let genotype_data = [
            0b00_01_10_11u8, // hom A2, het, missing, hom A1
            0b00_00_00_00u8, // hom A1, hom A1, hom A1, hom A1
            0b01_01_01_01u8, // missing, missing, missing, missing
            0b10_10_10_10u8, // het, het, het, het
            0b11_11_11_11u8, // hom A2, hom A2, hom A2, hom A2
            0b00_01_10_11u8, // hom A2, het, missing, hom A1
            0b01_10_11_00u8, // hom A1, hom A2, het, missing
            0b10_11_00_01u8, // missing, hom A1, hom A2, het
            0b11_00_01_10u8, // het, missing, hom A1, hom A2
            0b00_01_10_11u8, // hom A2, het, missing, hom A1
        ];

        bed_file.write_all(&genotype_data)?;
    }

    Ok((bed_path, bim_path, fam_path))
}

#[test]
fn test_plink_variant_source() -> io::Result<()> {
    // Create a temporary directory for our test PLINK files
    let temp_dir = tempdir()?;
    let (bed_path, bim_path, fam_path) = create_test_plink_files(temp_dir.path())?;

    // Create a PlinkVariantSource with our test files
    let source = parquet_utils::ParquetSerializingSource::new(
        parquet_utils::PlinkGenotypeSource::new(&bed_path, &bim_path, &fam_path)?,
    );

    // Test chromosomes
    let chroms = source.get_chromosomes();
    assert_eq!(chroms.len(), 2);
    assert!(chroms.contains(&"chr1".to_string()));
    assert!(chroms.contains(&"chr2".to_string()));

    // Test variants per chromosome
    let chr1_count = source.get_variants_per_chrom("chr1");
    let chr2_count = source.get_variants_per_chrom("chr2");
    assert_eq!(chr1_count, 5);
    assert_eq!(chr2_count, 5);

    // Test sample IDs
    let sample_ids = source.get_sample_ids();
    assert_eq!(sample_ids.len(), 4);
    assert_eq!(sample_ids[0], "IND1");
    assert_eq!(sample_ids[1], "IND2");

    // Test batch generation
    let schema = parquet_utils::make_genotypes_schema();
    let batch = source.generate_batch("chr1", 0, 5, schema.clone()).unwrap();

    assert_eq!(batch.num_rows(), 5);
    assert_eq!(batch.num_columns(), 9);

    Ok(())
}

#[test]
fn test_write_read_plink_parquet() -> io::Result<()> {
    // Create a temporary directory for our test
    let temp_dir = tempdir()?;
    let plink_dir = temp_dir.path().join("plink");
    let parquet_dir = temp_dir.path().join("parquet");
    fs::create_dir_all(&plink_dir)?;
    fs::create_dir_all(&parquet_dir)?;

    let (bed_path, bim_path, fam_path) = create_test_plink_files(&plink_dir)?;

    // Create a PlinkVariantSource with our test files
    let source = parquet_utils::ParquetSerializingSource::new(
        parquet_utils::PlinkGenotypeSource::new(&bed_path, &bim_path, &fam_path)?,
    );
    let schema = parquet_utils::make_genotypes_schema();

    // Write parquet files
    let total_rows = parquet_utils::write_all_partitions(
        parquet_dir.to_str().unwrap(),
        schema.clone(),
        &source,
        &test_write_options(2, 1),
        1,
        "PLINK test dataset",
        parquet_utils::DatasetCodingMetadata::TIER_C,
    )?;

    // We should have written 10 variants
    assert_eq!(total_rows, 10);

    // Check that the metadata file exists
    let metadata_path = parquet_dir.join("metadata.json");
    assert!(metadata_path.exists());

    // Read and validate the metadata
    let metadata_file = File::open(metadata_path)?;
    let metadata: parquet_utils::ParquetDatasetMetadata =
        serde_json::from_reader(metadata_file).map_err(io::Error::other)?;

    assert_eq!(metadata.total_entity_count, 10);
    assert_eq!(metadata.total_sample_count, 4);
    assert_eq!(metadata.description, "PLINK test dataset");

    // Don't make assumptions about exact file count, just check there are files mapped
    assert!(!metadata.file_mappings.is_empty());

    // Read the first file and check the genotypes
    if !metadata.file_mappings.is_empty() {
        let first_file_path = PathBuf::from(&metadata.file_mappings[0].file_path);
        let full_file_path = parquet_dir.join(&first_file_path);

        if full_file_path.exists() {
            let genotypes = parquet_utils::load_genotypes_from_parquet(&full_file_path)?;
            let genotypes_vec: Vec<_> = genotypes.collect();

            assert!(!genotypes_vec.is_empty());
        }
    }

    Ok(())
}

#[test]
fn test_slice_variant_source_chromosome_filtering() -> io::Result<()> {
    // Create test genotypes from multiple chromosomes
    let mut chr1_genotype = genetic_utils::ETXRoaringGenotype::from_bitmaps(
        "chr1:1000:A:T".to_string(),
        Bitmap::new(),
        Bitmap::new(),
        Bitmap::new(),
        VariantOrientation::PROVISIONAL_PLINK,
    );
    chr1_genotype.hets.add(1);

    let mut chr2_genotype = genetic_utils::ETXRoaringGenotype::from_bitmaps(
        "chr2:2000:G:C".to_string(),
        Bitmap::new(),
        Bitmap::new(),
        Bitmap::new(),
        VariantOrientation::PROVISIONAL_PLINK,
    );
    chr2_genotype.hets.add(2);

    let mut chr3_genotype = genetic_utils::ETXRoaringGenotype::from_bitmaps(
        "chr3:3000:C:T".to_string(),
        Bitmap::new(),
        Bitmap::new(),
        Bitmap::new(),
        VariantOrientation::PROVISIONAL_PLINK,
    );
    chr3_genotype.hets.add(3);

    let genotypes = vec![chr1_genotype, chr2_genotype, chr3_genotype];
    let sample_ids = vec![
        "sample_1".to_string(),
        "sample_2".to_string(),
        "sample_3".to_string(),
        "sample_4".to_string(),
    ];

    // Test 1: No filter - should include all chromosomes
    let source_all = parquet_utils::ParquetSerializingSource::new(
        parquet_utils::SliceGenotypeSource::new(&genotypes, sample_ids.clone()),
    );
    let all_chroms = source_all.get_chromosomes();
    assert_eq!(
        all_chroms,
        vec!["chr1".to_string(), "chr2".to_string(), "chr3".to_string()]
    );

    // Test 2: Filter to chr1 only
    let chr1_filter = vec!["chr1".to_string()];
    let source_chr1 = parquet_utils::ParquetSerializingSource::new(
        parquet_utils::SliceGenotypeSource::new_with_filter(
            &genotypes,
            sample_ids.clone(),
            Some(&chr1_filter),
        ),
    );
    let chr1_chroms = source_chr1.get_chromosomes();
    assert_eq!(chr1_chroms, vec!["chr1".to_string()]);

    // Test 3: Filter to chr1 and chr3
    let chr1_chr3_filter = vec!["chr1".to_string(), "chr3".to_string()];
    let source_chr1_chr3 = parquet_utils::ParquetSerializingSource::new(
        parquet_utils::SliceGenotypeSource::new_with_filter(
            &genotypes,
            sample_ids.clone(),
            Some(&chr1_chr3_filter),
        ),
    );
    let chr1_chr3_chroms = source_chr1_chr3.get_chromosomes();
    assert_eq!(
        chr1_chr3_chroms,
        vec!["chr1".to_string(), "chr3".to_string()]
    );

    // Test 4: Filter to non-existent chromosome
    let empty_filter = vec!["chr99".to_string()];
    let source_empty = parquet_utils::ParquetSerializingSource::new(
        parquet_utils::SliceGenotypeSource::new_with_filter(
            &genotypes,
            sample_ids,
            Some(&empty_filter),
        ),
    );
    let empty_chroms = source_empty.get_chromosomes();
    assert_eq!(empty_chroms, Vec::<String>::new());

    Ok(())
}

// Stage files are included, not submodules, so this binary's test paths stay
// `parquet_utils_test::<test>`. Included files share this module in both directions.
include!("file_index_and_metadata.rs");
include!("filtered_conversion.rs");
include!("metadata_merge.rs");
include!("metadata_cas.rs");
include!("window_and_encode.rs");
include!("hard_calls.rs");
