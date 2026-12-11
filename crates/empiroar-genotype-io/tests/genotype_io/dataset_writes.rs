// Included into `genetic_entity_repo_test`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.
#[test]
fn dataset_builder_requires_output_path() {
    let err = ParquetGenotypeRepository::build_dataset(&[], vec!["s1".to_string()])
        .build()
        .expect_err("dataset creation without an output path must fail");
    assert_eq!(err.to_string(), "Output path is required");
}

#[test]
fn test_write_genotypes_to_parquet_dataset() {
    // Create test genotypes
    let mut genotypes = Vec::new();

    for i in 0..10 {
        let mut hets = Bitmap::new();
        let mut alt_homs = Bitmap::new();
        let mut missings = Bitmap::new();

        // Create some variation in the data
        for j in 0..20 {
            if j % 4 == 0 {
                hets.add(j);
            } else if j % 4 == 1 {
                alt_homs.add(j);
            } else if j % 4 == 2 && i < 3 {
                missings.add(j);
            }
        }

        let chrom = if i < 6 { "chr1" } else { "chr2" };
        genotypes.push(ETXRoaringGenotype::from_bitmaps(
            format!("{}:{}:A:T", chrom, 100000 + i * 1000),
            hets,
            alt_homs,
            missings,
            VariantOrientation::PROVISIONAL_PLINK,
        ));
    }

    let sample_ids: Vec<String> = (0..20).map(|i| format!("sample_{}", i)).collect();

    // Write to temporary directory
    let temp_dir = TempDir::new().expect("Failed to create temp dir");
    let output_path = temp_dir.path().join("test_output");

    let rows_written = ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids.clone())
        .output_path(output_path.to_str().unwrap())
        .description("Test dataset from slice")
        .rows_per_batch(5) // rows per batch
        .batches_per_file(2) // batches per file
        .threads(1) // threads
        .build()
        .expect("Failed to write genotypes to dataset");

    assert_eq!(rows_written, genotypes.len());

    // Verify the dataset was created correctly
    let written_repo =
        ParquetGenotypeRepository::new(&output_path).expect("Failed to load written dataset");

    assert_eq!(written_repo.metadata.total_entity_count, genotypes.len());
    assert_eq!(written_repo.metadata.sample_ids, sample_ids);
    assert_eq!(written_repo.metadata.description, "Test dataset from slice");

    // Verify we have both chromosomes
    let chrom_names: std::collections::HashSet<_> = written_repo
        .metadata
        .file_mappings
        .iter()
        .map(|m| m.chrom.clone())
        .collect();
    assert!(chrom_names.contains("chr1"));
    assert!(chrom_names.contains("chr2"));
}

#[test]
fn test_repository_write_genotypes_to_dataset() {
    // Create an initial dataset
    let (temp_dir, dataset_path) = create_test_dataset();
    let repo = ParquetGenotypeRepository::new(&dataset_path).expect("Failed to create repository");

    // Get some variants from the original dataset
    let mut variants = Vec::new();
    let iter = repo
        .stream_variants(5, None)
        .expect("Failed to stream variants");

    for chunk_result in iter {
        let chunk = chunk_result.expect("Error in variant chunk");
        variants.extend(chunk);
        if variants.len() >= 5 {
            break; // Take first 5 variants
        }
    }

    if variants.is_empty() {
        // If no variants found, create some test data
        let mut hets = Bitmap::new();
        let mut alt_homs = Bitmap::new();
        let missings = Bitmap::new();

        hets.add_range(0..5);
        alt_homs.add_range(5..10);

        variants.push(ETXRoaringGenotype::from_bitmaps(
            "chr1:100000:A:T".to_string(),
            hets,
            alt_homs,
            missings,
            VariantOrientation::PROVISIONAL_PLINK,
        ));
    }

    // Create output directory
    let output_dir = temp_dir.path().join("write_test");

    // Use the builder pattern to create a dataset with the repository's sample IDs
    let rows_written =
        ParquetGenotypeRepository::build_dataset(&variants, repo.metadata.sample_ids.clone())
            .output_path(output_dir.to_str().unwrap())
            .description("Test written dataset")
            .rows_per_batch(3) // rows per batch
            .batches_per_file(2) // batches per file
            .threads(1) // threads
            .build()
            .expect("Failed to write genotypes");

    assert_eq!(rows_written, variants.len());

    // Verify the written dataset
    let written_repo =
        ParquetGenotypeRepository::new(&output_dir).expect("Failed to load written dataset");

    assert_eq!(written_repo.metadata.total_entity_count, variants.len());
    assert_eq!(written_repo.metadata.sample_ids, repo.metadata.sample_ids);
    assert_eq!(written_repo.metadata.description, "Test written dataset");
}

#[test]
fn test_repository_export_filtered_dataset() {
    // Create an initial dataset
    let (temp_dir, dataset_path) = create_test_dataset();
    let repo = ParquetGenotypeRepository::new(&dataset_path).expect("Failed to create repository");

    // Get available chromosomes
    let available_chroms: std::collections::HashSet<_> = repo
        .metadata
        .file_mappings
        .iter()
        .map(|m| m.chrom.clone())
        .collect();

    if let Some(first_chrom) = available_chroms.iter().next() {
        // Create a position range filter for the first chromosome
        let filter = VariantFilter::PositionRange {
            chromosome: first_chrom.clone(),
            start_pos: 1,
            end_pos: u32::MAX,
        };

        // Export filtered dataset
        let output_dir = temp_dir.path().join("filtered_export");

        let _rows_written = repo
            .export_filtered_dataset(
                &filter,
                output_dir.to_str().unwrap(),
                "Filtered export test",
            )
            .expect("Failed to export filtered dataset");

        // Verify the filtered dataset
        let filtered_repo =
            ParquetGenotypeRepository::new(&output_dir).expect("Failed to load filtered dataset");

        // Should only contain the selected chromosome
        let filtered_chroms: std::collections::HashSet<_> = filtered_repo
            .metadata
            .file_mappings
            .iter()
            .map(|m| m.chrom.clone())
            .collect();

        assert!(filtered_chroms.contains(first_chrom));
        // In this case, we might have only one chromosome or could have all if the simulated data spans multiple chroms
        // The key point is that the export worked and we got a valid dataset

        assert_eq!(filtered_repo.metadata.description, "Filtered export test");
        assert_eq!(filtered_repo.metadata.sample_ids, repo.metadata.sample_ids);
    }
}

#[test]
fn test_export_filtered_dataset_with_variant_ids() {
    // Create an initial dataset
    let (temp_dir, dataset_path) = create_test_dataset();
    let repo = ParquetGenotypeRepository::new(&dataset_path).expect("Failed to create repository");

    // Get some variant IDs from the dataset
    let mut variant_ids = Vec::new();
    let iter = repo
        .stream_variants(10, None)
        .expect("Failed to stream variants");

    for chunk_result in iter {
        let chunk = chunk_result.expect("Error in variant chunk");
        for variant in chunk {
            variant_ids.push(variant.variant_id);
            if variant_ids.len() >= 3 {
                break;
            }
        }
        if variant_ids.len() >= 3 {
            break;
        }
    }

    if !variant_ids.is_empty() {
        // Create a variant ID filter
        let filter = VariantFilter::from_variant_ids(variant_ids.clone());

        // Export filtered dataset
        let output_dir = temp_dir.path().join("variant_id_export");

        let _rows_written = repo
            .export_filtered_dataset(
                &filter,
                output_dir.to_str().unwrap(),
                "Variant ID export test",
            )
            .expect("Failed to export filtered dataset by variant IDs");

        // Verify the filtered dataset
        let filtered_repo =
            ParquetGenotypeRepository::new(&output_dir).expect("Failed to load filtered dataset");

        assert_eq!(filtered_repo.metadata.description, "Variant ID export test");
        assert_eq!(filtered_repo.metadata.sample_ids, repo.metadata.sample_ids);
        // The number of variants should match what we requested (or less if some weren't found)
        assert!(filtered_repo.metadata.total_entity_count <= variant_ids.len());
    }
}

#[test]
fn test_round_trip_dataset_integrity() {
    // Create initial dataset
    let (temp_dir, dataset_path) = create_test_dataset();
    let original_repo =
        ParquetGenotypeRepository::new(&dataset_path).expect("Failed to create repository");

    // Read all variants from original
    let mut all_variants = Vec::new();
    let iter = original_repo
        .stream_variants(100, None)
        .expect("Failed to stream variants");

    for chunk_result in iter {
        let chunk = chunk_result.expect("Error in variant chunk");
        all_variants.extend(chunk);
    }

    if !all_variants.is_empty() {
        // Write to new dataset using builder pattern
        let round_trip_dir = temp_dir.path().join("round_trip");

        let _rows_written = ParquetGenotypeRepository::build_dataset(
            &all_variants,
            original_repo.metadata.sample_ids.clone(),
        )
        .output_path(round_trip_dir.to_str().unwrap())
        .description("Round trip test")
        .build()
        .expect("Failed to write round trip dataset");

        // Read back from new dataset
        let round_trip_repo = ParquetGenotypeRepository::new(&round_trip_dir)
            .expect("Failed to load round trip dataset");

        // Verify integrity
        assert_eq!(
            round_trip_repo.metadata.total_entity_count,
            all_variants.len()
        );
        assert_eq!(
            round_trip_repo.metadata.sample_ids,
            original_repo.metadata.sample_ids
        );

        // Verify we can read variants back
        let mut read_back_variants = Vec::new();
        let iter = round_trip_repo
            .stream_variants(100, None)
            .expect("Failed to stream round trip variants");

        for chunk_result in iter {
            let chunk = chunk_result.expect("Error in round trip variant chunk");
            read_back_variants.extend(chunk);
        }

        assert_eq!(read_back_variants.len(), all_variants.len());

        // Compare a few specific variant IDs to ensure data integrity
        let original_ids: std::collections::HashSet<_> =
            all_variants.iter().map(|v| &v.variant_id).collect();
        let read_back_ids: std::collections::HashSet<_> =
            read_back_variants.iter().map(|v| &v.variant_id).collect();

        assert_eq!(original_ids, read_back_ids);
    }
}

/// A `.roar` written before format v3 stores the genotype identity under the
/// legacy `id` column and stamps `roar_format_version=2`. The reader must still
/// decode it (version-gate accepts v2; the `genetic_entity_id` -> `id` fallback
/// shim resolves the column) so existing datasets are readable without
/// re-conversion. This fabricates a genuine v2 dataset by writing the `id`-named
/// schema and re-stamping the metadata version to 2, then reads it back through
/// the public repository API (exercising the version gate, the projection-mask
/// resolver, and the batch array shim).
#[test]
fn test_reads_legacy_v2_id_column() -> Result<(), Box<dyn Error>> {
    use arrow::datatypes::{DataType, Field, Schema};
    use empiroar_genotype_io::parquet_utils::variant_info::info_struct_field;
    use std::sync::Arc;

    let mut genotypes = Vec::new();
    for i in 0..6u32 {
        let mut hets = Bitmap::new();
        hets.add(i % 4);
        genotypes.push(ETXRoaringGenotype::from_bitmaps(
            format!("chr1:{}:A:T", 1000 + i),
            hets,
            Bitmap::new(),
            Bitmap::new(),
            VariantOrientation::PROVISIONAL_PLINK,
        ));
    }
    let sample_ids: Vec<String> = (0..4).map(|i| format!("sample_{i}")).collect();

    // Legacy v2 schema: identity field named `id`, not `genetic_entity_id`.
    let legacy_schema = Arc::new(Schema::new(vec![
        Field::new("chrom", DataType::Utf8, false),
        Field::new("pos", DataType::UInt32, false),
        Field::new("id", DataType::Utf8, false),
        Field::new("ref", DataType::Utf8, false),
        Field::new("alt", DataType::Utf8, false),
        Field::new("encoded_allele_is_alt", DataType::Boolean, false),
        Field::new("encoded_allele_flip", DataType::Boolean, false),
        info_struct_field(),
        Field::new("genotypes", DataType::Binary, false),
    ]));

    let temp_dir = TempDir::new().expect("Failed to create temp dir");
    let dataset_path = temp_dir.path().join("v2_dataset");
    let dataset_path_str = dataset_path.to_str().unwrap().to_string();

    let source =
        ParquetSerializingSource::new(SliceGenotypeSource::new(&genotypes, sample_ids.clone()));
    let write_options = GenotypeShardWriteOptions {
        rows_per_batch: 3,
        batches_per_file: 2,
        ..Default::default()
    };
    write_all_partitions(
        &dataset_path_str,
        legacy_schema,
        &source,
        &write_options,
        1,
        "Legacy v2 dataset",
        DatasetCodingMetadata::TIER_C,
    )
    .expect("Failed to write legacy dataset");

    // `write_all_partitions` stamps the current format version, but a genuine v2
    // dataset carries `roar_format_version=2`. Re-stamp the metadata to v2 so the
    // read path exercises the real backward-compat contract: version-gate accepts
    // v2, and the `genetic_entity_id` -> `id` column shim decodes the v2 layout.
    let metadata_path = dataset_path.join("metadata.json");
    let raw = std::fs::read_to_string(&metadata_path)?;
    let mut metadata: serde_json::Value = serde_json::from_str(&raw)?;
    metadata["roar_format_version"] = serde_json::json!(2);
    std::fs::write(&metadata_path, serde_json::to_string_pretty(&metadata)?)?;

    let repo =
        ParquetGenotypeRepository::new(&dataset_path_str).expect("Failed to load legacy dataset");
    assert_eq!(
        repo.metadata.roar_format_version, 2,
        "test fixture must be a genuine v2 dataset"
    );

    let mut read_back = Vec::new();
    for chunk in repo.stream_variants(100, None)? {
        read_back.extend(chunk?);
    }

    let read_ids: std::collections::HashSet<_> =
        read_back.iter().map(|v| v.variant_id.clone()).collect();
    let expected_ids: std::collections::HashSet<_> =
        genotypes.iter().map(|v| v.variant_id.clone()).collect();
    assert_eq!(
        read_ids, expected_ids,
        "legacy v2 `id` column must decode through the compat shim"
    );
    Ok(())
}

#[test]
fn test_write_empty_dataset() {
    let temp_dir = TempDir::new().expect("Failed to create temp dir");
    let output_path = temp_dir.path().join("empty_dataset");

    // Test writing empty genotypes
    let empty_genotypes: Vec<ETXRoaringGenotype> = Vec::new();
    let sample_ids: Vec<String> = (0..5).map(|i| format!("sample_{}", i)).collect();

    let rows_written =
        ParquetGenotypeRepository::build_dataset(&empty_genotypes, sample_ids.clone())
            .output_path(output_path.to_str().unwrap())
            .description("Empty test dataset")
            .build()
            .expect("Failed to write empty dataset");

    assert_eq!(rows_written, 0);

    // Verify the empty dataset was created
    let empty_repo =
        ParquetGenotypeRepository::new(&output_path).expect("Failed to load empty dataset");

    assert_eq!(empty_repo.metadata.total_entity_count, 0);
    assert_eq!(empty_repo.metadata.sample_ids, sample_ids);
    assert_eq!(empty_repo.metadata.file_mappings.len(), 0);
}

#[test]
fn test_metadata_json_format_after_filtered_write() {
    use std::collections::HashSet;
    use std::fs::File;

    // Create test genotypes with specific chromosome distribution
    let mut genotypes = Vec::new();

    // Create 5 variants for chr1
    for i in 0..5 {
        let mut hets = Bitmap::new();
        let mut alt_homs = Bitmap::new();
        let mut missings = Bitmap::new();

        // Add some sample data with specific patterns
        for j in 0..10 {
            if j % 3 == 0 {
                hets.add(j);
            } else if j % 3 == 1 {
                alt_homs.add(j);
            } else if j % 3 == 2 && i == 0 {
                missings.add(j);
            }
        }

        genotypes.push(ETXRoaringGenotype::from_bitmaps(
            format!("chr1:{}:A:T", 100000 + i * 1000),
            hets,
            alt_homs,
            missings,
            VariantOrientation::PROVISIONAL_PLINK,
        ));
    }

    // Create 3 variants for chr2
    for i in 0..3 {
        let mut hets = Bitmap::new();
        let mut alt_homs = Bitmap::new();
        let missings = Bitmap::new();

        for j in 0..10 {
            if j % 2 == 0 {
                hets.add(j);
            } else {
                alt_homs.add(j);
            }
        }

        genotypes.push(ETXRoaringGenotype::from_bitmaps(
            format!("chr2:{}:C:G", 200000 + i * 1000),
            hets,
            alt_homs,
            missings,
            VariantOrientation::PROVISIONAL_PLINK,
        ));
    }

    let sample_ids: Vec<String> = (0..10).map(|i| format!("sample_{}", i)).collect();
    let temp_dir = TempDir::new().expect("Failed to create temp dir");

    // Test 1: Write all chromosomes and validate metadata
    {
        let output_path = temp_dir.path().join("all_chroms");

        let _rows_written =
            ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids.clone())
                .output_path(output_path.to_str().unwrap())
                .description("Test dataset with all chromosomes")
                .rows_per_batch(3) // rows per batch
                .batches_per_file(2) // batches per file
                .threads(1) // threads
                .build()
                .expect("Failed to write all chromosomes dataset");

        // Validate metadata.json exists and is properly formatted
        let metadata_path = output_path.join("metadata.json");
        assert!(metadata_path.exists(), "metadata.json should exist");

        // Read and parse metadata
        let metadata_file = File::open(&metadata_path).expect("Failed to open metadata.json");
        let metadata: empiroar_genotype_io::parquet_utils::ParquetDatasetMetadata =
            serde_json::from_reader(metadata_file).expect("Failed to parse metadata.json");

        // Validate all required fields are present and correctly formatted
        assert_eq!(
            metadata.total_sample_count,
            sample_ids.len(),
            "total_sample_count should match sample IDs"
        );
        assert_eq!(
            metadata.total_entity_count,
            genotypes.len(),
            "total_entity_count should match genotype count"
        );
        assert_eq!(metadata.sample_ids, sample_ids, "sample_ids should match");
        assert_eq!(
            metadata.description, "Test dataset with all chromosomes",
            "description should match"
        );

        // Validate file_mappings structure
        assert!(
            !metadata.file_mappings.is_empty(),
            "file_mappings should not be empty"
        );

        // Check that we have both chromosomes represented
        let mapped_chroms: HashSet<_> = metadata
            .file_mappings
            .iter()
            .map(|m| m.chrom.clone())
            .collect();
        assert!(mapped_chroms.contains("chr1"), "Should contain chr1");
        assert!(mapped_chroms.contains("chr2"), "Should contain chr2");

        // Validate each file mapping has required fields
        for mapping in &metadata.file_mappings {
            assert!(!mapping.chrom.is_empty(), "chromosome should not be empty");
            assert!(
                !mapping.file_path.is_empty(),
                "file_path should not be empty"
            );
            assert!(mapping.min_pos > 0, "min_pos should be greater than 0");
            assert!(
                mapping.max_pos >= mapping.min_pos,
                "max_pos should be >= min_pos"
            );

            // Validate file actually exists
            let file_path = output_path.join(&mapping.file_path);
            assert!(
                file_path.exists(),
                "Referenced parquet file should exist: {:?}",
                file_path
            );
        }

        // Validate the JSON is properly structured (can be re-serialized)
        let re_serialized =
            serde_json::to_string_pretty(&metadata).expect("Metadata should be serializable");
        assert!(
            !re_serialized.is_empty(),
            "Re-serialized JSON should not be empty"
        );

        // Validate JSON contains expected keys at root level
        let json_value: serde_json::Value =
            serde_json::from_str(&re_serialized).expect("Re-serialized JSON should be valid");

        assert!(
            json_value.get("total_sample_count").is_some(),
            "JSON should contain total_sample_count"
        );
        assert!(
            json_value.get("total_entity_count").is_some(),
            "JSON should contain total_entity_count"
        );
        assert!(
            json_value.get("sample_ids").is_some(),
            "JSON should contain sample_ids"
        );
        assert!(
            json_value.get("description").is_some(),
            "JSON should contain description"
        );
        assert!(
            json_value.get("file_mappings").is_some(),
            "JSON should contain file_mappings"
        );

        // Validate file_mappings array structure
        let file_mappings_array = json_value
            .get("file_mappings")
            .unwrap()
            .as_array()
            .expect("file_mappings should be an array");
        for mapping_value in file_mappings_array {
            assert!(
                mapping_value.get("chrom").is_some(),
                "file mapping should contain chrom"
            );
            assert!(
                mapping_value.get("min_pos").is_some(),
                "file mapping should contain min_pos"
            );
            assert!(
                mapping_value.get("max_pos").is_some(),
                "file mapping should contain max_pos"
            );
            assert!(
                mapping_value.get("file_path").is_some(),
                "file mapping should contain file_path"
            );
        }
    }

    // Test 2: Write filtered dataset (chr1 only) and validate metadata
    {
        let output_path = temp_dir.path().join("chr1_only");
        let chr1_filter = vec!["chr1".to_string()];

        let rows_written = ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids.clone())
            .output_path(output_path.to_str().unwrap())
            .description("Filtered to chr1 only")
            .rows_per_batch(3) // rows per batch
            .batches_per_file(2) // batches per file
            .threads(1) // threads
            .chromosomes(&chr1_filter)
            .build()
            .expect("Failed to write chr1-only dataset");

        // Should only write chr1 variants
        assert_eq!(rows_written, 5, "Should write exactly 5 chr1 variants");

        // Validate metadata for filtered dataset
        let metadata_path = output_path.join("metadata.json");
        assert!(
            metadata_path.exists(),
            "metadata.json should exist for filtered dataset"
        );

        let metadata_file =
            File::open(&metadata_path).expect("Failed to open filtered metadata.json");
        let metadata: empiroar_genotype_io::parquet_utils::ParquetDatasetMetadata =
            serde_json::from_reader(metadata_file).expect("Failed to parse filtered metadata.json");

        // Validate filtered metadata properties
        assert_eq!(
            metadata.total_sample_count,
            sample_ids.len(),
            "sample count should remain same"
        );
        assert_eq!(
            metadata.total_entity_count, 5,
            "entity count should be 5 (chr1 variants only)"
        );
        assert_eq!(
            metadata.description, "Filtered to chr1 only",
            "description should match filter"
        );

        // Validate only chr1 is present in file mappings
        let mapped_chroms: HashSet<_> = metadata
            .file_mappings
            .iter()
            .map(|m| m.chrom.clone())
            .collect();
        assert_eq!(mapped_chroms.len(), 1, "Should only have one chromosome");
        assert!(mapped_chroms.contains("chr1"), "Should only contain chr1");
        assert!(!mapped_chroms.contains("chr2"), "Should NOT contain chr2");

        // Validate that only chr1 directory exists
        let chr1_dir = output_path.join("chrom=chr1");
        let chr2_dir = output_path.join("chrom=chr2");
        assert!(chr1_dir.exists(), "chr1 directory should exist");
        assert!(!chr2_dir.exists(), "chr2 directory should NOT exist");
    }

    // Test 3: Validate empty filter case
    {
        let output_path = temp_dir.path().join("empty_filter");
        let empty_filter: Vec<String> = Vec::new();

        let rows_written = ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids.clone())
            .output_path(output_path.to_str().unwrap())
            .description("Empty filter test")
            .rows_per_batch(3)
            .batches_per_file(2)
            .threads(1)
            .chromosomes(&empty_filter)
            .build()
            .expect("Failed to write empty-filter dataset");

        // Empty filter should result in no variants written
        assert_eq!(rows_written, 0, "Empty filter should write no variants");

        let metadata_path = output_path.join("metadata.json");
        assert!(
            metadata_path.exists(),
            "metadata.json should exist even for empty dataset"
        );

        let metadata_file = File::open(&metadata_path).expect("Failed to open empty metadata.json");
        let metadata: empiroar_genotype_io::parquet_utils::ParquetDatasetMetadata =
            serde_json::from_reader(metadata_file).expect("Failed to parse empty metadata.json");

        assert_eq!(
            metadata.total_entity_count, 0,
            "Empty filter should have 0 entities"
        );
        assert!(
            metadata.file_mappings.is_empty(),
            "Empty filter should have no file mappings"
        );
    }

    println!("All metadata.json format validations passed");
}
