// Included into `genetic_entity_repo_test`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.
#[test]
fn test_new_repository() {
    let (_temp_dir, dataset_path) = create_test_dataset();

    // Create a repository instance
    let repo = ParquetGenotypeRepository::new(&dataset_path).expect("Failed to create repository");

    // Basic validation
    assert!(!repo.metadata.sample_ids.is_empty());
    assert!(!repo.metadata.file_mappings.is_empty());

    // Check that chromosome mapping was created
    assert!(!repo.chrom_file_map.is_empty());

    // Clean up is handled by temp_dir going out of scope
}

#[test]
fn test_get_by_variant_id() {
    let (_temp_dir, dataset_path) = create_test_dataset();
    let repo = ParquetGenotypeRepository::new(&dataset_path).expect("Failed to create repository");

    // Get available chromosomes from the repo's metadata
    let chrom = &repo.metadata.file_mappings[0].chrom;

    // Construct a valid variant ID using the format expected by the implementation
    let variant_id = format!("{}:100001:A:T", chrom);

    // Try to get the variant
    let _result = repo
        .get_by_variant_id(&variant_id)
        .expect("Failed to query variant");

    // The simulated data may not contain this exact variant ID,
    // but we can test that the method executes without error

    // Try a non-existent variant ID
    let non_existent = "invalid:999999:X:Y";
    let result_none = repo
        .get_by_variant_id(non_existent)
        .expect("Failed to query non-existent variant");
    assert!(result_none.is_none());
}

#[test]
fn test_get_by_variant_ids() {
    let (_temp_dir, dataset_path) = create_test_dataset();
    let repo = ParquetGenotypeRepository::new(&dataset_path).expect("Failed to create repository");

    // Get first chromosome from metadata
    let chrom = &repo.metadata.file_mappings[0].chrom;

    // Create a few variant IDs
    let variant_ids = vec![
        format!("{}:100001:A:T", chrom),
        format!("{}:100002:C:G", chrom),
        format!("{}:100003:G:A", chrom),
    ];

    // Query these variants
    let _result_iter = repo
        .get_by_variant_ids(&variant_ids)
        .expect("Failed to query variants");

    // Test with empty list
    let empty_iter = repo
        .get_by_variant_ids(&[])
        .expect("Failed with empty list");
    let empty_results: Vec<_> = empty_iter
        .collect::<Result<Vec<_>, _>>()
        .expect("Empty iterator error");
    assert!(empty_results.is_empty());
}

#[test]
fn test_stream_by_position() {
    let (_temp_dir, dataset_path) = create_test_dataset();
    let repo = ParquetGenotypeRepository::new(&dataset_path).expect("Failed to create repository");

    // Get first chromosome from metadata
    let chrom = &repo.metadata.file_mappings[0].chrom;
    let min_pos = repo.metadata.file_mappings[0].min_pos as u64;
    let max_pos = repo.metadata.file_mappings[0].max_pos as u64;

    // Query a range that should include some variants
    let _result_iter = repo
        .stream_by_position(chrom, min_pos, max_pos)
        .expect("Failed to query position range");

    let out_of_range_iter = repo
        .stream_by_position("nonexistent", 0, 10)
        .expect("Failed with out-of-range query");
    let out_of_range_results: Vec<_> = out_of_range_iter
        .collect::<Result<Vec<_>, _>>()
        .expect("Out-of-range iterator error");
    assert!(out_of_range_results.is_empty());
}

#[test]
fn test_stream_variants() {
    let (_temp_dir, dataset_path) = create_test_dataset();
    let repo = ParquetGenotypeRepository::new(&dataset_path).expect("Failed to create repository");

    // Stream all variants with a chunk size of 2
    let chunk_size = 2;
    let result_iter = repo
        .stream_variants(chunk_size, None)
        .expect("Failed to stream variants");

    // Process the stream
    let mut chunk_count = 0;
    let mut total_variants = 0;

    for chunk_result in result_iter {
        let chunk = chunk_result.expect("Error in variant chunk");
        chunk_count += 1;

        // Note: chunk_size parameter is deprecated - chunks are based on Parquet row groups for optimal I/O
        // Each chunk should contain some variants but may exceed requested chunk_size due to row group boundaries
        assert!(
            !chunk.is_empty(),
            "Each chunk should contain at least one variant"
        );

        total_variants += chunk.len();
    }

    println!(
        "Streamed {} chunks with a total of {} variants",
        chunk_count, total_variants
    );

    // Given the small synthetic dataset, there should be some variants
    assert!(total_variants > 0);
}

#[test]
fn test_file_path_resolution() {
    let (_temp_dir, dataset_path) = create_test_dataset();
    let repo = ParquetGenotypeRepository::new(&dataset_path).expect("Failed to create repository");

    // For local filesystem, resolve_file_path should return an absolute path
    // that joins base_path with the relative path from metadata.
    if let Some(mapping) = repo.metadata.file_mappings.first() {
        let resolved = repo.resolve_file_path(&mapping.file_path);
        let resolved_path = std::path::Path::new(&resolved);
        assert!(
            resolved_path.exists(),
            "Resolved file path should exist: {}",
            resolved
        );
        assert!(
            resolved_path.is_absolute(),
            "Local resolved path should be absolute: {}",
            resolved
        );
    }
}

#[test]
fn test_error_handling() {
    // Test with non-existent directory
    let result = ParquetGenotypeRepository::new("/non/existent/path");
    assert!(result.is_err(), "Should fail with non-existent path");

    // Create a valid repo for error testing
    let (_temp_dir, dataset_path) = create_test_dataset();
    let repo = ParquetGenotypeRepository::new(&dataset_path).expect("Failed to create repository");

    // Test with malformed variant ID
    let result = repo.get_by_variant_id("malformed");
    assert!(
        result.is_ok(),
        "Should handle malformed variant IDs gracefully"
    );
    let variant = result.expect("Error unwrapping result");
    assert!(
        variant.is_none(),
        "Should return None for malformed variant ID"
    );
}

#[test]
fn test_slice_variant_source() {
    // Create test genotypes
    let mut genotypes = Vec::new();

    for i in 0..5 {
        let mut hets = Bitmap::new();
        let mut alt_homs = Bitmap::new();
        let mut missings = Bitmap::new();

        // Add some sample data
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

    // Add genotypes for chr2 as well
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

    // Create SliceGenotypeSource wrapped for parquet rendering
    let source =
        ParquetSerializingSource::new(SliceGenotypeSource::new(&genotypes, sample_ids.clone()));

    // Test basic functionality
    let chromosomes = source.get_chromosomes();
    assert_eq!(chromosomes.len(), 2);
    assert!(chromosomes.contains(&"chr1".to_string()));
    assert!(chromosomes.contains(&"chr2".to_string()));

    // Test variants per chromosome
    assert_eq!(source.get_variants_per_chrom("chr1"), 5);
    assert_eq!(source.get_variants_per_chrom("chr2"), 3);
    assert_eq!(source.get_variants_per_chrom("chr3"), 0);

    // Test sample IDs
    assert_eq!(source.get_sample_ids(), sample_ids);

    // Test batch generation
    let schema = make_genotypes_schema();
    let batch = source.generate_batch("chr1", 0, 3, schema).unwrap();
    assert_eq!(batch.num_rows(), 3);
}

