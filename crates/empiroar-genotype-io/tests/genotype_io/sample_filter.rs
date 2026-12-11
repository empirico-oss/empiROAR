// Included into `genetic_entity_repo_test`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.
#[test]
fn test_stream_variants_with_sample_filtering() -> Result<(), Box<dyn Error>> {
    // Create test genotypes with known sample patterns
    let mut genotypes = Vec::new();

    // Create a test variant with specific sample patterns
    // Samples 0-9: pattern will be hets=[0,1,2], encoded_homs=[3,4,5], missings=[6,7], controls=[8,9]
    let mut test_variant = ETXRoaringGenotype::from_bitmaps(
        "chr1:100000:A:T".to_string(),
        croaring::Bitmap::new(),
        croaring::Bitmap::new(),
        croaring::Bitmap::new(),
        VariantOrientation::PROVISIONAL_PLINK,
    );

    // Set up known patterns
    test_variant.hets.add_range(0..3); // samples 0, 1, 2 are hets
    test_variant.encoded_homs.add_range(3..6); // samples 3, 4, 5 are alt homs
    test_variant.missings.add_range(6..8); // samples 6, 7 are originally missing
                                           // samples 8, 9 are controls (not in any bitmap)

    genotypes.push(test_variant);

    let sample_ids: Vec<String> = (0..10).map(|i| format!("sample_{}", i)).collect();

    // Write to temporary directory
    let temp_dir = TempDir::new().expect("Failed to create temp dir");
    let dataset_path = temp_dir.path().join("sample_filter_test");

    let rows_written = ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids.clone())
        .output_path(dataset_path.to_str().unwrap())
        .description("Sample filtering test dataset")
        .build()
        .expect("Failed to create test dataset");

    assert_eq!(rows_written, 1);

    // Load the repository
    let repo = ParquetGenotypeRepository::new(&dataset_path).expect("Failed to load test dataset");

    // Test 1: No filtering (should preserve original patterns)
    let unfiltered_iter = repo
        .stream_variants(1, None)
        .expect("Failed to stream without filtering");

    let mut unfiltered_variants = Vec::new();
    for chunk_result in unfiltered_iter {
        let chunk = chunk_result.expect("Error in unfiltered chunk");
        unfiltered_variants.extend(chunk);
    }

    assert_eq!(unfiltered_variants.len(), 1);
    let original = &unfiltered_variants[0];

    // Verify original patterns
    assert_eq!(original.hets.cardinality(), 3);
    assert!(original.hets.contains(0) && original.hets.contains(1) && original.hets.contains(2));
    assert_eq!(original.encoded_homs.cardinality(), 3);
    assert!(
        original.encoded_homs.contains(3)
            && original.encoded_homs.contains(4)
            && original.encoded_homs.contains(5)
    );
    assert_eq!(original.missings.cardinality(), 2);
    assert!(original.missings.contains(6) && original.missings.contains(7));

    // Test 2: Filter to specific samples - include some from each category
    let filter_sample_ids = vec![
        "sample_1".to_string(), // was het -> should remain het
        "sample_4".to_string(), // was alt_hom -> should remain alt_hom
        "sample_6".to_string(), // was missing -> should remain missing
        "sample_8".to_string(), // was control -> should remain control (not in any bitmap)
    ];

    let filtered_iter = repo
        .stream_variants(1, Some(&filter_sample_ids))
        .expect("Failed to stream with filtering");

    let mut filtered_variants = Vec::new();
    for chunk_result in filtered_iter {
        let chunk = chunk_result.expect("Error in filtered chunk");
        filtered_variants.extend(chunk);
    }

    assert_eq!(filtered_variants.len(), 1);
    let filtered = &filtered_variants[0];

    // Verify filtered results
    println!("=== Filtered Variant Analysis ===");
    println!("Hets: {:?}", filtered.hets.to_vec());
    println!("Alt homs: {:?}", filtered.encoded_homs.to_vec());
    println!("Missings: {:?}", filtered.missings.to_vec());

    // Check that only filtered samples remain in hets and encoded_homs
    // After filtering to ["sample_1", "sample_4", "sample_6", "sample_8"], the index mapping is:
    // sample_1 (was het, old index 1) -> new index 0
    // sample_4 (was alt_hom, old index 4) -> new index 1
    // sample_6 (was missing, old index 6) -> new index 2
    // sample_8 (was control, old index 8) -> new index 3

    assert_eq!(
        filtered.hets.cardinality(),
        1,
        "Should have 1 het after filtering"
    );
    assert!(
        filtered.hets.contains(0),
        "sample_1 should be het at new index 0"
    );

    assert_eq!(
        filtered.encoded_homs.cardinality(),
        1,
        "Should have 1 alt_hom after filtering"
    );
    assert!(
        filtered.encoded_homs.contains(1),
        "sample_4 should be alt_hom at new index 1"
    );

    // Check missings - should include:
    // - sample_6 (originally missing) -> at new index 2
    // - Samples that were originally non-missing but got filtered out are moved to missing bitmap
    //   but those samples don't exist in the filtered sample set, so they're not represented

    assert_eq!(
        filtered.missings.cardinality(),
        1,
        "Should have 1 missing sample after filtering"
    );
    assert!(
        filtered.missings.contains(2),
        "sample_6 should be missing at new index 2"
    );

    // sample_8 was control (not in any bitmap originally) and is in filter at new index 3
    // It should remain as control (not in any bitmap)
    assert!(!filtered.hets.contains(3), "sample_8 should not be het");
    assert!(
        !filtered.encoded_homs.contains(3),
        "sample_8 should not be alt_hom"
    );
    assert!(
        !filtered.missings.contains(3),
        "sample_8 should not be missing (was control)"
    );

    // Test 3: Filter to samples that were originally missing or controls
    let missing_control_filter = vec![
        "sample_6".to_string(), // was missing
        "sample_7".to_string(), // was missing
        "sample_8".to_string(), // was control
        "sample_9".to_string(), // was control
    ];

    let missing_control_iter = repo
        .stream_variants(1, Some(&missing_control_filter))
        .expect("Failed to stream with missing/control filter");

    let mut missing_control_variants = Vec::new();
    for chunk_result in missing_control_iter {
        let chunk = chunk_result.expect("Error in missing/control chunk");
        missing_control_variants.extend(chunk);
    }

    assert_eq!(missing_control_variants.len(), 1);
    let mc_filtered = &missing_control_variants[0];

    // Should have no hets or alt_homs (all samples were missing or controls)
    assert_eq!(
        mc_filtered.hets.cardinality(),
        0,
        "Should have no hets when filtering to missing/controls"
    );
    assert_eq!(
        mc_filtered.encoded_homs.cardinality(),
        0,
        "Should have no alt_homs when filtering to missing/controls"
    );

    // After filtering to ["sample_6", "sample_7", "sample_8", "sample_9"]:
    // sample_6 (was missing, old index 6) -> new index 0
    // sample_7 (was missing, old index 7) -> new index 1
    // sample_8 (was control, old index 8) -> new index 2
    // sample_9 (was control, old index 9) -> new index 3

    assert_eq!(
        mc_filtered.missings.cardinality(),
        2,
        "Should have 2 missing samples"
    );
    assert!(
        mc_filtered.missings.contains(0),
        "sample_6 should be missing at new index 0"
    );
    assert!(
        mc_filtered.missings.contains(1),
        "sample_7 should be missing at new index 1"
    );

    // Control samples (sample_8, sample_9) should remain as controls (not in any bitmap)
    assert!(
        !mc_filtered.missings.contains(2),
        "sample_8 should remain as control"
    );
    assert!(
        !mc_filtered.missings.contains(3),
        "sample_9 should remain as control"
    );

    // Test 4: Filter to non-existent samples
    let nonexistent_filter = vec![
        "sample_100".to_string(), // doesn't exist
        "sample_200".to_string(), // doesn't exist
    ];

    let empty_iter = repo
        .stream_variants(1, Some(&nonexistent_filter))
        .expect("Failed to stream with non-existent filter");

    let mut empty_variants = Vec::new();
    for chunk_result in empty_iter {
        let chunk = chunk_result.expect("Error in empty chunk");
        empty_variants.extend(chunk);
    }

    assert_eq!(empty_variants.len(), 1);
    let empty_filtered = &empty_variants[0];

    // When filtering to non-existent samples, no samples match the filter
    // So all bitmaps should be empty (no samples in the filtered set)
    assert_eq!(
        empty_filtered.hets.cardinality(),
        0,
        "Should have no hets for non-existent samples"
    );
    assert_eq!(
        empty_filtered.encoded_homs.cardinality(),
        0,
        "Should have no alt_homs for non-existent samples"
    );
    assert_eq!(
        empty_filtered.missings.cardinality(),
        0,
        "Should have no missing samples for non-existent samples"
    );

    println!("All sample filtering tests passed!");
    Ok(())
}

