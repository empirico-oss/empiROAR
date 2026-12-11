// Included into `genetic_entity_repo_test`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.
#[test]
fn test_export_by_variant_ids_convenience_method() {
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
        // Test the convenience method export_by_variant_ids
        let output_dir = temp_dir.path().join("variant_ids_convenience");

        let _rows_written = repo
            .export_by_variant_ids(
                &variant_ids,
                output_dir.to_str().unwrap(),
                "Convenience method test",
            )
            .expect("Failed to export using convenience method");

        // Verify the exported dataset
        let exported_repo =
            ParquetGenotypeRepository::new(&output_dir).expect("Failed to load exported dataset");

        assert_eq!(
            exported_repo.metadata.description,
            "Convenience method test"
        );
        assert_eq!(exported_repo.metadata.sample_ids, repo.metadata.sample_ids);
        assert!(exported_repo.metadata.total_entity_count <= variant_ids.len());
        assert!(exported_repo.metadata.total_entity_count > 0);
    }
}

#[test]
fn test_export_by_position_range_convenience_method() {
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
        // Test the convenience method export_by_position_range
        let output_dir = temp_dir.path().join("position_range_convenience");

        let _rows_written = repo
            .export_by_position_range(
                first_chrom,
                1,
                u32::MAX,
                output_dir.to_str().unwrap(),
                "Position range convenience test",
            )
            .expect("Failed to export using position range convenience method");

        // Verify the exported dataset
        let exported_repo =
            ParquetGenotypeRepository::new(&output_dir).expect("Failed to load exported dataset");

        assert_eq!(
            exported_repo.metadata.description,
            "Position range convenience test"
        );
        assert_eq!(exported_repo.metadata.sample_ids, repo.metadata.sample_ids);

        // Should contain the filtered chromosome
        let exported_chroms: std::collections::HashSet<_> = exported_repo
            .metadata
            .file_mappings
            .iter()
            .map(|m| m.chrom.clone())
            .collect();

        // The exported dataset should only contain variants that passed the filter
        assert!(exported_chroms.is_subset(&available_chroms));
    }
}

#[test]
fn test_trait_method_vs_static_method_separation() {
    // This test demonstrates the proper separation between:
    // 1. Static methods for creating datasets from raw data
    // 2. Trait methods for exporting from existing repositories

    let temp_dir = TempDir::new().expect("Failed to create temp dir");
    let sample_ids: Vec<String> = (0..10).map(|i| format!("sample_{}", i)).collect();

    // Create test genotypes
    let mut genotypes = Vec::new();
    for i in 0..5 {
        let mut hets = Bitmap::new();
        let mut alt_homs = Bitmap::new();
        let missings = Bitmap::new();

        hets.add_range(0..3);
        alt_homs.add_range(3..6);

        genotypes.push(ETXRoaringGenotype::from_bitmaps(
            format!("chr1:{}:A:T", 100000 + i * 1000),
            hets,
            alt_homs,
            missings,
            VariantOrientation::PROVISIONAL_PLINK,
        ));
    }

    // 1. Create initial dataset using STATIC method (from raw data)
    let initial_path = temp_dir.path().join("initial_dataset");
    let rows_written = ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids.clone())
        .output_path(initial_path.to_str().unwrap())
        .description("Initial dataset")
        .rows_per_batch(3)
        .batches_per_file(2)
        .threads(1)
        .build()
        .expect("Failed to create initial dataset");

    assert_eq!(rows_written, genotypes.len());

    // 2. Load the dataset as a repository
    let repo = ParquetGenotypeRepository::new(&initial_path).expect("Failed to load repository");

    // 3. Export from repository using TRAIT method (from existing data)
    let export_path = temp_dir.path().join("exported_dataset");
    let exported_rows = repo
        .export_by_position_range(
            "chr1",
            100000,
            105000,
            export_path.to_str().unwrap(),
            "Exported subset",
        )
        .expect("Failed to export using trait method");

    // Verify both datasets
    let exported_repo =
        ParquetGenotypeRepository::new(&export_path).expect("Failed to load exported dataset");

    assert!(exported_rows > 0);
    assert!(exported_rows <= rows_written); // Exported should be subset
    assert_eq!(exported_repo.metadata.description, "Exported subset");
    assert_eq!(exported_repo.metadata.sample_ids, repo.metadata.sample_ids);

    println!(
        "Static method created {} variants, trait method exported {} variants",
        rows_written, exported_rows
    );
}
