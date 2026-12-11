use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::VariantOrientation;
use empiroar_genotype_io::genetic_entity_repo::{GenotypeRepository, ParquetGenotypeRepository};
use empiroar_repos::covariate_repo::{CovariateRepository, ParquetCovariateRepository};
use empiroar_repos::phenotype_repo::{ParquetWidePhenotypeRepo, PhenotypeRepository};
use polars::datatypes::AnyValue;
use polars::prelude::*;
use std::error::Error;
use std::fs;
use tempfile::tempdir;

#[test]
fn test_get_binary_non_null_sample_ids_order_preservation() -> Result<(), Box<dyn Error>> {
    // Create test data with specific sample order and some missing data
    let temp_dir = tempdir()?;
    let phenotype_dir = temp_dir.path().join("phenotypes");
    fs::create_dir_all(&phenotype_dir)?;

    // Original sample order from repository
    let original_sample_order = vec![
        "sample_C".to_string(),
        "sample_A".to_string(),
        "sample_D".to_string(),
        "sample_B".to_string(),
        "sample_E".to_string(),
    ];

    // Create phenotype with some missing data
    let sample_ids = StringChunked::new(
        "eid".into(),
        &["sample_C", "sample_A", "sample_D", "sample_B", "sample_E"],
    )
    .into_series();

    let phenotype1 = Int32Chunked::new(
        "TestPhenotype".into(),
        &[
            None,    // sample_C: missing
            Some(1), // sample_A: control
            Some(2), // sample_D: case
            None,    // sample_B: missing
            Some(2), // sample_E: case
        ],
    )
    .into_series();

    let df = DataFrame::new_infer_height(vec![sample_ids.into(), phenotype1.into()])?;
    let phenotype_file = phenotype_dir.join("test_phenotype.parquet");

    let mut file = std::fs::File::create(&phenotype_file)?;
    ParquetWriter::new(&mut file).finish(&mut df.clone())?;

    println!("Original sample order: {:?}", original_sample_order);

    // Create repository with original sample order
    let repo = ParquetWidePhenotypeRepo::new(
        &phenotype_dir,
        original_sample_order.clone(),
        Some("eid".to_string()),
    );

    // Test 1: Get all non-null samples (should preserve original order)
    let phenotype_ids = vec!["TestPhenotype".to_string()];
    let non_null_ids = repo.get_binary_non_null_sample_ids(&phenotype_ids)?;

    println!("Non-null samples: {:?}", non_null_ids);

    // Should have samples A, D, E in original order (C and B are missing)
    let expected_full = vec![
        "sample_A".to_string(),
        "sample_D".to_string(),
        "sample_E".to_string(),
    ];
    assert_eq!(
        non_null_ids, expected_full,
        "Should preserve original order for non-null samples"
    );

    // Test 2: Create filtered repository with smaller reordered sample list
    let filtered_sample_order = vec![
        "sample_B".to_string(), // This one is missing in phenotype
        "sample_E".to_string(), // This one has data
        "sample_A".to_string(), // This one has data
    ];

    println!("Filtered sample order: {:?}", filtered_sample_order);

    let filtered_repo = ParquetWidePhenotypeRepo::new(
        &phenotype_dir,
        filtered_sample_order.clone(),
        Some("eid".to_string()),
    );
    let filtered_non_null = filtered_repo.get_binary_non_null_sample_ids(&phenotype_ids)?;

    println!("Filtered non-null samples: {:?}", filtered_non_null);

    // Should have samples E, A in the filtered order (B is missing)
    let expected_filtered = vec!["sample_E".to_string(), "sample_A".to_string()];
    assert_eq!(
        filtered_non_null, expected_filtered,
        "Should respect filtered repository order"
    );

    // Test 3: Verify the actual phenotype data is correctly reordered
    let phenotypes = filtered_repo.get_binary_phenotypes_by_ids(&phenotype_ids)?;
    assert_eq!(phenotypes.len(), 1, "Should have one phenotype");

    let phenotype_bitmap = &phenotypes[0];
    println!(
        "Phenotype bitmap cases: {:?}",
        phenotype_bitmap.cases.iter().collect::<Vec<_>>()
    );
    println!(
        "Phenotype bitmap missing: {:?}",
        phenotype_bitmap.missing.iter().collect::<Vec<_>>()
    );

    // Debug: Let's also check the original repository to compare
    let original_phenotypes = repo.get_binary_phenotypes_by_ids(&phenotype_ids)?;
    let original_bitmap = &original_phenotypes[0];
    println!(
        "ORIGINAL bitmap cases: {:?}",
        original_bitmap.cases.iter().collect::<Vec<_>>()
    );
    println!(
        "ORIGINAL bitmap missing: {:?}",
        original_bitmap.missing.iter().collect::<Vec<_>>()
    );

    // Expected after filtering to [sample_B, sample_E, sample_A]:
    // - Original sample_B (was at index 3, missing) -> now at index 0, should be missing
    // - Original sample_E (was at index 4, case) -> now at index 1, should be in cases
    // - Original sample_A (was at index 1, control) -> now at index 2, should NOT be in cases

    println!("Expected for filtered order [sample_B, sample_E, sample_A]:");
    println!("   Index 0 (sample_B): should be missing (was missing in original)");
    println!("   Index 1 (sample_E): should be case (was case in original)");
    println!("   Index 2 (sample_A): should be control (was control in original)");

    // Check if data was actually reordered
    println!("Testing actual bitmap contents:");
    for i in 0..3 {
        let is_case = phenotype_bitmap.cases.contains(i);
        let is_missing = phenotype_bitmap.missing.contains(i);
        let is_control = !is_case && !is_missing;
        println!(
            "   Index {}: case={}, missing={}, control={}",
            i, is_case, is_missing, is_control
        );
    }

    // Positive assertions: verify exact bitmap contents

    // Missing bitmap should contain exactly index 0 (sample_B)
    let expected_missing: Vec<u32> = vec![0];
    let actual_missing: Vec<u32> = phenotype_bitmap.missing.iter().collect();
    assert_eq!(
        actual_missing, expected_missing,
        "Missing bitmap should contain exactly [0] (sample_B)"
    );

    // Cases bitmap should contain exactly index 1 (sample_E)
    let expected_cases: Vec<u32> = vec![1];
    let actual_cases: Vec<u32> = phenotype_bitmap.cases.iter().collect();
    assert_eq!(
        actual_cases, expected_cases,
        "Cases bitmap should contain exactly [1] (sample_E)"
    );

    // Individual assertions for clarity
    assert!(
        phenotype_bitmap.missing.contains(0),
        "sample_B should be missing (index 0)"
    );
    assert!(
        !phenotype_bitmap.missing.contains(1),
        "sample_E should NOT be missing (index 1)"
    );
    assert!(
        !phenotype_bitmap.missing.contains(2),
        "sample_A should NOT be missing (index 2)"
    );

    assert!(
        !phenotype_bitmap.cases.contains(0),
        "sample_B should NOT be a case (index 0)"
    );
    assert!(
        phenotype_bitmap.cases.contains(1),
        "sample_E should be a case (index 1)"
    );
    assert!(
        !phenotype_bitmap.cases.contains(2),
        "sample_A should NOT be a case (index 2)"
    );

    // Verify cardinalities
    assert_eq!(
        phenotype_bitmap.missing.cardinality(),
        1,
        "Should have exactly 1 missing sample"
    );
    assert_eq!(
        phenotype_bitmap.cases.cardinality(),
        1,
        "Should have exactly 1 case sample"
    );

    println!("Order preservation and data reordering test passed!");

    Ok(())
}

#[test]
fn test_covariate_order_preservation_and_reordering() -> Result<(), Box<dyn Error>> {
    // Create test data with specific sample order and covariate values
    let temp_dir = tempdir()?;
    let covariate_dir = temp_dir.path().join("covariates");
    fs::create_dir_all(&covariate_dir)?;

    // Original sample order from repository
    let original_sample_order = vec![
        "sample_C".to_string(),
        "sample_A".to_string(),
        "sample_D".to_string(),
        "sample_B".to_string(),
        "sample_E".to_string(),
    ];

    // Create covariate data with distinct values for each sample
    let sample_ids = StringChunked::new(
        "eid".into(),
        &["sample_C", "sample_A", "sample_D", "sample_B", "sample_E"],
    )
    .into_series();

    let age_covariate = Float64Chunked::new(
        "EstimatedAge".into(),
        &[30.0, 25.0, 40.0, 35.0, 28.0], // Distinct values for each sample
    )
    .into_series();

    let sex_covariate = Int32Chunked::new(
        "Sex".into(),
        &[1, 0, 1, 0, 1], // Alternating values
    )
    .into_series();

    let df = DataFrame::new_infer_height(vec![
        sample_ids.into(),
        age_covariate.into(),
        sex_covariate.into(),
    ])?;
    let covariate_file = covariate_dir.join("test_covariates.parquet");

    let mut file = std::fs::File::create(&covariate_file)?;
    ParquetWriter::new(&mut file).finish(&mut df.clone())?;

    // Debug: check what we actually wrote to the file
    println!("Original DataFrame columns: {:?}", df.get_column_names());
    println!("Original DataFrame shape: {}x{}", df.height(), df.width());
    println!("Original sample order: {:?}", original_sample_order);

    // Debug: read back the file to verify it was written correctly
    let read_back_df = ParquetReader::new(std::fs::File::open(&covariate_file)?).finish()?;
    println!(
        "Read back DataFrame columns: {:?}",
        read_back_df.get_column_names()
    );
    println!(
        "Read back DataFrame shape: {}x{}",
        read_back_df.height(),
        read_back_df.width()
    );
    if let Ok(eid_column) = read_back_df.column("eid") {
        println!(
            "Sample IDs in file: {:?}",
            eid_column.str().unwrap().no_null_iter().collect::<Vec<_>>()
        );
    }
    if let Ok(age_column) = read_back_df.column("EstimatedAge") {
        println!(
            "EstimatedAge values: {:?}",
            age_column.f64().unwrap().no_null_iter().collect::<Vec<_>>()
        );
    }

    // Create repository with original sample order
    let repo = ParquetCovariateRepository::new(
        &covariate_dir,
        original_sample_order.clone(),
        Some("eid".to_string()),
    );

    // Test 1: Get covariates with original order
    println!("Attempting to get covariates...");
    println!(
        "Repository sample IDs: {:?}",
        repo.get_original_sample_ids()
    );
    let original_covariates = match repo.get_covariates() {
        Ok(covars) => covars,
        Err(e) => {
            println!("Error getting covariates: {}", e);
            return Err(e);
        }
    };

    println!(
        "Original covariate matrix shape: {}x{}",
        original_covariates.height(),
        original_covariates.width()
    );

    // Verify original data mapping - check first few rows
    let age_column = original_covariates.column("EstimatedAge")?;
    let sex_column = original_covariates.column("Sex")?;

    // sample_C should be first (age=30.0, sex=1)
    assert_eq!(
        age_column.get(0)?,
        AnyValue::Float64(30.0),
        "sample_C age should be 30.0"
    );
    assert_eq!(
        sex_column.get(0)?,
        AnyValue::Int32(1),
        "sample_C sex should be 1"
    );

    // sample_A should be second (age=25.0, sex=0)
    assert_eq!(
        age_column.get(1)?,
        AnyValue::Float64(25.0),
        "sample_A age should be 25.0"
    );
    assert_eq!(
        sex_column.get(1)?,
        AnyValue::Int32(0),
        "sample_A sex should be 0"
    );

    // Test 2: Create filtered repository with reordered sample list
    let filtered_sample_order = vec![
        "sample_B".to_string(), // Was index 3: age=35.0, sex=0
        "sample_E".to_string(), // Was index 4: age=28.0, sex=1
        "sample_A".to_string(), // Was index 1: age=25.0, sex=0
    ];

    println!("Filtered sample order: {:?}", filtered_sample_order);

    let filtered_repo = ParquetCovariateRepository::new(
        &covariate_dir,
        filtered_sample_order.clone(),
        Some("eid".to_string()),
    );
    let filtered_covariates = filtered_repo.get_covariates()?;

    println!(
        "Filtered covariate matrix shape: {}x{}",
        filtered_covariates.height(),
        filtered_covariates.width()
    );

    // Test 3: Verify data is correctly reordered
    let filtered_age_column = filtered_covariates.column("EstimatedAge")?;
    let filtered_sex_column = filtered_covariates.column("Sex")?;

    // Expected after filtering to [sample_B, sample_E, sample_A]:
    // Index 0 (sample_B): age=35.0, sex=0 (was originally at index 3)
    // Index 1 (sample_E): age=28.0, sex=1 (was originally at index 4)
    // Index 2 (sample_A): age=25.0, sex=0 (was originally at index 1)

    println!("Expected for filtered order [sample_B, sample_E, sample_A]:");
    println!("   Index 0 (sample_B): age=35.0, sex=0");
    println!("   Index 1 (sample_E): age=28.0, sex=1");
    println!("   Index 2 (sample_A): age=25.0, sex=0");

    // Positive assertions: verify exact values after reordering
    assert_eq!(
        filtered_age_column.get(0)?,
        AnyValue::Float64(35.0),
        "Index 0 (sample_B) age should be 35.0"
    );
    assert_eq!(
        filtered_sex_column.get(0)?,
        AnyValue::Int32(0),
        "Index 0 (sample_B) sex should be 0"
    );

    assert_eq!(
        filtered_age_column.get(1)?,
        AnyValue::Float64(28.0),
        "Index 1 (sample_E) age should be 28.0"
    );
    assert_eq!(
        filtered_sex_column.get(1)?,
        AnyValue::Int32(1),
        "Index 1 (sample_E) sex should be 1"
    );

    assert_eq!(
        filtered_age_column.get(2)?,
        AnyValue::Float64(25.0),
        "Index 2 (sample_A) age should be 25.0"
    );
    assert_eq!(
        filtered_sex_column.get(2)?,
        AnyValue::Int32(0),
        "Index 2 (sample_A) sex should be 0"
    );

    // Verify matrix dimensions
    assert_eq!(
        filtered_covariates.height(),
        3,
        "Should have exactly 3 samples after filtering"
    );
    println!(
        "Filtered covariate columns: {:?}",
        filtered_covariates.get_column_names()
    );
    assert_eq!(
        filtered_covariates.width(),
        4,
        "Should have exactly 4 columns (eid + master_index + 2 covariates)"
    );

    println!("Covariate order preservation and data reordering test passed!");

    Ok(())
}

#[test]
fn test_genotype_repository_sample_filtering_and_order_preservation() -> Result<(), Box<dyn Error>>
{
    // Create test genotype data with specific sample patterns
    let temp_dir = tempdir()?;
    let genotype_dir = temp_dir.path().join("genotypes");

    // Original sample order for the repository
    let original_sample_order = vec![
        "sample_C".to_string(),
        "sample_A".to_string(),
        "sample_D".to_string(),
        "sample_B".to_string(),
        "sample_E".to_string(),
    ];

    println!("Original sample order: {:?}", original_sample_order);

    // Create test genotype variants with distinct patterns for each sample
    let mut test_variants = Vec::new();

    // Variant 1: chr1:12345:A:T - Specific pattern to verify filtering
    let mut variant1_hets = Bitmap::new();
    let mut variant1_alt_homs = Bitmap::new();
    let mut variant1_missings = Bitmap::new();

    // sample_C (index 0): missing
    variant1_missings.add(0);
    // sample_A (index 1): heterozygous
    variant1_hets.add(1);
    // sample_D (index 2): homozygous alternate
    variant1_alt_homs.add(2);
    // sample_B (index 3): reference homozygous (none of the bitmaps)
    // sample_E (index 4): heterozygous
    variant1_hets.add(4);

    test_variants.push(ETXRoaringGenotype::from_bitmaps(
        "chr1:12345:A:T".to_string(),
        variant1_hets,
        variant1_alt_homs,
        variant1_missings,
        VariantOrientation::PROVISIONAL_PLINK,
    ));

    // Variant 2: chr1:67890:G:C - Different pattern
    let mut variant2_hets = Bitmap::new();
    let mut variant2_alt_homs = Bitmap::new();
    let mut variant2_missings = Bitmap::new();

    // sample_C (index 0): heterozygous
    variant2_hets.add(0);
    // sample_A (index 1): reference homozygous
    // sample_D (index 2): missing
    variant2_missings.add(2);
    // sample_B (index 3): homozygous alternate
    variant2_alt_homs.add(3);
    // sample_E (index 4): reference homozygous

    test_variants.push(ETXRoaringGenotype::from_bitmaps(
        "chr1:67890:G:C".to_string(),
        variant2_hets,
        variant2_alt_homs,
        variant2_missings,
        VariantOrientation::PROVISIONAL_PLINK,
    ));

    // Create the parquet genotype repository
    let rows_written =
        ParquetGenotypeRepository::build_dataset(&test_variants, original_sample_order.clone())
            .output_path(genotype_dir.to_str().unwrap())
            .description("Test genotype data for sample filtering")
            .build()?;

    println!("Created genotype repository with {} variants", rows_written);

    // Load the repository
    let repo = ParquetGenotypeRepository::new(&genotype_dir)?;

    // Test 1: Stream all variants without filtering (should have all samples)
    println!("Test 1: Stream all variants without sample filtering");
    let all_variants_stream = repo.stream_variants(10, None)?;

    let mut all_variants = Vec::new();
    for chunk_result in all_variants_stream {
        all_variants.extend(chunk_result?);
    }

    assert_eq!(
        all_variants.len(),
        2,
        "Should have 2 variants without filtering"
    );

    // Verify variant 1 original pattern
    let variant1_original = &all_variants[0];
    println!(
        "Variant 1 original - hets: {:?}, alt_homs: {:?}, missings: {:?}",
        variant1_original.hets.iter().collect::<Vec<_>>(),
        variant1_original.encoded_homs.iter().collect::<Vec<_>>(),
        variant1_original.missings.iter().collect::<Vec<_>>()
    );

    // Test 2: Stream variants with sample filtering - specific reordered subset
    println!("Test 2: Stream variants with sample filtering [sample_B, sample_E, sample_A]");
    let filtered_sample_order = vec![
        "sample_B".to_string(), // Was index 3
        "sample_E".to_string(), // Was index 4
        "sample_A".to_string(), // Was index 1
    ];

    println!("Filtered sample order: {:?}", filtered_sample_order);

    let filtered_stream = repo.stream_variants(10, Some(&filtered_sample_order))?;

    let mut filtered_variants = Vec::new();
    for chunk_result in filtered_stream {
        filtered_variants.extend(chunk_result?);
    }

    assert_eq!(
        filtered_variants.len(),
        2,
        "Should have 2 variants with filtering"
    );

    // Test 3: Verify sample filtering and reordering for variant 1
    let variant1_filtered = &filtered_variants[0];
    println!(
        "Variant 1 filtered - hets: {:?}, alt_homs: {:?}, missings: {:?}",
        variant1_filtered.hets.iter().collect::<Vec<_>>(),
        variant1_filtered.encoded_homs.iter().collect::<Vec<_>>(),
        variant1_filtered.missings.iter().collect::<Vec<_>>()
    );

    // After filtering to [sample_B, sample_E, sample_A] -> correct re-indexed behavior:
    // Original: sample_B(3)=ref, sample_E(4)=het, sample_A(1)=het
    // Filtered and re-indexed: index 0 (sample_B)=ref, index 1 (sample_E)=het, index 2 (sample_A)=het

    println!("Expected for variant 1 after filtering [sample_B, sample_E, sample_A]:");
    println!("   Index 0 (sample_B): should be reference (originally index 3, was reference)");
    println!("   Index 1 (sample_E): should be heterozygous (originally index 4, was het)");
    println!("   Index 2 (sample_A): should be heterozygous (originally index 1, was het)");

    // CORRECTED: After re-indexing fix, hets should be [1, 2] = sample_E and sample_A
    let expected_hets_v1: Vec<u32> = vec![1, 2]; // sample_E (index 1) and sample_A (index 2)
    let actual_hets_v1: Vec<u32> = variant1_filtered.hets.iter().collect();
    assert_eq!(
        actual_hets_v1, expected_hets_v1,
        "Variant 1: Hets should be [1, 2] after re-indexing"
    );

    // Reference (index 0) should have no entries in any bitmap (it's the default)
    let expected_alt_homs_v1: Vec<u32> = vec![]; // No alt homs in filtered set
    let actual_alt_homs_v1: Vec<u32> = variant1_filtered.encoded_homs.iter().collect();
    assert_eq!(
        actual_alt_homs_v1, expected_alt_homs_v1,
        "Variant 1: Alt homs should be [] after filtering"
    );

    // Test variant 2: expected behavior after filtering and re-indexing
    let variant2_filtered = &filtered_variants[1];
    println!(
        "Variant 2 filtered - hets: {:?}, alt_homs: {:?}, missings: {:?}",
        variant2_filtered.hets.iter().collect::<Vec<_>>(),
        variant2_filtered.encoded_homs.iter().collect::<Vec<_>>(),
        variant2_filtered.missings.iter().collect::<Vec<_>>()
    );

    // Original: sample_B(3)=alt_hom, sample_E(4)=ref, sample_A(1)=ref
    // Filtered and re-indexed: index 0 (sample_B)=alt_hom, index 1 (sample_E)=ref, index 2 (sample_A)=ref

    println!("Expected for variant 2 after filtering [sample_B, sample_E, sample_A]:");
    println!("   Index 0 (sample_B): should be alt homozygous (originally index 3, was alt_hom)");
    println!("   Index 1 (sample_E): should be reference (originally index 4, was reference)");
    println!("   Index 2 (sample_A): should be reference (originally index 1, was reference)");

    // CORRECTED: After re-indexing fix, alt_homs should be [0] = sample_B
    let expected_alt_homs_v2: Vec<u32> = vec![0]; // sample_B at index 0
    let actual_alt_homs_v2: Vec<u32> = variant2_filtered.encoded_homs.iter().collect();
    assert_eq!(
        actual_alt_homs_v2, expected_alt_homs_v2,
        "Variant 2: Alt homs should be [0] after re-indexing"
    );

    // References (sample_E and sample_A) should have no entries in any bitmap
    let expected_hets_v2: Vec<u32> = vec![]; // No hets in variant 2
    let actual_hets_v2: Vec<u32> = variant2_filtered.hets.iter().collect();
    assert_eq!(
        actual_hets_v2, expected_hets_v2,
        "Variant 2: Hets should be [] after filtering"
    );

    // Test 5: Summary of what this test proves about sample filtering
    // The ParquetGenotypeRepository::stream_variants with sample_filter:
    // 1. Correctly re-indexes bitmaps to match filtered sample order (NEW!)
    // 2. Preserves genotype calls but maps them to new indices
    // 3. Correctly filters genotype calls while maintaining data integrity
    // 4. Enables correct downstream matrix construction in wgr

    println!("Sample filtering and re-indexing test passed!");

    Ok(())
}
