//! Test missing value handling in REGENIE WGR Level 0 processing

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_wgr::runner::DefaultWgrRunner;

#[test]
fn test_missing_value_mean_imputation() {
    // Create test variants with missing values
    let mut variant1 = ETXRoaringGenotype::new("chr1:100:A:T".to_string());

    // Add some genotypes: samples 0-9
    // Sample 0: missing (should be mean-imputed)
    // Sample 1: reference (0)
    // Sample 2: het (1)
    // Sample 3: alt hom (2)
    // Sample 4: missing (should be mean-imputed)
    // Sample 5: reference (0)
    // Sample 6: het (1)
    // Sample 7: alt hom (2)
    // Sample 8: reference (0)
    // Sample 9: missing (should be mean-imputed)

    variant1.missings.add(0); // missing
                              // sample 1: ref (default)
    variant1.hets.add(2); // het
    variant1.encoded_homs.add(3); // alt hom
    variant1.missings.add(4); // missing
                              // sample 5: ref (default)
    variant1.hets.add(6); // het
    variant1.encoded_homs.add(7); // alt hom
                                  // sample 8: ref (default)
    variant1.missings.add(9); // missing

    let variants = vec![variant1];
    let sample_ids: Vec<String> = (0..10).map(|i| format!("sample_{}", i)).collect();

    // Call our fixed convert_variants_to_matrix_static function
    let matrix = DefaultWgrRunner::convert_variants_to_matrix_static(
        &variants,
        &sample_ids,
        DatasetGenotypeCoding::STANDARD,
        sample_ids.len() as u32,
    )
    .unwrap();

    // Expected values:
    // Non-missing genotypes: 0, 1, 2, 0, 1, 2, 0 (samples 1,2,3,5,6,7,8)
    // Mean = (0 + 1 + 2 + 0 + 1 + 2 + 0) / 7 = 6/7 ≈ 0.857
    let expected_mean = 6.0 / 7.0;

    println!("Matrix values:");
    for (i, &value) in matrix.column(0).iter().enumerate() {
        println!("  Sample {}: {:.6}", i, value);
    }

    // Check that missing values (samples 0, 4, 9) are mean-imputed
    assert!(
        (matrix[[0, 0]] - expected_mean).abs() < 1e-10,
        "Sample 0 (missing) should be mean-imputed to {:.6}, got {:.6}",
        expected_mean,
        matrix[[0, 0]]
    );

    assert!(
        (matrix[[4, 0]] - expected_mean).abs() < 1e-10,
        "Sample 4 (missing) should be mean-imputed to {:.6}, got {:.6}",
        expected_mean,
        matrix[[4, 0]]
    );

    assert!(
        (matrix[[9, 0]] - expected_mean).abs() < 1e-10,
        "Sample 9 (missing) should be mean-imputed to {:.6}, got {:.6}",
        expected_mean,
        matrix[[9, 0]]
    );

    // Check that non-missing values are preserved
    assert_eq!(matrix[[1, 0]], 0.0, "Sample 1 should be reference (0.0)");
    assert_eq!(matrix[[2, 0]], 1.0, "Sample 2 should be het (1.0)");
    assert_eq!(matrix[[3, 0]], 2.0, "Sample 3 should be alt hom (2.0)");
    assert_eq!(matrix[[5, 0]], 0.0, "Sample 5 should be reference (0.0)");
    assert_eq!(matrix[[6, 0]], 1.0, "Sample 6 should be het (1.0)");
    assert_eq!(matrix[[7, 0]], 2.0, "Sample 7 should be alt hom (2.0)");
    assert_eq!(matrix[[8, 0]], 0.0, "Sample 8 should be reference (0.0)");

    println!("Missing value mean imputation test passed!");
}

#[test]
fn test_all_missing_variant() {
    // Test edge case where all values are missing
    let mut variant = ETXRoaringGenotype::new("chr1:200:A:T".to_string());

    // All samples missing
    for i in 0..5 {
        variant.missings.add(i);
    }

    let variants = vec![variant];
    let sample_ids: Vec<String> = (0..5).map(|i| format!("sample_{}", i)).collect();

    let matrix = DefaultWgrRunner::convert_variants_to_matrix_static(
        &variants,
        &sample_ids,
        DatasetGenotypeCoding::STANDARD,
        sample_ids.len() as u32,
    )
    .unwrap();

    // When all values are missing, mean should be 0.0
    for i in 0..5 {
        assert_eq!(
            matrix[[i, 0]],
            0.0,
            "All missing values should be imputed to 0.0"
        );
    }

    println!("All missing variant test passed!");
}

#[test]
fn test_no_missing_variant() {
    // Test case where there are no missing values
    let mut variant = ETXRoaringGenotype::new("chr1:300:A:T".to_string());

    // No missing values, only actual genotypes
    variant.hets.add(1);
    variant.encoded_homs.add(2);
    // samples 0, 3, 4 are reference (default)

    let variants = vec![variant];
    let sample_ids: Vec<String> = (0..5).map(|i| format!("sample_{}", i)).collect();

    let matrix = DefaultWgrRunner::convert_variants_to_matrix_static(
        &variants,
        &sample_ids,
        DatasetGenotypeCoding::STANDARD,
        sample_ids.len() as u32,
    )
    .unwrap();

    // Check values are correct and no spurious mean imputation occurred
    assert_eq!(matrix[[0, 0]], 0.0, "Sample 0 should be reference (0.0)");
    assert_eq!(matrix[[1, 0]], 1.0, "Sample 1 should be het (1.0)");
    assert_eq!(matrix[[2, 0]], 2.0, "Sample 2 should be alt hom (2.0)");
    assert_eq!(matrix[[3, 0]], 0.0, "Sample 3 should be reference (0.0)");
    assert_eq!(matrix[[4, 0]], 0.0, "Sample 4 should be reference (0.0)");

    println!("No missing variant test passed!");
}
