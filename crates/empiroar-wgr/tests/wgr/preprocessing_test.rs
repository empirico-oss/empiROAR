//! Unit tests for REGENIE preprocessing module
//!
//! This module tests the REGENIE-specific preprocessing functionality including:
//! - Phenotype residualization and standardization
//! - Genotype residualization and scaling (G'G = N-K)
//! - Integration with different phenotype types
//! - REGENIE mathematical properties validation

use super::synthetic_data::*;
use approx::{assert_abs_diff_eq, assert_relative_eq};
use empiroar_repos::phenotype_repo::{detect_phenotype_type, PhenotypeType};
use empiroar_wgr::entities::WgrError;
use empiroar_wgr::preprocessing::*;
use ndarray::{Array1, Array2};

/// Test basic phenotype type detection
#[test]
fn test_detect_phenotype_type() {
    // Binary phenotype (0/1)
    let binary_pheno = Array1::from(vec![0.0, 1.0, 0.0, 1.0, 1.0]);
    assert_eq!(detect_phenotype_type(&binary_pheno), PhenotypeType::Binary);

    // Another binary pattern
    let binary_pheno2 = Array1::from(vec![0.0, 0.0, 1.0, 1.0]);
    assert_eq!(detect_phenotype_type(&binary_pheno2), PhenotypeType::Binary);

    // Quantitative phenotype
    let quant_pheno = Array1::from(vec![1.5, 2.3, 0.8, 3.1, 2.7]);
    assert_eq!(
        detect_phenotype_type(&quant_pheno),
        PhenotypeType::Quantitative
    );

    // Edge case: single unique value (treated as quantitative)
    let constant_pheno = Array1::from(vec![1.0, 1.0, 1.0, 1.0]);
    assert_eq!(
        detect_phenotype_type(&constant_pheno),
        PhenotypeType::Quantitative
    );

    // Edge case: many unique values
    let many_values = Array1::from(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(
        detect_phenotype_type(&many_values),
        PhenotypeType::Quantitative
    );
}

// Covariate standardization tests are not kept: the standardize_covariates function does not exist.

/// Test basic preprocessing pipeline with quantitative phenotype
#[test]
fn test_preprocessing_pipeline_quantitative() {
    let n_samples = 100;
    let n_variants = 50;
    let n_covariates = 3;

    // Create synthetic data
    let phenotype = Array1::from_shape_fn(n_samples, |i| {
        (i as f64) * 0.1 + 2.0 + (i as f64 * 0.05).sin()
    });
    let genotypes = Array2::from_shape_fn((n_samples, n_variants), |(i, j)| {
        ((i + j) as f64 * 0.01).fract() * 2.0 // Realistic genotype values [0,2]
    });
    let covariates = Array2::from_shape_fn((n_samples, n_covariates), |(i, j)| {
        match j {
            0 => (i as f64) * 0.05,       // Different slope from phenotype
            1 => (i as f64 * 0.02).cos(), // Non-linear relationship
            2 => {
                if i % 2 == 0 {
                    1.0
                } else {
                    0.0
                }
            } // Binary covariate
            _ => 0.0,
        }
    });

    let preprocessor = WgrPreprocessor::new();
    let result = preprocessor
        .preprocess_for_regenie(
            &phenotype,
            &genotypes,
            Some(&covariates),
            &PhenotypeType::Quantitative,
        )
        .unwrap();

    // Check dimensions
    assert_eq!(result.phenotype.len(), n_samples);
    assert_eq!(result.genotypes.dim(), (n_samples, n_variants));
    assert_eq!(result.covariates.ncols(), n_covariates + 1); // +1 for intercept
    assert_eq!(result.covariates.nrows(), n_samples);

    // Check that phenotype was residualized
    assert!(result.phenotype_metadata.was_residualized);
    assert_eq!(
        result.phenotype_metadata.phenotype_type,
        PhenotypeType::Quantitative
    );
    assert_eq!(
        result.phenotype_metadata.effective_sample_size,
        (n_samples - n_covariates - 1) as f64
    );

    // Check that genotypes were residualized
    assert!(result.genotype_metadata.was_residualized);
    assert_eq!(result.genotype_metadata.n_variants, n_variants);

    // Check that processed phenotype has expected properties for quantitative traits
    let pheno_mean = result.phenotype.mean().unwrap();
    let pheno_var = result.phenotype.var(1.0);

    // For quantitative traits, should be approximately centered (mean ≈ 0)
    // Note: After proper least squares fix, expect small but not exactly zero mean
    assert_abs_diff_eq!(pheno_mean, 0.0, epsilon = 0.02);

    // scale_Y = ||Y_resid|| / sqrt(Neff - K). K is the column count after
    // the residualizer appends the intercept, so the scaled sum of squares
    // is N - K. N - 2K still rounds to an integer below effective N and
    // must fail this equality.
    let fitted_k = result.covariates.ncols();
    assert_eq!(fitted_k, n_covariates + 1);
    let sum_sq = result.phenotype.mapv(|x| x * x).sum();
    assert_abs_diff_eq!(sum_sq, (n_samples - fitted_k) as f64, epsilon = 1e-6);
    let _ = pheno_var;
}

/// Test preprocessing with binary phenotype (uses linear approximation)
#[test]
fn test_preprocessing_pipeline_binary() {
    let n_samples = 80;
    let n_variants = 30;
    let n_covariates = 2;

    // Create binary phenotype
    let phenotype = Array1::from_shape_fn(n_samples, |i| if i % 3 == 0 { 1.0 } else { 0.0 });
    let genotypes = Array2::from_shape_fn((n_samples, n_variants), |(i, j)| {
        ((i + j * 2) % 3) as f64 // Values 0, 1, 2
    });
    let covariates =
        Array2::from_shape_fn((n_samples, n_covariates), |(i, j)| (i + j) as f64 * 0.5);

    let preprocessor = WgrPreprocessor::new();
    let result = preprocessor
        .preprocess_for_regenie(
            &phenotype,
            &genotypes,
            Some(&covariates),
            &PhenotypeType::Binary,
        )
        .unwrap();

    // Check basic structure
    assert_eq!(result.phenotype.len(), n_samples);
    assert_eq!(result.genotypes.dim(), (n_samples, n_variants));

    // Check that phenotype was processed as binary
    assert!(result.phenotype_metadata.was_residualized);
    assert_eq!(
        result.phenotype_metadata.phenotype_type,
        PhenotypeType::Binary
    );

    // Same scale_Y as quantitative: the scaled sum of squares is N - K,
    // where K is the rank the residualizer fit. That rank already includes
    // the intercept when one was appended, and the orthonormal basis may drop a collinear
    // column, so the lock is the returned column count. A second subtraction
    // of K lands on N - 2K and must fail.
    let fitted_k = result.covariates.ncols();
    assert!(fitted_k >= 1, "binary residualizer fit no covariates");
    assert_eq!(
        result.phenotype_metadata.effective_sample_size,
        (n_samples - fitted_k) as f64
    );
    let sum_sq = result.phenotype.mapv(|x| x * x).sum();
    assert_abs_diff_eq!(sum_sq, (n_samples - fitted_k) as f64, epsilon = 1e-6);
}

/// Test preprocessing without covariates
#[test]
fn test_preprocessing_no_covariates() {
    let n_samples = 50;
    let n_variants = 20;

    let phenotype = Array1::from_shape_fn(n_samples, |i| (i as f64).sin());
    let genotypes = Array2::from_shape_fn((n_samples, n_variants), |(i, j)| {
        ((i * j) as f64 * 0.1).cos() + 1.0 // Positive values
    });

    let preprocessor = WgrPreprocessor::new();
    let result = preprocessor
        .preprocess_for_regenie(
            &phenotype,
            &genotypes,
            None, // No covariates
            &PhenotypeType::Quantitative,
        )
        .unwrap();

    // Should still add intercept
    assert_eq!(result.covariates.ncols(), 1); // Just intercept
    assert!(result.covariates.column(0).iter().all(|&x| x == 1.0)); // All ones

    // Without covariates, residualization shouldn't happen (just intercept)
    // But genotypes should still be processed
    assert!(result.genotype_metadata.was_residualized); // Still residualized against intercept

    // Effective sample size should be N-1 (just intercept)
    assert_eq!(
        result.phenotype_metadata.effective_sample_size,
        (n_samples - 1) as f64
    );
}

/// Test preprocessing with disabled residualization
#[test]
fn test_preprocessing_no_residualization() {
    let n_samples = 60;
    let n_variants = 25;
    let n_covariates = 2;

    let phenotype = Array1::from_shape_fn(n_samples, |i| i as f64);
    let genotypes = Array2::from_shape_fn((n_samples, n_variants), |(i, j)| (i + j) as f64 * 0.1);
    let covariates = Array2::from_shape_fn((n_samples, n_covariates), |(i, j)| {
        (i as i32 - j as i32) as f64
    });

    let config = WgrPreprocessingConfig {
        residualize_phenotypes: false,
        residualize_genotypes: false,
        ..Default::default()
    };

    let preprocessor = WgrPreprocessor::with_config(config);
    let result = preprocessor
        .preprocess_for_regenie(
            &phenotype,
            &genotypes,
            Some(&covariates),
            &PhenotypeType::Quantitative,
        )
        .unwrap();

    // Check that residualization was skipped
    assert!(!result.phenotype_metadata.was_residualized);
    assert!(!result.genotype_metadata.was_residualized);

    // Phenotype should be unchanged (no residualization)
    let pheno_diff: f64 = (&result.phenotype - &phenotype).mapv(|x| x.abs()).sum();
    assert_abs_diff_eq!(pheno_diff, 0.0, epsilon = 1e-10);
}

/// Test REGENIE genotype scaling property: G'G ≈ N-K
#[test]
fn test_regenie_genotype_scaling() {
    let n_samples = 120;
    let n_variants = 40;
    let n_covariates = 3;

    let phenotype = Array1::from_shape_fn(n_samples, |i| (i as f64) * 0.01);
    let genotypes = Array2::from_shape_fn((n_samples, n_variants), |(i, j)| {
        // Create realistic genotype data with some variance
        ((i + j * 3) % 3) as f64 + ((i * j) as f64 * 0.001).sin()
    });
    let covariates =
        Array2::from_shape_fn((n_samples, n_covariates), |(i, j)| (i + j) as f64 * 0.2);

    let preprocessor = WgrPreprocessor::new();
    let result = preprocessor
        .preprocess_for_regenie(
            &phenotype,
            &genotypes,
            Some(&covariates),
            &PhenotypeType::Quantitative,
        )
        .unwrap();

    // Calculate G'G for processed genotypes
    let gg = result.genotypes.t().dot(&result.genotypes);
    let gg_diagonal_sum = gg.diag().sum();
    let avg_diagonal = gg_diagonal_sum / n_variants as f64;

    // Expected value: N-K (effective sample size)
    let expected_value = result.phenotype_metadata.effective_sample_size;

    println!(
        "G'G diagonal average: {:.6}, expected: {:.6}",
        avg_diagonal, expected_value
    );

    // Should be approximately N-K per variant
    assert_relative_eq!(avg_diagonal, expected_value, epsilon = 0.2);

    // Check scaling factor metadata
    let expected_scaling = expected_value.sqrt();
    assert_abs_diff_eq!(
        result.genotype_metadata.scaling_factor,
        expected_scaling,
        epsilon = 1e-10
    );
}

/// Test residualization accuracy with known linear relationship
#[test]
fn test_residualization_accuracy() {
    let preprocessor = WgrPreprocessor::new();

    // Create data where y = 2*x1 + 3*x2 + noise
    let n = 50;
    let x1: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let x2: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
    let noise: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).cos() * 0.1).collect();

    let y: Array1<f64> = Array1::from_shape_fn(n, |i| 2.0 * x1[i] + 3.0 * x2[i] + noise[i]);
    let x_matrix = Array2::from_shape_fn((n, 2), |(i, j)| if j == 0 { x1[i] } else { x2[i] });

    let residuals = preprocessor.residualize_vector(&y, &x_matrix).unwrap();

    // Residuals should have much smaller variance than original
    let original_var = y.var(1.0);
    let residual_var = residuals.var(1.0);

    println!(
        "Original variance: {:.6}, Residual variance: {:.6}",
        original_var, residual_var
    );

    // Residuals should explain much less variance
    assert!(residual_var < original_var * 0.1); // At least 90% variance explained

    // Residuals should be approximately orthogonal to covariates
    let residual_x1_corr = (&residuals * &Array1::from(x1)).sum() / (n as f64);
    let residual_x2_corr = (&residuals * &Array1::from(x2)).sum() / (n as f64);

    assert_abs_diff_eq!(residual_x1_corr, 0.0, epsilon = 1e-6);
    assert_abs_diff_eq!(residual_x2_corr, 0.0, epsilon = 1e-6);
}

/// Test preprocessing with low-variance variants
#[test]
fn test_low_variance_variant_handling() {
    let n_samples = 40;
    let n_variants = 10;

    let phenotype = Array1::from_shape_fn(n_samples, |i| i as f64);

    // Create genotypes with some low-variance variants
    let genotypes = Array2::from_shape_fn((n_samples, n_variants), |(i, j)| {
        if j < 3 {
            // Low variance variants (nearly constant)
            0.001 + (i as f64) * 1e-10
        } else {
            // Normal variants
            ((i + j) % 3) as f64
        }
    });

    let preprocessor = WgrPreprocessor::new();
    let result = preprocessor
        .preprocess_for_regenie(&phenotype, &genotypes, None, &PhenotypeType::Quantitative)
        .unwrap();

    // Should detect low variance variants
    assert!(result.genotype_metadata.n_low_variance_variants > 0);

    // Low variance variants should be set to zero
    for variant_idx in 0..3 {
        let variant_col = result.genotypes.column(variant_idx);
        let variant_var = variant_col.var(1.0);
        assert!(variant_var < 1e-6); // Should be essentially zero
    }
}

/// Test preprocessing validation and error handling
#[test]
fn test_preprocessing_validation() {
    let preprocessor = WgrPreprocessor::new();

    // Test dimension mismatch
    let phenotype = Array1::from(vec![1.0, 2.0, 3.0]);
    let genotypes = Array2::from_shape_vec((2, 1), vec![4.0, 5.0]).unwrap(); // Different number of samples

    let result = preprocessor.preprocess_for_regenie(
        &phenotype,
        &genotypes,
        None,
        &PhenotypeType::Quantitative,
    );

    assert!(result.is_err());
}

/// Test preprocessing with NaN values
#[test]
fn test_preprocessing_with_nan_values() {
    let preprocessor = WgrPreprocessor::new();

    // Test phenotype with NaN
    let phenotype_with_nan = Array1::from(vec![1.0, 2.0, f64::NAN]);
    let genotypes = Array2::from_shape_vec((3, 2), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();

    let result = preprocessor.preprocess_for_regenie(
        &phenotype_with_nan,
        &genotypes,
        None,
        &PhenotypeType::Quantitative,
    );

    assert!(result.is_err());
    if let Err(WgrError::InvalidInput(msg)) = result {
        assert!(msg.contains("NaN") || msg.contains("infinite"));
    } else {
        panic!("Expected InvalidInput error for NaN values");
    }
}

/// Test intercept addition in covariate preparation
#[test]
fn test_intercept_addition() {
    let n_samples = 30;
    let n_covariates = 2;

    let covariates = Array2::from_shape_fn((n_samples, n_covariates), |(i, j)| (i + j) as f64);

    let config = WgrPreprocessingConfig {
        add_intercept: true,
        use_orthonormal_basis: false, // Use simple standardization for this test
        ..Default::default()
    };
    let preprocessor = WgrPreprocessor::with_config(config);

    let prepared = preprocessor
        .regenie_standardize_covariates(Some(&covariates), n_samples)
        .unwrap();

    // Should have one additional column for intercept
    assert_eq!(prepared.ncols(), n_covariates + 1);

    // First column should be the standardized intercept (mean-centered, so all zeros)
    let intercept_col = prepared.column(0);
    assert!(
        intercept_col.iter().all(|&x| x.abs() < 1e-10),
        "Intercept column should be zero after standardization"
    );

    // Remaining columns should be standardized versions of original covariates
    // (We won't check exact values since they depend on standardization logic)
}

/// Test preprocessing without intercept
#[test]
fn test_no_intercept() {
    let n_samples = 25;
    let n_covariates = 3;

    let covariates = Array2::from_shape_fn((n_samples, n_covariates), |(i, j)| (i * j) as f64);

    let config = WgrPreprocessingConfig {
        add_intercept: false,
        use_orthonormal_basis: false, // Use simple standardization for this test
        ..Default::default()
    };

    let preprocessor = WgrPreprocessor::with_config(config);
    let prepared = preprocessor
        .regenie_standardize_covariates(Some(&covariates), n_samples)
        .unwrap();

    // Should have same dimensions as input
    assert_eq!(prepared.dim(), covariates.dim());

    // Should be standardized versions of input (not identical due to standardization)
    // Check that the first column is not all zeros (since first column in input pattern is zeros)
    let first_col = prepared.column(0);
    // The pattern (i * j) creates a first column of all zeros, which after standardization stays zero
    assert!(
        first_col.iter().all(|&x| x.abs() < 1e-10),
        "First column should remain zero after standardization"
    );
}

/// Test metadata accuracy
#[test]
fn test_preprocessing_metadata() {
    let n_samples = 100;
    let n_variants = 30;
    let n_covariates = 4;

    let phenotype = Array1::from_shape_fn(n_samples, |i| (i as f64) * 0.05 + 10.0);
    let genotypes = Array2::from_shape_fn((n_samples, n_variants), |(i, j)| {
        ((i + j * 2) % 3) as f64 + 0.1
    });
    let covariates =
        Array2::from_shape_fn((n_samples, n_covariates), |(i, j)| (i + j) as f64 * 0.3);

    let preprocessor = WgrPreprocessor::new();
    let result = preprocessor
        .preprocess_for_regenie(
            &phenotype,
            &genotypes,
            Some(&covariates),
            &PhenotypeType::Quantitative,
        )
        .unwrap();

    // Check phenotype metadata
    let pheno_meta = &result.phenotype_metadata;
    assert_abs_diff_eq!(
        pheno_meta.original_mean,
        phenotype.mean().unwrap(),
        epsilon = 1e-10
    );
    assert_abs_diff_eq!(
        pheno_meta.original_variance,
        phenotype.var(1.0),
        epsilon = 1e-10
    );

    // The effective sample size should be calculated based on the actual processed covariate dimensions,
    // not the naive n_samples - n_original_covariates - 1. The orthonormal covariate basis can drop
    // linearly dependent covariates through its eigenvalue threshold.
    let expected_effective_size = (n_samples - result.covariates.ncols()) as f64;
    assert_eq!(pheno_meta.effective_sample_size, expected_effective_size);

    // Verify the effective sample size is reasonable (should be less than n_samples)
    assert!(pheno_meta.effective_sample_size > 0.0);
    assert!(pheno_meta.effective_sample_size < n_samples as f64);

    assert!(pheno_meta.was_residualized);
    assert_eq!(pheno_meta.phenotype_type, PhenotypeType::Quantitative);

    // Check genotype metadata
    let geno_meta = &result.genotype_metadata;
    assert_eq!(geno_meta.n_variants, n_variants);
    assert!(geno_meta.was_residualized);
    assert_eq!(geno_meta.variant_means.len(), n_variants);
    assert_eq!(geno_meta.variant_std_devs.len(), n_variants);

    // Each variant should have reasonable statistics
    for i in 0..n_variants {
        let original_col = genotypes.column(i);
        assert_abs_diff_eq!(
            geno_meta.variant_means[i],
            original_col.mean().unwrap(),
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            geno_meta.variant_std_devs[i],
            original_col.std(1.0),
            epsilon = 1e-10
        );
    }
}

/// Integration test: Full pipeline from synthetic data
#[test]
fn test_full_preprocessing_integration() {
    // Generate realistic synthetic data
    let config = WgrSyntheticDataConfig {
        n_samples: 200,
        variants_per_chromosome: vec![20; 5], // 5 chromosomes with 20 variants each
        n_chromosomes: 5,
        heritability: 0.3,
        maf_range: (0.05, 0.45),
        primary_phenotype_type: PrimaryPhenotypeType::Binary,
        case_rate: 0.3, // 30% cases
        seed: 42,
        effect_size_variance: 0.01,
        causal_proportion: 0.1,
        missing_rate: 0.0, // No missing data to avoid NaN values
        ..Default::default()
    };

    let chromosome_data = generate_realistic_wgr_dataset(&config).unwrap();
    let (phenotypes, _architecture) =
        generate_realistic_phenotypes(&chromosome_data, &config).unwrap();
    let test_covariates = generate_test_covariates();

    // Test preprocessing on first phenotype (should be binary based on prevalence)
    let phenotype = &phenotypes["disease"]; // Use the generated phenotype name
    let genotypes_chr1 = &chromosome_data["chr1"].genotype_matrix;
    let covariates = &test_covariates;

    let preprocessor = WgrPreprocessor::new();

    // Auto-detect phenotype type
    let detected_type = detect_phenotype_type(phenotype);

    let result = preprocessor
        .preprocess_for_regenie(phenotype, genotypes_chr1, Some(covariates), &detected_type)
        .unwrap();

    // Validate comprehensive results
    assert_eq!(result.phenotype.len(), config.n_samples);
    assert_eq!(result.genotypes.nrows(), config.n_samples);
    assert!(result.genotypes.ncols() <= genotypes_chr1.ncols()); // May remove low-variance variants
    assert!(result.covariates.ncols() >= covariates.ncols()); // Should have added intercept if needed

    // Check that processing was appropriate for detected type
    if detected_type == PhenotypeType::Binary {
        // Binary Level 0 uses the same scale_Y as quantitative.
        assert!(result.phenotype_metadata.was_residualized);
        assert_eq!(
            result.phenotype_metadata.phenotype_type,
            PhenotypeType::Binary
        );
        let sum_sq = result.phenotype.mapv(|x| x * x).sum();
        let fitted_denominator = sum_sq.round();
        assert!(
            (sum_sq - fitted_denominator).abs() < 1e-6,
            "binary scaled sum of squares {sum_sq} is not an integer residual norm"
        );

        // Additional check: binary trait should be properly residualized if covariates present
        let pheno_mean = result.phenotype.mean().unwrap();
        if test_covariates.ncols() > 1 {
            // Skip intercept column
            assert!(
                pheno_mean.abs() < 0.5,
                "Binary trait mean should be close to 0 after residualization, got mean={:.3}",
                pheno_mean
            );
        }
    } else {
        // Quantitative traits get full scaling
        assert!(result.phenotype_metadata.was_residualized);
        assert_eq!(
            result.phenotype_metadata.phenotype_type,
            PhenotypeType::Quantitative
        );

        // Check REGENIE scaling for quantitative traits: ||Y||² ≈ N_eff
        let pheno_sum_sq = result.phenotype.mapv(|x| x * x).sum();
        let expected_sum_sq = result.phenotype_metadata.effective_sample_size;
        assert_relative_eq!(pheno_sum_sq, expected_sum_sq, epsilon = 0.2);
    }

    // All genotypes should be processed appropriately
    assert!(result.genotype_metadata.was_residualized);

    // G'G scaling check
    let gg = result.genotypes.t().dot(&result.genotypes);
    let avg_diagonal = gg.diag().sum() / result.genotypes.ncols() as f64;
    let expected_gg = result.phenotype_metadata.effective_sample_size;
    assert_relative_eq!(avg_diagonal, expected_gg, epsilon = 0.3);

    println!("Full preprocessing integration test passed");
    println!("   Detected phenotype type: {:?}", detected_type);
    println!(
        "   Processed {} samples, {} variants, {} covariates",
        result.phenotype.len(),
        result.genotypes.ncols(),
        result.covariates.ncols()
    );
    println!(
        "   G'G scaling: {:.3} (target: {:.3})",
        avg_diagonal, expected_gg
    );
}
