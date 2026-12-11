    // -----------------------------------------------------------------------
    // NaN-aware preprocessing: verify that a phenotype with NaN values
    // produces a preprocessed output that preserves NaN positions and
    // has valid (finite) values for non-missing samples.
    // -----------------------------------------------------------------------
    #[test]
    fn test_nan_aware_preprocessing() {
        use empiroar_repos::phenotype_repo::PhenotypeType;
        use empiroar_wgr::WgrPreprocessor;

        let n_samples = 200;
        let mut phenotype = make_qt_phenotype(n_samples, 42);
        // Set some samples as missing (NaN)
        for i in [5, 10, 50, 100, 199] {
            phenotype[i] = f64::NAN;
        }

        // Intercept plus one covariate. K = 1 makes Neff - K and Neff - 2K
        // the same integer, so an intercept-only fixture cannot catch the
        // second subtraction.
        let covariates = Array2::from_shape_fn((n_samples, 2), |(row, col)| {
            if col == 0 {
                1.0
            } else {
                (row as f64) * 0.01 - 0.5
            }
        });

        let preprocessor = WgrPreprocessor::new();
        let (result, _metadata) = preprocessor
            .regenie_residualize_and_scale_phenotype(
                &phenotype,
                &covariates,
                &PhenotypeType::Quantitative,
            )
            .expect("preprocessing should not fail with NaN values");

        // Output should be the same length as input.
        assert_eq!(result.len(), n_samples);

        // NaN positions should remain NaN in the output.
        for &i in &[5usize, 10, 50, 100, 199] {
            assert!(
                !result[i].is_finite(),
                "Sample {} should be NaN in preprocessed output but was {}",
                i,
                result[i]
            );
        }

        // Non-NaN positions should be finite.
        let n_finite = result.iter().filter(|v| v.is_finite()).count();
        assert_eq!(
            n_finite,
            n_samples - 5,
            "Expected {} finite values but found {}",
            n_samples - 5,
            n_finite
        );

        // scale_Y = ||Y_resid|| / sqrt(n_finite - K). K is the column count
        // of the compact covariate slice, intercept included. The recursive
        // path must use that compact count. N - 2K still rounds to an integer
        // and must fail.
        let n_finite = n_samples - 5;
        let fitted_k = covariates.ncols();
        let sum_sq: f64 = result.iter().filter(|v| v.is_finite()).map(|v| v * v).sum();
        assert_abs_diff_eq!(sum_sq, (n_finite - fitted_k) as f64, epsilon = 1e-6);
    }

    // -----------------------------------------------------------------------
    // Preprocessing + ridge parity: end-to-end test with covariates and
    // different missing patterns. Verifies multi-phenotype results match
    // independent per-phenotype runs when each uses its own projection.
    // This test would have FAILED on the old shared-preprocessing code.
    // -----------------------------------------------------------------------
    #[test]
    fn test_multi_phenotype_preprocessing_parity() {
        use empiroar_wgr::WgrPreprocessor;

        let n_samples = 200;
        let n_variants = 50;
        let genotypes = make_genotype_block(n_samples, n_variants, 42);

        // Create a covariate matrix (intercept + 2 continuous covariates).
        let mut rng = SimpleRng::new(777);
        let covariates = Array2::from_shape_fn((n_samples, 3), |(_, col)| {
            if col == 0 {
                1.0
            } else {
                rng.next_f64() * 2.0 - 1.0
            }
        });

        let mut pheno_a = make_qt_phenotype(n_samples, 100);
        let mut pheno_b = make_qt_phenotype(n_samples, 200);

        // Different valid-row sets exercise both per-phenotype projections.
        for i in 100..105 {
            pheno_a[i] = f64::NAN;
        }
        for i in 10..25 {
            pheno_b[i] = f64::NAN;
        }

        let lambda_grid = LocoGenerator::generate_regenie_lambda_grid_l0_static(5000);
        let preprocessor = WgrPreprocessor::new();

        // Build per-phenotype projections from per-phenotype covariate subsets.
        let valid_a: Vec<usize> = (0..n_samples).filter(|&i| pheno_a[i].is_finite()).collect();
        let valid_b: Vec<usize> = (0..n_samples).filter(|&i| pheno_b[i].is_finite()).collect();

        let cov_a = covariates.select(ndarray::Axis(0), &valid_a);
        let cov_b = covariates.select(ndarray::Axis(0), &valid_b);

        let proj_a =
            PrecomputedProjectionMatrix::new(&cov_a, &preprocessor.config).expect("proj A failed");
        let proj_b =
            PrecomputedProjectionMatrix::new(&cov_b, &preprocessor.config).expect("proj B failed");

        let no_missing = empty_missingness(n_variants);
        let vs_a = PhenotypeValidSamples::from_phenotype(&pheno_a);
        let vs_b = PhenotypeValidSamples::from_phenotype(&pheno_b);

        let preds_a_single = LocoGenerator::compute_block_ridge_multi_phenotype_static(
            &genotypes.view(),
            &[("A", &pheno_a, &proj_a, &vs_a)],
            &lambda_grid,
            &no_missing,
            &[],
            "",
            FoldGram::Select,
        )
        .expect("single A failed");

        let preds_b_single = LocoGenerator::compute_block_ridge_multi_phenotype_static(
            &genotypes.view(),
            &[("B", &pheno_b, &proj_b, &vs_b)],
            &lambda_grid,
            &no_missing,
            &[],
            "",
            FoldGram::Select,
        )
        .expect("single B failed");

        let multi_results = LocoGenerator::compute_block_ridge_multi_phenotype_static(
            &genotypes.view(),
            &[
                ("A", &pheno_a, &proj_a, &vs_a),
                ("B", &pheno_b, &proj_b, &vs_b),
            ],
            &lambda_grid,
            &no_missing,
            &[],
            "",
            FoldGram::Select,
        )
        .expect("multi failed");

        assert_eq!(multi_results.len(), 2);

        for (multi, single, valid) in [
            (&multi_results[0], &preds_a_single[0], &valid_a),
            (&multi_results[1], &preds_b_single[0], &valid_b),
        ] {
            let expected_rows: Vec<u32> = valid.iter().map(|&row| row as u32).collect();
            assert_eq!(multi.n_valid_samples, expected_rows.len());
            assert_eq!(multi.prediction_row_indices, expected_rows);
            assert_eq!(multi.prediction_row_indices, single.prediction_row_indices);
            assert_eq!(multi.predictions.dim(), single.predictions.dim());
            for (&actual, &expected) in multi.predictions.iter().zip(&single.predictions) {
                assert_abs_diff_eq!(actual, expected, epsilon = 1e-10);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Regression test documenting the shared-preprocessing failure mode.
    // If genotypes are preprocessed on the union sample set and then used
    // for a phenotype with missing samples, the results will NOT match
    // an independent run that preprocesses on the valid subset only.
    // -----------------------------------------------------------------------
    #[test]
    fn test_shared_preprocessing_causes_mismatch() {
        use empiroar_wgr::WgrPreprocessor;

        let n_samples = 200;
        let n_variants = 50;
        let genotypes = make_genotype_block(n_samples, n_variants, 42);

        let mut rng = SimpleRng::new(777);
        let covariates = Array2::from_shape_fn((n_samples, 3), |(_, col)| {
            if col == 0 {
                1.0
            } else {
                rng.next_f64() * 2.0 - 1.0
            }
        });

        let mut pheno_b = make_qt_phenotype(n_samples, 200);
        for i in 10..25 {
            pheno_b[i] = f64::NAN;
        }

        let lambda_grid = LocoGenerator::generate_regenie_lambda_grid_l0_static(5000);
        let preprocessor = WgrPreprocessor::new();

        // Independent baseline: preprocess on the valid subset only.
        let valid_b: Vec<usize> = (0..n_samples).filter(|&i| pheno_b[i].is_finite()).collect();
        let cov_b = covariates.select(ndarray::Axis(0), &valid_b);
        let proj_b =
            PrecomputedProjectionMatrix::new(&cov_b, &preprocessor.config).expect("proj B failed");

        let mut geno_b = genotypes.select(ndarray::Axis(0), &valid_b);
        preprocessor
            .preprocess_genotypes_with_precomputed_matrix(&mut geno_b, &proj_b)
            .expect("preprocess B failed");
        let pheno_b_compact: Array1<f64> = valid_b.iter().map(|&i| pheno_b[i]).collect();
        let preds_b_independent = LocoGenerator::compute_block_ridge_all_lambdas_threadsafe(
            &geno_b.view(),
            &pheno_b_compact,
            &lambda_grid,
            TraitType::Quantitative,
        )
        .expect("independent B failed");

        // Shared-preprocessing (the old buggy behavior): preprocess on the
        // UNION sample set, then extract valid rows for this phenotype.
        let proj_union = PrecomputedProjectionMatrix::new(&covariates, &preprocessor.config)
            .expect("proj union failed");
        let mut geno_union = genotypes.clone();
        preprocessor
            .preprocess_genotypes_with_precomputed_matrix(&mut geno_union, &proj_union)
            .expect("preprocess union failed");

        // Extract valid rows from the union-preprocessed genotypes.
        let geno_b_from_union = geno_union.select(ndarray::Axis(0), &valid_b);
        let preds_b_shared = LocoGenerator::compute_block_ridge_all_lambdas_threadsafe(
            &geno_b_from_union.view(),
            &pheno_b_compact,
            &lambda_grid,
            TraitType::Quantitative,
        )
        .expect("shared B failed");

        // The shared-preprocessing result should DIFFER from the independent
        // baseline because variant statistics were computed on different sample sets.
        let max_diff = (&preds_b_shared - &preds_b_independent)
            .mapv(f64::abs)
            .iter()
            .cloned()
            .fold(0.0f64, f64::max);

        assert!(
            max_diff > 1e-6,
            "Shared preprocessing should cause a mismatch but max_diff={:.2e} is too small. \
             This means the bug we fixed is no longer detectable -- check test setup.",
            max_diff
        );
    }

    // -----------------------------------------------------------------------
    // 5b. Mixed trait-type detection test
    // -----------------------------------------------------------------------
    #[test]
    fn test_mixed_trait_type_detection() {
        let n_samples = 200;

        let qt_pheno = make_qt_phenotype(n_samples, 42);
        let bt_pheno = make_bt_phenotype(n_samples, 42);

        let detected_qt = detect_phenotype_type(&qt_pheno);
        let detected_bt = detect_phenotype_type(&bt_pheno);

        assert!(
            matches!(
                detected_qt,
                empiroar_repos::phenotype_repo::PhenotypeType::Quantitative
            ),
            "Quantitative phenotype misclassified as {:?}",
            detected_qt
        );
        assert!(
            matches!(
                detected_bt,
                empiroar_repos::phenotype_repo::PhenotypeType::Binary
            ),
            "Binary phenotype misclassified as {:?}",
            detected_bt
        );

        // Verify binary is 0/1 only
        for &v in bt_pheno.iter() {
            assert!(
                (v - 0.0).abs() < 1e-10 || (v - 1.0).abs() < 1e-10,
                "Binary phenotype has non-0/1 value: {}",
                v
            );
        }

        // Verify quantitative has continuous values (not all 0/1)
        let unique_vals: std::collections::HashSet<u64> =
            qt_pheno.iter().map(|v| v.to_bits()).collect();
        assert!(
            unique_vals.len() > 10,
            "Quantitative phenotype has too few unique values: {}",
            unique_vals.len()
        );
    }
