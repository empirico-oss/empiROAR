    // -----------------------------------------------------------------------
    // 5e. Gram matrix sharing correctness test
    // -----------------------------------------------------------------------
    #[test]
    fn test_gram_matrix_sharing_correctness() {
        // For two phenotypes with no missing samples, multi-phenotype must
        // produce identical results to calling compute_block_ridge_all_lambdas_threadsafe
        // separately per phenotype on identically-preprocessed genotypes.
        let n_samples = 200;
        let n_variants = 50;
        let genotypes = make_genotype_block(n_samples, n_variants, 42);
        let pheno_a = make_qt_phenotype(n_samples, 100);
        let pheno_b = make_qt_phenotype(n_samples, 200);
        let proj = PrecomputedProjectionMatrix::identity(n_samples);

        let lambda_grid = LocoGenerator::generate_regenie_lambda_grid_l0_static(5000);

        // Single-phenotype baseline: preprocess genotypes the same way the
        // multi-phenotype path will (identity projection = mean-center + scale).
        let preprocessor = empiroar_wgr::WgrPreprocessor::new();
        let mut geno_a = genotypes.clone();
        preprocessor
            .preprocess_genotypes_with_precomputed_matrix(&mut geno_a, &proj)
            .expect("preprocess A failed");
        let preds_a_single = LocoGenerator::compute_block_ridge_all_lambdas_threadsafe(
            &geno_a.view(),
            &pheno_a,
            &lambda_grid,
            TraitType::Quantitative,
        )
        .expect("single-phenotype A failed");

        let mut geno_b = genotypes.clone();
        preprocessor
            .preprocess_genotypes_with_precomputed_matrix(&mut geno_b, &proj)
            .expect("preprocess B failed");
        let preds_b_single = LocoGenerator::compute_block_ridge_all_lambdas_threadsafe(
            &geno_b.view(),
            &pheno_b,
            &lambda_grid,
            TraitType::Quantitative,
        )
        .expect("single-phenotype B failed");

        // Multi-phenotype (raw genotypes; preprocessing happens inside per-phenotype)
        let no_missing = empty_missingness(n_variants);
        let vs_a = PhenotypeValidSamples::from_phenotype(&pheno_a);
        let vs_b = PhenotypeValidSamples::from_phenotype(&pheno_b);
        let multi_results = LocoGenerator::compute_block_ridge_multi_phenotype_static(
            &genotypes.view(),
            &[("A", &pheno_a, &proj, &vs_a), ("B", &pheno_b, &proj, &vs_b)],
            &lambda_grid,
            &no_missing,
            &[],
            "",
            FoldGram::Select,
        )
        .expect("multi-phenotype failed");

        assert_eq!(multi_results.len(), 2);
        assert_eq!(multi_results[0].phenotype_id, "A");
        assert_eq!(multi_results[1].phenotype_id, "B");

        // Compare results (must be identical within floating-point tolerance)
        let max_diff_a = (&multi_results[0].predictions - &preds_a_single)
            .mapv(f64::abs)
            .iter()
            .cloned()
            .fold(0.0f64, f64::max);
        let max_diff_b = (&multi_results[1].predictions - &preds_b_single)
            .mapv(f64::abs)
            .iter()
            .cloned()
            .fold(0.0f64, f64::max);

        assert!(
            max_diff_a < 1e-10,
            "Phenotype A: multi-phenotype result differs from single (max_diff={:.2e})",
            max_diff_a
        );
        assert!(
            max_diff_b < 1e-10,
            "Phenotype B: multi-phenotype result differs from single (max_diff={:.2e})",
            max_diff_b
        );
    }

    // -----------------------------------------------------------------------
    // 5c. Multi-phenotype Level 0 block processing test
    // -----------------------------------------------------------------------
    #[test]
    fn test_multi_phenotype_level0_block_shape() {
        let n_samples = 100;
        let n_variants = 30;
        let genotypes = make_genotype_block(n_samples, n_variants, 77);
        let pheno_a = make_qt_phenotype(n_samples, 10);
        let pheno_b = make_qt_phenotype(n_samples, 20);
        let pheno_c = make_bt_phenotype(n_samples, 30);
        let proj = PrecomputedProjectionMatrix::identity(n_samples);

        let lambda_grid = LocoGenerator::generate_regenie_lambda_grid_l0_static(1000);
        let n_lambdas = lambda_grid.len();

        let no_missing = empty_missingness(n_variants);
        let vs_qt1 = PhenotypeValidSamples::from_phenotype(&pheno_a);
        let vs_qt2 = PhenotypeValidSamples::from_phenotype(&pheno_b);
        let vs_bt1 = PhenotypeValidSamples::from_phenotype(&pheno_c);
        let results = LocoGenerator::compute_block_ridge_multi_phenotype_static(
            &genotypes.view(),
            &[
                ("qt1", &pheno_a, &proj, &vs_qt1),
                ("qt2", &pheno_b, &proj, &vs_qt2),
                ("bt1", &pheno_c, &proj, &vs_bt1),
            ],
            &lambda_grid,
            &no_missing,
            &[],
            "",
            FoldGram::Select,
        )
        .expect("multi-phenotype block failed");

        assert_eq!(results.len(), 3);
        for result in &results {
            assert_eq!(
                result.predictions.nrows(),
                n_samples,
                "wrong rows for {}",
                result.phenotype_id
            );
            assert_eq!(
                result.predictions.ncols(),
                n_lambdas,
                "wrong cols for {}",
                result.phenotype_id
            );
            // Predictions should not be all zeros (ridge regression on synthetic data)
            let sum = result.predictions.mapv(f64::abs).sum();
            assert!(
                sum > 0.0,
                "predictions are all zero for {}",
                result.phenotype_id
            );
            assert_eq!(
                result.n_valid_samples, n_samples,
                "all samples should be valid for {}",
                result.phenotype_id
            );
        }
    }

    // -----------------------------------------------------------------------
    // 5d. Multi-phenotype LOCO isolation: changing one phenotype must not
    // affect the other's predictions.
    // -----------------------------------------------------------------------
    #[test]
    fn test_multi_phenotype_isolation() {
        let n_samples = 120;
        let n_variants = 35;
        let genotypes = make_genotype_block(n_samples, n_variants, 33);
        let pheno_a = make_qt_phenotype(n_samples, 1);
        let pheno_b_v1 = make_qt_phenotype(n_samples, 2);
        let pheno_b_v2 = make_qt_phenotype(n_samples, 999); // Different phenotype B
        let proj = PrecomputedProjectionMatrix::identity(n_samples);

        let lambda_grid = LocoGenerator::generate_regenie_lambda_grid_l0_static(2000);

        let no_missing = empty_missingness(n_variants);
        let vs_a = PhenotypeValidSamples::from_phenotype(&pheno_a);
        let vs_b_v1 = PhenotypeValidSamples::from_phenotype(&pheno_b_v1);
        let vs_b_v2 = PhenotypeValidSamples::from_phenotype(&pheno_b_v2);
        let results_v1 = LocoGenerator::compute_block_ridge_multi_phenotype_static(
            &genotypes.view(),
            &[
                ("A", &pheno_a, &proj, &vs_a),
                ("B", &pheno_b_v1, &proj, &vs_b_v1),
            ],
            &lambda_grid,
            &no_missing,
            &[],
            "",
            FoldGram::Select,
        )
        .expect("v1 failed");

        let results_v2 = LocoGenerator::compute_block_ridge_multi_phenotype_static(
            &genotypes.view(),
            &[
                ("A", &pheno_a, &proj, &vs_a),
                ("B", &pheno_b_v2, &proj, &vs_b_v2),
            ],
            &lambda_grid,
            &no_missing,
            &[],
            "",
            FoldGram::Select,
        )
        .expect("v2 failed");

        // Phenotype A predictions must be identical regardless of phenotype B's values
        let max_diff_a = (&results_v1[0].predictions - &results_v2[0].predictions)
            .mapv(f64::abs)
            .iter()
            .cloned()
            .fold(0.0f64, f64::max);

        assert!(
            max_diff_a < 1e-10,
            "Phenotype A predictions changed when phenotype B changed (max_diff={:.2e})",
            max_diff_a
        );

        // Phenotype B predictions should differ (different phenotype data)
        let max_diff_b = (&results_v1[1].predictions - &results_v2[1].predictions)
            .mapv(f64::abs)
            .iter()
            .cloned()
            .fold(0.0f64, f64::max);

        assert!(
            max_diff_b > 1e-6,
            "Phenotype B predictions did not change when its data changed (max_diff={:.2e})",
            max_diff_b
        );
    }

    // -----------------------------------------------------------------------
    // Edge case: one phenotype is entirely NaN. Should produce zero
    // predictions without crashing or affecting the other phenotype.
    // -----------------------------------------------------------------------
    #[test]
    fn test_multi_phenotype_all_missing_for_one() {
        let n_samples = 100;
        let n_variants = 30;
        let genotypes = make_genotype_block(n_samples, n_variants, 77);
        let pheno_good = make_qt_phenotype(n_samples, 10);
        let pheno_all_nan = Array1::from_elem(n_samples, f64::NAN);
        let proj = PrecomputedProjectionMatrix::identity(n_samples);
        // The all-NaN phenotype has 0 valid samples; its projection is unused
        // but must be provided. identity(0) would be degenerate, so reuse the
        // good phenotype's projection -- the all-NaN path short-circuits before
        // preprocessing is reached.
        let proj_nan = PrecomputedProjectionMatrix::identity(n_samples);

        let lambda_grid = LocoGenerator::generate_regenie_lambda_grid_l0_static(1000);

        let no_missing = empty_missingness(n_variants);
        let vs_good = PhenotypeValidSamples::from_phenotype(&pheno_good);
        let vs_all_nan = PhenotypeValidSamples::from_phenotype(&pheno_all_nan);
        let results = LocoGenerator::compute_block_ridge_multi_phenotype_static(
            &genotypes.view(),
            &[
                ("good", &pheno_good, &proj, &vs_good),
                ("all_nan", &pheno_all_nan, &proj_nan, &vs_all_nan),
            ],
            &lambda_grid,
            &no_missing,
            &[],
            "",
            FoldGram::Select,
        )
        .expect("should not fail with one all-NaN phenotype");

        assert_eq!(results.len(), 2);

        // The good phenotype should have valid predictions.
        assert_eq!(results[0].phenotype_id, "good");
        assert_eq!(results[0].n_valid_samples, n_samples);
        let good_sum = results[0].predictions.mapv(f64::abs).sum();
        assert!(
            good_sum > 0.0,
            "good phenotype should have non-zero predictions"
        );

        // The all-NaN phenotype should have zero predictions and 0 valid samples.
        assert_eq!(results[1].phenotype_id, "all_nan");
        assert_eq!(results[1].n_valid_samples, 0);
        let nan_sum = results[1].predictions.mapv(f64::abs).sum();
        assert_eq!(
            nan_sum, 0.0,
            "all-NaN phenotype should have zero predictions"
        );
    }
