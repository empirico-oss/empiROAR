    /// Helper: generate a covariate matrix (intercept + 2 random covariates).
    fn make_covariates(n_samples: usize, seed: u64) -> Array2<f64> {
        let mut rng = SimpleRng::new(seed);
        Array2::from_shape_fn((n_samples, 3), |(_, j)| {
            if j == 0 {
                1.0
            } else {
                rng.next_f64() * 2.0 - 1.0
            }
        })
    }

    /// Run both Independent and SharedCorrected on the same data, return
    /// (independent_results, shared_results).
    fn run_both_strategies(
        genotypes: &Array2<f64>,
        phenotypes_with_missingness: &[(&str, Array1<f64>)],
        covariates: &Array2<f64>,
        n_variants_total: usize,
    ) -> (
        Vec<empiroar_wgr::loco_generator::MultiPhenotypeBlockResult>,
        Vec<empiroar_wgr::loco_generator::MultiPhenotypeBlockResult>,
    ) {
        let n_samples = genotypes.nrows();
        let n_variants = genotypes.ncols();
        let lambda_grid = LocoGenerator::generate_regenie_lambda_grid_l0_static(n_variants_total);
        let no_missing = empty_missingness(n_variants);
        let preprocessor = empiroar_wgr::WgrPreprocessor::new();

        // Shared fold assignment used by both strategies.
        let fold_assignment =
            SharedCVFoldAssignment::new(n_samples, 5).expect("fold assignment failed");

        // --- Independent path ---
        let mut independent_results = Vec::new();
        for (id, pheno) in phenotypes_with_missingness {
            let valid: Vec<usize> = (0..n_samples).filter(|&i| pheno[i].is_finite()).collect();
            let n_valid = valid.len();
            if n_valid == 0 {
                continue;
            }
            let compact_cov = covariates.select(ndarray::Axis(0), &valid);
            let std_cov = preprocessor
                .regenie_standardize_covariates(Some(&compact_cov), n_valid)
                .expect("standardize covariates failed");
            let proj = PrecomputedProjectionMatrix::new(&std_cov, &preprocessor.config)
                .expect("projection failed");
            let vs = PhenotypeValidSamples::from_phenotype(pheno);

            let results = LocoGenerator::compute_block_ridge_multi_phenotype_static(
                &genotypes.view(),
                &[(id, pheno, &proj, &vs)],
                &lambda_grid,
                &no_missing,
                &[],
                "",
                FoldGram::Select,
            )
            .expect("independent ridge failed");
            independent_results.push(results.into_iter().next().unwrap());
        }

        // --- SharedCorrected path ---
        let all_std_cov = preprocessor
            .regenie_standardize_covariates(Some(covariates), n_samples)
            .expect("all-sample standardize failed");
        let shared_proj = PrecomputedProjectionMatrix::new(&all_std_cov, &preprocessor.config)
            .expect("shared projection failed");

        let pheno_refs: Vec<(&str, &Array1<f64>, PhenotypeValidSamples)> =
            phenotypes_with_missingness
                .iter()
                .map(|(id, pheno)| {
                    let vs = PhenotypeValidSamples::from_phenotype(pheno);
                    (*id, pheno, vs)
                })
                .collect();
        let fold_metas: Vec<PhenotypeFoldMetadata> = pheno_refs
            .iter()
            .map(|(_, _, vs)| PhenotypeFoldMetadata::new(vs, &fold_assignment))
            .collect();
        let pheno_tuples: Vec<(
            &str,
            &Array1<f64>,
            &PhenotypeValidSamples,
            &PhenotypeFoldMetadata,
        )> = pheno_refs
            .iter()
            .zip(fold_metas.iter())
            .map(|((id, pheno, vs), fm)| (*id, *pheno, vs, fm))
            .collect();

        let mut genotypes_mut = genotypes.clone();
        let shared_results = LocoGenerator::compute_block_ridge_shared_corrected_static(
            &mut genotypes_mut,
            &shared_proj,
            &pheno_tuples,
            &lambda_grid,
            &fold_assignment,
            "",
            FoldGram::Select,
        )
        .expect("shared corrected ridge failed");

        (independent_results, shared_results)
    }

    /// With zero missingness, SharedCorrected and Independent must produce
    /// identical results (< 1e-10 tolerance).
    #[test]
    fn test_no_missingness_equivalence() {
        let n_samples = 200;
        let n_variants = 50;
        let genotypes = make_genotype_block(n_samples, n_variants, 42);
        let pheno_a = make_qt_phenotype(n_samples, 100);
        let pheno_b = make_qt_phenotype(n_samples, 200);
        let covariates = make_covariates(n_samples, 300);

        let phenotypes = vec![("A", pheno_a), ("B", pheno_b)];

        let (indep, shared) = run_both_strategies(&genotypes, &phenotypes, &covariates, 5000);

        assert_eq!(indep.len(), shared.len());
        for (i, (ind, sh)) in indep.iter().zip(shared.iter()).enumerate() {
            assert_eq!(ind.n_valid_samples, sh.n_valid_samples);
            let max_diff = (&ind.predictions - &sh.predictions)
                .mapv(f64::abs)
                .iter()
                .cloned()
                .fold(0.0f64, f64::max);
            assert!(
                max_diff < 1e-10,
                "Phenotype {} (no missingness): shared differs from independent (max_diff={:.2e})",
                i,
                max_diff,
            );
        }
    }

    /// Single phenotype with no missingness should match Independent exactly.
    #[test]
    fn test_single_phenotype_no_missingness() {
        let n_samples = 150;
        let n_variants = 30;
        let genotypes = make_genotype_block(n_samples, n_variants, 42);
        let pheno = make_qt_phenotype(n_samples, 100);
        let covariates = make_covariates(n_samples, 300);

        let phenotypes = vec![("only", pheno)];

        let (indep, shared) = run_both_strategies(&genotypes, &phenotypes, &covariates, 3000);

        assert_eq!(indep.len(), 1);
        assert_eq!(shared.len(), 1);
        let max_diff = (&indep[0].predictions - &shared[0].predictions)
            .mapv(f64::abs)
            .iter()
            .cloned()
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-10,
            "Single phenotype (no miss): shared must match independent (max_diff={:.2e})",
            max_diff,
        );
    }

    /// Edge case: one phenotype is entirely NaN. Should produce zero
    /// predictions without crashing. The other phenotype is unaffected.
    #[test]
    fn test_all_missing_for_one_phenotype() {
        let n_samples = 100;
        let n_variants = 30;
        let genotypes = make_genotype_block(n_samples, n_variants, 42);
        let pheno_good = make_qt_phenotype(n_samples, 100);
        let pheno_nan = Array1::from_elem(n_samples, f64::NAN);
        let covariates = make_covariates(n_samples, 300);

        let n_variants_total = 3000;
        let lambda_grid = LocoGenerator::generate_regenie_lambda_grid_l0_static(n_variants_total);

        let preprocessor = empiroar_wgr::WgrPreprocessor::new();
        let all_std_cov = preprocessor
            .regenie_standardize_covariates(Some(&covariates), n_samples)
            .expect("standardize failed");
        let shared_proj = PrecomputedProjectionMatrix::new(&all_std_cov, &preprocessor.config)
            .expect("projection failed");

        let vs_good = PhenotypeValidSamples::from_phenotype(&pheno_good);
        let vs_nan = PhenotypeValidSamples::from_phenotype(&pheno_nan);
        let fold_assignment = SharedCVFoldAssignment::new(n_samples, 5).expect("fold assignment");
        let fm_good = PhenotypeFoldMetadata::new(&vs_good, &fold_assignment);
        let fm_nan = PhenotypeFoldMetadata::new(&vs_nan, &fold_assignment);

        let mut genotypes_mut = genotypes.clone();
        let results = LocoGenerator::compute_block_ridge_shared_corrected_static(
            &mut genotypes_mut,
            &shared_proj,
            &[
                ("good", &pheno_good, &vs_good, &fm_good),
                ("nan", &pheno_nan, &vs_nan, &fm_nan),
            ],
            &lambda_grid,
            &fold_assignment,
            "",
            FoldGram::Select,
        )
        .expect("should not crash with all-NaN phenotype");

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].phenotype_id, "good");
        assert_eq!(results[0].n_valid_samples, n_samples);
        let good_sum = results[0].predictions.mapv(f64::abs).sum();
        assert!(
            good_sum > 0.0,
            "good phenotype should have non-zero predictions"
        );

        assert_eq!(results[1].phenotype_id, "nan");
        assert_eq!(results[1].n_valid_samples, 0);
        let nan_sum = results[1].predictions.mapv(f64::abs).sum();
        assert_eq!(
            nan_sum, 0.0,
            "all-NaN phenotype should have zero predictions"
        );
    }

    /// SharedCorrected must emit finite predictions only for valid samples,
    /// even when covariate projection has to account for missing phenotypes.
    #[test]
    fn shared_corrected_predicts_finite_values_for_valid_samples() {
        let n_samples = 200;
        let n_variants = 40;
        let genotypes = make_genotype_block(n_samples, n_variants, 42);
        let mut pheno = make_qt_phenotype(n_samples, 100);
        let covariates = make_covariates(n_samples, 300);

        let missing_indices: Vec<usize> = (20..60).collect();
        for &i in &missing_indices {
            pheno[i] = f64::NAN;
        }

        let n_variants_total = 5000;
        let lambda_grid = LocoGenerator::generate_regenie_lambda_grid_l0_static(n_variants_total);

        let preprocessor = empiroar_wgr::WgrPreprocessor::new();
        let all_std_cov = preprocessor
            .regenie_standardize_covariates(Some(&covariates), n_samples)
            .expect("standardize failed");
        let shared_proj = PrecomputedProjectionMatrix::new(&all_std_cov, &preprocessor.config)
            .expect("projection failed");

        let vs = PhenotypeValidSamples::from_phenotype(&pheno);
        let fold_assignment = SharedCVFoldAssignment::new(n_samples, 5).expect("fold assignment");
        let fm = PhenotypeFoldMetadata::new(&vs, &fold_assignment);

        let mut genotypes_mut = genotypes.clone();
        let results = LocoGenerator::compute_block_ridge_shared_corrected_static(
            &mut genotypes_mut,
            &shared_proj,
            &[("pheno", &pheno, &vs, &fm)],
            &lambda_grid,
            &fold_assignment,
            "",
            FoldGram::Select,
        )
        .expect("shared corrected failed");

        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].predictions.nrows(),
            n_samples - missing_indices.len(),
            "Compact predictions should have n_valid rows"
        );
        assert!(
            results[0].predictions.iter().all(|value| value.is_finite()),
            "SharedCorrected produced non-finite predictions for valid samples"
        );
        let missing_set: std::collections::HashSet<u32> =
            missing_indices.iter().map(|&v| v as u32).collect();
        for &idx in &results[0].prediction_row_indices {
            assert!(
                !missing_set.contains(&idx),
                "Missing sample {} should not appear in prediction_row_indices",
                idx
            );
        }
    }

    // -----------------------------------------------------------------------
    // Fold sample ID resolution correctness
    // -----------------------------------------------------------------------
    #[test]
    fn test_fold_sample_id_resolution() {
        let n_samples = 200;
        let k_folds = 5;
        let master_sample_ids: Vec<String> =
            (0..n_samples).map(|i| format!("SAMPLE_{}", i)).collect();

        // Phenotype with 10% missingness at indices 10..30
        let missing_indices: Vec<usize> = (10..30).collect();
        let mut pheno = make_qt_phenotype(n_samples, 77);
        for &i in &missing_indices {
            pheno[i] = f64::NAN;
        }

        let vs = PhenotypeValidSamples::from_phenotype(&pheno);
        let fold_assignment =
            SharedCVFoldAssignment::new(n_samples, k_folds).expect("fold assignment");
        let fm = PhenotypeFoldMetadata::new(&vs, &fold_assignment);

        // Resolve indices to sample IDs (mirrors runner.rs logic)
        let fold_ids: Vec<Vec<String>> = fm
            .valid_per_fold
            .iter()
            .map(|indices| {
                indices
                    .iter()
                    .map(|&idx| master_sample_ids[idx].clone())
                    .collect()
            })
            .collect();

        // Every resolved sample ID must correspond to its union index
        for (k, ids) in fold_ids.iter().enumerate() {
            for id in ids {
                let idx: usize = id.strip_prefix("SAMPLE_").unwrap().parse().unwrap();
                assert_eq!(
                    fold_assignment.sample_fold[idx] as usize, k,
                    "Sample {} should be in fold {}",
                    id, k
                );
                assert!(
                    !missing_indices.contains(&idx),
                    "Missing sample {} should not appear in fold assignments",
                    id
                );
            }
        }

        // Total resolved sample IDs should equal total valid samples
        let total_resolved: usize = fold_ids.iter().map(|v| v.len()).sum();
        assert_eq!(total_resolved, vs.n_valid);

        // Each valid sample should appear in exactly one fold
        let mut all_ids: Vec<&str> = fold_ids
            .iter()
            .flat_map(|v| v.iter().map(|s| s.as_str()))
            .collect();
        all_ids.sort();
        let deduped_len = all_ids.len();
        all_ids.dedup();
        assert_eq!(
            all_ids.len(),
            deduped_len,
            "No sample should appear in multiple folds"
        );

        // Fold sizes should match valid_cv_sizes
        for (k, ids) in fold_ids.iter().enumerate() {
            assert_eq!(
                ids.len(),
                fm.valid_cv_sizes[k],
                "Fold {} resolved count should match valid_cv_sizes",
                k
            );
        }
    }

    // -----------------------------------------------------------------------
    // Independent fold metadata: missing_per_fold must always be zero
    // -----------------------------------------------------------------------
    #[test]
    fn test_independent_fold_metadata_has_zero_missing_per_fold() {
        let n_union = 200;
        let k_folds = 5;
        let missing_range = 10..30;
        let n_missing = missing_range.len();

        let mut pheno = make_qt_phenotype(n_union, 42);
        for i in missing_range {
            pheno[i] = f64::NAN;
        }
        let n_valid = n_union - n_missing;

        let vs = PhenotypeValidSamples::from_phenotype(&pheno);
        let fm = PhenotypeFoldMetadata::from_balanced_folds(&vs, n_union, k_folds)
            .expect("from_balanced_folds");

        assert_eq!(fm.n_missing, n_missing);
        assert!(
            fm.direct_fold_grams,
            "Independent folds must set direct_fold_grams"
        );

        for (k, missing) in fm.missing_per_fold.iter().enumerate() {
            assert!(
                missing.is_empty(),
                "Independent fold {} must have zero missing samples, got {}",
                k,
                missing.len()
            );
        }

        let total_valid: usize = fm.valid_cv_sizes.iter().sum();
        assert_eq!(
            total_valid, n_valid,
            "valid_cv_sizes must sum to n_valid, not n_union"
        );

        let total_in_folds: usize = fm.valid_per_fold.iter().map(|v| v.len()).sum();
        assert_eq!(total_in_folds, n_valid);
    }

    // -----------------------------------------------------------------------
    // SharedCorrected fold metadata: missing_per_fold must partition missing
    // samples across union-level folds
    // -----------------------------------------------------------------------
    #[test]
    fn test_shared_corrected_fold_metadata_reports_missing_per_fold() {
        let n_union = 200;
        let k_folds = 5;
        let missing_range = 10..30;
        let n_missing = missing_range.len();

        let mut pheno = make_qt_phenotype(n_union, 42);
        for i in missing_range {
            pheno[i] = f64::NAN;
        }
        let n_valid = n_union - n_missing;

        let vs = PhenotypeValidSamples::from_phenotype(&pheno);
        let fa = SharedCVFoldAssignment::new(n_union, k_folds).expect("fold assignment");
        let fm = PhenotypeFoldMetadata::new(&vs, &fa);

        assert_eq!(fm.n_missing, n_missing);
        assert!(
            !fm.direct_fold_grams,
            "SharedCorrected folds must not set direct_fold_grams"
        );

        let total_missing: usize = fm.missing_per_fold.iter().map(|v| v.len()).sum();
        assert_eq!(
            total_missing, n_missing,
            "missing_per_fold must partition all missing samples"
        );

        assert!(
            fm.missing_per_fold.iter().any(|v| !v.is_empty()),
            "with 20 missing samples across 5 folds, at least one fold must have missing"
        );

        let total_valid: usize = fm.valid_cv_sizes.iter().sum();
        assert_eq!(total_valid, n_valid, "valid_cv_sizes must sum to n_valid");

        let total_in_folds: usize = fm.valid_per_fold.iter().map(|v| v.len()).sum();
        assert_eq!(total_in_folds, n_valid);
    }
