//! Tests for LOCO block ridge, projection, gram, and prediction assembly.
//!
//! Moved with the generator they lock. They still call `LocoGenerator` and
//! the original module path.

use super::{
    CompactPredictionBlock, FoldGram, Level0Block, Level0BlockResult, LocoGenerator,
    MultiPhenotypeBlockResult, PhenotypeFoldMetadata, SharedCVFoldAssignment, ValidationLevel,
};
use crate::entities::WgrError;
use crate::loco_generator::PhenotypeValidSamples;
use crate::preprocessing::PrecomputedProjectionMatrix;
use approx::assert_abs_diff_eq;
use ndarray::{Array1, Array2};

fn make_synthetic_features(n_samples: usize, n_features: usize, seed: u64) -> Array2<f64> {
    let mut rng_state = seed;
    let next = |s: &mut u64| -> f64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*s >> 33) as f64) / (u32::MAX as f64) - 0.5
    };
    Array2::from_shape_fn((n_samples, n_features), |_| next(&mut rng_state))
}

#[test]
fn level0_lambda_grid_is_the_fixed_five_point_grid() {
    let grid = LocoGenerator::generate_regenie_lambda_grid_l0_static(1000);
    let expected = [99_000.0, 3_000.0, 1_000.0, 1_000.0 / 3.0, 1_000.0 / 99.0];
    assert_eq!(grid.len(), expected.len());
    for (actual, expected) in grid.iter().zip(expected) {
        assert_abs_diff_eq!(*actual, expected, epsilon = 1e-9);
    }
}

#[test]
fn test_valid_sample_intersection() {
    let y1 = Array1::from_vec(vec![1.0, 2.0, f64::NAN, 4.0, 5.0]);
    let y2 = Array1::from_vec(vec![1.0, f64::NAN, 3.0, 4.0, 5.0]);

    let mut bitmap = croaring::Bitmap::from_range(0..5);
    for (i, &v) in y1.iter().enumerate() {
        if !v.is_finite() {
            bitmap.remove(i as u32);
        }
    }
    for (i, &v) in y2.iter().enumerate() {
        if !v.is_finite() {
            bitmap.remove(i as u32);
        }
    }

    let intersection: Vec<usize> = bitmap.iter().map(|x| x as usize).collect();
    assert_eq!(intersection, vec![0, 3, 4]);
}

#[test]
fn test_cholesky_bt_hessian_matches_lu() {
    let n = 50;
    let f = 8;
    let tau = 10.0;
    let features = make_synthetic_features(n, f, 42);

    // Build a realistic SPD Hessian: X'WX + tau*I
    let weights: Array1<f64> = Array1::from_shape_fn(n, |i| 0.1 + 0.01 * (i as f64));
    let xw = &features * &weights.view().insert_axis(ndarray::Axis(1));
    let mut hessian = xw.t().dot(&features);
    for i in 0..f {
        hessian[[i, i]] += tau;
    }

    let score = Array1::from_shape_fn(f, |i| (i as f64 + 1.0) * 0.5);

    // LU solve (reference).
    use ndarray_linalg::Solve;
    let lu_solution = hessian.solve(&score).unwrap();

    // Cholesky solve (production path).
    use ndarray_linalg::cholesky::{CholeskyFactorized, CholeskyInplace, SolveC, UPLO};
    let mut chol_ws = hessian.clone();
    chol_ws.cholesky_inplace(UPLO::Lower).unwrap();
    let mut rhs = score.clone();
    let factorized = CholeskyFactorized {
        factor: chol_ws.view(),
        uplo: UPLO::Lower,
    };
    factorized.solvec_inplace(&mut rhs).unwrap();
    let chol_solution = rhs;

    assert_eq!(lu_solution.len(), chol_solution.len());
    for i in 0..f {
        assert_abs_diff_eq!(lu_solution[i], chol_solution[i], epsilon = 1e-10);
    }
}

#[test]
fn block_ridge_maps_compact_predictions_back_to_union_space() {
    let raw_block_genotype = Array2::from_shape_vec(
        (5, 2),
        vec![
            0.0, 1.0, //
            1.0, 0.0, //
            2.0, 1.0, //
            0.0, 0.0, //
            1.0, 2.0, //
        ],
    )
    .expect("valid matrix shape");
    let phenotype = Array1::from_vec(vec![1.0, f64::NAN, 0.5, 2.0, f64::NAN]);
    let valid_samples = PhenotypeValidSamples::from_phenotype(&phenotype);
    let projection = PrecomputedProjectionMatrix::identity(valid_samples.n_valid);

    let mut missing0 = croaring::Bitmap::new();
    missing0.add(3);
    let missing1 = croaring::Bitmap::new();
    let variant_missingness = vec![missing0, missing1];

    let results = LocoGenerator::compute_block_ridge_multi_phenotype_static(
        &raw_block_genotype.view(),
        &[("pheno", &phenotype, &projection, &valid_samples)],
        &[0.1, 1.0],
        &variant_missingness,
        &[None],
        "",
        FoldGram::Select,
    )
    .expect("ridge computation should succeed");

    assert_eq!(results.len(), 1);
    let compact = &results[0].predictions;
    assert_eq!(results[0].prediction_row_indices, vec![0u32, 2, 3]);
    assert_eq!(results[0].n_union_samples, phenotype.len());
    assert_eq!(compact.nrows(), 3);
    assert_eq!(compact.ncols(), 2);

    let mut predictions = Array2::zeros((phenotype.len(), 2));
    for (row, &union_idx) in results[0].prediction_row_indices.iter().enumerate() {
        predictions
            .row_mut(union_idx as usize)
            .assign(&compact.row(row));
    }

    // Invalid phenotype rows remain neutral zeros in union space.
    assert_abs_diff_eq!(predictions[[1, 0]], 0.0, epsilon = 1e-12);
    assert_abs_diff_eq!(predictions[[1, 1]], 0.0, epsilon = 1e-12);
    assert_abs_diff_eq!(predictions[[4, 0]], 0.0, epsilon = 1e-12);
    assert_abs_diff_eq!(predictions[[4, 1]], 0.0, epsilon = 1e-12);

    // Valid rows should produce finite predictions.
    for &idx in &[0usize, 2usize, 3usize] {
        assert!(predictions[[idx, 0]].is_finite());
        assert!(predictions[[idx, 1]].is_finite());
    }
}

#[test]
fn combine_and_filter_level0_scatter_matches_extraction_order() {
    let generator = LocoGenerator::new();
    let extraction_order = vec![4usize, 0usize, 3usize];

    let block0 = Level0BlockResult {
        block_info: Level0Block {
            chromosome: "chr1".to_string(),
            block_index: 0,
            start_snp: 0,
            end_snp: 2,
            n_snps: 2,
        },
        predictions: CompactPredictionBlock {
            row_indices: Some(vec![0, 3, 4]),
            values: Array2::from_shape_vec(
                (3, 2),
                vec![
                    10.0, 11.0, //
                    30.0, 31.0, //
                    40.0, 41.0, //
                ],
            )
            .expect("valid compact block shape"),
            n_union: 6,
        },
        block_duration_ms: 1,
        phenotype_level0_time_ms: 2,
        gram_matrix_time_ms: 3,
        preprocess_time_ms: 4,
        shared_preprocess_time_ms: 5,
        shared_gram_time_ms: 6,
    };

    let block1 = Level0BlockResult {
        block_info: Level0Block {
            chromosome: "chr2".to_string(),
            block_index: 1,
            start_snp: 2,
            end_snp: 3,
            n_snps: 1,
        },
        predictions: CompactPredictionBlock {
            row_indices: Some(vec![3, 5]), // row 5 is not in extraction_order and must be ignored
            values: Array2::from_shape_vec((2, 1), vec![130.0, 150.0])
                .expect("valid compact block shape"),
            n_union: 6,
        },
        block_duration_ms: 1,
        phenotype_level0_time_ms: 2,
        gram_matrix_time_ms: 3,
        preprocess_time_ms: 4,
        shared_preprocess_time_ms: 5,
        shared_gram_time_ms: 6,
    };

    let (combined, summaries) = generator
        .combine_and_filter_level0(vec![block0, block1], &extraction_order)
        .expect("combine should succeed");

    assert_eq!(combined.nrows(), 3);
    assert_eq!(combined.ncols(), 3);

    // Row 0 == union index 4
    assert_abs_diff_eq!(combined[[0, 0]], 40.0, epsilon = 1e-12);
    assert_abs_diff_eq!(combined[[0, 1]], 41.0, epsilon = 1e-12);
    assert_abs_diff_eq!(combined[[0, 2]], 0.0, epsilon = 1e-12);
    // Row 1 == union index 0
    assert_abs_diff_eq!(combined[[1, 0]], 10.0, epsilon = 1e-12);
    assert_abs_diff_eq!(combined[[1, 1]], 11.0, epsilon = 1e-12);
    assert_abs_diff_eq!(combined[[1, 2]], 0.0, epsilon = 1e-12);
    // Row 2 == union index 3
    assert_abs_diff_eq!(combined[[2, 0]], 30.0, epsilon = 1e-12);
    assert_abs_diff_eq!(combined[[2, 1]], 31.0, epsilon = 1e-12);
    assert_abs_diff_eq!(combined[[2, 2]], 130.0, epsilon = 1e-12);

    assert_eq!(summaries.len(), 2);
    assert_eq!(summaries[0].n_features, 2);
    assert_eq!(summaries[1].n_features, 1);
}

/// Closed-form ridge through the production Cholesky entry.
///
/// X = [[1,0],[0,1],[1,1]], y = [1,2,3], λ = 1 has analytical beta
/// [7/8, 11/8]. The Level 1 eigendecomposition test inlines the same
/// formula; this one calls `solve_ridge_cholesky_workspace`.
#[test]
fn cholesky_ridge_matches_closed_form() {
    let x = Array2::from_shape_vec((3, 2), vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap();
    let y = Array1::from_vec(vec![1.0, 2.0, 3.0]);
    let gram = x.t().dot(&x);
    let rhs = x.t().dot(&y);
    let mut regularized = Array2::zeros((2, 2));
    let mut rhs_buffer = Array1::zeros(2);
    let mut solutions = Array2::zeros((2, 1));

    LocoGenerator::solve_ridge_cholesky_workspace(
        &gram,
        &rhs,
        &[1.0],
        &mut regularized,
        &mut rhs_buffer,
        &mut solutions,
    )
    .expect("cholesky ridge");

    let beta0 = solutions[[0, 0]];
    let beta1 = solutions[[1, 0]];
    assert!((beta0 - 7.0 / 8.0).abs() < 1e-10, "beta0 {beta0} != 7/8");
    assert!((beta1 - 11.0 / 8.0).abs() < 1e-10, "beta1 {beta1} != 11/8");
}

fn assert_gram_close(actual: &Array2<f64>, expected: &Array2<f64>) {
    assert_eq!(actual.shape(), expected.shape());
    for (a, b) in actual.iter().zip(expected.iter()) {
        let tol = 1e-12 * (1.0 + b.abs());
        assert!(
            (a - b).abs() <= tol,
            "gram mismatch: actual={a} expected={b} tol={tol}"
        );
    }
}

#[test]
fn symmetric_gram_rows_matches_select_on_two_folds() {
    let n = 50usize;
    let p = 7usize;
    let genotype = make_synthetic_features(n, p, 7);
    let contiguous: Vec<usize> = (0..20).collect();
    let noncontiguous: Vec<usize> = (0..n).filter(|i| i % 2 == 1).collect();
    for indices in [&contiguous, &noncontiguous] {
        let selected = genotype.select(ndarray::Axis(0), indices);
        let expected = super::gram::symmetric_gram(&selected.view());
        let actual =
            super::gram::symmetric_gram_rows(&genotype.view(), indices, 3).expect("tiled gram");
        assert_gram_close(&actual, &expected);
    }
}

#[test]
fn predict_fold_rows_matches_select() {
    let n = 40usize;
    let p = 6usize;
    let n_lambdas = 3usize;
    let genotype = make_synthetic_features(n, p, 13);
    let solutions = Array2::from_shape_fn((p, n_lambdas), |(j, k)| {
        ((j + 1) as f64) * 0.01 - (k as f64) * 0.003
    });
    let indices: Vec<usize> = (0..n).filter(|i| i % 3 != 1).collect();
    let expected = genotype.select(ndarray::Axis(0), &indices).dot(&solutions);
    let mut tile = Array2::<f64>::zeros((5, p));
    let actual = super::gram::predict_fold_rows(&genotype.view(), &indices, &solutions, &mut tile)
        .expect("tiled prediction");
    assert_eq!(actual.shape(), expected.shape());
    for (a, b) in actual.iter().zip(expected.iter()) {
        let tol = 1e-12 * (1.0 + b.abs());
        assert!((a - b).abs() <= tol, "prediction {a} vs {b}");
    }
}

#[test]
fn whole_block_shared_gram_matches_tiled_partition() {
    let n = 47usize;
    let p = 9usize;
    let genotype = make_synthetic_features(n, p, 19);
    let cv_sizes = vec![10usize, 9, 11, 8, 9];
    assert_eq!(cv_sizes.iter().sum::<usize>(), n);
    let (tiled, _) = super::gram::compute_gram_matrices_tiled(&genotype.view(), n, &cv_sizes)
        .expect("tiled partition");
    let (ggt, g_folds) = super::gram::whole_block_shared_gram(&genotype.view(), &cv_sizes, false)
        .expect("whole-block partition");
    assert_gram_close(&ggt, &tiled.ggt);
    assert_eq!(g_folds.len(), tiled.g_folds.len());
    for (actual, expected) in g_folds.iter().zip(tiled.g_folds.iter()) {
        assert_gram_close(actual, expected);
    }
    let (direct, empty) = super::gram::whole_block_shared_gram(&genotype.view(), &cv_sizes, true)
        .expect("direct whole-block gram");
    assert!(empty.is_empty());
    assert_gram_close(&direct, &super::gram::symmetric_gram(&genotype.view()));
    let err = super::gram::whole_block_shared_gram(&genotype.view(), &[n - 1], false)
        .expect_err("fold sizes must cover the block");
    assert!(err.to_string().contains("do not cover"));
}

#[test]
fn accumulate_symmetric_gram_rows_uses_one_tile() {
    // The tile is reused; accumulate does not return an owned fold copy.
    let genotype = make_synthetic_features(50, 7, 11);
    let mut tile = Array2::<f64>::zeros((3, 7));
    let fold_a: Vec<usize> = (0..20).collect();
    let fold_b: Vec<usize> = (0..50).filter(|i| i % 2 == 0).collect();
    for indices in [&fold_a, &fold_b] {
        let mut gram = Array2::<f64>::zeros((7, 7));
        super::gram::accumulate_symmetric_gram_rows(
            &genotype.view(),
            indices,
            &mut tile,
            &mut gram,
        )
        .expect("accumulate into reused tile");
        let selected = genotype.select(ndarray::Axis(0), indices);
        let expected = super::gram::symmetric_gram(&selected.view());
        assert_gram_close(&gram, &expected);
    }
}

/// Tiled shared-corrected fold grams match select on one small block.
///
/// Two phenotypes, one with a missing sample so both the per-fold missing
/// gram and the direct-fold path run. The tiled prediction product reuses
/// the fold tile and must match the select product.
#[test]
fn tiled_shared_corrected_matches_select() {
    let n = 50usize;
    let p = 7usize;
    let genotype = make_synthetic_features(n, p, 19);
    let mut pheno_a = Array1::from_shape_fn(n, |i| ((i * 3) as f64) * 0.1 - 1.5);
    let pheno_b = Array1::from_shape_fn(n, |i| ((i * 5) as f64) * 0.07 - 0.8);
    pheno_a[4] = f64::NAN;
    pheno_a[17] = f64::NAN;
    let valid_a = PhenotypeValidSamples::from_phenotype(&pheno_a);
    let valid_b = PhenotypeValidSamples::from_phenotype(&pheno_b);
    let folds = SharedCVFoldAssignment::new(n, 5).expect("folds");
    let meta_a = PhenotypeFoldMetadata::new(&valid_a, &folds);
    let mut meta_b = PhenotypeFoldMetadata::from_balanced_folds(&valid_b, n, 5).expect("folds");
    // Force the direct-fold gram branch on one trait and the correction
    // branch on the other, in the same call.
    assert!(!meta_a.direct_fold_grams);
    meta_b.direct_fold_grams = true;
    let projection = PrecomputedProjectionMatrix::identity(n);
    let lambda = vec![0.1, 1.0];
    let phenotypes = [
        ("a", &pheno_a, &valid_a, &meta_a),
        ("b", &pheno_b, &valid_b, &meta_b),
    ];

    let mut select_geno = genotype.clone();
    let select = LocoGenerator::compute_block_ridge_shared_corrected_static(
        &mut select_geno,
        &projection,
        &phenotypes,
        &lambda,
        &folds,
        "",
        FoldGram::Select,
    )
    .expect("select ridge");
    let mut tiled_geno = genotype.clone();
    let tiled = LocoGenerator::compute_block_ridge_shared_corrected_static(
        &mut tiled_geno,
        &projection,
        &phenotypes,
        &lambda,
        &folds,
        "",
        FoldGram::Tiled { tile_rows: 8 },
    )
    .expect("tiled ridge");

    assert_eq!(select.len(), tiled.len());
    for (left, right) in select.iter().zip(tiled.iter()) {
        assert_eq!(left.phenotype_id, right.phenotype_id);
        assert_eq!(left.predictions.shape(), right.predictions.shape());
        for (a, b) in left.predictions.iter().zip(right.predictions.iter()) {
            let tol = 1e-8 * (1.0 + a.abs());
            assert!(
                (a - b).abs() <= tol,
                "{} prediction {a} vs {b}",
                left.phenotype_id
            );
        }
    }
}

/// Shared fold grams, not the direct-fold branch: `FoldGram::Tiled` must
/// match `FoldGram::Select` when `compute_gram_matrices_static` is the
/// flag-off path. Unequal `cv_sizes` include a zero fold.
#[test]
fn tiled_shared_corrected_matches_select_on_shared_fold_grams() {
    let n = 50usize;
    let p = 7usize;
    let genotype = make_synthetic_features(n, p, 23);
    let mut pheno_a = Array1::from_shape_fn(n, |i| ((i * 3) as f64) * 0.1 - 1.5);
    let pheno_b = Array1::from_shape_fn(n, |i| ((i * 5) as f64) * 0.07 - 0.8);
    pheno_a[4] = f64::NAN;
    pheno_a[17] = f64::NAN;
    let valid_a = PhenotypeValidSamples::from_phenotype(&pheno_a);
    let valid_b = PhenotypeValidSamples::from_phenotype(&pheno_b);
    let folds = SharedCVFoldAssignment::from_cv_sizes(vec![10, 15, 0, 25]);
    let meta_a = PhenotypeFoldMetadata::new(&valid_a, &folds);
    let meta_b = PhenotypeFoldMetadata::new(&valid_b, &folds);
    assert!(!meta_a.direct_fold_grams);
    assert!(!meta_b.direct_fold_grams);
    let projection = PrecomputedProjectionMatrix::identity(n);
    let lambda = vec![0.1, 1.0];
    let phenotypes = [
        ("a", &pheno_a, &valid_a, &meta_a),
        ("b", &pheno_b, &valid_b, &meta_b),
    ];

    let mut select_geno = genotype.clone();
    let select = LocoGenerator::compute_block_ridge_shared_corrected_static(
        &mut select_geno,
        &projection,
        &phenotypes,
        &lambda,
        &folds,
        "",
        FoldGram::Select,
    )
    .expect("select ridge");
    let mut tiled_geno = genotype.clone();
    let tiled = LocoGenerator::compute_block_ridge_shared_corrected_static(
        &mut tiled_geno,
        &projection,
        &phenotypes,
        &lambda,
        &folds,
        "",
        FoldGram::Tiled { tile_rows: 8 },
    )
    .expect("tiled ridge");

    assert_eq!(select.len(), tiled.len());
    for (left, right) in select.iter().zip(tiled.iter()) {
        assert_eq!(left.phenotype_id, right.phenotype_id);
        assert_eq!(left.predictions.shape(), right.predictions.shape());
        for (a, b) in left.predictions.iter().zip(right.predictions.iter()) {
            let tol = 1e-12 * (1.0 + a.abs());
            assert!(
                (a - b).abs() <= tol,
                "{} prediction {a} vs {b}",
                left.phenotype_id
            );
        }
    }
}

/// Low-mem Independent walks the live block. It must match Select, which
/// copies the valid rows first. One trait is complete, so the walk is the
/// whole block. One trait drops rows and reorders them to a fold override.
#[test]
fn tiled_independent_matches_select_on_complete_and_compact_rows() {
    let n = 40usize;
    let p = 6usize;
    let genotype = make_synthetic_features(n, p, 31);
    let mut missingness = vec![croaring::Bitmap::new(); p];
    missingness[1].add(3);
    missingness[1].add(11);
    missingness[2].add(7);

    let complete = Array1::from_shape_fn(n, |i| ((i * 3) as f64) * 0.11 - 1.2);
    let mut sparse = Array1::from_shape_fn(n, |i| ((i * 5) as f64) * 0.07 - 0.4);
    for index in [2usize, 9, 18, 27, 33] {
        sparse[index] = f64::NAN;
    }
    let valid_complete = PhenotypeValidSamples::from_phenotype(&complete);
    let valid_sparse = PhenotypeValidSamples::from_phenotype(&sparse);
    let projection = PrecomputedProjectionMatrix::identity(n);
    let lambda = vec![0.1, 1.0];

    let phenotypes = [
        ("complete", &complete, &projection, &valid_complete),
        ("sparse", &sparse, &projection, &valid_sparse),
    ];
    let fold_refs = vec![None, None];
    let select = LocoGenerator::compute_block_ridge_multi_phenotype_static(
        &genotype.view(),
        &phenotypes,
        &lambda,
        &missingness,
        &fold_refs,
        "",
        FoldGram::Select,
    )
    .expect("select independent");
    let tiled = LocoGenerator::compute_block_ridge_multi_phenotype_static(
        &genotype.view(),
        &phenotypes,
        &lambda,
        &missingness,
        &fold_refs,
        "",
        FoldGram::Tiled { tile_rows: 8 },
    )
    .expect("tiled independent");
    assert_phenotype_predictions_close(&select, &tiled, 1e-8);

    let override_meta = fold_override_for(&valid_sparse, n);
    let phenotypes = [("sparse", &sparse, &projection, &valid_sparse)];
    let fold_refs = vec![Some(&override_meta)];
    let select = LocoGenerator::compute_block_ridge_multi_phenotype_static(
        &genotype.view(),
        &phenotypes,
        &lambda,
        &missingness,
        &fold_refs,
        "",
        FoldGram::Select,
    )
    .expect("select fold override");
    let tiled = LocoGenerator::compute_block_ridge_multi_phenotype_static(
        &genotype.view(),
        &phenotypes,
        &lambda,
        &missingness,
        &fold_refs,
        "",
        FoldGram::Tiled { tile_rows: 8 },
    )
    .expect("tiled fold override");
    assert_phenotype_predictions_close(&select, &tiled, 1e-8);
}

/// Runner projections are built on compact standardized covariates, so
/// `xt` is K×n_valid. Low-mem must residualize those compact slots. Union
/// ids would read the wrong columns of `xt` (or reject the row).
#[test]
fn tiled_independent_matches_select_with_compact_covariate_projection() {
    let n = 36usize;
    let p = 5usize;
    let genotype = make_synthetic_features(n, p, 41);
    let mut missingness = vec![croaring::Bitmap::new(); p];
    missingness[0].add(1);
    missingness[0].add(14);
    missingness[3].add(8);

    let mut complete = Array1::from_shape_fn(n, |i| ((i * 3) as f64) * 0.11 - 1.2);
    let mut sparse = complete.clone();
    for index in [2usize, 9, 18, 27, 33] {
        sparse[index] = f64::NAN;
    }
    // A non-zero phenotype so residualization is not a no-op on y either.
    complete[0] += 0.25;
    let valid_complete = PhenotypeValidSamples::from_phenotype(&complete);
    let valid_sparse = PhenotypeValidSamples::from_phenotype(&sparse);
    let config = crate::preprocessing::WgrPreprocessingConfig {
        residualize_genotypes: true,
        add_intercept: false,
        use_orthonormal_basis: false,
        ..crate::preprocessing::WgrPreprocessingConfig::default()
    };
    let complete_projection = compact_projection(&valid_complete, 7, &config);
    let sparse_projection = compact_projection(&valid_sparse, 11, &config);
    assert_eq!(complete_projection.xt.ncols(), valid_complete.n_valid);
    assert_eq!(sparse_projection.xt.ncols(), valid_sparse.n_valid);
    assert!(complete_projection.residualize_enabled);
    let lambda = vec![0.1, 1.0];

    let phenotypes = [("complete", &complete, &complete_projection, &valid_complete)];
    let fold_refs = vec![None];
    let select = LocoGenerator::compute_block_ridge_multi_phenotype_static(
        &genotype.view(),
        &phenotypes,
        &lambda,
        &missingness,
        &fold_refs,
        "",
        FoldGram::Select,
    )
    .expect("select complete covariates");
    let tiled = LocoGenerator::compute_block_ridge_multi_phenotype_static(
        &genotype.view(),
        &phenotypes,
        &lambda,
        &missingness,
        &fold_refs,
        "",
        FoldGram::Tiled { tile_rows: 8 },
    )
    .expect("tiled complete covariates");
    assert_phenotype_predictions_close(&select, &tiled, 1e-8);

    let mut live = genotype.clone();
    let inplace = LocoGenerator::fit_trait_on_live_block(
        &mut live,
        "complete",
        &complete,
        &complete_projection,
        &valid_complete,
        &missingness,
        None,
        &lambda,
        "",
        false,
    )
    .expect("inplace complete covariates");
    assert_phenotype_predictions_close(&select, &[inplace], 1e-8);
    let mut densified = genotype.clone();
    for (col_idx, bitmap) in missingness.iter().enumerate() {
        if bitmap.is_empty() {
            continue;
        }
        let col = densified.column(col_idx);
        let present: Vec<f64> = (0..n)
            .filter(|row| !bitmap.contains(*row as u32))
            .map(|row| col[row])
            .collect();
        if present.is_empty() {
            continue;
        }
        let mean = present.iter().sum::<f64>() / present.len() as f64;
        for uid in bitmap.iter() {
            densified[[uid as usize, col_idx]] = mean;
        }
    }
    let densified_fit = LocoGenerator::fit_trait_on_live_block(
        &mut densified,
        "complete",
        &complete,
        &complete_projection,
        &valid_complete,
        &missingness,
        None,
        &lambda,
        "",
        true,
    )
    .expect("densified inplace");
    assert_phenotype_predictions_close(&select, &[densified_fit], 1e-8);
    assert!(
        live.iter()
            .zip(genotype.iter())
            .any(|(left, right)| left != right),
        "a complete in-place fit must residualize the live block"
    );

    let override_meta = fold_override_for(&valid_sparse, n);
    let phenotypes = [("sparse", &sparse, &sparse_projection, &valid_sparse)];
    let fold_refs = vec![Some(&override_meta)];
    let select = LocoGenerator::compute_block_ridge_multi_phenotype_static(
        &genotype.view(),
        &phenotypes,
        &lambda,
        &missingness,
        &fold_refs,
        "",
        FoldGram::Select,
    )
    .expect("select sparse covariates");
    let tiled = LocoGenerator::compute_block_ridge_multi_phenotype_static(
        &genotype.view(),
        &phenotypes,
        &lambda,
        &missingness,
        &fold_refs,
        "",
        FoldGram::Tiled { tile_rows: 8 },
    )
    .expect("tiled sparse covariates");
    assert_phenotype_predictions_close(&select, &tiled, 1e-8);

    let mut live = genotype;
    let inplace = LocoGenerator::fit_trait_on_live_block(
        &mut live,
        "sparse",
        &sparse,
        &sparse_projection,
        &valid_sparse,
        &missingness,
        Some(&override_meta),
        &lambda,
        "",
        false,
    )
    .expect("inplace sparse covariates");
    assert_phenotype_predictions_close(&select, &[inplace], 1e-8);
}

/// Same compact layout as the simple-standardization test, but with
/// `WgrPreprocessor::new()` defaults: orthonormal basis and intercept.
#[test]
fn tiled_independent_matches_select_with_default_compact_projection() {
    let n = 36usize;
    let p = 5usize;
    let genotype = make_synthetic_features(n, p, 43);
    let mut missingness = vec![croaring::Bitmap::new(); p];
    missingness[0].add(1);
    missingness[0].add(14);
    missingness[3].add(8);

    let mut complete = Array1::from_shape_fn(n, |i| ((i * 3) as f64) * 0.11 - 1.2);
    let mut sparse = complete.clone();
    for index in [2usize, 9, 18, 27, 33] {
        sparse[index] = f64::NAN;
    }
    complete[0] += 0.25;
    let valid_complete = PhenotypeValidSamples::from_phenotype(&complete);
    let valid_sparse = PhenotypeValidSamples::from_phenotype(&sparse);
    let config = crate::preprocessing::WgrPreprocessingConfig::default();
    assert!(config.use_orthonormal_basis);
    assert!(config.add_intercept);
    let complete_projection = compact_projection(&valid_complete, 7, &config);
    let sparse_projection = compact_projection(&valid_sparse, 11, &config);
    assert_eq!(complete_projection.xt.ncols(), valid_complete.n_valid);
    assert_eq!(sparse_projection.xt.ncols(), valid_sparse.n_valid);
    let lambda = vec![0.1, 1.0];

    let phenotypes = [("complete", &complete, &complete_projection, &valid_complete)];
    let fold_refs = vec![None];
    let select = LocoGenerator::compute_block_ridge_multi_phenotype_static(
        &genotype.view(),
        &phenotypes,
        &lambda,
        &missingness,
        &fold_refs,
        "",
        FoldGram::Select,
    )
    .expect("select default complete covariates");
    let tiled = LocoGenerator::compute_block_ridge_multi_phenotype_static(
        &genotype.view(),
        &phenotypes,
        &lambda,
        &missingness,
        &fold_refs,
        "",
        FoldGram::Tiled { tile_rows: 8 },
    )
    .expect("tiled default complete covariates");
    assert_phenotype_predictions_close(&select, &tiled, 1e-8);

    let override_meta = fold_override_for(&valid_sparse, n);
    let phenotypes = [("sparse", &sparse, &sparse_projection, &valid_sparse)];
    let fold_refs = vec![Some(&override_meta)];
    let select = LocoGenerator::compute_block_ridge_multi_phenotype_static(
        &genotype.view(),
        &phenotypes,
        &lambda,
        &missingness,
        &fold_refs,
        "",
        FoldGram::Select,
    )
    .expect("select default sparse covariates");
    let tiled = LocoGenerator::compute_block_ridge_multi_phenotype_static(
        &genotype.view(),
        &phenotypes,
        &lambda,
        &missingness,
        &fold_refs,
        "",
        FoldGram::Tiled { tile_rows: 8 },
    )
    .expect("tiled default sparse covariates");
    assert_phenotype_predictions_close(&select, &tiled, 1e-8);
}

/// A partial missing bitmap is replaced with the non-missing mean. An
/// empty bitmap and an all-missing bitmap are left as densify wrote them.
#[test]
fn impute_missing_dosages_replaces_only_a_partial_bitmap() {
    let mut block = Array2::from_elem((4, 3), 1.0);
    block[[1, 0]] = 99.0;
    block[[0, 1]] = 0.0;
    block[[2, 2]] = 7.0;
    let mut partial = croaring::Bitmap::new();
    partial.add(1);
    let mut all_missing = croaring::Bitmap::new();
    for row in 0..4 {
        all_missing.add(row);
    }
    super::live_block::impute_missing_dosages(
        &mut block,
        &[partial, croaring::Bitmap::new(), all_missing],
    );
    assert_eq!(block[[1, 0]], 1.0, "partial missing slot takes the mean");
    assert_eq!(block[[0, 1]], 0.0, "an empty bitmap is not rewritten");
    assert_eq!(block[[2, 2]], 7.0, "an all-missing column is left alone");
}

/// One column panel is gathered once, imputed, and residualized. It matches
/// the full-column residualize used by the select path.
#[test]
fn residualize_column_panel_matches_full_column() {
    let n_union = 12usize;
    let p = 5usize;
    let genotype = make_synthetic_features(n_union, p, 29);
    let mut phenotype = Array1::from_shape_fn(n_union, |i| (i as f64) * 0.2);
    phenotype[2] = f64::NAN;
    phenotype[9] = f64::NAN;
    let valid = PhenotypeValidSamples::from_phenotype(&phenotype);
    let work_order = valid.valid_indices.clone();
    let mut missingness = vec![croaring::Bitmap::new(); p];
    missingness[1].add(4);
    missingness[1].add(2);
    let config = crate::preprocessing::WgrPreprocessingConfig {
        residualize_genotypes: true,
        add_intercept: false,
        use_orthonormal_basis: false,
        ..crate::preprocessing::WgrPreprocessingConfig::default()
    };
    let projection = compact_projection(&valid, 5, &config);
    let position_of = super::live_block::union_position(n_union, &work_order);
    let imputation = super::live_block::precompute_column_imputation(
        &genotype.view(),
        &work_order,
        &position_of,
        &missingness,
    );
    let slots = super::live_block::projection_slots_for_work_order(
        &work_order,
        &valid,
        projection.xt.ncols(),
        projection.residualize_enabled,
    )
    .expect("slots");
    let preprocessor = crate::preprocessing::WgrPreprocessor::new();
    let mut panel = Array2::<f64>::zeros((work_order.len(), 5));
    super::live_block::residualize_column_panel(
        &genotype.view(),
        &work_order,
        1..3,
        &imputation,
        &slots,
        &projection,
        &preprocessor,
        &mut panel,
        1,
    )
    .expect("panel");
    for (panel_col, col_idx) in (1..3).enumerate() {
        let mut column = Vec::with_capacity(work_order.len());
        for &uid in &work_order {
            column.push(genotype[[uid, col_idx]]);
        }
        let missing = imputation.missing_slots[col_idx].as_slice();
        if !missing.is_empty() {
            let mean = imputation.means[col_idx];
            for &slot in missing {
                column[slot] = mean;
            }
        }
        preprocessor
            .residualize_column_rows(&mut column, &slots, &projection)
            .expect("column");
        for (row, expected) in column.iter().enumerate() {
            let actual = panel[[row, 1 + panel_col]];
            let tol = 1e-12 * (1.0 + expected.abs());
            assert!(
                (actual - expected).abs() <= tol,
                "col {col_idx} row {row}: {actual} vs {expected}"
            );
        }
    }
}

/// A complete trait whose `xt` is one column short of the union is neither
/// union-indexed nor compact-indexed. Such a trait would otherwise skip in-place and then
/// index the column walk by union id.
#[test]
fn fit_complete_trait_rejects_projection_width_between_valid_and_union() {
    let n_union = 12usize;
    let p = 3usize;
    let genotype = make_synthetic_features(n_union, p, 17);
    let phenotype = Array1::from_shape_fn(n_union, |i| (i as f64) * 0.2 + 0.5);
    let valid = PhenotypeValidSamples::from_phenotype(&phenotype);
    assert_eq!(valid.n_valid, n_union);
    let mut projection = PrecomputedProjectionMatrix::identity(n_union);
    projection.residualize_enabled = true;
    projection.n_covariates = 1;
    projection.xt = Array2::ones((1, n_union - 1));
    projection.xtx_inv = Array2::ones((1, 1));
    let missingness = vec![croaring::Bitmap::new(); p];
    let err = LocoGenerator::fit_trait_on_live_block(
        &mut genotype.clone(),
        "complete",
        &phenotype,
        &projection,
        &valid,
        &missingness,
        None,
        &[0.1],
        "",
        false,
    )
    .expect_err("short union projection");
    let rendered = err.to_string();
    assert!(matches!(err, WgrError::InvalidInput(_)), "{rendered}");
    assert!(
        rendered.contains("projection width"),
        "expected width error, got {rendered}"
    );
}

/// A residualizing shared projection one column short of the union used
/// to reach `xt.dot` inside a Rayon worker and abort. The public entry
/// returns `InvalidInput` naming both widths.
#[test]
fn shared_corrected_rejects_short_projection_width() {
    let n_union = 12usize;
    let p = 3usize;
    let mut genotype = make_synthetic_features(n_union, p, 29);
    let phenotype = Array1::from_shape_fn(n_union, |i| (i as f64) * 0.2 + 0.5);
    let valid = PhenotypeValidSamples::from_phenotype(&phenotype);
    let folds = SharedCVFoldAssignment::new(n_union, 2).expect("folds");
    let meta = PhenotypeFoldMetadata::new(&valid, &folds);
    let mut projection = PrecomputedProjectionMatrix::identity(n_union);
    projection.residualize_enabled = true;
    projection.n_covariates = 1;
    projection.xt = Array2::ones((1, n_union - 1));
    projection.xtx_inv = Array2::ones((1, 1));
    assert_eq!(projection.xt.ncols(), n_union - 1);
    let err = LocoGenerator::compute_block_ridge_shared_corrected_static(
        &mut genotype,
        &projection,
        &[("pheno", &phenotype, &valid, &meta)],
        &[0.1],
        &folds,
        "",
        FoldGram::Select,
    )
    .expect_err("short shared projection");
    let rendered = err.to_string();
    assert!(matches!(err, WgrError::InvalidInput(_)), "{rendered}");
    assert!(
        rendered.contains(&(n_union - 1).to_string()) && rendered.contains(&n_union.to_string()),
        "expected both widths in {rendered}"
    );
}

fn compact_projection(
    valid: &PhenotypeValidSamples,
    seed: u64,
    config: &crate::preprocessing::WgrPreprocessingConfig,
) -> PrecomputedProjectionMatrix {
    let n_valid = valid.n_valid;
    let covariates = Array2::from_shape_fn((n_valid, 2), |(row, col)| {
        let sample = valid.valid_indices[row] as f64;
        if col == 0 {
            ((seed as f64) * 0.01 + sample * 0.17).sin()
        } else {
            sample * 0.03 - (seed as f64) * 0.05
        }
    });
    PrecomputedProjectionMatrix::new(&covariates, config).expect("compact projection")
}

fn fold_override_for(valid: &PhenotypeValidSamples, n_union: usize) -> PhenotypeFoldMetadata {
    let k_folds = 5usize.min(valid.n_valid);
    let sizes = super::fold_assignment::regenie_set_folds_static(
        valid.n_valid,
        k_folds,
        None,
        None,
        ValidationLevel::Lenient,
    )
    .expect("fold sizes");
    let mut offset = 0usize;
    let mut valid_per_fold = Vec::with_capacity(sizes.len());
    let mut sample_to_fold = vec![0u16; n_union];
    for (fold, size) in sizes.iter().copied().enumerate() {
        let end = offset + size;
        let mut rows = valid.valid_indices[offset..end].to_vec();
        rows.reverse();
        for &uid in &rows {
            sample_to_fold[uid] = fold as u16;
        }
        valid_per_fold.push(rows);
        offset = end;
    }
    PhenotypeFoldMetadata {
        missing_indices: (0..n_union)
            .filter(|index| !valid.valid_indices.contains(index))
            .collect(),
        n_missing: n_union - valid.n_valid,
        missing_per_fold: Vec::new(),
        valid_per_fold,
        valid_cv_sizes: sizes,
        direct_fold_grams: false,
        sample_to_fold,
    }
}

fn assert_phenotype_predictions_close(
    select: &[MultiPhenotypeBlockResult],
    tiled: &[MultiPhenotypeBlockResult],
    rel: f64,
) {
    assert_eq!(select.len(), tiled.len());
    for (left, right) in select.iter().zip(tiled.iter()) {
        assert_eq!(left.phenotype_id, right.phenotype_id);
        assert_eq!(left.n_valid_samples, right.n_valid_samples);
        assert_eq!(left.prediction_row_indices, right.prediction_row_indices);
        assert_eq!(left.predictions.shape(), right.predictions.shape());
        for (a, b) in left.predictions.iter().zip(right.predictions.iter()) {
            let tol = rel * (1.0 + a.abs());
            assert!(
                (a - b).abs() <= tol,
                "{} prediction {a} vs {b}",
                left.phenotype_id
            );
        }
    }
}

#[test]
fn compute_gram_matrices_tiled_matches_static() {
    let n = 50usize;
    let p = 7usize;
    let genotype = make_synthetic_features(n, p, 29);
    for cv_sizes in [vec![10usize, 15, 25], vec![10usize, 0, 15, 25]] {
        let (tiled, _) = super::gram::compute_gram_matrices_tiled(&genotype.view(), n, &cv_sizes)
            .expect("tiled grams");
        let (static_grams, _) =
            super::gram::compute_gram_matrices_static(&genotype.view(), n, &cv_sizes)
                .expect("static grams");
        assert_eq!(tiled.n_samples, static_grams.n_samples);
        assert_eq!(tiled.n_folds, static_grams.n_folds);
        assert_gram_close(&tiled.ggt, &static_grams.ggt);
        assert_eq!(tiled.g_folds.len(), static_grams.g_folds.len());
        for (actual, expected) in tiled.g_folds.iter().zip(static_grams.g_folds.iter()) {
            assert_gram_close(actual, expected);
        }
    }
}

#[test]
fn accumulate_symmetric_gram_rows_empty_and_oob() {
    let genotype = make_synthetic_features(50, 7, 13);
    let mut tile = Array2::<f64>::zeros((3, 7));
    let mut gram = Array2::<f64>::zeros((7, 7));
    super::gram::accumulate_symmetric_gram_rows(&genotype.view(), &[], &mut tile, &mut gram)
        .expect("empty indices");
    assert!(gram.iter().all(|&v| v == 0.0));

    let err = super::gram::accumulate_symmetric_gram_rows(
        &genotype.view(),
        &[0, 50],
        &mut tile,
        &mut gram,
    )
    .expect_err("out-of-range index");
    let msg = format!("{err}");
    assert!(msg.contains("50"), "expected index in error: {msg}");
    assert!(msg.contains("n=50"), "expected n in error: {msg}");
    assert!(gram.iter().all(|&v| v == 0.0));
}
