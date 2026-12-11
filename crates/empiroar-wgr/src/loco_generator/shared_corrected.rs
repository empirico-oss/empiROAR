//! Shared-gram block ridge with per-phenotype missing-sample correction.
//!
//! Inherent methods of `LocoGenerator`. The shared gram is computed once;
//! each phenotype subtracts its missing rows and solves on the corrected gram.

use super::types::{
    FoldGram, PhenotypeFoldMetadata, PhenotypeValidSamples, SharedCVFoldAssignment,
};
use super::{
    LocoGenerator, MultiPhenotypeBlockResult, PrecomputedCVMatrices, PrecomputedGramMatrices,
};
use crate::entities::WgrError;
use log::debug;
use ndarray::{s, Array1, Array2, Axis};

impl LocoGenerator {
    /// Multi-phenotype block ridge using a shared gram matrix with per-phenotype
    /// missing-sample corrections and WGR diagonal scaling.
    ///
    /// Computes the gram once on all N samples (shared DSYRK), then for each
    /// phenotype: subtracts missing-sample gram via inclusion-exclusion and
    /// rescales via WGR diagonal normalization so the gram diagonal equals
    /// `n_valid - K`.
    ///
    /// The genotype matrix is mutated in-place (projection applied) to avoid a
    /// large clone per block. The caller must not rely on the matrix contents
    /// after this call (the pool zeros it on reuse).
    ///
    /// Performance: the shared gram (DSYRK, O(N*p^2)) is computed once.
    /// Per-phenotype work is O(|M_p|*p^2 + n_valid*p) for missing-sample gram
    /// subtraction and G'Y accumulation, significantly cheaper than independent
    /// O(n_valid*p^2).
    ///
    /// Approximation error is O(miss_rate * n_covariates / N) from using the
    /// shared covariate projection instead of per-phenotype projection.
    ///
    /// Returns one `MultiPhenotypeBlockResult` per phenotype, in input order.
    ///
    /// `fold_assignment` provides union-level fold boundaries for slicing the
    /// shared gram into per-fold chunks (the `!direct_fold_grams` correction
    /// path). Per-phenotype fold membership for RHS accumulation comes from
    /// `PhenotypeFoldMetadata::sample_to_fold`, which is always consistent
    /// with the per-phenotype fold grams.
    pub fn compute_block_ridge_shared_corrected_static(
        block_genotype: &mut Array2<f64>,
        shared_projection: &crate::preprocessing::PrecomputedProjectionMatrix,
        phenotypes: &[(
            &str,
            &Array1<f64>,
            &PhenotypeValidSamples,
            &PhenotypeFoldMetadata,
        )],
        lambda_grid: &[f64],
        fold_assignment: &SharedCVFoldAssignment,
        block_label: &str,
        fold_gram: FoldGram,
    ) -> Result<Vec<MultiPhenotypeBlockResult>, WgrError> {
        Self::compute_block_ridge_shared_corrected(
            block_genotype,
            shared_projection,
            phenotypes,
            lambda_grid,
            fold_assignment,
            block_label,
            fold_gram,
            None,
        )
    }

    /// Shared-gram ridge.
    ///
    /// Called-monomorphic sites are excluded by Level 0 planning before the
    /// block cut. This fit does not drop columns again.
    pub(crate) fn compute_block_ridge_shared_corrected(
        block_genotype: &mut Array2<f64>,
        shared_projection: &crate::preprocessing::PrecomputedProjectionMatrix,
        phenotypes: &[(
            &str,
            &Array1<f64>,
            &PhenotypeValidSamples,
            &PhenotypeFoldMetadata,
        )],
        lambda_grid: &[f64],
        fold_assignment: &SharedCVFoldAssignment,
        block_label: &str,
        fold_gram: FoldGram,
        mut visitor: Option<
            &mut dyn FnMut(usize, MultiPhenotypeBlockResult) -> Result<(), WgrError>,
        >,
    ) -> Result<Vec<MultiPhenotypeBlockResult>, WgrError> {
        if phenotypes.is_empty() {
            return Ok(Vec::new());
        }

        let n_union = block_genotype.nrows();
        let n_snps = block_genotype.ncols();
        let n_lambdas = lambda_grid.len();

        if n_union == 0 || n_snps == 0 || n_lambdas == 0 {
            return Ok(phenotypes
                .iter()
                .map(|(id, _, _, _)| MultiPhenotypeBlockResult {
                    phenotype_id: id.to_string(),
                    predictions: Array2::zeros((0, n_lambdas)),
                    prediction_row_indices: Vec::new(),
                    n_union_samples: n_union,
                    n_valid_samples: 0,
                    phenotype_time_ms: 0,
                    gram_time_ms: 0,
                    preprocess_time_ms: 0,
                    shared_preprocess_time_ms: 0,
                    shared_gram_time_ms: 0,
                })
                .collect());
        }

        // =====================================================================
        // Shared computation (done once for the block, amortized across phenotypes)
        // =====================================================================

        let shared_preprocess_start = std::time::Instant::now();

        // Preprocess in-place: residualize + WGR-scale.
        // Mean imputation was already applied during bitmap-to-matrix conversion.
        let preprocessor = crate::preprocessing::WgrPreprocessor::new();
        preprocessor.preprocess_genotypes_column_panels(block_genotype, shared_projection)?;

        let shared_preprocess_time_ms = shared_preprocess_start.elapsed().as_millis();

        let n_folds = fold_assignment.n_folds;

        let all_direct = phenotypes.iter().all(|(_, _, _, fm)| fm.direct_fold_grams);

        // The tile is the per-trait missing-sample and predict gather. It is
        // not the shared-gram walk. `all_direct` uses `row_panel_dsyrk`, one
        // `dsyrk` per Rayon panel. The correction path is the parallel fold-sum
        // from `compute_gram_matrices_parallel` (`whole_block_shared_gram`).
        let tile_rows = match fold_gram {
            FoldGram::Select => 0,
            FoldGram::Tiled { tile_rows } => tile_rows.max(1).min(n_union.max(1)),
        };
        let mut gram_tile = if tile_rows == 0 {
            None
        } else {
            Some(Array2::<f64>::zeros((tile_rows, n_snps)))
        };

        // When all phenotypes use direct fold grams, compute only the full
        // gram (skip per-fold union gram matrices). Otherwise compute both.
        // `Select` keeps the slice-per-fold path. `Tiled` is the low-mem
        // schedule: `all_direct` uses `row_panel_dsyrk` on the live block;
        // the correction path sums fold grams from `compute_gram_matrices_parallel`
        // (`whole_block_shared_gram`). The tile is only the per-trait
        // missing-sample and predict gather.
        let (shared_gram, shared_gram_time_ms) = match fold_gram {
            FoldGram::Select => {
                if all_direct {
                    let gram_start = std::time::Instant::now();
                    let ggt = super::gram::symmetric_gram(&block_genotype.view());
                    let gram_time_ms = gram_start.elapsed().as_millis();
                    (
                        PrecomputedGramMatrices {
                            n_samples: n_union,
                            n_folds,
                            ggt,
                            g_folds: Vec::new(),
                        },
                        gram_time_ms,
                    )
                } else {
                    super::gram::compute_gram_matrices_static(
                        &block_genotype.view(),
                        n_union,
                        &fold_assignment.cv_sizes,
                    )?
                }
            }
            FoldGram::Tiled { .. } => {
                let gram_start = std::time::Instant::now();
                let (ggt, g_folds) = super::gram::whole_block_shared_gram(
                    &block_genotype.view(),
                    &fold_assignment.cv_sizes,
                    all_direct,
                )?;
                let gram_time_ms = gram_start.elapsed().as_millis();
                (
                    PrecomputedGramMatrices {
                        n_samples: n_union,
                        n_folds,
                        ggt,
                        g_folds,
                    },
                    gram_time_ms,
                )
            }
        };

        let n_covariates = shared_projection.n_covariates;

        // =====================================================================
        // Per-phenotype corrections (cheap: O(|M_p|*p^2) + O(n_valid*p))
        // =====================================================================

        let mut results = Vec::with_capacity(phenotypes.len());

        let phenotype_jobs: Vec<_> = phenotypes.iter().copied().collect();
        let compute_one = |&(id, phenotype, valid_samples, fold_meta): &(
            &str,
            &Array1<f64>,
            &PhenotypeValidSamples,
            &PhenotypeFoldMetadata,
        ),
                           mut gram_tile: Option<&mut Array2<f64>>|
         -> Result<MultiPhenotypeBlockResult, WgrError> {
            empiroar_core::cancel::check_cancelled()?;
            let pheno_start = std::time::Instant::now();

            let n_valid = valid_samples.n_valid;
            if n_valid == 0 {
                return Ok(MultiPhenotypeBlockResult {
                    phenotype_id: id.to_string(),
                    predictions: Array2::zeros((0, n_lambdas)),
                    prediction_row_indices: Vec::new(),
                    n_union_samples: n_union,
                    n_valid_samples: 0,
                    phenotype_time_ms: pheno_start.elapsed().as_millis(),
                    gram_time_ms: 0,
                    preprocess_time_ms: 0,
                    shared_preprocess_time_ms,
                    shared_gram_time_ms,
                });
            }

            let valid_indices = &valid_samples.valid_indices;
            let missing_indices = &fold_meta.missing_indices;
            let n_missing = fold_meta.n_missing;

            // -- 1. Subtract missing-sample gram from shared gram -----------------
            // For the correction path (!direct_fold_grams), compute per-fold
            // missing grams upfront. Their sum replaces a separate total-missing
            // DSYRK, and they are reused when correcting individual fold grams.
            let gram_correction_start = std::time::Instant::now();
            let mut fold_missing_grams: Vec<Option<Array2<f64>>> = Vec::new();
            if !fold_meta.direct_fold_grams && n_missing > 0 {
                fold_missing_grams.reserve(n_folds);
                for fold in 0..n_folds {
                    let m = &fold_meta.missing_per_fold[fold];
                    if m.is_empty() {
                        fold_missing_grams.push(None);
                        continue;
                    }
                    fold_missing_grams.push(Some(super::gram::fold_gram(
                        block_genotype,
                        m,
                        fold_gram,
                        gram_tile.as_deref_mut(),
                    )?));
                }
            }

            let mut corrected_ggt = shared_gram.ggt.clone();
            if n_missing > 0 {
                if !fold_missing_grams.is_empty() {
                    for g in fold_missing_grams.iter().flatten() {
                        corrected_ggt -= g;
                    }
                } else {
                    corrected_ggt -= &super::gram::fold_gram(
                        block_genotype,
                        missing_indices,
                        fold_gram,
                        gram_tile.as_deref_mut(),
                    )?;
                }
            }

            // -- 2. Scatter-accumulate G'Y per fold (RHS for ridge) ---------------
            let mut gty = Array1::zeros(n_snps);
            let mut gty_folds: Vec<Array1<f64>> = vec![Array1::zeros(n_snps); n_folds];
            let pheno_sample_fold = &fold_meta.sample_to_fold;

            for &union_idx in valid_indices {
                let y_val = phenotype[union_idx];
                if !y_val.is_finite() {
                    continue;
                }
                let x_row = block_genotype.row(union_idx);
                let fold_idx = pheno_sample_fold[union_idx] as usize;

                gty.scaled_add(y_val, &x_row);
                gty_folds[fold_idx].scaled_add(y_val, &x_row);
            }

            // -- 3. WGR scaling (diagonal rescale from corrected gram) ---------
            let n_eff_valid = (n_valid - n_covariates) as f64;
            let scale_factors: Array1<f64> = Array1::from_shape_fn(n_snps, |j| {
                let diag = corrected_ggt[[j, j]];
                if diag > 1e-12 {
                    (n_eff_valid / diag).sqrt()
                } else {
                    0.0
                }
            });
            let d_col = scale_factors.view().insert_axis(Axis(1));
            let d_row = scale_factors.view().insert_axis(Axis(0));
            let scale_outer = d_col.dot(&d_row);
            corrected_ggt *= &scale_outer;

            if log::log_enabled!(log::Level::Debug) {
                let gram_trace: f64 = (0..n_snps).map(|j| corrected_ggt[[j, j]]).sum();
                let expected_trace = n_eff_valid * n_snps as f64;
                debug!(
                    "   SharedCorrected [{}]: gram_trace={:.2}, expected={:.2}, ratio={:.4}, n_missing={}",
                    id,
                    gram_trace,
                    expected_trace,
                    gram_trace / expected_trace,
                    n_missing
                );
            }

            // -- 4. Per-fold gram computation ----------------------------------------
            // Select keeps every fold gram. Tiled builds one fold at a time in
            // the solve loop so parallel traits do not each hold five copies.
            let corrected_g_folds: Vec<Array2<f64>> = if matches!(fold_gram, FoldGram::Tiled { .. })
            {
                Vec::new()
            } else if fold_meta.direct_fold_grams {
                // Per-phenotype folds: compute fold grams directly from valid
                // samples (no shared fold grams needed).
                fold_meta
                    .valid_per_fold
                    .iter()
                    .map(|fold_indices| {
                        if fold_indices.is_empty() {
                            let mut g = Array2::zeros((n_snps, n_snps));
                            g *= &scale_outer;
                            return Ok::<_, WgrError>(g);
                        }
                        let mut g = super::gram::fold_gram(
                            block_genotype,
                            fold_indices,
                            fold_gram,
                            gram_tile.as_deref_mut(),
                        )?;
                        g *= &scale_outer;
                        Ok(g)
                    })
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                // Union folds: correct shared fold grams by subtracting
                // cached per-fold missing grams (computed in step 1).
                (0..n_folds)
                    .map(|fold| {
                        let mut fold_gram = shared_gram.g_folds[fold].clone();
                        if let Some(Some(g_m)) = fold_missing_grams.get(fold) {
                            fold_gram -= g_m;
                        }
                        fold_gram *= &scale_outer;
                        fold_gram
                    })
                    .collect()
            };

            let gram_time_ms = gram_correction_start.elapsed().as_millis();

            // -- 5. Apply WGR scaling to RHS ----------------------------------
            gty *= &scale_factors;
            for gty_fold in &mut gty_folds {
                *gty_fold *= &scale_factors;
            }

            // -- 6. Fold CV solve + prediction ------------------------------------
            // Select keeps the full gram for the precomputed fold subtraction.
            // Tiled assigns that gram into the workspace one fold at a time
            // and does not store a second copy in the CV matrices.
            let cv_matrices = PrecomputedCVMatrices {
                gram: PrecomputedGramMatrices {
                    n_samples: n_valid,
                    n_folds,
                    ggt: if matches!(fold_gram, FoldGram::Select) {
                        corrected_ggt.clone()
                    } else {
                        Array2::zeros((0, 0))
                    },
                    g_folds: corrected_g_folds,
                },
                gty,
                gty_folds,
            };

            let mut workspace = Self::create_ridge_workspace(n_snps, n_lambdas);
            workspace.lambda_sums.fill(0.0);
            workspace.lambda_sums_squared.fill(0.0);
            let mut predictions = Array2::zeros((n_valid, n_lambdas));
            let prediction_row_indices: Vec<u32> = fold_meta
                .valid_per_fold
                .iter()
                .flatten()
                .map(|&v| v as u32)
                .collect();
            let mut prediction_row_offset = 0usize;

            for fold in 0..n_folds {
                let fold_valid = &fold_meta.valid_per_fold[fold];
                if fold_valid.is_empty() {
                    continue;
                }

                match fold_gram {
                    FoldGram::Select => {
                        workspace.training_gram.assign(&cv_matrices.gram.ggt);
                        workspace.training_gram -= &cv_matrices.gram.g_folds[fold];
                    }
                    FoldGram::Tiled { .. } => {
                        workspace.training_gram.assign(&corrected_ggt);
                        if fold_meta.direct_fold_grams {
                            let mut g = super::gram::fold_gram(
                                block_genotype,
                                fold_valid,
                                fold_gram,
                                gram_tile.as_deref_mut(),
                            )?;
                            g *= &scale_outer;
                            workspace.training_gram -= &g;
                        } else {
                            let mut g = shared_gram.g_folds[fold].clone();
                            if let Some(Some(g_m)) = fold_missing_grams.get(fold) {
                                g -= g_m;
                            }
                            g *= &scale_outer;
                            workspace.training_gram -= &g;
                        }
                    }
                }

                workspace.training_rhs.assign(&cv_matrices.gty);
                workspace.training_rhs -= &cv_matrices.gty_folds[fold];

                Self::solve_ridge_cholesky_workspace(
                    &workspace.training_gram,
                    &workspace.training_rhs,
                    lambda_grid,
                    &mut workspace.regularized_gram,
                    &mut workspace.rhs_buffer,
                    &mut workspace.solutions,
                )?;

                // Vectorized scale: broadcast (p,1) * (p, n_lambdas) via SIMD-friendly element-wise multiply
                workspace.solutions *= &scale_factors.view().insert_axis(Axis(1));

                // Select copies the test fold. Tiled reuses the fold tile so a
                // parallel trait does not hold a second live block.
                let fold_predictions = super::gram::predict_fold(
                    block_genotype,
                    fold_valid,
                    &workspace.solutions,
                    fold_gram,
                    gram_tile.as_deref_mut(),
                )?;
                let fold_len = fold_valid.len();
                predictions
                    .slice_mut(s![
                        prediction_row_offset..prediction_row_offset + fold_len,
                        ..
                    ])
                    .assign(&fold_predictions);
                prediction_row_offset += fold_len;

                Self::accumulate_fold_statistics_vectorized(
                    &fold_predictions,
                    &mut workspace.lambda_sums,
                    &mut workspace.lambda_sums_squared,
                );
            }

            Self::log_l0_block_stats(
                id,
                block_label,
                &predictions,
                &workspace.lambda_sums,
                &workspace.lambda_sums_squared,
                n_valid,
                n_missing,
            );

            let n_eff = n_valid as f64;
            Self::standardize_predictions_vectorized(
                &mut predictions,
                &workspace.lambda_sums,
                &workspace.lambda_sums_squared,
                n_eff,
            )?;

            let pheno_time_ms = pheno_start.elapsed().as_millis();

            Ok(MultiPhenotypeBlockResult {
                phenotype_id: id.to_string(),
                predictions,
                prediction_row_indices,
                n_union_samples: n_union,
                n_valid_samples: n_valid,
                phenotype_time_ms: pheno_time_ms,
                gram_time_ms,
                preprocess_time_ms: 0,
                shared_preprocess_time_ms,
                shared_gram_time_ms,
            })
        };

        // Low-mem visits one trait, appends it, and drops it before the next
        // fit. The flag-off path still collects. Either way the shared gram
        // has already finished, so the trait loop does not run beside it.
        if visitor.is_some() {
            for (index, job) in phenotype_jobs.iter().enumerate() {
                let result = compute_one(job, gram_tile.as_mut())?;
                if let Some(visit) = visitor.as_mut() {
                    visit(index, result)?;
                }
            }
            return Ok(Vec::new());
        }
        for job in &phenotype_jobs {
            results.push(compute_one(job, gram_tile.as_mut())?);
        }

        Ok(results)
    }

    /// Fit each trait after the shared gram and hand the result to `visit`.
    ///
    /// `visit` sees one trait. The next trait starts after `visit` returns, so
    /// a spill writer can append and drop that matrix before the next fit.
    /// The shared gram still runs once, before the first trait.
    pub fn for_each_shared_corrected_phenotype<F>(
        block_genotype: &mut Array2<f64>,
        shared_projection: &crate::preprocessing::PrecomputedProjectionMatrix,
        phenotypes: &[(
            &str,
            &Array1<f64>,
            &PhenotypeValidSamples,
            &PhenotypeFoldMetadata,
        )],
        lambda_grid: &[f64],
        fold_assignment: &SharedCVFoldAssignment,
        block_label: &str,
        fold_gram: FoldGram,
        mut visit: F,
    ) -> Result<(), WgrError>
    where
        F: FnMut(usize, MultiPhenotypeBlockResult) -> Result<(), WgrError>,
    {
        Self::compute_block_ridge_shared_corrected(
            block_genotype,
            shared_projection,
            phenotypes,
            lambda_grid,
            fold_assignment,
            block_label,
            fold_gram,
            Some(&mut visit),
        )?;
        Ok(())
    }
}
