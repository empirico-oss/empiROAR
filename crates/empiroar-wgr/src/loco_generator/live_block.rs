//! Independent live-block fitting, imputation, and projection indexing.
//!
//! Owns the column walk that residualizes a trait without copying the full
//! genotype block. Shared-gram ridge and LOCO assembly stay in the parent.

use super::types::{PhenotypeFoldMetadata, PhenotypeValidSamples};
use super::{
    ColumnImputation, LocoGenerator, MultiPhenotypeBlockResult, PrecomputedCVMatrices,
    ProjectionIndex, RidgeComputationWorkspace,
};
use crate::entities::WgrError;
use ndarray::{Array1, Array2, Axis};

pub(super) fn fit_independent_select(
    raw_block_genotype: &ndarray::ArrayView2<f64>,
    phenotype: &Array1<f64>,
    projection: &crate::preprocessing::PrecomputedProjectionMatrix,
    valid_samples: &PhenotypeValidSamples,
    variant_missingness: &[croaring::Bitmap],
    work_order: &[usize],
    cv_sizes: &[usize],
    lambda_grid: &[f64],
    workspace: &mut RidgeComputationWorkspace,
    l0_log_ctx: Option<(&str, &str, usize)>,
    preprocessor: &crate::preprocessing::WgrPreprocessor,
) -> Result<(Array2<f64>, u128, u128), WgrError> {
    let valid_indices = &valid_samples.valid_indices;
    let n_valid = valid_samples.n_valid;
    let mut compact_genotype = raw_block_genotype.select(Axis(0), valid_indices);
    let mut missing_compact = Vec::<usize>::new();
    for (col_idx, missing_bm) in variant_missingness.iter().enumerate() {
        if missing_bm.is_empty() {
            continue;
        }
        missing_compact.clear();
        missing_compact.extend(missing_bm.iter().filter_map(|uid| {
            if valid_samples.valid_bitmap.contains(uid) {
                Some(valid_samples.union_to_compact[uid as usize])
            } else {
                None
            }
        }));
        if missing_compact.is_empty() || missing_compact.len() == n_valid {
            continue;
        }
        let col = compact_genotype.column(col_idx);
        let total_sum: f64 = col.sum();
        let missing_sum: f64 = missing_compact.iter().map(|&ci| col[ci]).sum();
        let n_non_missing = n_valid - missing_compact.len();
        let correct_mean = (total_sum - missing_sum) / n_non_missing as f64;
        let mut col_mut = compact_genotype.column_mut(col_idx);
        for &ci in &missing_compact {
            col_mut[ci] = correct_mean;
        }
    }
    let preprocess_start = std::time::Instant::now();
    preprocessor.preprocess_genotypes_with_precomputed_matrix(&mut compact_genotype, projection)?;
    let preprocess_time_ms = preprocess_start.elapsed().as_millis();
    let compact_phenotype = phenotype.select(Axis(0), valid_indices);
    let reorder: Vec<usize> = work_order
        .iter()
        .map(|&uid| valid_samples.union_to_compact[uid])
        .collect();
    let compact_genotype = compact_genotype.select(Axis(0), &reorder);
    let compact_phenotype = compact_phenotype.select(Axis(0), &reorder);
    let gram_start = std::time::Instant::now();
    let cv_matrices = super::gram::regenie_calc_cv_matrices_static(
        &compact_genotype.view(),
        &compact_phenotype,
        cv_sizes,
    )?;
    let gram_time_ms = gram_start.elapsed().as_millis();
    let predictions = LocoGenerator::compute_block_ridge_with_workspace(
        &compact_genotype.view(),
        &compact_phenotype,
        lambda_grid,
        &cv_matrices,
        cv_sizes,
        workspace,
        l0_log_ctx,
    )?;
    Ok((predictions, preprocess_time_ms, gram_time_ms))
}

/// Fit one Independent trait on the caller's live block.
///
/// A complete trait whose projection covers every union row is residualized
/// in place, which mutates the block. The runner's compact covariate
/// projection does not cover those rows, so that trait walks columns
/// without writing them back. After an in-place residualize, the caller
/// zeros the block and re-densifies before the next Independent trait.
/// `dosages_imputed` is true when densify already wrote the non-missing
/// mean into every missing slot. The complete in-place path then skips
/// the strided re-impute. A fixture that left a sentinel passes false.
pub(super) fn fit_trait_on_live_block(
    live_block: &mut Array2<f64>,
    phenotype_id: &str,
    phenotype: &Array1<f64>,
    projection: &crate::preprocessing::PrecomputedProjectionMatrix,
    valid_samples: &PhenotypeValidSamples,
    variant_missingness: &[croaring::Bitmap],
    fold_override: Option<&PhenotypeFoldMetadata>,
    lambda_grid: &[f64],
    block_label: &str,
    dosages_imputed: bool,
) -> Result<MultiPhenotypeBlockResult, WgrError> {
    let n_union = live_block.nrows();
    let n_snps = live_block.ncols();
    let n_valid = valid_samples.n_valid;
    let n_lambdas = lambda_grid.len();
    let pheno_start = std::time::Instant::now();
    if n_valid == 0 || n_union == 0 || n_snps == 0 || n_lambdas == 0 {
        return Ok(MultiPhenotypeBlockResult {
            phenotype_id: phenotype_id.to_string(),
            predictions: Array2::zeros((0, n_lambdas)),
            prediction_row_indices: Vec::new(),
            n_union_samples: n_union,
            n_valid_samples: 0,
            phenotype_time_ms: pheno_start.elapsed().as_millis(),
            gram_time_ms: 0,
            preprocess_time_ms: 0,
            shared_preprocess_time_ms: 0,
            shared_gram_time_ms: 0,
        });
    }
    let (cv_sizes, back_to_union) = match fold_override {
        Some(meta) => {
            let back: Vec<u32> = meta
                .valid_per_fold
                .iter()
                .flatten()
                .map(|&uid| uid as u32)
                .collect();
            (meta.valid_cv_sizes.clone(), back)
        }
        None => {
            let (cv_sizes, back, _) = super::fold_assignment::independent_level0_folds(
                n_valid,
                &valid_samples.valid_indices,
            )?;
            (cv_sizes, back)
        }
    };
    let complete = n_valid == n_union;
    // Same width rule as the column walk. A short or oversized `xt` is
    // `InvalidInput` here, not an ndarray panic on the residualize dot.
    let projection_index = projection_index_for_width(
        projection.xt.ncols(),
        n_union,
        n_valid,
        projection.residualize_enabled,
    )?;
    let mut workspace = LocoGenerator::create_ridge_workspace(n_snps, n_lambdas);
    let l0_log_ctx = if block_label.is_empty() {
        None
    } else {
        Some((phenotype_id, block_label, n_union.saturating_sub(n_valid)))
    };
    let preprocessor = crate::preprocessing::WgrPreprocessor::new();
    let (predictions, preprocess_time_ms, gram_time_ms) =
        if complete && fold_override.is_none() && projection_index.allows_inplace() {
            fit_independent_inplace(
                live_block,
                phenotype,
                projection,
                variant_missingness,
                &cv_sizes,
                lambda_grid,
                &mut workspace,
                l0_log_ctx,
                &preprocessor,
                dosages_imputed,
            )?
        } else {
            fit_independent_on_live_block(
                &live_block.view(),
                phenotype,
                projection,
                valid_samples,
                variant_missingness,
                &back_to_union
                    .iter()
                    .map(|&uid| uid as usize)
                    .collect::<Vec<_>>(),
                &cv_sizes,
                lambda_grid,
                &mut workspace,
                l0_log_ctx,
                &preprocessor,
            )?
        };
    Ok(MultiPhenotypeBlockResult {
        phenotype_id: phenotype_id.to_string(),
        predictions,
        prediction_row_indices: back_to_union,
        n_union_samples: n_union,
        n_valid_samples: n_valid,
        phenotype_time_ms: pheno_start.elapsed().as_millis(),
        gram_time_ms,
        preprocess_time_ms,
        shared_preprocess_time_ms: 0,
        shared_gram_time_ms: 0,
    })
}

pub(super) fn fit_independent_inplace(
    live_block: &mut Array2<f64>,
    phenotype: &Array1<f64>,
    projection: &crate::preprocessing::PrecomputedProjectionMatrix,
    variant_missingness: &[croaring::Bitmap],
    cv_sizes: &[usize],
    lambda_grid: &[f64],
    workspace: &mut RidgeComputationWorkspace,
    l0_log_ctx: Option<(&str, &str, usize)>,
    preprocessor: &crate::preprocessing::WgrPreprocessor,
    dosages_imputed: bool,
) -> Result<(Array2<f64>, u128, u128), WgrError> {
    let n = live_block.nrows();
    // Densify already wrote the column mean when `dosages_imputed` is
    // set. Re-imputing that column is a strided no-op, so it is skipped.
    let preprocess_start = std::time::Instant::now();
    if !dosages_imputed {
        impute_missing_dosages(live_block, variant_missingness);
    }
    preprocessor.preprocess_genotypes_column_panels(live_block, projection)?;
    let preprocess_time_ms = preprocess_start.elapsed().as_millis();
    // Same fold-gram helper as SharedCorrected. Folds partition the live
    // block, so the full gram is their sum. Each fold still needs its own
    // gram for the held-out ridge.
    let (grams, gram_time_ms) =
        super::gram::compute_gram_matrices_parallel(&live_block.view(), n, cv_sizes)?;
    let (gty, gty_folds) =
        super::gram::compute_rhs_vectors_static(&live_block.view(), phenotype, cv_sizes);
    let cv_matrices = PrecomputedCVMatrices {
        gram: grams,
        gty,
        gty_folds,
    };
    let predictions = LocoGenerator::compute_block_ridge_with_workspace(
        &live_block.view(),
        phenotype,
        lambda_grid,
        &cv_matrices,
        cv_sizes,
        workspace,
        l0_log_ctx,
    )?;
    Ok((predictions, preprocess_time_ms, gram_time_ms))
}

/// Replace missing dosages with the non-missing column mean.
///
/// A column with no missing rows, or with every row missing, is left as
/// densify wrote it.
pub(super) fn impute_missing_dosages(
    live_block: &mut Array2<f64>,
    variant_missingness: &[croaring::Bitmap],
) {
    let n = live_block.nrows();
    let p = live_block.ncols();
    for col_idx in 0..p {
        let Some(bitmap) = variant_missingness.get(col_idx) else {
            continue;
        };
        if bitmap.is_empty() || bitmap.cardinality() as usize == n {
            continue;
        }
        let mut col = live_block.column_mut(col_idx);
        let total_sum: f64 = col.sum();
        let missing_sum: f64 = bitmap.iter().map(|uid| col[uid as usize]).sum();
        let n_non_missing = n - bitmap.cardinality() as usize;
        let mean = (total_sum - missing_sum) / n_non_missing as f64;
        for uid in bitmap.iter() {
            col[uid as usize] = mean;
        }
    }
}

/// Low-mem Independent path for a trait that cannot residualize the live
/// block. Gathers each column panel once into an `n_valid × p` matrix,
/// residualizes that panel, then uses the same fold-gram helper as
/// SharedCorrected. The live block is not written.
pub(super) fn fit_independent_on_live_block(
    live_block: &ndarray::ArrayView2<f64>,
    phenotype: &Array1<f64>,
    projection: &crate::preprocessing::PrecomputedProjectionMatrix,
    valid_samples: &PhenotypeValidSamples,
    variant_missingness: &[croaring::Bitmap],
    work_order: &[usize],
    cv_sizes: &[usize],
    lambda_grid: &[f64],
    workspace: &mut RidgeComputationWorkspace,
    l0_log_ctx: Option<(&str, &str, usize)>,
    preprocessor: &crate::preprocessing::WgrPreprocessor,
) -> Result<(Array2<f64>, u128, u128), WgrError> {
    let n_union = live_block.nrows();
    let n_snps = live_block.ncols();
    let n_valid = work_order.len();
    let mut compact_phenotype = Array1::<f64>::zeros(n_valid);
    for (slot, &uid) in work_order.iter().enumerate() {
        compact_phenotype[slot] = phenotype[uid];
    }
    let position_of = union_position(n_union, work_order);
    let projection_slots = projection_slots_for_work_order(
        work_order,
        valid_samples,
        projection.xt.ncols(),
        projection.residualize_enabled,
    )?;
    // Full-column means and missing slots. A later tile chunk must not
    // recompute the mean from only the rows it holds.
    let imputation =
        precompute_column_imputation(live_block, work_order, &position_of, variant_missingness);

    // Gather each column panel once, residualize it, and keep the compact
    // matrix. The old tile fill re-residualized every column for each
    // 512-row chunk. The compact matrix is n_valid × p, which is the
    // select path's copy and is smaller than the live union block.
    let mut compact = Array2::<f64>::zeros((n_valid, n_snps));
    let preprocess_start = std::time::Instant::now();
    residualize_column_panels(
        live_block,
        work_order,
        &imputation,
        &projection_slots,
        projection,
        preprocessor,
        &mut compact,
    )?;
    let preprocess_time_ms = preprocess_start.elapsed().as_millis();
    let gram_start = std::time::Instant::now();
    let (grams, _) =
        super::gram::compute_gram_matrices_parallel(&compact.view(), n_valid, cv_sizes)?;
    let (gty, gty_folds) =
        super::gram::compute_rhs_vectors_static(&compact.view(), &compact_phenotype, cv_sizes);
    let cv_matrices = PrecomputedCVMatrices {
        gram: grams,
        gty,
        gty_folds,
    };
    let gram_time_ms = gram_start.elapsed().as_millis();
    let predictions = LocoGenerator::compute_block_ridge_with_workspace(
        &compact.view(),
        &compact_phenotype,
        lambda_grid,
        &cv_matrices,
        cv_sizes,
        workspace,
        l0_log_ctx,
    )?;
    Ok((predictions, preprocess_time_ms, gram_time_ms))
}

/// Per-column imputation for the live-block walk.
///
/// `means[col]` is the dosage mean over non-missing `work_order` rows.
/// `missing_slots[col]` is those rows, sorted. An empty list, or a list
/// that covers every valid row, means the column loop skips imputation.
pub(super) fn precompute_column_imputation(
    live_block: &ndarray::ArrayView2<f64>,
    work_order: &[usize],
    position_of: &[Option<usize>],
    variant_missingness: &[croaring::Bitmap],
) -> ColumnImputation {
    let n_snps = live_block.ncols();
    let n_valid = work_order.len();
    let mut means = vec![0.0f64; n_snps];
    let mut missing_slots = Vec::with_capacity(n_snps);
    for col_idx in 0..n_snps {
        let Some(bitmap) = variant_missingness
            .get(col_idx)
            .filter(|bitmap| !bitmap.is_empty())
        else {
            missing_slots.push(Vec::new());
            continue;
        };
        let mut slots = Vec::new();
        for uid in bitmap.iter() {
            if let Some(slot) = position_of.get(uid as usize).and_then(|slot| *slot) {
                slots.push(slot);
            }
        }
        slots.sort_unstable();
        slots.dedup();
        if slots.is_empty() || slots.len() >= n_valid {
            missing_slots.push(Vec::new());
            continue;
        }
        let mut total_sum = 0.0f64;
        for &uid in work_order {
            total_sum += live_block[[uid, col_idx]];
        }
        let missing_sum: f64 = slots
            .iter()
            .map(|&slot| live_block[[work_order[slot], col_idx]])
            .sum();
        means[col_idx] = (total_sum - missing_sum) / (n_valid - slots.len()) as f64;
        missing_slots.push(slots);
    }
    ColumnImputation {
        means,
        missing_slots,
    }
}

/// Gather and residualize every column into `dest` on the caller's Rayon pool.
///
/// One panel per thread. A panel gathers its columns, residualizes them,
/// and writes only its range of `dest`. One thread, or one column, walks
/// the columns in order. `dest` is `work_order.len()` by `live_block` columns.
pub(super) fn residualize_column_panels(
    live_block: &ndarray::ArrayView2<f64>,
    work_order: &[usize],
    imputation: &ColumnImputation,
    projection_slots: &[usize],
    projection: &crate::preprocessing::PrecomputedProjectionMatrix,
    preprocessor: &crate::preprocessing::WgrPreprocessor,
    dest: &mut Array2<f64>,
) -> Result<(), WgrError> {
    use rayon::prelude::*;

    let n_snps = live_block.ncols();
    if dest.nrows() != work_order.len() || dest.ncols() != n_snps {
        return Err(WgrError::InvalidInput(format!(
            "residualize destination is {}x{}, need {}x{n_snps}",
            dest.nrows(),
            dest.ncols(),
            work_order.len()
        )));
    }
    let threads = rayon::current_num_threads().max(1);
    if threads == 1 || n_snps < 2 {
        return residualize_column_panel(
            live_block,
            work_order,
            0..n_snps,
            imputation,
            projection_slots,
            projection,
            preprocessor,
            dest,
            0,
        );
    }
    let width = n_snps.div_ceil(threads).max(1);
    let mut panels: Vec<_> = dest.axis_chunks_iter_mut(Axis(1), width).collect();
    let results: Vec<Result<(), WgrError>> = panels
        .par_iter_mut()
        .enumerate()
        .map(|(index, panel)| {
            let start = index * width;
            let end = start + panel.ncols();
            residualize_column_panel(
                live_block,
                work_order,
                start..end,
                imputation,
                projection_slots,
                projection,
                preprocessor,
                panel,
                0,
            )
        })
        .collect();
    for result in results {
        result?;
    }
    Ok(())
}

/// Gather, impute, and residualize `columns` into `dest` starting at
/// `dest_col`.
///
/// Each column is read from the live block once. The written columns match
/// `residualize_column_rows` on that gathered column. `dest` is
/// `n_valid` rows and at least `dest_col + columns.len()` columns.
pub(super) fn residualize_column_panel<S>(
    live_block: &ndarray::ArrayView2<f64>,
    work_order: &[usize],
    columns: std::ops::Range<usize>,
    imputation: &ColumnImputation,
    projection_slots: &[usize],
    projection: &crate::preprocessing::PrecomputedProjectionMatrix,
    preprocessor: &crate::preprocessing::WgrPreprocessor,
    dest: &mut ndarray::ArrayBase<S, ndarray::Ix2>,
    dest_col: usize,
) -> Result<(), WgrError>
where
    S: ndarray::DataMut<Elem = f64>,
{
    let width = columns.end - columns.start;
    if dest.nrows() != work_order.len() || dest_col + width > dest.ncols() {
        return Err(WgrError::InvalidInput(format!(
            "column panel destination is {}x{}, need rows {} and columns through {}",
            dest.nrows(),
            dest.ncols(),
            work_order.len(),
            dest_col + width
        )));
    }
    let mut owned = vec![0.0f64; work_order.len()];
    for (offset, col_idx) in columns.enumerate() {
        for (row, &uid) in work_order.iter().enumerate() {
            owned[row] = live_block[[uid, col_idx]];
        }
        let missing = imputation
            .missing_slots
            .get(col_idx)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if !missing.is_empty() {
            let mean = imputation.means[col_idx];
            for &missing_slot in missing {
                owned[missing_slot] = mean;
            }
        }
        preprocessor.residualize_column_rows(&mut owned, projection_slots, projection)?;
        let dest_index = dest_col + offset;
        for (row, value) in owned.iter().enumerate() {
            dest[[row, dest_index]] = *value;
        }
    }
    Ok(())
}

/// How `projection.xt` columns line up with live-block rows.
///
/// Width 0 is no residualize indexing. Width `>= n_union` is union-indexed
/// and may residualize the live block in place. Width `== n_valid` is the
/// runner's compact covariate projection and stays on the column walk.
/// Any other width is `InvalidInput`: it is neither layout, and a short
/// inner dimension would panic inside the residualize dot.
pub(super) fn projection_index_for_width(
    projection_width: usize,
    n_union: usize,
    n_valid: usize,
    residualize_enabled: bool,
) -> Result<ProjectionIndex, WgrError> {
    if projection_width == 0 {
        return Ok(ProjectionIndex::None);
    }
    if !residualize_enabled {
        return Ok(ProjectionIndex::None);
    }
    if projection_width >= n_union {
        return Ok(ProjectionIndex::Union);
    }
    if projection_width == n_valid {
        return Ok(ProjectionIndex::Compact);
    }
    Err(WgrError::InvalidInput(format!(
        "projection width {projection_width} matches neither n_valid {n_valid} nor n_union {n_union}"
    )))
}

/// Columns of `projection.xt` for `work_order`.
///
/// Independent projections are built on compact covariates, so `xt` is
/// K×n_valid in `valid_indices` order. A fold override still stores union
/// ids in `work_order`. A projection whose width covers the union is
/// indexed by the id itself. Width is decided only by
/// `projection_index_for_width`.
pub(super) fn projection_slots_for_work_order(
    work_order: &[usize],
    valid_samples: &PhenotypeValidSamples,
    projection_width: usize,
    residualize_enabled: bool,
) -> Result<Vec<usize>, WgrError> {
    let n_union = valid_samples.union_to_compact.len();
    match projection_index_for_width(
        projection_width,
        n_union,
        valid_samples.n_valid,
        residualize_enabled,
    )? {
        // Width 0 has no residualize columns. Zeros keep the slot vector
        // the same length as the column; residualize ignores them.
        ProjectionIndex::None => Ok(vec![0; work_order.len()]),
        ProjectionIndex::Union => Ok(work_order.to_vec()),
        ProjectionIndex::Compact => Ok(work_order
            .iter()
            .map(|&uid| valid_samples.union_to_compact[uid])
            .collect()),
    }
}

pub(super) fn union_position(n_union: usize, work_order: &[usize]) -> Vec<Option<usize>> {
    let mut position = vec![None; n_union];
    for (slot, &uid) in work_order.iter().enumerate() {
        if uid < n_union {
            position[uid] = Some(slot);
        }
    }
    position
}
