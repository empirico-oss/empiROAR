//! Symmetric gram products and per-fold gram assembly.
//!
//! DSYRK, tiled row accumulation, and the fold partition that sums to G'G.
//! Ridge solves and live-block imputation stay in the parent module.

use super::types::FoldGram;
use super::{LocoGenerator, PrecomputedCVMatrices, PrecomputedGramMatrices};
use crate::entities::WgrError;
use ndarray::{s, Array1, Array2, Axis};

/// Compute the symmetric product G^T * G using BLAS DSYRK (symmetric rank-k update).
/// DSYRK computes only one triangle, roughly halving FLOPS compared to full DGEMM.
///
/// `genotype` must be a contiguous, standard-layout (row-major) matrix of shape (n, p).
/// Returns a symmetric (p x p) matrix.
pub(super) fn symmetric_gram(genotype: &ndarray::ArrayView2<f64>) -> Array2<f64> {
    let n = genotype.nrows() as i32; // number of samples in this fold
    let p = genotype.ncols() as i32; // number of SNPs

    if n == 0 || p == 0 {
        return Array2::zeros((p as usize, p as usize));
    }

    // Fall back to DGEMM (.t().dot()) if the view is not contiguous.
    if !genotype.is_standard_layout() {
        return genotype.t().dot(genotype);
    }

    extern "C" {
        // FORTRAN BLAS: dsyrk_(uplo, trans, n, k, alpha, a, lda, beta, c, ldc)
        fn dsyrk_(
            uplo: *const u8,
            trans: *const u8,
            n: *const i32,
            k: *const i32,
            alpha: *const f64,
            a: *const f64,
            lda: *const i32,
            beta: *const f64,
            c: *mut f64,
            ldc: *const i32,
        );
    }

    let mut gram = Array2::<f64>::zeros((p as usize, p as usize));
    let alpha = 1.0f64;
    let beta = 0.0f64;

    // ndarray stores row-major. FORTRAN sees this as a column-major (p x n) matrix.
    // We want G^T * G (ndarray) = A * A^T (FORTRAN) where A is the FORTRAN view (p x n).
    // dsyrk_ with trans='N': C = alpha * A * A^T + beta * C, A is (n_out x k_inner).
    // Here n_out = p, k_inner = n, lda = p (stride between FORTRAN rows = ndarray cols).
    //
    // uplo='L' in FORTRAN fills positions with i >= j (FORTRAN lower triangle).
    // Since ndarray interprets the same memory as the FORTRAN transpose, FORTRAN
    // lower triangle = ndarray upper triangle. We then mirror upper -> lower.
    let uplo = b'L';
    let trans = b'N';

    unsafe {
        dsyrk_(
            &uplo,
            &trans,
            &p, // n (order of C)
            &n, // k (inner dimension)
            &alpha,
            genotype.as_ptr(),
            &p, // lda (leading dimension of A in FORTRAN = ncols in row-major)
            &beta,
            gram.as_mut_ptr(),
            &p, // ldc
        );
    }

    // Mirror upper triangle to lower triangle (O(p^2), negligible vs O(n*p^2) for DSYRK).
    let pu = p as usize;
    for i in 0..pu {
        for j in (i + 1)..pu {
            gram[[j, i]] = gram[[i, j]];
        }
    }

    gram
}

/// Accumulate G^T G for an arbitrary row subset into `gram`, using one reused
/// tile. `indices` are row positions into `genotype` (shape n x p, standard layout).
/// `tile` is row-major, shape (tile_rows, p), and is the only genotype-sized
/// allocation the caller holds. The function does not allocate another (fold_len x p) matrix.
///
/// Numerically matches `symmetric_gram` on `genotype.select(Axis(0), indices)`.
pub(super) fn accumulate_symmetric_gram_rows(
    genotype: &ndarray::ArrayView2<f64>,
    indices: &[usize],
    tile: &mut ndarray::Array2<f64>,
    gram: &mut ndarray::Array2<f64>,
) -> Result<(), WgrError> {
    let n = genotype.nrows();
    let p = genotype.ncols();
    if !genotype.is_standard_layout() {
        return Err(WgrError::InvalidInput(
            "accumulate_symmetric_gram_rows requires a standard-layout genotype".to_string(),
        ));
    }
    if gram.nrows() != p || gram.ncols() != p {
        return Err(WgrError::InvalidInput(format!(
            "gram shape ({}, {}) does not match p={p}",
            gram.nrows(),
            gram.ncols()
        )));
    }
    if tile.ncols() != p || tile.nrows() < 1 {
        return Err(WgrError::InvalidInput(format!(
            "tile shape ({}, {}) must be (tile_rows >= 1, p={p})",
            tile.nrows(),
            tile.ncols()
        )));
    }
    if indices.is_empty() || p == 0 {
        return Ok(());
    }
    for &idx in indices {
        if idx >= n {
            return Err(WgrError::InvalidInput(format!(
                "row index {idx} is out of range for n={n}"
            )));
        }
    }
    if !tile.is_standard_layout() || !gram.is_standard_layout() {
        return Err(WgrError::InvalidInput(
            "accumulate_symmetric_gram_rows requires standard-layout tile and gram".to_string(),
        ));
    }

    let tile_rows = tile.nrows();
    let mut offset = 0usize;
    while offset < indices.len() {
        let chunk_len = (indices.len() - offset).min(tile_rows);
        let chunk = &indices[offset..offset + chunk_len];
        {
            let mut tile_used = tile.slice_mut(s![..chunk_len, ..]);
            for (row_i, &src) in chunk.iter().enumerate() {
                tile_used.row_mut(row_i).assign(&genotype.row(src));
            }
        }
        dsyrk_lower_into(tile, chunk_len, gram)?;
        // dsyrk uplo='L' writes only the ndarray upper triangle. beta=1 reads all
        // of C, so mirror before the next chunk.
        mirror_upper_to_lower(gram);
        offset += chunk_len;
    }
    Ok(())
}

/// G^T G for `indices`, allocating one tile of `tile_rows` and one p x p gram.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn symmetric_gram_rows(
    genotype: &ndarray::ArrayView2<f64>,
    indices: &[usize],
    tile_rows: usize,
) -> Result<ndarray::Array2<f64>, WgrError> {
    if tile_rows == 0 {
        return Err(WgrError::InvalidInput("tile_rows must be >= 1".to_string()));
    }
    let p = genotype.ncols();
    let mut tile = Array2::<f64>::zeros((tile_rows, p));
    let mut gram = Array2::<f64>::zeros((p, p));
    accumulate_symmetric_gram_rows(genotype, indices, &mut tile, &mut gram)?;
    Ok(gram)
}

/// DSYRK of the first `used_rows` of a standard-layout row-major tile into `gram`
/// (beta = 1, uplo = 'L'). Writes only the ndarray upper triangle.
pub(super) fn dsyrk_lower_into(
    tile: &Array2<f64>,
    used_rows: usize,
    gram: &mut Array2<f64>,
) -> Result<(), WgrError> {
    if used_rows == 0 {
        return Ok(());
    }
    let p = tile.ncols();
    if used_rows > tile.nrows() || gram.nrows() != p || gram.ncols() != p {
        return Err(WgrError::InvalidInput(
            "dsyrk_lower_into: used rows or gram shape do not match the tile".to_string(),
        ));
    }

    extern "C" {
        // FORTRAN BLAS: dsyrk_(uplo, trans, n, k, alpha, a, lda, beta, c, ldc)
        fn dsyrk_(
            uplo: *const u8,
            trans: *const u8,
            n: *const i32,
            k: *const i32,
            alpha: *const f64,
            a: *const f64,
            lda: *const i32,
            beta: *const f64,
            c: *mut f64,
            ldc: *const i32,
        );
    }

    let n_i = used_rows as i32;
    let p_i = p as i32;
    let alpha = 1.0f64;
    let beta = 1.0f64;
    let uplo = b'L';
    let trans = b'N';
    // Same layout contract as symmetric_gram: row-major (used_rows x p) is
    // FORTRAN (p x used_rows). Leading dimension stays p, not used_rows.
    unsafe {
        dsyrk_(
            &uplo,
            &trans,
            &p_i,
            &n_i,
            &alpha,
            tile.as_ptr(),
            &p_i,
            &beta,
            gram.as_mut_ptr(),
            &p_i,
        );
    }
    Ok(())
}

pub(super) fn mirror_upper_to_lower(gram: &mut Array2<f64>) {
    let pu = gram.nrows();
    for i in 0..pu {
        for j in (i + 1)..pu {
            gram[[j, i]] = gram[[i, j]];
        }
    }
}

/// X_test * beta for one fold. `Select` copies the rows; `Tiled` reuses `tile`.
pub(super) fn predict_fold(
    genotype: &Array2<f64>,
    indices: &[usize],
    solutions: &Array2<f64>,
    fold_gram: FoldGram,
    tile: Option<&mut Array2<f64>>,
) -> Result<Array2<f64>, WgrError> {
    match fold_gram {
        FoldGram::Select => {
            let x_test = genotype.select(Axis(0), indices);
            Ok(x_test.dot(solutions))
        }
        FoldGram::Tiled { .. } => {
            let tile = tile.ok_or_else(|| {
                WgrError::InvalidInput("tiled fold prediction requires a reusable tile".to_string())
            })?;
            predict_fold_rows(&genotype.view(), indices, solutions, tile)
        }
    }
}

/// GEMM of an arbitrary row subset against `solutions`, reusing `tile`.
///
/// Numerically matches `genotype.select(indices).dot(solutions)`.
pub(super) fn predict_fold_rows(
    genotype: &ndarray::ArrayView2<f64>,
    indices: &[usize],
    solutions: &Array2<f64>,
    tile: &mut Array2<f64>,
) -> Result<Array2<f64>, WgrError> {
    let n = genotype.nrows();
    let p = genotype.ncols();
    let n_lambdas = solutions.ncols();
    if solutions.nrows() != p {
        return Err(WgrError::InvalidInput(format!(
            "solutions rows {} do not match p={p}",
            solutions.nrows()
        )));
    }
    if tile.ncols() != p || tile.nrows() < 1 {
        return Err(WgrError::InvalidInput(format!(
            "tile shape ({}, {}) must be (tile_rows >= 1, p={p})",
            tile.nrows(),
            tile.ncols()
        )));
    }
    if !genotype.is_standard_layout() || !tile.is_standard_layout() {
        return Err(WgrError::InvalidInput(
            "predict_fold_rows requires standard-layout genotype and tile".to_string(),
        ));
    }
    let mut predictions = Array2::<f64>::zeros((indices.len(), n_lambdas));
    if indices.is_empty() || p == 0 {
        return Ok(predictions);
    }
    let tile_rows = tile.nrows();
    let mut offset = 0usize;
    while offset < indices.len() {
        let chunk_len = (indices.len() - offset).min(tile_rows);
        let chunk = &indices[offset..offset + chunk_len];
        for (row_i, &src) in chunk.iter().enumerate() {
            if src >= n {
                return Err(WgrError::InvalidInput(format!(
                    "row index {src} is out of range for n={n}"
                )));
            }
            tile.row_mut(row_i).assign(&genotype.row(src));
        }
        let tile_used = tile.slice(s![..chunk_len, ..]);
        let product = tile_used.dot(solutions);
        predictions
            .slice_mut(s![offset..offset + chunk_len, ..])
            .assign(&product);
        offset += chunk_len;
    }
    Ok(predictions)
}

/// Fold gram for one index set. `Select` copies the rows; `Tiled` reuses `tile`.
pub(super) fn fold_gram(
    genotype: &Array2<f64>,
    indices: &[usize],
    fold_gram: FoldGram,
    tile: Option<&mut Array2<f64>>,
) -> Result<Array2<f64>, WgrError> {
    let p = genotype.ncols();
    if indices.is_empty() {
        return Ok(Array2::zeros((p, p)));
    }
    match fold_gram {
        FoldGram::Select => {
            let selected = genotype.select(Axis(0), indices);
            Ok(symmetric_gram(&selected.view()))
        }
        FoldGram::Tiled { .. } => {
            let tile = tile.ok_or_else(|| {
                WgrError::InvalidInput("tiled fold gram requires a reusable tile".to_string())
            })?;
            let mut gram = Array2::<f64>::zeros((p, p));
            accumulate_symmetric_gram_rows(&genotype.view(), indices, tile, &mut gram)?;
            Ok(gram)
        }
    }
}

/// Shared gram for the low-mem block.
///
/// The correction path is the fold partition: each contiguous fold is one
/// `dsyrk`, and the full gram is their sum. Those fold products run on the
/// caller's Rayon pool. A second product on the whole block would repeat
/// those FLOPs. `all_direct` skips the fold grams and uses one row-panel
/// product. The release link is sequential MKL, so the parallelism is the
/// pool, not BLAS threads. The trait loop does not run beside it.
pub(super) fn whole_block_shared_gram(
    block_genotype: &ndarray::ArrayView2<f64>,
    cv_sizes: &[usize],
    all_direct: bool,
) -> Result<(Array2<f64>, Vec<Array2<f64>>), WgrError> {
    if !block_genotype.is_standard_layout() {
        return Err(WgrError::InvalidInput(
            "whole_block_shared_gram requires a standard-layout block".to_string(),
        ));
    }
    let n_rows = block_genotype.nrows();
    if cv_sizes.iter().sum::<usize>() != n_rows {
        return Err(WgrError::InvalidInput(format!(
            "fold sizes {} do not cover the block's {n_rows} rows",
            cv_sizes.iter().sum::<usize>()
        )));
    }
    if all_direct {
        return Ok((row_panel_dsyrk(block_genotype), Vec::new()));
    }
    let (fold_grams, _) = compute_gram_matrices_parallel(block_genotype, n_rows, cv_sizes)?;
    Ok((fold_grams.ggt, fold_grams.g_folds))
}

/// Per-fold grams on the caller's Rayon pool.
///
/// Folds partition the block, so each fold `dsyrk` is independent and the
/// full gram is their sum. A large fold is split into row panels the same
/// way `row_panel_dsyrk` splits a whole block; those panels add back into
/// that fold's gram. The release link is sequential MKL, so this is the
/// correction-path parallelism. Numeric identity with the sequential fold
/// walk is `whole_block_shared_gram_matches_tiled_partition`.
pub(super) fn compute_gram_matrices_parallel(
    block_genotype: &ndarray::ArrayView2<f64>,
    n_samples: usize,
    cv_sizes: &[usize],
) -> Result<(PrecomputedGramMatrices, u128), WgrError> {
    use rayon::prelude::*;

    let gram_start = std::time::Instant::now();
    let n_snps = block_genotype.ncols();
    let n_folds = cv_sizes.len();
    let threads = rayon::current_num_threads().max(1);
    if threads == 1 || n_snps == 0 {
        return compute_gram_matrices_tiled(block_genotype, n_samples, cv_sizes);
    }

    let mut ranges = Vec::with_capacity(n_folds);
    let mut cum = 0usize;
    for &fold_size in cv_sizes {
        let start = cum;
        cum += fold_size;
        ranges.push((start, fold_size));
    }

    let panel_rows = (n_samples / threads).max(1);
    let jobs: Vec<(usize, usize, usize)> = ranges
        .iter()
        .enumerate()
        .flat_map(|(fold, &(start, fold_size))| {
            if fold_size == 0 {
                return vec![(fold, start, 0)];
            }
            let panel = if fold_size > panel_rows {
                panel_rows
            } else {
                fold_size
            };
            (0..fold_size)
                .step_by(panel)
                .map(|offset| (fold, start + offset, (fold_size - offset).min(panel)))
                .collect()
        })
        .collect();

    let partials: Vec<(usize, Array2<f64>)> = jobs
        .into_par_iter()
        .map(|(fold, start, len)| {
            let gram = if len == 0 {
                Array2::zeros((n_snps, n_snps))
            } else {
                symmetric_gram(&block_genotype.slice(s![start..start + len, ..]))
            };
            (fold, gram)
        })
        .collect();

    let mut g_folds = (0..n_folds)
        .map(|_| Array2::<f64>::zeros((n_snps, n_snps)))
        .collect::<Vec<_>>();
    for (fold, gram) in partials {
        g_folds[fold] += &gram;
    }
    let ggt = g_folds
        .iter()
        .fold(Array2::zeros((n_snps, n_snps)), |acc, fold_gram| {
            acc + fold_gram
        });
    let gram_time_ms = gram_start.elapsed().as_millis();
    Ok((
        PrecomputedGramMatrices {
            n_samples,
            n_folds,
            ggt,
            g_folds,
        },
        gram_time_ms,
    ))
}

/// G'G as a sum of row-panel products on the caller's Rayon pool.
///
/// Each panel is a contiguous row slice. `dsyrk` on that slice is that
/// panel's contribution to the full gram, so the panels add. A short
/// matrix is one `dsyrk`. The release link is sequential MKL, so the
/// parallelism is the panel count, not the BLAS thread count.
pub(super) fn row_panel_dsyrk(genotype: &ndarray::ArrayView2<f64>) -> Array2<f64> {
    use rayon::prelude::*;

    let n = genotype.nrows();
    let p = genotype.ncols();
    if n == 0 || p == 0 {
        return Array2::zeros((p, p));
    }
    let threads = rayon::current_num_threads().max(1);
    if threads == 1 || n < threads * 2 {
        return symmetric_gram(genotype);
    }
    let panel = n.div_ceil(threads).max(1);
    let partials: Vec<Array2<f64>> = (0..n)
        .step_by(panel)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|start| {
            let end = (start + panel).min(n);
            let rows = genotype.slice(s![start..end, ..]);
            // A row slice of a row-major matrix is standard layout, so
            // dsyrk sees the panel directly.
            symmetric_gram(&rows)
        })
        .collect();
    let gram = partials.into_iter().reduce(|mut acc, panel| {
        acc += &panel;
        acc
    });
    gram.unwrap_or_else(|| Array2::zeros((p, p)))
}

/// Per-fold grams. A contiguous fold slice uses `symmetric_gram` on that
/// slice. A non-contiguous index set gathers into `tile`.
///
/// Same partition identity as `compute_gram_matrices_static`: full G'G is the
/// sum of the fold grams.
pub(super) fn compute_gram_matrices_tiled(
    block_genotype: &ndarray::ArrayView2<f64>,
    n_samples: usize,
    cv_sizes: &[usize],
) -> Result<(PrecomputedGramMatrices, u128), WgrError> {
    let gram_start = std::time::Instant::now();
    let n_snps = block_genotype.ncols();
    let n_folds = cv_sizes.len();
    let mut g_folds = Vec::with_capacity(n_folds);
    let mut cum_size_folds = 0usize;
    for &fold_size in cv_sizes.iter() {
        if fold_size == 0 {
            g_folds.push(Array2::zeros((n_snps, n_snps)));
            continue;
        }
        let fold_start = cum_size_folds;
        let fold_end = fold_start + fold_size;
        let gram = if block_genotype.is_standard_layout() {
            symmetric_gram(&block_genotype.slice(s![fold_start..fold_end, ..]))
        } else {
            let indices: Vec<usize> = (fold_start..fold_end).collect();
            let mut tile = Array2::<f64>::zeros((fold_size.min(512).max(1), n_snps));
            let mut gram = Array2::<f64>::zeros((n_snps, n_snps));
            accumulate_symmetric_gram_rows(block_genotype, &indices, &mut tile, &mut gram)?;
            gram
        };
        g_folds.push(gram);
        cum_size_folds += fold_size;
    }
    let ggt = g_folds
        .iter()
        .fold(Array2::zeros((n_snps, n_snps)), |acc, fold_gram| {
            acc + fold_gram
        });
    let gram_time_ms = gram_start.elapsed().as_millis();
    Ok((
        PrecomputedGramMatrices {
            n_samples,
            n_folds,
            ggt,
            g_folds,
        },
        gram_time_ms,
    ))
}
/// Compute Gram matrices for cross-validated ridge regression: per-fold G'G and
/// total G'G (derived by summation). Returns the matrices and wall-clock time in ms.
///
/// The total G'G equals the sum of per-fold G'G matrices because the folds partition
/// all samples. Computing per-fold first and summing avoids redundant work.
///
/// Uses BLAS DSYRK for the symmetric G^T*G products, computing only one triangle
/// and halving FLOPS compared to the general DGEMM used by ndarray's .t().dot().
pub(super) fn compute_gram_matrices_static(
    block_genotype: &ndarray::ArrayView2<f64>,
    n_samples: usize,
    cv_sizes: &[usize],
) -> Result<(PrecomputedGramMatrices, u128), WgrError> {
    let gram_start = std::time::Instant::now();

    let n_snps = block_genotype.ncols();
    let n_folds = cv_sizes.len();

    // Compute per-fold G'G matrices using DSYRK. Since folds partition all rows,
    // the full G'G = sum(G_k'G_k) and needs no separate computation.
    let mut g_folds = Vec::with_capacity(n_folds);
    let mut cum_size_folds = 0;
    for &fold_size in cv_sizes.iter() {
        if fold_size == 0 {
            g_folds.push(Array2::zeros((n_snps, n_snps)));
            continue;
        }
        let fold_start = cum_size_folds;
        let fold_end = cum_size_folds + fold_size;
        let fold_genotype = block_genotype.slice(s![fold_start..fold_end, ..]);
        g_folds.push(symmetric_gram(&fold_genotype));
        cum_size_folds += fold_size;
    }

    // Derive full G'G by summing per-fold contributions (O(K * M^2), negligible).
    let ggt = g_folds
        .iter()
        .fold(Array2::zeros((n_snps, n_snps)), |acc, fold_gram| {
            acc + fold_gram
        });

    let gram_time_ms = gram_start.elapsed().as_millis();

    Ok((
        PrecomputedGramMatrices {
            n_samples,
            n_folds,
            ggt,
            g_folds,
        },
        gram_time_ms,
    ))
}

/// Compute phenotype-dependent RHS vectors: total G'y and per-fold G'y.
/// Cheap O(n^2) operation per phenotype.
pub(super) fn compute_rhs_vectors_static(
    block_genotype: &ndarray::ArrayView2<f64>,
    phenotype: &Array1<f64>,
    cv_sizes: &[usize],
) -> (Array1<f64>, Vec<Array1<f64>>) {
    let n_snps = block_genotype.ncols();
    let n_folds = cv_sizes.len();

    let chunk_config = LocoGenerator::detect_and_configure_memory_chunking(n_snps, 1);
    let gty = if chunk_config.enable_chunking {
        LocoGenerator::compute_chunked_matrix_vector(
            block_genotype,
            phenotype,
            chunk_config.matrix_chunk_size,
        )
    } else {
        block_genotype.t().dot(phenotype)
    };

    let mut gty_folds = Vec::with_capacity(n_folds);
    let mut cum_size_folds = 0;
    for &fold_size in cv_sizes.iter() {
        if fold_size == 0 {
            gty_folds.push(Array1::zeros(n_snps));
            continue;
        }
        let fold_start = cum_size_folds;
        let fold_end = cum_size_folds + fold_size;
        let fold_phenotype = phenotype.slice(s![fold_start..fold_end]);
        let fold_genotype = block_genotype.slice(s![fold_start..fold_end, ..]);
        gty_folds.push(fold_genotype.t().dot(&fold_phenotype));
        cum_size_folds += fold_size;
    }

    (gty, gty_folds)
}

/// Compute full CV matrices for a single phenotype (backward-compatible wrapper).
pub(super) fn regenie_calc_cv_matrices_static(
    block_genotype: &ndarray::ArrayView2<f64>,
    phenotype: &Array1<f64>,
    cv_sizes: &[usize],
) -> Result<PrecomputedCVMatrices, WgrError> {
    let n_samples = phenotype.len();
    let (gram, _gram_time_ms) = compute_gram_matrices_static(block_genotype, n_samples, cv_sizes)?;
    let (gty, gty_folds) = compute_rhs_vectors_static(block_genotype, phenotype, cv_sizes);

    Ok(PrecomputedCVMatrices {
        gram,
        gty,
        gty_folds,
    })
}
