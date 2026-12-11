//! Level 1 cross-validation for tau selection and LOCO-by-subtraction.
//!
//! Three key optimizations over the naive approach:
//!
//! 1. **Gram-based QT CV**: Operates on pre-computed WᵀW and Wᵀy matrices.
//!    The caller can accumulate these from block predictions without
//!    materializing the full N×P feature matrix (implicit W).
//!
//! 2. **Shared eigendecomposition across tau**: One decomposition per CV fold
//!    is reused for all tau values via batched DGEMM.
//!
//! 3. **LOCO by subtraction**: Computes the full predictor η = Wα once,
//!    then obtains LOCO predictions as η_LOCO(c) = η − W_c α_c, reducing
//!    C × DGEMV(N, P−P_c) to C × DGEMV(N, P_c). For C=22 chromosomes
//!    this is ~11× less work than the column-masking approach.

use crate::entities::WgrError;
use crate::loco_generator::{
    TraitType, WGR_DEV_TOL, WGR_ETA_MAX, WGR_ETA_MIN, WGR_MAX_ITER_RIDGE, WGR_MAX_LINE_SEARCH_NULL,
    WGR_RIDGE_TOL, WGR_RIDGE_WEIGHT_EPS,
};
use log::{debug, warn};
use ndarray::{s, Array1, Array2, Axis};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// L1 CV value objects shared between QT and BT paths
// ---------------------------------------------------------------------------

/// Per-phenotype convergence diagnostics for BT Level 1 CV.
///
/// Records the (tau, fold) cells where IRLS failed to converge or step-halving
/// was exhausted, plus the total IRLS iteration count across the whole tau x
/// fold grid. Empty / zero for QT (closed-form eigendecomposition).
///
/// Allocations occur only on failure paths; the IRLS hot loop is untouched.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BtConvergence {
    /// (tau_idx, fold_idx) cells where Newton-Raphson hit the iteration cap.
    pub non_converged_cells: Vec<(usize, usize)>,
    /// (tau_idx, fold_idx) cells where step-halving exhausted its budget.
    pub step_halving_exhausted_cells: Vec<(usize, usize)>,
    /// Sum of IRLS iterations across all (tau, fold) cells.
    pub total_irls_iters: u64,
}

impl BtConvergence {
    /// True when no fold failed for any tau (the all-clear case).
    pub fn is_clean(&self) -> bool {
        self.non_converged_cells.is_empty() && self.step_halving_exhausted_cells.is_empty()
    }
}

/// Output of `select_tau_cv_qt` / `select_tau_cv_bt`.
///
/// Carries the chosen tau, per-tau CV scores, the fold-coefficient matrix for
/// the winning tau, the per-fold sample sizes, and BT convergence diagnostics
/// (default for QT).
#[derive(Debug, Clone)]
pub struct L1CvSelection {
    pub best_tau: f64,
    pub cv_scores: Vec<f64>,
    pub fold_coefficients: Array2<f64>,
    pub cv_sizes: Vec<usize>,
    pub convergence: BtConvergence,
}

// ---------------------------------------------------------------------------
// Diagnostic helpers (debug-only)
// ---------------------------------------------------------------------------

/// Map a tau value back to its h^2 grid coordinate for logging.
///
/// Inverse of the formula in `generate_tau_grid`. Trait type matters because
/// BT prepends a `3 / pi^2` factor while QT does not.
#[inline]
fn tau_to_h2(tau: f64, n_features: usize, trait_type: TraitType) -> f64 {
    if n_features == 0 {
        return f64::NAN;
    }
    let n = n_features as f64;
    let factor = match trait_type {
        TraitType::Binary => n * 3.0 / (std::f64::consts::PI * std::f64::consts::PI),
        TraitType::Quantitative => n,
    };
    if tau <= 0.0 {
        return 1.0;
    }
    factor / (factor + tau)
}

/// Format a `&[f64]` as `[v1,v2,...]` with bounded precision for log-friendly
/// structured output. Avoids allocating per-element strings via Display.
fn fmt_vec_f64(v: &[f64]) -> String {
    let mut s = String::with_capacity(v.len() * 12 + 2);
    s.push('[');
    for (i, &x) in v.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        if x.is_finite() {
            s.push_str(&format!("{:.6e}", x));
        } else {
            s.push_str(&format!("{}", x));
        }
    }
    s.push(']');
    s
}

fn fmt_vec_usize(v: &[usize]) -> String {
    let mut s = String::with_capacity(v.len() * 6 + 2);
    s.push('[');
    for (i, &x) in v.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&x.to_string());
    }
    s.push(']');
    s
}

/// Identify the runner-up CV-score and a flatness verdict.
///
/// `argmax_better` controls comparison direction:
///   * `true`  -> larger is better (BT log-likelihood)
///   * `false` -> smaller is better (QT MSE)
///
/// Returns `(best_idx, runner_idx, abs_gap, rel_gap, adjacent, flat_warn)`.
/// `flat_warn` triggers when the gap is small relative to |best_score| OR
/// when the runner-up is non-adjacent on the tau grid (a non-adjacent
/// near-tie is the production HF signature).
pub(crate) fn analyze_cv_flatness(
    cv_scores: &[f64],
    argmax_better: bool,
) -> (usize, usize, f64, f64, bool, bool) {
    let n = cv_scores.len();
    if n == 0 {
        return (0, 0, 0.0, 0.0, true, false);
    }

    let best_idx = if argmax_better {
        cv_scores
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0)
    } else {
        cv_scores
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0)
    };

    if n < 2 {
        return (best_idx, best_idx, 0.0, 0.0, true, false);
    }

    let runner_idx = (0..n)
        .filter(|&i| i != best_idx)
        .min_by(|&i, &j| {
            let di = (cv_scores[i] - cv_scores[best_idx]).abs();
            let dj = (cv_scores[j] - cv_scores[best_idx]).abs();
            di.partial_cmp(&dj).unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(0);

    let abs_gap = (cv_scores[best_idx] - cv_scores[runner_idx]).abs();
    let denom = cv_scores[best_idx].abs().max(1e-12);
    let rel_gap = abs_gap / denom;
    let adjacent = (best_idx as isize - runner_idx as isize).unsigned_abs() == 1;
    let flat_warn = !adjacent || rel_gap < 1e-3;

    (best_idx, runner_idx, abs_gap, rel_gap, adjacent, flat_warn)
}

// ---------------------------------------------------------------------------
// Tau grid
// ---------------------------------------------------------------------------

/// Fixed Level 1 ridge grid; it is not a CLI input.
///
/// `tau = n_features * (1 - h2) / h2` for `h2` in `{0.01, 0.25, 0.5, 0.75, 0.99}`.
/// Binary traits also scale by `3 / pi^2`, the inverse of the standard
/// logistic liability variance.
pub fn generate_tau_grid(n_features: usize, trait_type: TraitType) -> Vec<f64> {
    let h2_grid: [f64; 5] = [0.01, 0.25, 0.5, 0.75, 0.99];
    match trait_type {
        TraitType::Binary => {
            let factor = n_features as f64 * 3.0 / (std::f64::consts::PI * std::f64::consts::PI);
            h2_grid.iter().map(|&h2| factor * (1.0 - h2) / h2).collect()
        }
        TraitType::Quantitative => h2_grid
            .iter()
            .map(|&h2| n_features as f64 * (1.0 - h2) / h2)
            .collect(),
    }
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn clamped_sigmoid(eta: f64) -> f64 {
    let clamped = eta.clamp(WGR_ETA_MIN, WGR_ETA_MAX);
    1.0 / (1.0 + (-clamped).exp())
}

fn binomial_log_likelihood(
    phenotype: &ndarray::ArrayView1<f64>,
    offsets: &ndarray::ArrayView1<f64>,
    predictions: &ndarray::ArrayView1<f64>,
) -> f64 {
    ndarray::Zip::from(phenotype)
        .and(offsets)
        .and(predictions)
        .fold(0.0f64, |acc, &y, &offset, &pred| {
            let p = clamped_sigmoid(offset + pred);
            acc + y * p.ln() + (1.0 - y) * (1.0 - p).ln()
        })
}

/// Condition a symmetric Gram matrix for eigendecomposition:
/// enforce symmetry, check for NaN/Inf, add minimal diagonal regularization.
fn condition_gram_matrix(matrix: &mut Array2<f64>) -> Result<(), WgrError> {
    let n = matrix.nrows();
    if n != matrix.ncols() {
        return Err(WgrError::ComputationError(format!(
            "Matrix is not square: {}x{}",
            n,
            matrix.ncols()
        )));
    }
    for &val in matrix.iter() {
        if !val.is_finite() {
            return Err(WgrError::ComputationError(
                "Gram matrix contains NaN or Inf".to_string(),
            ));
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            let avg = (matrix[[i, j]] + matrix[[j, i]]) * 0.5;
            matrix[[i, j]] = avg;
            matrix[[j, i]] = avg;
        }
    }
    let trace: f64 = (0..n).map(|i| matrix[[i, i]]).sum();
    let mean_diag = trace / n as f64;
    if mean_diag < 1e-10 {
        return Err(WgrError::ComputationError(format!(
            "Gram matrix essentially zero (trace={:.2e})",
            trace
        )));
    }
    let eps = mean_diag * 1e-12;
    for i in 0..n {
        matrix[[i, i]] += eps;
    }
    Ok(())
}

/// XᵀdiagWX via chunked DSYRK with pre-allocated workspace.
///
/// Uses BLAS DSYRK (symmetric rank-k update) instead of DGEMM, computing
/// only one triangle of the symmetric product. This halves the flop count
/// since the output XᵀWX is always symmetric.
fn compute_xtdiagwx(
    features: &ndarray::ArrayView2<f64>,
    weights: &ndarray::ArrayView1<f64>,
    workspace: &mut Array2<f64>,
    sqrt_w_buf: &mut Array1<f64>,
    result: &mut Array2<f64>,
) {
    extern "C" {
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

    let (n_samples, n_features) = features.dim();
    let chunk_size = workspace.nrows().min(n_samples);
    let p = n_features as i32;
    result.fill(0.0);

    let alpha = 1.0f64;
    let beta = 1.0f64;
    let uplo = b'L';
    let trans = b'N';

    for chunk_start in (0..n_samples).step_by(chunk_size) {
        let chunk_end = (chunk_start + chunk_size).min(n_samples);
        let len = chunk_end - chunk_start;
        if len == 0 {
            continue;
        }

        let x_chunk = features.slice(s![chunk_start..chunk_end, ..]);
        let w_chunk = weights.slice(s![chunk_start..chunk_end]);

        let mut sw = sqrt_w_buf.slice_mut(s![..len]);
        ndarray::Zip::from(&mut sw)
            .and(&w_chunk)
            .for_each(|out, &w| {
                *out = w.max(0.0).sqrt();
            });

        for i in 0..len {
            let sw_i = sqrt_w_buf[i];
            let x_row = x_chunk.row(i);
            let mut ws_row = workspace.row_mut(i);
            ndarray::azip!((w in &mut ws_row, &x in &x_row) *w = x * sw_i);
        }

        let wv = workspace.slice(s![..len, ..n_features]);
        debug_assert!(
            wv.is_standard_layout(),
            "DSYRK requires contiguous row-major input"
        );

        // ndarray row-major (len x P) is Fortran column-major (P x len).
        // dsyrk_ trans='N': C = A * A^T where A is (P x len) in Fortran = AᵀA in ndarray.
        // uplo='L' fills Fortran lower triangle = ndarray upper triangle.
        let k = len as i32;
        unsafe {
            dsyrk_(
                &uplo,
                &trans,
                &p,
                &k,
                &alpha,
                wv.as_ptr(),
                &p,
                &beta,
                result.as_mut_ptr(),
                &p,
            );
        }
    }

    // Mirror ndarray upper triangle (Fortran lower) to ndarray lower triangle.
    for i in 0..n_features {
        for j in (i + 1)..n_features {
            result[[j, i]] = result[[i, j]];
        }
    }
}

// ---------------------------------------------------------------------------
// QT Gram-based data
// ---------------------------------------------------------------------------

/// Pre-computed Gram matrices for QT Level 1 cross-validation.
///
/// Separates the O(NP) data-touching phase (computing WᵀW, Wᵀy) from the
/// O(P²) solve phase. The caller can build this from block predictions
/// without materializing the full N×P feature matrix.
pub struct QTGramData {
    pub xtx_total: Array2<f64>,
    pub xty_total: Array1<f64>,
    pub xtx_folds: Vec<Array2<f64>>,
    pub xty_folds: Vec<Array1<f64>>,
    pub yty_folds: Vec<f64>,
    pub cv_sizes: Vec<usize>,
    pub n_samples: usize,
    pub n_features: usize,
}

impl QTGramData {
    /// Build Gram data from a materialized feature matrix.
    /// Rows must be in fold-contiguous order (fold 0 first, then fold 1, etc.).
    pub fn from_features(
        features: &Array2<f64>,
        phenotype: &Array1<f64>,
        cv_sizes: &[usize],
    ) -> Self {
        let n_samples = features.nrows();
        let n_features = features.ncols();
        let n_folds = cv_sizes.len();

        let xtx_total = features.t().dot(features);
        let xty_total = features.t().dot(phenotype);

        let mut xtx_folds = Vec::with_capacity(n_folds);
        let mut xty_folds = Vec::with_capacity(n_folds);
        let mut yty_folds = Vec::with_capacity(n_folds);
        let mut cum = 0usize;
        for &fold_size in cv_sizes {
            let end = cum + fold_size;
            let x_fold = features.slice(s![cum..end, ..]);
            let y_fold = phenotype.slice(s![cum..end]);
            xtx_folds.push(x_fold.t().dot(&x_fold));
            xty_folds.push(x_fold.t().dot(&y_fold));
            yty_folds.push(y_fold.dot(&y_fold));
            cum = end;
        }

        Self {
            xtx_total,
            xty_total,
            xtx_folds,
            xty_folds,
            yty_folds,
            cv_sizes: cv_sizes.to_vec(),
            n_samples,
            n_features,
        }
    }
}

// ---------------------------------------------------------------------------
// QT Level 1 CV
// ---------------------------------------------------------------------------

/// K-fold CV for quantitative traits using eigendecomposition on Gram matrices.
///
/// Works entirely in P-dimensional space: no access to the raw N×P feature
/// matrix during the solve. Single eigendecomposition per fold shared across
/// all tau values via batched DGEMM.
///
/// Returns an `L1CvSelection` with `convergence: BtConvergence::default()`
/// (QT uses a closed-form eigendecomposition, no iterative convergence to track).
pub fn select_tau_cv_qt(
    gram: &QTGramData,
    tau_grid: &[f64],
    pheno_id: &str,
) -> Result<L1CvSelection, WgrError> {
    empiroar_core::cancel::check_cancelled()?;
    let n_samples = gram.n_samples;
    let n_features = gram.n_features;
    let n_tau = tau_grid.len();
    let n_folds = gram.cv_sizes.len();

    let mut xtx_train = Array2::<f64>::zeros((n_features, n_features));
    let mut xty_train = Array1::<f64>::zeros(n_features);

    let mut d_inv = Array2::<f64>::zeros((n_features, n_tau));
    let mut beta_all = Array2::<f64>::zeros((n_features, n_tau));

    let mut total_sse = Array1::<f64>::zeros(n_tau);
    let mut fold_coeffs: Vec<Array2<f64>> = (0..n_tau)
        .map(|_| Array2::zeros((n_folds, n_features + 1)))
        .collect();

    // Per-fold SSE matrix (n_tau x n_folds), only populated when debug logging
    // is enabled. Cost when off: one Vec<Vec> alloc of capacity 0.
    let debug_on = log::log_enabled!(log::Level::Debug);
    let mut fold_sse_per_tau: Vec<Vec<f64>> = if debug_on {
        (0..n_tau).map(|_| vec![0.0; n_folds]).collect()
    } else {
        Vec::new()
    };

    let mut eigen_solver = crate::eigendecomposition_solver::EigendecompositionRidgeSolver::new();
    eigen_solver
        .ensure_buffers_capacity(n_features)
        .map_err(|e| WgrError::ComputationError(format!("Eigen init: {}", e)))?;

    let cv_start = std::time::Instant::now();

    for fold in 0..n_folds {
        empiroar_core::cancel::check_cancelled()?;
        xtx_train.assign(&gram.xtx_total);
        xtx_train -= &gram.xtx_folds[fold];
        xty_train.assign(&gram.xty_total);
        xty_train -= &gram.xty_folds[fold];

        condition_gram_matrix(&mut xtx_train).map_err(|e| {
            WgrError::ComputationError(format!("Gram conditioning fold {}: {}", fold, e))
        })?;

        eigen_solver
            .compute_eigendecomposition_inplace(&xtx_train)
            .map_err(|e| WgrError::ComputationError(format!("Eigendecomp fold {}: {}", fold, e)))?;

        let buffers = eigen_solver.cached_buffers.as_ref().unwrap();
        let eigenvalues = &buffers.eigenvalues;
        let eigenvectors = &buffers.eigenvectors;

        let vt_xty = eigenvectors.t().dot(&xty_train);

        for (t, &tau) in tau_grid.iter().enumerate() {
            for j in 0..n_features {
                let denom = eigenvalues[j] + tau;
                d_inv[[j, t]] = if denom > 1e-12 { 1.0 / denom } else { 0.0 };
            }
        }

        let scaled_all = &d_inv * &vt_xty.view().insert_axis(Axis(1));
        beta_all.assign(&eigenvectors.dot(&scaled_all));

        let xtx_test = &gram.xtx_folds[fold];
        let xty_test = &gram.xty_folds[fold];
        let yty_test = gram.yty_folds[fold];

        let xtx_test_beta = xtx_test.dot(&beta_all);

        for t in 0..n_tau {
            let beta_col = beta_all.column(t);
            let xtx_beta_col = xtx_test_beta.column(t);
            let beta_xtx_beta = beta_col.dot(&xtx_beta_col);
            let beta_xty = beta_col.dot(xty_test);
            let fold_sse = beta_xtx_beta + yty_test - 2.0 * beta_xty;
            total_sse[t] += fold_sse;
            if debug_on {
                fold_sse_per_tau[t][fold] = fold_sse;
            }

            fold_coeffs[t][[fold, 0]] = 0.0;
            fold_coeffs[t].slice_mut(s![fold, 1..]).assign(&beta_col);
        }
    }

    debug!(
        "QT L1 CV ({} folds, {} tau) completed in {:.3}s",
        n_folds,
        n_tau,
        cv_start.elapsed().as_secs_f64()
    );

    let mut cv_scores = vec![f64::INFINITY; n_tau];
    for t in 0..n_tau {
        cv_scores[t] = total_sse[t] / n_samples as f64;
    }

    let (best_idx, runner_idx, abs_gap, rel_gap, adjacent, flat_warn) =
        analyze_cv_flatness(&cv_scores, false);

    if debug_on {
        for t in 0..n_tau {
            let h2 = tau_to_h2(tau_grid[t], n_features, TraitType::Quantitative);
            debug!(
                "WGR_L1_QT_CV_TAU pheno={} tau_idx={} tau={:.6e} h2={:.3} mse={:.6e} \
                 fold_sse={} fold_n={}",
                pheno_id,
                t,
                tau_grid[t],
                h2,
                cv_scores[t],
                fmt_vec_f64(&fold_sse_per_tau[t]),
                fmt_vec_usize(&gram.cv_sizes),
            );
        }

        let best_h2 = tau_to_h2(tau_grid[best_idx], n_features, TraitType::Quantitative);
        let runner_h2 = tau_to_h2(tau_grid[runner_idx], n_features, TraitType::Quantitative);
        debug!(
            "WGR_L1_FLATNESS pheno={} trait=QT n_features={} n_folds={} best_idx={} \
             best_tau={:.6e} best_h2={:.3} best_score={:.6e} runner_idx={} runner_tau={:.6e} \
             runner_h2={:.3} runner_score={:.6e} abs_gap={:.6e} rel_gap={:.6e} adjacent={} \
             flat_warn={}",
            pheno_id,
            n_features,
            n_folds,
            best_idx,
            tau_grid[best_idx],
            best_h2,
            cv_scores[best_idx],
            runner_idx,
            tau_grid[runner_idx],
            runner_h2,
            cv_scores[runner_idx],
            abs_gap,
            rel_gap,
            adjacent,
            flat_warn,
        );

        if n_tau >= 2 {
            let per_fold_delta: Vec<f64> = (0..n_folds)
                .map(|f| fold_sse_per_tau[best_idx][f] - fold_sse_per_tau[runner_idx][f])
                .collect();
            debug!(
                "WGR_L1_FOLD_DELTA pheno={} trait=QT best_idx={} runner_idx={} \
                 per_fold_delta_sse={}",
                pheno_id,
                best_idx,
                runner_idx,
                fmt_vec_f64(&per_fold_delta),
            );
        }

        debug!(
            "QT L1 CV: selected tau[{}]={:.6e} (mse={:.6e})",
            best_idx, tau_grid[best_idx], cv_scores[best_idx]
        );
    }

    log::info!(
        "WGR_L1_CV_SCORES pheno={} trait=QT n_tau={} best_idx={} best_tau={:.6e} \
         best_score={:.6e} tau_grid={} scores={}",
        pheno_id,
        n_tau,
        best_idx,
        tau_grid[best_idx],
        cv_scores[best_idx],
        fmt_vec_f64(tau_grid),
        fmt_vec_f64(&cv_scores),
    );

    Ok(L1CvSelection {
        best_tau: tau_grid[best_idx],
        cv_scores,
        fold_coefficients: fold_coeffs[best_idx].clone(),
        cv_sizes: gram.cv_sizes.clone(),
        convergence: BtConvergence::default(),
    })
}

// ---------------------------------------------------------------------------
// BT Level 1 CV
// ---------------------------------------------------------------------------

/// Rows per DSYRK chunk. 8192 rows at this feature width is about 84 MiB,
/// and five CV folds each keep one. 1024 rows is about 10 MiB per fold.
const BT_L1_DSYRK_CHUNK: usize = 1024;

struct BtFoldBuffers {
    beta: Array1<f64>,
    beta_new: Array1<f64>,
    score: Array1<f64>,
    hessian: Array2<f64>,
    hessian_block: Array2<f64>,
    cholesky_ws: Array2<f64>,
    solve_rhs: Array1<f64>,
    pred_buffer: Array1<f64>,
    p_buffer: Array1<f64>,
    w_buffer: Array1<f64>,
    residual_buffer: Array1<f64>,
    hessian_workspace: Array2<f64>,
    sqrt_w_buf: Array1<f64>,
}

impl BtFoldBuffers {
    fn new(n_samples: usize, n_features: usize, chunk_size: usize) -> Self {
        let cs = chunk_size.min(n_samples);
        Self {
            beta: Array1::zeros(n_features),
            beta_new: Array1::zeros(n_features),
            score: Array1::zeros(n_features),
            hessian: Array2::zeros((n_features, n_features)),
            hessian_block: Array2::zeros((n_features, n_features)),
            cholesky_ws: Array2::zeros((n_features, n_features)),
            solve_rhs: Array1::zeros(n_features),
            pred_buffer: Array1::zeros(n_samples),
            p_buffer: Array1::zeros(n_samples),
            w_buffer: Array1::zeros(n_samples),
            residual_buffer: Array1::zeros(n_samples),
            hessian_workspace: Array2::zeros((cs, n_features)),
            sqrt_w_buf: Array1::zeros(cs),
        }
    }
}

/// Explicit outcome of a single (tau, fold) IRLS solve.
///
/// Replaces an `Option<Array1<f64>>` smear that conflated "iteration cap hit"
/// with "step-halving exhausted" and "empty test fold". The caller can route
/// each outcome to the right diagnostic without re-deriving the cause.
enum BtFoldOutcome {
    /// IRLS converged; payload is the fitted coefficient vector.
    Converged(Array1<f64>),
    /// Iteration cap (`WGR_MAX_ITER_RIDGE`) reached without convergence.
    MaxItersHit,
    /// Step-halving exhausted (`WGR_MAX_LINE_SEARCH_NULL` halvings) without
    /// finding a beta yielding finite IRLS weights.
    StepHalvingExhausted,
    /// Test fold was empty (zero-size); no work performed.
    EmptyTestFold,
    /// Cholesky factorisation or solve failed (Hessian singular even with
    /// ridge). Treated like a non-convergence cell for tau selection.
    LinearAlgebraFailure,
}

struct BtFoldResult {
    outcome: BtFoldOutcome,
    log_likelihood: f64,
    irls_iters: u64,
    hessian_ns: u64,
    solve_ns: u64,
    dgemv_ns: u64,
}

/// Compute sigmoid, residual, and IRLS weights for a contiguous sample range.
fn apply_irls_elementwise(
    pred: &ndarray::ArrayView1<f64>,
    offsets: &ndarray::ArrayView1<f64>,
    phenotype: &ndarray::ArrayView1<f64>,
    p_buf: &mut ndarray::ArrayViewMut1<f64>,
    residual: &mut ndarray::ArrayViewMut1<f64>,
    w_buf: &mut ndarray::ArrayViewMut1<f64>,
) {
    ndarray::Zip::from(&mut *p_buf)
        .and(offsets)
        .and(pred)
        .for_each(|pi, &off, &pr| {
            *pi = clamped_sigmoid(off + pr);
        });
    ndarray::Zip::from(&mut *residual)
        .and(phenotype)
        .and(&*p_buf)
        .for_each(|ri, &y, &p| {
            *ri = y - p;
        });
    ndarray::Zip::from(&mut *w_buf)
        .and(&*p_buf)
        .for_each(|wi, &p| {
            *wi = (p * (1.0 - p)).max(WGR_RIDGE_WEIGHT_EPS);
        });
}

/// Training-only DGEMV: compute predictions for [0..test_start) and [test_end..N).
fn training_dgemv(
    features: &Array2<f64>,
    beta: &Array1<f64>,
    pred: &mut Array1<f64>,
    test_start: usize,
    test_end: usize,
) {
    let n_samples = features.nrows();
    if test_start > 0 {
        ndarray::linalg::general_mat_vec_mul(
            1.0,
            &features.slice(s![..test_start, ..]),
            beta,
            0.0,
            &mut pred.slice_mut(s![..test_start]),
        );
    }
    if test_end < n_samples {
        ndarray::linalg::general_mat_vec_mul(
            1.0,
            &features.slice(s![test_end.., ..]),
            beta,
            0.0,
            &mut pred.slice_mut(s![test_end..]),
        );
    }
}

/// Solve a single CV fold's IRLS for one tau value.
///
/// Uses pre-allocated buffers so that folds can run concurrently without
/// per-call allocation overhead. Only computes predictions on training rows;
/// test-fold predictions are deferred to the convergence check.
fn solve_bt_fold(
    features: &Array2<f64>,
    phenotype: &Array1<f64>,
    null_model_offsets: &Array1<f64>,
    fold_starts: &[usize],
    test_fold: usize,
    tau: f64,
    warm_start: Option<&Array1<f64>>,
    bufs: &mut BtFoldBuffers,
) -> Result<BtFoldResult, WgrError> {
    let n_samples = features.nrows();
    let test_start = fold_starts[test_fold];
    let test_end = fold_starts[test_fold + 1];

    if test_end == test_start {
        return Ok(BtFoldResult {
            outcome: BtFoldOutcome::EmptyTestFold,
            log_likelihood: 0.0,
            irls_iters: 0,
            hessian_ns: 0,
            solve_ns: 0,
            dgemv_ns: 0,
        });
    }

    match warm_start {
        Some(ws) => bufs.beta.assign(ws),
        None => bufs.beta.fill(0.0),
    };

    let training_segs: [(usize, usize); 2] = [(0, test_start), (test_end, n_samples)];

    let mut fold_irls = 0u64;
    let mut fold_hessian_ns = 0u64;
    let mut fold_solve_ns = 0u64;
    let mut fold_dgemv_ns = 0u64;
    let mut terminal: Option<BtFoldOutcome> = None;
    let mut prev_ll = f64::NEG_INFINITY;

    for iter in 0..WGR_MAX_ITER_RIDGE {
        empiroar_core::cancel::check_cancelled()?;
        fold_irls += 1;

        let dgemv_t = std::time::Instant::now();
        training_dgemv(
            features,
            &bufs.beta,
            &mut bufs.pred_buffer,
            test_start,
            test_end,
        );
        fold_dgemv_ns += dgemv_t.elapsed().as_nanos() as u64;

        for &(seg_start, seg_end) in &training_segs {
            if seg_start >= seg_end {
                continue;
            }
            apply_irls_elementwise(
                &bufs.pred_buffer.slice(s![seg_start..seg_end]),
                &null_model_offsets.slice(s![seg_start..seg_end]),
                &phenotype.slice(s![seg_start..seg_end]),
                &mut bufs.p_buffer.slice_mut(s![seg_start..seg_end]),
                &mut bufs.residual_buffer.slice_mut(s![seg_start..seg_end]),
                &mut bufs.w_buffer.slice_mut(s![seg_start..seg_end]),
            );
        }

        let hessian_t = std::time::Instant::now();
        bufs.score.fill(0.0);
        bufs.hessian.fill(0.0);

        if test_start > 0 {
            let x_before = features.slice(s![..test_start, ..]);
            bufs.score += &x_before
                .t()
                .dot(&bufs.residual_buffer.slice(s![..test_start]));
            compute_xtdiagwx(
                &x_before,
                &bufs.w_buffer.slice(s![..test_start]).view(),
                &mut bufs.hessian_workspace,
                &mut bufs.sqrt_w_buf,
                &mut bufs.hessian_block,
            );
            bufs.hessian += &bufs.hessian_block;
        }

        if test_end < n_samples {
            let x_after = features.slice(s![test_end.., ..]);
            bufs.score += &x_after.t().dot(&bufs.residual_buffer.slice(s![test_end..]));
            compute_xtdiagwx(
                &x_after,
                &bufs.w_buffer.slice(s![test_end..]).view(),
                &mut bufs.hessian_workspace,
                &mut bufs.sqrt_w_buf,
                &mut bufs.hessian_block,
            );
            bufs.hessian += &bufs.hessian_block;
        }

        ndarray::azip!((s in &mut bufs.score, &b in &bufs.beta) *s -= tau * b);
        bufs.hessian.diag_mut().mapv_inplace(|d| d + tau);
        fold_hessian_ns += hessian_t.elapsed().as_nanos() as u64;

        let solve_t = std::time::Instant::now();
        use ndarray_linalg::cholesky::{CholeskyFactorized, CholeskyInplace, SolveC, UPLO};
        bufs.cholesky_ws.assign(&bufs.hessian);
        if bufs.cholesky_ws.cholesky_inplace(UPLO::Lower).is_err() {
            terminal = Some(BtFoldOutcome::LinearAlgebraFailure);
            break;
        }
        bufs.solve_rhs.assign(&bufs.score);
        let factorized = CholeskyFactorized {
            factor: bufs.cholesky_ws.view(),
            uplo: UPLO::Lower,
        };
        if factorized.solvec_inplace(&mut bufs.solve_rhs).is_err() {
            terminal = Some(BtFoldOutcome::LinearAlgebraFailure);
            break;
        }
        fold_solve_ns += solve_t.elapsed().as_nanos() as u64;

        bufs.beta_new.assign(&bufs.beta);
        bufs.beta_new += &bufs.solve_rhs;

        let mut step_halving_exhausted = false;
        for ls_iter in 0..WGR_MAX_LINE_SEARCH_NULL {
            training_dgemv(
                features,
                &bufs.beta_new,
                &mut bufs.pred_buffer,
                test_start,
                test_end,
            );

            let mut invalid = false;
            for i in (0..test_start).chain(test_end..n_samples) {
                let p = clamped_sigmoid(null_model_offsets[i] + bufs.pred_buffer[i]);
                if p * (1.0 - p) < WGR_RIDGE_WEIGHT_EPS {
                    invalid = true;
                    break;
                }
            }

            if !invalid {
                break;
            }
            if ls_iter == WGR_MAX_LINE_SEARCH_NULL - 1 {
                warn!(
                    "Step-halving exhausted for tau={:.6}, fold={}",
                    tau, test_fold
                );
                step_halving_exhausted = true;
                break;
            }
            let step_size = 0.5f64.powi(ls_iter + 1);
            bufs.beta_new.assign(&bufs.beta);
            ndarray::azip!((bn in &mut bufs.beta_new, &s in &bufs.solve_rhs) *bn += s * step_size);
        }

        // Step-halving exhausted: returning the still-invalid beta_new would
        // either keep IRLS oscillating in the saturation regime or contaminate
        // the alpha row downstream. Fail this (tau, fold) cell immediately so
        // tau selection can disqualify it.
        if step_halving_exhausted {
            terminal = Some(BtFoldOutcome::StepHalvingExhausted);
            break;
        }

        bufs.beta.assign(&bufs.beta_new);

        let max_score = bufs.score.iter().fold(0.0f64, |acc, &x| acc.max(x.abs()));
        if max_score < WGR_RIDGE_TOL {
            terminal = Some(BtFoldOutcome::Converged(bufs.beta.clone()));
            break;
        }

        if iter >= 5 {
            ndarray::linalg::general_mat_vec_mul(
                1.0,
                &features.slice(s![test_start..test_end, ..]),
                &bufs.beta,
                0.0,
                &mut bufs.pred_buffer.slice_mut(s![test_start..test_end]),
            );
            let test_pred = bufs.pred_buffer.slice(s![test_start..test_end]);
            let test_y = phenotype.slice(s![test_start..test_end]);
            let test_off = null_model_offsets.slice(s![test_start..test_end]);
            let ll = binomial_log_likelihood(&test_y, &test_off, &test_pred);
            if (ll - prev_ll).abs() < WGR_DEV_TOL {
                terminal = Some(BtFoldOutcome::Converged(bufs.beta.clone()));
                break;
            }
            prev_ll = ll;
        }
    }

    let outcome = terminal.unwrap_or(BtFoldOutcome::MaxItersHit);

    Ok(match outcome {
        BtFoldOutcome::Converged(beta) => {
            ndarray::linalg::general_mat_vec_mul(
                1.0,
                &features.slice(s![test_start..test_end, ..]),
                &beta,
                0.0,
                &mut bufs.pred_buffer.slice_mut(s![test_start..test_end]),
            );
            let test_pred = bufs.pred_buffer.slice(s![test_start..test_end]);
            let test_y = phenotype.slice(s![test_start..test_end]);
            let test_off = null_model_offsets.slice(s![test_start..test_end]);
            let ll = binomial_log_likelihood(&test_y, &test_off, &test_pred);
            BtFoldResult {
                outcome: BtFoldOutcome::Converged(beta),
                log_likelihood: ll,
                irls_iters: fold_irls,
                hessian_ns: fold_hessian_ns,
                solve_ns: fold_solve_ns,
                dgemv_ns: fold_dgemv_ns,
            }
        }
        other => {
            if matches!(other, BtFoldOutcome::MaxItersHit) {
                warn!(
                    "Newton-Raphson did not converge for tau={:.6}, fold={}",
                    tau, test_fold
                );
            }
            BtFoldResult {
                outcome: other,
                log_likelihood: 0.0,
                irls_iters: fold_irls,
                hessian_ns: fold_hessian_ns,
                solve_ns: fold_solve_ns,
                dgemv_ns: fold_dgemv_ns,
            }
        }
    })
}

/// K-fold CV for binary traits using IRLS with Cholesky.
///
/// CV folds run in parallel via rayon for each tau value. Buffers are
/// pre-allocated once and reused across tau iterations to avoid allocation
/// storms at synchronization boundaries. Warm starts are preserved across
/// tau iterations using fold-0's converged coefficients.
///
/// Returns an `L1CvSelection` carrying the chosen tau, per-tau scores, the
/// fold-coefficient matrix for the winning tau, per-fold sizes, and a
/// `BtConvergence` value object describing any (tau, fold) cells that failed
/// to converge.
///
/// **Tau disqualification**: any tau with at least one non-converged fold is
/// scored `NEG_INFINITY` so it cannot be selected by the argmax. This makes
/// the (zero-initialised) coefficient row for any failed fold unreachable
/// from `compute_loco_by_subtraction` by construction -- the silent
/// zero-alpha LOCO offset path is closed.
///
/// **Phenotype-level failure**: if no tau has all folds converged, returns
/// `Err(WgrError::NotConverged)`. The runner routes this to
/// `WgrFailedPhenotype` so the phenotype is excluded from downstream GWAS.
pub fn select_tau_cv_bt(
    features: &Array2<f64>,
    phenotype: &Array1<f64>,
    tau_grid: &[f64],
    cv_sizes: &[usize],
    null_model_offsets: &Array1<f64>,
    pheno_id: &str,
) -> Result<L1CvSelection, WgrError> {
    empiroar_core::cancel::check_cancelled()?;
    let n_samples = features.nrows();
    let n_features = features.ncols();
    let n_tau = tau_grid.len();
    let cv_folds = cv_sizes.len();

    debug!(
        "BT L1 CV: pheno={} {} tau, {} features, {} folds, {} samples (parallel folds, reused buffers)",
        pheno_id, n_tau, n_features, cv_folds, n_samples
    );

    let debug_on = log::log_enabled!(log::Level::Debug);
    let mut fold_lls_per_tau: Vec<Vec<f64>> = if debug_on {
        (0..n_tau).map(|_| vec![f64::NAN; cv_folds]).collect()
    } else {
        Vec::new()
    };

    let mut fold_starts = Vec::with_capacity(cv_folds + 1);
    fold_starts.push(0usize);
    for &sz in cv_sizes {
        fold_starts.push(fold_starts.last().unwrap() + sz);
    }

    let mut cv_scores = vec![0.0f64; n_tau];
    let mut fold_coefficients_per_tau: Vec<Array2<f64>> = (0..n_tau)
        .map(|_| Array2::zeros((cv_folds, n_features)))
        .collect();

    let mut fold_buffers: Vec<BtFoldBuffers> = (0..cv_folds)
        .map(|_| BtFoldBuffers::new(n_samples, n_features, BT_L1_DSYRK_CHUNK))
        .collect();

    let mut warm_start: Option<Array1<f64>> = None;

    let bt_start = std::time::Instant::now();
    let effective_n: usize = cv_sizes.iter().sum();

    let mut total_irls_iters = 0u64;
    let mut total_hessian_ns = 0u64;
    let mut total_solve_ns = 0u64;
    let mut total_dgemv_ns = 0u64;
    let mut convergence = BtConvergence::default();

    for (tau_idx, &tau) in tau_grid.iter().enumerate() {
        empiroar_core::cancel::check_cancelled()?;
        let ws_ref = warm_start.as_ref();

        use rayon::prelude::*;
        let fold_results: Vec<BtFoldResult> = fold_buffers
            .par_iter_mut()
            .enumerate()
            .map(|(test_fold, bufs)| {
                solve_bt_fold(
                    features,
                    phenotype,
                    null_model_offsets,
                    &fold_starts,
                    test_fold,
                    tau,
                    ws_ref,
                    bufs,
                )
            })
            .collect::<Result<Vec<_>, WgrError>>()?;
        empiroar_core::cancel::check_cancelled()?;

        let mut total_log_likelihood = 0.0;
        let mut valid_folds = 0usize;

        for (test_fold, result) in fold_results.into_iter().enumerate() {
            total_irls_iters += result.irls_iters;
            total_hessian_ns += result.hessian_ns;
            total_solve_ns += result.solve_ns;
            total_dgemv_ns += result.dgemv_ns;

            match result.outcome {
                BtFoldOutcome::Converged(beta) => {
                    fold_coefficients_per_tau[tau_idx]
                        .row_mut(test_fold)
                        .assign(&beta);
                    total_log_likelihood += result.log_likelihood;
                    valid_folds += 1;
                    if debug_on {
                        fold_lls_per_tau[tau_idx][test_fold] = result.log_likelihood;
                    }

                    if test_fold == 0 {
                        warm_start = Some(beta);
                    }
                }
                BtFoldOutcome::StepHalvingExhausted => {
                    convergence
                        .step_halving_exhausted_cells
                        .push((tau_idx, test_fold));
                }
                BtFoldOutcome::MaxItersHit | BtFoldOutcome::LinearAlgebraFailure => {
                    convergence.non_converged_cells.push((tau_idx, test_fold));
                }
                BtFoldOutcome::EmptyTestFold => {
                    // Empty fold: no work, no failure -- structural data
                    // condition. Treat as non-converged so this tau can't win
                    // tau-selection, but don't add to failure cells.
                }
            }
        }

        // Tau selection rule: only taus with all folds converged are eligible.
        // The unfilled (zero) rows in `fold_coefficients_per_tau[tau_idx]` for
        // failed folds become unreachable from `compute_loco_by_subtraction`
        // because the argmax can never select a NEG_INFINITY score.
        cv_scores[tau_idx] = if valid_folds == cv_folds {
            total_log_likelihood / effective_n as f64
        } else {
            f64::NEG_INFINITY
        };

        if debug_on {
            let h2 = tau_to_h2(tau, n_features, TraitType::Binary);
            debug!(
                "WGR_L1_BT_CV_TAU pheno={} tau_idx={} tau={:.6e} h2={:.3} ll_sum={:.6e} \
                 score={:.6e} valid_folds={} fold_ll={} fold_n={}",
                pheno_id,
                tau_idx,
                tau,
                h2,
                total_log_likelihood,
                cv_scores[tau_idx],
                valid_folds,
                fmt_vec_f64(&fold_lls_per_tau[tau_idx]),
                fmt_vec_usize(cv_sizes),
            );
        }
    }

    convergence.total_irls_iters = total_irls_iters;

    let bt_total_s = bt_start.elapsed().as_secs_f64();
    let hessian_s = total_hessian_ns as f64 / 1e9;
    let solve_s = total_solve_ns as f64 / 1e9;
    let dgemv_s = total_dgemv_ns as f64 / 1e9;
    let other_s = bt_total_s - hessian_s - solve_s - dgemv_s;
    log::info!("BT L1 CV: {:.1}s total, {} IRLS iters across {} tau x {} folds (parallel folds, DSYRK chunk={}, non_converged_cells={}, step_halving_exhausted_cells={})",
               bt_total_s, total_irls_iters, n_tau, cv_folds, BT_L1_DSYRK_CHUNK,
               convergence.non_converged_cells.len(),
               convergence.step_halving_exhausted_cells.len());
    log::info!(
        "  breakdown: hessian(XtWX)={:.1}s ({:.0}%), cholesky={:.1}s ({:.0}%), \
                dgemv(Xb)={:.1}s ({:.0}%), other={:.1}s ({:.0}%)",
        hessian_s,
        hessian_s / bt_total_s * 100.0,
        solve_s,
        solve_s / bt_total_s * 100.0,
        dgemv_s,
        dgemv_s / bt_total_s * 100.0,
        other_s,
        other_s / bt_total_s * 100.0
    );

    // Phenotype-level convergence gate: if no tau survived the per-tau
    // disqualification rule, we cannot ship any LOCO offsets for this
    // phenotype without contaminating the downstream null model with
    // zero alpha rows. Promote to a failure so the runner records it in
    // `failed_phenotypes`/`error_summary` instead of silently shipping.
    let all_taus_failed = cv_scores.iter().all(|&s| !s.is_finite());
    if all_taus_failed {
        let n_failed_cells =
            convergence.non_converged_cells.len() + convergence.step_halving_exhausted_cells.len();
        return Err(WgrError::NotConverged {
            phenotype_id: pheno_id.to_string(),
            n_failed_cells,
        });
    }

    let (best_idx, runner_idx, abs_gap, rel_gap, adjacent, flat_warn) =
        analyze_cv_flatness(&cv_scores, true);

    if debug_on {
        let best_h2 = tau_to_h2(tau_grid[best_idx], n_features, TraitType::Binary);
        let runner_h2 = tau_to_h2(tau_grid[runner_idx], n_features, TraitType::Binary);
        debug!(
            "WGR_L1_FLATNESS pheno={} trait=BT n_features={} n_folds={} best_idx={} \
             best_tau={:.6e} best_h2={:.3} best_score={:.6e} runner_idx={} runner_tau={:.6e} \
             runner_h2={:.3} runner_score={:.6e} abs_gap={:.6e} rel_gap={:.6e} adjacent={} \
             flat_warn={}",
            pheno_id,
            n_features,
            cv_folds,
            best_idx,
            tau_grid[best_idx],
            best_h2,
            cv_scores[best_idx],
            runner_idx,
            tau_grid[runner_idx],
            runner_h2,
            cv_scores[runner_idx],
            abs_gap,
            rel_gap,
            adjacent,
            flat_warn,
        );

        if n_tau >= 2 && best_idx < fold_lls_per_tau.len() && runner_idx < fold_lls_per_tau.len() {
            let per_fold_delta: Vec<f64> = (0..cv_folds)
                .map(|f| fold_lls_per_tau[best_idx][f] - fold_lls_per_tau[runner_idx][f])
                .collect();
            debug!(
                "WGR_L1_FOLD_DELTA pheno={} trait=BT best_idx={} runner_idx={} \
                 per_fold_delta_ll={}",
                pheno_id,
                best_idx,
                runner_idx,
                fmt_vec_f64(&per_fold_delta),
            );
        }
    }

    debug!(
        "BT L1 CV: pheno={} selected tau[{}]={:.6e} (score={:.6e})",
        pheno_id, best_idx, tau_grid[best_idx], cv_scores[best_idx]
    );

    log::info!(
        "WGR_L1_CV_SCORES pheno={} trait=BT n_tau={} best_idx={} best_tau={:.6e} \
         best_score={:.6e} tau_grid={} scores={}",
        pheno_id,
        n_tau,
        best_idx,
        tau_grid[best_idx],
        cv_scores[best_idx],
        fmt_vec_f64(tau_grid),
        fmt_vec_f64(&cv_scores),
    );

    Ok(L1CvSelection {
        best_tau: tau_grid[best_idx],
        cv_scores,
        fold_coefficients: fold_coefficients_per_tau[best_idx].clone(),
        cv_sizes: cv_sizes.to_vec(),
        convergence,
    })
}

// ---------------------------------------------------------------------------
// LOCO by subtraction
// ---------------------------------------------------------------------------

/// A block's column range in the global feature space, tagged with chromosome.
#[derive(Debug, Clone)]
pub struct BlockColumnRange {
    pub chromosome: String,
    pub col_start: usize,
    pub col_end: usize,
}

/// Build BlockColumnRanges from block summaries (sequential column layout).
pub fn build_block_column_ranges(
    block_summaries: &[crate::loco_generator::Level0BlockSummary],
) -> Vec<BlockColumnRange> {
    let mut ranges = Vec::with_capacity(block_summaries.len());
    let mut col = 0usize;
    for s in block_summaries {
        ranges.push(BlockColumnRange {
            chromosome: s.chromosome.clone(),
            col_start: col,
            col_end: col + s.n_features,
        });
        col += s.n_features;
    }
    ranges
}

/// Compute LOCO predictions by subtraction: η_LOCO(c) = η_full − η_c.
///
/// 1. Computes the full prediction η_full = Wα once (one DGEMV per fold).
/// 2. For each target chromosome c, computes only its contribution
///    η_c = W_c α_c (small DGEMV per fold) and subtracts.
///
/// Total work: O(N×P + C×N×P_c) ≈ O(2×N×P), vs O(C×N×P) for column-masking.
/// Each row uses its own held-out fold's coefficients. The written offset is
/// the uncentered η_full − η_c. For binary traits the covariate null-model
/// offset (used during binary Level 1 CV) is not added to it.
///
/// `features`: N_valid × P matrix in fold-contiguous row order.
/// `fold_coefficients`: [n_folds, P + intercept_offset] coefficients.
/// `intercept_offset`: 1 for QT (column 0 is intercept), 0 for BT.
pub fn compute_loco_by_subtraction(
    features: &Array2<f64>,
    fold_coefficients: &Array2<f64>,
    cv_sizes: &[usize],
    block_ranges: &[BlockColumnRange],
    target_chromosomes: &[String],
    intercept_offset: usize,
) -> Result<HashMap<String, Array1<f64>>, WgrError> {
    let n_valid = features.nrows();

    let loco_start = std::time::Instant::now();

    // Full prediction: one DGEMV per fold.
    let mut pred_full = Array1::<f64>::zeros(n_valid);
    let mut cum = 0usize;
    for (fold, &fold_size) in cv_sizes.iter().enumerate() {
        empiroar_core::cancel::check_cancelled()?;
        if fold_size == 0 {
            continue;
        }
        let fold_end = cum + fold_size;
        let x_fold = features.slice(s![cum..fold_end, ..]);
        let alpha = fold_coefficients.row(fold);
        let alpha_features = alpha.slice(s![intercept_offset..]);
        pred_full
            .slice_mut(s![cum..fold_end])
            .assign(&x_fold.dot(&alpha_features));
        cum += fold_size;
    }

    // Group block ranges by chromosome for efficient lookup.
    let mut chr_ranges: HashMap<&str, Vec<(usize, usize)>> = HashMap::new();
    for br in block_ranges {
        chr_ranges
            .entry(br.chromosome.as_str())
            .or_default()
            .push((br.col_start, br.col_end));
    }

    // Per-chromosome subtraction.
    let results: Result<Vec<(String, Array1<f64>)>, WgrError> = target_chromosomes
        .iter()
        .map(|chr| {
            empiroar_core::cancel::check_cancelled()?;
            let mut pred_loco = pred_full.clone();

            if let Some(ranges) = chr_ranges.get(chr.as_str()) {
                let mut cum = 0usize;
                for (fold, &fold_size) in cv_sizes.iter().enumerate() {
                    empiroar_core::cancel::check_cancelled()?;
                    if fold_size == 0 {
                        continue;
                    }
                    let fold_end = cum + fold_size;
                    let alpha = fold_coefficients.row(fold);

                    for &(col_start, col_end) in ranges {
                        let x_chr = features.slice(s![cum..fold_end, col_start..col_end]);
                        let alpha_chr = alpha
                            .slice(s![col_start + intercept_offset..col_end + intercept_offset]);
                        let chr_contrib = x_chr.dot(&alpha_chr);
                        let mut loco_slice = pred_loco.slice_mut(s![cum..fold_end]);
                        loco_slice -= &chr_contrib;
                    }
                    cum += fold_size;
                }
            }

            Ok((chr.clone(), pred_loco))
        })
        .collect();

    debug!(
        "LOCO by subtraction ({} chromosomes) completed in {:.3}s",
        target_chromosomes.len(),
        loco_start.elapsed().as_secs_f64()
    );

    Ok(results?.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_stops_before_starting_tau_grid() {
        const CHILD: &str = "EMPIROAR_WGR_CANCEL_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "level1::tests::cancellation_stops_before_starting_tau_grid",
                ])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                empiroar_core::cancel::reset_cancel();
            }
        }
        let _reset = Reset;
        empiroar_core::cancel::request_cancel();
        let features = Array2::zeros((1, 1));
        let phenotype = Array1::zeros(1);
        let offsets = Array1::zeros(1);

        let err = select_tau_cv_bt(&features, &phenotype, &[1.0], &[1], &offsets, "p")
            .expect_err("cancelled tau scheduler");

        assert!(matches!(err, WgrError::Cancelled));
    }

    #[test]
    fn cancelled_irls_fold_stops_at_iteration_boundary() {
        const CHILD: &str = "EMPIROAR_WGR_IRLS_CANCEL_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "level1::tests::cancelled_irls_fold_stops_at_iteration_boundary",
                ])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                empiroar_core::cancel::reset_cancel();
            }
        }
        let _reset = Reset;
        let features = Array2::ones((4, 1));
        let phenotype = Array1::from_vec(vec![0.0, 1.0, 0.0, 1.0]);
        let offsets = Array1::zeros(4);
        let mut bufs = BtFoldBuffers::new(4, 1, BT_L1_DSYRK_CHUNK);
        empiroar_core::cancel::request_cancel();

        let result = solve_bt_fold(
            &features,
            &phenotype,
            &offsets,
            &[0, 2, 4],
            0,
            1.0,
            None,
            &mut bufs,
        );
        let err = match result {
            Err(err) => err,
            Ok(_) => {
                panic!("an active fold must observe cancellation before another IRLS iteration")
            }
        };

        assert!(matches!(err, WgrError::Cancelled));
    }

    #[test]
    fn cancelled_loco_scheduler_stops_before_a_chromosome() {
        const CHILD: &str = "EMPIROAR_WGR_LOCO_CANCEL_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "level1::tests::cancelled_loco_scheduler_stops_before_a_chromosome",
                ])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                empiroar_core::cancel::reset_cancel();
            }
        }
        let _reset = Reset;
        empiroar_core::cancel::request_cancel();

        let err = compute_loco_by_subtraction(
            &Array2::ones((2, 1)),
            &Array2::ones((1, 2)),
            &[2],
            &[BlockColumnRange {
                chromosome: "chr1".to_string(),
                col_start: 0,
                col_end: 1,
            }],
            &["chr1".to_string()],
            1,
        )
        .expect_err("cancelled LOCO work must not start a chromosome");

        assert!(matches!(err, WgrError::Cancelled));
    }
    use approx::assert_abs_diff_eq;

    fn make_qt_data(n: usize, p: usize) -> (Array2<f64>, Array1<f64>) {
        let mut features = Array2::zeros((n, p));
        let mut phenotype = Array1::zeros(n);
        for i in 0..n {
            for j in 0..p {
                features[[i, j]] = ((i * 7 + j * 13) % 101) as f64 / 50.0 - 1.0;
            }
            phenotype[i] = ((i * 3 + 5) % 37) as f64 / 18.0 - 1.0;
        }
        (features, phenotype)
    }

    #[test]
    fn test_qt_cv_returns_valid_tau() {
        let (features, phenotype) = make_qt_data(100, 10);
        let tau_grid = generate_tau_grid(10, TraitType::Quantitative);
        let cv_sizes = vec![20, 20, 20, 20, 20];

        let gram = QTGramData::from_features(&features, &phenotype, &cv_sizes);
        let selection = select_tau_cv_qt(&gram, &tau_grid, "test_qt").unwrap();

        assert!(tau_grid.contains(&selection.best_tau));
        assert_eq!(selection.cv_scores.len(), tau_grid.len());
        assert_eq!(selection.fold_coefficients.nrows(), 5);
        assert_eq!(selection.fold_coefficients.ncols(), 11);
        assert_eq!(selection.cv_sizes, cv_sizes);
        assert!(selection.cv_scores.iter().all(|&s| s.is_finite()));
        assert!(selection.convergence.is_clean());

        // QT scores the grid by cross-validated MSE (lower is better). best_tau
        // must be that argmin, not merely some member of the grid.
        let argmin = selection
            .cv_scores
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(
            selection.best_tau, tau_grid[argmin],
            "best_tau must be the tau with the minimum CV MSE"
        );
    }

    #[test]
    fn qt_cv_ridge_coefficients_match_closed_form() {
        // Fold 0 holds out the first row. Its training set is the 3-by-2
        // closed-form fixture also exercises the Level 0 Cholesky solve.
        let features = ndarray::array![[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let phenotype = ndarray::array![0.0, 1.0, 2.0, 3.0];
        let gram = QTGramData::from_features(&features, &phenotype, &[1, 3]);
        let selection = select_tau_cv_qt(&gram, &[1.0], "closed_form").unwrap();

        assert_abs_diff_eq!(
            selection.fold_coefficients[[0, 1]],
            7.0 / 8.0,
            epsilon = 1e-10
        );
        assert_abs_diff_eq!(
            selection.fold_coefficients[[0, 2]],
            11.0 / 8.0,
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_bt_cv_returns_valid_tau() {
        let n = 200;
        let p = 8;
        let (features, _) = make_qt_data(n, p);
        let phenotype =
            Array1::from_vec((0..n).map(|i| if i % 3 == 0 { 1.0 } else { 0.0 }).collect());
        let offsets = Array1::from_vec(vec![-0.5; n]);
        let tau_grid = generate_tau_grid(p, TraitType::Binary);
        let cv_sizes = vec![40, 40, 40, 40, 40];

        let selection = select_tau_cv_bt(
            &features, &phenotype, &tau_grid, &cv_sizes, &offsets, "test_bt",
        )
        .unwrap();

        assert!(tau_grid.contains(&selection.best_tau));
        assert_eq!(selection.cv_scores.len(), tau_grid.len());
        assert_eq!(selection.fold_coefficients.nrows(), 5);
        assert_eq!(selection.fold_coefficients.ncols(), p);
        assert_eq!(selection.cv_sizes, cv_sizes);

        // Parity with the QT sibling: every CV score must be finite and the fit
        // must converge cleanly (the previous test omitted both, so a NaN score
        // or a non-convergent fit would have gone unnoticed).
        assert!(
            selection.cv_scores.iter().all(|&s| s.is_finite()),
            "all BT CV scores must be finite: {:?}",
            selection.cv_scores
        );
        assert!(
            selection.convergence.is_clean(),
            "BT CV fit must converge cleanly"
        );

        // Selection contract: BT scores the grid by cross-validated
        // log-likelihood (argmax_better = true), so best_tau must be the grid
        // entry with the maximum CV score — not merely *a* grid member. This
        // pins the actual selection rule.
        let argmax = selection
            .cv_scores
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(
            selection.best_tau, tau_grid[argmax],
            "best_tau must be the tau with the maximum CV log-likelihood"
        );
    }

    #[test]
    fn test_tau_grid_qt() {
        let grid = generate_tau_grid(100, TraitType::Quantitative);
        assert_eq!(grid.len(), 5);
        assert!(grid[0] > grid[4]);
        assert_abs_diff_eq!(grid[4], 100.0 * (1.0 - 0.99) / 0.99, epsilon = 1e-6);
    }

    #[test]
    fn test_tau_grid_bt() {
        let grid = generate_tau_grid(100, TraitType::Binary);
        assert_eq!(grid.len(), 5);
        let factor = 100.0 * 3.0 / (std::f64::consts::PI * std::f64::consts::PI);
        assert_abs_diff_eq!(grid[0], factor * (1.0 - 0.01) / 0.01, epsilon = 1e-6);
    }

    #[test]
    fn test_loco_subtraction_matches_masking() {
        let n = 60;
        let p = 12;
        let n_folds = 3;
        let cv_sizes = vec![20, 20, 20];
        // Shift every column off zero. `make_qt_data` is nearly centered, so
        // an uncentered LOCO mean from that fixture can sit inside 1e-6 and
        // would not catch a per-chromosome mean subtraction.
        let (raw, _) = make_qt_data(n, p);
        let features = raw + 2.5;

        // Simulate 3 blocks of 4 features each, on chromosomes 1, 2, 3.
        let block_ranges = vec![
            BlockColumnRange {
                chromosome: "1".to_string(),
                col_start: 0,
                col_end: 4,
            },
            BlockColumnRange {
                chromosome: "2".to_string(),
                col_start: 4,
                col_end: 8,
            },
            BlockColumnRange {
                chromosome: "3".to_string(),
                col_start: 8,
                col_end: 12,
            },
        ];

        // Fake fold coefficients (intercept + P features). The intercept
        // column is non-zero and must stay out of the written offset.
        let mut fold_coeffs = Array2::zeros((n_folds, p + 1));
        for fold in 0..n_folds {
            fold_coeffs[[fold, 0]] = 3.5 + fold as f64;
            for j in 0..p {
                fold_coeffs[[fold, j + 1]] = ((fold * 7 + j * 3 + 1) % 13) as f64 * 0.1;
            }
        }

        let target_chrs = vec!["1".to_string(), "2".to_string(), "3".to_string()];
        let loco = compute_loco_by_subtraction(
            &features,
            &fold_coeffs,
            &cv_sizes,
            &block_ranges,
            &target_chrs,
            1,
        )
        .unwrap();

        // Verify against the uncentered column-masking reference.
        for target_chr in &target_chrs {
            let keep: Vec<usize> = (0..p)
                .filter(|&j| {
                    block_ranges.iter().all(|br| {
                        br.chromosome != *target_chr || j < br.col_start || j >= br.col_end
                    })
                })
                .collect();

            let mut ref_pred = Array1::<f64>::zeros(n);
            let mut cum = 0usize;
            for (fold, &fold_size) in cv_sizes.iter().enumerate() {
                let fold_end = cum + fold_size;
                let alpha = fold_coeffs.row(fold);
                for i in cum..fold_end {
                    let mut val = 0.0;
                    for &j in &keep {
                        val += features[[i, j]] * alpha[j + 1];
                    }
                    ref_pred[i] = val;
                }
                cum = fold_end;
            }

            let loco_pred = loco.get(target_chr).unwrap();
            let mean = ref_pred.mean().unwrap();
            assert!(
                mean.abs() > 1e-6,
                "fixture column means must keep the uncentered LOCO mean away from 0, got {mean}"
            );
            assert_abs_diff_eq!(loco_pred.mean().unwrap(), mean, epsilon = 1e-10);
            for i in 0..n {
                assert_abs_diff_eq!(loco_pred[i], ref_pred[i], epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn test_loco_subtraction_bt_no_intercept() {
        let n = 40;
        let p = 8;
        let n_folds = 2;
        let cv_sizes = vec![20, 20];
        // Shift every column off zero. `make_qt_data` is nearly centered, so
        // an uncentered LOCO mean from that fixture can sit inside 1e-6 and
        // would not catch a per-chromosome mean subtraction.
        let (raw, _) = make_qt_data(n, p);
        let features = raw + 2.5;

        let block_ranges = vec![
            BlockColumnRange {
                chromosome: "1".to_string(),
                col_start: 0,
                col_end: 4,
            },
            BlockColumnRange {
                chromosome: "2".to_string(),
                col_start: 4,
                col_end: 8,
            },
        ];

        let mut fold_coeffs = Array2::zeros((n_folds, p));
        for fold in 0..n_folds {
            for j in 0..p {
                fold_coeffs[[fold, j]] = ((fold * 5 + j * 2 + 1) % 11) as f64 * 0.1;
            }
        }

        let target_chrs = vec!["1".to_string(), "2".to_string()];
        let loco = compute_loco_by_subtraction(
            &features,
            &fold_coeffs,
            &cv_sizes,
            &block_ranges,
            &target_chrs,
            0,
        )
        .unwrap();

        assert_eq!(loco.len(), 2);
        for chr in &target_chrs {
            let pred = loco.get(chr).unwrap();
            assert_eq!(pred.len(), n);
            let mut uncentered = Array1::<f64>::zeros(n);
            let mut cum = 0usize;
            for (fold, &fold_size) in cv_sizes.iter().enumerate() {
                let fold_end = cum + fold_size;
                let alpha = fold_coeffs.row(fold);
                for i in cum..fold_end {
                    let mut val = 0.0;
                    for j in 0..p {
                        let on_left_out = block_ranges
                            .iter()
                            .any(|br| br.chromosome == *chr && j >= br.col_start && j < br.col_end);
                        if !on_left_out {
                            val += features[[i, j]] * alpha[j];
                        }
                    }
                    uncentered[i] = val;
                }
                cum = fold_end;
            }
            let mean = uncentered.mean().unwrap();
            assert!(
                mean.abs() > 1e-6,
                "fixture column means must keep the uncentered LOCO mean away from 0, got {mean}"
            );
            assert_abs_diff_eq!(pred.mean().unwrap(), mean, epsilon = 1e-10);
            for i in 0..n {
                assert_abs_diff_eq!(pred[i], uncentered[i], epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn test_flatness_argmax_better_picks_largest() {
        // BT log-likelihood: argmax_better=true. tau[2] is largest.
        let scores = vec![-3.0, -2.5, -1.0, -2.6, -3.5];
        let (best, _runner, _gap, _rel, _adj, _flat) = analyze_cv_flatness(&scores, true);
        assert_eq!(best, 2);
    }

    #[test]
    fn test_flatness_argmin_better_picks_smallest() {
        // QT MSE: argmax_better=false. tau[3] is smallest.
        let scores = vec![1.0, 0.8, 0.5, 0.2, 0.9];
        let (best, _runner, _gap, _rel, _adj, _flat) = analyze_cv_flatness(&scores, false);
        assert_eq!(best, 3);
    }

    #[test]
    fn test_flatness_runner_up_is_closest_in_score_space() {
        // Scores chosen so that the best and the closest-by-score runner-up
        // are not adjacent on the tau grid -- the production HF signature.
        let scores = vec![-50.0, -20.0, -98.0, -10.0, -99.0];
        let (best, runner, abs_gap, _rel, adjacent, flat_warn) = analyze_cv_flatness(&scores, true);
        assert_eq!(best, 3);
        assert_eq!(runner, 1);
        assert!((abs_gap - 10.0).abs() < 1e-12);
        assert!(!adjacent, "best=3, runner=1 are non-adjacent");
        assert!(flat_warn, "non-adjacent runner-up must trigger flat_warn");
    }

    #[test]
    fn test_flatness_non_adjacent_near_tie_triggers_warn() {
        // Two non-adjacent scores within 1e-5 of each other -> flat_warn.
        let scores = vec![-100.0, -50.0, -1.000001, -50.0, -1.0];
        let (best, runner, abs_gap, _rel, adjacent, flat_warn) = analyze_cv_flatness(&scores, true);
        assert_eq!(best, 4);
        assert_eq!(runner, 2);
        assert!(abs_gap < 1e-4);
        assert!(!adjacent, "best=4, runner=2 are not adjacent");
        assert!(flat_warn, "non-adjacent near-tie must trigger flat_warn");
    }

    #[test]
    fn test_flatness_relative_gap_below_threshold_triggers_warn() {
        // Adjacent runner-up with rel_gap < 1e-3 of |best_score|.
        let scores = vec![-10.0, -5.0, -1.0, -1.0009, -10.0];
        let (best, runner, _abs_gap, rel_gap, adjacent, flat_warn) =
            analyze_cv_flatness(&scores, true);
        assert_eq!(best, 2);
        assert_eq!(runner, 3);
        assert!(adjacent);
        assert!(rel_gap < 1e-3);
        assert!(flat_warn, "adjacent flat plateau must still trigger warn");
    }

    // -----------------------------------------------------------------------
    // Convergence value object + tau-disqualification regression coverage
    // -----------------------------------------------------------------------

    #[test]
    fn bt_convergence_default_is_clean() {
        let c = BtConvergence::default();
        assert!(c.is_clean());
        assert_eq!(c.total_irls_iters, 0);
    }

    #[test]
    fn bt_convergence_dirty_when_any_failure_cell_present() {
        let mut c = BtConvergence::default();
        c.non_converged_cells.push((0, 1));
        assert!(!c.is_clean());

        let mut c = BtConvergence::default();
        c.step_halving_exhausted_cells.push((2, 3));
        assert!(!c.is_clean());
    }

    /// Verify the tau-selection invariant: when a fold succeeds (cv_scores
    /// finite for at least one tau), the selection returns Ok and the
    /// convergence object reports zero failed cells. Any subtle break in the
    /// disqualification predicate (e.g. accidental `valid_folds > 0` vs the
    /// new `valid_folds == cv_folds`) would still pass this test, so see the
    /// next test for the failure-path invariant.
    #[test]
    fn select_tau_cv_bt_clean_run_yields_clean_convergence() {
        let n = 200;
        let p = 8;
        let (features, _) = make_qt_data(n, p);
        let phenotype =
            Array1::from_vec((0..n).map(|i| if i % 3 == 0 { 1.0 } else { 0.0 }).collect());
        let offsets = Array1::from_vec(vec![-0.5; n]);
        let tau_grid = generate_tau_grid(p, TraitType::Binary);
        let cv_sizes = vec![40, 40, 40, 40, 40];

        let sel = select_tau_cv_bt(
            &features,
            &phenotype,
            &tau_grid,
            &cv_sizes,
            &offsets,
            "test_clean",
        )
        .unwrap();
        assert!(
            sel.convergence.is_clean(),
            "Healthy synthetic problem must converge on every (tau, fold) cell; \
             got non_converged={} step_halving={}",
            sel.convergence.non_converged_cells.len(),
            sel.convergence.step_halving_exhausted_cells.len()
        );
        assert!(sel.convergence.total_irls_iters > 0);
        for &score in &sel.cv_scores {
            assert!(
                score.is_finite(),
                "Clean run must produce finite scores for every tau (none disqualified); got NEG_INFINITY"
            );
        }
    }

    /// All-tau-failing path: `select_tau_cv_bt` must surface
    /// `WgrError::NotConverged`, never silently return Ok with zero alpha.
    /// We construct a degenerate problem where IRLS cannot make progress:
    /// all-zero phenotype + all-zero offsets means the score vector is
    /// driven by Wᵀ(y - 0.5) which the L0 features cannot match for any tau,
    /// guaranteeing the saturation regime that triggers convergence failure.
    /// Use a tau_grid of one impossibly-tiny tau so the test is fast.
    #[test]
    fn select_tau_cv_bt_promotes_to_err_when_no_tau_survives() {
        // Synthesise a fold-pathological case: extreme imbalance (1 case in 200)
        // with a single tau so small that step-halving cannot keep weights finite.
        let n = 200;
        let p = 4;
        let (features, _) = make_qt_data(n, p);
        let phenotype = Array1::from_vec((0..n).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect());
        // Drive the linear predictor deep into saturation so weights collapse.
        let offsets = Array1::from_vec(vec![-30.0; n]);
        let tau_grid = vec![1e-12_f64];
        let cv_sizes = vec![40, 40, 40, 40, 40];

        let res = select_tau_cv_bt(
            &features,
            &phenotype,
            &tau_grid,
            &cv_sizes,
            &offsets,
            "test_no_converge",
        );
        match res {
            Err(WgrError::NotConverged {
                phenotype_id,
                n_failed_cells,
            }) => {
                assert_eq!(phenotype_id, "test_no_converge");
                assert!(
                    n_failed_cells > 0,
                    "NotConverged must report at least one failed (tau, fold) cell"
                );
            }
            Err(other) => panic!("expected WgrError::NotConverged, got {:?}", other),
            Ok(sel) => panic!(
                "expected NotConverged error, got Ok with cv_scores={:?}",
                sel.cv_scores
            ),
        }
    }

    // -----------------------------------------------------------------------
    // Diagnostic / layout helpers
    // -----------------------------------------------------------------------

    #[test]
    fn tau_to_h2_zero_features_is_nan() {
        assert!(tau_to_h2(1.0, 0, TraitType::Quantitative).is_nan());
        assert!(tau_to_h2(1.0, 0, TraitType::Binary).is_nan());
    }

    #[test]
    fn tau_to_h2_nonpositive_tau_is_one() {
        // tau <= 0 maps to full heritability (h^2 = 1) for both trait types.
        assert_eq!(tau_to_h2(0.0, 10, TraitType::Quantitative), 1.0);
        assert_eq!(tau_to_h2(-5.0, 10, TraitType::Binary), 1.0);
    }

    #[test]
    fn tau_to_h2_inverts_generate_tau_grid() {
        // tau_to_h2 is the documented inverse of generate_tau_grid's h^2 -> tau
        // map, for both trait types (the BT branch carries the 3/pi^2 factor).
        let h2_grid = [0.01, 0.25, 0.5, 0.75, 0.99];
        for &trait_type in &[TraitType::Quantitative, TraitType::Binary] {
            let n_features = 12;
            let grid = generate_tau_grid(n_features, trait_type);
            assert_eq!(grid.len(), h2_grid.len());
            for (k, &h2) in h2_grid.iter().enumerate() {
                let recovered = tau_to_h2(grid[k], n_features, trait_type);
                assert_abs_diff_eq!(recovered, h2, epsilon = 1e-9);
            }
        }
    }

    #[test]
    fn build_block_column_ranges_lays_out_sequential_columns() {
        use crate::loco_generator::Level0BlockSummary;
        let summaries = vec![
            Level0BlockSummary {
                chromosome: "1".to_string(),
                n_features: 3,
                n_snps: 0,
                block_duration_ms: 0,
                phenotype_level0_time_ms: 0,
                gram_matrix_time_ms: 0,
                preprocess_time_ms: 0,
                shared_preprocess_time_ms: 0,
                shared_gram_time_ms: 0,
            },
            Level0BlockSummary {
                chromosome: "2".to_string(),
                n_features: 5,
                n_snps: 0,
                block_duration_ms: 0,
                phenotype_level0_time_ms: 0,
                gram_matrix_time_ms: 0,
                preprocess_time_ms: 0,
                shared_preprocess_time_ms: 0,
                shared_gram_time_ms: 0,
            },
        ];
        let ranges = build_block_column_ranges(&summaries);
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0].chromosome, "1");
        assert_eq!((ranges[0].col_start, ranges[0].col_end), (0, 3));
        assert_eq!(ranges[1].chromosome, "2");
        // Second block starts where the first ended; widths are contiguous.
        assert_eq!((ranges[1].col_start, ranges[1].col_end), (3, 8));
    }
}
