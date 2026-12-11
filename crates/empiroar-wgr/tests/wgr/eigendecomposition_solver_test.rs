//! Tests for eigendecomposition solver (used by Level 1 quantitative CV).

use approx::assert_abs_diff_eq;
use empiroar_wgr::eigendecomposition_solver::{EigenSolverBuffers, EigendecompositionRidgeSolver};
use ndarray::Array2;

#[test]
fn test_eigenvalue_regularization_near_singular() {
    let mut solver = EigendecompositionRidgeSolver::new();
    let mut xtx = Array2::eye(3);
    xtx[[2, 2]] = 1e-15;

    solver.ensure_buffers_capacity(3).unwrap();
    solver.compute_eigendecomposition_inplace(&xtx).unwrap();

    let buffers = solver.cached_buffers.as_ref().unwrap();

    // Input eigenvalues are {1e-15, 1.0, 1.0}. The clamp floor is
    // adaptive_threshold = max(max_eigenval * 1e-12, min_eigenvalue)
    //                     = max(1.0 * 1e-12, 1e-12) = 1e-12.
    // So the near-zero eigenvalue must be floored to exactly 1e-12 while the
    // two unit eigenvalues are preserved untouched. A test that only checks
    // `>= min_eigenvalue` would also pass if every eigenvalue were 1.0 (no
    // regularization) or if the units had been corrupted — this pins both.
    let mut sorted: Vec<f64> = buffers.eigenvalues.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(sorted.len(), 3);
    assert_abs_diff_eq!(sorted[0], 1e-12, epsilon = 1e-18);
    assert_abs_diff_eq!(sorted[1], 1.0, epsilon = 1e-12);
    assert_abs_diff_eq!(sorted[2], 1.0, epsilon = 1e-12);
}

#[test]
fn test_eigensolver_buffers_compatible() {
    let buffers = EigenSolverBuffers::new(10);
    assert!(buffers.is_compatible(10));
    assert!(!buffers.is_compatible(5));
}
