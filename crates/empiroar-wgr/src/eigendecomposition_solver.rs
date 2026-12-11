//! Eigendecomposition solver for symmetric matrices.
//!
//! Used by Level 1 quantitative trait CV where a single eigendecomposition
//! is shared across multiple tau values: beta_tau = U (D + tau I)^{-1} U' (X'y).

use crate::entities::WgrError;
use ndarray::{Array1, Array2};
use ndarray_linalg::{Eigh, UPLO};

/// Reusable buffers for eigendecomposition results.
#[derive(Debug)]
pub struct EigenSolverBuffers {
    pub eigenvalues: Array1<f64>,
    pub eigenvectors: Array2<f64>,
}

impl EigenSolverBuffers {
    pub fn new(p: usize) -> Self {
        Self {
            eigenvalues: Array1::zeros(p),
            eigenvectors: Array2::zeros((p, p)),
        }
    }

    #[inline]
    pub fn is_compatible(&self, p: usize) -> bool {
        self.eigenvalues.len() == p && self.eigenvectors.dim() == (p, p)
    }
}

/// Eigendecomposition solver with cached buffers.
///
/// Used by Level 1 quantitative CV where the caller iterates over tau values
/// using the eigenvalues/eigenvectors directly.
#[derive(Debug)]
pub struct EigendecompositionRidgeSolver {
    pub numerical_tolerance: f64,
    pub min_eigenvalue: f64,
    pub cached_buffers: Option<EigenSolverBuffers>,
}

impl EigendecompositionRidgeSolver {
    pub fn new() -> Self {
        Self {
            numerical_tolerance: 1e-12,
            min_eigenvalue: 1e-12,
            cached_buffers: None,
        }
    }

    pub fn ensure_buffers_capacity(&mut self, p: usize) -> Result<(), WgrError> {
        if let Some(ref buffers) = self.cached_buffers {
            if buffers.is_compatible(p) {
                return Ok(());
            }
        }
        self.cached_buffers = Some(EigenSolverBuffers::new(p));
        Ok(())
    }

    /// Eigendecompose a symmetric matrix in-place into the cached buffers.
    ///
    /// After this call, `cached_buffers` contains eigenvalues (with small
    /// negatives clamped to `min_eigenvalue`) and eigenvectors.
    pub fn compute_eigendecomposition_inplace(
        &mut self,
        xtx: &Array2<f64>,
    ) -> Result<(), WgrError> {
        let min_eigenvalue = self.min_eigenvalue;
        let buffers = self.cached_buffers.as_mut().unwrap();

        if xtx.is_standard_layout() {
            buffers.eigenvectors.assign(xtx);
        } else {
            buffers.eigenvectors.assign(&xtx.to_owned());
        }

        let (eigenvals, eigenvecs) = buffers.eigenvectors.eigh(UPLO::Upper).map_err(|e| {
            WgrError::ComputationError(format!("LAPACK eigendecomposition failed: {:?}", e))
        })?;

        buffers.eigenvalues.assign(&eigenvals);
        buffers.eigenvectors.assign(&eigenvecs);

        let max_eigenval = buffers
            .eigenvalues
            .iter()
            .fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        let adaptive_threshold = (max_eigenval * 1e-12).max(min_eigenvalue);
        buffers
            .eigenvalues
            .mapv_inplace(|x| x.max(adaptive_threshold));

        Ok(())
    }
}

impl Default for EigendecompositionRidgeSolver {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::Array;

    #[test]
    fn test_eigendecomposition_basic() {
        let mut solver = EigendecompositionRidgeSolver::new();
        let x = Array::from_shape_vec((3, 2), vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap();
        let xtx = x.t().dot(&x);

        solver.ensure_buffers_capacity(2).unwrap();
        solver.compute_eigendecomposition_inplace(&xtx).unwrap();

        let buffers = solver.cached_buffers.as_ref().unwrap();
        assert_eq!(buffers.eigenvalues.len(), 2);
        assert!(buffers.eigenvalues.iter().all(|&v| v > 0.0));

        // Verify reconstruction: V * D * V' ≈ X'X
        let reconstructed =
            &buffers.eigenvectors * &buffers.eigenvalues.view().insert_axis(ndarray::Axis(0));
        let reconstructed = reconstructed.dot(&buffers.eigenvectors.t());
        for i in 0..2 {
            for j in 0..2 {
                assert_abs_diff_eq!(reconstructed[[i, j]], xtx[[i, j]], epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn test_buffer_reuse() {
        let mut solver = EigendecompositionRidgeSolver::new();
        let xtx = Array2::eye(5) * 2.0;

        solver.ensure_buffers_capacity(5).unwrap();
        solver.compute_eigendecomposition_inplace(&xtx).unwrap();
        assert!(solver.cached_buffers.is_some());

        let xtx2 = Array2::eye(5) * 3.0;
        solver.compute_eigendecomposition_inplace(&xtx2).unwrap();

        let buffers = solver.cached_buffers.as_ref().unwrap();
        for &v in buffers.eigenvalues.iter() {
            assert_abs_diff_eq!(v, 3.0, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_eigenvalue_regularization() {
        let mut solver = EigendecompositionRidgeSolver::new();
        let mut xtx = Array2::eye(3);
        xtx[[2, 2]] = 1e-15; // near-singular

        solver.ensure_buffers_capacity(3).unwrap();
        solver.compute_eigendecomposition_inplace(&xtx).unwrap();

        let buffers = solver.cached_buffers.as_ref().unwrap();

        // Eigenvalues {1e-15, 1.0, 1.0}: the clamp floor is
        // max(max_eigenval * 1e-12, min_eigenvalue) = max(1e-12, 1e-12) = 1e-12,
        // so the near-zero value floors to exactly 1e-12 and the units are
        // preserved. Pin the exact values, not merely `>= min_eigenvalue`
        // (which would also pass with no regularization at all).
        let mut sorted: Vec<f64> = buffers.eigenvalues.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(sorted.len(), 3);
        assert_abs_diff_eq!(sorted[0], 1e-12, epsilon = 1e-18);
        assert_abs_diff_eq!(sorted[1], 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(sorted[2], 1.0, epsilon = 1e-12);
    }
}
