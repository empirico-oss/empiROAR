use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

// Constants for optimization

const BLOCK_SIZE: usize = 64; // Block size for cache optimization

/// Numerically stable scalar sigmoid that preserves endpoint behavior for
/// infinities and propagates NaN inputs.
#[inline(always)]
fn sigmoid_scalar(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    // Keep exact saturation at extreme finite tails expected by tests and
    // downstream guards.
    if x <= -700.0 {
        return 0.0;
    }
    if x >= 700.0 {
        return 1.0;
    }
    1.0 / (1.0 + (-x).exp())
}

/// Fast sigmoid transform over an Array1.
#[inline]
pub fn sigmoid(x: &Array1<f64>) -> Array1<f64> {
    let n = x.len();
    let mut result = Array1::<f64>::zeros(n);

    if let (Some(x_slice), Some(result_slice)) = (x.as_slice(), result.as_slice_mut()) {
        // Contiguous hot path: one read, one write, one scalar kernel call.
        for i in 0..n {
            result_slice[i] = sigmoid_scalar(x_slice[i]);
        }
    } else {
        // Non-contiguous fallback uses the same scalar kernel.
        for i in 0..n {
            result[i] = sigmoid_scalar(x[i]);
        }
    }

    result
}

/// Optimized matrix-vector multiplication
/// Uses blocking for better cache performance and direct pointer access to avoid bounds checking
#[inline]
pub fn matrix_vector_mul(a: &Array2<f64>, v: &Array1<f64>) -> Array1<f64> {
    let n_rows = a.nrows();
    let n_cols = a.ncols();
    let mut result = Array1::<f64>::zeros(n_rows);

    // Check dimensions
    assert_eq!(n_cols, v.len());

    // Try to get direct memory access for performance
    if let (Some(a_slice), Some(v_slice), Some(result_slice)) =
        (a.as_slice(), v.as_slice(), result.as_slice_mut())
    {
        // Direct memory access with blocking for better cache performance
        const CACHE_BLOCK_SIZE: usize = BLOCK_SIZE;

        // Process in blocks to improve cache locality
        for row_block in (0..n_rows).step_by(CACHE_BLOCK_SIZE) {
            let row_end = (row_block + CACHE_BLOCK_SIZE).min(n_rows);

            for col_block in (0..n_cols).step_by(CACHE_BLOCK_SIZE) {
                let col_end = (col_block + CACHE_BLOCK_SIZE).min(n_cols);

                // Inner block computation with direct memory access
                unsafe {
                    for row in row_block..row_end {
                        let mut sum = 0.0;

                        // Vectorized inner loop
                        for col in col_block..col_end {
                            sum += *a_slice.get_unchecked(row * n_cols + col)
                                * *v_slice.get_unchecked(col);
                        }

                        *result_slice.get_unchecked_mut(row) += sum;
                    }
                }
            }
        }
    } else {
        // Fallback for non-contiguous arrays
        for i in 0..n_rows {
            let mut sum = 0.0;
            for j in 0..n_cols {
                sum += a[[i, j]] * v[j];
            }
            result[i] = sum;
        }
    }

    result
}

/// Optimized matrix-vector multiplication with addition in-place
/// result = result + A * v
#[inline]
pub fn matrix_vector_mul_add_inplace(
    a: &ArrayView2<f64>,
    v: &ArrayView1<f64>,
    result: &mut Array1<f64>,
) {
    let n_rows = a.nrows();
    let n_cols = a.ncols();

    // Check dimensions
    assert_eq!(n_cols, v.len());
    assert_eq!(n_rows, result.len());

    // Try to get direct memory access for performance
    if let (Some(a_slice), Some(v_slice), Some(result_slice)) =
        (a.as_slice(), v.as_slice(), result.as_slice_mut())
    {
        // Direct memory access with blocking for better cache performance
        const CACHE_BLOCK_SIZE: usize = BLOCK_SIZE;

        // Process in blocks to improve cache locality
        for row_block in (0..n_rows).step_by(CACHE_BLOCK_SIZE) {
            let row_end = (row_block + CACHE_BLOCK_SIZE).min(n_rows);

            for col_block in (0..n_cols).step_by(CACHE_BLOCK_SIZE) {
                let col_end = (col_block + CACHE_BLOCK_SIZE).min(n_cols);

                // Inner block computation with direct memory access
                unsafe {
                    for row in row_block..row_end {
                        let mut sum = 0.0;

                        // Vectorized inner loop
                        for col in col_block..col_end {
                            sum += *a_slice.get_unchecked(row * n_cols + col)
                                * *v_slice.get_unchecked(col);
                        }

                        *result_slice.get_unchecked_mut(row) += sum;
                    }
                }
            }
        }
    } else {
        // Fallback for non-contiguous arrays
        for i in 0..n_rows {
            let mut sum = 0.0;
            for j in 0..n_cols {
                sum += a[[i, j]] * v[j];
            }
            result[i] += sum;
        }
    }
}

/// Optimized weight calculation (p * (1 - p))
/// Uses direct memory access with bounds checking elimination
#[inline]
pub fn calculate_weights(p: &Array1<f64>) -> Array1<f64> {
    let n = p.len();
    let mut w = Array1::<f64>::zeros(n);

    // Fast path for contiguous memory
    if let (Some(p_slice), Some(w_slice)) = (p.as_slice(), w.as_slice_mut()) {
        // Use direct pointer manipulation to avoid bounds checking
        unsafe {
            for i in 0..n {
                let pi = *p_slice.get_unchecked(i);
                *w_slice.get_unchecked_mut(i) = (pi * (1.0 - pi)).max(1e-10);
            }
        }
    } else {
        // Fallback for non-contiguous arrays
        for i in 0..n {
            let pi = p[i];
            w[i] = (pi * (1.0 - pi)).max(1e-10);
        }
    }

    w
}
