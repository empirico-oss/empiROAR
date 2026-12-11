//! Dense genotype-matrix pool and its hit/miss counters.
//!
//! Checkout and return keep the existing eviction bound: a locked pool of
//! at most two exact-shape matrices, zeroed on checkout.

use ndarray::Array2;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

static MATRIX_MEMORY_POOL: LazyLock<Mutex<Vec<Array2<f64>>>> =
    LazyLock::new(|| Mutex::new(Vec::new()));
static MATRIX_POOL_HIT_COUNT: AtomicU64 = AtomicU64::new(0);
static MATRIX_POOL_MISS_COUNT: AtomicU64 = AtomicU64::new(0);
static MATRIX_POOL_IN_USE_BYTES: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn matrix_bytes(rows: usize, cols: usize) -> u64 {
    rows.saturating_mul(cols)
        .saturating_mul(std::mem::size_of::<f64>()) as u64
}

pub(super) fn get_pooled_matrix(rows: usize, cols: usize) -> Array2<f64> {
    let requested_bytes = matrix_bytes(rows, cols);
    MATRIX_POOL_IN_USE_BYTES.fetch_add(requested_bytes, Ordering::Relaxed);
    if let Ok(mut pool) = MATRIX_MEMORY_POOL.try_lock() {
        if let Some(matrix) = pool.pop() {
            // Check for exact dimension match
            if matrix.nrows() == rows && matrix.ncols() == cols {
                MATRIX_POOL_HIT_COUNT.fetch_add(1, Ordering::Relaxed);
                // Perfect match - zero out and return directly (no clone)
                let mut matrix = matrix;
                matrix.fill(0.0);
                return matrix;
            }
            // Wrong size - return to pool and allocate new
            pool.push(matrix);
        }
    }
    MATRIX_POOL_MISS_COUNT.fetch_add(1, Ordering::Relaxed);
    // Create new matrix if pool empty or wrong size
    Array2::<f64>::zeros((rows, cols))
}

/// MEMORY OPTIMIZATION: Return matrix to pool for reuse
///
/// Returns the matrix to the global pool for reuse by subsequent blocks.
/// Keeps pool size bounded to avoid excessive memory usage.
pub(super) fn return_matrix_to_pool(matrix: Array2<f64>) {
    MATRIX_POOL_IN_USE_BYTES.fetch_sub(
        matrix_bytes(matrix.nrows(), matrix.ncols()),
        Ordering::Relaxed,
    );
    if let Ok(mut pool) = MATRIX_MEMORY_POOL.try_lock() {
        if pool.len() < 2 {
            pool.push(matrix);
        }
        // If pool is full, let matrix get dropped naturally
    }
}
#[inline]
pub(super) fn cached_matrix_pool_bytes(pool: &[Array2<f64>]) -> u64 {
    pool.iter()
        .map(|m| matrix_bytes(m.nrows(), m.ncols()))
        .sum::<u64>()
}

pub(super) fn matrix_pool_in_use_bytes() -> u64 {
    MATRIX_POOL_IN_USE_BYTES.load(Ordering::Relaxed)
}

#[cfg(feature = "otel")]
pub(super) fn matrix_pool_hit_count() -> u64 {
    MATRIX_POOL_HIT_COUNT.load(Ordering::Relaxed)
}

#[cfg(feature = "otel")]
pub(super) fn matrix_pool_miss_count() -> u64 {
    MATRIX_POOL_MISS_COUNT.load(Ordering::Relaxed)
}

pub(super) fn matrix_pool_cached_bytes() -> u64 {
    MATRIX_MEMORY_POOL
        .try_lock()
        .ok()
        .map(|pool| cached_matrix_pool_bytes(&pool))
        .unwrap_or(0)
}
