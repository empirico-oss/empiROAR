//! Decompose the sample×sample Gram into the top-`k` principal components.
//!
//! Both kernels return the same [`Decomposition`]: descending eigenvalues
//! (`= s²`, the squared singular values of Hail's normalized variants×samples
//! matrix), the corresponding unit-norm eigenvector columns `V` (`n × k`), and
//! their square-roots `s`. A deterministic sign convention (largest-magnitude
//! entry of each column forced positive) makes the output reproducible across
//! tools/runs, since PC signs are otherwise arbitrary.

use ndarray::{Array1, Array2};
use ndarray_linalg::{Eigh, QR, UPLO};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

use crate::entities::{PcaError, PcaSolverKind};

/// Top-`k` decomposition of the Gram.
pub struct Decomposition {
    /// Eigenvalues in descending order (`k`).
    pub eigenvalues: Array1<f64>,
    /// Singular values `s = sqrt(eigenvalue)` (`k`).
    pub singular_values: Array1<f64>,
    /// Sign-fixed eigenvector columns `V` (`n × k`).
    pub eigenvectors: Array2<f64>,
}

/// Solve for the top-`k` PCs of the symmetric PSD Gram `g` (`n × n`).
pub fn solve(
    g: &Array2<f64>,
    k: usize,
    solver: PcaSolverKind,
    oversampling: usize,
    q_iterations: usize,
    random_seed: u64,
) -> Result<Decomposition, PcaError> {
    let n = g.nrows();
    if k == 0 {
        return Err(PcaError::InvalidInput("k must be >= 1".to_string()));
    }
    let k_eff = k.min(n);

    let (eigenvalues, eigenvectors) = match solver {
        PcaSolverKind::Exact => solve_exact(g, k_eff)?,
        PcaSolverKind::Randomized => {
            solve_randomized(g, k_eff, oversampling, q_iterations, random_seed)?
        }
    };

    let mut eigenvectors = eigenvectors;
    fix_signs(&mut eigenvectors);
    let singular_values = eigenvalues.mapv(|v| v.max(0.0).sqrt());

    Ok(Decomposition {
        eigenvalues,
        singular_values,
        eigenvectors,
    })
}

/// Exact top-`k` eigenpairs of the symmetric PSD Gram.
///
/// Uses a **truncated** LAPACK `dsyevr` solve (`RANGE='I'`, indices `n-k+1..n`)
/// so only the top `k` eigenpairs are computed — the same approach PLINK2 uses
/// for its exact `--pca` (`plink2_matrix.cc::ExtractEigvecs`). This avoids the
/// O(n³) eigenvector assembly/back-transform for the `n-k` vectors a full
/// `eigh` would compute and then discard. Falls back to the full `eigh` path if
/// the truncated solve is unavailable or fails.
fn solve_exact(g: &Array2<f64>, k: usize) -> Result<(Array1<f64>, Array2<f64>), PcaError> {
    match solve_exact_truncated(g, k) {
        Ok(res) => Ok(res),
        Err(e) => {
            log::warn!("truncated dsyevr solve failed ({e}); falling back to full eigh");
            solve_exact_full(g, k)
        }
    }
}

/// Full symmetric eigendecomposition, keep the top `k` (LAPACK returns
/// ascending eigenvalues, so we read from the high end). Fallback path.
fn solve_exact_full(g: &Array2<f64>, k: usize) -> Result<(Array1<f64>, Array2<f64>), PcaError> {
    let (vals, vecs) = g
        .eigh(UPLO::Upper)
        .map_err(|e| PcaError::ComputationError(format!("eigh failed: {e:?}")))?;
    Ok(take_top_k(&vals, &vecs, k))
}

/// Truncated top-`k` symmetric eigensolve via LAPACK `dsyevr` with an index
/// range. Returns `(eigenvalues_desc, eigenvectors_n_x_k_desc)`.
///
/// The symbol is resolved from the static LAPACK that `ndarray-linalg` already
/// links (intel-mkl-static / openblas-static); we declare the FFI directly,
/// matching the in-repo pattern in `empiroar-wgr` (`dsyrk_`).
fn solve_exact_truncated(
    g: &Array2<f64>,
    k: usize,
) -> Result<(Array1<f64>, Array2<f64>), PcaError> {
    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn dsyevr_(
            jobz: *const u8,
            range: *const u8,
            uplo: *const u8,
            n: *const i32,
            a: *mut f64,
            lda: *const i32,
            vl: *const f64,
            vu: *const f64,
            il: *const i32,
            iu: *const i32,
            abstol: *const f64,
            m: *mut i32,
            w: *mut f64,
            z: *mut f64,
            ldz: *const i32,
            isuppz: *mut i32,
            work: *mut f64,
            lwork: *const i32,
            iwork: *mut i32,
            liwork: *const i32,
            info: *mut i32,
        );
    }

    let n = g.nrows();
    if n == 0 || k == 0 {
        return Err(PcaError::InvalidInput("empty Gram or k=0".to_string()));
    }
    let k = k.min(n);
    let n_i = i32::try_from(n)
        .map_err(|_| PcaError::ComputationError(format!("n={n} exceeds i32 (dsyevr)")))?;

    // dsyevr overwrites the referenced triangle; copy into scratch. The Gram is
    // fully symmetric, so layout (row/col-major) and UPLO are immaterial.
    let mut a: Vec<f64> = g
        .as_standard_layout()
        .as_slice()
        .ok_or_else(|| PcaError::ComputationError("Gram not contiguous".to_string()))?
        .to_vec();

    let jobz = b'V';
    let range = b'I';
    let uplo = b'U';
    let il = (n - k + 1) as i32;
    let iu = n as i32;
    let abstol = -1.0_f64; // LAPACK default tolerance
    let (vl, vu) = (0.0_f64, 0.0_f64); // unused for RANGE='I'
    let ldz = n_i;

    let mut w = vec![0.0_f64; n];
    let mut z = vec![0.0_f64; n * k];
    let mut isuppz = vec![0_i32; 2 * k.max(1)];
    let mut out_m = 0_i32;
    let mut info = 0_i32;

    // Workspace query (lwork = liwork = -1).
    let mut work_query = [0.0_f64; 1];
    let mut iwork_query = [0_i32; 1];
    let neg_one = -1_i32;
    unsafe {
        dsyevr_(
            &jobz,
            &range,
            &uplo,
            &n_i,
            a.as_mut_ptr(),
            &n_i,
            &vl,
            &vu,
            &il,
            &iu,
            &abstol,
            &mut out_m,
            w.as_mut_ptr(),
            z.as_mut_ptr(),
            &ldz,
            isuppz.as_mut_ptr(),
            work_query.as_mut_ptr(),
            &neg_one,
            iwork_query.as_mut_ptr(),
            &neg_one,
            &mut info,
        );
    }
    if info != 0 {
        return Err(PcaError::ComputationError(format!(
            "dsyevr workspace query failed (info={info})"
        )));
    }
    let lwork = work_query[0] as i32;
    let liwork = iwork_query[0];
    let mut work = vec![0.0_f64; lwork.max(1) as usize];
    let mut iwork = vec![0_i32; liwork.max(1) as usize];

    unsafe {
        dsyevr_(
            &jobz,
            &range,
            &uplo,
            &n_i,
            a.as_mut_ptr(),
            &n_i,
            &vl,
            &vu,
            &il,
            &iu,
            &abstol,
            &mut out_m,
            w.as_mut_ptr(),
            z.as_mut_ptr(),
            &ldz,
            isuppz.as_mut_ptr(),
            work.as_mut_ptr(),
            &lwork,
            iwork.as_mut_ptr(),
            &liwork,
            &mut info,
        );
    }
    if info != 0 {
        return Err(PcaError::ComputationError(format!(
            "dsyevr failed (info={info})"
        )));
    }
    if out_m as usize != k {
        return Err(PcaError::ComputationError(format!(
            "dsyevr returned {out_m} eigenpairs, expected {k}"
        )));
    }

    // `w[0..k]` and `z` columns are in ASCENDING eigenvalue order; reverse to
    // descending. `z` is column-major (n × k): column j starts at z[j*n].
    let mut eigenvalues = Array1::<f64>::zeros(k);
    let mut eigenvectors = Array2::<f64>::zeros((n, k));
    for i in 0..k {
        let src = k - 1 - i;
        eigenvalues[i] = w[src].max(0.0);
        let col = &z[src * n..src * n + n];
        for row in 0..n {
            eigenvectors[[row, i]] = col[row];
        }
    }
    Ok((eigenvalues, eigenvectors))
}

/// Randomized (Halko/Blanczos) range-finder on the symmetric PSD Gram.
///
/// One subspace power iteration on `G` corresponds to *two* power iterations on
/// the underlying normalized matrix `M` (since `G = MᵀM`), so `q_iterations`
/// here is "G-units"; document this when comparing tolerances against
/// Hail/plink which count `M`-units.
fn solve_randomized(
    g: &Array2<f64>,
    k: usize,
    oversampling: usize,
    q_iterations: usize,
    random_seed: u64,
) -> Result<(Array1<f64>, Array2<f64>), PcaError> {
    let n = g.nrows();
    let l = (k + oversampling).min(n).max(k);

    // Gaussian test matrix Ω (n × l), seeded for reproducibility.
    let mut rng = StdRng::seed_from_u64(random_seed);
    let mut omega_data = Vec::with_capacity(n * l);
    for _ in 0..(n * l) {
        let v: f64 = rng.sample(StandardNormal);
        omega_data.push(v);
    }
    let omega = Array2::from_shape_vec((n, l), omega_data)
        .map_err(|e| PcaError::ComputationError(format!("omega shape: {e}")))?;

    // Range finder with subspace power iterations: Q ← orth(GⁱΩ).
    let mut y = g.dot(&omega);
    let (mut q, _) = y
        .qr()
        .map_err(|e| PcaError::ComputationError(format!("qr failed: {e:?}")))?;
    for _ in 0..q_iterations {
        y = g.dot(&q);
        let (q_next, _) = y
            .qr()
            .map_err(|e| PcaError::ComputationError(format!("qr failed: {e:?}")))?;
        q = q_next;
    }

    // Project: B = Qᵀ G Q (l × l), eigendecompose, lift back V = Q W.
    let b = q.t().dot(&g.dot(&q));
    let (vals, w) = b
        .eigh(UPLO::Upper)
        .map_err(|e| PcaError::ComputationError(format!("eigh(B) failed: {e:?}")))?;
    let v_full = q.dot(&w);
    Ok(take_top_k(&vals, &v_full, k))
}

/// Given ascending eigenvalues `vals` and their eigenvector columns `vecs`,
/// return the top `k` in descending order. Tiny negative eigenvalues (from
/// round-off on a PSD matrix) are clamped to 0.
pub(crate) fn take_top_k(
    vals: &Array1<f64>,
    vecs: &Array2<f64>,
    k: usize,
) -> (Array1<f64>, Array2<f64>) {
    let total = vals.len();
    let k = k.min(total);
    let n = vecs.nrows();
    let mut top_vals = Array1::<f64>::zeros(k);
    let mut top_vecs = Array2::<f64>::zeros((n, k));
    for i in 0..k {
        let src = total - 1 - i;
        top_vals[i] = vals[src].max(0.0);
        top_vecs.column_mut(i).assign(&vecs.column(src));
    }
    (top_vals, top_vecs)
}

/// Force the largest-magnitude entry of each eigenvector column to be positive.
pub(crate) fn fix_signs(vecs: &mut Array2<f64>) {
    for mut col in vecs.columns_mut() {
        let mut max_abs = 0.0;
        let mut sign = 1.0;
        for &v in col.iter() {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
                sign = if v < 0.0 { -1.0 } else { 1.0 };
            }
        }
        if sign < 0.0 {
            col.mapv_inplace(|v| -v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn exact_rank_one_gram_has_known_decomposition() {
        // G = c cᵀ with c = [3,4]: top eigenvalue 25, eigenvector [0.6,0.8].
        let g = array![[9.0, 12.0], [12.0, 16.0]];
        let d = solve(&g, 1, PcaSolverKind::Exact, 0, 0, 0).unwrap();
        assert_abs_diff_eq!(d.eigenvalues[0], 25.0, epsilon = 1e-9);
        // Sign convention: largest-magnitude entry (0.8) already positive.
        assert_abs_diff_eq!(d.eigenvectors[[0, 0]], 0.6, epsilon = 1e-9);
        assert_abs_diff_eq!(d.eigenvectors[[1, 0]], 0.8, epsilon = 1e-9);
        // Scaled scores = V·s = [3,4].
        let s = d.singular_values[0];
        assert_abs_diff_eq!(d.eigenvectors[[0, 0]] * s, 3.0, epsilon = 1e-9);
        assert_abs_diff_eq!(d.eigenvectors[[1, 0]] * s, 4.0, epsilon = 1e-9);
    }

    /// Build a deterministic SPD Gram `G = A Aᵀ` for testing.
    fn spd_gram(n: usize, p: usize) -> Array2<f64> {
        let mut a = Array2::<f64>::zeros((n, p));
        for i in 0..n {
            for j in 0..p {
                a[[i, j]] = ((i * 7 + j * 13) % 11) as f64 - 5.0;
            }
        }
        a.dot(&a.t())
    }

    #[test]
    fn truncated_dsyevr_matches_full_eigh() {
        let g = spd_gram(15, 9);
        let k = 4;
        let (ev_t, vec_t) = solve_exact_truncated(&g, k).expect("truncated solve");
        let (ev_f, _vec_f) = solve_exact_full(&g, k).expect("full eigh");

        // Eigenvalues agree, descending.
        for j in 0..k {
            assert_abs_diff_eq!(ev_t[j], ev_f[j], epsilon = 1e-9);
        }
        for j in 1..k {
            assert!(ev_t[j - 1] >= ev_t[j] - 1e-12);
        }
        // Each returned pair is a genuine eigenpair: ||G v - λ v|| ~ 0.
        for j in 0..k {
            let v = vec_t.column(j).to_owned();
            let gv = g.dot(&v);
            let resid = (&gv - &(&v * ev_t[j]))
                .iter()
                .map(|x| x * x)
                .sum::<f64>()
                .sqrt();
            assert!(resid < 1e-7, "PC{j} eigenpair residual {resid} too large");
            // Unit-norm eigenvector.
            assert_abs_diff_eq!(v.dot(&v), 1.0, epsilon = 1e-9);
        }
    }

    #[test]
    fn truncated_and_full_exact_paths_give_same_decomposition_via_solve() {
        // Public solve() uses the truncated path; check it lands on the known
        // rank-one answer (same as the full path would).
        let g = array![[9.0, 12.0], [12.0, 16.0]];
        let d = solve(&g, 1, PcaSolverKind::Exact, 0, 0, 0).unwrap();
        assert_abs_diff_eq!(d.eigenvalues[0], 25.0, epsilon = 1e-9);
        assert_abs_diff_eq!(d.eigenvectors[[0, 0]], 0.6, epsilon = 1e-9);
        assert_abs_diff_eq!(d.eigenvectors[[1, 0]], 0.8, epsilon = 1e-9);
    }

    #[test]
    fn randomized_agrees_with_exact_on_top_eigenvalues() {
        let g = spd_gram(12, 8);
        let k = 3;
        let exact = solve(&g, k, PcaSolverKind::Exact, 0, 0, 0).unwrap();
        let rand = solve(&g, k, PcaSolverKind::Randomized, 12, 4, 42).unwrap();
        for j in 0..k {
            let denom = exact.eigenvalues[j].abs().max(1e-9);
            let rel = (exact.eigenvalues[j] - rand.eigenvalues[j]).abs() / denom;
            assert!(
                rel < 1e-3,
                "PC{j}: exact={} randomized={} rel={rel}",
                exact.eigenvalues[j],
                rand.eigenvalues[j]
            );
        }
    }

    #[test]
    fn randomized_is_deterministic_for_a_fixed_seed() {
        let g = spd_gram(10, 6);
        let a = solve(&g, 3, PcaSolverKind::Randomized, 8, 3, 7).unwrap();
        let b = solve(&g, 3, PcaSolverKind::Randomized, 8, 3, 7).unwrap();
        assert_eq!(a.eigenvalues, b.eigenvalues);
        assert_eq!(a.eigenvectors, b.eigenvectors);
    }

    #[test]
    fn eigenvalues_are_returned_in_descending_order() {
        let g = spd_gram(10, 6);
        let d = solve(&g, 4, PcaSolverKind::Exact, 0, 0, 0).unwrap();
        for j in 1..d.eigenvalues.len() {
            assert!(d.eigenvalues[j - 1] >= d.eigenvalues[j] - 1e-12);
        }
    }
}
