//! Dense alg-0 GRM path.
//!
//! Materializes the full `n×n` GRM by streaming QC-passing markers and
//! accumulating `G += B Bᵀ` (BLAS GEMM) with the `sd0` normalization, exactly
//! like `gram.rs` but with the alg-0 finalize scaling (`×2/M`). Used for:
//! - full dense output (`compute_mode = Dense`, no cutoff),
//! - the sparse-exactness oracle (threshold the dense matrix to a sparse result).
//!
//! `O(n²·M)` compute and `8n²` bytes of memory; for very large `n` the diagonal
//! block-accumulation still holds the full matrix, so this is the opt-in
//! "I want the whole matrix" mode, not the scalable default.

use empiroar_genotype_io::genetic_entity_repo::{BlockMetadata, ParquetGenotypeRepository};
use ndarray::linalg::general_mat_mul;
use ndarray::Array2;

use crate::grm::entities::{DenseGrmResult, GrmError, SparseGrmEntry, SparseGrmResult};
use crate::grm::qc::{passes_qc, GrmQc};
use crate::grm::screen::SD0_TO_ALG0;
use crate::normalize::{compute_variant_stats, fill_normalized_column};

/// Build the full dense alg-0 GRM over the sample subset.
pub fn build_dense_grm(
    blocks: &[BlockMetadata],
    n_samples: usize,
    qc: &GrmQc,
    set_diagonal_one: bool,
    sample_ids: Vec<String>,
) -> Result<DenseGrmResult, GrmError> {
    if n_samples == 0 {
        return Err(GrmError::InvalidInput("sample subset is empty".to_string()));
    }
    let mut gram = Array2::<f64>::zeros((n_samples, n_samples));
    let mut m_markers = 0usize;

    for block in blocks {
        empiroar_core::cancel::check_cancelled()?;
        let variants =
            ParquetGenotypeRepository::process_block_from_metadata(block).map_err(|e| {
                GrmError::Io(format!("failed to load block {}: {e}", block.block_index))
            })?;

        let mut kept: Vec<(&_, crate::normalize::VariantStats)> =
            Vec::with_capacity(variants.len());
        for v in &variants {
            let stats = compute_variant_stats(v, n_samples);
            if passes_qc(&stats, qc) {
                kept.push((v, stats));
            }
        }
        if kept.is_empty() {
            continue;
        }
        let k_block = kept.len();
        let mut b = Array2::<f64>::zeros((n_samples, k_block));
        for (col, (v, stats)) in kept.iter().enumerate() {
            let mut column = b.column_mut(col);
            fill_normalized_column(&mut column, v, stats);
        }
        // G += B · Bᵀ (sequential accumulation → fixed float order).
        general_mat_mul(1.0, &b, &b.t(), 1.0, &mut gram);
        m_markers += k_block;
    }

    if m_markers == 0 {
        return Err(GrmError::NoVariantsAfterFilter);
    }

    // Finalize: alg-0 = (×2) · G / M.
    let scale = SD0_TO_ALG0 / m_markers as f64;
    gram.mapv_inplace(|v| v * scale);
    if set_diagonal_one {
        for i in 0..n_samples {
            gram[[i, i]] = 1.0;
        }
    }

    Ok(DenseGrmResult {
        gram,
        sample_ids,
        m_markers,
    })
}

/// Threshold a dense GRM into a sparse result: keep off-diagonal entries
/// (lower triangle, `i > j`) with `value >= cutoff`; retain the full diagonal.
pub fn threshold_dense_to_sparse(dense: &DenseGrmResult, cutoff: f64) -> SparseGrmResult {
    let n = dense.gram.nrows();
    let mut entries: Vec<SparseGrmEntry> = Vec::new();
    for i in 0..n {
        for j in 0..i {
            let value = dense.gram[[i, j]];
            if value >= cutoff {
                entries.push(SparseGrmEntry { i, j, value });
            }
        }
    }
    let diagonal: Vec<f64> = (0..n).map(|i| dense.gram[[i, i]]).collect();
    SparseGrmResult {
        entries,
        diagonal,
        sample_ids: dense.sample_ids.clone(),
        m_markers: dense.m_markers,
        cutoff,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::tests::geno;
    use approx::assert_abs_diff_eq;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;

    /// Reference alg-0 GRM: A_jk = (1/M) Σ_i (x-2p)(x-2p)/(2p(1-p)), missing→0.
    fn reference_alg0(variants: &[ETXRoaringGenotype], n: usize, qc: &GrmQc) -> Array2<f64> {
        let mut kept: Vec<(f64, Vec<f64>)> = Vec::new();
        for v in variants {
            let stats = compute_variant_stats(v, n);
            if !passes_qc(&stats, qc) {
                continue;
            }
            let p = stats.mean_gt / 2.0;
            let mut codes = vec![0.0f64; n];
            for i in v.hets.iter() {
                codes[i as usize] = 1.0;
            }
            for i in v.encoded_homs.iter() {
                codes[i as usize] = 2.0;
            }
            for i in v.missings.iter() {
                codes[i as usize] = f64::NAN;
            }
            kept.push((p, codes));
        }
        let m = kept.len();
        let mut g = Array2::<f64>::zeros((n, n));
        for (p, codes) in &kept {
            let denom = 2.0 * p * (1.0 - p);
            let mut z = vec![0.0f64; n];
            for (s, &c) in codes.iter().enumerate() {
                z[s] = if c.is_nan() { 0.0 } else { c - 2.0 * p };
            }
            for i in 0..n {
                for j in 0..n {
                    g[[i, j]] += z[i] * z[j] / denom;
                }
            }
        }
        g.mapv_inplace(|v| v / m as f64);
        g
    }

    /// Densify a variant set in-process (no I/O), mirroring build_dense_grm.
    fn dense_in_process(variants: &[ETXRoaringGenotype], n: usize, qc: &GrmQc) -> Array2<f64> {
        let mut gram = Array2::<f64>::zeros((n, n));
        let mut m = 0usize;
        let mut kept = Vec::new();
        for v in variants {
            let stats = compute_variant_stats(v, n);
            if passes_qc(&stats, qc) {
                kept.push((v, stats));
            }
        }
        let mut b = Array2::<f64>::zeros((n, kept.len()));
        for (col, (v, stats)) in kept.iter().enumerate() {
            let mut column = b.column_mut(col);
            fill_normalized_column(&mut column, v, stats);
            m += 1;
        }
        general_mat_mul(1.0, &b, &b.t(), 1.0, &mut gram);
        let scale = SD0_TO_ALG0 / m as f64;
        gram.mapv_inplace(|v| v * scale);
        gram
    }

    #[test]
    fn dense_alg0_matches_reference_formula() {
        let n = 6;
        // No MAF filter so all polymorphic variants are kept.
        let qc = GrmQc::new(0.0, 1.0, n);
        let variants = vec![
            geno("v1", &[0, 1, 2, 1, 0, 2]),
            geno("v2", &[2, 0, 1, 2, 1, 0]),
            geno("v3", &[1, 2, 0, 1, 2, 1]),
            geno("v4", &[0, 0, 1, 2, 1, 1]),
        ];
        let got = dense_in_process(&variants, n, &qc);
        let expected = reference_alg0(&variants, n, &qc);
        for i in 0..n {
            for j in 0..n {
                assert_abs_diff_eq!(got[[i, j]], expected[[i, j]], epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn threshold_keeps_diagonal_and_above_cutoff_offdiagonals() {
        let n = 3;
        let mut gram = Array2::<f64>::zeros((n, n));
        gram[[0, 0]] = 0.98;
        gram[[1, 1]] = 1.01;
        gram[[2, 2]] = 0.99;
        gram[[1, 0]] = 0.30;
        gram[[0, 1]] = 0.30;
        gram[[2, 0]] = 0.02; // below cutoff
        gram[[0, 2]] = 0.02;
        gram[[2, 1]] = 0.10;
        gram[[1, 2]] = 0.10;
        let dense = DenseGrmResult {
            gram,
            sample_ids: vec!["a".into(), "b".into(), "c".into()],
            m_markers: 100,
        };
        let sparse = threshold_dense_to_sparse(&dense, 0.05);
        // Diagonal fully retained.
        assert_eq!(sparse.diagonal.len(), 3);
        assert_abs_diff_eq!(sparse.diagonal[1], 1.01, epsilon = 1e-12);
        // Off-diagonal: (1,0)=0.30 and (2,1)=0.10 kept; (2,0)=0.02 dropped.
        assert_eq!(sparse.entries.len(), 2);
        assert!(sparse
            .entries
            .iter()
            .any(|e| e.i == 1 && e.j == 0 && (e.value - 0.30).abs() < 1e-12));
        assert!(sparse
            .entries
            .iter()
            .any(|e| e.i == 2 && e.j == 1 && (e.value - 0.10).abs() < 1e-12));
        assert!(!sparse.entries.iter().any(|e| e.i == 2 && e.j == 0));
    }
}
