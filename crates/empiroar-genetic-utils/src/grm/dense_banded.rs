//! Tiled (banded) dense alg-0 GRM path.
//!
//! Computes a horizontal band of the dense GRM — rows `[row_start, row_end)`
//! against **all** `n` columns — without ever materializing the full `n×n`
//! matrix. Streams QC-passing markers block-by-block exactly like
//! [`crate::grm::dense::build_dense_grm`] and accumulates
//! `G_band += B_band · Bᵀ` (BLAS GEMM), where `B` (`n × k_block`) is the full
//! standardized marker block and `B_band` (`band × k_block`) is its band-row
//! slice. `B` is built identically to the whole-matrix path and the
//! per-block/per-column summation order is preserved.
//!
//! Numerical note: a band whose height equals `n` issues the identical
//! `n×k · kᵀ` GEMM as [`crate::grm::dense::build_dense_grm`], so it is
//! **bit-for-bit** equal. A shorter band issues a `band×k · kᵀ` GEMM whose shape
//! differs, and BLAS may select a different kernel/blocking, so values can
//! differ from the whole matrix by a few ULP. That is legitimate
//! floating-point associativity — the mathematical result and the retained
//! (thresholded) cell set are unchanged. The oracle-equivalence tests assert
//! bit-for-bit for the full-band single-part case and a tight tolerance
//! otherwise.
//!
//! Peak memory is `8·band·n` (the band accumulator) plus a transient
//! `8·n·k_block` marker block, versus `8·n²` for the whole matrix.

use empiroar_genotype_io::genetic_entity_repo::{BlockMetadata, ParquetGenotypeRepository};
use ndarray::linalg::general_mat_mul;
use ndarray::{s, Array2};

use crate::grm::band_plan::BandRange;
use crate::grm::entities::GrmError;
use crate::grm::qc::{passes_qc, GrmQc};
use crate::grm::screen::SD0_TO_ALG0;
use crate::normalize::{compute_variant_stats, fill_normalized_column};

/// One computed band of the dense GRM: rows `[row_offset, row_offset + rows())`
/// against all `n` columns, finalized in alg-0 units with the diagonal
/// optionally forced to `1.0`.
#[derive(Debug, Clone)]
pub struct DenseGrmBand {
    /// `band × n` block; `values[[local_i, j]]` is `A[row_offset + local_i, j]`.
    pub values: Array2<f64>,
    /// Global row index of `values` row 0.
    pub row_offset: usize,
    /// Number of QC-passing markers used (`M`), shared across all bands.
    pub m_markers: usize,
}

impl DenseGrmBand {
    /// Number of sample rows in this band.
    pub fn rows(&self) -> usize {
        self.values.nrows()
    }
}

/// Build one band `[band.start, band.end) × [0, n)` of the dense alg-0 GRM.
///
/// `n_samples` is the full column count. The marker stream, QC gate, and
/// normalization are identical to [`crate::grm::dense::build_dense_grm`]; only
/// the accumulator is restricted to the band's rows.
pub fn build_dense_grm_band(
    blocks: &[BlockMetadata],
    n_samples: usize,
    band: BandRange,
    qc: &GrmQc,
    set_diagonal_one: bool,
) -> Result<DenseGrmBand, GrmError> {
    if n_samples == 0 {
        return Err(GrmError::InvalidInput("sample subset is empty".to_string()));
    }
    if band.is_empty() || band.end > n_samples {
        return Err(GrmError::InvalidInput(format!(
            "invalid band [{}, {}) for n_samples={n_samples}",
            band.start, band.end
        )));
    }
    let band_rows = band.len();
    let mut gram = Array2::<f64>::zeros((band_rows, n_samples));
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
        // Build the full standardized block B (n × k_block) exactly as the
        // whole-matrix path does, so the band slice below carries identical
        // floats. Only the band rows participate in the GEMM output.
        let mut b = Array2::<f64>::zeros((n_samples, k_block));
        for (col, (v, stats)) in kept.iter().enumerate() {
            let mut column = b.column_mut(col);
            fill_normalized_column(&mut column, v, stats);
        }
        let b_band = b.slice(s![band.start..band.end, ..]);
        // G_band += B_band · Bᵀ  (band_rows × n). Sequential block accumulation
        // preserves the same float order as build_dense_grm's diagonal path.
        general_mat_mul(1.0, &b_band, &b.t(), 1.0, &mut gram);
        m_markers += k_block;
    }

    if m_markers == 0 {
        return Err(GrmError::NoVariantsAfterFilter);
    }

    // Finalize: alg-0 = (×2) · G / M — identical scaling to build_dense_grm.
    let scale = SD0_TO_ALG0 / m_markers as f64;
    gram.mapv_inplace(|v| v * scale);
    if set_diagonal_one {
        for local_i in 0..band_rows {
            let global_i = band.start + local_i;
            gram[[local_i, global_i]] = 1.0;
        }
    }

    Ok(DenseGrmBand {
        values: gram,
        row_offset: band.start,
        m_markers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grm::band_plan::plan_bands;
    use crate::normalize::tests::geno;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;

    // The band builder streams via `process_block_from_metadata`, which needs
    // real parquet-backed BlockMetadata. Pure in-memory oracle equivalence for
    // the GEMM math is covered here by asserting the band accumulation matches
    // a whole-matrix accumulation done with the same helpers; the end-to-end
    // fixture-backed equivalence lives in the crate integration tests.

    /// Whole-matrix dense GRM computed in-process from a variant list (mirrors
    /// build_dense_grm's math without I/O), used as the oracle here.
    fn whole_matrix_in_process(
        variants: &[ETXRoaringGenotype],
        n: usize,
        qc: &GrmQc,
        set_diagonal_one: bool,
    ) -> Array2<f64> {
        let mut kept = Vec::new();
        for v in variants {
            let stats = compute_variant_stats(v, n);
            if passes_qc(&stats, qc) {
                kept.push((v, stats));
            }
        }
        let m = kept.len();
        let mut b = Array2::<f64>::zeros((n, m));
        for (col, (v, stats)) in kept.iter().enumerate() {
            let mut column = b.column_mut(col);
            fill_normalized_column(&mut column, v, stats);
        }
        let mut gram = Array2::<f64>::zeros((n, n));
        general_mat_mul(1.0, &b, &b.t(), 1.0, &mut gram);
        let scale = SD0_TO_ALG0 / m as f64;
        gram.mapv_inplace(|v| v * scale);
        if set_diagonal_one {
            for i in 0..n {
                gram[[i, i]] = 1.0;
            }
        }
        gram
    }

    /// Band builder using the same in-process math (no I/O), so we can assert
    /// bit-for-bit equivalence of the accumulation against the whole matrix.
    fn band_in_process(
        variants: &[ETXRoaringGenotype],
        n: usize,
        band: BandRange,
        qc: &GrmQc,
        set_diagonal_one: bool,
    ) -> Array2<f64> {
        let mut kept = Vec::new();
        for v in variants {
            let stats = compute_variant_stats(v, n);
            if passes_qc(&stats, qc) {
                kept.push((v, stats));
            }
        }
        let m = kept.len();
        let mut b = Array2::<f64>::zeros((n, m));
        for (col, (v, stats)) in kept.iter().enumerate() {
            let mut column = b.column_mut(col);
            fill_normalized_column(&mut column, v, stats);
        }
        let b_band = b.slice(s![band.start..band.end, ..]);
        let mut gram = Array2::<f64>::zeros((band.len(), n));
        general_mat_mul(1.0, &b_band, &b.t(), 1.0, &mut gram);
        let scale = SD0_TO_ALG0 / m as f64;
        gram.mapv_inplace(|v| v * scale);
        if set_diagonal_one {
            for local_i in 0..band.len() {
                gram[[local_i, band.start + local_i]] = 1.0;
            }
        }
        gram
    }

    /// Single-block accumulation: with one marker block the band slice and the
    /// whole matrix reduce to the same per-column products, so the band rows
    /// match the whole matrix bit-for-bit. (Multi-block runs may differ by a
    /// few ULP from BLAS kernel choice; that path is covered by the
    /// fixture-backed oracle-gate integration tests.)
    #[test]
    fn banded_single_block_accumulation_equals_whole_matrix_rows() {
        let n = 7;
        let qc = GrmQc::new(0.0, 1.0, n);
        let variants = vec![
            geno("v1", &[0, 1, 2, 1, 0, 2, 1]),
            geno("v2", &[2, 0, 1, 2, 1, 0, 0]),
            geno("v3", &[1, 2, 0, 1, 2, 1, 2]),
            geno("v4", &[0, 0, 1, 2, 1, 1, 0]),
        ];

        for set_diag in [false, true] {
            let whole = whole_matrix_in_process(&variants, n, &qc, set_diag);

            // Reconstruct the whole matrix band-by-band across several band
            // sizes and assert exact f64 equality with the oracle rows.
            for &band_rows in &[1usize, 2, 3, n, n + 5] {
                let plan = plan_bands(n, band_rows, None).unwrap();
                for band in plan.bands {
                    let got = band_in_process(&variants, n, band, &qc, set_diag);
                    for local_i in 0..band.len() {
                        let gi = band.start + local_i;
                        for j in 0..n {
                            assert_eq!(
                                got[[local_i, j]].to_bits(),
                                whole[[gi, j]].to_bits(),
                                "mismatch at ({gi},{j}) band={band:?} set_diag={set_diag}"
                            );
                        }
                    }
                }
            }
        }
    }
}
