//! Pass B: per-variant loadings `U = M V S⁻¹`.
//!
//! Re-streams the planned blocks, rebuilds the same `sd0`-normalized block
//! matrix `B` as Pass A, and projects it onto the sample eigenvectors. Because
//! the Hail-normalized `M = sqrt(2/m)·B` (see `gram.rs`), the loading rows are
//!
//! ```text
//! U_block = sqrt(2/m) · (Bᵀ V) · diag(1/s)
//! ```
//!
//! The kept-variant allowlist from Pass A is threaded in so Pass B keeps
//! exactly the same variants in the same order, guaranteeing row alignment.

use std::collections::HashSet;

use empiroar_genotype_io::genetic_entity_repo::{BlockMetadata, ParquetGenotypeRepository};
use ndarray::{Array1, Array2};

use crate::entities::PcaError;
use crate::normalize::{compute_variant_stats, fill_normalized_column, is_polymorphic};

/// Loadings result: `n_variants × k` matrix and the row-aligned variant ids.
pub struct LoadingsOutput {
    pub loadings: Array2<f64>,
    pub variant_ids: Vec<String>,
    /// Row-aligned reference allele frequency `p = mean_gt / 2` for each kept
    /// variant. Persisted alongside the loadings so PC projection can apply the
    /// reference center/scale without re-streaming the reference dataset.
    pub af: Vec<f64>,
}

/// Compute per-variant loadings for the retained variants.
///
/// * `eigenvectors` — sample eigenvectors `V` (`n × k`).
/// * `singular_values` — `s` (`k`); zeros yield zero loadings for that PC.
/// * `m` — post-filter variant count from Pass A (the `sqrt(2/m)` factor).
/// * `allowlist` — kept variant ids from Pass A.
pub fn compute_loadings(
    blocks: &[BlockMetadata],
    n_samples: usize,
    eigenvectors: &Array2<f64>,
    singular_values: &Array1<f64>,
    m: usize,
    allowlist: &[String],
) -> Result<LoadingsOutput, PcaError> {
    let k = eigenvectors.ncols();
    let allow: HashSet<&str> = allowlist.iter().map(|s| s.as_str()).collect();

    // Per-PC scale: sqrt(2/m) / s_j (0 when s_j == 0).
    let global = (2.0 / m as f64).sqrt();
    let mut pc_scale = Array1::<f64>::zeros(k);
    for j in 0..k {
        let s = singular_values[j];
        pc_scale[j] = if s > 0.0 { global / s } else { 0.0 };
    }

    let mut rows: Vec<Array1<f64>> = Vec::with_capacity(allowlist.len());
    let mut variant_ids: Vec<String> = Vec::with_capacity(allowlist.len());
    let mut af: Vec<f64> = Vec::with_capacity(allowlist.len());

    for block in blocks {
        empiroar_core::cancel::check_cancelled()?;
        let variants =
            ParquetGenotypeRepository::process_block_from_metadata(block).map_err(|e| {
                PcaError::Io(format!("failed to load block {}: {e}", block.block_index))
            })?;

        let mut kept = Vec::new();
        for variant in &variants {
            if !allow.contains(variant.variant_id.as_str()) {
                continue;
            }
            let stats = compute_variant_stats(variant, n_samples);
            if is_polymorphic(&stats) {
                kept.push((variant, stats));
            }
        }
        if kept.is_empty() {
            continue;
        }

        let n_kept = kept.len();
        let mut b = Array2::<f64>::zeros((n_samples, n_kept));
        for (col_idx, (variant, stats)) in kept.iter().enumerate() {
            let mut column = b.column_mut(col_idx);
            fill_normalized_column(&mut column, variant, stats);
        }

        // (kept × k) = Bᵀ V, then scale each PC column.
        let mut proj = b.t().dot(eigenvectors);
        for j in 0..k {
            let scale = pc_scale[j];
            proj.column_mut(j).mapv_inplace(|v| v * scale);
        }

        for (row_idx, (variant, stats)) in kept.iter().enumerate() {
            rows.push(proj.row(row_idx).to_owned());
            variant_ids.push(variant.variant_id.clone());
            af.push(stats.mean_gt / 2.0);
        }
    }

    let n_variants = rows.len();
    // Row alignment invariant: Pass B keeps exactly the polymorphic variants
    // from the allowlist, in order, so the three row-aligned outputs must agree.
    debug_assert_eq!(n_variants, variant_ids.len());
    debug_assert_eq!(n_variants, af.len());
    let mut loadings = Array2::<f64>::zeros((n_variants, k));
    for (i, row) in rows.into_iter().enumerate() {
        loadings.row_mut(i).assign(&row);
    }

    Ok(LoadingsOutput {
        loadings,
        variant_ids,
        af,
    })
}
