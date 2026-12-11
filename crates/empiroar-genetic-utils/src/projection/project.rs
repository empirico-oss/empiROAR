//! Projection kernel: stream the query dataset and accumulate PC scores.
//!
//! For each query variant that strictly matches a reference loading row, the
//! query genotypes are normalized using the **reference** center/scale
//! (`mean_gt = 2p`, `sd0 = sqrt(mean_gt*(2-mean_gt))` reconstructed from the
//! reference `af`) and projected onto that row's loadings:
//!
//! ```text
//! score[i, :] += gt_norm[i] · loadings_row
//! ```
//!
//! empiroar's stored loadings are exactly Hail's right singular vectors `V`
//! (the `sqrt(2/m_ref)`·`1/s` factors in `loadings.rs` turn `Bᵀ U` into `V`).
//! Hail's `pc_project` uses the *Hail*-normalized genotype
//! `gt_norm_hail = (g − 2p)/sqrt(m_ref·2p(1−p)) = sqrt(2/m_ref)·B`, where `B` is
//! what [`fill_normalized_column`] produces. So the projected score is
//!
//! ```text
//! score[i, :] = sqrt(2/m_ref) · Σ_v  B[i,v] · loadings_row_v
//! ```
//!
//! i.e. the plain `B·loadings` accumulation scaled by `sqrt(2/m_ref)`, where
//! `m_ref` is the reference loading row count. This reproduces the reference PCA
//! scaled scores (`U·diag(s)`) when a dataset is projected onto its own
//! loadings. Missing query genotypes are mean-imputed to `0` by
//! [`fill_normalized_column`], exactly as Hail's key-join + filter does.
//!
//! Per block we build the dense normalized matrix `Bq` (`n_query × n_matched`)
//! and the gathered loadings `L_block` (`n_matched × k`), then accumulate one
//! GEMM `scores += Bq · L_block` — the same idiom Pass B uses for `Bᵀ V`.

use ndarray::{Array2, Axis};

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::{BlockMetadata, ParquetGenotypeRepository};

use crate::entities::PcaError;
use crate::normalize::{fill_normalized_column, stats_from_af, VariantStats};
use crate::projection::reference::ReferenceModel;

/// Result of the streaming projection kernel.
pub struct ProjectionScores {
    /// `n_query_samples × k` projected scores.
    pub scores: Array2<f64>,
    /// Number of reference variants that were matched in the query dataset.
    pub n_variants_used: usize,
}

/// Project query genotypes (planned `blocks`) onto the `reference` model.
pub fn project_blocks(
    blocks: &[BlockMetadata],
    n_query_samples: usize,
    reference: &ReferenceModel,
) -> Result<ProjectionScores, PcaError> {
    let k = reference.k;
    let mut scores = Array2::<f64>::zeros((n_query_samples, k));
    let mut n_variants_used = 0usize;

    // Hail's `pc_project` normalizes by the full reference variant count
    // (`n_variants = loadings.count()`), not the query overlap. `fill_normalized
    // _column` produces `B`; the Hail-normalized genotype is `sqrt(2/m_ref)·B`,
    // so the projected scores carry one global `sqrt(2/m_ref)` factor.
    let m_ref = reference.variant_ids.len();
    if m_ref == 0 {
        return Ok(ProjectionScores {
            scores,
            n_variants_used: 0,
        });
    }
    let global_scale = (2.0 / m_ref as f64).sqrt();

    for block in blocks {
        empiroar_core::cancel::check_cancelled()?;
        let variants = ParquetGenotypeRepository::process_block_from_metadata(block)
            .map_err(|e| PcaError::Io(format!("load query block {}: {e}", block.block_index)))?;

        // Collect the matched variants in this block along with their reference
        // row index and reconstructed reference stats, skipping query variants
        // absent from the reference and reference rows whose af is not strictly
        // polymorphic.
        let mut matched: Vec<(usize, &ETXRoaringGenotype, VariantStats)> = Vec::new();
        for variant in &variants {
            if let Some(&row) = reference.index.get(variant.variant_id.as_str()) {
                if let Some(stats) = stats_from_af(reference.af[row]) {
                    matched.push((row, variant, stats));
                }
            }
        }
        if matched.is_empty() {
            continue;
        }

        let n_matched = matched.len();
        // Bq: n_query × n_matched normalized query genotypes (reference scale).
        let mut bq = Array2::<f64>::zeros((n_query_samples, n_matched));
        // L_block: n_matched × k gathered reference loadings.
        let mut l_block = Array2::<f64>::zeros((n_matched, k));

        for (col_idx, (row, variant, stats)) in matched.iter().enumerate() {
            let mut col = bq.column_mut(col_idx);
            fill_normalized_column(&mut col, variant, stats);
            l_block
                .row_mut(col_idx)
                .assign(&reference.loadings.row(*row));
        }

        // scores += Bq · L_block  (n_query × k)
        let contribution = bq.dot(&l_block);
        scores
            .axis_iter_mut(Axis(0))
            .zip(contribution.axis_iter(Axis(0)))
            .for_each(|(mut s, c)| s += &c);

        n_variants_used += n_matched;
    }

    // Apply the single global Hail normalization factor.
    scores.mapv_inplace(|v| v * global_scale);

    Ok(ProjectionScores {
        scores,
        n_variants_used,
    })
}
