//! Refinement pass: recompute the exact alg-0 GRM for candidate pairs.
//!
//! Given the candidate related pairs from the screen, we stream **all**
//! QC-passing markers in plan order and accumulate the exact standardized
//! product for each candidate pair, plus the self-relatedness (diagonal) for
//! every sample. Because the candidate set is a tiny fraction of `n²`, work is
//! `O((#candidate pairs + n)·M)`.
//!
//! Per block we densify the QC-passing markers once into an `n × k_block`
//! matrix `B` (reusing `fill_normalized_column`), then `rayon`-parallelize the
//! per-pair dot-products across pair chunks. Determinism: each pair's sum runs
//! over blocks in fixed plan order and over that block's markers left-to-right;
//! parallelism is across *pairs*, never across a single entry's reduction, so
//! float addition order is fixed run-to-run (the same guarantee `gram.rs`
//! documents).
//!
//! Finalize applies the `sd0`→alg-0 correction (`×2`) and divides by `M`, then
//! re-thresholds off-diagonals at the cutoff.

use empiroar_genotype_io::genetic_entity_repo::{BlockMetadata, ParquetGenotypeRepository};
use ndarray::Array2;
use rayon::prelude::*;

use crate::grm::entities::{GrmError, SparseGrmEntry, SparseGrmResult};
use crate::grm::qc::{passes_qc, GrmQc};
use crate::grm::screen::{CandidatePair, SD0_TO_ALG0};
use crate::normalize::{compute_variant_stats, fill_normalized_column};

/// Chunk size (candidate pairs per rayon task) for the refine accumulation.
const PAIR_CHUNK: usize = 4096;

/// A refined sparse GRM for one tiled part: the retained off-diagonal entries
/// for this part's candidate pairs, plus the diagonal cells for the sample rows
/// this part owns (`diagonal_rows[k]` is the global sample index of
/// `diagonal_values[k]`). Values are finalized alg-0 units, bit-identical to
/// what the whole-matrix refine would produce for the same cells.
#[derive(Debug, Clone)]
pub struct RefinedPart {
    /// Retained off-diagonal entries (`i > j`, `value >= cutoff`), sorted by
    /// `(i, j)`.
    pub entries: Vec<SparseGrmEntry>,
    /// Global sample indices whose diagonal this part owns, ascending.
    pub diagonal_rows: Vec<usize>,
    /// Diagonal (self-relatedness) value for each row in `diagonal_rows`.
    pub diagonal_values: Vec<f64>,
    /// Number of QC-passing markers used (`M`).
    pub m_markers: usize,
}

/// Recompute exact alg-0 GRM values for `candidates` (plus the full diagonal)
/// by streaming all QC-passing markers, then finalize and re-threshold.
pub fn refine_candidates(
    blocks: &[BlockMetadata],
    n_samples: usize,
    qc: &GrmQc,
    candidates: &[CandidatePair],
    cutoff: f64,
    set_diagonal_one: bool,
    sample_ids: Vec<String>,
) -> Result<SparseGrmResult, GrmError> {
    // Accumulators (raw sd0 cross-products, pre-finalize).
    let mut pair_sums = vec![0.0f64; candidates.len()];
    let mut diag_sums = vec![0.0f64; n_samples];
    let mut m_markers = 0usize;

    for block in blocks {
        empiroar_core::cancel::check_cancelled()?;
        let variants =
            ParquetGenotypeRepository::process_block_from_metadata(block).map_err(|e| {
                GrmError::Io(format!("failed to load block {}: {e}", block.block_index))
            })?;

        // Densify QC-passing markers for this block.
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

        // Diagonal: sum of squared standardized genotypes over this block's markers.
        diag_sums
            .par_iter_mut()
            .enumerate()
            .for_each(|(s_idx, acc)| {
                if empiroar_core::cancel::is_cancelled() {
                    return;
                }
                let row = b.row(s_idx);
                let mut local = 0.0;
                for &x in row.iter() {
                    local += x * x;
                }
                *acc += local;
            });

        // Candidate off-diagonal pairs: dot product of the two sample rows over
        // this block's markers. Parallelize across pair chunks.
        pair_sums
            .par_chunks_mut(PAIR_CHUNK)
            .enumerate()
            .for_each(|(chunk_idx, sums)| {
                if empiroar_core::cancel::is_cancelled() {
                    return;
                }
                let base = chunk_idx * PAIR_CHUNK;
                for (off, acc) in sums.iter_mut().enumerate() {
                    let pair = candidates[base + off];
                    let ri = b.row(pair.i);
                    let rj = b.row(pair.j);
                    let mut local = 0.0;
                    for c in 0..k_block {
                        local += ri[c] * rj[c];
                    }
                    *acc += local;
                }
            });
        empiroar_core::cancel::check_cancelled()?;

        m_markers += k_block;
    }

    if m_markers == 0 {
        return Err(GrmError::NoVariantsAfterFilter);
    }

    // Finalize: A = (sd0-correction ×2) · sum / M.
    let scale = SD0_TO_ALG0 / m_markers as f64;

    let diagonal: Vec<f64> = if set_diagonal_one {
        vec![1.0; n_samples]
    } else {
        diag_sums.iter().map(|&s| s * scale).collect()
    };

    let mut entries: Vec<SparseGrmEntry> = candidates
        .iter()
        .zip(pair_sums.iter())
        .filter_map(|(pair, &sum)| {
            let value = sum * scale;
            if value >= cutoff {
                Some(SparseGrmEntry {
                    i: pair.i,
                    j: pair.j,
                    value,
                })
            } else {
                None
            }
        })
        .collect();
    // Deterministic (i, j) ascending order for all writers.
    entries.sort_unstable_by(|a, b| (a.i, a.j).cmp(&(b.i, b.j)));

    Ok(SparseGrmResult {
        entries,
        diagonal,
        sample_ids,
        m_markers,
        cutoff,
    })
}

/// Refine only a tiled part's local candidate pairs and the diagonal cells for
/// the sample rows this part owns.
///
/// The off-diagonal accumulation is identical to [`refine_candidates`] but over
/// only `candidates` (the part's slice), and the diagonal is accumulated only
/// for `diagonal_rows` (the sample rows in the part's owned diagonal bands).
/// Because the per-marker/per-block reduction order is fixed (blocks in plan
/// order, markers left-to-right, per-pair/per-sample), each retained value is
/// **bit-identical** to what the whole-matrix [`refine_candidates`] produces
/// for the same cell — so the union of parts equals the single-process result.
pub fn refine_candidates_partial(
    blocks: &[BlockMetadata],
    n_samples: usize,
    qc: &GrmQc,
    candidates: &[CandidatePair],
    diagonal_rows: &[usize],
    cutoff: f64,
    set_diagonal_one: bool,
) -> Result<RefinedPart, GrmError> {
    let mut pair_sums = vec![0.0f64; candidates.len()];
    // Diagonal accumulators, one per owned diagonal row (compact).
    let mut diag_sums = vec![0.0f64; diagonal_rows.len()];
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

        // Diagonal: sum of squared standardized genotypes for owned rows only.
        // Same per-sample reduction order as refine_candidates (markers
        // left-to-right, blocks in plan order), so bit-identical per row.
        diag_sums
            .par_iter_mut()
            .zip(diagonal_rows.par_iter())
            .for_each(|(acc, &global_i)| {
                if empiroar_core::cancel::is_cancelled() {
                    return;
                }
                let row = b.row(global_i);
                let mut local = 0.0;
                for &x in row.iter() {
                    local += x * x;
                }
                *acc += local;
            });

        // Candidate off-diagonal pairs for this part.
        pair_sums
            .par_chunks_mut(PAIR_CHUNK)
            .enumerate()
            .for_each(|(chunk_idx, sums)| {
                if empiroar_core::cancel::is_cancelled() {
                    return;
                }
                let base = chunk_idx * PAIR_CHUNK;
                for (off, acc) in sums.iter_mut().enumerate() {
                    let pair = candidates[base + off];
                    let ri = b.row(pair.i);
                    let rj = b.row(pair.j);
                    let mut local = 0.0;
                    for c in 0..k_block {
                        local += ri[c] * rj[c];
                    }
                    *acc += local;
                }
            });
        empiroar_core::cancel::check_cancelled()?;

        m_markers += k_block;
    }

    if m_markers == 0 {
        return Err(GrmError::NoVariantsAfterFilter);
    }

    let scale = SD0_TO_ALG0 / m_markers as f64;

    let diagonal_values: Vec<f64> = if set_diagonal_one {
        vec![1.0; diagonal_rows.len()]
    } else {
        diag_sums.iter().map(|&s| s * scale).collect()
    };

    let mut entries: Vec<SparseGrmEntry> = candidates
        .iter()
        .zip(pair_sums.iter())
        .filter_map(|(pair, &sum)| {
            let value = sum * scale;
            if value >= cutoff {
                Some(SparseGrmEntry {
                    i: pair.i,
                    j: pair.j,
                    value,
                })
            } else {
                None
            }
        })
        .collect();
    entries.sort_unstable_by(|a, b| (a.i, a.j).cmp(&(b.i, b.j)));

    Ok(RefinedPart {
        entries,
        diagonal_rows: diagonal_rows.to_vec(),
        diagonal_values,
        m_markers,
    })
}
