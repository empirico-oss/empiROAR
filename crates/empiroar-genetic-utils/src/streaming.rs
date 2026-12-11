//! Gram-free **streaming** randomized PCA.
//!
//! The in-memory randomized solver (`solver::solve_randomized`) first forms the
//! `n×n` Gram `G = M Mᵀ` and then iterates `G·Q`. At biobank scale that Gram is
//! infeasible (`8n²` bytes ≈ 1.6 PB at n=450k). This module computes the same
//! decomposition with **`O(n·L)` memory** by never materializing `G`: the
//! operator `M Mᵀ Q` is applied by streaming variant blocks and accumulating
//! `B (Bᵀ Q)` over small densified mini-blocks (BLAS GEMM), exactly the
//! structure Hail's Blanczos PCA uses (`Aᵀ(A·G_i)` per power iteration).
//!
//! Math is identical to `solve_randomized`: same `sd0` normalization
//! (`normalize::fill_normalized_column`) and the same global `G = MMᵀ/(m/2)`
//! Hail factor, applied once at the Rayleigh–Ritz step. Restricted to
//! mean-impute missingness (per-pair needs an `n×n` co-observed matrix, also
//! infeasible at scale).

use empiroar_genotype_io::genetic_entity_repo::{BlockMetadata, ParquetGenotypeRepository};
use ndarray::linalg::general_mat_mul;
use ndarray::Array2;
use ndarray_linalg::{Eigh, QR, UPLO};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;
use rayon::prelude::*;

use crate::entities::PcaError;
use crate::normalize::{compute_variant_stats, fill_normalized_column_uninit, is_polymorphic};
use crate::solver::{fix_signs, take_top_k, Decomposition};

/// Output of the streaming solver — mirrors `gram::GramOutput` so it drops into
/// the same downstream scores / loadings / write path in `run.rs`.
pub struct StreamingOutput {
    pub decomposition: Decomposition,
    pub m: usize,
    pub kept_variant_ids: Vec<String>,
}

/// Global memory budget for the densified mini-blocks `B` (`n × b`, f64) across
/// all workers. `b` is sized so `parallelism · 8 · n · b` stays under this,
/// keeping peak densify memory `O(budget)` regardless of `n` or thread count.
const DENSIFY_BUDGET_BYTES: usize = 512 * 1024 * 1024; // 512 MB

fn densify_chunk_for(n_samples: usize, override_chunk: Option<usize>, parallelism: usize) -> usize {
    if let Some(b) = override_chunk {
        return b.max(1);
    }
    // Split the global budget across concurrent workers so the sum of their
    // densify buffers stays under `DENSIFY_BUDGET_BYTES`.
    let per_worker_budget = DENSIFY_BUDGET_BYTES / parallelism.max(1);
    (per_worker_budget / (8 * n_samples.max(1))).clamp(1, 4096)
}

/// Sequentially accumulate `Y_local += M_range M_rangeᵀ Q` over one contiguous
/// range of blocks (the per-worker unit of the parallel [`apply_mmt`]). Blocks
/// are processed in plan order so the local float-addition order is fixed.
///
/// When `collect_ids` is set, the retained (polymorphic) variant ids are
/// returned in streaming order for this range.
fn apply_mmt_range(
    blocks: &[BlockMetadata],
    q: &Array2<f64>,
    n_samples: usize,
    densify_chunk: usize,
    collect_ids: bool,
    progress: &empiroar_runtime::progress::ProgressReporter,
) -> Result<(Array2<f64>, Vec<String>), PcaError> {
    let l = q.ncols();
    let mut y = Array2::<f64>::zeros((n_samples, l));
    let mut ids: Vec<String> = Vec::new();

    for block in blocks {
        empiroar_core::cancel::check_cancelled()?;
        let variants =
            ParquetGenotypeRepository::process_block_from_metadata(block).map_err(|e| {
                PcaError::Io(format!("failed to load block {}: {e}", block.block_index))
            })?;

        // Select polymorphic variants (stats cached) for this block.
        let mut kept = Vec::with_capacity(variants.len());
        for v in &variants {
            let stats = compute_variant_stats(v, n_samples);
            if is_polymorphic(&stats) {
                if collect_ids {
                    ids.push(v.variant_id.clone());
                }
                kept.push((v, stats));
            }
        }

        // Densify in `densify_chunk`-column sub-blocks; accumulate B·(Bᵀ·Q).
        // Allocate `B` uninitialized and let the filler write every element,
        // skipping the redundant zero-initialization.
        let mut start = 0;
        while start < kept.len() {
            let end = (start + densify_chunk).min(kept.len());
            let width = end - start;
            let mut b_uninit = Array2::<f64>::uninit((n_samples, width));
            for (j, (variant, stats)) in kept[start..end].iter().enumerate() {
                let mut col = b_uninit.column_mut(j);
                fill_normalized_column_uninit(&mut col, variant, stats);
            }
            // SAFETY: every column above is fully written by the filler.
            let b_mat = unsafe { b_uninit.assume_init() };
            let t = b_mat.t().dot(q); // (width × L)
            general_mat_mul(1.0, &b_mat, &t, 1.0, &mut y); // Y_local += B·T
            start = end;
        }
        progress.add(1);
    }
    Ok((y, ids))
}

/// Compute `Y = M Mᵀ Q` (`n × L`) by streaming blocks — never forming `G` and
/// never densifying more than `densify_chunk` variant columns at once.
///
/// Parallelized deterministically: `blocks` is split into `parallelism`
/// contiguous ranges processed on the rayon pool; each range accumulates its
/// own `n × L` partial sequentially in block order, and the partials are summed
/// back in range order. For a fixed `(blocks, parallelism)` the float-addition
/// order is therefore identical run to run.
///
/// When `collect_ids` is set, the retained (polymorphic) variant ids are
/// returned in streaming order (used on the first pass to recover `m` + the
/// loadings allowlist).
fn apply_mmt(
    blocks: &[BlockMetadata],
    q: &Array2<f64>,
    n_samples: usize,
    densify_chunk: usize,
    parallelism: usize,
    collect_ids: bool,
    progress: &empiroar_runtime::progress::ProgressReporter,
) -> Result<(Array2<f64>, Vec<String>), PcaError> {
    let l = q.ncols();
    let parallelism = parallelism.clamp(1, blocks.len().max(1));

    if parallelism <= 1 {
        return apply_mmt_range(blocks, q, n_samples, densify_chunk, collect_ids, progress);
    }

    // Contiguous, deterministic range assignment: `ceil(len / parallelism)`
    // blocks per range yields at most `parallelism` ranges.
    let range_len = blocks.len().div_ceil(parallelism).max(1);
    let partials: Vec<(Array2<f64>, Vec<String>)> = blocks
        .par_chunks(range_len)
        .map(|range| apply_mmt_range(range, q, n_samples, densify_chunk, collect_ids, progress))
        .collect::<Result<Vec<_>, PcaError>>()?;

    // Deterministic ordered reduction over range partials (range order == plan
    // order because `par_chunks` + `collect` preserve index order).
    let mut y = Array2::<f64>::zeros((n_samples, l));
    let mut ids: Vec<String> = Vec::new();
    for (y_local, ids_local) in partials {
        y += &y_local;
        if collect_ids {
            ids.extend(ids_local);
        }
    }
    Ok((y, ids))
}

/// Streaming randomized subspace iteration on `G = M Mᵀ / (m/2)`, returning the
/// top-`k` decomposition. `blocks` are re-streamed (`q_iterations + 2` passes).
pub fn solve_streaming_randomized(
    blocks: &[BlockMetadata],
    n_samples: usize,
    k: usize,
    oversampling: usize,
    q_iterations: usize,
    random_seed: u64,
    densify_chunk: Option<usize>,
    num_threads: usize,
) -> Result<StreamingOutput, PcaError> {
    if n_samples == 0 || k == 0 {
        return Err(PcaError::InvalidInput(
            "streaming PCA needs n_samples>=1 and k>=1".to_string(),
        ));
    }
    let k_eff = k.min(n_samples);
    let l = (k_eff + oversampling).min(n_samples).max(k_eff);
    // Deterministic, bounded parallelism over the block ranges.
    let parallelism = num_threads.clamp(1, blocks.len().max(1));
    let b = densify_chunk_for(n_samples, densify_chunk, parallelism);
    let total_block_passes = (blocks.len() as u64).saturating_mul(q_iterations as u64 + 2);
    let progress = empiroar_runtime::progress::ProgressReporter::new(
        "PCA streaming",
        "block-passes",
        total_block_passes,
        true,
        empiroar_runtime::progress::DEFAULT_PROGRESS_INTERVAL_SECS,
    );

    // Seeded Gaussian test matrix Ω (n × L).
    let mut rng = StdRng::seed_from_u64(random_seed);
    let mut omega = Array2::<f64>::zeros((n_samples, l));
    for v in omega.iter_mut() {
        *v = rng.sample(StandardNormal);
    }

    // First pass: Y = M Mᵀ Ω, and collect kept ids + m.
    let (y, kept_variant_ids) =
        apply_mmt(blocks, &omega, n_samples, b, parallelism, true, &progress)?;
    let m = kept_variant_ids.len();
    if m == 0 {
        return Err(PcaError::NoVariantsAfterFilter);
    }
    let (mut q_mat, _) = y
        .qr()
        .map_err(|e| PcaError::ComputationError(format!("qr failed: {e:?}")))?;

    // Subspace power iterations.
    for _ in 0..q_iterations {
        let (y, _) = apply_mmt(blocks, &q_mat, n_samples, b, parallelism, false, &progress)?;
        let (q_next, _) = y
            .qr()
            .map_err(|e| PcaError::ComputationError(format!("qr failed: {e:?}")))?;
        q_mat = q_next;
    }

    // Rayleigh–Ritz: C = Qᵀ (M Mᵀ Q) / (m/2), then small eigendecomposition.
    let (gq, _) = apply_mmt(blocks, &q_mat, n_samples, b, parallelism, false, &progress)?;
    let mut c = q_mat.t().dot(&gq);
    let denom = m as f64 / 2.0;
    c.mapv_inplace(|x| x / denom);
    let (vals, w) = c
        .eigh(UPLO::Upper)
        .map_err(|e| PcaError::ComputationError(format!("eigh(C) failed: {e:?}")))?;
    let v_full = q_mat.dot(&w);
    let (eigenvalues, mut eigenvectors) = take_top_k(&vals, &v_full, k_eff);
    fix_signs(&mut eigenvectors);
    let singular_values = eigenvalues.mapv(|x| x.max(0.0).sqrt());

    Ok(StreamingOutput {
        decomposition: Decomposition {
            eigenvalues,
            singular_values,
            eigenvectors,
        },
        m,
        kept_variant_ids,
    })
}
