//! Screening pass: find candidate related sample pairs from a random marker
//! subset.
//!
//! We standardize a random subset of QC-passing markers into an in-memory
//! `n × m_screen` matrix `Z` (columns are markers) and approximate the GRM as
//! `A ≈ (1/m_screen)·Z Zᵀ` (in GCTA/SAIGE per-allele units). Any off-diagonal
//! pair `>= cutoff` is retained as a *candidate* for exact refinement.
//!
//! The `O(n²)` pair enumeration is done with **blocked BLAS-3**: the sample
//! axis is tiled into bands of size `band_size`, and band-pairs `(a, b), a >= b`
//! are processed by `rayon`, each computing one `general_mat_mul` block
//! `Z_a Z_bᵀ` and thresholding. This replaces SAIGE's per-pair BLAS-1 `dot`
//! with cache/SIMD-efficient GEMM while keeping memory `O(band·m_screen + band²)`.
//!
//! ## Tiled (scatter/gather) screening
//!
//! For the large-scale tiled path, screening is split across `K` parts by
//! partitioning the lower-triangle band-pair grid (see
//! [`crate::grm::screen_plan`]). The random marker *selection* is
//! part-independent (it depends only on the seed + QC over the shared marker
//! stream), so every part sees the **identical** screen markers; a part then
//! fills `Z` only for the sample bands it touches (a compact `Z` of
//! `#touched_bands · band × m_screen` rather than the full `n × m_screen`) and
//! screens only its own band pairs. The union of parts' candidate pairs is
//! therefore exactly the single-process candidate set.
//!
//! Scaling note: the crate's `sd0 = 2·sqrt(p(1-p))`, so a product of two
//! `sd0`-standardized genotypes is `(x_i-2p)(x_j-2p) / (4·p(1-p))`, whereas the
//! alg-0 per-marker term is `(x_i-2p)(x_j-2p) / (2·p(1-p))` — exactly `×2`. The
//! screen therefore compares `(2/m_screen)·(Z Zᵀ)` against the cutoff.

use std::collections::BTreeMap;

use empiroar_genotype_io::genetic_entity_repo::{BlockMetadata, ParquetGenotypeRepository};
use ndarray::linalg::general_mat_mul;
use ndarray::{s, Array2};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;

use crate::grm::entities::GrmError;
use crate::grm::qc::{passes_qc, GrmQc};
use crate::grm::screen_plan::BandPair;
use crate::normalize::fill_normalized_column;

/// The `sd0`-to-alg-0 per-marker correction. With `sd0 = 2·sqrt(p(1-p))`, a
/// product of two `sd0`-standardized genotypes is `(x-2p)(x-2p)/(4p(1-p))`,
/// while the alg-0 per-marker term is `(x-2p)(x-2p)/(2p(1-p))` — a factor `×2`.
pub(crate) const SD0_TO_ALG0: f64 = 2.0;

/// A candidate related pair, lower triangle (`i > j`), 0-based.
#[derive(Debug, Clone, Copy)]
pub struct CandidatePair {
    pub i: usize,
    pub j: usize,
}

/// Pass 1: enumerate QC-passing marker locators and sample a deterministic
/// subset of up to `num_screen_markers` of them.
///
/// The result is **part-independent**: it depends only on the marker stream,
/// QC, `num_screen_markers`, and `seed`, so every tiled part selects the exact
/// same screen markers. Returns the selected locators sorted by
/// `(block_index, within_block_index)` so each block is filled in one decode.
fn select_screen_locators(
    blocks: &[BlockMetadata],
    n_samples: usize,
    qc: &GrmQc,
    num_screen_markers: usize,
    seed: u64,
) -> Result<Vec<(usize, usize)>, GrmError> {
    let mut locators: Vec<(usize, usize)> = Vec::new();
    for (bi, block) in blocks.iter().enumerate() {
        let variants =
            ParquetGenotypeRepository::process_block_from_metadata(block).map_err(|e| {
                GrmError::Io(format!("failed to load block {}: {e}", block.block_index))
            })?;
        for (wi, v) in variants.iter().enumerate() {
            let stats = crate::normalize::compute_variant_stats(v, n_samples);
            if passes_qc(&stats, qc) {
                locators.push((bi, wi));
            }
        }
    }
    if locators.is_empty() {
        return Err(GrmError::NoVariantsAfterFilter);
    }

    // Sample up to num_screen_markers locators (deterministic given seed).
    let mut rng = StdRng::seed_from_u64(seed);
    let m_screen = num_screen_markers.min(locators.len());
    locators.shuffle(&mut rng);
    locators.truncate(m_screen);
    // Sort by (block, within-block) so each block is filled in one decode.
    locators.sort_unstable();
    Ok(locators)
}

/// Pass 2 (whole-matrix): fill the standardized screen matrix `Z` (`n_rows ×
/// m_screen`) for the given selected `locators`, writing each selected sample
/// row into `row_of(global_sample_index)`. Rows for which `row_of` returns
/// `None` are skipped (used to restrict `Z` to a subset of sample bands).
fn fill_screen_matrix<F>(
    blocks: &[BlockMetadata],
    n_samples: usize,
    locators: &[(usize, usize)],
    n_rows: usize,
    row_of: F,
) -> Result<Array2<f64>, GrmError>
where
    F: Fn(usize) -> Option<usize>,
{
    let m_screen = locators.len();
    let mut z = Array2::<f64>::zeros((n_rows, m_screen));
    // Reused across markers: the full standardized column over all samples. We
    // standardize over ALL samples (the marker's p / sd are estimated over the
    // whole cohort, identical to the whole-matrix path), then scatter only the
    // selected rows into their compact positions in Z.
    let mut scratch = ndarray::Array1::<f64>::zeros(n_samples);
    let mut col = 0usize;
    let mut loc_idx = 0usize;
    for (bi, block) in blocks.iter().enumerate() {
        if loc_idx >= locators.len() || locators[loc_idx].0 != bi {
            continue;
        }
        let variants =
            ParquetGenotypeRepository::process_block_from_metadata(block).map_err(|e| {
                GrmError::Io(format!("failed to load block {}: {e}", block.block_index))
            })?;
        while loc_idx < locators.len() && locators[loc_idx].0 == bi {
            let wi = locators[loc_idx].1;
            let v = &variants[wi];
            let stats = crate::normalize::compute_variant_stats(v, n_samples);
            {
                let mut column = scratch.view_mut();
                fill_normalized_column(&mut column, v, &stats);
            }
            for g in 0..n_samples {
                if let Some(r) = row_of(g) {
                    z[[r, col]] = scratch[g];
                }
            }
            col += 1;
            loc_idx += 1;
        }
    }
    debug_assert_eq!(col, m_screen);
    Ok(z)
}

/// Stream all blocks, keep QC-passing markers, and collect a random subset of
/// up to `num_screen_markers` of them into a standardized `n × m_screen`
/// matrix (whole-matrix path; every sample row filled).
pub fn build_screen_matrix(
    blocks: &[BlockMetadata],
    n_samples: usize,
    qc: &GrmQc,
    num_screen_markers: usize,
    seed: u64,
) -> Result<Array2<f64>, GrmError> {
    let locators = select_screen_locators(blocks, n_samples, qc, num_screen_markers, seed)?;
    fill_screen_matrix(blocks, n_samples, &locators, n_samples, Some)
}

/// A compact screen matrix restricted to a subset of sample bands: `z` holds
/// only the rows of the touched bands, and `global_to_compact` maps a global
/// sample index to its row in `z` (absent => not loaded by this part).
pub struct BandedScreenMatrix {
    /// Compact `#loaded_rows × m_screen` standardized matrix.
    pub z: Array2<f64>,
    /// Band height (last band may be shorter).
    pub band: usize,
    /// Compact row-offset of each touched band, keyed by band index.
    band_compact_offset: BTreeMap<usize, usize>,
}

impl BandedScreenMatrix {
    /// The compact row slice `[start, end)` for band `band_idx`, and the global
    /// row range it corresponds to. Returns `None` if the band is not loaded.
    fn compact_band_range(
        &self,
        band_idx: usize,
        n_samples: usize,
    ) -> Option<(usize, usize, usize)> {
        let &offset = self.band_compact_offset.get(&band_idx)?;
        let g_start = band_idx * self.band;
        let g_end = ((band_idx + 1) * self.band).min(n_samples);
        let rows = g_end - g_start;
        Some((offset, offset + rows, g_start))
    }
}

/// Build a compact screen matrix for the given `touched_bands` only, using the
/// part-independent selected `locators`. Peak memory is
/// `#touched_bands · band · m_screen` rather than `n · m_screen`.
pub fn build_banded_screen_matrix(
    blocks: &[BlockMetadata],
    n_samples: usize,
    qc: &GrmQc,
    num_screen_markers: usize,
    seed: u64,
    band: usize,
    touched_bands: &[usize],
) -> Result<BandedScreenMatrix, GrmError> {
    let band = band.max(1);
    let locators = select_screen_locators(blocks, n_samples, qc, num_screen_markers, seed)?;

    // Assign each touched band a compact row offset, in ascending band order.
    let mut band_compact_offset: BTreeMap<usize, usize> = BTreeMap::new();
    let mut global_to_compact: Vec<Option<usize>> = vec![None; n_samples];
    let mut n_rows = 0usize;
    let mut sorted_bands = touched_bands.to_vec();
    sorted_bands.sort_unstable();
    sorted_bands.dedup();
    for &b in &sorted_bands {
        let g_start = b * band;
        let g_end = ((b + 1) * band).min(n_samples);
        if g_start >= g_end {
            continue;
        }
        band_compact_offset.insert(b, n_rows);
        for (local, g) in (g_start..g_end).enumerate() {
            global_to_compact[g] = Some(n_rows + local);
        }
        n_rows += g_end - g_start;
    }

    let z = fill_screen_matrix(blocks, n_samples, &locators, n_rows, |g| {
        global_to_compact[g]
    })?;

    Ok(BandedScreenMatrix {
        z,
        band,
        band_compact_offset,
    })
}

/// Discover candidate related pairs from the standardized screen matrix `z`
/// (`n × m_screen`). Off-diagonal pairs with approximate relatedness
/// `>= cutoff` are returned (lower triangle, `i > j`).
///
/// Parallelized over sample-band pairs via `rayon`; each band-pair does a
/// single blocked GEMM.
pub fn find_candidate_pairs(z: &Array2<f64>, band_size: usize, cutoff: f64) -> Vec<CandidatePair> {
    let n = z.nrows();
    let m_screen = z.ncols();
    if n == 0 || m_screen == 0 {
        return Vec::new();
    }
    let band = band_size.max(1);
    let inv_m = SD0_TO_ALG0 / m_screen as f64;

    // Enumerate lower-triangular band-pairs (a >= b).
    let n_bands = n.div_ceil(band);
    let mut band_pairs: Vec<(usize, usize)> = Vec::new();
    for a in 0..n_bands {
        for b in 0..=a {
            band_pairs.push((a, b));
        }
    }

    band_pairs
        .par_iter()
        .flat_map_iter(|&(a, b)| {
            if empiroar_core::cancel::is_cancelled() {
                return Vec::new().into_iter();
            }
            let a_start = a * band;
            let a_end = ((a + 1) * band).min(n);
            let b_start = b * band;
            let b_end = ((b + 1) * band).min(n);

            let za = z.slice(s![a_start..a_end, ..]);
            let zb = z.slice(s![b_start..b_end, ..]);
            // block = Za · Zbᵀ  (rows_a × rows_b)
            let mut block = Array2::<f64>::zeros((a_end - a_start, b_end - b_start));
            general_mat_mul(1.0, &za, &zb.t(), 0.0, &mut block);

            let mut local: Vec<CandidatePair> = Vec::new();
            for (ri, gi) in (a_start..a_end).enumerate() {
                for (ci, gj) in (b_start..b_end).enumerate() {
                    // Lower triangle only, strictly off-diagonal.
                    if gi <= gj {
                        continue;
                    }
                    let val = block[[ri, ci]] * inv_m;
                    if val >= cutoff {
                        local.push(CandidatePair { i: gi, j: gj });
                    }
                }
            }
            local.into_iter()
        })
        .collect()
}

/// Discover candidate related pairs for a **single part** of the tiled screen:
/// only the band pairs in `band_pairs` are screened, reading the compact
/// `BandedScreenMatrix` (which holds only the touched bands' rows). Emits the
/// same `CandidatePair`s (global sample indices, lower triangle `i > j`) the
/// whole-matrix `find_candidate_pairs` would emit for those band pairs.
pub fn find_candidate_pairs_for_part(
    banded: &BandedScreenMatrix,
    band_pairs: &[BandPair],
    n_samples: usize,
    cutoff: f64,
) -> Vec<CandidatePair> {
    let m_screen = banded.z.ncols();
    if m_screen == 0 || band_pairs.is_empty() {
        return Vec::new();
    }
    let inv_m = SD0_TO_ALG0 / m_screen as f64;

    band_pairs
        .par_iter()
        .flat_map_iter(|bp| {
            if empiroar_core::cancel::is_cancelled() {
                return Vec::new().into_iter();
            }
            let Some((a_cs, a_ce, a_gstart)) = banded.compact_band_range(bp.a, n_samples) else {
                return Vec::new().into_iter();
            };
            let Some((b_cs, b_ce, b_gstart)) = banded.compact_band_range(bp.b, n_samples) else {
                return Vec::new().into_iter();
            };
            let za = banded.z.slice(s![a_cs..a_ce, ..]);
            let zb = banded.z.slice(s![b_cs..b_ce, ..]);
            let mut block = Array2::<f64>::zeros((a_ce - a_cs, b_ce - b_cs));
            general_mat_mul(1.0, &za, &zb.t(), 0.0, &mut block);

            let mut local: Vec<CandidatePair> = Vec::new();
            for ri in 0..(a_ce - a_cs) {
                let gi = a_gstart + ri;
                for ci in 0..(b_ce - b_cs) {
                    let gj = b_gstart + ci;
                    // Lower triangle only, strictly off-diagonal. The diagonal
                    // band (a == b) still enumerates only gi > gj cells.
                    if gi <= gj {
                        continue;
                    }
                    let val = block[[ri, ci]] * inv_m;
                    if val >= cutoff {
                        local.push(CandidatePair { i: gi, j: gj });
                    }
                }
            }
            local.into_iter()
        })
        .collect()
}
