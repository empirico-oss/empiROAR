//! Bounded-memory, exact, parallel greedy LD-prune via a wave-scoped
//! shared block cache ([`PruneMode::ParallelTiling`]).
//!
//! ## Why this design
//!
//! The streaming greedy ([`super::greedy_lazy`]) is a left-to-right
//! streaming sweep whose carried state is only the last `W` variants. A
//! cascade probe showed a fresh restart re-converges within ~1.5W
//! (sparse). The earlier per-tile tiling was exact but ~2x slower for two
//! measured reasons: each tile RE-DECODED its halo blocks, and coarse
//! equal-block tiles left a load-imbalance tail (~2 cores for ~70% of the
//! wall). This engine fixes both:
//!
//! - **Waves + shared cache**: process the chromosome in left-to-right
//!   waves. Per wave, decode its resident block range ONCE (in parallel)
//!   into a shared buffer; all sub-tiles in the wave BORROW slices of it
//!   (no per-tile re-decode; only the ~2*halo cross-wave overlap is
//!   re-decoded -- negligible).
//! - **Fine sub-tiles + work-stealing**: each wave is split into many
//!   small sub-tiles run via `par_iter`; rayon work-stealing balances the
//!   dense vs sparse sub-tiles across cores, removing the imbalance tail.
//! - **Bounded memory**: only one wave window of decoded genotypes is
//!   resident (`prune_wave_blocks` is the memory knob) -> WGS-safe.
//! - **Exact**: each sub-tile runs the exact greedy
//!   ([`super::greedy_lazy::scan_core_slice`]) over its `[interior +- halo]`
//!   slice; a boundary-agreement verification + whole-chromosome fallback
//!   guarantees byte-identical-to-greedy output; a global union-find stitch
//!   reconstructs exact representatives.

use std::collections::HashMap;

use rayon::prelude::*;

use super::greedy_lazy::{self, scan_core_slice};
use super::model::{
    ChromContext, ChromosomePruneResult, ChromosomePruner, PreparedVariant, VariantMeta,
};
use super::resolve::{finalize_chromosome, RawClusterEdge, UnionFind};
use super::source::{decode_block_range, BlockDecodingSource};
use super::ChromosomeStats;

/// Default halo blocks each side when `tile_halo_blocks == 0` (auto). Two
/// 4096-variant blocks cover the forward window plus the cascade for BOTH
/// count mode (W = 1024 variants, fits in <1 block) and kb mode (a 100kb
/// window can span >1 block of dense variants, so 1 block is insufficient
/// and was measured to leave 1 boundary disagreement; 2 blocks is exact).
/// The verifier + whole-chromosome fallback remains the safety net if a
/// pathologically dense region ever needs more.
const DEFAULT_HALO_BLOCKS: usize = 2;

/// Cap on auto wave size: bounds peak resident genotypes to
/// `~(MAX_WAVE_BLOCKS + 2*halo) * 4096` variants regardless of chromosome
/// size. For chromosomes smaller than this, the whole chromosome is one
/// wave (max within-chrom parallelism).
const MAX_WAVE_BLOCKS: usize = 64;

/// Oversubscription factor for sub-tiles per wave: target
/// `~threads * SUBTILE_OVERSUB` sub-tiles so rayon work-stealing balances
/// uneven LD density without excessive boundary overhead.
const SUBTILE_OVERSUB: usize = 4;

/// Strategy handle. Zero fields mean "auto".
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct ParallelTilingPruner {
    pub tile_blocks: usize,
    pub tile_halo_blocks: usize,
    pub wave_blocks: usize,
}

impl ChromosomePruner for ParallelTilingPruner {
    fn prune(&self, ctx: &ChromContext<'_>) -> ChromosomePruneResult {
        let n_blocks = ctx.blocks.len();
        let threads = rayon::current_num_threads().max(1);
        let halo_blocks = if self.tile_halo_blocks == 0 {
            DEFAULT_HALO_BLOCKS
        } else {
            self.tile_halo_blocks
        }
        .max(1);
        // Wave = peak-memory knob; cap auto so big chromosomes stay bounded
        // while small ones run as a single wave.
        let wave_blocks = if self.wave_blocks == 0 {
            n_blocks.min(MAX_WAVE_BLOCKS)
        } else {
            self.wave_blocks
        }
        .max(1);
        // Sub-tile = work-stealing granularity; aim for ~threads*OVERSUB
        // sub-tiles per wave. To prevent pathological halo redundancy on
        // small chromosomes (where 1-block tiles with 2-block halos mean
        // 5x redundant work), we floor the sub-tile size so the interior
        // is at least as large as the halos (bounding redundancy to < 2x).
        let sub_tile_blocks = if self.tile_blocks == 0 {
            let auto = wave_blocks.div_ceil(threads * SUBTILE_OVERSUB);
            auto.max(halo_blocks * 2).max(1)
        } else {
            self.tile_blocks
        }
        .max(1);
        scan_tiled(ctx, wave_blocks, sub_tile_blocks, halo_blocks)
    }

    fn prefers_outer_parallelism(&self) -> bool {
        false
    }
}

/// Exactness fallback / small-chromosome path: one whole-chromosome greedy.
fn whole_chromosome_greedy(ctx: &ChromContext<'_>) -> ChromosomePruneResult {
    let mut source = BlockDecodingSource::new(
        ctx.chrom,
        ctx.blocks,
        ctx.total_samples_for_ld,
        ctx.qc,
        ctx.allowlist,
        ctx.dense_fast_path_on,
        ctx.pack_gated,
    );
    greedy_lazy::scan_prepared(ctx, &mut source)
}

/// One interior variant's decision.
struct InteriorVar {
    meta: VariantMeta,
    kept: bool,
    winner_id: String,
    r2: f64,
}

/// Per sub-tile output: interior decisions (owned by this sub-tile) plus
/// the kept/pruned status of the halo variants this sub-tile computed with
/// a COMPLETE forward window (the only ones reliable enough to cross-check
/// against their owning interior), plus summed diagnostic counters.
struct TileResult {
    interior: Vec<InteriorVar>,
    verify_status: Vec<(String, bool)>,
    comparisons: u64,
    skipped_dead: u64,
    dense_packed_pairs: u64,
    dense_packed_missing_pairs: u64,
    sparse_pairs: u64,
    bitset_missing_pairs: u64,
}

fn scan_tiled(
    ctx: &ChromContext<'_>,
    wave_blocks: usize,
    sub_tile_blocks: usize,
    halo_blocks: usize,
) -> ChromosomePruneResult {
    let n_blocks = ctx.blocks.len();
    // Too few blocks to tile (one sub-tile would cover everything): run the
    // exact greedy directly.
    if n_blocks <= sub_tile_blocks + 2 * halo_blocks {
        return whole_chromosome_greedy(ctx);
    }

    let mut tile_results: Vec<TileResult> = Vec::new();

    // Left-to-right waves; one wave window resident at a time.
    let mut wave_lo = 0usize;
    while wave_lo < n_blocks {
        let wave_hi = (wave_lo + wave_blocks).min(n_blocks);
        let res_lo = wave_lo.saturating_sub(halo_blocks);
        let res_hi = (wave_hi + halo_blocks).min(n_blocks);

        // Decode the wave's resident block range ONCE, in parallel. Only
        // the ~2*halo overlap with the previous wave is re-decoded.
        let per_block = decode_block_range(
            ctx.chrom,
            ctx.blocks,
            res_lo,
            res_hi,
            ctx.qc,
            ctx.total_samples_for_ld,
            ctx.allowlist,
            ctx.dense_fast_path_on,
            ctx.pack_gated,
        );

        // Flatten into a single contiguous resident buffer; record the
        // buffer offset where each resident block starts (+ a sentinel).
        let mut buf: Vec<PreparedVariant> = Vec::new();
        let mut block_off: Vec<usize> = Vec::with_capacity(per_block.len() + 1);
        for bv in per_block {
            block_off.push(buf.len());
            buf.extend(bv);
        }
        block_off.push(buf.len());
        let off = |block: usize| block_off[block - res_lo];

        // Sub-tiles partition the wave interior [wave_lo, wave_hi). Each
        // sub-tile borrows resident[ [s_lo-halo, s_hi+halo) ] and owns
        // positions [block_min_pos[s_lo], block_min_pos[s_hi]).
        let mut subtiles: Vec<(usize, usize)> = Vec::new();
        let mut s = wave_lo;
        while s < wave_hi {
            let s_hi = (s + sub_tile_blocks).min(wave_hi);
            subtiles.push((s, s_hi));
            s = s_hi;
        }

        let buf_ref = &buf;
        let mut wave_results: Vec<TileResult> = subtiles
            .par_iter()
            .map(|&(s_lo, s_hi)| {
                let slice_lo_block = s_lo.saturating_sub(halo_blocks).max(res_lo);
                let slice_hi_block = (s_hi + halo_blocks).min(res_hi);
                let base = off(slice_lo_block);
                let slice = &buf_ref[base..off(slice_hi_block)];
                // Interior = this sub-tile's OWNED blocks, expressed as
                // local slice indices derived from the SAME block offsets
                // used to slice. This is exact regardless of per-block
                // positions, QC drops, or block-metadata min-position (a
                // position-range test would desync from the block-offset
                // slice and was the cause of spurious boundary-verification
                // failures on real data).
                let interior_local_lo = off(s_lo) - base;
                let interior_local_hi = off(s_hi) - base;
                let slice_reaches_chrom_end = slice_hi_block == n_blocks;
                solve_subtile(
                    ctx,
                    slice,
                    interior_local_lo,
                    interior_local_hi,
                    slice_reaches_chrom_end,
                )
            })
            .collect();
        tile_results.append(&mut wave_results);

        // `buf` (the wave's resident genotypes) is dropped here -> bounded.
        wave_lo = wave_hi;
    }

    match stitch(ctx, &tile_results) {
        Some(result) => result,
        None => {
            // LOUD: a fallback means the parallel tiling path did NOT run
            // (we paid for it AND now redo the whole greedy) -> the engine
            // is degraded, not just "still correct". `EMPIROAR_TILING_STRICT=1`
            // turns this into a hard failure so benchmarks/tests cannot be
            // silently fooled into measuring the greedy fallback.
            let msg = format!(
                "ld-prune parallel-tiling: boundary verification FAILED on {} \
                 (halo too small or a tiling bug) -- the parallel path did NOT run; \
                 falling back to whole-chromosome greedy (exact but SLOW: double work)",
                ctx.chrom
            );
            if std::env::var_os("EMPIROAR_TILING_STRICT").is_some() {
                panic!("{msg} [EMPIROAR_TILING_STRICT set]");
            }
            log::warn!("{msg}");
            whole_chromosome_greedy(ctx)
        }
    }
}

/// Run the exact greedy over one sub-tile's borrowed resident slice and
/// extract its interior decisions + the verifiable halo statuses.
/// `interior_local_lo / _hi` are local slice indices delimiting this
/// sub-tile's OWNED variants (the rest of the slice is halo context).
///
/// Verification subtlety: only RIGHT-halo variants (local index >=
/// `interior_local_hi`, so they have deep left context = the whole interior
/// before them) that ALSO have a COMPLETE forward window within the slice
/// are reliable enough to cross-check against their owning interior. A
/// variant in the OUTER strip of the right halo lacks a full forward window
/// (truncated by the slice's right edge), so its fresh-tile decision can
/// legitimately differ from the owner's even though the owner is correct --
/// verifying it caused spurious boundary failures. The cascade probe used
/// the same `complete forward window` criterion (`MEASURE = L - W`).
fn solve_subtile(
    ctx: &ChromContext<'_>,
    slice: &[PreparedVariant],
    interior_local_lo: usize,
    interior_local_hi: usize,
    slice_reaches_chrom_end: bool,
) -> TileResult {
    let scan = scan_core_slice(ctx, slice);

    let r2_by_loser: HashMap<&str, f64> = scan
        .clusters
        .iter()
        .map(|e| (e.clustered_id.as_str(), e.r2_at_removal))
        .collect();

    let n = scan.meta.len();
    let window_variants = ctx.window_variants;
    let window_bp = ctx.window_bp();
    let last_pos = scan.meta.last().map(|m| m.position).unwrap_or(0);
    // A variant at local `s` saw a COMPLETE forward window iff its window
    // terminated INSIDE the slice (count or kb bound reached) or the slice
    // runs to the chromosome end (window naturally truncated for everyone).
    let forward_complete = |s: usize, pos: u64| -> bool {
        slice_reaches_chrom_end
            || s + window_variants <= n - 1
            || last_pos > pos.saturating_add(window_bp)
    };

    let mut interior: Vec<InteriorVar> = Vec::new();
    let mut verify_status: Vec<(String, bool)> = Vec::new();
    for s in 0..n {
        let m = &scan.meta[s];
        let kept = scan.alive[s];
        let is_interior = s >= interior_local_lo && s < interior_local_hi;
        // Right-halo variants with a complete forward window are the only
        // reliable cross-checks (interior is taken as authoritative output).
        if !is_interior && s >= interior_local_hi && forward_complete(s, m.position) {
            verify_status.push((m.variant_id.clone(), kept));
        }
        if !is_interior {
            continue;
        }
        if kept {
            interior.push(InteriorVar {
                meta: m.clone(),
                kept: true,
                winner_id: String::new(),
                r2: 0.0,
            });
        } else {
            let winner_seq = scan.union.immediate_parent(s);
            let winner_id = scan.meta[winner_seq].variant_id.clone();
            let r2 = r2_by_loser
                .get(m.variant_id.as_str())
                .copied()
                .unwrap_or(0.0);
            interior.push(InteriorVar {
                meta: m.clone(),
                kept: false,
                winner_id,
                r2,
            });
        }
    }

    TileResult {
        interior,
        verify_status,
        comparisons: scan.comparisons,
        skipped_dead: scan.skipped_dead,
        dense_packed_pairs: scan.dense_packed_pairs,
        dense_packed_missing_pairs: scan.dense_packed_missing_pairs,
        sparse_pairs: scan.sparse_pairs,
        bitset_missing_pairs: scan.bitset_missing_pairs,
    }
}

/// Verify boundary agreement and stitch sub-tile interiors into the final
/// result. Returns `None` if any sub-tile's halo decision disagrees with
/// the owning interior (insufficient halo) -> caller falls back to greedy.
fn stitch(ctx: &ChromContext<'_>, tiles: &[TileResult]) -> Option<ChromosomePruneResult> {
    let total_interior: usize = tiles.iter().map(|t| t.interior.len()).sum();
    let mut global_meta: Vec<VariantMeta> = Vec::with_capacity(total_interior);
    let mut global_alive: Vec<bool> = Vec::with_capacity(total_interior);
    let mut id2g: HashMap<String, usize> = HashMap::with_capacity(total_interior);
    for t in tiles {
        for iv in &t.interior {
            let g = global_meta.len();
            id2g.insert(iv.meta.variant_id.clone(), g);
            global_meta.push(iv.meta.clone());
            global_alive.push(iv.kept);
        }
    }

    // Verification: every halo variant a sub-tile computed WITH A COMPLETE
    // FORWARD WINDOW (its `verify_status`) must agree with the owning
    // interior decision. Agreement in this reliable overlap zone certifies
    // the halo carried enough context (insufficient halo would diverge here).
    let mut mismatches = 0usize;
    let mut first_example: Option<(String, bool, bool)> = None;
    for t in tiles {
        for (id, kept) in &t.verify_status {
            if let Some(&g) = id2g.get(id) {
                if global_alive[g] != *kept {
                    mismatches += 1;
                    if first_example.is_none() {
                        first_example = Some((id.clone(), *kept, global_alive[g]));
                    }
                }
            }
        }
    }
    if mismatches > 0 {
        if let Some((id, halo_kept, owner_kept)) = first_example {
            log::warn!(
                "ld-prune parallel-tiling verify: {mismatches} boundary disagreements on {}; \
                 first: variant '{id}' halo_kept={halo_kept} owner_kept={owner_kept}",
                ctx.chrom
            );
        }
        return None;
    }

    let mut union = UnionFind::new();
    for _ in 0..global_meta.len() {
        union.add_node();
    }
    let mut clusters: Vec<RawClusterEdge> = Vec::new();
    let (mut comparisons, mut skipped_dead) = (0u64, 0u64);
    let (mut dpp, mut dpmp, mut sp, mut bmp) = (0u64, 0u64, 0u64, 0u64);
    for t in tiles {
        comparisons += t.comparisons;
        skipped_dead += t.skipped_dead;
        dpp += t.dense_packed_pairs;
        dpmp += t.dense_packed_missing_pairs;
        sp += t.sparse_pairs;
        bmp += t.bitset_missing_pairs;
        for iv in &t.interior {
            if iv.kept {
                continue;
            }
            let loser_g = id2g[&iv.meta.variant_id];
            let &winner_g = id2g.get(&iv.winner_id)?;
            union.union_into(loser_g, winner_g);
            clusters.push(RawClusterEdge {
                clustered_id: iv.meta.variant_id.clone(),
                r2_at_removal: iv.r2,
            });
        }
    }

    let kept_indices: Vec<usize> = global_alive
        .iter()
        .enumerate()
        .filter_map(|(g, a)| a.then_some(g))
        .collect();

    // qc_pass == number of QC-passing variants (interiors partition them
    // exactly once). `input` is reported equal (a diagnostic that does not
    // affect the kept/pruned/cluster output).
    let base_stats = ChromosomeStats {
        input: global_meta.len(),
        qc_pass: global_meta.len(),
        dense_packed_pairs: dpp,
        dense_packed_missing_pairs: dpmp,
        sparse_pairs: sp,
        bitset_missing_pairs: bmp,
        ..Default::default()
    };

    log::info!(
        "ld-prune parallel-tiling chrom={} sub_tiles={} qc_pass={} comparisons={} skipped_dead={}",
        ctx.chrom,
        tiles.len(),
        global_meta.len(),
        comparisons,
        skipped_dead,
    );

    Some(finalize_chromosome(
        ctx.chrom,
        &global_meta,
        union,
        kept_indices,
        clusters,
        base_stats,
        comparisons,
        skipped_dead,
    ))
}
