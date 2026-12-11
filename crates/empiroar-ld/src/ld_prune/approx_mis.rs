//! Deterministic parallel priority maximal-independent-set LD-prune engine.
//!
//! Unlike [`super::greedy_lazy`] / [`super::two_phase`] (both PLINK-equivalent
//! on the validation fixtures), this engine computes the **unique priority maximal
//! independent set** over the windowed `r² > T` conflict graph, with
//! priority `(MAF descending, seq ascending)` — the same total order the
//! reference [`super::mis_reference::priority_mis`] uses. The output is
//! therefore **bit-identical to that oracle**, and intentionally NOT
//! byte-identical to the greedy/parallel engines: a true MIS keeps a
//! maximal set, which is typically a few MORE variants than PLINK's
//! order-sensitive sweep (proved by
//! `super::tests::equiv_mis_vs_resolve::long_monotone_chain_disproves_equivalence`).
//!
//! ## Why a separate engine
//!
//! The two-phase parallel engine must build the COMPLETE static conflict
//! graph (no alive-filter) so the sweep converges; that
//! work-amplifies pair evaluations. Giving up kept-set equality lets this
//! engine prune lazily (skip pairs to already-removed neighbors and past a
//! persistent blocker — greedy-level r² work) AND parallelize within a
//! single chromosome, which matters in variant-count mode where there are
//! no physical gaps to split the chromosome on.
//!
//! ## Algorithm (deterministic reservations / Jones–Plassmann)
//!
//! Each variant's fate depends only on its **higher-priority** in-window
//! conflict neighbors: it is KEPT iff none of them is KEPT, REMOVED iff at
//! least one is. We resolve this in rounds. Per round, every still
//! UNDECIDED variant runs a lazy scan over its higher-priority window
//! neighbors (cheap MAF/pos comparisons; r² only for higher-priority
//! candidates), stopping at the first one that is an undecided conflicting
//! neighbor (it becomes a blocker for next round). A variant commits KEPT
//! when its scan exhausts with no kept killer, REMOVED when it finds a
//! kept conflicting higher neighbor.
//!
//! Determinism: the parallel map reads a **frozen** `state` snapshot and
//! only computes per-variant `Decision`s; a serial apply pass (in
//! ascending seq) writes the new states, cluster edges, and union-find
//! links. So the result is independent of thread count and rayon
//! scheduling, and equals the sequential priority sweep.
//!
//! Each pair's r² is computed at most once: a discovered non-edge is
//! passed by the monotone cursor and never revisited; a discovered edge to
//! an undecided neighbor is cached on `pending` (with its r²) until that
//! neighbor is decided. Termination: the highest-priority undecided
//! variant has no undecided higher-priority neighbor, so it is decided
//! every round — at most `N` rounds, typically the (small) depth of the
//! conflict-priority DAG.
//!
//! ## Memory (v1)
//!
//! v1 is in-core per chromosome: the chromosome's prepared variants are
//! held resident plus `O(N)` small per-variant arrays (`state`, `cursor`,
//! `pending`, `lo`, `hi`). Streaming-frontier eviction that would bound this
//! to `O(window)` is not implemented here.

use crate::ld_prune::R2BoundSkip;
use std::collections::VecDeque;
use std::sync::Arc;

use rayon::prelude::*;

use super::kernel::{classify_pair, pair_r2_with_planes, PairCounters};
use super::model::{
    ChromContext, ChromosomePruneResult, ChromosomePruner, PreparedVariant, VariantMeta,
};
use super::pair_rule::{above_threshold, priority_higher};
use super::resolve::{finalize_chromosome, RawClusterEdge, UnionFind};
use super::source::decode_block_range;

/// Per-variant MIS state. Stored as a plain `u8` (not atomic): the
/// parallel map only reads the frozen snapshot, and the serial apply pass
/// is the sole writer, so no synchronization is needed.
const UNDECIDED: u8 = 0;
const KEPT: u8 = 1;
const REMOVED: u8 = 2;

/// Strategy handle. State lives in [`scan_streaming`]; the type itself is
/// just the dispatch tag.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct ApproxMisPruner {
    pub wave_blocks: usize,
}

impl ChromosomePruner for ApproxMisPruner {
    fn prune(&self, ctx: &ChromContext<'_>) -> ChromosomePruneResult {
        let wave_blocks = if self.wave_blocks == 0 {
            // Default wave size: enough to saturate cores, small enough to bound memory.
            // 8 blocks * 4096 variants = ~32k variants resident per wave (+ window).
            8
        } else {
            self.wave_blocks
        }
        .max(1);
        scan_streaming(ctx, wave_blocks)
    }

    fn prefers_outer_parallelism(&self) -> bool {
        // Parallelizes WITHIN a chromosome (per-round par_iter), so the
        // outer cross-chromosome loop stays sequential to avoid rayon
        // oversubscription — same contract as the two-phase engine.
        false
    }
}

/// The decision one undecided variant reaches in a round. Computed in the
/// parallel map from the frozen `state`; applied serially afterwards.
struct Decision {
    seq: usize,
    /// New state after this round: `UNDECIDED` (still blocked), `KEPT`, or
    /// `REMOVED`.
    new_state: u8,
    /// Resumed scan cursor (monotonic, never moves backward).
    new_cursor: usize,
    /// The undecided higher-priority conflicting neighbor this variant is
    /// now waiting on (with its cached r²), or `None`.
    new_pending: Option<(usize, f64)>,
    /// Kept neighbor that removed this variant (valid iff
    /// `new_state == REMOVED`).
    rep: usize,
    rep_r2: f64,
    counters: PairCounters,
    r2_bound_skipped: u64,
}

impl Decision {
    #[inline]
    fn empty(seq: usize) -> Self {
        Self {
            seq,
            new_state: UNDECIDED,
            new_cursor: 0,
            new_pending: None,
            rep: 0,
            rep_r2: 0.0,
            counters: PairCounters::default(),
            r2_bound_skipped: 0,
        }
    }
}

#[inline]
fn window_bounds_meta(
    meta: &[VariantMeta],
    i: usize,
    window_variants: usize,
    window_bp: u64,
) -> (usize, usize) {
    let n = meta.len();
    let pos_i = meta[i].position;
    let lo_target = pos_i.saturating_sub(window_bp);
    let hi_target = pos_i.saturating_add(window_bp);
    // First index with position >= lo_target.
    let lo_pos = meta.partition_point(|m| m.position < lo_target);
    // First index with position > hi_target, minus one = last in-window.
    let hi_pos_excl = meta.partition_point(|m| m.position <= hi_target);
    let hi_pos = hi_pos_excl.saturating_sub(1);

    let lo_count = i.saturating_sub(window_variants);
    let hi_count = (i + window_variants).min(n - 1);

    let lo = lo_pos.max(lo_count);
    let hi = hi_pos.min(hi_count);
    (lo, hi)
}

/// Compute one undecided variant's round decision from the frozen `state`.
#[allow(clippy::too_many_arguments)]
fn decide_one_streaming(
    i: usize,
    state: &[u8],
    cursor: &[usize],
    pending: &[Option<(usize, f64)>],
    resident: &VecDeque<PreparedVariant>,
    resident_offset: usize,
    meta: &[VariantMeta],
    hi: &[usize],
    total_samples: u32,
    r2_threshold: f64,
    r2_bound_skip: R2BoundSkip,
) -> Decision {
    let hi_i = hi[i];
    let mut d = Decision::empty(i);

    // 1. Resolve any pending blocker first (no r² — its r² is cached).
    let mut p = match pending[i] {
        Some((j, r2)) => match state[j] {
            KEPT => {
                // The blocker won: i is removed.
                d.new_state = REMOVED;
                d.new_cursor = j + 1;
                d.rep = j;
                d.rep_r2 = r2;
                return d;
            }
            REMOVED => {
                // Blocker can no longer kill i; resume scanning past it.
                j + 1
            }
            // UNDECIDED: still blocked, nothing to recompute this round.
            _ => {
                d.new_cursor = j;
                d.new_pending = Some((j, r2));
                return d;
            }
        },
        None => cursor[i],
    };

    // 2. Lazy scan over higher-priority in-window neighbors from `p`.
    while p <= hi_i {
        if p == i || !priority_higher(p, meta[p].maf, i, meta[i].maf) {
            // `i` itself, or a lower/equal-priority neighbor: never a
            // constraint. Advance permanently.
            p += 1;
            continue;
        }

        // OPTIMIZATION 1: Skip if neighbor is already REMOVED.
        // A removed neighbor cannot kill i, so we don't need to compute r2.
        if state[p] == REMOVED {
            p += 1;
            continue;
        }

        // OPTIMIZATION 2: genotype r² upper bound.
        let i_pv = &resident[i - resident_offset];
        let p_pv = &resident[p - resident_offset];
        if r2_bound_skip.skips_pair_counted(
            i_pv,
            p_pv,
            total_samples,
            r2_threshold,
            &mut d.counters,
        ) {
            d.r2_bound_skipped += 1;
            p += 1;
            continue;
        }

        // Higher-priority neighbor: compute its r² exactly once.
        let r2 = pair_r2_with_planes(i_pv, p_pv, total_samples);
        d.counters.record(classify_pair(i_pv, p_pv));
        if !above_threshold(r2, r2_threshold) {
            // Non-edge: this neighbor can never constrain i. Advance.
            p += 1;
            continue;
        }
        // An above-threshold higher-priority conflict edge.
        match state[p] {
            REMOVED => {
                // Unreachable due to OPTIMIZATION 1, but kept for completeness.
                p += 1;
                continue;
            }
            KEPT => {
                d.new_state = REMOVED;
                d.new_cursor = p + 1;
                d.rep = p;
                d.rep_r2 = r2;
                return d;
            }
            // UNDECIDED: block on it; recheck next round (r² cached).
            _ => {
                d.new_state = UNDECIDED;
                d.new_cursor = p;
                d.new_pending = Some((p, r2));
                return d;
            }
        }
    }

    // 3. Scan exhausted with no kept killer and no undecided blocker: all
    //    higher-priority conflicting neighbors are removed -> i is kept.
    d.new_state = KEPT;
    d.new_cursor = hi_i + 1;
    d
}

/// Drive the per-chromosome priority-MIS using wave-cache parallel decode
/// and a streaming frontier.
pub(super) fn scan_streaming(ctx: &ChromContext<'_>, wave_blocks: usize) -> ChromosomePruneResult {
    let total_samples = ctx.total_samples_for_ld;
    let n_blocks = ctx.blocks.len();

    let mut wave_lo = 0;
    let mut resident: VecDeque<PreparedVariant> = VecDeque::new();
    let mut resident_offset = 0; // The global seq of resident[0]

    // One allocation for the whole chromosome; every `VariantMeta` appended
    // below shares it.
    let chrom: Arc<str> = Arc::from(ctx.chrom);
    let mut meta: Vec<VariantMeta> = Vec::new();
    let mut state: Vec<u8> = Vec::new();
    let mut cursor: Vec<usize> = Vec::new();
    let mut pending: Vec<Option<(usize, f64)>> = Vec::new();
    let mut lo: Vec<usize> = Vec::new();
    let mut hi: Vec<usize> = Vec::new();

    let mut first_unready = 0;
    let mut undecided: Vec<usize> = Vec::new();

    let mut union = UnionFind::new();
    let mut clusters: Vec<RawClusterEdge> = Vec::new();
    let mut pair_counters = PairCounters::default();
    let mut r2_bound_skipped: u64 = 0;
    let mut rounds: u64 = 0;

    let t_start = std::time::Instant::now();

    while wave_lo < n_blocks {
        let wave_hi = (wave_lo + wave_blocks).min(n_blocks);

        // 1. Parallel Decode
        let per_block = decode_block_range(
            ctx.chrom,
            ctx.blocks,
            wave_lo,
            wave_hi,
            ctx.qc,
            ctx.total_samples_for_ld,
            ctx.allowlist,
            ctx.dense_fast_path_on,
            ctx.pack_gated,
        );

        // 2. Append to resident and global arrays
        for bv in per_block {
            for pv in bv {
                meta.push(VariantMeta {
                    variant_id: pv.genotype.variant_id.clone(),
                    chrom: Arc::clone(&chrom),
                    position: pv.position,
                    maf: pv.maf,
                });
                state.push(UNDECIDED);
                cursor.push(0);
                pending.push(None);
                lo.push(0);
                hi.push(0);
                union.add_node();
                resident.push_back(pv);
            }
        }

        wave_lo = wave_hi;
        let current_n = meta.len();
        let is_last_wave = wave_hi == n_blocks;
        let last_pos = meta.last().map(|m| m.position).unwrap_or(0);

        // 3. Identify Ready Variants
        while first_unready < current_n {
            let pos = meta[first_unready].position;
            let forward_complete = is_last_wave
                || first_unready + ctx.window_variants < current_n
                || last_pos > pos.saturating_add(ctx.window_bp());

            if forward_complete {
                let (l, h) =
                    window_bounds_meta(&meta, first_unready, ctx.window_variants, ctx.window_bp());
                lo[first_unready] = l;
                hi[first_unready] = h;
                cursor[first_unready] = l;
                undecided.push(first_unready);
                first_unready += 1;
            } else {
                break;
            }
        }

        // 4. Run Streaming Rounds
        loop {
            if undecided.is_empty() {
                break;
            }

            rounds += 1;
            let decisions: Vec<Decision> = undecided
                .par_iter()
                .map(|&i| {
                    decide_one_streaming(
                        i,
                        &state,
                        &cursor,
                        &pending,
                        &resident,
                        resident_offset,
                        &meta,
                        &hi,
                        total_samples,
                        ctx.r2_threshold,
                        ctx.r2_bound_skip,
                    )
                })
                .collect();

            let mut made_progress = false;
            let mut next_undecided: Vec<usize> = Vec::new();
            for d in &decisions {
                if cursor[d.seq] != d.new_cursor || pending[d.seq] != d.new_pending {
                    made_progress = true;
                }
                cursor[d.seq] = d.new_cursor;
                pending[d.seq] = d.new_pending;
                pair_counters.merge(&d.counters);
                r2_bound_skipped += d.r2_bound_skipped;
                match d.new_state {
                    KEPT => {
                        state[d.seq] = KEPT;
                        made_progress = true;
                    }
                    REMOVED => {
                        state[d.seq] = REMOVED;
                        union.union_into(d.seq, d.rep);
                        clusters.push(RawClusterEdge {
                            clustered_id: meta[d.seq].variant_id.clone(),
                            r2_at_removal: d.rep_r2,
                        });
                        made_progress = true;
                    }
                    _ => next_undecided.push(d.seq),
                }
            }
            undecided = next_undecided;

            if !made_progress {
                break;
            }
        }

        // 5. Evict Unneeded Genotypes
        let oldest_active_seq = undecided.first().copied().unwrap_or(first_unready);
        if oldest_active_seq < current_n {
            let bound_count = oldest_active_seq.saturating_sub(ctx.window_variants);
            let target_pos = meta[oldest_active_seq]
                .position
                .saturating_sub(ctx.window_bp());
            let bound_pos = meta.partition_point(|m| m.position < target_pos);
            let min_needed_seq = bound_count.max(bound_pos);

            while resident_offset < min_needed_seq {
                resident.pop_front();
                resident_offset += 1;
            }
        }
    }

    let elapsed_ms = t_start.elapsed().as_nanos() as f64 / 1e6;

    let kept_indices: Vec<usize> = state
        .iter()
        .enumerate()
        .filter_map(|(seq, &s)| (s == KEPT).then_some(seq))
        .collect();

    let sparse_pairs = pair_counters
        .comparisons
        .saturating_sub(pair_counters.dense_packed_pairs);

    let n = meta.len();
    log::info!(
        "ld-prune approx_mis chrom={} variants={} comparisons={} r2_bound_skipped={} {} rounds={} dense_packed_pairs={} dense_packed_missing_pairs={} sparse_pairs={} bitset_missing_pairs={} kept={} mis_ms={:.1}",
        ctx.chrom,
        n,
        pair_counters.comparisons,
        r2_bound_skipped,
        pair_counters.bound,
        rounds,
        pair_counters.dense_packed_pairs,
        pair_counters.dense_packed_missing_pairs,
        sparse_pairs,
        pair_counters.bitset_missing_pairs,
        kept_indices.len(),
        elapsed_ms,
    );

    let mut base_stats = crate::ld_prune::ChromosomeStats::default();
    base_stats.input = n;
    base_stats.qc_pass = n;
    base_stats.dense_packed_pairs = pair_counters.dense_packed_pairs;
    base_stats.dense_packed_missing_pairs = pair_counters.dense_packed_missing_pairs;
    base_stats.sparse_pairs = sparse_pairs;
    base_stats.bitset_missing_pairs = pair_counters.bitset_missing_pairs;
    base_stats.rounds = rounds;
    base_stats.r2_bound_skipped = r2_bound_skipped;

    finalize_chromosome(
        ctx.chrom,
        &meta,
        union,
        kept_indices,
        clusters,
        base_stats,
        pair_counters.comparisons,
        0,
    )
}

#[cfg(test)]
pub(super) fn scan_prepared(
    ctx: &ChromContext<'_>,
    source: &mut dyn crate::ld_prune::model::VariantSource,
) -> ChromosomePruneResult {
    let window_bp = ctx.window_bp();
    let total_samples = ctx.total_samples_for_ld;

    // Drain the source fully (v1 in-core residency). meta is kept for
    // finalize; positions/mafs are hot-path copies so the scan never
    // touches the genotype payload for window/priority decisions.
    let mut variants: VecDeque<PreparedVariant> = VecDeque::new();
    let mut meta: Vec<VariantMeta> = Vec::new();
    let chrom: Arc<str> = Arc::from(ctx.chrom);
    while let Some(pv) = source.next_prepared() {
        debug_assert_eq!(
            pv.seq,
            variants.len(),
            "VariantSource must yield monotonic seq"
        );
        meta.push(VariantMeta {
            variant_id: pv.genotype.variant_id.clone(),
            chrom: Arc::clone(&chrom),
            position: pv.position,
            maf: pv.maf,
        });
        variants.push_back(pv);
    }

    let n = variants.len();
    let mut union = UnionFind::new();
    for _ in 0..n {
        union.add_node();
    }

    if n == 0 {
        let base_stats = source.stats();
        return finalize_chromosome(
            ctx.chrom,
            &meta,
            union,
            Vec::new(),
            Vec::new(),
            base_stats,
            0,
            0,
        );
    }

    // Precompute each variant's window bounds once (positions are static).
    let mut lo: Vec<usize> = vec![0; n];
    let mut hi: Vec<usize> = vec![0; n];
    let window_variants = ctx.window_variants;
    (0..n)
        .into_par_iter()
        .map(|i| window_bounds_meta(&meta, i, window_variants, window_bp))
        .collect::<Vec<(usize, usize)>>()
        .into_iter()
        .enumerate()
        .for_each(|(i, (l, h))| {
            lo[i] = l;
            hi[i] = h;
        });

    let mut state: Vec<u8> = vec![UNDECIDED; n];
    // Scan cursors start at each variant's window-left edge.
    let mut cursor: Vec<usize> = lo.clone();
    let mut pending: Vec<Option<(usize, f64)>> = vec![None; n];

    // Undecided worklist, kept in ascending seq order so the serial apply
    // (and thus cluster/union ordering) is deterministic.
    let mut undecided: Vec<usize> = (0..n).collect();

    let mut clusters: Vec<RawClusterEdge> = Vec::new();
    let mut pair_counters = PairCounters::default();
    let mut r2_bound_skipped: u64 = 0;
    let mut rounds: u64 = 0;

    let t_start = std::time::Instant::now();
    while !undecided.is_empty() {
        rounds += 1;
        // Parallel map: read-only over the frozen `state` snapshot.
        let decisions: Vec<Decision> = undecided
            .par_iter()
            .map(|&i| {
                decide_one_streaming(
                    i,
                    &state,
                    &cursor,
                    &pending,
                    &variants,
                    0, // resident_offset is 0 since we drained everything
                    &meta,
                    &hi,
                    total_samples,
                    ctx.r2_threshold,
                    ctx.r2_bound_skip,
                )
            })
            .collect();

        // Serial apply, ascending seq (decisions preserve worklist order):
        // sole writer of state/cursor/pending/clusters/union.
        let mut next_undecided: Vec<usize> = Vec::new();
        for d in &decisions {
            cursor[d.seq] = d.new_cursor;
            pending[d.seq] = d.new_pending;
            pair_counters.merge(&d.counters);
            r2_bound_skipped += d.r2_bound_skipped;
            match d.new_state {
                KEPT => state[d.seq] = KEPT,
                REMOVED => {
                    state[d.seq] = REMOVED;
                    union.union_into(d.seq, d.rep);
                    clusters.push(RawClusterEdge {
                        clustered_id: meta[d.seq].variant_id.clone(),
                        r2_at_removal: d.rep_r2,
                    });
                }
                _ => next_undecided.push(d.seq),
            }
        }
        undecided = next_undecided;
    }
    let elapsed_ms = t_start.elapsed().as_nanos() as f64 / 1e6;

    let kept_indices: Vec<usize> = state
        .iter()
        .enumerate()
        .filter_map(|(seq, &s)| (s == KEPT).then_some(seq))
        .collect();

    let sparse_pairs = pair_counters
        .comparisons
        .saturating_sub(pair_counters.dense_packed_pairs);

    log::info!(
        "ld-prune approx_mis chrom={} variants={} comparisons={} r2_bound_skipped={} {} rounds={} dense_packed_pairs={} dense_packed_missing_pairs={} sparse_pairs={} bitset_missing_pairs={} kept={} mis_ms={:.1}",
        ctx.chrom,
        n,
        pair_counters.comparisons,
        r2_bound_skipped,
        pair_counters.bound,
        rounds,
        pair_counters.dense_packed_pairs,
        pair_counters.dense_packed_missing_pairs,
        sparse_pairs,
        pair_counters.bitset_missing_pairs,
        kept_indices.len(),
        elapsed_ms,
    );

    let mut base_stats = source.stats();
    base_stats.dense_packed_pairs = pair_counters.dense_packed_pairs;
    base_stats.dense_packed_missing_pairs = pair_counters.dense_packed_missing_pairs;
    base_stats.sparse_pairs = sparse_pairs;
    base_stats.bitset_missing_pairs = pair_counters.bitset_missing_pairs;
    base_stats.rounds = rounds;
    base_stats.r2_bound_skipped = r2_bound_skipped;

    finalize_chromosome(
        ctx.chrom,
        &meta,
        union,
        kept_indices,
        clusters,
        base_stats,
        pair_counters.comparisons,
        0,
    )
}
