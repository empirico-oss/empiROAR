//! Parallel per-chromosome pruning.
//!
//! Phase 1 builds the complete per-chromosome [`ConflictGraph`] in
//! parallel batches of anchors. Each anchor's forward-edge list is
//! computed independently by a rayon worker: scan in-window predecessors
//! backward, compute `pair_r2` against every one, emit edges where the
//! pair is above threshold. The per-batch results are merged into the
//! graph in seq order.
//!
//! Phase 2 hands the graph to the shared
//! [`super::sweep::resolve_graph`] — the spec-driven origin-walk +
//! resume-cursor + multi-pass-to-fixpoint algorithm. Greedy and parallel
//! modes produce byte-identical output because both feed the same value
//! object into the same algorithm; only Phase 1 differs (parallel
//! batched vs sequential).
//!
//! **No alive-snapshot filter** and **no anchor-death early-exit** in
//! Phase 1: the graph must be complete and static for the resolve to
//! converge to the same MIS choice as the live walk. Edge counts go up
//! by ~25% on chr21, but Phase 2 is O(graph) and effectively free.
//!
//! Memory stays `O(active genobuf + |edges|)`: the windowed genobuf
//! evicts genotypes on BOTH bounds (count OR position), so kb-mode peak
//! RSS is sublinear in chromosome size.

use std::collections::VecDeque;
use std::sync::Arc;

use rayon::prelude::*;

use super::kernel::{classify_pair, pair_r2_with_planes, PairCounters};
use super::model::{
    ChromContext, ChromosomePruneResult, ChromosomePruner, ConflictEdge, ConflictGraph,
    PreparedVariant, VariantMeta, VariantSource,
};
use super::pair_rule::above_threshold;
use super::resolve::finalize_chromosome;
use super::source::build_strategy_source;
use super::sweep::{self, ScanInputs};

/// Fixed default batch size. Decoupled from `window_variants` so kb
/// mode (where `window_variants` is a non-binding sentinel) doesn't
/// degenerate into "the whole chromosome is one batch". A sweep on
/// chr21 showed 128-256 is near-optimal for both modes; 256 keeps each
/// `par_iter` task with plenty of work above scheduling overhead and is
/// comfortably above realistic core counts.
const DEFAULT_BATCH_SIZE: usize = 256;

/// Lower bound on the resolved batch size, including explicit overrides.
const BATCH_SIZE_MIN: usize = 2;

/// Strategy handle. `batch_size = 0` means "auto" (see
/// [`DEFAULT_BATCH_SIZE`]).
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct ParallelTwoPhasePruner {
    pub batch_size: usize,
}

/// Default prefetch policy: one block in flight, one queued, so decode
/// runs ahead of Phase 1 on a background thread.
const PARALLEL_AUTO_PREFETCH_DEPTH: usize = 2;

impl ChromosomePruner for ParallelTwoPhasePruner {
    fn prune(&self, ctx: &ChromContext<'_>) -> ChromosomePruneResult {
        let mut source = build_strategy_source(ctx, PARALLEL_AUTO_PREFETCH_DEPTH);
        scan_prepared(ctx, source.as_mut(), self.resolve_batch_size())
    }

    fn prefers_outer_parallelism(&self) -> bool {
        false
    }
}

impl ParallelTwoPhasePruner {
    fn resolve_batch_size(&self) -> usize {
        if self.batch_size > 0 {
            self.batch_size.max(BATCH_SIZE_MIN)
        } else {
            DEFAULT_BATCH_SIZE
        }
    }
}

/// Drive Phase 1 over an arbitrary [`VariantSource`], then resolve.
/// Crate-visible so in-crate tests can inject synthetic sources.
pub(super) fn scan_prepared(
    ctx: &ChromContext<'_>,
    source: &mut dyn VariantSource,
    batch_size: usize,
) -> ChromosomePruneResult {
    let window_bp = ctx.window_bp();
    // One allocation for the whole chromosome; every `VariantMeta` pushed
    // in the stream loop below shares it.
    let chrom: Arc<str> = Arc::from(ctx.chrom);
    let mut variant_meta: Vec<VariantMeta> = Vec::new();
    let mut graph_edges: Vec<Vec<ConflictEdge>> = Vec::new();
    let mut pair_counters = PairCounters::default();
    let mut r2_bound_skipped: u64 = 0;

    // --- diagnostic phase timers (wall-clock per phase) ---
    // Attribution of where the two-phase engine spends time relative to
    // the lazy fused greedy: stream/decode + meta vs Phase-1 compute
    // (the parallel par_iter) vs graph merge vs Phase-2 resolve. Cheap:
    // timed at batch / phase granularity, not per pair.
    let t_loop_start = std::time::Instant::now();
    let mut phase1_compute_ns: u128 = 0;

    // Genobuf holds prepared genotypes for variants still reachable from
    // some future anchor (per BOTH window bounds). Evicted from the
    // front by [`evict_genobuf_both_bounds`].
    let mut genobuf: VecDeque<PreparedVariant> = VecDeque::new();
    let mut batch_anchors: Vec<usize> = Vec::with_capacity(batch_size);

    while let Some(prepared) = source.next_prepared() {
        let seq = prepared.seq;
        debug_assert_eq!(
            seq,
            variant_meta.len(),
            "VariantSource must yield monotonic seq"
        );
        variant_meta.push(VariantMeta {
            variant_id: prepared.genotype.variant_id.clone(),
            chrom: Arc::clone(&chrom),
            position: prepared.position,
            maf: prepared.maf,
        });
        graph_edges.push(Vec::new());

        let arriving_pos = prepared.position;
        genobuf.push_back(prepared);
        batch_anchors.push(seq);

        if batch_anchors.len() >= batch_size {
            let t = std::time::Instant::now();
            let out = run_phase1_batch(ctx, window_bp, &batch_anchors, &genobuf, &mut graph_edges);
            pair_counters.merge(&out.counters);
            r2_bound_skipped += out.r2_bound_skipped;
            phase1_compute_ns += t.elapsed().as_nanos();
            batch_anchors.clear();
            evict_genobuf_both_bounds(&mut genobuf, ctx, window_bp, seq, arriving_pos);
        }
    }

    if !batch_anchors.is_empty() {
        let t = std::time::Instant::now();
        let out = run_phase1_batch(ctx, window_bp, &batch_anchors, &genobuf, &mut graph_edges);
        pair_counters.merge(&out.counters);
        r2_bound_skipped += out.r2_bound_skipped;
        phase1_compute_ns += t.elapsed().as_nanos();
        batch_anchors.clear();
    }
    drop(genobuf);
    // Stream/decode/meta/genobuf time = whole loop minus Phase-1 compute.
    let stream_ns = t_loop_start
        .elapsed()
        .as_nanos()
        .saturating_sub(phase1_compute_ns);

    // Phase 2a: graph materialization (alloc + scattered edge writes).
    let t_merge = std::time::Instant::now();
    let mut graph = ConflictGraph::with_capacity(variant_meta.len());
    for (anchor_seq, edges) in graph_edges.into_iter().enumerate() {
        for edge in edges {
            graph.push_edge(anchor_seq, edge);
        }
    }
    let merge_ns = t_merge.elapsed().as_nanos();

    // Phase 2b: spec-driven resolve walk over the static graph.
    let t_resolve = std::time::Instant::now();
    let scan = sweep::resolve_graph(&ScanInputs {
        chrom: ctx.chrom,
        graph: &graph,
        variant_meta: &variant_meta,
        window_variants: ctx.window_variants,
        window_bp,
        trace: ctx.trace.clone(),
    });
    let resolve_ns = t_resolve.elapsed().as_nanos();

    let kept_indices: Vec<usize> = scan
        .alive
        .iter()
        .enumerate()
        .filter_map(|(seq, a)| a.then_some(seq))
        .collect();

    let sparse_pairs = pair_counters
        .comparisons
        .saturating_sub(pair_counters.dense_packed_pairs);
    log::debug!(
        "ld-prune two_phase phase-split chrom={} comparisons={} dense_packed_pairs={} dense_packed_missing_pairs={} sparse_pairs={} bitset_missing_pairs={} r2_bound_skipped={} {} stream_ms={:.1} phase1_compute_ms={:.1} merge_ms={:.1} resolve_ms={:.1}",
        ctx.chrom,
        pair_counters.comparisons,
        pair_counters.dense_packed_pairs,
        pair_counters.dense_packed_missing_pairs,
        sparse_pairs,
        pair_counters.bitset_missing_pairs,
        r2_bound_skipped,
        pair_counters.bound,
        stream_ns as f64 / 1e6,
        phase1_compute_ns as f64 / 1e6,
        merge_ns as f64 / 1e6,
        resolve_ns as f64 / 1e6,
    );

    let mut base_stats = source.stats();
    base_stats.dense_packed_pairs = pair_counters.dense_packed_pairs;
    base_stats.dense_packed_missing_pairs = pair_counters.dense_packed_missing_pairs;
    base_stats.sparse_pairs = sparse_pairs;
    base_stats.bitset_missing_pairs = pair_counters.bitset_missing_pairs;
    base_stats.r2_bound_skipped = r2_bound_skipped;

    finalize_chromosome(
        ctx.chrom,
        &variant_meta,
        scan.union,
        kept_indices,
        scan.clusters,
        base_stats,
        pair_counters.comparisons,
        0,
    )
}

/// Phase-1 output for one anchor's predecessor scan.
#[derive(Debug, Default)]
struct Phase1AnchorOut {
    preds: Vec<PerAnchorPredecessor>,
    counters: PairCounters,
    r2_bound_skipped: u64,
}

/// Aggregated Phase-1 batch output.
#[derive(Debug, Default)]
struct Phase1BatchOut {
    counters: PairCounters,
    r2_bound_skipped: u64,
}

/// Compute Phase-1 edges for one batch of anchors in parallel. For each
/// anchor `j`, the worker scans in-window predecessors and emits edges
/// in ascending predecessor-seq order. The merge translates each edge
/// `(predecessor, j, r²)` into a forward graph edge stored under
/// `graph_edges[predecessor]` with `partner_seq = j` — which keeps the
/// per-anchor successor lists ascending in `partner_seq` because `j`
/// advances monotonically across the batch.
///
/// Returns the total number of `pair_r2` evaluations performed. **No
/// alive-filter and no anchor-death early-exit**: the graph must be
/// complete and static for [`sweep::resolve_graph`] to converge to the
/// same MIS choice as the live walk.
fn run_phase1_batch(
    ctx: &ChromContext<'_>,
    window_bp: u64,
    batch_anchors: &[usize],
    genobuf: &VecDeque<PreparedVariant>,
    graph_edges: &mut [Vec<ConflictEdge>],
) -> Phase1BatchOut {
    let buf = genobuf.as_slices();
    let genobuf_first_seq = genobuf.front().map(|p| p.seq).unwrap_or(0);

    let per_anchor: Vec<Phase1AnchorOut> = batch_anchors
        .par_iter()
        .map(|&j_seq| collect_anchor_predecessors(ctx, window_bp, j_seq, genobuf_first_seq, buf))
        .collect();

    let mut out = Phase1BatchOut::default();
    for (j_seq, anchor_out) in batch_anchors.iter().zip(per_anchor.into_iter()) {
        out.counters.merge(&anchor_out.counters);
        out.r2_bound_skipped += anchor_out.r2_bound_skipped;
        for p in anchor_out.preds {
            graph_edges[p.predecessor_seq].push(ConflictEdge {
                partner_seq: *j_seq,
                r2: p.r2,
            });
        }
    }
    out
}

/// One Phase 1 predecessor edge: anchor `j` had this predecessor at
/// `predecessor_seq < j` with above-threshold r². The merge in
/// [`run_phase1_batch`] flips this into the forward-edge form stored
/// in the [`ConflictGraph`].
#[derive(Debug, Clone, Copy)]
struct PerAnchorPredecessor {
    predecessor_seq: usize,
    r2: f64,
}

/// Walk the genobuf backwards from `j_seq - 1` and emit a record for
/// every in-window predecessor whose pair is above threshold. The
/// backwards walk stops at the first out-of-window predecessor (both
/// bounds enforced).
///
/// NO alive-snapshot filter and NO anchor-death early-exit — the graph
/// must include every above-threshold in-window edge, so the downstream
/// [`sweep::resolve_graph`] sees the same conflict graph the live walk
/// would decide over.
fn collect_anchor_predecessors(
    ctx: &ChromContext<'_>,
    window_bp: u64,
    j_seq: usize,
    genobuf_first_seq: usize,
    buf: (&[PreparedVariant], &[PreparedVariant]),
) -> Phase1AnchorOut {
    let (head, tail) = buf;
    let total = head.len() + tail.len();
    debug_assert!(
        j_seq >= genobuf_first_seq,
        "anchor seq must be inside genobuf"
    );
    let j_buf_idx = j_seq - genobuf_first_seq;
    if j_buf_idx >= total {
        return Phase1AnchorOut::default();
    }
    let anchor = genobuf_at(buf, j_buf_idx);
    let mut out = Phase1AnchorOut::default();
    let mut idx = j_buf_idx;
    while idx > 0 {
        idx -= 1;
        let predecessor = genobuf_at(buf, idx);
        let count_out = j_seq - predecessor.seq > ctx.window_variants;
        let phys_out = predecessor.position + window_bp < anchor.position;
        if count_out || phys_out {
            break;
        }
        if ctx.r2_bound_skip.skips_pair_counted(
            anchor,
            predecessor,
            ctx.total_samples_for_ld,
            ctx.r2_threshold,
            &mut out.counters,
        ) {
            out.r2_bound_skipped += 1;
            continue;
        }
        let r2 = pair_r2_with_planes(anchor, predecessor, ctx.total_samples_for_ld);
        out.counters.record(classify_pair(anchor, predecessor));
        if above_threshold(r2, ctx.r2_threshold) {
            out.preds.push(PerAnchorPredecessor {
                predecessor_seq: predecessor.seq,
                r2,
            });
        }
    }
    out
}

#[inline]
fn genobuf_at<'a>(
    buf: (&'a [PreparedVariant], &'a [PreparedVariant]),
    idx: usize,
) -> &'a PreparedVariant {
    let (head, tail) = buf;
    if idx < head.len() {
        &head[idx]
    } else {
        &tail[idx - head.len()]
    }
}

/// Drop genotypes from the front of `genobuf` once they can no longer
/// be reachable as predecessors for any future anchor. Check uses BOTH
/// bounds (count OR position) so kb mode (with a non-binding
/// `window_variants` sentinel) doesn't hold the whole chromosome in
/// memory.
///
/// Conservative position bound: a future anchor's position is at LEAST
/// `current_pos` (positions are monotonic per chromosome), so any front
/// genobuf entry with position more than `window_bp` behind
/// `current_pos` cannot be in-window for any future anchor.
fn evict_genobuf_both_bounds(
    genobuf: &mut VecDeque<PreparedVariant>,
    ctx: &ChromContext<'_>,
    window_bp: u64,
    current_seq: usize,
    current_pos: u64,
) {
    while let Some(front) = genobuf.front() {
        let count_out = current_seq.saturating_sub(front.seq) > ctx.window_variants;
        let phys_out = front.position + window_bp < current_pos;
        if count_out || phys_out {
            genobuf.pop_front();
        } else {
            break;
        }
    }
}
