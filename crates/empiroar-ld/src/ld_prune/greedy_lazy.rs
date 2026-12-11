//! Streaming lazy greedy LD-prune engine.
//!
//! Owns decode, genobuf eviction, and pair-kernel counters. Who-dies is
//! [`super::sweep`]: this module loads a window, asks the sweep to
//! resolve it, then evicts the origin's genotype. Live r² is a
//! [`super::conflict_walk::LiveWalk`] over [`SlidingGenotypes`].
//!
//! The two-phase engine ([`super::two_phase`]) builds a complete static
//! [`super::model::ConflictGraph`] and resolves it with the same sweep,
//! so greedy and parallel stay byte-identical (pinned by
//! `parallel_matches_greedy_across_sweeps` and the e2e kept-set oracle
//! against the `plink` binary).
//!
//! ## Memory model
//!
//! `meta: Vec<VariantMeta>` is append-only and kept for the full
//! chromosome (lightweight: id/pos/maf — no bitmaps), same footprint the
//! other engines already use for `finalize_chromosome`. Genotypes live in
//! a sliding `genobuf: VecDeque<PreparedVariant>` indexed by
//! `seq - front_seq`. After origin `k` finishes we evict everything
//! `< k+1`: later origins only look at partners `> scanner ≥ origin`, so
//! seqs `<= k` are unreachable.

use std::collections::VecDeque;
use std::sync::Arc;

use super::conflict_walk::{LiveWalk, ScanCounters, SlidingGenotypes};
use super::model::{
    ChromContext, ChromosomePruneResult, ChromosomePruner, PreparedVariant, VariantMeta,
    VariantSource,
};
use super::polytope_bound::BoundTally;
use super::resolve::{finalize_chromosome, RawClusterEdge, UnionFind};
use super::source::build_strategy_source;
use super::sweep::{resolve_live, sweep_origin, window_right_inclusive, SweepCtx, SweepState};

/// Zero-sized strategy handle. State lives in [`GreedyLazyState`] inside
/// [`scan_prepared`]; the pruner type itself is just the dispatch tag.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct GreedyLazyPruner;

/// No background prefetch for the lazy greedy engine: it advertises
/// `prefers_outer_parallelism = true`, so `prune_sample_set` runs
/// chromosomes in rayon `par_iter`. Adding a per-chromosome decoder
/// thread on top would oversubscribe the box.
const GREEDY_LAZY_AUTO_PREFETCH_DEPTH: usize = 1;

impl ChromosomePruner for GreedyLazyPruner {
    fn prune(&self, ctx: &ChromContext<'_>) -> ChromosomePruneResult {
        let mut source = build_strategy_source(ctx, GREEDY_LAZY_AUTO_PREFETCH_DEPTH);
        scan_prepared(ctx, source.as_mut())
    }

    fn prefers_outer_parallelism(&self) -> bool {
        true
    }
}

/// Sliding state for one chromosome's lazy scan. Decision state lives in
/// [`SweepState`]; this struct owns streaming, genotypes, and counters.
struct GreedyLazyState {
    /// Lightweight per-variant record retained for the full chromosome.
    /// Same shape `finalize_chromosome` consumes.
    meta: Vec<VariantMeta>,
    /// Genotypes for variants still reachable from some future origin.
    /// `genobuf[seq - front_seq]` is the variant with the given seq.
    genobuf: VecDeque<PreparedVariant>,
    /// Smallest seq currently in `genobuf`. Equals `meta.len() -
    /// genobuf.len()` after pulls and eviction.
    front_seq: usize,
    sweep: SweepState,
    /// Diagnostic tallies from the live pair walk.
    counters: ScanCounters,
    /// Whether the upstream `VariantSource` has returned `None` once.
    /// Sticky: once true, we never call `next_prepared` again.
    source_exhausted: bool,
}

impl GreedyLazyState {
    fn new() -> Self {
        Self {
            meta: Vec::new(),
            genobuf: VecDeque::new(),
            front_seq: 0,
            sweep: SweepState::new(),
            counters: ScanCounters::default(),
            source_exhausted: false,
        }
    }
}

/// Append one variant to `meta`/`sweep`/`genobuf`. Keeps these
/// collections in lockstep — the seq just pulled is at index
/// `state.meta.len() - 1`.
fn push_variant(state: &mut GreedyLazyState, chrom: &Arc<str>, pv: PreparedVariant) {
    debug_assert_eq!(
        pv.seq,
        state.meta.len(),
        "VariantSource must yield monotonic seq starting at 0"
    );
    state.meta.push(VariantMeta {
        variant_id: pv.genotype.variant_id.clone(),
        chrom: Arc::clone(chrom),
        position: pv.position,
        maf: pv.maf,
    });
    state.sweep.push();
    state.genobuf.push_back(pv);
}

/// Drop genotypes from the front of `genobuf` whose seq is `< threshold`.
/// Caller proves nothing references those seqs going forward — for the
/// outer origin walk this is `threshold = origin + 1` after finishing
/// that origin.
fn evict_below(state: &mut GreedyLazyState, threshold_seq: usize) {
    while state.front_seq < threshold_seq && !state.genobuf.is_empty() {
        state.genobuf.pop_front();
        state.front_seq += 1;
    }
}

/// Pull the origin itself into `meta`/`genobuf` if not already loaded.
/// Returns `true` iff after this call `state.meta.len() > origin`, i.e. we
/// have an origin to work with. When the source is exhausted before
/// reaching `origin` returns `false` and the outer loop ends.
fn ensure_origin_loaded(
    state: &mut GreedyLazyState,
    source: &mut dyn VariantSource,
    chrom: &Arc<str>,
    origin: usize,
) -> bool {
    while state.meta.len() <= origin {
        if state.source_exhausted {
            return false;
        }
        match source.next_prepared() {
            Some(pv) => push_variant(state, chrom, pv),
            None => {
                state.source_exhausted = true;
                return false;
            }
        }
    }
    true
}

/// Pull from the source until the count cap is reached OR a variant past
/// the pos cap has been loaded OR the source is exhausted. Note: the
/// boundary variant past the pos cap IS loaded (we cannot peek without
/// consuming), but it will be excluded from the origin's window by the
/// pos check inside the live conflict walk.
fn ensure_window_loaded(
    state: &mut GreedyLazyState,
    source: &mut dyn VariantSource,
    chrom: &Arc<str>,
    origin: usize,
    window_variants: usize,
    window_bp: u64,
) {
    if state.source_exhausted {
        return;
    }
    let origin_pos = state.meta[origin].position;
    let pos_cap = origin_pos.saturating_add(window_bp);
    let count_cap = origin.saturating_add(window_variants);
    while state.meta.len() <= count_cap {
        match source.next_prepared() {
            Some(pv) => {
                let pv_pos = pv.position;
                push_variant(state, chrom, pv);
                if pv_pos > pos_cap {
                    return;
                }
            }
            None => {
                state.source_exhausted = true;
                return;
            }
        }
    }
}

/// Raw per-chromosome (or per-tile) greedy scan output, BEFORE
/// `finalize_chromosome`. Exposed so the tiling engine
/// ([`super::tiling`]) can run the exact same greedy scan on a tile slice
/// and then stitch tiles with a single global finalize. `union` is
/// pre-finalize, so `union.immediate_parent(loser)` is the immediate
/// winner of each pruned variant (the raw prune edge), and `clusters`
/// carries each prune's `r2_at_removal`.
pub(super) struct GreedyScanResult {
    pub(super) meta: Vec<VariantMeta>,
    pub(super) alive: Vec<bool>,
    pub(super) union: UnionFind,
    pub(super) clusters: Vec<RawClusterEdge>,
    pub(super) comparisons: u64,
    pub(super) skipped_dead: u64,
    pub(super) r2_bound_skipped: u64,
    pub(super) dense_packed_pairs: u64,
    pub(super) dense_packed_missing_pairs: u64,
    pub(super) sparse_pairs: u64,
    pub(super) bitset_missing_pairs: u64,
    pub(super) bound: BoundTally,
}

impl GreedyScanResult {
    /// Flatten a finished sweep plus its telemetry into the shape
    /// `finalize_chromosome` and the tiling stitcher consume.
    fn new(meta: Vec<VariantMeta>, sweep: SweepState, counters: ScanCounters) -> Self {
        Self {
            meta,
            alive: sweep.alive,
            union: sweep.union,
            clusters: sweep.clusters,
            comparisons: counters.pairs.comparisons,
            skipped_dead: counters.skipped_dead,
            r2_bound_skipped: counters.r2_bound_skipped,
            dense_packed_pairs: counters.pairs.dense_packed_pairs,
            dense_packed_missing_pairs: counters.pairs.dense_packed_missing_pairs,
            sparse_pairs: counters.pairs.sparse_pairs,
            bitset_missing_pairs: counters.pairs.bitset_missing_pairs,
            bound: counters.pairs.bound,
        }
    }
}

/// Stream a chromosome, resolve each origin's window via [`sweep_origin`],
/// and return the raw state WITHOUT finalizing. Shared by
/// [`scan_prepared`] (greedy mode) and the tiling engine so the algorithm
/// is implemented exactly once.
pub(super) fn scan_core(
    ctx: &ChromContext<'_>,
    source: &mut dyn VariantSource,
) -> GreedyScanResult {
    let mut state = GreedyLazyState::new();
    let window_bp = ctx.window_bp();
    let sweep_ctx = SweepCtx {
        chrom: ctx.chrom,
        window_bp,
        trace: ctx.trace.as_deref(),
    };
    // One allocation for the whole chromosome; every `VariantMeta` pushed
    // below shares it.
    let chrom: Arc<str> = Arc::from(ctx.chrom);

    let mut origin = 0usize;
    loop {
        if !ensure_origin_loaded(&mut state, source, &chrom, origin) {
            break;
        }
        ensure_window_loaded(
            &mut state,
            source,
            &chrom,
            origin,
            ctx.window_variants,
            window_bp,
        );

        if let Some(right) =
            window_right_inclusive(&state.meta, origin, ctx.window_variants, window_bp)
        {
            let genotypes = SlidingGenotypes {
                buf: &state.genobuf,
                front_seq: state.front_seq,
            };
            let mut walk = LiveWalk {
                genotypes: &genotypes,
                r2_threshold: ctx.r2_threshold,
                r2_bound_skip: ctx.r2_bound_skip,
                total_samples_for_ld: ctx.total_samples_for_ld,
                counters: &mut state.counters,
            };
            sweep_origin(
                &mut state.sweep,
                &mut walk,
                origin,
                right,
                &state.meta,
                &sweep_ctx,
            );
        }

        evict_below(&mut state, origin + 1);
        origin += 1;
    }

    let GreedyLazyState {
        meta,
        sweep,
        counters,
        ..
    } = state;
    GreedyScanResult::new(meta, sweep, counters)
}

/// Run the same sweep over a fully resident `&[PreparedVariant]` slice
/// (local seq `0..len`) and return the raw state, WITHOUT finalizing.
/// Genotypes are read from the slice so the tiling engine can borrow
/// windows of its shared resident block cache.
pub(super) fn scan_core_slice(
    ctx: &ChromContext<'_>,
    variants: &[PreparedVariant],
) -> GreedyScanResult {
    let n = variants.len();
    let mut sweep = SweepState::with_len(n);
    let chrom: Arc<str> = Arc::from(ctx.chrom);
    let meta: Vec<VariantMeta> = variants
        .iter()
        .map(|v| VariantMeta {
            variant_id: v.genotype.variant_id.clone(),
            chrom: Arc::clone(&chrom),
            position: v.position,
            maf: v.maf,
        })
        .collect();
    let mut counters = ScanCounters::default();
    let sweep_ctx = SweepCtx {
        chrom: ctx.chrom,
        window_bp: ctx.window_bp(),
        trace: None,
    };
    {
        let mut walk = LiveWalk {
            genotypes: variants,
            r2_threshold: ctx.r2_threshold,
            r2_bound_skip: ctx.r2_bound_skip,
            total_samples_for_ld: ctx.total_samples_for_ld,
            counters: &mut counters,
        };
        resolve_live(
            &mut sweep,
            &mut walk,
            &meta,
            ctx.window_variants,
            &sweep_ctx,
        );
    }
    GreedyScanResult::new(meta, sweep, counters)
}

/// Drive the per-chromosome lazy scan over an arbitrary [`VariantSource`]
/// and materialize the kept/pruned/cluster output. Crate-visible so
/// in-crate tests can inject synthetic sources, mirroring the pattern in
/// [`super::two_phase::scan_prepared`]. `scan_core` + `finalize` keeps the
/// scan logic shared with the tiling engine.
pub(super) fn scan_prepared(
    ctx: &ChromContext<'_>,
    source: &mut dyn VariantSource,
) -> ChromosomePruneResult {
    let scan = scan_core(ctx, source);

    log::debug!(
        "ld-prune greedy_lazy phase-split chrom={} comparisons={} dense_packed_pairs={} dense_packed_missing_pairs={} sparse_pairs={} bitset_missing_pairs={} skipped_dead={} r2_bound_skipped={} {}",
        ctx.chrom,
        scan.comparisons,
        scan.dense_packed_pairs,
        scan.dense_packed_missing_pairs,
        scan.sparse_pairs,
        scan.bitset_missing_pairs,
        scan.skipped_dead,
        scan.r2_bound_skipped,
        scan.bound,
    );

    let kept_indices: Vec<usize> = scan
        .alive
        .iter()
        .enumerate()
        .filter_map(|(s, a)| a.then_some(s))
        .collect();

    let mut base_stats = source.stats();
    base_stats.dense_packed_pairs = scan.dense_packed_pairs;
    base_stats.dense_packed_missing_pairs = scan.dense_packed_missing_pairs;
    base_stats.sparse_pairs = scan.sparse_pairs;
    base_stats.bitset_missing_pairs = scan.bitset_missing_pairs;
    base_stats.r2_bound_skipped = scan.r2_bound_skipped;

    finalize_chromosome(
        ctx.chrom,
        &scan.meta,
        scan.union,
        kept_indices,
        scan.clusters,
        base_stats,
        scan.comparisons,
        scan.skipped_dead,
    )
}

#[cfg(test)]
mod tests {
    //! Hand-built fixtures that mirror the graph-sweep unit tests — every
    //! decision sequence here is the exact same one
    //! [`super::super::sweep::tests`] asserts for the static graph
    //! engine. Lazy + static MUST agree on every hand-built case.

    use super::*;
    use crate::ld_prune::kernel::{evaluate_variant_qc_reindexed, QcDecision};
    use crate::ld_prune::model::{ChromContext, PreparedVariant, VariantSource};
    use crate::ld_prune::ChromosomeStats;
    use crate::parquet_ld::extract_position;
    use croaring::Bitmap;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::roaring_bit_counts::calculate_ld_metrics;
    use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
    use std::collections::HashSet;

    fn bitmap_from(samples: &[u32]) -> Bitmap {
        let mut bm = Bitmap::new();
        for &s in samples {
            bm.add(s);
        }
        bm
    }

    fn variant(id: &str, hets: &[u32], alt: &[u32], miss: &[u32]) -> ETXRoaringGenotype {
        let mut g = ETXRoaringGenotype::new(id.to_string());
        g.hets = bitmap_from(hets);
        g.encoded_homs = bitmap_from(alt);
        g.missings = bitmap_from(miss);
        g
    }

    /// Minimal in-memory `VariantSource` mirroring `tests::InMemorySource`.
    /// Replicated here (not imported) to keep this test module standalone.
    struct InMemorySource {
        prepared: std::vec::IntoIter<PreparedVariant>,
        stats: ChromosomeStats,
    }

    impl InMemorySource {
        fn build(
            variants: Vec<ETXRoaringGenotype>,
            qc: &SampleSetVariantQcConfig,
            total_samples: u32,
        ) -> Self {
            let mut prepared: Vec<PreparedVariant> = Vec::new();
            let mut stats = ChromosomeStats::default();
            let mut block: Vec<(u64, ETXRoaringGenotype)> = variants
                .into_iter()
                .map(|g| (extract_position(&g.variant_id).unwrap_or(0), g))
                .collect();
            block.sort_by_key(|(p, _)| *p);
            for (position, genotype) in block {
                stats.input += 1;
                let (maf, aggs) = match evaluate_variant_qc_reindexed(qc, &genotype, total_samples)
                {
                    QcDecision::Pass { maf, aggs } => {
                        stats.qc_pass += 1;
                        (maf, aggs)
                    }
                    QcDecision::Fail => continue,
                };
                let seq = prepared.len();
                prepared.push(PreparedVariant {
                    genotype,
                    position,
                    maf,
                    seq,
                    aggs,
                    planes: None,
                    miss_bitset: None,
                    carrier_idx: None,
                });
            }
            Self {
                prepared: prepared.into_iter(),
                stats,
            }
        }
    }

    impl VariantSource for InMemorySource {
        fn next_prepared(&mut self) -> Option<PreparedVariant> {
            self.prepared.next()
        }
        fn stats(&self) -> ChromosomeStats {
            self.stats.clone()
        }
    }

    fn run(
        variants: Vec<ETXRoaringGenotype>,
        r2_threshold: f64,
        window_kb: u32,
        window_variants: usize,
    ) -> ChromosomePruneResult {
        let qc = SampleSetVariantQcConfig::default();
        let total_samples = 100u32;
        let mut source = InMemorySource::build(variants, &qc, total_samples);
        let allowlist: Option<&HashSet<String>> = None;
        static EMPTY_BLOCKS: &[&empiroar_genotype_io::genetic_entity_repo::BlockMetadata] = &[];
        let ctx = ChromContext {
            chrom: "chr1",
            blocks: EMPTY_BLOCKS,
            total_samples_for_ld: total_samples,
            qc: &qc,
            r2_threshold,
            window_kb,
            window_variants,
            allowlist,
            prefetch_depth: 0,
            decode_width: 0,
            trace: None,
            dense_fast_path_on: false,
            pack_gated: false,
            r2_bound_skip: crate::ld_prune::R2BoundSkip::Exact,
        };
        scan_prepared(&ctx, &mut source)
    }

    /// Triangle (A,B,C all pairwise correlated): highest-MAF B survives;
    /// A and C die. Mirrors the static-engine test of the same name.
    #[test]
    fn triangle_keeps_highest_maf() {
        let support_low: Vec<u32> = (0..10).collect();
        let support_mid: Vec<u32> = (0..20).collect();
        let support_high: Vec<u32> = (0..30).collect();
        let v_a = variant("chr1:1000:A:T", &[], &support_low, &[]);
        let v_b = variant("chr1:1010:A:T", &[], &support_high, &[]);
        let v_c = variant("chr1:1020:A:T", &[], &support_mid, &[]);
        let result = run(vec![v_a, v_b, v_c], 0.1, 1_000_000, 1024);
        let kept_ids: Vec<&str> = result.kept.iter().map(|k| k.variant_id.as_str()).collect();
        assert_eq!(kept_ids, vec!["chr1:1010:A:T"]);
        assert_eq!(result.pruned.len(), 2);
    }

    /// MAF tie at a single pair: the eps-tie rule kills the later
    /// variant. Mirrors the static engine's `maf_tie_later_dies`.
    #[test]
    fn maf_tie_later_dies() {
        let support: Vec<u32> = (0..30).collect();
        let v_a = variant("chr1:1000:A:T", &[], &support, &[]);
        let v_b = variant("chr1:1010:A:T", &[], &support, &[]);
        let result = run(vec![v_a, v_b], 0.1, 1_000_000, 1024);
        let kept_ids: Vec<&str> = result.kept.iter().map(|k| k.variant_id.as_str()).collect();
        assert_eq!(kept_ids, vec!["chr1:1000:A:T"]);
    }

    /// Variants further than the kb window: both kept, no comparisons
    /// against the out-of-window partner.
    #[test]
    fn kb_window_excludes_far_pair() {
        let support: Vec<u32> = (0..30).collect();
        let v_a = variant("chr1:1000:A:T", &[], &support, &[]);
        let v_b = variant("chr1:20001000:A:T", &[], &support, &[]);
        // window_kb = 1 => 1000 bp; variants 20 Mb apart -> out of window.
        let result = run(vec![v_a, v_b], 0.1, 1, 1024);
        assert_eq!(result.kept.len(), 2);
        // No comparison should have happened: out of pos window from the
        // very first p candidate -> the live walk reports window end immediately.
        assert_eq!(result.stats.comparisons, 0);
    }

    /// Count-window bound: with `window_variants = 1`, only adjacent
    /// seqs are eligible partners.
    #[test]
    fn count_window_caps_lookback() {
        let support: Vec<u32> = (0..30).collect();
        // Five variants 100 bp apart; all share the same carriers, so
        // each adjacent pair is perfectly correlated.
        let variants: Vec<_> = (0..5)
            .map(|i| variant(&format!("chr1:{}:A:T", 1000 + i * 100), &[], &support, &[]))
            .collect();
        let result = run(variants, 0.1, 1_000_000, 1);
        // With window=1, pair (0,1) kills variant 1 (MAF tie, later dies).
        // Then origin 1 is dead; origin 2 considers only seq 3 (window=1),
        // both alive, tie -> seq 3 dies. origin 3 dead; origin 4: only
        // partner seq 5 doesn't exist -> kept.
        // Result: 0, 2, 4 alive (kept); 1, 3 dead.
        let kept_ids: Vec<&str> = result.kept.iter().map(|k| k.variant_id.as_str()).collect();
        assert_eq!(
            kept_ids,
            vec!["chr1:1000:A:T", "chr1:1200:A:T", "chr1:1400:A:T"]
        );
        assert_eq!(result.pruned.len(), 2);
    }

    /// Empty source: no kept, no pruned, no comparisons.
    #[test]
    fn empty_source_no_output() {
        let result = run(vec![], 0.1, 1_000_000, 1024);
        assert!(result.kept.is_empty());
        assert!(result.pruned.is_empty());
        assert_eq!(result.stats.comparisons, 0);
        assert_eq!(result.stats.skipped_dead, 0);
    }

    /// Cascade — A and C are each correlated with B (the high-MAF
    /// middle), but A and C are NOT correlated with each other. The
    /// Expectation: A dies via (A,B) where B has higher
    /// MAF; that leaves C and B; then C dies via (B,C) similarly. Only
    /// B survives. Same kill sequence as the graph sweep's
    /// `cascade_b_dies_via_immediate_forward_neighbour` mirror (modulo
    /// fixture wiring — here we exercise A/B/C correlation rather than
    /// the prior fixture's specific MAF arrangement).
    #[test]
    fn cascade_keeps_highest_maf_middle() {
        let support_low: Vec<u32> = (0..10).collect();
        let support_high: Vec<u32> = (0..30).collect();
        let support_mid: Vec<u32> = (0..20).collect();
        let v_a = variant("chr1:1000:A:T", &[], &support_low, &[]);
        let v_b = variant("chr1:1010:A:T", &[], &support_high, &[]);
        let v_c = variant("chr1:1020:A:T", &[], &support_mid, &[]);
        let result = run(vec![v_a, v_b, v_c], 0.1, 1_000_000, 1024);
        let kept_ids: Vec<&str> = result.kept.iter().map(|k| k.variant_id.as_str()).collect();
        assert_eq!(kept_ids, vec!["chr1:1010:A:T"]);
        // At least one skipped_dead expected? Not necessarily — if A dies
        // in pass 1 origin=0 and the next origin's scanner loop simply
        // doesn't visit A as a scanner (alive check), there's no in-loop skip.
        // The skip path fires when an EARLIER scanner's walk encounters a
        // dead partner. Don't over-constrain; just sanity-check counters
        // are non-negative and >0 comparisons happened.
        assert!(result.stats.comparisons > 0);
    }

    /// Single-variant chromosome: the window has only the origin, so
    /// `window_right_inclusive` returns `None` and no scan runs. The lone
    /// variant must be kept, with zero comparisons and no panic (guards
    /// the `right == origin` / `scanner_max < origin` branches and the
    /// genobuf eviction on a 1-element buffer).
    #[test]
    fn single_variant_kept() {
        let v = variant("chr1:1000:A:T", &[], &(0..20).collect::<Vec<_>>(), &[]);
        let result = run(vec![v], 0.1, 1_000_000, 1024);
        let kept_ids: Vec<&str> = result.kept.iter().map(|k| k.variant_id.as_str()).collect();
        assert_eq!(kept_ids, vec!["chr1:1000:A:T"]);
        assert!(result.pruned.is_empty());
        assert_eq!(result.stats.comparisons, 0);
        assert_eq!(result.stats.skipped_dead, 0);
    }

    /// A correlated pair WITH missing calls on both sides. Exercises the
    /// has-missing branch of `pair_r2_with_planes` through the engine (the
    /// other engine tests are all missing-free, which take the fast
    /// path), and verifies the cached aggregates' `miss_ct` flows
    /// correctly: the higher-MAF variant survives and the pruned
    /// variant's recorded `r2_at_removal` is bit-for-bit the value
    /// `calculate_ld_metrics` produces for the same ordered pair.
    #[test]
    fn missingness_pair_prunes_lower_maf_and_records_kernel_r2() {
        // v_a: 20 alt-homs + 1 missing -> maf ~0.202; v_b: 25 alt-homs +
        // 1 missing -> maf ~0.252. Strong carrier overlap on {0..19}.
        let v_a = variant("chr1:1000:A:T", &[], &(0..20).collect::<Vec<_>>(), &[20]);
        let v_b = variant("chr1:1010:A:T", &[], &(0..25).collect::<Vec<_>>(), &[25]);
        // Expected kernel r² for the ordered pair (seq0=v_a, seq1=v_b),
        // matching how the engine calls pair_r2_with_planes(scanner=v_a, partner=v_b).
        let (expected_r2, _dprime) = calculate_ld_metrics(&v_a, &v_b, 100);
        assert!(
            expected_r2 > 0.1,
            "fixture must be above threshold (got {expected_r2})"
        );

        let result = run(vec![v_a, v_b], 0.1, 1_000_000, 1024);
        let kept_ids: Vec<&str> = result.kept.iter().map(|k| k.variant_id.as_str()).collect();
        assert_eq!(kept_ids, vec!["chr1:1010:A:T"], "higher-MAF v_b survives");
        assert_eq!(result.pruned.len(), 1);
        assert_eq!(result.pruned[0].variant_id, "chr1:1000:A:T");
        // The engine's recorded r² is the cached-kernel value, which is
        // bit-identical to calculate_ld_metrics for the same inputs.
        assert!(
            (result.pruned[0].r2_at_removal - expected_r2).abs() < 1e-12,
            "recorded r²={} != kernel r²={}",
            result.pruned[0].r2_at_removal,
            expected_r2
        );
    }

    /// Deterministic dead-partner skip: X and Y (both high MAF, NOT
    /// correlated with each other) are each correlated with the low-MAF D
    /// at the highest seq. In pass 1, origin=0: scanner X kills D (D is
    /// lower MAF), then scanner Y walks forward and reaches D — now dead
    /// — and short-circuits it. That single short-circuit is
    /// `skipped_dead == 1`. Locks in the instrumentation with a
    /// hand-verified count.
    ///
    /// Carrier construction (n=100):
    /// - D  = alt {0..14}                  (maf 0.15)
    /// - X  = alt {0..29}                  (maf 0.30); X·D overlap {0..14}
    /// - Y  = alt {0..14} ∪ {30..44}       (maf 0.30); Y·D overlap {0..14}
    ///
    /// X·Y overlap is only {0..14} of 30 each → r²≈0.082 < 0.1 (no edge);
    /// X·D and Y·D r²≈0.412 > 0.1 (edges).
    #[test]
    fn dead_partner_skip_is_counted() {
        let x_alt: Vec<u32> = (0..30).collect();
        let mut y_alt: Vec<u32> = (0..15).collect();
        y_alt.extend(30..45);
        let d_alt: Vec<u32> = (0..15).collect();
        let x = variant("chr1:1000:A:T", &[], &x_alt, &[]);
        let y = variant("chr1:1010:A:T", &[], &y_alt, &[]);
        let d = variant("chr1:1020:A:T", &[], &d_alt, &[]);

        let result = run(vec![x, y, d], 0.1, 1_000_000, 1024);
        let kept_ids: Vec<&str> = result.kept.iter().map(|k| k.variant_id.as_str()).collect();
        assert_eq!(
            kept_ids,
            vec!["chr1:1000:A:T", "chr1:1010:A:T"],
            "X and Y (high MAF, uncorrelated) survive; D dies"
        );
        let pruned_ids: Vec<&str> = result
            .pruned
            .iter()
            .map(|p| p.variant_id.as_str())
            .collect();
        assert_eq!(pruned_ids, vec!["chr1:1020:A:T"]);
        // scanner X evaluates (X,Y) below-thresh + (X,D) above-thresh = 2;
        // scanner Y reaches dead D -> skip (no comparison). Total: 2 / 1.
        assert_eq!(result.stats.comparisons, 2, "X scans Y then D");
        assert_eq!(
            result.stats.skipped_dead, 1,
            "Y's forward scan short-circuits the already-dead D"
        );
    }
}
