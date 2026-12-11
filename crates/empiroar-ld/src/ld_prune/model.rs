//! Shared internal types for the LD-prune engine.
//!
//! These are the value objects that flow between `kernel`, `resolve`, and
//! the strategy implementations (`streaming`, `two_phase`). Each type has a
//! single, narrow responsibility:
//!
//! - [`PreparedVariant`] is one QC-passing variant ready to feed into the
//!   window: its genotype bitmaps (already reindexed to the sample subset),
//!   genome position, MAF, and the monotonic per-chromosome `seq` index that
//!   doubles as the union-find node id.
//! - [`VariantMeta`] is the lightweight view of `PreparedVariant` that lives
//!   for the full chromosome (no bitmap), used for end-of-chromosome
//!   assembly.
//! - [`ChromContext`] is the "parameter object" the [`ChromosomePruner`]
//!   trait operates on. It bundles every input the per-chromosome scan
//!   needs so we never pass naked argument lists around (Tell-Don't-Ask).
//! - [`ChromosomePruneResult`] is the per-chromosome output every strategy
//!   produces; the `ld_prune` root assembles them across chromosomes.

use crate::ld_prune::R2BoundSkip;
use std::collections::HashSet;
use std::sync::Arc;

use croaring::Bitset;

use crate::packed_dense::{CarrierIndices, PackedPlanes};
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::BlockMetadata;
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;

use super::resolve::{ClusterRecord, DecisionTrace};
use super::{ChromosomeStats, KeptVariant, PrunedVariant};

/// Cached per-variant cardinalities used by the LD kernel.
///
/// QC already needs `|hets|`, `|alt_homs|`, and `|missings|` to evaluate
/// MAC/MAF/missingness. Storing those integers here lets each pair do
/// one intersection plus a few multiplications instead of recomputing
/// the per-variant terms from scratch.
///
/// We store the raw integer counts (not the derived f64 `sum`/`ssq`) so the
/// cached r² kernel reproduces the exact `h + 2.0*a` / `h + 4.0*a` float
/// sequence the existing kernel uses, keeping the returned r² bit-identical.
/// The aggregates are computed for free during
/// [`super::kernel::evaluate_variant_qc_reindexed`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct VariantAggregates {
    pub het_ct: u64,
    pub alt_ct: u64,
    pub miss_ct: u64,
}

/// One QC-passing variant ready for window comparisons.
///
/// `seq` is the per-chromosome QC-pass index (0, 1, 2, … in position order)
/// and is used both as the union-find node id and as the raw-count basis for
/// the count window (`j.seq - i.seq <= window_variants`).
pub(crate) struct PreparedVariant {
    pub genotype: ETXRoaringGenotype,
    pub position: u64,
    pub maf: f64,
    pub seq: usize,
    /// Per-variant cardinalities captured at QC time so the per-pair r²
    /// kernel never has to recompute them. See [`VariantAggregates`].
    pub aggs: VariantAggregates,
    /// Optional packed bit-planes for the dense fast path
    /// ([`crate::packed_dense`]). `Some` iff this variant was both
    /// missing-free AND had at least
    /// [`crate::packed_dense::DENSE_PACK_THRESHOLD`] carriers at QC
    /// time. `Arc` so the two-phase engine can read the same planes
    /// concurrently from many rayon workers without cloning the
    /// `Vec<u64>` payload (just bumping a refcount).
    pub planes: Option<Arc<PackedPlanes>>,
    /// Optional dense [`croaring::Bitset`] of this variant's `missings`,
    /// built at QC time when `miss_ct >=`
    /// [`crate::packed_dense::MISS_BITSET_THRESHOLD`]. `Some` enables the
    /// bitset-missing fast path
    /// ([`crate::packed_dense::calculate_r2_bitset_missing`]) for pairs
    /// where at least one carrier set is sparse: croaring's optimized
    /// bitset intersection computes the otherwise-pathological
    /// `m12 = |miss1 ∩ miss2|` term. `Arc` so the two-phase engine's
    /// rayon workers share one copy. `Bitset` is `Send + Sync`.
    pub miss_bitset: Option<Arc<Bitset>>,
    /// Pre-extracted carrier sample indices, built at QC time when this
    /// variant is **sparse** AND has a [`Self::miss_bitset`]. Used by the
    /// bitset-missing kernel
    /// ([`crate::packed_dense::calculate_r2_bitset_missing`]) to compute
    /// the four marginal terms with a tight slice loop instead of
    /// croaring's per-element bitmap iterator. `None` for dense variants
    /// (they never take the bitset path) and for variants without enough
    /// missingness.
    pub carrier_idx: Option<Arc<CarrierIndices>>,
}

/// Lightweight per-variant record retained for the full chromosome.
///
/// Used by [`super::resolve::finalize_chromosome`] to materialize the kept,
/// pruned, and cluster lists at end-of-chromosome without holding onto the
/// genotype bitmaps.
///
/// `chrom` is an `Arc<str>` rather than a `String` because every variant a
/// scan retains carries the *same* label: one allocation per chromosome, a
/// refcount bump per variant. Construction sites must therefore build the
/// `Arc` once outside their per-variant loop and clone it inside.
#[derive(Clone)]
pub(super) struct VariantMeta {
    pub variant_id: String,
    pub chrom: Arc<str>,
    pub position: u64,
    pub maf: f64,
}

/// All inputs a per-chromosome prune strategy needs.
///
/// Bundling these into one struct keeps the [`ChromosomePruner::prune`]
/// signature stable as we add or remove knobs (e.g. batch size, future
/// gap-split parameters) and avoids repeating long argument lists at every
/// call site.
pub(super) struct ChromContext<'a> {
    pub chrom: &'a str,
    pub blocks: &'a [&'a BlockMetadata],
    pub total_samples_for_ld: u32,
    pub qc: &'a SampleSetVariantQcConfig,
    pub r2_threshold: f64,
    pub window_kb: u32,
    pub window_variants: usize,
    pub allowlist: Option<&'a HashSet<String>>,
    /// Operator-resolved prefetch depth. `0` means "strategy default";
    /// each strategy maps that to its own value (greedy -> 1, parallel
    /// two-phase -> 2). Explicit `1` forces the synchronous
    /// `BlockDecodingSource` for both strategies; `>= 2` enables the
    /// `PrefetchingBlockSource` with that channel capacity.
    pub prefetch_depth: usize,
    /// How many blocks the [`super::source::PrefetchingBlockSource`]
    /// decodes concurrently. `0` means "strategy/auto default"
    /// (`min(rayon threads, 8)`); `1` forces serial single-thread decode.
    /// Only the within-chrom engines (parallel two-phase, approx-mis) use
    /// the prefetching source, so this is a no-op for greedy.
    pub decode_width: usize,
    /// Optional diagnostic sink. When `Some`, both strategies log every
    /// above-threshold pair they evaluate and the outcome. Used only by
    /// the hidden `--debug-decisions` CLI flag for concordance debugging.
    /// `Arc` so multiple chromosomes (when greedy runs in cross-chromosome
    /// `par_iter`) share one writer with internal locking.
    pub trace: Option<Arc<DecisionTrace>>,
    /// When `true`, the source builds
    /// [`crate::packed_dense::PackedPlanes`] for every QC-passing
    /// variant that meets the density threshold AND is missing-free,
    /// and the pair r² kernel dispatches dense×dense pairs to the
    /// packed kernel. When `false`, no planes are built and every pair
    /// goes through the canonical croaring kernel. Bit-equality with
    /// the `false` mode is asserted at every test layer.
    pub dense_fast_path_on: bool,
    /// When `true`, only pack variants that a plane kernel could consume
    /// (dense OR has-missing); when `false`, pack every QC-passing
    /// variant. See [`crate::ld_prune::PackMode`]. Output-identical
    /// either way — purely a packing-cost / memory knob.
    pub pack_gated: bool,
    /// Which in-window pairs skip exact r² because their maximum genotype r²
    /// given their genotype counts is below [`Self::r2_threshold`]. Governs
    /// every prune mode; see [`R2BoundSkip`].
    pub r2_bound_skip: R2BoundSkip,
}

impl<'a> ChromContext<'a> {
    /// Physical window in base pairs (derived from `window_kb`). Cached as
    /// a method so strategies that need it (every one of them) all compute
    /// it the same way.
    pub fn window_bp(&self) -> u64 {
        self.window_kb as u64 * 1000
    }
}

/// Aggregate output for one chromosome's pruning pass.
///
/// `kept`, `pruned`, and `clusters` are sorted by position / clustered id at
/// chromosome finalize time so per-sample-set output files are deterministic
/// regardless of which strategy produced them.
#[derive(Debug, Default)]
pub(super) struct ChromosomePruneResult {
    pub stats: ChromosomeStats,
    pub kept: Vec<KeptVariant>,
    pub pruned: Vec<PrunedVariant>,
    pub clusters: Vec<ClusterRecord>,
}

/// One forward edge in the per-chromosome conflict graph.
///
/// "Forward" means the edge is stored under `anchor_seq` (the earlier
/// variant in seq order) and points to `partner_seq > anchor_seq`. The
/// pair was only recorded if it satisfies both window bounds
/// (`partner_seq - anchor_seq <= window_variants` AND
/// `partner.pos - anchor.pos <= window_bp`) AND
/// [`super::pair_rule::above_threshold(r2, T)`].
#[derive(Debug, Clone, Copy)]
pub(super) struct ConflictEdge {
    pub partner_seq: usize,
    pub r2: f64,
}

/// Per-chromosome conflict graph: for each variant `seq`, the sorted list
/// of forward partners (partner_seq > seq) that satisfy both window
/// bounds AND have r² strictly above threshold.
///
/// Built ONCE by the per-engine Phase 1 (parallel batched in
/// [`super::two_phase`]). Consumed ONCE by [`super::sweep::resolve_graph`].
/// After construction the graph is read-only, which is what lets the
/// resolve step be a single shared implementation: greedy and parallel
/// modes produce byte-identical output because both feed the same value
/// object into the same algorithm.
///
/// Successor lists are ascending in `partner_seq`. This is the invariant
/// the sweep relies on for "scan forward, advance resume past first
/// conflict" semantics, and for the efficient `binary_search` from the
/// scanner's resume cursor.
pub(super) struct ConflictGraph {
    successors: Vec<Vec<ConflictEdge>>,
}

impl ConflictGraph {
    pub fn with_capacity(num_variants: usize) -> Self {
        Self {
            successors: (0..num_variants).map(|_| Vec::new()).collect(),
        }
    }

    /// Number of seqs the graph indexes.
    #[inline]
    pub fn len(&self) -> usize {
        self.successors.len()
    }

    /// Append a forward edge to `anchor_seq`'s successor list. Caller
    /// must push in ascending `partner_seq` order so the list stays
    /// sorted (the `binary_search` in the graph walk relies on this).
    #[inline]
    pub fn push_edge(&mut self, anchor_seq: usize, edge: ConflictEdge) {
        debug_assert!(
            edge.partner_seq > anchor_seq,
            "ConflictGraph edges must point forward (partner_seq > anchor_seq)"
        );
        debug_assert!(
            self.successors[anchor_seq]
                .last()
                .map(|prev| prev.partner_seq < edge.partner_seq)
                .unwrap_or(true),
            "ConflictGraph successor lists must be appended in ascending partner_seq"
        );
        self.successors[anchor_seq].push(edge);
    }

    /// Read-only view of `anchor_seq`'s forward edges, ascending order.
    #[inline]
    pub fn successors_of(&self, anchor_seq: usize) -> &[ConflictEdge] {
        &self.successors[anchor_seq]
    }
}

/// Source of QC-passing variants in monotonic seq order.
///
/// Both production (parquet block decode + sort + QC) and tests
/// (prebuilt in-memory chunks) implement this trait. Strategies depend
/// only on `VariantSource`, never on parquet; that is the single inversion
/// that lets us write fast in-memory tests **and** have the strategy code
/// be the single source of truth (no test-only duplicates of the inner
/// loop).
///
/// Iteration order is enforced by `seq`: the first variant yielded has
/// `seq == 0`, then `1`, etc. Sources also accumulate the input / QC-pass
/// counters so `ChromosomeStats` is filled in one pass.
pub(super) trait VariantSource {
    /// Yield the next QC-passing variant or `None` when the chromosome's
    /// blocks are exhausted. The source is responsible for sorting within
    /// each block, applying the allowlist filter, evaluating QC, and
    /// incrementing the internal counters.
    fn next_prepared(&mut self) -> Option<PreparedVariant>;

    /// Snapshot of input / qc_pass counts so far. Strategies stamp this
    /// onto `ChromosomePruneResult::stats` before returning.
    fn stats(&self) -> ChromosomeStats;
}

/// Strategy interface for per-chromosome pruning.
///
/// Implementors are stateless value objects (`GreedyLazyPruner`,
/// `ParallelTwoPhasePruner`) constructed once per `prune_sample_set` call;
/// the same instance is reused across all chromosomes within that call.
/// Composability over inheritance: each strategy holds its own knobs
/// (e.g. `batch_size`) as plain fields.
pub(super) trait ChromosomePruner: Sync {
    /// Run the per-chromosome scan and return its result. Implementations
    /// must produce the same logical kept/pruned/cluster set; only the
    /// orchestration of `pair_r2` calls is allowed to differ.
    fn prune(&self, ctx: &ChromContext<'_>) -> ChromosomePruneResult;

    /// Whether the strategy benefits from outer (cross-chromosome)
    /// parallelism. Strategies that parallelize *within* a chromosome
    /// (e.g. the two-phase engine) should return `false` so the outer loop
    /// stays sequential and avoids rayon oversubscription.
    fn prefers_outer_parallelism(&self) -> bool;
}
