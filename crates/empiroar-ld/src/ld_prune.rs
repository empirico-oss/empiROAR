//! `empiroar ld-prune` engine: per-sample-set LD-pruning that emits the
//! retained / pruned variant lists and the clustering relationships.
//!
//! ## Strategies
//!
//! Three interchangeable per-chromosome strategies sit behind a
//! [`PruneMode`] toggle:
//!
//! - [`PruneMode::Greedy`] — the spec-driven lazy window scan
//!   ([`greedy_lazy`]). Each pair's r² is computed on demand during the
//!   origin walk; pairs whose endpoint already died are skipped entirely
//!   (counted as `skipped_dead`). Sequential per chromosome; the outer
//!   loop runs chromosomes in parallel via rayon
//!   (`prefers_outer_parallelism = true`).
//! - [`PruneMode::Parallel`] — a batched two-phase engine. Each batch of
//!   anchors fans out into a parallel "compute edges" phase that builds
//!   the complete static [`model::ConflictGraph`] (no alive-filter — the
//!   graph must be static for [`sweep::resolve_graph`] to converge) and a
//!   cheap sequential "replay decisions" phase. Outer loop is sequential
//!   so one chromosome's batch saturates all cores.
//! - [`PruneMode::ApproxMis`] — a deterministic parallel priority
//!   maximal-independent-set engine ([`approx_mis`]). Unlike the other
//!   two it does **not** reproduce the sweep's kept set: it computes the
//!   unique priority-MIS over the windowed `r² > T` conflict graph
//!   (priority `(MAF desc, seq asc)`), which keeps a true maximal
//!   independent set — typically a few more variants than the
//!   order-sensitive sweep. It parallelizes
//!   *within* a chromosome (rounds of a lazy conflict-aware scan) so it
//!   scales in variant-count mode where there are no physical gaps to
//!   split on.
//!
//! `Greedy` and `Parallel` produce **byte-identical** kept / pruned /
//! cluster output (asserted by [`tests::parallel_matches_greedy_across_sweeps`]
//! and the integration tests in
//! [crates/empiroar/tests/storage/ld_prune_test.rs](../../crates/empiroar/tests/storage/ld_prune_test.rs)).
//! `ApproxMis` intentionally diverges from both — its output is
//! bit-identical to the `mis_reference::priority_mis` oracle instead (see
//! [`approx_mis`] and the non-equivalence tests in [`tests`]).
//!
//! ## Window semantics
//!
//! `window_variants` is a cap on QC-passing sequence index, not on survivors
//! still in the kept set. `window_right_inclusive` takes
//! `origin.saturating_add(window_variants)` over the QC-pass sequence
//! (`ld_prune/source.rs` assigns `seq` only to variants that pass QC). A
//! partner already pruned stays inside that span and can still be compared
//! while it is alive. The pair must also lie within `window_kb`. The two
//! bounds are independent caps; a pair is compared only when within BOTH.
//! For a pure count window, set `window_kb` large enough that it never binds;
//! for a physical window, set `window_variants` large.
//!
//! empiroar slides one variant per origin. The equivalent invocation of
//! the `plink` binary, used as the interoperability oracle in the e2e
//! harness, is `plink --indep-pairwise <window_variants + 1> 1 <r2>`
//! (step 1, window expressed as a raw count one larger than empiroar's
//! maximum separation).
//!
//! ## Where this behaviour comes from
//!
//! empiroar aims to produce the same kept set as `plink --indep-pairwise`.
//! Permitted sources are published documentation,
//! `--help`, and observed output of the `plink` / `plink2` binaries. If
//! the kept sets disagree, the way to find out why is a decision trace
//! and a constructed fixture, not another implementation.
//!
//! Matching a tool's output is reachable that way because the parts that
//! decide the kept set all show up *in* the output:
//!
//! - **Which side of a pair survives** is visible in `.prune.in` on a
//!   fixture with known MAFs.
//! - **How the threshold treats an exact boundary** is visible from a
//!   fixture whose r² lands on it (`threshold_tie` in
//!   `tests/ld_prune_scan_probe/`).
//! - **Whether the window includes its right edge** is visible from a
//!   fixture with a variant placed at exactly the cap.
//! - **The resume cursor** — the rule that an ordered pair is decided at
//!   most once for the whole chromosome, and that a below-threshold pair
//!   does not advance the cursor — is visible because it *changes the kept
//!   set*. `tests/ld_prune_scan_probe/` demonstrates this in four
//!   variants: a fixture on which the cursor rules and the obvious
//!   alternative (decide every pair as soon as both endpoints are live)
//!   predict *different* kept sets, and `plink` returns the cursor's. Run
//!   it rather than taking this paragraph on trust. At chromosome scale
//!   the same rules are what moved kb-mode agreement from Jaccard 0.998 to
//!   1.000; the `--debug-decisions` flag dumps every pair the engine
//!   decides so a trace can be bisected against observed output, and that
//!   investigation is the cursor rule above: an ordered pair is decided at
//!   most once, and a below-threshold pair does not advance the cursor.
//!
//! The tie slop in [`pair_rule`] is likewise derived from our own f64 error
//! budget rather than inherited, and the module docs there show the
//! derivation. The normative statement of the algorithm is [`sweep`]'s
//! behaviour spec, which is written as a spec — implement against it, and
//! let the [`sweep`] unit tests and `crates/empiroar-ld/tests/ld_prune_test.rs`
//! prove the kept set.

use empiroar_genotype_io::genetic_entity_repo::BlockMetadata;
use std::collections::{HashMap, HashSet};

pub(crate) fn group_blocks_by_chromosome<'a>(
    blocks: &'a [BlockMetadata],
) -> HashMap<String, Vec<&'a BlockMetadata>> {
    let mut by_chrom: HashMap<String, Vec<&'a BlockMetadata>> = HashMap::new();
    for block in blocks {
        let chrom = block.chromosome.as_str();
        by_chrom.entry(chrom.to_string()).or_default().push(block);
    }
    by_chrom
}
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::ValueEnum;
use log::info;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot;
use empiroar_genotype_io::genetic_entity_repo::{BlockPlanRequest, GenotypeRepository};
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_identity::variant_source::PruneReceipt;
use empiroar_storage::{create_storage_backend, is_remote, StorageBackend};

mod approx_mis;
mod conflict_walk;
mod greedy_lazy;
pub(crate) mod kernel;
#[cfg(test)]
mod mis_reference;
pub(crate) mod model;
mod pair_rule;
pub(crate) mod polytope_bound;
mod resolve;
pub(crate) mod source;
mod sweep;
mod tiling;
mod two_phase;

pub use resolve::ClusterRecord;

use approx_mis::ApproxMisPruner;
use greedy_lazy::GreedyLazyPruner;
use model::{ChromContext, ChromosomePruneResult, ChromosomePruner};
use tiling::ParallelTilingPruner;
use two_phase::ParallelTwoPhasePruner;

/// Default block size for `plan_blocks` when streaming for LD pruning.
/// Same value the existing `parquet_ld` module uses for its bulk pair scan;
/// chosen to amortize parquet row-group decode cost without blowing past
/// the window memory budget.
const LD_PRUNE_BLOCK_VARIANTS: usize = 4096;

/// Whether the dense-fast-path packed-bit-plane LD kernel is enabled.
///
/// `Auto` is the default and resolves to on for every target
/// ([`DenseFastPath::is_enabled`]): NEON on aarch64, runtime-detected AVX2
/// on x86_64 (scalar when AVX2 is absent), scalar elsewhere.
///
/// `On` forces packing; `Off` disables it and routes every pair through
/// the canonical croaring kernel. The two modes are required to be
/// byte-equal at every test layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Default, Serialize, Deserialize)]
#[clap(rename_all = "lowercase")]
#[serde(rename_all = "snake_case")]
pub enum DenseFastPath {
    /// Per-platform default (see enum docs).
    #[default]
    Auto,
    /// Always pack dense missing-free variants and dispatch eligible
    /// pairs to the packed kernel.
    On,
    /// Never pack; route every pair through the canonical croaring
    /// kernel. Use this for forensic A/B benchmarks or when a bug is
    /// suspected in the packed path.
    Off,
}

/// How the LD engines use the genotype r² upper bound to skip pairs that
/// cannot reach the r² threshold, without running the r² kernel.
///
/// The bound comes from each variant's hom-ref / het / hom-alt counts. When
/// both variants are observed on every sample it is the sharp maximum of r².
/// With missing calls, r² is taken over jointly observed samples and the
/// counts only confine the genotype frequencies there; every mode keeps
/// output identical to `off`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Default, Serialize, Deserialize)]
#[clap(rename_all = "lowercase")]
#[serde(rename_all = "snake_case")]
pub enum R2BoundSkip {
    /// Skip only pairs where both variants are missing-free and the bound
    /// is below the threshold. Pairs with missing calls always run the r²
    /// kernel.
    #[default]
    Exact,
    /// Also skip pairs with missing calls when a guaranteed bound is below
    /// the threshold. Two sparse-carrier variants are bounded from their
    /// exact carrier counts over the jointly observed samples, with only the
    /// size of the overlap left open. Other pairs are bounded over every
    /// placement of the missing calls (every feasible genotype frequency on
    /// the jointly observed samples); pairs that bound cannot settle within
    /// a small search budget run the r² kernel.
    Fast,
    /// Never skip; every in-window pair runs the r² kernel.
    Off,
}

impl R2BoundSkip {
    /// Lowercase CLI / run-metadata spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            R2BoundSkip::Exact => "exact",
            R2BoundSkip::Fast => "fast",
            R2BoundSkip::Off => "off",
        }
    }

    /// How this mode settles a pair from each variant's `(het, hom-alt,
    /// missing)` counts: whether it is skipped, and the outcome label used in
    /// the log breakdown. For the `r2_bound_bench` example.
    #[doc(hidden)]
    pub fn bound_outcome(
        self,
        a: (u64, u64, u64),
        b: (u64, u64, u64),
        total_samples: u32,
        r2_threshold: f64,
    ) -> (bool, &'static str) {
        let aggs = |(het_ct, alt_ct, miss_ct)| model::VariantAggregates {
            het_ct,
            alt_ct,
            miss_ct,
        };
        let outcome = self.decide(&aggs(a), &aggs(b), total_samples, r2_threshold);
        (outcome.is_skip(), outcome.as_str())
    }
}

impl std::fmt::Display for R2BoundSkip {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl DenseFastPath {
    /// Resolve `Auto` against the build target. Pure function so tests
    /// and the CLI can both ask the same question.
    pub fn is_enabled(self) -> bool {
        match self {
            DenseFastPath::On => true,
            DenseFastPath::Off => false,
            DenseFastPath::Auto => {
                // v1 default: ON on every target. NEON is universally
                // available on aarch64; AVX2 is runtime-detected on
                // x86_64 (falls back to scalar); scalar is universally
                // faster than croaring on dense pairs in the POC bench.
                true
            }
        }
    }
}

/// Which QC-passing variants get packed bit-planes when the dense fast
/// path is enabled.
///
/// Both modes are output-identical (an unpacked variant simply takes the
/// bit-identical croaring kernel); they differ only in WHICH variants pay
/// the packing cost, so this is a perfimg / memory knob, not a math knob.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Default, Serialize, Deserialize)]
#[clap(rename_all = "lowercase")]
#[serde(rename_all = "snake_case")]
pub enum PackMode {
    /// Pack every QC-passing variant (three planes: het/alt/miss). This
    /// is the conservative default: a has-missing pair needs both sides
    /// packed for the fused kernel, and at WGS scale has-missing pairs
    /// include sparse variants too.
    #[default]
    All,
    /// Pack a variant only when a plane kernel could ever consume it:
    /// dense enough for the no-missing 4-term path
    /// (`>= DENSE_PACK_THRESHOLD` carriers) OR carrying any missing
    /// genotype. Sparse missing-free variants are left unpacked (every
    /// pair they take routes to croaring anyway), saving the pack cost
    /// and the per-variant plane memory. Equivalent to `All` on any
    /// dataset where every variant is dense or has missingness.
    Gated,
}

/// Per-chromosome scan strategy. See module docs for the trade-offs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Default, Serialize, Deserialize)]
#[clap(rename_all = "lowercase")]
#[serde(rename_all = "snake_case")]
pub enum PruneMode {
    /// Batched two-phase parallel scan. Parallel within each
    /// chromosome; chromosomes run sequentially.
    Parallel,
    /// Streaming lazy greedy sweep (default). Single-threaded per
    /// chromosome with on-demand r² and skip-already-dead-partner;
    /// parallel across chromosomes via the outer rayon `par_iter`. Best
    /// fit for whole-genome runs where cross-chromosome parallelism
    /// saturates cores without per-chromosome work-amplification.
    #[default]
    Greedy,
    /// Deterministic parallel priority maximal-independent-set engine
    /// ([`approx_mis`]). Deliberately **not** kept-set equivalent to the
    /// sweep: it computes the unique priority-MIS over the windowed
    /// `r² > T` conflict graph with priority `(MAF desc, seq asc)`, which
    /// keeps a true maximal independent set (often slightly MORE variants
    /// than the order-sensitive sweep — see the non-equivalence tests).
    /// Output is
    /// independent of thread count / scheduling and is bit-identical to
    /// the `mis_reference::priority_mis` oracle, NOT to
    /// [`PruneMode::Greedy`] / [`PruneMode::Parallel`]. Designed to
    /// parallelize within a single chromosome even in variant-count mode
    /// (where there are no physical gaps to split on).
    #[value(name = "approx-mis")]
    ApproxMis,
    /// Bounded-memory parallel engine that runs the **exact** same sweep
    /// on overlapping seq-tiles in parallel waves ([`tiling`]). Each
    /// tile carries a halo so its interior decisions match the global
    /// greedy; an adjacent-tile boundary check + fallback guarantees the
    /// output is byte-identical to [`PruneMode::Greedy`].
    /// Unlike [`PruneMode::Parallel`] it does greedy-level work (lazy
    /// dead-partner skip per tile, not the full static graph) and bounds
    /// peak memory to `O(threads × tile)` instead of holding the whole
    /// chromosome. Within-chrom parallelism for large single chromosomes.
    #[value(name = "parallel-tiling")]
    ParallelTiling,
}

/// Configuration for one `empiroar ld-prune` invocation.
#[derive(Debug, Clone)]
pub struct LdPruneConfig {
    /// Path to input Roar parquet directory (local or `gs://`).
    pub genetic_data_path: String,
    /// Directory where per-sample-set hive partitions are written.
    pub output_dir: PathBuf,
    /// How an existing chromosome partition is handled. Default is
    /// [`empiroar_storage::WriteMode::ErrorIfExists`].
    pub write_mode: empiroar_storage::WriteMode,
    /// Maximum r² between any retained pair within the window.
    pub r2_threshold: f64,
    /// Physical window size in kilobases.
    pub window_kb: u32,
    /// Maximum number of QC-passing variants between candidate pairs (raw
    /// count, including pruned variants — matches PLINK).
    pub window_variants: usize,
    /// Per-chromosome scan strategy.
    pub prune_mode: PruneMode,
    /// Anchors per Phase 1 / Phase 2 batch for [`PruneMode::Parallel`].
    /// `0` selects an auto value (`max(window_variants, 1024)`). Ignored
    /// by [`PruneMode::Greedy`].
    pub prune_batch_size: usize,
    /// Capacity of the background block-decode prefetch queue, in blocks.
    /// `0` selects the strategy default ([`PruneMode::Parallel`] -> 2,
    /// [`PruneMode::Greedy`] -> 1). `1` forces the synchronous
    /// `BlockDecodingSource` (no background thread). Values `>= 2` enable
    /// `PrefetchingBlockSource` with that channel capacity.
    pub prune_prefetch_depth: usize,
    /// How many blocks the prefetching source decodes **concurrently**
    /// (only effective for the within-chrom engines that use
    /// `PrefetchingBlockSource`: [`PruneMode::Parallel`] and
    /// [`PruneMode::ApproxMis`]). `0` selects an auto value
    /// (`min(rayon threads, 8)`); `1` reproduces the serial single-thread
    /// decode (the pre-parallel-decode baseline) for A/B benchmarking.
    /// Block decode is CPU-bound roaring deserialization and parallelizes
    /// ~3x, shrinking the serial-decode portion of the per-chromosome
    /// setup floor. Ignored by [`PruneMode::Greedy`] (it decodes
    /// synchronously and parallelizes across chromosomes instead).
    pub prune_decode_width: usize,
    /// Interior blocks per tile for [`PruneMode::ParallelTiling`]. `0`
    /// selects an auto default. Bounds peak memory: a wave holds
    /// `~threads × (tile_blocks + 2×halo)` blocks resident. Ignored by
    /// other modes.
    pub prune_tile_blocks: usize,
    /// Halo blocks on each side of a tile for [`PruneMode::ParallelTiling`]
    /// (cascade-absorption + forward window). `0` selects an auto default
    /// (`1` block, which exceeds `2×window_variants`). The boundary
    /// verifier widens this if it is ever insufficient. Ignored by other
    /// modes.
    pub prune_tile_halo_blocks: usize,
    /// Interior blocks per WAVE for [`PruneMode::ParallelTiling`]'s
    /// wave-scoped shared block cache. `0` selects an auto default. This is
    /// the peak-memory knob: one wave window (`~(wave_blocks + 2*halo)`
    /// blocks of decoded genotypes) is resident at a time. Within a wave,
    /// many fine sub-tiles (`prune_tile_blocks`) run over the shared
    /// resident slices. Ignored by other modes.
    pub prune_wave_blocks: usize,
    /// Hidden diagnostic: when `Some`, every conflicting pair the
    /// strategy decides is appended to this TSV file (chrom, then the
    /// scanner's and partner's seq/id/pos/maf, r2, outcome). Used only by
    /// `--debug-decisions`, to diff empiroar's decision sequence against
    /// another tool's observed output when kept sets disagree. Off by
    /// default.
    pub debug_decisions_path: Option<PathBuf>,
    /// Optional chromosome allowlist; empty = all chromosomes in the input.
    pub target_chromosomes: Vec<String>,
    /// Optional variant ID allowlist to restrict pruning candidates.
    /// Variants not in this set are silently skipped during streaming.
    pub variant_list_allowlist: Option<Vec<String>>,
    /// Sample sets to run pruning for, in order. The caller must populate
    /// at least one entry (use a single implicit `all_samples` entry when
    /// no sample-set config is provided).
    pub sample_sets: Vec<LdPruneSampleSet>,

    /// Dense-fast-path policy. See [`DenseFastPath`].
    pub dense_fast_path: DenseFastPath,
    /// Which variants get packed when the dense fast path is on. See
    /// [`PackMode`]. Default [`PackMode::All`] (current production
    /// behavior). Output-identical to `Gated`.
    pub pack_mode: PackMode,
    /// Which pairs every prune mode skips because their maximum genotype r²
    /// given their genotype counts is below [`Self::r2_threshold`]. Set via
    /// `--r2-bound-skip` on the CLI; see [`R2BoundSkip`].
    pub r2_bound_skip: R2BoundSkip,
}

/// Resolved per-sample-set inputs for the prune engine.
#[derive(Debug, Clone)]
pub struct LdPruneSampleSet {
    /// Sample set identifier; used as file-name prefix for outputs.
    pub sample_set_id: String,
    /// Sample IDs that define the LD/QC sample subset. `None` means
    /// "use every sample in the input Roar" (whole-Roar mode); `Some(ids)`
    /// causes `plan_blocks` to reindex decoded bitmaps to that subset.
    pub sample_ids: Option<Vec<String>>,
    /// Resolved variant-QC thresholds for this sample set (after layering
    /// CLI defaults + JSONL overrides via `SampleSetVariantQcConfig::with_defaults`).
    pub variant_qc: SampleSetVariantQcConfig,
}

/// Per-chromosome counters nested under the run sidecar's `sample_sets`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChromosomeStats {
    pub input: usize,
    pub qc_pass: usize,
    pub kept: usize,
    pub pruned: usize,
    /// Number of `pair_r2` evaluations the chromosome's Phase 1
    /// performed. The sweep over the graph (Phase 2) is O(graph) and
    /// effectively free, so this metric tracks the dominant cost.
    /// Greedy/parallel may differ because the lazy greedy engine skips
    /// pairs whose partner already died, while
    /// the parallel two-phase engine builds the complete static
    /// `ConflictGraph` and so cannot skip — informative asymmetry, kept
    /// set is byte-identical either way.
    #[serde(default)]
    pub comparisons: u64,
    /// Number of in-window (scanner, partner) pairs visited by the engine
    /// that were short-circuited because `partner` had already been
    /// pruned by an earlier decision. The lazy greedy engine fills this;
    /// the parallel two-phase engine reports `0` because its Phase 1
    /// builds the complete static graph without an alive-filter (it
    /// cannot skip). Together with `comparisons` this lets benchmarks
    /// attribute wall-time movement to per-pair kernel cost vs
    /// work-amount cut.
    #[serde(default)]
    pub skipped_dead: u64,
    /// Number of QC-passing variants for which the source built packed
    /// bit-planes. With the fused missing-aware kernel this covers
    /// **all** QC-passing variants (three planes: het/alt/miss), not
    /// just dense ones, because a has-missing pair needs both sides
    /// packed regardless of carrier count. `0` when `--dense-fast-path
    /// off`. (The dense-vs-sparse routing for no-missing pairs is
    /// decided per-pair from cached carrier counts, not from plane
    /// presence.)
    #[serde(default)]
    pub dense_packed_variants: u64,
    /// Number of `pair_r2` evaluations that took a packed-plane kernel
    /// rather than the croaring path: the no-missing 4-term kernel
    /// (both sides dense) plus the fused 9-term has-missing kernel
    /// (both sides dense, or combined missing count
    /// `>= MISS_FUSED_THRESHOLD`). Subset of
    /// [`Self::comparisons`]; the fused subset is broken out in
    /// [`Self::dense_packed_missing_pairs`].
    #[serde(default)]
    pub dense_packed_pairs: u64,
    /// Number of [`Self::dense_packed_pairs`] that took the fused
    /// 9-term has-missing kernel (both packed, at least one side
    /// missing, and either both sides dense or combined missing count
    /// `>= MISS_FUSED_THRESHOLD`).
    /// Always `<= dense_packed_pairs`. `0` when no variant carried
    /// (enough) missingness on the chromosome.
    #[serde(default)]
    pub dense_packed_missing_pairs: u64,
    /// Number of `pair_r2` evaluations that took the canonical croaring
    /// path (a sparse no-missing pair, or a has-missing pair with at
    /// least one sparse side and a trivially small missing set). Sum of this and
    /// [`Self::dense_packed_pairs`] equals [`Self::comparisons`].
    #[serde(default)]
    pub sparse_pairs: u64,
    /// Number of QC-passing variants for which the source built a dense
    /// [`crate::packed_dense`] bitset of `missings` (`miss_ct >=
    /// MISS_BITSET_THRESHOLD`). `0` when `--dense-fast-path off`.
    #[serde(default)]
    pub miss_bitset_variants: u64,
    /// Number of `pair_r2` evaluations routed to the bitset-missing fast
    /// path ([`crate::packed_dense::calculate_r2_bitset_missing`]): a
    /// has-missing pair with at least one sparse carrier set where both
    /// sides have a dense missings bitset. Subset of [`Self::sparse_pairs`]
    /// (these are not packed-plane pairs). Lets benchmarks attribute
    /// missing-data wall-time to the bitset path vs the croaring fallback.
    #[serde(default)]
    pub bitset_missing_pairs: u64,
    /// Number of priority-MIS rounds the [`PruneMode::ApproxMis`] engine
    /// took to converge on this chromosome. `0` for the greedy / parallel
    /// engines (they do not run rounds). The dominant risk for the MIS
    /// engine is round count, so benchmarks surface this to confirm it
    /// stays small (tens) on real data.
    #[serde(default)]
    pub rounds: u64,
    /// Number of in-window (anchor, partner) pairs visited by the engine
    /// that were short-circuited because the genotype r² upper bound was
    /// below the threshold. Populated by greedy, parallel, and approx-mis
    /// when the r² bound skip is active.
    #[serde(default)]
    pub r2_bound_skipped: u64,
    /// The three files this run wrote for the chromosome, flattened onto
    /// the row as `prune_in_path` / `prune_out_path` / `clusters_path`.
    /// Empty when this run wrote nothing for the chromosome -- write-time
    /// skips leave the provisional row empty, and older payloads predate
    /// the fields entirely. Must stay the last field: flattening keeps
    /// the keys at the end of the serialized object.
    #[serde(flatten)]
    pub receipt: PruneReceipt,
}

/// Sample-set counters returned by the engine and nested under
/// `analysis_specific.sample_sets` in the run sidecar.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SampleSetSummary {
    pub sample_set_id: String,
    pub r2_threshold: f64,
    pub window_kb: u32,
    pub window_variants: usize,
    pub prune_mode: PruneMode,
    #[serde(default)]
    pub prune_batch_size: usize,
    #[serde(default)]
    pub prune_prefetch_depth: usize,
    #[serde(default)]
    pub prune_decode_width: usize,
    #[serde(default)]
    pub prune_tile_blocks: usize,
    #[serde(default)]
    pub prune_tile_halo_blocks: usize,
    #[serde(default)]
    pub prune_wave_blocks: usize,
    /// Dense-fast-path policy this run used. `Auto` is recorded as the
    /// resolved choice (`On` or `Off`) so future re-analysis can tell
    /// which math path produced these outputs.
    #[serde(default)]
    pub dense_fast_path: DenseFastPath,
    /// Resolved boolean form for human readability; redundant with
    /// `dense_fast_path` but cheap to write.
    #[serde(default)]
    pub dense_fast_path_enabled: bool,
    /// Tie-break rule the run used. An owned `String` rather than a
    /// `&'static str`: a `&'static str` field pins the derived `Deserialize`
    /// to `'static`-outliving inputs, so the persisted envelope payload (or
    /// the same JSON handed to the PyO3 value types) could never be parsed
    /// back. Serialization is unchanged.
    pub tie_break: String,
    pub source_path: String,
    pub sample_count_for_ld: u32,
    /// Defaulted so payloads written without this field (the Python parser
    /// defaulted it to `{}`) still deserialize; the Rust
    /// writer always emits it.
    #[serde(default)]
    pub variant_qc: SampleSetVariantQcConfig,
    pub total_input: usize,
    pub total_qc_pass: usize,
    pub total_kept: usize,
    pub total_pruned: usize,
    pub per_chromosome: Vec<(String, ChromosomeStats)>,
    pub elapsed_seconds: f64,
    pub package_version: String,
    pub pruned_at_utc: String,
}

/// Aggregate per-sample-set result returned by [`prune_sample_set`].
#[derive(Debug, Default)]
pub struct SampleSetPruneResult {
    /// Retained variant IDs in `(chrom_sort_key, position)` order.
    pub kept: Vec<KeptVariant>,
    /// Pruned variant IDs in `(chrom_sort_key, position)` order.
    pub pruned: Vec<PrunedVariant>,
    /// Cluster records: each removed variant maps to the final retained
    /// representative (after union-find chain resolution).
    pub clusters: Vec<ClusterRecord>,
    /// Per-chromosome counters, ordered by canonical chromosome sort key.
    pub per_chromosome: Vec<(String, ChromosomeStats)>,
    pub total_input: usize,
    pub total_qc_pass: usize,
    pub total_kept: usize,
    pub total_pruned: usize,
    /// Sum of [`ChromosomeStats::comparisons`] across chromosomes.
    pub total_comparisons: u64,
    /// Sum of [`ChromosomeStats::skipped_dead`] across chromosomes.
    pub total_skipped_dead: u64,
    /// Chromosome partitions left untouched because `append-skip-existing`
    /// found one of the three prune files.
    pub skipped_partitions: usize,
}

#[derive(Debug, Clone)]
pub struct KeptVariant {
    pub variant_id: String,
    pub chrom: String,
    pub position: u64,
    pub maf: f64,
}

#[derive(Debug, Clone)]
pub struct PrunedVariant {
    pub variant_id: String,
    pub chrom: String,
    pub position: u64,
    pub maf: f64,
    pub representative_id: String,
    pub r2_at_removal: f64,
}

/// Per-sample-set summaries plus chromosome partitions left untouched.
///
/// `skipped_partitions` is the sum across sample sets. It is `0` unless the
/// write mode is `append-skip-existing` and a partition already held one of
/// the three prune files.
#[derive(Debug)]
pub struct LdPruneRun {
    pub summaries: Vec<SampleSetSummary>,
    pub skipped_partitions: usize,
}

impl std::ops::Deref for LdPruneRun {
    type Target = [SampleSetSummary];

    fn deref(&self) -> &Self::Target {
        &self.summaries
    }
}

/// Top-level entry: run pruning for every sample set in `config.sample_sets`
/// (sequentially), write outputs, and return per-sample-set summaries.
pub fn run_ld_prune(
    repo: &dyn GenotypeRepository,
    repo_total_samples: u32,
    config: &LdPruneConfig,
) -> Result<LdPruneRun, Box<dyn Error>> {
    if config.sample_sets.is_empty() {
        return Err(
            "ld-prune: no sample sets configured (caller must populate at least one)".into(),
        );
    }
    if !(0.0..=1.0).contains(&config.r2_threshold) {
        return Err(format!(
            "ld-prune: --r2 must be in [0.0, 1.0], got {}",
            config.r2_threshold
        )
        .into());
    }
    if config.window_kb == 0 {
        return Err("ld-prune: --window-kb must be > 0".into());
    }
    if config.window_variants < 2 {
        return Err("ld-prune: --window-variants must be >= 2".into());
    }
    let entity_type = repo.genetic_entity_type();
    if !entity_type.is_positional() {
        return Err(format!(
            "ld-prune is defined only for positional entities; dataset entity type is \
             {entity_type}."
        )
        .into());
    }

    let output_storage = open_output_storage(&config.output_dir)?;
    let decode_io_at_start = DecodeIoSnapshot::capture();
    let mut decode_guard = crate::parquet_ld::DecodeStatsGuard {
        started: &decode_io_at_start,
        armed: true,
    };

    let allowlist_set: Option<HashSet<String>> = config
        .variant_list_allowlist
        .as_ref()
        .map(|v| v.iter().cloned().collect());

    let mut summaries = Vec::with_capacity(config.sample_sets.len());
    let mut skipped_partitions = 0usize;

    for ss in &config.sample_sets {
        let (chrom_filter, presweep_skipped) =
            prune_chromosomes_to_run(repo, config, output_storage.as_ref(), &ss.sample_set_id)?;
        skipped_partitions += presweep_skipped;

        let start = std::time::Instant::now();
        let sample_count_for_ld = ld_sample_count(ss, repo_total_samples);
        info!(
            "{}",
            sample_set_header(ss, sample_count_for_ld, config.prune_mode)
        );

        let result = prune_sample_set(
            repo,
            repo_total_samples,
            config,
            ss,
            chrom_filter.as_ref(),
            allowlist_set.as_ref(),
        )?;
        let elapsed = start.elapsed().as_secs_f64();
        info!(
            "ld-prune: '{}' ({}) kept={} pruned={} comparisons={} skipped_dead={} in {:.2}s",
            ss.sample_set_id,
            qc_tally(result.total_input, result.total_qc_pass),
            result.total_kept,
            result.total_pruned,
            result.total_comparisons,
            result.total_skipped_dead,
            elapsed
        );

        // Provisional summary built before the write: `record_on` patches
        // the per-chromosome receipts into these rows afterwards, so a
        // row never names files that this run did not write.
        let mut summary = sample_set_summary(config, ss, sample_count_for_ld, &result, elapsed);

        let report = write_sample_set_outputs(
            &config.output_dir,
            output_storage.as_ref(),
            &result,
            &ss.sample_set_id,
            config.write_mode,
        )?;
        skipped_partitions += report.record_on(&mut summary)?;
        summaries.push(summary);
    }

    decode_guard.armed = false;
    crate::parquet_ld::log_decode_stats(&decode_io_at_start);

    Ok(LdPruneRun {
        summaries,
        skipped_partitions,
    })
}

/// Build a strategy instance from a `PruneMode` + batch size. Boxed because
/// callers store the result behind `&dyn ChromosomePruner` to dispatch the
/// per-chromosome loop polymorphically without cloning the strategy.
fn build_strategy(
    mode: PruneMode,
    prune_batch_size: usize,
    tile_blocks: usize,
    tile_halo_blocks: usize,
    wave_blocks: usize,
) -> Box<dyn ChromosomePruner> {
    match mode {
        PruneMode::Greedy => Box::new(GreedyLazyPruner),
        PruneMode::Parallel => Box::new(ParallelTwoPhasePruner {
            batch_size: prune_batch_size,
        }),
        PruneMode::ApproxMis => Box::new(ApproxMisPruner { wave_blocks }),
        PruneMode::ParallelTiling => Box::new(ParallelTilingPruner {
            tile_blocks,
            tile_halo_blocks,
            wave_blocks,
        }),
    }
}

/// Run pruning for one sample set: plan blocks once with the sample filter
/// (so decoded bitmaps are reindexed to the subset), group by chromosome,
/// then dispatch each chromosome to the configured strategy. Greedy uses
/// outer parallelism (one chromosome per rayon task); parallel runs
/// chromosomes sequentially so each one saturates all cores via Phase 1.
pub fn prune_sample_set(
    repo: &dyn GenotypeRepository,
    repo_total_samples: u32,
    config: &LdPruneConfig,
    sample_set: &LdPruneSampleSet,
    chrom_filter: Option<&HashSet<String>>,
    allowlist: Option<&HashSet<String>>,
) -> Result<SampleSetPruneResult, Box<dyn Error>> {
    // Plan against the candidate universe rather than the whole dataset. Both
    // restrictions the engine otherwise applies only after decoding are
    // expressible as pruning: the chromosome allowlist, and — when a variant
    // allowlist is set — the candidate *positions*, which let `plan_blocks` skip
    // whole files and row groups whose position range holds no candidate. That
    // is safe because the allowlist is this path's candidate universe too (it is
    // handed to every decode via `ChromContext::allowlist`), so a skipped row
    // group could not have contributed a variant.
    //
    // `pruning_hint()` deliberately drops the strict id set, so no `RowFilter`
    // reaches the decode and — with block formation left unaligned — this change
    // is position-based pruning only. This is the PLINK-parity path: an id
    // pushdown here is a separate change, gated on its own parity run.
    let planning_plan = crate::parquet_ld::planning_selection_plan(chrom_filter, allowlist)
        .map(|plan| plan.pruning_hint());
    let decode_scope =
        crate::parquet_ld::sample_decode_scope(repo, sample_set.sample_ids.as_deref());
    let mut request = BlockPlanRequest::new(LD_PRUNE_BLOCK_VARIANTS)
        .with_selection_plan_opt(planning_plan.as_ref());
    if let Some(ids) = sample_set.sample_ids.as_deref() {
        request = request.with_sample_filter(ids);
    }
    if let Some(scope) = decode_scope.as_ref() {
        request = request.with_decode_scope(scope);
    }
    let blocks = repo
        .plan_blocks(&request)
        .map_err(|e| format!("plan_blocks failed: {e}"))?;

    let total_samples_for_ld = ld_sample_count(sample_set, repo_total_samples);

    let mut by_chrom = group_blocks_by_chromosome(&blocks);
    if let Some(filter) = chrom_filter {
        by_chrom.retain(|chrom, _| filter.contains(chrom));
    }
    // `block_index` is assigned in `(chrom, min_position)` order by the
    // planner; sort inside each chromosome to undo HashMap iteration
    // shuffle before we hand the block list to the strategy.
    for blocks in by_chrom.values_mut() {
        blocks.sort_by_key(|b: &&BlockMetadata| b.block_index);
    }

    let strategy = build_strategy(
        config.prune_mode,
        config.prune_batch_size,
        config.prune_tile_blocks,
        config.prune_tile_halo_blocks,
        config.prune_wave_blocks,
    );

    let trace: Option<std::sync::Arc<crate::ld_prune::resolve::DecisionTrace>> =
        match config.debug_decisions_path.as_deref() {
            Some(path) => Some(std::sync::Arc::new(
                crate::ld_prune::resolve::DecisionTrace::new(path).map_err(|e| {
                    format!(
                        "failed to open debug decisions trace at {}: {}",
                        path.display(),
                        e
                    )
                })?,
            )),
            None => None,
        };

    let planned_variants: u64 = by_chrom
        .values()
        .flatten()
        .map(|block| block.total_variants as u64)
        .sum();
    let progress = empiroar_runtime::progress::ProgressReporter::new(
        "ld-prune",
        "planned variants",
        planned_variants,
        true,
        empiroar_runtime::progress::DEFAULT_PROGRESS_INTERVAL_SECS,
    );

    let run_chrom =
        |chrom: &String,
         blocks_for_chrom: &Vec<&empiroar_genotype_io::genetic_entity_repo::BlockMetadata>|
         -> Result<(String, ChromosomePruneResult), empiroar_core::cancel::Cancelled> {
            empiroar_core::cancel::check_cancelled()?;
            let ctx = ChromContext {
                chrom: chrom.as_str(),
                blocks: blocks_for_chrom.as_slice(),
                total_samples_for_ld,
                qc: &sample_set.variant_qc,
                r2_threshold: config.r2_threshold,
                window_kb: config.window_kb,
                window_variants: config.window_variants,
                allowlist,
                prefetch_depth: config.prune_prefetch_depth,
                decode_width: config.prune_decode_width,
                trace: trace.clone(),
                dense_fast_path_on: config.dense_fast_path.is_enabled(),
                pack_gated: config.pack_mode == PackMode::Gated,
                r2_bound_skip: config.r2_bound_skip,
            };
            let chrom_start = std::time::Instant::now();
            let chrom_result = strategy.prune(&ctx);
            let chrom_elapsed = chrom_start.elapsed().as_secs_f64();
            // The candidate count excludes rows dropped by the variant list.
            // Credit the same planned rows used to size the progress total.
            progress.add(
                blocks_for_chrom
                    .iter()
                    .map(|block| block.total_variants as u64)
                    .sum(),
            );
            info!(
                "{}",
                chromosome_line(chrom, &chrom_result.stats, chrom_elapsed)
            );
            if empiroar_core::cancel::is_cancelled() {
                Err(empiroar_core::cancel::Cancelled)
            } else {
                Ok((chrom.clone(), chrom_result))
            }
        };

    let chrom_results: Vec<(String, ChromosomePruneResult)> =
        if strategy.prefers_outer_parallelism() {
            by_chrom
                .par_iter()
                .map(|(chrom, blocks_for_chrom)| run_chrom(chrom, blocks_for_chrom))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            by_chrom
                .iter()
                .map(|(chrom, blocks_for_chrom)| run_chrom(chrom, blocks_for_chrom))
                .collect::<Result<Vec<_>, _>>()?
        };
    debug_assert_eq!(
        progress.done(),
        progress.total(),
        "completed pruning must credit all planned work"
    );

    let mut ordered: Vec<(String, ChromosomePruneResult)> = chrom_results;
    ordered.sort_by(|a, b| {
        empiroar_core::chromosome::sort_key(&a.0)
            .cmp(&empiroar_core::chromosome::sort_key(&b.0))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut out = SampleSetPruneResult::default();
    for (chrom, chrom_result) in ordered {
        let stats = chrom_result.stats.clone();
        out.total_input += stats.input;
        out.total_qc_pass += stats.qc_pass;
        out.total_kept += stats.kept;
        out.total_pruned += stats.pruned;
        out.total_comparisons += stats.comparisons;
        out.total_skipped_dead += stats.skipped_dead;
        out.per_chromosome.push((chrom.clone(), stats.clone()));
        out.kept.extend(chrom_result.kept);
        out.pruned.extend(chrom_result.pruned);
        out.clusters.extend(chrom_result.clusters);
    }
    Ok(out)
}

/// Assemble one sample set's run summary.
fn sample_set_summary(
    config: &LdPruneConfig,
    ss: &LdPruneSampleSet,
    sample_count_for_ld: u32,
    result: &SampleSetPruneResult,
    elapsed: f64,
) -> SampleSetSummary {
    SampleSetSummary {
        sample_set_id: ss.sample_set_id.clone(),
        r2_threshold: config.r2_threshold,
        window_kb: config.window_kb,
        window_variants: config.window_variants,
        prune_mode: config.prune_mode,
        prune_batch_size: config.prune_batch_size,
        prune_prefetch_depth: config.prune_prefetch_depth,
        prune_decode_width: config.prune_decode_width,
        prune_tile_blocks: config.prune_tile_blocks,
        prune_tile_halo_blocks: config.prune_tile_halo_blocks,
        prune_wave_blocks: config.prune_wave_blocks,
        dense_fast_path: config.dense_fast_path,
        dense_fast_path_enabled: config.dense_fast_path.is_enabled(),
        tie_break: "keep_higher_maf".to_string(),
        source_path: config.genetic_data_path.clone(),
        sample_count_for_ld,
        variant_qc: ss.variant_qc.clone(),
        total_input: result.total_input,
        total_qc_pass: result.total_qc_pass,
        total_kept: result.total_kept,
        total_pruned: result.total_pruned,
        per_chromosome: result.per_chromosome.clone(),
        elapsed_seconds: elapsed,
        package_version: empiroar_runtime::package_version().to_string(),
        pruned_at_utc: chrono::Utc::now().to_rfc3339(),
    }
}

// --- Output writers ---

fn open_output_storage(output_dir: &Path) -> Result<Arc<dyn StorageBackend>, Box<dyn Error>> {
    let uri = output_dir.to_string_lossy();
    if !is_remote(&uri) {
        std::fs::create_dir_all(output_dir).map_err(|e| {
            format!(
                "Failed to create output directory '{}': {e}",
                output_dir.display()
            )
        })?;
    }
    // A remote output consumes the accepted storage policy; a local
    // output never consults the owner.
    create_storage_backend(&uri).map_err(|e| e.to_string().into())
}

/// Chromosomes this sample set's sweep should open, and partitions already skipped.
///
/// `None` means every chromosome. Only `append-skip-existing` lists output:
/// an occupied partition is omitted and claimed chromosomes are the rest.
pub(crate) fn prune_chromosomes_to_run(
    repo: &dyn GenotypeRepository,
    config: &LdPruneConfig,
    storage: &dyn StorageBackend,
    sample_set_id: &str,
) -> Result<(Option<HashSet<String>>, usize), Box<dyn Error>> {
    if config.write_mode != empiroar_storage::WriteMode::AppendSkipExisting {
        let filter = (!config.target_chromosomes.is_empty())
            .then(|| config.target_chromosomes.iter().cloned().collect());
        return Ok((filter, 0));
    }
    let requested = if config.target_chromosomes.is_empty() {
        repo.dataset_chromosomes()
    } else {
        config.target_chromosomes.clone()
    };
    let root = config.output_dir.to_string_lossy();
    let marker = empiroar_storage::PartitionMarker::any_of(&[
        crate::prune_partition::PRUNE_IN,
        crate::prune_partition::PRUNE_OUT,
        crate::prune_partition::CLUSTERS_TSV,
    ]);
    let mut keep = HashSet::new();
    let mut skipped = 0usize;
    for chrom in &requested {
        let dir = crate::prune_partition::partition_dir(storage, &root, sample_set_id, chrom)?;
        let occupied = empiroar_storage::PartitionWrite::occupied(storage, &dir, marker)
            .map_err(|err| err.to_string())?;
        if occupied {
            info!("ld-prune: skipping {sample_set_id} chromosome {chrom} (append-skip-existing)");
            skipped += 1;
        } else {
            keep.insert(chrom.clone());
        }
    }
    claim_prune_chromosomes(config, storage, sample_set_id, &keep)?;
    Ok((Some(keep), skipped))
}

fn claim_prune_chromosomes(
    config: &LdPruneConfig,
    storage: &dyn StorageBackend,
    sample_set_id: &str,
    chromosomes: &HashSet<String>,
) -> Result<(), Box<dyn Error>> {
    if config.write_mode != empiroar_storage::WriteMode::AppendSkipExisting {
        return Ok(());
    }
    let root = config.output_dir.to_string_lossy();
    let owner = empiroar_genotype_io::parquet_utils::ClaimOwner::from_env();
    let sample_set_segment = empiroar_storage::partition_encoding::build_partition_segment(
        empiroar_storage::partition_columns::SAMPLE_SET_ID,
        sample_set_id,
    )?;
    let parent = storage.join_path(root.trim_end_matches('/'), &sample_set_segment);
    let mut chromosomes: Vec<&String> = chromosomes.iter().collect();
    chromosomes.sort();
    for chrom in chromosomes {
        empiroar_genotype_io::parquet_utils::claim_chromosome(&parent, chrom, &owner, storage)
            .map_err(|err| err.to_string())?;
    }
    Ok(())
}

/// What one sample-set's output write did: partitions skipped by the
/// write-mode race, plus a receipt per chromosome whose three writes all
/// succeeded. A receipt is appended only after the third write returns,
/// so an interrupted run never claims an incomplete triple.
#[derive(Debug, Default)]
struct SampleSetWriteReport {
    skipped_partitions: usize,
    receipts: Vec<(String, PruneReceipt)>,
}

impl SampleSetWriteReport {
    /// Patch the receipts into the provisional summary's `per_chromosome`
    /// rows and return the skip count.
    ///
    /// Pre-sweep-skipped chromosomes have no row at all (their absence is
    /// the record); write-time-skipped rows exist and keep their empty
    /// path defaults. A receipt whose chromosome has no row means the
    /// writer and the provisional summary drifted apart -- an error, not
    /// a silently dropped path.
    fn record_on(self, summary: &mut SampleSetSummary) -> Result<usize, Box<dyn Error>> {
        for (chrom, receipt) in self.receipts {
            let Some((_, stats)) = summary
                .per_chromosome
                .iter_mut()
                .find(|(name, _)| name == &chrom)
            else {
                return Err(
                    format!("ld-prune: receipt for chromosome {chrom} has no summary row").into(),
                );
            };
            stats.receipt = receipt;
        }
        Ok(self.skipped_partitions)
    }
}

fn write_sample_set_outputs(
    output_dir: &Path,
    storage: &dyn StorageBackend,
    result: &SampleSetPruneResult,
    sample_set_id: &str,
    write_mode: empiroar_storage::WriteMode,
) -> Result<SampleSetWriteReport, Box<dyn Error>> {
    let root = output_dir.to_string_lossy();
    let mut written_kept = 0usize;
    let mut written_pruned = 0usize;
    let mut report = SampleSetWriteReport::default();
    // Rows arrive grouped by chromosome in the same order as
    // `per_chromosome`, so each partition is one contiguous slice.
    let mut kept_at = 0usize;
    let mut pruned_at = 0usize;
    let mut clusters_at = 0usize;
    for (chrom, _) in &result.per_chromosome {
        let files = crate::prune_partition::prepare_partition(
            storage,
            &root,
            sample_set_id,
            chrom,
            write_mode,
        )?;
        let kept_end = end_of_chrom(&result.kept, kept_at, chrom, |row| &row.chrom);
        let pruned_end = end_of_chrom(&result.pruned, pruned_at, chrom, |row| &row.chrom);
        let cluster_end = end_of_chrom(&result.clusters, clusters_at, chrom, |row| &row.chrom);
        let Some(files) = files else {
            info!("ld-prune: skipped partition {sample_set_id} chromosome {chrom}");
            report.skipped_partitions += 1;
            kept_at = kept_end;
            pruned_at = pruned_end;
            clusters_at = cluster_end;
            continue;
        };
        let kept = &result.kept[kept_at..kept_end];
        let pruned = &result.pruned[pruned_at..pruned_end];
        let clusters = &result.clusters[clusters_at..cluster_end];
        storage
            .write_file(&files.prune_in, kept_file_bytes(kept))
            .map_err(|e| e.to_string())?;
        storage
            .write_file(&files.prune_out, pruned_file_bytes(pruned))
            .map_err(|e| e.to_string())?;
        storage
            .write_file(&files.clusters, cluster_file_bytes(clusters))
            .map_err(|e| e.to_string())?;
        // Only now, with all three writes succeeded, is the triple claimed.
        report.receipts.push((chrom.clone(), files.receipt.clone()));
        written_kept += kept.len();
        written_pruned += pruned.len();
        kept_at = kept_end;
        pruned_at = pruned_end;
        clusters_at = cluster_end;
        info!(
            "ld-prune: wrote {} ({} kept), {} ({} pruned)",
            files.prune_in,
            kept.len(),
            files.prune_out,
            pruned.len(),
        );
    }
    info!(
        "ld-prune: sample set '{sample_set_id}' wrote {written_kept} kept and {written_pruned} pruned across hive partitions"
    );
    Ok(report)
}

fn end_of_chrom<T>(rows: &[T], start: usize, chrom: &str, chrom_of: impl Fn(&T) -> &str) -> usize {
    rows[start..]
        .iter()
        .position(|row| chrom_of(row) != chrom)
        .map(|offset| start + offset)
        .unwrap_or(rows.len())
}

fn kept_file_bytes(kept: &[KeptVariant]) -> Vec<u8> {
    let mut out = String::new();
    for v in kept {
        out.push_str(&v.variant_id);
        out.push('\n');
    }
    out.into_bytes()
}

fn pruned_file_bytes(pruned: &[PrunedVariant]) -> Vec<u8> {
    let mut out = String::new();
    for v in pruned {
        out.push_str(&v.variant_id);
        out.push('\n');
    }
    out.into_bytes()
}

fn cluster_file_bytes(clusters: &[ClusterRecord]) -> Vec<u8> {
    let mut out = String::from("representative_variant_id\tclustered_variant_id\tr2_at_removal\n");
    for c in clusters {
        out.push_str(&format!(
            "{}\t{}\t{:.6}\n",
            c.representative_id, c.clustered_id, c.r2_at_removal
        ));
    }
    out.into_bytes()
}

/// Samples the LD and QC math runs over: the subset when one is set, else the whole Roar.
fn ld_sample_count(sample_set: &LdPruneSampleSet, repo_total_samples: u32) -> u32 {
    match &sample_set.sample_ids {
        Some(ids) => ids.len() as u32,
        None => repo_total_samples,
    }
}

fn sample_set_header(sample_set: &LdPruneSampleSet, samples: u32, mode: PruneMode) -> String {
    format!(
        "ld-prune: sample set '{}' (samples={}, mode={:?}, variant_qc={})",
        sample_set.sample_set_id,
        samples,
        mode,
        crate::parquet_ld::describe_variant_qc(&sample_set.variant_qc),
    )
}

/// `input` already excludes variants outside the plan, so the only exclusion is QC.
fn qc_tally(input: usize, qc_pass: usize) -> empiroar_runtime::filter_tally::FilterTally {
    empiroar_runtime::filter_tally::FilterTally::new("variants", input)
        .excluded("variant QC / monomorphic", input.saturating_sub(qc_pass))
        .with_remaining(qc_pass)
}

fn chromosome_line(chrom: &str, stats: &ChromosomeStats, elapsed_secs: f64) -> String {
    format!(
        "ld-prune: chrom={} ({}) kept={} pruned={} ({:.2}s)",
        chrom,
        qc_tally(stats.input, stats.qc_pass),
        stats.kept,
        stats.pruned,
        elapsed_secs
    )
}

#[cfg(test)]
mod log_line_tests {
    use super::*;

    fn sample_set(ids: Option<Vec<&str>>) -> LdPruneSampleSet {
        LdPruneSampleSet {
            sample_set_id: "eur".to_string(),
            sample_ids: ids.map(|ids| ids.into_iter().map(String::from).collect()),
            variant_qc: SampleSetVariantQcConfig {
                min_maf: Some(0.01),
                ..SampleSetVariantQcConfig::default()
            },
        }
    }

    #[test]
    fn sample_count_is_the_subset_size_or_the_whole_roar() {
        assert_eq!(ld_sample_count(&sample_set(None), 500), 500);
        assert_eq!(
            ld_sample_count(&sample_set(Some(vec!["a", "b", "c"])), 500),
            3
        );
        assert_eq!(ld_sample_count(&sample_set(Some(Vec::new())), 500), 0);
    }

    #[test]
    fn sample_set_header_names_samples_mode_and_variant_qc() {
        let line = sample_set_header(&sample_set(Some(vec!["a", "b"])), 2, PruneMode::Greedy);
        assert!(
            line.starts_with("ld-prune: sample set 'eur' (samples=2, mode=Greedy, variant_qc="),
            "{line}"
        );
        assert!(line.contains("min_maf=0.01"), "{line}");
    }

    #[test]
    fn chromosome_line_carries_the_qc_tally() {
        let stats = ChromosomeStats {
            input: 120,
            qc_pass: 100,
            kept: 60,
            pruned: 40,
            ..ChromosomeStats::default()
        };
        assert_eq!(
            chromosome_line("chr2", &stats, 1.5),
            "ld-prune: chrom=chr2 (120 variants loaded; 20 excluded by variant QC / \
             monomorphic; 100 remaining) kept=60 pruned=40 (1.50s)"
        );
    }

    #[test]
    fn qc_tally_omits_the_exclusion_when_every_variant_passes() {
        assert_eq!(qc_tally(50, 50).to_string(), "50 variants loaded");
        assert_eq!(qc_tally(0, 0).to_string(), "0 variants loaded");
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod chromosome_stats_wire_tests {
    use super::*;

    /// Captured from the flat-field struct before the receipt moved onto
    /// the shared type; sidecars already on disk carry exactly these bytes.
    const POPULATED_ROW: &str = concat!(
        r#"{"input":1,"qc_pass":2,"kept":3,"pruned":4,"comparisons":5,"skipped_dead":6,"#,
        r#""dense_packed_variants":7,"dense_packed_pairs":8,"dense_packed_missing_pairs":9,"#,
        r#""sparse_pairs":10,"miss_bitset_variants":11,"bitset_missing_pairs":12,"rounds":13,"#,
        r#""r2_bound_skipped":14,"#,
        r#""prune_in_path":"sample_set_id=EUR/chrom=chr21/prune.in","#,
        r#""prune_out_path":"sample_set_id=EUR/chrom=chr21/prune.out","#,
        r#""clusters_path":"sample_set_id=EUR/chrom=chr21/clusters.tsv"}"#,
    );

    fn populated_stats() -> ChromosomeStats {
        ChromosomeStats {
            input: 1,
            qc_pass: 2,
            kept: 3,
            pruned: 4,
            comparisons: 5,
            skipped_dead: 6,
            dense_packed_variants: 7,
            dense_packed_pairs: 8,
            dense_packed_missing_pairs: 9,
            sparse_pairs: 10,
            miss_bitset_variants: 11,
            bitset_missing_pairs: 12,
            rounds: 13,
            r2_bound_skipped: 14,
            receipt: chr21_receipt(),
        }
    }

    fn chr21_receipt() -> PruneReceipt {
        PruneReceipt {
            prune_in_path: "sample_set_id=EUR/chrom=chr21/prune.in".to_string(),
            prune_out_path: "sample_set_id=EUR/chrom=chr21/prune.out".to_string(),
            clusters_path: "sample_set_id=EUR/chrom=chr21/clusters.tsv".to_string(),
        }
    }

    #[test]
    fn a_populated_receipt_serializes_byte_identically_to_the_flat_row() {
        assert_eq!(
            serde_json::to_string(&populated_stats()).unwrap(),
            POPULATED_ROW
        );
    }

    #[test]
    fn a_populated_row_round_trips_through_the_receipt() {
        let stats: ChromosomeStats = serde_json::from_str(POPULATED_ROW).unwrap();
        assert_eq!(stats.r2_bound_skipped, 14);
        assert_eq!(stats.receipt, chr21_receipt());
        assert_eq!(serde_json::to_string(&stats).unwrap(), POPULATED_ROW);
    }

    /// Sidecars written before the receipt existed have no path keys.
    #[test]
    fn a_row_without_the_receipt_fields_deserializes_with_empty_paths() {
        let stats: ChromosomeStats = serde_json::from_str(
            r#"{"input":10,"qc_pass":9,"kept":5,"pruned":4,"comparisons":12}"#,
        )
        .unwrap();
        assert_eq!(
            (stats.input, stats.qc_pass, stats.kept, stats.pruned),
            (10, 9, 5, 4)
        );
        assert_eq!(stats.comparisons, 12);
        assert_eq!(stats.receipt, PruneReceipt::default());
    }
}

#[cfg(test)]
mod prune_partition_claim_tests {
    use super::*;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_genotype_io::genetic_entity_repo::{
        BlockMetadata, BlockPlanRequest, GenericResult, GeneticEntityIterator, GenotypeRepository,
    };
    use empiroar_storage::LocalStorageBackend;

    /// Reports a fixed chromosome list. Claim filtering never plans or decodes.
    struct ChromosomeListRepo {
        chromosomes: Vec<String>,
    }

    impl GenotypeRepository for ChromosomeListRepo {
        fn get_by_variant_id(
            &self,
            _variant_id: &str,
        ) -> GenericResult<Option<ETXRoaringGenotype>> {
            unreachable!("claim filter does not decode")
        }

        fn get_by_variant_ids(
            &self,
            _variant_ids: &[String],
        ) -> GenericResult<GeneticEntityIterator<'_>> {
            unreachable!("claim filter does not decode")
        }

        fn stream_by_position(
            &self,
            _chromosome: &str,
            _start_pos: u64,
            _end_pos: u64,
        ) -> GenericResult<GeneticEntityIterator<'_>> {
            unreachable!("claim filter does not decode")
        }

        fn stream_variants(
            &self,
            _chunk_size: usize,
            _sample_filter: Option<&[String]>,
        ) -> GenericResult<GeneticEntityIterator<'_>> {
            unreachable!("claim filter does not decode")
        }

        fn plan_blocks(
            &self,
            _request: &BlockPlanRequest<'_>,
        ) -> GenericResult<Vec<BlockMetadata>> {
            unreachable!("claim filter does not plan")
        }

        fn dataset_chromosomes(&self) -> Vec<String> {
            self.chromosomes.clone()
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    fn config(output_dir: std::path::PathBuf) -> LdPruneConfig {
        LdPruneConfig {
            genetic_data_path: String::new(),
            output_dir,
            write_mode: empiroar_storage::WriteMode::AppendSkipExisting,
            r2_threshold: 0.1,
            window_kb: 1,
            window_variants: 2,
            prune_mode: PruneMode::Greedy,
            prune_batch_size: 0,
            prune_prefetch_depth: 0,
            prune_decode_width: 0,
            prune_tile_blocks: 0,
            prune_tile_halo_blocks: 0,
            prune_wave_blocks: 0,
            debug_decisions_path: None,
            target_chromosomes: vec!["chr1".to_string(), "chr2".to_string()],
            variant_list_allowlist: None,
            sample_sets: Vec::new(),
            dense_fast_path: DenseFastPath::default(),
            pack_mode: PackMode::default(),
            r2_bound_skip: R2BoundSkip::Exact,
        }
    }

    fn sample_set(id: &str) -> LdPruneSampleSet {
        LdPruneSampleSet {
            sample_set_id: id.to_string(),
            sample_ids: None,
            variant_qc: SampleSetVariantQcConfig::default(),
        }
    }

    /// A two-chromosome prune result without kept/pruned/cluster rows: a
    /// zero-QC chromosome can legitimately produce none, so the writes are
    /// empty-content and the receipts must still record the real files.
    fn chrom_rows(ids: &[&str]) -> SampleSetPruneResult {
        SampleSetPruneResult {
            per_chromosome: ids
                .iter()
                .map(|id| ((*id).to_string(), ChromosomeStats::default()))
                .collect(),
            ..Default::default()
        }
    }

    fn summary_row<'a>(summary: &'a SampleSetSummary, chrom: &str) -> &'a ChromosomeStats {
        &summary
            .per_chromosome
            .iter()
            .find(|(name, _)| name == chrom)
            .unwrap_or_else(|| panic!("no summary row for {chrom}"))
            .1
    }

    #[test]
    fn append_skip_existing_claims_only_unoccupied_chromosomes() {
        let temp = tempfile::tempdir().unwrap();
        let storage = LocalStorageBackend::new();
        let root = temp.path().to_string_lossy();
        let occupied_dir =
            crate::prune_partition::partition_dir(&storage, &root, "cohort", "chr1").unwrap();
        std::fs::create_dir_all(&occupied_dir).unwrap();
        std::fs::write(Path::new(&occupied_dir).join("prune.in"), b"kept\n").unwrap();
        let repo = ChromosomeListRepo {
            chromosomes: vec!["chr1".to_string(), "chr2".to_string()],
        };

        let (keep, skipped) = prune_chromosomes_to_run(
            &repo,
            &config(temp.path().to_path_buf()),
            &storage,
            "cohort",
        )
        .unwrap();

        assert_eq!(skipped, 1);
        assert_eq!(keep.unwrap(), ["chr2".to_string()].into_iter().collect());
        assert!(!Path::new(&occupied_dir).join(".claim").exists());
        let claimed =
            crate::prune_partition::partition_dir(&storage, &root, "cohort", "chr2").unwrap();
        assert!(Path::new(&claimed).join(".claim").is_file());
    }

    /// Write-time skip (the race the pre-sweep cannot see): the occupied
    /// chromosome's provisional row keeps empty paths and the skip count,
    /// while the written chromosome's row is patched with its receipts --
    /// including for empty-content files.
    #[test]
    fn write_time_skip_leaves_the_row_empty_and_records_written_receipts() {
        let temp = tempfile::tempdir().unwrap();
        let storage = LocalStorageBackend::new();
        let root = temp.path().to_string_lossy();
        let occupied_dir =
            crate::prune_partition::partition_dir(&storage, &root, "cohort", "chr1").unwrap();
        std::fs::create_dir_all(&occupied_dir).unwrap();
        std::fs::write(Path::new(&occupied_dir).join("prune.in"), b"kept\n").unwrap();

        let result = chrom_rows(&["chr1", "chr2"]);
        let cfg = config(temp.path().to_path_buf());
        let mut summary = sample_set_summary(&cfg, &sample_set("cohort"), 2, &result, 0.0);
        let report = write_sample_set_outputs(
            temp.path(),
            &storage,
            &result,
            "cohort",
            empiroar_storage::WriteMode::AppendSkipExisting,
        )
        .unwrap();

        assert_eq!(report.record_on(&mut summary).unwrap(), 1);
        assert_eq!(
            summary_row(&summary, "chr1").receipt,
            PruneReceipt::default()
        );
        assert_eq!(
            summary_row(&summary, "chr2").receipt,
            PruneReceipt {
                prune_in_path: "sample_set_id=cohort/chrom=chr2/prune.in".to_string(),
                prune_out_path: "sample_set_id=cohort/chrom=chr2/prune.out".to_string(),
                clusters_path: "sample_set_id=cohort/chrom=chr2/clusters.tsv".to_string(),
            }
        );

        // Empty-content writes are real files: 0-byte prune.in / prune.out
        // and a header-only clusters.tsv.
        let chr2 = temp.path().join("sample_set_id=cohort").join("chrom=chr2");
        assert_eq!(
            std::fs::read(chr2.join("prune.in")).unwrap(),
            Vec::<u8>::new()
        );
        assert_eq!(
            std::fs::read(chr2.join("prune.out")).unwrap(),
            Vec::<u8>::new()
        );
        assert_eq!(
            std::fs::read(chr2.join("clusters.tsv")).unwrap(),
            b"representative_variant_id\tclustered_variant_id\tr2_at_removal\n".to_vec()
        );
    }

    /// A receipt keyed on a chromosome the provisional summary has no row
    /// for means the writer and the summary drifted apart; that is an
    /// error, not a silently dropped path.
    #[test]
    fn a_receipt_without_a_summary_row_is_an_error() {
        let temp = tempfile::tempdir().unwrap();
        let result = chrom_rows(&["chr1"]);
        let cfg = config(temp.path().to_path_buf());
        let mut summary = sample_set_summary(&cfg, &sample_set("cohort"), 1, &result, 0.0);
        let report = SampleSetWriteReport {
            skipped_partitions: 0,
            receipts: vec![(
                "chrX".to_string(),
                PruneReceipt {
                    prune_in_path: "sample_set_id=cohort/chrom=chrX/prune.in".to_string(),
                    ..PruneReceipt::default()
                },
            )],
        };

        let err = report.record_on(&mut summary).unwrap_err();
        assert!(err.to_string().contains("chrX"), "{err}");
        assert!(summary.per_chromosome[0].1.receipt.is_empty());
    }
}

#[cfg(test)]
mod plan_pushdown_tests {
    //! Position-based file / row-group pruning for an allowlisted prune run.
    //!
    //! The engine already ignored non-allowlisted variants after decoding them,
    //! so handing the candidate positions to `plan_blocks` only removes reads.
    //! What has to be shown is that it removes *nothing else*: the same fixture
    //! written so that pruning cannot fire (one row group per chromosome, which
    //! is the pre-pushdown plan) must produce the same kept set, pruned set,
    //! clusters and per-chromosome accounting as the layout where it prunes 14
    //! of 20 row groups.
    //!
    //! No `row_group_aligned` here, so no id `RowFilter` reaches the decode —
    //! this is the PLINK-parity path and block formation is left alone.

    use super::*;
    use arrow::array::{BinaryBuilder, StringBuilder, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use croaring::Bitmap;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::VariantOrientation;
    use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
    use empiroar_genotype_io::genotype_call_serialization::{
        GenotypeSerializer, PortableGenotypeSerializer,
    };
    use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
    use parquet::arrow::arrow_writer::ArrowWriter;
    use parquet::file::properties::WriterProperties;
    use std::sync::Arc;
    use tempfile::TempDir;

    const SAMPLES: u32 = 100;
    const CHROMS: [&str; 2] = ["1", "2"];
    const PER_CHROM: usize = 200;
    const ROW_GROUP: usize = 20;
    /// Candidate row-group ordinals: first, middle and last, so the seven row
    /// groups between them hold no candidate and are genuinely prunable.
    const CANDIDATE_ROW_GROUPS: [usize; 3] = [0, 5, 9];

    fn position(i: usize) -> u32 {
        1000 + i as u32 * 100
    }

    fn variant_id(chrom: &str, i: usize) -> String {
        format!("chr{chrom}:{}:A:T", position(i))
    }

    /// Candidate ordinals: a two-variant cluster at the start of each candidate
    /// row group. The pair is nested (the second variant's carriers are a subset
    /// of the first's) so its r² clears any sane threshold, and the first has the
    /// higher MAF so keep-higher-MAF makes the outcome unambiguous.
    fn candidate_ordinals() -> Vec<usize> {
        CANDIDATE_ROW_GROUPS
            .iter()
            .flat_map(|rg| [rg * ROW_GROUP, rg * ROW_GROUP + 1])
            .collect()
    }

    fn candidate_ids() -> Vec<String> {
        CHROMS
            .iter()
            .flat_map(|chrom| {
                candidate_ordinals()
                    .into_iter()
                    .map(move |i| variant_id(chrom, i))
            })
            .collect()
    }

    /// Carriers for variant `i`. A candidate cluster's leader carries samples
    /// `0..40` and its follower `0..38`; every other variant gets a distinct
    /// non-monomorphic pattern so QC keeps it and nothing correlates by accident.
    fn carriers(i: usize) -> Bitmap {
        let candidates = candidate_ordinals();
        if candidates.contains(&i) {
            let leader = i % ROW_GROUP == 0;
            return if leader {
                (0..40).collect()
            } else {
                (0..38).collect()
            };
        }
        let base = 41 + (i as u32 % 13);
        (base..base + 6).collect()
    }

    /// A roar dataset with [`PER_CHROM`] variants per chromosome at 100 bp
    /// spacing, cut into row groups of `row_group_size`.
    ///
    /// `metadata.json` labels chromosomes bare (`1`) while ids are canonical
    /// (`chr1:…`): that mismatch is what a position map keyed on the id's own
    /// chromosome would read as "prune every file", so it is part of the fixture.
    fn write_fixture(row_group_size: usize) -> TempDir {
        let dir = tempfile::tempdir().expect("temp dir");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("pos", DataType::UInt32, false),
            Field::new("genotypes", DataType::Binary, false),
        ]));
        let serializer = PortableGenotypeSerializer;

        for chrom in CHROMS {
            let props = WriterProperties::builder()
                .set_max_row_group_row_count(Some(row_group_size))
                .build();
            let file = std::fs::File::create(dir.path().join(format!("chr{chrom}.parquet")))
                .expect("create parquet");
            let mut writer =
                ArrowWriter::try_new(file, Arc::clone(&schema), Some(props)).expect("arrow writer");
            let mut ids = StringBuilder::new();
            let mut positions = UInt32Array::builder(PER_CHROM);
            let mut genotypes = BinaryBuilder::new();
            for i in 0..PER_CHROM {
                let id = variant_id(chrom, i);
                ids.append_value(&id);
                positions.append_value(position(i));
                let genotype = ETXRoaringGenotype::from_bitmaps(
                    id,
                    Bitmap::new(),
                    carriers(i),
                    Bitmap::new(),
                    VariantOrientation::PROVISIONAL_PLINK,
                );
                genotypes.append_value(serializer.serialize(&genotype).unwrap());
            }
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(ids.finish()),
                    Arc::new(positions.finish()),
                    Arc::new(genotypes.finish()),
                ],
            )
            .expect("record batch");
            writer.write(&batch).expect("write batch");
            writer.finish().expect("finish parquet");
        }

        let sample_ids: Vec<String> = (0..SAMPLES).map(|s| format!("\"s{s}\"")).collect();
        let mappings: Vec<String> = CHROMS
            .iter()
            .map(|chrom| {
                format!(
                    r#"{{"chrom":"{chrom}","file_path":"chr{chrom}.parquet","min_pos":{},"max_pos":{}}}"#,
                    position(0),
                    position(PER_CHROM - 1)
                )
            })
            .collect();
        let metadata = format!(
            r#"{{"total_sample_count":{SAMPLES},"total_entity_count":{},
                "sample_ids":[{}],"description":"prune plan pushdown fixture",
                "file_mappings":[{}]}}"#,
            PER_CHROM * CHROMS.len(),
            sample_ids.join(","),
            mappings.join(","),
        );
        std::fs::write(dir.path().join("metadata.json"), metadata).expect("write metadata");
        dir
    }

    fn planned_row_groups(dir: &TempDir, plan: Option<&VariantSelectionPlan>) -> usize {
        let repo = ParquetGenotypeRepository::new(dir.path()).expect("open repo");
        let request = BlockPlanRequest::new(LD_PRUNE_BLOCK_VARIANTS).with_selection_plan_opt(plan);
        repo.plan_blocks(&request)
            .expect("plan blocks")
            .iter()
            .map(|block| block.row_groups.len())
            .sum()
    }

    fn config(mode: PruneMode, output_dir: PathBuf) -> LdPruneConfig {
        LdPruneConfig {
            genetic_data_path: String::new(),
            output_dir,
            r2_threshold: 0.2,
            // 1 kb keeps each two-variant cluster (100 bp apart) inside the
            // window and the next cluster (9.8 kb away) outside it, so the
            // expected decisions do not depend on the seq window at all.
            window_kb: 1,
            window_variants: 50,
            prune_mode: mode,
            prune_batch_size: 0,
            prune_prefetch_depth: 0,
            prune_decode_width: 0,
            prune_tile_blocks: 0,
            prune_tile_halo_blocks: 0,
            prune_wave_blocks: 0,
            debug_decisions_path: None,
            target_chromosomes: Vec::new(),
            variant_list_allowlist: Some(candidate_ids()),
            sample_sets: Vec::new(),
            dense_fast_path: DenseFastPath::default(),
            pack_mode: PackMode::default(),
            r2_bound_skip: R2BoundSkip::Exact,
            write_mode: empiroar_storage::WriteMode::ErrorIfExists,
        }
    }

    /// Comparable projection of a prune result: the ordered kept ids, the
    /// ordered pruned ids with their representatives, the clusters with exact r²
    /// bits, and the per-chromosome accounting.
    ///
    /// `ChromosomeStats::input` is deliberately excluded; it is the one number
    /// pruning legitimately moves, and
    /// [`greedy_input_follows_the_rows_actually_read`] pins it separately.
    type PruneFingerprint = (
        Vec<String>,
        Vec<(String, String)>,
        Vec<(String, String, u64)>,
        Vec<(String, usize, usize, usize)>,
    );

    fn fingerprint(result: &SampleSetPruneResult) -> PruneFingerprint {
        (
            result.kept.iter().map(|k| k.variant_id.clone()).collect(),
            result
                .pruned
                .iter()
                .map(|p| (p.variant_id.clone(), p.representative_id.clone()))
                .collect(),
            result
                .clusters
                .iter()
                .map(|c| {
                    (
                        c.representative_id.clone(),
                        c.clustered_id.clone(),
                        c.r2_at_removal.to_bits(),
                    )
                })
                .collect(),
            result
                .per_chromosome
                .iter()
                .map(|(chrom, s)| (chrom.clone(), s.qc_pass, s.kept, s.pruned))
                .collect(),
        )
    }

    fn run(dir: &TempDir, mode: PruneMode) -> SampleSetPruneResult {
        let repo = ParquetGenotypeRepository::new(dir.path()).expect("open repo");
        let config = config(mode, dir.path().join("out"));
        let allowlist: HashSet<String> = candidate_ids().into_iter().collect();
        let sample_set = LdPruneSampleSet {
            sample_set_id: "all_samples".to_string(),
            sample_ids: None,
            variant_qc: SampleSetVariantQcConfig::default(),
        };
        prune_sample_set(&repo, SAMPLES, &config, &sample_set, None, Some(&allowlist))
            .expect("prune")
    }

    #[test]
    fn sparse_candidates_prune_row_groups_without_changing_the_kept_set() {
        let sparse = write_fixture(ROW_GROUP);
        let flat = write_fixture(PER_CHROM);

        let allowlist: HashSet<String> = candidate_ids().into_iter().collect();
        let plan = crate::parquet_ld::planning_selection_plan(None, Some(&allowlist))
            .expect("candidates produce a selection plan")
            .pruning_hint();

        // The pre-pushdown call, for contrast: every row group in the dataset.
        let total_row_groups = PER_CHROM / ROW_GROUP * CHROMS.len();
        assert_eq!(planned_row_groups(&sparse, None), total_row_groups);
        // Pruning has to actually bite, or the parity assertion below is vacuous.
        assert_eq!(
            planned_row_groups(&sparse, Some(&plan)),
            CANDIDATE_ROW_GROUPS.len() * CHROMS.len(),
            "candidate positions should leave only the row groups holding one"
        );
        // ... and nothing to prune on the single-row-group layout, which is what
        // makes it the baseline.
        assert_eq!(planned_row_groups(&flat, Some(&plan)), CHROMS.len());

        for mode in [
            PruneMode::Greedy,
            PruneMode::Parallel,
            PruneMode::ParallelTiling,
            PruneMode::ApproxMis,
        ] {
            let sparse_result = run(&sparse, mode);
            let flat_result = run(&flat, mode);

            let expected_clusters = CANDIDATE_ROW_GROUPS.len() * CHROMS.len();
            assert_eq!(
                (
                    sparse_result.total_kept,
                    sparse_result.total_pruned,
                    sparse_result.clusters.len()
                ),
                (expected_clusters, expected_clusters, expected_clusters),
                "[{mode:?}] each nested candidate pair should retire exactly one variant"
            );
            // `qc_pass` is counted after the allowlist gate, so it is exactly the
            // candidate set on either layout: a row group pruned by position
            // holds no allowlisted variant and could not have contributed one.
            assert_eq!(
                sparse_result.total_qc_pass,
                candidate_ids().len(),
                "[{mode:?}] qc_pass must count exactly the candidates"
            );
            assert_eq!(
                sparse_result.total_qc_pass, flat_result.total_qc_pass,
                "[{mode:?}] qc_pass must not move with row-group pruning"
            );
            assert_eq!(
                fingerprint(&sparse_result),
                fingerprint(&flat_result),
                "[{mode:?}] row-group pruning changed the prune outcome"
            );
        }
    }

    /// `input` counts the candidates a run considered, so pushing the
    /// allowlist into planning must not move it.
    ///
    /// How many non-candidate rows happen to share a block with a candidate is
    /// a planning artifact — it changes with block size, row-group layout and
    /// position pruning. If `input` tracked decoded rows, a pure performance
    /// change would silently rewrite a counter in the run sidecar, and the two
    /// layouts below would disagree. `prepare_block_variants` therefore counts
    /// after the allowlist gate, matching `decode_qc_pack_block_counted`, which
    /// the window report, ICLD report, and this prune path count through.
    ///
    /// The two fixtures hold identical variants and differ only in row-group
    /// layout: one concentrates candidates so position pruning can skip whole
    /// row groups, the other spreads them so it cannot. Every engine must
    /// report the same `input` for both, and the same as every other engine.
    #[test]
    fn input_counts_candidates_not_rows_the_layout_happened_to_decode() {
        let sparse = write_fixture(ROW_GROUP);
        let flat = write_fixture(PER_CHROM);
        let candidates = candidate_ids().len();

        for mode in [
            PruneMode::Greedy,
            PruneMode::Parallel,
            PruneMode::ParallelTiling,
            PruneMode::ApproxMis,
        ] {
            assert_eq!(
                (run(&flat, mode).total_input, run(&sparse, mode).total_input),
                (candidates, candidates),
                "[{mode:?}] input must be the candidate count under either layout"
            );
        }
    }
}
