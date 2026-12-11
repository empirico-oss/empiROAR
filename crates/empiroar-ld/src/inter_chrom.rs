//! Tranche-streaming cross-chromosome (ICLD) scan primitives.
//!
//! The `ld` cross-chrom pairs report ([`crate::parquet_ld::calculate_ld`] when
//! `inter_chrom` is set) crosses every pair of variants on *different*
//! chromosomes and emits the ones passing an r²/D′ rule. The naive way to do
//! that is to decode the whole candidate universe into one resident buffer, but
//! genotypes are heavy (a `PreparedVariant` scales with sample count), so that
//! OOMs on large inputs.
//!
//! This module instead **streams tranches**: the candidate variants are cut
//! into chromosome-bounded, chromosome-major tranches of `~T` variants, and the
//! scan holds only a bounded number resident at any time. With the reporter's
//! outer loop over the earlier (`variant1`) chromosome, one A-tranche is held
//! resident while the later chromosomes' tranches are decoded on demand and
//! streamed past it, so peak genotype residency is [`RESIDENT_TRANCHES`] × `T`
//! variants — independent of the total variant count `N`. `T` is derived from a
//! memory budget scaled by the sample count and quantized to the reporter's
//! planning block size, so the byte budget stays flat as cohorts grow and the
//! reported plan is one the tile planner can actually cut.
//!
//! The per-pair math kernels are already chromosome-agnostic, so this module
//! reuses [`crate::ld_stream`]'s decode / classify / MAF-skip primitives
//! verbatim; only the tranche orchestration is new here. Same-chromosome
//! tranche pairs are never scheduled (the inner loop visits only later
//! chromosomes), so there is no per-pair same-chromosome guard.

use crate::ld_prune::R2BoundSkip;
use std::collections::HashMap;
use std::io;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use crate::ld_stream::{
    classify_pair_icld, decode_block_range_counted, PairCounters, PreparedVariant,
};
use empiroar_genotype_io::genetic_entity_repo::BlockMetadata;
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;

/// 1 MiB in bytes. Explicit `--icld-mem-budget-mib` values are scaled by this.
const MIB: usize = 1024 * 1024;

/// Floor on the auto genotype-residency budget (~2 GiB). Peak genotype memory
/// is bounded by the resolved budget regardless of `N`; only the output file
/// grows with the result. An explicit `--icld-mem-budget-mib` may go below
/// this floor; the floor applies only to the RAM-fraction default.
pub(crate) const ICLD_MEM_BUDGET_FLOOR_BYTES: usize = 2 * 1024 * MIB;

/// Auto budget is `NUM/DEN` of usable RAM (3/5 = 60%). Integer so the default
/// is exact at every RAM size and does not depend on `f64` mantissa rounding.
const ICLD_MEMORY_FRACTION_NUM: u128 = 3;
const ICLD_MEMORY_FRACTION_DEN: u128 = 5;

/// Internal override for the tranche size in variants. See
/// [`resolve_memory_plan`].
const ICLD_TRANCHE_VARIANTS_ENV: &str = "EMPIROAR_ICLD_TRANCHE_VARIANTS";

/// Minimum tranche size in variants. A floor keeps the cross-product's parallel
/// stripes worth scheduling even on very wide cohorts (where the byte budget
/// alone would suggest a tiny `T`).
///
/// For the reporter this floor never binds: it plans 4096-variant blocks and a
/// tranche is a whole number of blocks, so the real floor is one block. It
/// still guards a caller planning blocks finer than `T_MIN`.
const T_MIN: usize = 256;
/// Maximum tranche size in variants. A ceiling caps the resident buffer on
/// small cohorts (where the byte budget alone would suggest an enormous `T`)
/// and keeps re-decode granularity reasonable.
const T_MAX: usize = 65_536;

/// Rayon tasks to aim for per thread when striping a tranche pair. Enough to
/// smooth imbalance between stripes, few enough that per-task overhead stays
/// negligible against the pair kernel.
const STRIPES_PER_THREAD: usize = 8;

/// Smallest pair count worth its own rayon task. Below this the scheduling
/// overhead is a meaningful fraction of the work.
const MIN_STRIPE_PAIRS: usize = 4_096;

/// One chromosome's tranche layout: its blocks in `block_index` (chromosome-
/// major, position) order, cut into contiguous `~T`-variant block ranges.
///
/// A tranche is a range of *block* indices into [`Self::blocks`]; decoding it
/// ([`decode_tranche`]) materializes only that tranche's variants.
pub(crate) struct ChromTranches<'a> {
    /// Chromosome label (e.g. `chr1`).
    pub label: String,
    /// This chromosome's blocks, sorted by `block_index`.
    pub blocks: Vec<&'a BlockMetadata>,
    /// Block-index ranges into [`Self::blocks`]; each range is one tranche.
    pub tranches: Vec<Range<usize>>,
}

/// Immutable decode context threaded through the tranche scan.
#[derive(Clone, Copy)]
pub(crate) struct TrancheDecodeCtx<'a> {
    pub qc: &'a SampleSetVariantQcConfig,
    pub total_samples: u32,
    pub allowlist: Option<&'a std::collections::HashSet<String>>,
    pub dense_on: bool,
    pub pack_gated: bool,
}

/// Where a variant sits in the tranche plan.
///
/// The scan names emitted endpoints in these terms rather than by a global
/// `seq`, because a B tranche's global base is not known while it is being
/// crossed: identity is assigned in chromosome-major order as each tranche is
/// visited on the A side, so a later chromosome's tranches have not been
/// counted yet. The reporter never needs a dense global `seq`; it tallies
/// endpoints with [`TrancheRef::within_chrom_key`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct TrancheRef {
    pub chrom: u32,
    pub tranche: u32,
    pub local: u32,
}

impl TrancheRef {
    /// Chromosome-local identity, unique per variant within one chromosome.
    ///
    /// A distinct-endpoint tally scoped to a single chromosome needs no global
    /// `seq` at all, which is why the report never resolves its references.
    pub fn within_chrom_key(&self) -> u64 {
        ((self.tranche as u64) << 32) | self.local as u64
    }
}

/// Upper bound on the combined heap of a [`PreparedVariant`]'s three carrier
/// bitmaps (`hets`, `encoded_homs`, `missings`).
///
/// The three are **disjoint** — a sample is heterozygous, alt-homozygous,
/// missing, or hom-ref — so their cardinalities sum to at most `samples`.
/// Bounding each one separately at the full-cohort worst case would triple
/// count.
///
/// croaring picks the cheaper container representation per container: an array
/// container costs 2 bytes per element, a bitset container a flat 8 KiB per
/// 64Ki-value chunk. Since a sum of minima is at most the minimum of the sums,
/// the smaller of "everything in array containers" and "every container a
/// bitset" bounds the total. Both halves matter: the array term is what keeps
/// a 200-sample cohort at 400 bytes instead of 24 KiB, and the bitset term is
/// what keeps a 500k-sample cohort at 192 KiB instead of 1 MiB.
fn carrier_bitmap_bytes(samples: usize) -> usize {
    let all_array = 2 * samples;
    let all_bitset = 3 * samples.div_ceil(65_536) * 8_192;
    all_array.min(all_bitset)
}

/// Upper bound on the resident bytes of one [`PreparedVariant`] at
/// `total_samples`.
///
/// Every optional component is charged at its worst case, because a tranche
/// holds an arbitrary mix of dense and sparse variants and the budget has to
/// hold for any mix:
///
/// - all **three** croaring carrier bitmaps (`hets`, `encoded_homs`,
///   `missings`) via [`carrier_bitmap_bytes`]; counting only one underestimates
///   the footprint, which is most of why the estimate ran optimistic;
/// - the packed bit-planes, three `Vec<u64>` of `ceil(S/64)` words, present
///   only when the dense fast path is on and the variant clears
///   [`crate::packed_dense::DENSE_PACK_THRESHOLD`];
/// - the dense `miss_bitset`, built once missingness crosses
///   `MISS_BITSET_THRESHOLD`;
/// - `CarrierIndices`, built only for *sparse* variants.
///
/// Planes and `CarrierIndices` are mutually exclusive by construction (a
/// variant is dense or it is not), so they are charged as a `max` rather than
/// a sum. `CarrierIndices` is **not** `O(S)`: `should_pack` gates on an
/// absolute 4096-carrier threshold, so a variant holding one has fewer than
/// that many carriers and the slice is capped independently of cohort size.
fn estimate_prepared_variant_bytes(total_samples: u32, dense_on: bool) -> usize {
    let s = total_samples as usize;

    let roaring = carrier_bitmap_bytes(s);
    let planes = if dense_on { 3 * s.div_ceil(64) * 8 } else { 0 };
    let miss_bitset = s.div_ceil(8);
    let max_carriers = (crate::packed_dense::DENSE_PACK_THRESHOLD as usize).min(s);
    let carrier_idx = max_carriers * std::mem::size_of::<u32>();

    // Struct, `Arc` control blocks, the variant-id `String`, and croaring's
    // per-container headers.
    let overhead = 1_024;

    roaring + planes.max(carrier_idx) + miss_bitset + overhead
}

/// Rows per Arrow batch the streamed emitter flushes.
///
/// Mirrors `parquet_ld`'s `WRITE_BATCH_ROWS`; the streaming step folds that
/// copy into this one so the flush cadence and the row budget below cannot
/// drift apart.
pub(crate) const WRITE_BATCH_ROWS: usize = 65_536;

/// Conservative resident bytes per emitted pair row.
///
/// Covers both representations a row passes through while a stripe is
/// flushing: the buffered `(u32, u32, R)` tuple (the report's payload is the
/// heaviest at four `f64`s plus two `LdSign`s, ~48 B with the index pair) and
/// the Arrow batch built from it, which additionally materializes two ~20-byte
/// variant ids with their offsets plus the metric columns. Rounded up to leave
/// head-room for the extended-metrics columns.
const EMITTED_ROW_BYTES: usize = 192;

/// How the ICLD byte budget is divided between the things that hold memory.
///
/// A value object rather than three loose constants so the division is decided
/// once, in [`plan_memory`], and every consumer reads the same answer.
pub(crate) struct IcldMemoryPlan {
    /// Variants per tranche, the unit of decode and residency. Always a whole
    /// number of planning blocks, because that is the only granularity
    /// [`plan_inter_chrom_tiles`] can actually cut at.
    pub tranche_variants: usize,
    /// Bytes the tranche cache may hold before it stops accepting entries.
    pub cache_bytes: usize,
    /// Worst-case resident bytes of one [`PreparedVariant`] at this cohort's
    /// sample count. Kept on the plan so the cache and the residency arithmetic
    /// cannot disagree with what the plan was sized against.
    pub per_variant_bytes: usize,
}

/// Resident tranches the driver holds outside the cache, at peak.
///
/// Three, not two. Inside [`stream_cross_chrom_tiles`]'s `rayon::join`, all of
/// these are live at the same instant:
///
/// 1. `a_data` — the A tranche, held for the whole sweep of B tranches;
/// 2. `b_data` — the B tranche currently being crossed against it;
/// 3. the depth-1 prefetch, decoded by the join's second closure *while* (2)
///    is being crossed, and carried into the next iteration as `warmed`.
///
/// A value of 2 would count (1) and (3) and omit (2), so the plan would
/// understate peak genotype residency by a full tranche. The driver's
/// lookahead is fixed at depth 1, so this stays a constant rather than a knob.
const RESIDENT_TRANCHES: usize = 3;

impl IcldMemoryPlan {
    /// Bytes one resident tranche occupies at the planned size.
    pub fn tranche_bytes(&self) -> usize {
        self.tranche_variants.saturating_mul(self.per_variant_bytes)
    }

    /// Bytes the driver holds in its [`RESIDENT_TRANCHES`] live tranches.
    pub fn resident_bytes(&self) -> usize {
        self.tranche_bytes().saturating_mul(RESIDENT_TRANCHES)
    }

    /// Whether the cache reservation can hold even one tranche.
    ///
    /// [`TrancheCache::admit`] takes a tranche whole or not at all, so a
    /// reservation below one tranche is not a small cache — it is no cache.
    /// Every `admit` is rejected, the hit rate is exactly zero, and every B
    /// tranche is re-decoded once per A tranche.
    ///
    /// The cache gets whatever is left after the resident tranches, and
    /// `tranche_variants` is sized to consume the genotype budget, so this is
    /// false on any cohort wide enough that `T_MAX` does not bind. That
    /// ordering is deliberate rather than an oversight: total decode work in
    /// the uncached regime is `~N²/(2T)` variants, so a byte spent enlarging
    /// `T` cuts decode faster than the same byte spent on a partial cache
    /// whenever `N` exceeds roughly `2 × budget / per_variant` — about 11k
    /// variants at the default budget and 400k samples, far below any real
    /// candidate universe. The cache is a "the universe fits" optimization,
    /// and [`plan_memory`] cannot know `N`, so the honest move is to report
    /// when it is inert rather than to steal bytes from `T`.
    pub fn cache_admits_a_tranche(&self) -> bool {
        self.cache_bytes >= self.tranche_bytes()
    }
}

/// Round a tranche target down to a whole number of `block_variants`-sized
/// planning blocks, never below one block.
///
/// [`plan_inter_chrom_tiles`] accumulates *whole* blocks and closes a tranche
/// once the accumulator reaches the target, so with uniform blocks the realised
/// tranche is `ceil(target / block_variants)` blocks — never smaller than one
/// block, whatever the target says. Rounding the target *down* to a block
/// multiple makes the reported plan exactly what the planner will cut; rounding
/// up would report a size the budget was never checked against.
///
/// One residual imprecision: with `BlockPlanRequest::row_group_aligned` (the
/// id-allowlist / panel path) a block is only a *lower* bound of
/// `block_variants`, so a realised tranche can still run over by less than one
/// row group. That is bounded and small next to the whole-block error this
/// fixes, and the planner has no cheaper handle on it than the nominal size.
fn tranche_variants_in_whole_blocks(target: usize, block_variants: usize) -> usize {
    let block = block_variants.max(1);
    (target / block).max(1).saturating_mul(block)
}

/// Divide `budget_bytes` between streamed rows, resident tranches, and the
/// tranche cache, at a tranche size the tile planner can actually cut.
///
/// Pure, so the division is testable without decoding anything. The order of
/// reservation is deliberate: emitted rows come first because step 5 makes
/// `threads * WRITE_BATCH_ROWS` the true ceiling on rows resident at once, and
/// a cache that crowded them out would trade a bounded overrun for an
/// unbounded one. The row reservation is itself capped at half the budget so a
/// high thread count cannot starve genotypes entirely.
///
/// `block_variants` is the engine's planning block size. It is an *input*
/// rather than an afterthought because a tranche is a whole number of blocks:
/// a budget-derived `T` below the block size is not achievable, and reporting
/// it silently understated residency by up to a block per live tranche. At
/// 400k samples the byte budget suggests ~1.8k variants where the planner can
/// only cut 4,096.
///
/// The one-block granularity floor takes precedence over the budget, as the
/// `T_MIN` floor does: on a cohort wide enough that even a single-block
/// tranche overruns, the plan reports a zero-byte cache and the overrun
/// honestly rather than a tranche size nothing can produce.
/// [`resolve_memory_plan`] logs that case.
pub(crate) fn plan_memory(
    total_samples: u32,
    dense_on: bool,
    budget_bytes: usize,
    threads: usize,
    block_variants: usize,
) -> IcldMemoryPlan {
    let per_variant = estimate_prepared_variant_bytes(total_samples, dense_on).max(1);

    let rows_reserved = threads
        .max(1)
        .saturating_mul(WRITE_BATCH_ROWS)
        .saturating_mul(EMITTED_ROW_BYTES)
        .min(budget_bytes / 2);

    let for_genotypes = budget_bytes.saturating_sub(rows_reserved);
    let budgeted =
        (for_genotypes / per_variant.saturating_mul(RESIDENT_TRANCHES).max(1)).clamp(T_MIN, T_MAX);
    let tranche_variants = tranche_variants_in_whole_blocks(budgeted, block_variants);

    let resident_bytes = tranche_variants
        .saturating_mul(per_variant)
        .saturating_mul(RESIDENT_TRANCHES);
    let cache_bytes = for_genotypes.saturating_sub(resident_bytes);

    IcldMemoryPlan {
        tranche_variants,
        cache_bytes,
        per_variant_bytes: per_variant,
    }
}

/// Bytes and how they were chosen, decided together so the log cannot claim
/// "explicit" while the planner uses the auto default.
struct ResolvedBudget {
    bytes: usize,
    source: BudgetSource,
}

enum BudgetSource {
    Auto,
    Explicit,
}

impl ResolvedBudget {
    fn source_label(&self) -> &'static str {
        match self.source {
            BudgetSource::Auto => "auto (60% of usable RAM, 2 GiB floor, capped at RAM)",
            BudgetSource::Explicit => "explicit --icld-mem-budget-mib",
        }
    }
}

/// 60% of `usable_ram`, floored at [`ICLD_MEM_BUDGET_FLOOR_BYTES`] when that
/// floor fits, and never above `usable_ram`.
///
/// Pure: RAM is injected so the default is testable without the host probe.
/// `None` and `Some(0)` are detection failure and use the floor. The product
/// is `u128` so a wide machine cannot wrap before the cap is applied.
fn ram_fraction_budget_bytes(usable_ram: Option<u64>) -> usize {
    match usable_ram.filter(|&b| b > 0) {
        Some(total) => {
            let total_usize = usize::try_from(total).unwrap_or(usize::MAX);
            let fraction =
                (total as u128).saturating_mul(ICLD_MEMORY_FRACTION_NUM) / ICLD_MEMORY_FRACTION_DEN;
            let fraction_usize = usize::try_from(fraction).unwrap_or(usize::MAX);
            fraction_usize
                .max(ICLD_MEM_BUDGET_FLOOR_BYTES)
                .min(total_usize)
        }
        None => ICLD_MEM_BUDGET_FLOOR_BYTES,
    }
}

/// Auto genotype-residency budget from the usable-RAM probe (cgroup limit if
/// set, otherwise detected total RAM).
fn default_icld_mem_budget_bytes() -> usize {
    ram_fraction_budget_bytes(empiroar_runtime::run_metadata::detect_usable_ram_bytes())
}

/// The genotype-residency budget for this run.
///
/// A positive `budget_mib` is honoured as-is (saturating at `usize::MAX` so a
/// huge override still means "as large as this process can name", not "ignore
/// me and auto-size"). Zero / `None` select auto rather than emptying the plan.
fn resolve_budget(budget_mib: Option<usize>) -> ResolvedBudget {
    match budget_mib.filter(|mib| *mib > 0) {
        Some(mib) => ResolvedBudget {
            bytes: mib.saturating_mul(MIB),
            source: BudgetSource::Explicit,
        },
        None => ResolvedBudget {
            bytes: default_icld_mem_budget_bytes(),
            source: BudgetSource::Auto,
        },
    }
}

/// Resolve the memory plan for a run, applying the internal overrides and
/// logging the result.
///
/// [`ICLD_TRANCHE_VARIANTS_ENV`] is a tuning / testing escape hatch — it lets a
/// run force many tranches (to exercise the streaming path or trade re-decode
/// for a smaller footprint) without a user-facing flag; a non-parseable or zero
/// value is ignored. It is quantized to whole blocks like any other target,
/// because the tile planner cannot cut finer than a block no matter who asked.
///
/// It overrides `tranche_variants` **only**: the row and cache reservations
/// stay as planned, so the override cannot be used to escape the byte budget.
pub(crate) fn resolve_memory_plan(
    total_samples: u32,
    dense_on: bool,
    block_variants: usize,
    budget_mib: Option<usize>,
) -> IcldMemoryPlan {
    let budget = resolve_budget(budget_mib);
    let mut plan = plan_memory(
        total_samples,
        dense_on,
        budget.bytes,
        rayon::current_num_threads(),
        block_variants,
    );
    if let Ok(raw) = std::env::var(ICLD_TRANCHE_VARIANTS_ENV) {
        if let Ok(n) = raw.parse::<usize>() {
            if n > 0 {
                plan.tranche_variants = tranche_variants_in_whole_blocks(n, block_variants);
            }
        }
    }

    log::info!(
        "ICLD memory plan: budget={} MiB ({}), tranche_variants={} \
         ({} blocks of {block_variants}), per_variant={} B, resident={} MiB across \
         {RESIDENT_TRANCHES} live tranches, tranche_cache={} MiB",
        budget.bytes / MIB,
        budget.source_label(),
        plan.tranche_variants,
        plan.tranche_variants / block_variants.max(1),
        plan.per_variant_bytes,
        plan.resident_bytes() / MIB,
        plan.cache_bytes / MIB,
    );

    // Starvation and overrun are separate facts and both were invisible before:
    // a run would simply re-decode every B tranche, or exceed its budget, with
    // nothing in the log to say so.
    if !plan.cache_admits_a_tranche() {
        log::warn!(
            "ICLD tranche cache cannot admit a single tranche ({} KiB of cache for a {} MiB \
             tranche), so its hit rate is zero and every later-chromosome tranche is re-decoded \
             once per A tranche. Raising --icld-mem-budget-mib (currently {} MiB) enlarges \
             the tranche, which is what cuts that re-decode.",
            plan.cache_bytes / 1024,
            plan.tranche_bytes() / MIB,
            budget.bytes / MIB,
        );
    }
    if plan.resident_bytes() > budget.bytes {
        log::warn!(
            "ICLD genotype residency will exceed its budget: {RESIDENT_TRANCHES} live tranches \
             of {} variants need {} MiB against a {} MiB budget. A tranche cannot be cut below \
             one {block_variants}-variant block, so on a cohort this wide the only remedies are \
             raising --icld-mem-budget-mib to match actual residency or planning smaller \
             blocks.",
            plan.tranche_variants,
            plan.resident_bytes() / MIB,
            budget.bytes / MIB,
        );
    }

    plan
}

/// Plan chromosome-major, chromosome-bounded tranches over `blocks` without
/// decoding any genotypes.
///
/// Chromosomes are ordered by [`empiroar_core::chromosome::sort_key`] then name
/// (deterministic, matches the per-chromosome engines' global order). Blocks
/// within a chromosome are ordered by `block_index`. Tranche boundaries are cut
/// by accumulating `BlockMetadata::total_variants` until a tranche reaches
/// `tranche_variants`, so a tranche is a whole number of consecutive blocks.
pub(crate) fn plan_inter_chrom_tiles(
    blocks: &[BlockMetadata],
    tranche_variants: usize,
) -> Vec<ChromTranches<'_>> {
    let mut by_chrom: HashMap<&str, Vec<&BlockMetadata>> = HashMap::new();
    for block in blocks {
        by_chrom
            .entry(block.chromosome.as_str())
            .or_default()
            .push(block);
    }

    let mut chroms: Vec<&str> = by_chrom.keys().copied().collect();
    chroms.sort_by(|a, b| {
        empiroar_core::chromosome::sort_key(a)
            .cmp(&empiroar_core::chromosome::sort_key(b))
            .then_with(|| a.cmp(b))
    });

    let t = tranche_variants.max(1);
    chroms
        .into_iter()
        .map(|chrom| {
            let mut chrom_blocks = by_chrom.remove(chrom).unwrap_or_default();
            chrom_blocks.sort_by_key(|b| b.block_index);

            let mut tranches: Vec<Range<usize>> = Vec::new();
            let mut start = 0usize;
            let mut acc = 0usize;
            for (i, block) in chrom_blocks.iter().enumerate() {
                acc += block.total_variants.max(1);
                if acc >= t {
                    tranches.push(start..i + 1);
                    start = i + 1;
                    acc = 0;
                }
            }
            if start < chrom_blocks.len() {
                tranches.push(start..chrom_blocks.len());
            }

            ChromTranches {
                label: chrom.to_string(),
                blocks: chrom_blocks,
                tranches,
            }
        })
        .collect()
}

/// Decode one tranche (block range) into its QC-passing variants, returning the
/// pre-QC input count and the materialized variants. Reuses the shared
/// block-decode / QC / pack pipeline verbatim, so a variant's `PreparedVariant`
/// is identical to what the per-chromosome engines would build.
pub(crate) fn decode_tranche(
    label: &str,
    blocks: &[&BlockMetadata],
    range: Range<usize>,
    ctx: &TrancheDecodeCtx,
) -> (usize, Vec<PreparedVariant>) {
    let decoded = decode_block_range_counted(
        label,
        blocks,
        range.start,
        range.end,
        ctx.qc,
        ctx.total_samples,
        ctx.allowlist,
        ctx.dense_on,
        ctx.pack_gated,
    );
    let mut input = 0usize;
    let mut variants: Vec<PreparedVariant> = Vec::new();
    for (block_input, block_variants) in decoded {
        input += block_input;
        variants.extend(block_variants);
    }
    (input, variants)
}

/// One decoded tranche: its pre-QC input count and its QC-passing variants.
pub(crate) struct TrancheData {
    pub input: usize,
    pub variants: Vec<PreparedVariant>,
}

impl TrancheData {
    fn resident_bytes(&self, per_variant_bytes: usize) -> usize {
        self.variants.len().saturating_mul(per_variant_bytes)
    }
}

/// Produces a decoded tranche on demand.
///
/// This is the seam the cache wraps. Splitting it out of the source is what
/// makes "how many times was a tranche actually decoded" an assertable
/// property — a counting decoder answers it directly, where a stopwatch only
/// suggests it.
pub(crate) trait TrancheDecoder: Sync {
    fn decode(&self, chrom: usize, tranche: usize) -> io::Result<TrancheData>;
}

/// The production decoder: reads a tranche's block range through the shared
/// decode / QC / pack pipeline.
pub(crate) struct PlanTrancheDecoder<'a> {
    plan: &'a [ChromTranches<'a>],
    ctx: TrancheDecodeCtx<'a>,
}

impl<'a> PlanTrancheDecoder<'a> {
    pub fn new(plan: &'a [ChromTranches<'a>], ctx: TrancheDecodeCtx<'a>) -> Self {
        Self { plan, ctx }
    }
}

impl TrancheDecoder for PlanTrancheDecoder<'_> {
    fn decode(&self, chrom: usize, tranche: usize) -> io::Result<TrancheData> {
        let chrom_tranches = &self.plan[chrom];
        let range = chrom_tranches.tranches[tranche].clone();
        let (input, variants) = decode_tranche(
            &chrom_tranches.label,
            &chrom_tranches.blocks,
            range,
            &self.ctx,
        );
        Ok(TrancheData { input, variants })
    }
}

/// Byte-bounded map of decoded tranches that **inserts until full and never
/// evicts**.
///
/// LRU is the wrong policy for this access pattern. The driver sweeps the B
/// tranches in the same order for every A tranche, so by the time the sweep
/// wraps around, LRU has evicted exactly the entry the next sweep asks for
/// first — the classic cyclic-reference pathology, where a cache one entry too
/// small has a hit rate of zero. Insert-until-full instead keeps whatever it
/// admitted, giving no re-decode at all whenever the candidate universe fits
/// the budget (the panel case, and every small cohort) and degrading to
/// decode-every-time behaviour when it does not.
struct TrancheCache {
    entries: HashMap<(usize, usize), Arc<TrancheData>>,
    used_bytes: usize,
    capacity_bytes: usize,
    per_variant_bytes: usize,
}

impl TrancheCache {
    fn get(&self, chrom: usize, tranche: usize) -> Option<Arc<TrancheData>> {
        self.entries.get(&(chrom, tranche)).map(Arc::clone)
    }

    /// Admit an entry if it still fits. A tranche too large for the remaining
    /// room is simply not cached; it stays correct, just re-decoded later.
    fn admit(&mut self, chrom: usize, tranche: usize, data: &Arc<TrancheData>) {
        let key = (chrom, tranche);
        if self.entries.contains_key(&key) {
            return;
        }
        let bytes = data.resident_bytes(self.per_variant_bytes);
        if self.used_bytes + bytes > self.capacity_bytes {
            return;
        }
        self.used_bytes += bytes;
        self.entries.insert(key, Arc::clone(data));
    }
}

/// Test-only high-water mark of how many distinct [`TrancheData`] are alive
/// at once outside the cache.
///
/// [`RESIDENT_TRANCHES`] is a claim about the *driver*, so a guard derived
/// from [`plan_memory`] cannot test it: the plan and the expectation would
/// both move with the constant. The source is the only vantage point that can
/// observe the truth, because the depth-1 prefetch's `TrancheData` is handed
/// to nothing but the driver's own local — a decoder sees creations and never
/// drops, and a [`PairEmitter`] is passed the A and B tiles but never the
/// prefetched one.
///
/// Holds `Weak` handles to everything it has handed out and marks the peak
/// count that is still upgradeable. Two properties make the mark deterministic
/// rather than a sampling race:
///
/// - it is taken at the end of every `tranche` call, which is where the peak
///   provably falls. The prefetch runs inside `rayon::join` while the crossing
///   closure borrows both the A and the B tranche, and both outlive the join
///   regardless of which thread runs which closure, so at the instant the
///   prefetch registers its own handout all three are alive.
/// - only one `tranche` call is ever in flight: the lookahead is depth 1 and
///   the B loop is serial, so the main loop only fetches when no prefetch is
///   outstanding.
///
/// It counts distinct *values*, not handouts, so a cache hit returning an Arc
/// the driver already holds is not double counted.
/// The mark and the handles live behind one lock rather than in an atomic, so
/// the peak a test reads after the scan is ordered against every worker
/// thread's update without reasoning about memory orderings.
#[cfg(test)]
#[derive(Default)]
struct TrancheLivenessProbe {
    state: Mutex<TrancheLiveness>,
}

#[cfg(test)]
#[derive(Default)]
struct TrancheLiveness {
    handles: Vec<std::sync::Weak<TrancheData>>,
    peak: usize,
}

#[cfg(test)]
impl TrancheLivenessProbe {
    fn record(&self, data: &Arc<TrancheData>) {
        let mut state = self.state.lock().expect("liveness probe");
        // Dropping the dead first is what makes the pointer comparison below
        // sound: a freed allocation can be reused, so only live pointers are
        // reliably distinct.
        state.handles.retain(|weak| weak.strong_count() > 0);
        let ptr = Arc::as_ptr(data);
        if !state.handles.iter().any(|weak| weak.as_ptr() == ptr) {
            state.handles.push(Arc::downgrade(data));
        }
        state.peak = state.peak.max(state.handles.len());
    }

    fn peak(&self) -> usize {
        self.state.lock().expect("liveness probe").peak
    }
}

/// A [`TrancheDecoder`] behind a [`TrancheCache`]: what the driver asks for
/// tranches, so the loop does not decide when a decode happens.
pub(crate) struct CachingTrancheSource<D: TrancheDecoder> {
    decoder: D,
    cache: Mutex<TrancheCache>,
    decodes: AtomicUsize,
    #[cfg(test)]
    liveness: TrancheLivenessProbe,
}

impl<D: TrancheDecoder> CachingTrancheSource<D> {
    pub fn new(decoder: D, capacity_bytes: usize, per_variant_bytes: usize) -> Self {
        Self {
            decoder,
            cache: Mutex::new(TrancheCache {
                entries: HashMap::new(),
                used_bytes: 0,
                capacity_bytes,
                per_variant_bytes: per_variant_bytes.max(1),
            }),
            decodes: AtomicUsize::new(0),
            #[cfg(test)]
            liveness: TrancheLivenessProbe::default(),
        }
    }

    /// How many decodes actually reached the decoder. With a cache large
    /// enough for the universe this equals the tranche count.
    #[cfg(test)]
    pub fn decode_count(&self) -> usize {
        self.decodes.load(Ordering::Relaxed)
    }

    /// Peak distinct tranches the caller held alive at once. Meaningful only
    /// with a zero-capacity cache, where the source retains nothing and every
    /// live tranche is one the driver is holding — which is also the regime
    /// [`RESIDENT_TRANCHES`] describes and the one wide cohorts actually run
    /// in. See [`TrancheLivenessProbe`].
    #[cfg(test)]
    pub fn peak_live_tranches(&self) -> usize {
        self.liveness.peak()
    }

    /// The tranche, from cache if present, decoded and admitted if not.
    ///
    /// The cache lock is deliberately not held across the decode: a miss would
    /// otherwise serialize every other thread behind one parquet read, which
    /// is the opposite of what the prefetch is for. Two threads racing on the
    /// same missing tranche both decode it and the second `admit` is a no-op,
    /// which costs a duplicate decode in a rare case rather than a lock
    /// convoy in the common one.
    pub fn tranche(&self, chrom: usize, tranche: usize) -> io::Result<Arc<TrancheData>> {
        if let Some(hit) = self
            .cache
            .lock()
            .expect("tranche cache")
            .get(chrom, tranche)
        {
            #[cfg(test)]
            self.liveness.record(&hit);
            return Ok(hit);
        }
        self.decodes.fetch_add(1, Ordering::Relaxed);
        let data = Arc::new(self.decoder.decode(chrom, tranche)?);
        self.cache
            .lock()
            .expect("tranche cache")
            .admit(chrom, tranche, &data);
        #[cfg(test)]
        self.liveness.record(&data);
        Ok(data)
    }
}

/// The routing counters and MAF-skip tally accumulated over one tranche-pair
/// cross-product, on the same accounting basis the window engines use.
///
/// Emitted rows are **not** here: they are streamed to a [`PairEmitter`] as
/// they are produced, so a dense tranche pair never materializes its whole
/// result.
pub(crate) struct TranchePairStats {
    /// Kernel-routing counters over every pair that reached the kernel.
    pub counters: PairCounters,
    /// Pairs skipped by the genotype r² upper bound before the kernel.
    pub r2_bound_skipped: u64,
}

/// How one tranche pair is cut into rayon tasks.
///
/// Both axes are striped. Striping A alone leaves the cross product serial
/// whenever the A tile is short — a 30-variant panel against a whole
/// chromosome is one task no matter how many cores are free, which is the
/// measured 1.07x CPU utilisation the 2D grid exists to fix.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct StripeGrid {
    pub a_stripe: usize,
    pub b_stripe: usize,
}

/// Cut an `n_a x n_b` tranche pair into roughly `STRIPES_PER_THREAD * threads`
/// tasks, each holding at least [`MIN_STRIPE_PAIRS`] pairs.
///
/// Pure, so the partitioning is testable without running a scan. Parallelism
/// is taken from the A axis first and only spills onto B when A is too short
/// to supply it, because a full-width B stripe lets each `vi` be reused across
/// the whole inner loop.
pub(crate) fn stripe_grid(n_a: usize, n_b: usize, threads: usize) -> StripeGrid {
    if n_a == 0 || n_b == 0 {
        return StripeGrid {
            a_stripe: 1,
            b_stripe: 1,
        };
    }
    let total = n_a.saturating_mul(n_b);
    if total <= MIN_STRIPE_PAIRS {
        // Not worth splitting at all.
        return StripeGrid {
            a_stripe: n_a,
            b_stripe: n_b,
        };
    }

    let target_tasks = threads.max(1).saturating_mul(STRIPES_PER_THREAD);
    let a_tasks = n_a.min(target_tasks);
    let b_tasks = target_tasks.div_ceil(a_tasks).min(n_b);

    let b_stripe = n_b.div_ceil(b_tasks);
    let mut a_stripe = n_a.div_ceil(a_tasks);
    // Coarsen along A until a task carries its keep. Growing A rather than B
    // keeps the B stripe wide.
    if a_stripe.saturating_mul(b_stripe) < MIN_STRIPE_PAIRS {
        a_stripe = MIN_STRIPE_PAIRS.div_ceil(b_stripe).min(n_a);
    }

    StripeGrid { a_stripe, b_stripe }
}

/// Consumes emitted pairs as the cross product produces them.
///
/// **Called from rayon workers, concurrently**, which is why it takes `&self`.
/// Implementors own whatever synchronization they need; the driver guarantees
/// only that all `emit` calls for one tranche pair happen before that pair's
/// [`CrossChromSink::end_chrom`].
///
/// Rows arrive in stripe-scheduling order, so the sequence of `emit` calls is
/// not reproducible run to run. Pair *content* is.
pub(crate) trait PairEmitter<R>: Sync {
    fn emit(
        &self,
        event: &TranchePairEvent,
        a_tile: &[PreparedVariant],
        b_tile: &[PreparedVariant],
        rows: &[(u32, u32, R)],
    ) -> io::Result<()>;
}

/// Cross every `(a_tile[i], b_tile[j])` pair, invoking `map_pair` for each and
/// keeping the `Some(_)` results. The two tranches are always on different
/// chromosomes (the scan never schedules a same-chromosome tranche pair), so
/// there is no same-chromosome guard: every pair is inter-chromosomal by
/// construction.
///
/// The r² bound skip (`r2_bound_skip`) prunes pairs whose maximum genotype
/// r² given their genotype counts is below `r2_skip_threshold` before any
/// kernel work, exactly as the window engines do. Parallel over
/// `a_tile` stripes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cross_product_tranche<R, F, E>(
    a_tile: &[PreparedVariant],
    b_tile: &[PreparedVariant],
    total_samples: u32,
    r2_bound_skip: R2BoundSkip,
    r2_skip_threshold: f64,
    map_pair: F,
    event: &TranchePairEvent,
    emitter: &E,
) -> io::Result<TranchePairStats>
where
    R: Send,
    F: Fn(&PreparedVariant, &PreparedVariant) -> Option<R> + Sync,
    E: PairEmitter<R>,
{
    let (n_a, n_b) = (a_tile.len(), b_tile.len());
    let grid = stripe_grid(n_a, n_b, rayon::current_num_threads());

    let stripes: Vec<(usize, usize)> = (0..n_a)
        .step_by(grid.a_stripe)
        .flat_map(|a0| (0..n_b).step_by(grid.b_stripe).map(move |b0| (a0, b0)))
        .collect();

    let per_stripe: Vec<(PairCounters, u64)> = stripes
        .into_par_iter()
        .map(|(a0, b0)| -> io::Result<(PairCounters, u64)> {
            empiroar_core::cancel::check_cancelled_io()?;
            let a_end = (a0 + grid.a_stripe).min(n_a);
            let b_end = (b0 + grid.b_stripe).min(n_b);

            let mut rows: Vec<(u32, u32, R)> = Vec::new();
            let mut counters = PairCounters::default();
            let mut r2_bound_skipped = 0u64;

            for (i, vi) in a_tile[a0..a_end].iter().enumerate() {
                for (j, vj) in b_tile[b0..b_end].iter().enumerate() {
                    if r2_bound_skip.skips_pair(vi, vj, total_samples, r2_skip_threshold) {
                        r2_bound_skipped += 1;
                        continue;
                    }
                    counters.record(classify_pair_icld(vi, vj));
                    if let Some(mapped) = map_pair(vi, vj) {
                        rows.push(((a0 + i) as u32, (b0 + j) as u32, mapped));
                        // Bound what one stripe holds. Peak resident rows is
                        // therefore threads * WRITE_BATCH_ROWS, which the
                        // memory plan reserves, rather than the whole
                        // `n_a * n_b` result.
                        if rows.len() >= WRITE_BATCH_ROWS {
                            empiroar_core::cancel::check_cancelled_io()?;
                            emitter.emit(event, a_tile, b_tile, &rows)?;
                            rows.clear();
                        }
                    }
                }
            }

            if !rows.is_empty() {
                empiroar_core::cancel::check_cancelled_io()?;
                emitter.emit(event, a_tile, b_tile, &rows)?;
            }
            Ok((counters, r2_bound_skipped))
        })
        .collect::<io::Result<Vec<_>>>()?;

    let mut stats = TranchePairStats {
        counters: PairCounters::default(),
        r2_bound_skipped: 0,
    };
    for (counters, skipped) in &per_stripe {
        stats.counters.merge(counters);
        stats.r2_bound_skipped += skipped;
    }
    Ok(stats)
}

/// Input / QC-pass tallies of the candidate universe, accumulated by the scan
/// itself as it decodes each tranche on the A side.
///
/// Every counter is `O(#chromosomes)` or `O(#tranches)` — never
/// `O(N × samples)` — so it does not reintroduce the resident-buffer blow-up.
pub(crate) struct UniverseCounts {
    /// Pre-QC decoded variant count per chromosome (canonical chrom order).
    chrom_input: Vec<usize>,
    /// QC-passing count per `[chrom][tranche]`.
    tranche_qc_pass: Vec<Vec<usize>>,
    total_input: usize,
    total_qc_pass: usize,
}

impl UniverseCounts {
    fn new(plan: &[ChromTranches<'_>]) -> Self {
        Self {
            chrom_input: vec![0; plan.len()],
            tranche_qc_pass: plan
                .iter()
                .map(|chrom| vec![0; chrom.tranches.len()])
                .collect(),
            total_input: 0,
            total_qc_pass: 0,
        }
    }

    fn record_tranche(&mut self, chrom: usize, tranche: usize, input: usize, qc_pass: usize) {
        self.chrom_input[chrom] += input;
        self.tranche_qc_pass[chrom][tranche] = qc_pass;
        self.total_input += input;
        self.total_qc_pass += qc_pass;
    }

    pub fn chrom_input(&self, chrom: usize) -> usize {
        self.chrom_input[chrom]
    }

    pub fn chrom_qc_pass(&self, chrom: usize) -> usize {
        self.tranche_qc_pass[chrom].iter().sum()
    }

    pub fn total_input(&self) -> usize {
        self.total_input
    }

    pub fn total_qc_pass(&self) -> usize {
        self.total_qc_pass
    }
}

/// Context for one streamed tranche-pair, handed to a [`CrossChromSink`] so it
/// can name the emitted pairs' endpoints in either chromosome-local or global
/// `seq` terms without re-deriving the layout.
pub(crate) struct TranchePairEvent {
    /// Index of the A (earlier, `variant1`) chromosome in the plan.
    pub a_idx: usize,
    /// Index of the B (later, `variant2`) chromosome in the plan.
    pub b_idx: usize,
    /// Index of the resident A-tranche within its chromosome.
    pub a_tranche: usize,
    /// Index of the streamed B-tranche within its chromosome.
    pub b_tranche: usize,
}

impl TranchePairEvent {
    /// Name the A-side endpoint of an emitted row.
    pub fn a_ref(&self, local: u32) -> TrancheRef {
        TrancheRef {
            chrom: self.a_idx as u32,
            tranche: self.a_tranche as u32,
            local,
        }
    }

    /// Name the B-side endpoint of an emitted row.
    pub fn b_ref(&self, local: u32) -> TrancheRef {
        TrancheRef {
            chrom: self.b_idx as u32,
            tranche: self.b_tranche as u32,
            local,
        }
    }
}

/// Genome-wide kernel-routing totals accumulated across every streamed pair.
#[derive(Default)]
pub(crate) struct InterChromTotals {
    pub counters: PairCounters,
    pub r2_bound_skipped: u64,
}

/// A consumer of the streamed cross-chromosome scan. The reporter implements
/// this to append parquet batches per `variant1` chromosome, while the driver
/// owns the bounded-memory tranche orchestration.
///
/// Lifecycle per A chromosome: one [`Self::begin_chrom`], then per A-tranche a
/// run of [`Self::on_variant`] followed by the tranche pairs' concurrent
/// [`PairEmitter::emit`] calls, then exactly one [`Self::end_chrom`] carrying
/// the chromosome's processing result so per-chromosome output can be
/// finalized (or closed on error / cancellation).
///
/// The lifecycle methods are `&mut self` and strictly serial; row emission is
/// `&self` and concurrent. A sink therefore needs interior mutability only for
/// the state its rows touch, and can keep the rest plain.
pub(crate) trait CrossChromSink<R>: PairEmitter<R> {
    fn begin_chrom(&mut self, a_idx: usize, label: &str) -> io::Result<()>;

    /// Invoked once per QC-passing variant, in chromosome-major order, as the
    /// A pass decodes the tranche holding it.
    ///
    /// This is the **only** place per-variant identity is assigned. The outer
    /// loop already visits every `(chrom, tranche)` exactly once as an A tile,
    /// so a sink that needs per-variant state — the report's allowlist
    /// reconciliation — captures it here rather than paying for a second decode
    /// of the whole universe. Because there is only one pass, no second decode
    /// exists that could disagree with the first about which variants passed QC.
    fn on_variant(&mut self, at: &TrancheRef, variant: &PreparedVariant);

    fn end_chrom(&mut self, a_idx: usize, chrom_result: io::Result<()>) -> io::Result<()>;
}

/// Drive the tranche-streaming cross-chromosome scan.
///
/// For each chromosome A (outer), one A-tranche is decoded and held resident
/// while every later chromosome's tranches are decoded on demand, crossed
/// against the resident A-tranche, and dropped. Peak genotype residency is
/// therefore [`RESIDENT_TRANCHES`] tranches, independent of `N`; only the
/// sink's output (and any `O(N)` scalar state it keeps) grows with the result.
/// Same-chromosome pairs are never scheduled (the inner loop starts at
/// `a_idx + 1`).
///
/// The genome-wide kernel-routing counters are returned; the sink owns the
/// emitted-pair shaping and any per-chromosome tallies it needs.
pub(crate) fn stream_cross_chrom_tiles<R, F, S, D>(
    plan: &[ChromTranches<'_>],
    source: &CachingTrancheSource<D>,
    total_samples: u32,
    r2_bound_skip: R2BoundSkip,
    r2_skip_threshold: f64,
    map_pair: F,
    sink: &mut S,
) -> io::Result<(InterChromTotals, UniverseCounts)>
where
    R: Send,
    F: Fn(&PreparedVariant, &PreparedVariant) -> Option<R> + Sync,
    S: CrossChromSink<R>,
    D: TrancheDecoder,
{
    let mut totals = InterChromTotals::default();
    let mut counts = UniverseCounts::new(plan);
    let k = plan.len();

    for a_idx in 0..k {
        let a_ct = &plan[a_idx];
        sink.begin_chrom(a_idx, &a_ct.label)?;

        let chrom_result: io::Result<()> = (|| {
            for a_ti in 0..a_ct.tranches.len() {
                empiroar_core::cancel::check_cancelled_io()?;
                let a_data = source.tranche(a_idx, a_ti)?;
                let lhs = &a_data.variants;

                // Identity is assigned here, on the tranche's first decode.
                counts.record_tranche(a_idx, a_ti, a_data.input, lhs.len());
                for (local, variant) in lhs.iter().enumerate() {
                    let at = TrancheRef {
                        chrom: a_idx as u32,
                        tranche: a_ti as u32,
                        local: local as u32,
                    };
                    sink.on_variant(&at, variant);
                }

                // An A tile with nothing in it crosses to nothing, so skip the
                // whole inner loop rather than decoding every later tranche to
                // pair it against an empty slice.
                if lhs.is_empty() {
                    continue;
                }

                // The B tranches this A tile crosses, flattened so the
                // lookahead can reach across a chromosome boundary rather than
                // stalling at the end of every chromosome.
                let b_tiles: Vec<(usize, usize)> = plan
                    .iter()
                    .enumerate()
                    .skip(a_idx + 1)
                    .flat_map(|(b_idx, b_ct)| {
                        (0..b_ct.tranches.len()).map(move |b_ti| (b_idx, b_ti))
                    })
                    .collect();

                // Depth-1 lookahead, held by the driver rather than left to
                // the cache. When the cache is full — the regime where decode
                // is a serial stall worth hiding in the first place — a
                // prefetch that relied on the cache to hold its result would
                // be discarded and immediately decoded again, doubling decode
                // work in exactly the case it is meant to help.
                let mut warmed: Option<Arc<TrancheData>> = None;

                for (k, &(b_idx, b_ti)) in b_tiles.iter().enumerate() {
                    let b_data = match warmed.take() {
                        Some(data) => data,
                        None => source.tranche(b_idx, b_ti)?,
                    };
                    let rhs = &b_data.variants;
                    if rhs.is_empty() {
                        continue;
                    }

                    let event = TranchePairEvent {
                        a_idx,
                        b_idx,
                        a_tranche: a_ti,
                        b_tranche: b_ti,
                    };
                    let next = b_tiles.get(k + 1).copied();

                    // Warm the next tranche while this pair is being crossed.
                    // A speculative decode that fails is dropped, not
                    // propagated: the real fetch will surface the error when
                    // the tranche is actually needed, and a run must not fail
                    // on a read it only guessed it would want.
                    let (stats, prefetched) = rayon::join(
                        || {
                            cross_product_tranche(
                                lhs,
                                rhs,
                                total_samples,
                                r2_bound_skip,
                                r2_skip_threshold,
                                &map_pair,
                                &event,
                                &*sink,
                            )
                        },
                        || next.and_then(|(nc, nt)| source.tranche(nc, nt).ok()),
                    );

                    let stats = stats?;
                    warmed = prefetched;
                    totals.counters.merge(&stats.counters);
                    totals.r2_bound_skipped += stats.r2_bound_skipped;
                }
            }
            Ok(())
        })();

        sink.end_chrom(a_idx, chrom_result)?;
    }

    Ok((totals, counts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ld_prune::model::{PreparedVariant, VariantAggregates};
    use croaring::Bitmap;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;

    /// Build a minimal QC-passing variant with a couple of het carriers so the
    /// kernel classification path is exercised.
    fn variant(id: &str, maf: f64, hets: &[u32]) -> PreparedVariant {
        let mut g = ETXRoaringGenotype::new(id.to_string());
        let mut h = Bitmap::new();
        for &s in hets {
            h.add(s);
        }
        g.hets = h;
        PreparedVariant {
            genotype: g,
            position: 0,
            maf,
            seq: 0,
            aggs: VariantAggregates {
                het_ct: hets.len() as u64,
                alt_ct: 0,
                miss_ct: 0,
            },
            planes: None,
            miss_bitset: None,
            carrier_idx: None,
        }
    }

    /// Gathers everything the cross product emitted, so a test can assert on
    /// pair content. Emission order is scheduling-dependent, so tests sort.
    #[derive(Default)]
    struct CollectingEmitter {
        rows: Mutex<Vec<(u32, u32)>>,
    }

    impl PairEmitter<()> for CollectingEmitter {
        fn emit(
            &self,
            _event: &TranchePairEvent,
            _a_tile: &[PreparedVariant],
            _b_tile: &[PreparedVariant],
            rows: &[(u32, u32, ())],
        ) -> io::Result<()> {
            let mut sink = self.rows.lock().unwrap();
            sink.extend(rows.iter().map(|&(i, j, ())| (i, j)));
            Ok(())
        }
    }

    fn pair_event() -> TranchePairEvent {
        TranchePairEvent {
            a_idx: 0,
            b_idx: 1,
            a_tranche: 0,
            b_tranche: 0,
        }
    }

    /// Run a cross product, returning its emitted pairs (sorted) and stats.
    fn cross(
        a_tile: &[PreparedVariant],
        b_tile: &[PreparedVariant],
        r2_bound_skip: R2BoundSkip,
        threshold: f64,
    ) -> (Vec<(u32, u32)>, TranchePairStats) {
        let emitter = CollectingEmitter::default();
        let event = pair_event();
        let stats = cross_product_tranche(
            a_tile,
            b_tile,
            100,
            r2_bound_skip,
            threshold,
            |_, _| Some(()),
            &event,
            &emitter,
        )
        .unwrap();
        let mut rows = emitter.rows.into_inner().unwrap();
        rows.sort_unstable();
        (rows, stats)
    }

    #[test]
    fn cross_product_visits_every_pair_of_the_two_tranches() {
        // Two variants per tranche; the cross-product is the full 2x2 grid,
        // and every pair is inter-chromosomal by construction.
        let a_tile = vec![
            variant("chr1:1:A:T", 0.4, &[0, 1]),
            variant("chr1:2:A:T", 0.4, &[1, 2]),
        ];
        let b_tile = vec![
            variant("chr2:1:A:T", 0.4, &[0, 2]),
            variant("chr2:2:A:T", 0.4, &[2, 3]),
        ];

        let (rows, stats) = cross(&a_tile, &b_tile, R2BoundSkip::Off, 0.0);

        assert_eq!(rows, vec![(0, 0), (0, 1), (1, 0), (1, 1)]);
        assert_eq!(stats.counters.comparisons, 4);
        assert_eq!(stats.r2_bound_skipped, 0);
    }

    #[test]
    fn r2_bound_skip_drops_pairs_below_the_bound() {
        // Three het carriers against one, over 100 samples: the maximum
        // genotype r² is about 0.33, so a 0.5 threshold drops the pair before
        // the kernel runs.
        let a_tile = vec![variant("chr1:1:A:T", 0.5, &[0, 1, 2])];
        let b_tile = vec![variant("chr2:1:A:T", 0.01, &[3])];

        let (rows, stats) = cross(&a_tile, &b_tile, R2BoundSkip::Exact, 0.5);
        assert!(rows.is_empty());
        assert_eq!(stats.r2_bound_skipped, 1);
        assert_eq!(stats.counters.comparisons, 0);

        // With the skip off, the same pair reaches the kernel.
        let (rows, stats) = cross(&a_tile, &b_tile, R2BoundSkip::Off, 0.5);
        assert_eq!(rows.len(), 1);
        assert_eq!(stats.counters.comparisons, 1);
    }

    /// The 2D grid exists so a short A tile does not collapse the cross
    /// product to one task. Striping A alone is what measured 1.07x CPU
    /// utilisation on a small panel against a whole chromosome.
    #[test]
    fn stripe_grid_splits_the_b_axis_when_a_is_too_short_to_parallelise() {
        let threads = 8;
        let tall = stripe_grid(100_000, 4, threads);
        assert_eq!(
            tall.b_stripe, 4,
            "a tall A tile keeps the B axis whole so each vi is reused across it"
        );
        assert!(tall.a_stripe < 100_000, "and splits along A");

        // 2 A rows cannot supply 64 tasks on their own; without a B split this
        // would be 2 tasks regardless of thread count.
        let wide = stripe_grid(2, 100_000, threads);
        assert!(
            wide.b_stripe < 100_000,
            "a short A tile must take its parallelism from B, got {wide:?}"
        );
        let tasks = 2usize.div_ceil(wide.a_stripe) * 100_000usize.div_ceil(wide.b_stripe);
        assert!(tasks >= threads, "only {tasks} tasks for {threads} threads");
    }

    #[test]
    fn stripe_grid_keeps_tasks_above_the_work_floor() {
        // Every stripe of a large tile carries at least the floor.
        for (n_a, n_b) in [(100_000, 4), (2, 100_000), (500, 500), (4_200, 2)] {
            let grid = stripe_grid(n_a, n_b, 8);
            assert!(
                grid.a_stripe * grid.b_stripe >= MIN_STRIPE_PAIRS.min(n_a * n_b),
                "({n_a}x{n_b}) -> {grid:?} is below the work floor"
            );
        }
        // A tile smaller than the floor is a single task, not a swarm of
        // trivial ones.
        assert_eq!(
            stripe_grid(4, 4, 8),
            StripeGrid {
                a_stripe: 4,
                b_stripe: 4
            }
        );
        // Degenerate tiles must not divide by zero.
        assert_eq!(
            stripe_grid(0, 10, 8),
            StripeGrid {
                a_stripe: 1,
                b_stripe: 1
            }
        );
    }

    fn block(chrom: &str, block_index: usize, total_variants: usize) -> BlockMetadata {
        BlockMetadata {
            row_groups: Vec::new(),
            block_index,
            total_variants,
            global_start_snp: 0,
            global_end_snp: total_variants,
            chromosome: chrom.to_string(),
        }
    }

    #[test]
    fn per_variant_estimate_grows_with_samples_and_packing() {
        // More samples => more bytes; packing planes add to the footprint.
        let small = estimate_prepared_variant_bytes(1_000, true);
        let large = estimate_prepared_variant_bytes(500_000, true);
        assert!(large > small);
        assert!(
            estimate_prepared_variant_bytes(500_000, true)
                > estimate_prepared_variant_bytes(500_000, false)
        );
    }

    /// Pins the per-variant cost at the target workload's sample count, since
    /// every statement about the ICLD memory plan is quoted in terms of it: a
    /// 4,096-variant tranche is ~1.5 GB and three live tranches ~4.3 GiB, which
    /// is what makes the 2 GiB default budget unmeetable there.
    #[test]
    fn per_variant_estimate_at_the_target_cohort_width() {
        // 172,032 carrier-bitmap + 150,000 planes + 50,000 miss_bitset + 1,024.
        assert_eq!(estimate_prepared_variant_bytes(400_000, true), 373_056);
    }

    /// The estimate must bound what a real [`PreparedVariant`] allocates, not
    /// merely rise with the sample count — a monotone but low estimate is
    /// exactly the failure mode where the byte budget is honoured on paper
    /// while peak RSS runs past it.
    ///
    /// Measures the worst case the estimate claims to cover: all three carrier
    /// bitmaps fully dense, planes built, a dense `miss_bitset`, and a
    /// `CarrierIndices` at its gate.
    #[test]
    fn per_variant_estimate_upper_bounds_a_real_prepared_variant() {
        use crate::packed_dense::{pack_bitmaps, DENSE_PACK_THRESHOLD};

        for samples in [1_024u32, 16_384, 200_000] {
            let s = samples as usize;
            let mut hets = Bitmap::new();
            let mut alts = Bitmap::new();
            let mut miss = Bitmap::new();
            // Partition every sample across the three bitmaps so their summed
            // cardinality is the whole cohort, the densest a real variant gets.
            for i in 0..samples {
                match i % 3 {
                    0 => hets.add(i),
                    1 => alts.add(i),
                    _ => miss.add(i),
                }
            }

            let planes = pack_bitmaps(&hets, &alts, &miss, samples);
            let plane_bytes = 3 * planes.words() * std::mem::size_of::<u64>();
            // Portable serialization mirrors the container layout croaring
            // holds in memory (2 bytes per element in an array container, a
            // flat 8 KiB in a bitset container), so it is a fair stand-in for
            // the heap a bitmap occupies.
            let bitmap_bytes: usize = [&hets, &alts, &miss]
                .iter()
                .map(|b| b.get_serialized_size_in_bytes::<croaring::Portable>())
                .sum();
            let miss_bitset_bytes = s.div_ceil(8);
            let carrier_bytes = (DENSE_PACK_THRESHOLD as usize).min(s) * std::mem::size_of::<u32>();

            // Planes and carrier indices never coexist on one variant, so the
            // real worst case charges the larger of the two, as the estimate does.
            let actual = bitmap_bytes + plane_bytes.max(carrier_bytes) + miss_bitset_bytes;
            let estimated = estimate_prepared_variant_bytes(samples, true);

            assert!(
                estimated >= actual,
                "estimate {estimated} under-counts a real variant's {actual} bytes \
                 at {samples} samples"
            );
        }
    }

    /// The reporter plans 4096-variant blocks (`LD_BLOCK_VARIANTS`), so that
    /// is the granularity the planning tests have to reason at.
    const ENGINE_BLOCK_VARIANTS: usize = 4_096;

    #[test]
    fn tranche_size_shrinks_as_samples_grow_keeping_bytes_flat() {
        // The whole point of the byte budget: T falls as the per-variant
        // footprint rises, so peak bytes stay bounded independent of N.
        let budget = ICLD_MEM_BUDGET_FLOOR_BYTES;
        let block = ENGINE_BLOCK_VARIANTS;
        let t_small = plan_memory(1_000, true, budget, 8, block).tranche_variants;
        let t_large = plan_memory(1_000_000, true, budget, 8, block).tranche_variants;
        assert!(t_large <= t_small);
        assert!((T_MIN..=T_MAX).contains(&t_small));
        assert!((T_MIN..=T_MAX).contains(&t_large));
        // More threads means more reserved row bytes, so fewer genotype bytes.
        assert!(
            plan_memory(50_000, true, budget, 64, block).tranche_variants
                <= plan_memory(50_000, true, budget, 1, block).tranche_variants
        );
    }

    /// The tranche size must be something [`plan_inter_chrom_tiles`] can
    /// actually cut: it accumulates whole blocks, so any target that is not a
    /// block multiple is silently rounded *up* at plan time and the byte
    /// budget is checked against a size that never occurs. At 400k samples the
    /// old plan reported 2,743 variants where the planner produced 4,096.
    #[test]
    fn tranche_size_is_a_whole_number_of_planning_blocks() {
        let budget = ICLD_MEM_BUDGET_FLOOR_BYTES;
        for samples in [200u32, 1_000, 50_000, 200_000, 400_000, 500_000] {
            for block in [1usize, 512, ENGINE_BLOCK_VARIANTS, 16_384] {
                let plan = plan_memory(samples, true, budget, 8, block);
                assert_eq!(
                    plan.tranche_variants % block,
                    0,
                    "samples={samples} block={block}: {} is not a block multiple",
                    plan.tranche_variants
                );
                assert!(
                    plan.tranche_variants >= block,
                    "samples={samples} block={block}: a tranche cannot be smaller \
                     than one block, got {}",
                    plan.tranche_variants
                );
            }
        }
    }

    /// The guard on the byte budget, at the granularity the planner really
    /// cuts at and against the real number of live tranches.
    ///
    /// This is the test that has to catch both residency bugs: it re-derives
    /// residency from `plan.resident_bytes()` (so `RESIDENT_TRANCHES` omitting
    /// the B tranche being crossed shows up as an overrun) and sweeps block
    /// sizes (so a plan that reports a sub-block tranche shows up too).
    ///
    /// The one licensed overrun is the granularity floor: a single-block
    /// tranche pair can be larger than the whole budget on a wide cohort, and
    /// there is nothing finer to cut. The plan must then be at exactly one
    /// block with an emptied cache — a bounded, reportable overrun rather than
    /// a silent one.
    #[test]
    fn plan_memory_never_exceeds_its_budget() {
        let budget = ICLD_MEM_BUDGET_FLOOR_BYTES;
        for samples in [200u32, 1_000, 50_000, 200_000, 400_000, 500_000] {
            for threads in [1usize, 4, 16, 64] {
                for dense_on in [false, true] {
                    for block in [1usize, 512, ENGINE_BLOCK_VARIANTS] {
                        let plan = plan_memory(samples, dense_on, budget, threads, block);
                        let rows = (threads * WRITE_BATCH_ROWS * EMITTED_ROW_BYTES).min(budget / 2);
                        let total = rows + plan.resident_bytes() + plan.cache_bytes;
                        let case = format!(
                            "samples={samples} threads={threads} dense={dense_on} block={block}"
                        );

                        if total > budget {
                            assert_eq!(
                                plan.tranche_variants, block,
                                "{case}: overran the budget at {} variants, which is more \
                                 than the one-block floor the overrun is licensed for",
                                plan.tranche_variants
                            );
                            assert_eq!(
                                plan.cache_bytes, 0,
                                "{case}: a plan already over budget must not also \
                                 reserve cache"
                            );
                            continue;
                        }

                        assert!(
                            total <= budget,
                            "{case}: rows {rows} + resident {} + cache {} = {total} \
                             exceeds budget {budget}",
                            plan.resident_bytes(),
                            plan.cache_bytes
                        );
                        // And not sandbagged: one more block would not fit
                        // (unless the ceiling, not the budget, is what bound it).
                        if plan.tranche_variants < T_MAX {
                            let grown = (plan.tranche_variants + block)
                                * plan.per_variant_bytes
                                * RESIDENT_TRANCHES;
                            assert!(
                                rows + grown > budget,
                                "{case}: {} variants leaves room for another block",
                                plan.tranche_variants
                            );
                        }
                    }
                }
            }
        }
    }

    /// A cohort narrow enough that a `T_MAX` tranche pair comfortably fits the
    /// budget must still get the ceiling, not a fragmented tranche. Correcting
    /// the per-variant estimate raised it several-fold, and pushing small
    /// cohorts off the ceiling would be a silent throughput regression — more
    /// tranche pairs is precisely the re-decode cost this work exists to cut.
    ///
    /// The ceiling is genuinely lost somewhere in the low thousands of
    /// samples, and that is correct rather than pessimism: by 10k samples a
    /// `T_MAX` tranche pair really would be several GiB, which is what the old
    /// estimate was failing to notice.
    #[test]
    fn small_cohorts_still_reach_the_tranche_ceiling() {
        for samples in [200u32, 1_000] {
            assert_eq!(
                plan_memory(
                    samples,
                    true,
                    ICLD_MEM_BUDGET_FLOOR_BYTES,
                    8,
                    ENGINE_BLOCK_VARIANTS
                )
                .tranche_variants,
                T_MAX,
                "{samples} samples should not fragment into sub-ceiling tranches"
            );
        }
    }

    /// On a cohort so wide that even the finest cut available overruns the
    /// budget, that floor wins and the cache is emptied rather than the plan
    /// quietly returning a tranche nothing can produce.
    ///
    /// With production 4096-variant blocks the floor is one block; `T_MIN`
    /// only binds for a caller planning finer blocks than that.
    #[test]
    fn plan_memory_prefers_the_granularity_floor_over_an_unmeetable_budget() {
        let tiny_budget = 8 * 1024 * 1024;

        let blocked = plan_memory(1_000_000, true, tiny_budget, 8, ENGINE_BLOCK_VARIANTS);
        assert_eq!(blocked.tranche_variants, ENGINE_BLOCK_VARIANTS);
        assert_eq!(blocked.cache_bytes, 0);

        let fine = plan_memory(1_000_000, true, tiny_budget, 8, 1);
        assert_eq!(fine.tranche_variants, T_MIN);
        assert_eq!(fine.cache_bytes, 0);
    }

    /// The regime the starvation warning exists for. At the target workload's
    /// width a 2 GiB budget cannot hold one cached tranche *and* cannot even
    /// hold the three live ones, because a single 4096-variant block is
    /// already ~1.4 GiB. Both facts are now reported instead of silently
    /// true, and the budget knob is what moves them.
    #[test]
    fn the_target_cohort_width_starves_the_cache_and_overruns_a_two_gib_budget() {
        let tight_plan = plan_memory(
            400_000,
            true,
            ICLD_MEM_BUDGET_FLOOR_BYTES,
            8,
            ENGINE_BLOCK_VARIANTS,
        );

        assert_eq!(
            tight_plan.tranche_variants, ENGINE_BLOCK_VARIANTS,
            "the byte budget suggests fewer variants than one block, so the plan must \
             report the block it will actually cut"
        );
        assert!(
            !tight_plan.cache_admits_a_tranche(),
            "a 2 GiB budget leaves {} bytes of cache for a {}-byte tranche; if this \
             ever passes, the starvation warning needs revisiting",
            tight_plan.cache_bytes,
            tight_plan.tranche_bytes()
        );
        assert!(
            tight_plan.resident_bytes() > ICLD_MEM_BUDGET_FLOOR_BYTES,
            "three live 4096-variant tranches at 400k samples are {} bytes, which is \
             the overrun the plan reports rather than hiding",
            tight_plan.resident_bytes()
        );

        // The knob has to move the plan, otherwise the warning names no remedy.
        // It buys a larger tranche (which is what cuts re-decode in the
        // uncached regime), not a larger cache.
        let roomy = plan_memory(
            400_000,
            true,
            32 * 1024 * 1024 * 1024,
            8,
            ENGINE_BLOCK_VARIANTS,
        );
        assert!(
            roomy.tranche_variants > tight_plan.tranche_variants,
            "raising the budget must enlarge the tranche, got {} vs {}",
            roomy.tranche_variants,
            tight_plan.tranche_variants
        );
    }

    /// A decoder that records what it was asked to decode, so re-decode is a
    /// counted fact rather than something inferred from elapsed time.
    struct CountingDecoder {
        per_tranche: usize,
        calls: Mutex<Vec<(usize, usize)>>,
    }

    impl CountingDecoder {
        fn new(per_tranche: usize) -> Self {
            Self {
                per_tranche,
                calls: Mutex::new(Vec::new()),
            }
        }
    }

    impl TrancheDecoder for CountingDecoder {
        fn decode(&self, chrom: usize, tranche: usize) -> io::Result<TrancheData> {
            self.calls.lock().unwrap().push((chrom, tranche));
            let variants = (0..self.per_tranche)
                .map(|i| variant(&format!("chr{chrom}:{tranche}{i}:A:T"), 0.4, &[0, 1]))
                .collect();
            Ok(TrancheData {
                input: self.per_tranche,
                variants,
            })
        }
    }

    /// Counts what the driver handed it, so a scan can be checked for having
    /// done the same work regardless of how many decodes it took.
    #[derive(Default)]
    struct CountingSink {
        variants: usize,
        pairs: AtomicUsize,
    }

    impl PairEmitter<()> for CountingSink {
        fn emit(
            &self,
            _event: &TranchePairEvent,
            _a: &[PreparedVariant],
            _b: &[PreparedVariant],
            rows: &[(u32, u32, ())],
        ) -> io::Result<()> {
            self.pairs.fetch_add(rows.len(), Ordering::Relaxed);
            Ok(())
        }
    }

    impl CrossChromSink<()> for CountingSink {
        fn begin_chrom(&mut self, _a_idx: usize, _label: &str) -> io::Result<()> {
            Ok(())
        }
        fn on_variant(&mut self, _at: &TrancheRef, _variant: &PreparedVariant) {
            self.variants += 1;
        }
        fn end_chrom(&mut self, _a_idx: usize, chrom_result: io::Result<()>) -> io::Result<()> {
            chrom_result
        }
    }

    /// Three chromosomes of two single-block tranches each.
    fn six_tranche_blocks() -> Vec<BlockMetadata> {
        (1..=3)
            .flat_map(|c| {
                let label = format!("chr{c}");
                (0..2).map(move |b| block(&label, b, 100))
            })
            .collect()
    }

    const PER_TRANCHE: usize = 2;
    const BYTES_PER_VARIANT: usize = 100;

    fn run_scan(capacity_bytes: usize) -> (usize, CountingSink) {
        let blocks = six_tranche_blocks();
        let plan = plan_inter_chrom_tiles(&blocks, 100);
        assert_eq!(
            plan.iter().map(|c| c.tranches.len()).sum::<usize>(),
            6,
            "fixture must plan six tranches or the counts below mean nothing"
        );

        let source = CachingTrancheSource::new(
            CountingDecoder::new(PER_TRANCHE),
            capacity_bytes,
            BYTES_PER_VARIANT,
        );
        let mut sink = CountingSink::default();
        stream_cross_chrom_tiles(
            &plan,
            &source,
            100,
            R2BoundSkip::Off,
            0.0,
            |_, _| Some(()),
            &mut sink,
        )
        .unwrap();
        (source.decode_count(), sink)
    }

    /// Peak distinct tranches the *driver* held alive at once while scanning a
    /// `chroms x tranches_per_chrom` plan.
    ///
    /// The cache is given zero capacity on purpose: the source then retains
    /// nothing, so every live `TrancheData` is one the driver is holding. That
    /// is both the set [`RESIDENT_TRANCHES`] describes and the regime wide
    /// cohorts really run in (see `IcldMemoryPlan::cache_admits_a_tranche`).
    fn peak_live_tranches(chroms: usize, tranches_per_chrom: usize) -> usize {
        let blocks: Vec<BlockMetadata> = (1..=chroms)
            .flat_map(|c| {
                let label = format!("chr{c}");
                (0..tranches_per_chrom).map(move |b| block(&label, b, 100))
            })
            .collect();
        let plan = plan_inter_chrom_tiles(&blocks, 100);
        assert_eq!(
            plan.iter().map(|c| c.tranches.len()).sum::<usize>(),
            chroms * tranches_per_chrom,
            "fixture must cut one tranche per block or the shape sweep is not \
             varying what it claims to"
        );

        let source =
            CachingTrancheSource::new(CountingDecoder::new(PER_TRANCHE), 0, BYTES_PER_VARIANT);
        let mut sink = CountingSink::default();
        stream_cross_chrom_tiles(
            &plan,
            &source,
            100,
            R2BoundSkip::Off,
            0.0,
            |_, _| Some(()),
            &mut sink,
        )
        .unwrap();
        source.peak_live_tranches()
    }

    /// [`RESIDENT_TRANCHES`] is a claim about what the driver holds, so it has
    /// to be pinned by watching the driver. A guard that re-derives residency
    /// from `plan_memory` cannot do it: the plan and the expectation both move
    /// with the constant, so the assertion is self-referential and passes at
    /// any value. That is why a constant of 2 survived its own budget
    /// test while the driver held three.
    ///
    /// Inside `stream_cross_chrom_tiles`' `rayon::join` the live set is the A
    /// tranche, the B tranche being crossed, and the depth-1 prefetch. This
    /// observes that count through [`TrancheLivenessProbe`] and fails if the
    /// constant stops matching it — which is exactly what a rework of the
    /// prefetch depth would cause.
    ///
    /// Swept over plan shape because the peak has to be a constant rather than
    /// a function of the tranche count; that independence from `N` is the
    /// bounded-memory claim the whole module rests on. Every shape gives the
    /// first A tranche at least two B tranches, so the prefetch is genuinely
    /// exercised, including across a chromosome boundary.
    #[test]
    fn driver_holds_exactly_the_budgeted_number_of_tranches() {
        for (chroms, per_chrom) in [(3usize, 2usize), (4, 3), (2, 8), (6, 1)] {
            let peak = peak_live_tranches(chroms, per_chrom);
            assert_eq!(
                peak,
                RESIDENT_TRANCHES,
                "{chroms} chromosomes x {per_chrom} tranches: the driver held {peak} \
                 tranches alive at once but the memory plan budgets for \
                 {RESIDENT_TRANCHES}, so peak genotype residency is mis-stated by \
                 {} tranche(s)",
                peak.abs_diff(RESIDENT_TRANCHES)
            );
        }
    }

    /// The C1 fix: with room for the whole universe, every tranche is decoded
    /// exactly once no matter how many times the cyclic sweep asks for it.
    #[test]
    fn cache_decodes_each_tranche_once_when_the_universe_fits() {
        let whole_universe = 6 * PER_TRANCHE * BYTES_PER_VARIANT;
        let (decodes, sink) = run_scan(whole_universe);

        assert_eq!(decodes, 6, "one decode per tranche, no re-decode");
        assert_eq!(sink.variants, 6 * PER_TRANCHE, "every variant seen once");
        // 3 chromosome pairs x (2 x PER_TRANCHE)^2 / ... : each of the 3
        // cross-chromosome chromosome pairs crosses 2x2 tranche pairs of
        // PER_TRANCHE^2 variants.
        assert_eq!(sink.pairs.into_inner(), 3 * 4 * PER_TRANCHE * PER_TRANCHE);
    }

    /// With no room at all the driver falls back to exactly the behaviour it
    /// had before the cache: every B tranche re-decoded for every A tranche.
    /// Pinning the analytic count is what shows the win above is the cache
    /// and not a quieter loop.
    #[test]
    fn without_cache_capacity_b_tranches_are_redecoded_per_a_tranche() {
        let (decodes, sink) = run_scan(0);

        // 6 A-side decodes, plus B decodes: chr1's 2 tranches each sweep 4
        // later tranches, chr2's 2 each sweep 2, chr3 sweeps none.
        assert_eq!(decodes, 6 + (2 * 4 + 2 * 2));
        // Identical work regardless of how it was fed.
        assert_eq!(sink.variants, 6 * PER_TRANCHE);
        assert_eq!(sink.pairs.into_inner(), 3 * 4 * PER_TRANCHE * PER_TRANCHE);
    }

    /// A cache too small for the universe admits what fits and leaves the rest
    /// to be re-decoded, rather than thrashing or refusing to cache at all.
    #[test]
    fn partial_cache_capacity_admits_what_fits() {
        let two_tranches = 2 * PER_TRANCHE * BYTES_PER_VARIANT;
        let (decodes, sink) = run_scan(two_tranches);

        let (uncached, cached) = (run_scan(0).0, run_scan(usize::MAX).0);
        assert!(
            decodes > cached && decodes < uncached,
            "partial cache should land between {cached} and {uncached}, got {decodes}"
        );
        assert_eq!(sink.pairs.into_inner(), 3 * 4 * PER_TRANCHE * PER_TRANCHE);
    }

    #[test]
    fn planning_groups_by_chromosome_in_canonical_order() {
        // Blocks handed in a jumbled order still emit chr1 before chr2, and the
        // blocks within a chromosome are ordered by block_index.
        let blocks = vec![
            block("chr2", 5, 10),
            block("chr1", 3, 10),
            block("chr1", 1, 10),
        ];
        let plan = plan_inter_chrom_tiles(&blocks, 10_000);
        let labels: Vec<&str> = plan.iter().map(|c| c.label.as_str()).collect();
        assert_eq!(labels, vec!["chr1", "chr2"]);
        let chr1_block_order: Vec<usize> = plan[0].blocks.iter().map(|b| b.block_index).collect();
        assert_eq!(chr1_block_order, vec![1, 3]);
    }

    #[test]
    fn planning_cuts_multi_block_chromosomes_into_multiple_tranches() {
        // Four 100-variant blocks with a 250-variant tranche budget cut into
        // two tranches ([0,1,2) reaches 300 >= 250; then [3,4)); a single-block
        // chromosome is always exactly one tranche regardless of budget.
        let blocks = vec![
            block("chr1", 0, 100),
            block("chr1", 1, 100),
            block("chr1", 2, 100),
            block("chr1", 3, 100),
            block("chr2", 0, 100),
        ];
        let plan = plan_inter_chrom_tiles(&blocks, 250);
        assert_eq!(plan[0].label, "chr1");
        assert_eq!(plan[0].tranches, vec![0..3, 3..4]);
        assert_eq!(plan[1].label, "chr2");
        assert_eq!(plan[1].tranches, vec![0..1]);

        // A budget larger than the chromosome yields a single tranche.
        let whole = plan_inter_chrom_tiles(&blocks, 100_000);
        assert_eq!(whole[0].tranches, vec![0..4]);
    }

    #[test]
    fn cross_product_tranche_observes_cancellation() {
        // Cancellation is a process-global flag, so run the body in an isolated
        // re-exec of the test binary to avoid tripping parallel tests (same
        // technique as the clump scheduler's cancellation test).
        const CHILD: &str = "EMPIROAR_ICLD_CANCEL_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "inter_chrom::tests::cross_product_tranche_observes_cancellation",
                ])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }

        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                empiroar_core::cancel::reset_cancel();
            }
        }
        let _reset = Reset;
        empiroar_core::cancel::request_cancel();

        let a_tile = vec![variant("chr1:1:A:T", 0.4, &[0, 1])];
        let b_tile = vec![variant("chr2:1:A:T", 0.4, &[0, 2])];
        let emitter = CollectingEmitter::default();
        let event = pair_event();
        match cross_product_tranche(
            &a_tile,
            &b_tile,
            100,
            R2BoundSkip::Off,
            0.0,
            |_, _| Some(()),
            &event,
            &emitter,
        ) {
            Ok(_) => panic!("a set cancellation flag must abort the cross-product"),
            Err(err) => assert_eq!(err.kind(), std::io::ErrorKind::Interrupted),
        }
    }

    /// Env mutation is process-global, so the override tests serialize on one
    /// lock rather than racing each other's transient state.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn env_override_forces_tranche_size() {
        // The internal override wins over the auto-sized budget; a zero /
        // unparseable value is ignored.
        let _guard = ENV_LOCK.lock().unwrap();
        let key = ICLD_TRANCHE_VARIANTS_ENV;
        std::env::set_var(key, "7");
        // Block size 1 so the forced value is achievable; the tile planner
        // cannot cut finer than a block, so the override is quantized too.
        let forced = resolve_memory_plan(50_000, true, 1, None);
        assert_eq!(forced.tranche_variants, 7);
        assert_eq!(
            resolve_memory_plan(50_000, true, ENGINE_BLOCK_VARIANTS, None).tranche_variants,
            ENGINE_BLOCK_VARIANTS,
            "an override below one block still costs a whole block"
        );
        // The override moves the tranche size only; the cache reservation is
        // still the planned one, so it cannot be used to escape the budget.
        assert_eq!(
            forced.cache_bytes,
            plan_memory(
                50_000,
                true,
                resolve_budget(None).bytes,
                rayon::current_num_threads(),
                1
            )
            .cache_bytes
        );

        std::env::set_var(key, "0");
        assert_ne!(
            resolve_memory_plan(50_000, true, 1, None).tranche_variants,
            0
        );
        std::env::remove_var(key);
    }

    /// The auto formula is pure: detection failure uses the 2 GiB floor; a
    /// host smaller than the floor is capped at that host; otherwise 60%
    /// applies, with the floor when 60% is smaller but the host can hold it.
    #[test]
    fn auto_budget_formula_is_sixty_percent_floored_at_two_gib() {
        assert_eq!(ram_fraction_budget_bytes(None), ICLD_MEM_BUDGET_FLOOR_BYTES);
        assert_eq!(
            ram_fraction_budget_bytes(Some(0)),
            ICLD_MEM_BUDGET_FLOOR_BYTES
        );
        // 1 GiB × 3/5 = 0.6 GiB, below the floor, but the floor does not fit.
        assert_eq!(ram_fraction_budget_bytes(Some(1 << 30)), 1 << 30);
        // 3 GiB × 3/5 = 1.8 GiB, below the floor, and 2 GiB still fits.
        let three_gib = 3u64 << 30;
        assert_eq!(
            ram_fraction_budget_bytes(Some(three_gib)),
            ICLD_MEM_BUDGET_FLOOR_BYTES
        );
        // 4 GiB × 3/5 = 2.4 GiB, above the floor.
        let four_gib = 4u64 << 30;
        assert_eq!(
            ram_fraction_budget_bytes(Some(four_gib)),
            (four_gib as u128 * 3 / 5) as usize
        );
        let sixteen_gib = 16u64 << 30;
        assert_eq!(
            ram_fraction_budget_bytes(Some(sixteen_gib)),
            (sixteen_gib as u128 * 3 / 5) as usize
        );
    }

    /// The usable-RAM probe is the only input to the auto default. Pinning that
    /// wiring keeps `default_icld_mem_budget_bytes` from drifting off the
    /// pure formula.
    #[test]
    fn auto_budget_is_the_formula_applied_to_detected_ram() {
        assert_eq!(
            default_icld_mem_budget_bytes(),
            ram_fraction_budget_bytes(empiroar_runtime::run_metadata::detect_usable_ram_bytes())
        );
        let auto = resolve_budget(None);
        assert_eq!(auto.bytes, default_icld_mem_budget_bytes());
        assert!(matches!(auto.source, BudgetSource::Auto));
    }

    /// The budget knob has to actually move the plan, otherwise an operator
    /// staring at the starvation warning has nothing to do about it.
    #[test]
    fn explicit_budget_mib_overrides_the_auto_default() {
        let auto = resolve_budget(None);
        assert!(matches!(auto.source, BudgetSource::Auto));

        let roomy_budget = resolve_budget(Some(32_768));
        assert_eq!(roomy_budget.bytes, 32_768 * MIB);
        assert!(matches!(roomy_budget.source, BudgetSource::Explicit));
        let small = resolve_budget(Some(512));
        assert_eq!(small.bytes, 512 * MIB);
        assert!(matches!(small.source, BudgetSource::Explicit));
        // Zero is not a budget; it falls back to auto rather than emptying the plan.
        let zero = resolve_budget(Some(0));
        assert_eq!(zero.bytes, auto.bytes);
        assert!(matches!(zero.source, BudgetSource::Auto));
        // Overflow saturates at usize::MAX instead of silently auto-sizing.
        let huge = resolve_budget(Some(usize::MAX));
        assert_eq!(huge.bytes, usize::MAX);
        assert!(matches!(huge.source, BudgetSource::Explicit));

        // `resolve_memory_plan` still honours the tranche-size env hatch, so this
        // serializes against `env_override_forces_tranche_size`.
        let _guard = ENV_LOCK.lock().unwrap();
        std::env::remove_var(ICLD_TRANCHE_VARIANTS_ENV);
        let roomy = resolve_memory_plan(400_000, true, ENGINE_BLOCK_VARIANTS, Some(32_768));
        assert!(
            roomy.tranche_variants > ENGINE_BLOCK_VARIANTS,
            "a 32 GiB budget must lift the 400k-sample plan off the one-block floor, \
             got {} variants",
            roomy.tranche_variants
        );
        let tight = resolve_memory_plan(400_000, true, ENGINE_BLOCK_VARIANTS, Some(2048));
        assert!(
            roomy.tranche_variants > tight.tranche_variants,
            "raising the budget must enlarge the tranche, got {} vs {}",
            roomy.tranche_variants,
            tight.tranche_variants
        );
    }
}
