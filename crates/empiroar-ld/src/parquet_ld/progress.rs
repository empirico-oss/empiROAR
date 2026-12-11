//! Wave-size budget and opt-in scan progress.
//!
//! Sizes the auto wave from a RAM fraction and reports estimated kernel
//! comparisons. Window sizes and the wave memory fraction are unchanged.

use std::collections::HashMap;

use empiroar_genotype_io::genetic_entity_repo::BlockMetadata;
use empiroar_runtime::progress::ProgressReporter;

/// Upper bound on the auto wave size in blocks. The auto path
/// ([`auto_wave_blocks`]) sizes the wave from a RAM budget derived from the
/// sample count, then clamps to this ceiling so it never exceeds the
/// historical cap on small-sample datasets (behavior-preserving there).
/// Chromosomes with fewer blocks run as a single wave (maximum
/// within-chromosome parallelism). Peak resident genotypes are bounded to
/// roughly `(wave_blocks + halo) * 4096` variants for the one chromosome in
/// flight (the window outer loop is serial; see [`calculate_ld`]).
pub(super) const MAX_WAVE_BLOCKS: usize = 64;

/// Fraction of detected system RAM the auto wave sizer is allowed to spend on
/// one resident wave. The remainder is headroom for the right halo, decode
/// scratch, the emitted-row buffer, the parquet sink, and the OS. Because the
/// window outer loop is serial, only one wave is resident at a time, so the
/// whole fraction funds a single wave (no division across concurrent
/// chromosomes).
pub(super) const WAVE_MEMORY_FRACTION: f64 = 0.6;

/// Conservative RAM budget used when system detection returns nothing, so the
/// auto sizer degrades to a bounded wave rather than the full 64-block cap on
/// an unknown host.
const WAVE_BUDGET_FALLBACK_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Multiplier on the packed-planes byte estimate to cover the resident roaring
/// genotype and the occasional `miss_bitset` that ride alongside the planes in
/// a `PreparedVariant`. Keeps the estimate a conservative over-approximation so
/// the resolved wave stays inside the budget.
const PER_VARIANT_SLACK: f64 = 1.3;

/// Detected total system RAM in bytes, falling back to
/// [`WAVE_BUDGET_FALLBACK_BYTES`] when the platform reports nothing usable.
/// Reuses the shared cross-platform probe in `empiroar-runtime` rather than
/// duplicating the sysinfo/`/proc`/`sysctl` logic here.
pub(super) fn detected_ram_bytes() -> u64 {
    empiroar_runtime::run_metadata::detect_total_ram_bytes()
        .filter(|&b| b > 0)
        .unwrap_or(WAVE_BUDGET_FALLBACK_BYTES)
}

/// Resident byte cost of one prepared variant, dominated by the packed
/// bit-planes when the dense fast path is on. Three `het/alt/miss` planes of
/// `ceil(total_samples / 64)` u64 words each, times a slack factor for the
/// roaring genotype and occasional missing-bitset. When the dense fast path is
/// off no planes are built, so a single-plane genotype estimate is used.
///
/// This is an intentional `PackMode::All` worst-case upper bound: it assumes
/// every QC-passing variant carries planes when dense is on. Under
/// `PackMode::Gated`, sparse missing-free variants skip packing, so the true
/// residency is lower and the sizer is deliberately conservative (smaller
/// waves, more decode rounds) rather than risk under-budgeting into OOM.
pub(super) fn per_variant_bytes(total_samples: u32, dense_on: bool) -> u64 {
    let plane_words = (total_samples as u64).div_ceil(64);
    let planes = if dense_on { 3 } else { 1 };
    let base = planes * plane_words * 8;
    ((base as f64) * PER_VARIANT_SLACK).ceil() as u64
}

/// Auto wave size (in blocks) derived from a memory budget.
///
/// Sizes the interior of one wave so its resident genotypes fit within
/// `budget_bytes`, then clamps to `[1, min(n_blocks, MAX_WAVE_BLOCKS)]`. Pure
/// and RAM-independent: the budget is injected so the resolver is
/// deterministic under test. Replaces the former fixed `MAX_WAVE_BLOCKS` auto
/// cap, which was sample-count-unaware and OOMed on large-sample datasets.
pub(super) fn auto_wave_blocks(
    n_blocks: usize,
    total_samples: u32,
    dense_on: bool,
    budget_bytes: u64,
) -> usize {
    let pvb = per_variant_bytes(total_samples, dense_on).max(1);
    let per_block_bytes = (super::plan::LD_BLOCK_VARIANTS as u64)
        .saturating_mul(pvb)
        .max(1);
    let auto = (budget_bytes / per_block_bytes) as usize;
    auto.min(MAX_WAVE_BLOCKS).clamp(1, n_blocks.max(1))
}

/// Opt-in progress reporter for the window LD scan.
///
/// Work is measured in **estimated kernel comparisons**: one work unit is one
/// forward neighbor the scan visits inside *both* the count window
/// (`--window-variants`) and the base-pair window (`--window-kb`). The
/// denominator is the per-chromosome bp-window-aware estimate (see
/// [`chrom_bp_window_comparisons`]) summed over the scanned chromosomes,
/// computed from the block plan's per-row-group position spans and variant
/// counts. Modeling forward neighbors at the local variant density inside the
/// bp window — rather than the count-window triangle — is what keeps the
/// denominator on the same scale as the work the scan actually performs.
///
/// The earlier design used the exact count-window triangle
/// ([`chrom_window_comparisons`]) as the denominator. In kb-mode (a huge
/// `--window-variants` with a modest `--window-kb`, the common configuration)
/// that triangle collapses to the full all-pairs ceiling `n*(n-1)/2`, one to
/// two orders of magnitude above the bp-window-bounded work; combined with a
/// credit that summed count-window neighbors *within each wave's resident
/// buffer only*, the bar stalled at roughly `1/num_waves` and then jumped to
/// done. Crediting actual in-window pairs against the bp-window-aware
/// denominator fixes both halves.
///
/// The all-by-all scan credits the in-window pairs each scan-chunk visits, so
/// credit and denominator share the same unit. Index-variant mode scans only
/// pairs touching an index variant and cannot credit real comparisons per
/// chunk, so each wave credits its proportional slice of the chromosome's
/// bp-window estimate (interior variants / chromosome variants); this also
/// side-steps the `usize::MAX` count window used in region mode, since the
/// slice is derived from the finite configured windows.
///
/// The all-by-all scan credits each `SCAN_CHUNK` stripe as it completes, so
/// even a single large chromosome that fits in one wave reports smooth
/// incremental progress; index-variant mode credits per wave (most waves hold
/// no index variant and skip the scan entirely, so a per-wave credit is what
/// keeps the bar advancing there). Because the denominator is an estimate, the
/// credited total may fall slightly short of or overshoot it; `percent` clamps
/// to 100 and the linear ETA drops to `None` at completion, so neither is a
/// problem in practice.
///
/// The shared [`ProgressReporter`] supplies the throttled `LD progress:`
/// line, the atomic tally and the linear ETA.
pub(super) type LdProgress = ProgressReporter;

/// Build the window LD scan reporter for `total` estimated kernel comparisons.
pub(super) fn ld_progress(total: u64, enabled: bool, interval_secs: u64) -> LdProgress {
    ProgressReporter::new("LD", "work units", total, enabled, interval_secs)
}

/// Exact count of forward-window pair comparisons for one chromosome, given
/// `n_variants` position-ordered variants and a count-window cap `w`.
///
/// Each anchor `i` is compared to the next up to `w` variants. Summed over all
/// anchors this is the count-window triangle:
/// - `n <= w`: every pair is in-window, so `n*(n-1)/2` (the full upper
///   triangle). This is what makes the estimate self-correct in "kb-mode": a
///   very large `w` collapses to the true all-pairs ceiling rather than the
///   nonsensical `n*w`.
/// - `n >  w`: the first `n-w` anchors each see a full `w` neighbors
///   (`w*(n-w)`) and the trailing `w` anchors taper (`w*(w-1)/2`).
///
/// This is an upper bound on *kernel* comparisons because the base-pair window
/// and the r² bound skip prune candidates below it, but it is exact with
/// respect to the count window and independent of how large `w` is set.
fn chrom_window_comparisons(n_variants: u64, w: u64) -> u64 {
    if n_variants < 2 || w == 0 {
        return 0;
    }
    if n_variants <= w {
        // Full upper triangle: n*(n-1)/2 (the product is always even).
        n_variants * (n_variants - 1) / 2
    } else {
        // w*(n-w) full-width rows plus the tapering tail w*(w-1)/2.
        w * (n_variants - w) + w * (w - 1) / 2
    }
}

/// One physical row group's contribution to a chromosome's variant-density
/// profile: its variant count and the base-pair span those variants occupy.
///
/// Deliberately keyed on the *physical* row group rather than the block-plan
/// segment. The LD block planner splits a large row group into fixed-size
/// segments (`LD_BLOCK_VARIANTS`), and every segment inherits the whole row
/// group's `[min_position, max_position]` while owning only a slice of the
/// count. Estimating density per segment therefore charges a fraction of the
/// count against the *full* span and understates local density by the split
/// factor (≈3× on dense imputed row groups). Merging segments back to the
/// physical row group before estimating restores the true `count / span`
/// density and makes the estimate segmentation-invariant.
#[derive(Debug, Clone, Copy, Default)]
struct RowGroupDensity {
    /// Variants in this row group.
    count: u64,
    /// Base-pair span (`max_position - min_position`) the variants occupy.
    span_bp: u64,
}

/// A chromosome's density profile: total variants and per-row-group densities,
/// anchored on the total variant count and the physical position spans.
#[derive(Debug, Clone, Default)]
pub(super) struct ChromDensity {
    /// Total variants on the chromosome (the hard anchor for every cap).
    n_total: u64,
    /// One entry per physical row group.
    row_groups: Vec<RowGroupDensity>,
}

impl ChromDensity {
    /// Aggregate a chromosome's block-plan row-group segments into physical
    /// row groups keyed by `(file_path, row_group_index)`. Each physical row
    /// group's `count` is its estimated variant count and its span is the
    /// footer `[min_position, max_position]`, so density is
    /// `count / span` regardless of how the planner segmented it.
    pub(super) fn from_blocks(blocks: &[&BlockMetadata]) -> Self {
        // Insertion-ordered dedup so the profile is deterministic.
        let mut order: Vec<(String, usize)> = Vec::new();
        let mut seen: HashMap<(String, usize), RowGroupDensity> = HashMap::new();
        for block in blocks {
            for rg in &block.row_groups {
                let key = (rg.metadata.file_path.clone(), rg.metadata.row_group_index);
                if !seen.contains_key(&key) {
                    order.push(key.clone());
                    seen.insert(
                        key,
                        RowGroupDensity {
                            count: rg.metadata.estimated_variant_count as u64,
                            span_bp: (rg.metadata.max_position as u64)
                                .saturating_sub(rg.metadata.min_position as u64),
                        },
                    );
                }
            }
        }
        let row_groups: Vec<RowGroupDensity> =
            order.into_iter().filter_map(|k| seen.remove(&k)).collect();
        let n_total = row_groups.iter().map(|rg| rg.count).sum();
        Self {
            n_total,
            row_groups,
        }
    }
}

/// Estimated forward-window pair comparisons for one chromosome under a
/// base-pair window `window_bp`, anchored on the chromosome's total variant
/// count and its per-row-group position spans.
///
/// The count-window triangle ([`chrom_window_comparisons`]) is the right
/// denominator only when the base-pair window is inert (a genuinely small
/// `--window-variants`). In "kb-mode" — the common configuration where
/// `--window-variants` is set to a huge value so that `--window-kb` governs the
/// neighborhood — the count-window triangle collapses to the full all-pairs
/// ceiling `n*(n-1)/2`, which over-estimates the real kernel work by one to two
/// orders of magnitude (the bp window prunes the vast majority of the triangle
/// before the kernel runs). That mismatch is what made the progress bar stall
/// at a small fraction and jump to done.
///
/// The estimate models each variant as having, on average, the number of
/// forward neighbors that fall inside `window_bp` at the *local* variant
/// density. For a physical row group of `c` variants spanning `s` base pairs
/// the local density is `c / s`, the expected forward neighbors per anchor is
/// `min(density * window_bp, window_variants, n_total - 1)`, and the group
/// contributes `c * expected_forward`. Summed over row groups this is exactly
/// `n_total * (variant-weighted mean local density) * window_bp` — anchored on
/// the total variant count, with the per-row-group densities supplying the
/// clumping correction that a single chromosome-wide density misses (real
/// variant density is ~2× its global average inside dense regions, so a flat
/// `n * (n/L) * W` under-counts by ~2×). Validated on a biobank-scale imputed
/// chromosome fixture: this lands at ≈0.9× the true forward-pair count, versus ≈0.47× for
/// a flat global-density model and ≈34× for the old all-pairs triangle.
///
/// The estimate is capped by the exact count-window triangle so it can never
/// exceed the hard neighbor ceiling, and it shares the *actual comparison* unit
/// that the scan credits, so percent tracks real work and the linear ETA is
/// meaningful.
///
/// A row group with a zero-width span (all variants at one position, or a
/// single-variant group) falls back to the count-window neighbor cap for that
/// group so density degeneracy never zeroes the estimate.
pub(super) fn chrom_bp_window_comparisons(
    density: &ChromDensity,
    window_bp: u64,
    window_variants: u64,
) -> u64 {
    if window_variants == 0 {
        return 0;
    }
    let n_total = density.n_total;
    let count_triangle = chrom_window_comparisons(n_total, window_variants);
    if window_bp == 0 {
        // No base-pair window active: fall back to the count-window triangle.
        return count_triangle;
    }
    // Per-anchor forward neighbors is bounded by the count window and, hard,
    // by how many variants exist ahead on the chromosome.
    let anchor_cap = window_variants.min(n_total.saturating_sub(1));
    let mut est: u64 = 0;
    for rg in &density.row_groups {
        if rg.count == 0 {
            continue;
        }
        // Expected forward neighbors within the bp window at this group's local
        // density. A degenerate (zero-width) span cannot inform a density, so it
        // credits the count-window neighbor cap instead of vanishing.
        let per_anchor = if rg.span_bp == 0 {
            anchor_cap
        } else {
            // density (var/bp) * window_bp = count * window_bp / span.
            let neighbors = (rg.count as u128 * window_bp as u128 / rg.span_bp as u128) as u64;
            neighbors.min(anchor_cap)
        };
        est = est.saturating_add(rg.count.saturating_mul(per_anchor));
    }
    // The bp estimate is a forward-neighbor sum (each unordered pair counted
    // once from its left anchor), so it is already on the pair scale; no halving
    // is needed. Capped by the exact count-window triangle.
    est.min(count_triangle)
}

#[cfg(test)]
mod auto_wave_tests {
    use super::*;
    use crate::parquet_ld::plan::LD_BLOCK_VARIANTS;

    // A generous budget so the small-sample / small-n_blocks clamps dominate.
    const BIG_BUDGET: u64 = 64 * 1024 * 1024 * 1024;

    /// For a fixed budget, the auto wave shrinks as the sample count grows:
    /// more samples means more plane words per variant, so fewer blocks fit.
    #[test]
    fn shrinks_monotonically_with_sample_count() {
        // Enough blocks that the byte budget, not `n_blocks`, is the binding
        // constraint across the whole range.
        let n_blocks = 10_000;
        // Modest budget so even small sample counts are budget-bound below the
        // MAX_WAVE_BLOCKS ceiling.
        let budget = 1024 * 1024 * 1024; // 1 GiB
        let samples = [50_000u32, 100_000, 200_000, 450_000, 900_000];
        let mut prev = usize::MAX;
        for &n in &samples {
            let w = auto_wave_blocks(n_blocks, n, true, budget);
            assert!(
                w <= prev,
                "wave should not grow as samples increase: n={n} -> {w}, prev {prev}"
            );
            assert!(w >= 1, "wave must be at least 1");
            prev = w;
        }
    }

    /// A high-sample run that would blow past the budget at the 64-block
    /// ceiling resolves to a strictly smaller wave; a low-sample run stays
    /// clamped to the historical ceiling (behavior-preserving there).
    #[test]
    fn high_sample_downsizes_below_ceiling_low_sample_hits_ceiling() {
        let n_blocks = 10_000;
        // 8 GiB fallback-scale budget: at 452k samples one 64-block wave of
        // packed planes is ~41 GiB, far over budget, so it must downsize.
        let budget = 8 * 1024 * 1024 * 1024;
        let high = auto_wave_blocks(n_blocks, 450_000, true, budget);
        assert!(
            high < MAX_WAVE_BLOCKS,
            "high-sample wave should be below the ceiling, got {high}"
        );

        // A tiny sample count fits the ceiling comfortably within the same
        // budget, so it clamps to MAX_WAVE_BLOCKS.
        let low = auto_wave_blocks(n_blocks, 1_000, true, budget);
        assert_eq!(
            low, MAX_WAVE_BLOCKS,
            "low-sample wave should hit the ceiling"
        );
    }

    /// The auto value never exceeds `n_blocks` and never drops below 1, even
    /// under a starvation budget or a single-block chromosome.
    #[test]
    fn clamped_to_block_count_and_at_least_one() {
        // Starvation budget: still at least one block.
        assert_eq!(auto_wave_blocks(1_000, 450_000, true, 1), 1);
        // n_blocks below the budget-derived value clamps to n_blocks.
        assert_eq!(auto_wave_blocks(3, 1_000, true, BIG_BUDGET), 3);
        // Zero-block chromosome degrades to 1 (callers guard n_blocks == 0
        // separately, but the resolver must not return 0).
        assert_eq!(auto_wave_blocks(0, 1_000, true, BIG_BUDGET), 1);
    }

    /// With the dense fast path off no planes are built, so a variant is
    /// cheaper and more blocks fit under the same budget.
    #[test]
    fn dense_off_allows_a_larger_or_equal_wave() {
        let n_blocks = 10_000;
        let samples = 450_000;
        // Size the budget from the dense per-block cost so dense resolves to a
        // few blocks and the 3x-cheaper sparse variant resolves strictly
        // larger (both well under MAX_WAVE_BLOCKS and n_blocks).
        let dense_per_block = (LD_BLOCK_VARIANTS as u64) * per_variant_bytes(samples, true);
        let budget = dense_per_block * 4;
        let dense = auto_wave_blocks(n_blocks, samples, true, budget);
        let sparse = auto_wave_blocks(n_blocks, samples, false, budget);
        assert_eq!(dense, 4, "dense wave should be budget-bound at 4 blocks");
        assert!(
            sparse > dense,
            "planes triple the cost, so sparse should be strictly larger: dense={dense}, sparse={sparse}"
        );
    }

    /// `per_variant_bytes` tracks the packed-planes model: three planes of
    /// `ceil(N/64)` u64 words, times the slack factor, when dense is on.
    #[test]
    fn per_variant_bytes_matches_plane_model() {
        let n = 450_000u32;
        let plane_words = (n as u64).div_ceil(64);
        let base = 3 * plane_words * 8;
        let expected = ((base as f64) * PER_VARIANT_SLACK).ceil() as u64;
        assert_eq!(per_variant_bytes(n, true), expected);
        // Dense off is a single plane, so strictly cheaper.
        assert!(per_variant_bytes(n, false) < per_variant_bytes(n, true));
    }
}

#[cfg(test)]
mod progress_tests {
    use super::*;

    #[test]
    fn chrom_window_comparisons_full_triangle_when_window_exceeds_variants() {
        // n <= w collapses to the full upper triangle n*(n-1)/2, independent of
        // how large the count window is set (the kb-mode self-correction).
        assert_eq!(chrom_window_comparisons(5, 100), 10); // 5*4/2
        assert_eq!(chrom_window_comparisons(5, u32::MAX as u64), 10);
        assert_eq!(chrom_window_comparisons(1000, 1000), 1000 * 999 / 2);
    }

    #[test]
    fn chrom_window_comparisons_capped_when_variants_exceed_window() {
        // n > w: (n-w) full-width rows of w, plus the tapering tail w*(w-1)/2.
        // n=10, w=3 -> 3*(10-3) + 3*2/2 = 21 + 3 = 24.
        assert_eq!(chrom_window_comparisons(10, 3), 24);
        // Large n with modest w scales ~ n*w, far below n*(n-1)/2.
        let n = 224_706u64;
        let w = 1_000u64;
        assert_eq!(
            chrom_window_comparisons(n, w),
            w * (n - w) + w * (w - 1) / 2
        );
    }

    #[test]
    fn chrom_window_comparisons_degenerate_inputs_are_zero() {
        assert_eq!(chrom_window_comparisons(0, 100), 0);
        assert_eq!(chrom_window_comparisons(1, 100), 0);
        assert_eq!(chrom_window_comparisons(1000, 0), 0);
    }

    /// Build a `ChromDensity` from `(span_bp, count)` row-group tuples for
    /// tests, deriving `n_total` from the counts.
    fn density(row_groups: &[(u64, u64)]) -> ChromDensity {
        let rgs: Vec<RowGroupDensity> = row_groups
            .iter()
            .map(|&(span_bp, count)| RowGroupDensity { count, span_bp })
            .collect();
        ChromDensity {
            n_total: rgs.iter().map(|rg| rg.count).sum(),
            row_groups: rgs,
        }
    }

    #[test]
    fn bp_window_estimate_is_far_below_all_pairs_triangle_in_kb_mode() {
        // kb-mode: a huge count window with a modest bp window. The count-window
        // triangle would be the full all-pairs ceiling; the bp-window-aware
        // estimate must be far smaller and track the density-bounded work.
        let n = 451_456u64;
        let span = 24_000_000u64; // ~24 Mb chromosome span
        let window_bp = 250_000u64; // --window-kb 250
        let window_variants = 10_000_000u64; // effectively unbounded count window
        let d = density(&[(span, n)]);

        let triangle = chrom_window_comparisons(n, window_variants);
        let bp_est = chrom_bp_window_comparisons(&d, window_bp, window_variants);

        assert_eq!(triangle, n * (n - 1) / 2);
        // Density n/span * window_bp forward neighbors per anchor, times n anchors.
        let density_per_anchor = n * window_bp / span;
        assert_eq!(bp_est, n * density_per_anchor);
        // Orders of magnitude below the all-pairs triangle (observed ~48x here).
        assert!(
            bp_est * 10 < triangle,
            "bp est {bp_est} vs triangle {triangle}"
        );
    }

    #[test]
    fn bp_window_estimate_capped_by_count_triangle() {
        // A tiny chromosome where every pair is inside the bp window: the
        // density model would over-credit, so the count-window triangle caps it.
        let n = 5u64;
        let d = density(&[(100, n)]); // 100 bp span, all within window
        let window_bp = 1_000_000u64;
        let window_variants = 1_000u64;
        let est = chrom_bp_window_comparisons(&d, window_bp, window_variants);
        assert_eq!(est, chrom_window_comparisons(n, window_variants)); // 5*4/2 = 10
        assert_eq!(est, 10);
    }

    #[test]
    fn bp_window_estimate_zero_bp_falls_back_to_count_triangle() {
        // window_bp == 0 disables the base-pair window: the estimate must equal
        // the count-window triangle so pure count-window runs are unaffected.
        let n = 10u64;
        let d = density(&[(1_000, n)]);
        assert_eq!(
            chrom_bp_window_comparisons(&d, 0, 3),
            chrom_window_comparisons(n, 3)
        );
    }

    #[test]
    fn bp_window_estimate_local_density_sums_across_row_groups() {
        // Two row groups with different densities: the dense group contributes
        // more forward neighbors per anchor. The estimate is the per-group sum,
        // capped by the whole-chromosome count triangle.
        let dense = (1_000u64, 1_000u64); // 1000 vars over 1000 bp => 1 var/bp
        let sparse = (100_000u64, 1_000u64); // 1000 vars over 100000 bp => 0.01 var/bp
        let window_bp = 100u64;
        let window_variants = 1_000_000u64;
        let d = density(&[dense, sparse]);
        let n_total = 2_000u64;

        // dense: density 1/bp * 100 = 100 neighbors/anchor (capped by n_total-1).
        let dense_per = (1_000u64 * window_bp / 1_000).min(n_total - 1);
        // sparse: density 0.01/bp * 100 = 1 neighbor/anchor.
        let sparse_per = (1_000u64 * window_bp / 100_000).min(n_total - 1);
        let expected = (1_000 * dense_per + 1_000 * sparse_per)
            .min(chrom_window_comparisons(n_total, window_variants));
        assert_eq!(
            chrom_bp_window_comparisons(&d, window_bp, window_variants),
            expected
        );
    }

    #[test]
    fn bp_window_estimate_zero_width_group_uses_count_cap() {
        // A zero-width span (single position) cannot inform a density, so it
        // credits the count-window neighbor cap rather than vanishing.
        let n = 100u64;
        let d = density(&[(0, n)]);
        let window_bp = 1_000u64;
        let window_variants = 4u64;
        let est = chrom_bp_window_comparisons(&d, window_bp, window_variants);
        // per_anchor = min(window_variants, n-1) = 4; total = n * 4, capped by
        // the count triangle which for n>w is w*(n-w)+w*(w-1)/2.
        let cap = chrom_window_comparisons(n, window_variants);
        assert_eq!(est, (n * window_variants).min(cap));
    }

    #[test]
    fn bp_window_estimate_is_segmentation_invariant() {
        // The whole point of aggregating to physical row groups: the estimate
        // must depend only on each row group's true (count, span) density, not
        // on how the block planner splits it. Splitting a 9000-variant / 900 kb
        // row group into three 3000-variant segments that each inherit the FULL
        // 900 kb span charges 1/3 of the count against the
        // full span and understates density ~3×. Building `ChromDensity` at the
        // physical row-group resolution eliminates that.
        let window_bp = 250_000u64;
        let window_variants = 10_000_000u64;

        // One physical row group: 9000 variants over 900 kb (0.01 var/bp).
        let whole = density(&[(900_000, 9_000)]);
        let whole_est = chrom_bp_window_comparisons(&whole, window_bp, window_variants);

        // The BUGGY per-segment view: three segments each with the full 900 kb
        // span but only 3000 variants. This is what naively iterating block
        // segments produced, and it must come out ~3× smaller.
        let buggy_segments = density(&[(900_000, 3_000), (900_000, 3_000), (900_000, 3_000)]);
        let buggy_est = chrom_bp_window_comparisons(&buggy_segments, window_bp, window_variants);

        // Correct estimate: 9000 anchors * (0.01 var/bp * 250 kb = 2500) = 22.5M.
        assert_eq!(whole_est, 9_000 * (9_000 * window_bp / 900_000));
        // The buggy per-segment density is ~3× too small; the physical-row-group
        // aggregation (what `ChromDensity::from_blocks` builds) avoids it.
        assert!(
            whole_est >= buggy_est * 2,
            "physical-rg estimate {whole_est} should be ~3x the per-segment {buggy_est}"
        );
    }

    #[test]
    fn bp_window_estimate_anchored_on_total_and_span() {
        // Anchored identity: for a single uniform row group the estimate is
        // exactly n * (n / L * W) = n^2 * W / L, i.e. it is fully determined by
        // total variant count n, span L, and window W (the quantities the user
        // pointed out are always knowable). Clumping only enters through the
        // per-row-group densities when there is more than one group.
        let n = 200_000u64;
        let l = 40_000_000u64; // 40 Mb
        let w = 250_000u64;
        let d = density(&[(l, n)]);
        let est = chrom_bp_window_comparisons(&d, w, 10_000_000);
        assert_eq!(est, n * (n * w / l));
    }
}
