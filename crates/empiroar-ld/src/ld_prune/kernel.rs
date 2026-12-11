//! Per-variant and per-pair math primitives shared by every prune strategy.
//!
//! Centralising the kernel here is the single change point for future
//! per-pair optimisations (aggregate caching, missing-free fast path,
//! division-free threshold test) without touching strategy code. The current
//! implementation is a thin wrapper over [`calculate_ld_metrics`]
//! ([`empiroar_core::roaring_bit_counts`]).

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::roaring_bit_counts::calculate_r2_cached;
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_identity::variant_qc_thresholds::GenotypeClassCounts;

use super::model::{PreparedVariant, VariantAggregates};
use super::polytope_bound::{bound_pair_with_missing_calls, BoundOutcome, BoundTally};

/// Croaring stores `hets` as a dense bitset container once `het_ct` reaches
/// this boundary (4096). Distinct in meaning from
/// [`crate::packed_dense::DENSE_PACK_THRESHOLD`], which gates packing on
/// `het_ct + alt_ct`; the assert below pins the two to the same value so a
/// change to one cannot silently desynchronise the pair.
pub(crate) const DENSE_HET_THRESHOLD: u64 = 4096;

const _: () = assert!(DENSE_HET_THRESHOLD == crate::packed_dense::DENSE_PACK_THRESHOLD);

/// Result of evaluating per-sample-set variant QC on a reindexed genotype.
///
/// On pass, carries the MAF **and** the per-variant cardinalities the QC
/// pass already had to compute (`|hets|`, `|alt_homs|`, `|missings|`) so the
/// LD kernel never has to recompute them per pair. See
/// [`VariantAggregates`] and [`calculate_r2_cached`].
pub(super) enum QcDecision {
    Pass { maf: f64, aggs: VariantAggregates },
    Fail,
}

/// True when this variant's carrier set is dense (clears
/// [`crate::packed_dense::DENSE_PACK_THRESHOLD`]) — the gate that decides
/// whether genotype cross-counts want a packed-plane kernel vs croaring.
#[inline]
fn carrier_dense(pv: &PreparedVariant) -> bool {
    pv.aggs.het_ct + pv.aggs.alt_ct >= crate::packed_dense::DENSE_PACK_THRESHOLD
}

/// True when **neither** carrier set is dense (both sparse) — the gate for
/// the bitset-missing path, whose marginal loops are only cheap when both
/// carrier sets are small.
#[inline]
fn neither_carriers_dense(a: &PreparedVariant, b: &PreparedVariant) -> bool {
    !carrier_dense(a) && !carrier_dense(b)
}

/// True when a has-missing pair with both sides packed should take the
/// fused 9-term kernel rather than croaring: the combined missing count
/// clears [`crate::packed_dense::MISS_FUSED_THRESHOLD`], or both carrier
/// sets are dense. Croaring's four genotype cross-counts on two dense
/// carrier sets cost 5-30x a plane pass at any missing count
/// (`ld_missing_kernel_bench`), so the missing-count threshold only
/// governs pairs with a sparse side.
#[inline]
fn fused_missing_applies(a: &PreparedVariant, b: &PreparedVariant) -> bool {
    crate::packed_dense::use_fused_missing(a.aggs.miss_ct, b.aggs.miss_ct)
        || (carrier_dense(a) && carrier_dense(b))
}

/// True when this pair takes the bitset-missing kernel
/// ([`crate::packed_dense::calculate_r2_bitset_missing`]): a has-missing
/// pair where **both** carrier sets are sparse and both sides carry a
/// dense missings bitset AND cached carrier indices. Populates
/// `bitset_missing_pairs`. Checked first by [`pair_r2_with_planes`], so it
/// is mutually exclusive with the fused path below.
#[inline]
pub(crate) fn pair_uses_bitset_missing(a: &PreparedVariant, b: &PreparedVariant) -> bool {
    (a.aggs.miss_ct != 0 || b.aggs.miss_ct != 0)
        && neither_carriers_dense(a, b)
        && a.miss_bitset.is_some()
        && b.miss_bitset.is_some()
        && a.carrier_idx.is_some()
        && b.carrier_idx.is_some()
}

/// True when this pair takes a packed-plane kernel inside
/// [`pair_r2_with_planes`] (the no-missing 4-term packed kernel, or the
/// fused 9-term has-missing kernel). The no-missing case requires both
/// carriers dense; the has-missing (fused) case requires both planes,
/// [`fused_missing_applies`], and that the pair did NOT take the
/// bitset-missing path. Populates `dense_packed_pairs`.
#[inline]
pub(crate) fn pair_uses_dense_fast_path(a: &PreparedVariant, b: &PreparedVariant) -> bool {
    if a.planes.is_none() || b.planes.is_none() {
        return false;
    }
    let (m1, m2) = (a.aggs.miss_ct, b.aggs.miss_ct);
    if m1 != 0 || m2 != 0 {
        fused_missing_applies(a, b) && !pair_uses_bitset_missing(a, b)
    } else {
        carrier_dense(a) && carrier_dense(b)
    }
}

/// True when this pair takes the fused 9-term has-missing kernel (both
/// planes, at least one side missing, [`fused_missing_applies`], and NOT
/// routed to the bitset-missing path). Implies
/// [`pair_uses_dense_fast_path`]. Populates `dense_packed_missing_pairs`.
#[inline]
pub(crate) fn pair_uses_dense_fast_path_missing(a: &PreparedVariant, b: &PreparedVariant) -> bool {
    if a.planes.is_none() || b.planes.is_none() {
        return false;
    }
    (a.aggs.miss_ct != 0 || b.aggs.miss_ct != 0)
        && fused_missing_applies(a, b)
        && !pair_uses_bitset_missing(a, b)
}

/// Pair r² dispatcher for the LD-prune scan. Routes each pair to the
/// cheapest kernel that is bit-for-bit identical to the canonical
/// croaring [`calculate_r2_cached`]:
///
/// - has-missing, both carriers sparse, both sides bitset-backed
///   -> bitset-missing kernel (croaring genotype + croaring bitset `m12`);
/// - has-missing, both packed, and either both carriers dense (any missing
///   count) or combined missing `>= MISS_FUSED_THRESHOLD`
///   -> fused 9-term packed kernel ([`fused_missing_applies`]);
/// - no-missing, both carriers dense, both packed -> packed 4-term kernel;
/// - everything else -> canonical croaring [`calculate_r2_cached`].
///
/// Bit-equality with [`calculate_r2_cached`] is asserted in
/// [`crate::packed_dense::tests`] (kernel layer) and reasserted at the
/// engine layer in [`super::tests`]. The routing predicates above mirror
/// this dispatch exactly so the per-pair stat counters stay accurate.
#[inline]
pub(crate) fn pair_r2_with_planes(
    a: &PreparedVariant,
    b: &PreparedVariant,
    total_samples: u32,
) -> f64 {
    let (h1, a1, m1) = (a.aggs.het_ct, a.aggs.alt_ct, a.aggs.miss_ct);
    let (h2, a2, m2) = (b.aggs.het_ct, b.aggs.alt_ct, b.aggs.miss_ct);

    if m1 != 0 || m2 != 0 {
        // Both carriers sparse + both bitset/index-backed: the
        // bitset-missing path keeps genotype/marginal terms cheap and
        // lets croaring's bitset intersection handle the expensive `m12`.
        if neither_carriers_dense(a, b) {
            if let (Some(mb1), Some(ci1), Some(mb2), Some(ci2)) = (
                a.miss_bitset.as_deref(),
                a.carrier_idx.as_deref(),
                b.miss_bitset.as_deref(),
                b.carrier_idx.as_deref(),
            ) {
                return crate::packed_dense::calculate_r2_bitset_missing(
                    &a.genotype,
                    h1,
                    a1,
                    m1,
                    mb1,
                    ci1,
                    &b.genotype,
                    h2,
                    a2,
                    m2,
                    mb2,
                    ci2,
                    total_samples,
                );
            }
        }
        // At least one dense carrier (or sparse pair without caches):
        // prefer the fused 9-term kernel when both sides are packed and
        // `fused_missing_applies`; otherwise the canonical croaring
        // has-missing path.
        if let (Some(p1), Some(p2)) = (a.planes.as_deref(), b.planes.as_deref()) {
            if fused_missing_applies(a, b) {
                return crate::packed_dense::calculate_r2_dense_missing(
                    p1,
                    h1,
                    a1,
                    m1,
                    p2,
                    h2,
                    a2,
                    m2,
                    total_samples,
                );
            }
        }
        return calculate_r2_cached(
            &a.genotype,
            h1,
            a1,
            m1,
            &b.genotype,
            h2,
            a2,
            m2,
            total_samples,
        );
    }

    // No missing on either side.
    if carrier_dense(a) && carrier_dense(b) {
        if let (Some(p1), Some(p2)) = (a.planes.as_deref(), b.planes.as_deref()) {
            return crate::packed_dense::calculate_r2_dense(p1, h1, a1, p2, h2, a2, total_samples);
        }
    }
    calculate_r2_cached(
        &a.genotype,
        h1,
        a1,
        0,
        &b.genotype,
        h2,
        a2,
        0,
        total_samples,
    )
}

/// `(r², D')` dispatcher for the LD-pairs reporter. Same packed/croaring
/// routing as [`pair_r2_with_planes`], but returns both metrics.
#[inline]
pub(crate) fn pair_ld_metrics_with_planes(
    a: &PreparedVariant,
    b: &PreparedVariant,
    total_samples: u32,
) -> (f64, f64) {
    use empiroar_core::roaring_bit_counts::calculate_ld_metrics;

    let (h1, a1, m1) = (a.aggs.het_ct, a.aggs.alt_ct, a.aggs.miss_ct);
    let (h2, a2, m2) = (b.aggs.het_ct, b.aggs.alt_ct, b.aggs.miss_ct);

    if let (Some(p1), Some(p2)) = (a.planes.as_deref(), b.planes.as_deref()) {
        if m1 != 0 || m2 != 0 {
            if fused_missing_applies(a, b) {
                return crate::packed_dense::calculate_ld_metrics_dense_missing(
                    p1,
                    h1,
                    a1,
                    m1,
                    p2,
                    h2,
                    a2,
                    m2,
                    total_samples,
                );
            }
        } else if carrier_dense(a) && carrier_dense(b) {
            return crate::packed_dense::calculate_ld_metrics_dense(
                p1,
                h1,
                a1,
                p2,
                h2,
                a2,
                total_samples,
            );
        }
    }
    calculate_ld_metrics(&a.genotype, &b.genotype, total_samples)
}

/// Signed `(r², D', sign)` dispatcher for the LD-pairs reporter's extended
/// (`extended_metrics`) mode. Same packed/croaring routing as
/// [`pair_ld_metrics_with_planes`]; the `(r², D')` pair is bit-identical to it,
/// and `sign` is the composite-LD direction
/// ([`empiroar_core::roaring_bit_counts::LdSign`]).
#[inline]
pub(crate) fn pair_ld_metrics_signed_with_planes(
    a: &PreparedVariant,
    b: &PreparedVariant,
    total_samples: u32,
) -> (f64, f64, empiroar_core::roaring_bit_counts::LdSign) {
    use empiroar_core::roaring_bit_counts::calculate_ld_metrics_signed;

    let (h1, a1, m1) = (a.aggs.het_ct, a.aggs.alt_ct, a.aggs.miss_ct);
    let (h2, a2, m2) = (b.aggs.het_ct, b.aggs.alt_ct, b.aggs.miss_ct);

    if let (Some(p1), Some(p2)) = (a.planes.as_deref(), b.planes.as_deref()) {
        if m1 != 0 || m2 != 0 {
            if fused_missing_applies(a, b) {
                return crate::packed_dense::calculate_ld_metrics_signed_dense_missing(
                    p1,
                    h1,
                    a1,
                    m1,
                    p2,
                    h2,
                    a2,
                    m2,
                    total_samples,
                );
            }
        } else if carrier_dense(a) && carrier_dense(b) {
            return crate::packed_dense::calculate_ld_metrics_signed_dense(
                p1,
                h1,
                a1,
                p2,
                h2,
                a2,
                total_samples,
            );
        }
    }
    calculate_ld_metrics_signed(&a.genotype, &b.genotype, total_samples)
}

/// ICLD pair r²: packed kernel whenever both sides have planes, ignoring
/// the 4096-carrier gate that windowed prune/report still use.
///
/// ICLD panels are common SNPs. Packed is O(N/64) words; at N=5k that is
/// cheaper than croaring array intersection even when carriers sit below
/// 4096. Falls back to [`pair_r2_with_planes`] when either side is unpacked
/// (`--dense-fast-path off`).
#[inline]
pub(crate) fn pair_r2_icld(a: &PreparedVariant, b: &PreparedVariant, total_samples: u32) -> f64 {
    if let (Some(p1), Some(p2)) = (a.planes.as_deref(), b.planes.as_deref()) {
        let (h1, a1, m1) = (a.aggs.het_ct, a.aggs.alt_ct, a.aggs.miss_ct);
        let (h2, a2, m2) = (b.aggs.het_ct, b.aggs.alt_ct, b.aggs.miss_ct);
        if m1 == 0 && m2 == 0 {
            return crate::packed_dense::calculate_r2_dense(p1, h1, a1, p2, h2, a2, total_samples);
        }
        return crate::packed_dense::calculate_r2_dense_missing(
            p1,
            h1,
            a1,
            m1,
            p2,
            h2,
            a2,
            m2,
            total_samples,
        );
    }
    pair_r2_with_planes(a, b, total_samples)
}

/// ICLD `(r², D')`: packed whenever both sides have planes. See [`pair_r2_icld`].
#[inline]
pub(crate) fn pair_ld_metrics_icld(
    a: &PreparedVariant,
    b: &PreparedVariant,
    total_samples: u32,
) -> (f64, f64) {
    use empiroar_core::roaring_bit_counts::calculate_ld_metrics;
    if let (Some(p1), Some(p2)) = (a.planes.as_deref(), b.planes.as_deref()) {
        let (h1, a1, m1) = (a.aggs.het_ct, a.aggs.alt_ct, a.aggs.miss_ct);
        let (h2, a2, m2) = (b.aggs.het_ct, b.aggs.alt_ct, b.aggs.miss_ct);
        if m1 == 0 && m2 == 0 {
            return crate::packed_dense::calculate_ld_metrics_dense(
                p1,
                h1,
                a1,
                p2,
                h2,
                a2,
                total_samples,
            );
        }
        return crate::packed_dense::calculate_ld_metrics_dense_missing(
            p1,
            h1,
            a1,
            m1,
            p2,
            h2,
            a2,
            m2,
            total_samples,
        );
    }
    calculate_ld_metrics(&a.genotype, &b.genotype, total_samples)
}

/// ICLD signed metrics: packed whenever both sides have planes. See [`pair_r2_icld`].
#[inline]
pub(crate) fn pair_ld_metrics_signed_icld(
    a: &PreparedVariant,
    b: &PreparedVariant,
    total_samples: u32,
) -> (f64, f64, empiroar_core::roaring_bit_counts::LdSign) {
    use empiroar_core::roaring_bit_counts::calculate_ld_metrics_signed;
    if let (Some(p1), Some(p2)) = (a.planes.as_deref(), b.planes.as_deref()) {
        let (h1, a1, m1) = (a.aggs.het_ct, a.aggs.alt_ct, a.aggs.miss_ct);
        let (h2, a2, m2) = (b.aggs.het_ct, b.aggs.alt_ct, b.aggs.miss_ct);
        if m1 == 0 && m2 == 0 {
            return crate::packed_dense::calculate_ld_metrics_signed_dense(
                p1,
                h1,
                a1,
                p2,
                h2,
                a2,
                total_samples,
            );
        }
        return crate::packed_dense::calculate_ld_metrics_signed_dense_missing(
            p1,
            h1,
            a1,
            m1,
            p2,
            h2,
            a2,
            m2,
            total_samples,
        );
    }
    calculate_ld_metrics_signed(&a.genotype, &b.genotype, total_samples)
}

/// Classify the kernel ICLD will actually run. Packed if both sides have
/// planes; otherwise the windowed [`classify_pair`] routing.
#[inline]
pub(crate) fn classify_pair_icld(a: &PreparedVariant, b: &PreparedVariant) -> PairKernel {
    if a.planes.is_some() && b.planes.is_some() {
        PairKernel::DensePacked {
            fused_missing: a.aggs.miss_ct != 0 || b.aggs.miss_ct != 0,
        }
    } else {
        classify_pair(a, b)
    }
}

/// Relative margin below the threshold a bound must clear before a pair is
/// skipped. The bound is sharp, so a pair can sit exactly on it; the margin
/// absorbs the rounding difference between the bound and the r² kernels and
/// keeps the skip safe for both `r2 >= t` (window report) and `r2 > t`
/// (prune/clump edges).
pub(super) const R2_BOUND_MARGIN: f64 = 1e-9;

/// True when no sample assignment consistent with the two variants'
/// genotype counts can reach `r2_threshold`, so exact r² can be skipped.
/// Shared by every LD engine (window report, ICLD, prune, clump).
///
/// The kernels compute the Pearson r² of hard-call genotypes coded
/// {0, 1, 2}, whose maximum depends on the full hom-ref / het / hom-alt
/// split, not on allele frequency alone. Over the Fréchet couplings of the
/// two marginals, `sum_xy = Σ_{i,j∈{1,2}} P(X≥i, Y≥j)` is maximised by the
/// comonotone coupling (every term at `min`) and minimised by the
/// countermonotone one (every term at `max(0, p + q - n)`), so
/// `max(cov_hi², cov_lo²) / (var_a · var_b)` is the sharp maximum.
///
/// Pairs where either variant has missing calls are never skipped: r² is
/// taken over jointly observed samples, which per-variant counts do not
/// describe. [`crate::ld_prune::R2BoundSkip::Fast`] bounds those from the
/// carrier counts ([`crate::packed_dense::r2_upper_bound_bitset_missing`])
/// when both carrier sets are sparse, and otherwise over every placement of
/// the missing calls in [`super::polytope_bound`].
#[inline]
pub(crate) fn r2_bound_skips_pair(
    a: &VariantAggregates,
    b: &VariantAggregates,
    total_samples: u32,
    r2_threshold: f64,
) -> bool {
    if a.miss_ct != 0 || b.miss_ct != 0 {
        return false;
    }
    let n = total_samples as u64;
    let (a1, a2) = (a.het_ct + a.alt_ct, a.alt_ct);
    let (b1, b2) = (b.het_ct + b.alt_ct, b.alt_ct);
    let sum_a = (a1 + a2) as f64;
    let sum_b = (b1 + b2) as f64;
    let nf = n as f64;
    let ss_a = nf * (a.het_ct + 4 * a.alt_ct) as f64 - sum_a * sum_a;
    let ss_b = nf * (b.het_ct + 4 * b.alt_ct) as f64 - sum_b * sum_b;
    if ss_a <= 0.0 || ss_b <= 0.0 {
        return false;
    }
    let comon = a1.min(b1) + a1.min(b2) + a2.min(b1) + a2.min(b2);
    let counter = (a1 + b1).saturating_sub(n)
        + (a1 + b2).saturating_sub(n)
        + (a2 + b1).saturating_sub(n)
        + (a2 + b2).saturating_sub(n);
    let cov_hi = nf * comon as f64 - sum_a * sum_b;
    let cov_lo = sum_a * sum_b - nf * counter as f64;
    let cov_max = cov_hi.max(cov_lo);
    let r2_max = (cov_max * cov_max) / (ss_a * ss_b);
    r2_max < r2_threshold * (1.0 - R2_BOUND_MARGIN)
}

impl crate::ld_prune::R2BoundSkip {
    /// How this mode settles the pair; skipped pairs never reach the r²
    /// kernel.
    #[inline]
    pub(crate) fn decide(
        self,
        a: &VariantAggregates,
        b: &VariantAggregates,
        total_samples: u32,
        r2_threshold: f64,
    ) -> BoundOutcome {
        use crate::ld_prune::R2BoundSkip;
        match self {
            R2BoundSkip::Off => BoundOutcome::Disabled,
            _ if a.miss_ct == 0 && b.miss_ct == 0 => {
                if r2_bound_skips_pair(a, b, total_samples, r2_threshold) {
                    BoundOutcome::SharpSkip
                } else {
                    BoundOutcome::SharpReachesThreshold
                }
            }
            R2BoundSkip::Exact => BoundOutcome::MissingCallsNotBounded,
            R2BoundSkip::Fast => bound_pair_with_missing_calls(a, b, total_samples, r2_threshold),
        }
    }

    /// [`Self::decide`] with the pair's genotypes at hand. Under `fast`, a
    /// pair with missing calls and two sparse carrier sets is bounded from
    /// its exact carrier counts over the jointly called samples instead: a
    /// count-only bound cannot exclude r² for two rare variants whose
    /// carriers could hide in each other's missing calls, and this one costs
    /// `O(carriers)`.
    #[inline]
    pub(crate) fn decide_pair(
        self,
        a: &PreparedVariant,
        b: &PreparedVariant,
        total_samples: u32,
        r2_threshold: f64,
    ) -> BoundOutcome {
        if self == crate::ld_prune::R2BoundSkip::Fast {
            if let Some(ub) = carrier_r2_upper_bound(a, b, total_samples) {
                return if ub < r2_threshold * (1.0 - R2_BOUND_MARGIN) {
                    BoundOutcome::CarrierSkip
                } else {
                    BoundOutcome::CarrierReachesThreshold
                };
            }
        }
        self.decide(&a.aggs, &b.aggs, total_samples, r2_threshold)
    }

    /// True when this mode skips the pair without running the r² kernel.
    #[inline]
    pub(crate) fn skips_pair(
        self,
        a: &PreparedVariant,
        b: &PreparedVariant,
        total_samples: u32,
        r2_threshold: f64,
    ) -> bool {
        self.decide_pair(a, b, total_samples, r2_threshold)
            .is_skip()
    }

    /// [`Self::skips_pair`], tallying how pairs with missing calls were
    /// settled into `counters`.
    #[inline]
    pub(crate) fn skips_pair_counted(
        self,
        a: &PreparedVariant,
        b: &PreparedVariant,
        total_samples: u32,
        r2_threshold: f64,
        counters: &mut PairCounters,
    ) -> bool {
        let outcome = self.decide_pair(a, b, total_samples, r2_threshold);
        counters.bound.record(outcome);
        outcome.is_skip()
    }
}

/// Carrier-count r² upper bound for a pair with missing calls where both
/// carrier sets are sparse: from the missing bitsets and carrier indices when
/// both sides have them, from croaring intersections otherwise. `None` for
/// every other pair.
#[inline]
fn carrier_r2_upper_bound(
    a: &PreparedVariant,
    b: &PreparedVariant,
    total_samples: u32,
) -> Option<f64> {
    let (h1, a1, m1) = (a.aggs.het_ct, a.aggs.alt_ct, a.aggs.miss_ct);
    let (h2, a2, m2) = (b.aggs.het_ct, b.aggs.alt_ct, b.aggs.miss_ct);
    if (m1 == 0 && m2 == 0) || !neither_carriers_dense(a, b) {
        return None;
    }
    if let (Some(mb1), Some(ci1), Some(mb2), Some(ci2)) = (
        a.miss_bitset.as_deref(),
        a.carrier_idx.as_deref(),
        b.miss_bitset.as_deref(),
        b.carrier_idx.as_deref(),
    ) {
        return crate::packed_dense::r2_upper_bound_bitset_missing(
            &a.genotype,
            h1,
            a1,
            m1,
            mb1,
            ci1,
            &b.genotype,
            h2,
            a2,
            m2,
            mb2,
            ci2,
            total_samples,
        );
    }
    crate::packed_dense::r2_upper_bound_sparse_missing(
        &a.genotype,
        h1,
        a1,
        m1,
        &b.genotype,
        h2,
        a2,
        m2,
        total_samples,
    )
}

/// Which bit-identical kernel a pair was routed to (diagnostic only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PairKernel {
    DensePacked { fused_missing: bool },
    Sparse { bitset_missing: bool },
}

/// Classify which kernel [`pair_r2_with_planes`] would dispatch to for this
/// pair. Mirrors the routing predicates used by the per-pair stat counters.
#[inline]
pub(crate) fn classify_pair(a: &PreparedVariant, b: &PreparedVariant) -> PairKernel {
    if pair_uses_dense_fast_path(a, b) {
        PairKernel::DensePacked {
            fused_missing: pair_uses_dense_fast_path_missing(a, b),
        }
    } else {
        PairKernel::Sparse {
            bitset_missing: pair_uses_bitset_missing(a, b),
        }
    }
}

/// Per-pair routing counters surfaced in chromosome summaries and benchmarks.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct PairCounters {
    pub comparisons: u64,
    pub dense_packed_pairs: u64,
    pub dense_packed_missing_pairs: u64,
    pub sparse_pairs: u64,
    pub bitset_missing_pairs: u64,
    /// How `fast` settled pairs with missing calls (skipped pairs included).
    pub bound: BoundTally,
}

impl PairCounters {
    #[inline]
    pub fn record(&mut self, kernel: PairKernel) {
        self.comparisons += 1;
        match kernel {
            PairKernel::DensePacked {
                fused_missing: true,
            } => {
                self.dense_packed_pairs += 1;
                self.dense_packed_missing_pairs += 1;
            }
            PairKernel::DensePacked {
                fused_missing: false,
            } => {
                self.dense_packed_pairs += 1;
            }
            PairKernel::Sparse {
                bitset_missing: true,
            } => {
                self.sparse_pairs += 1;
                self.bitset_missing_pairs += 1;
            }
            PairKernel::Sparse {
                bitset_missing: false,
            } => {
                self.sparse_pairs += 1;
            }
        }
    }

    #[inline]
    pub fn merge(&mut self, other: &PairCounters) {
        self.comparisons += other.comparisons;
        self.dense_packed_pairs += other.dense_packed_pairs;
        self.dense_packed_missing_pairs += other.dense_packed_missing_pairs;
        self.sparse_pairs += other.sparse_pairs;
        self.bitset_missing_pairs += other.bitset_missing_pairs;
        self.bound.merge(&other.bound);
    }
}

/// Evaluate MAC/MAF/missingness against `qc` for a variant whose bitmaps
/// have **already** been reindexed to the active sample subset (so
/// `cardinality()` over the bitmap = count within the subset, and the
/// "sample set" size is `total_samples_for_ld`).
///
/// The bounds go through [`VariantQcThresholds::admits`](empiroar_identity::variant_qc_thresholds::VariantQcThresholds::admits).
/// The zero-variance drop below is LD-only: a monomorphic site has r² = 0 and
/// would never be pruned, so it is excluded here even when no threshold is set.
pub(super) fn evaluate_variant_qc_reindexed(
    qc: &SampleSetVariantQcConfig,
    genotype: &ETXRoaringGenotype,
    total_samples_for_ld: u32,
) -> QcDecision {
    if total_samples_for_ld == 0 {
        // Degenerate sample set; downstream LD kernels short-circuit on
        // n_valid < 2 anyway. Return zero aggregates so the cached kernel
        // sees the same "no samples" picture.
        return QcDecision::Pass {
            maf: 0.0,
            aggs: VariantAggregates {
                het_ct: 0,
                alt_ct: 0,
                miss_ct: 0,
            },
        };
    }

    let n_het = genotype.hets.cardinality() as u32;
    // Encoded-hom slot cardinality. r² (`ssq * n == sum^2`) and MAF
    // (`min(aaf, 1-aaf)`) below are unchanged by an allele flip.
    let n_encoded_hom = genotype.encoded_homs.cardinality() as u32;
    let n_missing = genotype.missings.cardinality() as u32;
    let aggs = VariantAggregates {
        het_ct: n_het as u64,
        alt_ct: n_encoded_hom as u64,
        miss_ct: n_missing as u64,
    };
    let n_not_missing = total_samples_for_ld.saturating_sub(n_missing);
    let counts = GenotypeClassCounts {
        n_het,
        n_hom_alt: n_encoded_hom,
        n_missing,
        n_samples: total_samples_for_ld,
    };

    // Nothing called: MAC and MAF are undefined. Only missingness applies,
    // and the zero-variance drop below does not: an all-missing site is not
    // a monomorphic called site.
    if n_not_missing == 0 {
        return match qc.thresholds().admits(&counts) {
            Ok(()) => QcDecision::Pass { maf: 0.0, aggs },
            Err(_) => QcDecision::Fail,
        };
    }

    // Drop variants with zero variance over their non-missing samples.
    // Otherwise they stay in the scan with r² = 0 and are never pruned,
    // which diverges from a keep-set that excludes monomorphic (all-ref,
    // all-alt, AND all-het) sites. The exact condition is
    // `ssq * n' == sum^2` with dosage sum/ssq over non-missing samples;
    // `mac == 0` alone would miss all-het. Applied unconditionally
    // (independent of `min_mac`).
    let sum = (n_het as u64) + 2 * (n_encoded_hom as u64);
    let ssq = (n_het as u64) + 4 * (n_encoded_hom as u64);
    if ssq * (n_not_missing as u64) == sum * sum {
        return QcDecision::Fail;
    }

    let ac = n_het + 2 * n_encoded_hom;
    let total_alleles = 2 * n_not_missing;
    let aaf = ac as f64 / total_alleles as f64;
    let maf = if aaf < 0.5 { aaf } else { 1.0 - aaf };
    match qc.thresholds().admits(&counts) {
        Ok(()) => QcDecision::Pass { maf, aggs },
        Err(_) => QcDecision::Fail,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use croaring::Bitmap;

    fn geno(hets: &[u32], alts: &[u32], miss: &[u32]) -> ETXRoaringGenotype {
        let mut h = Bitmap::new();
        let mut a = Bitmap::new();
        let mut m = Bitmap::new();
        for &s in hets {
            h.add(s);
        }
        for &s in alts {
            a.add(s);
        }
        for &s in miss {
            m.add(s);
        }
        let mut g = ETXRoaringGenotype::new("v".to_string());
        g.hets = h;
        g.encoded_homs = a;
        g.missings = m;
        g
    }

    fn is_pass(d: &QcDecision) -> bool {
        matches!(d, QcDecision::Pass { .. })
    }

    /// Zero-variance variants over their non-missing samples are dropped
    /// independent of the optional `min_mac`. Covers all-ref, all-alt,
    /// all-het, and the "polymorphic globally but monomorphic after
    /// missing" case.
    #[test]
    fn monomorphic_over_non_missing_is_dropped() {
        let qc = SampleSetVariantQcConfig::default();
        let n = 100u32;

        // All-ref over non-missing (the 38-variant case): 10 missing, rest ref.
        let all_ref = geno(&[], &[], &(0..10).collect::<Vec<_>>());
        assert!(!is_pass(&evaluate_variant_qc_reindexed(&qc, &all_ref, n)));

        // All-alt over non-missing: samples 0..90 alt-hom, 90..100 missing.
        let all_alt = geno(
            &[],
            &(0..90).collect::<Vec<_>>(),
            &(90..100).collect::<Vec<_>>(),
        );
        assert!(!is_pass(&evaluate_variant_qc_reindexed(&qc, &all_alt, n)));

        // All-het over non-missing (mac != 0, but variance == 0 -> must drop).
        let all_het = geno(
            &(0..90).collect::<Vec<_>>(),
            &[],
            &(90..100).collect::<Vec<_>>(),
        );
        assert!(!is_pass(&evaluate_variant_qc_reindexed(&qc, &all_het, n)));

        // Polymorphic globally but monomorphic after missing: the only
        // two carriers are masked to missing -> all remaining are ref.
        let mono_after_miss = geno(&[], &[], &[5, 6]);
        assert!(!is_pass(&evaluate_variant_qc_reindexed(
            &qc,
            &mono_after_miss,
            n
        )));

        // Single non-missing sample -> no variance -> drop.
        let single = geno(&[0], &[], &(1..100).collect::<Vec<_>>());
        assert!(!is_pass(&evaluate_variant_qc_reindexed(&qc, &single, n)));
    }

    /// A genuinely polymorphic variant (with and without missingness)
    /// still passes QC.
    #[test]
    fn polymorphic_variant_passes() {
        let qc = SampleSetVariantQcConfig::default();
        let n = 100u32;

        // 20 het, 5 alt, rest ref -> variance > 0.
        let poly = geno(
            &(0..20).collect::<Vec<_>>(),
            &(20..25).collect::<Vec<_>>(),
            &[],
        );
        assert!(is_pass(&evaluate_variant_qc_reindexed(&qc, &poly, n)));

        // Same with some missing -> still polymorphic over non-missing.
        let poly_miss = geno(
            &(0..20).collect::<Vec<_>>(),
            &(20..25).collect::<Vec<_>>(),
            &(90..100).collect::<Vec<_>>(),
        );
        assert!(is_pass(&evaluate_variant_qc_reindexed(&qc, &poly_miss, n)));
    }

    /// An all-missing variant has no called allele count. MAC does not apply;
    /// only the missingness bound can reject it.
    #[test]
    fn all_missing_skips_min_mac_and_keeps_missingness() {
        let n = 100u32;
        let all_missing = geno(&[], &[], &(0..n).collect::<Vec<_>>());
        let min_mac = SampleSetVariantQcConfig {
            min_mac: Some(1),
            ..Default::default()
        };
        assert!(is_pass(&evaluate_variant_qc_reindexed(
            &min_mac,
            &all_missing,
            n
        )));

        let missingness = SampleSetVariantQcConfig {
            max_missingness: Some(0.99),
            ..Default::default()
        };
        assert!(!is_pass(&evaluate_variant_qc_reindexed(
            &missingness,
            &all_missing,
            n
        )));
    }

    // ---- pair-kernel routing tests ------------------------------------
    //
    // `pair_r2_with_planes` routes each pair to the cheapest kernel that is
    // bit-identical to the canonical croaring `calculate_r2_cached`. These
    // tests construct `PreparedVariant`s that force each of the four
    // branches (packed 4-term, fused 9-term, bitset-missing, croaring
    // fallback), assert the routed r² equals the canonical oracle exactly,
    // and assert `classify_pair` reports the branch the counters expect.

    use super::super::model::PreparedVariant;
    use crate::packed_dense::{pack, CarrierIndices};
    use std::sync::Arc;

    /// Aggregates matching a genotype's carrier bitmaps.
    fn aggs_of(g: &ETXRoaringGenotype) -> VariantAggregates {
        VariantAggregates {
            het_ct: g.hets.cardinality(),
            alt_ct: g.encoded_homs.cardinality(),
            miss_ct: g.missings.cardinality(),
        }
    }

    /// Build a `PreparedVariant`, optionally attaching packed planes and the
    /// bitset-missing caches, mirroring `source.rs` Pass-2 production wiring.
    fn prepared(
        g: ETXRoaringGenotype,
        total: u32,
        with_planes: bool,
        with_bitset_missing: bool,
    ) -> PreparedVariant {
        let aggs = aggs_of(&g);
        let planes = with_planes.then(|| Arc::new(pack(&g, total)));
        let (miss_bitset, carrier_idx) = if with_bitset_missing {
            (
                g.missings.to_bitset().map(Arc::new),
                Some(Arc::new(CarrierIndices::from_genotype(&g))),
            )
        } else {
            (None, None)
        };
        PreparedVariant {
            genotype: g,
            position: 0,
            maf: 0.0,
            seq: 0,
            aggs,
            planes,
            miss_bitset,
            carrier_idx,
        }
    }

    /// Canonical croaring r² for a pair (the oracle every kernel matches).
    fn oracle_r2(a: &PreparedVariant, b: &PreparedVariant, total: u32) -> f64 {
        calculate_r2_cached(
            &a.genotype,
            a.aggs.het_ct,
            a.aggs.alt_ct,
            a.aggs.miss_ct,
            &b.genotype,
            b.aggs.het_ct,
            b.aggs.alt_ct,
            b.aggs.miss_ct,
            total,
        )
    }

    /// A dense (>= DENSE_PACK_THRESHOLD carriers) missing-free genotype: het
    /// carriers on the low indices, alt on the next block.
    fn dense_no_missing(seed_shift: u32, total: u32) -> ETXRoaringGenotype {
        let het: Vec<u32> = (0..5000).map(|i| (i + seed_shift) % total).collect();
        geno(&het, &[], &[])
    }

    #[test]
    fn pair_r2_no_missing_dense_routes_packed_and_matches_oracle() {
        let total = 8192u32;
        let a = prepared(dense_no_missing(0, total), total, true, false);
        let b = prepared(dense_no_missing(1000, total), total, true, false);

        // No missing, both carriers dense, both packed -> packed 4-term path.
        assert!(pair_uses_dense_fast_path(&a, &b));
        assert!(!pair_uses_dense_fast_path_missing(&a, &b));
        assert_eq!(
            classify_pair(&a, &b),
            PairKernel::DensePacked {
                fused_missing: false
            }
        );

        let routed = pair_r2_with_planes(&a, &b, total);
        let expected = oracle_r2(&a, &b, total);
        assert_eq!(
            routed.to_bits(),
            expected.to_bits(),
            "packed r2 must be bit-identical to croaring"
        );
    }

    #[test]
    fn pair_r2_fused_missing_routes_dense_missing_and_matches_oracle() {
        let total = 8192u32;
        // Dense carriers plus >= MISS_FUSED_THRESHOLD (512) combined missing
        // -> fused 9-term packed kernel.
        let mut ga = dense_no_missing(0, total);
        for s in 6000..6600 {
            ga.missings.add(s);
        }
        let mut gb = dense_no_missing(1000, total);
        for s in 7000..7600 {
            gb.missings.add(s);
        }
        let a = prepared(ga, total, true, false);
        let b = prepared(gb, total, true, false);

        assert!(pair_uses_dense_fast_path_missing(&a, &b));
        assert_eq!(
            classify_pair(&a, &b),
            PairKernel::DensePacked {
                fused_missing: true
            }
        );

        let routed = pair_r2_with_planes(&a, &b, total);
        let expected = oracle_r2(&a, &b, total);
        assert_eq!(routed.to_bits(), expected.to_bits());
    }

    /// `dense_no_missing(shift, total)` with `miss` added to its missing set.
    fn dense_with_missing(shift: u32, total: u32, miss: &[u32]) -> ETXRoaringGenotype {
        let mut g = dense_no_missing(shift, total);
        for &s in miss {
            g.hets.remove(s);
            g.missings.add(s);
        }
        g
    }

    /// The pair takes the fused kernel, and r², `(r², D')` and the signed
    /// metrics are bit-identical to the croaring oracles.
    fn assert_fused_and_bit_identical(a: &PreparedVariant, b: &PreparedVariant, total: u32) {
        use empiroar_core::roaring_bit_counts::{
            calculate_ld_metrics, calculate_ld_metrics_signed,
        };
        assert!(pair_uses_dense_fast_path(a, b));
        assert!(pair_uses_dense_fast_path_missing(a, b));
        assert_eq!(
            classify_pair(a, b),
            PairKernel::DensePacked {
                fused_missing: true
            }
        );
        assert_eq!(
            pair_r2_with_planes(a, b, total).to_bits(),
            oracle_r2(a, b, total).to_bits()
        );
        let (r2, dp) = pair_ld_metrics_with_planes(a, b, total);
        let (r2_o, dp_o) = calculate_ld_metrics(&a.genotype, &b.genotype, total);
        assert_eq!(
            (r2.to_bits(), dp.to_bits()),
            (r2_o.to_bits(), dp_o.to_bits())
        );
        let (r2, dp, sign) = pair_ld_metrics_signed_with_planes(a, b, total);
        let (r2_o, dp_o, sign_o) = calculate_ld_metrics_signed(&a.genotype, &b.genotype, total);
        assert_eq!(
            (r2.to_bits(), dp.to_bits()),
            (r2_o.to_bits(), dp_o.to_bits())
        );
        assert_eq!(sign, sign_o);
    }

    #[test]
    fn dense_pair_with_few_missing_calls_routes_fused() {
        let total = 8192u32;
        // 10 missing calls each, in the region no variant carries
        // (combined 20, far below MISS_FUSED_THRESHOLD); the two missing
        // sets overlap on 5 samples so m12 > 0.
        let a = prepared(
            dense_with_missing(0, total, &(6000..6010).collect::<Vec<_>>()),
            total,
            true,
            false,
        );
        let b = prepared(
            dense_with_missing(1000, total, &(6005..6015).collect::<Vec<_>>()),
            total,
            true,
            false,
        );
        assert!(a.aggs.miss_ct + b.aggs.miss_ct < crate::packed_dense::MISS_FUSED_THRESHOLD);
        assert_fused_and_bit_identical(&a, &b, total);
    }

    #[test]
    fn dense_pair_with_one_missing_call_routes_fused() {
        let total = 8192u32;
        let a = prepared(dense_no_missing(0, total), total, true, false);
        let b = prepared(dense_with_missing(1000, total, &[7000]), total, true, false);
        assert_fused_and_bit_identical(&a, &b, total);
        assert_fused_and_bit_identical(&b, &a, total);
    }

    #[test]
    fn dense_pair_with_missing_calls_inside_carriers_routes_fused() {
        let total = 8192u32;
        // Missing calls taken from each variant's own carriers and from
        // the other's carriers, so every carrier x missing term is non-zero.
        let a = prepared(
            dense_with_missing(0, total, &[10, 20, 1500, 2500, 4000]),
            total,
            true,
            false,
        );
        let b = prepared(
            dense_with_missing(1000, total, &[20, 1500, 3000, 5500]),
            total,
            true,
            false,
        );
        assert_fused_and_bit_identical(&a, &b, total);
    }

    #[test]
    fn dense_pair_constant_over_called_samples_routes_fused() {
        let total = 8192u32;
        // `a` is het on every called sample, so it has no variance over S
        // and every kernel must report 0.
        let all_het: Vec<u32> = (0..total - 8).collect();
        let miss: Vec<u32> = (total - 8..total).collect();
        let a = prepared(geno(&all_het, &[], &miss), total, true, false);
        let b = prepared(dense_with_missing(1000, total, &[7000]), total, true, false);
        assert_fused_and_bit_identical(&a, &b, total);
        assert_eq!(pair_r2_with_planes(&a, &b, total), 0.0);
    }

    #[test]
    fn dense_x_sparse_pair_with_few_missing_calls_stays_on_croaring() {
        let total = 8192u32;
        let a = prepared(
            dense_with_missing(0, total, &[6000, 6001]),
            total,
            true,
            false,
        );
        let mut gb = geno(&(0..50).collect::<Vec<_>>(), &[], &[]);
        gb.missings.add(6001);
        let b = prepared(gb, total, true, false);
        assert!(!pair_uses_dense_fast_path(&a, &b));
        assert_eq!(
            classify_pair(&a, &b),
            PairKernel::Sparse {
                bitset_missing: false
            }
        );
        assert_eq!(
            pair_r2_with_planes(&a, &b, total).to_bits(),
            oracle_r2(&a, &b, total).to_bits()
        );
    }

    #[test]
    fn pair_r2_bitset_missing_routes_sparse_bitset_and_matches_oracle() {
        let total = 8192u32;
        // Sparse carriers (< DENSE_PACK_THRESHOLD) but >= MISS_BITSET_THRESHOLD
        // missing on both sides, both bitset/index-backed -> bitset-missing path.
        let mut ga = geno(&(0..50).collect::<Vec<_>>(), &[], &[]);
        for s in 1000..1600 {
            ga.missings.add(s);
        }
        let mut gb = geno(&(40..90).collect::<Vec<_>>(), &[], &[]);
        for s in 1500..2100 {
            gb.missings.add(s);
        }
        let a = prepared(ga, total, true, true);
        let b = prepared(gb, total, true, true);

        assert!(pair_uses_bitset_missing(&a, &b));
        // bitset-missing is a Sparse-classified kernel, never dense-fast-path.
        assert!(!pair_uses_dense_fast_path(&a, &b));
        assert_eq!(
            classify_pair(&a, &b),
            PairKernel::Sparse {
                bitset_missing: true
            }
        );

        let routed = pair_r2_with_planes(&a, &b, total);
        let expected = oracle_r2(&a, &b, total);
        assert_eq!(routed.to_bits(), expected.to_bits());
    }

    #[test]
    fn pair_r2_sparse_no_planes_routes_croaring_fallback() {
        let total = 1000u32;
        // Sparse, no planes -> croaring fallback (both no-missing and missing).
        let a = prepared(geno(&[0, 1, 2], &[3], &[]), total, false, false);
        let b = prepared(geno(&[1, 2, 4], &[5], &[]), total, false, false);
        assert!(!pair_uses_dense_fast_path(&a, &b));
        assert!(!pair_uses_bitset_missing(&a, &b));
        assert_eq!(
            classify_pair(&a, &b),
            PairKernel::Sparse {
                bitset_missing: false
            }
        );
        let routed = pair_r2_with_planes(&a, &b, total);
        let expected = oracle_r2(&a, &b, total);
        assert_eq!(routed.to_bits(), expected.to_bits());
    }

    #[test]
    fn pair_r2_icld_uses_packed_below_the_4096_carrier_gate() {
        // N=5000, 3000 carriers: windowed dispatch stays on croaring
        // (below 4096), ICLD uses packed because planes are present.
        let total = 5_000u32;
        let a = prepared(
            geno(&(0..3_000).collect::<Vec<_>>(), &[], &[]),
            total,
            true,
            false,
        );
        let b = prepared(
            geno(&(500..3_500).collect::<Vec<_>>(), &[], &[]),
            total,
            true,
            false,
        );
        assert!(a.aggs.het_ct + a.aggs.alt_ct < crate::packed_dense::DENSE_PACK_THRESHOLD);
        assert!(!pair_uses_dense_fast_path(&a, &b));
        assert_eq!(
            classify_pair_icld(&a, &b),
            PairKernel::DensePacked {
                fused_missing: false
            }
        );
        let icld = pair_r2_icld(&a, &b, total);
        let expected = oracle_r2(&a, &b, total);
        assert_eq!(icld.to_bits(), expected.to_bits());
        assert_eq!(
            pair_r2_with_planes(&a, &b, total).to_bits(),
            expected.to_bits(),
            "windowed croaring path remains bit-identical too"
        );
    }

    #[test]
    fn pair_ld_metrics_matches_scalar_oracle_across_routes() {
        use empiroar_core::roaring_bit_counts::calculate_ld_metrics;
        let total = 8192u32;
        // Dense no-missing pair -> packed metrics path.
        let a = prepared(dense_no_missing(0, total), total, true, false);
        let b = prepared(dense_no_missing(1000, total), total, true, false);
        let (r2, dprime) = pair_ld_metrics_with_planes(&a, &b, total);
        let (r2_o, dprime_o) = calculate_ld_metrics(&a.genotype, &b.genotype, total);
        assert_eq!(r2.to_bits(), r2_o.to_bits());
        assert_eq!(dprime.to_bits(), dprime_o.to_bits());
    }

    /// Genotype from per-sample codes: 0 hom-ref, 1 het, 2 hom-alt, 3 missing.
    fn geno_from_codes(codes: &[u8]) -> ETXRoaringGenotype {
        let pick = |want: u8| -> Vec<u32> {
            codes
                .iter()
                .enumerate()
                .filter(|&(_, &c)| c == want)
                .map(|(s, _)| s as u32)
                .collect()
        };
        geno(&pick(1), &pick(2), &pick(3))
    }

    fn exact_r2(a: &ETXRoaringGenotype, b: &ETXRoaringGenotype, total: u32) -> f64 {
        let (aa, ab) = (aggs_of(a), aggs_of(b));
        calculate_r2_cached(
            a, aa.het_ct, aa.alt_ct, aa.miss_ct, b, ab.het_ct, ab.alt_ct, ab.miss_ct, total,
        )
    }

    fn agg(het_ct: u64, alt_ct: u64, miss_ct: u64) -> VariantAggregates {
        VariantAggregates {
            het_ct,
            alt_ct,
            miss_ct,
        }
    }

    /// One hom-alt carrier in A on the same sample as one het
    /// carrier in B makes the genotype vectors proportional (r² = 1). The
    /// haplotype MAF bound put this pair at 0.5 and skipped it at
    /// `--r2 0.5`.
    #[test]
    fn r2_bound_keeps_single_hom_alt_against_single_het() {
        let total = 10_000u32;
        let a = geno(&[], &[7], &[]);
        let b = geno(&[7], &[], &[]);
        assert!((exact_r2(&a, &b, total) - 1.0).abs() < 1e-12);
        for t in [0.5, 0.9, 0.999] {
            assert!(!r2_bound_skips_pair(&aggs_of(&a), &aggs_of(&b), total, t));
        }
    }

    #[test]
    fn r2_bound_skips_common_against_rare_at_high_threshold() {
        // 5000 hets against 10 hets over 10k samples: r2_max ~= 0.002.
        assert!(r2_bound_skips_pair(
            &agg(5000, 0, 0),
            &agg(10, 0, 0),
            10_000,
            0.5
        ));
        assert!(!r2_bound_skips_pair(
            &agg(5000, 0, 0),
            &agg(10, 0, 0),
            10_000,
            0.001
        ));
    }

    #[test]
    fn r2_bound_never_skips_missing_or_zero_variance() {
        assert!(!r2_bound_skips_pair(
            &agg(5000, 0, 1),
            &agg(10, 0, 0),
            10_000,
            0.5
        ));
        assert!(!r2_bound_skips_pair(
            &agg(5000, 0, 0),
            &agg(10, 0, 1),
            10_000,
            0.5
        ));
        assert!(!r2_bound_skips_pair(
            &agg(0, 0, 0),
            &agg(10, 0, 0),
            10_000,
            0.5
        ));
        assert!(!r2_bound_skips_pair(
            &agg(10_000, 0, 0),
            &agg(10, 0, 0),
            10_000,
            0.5
        ));
    }

    #[test]
    fn skip_modes_route_pairs_with_missing_calls() {
        use crate::ld_prune::R2BoundSkip;
        let (common_missing, rare) = (agg(5000, 0, 1), agg(10, 0, 0));
        assert!(!R2BoundSkip::Off
            .decide(&common_missing, &rare, 10_000, 0.5)
            .is_skip());
        assert!(!R2BoundSkip::Exact
            .decide(&common_missing, &rare, 10_000, 0.5)
            .is_skip());
        assert!(R2BoundSkip::Fast
            .decide(&common_missing, &rare, 10_000, 0.5)
            .is_skip());

        let (common, rare) = (agg(5000, 0, 0), agg(10, 0, 0));
        assert!(!R2BoundSkip::Off
            .decide(&common, &rare, 10_000, 0.5)
            .is_skip());
        assert!(R2BoundSkip::Exact
            .decide(&common, &rare, 10_000, 0.5)
            .is_skip());
        assert!(R2BoundSkip::Fast
            .decide(&common, &rare, 10_000, 0.5)
            .is_skip());
    }

    /// Structural missingness. A is missing on 80 of the 90 samples where B
    /// is hom-ref, so the 20 jointly observed samples carry identical
    /// genotypes (r² = 1). Per-variant frequencies put A at 50% het and B at
    /// 10% het, a random-missing bound of about 0.11; `fast` bounds every
    /// placement of the missing calls and must not skip.
    #[test]
    fn fast_skip_keeps_a_pair_whose_missing_calls_are_not_random() {
        use crate::ld_prune::R2BoundSkip;
        let total = 100u32;
        let carriers: Vec<u32> = (0..10).collect();
        let a_missing: Vec<u32> = (10..90).collect();
        let a = geno(&carriers, &[], &a_missing);
        let b = geno(&carriers, &[], &[]);
        assert!((exact_r2(&a, &b, total) - 1.0).abs() < 1e-12);
        let (aa, ab) = (aggs_of(&a), aggs_of(&b));
        assert!(!R2BoundSkip::Exact.decide(&aa, &ab, total, 0.5).is_skip());
        assert!(!R2BoundSkip::Fast.decide(&aa, &ab, total, 0.5).is_skip());
    }

    #[test]
    fn pair_counters_record_and_merge_tally_by_kernel() {
        let mut c = PairCounters::default();
        c.record(PairKernel::DensePacked {
            fused_missing: false,
        });
        c.record(PairKernel::DensePacked {
            fused_missing: true,
        });
        c.record(PairKernel::Sparse {
            bitset_missing: false,
        });
        c.record(PairKernel::Sparse {
            bitset_missing: true,
        });
        assert_eq!(c.comparisons, 4);
        assert_eq!(c.dense_packed_pairs, 2);
        assert_eq!(c.dense_packed_missing_pairs, 1);
        assert_eq!(c.sparse_pairs, 2);
        assert_eq!(c.bitset_missing_pairs, 1);

        let mut merged = PairCounters::default();
        merged.merge(&c);
        merged.merge(&c);
        assert_eq!(merged.comparisons, 8);
        assert_eq!(merged.dense_packed_pairs, 4);
        assert_eq!(merged.bitset_missing_pairs, 2);
    }

    /// Codes for `(c1 hets, c2 hom-alts)` laid out in ascending genotype
    /// order over `total` samples (hom-ref first).
    fn sorted_codes(c1: usize, c2: usize, total: usize) -> Vec<u8> {
        let mut codes = vec![0u8; total - c1 - c2];
        codes.extend(std::iter::repeat_n(1u8, c1));
        codes.extend(std::iter::repeat_n(2u8, c2));
        codes
    }

    /// Dense genotype over `codes.len()` samples: codes 0-1 hom-ref, 2-6 het,
    /// 7 hom-alt, then each index in `miss` turned into a missing call.
    fn dense_geno_from_draws(codes: &[u8], miss: &[u32]) -> ETXRoaringGenotype {
        let mut c: Vec<u8> = codes
            .iter()
            .map(|&x| match x {
                0..=1 => 0,
                2..=6 => 1,
                _ => 2,
            })
            .collect();
        for &s in miss {
            c[s as usize] = 3;
        }
        geno_from_codes(&c)
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(48))]

        /// Dense x dense pairs with any combined missing count below
        /// MISS_FUSED_THRESHOLD take the fused kernel and match croaring
        /// bit for bit.
        #[test]
        fn dense_pairs_with_few_missing_calls_take_fused_bit_identical(
            codes_a in proptest::collection::vec(0u8..8, 6000),
            codes_b in proptest::collection::vec(0u8..8, 6000),
            miss_a in proptest::collection::vec(0u32..6000, 0..256),
            miss_b in proptest::collection::vec(0u32..6000, 0..256),
        ) {
            let total = 6000u32;
            let a = prepared(dense_geno_from_draws(&codes_a, &miss_a), total, true, false);
            let b = prepared(dense_geno_from_draws(&codes_b, &miss_b), total, true, false);
            proptest::prop_assume!(a.aggs.miss_ct + b.aggs.miss_ct > 0);
            proptest::prop_assume!(carrier_dense(&a) && carrier_dense(&b));
            proptest::prop_assert_eq!(
                classify_pair(&a, &b),
                PairKernel::DensePacked { fused_missing: true }
            );
            proptest::prop_assert_eq!(
                pair_r2_with_planes(&a, &b, total).to_bits(),
                oracle_r2(&a, &b, total).to_bits()
            );
        }
    }

    proptest::proptest! {
        /// Conservative-skip invariant: whenever the bound skips, the exact
        /// r² of the pair is below the threshold. Genotypes carry hom-ref,
        /// het and hom-alt calls in arbitrary (non-HWE) proportions and
        /// arbitrary overlap; missing-free, since pairs with missing calls
        /// are never skipped.
        #[test]
        fn r2_bound_never_skips_a_real_edge(
            codes_a in proptest::collection::vec(0u8..3, 60),
            codes_b in proptest::collection::vec(0u8..3, 60),
            weights in (0u8..4, 0u8..4),
            r2_threshold in 0.01f64..0.99,
        ) {
            // Skew toward hom-ref so rare and hom-alt-only variants appear.
            let skew = |codes: &[u8], w: u8| -> Vec<u8> {
                codes.iter().enumerate().map(|(s, &c)| if (s as u8) % 4 < w { 0 } else { c }).collect()
            };
            let (wa, wb) = weights;
            let ga = geno_from_codes(&skew(&codes_a, wa));
            let gb = geno_from_codes(&skew(&codes_b, wb));
            let total = 60u32;
            if r2_bound_skips_pair(&aggs_of(&ga), &aggs_of(&gb), total, r2_threshold) {
                let exact = exact_r2(&ga, &gb, total);
                proptest::prop_assert!(
                    exact < r2_threshold,
                    "skip claimed r2 < {r2_threshold} but exact r2 = {exact}"
                );
            }
        }

        /// The bound is sharp: pairing both genotype vectors in ascending
        /// order (or one ascending, one descending) attains it, so the
        /// largest of those two exact r² values is never skipped, and a
        /// threshold just above it is.
        #[test]
        fn r2_bound_is_attained_by_sorted_couplings(
            a_counts in (0usize..30, 0usize..30),
            b_counts in (0usize..30, 0usize..30),
        ) {
            let total = 60usize;
            let ca = sorted_codes(a_counts.0, a_counts.1, total);
            let cb = sorted_codes(b_counts.0, b_counts.1, total);
            let mut cb_desc = cb.clone();
            cb_desc.reverse();
            let ga = geno_from_codes(&ca);
            let gb = geno_from_codes(&cb);
            let (aa, ab) = (aggs_of(&ga), aggs_of(&gb));
            let attained = exact_r2(&ga, &gb, total as u32)
                .max(exact_r2(&ga, &geno_from_codes(&cb_desc), total as u32));
            proptest::prop_assume!(attained > 1e-6);
            proptest::prop_assert!(!r2_bound_skips_pair(&aa, &ab, total as u32, attained));
            proptest::prop_assert!(r2_bound_skips_pair(&aa, &ab, total as u32, attained * (1.0 + 1e-6)));
        }

        /// On missing-free variants `fast` is the sharp count bound.
        #[test]
        fn fast_matches_exact_without_missing_calls(
            a_counts in (0u64..500, 0u64..500),
            b_counts in (0u64..500, 0u64..500),
            r2_threshold in 0.001f64..0.999,
        ) {
            use crate::ld_prune::R2BoundSkip;
            let total = 1_000u32;
            let a = agg(a_counts.0, a_counts.1, 0);
            let b = agg(b_counts.0, b_counts.1, 0);
            proptest::prop_assert_eq!(
                R2BoundSkip::Fast.decide(&a, &b, total, r2_threshold).is_skip(),
                R2BoundSkip::Exact.decide(&a, &b, total, r2_threshold).is_skip()
            );
        }

        /// Conservative-skip invariant for `fast` on pairs with missing calls,
        /// against the production r² kernel. A's missing calls are placed
        /// adversarially, on a fraction of the samples where B carries one
        /// chosen genotype; B gets independent missing calls on top.
        #[test]
        fn fast_never_skips_a_real_edge_with_structural_missing_calls(
            codes_a in proptest::collection::vec(0u8..3, 80),
            codes_b in proptest::collection::vec(0u8..3, 80),
            skew in (0u8..4, 0u8..4),
            target in 0u8..3,
            a_miss_frac in 1u8..5,
            b_miss_frac in 0u8..3,
            r2_threshold in 0.01f64..0.99,
        ) {
            use crate::ld_prune::R2BoundSkip;
            let total = 80u32;
            let skewed = |codes: &[u8], w: u8| -> Vec<u8> {
                codes.iter().enumerate().map(|(s, &c)| if (s as u8) % 4 < w { 0 } else { c }).collect()
            };
            let cb_called = skewed(&codes_b, skew.1);
            let mut ca = skewed(&codes_a, skew.0);
            let mut cb = cb_called.clone();
            for s in 0..ca.len() {
                if cb_called[s] == target && (s as u8) % 4 < a_miss_frac {
                    ca[s] = 3;
                }
                if (s as u8 / 4) % 5 < b_miss_frac {
                    cb[s] = 3;
                }
            }
            let ga = geno_from_codes(&ca);
            let gb = geno_from_codes(&cb);
            if R2BoundSkip::Fast
                .decide(&aggs_of(&ga), &aggs_of(&gb), total, r2_threshold)
                .is_skip()
            {
                let exact = exact_r2(&ga, &gb, total);
                proptest::prop_assert!(
                    exact < r2_threshold,
                    "fast skip claimed r2 < {r2_threshold} but exact r2 = {exact}"
                );
            }
        }

        /// The same invariant on prepared sparse-carrier variants, with and
        /// without missing bitsets, so pairs take the carrier-count bound.
        #[test]
        fn fast_carrier_bound_never_skips_a_real_edge_with_structural_missing_calls(
            carriers_a in proptest::collection::vec(0u8..3, 400),
            carriers_b in proptest::collection::vec(0u8..3, 400),
            hidden_every in 1u32..6,
            b_miss_every in 0u32..7,
            with_bitsets in proptest::bool::ANY,
            r2_threshold in 0.01f64..0.99,
        ) {
            use crate::ld_prune::R2BoundSkip;
            let total = 400u32;
            // Sparse carriers: only every tenth sample can carry. A calls
            // missing on some of B's carriers, so B's carriers can hide there.
            let mut ca: Vec<u8> = (0..total as usize)
                .map(|s| if s % 10 == 0 { carriers_a[s] } else { 0 })
                .collect();
            let mut cb: Vec<u8> = (0..total as usize)
                .map(|s| if s % 10 == 0 || s % 10 == 1 { carriers_b[s] } else { 0 })
                .collect();
            for s in 0..total as usize {
                if cb[s] != 0 && (s as u32).is_multiple_of(hidden_every) {
                    ca[s] = 3;
                }
                if b_miss_every != 0 && s % 10 == 5 && (s as u32 / 10).is_multiple_of(b_miss_every) {
                    cb[s] = 3;
                }
            }
            let pa = prepared(geno_from_codes(&ca), total, false, with_bitsets);
            let pb = prepared(geno_from_codes(&cb), total, false, with_bitsets);
            let outcome = R2BoundSkip::Fast.decide_pair(&pa, &pb, total, r2_threshold);
            if outcome.is_skip() {
                let exact = oracle_r2(&pa, &pb, total);
                proptest::prop_assert!(
                    exact < r2_threshold,
                    "{outcome:?} claimed r2 < {r2_threshold} but exact r2 = {exact}"
                );
            }
        }
    }

    #[test]
    fn fast_carrier_bound_settles_sparse_pairs_with_missing_calls() {
        use crate::ld_prune::R2BoundSkip;
        let total = 2_000u32;
        let miss = |from: u32, to: u32| (from..to).collect::<Vec<u32>>();
        // Disjoint rare variants, each missing 600 calls: a count bound
        // cannot exclude r² = 1, the carrier counts can.
        let a = prepared(geno(&[1, 2, 3], &[], &miss(100, 700)), total, false, true);
        let b = prepared(
            geno(&[10, 11], &[12], &miss(400, 1_000)),
            total,
            false,
            true,
        );
        assert!(pair_uses_bitset_missing(&a, &b));
        assert!(!R2BoundSkip::Fast
            .decide(&a.aggs, &b.aggs, total, 0.5)
            .is_skip());
        assert_eq!(
            R2BoundSkip::Fast.decide_pair(&a, &b, total, 0.5),
            BoundOutcome::CarrierSkip
        );
        assert!(R2BoundSkip::Fast.skips_pair(&a, &b, total, 0.5));
        // `exact` keeps its count-only rule for pairs with missing calls.
        assert!(!R2BoundSkip::Exact.skips_pair(&a, &b, total, 0.5));

        // Identical carriers: r² = 1, so the pair must reach the kernel.
        let c = prepared(geno(&[10, 11], &[12], &miss(100, 700)), total, false, true);
        assert_eq!(oracle_r2(&b, &c, total), 1.0);
        assert_eq!(
            R2BoundSkip::Fast.decide_pair(&b, &c, total, 0.5),
            BoundOutcome::CarrierReachesThreshold
        );

        let mut counters = PairCounters::default();
        assert!(R2BoundSkip::Fast.skips_pair_counted(&a, &b, total, 0.5, &mut counters));
        assert!(!R2BoundSkip::Fast.skips_pair_counted(&b, &c, total, 0.5, &mut counters));
        assert_eq!(
            (counters.bound.carrier_skip, counters.bound.carrier_kernel),
            (1, 1)
        );

        // Without missing bitsets (clump, `--dense-fast-path off`, fewer than
        // `MISS_BITSET_THRESHOLD` missing calls) the croaring form settles
        // the same pairs.
        let plain = |g: &PreparedVariant| prepared(g.genotype.clone(), total, false, false);
        let (a0, b0, c0) = (plain(&a), plain(&b), plain(&c));
        assert!(!pair_uses_bitset_missing(&a0, &b0));
        assert_eq!(
            R2BoundSkip::Fast.decide_pair(&a0, &b0, total, 0.5),
            BoundOutcome::CarrierSkip
        );
        assert_eq!(
            R2BoundSkip::Fast.decide_pair(&b0, &c0, total, 0.5),
            BoundOutcome::CarrierReachesThreshold
        );
    }
}
