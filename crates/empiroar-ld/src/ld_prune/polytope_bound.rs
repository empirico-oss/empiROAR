//! Guaranteed r² upper bound for pairs with missing calls
//! (`--r2-bound-skip fast`).
//!
//! The kernels take r² over S, the samples both variants call. Per-variant
//! counts do not fix the genotype frequencies over S; they only confine them.
//! With `m_a`, `m_b` missing calls out of `N`, |S| ranges over
//! `[s_lo, s_hi]`: `s_lo` when the two missing sets are as disjoint as
//! possible, `s_hi = N - max(m_a, m_b)`. For any |S| = s, A's genotype counts
//! over S are any `r <= (n0, n1, n2)` with `Σr = s`, chosen independently of
//! B's, and any coupling of the two marginals is realizable. Frequencies at a
//! larger |S| lie inside the region at `s_lo`, so A's (hom-ref, het, hom-alt)
//! frequencies over S lie in the capped simplex
//! `{ p : Σp = 1, 0 <= p_i <= min(n_i / s_lo, 1 - 1/s_hi) }`. The cap holds
//! because a variant with one genotype class over S has zero variance and
//! r² = 0, never an edge; hom-alt frequency is either 0 or at least `1/s_hi`.
//!
//! A pair is skipped only when no frequencies in the two regions reach the
//! threshold under the sharp Fréchet bound. An interval bound over the region
//! pair (each covariance term maximized exactly over its box, each variance
//! minimized exactly at a region vertex) settles most pairs at the root. The
//! rest go to a budgeted branch-and-bound that splits regions in log-odds and
//! stops as soon as a region centroid reaches the threshold. Unresolved pairs
//! go to the kernel, so the skip never changes output.

use std::fmt;

use super::kernel::R2_BOUND_MARGIN;
use super::model::VariantAggregates;

/// Region-pair evaluations the search may spend on one pair before handing
/// it to the kernel. Keeps the worst case near 2.5 µs per pair and the mean
/// below 1 µs at N = 500,000 (`examples/r2_bound_bench.rs`), under the cost
/// of one r² kernel call even on the packed dense path; larger budgets skip
/// a few more pairs at a cost that grows linearly per unresolved pair.
pub(crate) const SEARCH_BUDGET: u32 = 16;

/// Absolute slack on frequency comparisons. Every use widens a region, so
/// rounding can only loosen the bound.
const EPS: f64 = 1e-12;

/// Smallest log-odds width the search still splits.
const MIN_SPLIT_WIDTH: f64 = 1e-9;

/// Queue capacity: each search step pops one region pair and pushes at most
/// as many as it evaluates, so the queue never holds more than
/// `SEARCH_BUDGET + 2` entries.
const QUEUE_CAP: usize = SEARCH_BUDGET as usize + 2;

/// How the r² bound skip settled one pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BoundOutcome {
    /// The skip is off.
    Disabled,
    /// No missing calls and the sharp count bound is below the threshold.
    SharpSkip,
    /// No missing calls and the sharp count bound reaches the threshold.
    SharpReachesThreshold,
    /// `exact` mode and a missing call: the pair is not bounded.
    MissingCallsNotBounded,
    /// The frequencies over each variant's own called samples reach the
    /// threshold, so the pair goes to the kernel without a search.
    PointReachesThreshold,
    /// Fewer than two jointly called samples at the smallest overlap.
    TinyOverlap,
    /// The interval bound over the full regions is below the threshold.
    RootSkip,
    /// The search refuted every region pair below the threshold.
    SearchSkip,
    /// A region centroid reached the threshold during the search.
    SearchReachesThreshold,
    /// The search budget ran out, or the regions could not be split further.
    SearchUnresolved,
    /// Both carrier sets are sparse and the bound from the exact carrier
    /// counts over the jointly called samples is below the threshold.
    CarrierSkip,
    /// Both carrier sets are sparse and the carrier-count bound reaches the
    /// threshold.
    CarrierReachesThreshold,
}

impl BoundOutcome {
    #[inline]
    pub(crate) fn is_skip(self) -> bool {
        matches!(
            self,
            Self::SharpSkip | Self::RootSkip | Self::SearchSkip | Self::CarrierSkip
        )
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::SharpSkip => "sharp_skip",
            Self::SharpReachesThreshold => "sharp_kernel",
            Self::MissingCallsNotBounded => "missing_not_bounded",
            Self::PointReachesThreshold => "point_kernel",
            Self::TinyOverlap => "tiny_overlap_kernel",
            Self::RootSkip => "root_skip",
            Self::SearchSkip => "search_skip",
            Self::SearchReachesThreshold => "search_kernel",
            Self::SearchUnresolved => "unresolved_kernel",
            Self::CarrierSkip => "carrier_skip",
            Self::CarrierReachesThreshold => "carrier_kernel",
        }
    }
}

/// Per-outcome counts for pairs with missing calls under `fast`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BoundTally {
    pub root_skip: u64,
    pub search_skip: u64,
    pub point_kernel: u64,
    pub search_kernel: u64,
    pub unresolved_kernel: u64,
    pub tiny_overlap_kernel: u64,
    pub carrier_skip: u64,
    pub carrier_kernel: u64,
}

impl BoundTally {
    #[inline]
    pub(crate) fn record(&mut self, outcome: BoundOutcome) {
        match outcome {
            BoundOutcome::RootSkip => self.root_skip += 1,
            BoundOutcome::SearchSkip => self.search_skip += 1,
            BoundOutcome::PointReachesThreshold => self.point_kernel += 1,
            BoundOutcome::SearchReachesThreshold => self.search_kernel += 1,
            BoundOutcome::SearchUnresolved => self.unresolved_kernel += 1,
            BoundOutcome::TinyOverlap => self.tiny_overlap_kernel += 1,
            BoundOutcome::CarrierSkip => self.carrier_skip += 1,
            BoundOutcome::CarrierReachesThreshold => self.carrier_kernel += 1,
            BoundOutcome::Disabled
            | BoundOutcome::SharpSkip
            | BoundOutcome::SharpReachesThreshold
            | BoundOutcome::MissingCallsNotBounded => {}
        }
    }

    #[inline]
    pub(crate) fn merge(&mut self, other: &BoundTally) {
        self.root_skip += other.root_skip;
        self.search_skip += other.search_skip;
        self.point_kernel += other.point_kernel;
        self.search_kernel += other.search_kernel;
        self.unresolved_kernel += other.unresolved_kernel;
        self.tiny_overlap_kernel += other.tiny_overlap_kernel;
        self.carrier_skip += other.carrier_skip;
        self.carrier_kernel += other.carrier_kernel;
    }
}

impl fmt::Display for BoundTally {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "missing_carrier_skip={} missing_carrier_kernel={} missing_root_skip={} missing_search_skip={} missing_point_kernel={} missing_search_kernel={} missing_unresolved_kernel={} missing_tiny_overlap_kernel={}",
            self.carrier_skip,
            self.carrier_kernel,
            self.root_skip,
            self.search_skip,
            self.point_kernel,
            self.search_kernel,
            self.unresolved_kernel,
            self.tiny_overlap_kernel,
        )
    }
}

/// Bound a pair where at least one variant has a missing call. Skips only
/// when no placement of the missing calls lets the pair reach `r2_threshold`.
pub(crate) fn bound_pair_with_missing_calls(
    a: &VariantAggregates,
    b: &VariantAggregates,
    total_samples: u32,
    r2_threshold: f64,
) -> BoundOutcome {
    let thr = r2_threshold * (1.0 - R2_BOUND_MARGIN);
    let n = u64::from(total_samples);
    let (Some(pa), Some(pb)) = (own_called_point(a, n), own_called_point(b, n)) else {
        return BoundOutcome::TinyOverlap;
    };
    if sharp_r2(pa, pb) >= thr {
        return BoundOutcome::PointReachesThreshold;
    }
    let Some((ra, rb, s_hi)) = feasible_regions(a, b, n) else {
        return BoundOutcome::TinyOverlap;
    };
    let ub = pair_bound(&ra, &rb);
    if ub < thr {
        return BoundOutcome::RootSkip;
    }
    search(Node { ub, a: ra, b: rb }, s_hi, thr)
}

/// (carrier, hom-alt) frequencies over the variant's own called samples.
#[inline]
fn own_called_point(v: &VariantAggregates, n: u64) -> Option<(f64, f64)> {
    let called = n.checked_sub(v.miss_ct).filter(|&c| c > 0)? as f64;
    Some((
        (v.het_ct + v.alt_ct) as f64 / called,
        v.alt_ct as f64 / called,
    ))
}

/// Largest r² over all couplings of two dosage marginals, each given as
/// (carrier, hom-alt) frequencies; 0 when a variance is 0, as in the kernels.
#[inline]
fn sharp_r2((p1, p2): (f64, f64), (q1, q2): (f64, f64)) -> f64 {
    let var_a = p1 + 3.0 * p2 - (p1 + p2) * (p1 + p2);
    let var_b = q1 + 3.0 * q2 - (q1 + q2) * (q1 + q2);
    if var_a <= 0.0 || var_b <= 0.0 {
        return 0.0;
    }
    let mean_product = (p1 + p2) * (q1 + q2);
    let comon = p1.min(q1) + p1.min(q2) + p2.min(q1) + p2.min(q2);
    let counter = (p1 + q1 - 1.0).max(0.0)
        + (p1 + q2 - 1.0).max(0.0)
        + (p2 + q1 - 1.0).max(0.0)
        + (p2 + q2 - 1.0).max(0.0);
    let cov = (comon - mean_product).max(mean_product - counter);
    cov * cov / (var_a * var_b)
}

/// `{ p in simplex : lo <= p <= hi }` for one variant's (hom-ref, het,
/// hom-alt) frequencies over S, with bounds kept tight under the simplex.
#[derive(Debug, Clone, Copy, Default)]
struct Region {
    lo: [f64; 3],
    hi: [f64; 3],
}

impl Region {
    fn new(mut lo: [f64; 3], mut hi: [f64; 3]) -> Option<Self> {
        for _ in 0..2 {
            for i in 0..3 {
                let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                lo[i] = lo[i].max(1.0 - hi[j] - hi[k]);
                hi[i] = hi[i].min(1.0 - lo[j] - lo[k]);
            }
        }
        if (0..3).any(|i| lo[i] > hi[i] + EPS) {
            return None;
        }
        for i in 0..3 {
            hi[i] = hi[i].max(lo[i]).min(1.0);
        }
        Some(Self { lo, hi })
    }

    /// Carrier frequency `P1 = 1 - p0` interval.
    #[inline]
    fn carrier(&self) -> (f64, f64) {
        (1.0 - self.hi[0], 1.0 - self.lo[0])
    }

    /// Hom-alt frequency `P2 = p2` interval.
    #[inline]
    fn homalt(&self) -> (f64, f64) {
        (self.lo[2], self.hi[2])
    }

    /// Visit each vertex: two coordinates at a bound, the third fixed by the
    /// simplex. Duplicates are harmless.
    #[inline]
    fn for_each_vertex(&self, mut f: impl FnMut([f64; 3])) {
        for (i, j, k) in [(0, 1, 2), (0, 2, 1), (1, 2, 0)] {
            for vi in [self.lo[i], self.hi[i]] {
                for vj in [self.lo[j], self.hi[j]] {
                    let vk = 1.0 - vi - vj;
                    if vk >= self.lo[k] - EPS && vk <= self.hi[k] + EPS {
                        let mut p = [0.0; 3];
                        p[i] = vi;
                        p[j] = vj;
                        p[k] = vk.clamp(self.lo[k], self.hi[k]);
                        f(p);
                    }
                }
            }
        }
    }

    /// Dosage variance is concave in `p`, so its minimum is at a vertex.
    /// 0 when no vertex is found, which the caller treats as unbounded.
    fn min_variance(&self) -> f64 {
        let mut best = f64::INFINITY;
        self.for_each_vertex(|p| {
            let mean = p[1] + 2.0 * p[2];
            best = best.min(p[1] + 4.0 * p[2] - mean * mean);
        });
        if best.is_finite() {
            best
        } else {
            0.0
        }
    }

    /// Vertex average as (carrier, hom-alt) frequencies.
    fn centroid(&self) -> (f64, f64) {
        let (mut sum, mut count) = ([0.0; 3], 0.0);
        self.for_each_vertex(|p| {
            for i in 0..3 {
                sum[i] += p[i];
            }
            count += 1.0;
        });
        if count == 0.0 {
            return (0.0, 0.0);
        }
        ((sum[1] + sum[2]) / count, sum[2] / count)
    }
}

/// Frequency regions over S for both variants at the smallest overlap, and
/// `s_hi`, the largest |S|. `None` when fewer than two samples can be jointly
/// called.
fn feasible_regions(
    a: &VariantAggregates,
    b: &VariantAggregates,
    n: u64,
) -> Option<(Region, Region, f64)> {
    let (ma, mb) = (a.miss_ct, b.miss_ct);
    if ma >= n || mb >= n {
        return None;
    }
    let overlap_min = (ma + mb).saturating_sub(n);
    let s_lo = n + overlap_min - ma - mb;
    if s_lo < 2 {
        return None;
    }
    let s_hi = (n - ma.max(mb)) as f64;
    let cap = 1.0 - 1.0 / s_hi;
    let s_lo = s_lo as f64;
    let region = |v: &VariantAggregates| {
        let hom_ref = n.saturating_sub(v.miss_ct + v.het_ct + v.alt_ct);
        let counts = [hom_ref, v.het_ct, v.alt_ct];
        Region::new([0.0; 3], counts.map(|c| (c as f64 / s_lo).min(cap)))
    };
    Some((region(a)?, region(b)?, s_hi))
}

/// Max of `min(P, Q) - PQ` over `P in [lo1, hi1]`, `Q in [lo2, hi2]`.
#[inline]
fn kappa_max((lo1, hi1): (f64, f64), (lo2, hi2): (f64, f64)) -> f64 {
    let (a, b) = (lo1.max(lo2), hi1.min(hi2));
    if a <= b {
        let z = a.max(0.5).min(b);
        return z * (1.0 - z);
    }
    if hi1 < lo2 {
        hi1 * (1.0 - lo2)
    } else {
        hi2 * (1.0 - lo1)
    }
}

/// Max of `PQ - max(0, P + Q - 1) = min(PQ, (1-P)(1-Q))` over the box.
#[inline]
fn delta_max((lo1, hi1): (f64, f64), (lo2, hi2): (f64, f64)) -> f64 {
    if hi1 + hi2 <= 1.0 {
        return hi1 * hi2;
    }
    if lo1 + lo2 >= 1.0 {
        return (1.0 - lo1) * (1.0 - lo2);
    }
    let (a, b) = (lo1.max(1.0 - hi2), hi1.min(1.0 - lo2));
    let z = a.max(0.5).min(b);
    z * (1.0 - z)
}

/// Upper bound on the sharp r² over every frequency pair in `ra x rb`.
fn pair_bound(ra: &Region, rb: &Region) -> f64 {
    let va = ra.min_variance();
    let vb = rb.min_variance();
    if va <= 0.0 || vb <= 0.0 {
        return f64::INFINITY;
    }
    let ia = [ra.carrier(), ra.homalt()];
    let ib = [rb.carrier(), rb.homalt()];
    let (mut cov_pos, mut cov_neg) = (0.0, 0.0);
    for x in ia {
        for y in ib {
            cov_pos += kappa_max(x, y);
            cov_neg += delta_max(x, y);
        }
    }
    let cov = f64::max(cov_pos, cov_neg);
    cov * cov / (va * vb)
}

#[derive(Debug, Clone, Copy)]
enum Axis {
    Carrier,
    HomAlt,
}

#[inline]
fn logit(p: f64) -> f64 {
    (p / (1.0 - p)).ln()
}

/// Log-odds width of a frequency interval, floored at half a sample.
#[inline]
fn logit_width((lo, hi): (f64, f64), s_hi: f64) -> f64 {
    let floor = 0.5 / s_hi;
    let (lo, hi) = (lo.max(floor), hi.min(1.0 - floor));
    if hi <= lo {
        0.0
    } else {
        logit(hi) - logit(lo)
    }
}

/// Split width for choosing an axis. An unsplit `P2 = 0` boundary gets one
/// extra log-odds unit so the zero class is separated early.
#[inline]
fn split_width(r: &Region, axis: Axis, s_hi: f64) -> f64 {
    match axis {
        Axis::Carrier => logit_width(r.carrier(), s_hi),
        Axis::HomAlt => {
            let (lo, hi) = r.homalt();
            let bonus = if lo == 0.0 && hi > 0.0 { 1.0 } else { 0.0 };
            logit_width((lo, hi), s_hi) + bonus
        }
    }
}

/// Split a region on one axis. `P2 = 0` splits off on its own: over any
/// |S| <= s_hi, hom-alt frequency is 0 or at least `1/s_hi`. Otherwise the
/// split is at the log-odds midpoint.
fn split(r: &Region, axis: Axis, s_hi: f64) -> [Option<Region>; 2] {
    let (lo, hi) = match axis {
        Axis::Carrier => r.carrier(),
        Axis::HomAlt => r.homalt(),
    };
    let parts = match axis {
        Axis::HomAlt if lo == 0.0 => {
            let gap = 1.0 / s_hi;
            [Some((0.0, 0.0)), (hi >= gap).then_some((gap, hi))]
        }
        _ => {
            let floor = 0.5 / s_hi;
            let (l, h) = (lo.max(floor), hi.min(1.0 - floor));
            let mid_logit = 0.5 * (logit(l) + logit(h));
            let mid = 1.0 / (1.0 + (-mid_logit).exp());
            [Some((lo, mid)), Some((mid, hi))]
        }
    };
    parts.map(|part| {
        let (plo, phi) = part?;
        let (mut lo, mut hi) = (r.lo, r.hi);
        match axis {
            Axis::Carrier => {
                lo[0] = lo[0].max(1.0 - phi);
                hi[0] = hi[0].min(1.0 - plo);
            }
            Axis::HomAlt => {
                lo[2] = lo[2].max(plo);
                hi[2] = hi[2].min(phi);
            }
        }
        Region::new(lo, hi)
    })
}

#[derive(Debug, Clone, Copy, Default)]
struct Node {
    ub: f64,
    a: Region,
    b: Region,
}

/// Best-first branch-and-bound over region pairs whose bound reaches `thr`.
fn search(root: Node, s_hi: f64, thr: f64) -> BoundOutcome {
    let mut queue = [Node::default(); QUEUE_CAP];
    queue[0] = root;
    let mut len = 1usize;
    let mut evals = 1u32;
    while len > 0 {
        let best = (0..len)
            .max_by(|&i, &j| queue[i].ub.total_cmp(&queue[j].ub))
            .unwrap_or(0);
        let node = queue[best];
        len -= 1;
        queue[best] = queue[len];
        if evals >= SEARCH_BUDGET {
            return BoundOutcome::SearchUnresolved;
        }

        let candidates = [
            (true, Axis::Carrier),
            (true, Axis::HomAlt),
            (false, Axis::Carrier),
            (false, Axis::HomAlt),
        ];
        let (mut on_a, mut axis, mut width) = (true, Axis::Carrier, f64::NEG_INFINITY);
        for (side_a, ax) in candidates {
            let region = if side_a { &node.a } else { &node.b };
            let w = split_width(region, ax, s_hi);
            if w > width {
                (on_a, axis, width) = (side_a, ax, w);
            }
        }
        if width <= MIN_SPLIT_WIDTH {
            return BoundOutcome::SearchUnresolved;
        }

        let children = split(if on_a { &node.a } else { &node.b }, axis, s_hi);
        for child in children.into_iter().flatten() {
            let (ca, cb) = if on_a {
                (child, node.b)
            } else {
                (node.a, child)
            };
            evals += 1;
            if sharp_r2(ca.centroid(), cb.centroid()) >= thr {
                return BoundOutcome::SearchReachesThreshold;
            }
            let ub = pair_bound(&ca, &cb);
            if ub >= thr || ub.is_nan() {
                queue[len] = Node { ub, a: ca, b: cb };
                len += 1;
            }
        }
    }
    BoundOutcome::SearchSkip
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ld_prune::R2BoundSkip;

    fn agg(het: u64, alt: u64, miss: u64) -> VariantAggregates {
        VariantAggregates {
            het_ct: het,
            alt_ct: alt,
            miss_ct: miss,
        }
    }

    fn sharp_r2_counts(r: [u64; 3], c: [u64; 3]) -> f64 {
        let (na, nb) = (r.iter().sum::<u64>() as f64, c.iter().sum::<u64>() as f64);
        sharp_r2(
            ((r[1] + r[2]) as f64 / na, r[2] as f64 / na),
            ((c[1] + c[2]) as f64 / nb, c[2] as f64 / nb),
        )
    }

    /// Every genotype count vector `r <= counts` with `Σr = s`.
    fn marginals(counts: [u64; 3], s: u64) -> Vec<[u64; 3]> {
        let mut out = Vec::new();
        for x in 0..=counts[0].min(s) {
            for y in 0..=counts[1].min(s - x) {
                let z = s - x - y;
                if z <= counts[2] {
                    out.push([x, y, z]);
                }
            }
        }
        out
    }

    /// Largest r² over S across every joint placement of the missing calls.
    /// For each overlap `o` of the two missing sets, |S| = N - m_a - m_b + o;
    /// each variant's marginal over S is any count vector under its own
    /// counts, any coupling is realizable, and the sharp bound is attained by
    /// an integer comonotone or countermonotone coupling.
    fn true_max_r2(a: &VariantAggregates, b: &VariantAggregates, n: u64) -> f64 {
        let counts =
            |v: &VariantAggregates| [n - v.miss_ct - v.het_ct - v.alt_ct, v.het_ct, v.alt_ct];
        let (ca, cb) = (counts(a), counts(b));
        let (ma, mb) = (a.miss_ct, b.miss_ct);
        let mut best = 0.0f64;
        for o in (ma + mb).saturating_sub(n)..=ma.min(mb) {
            let s = n + o - ma - mb;
            if s < 2 {
                continue;
            }
            let rb = marginals(cb, s);
            for r in marginals(ca, s) {
                for c in &rb {
                    best = best.max(sharp_r2_counts(r, *c));
                }
            }
        }
        best
    }

    fn variant(n: u64, max_miss: u64, raw: (u64, u64, u64)) -> VariantAggregates {
        let miss = raw.0 % (max_miss.min(n) + 1);
        let called = n - miss;
        let alt = raw.1 % (called + 1);
        let het = raw.2 % (called - alt + 1);
        agg(het, alt, miss)
    }

    const THRESHOLDS: [f64; 9] = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 0.95, 1.0];

    fn assert_never_skips_reachable(a: &VariantAggregates, b: &VariantAggregates, n: u64) {
        let truth = true_max_r2(a, b, n);
        let mut thresholds = THRESHOLDS.to_vec();
        if truth > 0.0 {
            thresholds.extend([truth, truth * (1.0 + 1e-6)]);
        }
        for t in thresholds {
            let skip = R2BoundSkip::Fast.decide(a, b, n as u32, t).is_skip();
            assert!(
                !(skip && truth >= t * (1.0 - R2_BOUND_MARGIN)),
                "fast skipped a={a:?} b={b:?} N={n} at t={t}, true max r2 = {truth}"
            );
        }
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(512))]

        /// The bound never skips a pair whose true maximum over every
        /// placement of the missing calls reaches the threshold.
        #[test]
        fn fast_never_skips_a_reachable_pair(
            n in 4u64..14,
            raw_a in (0u64..64, 0u64..64, 0u64..64),
            raw_b in (0u64..64, 0u64..64, 0u64..64),
        ) {
            let a = variant(n, (3 * n) / 4, raw_a);
            let b = variant(n, (3 * n) / 4, raw_b);
            assert_never_skips_reachable(&a, &b, n);
        }

        /// One very rare variant and very unequal missingness, so |S| ranges
        /// widely: the degeneracy cap and the hom-alt gap must use `s_hi`.
        #[test]
        fn fast_never_skips_a_reachable_pair_with_unequal_missingness(
            n in 8u64..28,
            rare in (0u64..2, 0u64..3),
            miss in (0u64..14, 0u64..3),
            swap in proptest::bool::ANY,
            raw_b in (0u64..64, 0u64..64),
        ) {
            let (mut ma, mut mb) = (miss.0 % (n / 2 + 1), miss.1);
            if swap {
                std::mem::swap(&mut ma, &mut mb);
            }
            let (alt_a, het_a) = rare;
            proptest::prop_assume!(ma + het_a + alt_a <= n);
            let a = agg(het_a, alt_a, ma);
            let called = n - mb;
            let alt_b = raw_b.0 % (called / 2 + 1);
            let het_b = raw_b.1 % (called - alt_b + 1);
            let b = agg(het_b, alt_b, mb);
            assert_never_skips_reachable(&a, &b, n);
        }
    }

    /// Every pair of count vectors at N = 6 with at least one missing call:
    /// no reachable pair is skipped, and the bound still skips a real share
    /// of the unreachable ones.
    #[test]
    fn exhaustive_small_cohort_never_skips_a_reachable_pair() {
        let n = 6u64;
        let mut variants = Vec::new();
        for miss in 0..n {
            for alt in 0..=(n - miss) {
                for het in 0..=(n - miss - alt) {
                    variants.push(agg(het, alt, miss));
                }
            }
        }
        let (mut skips, mut unreachable) = (0usize, 0usize);
        for a in &variants {
            for b in &variants {
                if a.miss_ct == 0 && b.miss_ct == 0 {
                    continue;
                }
                let truth = true_max_r2(a, b, n);
                for t in THRESHOLDS {
                    let skip = R2BoundSkip::Fast.decide(a, b, n as u32, t).is_skip();
                    let reachable = truth >= t * (1.0 - R2_BOUND_MARGIN);
                    assert!(
                        !(skip && reachable),
                        "fast skipped a={a:?} b={b:?} at t={t}, true max r2 = {truth}"
                    );
                    unreachable += usize::from(!reachable);
                    skips += usize::from(skip);
                }
            }
        }
        // Most unreachable decisions at N = 6 have almost no jointly called
        // samples and go to the kernel; this guards against a vacuous bound.
        assert!(
            skips * 20 > unreachable,
            "fast skipped only {skips} of {unreachable} unreachable decisions"
        );
    }

    /// Profiles from a large-cohort run at AoU scale (N = 294,000).
    #[test]
    fn issue_profiles_settle_as_designed() {
        let n = 294_000u32;
        let t = 0.5;
        // Structural: A has 1,770 carriers; B has 60 carriers and 1,700
        // missing calls that can all fall on A's carriers.
        let structural = bound_pair_with_missing_calls(&agg(1770, 0, 40), &agg(60, 0, 1700), n, t);
        assert!(!structural.is_skip(), "{structural:?}");
        // Common against rare with a little missingness: settled at the root.
        let common_vs_rare =
            bound_pair_with_missing_calls(&agg(52_000, 8_000, 300), &agg(898, 2, 200), n, t);
        assert_eq!(common_vs_rare, BoundOutcome::RootSkip);
    }

    #[test]
    fn point_reaching_the_threshold_goes_to_the_kernel() {
        let outcome = bound_pair_with_missing_calls(&agg(10, 0, 1), &agg(10, 0, 0), 100, 0.5);
        assert_eq!(outcome, BoundOutcome::PointReachesThreshold);
    }

    #[test]
    fn tiny_overlap_goes_to_the_kernel() {
        let outcome = bound_pair_with_missing_calls(&agg(1, 0, 5), &agg(1, 0, 4), 10, 0.95);
        assert_eq!(outcome, BoundOutcome::TinyOverlap);
        let all_missing = bound_pair_with_missing_calls(&agg(0, 0, 10), &agg(3, 0, 0), 10, 0.5);
        assert_eq!(all_missing, BoundOutcome::TinyOverlap);
    }

    #[test]
    fn tally_records_and_merges_missing_call_outcomes() {
        let mut t = BoundTally::default();
        for outcome in [
            BoundOutcome::RootSkip,
            BoundOutcome::RootSkip,
            BoundOutcome::SearchSkip,
            BoundOutcome::PointReachesThreshold,
            BoundOutcome::SearchReachesThreshold,
            BoundOutcome::SearchUnresolved,
            BoundOutcome::TinyOverlap,
            BoundOutcome::CarrierSkip,
            BoundOutcome::CarrierSkip,
            BoundOutcome::CarrierReachesThreshold,
            BoundOutcome::SharpSkip,
            BoundOutcome::Disabled,
        ] {
            t.record(outcome);
        }
        assert_eq!(t.root_skip, 2);
        assert_eq!(t.search_skip, 1);
        assert_eq!(t.point_kernel, 1);
        assert_eq!(t.search_kernel, 1);
        assert_eq!(t.unresolved_kernel, 1);
        assert_eq!(t.tiny_overlap_kernel, 1);
        assert_eq!(t.carrier_skip, 2);
        assert_eq!(t.carrier_kernel, 1);
        let mut merged = t;
        merged.merge(&t);
        assert_eq!(merged.root_skip, 4);
        assert_eq!(merged.tiny_overlap_kernel, 2);
        assert_eq!(merged.carrier_skip, 4);
        assert_eq!(merged.carrier_kernel, 2);
        assert!(t
            .to_string()
            .starts_with("missing_carrier_skip=2 missing_carrier_kernel=1 "));
    }
}
