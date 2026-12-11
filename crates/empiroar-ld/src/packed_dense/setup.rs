//! Plane packing, density gates, and the sparse bitset-missing r² path.
//!
//! Non-kernel setup for [`super`]: when to pack, how bit-planes and
//! carrier indices are built, and the sparse-carrier has-missing r²
//! path that does not run the fused popcount kernels.

use croaring::{Bitmap, Bitset};

use super::PackedPlanes;
use empiroar_core::genetic_utils::ETXRoaringGenotype;

// =====================================================================
// Public types and constants
// =====================================================================

/// Minimum `het_ct + alt_ct` for a variant to be eligible for packing.
///
/// Picked to be safely above the per-pair crossover between croaring and
/// the packed kernel: below this carrier count, croaring's array-container
/// path wins (its cost is O(carriers) while ours is O(N/64) words, fixed).
/// Also matches the existing `DENSE_HET_THRESHOLD` heuristic in
/// [`crate::ld_prune`] so we never silently disagree on what "dense" means.
pub const DENSE_PACK_THRESHOLD: u64 = 4096;

/// Combined missing-count (`m1 + m2`) at or above which a has-missing
/// pair is routed to the fused 9-term packed kernel
/// ([`calculate_r2_dense_missing`]) rather than the canonical croaring
/// has-missing path.
///
/// The fused kernel costs a fixed O(N/64) per pair (density- and
/// missing-independent), while the croaring path costs ~`O(|missings|)`
/// per the five missing-term intersections. The `ld_missing_kernel_bench`
/// microbench measured the croaring path already losing to the fused
/// kernel by ~0.5% missing (~2.2k missing samples at biobank scale) across
/// every density class. Below this threshold the missing terms are cheap,
/// but croaring still pays for its carrier-set intersections, so the
/// threshold only keeps pairs with at least one sparse carrier set on the
/// croaring path. A pair whose carrier sets are both dense
/// (`>= DENSE_PACK_THRESHOLD`) takes the fused kernel at any missing count:
/// the same microbench measured croaring 5-30x slower than fused there
/// even at 0.01-0.05% missing (see `ld_prune::kernel::fused_missing_applies`).
/// Tunable from the microbench; chosen conservatively.
pub const MISS_FUSED_THRESHOLD: u64 = 512;

/// Whether a has-missing pair's combined missing count `m1 + m2` alone
/// sends it to the fused 9-term packed kernel, whatever its carrier
/// density. See [`MISS_FUSED_THRESHOLD`].
#[inline]
pub fn use_fused_missing(m1: u64, m2: u64) -> bool {
    m1 + m2 >= MISS_FUSED_THRESHOLD
}

/// Per-variant missing count at or above which the LD-prune source builds
/// a dense croaring [`Bitset`] of the variant's `missings`
/// ([`crate::ld_prune`]). A pair with **both** sides bitset-backed and at
/// least one sparse carrier takes [`calculate_r2_bitset_missing`], which
/// computes the expensive `m12 = |miss1 ∩ miss2|` term with croaring's
/// optimized (SIMD) bitset intersection instead of its array-container
/// merge (catastrophic in the 0.5-5% missing band — see
/// [`crate::ld_prune`] notes). Below this, the missing set is small enough
/// that croaring's array intersection is already cheap, so we leave it
/// unconverted and the pair falls back to the canonical croaring path.
///
/// Set equal to [`MISS_FUSED_THRESHOLD`]: a pair where both sides clear
/// this individually also clears `use_fused_missing` jointly, so the
/// routing is self-consistent.
pub const MISS_BITSET_THRESHOLD: u64 = MISS_FUSED_THRESHOLD;

/// Whether a variant with `miss_ct` missing genotypes should have a dense
/// [`Bitset`] of its `missings` built for the bitset-missing fast path.
/// See [`MISS_BITSET_THRESHOLD`].
#[inline]
pub fn should_build_miss_bitset(miss_ct: u64) -> bool {
    miss_ct >= MISS_BITSET_THRESHOLD
}

/// Predicate the LD-prune source uses to decide whether to pack. Pure
/// function (no allocation) so the source can ask cheaply on every QC pass.
///
/// Packs any variant whose carrier count crosses
/// [`DENSE_PACK_THRESHOLD`], regardless of missingness. The four
/// packed cross-counts `hh/ha/ah/aa` are inherently missing-safe (a
/// het/alt sample cannot also be missing in the same variant), and the
/// missing-aware r²/D' math only needs five extra croaring
/// intersections that we keep on the canonical sparse path — see
/// [`calculate_r2_dense_missing`]. `miss_ct` is left in the signature
/// so callers (and counters) still have the integer at hand without
/// re-querying the bitmap.
#[inline]
pub fn should_pack(het_ct: u64, alt_ct: u64, _miss_ct: u64) -> bool {
    (het_ct + alt_ct) >= DENSE_PACK_THRESHOLD
}

/// Pack one variant's `hets` / `alt_homs` / `missings` carrier bitmaps
/// into u64 planes. Assumes (and silently filters) sample indices
/// `>= total_samples` so a malformed bitmap can never write out of bounds.
pub fn pack(g: &ETXRoaringGenotype, total_samples: u32) -> PackedPlanes {
    pack_bitmaps(&g.hets, &g.encoded_homs, &g.missings, total_samples)
}

/// Public form used both by [`pack`] and by callers that already hold
/// bitmaps without an enclosing [`ETXRoaringGenotype`] (e.g. tests).
pub fn pack_bitmaps(
    hets: &Bitmap,
    alts: &Bitmap,
    missings: &Bitmap,
    total_samples: u32,
) -> PackedPlanes {
    let words = (total_samples as usize).div_ceil(64);
    let mut het = vec![0u64; words];
    let mut alt = vec![0u64; words];
    let mut miss = vec![0u64; words];
    for s in hets.iter() {
        if s < total_samples {
            let idx = (s as usize) >> 6;
            het[idx] |= 1u64 << ((s as usize) & 63);
        }
    }
    for s in alts.iter() {
        if s < total_samples {
            let idx = (s as usize) >> 6;
            alt[idx] |= 1u64 << ((s as usize) & 63);
        }
    }
    for s in missings.iter() {
        if s < total_samples {
            let idx = (s as usize) >> 6;
            miss[idx] |= 1u64 << ((s as usize) & 63);
        }
    }
    PackedPlanes {
        het,
        alt,
        miss,
        words,
    }
}

// =====================================================================
// Bitset-missing kernel (sparse carriers, has-missing)
// =====================================================================
//
// For has-missing pairs where at least one side has SPARSE carriers, the
// full packed 9-term kernel is wasteful: it does four full-width O(N/64)
// genotype passes over het/alt planes that are ~all zeros. The cheap path
// keeps the four genotype cross-counts AND the four carrier×miss marginal
// terms on croaring (each O(|carrier|) for sparse carriers), and computes
// the ONE expensive term — `m12 = |miss1 ∩ miss2|` — with croaring's
// optimized bitset intersection (`Bitset::intersection_count`, SIMD /
// AVX2 on x86). This sidesteps croaring's pathological array-container
// `and_cardinality` on the missings sets in the realistic 0.5-5% band,
// without writing arch-specific SIMD ourselves.
//
// Bit-identical to the has-missing branch of [`calculate_r2_cached`]: the
// same nine integers feed the same `r2_from_counts` helper.

/// Pre-extracted carrier sample indices for one variant, ascending.
///
/// Built once at QC time (alongside the missings [`Bitset`]) for sparse
/// has-missing variants so the bitset-missing kernel can compute the four
/// marginal terms with a tight `Vec`/slice loop instead of croaring's FFI
/// bitmap iterator — the latter's per-element overhead erases the win
/// (microbench: ~8us with the iterator vs ~5.8us with cached indices on a
/// biobank-scale sparse pair). Only built for SPARSE variants: iterating a
/// dense carrier set would be `O(carriers)` and far worse than a packed
/// pass, so dense-carrier pairs never take this path.
#[derive(Debug, Clone)]
pub struct CarrierIndices {
    /// Heterozygous-carrier sample indices, ascending.
    pub het: Box<[u32]>,
    /// Alternate-homozygote-carrier sample indices, ascending.
    pub alt: Box<[u32]>,
}

impl CarrierIndices {
    /// Extract the carrier indices from a variant's `hets` / `encoded_homs`
    /// bitmaps. Cheap for sparse variants (the only ones this is built for).
    pub fn from_genotype(g: &ETXRoaringGenotype) -> Self {
        CarrierIndices {
            het: g.hets.iter().collect::<Vec<u32>>().into_boxed_slice(),
            alt: g
                .encoded_homs
                .iter()
                .collect::<Vec<u32>>()
                .into_boxed_slice(),
        }
    }
}

/// `popcount(carrier_indices & miss_words)` by iterating the pre-extracted
/// (sparse) carrier index slice and probing the dense missing-bitset
/// words — croaring's array∩bitset marginal pattern (iterate the small
/// side, test the bitset), but as a pure-Rust tight loop with no FFI
/// iterator overhead. `O(|carriers|)`. Carrier indices past the bitset's
/// backing words contribute zero (a sample beyond the opposite variant's
/// max missing index is, by definition, not missing there).
#[inline]
fn count_indices_in_words(idxs: &[u32], miss_words: &[u64]) -> u64 {
    let mut c: u64 = 0;
    for &s in idxs {
        let w = (s as usize) >> 6;
        if w < miss_words.len() {
            c += (miss_words[w] >> ((s as usize) & 63)) & 1;
        }
    }
    c
}

/// Compute r² for a has-missing pair where BOTH carrier sets are sparse,
/// using croaring for the genotype cross-counts, cached carrier indices
/// for the marginal terms, and a dense [`Bitset`] intersection for `m12`.
///
/// Output is bit-for-bit identical to the has-missing branch of
/// [`empiroar_core::roaring_bit_counts::calculate_r2_cached`]: every integer term
/// equals the corresponding `and_cardinality`, and the f64 plumbing is the
/// same shared `r2_from_counts` helper. `miss1`/`miss2` must be dense
/// bitset forms of `g1.missings`/`g2.missings` (via
/// [`croaring::Bitmap::to_bitset`]); `ci1`/`ci2` must be the matching
/// carrier indices. Only valid for sparse carrier sets — a dense side
/// would make the marginal loops `O(carriers)` and is routed to the fused
/// kernel instead.
#[allow(clippy::too_many_arguments)]
pub fn calculate_r2_bitset_missing(
    g1: &ETXRoaringGenotype,
    h1: u64,
    a1: u64,
    m1: u64,
    miss1: &Bitset,
    ci1: &CarrierIndices,
    g2: &ETXRoaringGenotype,
    h2: u64,
    a2: u64,
    m2: u64,
    miss2: &Bitset,
    ci2: &CarrierIndices,
    total_samples: u32,
) -> f64 {
    // The one expensive term: |miss1 ∩ miss2| via croaring's optimized
    // bitset intersection (SIMD / AVX2 on x86).
    let m12 = miss1.intersection_count(miss2) as u64;
    let union_missing = m1 + m2 - m12;
    let n_valid = (total_samples as u64).saturating_sub(union_missing);
    if n_valid < 2 {
        return 0.0;
    }
    empiroar_core::roaring_bit_counts::r2_from_counts(sparse_carrier_counts(
        n_valid, g1, h1, a1, miss1, ci1, g2, h2, a2, miss2, ci2,
    ))
}

/// Every count [`calculate_r2_bitset_missing`] needs except `m12`, with
/// `n_valid` supplied by the caller. Each term is `O(carriers)`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn sparse_carrier_counts(
    n_valid: u64,
    g1: &ETXRoaringGenotype,
    h1: u64,
    a1: u64,
    miss1: &Bitset,
    ci1: &CarrierIndices,
    g2: &ETXRoaringGenotype,
    h2: u64,
    a2: u64,
    miss2: &Bitset,
    ci2: &CarrierIndices,
) -> empiroar_core::roaring_bit_counts::LdCounts {
    // Genotype cross-counts: croaring sparse intersections (both sides
    // sparse here, so each is O(min carrier count)).
    let hh = g1.hets.and_cardinality(&g2.hets);
    let ha = g1.hets.and_cardinality(&g2.encoded_homs);
    let ah = g1.encoded_homs.and_cardinality(&g2.hets);
    let aa = g1.encoded_homs.and_cardinality(&g2.encoded_homs);

    // Marginal corrections: iterate the sparse carrier indices against the
    // opposite side's dense missing bitset words.
    let w1 = miss1.as_slice();
    let w2 = miss2.as_slice();
    let h1_m2 = count_indices_in_words(&ci1.het, w2);
    let a1_m2 = count_indices_in_words(&ci1.alt, w2);
    let h2_m1 = count_indices_in_words(&ci2.het, w1);
    let a2_m1 = count_indices_in_words(&ci2.alt, w1);

    empiroar_core::roaring_bit_counts::LdCounts {
        n_valid,
        h1_v: h1 - h1_m2,
        a1_v: a1 - a1_m2,
        h2_v: h2 - h2_m1,
        a2_v: a2 - a2_m1,
        hh,
        ha,
        ah,
        aa,
    }
}

/// Upper bound on [`calculate_r2_bitset_missing`] without its one
/// `O(N / 64)` term, `m12 = |miss1 ∩ miss2|`; see
/// [`r2_upper_bound_open_overlap`].
#[allow(clippy::too_many_arguments)]
pub fn r2_upper_bound_bitset_missing(
    g1: &ETXRoaringGenotype,
    h1: u64,
    a1: u64,
    m1: u64,
    miss1: &Bitset,
    ci1: &CarrierIndices,
    g2: &ETXRoaringGenotype,
    h2: u64,
    a2: u64,
    m2: u64,
    miss2: &Bitset,
    ci2: &CarrierIndices,
    total_samples: u32,
) -> Option<f64> {
    let (n_lo, n_hi) = open_overlap_range(m1, m2, total_samples)?;
    r2_upper_bound_open_overlap(
        sparse_carrier_counts(n_lo, g1, h1, a1, miss1, ci1, g2, h2, a2, miss2, ci2),
        n_hi,
    )
}

/// [`r2_upper_bound_bitset_missing`] for variants without a missing bitset:
/// the same counts from croaring intersections, each `O(carriers)` against
/// the other variant's missing set.
#[allow(clippy::too_many_arguments)]
pub fn r2_upper_bound_sparse_missing(
    g1: &ETXRoaringGenotype,
    h1: u64,
    a1: u64,
    m1: u64,
    g2: &ETXRoaringGenotype,
    h2: u64,
    a2: u64,
    m2: u64,
    total_samples: u32,
) -> Option<f64> {
    let (n_lo, n_hi) = open_overlap_range(m1, m2, total_samples)?;
    r2_upper_bound_open_overlap(
        empiroar_core::roaring_bit_counts::LdCounts {
            n_valid: n_lo,
            h1_v: h1 - g1.hets.and_cardinality(&g2.missings),
            a1_v: a1 - g1.encoded_homs.and_cardinality(&g2.missings),
            h2_v: h2 - g2.hets.and_cardinality(&g1.missings),
            a2_v: a2 - g2.encoded_homs.and_cardinality(&g1.missings),
            hh: g1.hets.and_cardinality(&g2.hets),
            ha: g1.hets.and_cardinality(&g2.encoded_homs),
            ah: g1.encoded_homs.and_cardinality(&g2.hets),
            aa: g1.encoded_homs.and_cardinality(&g2.encoded_homs),
        },
        n_hi,
    )
}

/// `n_valid` over the feasible `m12` in `[max(0, m1 + m2 - N), min(m1, m2)]`;
/// `None` when the low end has fewer than two samples.
#[inline]
fn open_overlap_range(m1: u64, m2: u64, total_samples: u32) -> Option<(u64, u64)> {
    let n = total_samples as u64;
    let n_lo = n.saturating_sub(m1 + m2);
    (n_lo >= 2).then(|| (n_lo, n.saturating_sub(m1.max(m2))))
}

/// Upper bound on `r2_from_counts` over `n_valid` in `[c.n_valid, n_hi]`,
/// every other count in `c` exact. With those counts fixed, the covariance
/// numerator `(n·sxy - sx·sy)²` is convex in `n` and peaks at an end of the
/// range; each variance factor `n·sxx - sx²` grows with `n` and is smallest
/// at the low end. `None` when a variance is zero at the low end, which the
/// kernel settles.
#[inline]
fn r2_upper_bound_open_overlap(
    c: empiroar_core::roaring_bit_counts::LdCounts,
    n_hi: u64,
) -> Option<f64> {
    let n_lo = c.n_valid;
    let sx = (c.h1_v + 2 * c.a1_v) as f64;
    let sxx = (c.h1_v + 4 * c.a1_v) as f64;
    let sy = (c.h2_v + 2 * c.a2_v) as f64;
    let syy = (c.h2_v + 4 * c.a2_v) as f64;
    let sxy = (c.hh + 2 * c.ha + 2 * c.ah + 4 * c.aa) as f64;
    let (lo, hi) = (n_lo as f64, n_hi as f64);
    let var_x = lo * sxx - sx * sx;
    let var_y = lo * syy - sy * sy;
    if !(var_x > 0.0 && var_y > 0.0) {
        return None;
    }
    let cov_lo = lo * sxy - sx * sy;
    let cov_hi = hi * sxy - sx * sy;
    Some((cov_lo * cov_lo).max(cov_hi * cov_hi) / (var_x * var_y))
}
