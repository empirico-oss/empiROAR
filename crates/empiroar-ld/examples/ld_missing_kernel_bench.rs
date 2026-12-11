//! Missing-data LD r² kernel microbenchmark — the decision probe for
//! "how should we accelerate has-missing pairs?".
//!
//! ## Why this exists
//!
//! The committed `MEGATABLE_first10k_missing` benchmark showed that with
//! widespread missingness empiroar's per-pair cost explodes (~97× on
//! greedy/count) and the existing "hybrid dense" path does not help. The
//! root cause (see the investigation notes) is the **has-missing branch**
//! of [`calculate_r2_cached`]: it computes FIVE croaring intersections
//! against the per-variant `missings` bitmap *per pair*
//! (`m12`, `het1∩miss2`, `alt1∩miss2`, `het2∩miss1`, `alt2∩miss1`).
//! When missingness is widespread, `missings` is the densest bitmap in
//! the computation, so those five intersections dominate — and they hit
//! EVERY pair, not just dense×dense ones.
//!
//! ## Hypothesis under test
//!
//! A **third packed bit-plane** (`miss` alongside `het`/`alt`) lets us
//! compute all NINE integer terms (the four cross-counts AND the five
//! missing terms) in a single fused popcount-AND pass over `Vec<u64>`
//! words — O(N/64), independent of carrier density and missing rate.
//! For widespread missingness this should beat the roaring path for ALL
//! density classes, not just dense×dense.
//!
//! ## What's measured
//!
//! - **K0 (oracle / production):** [`calculate_r2_cached`] has-missing
//!   branch (5 roaring intersections + 4 roaring cross-counts).
//! - **K1 (scalar 3-plane fused):** one pass over six word arrays
//!   (`het1/alt1/miss1/het2/alt2/miss2`) with nine `count_ones()`
//!   accumulators; identical f64 formula as K0.
//! - **K2 (aarch64 NEON 3-plane fused):** same nine AND-popcounts via
//!   `vandq_u8 + vcntq_u8 + vpadalq_u8`.
//!
//! Swept across the **carrier-density × missing-rate** matrix so the
//! output directly shows the break-even missing rate where the fused
//! kernel overtakes roaring, separately for sparse / medium / dense
//! variants. This is the data that decides:
//!   - whether to build the 3-plane kernel at all (does it win at
//!     realistic WGS missing rates?), and
//!   - whether it must pack ALL variants or only dense ones (does it win
//!     for sparse variants too once missingness is present?).
//!
//! Correctness gate: every timed kernel is validated bit-identical (via
//! `f64::to_bits`) to K0 across the whole matrix + corner cases BEFORE
//! any timing is trusted; the bench panics otherwise.
//!
//! Run with:
//!   cargo run --release -p empiroar --example ld_missing_kernel_bench

use std::hint::black_box;
use std::time::Instant;

use croaring::{Bitmap, Bitset};
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::roaring_bit_counts::calculate_r2_cached;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Benchmark sample count, at biobank scale.
/// Deliberately not a multiple of 64 — exercises the partial-tail-word
/// path in both kernels.
const N_SAMPLES: u32 = 500_000;

// =====================================================================
// Packed bit-plane representation (three planes: het / alt / miss)
// =====================================================================

/// Packed `hets`/`alt_homs`/`missings` as dense `Vec<u64>` bit-planes.
///
/// `het[i >> 6] & (1 << (i & 63)) != 0` iff sample `i` is a het, and
/// likewise for `alt` and `miss`. Within ONE variant the three planes
/// are mutually exclusive (a sample is at most one of het/alt/miss);
/// across two variants they can overlap arbitrarily (e.g. het in
/// variant 1, missing in variant 2 — exactly the `het1∩miss2` term).
/// Trailing bits past `N_SAMPLES` are zero in all planes, so full-word
/// ANDs over the whole vector are correct without tail masking.
struct Packed3 {
    het: Vec<u64>,
    alt: Vec<u64>,
    miss: Vec<u64>,
}

impl Packed3 {
    fn from_genotype(g: &ETXRoaringGenotype, total_samples: u32) -> Self {
        let words = ((total_samples as usize) + 63) / 64;
        let mut het = vec![0u64; words];
        let mut alt = vec![0u64; words];
        let mut miss = vec![0u64; words];
        for s in g.hets.iter() {
            if s < total_samples {
                het[(s as usize) >> 6] |= 1u64 << ((s as usize) & 63);
            }
        }
        for s in g.encoded_homs.iter() {
            if s < total_samples {
                alt[(s as usize) >> 6] |= 1u64 << ((s as usize) & 63);
            }
        }
        for s in g.missings.iter() {
            if s < total_samples {
                miss[(s as usize) >> 6] |= 1u64 << ((s as usize) & 63);
            }
        }
        Packed3 { het, alt, miss }
    }

    fn words(&self) -> usize {
        self.het.len()
    }
}

/// Two-plane 2-bit genotype encoding (PLINK-style), the bandwidth probe.
///
/// Each sample is encoded in two bit-planes with the het/alt/miss sets
/// mutually exclusive within a variant:
///   ref  = (p0=0, p1=0)
///   het  = (p0=1, p1=0)
///   alt  = (p0=0, p1=1)
///   miss = (p0=1, p1=1)
/// so `p0 = het | miss` and `p1 = alt | miss`, and conversely
///   het = p0 & !p1,  alt = !p0 & p1,  miss = p0 & p1.
/// This loads **4 planes/pair** instead of the 3-plane layout's 6 — the
/// direct test of whether the fused kernel is bandwidth-bound on plane
/// loads (if so, K6 should beat the full 9-term K2 despite doing MORE
/// ALU work to re-derive het/alt/miss per word).
struct Packed2 {
    p0: Vec<u64>,
    p1: Vec<u64>,
}

impl Packed2 {
    fn from_packed3(p: &Packed3) -> Self {
        let words = p.het.len();
        let mut p0 = vec![0u64; words];
        let mut p1 = vec![0u64; words];
        for i in 0..words {
            p0[i] = p.het[i] | p.miss[i];
            p1[i] = p.alt[i] | p.miss[i];
        }
        Packed2 { p0, p1 }
    }

    // Only used by the aarch64 NEON kernel below; dead on other targets.
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    fn words(&self) -> usize {
        self.p0.len()
    }
}

/// The nine integer terms the has-missing r² formula consumes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Counts9 {
    hh: u64,
    ha: u64,
    ah: u64,
    aa: u64,
    m12: u64,
    h1_m2: u64,
    a1_m2: u64,
    h2_m1: u64,
    a2_m1: u64,
}

// =====================================================================
// Shared f64 formula — verbatim transcription of the has-missing branch
// of calculate_r2_cached + r2_from_counts.
// =====================================================================

/// Convert the nine integer terms + per-variant cached cardinalities
/// into r², byte-for-byte identical to the has-missing branch of
/// [`calculate_r2_cached`](empiroar_core::roaring_bit_counts::calculate_r2_cached).
/// The whole point is to keep this arithmetic identical so the ONLY
/// variable is HOW we produced the nine integers.
#[allow(non_snake_case)]
#[allow(clippy::too_many_arguments)]
#[inline]
fn r2_missing_from_counts(
    c: Counts9,
    h1: u64,
    a1: u64,
    m1: u64,
    h2: u64,
    a2: u64,
    m2: u64,
    total_samples: u32,
) -> f64 {
    let union_missing = m1 + m2 - c.m12;
    let n_valid = total_samples as u64 - union_missing;
    if n_valid < 2 {
        return 0.0;
    }
    let h1_v = (h1 - c.h1_m2) as f64;
    let a1_v = (a1 - c.a1_m2) as f64;
    let h2_v = (h2 - c.h2_m1) as f64;
    let a2_v = (a2 - c.a2_m1) as f64;
    let n = n_valid as f64;

    let sx = h1_v + 2.0 * a1_v;
    let sxx = h1_v + 4.0 * a1_v;
    let sy = h2_v + 2.0 * a2_v;
    let syy = h2_v + 4.0 * a2_v;
    let sxy = (c.hh as f64) + 2.0 * (c.ha as f64) + 2.0 * (c.ah as f64) + 4.0 * (c.aa as f64);

    let cov_n = n * sxy - sx * sy;
    let var_x_n = n * sxx - sx * sx;
    let var_y_n = n * syy - sy * sy;
    let denom = var_x_n * var_y_n;

    if denom > 0.0 {
        ((cov_n * cov_n) / denom).min(1.0)
    } else {
        0.0
    }
}

// =====================================================================
// K1 — scalar fused 9-accumulator popcount-AND over three planes
// =====================================================================

#[inline]
fn counts9_scalar(p1: &Packed3, p2: &Packed3) -> Counts9 {
    debug_assert_eq!(p1.words(), p2.words());
    let h1 = p1.het.as_slice();
    let a1 = p1.alt.as_slice();
    let m1 = p1.miss.as_slice();
    let h2 = p2.het.as_slice();
    let a2 = p2.alt.as_slice();
    let m2 = p2.miss.as_slice();
    let words = h1.len();

    let mut hh: u64 = 0;
    let mut ha: u64 = 0;
    let mut ah: u64 = 0;
    let mut aa: u64 = 0;
    let mut m12: u64 = 0;
    let mut h1_m2: u64 = 0;
    let mut a1_m2: u64 = 0;
    let mut h2_m1: u64 = 0;
    let mut a2_m1: u64 = 0;

    for i in 0..words {
        let h1i = h1[i];
        let a1i = a1[i];
        let m1i = m1[i];
        let h2i = h2[i];
        let a2i = a2[i];
        let m2i = m2[i];
        hh += (h1i & h2i).count_ones() as u64;
        ha += (h1i & a2i).count_ones() as u64;
        ah += (a1i & h2i).count_ones() as u64;
        aa += (a1i & a2i).count_ones() as u64;
        m12 += (m1i & m2i).count_ones() as u64;
        h1_m2 += (h1i & m2i).count_ones() as u64;
        a1_m2 += (a1i & m2i).count_ones() as u64;
        h2_m1 += (h2i & m1i).count_ones() as u64;
        a2_m1 += (a2i & m1i).count_ones() as u64;
    }
    Counts9 {
        hh,
        ha,
        ah,
        aa,
        m12,
        h1_m2,
        a1_m2,
        h2_m1,
        a2_m1,
    }
}

fn r2_missing_scalar(
    p1: &Packed3,
    aggs1: (u64, u64, u64),
    p2: &Packed3,
    aggs2: (u64, u64, u64),
    total_samples: u32,
) -> f64 {
    let c = counts9_scalar(p1, p2);
    let (h1, a1, m1) = aggs1;
    let (h2, a2, m2) = aggs2;
    r2_missing_from_counts(c, h1, a1, m1, h2, a2, m2, total_samples)
}

// =====================================================================
// K2 — aarch64 NEON fused 9-accumulator popcount-AND
// =====================================================================
//
// Process 16 bytes (= 2 u64 words) per iteration. For each of the nine
// AND-products: vcntq_u8 (per-byte popcount in [0,8]) then widen-pair-
// accumulate into a uint16x8_t with vpadalq_u8.
//
// Overflow: each vpadalq_u8 adds ≤ 8+8 = 16 per lane. words≈7069 →
// bytes≈56552 → chunks≈3534 → ≤ 56,544 per lane < 65,535 (u16 safe).
// vaddlvq_u16 returns u32 = sum of 8 lanes ≤ ~452k < 2^32.

#[cfg(target_arch = "aarch64")]
#[inline]
fn counts9_neon(p1: &Packed3, p2: &Packed3) -> Counts9 {
    use std::arch::aarch64::{
        uint16x8_t, vaddlvq_u16, vandq_u8, vcntq_u8, vdupq_n_u16, vld1q_u8, vpadalq_u8,
    };

    debug_assert_eq!(p1.words(), p2.words());
    let words = p1.words();
    let bytes = words * 8;
    let chunks = bytes / 16;
    let tail_words = words - chunks * 2;

    let p_h1 = p1.het.as_ptr() as *const u8;
    let p_a1 = p1.alt.as_ptr() as *const u8;
    let p_m1 = p1.miss.as_ptr() as *const u8;
    let p_h2 = p2.het.as_ptr() as *const u8;
    let p_a2 = p2.alt.as_ptr() as *const u8;
    let p_m2 = p2.miss.as_ptr() as *const u8;

    let mut acc_hh: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_ha: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_ah: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_aa: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_m12: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_h1m2: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_a1m2: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_h2m1: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_a2m1: uint16x8_t = unsafe { vdupq_n_u16(0) };

    unsafe {
        let mut off = 0isize;
        for _ in 0..chunks {
            let vh1 = vld1q_u8(p_h1.offset(off));
            let va1 = vld1q_u8(p_a1.offset(off));
            let vm1 = vld1q_u8(p_m1.offset(off));
            let vh2 = vld1q_u8(p_h2.offset(off));
            let va2 = vld1q_u8(p_a2.offset(off));
            let vm2 = vld1q_u8(p_m2.offset(off));

            acc_hh = vpadalq_u8(acc_hh, vcntq_u8(vandq_u8(vh1, vh2)));
            acc_ha = vpadalq_u8(acc_ha, vcntq_u8(vandq_u8(vh1, va2)));
            acc_ah = vpadalq_u8(acc_ah, vcntq_u8(vandq_u8(va1, vh2)));
            acc_aa = vpadalq_u8(acc_aa, vcntq_u8(vandq_u8(va1, va2)));
            acc_m12 = vpadalq_u8(acc_m12, vcntq_u8(vandq_u8(vm1, vm2)));
            acc_h1m2 = vpadalq_u8(acc_h1m2, vcntq_u8(vandq_u8(vh1, vm2)));
            acc_a1m2 = vpadalq_u8(acc_a1m2, vcntq_u8(vandq_u8(va1, vm2)));
            acc_h2m1 = vpadalq_u8(acc_h2m1, vcntq_u8(vandq_u8(vh2, vm1)));
            acc_a2m1 = vpadalq_u8(acc_a2m1, vcntq_u8(vandq_u8(va2, vm1)));

            off += 16;
        }
    }

    let mut hh = unsafe { vaddlvq_u16(acc_hh) } as u64;
    let mut ha = unsafe { vaddlvq_u16(acc_ha) } as u64;
    let mut ah = unsafe { vaddlvq_u16(acc_ah) } as u64;
    let mut aa = unsafe { vaddlvq_u16(acc_aa) } as u64;
    let mut m12 = unsafe { vaddlvq_u16(acc_m12) } as u64;
    let mut h1_m2 = unsafe { vaddlvq_u16(acc_h1m2) } as u64;
    let mut a1_m2 = unsafe { vaddlvq_u16(acc_a1m2) } as u64;
    let mut h2_m1 = unsafe { vaddlvq_u16(acc_h2m1) } as u64;
    let mut a2_m1 = unsafe { vaddlvq_u16(acc_a2m1) } as u64;

    if tail_words > 0 {
        let i = words - 1;
        let h1i = p1.het[i];
        let a1i = p1.alt[i];
        let m1i = p1.miss[i];
        let h2i = p2.het[i];
        let a2i = p2.alt[i];
        let m2i = p2.miss[i];
        hh += (h1i & h2i).count_ones() as u64;
        ha += (h1i & a2i).count_ones() as u64;
        ah += (a1i & h2i).count_ones() as u64;
        aa += (a1i & a2i).count_ones() as u64;
        m12 += (m1i & m2i).count_ones() as u64;
        h1_m2 += (h1i & m2i).count_ones() as u64;
        a1_m2 += (a1i & m2i).count_ones() as u64;
        h2_m1 += (h2i & m1i).count_ones() as u64;
        a2_m1 += (a2i & m1i).count_ones() as u64;
    }

    Counts9 {
        hh,
        ha,
        ah,
        aa,
        m12,
        h1_m2,
        a1_m2,
        h2_m1,
        a2_m1,
    }
}

#[cfg(target_arch = "aarch64")]
fn r2_missing_neon(
    p1: &Packed3,
    aggs1: (u64, u64, u64),
    p2: &Packed3,
    aggs2: (u64, u64, u64),
    total_samples: u32,
) -> f64 {
    let c = counts9_neon(p1, p2);
    let (h1, a1, m1) = aggs1;
    let (h2, a2, m2) = aggs2;
    r2_missing_from_counts(c, h1, a1, m1, h2, a2, m2, total_samples)
}

// =====================================================================
// K3 — "sparse split": croaring for the 8 sparse-cheap terms + a packed
// single-plane m12.
// =====================================================================
//
// Hypothesis: for SPARSE-carrier has-missing pairs (the bulk of the
// prune scan), the 9-term fused kernel is overkill. The four genotype
// cross-counts (hh/ha/ah/aa) and the four carrier×miss terms
// (h1_m2/a1_m2/h2_m1/a2_m1) are cheap on croaring when carriers are
// sparse — each is `O(min(|carrier|, |miss|))` and the carrier side is
// tiny. The ONLY term croaring is bad at is `m12 = miss1 ∩ miss2` (two
// dense ~N·miss% bitmaps). So compute the 8 cheap terms on croaring and
// JUST `m12` with a single-plane packed popcount-AND (1 AND/word instead
// of 9). This streams 2 planes (2·56KB) instead of 6, which also matters
// under the memory-bandwidth pressure of the parallel engine.

/// Single-plane packed `m12 = popcount(miss1 & miss2)`, scalar.
/// (Used on non-aarch64; `counts9_split` prefers `m12_neon` when present.)
#[inline]
#[allow(dead_code)]
fn m12_scalar(p1: &Packed3, p2: &Packed3) -> u64 {
    let m1 = p1.miss.as_slice();
    let m2 = p2.miss.as_slice();
    let mut m12: u64 = 0;
    for i in 0..m1.len() {
        m12 += (m1[i] & m2[i]).count_ones() as u64;
    }
    m12
}

/// Single-plane packed `m12`, aarch64 NEON.
#[cfg(target_arch = "aarch64")]
#[inline]
fn m12_neon(p1: &Packed3, p2: &Packed3) -> u64 {
    use std::arch::aarch64::{
        uint16x8_t, vaddlvq_u16, vandq_u8, vcntq_u8, vdupq_n_u16, vld1q_u8, vpadalq_u8,
    };
    let words = p1.words();
    let bytes = words * 8;
    let chunks = bytes / 16;
    let tail_words = words - chunks * 2;
    let p_m1 = p1.miss.as_ptr() as *const u8;
    let p_m2 = p2.miss.as_ptr() as *const u8;
    let mut acc: uint16x8_t = unsafe { vdupq_n_u16(0) };
    unsafe {
        let mut off = 0isize;
        for _ in 0..chunks {
            let vm1 = vld1q_u8(p_m1.offset(off));
            let vm2 = vld1q_u8(p_m2.offset(off));
            acc = vpadalq_u8(acc, vcntq_u8(vandq_u8(vm1, vm2)));
            off += 16;
        }
    }
    let mut m12 = unsafe { vaddlvq_u16(acc) } as u64;
    if tail_words > 0 {
        let i = words - 1;
        m12 += (p1.miss[i] & p2.miss[i]).count_ones() as u64;
    }
    m12
}

/// K3 nine terms: m12 packed (best available backend), the other eight
/// via croaring on the sparse carrier/missing bitmaps.
fn counts9_split(a: &Variant, b: &Variant) -> Counts9 {
    let g1 = &a.geno;
    let g2 = &b.geno;
    #[cfg(target_arch = "aarch64")]
    let m12 = m12_neon(&a.packed, &b.packed);
    #[cfg(not(target_arch = "aarch64"))]
    let m12 = m12_scalar(&a.packed, &b.packed);
    Counts9 {
        hh: g1.hets.and_cardinality(&g2.hets),
        ha: g1.hets.and_cardinality(&g2.encoded_homs),
        ah: g1.encoded_homs.and_cardinality(&g2.hets),
        aa: g1.encoded_homs.and_cardinality(&g2.encoded_homs),
        m12,
        h1_m2: g1.hets.and_cardinality(&g2.missings),
        a1_m2: g1.encoded_homs.and_cardinality(&g2.missings),
        h2_m1: g2.hets.and_cardinality(&g1.missings),
        a2_m1: g2.encoded_homs.and_cardinality(&g1.missings),
    }
}

fn r2_missing_split(a: &Variant, b: &Variant, total_samples: u32) -> f64 {
    let c = counts9_split(a, b);
    let (h1, a1, m1) = a.aggs();
    let (h2, a2, m2) = b.aggs();
    r2_missing_from_counts(c, h1, a1, m1, h2, a2, m2, total_samples)
}

// =====================================================================
// K4 — "carrier-iterated split": croaring for the 4 genotype cross-counts
// (cheap when carriers are sparse), packed single-plane m12, and the four
// carrier×miss marginal terms computed by iterating the SPARSE carrier
// indices against the opposite side's packed miss plane (one bit-test per
// carrier — O(|carrier|), avoiding croaring's slow array-container
// `missings` intersections that sink K0/K3).
// =====================================================================

/// `popcount(carrier & miss_plane)` by iterating the carrier bitmap's set
/// indices and probing the packed miss plane. O(|carrier|) bit-tests;
/// wins over croaring `and_cardinality` exactly when the carrier side is
/// small but the `missings` side is an expensive array container.
#[inline]
fn count_carriers_in_miss_plane(carriers: &Bitmap, miss_plane: &[u64]) -> u64 {
    let mut c: u64 = 0;
    for s in carriers.iter() {
        let w = (s as usize) >> 6;
        // Carriers and miss are within [0, N_SAMPLES); the plane has a
        // word for every sample, so `w` is always in bounds.
        c += (miss_plane[w] >> ((s as usize) & 63)) & 1;
    }
    c
}

fn counts9_k4(a: &Variant, b: &Variant) -> Counts9 {
    let g1 = &a.geno;
    let g2 = &b.geno;
    #[cfg(target_arch = "aarch64")]
    let m12 = m12_neon(&a.packed, &b.packed);
    #[cfg(not(target_arch = "aarch64"))]
    let m12 = m12_scalar(&a.packed, &b.packed);
    Counts9 {
        hh: g1.hets.and_cardinality(&g2.hets),
        ha: g1.hets.and_cardinality(&g2.encoded_homs),
        ah: g1.encoded_homs.and_cardinality(&g2.hets),
        aa: g1.encoded_homs.and_cardinality(&g2.encoded_homs),
        m12,
        h1_m2: count_carriers_in_miss_plane(&g1.hets, &b.packed.miss),
        a1_m2: count_carriers_in_miss_plane(&g1.encoded_homs, &b.packed.miss),
        h2_m1: count_carriers_in_miss_plane(&g2.hets, &a.packed.miss),
        a2_m1: count_carriers_in_miss_plane(&g2.encoded_homs, &a.packed.miss),
    }
}

fn r2_missing_k4(a: &Variant, b: &Variant, total_samples: u32) -> f64 {
    let c = counts9_k4(a, b);
    let (h1, a1, m1) = a.aggs();
    let (h2, a2, m2) = b.aggs();
    r2_missing_from_counts(c, h1, a1, m1, h2, a2, m2, total_samples)
}

// =====================================================================
// K5 — "miss-only fused split": croaring for the 4 genotype cross-counts,
// and the FIVE missing terms (m12 + four marginals) in one fused packed
// pass over the six planes — 5 AND-popcounts/word instead of the full
// kernel's 9. The four genotype passes of the full fused kernel are pure
// waste for sparse carriers (their het/alt planes are ~all zeros), so we
// drop them and let croaring count the (tiny) genotype overlaps instead.
// =====================================================================

/// Five missing terms `(m12, h1_m2, a1_m2, h2_m1, a2_m1)` in one fused
/// pass. Same overflow bound as `counts9_neon` (≤16/lane/chunk, u16-safe).
#[cfg(target_arch = "aarch64")]
#[inline]
fn counts5_miss_neon(p1: &Packed3, p2: &Packed3) -> (u64, u64, u64, u64, u64) {
    use std::arch::aarch64::{
        uint16x8_t, vaddlvq_u16, vandq_u8, vcntq_u8, vdupq_n_u16, vld1q_u8, vpadalq_u8,
    };
    let words = p1.words();
    let bytes = words * 8;
    let chunks = bytes / 16;
    let tail_words = words - chunks * 2;

    let p_h1 = p1.het.as_ptr() as *const u8;
    let p_a1 = p1.alt.as_ptr() as *const u8;
    let p_m1 = p1.miss.as_ptr() as *const u8;
    let p_h2 = p2.het.as_ptr() as *const u8;
    let p_a2 = p2.alt.as_ptr() as *const u8;
    let p_m2 = p2.miss.as_ptr() as *const u8;

    let mut acc_m12: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_h1m2: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_a1m2: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_h2m1: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_a2m1: uint16x8_t = unsafe { vdupq_n_u16(0) };

    unsafe {
        let mut off = 0isize;
        for _ in 0..chunks {
            let vh1 = vld1q_u8(p_h1.offset(off));
            let va1 = vld1q_u8(p_a1.offset(off));
            let vm1 = vld1q_u8(p_m1.offset(off));
            let vh2 = vld1q_u8(p_h2.offset(off));
            let va2 = vld1q_u8(p_a2.offset(off));
            let vm2 = vld1q_u8(p_m2.offset(off));

            acc_m12 = vpadalq_u8(acc_m12, vcntq_u8(vandq_u8(vm1, vm2)));
            acc_h1m2 = vpadalq_u8(acc_h1m2, vcntq_u8(vandq_u8(vh1, vm2)));
            acc_a1m2 = vpadalq_u8(acc_a1m2, vcntq_u8(vandq_u8(va1, vm2)));
            acc_h2m1 = vpadalq_u8(acc_h2m1, vcntq_u8(vandq_u8(vh2, vm1)));
            acc_a2m1 = vpadalq_u8(acc_a2m1, vcntq_u8(vandq_u8(va2, vm1)));

            off += 16;
        }
    }

    let mut m12 = unsafe { vaddlvq_u16(acc_m12) } as u64;
    let mut h1_m2 = unsafe { vaddlvq_u16(acc_h1m2) } as u64;
    let mut a1_m2 = unsafe { vaddlvq_u16(acc_a1m2) } as u64;
    let mut h2_m1 = unsafe { vaddlvq_u16(acc_h2m1) } as u64;
    let mut a2_m1 = unsafe { vaddlvq_u16(acc_a2m1) } as u64;

    if tail_words > 0 {
        let i = words - 1;
        let h1i = p1.het[i];
        let a1i = p1.alt[i];
        let m1i = p1.miss[i];
        let h2i = p2.het[i];
        let a2i = p2.alt[i];
        let m2i = p2.miss[i];
        m12 += (m1i & m2i).count_ones() as u64;
        h1_m2 += (h1i & m2i).count_ones() as u64;
        a1_m2 += (a1i & m2i).count_ones() as u64;
        h2_m1 += (h2i & m1i).count_ones() as u64;
        a2_m1 += (a2i & m1i).count_ones() as u64;
    }
    (m12, h1_m2, a1_m2, h2_m1, a2_m1)
}

/// Scalar fallback for the five missing terms (non-aarch64).
#[inline]
#[allow(dead_code)]
fn counts5_miss_scalar(p1: &Packed3, p2: &Packed3) -> (u64, u64, u64, u64, u64) {
    let h1 = p1.het.as_slice();
    let a1 = p1.alt.as_slice();
    let m1 = p1.miss.as_slice();
    let h2 = p2.het.as_slice();
    let a2 = p2.alt.as_slice();
    let m2 = p2.miss.as_slice();
    let (mut m12, mut h1_m2, mut a1_m2, mut h2_m1, mut a2_m1) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for i in 0..h1.len() {
        m12 += (m1[i] & m2[i]).count_ones() as u64;
        h1_m2 += (h1[i] & m2[i]).count_ones() as u64;
        a1_m2 += (a1[i] & m2[i]).count_ones() as u64;
        h2_m1 += (h2[i] & m1[i]).count_ones() as u64;
        a2_m1 += (a2[i] & m1[i]).count_ones() as u64;
    }
    (m12, h1_m2, a1_m2, h2_m1, a2_m1)
}

fn counts9_k5(a: &Variant, b: &Variant) -> Counts9 {
    let g1 = &a.geno;
    let g2 = &b.geno;
    #[cfg(target_arch = "aarch64")]
    let (m12, h1_m2, a1_m2, h2_m1, a2_m1) = counts5_miss_neon(&a.packed, &b.packed);
    #[cfg(not(target_arch = "aarch64"))]
    let (m12, h1_m2, a1_m2, h2_m1, a2_m1) = counts5_miss_scalar(&a.packed, &b.packed);
    Counts9 {
        hh: g1.hets.and_cardinality(&g2.hets),
        ha: g1.hets.and_cardinality(&g2.encoded_homs),
        ah: g1.encoded_homs.and_cardinality(&g2.hets),
        aa: g1.encoded_homs.and_cardinality(&g2.encoded_homs),
        m12,
        h1_m2,
        a1_m2,
        h2_m1,
        a2_m1,
    }
}

fn r2_missing_k5(a: &Variant, b: &Variant, total_samples: u32) -> f64 {
    let c = counts9_k5(a, b);
    let (h1, a1, m1) = a.aggs();
    let (h2, a2, m2) = b.aggs();
    r2_missing_from_counts(c, h1, a1, m1, h2, a2, m2, total_samples)
}

// =====================================================================
// K6 — 2-bit / two-plane fused kernel (the bandwidth probe).
// =====================================================================
//
// Computes all NINE integer terms from only FOUR loaded planes
// (p0_1/p1_1/p0_2/p1_2) by re-deriving het/alt/miss per word with
// bitwise ops. This does MORE ALU work than K2 (9 ANDs + the
// het/alt/miss derivations) but loads 2/3 of the bytes. If K6 < K2 the
// kernel is bandwidth-bound and a 2-bit production representation is the
// win; if K6 >= K2 the cost is in the popcount/accumulate compute.

/// Scalar reference (used for validation and on non-aarch64).
fn counts9_2bit_scalar(q1: &Packed2, q2: &Packed2) -> Counts9 {
    let p0_1 = q1.p0.as_slice();
    let p1_1 = q1.p1.as_slice();
    let p0_2 = q2.p0.as_slice();
    let p1_2 = q2.p1.as_slice();
    let words = p0_1.len();
    let (mut hh, mut ha, mut ah, mut aa) = (0u64, 0u64, 0u64, 0u64);
    let (mut m12, mut h1_m2, mut a1_m2, mut h2_m1, mut a2_m1) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for i in 0..words {
        let x0 = p0_1[i];
        let x1 = p1_1[i];
        let y0 = p0_2[i];
        let y1 = p1_2[i];
        let het1 = x0 & !x1;
        let alt1 = !x0 & x1;
        let miss1 = x0 & x1;
        let het2 = y0 & !y1;
        let alt2 = !y0 & y1;
        let miss2 = y0 & y1;
        hh += (het1 & het2).count_ones() as u64;
        ha += (het1 & alt2).count_ones() as u64;
        ah += (alt1 & het2).count_ones() as u64;
        aa += (alt1 & alt2).count_ones() as u64;
        m12 += (miss1 & miss2).count_ones() as u64;
        h1_m2 += (het1 & miss2).count_ones() as u64;
        a1_m2 += (alt1 & miss2).count_ones() as u64;
        h2_m1 += (het2 & miss1).count_ones() as u64;
        a2_m1 += (alt2 & miss1).count_ones() as u64;
    }
    Counts9 {
        hh,
        ha,
        ah,
        aa,
        m12,
        h1_m2,
        a1_m2,
        h2_m1,
        a2_m1,
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn counts9_2bit_neon(q1: &Packed2, q2: &Packed2) -> Counts9 {
    use std::arch::aarch64::{
        uint16x8_t, vaddlvq_u16, vandq_u8, vbicq_u8, vcntq_u8, vdupq_n_u16, vld1q_u8, vpadalq_u8,
    };
    let words = q1.words();
    let bytes = words * 8;
    let chunks = bytes / 16;
    let tail_words = words - chunks * 2;

    let p_x0 = q1.p0.as_ptr() as *const u8;
    let p_x1 = q1.p1.as_ptr() as *const u8;
    let p_y0 = q2.p0.as_ptr() as *const u8;
    let p_y1 = q2.p1.as_ptr() as *const u8;

    let mut acc_hh: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_ha: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_ah: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_aa: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_m12: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_h1m2: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_a1m2: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_h2m1: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_a2m1: uint16x8_t = unsafe { vdupq_n_u16(0) };

    unsafe {
        let mut off = 0isize;
        for _ in 0..chunks {
            let x0 = vld1q_u8(p_x0.offset(off));
            let x1 = vld1q_u8(p_x1.offset(off));
            let y0 = vld1q_u8(p_y0.offset(off));
            let y1 = vld1q_u8(p_y1.offset(off));

            // het = p0 & ~p1  -> vbicq_u8(p0, p1)
            // alt = ~p0 & p1  -> vbicq_u8(p1, p0)
            // miss = p0 & p1  -> vandq_u8(p0, p1)
            let het1 = vbicq_u8(x0, x1);
            let alt1 = vbicq_u8(x1, x0);
            let miss1 = vandq_u8(x0, x1);
            let het2 = vbicq_u8(y0, y1);
            let alt2 = vbicq_u8(y1, y0);
            let miss2 = vandq_u8(y0, y1);

            acc_hh = vpadalq_u8(acc_hh, vcntq_u8(vandq_u8(het1, het2)));
            acc_ha = vpadalq_u8(acc_ha, vcntq_u8(vandq_u8(het1, alt2)));
            acc_ah = vpadalq_u8(acc_ah, vcntq_u8(vandq_u8(alt1, het2)));
            acc_aa = vpadalq_u8(acc_aa, vcntq_u8(vandq_u8(alt1, alt2)));
            acc_m12 = vpadalq_u8(acc_m12, vcntq_u8(vandq_u8(miss1, miss2)));
            acc_h1m2 = vpadalq_u8(acc_h1m2, vcntq_u8(vandq_u8(het1, miss2)));
            acc_a1m2 = vpadalq_u8(acc_a1m2, vcntq_u8(vandq_u8(alt1, miss2)));
            acc_h2m1 = vpadalq_u8(acc_h2m1, vcntq_u8(vandq_u8(het2, miss1)));
            acc_a2m1 = vpadalq_u8(acc_a2m1, vcntq_u8(vandq_u8(alt2, miss1)));

            off += 16;
        }
    }

    let mut hh = unsafe { vaddlvq_u16(acc_hh) } as u64;
    let mut ha = unsafe { vaddlvq_u16(acc_ha) } as u64;
    let mut ah = unsafe { vaddlvq_u16(acc_ah) } as u64;
    let mut aa = unsafe { vaddlvq_u16(acc_aa) } as u64;
    let mut m12 = unsafe { vaddlvq_u16(acc_m12) } as u64;
    let mut h1_m2 = unsafe { vaddlvq_u16(acc_h1m2) } as u64;
    let mut a1_m2 = unsafe { vaddlvq_u16(acc_a1m2) } as u64;
    let mut h2_m1 = unsafe { vaddlvq_u16(acc_h2m1) } as u64;
    let mut a2_m1 = unsafe { vaddlvq_u16(acc_a2m1) } as u64;

    if tail_words > 0 {
        let i = words - 1;
        let x0 = q1.p0[i];
        let x1 = q1.p1[i];
        let y0 = q2.p0[i];
        let y1 = q2.p1[i];
        let het1 = x0 & !x1;
        let alt1 = !x0 & x1;
        let miss1 = x0 & x1;
        let het2 = y0 & !y1;
        let alt2 = !y0 & y1;
        let miss2 = y0 & y1;
        hh += (het1 & het2).count_ones() as u64;
        ha += (het1 & alt2).count_ones() as u64;
        ah += (alt1 & het2).count_ones() as u64;
        aa += (alt1 & alt2).count_ones() as u64;
        m12 += (miss1 & miss2).count_ones() as u64;
        h1_m2 += (het1 & miss2).count_ones() as u64;
        a1_m2 += (alt1 & miss2).count_ones() as u64;
        h2_m1 += (het2 & miss1).count_ones() as u64;
        a2_m1 += (alt2 & miss1).count_ones() as u64;
    }
    Counts9 {
        hh,
        ha,
        ah,
        aa,
        m12,
        h1_m2,
        a1_m2,
        h2_m1,
        a2_m1,
    }
}

fn r2_missing_k6(a: &Variant, b: &Variant, total_samples: u32) -> f64 {
    #[cfg(target_arch = "aarch64")]
    let c = counts9_2bit_neon(&a.packed2, &b.packed2);
    #[cfg(not(target_arch = "aarch64"))]
    let c = counts9_2bit_scalar(&a.packed2, &b.packed2);
    let (h1, a1, m1) = a.aggs();
    let (h2, a2, m2) = b.aggs();
    r2_missing_from_counts(c, h1, a1, m1, h2, a2, m2, total_samples)
}

// =====================================================================
// Variant container with both representations
// =====================================================================

struct Variant {
    geno: ETXRoaringGenotype,
    packed: Packed3,
    packed2: Packed2,
    /// The crate's production packed planes, so the benches can time the
    /// real dispatched kernel (`dense_counts9`: NEON on aarch64, AVX2 on
    /// x86_64, scalar fallback): the K2 column on non-aarch64 hosts and
    /// the fused column of the cross-density probe everywhere.
    cpacked: empiroar_ld::packed_dense::PackedPlanes,
    het_ct: u64,
    alt_ct: u64,
    miss_ct: u64,
}

impl Variant {
    /// Partition each sample into {missing, alt, het, ref} by cumulative
    /// probability. `miss_p` is drawn FIRST and is disjoint from the
    /// carrier draws (a sample that is missing is neither het nor alt),
    /// matching real genotype semantics.
    fn new(id: &str, het_p: f64, alt_p: f64, miss_p: f64, rng: &mut StdRng) -> Self {
        let mut hets = Bitmap::new();
        let mut alt = Bitmap::new();
        let mut miss = Bitmap::new();
        for s in 0..N_SAMPLES {
            let r: f64 = rng.gen();
            if r < miss_p {
                miss.add(s);
            } else if r < miss_p + alt_p {
                alt.add(s);
            } else if r < miss_p + alt_p + het_p {
                hets.add(s);
            }
        }
        hets.run_optimize();
        alt.run_optimize();
        miss.run_optimize();
        let mut geno = ETXRoaringGenotype::new(id.to_string());
        geno.hets = hets;
        geno.encoded_homs = alt;
        geno.missings = miss;
        let het_ct = geno.hets.cardinality();
        let alt_ct = geno.encoded_homs.cardinality();
        let miss_ct = geno.missings.cardinality();
        let packed = Packed3::from_genotype(&geno, N_SAMPLES);
        let packed2 = Packed2::from_packed3(&packed);
        let cpacked = empiroar_ld::packed_dense::pack(&geno, N_SAMPLES);
        Variant {
            geno,
            packed,
            packed2,
            cpacked,
            het_ct,
            alt_ct,
            miss_ct,
        }
    }

    fn aggs(&self) -> (u64, u64, u64) {
        (self.het_ct, self.alt_ct, self.miss_ct)
    }
}

fn build_group(
    prefix: &str,
    count: usize,
    het_p: f64,
    alt_p: f64,
    miss_p: f64,
    seed: u64,
) -> Vec<Variant> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..count)
        .map(|i| Variant::new(&format!("{prefix}:{i}"), het_p, alt_p, miss_p, &mut rng))
        .collect()
}

// =====================================================================
// Validation — bit-identical r² vs the production has-missing path
// =====================================================================

/// Compute K0's nine integer terms via croaring `and_cardinality`,
/// mirroring the has-missing branch of `calculate_r2_cached`, so we can
/// compare integers directly (not just the final r²).
fn k0_counts9(a: &ETXRoaringGenotype, b: &ETXRoaringGenotype) -> Counts9 {
    Counts9 {
        hh: a.hets.and_cardinality(&b.hets),
        ha: a.hets.and_cardinality(&b.encoded_homs),
        ah: a.encoded_homs.and_cardinality(&b.hets),
        aa: a.encoded_homs.and_cardinality(&b.encoded_homs),
        m12: a.missings.and_cardinality(&b.missings),
        h1_m2: a.hets.and_cardinality(&b.missings),
        a1_m2: a.encoded_homs.and_cardinality(&b.missings),
        h2_m1: b.hets.and_cardinality(&a.missings),
        a2_m1: b.encoded_homs.and_cardinality(&a.missings),
    }
}

fn bits_eq(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

fn validate_pair(label: &str, a: &Variant, b: &Variant) -> bool {
    // K0 oracle: the real production kernel (has-missing branch).
    let r2_k0 = calculate_r2_cached(
        &a.geno, a.het_ct, a.alt_ct, a.miss_ct, &b.geno, b.het_ct, b.alt_ct, b.miss_ct, N_SAMPLES,
    );
    let counts_k0 = k0_counts9(&a.geno, &b.geno);

    let counts_k1 = counts9_scalar(&a.packed, &b.packed);
    let r2_k1 = r2_missing_scalar(&a.packed, a.aggs(), &b.packed, b.aggs(), N_SAMPLES);

    let counts_k3 = counts9_split(a, b);
    let r2_k3 = r2_missing_split(a, b, N_SAMPLES);

    let counts_k4 = counts9_k4(a, b);
    let r2_k4 = r2_missing_k4(a, b, N_SAMPLES);

    let counts_k5 = counts9_k5(a, b);
    let r2_k5 = r2_missing_k5(a, b, N_SAMPLES);

    let counts_k6 = counts9_2bit_scalar(&a.packed2, &b.packed2);
    let r2_k6 = r2_missing_k6(a, b, N_SAMPLES);

    let mut ok = true;
    if counts_k0 != counts_k6 {
        eprintln!(
            "VALIDATION FAIL [{label} K6]: K0 {:?} != K6 {:?}",
            counts_k0, counts_k6
        );
        ok = false;
    }
    if !bits_eq(r2_k0, r2_k6) {
        eprintln!(
            "VALIDATION FAIL [{label} K6]: K0 bits=0x{:x} != K6 bits=0x{:x}",
            r2_k0.to_bits(),
            r2_k6.to_bits()
        );
        ok = false;
    }
    #[cfg(target_arch = "aarch64")]
    {
        let counts_k6_neon = counts9_2bit_neon(&a.packed2, &b.packed2);
        if counts_k0 != counts_k6_neon {
            eprintln!(
                "VALIDATION FAIL [{label} K6 NEON]: K0 {:?} != K6 {:?}",
                counts_k0, counts_k6_neon
            );
            ok = false;
        }
    }
    if counts_k0 != counts_k4 {
        eprintln!(
            "VALIDATION FAIL [{label} K4]: K0 {:?} != K4 {:?}",
            counts_k0, counts_k4
        );
        ok = false;
    }
    if !bits_eq(r2_k0, r2_k4) {
        eprintln!(
            "VALIDATION FAIL [{label} K4]: K0 bits=0x{:x} != K4 bits=0x{:x}",
            r2_k0.to_bits(),
            r2_k4.to_bits()
        );
        ok = false;
    }
    if counts_k0 != counts_k5 {
        eprintln!(
            "VALIDATION FAIL [{label} K5]: K0 {:?} != K5 {:?}",
            counts_k0, counts_k5
        );
        ok = false;
    }
    if !bits_eq(r2_k0, r2_k5) {
        eprintln!(
            "VALIDATION FAIL [{label} K5]: K0 bits=0x{:x} != K5 bits=0x{:x}",
            r2_k0.to_bits(),
            r2_k5.to_bits()
        );
        ok = false;
    }
    if counts_k0 != counts_k1 {
        eprintln!(
            "VALIDATION FAIL [{label}]: K0 {:?} != K1 {:?}",
            counts_k0, counts_k1
        );
        ok = false;
    }
    if counts_k0 != counts_k3 {
        eprintln!(
            "VALIDATION FAIL [{label} SPLIT]: K0 {:?} != K3 {:?}",
            counts_k0, counts_k3
        );
        ok = false;
    }
    if !bits_eq(r2_k0, r2_k3) {
        eprintln!(
            "VALIDATION FAIL [{label} SPLIT]: K0 bits=0x{:x} != K3 bits=0x{:x}",
            r2_k0.to_bits(),
            r2_k3.to_bits()
        );
        ok = false;
    }
    if !bits_eq(r2_k0, r2_k1) {
        eprintln!(
            "VALIDATION FAIL [{label}]: K0 r2 bits=0x{:x} ({}) != K1 bits=0x{:x} ({})",
            r2_k0.to_bits(),
            r2_k0,
            r2_k1.to_bits(),
            r2_k1
        );
        ok = false;
    }

    #[cfg(target_arch = "aarch64")]
    {
        let counts_k2 = counts9_neon(&a.packed, &b.packed);
        let r2_k2 = r2_missing_neon(&a.packed, a.aggs(), &b.packed, b.aggs(), N_SAMPLES);
        if counts_k0 != counts_k2 {
            eprintln!(
                "VALIDATION FAIL [{label} NEON]: K0 {:?} != K2 {:?}",
                counts_k0, counts_k2
            );
            ok = false;
        }
        if !bits_eq(r2_k0, r2_k2) {
            eprintln!(
                "VALIDATION FAIL [{label} NEON]: K0 bits=0x{:x} != K2 bits=0x{:x}",
                r2_k0.to_bits(),
                r2_k2.to_bits()
            );
            ok = false;
        }
    }
    ok
}

fn run_validation() {
    println!("== Validation: bit-identical r² vs production has-missing path ==");
    let mut ok = true;

    // Density × missing matrix, a few variants each.
    let classes: &[(&str, f64, f64)] = &[
        ("dense", 0.375, 0.0625),
        ("medium", 0.05, 0.005),
        ("sparse", 0.001, 0.0),
    ];
    let miss_rates: &[f64] = &[0.0, 0.01, 0.05, 0.20];
    for (cname, hp, ap) in classes {
        for &mp in miss_rates {
            let g = build_group(
                &format!("{cname}_m{mp}"),
                4,
                *hp,
                *ap,
                mp,
                0xABCD ^ ((mp * 1e6) as u64).wrapping_mul(2654435761),
            );
            for i in 0..g.len() {
                for j in (i + 1)..g.len() {
                    ok &= validate_pair(&format!("{cname} m={mp} [{i},{j}]"), &g[i], &g[j]);
                }
            }
            // self-pair with missing (perfect corr over joint-non-missing)
            if mp > 0.0 {
                ok &= validate_pair(&format!("{cname} m={mp} self"), &g[0], &g[0]);
            }
        }
    }

    // Corner: fully-missing variant on one side -> n_valid<2 -> 0.0.
    let full_miss = build_group("fullmiss", 1, 0.0, 0.0, 1.0, 0x1111);
    let some = build_group("some", 1, 0.3, 0.05, 0.02, 0x2222);
    ok &= validate_pair("fully-missing x some", &full_miss[0], &some[0]);

    // Corner: constant (no carriers) with some missing -> denom 0 -> 0.0.
    let constant = build_group("const", 1, 0.0, 0.0, 0.02, 0x3333);
    ok &= validate_pair("constant-with-miss x some", &constant[0], &some[0]);

    if !ok {
        panic!("Missing-kernel validation FAILED — refusing to run timings.");
    }
    println!(
        "  all validation pairs bit-identical (K0 = K1{}).\n",
        if cfg!(target_arch = "aarch64") {
            " = K2[NEON]"
        } else {
            ""
        }
    );
}

// =====================================================================
// Timing
// =====================================================================

fn time_serial(pairs: &[(usize, usize)], mut kernel: impl FnMut(usize, usize) -> f64) -> f64 {
    let mut warm = 0.0f64;
    for &(i, j) in pairs.iter().take(32) {
        warm += kernel(i, j);
    }
    black_box(warm);

    let t = Instant::now();
    let mut sink = 0.0f64;
    for &(i, j) in pairs {
        sink += kernel(i, j);
    }
    let elapsed = t.elapsed().as_secs_f64();
    black_box(sink);
    elapsed * 1e9 / pairs.len() as f64
}

struct CellResult {
    density: &'static str,
    miss_pct: f64,
    mean_miss_ct: u64,
    ns_k0: f64,
    ns_k1: f64,
    #[allow(dead_code)]
    ns_k2: f64,
    has_k2: bool,
    /// K3 "sparse split": croaring 8 terms + packed single-plane m12.
    ns_k3: f64,
    /// K4 "carrier-iterated split": croaring genotype-4 + packed m12 +
    /// bit-iterated marginals.
    ns_k4: f64,
    /// K5 "miss-only fused split": croaring genotype-4 + packed 5-term
    /// missing kernel.
    ns_k5: f64,
    /// K6 "2-bit fused": all 9 terms from 4 loaded planes (bandwidth probe).
    ns_k6: f64,
}

fn bench_cell(
    density: &'static str,
    het_p: f64,
    alt_p: f64,
    miss_p: f64,
    pool: usize,
    max_pairs: usize,
    seed: u64,
) -> CellResult {
    let variants = build_group(density, pool, het_p, alt_p, miss_p, seed);
    let mean_miss_ct =
        variants.iter().map(|v| v.miss_ct).sum::<u64>() / variants.len().max(1) as u64;

    let mut pairs: Vec<(usize, usize)> = Vec::new();
    'outer: for i in 0..variants.len() {
        for j in (i + 1)..variants.len() {
            pairs.push((i, j));
            if pairs.len() >= max_pairs {
                break 'outer;
            }
        }
    }

    let ns_k0 = time_serial(&pairs, |i, j| {
        let a = &variants[i];
        let b = &variants[j];
        calculate_r2_cached(
            &a.geno, a.het_ct, a.alt_ct, a.miss_ct, &b.geno, b.het_ct, b.alt_ct, b.miss_ct,
            N_SAMPLES,
        )
    });
    let ns_k1 = time_serial(&pairs, |i, j| {
        let a = &variants[i];
        let b = &variants[j];
        r2_missing_scalar(&a.packed, a.aggs(), &b.packed, b.aggs(), N_SAMPLES)
    });

    #[cfg(target_arch = "aarch64")]
    let (ns_k2, has_k2) = (
        time_serial(&pairs, |i, j| {
            let a = &variants[i];
            let b = &variants[j];
            r2_missing_neon(&a.packed, a.aggs(), &b.packed, b.aggs(), N_SAMPLES)
        }),
        true,
    );
    // On x86_64, K2 = the crate's production dispatched 9-term kernel
    // (`calculate_r2_dense_missing` -> `dense_counts9` -> AVX2 when
    // detected, else scalar), so the sweep reports the real has-missing
    // fused-kernel cost on Intel.
    #[cfg(target_arch = "x86_64")]
    let (ns_k2, has_k2) = (
        time_serial(&pairs, |i, j| {
            let a = &variants[i];
            let b = &variants[j];
            empiroar_ld::packed_dense::calculate_r2_dense_missing(
                &a.cpacked, a.het_ct, a.alt_ct, a.miss_ct, &b.cpacked, b.het_ct, b.alt_ct,
                b.miss_ct, N_SAMPLES,
            )
        }),
        true,
    );
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let (ns_k2, has_k2) = (f64::NAN, false);

    let ns_k3 = time_serial(&pairs, |i, j| {
        let a = &variants[i];
        let b = &variants[j];
        r2_missing_split(a, b, N_SAMPLES)
    });

    let ns_k4 = time_serial(&pairs, |i, j| {
        let a = &variants[i];
        let b = &variants[j];
        r2_missing_k4(a, b, N_SAMPLES)
    });

    let ns_k5 = time_serial(&pairs, |i, j| {
        let a = &variants[i];
        let b = &variants[j];
        r2_missing_k5(a, b, N_SAMPLES)
    });

    let ns_k6 = time_serial(&pairs, |i, j| {
        let a = &variants[i];
        let b = &variants[j];
        r2_missing_k6(a, b, N_SAMPLES)
    });

    CellResult {
        density,
        miss_pct: miss_p * 100.0,
        mean_miss_ct,
        ns_k0,
        ns_k1,
        ns_k2,
        has_k2,
        ns_k3,
        ns_k4,
        ns_k5,
        ns_k6,
    }
}

/// Isolate the single term `m12 = |miss1 ∩ miss2|` and time it two ways at
/// each missing rate: (a) croaring `and_cardinality` on the `missings`
/// bitmaps (which at 0.5–5% are ARRAY containers), and (b) a packed
/// popcount-AND over the `miss` bit-planes — i.e. the SAME set
/// intersection if `missings` were stored as a BITSET container. This
/// answers "would forcing the missing set to a bitset be faster?" with
/// the only variable being the container representation.
fn probe_m12_array_vs_bitset(miss_rates: &[f64], pool: usize, max_pairs: usize) {
    println!("== m12 = |miss1 ∩ miss2| isolation: array vs bitset, three implementations ==");
    println!("  croaring-array = and_cardinality on the (array-container) missings bitmaps;");
    println!(
        "  croaring-bitset = Bitmap::to_bitset() then Bitset::intersection_count (FORCED bitset);"
    );
    println!("  packed = our hand-rolled NEON popcount-AND over the miss plane.");
    println!(
        "{:<7} {:>10} {:>13} {:>14} {:>12} {:>13}",
        "miss%", "mean|miss|", "croar-array", "croar-bitset", "packed", "array/bitset"
    );
    for (idx, &mp) in miss_rates.iter().enumerate() {
        if mp == 0.0 {
            continue;
        }
        let variants = build_group("m12probe", pool, 0.001, 0.0, mp, 0x515E ^ idx as u64);
        let mean_miss_ct =
            variants.iter().map(|v| v.miss_ct).sum::<u64>() / variants.len().max(1) as u64;
        // Force the missings into dense bitset representations once, up front
        // (the conversion is a per-variant cost, not part of the per-pair LD).
        let mut bsets: Vec<Bitset> = variants
            .iter()
            .map(|v| v.geno.missings.to_bitset().expect("to_bitset"))
            .collect();
        // Touch each so croaring sizes the backing array; keep them around.
        for b in bsets.iter_mut() {
            b.shrink_to_fit();
        }
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        'outer: for i in 0..variants.len() {
            for j in (i + 1)..variants.len() {
                pairs.push((i, j));
                if pairs.len() >= max_pairs {
                    break 'outer;
                }
            }
        }
        let ns_array = time_serial(&pairs, |i, j| {
            variants[i]
                .geno
                .missings
                .and_cardinality(&variants[j].geno.missings) as f64
        });
        let ns_croar_bitset =
            time_serial(&pairs, |i, j| bsets[i].intersection_count(&bsets[j]) as f64);
        let ns_packed = time_serial(&pairs, |i, j| {
            #[cfg(target_arch = "aarch64")]
            {
                m12_neon(&variants[i].packed, &variants[j].packed) as f64
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                m12_scalar(&variants[i].packed, &variants[j].packed) as f64
            }
        });
        let speedup = if ns_croar_bitset > 0.0 {
            ns_array / ns_croar_bitset
        } else {
            f64::NAN
        };
        println!(
            "{:>6.1}% {:>10} {:>11.0}ns {:>12.0}ns {:>10.0}ns {:>12.2}x",
            mp * 100.0,
            mean_miss_ct,
            ns_array,
            ns_croar_bitset,
            ns_packed,
            speedup
        );
    }
    println!();
}

/// Count `popcount(carriers & bitset_words)` by iterating the (small) carrier
/// bitmap and probing the dense missing-bitset words — i.e. croaring's
/// array∩bitset marginal path (iterate the small side, test the bitset).
/// This mirrors the production `carriers_in_bitset` helper, which iterates
/// `Bitmap::iter()` (croaring FFI iterator).
#[inline]
fn count_carriers_in_words(carriers: &Bitmap, words: &[u64]) -> u64 {
    let mut c: u64 = 0;
    for s in carriers.iter() {
        let w = (s as usize) >> 6;
        if w < words.len() {
            c += (words[w] >> ((s as usize) & 63)) & 1;
        }
    }
    c
}

/// K8 variant of the marginal helper: iterate a pre-extracted `Vec<u32>` of
/// carrier indices (pure Rust, no croaring FFI iterator per element) testing
/// the dense missing-bitset words. Tests whether caching carrier indices
/// removes the iterator overhead seen in K7.
#[inline]
fn count_indices_in_words(idxs: &[u32], words: &[u64]) -> u64 {
    let mut c: u64 = 0;
    for &s in idxs {
        let w = (s as usize) >> 6;
        if w < words.len() {
            c += (words[w] >> ((s as usize) & 63)) & 1;
        }
    }
    c
}

/// K7 — the croaring has-missing r² path, but with the
/// `missings` set forced into a BITSET representation. Sparse carriers only
/// (the 97.7%-of-work class). Per pair:
///   - genotype hh/ha/ah/aa: croaring array∩array (sparse-cheap, unchanged);
///   - m12: croaring `Bitset::intersection_count` (the AVX2/optimized bitset
///     popcount-AND — the term that the array container makes catastrophic);
///   - four marginals: iterate the sparse carrier vs the bitset words.
/// Validated bit-identical to K0, then timed against K0 (array) and K2 (fused).
fn probe_k7_forced_bitset(miss_rates: &[f64], pool: usize, max_pairs: usize) {
    println!("== K7: full has-missing r² with FORCED-BITSET missings (sparse carriers) ==");
    println!("  K0 = croaring array path (production pre-fused); K2 = packed fused 9-term;");
    println!(
        "  K7 = bitset m12 + marginals via croaring Bitmap::iter (production carriers_in_bitset);"
    );
    println!(
        "  K8 = bitset m12 + marginals via pre-extracted Vec<u32> carrier indices (tight loop)."
    );
    println!(
        "{:<7} {:>10} {:>12} {:>11} {:>11} {:>11} {:>10} {:>10}",
        "miss%",
        "mean|miss|",
        "K0 array",
        "K2 fused",
        "K7 iter",
        "K8 cached",
        "K8 vs K0",
        "K8 vs K2"
    );
    for (idx, &mp) in miss_rates.iter().enumerate() {
        if mp == 0.0 {
            continue;
        }
        let variants = build_group("k7", pool, 0.001, 0.0, mp, 0x4B37 ^ idx as u64);
        let mean_miss_ct =
            variants.iter().map(|v| v.miss_ct).sum::<u64>() / variants.len().max(1) as u64;
        let mut bsets: Vec<Bitset> = variants
            .iter()
            .map(|v| v.geno.missings.to_bitset().expect("to_bitset"))
            .collect();
        let bwords: Vec<Vec<u64>> = bsets
            .iter_mut()
            .map(|b| b.as_mut_slice().to_vec())
            .collect();
        // Pre-extracted carrier index lists for K8 (no croaring iterator
        // in the per-pair hot loop).
        let het_idx: Vec<Vec<u32>> = variants
            .iter()
            .map(|v| v.geno.hets.iter().collect())
            .collect();
        let alt_idx: Vec<Vec<u32>> = variants
            .iter()
            .map(|v| v.geno.encoded_homs.iter().collect())
            .collect();

        let mut pairs: Vec<(usize, usize)> = Vec::new();
        'outer: for i in 0..variants.len() {
            for j in (i + 1)..variants.len() {
                pairs.push((i, j));
                if pairs.len() >= max_pairs {
                    break 'outer;
                }
            }
        }

        let k7 = |i: usize, j: usize| -> f64 {
            let g1 = &variants[i].geno;
            let g2 = &variants[j].geno;
            let (h1, a1, m1) = variants[i].aggs();
            let (h2, a2, m2) = variants[j].aggs();
            let c = Counts9 {
                hh: g1.hets.and_cardinality(&g2.hets),
                ha: g1.hets.and_cardinality(&g2.encoded_homs),
                ah: g1.encoded_homs.and_cardinality(&g2.hets),
                aa: g1.encoded_homs.and_cardinality(&g2.encoded_homs),
                m12: bsets[i].intersection_count(&bsets[j]) as u64,
                h1_m2: count_carriers_in_words(&g1.hets, &bwords[j]),
                a1_m2: count_carriers_in_words(&g1.encoded_homs, &bwords[j]),
                h2_m1: count_carriers_in_words(&g2.hets, &bwords[i]),
                a2_m1: count_carriers_in_words(&g2.encoded_homs, &bwords[i]),
            };
            r2_missing_from_counts(c, h1, a1, m1, h2, a2, m2, N_SAMPLES)
        };

        let k8 = |i: usize, j: usize| -> f64 {
            let g1 = &variants[i].geno;
            let g2 = &variants[j].geno;
            let (h1, a1, m1) = variants[i].aggs();
            let (h2, a2, m2) = variants[j].aggs();
            let c = Counts9 {
                hh: g1.hets.and_cardinality(&g2.hets),
                ha: g1.hets.and_cardinality(&g2.encoded_homs),
                ah: g1.encoded_homs.and_cardinality(&g2.hets),
                aa: g1.encoded_homs.and_cardinality(&g2.encoded_homs),
                m12: bsets[i].intersection_count(&bsets[j]) as u64,
                h1_m2: count_indices_in_words(&het_idx[i], &bwords[j]),
                a1_m2: count_indices_in_words(&alt_idx[i], &bwords[j]),
                h2_m1: count_indices_in_words(&het_idx[j], &bwords[i]),
                a2_m1: count_indices_in_words(&alt_idx[j], &bwords[i]),
            };
            r2_missing_from_counts(c, h1, a1, m1, h2, a2, m2, N_SAMPLES)
        };

        // Bit-identical guard vs the production K0 path on every pair.
        for &(i, j) in pairs.iter() {
            let a = &variants[i];
            let b = &variants[j];
            let r2_k0 = calculate_r2_cached(
                &a.geno, a.het_ct, a.alt_ct, a.miss_ct, &b.geno, b.het_ct, b.alt_ct, b.miss_ct,
                N_SAMPLES,
            );
            for (label, got) in [("K7", k7(i, j)), ("K8", k8(i, j))] {
                if r2_k0.to_bits() != got.to_bits() {
                    panic!("{label} not bit-identical at mp={mp} ({i},{j}): K0={r2_k0} got={got}");
                }
            }
        }

        let ns_k0 = time_serial(&pairs, |i, j| {
            let a = &variants[i];
            let b = &variants[j];
            calculate_r2_cached(
                &a.geno, a.het_ct, a.alt_ct, a.miss_ct, &b.geno, b.het_ct, b.alt_ct, b.miss_ct,
                N_SAMPLES,
            )
        });
        let ns_k2 = time_serial(&pairs, |i, j| {
            #[cfg(target_arch = "aarch64")]
            {
                r2_missing_neon(
                    &variants[i].packed,
                    variants[i].aggs(),
                    &variants[j].packed,
                    variants[j].aggs(),
                    N_SAMPLES,
                )
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                r2_missing_scalar(
                    &variants[i].packed,
                    variants[i].aggs(),
                    &variants[j].packed,
                    variants[j].aggs(),
                    N_SAMPLES,
                )
            }
        });
        let ns_k7 = time_serial(&pairs, |i, j| k7(i, j));
        let ns_k8 = time_serial(&pairs, |i, j| k8(i, j));
        println!(
            "{:>6.1}% {:>10} {:>10.0}ns {:>9.0}ns {:>9.0}ns {:>9.0}ns {:>9.2}x {:>9.2}x",
            mp * 100.0,
            mean_miss_ct,
            ns_k0,
            ns_k2,
            ns_k7,
            ns_k8,
            if ns_k8 > 0.0 { ns_k0 / ns_k8 } else { f64::NAN },
            if ns_k8 > 0.0 { ns_k2 / ns_k8 } else { f64::NAN },
        );
    }
    println!();
}

/// Croaring vs the production fused kernel at low missing rates, across
/// carrier-density classes. `MISS_FUSED_THRESHOLD` routes by combined
/// missing count alone, so below 512 a dense x dense pair would stay on
/// croaring even though its carrier intersections (array containers below
/// 4096 per 64k chunk) cost far more than one fused pass. This is the
/// evidence for `fused_missing_applies` sending dense x dense pairs to the
/// fused kernel at any missing count while keeping sparse pairs on croaring.
fn probe_cross_density_low_missing(miss_rates: &[f64], pool: usize) {
    let classes: &[(&str, f64, f64)] = &[
        ("d1%", 0.01, 0.0002),
        ("d5%", 0.05, 0.005),
        ("d20%", 0.2, 0.02),
        ("d37%", 0.375, 0.0625),
        ("s0.01%", 0.0001, 0.0),
        ("s0.1%", 0.001, 0.0),
        ("s0.5%", 0.005, 0.0),
    ];
    println!("== Cross-density at low missing: K0 croaring vs production fused (ns/pair) ==");
    println!("  d* classes clear DENSE_PACK_THRESHOLD carriers; s* classes do not.");
    for (midx, &mp) in miss_rates.iter().enumerate() {
        let groups: Vec<Vec<Variant>> = classes
            .iter()
            .enumerate()
            .map(|(k, (name, h, a))| {
                build_group(
                    name,
                    pool,
                    *h,
                    *a,
                    mp,
                    0x5150 + ((midx as u64) << 8) + k as u64,
                )
            })
            .collect();
        println!("  miss {:.2}%:", mp * 100.0);
        println!(
            "  {:>15} {:>9} {:>11} {:>10} {:>8}",
            "pair", "mean|m|", "K0 croar", "fused", "K0/fused"
        );
        for x in 0..classes.len() {
            for y in x..classes.len() {
                let (gx, gy) = (&groups[x], &groups[y]);
                let pairs: Vec<(usize, usize)> = (0..pool)
                    .flat_map(|i| (0..pool).map(move |j| (i, j)))
                    .filter(|&(i, j)| x != y || i < j)
                    .collect();
                let mean_m = pairs
                    .iter()
                    .map(|&(i, j)| gx[i].miss_ct + gy[j].miss_ct)
                    .sum::<u64>()
                    / pairs.len().max(1) as u64;
                for &(i, j) in &pairs {
                    let (a, b) = (&gx[i], &gy[j]);
                    let k0 = calculate_r2_cached(
                        &a.geno, a.het_ct, a.alt_ct, a.miss_ct, &b.geno, b.het_ct, b.alt_ct,
                        b.miss_ct, N_SAMPLES,
                    );
                    let fused = empiroar_ld::packed_dense::calculate_r2_dense_missing(
                        &a.cpacked, a.het_ct, a.alt_ct, a.miss_ct, &b.cpacked, b.het_ct, b.alt_ct,
                        b.miss_ct, N_SAMPLES,
                    );
                    assert!(
                        bits_eq(k0, fused),
                        "fused not bit-identical: {} x {} miss={mp} ({i},{j})",
                        classes[x].0,
                        classes[y].0
                    );
                }
                let ns_k0 = time_serial(&pairs, |i, j| {
                    let (a, b) = (&gx[i], &gy[j]);
                    calculate_r2_cached(
                        &a.geno, a.het_ct, a.alt_ct, a.miss_ct, &b.geno, b.het_ct, b.alt_ct,
                        b.miss_ct, N_SAMPLES,
                    )
                });
                let ns_fused = time_serial(&pairs, |i, j| {
                    let (a, b) = (&gx[i], &gy[j]);
                    empiroar_ld::packed_dense::calculate_r2_dense_missing(
                        &a.cpacked, a.het_ct, a.alt_ct, a.miss_ct, &b.cpacked, b.het_ct, b.alt_ct,
                        b.miss_ct, N_SAMPLES,
                    )
                });
                println!(
                    "  {:>15} {:>9} {:>9.0}ns {:>8.0}ns {:>7.1}x",
                    format!("{} x {}", classes[x].0, classes[y].0),
                    mean_m,
                    ns_k0,
                    ns_fused,
                    ns_k0 / ns_fused
                );
            }
        }
    }
    println!();
}

fn main() {
    let phys = num_cpus::get_physical();
    let logical = num_cpus::get();
    println!("Missing-data LD kernel microbench (N={N_SAMPLES} samples)");
    println!("host cores: physical={phys} logical={logical}");
    #[cfg(target_arch = "aarch64")]
    println!("NEON 9-term kernel: ENABLED");
    #[cfg(not(target_arch = "aarch64"))]
    println!("NEON 9-term kernel: skipped (not aarch64); K0 vs K1 only");
    println!();

    run_validation();

    // Pack-only cost (three planes) for the amortization analysis.
    let probe = build_group("probe", 8, 0.375, 0.0625, 0.02, 0x7777);
    let t_pack = Instant::now();
    let _p: Vec<Packed3> = probe
        .iter()
        .map(|v| Packed3::from_genotype(&v.geno, N_SAMPLES))
        .collect();
    let pack_ns_per_variant = t_pack.elapsed().as_nanos() as f64 / probe.len() as f64;
    let words = probe[0].packed.words();
    println!(
        "3-plane pack cost: {:.1} µs / variant; planes = {words} u64 words = {} bytes/plane ×3 = {} KB/variant\n",
        pack_ns_per_variant / 1e3,
        words * 8,
        (words * 8 * 3) / 1024,
    );

    // The density × missing sweep.
    let pool = 40usize;
    let max_pairs = 400usize;
    let classes: &[(&'static str, f64, f64)] = &[
        ("dense", 0.375, 0.0625),
        ("medium", 0.05, 0.005),
        ("sparse", 0.001, 0.0),
    ];
    // 0% included to show the no-missing fast path (where K0 skips the 5
    // missing terms and the 9-term kernel is pure waste). The 0.01-0.05%
    // rates sit below MISS_FUSED_THRESHOLD at this N (well-QC'd cohorts).
    let miss_rates: &[f64] = &[
        0.0, 0.0001, 0.0003, 0.0005, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20,
    ];

    println!("== Per-pair cost sweep: density × missing rate ==");
    println!("  K2 = full fused 9-term, 6 planes loaded (NEON);");
    println!("  K5 = croaring geno-4 + packed miss-only 5-term, 6 planes;");
    println!("  K6 = 2-bit fused, all 9 terms from 4 planes loaded (bandwidth probe).");
    println!(
        "{:<8} {:>6} {:>9} {:>10} {:>10} {:>10} {:>10} {:>10} {:>8} {:>8}",
        "density",
        "miss%",
        "mean|m|",
        "K0 roar",
        "K2 fused",
        "K5 m-only",
        "K6 2-bit",
        "best",
        "K2/K6",
        "K0/best"
    );

    let mut results: Vec<CellResult> = Vec::new();
    for (idx, (cname, hp, ap)) in classes.iter().enumerate() {
        for (midx, &mp) in miss_rates.iter().enumerate() {
            let seed = 0xBEEF_0000u64 ^ ((idx as u64) << 16) ^ (midx as u64).wrapping_mul(0x9E37);
            let r = bench_cell(cname, *hp, *ap, mp, pool, max_pairs, seed);
            let fused = if r.has_k2 { r.ns_k2 } else { r.ns_k1 };
            let best = fused.min(r.ns_k3).min(r.ns_k4).min(r.ns_k5).min(r.ns_k6);
            let k2_over_k6 = if r.ns_k6 > 0.0 {
                fused / r.ns_k6
            } else {
                f64::NAN
            };
            println!(
                "{:<8} {:>5.2}% {:>9} {:>8.0}ns {:>8.0}ns {:>8.0}ns {:>8.0}ns {:>8.0}ns {:>7.2}x {:>7.2}x",
                r.density,
                r.miss_pct,
                r.mean_miss_ct,
                r.ns_k0,
                fused,
                r.ns_k5,
                r.ns_k6,
                best,
                k2_over_k6,
                r.ns_k0 / best,
            );
            results.push(r);
        }
        println!();
    }

    probe_m12_array_vs_bitset(miss_rates, pool, max_pairs);

    probe_k7_forced_bitset(miss_rates, pool, max_pairs);

    probe_cross_density_low_missing(&[0.0001, 0.0003, 0.0005], 12);

    // Break-even: the lowest missing rate (per density) at which the
    // fused kernel (best of K1/K2) overtakes roaring.
    println!("== Break-even missing rate (fused kernel overtakes roaring) ==");
    for (cname, _, _) in classes.iter() {
        let cell_iter = results
            .iter()
            .filter(|r| r.density == *cname && r.miss_pct > 0.0);
        let mut crossover: Option<f64> = None;
        for r in cell_iter {
            let best = if r.has_k2 {
                r.ns_k1.min(r.ns_k2)
            } else {
                r.ns_k1
            };
            if best < r.ns_k0 {
                crossover = Some(r.miss_pct);
                break;
            }
        }
        match crossover {
            Some(m) => println!(
                "  {cname:<7}: fused wins from ~{m:.2}% missing upward (and stays ahead as missing grows)"
            ),
            None => println!("  {cname:<7}: roaring wins across all tested missing rates"),
        }
    }

    println!("\n== How to read this ==");
    println!(
        "  - K0 (roaring) ns/pair GROWS with mean|miss| (5 intersections vs the missings bitmap)."
    );
    println!(
        "  - K2 (3-plane fused) ns/pair is ~CONSTANT (O(N/64), density- and missing-independent)"
    );
    println!("    and is the best in nearly every cell → the production routing is correct.");
    println!(
        "  - K5 (6 planes, only 5 AND-popcounts) ≈ K2 (6 planes, 9 AND-popcounts) for sparse:"
    );
    println!(
        "    cutting the AND-popcount work in half did NOT help → at 6 loaded planes the kernel"
    );
    println!(
        "    is bound by the per-word load + SIMD popcount-accumulate FLOOR, not the AND count."
    );
    println!(
        "  - K6 (2-bit, 4 planes loaded) is SLOWER than K2 despite 1/3 fewer bytes: the per-word"
    );
    println!(
        "    het/alt/miss re-derivation adds ALU that exceeds the bandwidth saved. So a naive"
    );
    println!(
        "    2-bit layout does NOT win on NEON; the floor is the 9 SIMD popcounts themselves."
    );
    println!(
        "  - Implication: per-pair NEON headroom is exhausted. Beating ~8µs needs FEWER popcounts"
    );
    println!(
        "    (PLINK-style 2-bit bit-trick kernel, ~3-4 popcounts) or x86 AVX2/AVX-512 (9-term is"
    );
    println!("    scalar on x86 today), or algorithmic pair-count / parallel-bandwidth wins.");
}
