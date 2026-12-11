//! Packed bit-plane fast path for dense LD r² / D' calculations.
//!
//! ## What this module is
//!
//! A drop-in alternative to the croaring `and_cardinality`-based
//! cross-counts inside the missing-free fast path of
//! [`empiroar_core::roaring_bit_counts::calculate_r2_cached`] and
//! [`empiroar_core::roaring_bit_counts::calculate_ld_metrics`]. The math is
//! deliberately **bit-for-bit identical**: this module only produces the
//! four integer cross-counts `(hh, ha, ah, aa)` more cheaply for dense
//! variants; every f64 op that consumes them is a verbatim transcription
//! of the canonical kernels' fast path. Bit-equality is asserted in
//! [`tests`] and at the engine-equality layer in
//! [`crate::ld_prune::tests`].
//!
//! ## Why
//!
//! Microbench evidence (see
//! [`examples/ld_pair_microbench.rs`](../../examples/ld_pair_microbench.rs)
//! and [`examples/ld_dense_kernel_bench.rs`](../../examples/ld_dense_kernel_bench.rs)):
//! a single dense×dense `calculate_r2_cached` call on a biobank-scale fixture
//! (N=500,000) costs ~90 µs because croaring runs four separate
//! intersections, each walking ~7 bitset containers with per-container
//! dispatch overhead, and we pay that overhead four times with no data
//! reuse between the calls. A fused scalar pass over packed `Vec<u64>`
//! planes drops the same pair to ~5 µs (17.85× single-thread); NEON
//! (Apple Silicon) drops it to ~3.7 µs (24×). Bit-equality validated on
//! every density class, tail-word boundary, and corner case.
//!
//! ## Where it does NOT help (kept on the croaring path)
//!
//! - **Sparse × sparse pairs.** croaring's array-container intersection
//!   costs O(min(|A|, |B|)); the packed path always costs O(N/64) words.
//!   For very low-MAC variants the packed path is *slower*. The
//!   [`DENSE_PACK_THRESHOLD`] gate keeps these on the croaring path.
//!
//! ## Has-missing dense pairs (hybrid kernel)
//!
//! Dense variants carrying missing genotypes still take a fast path:
//! the four genotype cross-counts `hh/ha/ah/aa` go through the same
//! packed kernel (they are inherently missing-safe), and the five
//! missingness-related intersections required by the missing-aware r²
//! / D' math (`m12`, `het1 & miss2`, `alt1 & miss2`, `het2 & miss1`,
//! `alt2 & miss1`) are computed with croaring `and_cardinality` —
//! cheap because post-QC `missings` is sparse. See
//! [`calculate_r2_dense_missing`] and [`calculate_ld_metrics_dense_missing`].
//!
//! ## Cross-arch SIMD dispatch
//!
//! [`dense_counts`] selects the best available backend exactly once per
//! process via a [`std::sync::OnceLock`] function pointer. Per-call cost
//! after the first call is one perfectly-predicted indirect call.
//!
//! - `aarch64`: NEON (`vandq_u8` + `vcntq_u8` + `vpadalq_u8`), always
//!   available.
//! - `x86_64` with AVX2 at runtime: Mula vectorized popcount
//!   (`_mm256_shuffle_epi8` 4-bit nibble lookup +
//!   `_mm256_sad_epu8` horizontal sum), 4 independent accumulators.
//! - Universal fallback: scalar 4-accumulator `count_ones()`. Already
//!   ~18× per-pair on aarch64 microbench; modern x86 lowers
//!   `u64::count_ones()` to the POPCNT instruction.

use std::sync::OnceLock;

#[path = "packed_dense/setup.rs"]
mod setup;

pub use setup::{
    calculate_r2_bitset_missing, pack, pack_bitmaps, r2_upper_bound_bitset_missing,
    r2_upper_bound_sparse_missing, should_build_miss_bitset, should_pack, use_fused_missing,
    CarrierIndices, DENSE_PACK_THRESHOLD, MISS_BITSET_THRESHOLD, MISS_FUSED_THRESHOLD,
};

/// Packed bit-planes for one variant's `hets` and `encoded_homs`
/// bitmaps. Each plane is `ceil(total_samples / 64)` u64 words with
/// sample `i` mapped to bit `i & 63` of word `i >> 6`. Bits past
/// `total_samples` are zero in BOTH planes, so word-level ANDs are
/// correct over the whole `Vec<u64>` without masking the tail.
///
/// Built whenever the variant is dense (see [`should_pack`]),
/// regardless of whether the variant carries missing genotypes.
/// The four packed cross-counts `hh/ha/ah/aa` are inherently
/// missing-safe — a sample marked `het` or `alt` in a variant is by
/// definition not missing in that variant — so the planes are reused
/// unchanged in both the missing-free and hybrid (missing-aware)
/// dense kernels. Construction cost (~1.3 ms at N=452k) is amortized
/// across the variant's lifetime in the LD window.
#[derive(Debug, Clone)]
pub struct PackedPlanes {
    pub(super) het: Vec<u64>,
    pub(super) alt: Vec<u64>,
    /// Missing-sample bit-plane. Same layout as `het`/`alt`; all-zero
    /// for a variant with no missing genotypes. Needed by the fused
    /// has-missing kernel ([`calculate_r2_dense_missing`]) which computes
    /// the five missingness terms (`m12`, `het1&miss2`, ...) as
    /// popcount-ANDs against this plane instead of croaring
    /// intersections.
    pub(super) miss: Vec<u64>,
    /// Number of u64 words per plane. Cached so the SIMD kernels do not
    /// have to call `len()` on every loop entry.
    pub(super) words: usize,
}

impl PackedPlanes {
    /// Number of u64 words per plane.
    #[inline]
    pub fn words(&self) -> usize {
        self.words
    }

    /// Read-only access to the het bit-plane.
    #[inline]
    pub fn het(&self) -> &[u64] {
        &self.het
    }

    /// Read-only access to the alt-hom bit-plane.
    #[inline]
    pub fn alt(&self) -> &[u64] {
        &self.alt
    }

    /// Read-only access to the missing bit-plane.
    #[inline]
    pub fn miss(&self) -> &[u64] {
        &self.miss
    }
}

// =====================================================================
// Counts dispatcher (runtime-resolved once)
// =====================================================================

type KernelFn = fn(&PackedPlanes, &PackedPlanes) -> (u64, u64, u64, u64);

static KERNEL: OnceLock<KernelFn> = OnceLock::new();

/// Compute the four cross-counts `(hh, ha, ah, aa)` for the
/// missing-free fast path. The first call resolves the best available
/// kernel (NEON / AVX2 / scalar) and caches it; subsequent calls are
/// one indirect function call plus the kernel work itself.
#[inline]
pub fn dense_counts(p1: &PackedPlanes, p2: &PackedPlanes) -> (u64, u64, u64, u64) {
    debug_assert_eq!(
        p1.words, p2.words,
        "dense_counts: plane lengths must agree (got {} vs {})",
        p1.words, p2.words
    );
    let kernel = *KERNEL.get_or_init(resolve_kernel);
    kernel(p1, p2)
}

fn resolve_kernel() -> KernelFn {
    #[cfg(target_arch = "aarch64")]
    {
        return dense_counts_neon_safe;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return dense_counts_avx2_safe;
        }
    }
    #[allow(unreachable_code)]
    {
        dense_counts_scalar
    }
}

// =====================================================================
// Kernel K1: portable scalar fused popcount-AND (universal fallback)
// =====================================================================

/// Universal scalar kernel: one pass over the four word arrays with
/// four independent `count_ones()` accumulators. On modern x86 this
/// lowers to the POPCNT instruction (per-word ~3 cycles); on aarch64 it
/// lowers to the SIMD `cnt` instruction via `fmov` shuffles. Either way
/// the fused single pass keeps `(h1, a1, h2, a2)` in registers across
/// the four ANDs, which is the dominant win over croaring's four
/// separate intersections.
pub fn dense_counts_scalar(p1: &PackedPlanes, p2: &PackedPlanes) -> (u64, u64, u64, u64) {
    let h1 = p1.het.as_slice();
    let a1 = p1.alt.as_slice();
    let h2 = p2.het.as_slice();
    let a2 = p2.alt.as_slice();
    let words = h1.len();
    let mut hh: u64 = 0;
    let mut ha: u64 = 0;
    let mut ah: u64 = 0;
    let mut aa: u64 = 0;
    for i in 0..words {
        let h1i = h1[i];
        let a1i = a1[i];
        let h2i = h2[i];
        let a2i = a2[i];
        hh += (h1i & h2i).count_ones() as u64;
        ha += (h1i & a2i).count_ones() as u64;
        ah += (a1i & h2i).count_ones() as u64;
        aa += (a1i & a2i).count_ones() as u64;
    }
    (hh, ha, ah, aa)
}

// =====================================================================
// Kernel K2: aarch64 NEON fused popcount-AND
// =====================================================================
//
// Process 16 bytes per iteration with vld1q_u8. For each of the four
// AND products: vandq_u8 → vcntq_u8 (per-byte popcount, range [0,8]) →
// vpadalq_u8 widening-pair-accumulate into a uint16x8_t accumulator.
//
// Overflow analysis: each vpadalq_u8 step adds at most 8+8=16 per u16
// lane. With N=500,000 we have 7813 u64 words = 62,504 bytes = 3,906
// full 16-byte chunks + 1 tail word. Max per u16 lane is 3,906×16 =
// 62,496, which fits in u16 (65,535). We can safely defer the
// u16 → u32 → u64 widening to a single end-of-loop horizontal reduction.

#[cfg(target_arch = "aarch64")]
fn dense_counts_neon_safe(p1: &PackedPlanes, p2: &PackedPlanes) -> (u64, u64, u64, u64) {
    // SAFETY: NEON is baseline aarch64; intrinsics are always available.
    unsafe { dense_counts_neon_impl(p1, p2) }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dense_counts_neon_impl(p1: &PackedPlanes, p2: &PackedPlanes) -> (u64, u64, u64, u64) {
    use std::arch::aarch64::{
        uint16x8_t, vaddlvq_u16, vandq_u8, vcntq_u8, vdupq_n_u16, vld1q_u8, vpadalq_u8,
    };

    let words = p1.words;
    let bytes = words * 8;
    let chunks = bytes / 16; // full 16-byte (= 2 u64) iterations
    let tail_words = words - chunks * 2; // 0 or 1 trailing u64

    let p_h1 = p1.het.as_ptr() as *const u8;
    let p_a1 = p1.alt.as_ptr() as *const u8;
    let p_h2 = p2.het.as_ptr() as *const u8;
    let p_a2 = p2.alt.as_ptr() as *const u8;

    let mut acc_hh: uint16x8_t = vdupq_n_u16(0);
    let mut acc_ha: uint16x8_t = vdupq_n_u16(0);
    let mut acc_ah: uint16x8_t = vdupq_n_u16(0);
    let mut acc_aa: uint16x8_t = vdupq_n_u16(0);

    let mut off = 0isize;
    for _ in 0..chunks {
        let vh1 = vld1q_u8(p_h1.offset(off));
        let va1 = vld1q_u8(p_a1.offset(off));
        let vh2 = vld1q_u8(p_h2.offset(off));
        let va2 = vld1q_u8(p_a2.offset(off));

        acc_hh = vpadalq_u8(acc_hh, vcntq_u8(vandq_u8(vh1, vh2)));
        acc_ha = vpadalq_u8(acc_ha, vcntq_u8(vandq_u8(vh1, va2)));
        acc_ah = vpadalq_u8(acc_ah, vcntq_u8(vandq_u8(va1, vh2)));
        acc_aa = vpadalq_u8(acc_aa, vcntq_u8(vandq_u8(va1, va2)));

        off += 16;
    }

    // `vaddlvq_u16` returns u32 = sum of all 8 u16 lanes (≤ 8 × 56,544
    // < 2^20), well within u32 — no overflow path.
    let mut hh = vaddlvq_u16(acc_hh) as u64;
    let mut ha = vaddlvq_u16(acc_ha) as u64;
    let mut ah = vaddlvq_u16(acc_ah) as u64;
    let mut aa = vaddlvq_u16(acc_aa) as u64;

    if tail_words > 0 {
        let i = words - 1;
        let h1i = p1.het[i];
        let a1i = p1.alt[i];
        let h2i = p2.het[i];
        let a2i = p2.alt[i];
        hh += (h1i & h2i).count_ones() as u64;
        ha += (h1i & a2i).count_ones() as u64;
        ah += (a1i & h2i).count_ones() as u64;
        aa += (a1i & a2i).count_ones() as u64;
    }

    (hh, ha, ah, aa)
}

// =====================================================================
// Kernel K3: x86_64 AVX2 Mula vectorized popcount
// =====================================================================
//
// Reference: Wojciech Mula, Nathan Kurz, Daniel Lemire,
// "Faster Population Counts Using AVX2 Instructions", arXiv:1611.07612.
// This is the same algorithm croaring uses internally for AVX2 popcount;
// having our own version means we can fuse it with the four ANDs in a
// single tight loop instead of going through croaring's per-container
// dispatch four times.
//
// Per 32-byte chunk (= 4 u64 words):
//   1. AND the two input vectors (one of `vh1`, `va1` against one of
//      `vh2`, `va2`).
//   2. Split each byte into low/high 4-bit nibbles.
//   3. Look up nibble popcount via _mm256_shuffle_epi8 (4-bit lookup
//      table replicated across both 128-bit lanes).
//   4. Sum the two nibble popcounts -> per-byte popcount in [0, 8].
//   5. Accumulate per-byte popcounts as bytes (max byte value after 8
//      iterations is 8 * 8 = 64 < 256, so we widen-accumulate every 8
//      chunks via _mm256_sad_epu8 into a u64 lane vector).
//
// We process chunks in batches of 8 (= 256 bytes) to bound the per-byte
// inner accumulator below 256 before widening.

#[cfg(target_arch = "x86_64")]
fn dense_counts_avx2_safe(p1: &PackedPlanes, p2: &PackedPlanes) -> (u64, u64, u64, u64) {
    // SAFETY: only invoked through the dispatcher AFTER
    // `is_x86_feature_detected!("avx2")` returned true.
    unsafe { dense_counts_avx2_impl(p1, p2) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dense_counts_avx2_impl(p1: &PackedPlanes, p2: &PackedPlanes) -> (u64, u64, u64, u64) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_and_si256, _mm256_loadu_si256, _mm256_sad_epu8,
        _mm256_set1_epi8, _mm256_setr_epi8, _mm256_setzero_si256, _mm256_storeu_si256,
    };

    // 4-bit nibble popcount table, replicated to both 128-bit lanes (so
    // _mm256_shuffle_epi8 — which operates within each 128-bit lane —
    // returns the right counts in both halves).
    let lookup: __m256i = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, // lane 0
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, // lane 1
    );
    let low_mask = _mm256_set1_epi8(0x0F);

    let words = p1.words;
    let bytes = words * 8;
    let chunks = bytes / 32; // full 32-byte (= 4 u64) iterations
    let tail_words = words - chunks * 4; // 0..=3 trailing u64

    let p_h1 = p1.het.as_ptr() as *const __m256i;
    let p_a1 = p1.alt.as_ptr() as *const __m256i;
    let p_h2 = p2.het.as_ptr() as *const __m256i;
    let p_a2 = p2.alt.as_ptr() as *const __m256i;

    // Per-byte popcount accumulators. We periodically widen these into
    // the u64 accumulators below before they can overflow a u8 lane.
    // Re-zeroed at the start of each batch/remainder block before use.
    let mut local_hh;
    let mut local_ha;
    let mut local_ah;
    let mut local_aa;

    // u64-lane accumulators (4 lanes per vector, summed at the end).
    let mut acc_hh = _mm256_setzero_si256();
    let mut acc_ha = _mm256_setzero_si256();
    let mut acc_ah = _mm256_setzero_si256();
    let mut acc_aa = _mm256_setzero_si256();

    // Process 8 chunks at a time (= 256 bytes) so the per-byte accumulator
    // can hold at most 8 * 8 = 64 < 256 before we widen.
    const BATCH: usize = 8;
    let full_batches = chunks / BATCH;
    let remainder_chunks = chunks - full_batches * BATCH;

    let mut off = 0isize;
    for _ in 0..full_batches {
        local_hh = _mm256_setzero_si256();
        local_ha = _mm256_setzero_si256();
        local_ah = _mm256_setzero_si256();
        local_aa = _mm256_setzero_si256();
        for _ in 0..BATCH {
            let vh1 = _mm256_loadu_si256(p_h1.offset(off));
            let va1 = _mm256_loadu_si256(p_a1.offset(off));
            let vh2 = _mm256_loadu_si256(p_h2.offset(off));
            let va2 = _mm256_loadu_si256(p_a2.offset(off));

            local_hh = popcount_add(local_hh, _mm256_and_si256(vh1, vh2), lookup, low_mask);
            local_ha = popcount_add(local_ha, _mm256_and_si256(vh1, va2), lookup, low_mask);
            local_ah = popcount_add(local_ah, _mm256_and_si256(va1, vh2), lookup, low_mask);
            local_aa = popcount_add(local_aa, _mm256_and_si256(va1, va2), lookup, low_mask);

            off += 1;
        }
        // Widen byte sums -> u64 lane sums via SAD with zero.
        let zero = _mm256_setzero_si256();
        acc_hh = _mm256_add_epi64(acc_hh, _mm256_sad_epu8(local_hh, zero));
        acc_ha = _mm256_add_epi64(acc_ha, _mm256_sad_epu8(local_ha, zero));
        acc_ah = _mm256_add_epi64(acc_ah, _mm256_sad_epu8(local_ah, zero));
        acc_aa = _mm256_add_epi64(acc_aa, _mm256_sad_epu8(local_aa, zero));
    }

    if remainder_chunks > 0 {
        local_hh = _mm256_setzero_si256();
        local_ha = _mm256_setzero_si256();
        local_ah = _mm256_setzero_si256();
        local_aa = _mm256_setzero_si256();
        for _ in 0..remainder_chunks {
            let vh1 = _mm256_loadu_si256(p_h1.offset(off));
            let va1 = _mm256_loadu_si256(p_a1.offset(off));
            let vh2 = _mm256_loadu_si256(p_h2.offset(off));
            let va2 = _mm256_loadu_si256(p_a2.offset(off));

            local_hh = popcount_add(local_hh, _mm256_and_si256(vh1, vh2), lookup, low_mask);
            local_ha = popcount_add(local_ha, _mm256_and_si256(vh1, va2), lookup, low_mask);
            local_ah = popcount_add(local_ah, _mm256_and_si256(va1, vh2), lookup, low_mask);
            local_aa = popcount_add(local_aa, _mm256_and_si256(va1, va2), lookup, low_mask);

            off += 1;
        }
        let zero = _mm256_setzero_si256();
        acc_hh = _mm256_add_epi64(acc_hh, _mm256_sad_epu8(local_hh, zero));
        acc_ha = _mm256_add_epi64(acc_ha, _mm256_sad_epu8(local_ha, zero));
        acc_ah = _mm256_add_epi64(acc_ah, _mm256_sad_epu8(local_ah, zero));
        acc_aa = _mm256_add_epi64(acc_aa, _mm256_sad_epu8(local_aa, zero));
    }

    let mut hh = horizontal_sum_u64(acc_hh);
    let mut ha = horizontal_sum_u64(acc_ha);
    let mut ah = horizontal_sum_u64(acc_ah);
    let mut aa = horizontal_sum_u64(acc_aa);

    // Tail: 0..=3 trailing u64 not covered by the 32-byte loop.
    if tail_words > 0 {
        let start = words - tail_words;
        for i in start..words {
            let h1i = p1.het[i];
            let a1i = p1.alt[i];
            let h2i = p2.het[i];
            let a2i = p2.alt[i];
            hh += (h1i & h2i).count_ones() as u64;
            ha += (h1i & a2i).count_ones() as u64;
            ah += (a1i & h2i).count_ones() as u64;
            aa += (a1i & a2i).count_ones() as u64;
        }
    }

    // Touch _mm256_storeu_si256 so the import remains valid even when
    // future inlining elides every use; the optimiser strips this.
    {
        let mut sink = [0u8; 32];
        _mm256_storeu_si256(sink.as_mut_ptr() as *mut __m256i, acc_hh);
        std::hint::black_box(sink);
    }

    (hh, ha, ah, aa)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn popcount_add(
    accum: std::arch::x86_64::__m256i,
    v: std::arch::x86_64::__m256i,
    lookup: std::arch::x86_64::__m256i,
    low_mask: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::{
        _mm256_add_epi8, _mm256_and_si256, _mm256_shuffle_epi8, _mm256_srli_epi16,
    };
    let lo = _mm256_and_si256(v, low_mask);
    let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
    let pop_lo = _mm256_shuffle_epi8(lookup, lo);
    let pop_hi = _mm256_shuffle_epi8(lookup, hi);
    _mm256_add_epi8(accum, _mm256_add_epi8(pop_lo, pop_hi))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn horizontal_sum_u64(v: std::arch::x86_64::__m256i) -> u64 {
    use std::arch::x86_64::{__m256i, _mm256_storeu_si256};
    let mut lanes = [0u64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, v);
    lanes[0] + lanes[1] + lanes[2] + lanes[3]
}

// =====================================================================
// Fused 9-term kernel (has-missing pairs)
// =====================================================================
//
// The has-missing r²/D' math needs nine integer terms: the four
// genotype cross-counts plus five missingness terms. Rather than the
// four packed cross-counts + five croaring intersections (which scale
// with `|missings|` and, in the realistic 0.5-5% WGS missing range,
// dominate per-pair cost because croaring stores `missings` as an
// expensive array container there), this kernel computes ALL NINE in a
// single fused popcount-AND pass over the six planes
// (`het1/alt1/miss1/het2/alt2/miss2`) — a fixed O(N/64) cost,
// independent of carrier density and missing rate. The
// `ld_missing_kernel_bench` microbench validated this is bit-identical
// to the croaring path and 2.4-93x faster across all density classes
// from ~0.5% missing upward.

/// The nine integer terms the has-missing r²/D' formula consumes:
/// the four genotype cross-counts and the five missingness terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Counts9 {
    pub hh: u64,
    pub ha: u64,
    pub ah: u64,
    pub aa: u64,
    pub m12: u64,
    pub h1_m2: u64,
    pub a1_m2: u64,
    pub h2_m1: u64,
    pub a2_m1: u64,
}

type Kernel9Fn = fn(&PackedPlanes, &PackedPlanes) -> Counts9;

static KERNEL9: OnceLock<Kernel9Fn> = OnceLock::new();

/// Compute all nine has-missing integer terms in one fused pass. First
/// call resolves the best available backend (NEON / scalar) and caches
/// it; subsequent calls are one indirect call plus the kernel work.
#[inline]
pub fn dense_counts9(p1: &PackedPlanes, p2: &PackedPlanes) -> Counts9 {
    debug_assert_eq!(
        p1.words, p2.words,
        "dense_counts9: plane lengths must agree (got {} vs {})",
        p1.words, p2.words
    );
    let kernel = *KERNEL9.get_or_init(resolve_kernel9);
    kernel(p1, p2)
}

fn resolve_kernel9() -> Kernel9Fn {
    #[cfg(target_arch = "aarch64")]
    {
        return dense_counts9_neon_safe;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return dense_counts9_avx2_safe;
        }
    }
    // Universal fallback: scalar `count_ones()` (lowers to POPCNT on
    // x86_64 without AVX2, and is correct everywhere).
    #[allow(unreachable_code)]
    {
        dense_counts9_scalar
    }
}

/// Universal scalar fused 9-accumulator popcount-AND over the six
/// planes. Tail bits past `total_samples` are zero in every plane, so
/// full-word ANDs over the whole vector are correct without masking.
pub fn dense_counts9_scalar(p1: &PackedPlanes, p2: &PackedPlanes) -> Counts9 {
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

// aarch64 NEON fused 9-accumulator popcount-AND. Same structure and
// overflow bound as `dense_counts_neon_impl` (each `vpadalq_u8` adds
// <= 16 per u16 lane; <= 3,534 chunks => <= 56,544 < 65,535, so the
// u16 lanes never overflow and `vaddlvq_u16` -> u32 holds the sum).
#[cfg(target_arch = "aarch64")]
fn dense_counts9_neon_safe(p1: &PackedPlanes, p2: &PackedPlanes) -> Counts9 {
    // SAFETY: NEON is baseline aarch64; intrinsics are always available.
    unsafe { dense_counts9_neon_impl(p1, p2) }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dense_counts9_neon_impl(p1: &PackedPlanes, p2: &PackedPlanes) -> Counts9 {
    use std::arch::aarch64::{
        uint16x8_t, vaddlvq_u16, vandq_u8, vcntq_u8, vdupq_n_u16, vld1q_u8, vpadalq_u8,
    };

    let words = p1.words;
    let bytes = words * 8;
    let chunks = bytes / 16; // full 16-byte (= 2 u64) iterations
    let tail_words = words - chunks * 2; // 0 or 1 trailing u64

    let p_h1 = p1.het.as_ptr() as *const u8;
    let p_a1 = p1.alt.as_ptr() as *const u8;
    let p_m1 = p1.miss.as_ptr() as *const u8;
    let p_h2 = p2.het.as_ptr() as *const u8;
    let p_a2 = p2.alt.as_ptr() as *const u8;
    let p_m2 = p2.miss.as_ptr() as *const u8;

    let mut acc_hh: uint16x8_t = vdupq_n_u16(0);
    let mut acc_ha: uint16x8_t = vdupq_n_u16(0);
    let mut acc_ah: uint16x8_t = vdupq_n_u16(0);
    let mut acc_aa: uint16x8_t = vdupq_n_u16(0);
    let mut acc_m12: uint16x8_t = vdupq_n_u16(0);
    let mut acc_h1m2: uint16x8_t = vdupq_n_u16(0);
    let mut acc_a1m2: uint16x8_t = vdupq_n_u16(0);
    let mut acc_h2m1: uint16x8_t = vdupq_n_u16(0);
    let mut acc_a2m1: uint16x8_t = vdupq_n_u16(0);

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

    let mut hh = vaddlvq_u16(acc_hh) as u64;
    let mut ha = vaddlvq_u16(acc_ha) as u64;
    let mut ah = vaddlvq_u16(acc_ah) as u64;
    let mut aa = vaddlvq_u16(acc_aa) as u64;
    let mut m12 = vaddlvq_u16(acc_m12) as u64;
    let mut h1_m2 = vaddlvq_u16(acc_h1m2) as u64;
    let mut a1_m2 = vaddlvq_u16(acc_a1m2) as u64;
    let mut h2_m1 = vaddlvq_u16(acc_h2m1) as u64;
    let mut a2_m1 = vaddlvq_u16(acc_a2m1) as u64;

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

// =====================================================================
// x86_64 AVX2 fused 9-term kernel
// =====================================================================
//
// The 9-term kernel has nine accumulators; keeping nine byte-local AND
// nine u64-lane AVX2 accumulators (plus the Mula lookup table and
// low-nibble mask) live across a batch would need ~20 YMM registers, but
// only 16 exist — heavy spilling. So we compute it as TWO sub-passes,
// each within the 16-register budget and each reusing the proven Mula
// shuffle-popcount path (`popcount_add` / `_mm256_sad_epu8` widening,
// `BATCH = 8` chunks so a u8 byte-lane never exceeds 8*8 = 64 < 256):
//
//   pass 1 = the existing 4-term `dense_counts_avx2_impl` (hh/ha/ah/aa);
//   pass 2 = `missing5_avx2_impl` (m12, h1_m2, a1_m2, h2_m1, a2_m1).
//
// pass 2 re-reads h1/a1/h2/a2, but those planes are L2-hot from pass 1 and
// the kernel is popcount-compute-bound, so the extra loads hide under the
// shuffle/add work. Bit-identical to `dense_counts9_scalar` (same nine
// integers); validated against it in `tests` whenever AVX2 is detected.

/// The five has-missing terms `(m12, h1_m2, a1_m2, h2_m1, a2_m1)` via the
/// AVX2 Mula shuffle-popcount, same structure as `dense_counts_avx2_impl`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn missing5_avx2_impl(p1: &PackedPlanes, p2: &PackedPlanes) -> (u64, u64, u64, u64, u64) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_and_si256, _mm256_loadu_si256, _mm256_sad_epu8,
        _mm256_set1_epi8, _mm256_setr_epi8, _mm256_setzero_si256,
    };

    let lookup: __m256i = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, // lane 0
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, // lane 1
    );
    let low_mask = _mm256_set1_epi8(0x0F);

    let words = p1.words;
    let bytes = words * 8;
    let chunks = bytes / 32; // full 32-byte (= 4 u64) iterations
    let tail_words = words - chunks * 4; // 0..=3 trailing u64

    let p_h1 = p1.het.as_ptr() as *const __m256i;
    let p_a1 = p1.alt.as_ptr() as *const __m256i;
    let p_m1 = p1.miss.as_ptr() as *const __m256i;
    let p_h2 = p2.het.as_ptr() as *const __m256i;
    let p_a2 = p2.alt.as_ptr() as *const __m256i;
    let p_m2 = p2.miss.as_ptr() as *const __m256i;

    // Per-byte popcount accumulators, periodically widened into the
    // u64-lane accumulators before a u8 lane can overflow.
    // Re-zeroed at the start of each batch/remainder block before use.
    let mut local_m12;
    let mut local_h1m2;
    let mut local_a1m2;
    let mut local_h2m1;
    let mut local_a2m1;

    // u64-lane accumulators (4 lanes per vector, summed at the end).
    let mut acc_m12 = _mm256_setzero_si256();
    let mut acc_h1m2 = _mm256_setzero_si256();
    let mut acc_a1m2 = _mm256_setzero_si256();
    let mut acc_h2m1 = _mm256_setzero_si256();
    let mut acc_a2m1 = _mm256_setzero_si256();

    // Process 8 chunks at a time (= 256 bytes) so the per-byte accumulator
    // can hold at most 8 * 8 = 64 < 256 before we widen.
    const BATCH: usize = 8;
    let full_batches = chunks / BATCH;
    let remainder_chunks = chunks - full_batches * BATCH;

    let mut off = 0isize;
    for _ in 0..full_batches {
        local_m12 = _mm256_setzero_si256();
        local_h1m2 = _mm256_setzero_si256();
        local_a1m2 = _mm256_setzero_si256();
        local_h2m1 = _mm256_setzero_si256();
        local_a2m1 = _mm256_setzero_si256();
        for _ in 0..BATCH {
            let vh1 = _mm256_loadu_si256(p_h1.offset(off));
            let va1 = _mm256_loadu_si256(p_a1.offset(off));
            let vm1 = _mm256_loadu_si256(p_m1.offset(off));
            let vh2 = _mm256_loadu_si256(p_h2.offset(off));
            let va2 = _mm256_loadu_si256(p_a2.offset(off));
            let vm2 = _mm256_loadu_si256(p_m2.offset(off));

            local_m12 = popcount_add(local_m12, _mm256_and_si256(vm1, vm2), lookup, low_mask);
            local_h1m2 = popcount_add(local_h1m2, _mm256_and_si256(vh1, vm2), lookup, low_mask);
            local_a1m2 = popcount_add(local_a1m2, _mm256_and_si256(va1, vm2), lookup, low_mask);
            local_h2m1 = popcount_add(local_h2m1, _mm256_and_si256(vh2, vm1), lookup, low_mask);
            local_a2m1 = popcount_add(local_a2m1, _mm256_and_si256(va2, vm1), lookup, low_mask);

            off += 1;
        }
        let zero = _mm256_setzero_si256();
        acc_m12 = _mm256_add_epi64(acc_m12, _mm256_sad_epu8(local_m12, zero));
        acc_h1m2 = _mm256_add_epi64(acc_h1m2, _mm256_sad_epu8(local_h1m2, zero));
        acc_a1m2 = _mm256_add_epi64(acc_a1m2, _mm256_sad_epu8(local_a1m2, zero));
        acc_h2m1 = _mm256_add_epi64(acc_h2m1, _mm256_sad_epu8(local_h2m1, zero));
        acc_a2m1 = _mm256_add_epi64(acc_a2m1, _mm256_sad_epu8(local_a2m1, zero));
    }

    if remainder_chunks > 0 {
        local_m12 = _mm256_setzero_si256();
        local_h1m2 = _mm256_setzero_si256();
        local_a1m2 = _mm256_setzero_si256();
        local_h2m1 = _mm256_setzero_si256();
        local_a2m1 = _mm256_setzero_si256();
        for _ in 0..remainder_chunks {
            let vh1 = _mm256_loadu_si256(p_h1.offset(off));
            let va1 = _mm256_loadu_si256(p_a1.offset(off));
            let vm1 = _mm256_loadu_si256(p_m1.offset(off));
            let vh2 = _mm256_loadu_si256(p_h2.offset(off));
            let va2 = _mm256_loadu_si256(p_a2.offset(off));
            let vm2 = _mm256_loadu_si256(p_m2.offset(off));

            local_m12 = popcount_add(local_m12, _mm256_and_si256(vm1, vm2), lookup, low_mask);
            local_h1m2 = popcount_add(local_h1m2, _mm256_and_si256(vh1, vm2), lookup, low_mask);
            local_a1m2 = popcount_add(local_a1m2, _mm256_and_si256(va1, vm2), lookup, low_mask);
            local_h2m1 = popcount_add(local_h2m1, _mm256_and_si256(vh2, vm1), lookup, low_mask);
            local_a2m1 = popcount_add(local_a2m1, _mm256_and_si256(va2, vm1), lookup, low_mask);

            off += 1;
        }
        let zero = _mm256_setzero_si256();
        acc_m12 = _mm256_add_epi64(acc_m12, _mm256_sad_epu8(local_m12, zero));
        acc_h1m2 = _mm256_add_epi64(acc_h1m2, _mm256_sad_epu8(local_h1m2, zero));
        acc_a1m2 = _mm256_add_epi64(acc_a1m2, _mm256_sad_epu8(local_a1m2, zero));
        acc_h2m1 = _mm256_add_epi64(acc_h2m1, _mm256_sad_epu8(local_h2m1, zero));
        acc_a2m1 = _mm256_add_epi64(acc_a2m1, _mm256_sad_epu8(local_a2m1, zero));
    }

    let mut m12 = horizontal_sum_u64(acc_m12);
    let mut h1_m2 = horizontal_sum_u64(acc_h1m2);
    let mut a1_m2 = horizontal_sum_u64(acc_a1m2);
    let mut h2_m1 = horizontal_sum_u64(acc_h2m1);
    let mut a2_m1 = horizontal_sum_u64(acc_a2m1);

    // Tail: 0..=3 trailing u64 not covered by the 32-byte loop.
    if tail_words > 0 {
        let start = words - tail_words;
        for i in start..words {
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
    }

    (m12, h1_m2, a1_m2, h2_m1, a2_m1)
}

/// AVX2 fused 9-term kernel: the 4-term genotype pass plus the 5-term
/// missing pass, assembled into [`Counts9`]. Bit-identical to
/// [`dense_counts9_scalar`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dense_counts9_avx2_impl(p1: &PackedPlanes, p2: &PackedPlanes) -> Counts9 {
    let (hh, ha, ah, aa) = dense_counts_avx2_impl(p1, p2);
    let (m12, h1_m2, a1_m2, h2_m1, a2_m1) = missing5_avx2_impl(p1, p2);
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

/// Safe wrapper for the dispatcher. Only reached after
/// `is_x86_feature_detected!("avx2")` in [`resolve_kernel9`].
#[cfg(target_arch = "x86_64")]
fn dense_counts9_avx2_safe(p1: &PackedPlanes, p2: &PackedPlanes) -> Counts9 {
    // SAFETY: only invoked through the dispatcher AFTER
    // `is_x86_feature_detected!("avx2")` returned true.
    unsafe { dense_counts9_avx2_impl(p1, p2) }
}

#[path = "packed_dense/metrics.rs"]
mod metrics;

pub use metrics::{
    calculate_ld_metrics_dense, calculate_ld_metrics_dense_missing,
    calculate_ld_metrics_signed_dense, calculate_ld_metrics_signed_dense_missing,
    calculate_r2_dense, calculate_r2_dense_missing,
};

#[cfg(test)]
#[path = "packed_dense/tests.rs"]
mod tests;
