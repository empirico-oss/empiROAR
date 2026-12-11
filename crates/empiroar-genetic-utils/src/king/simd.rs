//! Vectorized sample-major KING pair kernel (NEON / AVX2).
//!
//! Full-block path only: no skip mask, every variant in the block. Matches
//! [`super::bitplane::add_word`] bit-for-bit. Partial ranges and skip masks
//! stay on the scalar path in `bitplane`. The hot filtered path writes
//! packed [`KingCountsU32`] slots directly so no per-row `KingCounts` slab
//! is allocated.

use empiroar_core::king_counts::KingCounts;

use super::bitplane::{add_word, SampleMajorBlock};
use super::counts32::KingCountsU32;

/// Fold one dense word / pair update into packed `u32` slots.
#[inline]
fn fold_word(dst: &mut KingCountsU32, src: &KingCounts) {
    dst.add_ibs0(src.ibs0 as u32);
    dst.add_hethet(src.hethet as u32);
    dst.add_het_lo(src.het1_hom2 as u32);
    dst.add_het_hi(src.het2_hom1 as u32);
    dst.add_homhom(src.homhom as u32);
}

/// Add variants of sample `i` against samples `j_lo..j_hi` over the full block.
/// `out[j - j_lo]` receives the counts. No skip mask. Equivalent to
/// `accumulate_row_range` with `skip = None`.
pub(crate) fn accumulate_row_simd(
    block: &SampleMajorBlock,
    i: usize,
    j_lo: usize,
    j_hi: usize,
    out: &mut [KingCounts],
) {
    debug_assert_eq!(out.len(), j_hi - j_lo);
    if j_lo == j_hi {
        return;
    }
    // Tests and non-filtered callers. Pack into u32 slots then widen; the
    // filtered path uses [`accumulate_row_simd_u32`] and never builds this.
    let mut packed = vec![KingCountsU32::default(); out.len()];
    accumulate_row_simd_u32(block, i, j_lo, j_hi, &mut packed);
    for (dst, src) in out.iter_mut().zip(packed.iter()) {
        let c = src.as_dense_counts();
        dst.ibs0 += c.ibs0;
        dst.hethet += c.hethet;
        dst.het1_hom2 += c.het1_hom2;
        dst.het2_hom1 += c.het2_hom1;
        dst.homhom += c.homhom;
    }
}

/// Add variants of sample `i` against samples `j_lo..j_hi` over the full block
/// into packed `u32` slots. No skip mask. Same bit formulas as
/// [`accumulate_row_simd`].
pub(crate) fn accumulate_row_simd_u32(
    block: &SampleMajorBlock,
    i: usize,
    j_lo: usize,
    j_hi: usize,
    out: &mut [KingCountsU32],
) {
    debug_assert!(j_lo <= j_hi);
    debug_assert!(j_hi <= i);
    debug_assert!(i < block.n_samples);
    debug_assert_eq!(out.len(), j_hi - j_lo);
    if j_lo == j_hi {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline aarch64.
    unsafe {
        accumulate_row_vectorized(block, i, j_lo, out)
    }

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected above.
        return unsafe { accumulate_row_vectorized(block, i, j_lo, out) };
    }

    #[cfg(not(target_arch = "aarch64"))]
    accumulate_row_scalar_u32(block, i, j_lo, out);
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
unsafe fn accumulate_row_vectorized(
    block: &SampleMajorBlock,
    i: usize,
    j_lo: usize,
    out: &mut [KingCountsU32],
) {
    #[cfg(target_arch = "x86_64")]
    use self::{accumulate_pair2_avx2 as pair2, accumulate_pair_avx2 as pair};
    #[cfg(target_arch = "aarch64")]
    use self::{accumulate_pair2_neon as pair2, accumulate_pair_neon as pair};

    // Each AVX2 vector (4 words) adds at most 8 to a byte lane. Each NEON
    // vector (2 words) adds at most 16 to a halfword lane. Flush complete
    // vectors to the packed u32 record before the narrow sum can wrap.
    #[cfg(target_arch = "x86_64")]
    const BATCH_WORDS: usize = (u8::MAX as usize / 8) * 4;
    #[cfg(target_arch = "aarch64")]
    const BATCH_WORDS: usize = (u16::MAX as usize / 16) * 2;

    let wps = block.words_per_sample;
    let full_words = block.n_variants / 64;
    let tail = block.n_variants % 64;
    let i_base = i * wps;
    for (offset, dst) in out.chunks_mut(2).enumerate() {
        let j_base = (j_lo + 2 * offset) * wps;
        for w in (0..full_words).step_by(BATCH_WORDS) {
            let len = (full_words - w).min(BATCH_WORDS);
            match dst {
                [a, b] => pair2(block, i_base + w, j_base + w, j_base + wps + w, len, a, b),
                [a] => pair(block, i_base + w, j_base + w, len, a),
                _ => unreachable!(),
            }
        }
        if tail != 0 {
            for (p, slot) in dst.iter_mut().enumerate() {
                fold_tail(block, i_base, j_base + p * wps, full_words, tail, slot);
            }
        }
    }
}

#[inline]
fn fold_tail(
    block: &SampleMajorBlock,
    i_base: usize,
    j_base: usize,
    full_words: usize,
    tail: usize,
    out: &mut KingCountsU32,
) {
    let live = (1u64 << tail) - 1;
    let w = full_words;
    let mut tmp = KingCounts::default();
    add_word(
        block.lo[j_base + w],
        block.hi[j_base + w],
        block.lo[i_base + w],
        block.hi[i_base + w],
        live,
        &mut tmp,
    );
    fold_word(out, &tmp);
}

#[cfg(not(target_arch = "aarch64"))]
#[allow(dead_code)] // used on x86_64 without AVX2 and on non-aarch64/non-x86
fn accumulate_row_scalar_u32(
    block: &SampleMajorBlock,
    i: usize,
    j_lo: usize,
    out: &mut [KingCountsU32],
) {
    let wps = block.words_per_sample;
    let i_base = i * wps;
    let full_words = block.n_variants / 64;
    let tail = block.n_variants % 64;
    for (offset, slot) in out.iter_mut().enumerate() {
        let j_base = (j_lo + offset) * wps;
        let mut tmp = KingCounts::default();
        for w in 0..full_words {
            add_word(
                block.lo[j_base + w],
                block.hi[j_base + w],
                block.lo[i_base + w],
                block.hi[i_base + w],
                u64::MAX,
                &mut tmp,
            );
        }
        if tail != 0 {
            let live = (1u64 << tail) - 1;
            let w = full_words;
            add_word(
                block.lo[j_base + w],
                block.hi[j_base + w],
                block.lo[i_base + w],
                block.hi[i_base + w],
                live,
                &mut tmp,
            );
        }
        fold_word(slot, &tmp);
    }
}

// =====================================================================
// aarch64 NEON
// =====================================================================
//
// 16 bytes (= 2 full u64 words) per step. Masks match add_word with live=MAX:
//   hom = ~lo, het = lo & ~hi, both_hom, ibs0, hethet, het1_hom2, het2_hom1.
// vcntq_u8 + vpadalq_u8 into u16 accumulators.

#[cfg(target_arch = "aarch64")]
unsafe fn accumulate_pair_neon(
    block: &SampleMajorBlock,
    i_base: usize,
    j_base: usize,
    full_words: usize,
    out: &mut KingCountsU32,
) {
    use std::arch::aarch64::{
        uint16x8_t, vaddlvq_u16, vandq_u8, vbicq_u8, vcntq_u8, vdupq_n_u16, veorq_u8, vld1q_u8,
        vmvnq_u8, vpadalq_u8,
    };

    let chunks = full_words / 2;
    let rem = full_words % 2;

    let p_lo_i = block.lo.as_ptr().add(i_base) as *const u8;
    let p_hi_i = block.hi.as_ptr().add(i_base) as *const u8;
    let p_lo_j = block.lo.as_ptr().add(j_base) as *const u8;
    let p_hi_j = block.hi.as_ptr().add(j_base) as *const u8;

    let mut acc_homhom: uint16x8_t = vdupq_n_u16(0);
    let mut acc_ibs0: uint16x8_t = vdupq_n_u16(0);
    let mut acc_hethet: uint16x8_t = vdupq_n_u16(0);
    let mut acc_het1_hom2: uint16x8_t = vdupq_n_u16(0);
    let mut acc_het2_hom1: uint16x8_t = vdupq_n_u16(0);

    let mut off = 0isize;
    for _ in 0..chunks {
        let lo_i = vld1q_u8(p_lo_i.offset(off));
        let hi_i = vld1q_u8(p_hi_i.offset(off));
        let lo_j = vld1q_u8(p_lo_j.offset(off));
        let hi_j = vld1q_u8(p_hi_j.offset(off));

        let hom_j = vmvnq_u8(lo_j);
        let hom_i = vmvnq_u8(lo_i);
        let both_hom = vandq_u8(hom_j, hom_i);
        let ibs0 = vandq_u8(both_hom, veorq_u8(hi_j, hi_i));
        let het_j = vbicq_u8(lo_j, hi_j);
        let het_i = vbicq_u8(lo_i, hi_i);
        let hethet = vandq_u8(het_j, het_i);
        let het1_hom2 = vandq_u8(het_j, hom_i);
        let het2_hom1 = vandq_u8(het_i, hom_j);

        acc_homhom = vpadalq_u8(acc_homhom, vcntq_u8(both_hom));
        acc_ibs0 = vpadalq_u8(acc_ibs0, vcntq_u8(ibs0));
        acc_hethet = vpadalq_u8(acc_hethet, vcntq_u8(hethet));
        acc_het1_hom2 = vpadalq_u8(acc_het1_hom2, vcntq_u8(het1_hom2));
        acc_het2_hom1 = vpadalq_u8(acc_het2_hom1, vcntq_u8(het2_hom1));

        off += 16;
    }

    out.add_homhom(vaddlvq_u16(acc_homhom));
    out.add_ibs0(vaddlvq_u16(acc_ibs0));
    out.add_hethet(vaddlvq_u16(acc_hethet));
    out.add_het_lo(vaddlvq_u16(acc_het1_hom2));
    out.add_het_hi(vaddlvq_u16(acc_het2_hom1));

    if rem != 0 {
        let w = full_words - 1;
        let mut tmp = KingCounts::default();
        add_word(
            block.lo[j_base + w],
            block.hi[j_base + w],
            block.lo[i_base + w],
            block.hi[i_base + w],
            u64::MAX,
            &mut tmp,
        );
        fold_word(out, &tmp);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn accumulate_pair2_neon(
    block: &SampleMajorBlock,
    i_base: usize,
    j0_base: usize,
    j1_base: usize,
    full_words: usize,
    out0: &mut KingCountsU32,
    out1: &mut KingCountsU32,
) {
    use std::arch::aarch64::{
        uint16x8_t, vaddlvq_u16, vandq_u8, vbicq_u8, vcntq_u8, vdupq_n_u16, veorq_u8, vld1q_u8,
        vmvnq_u8, vpadalq_u8,
    };

    let chunks = full_words / 2;
    let rem = full_words % 2;

    let p_lo_i = block.lo.as_ptr().add(i_base) as *const u8;
    let p_hi_i = block.hi.as_ptr().add(i_base) as *const u8;
    let p_lo_j0 = block.lo.as_ptr().add(j0_base) as *const u8;
    let p_hi_j0 = block.hi.as_ptr().add(j0_base) as *const u8;
    let p_lo_j1 = block.lo.as_ptr().add(j1_base) as *const u8;
    let p_hi_j1 = block.hi.as_ptr().add(j1_base) as *const u8;

    let mut acc0_homhom: uint16x8_t = vdupq_n_u16(0);
    let mut acc0_ibs0: uint16x8_t = vdupq_n_u16(0);
    let mut acc0_hethet: uint16x8_t = vdupq_n_u16(0);
    let mut acc0_het1_hom2: uint16x8_t = vdupq_n_u16(0);
    let mut acc0_het2_hom1: uint16x8_t = vdupq_n_u16(0);

    let mut acc1_homhom: uint16x8_t = vdupq_n_u16(0);
    let mut acc1_ibs0: uint16x8_t = vdupq_n_u16(0);
    let mut acc1_hethet: uint16x8_t = vdupq_n_u16(0);
    let mut acc1_het1_hom2: uint16x8_t = vdupq_n_u16(0);
    let mut acc1_het2_hom1: uint16x8_t = vdupq_n_u16(0);

    let mut off = 0isize;
    for _ in 0..chunks {
        let lo_i = vld1q_u8(p_lo_i.offset(off));
        let hi_i = vld1q_u8(p_hi_i.offset(off));
        let hom_i = vmvnq_u8(lo_i);
        let het_i = vbicq_u8(lo_i, hi_i);

        let lo_j0 = vld1q_u8(p_lo_j0.offset(off));
        let hi_j0 = vld1q_u8(p_hi_j0.offset(off));
        let hom_j0 = vmvnq_u8(lo_j0);
        let both_hom0 = vandq_u8(hom_j0, hom_i);
        let ibs0_0 = vandq_u8(both_hom0, veorq_u8(hi_j0, hi_i));
        let het_j0 = vbicq_u8(lo_j0, hi_j0);
        acc0_homhom = vpadalq_u8(acc0_homhom, vcntq_u8(both_hom0));
        acc0_ibs0 = vpadalq_u8(acc0_ibs0, vcntq_u8(ibs0_0));
        acc0_hethet = vpadalq_u8(acc0_hethet, vcntq_u8(vandq_u8(het_j0, het_i)));
        acc0_het1_hom2 = vpadalq_u8(acc0_het1_hom2, vcntq_u8(vandq_u8(het_j0, hom_i)));
        acc0_het2_hom1 = vpadalq_u8(acc0_het2_hom1, vcntq_u8(vandq_u8(het_i, hom_j0)));

        let lo_j1 = vld1q_u8(p_lo_j1.offset(off));
        let hi_j1 = vld1q_u8(p_hi_j1.offset(off));
        let hom_j1 = vmvnq_u8(lo_j1);
        let both_hom1 = vandq_u8(hom_j1, hom_i);
        let ibs0_1 = vandq_u8(both_hom1, veorq_u8(hi_j1, hi_i));
        let het_j1 = vbicq_u8(lo_j1, hi_j1);
        acc1_homhom = vpadalq_u8(acc1_homhom, vcntq_u8(both_hom1));
        acc1_ibs0 = vpadalq_u8(acc1_ibs0, vcntq_u8(ibs0_1));
        acc1_hethet = vpadalq_u8(acc1_hethet, vcntq_u8(vandq_u8(het_j1, het_i)));
        acc1_het1_hom2 = vpadalq_u8(acc1_het1_hom2, vcntq_u8(vandq_u8(het_j1, hom_i)));
        acc1_het2_hom1 = vpadalq_u8(acc1_het2_hom1, vcntq_u8(vandq_u8(het_i, hom_j1)));

        off += 16;
    }

    out0.add_homhom(vaddlvq_u16(acc0_homhom));
    out0.add_ibs0(vaddlvq_u16(acc0_ibs0));
    out0.add_hethet(vaddlvq_u16(acc0_hethet));
    out0.add_het_lo(vaddlvq_u16(acc0_het1_hom2));
    out0.add_het_hi(vaddlvq_u16(acc0_het2_hom1));

    out1.add_homhom(vaddlvq_u16(acc1_homhom));
    out1.add_ibs0(vaddlvq_u16(acc1_ibs0));
    out1.add_hethet(vaddlvq_u16(acc1_hethet));
    out1.add_het_lo(vaddlvq_u16(acc1_het1_hom2));
    out1.add_het_hi(vaddlvq_u16(acc1_het2_hom1));

    if rem != 0 {
        let w = full_words - 1;
        let mut tmp0 = KingCounts::default();
        add_word(
            block.lo[j0_base + w],
            block.hi[j0_base + w],
            block.lo[i_base + w],
            block.hi[i_base + w],
            u64::MAX,
            &mut tmp0,
        );
        fold_word(out0, &tmp0);
        let mut tmp1 = KingCounts::default();
        add_word(
            block.lo[j1_base + w],
            block.hi[j1_base + w],
            block.lo[i_base + w],
            block.hi[i_base + w],
            u64::MAX,
            &mut tmp1,
        );
        fold_word(out1, &tmp1);
    }
}

// =====================================================================
// x86_64 AVX2 (Mula nibble-lookup popcount)
// =====================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_pair_avx2(
    block: &SampleMajorBlock,
    i_base: usize,
    j_base: usize,
    full_words: usize,
    out: &mut KingCountsU32,
) {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_andnot_si256, _mm256_loadu_si256, _mm256_sad_epu8,
        _mm256_set1_epi8, _mm256_setr_epi8, _mm256_setzero_si256, _mm256_xor_si256,
    };

    let lookup: __m256i = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, // lane 0
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, // lane 1
    );
    let low_mask = _mm256_set1_epi8(0x0F);

    let chunks = full_words / 4;
    let rem = full_words % 4;

    let p_lo_i = block.lo.as_ptr().add(i_base) as *const __m256i;
    let p_hi_i = block.hi.as_ptr().add(i_base) as *const __m256i;
    let p_lo_j = block.lo.as_ptr().add(j_base) as *const __m256i;
    let p_hi_j = block.hi.as_ptr().add(j_base) as *const __m256i;

    let mut local_homhom = _mm256_setzero_si256();
    let mut local_ibs0 = _mm256_setzero_si256();
    let mut local_hethet = _mm256_setzero_si256();
    let mut local_het1_hom2 = _mm256_setzero_si256();
    let mut local_het2_hom1 = _mm256_setzero_si256();

    for off in 0..chunks {
        let off = off as isize;
        let lo_i = _mm256_loadu_si256(p_lo_i.offset(off));
        let hi_i = _mm256_loadu_si256(p_hi_i.offset(off));
        let lo_j = _mm256_loadu_si256(p_lo_j.offset(off));
        let hi_j = _mm256_loadu_si256(p_hi_j.offset(off));

        // andnot(a, b) = ~a & b
        let hom_j = _mm256_andnot_si256(lo_j, _mm256_set1_epi8(-1));
        let hom_i = _mm256_andnot_si256(lo_i, _mm256_set1_epi8(-1));
        let both_hom = _mm256_and_si256(hom_j, hom_i);
        let ibs0 = _mm256_and_si256(both_hom, _mm256_xor_si256(hi_j, hi_i));
        let het_j = _mm256_andnot_si256(hi_j, lo_j);
        let het_i = _mm256_andnot_si256(hi_i, lo_i);
        let hethet = _mm256_and_si256(het_j, het_i);
        let het1_hom2 = _mm256_and_si256(het_j, hom_i);
        let het2_hom1 = _mm256_and_si256(het_i, hom_j);

        local_homhom = popcount_add(local_homhom, both_hom, lookup, low_mask);
        local_ibs0 = popcount_add(local_ibs0, ibs0, lookup, low_mask);
        local_hethet = popcount_add(local_hethet, hethet, lookup, low_mask);
        local_het1_hom2 = popcount_add(local_het1_hom2, het1_hom2, lookup, low_mask);
        local_het2_hom1 = popcount_add(local_het2_hom1, het2_hom1, lookup, low_mask);
    }

    let zero = _mm256_setzero_si256();
    out.add_homhom(horizontal_sum_u64(_mm256_sad_epu8(local_homhom, zero)) as u32);
    out.add_ibs0(horizontal_sum_u64(_mm256_sad_epu8(local_ibs0, zero)) as u32);
    out.add_hethet(horizontal_sum_u64(_mm256_sad_epu8(local_hethet, zero)) as u32);
    out.add_het_lo(horizontal_sum_u64(_mm256_sad_epu8(local_het1_hom2, zero)) as u32);
    out.add_het_hi(horizontal_sum_u64(_mm256_sad_epu8(local_het2_hom1, zero)) as u32);

    if rem != 0 {
        let start = full_words - rem;
        let mut tmp = KingCounts::default();
        for w in start..full_words {
            add_word(
                block.lo[j_base + w],
                block.hi[j_base + w],
                block.lo[i_base + w],
                block.hi[i_base + w],
                u64::MAX,
                &mut tmp,
            );
        }
        fold_word(out, &tmp);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_pair2_avx2(
    block: &SampleMajorBlock,
    i_base: usize,
    j0_base: usize,
    j1_base: usize,
    full_words: usize,
    out0: &mut KingCountsU32,
    out1: &mut KingCountsU32,
) {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_andnot_si256, _mm256_loadu_si256, _mm256_sad_epu8,
        _mm256_set1_epi8, _mm256_setr_epi8, _mm256_setzero_si256, _mm256_xor_si256,
    };

    let lookup: __m256i = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, // lane 0
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, // lane 1
    );
    let low_mask = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi8(-1);

    let chunks = full_words / 4;
    let rem = full_words % 4;

    let p_lo_i = block.lo.as_ptr().add(i_base) as *const __m256i;
    let p_hi_i = block.hi.as_ptr().add(i_base) as *const __m256i;
    let p_lo_j0 = block.lo.as_ptr().add(j0_base) as *const __m256i;
    let p_hi_j0 = block.hi.as_ptr().add(j0_base) as *const __m256i;
    let p_lo_j1 = block.lo.as_ptr().add(j1_base) as *const __m256i;
    let p_hi_j1 = block.hi.as_ptr().add(j1_base) as *const __m256i;

    let mut local0_homhom = _mm256_setzero_si256();
    let mut local0_ibs0 = _mm256_setzero_si256();
    let mut local0_hethet = _mm256_setzero_si256();
    let mut local0_het1_hom2 = _mm256_setzero_si256();
    let mut local0_het2_hom1 = _mm256_setzero_si256();

    let mut local1_homhom = _mm256_setzero_si256();
    let mut local1_ibs0 = _mm256_setzero_si256();
    let mut local1_hethet = _mm256_setzero_si256();
    let mut local1_het1_hom2 = _mm256_setzero_si256();
    let mut local1_het2_hom1 = _mm256_setzero_si256();

    for off in 0..chunks {
        let off = off as isize;
        let lo_i = _mm256_loadu_si256(p_lo_i.offset(off));
        let hi_i = _mm256_loadu_si256(p_hi_i.offset(off));
        let hom_i = _mm256_andnot_si256(lo_i, ones);
        let het_i = _mm256_andnot_si256(hi_i, lo_i);

        let lo_j0 = _mm256_loadu_si256(p_lo_j0.offset(off));
        let hi_j0 = _mm256_loadu_si256(p_hi_j0.offset(off));
        let hom_j0 = _mm256_andnot_si256(lo_j0, ones);
        let both_hom0 = _mm256_and_si256(hom_j0, hom_i);
        let ibs0_0 = _mm256_and_si256(both_hom0, _mm256_xor_si256(hi_j0, hi_i));
        let het_j0 = _mm256_andnot_si256(hi_j0, lo_j0);
        local0_homhom = popcount_add(local0_homhom, both_hom0, lookup, low_mask);
        local0_ibs0 = popcount_add(local0_ibs0, ibs0_0, lookup, low_mask);
        local0_hethet = popcount_add(
            local0_hethet,
            _mm256_and_si256(het_j0, het_i),
            lookup,
            low_mask,
        );
        local0_het1_hom2 = popcount_add(
            local0_het1_hom2,
            _mm256_and_si256(het_j0, hom_i),
            lookup,
            low_mask,
        );
        local0_het2_hom1 = popcount_add(
            local0_het2_hom1,
            _mm256_and_si256(het_i, hom_j0),
            lookup,
            low_mask,
        );

        let lo_j1 = _mm256_loadu_si256(p_lo_j1.offset(off));
        let hi_j1 = _mm256_loadu_si256(p_hi_j1.offset(off));
        let hom_j1 = _mm256_andnot_si256(lo_j1, ones);
        let both_hom1 = _mm256_and_si256(hom_j1, hom_i);
        let ibs0_1 = _mm256_and_si256(both_hom1, _mm256_xor_si256(hi_j1, hi_i));
        let het_j1 = _mm256_andnot_si256(hi_j1, lo_j1);
        local1_homhom = popcount_add(local1_homhom, both_hom1, lookup, low_mask);
        local1_ibs0 = popcount_add(local1_ibs0, ibs0_1, lookup, low_mask);
        local1_hethet = popcount_add(
            local1_hethet,
            _mm256_and_si256(het_j1, het_i),
            lookup,
            low_mask,
        );
        local1_het1_hom2 = popcount_add(
            local1_het1_hom2,
            _mm256_and_si256(het_j1, hom_i),
            lookup,
            low_mask,
        );
        local1_het2_hom1 = popcount_add(
            local1_het2_hom1,
            _mm256_and_si256(het_i, hom_j1),
            lookup,
            low_mask,
        );
    }

    let zero = _mm256_setzero_si256();
    out0.add_homhom(horizontal_sum_u64(_mm256_sad_epu8(local0_homhom, zero)) as u32);
    out0.add_ibs0(horizontal_sum_u64(_mm256_sad_epu8(local0_ibs0, zero)) as u32);
    out0.add_hethet(horizontal_sum_u64(_mm256_sad_epu8(local0_hethet, zero)) as u32);
    out0.add_het_lo(horizontal_sum_u64(_mm256_sad_epu8(local0_het1_hom2, zero)) as u32);
    out0.add_het_hi(horizontal_sum_u64(_mm256_sad_epu8(local0_het2_hom1, zero)) as u32);

    out1.add_homhom(horizontal_sum_u64(_mm256_sad_epu8(local1_homhom, zero)) as u32);
    out1.add_ibs0(horizontal_sum_u64(_mm256_sad_epu8(local1_ibs0, zero)) as u32);
    out1.add_hethet(horizontal_sum_u64(_mm256_sad_epu8(local1_hethet, zero)) as u32);
    out1.add_het_lo(horizontal_sum_u64(_mm256_sad_epu8(local1_het1_hom2, zero)) as u32);
    out1.add_het_hi(horizontal_sum_u64(_mm256_sad_epu8(local1_het2_hom1, zero)) as u32);

    if rem != 0 {
        let start = full_words - rem;
        let mut tmp0 = KingCounts::default();
        let mut tmp1 = KingCounts::default();
        for w in start..full_words {
            add_word(
                block.lo[j0_base + w],
                block.hi[j0_base + w],
                block.lo[i_base + w],
                block.hi[i_base + w],
                u64::MAX,
                &mut tmp0,
            );
            add_word(
                block.lo[j1_base + w],
                block.hi[j1_base + w],
                block.lo[i_base + w],
                block.hi[i_base + w],
                u64::MAX,
                &mut tmp1,
            );
        }
        fold_word(out0, &tmp0);
        fold_word(out1, &tmp1);
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::king::bitplane::{accumulate_row_range, accumulate_variant_range};
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn fill_random(block: &mut SampleMajorBlock, seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        for s in 0..block.n_samples {
            for v in 0..block.n_variants {
                block.set(s, v, rng.gen_range(0..4u8));
            }
        }
    }

    fn fill_class_grid(block: &mut SampleMajorBlock, n_variants: usize) {
        // Cycle all 16 (gj, gi) class pairs across samples/variants.
        for v in 0..n_variants {
            for s in 0..block.n_samples {
                let class = ((v * 3 + s * 5) % 4) as u8;
                block.set(s, v, class);
            }
        }
    }

    /// Scalar reference that never takes the full-block SIMD dispatcher.
    fn scalar_row(
        block: &SampleMajorBlock,
        i: usize,
        j_lo: usize,
        j_hi: usize,
        out: &mut [KingCounts],
    ) {
        debug_assert_eq!(out.len(), j_hi - j_lo);
        if block.n_variants == 0 || j_lo == j_hi {
            return;
        }
        // Partial first range forces the scalar path even when n_variants >= 64.
        if block.n_variants == 1 {
            accumulate_variant_range(block, i, j_lo, j_hi, 0, 1, out, None);
            return;
        }
        let mid = block.n_variants / 2;
        accumulate_variant_range(block, i, j_lo, j_hi, 0, mid, out, None);
        accumulate_variant_range(block, i, j_lo, j_hi, mid, block.n_variants, out, None);
    }

    #[test]
    fn sixteen_class_pairs_one_and_sixty_four_variants() {
        for n_variants in [1usize, 64] {
            let n = 4;
            let mut block = SampleMajorBlock::new(n, n_variants);
            // Exhaust every ordered class pair on sample (0,1) at variant 0;
            // remaining variants get a fixed non-trivial pattern.
            for gj in 0..4u8 {
                for gi in 0..4u8 {
                    block.set(0, 0, gj);
                    block.set(1, 0, gi);
                    for v in 1..n_variants {
                        for s in 0..n {
                            block.set(s, v, ((v + s) % 4) as u8);
                        }
                    }
                    // Fill other samples so row ranges are exercised.
                    for s in 2..n {
                        block.set(s, 0, ((s + gj as usize + gi as usize) % 4) as u8);
                    }

                    let mut simd_out = vec![KingCounts::default(); 1];
                    accumulate_row_simd(&block, 1, 0, 1, &mut simd_out);

                    let mut scalar_out = vec![KingCounts::default(); 1];
                    scalar_row(&block, 1, 0, 1, &mut scalar_out);

                    assert_eq!(
                        simd_out, scalar_out,
                        "n_variants={n_variants} pair classes ({gj},{gi})"
                    );
                }
            }
        }

        // All 16 pairs laid out across a 64-variant block of many samples.
        let n = 8;
        let n_variants = 64;
        let mut block = SampleMajorBlock::new(n, n_variants);
        fill_class_grid(&mut block, n_variants);
        for i in 1..n {
            let mut simd_out = vec![KingCounts::default(); i];
            accumulate_row_simd(&block, i, 0, i, &mut simd_out);
            let mut scalar_out = vec![KingCounts::default(); i];
            scalar_row(&block, i, 0, i, &mut scalar_out);
            assert_eq!(simd_out, scalar_out, "row i={i}");
        }
    }

    #[test]
    fn partial_block_eighty_variants_ignores_padding() {
        let n = 6;
        let n_variants = 80;
        let mut block = SampleMajorBlock::new(n, n_variants);
        fill_class_grid(&mut block, n_variants);
        // Poison padding bits above the live tail.
        let tail = n_variants % 64;
        let pad = !((1u64 << tail) - 1);
        for s in 0..n {
            let w = s * block.words_per_sample + n_variants / 64;
            block.lo[w] |= pad;
            block.hi[w] |= pad;
        }

        for i in 1..n {
            let mut simd_out = vec![KingCounts::default(); i];
            accumulate_row_simd(&block, i, 0, i, &mut simd_out);
            let mut scalar_out = vec![KingCounts::default(); i];
            scalar_row(&block, i, 0, i, &mut scalar_out);
            assert_eq!(simd_out, scalar_out, "row i={i}");
        }
    }

    #[test]
    fn long_dense_rows_match_scalar_across_simd_lane_limits() {
        use crate::king::kernel::{ALT_HOM, HET, HOM_REF, MISSING};

        let classes = [HET, HOM_REF, ALT_HOM, MISSING, HET, HOM_REF, ALT_HOM];
        // All-one masks can wrap AVX2 byte lanes at 8192 sites and NEON
        // halfword lanes at 524288. Odd row lengths also exercise the last pair.
        for n_variants in [8191, 8192, 8193, 524_287, 524_288, 524_289] {
            let mut block = SampleMajorBlock::unbounded(classes.len(), n_variants);
            for ((lo, hi), c) in block
                .lo
                .chunks_mut(block.words_per_sample)
                .zip(block.hi.chunks_mut(block.words_per_sample))
                .zip(classes)
            {
                lo.fill(if c & 1 != 0 { u64::MAX } else { 0 });
                hi.fill(if c & 2 != 0 { u64::MAX } else { 0 });
            }
            // A nonuniform partner distinguishes reading later words from
            // accidentally replaying the beginning; other pairs stay saturated.
            for v in (0..n_variants).step_by(97) {
                block.set(3, v, HET);
            }
            for i in 1..classes.len() {
                let mut expected = vec![KingCounts::default(); i];
                scalar_row(&block, i, 0, i, &mut expected);
                let mut actual = vec![KingCounts::default(); i];
                accumulate_row_simd(&block, i, 0, i, &mut actual);
                assert_eq!(actual, expected, "{n_variants} dense sites, row {i}");
            }
        }
    }

    #[test]
    fn random_n32_v128_matches_scalar() {
        let n = 32;
        let n_variants = 128;
        let mut block = SampleMajorBlock::new(n, n_variants);
        fill_random(&mut block, 0x_C1_A55_EED);

        for i in 1..n {
            let mut simd_out = vec![KingCounts::default(); i];
            accumulate_row_simd(&block, i, 0, i, &mut simd_out);
            let mut scalar = vec![KingCounts::default(); i];
            scalar_row(&block, i, 0, i, &mut scalar);
            assert_eq!(simd_out, scalar, "row i={i}");
            let mut dispatched = vec![KingCounts::default(); i];
            accumulate_row_range(&block, i, 0, i, &mut dispatched, None);
            assert_eq!(simd_out, dispatched, "dispatcher row i={i}");
        }
    }

    #[test]
    fn skip_mask_stays_on_scalar_path() {
        let n = 10;
        let n_variants = 128;
        let mut block = SampleMajorBlock::new(n, n_variants);
        fill_random(&mut block, 42);

        let i = 9;
        let mut unskipped = vec![KingCounts::default(); i];
        accumulate_row_range(&block, i, 0, i, &mut unskipped, None);

        let mut skip = vec![false; i];
        skip[1] = true;
        skip[4] = true;
        skip[7] = true;
        let mut masked = vec![KingCounts::default(); i];
        accumulate_row_range(&block, i, 0, i, &mut masked, Some(&skip));

        for j in 0..i {
            if skip[j] {
                assert_eq!(masked[j], KingCounts::default());
            } else {
                assert_eq!(masked[j], unskipped[j]);
            }
        }

        // simd entry vs scalar half-range reference
        let mut simd_out = vec![KingCounts::default(); i];
        accumulate_row_simd(&block, i, 0, i, &mut simd_out);
        assert_eq!(simd_out, unskipped);
    }

    #[test]
    fn u32_row_matches_u64_kernel() {
        let n = 8;
        let n_variants = 64;
        let mut block = SampleMajorBlock::new(n, n_variants);
        fill_random(&mut block, 0x_032_C0DE);

        for i in 1..n {
            let mut u64_out = vec![KingCounts::default(); i];
            accumulate_row_simd(&block, i, 0, i, &mut u64_out);
            let mut u32_out = vec![KingCountsU32::default(); i];
            accumulate_row_simd_u32(&block, i, 0, i, &mut u32_out);
            for j in 0..i {
                assert_eq!(u32_out[j].as_dense_counts(), u64_out[j], "pair ({i}, {j})");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_matches_scalar_when_available() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let n = 16;
        let n_variants = 256;
        let mut block = SampleMajorBlock::new(n, n_variants);
        fill_random(&mut block, 99);
        for i in 1..n {
            let mut simd_out = vec![KingCounts::default(); i];
            accumulate_row_simd(&block, i, 0, i, &mut simd_out);
            let mut scalar = vec![KingCounts::default(); i];
            scalar_row(&block, i, 0, i, &mut scalar);
            assert_eq!(simd_out, scalar, "avx2 row i={i}");
        }
    }
}
