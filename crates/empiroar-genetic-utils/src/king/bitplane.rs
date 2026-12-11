//! Sample-major two-bit genotype packing for a variant block.
//!
//! Class codes are `HOM_REF = 0`, `HET = 1`, `ALT_HOM = 2`, `MISSING = 3`.
//! Word index of `(sample, variant)` is `sample * words_per_sample + variant / 64`,
//! bit `variant % 64`. The low plane stores `class & 1`; the high plane stores
//! `(class >> 1) & 1`. Hom-ref is the complement of the het, alt-hom, and missing
//! bitmaps.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::king_counts::KingCounts;

use crate::king::kernel::{ALT_HOM, HET, MISSING};

/// Variant cap for windowed callers of [`SampleMajorBlock::new`], not the stripe engine.
pub(crate) const BLOCK_VARIANTS: usize = 1024;

/// Sample-major two-bit class packing; the stripe engine packs all dense variants.
pub(crate) struct SampleMajorBlock {
    pub n_samples: usize,
    pub n_variants: usize,
    pub words_per_sample: usize,
    /// Length `n_samples * words_per_sample`. Bit `(sample, variant)` = `class & 1`.
    pub lo: Vec<u64>,
    /// Bit `(sample, variant)` = `(class >> 1) & 1`.
    pub hi: Vec<u64>,
}

impl SampleMajorBlock {
    pub fn new(n_samples: usize, n_variants: usize) -> Self {
        assert!(
            (1..=BLOCK_VARIANTS).contains(&n_variants),
            "n_variants must be in 1..={BLOCK_VARIANTS}"
        );
        Self::unbounded(n_samples, n_variants)
    }

    /// Sample-major block of any `n_variants >= 1`, including above [`BLOCK_VARIANTS`].
    ///
    /// The stripe engine packs every dense variant into one matrix. Windowed
    /// callers stay on [`Self::new`], which still refuses a block larger than
    /// [`BLOCK_VARIANTS`].
    pub(crate) fn unbounded(n_samples: usize, n_variants: usize) -> Self {
        assert!(n_variants >= 1, "n_variants must be >= 1");
        let mut block = Self {
            n_samples,
            n_variants: 0,
            words_per_sample: 0,
            lo: Vec::new(),
            hi: Vec::new(),
        };
        block.reserve_variants(n_variants);
        block
    }

    /// Grow the planes so variant indexes `0..n_variants` are addressable.
    ///
    /// Existing bits stay put. A wider word count copies each sample's words
    /// into the new stride; a same-stride growth only extends the tail.
    pub(crate) fn reserve_variants(&mut self, n_variants: usize) {
        if n_variants <= self.n_variants {
            return;
        }
        let new_wps = n_variants.div_ceil(64);
        if new_wps == self.words_per_sample {
            let words = self.n_samples.saturating_mul(new_wps);
            self.lo.resize(words, 0);
            self.hi.resize(words, 0);
            self.n_variants = n_variants;
            return;
        }
        let mut lo = vec![0u64; self.n_samples.saturating_mul(new_wps)];
        let mut hi = vec![0u64; self.n_samples.saturating_mul(new_wps)];
        let old_wps = self.words_per_sample;
        for s in 0..self.n_samples {
            let from = s * old_wps;
            let to = s * new_wps;
            lo[to..to + old_wps].copy_from_slice(&self.lo[from..from + old_wps]);
            hi[to..to + old_wps].copy_from_slice(&self.hi[from..from + old_wps]);
        }
        self.lo = lo;
        self.hi = hi;
        self.words_per_sample = new_wps;
        self.n_variants = n_variants;
    }

    #[inline]
    fn word_bit(&self, sample: usize, variant: usize) -> (usize, u64) {
        debug_assert!(sample < self.n_samples);
        debug_assert!(variant < self.n_variants);
        let word = sample * self.words_per_sample + variant / 64;
        let bit = 1u64 << (variant % 64);
        (word, bit)
    }

    /// Set class at `(sample, variant)`.
    pub fn set(&mut self, sample: usize, variant: usize, class: u8) {
        debug_assert!(class <= MISSING);
        let (word, bit) = self.word_bit(sample, variant);
        if class & 1 == 0 {
            self.lo[word] &= !bit;
        } else {
            self.lo[word] |= bit;
        }
        if (class >> 1) & 1 == 0 {
            self.hi[word] &= !bit;
        } else {
            self.hi[word] |= bit;
        }
    }

    #[cfg(test)]
    pub fn class_at(&self, sample: usize, variant: usize) -> u8 {
        let (word, bit) = self.word_bit(sample, variant);
        let lo = u8::from(self.lo[word] & bit != 0);
        let hi = u8::from(self.hi[word] & bit != 0);
        lo | (hi << 1)
    }
}

/// Pack `genos` into a sample-major block. Hom-ref is every sample not set in
/// `hets`, `encoded_homs`, or `missings`.
#[cfg(test)]
pub(crate) fn pack_variants(genos: &[&ETXRoaringGenotype], n_samples: usize) -> SampleMajorBlock {
    let mut block = SampleMajorBlock::new(n_samples, genos.len());
    for (variant, geno) in genos.iter().enumerate() {
        pack_one(&mut block, variant, geno);
    }
    block
}

/// Paint one variant into `block` at `variant`. Hom-ref stays the zero fill.
pub(crate) fn pack_one(block: &mut SampleMajorBlock, variant: usize, geno: &ETXRoaringGenotype) {
    let n_samples = block.n_samples;
    paint(block, variant, &geno.hets, HET, n_samples);
    paint(block, variant, &geno.encoded_homs, ALT_HOM, n_samples);
    paint(block, variant, &geno.missings, MISSING, n_samples);
}

fn paint(
    block: &mut SampleMajorBlock,
    variant: usize,
    bitmap: &croaring::Bitmap,
    class: u8,
    n_samples: usize,
) {
    for sample in bitmap.iter() {
        let sample = sample as usize;
        if sample < n_samples {
            block.set(sample, variant, class);
        }
    }
}

/// Apply every variant in `block` to pair `(i, j)` with `i > j`.
/// Sample 1 is the lower index `j`, sample 2 is the higher index `i`.
///
/// Word-wise, with `lo = class & 1` and `hi = (class >> 1) & 1`, and `live`
/// selecting only bits that hold a real variant:
/// - hom = `!lo & live` (hom-ref and alt-hom; missing has `lo` set)
/// - `homhom` = `hom_j & hom_i`
/// - `ibs0` = `homhom & (hi_j ^ hi_i)` (both hom, alleles differ)
/// - het = `lo & !hi`
/// - `hethet` = `het_j & het_i`
/// - `het1_hom2` = `het_j & hom_i` (`j` is the lower index)
/// - `het2_hom1` = `het_i & hom_j`
#[cfg(test)]
pub(crate) fn accumulate_pair_block(
    block: &SampleMajorBlock,
    i: usize,
    j: usize,
    counts: &mut KingCounts,
) {
    debug_assert!(i > j);
    debug_assert!(i < block.n_samples);
    let wps = block.words_per_sample;
    let j_base = j * wps;
    let i_base = i * wps;
    let full_words = block.n_variants / 64;
    for w in 0..full_words {
        add_word(
            block.lo[j_base + w],
            block.hi[j_base + w],
            block.lo[i_base + w],
            block.hi[i_base + w],
            u64::MAX,
            counts,
        );
    }
    let tail = block.n_variants % 64;
    if tail != 0 {
        let live = (1u64 << tail) - 1;
        let w = full_words;
        add_word(
            block.lo[j_base + w],
            block.hi[j_base + w],
            block.lo[i_base + w],
            block.hi[i_base + w],
            live,
            counts,
        );
    }
}

/// Add one 64-variant word. `live` is `u64::MAX` for a full word and the low
/// `n_variants % 64` bits for a partial word. Padding bits must stay clear.
///
/// Scalar reference. The NEON and AVX2 kernels in this module must match it
/// on every class pair, including a partial live mask.
#[inline]
pub fn add_word(lo_j: u64, hi_j: u64, lo_i: u64, hi_i: u64, live: u64, counts: &mut KingCounts) {
    let lo_j = lo_j & live;
    let hi_j = hi_j & live;
    let lo_i = lo_i & live;
    let hi_i = hi_i & live;
    let hom_j = !lo_j & live;
    let hom_i = !lo_i & live;
    let both_hom = hom_j & hom_i;
    counts.homhom += both_hom.count_ones() as u64;
    counts.ibs0 += (both_hom & (hi_j ^ hi_i)).count_ones() as u64;
    let het_j = lo_j & !hi_j;
    let het_i = lo_i & !hi_i;
    counts.hethet += (het_j & het_i).count_ones() as u64;
    counts.het1_hom2 += (het_j & hom_i).count_ones() as u64;
    counts.het2_hom1 += (het_i & hom_j).count_ones() as u64;
}

/// Apply `block` to sample `i` against `j_lo..j_hi` (`j < i`).
/// `out[j - j_lo]` is the [`KingCounts`] for pair `(i, j)`.
///
/// `skip[j - j_lo]` true means the pair has already been dropped. Those words
/// are not updated. `None` updates every pair in the range.
///
/// Words of `i` are loaded once per word and applied to a chunk of four lower
/// indexes. `std::simd` is nightly-only on the crate's edition, so the batch
/// stays scalar: four independent `add_word` calls the compiler can autovectorize.
#[allow(dead_code)] // scalar reference for the SIMD dispatcher and bitplane tests
pub(crate) fn accumulate_row_range(
    block: &SampleMajorBlock,
    i: usize,
    j_lo: usize,
    j_hi: usize,
    out: &mut [KingCounts],
    skip: Option<&[bool]>,
) {
    accumulate_variant_range(block, i, j_lo, j_hi, 0, block.n_variants, out, skip);
}

/// Apply variants `[variant_lo, variant_hi)` of `block` to sample `i` against
/// `j_lo..j_hi`. Word-aligned ranges are one `add_word` per sample; a partial
/// word uses a live mask so padding bits stay clear.
pub(crate) fn accumulate_variant_range(
    block: &SampleMajorBlock,
    i: usize,
    j_lo: usize,
    j_hi: usize,
    variant_lo: usize,
    variant_hi: usize,
    out: &mut [KingCounts],
    skip: Option<&[bool]>,
) {
    debug_assert!(j_lo <= j_hi);
    debug_assert!(j_hi <= i);
    debug_assert!(i < block.n_samples);
    debug_assert!(variant_lo <= variant_hi);
    debug_assert!(variant_hi <= block.n_variants);
    debug_assert_eq!(out.len(), j_hi - j_lo);
    if let Some(skip) = skip {
        debug_assert_eq!(skip.len(), j_hi - j_lo);
    }
    if variant_lo == variant_hi || j_lo == j_hi {
        return;
    }

    if skip.is_none() && variant_lo == 0 && variant_hi == block.n_variants && block.n_variants >= 64
    {
        super::simd::accumulate_row_simd(block, i, j_lo, j_hi, out);
        return;
    }

    let wps = block.words_per_sample;
    let i_base = i * wps;
    let n_j = j_hi - j_lo;

    let mut offset = 0;
    while offset < n_j {
        let n = (n_j - offset).min(4);
        let j0 = j_lo + offset;
        apply_variant_chunk(
            block,
            i_base,
            j0,
            wps,
            variant_lo,
            variant_hi,
            &mut out[offset..offset + n],
            skip.map(|s| &s[offset..offset + n]),
        );
        offset += n;
    }
}

/// Live bits in one word covering variants `[variant_lo, variant_hi)`.
#[inline]
fn live_mask(word_start: usize, variant_lo: usize, variant_hi: usize) -> u64 {
    let lo_bit = variant_lo.saturating_sub(word_start);
    let hi_bit = (variant_hi - word_start).min(64);
    debug_assert!(lo_bit < 64);
    debug_assert!(hi_bit <= 64);
    if lo_bit >= hi_bit {
        return 0;
    }
    let high = if hi_bit == 64 {
        u64::MAX
    } else {
        (1u64 << hi_bit) - 1
    };
    let low = if lo_bit == 0 { 0 } else { (1u64 << lo_bit) - 1 };
    high & !low
}

/// Words of `i` overlapping `[variant_lo, variant_hi)`, applied to up to four
/// contiguous lower indexes.
#[inline]
fn apply_variant_chunk(
    block: &SampleMajorBlock,
    i_base: usize,
    j0: usize,
    wps: usize,
    variant_lo: usize,
    variant_hi: usize,
    out: &mut [KingCounts],
    skip: Option<&[bool]>,
) {
    debug_assert!(out.len() <= 4);
    let first_word = variant_lo / 64;
    let last_word = (variant_hi - 1) / 64;
    for w in first_word..=last_word {
        let word_start = w * 64;
        let live = live_mask(word_start, variant_lo, variant_hi);
        if live == 0 {
            continue;
        }
        let lo_i = block.lo[i_base + w];
        let hi_i = block.hi[i_base + w];
        apply_loaded_word(block, j0, wps, w, lo_i, hi_i, live, out, skip);
    }
}

#[inline]
fn apply_loaded_word(
    block: &SampleMajorBlock,
    j0: usize,
    wps: usize,
    w: usize,
    lo_i: u64,
    hi_i: u64,
    live: u64,
    out: &mut [KingCounts],
    skip: Option<&[bool]>,
) {
    // Four independent pairs. Unrolled so each j word is loaded once against
    // the already-hoisted i word, and a skip avoids the popcounts.
    let n = out.len();
    if n >= 1 && !skipped(skip, 0) {
        let base = j0 * wps + w;
        add_word(
            block.lo[base],
            block.hi[base],
            lo_i,
            hi_i,
            live,
            &mut out[0],
        );
    }
    if n >= 2 && !skipped(skip, 1) {
        let base = (j0 + 1) * wps + w;
        add_word(
            block.lo[base],
            block.hi[base],
            lo_i,
            hi_i,
            live,
            &mut out[1],
        );
    }
    if n >= 3 && !skipped(skip, 2) {
        let base = (j0 + 2) * wps + w;
        add_word(
            block.lo[base],
            block.hi[base],
            lo_i,
            hi_i,
            live,
            &mut out[2],
        );
    }
    if n >= 4 && !skipped(skip, 3) {
        let base = (j0 + 3) * wps + w;
        add_word(
            block.lo[base],
            block.hi[base],
            lo_i,
            hi_i,
            live,
            &mut out[3],
        );
    }
}

#[inline]
fn skipped(skip: Option<&[bool]>, offset: usize) -> bool {
    match skip {
        Some(skip) => skip[offset],
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::king::kernel::{accumulate_codes, contribute, decode_codes, HOM_REF};

    fn geno(id: &str, codes: &[i8]) -> ETXRoaringGenotype {
        let mut g = ETXRoaringGenotype::new(id.to_string());
        for (i, &c) in codes.iter().enumerate() {
            let i = i as u32;
            match c {
                1 => {
                    g.hets.add(i);
                }
                2 => {
                    g.encoded_homs.add(i);
                }
                3 | -1 => {
                    g.missings.add(i);
                }
                _ => {}
            }
        }
        g
    }

    #[test]
    fn all_sixteen_class_pairs_match_contribute() {
        for gj in 0..4u8 {
            for gi in 0..4u8 {
                let mut block = SampleMajorBlock::new(2, 1);
                block.set(0, 0, gj);
                block.set(1, 0, gi);
                assert_eq!(block.class_at(0, 0), gj);
                assert_eq!(block.class_at(1, 0), gi);
                let mut from_block = KingCounts::default();
                accumulate_pair_block(&block, 1, 0, &mut from_block);
                let mut direct = KingCounts::default();
                contribute(gj, gi, &mut direct);
                assert_eq!(from_block, direct, "pair ({gj}, {gi})");
            }
        }
    }

    #[test]
    fn hom_ref_is_complement_of_het_bitmap() {
        let n = 5;
        let g = geno("het0", &[1, 0, 0, 0, 0]);
        let block = pack_variants(&[&g], n);
        assert_eq!(block.class_at(0, 0), HET);
        for sample in 1..n {
            assert_eq!(block.class_at(sample, 0), HOM_REF);
        }
    }

    #[test]
    fn sixty_four_variant_row_range_matches_decode() {
        let n = 8;
        let n_variants = 64;
        let mut owned = Vec::with_capacity(n_variants);
        for v in 0..n_variants {
            let mut codes = vec![0i8; n];
            for s in 0..n {
                codes[s] = ((v * 3 + s * 5 + (v >> 2)) % 5) as i8;
                if codes[s] == 4 {
                    codes[s] = 0;
                }
            }
            owned.push(geno(&format!("v{v}"), &codes));
        }
        let refs: Vec<&ETXRoaringGenotype> = owned.iter().collect();
        let block = pack_variants(&refs, n);

        let mut expected_codes = vec![vec![0u8; n]; n_variants];
        for (v, g) in owned.iter().enumerate() {
            decode_codes(g, n, &mut expected_codes[v]);
            for s in 0..n {
                assert_eq!(block.class_at(s, v), expected_codes[v][s]);
            }
        }

        for i in 1..n {
            let mut out = vec![KingCounts::default(); i];
            accumulate_row_range(&block, i, 0, i, &mut out, None);
            for j in 0..i {
                let mut direct = KingCounts::default();
                for codes in &expected_codes {
                    contribute(codes[j], codes[i], &mut direct);
                }
                assert_eq!(out[j], direct, "pair ({i}, {j})");
            }
        }

        let mut acc = vec![KingCounts::default(); n * (n - 1) / 2];
        let mut codes = vec![0u8; n];
        for g in &owned {
            decode_codes(g, n, &mut codes);
            accumulate_codes(&codes, n, &mut acc);
        }
        let mut flat = vec![KingCounts::default(); n * (n - 1) / 2];
        for i in 1..n {
            let row = i * (i - 1) / 2;
            accumulate_row_range(&block, i, 0, i, &mut flat[row..row + i], None);
        }
        assert_eq!(flat, acc);
    }

    #[test]
    fn skip_mask_leaves_dropped_pair_at_default() {
        let n = 8;
        let n_variants = 70;
        let mut owned = Vec::with_capacity(n_variants);
        for v in 0..n_variants {
            let mut codes = vec![0i8; n];
            for s in 0..n {
                codes[s] = ((v * 3 + s * 5 + (v >> 2)) % 5) as i8;
                if codes[s] == 4 {
                    codes[s] = 0;
                }
            }
            owned.push(geno(&format!("v{v}"), &codes));
        }
        let refs: Vec<&ETXRoaringGenotype> = owned.iter().collect();
        let block = pack_variants(&refs, n);

        let i = 7;
        let mut unskipped = vec![KingCounts::default(); i];
        accumulate_row_range(&block, i, 0, i, &mut unskipped, None);

        let mut skip = vec![false; i];
        skip[2] = true;
        skip[5] = true;
        let mut masked = vec![KingCounts::default(); i];
        accumulate_row_range(&block, i, 0, i, &mut masked, Some(&skip));

        for j in 0..i {
            if skip[j] {
                assert_eq!(masked[j], KingCounts::default(), "skipped pair ({i}, {j})");
            } else {
                assert_eq!(masked[j], unskipped[j], "kept pair ({i}, {j})");
            }
        }
    }

    #[test]
    fn partial_word_matches_contribute() {
        let n = 4;
        let n_variants = 70;
        let mut block = SampleMajorBlock::new(n, n_variants);
        let mut codes = vec![vec![0u8; n]; n_variants];
        for v in 0..n_variants {
            for s in 0..n {
                // Touch every class, including bits above the live tail.
                let class = ((v * 5 + s * 7 + 3) % 4) as u8;
                codes[v][s] = class;
                block.set(s, v, class);
            }
        }
        // Padding above the live tail must not be counted even if set.
        let tail = n_variants % 64;
        let pad = !((1u64 << tail) - 1);
        for s in 0..n {
            let w = s * block.words_per_sample + n_variants / 64;
            block.lo[w] |= pad;
            block.hi[w] |= pad;
        }

        for i in 1..n {
            for j in 0..i {
                let mut from_block = KingCounts::default();
                accumulate_pair_block(&block, i, j, &mut from_block);
                let mut direct = KingCounts::default();
                for v in 0..n_variants {
                    contribute(codes[v][j], codes[v][i], &mut direct);
                }
                assert_eq!(from_block, direct, "pair ({i}, {j})");
            }
        }
    }

    #[test]
    fn variant_range_split_matches_full_and_does_not_double_count() {
        let n = 6;
        let n_variants = 70;
        let mut owned = Vec::with_capacity(n_variants);
        for v in 0..n_variants {
            let mut codes = vec![0i8; n];
            for s in 0..n {
                codes[s] = ((v * 3 + s * 5) % 4) as i8;
            }
            owned.push(geno(&format!("v{v}"), &codes));
        }
        let refs: Vec<&ETXRoaringGenotype> = owned.iter().collect();
        let block = pack_variants(&refs, n);
        let split = 64;
        for i in 1..n {
            let mut full = vec![KingCounts::default(); i];
            accumulate_row_range(&block, i, 0, i, &mut full, None);
            let mut prefix = vec![KingCounts::default(); i];
            accumulate_variant_range(&block, i, 0, i, 0, split, &mut prefix, None);
            let mut suffix = prefix.clone();
            accumulate_variant_range(&block, i, 0, i, split, n_variants, &mut suffix, None);
            assert_eq!(suffix, full, "pair row {i} split at {split}");
            let mut twice = prefix.clone();
            accumulate_variant_range(&block, i, 0, i, 0, split, &mut twice, None);
            assert_ne!(
                twice, full,
                "scoring the prefix twice must not match a full pass"
            );
        }
    }
}
