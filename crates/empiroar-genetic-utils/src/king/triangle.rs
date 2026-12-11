//! Packed lower-triangle of [`KingCountsU32`] for the related-pairs scan.
//!
//! This is the live working set: `pair_len(n) * 20` bytes, not an `(n-1)²`
//! square of 40-byte [`KingCounts`]. Callers must not also retain a
//! [`crate::king::entities::KingTableRow`] for every pair; emit only rows that
//! pass the table filter.

use empiroar_core::king_counts::KingCounts;
use rayon::prelude::*;

use crate::king::bitplane::{add_word, SampleMajorBlock};
use crate::king::counts32::{KingCountsU32, KING_COUNTS_U32_BYTES};
use crate::king::kernel::{pair_index, pair_len};

/// Lower-triangle slab of packed pair counts.
///
/// The stripe engine does not allocate this. It remains the scalar reference
/// the bitplane tests score against.
#[allow(dead_code)]
pub(crate) struct PackedTriangle {
    n: usize,
    counts: Vec<KingCountsU32>,
}

#[allow(dead_code)]
impl PackedTriangle {
    /// Zeroed triangle of `pair_len(n)` packed records.
    pub(crate) fn allocate(n: usize) -> Self {
        Self {
            n,
            counts: vec![KingCountsU32::default(); pair_len(n)],
        }
    }

    pub(crate) fn n(&self) -> usize {
        self.n
    }

    #[inline]
    pub(crate) fn pair(&self, i: usize, j: usize) -> &KingCountsU32 {
        &self.counts[pair_index(i, j)]
    }

    #[inline]
    #[allow(dead_code)] // part of the packed-triangle surface for callers/tests
    pub(crate) fn pair_mut(&mut self, i: usize, j: usize) -> &mut KingCountsU32 {
        &mut self.counts[pair_index(i, j)]
    }

    /// Full packed slab (`pair_len(n)` records).
    #[inline]
    pub(crate) fn counts_mut(&mut self) -> &mut [KingCountsU32] {
        &mut self.counts
    }

    /// Full packed slab, shared. Emit bands borrow disjoint ranges of this.
    #[inline]
    pub(crate) fn counts(&self) -> &[KingCountsU32] {
        &self.counts
    }

    /// Apply variants `[variant_lo, variant_hi)` of `block` to rows `i_lo..i_hi`
    /// (`each i >= 1`, scoring `j in 0..i`). Parallel over rows.
    ///
    /// `skip` is indexed by [`pair_index`]; true means the pair is not updated.
    ///
    pub(crate) fn score_rows(
        &mut self,
        block: &SampleMajorBlock,
        i_lo: usize,
        i_hi: usize,
        variant_lo: usize,
        variant_hi: usize,
        skip: Option<&[bool]>,
    ) {
        debug_assert!(i_lo >= 1 || i_lo == i_hi);
        debug_assert!(i_hi <= self.n);
        debug_assert!(i_lo <= i_hi);
        if variant_lo == variant_hi || i_lo == i_hi {
            return;
        }
        let base = pair_len(i_lo);
        let counts = &mut self.counts[base..pair_len(i_hi)];
        let skip_slice = skip.map(|s| &s[base..pair_len(i_hi)]);
        score_stripe_rows(
            block, i_lo, i_hi, variant_lo, variant_hi, counts, skip_slice,
        );
    }
}

/// Bytes in the packed triangle for `n` samples.
#[inline]
#[allow(dead_code)]
pub(crate) fn triangle_bytes(n: usize) -> usize {
    pair_len(n).saturating_mul(KING_COUNTS_U32_BYTES)
}

/// Packed pair count for higher indexes in `[row_lo, row_hi)`.
#[inline]
pub(crate) fn stripe_pair_len(row_lo: usize, row_hi: usize) -> usize {
    debug_assert!(row_lo <= row_hi);
    pair_len(row_hi).saturating_sub(pair_len(row_lo))
}

/// Index of `(i, j)` inside a stripe whose first higher index is `row_lo`.
#[inline]
#[allow(dead_code)] // used by triangle unit tests; emit indexes via the cursor
pub(crate) fn stripe_pair_index(row_lo: usize, i: usize, j: usize) -> usize {
    pair_index(i, j) - pair_len(row_lo)
}

/// Split a packed stripe into per-row mutable slices and score in parallel.
#[allow(dead_code)]
pub(crate) fn score_stripe_rows(
    block: &SampleMajorBlock,
    row_lo: usize,
    row_hi: usize,
    variant_lo: usize,
    variant_hi: usize,
    counts: &mut [KingCountsU32],
    skip: Option<&[bool]>,
) {
    debug_assert_eq!(counts.len(), stripe_pair_len(row_lo, row_hi));
    if let Some(skip) = skip {
        debug_assert_eq!(skip.len(), counts.len());
    }
    if variant_lo == variant_hi || row_lo == row_hi {
        return;
    }

    let mut row_counts: Vec<&mut [KingCountsU32]> = Vec::with_capacity(row_hi - row_lo);
    let mut rest = counts;
    for i in row_lo..row_hi {
        let (row, next) = rest.split_at_mut(i);
        row_counts.push(row);
        rest = next;
    }
    debug_assert!(rest.is_empty());

    if let Some(skip) = skip {
        let mut row_skips: Vec<&[bool]> = Vec::with_capacity(row_hi - row_lo);
        let mut rest = skip;
        for i in row_lo..row_hi {
            let (row, next) = rest.split_at(i);
            row_skips.push(row);
            rest = next;
        }
        row_counts
            .into_par_iter()
            .zip(row_skips.into_par_iter())
            .enumerate()
            .for_each(|(r, (row, sk))| {
                let i = row_lo + r;
                if sk.iter().all(|b| *b) {
                    return;
                }
                score_row_range_u32(block, i, 0, i, variant_lo, variant_hi, row, Some(sk));
            });
    } else {
        row_counts.into_par_iter().enumerate().for_each(|(r, row)| {
            let i = row_lo + r;
            score_row_range_u32(block, i, 0, i, variant_lo, variant_hi, row, None);
        });
    }
}

/// Fold one dense word update into a packed slot.
#[inline]
#[allow(dead_code)]
fn fold_word(dst: &mut KingCountsU32, src: &KingCounts) {
    dst.add_ibs0(src.ibs0 as u32);
    dst.add_hethet(src.hethet as u32);
    dst.add_het_lo(src.het1_hom2 as u32);
    dst.add_het_hi(src.het2_hom1 as u32);
    dst.add_homhom(src.homhom as u32);
}

/// Live bits in one word covering variants `[variant_lo, variant_hi)`.
#[inline]
#[allow(dead_code)]
fn live_mask(word_start: usize, variant_lo: usize, variant_hi: usize) -> u64 {
    let lo_bit = variant_lo.saturating_sub(word_start);
    let hi_bit = (variant_hi - word_start).min(64);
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

/// Apply variants `[variant_lo, variant_hi)` of `block` to sample `i` against
/// `j_lo..j_hi`, writing packed slots. `skip[j - j_lo]` true skips that pair.
#[allow(dead_code)]
pub(crate) fn score_row_range_u32(
    block: &SampleMajorBlock,
    i: usize,
    j_lo: usize,
    j_hi: usize,
    variant_lo: usize,
    variant_hi: usize,
    out: &mut [KingCountsU32],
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

    let wps = block.words_per_sample;
    let i_base = i * wps;
    let n_j = j_hi - j_lo;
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
        let mut offset = 0;
        while offset < n_j {
            let n = (n_j - offset).min(4);
            apply_loaded_word_u32(
                block,
                j_lo + offset,
                wps,
                w,
                lo_i,
                hi_i,
                live,
                &mut out[offset..offset + n],
                skip.map(|s| &s[offset..offset + n]),
            );
            offset += n;
        }
    }
}

#[inline]
#[allow(dead_code)]
fn apply_loaded_word_u32(
    block: &SampleMajorBlock,
    j0: usize,
    wps: usize,
    w: usize,
    lo_i: u64,
    hi_i: u64,
    live: u64,
    out: &mut [KingCountsU32],
    skip: Option<&[bool]>,
) {
    let n = out.len();
    if n >= 1 && !skipped(skip, 0) {
        let base = j0 * wps + w;
        let mut tmp = KingCounts::default();
        add_word(block.lo[base], block.hi[base], lo_i, hi_i, live, &mut tmp);
        fold_word(&mut out[0], &tmp);
    }
    if n >= 2 && !skipped(skip, 1) {
        let base = (j0 + 1) * wps + w;
        let mut tmp = KingCounts::default();
        add_word(block.lo[base], block.hi[base], lo_i, hi_i, live, &mut tmp);
        fold_word(&mut out[1], &tmp);
    }
    if n >= 3 && !skipped(skip, 2) {
        let base = (j0 + 2) * wps + w;
        let mut tmp = KingCounts::default();
        add_word(block.lo[base], block.hi[base], lo_i, hi_i, live, &mut tmp);
        fold_word(&mut out[2], &tmp);
    }
    if n >= 4 && !skipped(skip, 3) {
        let base = (j0 + 3) * wps + w;
        let mut tmp = KingCounts::default();
        add_word(block.lo[base], block.hi[base], lo_i, hi_i, live, &mut tmp);
        fold_word(&mut out[3], &tmp);
    }
}

#[inline]
#[allow(dead_code)]
fn skipped(skip: Option<&[bool]>, offset: usize) -> bool {
    match skip {
        Some(skip) => skip[offset],
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::king::bitplane::pack_variants;
    use crate::king::kernel::{accumulate_codes, contribute, decode_codes, ALT_HOM, HET, HOM_REF};
    use empiroar_core::genetic_utils::ETXRoaringGenotype;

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
    fn allocate_is_pair_len_records() {
        let n = 8;
        let tri = PackedTriangle::allocate(n);
        assert_eq!(tri.n(), n);
        assert_eq!(tri.counts.len(), pair_len(n));
        assert_eq!(triangle_bytes(n), pair_len(n) * KING_COUNTS_U32_BYTES);
    }

    #[test]
    fn score_rows_match_dense_contribute() {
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

        let mut tri = PackedTriangle::allocate(n);
        tri.score_rows(&block, 1, n, 0, n_variants, None);

        let mut expected = vec![KingCounts::default(); pair_len(n)];
        let mut codes = vec![HOM_REF; n];
        for g in &owned {
            decode_codes(g, n, &mut codes);
            accumulate_codes(&codes, n, &mut expected);
        }
        for i in 1..n {
            for j in 0..i {
                assert_eq!(
                    tri.pair(i, j).as_dense_counts(),
                    expected[pair_index(i, j)],
                    "pair ({i}, {j})"
                );
            }
        }
    }

    #[test]
    fn skip_mask_leaves_pair_at_default() {
        let n = 5;
        // sample codes: 0=HET, 1=HOM_REF, 2=ALT_HOM, 3=HET, 4=HOM_REF
        let g = geno("v", &[1, 0, 2, 1, 0]);
        let block = pack_variants(&[&g], n);
        let mut tri = PackedTriangle::allocate(n);
        let mut skip = vec![false; pair_len(n)];
        skip[pair_index(3, 1)] = true;
        tri.score_rows(&block, 1, n, 0, 1, Some(&skip));
        assert_eq!(*tri.pair(3, 1), KingCountsU32::default());
        let mut direct = KingCounts::default();
        // pair (2, 0): j=HET, i=ALT_HOM
        contribute(HET, ALT_HOM, &mut direct);
        assert_eq!(tri.pair(2, 0).as_dense_counts(), direct);
    }

    #[test]
    fn stripe_index_covers_real_pairs_only() {
        let row_lo = 3;
        let row_hi = 6;
        assert_eq!(stripe_pair_len(row_lo, row_hi), 3 + 4 + 5);
        assert_eq!(stripe_pair_index(row_lo, 3, 0), 0);
        assert_eq!(stripe_pair_index(row_lo, 3, 2), 2);
        assert_eq!(stripe_pair_index(row_lo, 4, 0), 3);
        assert_eq!(stripe_pair_index(row_lo, 5, 4), 3 + 4 + 4);
    }
}
