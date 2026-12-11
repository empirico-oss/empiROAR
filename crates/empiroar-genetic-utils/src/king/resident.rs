//! Resident sample-major genotype window.
//!
//! Owns lo/hi planes for every sample and at most [`BLOCK_VARIANTS`] sites.
//! Filled from genotypes. Does not know about kinship floors or pair rows.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::king_counts::KingCounts;

use crate::king::bitplane::{
    accumulate_row_range, accumulate_variant_range, pack_one, SampleMajorBlock, BLOCK_VARIANTS,
};

/// Packed lo/hi planes for one variant window.
pub(crate) struct ResidentBitplane {
    block: SampleMajorBlock,
}

#[allow(dead_code)] // scalar window used by resident tests; the scan packs SampleMajorBlock directly
impl ResidentBitplane {
    /// Allocate zeroed planes that can hold `n_variants` sites.
    pub(crate) fn with_capacity(n_samples: usize, n_variants: usize) -> Self {
        assert!(
            (1..=BLOCK_VARIANTS).contains(&n_variants),
            "n_variants must be in 1..={BLOCK_VARIANTS}"
        );
        Self {
            block: SampleMajorBlock::new(n_samples, n_variants),
        }
    }

    /// Paint `geno` at `variant`. Hom-ref is the zero fill.
    pub(crate) fn pack_at(&mut self, variant: usize, geno: &ETXRoaringGenotype) {
        pack_one(&mut self.block, variant, geno);
    }

    /// Keep the first `n_variants` sites. Trailing unused words are not scored.
    pub(crate) fn truncate(&mut self, n_variants: usize) {
        assert!(
            (1..=self.block.n_variants).contains(&n_variants),
            "truncate length must be in 1..={}",
            self.block.n_variants
        );
        self.block.n_variants = n_variants;
    }

    #[allow(dead_code)]
    pub(crate) fn n_variants(&self) -> usize {
        self.block.n_variants
    }

    /// Add variants `[variant_lo, variant_hi)` to sample `i` against `j_lo..j_hi`.
    pub(crate) fn score_row_range(
        &self,
        i: usize,
        j_lo: usize,
        j_hi: usize,
        variant_lo: usize,
        variant_hi: usize,
        out: &mut [KingCounts],
        skip: Option<&[bool]>,
    ) {
        if variant_lo == 0 && variant_hi == self.block.n_variants {
            accumulate_row_range(&self.block, i, j_lo, j_hi, out, skip);
        } else {
            accumulate_variant_range(
                &self.block,
                i,
                j_lo,
                j_hi,
                variant_lo,
                variant_hi,
                out,
                skip,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::king::bitplane::{accumulate_row_range, pack_variants};
    use crate::king::kernel::contribute;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;

    fn geno(id: &str, codes: &[i8]) -> ETXRoaringGenotype {
        let mut g = ETXRoaringGenotype::new(id.to_string());
        for (i, &c) in codes.iter().enumerate() {
            let i = i as u32;
            match c {
                1 => g.hets.add(i),
                2 => g.encoded_homs.add(i),
                3 | -1 => g.missings.add(i),
                _ => {}
            }
        }
        g
    }

    #[test]
    fn pack_at_matches_pack_variants() {
        let n = 5;
        let g0 = geno("a", &[1, 0, 2, 3, 0]);
        let g1 = geno("b", &[0, 1, 1, 0, 2]);
        let packed = pack_variants(&[&g0, &g1], n);
        let mut window = ResidentBitplane::with_capacity(n, 2);
        window.pack_at(0, &g0);
        window.pack_at(1, &g1);
        for s in 0..n {
            for v in 0..2 {
                assert_eq!(window.block.class_at(s, v), packed.class_at(s, v));
            }
        }
        let mut from_window = vec![KingCounts::default(); 4];
        window.score_row_range(4, 0, 4, 0, 2, &mut from_window, None);
        let mut from_block = vec![KingCounts::default(); 4];
        accumulate_row_range(&packed, 4, 0, 4, &mut from_block, None);
        assert_eq!(from_window, from_block);
    }

    #[test]
    fn truncate_drops_unpainted_tail() {
        let n = 3;
        let g = geno("only", &[1, 2, 0]);
        let mut window = ResidentBitplane::with_capacity(n, 8);
        window.pack_at(0, &g);
        window.truncate(1);
        let mut got = KingCounts::default();
        window.score_row_range(1, 0, 1, 0, 1, std::slice::from_mut(&mut got), None);
        let mut expect = KingCounts::default();
        contribute(1, 2, &mut expect);
        assert_eq!(got, expect);
    }
}
