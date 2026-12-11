//! Dense pairwise KING-robust count accumulation.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::king_counts::KingCounts;

/// Hom-ref (not in any bitmap).
pub(crate) const HOM_REF: u8 = 0;
/// Heterozygote (`hets` bitmap).
pub(crate) const HET: u8 = 1;
/// Alternate homozygote (`encoded_homs` bitmap).
pub(crate) const ALT_HOM: u8 = 2;
/// Missing (`missings` bitmap).
pub(crate) const MISSING: u8 = 3;

/// Packed lower-triangle length: `n * (n - 1) / 2`.
#[inline]
pub fn pair_len(n: usize) -> usize {
    n.saturating_mul(n.saturating_sub(1)) / 2
}

/// Packed index of pair `(i, j)` with `i > j`: `i * (i - 1) / 2 + j`.
#[inline]
pub(crate) fn pair_index(i: usize, j: usize) -> usize {
    debug_assert!(i > j);
    i * (i - 1) / 2 + j
}

/// Decode one variant into dense genotype codes over `[0, n)`.
pub(crate) fn decode_codes(geno: &ETXRoaringGenotype, n: usize, codes: &mut [u8]) {
    debug_assert_eq!(codes.len(), n);
    codes.fill(HOM_REF);
    for s in geno.hets.iter() {
        let s = s as usize;
        if s < n {
            codes[s] = HET;
        }
    }
    for s in geno.encoded_homs.iter() {
        let s = s as usize;
        if s < n {
            codes[s] = ALT_HOM;
        }
    }
    for s in geno.missings.iter() {
        let s = s as usize;
        if s < n {
            codes[s] = MISSING;
        }
    }
}

/// Sample 1 = lower index `j`, sample 2 = higher index `i`.
#[inline]
pub(crate) fn contribute(gj: u8, gi: u8, counts: &mut KingCounts) {
    if gj == MISSING || gi == MISSING {
        return;
    }
    let j_hom = gj == HOM_REF || gj == ALT_HOM;
    let i_hom = gi == HOM_REF || gi == ALT_HOM;
    if j_hom && i_hom {
        counts.homhom += 1;
        if gj != gi {
            counts.ibs0 += 1;
        }
    } else if gj == HET && gi == HET {
        counts.hethet += 1;
    } else if gj == HET && i_hom {
        counts.het1_hom2 += 1;
    } else if gi == HET && j_hom {
        counts.het2_hom1 += 1;
    }
}

pub(crate) fn accumulate_codes(codes: &[u8], n: usize, acc: &mut [KingCounts]) {
    debug_assert_eq!(acc.len(), pair_len(n));
    debug_assert_eq!(codes.len(), n);
    for i in 1..n {
        let gi = codes[i];
        let row = i * (i - 1) / 2;
        for j in 0..i {
            contribute(codes[j], gi, &mut acc[row + j]);
        }
    }
}

/// Add one variant's jointly-called genotype-class counts into `acc`.
pub fn accumulate_variant(geno: &ETXRoaringGenotype, n: usize, acc: &mut [KingCounts]) {
    if n < 2 {
        return;
    }
    let mut codes = vec![HOM_REF; n];
    decode_codes(geno, n, &mut codes);
    accumulate_codes(&codes, n, acc);
}

/// Add every variant in a decoded block into `acc`.
#[allow(dead_code)] // used by kernel tests and the king-bench example
pub fn accumulate_block(variants: &[ETXRoaringGenotype], n: usize, acc: &mut [KingCounts]) {
    for geno in variants {
        accumulate_variant(geno, n, acc);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn pair_len_and_index_are_lower_triangle() {
        assert_eq!(pair_len(0), 0);
        assert_eq!(pair_len(1), 0);
        assert_eq!(pair_len(2), 1);
        assert_eq!(pair_len(3), 3);
        assert_eq!(pair_len(8), 28);
        assert_eq!(pair_index(1, 0), 0);
        assert_eq!(pair_index(2, 0), 1);
        assert_eq!(pair_index(2, 1), 2);
        assert_eq!(pair_index(3, 0), 3);
        assert_eq!(pair_index(3, 1), 4);
        assert_eq!(pair_index(3, 2), 5);
    }

    #[test]
    fn identical_samples_contribute_hethet_homhom_and_kinship_one_half() {
        let n = 2;
        let mut acc = vec![KingCounts::default(); pair_len(n)];
        accumulate_variant(&geno("v0", &[1, 1]), n, &mut acc);
        accumulate_variant(&geno("v1", &[0, 0]), n, &mut acc);
        accumulate_variant(&geno("v2", &[2, 2]), n, &mut acc);
        accumulate_variant(&geno("v3", &[1, 1]), n, &mut acc);
        let c = acc[pair_index(1, 0)];
        assert_eq!(c.hethet, 2);
        assert_eq!(c.homhom, 2);
        assert_eq!(c.ibs0, 0);
        assert_eq!(c.het1_hom2, 0);
        assert_eq!(c.het2_hom1, 0);
        assert_eq!(c.nsnp(), 4);
        assert_eq!(c.kinship(), 0.5);
    }

    #[test]
    fn opposite_homs_increment_ibs0_and_homhom() {
        let n = 2;
        let mut acc = vec![KingCounts::default(); pair_len(n)];
        accumulate_variant(&geno("v0", &[0, 2]), n, &mut acc);
        accumulate_variant(&geno("v1", &[2, 0]), n, &mut acc);
        let c = acc[pair_index(1, 0)];
        assert_eq!(c.homhom, 2);
        assert_eq!(c.ibs0, 2);
        assert_eq!(c.hethet, 0);
        assert_eq!(c.nsnp(), 2);
    }

    #[test]
    fn missing_is_excluded_from_nsnp() {
        let n = 2;
        let mut acc = vec![KingCounts::default(); pair_len(n)];
        accumulate_variant(&geno("called", &[1, 1]), n, &mut acc);
        accumulate_variant(&geno("j_missing", &[3, 1]), n, &mut acc);
        accumulate_variant(&geno("i_missing", &[2, 3]), n, &mut acc);
        accumulate_variant(&geno("both_missing", &[3, 3]), n, &mut acc);
        let c = acc[pair_index(1, 0)];
        assert_eq!(c.hethet, 1);
        assert_eq!(c.nsnp(), 1);
        assert_eq!(c.homhom, 0);
    }

    #[test]
    fn three_samples_fill_lower_triangle_in_index_order() {
        // One variant: sample 0 hom-ref, 1 het, 2 alt-hom.
        let n = 3;
        let mut acc = vec![KingCounts::default(); pair_len(n)];
        accumulate_variant(&geno("v", &[0, 1, 2]), n, &mut acc);

        let p10 = acc[pair_index(1, 0)];
        assert_eq!(p10.het2_hom1, 1);
        assert_eq!(p10.nsnp(), 1);
        assert_eq!(p10.hethet, 0);
        assert_eq!(p10.homhom, 0);
        assert_eq!(p10.het1_hom2, 0);

        let p20 = acc[pair_index(2, 0)];
        assert_eq!(p20.homhom, 1);
        assert_eq!(p20.ibs0, 1);
        assert_eq!(p20.nsnp(), 1);

        let p21 = acc[pair_index(2, 1)];
        assert_eq!(p21.het1_hom2, 1);
        assert_eq!(p21.nsnp(), 1);
        assert_eq!(p21.het2_hom1, 0);
    }

    #[test]
    fn mixed_het_hom_directions_are_distinct() {
        let n = 2;
        let mut acc = vec![KingCounts::default(); pair_len(n)];
        accumulate_block(
            &[geno("j_het_i_hom", &[1, 0]), geno("j_hom_i_het", &[2, 1])],
            n,
            &mut acc,
        );
        let c = acc[0];
        assert_eq!(c.het1_hom2, 1);
        assert_eq!(c.het2_hom1, 1);
        assert_eq!(c.nsnp(), 2);
    }
}
