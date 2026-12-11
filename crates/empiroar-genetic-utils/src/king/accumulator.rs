//! Pair-count accumulator seam: dense adapter and hybrid dispatch.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::king_counts::KingCounts;

use crate::king::kernel::{accumulate_variant as accumulate_variant_dense, pair_len};
use crate::king::sparse::HybridAccumulator;

pub trait PairCountAccumulator {
    fn accumulate_variant(&mut self, geno: &ETXRoaringGenotype);
    /// Packed lower triangle, length `pair_len(n)`.
    fn finish(self) -> Vec<KingCounts>;
}

pub struct DenseAccumulator {
    n: usize,
    acc: Vec<KingCounts>,
    n_variants: usize,
}

impl DenseAccumulator {
    pub fn new(n_samples: usize) -> Self {
        Self {
            n: n_samples,
            acc: vec![KingCounts::default(); pair_len(n_samples)],
            n_variants: 0,
        }
    }
}

impl PairCountAccumulator for DenseAccumulator {
    fn accumulate_variant(&mut self, geno: &ETXRoaringGenotype) {
        self.n_variants += 1;
        accumulate_variant_dense(geno, self.n, &mut self.acc);
    }

    fn finish(self) -> Vec<KingCounts> {
        self.acc
    }
}

pub(crate) enum KingAccumulator {
    Dense(DenseAccumulator),
    Hybrid(HybridAccumulator),
}

impl KingAccumulator {
    pub(crate) fn path_counts(&self) -> (usize, usize) {
        match self {
            Self::Dense(a) => (0, a.n_variants),
            Self::Hybrid(a) => a.path_counts(),
        }
    }
}

impl PairCountAccumulator for KingAccumulator {
    fn accumulate_variant(&mut self, geno: &ETXRoaringGenotype) {
        match self {
            Self::Dense(a) => a.accumulate_variant(geno),
            Self::Hybrid(a) => a.accumulate_variant(geno),
        }
    }

    fn finish(self) -> Vec<KingCounts> {
        match self {
            Self::Dense(a) => a.finish(),
            Self::Hybrid(a) => a.finish(),
        }
    }
}

pub(crate) fn accumulator_for(n_samples: usize, force_dense: bool) -> KingAccumulator {
    if force_dense {
        KingAccumulator::Dense(DenseAccumulator::new(n_samples))
    } else {
        KingAccumulator::Hybrid(HybridAccumulator::new(n_samples))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::king::kernel::pair_index;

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
    fn dense_accumulator_three_samples_match_kernel_literals() {
        let mut acc = DenseAccumulator::new(3);
        acc.accumulate_variant(&geno("v", &[0, 1, 2]));
        let acc = acc.finish();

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
    fn accumulator_for_defaults_to_hybrid() {
        assert!(matches!(
            accumulator_for(8, false),
            KingAccumulator::Hybrid(_)
        ));
    }

    #[test]
    fn accumulator_for_force_dense() {
        assert!(matches!(
            accumulator_for(8, true),
            KingAccumulator::Dense(_)
        ));
    }

    #[test]
    fn hybrid_finish_matches_dense_finish() {
        let n = 40;
        let mut variants = Vec::new();
        variants.push(geno("all_hom", &vec![0; n]));
        let mut one_het = vec![0i8; n];
        one_het[3] = 1;
        variants.push(geno("one_het", &one_het));
        let mut one_alt = vec![0i8; n];
        one_alt[n - 1] = 2;
        variants.push(geno("one_alt", &one_alt));
        let mut two_rare = vec![0i8; n];
        two_rare[1] = 1;
        two_rare[7] = 2;
        variants.push(geno("two_rare", &two_rare));
        let mut miss_common = vec![3i8; n];
        miss_common[0] = 1;
        miss_common[2] = 0;
        variants.push(geno("miss_common", &miss_common));
        let mut miss_two = vec![3i8; n];
        miss_two[5] = 1;
        miss_two[6] = 1;
        variants.push(geno("miss_two_hets", &miss_two));
        variants.push(geno(
            "dense_mix",
            &(0..n).map(|s| ((s * 3) % 4) as i8).collect::<Vec<_>>(),
        ));
        let mut het_and_missing = vec![0i8; n];
        het_and_missing[4] = 1;
        het_and_missing[9] = 3;
        variants.push(geno("het_and_missing", &het_and_missing));
        variants.push(geno("all_missing", &vec![3; n]));
        variants.push(geno("all_alt", &vec![2; n]));

        let mut dense = DenseAccumulator::new(n);
        let mut hybrid = HybridAccumulator::new(n);
        for v in &variants {
            dense.accumulate_variant(v);
            hybrid.accumulate_variant(v);
        }
        let dense = dense.finish();
        let hybrid = hybrid.finish();
        assert_eq!(dense.len(), hybrid.len());
        for p in 0..dense.len() {
            assert_eq!(dense[p], hybrid[p], "pair index {p}");
        }
    }
}
