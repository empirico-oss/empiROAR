//! Between-family KING-robust kinship from genotype-class counts.
//!
//! The estimator is the between-family KING-robust statistic of Manichaikul
//! et al., *Bioinformatics* 26(22), 2010. It is scaled so that duplicate / MZ
//! twins have kinship 0.5, with canonical relationship values 0.25
//! (first-degree), 0.125 (second-degree), and 0.0625 (third-degree).

/// Jointly-called genotype-class counts for one sample pair.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KingCounts {
    /// Opposite-homozygote pairs (IBS0).
    pub ibs0: u64,
    /// Heterozygote–heterozygote pairs.
    pub hethet: u64,
    /// Sample 1 heterozygous, sample 2 homozygous.
    pub het1_hom2: u64,
    /// Sample 2 heterozygous, sample 1 homozygous.
    pub het2_hom1: u64,
    /// Homozygote–homozygote pairs (including IBS0).
    pub homhom: u64,
}

impl KingCounts {
    /// Number of SNPs jointly called in both samples.
    ///
    /// `ibs0` is a subset of `homhom` and is not added separately.
    pub fn nsnp(&self) -> u64 {
        self.homhom + self.hethet + self.het1_hom2 + self.het2_hom1
    }

    /// Between-family KING-robust kinship.
    ///
    /// `0.5 - (4·ibs0 + het1_hom2 + het2_hom1) / (4 · (hethet + min(het1_hom2, het2_hom1)))`.
    ///
    /// When `hethet + min(het1_hom2, het2_hom1)` is zero: [`f64::NAN`] if the
    /// numerator is also zero (both samples homozygous and never opposite),
    /// otherwise [`f64::NEG_INFINITY`]. Observed on PLINK 2 `--make-king-table`
    /// `.kin0` rows with the same count columns.
    pub fn kinship(&self) -> f64 {
        let denom_counts = self.hethet + self.het1_hom2.min(self.het2_hom1);
        let numerator = 4.0 * self.ibs0 as f64 + self.het1_hom2 as f64 + self.het2_hom1 as f64;
        if denom_counts == 0 {
            if numerator == 0.0 {
                return f64::NAN;
            }
            return f64::NEG_INFINITY;
        }
        0.5 - numerator / (4.0 * denom_counts as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(ibs0: u64, hethet: u64, het1_hom2: u64, het2_hom1: u64, homhom: u64) -> KingCounts {
        KingCounts {
            ibs0,
            hethet,
            het1_hom2,
            het2_hom1,
            homhom,
        }
    }

    #[test]
    fn nsnp_sums_four_jointly_called_classes_without_ibs0() {
        // ibs0 is a subset of homhom; it must not be added a second time.
        let c = counts(3, 10, 4, 5, 20);
        assert_eq!(c.nsnp(), 20 + 10 + 4 + 5);
    }

    #[test]
    fn identical_samples_have_kinship_one_half() {
        let c = counts(0, 40, 0, 0, 60);
        assert_eq!(c.nsnp(), 100);
        assert_eq!(c.kinship(), 0.5);
    }

    #[test]
    fn first_degree_like_counts_have_kinship_one_quarter() {
        // 0.5 - (100+100) / (4*(100+100)) = 0.25
        let c = counts(0, 100, 100, 100, 50);
        assert!((c.kinship() - 0.25).abs() < 1e-12);
    }

    #[test]
    fn unrelated_like_counts_have_kinship_near_zero() {
        // 0.5 - (4*50) / (4*100) = 0
        let c = counts(50, 100, 0, 0, 50);
        assert!(c.kinship().abs() < 1e-12);
    }

    #[test]
    fn asymmetric_mixed_hets_use_min_not_sum() {
        // min(20, 5) = 5 → 0.5 - 25 / (4*(10+5)) = 0.5 - 25/60 = 1/12
        // using the sum in the denom would give 0.5 - 25/(4*(10+20+5)) ≠ 1/12
        let c = counts(0, 10, 20, 5, 100);
        let expected = 0.5 - 25.0 / 60.0;
        let with_sum = 0.5 - 25.0 / (4.0 * (10.0 + 20.0 + 5.0));
        assert_ne!(expected, with_sum);
        assert!((c.kinship() - expected).abs() < 1e-12);
    }

    #[test]
    fn zero_denominator_with_ibs0_returns_negative_infinity() {
        let c = counts(7, 0, 0, 0, 12);
        assert_eq!(c.kinship(), f64::NEG_INFINITY);
    }

    #[test]
    fn zero_denominator_and_zero_numerator_returns_nan() {
        let c = counts(0, 0, 0, 0, 12);
        assert!(c.kinship().is_nan());
    }

    #[test]
    fn homhom_affects_nsnp_not_kinship() {
        let a = counts(2, 10, 4, 4, 8);
        let b = counts(2, 10, 4, 4, 80);
        assert_eq!(a.kinship(), b.kinship());
        assert_ne!(a.nsnp(), b.nsnp());
        assert_eq!(a.nsnp(), 8 + 10 + 4 + 4);
        assert_eq!(b.nsnp(), 80 + 10 + 4 + 4);
    }
}
