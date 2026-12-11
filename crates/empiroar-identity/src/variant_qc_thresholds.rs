//! MAC, MAF, and missingness bounds shared by convert, variant-filter, GWAS,
//! WGR, and LD.
//!
//! Callers keep their own orientation-aware counting. They hand the resulting
//! ALT-centric counts to [`VariantQcThresholds::admits`].

/// Inclusive MAC, MAF, and missingness bounds.
///
/// A `None` field is no bound. `min_mac` admits `MAC >= min_mac`.
/// `max_missingness` admits `missingness_rate <= max_missingness`. MAF bounds
/// are in `[0.0, 0.5]`.
///
/// The in-memory field stays `max_missingness`. The JSONL key is
/// `max_missing`. HWE is outside this value: only convert and variant-filter
/// compute it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VariantQcThresholds {
    pub min_mac: Option<u32>,
    pub max_mac: Option<u32>,
    pub min_maf: Option<f64>,
    pub max_maf: Option<f64>,
    pub max_missingness: Option<f64>,
}

/// ALT-centric genotype-class counts over the cohort being evaluated.
///
/// `n_samples` is the cohort size, the missingness denominator. `n_het` and
/// `n_hom_alt` count called samples whose stored allele is the ALT class
/// after orientation. The three class counts must not overlap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenotypeClassCounts {
    pub n_het: u32,
    pub n_hom_alt: u32,
    pub n_missing: u32,
    pub n_samples: u32,
}

/// The first bound a variant fails. Order is MAC, then MAF, then missingness,
/// matching the historical convert and GWAS rejection buckets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QcRejection {
    MinMac,
    MaxMac,
    MinMaf,
    MaxMaf,
    MaxMissing,
}

impl VariantQcThresholds {
    /// True when every bound is unset.
    pub fn is_empty(&self) -> bool {
        self.min_mac.is_none()
            && self.max_mac.is_none()
            && self.min_maf.is_none()
            && self.max_maf.is_none()
            && self.max_missingness.is_none()
    }

    /// Fill each unset bound from `defaults`. A bound already set on `self`
    /// wins, the same precedence sample-set overrides use over global flags.
    pub fn with_defaults(self, defaults: &Self) -> Self {
        Self {
            min_mac: self.min_mac.or(defaults.min_mac),
            max_mac: self.max_mac.or(defaults.max_mac),
            min_maf: self.min_maf.or(defaults.min_maf),
            max_maf: self.max_maf.or(defaults.max_maf),
            max_missingness: self.max_missingness.or(defaults.max_missingness),
        }
    }

    /// Reject a bound that cannot describe a frequency or a MAC interval.
    ///
    /// `label` names the sample set, or `"<global>"` for a command-wide default.
    pub fn validate(&self, label: &str) -> Result<(), String> {
        if let (Some(lo), Some(hi)) = (self.min_mac, self.max_mac) {
            if lo > hi {
                return Err(format!(
                    "Sample set '{label}': min_mac ({lo}) exceeds max_mac ({hi})"
                ));
            }
        }
        if let (Some(lo), Some(hi)) = (self.min_maf, self.max_maf) {
            if lo > hi {
                return Err(format!(
                    "Sample set '{label}': min_maf ({lo}) exceeds max_maf ({hi})"
                ));
            }
        }
        for (name, value) in [("min_maf", self.min_maf), ("max_maf", self.max_maf)] {
            if let Some(v) = value {
                if !(0.0..=0.5).contains(&v) {
                    return Err(format!(
                        "Sample set '{label}': {name} must be in [0.0, 0.5], got {v}"
                    ));
                }
            }
        }
        if let Some(v) = self.max_missingness {
            if !(0.0..=1.0).contains(&v) {
                return Err(format!(
                    "Sample set '{label}': max_missingness must be in [0.0, 1.0], got {v}"
                ));
            }
        }
        Ok(())
    }

    /// Admit `counts` under these bounds.
    ///
    /// An empty cohort admits: there is no sample the bounds can reject.
    /// When every sample is missing, MAC and MAF are undefined, so only the
    /// missingness bound applies. A caller that also has an HWE bound skips
    /// that bound on the same `n_not_missing == 0` condition; this function
    /// does not see HWE. Called samples use inclusive comparisons. MAC is the
    /// smaller of the ALT count and the REF count over called samples.
    ///
    /// `n_missing` above `n_samples` saturates to an all-missing cohort. The
    /// counters that build [`GenotypeClassCounts`] do not produce that case.
    pub fn admits(&self, counts: &GenotypeClassCounts) -> Result<(), QcRejection> {
        if counts.n_samples == 0 {
            return Ok(());
        }
        let n_not_missing = counts.n_samples.saturating_sub(counts.n_missing);
        if n_not_missing == 0 {
            return self.admit_missingness(counts);
        }

        let ac = counts.n_het + 2 * counts.n_hom_alt;
        let total_alleles = 2 * n_not_missing;
        let aaf = ac as f64 / total_alleles as f64;
        let (maf, mac) = if aaf < 0.5 {
            (aaf, ac)
        } else {
            (1.0 - aaf, total_alleles - ac)
        };

        if let Some(min_mac) = self.min_mac {
            if mac < min_mac {
                return Err(QcRejection::MinMac);
            }
        }
        if let Some(max_mac) = self.max_mac {
            if mac > max_mac {
                return Err(QcRejection::MaxMac);
            }
        }
        if let Some(min_maf) = self.min_maf {
            if maf < min_maf {
                return Err(QcRejection::MinMaf);
            }
        }
        if let Some(max_maf) = self.max_maf {
            if maf > max_maf {
                return Err(QcRejection::MaxMaf);
            }
        }
        self.admit_missingness(counts)
    }

    fn admit_missingness(&self, counts: &GenotypeClassCounts) -> Result<(), QcRejection> {
        if let Some(max_missingness) = self.max_missingness {
            let rate = counts.n_missing as f64 / counts.n_samples as f64;
            if rate > max_missingness {
                return Err(QcRejection::MaxMissing);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(n_het: u32, n_hom_alt: u32, n_missing: u32, n_samples: u32) -> GenotypeClassCounts {
        GenotypeClassCounts {
            n_het,
            n_hom_alt,
            n_missing,
            n_samples,
        }
    }

    /// 2 het + 1 hom-alt over 10 called samples: AC 4, 20 alleles, AAF 0.2, MAC 4.
    fn mac_4() -> GenotypeClassCounts {
        counts(2, 1, 0, 10)
    }

    fn thresholds(
        min_mac: Option<u32>,
        max_mac: Option<u32>,
        min_maf: Option<f64>,
        max_maf: Option<f64>,
        max_missingness: Option<f64>,
    ) -> VariantQcThresholds {
        VariantQcThresholds {
            min_mac,
            max_mac,
            min_maf,
            max_maf,
            max_missingness,
        }
    }

    #[test]
    fn min_mac_is_inclusive() {
        let row = mac_4();
        assert!(thresholds(Some(4), None, None, None, None)
            .admits(&row)
            .is_ok());
        assert_eq!(
            thresholds(Some(5), None, None, None, None).admits(&row),
            Err(QcRejection::MinMac)
        );
    }

    #[test]
    fn max_mac_is_inclusive() {
        let row = mac_4();
        assert!(thresholds(None, Some(4), None, None, None)
            .admits(&row)
            .is_ok());
        assert_eq!(
            thresholds(None, Some(3), None, None, None).admits(&row),
            Err(QcRejection::MaxMac)
        );
    }

    #[test]
    fn min_maf_is_inclusive() {
        let row = mac_4();
        assert!(thresholds(None, None, Some(0.2), None, None)
            .admits(&row)
            .is_ok());
        assert_eq!(
            thresholds(None, None, Some(0.2000001), None, None).admits(&row),
            Err(QcRejection::MinMaf)
        );
    }

    #[test]
    fn max_maf_is_inclusive() {
        let row = mac_4();
        assert!(thresholds(None, None, None, Some(0.2), None)
            .admits(&row)
            .is_ok());
        assert_eq!(
            thresholds(None, None, None, Some(0.1999999), None).admits(&row),
            Err(QcRejection::MaxMaf)
        );
    }

    #[test]
    fn max_missingness_is_inclusive() {
        // 2 of 10 missing is exactly 0.2.
        let row = counts(2, 1, 2, 10);
        assert!(thresholds(None, None, None, None, Some(0.2))
            .admits(&row)
            .is_ok());
        assert_eq!(
            thresholds(None, None, None, None, Some(0.1999999)).admits(&row),
            Err(QcRejection::MaxMissing)
        );
    }

    #[test]
    fn all_missing_skips_allele_bounds_and_keeps_missingness() {
        let row = counts(0, 0, 10, 10);
        let every_allele_bound = thresholds(Some(1), Some(0), Some(0.01), Some(0.49), None);
        assert!(every_allele_bound.admits(&row).is_ok());
        assert_eq!(
            thresholds(Some(1), None, Some(0.01), None, Some(0.99)).admits(&row),
            Err(QcRejection::MaxMissing)
        );
        assert!(thresholds(Some(1), None, None, None, Some(1.0))
            .admits(&row)
            .is_ok());
    }

    #[test]
    fn monomorphic_called_variant_fails_min_mac() {
        let all_ref = counts(0, 0, 0, 10);
        assert_eq!(
            thresholds(Some(1), None, None, None, None).admits(&all_ref),
            Err(QcRejection::MinMac)
        );
    }

    #[test]
    fn aaf_exactly_half_uses_the_smaller_count() {
        // 5 het + 2.5 is not integral. 10 het over 10 samples: AC 10 of 20, AAF 0.5.
        // MAC is the REF count, also 10. A bound of 10 admits; 11 rejects.
        let half = counts(10, 0, 0, 10);
        assert!(thresholds(Some(10), Some(10), Some(0.5), Some(0.5), None)
            .admits(&half)
            .is_ok());
        assert_eq!(
            thresholds(Some(11), None, None, None, None).admits(&half),
            Err(QcRejection::MinMac)
        );
    }

    #[test]
    fn empty_cohort_admits_under_every_bound() {
        let row = counts(0, 0, 0, 0);
        let every = thresholds(Some(1), Some(0), Some(0.01), Some(0.0), Some(0.0));
        assert!(every.admits(&row).is_ok());
    }

    #[test]
    fn mac_is_checked_before_maf_and_missingness() {
        // MAC 0, MAF 0, missingness 0.5. min_mac wins.
        let row = counts(0, 0, 5, 10);
        assert_eq!(
            thresholds(Some(1), None, Some(0.01), None, Some(0.1)).admits(&row),
            Err(QcRejection::MinMac)
        );
    }

    #[test]
    fn with_defaults_keeps_an_explicit_bound() {
        let explicit = thresholds(Some(5), None, None, None, None);
        let defaults = thresholds(Some(1), Some(20), None, None, Some(0.1));
        let merged = explicit.with_defaults(&defaults);
        assert_eq!(merged.min_mac, Some(5));
        assert_eq!(merged.max_mac, Some(20));
        assert_eq!(merged.max_missingness, Some(0.1));
    }

    #[test]
    fn validate_rejects_an_inverted_interval_and_an_out_of_range_frequency() {
        let inverted = thresholds(Some(5), Some(1), None, None, None);
        assert!(inverted.validate("eur").unwrap_err().contains("min_mac"));
        let maf = thresholds(None, None, Some(0.6), None, None);
        assert!(maf.validate("eur").unwrap_err().contains("min_maf"));
        let missing = thresholds(None, None, None, None, Some(1.1));
        assert!(missing
            .validate("eur")
            .unwrap_err()
            .contains("max_missingness"));
    }
}
