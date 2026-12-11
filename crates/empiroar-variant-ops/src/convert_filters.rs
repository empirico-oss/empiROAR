use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::variant_row_filter::{
    VariantFilterCriteria, VariantFilterStats, VariantFilterStatsAccumulator, VariantRowFilter,
};
use empiroar_identity::variant_qc_thresholds::{
    GenotypeClassCounts, QcRejection, VariantQcThresholds,
};
use empiroar_identity::variant_utils::SampleSet;
use std::collections::HashSet;
use std::error::Error;
use std::fs;

pub type FilterStats = VariantFilterStats;
pub type FilterCriteria = VariantFilterCriteria;
pub type FilterStatsAccumulator = VariantFilterStatsAccumulator;

/// MAC/MAF/missingness bounds in the order the convert constructors take them.
pub fn qc_thresholds(
    min_mac: Option<u32>,
    max_mac: Option<u32>,
    min_maf: Option<f64>,
    max_maf: Option<f64>,
    max_missingness: Option<f64>,
) -> empiroar_identity::variant_qc_thresholds::VariantQcThresholds {
    empiroar_identity::variant_qc_thresholds::VariantQcThresholds {
        min_mac,
        max_mac,
        min_maf,
        max_maf,
        max_missingness,
    }
}

/// Filter configuration for variant filtering during PLINK conversion
#[derive(Debug, Clone)]
pub struct ConvertVariantFilter {
    /// Set of variant IDs to include (if provided)
    variant_ids: Option<HashSet<String>>,
    /// MAC, MAF, and missingness bounds. HWE stays beside them: GWAS, WGR,
    /// and LD do not compute it.
    thresholds: VariantQcThresholds,
    /// Minimum HWE p-value. Skipped when no sample in the cohort is called.
    min_hwe: Option<f64>,
    /// Sample set to use for QC calculations
    sample_set: SampleSet,
}

impl ConvertVariantFilter {
    /// Create a filter from configuration parameters
    pub fn new(
        variant_list_file: Option<&str>,
        thresholds: VariantQcThresholds,
        min_hwe: Option<f64>,
        filter_sample_ids: Option<&[String]>,
        all_sample_ids: &[String],
    ) -> Result<Option<Self>, Box<dyn Error>> {
        if variant_list_file.is_none() && thresholds.is_empty() && min_hwe.is_none() {
            return Ok(None);
        }

        // Load variant IDs from file if provided
        // Supports: one ID per line, empty lines ignored, # comments (full line or inline)
        let variant_ids = if let Some(file_path) = variant_list_file {
            let content = fs::read_to_string(file_path)
                .map_err(|e| format!("Failed to read variant list file '{}': {}", file_path, e))?;

            let ids: HashSet<String> = content
                .lines()
                // Strip inline comments (everything after first #)
                .map(|line| line.split('#').next().unwrap_or(""))
                .map(|line| line.trim())
                .filter(|line| !line.is_empty())
                .map(|line| line.to_string())
                .collect();

            if ids.is_empty() {
                return Err(format!("No variant IDs found in file: {}", file_path).into());
            }

            Some(ids)
        } else {
            None
        };

        Self::new_with_variant_ids(
            variant_ids,
            thresholds,
            min_hwe,
            filter_sample_ids,
            all_sample_ids,
        )
    }

    pub fn new_with_variant_ids(
        variant_ids: Option<HashSet<String>>,
        thresholds: VariantQcThresholds,
        min_hwe: Option<f64>,
        filter_sample_ids: Option<&[String]>,
        all_sample_ids: &[String],
    ) -> Result<Option<Self>, Box<dyn Error>> {
        if variant_ids.is_none() && thresholds.is_empty() && min_hwe.is_none() {
            return Ok(None);
        }

        // Create sample set for QC calculations.
        // Build an ad-hoc SampleIndex from the borrowed master list since this
        // setup path does not have direct access to the genotype repository's
        // shared index. Cost is one HashMap build (same as the previous
        // implementation that lived inside `from_sample_ids`).
        let sample_set = if let Some(filter_samples) = filter_sample_ids {
            let master_index =
                empiroar_identity::sample_utils::SampleIndex::from_borrowed(all_sample_ids);
            SampleSet::from_sample_ids(filter_samples, &master_index, "filter_samples".to_string())?
        } else {
            let total_samples = all_sample_ids.len() as u32;
            SampleSet::all_samples(total_samples, "all_samples".to_string())
        };

        Ok(Some(Self {
            variant_ids,
            thresholds,
            min_hwe,
            sample_set,
        }))
    }

    /// Cheap O(1) pre-check on variant ID alone, before expensive deserialization.
    ///
    /// Returns `true` when the variant ID is in the configured variant list,
    /// or when no variant list filter is configured. Use this BEFORE calling
    /// `passes_filter` to skip deserialization for variants the variant list
    /// will reject anyway.
    #[inline]
    pub fn variant_id_in_list(&self, variant_id: &str) -> bool {
        self.variant_ids
            .as_ref()
            .is_none_or(|ids| ids.contains(variant_id))
    }

    /// Check if a variant passes all filter criteria
    /// Returns (passes, FilterStats) tuple
    pub fn passes_filter(&self, genotype: &ETXRoaringGenotype) -> (bool, FilterStats) {
        self.passes_filter_with_kept(genotype, None)
    }

    /// Same predicates as [`Self::passes_filter`]. When `kept_samples` is set,
    /// MAC, MAF, missingness, and HWE count against that master-index bitmap
    /// instead of the filter's own sample set. The variant-id check is unchanged.
    pub fn passes_filter_with_kept(
        &self,
        genotype: &ETXRoaringGenotype,
        kept_samples: Option<&Bitmap>,
    ) -> (bool, FilterStats) {
        let mut stats = FilterStats::default();
        stats.total_input += 1;

        if let Some(ref variant_ids) = self.variant_ids {
            if !variant_ids.contains(&genotype.variant_id) {
                stats.rejected_by_variant_list += 1;
                return (false, stats.clone());
            }
        }

        let (counts, hwe_pvalue) = match kept_samples {
            Some(kept) => class_counts_on(genotype, kept, self.min_hwe.is_some()),
            None => class_counts_on(genotype, &self.sample_set.samples, self.min_hwe.is_some()),
        };
        self.decide(counts, hwe_pvalue, &mut stats)
    }

    /// Same predicates as [`Self::passes_filter`]. Call only for a row that
    /// already requires the ALT complement. Hom-alt is `universe` minus the
    /// three stored bitmaps, intersected with the filter sample set. A flipped
    /// minor-encoded row still has `encoded_allele_is_alt`, and its stored
    /// hom slot is the minor class, so that flag is not the ALT class. The
    /// stored bitmaps are not rewritten. Missingness stays `n_missing /
    /// |filter sample set|`.
    pub fn passes_filter_within(
        &self,
        genotype: &ETXRoaringGenotype,
        universe: &Bitmap,
    ) -> (bool, FilterStats) {
        let mut stats = FilterStats::default();
        stats.total_input += 1;
        if let Some(ref variant_ids) = self.variant_ids {
            if !variant_ids.contains(&genotype.variant_id) {
                stats.rejected_by_variant_list += 1;
                return (false, stats.clone());
            }
        }
        let (counts, hwe_pvalue) = class_counts_within(
            genotype,
            &self.sample_set.samples,
            universe,
            self.min_hwe.is_some(),
        );
        self.decide(counts, hwe_pvalue, &mut stats)
    }

    fn decide(
        &self,
        counts: GenotypeClassCounts,
        hwe_pvalue: Option<f64>,
        stats: &mut FilterStats,
    ) -> (bool, FilterStats) {
        if let Err(rejection) = self.thresholds.admits(&counts) {
            match rejection {
                QcRejection::MinMac | QcRejection::MaxMac => stats.rejected_by_mac += 1,
                QcRejection::MinMaf | QcRejection::MaxMaf => stats.rejected_by_maf += 1,
                QcRejection::MaxMissing => stats.rejected_by_missingness += 1,
            }
            return (false, stats.clone());
        }

        // HWE is undefined when nothing is called, the same skip `admits`
        // applies to MAC and MAF. A required p-value that the counter could
        // not produce still rejects a called variant.
        let called = counts.n_samples > counts.n_missing;
        if called {
            if let Some(min_hwe) = self.min_hwe {
                match hwe_pvalue {
                    Some(hwe_pvalue) if hwe_pvalue < min_hwe => {
                        stats.rejected_by_hwe += 1;
                        return (false, stats.clone());
                    }
                    None => {
                        stats.rejected_by_hwe += 1;
                        return (false, stats.clone());
                    }
                    Some(_) => {}
                }
            }
        }

        stats.passed += 1;
        (true, stats.clone())
    }

    /// Get a summary of the filter criteria
    pub fn get_filter_criteria(&self) -> FilterCriteria {
        FilterCriteria {
            min_mac: self.thresholds.min_mac,
            max_mac: self.thresholds.max_mac,
            min_maf: self.thresholds.min_maf,
            max_maf: self.thresholds.max_maf,
            max_missingness: self.thresholds.max_missingness,
            min_hwe_pvalue: self.min_hwe,
            variant_list_file: None, // Will be set externally
            variant_list_count: self.variant_ids.as_ref().map(|ids| ids.len()),
            regions: None,
        }
    }

    /// Get the sample set ID used for filtering
    pub fn sample_set_id(&self) -> &str {
        &self.sample_set.sample_set_id
    }
}

fn class_counts_on(
    genotype: &ETXRoaringGenotype,
    valid_samples: &Bitmap,
    hwe_enabled: bool,
) -> (GenotypeClassCounts, Option<f64>) {
    use empiroar_core::genotype_orientation::naive_bitmap_counts;

    let (n_het, n_hom_stored, n_missing, n_total) = naive_bitmap_counts(genotype, valid_samples);
    let n_not_missing = n_total.saturating_sub(n_missing);
    let n_hom_other = n_not_missing
        .saturating_sub(n_hom_stored)
        .saturating_sub(n_het);
    let counts = GenotypeClassCounts {
        n_het: n_het as u32,
        n_hom_alt: n_hom_stored as u32,
        n_missing: n_missing as u32,
        n_samples: n_total as u32,
    };
    let hwe_pvalue = hwe_enabled.then(|| {
        crate::variant_qc::hwe_exact_midp_pvalue(
            n_hom_other as u32,
            n_het as u32,
            n_hom_stored as u32,
        )
    });
    (counts, hwe_pvalue)
}

fn class_counts_within(
    genotype: &ETXRoaringGenotype,
    valid_samples: &Bitmap,
    universe: &Bitmap,
    hwe_enabled: bool,
) -> (GenotypeClassCounts, Option<f64>) {
    use empiroar_core::genotype_orientation::naive_bitmap_counts;

    let (n_het, n_hom_stored, n_missing, n_total) = naive_bitmap_counts(genotype, valid_samples);
    // The decode scope contains the QC set, so a QC index outside `universe`
    // is not a called sample. Hom-alt is that intersection minus the three
    // stored classes. `n_hom_stored` is already the QC intersection.
    let n_observed = valid_samples.and_cardinality(universe);
    let n_not_missing = n_observed.saturating_sub(n_missing);
    let n_hom_alt = n_not_missing
        .saturating_sub(n_het)
        .saturating_sub(n_hom_stored);
    let counts = GenotypeClassCounts {
        n_het: n_het as u32,
        n_hom_alt: n_hom_alt as u32,
        n_missing: n_missing as u32,
        n_samples: n_total as u32,
    };
    let hwe_pvalue = hwe_enabled.then(|| {
        let n_hom_ref = n_not_missing
            .saturating_sub(n_hom_alt)
            .saturating_sub(n_het);
        crate::variant_qc::hwe_exact_midp_pvalue(n_hom_ref as u32, n_het as u32, n_hom_alt as u32)
    });
    (counts, hwe_pvalue)
}

impl VariantRowFilter for ConvertVariantFilter {
    fn variant_id_in_list(&self, variant_id: &str) -> bool {
        ConvertVariantFilter::variant_id_in_list(self, variant_id)
    }

    fn passes_filter(&self, genotype: &ETXRoaringGenotype) -> (bool, VariantFilterStats) {
        ConvertVariantFilter::passes_filter(self, genotype)
    }

    fn filter_criteria(&self) -> VariantFilterCriteria {
        self.get_filter_criteria()
    }

    fn sample_set_id(&self) -> &str {
        ConvertVariantFilter::sample_set_id(self)
    }
}

#[cfg(test)]
mod tests {
    use super::{qc_thresholds, ConvertVariantFilter};
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use std::fs;

    fn temp_file_path(prefix: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "{}_{}_{}.txt",
            prefix,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock should be after unix epoch")
                .as_nanos()
        ))
    }

    #[test]
    fn variant_list_filter_rejects_non_listed_variant() {
        let variant_list = temp_file_path("convert_filter_variants");
        fs::write(&variant_list, "chr1:10:A:G\n").expect("should write variant list");

        let all_sample_ids = vec!["s1".to_string(), "s2".to_string()];
        let filter = ConvertVariantFilter::new(
            variant_list.to_str(),
            qc_thresholds(None, None, None, None, None),
            None,
            None,
            &all_sample_ids,
        )
        .expect("filter creation should succeed")
        .expect("filter should be active");

        let mut genotype = ETXRoaringGenotype::new("chr1:11:C:T".to_string());
        genotype.hets.add(0);
        let (passes, stats) = filter.passes_filter(&genotype);
        assert!(!passes);
        assert_eq!(stats.rejected_by_variant_list, 1);

        fs::remove_file(variant_list).expect("temp file should be removable");
    }

    #[test]
    fn mac_filter_rejects_low_mac_variant() {
        let all_sample_ids = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];
        let filter = ConvertVariantFilter::new(
            None,
            qc_thresholds(Some(2), None, None, None, None),
            None,
            None,
            &all_sample_ids,
        )
        .expect("filter creation should succeed")
        .expect("filter should be active");

        let mut genotype = ETXRoaringGenotype::new("chr1:12:G:A".to_string());
        genotype.hets.add(0); // MAC=1 for this variant
        let (passes, stats) = filter.passes_filter(&genotype);
        assert!(!passes);
        assert_eq!(stats.rejected_by_mac, 1);
    }

    #[test]
    fn filter_decision_is_invariant_to_exchanged_homozygote_slots() {
        let all_sample_ids: Vec<String> = (0..6).map(|idx| format!("s{idx}")).collect();
        let filter = ConvertVariantFilter::new(
            None,
            qc_thresholds(Some(3), None, Some(0.2), None, Some(0.2)),
            Some(0.01),
            None,
            &all_sample_ids,
        )
        .expect("filter creation should succeed")
        .expect("filter should be active");

        let mut first_slot = ETXRoaringGenotype::new("chr1:13:A:G".to_string());
        first_slot.hets.add(1);
        first_slot.encoded_homs.add(0);
        first_slot.missings.add(5);

        let mut exchanged_slot = ETXRoaringGenotype::new("chr1:13:A:G".to_string());
        exchanged_slot.hets.add(1);
        exchanged_slot.encoded_homs.add_many(&[2, 3, 4]);
        exchanged_slot.missings.add(5);

        assert_eq!(
            filter.passes_filter(&first_slot).0,
            filter.passes_filter(&exchanged_slot).0
        );
    }
}
