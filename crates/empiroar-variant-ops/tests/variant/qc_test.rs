use std::collections::HashMap;
use std::collections::HashSet;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{AltCodedGenotype, DatasetGenotypeCoding};
use empiroar_identity::sample_utils::{SampleIndex, SampleSet};
use empiroar_identity::variant_utils::VariantFilter;
use empiroar_variant_ops::variant_qc::{
    calculate_batch_variant_qc_metrics, calculate_variant_qc_metrics, SampleIdOptionsRef,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_standard(genotype: &ETXRoaringGenotype, master_n_samples: u32) -> AltCodedGenotype {
        DatasetGenotypeCoding::STANDARD
            .into_alt_coded_for_analysis(genotype.clone(), master_n_samples)
            .expect("standard ALT-coded test genotype")
    }

    fn calculate_standard_qc_metrics(
        genotype: &ETXRoaringGenotype,
        sample_set: &SampleSet,
        hwe_enabled: bool,
    ) -> empiroar_variant_ops::variant_qc::VariantQCMetrics {
        let decoded = decode_standard(genotype, sample_set.sample_count() as u32);
        calculate_variant_qc_metrics(&decoded, sample_set, hwe_enabled)
    }

    fn calculate_standard_batch_qc_metrics(
        genotypes: &[&ETXRoaringGenotype],
        sample_set: &SampleSet,
        hwe_enabled: bool,
        sample_id_opts: Option<SampleIdOptionsRef<'_>>,
    ) -> Vec<empiroar_variant_ops::variant_qc::VariantQCMetrics> {
        let decoded: Vec<AltCodedGenotype> = genotypes
            .iter()
            .map(|genotype| decode_standard(genotype, sample_set.sample_count() as u32))
            .collect();
        calculate_batch_variant_qc_metrics(&decoded, sample_set, hwe_enabled, sample_id_opts)
    }

    fn create_test_genotype(variant_id: &str) -> ETXRoaringGenotype {
        let mut genotype = ETXRoaringGenotype::new(variant_id.to_string());

        // Add some test data:
        // Samples 0-2: heterozygotes
        // Samples 3-5: alternate homozygotes
        // Samples 6-8: reference homozygotes (not added to any bitmap)
        // Sample 9: missing

        for i in 0..3 {
            genotype.hets.add(i);
        }

        for i in 3..6 {
            genotype.encoded_homs.add(i);
        }

        genotype.missings.add(9);

        genotype
    }

    fn create_test_sample_set() -> SampleSet {
        SampleSet::all_samples(10, "test_set".to_string())
    }

    #[test]
    fn test_sample_set_creation() {
        let sample_set = SampleSet::all_samples(5, "test".to_string());
        assert_eq!(sample_set.sample_count(), 5);
        assert_eq!(sample_set.sample_set_id, "test");

        for i in 0..5 {
            assert!(sample_set.contains(i));
        }
        assert!(!sample_set.contains(5));
    }

    #[test]
    fn test_sample_set_from_indices() {
        let indices = vec![1, 3, 5, 7];
        let sample_set = SampleSet::from_indices(&indices, "subset".to_string());

        assert_eq!(sample_set.sample_count(), 4);
        assert!(sample_set.contains(1));
        assert!(sample_set.contains(3));
        assert!(sample_set.contains(5));
        assert!(sample_set.contains(7));
        assert!(!sample_set.contains(0));
        assert!(!sample_set.contains(2));
    }

    #[test]
    fn test_variant_qc_metrics_calculation() {
        let genotype = create_test_genotype("test_variant");
        let sample_set = create_test_sample_set();

        let metrics = calculate_standard_qc_metrics(&genotype, &sample_set, false);

        assert_eq!(metrics.variant_id, "test_variant");
        assert_eq!(metrics.sample_set_id, "test_set");
        assert_eq!(metrics.n_het, 3);
        assert_eq!(metrics.n_hom_alt, 3);
        assert_eq!(metrics.n_hom_ref, 3);
        assert_eq!(metrics.n_missing, 1);
        assert_eq!(metrics.n_not_missing, 9);

        // AC = n_het*1 + n_hom_alt*2 = 3*1 + 3*2 = 9
        assert_eq!(metrics.ac, 9);

        // AAF = AC/(2*n_not_missing) = 9/(2*9) = 0.5
        assert!((metrics.aaf - 0.5).abs() < 1e-10);

        // MAF = min(AAF, 1-AAF) = min(0.5, 0.5) = 0.5
        assert!((metrics.maf - 0.5).abs() < 1e-10);

        // MAC = AC if AAF < 0.5 else n_not_missing*2 - AC = 9 (since AAF = 0.5)
        assert_eq!(metrics.mac, 9);

        // HWE not enabled
        assert!(metrics.hwe_pvalue.is_none());
    }

    #[test]
    fn test_variant_qc_metrics_with_hwe() {
        let genotype = create_test_genotype("test_variant_hwe");
        let sample_set = create_test_sample_set();

        let metrics = calculate_standard_qc_metrics(&genotype, &sample_set, true);

        // HWE should be calculated
        assert!(metrics.hwe_pvalue.is_some());
        let hwe_pvalue = metrics.hwe_pvalue.unwrap();

        // For our test data (3 het, 3 hom_alt, 3 hom_ref),
        // this should be close to HWE expectations with p=0.5
        assert!((0.0..=1.0).contains(&hwe_pvalue));
    }

    #[test]
    fn test_variant_qc_metrics_helpers() {
        let genotype = create_test_genotype("test_variant");
        let sample_set = create_test_sample_set();

        let metrics = calculate_standard_qc_metrics(&genotype, &sample_set, false);

        // Test missingness rate
        let missingness = metrics.missingness_rate();
        assert!((missingness - 0.1).abs() < 1e-10); // 1/10 = 0.1

        // Test variant classification
        assert!(!metrics.is_monomorphic()); // MAF = 0.5, not monomorphic
        assert!(!metrics.is_rare()); // MAF = 0.5, not rare
    }

    #[test]
    fn test_monomorphic_variant() {
        let genotype = ETXRoaringGenotype::new("monomorphic_variant".to_string());
        // All samples are reference homozygotes (no hets or alt_homs)
        let sample_set = SampleSet::all_samples(10, "test_set".to_string());

        let metrics = calculate_standard_qc_metrics(&genotype, &sample_set, false);

        assert_eq!(metrics.n_het, 0);
        assert_eq!(metrics.n_hom_alt, 0);
        assert_eq!(metrics.n_hom_ref, 10);
        assert_eq!(metrics.ac, 0);
        assert_eq!(metrics.aaf, 0.0);
        assert_eq!(metrics.maf, 0.0);
        assert_eq!(metrics.mac, 0);
        assert!(metrics.is_monomorphic());
    }

    #[test]
    fn test_rare_variant() {
        let mut genotype = ETXRoaringGenotype::new("rare_variant".to_string());

        // Only 1 heterozygote out of 100 samples (MAF = 0.005)
        genotype.hets.add(0);
        let sample_set = SampleSet::all_samples(100, "test_set".to_string());

        let metrics = calculate_standard_qc_metrics(&genotype, &sample_set, false);

        assert_eq!(metrics.ac, 1);
        assert!((metrics.aaf - 0.005).abs() < 1e-10);
        assert!((metrics.maf - 0.005).abs() < 1e-10);
        assert!(metrics.is_rare());
        assert!(!metrics.is_monomorphic());
    }

    #[test]
    fn test_sample_set_from_sample_ids() {
        let master_samples = vec![
            "sample1".to_string(),
            "sample2".to_string(),
            "sample3".to_string(),
            "sample4".to_string(),
        ];

        let subset_ids = vec!["sample1".to_string(), "sample3".to_string()];

        let master_index = SampleIndex::from_borrowed(&master_samples);
        let sample_set =
            SampleSet::from_sample_ids(&subset_ids, &master_index, "subset".to_string()).unwrap();

        assert_eq!(sample_set.sample_count(), 2);
        assert!(sample_set.contains(0)); // sample1
        assert!(sample_set.contains(2)); // sample3
        assert!(!sample_set.contains(1)); // sample2
        assert!(!sample_set.contains(3)); // sample4
    }

    #[test]
    fn test_multiple_sample_sets() {
        let master_samples = vec![
            "sample1".to_string(),
            "sample2".to_string(),
            "sample3".to_string(),
            "sample4".to_string(),
        ];

        let mut definitions = HashMap::new();
        definitions.insert(
            "set1".to_string(),
            vec!["sample1".to_string(), "sample2".to_string()],
        );
        definitions.insert(
            "set2".to_string(),
            vec!["sample3".to_string(), "sample4".to_string()],
        );

        let master_index = SampleIndex::from_borrowed(&master_samples);
        let sample_sets = SampleSet::create_multiple_sets(&definitions, &master_index).unwrap();

        assert_eq!(sample_sets.len(), 2);

        let set1 = sample_sets
            .iter()
            .find(|s| s.sample_set_id == "set1")
            .unwrap();
        let set2 = sample_sets
            .iter()
            .find(|s| s.sample_set_id == "set2")
            .unwrap();

        assert_eq!(set1.sample_count(), 2);
        assert_eq!(set2.sample_count(), 2);

        assert!(set1.contains(0) && set1.contains(1));
        assert!(set2.contains(2) && set2.contains(3));
    }

    fn sample_ids_for_test() -> Vec<String> {
        (0..10).map(|i| format!("sample_{}", i)).collect()
    }

    #[test]
    fn test_sample_id_resolution_het_and_hom() {
        let genotype = create_test_genotype("var1");
        let sample_set = create_test_sample_set();
        let all_ids = sample_ids_for_test();

        let opts = SampleIdOptionsRef {
            all_sample_ids: &all_ids,
            include_missing: false,
            include_ref: false,
        };

        let results =
            calculate_standard_batch_qc_metrics(&[&genotype], &sample_set, false, Some(opts));
        let m = &results[0];

        let het_ids = m.het_sample_ids.as_ref().unwrap();
        assert_eq!(het_ids, &["sample_0", "sample_1", "sample_2"]);

        let hom_alt_ids = m.hom_alt_sample_ids.as_ref().unwrap();
        assert_eq!(hom_alt_ids, &["sample_3", "sample_4", "sample_5"]);

        assert!(m.missing_sample_ids.is_none());
        assert!(m.hom_ref_sample_ids.is_none());
    }

    #[test]
    fn test_sample_id_resolution_missing_and_ref() {
        let genotype = create_test_genotype("var1");
        let sample_set = create_test_sample_set();
        let all_ids = sample_ids_for_test();

        let opts = SampleIdOptionsRef {
            all_sample_ids: &all_ids,
            include_missing: true,
            include_ref: true,
        };

        let results =
            calculate_standard_batch_qc_metrics(&[&genotype], &sample_set, false, Some(opts));
        let m = &results[0];

        let missing_ids = m.missing_sample_ids.as_ref().unwrap();
        assert_eq!(missing_ids, &["sample_9"]);

        let ref_ids = m.hom_ref_sample_ids.as_ref().unwrap();
        assert_eq!(ref_ids, &["sample_6", "sample_7", "sample_8"]);
    }

    #[test]
    fn test_sample_ids_none_when_disabled() {
        let genotype = create_test_genotype("var1");
        let sample_set = create_test_sample_set();

        let results = calculate_standard_batch_qc_metrics(&[&genotype], &sample_set, false, None);
        let m = &results[0];

        assert!(m.het_sample_ids.is_none());
        assert!(m.hom_alt_sample_ids.is_none());
        assert!(m.missing_sample_ids.is_none());
        assert!(m.hom_ref_sample_ids.is_none());
        assert_eq!(m.n_het, 3);
    }

    #[test]
    fn test_sample_id_resolution_with_subset_sample_set() {
        let genotype = create_test_genotype("var1");
        let sample_set = SampleSet::from_indices(&[0, 3, 6, 9], "subset".to_string());
        let all_ids = sample_ids_for_test();

        let opts = SampleIdOptionsRef {
            all_sample_ids: &all_ids,
            include_missing: true,
            include_ref: true,
        };

        let results =
            calculate_standard_batch_qc_metrics(&[&genotype], &sample_set, false, Some(opts));
        let m = &results[0];

        assert_eq!(m.n_het, 1);
        assert_eq!(m.het_sample_ids.as_ref().unwrap(), &["sample_0"]);

        assert_eq!(m.n_hom_alt, 1);
        assert_eq!(m.hom_alt_sample_ids.as_ref().unwrap(), &["sample_3"]);

        assert_eq!(m.n_missing, 1);
        assert_eq!(m.missing_sample_ids.as_ref().unwrap(), &["sample_9"]);

        assert_eq!(m.n_hom_ref, 1);
        assert_eq!(m.hom_ref_sample_ids.as_ref().unwrap(), &["sample_6"]);
    }

    #[test]
    fn test_batch_variant_filter() {
        let v1 = create_test_genotype("chr1:100:A:T");
        let v2 = create_test_genotype("chr1:200:G:C");
        let v3 = create_test_genotype("chr2:300:A:G");

        let filter_ids: HashSet<String> = ["chr1:100:A:T", "chr2:300:A:G"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let filter = VariantFilter::VariantIds(filter_ids);

        let all_variants = vec![&v1, &v2, &v3];
        let filtered: Vec<&ETXRoaringGenotype> = all_variants
            .into_iter()
            .filter(|v| filter.matches_variant(&v.variant_id))
            .collect();

        assert_eq!(filtered.len(), 2);

        let sample_set = create_test_sample_set();
        let results = calculate_standard_batch_qc_metrics(&filtered, &sample_set, false, None);

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].variant_id, "chr1:100:A:T");
        assert_eq!(results[1].variant_id, "chr2:300:A:G");
    }
}
