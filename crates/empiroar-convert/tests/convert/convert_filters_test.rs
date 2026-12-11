use croaring::Bitmap;
use std::fs::File;
use std::io::Write;
use tempfile::tempdir;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_variant_ops::convert_filters::{
    qc_thresholds, ConvertVariantFilter, FilterStats, FilterStatsAccumulator,
};

// Helper function to create a test genotype with specific properties
fn create_test_genotype(
    variant_id: &str,
    n_het: u32,
    n_hom_alt: u32,
    n_missing: u32,
    _total_samples: u32,
) -> ETXRoaringGenotype {
    let mut hets = Bitmap::new();
    let mut encoded_homs = Bitmap::new();
    let mut missings = Bitmap::new();

    // Add heterozygous samples
    for i in 0..n_het {
        hets.add(i);
    }

    // Add homozygous alternate samples
    for i in n_het..(n_het + n_hom_alt) {
        encoded_homs.add(i);
    }

    // Add missing samples
    for i in (n_het + n_hom_alt)..(n_het + n_hom_alt + n_missing) {
        missings.add(i);
    }

    // Remaining samples are homozygous reference (not stored in any bitmap)

    ETXRoaringGenotype::from_bitmaps(
        variant_id.to_string(),
        hets,
        encoded_homs,
        missings,
        empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
    )
}

// Helper to create sample IDs
fn create_sample_ids(count: usize) -> Vec<String> {
    (0..count).map(|i| format!("sample_{}", i)).collect()
}

// ============================================================================
// VARIANT ID PRE-CHECK (used before deserialization in variant-filter)
// ============================================================================

#[test]
fn test_variant_id_in_list_without_variant_list_filter() {
    let sample_ids = create_sample_ids(10);
    // Need at least one QC criterion so `ConvertVariantFilter::new` returns `Some`;
    // with no variant list file, `variant_id_in_list` must still accept every ID.
    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(Some(1), None, None, None, None),
        None,
        None,
        &sample_ids,
    )
    .unwrap()
    .unwrap();

    assert!(
        filter.variant_id_in_list("chr1:1:A:G"),
        "No variant list means every ID is accepted by the pre-check"
    );
}

#[test]
fn test_variant_id_in_list_with_variant_list_filter() {
    let temp_dir = tempdir().unwrap();
    let variant_list_path = temp_dir.path().join("variants.txt");
    let mut file = File::create(&variant_list_path).unwrap();
    writeln!(file, "chr1:1000:A:T").unwrap();
    writeln!(file, "chr2:2000:G:C").unwrap();

    let sample_ids = create_sample_ids(10);
    let filter = ConvertVariantFilter::new(
        Some(variant_list_path.to_str().unwrap()),
        qc_thresholds(None, None, None, None, None),
        None,
        None,
        &sample_ids,
    )
    .unwrap()
    .unwrap();

    assert!(filter.variant_id_in_list("chr1:1000:A:T"));
    assert!(filter.variant_id_in_list("chr2:2000:G:C"));
    assert!(!filter.variant_id_in_list("chr1:999:A:T"));
}

// ============================================================================
// FILTER CREATION TESTS
// ============================================================================

#[test]
fn test_filter_creation_no_criteria_returns_none() {
    let sample_ids = create_sample_ids(100);

    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(
            // variant_list_file
            None, // min_mac
            None, // max_mac
            None, // min_maf
            None, // max_maf
            None,
        ), // max_missingness
        None, // min_hwe_pvalue
        None, // filter_sample_ids
        &sample_ids,
    )
    .unwrap();

    assert!(
        filter.is_none(),
        "Should return None when no filter criteria specified"
    );
}

#[test]
fn test_filter_creation_with_variant_list() {
    let temp_dir = tempdir().unwrap();
    let variant_list_path = temp_dir.path().join("variants.txt");

    // Create variant list file
    let mut file = File::create(&variant_list_path).unwrap();
    writeln!(file, "chr1:1000:A:T").unwrap();
    writeln!(file, "chr1:2000:G:C").unwrap();
    writeln!(file, "# This is a comment").unwrap();
    writeln!(file, "chr2:3000:A:G").unwrap();

    let sample_ids = create_sample_ids(100);
    let filter = ConvertVariantFilter::new(
        Some(variant_list_path.to_str().unwrap()),
        qc_thresholds(None, None, None, None, None),
        None,
        None,
        &sample_ids,
    )
    .unwrap();

    assert!(filter.is_some(), "Should create filter with variant list");
}

#[test]
fn test_filter_creation_with_mac_thresholds() {
    let sample_ids = create_sample_ids(100);

    // Min MAC only
    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(Some(10), None, None, None, None),
        None,
        None,
        &sample_ids,
    )
    .unwrap();
    assert!(filter.is_some());

    // Max MAC only
    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(None, Some(50), None, None, None),
        None,
        None,
        &sample_ids,
    )
    .unwrap();
    assert!(filter.is_some());

    // Both min and max MAC
    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(Some(10), Some(50), None, None, None),
        None,
        None,
        &sample_ids,
    )
    .unwrap();
    assert!(filter.is_some());
}

#[test]
fn test_filter_creation_with_maf_thresholds() {
    let sample_ids = create_sample_ids(100);

    // Min MAF only
    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(None, None, Some(0.01), None, None),
        None,
        None,
        &sample_ids,
    )
    .unwrap();
    assert!(filter.is_some());

    // Max MAF only
    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(None, None, None, Some(0.5), None),
        None,
        None,
        &sample_ids,
    )
    .unwrap();
    assert!(filter.is_some());

    // Both min and max MAF
    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(None, None, Some(0.01), Some(0.5), None),
        None,
        None,
        &sample_ids,
    )
    .unwrap();
    assert!(filter.is_some());
}

#[test]
fn test_filter_creation_with_missingness() {
    let sample_ids = create_sample_ids(100);

    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(None, None, None, None, Some(0.05)),
        None,
        None,
        &sample_ids,
    )
    .unwrap();

    assert!(filter.is_some());
}

#[test]
fn test_filter_creation_with_hwe() {
    let sample_ids = create_sample_ids(100);

    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(None, None, None, None, None),
        Some(1e-6),
        None,
        &sample_ids,
    )
    .unwrap();

    assert!(filter.is_some());
}

#[test]
fn test_filter_creation_with_sample_subset() {
    let sample_ids = create_sample_ids(100);
    let subset_ids: Vec<String> = sample_ids[0..50].to_vec();

    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(Some(5), None, None, None, None),
        None,
        Some(&subset_ids),
        &sample_ids,
    )
    .unwrap();

    assert!(filter.is_some());
}

#[test]
fn test_filter_creation_missing_variant_list_file() {
    let sample_ids = create_sample_ids(100);

    let result = ConvertVariantFilter::new(
        Some("/nonexistent/file.txt"),
        qc_thresholds(None, None, None, None, None),
        None,
        None,
        &sample_ids,
    );

    assert!(
        result.is_err(),
        "Should error when variant list file doesn't exist"
    );
}

// ============================================================================
// INDIVIDUAL FILTER LOGIC TESTS
// ============================================================================

#[test]
fn test_mac_filter_min() {
    let sample_ids = create_sample_ids(100);

    // Create filter with min MAC = 10
    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(Some(10), None, None, None, None),
        None,
        None,
        &sample_ids,
    )
    .unwrap()
    .unwrap();

    // Variant with MAC = 5 (should fail)
    // 2 het + 1 hom_alt = 2*1 + 1*2 = 4 alleles (MAC = 4)
    let low_mac = create_test_genotype("chr1:1000:A:T", 2, 1, 0, 100);
    let (passes, _) = filter.passes_filter(&low_mac);
    assert!(!passes, "Should reject variant with MAC < 10");

    // Variant with MAC = 15 (should pass)
    // 5 het + 5 hom_alt = 5*1 + 5*2 = 15 alleles (MAC = 15)
    let high_mac = create_test_genotype("chr1:2000:G:C", 5, 5, 0, 100);
    let (passes, _) = filter.passes_filter(&high_mac);
    assert!(passes, "Should accept variant with MAC >= 10");
}

#[test]
fn test_mac_filter_max() {
    let sample_ids = create_sample_ids(100);

    // Create filter with max MAC = 20
    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(None, Some(20), None, None, None),
        None,
        None,
        &sample_ids,
    )
    .unwrap()
    .unwrap();

    // Variant with MAC = 15 (should pass)
    let low_mac = create_test_genotype("chr1:1000:A:T", 5, 5, 0, 100);
    let (passes, _) = filter.passes_filter(&low_mac);
    assert!(passes, "Should accept variant with MAC <= 20");

    // Variant with MAC = 30 (should fail)
    // 10 het + 10 hom_alt = 10*1 + 10*2 = 30 alleles (MAC = 30)
    let high_mac = create_test_genotype("chr1:2000:G:C", 10, 10, 0, 100);
    let (passes, _) = filter.passes_filter(&high_mac);
    assert!(!passes, "Should reject variant with MAC > 20");
}

#[test]
fn test_mac_filter_range() {
    let sample_ids = create_sample_ids(100);

    // Create filter with MAC range [10, 20]
    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(Some(10), Some(20), None, None, None),
        None,
        None,
        &sample_ids,
    )
    .unwrap()
    .unwrap();

    // MAC = 5 (should fail - too low)
    let too_low = create_test_genotype("chr1:1000:A:T", 2, 1, 0, 100);
    let (passes, _) = filter.passes_filter(&too_low);
    assert!(!passes);

    // MAC = 15 (should pass - in range)
    let in_range = create_test_genotype("chr1:2000:G:C", 5, 5, 0, 100);
    let (passes, _) = filter.passes_filter(&in_range);
    assert!(passes);

    // MAC = 30 (should fail - too high)
    let too_high = create_test_genotype("chr1:3000:A:G", 10, 10, 0, 100);
    let (passes, _) = filter.passes_filter(&too_high);
    assert!(!passes);
}

#[test]
fn test_maf_filter() {
    let sample_ids = create_sample_ids(100);

    // Create filter with min MAF = 0.05
    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(None, None, Some(0.05), None, None),
        None,
        None,
        &sample_ids,
    )
    .unwrap()
    .unwrap();

    // Low MAF variant: 2 het, 1 hom_alt = 4 alleles / 200 = 0.02 MAF (should fail)
    let low_maf = create_test_genotype("chr1:1000:A:T", 2, 1, 0, 100);
    let (passes, _) = filter.passes_filter(&low_maf);
    assert!(!passes, "Should reject variant with MAF < 0.05");

    // High MAF variant: 5 het, 5 hom_alt = 15 alleles / 200 = 0.075 MAF (should pass)
    let high_maf = create_test_genotype("chr1:2000:G:C", 5, 5, 0, 100);
    let (passes, _) = filter.passes_filter(&high_maf);
    assert!(passes, "Should accept variant with MAF >= 0.05");
}

#[test]
fn test_missingness_filter() {
    let sample_ids = create_sample_ids(100);

    // Create filter with max missingness = 0.05 (5%)
    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(None, None, None, None, Some(0.05)),
        None,
        None,
        &sample_ids,
    )
    .unwrap()
    .unwrap();

    // Low missingness: 2 missing / 100 = 2% (should pass)
    let low_missing = create_test_genotype("chr1:1000:A:T", 10, 10, 2, 100);
    let (passes, _) = filter.passes_filter(&low_missing);
    assert!(passes, "Should accept variant with missingness <= 5%");

    // High missingness: 10 missing / 100 = 10% (should fail)
    let high_missing = create_test_genotype("chr1:2000:G:C", 10, 10, 10, 100);
    let (passes, _) = filter.passes_filter(&high_missing);
    assert!(!passes, "Should reject variant with missingness > 5%");
}

#[test]
fn test_variant_list_filter() {
    let temp_dir = tempdir().unwrap();
    let variant_list_path = temp_dir.path().join("variants.txt");

    // Create variant list file
    let mut file = File::create(&variant_list_path).unwrap();
    writeln!(file, "chr1:1000:A:T").unwrap();
    writeln!(file, "chr1:2000:G:C").unwrap();

    let sample_ids = create_sample_ids(100);
    let filter = ConvertVariantFilter::new(
        Some(variant_list_path.to_str().unwrap()),
        qc_thresholds(None, None, None, None, None),
        None,
        None,
        &sample_ids,
    )
    .unwrap()
    .unwrap();

    // Variant in list (should pass)
    let in_list = create_test_genotype("chr1:1000:A:T", 10, 10, 0, 100);
    let (passes, _) = filter.passes_filter(&in_list);
    assert!(passes, "Should accept variant in list");

    // Variant not in list (should fail)
    let not_in_list = create_test_genotype("chr1:3000:C:G", 10, 10, 0, 100);
    let (passes, _) = filter.passes_filter(&not_in_list);
    assert!(!passes, "Should reject variant not in list");
}

// ============================================================================
// COMBINED FILTER TESTS (AND LOGIC)
// ============================================================================

#[test]
fn test_combined_filters_mac_and_maf() {
    let sample_ids = create_sample_ids(100);

    // Create filter with min MAC = 10 AND min MAF = 0.05
    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(Some(10), None, Some(0.05), None, None),
        None,
        None,
        &sample_ids,
    )
    .unwrap()
    .unwrap();

    // Variant with MAC = 15 (0.075 MAF) - passes both (should pass)
    let passes_both = create_test_genotype("chr1:1000:A:T", 5, 5, 0, 100);
    let (passes, stats) = filter.passes_filter(&passes_both);
    assert!(passes, "Should accept variant passing both filters");
    assert_eq!(stats.passed, 1);

    // Variant with MAC = 5 (0.025 MAF) - fails both (should fail)
    let fails_both = create_test_genotype("chr1:2000:G:C", 2, 1, 0, 100);
    let (passes, stats) = filter.passes_filter(&fails_both);
    assert!(!passes, "Should reject variant failing MAC filter");
    assert_eq!(stats.rejected_by_mac, 1);

    // Variant with MAC = 15 but MAF = 0.03 (if we had such a variant)
    // This is tricky to construct, but the key point is tested above
}

#[test]
fn test_combined_filters_all_types() {
    let temp_dir = tempdir().unwrap();
    let variant_list_path = temp_dir.path().join("variants.txt");

    let mut file = File::create(&variant_list_path).unwrap();
    writeln!(file, "chr1:1000:A:T").unwrap();
    writeln!(file, "chr1:2000:G:C").unwrap();

    let sample_ids = create_sample_ids(100);

    // Create filter with multiple criteria
    let filter = ConvertVariantFilter::new(
        Some(variant_list_path.to_str().unwrap()),
        qc_thresholds(
            Some(10), // min MAC
            None,
            Some(0.05), // min MAF
            None,
            Some(0.05),
        ), // max missingness
        None,
        None,
        &sample_ids,
    )
    .unwrap()
    .unwrap();

    // Variant that passes all filters
    let passes_all = create_test_genotype("chr1:1000:A:T", 5, 5, 2, 100);
    let (passes, _) = filter.passes_filter(&passes_all);
    assert!(passes, "Should accept variant passing all filters");

    // Variant not in list (fails first check)
    let not_in_list = create_test_genotype("chr1:3000:C:G", 5, 5, 2, 100);
    let (passes, stats) = filter.passes_filter(&not_in_list);
    assert!(!passes);
    assert_eq!(stats.rejected_by_variant_list, 1);

    // Variant in list but high missingness
    let high_missing = create_test_genotype("chr1:2000:G:C", 5, 5, 10, 100);
    let (passes, stats) = filter.passes_filter(&high_missing);
    assert!(!passes);
    assert_eq!(stats.rejected_by_missingness, 1);
}

#[test]
fn test_filter_rejection_tracking() {
    let sample_ids = create_sample_ids(100);

    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(
            Some(10), // min MAC
            None,
            Some(0.05), // min MAF
            None,
            Some(0.05),
        ), // max missingness
        None,
        None,
        &sample_ids,
    )
    .unwrap()
    .unwrap();

    // Test MAC rejection
    let low_mac = create_test_genotype("chr1:1000:A:T", 2, 1, 0, 100);
    let (passes, stats) = filter.passes_filter(&low_mac);
    assert!(!passes);
    assert_eq!(stats.rejected_by_mac, 1);
    assert_eq!(stats.rejected_by_maf, 0);

    // Test MAF rejection (need variant with acceptable MAC but low MAF)
    // This is actually hard to create, so we'll test missingness instead

    // Test missingness rejection
    let high_missing = create_test_genotype("chr1:2000:G:C", 5, 5, 10, 100);
    let (passes, stats) = filter.passes_filter(&high_missing);
    assert!(!passes);
    assert_eq!(stats.rejected_by_missingness, 1);
}

// ============================================================================
// FILTER STATS TESTS
// ============================================================================

#[test]
fn test_filter_stats_merge() {
    let mut stats1 = FilterStats {
        total_input: 10,
        passed: 5,
        rejected_by_invalid_id: 0,
        rejected_by_variant_list: 1,
        rejected_by_mac: 2,
        rejected_by_maf: 1,
        rejected_by_missingness: 1,
        rejected_by_hwe: 0,
        rejected_by_region: 1,
    };

    let stats2 = FilterStats {
        total_input: 15,
        passed: 8,
        rejected_by_invalid_id: 0,
        rejected_by_variant_list: 2,
        rejected_by_mac: 3,
        rejected_by_maf: 1,
        rejected_by_missingness: 1,
        rejected_by_hwe: 0,
        rejected_by_region: 2,
    };

    stats1.merge(&stats2);

    assert_eq!(stats1.total_input, 25);
    assert_eq!(stats1.passed, 13);
    assert_eq!(stats1.rejected_by_variant_list, 3);
    assert_eq!(stats1.rejected_by_region, 3);
    assert_eq!(stats1.rejected_by_mac, 5);
    assert_eq!(stats1.rejected_by_maf, 2);
    assert_eq!(stats1.rejected_by_missingness, 2);
}

#[test]
fn test_filter_stats_total_filtered() {
    let stats = FilterStats {
        total_input: 100,
        passed: 70,
        rejected_by_invalid_id: 0,
        rejected_by_variant_list: 5,
        rejected_by_mac: 10,
        rejected_by_maf: 5,
        rejected_by_missingness: 8,
        rejected_by_hwe: 2,
        rejected_by_region: 4,
    };

    assert_eq!(stats.total_filtered(), 34);
}

#[test]
fn test_filter_stats_breakdown() {
    let stats = FilterStats {
        total_input: 100,
        passed: 70,
        rejected_by_invalid_id: 0,
        rejected_by_variant_list: 5,
        rejected_by_mac: 10,
        rejected_by_maf: 5,
        rejected_by_missingness: 8,
        rejected_by_hwe: 2,
        rejected_by_region: 3,
    };

    let breakdown = stats.get_breakdown();

    assert_eq!(breakdown.get("variant_list"), Some(&5));
    assert_eq!(breakdown.get("region"), Some(&3));
    assert_eq!(breakdown.get("mac"), Some(&10));
    assert_eq!(breakdown.get("maf"), Some(&5));
    assert_eq!(breakdown.get("missingness"), Some(&8));
    assert_eq!(breakdown.get("hwe"), Some(&2));
}

#[test]
fn test_filter_stats_accumulator() {
    let accumulator = FilterStatsAccumulator::new();

    let stats1 = FilterStats {
        total_input: 10,
        passed: 7,
        rejected_by_mac: 3,
        ..Default::default()
    };

    let stats2 = FilterStats {
        total_input: 15,
        passed: 10,
        rejected_by_maf: 5,
        ..Default::default()
    };

    accumulator.add(&stats1);
    accumulator.add(&stats2);

    let final_stats = accumulator.get();
    assert_eq!(final_stats.total_input, 25);
    assert_eq!(final_stats.passed, 17);
    assert_eq!(final_stats.rejected_by_mac, 3);
    assert_eq!(final_stats.rejected_by_maf, 5);
}

#[test]
fn test_filter_stats_accumulator_thread_safe() {
    use std::sync::Arc;
    use std::thread;

    let accumulator = Arc::new(FilterStatsAccumulator::new());
    let mut handles = vec![];

    // Simulate parallel updates from multiple threads
    for _ in 0..10 {
        let acc = Arc::clone(&accumulator);
        let handle = thread::spawn(move || {
            let stats = FilterStats {
                total_input: 10,
                passed: 8,
                rejected_by_mac: 2,
                ..Default::default()
            };
            acc.add(&stats);
        });
        handles.push(handle);
    }

    for handle in handles {
        handle.join().unwrap();
    }

    let final_stats = accumulator.get();
    assert_eq!(final_stats.total_input, 100); // 10 threads * 10
    assert_eq!(final_stats.passed, 80); // 10 threads * 8
    assert_eq!(final_stats.rejected_by_mac, 20); // 10 threads * 2
}

// ============================================================================
// EDGE CASES
// ============================================================================

#[test]
fn test_zero_mac_variant() {
    let sample_ids = create_sample_ids(100);

    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(Some(1), None, None, None, None),
        None,
        None,
        &sample_ids,
    )
    .unwrap()
    .unwrap();

    // Monomorphic variant (all reference) - MAC = 0
    let zero_mac = create_test_genotype("chr1:1000:A:T", 0, 0, 0, 100);
    let (passes, stats) = filter.passes_filter(&zero_mac);

    assert!(!passes, "Should reject variant with MAC = 0");
    assert_eq!(stats.rejected_by_mac, 1);
}

#[test]
fn test_extreme_maf_values() {
    let sample_ids = create_sample_ids(100);

    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(None, None, Some(0.01), Some(0.49), None),
        None,
        None,
        &sample_ids,
    )
    .unwrap()
    .unwrap();

    // MAF = 0.0 (monomorphic)
    let maf_zero = create_test_genotype("chr1:1000:A:T", 0, 0, 0, 100);
    let (passes, _) = filter.passes_filter(&maf_zero);
    assert!(!passes, "Should reject MAF = 0.0");

    // MAF = 0.5 (max possible)
    // Need 50 het + 25 hom_alt = 50*1 + 25*2 = 100 alleles / 200 = 0.5
    let maf_fifty = create_test_genotype("chr1:2000:G:C", 50, 25, 0, 100);
    let (passes, _) = filter.passes_filter(&maf_fifty);
    assert!(!passes, "Should reject MAF = 0.5 (exceeds 0.49 max)");
}

#[test]
fn test_all_missing_variant() {
    let sample_ids = create_sample_ids(100);

    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(None, None, None, None, Some(0.99)),
        None,
        None,
        &sample_ids,
    )
    .unwrap()
    .unwrap();

    // All samples missing
    let all_missing = create_test_genotype("chr1:1000:A:T", 0, 0, 100, 100);
    let (passes, stats) = filter.passes_filter(&all_missing);

    assert!(
        !passes,
        "Should reject all-missing variant above max missingness"
    );
    assert_eq!(stats.rejected_by_missingness, 1);

    // MAC and HWE are undefined when nothing is called. The same row is kept.
    let mac_only = ConvertVariantFilter::new(
        None,
        qc_thresholds(Some(1), None, None, None, None),
        Some(0.99),
        None,
        &sample_ids,
    )
    .unwrap()
    .unwrap();
    let (passes, stats) = mac_only.passes_filter(&all_missing);
    assert!(passes, "all-missing skips MAC and HWE");
    assert_eq!(stats.passed, 1);
    assert_eq!(stats.rejected_by_mac, 0);
    assert_eq!(stats.rejected_by_hwe, 0);
}

#[test]
fn test_monomorphic_variant() {
    let sample_ids = create_sample_ids(100);

    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(Some(1), None, None, None, None),
        None,
        None,
        &sample_ids,
    )
    .unwrap()
    .unwrap();

    // All homozygous reference (monomorphic)
    let monomorphic = create_test_genotype("chr1:1000:A:T", 0, 0, 0, 100);
    let (passes, _) = filter.passes_filter(&monomorphic);
    assert!(!passes, "Should reject monomorphic variant");
}

#[test]
fn test_filter_criteria_serialization() {
    let sample_ids = create_sample_ids(100);

    let filter = ConvertVariantFilter::new(
        None,
        qc_thresholds(Some(10), Some(100), Some(0.01), Some(0.5), Some(0.05)),
        Some(1e-6),
        None,
        &sample_ids,
    )
    .unwrap()
    .unwrap();

    let criteria = filter.get_filter_criteria();

    assert_eq!(criteria.min_mac, Some(10));
    assert_eq!(criteria.max_mac, Some(100));
    assert_eq!(criteria.min_maf, Some(0.01));
    assert_eq!(criteria.max_maf, Some(0.5));
    assert_eq!(criteria.max_missingness, Some(0.05));
    assert_eq!(criteria.min_hwe_pvalue, Some(1e-6));

    // Test JSON serialization
    let json = serde_json::to_string(&criteria).unwrap();
    assert!(json.contains("min_mac"));
    assert!(json.contains("10"));
}
