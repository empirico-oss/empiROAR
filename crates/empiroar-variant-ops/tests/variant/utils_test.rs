use croaring::Bitmap;
use std::collections::HashMap;
use std::error::Error;

use empiroar_identity::sample_utils::SampleIndex;
use empiroar_identity::variant_utils::{
    SampleSet, VariantFilter, VariantFilterCriteria, VariantType,
};

#[test]
fn test_variant_filtering() -> Result<(), Box<dyn Error>> {
    // Test 1: Filter by variant IDs
    let variant_id_filter = VariantFilter::from_variant_ids(vec![
        "chr1:1000:A:G".to_string(),
        "chr2:1500:T:C".to_string(),
    ]);

    // Test direct filtering logic using matches_variant
    assert!(
        variant_id_filter.matches_variant("chr1:1000:A:G"),
        "Should match variant chr1:1000:A:G"
    );
    assert!(
        variant_id_filter.matches_variant("chr2:1500:T:C"),
        "Should match variant chr2:1500:T:C"
    );
    assert!(
        !variant_id_filter.matches_variant("chr1:2000:C:T"),
        "Should not match variant chr1:2000:C:T"
    );
    assert!(
        !variant_id_filter.matches_variant("chr3:3000:G:A"),
        "Should not match variant chr3:3000:G:A"
    );

    // Test 2: Filter by position range
    let position_filter = VariantFilter::from_position_range("chr1".to_string(), 1500, 2500);

    // Test position range filtering logic
    assert!(
        position_filter.matches_variant("chr1:2000:C:T"),
        "Should match variant chr1:2000:C:T within range"
    );
    assert!(
        !position_filter.matches_variant("chr1:1000:A:G"),
        "Should not match variant chr1:1000:A:G outside range"
    );
    assert!(
        !position_filter.matches_variant("chr2:1500:T:C"),
        "Should not match variant chr2:1500:T:C on different chromosome"
    );

    // Test 3: Test variant_id parsing
    if let Some((chrom, pos, ref_allele, alt_allele)) =
        VariantFilter::parse_variant_id("chr21:35051694:C:T")
    {
        assert_eq!(chrom, "chr21", "Chromosome should be extracted correctly");
        assert_eq!(pos, 35051694, "Position should be extracted correctly");
        assert_eq!(
            ref_allele, "C",
            "Reference allele should be extracted correctly"
        );
        assert_eq!(
            alt_allele, "T",
            "Alternate allele should be extracted correctly"
        );
    } else {
        panic!("Failed to parse valid variant ID");
    }

    assert!(
        VariantFilter::parse_variant_id("invalid_format").is_none(),
        "Should return None for invalid format"
    );

    Ok(())
}

#[test]
fn test_variant_filter_criteria() -> Result<(), Box<dyn Error>> {
    // Test comprehensive filtering criteria
    let criteria = VariantFilterCriteria::new()
        .with_chromosomes(vec!["chr1".to_string(), "chr2".to_string()])
        .with_variant_types(vec![VariantType::Snv])
        .with_biallelic_only(true);

    let complex_filter = VariantFilter::from_criteria(criteria);

    // Should match SNVs on chr1 or chr2
    assert!(
        complex_filter.matches_variant("chr1:1000:A:G"),
        "Should match SNV on chr1"
    );
    assert!(
        complex_filter.matches_variant("chr2:1500:T:C"),
        "Should match SNV on chr2"
    );

    // Should not match variants on chr3
    assert!(
        !complex_filter.matches_variant("chr3:1000:G:C"),
        "Should not match variant on chr3"
    );

    // Should not match indels (insertions/deletions)
    assert!(
        !complex_filter.matches_variant("chr1:1000:A:AT"),
        "Should not match insertion"
    );
    assert!(
        !complex_filter.matches_variant("chr1:1000:AT:A"),
        "Should not match deletion"
    );

    Ok(())
}

#[test]
fn test_variant_type_classification() {
    // Test SNV
    assert_eq!(
        VariantFilterCriteria::classify_variant_type("A", "G"),
        VariantType::Snv
    );

    // Test insertion
    assert_eq!(
        VariantFilterCriteria::classify_variant_type("A", "AT"),
        VariantType::Insertion
    );

    // Test deletion
    assert_eq!(
        VariantFilterCriteria::classify_variant_type("AT", "A"),
        VariantType::Deletion
    );

    // Test MNV
    assert_eq!(
        VariantFilterCriteria::classify_variant_type("AT", "GC"),
        VariantType::Mnv
    );

    // Test complex (different length insertion/deletion)
    assert_eq!(
        VariantFilterCriteria::classify_variant_type("ABC", "DEFG"),
        VariantType::Complex
    );
}

#[test]
fn test_convenience_filters() {
    // Test SNVs only filter
    let snv_filter = VariantFilter::snvs_only();
    assert!(
        snv_filter.matches_variant("chr1:1000:A:G"),
        "Should match SNV"
    );
    assert!(
        !snv_filter.matches_variant("chr1:1000:A:AT"),
        "Should not match insertion"
    );

    // Test chromosome filter
    let chr1_filter = VariantFilter::chromosome("chr1".to_string());
    assert!(
        chr1_filter.matches_variant("chr1:1000:A:G"),
        "Should match chr1 variant"
    );
    assert!(
        !chr1_filter.matches_variant("chr2:1000:A:G"),
        "Should not match chr2 variant"
    );

    // Test biallelic only filter
    let biallelic_filter = VariantFilter::biallelic_only();
    assert!(
        biallelic_filter.matches_variant("chr1:1000:A:G"),
        "Should match biallelic variant"
    );
    // Note: To properly test multiallelic variants, we'd need variant IDs with comma-separated alleles

    // Test indels only filter
    let indel_filter = VariantFilter::indels_only();
    assert!(
        indel_filter.matches_variant("chr1:1000:A:AT"),
        "Should match insertion"
    );
    assert!(
        indel_filter.matches_variant("chr1:1000:AT:A"),
        "Should match deletion"
    );
    assert!(
        !indel_filter.matches_variant("chr1:1000:A:G"),
        "Should not match SNV"
    );
}

// SampleSet unit tests

#[test]
fn test_sample_set_new() {
    // Test creating a SampleSet from a bitmap
    let mut bitmap = Bitmap::new();
    bitmap.add(1);
    bitmap.add(3);
    bitmap.add(5);

    let sample_set = SampleSet::new(bitmap, "test_set".to_string());

    assert_eq!(sample_set.sample_set_id, "test_set");
    assert_eq!(sample_set.sample_count(), 3);
    assert!(sample_set.contains(1));
    assert!(sample_set.contains(3));
    assert!(sample_set.contains(5));
    assert!(!sample_set.contains(0));
    assert!(!sample_set.contains(2));
    assert!(!sample_set.contains(4));
}

#[test]
fn test_sample_set_from_indices() {
    // Test creating a SampleSet from indices
    let indices = vec![0, 2, 4, 6, 8];
    let sample_set = SampleSet::from_indices(&indices, "even_indices".to_string());

    assert_eq!(sample_set.sample_set_id, "even_indices");
    assert_eq!(sample_set.sample_count(), 5);

    // Check all even indices are included
    for &idx in &indices {
        assert!(sample_set.contains(idx), "Should contain index {}", idx);
    }

    // Check odd indices are not included
    for idx in [1, 3, 5, 7, 9] {
        assert!(
            !sample_set.contains(idx),
            "Should not contain index {}",
            idx
        );
    }
}

#[test]
fn test_sample_set_from_indices_empty() {
    // Test creating an empty SampleSet
    let indices: Vec<u32> = vec![];
    let sample_set = SampleSet::from_indices(&indices, "empty_set".to_string());

    assert_eq!(sample_set.sample_set_id, "empty_set");
    assert_eq!(sample_set.sample_count(), 0);
    assert!(!sample_set.contains(0));
    assert!(!sample_set.contains(1));
}

#[test]
fn test_sample_set_from_indices_duplicates() {
    // Test creating a SampleSet with duplicate indices
    let indices = vec![1, 3, 1, 5, 3, 7];
    let sample_set = SampleSet::from_indices(&indices, "duplicates".to_string());

    assert_eq!(sample_set.sample_set_id, "duplicates");
    assert_eq!(sample_set.sample_count(), 4); // Should deduplicate
    assert!(sample_set.contains(1));
    assert!(sample_set.contains(3));
    assert!(sample_set.contains(5));
    assert!(sample_set.contains(7));
}

#[test]
fn test_sample_set_all_samples() {
    // Test creating a SampleSet with all samples
    let sample_count = 10;
    let sample_set = SampleSet::all_samples(sample_count, "all_samples".to_string());

    assert_eq!(sample_set.sample_set_id, "all_samples");
    assert_eq!(sample_set.sample_count(), sample_count);

    // Check all indices from 0 to sample_count-1 are included
    for i in 0..sample_count {
        assert!(sample_set.contains(i), "Should contain index {}", i);
    }

    // Check index at sample_count is not included
    assert!(!sample_set.contains(sample_count));
    assert!(!sample_set.contains(sample_count + 1));
}

#[test]
fn test_sample_set_all_samples_zero() {
    // Test creating a SampleSet with zero samples
    let sample_set = SampleSet::all_samples(0, "zero_samples".to_string());

    assert_eq!(sample_set.sample_set_id, "zero_samples");
    assert_eq!(sample_set.sample_count(), 0);
    assert!(!sample_set.contains(0));
    assert!(!sample_set.contains(1));
}

#[test]
fn test_sample_set_sample_count() {
    // Test sample_count method with various sizes
    let test_cases = vec![
        (vec![], 0),
        (vec![0], 1),
        (vec![1, 3, 5], 3),
        (vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 10),
    ];

    for (indices, expected_count) in test_cases {
        let sample_set = SampleSet::from_indices(&indices, "test".to_string());
        assert_eq!(
            sample_set.sample_count(),
            expected_count,
            "Wrong count for indices: {:?}",
            indices
        );
    }
}

#[test]
fn test_sample_set_contains() {
    // Test contains method thoroughly
    let indices = vec![0, 5, 10, 15, 20, 100, 1000];
    let sample_set = SampleSet::from_indices(&indices, "sparse_set".to_string());

    // Check all included indices
    for &idx in &indices {
        assert!(sample_set.contains(idx), "Should contain index {}", idx);
    }

    // Check some non-included indices
    let non_included = vec![1, 2, 3, 4, 6, 7, 8, 9, 11, 50, 99, 101, 500, 999, 1001];
    for idx in non_included {
        assert!(
            !sample_set.contains(idx),
            "Should not contain index {}",
            idx
        );
    }
}

#[test]
fn test_sample_set_from_sample_ids() -> Result<(), Box<dyn Error>> {
    // Test creating SampleSet from sample IDs
    let master_sample_ids = vec![
        "sample_001".to_string(),
        "sample_002".to_string(),
        "sample_003".to_string(),
        "sample_004".to_string(),
        "sample_005".to_string(),
    ];

    let target_sample_ids = vec![
        "sample_001".to_string(),
        "sample_003".to_string(),
        "sample_005".to_string(),
    ];

    let sample_set = SampleSet::from_sample_ids(
        &target_sample_ids,
        &SampleIndex::from_borrowed(&master_sample_ids),
        "selected_samples".to_string(),
    )?;

    assert_eq!(sample_set.sample_set_id, "selected_samples");
    assert_eq!(sample_set.sample_count(), 3);

    // Check correct indices are included (0, 2, 4)
    assert!(sample_set.contains(0)); // sample_001
    assert!(!sample_set.contains(1)); // sample_002 not selected
    assert!(sample_set.contains(2)); // sample_003
    assert!(!sample_set.contains(3)); // sample_004 not selected
    assert!(sample_set.contains(4)); // sample_005

    Ok(())
}

#[test]
fn test_sample_set_from_sample_ids_empty_master() -> Result<(), Box<dyn Error>> {
    // Test with empty master sample list
    let master_sample_ids: Vec<String> = vec![];
    let target_sample_ids = vec!["sample_001".to_string()];

    let sample_set = SampleSet::from_sample_ids(
        &target_sample_ids,
        &SampleIndex::from_borrowed(&master_sample_ids),
        "empty_master".to_string(),
    )?;

    assert_eq!(sample_set.sample_count(), 0);
    Ok(())
}

#[test]
fn test_sample_set_from_sample_ids_empty_target() -> Result<(), Box<dyn Error>> {
    // Test with empty target sample list
    let master_sample_ids = vec!["sample_001".to_string(), "sample_002".to_string()];
    let target_sample_ids: Vec<String> = vec![];

    let sample_set = SampleSet::from_sample_ids(
        &target_sample_ids,
        &SampleIndex::from_borrowed(&master_sample_ids),
        "empty_target".to_string(),
    )?;

    assert_eq!(sample_set.sample_count(), 0);
    Ok(())
}

#[test]
fn test_sample_set_from_sample_ids_missing_samples() -> Result<(), Box<dyn Error>> {
    // Test with some missing sample IDs
    let master_sample_ids = vec![
        "sample_001".to_string(),
        "sample_002".to_string(),
        "sample_003".to_string(),
    ];

    let target_sample_ids = vec![
        "sample_001".to_string(),
        "missing_sample".to_string(), // This one doesn't exist
        "sample_003".to_string(),
        "another_missing".to_string(), // This one doesn't exist either
    ];

    let sample_set = SampleSet::from_sample_ids(
        &target_sample_ids,
        &SampleIndex::from_borrowed(&master_sample_ids),
        "with_missing".to_string(),
    )?;

    // Should only include the found samples
    assert_eq!(sample_set.sample_count(), 2);
    assert!(sample_set.contains(0)); // sample_001
    assert!(!sample_set.contains(1)); // sample_002 not requested
    assert!(sample_set.contains(2)); // sample_003

    Ok(())
}

#[test]
fn test_sample_set_from_sample_ids_duplicates() -> Result<(), Box<dyn Error>> {
    // Test with duplicate sample IDs in target list
    let master_sample_ids = vec![
        "sample_001".to_string(),
        "sample_002".to_string(),
        "sample_003".to_string(),
    ];

    let target_sample_ids = vec![
        "sample_001".to_string(),
        "sample_002".to_string(),
        "sample_001".to_string(), // Duplicate
        "sample_003".to_string(),
        "sample_002".to_string(), // Another duplicate
    ];

    let sample_set = SampleSet::from_sample_ids(
        &target_sample_ids,
        &SampleIndex::from_borrowed(&master_sample_ids),
        "with_duplicates".to_string(),
    )?;

    // Should deduplicate and include all three samples
    assert_eq!(sample_set.sample_count(), 3);
    assert!(sample_set.contains(0));
    assert!(sample_set.contains(1));
    assert!(sample_set.contains(2));

    Ok(())
}

#[test]
fn test_sample_set_create_multiple_sets() -> Result<(), Box<dyn Error>> {
    // Test creating multiple sample sets
    let master_sample_ids = vec![
        "sample_001".to_string(),
        "sample_002".to_string(),
        "sample_003".to_string(),
        "sample_004".to_string(),
        "sample_005".to_string(),
        "sample_006".to_string(),
    ];

    let mut sample_set_definitions = HashMap::new();
    sample_set_definitions.insert(
        "group_a".to_string(),
        vec![
            "sample_001".to_string(),
            "sample_002".to_string(),
            "sample_003".to_string(),
        ],
    );
    sample_set_definitions.insert(
        "group_b".to_string(),
        vec!["sample_004".to_string(), "sample_005".to_string()],
    );
    sample_set_definitions.insert("group_c".to_string(), vec!["sample_006".to_string()]);

    let sample_sets = SampleSet::create_multiple_sets(
        &sample_set_definitions,
        &SampleIndex::from_borrowed(&master_sample_ids),
    )?;

    assert_eq!(sample_sets.len(), 3);

    // Find each group by ID and verify
    let group_a = sample_sets
        .iter()
        .find(|s| s.sample_set_id == "group_a")
        .unwrap();
    assert_eq!(group_a.sample_count(), 3);
    assert!(group_a.contains(0)); // sample_001
    assert!(group_a.contains(1)); // sample_002
    assert!(group_a.contains(2)); // sample_003

    let group_b = sample_sets
        .iter()
        .find(|s| s.sample_set_id == "group_b")
        .unwrap();
    assert_eq!(group_b.sample_count(), 2);
    assert!(group_b.contains(3)); // sample_004
    assert!(group_b.contains(4)); // sample_005

    let group_c = sample_sets
        .iter()
        .find(|s| s.sample_set_id == "group_c")
        .unwrap();
    assert_eq!(group_c.sample_count(), 1);
    assert!(group_c.contains(5)); // sample_006

    Ok(())
}

#[test]
fn test_sample_set_create_multiple_sets_empty() -> Result<(), Box<dyn Error>> {
    // Test creating multiple sets with empty definitions
    let master_sample_ids = vec!["sample_001".to_string()];
    let sample_set_definitions = HashMap::new();

    let sample_sets = SampleSet::create_multiple_sets(
        &sample_set_definitions,
        &SampleIndex::from_borrowed(&master_sample_ids),
    )?;

    assert_eq!(sample_sets.len(), 0);
    Ok(())
}

#[test]
fn test_sample_set_create_multiple_sets_with_missing() -> Result<(), Box<dyn Error>> {
    // Test creating multiple sets with some missing sample IDs
    let master_sample_ids = vec!["sample_001".to_string(), "sample_002".to_string()];

    let mut sample_set_definitions = HashMap::new();
    sample_set_definitions.insert(
        "valid_group".to_string(),
        vec!["sample_001".to_string(), "sample_002".to_string()],
    );
    sample_set_definitions.insert(
        "mixed_group".to_string(),
        vec!["sample_001".to_string(), "missing_sample".to_string()],
    );
    sample_set_definitions.insert(
        "missing_group".to_string(),
        vec![
            "missing_sample_1".to_string(),
            "missing_sample_2".to_string(),
        ],
    );

    let sample_sets = SampleSet::create_multiple_sets(
        &sample_set_definitions,
        &SampleIndex::from_borrowed(&master_sample_ids),
    )?;

    assert_eq!(sample_sets.len(), 3);

    let valid_group = sample_sets
        .iter()
        .find(|s| s.sample_set_id == "valid_group")
        .unwrap();
    assert_eq!(valid_group.sample_count(), 2);

    let mixed_group = sample_sets
        .iter()
        .find(|s| s.sample_set_id == "mixed_group")
        .unwrap();
    assert_eq!(mixed_group.sample_count(), 1); // Only found sample_001

    let missing_group = sample_sets
        .iter()
        .find(|s| s.sample_set_id == "missing_group")
        .unwrap();
    assert_eq!(missing_group.sample_count(), 0); // No samples found

    Ok(())
}

#[test]
fn test_sample_set_clone() {
    // Test that SampleSet can be cloned
    let indices = vec![1, 3, 5];
    let original = SampleSet::from_indices(&indices, "original".to_string());
    let cloned = original.clone();

    assert_eq!(original.sample_set_id, cloned.sample_set_id);
    assert_eq!(original.sample_count(), cloned.sample_count());

    for &idx in &indices {
        assert_eq!(original.contains(idx), cloned.contains(idx));
    }
}

#[test]
fn test_sample_set_debug() {
    // Test that SampleSet implements Debug
    let sample_set = SampleSet::from_indices(&[1, 2, 3], "debug_test".to_string());
    let debug_string = format!("{:?}", sample_set);

    // Should contain the struct name and fields
    assert!(debug_string.contains("SampleSet"));
    assert!(debug_string.contains("debug_test"));
}

#[test]
fn test_sample_set_create_index_mapping() {
    // Test the create_index_mapping helper method
    let source_samples = vec![
        "sample_C".to_string(),
        "sample_A".to_string(),
        "sample_D".to_string(),
        "sample_B".to_string(),
    ];

    let target_samples = vec![
        "sample_A".to_string(),
        "sample_B".to_string(),
        "sample_C".to_string(),
        "sample_D".to_string(),
    ];

    let mapping = SampleSet::create_index_mapping(&source_samples, &target_samples);

    // Check that mapping is correct
    assert_eq!(mapping.get(&0), Some(&2)); // sample_C: source[0] -> target[2]
    assert_eq!(mapping.get(&1), Some(&0)); // sample_A: source[1] -> target[0]
    assert_eq!(mapping.get(&2), Some(&3)); // sample_D: source[2] -> target[3]
    assert_eq!(mapping.get(&3), Some(&1)); // sample_B: source[3] -> target[1]

    // Check that all source indices are mapped
    assert_eq!(mapping.len(), 4);
}

#[test]
fn test_sample_set_create_index_mapping_partial() {
    // Test with partial overlap between source and target
    let source_samples = vec![
        "sample_A".to_string(),
        "sample_X".to_string(), // Not in target
        "sample_C".to_string(),
        "sample_Y".to_string(), // Not in target
    ];

    let target_samples = vec![
        "sample_A".to_string(),
        "sample_B".to_string(), // Not in source
        "sample_C".to_string(),
    ];

    let mapping = SampleSet::create_index_mapping(&source_samples, &target_samples);

    // Only samples A and C should be mapped
    assert_eq!(mapping.get(&0), Some(&0)); // sample_A: source[0] -> target[0]
    assert_eq!(mapping.get(&2), Some(&2)); // sample_C: source[2] -> target[2]

    // sample_X and sample_Y should not be mapped
    assert_eq!(mapping.get(&1), None);
    assert_eq!(mapping.get(&3), None);

    assert_eq!(mapping.len(), 2);
}

#[test]
fn test_sample_set_intersection_from_ids() -> Result<(), Box<dyn Error>> {
    // Test intersection_from_ids method
    let source_samples = vec![
        "sample_A".to_string(),
        "sample_B".to_string(),
        "sample_C".to_string(),
        "sample_X".to_string(), // Not in master
    ];

    let master_samples = vec![
        "sample_A".to_string(),
        "sample_B".to_string(),
        "sample_C".to_string(),
        "sample_D".to_string(),
    ];

    let intersection = SampleSet::intersection_from_ids(
        &source_samples,
        &SampleIndex::from_borrowed(&master_samples),
        "intersection_test".to_string(),
    )?;

    // Should contain samples A, B, C (indices 0, 1, 2)
    assert_eq!(intersection.sample_count(), 3);
    assert_eq!(intersection.sample_set_id, "intersection_test");
    assert!(intersection.contains(0)); // sample_A
    assert!(intersection.contains(1)); // sample_B
    assert!(intersection.contains(2)); // sample_C
    assert!(!intersection.contains(3)); // sample_D not in source

    Ok(())
}

#[test]
fn test_sample_set_intersection_from_ids_empty() -> Result<(), Box<dyn Error>> {
    // Test intersection with no overlap
    let source_samples = vec!["sample_X".to_string(), "sample_Y".to_string()];

    let master_samples = vec!["sample_A".to_string(), "sample_B".to_string()];

    let intersection = SampleSet::intersection_from_ids(
        &source_samples,
        &SampleIndex::from_borrowed(&master_samples),
        "empty_intersection".to_string(),
    )?;

    // Should be empty
    assert_eq!(intersection.sample_count(), 0);
    assert!(!intersection.contains(0));
    assert!(!intersection.contains(1));

    Ok(())
}

#[test]
fn test_sample_set_get_sample_ids() {
    // Test get_sample_ids method
    let master_samples = vec![
        "sample_A".to_string(),
        "sample_B".to_string(),
        "sample_C".to_string(),
        "sample_D".to_string(),
    ];

    let sample_set = SampleSet::from_indices(&[0, 2, 3], "test_get_ids".to_string());
    let extracted_ids = sample_set.get_sample_ids(&master_samples);

    assert_eq!(extracted_ids.len(), 3);
    assert_eq!(extracted_ids[0], "sample_A");
    assert_eq!(extracted_ids[1], "sample_C");
    assert_eq!(extracted_ids[2], "sample_D");
}

#[test]
fn test_sample_set_get_sample_ids_empty() {
    // Test get_sample_ids with empty SampleSet
    let master_samples = vec!["sample_A".to_string(), "sample_B".to_string()];

    let sample_set = SampleSet::from_indices(&[], "empty_test".to_string());
    let extracted_ids = sample_set.get_sample_ids(&master_samples);

    assert_eq!(extracted_ids.len(), 0);
}

#[test]
fn test_sample_set_get_sample_ids_out_of_bounds() {
    // Test get_sample_ids when indices are out of bounds (should be filtered out)
    let master_samples = vec!["sample_A".to_string(), "sample_B".to_string()];

    // Create SampleSet with out-of-bounds indices using raw bitmap
    let mut bitmap = Bitmap::new();
    bitmap.add(0); // Valid
    bitmap.add(1); // Valid
    bitmap.add(5); // Out of bounds

    let sample_set = SampleSet::new(bitmap, "out_of_bounds_test".to_string());
    let extracted_ids = sample_set.get_sample_ids(&master_samples);

    // Should only return valid samples
    assert_eq!(extracted_ids.len(), 2);
    assert_eq!(extracted_ids[0], "sample_A");
    assert_eq!(extracted_ids[1], "sample_B");
}
