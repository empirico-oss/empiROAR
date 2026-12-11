use croaring::Bitmap;
use polars::prelude::*;
use std::collections::HashMap;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::phenotype::PhenotypeBitmap;
use empiroar_identity::sample_utils::{
    extract_sample_ids, SampleFilterBuilder, SampleIndex, SampleSet,
};

/// Helper function to create test master sample IDs
fn create_test_master_samples() -> Vec<String> {
    (0..10).map(|i| format!("sample_{:03}", i)).collect()
}

/// Helper function to create test genotype with specific missing patterns
fn create_test_genotype(variant_id: &str, missing_indices: &[u32]) -> ETXRoaringGenotype {
    let mut genotype = ETXRoaringGenotype::new(variant_id.to_string());

    // Add some heterozygotes (indices 1, 3, 5)
    genotype.hets.add(1);
    genotype.hets.add(3);
    genotype.hets.add(5);

    // Add some alternate homozygotes (indices 2, 4, 6)
    genotype.encoded_homs.add(2);
    genotype.encoded_homs.add(4);
    genotype.encoded_homs.add(6);

    // Add missing samples
    for &idx in missing_indices {
        genotype.missings.add(idx);
    }

    genotype
}

/// Helper function to create test phenotype with specific missing patterns
fn create_test_phenotype(missing_indices: &[u32], case_indices: &[u32]) -> PhenotypeBitmap {
    let mut phenotype = PhenotypeBitmap {
        id: "test_phenotype".to_string(),
        cases: Bitmap::new(),
        missing: Bitmap::new(),
    };

    // Add cases
    for &idx in case_indices {
        phenotype.cases.add(idx);
    }

    // Add missing samples
    for &idx in missing_indices {
        phenotype.missing.add(idx);
    }

    phenotype
}

#[cfg(test)]
mod extract_sample_ids_tests {
    use super::*;

    #[test]
    fn string_column() {
        let col = Column::new("id".into(), &["100", "200", "300"]);
        let ids = extract_sample_ids(&col).unwrap();
        assert_eq!(ids, vec!["100", "200", "300"]);
    }

    #[test]
    fn int32_column() {
        let col = Column::new("id".into(), &[1i32, 2, 3]);
        let ids = extract_sample_ids(&col).unwrap();
        assert_eq!(ids, vec!["1", "2", "3"]);
    }

    #[test]
    fn int64_column() {
        let col = Column::new("id".into(), &[100_000i64, 200_000, 300_000]);
        let ids = extract_sample_ids(&col).unwrap();
        assert_eq!(ids, vec!["100000", "200000", "300000"]);
    }

    #[test]
    fn uint32_column() {
        let col = Column::new("id".into(), &[10u32, 20, 30]);
        let ids = extract_sample_ids(&col).unwrap();
        assert_eq!(ids, vec!["10", "20", "30"]);
    }

    #[test]
    fn nulls_become_empty_strings() {
        let series = Series::new("id".into(), &[Some("A"), None, Some("C")]);
        let col = series.into_column();
        let ids = extract_sample_ids(&col).unwrap();
        assert_eq!(ids, vec!["A", "", "C"]);
    }

    #[test]
    fn empty_column() {
        let col: Column = Column::new("id".into(), Vec::<String>::new());
        let ids = extract_sample_ids(&col).unwrap();
        assert!(ids.is_empty());
    }
}

#[cfg(test)]
mod sample_set_tests {
    use super::*;

    #[test]
    fn test_sample_set_creation_from_indices() {
        let sample_set = SampleSet::from_indices(&[0, 2, 4, 6], "test_set".to_string());

        assert_eq!(sample_set.sample_count(), 4);
        assert_eq!(sample_set.sample_set_id, "test_set");
        assert!(sample_set.contains(0));
        assert!(sample_set.contains(2));
        assert!(sample_set.contains(4));
        assert!(sample_set.contains(6));
        assert!(!sample_set.contains(1));
        assert!(!sample_set.contains(3));
    }

    #[test]
    fn test_sample_set_all_samples() {
        let sample_set = SampleSet::all_samples(5, "all_samples".to_string());

        assert_eq!(sample_set.sample_count(), 5);
        for i in 0..5 {
            assert!(sample_set.contains(i));
        }
        assert!(!sample_set.contains(5));
    }

    #[test]
    fn test_sample_set_from_sample_ids() {
        let master_samples = create_test_master_samples();
        let target_ids = vec![
            "sample_000".to_string(),
            "sample_002".to_string(),
            "sample_005".to_string(),
        ];

        let sample_set = SampleSet::from_sample_ids(
            &target_ids,
            &SampleIndex::from_borrowed(&master_samples),
            "id_set".to_string(),
        )
        .unwrap();

        assert_eq!(sample_set.sample_count(), 3);
        assert!(sample_set.contains(0)); // sample_000 -> index 0
        assert!(sample_set.contains(2)); // sample_002 -> index 2
        assert!(sample_set.contains(5)); // sample_005 -> index 5
        assert!(!sample_set.contains(1));
    }

    #[test]
    fn test_sample_set_from_sample_ids_with_missing() {
        let master_samples = create_test_master_samples();
        let target_ids = vec![
            "sample_000".to_string(),
            "sample_999".to_string(), // This one doesn't exist
            "sample_002".to_string(),
        ];

        let sample_set = SampleSet::from_sample_ids(
            &target_ids,
            &SampleIndex::from_borrowed(&master_samples),
            "missing_set".to_string(),
        )
        .unwrap();

        // Should only include the 2 found samples
        assert_eq!(sample_set.sample_count(), 2);
        assert!(sample_set.contains(0));
        assert!(sample_set.contains(2));
        assert!(!sample_set.contains(999));
    }

    #[test]
    fn test_sample_set_create_multiple_sets() {
        let master_samples = create_test_master_samples();
        let mut set_definitions = HashMap::new();

        set_definitions.insert(
            "ancestry_1".to_string(),
            vec![
                "sample_000".to_string(),
                "sample_001".to_string(),
                "sample_002".to_string(),
            ],
        );
        set_definitions.insert(
            "ancestry_2".to_string(),
            vec![
                "sample_007".to_string(),
                "sample_008".to_string(),
                "sample_009".to_string(),
            ],
        );

        let sample_sets = SampleSet::create_multiple_sets(
            &set_definitions,
            &SampleIndex::from_borrowed(&master_samples),
        )
        .unwrap();

        assert_eq!(sample_sets.len(), 2);

        let ancestry_1 = sample_sets
            .iter()
            .find(|s| s.sample_set_id == "ancestry_1")
            .unwrap();
        let ancestry_2 = sample_sets
            .iter()
            .find(|s| s.sample_set_id == "ancestry_2")
            .unwrap();

        assert_eq!(ancestry_1.sample_count(), 3);
        assert_eq!(ancestry_2.sample_count(), 3);
        assert!(ancestry_1.contains(0));
        assert!(ancestry_2.contains(7));
    }

    #[test]
    fn test_sample_set_intersection_from_ids() {
        let master_samples = create_test_master_samples();
        let source_samples = vec![
            "sample_001".to_string(),
            "sample_003".to_string(),
            "sample_005".to_string(),
            "sample_999".to_string(), // Not in master
        ];

        let intersection = SampleSet::intersection_from_ids(
            &source_samples,
            &SampleIndex::from_borrowed(&master_samples),
            "intersection".to_string(),
        )
        .unwrap();

        assert_eq!(intersection.sample_count(), 3); // Only 3 found in master
        assert!(intersection.contains(1)); // sample_001
        assert!(intersection.contains(3)); // sample_003
        assert!(intersection.contains(5)); // sample_005
    }

    #[test]
    fn test_sample_set_get_sample_ids() {
        let master_samples = create_test_master_samples();
        let sample_set = SampleSet::from_indices(&[1, 3, 7], "subset".to_string());

        let sample_ids = sample_set.get_sample_ids(&master_samples);

        assert_eq!(sample_ids, vec!["sample_001", "sample_003", "sample_007"]);
    }

    #[test]
    fn test_sample_set_create_index_mapping() {
        let source_samples = vec!["B".to_string(), "A".to_string(), "C".to_string()];
        let target_samples = vec![
            "A".to_string(),
            "B".to_string(),
            "C".to_string(),
            "D".to_string(),
        ];

        let mapping = SampleSet::create_index_mapping(&source_samples, &target_samples);

        assert_eq!(mapping.len(), 3);
        assert_eq!(mapping[&0], 1); // "B" at source[0] -> target[1]
        assert_eq!(mapping[&1], 0); // "A" at source[1] -> target[0]
        assert_eq!(mapping[&2], 2); // "C" at source[2] -> target[2]
        assert!(!mapping.contains_key(&3)); // "D" not in source
    }
}

#[cfg(test)]
mod sample_filter_builder_tests {
    use super::*;

    #[test]
    fn test_sample_filter_builder_basic() {
        let master_bitmap = {
            let mut bitmap = Bitmap::new();
            for i in 0..10 {
                bitmap.add(i);
            }
            bitmap
        };

        let builder = SampleFilterBuilder::new(master_bitmap);
        assert_eq!(builder.count_valid_samples(), 10);
    }

    #[test]
    fn test_sample_filter_builder_from_sample_count() {
        let builder = SampleFilterBuilder::from_sample_count(5);
        assert_eq!(builder.count_valid_samples(), 5);
    }

    #[test]
    fn test_sample_filter_builder_with_ancestry_filter() {
        let master_bitmap = {
            let mut bitmap = Bitmap::new();
            for i in 0..10 {
                bitmap.add(i);
            }
            bitmap
        };

        let ancestry_set = SampleSet::from_indices(&[2, 4, 6, 8], "ancestry".to_string());

        let builder = SampleFilterBuilder::new(master_bitmap).with_ancestry_filter(&ancestry_set);

        assert_eq!(builder.count_valid_samples(), 4);
    }

    #[test]
    fn test_sample_filter_builder_with_loco_filter() {
        let master_bitmap = {
            let mut bitmap = Bitmap::new();
            for i in 0..10 {
                bitmap.add(i);
            }
            bitmap
        };

        let loco_bitmap = {
            let mut bitmap = Bitmap::new();
            for i in 0..8 {
                // Only first 8 samples have LOCO data
                bitmap.add(i);
            }
            bitmap
        };

        let builder = SampleFilterBuilder::new(master_bitmap).with_loco_filter(loco_bitmap);

        assert_eq!(builder.count_valid_samples(), 8);
    }

    #[test]
    fn test_sample_filter_builder_multiple_filters() {
        let master_bitmap = {
            let mut bitmap = Bitmap::new();
            for i in 0..10 {
                bitmap.add(i);
            }
            bitmap
        };

        let ancestry_set = SampleSet::from_indices(&[1, 2, 3, 4, 5, 6], "ancestry".to_string());

        let loco_bitmap = {
            let mut bitmap = Bitmap::new();
            for i in 0..8 {
                bitmap.add(i);
            }
            bitmap
        };

        let builder = SampleFilterBuilder::new(master_bitmap)
            .with_ancestry_filter(&ancestry_set)
            .with_loco_filter(loco_bitmap);

        // Intersection of ancestry [1,2,3,4,5,6] and LOCO [0,1,2,3,4,5,6,7] = [1,2,3,4,5,6]
        assert_eq!(builder.count_valid_samples(), 6);
    }

    #[test]
    fn test_sample_filter_builder_apply_to_variant() {
        let master_bitmap = {
            let mut bitmap = Bitmap::new();
            for i in 0..10 {
                bitmap.add(i);
            }
            bitmap
        };

        let ancestry_set = SampleSet::from_indices(&[0, 1, 2, 3, 4, 5], "ancestry".to_string());

        let builder = SampleFilterBuilder::new(master_bitmap).with_ancestry_filter(&ancestry_set);

        // Create genotype with missing data at indices 2 and 4
        let genotype = create_test_genotype("test_var", &[2, 4]);

        // Create phenotype with missing data at index 1 and cases at 0, 3
        let phenotype = create_test_phenotype(&[1], &[0, 3]);

        let valid_samples = builder.apply_to_variant(&genotype, &phenotype);

        // Should have: master[0-9] ∩ ancestry[0-5] - genotype_missing[2,4] - phenotype_missing[1]
        // = [0,1,2,3,4,5] - [2,4] - [1] = [0,3,5]
        let expected_valid = vec![0u32, 3u32, 5u32];
        let actual_valid: Vec<u32> = valid_samples.iter().collect();

        assert_eq!(actual_valid, expected_valid);
    }

    #[test]
    fn test_sample_filter_builder_apply_to_genotype_only() {
        let master_bitmap = {
            let mut bitmap = Bitmap::new();
            for i in 0..10 {
                bitmap.add(i);
            }
            bitmap
        };

        let ancestry_set = SampleSet::from_indices(&[0, 1, 2, 3, 4], "ancestry".to_string());

        let builder = SampleFilterBuilder::new(master_bitmap).with_ancestry_filter(&ancestry_set);

        // Create genotype with missing data at indices 2 and 4
        let genotype = create_test_genotype("test_var", &[2, 4]);

        let valid_samples = builder.apply_to_genotype(&genotype);

        // Should have: master[0-9] ∩ ancestry[0-4] - genotype_missing[2,4] = [0,1,3]
        let expected_valid = vec![0u32, 1u32, 3u32];
        let actual_valid: Vec<u32> = valid_samples.iter().collect();

        assert_eq!(actual_valid, expected_valid);
    }
}

#[cfg(test)]
mod integration_tests {
    use super::*;

    /// Test realistic multi-ancestry scenario
    #[test]
    fn test_multi_ancestry_scenario() {
        let master_samples = create_test_master_samples(); // 10 samples: sample_000 to sample_009

        // Create two ancestry groups
        let ancestry_1_ids = ["sample_000", "sample_001", "sample_002", "sample_003"];
        let ancestry_2_ids = ["sample_005", "sample_006", "sample_007", "sample_008"];

        let ancestry_1 = SampleSet::from_sample_ids(
            &ancestry_1_ids
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>(),
            &SampleIndex::from_borrowed(&master_samples),
            "EUR".to_string(),
        )
        .unwrap();

        let ancestry_2 = SampleSet::from_sample_ids(
            &ancestry_2_ids
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>(),
            &SampleIndex::from_borrowed(&master_samples),
            "AFR".to_string(),
        )
        .unwrap();

        // Create LOCO filter (samples 0-7 have LOCO data)
        let loco_bitmap = {
            let mut bitmap = Bitmap::new();
            for i in 0..8 {
                bitmap.add(i);
            }
            bitmap
        };

        // Create master filter
        let master_bitmap = {
            let mut bitmap = Bitmap::new();
            for i in 0..10 {
                bitmap.add(i);
            }
            bitmap
        };

        // Test ancestry 1 filter
        let ancestry_1_filter = SampleFilterBuilder::new(master_bitmap.clone())
            .with_ancestry_filter(&ancestry_1)
            .with_loco_filter(loco_bitmap.clone());

        // Test ancestry 2 filter
        let ancestry_2_filter = SampleFilterBuilder::new(master_bitmap)
            .with_ancestry_filter(&ancestry_2)
            .with_loco_filter(loco_bitmap);

        // Create variant with some missing data
        let genotype = create_test_genotype("rs123", &[1, 6]); // Missing at indices 1 and 6
        let phenotype = create_test_phenotype(&[2], &[0, 3, 5, 7]); // Missing at 2, cases at 0,3,5,7

        // Apply filters
        let ancestry_1_valid = ancestry_1_filter.apply_to_variant(&genotype, &phenotype);
        let ancestry_2_valid = ancestry_2_filter.apply_to_variant(&genotype, &phenotype);

        // Ancestry 1: [0,1,2,3] ∩ LOCO[0-7] - genotype_missing[1,6] - phenotype_missing[2] = [0,3]
        let ancestry_1_expected: Vec<u32> = vec![0, 3];
        let ancestry_1_actual: Vec<u32> = ancestry_1_valid.iter().collect();
        assert_eq!(ancestry_1_actual, ancestry_1_expected);

        // Ancestry 2: [5,6,7,8] ∩ LOCO[0-7] - genotype_missing[1,6] - phenotype_missing[2] = [5,7]
        let ancestry_2_expected: Vec<u32> = vec![5, 7];
        let ancestry_2_actual: Vec<u32> = ancestry_2_valid.iter().collect();
        assert_eq!(ancestry_2_actual, ancestry_2_expected);

        // Verify no overlap between ancestries in this example
        assert!(ancestry_1_valid.and_cardinality(&ancestry_2_valid) == 0);
    }

    /// Test performance with large sample sets
    #[test]
    fn test_large_sample_set_performance() {
        use std::time::Instant;

        const N_SAMPLES: u32 = 100_000;
        const N_ANCESTRY: u32 = 20_000;

        // Create large master bitmap
        let master_bitmap = {
            let mut bitmap = Bitmap::new();
            for i in 0..N_SAMPLES {
                bitmap.add(i);
            }
            bitmap
        };

        // Create ancestry subset (first 20k samples)
        let ancestry_set = SampleSet::from_indices(
            &(0..N_ANCESTRY).collect::<Vec<_>>(),
            "large_ancestry".to_string(),
        );

        let filter_builder =
            SampleFilterBuilder::new(master_bitmap).with_ancestry_filter(&ancestry_set);

        // Create variant with some missing data
        let mut genotype = ETXRoaringGenotype::new("large_variant".to_string());
        // Add missing data for every 100th sample
        for i in (0..N_SAMPLES).step_by(100) {
            genotype.missings.add(i);
        }

        let mut phenotype = PhenotypeBitmap {
            id: "large_phenotype".to_string(),
            cases: Bitmap::new(),
            missing: Bitmap::new(),
        };
        // Add missing phenotype data for every 200th sample
        for i in (0..N_SAMPLES).step_by(200) {
            phenotype.missing.add(i);
        }

        // Measure performance
        let start = Instant::now();
        let valid_samples = filter_builder.apply_to_variant(&genotype, &phenotype);
        let elapsed = start.elapsed();

        // Should be very fast (< 10ms for 100k samples)
        assert!(
            elapsed.as_millis() < 100,
            "Filtering took too long: {:?}",
            elapsed
        );

        // Verify result size is reasonable
        let expected_missing = N_ANCESTRY / 100 + N_ANCESTRY / 200; // Rough estimate
        assert!(valid_samples.cardinality() as u32 >= N_ANCESTRY - expected_missing - 500); // Allow some tolerance

        println!("Filtered {} samples in {:?}", N_SAMPLES, elapsed);
        println!(
            "Result: {} valid samples out of {} ancestry samples",
            valid_samples.cardinality(),
            N_ANCESTRY
        );
    }
}

#[test]
fn test_sample_index_arc_str_is_shared_between_vec_and_map() {
    use std::sync::Arc;

    let sample_ids: Vec<String> = (0..32).map(|i| format!("S{:04}", i)).collect();
    let index = SampleIndex::from_borrowed(&sample_ids);

    for (i, expected) in sample_ids.iter().enumerate() {
        let vec_arc = &index.sample_ids()[i];
        assert_eq!(&**vec_arc, expected.as_str());

        let map_entry = index
            .id_to_index()
            .get_key_value(expected.as_str())
            .expect("master index must contain every input sample id");
        assert_eq!(*map_entry.1, i as u32);

        assert!(
            Arc::ptr_eq(vec_arc, map_entry.0),
            "sample id '{}' must be a single Arc<str> shared between Vec and HashMap; \
             distinct allocations indicate the duplicate-string regression is back",
            expected
        );
    }
}

#[test]
fn test_sample_index_lookup_works_with_borrowed_str_key() {
    let sample_ids: Vec<String> =
        vec!["alpha".to_string(), "beta".to_string(), "gamma".to_string()];
    let index = SampleIndex::from_borrowed(&sample_ids);

    assert_eq!(index.get_index("alpha"), Some(0));
    assert_eq!(index.get_index("beta"), Some(1));
    assert_eq!(index.get_index("gamma"), Some(2));
    assert_eq!(index.get_index("missing"), None);
}

#[test]
fn test_sample_index_len_and_is_empty_track_membership() {
    // is_empty()/len() are the standard-collection contract required by clippy
    // alongside each other; empty iff len == 0, and both agree with the number
    // of ids supplied.
    let empty = SampleIndex::from_owned(Vec::new());
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);

    let populated = SampleIndex::from_owned(vec!["a".to_string(), "b".to_string()]);
    assert!(!populated.is_empty());
    assert_eq!(populated.len(), 2);
}
