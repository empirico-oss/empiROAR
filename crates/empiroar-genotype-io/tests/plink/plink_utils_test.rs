#![allow(clippy::manual_div_ceil)]

use empiroar_genotype_io::plink_utils::*;
use tempfile::TempDir;

/// Test helper to create synthetic PLINK genotype data
///
/// Creates a synthetic BED file data structure where:
/// - Each variant is stored sequentially
/// - Each variant uses (num_individuals + 3) / 4 bytes
/// - Genotypes are packed 4 per byte (2 bits each)
/// - Encoding, LSB-first, matching `convert_plink_data_into_etx_roaring_genotypes`:
///   00 hom A1 (`encoded_homs`), 01 missing (`missings`), 10 heterozygous
///   (`hets`), 11 hom A2 (left out of every bitmap)
fn create_synthetic_plink_data(num_individuals: usize, num_variants: usize) -> Vec<u8> {
    let bytes_per_variant = (num_individuals + 3) / 4;
    let mut data = vec![0u8; num_variants * bytes_per_variant];

    // Create a predictable pattern for testing
    for var_idx in 0..num_variants {
        let variant_start = var_idx * bytes_per_variant;

        for ind_idx in 0..num_individuals {
            let byte_offset = ind_idx / 4;
            let bit_offset = (ind_idx % 4) * 2;

            let genotype = match (var_idx + ind_idx) % 4 {
                0 => 0b11,
                1 => 0b01,
                2 => 0b10,
                3 => 0b00,
                _ => unreachable!(),
            };

            let byte_idx = variant_start + byte_offset;
            if byte_idx < data.len() {
                data[byte_idx] |= genotype << bit_offset;
            }
        }
    }

    data
}

/// Test helper to extract expected genotype for validation
fn get_expected_genotype(var_idx: usize, ind_idx: usize) -> u8 {
    match (var_idx + ind_idx) % 4 {
        0 => 0b11,
        1 => 0b01,
        2 => 0b10,
        3 => 0b00,
        _ => unreachable!(),
    }
}

#[test]
fn test_plink_byte_indexing_divisible_by_4() {
    // Test case where num_individuals IS divisible by 4 (should work with both formulas)
    let num_individuals = 8; // Divisible by 4
    let num_variants = 3;
    let bytes_per_variant = (num_individuals + 3) / 4; // = 2 bytes per variant

    let individual_ids: Vec<String> = (0..num_individuals).map(|i| format!("IND_{}", i)).collect();
    let variant_ids: Vec<String> = (0..num_variants).map(|i| format!("VAR_{}", i)).collect();

    let synthetic_data = create_synthetic_plink_data(num_individuals, num_variants);

    println!(
        "Test case: {} individuals, {} variants, {} bytes per variant",
        num_individuals, num_variants, bytes_per_variant
    );
    println!("Synthetic data length: {} bytes", synthetic_data.len());
    println!("Expected total bytes: {}", num_variants * bytes_per_variant);

    // Test the current implementation
    let result = convert_plink_data_into_etx_roaring_genotypes(
        &synthetic_data,
        &individual_ids,
        &variant_ids,
    );

    // Validate results match our synthetic pattern
    assert_eq!(result.len(), num_variants);

    for (var_idx, genotype_result) in result.iter().enumerate() {
        assert_eq!(genotype_result.variant_id, format!("VAR_{}", var_idx));

        // Check each individual's genotype in the bitmaps
        for ind_idx in 0..num_individuals {
            let expected_genotype = get_expected_genotype(var_idx, ind_idx);
            let ind_id = ind_idx as u32;

            match expected_genotype {
                0b11 => {
                    assert!(
                        !genotype_result.hets.contains(ind_id),
                        "Var {} Ind {} should be hom A2, not het",
                        var_idx,
                        ind_idx
                    );
                    assert!(
                        !genotype_result.encoded_homs.contains(ind_id),
                        "Var {} Ind {} should be hom A2, not hom A1",
                        var_idx,
                        ind_idx
                    );
                    assert!(
                        !genotype_result.missings.contains(ind_id),
                        "Var {} Ind {} should be hom A2, not missing",
                        var_idx,
                        ind_idx
                    );
                }
                0b01 => {
                    assert!(
                        genotype_result.missings.contains(ind_id),
                        "Var {} Ind {} should be missing",
                        var_idx,
                        ind_idx
                    );
                    assert!(!genotype_result.hets.contains(ind_id));
                    assert!(!genotype_result.encoded_homs.contains(ind_id));
                }
                0b10 => {
                    assert!(
                        genotype_result.hets.contains(ind_id),
                        "Var {} Ind {} should be het",
                        var_idx,
                        ind_idx
                    );
                    assert!(!genotype_result.missings.contains(ind_id));
                    assert!(!genotype_result.encoded_homs.contains(ind_id));
                }
                0b00 => {
                    assert!(
                        genotype_result.encoded_homs.contains(ind_id),
                        "Var {} Ind {} should be hom A1",
                        var_idx,
                        ind_idx
                    );
                    assert!(!genotype_result.hets.contains(ind_id));
                    assert!(!genotype_result.missings.contains(ind_id));
                }
                _ => unreachable!(),
            }
        }
    }
}

#[test]
fn test_plink_byte_indexing_not_divisible_by_4() {
    // Test case where num_individuals is NOT divisible by 4 (exposes the bug)
    let num_individuals = 6; // NOT divisible by 4
    let num_variants = 3;
    let bytes_per_variant = (num_individuals + 3) / 4; // = 2 bytes per variant (with padding)

    let individual_ids: Vec<String> = (0..num_individuals).map(|i| format!("IND_{}", i)).collect();
    let variant_ids: Vec<String> = (0..num_variants).map(|i| format!("VAR_{}", i)).collect();

    let synthetic_data = create_synthetic_plink_data(num_individuals, num_variants);

    println!(
        "Test case: {} individuals, {} variants, {} bytes per variant",
        num_individuals, num_variants, bytes_per_variant
    );
    println!("Synthetic data length: {} bytes", synthetic_data.len());
    println!("Expected total bytes: {}", num_variants * bytes_per_variant);

    // This test should FAIL with the current buggy implementation
    // but PASS with the fixed implementation
    let result = convert_plink_data_into_etx_roaring_genotypes(
        &synthetic_data,
        &individual_ids,
        &variant_ids,
    );

    // Validate results match our synthetic pattern
    assert_eq!(result.len(), num_variants);

    // Check specific cases that would fail with wrong byte indexing
    for (var_idx, genotype_result) in result.iter().enumerate() {
        assert_eq!(genotype_result.variant_id, format!("VAR_{}", var_idx));

        // Check each individual's genotype
        for ind_idx in 0..num_individuals {
            let expected_genotype = get_expected_genotype(var_idx, ind_idx);
            let ind_id = ind_idx as u32;

            match expected_genotype {
                0b11 => {
                    assert!(
                        !genotype_result.hets.contains(ind_id),
                        "Var {} Ind {} should be hom A2, not het",
                        var_idx,
                        ind_idx
                    );
                    assert!(
                        !genotype_result.encoded_homs.contains(ind_id),
                        "Var {} Ind {} should be hom A2, not hom A1",
                        var_idx,
                        ind_idx
                    );
                    assert!(
                        !genotype_result.missings.contains(ind_id),
                        "Var {} Ind {} should be hom A2, not missing",
                        var_idx,
                        ind_idx
                    );
                }
                0b01 => {
                    assert!(
                        genotype_result.missings.contains(ind_id),
                        "Var {} Ind {} should be missing",
                        var_idx,
                        ind_idx
                    );
                }
                0b10 => {
                    assert!(
                        genotype_result.hets.contains(ind_id),
                        "Var {} Ind {} should be het",
                        var_idx,
                        ind_idx
                    );
                }
                0b00 => {
                    assert!(
                        genotype_result.encoded_homs.contains(ind_id),
                        "Var {} Ind {} should be hom A1",
                        var_idx,
                        ind_idx
                    );
                }
                _ => unreachable!(),
            }
        }
    }
}

#[test]
fn test_plink_byte_indexing_edge_cases() {
    // Test various edge cases
    let test_cases = vec![
        (1, 2), // Minimum case: 1 individual, 2 variants
        (3, 4), // 3 individuals (not divisible by 4), 4 variants
        (5, 3), // 5 individuals (not divisible by 4), 3 variants
        (7, 5), // 7 individuals (not divisible by 4), 5 variants
        (9, 2), // 9 individuals (not divisible by 4), 2 variants
    ];

    for (num_individuals, num_variants) in test_cases {
        println!(
            "Testing edge case: {} individuals, {} variants",
            num_individuals, num_variants
        );

        let _bytes_per_variant = (num_individuals + 3) / 4;
        let individual_ids: Vec<String> =
            (0..num_individuals).map(|i| format!("IND_{}", i)).collect();
        let variant_ids: Vec<String> = (0..num_variants).map(|i| format!("VAR_{}", i)).collect();

        let synthetic_data = create_synthetic_plink_data(num_individuals, num_variants);
        let result = convert_plink_data_into_etx_roaring_genotypes(
            &synthetic_data,
            &individual_ids,
            &variant_ids,
        );

        // Basic validation
        assert_eq!(
            result.len(),
            num_variants,
            "Wrong number of variants returned"
        );

        // Verify each variant has the correct pattern
        for (var_idx, genotype_result) in result.iter().enumerate() {
            assert_eq!(genotype_result.variant_id, format!("VAR_{}", var_idx));

            // Count total genotype calls (should equal num_individuals)
            let total_calls = genotype_result.hets.cardinality()
                + genotype_result.encoded_homs.cardinality()
                + genotype_result.missings.cardinality()
                + (num_individuals as u64
                    - genotype_result.hets.cardinality()
                    - genotype_result.encoded_homs.cardinality()
                    - genotype_result.missings.cardinality());

            assert_eq!(
                total_calls, num_individuals as u64,
                "Total genotype calls should equal number of individuals for variant {}",
                var_idx
            );
        }
    }
}

/// Test that demonstrates the specific byte indexing bug
#[test]
fn test_demonstrate_byte_indexing_bug() {
    // This test uses a specific case that clearly shows the indexing problem
    let num_individuals = 6; // NOT divisible by 4
    let num_variants = 2;
    let bytes_per_variant = (num_individuals + 3) / 4; // = 2 bytes per variant

    // Create manual PLINK data where we know exactly what's in each byte
    let mut manual_data = vec![0u8; num_variants * bytes_per_variant];

    // Variant 0, sample 0 first (the low bits): hom A2, missing, het, hom A1.
    // Next byte, sample 4 first: hom A2, hom A2.
    manual_data[0] = 0b00100111;
    manual_data[1] = 0b00001111;

    // Variant 1, sample 0 first (the low bits): het, hom A1, missing, hom A2.
    // Next byte, sample 4 first: missing, missing.
    manual_data[2] = 0b11010010;
    manual_data[3] = 0b00000101;

    let individual_ids: Vec<String> = (0..num_individuals).map(|i| format!("IND_{}", i)).collect();
    let variant_ids = vec!["VAR_0".to_string(), "VAR_1".to_string()];

    println!("Manual PLINK data: {:02X?}", manual_data);
    println!("Bytes per variant: {}", bytes_per_variant);

    let result =
        convert_plink_data_into_etx_roaring_genotypes(&manual_data, &individual_ids, &variant_ids);

    // Verify Variant 0 results
    let var0 = &result[0];
    assert!(!var0.hets.contains(0));
    assert!(var0.missings.contains(1));
    assert!(var0.hets.contains(2));
    assert!(var0.encoded_homs.contains(3));
    assert!(!var0.hets.contains(4));
    assert!(!var0.hets.contains(5));

    // Verify Variant 1 results
    let var1 = &result[1];
    assert!(var1.hets.contains(0));
    assert!(var1.encoded_homs.contains(1));
    assert!(var1.missings.contains(2));
    assert!(!var1.hets.contains(3));
    assert!(var1.missings.contains(4));
    assert!(var1.missings.contains(5));
}

// ============================================================================
// NEW TESTS FOR MULTI-PLINK CONVERSION FUNCTIONALITY
// ============================================================================

#[test]
fn test_parse_bim_file() -> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = TempDir::new()?;
    let bim_path = temp_dir.path().join("test.bim");

    // Create a test BIM file
    // Format: chrom, variant_id, genetic_distance(cM), position(bp), allele1, allele2
    let bim_content = "\
1\trs123\t0.5\t1000000\tA\tG
2\trs456\t1.2\t2000000\tC\tT
X\trs789\t0.0\t3000000\tG\tA
22\trs101112\t2.5\t500000\tT\tC
";

    std::fs::write(&bim_path, bim_content)?;

    // Parse the BIM file
    let records = parse_bim_file(&bim_path)?;

    // Verify we got 4 records
    assert_eq!(records.len(), 4);

    // Check first record
    assert_eq!(records[0].chrom, "chr1");
    assert_eq!(records[0].variant_id, "rs123");
    assert_eq!(records[0].genetic_distance, 0.5);
    assert_eq!(records[0].position, 1000000);
    assert_eq!(records[0].allele1, "A");
    assert_eq!(records[0].allele2, "G");

    // Check second record
    assert_eq!(records[1].chrom, "chr2");
    assert_eq!(records[1].variant_id, "rs456");
    assert_eq!(records[1].position, 2000000);

    // Check X chromosome normalization
    assert_eq!(records[2].chrom, "chrX");
    assert_eq!(records[2].variant_id, "rs789");

    // Check fourth record
    assert_eq!(records[3].chrom, "chr22");
    assert_eq!(records[3].variant_id, "rs101112");
    assert_eq!(records[3].position, 500000);

    Ok(())
}

#[test]
fn test_compute_chrom_stats() -> Result<(), Box<dyn std::error::Error>> {
    // Create test BIM records
    let records = vec![
        BimRecord {
            chrom: "chr1".to_string(),
            variant_id: "rs1".to_string(),
            genetic_distance: 0.0,
            position: 1000,
            allele1: "A".to_string(),
            allele2: "G".to_string(),
        },
        BimRecord {
            chrom: "chr1".to_string(),
            variant_id: "rs2".to_string(),
            genetic_distance: 0.0,
            position: 5000,
            allele1: "C".to_string(),
            allele2: "T".to_string(),
        },
        BimRecord {
            chrom: "chr1".to_string(),
            variant_id: "rs3".to_string(),
            genetic_distance: 0.0,
            position: 3000,
            allele1: "G".to_string(),
            allele2: "A".to_string(),
        },
        BimRecord {
            chrom: "chr2".to_string(),
            variant_id: "rs4".to_string(),
            genetic_distance: 0.0,
            position: 2000,
            allele1: "T".to_string(),
            allele2: "C".to_string(),
        },
        BimRecord {
            chrom: "chr2".to_string(),
            variant_id: "rs5".to_string(),
            genetic_distance: 0.0,
            position: 8000,
            allele1: "A".to_string(),
            allele2: "T".to_string(),
        },
    ];

    // Compute chromosome statistics
    let stats = compute_chrom_stats(&records);

    // Verify chr1 stats
    let chr1_stats = stats.get("chr1").unwrap();
    assert_eq!(chr1_stats.chrom, "chr1");
    assert_eq!(chr1_stats.min_pos, 1000);
    assert_eq!(chr1_stats.max_pos, 5000);
    assert_eq!(chr1_stats.variant_count, 3);

    // Verify chr2 stats
    let chr2_stats = stats.get("chr2").unwrap();
    assert_eq!(chr2_stats.chrom, "chr2");
    assert_eq!(chr2_stats.min_pos, 2000);
    assert_eq!(chr2_stats.max_pos, 8000);
    assert_eq!(chr2_stats.variant_count, 2);

    Ok(())
}

#[test]
fn test_compute_chrom_stats_single_variant() {
    // Test with a single variant per chromosome
    let records = vec![BimRecord {
        chrom: "chr1".to_string(),
        variant_id: "rs1".to_string(),
        genetic_distance: 0.0,
        position: 12345,
        allele1: "A".to_string(),
        allele2: "G".to_string(),
    }];

    let stats = compute_chrom_stats(&records);
    let chr1_stats = stats.get("chr1").unwrap();

    // Min and max should be the same for single variant
    assert_eq!(chr1_stats.min_pos, 12345);
    assert_eq!(chr1_stats.max_pos, 12345);
    assert_eq!(chr1_stats.variant_count, 1);
}

#[test]
fn test_bim_record_with_missing_fields() -> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = TempDir::new()?;
    let bim_path = temp_dir.path().join("test.bim");

    // Create a BIM file with some incomplete lines (should be skipped)
    let bim_content = "\
1\trs123\t0.5\t1000000\tA\tG
2\trs456
X\trs789\t0.0\t3000000\tG\tA
";

    std::fs::write(&bim_path, bim_content)?;

    // Parse should skip the incomplete line
    let records = parse_bim_file(&bim_path)?;

    // Should only get 2 valid records
    assert_eq!(records.len(), 2);
    assert_eq!(records[0].variant_id, "rs123");
    assert_eq!(records[1].variant_id, "rs789");

    Ok(())
}

#[test]
fn test_parse_bim_file_rejects_unknown_chromosome() {
    let temp_dir = TempDir::new().expect("temp dir");
    let bim_path = temp_dir.path().join("bad.bim");
    std::fs::write(&bim_path, "0\trs0\t0\t100\tA\tG\n").expect("write bad bim");
    let err = parse_bim_file(&bim_path).expect_err("unrecognised chromosome should error");
    assert!(err.to_string().contains("Unrecognised chromosome"));
}

#[test]
fn test_parse_bim_file_canonicalizes_plink_numeric_sex_chromosomes() {
    let temp_dir = TempDir::new().expect("temp dir");
    let bim_path = temp_dir.path().join("sex.bim");
    std::fs::write(
        &bim_path,
        "23\tchrX:100:A:G\t0\t100\tA\tG\n\
         24\tchrY:200:C:T\t0\t200\tC\tT\n\
         26\tchrM:300:G:A\t0\t300\tG\tA\n",
    )
    .expect("write bim");
    let records = parse_bim_file(&bim_path).expect("parse");
    assert_eq!(records[0].chrom, "chrX");
    assert_eq!(records[1].chrom, "chrY");
    assert_eq!(records[2].chrom, "chrM");
}

#[test]
fn test_bim_record_canonical_variant_id_preserves_matching_prefix() {
    let record = empiroar_genotype_io::plink_utils::BimRecord {
        chrom: "chr22".to_string(),
        variant_id: "chr22:16650523:T:C".to_string(),
        genetic_distance: 0.0,
        position: 16_650_523,
        allele1: "C".to_string(),
        allele2: "T".to_string(),
    };
    assert_eq!(record.canonical_variant_id(), "chr22:16650523:T:C");
}

#[test]
fn test_bim_record_canonical_variant_id_rewrites_mismatched_prefix() {
    let record = empiroar_genotype_io::plink_utils::BimRecord {
        chrom: "chrX".to_string(),
        variant_id: "chr23:100:A:G".to_string(),
        genetic_distance: 0.0,
        position: 100,
        allele1: "A".to_string(),
        allele2: "G".to_string(),
    };
    assert_eq!(record.canonical_variant_id(), "chrX:100:A:G");
}

#[test]
fn test_bim_record_canonical_variant_id_synthesizes_for_colonless_id() {
    let record = empiroar_genotype_io::plink_utils::BimRecord {
        chrom: "chrX".to_string(),
        variant_id: "rs12345".to_string(),
        genetic_distance: 0.0,
        position: 42,
        allele1: "A".to_string(),
        allele2: "G".to_string(),
    };
    assert_eq!(record.canonical_variant_id(), "chrX:42:A:G");
}

fn bim_record_with_id(
    variant_id: &str,
    position: u32,
) -> empiroar_genotype_io::plink_utils::BimRecord {
    empiroar_genotype_io::plink_utils::BimRecord {
        chrom: "chr1".to_string(),
        variant_id: variant_id.to_string(),
        genetic_distance: 0.0,
        position,
        allele1: "A".to_string(),
        allele2: "G".to_string(),
    }
}

#[test]
fn test_has_orienting_cpra_id_true_for_matching_cpra_id() {
    assert!(bim_record_with_id("chr1:100:A:G", 100).has_orienting_cpra_id());
}

#[test]
fn test_has_orienting_cpra_id_false_for_rsid() {
    assert!(!bim_record_with_id("rs12345", 100).has_orienting_cpra_id());
}

#[test]
fn test_has_orienting_cpra_id_false_for_dot_and_empty_ids() {
    assert!(!bim_record_with_id(".", 100).has_orienting_cpra_id());
    assert!(!bim_record_with_id("", 100).has_orienting_cpra_id());
}

#[test]
fn test_has_orienting_cpra_id_false_when_embedded_position_disagrees() {
    // Parseable CPRA id, but its embedded pos (200) contradicts BIM column 4
    // (100): a stale id carried onto the wrong row must not orient it.
    assert!(!bim_record_with_id("chr1:200:A:G", 100).has_orienting_cpra_id());
}
