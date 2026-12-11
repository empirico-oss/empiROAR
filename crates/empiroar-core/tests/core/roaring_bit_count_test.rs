use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::VariantOrientation;
use empiroar_core::roaring_bit_counts::calculate_ld_metrics;

fn bitmap_from_iter(samples: impl IntoIterator<Item = u32>) -> Bitmap {
    let mut bm = Bitmap::new();
    for s in samples {
        bm.add(s);
    }
    bm
}

fn make_variant(
    id: &str,
    hets: impl IntoIterator<Item = u32>,
    alt_homs: impl IntoIterator<Item = u32>,
    missings: impl IntoIterator<Item = u32>,
) -> ETXRoaringGenotype {
    ETXRoaringGenotype::from_bitmaps(
        id.to_string(),
        bitmap_from_iter(hets),
        bitmap_from_iter(alt_homs),
        bitmap_from_iter(missings),
        VariantOrientation::PROVISIONAL_PLINK,
    )
}

#[test]
fn test_ld_metrics_rare_variants() {
    // Synthetic rare-variant pair (variant IDs are made up).
    // n_aa_bb: 99992, n_aa_Bb: 0, n_aa_BB: 0,
    // n_Aa_bb: 2, n_Aa_Bb: 6, n_Aa_BB: 0,
    // n_AA_bb: 0, n_AA_Bb: 0, n_AA_BB: 0

    let total_samples = 100_000; // Sum of all counts

    // For variant 1 (synthetic:rare_a)
    let mut hets1 = Bitmap::new();
    // Add 8 heterozygotes (n_Aa_bb + n_Aa_Bb + n_Aa_BB = 2 + 6 + 0 = 8)
    for i in 0..8 {
        hets1.add(i);
    }

    let alt_homs1 = Bitmap::new();
    // No alt homozygotes (n_AA_bb + n_AA_Bb + n_AA_BB = 0 + 0 + 0 = 0)

    let missings1 = Bitmap::new();
    // No missing data

    // For variant 2 (synthetic:rare_b)
    let mut hets2 = Bitmap::new();
    // Add 6 heterozygotes (n_aa_Bb + n_Aa_Bb + n_AA_Bb = 0 + 6 + 0 = 6)
    // Use the same indices as variant 1 where they share heterozygotes
    for i in 2..8 {
        hets2.add(i);
    }

    let alt_homs2 = Bitmap::new();
    // No alt homozygotes (n_aa_BB + n_Aa_BB + n_AA_BB = 0 + 0 + 0 = 0)

    let missings2 = Bitmap::new();
    // No missing data

    let variant1 = ETXRoaringGenotype::from_bitmaps(
        "synthetic:rare_a".to_string(),
        hets1,
        alt_homs1,
        missings1,
        VariantOrientation::PROVISIONAL_PLINK,
    );

    let variant2 = ETXRoaringGenotype::from_bitmaps(
        "synthetic:rare_b".to_string(),
        hets2,
        alt_homs2,
        missings2,
        VariantOrientation::PROVISIONAL_PLINK,
    );

    let (r2, dprime) = calculate_ld_metrics(&variant1, &variant2, total_samples);

    // Every B carrier is also an A carrier, so D' is 1.
    // r² = 0.75 from the closed-form composite genotypic correlation.
    let expected_r2 = 0.75;
    let expected_dprime = 1.0;
    let tolerance = 0.01;

    assert!(
        (r2 - expected_r2).abs() < tolerance,
        "r² should be approximately {}, got {}",
        expected_r2,
        r2
    );
    assert!(
        (dprime - expected_dprime).abs() < tolerance,
        "D' should be approximately {}, got {}",
        expected_dprime,
        dprime
    );
}

#[test]
#[allow(non_snake_case)]
fn test_ld_metrics_common_variants_em_algorithm_path() {
    // Synthetic common-variant pair (variant IDs are made up).
    // n_aa_bb: 300, n_aa_Bb: 4900, n_aa_BB: 23700,
    // n_Aa_bb: 4400, n_Aa_Bb: 40900, n_Aa_BB: 4100,
    // n_AA_bb: 18000, n_AA_Bb: 3600, n_AA_BB: 100

    let total_samples = 100_000; // Same total as above

    // Need to assign indices for each genotype combination
    let n_aa_bb = 300;
    let n_aa_Bb = 4900;
    let n_aa_BB = 23700;
    let n_Aa_bb = 4400;
    let n_Aa_Bb = 40900;
    let n_Aa_BB = 4100;
    let n_AA_bb = 18000;
    let n_AA_Bb = 3600;
    let n_AA_BB = 100;

    // For variant 1 (synthetic:common_a)
    let mut hets1 = Bitmap::new();
    // Add heterozygotes (n_Aa_bb + n_Aa_Bb + n_Aa_BB)
    let het1_start = n_aa_bb + n_aa_Bb + n_aa_BB;
    let het1_end = het1_start + n_Aa_bb + n_Aa_Bb + n_Aa_BB;
    for i in het1_start..het1_end {
        hets1.add(i);
    }

    let mut alt_homs1 = Bitmap::new();
    // Add alt homozygotes (n_AA_bb + n_AA_Bb + n_AA_BB)
    let alt_hom1_start = het1_end;
    let alt_hom1_end = alt_hom1_start + n_AA_bb + n_AA_Bb + n_AA_BB;
    for i in alt_hom1_start..alt_hom1_end {
        alt_homs1.add(i);
    }

    let missings1 = Bitmap::new();
    // No missing data

    // For variant 2 (synthetic:common_b)
    let mut hets2 = Bitmap::new();
    // Add heterozygotes for variant 2
    // First add n_aa_Bb
    let het2_start1 = n_aa_bb;
    let het2_end1 = het2_start1 + n_aa_Bb;
    for i in het2_start1..het2_end1 {
        hets2.add(i);
    }

    // Then add n_Aa_Bb
    let het2_start2 = het1_start + n_Aa_bb;
    let het2_end2 = het2_start2 + n_Aa_Bb;
    for i in het2_start2..het2_end2 {
        hets2.add(i);
    }

    // Then add n_AA_Bb
    let het2_start3 = alt_hom1_start + n_AA_bb;
    let het2_end3 = het2_start3 + n_AA_Bb;
    for i in het2_start3..het2_end3 {
        hets2.add(i);
    }

    let mut alt_homs2 = Bitmap::new();
    // Add alt homozygotes for variant 2
    // First add n_aa_BB
    let alt_hom2_start1 = het2_end1;
    let alt_hom2_end1 = alt_hom2_start1 + n_aa_BB;
    for i in alt_hom2_start1..alt_hom2_end1 {
        alt_homs2.add(i);
    }

    // Then add n_Aa_BB
    let alt_hom2_start2 = het2_end2;
    let alt_hom2_end2 = alt_hom2_start2 + n_Aa_BB;
    for i in alt_hom2_start2..alt_hom2_end2 {
        alt_homs2.add(i);
    }

    // Then add n_AA_BB
    let alt_hom2_start3 = het2_end3;
    let alt_hom2_end3 = alt_hom2_start3 + n_AA_BB;
    for i in alt_hom2_start3..alt_hom2_end3 {
        alt_homs2.add(i);
    }

    let missings2 = Bitmap::new();
    // No missing data

    let variant1 = ETXRoaringGenotype::from_bitmaps(
        "synthetic:common_a".to_string(),
        hets1,
        alt_homs1,
        missings1,
        VariantOrientation::PROVISIONAL_PLINK,
    );

    let variant2 = ETXRoaringGenotype::from_bitmaps(
        "synthetic:common_b".to_string(),
        hets2,
        alt_homs2,
        missings2,
        VariantOrientation::PROVISIONAL_PLINK,
    );

    let (r2, dprime) = calculate_ld_metrics(&variant1, &variant2, total_samples);

    // These common variants have moderate LD
    let expected_r2 = 0.6645;
    let expected_dprime = 0.8384;
    let tolerance = 0.01;

    assert!(
        (r2 - expected_r2).abs() < tolerance,
        "r² should be approximately {}, got {}",
        expected_r2,
        r2
    );
    assert!(
        (dprime - expected_dprime).abs() < tolerance,
        "D' should be approximately {}, got {}",
        expected_dprime,
        dprime
    );
}

#[test]
#[allow(non_snake_case)]
fn test_ld_metrics_alt_major_variant() {
    // Synthetic alt-major pair (variant IDs are made up).
    // n_aa_bb: 60, n_aa_Bb: 140, n_aa_BB: 90,
    // n_Aa_bb: 4600, n_Aa_Bb: 5500, n_Aa_BB: 10,
    // n_AA_bb: 89000, n_AA_Bb: 590, n_AA_BB: 10

    let total_samples = 100_000; // Same total as above

    // Need to assign indices for each genotype combination
    let n_aa_bb = 60;
    let n_aa_Bb = 140;
    let n_aa_BB = 90;
    let n_Aa_bb = 4600;
    let n_Aa_Bb = 5500;
    let n_Aa_BB = 10;
    let n_AA_bb = 89000;
    let n_AA_Bb = 590;
    let n_AA_BB = 10;

    // For variant 1 (synthetic:altmajor_a)
    let mut hets1 = Bitmap::new();
    // Add heterozygotes (n_Aa_bb + n_Aa_Bb + n_Aa_BB)
    let het1_start = n_aa_bb + n_aa_Bb + n_aa_BB;
    let het1_end = het1_start + n_Aa_bb + n_Aa_Bb + n_Aa_BB;
    for i in het1_start..het1_end {
        hets1.add(i);
    }

    let mut alt_homs1 = Bitmap::new();
    // Add alt homozygotes (n_AA_bb + n_AA_Bb + n_AA_BB)
    let alt_hom1_start = het1_end;
    let alt_hom1_end = alt_hom1_start + n_AA_bb + n_AA_Bb + n_AA_BB;
    for i in alt_hom1_start..alt_hom1_end {
        alt_homs1.add(i);
    }

    let missings1 = Bitmap::new();
    // No missing data

    // For variant 2 (synthetic:altmajor_b)
    let mut hets2 = Bitmap::new();
    // Add heterozygotes for variant 2
    // First add n_aa_Bb
    let het2_start1 = n_aa_bb;
    let het2_end1 = het2_start1 + n_aa_Bb;
    for i in het2_start1..het2_end1 {
        hets2.add(i);
    }

    // Then add n_Aa_Bb
    let het2_start2 = het1_start + n_Aa_bb;
    let het2_end2 = het2_start2 + n_Aa_Bb;
    for i in het2_start2..het2_end2 {
        hets2.add(i);
    }

    // Then add n_AA_Bb
    let het2_start3 = alt_hom1_start + n_AA_bb;
    let het2_end3 = het2_start3 + n_AA_Bb;
    for i in het2_start3..het2_end3 {
        hets2.add(i);
    }

    let mut alt_homs2 = Bitmap::new();
    // Add alt homozygotes for variant 2
    // First add n_aa_BB
    let alt_hom2_start1 = het2_end1;
    let alt_hom2_end1 = alt_hom2_start1 + n_aa_BB;
    for i in alt_hom2_start1..alt_hom2_end1 {
        alt_homs2.add(i);
    }

    // Then add n_Aa_BB
    let alt_hom2_start2 = het2_end2;
    let alt_hom2_end2 = alt_hom2_start2 + n_Aa_BB;
    for i in alt_hom2_start2..alt_hom2_end2 {
        alt_homs2.add(i);
    }

    // Then add n_AA_BB
    let alt_hom2_start3 = het2_end3;
    let alt_hom2_end3 = alt_hom2_start3 + n_AA_BB;
    for i in alt_hom2_start3..alt_hom2_end3 {
        alt_homs2.add(i);
    }

    let missings2 = Bitmap::new();
    // No missing data

    let variant1 = ETXRoaringGenotype::from_bitmaps(
        "synthetic:altmajor_a".to_string(),
        hets1,
        alt_homs1,
        missings1,
        VariantOrientation::PROVISIONAL_PLINK,
    );

    let variant2 = ETXRoaringGenotype::from_bitmaps(
        "synthetic:altmajor_b".to_string(),
        hets2,
        alt_homs2,
        missings2,
        VariantOrientation::PROVISIONAL_PLINK,
    );

    let (r2, dprime) = calculate_ld_metrics(&variant1, &variant2, total_samples);

    // Very different MAFs - variant 1 has many alt alleles, variant 2 has few
    let expected_r2 = 0.4725;
    let expected_dprime = 0.896;
    let tolerance = 0.01;

    assert!(
        (r2 - expected_r2).abs() < tolerance,
        "r² should be approximately {}, got {}",
        expected_r2,
        r2
    );
    assert!(
        (dprime - expected_dprime).abs() < tolerance,
        "D' should be approximately {}, got {}",
        expected_dprime,
        dprime
    );
}

#[test]
#[allow(non_snake_case)]
fn test_ld_metrics_rare_alt_major_variant() {
    // Synthetic rare alt-major pair at one position with two alt alleles
    // (variant IDs are made up).
    // n_aa_bb: 0, n_aa_Bb: 0, n_aa_BB: 0,
    // n_Aa_bb: 4, n_Aa_Bb: 5, n_Aa_BB: 0,
    // n_AA_bb: 99991, n_AA_Bb: 0, n_AA_BB: 0

    let total_samples = 100_000; // Same total as above

    // Need to assign indices for each genotype combination
    let n_aa_bb = 0;
    let n_aa_Bb = 0;
    let n_aa_BB = 0;
    let n_Aa_bb = 4;
    let n_Aa_Bb = 5;
    let n_Aa_BB = 0;
    let n_AA_bb = 99991;
    let n_AA_Bb = 0;
    let n_AA_BB = 0;

    // For variant 1 (synthetic:multiallelic_a)
    let mut hets1 = Bitmap::new();
    // Add heterozygotes (n_Aa_bb + n_Aa_Bb + n_Aa_BB)
    let het1_start = n_aa_bb + n_aa_Bb + n_aa_BB;
    let het1_end = het1_start + n_Aa_bb + n_Aa_Bb + n_Aa_BB;
    for i in het1_start..het1_end {
        hets1.add(i);
    }

    let mut alt_homs1 = Bitmap::new();
    // Add alt homozygotes (n_AA_bb + n_AA_Bb + n_AA_BB)
    let alt_hom1_start = het1_end;
    let alt_hom1_end = alt_hom1_start + n_AA_bb + n_AA_Bb + n_AA_BB;
    for i in alt_hom1_start..alt_hom1_end {
        alt_homs1.add(i);
    }

    let missings1 = Bitmap::new();
    // No missing data

    // For variant 2 (synthetic:multiallelic_b)
    let mut hets2 = Bitmap::new();
    // Add heterozygotes for variant 2
    // First add n_aa_Bb
    let het2_start1 = n_aa_bb;
    let het2_end1 = het2_start1 + n_aa_Bb;
    for i in het2_start1..het2_end1 {
        hets2.add(i);
    }

    // Then add n_Aa_Bb
    let het2_start2 = het1_start + n_Aa_bb;
    let het2_end2 = het2_start2 + n_Aa_Bb;
    for i in het2_start2..het2_end2 {
        hets2.add(i);
    }

    // Then add n_AA_Bb
    let het2_start3 = alt_hom1_start + n_AA_bb;
    let het2_end3 = het2_start3 + n_AA_Bb;
    for i in het2_start3..het2_end3 {
        hets2.add(i);
    }

    let mut alt_homs2 = Bitmap::new();
    // Add alt homozygotes for variant 2
    // First add n_aa_BB
    let alt_hom2_start1 = het2_end1;
    let alt_hom2_end1 = alt_hom2_start1 + n_aa_BB;
    for i in alt_hom2_start1..alt_hom2_end1 {
        alt_homs2.add(i);
    }

    // Then add n_Aa_BB
    let alt_hom2_start2 = het2_end2;
    let alt_hom2_end2 = alt_hom2_start2 + n_Aa_BB;
    for i in alt_hom2_start2..alt_hom2_end2 {
        alt_homs2.add(i);
    }

    // Then add n_AA_BB
    let alt_hom2_start3 = het2_end3;
    let alt_hom2_end3 = alt_hom2_start3 + n_AA_BB;
    for i in alt_hom2_start3..alt_hom2_end3 {
        alt_homs2.add(i);
    }

    let missings2 = Bitmap::new();
    // No missing data

    let variant1 = ETXRoaringGenotype::from_bitmaps(
        "synthetic:multiallelic_a".to_string(),
        hets1,
        alt_homs1,
        missings1,
        VariantOrientation::PROVISIONAL_PLINK,
    );

    let variant2 = ETXRoaringGenotype::from_bitmaps(
        "synthetic:multiallelic_b".to_string(),
        hets2,
        alt_homs2,
        missings2,
        VariantOrientation::PROVISIONAL_PLINK,
    );

    let (r2, dprime) = calculate_ld_metrics(&variant1, &variant2, total_samples);

    // These are variants at the same position but with different alt alleles
    // Variant 1 is alt major (almost everyone is homozygous for the alt allele), variant 2 has few alt alleles
    let expected_r2 = 0.5555;
    let expected_dprime = 1.0;
    let tolerance = 0.01;

    assert!(
        (r2 - expected_r2).abs() < tolerance,
        "r² should be approximately {}, got {}",
        expected_r2,
        r2
    );
    assert!(
        (dprime - expected_dprime).abs() < tolerance,
        "D' should be approximately {}, got {}",
        expected_dprime,
        dprime
    );
}

#[test]
#[allow(non_snake_case)]
fn test_ld_metrics_low_correlation_variants() {
    // Synthetic weakly associated common pair (variant IDs are made up).
    // n_aa_bb: 40000, n_aa_Bb: 12000, n_aa_BB: 3000,
    // n_Aa_bb: 13000, n_Aa_Bb: 6000, n_Aa_BB: 3000,
    // n_AA_bb: 12000, n_AA_Bb: 6000, n_AA_BB: 5000

    let total_samples = 100_000; // Same total as other tests

    // Need to assign indices for each genotype combination
    let n_aa_bb = 40000;
    let n_aa_Bb = 12000;
    let n_aa_BB = 3000;
    let n_Aa_bb = 13000;
    let n_Aa_Bb = 6000;
    let n_Aa_BB = 3000;
    let n_AA_bb = 12000;
    let n_AA_Bb = 6000;
    let n_AA_BB = 5000;

    // For variant 1 (synthetic:weak_a)
    let mut hets1 = Bitmap::new();
    // Add heterozygotes (n_Aa_bb + n_Aa_Bb + n_Aa_BB)
    let het1_start = n_aa_bb + n_aa_Bb + n_aa_BB;
    let het1_end = het1_start + n_Aa_bb + n_Aa_Bb + n_Aa_BB;
    for i in het1_start..het1_end {
        hets1.add(i);
    }

    let mut alt_homs1 = Bitmap::new();
    // Add alt homozygotes (n_AA_bb + n_AA_Bb + n_AA_BB)
    let alt_hom1_start = het1_end;
    let alt_hom1_end = alt_hom1_start + n_AA_bb + n_AA_Bb + n_AA_BB;
    for i in alt_hom1_start..alt_hom1_end {
        alt_homs1.add(i);
    }

    let missings1 = Bitmap::new();
    // No missing data

    // For variant 2 (synthetic:weak_b)
    let mut hets2 = Bitmap::new();
    // Add heterozygotes for variant 2
    // First add n_aa_Bb
    let het2_start1 = n_aa_bb;
    let het2_end1 = het2_start1 + n_aa_Bb;
    for i in het2_start1..het2_end1 {
        hets2.add(i);
    }

    // Then add n_Aa_Bb
    let het2_start2 = het1_start + n_Aa_bb;
    let het2_end2 = het2_start2 + n_Aa_Bb;
    for i in het2_start2..het2_end2 {
        hets2.add(i);
    }

    // Then add n_AA_Bb
    let het2_start3 = alt_hom1_start + n_AA_bb;
    let het2_end3 = het2_start3 + n_AA_Bb;
    for i in het2_start3..het2_end3 {
        hets2.add(i);
    }

    let mut alt_homs2 = Bitmap::new();
    // Add alt homozygotes for variant 2
    // First add n_aa_BB
    let alt_hom2_start1 = het2_end1;
    let alt_hom2_end1 = alt_hom2_start1 + n_aa_BB;
    for i in alt_hom2_start1..alt_hom2_end1 {
        alt_homs2.add(i);
    }

    // Then add n_Aa_BB
    let alt_hom2_start2 = het2_end2;
    let alt_hom2_end2 = alt_hom2_start2 + n_Aa_BB;
    for i in alt_hom2_start2..alt_hom2_end2 {
        alt_homs2.add(i);
    }

    // Then add n_AA_BB
    let alt_hom2_start3 = het2_end3;
    let alt_hom2_end3 = alt_hom2_start3 + n_AA_BB;
    for i in alt_hom2_start3..alt_hom2_end3 {
        alt_homs2.add(i);
    }

    let missings2 = Bitmap::new();
    // No missing data

    let variant1 = ETXRoaringGenotype::from_bitmaps(
        "synthetic:weak_a".to_string(),
        hets1,
        alt_homs1,
        missings1,
        VariantOrientation::PROVISIONAL_PLINK,
    );

    let variant2 = ETXRoaringGenotype::from_bitmaps(
        "synthetic:weak_b".to_string(),
        hets2,
        alt_homs2,
        missings2,
        VariantOrientation::PROVISIONAL_PLINK,
    );

    let (r2, dprime) = calculate_ld_metrics(&variant1, &variant2, total_samples);

    // Weak association: low r² and D'
    let expected_r2 = 0.051;
    let expected_dprime = 0.419;
    let tolerance = 0.01;

    assert!(
        (r2 - expected_r2).abs() < tolerance,
        "r² should be approximately {}, got {}",
        expected_r2,
        r2
    );
    assert!(
        (dprime - expected_dprime).abs() < tolerance,
        "D' should be approximately {}, got {}",
        expected_dprime,
        dprime
    );
}

#[test]
fn test_ld_metrics_returns_zero_when_n_valid_below_two() {
    // Every sample is missing in both variants -> n_valid = 0 falls below the
    // two-sample guard. The kernel must short-circuit to (0.0, 0.0) rather
    // than divide by an empty support.
    let total_samples = 5;
    let v1 = make_variant("v1", [], [], 0..5);
    let v2 = make_variant("v2", [], [], 0..5);

    let (r2, dprime) = calculate_ld_metrics(&v1, &v2, total_samples);

    assert_eq!(r2, 0.0);
    assert_eq!(dprime, 0.0);
}

#[test]
fn test_ld_metrics_returns_zero_for_constant_variant() {
    // variant1 is entirely reference-homozygous (no hets, no alt_homs) so
    // var_x_n = 0 and the denom <= 0 branch must return r2 = 0.0.
    let total_samples = 100;
    let v1 = make_variant("v1", [], [], []);
    let v2 = make_variant("v2", 0..50, 50..100, []);

    let (r2, _) = calculate_ld_metrics(&v1, &v2, total_samples);

    assert_eq!(r2, 0.0);
}

#[test]
fn test_ld_metrics_dprime_zero_when_d_max_is_degenerate() {
    // Same construction as the constant-variant case: p_a = 0 collapses
    // d_max to 0.0, which is below the 1e-32 guard. The kernel must return
    // d_prime = 0.0 instead of a divide-by-zero NaN.
    let total_samples = 100;
    let v1 = make_variant("v1", [], [], []);
    let v2 = make_variant("v2", 0..50, 50..100, []);

    let (_, dprime) = calculate_ld_metrics(&v1, &v2, total_samples);

    assert_eq!(dprime, 0.0);
}

#[test]
fn test_ld_metrics_perfect_ld_caps_metrics_at_one() {
    // Identical alt-hom support with no double-heterozygotes. The unclamped
    // d/d_max evaluates to exactly 2.0, so the .min(1.0) clamp on d_prime is
    // actively exercised; r2 lands at 1.0 algebraically.
    let total_samples = 100;
    let v1 = make_variant("v1", [], 0..50, []);
    let v2 = make_variant("v2", [], 0..50, []);

    let (r2, dprime) = calculate_ld_metrics(&v1, &v2, total_samples);

    assert_eq!(r2, 1.0);
    assert_eq!(dprime, 1.0);
}

#[test]
fn test_ld_metrics_is_symmetric_in_inputs() {
    // The kernel is a function of the unordered pair {variant1, variant2}.
    // Swapping the inputs must produce bit-identical outputs.
    let total_samples = 200;
    let v1 = make_variant("v1", 0..40, 40..80, 80..90);
    let v2 = make_variant("v2", 20..60, 60..100, 95..105);

    assert_eq!(
        calculate_ld_metrics(&v1, &v2, total_samples),
        calculate_ld_metrics(&v2, &v1, total_samples),
    );
}

#[test]
fn test_ld_metrics_overlapping_missingness_preserves_perfect_ld() {
    // Identical variants whose missingness masks coincide. n_valid drops from
    // total_samples to total_samples - shared_missing, but the observed
    // dosages are still perfectly correlated; r2 and d_prime must remain at
    // 1.0. Guards the (m1, m2, m12) inclusion-exclusion math.
    let total_samples = 100;
    let v1 = make_variant("v1", [], 0..30, 30..50);
    let v2 = make_variant("v2", [], 0..30, 30..50);

    let (r2, dprime) = calculate_ld_metrics(&v1, &v2, total_samples);

    assert_eq!(r2, 1.0);
    assert_eq!(dprime, 1.0);
}

#[test]
fn test_ld_metrics_dprime_non_negative_under_repulsion() {
    // Disjoint hets across the two variants -> covariance is negative
    // (D < 0). The kernel publishes |D| / D_max, so d_prime must remain
    // non-negative regardless of LD phase.
    let total_samples = 100;
    let v1 = make_variant("v1", 0..50, [], []);
    let v2 = make_variant("v2", 50..100, [], []);

    let (_, dprime) = calculate_ld_metrics(&v1, &v2, total_samples);

    assert!(
        dprime >= 0.0,
        "d_prime must be non-negative under repulsion, got {}",
        dprime,
    );
}

#[test]
fn test_ld_metrics_invariants_under_random_inputs() {
    // Property test: for arbitrary deterministically-seeded variant pairs,
    // r2 and d_prime must lie in [0.0, 1.0]. Guards every clamp branch by
    // exposing the kernel to a broad mix of allele frequencies, missingness
    // levels, and joint distributions.
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    let mut rng = StdRng::seed_from_u64(0xD15EA5EDu64);
    let total_samples = 256u32;

    for trial in 0..32 {
        let mut v1_hets = Bitmap::new();
        let mut v1_alt = Bitmap::new();
        let mut v1_miss = Bitmap::new();
        let mut v2_hets = Bitmap::new();
        let mut v2_alt = Bitmap::new();
        let mut v2_miss = Bitmap::new();

        for sample_idx in 0..total_samples {
            let mut bucket = |hets: &mut Bitmap, alt: &mut Bitmap, miss: &mut Bitmap| {
                match rng.gen_range(0..4) {
                    0 => {} // ref-hom
                    1 => hets.add(sample_idx),
                    2 => alt.add(sample_idx),
                    _ => miss.add(sample_idx),
                }
            };
            bucket(&mut v1_hets, &mut v1_alt, &mut v1_miss);
            bucket(&mut v2_hets, &mut v2_alt, &mut v2_miss);
        }

        let v1 = ETXRoaringGenotype::from_bitmaps(
            format!("v1_trial_{trial}"),
            v1_hets,
            v1_alt,
            v1_miss,
            VariantOrientation::PROVISIONAL_PLINK,
        );
        let v2 = ETXRoaringGenotype::from_bitmaps(
            format!("v2_trial_{trial}"),
            v2_hets,
            v2_alt,
            v2_miss,
            VariantOrientation::PROVISIONAL_PLINK,
        );

        let (r2, dprime) = calculate_ld_metrics(&v1, &v2, total_samples);

        assert!(
            (0.0..=1.0).contains(&r2),
            "trial {trial}: r2 escaped [0,1]: {r2}",
        );
        assert!(
            (0.0..=1.0).contains(&dprime),
            "trial {trial}: d_prime escaped [0,1]: {dprime}",
        );
    }
}
