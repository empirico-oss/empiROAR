use super::*;
use croaring::Bitmap;

fn variant_with(id: &str, hets: &[u32], alt_homs: &[u32], missings: &[u32]) -> ETXRoaringGenotype {
    let mut hets_bm = Bitmap::new();
    hets_bm.add_many(hets);
    let mut alt_bm = Bitmap::new();
    alt_bm.add_many(alt_homs);
    let mut miss_bm = Bitmap::new();
    miss_bm.add_many(missings);
    ETXRoaringGenotype::from_bitmaps(
        id.to_string(),
        hets_bm,
        alt_bm,
        miss_bm,
        VariantOrientation::PROVISIONAL_PLINK,
    )
}

fn all_samples(n: u32) -> Bitmap {
    Bitmap::from_range(0..n)
}

#[test]
fn rare_allele_orientation_follows_mean_dosage_inside_the_universe() {
    let universe = all_samples(4);
    let mut rare_homs = Bitmap::new();
    // One ALT hom: mean 0.5. Rare homs are that ALT hom.
    let minor = rare_allele_orientation_into(
        &mut rare_homs,
        &Bitmap::new(),
        &Bitmap::of(&[0]),
        &Bitmap::new(),
        &universe,
    );
    assert!(!minor.alt_is_major);
    assert!((minor.mean_dosage - 0.5).abs() < 1e-15);
    assert_eq!(minor.hom_dosage, 2.0);
    assert!((minor.missing_dosage - 0.5).abs() < 1e-15);
    assert!(rare_homs.contains(0));
    assert_eq!(rare_homs.cardinality(), 1);
    // Three ALT homs: mean 1.5. Rare homs are the one REF hom.
    let major = rare_allele_orientation_into(
        &mut rare_homs,
        &Bitmap::new(),
        &Bitmap::of(&[0, 1, 2]),
        &Bitmap::new(),
        &universe,
    );
    assert!(major.alt_is_major);
    assert!((major.mean_dosage - 1.5).abs() < 1e-15);
    assert!((major.missing_dosage - 0.5).abs() < 1e-15);
    assert!(rare_homs.contains(3));
    assert_eq!(rare_homs.cardinality(), 1);
    // Mean exactly 1 stays on stored ALT. An index outside the universe
    // is not a rare hom, including an ALT hom the caller did not pass in.
    let half = Bitmap::from_range(0..2);
    let equal = rare_allele_orientation_into(
        &mut rare_homs,
        &Bitmap::new(),
        &Bitmap::of(&[0, 3]),
        &Bitmap::new(),
        &half,
    );
    assert!(!equal.alt_is_major);
    assert!((equal.mean_dosage - 1.0).abs() < 1e-15);
    assert!(rare_homs.contains(0));
    assert!(!rare_homs.contains(3));
    assert!(!rare_homs.contains(2));
    assert_eq!(rare_homs.cardinality(), 1);
}

#[test]
fn fill_policy_from_dataset_metadata() {
    assert_eq!(
        DatasetGenotypeCoding::STANDARD.fill_policy(),
        MatrixFillPolicy::DirectStorage
    );
    assert_eq!(
        DatasetGenotypeCoding::from_metadata(true).fill_policy(),
        MatrixFillPolicy::OrientationAware
    );
    assert_eq!(
        DatasetGenotypeCoding::from_dataset_metadata(false, true).fill_policy(),
        MatrixFillPolicy::OrientationAware
    );
}

#[test]
fn fill_matrix_columns_for_dataset_direct_storage_aligned_block_matches_direct_fill() {
    let variants = vec![
        variant_with("v1", &[1], &[0], &[2]),
        variant_with("v2", &[2], &[], &[1]),
    ];
    let n_samples = 4;
    let coding = DatasetGenotypeCoding::STANDARD;
    assert!(!block_has_variant_needing_alt_coded_decode(
        &variants, coding
    ));

    let mut via_policy = ndarray::Array2::<f64>::zeros((n_samples, variants.len()));
    fill_matrix_columns_for_dataset(&mut via_policy, &variants, coding, n_samples as u32)
        .expect("policy dispatch");

    let mut direct = ndarray::Array2::<f64>::zeros((n_samples, variants.len()));
    fill_matrix_direct_storage(&mut direct, &variants, n_samples);

    for (lhs, rhs) in via_policy.iter().zip(direct.iter()) {
        assert!(
            (lhs - rhs).abs() < 1e-12,
            "legacy Tier-C aligned blocks must use direct densification (lhs={lhs} rhs={rhs})"
        );
    }
}

#[test]
fn direct_storage_fill_matches_orientation_aware_for_aligned_block() {
    let variants = vec![
        variant_with("v1", &[1], &[0], &[2]),
        variant_with("v2", &[2], &[], &[1]),
    ];
    let n_samples = 4;
    let mut direct = ndarray::Array2::<f64>::zeros((n_samples, variants.len()));
    fill_matrix_direct_storage(&mut direct, &variants, n_samples);

    let mut oriented = ndarray::Array2::<f64>::zeros((n_samples, variants.len()));
    fill_matrix_orientation_aware(
        &mut oriented,
        &variants,
        DatasetGenotypeCoding::STANDARD,
        n_samples as u32,
    )
    .expect("orientation fill");

    for (lhs, rhs) in direct.iter().zip(oriented.iter()) {
        assert!((lhs - rhs).abs() < 1e-12, "lhs={lhs} rhs={rhs}");
    }
}

#[test]
fn tier_b_swapped_row_needs_decode_under_standard_coding() {
    let mut swapped = variant_with("s", &[1], &[0], &[2]);
    swapped.set_encoded_allele_is_alt(false);
    assert!(variant_needs_alt_coded_decode(
        &swapped,
        DatasetGenotypeCoding::STANDARD
    ));
    assert!(!variant_needs_alt_coded_decode(
        &variant_with("a", &[1], &[0], &[2]),
        DatasetGenotypeCoding::STANDARD
    ));
}

#[test]
fn requires_alt_complement_matches_storage_truth_table() {
    let cases = [
        (false, true, false, false),
        (false, true, true, false),
        (false, false, false, true),
        (false, false, true, true),
        (true, true, false, false),
        (true, false, false, false),
        (true, true, true, true),
        (true, false, true, true),
    ];

    for (minor_allele_encoded, is_alt, flip, expected) in cases {
        let coding = DatasetGenotypeCoding::from_metadata(minor_allele_encoded);
        let mut variant = variant_with("v", &[1], &[0], &[2]);
        variant.set_orientation_fields(is_alt, flip);

        assert_eq!(
            coding.requires_alt_complement(&variant),
            expected,
            "minor_allele_encoded={minor_allele_encoded}, is_alt={is_alt}, flip={flip}"
        );
    }
}

#[test]
fn tier_b_swapped_block_uses_mixed_fill_matching_alt_coded_decode() {
    let mut swapped = variant_with("s", &[1], &[0], &[2]);
    swapped.set_encoded_allele_is_alt(false);
    let aligned = variant_with("a", &[2], &[], &[1]);
    let variants = vec![aligned, swapped];
    let n_samples = 4;
    let coding = DatasetGenotypeCoding::STANDARD;

    let mut naive = ndarray::Array2::<f64>::zeros((n_samples, variants.len()));
    fill_matrix_direct_storage(&mut naive, &variants, n_samples);

    let mut mixed = ndarray::Array2::<f64>::zeros((n_samples, variants.len()));
    fill_matrix_columns_for_dataset(&mut mixed, &variants, coding, n_samples as u32)
        .expect("mixed fill");

    assert!(
        (naive[(0, 1)] - mixed[(0, 1)]).abs() > 1e-12,
        "direct storage must mis-fill swapped Tier-B column"
    );
    assert!(
        (naive[(0, 0)] - mixed[(0, 0)]).abs() < 1e-12,
        "aligned column should match between direct and mixed fill"
    );

    let valid = all_samples(n_samples as u32);
    let mut scratch = ETXRoaringGenotype::new(String::new());
    for (col, variant) in variants.iter().enumerate() {
        let parquet_alt = coding
            .alt_coded_for_analysis(variant, n_samples as u32, &mut scratch)
            .expect("decode");
        let mean = mean_alt_coded_dosage_parquet_alt(parquet_alt, &valid);
        for sample in 0..n_samples as u32 {
            let expected = resolve_alt_dosage_parquet_alt(parquet_alt, sample, mean);
            assert!(
                (mixed[(sample as usize, col)] - expected).abs() < 1e-12,
                "col {col} sample {sample}"
            );
        }
    }
}

fn assert_dosages(dosages: impl Fn(u32) -> f64, golden: &[(u32, f64)], context: &str) {
    for &(sample, expected) in golden {
        let got = dosages(sample);
        assert!(
            (got - expected).abs() < 1e-12,
            "{context}: sample {sample} got {got}, expected {expected}"
        );
    }
}

/// alt_major fixture: het@3, hom-alt@{1,2}, hom-ref@0.
const ALT_MAJOR_GOLDEN: &[(u32, f64)] = &[(0, 0.0), (1, 2.0), (2, 2.0), (3, 1.0)];

/// MAC-tie fixture: het@0, hom-alt@1, hom-ref@2.
const ALT_TIE_GOLDEN: &[(u32, f64)] = &[(0, 1.0), (1, 2.0), (2, 0.0)];

/// Swapped four-sample fixture: ref-hom@0, het@1, missing@2 (mean 1.0), hom-alt@3.
const SWAPPED_FOUR_SAMPLE_GOLDEN: &[(u32, f64)] = &[(0, 0.0), (1, 1.0), (2, 1.0), (3, 2.0)];

/// Aligned three-sample fixture: hom-alt@0, het@1, missing@2 (mean 1.5).
const ALIGNED_THREE_SAMPLE_GOLDEN: &[(u32, f64)] = &[(0, 2.0), (1, 1.0), (2, 1.5)];

/// Swapped three-sample canonical fixture: ref-hom@0, het@1, hom-alt@2.
const SWAPPED_THREE_SAMPLE_GOLDEN: &[(u32, f64)] = &[(0, 0.0), (1, 1.0), (2, 2.0)];

fn encode_tier_a(source: &ETXRoaringGenotype, master_n_samples: u32) -> (ETXRoaringGenotype, bool) {
    let mut encoded = ETXRoaringGenotype::new(source.variant_id.clone());
    let flip = encode_to_minor_allele_into(source, true, None, master_n_samples, &mut encoded);
    encoded.set_encoded_allele_flip(flip);
    (encoded, flip)
}

#[test]
fn aligned_counts_match_naive() {
    let v = variant_with("s", &[1], &[0], &[2]);
    let valid = all_samples(3);
    let (n_het, n_hom_alt, n_hom_ref) = orientation_aware_counts(&v, &valid, true);
    assert_eq!((n_het, n_hom_alt, n_hom_ref), (1, 1, 0));
}

#[test]
fn swapped_counts_swap_hom_classes() {
    // Stored: alt_homs={0} are REF homs; het={1}; missing={2}; sample 3 is ALT hom
    let v = variant_with("s", &[1], &[0], &[2]);
    let valid = all_samples(4);
    let (n_het, n_hom_alt, n_hom_ref) = orientation_aware_counts(&v, &valid, false);
    assert_eq!((n_het, n_hom_alt, n_hom_ref), (1, 1, 1));
}

#[test]
fn swapped_mean_pairs_with_aligned_complement() {
    let aligned = variant_with("a", &[1, 3], &[0], &[4]);
    let swapped = variant_with("s", &[1, 3], &[0], &[4]);
    let valid = all_samples(5);
    let mean_aligned = mean_alt_coded_dosage(&aligned, &valid, true);
    let mean_swapped = mean_alt_coded_dosage(&swapped, &valid, false);
    assert!((mean_aligned + mean_swapped - 2.0).abs() < 1e-12);
}

#[test]
fn tier3_round_trip_matches_tier2_on_non_missing() {
    let mut swapped = variant_with("s", &[1], &[0], &[]);
    swapped.set_encoded_allele_is_alt(false);
    let valid = all_samples(3);
    let mean = mean_alt_coded_dosage(&swapped, &valid, false);
    let mut canonical = ETXRoaringGenotype::new("s".to_string());
    canonicalize_to_parquet_alt_into(&swapped, false, 3, &mut canonical);
    for sample in 0..3u32 {
        let tier2 = resolve_alt_dosage(OrientedGenotype::from_storage(&swapped), sample, mean);
        let after = resolve_alt_dosage_parquet_alt(
            ParquetAltCoded::new_unchecked(&canonical),
            sample,
            mean,
        );
        assert!((tier2 - after).abs() < 1e-12, "sample {sample}");
    }
}

#[test]
fn fill_sparse_decoded_matches_oriented_dosage() {
    let swapped = variant_with("s", &[1], &[0], &[2]);
    let mut scratch = ETXRoaringGenotype::new("s".into());
    let parquet_alt = DatasetGenotypeCoding::STANDARD
        .alt_coded_for_analysis(&swapped, 4, &mut scratch)
        .expect("decode");
    let valid = all_samples(4);
    let mean = mean_alt_coded_dosage_parquet_alt(parquet_alt, &valid);
    let mut dense = ndarray::Array1::<f64>::zeros(4);
    fill_alt_coded_column_sparse(&mut dense.view_mut(), parquet_alt, 4);
    for sample in 0..4u32 {
        assert!(
            (dense[sample as usize] - resolve_alt_dosage_parquet_alt(parquet_alt, sample, mean))
                .abs()
                < 1e-12
        );
    }
}

#[test]
fn alt_coded_variant_for_analysis_aligned_zero_copy() {
    let aligned = variant_with("s", &[1], &[0], &[2]);
    let mut scratch = ETXRoaringGenotype::new("s".into());
    let decoded =
        alt_coded_variant_for_analysis(&aligned, DatasetGenotypeCoding::STANDARD, 3, &mut scratch);
    assert!(std::ptr::eq(decoded, &aligned));
    let valid = all_samples(3);
    let mean = mean_alt_coded_dosage(decoded, &valid, true);
    let parquet_alt = ParquetAltCoded::new_unchecked(decoded);
    assert_dosages(
        |sample| resolve_alt_dosage_parquet_alt(parquet_alt, sample, mean),
        ALIGNED_THREE_SAMPLE_GOLDEN,
        "aligned zero-copy",
    );
}

#[test]
fn alt_coded_variant_for_analysis_swapped_canonicalizes() {
    let mut swapped = variant_with("s", &[1], &[0], &[]);
    swapped.set_encoded_allele_is_alt(false);
    let mut scratch = ETXRoaringGenotype::new("s".into());
    let decoded =
        alt_coded_variant_for_analysis(&swapped, DatasetGenotypeCoding::STANDARD, 3, &mut scratch);
    assert!(!std::ptr::eq(decoded, &swapped));
    assert_ne!(
        swapped.encoded_homs.to_vec(),
        decoded.encoded_homs.to_vec(),
        "canonical encoded_homs must differ from swapped storage"
    );
    assert!(
        swapped.encoded_homs.contains(0),
        "swapped storage keeps ref hom in encoded_homs slot"
    );
    assert!(
        !decoded.encoded_homs.contains(0),
        "canonical view must not mark ref hom sample as hom-alt"
    );
    assert!(
        decoded.encoded_homs.contains(2),
        "canonical view must mark complement alt hom sample"
    );
    let valid = all_samples(3);
    let mean = mean_alt_coded_dosage(decoded, &valid, true);
    let parquet_alt = ParquetAltCoded::new_unchecked(decoded);
    assert_dosages(
        |sample| resolve_alt_dosage_parquet_alt(parquet_alt, sample, mean),
        SWAPPED_THREE_SAMPLE_GOLDEN,
        "swapped canonical",
    );
}

#[test]
fn alt_coded_for_analysis_swapped_decodes_to_golden_dosages() {
    let mut swapped = variant_with("s", &[1], &[0], &[2]);
    swapped.set_encoded_allele_is_alt(false);
    let mut scratch = ETXRoaringGenotype::new("s".into());
    let parquet_alt = DatasetGenotypeCoding::STANDARD
        .alt_coded_for_analysis(&swapped, 4, &mut scratch)
        .expect("decode");
    assert!(!std::ptr::eq(parquet_alt.genotype(), &swapped));
    let mean = 1.0;
    assert_dosages(
        |sample| resolve_alt_dosage_parquet_alt(parquet_alt, sample, mean),
        SWAPPED_FOUR_SAMPLE_GOLDEN,
        "decoded swapped golden dosages",
    );
}

#[test]
fn alt_coded_variant_for_analysis_tier_a_flip_decodes_storage() {
    let alt_major = variant_with("s", &[3], &[1, 2], &[]);
    let valid = all_samples(4);
    let (encoded, flip) = encode_tier_a(&alt_major, 4);
    assert!(flip);

    let mut scratch = ETXRoaringGenotype::new("s".into());
    let decoded = alt_coded_variant_for_analysis(
        &encoded,
        DatasetGenotypeCoding::from_metadata(true),
        4,
        &mut scratch,
    );
    assert!(!std::ptr::eq(decoded, &encoded));
    assert_ne!(
        encoded.encoded_homs.to_vec(),
        decoded.encoded_homs.to_vec(),
        "flip storage bitmaps must differ from decoded alt-hom bitmaps"
    );
    assert_eq!(
        decoded.encoded_homs.to_vec(),
        alt_major.encoded_homs.to_vec(),
        "decoded alt-hom bitmaps must match pre-encode source"
    );
    let undecoded_counts = orientation_aware_counts(&encoded, &valid, true);
    let source_counts = orientation_aware_counts(&alt_major, &valid, true);
    assert_ne!(
        undecoded_counts, source_counts,
        "undecoded flip storage must mis-count vs parquet-alt source"
    );
    let mean = mean_alt_coded_dosage(decoded, &valid, true);
    let parquet_alt = ParquetAltCoded::new_unchecked(decoded);
    assert_dosages(
        |sample| resolve_alt_dosage_parquet_alt(parquet_alt, sample, mean),
        ALT_MAJOR_GOLDEN,
        "tier-a flip decode",
    );
}

#[test]
fn alt_coded_variant_for_analysis_tier_a_no_flip_matches_source_bitmaps() {
    let alt_tie = variant_with("s", &[0], &[1], &[]);
    let valid = all_samples(3);
    let (encoded, flip) = encode_tier_a(&alt_tie, 3);
    assert!(!flip);

    let mut scratch = ETXRoaringGenotype::new("s".into());
    let decoded = alt_coded_variant_for_analysis(
        &encoded,
        DatasetGenotypeCoding::from_metadata(true),
        3,
        &mut scratch,
    );
    assert!(
        std::ptr::eq(decoded, &encoded),
        "tier-A no-flip must borrow storage bitmaps"
    );
    assert_eq!(
        decoded.encoded_homs.to_vec(),
        alt_tie.encoded_homs.to_vec(),
        "no-flip decode must recover source alt-hom bitmaps"
    );
    let mean = mean_alt_coded_dosage(decoded, &valid, true);
    let parquet_alt = ParquetAltCoded::new_unchecked(decoded);
    assert_dosages(
        |sample| resolve_alt_dosage_parquet_alt(parquet_alt, sample, mean),
        ALT_TIE_GOLDEN,
        "tier-a no-flip decode",
    );
}

#[test]
fn alt_coded_variant_for_analysis_decodes_all_tier_a_orientation_states() {
    let cases = [
        (
            "is_alt=true, flip=false",
            true,
            false,
            variant_with("alt-minor-aligned", &[1], &[0], &[]),
            vec![0],
            (1, 1, 2),
        ),
        (
            "is_alt=true, flip=true",
            true,
            true,
            variant_with("ref-minor-aligned", &[1], &[2, 3], &[]),
            vec![2, 3],
            (1, 2, 1),
        ),
        (
            "is_alt=false, flip=false",
            false,
            false,
            variant_with("alt-minor-swapped", &[1], &[2, 3], &[]),
            vec![0],
            (1, 1, 2),
        ),
        (
            "is_alt=false, flip=true",
            false,
            true,
            variant_with("ref-minor-swapped", &[1], &[0], &[]),
            vec![2, 3],
            (1, 2, 1),
        ),
    ];
    let valid = all_samples(4);

    for (context, encoded_allele_is_alt, expected_flip, mut source, alt_homs, counts) in cases {
        source.set_orientation_fields(encoded_allele_is_alt, false);
        let mut encoded = ETXRoaringGenotype::new(source.variant_id.clone());
        let flip =
            encode_to_minor_allele_into(&source, encoded_allele_is_alt, None, 4, &mut encoded);
        encoded.set_encoded_allele_flip(flip);
        assert_eq!(flip, expected_flip, "{context}");
        assert_eq!(encoded.encoded_allele_is_alt(), encoded_allele_is_alt);
        assert_eq!(encoded.encoded_allele_flip(), expected_flip);

        let mut scratch = ETXRoaringGenotype::new(source.variant_id.clone());
        let decoded = alt_coded_variant_for_analysis(
            &encoded,
            DatasetGenotypeCoding::from_metadata(true),
            4,
            &mut scratch,
        );
        assert_eq!(decoded.encoded_homs.to_vec(), alt_homs, "{context}");
        assert_eq!(
            orientation_aware_counts(decoded, &valid, true),
            counts,
            "{context}"
        );
    }
}

#[test]
fn into_alt_coded_for_analysis_normalizes_tier_a_false_false_orientation() {
    let mut source = variant_with("alt-minor-swapped", &[1], &[2, 3], &[]);
    source.set_orientation_fields(false, false);
    let mut encoded = ETXRoaringGenotype::new(source.variant_id.clone());
    let flip = encode_to_minor_allele_into(&source, false, None, 4, &mut encoded);
    encoded.set_encoded_allele_flip(flip);
    assert!(!encoded.encoded_allele_is_alt());
    assert!(!flip);

    let decoded = DatasetGenotypeCoding::from_metadata(true)
        .into_alt_coded_for_analysis(encoded, 4)
        .expect("decode valid Tier-A row");

    assert_eq!(decoded.genotype().encoded_homs.to_vec(), vec![0]);
    assert!(decoded.genotype().encoded_allele_is_alt());
    assert!(!decoded.genotype().encoded_allele_flip());
}

#[test]
fn alt_coded_for_analysis_tier_a_matches_golden_dosages() {
    let alt_major = variant_with("s", &[3], &[1, 2], &[]);
    let (encoded, flip) = encode_tier_a(&alt_major, 4);
    assert!(flip);

    let mut scratch = ETXRoaringGenotype::new("s".into());
    let parquet_alt = DatasetGenotypeCoding::from_metadata(true)
        .alt_coded_for_analysis(&encoded, 4, &mut scratch)
        .expect("tier-A decode");
    assert!(!std::ptr::eq(parquet_alt.genotype(), &encoded));

    let mean = 1.25;
    assert_dosages(
        |sample| resolve_alt_dosage_parquet_alt(parquet_alt, sample, mean),
        ALT_MAJOR_GOLDEN,
        "decoded tier-a",
    );
}

#[test]
fn alt_coded_for_analysis_aligned_zero_copy() {
    let aligned = variant_with("s", &[1], &[0], &[2]);
    let mut scratch = ETXRoaringGenotype::new("s".into());
    let parquet_alt = DatasetGenotypeCoding::STANDARD
        .alt_coded_for_analysis(&aligned, 3, &mut scratch)
        .expect("aligned decode");
    assert!(std::ptr::eq(parquet_alt.genotype(), &aligned));
    let mean = mean_alt_coded_dosage_parquet_alt(parquet_alt, &all_samples(3));
    assert_dosages(
        |sample| resolve_alt_dosage_parquet_alt(parquet_alt, sample, mean),
        ALIGNED_THREE_SAMPLE_GOLDEN,
        "aligned zero-copy decode",
    );
}

#[test]
fn fill_for_dataset_swapped_tier_b_matches_golden_dosages() {
    let mut swapped = variant_with("s", &[1], &[0], &[2]);
    swapped.set_encoded_allele_is_alt(false);

    let mut scratch = ETXRoaringGenotype::new("s".into());
    let mut column = ndarray::Array1::<f64>::zeros(4);
    fill_alt_coded_column_decoded(
        &mut column.view_mut(),
        &swapped,
        4,
        DatasetGenotypeCoding::STANDARD,
        4,
        &mut scratch,
    )
    .expect("aligned swapped fill");

    assert_dosages(
        |sample| column[sample as usize],
        SWAPPED_FOUR_SAMPLE_GOLDEN,
        "fill swapped tier-b",
    );
}

#[test]
fn fill_for_dataset_tier_a_wrong_minor_flag_is_rejected() {
    let alt_major = variant_with("s", &[3], &[1, 2], &[]);
    let (encoded, flip) = encode_tier_a(&alt_major, 4);
    assert!(flip);

    let mut scratch = ETXRoaringGenotype::new("s".into());
    let mut correct = ndarray::Array1::<f64>::zeros(4);
    fill_alt_coded_column_decoded(
        &mut correct.view_mut(),
        &encoded,
        4,
        DatasetGenotypeCoding::from_metadata(true),
        4,
        &mut scratch,
    )
    .expect("tier-a correct fill");

    let mut wrong = ndarray::Array1::<f64>::zeros(4);
    let err = fill_alt_coded_column_decoded(
        &mut wrong.view_mut(),
        &encoded,
        4,
        DatasetGenotypeCoding::STANDARD,
        4,
        &mut scratch,
    )
    .expect_err("tier-a fill must reject standard coding on flipped storage");
    assert!(err.encoded_allele_flip);

    assert_dosages(
        |sample| correct[sample as usize],
        ALT_MAJOR_GOLDEN,
        "tier-a correct path",
    );
}

#[test]
fn fill_for_dataset_decodes_tier_a_alt_major_flip() {
    let alt_major = variant_with("s", &[3], &[1, 2], &[]);
    let (encoded, flip) = encode_tier_a(&alt_major, 4);
    assert!(flip);

    let mut scratch = ETXRoaringGenotype::new("s".into());
    let mut column = ndarray::Array1::<f64>::zeros(4);
    fill_alt_coded_column_decoded(
        &mut column.view_mut(),
        &encoded,
        4,
        DatasetGenotypeCoding::from_metadata(true),
        4,
        &mut scratch,
    )
    .expect("tier-a flip fill");

    assert_dosages(
        |sample| column[sample as usize],
        ALT_MAJOR_GOLDEN,
        "fill tier-a flip",
    );
}

#[test]
fn validate_variant_rejects_tier_a_flip_without_minor_encoding() {
    let alt_major = variant_with("s", &[3], &[1, 2], &[]);
    let (encoded, flip) = encode_tier_a(&alt_major, 4);
    assert!(flip);

    let standard = DatasetGenotypeCoding::STANDARD;
    let err = standard.validate_variant(&encoded).unwrap_err();
    assert_eq!(err.variant_id, "s");
    assert!(err.encoded_allele_flip);
    assert!(!err.minor_allele_encoded);

    assert!(DatasetGenotypeCoding::from_metadata(true)
        .validate_variant(&encoded)
        .is_ok());
}

#[test]
fn audit_variant_block_rejects_tier_a_flip_in_standard_dataset() {
    let alt_major = variant_with("s", &[3], &[1, 2], &[]);
    let (encoded, flip) = encode_tier_a(&alt_major, 4);
    assert!(flip);

    let err = DatasetGenotypeCoding::STANDARD
        .audit_variant_block(std::slice::from_ref(&encoded))
        .unwrap_err();
    assert!(err.encoded_allele_flip);
    assert!(DatasetGenotypeCoding::from_metadata(true)
        .audit_variant_block(std::slice::from_ref(&encoded))
        .is_ok());
}

#[test]
fn fill_rejects_tier_a_flip_without_minor_encoding() {
    let alt_major = variant_with("s", &[3], &[1, 2], &[]);
    let (encoded, flip) = encode_tier_a(&alt_major, 4);
    assert!(flip);

    let mut scratch = ETXRoaringGenotype::new("s".into());
    let mut column = ndarray::Array1::<f64>::zeros(4);
    let err = fill_alt_coded_column_decoded(
        &mut column.view_mut(),
        &encoded,
        4,
        DatasetGenotypeCoding::STANDARD,
        4,
        &mut scratch,
    )
    .unwrap_err();
    assert!(err.encoded_allele_flip);
}

#[test]
fn alt_coded_for_analysis_rejects_tier_a_flip_metadata_mismatch() {
    let alt_major = variant_with("s", &[3], &[1, 2], &[]);
    let (encoded, flip) = encode_tier_a(&alt_major, 4);
    assert!(flip);

    let mut scratch = ETXRoaringGenotype::new("s".into());
    let err = DatasetGenotypeCoding::STANDARD
        .alt_coded_for_analysis(&encoded, 4, &mut scratch)
        .unwrap_err();
    assert!(err.encoded_allele_flip);
}
