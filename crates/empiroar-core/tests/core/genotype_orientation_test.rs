//! Falsifiable tests for the parquet-ALT orientation layer: the small
//! orientation accessors/views and the dense matrix-fill kernels, including
//! the rayon parallel path that only fires on large blocks.

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{
    fill_matrix_columns_for_dataset, DatasetGenotypeCoding, OrientationMismatch, OrientedGenotype,
    OrientedGenotypeOwned, VariantOrientation,
};

fn bitmap_from(samples: impl IntoIterator<Item = u32>) -> Bitmap {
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
        bitmap_from(hets),
        bitmap_from(alt_homs),
        bitmap_from(missings),
        VariantOrientation::PROVISIONAL_PLINK,
    )
}

// --- VariantOrientation / OrientedGenotype accessors ---

#[test]
fn provisional_plink_is_alt_coded_without_flip() {
    // The provisional PLINK decode labels A1 as parquet ALT: is_alt=true,
    // flip=false. Both the const and the constructor must agree.
    let orientation = VariantOrientation::provisional_plink();
    assert!(orientation.encoded_allele_is_alt);
    assert!(!orientation.encoded_allele_flip);
    assert_eq!(orientation, VariantOrientation::PROVISIONAL_PLINK);
}

#[test]
fn genotype_set_orientation_round_trips_through_accessors() {
    // set_orientation must write both flag fields so that a subsequent
    // orientation() read reconstructs the exact VariantOrientation supplied.
    let mut genotype = make_variant("v", [0u32], [1u32], []);
    let swapped = VariantOrientation::from_parquet_columns(false, true);
    genotype.set_orientation(swapped);

    assert_eq!(genotype.orientation(), swapped);
    assert!(!genotype.encoded_allele_is_alt());
    assert!(genotype.encoded_allele_flip());
}

#[test]
fn oriented_views_expose_the_underlying_orientation() {
    // OrientedGenotype (borrowed) and OrientedGenotypeOwned must report the
    // genotype's orientation verbatim, and the borrowed view must alias the
    // same genotype (matching variant_id proves identity).
    let mut genotype = make_variant("chr1:10:A:T", [2u32], [], []);
    let orientation = VariantOrientation::from_parquet_columns(false, false);
    genotype.set_orientation(orientation);

    let borrowed = OrientedGenotype::from_storage(&genotype);
    assert_eq!(borrowed.orientation(), orientation);
    assert!(!borrowed.encoded_allele_is_alt());
    assert_eq!(borrowed.genotype().variant_id, "chr1:10:A:T");

    let owned = OrientedGenotypeOwned::new(genotype);
    assert_eq!(owned.orientation(), orientation);

    // `as_ref` and the `From` conversion must both yield a view onto the same
    // owned genotype with the same orientation.
    let via_as_ref = owned.as_ref();
    let via_from: OrientedGenotype<'_> = (&owned).into();
    assert_eq!(via_as_ref.orientation(), orientation);
    assert_eq!(via_from.orientation(), orientation);
    assert_eq!(via_from.genotype().variant_id, "chr1:10:A:T");
}

#[test]
fn dataset_coding_reference_used_accessor_reflects_constructor() {
    // reference_used() must surface the flag set by from_dataset_metadata and
    // stay false for the from_metadata / STANDARD constructors.
    let ref_used = DatasetGenotypeCoding::from_dataset_metadata(false, true);
    assert!(ref_used.reference_used());
    assert!(!ref_used.minor_allele_encoded());

    assert!(!DatasetGenotypeCoding::from_metadata(true).reference_used());
    assert!(!DatasetGenotypeCoding::STANDARD.reference_used());
}

#[test]
fn orientation_mismatch_display_names_expected_and_found() {
    // The Display impl feeds operator-facing error logs; it must print both the
    // expected and the found orientation flags for the offending variant.
    let genotype = {
        let mut g = make_variant("chr2:99:G:C", [0u32], [], []);
        g.set_orientation(VariantOrientation::from_parquet_columns(false, false));
        g
    };
    let expected = VariantOrientation::from_parquet_columns(true, false);
    let mismatch = OrientationMismatch::between("chr2:99:G:C", expected, &genotype);

    let rendered = mismatch.to_string();
    assert!(rendered.contains("chr2:99:G:C"), "got: {rendered}");
    assert!(
        rendered.contains("expected is_alt=true flip=false"),
        "got: {rendered}"
    );
    assert!(
        rendered.contains("found is_alt=false flip=false"),
        "got: {rendered}"
    );
}

// --- Dense matrix fill: oracle + parallel-path coverage ---

/// Independent oracle for the parquet-ALT dosage of one aligned (is_alt=true,
/// no flip) variant on a STANDARD dataset: het->1, alt_hom->2, missing->mean,
/// ref-hom->0, where mean = (2*n_alt_hom + n_het) / n_non_missing.
fn expected_direct_storage_column(variant: &ETXRoaringGenotype, n_samples: usize) -> Vec<f64> {
    let n_alt_hom = variant.encoded_homs.cardinality() as f64;
    let n_het = variant.hets.cardinality() as f64;
    let n_missing = variant.missings.cardinality() as usize;
    let n_non_missing = n_samples.saturating_sub(n_missing);
    let mean = if n_non_missing > 0 {
        (2.0 * n_alt_hom + n_het) / n_non_missing as f64
    } else {
        0.0
    };

    let mut col = vec![0.0f64; n_samples];
    for s in variant.hets.iter() {
        col[s as usize] = 1.0;
    }
    for s in variant.encoded_homs.iter() {
        col[s as usize] = 2.0;
    }
    for s in variant.missings.iter() {
        col[s as usize] = mean;
    }
    col
}

/// Build a deterministic block of aligned variants sized to exceed the
/// `n_samples >= 10_000 && variants.len() >= 128` parallel threshold, so the
/// rayon `.for_each` closure in `fill_matrix_direct_storage` actually runs.
fn deterministic_block(n_samples: u32, n_variants: usize) -> Vec<ETXRoaringGenotype> {
    (0..n_variants)
        .map(|v| {
            let v = v as u32;
            // Spread hets / alt-homs / missings deterministically per variant so
            // columns differ and the oracle exercises every bucket.
            let hets = (0..n_samples).filter(move |s| s % 7 == v % 7 && s % 3 == 0);
            let alt_homs = (0..n_samples).filter(move |s| s % 11 == v % 11 && s % 3 == 1);
            let missings = (0..n_samples).filter(move |s| s % 13 == v % 13 && s % 3 == 2);
            make_variant(&format!("chr1:{v}:A:T"), hets, alt_homs, missings)
        })
        .collect()
}

#[test]
fn fill_matrix_direct_storage_parallel_matches_dosage_oracle() {
    // 10_000 samples x 128 variants trips the parallel path in
    // fill_matrix_direct_storage. Every column must match the independent
    // dosage oracle exactly, proving the parallel closure computes the same
    // 0/1/2/mean layout as the serial fallback.
    let n_samples: u32 = 10_000;
    let n_variants = 128;
    let variants = deterministic_block(n_samples, n_variants);

    let mut matrix = ndarray::Array2::<f64>::zeros((n_samples as usize, n_variants));
    fill_matrix_columns_for_dataset(
        &mut matrix,
        &variants,
        DatasetGenotypeCoding::STANDARD,
        n_samples,
    )
    .expect("aligned STANDARD block must fill without coding mismatch");

    for (col_idx, variant) in variants.iter().enumerate() {
        let expected = expected_direct_storage_column(variant, n_samples as usize);
        let actual = matrix.column(col_idx);
        assert_eq!(
            actual.to_vec(),
            expected,
            "column {col_idx} dosage mismatch under parallel fill"
        );
    }
}

/// Fill a large (parallel-path) block in one call, then fill each variant
/// individually as a single-variant block. A 1-variant block is below the
/// 128-variant parallel threshold, so it always runs the serial fill; the
/// per-column result is therefore an independent serial oracle for the
/// parallel path, whatever the fill policy. Every column must match.
fn assert_parallel_matches_serial_per_variant(
    variants: &[ETXRoaringGenotype],
    coding: DatasetGenotypeCoding,
    n_samples: u32,
) {
    let n = n_samples as usize;
    assert!(
        n >= 10_000 && variants.len() >= 128,
        "must trip parallel path"
    );

    let mut parallel = ndarray::Array2::<f64>::zeros((n, variants.len()));
    fill_matrix_columns_for_dataset(&mut parallel, variants, coding, n_samples)
        .expect("parallel block fill must succeed");

    for (col_idx, variant) in variants.iter().enumerate() {
        let single = std::slice::from_ref(variant);
        let mut serial = ndarray::Array2::<f64>::zeros((n, 1));
        fill_matrix_columns_for_dataset(&mut serial, single, coding, n_samples)
            .expect("single-variant serial fill must succeed");
        assert_eq!(
            parallel.column(col_idx).to_vec(),
            serial.column(0).to_vec(),
            "column {col_idx} differs between parallel and serial fill"
        );
    }
}

#[test]
fn fill_matrix_orientation_aware_parallel_matches_serial() {
    // minor_allele_encoded=true selects the OrientationAware policy, whose
    // parallel closure decodes each column through per-thread scratch. The
    // block audit is a no-op for minor-encoded datasets, so plain aligned
    // variants exercise the decode-and-fill closure.
    let n_samples: u32 = 10_000;
    let variants = deterministic_block(n_samples, 128);
    assert_parallel_matches_serial_per_variant(
        &variants,
        DatasetGenotypeCoding::from_metadata(true),
        n_samples,
    );
}

#[test]
fn fill_matrix_block_mixed_parallel_matches_serial() {
    // A STANDARD (DirectStorage) dataset that nonetheless contains
    // reference-swapped rows (encoded_allele_is_alt=false, no flip) routes
    // through fill_matrix_block_mixed, whose parallel closure decodes swapped
    // columns and direct-fills aligned ones. Alternate swapped/aligned rows so
    // both closure branches run.
    let n_samples: u32 = 10_000;
    let n_variants = 128;
    let variants: Vec<ETXRoaringGenotype> = (0..n_variants)
        .map(|v| {
            let vu = v as u32;
            let hets = (0..n_samples).filter(move |s| s % 5 == vu % 5 && s % 3 == 0);
            let alt_homs = (0..n_samples).filter(move |s| s % 9 == vu % 9 && s % 3 == 1);
            let missings = (0..n_samples).filter(move |s| s % 17 == vu % 17 && s % 3 == 2);
            let mut g = make_variant(&format!("chr1:{vu}:A:T"), hets, alt_homs, missings);
            // Every other variant is reference-swapped so the block needs the
            // mixed decode path; swapped rows carry no flip so they pass the
            // STANDARD coding audit.
            if v % 2 == 0 {
                g.set_orientation(VariantOrientation::from_parquet_columns(false, false));
            }
            g
        })
        .collect();

    assert_parallel_matches_serial_per_variant(
        &variants,
        DatasetGenotypeCoding::STANDARD,
        n_samples,
    );
}
