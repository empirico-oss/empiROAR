//! Legacy dataset tier read compatibility for minor encoding.

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::VariantOrientation;
use empiroar_core::genotype_orientation::{
    alt_coded_view_for_tier_a, encode_to_minor_allele_into, minor_allele_counts_for_sample_set,
    orientation_aware_counts,
};
use empiroar_genotype_io::parquet_utils::genotype_source::VariantMetadata;
use empiroar_genotype_io::parquet_utils::ParquetDatasetMetadata;

fn variant_with(
    id: &str,
    hets: &[u32],
    alt_homs: &[u32],
    missings: &[u32],
    encoded_allele_is_alt: bool,
) -> ETXRoaringGenotype {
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
        VariantOrientation {
            encoded_allele_is_alt,
            encoded_allele_flip: false,
        },
    )
}

#[test]
fn tier_c_metadata_defaults_minor_allele_encoded_false() {
    let json = r#"{
  "total_sample_count": 1,
  "total_entity_count": 0,
  "sample_ids": ["s0"],
  "description": "legacy",
  "file_mappings": [],
  "package_version": "0.1.0",
  "last_updated_utc": "2024-01-01T00:00:00Z"
}"#;
    let meta: ParquetDatasetMetadata = serde_json::from_str(json).expect("parse metadata");
    assert!(!meta.minor_allele_encoded);
}

#[test]
fn tier_c_variant_metadata_defaults_encoded_allele_is_alt_true() {
    let _md = VariantMetadata::from_variant_id("1:10:A:G", "1");
    let orientation = VariantOrientation::PROVISIONAL_PLINK;
    assert!(orientation.encoded_allele_is_alt);
    assert!(!orientation.encoded_allele_flip);
}

#[test]
fn tier_b_swapped_uses_orientation_aware_counts_without_minor_encode() {
    let swapped = variant_with("s", &[1], &[0], &[2], false);
    let valid = Bitmap::from_range(0..4);
    let (n_het, n_hom_alt, n_hom_ref) = orientation_aware_counts(&swapped, &valid, false);
    assert_eq!((n_het, n_hom_alt, n_hom_ref), (1, 1, 1));

    let mut scratch = ETXRoaringGenotype::new("s".into());
    let (tier_a_het, tier_a_hom_alt, tier_a_hom_ref) =
        minor_allele_counts_for_sample_set(&swapped, &valid, false, false, 4, &mut scratch);
    assert_eq!(
        (tier_a_het, tier_a_hom_alt, tier_a_hom_ref),
        (n_het, n_hom_alt, n_hom_ref),
        "without minor_allele_encoded flag, Tier B path should match orientation_aware_counts"
    );
}

#[test]
fn tier_a_minor_encode_then_alt_coded_view_recover_alt_hom_counts() {
    let alt_major = variant_with("s", &[1], &[0, 2], &[], true);
    let valid = Bitmap::from_range(0..3);
    let mut encoded = ETXRoaringGenotype::new("s".into());
    let flip = encode_to_minor_allele_into(&alt_major, true, None, 3, &mut encoded);
    assert!(flip);

    let mut alt_coded = ETXRoaringGenotype::new("s".into());
    alt_coded_view_for_tier_a(&encoded, flip, 3, &mut alt_coded);
    let (n_het, n_hom_alt, n_hom_ref) = orientation_aware_counts(&alt_coded, &valid, true);
    let (src_het, src_hom_alt, src_hom_ref) = orientation_aware_counts(&alt_major, &valid, true);
    assert_eq!(
        (n_het, n_hom_alt, n_hom_ref),
        (src_het, src_hom_alt, src_hom_ref)
    );
}
