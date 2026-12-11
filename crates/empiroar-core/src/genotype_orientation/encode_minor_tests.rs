use super::*;
use croaring::Bitmap;

#[test]
fn tie_break_keeps_alt_as_minor_no_flip() {
    let mut hets = Bitmap::new();
    hets.add(0);
    let mut alt_homs = Bitmap::new();
    alt_homs.add(1);
    let variant = ETXRoaringGenotype::from_bitmaps(
        "s".into(),
        hets,
        alt_homs,
        Bitmap::new(),
        VariantOrientation::PROVISIONAL_PLINK,
    );
    let valid = Bitmap::from_range(0..3);
    assert!(!desired_encoded_allele_flip(&variant, &valid, true));
}

#[test]
fn alt_major_site_flips_at_convert() {
    let mut alt_homs = Bitmap::new();
    alt_homs.add(0);
    alt_homs.add(1);
    alt_homs.add(2);
    let variant = ETXRoaringGenotype::from_bitmaps(
        "s".into(),
        Bitmap::new(),
        alt_homs,
        Bitmap::new(),
        VariantOrientation::PROVISIONAL_PLINK,
    );
    let valid = Bitmap::from_range(0..4);
    assert!(desired_encoded_allele_flip(&variant, &valid, true));
}

#[test]
fn idempotent_second_pass_on_tier_a() {
    let mut minor_homs = Bitmap::new();
    minor_homs.add(1);
    let variant = ETXRoaringGenotype::from_bitmaps(
        "s".into(),
        Bitmap::new(),
        minor_homs,
        Bitmap::new(),
        VariantOrientation {
            encoded_allele_is_alt: true,
            encoded_allele_flip: true,
        },
    );
    let mut out = ETXRoaringGenotype::new("s".into());
    let flip = encode_to_minor_allele_into(&variant, true, Some(true), 3, &mut out);
    assert!(flip);
    assert_eq!(out.encoded_homs.to_vec(), variant.encoded_homs.to_vec());
}

#[test]
fn all_missing_site_never_flips() {
    let variant = ETXRoaringGenotype::from_bitmaps(
        "s".into(),
        Bitmap::new(),
        Bitmap::new(),
        Bitmap::from_range(0..4),
        VariantOrientation::PROVISIONAL_PLINK,
    );
    let mut out = ETXRoaringGenotype::new("s".into());
    let flip = encode_to_minor_allele_into(&variant, true, None, 4, &mut out);
    assert!(!flip);
    assert_eq!(out.encoded_homs.to_vec(), variant.encoded_homs.to_vec());
}

#[test]
fn monomorphic_site_never_flips() {
    let mut alt_homs = Bitmap::new();
    alt_homs.add_range(0..4);
    let variant = ETXRoaringGenotype::from_bitmaps(
        "s".into(),
        Bitmap::new(),
        alt_homs,
        Bitmap::new(),
        VariantOrientation::PROVISIONAL_PLINK,
    );
    let mut out = ETXRoaringGenotype::new("s".into());
    let flip = encode_to_minor_allele_into(&variant, true, None, 4, &mut out);
    assert!(!flip);
    assert_eq!(out.encoded_homs.to_vec(), variant.encoded_homs.to_vec());
}
