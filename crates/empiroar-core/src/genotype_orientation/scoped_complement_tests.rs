use super::*;
use croaring::Bitmap;

fn bits(indices: &[u32]) -> Bitmap {
    let mut bitmap = Bitmap::new();
    for &index in indices {
        bitmap.add(index);
    }
    bitmap
}

/// A flipped Tier-A row whose implicit hom-alt sits in a container the
/// analysed subset does not touch. The within-universe complement must
/// match the full-master complement on that subset, and must not paint
/// the untouched container.
#[test]
fn flipped_tier_a_complement_matches_full_master_inside_the_scope() {
    const MASTER: u32 = 1 << 17;
    let outside = (1 << 16) + 9;
    let mut stored = ETXRoaringGenotype::new("chr1:1:A:G".to_string());
    stored.hets.add(3);
    stored.encoded_homs.add(1);
    stored.missings.add(4);
    stored.set_encoded_allele_flip(true);
    let scope = bits(&[0, 1, 3, 4, 8]);

    let mut full = ETXRoaringGenotype::new(String::new());
    alt_coded_view_for_tier_a(&stored, true, MASTER, &mut full);
    let mut scoped = ETXRoaringGenotype::new(String::new());
    alt_coded_view_for_tier_a_within(&stored, true, &scope, &mut scoped);

    assert!(full.encoded_homs.contains(outside));
    assert!(!scoped.encoded_homs.contains(outside));
    let mut full_in_scope = full.encoded_homs.clone();
    full_in_scope.and_inplace(&scope);
    assert_eq!(scoped.encoded_homs, full_in_scope);
    assert!(scoped.encoded_homs.contains(0));
    assert!(scoped.encoded_homs.contains(8));
    assert!(!scoped.encoded_homs.contains(1));
    assert!(!scoped.encoded_homs.contains(3));
    assert!(!scoped.encoded_homs.contains(4));

    let mut scratch_full = ETXRoaringGenotype::new(String::new());
    let mut scratch_scoped = ETXRoaringGenotype::new(String::new());
    let full_counts =
        minor_allele_counts_for_sample_set(&stored, &scope, true, true, MASTER, &mut scratch_full);
    let scoped_counts = minor_allele_counts_for_sample_set_within(
        &stored,
        &scope,
        true,
        true,
        &scope,
        &mut scratch_scoped,
    );
    assert_eq!(scoped_counts, full_counts);
}

#[test]
fn reference_swapped_complement_stays_inside_the_scope() {
    const MASTER: u32 = 1 << 17;
    let outside = (1 << 16) + 9;
    let mut stored = ETXRoaringGenotype::new("chr1:2:A:G".to_string());
    stored.hets.add(3);
    stored.encoded_homs.add(1);
    stored.set_encoded_allele_is_alt(false);
    let scope = bits(&[0, 1, 3, 8]);

    let mut full = ETXRoaringGenotype::new(String::new());
    canonicalize_to_parquet_alt_into(&stored, false, MASTER, &mut full);
    let mut scoped = ETXRoaringGenotype::new(String::new());
    canonicalize_to_parquet_alt_within(&stored, false, &scope, &mut scoped);

    assert!(full.encoded_homs.contains(outside));
    assert!(!scoped.encoded_homs.contains(outside));
    let mut full_in_scope = full.encoded_homs.clone();
    full_in_scope.and_inplace(&scope);
    assert_eq!(scoped.encoded_homs, full_in_scope);
}
