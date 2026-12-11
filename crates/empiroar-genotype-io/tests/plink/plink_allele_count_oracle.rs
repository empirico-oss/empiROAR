//! Allele-class oracle for the no-reference PLINK bed decoder.
//!
//! `convert_plink_data_into_etx_roaring_genotypes` consumes the bed payload
//! after the 3-byte magic header, so these bytes are payload only. Codes are
//! the decoder's actual match arms, which also match export
//! (`encode_variant_to_plink_bytes_into`):
//!
//! - `0b00` hom A1 → `encoded_homs` (no-reference treats A1 as ALT)
//! - `0b10` het → `hets`
//! - `0b01` missing → `missings`
//! - `0b11` hom A2 → absent from all three bitmaps (no-reference hom-ref)
//!
//! That is the PLINK1 spec (`00` hom A1, `10` het, `11` hom A2, `01` missing)
//! with A1/A2 swapped into ALT/REF. It is not the discarded comment that
//! claimed `00` was hom-ref. Padding bits in a partial last byte are not
//! samples. This payload writes them as `11`. Export does not: it fills
//! `0xFF` and then clears unused bits (`encode_variant_to_plink_bytes_into`).
//! A decoder that counted those bits as samples would inflate hom-ref here,
//! because these padding bits are `11`, not because export writes `11`.
//!
//! Cohort is 6 samples (not divisible by 4), so each variant is 2 bytes and
//! sample 4 is the first remainder sample. Sample 5 sits in the second byte
//! of both variants, so a bytes-per-variant off-by-one assigns it the other
//! variant's class.
//!
//! Hand-computed from the bytes below (low bits = sample 0). Not taken from
//! a decoder run.
//!
//! | variant | bytes | samples 0..5 | hom_ref | het | hom_alt | missing | alt_alleles |
//! |---|---|---|---:|---:|---:|---:|---:|
//! | VAR_MIXED | `0b10_01_00_11`, `0b11_11_01_10` | ref, alt, miss, het, het, miss | 1 | 2 | 1 | 2 | 4 |
//! | VAR_ALL_REF | `0b1111_1111`, `0b1111_1111` | ref × 6 (padding also `11`) | 6 | 0 | 0 | 0 | 0 |
//!
//! VAR_MIXED layout, sample then code:
//! - 0: `11` hom-ref
//! - 1: `00` hom-alt
//! - 2: `01` missing
//! - 3: `10` het
//! - 4: `10` het (first sample of the partial byte)
//! - 5: `01` missing (second byte; other variant's sample 5 is hom-ref)
//!
//! alt_alleles = `2 * hom_alt + het`. ref_alleles = `2 * hom_ref + het`.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::plink_utils::convert_plink_data_into_etx_roaring_genotypes;

const N_SAMPLES: usize = 6;

struct ExpectedCounts {
    variant_id: &'static str,
    hom_ref: u64,
    het: u64,
    hom_alt: u64,
    missing: u64,
    /// Sample indexes that must sit in `hets`.
    het_samples: &'static [u32],
    /// Sample indexes that must sit in `encoded_homs`.
    hom_alt_samples: &'static [u32],
    /// Sample indexes that must sit in `missings`.
    missing_samples: &'static [u32],
    /// Sample indexes that must be in none of the three bitmaps (hom-ref).
    hom_ref_samples: &'static [u32],
}

/// VAR_MIXED then VAR_ALL_REF. See the module comment for the bit layout.
fn payload_bytes() -> Vec<u8> {
    vec![
        0b10_01_00_11, // VAR_MIXED samples 3..0: het, missing, hom-alt, hom-ref
        0b11_11_01_10, // VAR_MIXED samples 7..4: pad, pad, missing, het
        0b1111_1111,   // VAR_ALL_REF samples 3..0: hom-ref
        0b1111_1111,   // VAR_ALL_REF samples 7..4: pad, pad, hom-ref, hom-ref
    ]
}

fn expected() -> [ExpectedCounts; 2] {
    [
        ExpectedCounts {
            variant_id: "VAR_MIXED",
            hom_ref: 1,
            het: 2,
            hom_alt: 1,
            missing: 2,
            het_samples: &[3, 4],
            hom_alt_samples: &[1],
            missing_samples: &[2, 5],
            hom_ref_samples: &[0],
        },
        ExpectedCounts {
            variant_id: "VAR_ALL_REF",
            hom_ref: 6,
            het: 0,
            hom_alt: 0,
            missing: 0,
            het_samples: &[],
            hom_alt_samples: &[],
            missing_samples: &[],
            hom_ref_samples: &[0, 4, 5],
        },
    ]
}

fn assert_allele_counts(genotype: &ETXRoaringGenotype, expected: &ExpectedCounts) {
    let n = N_SAMPLES as u64;
    let het = genotype.hets.cardinality();
    let hom_alt = genotype.encoded_homs.cardinality();
    let missing = genotype.missings.cardinality();

    assert_eq!(het, expected.het, "{} het count", expected.variant_id);
    assert_eq!(
        hom_alt, expected.hom_alt,
        "{} hom-alt count",
        expected.variant_id
    );
    assert_eq!(
        missing, expected.missing,
        "{} missing count",
        expected.variant_id
    );

    // A 2-bit code cannot be two classes. Overlap is a decoder bug even
    // when the three cardinalities still add up.
    assert_eq!(
        genotype.hets.and_cardinality(&genotype.encoded_homs),
        0,
        "{} het ∩ hom-alt",
        expected.variant_id
    );
    assert_eq!(
        genotype.hets.and_cardinality(&genotype.missings),
        0,
        "{} het ∩ missing",
        expected.variant_id
    );
    assert_eq!(
        genotype.encoded_homs.and_cardinality(&genotype.missings),
        0,
        "{} hom-alt ∩ missing",
        expected.variant_id
    );

    let hom_ref = n - het - hom_alt - missing;
    let alt_alleles = 2 * hom_alt + het;
    let ref_alleles = 2 * hom_ref + het;
    let called = n - missing;

    assert_eq!(hom_ref, expected.hom_ref, "{} hom-ref", expected.variant_id);
    assert_eq!(
        alt_alleles,
        2 * expected.hom_alt + expected.het,
        "{} ALT allele count",
        expected.variant_id
    );
    assert_eq!(
        ref_alleles,
        2 * expected.hom_ref + expected.het,
        "{} REF allele count",
        expected.variant_id
    );
    assert_eq!(
        alt_alleles + ref_alleles,
        2 * (n - missing),
        "{} allele conservation",
        expected.variant_id
    );
    assert_eq!(called, n - missing, "{} called", expected.variant_id);
    assert_eq!(
        called,
        hom_ref + het + hom_alt,
        "{} called classes",
        expected.variant_id
    );

    for &sample in expected.het_samples {
        assert!(
            genotype.hets.contains(sample),
            "{} sample {sample} should be het",
            expected.variant_id
        );
    }
    for &sample in expected.hom_alt_samples {
        assert!(
            genotype.encoded_homs.contains(sample),
            "{} sample {sample} should be hom-alt",
            expected.variant_id
        );
    }
    for &sample in expected.missing_samples {
        assert!(
            genotype.missings.contains(sample),
            "{} sample {sample} should be missing",
            expected.variant_id
        );
    }
    for &sample in expected.hom_ref_samples {
        assert!(
            !genotype.hets.contains(sample)
                && !genotype.encoded_homs.contains(sample)
                && !genotype.missings.contains(sample),
            "{} sample {sample} should be hom-ref (in no bitmap)",
            expected.variant_id
        );
    }
}

#[test]
fn plink_allele_count_oracle_counts_classes_not_only_membership() {
    let individual_ids: Vec<String> = (0..N_SAMPLES).map(|i| format!("IND_{i}")).collect();
    let variant_ids = vec!["VAR_MIXED".to_string(), "VAR_ALL_REF".to_string()];
    let payload = payload_bytes();

    let decoded =
        convert_plink_data_into_etx_roaring_genotypes(&payload, &individual_ids, &variant_ids);

    assert_eq!(decoded.len(), expected().len());
    for (genotype, expected) in decoded.iter().zip(expected()) {
        assert_eq!(genotype.variant_id, expected.variant_id);
        assert_allele_counts(genotype, &expected);
    }
}
