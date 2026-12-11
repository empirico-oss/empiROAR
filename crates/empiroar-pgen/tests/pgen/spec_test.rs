//! The container vocabulary, pinned against the PLINK 2 specification.
//!
//! The literals here come from `pgen_spec.tex` (plink-ng `946e0a6c`) and from
//! its own worked example, not from this implementation. Where the
//! specification states a number, this file states the same number.

use empiroar_pgen::error::UnsupportedTrack;
use empiroar_pgen::spec::{
    bit_at, bitarray_bytes, difflist_id_bytes, packed_2bit_at, packed_2bit_bytes, read_varint,
    variable_header_len, VARIANTS_PER_BLOCK,
};
use empiroar_pgen::{HardCallCategory, IndexWidths, MainTrack, RecordType, StorageMode};

#[test]
fn every_pgen_starts_with_the_same_two_magic_bytes() {
    assert_eq!(empiroar_pgen::spec::PGEN_MAGIC, [0x6c, 0x1b]);
}

#[test]
fn a_variant_block_holds_two_to_the_sixteen_variants() {
    assert_eq!(VARIANTS_PER_BLOCK, 65536);
}

#[test]
fn the_supported_storage_modes_are_recognised() {
    assert_eq!(StorageMode::parse(0x01).unwrap(), StorageMode::Plink1Bed);
    assert_eq!(StorageMode::parse(0x02).unwrap(), StorageMode::FixedWidth);
    assert_eq!(StorageMode::parse(0x10).unwrap(), StorageMode::Standard);
    assert_eq!(
        StorageMode::parse(0x11).unwrap(),
        StorageMode::StandardWithExtensions
    );
    assert!(StorageMode::parse(0x01).unwrap().is_fixed_width());
    assert!(StorageMode::parse(0x02).unwrap().is_fixed_width());
    assert!(!StorageMode::parse(0x10).unwrap().is_fixed_width());
}

/// Each refusal has to name the way out, or the user is stuck holding a file
/// this tool will not read and no idea what to do about it.
#[test]
fn every_refused_storage_mode_names_a_way_forward() {
    for (mode, expected) in [
        (0x03u8, "erase-dosage"),
        (0x04, "erase-dosage"),
        (0x20, "--make-pgen"),
        (0x21, "--make-pgen"),
        (0x00, "--make-pgen"),
    ] {
        let message = StorageMode::parse(mode)
            .expect_err("this mode must be refused")
            .to_string();
        assert!(
            message.contains(expected),
            "mode 0x{mode:02x} must point at a remedy containing {expected:?}: {message}"
        );
    }
    // Reserved, so there is nothing better to say than which modes do work.
    let message = StorageMode::parse(0x7f).unwrap_err().to_string();
    assert!(message.contains("0x01, 0x02, 0x10 and 0x11"), "{message}");
}

/// PLINK 1 and PGEN number the same four calls in different orders, and this is
/// the single most consequential table in the crate. A reader that applied the
/// wrong one would return `2 - truth` for every homozygote in a file, with
/// nothing anywhere raising an error.
#[test]
fn the_two_hard_call_tables_are_the_ones_the_specification_states() {
    use HardCallCategory::*;

    // "the 2-bit encoding is 0 = homozygous-REF, 1 = heterozygous REF-ALT,
    //  2 = double-ALT, and 3 = missing"
    assert_eq!(HardCallCategory::from_pgen_code(0), HomRef);
    assert_eq!(HardCallCategory::from_pgen_code(1), Het);
    assert_eq!(HardCallCategory::from_pgen_code(2), HomAlt);
    assert_eq!(HardCallCategory::from_pgen_code(3), Missing);

    // "the four categories are encoded ... as 0 = double-ALT, 1 = missing,
    //  2 = heterozygous REF-ALT, and 3 = homozygous-REF"
    assert_eq!(HardCallCategory::from_plink1_code(0), HomAlt);
    assert_eq!(HardCallCategory::from_plink1_code(1), Missing);
    assert_eq!(HardCallCategory::from_plink1_code(2), Het);
    assert_eq!(HardCallCategory::from_plink1_code(3), HomRef);

    // The two tables are not one another's inversion: het and missing also
    // trade places, so no single "flip the ends" shortcut expresses both.
    for code in 0..4u8 {
        let pgen = HardCallCategory::from_pgen_code(code);
        let plink1 = HardCallCategory::from_plink1_code(code);
        if matches!(pgen, Het | Missing) {
            assert_ne!(
                pgen, plink1,
                "code {code} must differ between the tables even away from the homozygotes"
            );
        }
    }
}

#[test]
fn pgen_codes_round_trip_through_the_category_type() {
    for code in 0..4u8 {
        let category = HardCallCategory::from_pgen_code(code);
        assert_eq!(category.to_pgen_code(), code);
    }
}

/// Record type 3 is type 2 followed by "categories 0 and 2 swapped".
#[test]
fn inversion_swaps_only_the_homozygotes() {
    use HardCallCategory::*;
    assert_eq!(HomRef.inverted(), HomAlt);
    assert_eq!(HomAlt.inverted(), HomRef);
    assert_eq!(Het.inverted(), Het);
    assert_eq!(Missing.inverted(), Missing);
}

#[test]
fn the_main_track_encodings_are_the_ones_the_specification_lists() {
    use HardCallCategory::*;
    let track = |bits: u8| RecordType::new(bits).main_track().unwrap();

    assert_eq!(track(0), MainTrack::Raw);
    assert_eq!(track(1), MainTrack::OneBit);
    assert_eq!(track(2), MainTrack::LdDiff);
    assert_eq!(track(3), MainTrack::LdDiffInverted);
    assert_eq!(track(4), MainTrack::DifflistOutside(HomRef));
    assert_eq!(track(6), MainTrack::DifflistOutside(HomAlt));
    assert_eq!(track(7), MainTrack::DifflistOutside(Missing));

    assert!(track(2).is_ld_compressed());
    assert!(track(3).is_ld_compressed());
    for bits in [0u8, 1, 4, 6, 7] {
        assert!(
            !track(bits).is_ld_compressed(),
            "encoding {bits} is self-contained and must be usable as an LD base"
        );
    }
}

/// Encoding 5 is reserved: "when all samples appear to be in category 1, that
/// usually implies a systematic variant calling problem".
#[test]
fn the_reserved_main_track_encoding_is_refused() {
    let error = RecordType::new(5).main_track().unwrap_err().to_string();
    assert!(error.contains("reserved"), "{error}");
}

/// Only the low three bits select the main track. A record that also carries
/// phase must still report its main track correctly, because the refusal names
/// the track and the variant, and both come from the same byte.
#[test]
fn the_main_track_ignores_the_auxiliary_track_bits() {
    assert_eq!(
        RecordType::new(0b0001_0010).main_track().unwrap(),
        MainTrack::LdDiff
    );
}

#[test]
fn each_auxiliary_track_bit_is_refused_by_name() {
    for (bit, expected) in [
        (0b0000_1000u8, UnsupportedTrack::MultiallelicHardCalls),
        (0b0001_0000, UnsupportedTrack::HardCallPhase),
    ] {
        assert_eq!(
            RecordType::new(bit).unsupported_track(),
            Some(expected),
            "record type bit {bit:#010b}"
        );
    }
    for dosage_bit in [0b0010_0000u8, 0b0100_0000, 0b1000_0000] {
        assert_eq!(
            RecordType::new(dosage_bit).unsupported_track(),
            None,
            "a dosage track is read past, not refused: bit {dosage_bit:#010b}"
        );
    }
    for main_track in 0..8u8 {
        if main_track == 5 {
            continue;
        }
        assert_eq!(
            RecordType::new(main_track).unsupported_track(),
            None,
            "a bare main-track encoding carries no auxiliary track"
        );
    }
}

/// The specification's example: "Byte 11 is probably 0x81, indicating 4 bits per
/// record type, 2 bytes per record length, no allele counts ..., and no trusted
/// REF alleles".
#[test]
fn the_specification_example_formatting_byte_decodes_as_documented() {
    let formatting = 0x81u8;

    let widths = IndexWidths::parse(formatting & 0x0f).unwrap();
    assert_eq!(widths.type_bits, 4);
    assert_eq!(widths.length_bytes, 2);

    assert_eq!(formatting & 0b0011_0000, 0, "no allele counts are stored");
    assert_eq!(
        (formatting >> 6) & 0b11,
        2,
        "all reference alleles are provisional"
    );
}

#[test]
fn every_index_width_encoding_maps_as_the_specification_tabulates() {
    for (bits, type_bits, length_bytes) in [
        (0u8, 4u8, 1u8),
        (1, 4, 2),
        (2, 4, 3),
        (3, 4, 4),
        (4, 8, 1),
        (5, 8, 2),
        (6, 8, 3),
        (7, 8, 4),
    ] {
        let widths = IndexWidths::parse(bits).unwrap();
        assert_eq!(widths.type_bits, type_bits, "encoding {bits}");
        assert_eq!(widths.length_bytes, length_bytes, "encoding {bits}");
    }
    for reserved in 8..16u8 {
        assert!(
            IndexWidths::parse(reserved).is_err(),
            "encoding {reserved} is reserved for a future specification version"
        );
    }
}

/// The specification works a full example: 1092 samples, 39,728,178 variants,
/// formatting byte `0x81`, and "Variant record #0 starts at byte 99325313".
///
/// This is the single best available check on the header arithmetic, because it
/// exercises the block count, the offset table, the ragged final block, and both
/// array widths at once — against a number nobody here computed.
#[test]
fn the_specification_worked_example_header_size_is_reproduced_exactly() {
    let widths = IndexWidths::parse(0x81 & 0x0f).unwrap();
    assert_eq!(variable_header_len(widths, 39_728_178), 99_325_313);
}

/// Intermediate offsets from the same example: "Bytes 12-19 store the starting
/// position of variant record #0 ... bytes 4860-4867 store the starting
/// position of variant record #39714816" and "Bytes 4868-37635 store the first
/// 2^16 variant record types".
#[test]
fn the_specification_worked_example_block_table_and_first_arrays_line_up() {
    let variants = 39_728_178usize;
    let blocks = variants.div_ceil(VARIANTS_PER_BLOCK);
    assert_eq!(blocks, 607);

    let offset_table_end = 12 + blocks * 8;
    assert_eq!(offset_table_end, 4868, "the block table ends at byte 4867");

    let widths = IndexWidths::parse(0x81 & 0x0f).unwrap();
    assert_eq!(widths.type_array_bytes(VARIANTS_PER_BLOCK), 32_768);
    assert_eq!(
        offset_table_end + widths.type_array_bytes(VARIANTS_PER_BLOCK),
        37_636,
        "the first type array ends at byte 37635"
    );
    assert_eq!(widths.length_array_bytes(VARIANTS_PER_BLOCK), 131_072);
}

#[test]
fn packed_two_bit_arrays_are_read_low_order_bits_first() {
    // 0b11_10_01_00: values 0, 1, 2, 3 in that order.
    let bytes = [0b1110_0100u8];
    assert_eq!(packed_2bit_at(&bytes, 0), 0);
    assert_eq!(packed_2bit_at(&bytes, 1), 1);
    assert_eq!(packed_2bit_at(&bytes, 2), 2);
    assert_eq!(packed_2bit_at(&bytes, 3), 3);
}

#[test]
fn packed_arrays_round_up_to_whole_bytes() {
    assert_eq!(packed_2bit_bytes(0), 0);
    assert_eq!(packed_2bit_bytes(1), 1);
    assert_eq!(packed_2bit_bytes(4), 1);
    assert_eq!(packed_2bit_bytes(5), 2);
    assert_eq!(bitarray_bytes(0), 0);
    assert_eq!(bitarray_bytes(1), 1);
    assert_eq!(bitarray_bytes(8), 1);
    assert_eq!(bitarray_bytes(9), 2);
}

#[test]
fn bitarrays_are_read_low_order_bits_first() {
    let bytes = [0b0000_0101u8, 0b0000_0010];
    assert!(bit_at(&bytes, 0));
    assert!(!bit_at(&bytes, 1));
    assert!(bit_at(&bytes, 2));
    assert!(!bit_at(&bytes, 8));
    assert!(bit_at(&bytes, 9));
}

/// The specification's difflist example encodes 5000 as `0x88 0x27` and 79 as
/// plain `0x4f`.
#[test]
fn varints_decode_the_specification_example_values() {
    assert_eq!(read_varint(&[0x4f], 0).unwrap(), (79, 1));
    assert_eq!(read_varint(&[0x88, 0x27], 0).unwrap(), (5000, 2));
    assert_eq!(read_varint(&[0x00], 0).unwrap(), (0, 1));
    // Reading from the middle of a buffer, which is how a difflist walks.
    assert_eq!(read_varint(&[0xff, 0x88, 0x27], 1).unwrap(), (5000, 2));
}

#[test]
fn a_varint_that_runs_off_the_end_is_an_error_rather_than_a_wrap() {
    let error = read_varint(&[0x88], 0).unwrap_err().to_string();
    assert!(error.contains("varint"), "{error}");
    // A continuation chain longer than a u64 can hold must stop rather than
    // shift out of range.
    assert!(read_varint(&[0x80; 12], 0).is_err());
}

/// "stored as uint8s iff N <= 2^8, uint16s iff 2^8 < N <= 2^16, uint24s iff
///  2^16 < N <= 2^24, and uint32s otherwise". The boundaries are inclusive at
/// the top, so exactly 256 samples still fits in one byte.
#[test]
fn difflist_group_leader_width_follows_the_sample_count_thresholds() {
    assert_eq!(difflist_id_bytes(1), 1);
    assert_eq!(difflist_id_bytes(256), 1);
    assert_eq!(difflist_id_bytes(257), 2);
    assert_eq!(difflist_id_bytes(65_536), 2);
    assert_eq!(difflist_id_bytes(65_537), 3);
    assert_eq!(difflist_id_bytes(16_777_216), 3);
    assert_eq!(difflist_id_bytes(16_777_217), 4);
    // The specification's own example: N = 488377 uses uint24.
    assert_eq!(difflist_id_bytes(488_377), 3);
}
