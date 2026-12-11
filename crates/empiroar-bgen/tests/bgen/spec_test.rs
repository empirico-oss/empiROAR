//! Container framing: the header, the sample block, and the block-length rules.

use std::io::Cursor;

use empiroar_bgen::spec::{
    read_sample_identifiers, BgenHeader, Compression, GenotypeBlockFraming, Layout, VariantIdentity,
};

use super::fixture::{one, BgenFixture, FixtureVariant, SampleProbabilities};

fn biallelic(chrom: &str, pos: u32, id: &str) -> FixtureVariant {
    FixtureVariant::new(chrom, pos, id, &["A", "G"]).with_samples(vec![
        SampleProbabilities::diploid([one(8), 0]),
        SampleProbabilities::diploid([0, one(8)]),
    ])
}

#[test]
fn a_layout_two_header_reports_its_flags() {
    let bytes = BgenFixture::new(&["s1", "s2"])
        .with_variant(biallelic("chr1", 100, "v1"))
        .build();
    let header = BgenHeader::parse(&mut Cursor::new(&bytes)).expect("a valid header");

    assert_eq!(header.sample_count, 2);
    assert_eq!(header.variant_count, 1);
    assert_eq!(header.layout, Layout::V2);
    assert_eq!(header.compression, Compression::None);
    assert!(header.has_sample_identifiers);
    // 20-byte header plus the sample block, then +4 for the leading offset field.
    assert_eq!(
        header.first_variant_offset as usize,
        bytes.len() - variant_bytes(&bytes)
    );
}

fn variant_bytes(bytes: &[u8]) -> usize {
    let offset = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    bytes.len() - (offset + 4)
}

#[test]
fn the_compression_and_layout_bits_are_read_from_the_right_positions() {
    for (codec, expected) in [
        (0u32, Compression::None),
        (1, Compression::Zlib),
        (2, Compression::Zstd),
    ] {
        let bytes = BgenFixture::new(&["s1"])
            .compression(codec)
            .with_variant(
                FixtureVariant::new("chr1", 1, "v", &["A", "G"])
                    .with_samples(vec![SampleProbabilities::diploid([one(8), 0])]),
            )
            .build();
        let header = BgenHeader::parse(&mut Cursor::new(&bytes)).unwrap();
        assert_eq!(header.compression, expected, "codec {codec}");
        assert_eq!(header.layout, Layout::V2);
    }
}

/// Four zero bytes are explicitly permitted for backwards compatibility, so
/// refusing them would reject legal files.
#[test]
fn four_zero_magic_bytes_are_accepted_as_well_as_bgen() {
    let mut bytes = BgenFixture::new(&["s1"])
        .with_variant(
            FixtureVariant::new("chr1", 1, "v", &["A", "G"])
                .with_samples(vec![SampleProbabilities::diploid([one(8), 0])]),
        )
        .build();
    bytes[16..20].copy_from_slice(&[0, 0, 0, 0]);
    assert!(BgenHeader::parse(&mut Cursor::new(&bytes)).is_ok());
}

#[test]
fn a_file_that_is_not_bgen_is_refused_by_its_magic() {
    let mut bytes = BgenFixture::new(&["s1"])
        .with_variant(
            FixtureVariant::new("chr1", 1, "v", &["A", "G"])
                .with_samples(vec![SampleProbabilities::diploid([one(8), 0])]),
        )
        .build();
    bytes[16..20].copy_from_slice(b"vcf!");
    let err = BgenHeader::parse(&mut Cursor::new(&bytes)).expect_err("must be refused");
    assert!(err.to_string().contains("not a BGEN file"), "{err}");
}

#[test]
fn an_unsupported_layout_names_a_remedy() {
    let mut bytes = BgenFixture::new(&["s1"])
        .with_variant(
            FixtureVariant::new("chr1", 1, "v", &["A", "G"])
                .with_samples(vec![SampleProbabilities::diploid([one(8), 0])]),
        )
        .build();
    // Layout lives in bits 2-5 of the flags word, which sits at header_length - 4.
    let flags_at = 16usize;
    let mut flags = u32::from_le_bytes(bytes[flags_at..flags_at + 4].try_into().unwrap());
    // The fixture writes flags immediately after the magic at offset 16..20? No:
    // magic is 16..20 and flags follow at 20..24 for a 20-byte header + 4.
    let _ = flags;
    flags = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
    flags = (flags & !(0b1111 << 2)) | (7u32 << 2);
    bytes[20..24].copy_from_slice(&flags.to_le_bytes());

    let err = BgenHeader::parse(&mut Cursor::new(&bytes)).expect_err("layout 7 is unsupported");
    assert!(err.to_string().contains("layout 7"), "{err}");
    assert!(err.to_string().contains("plink2 --export"), "{err}");
}

#[test]
fn the_sample_identifier_block_round_trips() {
    let bytes = BgenFixture::new(&["alpha", "beta", "gamma"])
        .with_variant(
            FixtureVariant::new("chr1", 1, "v", &["A", "G"]).with_samples(vec![
                SampleProbabilities::diploid([one(8), 0]),
                SampleProbabilities::diploid([one(8), 0]),
                SampleProbabilities::diploid([one(8), 0]),
            ]),
        )
        .build();
    let mut cursor = Cursor::new(&bytes);
    let header = BgenHeader::parse(&mut cursor).unwrap();
    let ids = read_sample_identifiers(&mut cursor, header.sample_count).unwrap();
    assert_eq!(ids, vec!["alpha", "beta", "gamma"]);
}

#[test]
fn variant_identifying_data_reads_alleles_in_order() {
    let bytes = BgenFixture::new(&["s1"])
        .with_variant(
            FixtureVariant::new("chr7", 42, "myvariant", &["AC", "G", "TTT"]).with_samples(vec![
                SampleProbabilities {
                    ploidy: 2,
                    missing: false,
                    values: vec![one(8), 0, 0, 0, 0],
                },
            ]),
        )
        .build();
    let mut cursor = Cursor::new(&bytes);
    let header = BgenHeader::parse(&mut cursor).unwrap();
    let _ = read_sample_identifiers(&mut cursor, header.sample_count).unwrap();

    let identity = VariantIdentity::parse(&mut cursor, Layout::V2, false, 1).unwrap();
    assert_eq!(identity.variant_id, "myvariant");
    assert_eq!(identity.rsid, "rsmyvariant");
    assert_eq!(identity.chromosome, "chr7");
    assert_eq!(identity.position, 42);
    assert_eq!(identity.alleles, vec!["AC", "G", "TTT"]);
}

// ---------------------------------------------------------------------------
// Block framing: the four cases that desynchronise a scanner
// ---------------------------------------------------------------------------

/// **Layout 1 uncompressed has no length prefix at all.** Its block is exactly
/// `6N` bytes, computed from the header. A reader that consumed four bytes here
/// would read probability data as a length and never recover.
#[test]
fn layout_one_uncompressed_has_no_length_prefix() {
    let payload = [0u8; 0];
    let mut cursor = Cursor::new(&payload[..]);
    let framing =
        GenotypeBlockFraming::parse(&mut cursor, Layout::V1, Compression::None, 3).unwrap();
    assert_eq!(framing.compressed_len, 18, "3 samples x 6 bytes");
    assert_eq!(framing.uncompressed_len, 18);
    assert_eq!(cursor.position(), 0, "nothing may be consumed");
    assert_eq!(
        GenotypeBlockFraming::field_bytes(Layout::V1, Compression::None),
        0
    );
}

#[test]
fn layout_one_compressed_reads_a_single_length() {
    let bytes = 40u32.to_le_bytes();
    let mut cursor = Cursor::new(&bytes[..]);
    let framing =
        GenotypeBlockFraming::parse(&mut cursor, Layout::V1, Compression::Zlib, 3).unwrap();
    assert_eq!(framing.compressed_len, 40);
    assert_eq!(framing.uncompressed_len, 18, "still 6N after inflation");
    assert_eq!(cursor.position(), 4);
}

#[test]
fn layout_two_uncompressed_reads_one_length_used_directly() {
    let bytes = 25u32.to_le_bytes();
    let mut cursor = Cursor::new(&bytes[..]);
    let framing =
        GenotypeBlockFraming::parse(&mut cursor, Layout::V2, Compression::None, 3).unwrap();
    assert_eq!(framing.compressed_len, 25);
    assert_eq!(framing.uncompressed_len, 25);
}

/// `C` counts the four-byte `D` field it precedes, so the payload is `C - 4`.
/// Getting this wrong puts every block boundary off by four, which is the single
/// most likely silent-corruption bug in a BGEN reader.
#[test]
fn layout_two_compressed_subtracts_the_d_field_from_c() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&104u32.to_le_bytes()); // C
    bytes.extend_from_slice(&256u32.to_le_bytes()); // D
    let mut cursor = Cursor::new(&bytes[..]);
    let framing =
        GenotypeBlockFraming::parse(&mut cursor, Layout::V2, Compression::Zlib, 3).unwrap();
    assert_eq!(framing.compressed_len, 100, "C - 4");
    assert_eq!(framing.uncompressed_len, 256);
    assert_eq!(cursor.position(), 8);
    assert_eq!(
        GenotypeBlockFraming::field_bytes(Layout::V2, Compression::Zlib),
        8
    );
}

#[test]
fn a_compressed_length_below_four_is_refused_rather_than_wrapping() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&2u32.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    let mut cursor = Cursor::new(&bytes[..]);
    let err = GenotypeBlockFraming::parse(&mut cursor, Layout::V2, Compression::Zlib, 3)
        .expect_err("C < 4 cannot be a valid block");
    assert!(err.to_string().contains("shorter than"), "{err}");
}
