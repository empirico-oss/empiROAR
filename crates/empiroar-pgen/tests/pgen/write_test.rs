//! The fileset writer, and what it must produce byte for byte.
//!
//! The reader in this crate is *not* the oracle here: a writer checked only by
//! its own reader passes with both of them wrong about the same thing. So the
//! header bytes are asserted as literals against the specification, and the
//! external oracle re-reads the output with real `plink2`.
//!
//! What each record *contains* is [`super::encode_test`]'s subject. This file
//! is about the container: the header, the index, and the three files.

use std::path::Path;

use empiroar_pgen::header::DatasetDimensions;
use empiroar_pgen::write::{PgenWriter, VariantIdentity};
use empiroar_pgen::{HardCallCategory, MainTrackEncoding, PgenHeader, ProvisionalRef, StorageMode};
use tempfile::TempDir;

use super::fixture::{calls, realistic_calls, CallBitmaps};

use HardCallCategory::{Het, HomAlt, HomRef, Missing};

struct Written {
    pgen: Vec<u8>,
    pvar: String,
    psam: String,
    variants: u32,
}

type Variant<'a> = (&'a str, u32, &'a str, &'a str, Vec<HardCallCategory>);

fn write(
    dir: &Path,
    sample_ids: &[String],
    variants: &[Variant<'_>],
    reference_trusted: bool,
) -> Written {
    let base = dir.join("out");
    let pgen = base.with_extension("pgen");
    let pvar = base.with_extension("pvar");
    let psam = base.with_extension("psam");

    let mut writer =
        PgenWriter::create(&pgen, &pvar, &psam, sample_ids, reference_trusted).unwrap();
    for (chrom, pos, ref_allele, alt_allele, categories) in variants {
        let bitmaps = CallBitmaps::of(categories);
        writer
            .write_variant(
                VariantIdentity {
                    chrom,
                    pos: *pos,
                    id: &format!("{chrom}:{pos}:{ref_allele}:{alt_allele}"),
                    ref_allele,
                    alt_allele,
                },
                bitmaps.view(),
            )
            .unwrap();
    }
    let count = writer.finish().unwrap();

    Written {
        pgen: std::fs::read(&pgen).unwrap(),
        pvar: std::fs::read_to_string(&pvar).unwrap(),
        psam: std::fs::read_to_string(&psam).unwrap(),
        variants: count,
    }
}

fn samples(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("S{i}")).collect()
}

/// Every header byte, against the specification rather than against the reader.
///
/// Both variants here hold all four call classes in six samples, which is the
/// one shape where no compressed encoding beats raw -- so the record types are
/// known and the whole file can be pinned as literals.
#[test]
fn the_header_is_the_prefix_and_index_the_specification_describes() {
    let dir = TempDir::new().unwrap();
    let written = write(
        dir.path(),
        &samples(6),
        &[
            ("chr1", 100, "A", "G", calls("012.01")),
            ("chr1", 200, "C", "T", calls("2.1002")),
        ],
        true,
    );

    assert_eq!(&written.pgen[0..2], &[0x6c, 0x1b], "magic number");
    assert_eq!(written.pgen[2], 0x10, "variable-width, index in this file");
    assert_eq!(
        u32::from_le_bytes(written.pgen[3..7].try_into().unwrap()),
        2,
        "the variant count"
    );
    assert_eq!(
        u32::from_le_bytes(written.pgen[7..11].try_into().unwrap()),
        6,
        "the sample count"
    );
    // Six samples pack into two bytes, so a length fits in one byte and the
    // encoding bits are 0: 4-bit record types, 1-byte record lengths.
    assert_eq!(
        written.pgen[11] & 0b0000_0111,
        0,
        "4-bit types and single-byte lengths"
    );
    assert_eq!(
        written.pgen[11] & 0b0000_1000,
        0,
        "bit 3 is reserved and must be zero, or the widths fail to parse"
    );
    assert_eq!(
        written.pgen[11] & 0b0011_0000,
        0,
        "no allele counts are stored: every row is biallelic"
    );
    assert_eq!(
        written.pgen[11] >> 6,
        1,
        "a reference-aligned dataset must declare no provisional REF alleles"
    );

    // Prefix, one block offset, a one-byte type array for two 4-bit types, and
    // a one-byte length each.
    let header_len = 12 + 8 + 1 + 2;
    assert_eq!(
        u64::from_le_bytes(written.pgen[12..20].try_into().unwrap()),
        header_len as u64,
        "the only block starts at the first byte after the header"
    );
    assert_eq!(
        written.pgen[20], 0x00,
        "two raw records, packed as 4-bit nibbles"
    );
    assert_eq!(&written.pgen[21..23], &[2, 2], "two bytes of calls each");
    assert_eq!(written.pgen.len(), header_len + 4);
    assert_eq!(written.variants, 2);
}

/// Codes 0, 1, 2, 3 packed low-order bits first is `0b11_10_01_00`. This is the
/// literal the reader's own test asserts from the other direction, so if the
/// two ever disagree one of them has been changed to match the other.
#[test]
fn genotypes_are_packed_in_the_specifications_bit_order() {
    let dir = TempDir::new().unwrap();
    let written = write(
        dir.path(),
        &samples(4),
        &[("chr1", 100, "A", "G", vec![HomRef, Het, HomAlt, Missing])],
        true,
    );
    // Prefix, one block offset, one nibble-packed type, one length byte.
    assert_eq!(written.pgen[12 + 8 + 1 + 1], 0b1110_0100);
}

/// In PGEN's numbering zero *is* hom-REF, so a stale bit in the padding decodes
/// as a real call for a sample that does not exist rather than as garbage.
#[test]
fn the_unused_bits_of_a_partial_trailing_byte_are_zero() {
    let dir = TempDir::new().unwrap();
    // Five samples: one full byte plus one sample in the next, leaving three
    // unused slots. Both variants carry all four classes so both stay raw, and
    // the first fills its trailing byte so a reused buffer would carry those
    // bits into the second.
    let written = write(
        dir.path(),
        &samples(5),
        &[
            (
                "chr1",
                100,
                "A",
                "G",
                vec![HomRef, Het, HomAlt, Missing, Missing],
            ),
            (
                "chr1",
                200,
                "A",
                "G",
                vec![Het, HomAlt, Missing, HomRef, HomRef],
            ),
        ],
        true,
    );

    let first_record = 12 + 8 + 1 + 2;
    let first = &written.pgen[first_record..first_record + 2];
    assert_eq!(first[0], 0b1110_0100, "four calls, low-order bits first");
    assert_eq!(first[1], 0b0000_0011, "the fifth, with the padding zeroed");

    let second = &written.pgen[first_record + 2..first_record + 4];
    assert_eq!(second[0], 0b0011_1001, "the next four calls");
    assert_eq!(
        second[1], 0,
        "a reused buffer must not carry the previous variant's bits into the padding"
    );
}

#[test]
fn a_dataset_whose_reference_was_never_established_says_so() {
    let dir = TempDir::new().unwrap();
    let written = write(
        dir.path(),
        &samples(4),
        &[("chr1", 100, "A", "G", calls("012."))],
        false,
    );
    assert_eq!(
        written.pgen[11] >> 6,
        2,
        "a PGEN built from untrusted alleles must declare every REF provisional, or the next \
         tool will believe alleles that were never checked"
    );
}

#[test]
fn the_companions_carry_the_identity_the_pgen_does_not() {
    let dir = TempDir::new().unwrap();
    let written = write(
        dir.path(),
        &samples(4),
        &[
            ("chr1", 100, "AC", "A", calls("012.")),
            ("chr2", 250, "T", "TGG", calls("0.12")),
        ],
        true,
    );

    assert_eq!(
        written.pvar,
        "##fileformat=PVARv1.0\n\
         #CHROM\tPOS\tID\tREF\tALT\n\
         chr1\t100\tchr1:100:AC:A\tAC\tA\n\
         chr2\t250\tchr2:250:T:TGG\tT\tTGG\n",
        "indels must survive verbatim: a writer that assumed single bases would truncate them"
    );
    assert_eq!(
        written.psam,
        "#FID\tIID\tSEX\n0\tS0\tNA\n0\tS1\tNA\n0\tS2\tNA\n0\tS3\tNA\n"
    );
}

/// The count is not known until the last row, and neither is the header size it
/// determines, which is why the header is written last rather than patched.
#[test]
fn the_variant_count_survives_a_streamed_write() {
    let dir = TempDir::new().unwrap();
    let variants: Vec<Variant<'_>> = (0..37)
        .map(|i| ("chr1", 100 + i as u32, "A", "G", realistic_calls(9, i)))
        .collect();
    let written = write(dir.path(), &samples(9), &variants, true);

    assert_eq!(written.variants, 37);
    assert_eq!(
        u32::from_le_bytes(written.pgen[3..7].try_into().unwrap()),
        37
    );
}

/// Every record locatable and decodable through this crate's own reader, which
/// is necessary but not sufficient -- hence the byte literals above and the
/// plink2 oracle.
#[test]
fn everything_written_reads_back_identically() {
    let dir = TempDir::new().unwrap();
    let sample_ids = samples(23);
    // Consecutive variants deliberately resemble each other, so the writer has
    // reason to emit LD records and the base resolution is exercised.
    let mut variants: Vec<Variant<'_>> = Vec::new();
    for i in 0..15u64 {
        let mut categories = realistic_calls(23, i / 3);
        categories[(i % 23) as usize] = Missing;
        variants.push(("chr1", 100 + i as u32 * 7, "A", "G", categories));
    }
    let written = write(dir.path(), &sample_ids, &variants, true);

    let header = PgenHeader::parse(
        &mut std::io::Cursor::new(&written.pgen),
        written.pgen.len() as u64,
        DatasetDimensions {
            samples: 23,
            variants: 15,
        },
    )
    .unwrap();
    assert_eq!(header.mode(), StorageMode::Standard);
    assert_eq!(header.provisional_ref(), ProvisionalRef::NoneProvisional);

    let mut base: Option<Vec<HardCallCategory>> = None;
    let mut saw_compressed = false;
    for (index, (_, _, _, _, expected)) in variants.iter().enumerate() {
        let location = header.record_location(index as u32).unwrap();
        let body =
            &written.pgen[location.offset as usize..(location.offset + location.length) as usize];
        let track = location.record_type.main_track().unwrap();
        saw_compressed |= track != empiroar_pgen::MainTrack::Raw;

        let mut decoded = Vec::new();
        empiroar_pgen::decode_main_track(
            body,
            MainTrackEncoding::Pgen(track),
            23,
            base.as_deref(),
            &mut decoded,
        )
        .unwrap_or_else(|e| panic!("variant {index} ({track:?}) did not decode: {e}"));
        assert_eq!(&decoded, expected, "variant {index} ({track:?})");

        if !track.is_ld_compressed() {
            base = Some(decoded);
        }
    }
    assert!(
        saw_compressed,
        "this fixture is meant to exercise compressed records; if everything came out raw the \
         chooser has stopped choosing"
    );
}

/// A variant block holds 65,536 records, and everything about the header past
/// that point is untested by any smaller fixture: the offset table gains an
/// entry, the arrays are flushed and streamed back rather than held, and the
/// first record of the new block may not be LD-compressed.
#[test]
fn a_fileset_spanning_two_variant_blocks_reads_back() {
    let dir = TempDir::new().unwrap();
    let sample_ids = samples(4);
    let block = 1usize << 16;
    // One past the boundary, and near-identical throughout so the encoder would
    // reach for an LD record at the boundary if it were allowed to.
    let variants: Vec<Variant<'_>> = (0..block + 1)
        .map(|i| ("chr1", 100 + i as u32, "A", "G", calls("012.")))
        .collect();
    let written = write(dir.path(), &sample_ids, &variants, true);
    assert_eq!(written.variants, (block + 1) as u32);

    let header = PgenHeader::parse(
        &mut std::io::Cursor::new(&written.pgen),
        written.pgen.len() as u64,
        DatasetDimensions {
            samples: 4,
            variants: (block + 1) as u32,
        },
    )
    .unwrap();

    let first_of_second_block = header.record_location(block as u32).unwrap();
    assert!(
        !first_of_second_block
            .record_type
            .main_track()
            .unwrap()
            .is_ld_compressed(),
        "the first record of a block may not be LD-compressed: `ld_base_of` scans back only to \
         the block start, so such a file has no resolvable base"
    );

    // The reader resolves an LD base by scanning backwards; that it succeeds
    // for the first record of the second block is the property under test.
    assert_eq!(header.ld_base_of(block as u32).unwrap(), None);

    for index in [0u32, 1, (block - 1) as u32, block as u32] {
        let location = header.record_location(index).unwrap();
        let body =
            &written.pgen[location.offset as usize..(location.offset + location.length) as usize];
        let track = location.record_type.main_track().unwrap();
        let base = vec![HomRef, Het, HomAlt, Missing];
        let mut decoded = Vec::new();
        empiroar_pgen::decode_main_track(
            body,
            MainTrackEncoding::Pgen(track),
            4,
            Some(&base),
            &mut decoded,
        )
        .unwrap();
        assert_eq!(decoded, calls("012."), "variant {index}");
    }
}

/// The header reserves a fixed number of bytes per record length, sized from
/// the cohort at create time. Every cohort above 1020 samples needs more than
/// one byte -- which is every real one -- so the wide strides are the paths
/// that matter in production and the single-byte one is the special case.
///
/// A stride written wider or narrower than the reader expects does not fail:
/// it desynchronises every record offset after the first, and the file decodes
/// into other variants' genotypes. So each width is written and read back
/// through the header rather than merely written.
#[test]
fn every_record_length_width_round_trips() {
    // `widths_for` sizes the field from `ceil(N/4)`, so these are the last
    // cohort that fits one byte, the first that needs two, and the first that
    // needs three.
    for (sample_count, expected_stride) in [(1020usize, 1u8), (1024, 2), (262_144, 3)] {
        let dir = TempDir::new().unwrap();
        // All four classes in equal measure, so no compressed encoding can win
        // and the records stay raw -- which is the widest the cohort can
        // produce, and so the only shape that exercises the reserved width. The
        // rotation per variant also puts every sample's call in disagreement
        // with the variant before it, which keeps the LD candidate over its cap
        // and out of contention.
        let calls_for = |variant: usize| -> Vec<HardCallCategory> {
            (0..sample_count)
                .map(|index| match (index + variant) % 4 {
                    0 => HomRef,
                    1 => Het,
                    2 => HomAlt,
                    _ => Missing,
                })
                .collect()
        };
        let variants: Vec<Variant<'_>> = (0..3)
            .map(|i| ("chr1", 100 + i as u32, "A", "G", calls_for(i)))
            .collect();
        let written = write(dir.path(), &samples(sample_count), &variants, true);

        assert_eq!(
            (written.pgen[11] & 0b11) + 1,
            expected_stride,
            "N={sample_count} must reserve {expected_stride} byte(s) per record length"
        );

        let header = PgenHeader::parse(
            &mut std::io::Cursor::new(&written.pgen),
            written.pgen.len() as u64,
            DatasetDimensions {
                samples: sample_count as u32,
                variants: 3,
            },
        )
        .unwrap_or_else(|e| panic!("N={sample_count}: the header did not parse: {e}"));

        for index in 0..3 {
            let location = header.record_location(index).unwrap();
            let body = &written.pgen
                [location.offset as usize..(location.offset + location.length) as usize];
            let mut decoded = Vec::new();
            empiroar_pgen::decode_main_track(
                body,
                MainTrackEncoding::Pgen(location.record_type.main_track().unwrap()),
                sample_count as u32,
                None,
                &mut decoded,
            )
            .unwrap_or_else(|e| panic!("N={sample_count}, variant {index}: {e}"));
            assert_eq!(
                decoded,
                calls_for(index as usize),
                "N={sample_count}, variant {index}"
            );
        }
    }
}

/// The point of the exercise: a rare variant must not cost what a dense one
/// does. Asserted as a ratio against the fixed-width size this writer would
/// produce, so the test states the property rather than a byte count that
/// drifts with every encoder change.
#[test]
fn rare_variants_cost_far_less_than_a_fixed_width_record() {
    let dir = TempDir::new().unwrap();
    let sample_count = 2000;
    let variants: Vec<Variant<'_>> = (0..50)
        .map(|i| {
            let mut categories = vec![HomRef; sample_count];
            categories[i * 7] = Het;
            categories[i * 7 + 1] = HomAlt;
            ("chr1", 100 + i as u32, "A", "G", categories)
        })
        .collect();
    let written = write(dir.path(), &samples(sample_count), &variants, true);

    // What storage mode 0x02 would have taken: 12 header bytes plus a
    // ceil(N/4) record each.
    let fixed_width = 12 + 50 * sample_count.div_ceil(4);
    assert!(
        written.pgen.len() * 10 < fixed_width,
        "fifty two-carrier variants took {} bytes against {fixed_width} fixed-width",
        written.pgen.len()
    );
}

// ---------------------------------------------------------------------------
// Refusals
// ---------------------------------------------------------------------------

#[test]
fn a_call_vector_of_the_wrong_width_is_refused() {
    let dir = TempDir::new().unwrap();
    let base = dir.path().join("out");
    let mut writer = PgenWriter::create(
        &base.with_extension("pgen"),
        &base.with_extension("pvar"),
        &base.with_extension("psam"),
        &samples(4),
        true,
    )
    .unwrap();

    let bitmaps = CallBitmaps::of(&[HomRef, Het]);
    let error = writer
        .write_variant(
            VariantIdentity {
                chrom: "chr1",
                pos: 100,
                id: "chr1:100:A:G",
                ref_allele: "A",
                alt_allele: "G",
            },
            bitmaps.view(),
        )
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("2 sample(s) but the cohort has 4"),
        "{error}"
    );
}

#[test]
fn an_empty_cohort_is_refused_rather_than_written_as_zero_width_records() {
    let dir = TempDir::new().unwrap();
    let base = dir.path().join("out");
    let error = PgenWriter::create(
        &base.with_extension("pgen"),
        &base.with_extension("pvar"),
        &base.with_extension("psam"),
        &[],
        true,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("empty cohort"), "{error}");
}

/// A `.psam` is whitespace-delimited, so a sample name containing a space would
/// silently become two columns and shift every field after it.
#[test]
fn a_sample_name_a_psam_cannot_represent_is_refused() {
    let dir = TempDir::new().unwrap();
    let base = dir.path().join("out");
    for bad in ["has space", "has\ttab", "0"] {
        let error = PgenWriter::create(
            &base.with_extension("pgen"),
            &base.with_extension("pvar"),
            &base.with_extension("psam"),
            &["ok".to_string(), bad.to_string()],
            true,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("whitespace") || error.contains("unknown parent"),
            "{bad:?}: {error}"
        );
    }
}

/// The spools are an implementation detail, and a run that left them behind
/// would litter the staging directory beside every fileset it wrote.
///
/// Checked on the failure path as well as the successful one, because those are
/// the two that differ: `FilesetPublisher` cleans up the three fileset members
/// in its own destructor but knows nothing about the spools, so an export that
/// stopped partway would otherwise leave them in the user's output directory.
#[test]
fn the_spool_files_do_not_outlive_the_write() {
    fn spools(dir: &Path) -> Vec<String> {
        std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".records") || name.ends_with(".index"))
            .collect()
    }

    let dir = TempDir::new().unwrap();
    write(
        dir.path(),
        &samples(4),
        &[("chr1", 100, "A", "G", calls("012."))],
        true,
    );
    assert!(
        spools(dir.path()).is_empty(),
        "after a successful write: {:?}",
        spools(dir.path())
    );

    let dir = TempDir::new().unwrap();
    let base = dir.path().join("out");
    {
        let mut writer = PgenWriter::create(
            &base.with_extension("pgen"),
            &base.with_extension("pvar"),
            &base.with_extension("psam"),
            &samples(4),
            true,
        )
        .unwrap();
        let good = CallBitmaps::of(&calls("012."));
        let identity = VariantIdentity {
            chrom: "chr1",
            pos: 100,
            id: "chr1:100:A:G",
            ref_allele: "A",
            alt_allele: "G",
        };
        writer.write_variant(identity.clone(), good.view()).unwrap();

        // A cohort-width mismatch, which is the refusal a caller is most likely
        // to hit. `finish` is then never reached, exactly as `run_export` would
        // leave things after propagating the error.
        let wrong_width = CallBitmaps::of(&calls("01"));
        writer
            .write_variant(identity, wrong_width.view())
            .expect_err("a mismatched width must be refused");
    }
    assert!(
        spools(dir.path()).is_empty(),
        "after a failed write: {:?}",
        spools(dir.path())
    );
}

/// A writer that has refused a variant cannot be carried on with.
///
/// The record spool and the index are two halves of the same bookkeeping, and a
/// failure between them shifts every record offset that follows. That is not a
/// file that fails to parse -- it is one whose variants decode into each
/// other's genotypes -- so continuing has to be refused rather than left to a
/// caller who reads the return value and moves on.
#[test]
fn a_writer_that_refused_a_variant_refuses_every_later_one() {
    let dir = TempDir::new().unwrap();
    let base = dir.path().join("out");
    let mut writer = PgenWriter::create(
        &base.with_extension("pgen"),
        &base.with_extension("pvar"),
        &base.with_extension("psam"),
        &samples(4),
        true,
    )
    .unwrap();

    let identity = VariantIdentity {
        chrom: "chr1",
        pos: 100,
        id: "chr1:100:A:G",
        ref_allele: "A",
        alt_allele: "G",
    };
    let good = CallBitmaps::of(&calls("012."));
    writer.write_variant(identity.clone(), good.view()).unwrap();

    let wrong_width = CallBitmaps::of(&calls("01"));
    let first = writer
        .write_variant(identity.clone(), wrong_width.view())
        .unwrap_err()
        .to_string();
    assert!(
        first.contains("2 sample(s) but the cohort has 4"),
        "{first}"
    );

    let later = writer
        .write_variant(identity, good.view())
        .expect_err("a well formed variant offered after a failure must still be refused")
        .to_string();
    assert!(
        later.contains("already failed") && later.contains("2 sample(s) but the cohort has 4"),
        "the refusal must name the original failure: {later}"
    );
}

/// `finish` is the last chance to refuse, and the only one that matters to a
/// caller who ignored the earlier error: everything up to it is spooled, and a
/// fileset published from mismatched halves looks perfectly well formed.
#[test]
fn finishing_after_a_failed_variant_is_refused_rather_than_publishing_a_fileset() {
    let dir = TempDir::new().unwrap();
    let base = dir.path().join("out");
    let mut writer = PgenWriter::create(
        &base.with_extension("pgen"),
        &base.with_extension("pvar"),
        &base.with_extension("psam"),
        &samples(4),
        true,
    )
    .unwrap();

    let identity = VariantIdentity {
        chrom: "chr1",
        pos: 100,
        id: "chr1:100:A:G",
        ref_allele: "A",
        alt_allele: "G",
    };
    let good = CallBitmaps::of(&calls("012."));
    writer.write_variant(identity.clone(), good.view()).unwrap();
    let wrong_width = CallBitmaps::of(&calls("01"));
    writer
        .write_variant(identity, wrong_width.view())
        .expect_err("a mismatched width must be refused");

    let error = writer
        .finish()
        .expect_err("a writer that failed once must not assemble a .pgen")
        .to_string();
    assert!(
        error.contains("2 sample(s) but the cohort has 4"),
        "the refusal must name the original failure: {error}"
    );
    assert!(
        std::fs::read(base.with_extension("pgen"))
            .unwrap()
            .is_empty(),
        "the .pgen must be left empty rather than holding a header for records that were never \
         indexed"
    );
}
