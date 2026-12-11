//! Parsing the header, and the refusals it is responsible for.
//!
//! The header is where every "this file cannot become a ROAR dataset" answer
//! has to be given, because it is the last point at which nothing has been
//! written yet. A track discovered mid-decode on a rayon worker has already
//! cost the run its other chromosomes' part files.

use std::io::Cursor;

use empiroar_core::hard_call_rule::{HardCallChoice, HardCallRule, SourceField};
use empiroar_pgen::{DatasetDimensions, PgenHeader, ProvisionalRef, StorageMode};

use super::fixture::{calls, fixed_width, four_call_classes, plink1_bed, Record, StandardBuilder};

fn dims(samples: u32, variants: u32) -> DatasetDimensions {
    DatasetDimensions { samples, variants }
}

fn parse(
    bytes: &[u8],
    samples: u32,
    variants: u32,
) -> empiroar_pgen::error::PgenResult<PgenHeader> {
    let len = bytes.len() as u64;
    PgenHeader::parse(&mut Cursor::new(bytes), len, dims(samples, variants))
}

#[test]
fn a_standard_header_reports_its_dimensions_and_record_locations() {
    let bytes = StandardBuilder::new(4)
        .push_raw(&four_call_classes())
        .push_raw(&calls("...."))
        .push_raw(&calls("2222"))
        .build();

    let header = parse(&bytes, 4, 3).unwrap();

    assert_eq!(header.mode(), StorageMode::Standard);
    assert_eq!(header.sample_count(), 4);
    assert_eq!(header.variant_count(), 3);
    assert!(!header.uses_plink1_codes());

    // Four samples pack into one byte, so records are one byte each and follow
    // one another directly.
    let first = header.record_location(0).unwrap();
    assert_eq!(first.length, 1);
    for index in 0..3u32 {
        let location = header.record_location(index).unwrap();
        assert_eq!(location.offset, first.offset + u64::from(index));
        assert_eq!(location.record_type.raw(), 0);
    }
    assert_eq!(
        first.offset + 3,
        bytes.len() as u64,
        "the last record must end at the end of the file"
    );
}

/// Records of different sizes are what the length array exists for, so a fixture
/// whose records are all one byte would not exercise it.
#[test]
fn record_offsets_accumulate_variable_lengths() {
    let bytes = StandardBuilder::new(4)
        .push(Record::with_type(0, vec![0xaa]))
        .push(Record::with_type(0, vec![0xbb, 0xcc, 0xdd]))
        .push(Record::with_type(0, vec![0xee, 0xff]))
        .build();

    let header = parse(&bytes, 4, 3).unwrap();
    let base = header.record_location(0).unwrap().offset;

    let expected = [(base, 1u64), (base + 1, 3), (base + 4, 2)];
    for (index, (offset, length)) in expected.iter().enumerate() {
        let location = header.record_location(index as u32).unwrap();
        assert_eq!(location.offset, *offset, "variant #{index} offset");
        assert_eq!(location.length, *length, "variant #{index} length");
    }
}

/// `walk_from` is the batch read path, so it must agree exactly with the
/// random-access path it exists to make cheaper.
#[test]
fn walking_consecutive_records_matches_locating_each_one() {
    let mut builder = StandardBuilder::new(9);
    for index in 0..20u8 {
        // Deliberately ragged: lengths 3 and 4 alternate.
        builder = builder.push(Record::with_type(0, vec![index; 3 + (index as usize % 2)]));
    }
    let bytes = builder.build();
    let header = parse(&bytes, 9, 20).unwrap();

    for start in [0u32, 1, 7, 19] {
        let walked: Vec<_> = header
            .walk_from(start)
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(walked.len() as u32, 20 - start);
        for (step, location) in walked.iter().enumerate() {
            let direct = header.record_location(start + step as u32).unwrap();
            assert_eq!(*location, direct, "from {start}, step {step}");
        }
    }
}

#[test]
fn every_index_width_combination_parses_the_same_records() {
    for length_bytes in 1..=4u8 {
        for eight_bit in [false, true] {
            let mut builder = StandardBuilder::new(4).length_bytes(length_bytes);
            if eight_bit {
                builder = builder.eight_bit_types();
            }
            let bytes = builder
                .push_raw(&four_call_classes())
                .push_raw(&calls("1010"))
                .build();

            let header = parse(&bytes, 4, 2)
                .unwrap_or_else(|e| panic!("{length_bytes}-byte lengths, 8-bit={eight_bit}: {e}"));
            assert_eq!(header.record_location(1).unwrap().length, 1);
        }
    }
}

#[test]
fn a_fixed_width_pgen_needs_no_index_arrays() {
    let variants = vec![four_call_classes(), calls("...."), calls("0000")];
    let bytes = fixed_width(4, &variants);

    let header = parse(&bytes, 4, 3).unwrap();
    assert_eq!(header.mode(), StorageMode::FixedWidth);
    assert!(!header.uses_plink1_codes());
    assert_eq!(header.provisional_ref(), ProvisionalRef::NoneProvisional);

    for index in 0..3u32 {
        let location = header.record_location(index).unwrap();
        assert_eq!(location.offset, 12 + u64::from(index));
        assert_eq!(location.length, 1);
        assert_eq!(location.record_type.raw(), 0);
    }
}

/// A `.bed` really is a valid `.pgen`, and it is the one mode where the file
/// stores no dimensions at all.
#[test]
fn a_plink1_body_is_read_with_dimensions_from_the_companions() {
    let variants = vec![four_call_classes(), calls("2.10")];
    let bytes = plink1_bed(&variants);

    let header = parse(&bytes, 4, 2).unwrap();
    assert_eq!(header.mode(), StorageMode::Plink1Bed);
    assert!(
        header.uses_plink1_codes(),
        "mode 0x01 must select PLINK 1's inverted two-bit table"
    );
    assert_eq!(
        header.provisional_ref(),
        ProvisionalRef::AllProvisional,
        "a PLINK 1 fileset does not track REF versus ALT, so nothing in it is trusted"
    );
    assert_eq!(header.record_location(0).unwrap().offset, 3);
    assert_eq!(header.record_location(1).unwrap().offset, 4);
}

/// The file length is the only cross-check mode `0x01` allows, and it catches
/// the failure that matters: companions from a different dataset.
#[test]
fn a_plink1_body_whose_length_disagrees_with_the_companions_is_refused() {
    let bytes = plink1_bed(&[four_call_classes(), calls("2.10")]);

    let error = parse(&bytes, 4, 3).unwrap_err().to_string();
    assert!(
        error.contains("does not belong to this .pgen"),
        "the refusal must say what is wrong: {error}"
    );

    // A wrong sample count changes the record width, which the same check sees.
    assert!(parse(&bytes, 8, 2).is_err());
}

#[test]
fn a_header_that_disagrees_with_its_companions_is_refused_by_name() {
    let bytes = StandardBuilder::new(4)
        .push_raw(&four_call_classes())
        .build();

    let samples = parse(&bytes, 5, 1).unwrap_err().to_string();
    assert!(samples.contains(".psam"), "{samples}");
    assert!(samples.contains('4') && samples.contains('5'), "{samples}");

    let variants = parse(&bytes, 4, 2).unwrap_err().to_string();
    assert!(variants.contains(".pvar"), "{variants}");
}

#[test]
fn a_file_that_is_not_a_pgen_is_refused_on_its_magic_number() {
    let error = parse(b"not a pgen at all", 4, 1).unwrap_err().to_string();
    assert!(error.contains("6c 1b"), "{error}");
}

#[test]
fn allele_counts_in_the_header_mean_multiallelic_and_are_refused() {
    let bytes = StandardBuilder::new(4)
        .push_raw(&four_call_classes())
        .build_with_allele_counts();

    let error = parse(&bytes, 4, 1).unwrap_err().to_string();
    assert!(error.contains("multiallelic"), "{error}");
    assert!(error.contains("multiallelics=-"), "{error}");
}

/// Mixed provisional-REF needs a per-row flag, and ROAR records one coding
/// decision per dataset. Flattening it would silently claim rows are trusted
/// that are not.
#[test]
fn a_mixture_of_provisional_reference_alleles_is_refused() {
    let bytes = StandardBuilder::new(4)
        .provisional_ref(3)
        .push_raw(&four_call_classes())
        .build();

    let error = parse(&bytes, 4, 1).unwrap_err().to_string();
    assert!(error.contains("only *some*"), "{error}");
    assert!(error.contains("--real-ref-alleles"), "{error}");
}

#[test]
fn each_provisional_reference_setting_is_carried_through() {
    for (bits, expected) in [
        (0u8, ProvisionalRef::InPvar),
        (1, ProvisionalRef::NoneProvisional),
        (2, ProvisionalRef::AllProvisional),
    ] {
        let bytes = StandardBuilder::new(4)
            .provisional_ref(bits)
            .push_raw(&four_call_classes())
            .build();
        assert_eq!(parse(&bytes, 4, 1).unwrap().provisional_ref(), expected);
    }
}

/// Refusing at header-parse time is the point: the variant index makes the
/// offending record findable in a file with tens of millions of them. A dosage
/// track beside the refused one changes nothing.
#[test]
fn an_unsupported_track_is_refused_before_any_record_is_decoded() {
    for (type_byte, needle) in [
        (0b0000_1000u8, "multiallelic hard-calls"),
        (0b0110_1000, "multiallelic hard-calls"),
        (0b0001_0000, "hard-call phase"),
        (0b0111_0000, "hard-call phase"),
        (0b1001_0000, "hard-call phase"),
    ] {
        let bytes = StandardBuilder::new(4)
            .eight_bit_types()
            .push_raw(&four_call_classes())
            .push_raw(&four_call_classes())
            .push(Record::with_type(type_byte, vec![0x00]))
            .build();

        let error = parse(&bytes, 4, 3).unwrap_err().to_string();
        assert!(error.contains(needle), "type {type_byte:#010b}: {error}");
        assert!(
            error.contains("variant #2"),
            "the refusal must locate the record: {error}"
        );
        assert!(
            error.contains("plink2"),
            "the refusal must name the re-export that avoids it: {error}"
        );
    }
}

fn dosage_fileset(dosage_bits: u8) -> Vec<u8> {
    StandardBuilder::new(4)
        .push_raw(&four_call_classes())
        .push(Record::raw(&four_call_classes()).with_dosage_track(dosage_bits, 9))
        .build()
}

/// Bits 5-7 are reported rather than refused, and the report is what makes a
/// choice required: there is no default for a fileset that carries dosages.
#[test]
fn a_dosage_track_makes_a_hard_call_choice_required() {
    for bits in [
        0b0010_0000u8,
        0b0100_0000,
        0b0110_0000,
        0b1000_0000,
        0b1110_0000,
    ] {
        let header = parse(&dosage_fileset(bits), 4, 2)
            .unwrap_or_else(|e| panic!("dosage bits {bits:#010b} must parse: {e}"));

        assert_eq!(
            header
                .resolve_hard_calls("cohort.pgen", None)
                .unwrap_err()
                .to_string(),
            "cohort.pgen stores dosages as well as hard calls. Choose how hard calls are made:\n  \
             --hard-calls file          use the hard-call track as written; the dosages are \
             ignored\nempiroar analyses hard calls only; the dosages stay in cohort.pgen and are \
             not copied.",
            "dosage bits {bits:#010b}"
        );
        assert_eq!(
            header.resolve_hard_calls("cohort.pgen", Some(HardCallChoice::File)),
            Ok(HardCallRule::file(SourceField::HardCallTrack)),
            "dosage bits {bits:#010b}"
        );
    }
}

/// Every storage mode without a dosage track holds hard calls only, so no
/// choice reads the hard-call track, exactly as `file` does.
#[test]
fn a_fileset_without_a_dosage_track_implies_file() {
    let variants = vec![four_call_classes(), calls("2.10")];
    for (mode, header) in [
        (
            "0x10",
            parse(
                &StandardBuilder::new(4)
                    .push_raw(&variants[0])
                    .push_raw(&variants[1])
                    .build(),
                4,
                2,
            ),
        ),
        ("0x02", parse(&fixed_width(4, &variants), 4, 2)),
        ("0x01", parse(&plink1_bed(&variants), 4, 2)),
    ] {
        let header = header.unwrap();
        for choice in [None, Some(HardCallChoice::File)] {
            assert_eq!(
                header.resolve_hard_calls("cohort.pgen", choice),
                Ok(HardCallRule::file(SourceField::HardCallTrack)),
                "mode {mode}, {choice:?}"
            );
        }
    }
}

/// The track is read past, never decoded, so the rules that would read it are
/// refused with the reason, with or without dosages present.
#[test]
fn probability_and_dosage_are_refused_with_their_reasons() {
    let hard_calls_only = parse(
        &StandardBuilder::new(4)
            .push_raw(&four_call_classes())
            .build(),
        4,
        1,
    )
    .unwrap();
    let with_dosages = parse(&dosage_fileset(0b0110_0000), 4, 2).unwrap();

    for (choice, reason) in [
        (
            HardCallChoice::Probability {
                min_probability: 0.9,
            },
            "--hard-calls probability cannot be used with cohort.pgen: a PGEN fileset stores no \
             genotype probabilities. Choose one of:\n  --hard-calls file          use the \
             hard-call track as written",
        ),
        (
            HardCallChoice::Dosage {
                max_dosage_distance: 0.1,
            },
            "--hard-calls dosage cannot be used with cohort.pgen: empiroar reads only the \
             hard-call track of a PGEN fileset. Choose one of:\n  --hard-calls file          \
             use the hard-call track as written",
        ),
    ] {
        let without = hard_calls_only
            .resolve_hard_calls("cohort.pgen", Some(choice))
            .unwrap_err()
            .to_string();
        assert_eq!(without, reason);

        let with = with_dosages
            .resolve_hard_calls("cohort.pgen", Some(choice))
            .unwrap_err()
            .to_string();
        assert_eq!(with, format!("{reason}; the dosages are ignored"));
    }
}

/// The shape an imputed fileset takes: a self-contained record carrying
/// dosages, then LD records patching it that carry dosages of their own. The
/// base is chosen by the main-track bits alone.
#[test]
fn an_ld_record_resolves_a_base_that_carries_a_dosage_track() {
    let bytes = StandardBuilder::new(4)
        .push(Record::with_type(0x60, vec![0x1b, 0xff, 0xff]))
        .push(Record::with_type(0x62, vec![0x00, 0xff]))
        .push(Record::with_type(0x63, vec![0x00]))
        .build();
    let header = parse(&bytes, 4, 3).unwrap();

    assert_eq!(header.ld_base_of(1).unwrap(), Some(0));
    assert_eq!(header.ld_base_of(2).unwrap(), Some(0));
}

#[test]
fn the_reserved_main_track_encoding_is_refused_at_parse_time() {
    let bytes = StandardBuilder::new(4)
        .push_raw(&four_call_classes())
        .push(Record::with_type(5, vec![0x00]))
        .build();

    let error = parse(&bytes, 4, 2).unwrap_err().to_string();
    assert!(error.contains("reserved"), "{error}");
}

/// A truncated upload is the realistic way a PGEN goes wrong in a cloud
/// pipeline, and it must be caught by name rather than as a mid-decode read
/// failure on a worker thread.
#[test]
fn a_record_running_past_the_end_of_the_file_is_refused() {
    let bytes = StandardBuilder::new(4)
        .push_raw(&four_call_classes())
        .push_raw(&four_call_classes())
        .build();

    // Drop the final record's byte.
    let truncated = &bytes[..bytes.len() - 1];
    let error = PgenHeader::parse(
        &mut Cursor::new(truncated),
        truncated.len() as u64,
        dims(4, 2),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("truncated"), "{error}");
}

#[test]
fn a_header_cut_short_is_reported_as_truncation_rather_than_corruption() {
    let bytes = StandardBuilder::new(4)
        .push_raw(&four_call_classes())
        .build();
    for cut in [1usize, 3, 8, 12] {
        let slice = &bytes[..cut];
        let error = PgenHeader::parse(&mut Cursor::new(slice), slice.len() as u64, dims(4, 1))
            .expect_err("a header cut at {cut} bytes must not parse");
        let text = error.to_string();
        assert!(
            text.contains("ended while reading") || text.contains("6c 1b"),
            "cut at {cut}: {text}"
        );
    }
}

// ---------------------------------------------------------------------------
// LD base resolution
// ---------------------------------------------------------------------------

/// A self-contained record has no base to resolve.
#[test]
fn a_record_that_is_not_ld_compressed_has_no_ld_base() {
    let bytes = StandardBuilder::new(4)
        .push_raw(&four_call_classes())
        .build();
    let header = parse(&bytes, 4, 1).unwrap();
    assert_eq!(header.ld_base_of(0).unwrap(), None);
}

/// The two wrong answers this guards against: `index - 1`, and "the most recent
/// type 0". A run of LD records all patch the same base, and types 1, 4, 6 and 7
/// are self-contained bases too.
#[test]
fn the_ld_base_is_the_most_recent_self_contained_record_not_the_previous_one() {
    let bytes = StandardBuilder::new(4)
        .push(Record::with_type(0, vec![0x1b])) // #0 raw, a base
        .push(Record::with_type(2, vec![0x00])) // #1 LD
        .push(Record::with_type(3, vec![0x00])) // #2 LD, inverted
        .push(Record::with_type(2, vec![0x00])) // #3 LD
        .build();
    let header = parse(&bytes, 4, 4).unwrap();

    for index in 1..4u32 {
        assert_eq!(
            header.ld_base_of(index).unwrap(),
            Some(0),
            "variant #{index} patches the most recent non-LD record, not the previous record"
        );
    }
}

#[test]
fn a_difflist_or_one_bit_record_can_serve_as_an_ld_base() {
    for base_type in [1u8, 4, 6, 7] {
        let bytes = StandardBuilder::new(4)
            .push(Record::with_type(0, vec![0x1b]))
            .push(Record::with_type(base_type, vec![0x00]))
            .push(Record::with_type(2, vec![0x00]))
            .build();
        let header = parse(&bytes, 4, 3).unwrap();

        assert_eq!(
            header.ld_base_of(2).unwrap(),
            Some(1),
            "record type {base_type} is self-contained, so a scan for type 0 would walk past it \
             and resolve every later variant against the wrong base"
        );
    }
}

/// "The first variant of a variant block ... cannot be LD-compressed", which is
/// what makes the backward scan terminate. A file that breaks the rule is
/// corrupt, and saying so beats looping to the start of the file.
#[test]
fn an_ld_chain_with_no_base_in_its_block_is_refused() {
    let bytes = StandardBuilder::new(4)
        .push(Record::with_type(2, vec![0x00]))
        .push(Record::with_type(2, vec![0x00]))
        .build();
    let header = parse(&bytes, 4, 2).unwrap();

    let error = header.ld_base_of(1).unwrap_err().to_string();
    assert!(error.contains("corrupt"), "{error}");
    assert!(error.contains("variant block"), "{error}");
}

#[test]
fn asking_for_a_variant_past_the_end_is_an_error_rather_than_a_panic() {
    let bytes = StandardBuilder::new(4)
        .push_raw(&four_call_classes())
        .build();
    let header = parse(&bytes, 4, 1).unwrap();

    let error = header.record_location(1).unwrap_err().to_string();
    assert!(error.contains("holds 1"), "{error}");
}
