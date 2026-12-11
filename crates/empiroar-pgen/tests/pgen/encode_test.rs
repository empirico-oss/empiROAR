//! The record encoder: what it chooses, and whether the bytes decode back.
//!
//! # The two independent checks, and why both are needed
//!
//! A round trip through [`decode_main_track`] proves the encoder and the
//! decoder agree. That is worth something, because the decoder's own tests are
//! anchored on byte fixtures laid out from the specification and re-checked
//! against real `plink2` by the oracle -- but on its own it would still pass if
//! both halves shared one wrong reading of the format.
//!
//! So the cross-check below compares the encoder's bytes against
//! [`crate::fixture`]'s, which is a second implementation written for the
//! decoder's tests and derived from the
//! specification rather than from it. Two implementations agreeing byte for
//! byte, one of them already validated externally, is a much stronger claim
//! than a round trip.

use empiroar_pgen::decode::decode_main_track;
use empiroar_pgen::encode::{choose_record, EncodeScratch};
use empiroar_pgen::spec::packed_2bit_bytes;
use empiroar_pgen::{HardCallCategory, MainTrack, MainTrackEncoding, RecordType};

use super::fixture::{calls, realistic_calls, CallBitmaps, Record};

/// Encode one variant and decode it straight back.
fn round_trip(
    categories: &[HardCallCategory],
    scratch: &mut EncodeScratch,
    base: Option<&[HardCallCategory]>,
) -> (MainTrack, usize) {
    let bitmaps = CallBitmaps::of(categories);
    let (type_byte, body) = choose_record(&bitmaps.view(), scratch);
    let track = RecordType::new(type_byte)
        .main_track()
        .expect("the encoder must emit a type the reader accepts");
    let length = body.len();

    let mut decoded = Vec::new();
    decode_main_track(
        body,
        MainTrackEncoding::Pgen(track),
        categories.len() as u32,
        base,
        &mut decoded,
    )
    .unwrap_or_else(|e| panic!("{track:?} record did not decode: {e}"));
    assert_eq!(
        decoded, categories,
        "{track:?} record decoded to different calls"
    );
    (track, length)
}

/// A variant with a handful of carriers is what a difflist exists for.
#[test]
fn a_rare_variant_is_stored_as_a_difflist_outside_hom_ref() {
    let mut categories = vec![HardCallCategory::HomRef; 1000];
    categories[17] = HardCallCategory::Het;
    categories[402] = HardCallCategory::HomAlt;
    categories[899] = HardCallCategory::Missing;

    let mut scratch = EncodeScratch::new();
    let (track, length) = round_trip(&categories, &mut scratch, None);

    assert_eq!(
        track,
        MainTrack::DifflistOutside(HardCallCategory::HomRef),
        "three carriers in a thousand samples must not be stored raw"
    );
    assert!(
        length < packed_2bit_bytes(1000) / 10,
        "a three-entry difflist took {length} bytes against a {} byte raw record",
        packed_2bit_bytes(1000)
    );
}

/// The mirror image: a minor-encoded ROAR row decodes to a cohort that is
/// almost entirely hom-ALT, and encoding 6 is what keeps it small. Carrying the
/// complete candidate set rather than only encoding 4 is what makes this work.
#[test]
fn an_almost_all_hom_alt_variant_is_stored_as_a_difflist_outside_hom_alt() {
    let mut categories = vec![HardCallCategory::HomAlt; 1000];
    categories[3] = HardCallCategory::HomRef;
    categories[500] = HardCallCategory::Het;
    categories[777] = HardCallCategory::Missing;

    let mut scratch = EncodeScratch::new();
    let (track, length) = round_trip(&categories, &mut scratch, None);

    assert_eq!(track, MainTrack::DifflistOutside(HardCallCategory::HomAlt));
    assert!(length < packed_2bit_bytes(1000) / 10, "{length} bytes");
}

/// A cohort split between two categories has no small difflist, but it does
/// have a bitarray: one bit per sample against raw's two.
#[test]
fn a_balanced_two_category_variant_is_stored_one_bit() {
    let mut categories = vec![HardCallCategory::HomRef; 800];
    for (index, category) in categories.iter_mut().enumerate() {
        if index % 2 == 0 {
            *category = HardCallCategory::Het;
        }
    }
    // A few of a third category, so the difflist is exercised rather than empty.
    categories[11] = HardCallCategory::Missing;
    categories[603] = HardCallCategory::HomAlt;

    let mut scratch = EncodeScratch::new();
    let (track, length) = round_trip(&categories, &mut scratch, None);

    assert_eq!(track, MainTrack::OneBit);
    assert!(
        length < packed_2bit_bytes(800),
        "a 1-bit record must beat the {} byte raw record, took {length}",
        packed_2bit_bytes(800)
    );
}

/// All four categories in roughly equal measure leaves nothing to exploit, and
/// raw is then genuinely the smallest thing the format offers.
#[test]
fn a_four_way_split_falls_back_to_raw() {
    let categories: Vec<HardCallCategory> = (0..800)
        .map(|index| match index % 4 {
            0 => HardCallCategory::HomRef,
            1 => HardCallCategory::Het,
            2 => HardCallCategory::HomAlt,
            _ => HardCallCategory::Missing,
        })
        .collect();

    let mut scratch = EncodeScratch::new();
    let (track, length) = round_trip(&categories, &mut scratch, None);

    assert_eq!(track, MainTrack::Raw);
    assert_eq!(length, packed_2bit_bytes(800));
}

/// A variant that barely differs from its predecessor is what LD compression is
/// for, and the base is the previous *record*, not the previous call vector.
#[test]
fn a_variant_close_to_its_predecessor_is_stored_ld_compressed() {
    let base = realistic_calls(600, 7);
    let mut target = base.clone();
    target[42] = HardCallCategory::Missing;
    target[311] = HardCallCategory::Het;

    let mut scratch = EncodeScratch::new();
    round_trip(&base, &mut scratch, None);
    let (track, length) = round_trip(&target, &mut scratch, Some(&base));

    assert_eq!(track, MainTrack::LdDiff);
    assert!(length < 32, "a two-entry difference took {length} bytes");
}

/// The inverted form exists for a record whose reference allele points the
/// other way from its base. Its difflist carries pre-inversion calls, so an
/// encoder that inverted after listing rather than before would produce a
/// record that decodes to the complement of the truth.
#[test]
fn a_variant_inverted_against_its_base_is_stored_inverted_ld() {
    let base = realistic_calls(600, 11);
    let target: Vec<HardCallCategory> = base.iter().map(|c| c.inverted()).collect();

    let mut scratch = EncodeScratch::new();
    round_trip(&base, &mut scratch, None);
    let (track, length) = round_trip(&target, &mut scratch, Some(&base));

    assert_eq!(track, MainTrack::LdDiffInverted);
    assert!(
        length < 8,
        "a pure inversion should be an empty difflist, took {length} bytes"
    );
}

/// The specification forbids the first record of a variant block from being
/// LD-compressed, because `ld_base_of` scans backwards only to the block start.
#[test]
fn dropping_the_base_forbids_an_ld_record() {
    let base = realistic_calls(600, 13);
    let mut target = base.clone();
    target[42] = HardCallCategory::Missing;

    let mut scratch = EncodeScratch::new();
    round_trip(&base, &mut scratch, None);
    scratch.drop_ld_base();

    let (track, _) = round_trip(&target, &mut scratch, None);
    assert!(
        !track.is_ld_compressed(),
        "after the base is dropped the encoder chose {track:?}, which needs one"
    );
}

/// An LD record cannot become the next base: it is not self-contained, and a
/// reader resolving a base walks back past it. So a run of near-identical
/// variants must all diff against the same self-contained record.
#[test]
fn an_ld_record_does_not_become_the_next_base() {
    let first = realistic_calls(600, 17);
    let mut second = first.clone();
    second[10] = HardCallCategory::Missing;
    let mut third = second.clone();
    third[20] = HardCallCategory::HomAlt;

    let mut scratch = EncodeScratch::new();
    round_trip(&first, &mut scratch, None);
    let (second_track, _) = round_trip(&second, &mut scratch, Some(&first));
    assert_eq!(second_track, MainTrack::LdDiff);

    // `first` remains the base, so this is the record the third variant is
    // decoded against -- passing `second` here would be the bug this pins.
    let (third_track, _) = round_trip(&third, &mut scratch, Some(&first));
    assert_eq!(third_track, MainTrack::LdDiff);
}

/// Group geometry: a difflist groups entries in 64s, stores each group's byte
/// size biased by 63, and omits the last group's size. Every boundary around
/// that is a place to be off by one.
#[test]
fn difflist_group_boundaries_round_trip() {
    for entries in [0usize, 1, 63, 64, 65, 127, 128, 129] {
        let mut categories = vec![HardCallCategory::HomRef; 4000];
        for slot in 0..entries {
            // Spread out, so the deltas are multi-byte varints rather than 1.
            categories[slot * 7 + 1] = match slot % 3 {
                0 => HardCallCategory::Het,
                1 => HardCallCategory::HomAlt,
                _ => HardCallCategory::Missing,
            };
        }
        let mut scratch = EncodeScratch::new();
        round_trip(&categories, &mut scratch, None);
    }
}

/// The group-size byte, exercised with a value that carries information.
///
/// `difflist.rs` singles the bias out as the field easiest to get wrong, and
/// every other case here leaves it unexercised: their entries are close enough
/// together that every delta is one byte, so a full group is exactly 63 bytes
/// and the stored size is exactly the bias subtracted from itself. A writer
/// that omitted the bias, or applied it twice, would still pass all of them.
/// Carriers spaced wide enough to need two-byte deltas is what tells them
/// apart.
#[test]
fn a_group_of_widely_spaced_entries_stores_a_non_zero_group_size() {
    const SAMPLE_COUNT: usize = 40_000;
    // Past 127, so each delta is a two-byte varint rather than one.
    const GAP: usize = 300;
    // One past a group, so a size is stored at all: the last group's is not.
    const ENTRIES: usize = 65;

    let mut categories = vec![HardCallCategory::HomRef; SAMPLE_COUNT];
    for slot in 0..ENTRIES {
        categories[slot * GAP] = match slot % 3 {
            0 => HardCallCategory::Het,
            1 => HardCallCategory::HomAlt,
            _ => HardCallCategory::Missing,
        };
    }

    let mut scratch = EncodeScratch::new();
    let (track, _) = round_trip(&categories, &mut scratch, None);
    assert_eq!(
        track,
        MainTrack::DifflistOutside(HardCallCategory::HomRef),
        "{ENTRIES} carriers is well inside the {} entry cap for this cohort",
        SAMPLE_COUNT / 8
    );

    // Re-encoded against a fresh scratch, because the round trip above left
    // this variant as the LD base and a second pass would diff against itself.
    let mut scratch = EncodeScratch::new();
    let bitmaps = CallBitmaps::of(&categories);
    let (_, body) = choose_record(&bitmaps.view(), &mut scratch);

    // The layout ahead of the size table: the entry count, then one absolute
    // leader per group.
    let (length, length_bytes) =
        empiroar_pgen::spec::read_varint(body, 0).expect("a difflist begins with its length");
    assert_eq!(length, ENTRIES as u64);
    let groups = ENTRIES.div_ceil(64);
    let sizes_at =
        length_bytes + groups * empiroar_pgen::spec::difflist_id_bytes(SAMPLE_COUNT as u32);

    // 63 deltas of two bytes each, less the bias.
    assert_eq!(
        body[sizes_at], 63,
        "a group whose deltas occupy 126 bytes must store 126 - 63, not 0 and not 126"
    );
}

/// The group-leader width changes at 2^8 and 2^16 samples, and the
/// specification puts the boundary such that exactly 256 still fits one byte.
#[test]
fn difflist_leader_width_boundaries_round_trip() {
    for sample_count in [255usize, 256, 257, 65_535, 65_536, 65_537] {
        let mut categories = vec![HardCallCategory::HomRef; sample_count];
        categories[0] = HardCallCategory::Het;
        categories[sample_count / 2] = HardCallCategory::HomAlt;
        categories[sample_count - 1] = HardCallCategory::Missing;

        let mut scratch = EncodeScratch::new();
        round_trip(&categories, &mut scratch, None);
    }
}

/// Degenerate cohorts, each of which removes a category the encoder might
/// assume is present.
#[test]
fn single_category_cohorts_round_trip() {
    let cases = [
        vec![HardCallCategory::HomRef; 300],
        vec![HardCallCategory::Het; 300],
        vec![HardCallCategory::HomAlt; 300],
        vec![HardCallCategory::Missing; 300],
        calls("0"),
        calls("."),
        calls("012."),
    ];
    for categories in cases {
        let mut scratch = EncodeScratch::new();
        round_trip(&categories, &mut scratch, None);
    }
}

/// The header reserves a fixed number of bytes per record length, sized from
/// the raw record width. A candidate larger than raw would overflow it.
#[test]
fn no_record_is_larger_than_a_raw_one() {
    for seed in 0..40u64 {
        // A fresh scratch per variant, so no LD base exists and `round_trip`
        // can decode without one. The LD forms are bounded by the same argument
        // and covered by the cases above.
        let mut scratch = EncodeScratch::new();
        let categories = realistic_calls(500, seed);
        let (_, length) = round_trip(&categories, &mut scratch, None);
        assert!(
            length <= packed_2bit_bytes(500),
            "seed {seed} produced a {length} byte record against a {} byte raw one",
            packed_2bit_bytes(500)
        );
    }
}

/// The length prefix of the difflist a record carries, or `None` for raw.
///
/// Read straight off the bytes rather than asked of the encoder, because these
/// are the numbers an external tool checks and the point is to check them the
/// way it does.
fn difflist_length(track: MainTrack, body: &[u8], sample_count: u32) -> Option<u64> {
    let at = match track {
        MainTrack::Raw => return None,
        // The selector byte, then one bit per sample.
        MainTrack::OneBit => 1 + empiroar_pgen::spec::bitarray_bytes(sample_count as usize),
        _ => 0,
    };
    Some(
        empiroar_pgen::spec::read_varint(body, at)
            .expect("a difflist begins with its length")
            .0,
    )
}

/// A difflist longer than the format allows decodes perfectly and is still an
/// invalid file: `plink2 --validate` refuses it while plink2's own reader,
/// `--export vcf` and `--pgen-diff` all accept it. So the caps cannot be
/// checked by round-tripping, and this pins them directly.
///
/// The numbers were measured against plink2 across six cohort sizes; see
/// `max_difflist_entries`. A regression here is a file every other tool
/// rejects, which is the worst failure this crate has, so it is asserted over a
/// sweep rather than at one point.
#[test]
fn no_difflist_exceeds_the_length_the_format_allows() {
    for sample_count in [160usize, 320, 400, 640, 1000, 1600] {
        let standalone_cap = sample_count as u64 / 8;
        let one_bit_cap = (sample_count as u64 / 16).saturating_sub(1);

        // Sweep the interesting region: from far below either cap to well past
        // both, so the chooser is forced to give up difflists partway through.
        for outside in (0..sample_count / 4).step_by(3) {
            let mut categories = vec![HardCallCategory::HomRef; sample_count];
            // Half het, so the 1-bit encoding is in contention alongside the
            // difflist-outside ones.
            for index in (0..sample_count).step_by(2) {
                categories[index] = HardCallCategory::Het;
            }
            for (slot, category) in categories.iter_mut().enumerate().take(outside) {
                *category = if slot % 2 == 0 {
                    HardCallCategory::HomAlt
                } else {
                    HardCallCategory::Missing
                };
            }

            let mut scratch = EncodeScratch::new();
            let bitmaps = CallBitmaps::of(&categories);
            let (type_byte, body) = choose_record(&bitmaps.view(), &mut scratch);
            let track = RecordType::new(type_byte).main_track().unwrap();
            let Some(length) = difflist_length(track, body, sample_count as u32) else {
                continue;
            };
            let cap = if track == MainTrack::OneBit {
                one_bit_cap
            } else {
                standalone_cap
            };
            assert!(
                length <= cap,
                "N={sample_count}, {outside} outside: {track:?} carries {length} difflist \
                 entries against a cap of {cap}"
            );
        }
    }
}

/// The same sweep for the two LD tracks, which the one above cannot reach.
///
/// Worth its own case because the LD candidates are the ones whose entry count
/// is *predicted* by cardinality algebra rather than counted from a
/// materialised set. If that algebra ever under-counts, the cap is applied to
/// the wrong number and the record that gets written is one plink2 refuses. A
/// sweep that never establishes a base -- which is what a fresh `EncodeScratch`
/// per variant gives you -- would exercise neither.
#[test]
fn no_ld_difflist_exceeds_the_length_the_format_allows() {
    for sample_count in [160usize, 400, 1000] {
        let cap = sample_count as u64 / 8;

        // Half het, so no difflist-outside candidate is cheap and the LD forms
        // are the ones in contention.
        let mut base = vec![HardCallCategory::HomRef; sample_count];
        for index in (0..sample_count).step_by(2) {
            base[index] = HardCallCategory::Het;
        }

        for differing in (0..sample_count / 4).step_by(3) {
            let mut target = base.clone();
            for (slot, call) in target.iter_mut().enumerate().take(differing) {
                *call = match slot % 3 {
                    0 => HardCallCategory::HomAlt,
                    1 => HardCallCategory::Missing,
                    _ => HardCallCategory::HomRef,
                };
            }

            let mut scratch = EncodeScratch::new();
            round_trip(&base, &mut scratch, None);
            let bitmaps = CallBitmaps::of(&target);
            let (type_byte, body) = choose_record(&bitmaps.view(), &mut scratch);
            let track = RecordType::new(type_byte).main_track().unwrap();
            if !track.is_ld_compressed() {
                continue;
            }
            let length = difflist_length(track, body, sample_count as u32).unwrap();
            assert!(
                length <= cap,
                "N={sample_count}, {differing} differing: {track:?} carries {length} entries \
                 against a cap of {cap}"
            );
        }
    }
}

/// The cap is a constraint, not a preference: a variant just past it must still
/// be written, as something else.
#[test]
fn a_variant_past_the_difflist_cap_is_still_written() {
    let sample_count = 800;
    let mut categories = vec![HardCallCategory::HomRef; sample_count];
    // Comfortably past N/8 non-hom-REF calls, where a difflist would be
    // smaller than raw but is not allowed.
    for slot in 0..sample_count / 5 {
        categories[slot * 4] = HardCallCategory::Het;
    }

    let mut scratch = EncodeScratch::new();
    let (track, length) = round_trip(&categories, &mut scratch, None);
    assert_ne!(
        track,
        MainTrack::DifflistOutside(HardCallCategory::HomRef),
        "a difflist this long is not a legal record however small it would be"
    );
    assert!(length <= packed_2bit_bytes(sample_count));
}

/// The encoder's bytes against a second implementation of the same layouts.
///
/// `fixture.rs` was written to test the decoder, from the specification. Where both produce the same record type they
/// must produce the same bytes; a disagreement means one of them has misread
/// the format, and the fixture is the one the oracle has already checked
/// against real plink2.
#[test]
fn the_encoder_agrees_with_the_specification_fixtures() {
    for seed in 0..40u64 {
        // Fresh per variant so no LD base is carried over; the LD forms have
        // their own cross-check below, where the base is explicit.
        let mut scratch = EncodeScratch::new();
        let categories = realistic_calls(300, seed);
        let bitmaps = CallBitmaps::of(&categories);
        let (type_byte, body) = choose_record(&bitmaps.view(), &mut scratch);
        let track = RecordType::new(type_byte).main_track().unwrap();

        let expected = match track {
            MainTrack::Raw => Record::raw(&categories),
            MainTrack::DifflistOutside(default) => Record::difflist_outside(&categories, default),
            MainTrack::OneBit => {
                // The fixture takes the pair explicitly, so read back the one
                // the encoder chose rather than guessing it.
                let (low, high) = super::fixture::one_bit_pair_of(body[0]);
                Record::one_bit(&categories, low, high)
            }
            other => panic!("no base was set, so {other:?} cannot have been chosen"),
        };

        assert_eq!(
            expected.record_type, type_byte,
            "seed {seed}: fixture and encoder disagree about the record type"
        );
        assert_eq!(
            expected.body, body,
            "seed {seed}: {track:?} bytes differ from the specification fixture"
        );
    }
}

/// The same cross-check for the two LD forms, which need a base to exist.
#[test]
fn the_ld_encodings_agree_with_the_specification_fixtures() {
    let mut scratch = EncodeScratch::new();
    let base = realistic_calls(300, 3);
    round_trip(&base, &mut scratch, None);

    let mut target = base.clone();
    target[7] = HardCallCategory::Missing;
    target[199] = HardCallCategory::HomAlt;

    let bitmaps = CallBitmaps::of(&target);
    let (type_byte, body) = choose_record(&bitmaps.view(), &mut scratch);
    assert_eq!(type_byte, 2, "a two-call difference must be an LD record");
    assert_eq!(Record::ld(&base, &target).body, body);

    let inverted: Vec<HardCallCategory> = base.iter().map(|c| c.inverted()).collect();
    let bitmaps = CallBitmaps::of(&inverted);
    let (type_byte, body) = choose_record(&bitmaps.view(), &mut scratch);
    assert_eq!(
        type_byte, 3,
        "a pure inversion must be an inverted LD record"
    );
    assert_eq!(Record::ld_inverted(&base, &inverted).body, body);
}
