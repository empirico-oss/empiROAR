//! The main data track, encoding by encoding.
//!
//! Two rules shape every case here.
//!
//! **All four call classes, always.** Both known inversion traps — the storage
//! orientation ROAR applies, and the PLINK 1 versus PGEN two-bit tables — swap
//! hom-REF with hom-ALT and leave het and missing alone. A fixture that
//! contained only homozygotes would pass with either bug present, and one that
//! contained no missing calls would not notice a difflist dropping an entry.
//!
//! **Expected values are written out, not computed.** Where a case can state
//! the answer as a literal it does, because a test that derives its expectation
//! the same way the code does proves only that the code is self-consistent.

use empiroar_pgen::decode::{decode_main_track, MainTrackEncoding};
use empiroar_pgen::spec::packed_2bit_bytes;
use empiroar_pgen::{HardCallCategory, MainTrack};

use super::fixture::{
    calls, encode_difflist, four_call_classes, pack_pgen_codes, pack_plink1_codes, realistic_calls,
    write_varint, Record,
};

use HardCallCategory::{Het, HomAlt, HomRef, Missing};

fn decode(
    body: &[u8],
    encoding: MainTrackEncoding,
    sample_count: u32,
    base: Option<&[HardCallCategory]>,
) -> Vec<HardCallCategory> {
    let mut out = Vec::new();
    decode_main_track(body, encoding, sample_count, base, &mut out)
        .unwrap_or_else(|e| panic!("decode failed: {e}"));
    out
}

fn pgen(track: MainTrack) -> MainTrackEncoding {
    MainTrackEncoding::Pgen(track)
}

// ---------------------------------------------------------------------------
// Encoding 0 — uncompressed
// ---------------------------------------------------------------------------

/// The literal byte the specification's table implies: codes 0, 1, 2, 3 packed
/// low-order bits first is `0b11_10_01_00`.
#[test]
fn an_uncompressed_record_decodes_the_specifications_own_bit_order() {
    let body = [0b1110_0100u8];
    assert_eq!(
        decode(&body, pgen(MainTrack::Raw), 4, None),
        vec![HomRef, Het, HomAlt, Missing]
    );
}

/// Storage mode `0x01` reads the very same byte as a different genotype vector.
/// If this test and the one above ever agree, one of the two tables is wrong.
#[test]
fn the_same_byte_decodes_differently_under_the_plink1_table() {
    let body = [0b1110_0100u8];
    assert_eq!(
        decode(&body, MainTrackEncoding::Plink1, 4, None),
        vec![HomAlt, Missing, Het, HomRef]
    );
}

#[test]
fn a_partial_trailing_byte_decodes_only_the_samples_that_exist() {
    // Five samples occupy two bytes; the three unused slots must be ignored
    // rather than emitted as hom-REF calls for samples that do not exist.
    let categories = calls("012.1");
    let body = pack_pgen_codes(&categories);
    assert_eq!(body.len(), 2);
    assert_eq!(decode(&body, pgen(MainTrack::Raw), 5, None), categories);
}

#[test]
fn an_uncompressed_record_that_is_short_is_refused_rather_than_padded() {
    let mut out = Vec::new();
    let error = decode_main_track(&[0u8], pgen(MainTrack::Raw), 8, None, &mut out)
        .expect_err("eight samples need two bytes");
    assert!(error.to_string().contains("need 2 byte"), "{error}");
}

// ---------------------------------------------------------------------------
// Encodings 4, 6, 7 — difflist against an assumed category
// ---------------------------------------------------------------------------

/// A rare variant: almost everyone is hom-REF and only a handful of samples
/// are stored. This is the encoding that makes PGEN small, and the one whose
/// off-by-ones move a genotype onto a neighbouring sample.
#[test]
fn a_difflist_record_fills_the_assumed_category_and_patches_the_rest() {
    let categories = calls("0001002.0");
    let record = Record::difflist_outside(&categories, HomRef);

    assert_eq!(record.record_type, 4);
    assert_eq!(
        decode(
            &record.body,
            pgen(MainTrack::DifflistOutside(HomRef)),
            9,
            None
        ),
        categories
    );
}

#[test]
fn every_difflist_default_category_round_trips() {
    for (default, expected_type) in [(HomRef, 4u8), (HomAlt, 6), (Missing, 7)] {
        let categories = calls("012.012.0");
        let record = Record::difflist_outside(&categories, default);
        assert_eq!(record.record_type, expected_type);
        assert_eq!(
            decode(
                &record.body,
                pgen(MainTrack::DifflistOutside(default)),
                categories.len() as u32,
                None
            ),
            categories,
            "default {default:?}"
        );
    }
}

/// An empty difflist is a whole variant in one byte, and the encoding has to
/// stop there rather than reading a group table that is not present.
#[test]
fn an_empty_difflist_means_every_sample_is_in_the_assumed_category() {
    let body = encode_difflist(&[], 6);
    assert_eq!(body, vec![0u8]);
    assert_eq!(
        decode(&body, pgen(MainTrack::DifflistOutside(HomRef)), 6, None),
        vec![HomRef; 6]
    );
}

/// Past 64 entries the list grows a group table, and the group boundary is
/// where the two documented traps live: the size field is biased by 63, and
/// there is no delta for a group leader. A 64-entry list has one group and a
/// 65-entry list has two, so this spans the boundary exactly.
#[test]
fn a_difflist_spanning_several_groups_decodes_every_entry() {
    for entry_count in [63usize, 64, 65, 129] {
        let samples = 4000u32;
        // Spread out, so a dropped or duplicated delta moves every later
        // sample rather than landing on a neighbour that happens to match.
        let entries: Vec<(u32, HardCallCategory)> = (0..entry_count)
            .map(|i| {
                let category = match i % 3 {
                    0 => Het,
                    1 => HomAlt,
                    _ => Missing,
                };
                (7 + i as u32 * 29, category)
            })
            .collect();

        let body = encode_difflist(&entries, samples);
        let decoded = decode(
            &body,
            pgen(MainTrack::DifflistOutside(HomRef)),
            samples,
            None,
        );

        let mut expected = vec![HomRef; samples as usize];
        for (sample, category) in &entries {
            expected[*sample as usize] = *category;
        }
        assert_eq!(decoded, expected, "{entry_count} entries");
    }
}

#[test]
fn a_difflist_naming_a_sample_outside_the_cohort_is_refused() {
    let body = encode_difflist(&[(0, Het), (99, HomAlt)], 100);
    let mut out = Vec::new();
    // The list was built for 100 samples; decoding it against 50 must not
    // write past the end of the buffer.
    let error = decode_main_track(
        &body,
        pgen(MainTrack::DifflistOutside(HomRef)),
        50,
        None,
        &mut out,
    )
    .expect_err("a sample past the cohort must be refused");
    assert!(error.to_string().contains("corrupt"), "{error}");
}

#[test]
fn a_difflist_claiming_more_entries_than_there_are_samples_is_refused() {
    let mut body = Vec::new();
    write_varint(&mut body, 500);
    let mut out = Vec::new();
    let error = decode_main_track(
        &body,
        pgen(MainTrack::DifflistOutside(HomRef)),
        4,
        None,
        &mut out,
    )
    .expect_err("a difflist longer than the cohort is impossible");
    assert!(error.to_string().contains("only 4 sample"), "{error}");
}

/// A corrupted group size desynchronises the delta reader, which then reads
/// genotype bytes as sample IDs and produces plausible nonsense. The stored
/// size is checked for exactly this reason.
#[test]
fn a_difflist_whose_group_size_disagrees_with_its_deltas_is_refused() {
    let samples = 4000u32;
    let entries: Vec<(u32, HardCallCategory)> = (0..70u32)
        .map(|i| (i * 13, if i % 2 == 0 { Het } else { HomAlt }))
        .collect();
    let mut body = encode_difflist(&entries, samples);

    // The size table sits after the two group leaders (two bytes each at this
    // cohort size); corrupt its single entry.
    let size_index = 1 + 2 * 2;
    body[size_index] = body[size_index].wrapping_add(3);

    let mut out = Vec::new();
    let error = decode_main_track(
        &body,
        pgen(MainTrack::DifflistOutside(HomRef)),
        samples,
        None,
        &mut out,
    )
    .expect_err("a mis-stated group size must be caught");
    assert!(error.to_string().contains("declares"), "{error}");
}

// ---------------------------------------------------------------------------
// Encoding 1 — one bit
// ---------------------------------------------------------------------------

#[test]
fn a_one_bit_record_decodes_the_bitarray_and_then_the_difflist() {
    // Mostly hom-REF and het, with a few of each other class that can only
    // arrive through the difflist.
    let categories = calls("0101012.01010");
    let record = Record::one_bit(&categories, HomRef, Het);

    assert_eq!(record.record_type, 1);
    assert_eq!(record.body[0], 1, "categories 0 and 1");
    assert_eq!(
        decode(
            &record.body,
            pgen(MainTrack::OneBit),
            categories.len() as u32,
            None
        ),
        categories
    );
}

/// The difflist is applied *after* the bitarray and overrides it. A reader that
/// applied them the other way round would lose every rare call.
#[test]
fn the_one_bit_difflist_overrides_the_bitarray() {
    let categories = calls("00.00");
    let record = Record::one_bit(&categories, HomRef, HomAlt);
    let decoded = decode(&record.body, pgen(MainTrack::OneBit), 5, None);
    assert_eq!(decoded[2], Missing, "the difflist entry must win");
    assert_eq!(decoded, categories);
}

#[test]
fn every_legal_one_bit_category_pair_round_trips() {
    for (low, high, selector) in [
        (HomRef, Het, 1u8),
        (HomRef, HomAlt, 2),
        (HomRef, Missing, 3),
        (Het, HomAlt, 5),
        (Het, Missing, 6),
        (HomAlt, Missing, 9),
    ] {
        // Both common categories, plus one of each remaining class so the
        // difflist half is always exercised.
        let mut categories = vec![low, high, low, high];
        for extra in [HomRef, Het, HomAlt, Missing] {
            if extra != low && extra != high {
                categories.push(extra);
            }
        }
        let record = Record::one_bit(&categories, low, high);
        assert_eq!(record.body[0], selector, "{low:?}/{high:?}");
        assert_eq!(
            decode(
                &record.body,
                pgen(MainTrack::OneBit),
                categories.len() as u32,
                None
            ),
            categories,
            "{low:?}/{high:?}"
        );
    }
}

#[test]
fn an_undefined_one_bit_selector_is_refused() {
    for selector in [0u8, 4, 7, 8, 10, 255] {
        let body = vec![selector, 0x00];
        let mut out = Vec::new();
        let error = decode_main_track(&body, pgen(MainTrack::OneBit), 4, None, &mut out)
            .expect_err("selector {selector} names no category pair");
        assert!(
            error.to_string().contains("1, 2, 3, 5, 6 and 9"),
            "selector {selector}: {error}"
        );
    }
}

// ---------------------------------------------------------------------------
// Encodings 2 and 3 — LD-compressed
// ---------------------------------------------------------------------------

#[test]
fn an_ld_record_patches_its_base() {
    let base = calls("0012.0120");
    let target = calls("0.12.0110");
    let record = Record::ld(&base, &target);

    assert_eq!(record.record_type, 2);
    assert_eq!(
        decode(
            &record.body,
            pgen(MainTrack::LdDiff),
            base.len() as u32,
            Some(&base)
        ),
        target
    );
}

/// Neighbouring variants in high LD differ in only a handful of samples, and in
/// real data several of those differences are missing calls appearing or
/// disappearing. That case is the one an encoder is most likely to mishandle,
/// so it is stated explicitly rather than left to chance.
#[test]
fn an_ld_record_carries_missing_calls_in_both_directions() {
    let base = calls("012.012.01");
    let target = calls("01..0.2001");
    let record = Record::ld(&base, &target);
    let decoded = decode(
        &record.body,
        pgen(MainTrack::LdDiff),
        base.len() as u32,
        Some(&base),
    );

    assert_eq!(decoded, target);
    assert_eq!(decoded[3], Missing, "a call that stays missing");
    assert_eq!(decoded[2], Missing, "a call that becomes missing");
    assert_eq!(decoded[7], HomRef, "a call that stops being missing");
}

/// Type 3 is type 2 followed by inversion, and the order matters: the difflist
/// holds pre-inversion calls, so inverting first gives a different answer for
/// every sample the list touches.
#[test]
fn an_inverted_ld_record_inverts_after_patching_not_before() {
    let base = calls("0012.0120");
    let target = calls("2.10.2001");
    let record = Record::ld_inverted(&base, &target);

    assert_eq!(record.record_type, 3);
    let decoded = decode(
        &record.body,
        pgen(MainTrack::LdDiffInverted),
        base.len() as u32,
        Some(&base),
    );
    assert_eq!(decoded, target);

    // Prove the two orders actually disagree here, so the test would fail if
    // the implementation swapped them.
    let patched_only = decode(
        &record.body,
        pgen(MainTrack::LdDiff),
        base.len() as u32,
        Some(&base),
    );
    assert_ne!(patched_only, target);
}

#[test]
fn inversion_leaves_heterozygous_and_missing_calls_alone() {
    let base = vec![HomRef; 4];
    let target = vec![HomAlt, Het, HomRef, Missing];
    let record = Record::ld_inverted(&base, &target);
    assert_eq!(
        decode(
            &record.body,
            pgen(MainTrack::LdDiffInverted),
            4,
            Some(&base)
        ),
        target
    );
}

/// An empty LD difflist means "identical to the base", which is the cheapest
/// variant PGEN can store and a plausible place to lose the base entirely.
#[test]
fn an_ld_record_with_no_differences_reproduces_its_base_exactly() {
    let base = calls("012.012.");
    let record = Record::ld(&base, &base);
    assert_eq!(record.body, vec![0u8]);
    assert_eq!(
        decode(
            &record.body,
            pgen(MainTrack::LdDiff),
            base.len() as u32,
            Some(&base)
        ),
        base
    );
}

#[test]
fn decoding_an_ld_record_without_a_base_is_an_error_not_a_guess() {
    let mut out = Vec::new();
    let error = decode_main_track(&[0u8], pgen(MainTrack::LdDiff), 4, None, &mut out)
        .expect_err("an LD record cannot be decoded alone");
    assert!(
        error.to_string().contains("previous chromosome"),
        "the message must explain how far back a base can sit: {error}"
    );
}

#[test]
fn an_ld_base_of_the_wrong_width_is_refused() {
    let mut out = Vec::new();
    let base = vec![HomRef; 3];
    let error = decode_main_track(&[0u8], pgen(MainTrack::LdDiff), 4, Some(&base), &mut out)
        .expect_err("a base from a different cohort must be refused");
    assert!(error.to_string().contains("3 call"), "{error}");
}

// ---------------------------------------------------------------------------
// Cross-encoding agreement
// ---------------------------------------------------------------------------

/// The same genotypes, written five different ways, must decode identically.
///
/// This is the strongest internal check available: the encodings share almost
/// no code, so a bug in one shows up as a disagreement rather than as a
/// consistent-but-wrong answer across all of them.
#[test]
fn every_encoding_of_the_same_variant_decodes_to_the_same_calls() {
    let categories = realistic_calls(300, 7);
    let base = realistic_calls(300, 8);

    let raw = Record::raw(&categories);
    let one_bit = Record::one_bit(&categories, HomRef, Het);
    let difflist = Record::difflist_outside(&categories, HomRef);
    let ld = Record::ld(&base, &categories);
    let ld_inverted = Record::ld_inverted(&base, &categories);

    let n = categories.len() as u32;
    assert_eq!(decode(&raw.body, pgen(MainTrack::Raw), n, None), categories);
    assert_eq!(
        decode(&one_bit.body, pgen(MainTrack::OneBit), n, None),
        categories
    );
    assert_eq!(
        decode(
            &difflist.body,
            pgen(MainTrack::DifflistOutside(HomRef)),
            n,
            None
        ),
        categories
    );
    assert_eq!(
        decode(&ld.body, pgen(MainTrack::LdDiff), n, Some(&base)),
        categories
    );
    assert_eq!(
        decode(
            &ld_inverted.body,
            pgen(MainTrack::LdDiffInverted),
            n,
            Some(&base)
        ),
        categories
    );
}

/// A dosage track follows the main track inside the record, and `--hard-calls
/// file` reads the main track alone. Every encoding has to stop where its own
/// track ends: a reader that required the whole record to be consumed, or that
/// read past its track, would refuse or corrupt every record of an imputed
/// fileset. The LD cases patch a base that carries a dosage track too, decoded
/// from its full record exactly as the source decodes it.
#[test]
fn every_encoding_decodes_the_same_calls_with_a_dosage_track_after_it() {
    let categories = realistic_calls(300, 21);
    let base = realistic_calls(300, 22);
    let n = categories.len() as u32;
    let base_record = Record::raw(&base).with_dosage_track(0b0110_0000, 401);
    let dosage_base = decode(&base_record.body, pgen(MainTrack::Raw), n, None);
    assert_eq!(dosage_base, base);

    for (record, track) in [
        (Record::raw(&categories), MainTrack::Raw),
        (Record::one_bit(&categories, HomRef, Het), MainTrack::OneBit),
        (
            Record::difflist_outside(&categories, HomRef),
            MainTrack::DifflistOutside(HomRef),
        ),
        (Record::ld(&base, &categories), MainTrack::LdDiff),
        (
            Record::ld_inverted(&base, &categories),
            MainTrack::LdDiffInverted,
        ),
    ] {
        for bits in [0b0010_0000u8, 0b0100_0000, 0b0110_0000, 0b1110_0000] {
            let with_dosage = record.clone().with_dosage_track(bits, 97);
            let base = track.is_ld_compressed().then_some(dosage_base.as_slice());
            assert_eq!(
                decode(&with_dosage.body, pgen(track), n, base),
                categories,
                "{track:?} with dosage bits {bits:#010b}"
            );
        }
    }
}

/// Every class must actually be present in the generated data, or the tests
/// above would be weaker than they look.
#[test]
fn the_realistic_generator_produces_all_four_call_classes_and_real_missingness() {
    let categories = realistic_calls(500, 11);
    for class in [HomRef, Het, HomAlt, Missing] {
        assert!(
            categories.contains(&class),
            "{class:?} must appear in synthetic data or the inversion traps go unchecked"
        );
    }
    let missing = categories.iter().filter(|c| **c == Missing).count();
    assert!(
        (10..250).contains(&missing),
        "missingness must look like real data, not like a token single call: {missing}/500"
    );
}

#[test]
fn a_decode_buffer_is_reused_without_leaking_the_previous_variant() {
    let mut out = vec![HomAlt; 9999];
    let categories = four_call_classes();
    decode_main_track(
        &pack_pgen_codes(&categories),
        pgen(MainTrack::Raw),
        categories.len() as u32,
        None,
        &mut out,
    )
    .unwrap();
    assert_eq!(out, categories, "a reused buffer must be fully overwritten");
}

#[test]
fn the_plink1_packer_and_the_pgen_packer_produce_different_bytes() {
    let categories = four_call_classes();
    assert_ne!(
        pack_pgen_codes(&categories),
        pack_plink1_codes(&categories),
        "if these ever agree, one of the two tables has been changed to match the other"
    );
    assert_eq!(
        packed_2bit_bytes(categories.len()),
        pack_pgen_codes(&categories).len()
    );
}
