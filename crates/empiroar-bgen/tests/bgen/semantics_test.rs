//! The decode table, which is the specification.
//!
//! Every literal here is derived from the BGEN v1.2 document rather than from
//! the implementation. A test that asserted what the code currently does would
//! pass just as happily with the probabilities permuted.

use empiroar_bgen::semantics::{
    alt_copies_in_colex_order, call_phased, call_unphased, call_unphased_complete,
    resolve_hard_calls, unphased_genotype_count, BgenDecodeOptions, BitReader, CallRule,
    DecodeScratch,
};
use empiroar_core::genotype_calling::HardCall;
use empiroar_core::hard_call_rule::{DosageWindows, HardCallChoice};

fn probability(min_probability: f32) -> CallRule {
    CallRule::Probability { min_probability }
}

fn dosage(max_dosage_distance: f32) -> CallRule {
    CallRule::Dosage(DosageWindows::new(max_dosage_distance))
}

/// The default floor.
fn argmax() -> CallRule {
    probability(0.9)
}

fn call(rule: CallRule, values: &[f32]) -> HardCall {
    let mut scratch = DecodeScratch::new();
    call_unphased(rule, &mut scratch, values, 2, 2, 1).expect("a diploid call")
}

/// A complete diploid vector `[p_hom_ref, p_het, p_hom_alt]`.
fn call_complete(rule: CallRule, probabilities: [f32; 3]) -> HardCall {
    let mut scratch = DecodeScratch::new();
    call_unphased_complete(rule, &mut scratch, &probabilities, 2, 2, 1).expect("a diploid call")
}

// ---------------------------------------------------------------------------
// Bit packing
// ---------------------------------------------------------------------------

/// Values are packed least-significant-bit first and contiguously, with no
/// per-value alignment. A reader that re-aligned would silently permute every
/// value after the first at any non-multiple-of-8 depth.
#[test]
fn the_bit_reader_is_least_significant_bit_first() {
    // 0b1010_1100 = 0xAC. At 4 bits: low nibble 0b1100 = 12 first, then 0b1010 = 10.
    let bytes = [0xACu8];
    let mut reader = BitReader::new(&bytes);
    assert_eq!(reader.read(4), Some(12));
    assert_eq!(reader.read(4), Some(10));
    assert_eq!(reader.read(4), None, "the payload is exhausted");
}

#[test]
fn a_value_may_straddle_a_byte_boundary() {
    // Two 12-bit values packed into three bytes.
    // value0 = 0x123, value1 = 0x456
    // bit stream LSB-first: 0x123 occupies bits 0..12, 0x456 bits 12..24.
    // byte0 = 0x23, byte1 = (0x1) | (0x6 << 4) = 0x61, byte2 = 0x45
    let bytes = [0x23u8, 0x61, 0x45];
    let mut reader = BitReader::new(&bytes);
    assert_eq!(reader.read(12), Some(0x123));
    assert_eq!(reader.read(12), Some(0x456));
}

#[test]
fn a_one_bit_depth_reads_single_bits_in_order() {
    // 0b0000_0101: bits, LSB first, are 1,0,1,0,0,0,0,0.
    let bytes = [0b0000_0101u8];
    let mut reader = BitReader::new(&bytes);
    let read: Vec<u64> = (0..8).map(|_| reader.read(1).unwrap()).collect();
    assert_eq!(read, vec![1, 0, 1, 0, 0, 0, 0, 0]);
}

#[test]
fn a_thirty_two_bit_value_is_read_whole() {
    let bytes = 0xDEAD_BEEFu32.to_le_bytes();
    let mut reader = BitReader::new(&bytes);
    assert_eq!(reader.read(32), Some(0xDEAD_BEEF));
}

#[test]
fn reading_past_the_payload_reports_exhaustion_rather_than_zeroes() {
    let bytes = [0xFFu8];
    let mut reader = BitReader::new(&bytes);
    assert_eq!(reader.read(8), Some(255));
    assert_eq!(
        reader.read(1),
        None,
        "a short payload must be visible, not read as a run of hom-ref calls"
    );
}

// ---------------------------------------------------------------------------
// Genotype ordering
// ---------------------------------------------------------------------------

#[test]
fn the_diploid_genotype_count_matches_the_closed_form() {
    assert_eq!(unphased_genotype_count(2, 2), Some(3));
    assert_eq!(unphased_genotype_count(2, 3), Some(6));
    assert_eq!(unphased_genotype_count(1, 2), Some(2));
    assert_eq!(unphased_genotype_count(3, 3), Some(10));
    assert_eq!(unphased_genotype_count(0, 2), Some(1));
}

/// The specification's own worked example: three alleles at ploidy three lists
/// its ten genotypes as 111, 112, 122, 222, 113, 123, 223, 133, 233, 333.
/// Counting copies of allele 3 (index 2) across that list gives the expected
/// vector below, so a reader that used lexicographic order instead of colex
/// fails here.
#[test]
fn the_colex_order_matches_the_specifications_worked_example() {
    let mut copies = Vec::new();
    alt_copies_in_colex_order(3, 3, 2, &mut copies).unwrap();
    assert_eq!(copies, vec![0, 0, 0, 0, 1, 1, 1, 2, 2, 3]);

    // Copies of allele 2 (index 1) over the same list.
    alt_copies_in_colex_order(3, 3, 1, &mut copies).unwrap();
    assert_eq!(copies, vec![0, 1, 2, 3, 0, 1, 2, 0, 1, 0]);
}

/// Diploid biallelic is the case almost every real file is, and its order is the
/// familiar hom-ref / het / hom-alt.
#[test]
fn diploid_biallelic_genotypes_run_hom_ref_het_hom_alt() {
    let mut copies = Vec::new();
    alt_copies_in_colex_order(2, 2, 1, &mut copies).unwrap();
    assert_eq!(copies, vec![0, 1, 2]);
}

#[test]
fn a_haploid_sample_has_one_copy_per_genotype_at_most() {
    let mut copies = Vec::new();
    alt_copies_in_colex_order(1, 2, 1, &mut copies).unwrap();
    assert_eq!(copies, vec![0, 1]);
}

// ---------------------------------------------------------------------------
// The two call rules, and where they disagree
// ---------------------------------------------------------------------------

#[test]
fn a_confident_call_is_the_argmax_genotype() {
    assert_eq!(call(argmax(), &[1.0, 0.0]), HardCall::HomRef);
    assert_eq!(call(argmax(), &[0.0, 1.0]), HardCall::Het);
    assert_eq!(call(argmax(), &[0.0, 0.0]), HardCall::HomAlt);
}

/// The floor is what lets an uncertain distribution decline to be a call. ROAR's
/// only vocabulary for uncertainty is `missing`.
#[test]
fn an_argmax_below_the_floor_is_missing() {
    assert_eq!(
        call(argmax(), &[0.85, 0.10]),
        HardCall::Missing,
        "0.85 is the winner but does not reach the 0.9 floor"
    );
    assert_eq!(
        call_complete(argmax(), [0.9, 0.05, 0.05]),
        HardCall::HomRef,
        "exactly at the floor is a call"
    );
    assert_eq!(
        call_complete(argmax(), [0.9f32.next_down(), 0.05, 0.05]),
        HardCall::Missing,
        "just below the floor is not"
    );
}

/// **The divergence, pinned rather than described.** The most probable
/// genotype and the whole genotype nearest the expected dosage are different
/// questions, and these distributions answer them differently.
#[test]
fn the_most_probable_genotype_is_not_the_nearest_whole_dosage() {
    // (0.35, 0, 0.65): hom-alt is most probable, but the dosage 1.3 is nearest 1.
    assert_eq!(
        call_complete(probability(0.6), [0.35, 0.0, 0.65]),
        HardCall::HomAlt
    );
    assert_eq!(call_complete(dosage(0.5), [0.35, 0.0, 0.65]), HardCall::Het);

    // (0.45, 0.10, 0.45): a tie keeps hom-ref, but the dosage is exactly 1.
    assert_eq!(
        call_complete(probability(0.4), [0.45, 0.10, 0.45]),
        HardCall::HomRef
    );
    assert_eq!(
        call_complete(dosage(0.1), [0.45, 0.10, 0.45]),
        HardCall::Het
    );

    // (0.1, 0.1, 0.8): the argmax 0.8 misses the floor; the dosage 1.7 is
    // hom-alt at distance 0.5 and between windows at 0.1.
    assert_eq!(call(argmax(), &[0.1, 0.1]), HardCall::Missing);
    assert_eq!(call(dosage(0.5), &[0.1, 0.1]), HardCall::HomAlt);
    assert_eq!(call(dosage(0.1), &[0.1, 0.1]), HardCall::Missing);
}

/// Every edge of every window, and the dosages either side of it. A dosage `d`
/// is fed as `(1 - d/2, 0, d/2)`, whose expected ALT count is `d` exactly.
#[test]
fn each_dosage_window_edge_is_closed_and_its_neighbours_fall_either_side() {
    use HardCall::{Het, HomAlt, HomRef, Missing};
    // (max distance, edge, [just below, at, just above]).
    let table: [(f32, f32, [HardCall; 3]); 8] = [
        (0.1, 0.1, [HomRef, HomRef, Missing]),
        (0.1, 1.0 - 0.1, [Missing, Het, Het]),
        (0.1, 1.0 + 0.1, [Het, Het, Missing]),
        (0.1, 2.0 - 0.1, [Missing, HomAlt, HomAlt]),
        // At 0.5 the windows share their edges, and a shared edge is het.
        (0.5, 0.5, [HomRef, Het, Het]),
        (0.5, 1.5, [Het, Het, HomAlt]),
        (0.0, 2.0, [Missing, HomAlt, Missing]),
        (0.0, 1.0, [Missing, Het, Missing]),
    ];
    for (distance, edge, expected) in table {
        let found = [edge.next_down(), edge, edge.next_up()].map(|d| {
            if !(0.0..=2.0).contains(&d) {
                return Missing;
            }
            call_complete(dosage(distance), [1.0 - d / 2.0, 0.0, d / 2.0])
        });
        assert_eq!(found, expected, "distance {distance}, edge {edge}");
    }
}

/// At distance 0.5 the windows tile `[0, 2]`, so every dosage is called; any
/// narrower distance leaves the dosages between windows missing.
#[test]
fn only_distance_one_half_calls_every_dosage() {
    for hom_ref in [0.0f32, 0.2, 0.34, 0.5, 0.9] {
        for het in [0.0f32, 0.1, 0.33, 0.5] {
            if hom_ref + het > 1.0 {
                continue;
            }
            assert_ne!(
                call(dosage(0.5), &[hom_ref, het]),
                HardCall::Missing,
                "({hom_ref}, {het}) should have landed in a window"
            );
        }
    }
    assert_eq!(
        call(dosage(0.1), &[0.5, 0.25]),
        HardCall::Missing,
        "dosage 0.75"
    );
}

/// A tie is resolved by position rather than by iteration order, so a decode is
/// reproducible and a sidecar's row counts stay a function of the file.
#[test]
fn a_tie_keeps_the_lower_genotype_index() {
    let mut scratch = DecodeScratch::new();
    // (0.5, 0.5, 0.0): hom-ref and het tie exactly.
    assert_eq!(
        call_unphased(probability(0.4), &mut scratch, &[0.5, 0.5], 2, 2, 1).unwrap(),
        HardCall::HomRef
    );
}

/// Ploidy is a parameter, never an assumption. A haploid ALT call is a
/// homozygote, matching PLINK's treatment of male chrX/chrY: read as a het it
/// would contribute one copy where the cohort carries one of one.
#[test]
fn a_haploid_alt_call_is_hom_alt_not_het() {
    let mut scratch = DecodeScratch::new();
    let opts = argmax();
    // Haploid biallelic stores one value: P(allele 0). P(allele 1) is inferred.
    assert_eq!(
        call_unphased(opts, &mut scratch, &[0.0], 1, 2, 1).unwrap(),
        HardCall::HomAlt
    );
    assert_eq!(
        call_unphased(opts, &mut scratch, &[1.0], 1, 2, 1).unwrap(),
        HardCall::HomRef
    );
}

#[test]
fn zero_ploidy_is_missing_rather_than_hom_ref() {
    let mut scratch = DecodeScratch::new();
    let opts = argmax();
    assert_eq!(
        call_unphased(opts, &mut scratch, &[], 0, 2, 1).unwrap(),
        HardCall::Missing
    );
}

/// A multiallelic site becomes one row per ALT, and each row asks a different
/// question of the same distribution: "how many copies of *this* ALT". Under
/// the probability rule a winning genotype that carries a different ALT answers
/// neither "none" nor "some", so it is missing for that row.
#[test]
fn a_winner_carrying_another_alt_is_missing_for_this_rows_alt() {
    use HardCall::{Het, HomAlt, Missing};
    let mut scratch = DecodeScratch::new();
    // Triallelic diploid: 6 genotypes in colex order
    // (0,0) (0,1) (1,1) (0,2) (1,2) (2,2); five stored, the sixth inferred.
    // (winner, [call for ALT 1, call for ALT 2]).
    let table: [(usize, [HardCall; 2]); 5] = [
        (1, [Het, Missing]),
        (2, [HomAlt, Missing]),
        (3, [Missing, Het]),
        (4, [Missing, Missing]),
        (5, [Missing, HomAlt]),
    ];
    for (winner, expected) in table {
        let mut values = [0.0f32; 5];
        if winner < 5 {
            values[winner] = 1.0;
        }
        let found = [1, 2]
            .map(|target| call_unphased(argmax(), &mut scratch, &values, 2, 3, target).unwrap());
        assert_eq!(found, expected, "winner {winner}");
    }

    // Haploid over three alleles: genotypes 0, 1, 2. The winner 2 is not ALT 1.
    assert_eq!(
        call_unphased(argmax(), &mut scratch, &[0.0, 0.0], 1, 3, 1).unwrap(),
        Missing
    );
    assert_eq!(
        call_unphased(argmax(), &mut scratch, &[0.0, 0.0], 1, 3, 2).unwrap(),
        HomAlt
    );
}

/// Ploidy three over three alleles, colex order (allele indices 0, 1, 2):
/// 000 001 011 111 002 012 112 022 122 222. Any winner holding allele 2 is
/// missing for the ALT-1 row, and any holding allele 1 for the ALT-2 row.
#[test]
fn a_triploid_winner_carrying_another_alt_is_missing() {
    use HardCall::{Het, HomAlt, HomRef, Missing};
    let mut scratch = DecodeScratch::new();
    // (winner, [call for ALT 1, call for ALT 2]).
    let table: [(usize, [HardCall; 2]); 10] = [
        (0, [HomRef, HomRef]),
        (1, [Het, Missing]),
        (2, [Het, Missing]),
        (3, [HomAlt, Missing]),
        (4, [Missing, Het]),
        (5, [Missing, Missing]),
        (6, [Missing, Missing]),
        (7, [Missing, Het]),
        (8, [Missing, Missing]),
        (9, [Missing, HomAlt]),
    ];
    for (winner, expected) in table {
        let mut values = [0.0f32; 9];
        if winner < 9 {
            values[winner] = 1.0;
        }
        let found = [1, 2]
            .map(|target| call_unphased(argmax(), &mut scratch, &values, 3, 3, target).unwrap());
        assert_eq!(found, expected, "winner {winner}");
    }
}

/// Phased data is called per haplotype and is outside the unphased rule: a haplotype carrying
/// the other ALT contributes no copy of this row's ALT, as before.
#[test]
fn a_phased_triallelic_sample_counts_only_this_rows_alt_per_haplotype() {
    use HardCall::{Het, HomAlt, HomRef};
    let mut scratch = DecodeScratch::new();
    // Each haplotype stores P(allele 0), P(allele 1); P(allele 2) is inferred.
    let haplotype = |allele: usize| match allele {
        0 => [1.0f32, 0.0],
        1 => [0.0, 1.0],
        _ => [0.0, 0.0],
    };
    // ([allele on each haplotype], [call for ALT 1, call for ALT 2]).
    let table: [([usize; 2], [HardCall; 2]); 6] = [
        ([0, 0], [HomRef, HomRef]),
        ([0, 1], [Het, HomRef]),
        ([0, 2], [HomRef, Het]),
        ([1, 2], [Het, Het]),
        ([1, 1], [HomAlt, HomRef]),
        ([2, 2], [HomRef, HomAlt]),
    ];
    for (alleles, expected) in table {
        let values: Vec<f32> = alleles.iter().flat_map(|&a| haplotype(a)).collect();
        for rule in [argmax(), dosage(0.1)] {
            let found = [1, 2]
                .map(|target| call_phased(rule, &mut scratch, &values, 2, 3, target).unwrap());
            assert_eq!(found, expected, "haplotypes {alleles:?} under {rule:?}");
        }
    }
}

/// Three haplotypes over three alleles: each haplotype is called on its own
/// and counts a copy only when it carries this row's ALT, so a haplotype on the
/// other ALT folds into REF for the row rather than making the call missing as
/// the unphased rule does for its winner.
#[test]
fn a_phased_triploid_triallelic_sample_is_called_per_haplotype() {
    use HardCall::{Het, HomAlt, HomRef};
    let mut scratch = DecodeScratch::new();
    let haplotype = |allele: usize| match allele {
        0 => [1.0f32, 0.0],
        1 => [0.0, 1.0],
        _ => [0.0, 0.0],
    };
    // ([allele on each haplotype], [call for ALT 1, call for ALT 2]).
    let table: [([usize; 3], [HardCall; 2]); 11] = [
        ([0, 0, 0], [HomRef, HomRef]),
        ([0, 0, 1], [Het, HomRef]),
        ([0, 1, 1], [Het, HomRef]),
        ([1, 1, 1], [HomAlt, HomRef]),
        ([0, 0, 2], [HomRef, Het]),
        ([0, 1, 2], [Het, Het]),
        ([1, 1, 2], [Het, Het]),
        ([0, 2, 2], [HomRef, Het]),
        ([1, 2, 2], [Het, Het]),
        ([2, 2, 2], [HomRef, HomAlt]),
        ([2, 1, 0], [Het, Het]),
    ];
    for (alleles, expected) in table {
        let values: Vec<f32> = alleles.iter().flat_map(|&a| haplotype(a)).collect();
        let found = [1, 2]
            .map(|target| call_phased(argmax(), &mut scratch, &values, 3, 3, target).unwrap());
        assert_eq!(found, expected, "haplotypes {alleles:?}");
    }
}

/// The dosage rule asks only for the expected copies of this row's ALT, so the
/// other ALT's mass counts as none of it.
#[test]
fn the_dosage_rule_counts_only_this_rows_alt() {
    let mut scratch = DecodeScratch::new();
    // All mass on (1,2): one copy of each ALT.
    let values = [0.0, 0.0, 0.0, 0.0, 1.0];
    for target in [1, 2] {
        assert_eq!(
            call_unphased(dosage(0.1), &mut scratch, &values, 2, 3, target).unwrap(),
            HardCall::Het
        );
    }
}

/// Layout 1 stores all three probabilities explicitly, so nothing is inferred
/// and no precision is lost re-deriving one.
#[test]
fn a_complete_probability_vector_is_used_as_given() {
    let mut scratch = DecodeScratch::new();
    let opts = argmax();
    assert_eq!(
        call_unphased_complete(opts, &mut scratch, &[0.0, 0.0, 1.0], 2, 2, 1).unwrap(),
        HardCall::HomAlt
    );
    assert_eq!(
        call_unphased_complete(opts, &mut scratch, &[0.34, 0.33, 0.33], 2, 2, 1).unwrap(),
        HardCall::Missing
    );
}

// ---------------------------------------------------------------------------
// Phased data
// ---------------------------------------------------------------------------

#[test]
fn a_phased_diploid_sample_counts_its_alt_haplotypes() {
    let mut scratch = DecodeScratch::new();
    let opts = argmax();
    // Biallelic phased stores one probability per haplotype: P(allele 0).
    assert_eq!(
        call_phased(opts, &mut scratch, &[1.0, 1.0], 2, 2, 1).unwrap(),
        HardCall::HomRef
    );
    assert_eq!(
        call_phased(opts, &mut scratch, &[1.0, 0.0], 2, 2, 1).unwrap(),
        HardCall::Het
    );
    assert_eq!(
        call_phased(opts, &mut scratch, &[0.0, 0.0], 2, 2, 1).unwrap(),
        HardCall::HomAlt
    );
}

/// A genotype with one confident and one unknown haplotype is not a confident
/// genotype.
#[test]
fn a_phased_haplotype_below_the_floor_makes_the_whole_call_missing() {
    let mut scratch = DecodeScratch::new();
    let opts = argmax();
    assert_eq!(
        call_phased(opts, &mut scratch, &[1.0, 0.5], 2, 2, 1).unwrap(),
        HardCall::Missing
    );
}

// ---------------------------------------------------------------------------
// Refusals
// ---------------------------------------------------------------------------

/// The commonest cause of an out-of-range probability is a phred-scaled vector
/// read as probabilities, and under that misreading the argmax picks the *least*
/// likely genotype: every call in the file inverted, with no missingness to hint
/// at it. Silence is the one outcome that must not be available.
#[test]
fn a_probability_outside_zero_to_one_is_an_error_not_a_missing_call() {
    let mut scratch = DecodeScratch::new();
    let opts = argmax();
    let err = call_unphased(opts, &mut scratch, &[7.5, 0.0], 2, 2, 1)
        .expect_err("an impossible probability must be refused");
    assert!(err.to_string().contains("outside [0, 1]"), "{err}");
}

#[test]
fn a_wrong_number_of_stored_probabilities_is_refused() {
    let mut scratch = DecodeScratch::new();
    let opts = argmax();
    let err = call_unphased(opts, &mut scratch, &[0.5], 2, 2, 1)
        .expect_err("a diploid biallelic sample stores two values, not one");
    assert!(err.to_string().contains("probabilities"), "{err}");
}

// ---------------------------------------------------------------------------
// The policy fingerprint
// ---------------------------------------------------------------------------

/// A BGEN rule, resolved as the ingest resolves it.
fn options(choice: HardCallChoice) -> BgenDecodeOptions {
    BgenDecodeOptions {
        hard_calls: Some(resolve_hard_calls("cohort.bgen", Some(choice)).unwrap()),
        ..BgenDecodeOptions::default()
    }
}

const PROBABILITY_0_9: HardCallChoice = HardCallChoice::Probability {
    min_probability: 0.9,
};

/// A sidecar's row counts are a function of the decode policy. If the digest
/// missed a field, a stale sidecar would be accepted and every ordinal past the
/// first multiallelic site would resolve to the wrong variant.
#[test]
fn every_decode_option_changes_the_policy_digest() {
    let base = options(PROBABILITY_0_9);
    let baseline = base.policy_fingerprint();

    for (name, other) in [
        ("no rule", BgenDecodeOptions::default()),
        (
            "rule",
            options(HardCallChoice::Dosage {
                max_dosage_distance: 0.5,
            }),
        ),
        (
            "threshold",
            options(HardCallChoice::Probability {
                min_probability: 0.5,
            }),
        ),
        (
            "symbolic_allele",
            BgenDecodeOptions {
                symbolic_allele: empiroar_bgen::SymbolicAllelePolicy::Skip,
                ..base.clone()
            },
        ),
    ] {
        assert_ne!(other.policy_fingerprint(), baseline, "{name}");
    }
}

/// Pinned to a literal, like the VCF path's. What this catches is a change to
/// the canonical string that leaves every field present but renames one: the
/// digest moves, every sidecar in the wild silently stops matching, and the only
/// symptom is that every run re-scans.
#[test]
fn the_policy_digest_is_pinned_to_a_literal() {
    assert_eq!(
        options(PROBABILITY_0_9).policy_fingerprint(),
        // Canonical FNV-1a/64 of
        // `hard_calls=probability:0.900000;symbolic=Error`, computed
        // independently of this implementation.
        "f669a1c39489acf9",
        "the decode policy's digest changed, so every sidecar already written is \
         now stale and is rebuilt on its next read"
    );
}

// ---------------------------------------------------------------------------
// Goldens: the calls every decode arm makes over a lattice of stored values
// ---------------------------------------------------------------------------

/// The rules the goldens were captured under: `probability` at a floor, and
/// `dosage` at distance 0.5, which is the band `[0.5, 1.5]`.
#[derive(Clone, Copy)]
enum GoldenRule {
    Probability(f32),
    Dosage(f32),
}

const GOLDEN_RULES: [GoldenRule; 3] = [
    GoldenRule::Probability(0.9),
    GoldenRule::Probability(0.7),
    GoldenRule::Dosage(0.5),
];

fn golden_options(rule: GoldenRule) -> CallRule {
    match rule {
        GoldenRule::Probability(min_probability) => probability(min_probability),
        GoldenRule::Dosage(distance) => dosage(distance),
    }
}

/// FNV-1a over one byte per call, so a single changed call moves the digest.
struct CallDigest(Vec<u8>);

impl CallDigest {
    fn push(&mut self, call: HardCall) {
        self.0.push(match call {
            HardCall::HomRef => 0,
            HardCall::Het => 1,
            HardCall::HomAlt => 2,
            HardCall::Missing => 3,
        });
    }

    fn hex(&self) -> String {
        format!(
            "{:016x}/{}",
            empiroar_genotype_io::sidecar::fnv1a64(&self.0),
            self.0.len()
        )
    }
}

/// Every stored value a sample at `bits` can hold, as the decoder scales it.
fn lattice(bits: u32, step: usize) -> impl Iterator<Item = f32> + Clone {
    let one = ((1u64 << bits) - 1) as f32;
    (0..=(1u64 << bits) - 1)
        .step_by(step)
        .map(move |raw| raw as f32 / one)
}

/// One digest per decode arm: unphased diploid, haploid and triploid, phased
/// diploid, layout 1, and the triallelic dosage arm, each over a lattice of the
/// values the decoder can be handed. Captured on the decode path that predates
/// `--hard-calls` (argmax-floor at the floor, the band `[0.5, 1.5]`), which the
/// rules that replaced it reproduce call for call.
fn golden_digests(rule: GoldenRule) -> Vec<(&'static str, String)> {
    let options = golden_options(rule);
    let mut scratch = DecodeScratch::new();
    let mut digests = Vec::new();

    let mut unphased = CallDigest(Vec::new());
    for p0 in lattice(8, 1) {
        for p1 in lattice(8, 1) {
            unphased.push(call_unphased(options, &mut scratch, &[p0, p1], 2, 2, 1).unwrap());
        }
    }
    for p0 in [0u32, 16384, 32767, 32768, 49151, 65535].map(|raw| raw as f32 / 65535.0) {
        for p1 in lattice(16, 1) {
            unphased.push(call_unphased(options, &mut scratch, &[p0, p1], 2, 2, 1).unwrap());
        }
    }
    digests.push(("unphased diploid", unphased.hex()));

    let mut haploid = CallDigest(Vec::new());
    for p0 in lattice(16, 1) {
        haploid.push(call_unphased(options, &mut scratch, &[p0], 1, 2, 1).unwrap());
    }
    digests.push(("unphased haploid", haploid.hex()));

    let mut triploid = CallDigest(Vec::new());
    for p0 in lattice(8, 5) {
        for p1 in lattice(8, 5) {
            for p2 in lattice(8, 5) {
                triploid
                    .push(call_unphased(options, &mut scratch, &[p0, p1, p2], 3, 2, 1).unwrap());
            }
        }
    }
    digests.push(("unphased triploid", triploid.hex()));

    let mut phased = CallDigest(Vec::new());
    for h0 in lattice(8, 1) {
        for h1 in lattice(8, 1) {
            phased.push(call_phased(options, &mut scratch, &[h0, h1], 2, 2, 1).unwrap());
        }
    }
    digests.push(("phased diploid", phased.hex()));

    let mut layout1 = CallDigest(Vec::new());
    for aa in (0..=32768u32).step_by(64) {
        for ab in (0..=32768 - aa).step_by(64) {
            let bb = 32768 - aa - ab;
            let probabilities = [aa, ab, bb].map(|raw| raw as f32 / 32768.0);
            layout1.push(
                call_unphased_complete(options, &mut scratch, &probabilities, 2, 2, 1).unwrap(),
            );
        }
    }
    digests.push(("layout 1", layout1.hex()));

    if let GoldenRule::Dosage(_) = rule {
        let mut triallelic = CallDigest(Vec::new());
        let values: Vec<f32> = lattice(8, 51).collect();
        for &a in &values {
            for &b in &values {
                for &c in &values {
                    for &d in &values {
                        for &e in &values {
                            for target in [1, 2] {
                                triallelic.push(
                                    call_unphased(
                                        options,
                                        &mut scratch,
                                        &[a, b, c, d, e],
                                        2,
                                        3,
                                        target,
                                    )
                                    .unwrap(),
                                );
                            }
                        }
                    }
                }
            }
        }
        digests.push(("triallelic dosage", triallelic.hex()));
    }
    digests
}

/// `(arm, FNV-1a/64 of the calls / number of calls)` per rule in
/// [`GOLDEN_RULES`] order.
const GOLDEN_CALLS: [&[(&str, &str)]; 3] = [
    &[
        ("unphased diploid", "1c32471eced113b3/458752"),
        ("unphased haploid", "68abdfe78704dda9/65536"),
        ("unphased triploid", "bce08fb33fba562c/140608"),
        ("phased diploid", "57a281d5de6dbddd/65536"),
        ("layout 1", "8f51059c614566ae/131841"),
    ],
    &[
        ("unphased diploid", "0a224561567f3e0a/458752"),
        ("unphased haploid", "f34d73abc10c02c5/65536"),
        ("unphased triploid", "dd5af1d265626a85/140608"),
        ("phased diploid", "a0a15eaaecdcdf29/65536"),
        ("layout 1", "8273b3f0d519f928/131841"),
    ],
    &[
        ("unphased diploid", "a7349198103d0073/458752"),
        ("unphased haploid", "77259f444ab1a325/65536"),
        ("unphased triploid", "5a2346fef88f6df1/140608"),
        ("phased diploid", "2d4a20cb84e599a5/65536"),
        ("layout 1", "4121637b5849652c/131841"),
        ("triallelic dosage", "53d4d15f112c2924/15552"),
    ],
];

#[test]
fn every_decode_arm_reproduces_its_golden_calls() {
    for (rule, golden) in GOLDEN_RULES.into_iter().zip(GOLDEN_CALLS) {
        let found = golden_digests(rule);
        let found: Vec<(&str, &str)> = found
            .iter()
            .map(|(arm, digest)| (*arm, digest.as_str()))
            .collect();
        assert_eq!(found, golden);
    }
}
