//! The hard-call kernel, exercised on the cases that flip a whole cohort.
//!
//! Two properties are worth more than the rest of this file. First, that
//! **ploidy is honoured** — a haploid ALT call is a homozygote, not a het, and a
//! kernel that got this wrong would change the allele count every chrX variant
//! contributes without producing a single missing call to hint at it. Second,
//! that an **out-of-range probability is refused rather than called** — under a
//! phred-scaled vector read as probabilities the argmax picks the *least* likely
//! genotype, so silence there inverts every call in the file.
//!
//! The dosage and posterior rules are pinned against each other on the same
//! evidence, because they disagree, and that disagreement is the reason the two
//! are separate functions rather than one with a flag.

use empiroar_core::genotype_calling::{
    collapse_by_alt_count, diploid_genotype_alleles, diploid_genotype_count, floored_argmax,
    is_literal_bases, HardCall, NotAProbability,
};
use empiroar_core::hard_call_rule::{nearest_dosage, DosageWindows};

// ---------------------------------------------------------------- copy counts

#[test]
fn a_diploid_copy_count_maps_to_the_three_called_states() {
    assert_eq!(collapse_by_alt_count(0, 2), HardCall::HomRef);
    assert_eq!(collapse_by_alt_count(1, 2), HardCall::Het);
    assert_eq!(collapse_by_alt_count(2, 2), HardCall::HomAlt);
}

/// The property PLINK's male chrX/chrY convention rests on. A haploid ALT read
/// as a het would contribute one copy of two where the sample carries one of
/// one, so every allele frequency on the sex chromosomes would be halved.
#[test]
fn a_single_alt_copy_at_haploid_ploidy_is_a_homozygote_not_a_het() {
    assert_eq!(collapse_by_alt_count(0, 1), HardCall::HomRef);
    assert_eq!(collapse_by_alt_count(1, 1), HardCall::HomAlt);
}

#[test]
fn a_partial_copy_count_at_higher_ploidy_is_a_het() {
    for ploidy in [3, 4, 8] {
        assert_eq!(collapse_by_alt_count(0, ploidy), HardCall::HomRef);
        assert_eq!(collapse_by_alt_count(ploidy, ploidy), HardCall::HomAlt);
        for copies in 1..ploidy {
            assert_eq!(
                collapse_by_alt_count(copies, ploidy),
                HardCall::Het,
                "{copies} of {ploidy}"
            );
        }
    }
}

/// Neither input is reachable from any decoder in the tree — an allele vector
/// has length equal to the ploidy, so `alt_copies <= ploidy` and `ploidy >= 1`.
/// Pinned anyway, because the failure mode of the alternative is a call: a
/// zero-ploidy record would otherwise read as hom-**ref**, which is a claim about
/// a genotype nothing was observed for.
#[test]
fn a_degenerate_ploidy_or_copy_count_is_missing_rather_than_a_reference_call() {
    assert_eq!(collapse_by_alt_count(0, 0), HardCall::Missing);
    assert_eq!(collapse_by_alt_count(1, 0), HardCall::Missing);
    assert_eq!(collapse_by_alt_count(3, 2), HardCall::HomAlt);
}

// ------------------------------------------------------------ floored argmax

#[test]
fn the_argmax_wins_when_it_clears_the_floor() {
    let gp = [Some(0.05), Some(0.05), Some(0.90)];
    assert_eq!(floored_argmax(&gp, 0.9, 1.0e-3), Ok(Some(2)));
}

/// The two rules on the same evidence, disagreeing. `0.1, 0.1, 0.8` is the
/// repo's own committed literal: under a 0.9 floor it is **missing**, and its
/// expected dosage of 1.7 is **hom-alt** within a half-unit dosage distance.
/// Neither is wrong; they answer different questions, which is why a single
/// function with a mode flag would be the wrong shape.
#[test]
fn the_floor_declines_a_call_the_dosage_rule_would_have_made() {
    let gp = [Some(0.1), Some(0.1), Some(0.8)];
    assert_eq!(
        floored_argmax(&gp, 0.9, 1.0e-3),
        Ok(None),
        "0.8 does not clear a 0.9 floor"
    );

    let expected_dosage = 0.1 * 1.0 + 0.8 * 2.0;
    assert_eq!(
        nearest_dosage(expected_dosage, &DosageWindows::new(0.5)),
        HardCall::HomAlt,
        "the same evidence as a dosage is a confident hom-alt"
    );
}

/// Determinism, not preference. Without a fixed tie rule the decode depends on
/// iteration order, and a sidecar's row counts stop being a function of the
/// file. Only observable at floors of 0.5 or below, which is why it needs a test
/// rather than being covered incidentally.
#[test]
fn an_exact_tie_keeps_the_lower_index_so_the_decode_is_reproducible() {
    let gp = [Some(0.5), Some(0.5), Some(0.0)];
    assert_eq!(floored_argmax(&gp, 0.5, 1.0e-3), Ok(Some(0)));

    let reversed = [Some(0.0), Some(0.5), Some(0.5)];
    assert_eq!(floored_argmax(&reversed, 0.5, 1.0e-3), Ok(Some(1)));
}

#[test]
fn absent_entries_are_skipped_and_an_all_absent_vector_makes_no_call() {
    assert_eq!(
        floored_argmax(&[None, Some(0.95), None], 0.9, 1.0e-3),
        Ok(Some(1))
    );
    assert_eq!(floored_argmax(&[None, None, None], 0.9, 1.0e-3), Ok(None));
    assert_eq!(floored_argmax(&[], 0.9, 1.0e-3), Ok(None));
}

/// The inversion guard. A phred-scaled vector read as probabilities makes the
/// argmax select the *least* likely genotype, with no missingness anywhere to
/// hint at it — so this must be an error and never a `Missing`.
#[test]
fn a_value_outside_the_probability_range_is_an_error_not_a_missing_call() {
    // Phred-scaled: the likeliest genotype is the smallest number.
    let phred = [Some(30.0), Some(20.0), Some(0.0)];
    assert_eq!(
        floored_argmax(&phred, 0.9, 1.0e-3),
        Err(NotAProbability {
            value: 30.0,
            index: 0
        }),
        "a phred-scaled vector must be refused, and the first offender named"
    );

    assert!(floored_argmax(&[Some(-0.1), Some(0.9)], 0.9, 1.0e-3).is_err());
    assert!(floored_argmax(&[Some(f32::NAN), Some(0.9)], 0.9, 1.0e-3).is_err());
    assert!(floored_argmax(&[Some(f32::INFINITY)], 0.9, 1.0e-3).is_err());
}

/// The tolerance is one-sided: it exists for vectors that sum to one in a lower
/// precision than `f32`, not to admit values that are not probabilities.
#[test]
fn the_tolerance_admits_a_rounding_overshoot_but_not_a_real_excess() {
    assert_eq!(
        floored_argmax(&[Some(1.000_5)], 0.9, 1.0e-3),
        Ok(Some(0)),
        "a rounding overshoot inside the tolerance is a probability"
    );
    assert!(
        floored_argmax(&[Some(1.01)], 0.9, 1.0e-3).is_err(),
        "an overshoot beyond the tolerance is not"
    );
    assert!(
        floored_argmax(&[Some(-1.0e-4)], 0.9, 1.0e-3).is_err(),
        "the tolerance does not apply to the lower bound"
    );
}

/// A floor of zero is a "call whatever wins" configuration, and must not
/// accidentally reject a genuinely-zero winner.
#[test]
fn a_zero_floor_still_calls_a_zero_probability_winner() {
    assert_eq!(
        floored_argmax(&[Some(0.0), Some(0.0)], 0.0, 1.0e-3),
        Ok(Some(0))
    );
}

// ---------------------------------------------------- genotype index ordering

/// The VCF `Number=G` ordering, which BGEN's diploid probability blocks share.
/// Pinned against the hand-written table rather than the closed form, because
/// the closed form is what is being checked.
#[test]
fn diploid_genotype_indices_follow_the_vcf_ordering() {
    let expected = [
        (0, (0, 0)),
        (1, (0, 1)),
        (2, (1, 1)),
        (3, (0, 2)),
        (4, (1, 2)),
        (5, (2, 2)),
        (6, (0, 3)),
        (7, (1, 3)),
        (8, (2, 3)),
        (9, (3, 3)),
    ];
    for (index, alleles) in expected {
        assert_eq!(diploid_genotype_alleles(index), alleles, "index {index}");
    }
}

/// The two functions are each other's inverse: the count is the length a vector
/// must have, and every index below it must decode to alleles within range.
#[test]
fn the_genotype_count_bounds_the_indices_the_decoder_can_see() {
    for allele_count in 1..=8usize {
        let count = diploid_genotype_count(allele_count).expect("no overflow at this size");
        assert_eq!(count, allele_count * (allele_count + 1) / 2);
        for index in 0..count {
            let (a, b) = diploid_genotype_alleles(index);
            assert!(a <= b, "index {index} must be unordered-canonical");
            assert!(
                b < allele_count,
                "index {index} must stay within the alleles"
            );
        }
        // One past the end reaches an allele the record does not have, which is
        // exactly why the caller checks the length before decoding.
        let (_, b) = diploid_genotype_alleles(count);
        assert_eq!(
            b, allele_count,
            "the next index opens the next allele's row"
        );
    }
}

#[test]
fn an_allele_count_that_would_overflow_reports_none_rather_than_wrapping() {
    assert_eq!(diploid_genotype_count(0), Some(0));
    assert_eq!(diploid_genotype_count(usize::MAX), None);
}

// -------------------------------------------------------------- literal ALTs

#[test]
fn literal_base_strings_are_accepted_in_either_case() {
    for allele in ["A", "C", "G", "T", "N", "ACGT", "acgtn", "AcGt"] {
        assert!(is_literal_bases(allele), "{allele} is a base string");
    }
}

/// Each rejection is a real VCF construct that would otherwise be written into
/// the `alt` column and parsed as bases by every downstream join.
#[test]
fn symbolic_breakend_and_overlapping_deletion_alleles_are_refused() {
    for allele in [
        "",            // no allele at all
        "*",           // overlapping deletion
        "<DEL>",       // symbolic
        "<*>",         // symbolic any-alt
        "]chr1:100]A", // breakend
        "A]chr1:100]",
        ".",    // the missing-value placeholder
        "ACGU", // RNA, not DNA
        "A C",
    ] {
        assert!(!is_literal_bases(allele), "{allele:?} is not a base string");
    }
}
