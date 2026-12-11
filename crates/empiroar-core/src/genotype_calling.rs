//! Turning uncertain genotype evidence into ROAR's four hard-call states.
//!
//! Every genotype format ROAR ingests eventually answers one question per
//! sample per ALT: hom-ref, het, hom-alt, or missing. The *evidence* differs —
//! VCF `GT` allele indices, a VCF `DS` dosage, a VCF `GP` posterior vector, a
//! BGEN probability triple, a PGEN two-bit code — but the rules for reducing
//! that evidence to a call do not. Two of them are arithmetic here:
//!
//! * [`collapse_by_alt_count`] — how many copies of the target ALT make a het;
//! * [`floored_argmax`] — which posterior wins, and whether it wins by enough.
//!
//! The third, which whole genotype a dosage is near enough to, is
//! [`crate::hard_call_rule::nearest_dosage`], beside the windows it reads.
//!
//! They live here, in a crate with no storage and no format dependencies, for
//! two reasons. The first is that they are the *only* part of a decoder that a
//! reader can check by inspection, so keeping them separate from the
//! byte-shuffling makes both halves reviewable. The second is that a second
//! implementation of the same arithmetic is how two formats come to disagree:
//! the BGEN reader and the VCF `GP` path apply the same floored argmax, and if
//! each owned a copy, a fix to one would silently leave the other wrong.
//!
//! **Ploidy is a parameter, never an assumption.** Haploid records are routine
//! on chrX, chrY and chrM, and a kernel that hardcodes two turns a haploid ALT
//! call into a het — which is not merely imprecise, it changes the allele count
//! this variant contributes.
//!
//! Nothing here reads a policy struct. Each caller owns its own options type and
//! passes the values, so a VCF-only knob cannot come to gate a BGEN decode, and
//! adding a knob to one format's options does not invalidate the other's
//! persisted sidecars.

/// One sample's resolved call for one ALT.
///
/// `HomRef` is carried explicitly even though ROAR stores it implicitly (a
/// sample absent from both bitmaps *is* hom-ref), because a decode branch that
/// cannot name it cannot be exhaustive, and "fell through to the default" is
/// exactly how a missing call becomes a reference call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardCall {
    /// No copy of the target ALT.
    HomRef,
    /// One copy at diploid; at other ploidies, at least one but not all.
    Het,
    /// Every copy is the target ALT.
    HomAlt,
    /// The evidence does not support any call.
    Missing,
}

/// Collapse an ALT-copy count at arbitrary ploidy into ROAR's three called
/// states.
///
/// No copies is hom-ref, every copy is hom-alt, anything between is het. At
/// ploidy one this makes a single ALT copy a **homozygote**, matching PLINK's
/// treatment of male chrX/chrY and keeping allele-count arithmetic consistent
/// across the two formats — a haploid ALT read as a het would contribute one
/// copy where the cohort carries one of one.
///
/// `ploidy == 0` yields [`HardCall::Missing`]: there is no copy count a
/// zero-ploidy call could have, so the only honest answer is that nothing is
/// known. Callers that consider zero ploidy an error should reject it before
/// calling rather than read a `Missing` as a policy decision.
pub fn collapse_by_alt_count(alt_copies: usize, ploidy: usize) -> HardCall {
    if ploidy == 0 {
        HardCall::Missing
    } else if alt_copies == 0 {
        HardCall::HomRef
    } else if alt_copies >= ploidy {
        HardCall::HomAlt
    } else {
        HardCall::Het
    }
}

/// A probability that is not one.
///
/// Returned rather than formatted so each caller can name the field it came
/// from — the same out-of-range value means "phred-scaled `GP`" in a VCF and
/// "a 16-bit probability was scaled wrong" in a BGEN, and the diagnosis is worth
/// more than the number.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NotAProbability {
    /// The offending value, as read.
    pub value: f32,
    /// Its position in the vector, so the caller can say which genotype.
    pub index: usize,
}

/// The index of the largest probability, if it clears `floor`.
///
/// `None` means no call: either every entry was absent, or the winner did not
/// clear the floor. Both are [`HardCall::Missing`] at the call site, and they
/// are deliberately not distinguished — a caller that wants to count them apart
/// should inspect the input, because "all missing" and "too uncertain" are the
/// same amount of information about the genotype.
///
/// Two properties are load-bearing:
///
/// * **Ties keep the lower index.** The comparison is strict `>`, so an exact
///   tie is resolved by position rather than by iteration order. Without that a
///   decode is not reproducible, and a sidecar's row counts stop being a
///   function of the file. In practice a floor above 0.5 rejects a two-way tie
///   anyway, which is why this only matters for floors at or below 0.5.
/// * **An out-of-range value is an error, not a `Missing`.** The commonest cause
///   is a phred-scaled vector read as probabilities, and under that misreading
///   the argmax picks the *least* likely genotype: every call in the file
///   inverted, with no missingness to hint at it. Silence is the one outcome
///   that must not be available. `tolerance` is added to the upper bound only,
///   for vectors that sum to one in a lower precision than `f32`.
pub fn floored_argmax(
    probabilities: &[Option<f32>],
    floor: f32,
    tolerance: f32,
) -> Result<Option<usize>, NotAProbability> {
    let mut best_index = None;
    let mut best = f32::NEG_INFINITY;
    for (index, probability) in probabilities.iter().enumerate() {
        let Some(probability) = probability else {
            continue;
        };
        if !probability.is_finite() || *probability < 0.0 || *probability > 1.0 + tolerance {
            return Err(NotAProbability {
                value: *probability,
                index,
            });
        }
        if *probability > best {
            best = *probability;
            best_index = Some(index);
        }
    }
    match best_index {
        Some(_) if best < floor => Ok(None),
        other => Ok(other),
    }
}

/// The alleles of a diploid unordered-genotype index.
///
/// VCF `Number=G` orders diploid genotypes by `index(a, b) = b(b+1)/2 + a` for
/// `a <= b`, which is also the order BGEN uses for its diploid probability
/// vectors. Returned as `(a, b)` with `a <= b` rather than as a `Vec`, because
/// the pair is the whole answer and an allocation per sample per variant is not
/// free at cohort scale.
///
/// The loop is a search rather than the closed form because the closed form
/// needs a square root, and a floating-point square root at an exact triangular
/// number is the kind of thing that is right on every value you test and wrong
/// on one you do not. The search runs in `O(ploidy-2 allele count)` — three
/// iterations for a triallelic site.
pub fn diploid_genotype_alleles(index: usize) -> (usize, usize) {
    let mut b = 0usize;
    loop {
        let row_start = b * (b + 1) / 2;
        if index < row_start + b + 1 {
            return (index - row_start, b);
        }
        b += 1;
    }
}

/// The number of unordered diploid genotypes over `allele_count` alleles.
///
/// The length a VCF `Number=G` vector must have, and the length of a BGEN
/// diploid probability block. `None` on overflow rather than a wrapped length,
/// because a wrapped length compared against a real one is how a cardinality
/// check comes to pass on data it should refuse.
pub fn diploid_genotype_count(allele_count: usize) -> Option<usize> {
    allele_count
        .checked_mul(allele_count.checked_add(1)?)?
        .checked_div(2)
}

/// Whether an ALT can be stored as a ROAR `alt` string.
///
/// ROAR's `alt` column is a base string that every downstream join parses as
/// one, so an allele is usable only if it is one or more IUPAC base characters.
/// This rejects symbolic alleles (`<DEL>`, `<*>`), breakend syntax
/// (`]chr1:100]A`) and the `*` overlapping-deletion allele — all valid in their
/// source formats and none representable here.
///
/// Case-insensitive: lowercase bases are legal VCF and appear in real files.
pub fn is_literal_bases(allele: &str) -> bool {
    !allele.is_empty()
        && allele.bytes().all(|b| {
            matches!(
                b,
                b'A' | b'C' | b'G' | b'T' | b'N' | b'a' | b'c' | b'g' | b't' | b'n'
            )
        })
}
