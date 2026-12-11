//! The concrete [`InstrumentHarmonizer`]: aligning an outcome onto an exposure's
//! effect allele.
//!
//! # The one thing this module exists to get right
//!
//! An MR estimate is a ratio of two effect sizes, and an effect size is only
//! meaningful *with respect to an allele*. If the exposure's `beta` refers to G
//! and the outcome's to A, their ratio has its sign inverted — and nothing
//! downstream can tell, because both numbers are finite, both standard errors are
//! positive, and every shape check passes. The estimate is simply wrong, with the
//! wrong sign, confidently.
//!
//! So alignment is not bookkeeping to be done "carefully"; it is the correctness
//! boundary of the whole crate. This module is written so that each way of getting
//! it wrong is either impossible or named:
//!
//! - Negating `beta` without mirroring the allele frequency is impossible, because
//!   the swap is [`SumstatRow::swapped_effect_allele`] and that method does both.
//! - Deciding a palindromic variant from its letters is impossible, because the
//!   letters are checked for *membership* and the orientation comes from the
//!   frequencies.
//! - Reordering instruments relative to the LD matrix is impossible, because the
//!   walk is over `unit.candidates()` in candidate order and survivors are pushed
//!   in that order.
//!
//! # Which side is the reference, and why it is the exposure
//!
//! Everything is aligned onto the **exposure's** effect allele, leaving the
//! exposure's own `beta` untouched. Two reasons, both structural:
//!
//! - The exposure side is what the LD matrix and the candidate index were built
//!   against ([`ExposureWorkUnit`]), and it is shared across every outcome in the
//!   pair loop. Rewriting it per pair would mean rewriting the shared side K times
//!   for K outcomes, and any drift between those rewrites is undetectable.
//! - The outcome side is loaded per pair, consumed once, and dropped, so swapping
//!   it in place costs nothing.
//!
//! # What `allele_flipped` means here
//!
//! [`InstrumentAlignment::allele_flipped`] is set when the harmonized effect
//! allele is **not the variant's ALT allele**, which is exactly the condition
//! under which the LD matrix's row and column for that variant must be negated —
//! see [`LdMatrix::flip_signs`](crate::ld_source::LdMatrix::flip_signs).
//!
//! That is a slightly narrower reading than "flipped relative to the exposure
//! dataset's original orientation", and the difference is worth stating. Read the
//! looser way, aligning onto the exposure's own allele would make the flag
//! constantly `false` and therefore useless. The field's own documentation says it
//! is written out *so that it can be checked against the LD orientation*, and
//! `ld_source`'s header fixes that orientation as ALT — the dosage the genotype
//! model counts. So ALT is the reference the flag is measured against.
//!
//! The two readings coincide for any ALT-oriented source, which every empiroar
//! GWAS tree is: `GwasParquetSumstatSource` stamps `EffectOrientation::Alt` on
//! both the allele-column path and the CPRA fallback, so its flags are all
//! `false` and flipping is a no-op. They diverge for a ref- or minor-oriented
//! input, which is the case the flag has to survive. The id is an opaque join
//! key; the orientation is what the row says, not what a parse of the id finds.

use std::collections::HashMap;
use std::sync::Arc;

use empiroar_sumstats::{AllelePair, EffectOrientation, SumstatRow};
use ndarray::{Array1, Array2};

use crate::data::{
    ExclusionReason, ExposureAssociations, HarmonizedInstruments, OutcomeAssociations,
};
use crate::error::CausalError;
use crate::fanout::{ExposureWorkUnit, HarmonizedPair, InstrumentAlignment, InstrumentHarmonizer};

/// Aligns each outcome row onto the exposure's effect allele, dropping what cannot
/// be aligned.
///
/// A `Copy` value object owning its thresholds, following
/// [`ThresholdPairScreen`](crate::screen::ThresholdPairScreen) and pheno-assoc's
/// `CorrelationGate`: the configuration *is* the harmonizer, so there is no
/// separate config type to get out of step with it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlleleHarmonizer {
    /// Whether to try the strand complement when the alleles do not match
    /// directly.
    ///
    /// On by default, because an external input aligned to the other strand is
    /// the normal reason a real allele pair fails to match. A run whose inputs all
    /// came through empiroar's own convert pipeline is aligned to one reference, so
    /// a strand flip cannot legitimately occur there — turning this off makes an
    /// unexpected mismatch a reported drop rather than a silent complement-match,
    /// which is the stricter and more informative choice when it applies.
    allow_strand_flip: bool,
    /// Half-width of the band around 0.5 in which a palindromic variant's
    /// frequency is too close to call.
    ///
    /// A palindromic variant's orientation is decided by which side of 0.5 each
    /// effect-allele frequency falls on, so a frequency *at* 0.5 carries no
    /// information and one near it carries little: sampling noise alone can move
    /// it across. `0.08` is the conventional width, i.e. frequencies in
    /// `[0.42, 0.58]` are unresolvable.
    palindrome_ambiguity: f64,
}

impl Default for AlleleHarmonizer {
    fn default() -> Self {
        AlleleHarmonizer {
            allow_strand_flip: true,
            palindrome_ambiguity: 0.08,
        }
    }
}

impl AlleleHarmonizer {
    /// The default harmonizer: strand flips attempted, palindromes resolved
    /// outside `[0.42, 0.58]`.
    pub fn new() -> Self {
        AlleleHarmonizer::default()
    }

    /// Refuse strand complements, for a run whose inputs share one reference.
    pub fn without_strand_flips(mut self) -> Self {
        self.allow_strand_flip = false;
        self
    }

    /// Set the half-width of the palindromic ambiguity band around 0.5.
    ///
    /// A width of `0.0` accepts any frequency that is not exactly 0.5, which is
    /// the loosest setting that is still defensible; there is no setting that
    /// resolves a frequency of exactly 0.5, because nothing can.
    pub fn with_palindrome_ambiguity(mut self, half_width: f64) -> Self {
        self.palindrome_ambiguity = half_width;
        self
    }

    /// True when `frequency` is too close to 0.5 to orient a palindromic variant.
    fn is_ambiguous_frequency(&self, frequency: f64) -> bool {
        !frequency.is_finite() || (frequency - 0.5).abs() <= self.palindrome_ambiguity
    }

    /// How the outcome row must be oriented to refer to the exposure's effect
    /// allele, or why it cannot be.
    ///
    /// The `Err` is the ingestion layer's own detail, which travels verbatim
    /// inside [`ExclusionReason::HarmonizationFailed`] — the result table keeps one
    /// stable label and the specifics ride inside it, rather than becoming a second
    /// vocabulary of labels.
    fn orientation(
        &self,
        exposure: &SumstatRow,
        outcome: &SumstatRow,
    ) -> Result<Orientation, String> {
        let expected = &exposure.alleles;
        let found = &outcome.alleles;

        // Palindromic variants are decided first and separately, because for them
        // the letters *cannot* decide: a strand flip produces exactly the same pair
        // of letters as an allele swap. Falling through to the comparisons below
        // would resolve the ambiguity by whichever branch happened to be written
        // first, which is the classic silent MR sign error.
        if expected.is_palindromic() {
            if !same_alleles_either_way(expected, found) {
                return Err(mismatch(expected, found));
            }
            return self.orient_palindromic(exposure, outcome);
        }

        if found == expected {
            return Ok(Orientation::AsIs);
        }
        if found.swapped() == *expected {
            return Ok(Orientation::Swapped);
        }
        if self.allow_strand_flip {
            if let Some(complemented) = found.complement() {
                if complemented == *expected {
                    return Ok(Orientation::AsIs);
                }
                if complemented.swapped() == *expected {
                    return Ok(Orientation::Swapped);
                }
            }
        }
        Err(mismatch(expected, found))
    }

    /// Orient a palindromic variant from the two effect-allele frequencies.
    ///
    /// The two effect alleles are the same allele exactly when their frequencies
    /// fall on the same side of 0.5. This is a *heuristic* — it is why a
    /// palindromic variant is worth less than an unambiguous one — but it is the
    /// only information available, and the alternative of guessing from the letters
    /// is not a weaker version of it, it is unfounded.
    fn orient_palindromic(
        &self,
        exposure: &SumstatRow,
        outcome: &SumstatRow,
    ) -> Result<Orientation, String> {
        let (Some(exposure_eaf), Some(outcome_eaf)) = (exposure.eaf, outcome.eaf) else {
            // Inline named arguments, for the reason given at the sibling message
            // below. Both sides are named when both are missing, rather than
            // reporting one and leaving an operator to fix it and hit the same error.
            let alleles = &exposure.alleles;
            // The whole clause, not just the side, so the sentence cannot end up
            // saying the opposite of what it means.
            let missing = match (exposure.eaf.is_none(), outcome.eaf.is_none()) {
                (true, true) => "neither side has one",
                (true, false) => "the exposure has none",
                _ => "the outcome has none",
            };
            return Err(format!(
                "palindromic variant {alleles} needs an effect-allele frequency on both sides \
                 to distinguish a strand flip from an allele swap, but {missing}"
            ));
        };
        for (side, frequency) in [("exposure", exposure_eaf), ("outcome", outcome_eaf)] {
            if self.is_ambiguous_frequency(frequency) {
                // Every argument is named inline rather than positional. The
                // positional form of this message had the variant and the threshold
                // transposed, which rendered as "palindromic variant 0.08 ... within
                // A/ of 0.5" — the threshold in the variant's place, and the allele
                // pair truncated to two characters by the `.2` precision meant for a
                // float. Nothing catches that but reading the output, so the form
                // that cannot express it is the one to use.
                let alleles = &exposure.alleles;
                let band = self.palindrome_ambiguity;
                return Err(format!(
                    "palindromic variant {alleles} has an {side} effect-allele frequency of \
                     {frequency:.4}, within {band:.2} of 0.5, so its strand cannot be resolved"
                ));
            }
        }
        Ok(if (exposure_eaf > 0.5) == (outcome_eaf > 0.5) {
            Orientation::AsIs
        } else {
            Orientation::Swapped
        })
    }
}

/// Which way the outcome row has to be turned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Orientation {
    /// The outcome's `beta` already refers to the exposure's effect allele.
    AsIs,
    /// The outcome's effect allele is the exposure's *other* allele, so its
    /// `beta` is negated and its frequency mirrored.
    Swapped,
}

/// True when two pairs carry the same two alleles, in either order.
///
/// Used only for palindromic variants, where order carries no information —
/// which is exactly why the orientation has to come from somewhere else.
fn same_alleles_either_way(a: &AllelePair, b: &AllelePair) -> bool {
    (a.effect() == b.effect() && a.other() == b.other())
        || (a.effect() == b.other() && a.other() == b.effect())
}

fn mismatch(expected: &AllelePair, found: &AllelePair) -> String {
    format!(
        "outcome alleles {found} match the exposure's {expected} neither directly, swapped, nor \
         strand-complemented"
    )
}

impl InstrumentHarmonizer for AlleleHarmonizer {
    fn harmonize(
        &self,
        unit: &ExposureWorkUnit,
        outcome_id: Arc<str>,
        outcome: Vec<SumstatRow>,
    ) -> Result<HarmonizedPair, CausalError> {
        // Indexed once per pair rather than scanned per candidate: the outcome load
        // is filtered to the candidate set, but a linear scan would still be
        // O(J²) per pair and there are K² pairs.
        //
        // First occurrence wins on a duplicate id, matching how
        // `ExposureWorkUnit`'s own candidate index resolves one. A duplicated
        // outcome row is a malformed input rather than a case to interpret, and
        // silently preferring the last would make which row was used depend on
        // file order.
        let mut by_id: HashMap<Arc<str>, SumstatRow> = HashMap::with_capacity(outcome.len());
        for row in outcome {
            by_id.entry(row.variant_id.clone()).or_insert(row);
        }

        let candidates = unit.candidates();
        let mut variants: Vec<Arc<str>> = Vec::with_capacity(candidates.len());
        let mut alignments: Vec<InstrumentAlignment> = Vec::with_capacity(candidates.len());
        let mut dropped: Vec<(Arc<str>, ExclusionReason)> = Vec::new();

        let mut beta_exposure: Vec<f64> = Vec::with_capacity(candidates.len());
        let mut se_exposure: Vec<f64> = Vec::with_capacity(candidates.len());
        let mut n_exposure: Vec<f64> = Vec::with_capacity(candidates.len());
        let mut beta_outcome: Vec<f64> = Vec::with_capacity(candidates.len());
        let mut se_outcome: Vec<f64> = Vec::with_capacity(candidates.len());
        let mut n_outcome: Vec<f64> = Vec::with_capacity(candidates.len());

        // Candidate order, not outcome order: the LD matrix and the candidate index
        // are indexed by this walk, and `ExposureWorkUnit::ld_for` resolves the
        // survivors back through it.
        for candidate in candidates {
            let Some(found) = by_id.get(&candidate.variant_id) else {
                dropped.push((
                    candidate.variant_id.clone(),
                    ExclusionReason::MissingInOutcome,
                ));
                continue;
            };

            // LD is signed against ALT. The row states which allele that is;
            // the id is only the join key. Unknown orientation cannot be guessed.
            let Some(orientation) = candidate.effect_orientation else {
                dropped.push((
                    candidate.variant_id.clone(),
                    ExclusionReason::HarmonizationFailed {
                        cause: format!(
                            "variant id '{}' has no effect-allele orientation, so the ALT allele \
                             the LD sign is relative to cannot be determined",
                            candidate.variant_id
                        ),
                    },
                ));
                continue;
            };

            let harmonized = match self.orientation(candidate, found) {
                // One operation for the swap, so the frequency cannot be left
                // behind when the effect is negated.
                Ok(Orientation::Swapped) => found.swapped_effect_allele(),
                Ok(Orientation::AsIs) => found.clone(),
                Err(cause) => {
                    dropped.push((
                        candidate.variant_id.clone(),
                        ExclusionReason::HarmonizationFailed { cause },
                    ));
                    continue;
                }
            };

            variants.push(candidate.variant_id.clone());
            alignments.push(InstrumentAlignment {
                effect_allele: Arc::from(candidate.alleles.effect().as_str()),
                other_allele: Arc::from(candidate.alleles.other().as_str()),
                allele_flipped: orientation == EffectOrientation::Ref,
                chrom: candidate.chrom.clone(),
                position: candidate.position,
                eaf_exposure: candidate.eaf,
                p_value_exposure: candidate.p_value,
                // Read off the *harmonized* row, so a swapped instrument reports the
                // frequency of the allele its `beta` now refers to rather than the
                // one the outcome dataset happened to store.
                eaf_outcome: harmonized.eaf,
                p_value_outcome: harmonized.p_value,
            });

            beta_exposure.push(candidate.beta);
            se_exposure.push(candidate.se);
            n_exposure.push(candidate.n_samples as f64);
            beta_outcome.push(harmonized.beta);
            se_outcome.push(harmonized.se);
            n_outcome.push(harmonized.n_samples as f64);
        }

        let j = variants.len();
        // `HarmonizedInstruments::new` rejects an empty set as
        // `InsufficientInstruments`, naming the pair — which is the right report for
        // "this outcome shared no usable instrument with this exposure", and is why
        // that case is not special-cased here.
        let exposure = ExposureAssociations::new(
            Array2::from_shape_vec((j, 1), beta_exposure).map_err(shape_error)?,
            Array2::from_shape_vec((j, 1), se_exposure).map_err(shape_error)?,
            Array2::from_shape_vec((j, 1), n_exposure).map_err(shape_error)?,
        )?;
        let outcome_side = OutcomeAssociations::new(
            Array1::from_vec(beta_outcome),
            Array1::from_vec(se_outcome),
            Array1::from_vec(n_outcome),
        )?;

        let instruments = HarmonizedInstruments::new(
            variants,
            vec![unit.exposure_id().clone()],
            outcome_id,
            exposure,
            outcome_side,
        )?;
        HarmonizedPair::new(instruments, alignments, dropped)
    }
}

/// A `J x 1` reshape of a `J`-element vector cannot fail, so this is a guard
/// against a future edit rather than a reachable path — reported rather than
/// unwrapped so that if it ever does fail, it fails as a typed pair error instead
/// of a panic inside a rayon worker.
fn shape_error(error: ndarray::ShapeError) -> CausalError {
    CausalError::analysis(
        crate::error::CausalErrorKind::IncompatibleMatrixDimensions,
        format!("harmonized column could not be shaped as J x 1: {error}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use empiroar_sumstats::{Allele, EffectOrientation, TestType};

    use crate::error::CausalErrorKind;
    use crate::ld_source::LdMatrix;

    /// A candidate/outcome row. `alleles` is `(effect, other)`.
    ///
    /// Orientation is derived from a CPRA id so the existing cases keep meaning
    /// the same thing they did when the harmonizer parsed ALT itself: effect
    /// equal to the id's ALT is [`EffectOrientation::Alt`], otherwise `Ref`.
    /// A non-CPRA id is ALT-oriented here; the unknown-orientation case sets
    /// the field directly.
    fn row(variant_id: &str, effect: &str, other: &str, beta: f64, eaf: Option<f64>) -> SumstatRow {
        let orientation = match empiroar_core::variant_id::parse(variant_id) {
            Some(parsed) if parsed.alt_allele.eq_ignore_ascii_case(effect) => {
                Some(EffectOrientation::Alt)
            }
            Some(_) => Some(EffectOrientation::Ref),
            None => Some(EffectOrientation::Alt),
        };
        row_with_orientation(variant_id, effect, other, beta, eaf, orientation)
    }

    fn row_with_orientation(
        variant_id: &str,
        effect: &str,
        other: &str,
        beta: f64,
        eaf: Option<f64>,
        effect_orientation: Option<EffectOrientation>,
    ) -> SumstatRow {
        SumstatRow {
            variant_id: Arc::from(variant_id),
            chrom: Arc::from("1"),
            position: 100,
            alleles: AllelePair::new(Allele::new(effect), Allele::new(other)),
            effect_orientation,
            beta,
            se: 0.05,
            p_value: 1e-10,
            eaf,
            n_samples: 10_000,
            n_cases: None,
            n_controls: None,
            test_type: TestType::LinearRegression,
        }
    }

    /// An exposure whose candidate is `1:100:A:G` — REF `A`, ALT `G` — with the
    /// effect on `G`, which is the orientation every empiroar GWAS row has.
    fn unit_with(candidates: Vec<SumstatRow>) -> ExposureWorkUnit {
        ExposureWorkUnit::new(Arc::from("exposure"), candidates, None).expect("valid unit")
    }

    fn harmonize(
        harmonizer: &AlleleHarmonizer,
        candidates: Vec<SumstatRow>,
        outcome: Vec<SumstatRow>,
    ) -> Result<HarmonizedPair, CausalError> {
        let unit = unit_with(candidates);
        harmonizer.harmonize(&unit, Arc::from("outcome"), outcome)
    }

    /// Matching alleles need no change: the outcome's effect already refers to the
    /// exposure's effect allele.
    #[test]
    fn identical_alleles_align_without_touching_either_effect() {
        let pair = harmonize(
            &AlleleHarmonizer::new(),
            vec![row("1:100:A:G", "G", "A", 0.20, Some(0.3))],
            vec![row("1:100:A:G", "G", "A", 0.10, Some(0.3))],
        )
        .expect("aligns");

        let dataset = pair.instruments().dataset(None);
        assert_abs_diff_eq!(dataset.beta_exposure()[[0, 0]], 0.20, epsilon = 1e-12);
        assert_abs_diff_eq!(dataset.beta_outcome()[0], 0.10, epsilon = 1e-12);
        assert!(pair.dropped().is_empty());

        let alignment = &pair.alignments()[0];
        assert_eq!(&*alignment.effect_allele, "G");
        assert_eq!(&*alignment.other_allele, "A");
        // The harmonized effect allele *is* the id's ALT, so LD needs no flip.
        assert!(!alignment.allele_flipped);
        assert_abs_diff_eq!(alignment.eaf_outcome.expect("eaf"), 0.3, epsilon = 1e-12);
    }

    /// A swapped outcome must have its effect negated **and** its frequency
    /// mirrored, and the exposure must be left alone — it is the reference the LD
    /// matrix was built against.
    #[test]
    fn a_swapped_outcome_is_negated_and_its_frequency_mirrored() {
        let pair = harmonize(
            &AlleleHarmonizer::new(),
            vec![row("1:100:A:G", "G", "A", 0.20, Some(0.3))],
            vec![row("1:100:A:G", "A", "G", 0.10, Some(0.7))],
        )
        .expect("aligns");

        let dataset = pair.instruments().dataset(None);
        assert_abs_diff_eq!(dataset.beta_exposure()[[0, 0]], 0.20, epsilon = 1e-12);
        assert_abs_diff_eq!(dataset.beta_outcome()[0], -0.10, epsilon = 1e-12);

        let alignment = &pair.alignments()[0];
        // The reported frequency belongs to the allele `beta` now refers to.
        assert_abs_diff_eq!(alignment.eaf_outcome.expect("eaf"), 0.3, epsilon = 1e-12);
        assert_abs_diff_eq!(alignment.eaf_exposure.expect("eaf"), 0.3, epsilon = 1e-12);
    }

    /// An outcome on the other strand: `C/T` is the complement of `G/A`, so the
    /// effect refers to the same physical allele and needs no sign change.
    #[test]
    fn a_strand_flipped_outcome_aligns_without_a_sign_change() {
        let pair = harmonize(
            &AlleleHarmonizer::new(),
            vec![row("1:100:A:G", "G", "A", 0.20, Some(0.3))],
            vec![row("1:100:A:G", "C", "T", 0.10, Some(0.3))],
        )
        .expect("aligns");
        assert_abs_diff_eq!(
            pair.instruments().dataset(None).beta_outcome()[0],
            0.10,
            epsilon = 1e-12
        );
    }

    /// Strand-flipped *and* swapped: `T/C` complements to `A/G`, which is the
    /// exposure's pair reversed, so the effect is negated.
    #[test]
    fn a_strand_flipped_and_swapped_outcome_is_negated() {
        let pair = harmonize(
            &AlleleHarmonizer::new(),
            vec![row("1:100:A:G", "G", "A", 0.20, Some(0.3))],
            vec![row("1:100:A:G", "T", "C", 0.10, Some(0.7))],
        )
        .expect("aligns");
        assert_abs_diff_eq!(
            pair.instruments().dataset(None).beta_outcome()[0],
            -0.10,
            epsilon = 1e-12
        );
    }

    /// Turning strand flips off makes an unexpected complement a reported drop
    /// rather than a silent match — the stricter choice for same-reference inputs.
    #[test]
    fn refusing_strand_flips_rejects_what_allowing_them_accepts() {
        let candidates = vec![row("1:100:A:G", "G", "A", 0.20, Some(0.3))];
        let outcome = vec![row("1:100:A:G", "C", "T", 0.10, Some(0.3))];

        harmonize(
            &AlleleHarmonizer::new(),
            candidates.clone(),
            outcome.clone(),
        )
        .expect("permissive harmonizer aligns it");

        // With flips refused nothing survives, so the pair fails as an empty
        // instrument set — and the candidate is still accounted for as dropped.
        let err = harmonize(
            &AlleleHarmonizer::new().without_strand_flips(),
            candidates,
            outcome,
        )
        .expect_err("strict harmonizer drops it");
        assert_eq!(err.kind(), Some(CausalErrorKind::InsufficientInstruments));
    }

    /// An allele pair that matches no orientation is a harmonization failure, and
    /// the message must name both pairs so an operator can see which input is wrong.
    #[test]
    fn an_unrelated_allele_pair_is_dropped_and_names_both_sides() {
        let pair = harmonize(
            &AlleleHarmonizer::new(),
            vec![
                row("1:100:A:G", "G", "A", 0.20, Some(0.3)),
                row("1:200:C:T", "T", "C", 0.30, Some(0.4)),
            ],
            vec![
                // Nothing to do with G/A.
                row("1:100:A:G", "C", "A", 0.10, Some(0.3)),
                row("1:200:C:T", "T", "C", 0.15, Some(0.4)),
            ],
        )
        .expect("the second instrument survives");

        assert_eq!(pair.instruments().n_instruments(), 1);
        assert_eq!(pair.dropped().len(), 1);
        let (variant, reason) = &pair.dropped()[0];
        assert_eq!(&**variant, "1:100:A:G");
        assert_eq!(reason.label(), "harmonization_failed");
        let detail = reason.detail();
        assert!(detail.contains("C/A"), "{detail}");
        assert!(detail.contains("G/A"), "{detail}");
    }

    #[test]
    fn a_candidate_absent_from_the_outcome_is_dropped_as_missing() {
        let pair = harmonize(
            &AlleleHarmonizer::new(),
            vec![
                row("1:100:A:G", "G", "A", 0.20, Some(0.3)),
                row("1:200:C:T", "T", "C", 0.30, Some(0.4)),
            ],
            vec![row("1:200:C:T", "T", "C", 0.15, Some(0.4))],
        )
        .expect("the present instrument survives");

        assert_eq!(pair.dropped().len(), 1);
        assert_eq!(&*pair.dropped()[0].0, "1:100:A:G");
        assert_eq!(pair.dropped()[0].1.label(), "missing_in_outcome");
    }

    /// A palindromic variant whose frequencies agree in direction is the same
    /// allele on both sides, so no sign change.
    #[test]
    fn a_palindromic_variant_resolves_when_the_frequencies_agree() {
        let pair = harmonize(
            &AlleleHarmonizer::new(),
            vec![row("1:100:A:T", "T", "A", 0.20, Some(0.2))],
            vec![row("1:100:A:T", "T", "A", 0.10, Some(0.25))],
        )
        .expect("aligns");
        assert_abs_diff_eq!(
            pair.instruments().dataset(None).beta_outcome()[0],
            0.10,
            epsilon = 1e-12
        );
    }

    /// Frequencies on opposite sides of 0.5 mean the two effect alleles are
    /// different alleles, whatever the letters say — so the outcome is negated.
    ///
    /// This is the case the letters cannot decide: both rows are written `T/A`, and
    /// a reader going by letters alone would call it aligned and get the sign wrong.
    #[test]
    fn a_palindromic_variant_with_opposed_frequencies_is_negated() {
        let pair = harmonize(
            &AlleleHarmonizer::new(),
            vec![row("1:100:A:T", "T", "A", 0.20, Some(0.2))],
            vec![row("1:100:A:T", "T", "A", 0.10, Some(0.8))],
        )
        .expect("aligns");
        assert_abs_diff_eq!(
            pair.instruments().dataset(None).beta_outcome()[0],
            -0.10,
            epsilon = 1e-12
        );
    }

    /// Without a frequency on both sides a palindromic variant cannot be oriented
    /// at all, and guessing is not a weaker option than resolving — it is unfounded.
    #[test]
    fn a_palindromic_variant_without_frequencies_is_dropped() {
        for (exposure_eaf, outcome_eaf) in [(None, Some(0.2)), (Some(0.2), None), (None, None)] {
            let pair = harmonize(
                &AlleleHarmonizer::new(),
                vec![
                    row("1:100:A:T", "T", "A", 0.20, exposure_eaf),
                    row("1:200:C:T", "T", "C", 0.30, Some(0.4)),
                ],
                vec![
                    row("1:100:A:T", "T", "A", 0.10, outcome_eaf),
                    row("1:200:C:T", "T", "C", 0.15, Some(0.4)),
                ],
            )
            .expect("the unambiguous instrument survives");

            assert_eq!(pair.dropped().len(), 1, "{exposure_eaf:?}/{outcome_eaf:?}");
            assert_eq!(pair.dropped()[0].1.label(), "harmonization_failed");
            let detail = pair.dropped()[0].1.detail();
            assert!(detail.contains("palindromic"), "{detail}");
            // The *variant* must be named, in full. Asserting only on "palindromic"
            // or on "0.5" is what let a transposed argument list render the threshold
            // where the alleles belong and truncate the alleles to two characters.
            assert!(detail.contains("T/A"), "{detail}");
            // And the side that is actually missing a frequency must be the one named.
            let expected_side = match (exposure_eaf.is_none(), outcome_eaf.is_none()) {
                (true, true) => "neither side has one",
                (true, false) => "the exposure has none",
                _ => "the outcome has none",
            };
            assert!(detail.contains(expected_side), "{detail}");
        }
    }

    /// A frequency near 0.5 carries no orientation information: sampling noise
    /// alone moves it across the line.
    #[test]
    fn a_palindromic_variant_inside_the_ambiguity_band_is_dropped() {
        for (exposure_eaf, outcome_eaf) in [(0.5, 0.2), (0.2, 0.5), (0.46, 0.2), (0.2, 0.54)] {
            let pair = harmonize(
                &AlleleHarmonizer::new(),
                vec![
                    row("1:100:A:T", "T", "A", 0.20, Some(exposure_eaf)),
                    row("1:200:C:T", "T", "C", 0.30, Some(0.4)),
                ],
                vec![
                    row("1:100:A:T", "T", "A", 0.10, Some(outcome_eaf)),
                    row("1:200:C:T", "T", "C", 0.15, Some(0.4)),
                ],
            )
            .expect("the unambiguous instrument survives");
            assert_eq!(pair.dropped().len(), 1, "{exposure_eaf}/{outcome_eaf}");
            let detail = pair.dropped()[0].1.detail();
            // The variant, the offending frequency, and the band width must all
            // render in their own places. `contains("0.5")` alone passed while the
            // message read "palindromic variant 0.08 ... within A/ of 0.5".
            assert!(detail.contains("T/A"), "{detail}");
            assert!(detail.contains("within 0.08 of 0.5"), "{detail}");
            // The offending frequency itself, to four places, so the message names
            // the number an operator would go looking for.
            let offending = if (exposure_eaf - 0.5).abs() <= 0.08 {
                exposure_eaf
            } else {
                outcome_eaf
            };
            assert!(detail.contains(&format!("{offending:.4}")), "{detail}");
        }
    }

    /// Narrowing the band admits frequencies the default refuses. Nothing resolves
    /// a frequency of exactly 0.5, at any width, because nothing can.
    #[test]
    fn the_ambiguity_band_is_configurable_but_never_admits_one_half() {
        let permissive = AlleleHarmonizer::new().with_palindrome_ambiguity(0.0);
        let pair = harmonize(
            &permissive,
            vec![row("1:100:A:T", "T", "A", 0.20, Some(0.46))],
            vec![row("1:100:A:T", "T", "A", 0.10, Some(0.48))],
        )
        .expect("aligns at a zero-width band");
        assert_eq!(pair.instruments().n_instruments(), 1);

        let err = harmonize(
            &permissive,
            vec![row("1:100:A:T", "T", "A", 0.20, Some(0.5))],
            vec![row("1:100:A:T", "T", "A", 0.10, Some(0.2))],
        )
        .expect_err("exactly 0.5 is never resolvable");
        assert_eq!(err.kind(), Some(CausalErrorKind::InsufficientInstruments));
    }

    /// A palindromic variant whose letters are not even the same two alleles is a
    /// plain mismatch, not an ambiguity — so it must not consume the frequency path.
    #[test]
    fn a_palindromic_exposure_against_different_alleles_is_a_mismatch() {
        let pair = harmonize(
            &AlleleHarmonizer::new(),
            vec![
                row("1:100:A:T", "T", "A", 0.20, Some(0.2)),
                row("1:200:C:T", "T", "C", 0.30, Some(0.4)),
            ],
            vec![
                row("1:100:A:T", "C", "G", 0.10, Some(0.2)),
                row("1:200:C:T", "T", "C", 0.15, Some(0.4)),
            ],
        )
        .expect("the second instrument survives");
        let detail = pair.dropped()[0].1.detail();
        assert!(detail.contains("neither directly"), "{detail}");
    }

    /// Every candidate is accounted for exactly once: as a survivor or as a drop.
    /// This is the crate's "every variant is explainable" invariant, and it is what
    /// makes an estimate's instrument count reconcilable against its input.
    #[test]
    fn every_candidate_is_either_an_instrument_or_a_recorded_drop() {
        let candidates = vec![
            row("1:100:A:G", "G", "A", 0.20, Some(0.3)),
            row("1:200:C:T", "T", "C", 0.30, Some(0.4)),
            row("1:300:A:T", "T", "A", 0.40, Some(0.5)),
            row("1:400:G:C", "C", "G", 0.50, Some(0.2)),
            row("1:500:A:G", "G", "A", 0.60, Some(0.1)),
        ];
        let outcome = vec![
            row("1:100:A:G", "G", "A", 0.10, Some(0.3)),
            // 1:200 absent -> MissingInOutcome
            // 1:300 palindromic at exactly 0.5 -> HarmonizationFailed
            row("1:300:A:T", "T", "A", 0.20, Some(0.5)),
            // 1:400 unrelated alleles -> HarmonizationFailed
            row("1:400:G:C", "A", "T", 0.25, Some(0.2)),
            row("1:500:A:G", "A", "G", 0.30, Some(0.9)),
        ];
        let total = candidates.len();

        let pair = harmonize(&AlleleHarmonizer::new(), candidates, outcome).expect("aligns some");
        assert_eq!(
            pair.instruments().n_instruments() + pair.dropped().len(),
            total,
            "every candidate must be accounted for exactly once"
        );
        assert_eq!(pair.instruments().n_instruments(), 2);
        // And one alignment per surviving instrument, which is what keeps each
        // instrument's alleles from being attributed to its neighbour.
        assert_eq!(pair.alignments().len(), pair.instruments().n_instruments());
    }

    /// Survivors keep **candidate order**, which is the order the LD matrix and the
    /// candidate index are built in. A harmonizer that emitted outcome order would
    /// misalign every correlation without failing any dimension check.
    #[test]
    fn survivors_are_returned_in_candidate_order_not_outcome_order() {
        let pair = harmonize(
            &AlleleHarmonizer::new(),
            vec![
                row("1:100:A:G", "G", "A", 0.20, Some(0.3)),
                row("1:200:C:T", "T", "C", 0.30, Some(0.4)),
                row("1:300:A:G", "G", "A", 0.40, Some(0.5)),
            ],
            // Deliberately reversed relative to the candidates.
            vec![
                row("1:300:A:G", "G", "A", 0.20, Some(0.5)),
                row("1:200:C:T", "T", "C", 0.15, Some(0.4)),
                row("1:100:A:G", "G", "A", 0.10, Some(0.3)),
            ],
        )
        .expect("aligns");

        let variants: Vec<&str> = pair.instruments().variants().iter().map(|v| &**v).collect();
        assert_eq!(variants, vec!["1:100:A:G", "1:200:C:T", "1:300:A:G"]);
        // And each instrument's outcome effect travelled with its own variant.
        let dataset = pair.instruments().dataset(None);
        assert_abs_diff_eq!(dataset.beta_outcome()[0], 0.10, epsilon = 1e-12);
        assert_abs_diff_eq!(dataset.beta_outcome()[2], 0.20, epsilon = 1e-12);
    }

    /// An exposure oriented to REF rather than ALT sets the LD sign flag, because
    /// `R` is signed against ALT. This is the case that makes the flag more than a
    /// constant `false`.
    #[test]
    fn a_ref_oriented_exposure_marks_the_instrument_for_an_ld_sign_flip() {
        // Id says REF=A, ALT=G, but the effect is stated on A.
        let pair = harmonize(
            &AlleleHarmonizer::new(),
            vec![row("1:100:A:G", "A", "G", 0.20, Some(0.7))],
            vec![row("1:100:A:G", "A", "G", 0.10, Some(0.7))],
        )
        .expect("aligns");

        let alignment = &pair.alignments()[0];
        assert_eq!(&*alignment.effect_allele, "A");
        assert!(
            alignment.allele_flipped,
            "the harmonized effect allele is REF, so R's row and column must be negated"
        );
        assert_eq!(pair.ld_sign_flips(), vec![true]);
    }

    /// The flag vector is one per instrument, in instrument order, and mixes.
    #[test]
    fn the_ld_sign_flags_are_one_per_instrument_in_instrument_order() {
        let pair = harmonize(
            &AlleleHarmonizer::new(),
            vec![
                // ALT-oriented -> no flip.
                row("1:100:A:G", "G", "A", 0.20, Some(0.3)),
                // REF-oriented -> flip.
                row("1:200:C:T", "C", "T", 0.30, Some(0.6)),
                row("1:300:A:G", "G", "A", 0.40, Some(0.5)),
            ],
            vec![
                row("1:100:A:G", "G", "A", 0.10, Some(0.3)),
                row("1:200:C:T", "C", "T", 0.15, Some(0.6)),
                row("1:300:A:G", "G", "A", 0.20, Some(0.5)),
            ],
        )
        .expect("aligns");
        assert_eq!(pair.ld_sign_flips(), vec![false, true, false]);
    }

    /// An RSID is an opaque join key. Orientation comes from the row, so a known
    /// ALT orientation harmonizes and leaves the LD sign alone.
    #[test]
    fn an_rsid_candidate_with_known_orientation_is_harmonized() {
        let pair = harmonize(
            &AlleleHarmonizer::new(),
            vec![row("rs12345", "G", "A", 0.20, Some(0.3))],
            vec![row("rs12345", "G", "A", 0.10, Some(0.3))],
        )
        .expect("a known orientation is enough");

        assert!(pair.dropped().is_empty());
        assert_eq!(pair.instruments().n_instruments(), 1);
        let alignment = &pair.alignments()[0];
        assert_eq!(&*alignment.effect_allele, "G");
        assert!(!alignment.allele_flipped);
        assert_eq!(pair.ld_sign_flips(), vec![false]);
    }

    /// Unknown orientation has nothing to measure the LD sign against, so the
    /// candidate is dropped with the same reason the id parse gives.
    #[test]
    fn a_candidate_with_unknown_orientation_is_dropped() {
        let pair = harmonize(
            &AlleleHarmonizer::new(),
            vec![
                row_with_orientation("rs12345", "G", "A", 0.20, Some(0.3), None),
                row("1:200:C:T", "T", "C", 0.30, Some(0.4)),
            ],
            vec![
                row_with_orientation("rs12345", "G", "A", 0.10, Some(0.3), None),
                row("1:200:C:T", "T", "C", 0.15, Some(0.4)),
            ],
        )
        .expect("the oriented instrument survives");

        assert_eq!(pair.dropped().len(), 1);
        assert_eq!(&*pair.dropped()[0].0, "rs12345");
        let detail = pair.dropped()[0].1.detail();
        assert!(detail.contains("ALT allele"), "{detail}");
        assert!(detail.contains("rs12345"), "{detail}");
    }

    /// The harmonized set must stay indexed by a subset of the candidates in their
    /// order, which is what lets `ExposureWorkUnit::ld_for` subset the matrix by id.
    /// Exercised against a real work unit carrying LD, because that is the
    /// composition the contract is about.
    #[test]
    fn the_harmonized_set_subsets_the_units_ld_matrix() {
        let candidates = vec![
            row("1:100:A:G", "G", "A", 0.20, Some(0.3)),
            row("1:200:C:T", "T", "C", 0.30, Some(0.4)),
            row("1:300:A:G", "G", "A", 0.40, Some(0.5)),
        ];
        let ld = LdMatrix::new(
            candidates.iter().map(|r| r.variant_id.clone()).collect(),
            ndarray::array![[1.0, 0.5, 0.1], [0.5, 1.0, 0.2], [0.1, 0.2, 1.0]],
        )
        .expect("valid matrix");
        let unit =
            ExposureWorkUnit::new(Arc::from("exposure"), candidates, Some(ld)).expect("valid unit");

        // The middle candidate is absent from the outcome, so it drops out and the
        // matrix must shrink to the two survivors.
        let pair = AlleleHarmonizer::new()
            .harmonize(
                &unit,
                Arc::from("outcome"),
                vec![
                    row("1:100:A:G", "G", "A", 0.10, Some(0.3)),
                    row("1:300:A:G", "G", "A", 0.20, Some(0.5)),
                ],
            )
            .expect("aligns");

        let subset = unit
            .ld_for(pair.instruments().variants())
            .expect("subsets")
            .expect("the unit carries LD");
        assert_eq!(subset.n(), 2);
        // r(1:100, 1:300) was 0.1 in the full matrix.
        assert_abs_diff_eq!(subset.r(0, 1), 0.1, epsilon = 1e-12);
    }
}
