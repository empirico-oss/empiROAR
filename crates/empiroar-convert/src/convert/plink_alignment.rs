//! PLINK-specific allele alignment policy.

use crate::convert::allele_alignment::{
    AlignmentStatus, AlleleAligner, AlleleAlignment, ObservedAlleles, ReferenceGenome, SkipReason,
};
use empiroar_core::variant_id;
use empiroar_core::{BimRefAllele, ReferenceUnalignedVariants};

/// Aligns PLINK A1/A2 against an optional reference genome.
///
/// PLINK BIM files do not record which allele is the reference: the A1/A2
/// columns are minor/major by convention, so column order cannot orient
/// REF/ALT. The aligner resolves orientation from, in priority order, the
/// variant id (`--ref-from-id`), an explicit [`BimRefAllele`] declaration, or —
/// by default — by matching each allele against the FASTA reference span at the
/// variant's position. Span matching is the only length-agnostic way to
/// distinguish a deletion (`CT -> C`, longer allele is REF) from an insertion
/// (`C -> CT`, shorter allele is REF) at the same coordinate.
#[derive(Debug, Clone, Copy)]
pub struct PlinkAlleleAligner {
    /// Which BIM column the caller asserts is the reference allele.
    bim_ref_allele: BimRefAllele,
    /// Parse REF/ALT from the `chrom:pos:ref:alt` variant id and orient by it,
    /// validating against the BIM alleles (and FASTA, when supplied). Takes
    /// precedence over [`Self::bim_ref_allele`].
    ref_from_id: bool,
}

impl PlinkAlleleAligner {
    /// Construct an aligner from the resolved BIM-reference declaration and
    /// `--ref-from-id` toggle.
    pub fn new(bim_ref_allele: BimRefAllele, ref_from_id: bool) -> Self {
        Self {
            bim_ref_allele,
            ref_from_id,
        }
    }
}

impl Default for PlinkAlleleAligner {
    fn default() -> Self {
        Self::new(BimRefAllele::Unknown, false)
    }
}

impl AlleleAligner for PlinkAlleleAligner {
    /// `--ref-from-id` orientation trusts that `observed.id` is a genuine
    /// `chrom:pos:ref:alt` identifier. A synthesized id (fabricated from the
    /// A1/A2 columns for an rsID BIM row) parses back to the same allele pair
    /// and would orient by column order. The convert entry point rejects such
    /// inputs up front (`ref_from_id_preflight::validate_ref_from_id_bim`); this
    /// aligner cannot re-derive that distinction from the metadata alone, so
    /// direct library callers must uphold the same precondition.
    fn align(
        &self,
        observed: &ObservedAlleles,
        reference: Option<&dyn ReferenceGenome>,
        unaligned_policy: ReferenceUnalignedVariants,
    ) -> AlleleAlignment {
        let ObservedAlleles {
            chrom,
            pos,
            id,
            a1,
            a2,
        } = observed;

        if is_multiallelic(a1, a2) {
            return AlleleAlignment::Skip(SkipReason::Multiallelic);
        }

        // With no orienting signal at all — no FASTA, no id parsing, and no
        // explicit column declaration — keep the decoder's provisional labels
        // (A1=ALT, A2=REF). An explicit `--bim-ref-allele a1|a2` or
        // `--ref-from-id` still orients without a FASTA.
        if reference.is_none() && !self.ref_from_id && self.bim_ref_allele == BimRefAllele::Unknown
        {
            return AlleleAlignment::keep(a2.clone(), a1.clone(), AlignmentStatus::NoReference);
        }

        if self.ref_from_id {
            return self.align_from_id(chrom, *pos, id, a1, a2, reference, unaligned_policy);
        }

        match self.bim_ref_allele {
            BimRefAllele::A1 => {
                self.align_declared(a1, a2, true, chrom, *pos, reference, unaligned_policy)
            }
            BimRefAllele::A2 => {
                self.align_declared(a1, a2, false, chrom, *pos, reference, unaligned_policy)
            }
            BimRefAllele::Unknown => {
                self.align_unknown(chrom, *pos, a1, a2, reference, unaligned_policy)
            }
        }
    }
}

impl PlinkAlleleAligner {
    /// Unresolved-orientation fallback for `--bim-ref-allele unknown` only:
    /// under `Keep`, retain the decoder's provisional labels (REF=A2, ALT=A1);
    /// under `Drop`, skip. `reason` records why orientation could not be
    /// resolved (`Mismatch` = reference matched neither allele; `Ambiguous` =
    /// both column orders matched, or no reference was available to
    /// disambiguate).
    ///
    /// This must not be used for explicit `--bim-ref-allele a1|a2` /
    /// `--ref-from-id` conflicts: those carry a user-chosen orientation that
    /// [`Self::honor_or_skip`] preserves instead of reverting to A2=REF.
    fn fallback_or_skip(
        &self,
        a1: &str,
        a2: &str,
        reason: SkipReason,
        policy: ReferenceUnalignedVariants,
    ) -> AlleleAlignment {
        if policy != ReferenceUnalignedVariants::Keep {
            return AlleleAlignment::Skip(reason);
        }
        // Provisional labels: decoder counts A1, which is ALT here, so
        // `encoded_allele_is_alt = true`.
        AlleleAlignment::fallback(a2.to_string(), a1.to_string(), true, reason)
    }

    /// Explicit-override outcome when a supplied FASTA disagrees with the user's
    /// declared (`--bim-ref-allele a1|a2`) or id-derived (`--ref-from-id`)
    /// orientation. The override is authoritative: under `Keep` the chosen
    /// REF/ALT are emitted (annotated `Fallback(ExplicitReferenceConflict)` so
    /// the honored disagreement is distinct from unknown-path `Mismatch`
    /// fallbacks in `fallback_by_exception` / `info.reference_alignment`); under
    /// `Drop` the row is skipped.
    ///
    /// Distinct from [`Self::fallback_or_skip`], which reverts to provisional
    /// A2=REF for genuinely unresolved orientation. Here the caller has already
    /// decided REF/ALT, so honoring it never re-derives the swap.
    fn honor_or_skip(
        &self,
        ref_allele: &str,
        alt_allele: &str,
        encoded_allele_is_alt: bool,
        policy: ReferenceUnalignedVariants,
    ) -> AlleleAlignment {
        if policy != ReferenceUnalignedVariants::Keep {
            return AlleleAlignment::Skip(SkipReason::ExplicitReferenceConflict);
        }
        AlleleAlignment::fallback(
            ref_allele.to_string(),
            alt_allele.to_string(),
            encoded_allele_is_alt,
            SkipReason::ExplicitReferenceConflict,
        )
    }

    /// Map a resolved REF column to `(ref, alt, status)` from PLINK A1/A2.
    fn orient_from_columns<'a>(
        ref_is_a1: bool,
        a1: &'a str,
        a2: &'a str,
    ) -> (&'a str, &'a str, AlignmentStatus) {
        if ref_is_a1 {
            (a1, a2, AlignmentStatus::Swapped)
        } else {
            (a2, a1, AlignmentStatus::Aligned)
        }
    }

    /// `--ref-from-id`: orient by the `chrom:pos:ref:alt` id, validating the
    /// parsed alleles against the BIM columns and (when present) the FASTA.
    fn align_from_id(
        &self,
        chrom: &str,
        pos: u32,
        id: &str,
        a1: &str,
        a2: &str,
        reference: Option<&dyn ReferenceGenome>,
        unaligned_policy: ReferenceUnalignedVariants,
    ) -> AlleleAlignment {
        // Structural failures leave no trustworthy orientation to honor, so the
        // row is skipped regardless of the unaligned policy: an unparseable id,
        // a stale/wrong locus (same alleles at a different coordinate), or an
        // allele pair that names a different variant than the BIM row.
        // Chromosome spellings are canonicalized (`chr21` vs `21`).
        let Some(parsed) = variant_id::parse(id) else {
            return AlleleAlignment::Skip(SkipReason::Mismatch);
        };
        if !locus_matches(&parsed.chrom, parsed.position, chrom, pos) {
            return AlleleAlignment::Skip(SkipReason::Mismatch);
        }
        let bim_pair_matches = (parsed.ref_allele == *a1 && parsed.alt_allele == *a2)
            || (parsed.ref_allele == *a2 && parsed.alt_allele == *a1);
        if !bim_pair_matches {
            return AlleleAlignment::Skip(SkipReason::Mismatch);
        }
        // The id orients the row: REF is whichever BIM column the id names as
        // REF. This orientation is honored even if a supplied FASTA disagrees
        // (the user's id is authoritative); the FASTA only downgrades provenance
        // to `Fallback(ExplicitReferenceConflict)` under `Keep` or drops the row
        // under `Drop`.
        let (ref_allele, alt_allele, status) =
            Self::orient_from_columns(parsed.ref_allele == *a1, a1, a2);
        if let Some(reference) = reference {
            if !allele_matches_reference_span(reference, chrom, pos, &parsed.ref_allele) {
                return self.honor_or_skip(
                    ref_allele,
                    alt_allele,
                    status.encoded_allele_is_alt(),
                    unaligned_policy,
                );
            }
        }
        AlleleAlignment::keep(ref_allele.to_string(), alt_allele.to_string(), status)
    }

    /// Explicit `--bim-ref-allele a1|a2`: trust the declared reference column.
    /// The declaration is authoritative for orientation; a supplied FASTA that
    /// disagrees only downgrades provenance (honored under `Keep`, dropped under
    /// `Drop`) rather than reverting to the other column.
    ///
    /// `declared_is_a1` records whether the caller declared A1 as REF (so
    /// `encoded_allele_is_alt` is derived correctly). When A1 is declared REF
    /// the counted allele is REF (`Swapped`, `encoded_allele_is_alt = false`);
    /// otherwise `Aligned`.
    fn align_declared(
        &self,
        a1: &str,
        a2: &str,
        declared_is_a1: bool,
        chrom: &str,
        pos: u32,
        reference: Option<&dyn ReferenceGenome>,
        unaligned_policy: ReferenceUnalignedVariants,
    ) -> AlleleAlignment {
        let (declared_ref, other, status) = Self::orient_from_columns(declared_is_a1, a1, a2);
        if let Some(reference) = reference {
            if !allele_matches_reference_span(reference, chrom, pos, declared_ref) {
                return self.honor_or_skip(
                    declared_ref,
                    other,
                    status.encoded_allele_is_alt(),
                    unaligned_policy,
                );
            }
        }
        AlleleAlignment::keep(declared_ref.to_string(), other.to_string(), status)
    }

    /// `--bim-ref-allele unknown`: resolve orientation from the FASTA span.
    ///
    /// Each allele is compared against the reference span of its own length at
    /// `pos`; the single column that matches becomes REF. This is length-
    /// agnostic, so a deletion (`CT -> C`) and an insertion (`C -> CT`) at one
    /// coordinate resolve to opposite orientations instead of collapsing by
    /// which allele is shorter. Both matching (a homopolymer coincidence) or a
    /// missing FASTA is `Ambiguous`; neither matching is `Mismatch`.
    fn align_unknown(
        &self,
        chrom: &str,
        pos: u32,
        a1: &str,
        a2: &str,
        reference: Option<&dyn ReferenceGenome>,
        unaligned_policy: ReferenceUnalignedVariants,
    ) -> AlleleAlignment {
        let Some(reference) = reference else {
            return self.fallback_or_skip(a1, a2, SkipReason::Ambiguous, unaligned_policy);
        };
        let a1_matches = allele_matches_reference_span(reference, chrom, pos, a1);
        let a2_matches = allele_matches_reference_span(reference, chrom, pos, a2);
        match (a1_matches, a2_matches) {
            (true, false) => {
                AlleleAlignment::keep(a1.to_string(), a2.to_string(), AlignmentStatus::Swapped)
            }
            (false, true) => {
                AlleleAlignment::keep(a2.to_string(), a1.to_string(), AlignmentStatus::Aligned)
            }
            (true, true) => self.fallback_or_skip(a1, a2, SkipReason::Ambiguous, unaligned_policy),
            (false, false) => self.fallback_or_skip(a1, a2, SkipReason::Mismatch, unaligned_policy),
        }
    }
}

/// Whether `allele` equals the reference span of the same length starting at
/// `pos`, case-insensitively. A `None` span (out of range / non-ACGTN) never
/// matches. Single-base alleles use the allocation-free byte lookup; multi-base
/// alleles (indels) fetch the span.
fn allele_matches_reference_span(
    reference: &dyn ReferenceGenome,
    chrom: &str,
    pos: u32,
    allele: &str,
) -> bool {
    let bytes = allele.as_bytes();
    if bytes.len() == 1 {
        return reference
            .reference_base_at(chrom, pos)
            .is_some_and(|ref_byte| ref_byte.eq_ignore_ascii_case(&bytes[0]));
    }
    reference
        .reference_span_at(chrom, pos, bytes.len())
        .is_some_and(|span| span.eq_ignore_ascii_case(allele))
}

fn is_multiallelic(a1: &str, a2: &str) -> bool {
    a1.contains(',') || a2.contains(',') || a1.contains('/') || a2.contains('/')
}

/// Whether the id's parsed locus refers to the same variant coordinate as the
/// BIM row, tolerating `chr21`/`21` spelling differences. An unrecognized
/// chromosome falls back to raw comparison so an unusual contig fails closed
/// (no match) rather than being silently accepted.
fn locus_matches(id_chrom: &str, id_pos: u32, bim_chrom: &str, bim_pos: u32) -> bool {
    if id_pos != bim_pos {
        return false;
    }
    match (
        empiroar_core::chromosome::canonical(id_chrom),
        empiroar_core::chromosome::canonical(bim_chrom),
    ) {
        (Some(id_canonical), Some(bim_canonical)) => id_canonical == bim_canonical,
        _ => id_chrom == bim_chrom,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::allele_alignment::{KeptProvenance, ReferenceGenome};

    /// A fixed reference sequence, 1-based. `reference_span_at` reads a window;
    /// out-of-range returns `None`.
    struct SeqReference {
        seq: Vec<u8>,
    }

    impl SeqReference {
        fn new(seq: &str) -> Self {
            Self {
                seq: seq.as_bytes().to_vec(),
            }
        }
    }

    impl ReferenceGenome for SeqReference {
        fn reference_span_at(&self, _chrom: &str, pos: u32, len: usize) -> Option<String> {
            if pos == 0 {
                return None;
            }
            let start = (pos - 1) as usize;
            let end = start.checked_add(len)?;
            if end > self.seq.len() {
                return None;
            }
            Some(
                String::from_utf8(self.seq[start..end].to_vec())
                    .expect("ascii fixture")
                    .to_uppercase(),
            )
        }
    }

    fn observed_at(pos: u32, a1: &str, a2: &str) -> ObservedAlleles {
        ObservedAlleles {
            chrom: "chr1".into(),
            pos,
            id: format!("chr1:{pos}:{a2}:{a1}"),
            a1: a1.into(),
            a2: a2.into(),
        }
    }

    fn observed_with_id(pos: u32, id: &str, a1: &str, a2: &str) -> ObservedAlleles {
        ObservedAlleles {
            chrom: "chr1".into(),
            pos,
            id: id.into(),
            a1: a1.into(),
            a2: a2.into(),
        }
    }

    fn keep_fields(alignment: AlleleAlignment) -> (String, String, bool, AlignmentStatus) {
        match alignment {
            AlleleAlignment::Kept(kept) => match kept.provenance {
                KeptProvenance::Aligned(status) => (
                    kept.ref_allele,
                    kept.alt_allele,
                    kept.encoded_allele_is_alt,
                    status,
                ),
                KeptProvenance::Fallback(reason) => {
                    panic!("expected reference-aligned Keep, got Fallback({reason:?})")
                }
            },
            AlleleAlignment::Skip(reason) => panic!("expected Keep, got Skip({reason:?})"),
        }
    }

    fn fallback_fields(alignment: AlleleAlignment) -> (String, String, bool, SkipReason) {
        match alignment {
            AlleleAlignment::Kept(kept) => match kept.provenance {
                KeptProvenance::Fallback(exception) => (
                    kept.ref_allele,
                    kept.alt_allele,
                    kept.encoded_allele_is_alt,
                    exception,
                ),
                KeptProvenance::Aligned(status) => {
                    panic!("expected Fallback, got Aligned({status:?})")
                }
            },
            AlleleAlignment::Skip(reason) => panic!("expected Fallback, got Skip({reason:?})"),
        }
    }

    fn skip_reason(alignment: AlleleAlignment) -> SkipReason {
        match alignment {
            AlleleAlignment::Skip(reason) => reason,
            AlleleAlignment::Kept(_) => panic!("expected Skip"),
        }
    }

    #[test]
    fn no_reference_default_is_a1_alt() {
        let aligner = PlinkAlleleAligner::default();
        let (ref_a, alt_a, encoded, status) = keep_fields(aligner.align(
            &observed_at(2, "A", "G"),
            None,
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(ref_a, "G");
        assert_eq!(alt_a, "A");
        assert!(encoded);
        assert_eq!(status, AlignmentStatus::NoReference);
        assert_eq!(status.encoded_allele_is_alt(), encoded);
    }

    #[test]
    fn unknown_snv_aligned_when_a2_is_ref() {
        // ref[2] = C. A1=T, A2=C -> A2 matches -> REF=C (Aligned).
        let aligner = PlinkAlleleAligner::default();
        let reference = SeqReference::new("ACGT");
        let (ref_a, alt_a, encoded, status) = keep_fields(aligner.align(
            &observed_at(2, "T", "C"),
            Some(&reference),
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(ref_a, "C");
        assert_eq!(alt_a, "T");
        assert!(encoded);
        assert_eq!(status, AlignmentStatus::Aligned);
    }

    #[test]
    fn unknown_snv_swapped_when_a1_is_ref() {
        // ref[1] = A. A1=A, A2=G -> A1 matches -> REF=A (Swapped).
        let aligner = PlinkAlleleAligner::default();
        let reference = SeqReference::new("ACGT");
        let (ref_a, alt_a, encoded, status) = keep_fields(aligner.align(
            &observed_at(1, "A", "G"),
            Some(&reference),
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(ref_a, "A");
        assert_eq!(alt_a, "G");
        assert!(!encoded);
        assert_eq!(status, AlignmentStatus::Swapped);
    }

    #[test]
    fn unknown_snv_mismatch_skips_in_drop_mode() {
        // ref[1] = A; alleles C/G match neither.
        let aligner = PlinkAlleleAligner::default();
        let reference = SeqReference::new("ACGT");
        assert_eq!(
            skip_reason(aligner.align(
                &observed_at(1, "C", "G"),
                Some(&reference),
                ReferenceUnalignedVariants::Drop,
            )),
            SkipReason::Mismatch
        );
    }

    #[test]
    fn unknown_snv_mismatch_keeps_provisional_in_keep_mode() {
        let aligner = PlinkAlleleAligner::default();
        let reference = SeqReference::new("ACGT");
        let (ref_a, alt_a, encoded, exception) = fallback_fields(aligner.align(
            &observed_at(1, "C", "G"),
            Some(&reference),
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(ref_a, "G");
        assert_eq!(alt_a, "C");
        assert!(encoded, "provisional fallback keeps A1 as ALT");
        assert_eq!(exception, SkipReason::Mismatch);
    }

    /// Palindromic SNVs orient by the reference base like any other SNV; the id
    /// stays stable across A1/A2 column order.
    #[test]
    fn palindromic_snv_oriented_by_reference_stable_id() {
        // ref[4] = T. A/T is palindromic.
        let aligner = PlinkAlleleAligner::default();
        let reference = SeqReference::new("ACGT");

        // A1=A, A2=T, ref=T -> A2 matches -> REF=T (Aligned).
        let (ref_a, alt_a, encoded, status) = keep_fields(aligner.align(
            &observed_at(4, "A", "T"),
            Some(&reference),
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(ref_a, "T");
        assert_eq!(alt_a, "A");
        assert!(encoded);
        assert_eq!(status, AlignmentStatus::Aligned);

        // Transposed columns A1=T, A2=A must resolve to the same REF/ALT id.
        let (ref_t, alt_t, encoded_t, status_t) = keep_fields(aligner.align(
            &observed_at(4, "T", "A"),
            Some(&reference),
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(ref_t, "T");
        assert_eq!(alt_t, "A");
        assert!(!encoded_t);
        assert_eq!(status_t, AlignmentStatus::Swapped);
    }

    #[test]
    fn multiallelic_skips() {
        let aligner = PlinkAlleleAligner::default();
        let reference = SeqReference::new("ACGT");
        assert_eq!(
            skip_reason(aligner.align(
                &observed_at(1, "A,C", "G"),
                Some(&reference),
                ReferenceUnalignedVariants::Keep,
            )),
            SkipReason::Multiallelic
        );
    }

    /// A prefix-anchored insertion `G -> GA` at a site where the reference is a
    /// single `G` (not `GA`). Only the shorter allele matches the span -> REF=G,
    /// ALT=GA. Regression for the length-anchor bug: the longer allele must not
    /// be forced to REF.
    #[test]
    fn unknown_insertion_resolves_shorter_ref() {
        // ref = "GC..."; pos 1 base = G, span(1,2) = "GC" != "GA".
        let aligner = PlinkAlleleAligner::default();
        let reference = SeqReference::new("GCTTTT");
        let (ref_a, alt_a, encoded, status) = keep_fields(aligner.align(
            &observed_at(1, "GA", "G"),
            Some(&reference),
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(ref_a, "G");
        assert_eq!(alt_a, "GA");
        assert!(encoded);
        assert_eq!(status, AlignmentStatus::Aligned);
    }

    /// ravila4's deletion counter-example under `unknown`: `CT -> C` at a site
    /// where the reference is `CT`. The longer allele `CT` matches span(1,2)
    /// AND the shorter allele `C` matches span(1,1) (the anchor base), so BOTH
    /// column orders match — genuinely `Ambiguous`. This is the conservative,
    /// correct outcome: `unknown` never mis-orients a deletion into an
    /// insertion (the old length-anchor bug); resolving it requires
    /// `--ref-from-id` or `--bim-ref-allele` (see `ref_from_id_orients_deletion`
    /// and `declared_*`). The old length-anchor path instead silently emitted
    /// REF=C (an insertion), which this rejects.
    #[test]
    fn unknown_deletion_is_ambiguous_without_explicit_orientation() {
        let aligner = PlinkAlleleAligner::default();
        let reference = SeqReference::new("CTGGGG");
        let (_, _, _, exception) = fallback_fields(aligner.align(
            &observed_at(1, "CT", "C"),
            Some(&reference),
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(exception, SkipReason::Ambiguous);
        assert_eq!(
            skip_reason(aligner.align(
                &observed_at(1, "CT", "C"),
                Some(&reference),
                ReferenceUnalignedVariants::Drop,
            )),
            SkipReason::Ambiguous
        );
    }

    /// Co-located insertions keep distinct ids when only the single-base allele
    /// matches the reference span. Against reference `C` (with a non-T run
    /// following), `C -> CT` and `C -> CTT` both have REF=C and their own longer
    /// ALT — the ids differ and neither collapses. This is the unambiguous
    /// `(false, true)` case; the reported poly-T homopolymer coincidence that
    /// triggered the original collapse is covered by
    /// [`unknown_both_match_is_ambiguous`].
    #[test]
    fn colocated_insertions_distinct_when_only_single_base_matches() {
        // ref = "CAAAAA": pos-1 base is C, and span never equals CT / CTT, so
        // only the single-base C matches -> REF=C for both.
        let aligner = PlinkAlleleAligner::default();
        let reference = SeqReference::new("CAAAAA");

        let id_of = |a1: &str, a2: &str| -> (String, String, AlignmentStatus) {
            let (ref_a, alt_a, _, status) = keep_fields(aligner.align(
                &observed_at(1, a1, a2),
                Some(&reference),
                ReferenceUnalignedVariants::Keep,
            ));
            (ref_a, alt_a, status)
        };

        let (r1, a1_alt, s1) = id_of("CT", "C");
        assert_eq!((r1.as_str(), a1_alt.as_str()), ("C", "CT"));
        assert_eq!(s1, AlignmentStatus::Aligned);
        let (r1t, a1t, s1t) = id_of("C", "CT");
        assert_eq!((r1t.as_str(), a1t.as_str()), ("C", "CT"));
        assert_eq!(s1t, AlignmentStatus::Swapped);

        let (r2, a2_alt, _) = id_of("CTT", "C");
        assert_eq!((r2.as_str(), a2_alt.as_str()), ("C", "CTT"));
        assert_ne!(a1_alt, a2_alt, "distinct indels must keep distinct ALT");
    }

    /// The reported poly-T homopolymer condition: at a
    /// poly-T run both `T -> TT` column orders match the span `(true, true)`,
    /// which the old length-anchor tie-break collapsed to a single (duplicate)
    /// id. The fix reports `Ambiguous` (unresolved) instead, so the two orders
    /// never converge and the existing keep/drop policy applies. Reference
    /// coordinates such as `chr21:5031125` map to this case.
    #[test]
    fn unknown_both_match_is_ambiguous() {
        // ref = "TTTTT": span(1,1)="T" matches "T"; span(1,2)="TT" matches "TT".
        let aligner = PlinkAlleleAligner::default();
        let reference = SeqReference::new("TTTTT");
        assert_eq!(
            skip_reason(aligner.align(
                &observed_at(1, "TT", "T"),
                Some(&reference),
                ReferenceUnalignedVariants::Drop,
            )),
            SkipReason::Ambiguous
        );
        let (_, _, _, exception) = fallback_fields(aligner.align(
            &observed_at(1, "TT", "T"),
            Some(&reference),
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(exception, SkipReason::Ambiguous);
    }

    /// `unknown` with no FASTA has no orienting signal, so the decoder's
    /// provisional labels stand (`NoReference`) rather than being flagged.
    #[test]
    fn unknown_without_reference_keeps_provisional() {
        let aligner = PlinkAlleleAligner::default();
        let (ref_a, alt_a, encoded, status) = keep_fields(aligner.align(
            &observed_at(1, "A", "G"),
            None,
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(ref_a, "G");
        assert_eq!(alt_a, "A");
        assert!(encoded);
        assert_eq!(status, AlignmentStatus::NoReference);
    }

    /// `--bim-ref-allele a1` trusts A1 as REF; a supplied FASTA validates it.
    #[test]
    fn declared_a1_ref_validated_by_reference() {
        // ref[1] = A; declare A1=A as REF.
        let aligner = PlinkAlleleAligner::new(BimRefAllele::A1, false);
        let reference = SeqReference::new("ACGT");
        let (ref_a, alt_a, encoded, status) = keep_fields(aligner.align(
            &observed_at(1, "A", "G"),
            Some(&reference),
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(ref_a, "A");
        assert_eq!(alt_a, "G");
        assert!(!encoded, "A1 declared REF -> counted allele is REF");
        assert_eq!(status, AlignmentStatus::Swapped);
    }

    /// `--bim-ref-allele a2` trusts A2 as REF (the decoder's provisional
    /// orientation).
    #[test]
    fn declared_a2_ref_validated_by_reference() {
        // ref[2] = C; declare A2=C as REF.
        let aligner = PlinkAlleleAligner::new(BimRefAllele::A2, false);
        let reference = SeqReference::new("ACGT");
        let (ref_a, alt_a, encoded, status) = keep_fields(aligner.align(
            &observed_at(2, "T", "C"),
            Some(&reference),
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(ref_a, "C");
        assert_eq!(alt_a, "T");
        assert!(encoded);
        assert_eq!(status, AlignmentStatus::Aligned);
    }

    /// `--bim-ref-allele a1` whose declaration conflicts with the FASTA drops
    /// the row under `Drop`: the reference base is the other allele.
    #[test]
    fn declared_a1_conflicting_with_reference_skips_in_drop_mode() {
        // ref[2] = C; declare A1=T as REF -> conflict.
        let aligner = PlinkAlleleAligner::new(BimRefAllele::A1, false);
        let reference = SeqReference::new("ACGT");
        assert_eq!(
            skip_reason(aligner.align(
                &observed_at(2, "T", "C"),
                Some(&reference),
                ReferenceUnalignedVariants::Drop,
            )),
            SkipReason::ExplicitReferenceConflict
        );
    }

    /// `--bim-ref-allele a1` under `Keep` honors the declaration even when the
    /// FASTA disagrees: the explicit override is authoritative, so REF=A1=T
    /// (not the provisional REF=A2=C the old unknown-fallback would emit). The
    /// reference disagreement is recorded as `Fallback(ExplicitReferenceConflict)`.
    #[test]
    fn declared_a1_conflicting_with_reference_honored_in_keep_mode() {
        // ref[2] = C; declare A1=T as REF -> conflict, but Keep honors it.
        let aligner = PlinkAlleleAligner::new(BimRefAllele::A1, false);
        let reference = SeqReference::new("ACGT");
        let (ref_a, alt_a, encoded, exception) = fallback_fields(aligner.align(
            &observed_at(2, "T", "C"),
            Some(&reference),
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(
            ref_a, "T",
            "declared A1=T is honored as REF, not the FASTA C"
        );
        assert_eq!(alt_a, "C");
        assert!(!encoded, "A1 declared REF -> counted allele is REF");
        assert_eq!(exception, SkipReason::ExplicitReferenceConflict);
    }

    /// Symmetric to the A1 case: `--bim-ref-allele a2` under `Keep` honors the
    /// declaration on a FASTA conflict, keeping REF=A2 with A1 counted as ALT.
    #[test]
    fn declared_a2_conflicting_with_reference_honored_in_keep_mode() {
        // ref[1] = A; declare A2=G as REF -> conflict (A1=T, A2=G).
        let aligner = PlinkAlleleAligner::new(BimRefAllele::A2, false);
        let reference = SeqReference::new("ACGT");
        let (ref_a, alt_a, encoded, exception) = fallback_fields(aligner.align(
            &observed_at(1, "T", "G"),
            Some(&reference),
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(ref_a, "G", "declared A2=G is honored as REF");
        assert_eq!(alt_a, "T");
        assert!(encoded, "A2 declared REF -> counted allele A1 is ALT");
        assert_eq!(exception, SkipReason::ExplicitReferenceConflict);
    }

    /// `--bim-ref-allele a1` with no FASTA trusts the declaration outright.
    #[test]
    fn declared_a1_ref_without_reference_is_trusted() {
        let aligner = PlinkAlleleAligner::new(BimRefAllele::A1, false);
        let (ref_a, alt_a, encoded, status) = keep_fields(aligner.align(
            &observed_at(1, "A", "G"),
            None,
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(ref_a, "A");
        assert_eq!(alt_a, "G");
        assert!(!encoded);
        assert_eq!(status, AlignmentStatus::Swapped);
    }

    /// `--ref-from-id` orients from the id and validates against BIM + FASTA.
    #[test]
    fn ref_from_id_orients_and_validates() {
        // id says REF=C, ALT=T at pos 2; ref[2]=C confirms.
        let aligner = PlinkAlleleAligner::new(BimRefAllele::Unknown, true);
        let reference = SeqReference::new("ACGT");
        let (ref_a, alt_a, encoded, status) = keep_fields(aligner.align(
            &observed_with_id(2, "chr1:2:C:T", "T", "C"),
            Some(&reference),
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(ref_a, "C");
        assert_eq!(alt_a, "T");
        assert!(encoded);
        assert_eq!(status, AlignmentStatus::Aligned);
    }

    /// `--ref-from-id` correctly orients a deletion the id declares REF=CT.
    #[test]
    fn ref_from_id_orients_deletion() {
        let aligner = PlinkAlleleAligner::new(BimRefAllele::Unknown, true);
        let reference = SeqReference::new("CTGGGG");
        let (ref_a, alt_a, encoded, status) = keep_fields(aligner.align(
            &observed_with_id(1, "chr1:1:CT:C", "CT", "C"),
            Some(&reference),
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(ref_a, "CT");
        assert_eq!(alt_a, "C");
        assert!(!encoded, "A1=CT is REF from the id");
        assert_eq!(status, AlignmentStatus::Swapped);
    }

    /// `--ref-from-id` whose parsed pair does not match the BIM alleles is a
    /// structural failure: the id names a different variant, so there is no
    /// trustworthy orientation to honor. The row is skipped under **both** Keep
    /// and Drop (not honored, not reverted to provisional labels).
    #[test]
    fn ref_from_id_pair_mismatch_skips_in_both_modes() {
        let aligner = PlinkAlleleAligner::new(BimRefAllele::Unknown, true);
        let reference = SeqReference::new("ACGT");
        for policy in [
            ReferenceUnalignedVariants::Drop,
            ReferenceUnalignedVariants::Keep,
        ] {
            assert_eq!(
                skip_reason(aligner.align(
                    &observed_with_id(2, "chr1:2:C:A", "T", "C"),
                    Some(&reference),
                    policy,
                )),
                SkipReason::Mismatch,
                "pair mismatch must skip under {policy:?}"
            );
        }
    }

    /// `--ref-from-id` whose REF disagrees with the FASTA drops the row under
    /// `Drop`: the id names REF=T at pos 2 but ref[2]=C.
    #[test]
    fn ref_from_id_reference_conflict_skips_in_drop_mode() {
        let aligner = PlinkAlleleAligner::new(BimRefAllele::Unknown, true);
        let reference = SeqReference::new("ACGT");
        assert_eq!(
            skip_reason(aligner.align(
                &observed_with_id(2, "chr1:2:T:C", "T", "C"),
                Some(&reference),
                ReferenceUnalignedVariants::Drop,
            )),
            SkipReason::ExplicitReferenceConflict
        );
    }

    /// `--ref-from-id` under `Keep` honors the id's orientation even when the
    /// FASTA disagrees: the id declares REF=T (A1) at pos 2, so REF=T is kept
    /// despite ref[2]=C, annotated `Fallback(ExplicitReferenceConflict)`.
    #[test]
    fn ref_from_id_reference_conflict_honored_in_keep_mode() {
        let aligner = PlinkAlleleAligner::new(BimRefAllele::Unknown, true);
        let reference = SeqReference::new("ACGT");
        let (ref_a, alt_a, encoded, exception) = fallback_fields(aligner.align(
            &observed_with_id(2, "chr1:2:T:C", "T", "C"),
            Some(&reference),
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(ref_a, "T", "id-declared REF=T is honored, not the FASTA C");
        assert_eq!(alt_a, "C");
        assert!(!encoded, "id names A1=T as REF -> counted allele is REF");
        assert_eq!(exception, SkipReason::ExplicitReferenceConflict);
    }

    /// `--ref-from-id` FASTA conflict on the `Aligned` branch: id names A2 as
    /// REF. Under `Keep` the id orientation is honored, not re-derived from FASTA.
    #[test]
    fn ref_from_id_reference_conflict_honored_aligned_branch() {
        let aligner = PlinkAlleleAligner::new(BimRefAllele::Unknown, true);
        let reference = SeqReference::new("ACGT");
        let (ref_a, alt_a, encoded, exception) = fallback_fields(aligner.align(
            &observed_with_id(2, "chr1:2:T:C", "C", "T"),
            Some(&reference),
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(
            ref_a, "T",
            "id-declared REF=T (A2) is honored, not the FASTA C"
        );
        assert_eq!(alt_a, "C");
        assert!(encoded, "id names A2=T as REF -> counted allele A1 is ALT");
        assert_eq!(exception, SkipReason::ExplicitReferenceConflict);
    }

    /// `--ref-from-id` on a non-CPRA id (e.g. an RSID) cannot be parsed into an
    /// orientation, so the row is skipped under **both** Keep and Drop.
    #[test]
    fn ref_from_id_non_cpra_id_skips_in_both_modes() {
        let aligner = PlinkAlleleAligner::new(BimRefAllele::Unknown, true);
        let reference = SeqReference::new("ACGT");
        for policy in [
            ReferenceUnalignedVariants::Drop,
            ReferenceUnalignedVariants::Keep,
        ] {
            assert_eq!(
                skip_reason(aligner.align(
                    &observed_with_id(2, "rs12345", "T", "C"),
                    Some(&reference),
                    policy,
                )),
                SkipReason::Mismatch,
                "non-CPRA id must skip under {policy:?}"
            );
        }
    }

    /// `--ref-from-id` whose id position disagrees with the BIM row is a
    /// structural failure: a stale CPRA id with the same alleles at a different
    /// coordinate must not orient this locus. Skipped under **both** modes.
    #[test]
    fn ref_from_id_position_mismatch_skips_in_both_modes() {
        let aligner = PlinkAlleleAligner::new(BimRefAllele::Unknown, true);
        let reference = SeqReference::new("ACGT");
        // BIM row at pos 2 but the id names pos 3 with the same C/T pair.
        for policy in [
            ReferenceUnalignedVariants::Drop,
            ReferenceUnalignedVariants::Keep,
        ] {
            assert_eq!(
                skip_reason(aligner.align(
                    &observed_with_id(2, "chr1:3:C:T", "T", "C"),
                    Some(&reference),
                    policy,
                )),
                SkipReason::Mismatch,
                "position mismatch must skip under {policy:?}"
            );
        }
    }

    /// `--ref-from-id` whose id chromosome disagrees with the BIM row is a
    /// structural failure even when position and alleles coincide. Skipped
    /// under **both** modes.
    #[test]
    fn ref_from_id_chromosome_mismatch_skips_in_both_modes() {
        let aligner = PlinkAlleleAligner::new(BimRefAllele::Unknown, true);
        let reference = SeqReference::new("ACGT");
        // Observed row is chr1 (from `observed_with_id`); id names chr2.
        for policy in [
            ReferenceUnalignedVariants::Drop,
            ReferenceUnalignedVariants::Keep,
        ] {
            assert_eq!(
                skip_reason(aligner.align(
                    &observed_with_id(2, "chr2:2:C:T", "T", "C"),
                    Some(&reference),
                    policy,
                )),
                SkipReason::Mismatch,
                "chromosome mismatch must skip under {policy:?}"
            );
        }
    }

    /// `--ref-from-id` locus comparison canonicalizes chromosome spelling, so a
    /// `1` id orients a `chr1` BIM row (and vice versa) at the same position.
    #[test]
    fn ref_from_id_chromosome_spelling_canonicalized() {
        let aligner = PlinkAlleleAligner::new(BimRefAllele::Unknown, true);
        let reference = SeqReference::new("ACGT");
        // id uses the bare `1` spelling; observed row is `chr1`.
        let (ref_a, alt_a, encoded, status) = keep_fields(aligner.align(
            &observed_with_id(2, "1:2:C:T", "T", "C"),
            Some(&reference),
            ReferenceUnalignedVariants::Keep,
        ));
        assert_eq!(ref_a, "C");
        assert_eq!(alt_a, "T");
        assert!(encoded);
        assert_eq!(status, AlignmentStatus::Aligned);
    }
}
