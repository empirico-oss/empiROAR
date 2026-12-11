//! Allele value objects.
//!
//! Harmonization is where MR silently goes wrong, and the two facts that make
//! it go wrong are properties of an allele *pair*, not of a row: whether the
//! pair is palindromic (so a strand flip is indistinguishable from an allele
//! swap without a frequency) and what its strand complement is. Homing both
//! here keeps the reader (which builds pairs from `chr:pos:ref:alt`) and the
//! harmonizer (which compares them across traits) reading the same answers.

use std::fmt;

/// One allele: an uppercase ACGT string, an indel sequence, or a symbolic
/// value. Kept as a small owned string rather than an enum because empiroar
/// variant ids carry arbitrary indel sequences, not just SNV bases.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Allele(String);

impl Allele {
    /// Normalize to uppercase on construction so every comparison downstream is
    /// case-insensitive without each call site remembering to fold.
    pub fn new(raw: &str) -> Self {
        Allele(raw.to_ascii_uppercase())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// True when every character is A, C, G, or T and the allele is non-empty.
    /// Only such alleles have a meaningful strand complement.
    pub fn is_acgt(&self) -> bool {
        !self.0.is_empty()
            && self
                .0
                .bytes()
                .all(|b| matches!(b, b'A' | b'C' | b'G' | b'T'))
    }

    /// True for a single-base ACGT allele. Palindromy is only defined for SNVs.
    pub fn is_single_base(&self) -> bool {
        self.0.len() == 1 && self.is_acgt()
    }

    /// Reverse complement. `None` for anything that is not pure ACGT, because
    /// complementing a symbolic or empty allele is meaningless rather than
    /// identity — returning `self` there would let a caller treat an
    /// uncomplementable allele as strand-resolved.
    pub fn complement(&self) -> Option<Allele> {
        if !self.is_acgt() {
            return None;
        }
        let complemented: String = self
            .0
            .bytes()
            .rev()
            .map(|b| match b {
                b'A' => 'T',
                b'T' => 'A',
                b'C' => 'G',
                b'G' => 'C',
                _ => unreachable!("is_acgt() guarantees ACGT"),
            })
            .collect();
        Some(Allele(complemented))
    }
}

impl fmt::Display for Allele {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// An ordered (effect, other) allele pair.
///
/// Order is meaningful: the effect allele is the one `beta` refers to. Swapping
/// the pair is what negates an effect size, so the swap is expressed as a method
/// rather than left to callers to do by hand.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllelePair {
    effect: Allele,
    other: Allele,
}

impl AllelePair {
    pub fn new(effect: Allele, other: Allele) -> Self {
        AllelePair { effect, other }
    }

    pub fn effect(&self) -> &Allele {
        &self.effect
    }

    pub fn other(&self) -> &Allele {
        &self.other
    }

    /// The same pair with the roles exchanged. The caller is responsible for
    /// negating the effect size alongside it; [`AllelePair`] is a value object
    /// and does not own the estimate.
    pub fn swapped(&self) -> Self {
        AllelePair {
            effect: self.other.clone(),
            other: self.effect.clone(),
        }
    }

    /// True when the two alleles are single-base complements of each other
    /// (A/T or C/G).
    ///
    /// For such a variant, a strand flip produces exactly the same pair of
    /// letters as an allele swap, so the two are indistinguishable from the
    /// alleles alone. Resolving one requires an effect-allele frequency on both
    /// sides, and where a frequency is near 0.5 it is not resolvable at all.
    /// This is the check that decides whether a variant is safe to align.
    pub fn is_palindromic(&self) -> bool {
        if !self.effect.is_single_base() || !self.other.is_single_base() {
            return false;
        }
        self.effect.complement().as_ref() == Some(&self.other)
    }

    /// The strand-flipped pair, preserving effect/other roles. `None` when
    /// either allele is not pure ACGT.
    pub fn complement(&self) -> Option<AllelePair> {
        Some(AllelePair {
            effect: self.effect.complement()?,
            other: self.other.complement()?,
        })
    }
}

impl fmt::Display for AllelePair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.effect, self.other)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(effect: &str, other: &str) -> AllelePair {
        AllelePair::new(Allele::new(effect), Allele::new(other))
    }

    #[test]
    fn alleles_normalize_to_uppercase() {
        assert_eq!(Allele::new("acgt").as_str(), "ACGT");
    }

    #[test]
    fn complement_reverses_and_complements() {
        assert_eq!(Allele::new("A").complement(), Some(Allele::new("T")));
        assert_eq!(Allele::new("C").complement(), Some(Allele::new("G")));
        // Reverse complement, not per-base complement: ACGT -> ACGT.
        assert_eq!(Allele::new("ACGT").complement(), Some(Allele::new("ACGT")));
        assert_eq!(Allele::new("AAC").complement(), Some(Allele::new("GTT")));
    }

    /// Returning `self` for a non-ACGT allele would let a caller believe it had
    /// resolved strand when it had not.
    #[test]
    fn non_acgt_alleles_have_no_complement() {
        assert_eq!(Allele::new("").complement(), None);
        assert_eq!(Allele::new("<DEL>").complement(), None);
        assert_eq!(Allele::new("N").complement(), None);
    }

    #[test]
    fn a_t_and_c_g_pairs_are_palindromic() {
        assert!(pair("A", "T").is_palindromic());
        assert!(pair("T", "A").is_palindromic());
        assert!(pair("C", "G").is_palindromic());
        assert!(pair("G", "C").is_palindromic());
    }

    #[test]
    fn unambiguous_snv_pairs_are_not_palindromic() {
        assert!(!pair("A", "G").is_palindromic());
        assert!(!pair("C", "T").is_palindromic());
    }

    /// Palindromy is a single-base property. An indel whose sequences happen to
    /// be mutual reverse complements is still unambiguous, because an aligner
    /// cannot produce the same pair by flipping strand.
    #[test]
    fn multi_base_alleles_are_never_palindromic() {
        assert!(!pair("AT", "AT").is_palindromic());
        assert!(!pair("AAC", "GTT").is_palindromic());
        assert!(!pair("A", "").is_palindromic());
    }

    #[test]
    fn swapping_exchanges_effect_and_other() {
        let swapped = pair("A", "G").swapped();
        assert_eq!(swapped.effect(), &Allele::new("G"));
        assert_eq!(swapped.other(), &Allele::new("A"));
    }

    #[test]
    fn pair_complement_preserves_roles() {
        let flipped = pair("A", "G").complement().expect("ACGT pair");
        assert_eq!(flipped.effect(), &Allele::new("T"));
        assert_eq!(flipped.other(), &Allele::new("C"));
    }

    #[test]
    fn pair_complement_is_none_when_either_allele_is_symbolic() {
        assert_eq!(pair("A", "<DEL>").complement(), None);
    }
}
