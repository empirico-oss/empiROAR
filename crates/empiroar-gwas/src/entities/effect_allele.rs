//! Which stored roar allele a row's effect fields are relative to.
//!
//! Resolves labels only. The row owns the bits that decide which variant
//! applies; this type does not inspect them.

use empiroar_core::variant_alleles::VariantAlleles;

/// The allele `beta`, the odds ratios, and `n_alt_*` are relative to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EffectAlleleOrientation {
    /// Effect fields are relative to the stored roar alternate.
    Alt,
    /// Effect fields are relative to the stored roar reference.
    ///
    /// Reached only by a row that has not yet been finalized: the internal
    /// fit ran on the cohort-minor allele and `reorient_to_alt` has not
    /// undone it. A finalized alt-run row is always [`Self::Alt`].
    Ref,
}

impl EffectAlleleOrientation {
    /// `(effect, other)` for the stored labels. Does not allocate.
    #[inline]
    pub(crate) fn effect_and_other(self, alleles: &VariantAlleles) -> (&str, &str) {
        match self {
            Self::Alt => (alleles.alternate(), alleles.reference()),
            Self::Ref => (alleles.reference(), alleles.alternate()),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    fn alleles() -> VariantAlleles {
        VariantAlleles::new(Arc::from("A"), Arc::from("G"))
    }

    #[test]
    fn alt_orientation_reports_alternate_then_reference() {
        assert_eq!(
            EffectAlleleOrientation::Alt.effect_and_other(&alleles()),
            ("G", "A")
        );
    }

    #[test]
    fn ref_orientation_reports_reference_then_alternate() {
        assert_eq!(
            EffectAlleleOrientation::Ref.effect_and_other(&alleles()),
            ("A", "G")
        );
    }
}
