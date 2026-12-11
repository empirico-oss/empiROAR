//! Per-block intern table for stored allele labels.
//!
//! Allele cardinality saturates far below variant count, so the table allocates
//! an `Arc<str>` only on a miss and hands out clones thereafter. It is
//! single-threaded: one table lives for one identity-pass call and is threaded
//! by `&mut`, so there is no lock on the row loop.

use std::sync::Arc;

use ahash::AHashSet;
use empiroar_core::variant_alleles::VariantAlleles;

/// Interns allele labels seen while decoding one identity block.
#[derive(Debug, Default)]
pub(super) struct AlleleInterner {
    table: AHashSet<Arc<str>>,
    /// One wrapper per distinct `(reference, alternate)` pair in this block.
    /// Keyed by the interned string addresses: those are unique per label, so
    /// a repeated pair clones the existing `Arc` and never allocates a probe.
    pairs: std::collections::HashMap<(usize, usize), Arc<VariantAlleles>, ahash::RandomState>,
}

impl AlleleInterner {
    /// Intern `reference` and `alternate` and return one shared pair handle.
    ///
    /// Lookup takes `&str` from the Arrow buffer. A hit clones the existing
    /// `Arc`; a miss allocates the wrapper.
    pub(super) fn alleles(&mut self, reference: &str, alternate: &str) -> Arc<VariantAlleles> {
        let reference = self.intern(reference);
        let alternate = self.intern(alternate);
        let key = (
            Arc::as_ptr(&reference) as *const () as usize,
            Arc::as_ptr(&alternate) as *const () as usize,
        );
        if let Some(existing) = self.pairs.get(&key) {
            return Arc::clone(existing);
        }
        let pair = Arc::new(VariantAlleles::new(reference, alternate));
        self.pairs.insert(key, Arc::clone(&pair));
        pair
    }

    fn intern(&mut self, allele: &str) -> Arc<str> {
        if let Some(existing) = self.table.get(allele) {
            return Arc::clone(existing);
        }
        let interned: Arc<str> = Arc::from(allele);
        self.table.insert(Arc::clone(&interned));
        interned
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_alleles_share_one_allocation() {
        let mut interner = AlleleInterner::default();
        let first = interner.alleles("A", "C");
        let second = interner.alleles("A", "C");
        assert!(Arc::ptr_eq(&first, &second));
        assert!(Arc::ptr_eq(first.reference_arc(), second.reference_arc()));
        assert!(Arc::ptr_eq(first.alternate_arc(), second.alternate_arc()));
    }

    #[test]
    fn reference_and_alternate_share_handles_across_pairs() {
        let mut interner = AlleleInterner::default();
        let forward = interner.alleles("A", "G");
        let reverse = interner.alleles("G", "A");
        assert!(Arc::ptr_eq(
            forward.alternate_arc(),
            reverse.reference_arc()
        ));
        assert!(Arc::ptr_eq(
            forward.reference_arc(),
            reverse.alternate_arc()
        ));
        assert!(!Arc::ptr_eq(&forward, &reverse));
    }

    #[test]
    fn distinct_alleles_get_distinct_handles() {
        let mut interner = AlleleInterner::default();
        let left = interner.alleles("A", "C");
        let right = interner.alleles("A", "T");
        assert!(!Arc::ptr_eq(left.alternate_arc(), right.alternate_arc()));
        assert!(Arc::ptr_eq(left.reference_arc(), right.reference_arc()));
    }

    #[test]
    fn indel_alleles_are_stored_verbatim() {
        let mut interner = AlleleInterner::default();
        let alleles = interner.alleles("aCGT", "a");
        assert_eq!(alleles.reference(), "aCGT");
        assert_eq!(alleles.alternate(), "a");
        let again = interner.alleles("aCGT", "a");
        assert!(Arc::ptr_eq(&alleles, &again));
    }
}
