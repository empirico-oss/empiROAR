//! Stored roar `ref`/`alt` labels of one variant.
//!
//! Labels are carried verbatim. Case folding and effect/other orientation are
//! a later consumer's job; inventing either here would make two formats disagree
//! about the same stored bytes.

use std::sync::Arc;

/// Stored roar `ref`/`alt` labels of one variant, verbatim (no case folding).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VariantAlleles {
    reference: Arc<str>,
    alternate: Arc<str>,
}

impl VariantAlleles {
    pub fn new(reference: Arc<str>, alternate: Arc<str>) -> Self {
        Self {
            reference,
            alternate,
        }
    }

    pub fn reference(&self) -> &str {
        &self.reference
    }

    pub fn alternate(&self) -> &str {
        &self.alternate
    }

    /// The interned reference handle. Consumers that clone a result row bump
    /// this refcount instead of copying the label.
    pub fn reference_arc(&self) -> &Arc<str> {
        &self.reference
    }

    /// The interned alternate handle.
    pub fn alternate_arc(&self) -> &Arc<str> {
        &self.alternate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accessors_return_stored_labels_verbatim() {
        let alleles = VariantAlleles::new(Arc::from("aC"), Arc::from("gT"));
        assert_eq!(alleles.reference(), "aC");
        assert_eq!(alleles.alternate(), "gT");
    }

    #[test]
    fn equality_is_by_content_not_handle() {
        let left = VariantAlleles::new(Arc::from("A"), Arc::from("T"));
        let right = VariantAlleles::new(Arc::from("A"), Arc::from("T"));
        assert_eq!(left, right);
        assert!(!Arc::ptr_eq(left.reference_arc(), right.reference_arc()));
    }
}
