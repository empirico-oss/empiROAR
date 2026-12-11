//! Resolve a `sample_set_id` string to its dense cohort index.
//!
//! The inline observer needs to map each incoming
//! [`crate::gwas::AssociationResult`]'s `sample_set_id` to a small integer used
//! by [`MetaContribution::cohort_idx`](crate::meta::contribution::MetaContribution).
//! That mapping is built once at run setup from the configured cohort list and
//! consulted on every record.
//!
//! [`CohortResolver`] is a thin abstraction so a future implementation backed
//! by interned symbol ids (a denser `Vec<u16>` indexed by symbol id) can drop
//! in without touching the observer.

use ahash::AHashMap;

/// Lookup from cohort name (`sample_set_id`) to the dense cohort index used
/// by [`MetaContribution`].
#[derive(Debug)]
pub struct CohortResolver {
    cohorts: Vec<String>,
    by_name: AHashMap<String, u16>,
}

impl CohortResolver {
    pub fn new(cohorts: Vec<String>) -> Self {
        assert!(
            cohorts.len() <= u16::MAX as usize,
            "cohort count exceeds u16 range"
        );
        let by_name: AHashMap<String, u16> = cohorts
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as u16))
            .collect();
        Self { cohorts, by_name }
    }

    /// Resolve a sample-set id to its dense cohort index, or `None` if the id
    /// was not registered at run setup. Unknown ids are ignored by the inline
    /// observer rather than treated as an error: this lets future paths mix
    /// curated cohort subsets with broader runs without breaking the meta path.
    #[inline]
    pub fn resolve(&self, sample_set_id: &str) -> Option<u16> {
        self.by_name.get(sample_set_id).copied()
    }

    pub fn len(&self) -> usize {
        self.cohorts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cohorts.is_empty()
    }

    pub fn cohorts(&self) -> &[String] {
        &self.cohorts
    }

    /// Reverse lookup: dense cohort index back to the registered name.
    /// Returns `None` for indices outside the registered range.
    #[inline]
    pub fn name_for_idx(&self, idx: u16) -> Option<&str> {
        self.cohorts.get(idx as usize).map(String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_returns_dense_indices_in_declaration_order() {
        let r = CohortResolver::new(vec!["pop1".into(), "pop2".into(), "pop3".into()]);
        assert_eq!(r.resolve("pop1"), Some(0));
        assert_eq!(r.resolve("pop2"), Some(1));
        assert_eq!(r.resolve("pop3"), Some(2));
        assert_eq!(r.len(), 3);
    }

    #[test]
    fn resolve_returns_none_for_unknown_id() {
        let r = CohortResolver::new(vec!["pop1".into()]);
        assert!(r.resolve("nope").is_none());
    }
}
