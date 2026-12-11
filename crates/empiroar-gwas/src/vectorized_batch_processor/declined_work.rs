//! `(sample_set, phenotype)` pairs declined before any null model is fit.

use dashmap::DashMap;
use std::collections::HashSet;

/// Pairs block setup (`score_path::resolve_logistic_fit`) and the
/// quantitative residual loop skip on every chromosome.
///
/// Keyed by sample set first, so a per-block lookup borrows its `&str` keys
/// and allocates nothing.
#[derive(Debug, Default)]
pub(super) struct DeclinedWork {
    by_sample_set: DashMap<String, HashSet<String>>,
    /// Complete-sample count and configured floor for a quantitative pair
    /// declined before residualization. The runner ledger reads this once
    /// when it writes the diagnostic.
    quantitative_floor: DashMap<(String, String), (u32, u32)>,
}

impl DeclinedWork {
    pub(super) fn decline_pair(&self, sample_set_id: &str, phenotype_id: &str) {
        self.by_sample_set
            .entry(sample_set_id.to_string())
            .or_default()
            .insert(phenotype_id.to_string());
    }

    pub(super) fn note_quantitative_floor(
        &self,
        sample_set_id: &str,
        phenotype_id: &str,
        observed: u32,
        floor: u32,
    ) {
        self.decline_pair(sample_set_id, phenotype_id);
        self.quantitative_floor.insert(
            (sample_set_id.to_string(), phenotype_id.to_string()),
            (observed, floor),
        );
    }

    pub(super) fn quantitative_floor(
        &self,
        sample_set_id: &str,
        phenotype_id: &str,
    ) -> Option<(u32, u32)> {
        self.quantitative_floor
            .get(&(sample_set_id.to_string(), phenotype_id.to_string()))
            .map(|entry| *entry)
    }

    pub(super) fn is_pair_declined(&self, sample_set_id: &str, phenotype_id: &str) -> bool {
        self.by_sample_set
            .get(sample_set_id)
            .is_some_and(|phenotypes| phenotypes.contains(phenotype_id))
    }

    pub(super) fn clear_sample_set(&self, sample_set_id: &str) {
        self.by_sample_set.remove(sample_set_id);
        self.quantitative_floor
            .retain(|key, _| key.0 != sample_set_id);
    }

    #[cfg(test)]
    pub(super) fn pair_count(&self) -> usize {
        self.by_sample_set.iter().map(|entry| entry.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_declined_pair_is_scoped_to_its_sample_set() {
        let declined = DeclinedWork::default();
        declined.decline_pair("pop1", "bt");
        declined.decline_pair("pop1", "bt");

        assert!(declined.is_pair_declined("pop1", "bt"));
        assert!(!declined.is_pair_declined("pop2", "bt"));
        assert!(!declined.is_pair_declined("pop1", "qt"));
        assert_eq!(declined.pair_count(), 1);
    }

    #[test]
    fn clearing_a_sample_set_keeps_the_others() {
        let declined = DeclinedWork::default();
        declined.decline_pair("pop1", "a");
        declined.decline_pair("pop2", "a");

        declined.clear_sample_set("pop1");

        assert!(!declined.is_pair_declined("pop1", "a"));
        assert!(declined.is_pair_declined("pop2", "a"));
    }
}
