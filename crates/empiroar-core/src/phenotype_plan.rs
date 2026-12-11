//! Resolved phenotype identity for one analysis run.
//!
//! A single value object owns which phenotype columns are requested and which
//! IDs survive intersection with the input schema. GWAS and WGR both consume
//! it; neither command owns a second copy of the selection rule.

use std::collections::HashSet;

/// Operator request and schema-resolved phenotype IDs for one run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PhenotypePlan {
    /// Phenotype IDs from the operator filter. `None` means analyze every
    /// column available in the phenotype input.
    requested: Option<Vec<String>>,
    /// IDs that exist in the phenotype schema and will be loaded.
    /// Empty until [`Self::resolve`] runs.
    resolved_ids: Vec<String>,
}

impl PhenotypePlan {
    /// Build an unresolved plan from optional operator filter IDs.
    pub fn from_requested(requested: Option<Vec<String>>) -> Self {
        Self {
            requested,
            resolved_ids: Vec::new(),
        }
    }

    /// Intersect the operator filter with `available_ids`, or select all
    /// available columns when no filter was provided.
    ///
    /// Filter order is preserved. IDs absent from the schema are dropped, and
    /// a repeated id keeps only its first position: a batch plan slices this
    /// list, so a duplicate would be scored once per slice it landed in.
    pub fn resolve(mut self, available_ids: Vec<String>) -> Self {
        self.resolved_ids = match &self.requested {
            Some(filter) if !filter.is_empty() => {
                let available: HashSet<&String> = available_ids.iter().collect();
                let mut seen: HashSet<&String> = HashSet::with_capacity(filter.len());
                filter
                    .iter()
                    .filter(|id| available.contains(id) && seen.insert(id))
                    .cloned()
                    .collect()
            }
            _ => available_ids,
        };
        self
    }

    pub fn requested(&self) -> Option<&[String]> {
        self.requested.as_deref()
    }

    pub fn resolved_ids(&self) -> &[String] {
        &self.resolved_ids
    }

    pub fn is_resolved(&self) -> bool {
        !self.resolved_ids.is_empty() || self.requested.is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::PhenotypePlan;

    fn available() -> Vec<String> {
        vec![
            "pheno_a".to_string(),
            "pheno_b".to_string(),
            "pheno_c".to_string(),
        ]
    }

    #[test]
    fn resolve_without_filter_selects_all_available() {
        let plan = PhenotypePlan::from_requested(None).resolve(available());
        assert_eq!(plan.resolved_ids(), &available());
    }

    #[test]
    fn resolve_with_empty_filter_selects_all_available() {
        let plan = PhenotypePlan::from_requested(Some(vec![])).resolve(available());
        assert_eq!(plan.resolved_ids(), &available());
    }

    #[test]
    fn resolve_with_filter_intersects_available_in_request_order() {
        let plan = PhenotypePlan::from_requested(Some(vec![
            "pheno_a".to_string(),
            "missing".to_string(),
            "pheno_c".to_string(),
        ]))
        .resolve(available());
        assert_eq!(
            plan.resolved_ids(),
            &["pheno_a".to_string(), "pheno_c".to_string()]
        );
    }

    #[test]
    fn resolve_keeps_the_first_occurrence_of_a_repeated_id() {
        let plan = PhenotypePlan::from_requested(Some(vec![
            "pheno_b".to_string(),
            "pheno_a".to_string(),
            "pheno_b".to_string(),
        ]))
        .resolve(available());
        assert_eq!(
            plan.resolved_ids(),
            &["pheno_b".to_string(), "pheno_a".to_string()]
        );
    }

    #[test]
    fn resolve_with_filter_missing_all_yields_empty() {
        let plan = PhenotypePlan::from_requested(Some(vec!["x".to_string(), "y".to_string()]))
            .resolve(available());
        assert!(plan.resolved_ids().is_empty());
    }
}
