//! Self-covariate exclusion: never adjust a column for itself.
//!
//! When a pair's predictor or response *is* one of the covariates (matched by
//! column id), that covariate column is exactly the fitted column, so leaving
//! it in the design is a modelling error, not a numeric one:
//!
//! - as a **predictor**, the predictor residualizes to ~0 and the FWL slope is
//!   rejected as a degenerate predictor, so the pair emits a
//!   `constant_predictor` failure row and yields nothing;
//! - as a **response**, the response residualizes to ~0, so `beta = s_xy /
//!   s_xx` is ~0 and the fit *succeeds* with a meaningless near-zero estimate
//!   at `p ~ 1` and a null `r_adjusted`. That silent wrong answer is the more
//!   dangerous case.
//!
//! The covariate preflight (`empiroar_regression::covariate_preflight`) cannot
//! fix either: `[1, age, sex, bmi]` is full rank on its own, so there is no
//! rank deficiency to detect, and the collision is a *name identity* between
//! the design and the fitted column, which the numeric engine deliberately
//! refuses to know about. Hence a separate, name-based, always-on rule here.
//!
//! Resolution happens once per run (`SelfCovariateExclusions::resolve`); the
//! per-pair path only asks "is this covariate index excluded for this pair",
//! which is at most two `usize` comparisons.

use std::collections::{BTreeMap, HashMap};

/// Covariate columns that must never appear in a design because the column
/// itself is being fitted.
///
/// Built once per run from the covariate names, so a run whose axes never
/// collide with a covariate holds an empty map and every lookup short-circuits
/// on `is_empty()`.
#[derive(Debug, Default, Clone)]
pub(crate) struct SelfCovariateExclusions {
    /// Column id -> master covariate-matrix column index. Ids are matched
    /// exactly (byte equality): covariate ids and phenotype column ids come
    /// from the same parquet schema conventions, so a case-insensitive or
    /// fuzzy match would silently drop a genuinely distinct column.
    by_column_id: HashMap<String, usize>,
}

impl SelfCovariateExclusions {
    /// Resolve the name -> column-index map from the run's covariate names.
    ///
    /// Duplicate names keep the *first* occurrence so the mapping is
    /// deterministic; a duplicated covariate column is itself rank deficient
    /// and is the preflight's problem, not this rule's.
    pub(crate) fn resolve(covariate_names: &[String]) -> Self {
        let mut by_column_id = HashMap::with_capacity(covariate_names.len());
        for (index, name) in covariate_names.iter().enumerate() {
            by_column_id.entry(name.clone()).or_insert(index);
        }
        Self { by_column_id }
    }

    /// Whether any covariate could ever collide. `true` is the zero-overhead
    /// path: no per-pair work at all.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.by_column_id.is_empty()
    }

    /// The master covariate index `column_id` occupies, if it is a covariate.
    #[inline]
    fn index_of(&self, column_id: &str) -> Option<usize> {
        self.by_column_id.get(column_id).copied()
    }

    /// Resolve the predictor axis once, so the inner response loop pays only
    /// one name lookup per pair instead of two. The scheduler iterates every
    /// response for a fixed predictor, so the predictor's lookup is loop
    /// invariant.
    #[inline]
    pub(crate) fn for_predictor(&self, predictor_id: &str) -> PredictorSelfExclusion<'_> {
        PredictorSelfExclusion {
            exclusions: self,
            predictor_column: if self.is_empty() {
                None
            } else {
                self.index_of(predictor_id)
            },
        }
    }

    /// The exclusion for one (predictor, response) pair in a single call.
    ///
    /// The fit path uses the hoisted [`Self::for_predictor`] form instead, so
    /// this exists only to let tests state a pair without replicating the
    /// scheduler's two-step resolution.
    #[cfg(test)]
    fn for_pair(&self, predictor_id: &str, response_id: &str) -> PairSelfExclusion {
        self.for_predictor(predictor_id).with_response(response_id)
    }

    /// Reporting map for the run metadata: fitted column id -> the covariate
    /// name excluded whenever that column is fitted on either axis.
    ///
    /// Restricted to columns that are actually *fitted* in this run
    /// (`fitted_column_ids` is the predictor and response id lists), so the map
    /// answers "which of this run's columns lost a covariate" rather than merely
    /// restating the covariate list. Both id lists are resolved before the fit
    /// loop starts, so this costs nothing on the per-pair path.
    ///
    /// The value is the excluded covariate's name, which equals the key by
    /// construction (identity is how the collision is defined). The pair is kept
    /// explicit so the wire shape does not have to be reinterpreted if a future
    /// rule excludes a covariate under a different name (e.g. an alias table).
    ///
    /// `BTreeMap` for deterministic serialization regardless of hash order.
    pub(crate) fn reporting_map<'i, I>(&self, fitted_column_ids: I) -> BTreeMap<String, String>
    where
        I: IntoIterator<Item = &'i str>,
    {
        if self.is_empty() {
            return BTreeMap::new();
        }
        fitted_column_ids
            .into_iter()
            .filter(|id| self.by_column_id.contains_key(*id))
            .map(|id| (id.to_string(), id.to_string()))
            .collect()
    }
}

/// A predictor axis already resolved against the covariate names, ready to be
/// completed with a response id.
///
/// Exists purely to hoist the predictor's name lookup out of the response loop;
/// it borrows the run-level map and copies one `Option<usize>`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PredictorSelfExclusion<'a> {
    exclusions: &'a SelfCovariateExclusions,
    predictor_column: Option<usize>,
}

impl PredictorSelfExclusion<'_> {
    /// Complete the pair by resolving the response axis.
    #[inline]
    pub(crate) fn with_response(self, response_id: &str) -> PairSelfExclusion {
        if self.exclusions.is_empty() {
            return PairSelfExclusion::default();
        }
        PairSelfExclusion {
            predictor_column: self.predictor_column,
            response_column: self.exclusions.index_of(response_id),
        }
    }
}

/// The covariate columns one pair must drop because they are the pair's own
/// predictor and/or response.
///
/// Two `Option<usize>` rather than a `Vec`: a pair has exactly two axes, so the
/// set is bounded at two elements and this makes the per-pair path allocation
/// free. The per-pair path runs `n_predictors * n_responses` times, so any heap
/// traffic here is multiplied by the full product.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PairSelfExclusion {
    predictor_column: Option<usize>,
    response_column: Option<usize>,
}

impl PairSelfExclusion {
    /// Construct directly from master covariate column indices, bypassing name
    /// resolution, so the fit-path tests can state the collision they mean
    /// without building a covariate name list.
    #[cfg(test)]
    pub(crate) fn from_columns(
        predictor_column: Option<usize>,
        response_column: Option<usize>,
    ) -> Self {
        Self {
            predictor_column,
            response_column,
        }
    }

    /// Whether this pair excludes anything at all. Callers use this to keep the
    /// non-colliding pair on the exact code path it takes without this rule
    /// existed.
    #[inline]
    pub(crate) fn is_empty(self) -> bool {
        self.predictor_column.is_none() && self.response_column.is_none()
    }

    /// Whether master covariate column `index` is excluded for this pair.
    #[inline]
    pub(crate) fn excludes(self, index: usize) -> bool {
        self.predictor_column == Some(index) || self.response_column == Some(index)
    }

    /// Whether the predictor axis is itself a covariate.
    #[inline]
    pub(crate) fn predictor_collides(self) -> bool {
        self.predictor_column.is_some()
    }

    /// Whether the response axis is itself a covariate.
    #[inline]
    pub(crate) fn response_collides(self) -> bool {
        self.response_column.is_some()
    }

    /// Excluded master covariate indices, ascending and deduplicated. Used only
    /// by tests to state the resolved exclusion compactly; the fit path asks
    /// [`Self::excludes`] per column instead so it never allocates.
    #[cfg(test)]
    fn excluded_indices(self) -> Vec<usize> {
        let mut indices: Vec<usize> = [self.predictor_column, self.response_column]
            .into_iter()
            .flatten()
            .collect();
        indices.sort_unstable();
        indices.dedup();
        indices
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn no_covariates_resolves_to_the_zero_overhead_empty_map() {
        let exclusions = SelfCovariateExclusions::resolve(&[]);
        assert!(exclusions.is_empty());
        assert!(exclusions.for_pair("bmi", "ldl").is_empty());
    }

    #[test]
    fn a_covariate_on_either_axis_is_resolved_to_its_column_index() {
        let exclusions = SelfCovariateExclusions::resolve(&names(&["age", "sex", "bmi"]));

        let as_predictor = exclusions.for_pair("bmi", "ldl");
        assert_eq!(as_predictor.excluded_indices(), vec![2]);
        assert!(as_predictor.excludes(2));
        assert!(!as_predictor.excludes(0));

        let as_response = exclusions.for_pair("ldl", "bmi");
        assert_eq!(as_response.excluded_indices(), vec![2]);

        // Both axes can collide at once, on two different covariates.
        let both = exclusions.for_pair("age", "bmi");
        assert_eq!(both.excluded_indices(), vec![0, 2]);
    }

    /// A pair whose predictor and response are the *same* covariate excludes
    /// that column once, not twice, so the reported mapping and the design
    /// width agree.
    #[test]
    fn the_same_covariate_on_both_axes_is_excluded_once() {
        let exclusions = SelfCovariateExclusions::resolve(&names(&["age", "bmi"]));
        let both = exclusions.for_pair("bmi", "bmi");
        assert_eq!(both.excluded_indices(), vec![1]);
    }

    #[test]
    fn a_non_colliding_pair_excludes_nothing_even_when_covariates_exist() {
        let exclusions = SelfCovariateExclusions::resolve(&names(&["age", "sex", "bmi"]));
        assert!(!exclusions.is_empty());
        assert!(
            exclusions.for_pair("ldl", "hdl").is_empty(),
            "a pair sharing no name with a covariate must stay on the \
             untouched path"
        );
    }

    /// Matching is exact. A near-miss must not drop a genuinely distinct
    /// column, which would silently change the model for that pair.
    #[test]
    fn matching_is_exact_and_case_sensitive() {
        let exclusions = SelfCovariateExclusions::resolve(&names(&["BMI"]));
        assert!(exclusions.for_pair("bmi", "ldl").is_empty());
        assert!(exclusions.for_pair("BMI_2", "ldl").is_empty());
        assert!(!exclusions.for_pair("BMI", "ldl").is_empty());
    }

    /// A duplicated covariate name resolves to the first column so the mapping
    /// is deterministic regardless of `HashMap` iteration order.
    #[test]
    fn duplicate_covariate_names_resolve_to_the_first_column() {
        let exclusions = SelfCovariateExclusions::resolve(&names(&["age", "bmi", "bmi"]));
        assert_eq!(
            exclusions.for_pair("bmi", "ldl").excluded_indices(),
            vec![1]
        );
    }

    /// The reported map covers only columns this run actually fits, so a
    /// covariate that never appears on either axis is not reported as excluded.
    #[test]
    fn reporting_map_covers_only_fitted_colliding_columns() {
        let exclusions = SelfCovariateExclusions::resolve(&names(&["age", "sex", "bmi"]));

        let fitted = ["bmi", "ldl", "age"];
        let map = exclusions.reporting_map(fitted);
        assert_eq!(
            map,
            BTreeMap::from([
                ("age".to_string(), "age".to_string()),
                ("bmi".to_string(), "bmi".to_string()),
            ]),
            "`sex` is a covariate but is never fitted, so it is not reported; \
             `ldl` is fitted but is not a covariate"
        );

        assert!(
            exclusions.reporting_map(["ldl", "hdl"]).is_empty(),
            "a run whose axes never collide reports nothing"
        );
        assert!(SelfCovariateExclusions::resolve(&[])
            .reporting_map(["ldl"])
            .is_empty());
    }

    /// The hoisted predictor resolution must agree with resolving both axes at
    /// once, or the scheduler's loop-invariant optimization would silently
    /// change which columns are dropped.
    #[test]
    fn hoisting_the_predictor_lookup_matches_resolving_both_axes() {
        let exclusions = SelfCovariateExclusions::resolve(&names(&["age", "sex", "bmi"]));
        let hoisted = exclusions.for_predictor("bmi");
        for response in ["ldl", "age", "bmi"] {
            assert_eq!(
                hoisted.with_response(response),
                exclusions.for_pair("bmi", response),
                "hoisted predictor resolution must match the direct pair \
                 resolution for response {response}"
            );
        }
    }
}
