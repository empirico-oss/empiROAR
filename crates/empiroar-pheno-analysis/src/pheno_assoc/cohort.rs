//! Per-pair complete-case cohort construction.

/// Master sample indices that are non-missing in the predictor, the response,
/// and all covariates simultaneously.
///
/// Owns a `Vec<usize>` so it can be reused across pairs on the hot fit path:
/// [`CompleteCaseCohort::rebuild`] clears and refills the existing allocation
/// rather than allocating a fresh vector per (predictor, response) pair.
#[derive(Debug, Clone, Default)]
pub struct CompleteCaseCohort {
    /// Master indices in ascending order. Private so the reuse invariant
    /// (allocation is owned and only ever cleared/refilled, never replaced) is
    /// enforced by the type rather than by each call site.
    indices: Vec<usize>,
}

impl CompleteCaseCohort {
    /// A cohort backed by an allocation sized for `master_n` samples.
    ///
    /// Preallocating to the master sample count means the first
    /// [`CompleteCaseCohort::rebuild`] on the hot pair-fit path fills without
    /// growing the allocation.
    pub fn with_capacity(master_n: usize) -> Self {
        Self {
            indices: Vec::with_capacity(master_n),
        }
    }

    /// Number of complete-case samples.
    #[inline]
    pub fn n(&self) -> usize {
        self.indices.len()
    }

    /// Iterate the master indices in ascending order.
    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, usize> {
        self.indices.iter()
    }

    /// Build the intersection of `!predictor_missing & !response_missing &
    /// covariate_valid`.
    ///
    /// All three masks are indexed by master sample position and must have the
    /// same length. `covariate_valid[i] == true` means sample `i` has complete
    /// covariate data (precomputed once per sample-set in `pheno_common`).
    ///
    /// Allocates a fresh cohort; on the hot pair-fit path prefer
    /// [`CompleteCaseCohort::rebuild`] against a reused instance. Test-only:
    /// production callers all reuse an instance via `rebuild`.
    #[cfg(test)]
    pub fn build(
        predictor_missing: &[bool],
        response_missing: &[bool],
        covariate_valid: &[bool],
    ) -> Self {
        let mut cohort = Self::default();
        cohort.rebuild(predictor_missing, response_missing, covariate_valid);
        cohort
    }

    /// Clear and refill the cohort against the three master-order masks,
    /// reusing the existing `indices` allocation.
    ///
    /// The capacity from a prior pair is retained (all pairs in a run share the
    /// same master sample count), so a hoisted cohort refills without touching
    /// the allocator after the first pair.
    pub fn rebuild(
        &mut self,
        predictor_missing: &[bool],
        response_missing: &[bool],
        covariate_valid: &[bool],
    ) {
        let n = predictor_missing.len();
        debug_assert_eq!(n, response_missing.len());
        debug_assert_eq!(n, covariate_valid.len());

        self.indices.clear();
        for i in 0..n {
            if !predictor_missing[i] && !response_missing[i] && covariate_valid[i] {
                self.indices.push(i);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intersects_three_masks() {
        let predictor_missing = [false, false, true, false];
        let response_missing = [false, true, false, false];
        let covariate_valid = [true, true, true, false];
        let cohort =
            CompleteCaseCohort::build(&predictor_missing, &response_missing, &covariate_valid);
        assert_eq!(cohort.indices, vec![0]);
        assert_eq!(cohort.n(), 1);
    }

    #[test]
    fn all_missing_yields_empty_cohort() {
        let predictor_missing = [true, true];
        let response_missing = [true, true];
        let covariate_valid = [true, true];
        let cohort =
            CompleteCaseCohort::build(&predictor_missing, &response_missing, &covariate_valid);
        assert!(cohort.indices.is_empty());
    }

    #[test]
    fn rebuild_reuses_allocation_and_refills() {
        let mut cohort = CompleteCaseCohort::default();
        cohort.rebuild(
            &[false, false, false],
            &[false, false, false],
            &[true, true, true],
        );
        assert_eq!(cohort.indices, vec![0, 1, 2]);
        let cap_after_first = cohort.indices.capacity();

        // A second, smaller cohort must not grow the allocation and must fully
        // replace the prior contents (no stale indices leak through).
        cohort.rebuild(
            &[false, true, true],
            &[false, false, false],
            &[true, true, true],
        );
        assert_eq!(cohort.indices, vec![0]);
        assert!(
            cohort.indices.capacity() >= cap_after_first,
            "capacity is retained across rebuilds"
        );
    }

    #[test]
    fn disjoint_missingness_shrinks_cohort() {
        // predictor missing in evens, response missing in odds => no overlap.
        let predictor_missing = [true, false, true, false];
        let response_missing = [false, true, false, true];
        let covariate_valid = [true, true, true, true];
        let cohort =
            CompleteCaseCohort::build(&predictor_missing, &response_missing, &covariate_valid);
        assert!(cohort.indices.is_empty());
    }
}
