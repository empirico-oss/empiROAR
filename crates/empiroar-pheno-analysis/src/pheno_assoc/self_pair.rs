//! Self-pair exclusion: never regress a column on itself.
//!
//! The engine is role-agnostic — `predictor_data_path` and `response_data_path`
//! are symmetric wide-parquet inputs — so an all-by-all run over one phenotype
//! table puts the same column on both axes. Those diagonal pairs are not a
//! weak result to be reported; there is no model at all. Regressing a column on
//! itself gives `r = 1`, a residual variance of zero, and a p-value pinned at
//! the reporting floor, for every column in the intersection.
//!
//! This is distinct from [`super::self_covariate`], which removes a *covariate*
//! that collides with one of the pair's axes and still emits an estimate for a
//! genuinely different (predictor, response) pair. Here the pair itself is
//! degenerate, so the pair is skipped and no row is emitted.
//!
//! Emitting an error row instead was rejected: an `error_kind` row asserts that
//! a fit was attempted and failed on this data, which would invite a consumer to
//! treat the diagonal as a data-quality signal. Nothing was attempted, because
//! nothing could be.
//!
//! Matching is byte equality, the same convention as
//! [`super::self_covariate`]: both axes' ids come from the same parquet schema
//! conventions, so a case-insensitive or fuzzy match would silently drop a
//! genuinely distinct column.

/// Whether a (predictor, response) pair is the same column on both axes, and so
/// has no model to fit.
///
/// Deliberately a bare predicate evaluated per pair rather than a precomputed
/// axis intersection. The comparison is a length check followed by a `memcmp`
/// that fails on the first byte for nearly every pair, and it stands in for a
/// full regression fit; hoisting it would buy nothing measurable and would add a
/// second source of truth about which pairs are diagonal.
#[inline]
pub(crate) fn is_self_pair(predictor_id: &str, response_id: &str) -> bool {
    predictor_id == response_id
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_ids_are_a_self_pair() {
        assert!(is_self_pair("bmi", "bmi"));
    }

    #[test]
    fn distinct_ids_are_not_a_self_pair() {
        assert!(!is_self_pair("bmi", "ldl"));
        assert!(
            !is_self_pair("", "bmi"),
            "an empty id is still a distinct column from a named one"
        );
    }

    /// Matching is exact, so a near-miss must not suppress a genuinely distinct
    /// pair. Dropping a real pair is worse than emitting a diagonal row: the
    /// row count would silently disagree with the requested grid.
    #[test]
    fn matching_is_exact_and_case_sensitive() {
        assert!(!is_self_pair("BMI", "bmi"));
        assert!(!is_self_pair("bmi", "bmi_2"));
        assert!(!is_self_pair("bmi", " bmi"));
        assert!(is_self_pair("BMI", "BMI"));
    }
}
