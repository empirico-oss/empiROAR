//! Shared validation for labelled correlation matrices.
//!
//! Two matrices in this crate are symmetric with a unit diagonal over a labelled
//! index: the LD matrix `R` over instruments, and the trait-correlation matrix
//! `P` over traits. Their *meanings* differ enough that they are distinct types
//! (only one of them has a strand orientation to flip), but the invariants are
//! identical, so the check lives here once and both call it.
//!
//! The checks matter more than they look. A covariance matrix, an r-squared
//! matrix, and a correlation matrix are all square, symmetric, and full of
//! plausible numbers; passing the wrong one produces a confident wrong estimate
//! rather than a failure. The unit diagonal is what distinguishes them.

use std::collections::HashMap;
use std::sync::Arc;

use ndarray::ArrayView2;

use crate::error::{CausalError, CausalErrorKind};

/// Largest absolute correlation accepted. Slightly above 1 to tolerate
/// accumulated floating-point error from kernels that derive r from integer
/// counts, where a true 1.0 can land a few ULPs high.
const MAX_ABS_R: f64 = 1.0 + 1e-9;

/// Tolerance for the unit diagonal and for symmetry.
const TOLERANCE: f64 = 1e-6;
const SYMMETRY_TOLERANCE: f64 = 1e-9;

/// Validate that `r` is a correlation matrix over `labels`.
///
/// `what` names the matrix in error messages ("LD matrix", "trait correlation
/// matrix") so an operator learns which input was malformed.
pub(crate) fn validate_correlation_matrix(
    labels: &[Arc<str>],
    r: ArrayView2<'_, f64>,
    what: &str,
) -> Result<(), CausalError> {
    let n = labels.len();
    if r.nrows() != n || r.ncols() != n {
        return Err(CausalError::analysis(
            CausalErrorKind::IncompatibleMatrixDimensions,
            format!(
                "{what} is {}x{} but {n} labels were indexed",
                r.nrows(),
                r.ncols()
            ),
        ));
    }

    for i in 0..n {
        let diagonal = r[[i, i]];
        if (diagonal - 1.0).abs() > TOLERANCE {
            return Err(CausalError::analysis(
                CausalErrorKind::SingularMatrix,
                format!(
                    "{what} diagonal at {} is {diagonal}, not 1: a series must correlate \
                     perfectly with itself, so this is probably a covariance or r-squared \
                     matrix rather than a correlation matrix",
                    labels[i]
                ),
            ));
        }
        for j in (i + 1)..n {
            let (upper, lower) = (r[[i, j]], r[[j, i]]);
            if !upper.is_finite() {
                return Err(CausalError::analysis(
                    CausalErrorKind::SingularMatrix,
                    format!(
                        "{what} entry for ({}, {}) is not finite ({upper})",
                        labels[i], labels[j]
                    ),
                ));
            }
            if upper.abs() > MAX_ABS_R {
                return Err(CausalError::analysis(
                    CausalErrorKind::SingularMatrix,
                    format!(
                        "{what} entry for ({}, {}) is {upper}, outside [-1, 1]",
                        labels[i], labels[j]
                    ),
                ));
            }
            if (upper - lower).abs() > SYMMETRY_TOLERANCE {
                return Err(CausalError::analysis(
                    CausalErrorKind::SingularMatrix,
                    format!(
                        "{what} is not symmetric at ({}, {}): {upper} vs {lower}",
                        labels[i], labels[j]
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// A label-to-position index over an ordered label list.
///
/// # Why this is a type and not a local variable
///
/// Resolving a caller's label list against an ordered one happens on the per-pair
/// path twice — [`crate::ld_source::LdMatrix::subset_with_index`] for the LD rows
/// and [`ExposureWorkUnit::project_mask`](crate::fanout::ExposureWorkUnit::project_mask)
/// for the exclusion reasons — against a label list that is **constant for the
/// whole exposure**. Building the map inside each call therefore rebuilds a
/// once-per-exposure fact once per outcome, and
/// [`ExposureWorkUnit::new`](crate::fanout::ExposureWorkUnit::new) had already
/// built the same map for its duplicate check and thrown it away. Three
/// constructions of one map, in the module whose stated purpose is removing
/// per-pair repetition.
///
/// Measured at n = 30 candidates keeping 27 (the single-chromosome scale, where
/// clumped instruments per trait is tens rather than hundreds), release build:
/// resolving with a cached index is **434 ns against 957 ns** for
/// build-then-resolve — 2.2x, and comparable to the 520 ns submatrix gather it
/// precedes. At n = 500 it is 7.2 µs against 14.9 µs. Worth being clear about the
/// scale: this is sub-microsecond work against a per-pair outcome load measured in
/// milliseconds, so the reason to do it is that the map was being built three
/// times where once would do, not that it moves a run's wall clock.
///
/// Keys are `Arc<str>` rather than `&str` because an index stored *beside* the
/// labels it describes cannot borrow from them, and an `Arc` clone is a refcount
/// bump rather than a string copy.
///
/// "Label" rather than "instrument" deliberately: the two `subset` callers index
/// different things — variants for [`crate::ld_source::LdMatrix`], traits for
/// [`crate::network::TraitCorrelation`].
#[derive(Debug, Clone)]
pub(crate) struct LabelIndex {
    positions: HashMap<Arc<str>, usize>,
    len: usize,
}

/// A label occupying two positions in a list that has to resolve each label to
/// one.
///
/// Returned as data rather than a formatted [`CausalError`] so the caller words
/// the message: the *consequence* of a duplicate differs by caller (an LD row and
/// an exclusion reason silently resolving to the wrong variant, for a candidate
/// set), and that consequence is what makes the error actionable.
#[derive(Debug, Clone)]
pub(crate) struct DuplicateLabel {
    pub(crate) label: Arc<str>,
    pub(crate) first: usize,
    pub(crate) second: usize,
}

impl LabelIndex {
    /// Index `labels` by position.
    ///
    /// A duplicated label resolves to its **first** position, matching the
    /// `position` scan this replaced. Nothing here validates uniqueness, so the
    /// tie-break is observable: `entry().or_insert()` keeps the first occurrence
    /// where a plain `collect()` into a map would keep the last. Use
    /// [`LabelIndex::unique`] where a duplicate is a defect rather than a
    /// tie-break.
    pub(crate) fn new(labels: &[Arc<str>]) -> Self {
        let mut positions: HashMap<Arc<str>, usize> = HashMap::with_capacity(labels.len());
        for (index, label) in labels.iter().enumerate() {
            positions.entry(label.clone()).or_insert(index);
        }
        LabelIndex {
            positions,
            len: labels.len(),
        }
    }

    /// [`LabelIndex::new`], rejecting a duplicated label instead of resolving it
    /// to its first position.
    ///
    /// The duplicate is found from the map rather than by a second scan: a
    /// repeated label is exactly the case where an `entry` is already occupied.
    pub(crate) fn unique(labels: &[Arc<str>]) -> Result<Self, DuplicateLabel> {
        let mut positions: HashMap<Arc<str>, usize> = HashMap::with_capacity(labels.len());
        for (index, label) in labels.iter().enumerate() {
            if let Some(&first) = positions.get(label) {
                return Err(DuplicateLabel {
                    label: label.clone(),
                    first,
                    second: index,
                });
            }
            positions.insert(label.clone(), index);
        }
        Ok(LabelIndex {
            positions,
            len: labels.len(),
        })
    }

    /// How many positions the index covers, so a caller can check it against the
    /// thing it is about to index into.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Resolve `wanted` to positions, erroring on anything absent.
    ///
    /// Erroring rather than skipping is the point: a quietly smaller matrix
    /// misaligns every downstream index, which is worse than a failed run.
    /// `what` names the indexed thing in the message.
    pub(crate) fn resolve(
        &self,
        wanted: &[Arc<str>],
        what: &str,
    ) -> Result<Vec<usize>, CausalError> {
        let mut indices = Vec::with_capacity(wanted.len());
        for label in wanted {
            match self.positions.get(label) {
                Some(&index) => indices.push(index),
                None => {
                    return Err(CausalError::analysis(
                        CausalErrorKind::IncompatibleMatrixDimensions,
                        format!("{label} is not in the {what}"),
                    ))
                }
            }
        }
        Ok(indices)
    }
}

/// Resolve `wanted` to positions in `labels`, erroring on anything absent.
///
/// The one-shot form, for callers with no index to reuse — a `subset` reached
/// directly rather than through an [`ExposureWorkUnit`](crate::fanout::ExposureWorkUnit).
/// It builds the index and drops it, so a caller on the per-pair path should hold
/// a [`LabelIndex`] instead.
pub(crate) fn resolve_indices(
    labels: &[Arc<str>],
    wanted: &[Arc<str>],
    what: &str,
) -> Result<Vec<usize>, CausalError> {
    LabelIndex::new(labels).resolve(wanted, what)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array2};

    fn labels(names: &[&str]) -> Vec<Arc<str>> {
        names.iter().map(|n| Arc::from(*n)).collect()
    }

    #[test]
    fn a_valid_correlation_matrix_passes() {
        let r = array![[1.0, 0.4], [0.4, 1.0]];
        validate_correlation_matrix(&labels(&["a", "b"]), r.view(), "test matrix")
            .expect("valid matrix");
    }

    #[test]
    fn the_identity_passes_at_any_size() {
        let r = Array2::<f64>::eye(5);
        validate_correlation_matrix(&labels(&["a", "b", "c", "d", "e"]), r.view(), "test matrix")
            .expect("identity is a valid correlation matrix");
    }

    #[test]
    fn mismatched_dimensions_are_rejected() {
        let r = Array2::<f64>::eye(2);
        let err = validate_correlation_matrix(&labels(&["a", "b", "c"]), r.view(), "test matrix")
            .expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
    }

    /// The message must point at the likely cause, because a covariance matrix
    /// passes every other check.
    #[test]
    fn a_non_unit_diagonal_is_rejected_and_suggests_the_cause() {
        let r = array![[1.0, 0.4], [0.4, 2.5]];
        let err = validate_correlation_matrix(&labels(&["a", "b"]), r.view(), "test matrix")
            .expect_err("must reject");
        assert_eq!(err.kind(), Some(CausalErrorKind::SingularMatrix));
        assert!(err.to_string().contains("covariance"), "{err}");
        assert!(err.to_string().contains('b'), "{err}");
    }

    #[test]
    fn asymmetry_is_rejected() {
        let r = array![[1.0, 0.4], [0.9, 1.0]];
        let err = validate_correlation_matrix(&labels(&["a", "b"]), r.view(), "test matrix")
            .expect_err("must reject");
        assert!(err.to_string().contains("not symmetric"), "{err}");
    }

    #[test]
    fn out_of_range_and_non_finite_entries_are_rejected() {
        let out_of_range = array![[1.0, 1.4], [1.4, 1.0]];
        let err =
            validate_correlation_matrix(&labels(&["a", "b"]), out_of_range.view(), "test matrix")
                .expect_err("must reject");
        assert!(err.to_string().contains("outside [-1, 1]"), "{err}");

        let not_finite = array![[1.0, f64::NAN], [f64::NAN, 1.0]];
        let err =
            validate_correlation_matrix(&labels(&["a", "b"]), not_finite.view(), "test matrix")
                .expect_err("must reject");
        assert!(err.to_string().contains("not finite"), "{err}");
    }

    /// A kernel deriving r from integer counts can overshoot 1.0 by a few ULPs
    /// at perfect correlation; that is not a malformed matrix.
    #[test]
    fn a_few_ulps_above_one_is_tolerated() {
        let nudged = 1.0 + 1e-12;
        let r = array![[1.0, nudged], [nudged, 1.0]];
        validate_correlation_matrix(&labels(&["a", "b"]), r.view(), "test matrix")
            .expect("floating-point slack must be tolerated");
    }

    #[test]
    fn resolving_indices_follows_the_requested_order() {
        let indices = resolve_indices(&labels(&["a", "b", "c"]), &labels(&["c", "a"]), "matrix")
            .expect("all present");
        assert_eq!(indices, vec![2, 0]);
    }

    /// A duplicated label resolves to its *first* position. Nothing in this
    /// crate validates that an index is unique, so the tie-break is observable
    /// behaviour rather than a don't-care: resolving to the last occurrence
    /// instead would silently change which row of `R` a caller's effect vector
    /// lines up against. Pinned because the obvious hashed rewrite
    /// (`labels.iter().enumerate().collect()`) keeps the *last* occurrence.
    #[test]
    fn resolving_a_duplicated_label_takes_its_first_position() {
        let indices = resolve_indices(&labels(&["a", "b", "a"]), &labels(&["a"]), "matrix")
            .expect("present twice");
        assert_eq!(indices, vec![0]);
    }

    /// Resolution is order-preserving and complete at a size where a per-label
    /// `position` scan would be O(|labels| x |wanted|). Semantics only —
    /// see the note on the hashed index in `resolve_indices`.
    #[test]
    fn resolving_a_large_index_preserves_the_requested_order() {
        let names: Vec<String> = (0..400).map(|i| format!("trait{i}")).collect();
        let all: Vec<Arc<str>> = names.iter().map(|n| Arc::from(n.as_str())).collect();
        let wanted: Vec<Arc<str>> = all.iter().rev().cloned().collect();

        let indices = resolve_indices(&all, &wanted, "matrix").expect("all present");
        assert_eq!(indices, (0..400).rev().collect::<Vec<_>>());
    }

    /// A cached index must answer exactly what the one-shot function answers —
    /// otherwise hoisting it out of the per-pair loop would change results as well
    /// as cost, which is the one thing a performance change must not do.
    #[test]
    fn a_cached_index_resolves_identically_to_the_one_shot_function() {
        let all = labels(&["a", "b", "c", "d"]);
        let index = LabelIndex::new(&all);
        for wanted in [
            labels(&["a"]),
            labels(&["d", "a"]),
            labels(&["c", "b", "a", "d"]),
        ] {
            assert_eq!(
                index.resolve(&wanted, "matrix").expect("all present"),
                resolve_indices(&all, &wanted, "matrix").expect("all present")
            );
        }
        // Including the failure: same kind, same message.
        let absent = labels(&["zz"]);
        let cached = index.resolve(&absent, "matrix").expect_err("absent");
        let one_shot = resolve_indices(&all, &absent, "matrix").expect_err("absent");
        assert_eq!(cached.kind(), one_shot.kind());
        assert_eq!(cached.to_string(), one_shot.to_string());
    }

    #[test]
    fn an_index_reports_the_positions_it_covers() {
        assert_eq!(LabelIndex::new(&labels(&["a", "b", "c"])).len(), 3);
        // A duplicate still occupies a position, so the width is the list's width
        // rather than the count of distinct labels — which is what makes `len` a
        // safe thing to check a matrix's dimension against.
        assert_eq!(LabelIndex::new(&labels(&["a", "a"])).len(), 2);
    }

    /// The uniqueness-checking constructor names the label and *both* positions.
    /// The second position is what makes the message actionable: a repeated id is
    /// usually two rows that should have been one, and knowing where the second
    /// one is beats knowing that one exists.
    #[test]
    fn the_unique_constructor_reports_a_duplicate_with_both_positions() {
        let duplicate = LabelIndex::unique(&labels(&["a", "b", "a", "c"])).expect_err("repeated");
        assert_eq!(&*duplicate.label, "a");
        assert_eq!(duplicate.first, 0);
        assert_eq!(duplicate.second, 2);

        LabelIndex::unique(&labels(&["a", "b", "c"])).expect("distinct labels are accepted");
    }

    /// The two constructors differ only on duplicates: on a distinct list they
    /// must resolve identically, so which one a caller picks is a statement about
    /// whether a duplicate is a defect, not about behaviour.
    #[test]
    fn the_two_constructors_agree_on_a_distinct_list() {
        let all = labels(&["a", "b", "c"]);
        let wanted = labels(&["c", "a"]);
        assert_eq!(
            LabelIndex::new(&all)
                .resolve(&wanted, "matrix")
                .expect("present"),
            LabelIndex::unique(&all)
                .expect("distinct")
                .resolve(&wanted, "matrix")
                .expect("present")
        );
    }

    #[test]
    fn resolving_an_absent_label_is_rejected_by_name() {
        let err = resolve_indices(&labels(&["a"]), &labels(&["a", "zz"]), "LD matrix")
            .expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
        assert!(err.to_string().contains("zz"), "{err}");
        assert!(err.to_string().contains("LD matrix"), "{err}");
    }
}
