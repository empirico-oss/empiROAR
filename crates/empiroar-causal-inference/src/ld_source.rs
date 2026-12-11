//! The LD seam: a signed correlation matrix over an instrument set.
//!
//! # Signed r, not r squared
//!
//! Every LD surface empiroar exposes today reports r² (and optionally D'),
//! because pruning and clumping only care about magnitude. Correlated-instrument
//! MR needs the **sign**: the generalized inverse-variance weighting is
//! `(B' R^-1 B)`-shaped, and `R` with the signs discarded is a different matrix
//! that produces a different estimate.
//!
//! # Orientation
//!
//! Genotype-derived correlations are signed relative to the **alt** allele,
//! because that is the dosage the genotype model counts. Harmonization can point
//! a row's effect at the ref allele instead, and when it does, that variant's row
//! and column in `R` must be negated to match — see [`LdMatrix::flip_signs`].
//! Getting this wrong does not produce an error; it produces a plausible,
//! wrong causal estimate. It is the single most dangerous sign convention in
//! the crate, which is why the flip is a named operation on the matrix rather
//! than something each caller does with indices.

use std::sync::Arc;

use ndarray::{Array2, ArrayView2};

use crate::correlation::{resolve_indices, validate_correlation_matrix, LabelIndex};
use crate::error::{CausalError, CausalErrorKind};

/// Names this matrix in validation failures.
const WHAT: &str = "LD matrix";

/// A symmetric matrix of signed correlations over an ordered variant set.
///
/// Row/column order is the order of [`LdMatrix::variants`], which is the
/// instrument order the caller asked for — so an estimator can use the same
/// index for its effect-size vectors and this matrix without a lookup.
#[derive(Debug, Clone, PartialEq)]
pub struct LdMatrix {
    variants: Vec<Arc<str>>,
    r: Array2<f64>,
    /// Whether every off-diagonal entry is zero — see [`LdMatrix::is_identity`]
    /// for why this is carried rather than rescanned, and how each operation
    /// preserves it.
    ///
    /// Derived from `r`, so the derived `PartialEq` still compares only what the
    /// matrix means: two matrices with equal entries have equal flags.
    off_diagonal_all_zero: bool,
}

/// True when every off-diagonal entry is zero.
///
/// Reads the upper triangle only: every caller has already established symmetry
/// through [`validate_correlation_matrix`], or is a gather from a matrix that had.
fn off_diagonal_all_zero(r: &Array2<f64>) -> bool {
    let n = r.nrows();
    (0..n).all(|i| ((i + 1)..n).all(|j| r[[i, j]] == 0.0))
}

impl LdMatrix {
    /// Build from an ordered variant list and a square symmetric matrix.
    ///
    /// Validates rather than trusting: dimensions must agree, entries must be
    /// finite and within ±1, the matrix must be symmetric, and the diagonal must
    /// be 1. A silently malformed `R` is the kind of input that yields a
    /// confident wrong answer instead of a failure.
    pub fn new(variants: Vec<Arc<str>>, r: Array2<f64>) -> Result<Self, CausalError> {
        validate_correlation_matrix(&variants, r.view(), WHAT)?;
        let off_diagonal_all_zero = off_diagonal_all_zero(&r);
        Ok(LdMatrix {
            variants,
            r,
            off_diagonal_all_zero,
        })
    }

    /// The identity matrix over `variants`: instruments assumed independent.
    ///
    /// This is the assumption standard IVW, median, and mode already make after
    /// LD clumping, so it is a legitimate configuration rather than a stub. It
    /// is also the honest default when no genotypes or LD report are available.
    pub fn identity(variants: Vec<Arc<str>>) -> Self {
        let n = variants.len();
        LdMatrix {
            r: Array2::eye(n),
            variants,
            // Known without looking, which is the one construction path that gets
            // the flag for free.
            off_diagonal_all_zero: true,
        }
    }

    pub fn n(&self) -> usize {
        self.variants.len()
    }

    pub fn is_empty(&self) -> bool {
        self.variants.is_empty()
    }

    pub fn variants(&self) -> &[Arc<str>] {
        &self.variants
    }

    /// Borrowed view for the linear algebra, so estimators never clone the
    /// matrix to read it.
    pub fn view(&self) -> ArrayView2<'_, f64> {
        self.r.view()
    }

    /// Position of `variant_id` in the matrix index, by linear scan.
    ///
    /// **O(n). Not for per-variant loops.** Deliberately left as a scan rather
    /// than given a cached id→index map *on the matrix*: an `LdMatrix` is cloned by
    /// [`LdMatrix::flip_signs`] and rebuilt by [`LdMatrix::subset`] on every pair
    /// of an all-pairs run, so a map living here would be rebuilt with them.
    ///
    /// The cache belongs one level up instead, on the thing whose variant list is
    /// *constant* across a pair loop —
    /// [`ExposureWorkUnit`](crate::fanout::ExposureWorkUnit) holds one
    /// `LabelIndex` over its candidates and hands it to
    /// `subset_with_index`. So the per-pair path does no repeated
    /// scanning and this method stays what it is: the convenience for a one-off
    /// lookup, whose only callers today are tests.
    pub fn index_of(&self, variant_id: &str) -> Option<usize> {
        self.variants.iter().position(|v| &**v == variant_id)
    }

    /// Signed correlation between two positions.
    pub fn r(&self, i: usize, j: usize) -> f64 {
        self.r[[i, j]]
    }

    /// True when every off-diagonal entry is zero, i.e. the instruments are
    /// being treated as independent. Estimators use this to take the cheaper
    /// uncorrelated path rather than inverting an identity matrix.
    ///
    /// # Why this is O(1)
    ///
    /// Scanning the upper triangle on every call would put an O(M²) scan on a method
    /// whose entire purpose is *avoiding* O(M³) work — a caller checking it per fit
    /// would pay for the check per fit. The answer is settled once, when the matrix
    /// is built, because every operation that produces an
    /// `LdMatrix` can establish it without a pass of its own:
    ///
    /// - [`LdMatrix::identity`] knows it without looking.
    /// - [`LdMatrix::new`] scans once, at a construction that already validates
    ///   every entry.
    /// - [`LdMatrix::flip_signs`] **inherits** it: negation cannot create or
    ///   destroy a zero. (`-0.0 == 0.0` in IEEE 754, so the inherited verdict is
    ///   the one a rescan would give — pinned by a test, because it is the kind of
    ///   detail that looks like a bug to a reader who does not know it.)
    /// - The two `subset` entry points inherit `true` from an all-zero parent —
    ///   every call currently, since [`IdentityLdSource`] is the only source that
    ///   exists — and otherwise scan the submatrix they just gathered, which
    ///   measured at +3%. See `LdMatrix::gather` for why *that* and not the
    ///   apparently cheaper in-loop accumulation.
    ///
    /// So the flag is derived at every construction rather than mutated, which is
    /// what keeps it from going stale, and no path pays a pass it was not already
    /// making.
    pub fn is_identity(&self) -> bool {
        self.off_diagonal_all_zero
    }

    /// Negate the rows and columns of variants whose effect allele was flipped
    /// during harmonization.
    ///
    /// `flip[i] == true` means variant `i`'s harmonized effect allele is not the
    /// allele the correlation was computed against, so every correlation
    /// involving it changes sign: `r_ij -> s_i * s_j * r_ij`. The diagonal is
    /// unaffected because `s_i * s_i == 1`, which is the arithmetic reason this
    /// is safe to apply more than once as long as the flip vector is the total
    /// correction rather than an increment.
    ///
    /// # How the sign change is applied
    ///
    /// `s_i * s_j` is a rank-one scaling, so negating **row `i` and column `i` for
    /// each flipped variant** produces it exactly: entry `(a, b)` is negated once
    /// per flipped endpoint, which is `(-1)^([a flipped] + [b flipped])`. A
    /// diagonal entry is negated twice and returns to 1. Order does not matter,
    /// which is why this needs no scratch copy of the original.
    ///
    /// That replaced a full `n x n` sweep that tested `flip[i] != flip[j]` at every
    /// entry — work proportional to the whole matrix regardless of how few variants
    /// flipped, which is the common case. Measured at n = 30, release build,
    /// against the branching sweep: **82 ns vs 675 ns with one variant flipped**
    /// (8.2x) and 250 ns vs 635 ns with half flipped (2.5x); at n = 500, 124 µs vs
    /// 280 µs. The two implementations agree entry-for-entry on a
    /// mixed flip vector.
    ///
    /// The fix is sometimes described as negating "two contiguous blocks". That is
    /// wrong in general: flipped variants are wherever
    /// harmonization found them, not a block — the *operation* is per-flipped-index
    /// row and column scaling, and it happens to be contiguous only if the flips
    /// are.
    pub fn flip_signs(&self, flip: &[bool]) -> Result<LdMatrix, CausalError> {
        if flip.len() != self.n() {
            return Err(CausalError::analysis(
                CausalErrorKind::IncompatibleMatrixDimensions,
                format!(
                    "flip vector has {} entries for {} variants",
                    flip.len(),
                    self.n()
                ),
            ));
        }
        let mut flipped = self.r.clone();
        for index in flip
            .iter()
            .enumerate()
            .filter_map(|(index, &needs_flip)| needs_flip.then_some(index))
        {
            flipped.row_mut(index).mapv_inplace(|r| -r);
            flipped.column_mut(index).mapv_inplace(|r| -r);
        }
        Ok(LdMatrix {
            variants: self.variants.clone(),
            r: flipped,
            // Inherited, not rescanned: negation cannot create or destroy a zero.
            off_diagonal_all_zero: self.off_diagonal_all_zero,
        })
    }

    /// The submatrix over `wanted`, in `wanted`'s order.
    ///
    /// Instrument selection drops variants after the matrix was built, and the
    /// surviving set must keep matrix and effect vectors aligned. Errors if any
    /// requested variant is absent rather than silently returning a smaller
    /// matrix, because a quietly shrunken `R` misaligns every downstream index.
    ///
    /// Builds an index over [`LdMatrix::variants`] and drops it. A caller on the
    /// per-pair path holds one instead — see `LdMatrix::subset_with_index`.
    pub fn subset(&self, wanted: &[Arc<str>]) -> Result<LdMatrix, CausalError> {
        let indices = resolve_indices(&self.variants, wanted, WHAT)?;
        Ok(self.gather(indices, wanted))
    }

    /// [`LdMatrix::subset`] against an index the caller already holds over this
    /// matrix's variants.
    ///
    /// # The obligation, and why this is crate-private
    ///
    /// `index` must be an index over **exactly this matrix's variant list**. An
    /// index over some other list of the same width resolves to positions that
    /// are meaningful in that list and wrong in this one, which is the
    /// plausible-wrong-answer failure this module's header is about: the returned
    /// matrix would be well-formed, correctly sized, and describe the wrong pairs
    /// of variants.
    ///
    /// The width is checked here, which catches the gross case. What cannot be
    /// checked from an index alone is *which* labels it covers, so the exact
    /// agreement is established by the one caller instead:
    /// [`ExposureWorkUnit::new`](crate::fanout::ExposureWorkUnit::new) validates
    /// that its LD matrix is indexed by its candidate ids in their order, and
    /// builds the index from those same ids. That is why this method is
    /// `pub(crate)` rather than public — the invariant is enforced by a
    /// construction no external caller goes through, so no external caller is
    /// given the opportunity.
    pub(crate) fn subset_with_index(
        &self,
        index: &LabelIndex,
        wanted: &[Arc<str>],
    ) -> Result<LdMatrix, CausalError> {
        if index.len() != self.n() {
            return Err(CausalError::analysis(
                CausalErrorKind::IncompatibleMatrixDimensions,
                format!(
                    "the supplied index covers {} labels but the {WHAT} covers {} variants, so \
                     its positions cannot describe this matrix",
                    index.len(),
                    self.n()
                ),
            ));
        }
        let indices = index.resolve(wanted, WHAT)?;
        Ok(self.gather(indices, wanted))
    }

    /// The gather shared by both subset entry points.
    ///
    /// # Why the scalar double-index loop, and not `select` on both axes
    ///
    /// The obvious ndarray formulation is
    /// `self.r.select(Axis(0), &indices).select(Axis(1), &indices)`, which appears to
    /// vectorize where a scalar loop pays double bounds checks. **Measured, it is slower**, because
    /// it allocates an `m x n` intermediate and traverses the data twice. Release
    /// build, keeping 90% of the index:
    ///
    /// ```text
    ///   n = 30    scalar 520 ns    select+select 1562 ns   row-wise  535 ns
    ///   n = 100   scalar 6.6 µs    select+select  11.4 µs  row-wise  6.9 µs
    ///   n = 500   scalar 171 µs    select+select   234 µs  row-wise  174 µs
    /// ```
    ///
    /// So the loop stays, and the numbers stay with it: without them the "obvious"
    /// optimization is a 3x regression at the scale that matters. Row-at-a-time
    /// gathering through `.row(i)` measured within noise of the double index, i.e.
    /// the bounds checks are not costing anything.
    ///
    /// `data.rs`'s `retain` does use `select`, and that is not a contradiction:
    /// selecting along one axis of a `J x P` array copies contiguous rows, which is
    /// a different operation from gathering a scattered square submatrix.
    ///
    /// # Why the independence flag is settled by a second pass
    ///
    /// A submatrix of a correlated matrix can be uncorrelated, so
    /// [`LdMatrix::is_identity`]'s flag cannot simply be inherited here. The
    /// apparently cheaper option is to accumulate it *inside* the copy loop, where
    /// every entry is already in a register. Measured, that is the expensive one:
    /// the accumulator is a loop-carried dependency and costs the copy its
    /// vectorization.
    ///
    /// ```text
    ///                                  n = 30      n = 500
    ///   gather alone                   509 ns      170 µs
    ///   gather, flag tracked in loop   870 ns      267 µs   (+71%, +57%)
    ///   gather, then scan the result   524 ns      169 µs   (+3%, +0%)
    /// ```
    ///
    /// So the scan runs afterwards, over the fresh contiguous submatrix, and is
    /// skipped altogether when the parent was already all-zero — which is every
    /// call currently, since [`IdentityLdSource`] is the only source that exists.
    fn gather(&self, indices: Vec<usize>, wanted: &[Arc<str>]) -> LdMatrix {
        let mut sub = Array2::zeros((indices.len(), indices.len()));
        for (row, &i) in indices.iter().enumerate() {
            for (col, &j) in indices.iter().enumerate() {
                sub[[row, col]] = self.r[[i, j]];
            }
        }
        LdMatrix {
            // `||` short-circuits, so an all-zero parent pays nothing.
            off_diagonal_all_zero: self.off_diagonal_all_zero || off_diagonal_all_zero(&sub),
            variants: wanted.to_vec(),
            r: sub,
        }
    }
}

/// Something that can supply signed LD over an arbitrary variant set.
///
/// Implementors planned: a genotype-backed builder over `empiroar-ld`'s decode
/// and pair kernels, a reader over an existing `ld` report parquet (which needs
/// `extended_metrics` for `r_signed`), and [`IdentityLdSource`].
pub trait LdMatrixSource: Send + Sync {
    /// Signed correlations over `variants`, in that order.
    ///
    /// Implementors must return a matrix indexed exactly by `variants`: same
    /// length, same order. A variant the source knows nothing about correlates
    /// only with itself, which is the honest reading of "absent from the LD
    /// report" for a windowed, thresholded source.
    fn signed_r(&self, variants: &[Arc<str>]) -> Result<LdMatrix, CausalError>;
}

/// Treats every instrument as independent.
///
/// The correct source when instruments have already been LD-clumped to
/// near-independence, which is what the standard estimators assume anyway.
#[derive(Debug, Clone, Copy, Default)]
pub struct IdentityLdSource;

impl LdMatrixSource for IdentityLdSource {
    fn signed_r(&self, variants: &[Arc<str>]) -> Result<LdMatrix, CausalError> {
        Ok(LdMatrix::identity(variants.to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    fn ids(names: &[&str]) -> Vec<Arc<str>> {
        names.iter().map(|n| Arc::from(*n)).collect()
    }

    fn two_variant_matrix(r12: f64) -> LdMatrix {
        LdMatrix::new(
            ids(&["1:100:A:G", "1:200:C:T"]),
            array![[1.0, r12], [r12, 1.0]],
        )
        .expect("valid matrix")
    }

    #[test]
    fn identity_has_unit_diagonal_and_zero_elsewhere() {
        let matrix = LdMatrix::identity(ids(&["a", "b", "c"]));
        assert_eq!(matrix.n(), 3);
        assert!(matrix.is_identity());
        assert_abs_diff_eq!(matrix.r(0, 0), 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(matrix.r(0, 1), 0.0, epsilon = 1e-12);
    }

    #[test]
    fn a_matrix_whose_dimensions_disagree_with_its_index_is_rejected() {
        let err = LdMatrix::new(ids(&["a", "b", "c"]), Array2::eye(2)).expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
    }

    /// A diagonal that is not 1 means the input is not a correlation matrix,
    /// most likely a covariance or an r² matrix passed by mistake.
    #[test]
    fn a_non_unit_diagonal_is_rejected() {
        let err = LdMatrix::new(ids(&["a", "b"]), array![[1.0, 0.2], [0.2, 0.5]])
            .expect_err("must reject");
        assert_eq!(err.kind(), Some(CausalErrorKind::SingularMatrix));
        assert!(err.to_string().contains("not 1"), "{err}");
    }

    #[test]
    fn an_asymmetric_matrix_is_rejected() {
        let err = LdMatrix::new(ids(&["a", "b"]), array![[1.0, 0.2], [0.9, 1.0]])
            .expect_err("must reject");
        assert!(err.to_string().contains("not symmetric"), "{err}");
    }

    #[test]
    fn correlations_outside_the_unit_interval_are_rejected() {
        let err = LdMatrix::new(ids(&["a", "b"]), array![[1.0, 1.5], [1.5, 1.0]])
            .expect_err("must reject");
        assert!(err.to_string().contains("outside [-1, 1]"), "{err}");
    }

    #[test]
    fn a_non_finite_correlation_is_rejected() {
        let err = LdMatrix::new(ids(&["a", "b"]), array![[1.0, f64::NAN], [f64::NAN, 1.0]])
            .expect_err("must reject");
        assert!(err.to_string().contains("not finite"), "{err}");
    }

    /// Kernels compute r from integer counts, so an exact 1.0 can land a few
    /// ULPs high. That must not be treated as a malformed matrix.
    #[test]
    fn floating_point_slack_at_perfect_correlation_is_tolerated() {
        let nudged = 1.0 + 1e-12;
        LdMatrix::new(ids(&["a", "b"]), array![[1.0, nudged], [nudged, 1.0]])
            .expect("a few ULPs above 1 must be accepted");
    }

    /// Flipping one variant negates every correlation involving it and leaves
    /// the diagonal alone.
    #[test]
    fn flipping_one_variant_negates_its_row_and_column() {
        let flipped = two_variant_matrix(0.6)
            .flip_signs(&[true, false])
            .expect("valid flip");
        assert_abs_diff_eq!(flipped.r(0, 1), -0.6, epsilon = 1e-12);
        assert_abs_diff_eq!(flipped.r(1, 0), -0.6, epsilon = 1e-12);
        assert_abs_diff_eq!(flipped.r(0, 0), 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(flipped.r(1, 1), 1.0, epsilon = 1e-12);
    }

    /// Flipping *both* variants leaves the correlation unchanged: the two sign
    /// changes cancel. Getting this wrong would corrupt every pair where both
    /// sides were swapped, which is common when one cohort used ref-major ids.
    #[test]
    fn flipping_both_variants_leaves_the_correlation_unchanged() {
        let original = two_variant_matrix(0.6);
        let flipped = original.flip_signs(&[true, true]).expect("valid flip");
        assert_abs_diff_eq!(flipped.r(0, 1), 0.6, epsilon = 1e-12);
        assert_eq!(flipped, original);
    }

    #[test]
    fn flipping_nothing_is_the_identity_operation() {
        let original = two_variant_matrix(-0.35);
        assert_eq!(
            original.flip_signs(&[false, false]).expect("valid flip"),
            original
        );
    }

    /// The flip vector is the total correction, so applying the same one twice
    /// must return to the original rather than compound.
    #[test]
    fn flipping_twice_restores_the_original() {
        let original = two_variant_matrix(0.6);
        let twice = original
            .flip_signs(&[true, false])
            .and_then(|m| m.flip_signs(&[true, false]))
            .expect("valid flips");
        assert_eq!(twice, original);
    }

    #[test]
    fn a_flip_vector_of_the_wrong_length_is_rejected() {
        let err = two_variant_matrix(0.6)
            .flip_signs(&[true])
            .expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
    }

    #[test]
    fn subsetting_reorders_to_the_requested_order() {
        let matrix = LdMatrix::new(
            ids(&["a", "b", "c"]),
            array![[1.0, 0.5, 0.1], [0.5, 1.0, 0.2], [0.1, 0.2, 1.0]],
        )
        .expect("valid matrix");

        let sub = matrix.subset(&ids(&["c", "a"])).expect("valid subset");
        assert_eq!(sub.variants(), ids(&["c", "a"]).as_slice());
        assert_abs_diff_eq!(sub.r(0, 1), 0.1, epsilon = 1e-12);
        assert_abs_diff_eq!(sub.r(1, 0), 0.1, epsilon = 1e-12);
    }

    /// A quietly shrunken matrix would misalign every downstream index, so an
    /// absent variant must fail rather than be skipped.
    #[test]
    fn subsetting_an_absent_variant_is_rejected() {
        let err = two_variant_matrix(0.6)
            .subset(&ids(&["1:100:A:G", "9:999:A:G"]))
            .expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
        assert!(err.to_string().contains("9:999:A:G"), "{err}");
    }

    /// Flipping *three* variants of which two are flipped, checked entry by entry.
    ///
    /// The case the row/column implementation has to get right and a one-sided
    /// version does not: entry (0,2) has both endpoints flipped, so its two
    /// negations must cancel, while (0,1) and (1,2) have one each and must not.
    /// Negating only rows, or only columns, passes neither.
    #[test]
    fn flipping_two_of_three_variants_cancels_only_where_both_endpoints_moved() {
        let matrix = LdMatrix::new(
            ids(&["a", "b", "c"]),
            array![[1.0, 0.5, 0.1], [0.5, 1.0, 0.2], [0.1, 0.2, 1.0]],
        )
        .expect("valid matrix");

        let flipped = matrix.flip_signs(&[true, false, true]).expect("valid flip");

        assert_abs_diff_eq!(flipped.r(0, 1), -0.5, epsilon = 1e-12);
        assert_abs_diff_eq!(flipped.r(1, 2), -0.2, epsilon = 1e-12);
        // Both endpoints moved, so the two sign changes cancel.
        assert_abs_diff_eq!(flipped.r(0, 2), 0.1, epsilon = 1e-12);
        for i in 0..3 {
            assert_abs_diff_eq!(flipped.r(i, i), 1.0, epsilon = 1e-12);
            for j in 0..3 {
                assert_abs_diff_eq!(flipped.r(i, j), flipped.r(j, i), epsilon = 1e-12);
            }
        }
    }

    /// The independence verdict is settled at construction, so every operation
    /// that produces a matrix has to leave it agreeing with a fresh scan. This is
    /// the test that would catch a stale flag.
    #[test]
    fn the_independence_verdict_survives_every_operation() {
        fn rescan(matrix: &LdMatrix) -> bool {
            let n = matrix.n();
            (0..n).all(|i| ((i + 1)..n).all(|j| matrix.r(i, j) == 0.0))
        }

        let independent = LdMatrix::identity(ids(&["a", "b", "c"]));
        let correlated = LdMatrix::new(
            ids(&["a", "b", "c"]),
            array![[1.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]],
        )
        .expect("valid matrix");

        for matrix in [&independent, &correlated] {
            assert_eq!(matrix.is_identity(), rescan(matrix));
            // Flipping negates zeros to -0.0, which compares equal to 0.0 — so the
            // inherited verdict is the one a rescan gives. Pinned because it looks
            // like a bug to a reader who does not know that.
            let flipped = matrix.flip_signs(&[true, false, true]).expect("valid flip");
            assert_eq!(flipped.is_identity(), rescan(&flipped));
            assert_eq!(flipped.is_identity(), matrix.is_identity());
        }
    }

    /// A submatrix of a correlated matrix can be uncorrelated, so the verdict must
    /// be settled from the submatrix rather than inherited. `a` and `c` are the two
    /// variants this matrix does not correlate.
    #[test]
    fn a_subset_that_drops_the_correlated_variant_is_reported_as_independent() {
        let correlated = LdMatrix::new(
            ids(&["a", "b", "c"]),
            array![[1.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]],
        )
        .expect("valid matrix");
        assert!(!correlated.is_identity());

        let independent_pair = correlated.subset(&ids(&["a", "c"])).expect("valid subset");
        assert!(
            independent_pair.is_identity(),
            "inheriting the parent's verdict here would deny an estimator the \
             uncorrelated path it is entitled to"
        );

        let still_correlated = correlated.subset(&ids(&["a", "b"])).expect("valid subset");
        assert!(!still_correlated.is_identity());
    }

    /// A cached index must produce exactly what the one-shot path produces —
    /// including the independence verdict, which the two settle by different
    /// routes.
    #[test]
    fn subsetting_with_a_cached_index_matches_subsetting_without_one() {
        let matrix = LdMatrix::new(
            ids(&["a", "b", "c"]),
            array![[1.0, 0.5, 0.1], [0.5, 1.0, 0.2], [0.1, 0.2, 1.0]],
        )
        .expect("valid matrix");
        let index = LabelIndex::new(matrix.variants());

        for wanted in [ids(&["c", "a"]), ids(&["a", "b", "c"]), ids(&["b"])] {
            let with = matrix
                .subset_with_index(&index, &wanted)
                .expect("valid subset");
            let without = matrix.subset(&wanted).expect("valid subset");
            assert_eq!(with, without);
            assert_eq!(with.is_identity(), without.is_identity());
        }

        // And the same rejection, by name.
        let err = matrix
            .subset_with_index(&index, &ids(&["zz"]))
            .expect_err("absent");
        assert!(err.to_string().contains("zz"), "{err}");
    }

    /// An index over a different-width label list cannot describe this matrix, and
    /// the mismatch is caught rather than silently producing a well-formed
    /// submatrix over the wrong variants.
    #[test]
    fn subsetting_with_an_index_of_the_wrong_width_is_rejected() {
        let matrix = two_variant_matrix(0.6);
        let wrong = LabelIndex::new(&ids(&["1:100:A:G", "1:200:C:T", "1:300:G:A"]));

        let err = matrix
            .subset_with_index(&wrong, &ids(&["1:100:A:G"]))
            .expect_err("must reject");
        assert_eq!(
            err.kind(),
            Some(CausalErrorKind::IncompatibleMatrixDimensions)
        );
        assert!(err.to_string().contains("3 labels"), "{err}");
        assert!(err.to_string().contains("2 variants"), "{err}");
    }

    #[test]
    fn index_lookup_finds_variants_by_id() {
        let matrix = two_variant_matrix(0.6);
        assert_eq!(matrix.index_of("1:200:C:T"), Some(1));
        assert_eq!(matrix.index_of("nope"), None);
    }

    #[test]
    fn the_identity_source_returns_the_requested_order() {
        let variants = ids(&["b", "a"]);
        let matrix = IdentityLdSource
            .signed_r(&variants)
            .expect("identity never fails");
        assert_eq!(matrix.variants(), variants.as_slice());
        assert!(matrix.is_identity());
    }

    #[test]
    fn a_correlated_matrix_is_not_reported_as_the_identity() {
        assert!(!two_variant_matrix(0.6).is_identity());
        assert!(two_variant_matrix(0.0).is_identity());
    }
}
