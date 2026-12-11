//! Cohort-sized design buffers reused across pair fits.
//!
//! One [`PairFitBuffers`] is hoisted per rayon job and reset per response so
//! the hot path does not allocate a fresh design for every pair.

use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2};

use crate::pheno_assoc::cohort::CompleteCaseCohort;
use crate::pheno_assoc::self_covariate::PairSelfExclusion;

/// Cohort-sized design vectors reused across responses for one predictor.
///
/// `filled_n` is the number of leading rows and `filled_cov_cols` the number of
/// leading design columns populated by the most recent
/// [`PairFitBuffers::fill_cohort`]; the `*_view` accessors slice to exactly
/// those extents so no caller can pass an independent row or column count that
/// silently diverges from what was filled.
///
/// `cov_design` stays allocated at the full `1 + n_covariates` width for the
/// whole run; screening only shrinks the *filled* prefix, so no buffer is ever
/// reallocated and the unscreened path fills the entire width as before.
pub(crate) struct CohortFitBuffers {
    cov_design: Array2<f64>,
    predictor: Array1<f64>,
    y: Array1<f64>,
    filled_cov_cols: usize,
    filled_n: usize,
}

impl CohortFitBuffers {
    pub(crate) fn cov_view(&self) -> ArrayView2<'_, f64> {
        self.cov_design
            .slice(s![..self.filled_n, ..self.filled_cov_cols])
    }

    pub(crate) fn predictor_view(&self) -> ArrayView1<'_, f64> {
        self.predictor.slice(s![..self.filled_n])
    }

    pub(crate) fn y_view(&self) -> ArrayView1<'_, f64> {
        self.y.slice(s![..self.filled_n])
    }
}

/// Reusable cohort-sized buffers for the hot pair-fit path. One set is hoisted
/// per rayon job (see `scheduler::fit_block`, which builds it in
/// `try_for_each_init`) and reset/filled per response instead of allocating
/// fresh vectors for every pair.
pub(crate) struct PairFitBuffers {
    /// Complete-case index set, refilled per pair via
    /// [`CompleteCaseCohort::rebuild`] so the per-pair fit does not allocate a
    /// fresh index vector.
    pub(crate) complete_case: CompleteCaseCohort,
    pub(crate) cohort: CohortFitBuffers,
    pub(crate) logistic_x: Array2<f64>,
}

impl PairFitBuffers {
    pub fn new(master_n: usize, n_covariates: usize) -> Self {
        let n_cov_cols = 1 + n_covariates;
        Self {
            complete_case: CompleteCaseCohort::with_capacity(master_n),
            cohort: CohortFitBuffers {
                cov_design: Array2::zeros((master_n, n_cov_cols)),
                predictor: Array1::zeros(master_n),
                y: Array1::zeros(master_n),
                filled_cov_cols: n_cov_cols,
                filled_n: 0,
            },
            logistic_x: Array2::zeros((master_n, n_cov_cols + 1)),
        }
    }

    /// Rebuild the complete-case index set for this pair, reusing the hoisted
    /// index allocation instead of allocating a fresh vector per pair.
    pub(crate) fn rebuild_cohort(
        &mut self,
        predictor_missing: &[bool],
        response_missing: &[bool],
        covariate_valid: &[bool],
    ) {
        self.complete_case
            .rebuild(predictor_missing, response_missing, covariate_valid);
    }

    /// Fill the covariate design and predictor/response vectors for the current
    /// complete-case cohort, record the filled length on the buffer, and return
    /// row views of that length. Every later read goes through the buffer's
    /// `*_view` accessors, so the regression cannot fit a different row count
    /// than the one filled here.
    /// `selection` decides which `covariates` columns are written, in ascending
    /// master-column order, after the intercept. The unrestricted selection
    /// writes all of them, which is the identical fill the unscreened path has
    /// always performed.
    pub(crate) fn fill_cohort(
        &mut self,
        predictor_values: &Array1<f64>,
        response_values: &Array1<f64>,
        covariates: &Array2<f64>,
        selection: CovariateSelection<'_>,
    ) -> (
        ArrayView2<'_, f64>,
        ArrayView1<'_, f64>,
        ArrayView1<'_, f64>,
    ) {
        let n = self.complete_case.n();
        // Disjoint field borrows: the cohort index set and the design buffers
        // are separate fields, so filling the design while reading the indices
        // is sound without cloning the indices.
        let cohort = &self.complete_case;
        let design = &mut self.cohort;

        let n_selected = selection.len(covariates.ncols());
        // The buffer holds the intercept plus every master covariate, so a
        // selection can only ever be narrower. A release-level check (once per
        // pair, off the per-row/per-column hot path) because overrunning here
        // would write past the intended prefix of a buffer that is *reused
        // across pairs*, so a single off-by-one silently corrupts this and
        // every subsequent pair through the shared allocation.
        assert!(
            n_selected < design.cov_design.ncols(),
            "selected covariate width {} exceeds the buffer's {} columns",
            1 + n_selected,
            design.cov_design.ncols(),
        );

        let mut written = 0usize;
        for (row, &master_idx) in cohort.iter().enumerate() {
            design.cov_design[[row, 0]] = 1.0;
            written = 0;
            selection.for_each_column(covariates.ncols(), |master_col| {
                design.cov_design[[row, 1 + written]] = covariates[[master_idx, master_col]];
                written += 1;
            });
            design.predictor[row] = predictor_values[master_idx];
            design.y[row] = response_values[master_idx];
        }
        // The selection is deterministic across rows, so `written` is identical
        // every row; check it once after the fill rather than per row. An
        // under-fill (fewer columns written than `n_selected` claims) would
        // leave a stale trailing column inside `filled_cov_cols` — invisible to
        // ndarray's own bounds checks and, via buffer reuse, poisoning later
        // pairs. Guard it in release, not only debug. Gated on a non-empty
        // cohort because an empty cohort writes nothing (`written == 0`) while
        // still claiming `n_selected`; production never fills an empty cohort
        // (min-samples >= 3), so this only shields direct unit-test callers.
        assert!(
            n == 0 || written == n_selected,
            "cohort fill wrote {written} covariate columns but the selection \
             reported {n_selected}; the filled design width would be wrong",
        );
        design.filled_n = n;
        design.filled_cov_cols = 1 + n_selected;

        (design.cov_view(), design.predictor_view(), design.y_view())
    }
}

/// The covariate columns one pair actually fits: the per-response screening
/// decision with the pair's self-exclusion applied on top.
///
/// # Index space
///
/// Both inputs live in the *same* space — master covariate-matrix column
/// indices, no intercept. `ScreenedCovariates::kept` is produced by shifting the
/// engine's design columns off the intercept, and `SelfCovariateExclusions`
/// resolves names straight against the master covariate name list. So composing
/// them is a plain filter of the screened list, with no re-indexing: if the
/// self-exclusion were expressed in *screened* index space instead, the
/// exclusion index would have to be remapped every time screening dropped a
/// lower-numbered column, and the composition order would stop commuting.
///
/// # Ordering
///
/// Screening decides first (it is a per-response property, cached once per
/// response), then self-exclusion filters that result per pair. The plan
/// specifies this order; it is also the only order that can be computed, since
/// screening runs before any predictor is known.
///
/// # Allocation
///
/// This is a borrowed view plus two `Option<usize>`, so composition allocates
/// nothing. The alternative — materializing the intersected index vector per
/// pair — would allocate on the `n_predictors * n_responses` path. A pair that
/// does collide pays at most two `usize` comparisons per covariate column per
/// cohort row; a pair that does not collide pays nothing, because
/// [`Self::for_each_column`] branches on the empty exclusion outside the loop.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CovariateSelection<'a> {
    /// Master covariate columns surviving per-response screening, ascending.
    /// `None` means "every column" (the unscreened path).
    screened: Option<&'a [usize]>,
    /// The pair's own predictor/response covariate columns, to drop.
    self_excluded: PairSelfExclusion,
}

impl<'a> CovariateSelection<'a> {
    #[inline]
    pub(crate) fn new(screened: Option<&'a [usize]>, self_excluded: PairSelfExclusion) -> Self {
        Self {
            screened,
            self_excluded,
        }
    }

    /// Visit the selected master covariate columns in ascending order.
    ///
    /// The non-colliding case is hoisted out of the loop rather than checked per
    /// column: this runs once per cohort row per pair, i.e. `n_samples *
    /// n_predictors * n_responses` times, so keeping the overwhelmingly common
    /// "nothing to exclude" case a bare index walk matters. Most runs have no
    /// collision at all, and even a colliding run only collides on a thin slice
    /// of its pairs.
    #[inline]
    fn for_each_column(self, n_covariates: usize, mut visit: impl FnMut(usize)) {
        let excluded = self.self_excluded;
        match (self.screened, excluded.is_empty()) {
            // Neither rule applies: the exact walk this code did before either
            // rule existed.
            (None, true) => {
                for master_col in 0..n_covariates {
                    visit(master_col);
                }
            }
            // Screening only: the phase-3 walk, unchanged.
            (Some(kept), true) => {
                for &master_col in kept {
                    visit(master_col);
                }
            }
            (None, false) => {
                for master_col in 0..n_covariates {
                    if !excluded.excludes(master_col) {
                        visit(master_col);
                    }
                }
            }
            (Some(kept), false) => {
                for &master_col in kept {
                    if !excluded.excludes(master_col) {
                        visit(master_col);
                    }
                }
            }
        }
    }

    /// How many covariate columns survive both rules.
    ///
    /// Counted rather than derived by subtraction: a self-excluded column may
    /// already have been dropped by screening, in which case subtracting the
    /// exclusion count again would understate the design width and silently
    /// hand the regression a stale trailing column. This is exactly the
    /// composition bug the phase-3 interaction test guards.
    #[inline]
    fn len(self, n_covariates: usize) -> usize {
        if self.self_excluded.is_empty() {
            return match self.screened {
                Some(kept) => kept.len(),
                None => n_covariates,
            };
        }
        let mut count = 0usize;
        self.for_each_column(n_covariates, |_| count += 1);
        count
    }
}

/// The wide IRLS design `[Z, predictor]` paired with the index of its predictor
/// column.
///
/// The two travel together because they are two readings of one fill: the
/// design's width *is* `predictor_col + 1`. Handing the fitter a view and an
/// index as independent arguments let the two disagree, which is how a narrowed
/// covariate design once shipped trailing columns that were never written for
/// the pair. Constructed only by [`fill_logistic_design`], so no caller can
/// pair a view with a foreign index.
pub(crate) struct LogisticDesign<'a> {
    pub(crate) x: ArrayView2<'a, f64>,
    pub(crate) predictor_col: usize,
}

/// Materialize the wide logistic design `[Z, predictor]` into `logistic_x`.
///
/// The returned view spans exactly the filled cohort on *both* axes, and both
/// extents are read off `cov_design` rather than passed in: its `nrows()` is the
/// cohort length (`CohortFitBuffers::filled_n`) and its `ncols()` is the filled
/// covariate width (`filled_cov_cols`). Taking the width as a parameter would
/// reintroduce the possibility that the caller's idea of the design width
/// differs from the columns this call actually wrote.
///
/// Slicing the columns matters as much as the rows: `logistic_x` is allocated at
/// the full `1 + n_master_covariates + 1` width and reused across pairs, so when
/// screening or self-exclusion narrows the covariate design the trailing columns
/// still hold the *previous* pair's predictor (or zeros on a fresh buffer).
/// Returning the full buffer width therefore hands IRLS a contaminated or
/// rank-deficient design — a finite but wrong estimate with no failure signal.
pub(crate) fn fill_logistic_design<'a>(
    logistic_x: &'a mut Array2<f64>,
    cov_design: ArrayView2<f64>,
    predictor: ArrayView1<f64>,
) -> LogisticDesign<'a> {
    let n = cov_design.nrows();
    let n_cov_cols = cov_design.ncols();
    logistic_x
        .slice_mut(s![..n, ..n_cov_cols])
        .assign(&cov_design);
    logistic_x.slice_mut(s![..n, n_cov_cols]).assign(&predictor);
    LogisticDesign {
        x: logistic_x.slice(s![..n, ..=n_cov_cols]),
        predictor_col: n_cov_cols,
    }
}
