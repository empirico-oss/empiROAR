//! Numeric covariate-preflight engine: classify why a covariate-only null model
//! is unfittable for a `(design, response)` pair, and compute an effective design
//! (a subset of kept columns) that removes rank deficiency and separation.
//!
//! This module is pure numeric machinery. It owns no run state, reads no cache,
//! and is not wired into variant processing here — callers in later phases decide
//! when to run it and how to act on its output. Every decision is derived solely
//! from the design matrix `X` (intercept = column 0) and the binary response `y`;
//! no covariate is ever named in code.
//!
//! Three engines:
//! * **Low contrast** ([`remediate`] phase 0) — a non-intercept column with fewer
//!   than two distinct finite values, or a two-level column whose minority level
//!   occurs once. Exact `f64` equality is the level identity. A column with three
//!   or more distinct finite values is not a level column, so a rare continuous
//!   value is not dropped here.
//! * **Rank-revealing** ([`remediate`] phase 1) — deterministic pivoted Cholesky on
//!   the norm-scaled Gram matrix. `ndarray-linalg` exposes no column-pivoted QR, so
//!   plain QR cannot name which columns are dependent; the pivoted Cholesky does,
//!   while pinning the intercept as the first pivot so it is never dropped.
//! * **Separation** ([`remediate`] phase 2) — the Konis (2007) LP test for
//!   complete/quasi-complete separation, solved with `microlp`, dropping the column
//!   that loads most on the separating direction and re-testing until clean.

use ndarray::{Array1, Array2, Axis};

/// Below this Euclidean column norm a covariate is treated as the zero column and
/// dropped outright. The intercept (norm `sqrt(n)`) is always far above this.
const TINY_COLUMN_NORM: f64 = 1e-12;
/// Schur-complement diagonal cut on the norm-scaled Gram matrix. The scaled Gram
/// has unit diagonal, so a residual diagonal below this fraction means the column
/// is (numerically) in the span of the already-selected columns.
const RANK_REL_TOL: f64 = 1e-9;
/// Pivot-magnitude tie band. Within this, the smallest column index wins the
/// pivot, so the column dropped from a dependent group is the highest index.
const PIVOT_TIE_EPS: f64 = 1e-12;
/// LP objective above this means a separating direction exists (separation).
const SEPARATION_OBJ_TOL: f64 = 1e-7;
/// Separation-score tie band. Within this, the highest original column index is
/// dropped (consistent with the rank step's drop-highest-index rule).
const SEP_SCORE_TIE_EPS: f64 = 1e-12;
/// Box bound on each LP coefficient. Keeps the otherwise-unbounded separating
/// direction finite so the solver returns a positive objective at the box edge.
const SEPARATION_BOX: f64 = 1.0;
/// Absolute ceiling on separation-driven column drops, regardless of `p`. A
/// pathological design cannot loop more than this many times.
const SEP_DROP_HARD_CAP: usize = 8;
/// A converged fit whose largest weight `max p(1-p)` is below this is treated as
/// quasi-separated. Sits well above the fitter's hard collapse threshold
/// (`COLLAPSED_WEIGHT_THRESHOLD = 1e-6`), which already errors out.
const QUASI_MAX_WEIGHT_TOL: f64 = 1e-3;

/// Statistical pathology of a `(design, response)` pair, independent of the
/// fitter's mechanical outcome.
///
/// This is intentionally a distinct taxonomy from any fitter's error enum, not a
/// copy:
/// * [`QuasiSeparation`](PreflightFailureKind::QuasiSeparation) describes a
///   *successful* fit that converged only via the rescue paths — no fitter
///   reports it as an error.
/// * [`InsufficientSamples`](PreflightFailureKind::InsufficientSamples) is derived
///   from the shape of `(X, y)` *before* any fit is attempted.
///
/// The remaining arms map 1:1 from [`NullFitVerdict`]. Each consumer owns exactly
/// one exhaustive `match` from its own fitter's result into `NullFitVerdict`, so a
/// new fitter error variant fails to compile until it is mapped, and the
/// taxonomies cannot drift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreflightFailureKind {
    /// `(X'WX)` is rank-deficient (columns linearly dependent).
    RankDeficient,
    /// Complete or quasi-complete separation; the fit collapsed.
    PerfectSeparation,
    /// The fit converged but only via the rescue/near-optimum paths or with
    /// near-collapsed weights — a degenerate, quasi-separated design.
    QuasiSeparation,
    /// The response was constant.
    ConstantResponse,
    /// IRLS failed to converge for reasons not attributable to a single column.
    NonConvergence,
    /// Too few samples or too few minority-class events to fit `X` at all.
    InsufficientSamples,
    /// A non-intercept column is constant, or is a two-level column whose
    /// minority level occurs once, on the fit cohort.
    LowContrast,
}

impl PreflightFailureKind {
    /// Stable snake_case name for serialization into run metadata.
    pub fn serde_name(self) -> &'static str {
        match self {
            PreflightFailureKind::RankDeficient => "rank_deficient",
            PreflightFailureKind::PerfectSeparation => "perfect_separation",
            PreflightFailureKind::QuasiSeparation => "quasi_separation",
            PreflightFailureKind::ConstantResponse => "constant_response",
            PreflightFailureKind::NonConvergence => "non_convergence",
            PreflightFailureKind::InsufficientSamples => "insufficient_samples",
            PreflightFailureKind::LowContrast => "low_contrast",
        }
    }

    /// Whether column-dropping remediation can be attempted for this pathology.
    /// Rank deficiency and (quasi-)separation are geometric properties of the
    /// design that dropping the offending columns can resolve; a constant
    /// response, non-separation non-convergence, or too-few-samples cannot be
    /// fixed by removing covariates, so those are detect-only.
    pub fn is_remediable(self) -> bool {
        matches!(
            self,
            PreflightFailureKind::RankDeficient
                | PreflightFailureKind::PerfectSeparation
                | PreflightFailureKind::QuasiSeparation
                | PreflightFailureKind::LowContrast
        )
    }
}

/// What the preflight decided to do about a classified-failure pair, for the run
/// metadata. Distinct from [`PreflightFailureKind`] (the diagnosis) and
/// [`RemediationReason`] (what [`remediate`] did to the design): this records the
/// run-level disposition of the pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemediationOutcome {
    /// Columns were dropped and the reduced design was fit (the pair produces
    /// results).
    Remediated,
    /// A remediable pathology that column-dropping could not resolve within the
    /// drop budget; the pair is skipped.
    Unrescuable,
    /// A detect-only pathology (no column-drop remediation applies); skipped.
    SkippedDetectOnly,
}

impl RemediationOutcome {
    /// Stable snake_case name for serialization into run metadata.
    pub fn serde_name(self) -> &'static str {
        match self {
            RemediationOutcome::Remediated => "remediated",
            RemediationOutcome::Unrescuable => "unrescuable",
            RemediationOutcome::SkippedDetectOnly => "skipped_detect_only",
        }
    }

    /// Merge rank for collapsing per-chromosome (LOCO) outcomes to one reported
    /// entry: the most-actioned outcome wins (a pair remediated on any chromosome
    /// is reported `Remediated`). Lower rank wins; order-independent so the
    /// collapse is deterministic regardless of parallel classification order.
    fn merge_rank(self) -> u8 {
        match self {
            RemediationOutcome::Remediated => 0,
            RemediationOutcome::Unrescuable => 1,
            RemediationOutcome::SkippedDetectOnly => 2,
        }
    }

    /// The merge of two per-chromosome outcomes for the same pair: keep the
    /// lower [`merge_rank`](Self::merge_rank).
    pub fn merged_with(self, other: RemediationOutcome) -> RemediationOutcome {
        if other.merge_rank() < self.merge_rank() {
            other
        } else {
            self
        }
    }
}

/// A `(sample_set, phenotype)` preflight outcome collected for the run metadata:
/// the classified pathology, what was done about it, and the design-matrix
/// columns dropped (ascending; empty for a skip). Under LOCO the per-chromosome
/// records collapse into one of these via deterministic, order-independent
/// merges (smallest kind name, most-actioned outcome, union of dropped columns).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreflightRemediationRecord {
    pub kind: PreflightFailureKind,
    pub outcome: RemediationOutcome,
    pub dropped_columns: Vec<usize>,
}

impl PreflightRemediationRecord {
    /// Fold another per-chromosome record for the same pair into this one,
    /// independent of arrival order: keep the lexicographically-smallest kind
    /// name, the most-actioned [`RemediationOutcome`], and the union of dropped
    /// columns (sorted, deduplicated).
    pub fn merge_in(
        &mut self,
        kind: PreflightFailureKind,
        outcome: RemediationOutcome,
        dropped_columns: &[usize],
    ) {
        if kind.serde_name() < self.kind.serde_name() {
            self.kind = kind;
        }
        self.outcome = self.outcome.merged_with(outcome);
        self.dropped_columns.extend_from_slice(dropped_columns);
        self.dropped_columns.sort_unstable();
        self.dropped_columns.dedup();
    }
}

/// A run-metadata-ready preflight outcome for one `(sample_set, phenotype)`,
/// with dropped columns already resolved to covariate names. This is the neutral
/// boundary type between the processor (which owns the records and the design-
/// matrix column names) and the metadata layer (which serializes it), so neither
/// depends on the other's internals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreflightRemediationView {
    pub sample_set_id: String,
    pub phenotype_id: String,
    pub kind: PreflightFailureKind,
    pub outcome: RemediationOutcome,
    pub dropped_covariates: Vec<String>,
}

/// What [`remediate`] actually did to reach the returned design. Distinct from
/// [`PreflightFailureKind`]: that names the diagnosis, this names the action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemediationReason {
    /// No column was dropped.
    None,
    /// Columns were dropped only to restore full column rank.
    RankDeficiency,
    /// At least one column was dropped because it was constant or a two-level
    /// column with a singleton level. Outranked by separation.
    LowContrast,
    /// At least one column was dropped to remove separation (takes precedence
    /// over low contrast and rank, being the later and more severe remediation).
    Separation,
}

/// The columns to keep for a `(design, response)` pair after preflight.
///
/// Invariants, all established by [`EffectiveCovariateDesign::from_kept`]:
/// * `kept_columns` and `dropped_columns` are disjoint, together cover
///   `0..ncols`, and are each ascending — guaranteed *by construction*, since
///   `dropped_columns` is the complement of `kept_columns` within `0..ncols`;
/// * column `0` (intercept) is always kept and so never dropped — a
///   `debug_assert!`, since this depends on the upstream algorithm pinning the
///   intercept rather than on the constructor's own arithmetic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveCovariateDesign {
    /// Kept column indices, ascending; always contains `0`.
    pub kept_columns: Vec<usize>,
    /// Dropped column indices, ascending; never contains `0`.
    pub dropped_columns: Vec<usize>,
    /// Why columns were (or were not) dropped.
    pub reason: RemediationReason,
    /// `false` when remediation exhausted its drop budget with the design still
    /// separated (unrescuable). A healthy or successfully-remediated design is
    /// `true`. This lets a caller distinguish "nothing was wrong" from "could not
    /// be fixed" even though both can leave most columns kept.
    pub resolved: bool,
}

impl EffectiveCovariateDesign {
    /// Build a design from its kept-column set. `ncols` is the full column count
    /// of the original design.
    ///
    /// `dropped_columns` is *derived* as the complement of `kept_columns` within
    /// `0..ncols`, so the disjoint / covering / ascending invariants hold by
    /// construction — there is nothing left to assert about them. The only
    /// non-structural invariant, "the intercept (column 0) is kept," is guarded
    /// by a `debug_assert!`: a violation is an upstream algorithm bug
    /// (`rank_select_columns`/`remediate` must never drop column 0), and it must
    /// surface loudly rather than be silently papered over by re-inserting 0.
    fn from_kept(
        mut kept_columns: Vec<usize>,
        reason: RemediationReason,
        resolved: bool,
        ncols: usize,
    ) -> Self {
        kept_columns.sort_unstable();
        kept_columns.dedup();
        // Complement within `0..ncols`: generated in ascending order and
        // provably disjoint from `kept_columns`.
        let dropped_columns: Vec<usize> = (0..ncols)
            .filter(|c| kept_columns.binary_search(c).is_err())
            .collect();
        debug_assert!(
            ncols == 0 || kept_columns.first() == Some(&0),
            "intercept (column 0) must be kept; remediate must never drop it"
        );
        Self {
            kept_columns,
            dropped_columns,
            reason,
            resolved,
        }
    }

    /// The identity design: every column kept, nothing dropped, nothing wrong.
    fn identity(ncols: usize) -> Self {
        Self::from_kept((0..ncols).collect(), RemediationReason::None, true, ncols)
    }
}

/// A null-fit outcome reduced to what classification needs.
///
/// This engine must not depend on any particular fitter, so each consumer maps
/// its own fitter's `Result` into this enum with an exhaustive `match`. That keeps
/// the compile-time guarantee that a new fitter error variant forces a deliberate
/// mapping decision, while leaving the engine fitter-agnostic.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NullFitVerdict {
    /// `(X'WX)` was singular or numerically not invertible.
    Singular,
    /// Hard failure with collapsed weights (perfect or near-perfect separation).
    Separated,
    /// Failed to converge for reasons not attributable to a single column.
    NonConvergent,
    /// The response was constant.
    ConstantResponse,
    /// Input dimensions were malformed.
    Malformed,
    /// Converged with fitted probabilities pinned at 0 or 1, leaving almost no
    /// information; the fitter refused the fit.
    Degenerate,
    /// Converged; carries the degeneracy signals that mark quasi-separation.
    Converged {
        max_weight: f64,
        rescue_used: bool,
        near_optimum_accepted: bool,
    },
}

/// Classify a `(design, response)` pair given the null-fit verdict the caller
/// derived for it. Pure: reads only its arguments. Returns `None` for a healthy
/// pair and `Some(kind)` for a specific pathology.
///
/// The sample-adequacy check runs first, from `(x, y)` alone, so an
/// under-powered design is reported as [`InsufficientSamples`] rather than having
/// a meaningless fit classified.
///
/// [`InsufficientSamples`]: PreflightFailureKind::InsufficientSamples
pub fn classify(
    x: &Array2<f64>,
    y: &Array1<f64>,
    verdict: NullFitVerdict,
) -> Option<PreflightFailureKind> {
    // Sample adequacy is derived from `y.len()`; it is only meaningful if the
    // design has the same number of rows. A mismatch is a caller bug. It should
    // become an explicit `DimensionError` at the wiring boundary.
    debug_assert_eq!(x.nrows(), y.len(), "design rows must match response length");
    let n = y.len();
    let ncov = x.ncols();
    let n_pos = y.iter().filter(|&&yi| yi > 0.5).count();
    let n_minority = n_pos.min(n - n_pos);
    // Need at least ~2 observations per parameter and >=1 minority event per
    // parameter for the fit to carry any information.
    if n < 2 * ncov || n_minority < ncov {
        return Some(PreflightFailureKind::InsufficientSamples);
    }

    match verdict {
        NullFitVerdict::Singular => Some(PreflightFailureKind::RankDeficient),
        NullFitVerdict::Separated => Some(PreflightFailureKind::PerfectSeparation),
        NullFitVerdict::NonConvergent => Some(PreflightFailureKind::NonConvergence),
        NullFitVerdict::ConstantResponse => Some(PreflightFailureKind::ConstantResponse),
        // A malformed-dimensions verdict that survived the sample-adequacy check
        // is a structural input problem; surface it as an inability to fit `X`.
        NullFitVerdict::Malformed => Some(PreflightFailureKind::InsufficientSamples),
        NullFitVerdict::Degenerate => Some(PreflightFailureKind::QuasiSeparation),
        NullFitVerdict::Converged {
            max_weight,
            rescue_used,
            near_optimum_accepted,
        } => {
            if rescue_used || near_optimum_accepted || max_weight < QUASI_MAX_WEIGHT_TOL {
                Some(PreflightFailureKind::QuasiSeparation)
            } else {
                None
            }
        }
    }
}

/// Compute the effective design for a `(design, response)` pair: which columns to
/// keep so the covariate-only null model is fittable. Deterministic — identical
/// inputs always yield identical output.
///
/// Phase 0 drops low-contrast columns. Phase 1 drops linearly dependent
/// columns of what remains (rank-revealing). Phase 2 drops columns that induce
/// separation, re-testing after each drop until the design is no longer
/// separable or the drop budget is exhausted. `offset` is accepted for signature
/// parity with the fitter but does not affect any of the three geometric tests.
pub fn remediate(
    x: &Array2<f64>,
    y: &Array1<f64>,
    _offset: Option<&Array1<f64>>,
) -> EffectiveCovariateDesign {
    debug_assert_eq!(x.nrows(), y.len(), "design rows must match response length");
    let ncols = x.ncols();
    if ncols == 0 {
        return EffectiveCovariateDesign::identity(0);
    }

    // Phase 0: low-contrast columns leave `kept` before the rank step, so they
    // appear in `dropped_columns` (the complement of `kept`) and the intercept
    // pin never sees them.
    let low_contrast_dropped = low_contrast_columns(x);
    let mut kept: Vec<usize> = (0..ncols)
        .filter(|c| low_contrast_dropped.binary_search(c).is_err())
        .collect();

    // Phase 1: rank-revealing column selection on what remains. Only whether
    // the rank step dropped anything matters downstream; the dropped set is
    // recomputed as the complement of `kept` at construction.
    let x_ranked = x.select(Axis(1), &kept);
    let (ranked_local, rank_dropped_local) = rank_select_columns(&x_ranked);
    let rank_dropped = !rank_dropped_local.is_empty();
    kept = ranked_local.into_iter().map(|local| kept[local]).collect();

    // Phase 2: separation-driven drops on the surviving design.
    let mut sep_dropped = false;
    let mut resolved = true;
    let max_drops = (ncols.saturating_sub(1)).min(SEP_DROP_HARD_CAP);
    let mut drops_made = 0usize;
    loop {
        let x_sub = x.select(Axis(1), &kept);
        let (separated, beta) = konis_separation_test(&x_sub, y);
        if !separated {
            break;
        }
        // Still separated. We can only drop a non-intercept column, and only
        // within budget; otherwise the pair is unrescuable.
        if drops_made >= max_drops || kept.len() <= 1 {
            resolved = false;
            break;
        }
        let victim_local = select_separation_victim(&x_sub, &beta, &kept);
        kept.remove(victim_local);
        sep_dropped = true;
        drops_made += 1;
    }

    let reason = if sep_dropped {
        RemediationReason::Separation
    } else if !low_contrast_dropped.is_empty() {
        RemediationReason::LowContrast
    } else if rank_dropped {
        RemediationReason::RankDeficiency
    } else {
        RemediationReason::None
    };
    EffectiveCovariateDesign::from_kept(kept, reason, resolved, ncols)
}

/// Non-intercept columns that are constant, or two-level with a singleton
/// level, on the finite cells of `x`.
///
/// Column 0 is the intercept and is never returned. A column containing a
/// non-finite value is skipped: that cell is not a level, and the cohort
/// builder already excludes the row. A column with three or more distinct
/// finite values is not a level column, so a value that occurs once there is
/// not dropped. Exact `f64` equality is the level identity; values are not
/// binned and no variance cutoff is applied.
///
/// Returned indices are ascending. Public because GWAS quantitative and
/// pheno-assoc quantitative call it from other crates; [`rank_select_columns`]
/// does not, so an OLS caller that wants rank only is unchanged.
pub fn low_contrast_columns(x: &Array2<f64>) -> Vec<usize> {
    let mut dropped = Vec::new();
    for col in 1..x.ncols() {
        if column_is_low_contrast(x.column(col)) {
            dropped.push(col);
        }
    }
    dropped
}

/// A level column is low contrast when it has fewer than two finite values, or
/// exactly two and the minority value occurs once.
fn column_is_low_contrast(column: ndarray::ArrayView1<f64>) -> bool {
    let mut first = None;
    let mut second = None;
    let mut first_count = 0usize;
    let mut second_count = 0usize;
    for &value in column.iter() {
        if !value.is_finite() {
            return false;
        }
        if first.is_none() {
            first = Some(value);
            first_count = 1;
            continue;
        }
        if value == first.unwrap() {
            first_count += 1;
            continue;
        }
        if second.is_none() {
            second = Some(value);
            second_count = 1;
            continue;
        }
        if value == second.unwrap() {
            second_count += 1;
            continue;
        }
        // A third distinct finite value means this is not a level column.
        return false;
    }
    match second {
        None => true,
        Some(_) => first_count.min(second_count) == 1,
    }
}

/// What a binary screen found, enough for the caller to record and fit without
/// a second fit.
///
/// `low_contrast_dropped` is the phase-0 drop, independent of later rank or
/// separation drops. `classification` is the caller's classification of the
/// reduced design (`None` when that design is healthy). `design` is the kept
/// columns after low contrast and, when that classification is remediable,
/// rank and separation. A healthy reduced design that dropped low-contrast
/// columns has `classification == None` and a non-empty
/// `low_contrast_dropped`; a design that dropped nothing has both empty.
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryDesignScreen {
    pub low_contrast_dropped: Vec<usize>,
    pub classification: Option<PreflightFailureKind>,
    pub design: EffectiveCovariateDesign,
}

/// Drop low-contrast columns, then remediate the reduced design only when the
/// caller classifies a pathology that dropping columns can fix.
///
/// `classify_reduced` classifies that reduced design with the caller's own
/// fitter. This function does not fit, so it cannot disagree with the null
/// model about degeneracy, ancestries, or phenotypes. `offset` does not
/// affect the geometric drops.
///
/// A healthy classification, and a detect-only classification, skip rank and
/// separation. Those phases cannot fix a constant response, non-convergence,
/// or too few samples, and the separation test is an LP per sample. The kept
/// columns are then exactly the columns phase 0 retained.
///
/// A low-contrast-only drop that the caller classifies as healthy is `None`.
/// The caller records `LowContrast` from `low_contrast_dropped` and does not
/// fit again to decide the kind.
pub fn screen_binary_design(
    x: &Array2<f64>,
    y: &Array1<f64>,
    offset: Option<&Array1<f64>>,
    classify_reduced: impl FnOnce(&Array2<f64>) -> Option<PreflightFailureKind>,
) -> BinaryDesignScreen {
    let low_contrast_dropped = low_contrast_columns(x);
    let contrast_kept: Vec<usize> = (0..x.ncols())
        .filter(|column| low_contrast_dropped.binary_search(column).is_err())
        .collect();
    let reduced = x.select(Axis(1), &contrast_kept);
    let classification = classify_reduced(&reduced);
    // A detect-only classification does not run rank and separation, because
    // those kinds are not fixed by dropping columns.
    let detect_only = classification.is_some_and(|kind| !kind.is_remediable());
    if classification.is_none() || detect_only {
        let reason = if low_contrast_dropped.is_empty() {
            RemediationReason::None
        } else {
            RemediationReason::LowContrast
        };
        return BinaryDesignScreen {
            low_contrast_dropped,
            classification,
            design: EffectiveCovariateDesign::from_kept(contrast_kept, reason, true, x.ncols()),
        };
    }
    let reduced_design = remediate(&reduced, y, offset);
    let kept_original: Vec<usize> = reduced_design
        .kept_columns
        .iter()
        .map(|&local| contrast_kept[local])
        .collect();
    // Separation outranks the phase-0 drop. A reduced remediate that only
    // rediscovers those same columns reports rank, which must not hide them.
    let reason = match reduced_design.reason {
        RemediationReason::Separation => RemediationReason::Separation,
        _ if !low_contrast_dropped.is_empty() => RemediationReason::LowContrast,
        other => other,
    };
    BinaryDesignScreen {
        low_contrast_dropped,
        classification,
        design: EffectiveCovariateDesign::from_kept(
            kept_original,
            reason,
            reduced_design.resolved,
            x.ncols(),
        ),
    }
}

/// Map this crate's logistic fitter into the verdict [`classify`] reads.
/// Tests use it; production callers pass their own null fitter.
#[cfg(test)]
fn logistic_fit_verdict(
    fit: &Result<crate::logistic::LogisticFit, crate::error::RegressionError>,
) -> NullFitVerdict {
    use crate::error::RegressionError;
    match fit {
        Ok(fit) => {
            let max_weight = fit
                .probabilities
                .iter()
                .fold(0.0_f64, |max, &p| max.max(p * (1.0 - p)));
            NullFitVerdict::Converged {
                max_weight,
                rescue_used: false,
                near_optimum_accepted: false,
            }
        }
        Err(RegressionError::Singular(_)) => NullFitVerdict::Singular,
        Err(RegressionError::PerfectSeparation(_)) => NullFitVerdict::Separated,
        Err(RegressionError::NonConvergence(_)) => NullFitVerdict::NonConvergent,
        Err(RegressionError::ConstantResponse(_)) => NullFitVerdict::ConstantResponse,
        Err(RegressionError::Dimension(_)) | Err(RegressionError::InsufficientSamples(_)) => {
            NullFitVerdict::Malformed
        }
        Err(RegressionError::DegeneratePredictor(_))
        | Err(RegressionError::DegenerateResponse(_)) => NullFitVerdict::Degenerate,
    }
}

/// Deterministic rank-revealing column selection via pivoted Cholesky on the
/// norm-scaled Gram matrix `G[i,j] = (X_i·X_j)/(||X_i|| ||X_j||)`.
///
/// Scaling (not centering) makes the dependency tolerance dimensionless and
/// scale-invariant, so columns on wildly different scales (e.g. `age` vs `age^2`
/// vs 0/1 indicators) are compared fairly; centering would zero the intercept and
/// lose "a constant covariate is collinear with the intercept". The intercept
/// (column 0) is pinned as the first pivot, so it is never dropped, and ties pick
/// the smallest index, so the dropped column of any dependent group is its highest
/// index.
///
/// Returns `(kept, dropped)`, both ascending.
///
/// Public because the separation phase needs a binary response: a consumer with
/// a continuous response (e.g. an OLS fit) can only run this phase, so it calls
/// this directly rather than [`remediate`].
pub fn rank_select_columns(x: &Array2<f64>) -> (Vec<usize>, Vec<usize>) {
    let p = x.ncols();
    // Single BLAS matmul for the full Gram `G = X'X`; the squared column norms are
    // its diagonal, so no separate norm pass is needed.
    let gram = x.t().dot(x);
    let norms: Vec<f64> = (0..p).map(|j| gram[[j, j]].max(0.0).sqrt()).collect();

    // Zero columns carry no information and are dropped before scaling. The
    // intercept always survives this (norm = sqrt(n)).
    let mut dropped: Vec<usize> = Vec::new();
    let mut candidates: Vec<usize> = Vec::new();
    for (j, &norm) in norms.iter().enumerate() {
        if norm < TINY_COLUMN_NORM {
            dropped.push(j);
        } else {
            candidates.push(j);
        }
    }
    let m = candidates.len();

    // Scaled Gram over the candidate columns; unit diagonal by construction.
    let mut a = Array2::<f64>::zeros((m, m));
    for ai in 0..m {
        let ci = candidates[ai];
        for aj in 0..m {
            let cj = candidates[aj];
            a[[ai, aj]] = gram[[ci, cj]] / (norms[ci] * norms[cj]);
        }
    }

    // Pivoted Cholesky. `candidates[0]` is original column 0 (intercept), so
    // forcing the first pivot to candidate position 0 pins the intercept.
    let mut remaining: Vec<usize> = (0..m).collect();
    let mut kept_pos: Vec<usize> = Vec::new();
    let mut step = 0usize;
    while !remaining.is_empty() {
        let piv = if step == 0 {
            0
        } else {
            let mut best = remaining[0];
            for &r in remaining.iter() {
                if a[[r, r]] > a[[best, best]] + PIVOT_TIE_EPS {
                    best = r;
                }
            }
            best
        };
        if a[[piv, piv]] <= RANK_REL_TOL {
            break; // every remaining column is in the span of the kept ones
        }
        kept_pos.push(piv);
        remaining.retain(|&r| r != piv);

        // Schur-complement update of the remaining block by the chosen pivot.
        let pivval = a[[piv, piv]];
        for &r in remaining.iter() {
            let factor = a[[r, piv]] / pivval;
            if factor != 0.0 {
                for &c in remaining.iter() {
                    a[[r, c]] -= factor * a[[piv, c]];
                }
            }
        }
        step += 1;
    }

    for &r in remaining.iter() {
        dropped.push(candidates[r]);
    }
    let mut kept: Vec<usize> = kept_pos.into_iter().map(|pos| candidates[pos]).collect();
    kept.sort_unstable();
    dropped.sort_unstable();
    (kept, dropped)
}

/// Konis (2007) linear-program test for complete/quasi-complete separation.
///
/// Encoding the response as signs `s_i = +1` if `y_i = 1` else `-1`, separation
/// exists iff some `beta` satisfies `s_i (x_i·beta) >= 0` for all `i` with strict
/// positivity somewhere. Maximizing `sum_i s_i (x_i·beta)` over the box
/// `beta_j in [-SEPARATION_BOX, SEPARATION_BOX]` gives a finite LP whose optimum is
/// `> SEPARATION_OBJ_TOL` exactly when such a direction exists (`beta = 0` is
/// always feasible, so the LP is never infeasible). The intercept participates as
/// an ordinary free variable.
///
/// Returns `(separated, beta)`. On a solver error the test reports "not separated"
/// with a zero direction, so a transient solver hiccup never forces a drop.
fn konis_separation_test(x_sub: &Array2<f64>, y: &Array1<f64>) -> (bool, Array1<f64>) {
    use microlp::{ComparisonOp, OptimizationDirection, Problem};

    let n = x_sub.nrows();
    let p = x_sub.ncols();
    if p == 0 {
        return (false, Array1::zeros(0));
    }

    // Response encoded as signs once; reused by the objective and every row's
    // separation constraint.
    let signs: Vec<f64> = (0..n)
        .map(|i| if y[i] > 0.5 { 1.0 } else { -1.0 })
        .collect();

    // Objective coefficient c_j = sum_i s_i x[i,j].
    let mut obj = vec![0.0f64; p];
    for i in 0..n {
        for j in 0..p {
            obj[j] += signs[i] * x_sub[[i, j]];
        }
    }

    let mut problem = Problem::new(OptimizationDirection::Maximize);
    let vars: Vec<_> = (0..p)
        .map(|j| problem.add_var(obj[j], (-SEPARATION_BOX, SEPARATION_BOX)))
        .collect();
    for i in 0..n {
        let terms: Vec<(microlp::Variable, f64)> = (0..p)
            .map(|j| (vars[j], signs[i] * x_sub[[i, j]]))
            .collect();
        problem.add_constraint(terms, ComparisonOp::Ge, 0.0);
    }

    let solved = match problem.solve() {
        Ok(solution) => {
            let beta = Array1::from_iter(vars.iter().map(|&v| solution.var_value(v)));
            Some((solution.objective(), beta))
        }
        Err(e) => {
            log::debug!("separation LP solve failed ({e}); treating as not separated");
            None
        }
    };
    interpret_separation_solution(solved, p)
}

/// Map a Konis LP outcome to `(separated, beta)`. Split from the solver call so
/// both arms are unit-testable without driving `microlp` to a particular state.
///
/// `solved` is `Some((objective, beta))` when the solver returned a solution and
/// `None` on solver error. A solver error is the fail-safe: report "not
/// separated" with a zero direction sized to `p`, so a transient solver hiccup
/// never forces a column drop. Separation requires the objective to be *strictly*
/// above [`SEPARATION_OBJ_TOL`].
fn interpret_separation_solution(
    solved: Option<(f64, Array1<f64>)>,
    p: usize,
) -> (bool, Array1<f64>) {
    match solved {
        Some((objective, beta)) => (objective > SEPARATION_OBJ_TOL, beta),
        None => (false, Array1::zeros(p)),
    }
}

/// Pick the local column index of `x_sub` to drop to break separation: the
/// non-intercept column loading most on the separating direction, scored by
/// `|beta_l| * ||x_sub_l||`. Ties drop the highest original column index.
///
/// `kept` maps local indices to original column indices and is ascending, so on a
/// score tie the later (higher-index) local column wins. Never returns 0
/// (intercept). Assumes `x_sub.ncols() >= 2`.
fn select_separation_victim(x_sub: &Array2<f64>, beta: &Array1<f64>, kept: &[usize]) -> usize {
    let p = x_sub.ncols();
    debug_assert!(
        p >= 2,
        "victim selection needs at least intercept + one column"
    );
    let score = |l: usize| beta[l].abs() * x_sub.column(l).dot(&x_sub.column(l)).sqrt();
    let mut best = 1usize;
    let mut best_score = score(1);
    for l in 2..p {
        let sc = score(l);
        if sc > best_score + SEP_SCORE_TIE_EPS
            || ((sc - best_score).abs() <= SEP_SCORE_TIE_EPS && kept[l] > kept[best])
        {
            best = l;
            best_score = sc;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray_linalg::SVD;

    /// The verdict a well-conditioned, cleanly-converged fit produces: no rescue,
    /// no relaxed acceptance, and a healthy `max p(1-p)`.
    const HEALTHY_VERDICT: NullFitVerdict = NullFitVerdict::Converged {
        max_weight: 0.25,
        rescue_used: false,
        near_optimum_accepted: false,
    };

    /// Build an `n x p` design with intercept in column 0 and the remaining
    /// columns filled by `fill(row, col)`.
    fn design(n: usize, p: usize, fill: impl Fn(usize, usize) -> f64) -> Array2<f64> {
        let mut x = Array2::<f64>::zeros((n, p));
        for i in 0..n {
            x[[i, 0]] = 1.0;
            for j in 1..p {
                x[[i, j]] = fill(i, j);
            }
        }
        x
    }

    /// Numerical rank of the norm-scaled Gram of `x`'s non-zero columns, computed
    /// independently via SVD to cross-check the pivoted-Cholesky kept count.
    fn scaled_gram_rank(x: &Array2<f64>) -> usize {
        let p = x.ncols();
        let norms: Vec<f64> = (0..p)
            .map(|j| x.column(j).dot(&x.column(j)).sqrt())
            .collect();
        let cols: Vec<usize> = (0..p).filter(|&j| norms[j] >= TINY_COLUMN_NORM).collect();
        let m = cols.len();
        let mut g = Array2::<f64>::zeros((m, m));
        for ai in 0..m {
            for aj in 0..m {
                g[[ai, aj]] = x.column(cols[ai]).dot(&x.column(cols[aj]))
                    / (norms[cols[ai]] * norms[cols[aj]]);
            }
        }
        let (_, sv, _) = g.svd(false, false).unwrap();
        let smax = sv.iter().cloned().fold(0.0f64, f64::max);
        sv.iter().filter(|&&s| s > RANK_REL_TOL * smax).count()
    }

    // ----- rank step -----

    #[test]
    fn full_rank_design_keeps_all_columns() {
        // intercept, linear ramp, alternating indicator — all independent.
        let x = design(20, 3, |i, j| match j {
            1 => i as f64,
            _ => (i % 2) as f64,
        });
        let (kept, dropped) = rank_select_columns(&x);
        assert_eq!(kept, vec![0, 1, 2]);
        assert!(dropped.is_empty());
        assert_eq!(kept.len(), scaled_gram_rank(&x));
    }

    #[test]
    fn exact_duplicate_drops_higher_index() {
        // column 4 is an exact copy of column 2.
        let x = design(24, 6, |i, j| match j {
            1 => i as f64,
            2 | 4 => (i % 3) as f64,
            3 => (i % 2) as f64,
            _ => ((i + 1) % 5) as f64,
        });
        let (kept, dropped) = rank_select_columns(&x);
        assert!(kept.contains(&2), "lower-index duplicate kept");
        assert!(dropped.contains(&4), "higher-index duplicate dropped");
        assert!(!dropped.contains(&0));
        assert_eq!(kept.len(), scaled_gram_rank(&x));
    }

    #[test]
    fn linear_combination_group_drops_highest_index() {
        // column 4 = 2*col1 + 3*col2 (dependent group {1,2,4}); highest index drops.
        let x = design(30, 5, |i, j| {
            let c1 = i as f64;
            let c2 = (i % 4) as f64;
            match j {
                1 => c1,
                2 => c2,
                3 => (i % 2) as f64,
                4 => 2.0 * c1 + 3.0 * c2,
                _ => 0.0,
            }
        });
        let (kept, dropped) = rank_select_columns(&x);
        assert!(kept.contains(&1) && kept.contains(&2));
        assert!(dropped.contains(&4));
        assert_eq!(kept.len(), scaled_gram_rank(&x));
    }

    #[test]
    fn intercept_kept_when_constant_covariate_is_collinear() {
        // column 3 is constant (== 2.0) and thus collinear with the intercept.
        // The intercept must be kept and the covariate dropped, never the reverse.
        let x = design(16, 4, |i, j| match j {
            1 => i as f64,
            2 => (i % 2) as f64,
            3 => 2.0,
            _ => 0.0,
        });
        let (kept, dropped) = rank_select_columns(&x);
        assert!(kept.contains(&0), "intercept kept");
        assert!(dropped.contains(&3), "constant covariate dropped");
    }

    #[test]
    fn scale_disparity_does_not_cause_false_drops() {
        // age, age^2, 0/1 indicator: genuinely independent despite ~10^3 scale gap.
        let x = design(40, 4, |i, j| {
            let age = 20.0 + (i % 60) as f64;
            match j {
                1 => age,
                2 => age * age,
                3 => (i % 2) as f64,
                _ => 0.0,
            }
        });
        let (kept, dropped) = rank_select_columns(&x);
        assert_eq!(
            kept,
            vec![0, 1, 2, 3],
            "no false drop under scale disparity"
        );
        assert!(dropped.is_empty());

        // Adding a true duplicate of age^2 at a higher index drops only the dup.
        let x2 = design(40, 5, |i, j| {
            let age = 20.0 + (i % 60) as f64;
            match j {
                1 => age,
                2 | 4 => age * age,
                3 => (i % 2) as f64,
                _ => 0.0,
            }
        });
        let (kept2, dropped2) = rank_select_columns(&x2);
        assert!(kept2.contains(&2) && dropped2.contains(&4));
    }

    #[test]
    fn zero_column_is_dropped() {
        let x = design(12, 3, |i, j| match j {
            1 => i as f64,
            _ => 0.0, // column 2 all zeros
        });
        let (kept, dropped) = rank_select_columns(&x);
        assert!(kept.contains(&0) && kept.contains(&1));
        assert_eq!(dropped, vec![2]);
    }

    // ----- separation step -----

    /// Perfectly separable: a single covariate whose sign determines y.
    fn separable_design() -> (Array2<f64>, Array1<f64>) {
        let n = 20;
        let x = design(n, 2, |i, _| i as f64 - (n as f64) / 2.0);
        let y = Array1::from_iter((0..n).map(|i| {
            if (i as f64) - (n as f64) / 2.0 > 0.0 {
                1.0
            } else {
                0.0
            }
        }));
        (x, y)
    }

    #[test]
    fn perfect_separation_is_detected_and_remediated() {
        let (x, y) = separable_design();
        let (sep, _) = konis_separation_test(&x, &y);
        assert!(sep, "LP should detect complete separation");

        let d = remediate(&x, &y, None);
        assert_eq!(d.reason, RemediationReason::Separation);
        assert!(
            d.dropped_columns.contains(&1),
            "separating covariate dropped"
        );
        assert_eq!(d.kept_columns, vec![0]);
        assert!(d.resolved);
    }

    #[test]
    fn non_separated_design_drops_nothing() {
        // Overlapping classes: y alternates regardless of the covariate.
        let n = 30;
        let x = design(n, 2, |i, _| i as f64);
        let y = Array1::from_iter((0..n).map(|i| (i % 2) as f64));
        let (sep, _) = konis_separation_test(&x, &y);
        assert!(!sep, "overlapping classes are not separable");

        let d = remediate(&x, &y, None);
        assert_eq!(d.reason, RemediationReason::None);
        assert!(d.dropped_columns.is_empty());
        assert!(d.resolved);
    }

    #[test]
    fn separation_victim_tiebreaks_to_higher_index() {
        // Two columns that each perfectly separate y; on equal loading the
        // higher original index is dropped.
        let n = 20;
        let x = design(n, 3, |i, j| {
            let v = i as f64 - (n as f64) / 2.0;
            match j {
                1 | 2 => v, // identical separating columns
                _ => 0.0,
            }
        });
        let y = Array1::from_iter((0..n).map(|i| {
            if (i as f64) - (n as f64) / 2.0 > 0.0 {
                1.0
            } else {
                0.0
            }
        }));
        let d = remediate(&x, &y, None);
        // Column 2 (higher index) should be among the dropped before column 1.
        assert!(d.dropped_columns.contains(&2));
    }

    #[test]
    fn separation_lp_handles_empty_design_without_panic() {
        let x = Array2::<f64>::zeros((5, 0));
        let y = Array1::from_iter((0..5).map(|i| (i % 2) as f64));
        let (sep, beta) = konis_separation_test(&x, &y);
        assert!(!sep);
        assert_eq!(beta.len(), 0);
    }

    #[test]
    fn separation_solver_error_is_failsafe_not_separated() {
        // `None` models a solver error. The fail-safe must report not-separated
        // with a zero direction sized to `p`, so a transient solver hiccup never
        // forces a column drop. (The real `Err` arm logs and returns `None`; this
        // covers the decision the fail-safe makes.)
        let (sep, beta) = interpret_separation_solution(None, 3);
        assert!(!sep, "solver error must be treated as not separated");
        assert_eq!(beta, Array1::<f64>::zeros(3));
    }

    #[test]
    fn separation_solution_above_tol_is_separated() {
        let beta = ndarray::array![1.0, -0.5];
        let (sep, out) = interpret_separation_solution(Some((1.0, beta.clone())), 2);
        assert!(sep, "objective above tolerance is separation");
        assert_eq!(
            out, beta,
            "the solved direction is passed through unchanged"
        );
    }

    #[test]
    fn separation_objective_at_tol_is_not_separated() {
        // The threshold is strict `>`, so an objective exactly at the tolerance
        // is NOT separation. Guards against a `>=` regression.
        let (sep, _) =
            interpret_separation_solution(Some((SEPARATION_OBJ_TOL, Array1::zeros(2))), 2);
        assert!(!sep, "objective == tolerance must not count as separated");
    }

    #[test]
    fn quasi_complete_separation_is_detected_and_distinguished_from_overlap() {
        // Quasi-complete separation (Albert & Anderson): a binary covariate whose
        // "1" level perfectly predicts y=1 while its "0" level carries both
        // classes. The MLE does not exist, yet this is NOT complete separation —
        // the z=0 rows overlap. The Konis LP must still flag it.
        let n = 24;
        let half = n / 2;
        let quasi_x = design(n, 2, |i, _| if i >= half { 1.0 } else { 0.0 });
        // z=1 (i>=half): all y=1. z=0 (i<half): alternating (genuine overlap).
        let quasi_y =
            Array1::from_iter((0..n).map(|i| if i >= half { 1.0 } else { (i % 2) as f64 }));
        let (sep, _) = konis_separation_test(&quasi_x, &quasi_y);
        assert!(sep, "quasi-complete separation must be detected");

        // Remediation drops the offending covariate and the residual is clean.
        let d = remediate(&quasi_x, &quasi_y, None);
        assert_eq!(d.reason, RemediationReason::Separation);
        assert_eq!(d.dropped_columns, vec![1]);
        assert_eq!(d.kept_columns, vec![0]);
        assert!(d.resolved);
        let cleaned = quasi_x.select(Axis(1), &d.kept_columns);
        let (still_sep, _) = konis_separation_test(&cleaned, &quasi_y);
        assert!(!still_sep, "intercept-only design cannot be separated");

        // Falsifiable control: the SAME covariate, but overlapping in BOTH levels.
        // No separating direction exists, so the LP must report not-separated and
        // remediation must drop nothing. If SEPARATION_OBJ_TOL were too loose this
        // overlap case would false-positive and the assertion would fail.
        let overlap_y = Array1::from_iter((0..n).map(|i| (i % 2) as f64));
        let (overlap_sep, _) = konis_separation_test(&quasi_x, &overlap_y);
        assert!(!overlap_sep, "fully-overlapping classes are not separable");
        let d_overlap = remediate(&quasi_x, &overlap_y, None);
        assert_eq!(d_overlap.reason, RemediationReason::None);
        assert!(d_overlap.dropped_columns.is_empty());
    }

    // ----- combined rank + separation -----

    #[test]
    fn combined_rank_and_separation_reports_separation_precedence() {
        // Triggers BOTH phases: columns 1 and 2 are exact duplicates
        // (rank-deficient), and column 4 perfectly separates y while columns 1
        // and 3 do not. Phase 1 must drop the duplicate (col 2); phase 2 must
        // then drop the separator (col 4). Because separation remediation
        // occurred, `reason` must report Separation, not RankDeficiency.
        let n = 24;
        let x = design(n, 5, |i, j| match j {
            1 | 2 => (i % 5) as f64, // exact duplicate pair (rank-deficient)
            3 => (i % 2) as f64,     // independent, non-separating
            4 => i as f64 - 12.0,    // separates y by sign
            _ => 0.0,
        });
        let y = Array1::from_iter((0..n).map(|i| ((i as f64 - 12.0) > 0.0) as i32 as f64));

        // Phase 1 in isolation attributes the duplicate to rank, dropping the
        // higher index (2) and keeping the lower (1).
        let (rk_kept, rk_dropped) = rank_select_columns(&x);
        assert_eq!(rk_dropped, vec![2], "rank phase drops only the duplicate");
        // The rank survivor is still separated, so phase 2 genuinely fires — this
        // guards against the test passing even if separation handling were a no-op.
        let survivor = x.select(Axis(1), &rk_kept);
        let (survivor_sep, _) = konis_separation_test(&survivor, &y);
        assert!(survivor_sep, "rank survivor must still be separated");

        let d = remediate(&x, &y, None);
        assert_eq!(
            d.reason,
            RemediationReason::Separation,
            "separation must take precedence over rank in the reported reason"
        );
        assert_eq!(
            d.dropped_columns,
            vec![2, 4],
            "both the rank duplicate and the separator are dropped"
        );
        assert_eq!(d.kept_columns, vec![0, 1, 3]);
        assert!(d.resolved);
        // The remediated design must actually be clean — falsifies a wrong victim
        // choice that left separation in place.
        let cleaned = x.select(Axis(1), &d.kept_columns);
        let (cleaned_sep, _) = konis_separation_test(&cleaned, &y);
        assert!(
            !cleaned_sep,
            "remediated design must no longer be separated"
        );
    }

    #[test]
    fn remediate_reports_rank_deficiency_when_only_rank_drops() {
        // Rank-deficient but NOT separated: column 2 exactly duplicates column 1
        // (the ramp), and `{intercept, ramp}` cannot separate an alternating y
        // (a monotone covariate has no sign-alternating linear function). So
        // phase 1 drops the duplicate and phase 2 fires no drop. This is the
        // only route to a `RankDeficiency` reason through the public `remediate`
        // API — the rank step is otherwise exercised only via the lower-level
        // `rank_select_columns`.
        let n = 30;
        let x = design(n, 3, |i, j| match j {
            1 | 2 => i as f64, // column 2 duplicates column 1 (rank-deficient)
            _ => 0.0,
        });
        let y = Array1::from_iter((0..n).map(|i| (i % 2) as f64));

        // Guard: the rank survivor must be unseparated, so the reported reason
        // can only come from the rank step (not a silent phase-2 drop).
        let (rk_kept, rk_dropped) = rank_select_columns(&x);
        assert_eq!(rk_dropped, vec![2], "rank phase drops only the duplicate");
        let survivor = x.select(Axis(1), &rk_kept);
        let (survivor_sep, _) = konis_separation_test(&survivor, &y);
        assert!(!survivor_sep, "rank survivor must not be separated");

        let d = remediate(&x, &y, None);
        assert_eq!(
            d.reason,
            RemediationReason::RankDeficiency,
            "rank-only remediation must report RankDeficiency"
        );
        assert_eq!(d.dropped_columns, vec![2]);
        assert_eq!(d.kept_columns, vec![0, 1]);
        assert!(d.resolved);
    }

    // ----- low contrast -----

    /// Alternating binary response with both classes well represented, so a
    /// drop can only come from the column rule and not from separation.
    fn balanced_response(n: usize) -> Array1<f64> {
        Array1::from_iter((0..n).map(|i| (i % 2) as f64))
    }

    #[test]
    fn low_contrast_drops_a_constant_non_intercept_column_and_keeps_the_intercept() {
        let n = 24;
        let x = design(n, 3, |i, j| match j {
            1 => i as f64,
            _ => 2.0,
        });
        let dropped = low_contrast_columns(&x);
        assert_eq!(dropped, vec![2]);
        assert!(!dropped.contains(&0), "the intercept is never a level drop");

        let y = balanced_response(n);
        let d = remediate(&x, &y, None);
        assert_eq!(d.reason, RemediationReason::LowContrast);
        assert_eq!(d.dropped_columns, vec![2]);
        assert!(d.kept_columns.contains(&0));
        assert!(d.resolved);
    }

    #[test]
    fn low_contrast_drops_a_binary_column_with_one_one_and_keeps_two() {
        let n = 24;
        let one = design(n, 2, |i, _| if i == 0 { 1.0 } else { 0.0 });
        assert_eq!(low_contrast_columns(&one), vec![1]);

        let two = design(n, 2, |i, _| if i < 2 { 1.0 } else { 0.0 });
        assert!(
            low_contrast_columns(&two).is_empty(),
            "a minority level seen twice is not low contrast"
        );

        let y = balanced_response(n);
        let dropped = remediate(&one, &y, None);
        assert_eq!(dropped.reason, RemediationReason::LowContrast);
        assert_eq!(dropped.dropped_columns, vec![1]);
        assert_eq!(dropped.kept_columns, vec![0]);

        let kept = remediate(&two, &y, None);
        assert_eq!(kept.reason, RemediationReason::None);
        assert!(kept.dropped_columns.is_empty());
    }

    #[test]
    fn low_contrast_keeps_a_continuous_column_with_a_unique_value() {
        // Every finite value is unique. A rare continuous value is not a
        // level, so the column stays for the rank phase.
        let n = 16;
        let x = design(n, 2, |i, _| i as f64 + 0.1);
        assert!(
            low_contrast_columns(&x).is_empty(),
            "an all-unique continuous column is not low contrast"
        );

        let y = balanced_response(n);
        let d = remediate(&x, &y, None);
        assert_eq!(d.reason, RemediationReason::None);
        assert_eq!(d.kept_columns, vec![0, 1]);
    }

    #[test]
    fn low_contrast_skips_a_column_with_a_non_finite_cell() {
        let n = 12;
        let x = design(n, 2, |i, _| if i == 0 { f64::NAN } else { 0.0 });
        assert!(
            low_contrast_columns(&x).is_empty(),
            "a non-finite cell is not a level; the cohort builder already excludes that row"
        );
    }

    #[test]
    fn rank_select_columns_keeps_a_singleton_level_full_rank_column() {
        let n = 24;
        let x = design(n, 2, |i, _| if i == 0 { 1.0 } else { 0.0 });
        let (kept, dropped) = rank_select_columns(&x);
        assert_eq!(kept, vec![0, 1]);
        assert!(dropped.is_empty());
    }

    #[test]
    fn combined_low_contrast_and_duplicate_drops_both_with_low_contrast_reason() {
        // Column 1 is a singleton 0/1 level. Column 3 duplicates the ramp in
        // column 2. No column separates an alternating response, so the
        // reported reason is low contrast, not rank and not separation.
        let n = 30;
        let x = design(n, 4, |i, j| match j {
            1 => {
                if i == 0 {
                    1.0
                } else {
                    0.0
                }
            }
            2 | 3 => i as f64,
            _ => 0.0,
        });
        let y = balanced_response(n);
        // The singleton level quasi-separates the full design. After it is
        // dropped, the duplicate ramp does not, so the separation phase must
        // not be what reports the reason.
        let without_singleton = x.select(Axis(1), &[0, 2, 3]);
        let (sep, _) = konis_separation_test(&without_singleton, &y);
        assert!(!sep, "the rank-only remainder must not also separate");

        let d = remediate(&x, &y, None);
        assert_eq!(d.reason, RemediationReason::LowContrast);
        assert_eq!(d.dropped_columns, vec![1, 3]);
        assert_eq!(d.kept_columns, vec![0, 2]);
        assert!(d.resolved);
    }

    #[test]
    fn combined_low_contrast_and_separation_reports_separation() {
        // Column 1 is a singleton level. Column 2 perfectly separates y.
        // Separation outranks low contrast; both columns are dropped.
        let n = 24;
        let x = design(n, 3, |i, j| match j {
            1 => {
                if i == 0 {
                    1.0
                } else {
                    0.0
                }
            }
            2 => i as f64 - 12.0,
            _ => 0.0,
        });
        let y = Array1::from_iter((0..n).map(|i| ((i as f64 - 12.0) > 0.0) as i32 as f64));
        let d = remediate(&x, &y, None);
        assert_eq!(d.reason, RemediationReason::Separation);
        assert_eq!(d.dropped_columns, vec![1, 2]);
        assert_eq!(d.kept_columns, vec![0]);
        assert!(d.resolved);
    }

    #[test]
    fn screen_binary_design_records_low_contrast_on_an_otherwise_healthy_reduction() {
        let n = 40;
        let x = design(n, 3, |i, j| match j {
            1 => i as f64,
            _ => {
                if i == 0 {
                    1.0
                } else {
                    0.0
                }
            }
        });
        let y = balanced_response(n);
        let screen = screen_binary_design(&x, &y, None, |reduced| {
            let fit = crate::logistic::logistic_irls(reduced.view(), y.view(), None);
            classify(reduced, &y, logistic_fit_verdict(&fit))
        });
        assert_eq!(screen.low_contrast_dropped, vec![2]);
        assert_eq!(screen.classification, None);
        assert_eq!(screen.design.reason, RemediationReason::LowContrast);
        assert_eq!(screen.design.dropped_columns, vec![2]);
        assert_eq!(screen.design.kept_columns, vec![0, 1]);
        assert!(screen.design.resolved);
    }

    #[test]
    fn screen_binary_design_keeps_separation_when_it_also_fires() {
        let n = 24;
        let x = design(n, 3, |i, j| match j {
            1 => {
                if i == 0 {
                    1.0
                } else {
                    0.0
                }
            }
            2 => i as f64 - 12.0,
            _ => 0.0,
        });
        let y = Array1::from_iter((0..n).map(|i| ((i as f64 - 12.0) > 0.0) as i32 as f64));
        // PerfectSeparation is remediable, so rank and separation still run.
        // A detect-only kind such as NonConvergence must not reach this LP.
        let screen = screen_binary_design(&x, &y, None, |_reduced| {
            Some(PreflightFailureKind::PerfectSeparation)
        });
        assert_eq!(screen.low_contrast_dropped, vec![1]);
        assert_eq!(
            screen.classification,
            Some(PreflightFailureKind::PerfectSeparation)
        );
        assert_eq!(screen.design.reason, RemediationReason::Separation);
        assert_eq!(screen.design.dropped_columns, vec![1, 2]);
    }

    #[test]
    fn screen_binary_design_unhealthy_classifier_still_runs_rank_after_low_contrast() {
        // The classifier names a pathology, so rank and separation run on the
        // reduced design. The duplicate ramp is dropped there; the singleton
        // was already removed. Separation does not fire, so low contrast wins
        // the reason.
        let n = 30;
        let x = design(n, 4, |i, j| match j {
            1 => {
                if i == 0 {
                    1.0
                } else {
                    0.0
                }
            }
            2 | 3 => i as f64,
            _ => 0.0,
        });
        let y = balanced_response(n);
        let screen = screen_binary_design(&x, &y, None, |_reduced| {
            Some(PreflightFailureKind::RankDeficient)
        });
        assert_eq!(
            screen.classification,
            Some(PreflightFailureKind::RankDeficient)
        );
        assert_eq!(screen.low_contrast_dropped, vec![1]);
        assert_eq!(screen.design.reason, RemediationReason::LowContrast);
        assert_eq!(screen.design.dropped_columns, vec![1, 3]);
        assert_eq!(screen.design.kept_columns, vec![0, 2]);
        assert!(screen.design.resolved);
    }

    #[test]
    fn screen_binary_design_distinguishes_a_healthy_design_that_dropped_nothing() {
        let n = 30;
        let x = design(n, 2, |i, _| i as f64);
        let y = balanced_response(n);
        let screen = screen_binary_design(&x, &y, None, |reduced| {
            let fit = crate::logistic::logistic_irls(reduced.view(), y.view(), None);
            classify(reduced, &y, logistic_fit_verdict(&fit))
        });
        assert!(screen.low_contrast_dropped.is_empty());
        assert_eq!(screen.classification, None);
        assert_eq!(screen.design.reason, RemediationReason::None);
        assert!(screen.design.dropped_columns.is_empty());
        assert_eq!(screen.design.kept_columns, vec![0, 1]);
    }

    #[test]
    fn screen_binary_design_healthy_classifier_skips_rank_and_separation() {
        // A healthy classifier must keep every column phase 0 retained, even
        // when a later rank or separation phase would have dropped one. The
        // duplicate ramp is linearly dependent; it stays because the reduced
        // design was classified healthy.
        let n = 30;
        let x = design(n, 4, |i, j| match j {
            1 => {
                if i == 0 {
                    1.0
                } else {
                    0.0
                }
            }
            2 | 3 => i as f64,
            _ => 0.0,
        });
        let y = balanced_response(n);
        let screen = screen_binary_design(&x, &y, None, |_reduced| None);
        assert_eq!(screen.classification, None);
        assert_eq!(screen.low_contrast_dropped, vec![1]);
        assert_eq!(screen.design.reason, RemediationReason::LowContrast);
        assert_eq!(screen.design.kept_columns, vec![0, 2, 3]);
        assert_eq!(screen.design.dropped_columns, vec![1]);
        assert!(screen.design.resolved);

        // Nothing dropped, and the classifier says healthy: identity, including
        // the duplicate column that rank selection would drop.
        let duplicate_only = design(n, 3, |i, j| if j == 0 { 0.0 } else { i as f64 });
        let untouched = screen_binary_design(&duplicate_only, &y, None, |_reduced| None);
        assert!(untouched.low_contrast_dropped.is_empty());
        assert_eq!(untouched.classification, None);
        assert_eq!(untouched.design.reason, RemediationReason::None);
        assert_eq!(untouched.design.kept_columns, vec![0, 1, 2]);
        assert!(untouched.design.dropped_columns.is_empty());
        assert!(untouched.design.resolved);
    }

    #[test]
    fn screen_binary_design_detect_only_skips_rank_and_separation() {
        // InsufficientSamples is not fixed by dropping columns. Phase 0 still
        // removes the singleton; the duplicate ramp that rank would drop stays.
        let n = 30;
        let x = design(n, 4, |i, j| match j {
            1 => {
                if i == 0 {
                    1.0
                } else {
                    0.0
                }
            }
            2 | 3 => i as f64,
            _ => 0.0,
        });
        let y = balanced_response(n);
        let screen = screen_binary_design(&x, &y, None, |_reduced| {
            Some(PreflightFailureKind::InsufficientSamples)
        });
        assert_eq!(
            screen.classification,
            Some(PreflightFailureKind::InsufficientSamples)
        );
        assert_eq!(screen.low_contrast_dropped, vec![1]);
        assert_eq!(screen.design.reason, RemediationReason::LowContrast);
        assert_eq!(screen.design.dropped_columns, vec![1]);
        assert_eq!(screen.design.kept_columns, vec![0, 2, 3]);
        assert!(screen.design.resolved);

        let duplicate_only = design(n, 3, |i, j| if j == 0 { 0.0 } else { i as f64 });
        let untouched = screen_binary_design(&duplicate_only, &y, None, |_reduced| {
            Some(PreflightFailureKind::InsufficientSamples)
        });
        assert!(untouched.low_contrast_dropped.is_empty());
        assert_eq!(
            untouched.classification,
            Some(PreflightFailureKind::InsufficientSamples)
        );
        assert_eq!(untouched.design.reason, RemediationReason::None);
        assert_eq!(untouched.design.kept_columns, vec![0, 1, 2]);
        assert!(untouched.design.dropped_columns.is_empty());
        assert!(untouched.design.resolved);
    }

    #[test]
    fn remediate_on_empty_design_returns_resolved_identity() {
        // A zero-column design exercises the `ncols == 0` early return and its
        // `identity(0)` construction. The intercept invariant is vacuous here
        // (there is no column 0), so this must yield a valid, resolved,
        // empty design rather than panicking.
        let x = Array2::<f64>::zeros((5, 0));
        let y = Array1::from_iter((0..5).map(|i| (i % 2) as f64));
        let d = remediate(&x, &y, None);
        assert_eq!(d.reason, RemediationReason::None);
        assert!(d.kept_columns.is_empty());
        assert!(d.dropped_columns.is_empty());
        assert!(d.resolved);
    }

    // ----- classify -----

    #[test]
    fn failure_kind_serde_names_are_unique_and_snake_case() {
        let all = [
            PreflightFailureKind::RankDeficient,
            PreflightFailureKind::PerfectSeparation,
            PreflightFailureKind::QuasiSeparation,
            PreflightFailureKind::ConstantResponse,
            PreflightFailureKind::NonConvergence,
            PreflightFailureKind::InsufficientSamples,
            PreflightFailureKind::LowContrast,
        ];
        let mut seen = std::collections::HashSet::new();
        for kind in all {
            let name = kind.serde_name();
            assert!(!name.is_empty(), "{kind:?} has an empty serde_name");
            assert!(
                name.chars().all(|c| c.is_ascii_lowercase() || c == '_'),
                "{kind:?} serde_name `{name}` is not snake_case"
            );
            assert!(seen.insert(name), "duplicate serde_name `{name}`");
        }
        // Pin the two most operationally meaningful names so the metadata
        // contract is stable for downstream consumers.
        assert_eq!(
            PreflightFailureKind::PerfectSeparation.serde_name(),
            "perfect_separation"
        );
        assert_eq!(
            PreflightFailureKind::RankDeficient.serde_name(),
            "rank_deficient"
        );
        assert_eq!(
            PreflightFailureKind::LowContrast.serde_name(),
            "low_contrast"
        );
    }

    /// Every non-converged verdict maps to exactly one pathology, with no
    /// reference to any fitter's error type. The consumer-side exhaustive `match`
    /// into `NullFitVerdict` is what keeps a new fitter error from silently
    /// bypassing this table.
    #[test]
    fn classify_maps_each_verdict_arm() {
        let n = 100;
        let x = design(n, 3, |i, _| (i % 2) as f64);
        let y = Array1::from_iter((0..n).map(|i| (i % 2) as f64));
        let cases = [
            (
                NullFitVerdict::Singular,
                PreflightFailureKind::RankDeficient,
            ),
            (
                NullFitVerdict::Separated,
                PreflightFailureKind::PerfectSeparation,
            ),
            (
                NullFitVerdict::NonConvergent,
                PreflightFailureKind::NonConvergence,
            ),
            (
                NullFitVerdict::ConstantResponse,
                PreflightFailureKind::ConstantResponse,
            ),
            (
                NullFitVerdict::Malformed,
                PreflightFailureKind::InsufficientSamples,
            ),
            (
                NullFitVerdict::Degenerate,
                PreflightFailureKind::QuasiSeparation,
            ),
        ];
        for (verdict, expected) in cases {
            assert_eq!(classify(&x, &y, verdict), Some(expected), "{verdict:?}");
        }
        // The converged arm is the only one that can yield a healthy `None`, and
        // it does so only when no degeneracy signal is set.
        assert_eq!(classify(&x, &y, HEALTHY_VERDICT), None);
    }

    #[test]
    fn is_remediable_matches_taxonomy() {
        // The remediable set is exactly the geometric pathologies a column drop
        // can resolve. This is the contract `preflight_decision` branches on:
        // remediable -> attempt remediate(); otherwise skip. Exhaustive so adding
        // a kind forces a deliberate classification here.
        use PreflightFailureKind::*;
        for k in [
            RankDeficient,
            PerfectSeparation,
            QuasiSeparation,
            LowContrast,
        ] {
            assert!(k.is_remediable(), "{} must be remediable", k.serde_name());
        }
        for k in [ConstantResponse, NonConvergence, InsufficientSamples] {
            assert!(!k.is_remediable(), "{} must be detect-only", k.serde_name());
        }
    }

    #[test]
    fn classify_flags_quasi_separation_from_diagnostics() {
        let n = 400;
        let x = design(n, 3, |i, j| match j {
            1 => (i as f64) / (n as f64),
            _ => (i % 2) as f64,
        });
        let y = Array1::from_iter((0..n).map(|i| (((i * 7 + 3) % 5) < 3) as i32 as f64));

        // Each degeneracy signal alone marks a converged fit as quasi-separated.
        for verdict in [
            NullFitVerdict::Converged {
                max_weight: 0.25,
                rescue_used: true,
                near_optimum_accepted: false,
            },
            NullFitVerdict::Converged {
                max_weight: 0.25,
                rescue_used: false,
                near_optimum_accepted: true,
            },
            NullFitVerdict::Converged {
                max_weight: 1e-6,
                rescue_used: false,
                near_optimum_accepted: false,
            },
        ] {
            assert_eq!(
                classify(&x, &y, verdict),
                Some(PreflightFailureKind::QuasiSeparation),
                "{verdict:?}"
            );
        }
    }

    #[test]
    fn classify_returns_none_for_healthy_fit() {
        let n = 400;
        let x = design(n, 3, |i, j| match j {
            1 => (i as f64) / (n as f64),
            _ => (i % 2) as f64,
        });
        let y = Array1::from_iter((0..n).map(|i| (((i * 7 + 3) % 5) < 3) as i32 as f64));
        assert_eq!(classify(&x, &y, HEALTHY_VERDICT), None);
    }

    #[test]
    fn classify_reports_insufficient_samples_before_fit() {
        // n far below 2*ncols: insufficient regardless of a healthy verdict.
        let x = design(4, 3, |i, _| i as f64);
        let y = Array1::from_iter((0..4).map(|i| (i % 2) as f64));
        assert_eq!(
            classify(&x, &y, HEALTHY_VERDICT),
            Some(PreflightFailureKind::InsufficientSamples)
        );
    }

    #[test]
    fn classify_flags_insufficient_minority_events_even_with_a_healthy_fit() {
        // n is comfortably above 2*ncov, so the sample-count arm cannot fire; the
        // only thing that can flag this is the minority-event arm
        // (n_minority < ncov). A *healthy* verdict is passed to prove the guard
        // short-circuits before the verdict is ever inspected.
        let ncov = 3;
        let n = 20; // n >= 2*ncov, so the n < 2*ncov arm is inactive
        let x = design(n, ncov, |i, _| i as f64);

        // 2 minority events < ncov=3 -> InsufficientSamples despite a healthy fit.
        let y_two = Array1::from_iter((0..n).map(|i| (i < 2) as i32 as f64));
        assert_eq!(
            y_two.iter().filter(|&&v| v > 0.5).count(),
            2,
            "fixture must have exactly 2 minority events"
        );
        assert_eq!(
            classify(&x, &y_two, HEALTHY_VERDICT),
            Some(PreflightFailureKind::InsufficientSamples),
        );

        // Boundary: exactly ncov minority events is NOT insufficient (the guard is
        // strict `<`, not `<=`). Adequacy now passes, so the healthy fit -> None.
        // A regression to `<=` would flag this and fail the assertion.
        let y_three = Array1::from_iter((0..n).map(|i| (i < 3) as i32 as f64));
        assert_eq!(
            y_three.iter().filter(|&&v| v > 0.5).count(),
            3,
            "fixture must have exactly ncov minority events"
        );
        assert_eq!(
            classify(&x, &y_three, HEALTHY_VERDICT),
            None,
            "exactly ncov minority events must pass the strict `<` threshold"
        );
    }

    // ----- invariants & determinism -----

    #[test]
    fn design_invariants_hold_across_cases() {
        let cases: Vec<(Array2<f64>, Array1<f64>)> = vec![separable_design(), {
            let x = design(24, 6, |i, j| match j {
                1 => i as f64,
                2 | 4 => (i % 3) as f64,
                3 => (i % 2) as f64,
                _ => ((i + 1) % 5) as f64,
            });
            let y = Array1::from_iter((0..24).map(|i| (i % 2) as f64));
            (x, y)
        }];
        for (x, y) in cases {
            let d = remediate(&x, &y, None);
            let ncols = x.ncols();
            assert_eq!(d.kept_columns[0], 0, "intercept always kept");
            assert!(!d.dropped_columns.contains(&0));
            assert_eq!(d.kept_columns.len() + d.dropped_columns.len(), ncols);
            assert!(d.kept_columns.windows(2).all(|w| w[0] < w[1]));
            assert!(d.dropped_columns.windows(2).all(|w| w[0] < w[1]));
            // disjoint
            for c in &d.dropped_columns {
                assert!(!d.kept_columns.contains(c));
            }
        }
    }

    #[test]
    fn remediate_is_deterministic_over_many_runs() {
        let designs: Vec<(Array2<f64>, Array1<f64>)> = vec![separable_design(), {
            let x = design(30, 5, |i, j| {
                let c1 = i as f64;
                let c2 = (i % 4) as f64;
                match j {
                    1 => c1,
                    2 => c2,
                    3 => (i % 2) as f64,
                    4 => 2.0 * c1 + 3.0 * c2,
                    _ => 0.0,
                }
            });
            let y = Array1::from_iter((0..30).map(|i| (i % 2) as f64));
            (x, y)
        }];
        for (x, y) in &designs {
            let first = remediate(x, y, None);
            for _ in 0..100 {
                assert_eq!(remediate(x, y, None), first);
            }
        }
    }

    #[test]
    fn unrescuable_design_reports_unresolved() {
        // Block design: `blocks` non-intercept columns with disjoint support, so
        // they are orthogonal (full rank, none dropped by the rank step) and each
        // perfectly separates its own block of rows. Dropping a column only de-
        // separates that one block, so removing separation needs every block
        // dropped. With more blocks than the drop budget, separation survives the
        // cap and the design is reported unresolved. (Dropping to intercept-only
        // would always resolve separation, so the budget is the only way to get
        // here.)
        let blocks = SEP_DROP_HARD_CAP + 2; // more separating columns than the cap
        let rows_per_block = 4;
        let n = blocks * rows_per_block;
        let p = blocks + 1; // + intercept
        let block_of = |i: usize| i / rows_per_block;
        // Two cases / two controls per block; balanced and >= 1 minority event.
        let y = Array1::from_iter((0..n).map(|i| ((i % rows_per_block) < 2) as i32 as f64));
        let sgn = |i: usize| if y[i] > 0.5 { 1.0 } else { -1.0 };
        let x = design(n, p, |i, j| {
            if block_of(i) + 1 == j {
                sgn(i) // encodes y on this block only; 0 elsewhere
            } else {
                0.0
            }
        });

        let d = remediate(&x, &y, None);
        assert!(!d.resolved, "still separated after the drop budget");
        assert_eq!(d.reason, RemediationReason::Separation);
        assert!(
            d.kept_columns.len() > 1,
            "did not collapse to intercept-only"
        );
        assert!(
            d.kept_columns != (0..p).collect::<Vec<_>>(),
            "drops were attempted, not reset to all-kept"
        );
    }
}
