//! Per-response covariate screening (flag-gated).
//!
//! The covariate matrix is loaded once per run, but whether the design `[1,
//! cov]` is fittable depends on which samples enter the fit, and separation
//! additionally depends on `y`. So screening is decided per response column
//! over the cohort where the covariates are valid and that response is
//! non-missing — deliberately wider than any single pair's complete-case cohort
//! (predictor missingness is not applied), mirroring GWAS's phenotype-level
//! mask, so all predictors against that response share one decision.
//!
//! The numeric work belongs to `empiroar_regression::covariate_preflight`; this
//! module owns only the cohort assembly, the quantitative/binary dispatch, and
//! the master-column bookkeeping the fit path needs.

use empiroar_regression::covariate_preflight::{
    low_contrast_columns, rank_select_columns, remediate, EffectiveCovariateDesign,
    RemediationOutcome, RemediationReason,
};
use ndarray::{Array1, Array2};

use crate::pheno_assoc::metadata::PhenoAssocCovariateRemediation;
use crate::pheno_assoc::model::ModelKind;
use crate::pheno_assoc::streaming::TypedColumn;

/// What screening decided for one response column: which master covariate
/// columns survive, and (for reporting) which were dropped and why.
///
/// `kept` indexes the master covariate matrix (no intercept), so the fit path
/// can slice columns without knowing anything about the design convention the
/// preflight engine uses internally.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ScreenedCovariates {
    kept: Vec<usize>,
    dropped: Vec<usize>,
    reason: RemediationReason,
    outcome: RemediationOutcome,
}

impl ScreenedCovariates {
    /// Every covariate column kept — the flag-off decision and the decision for
    /// a healthy design.
    pub(crate) fn all(n_covariates: usize) -> Self {
        Self {
            kept: (0..n_covariates).collect(),
            dropped: Vec::new(),
            reason: RemediationReason::None,
            outcome: RemediationOutcome::Remediated,
        }
    }

    /// Master covariate column indices to fit, ascending.
    #[inline]
    pub(crate) fn kept(&self) -> &[usize] {
        &self.kept
    }

    /// Master covariate column indices dropped, ascending. Empty when nothing
    /// was screened out.
    #[inline]
    pub(crate) fn dropped(&self) -> &[usize] {
        &self.dropped
    }

    /// Whether this decision changes the design at all. Callers use this to
    /// skip both logging and metadata for an untouched response.
    #[inline]
    pub(crate) fn dropped_anything(&self) -> bool {
        !self.dropped.is_empty()
    }

    /// Stable snake_case reason name for run metadata.
    pub(crate) fn reason_name(&self) -> &'static str {
        match self.reason {
            RemediationReason::None => "none",
            RemediationReason::RankDeficiency => "rank_deficiency",
            RemediationReason::LowContrast => "low_contrast",
            RemediationReason::Separation => "separation",
        }
    }

    /// Stable snake_case outcome name for run metadata.
    pub(crate) fn outcome_name(&self) -> &'static str {
        self.outcome.serde_name()
    }

    /// Project an engine design (over `[1, cov]`, intercept at column 0) onto
    /// master covariate indices by shifting off the intercept.
    ///
    /// The engine pins the intercept as column 0 and never drops it, so every
    /// index in either list is `>= 1` and maps to `index - 1`.
    fn from_design(design: EffectiveCovariateDesign) -> Self {
        let outcome = if design.resolved {
            RemediationOutcome::Remediated
        } else {
            RemediationOutcome::Unrescuable
        };
        Self {
            kept: shift_off_intercept(&design.kept_columns),
            dropped: shift_off_intercept(&design.dropped_columns),
            reason: design.reason,
            outcome,
        }
    }

    /// Quantitative decision: low contrast, then rank. Separation never runs,
    /// so a singleton-level drop is not reported as rank deficiency. Dropping
    /// the named columns restores a fittable design by construction.
    fn from_quantitative_selection(
        kept: &[usize],
        dropped: &[usize],
        low_contrast_dropped: &[usize],
    ) -> Self {
        let reason = if low_contrast_dropped.is_empty() && dropped.is_empty() {
            RemediationReason::None
        } else if !low_contrast_dropped.is_empty() {
            RemediationReason::LowContrast
        } else {
            RemediationReason::RankDeficiency
        };
        Self {
            kept: shift_off_intercept(kept),
            dropped: shift_off_intercept(dropped),
            reason,
            outcome: RemediationOutcome::Remediated,
        }
    }
}

/// Map design-matrix columns (intercept at 0) to master covariate indices.
/// The intercept is never dropped nor meaningful as a covariate, so it is
/// filtered out rather than underflowing.
fn shift_off_intercept(columns: &[usize]) -> Vec<usize> {
    columns.iter().filter_map(|&c| c.checked_sub(1)).collect()
}

/// Screen the covariate design for one response column.
///
/// The cohort is `covariate_valid & !response_missing`. A quantitative response
/// drops a singleton level, then runs the rank-revealing phase: the separation
/// test (Konis LP) needs a binary `y`, so it is meaningless for OLS. A binary
/// response runs the full `remediate` (low contrast, then rank, then
/// separation), the same path GWAS uses.
///
/// Returns [`ScreenedCovariates::all`] whenever there is nothing to screen (no
/// covariates, or a cohort too small to say anything), so the caller has one
/// unconditional code path.
pub(crate) fn screen_covariates_for_response(
    covariates: &Array2<f64>,
    covariate_valid: &[bool],
    response: &Array1<f64>,
    response_missing: &[bool],
    model_kind: ModelKind,
) -> ScreenedCovariates {
    let n_covariates = covariates.ncols();
    if n_covariates == 0 {
        return ScreenedCovariates::all(0);
    }

    let cohort: Vec<usize> = (0..covariate_valid.len())
        .filter(|&i| covariate_valid[i] && !response_missing[i])
        .collect();
    // With no more rows than design columns the geometry is uninformative: any
    // design is trivially rank deficient, so screening would drop columns for a
    // reason that has nothing to do with the covariates. Leave it to the
    // per-pair min-samples gate.
    if cohort.len() <= n_covariates + 1 {
        return ScreenedCovariates::all(n_covariates);
    }

    let (x, y) = build_design(covariates, response, &cohort);
    match model_kind {
        // The separation test needs a binary `y`. A quantitative response
        // still drops a singleton level, then rank-selects what remains.
        ModelKind::Linear => {
            let low_contrast_dropped = low_contrast_columns(&x);
            let contrast_kept: Vec<usize> = (0..x.ncols())
                .filter(|column| low_contrast_dropped.binary_search(column).is_err())
                .collect();
            let reduced = x.select(ndarray::Axis(1), &contrast_kept);
            let (ranked_local, rank_dropped_local) = rank_select_columns(&reduced);
            let kept: Vec<usize> = ranked_local
                .iter()
                .map(|&local| contrast_kept[local])
                .collect();
            let mut dropped = low_contrast_dropped.clone();
            dropped.extend(rank_dropped_local.iter().map(|&local| contrast_kept[local]));
            dropped.sort_unstable();
            ScreenedCovariates::from_quantitative_selection(&kept, &dropped, &low_contrast_dropped)
        }
        ModelKind::Logistic => ScreenedCovariates::from_design(remediate(&x, &y, None)),
    }
}

/// Materialize `[1, cov]` and `y` on the cohort rows.
fn build_design(
    covariates: &Array2<f64>,
    response: &Array1<f64>,
    cohort: &[usize],
) -> (Array2<f64>, Array1<f64>) {
    let n = cohort.len();
    let n_cov = covariates.ncols();
    let mut x = Array2::<f64>::zeros((n, 1 + n_cov));
    let mut y = Array1::<f64>::zeros(n);
    for (row, &master) in cohort.iter().enumerate() {
        x[[row, 0]] = 1.0;
        for c in 0..n_cov {
            x[[row, 1 + c]] = covariates[[master, c]];
        }
        y[row] = response[master];
    }
    (x, y)
}

/// Resolve dropped master covariate indices to covariate names for logging and
/// metadata. An out-of-range index (impossible for a design built from `names`)
/// degrades to a positional label rather than panicking.
pub(crate) fn dropped_names(dropped: &[usize], names: &[String]) -> Vec<String> {
    dropped
        .iter()
        .map(|&c| match names.get(c) {
            Some(name) => name.clone(),
            None => format!("covariate_{c}"),
        })
        .collect()
}

/// What one [`CovariateScreenCache::screen_response`] call actually did.
///
/// The three cases have very different costs -- a real screen runs a rank check
/// and, for a binary response with remediation on, an iterative separation test;
/// the other two are a flag test and a hash lookup. Returning the distinction
/// lets cost attribution charge screening for the work it did rather than for the
/// number of times it was called.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScreenOutcome {
    /// Screening ran and a decision was cached.
    Screened,
    /// Already decided on an earlier block visit; nothing recomputed.
    CacheHit,
    /// Screening is off for this run.
    Disabled,
}

impl ScreenOutcome {
    /// Whether this call avoided real work.
    pub(crate) fn is_cache_hit(self) -> bool {
        matches!(self, ScreenOutcome::CacheHit)
    }
}

/// Per-response screening decisions for a run, computed once per response and
/// reused for every predictor block that response is fitted against.
///
/// Both axes are streamed in blocks and the inner axis is re-read once per outer
/// block, so a response is visited up to `ceil(n_predictors / block_size)`
/// times. Screening is a per-response property (it never looks at predictors),
/// so caching it here keeps the cost at one screen per response instead of one
/// per (response, predictor block), and guarantees every visit fits the same
/// design.
///
/// Keyed by `response_id` because that is the only stable identity a response
/// has across block boundaries; block-relative positions differ per visit.
///
/// The cache also owns the on/off flag so callers have one unconditional call
/// path: when screening is disabled it simply never records a decision, and
/// every lookup reports the full design.
#[derive(Debug)]
pub(crate) struct CovariateScreenCache {
    enabled: bool,
    by_response: std::collections::HashMap<String, ScreenedCovariates>,
}

impl CovariateScreenCache {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            by_response: std::collections::HashMap::new(),
        }
    }

    /// Screen `response` if it has not been seen yet, logging any dropped
    /// covariates once. A no-op when screening is disabled or the response is
    /// already cached, so it is safe (and cheap) to call on every block visit.
    ///
    /// Returns [`ScreenOutcome`] so a caller can distinguish the memoized revisit
    /// from the call that actually ran the (not cheap) preflight. Without that,
    /// screening cost cannot be separated from the number of times it was asked
    /// for, and the cache's value is invisible.
    pub(crate) fn screen_response(
        &mut self,
        response: &TypedColumn,
        covariates: &Array2<f64>,
        covariate_valid: &[bool],
        covariate_names: &[String],
    ) -> ScreenOutcome {
        if !self.enabled {
            return ScreenOutcome::Disabled;
        }
        if self.by_response.contains_key(response.id.as_str()) {
            return ScreenOutcome::CacheHit;
        }
        let screened = screen_covariates_for_response(
            covariates,
            covariate_valid,
            &response.column.values,
            &response.column.missing,
            ModelKind::for_response(response.kind),
        );
        // Logged here, on the single cache-miss path, so a covariate is reported
        // exactly once per response no matter how many blocks revisit it.
        if screened.dropped_anything() {
            log::warn!(
                "covariate preflight dropped {} covariate(s) for response '{}' ({}): {}",
                screened.dropped().len(),
                response.id,
                screened.reason_name(),
                dropped_names(screened.dropped(), covariate_names).join(", "),
            );
        }
        self.by_response.insert(response.id.clone(), screened);
        ScreenOutcome::Screened
    }

    /// Borrow the kept-column slices for one response block, positionally
    /// aligned with `response_ids`.
    ///
    /// Every response in the block must already be cached (screen the block
    /// first), which is what lets the fan-out read decisions immutably from many
    /// workers at once.
    pub(crate) fn selection_for_block(&self, response_ids: &[&str]) -> BlockCovariateSelection<'_> {
        BlockCovariateSelection {
            per_response: response_ids
                .iter()
                .map(|id| {
                    let screened = self.by_response.get(*id);
                    // When screening is enabled the ordering contract is that
                    // every response is screened before its block is fitted. A
                    // miss here means that contract was violated (e.g. a refactor
                    // introduced a traversal that fits before screening). The
                    // full-design fallback below is *safe* — it reproduces the
                    // pre-screening design rather than a covariate-free one — but
                    // it silently reintroduces the `singular_design` failures
                    // screening exists to prevent, so the violation must be loud
                    // in release, not caught only by `debug_assert!` in debug.
                    if self.enabled && screened.is_none() {
                        log::error!(
                            "covariate preflight: response '{id}' was not screened before its \
                             block was fitted; falling back to the full covariate design. This \
                             is a screen/fit ordering bug: the fit may reintroduce the singular \
                             designs screening prevents."
                        );
                        debug_assert!(
                            false,
                            "response {id} was not screened before its block was fitted"
                        );
                    }
                    // A response with nothing dropped (and, when disabled, every
                    // response) reports `None`: the full design, fitted through
                    // the same code path as before screening existed. A lookup
                    // miss therefore degrades to unremediated behavior rather
                    // than to a silently covariate-free model.
                    screened
                        .filter(|screened| screened.dropped_anything())
                        .map(|screened| screened.kept())
                })
                .collect(),
        }
    }

    /// Run-metadata records for every response that lost a covariate, sorted by
    /// `response_id` so the sidecar is deterministic regardless of block
    /// traversal order (which depends on which axis is streamed outside).
    ///
    /// Empty when screening is disabled or every design was already fittable.
    pub(crate) fn remediation_records(
        &self,
        covariate_names: &[String],
    ) -> Vec<PhenoAssocCovariateRemediation> {
        let mut records: Vec<PhenoAssocCovariateRemediation> = self
            .by_response
            .iter()
            .filter(|(_, screened)| screened.dropped_anything())
            .map(|(response_id, screened)| PhenoAssocCovariateRemediation {
                response_id: response_id.clone(),
                dropped_covariates: dropped_names(screened.dropped(), covariate_names),
                reason: screened.reason_name().to_string(),
                outcome: screened.outcome_name().to_string(),
            })
            .collect();
        records.sort_unstable_by(|a, b| a.response_id.cmp(&b.response_id));
        records
    }
}

/// The kept-column slices for one response block, positionally aligned with the
/// block's response columns.
///
/// `None` at a position means "fit every covariate", which keeps the untouched
/// (and flag-off) path free of any per-pair index indirection.
#[derive(Debug, Default)]
pub(crate) struct BlockCovariateSelection<'a> {
    per_response: Vec<Option<&'a [usize]>>,
}

impl<'a> BlockCovariateSelection<'a> {
    /// Kept columns for the response at `position` in the block. Out of range
    /// (only reachable if a caller mismatches block and selection) yields the
    /// full design.
    #[inline]
    pub(crate) fn at(&self, position: usize) -> Option<&'a [usize]> {
        self.per_response.get(position).copied().flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = 40;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    /// Covariate matrix from per-column value vectors (no intercept).
    fn design(columns: &[Vec<f64>]) -> Array2<f64> {
        let n = columns[0].len();
        let mut cov = Array2::<f64>::zeros((n, columns.len()));
        for (c, col) in columns.iter().enumerate() {
            assert_eq!(col.len(), n);
            for (i, &v) in col.iter().enumerate() {
                cov[[i, c]] = v;
            }
        }
        cov
    }

    fn varying(seed: usize) -> Vec<f64> {
        (0..N)
            .map(|i| ((i * seed) % 17) as f64 + i as f64 / 3.0)
            .collect()
    }

    fn screen_quantitative(covariates: &Array2<f64>) -> ScreenedCovariates {
        let response = Array1::from_iter((0..N).map(|i| i as f64 * 0.5));
        screen_covariates_for_response(
            covariates,
            &[true; N],
            &response,
            &[false; N],
            ModelKind::Linear,
        )
    }

    /// A duplicated covariate column makes `[1, cov]` rank deficient, which is
    /// exactly what fails every pair as `singular_design` today. Screening must
    /// drop one of the pair and name it.
    #[test]
    fn duplicate_covariate_column_is_dropped_and_resolved_by_name() {
        let age = varying(5);
        let covariates = design(&[age.clone(), varying(3), age]);
        let cov_names = names(&["age", "bmi", "age_copy"]);

        let screened = screen_quantitative(&covariates);

        assert!(screened.dropped_anything());
        assert_eq!(
            dropped_names(screened.dropped(), &cov_names),
            vec!["age_copy".to_string()],
            "the duplicate is dropped by name, and the earlier column of the \
             dependent pair is the one kept"
        );
        assert_eq!(screened.kept(), &[0, 1]);
        assert_eq!(screened.reason_name(), "rank_deficiency");
        assert_eq!(screened.outcome_name(), "remediated");
    }

    /// A constant covariate is collinear with the intercept, so it is dropped
    /// even though no other covariate duplicates it.
    #[test]
    fn constant_covariate_column_is_dropped() {
        let covariates = design(&[varying(7), vec![2.0; N]]);
        let cov_names = names(&["bmi", "site"]);

        let screened = screen_quantitative(&covariates);

        assert_eq!(
            dropped_names(screened.dropped(), &cov_names),
            vec!["site".to_string()]
        );
        assert_eq!(screened.kept(), &[0]);
        // A constant column is a one-level column, so the level rule reports
        // it. Rank would also drop it; low contrast runs first.
        assert_eq!(screened.reason_name(), "low_contrast");
    }

    /// A well-conditioned design must be left completely alone, so enabling the
    /// flag cannot perturb a healthy run.
    #[test]
    fn healthy_design_drops_nothing() {
        let covariates = design(&[varying(5), varying(3), varying(11)]);

        let screened = screen_quantitative(&covariates);

        assert!(!screened.dropped_anything());
        assert!(screened.dropped().is_empty());
        assert_eq!(screened.kept(), &[0, 1, 2]);
        assert_eq!(screened.reason_name(), "none");
    }

    /// The cohort is `covariate_valid & !response_missing`, so a covariate that
    /// only varies on samples this response is missing is constant *for this
    /// response* and must be dropped — the per-response granularity this whole
    /// hook exists for.
    #[test]
    fn cohort_is_restricted_to_response_valid_samples() {
        // `site` is 0 for the first half and 1 for the second half.
        let site: Vec<f64> = (0..N).map(|i| f64::from(i >= N / 2)).collect();
        let covariates = design(&[varying(3), site]);
        let response = Array1::from_iter((0..N).map(|i| i as f64 * 0.5));

        // A response present everywhere sees `site` vary: nothing is dropped.
        let full = screen_covariates_for_response(
            &covariates,
            &[true; N],
            &response,
            &[false; N],
            ModelKind::Linear,
        );
        assert!(
            !full.dropped_anything(),
            "site varies over the full cohort, so it is informative"
        );

        // A response missing on the whole second half sees `site` constant.
        let response_missing: Vec<bool> = (0..N).map(|i| i >= N / 2).collect();
        let restricted = screen_covariates_for_response(
            &covariates,
            &[true; N],
            &response,
            &response_missing,
            ModelKind::Linear,
        );
        assert_eq!(
            restricted.kept(),
            &[0],
            "site is constant on this response's cohort, so it is dropped"
        );
    }

    /// No covariates and a cohort too small to be informative are both
    /// "nothing to screen": the caller must get the full column set rather than
    /// a spuriously reduced design.
    #[test]
    fn nothing_to_screen_keeps_every_column() {
        let empty = screen_quantitative(&Array2::<f64>::zeros((N, 0)));
        assert!(empty.kept().is_empty());
        assert!(!empty.dropped_anything());

        // Two covariates need > 3 cohort rows; leave only 3 present.
        let covariates = design(&[varying(3), varying(5)]);
        let response = Array1::from_iter((0..N).map(|i| i as f64));
        let response_missing: Vec<bool> = (0..N).map(|i| i >= 3).collect();
        let tiny = screen_covariates_for_response(
            &covariates,
            &[true; N],
            &response,
            &response_missing,
            ModelKind::Linear,
        );
        assert_eq!(
            tiny.kept(),
            &[0, 1],
            "an uninformative cohort must not drop columns"
        );
    }

    /// A binary response additionally runs the separation phase, so a covariate
    /// that perfectly predicts the response is dropped even though the design is
    /// full rank. This is the arm a quantitative response must never take.
    #[test]
    fn binary_response_drops_a_separating_covariate_that_rank_keeps() {
        // `flag` equals the response exactly: the design separates y perfectly,
        // but [1, bmi, flag] is full rank so the rank phase keeps everything.
        let flag: Vec<f64> = (0..N).map(|i| f64::from(i >= N / 2)).collect();
        let covariates = design(&[varying(3), flag.clone()]);
        let response = Array1::from(flag);
        let cov_names = names(&["bmi", "flag"]);

        let logistic = screen_covariates_for_response(
            &covariates,
            &[true; N],
            &response,
            &[false; N],
            ModelKind::Logistic,
        );
        assert!(
            logistic.dropped_anything(),
            "a perfectly separating covariate must be screened out for logistic"
        );
        assert!(
            dropped_names(logistic.dropped(), &cov_names).contains(&"flag".to_string()),
            "the separating column is the one dropped: {:?}",
            dropped_names(logistic.dropped(), &cov_names)
        );
        assert_eq!(logistic.reason_name(), "separation");

        // The same balanced flag under a quantitative response is kept: the
        // level rule does not drop a minority seen N/2 times, and separation
        // does not apply to OLS.
        let linear = screen_quantitative(&covariates);
        assert!(
            !linear.dropped_anything(),
            "the separation phase must not run for a quantitative response"
        );
    }

    /// A binary response whose covariate is constant only on that response's
    /// non-missing rows drops it as low contrast.
    #[test]
    fn binary_response_drops_a_covariate_constant_only_on_its_cohort() {
        let site: Vec<f64> = (0..N).map(|i| f64::from(i >= N / 2)).collect();
        let covariates = design(&[varying(3), site]);
        let response = Array1::from_iter((0..N).map(|i| f64::from(i % 2 == 0)));
        let response_missing: Vec<bool> = (0..N).map(|i| i >= N / 2).collect();
        let cov_names = names(&["bmi", "site"]);

        let screened = screen_covariates_for_response(
            &covariates,
            &[true; N],
            &response,
            &response_missing,
            ModelKind::Logistic,
        );
        assert_eq!(
            dropped_names(screened.dropped(), &cov_names),
            vec!["site".to_string()]
        );
        assert_eq!(screened.reason_name(), "low_contrast");
        assert_eq!(screened.outcome_name(), "remediated");
    }

    /// A two-level covariate with one sample on a level is low contrast for
    /// OLS. A balanced two-level column is not.
    #[test]
    fn quantitative_arm_drops_a_singleton_level_as_low_contrast() {
        let mut flag = vec![0.0; N];
        flag[0] = 1.0;
        let covariates = design(&[varying(3), flag]);
        let cov_names = names(&["bmi", "flag"]);
        let screened = screen_quantitative(&covariates);
        assert_eq!(
            dropped_names(screened.dropped(), &cov_names),
            vec!["flag".to_string()]
        );
        assert_eq!(screened.reason_name(), "low_contrast");
        assert_eq!(screened.kept(), &[0]);
    }

    /// A cached response that dropped a covariate reports its kept columns; a
    /// cached response that dropped nothing reports `None` (the full design).
    /// This pins the normal, in-contract behavior of `selection_for_block`.
    #[test]
    fn selection_reports_kept_columns_for_screened_responses() {
        let mut cache = CovariateScreenCache::new(true);
        cache.by_response.insert(
            "narrowed".to_string(),
            ScreenedCovariates {
                kept: vec![0, 2],
                dropped: vec![1],
                reason: RemediationReason::RankDeficiency,
                outcome: RemediationOutcome::Remediated,
            },
        );
        cache
            .by_response
            .insert("healthy".to_string(), ScreenedCovariates::all(3));

        let selection = cache.selection_for_block(&["narrowed", "healthy"]);
        assert_eq!(
            selection.at(0),
            Some([0usize, 2].as_slice()),
            "a screened response reports exactly its kept columns"
        );
        assert_eq!(
            selection.at(1),
            None,
            "a response that dropped nothing reports the full design"
        );
    }

    /// When screening is disabled every response reports `None` (full design)
    /// and an unscreened id is not a contract violation, so no error path is
    /// taken.
    #[test]
    fn disabled_cache_always_reports_the_full_design() {
        let cache = CovariateScreenCache::new(false);
        let selection = cache.selection_for_block(&["never-screened"]);
        assert_eq!(
            selection.at(0),
            None,
            "with screening off, an unscreened response is the full design, not a violation"
        );
    }

    /// The contract violation (screening enabled, response never screened) is a
    /// `debug_assert!` panic in debug and a `log::error!` + safe full-design
    /// fallback in release. The safety guarantee — the miss degrades to the
    /// full design, never a silently covariate-free model — is what makes the
    /// release fallback tolerable, so pin it on the release path.
    #[test]
    #[cfg(not(debug_assertions))]
    fn enabled_but_unscreened_response_degrades_to_the_full_design_in_release() {
        let cache = CovariateScreenCache::new(true);
        let selection = cache.selection_for_block(&["never-screened"]);
        assert_eq!(
            selection.at(0),
            None,
            "a screen/fit ordering violation must fall back to the full covariate \
             design, never to a covariate-free model"
        );
    }

    /// The same violation must panic in debug so the ordering bug is caught in
    /// tests and dev runs rather than silently logged.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "was not screened before its block was fitted")]
    fn enabled_but_unscreened_response_panics_in_debug() {
        let cache = CovariateScreenCache::new(true);
        let _ = cache.selection_for_block(&["never-screened"]);
    }
}
