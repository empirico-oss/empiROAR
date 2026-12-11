//! Value objects for IVW meta-analysis input.
//!
//! [`MetaContribution`] is the minimal per-cohort summary the aggregator needs:
//! effect, standard error, sample counts, and the cohort index. It deliberately
//! omits GWAS-specific fields (headline and method p-values, error categories,
//! score variance, etc.) so future ingestion paths (Parquet column scans,
//! external formats) can construct it without round-tripping through
//! [`crate::gwas::AssociationResult`]. The replay reader's absent-column
//! p-value sentinel therefore cannot leak into meta output.
//!
//! [`VariantKey`] is the per-variant identity used when grouping per-cohort
//! contributions. The key is `(phenotype_id, variant_id)`; chromosome and
//! position are constant for any given `variant_id` under empiroar's CPRA-style
//! identifier scheme, so they live once per key on [`VariantContributions`]
//! (the pivot's value) rather than being duplicated on every per-cohort
//! [`MetaContribution`] or re-parsed from the `variant_id` string at emit time.

use std::sync::Arc;

use crate::entities::{emitted_headline_p_value, RegressionType};
use crate::headline_effect::firth_lrt_standard_error;
use crate::meta::input_row::MetaInputRow;

/// Per-cohort summary statistic that participates in IVW pooling.
///
/// All numerics are `f32` to match the GWAS Parquet schema; the aggregator
/// upcasts to `f64` internally for the weighted accumulators.
#[derive(Debug, Clone)]
pub struct MetaContribution {
    /// Dense cohort index assigned at run setup; used for the per-cohort
    /// `direction` string and per-cohort effect output columns.
    pub cohort_idx: u16,
    /// Per-cohort effect size (BETA on the natural scale: log-OR for binary
    /// traits, beta for QT).
    pub beta: f32,
    /// Standard error of `beta`. Must be finite and strictly positive.
    pub se: f32,
    /// Total sample count contributing to this cohort's test.
    pub n_samples: u32,
    /// Number of cases (zero for QT).
    pub n_cases: u32,
    /// Number of controls (zero for QT).
    pub n_controls: u32,
    /// Alt allele count for this cohort.
    pub n_alt_alleles: u32,
    /// Ref allele count for this cohort.
    pub n_ref_alleles: u32,
    /// Regression family that produced this contribution; carried for
    /// diagnostic reporting and the `consistent_test_type` check.
    pub regression_type: RegressionType,
    /// Smallest 2x2 cell count for this cohort; reduced (MIN) across cohorts
    /// into the meta output `meta_mcc`.
    pub min_cell_count: u32,
}

/// How a Firth row's pooling SE was chosen. Counted on the meta sidecar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FirthSeResolution {
    /// `|beta| / sqrt(chi_square)` replaced a present stored SE.
    Recomputed,
    /// Chi-square was at or below the floor; the finite stored SE was kept.
    WaldFallback,
    /// No usable SE.
    Dropped,
}

/// How a Fisher's exact pooling SE was chosen. Counted on the meta sidecar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FisherSeResolution {
    /// A finite chi-square above 1e-8, or a present p in (0, 1) when that
    /// chi-square did not win, produced the SE.
    FromP,
    /// A finite positive stored SE was kept.
    Stored,
    /// The p-inversion had no usable SE. Counted in
    /// `n_dropped_fisher_se_from_p` and in `n_dropped_no_usable_se`.
    DroppedFromP,
}

/// Fisher's exact pooling SE and which arm produced it.
///
/// A finite positive stored SE wins. Otherwise a finite chi-square above the
/// floor produces `|beta| / sqrt(chi_square)`, then a present `p_value` in
/// `(0, 1)` inverted as `z_threshold_from_pvalue(p)^2`. A present `1` is a
/// real two-sided Fisher result whose z is 0, so it has no finite SE. A
/// missing column stores that same number as a sentinel and is not a
/// statistic. A non-finite p, `p <= 0`, and a zero or non-finite beta are
/// drops. This is not the Firth helper: a floored chi-square has no
/// curvature SE to fall back to.
pub(crate) fn resolve_fisher_standard_error(
    row: &MetaInputRow<'_>,
) -> (Option<f32>, FisherSeResolution) {
    if let Some(se) = finite_positive_se(row.standard_error) {
        return (Some(se), FisherSeResolution::Stored);
    }
    fisher_se_from_p(row)
}

fn fisher_se_from_p(row: &MetaInputRow<'_>) -> (Option<f32>, FisherSeResolution) {
    let Some(beta) = row.beta.filter(|beta| beta.is_finite() && *beta != 0.0) else {
        return (None, FisherSeResolution::DroppedFromP);
    };
    // The floor already selected a stored chi-square. An inverted p can be
    // smaller than that floor: a near-null association is a large SE, not a
    // drop. `p == 1` never reaches here, because its z is 0.
    let Some(chi_square) = fisher_chi_square(row).filter(|chi_square| chi_square.is_finite())
    else {
        return (None, FisherSeResolution::DroppedFromP);
    };
    let se = (f64::from(beta).abs() / chi_square.sqrt()) as f32;
    if se.is_finite() && se > 0.0 {
        (Some(se), FisherSeResolution::FromP)
    } else {
        (None, FisherSeResolution::DroppedFromP)
    }
}

/// Chi-square for the p-arm. A finite column above the floor wins. Otherwise
/// a present `p_value` in `(0, 1)` recovers `z_threshold_from_pvalue(p)^2`.
/// A present `1` has z of 0, so it is not a chi-square. A missing column is
/// not a statistic, even though replay stores `1.0` in its place. `p <= 0`
/// and a non-finite p are not a statistic either.
fn fisher_chi_square(row: &MetaInputRow<'_>) -> Option<f64> {
    if let Some(chi_square) = row.chi_square.filter(|chi_square| {
        chi_square.is_finite() && *chi_square > crate::headline_effect::CHI_SQUARE_FLOOR
    }) {
        return Some(chi_square);
    }
    if !row.p_value_absent && row.p_value.is_finite() && row.p_value > 0.0 && row.p_value < 1.0 {
        let z = crate::z_threshold_from_pvalue(row.p_value);
        if z.is_finite() && z > 0.0 {
            return Some(z * z);
        }
    }
    None
}

/// Firth pooling SE and which arm produced it.
///
/// A finite chi-square above the floor with a finite non-zero beta overrides
/// the stored SE via [`firth_lrt_standard_error`]. At or below the floor, and
/// when that inversion is not a positive finite width, the stored SE is kept
/// when it is finite and positive. Otherwise the row has no usable SE.
/// Chi-square absent and `p_value` in `(0, 1)` recovers `norm_ppf(p/2)^2` and
/// applies the same rule. A floored tiny p is not invertible; recovery is for
/// a moderate p. One sqrt and one divide.
pub(crate) fn resolve_firth_standard_error(
    row: &MetaInputRow<'_>,
) -> (Option<f32>, FirthSeResolution) {
    let stored = finite_positive_se(row.standard_error);
    // A null chi-square cell is the same `None` as a missing column.
    let recovered = recoverable_firth_chi_square(row);
    if let (Some(beta), Some(chi_square)) = (row.beta.filter(|b| b.is_finite()), recovered) {
        if chi_square > crate::headline_effect::CHI_SQUARE_FLOOR && beta != 0.0 {
            // The helper returns a non-finite curvature argument unchanged, and
            // NaN when the inversion is not a positive finite f32. A missing
            // stored SE is still an LRT SE when chi-square is usable, so the
            // fallback argument has to be finite.
            let se = firth_lrt_standard_error(beta, chi_square, stored.unwrap_or(1.0));
            if se.is_finite() && se > 0.0 {
                return (Some(se), FirthSeResolution::Recomputed);
            }
        }
    }
    match stored {
        Some(se) => (Some(se), FirthSeResolution::WaldFallback),
        None => (None, FirthSeResolution::Dropped),
    }
}

/// Chi-square for the LRT SE, or `None` when neither source is usable.
///
/// The column wins when it is finite. A pre-change file has no column; a
/// present finite `p_value` in `(0, 1)` recovers
/// `z_threshold_from_pvalue(p)^2`, which is `norm_ppf(p/2)^2`. Replay stores
/// `1.0` when the file omitted `p_value`. That sentinel is not a statistic.
fn recoverable_firth_chi_square(row: &MetaInputRow<'_>) -> Option<f64> {
    if let Some(chi_square) = row.chi_square {
        if chi_square.is_finite() {
            return Some(chi_square);
        }
    } else if !row.p_value_absent
        && row.p_value.is_finite()
        && row.p_value > 0.0
        && row.p_value < 1.0
    {
        let z = crate::z_threshold_from_pvalue(row.p_value);
        if z.is_finite() {
            return Some(z * z);
        }
    }
    None
}

#[inline]
fn finite_positive_se(se: Option<f32>) -> Option<f32> {
    se.filter(|se| se.is_finite() && *se > 0.0)
}

impl MetaContribution {
    /// Build a [`MetaContribution`] from a [`MetaInputRow`].
    ///
    /// The row is usable when it clears the cell-count gate and `beta` is
    /// finite, and either a finite strictly-positive `standard_error` is
    /// present or a Fisher's exact row can recover one from its statistic.
    ///
    /// Returns `None` when it cannot be pooled. Such rows are absent from the
    /// pooled estimate; their absence is `?` in the per-cohort direction
    /// string emitted by the aggregator.
    ///
    /// Production code uses [`Self::classify`] (which distinguishes the
    /// non-poolable reasons for counting); this `Option`-returning convenience
    /// wrapper is exercised only by tests, so it is scoped to test builds.
    /// The gate is off here: tests that pin an SE pass `0` and assert the
    /// gate separately.
    #[cfg(test)]
    pub fn from_input_row(row: &MetaInputRow<'_>, cohort_idx: u16) -> Option<Self> {
        Self::from_input_row_with(row, cohort_idx, 0)
    }

    #[cfg(test)]
    pub fn from_input_row_with(
        row: &MetaInputRow<'_>,
        cohort_idx: u16,
        min_cohort_mcc: u32,
    ) -> Option<Self> {
        match Self::classify(row, cohort_idx, min_cohort_mcc) {
            ContributionOutcome::Usable { contribution, .. } => Some(contribution),
            ContributionOutcome::NoBeta
            | ContributionOutcome::NoUsableStandardError { .. }
            | ContributionOutcome::SaturatedFisherExact
            | ContributionOutcome::NullHeadline
            | ContributionOutcome::LowMinCellCount => None,
        }
    }

    /// Classify a row into a poolable contribution or the reason it cannot be
    /// pooled. The pivot uses the reason to distinguish rows that carried real
    /// signal but could not be pooled -- `NoUsableStandardError` (e.g. an
    /// all-zero-cell Fisher-exact row) and `SaturatedFisherExact` (a
    /// non-degenerate Fisher-exact 2x2 whose odds ratio is 0 or infinite, so
    /// `beta = ln(OR)` is non-finite) -- from a row with no effect at all
    /// (`NoBeta`), so the former two can be counted rather than silently
    /// dropped in the rare-variant regime where Fisher-exact dominates.
    ///
    /// A null emitted headline (the kind describes the terminal test, or the
    /// in-memory p is non-finite) is not an instrument. It is classified
    /// before the beta/SE checks so a finite salvage beta is not pooled, and
    /// it is not `NoBeta`. A finished terminal test with a kind that describes
    /// a different method is pooled.
    ///
    /// `min_cohort_mcc` of 0 admits every row. Otherwise a row whose
    /// `min_cell_count` is below the threshold is [`ContributionOutcome::LowMinCellCount`]
    /// and is not a contribution. The gate is the only reason recorded for
    /// that row: a saturated table or a Firth SE arm is not also counted.
    pub fn classify(
        row: &MetaInputRow<'_>,
        cohort_idx: u16,
        min_cohort_mcc: u32,
    ) -> ContributionOutcome {
        // An unparsed non-null kind cell is a set kind: the headline rule
        // would return None. Do not treat the row as clean.
        if row.unrecognized_error_kind
            || emitted_headline_p_value(row.p_value, &row.regression_type, row.error_kind).is_none()
        {
            return ContributionOutcome::NullHeadline;
        }
        if !MinCohortCellCount::new(min_cohort_mcc).admits(row.min_cell_count) {
            return ContributionOutcome::LowMinCellCount;
        }
        let Some(beta) = row.beta.filter(|b| b.is_finite()) else {
            // A Fisher-exact row with a non-degenerate table but a non-finite
            // beta is a saturated odds ratio (OR = 0 or +inf), i.e. real
            // rare-variant signal, not an absent effect. Surface it as a
            // countable outcome so it is observable rather than invisible.
            if row.regression_type == RegressionType::FisherExact
                && !Self::fisher_table_is_degenerate(row)
            {
                return ContributionOutcome::SaturatedFisherExact;
            }
            return ContributionOutcome::NoBeta;
        };
        let (se, firth_resolution, fisher_resolution) = Self::pooling_standard_error(row);
        let Some(se) = se else {
            return ContributionOutcome::NoUsableStandardError {
                firth_resolution,
                fisher_resolution,
            };
        };
        ContributionOutcome::Usable {
            contribution: Self {
                cohort_idx,
                beta,
                se,
                n_samples: row.n_samples,
                n_cases: row.n_cases,
                n_controls: row.n_controls,
                n_alt_alleles: row.n_alt_alleles,
                n_ref_alleles: row.n_ref_alleles,
                regression_type: row.regression_type.clone(),
                min_cell_count: row.min_cell_count,
            },
            firth_resolution,
        }
    }

    /// Finite positive pooling SE, plus the Firth or Fisher's exact arm.
    ///
    /// A `FirthRegression` row resolves its SE through
    /// [`resolve_firth_standard_error`]. Fisher-exact
    /// rows carry `beta = ln(OR)` with no SE, so a missing SE is the
    /// p-inversion. Score and SPA rows use the stored SE. Each resolution is
    /// `None` for the other regression type, so a caller can count arms
    /// without a second formula call.
    fn pooling_standard_error(
        row: &MetaInputRow<'_>,
    ) -> (
        Option<f32>,
        Option<FirthSeResolution>,
        Option<FisherSeResolution>,
    ) {
        if row.regression_type == RegressionType::FirthRegression {
            let (se, resolution) = resolve_firth_standard_error(row);
            return (se, Some(resolution), None);
        }
        if let Some(se) = finite_positive_se(row.standard_error) {
            return (Some(se), None, None);
        }
        if row.regression_type == RegressionType::FisherExact {
            let (se, resolution) = resolve_fisher_standard_error(row);
            return (se, None, Some(resolution));
        }
        (None, None, None)
    }

    /// A 2x2 table is degenerate when every cell is zero (a quantitative or
    /// empty row carrying no contingency data). Distinct from a *saturated*
    /// table, which has non-zero cells but a zero or infinite odds ratio.
    #[inline]
    fn fisher_table_is_degenerate(row: &MetaInputRow<'_>) -> bool {
        row.n_alt_cases == 0
            && row.n_alt_controls == 0
            && row.n_ref_cases == 0
            && row.n_ref_controls == 0
    }
}

/// Outcome of classifying a [`MetaInputRow`] for pooling.
///
/// Separates the two non-poolable cases so the pivot can count rows that
/// carried a real effect estimate but lacked a usable standard error, without
/// conflating them with rows that had no effect to begin with.
pub enum ContributionOutcome {
    /// Row is poolable. `firth_resolution` is set only for a Firth row.
    Usable {
        contribution: MetaContribution,
        firth_resolution: Option<FirthSeResolution>,
    },
    /// Row carried no finite beta; nothing to pool.
    NoBeta,
    /// Row carried a finite beta but no usable SE. A stored SE was
    /// non-finite or non-positive, a Fisher's exact row could not recover
    /// one under the run policy, or a score, SPA, or linear row had none.
    /// `firth_resolution` is set only for a Firth row and
    /// `fisher_resolution` only for a Fisher's exact row, so the pivot can
    /// count that drop without resolving the SE a second time.
    NoUsableStandardError {
        firth_resolution: Option<FirthSeResolution>,
        fisher_resolution: Option<FisherSeResolution>,
    },
    /// Fisher-exact row with a non-degenerate 2x2 whose odds ratio is 0 or
    /// infinite, so `beta = ln(OR)` is non-finite. Real rare-variant signal
    /// that cannot enter a log-OR pool; counted for observability rather than
    /// silently dropped.
    SaturatedFisherExact,
    /// Emitted headline is null (the kind describes the terminal test, or the
    /// in-memory p is non-finite). Not an instrument. Counted apart from
    /// `NoBeta` so a finite score beta on a failed row is not reported as a
    /// missing effect.
    NullHeadline,
    /// `min_cell_count` is below the run's per-cohort gate. Not a
    /// contribution. The saturated-Fisher and Firth arms are not also counted.
    LowMinCellCount,
}

/// Per-row admission for a cohort that is otherwise poolable.
///
/// Decided once at startup. The pivot applies it after the null-headline and
/// [`MinCohortCellCount`] checks and before [`MetaContribution::classify`]
/// builds a contribution, so a rejected row does not allocate one or resolve
/// a pooling SE. [`MinCohortCellCount`] is a different gate: it records
/// `n_excluded_low_mcc`. This policy records its own drop counters.
///
/// Inclusive on the boundary: `mcc >= min_mcc` and `mac >= min_mac` are
/// admitted. The first failed predicate is the reason. [`Self::OFF`] admits
/// every non-negative cell count and every MAC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CohortAdmission {
    min_mcc: u32,
    min_mac: u32,
}

/// The first row gate a cohort failed. Order is MCC, then MAC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmissionReject {
    MinMcc,
    MinMac,
}

impl CohortAdmission {
    /// Every otherwise-poolable row is admitted.
    pub const OFF: Self = Self {
        min_mcc: 0,
        min_mac: 0,
    };

    /// Build the policy both commands pass to the sink.
    ///
    /// `0` MAC and MCC thresholds admit every non-negative count.
    #[must_use]
    pub fn new(min_mcc: u32, min_mac: u32) -> Self {
        Self { min_mcc, min_mac }
    }

    #[inline]
    pub fn min_mcc(&self) -> u32 {
        self.min_mcc
    }

    #[inline]
    pub fn min_mac(&self) -> u32 {
        self.min_mac
    }

    /// `None` admits. The first failed predicate is the reason.
    #[inline]
    pub fn reject(&self, mcc: u32, mac: u32) -> Option<AdmissionReject> {
        if mcc < self.min_mcc {
            return Some(AdmissionReject::MinMcc);
        }
        if mac < self.min_mac {
            return Some(AdmissionReject::MinMac);
        }
        None
    }
}

/// Why a row never becomes a contribution.
///
/// The order is the pivot order: unrecognized regression label (counted, and
/// the row continues), unknown cohort (silent), null headline, per-cohort
/// cell count, admission MCC, admission MAC, regression allow-list. A later
/// reason is not also counted. An unrecognized label is a warning, not a
/// variant here: naming `None` still pools that row. `NoBeta` is not in this
/// list: that row passed these gates and [`MetaContribution::classify`]
/// declined it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RowReject {
    NullHeadline,
    LowMinCellCount,
    MinMcc,
    MinMac,
    RegressionType,
}

/// Run one row through every per-row gate, counting the reason it does not
/// contribute. Both the inline pivot and the replay window call this.
///
/// Order: [`reject_row`], then [`MetaContribution::classify`] (no beta,
/// saturated Fisher's exact, no usable SE), then a null or empty
/// `effect_allele`. Returns the contribution and the allele its beta is
/// relative to. A row that fails an earlier gate is counted only there, so a
/// null-allele row dropped by the headline or regression-type gate is not
/// `n_dropped_no_allele`. The Firth and Fisher's exact SE arms are counted
/// before the allele check. An unknown cohort is the caller's check.
pub(crate) fn admit_row<'a>(
    row: &MetaInputRow<'a>,
    cohort_idx: u16,
    counters: &mut crate::meta::sink::MetaCounters,
    min_cohort_mcc: u32,
    admission: CohortAdmission,
    regression_types: &crate::meta::regression_allowlist::RegressionAllowlist,
) -> Option<(MetaContribution, &'a str)> {
    if reject_row(row, counters, min_cohort_mcc, admission, regression_types).is_some() {
        return None;
    }
    let contribution = match MetaContribution::classify(row, cohort_idx, min_cohort_mcc) {
        ContributionOutcome::Usable {
            contribution,
            firth_resolution,
        } => {
            count_firth_se(firth_resolution, counters);
            contribution
        }
        ContributionOutcome::NoUsableStandardError {
            firth_resolution,
            fisher_resolution,
        } => {
            count_firth_se(firth_resolution, counters);
            if fisher_resolution == Some(FisherSeResolution::DroppedFromP) {
                counters.n_dropped_fisher_se_from_p += 1;
            }
            counters.n_dropped_no_usable_se += 1;
            return None;
        }
        ContributionOutcome::SaturatedFisherExact => {
            counters.n_dropped_saturated_fisher_exact += 1;
            return None;
        }
        ContributionOutcome::NullHeadline => {
            counters.n_dropped_null_headline += 1;
            return None;
        }
        ContributionOutcome::LowMinCellCount => {
            counters.n_excluded_low_mcc += 1;
            return None;
        }
        ContributionOutcome::NoBeta => return None,
    };
    let Some(allele) = row.effect_allele.filter(|allele| !allele.is_empty()) else {
        counters.n_dropped_no_allele += 1;
        return None;
    };
    Some((contribution, allele))
}

fn count_firth_se(
    resolution: Option<FirthSeResolution>,
    counters: &mut crate::meta::sink::MetaCounters,
) {
    match resolution {
        Some(FirthSeResolution::Recomputed) => counters.n_firth_se_recomputed += 1,
        Some(FirthSeResolution::WaldFallback) => counters.n_firth_se_wald_fallback += 1,
        Some(FirthSeResolution::Dropped) => counters.n_firth_se_dropped += 1,
        None => {}
    }
}

/// Count one early reject, or report that the row passed every gate here.
///
/// [`admit_row`] calls this before [`MetaContribution::classify`]. An
/// unrecognized regression label increments its warning and does not
/// return: the row still faces the headline and admission gates.
fn reject_row(
    row: &MetaInputRow<'_>,
    counters: &mut crate::meta::sink::MetaCounters,
    min_cohort_mcc: u32,
    admission: CohortAdmission,
    regression_types: &crate::meta::regression_allowlist::RegressionAllowlist,
) -> Option<RowReject> {
    if row.unrecognized_regression_type {
        counters.n_unrecognized_regression_type += 1;
    }
    if row.unrecognized_error_kind
        || emitted_headline_p_value(row.p_value, &row.regression_type, row.error_kind).is_none()
    {
        counters.n_dropped_null_headline += 1;
        return Some(RowReject::NullHeadline);
    }
    if !MinCohortCellCount::new(min_cohort_mcc).admits(row.min_cell_count) {
        counters.n_excluded_low_mcc += 1;
        return Some(RowReject::LowMinCellCount);
    }
    let mac = row.n_alt_alleles.min(row.n_ref_alleles);
    if let Some(reason) = admission.reject(row.min_cell_count, mac) {
        match reason {
            AdmissionReject::MinMcc => {
                counters.n_dropped_min_mcc += 1;
                return Some(RowReject::MinMcc);
            }
            AdmissionReject::MinMac => {
                counters.n_dropped_min_mac += 1;
                return Some(RowReject::MinMac);
            }
        }
    }
    if !regression_types.admits(&row.regression_type) {
        counters.n_dropped_regression_type += 1;
        return Some(RowReject::RegressionType);
    }
    // The warning was counted above. A label that did not parse is still
    // pooled when the allow-list names its fallback type (`None`).
    None
}

/// Per-cohort minimum cell count required to enter the pool.
///
/// `threshold == 0` admits every row. Otherwise a row is admitted when
/// `min_cell_count >= threshold`. One predicate, used by [`MetaContribution::classify`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MinCohortCellCount {
    threshold: u32,
}

impl MinCohortCellCount {
    pub(crate) fn new(threshold: u32) -> Self {
        Self { threshold }
    }

    #[inline]
    pub(crate) fn admits(self, min_cell_count: u32) -> bool {
        self.threshold == 0 || min_cell_count >= self.threshold
    }
}

/// Identity of a meta-analysis output row.
///
/// Pivot key for grouping per-cohort contributions inside the inline observer.
/// Both fields are `Arc<str>`: `phenotype_id` arrives already interned, and
/// `variant_id` is interned per block by the pivot so the same CPRA id shared
/// across many phenotypes maps to one allocation instead of one copy per key.
#[derive(Debug, Clone, Eq, Hash, PartialEq)]
pub struct VariantKey {
    pub phenotype_id: Arc<str>,
    pub variant_id: Arc<str>,
}

impl VariantKey {
    /// Build a key from a pre-interned `variant_id`. The caller (the pivot)
    /// owns the interner so this is a pair of atomic increments, no
    /// allocation.
    pub fn new(phenotype_id: Arc<str>, variant_id: Arc<str>) -> Self {
        Self {
            phenotype_id,
            variant_id,
        }
    }
}

/// Pivot value for one `(variant, phenotype)` key.
///
/// `chrom`/`position` live here once per key rather than on every
/// [`MetaContribution`] (which recurs up to `n_cohorts` times per key): keeping
/// the per-contribution struct lean matters for the pivot's hot scan, and the
/// aggregator reads chrom/position directly instead of re-parsing `variant_id`.
#[derive(Debug, Clone)]
pub(crate) struct VariantContributions {
    pub(crate) chrom: Arc<str>,
    pub(crate) position: u32,
    pub(crate) contributions: ContributionsByAllele,
}

/// Admitted contributions of one variant, grouped by the allele each beta is
/// relative to.
///
/// The reference allele is chosen only when the variant is pooled, so it does
/// not depend on arrival order: [`Self::into_reference`] keeps the group that
/// holds the lowest `cohort_idx`, and a tie inside that cohort keeps the
/// smaller label. The compare is case-sensitive. A cohort with another allele
/// is dropped from the variant, not sign-flipped. Contributions carry no
/// allele of their own: each group stores its label once.
#[derive(Debug, Clone)]
pub(crate) struct ContributionsByAllele {
    first: AlleleGroup,
    /// Boxed so a single-allele variant, the common case, pays one pointer.
    #[allow(clippy::box_collection)]
    others: Option<Box<Vec<AlleleGroup>>>,
}

#[derive(Debug, Clone)]
struct AlleleGroup {
    allele: Box<str>,
    contributions: Vec<MetaContribution>,
}

impl AlleleGroup {
    fn lowest_cohort(&self) -> u16 {
        self.contributions
            .iter()
            .map(|contribution| contribution.cohort_idx)
            .min()
            .unwrap_or(u16::MAX)
    }
}

impl ContributionsByAllele {
    pub(crate) fn new(allele: &str, contribution: MetaContribution) -> Self {
        Self::from_group(Box::from(allele), vec![contribution])
    }

    pub(crate) fn from_group(allele: Box<str>, contributions: Vec<MetaContribution>) -> Self {
        Self {
            first: AlleleGroup {
                allele,
                contributions,
            },
            others: None,
        }
    }

    pub(crate) fn push(&mut self, allele: &str, contribution: MetaContribution) {
        match self.group_mut(allele) {
            Some(group) => group.contributions.push(contribution),
            None => self.push_new_group(Box::from(allele), vec![contribution]),
        }
    }

    /// Add `contributions` that share `allele`, joining an existing group.
    pub(crate) fn extend_group(&mut self, allele: Box<str>, contributions: Vec<MetaContribution>) {
        match self.group_mut(&allele) {
            Some(group) => group.contributions.extend(contributions),
            None => self.push_new_group(allele, contributions),
        }
    }

    pub(crate) fn merge(&mut self, other: Self) {
        for group in other.into_groups() {
            self.extend_group(group.allele, group.contributions);
        }
    }

    /// `(allele, contributions)` per group, the first group first.
    pub(crate) fn groups(&self) -> impl Iterator<Item = (&str, &[MetaContribution])> {
        std::iter::once(&self.first)
            .chain(self.others.iter().flat_map(|others| others.iter()))
            .map(|group| (group.allele.as_ref(), group.contributions.as_slice()))
    }

    /// The reference group's contributions. Every contribution of another
    /// allele is counted in `n_allele_mismatch`, before the duplicate-cohort
    /// collapse.
    pub(crate) fn into_reference(
        self,
        counters: &mut crate::meta::sink::MetaCounters,
    ) -> Vec<MetaContribution> {
        if self.others.is_none() {
            return self.first.contributions;
        }
        let mut groups = self.into_groups();
        let reference = (0..groups.len())
            .min_by_key(|&index| (groups[index].lowest_cohort(), &groups[index].allele))
            .unwrap_or(0);
        let reference = groups.swap_remove(reference);
        counters.n_allele_mismatch += groups
            .iter()
            .map(|group| group.contributions.len() as u64)
            .sum::<u64>();
        reference.contributions
    }

    fn group_mut(&mut self, allele: &str) -> Option<&mut AlleleGroup> {
        std::iter::once(&mut self.first)
            .chain(self.others.iter_mut().flat_map(|others| others.iter_mut()))
            .find(|group| group.allele.as_ref() == allele)
    }

    fn push_new_group(&mut self, allele: Box<str>, contributions: Vec<MetaContribution>) {
        self.others
            .get_or_insert_with(Default::default)
            .push(AlleleGroup {
                allele,
                contributions,
            });
    }

    fn into_groups(self) -> Vec<AlleleGroup> {
        let mut groups = self.others.map_or_else(Vec::new, |others| *others);
        groups.push(self.first);
        groups
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both callers must increment the same counter for each reject.
    ///
    /// The inline pivot resolves the cohort and then counts. The replay
    /// window already has the cohort index. This table is the order both
    /// must keep: unrecognized label (warning, row continues), null headline,
    /// cell count, admission MCC, admission MAC, regression type, then a null
    /// or empty allele. A row with no allele that an earlier gate drops is
    /// counted by that gate and not in `n_dropped_no_allele`.
    #[test]
    fn inline_and_replay_increment_the_same_counter_for_each_reject() {
        let (phenotype, chrom) = arcs();
        let cases = [
            (
                "unrecognized type",
                {
                    let mut row = make_row(&phenotype, &chrom, Some(0.5), Some(0.1));
                    row.unrecognized_regression_type = true;
                    row.regression_type = RegressionType::None;
                    row.min_cell_count = 10;
                    row.n_alt_alleles = 20;
                    row.n_ref_alleles = 20;
                    row
                },
                "n_unrecognized_regression_type",
            ),
            (
                "null headline",
                {
                    let mut row = make_row(&phenotype, &chrom, Some(0.5), Some(0.1));
                    row.p_value = f64::NAN;
                    row
                },
                "n_dropped_null_headline",
            ),
            (
                "low cell count",
                {
                    let mut row = make_row(&phenotype, &chrom, Some(0.5), Some(0.1));
                    row.min_cell_count = 1;
                    row
                },
                "n_excluded_low_mcc",
            ),
            (
                "admission mcc",
                {
                    let mut row = make_row(&phenotype, &chrom, Some(0.5), Some(0.1));
                    // Above the per-cohort cell-count gate and below admission MCC,
                    // so the first failed predicate is admission, not the earlier gate.
                    row.min_cell_count = 3;
                    row.n_alt_alleles = 20;
                    row.n_ref_alleles = 20;
                    row
                },
                "n_dropped_min_mcc",
            ),
            (
                "admission mac",
                {
                    let mut row = make_row(&phenotype, &chrom, Some(0.5), Some(0.1));
                    row.min_cell_count = 10;
                    row.n_alt_alleles = 1;
                    row.n_ref_alleles = 40;
                    row
                },
                "n_dropped_min_mac",
            ),
            (
                "regression type",
                {
                    let mut row = make_row(&phenotype, &chrom, Some(0.5), Some(0.1));
                    row.min_cell_count = 10;
                    row.n_alt_alleles = 20;
                    row.n_ref_alleles = 20;
                    row.regression_type = RegressionType::FisherExact;
                    row
                },
                "n_dropped_regression_type",
            ),
            (
                "null allele",
                {
                    let mut row = admissible_row(&phenotype, &chrom);
                    row.effect_allele = None;
                    row
                },
                "n_dropped_no_allele",
            ),
            (
                "empty allele",
                {
                    let mut row = admissible_row(&phenotype, &chrom);
                    row.effect_allele = Some("");
                    row
                },
                "n_dropped_no_allele",
            ),
            (
                "null headline without an allele",
                {
                    let mut row = admissible_row(&phenotype, &chrom);
                    row.p_value = f64::NAN;
                    row.effect_allele = None;
                    row
                },
                "n_dropped_null_headline",
            ),
            (
                "low cell count without an allele",
                {
                    let mut row = admissible_row(&phenotype, &chrom);
                    row.min_cell_count = 1;
                    row.effect_allele = None;
                    row
                },
                "n_excluded_low_mcc",
            ),
            (
                "regression type without an allele",
                {
                    let mut row = admissible_row(&phenotype, &chrom);
                    row.regression_type = RegressionType::FisherExact;
                    row.effect_allele = None;
                    row
                },
                "n_dropped_regression_type",
            ),
        ];
        let min_cohort_mcc = 2;
        let admission = CohortAdmission::new(5, 5);
        // `None` is admitted so the unrecognized-label case is a warning,
        // not a regression-type drop. The other cases use a known type.
        let allowlist =
            crate::meta::regression_allowlist::RegressionAllowlist::parse("ScoreTest,None")
                .expect("labels");
        for (label, row, counter_name) in cases {
            let mut direct = crate::meta::sink::MetaCounters::default();
            let admitted = admit_row(&row, 0, &mut direct, min_cohort_mcc, admission, &allowlist);
            assert_eq!(
                admitted.is_some(),
                label == "unrecognized type",
                "{label}: only an allow-listed unrecognized label is admitted"
            );
            assert_eq!(
                counter_of(&direct, counter_name),
                1,
                "{label} must increment {counter_name} once"
            );
            if counter_name != "n_dropped_no_allele" {
                assert_eq!(direct.n_dropped_no_allele, 0, "{label}");
            }

            let resolver =
                std::sync::Arc::new(crate::meta::cohort_resolver::CohortResolver::new(vec![
                    "pop1".to_string(),
                ]));
            let mut sink = crate::meta::sink::MetaSink::new(
                std::sync::Arc::new(crate::meta::aggregator::InverseVarianceFE::new(
                    std::sync::Arc::clone(&resolver),
                )),
                resolver,
                crate::meta::sink::MinCohortFilter {
                    min_cohorts: 1,
                    require_all_cohorts: false,
                    n_cohorts: 1,
                },
                std::sync::Arc::new(crate::meta::sink::RecordingSink::new()),
                allowlist.clone(),
            )
            .with_min_cohort_mcc(min_cohort_mcc)
            .with_cohort_admission(admission);
            sink.accept([borrowed_row(&row)]);
            assert_eq!(
                counter_of(sink.counters(), counter_name),
                counter_of(&direct, counter_name),
                "inline pivot and the shared gate diverged on {label}"
            );

            let resolver =
                crate::meta::cohort_resolver::CohortResolver::new(vec!["pop1".to_string()]);
            let mut window = crate::meta::replay_window::ReplayWindow::new(
                std::sync::Arc::new(crate::meta::aggregator::InverseVarianceFE::new(
                    std::sync::Arc::new(resolver),
                )),
                std::sync::Arc::new(crate::meta::cohort_resolver::CohortResolver::new(vec![
                    "pop1".to_string(),
                ])),
                crate::meta::sink::MinCohortFilter {
                    min_cohorts: 1,
                    require_all_cohorts: false,
                    n_cohorts: 1,
                },
                allowlist.clone(),
                min_cohort_mcc,
                admission,
                8,
                std::env::temp_dir().join("empiroar-reject-row-unused"),
            );
            window
                .accept_retained(0, &borrowed_row(&row))
                .unwrap_or_else(|error| panic!("{label} accept_retained: {error}"));
            assert_eq!(
                counter_of(window.counters(), counter_name),
                counter_of(&direct, counter_name),
                "replay window and the shared gate diverged on {label}"
            );
        }
    }

    /// The higher cohort arrives first on both paths. Each counts one
    /// mismatch when the variant is pooled, against the lowest cohort's allele.
    #[test]
    fn inline_and_replay_count_the_same_allele_mismatch() {
        let (phenotype, chrom) = arcs();
        let min_cohort_mcc = 2;
        let admission = CohortAdmission::new(5, 5);
        let allowlist = crate::meta::regression_allowlist::RegressionAllowlist::DEFAULT;
        let mut reference = admissible_row(&phenotype, &chrom);
        reference.effect_allele = Some("A");
        let mut mismatch = admissible_row(&phenotype, &chrom);
        mismatch.beta = Some(-0.1);
        mismatch.effect_allele = Some("G");
        let resolver =
            std::sync::Arc::new(crate::meta::cohort_resolver::CohortResolver::new(vec![
                "pop1".to_string(),
                "pop2".to_string(),
            ]));
        let mut sink = crate::meta::sink::MetaSink::new(
            std::sync::Arc::new(crate::meta::aggregator::InverseVarianceFE::new(
                std::sync::Arc::clone(&resolver),
            )),
            std::sync::Arc::clone(&resolver),
            crate::meta::sink::MinCohortFilter {
                min_cohorts: 1,
                require_all_cohorts: false,
                n_cohorts: 2,
            },
            std::sync::Arc::new(crate::meta::sink::RecordingSink::new()),
            allowlist.clone(),
        )
        .with_min_cohort_mcc(min_cohort_mcc)
        .with_cohort_admission(admission);
        let mut lowest = borrowed_row(&reference);
        lowest.sample_set_id = "pop1";
        let mut higher = borrowed_row(&mismatch);
        higher.sample_set_id = "pop2";
        sink.accept([higher, lowest]);
        sink.flush_block().expect("flush");
        assert_eq!(sink.counters().n_allele_mismatch, 1);

        let mut window = crate::meta::replay_window::ReplayWindow::new(
            std::sync::Arc::new(crate::meta::aggregator::InverseVarianceFE::new(
                std::sync::Arc::clone(&resolver),
            )),
            resolver,
            crate::meta::sink::MinCohortFilter {
                min_cohorts: 1,
                require_all_cohorts: false,
                n_cohorts: 2,
            },
            allowlist,
            min_cohort_mcc,
            admission,
            8,
            std::env::temp_dir().join("empiroar-allele-mismatch-unused"),
        );
        window
            .accept_retained(1, &borrowed_row(&mismatch))
            .expect("mismatched allele");
        window
            .accept_retained(0, &borrowed_row(&reference))
            .expect("reference allele");
        window
            .finish_group(|_| Ok::<_, crate::meta::replay_window::ReplayWindowError>(()))
            .expect("finish");
        assert_eq!(window.counters().n_allele_mismatch, 1);
    }

    /// Clears every gate in the reject table at `min_cohort_mcc = 2` and
    /// admission `(5, 5)`.
    fn admissible_row<'a>(phenotype_id: &'a Arc<str>, chrom: &'a Arc<str>) -> MetaInputRow<'a> {
        let mut row = make_row(phenotype_id, chrom, Some(0.1), Some(0.05));
        row.min_cell_count = 10;
        row.n_alt_alleles = 20;
        row.n_ref_alleles = 20;
        row
    }

    fn borrowed_row<'a>(row: &'a MetaInputRow<'a>) -> MetaInputRow<'a> {
        MetaInputRow {
            sample_set_id: row.sample_set_id,
            variant_id: row.variant_id,
            phenotype_id: row.phenotype_id,
            chrom: row.chrom,
            position: row.position,
            beta: row.beta,
            standard_error: row.standard_error,
            chi_square: row.chi_square,
            regression_type: row.regression_type.clone(),
            n_samples: row.n_samples,
            n_cases: row.n_cases,
            n_controls: row.n_controls,
            n_alt_alleles: row.n_alt_alleles,
            n_ref_alleles: row.n_ref_alleles,
            n_alt_cases: row.n_alt_cases,
            n_alt_controls: row.n_alt_controls,
            n_ref_cases: row.n_ref_cases,
            n_ref_controls: row.n_ref_controls,
            min_cell_count: row.min_cell_count,
            p_value: row.p_value,
            p_value_absent: row.p_value_absent,
            error_kind: row.error_kind,
            unrecognized_error_kind: row.unrecognized_error_kind,
            unrecognized_regression_type: row.unrecognized_regression_type,
            effect_allele: row.effect_allele,
        }
    }

    fn counter_of(counters: &crate::meta::sink::MetaCounters, name: &str) -> u64 {
        match name {
            "n_unrecognized_regression_type" => counters.n_unrecognized_regression_type,
            "n_dropped_null_headline" => counters.n_dropped_null_headline,
            "n_excluded_low_mcc" => counters.n_excluded_low_mcc,
            "n_dropped_min_mcc" => counters.n_dropped_min_mcc,
            "n_dropped_min_mac" => counters.n_dropped_min_mac,
            "n_dropped_regression_type" => counters.n_dropped_regression_type,
            "n_dropped_no_allele" => counters.n_dropped_no_allele,
            other => panic!("unknown counter {other}"),
        }
    }

    fn make_row<'a>(
        phenotype_id: &'a Arc<str>,
        chrom: &'a Arc<str>,
        beta: Option<f32>,
        se: Option<f32>,
    ) -> MetaInputRow<'a> {
        MetaInputRow {
            sample_set_id: "pop1",
            variant_id: "chr1:1:A:G",
            phenotype_id,
            chrom,
            position: 1,
            beta,
            standard_error: se,
            chi_square: None,
            regression_type: RegressionType::ScoreTest,
            n_samples: 0,
            n_cases: 0,
            n_controls: 0,
            n_alt_alleles: 0,
            n_ref_alleles: 0,
            n_alt_cases: 0,
            n_alt_controls: 0,
            n_ref_cases: 0,
            n_ref_controls: 0,
            min_cell_count: 0,
            p_value: 0.5,
            p_value_absent: false,
            error_kind: None,
            unrecognized_error_kind: false,
            unrecognized_regression_type: false,
            effect_allele: Some("G"),
        }
    }

    fn arcs() -> (Arc<str>, Arc<str>) {
        (Arc::from("phe"), Arc::from("chr1"))
    }

    #[test]
    fn from_input_row_accepts_finite_se() {
        let (phe, chrom) = arcs();
        let row = make_row(&phe, &chrom, Some(0.5), Some(0.1));
        let c = MetaContribution::from_input_row(&row, 3).expect("should accept");
        assert_eq!(c.cohort_idx, 3);
        assert_eq!(c.beta, 0.5);
        assert_eq!(c.se, 0.1);
    }

    #[test]
    fn from_input_row_rejects_zero_se() {
        let (phe, chrom) = arcs();
        let row = make_row(&phe, &chrom, Some(0.5), Some(0.0));
        assert!(MetaContribution::from_input_row(&row, 0).is_none());
    }

    #[test]
    fn from_input_row_rejects_negative_se() {
        let (phe, chrom) = arcs();
        let row = make_row(&phe, &chrom, Some(0.5), Some(-1.0));
        assert!(MetaContribution::from_input_row(&row, 0).is_none());
    }

    #[test]
    fn from_input_row_rejects_nan_se() {
        let (phe, chrom) = arcs();
        let row = make_row(&phe, &chrom, Some(0.5), Some(f32::NAN));
        assert!(MetaContribution::from_input_row(&row, 0).is_none());
    }

    #[test]
    fn from_input_row_rejects_nan_beta() {
        let (phe, chrom) = arcs();
        let row = make_row(&phe, &chrom, Some(f32::NAN), Some(0.1));
        assert!(MetaContribution::from_input_row(&row, 0).is_none());
    }

    #[test]
    fn classify_pools_a_finished_score_row_and_rejects_a_fisher_salvage() {
        let (phe, chrom) = arcs();
        let mut row = make_row(&phe, &chrom, Some(0.5), Some(0.1));
        row.p_value = 0.04;
        row.regression_type = RegressionType::ScoreTest;
        row.error_kind = Some(crate::entities::GwasErrorKind::SpaCorrectionFailed);
        match MetaContribution::classify(&row, 0, 0) {
            ContributionOutcome::Usable { .. } => {}
            other => panic!("expected Usable, got {:?}", DebugOutcome(&other)),
        }

        row.error_kind = Some(crate::entities::GwasErrorKind::FirthNullModelUnavailable);
        match MetaContribution::classify(&row, 0, 0) {
            ContributionOutcome::NullHeadline => {}
            other => panic!("expected NullHeadline, got {:?}", DebugOutcome(&other)),
        }

        row.regression_type = RegressionType::FisherExact;
        row.error_kind = Some(crate::entities::GwasErrorKind::ScoreComputation);
        match MetaContribution::classify(&row, 0, 0) {
            ContributionOutcome::NullHeadline => {}
            other => panic!("expected NullHeadline, got {:?}", DebugOutcome(&other)),
        }
        assert!(MetaContribution::from_input_row(&row, 0).is_none());
    }

    #[test]
    fn classify_rejects_an_unrecognized_error_kind_string() {
        let (phe, chrom) = arcs();
        let mut row = make_row(&phe, &chrom, Some(0.5), Some(0.1));
        row.p_value = 0.04;
        row.unrecognized_error_kind = true;
        match MetaContribution::classify(&row, 0, 0) {
            ContributionOutcome::NullHeadline => {}
            other => panic!("expected NullHeadline, got {:?}", DebugOutcome(&other)),
        }
    }

    #[test]
    fn classify_rejects_a_replay_row_whose_emitted_p_value_is_null() {
        let (phe, chrom) = arcs();
        let mut row = make_row(&phe, &chrom, Some(0.5), Some(0.1));
        row.p_value = f64::NAN;
        row.error_kind = None;
        match MetaContribution::classify(&row, 0, 0) {
            ContributionOutcome::NullHeadline => {}
            other => panic!("expected NullHeadline, got {:?}", DebugOutcome(&other)),
        }
    }

    #[test]
    fn from_input_row_rejects_missing_beta() {
        let (phe, chrom) = arcs();
        let row = make_row(&phe, &chrom, None, Some(0.1));
        assert!(MetaContribution::from_input_row(&row, 0).is_none());
    }

    #[test]
    fn from_input_row_rejects_infinite_se() {
        let (phe, chrom) = arcs();
        let row = make_row(&phe, &chrom, Some(0.5), Some(f32::INFINITY));
        assert!(MetaContribution::from_input_row(&row, 0).is_none());
    }

    #[test]
    fn from_input_row_rejects_negative_infinite_se() {
        let (phe, chrom) = arcs();
        let row = make_row(&phe, &chrom, Some(0.5), Some(f32::NEG_INFINITY));
        assert!(MetaContribution::from_input_row(&row, 0).is_none());
    }

    #[test]
    fn from_input_row_rejects_infinite_beta() {
        let (phe, chrom) = arcs();
        let row = make_row(&phe, &chrom, Some(f32::INFINITY), Some(0.1));
        assert!(MetaContribution::from_input_row(&row, 0).is_none());
    }

    #[test]
    fn from_input_row_rejects_negative_infinite_beta() {
        let (phe, chrom) = arcs();
        let row = make_row(&phe, &chrom, Some(f32::NEG_INFINITY), Some(0.1));
        assert!(MetaContribution::from_input_row(&row, 0).is_none());
    }

    fn make_fe_row<'a>(
        phenotype_id: &'a Arc<str>,
        chrom: &'a Arc<str>,
        beta: Option<f32>,
        cells: (u32, u32, u32, u32),
    ) -> MetaInputRow<'a> {
        let (n_alt_cases, n_alt_controls, n_ref_cases, n_ref_controls) = cells;
        MetaInputRow {
            sample_set_id: "pop1",
            variant_id: "chr1:1:A:G",
            phenotype_id,
            chrom,
            position: 1,
            beta,
            standard_error: None,
            chi_square: None,
            regression_type: RegressionType::FisherExact,
            n_samples: 0,
            n_cases: 0,
            n_controls: 0,
            n_alt_alleles: 0,
            n_ref_alleles: 0,
            n_alt_cases,
            n_alt_controls,
            n_ref_cases,
            n_ref_controls,
            min_cell_count: n_alt_cases
                .min(n_alt_controls)
                .min(n_ref_cases)
                .min(n_ref_controls),
            p_value: 0.5,
            p_value_absent: false,
            error_kind: None,
            unrecognized_error_kind: false,
            unrecognized_regression_type: false,
            effect_allele: Some("G"),
        }
    }

    #[test]
    fn from_input_row_carries_min_cell_count() {
        let (phe, chrom) = arcs();
        let mut row = make_row(&phe, &chrom, Some(0.5), Some(0.1));
        row.min_cell_count = 7;
        let c = MetaContribution::from_input_row(&row, 0).expect("should accept");
        assert_eq!(c.min_cell_count, 7);
    }

    #[test]
    fn non_fisher_row_with_cells_but_no_se_is_rejected() {
        // A score row that carries contingency cells but lost its SE is not
        // recovered from those cells. Its beta and SE come from a different
        // estimator.
        let (phe, chrom) = arcs();
        let mut row = make_fe_row(&phe, &chrom, Some(0.5), (10, 20, 30, 40));
        row.regression_type = RegressionType::ScoreTest;
        row.standard_error = None;
        match MetaContribution::classify(&row, 0, 0) {
            ContributionOutcome::NoUsableStandardError { .. } => {}
            other => panic!(
                "expected NoUsableStandardError, got {:?}",
                DebugOutcome(&other)
            ),
        }
    }

    #[test]
    fn saturated_fisher_exact_with_nonfinite_beta_is_classified_saturated() {
        // A non-degenerate FE 2x2 whose OR is 0 or +inf yields beta = ln(OR) =
        // +/-inf. This is real rare-variant signal, not an absent effect, so it
        // must classify as SaturatedFisherExact (countable) rather than NoBeta
        // (silently dropped).
        let (phe, chrom) = arcs();
        let row = make_fe_row(&phe, &chrom, Some(f32::INFINITY), (5, 0, 0, 20));
        match MetaContribution::classify(&row, 0, 0) {
            ContributionOutcome::SaturatedFisherExact => {}
            other => panic!(
                "expected SaturatedFisherExact, got {:?}",
                DebugOutcome(&other)
            ),
        }
    }

    #[test]
    fn degenerate_fisher_exact_with_nonfinite_beta_is_classified_no_beta() {
        // An all-zero 2x2 with a non-finite beta carries no signal at all and
        // must remain NoBeta so it is not counted as saturated.
        let (phe, chrom) = arcs();
        let row = make_fe_row(&phe, &chrom, Some(f32::INFINITY), (0, 0, 0, 0));
        match MetaContribution::classify(&row, 0, 0) {
            ContributionOutcome::NoBeta => {}
            other => panic!("expected NoBeta, got {:?}", DebugOutcome(&other)),
        }
    }

    /// Local debug shim so the classification tests can print the observed
    /// outcome without requiring `Debug` on the public enum (which wraps a
    /// non-Debug-friendly contribution in the `Usable` arm).
    struct DebugOutcome<'a>(&'a ContributionOutcome);

    impl std::fmt::Debug for DebugOutcome<'_> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            let name = match self.0 {
                ContributionOutcome::Usable { .. } => "Usable",
                ContributionOutcome::NoBeta => "NoBeta",
                ContributionOutcome::NoUsableStandardError { .. } => "NoUsableStandardError",
                ContributionOutcome::SaturatedFisherExact => "SaturatedFisherExact",
                ContributionOutcome::NullHeadline => "NullHeadline",
                ContributionOutcome::LowMinCellCount => "LowMinCellCount",
            };
            f.write_str(name)
        }
    }

    /// Two Fisher's exact rows, no stored SE, rounded to the published
    /// digits. The p-inversion pools to −log10 p 3.98. The default gate of 5
    /// excludes both rows, so the variant emits nothing.
    #[test]
    fn worked_example_pools_to_the_published_pins() {
        use crate::meta::aggregator::{InverseVarianceFE, VariantMetaAggregator};
        use crate::meta::cohort_resolver::CohortResolver;

        let (phe, chrom) = arcs();
        let studies = [(4.33_f32, 3.28_f64), (2.86_f32, 1.23_f64)];
        let mut from_p = Vec::new();
        for (i, (beta, neg_log10_p)) in studies.into_iter().enumerate() {
            let mut row = make_fe_row(&phe, &chrom, Some(beta), (1, 1, 1, 1));
            row.p_value = 10_f64.powf(-neg_log10_p);
            row.chi_square = None;
            row.min_cell_count = 1;
            from_p
                .push(MetaContribution::from_input_row_with(&row, i as u16, 0).expect("p inverts"));
            assert!(matches!(
                MetaContribution::classify(&row, 0, 5),
                ContributionOutcome::LowMinCellCount
            ));
        }
        let resolver = Arc::new(CohortResolver::new(vec!["pop1".into(), "pop2".into()]));
        let key = VariantKey::new(phe, Arc::from("chr1:1:A:G"));
        let result = InverseVarianceFE::new(resolver)
            .aggregate(&key, chrom, 1, &from_p)
            .expect("the published example pools");
        let from_p_log = -result.meta_p_value.log10();
        assert!(
            (from_p_log - 3.98).abs() < 0.05,
            "p-inversion −log10 p {from_p_log} is not within 0.05 of 3.98"
        );
    }

    #[test]
    fn fisher_from_p_inverts_the_worked_example_rows() {
        let (phe, chrom) = arcs();
        let cases = [(4.33_f32, 3.28_f64, 1.249_f64), (2.86, 1.23, 1.514)];
        for (beta, neg_log10_p, expected_se) in cases {
            let mut row = make_fe_row(&phe, &chrom, Some(beta), (2, 6, 10, 10));
            row.p_value = 10_f64.powf(-neg_log10_p);
            row.chi_square = None;
            let (se, resolution) = resolve_fisher_standard_error(&row);
            let got = se.expect("p inverts");
            assert!(
                (f64::from(got) - expected_se).abs() < 0.01,
                "beta {beta} SE {got} is not within 0.01 of {expected_se}"
            );
            assert_eq!(resolution, FisherSeResolution::FromP);
        }
    }

    /// A chi-square at or below the floor does not win. A usable p-value
    /// still inverts. The floor alone, with no usable p, is a drop.
    #[test]
    fn fisher_from_p_falls_through_a_floored_chi_square_to_p_value() {
        let (phe, chrom) = arcs();
        let mut row = make_fe_row(&phe, &chrom, Some(4.33), (2, 6, 10, 10));
        row.p_value = 10_f64.powf(-3.28);
        row.chi_square = Some(crate::headline_effect::CHI_SQUARE_FLOOR);
        let (se, resolution) = resolve_fisher_standard_error(&row);
        let got = se.expect("p inverts when chi-square does not win");
        assert!(
            (f64::from(got) - 1.249).abs() < 0.01,
            "floored chi-square must not block the p inversion, got {got}"
        );
        assert_eq!(resolution, FisherSeResolution::FromP);
    }

    #[test]
    fn fisher_from_p_prefers_a_finite_chi_square_over_p_value() {
        let (phe, chrom) = arcs();
        let mut row = make_fe_row(&phe, &chrom, Some(4.33), (2, 6, 10, 10));
        row.p_value = 10_f64.powf(-3.28);
        row.chi_square = Some(4.0);
        let (se, resolution) = resolve_fisher_standard_error(&row);
        let expected = (4.33_f64 / 4.0_f64.sqrt()) as f32;
        assert_eq!(se.map(f32::to_bits), Some(expected.to_bits()));
        assert_eq!(resolution, FisherSeResolution::FromP);
    }

    #[test]
    fn fisher_from_p_drops_an_unusable_p_or_beta() {
        let (phe, chrom) = arcs();
        let base_p = 10_f64.powf(-3.28);
        let cases = [
            (Some(4.33), 0.0, None, false),
            (Some(4.33), f64::NAN, None, false),
            (Some(0.0), base_p, None, false),
            (None, base_p, None, false),
            (Some(f32::NAN), base_p, None, false),
            (
                Some(4.33),
                1.0,
                Some(crate::headline_effect::CHI_SQUARE_FLOOR),
                false,
            ),
            (Some(4.33), 1.0, None, true),
        ];
        for (beta, p_value, chi_square, p_value_absent) in cases {
            let mut row = make_fe_row(&phe, &chrom, beta, (2, 6, 10, 10));
            row.p_value = p_value;
            row.p_value_absent = p_value_absent;
            row.chi_square = chi_square;
            let (se, resolution) = resolve_fisher_standard_error(&row);
            assert!(
                se.is_none(),
                "beta={beta:?} p={p_value} absent={p_value_absent}"
            );
            assert_eq!(resolution, FisherSeResolution::DroppedFromP);
        }
    }

    /// A present p of 1 is a real null association, not the missing-column
    /// stand-in. Its z is 0, so it still has no finite SE. A p just below 1
    /// inverts. The stand-in does not.
    #[test]
    fn fisher_from_p_drops_a_present_p_of_one_and_an_absent_column() {
        let (phe, chrom) = arcs();
        let mut present = make_fe_row(&phe, &chrom, Some(4.33), (2, 6, 10, 10));
        present.p_value = 1.0;
        present.p_value_absent = false;
        let (se, resolution) = resolve_fisher_standard_error(&present);
        assert!(se.is_none(), "z is 0 at p = 1, so SE is not finite");
        assert_eq!(resolution, FisherSeResolution::DroppedFromP);

        present.p_value = 1.0 - 1e-6;
        let (se, resolution) = resolve_fisher_standard_error(&present);
        let got = se.expect("a present p below 1 inverts, even when z^2 is below the floor");
        assert!(got.is_finite() && got > 0.0, "{got}");
        assert_eq!(resolution, FisherSeResolution::FromP);

        let mut absent = present;
        absent.p_value = 1.0;
        absent.p_value_absent = true;
        let (se, resolution) = resolve_fisher_standard_error(&absent);
        assert!(se.is_none());
        assert_eq!(resolution, FisherSeResolution::DroppedFromP);
    }

    #[test]
    fn fisher_se_keeps_a_stored_finite_se() {
        let (phe, chrom) = arcs();
        let mut row = make_fe_row(&phe, &chrom, Some(4.33), (10, 20, 30, 40));
        row.standard_error = Some(0.05);
        row.p_value = 10_f64.powf(-3.28);
        row.chi_square = Some(25.0);
        let (se, resolution) = resolve_fisher_standard_error(&row);
        assert_eq!(se, Some(0.05));
        assert_eq!(resolution, FisherSeResolution::Stored);
    }

    #[test]
    fn cohort_admission_rejects_mcc_below_the_threshold_and_admits_the_boundary() {
        let policy = CohortAdmission::new(5, 0);
        assert_eq!(policy.reject(4, 200), Some(AdmissionReject::MinMcc));
        assert_eq!(policy.reject(5, 200), None);
        assert_eq!(CohortAdmission::OFF.reject(0, 0), None);
    }

    #[test]
    fn cohort_admission_rejects_mac_below_the_default_and_admits_one_hundred() {
        let policy = CohortAdmission::new(0, 100);
        assert_eq!(policy.reject(5, 99), Some(AdmissionReject::MinMac));
        assert_eq!(policy.reject(5, 100), None);
    }

    #[test]
    fn cohort_admission_reports_the_first_failed_predicate() {
        let policy = CohortAdmission::new(5, 100);
        assert_eq!(policy.reject(4, 99), Some(AdmissionReject::MinMcc));
        assert_eq!(policy.reject(5, 99), Some(AdmissionReject::MinMac));
    }

    #[test]
    fn min_cohort_cell_count_admits_at_and_above_the_threshold() {
        let gate = MinCohortCellCount::new(5);
        for count in [0, 3, 4] {
            assert!(!gate.admits(count), "{count}");
        }
        for count in [5, 6] {
            assert!(gate.admits(count), "{count}");
        }
        assert!(!gate.admits(4));
        assert!(MinCohortCellCount::new(0).admits(0));
    }

    #[test]
    fn classify_excludes_a_sparse_row_before_the_se_arm() {
        let (phe, chrom) = arcs();
        let mut score = make_row(&phe, &chrom, Some(0.3), Some(0.1));
        score.regression_type = RegressionType::LinearRegression;
        score.min_cell_count = 4;
        assert!(matches!(
            MetaContribution::classify(&score, 0, 5),
            ContributionOutcome::LowMinCellCount
        ));
        assert!(matches!(
            MetaContribution::classify(&score, 0, 0),
            ContributionOutcome::Usable { .. }
        ));

        let mut fisher = make_fe_row(&phe, &chrom, Some(4.33), (2, 6, 10, 10));
        fisher.p_value = 1.0;
        fisher.min_cell_count = 2;
        assert!(matches!(
            MetaContribution::classify(&fisher, 0, 5),
            ContributionOutcome::LowMinCellCount
        ));
    }

    #[test]
    fn classify_keeps_a_null_headline_ahead_of_the_gate() {
        let (phe, chrom) = arcs();
        let mut row = make_row(&phe, &chrom, Some(0.3), Some(0.1));
        row.min_cell_count = 1;
        row.p_value = f64::NAN;
        assert!(matches!(
            MetaContribution::classify(&row, 0, 5),
            ContributionOutcome::NullHeadline
        ));
    }

    #[test]
    fn from_input_row_prefers_present_se_over_inversion() {
        // A FisherExact row that somehow carries a valid SE should use it.
        let (phe, chrom) = arcs();
        let mut row = make_fe_row(&phe, &chrom, Some(0.5), (10, 20, 30, 40));
        row.standard_error = Some(0.05);
        let c = MetaContribution::from_input_row(&row, 0).expect("usable");
        assert_eq!(c.se, 0.05);
    }

    /// A present Wald SE must not be the Firth weight. `|beta| / sqrt(chi2)`
    /// overrides it, and an already-LRT SE of the same pair is unchanged.
    #[test]
    fn firth_contribution_overrides_a_present_wald_se_with_the_lrt_se() {
        let (phe, chrom) = arcs();
        let beta = 0.25_f32;
        let chi_square = 4.0_f64;
        let wald_se = 0.4_f32;
        let mut row = make_row(&phe, &chrom, Some(beta), Some(wald_se));
        row.regression_type = RegressionType::FirthRegression;
        row.chi_square = Some(chi_square);

        let overridden = MetaContribution::from_input_row(&row, 0).expect("Firth row usable");
        let expected = (f64::from(beta).abs() / chi_square.sqrt()) as f32;
        assert_ne!(expected.to_bits(), wald_se.to_bits());
        assert_eq!(overridden.se.to_bits(), expected.to_bits());
        assert_eq!(overridden.beta, beta);

        row.standard_error = Some(expected);
        let already_lrt = MetaContribution::from_input_row(&row, 0).expect("LRT row usable");
        let rel = (f64::from(already_lrt.se) - f64::from(expected)).abs() / f64::from(expected);
        assert!(
            rel <= 1e-6,
            "already-LRT SE must match the recomputed SE, rel={rel}"
        );
    }

    #[test]
    fn firth_chi_square_at_or_below_the_floor_keeps_a_finite_stored_se() {
        let (phe, chrom) = arcs();
        let mut row = make_row(&phe, &chrom, Some(0.25), Some(0.08));
        row.regression_type = RegressionType::FirthRegression;
        for chi_square in [
            Some(0.0),
            Some(crate::headline_effect::CHI_SQUARE_FLOOR),
            Some(crate::headline_effect::CHI_SQUARE_FLOOR * 0.5),
            Some(f64::NAN),
        ] {
            row.chi_square = chi_square;
            let (se, resolution) = resolve_firth_standard_error(&row);
            assert_eq!(se, Some(0.08), "chi_square={chi_square:?}");
            assert_eq!(resolution, FirthSeResolution::WaldFallback);
        }
    }

    #[test]
    fn firth_inversion_that_is_not_a_positive_finite_width_keeps_a_stored_se() {
        let (phe, chrom) = arcs();
        let chi_square = crate::headline_effect::CHI_SQUARE_FLOOR.next_up();
        let mut row = make_row(&phe, &chrom, Some(1e38), Some(0.08));
        row.regression_type = RegressionType::FirthRegression;
        row.chi_square = Some(chi_square);
        let (se, resolution) = resolve_firth_standard_error(&row);
        assert_eq!(se, Some(0.08));
        assert_eq!(resolution, FirthSeResolution::WaldFallback);

        row.standard_error = None;
        let (se, resolution) = resolve_firth_standard_error(&row);
        assert!(se.is_none());
        assert_eq!(resolution, FirthSeResolution::Dropped);
    }

    #[test]
    fn firth_chi_square_at_the_floor_without_a_stored_se_is_dropped() {
        let (phe, chrom) = arcs();
        let mut row = make_row(&phe, &chrom, Some(0.25), None);
        row.regression_type = RegressionType::FirthRegression;
        row.chi_square = Some(crate::headline_effect::CHI_SQUARE_FLOOR);
        let (se, resolution) = resolve_firth_standard_error(&row);
        assert!(se.is_none());
        assert_eq!(resolution, FirthSeResolution::Dropped);
        assert!(matches!(
            MetaContribution::classify(&row, 0, 0),
            ContributionOutcome::NoUsableStandardError {
                firth_resolution: Some(FirthSeResolution::Dropped),
                ..
            }
        ));
    }

    /// A moderate p is invertible. Compare z, not absolute p: a floored tiny
    /// p (`~1e-323`) is not `norm_ppf(p/2)^2` of the chi-square that made it.
    #[test]
    fn firth_without_chi_square_recovers_it_from_a_moderate_p_value() {
        let (phe, chrom) = arcs();
        let beta = 0.3_f32;
        // chi2_sf(12, 1) is about 5e-4, inside the invertible band.
        let chi_square = 12.0_f64;
        let p = crate::stats::chi2_sf(chi_square, 1);
        assert!(
            (1e-4..1e-3).contains(&p),
            "recovery fixture must be a moderate p, got {p}"
        );
        let mut with_chi = make_row(&phe, &chrom, Some(beta), Some(0.5));
        with_chi.regression_type = RegressionType::FirthRegression;
        with_chi.chi_square = Some(chi_square);
        with_chi.p_value = p;
        let from_chi = MetaContribution::from_input_row(&with_chi, 0).expect("chi path");

        let mut from_p_row = make_row(&phe, &chrom, Some(beta), Some(0.5));
        from_p_row.regression_type = RegressionType::FirthRegression;
        from_p_row.chi_square = None;
        from_p_row.p_value = p;
        let from_p = MetaContribution::from_input_row(&from_p_row, 0).expect("p path");
        let z_chi = f64::from(beta).abs() / f64::from(from_chi.se);
        let z_p = f64::from(beta).abs() / f64::from(from_p.se);
        let rel = (z_chi - z_p).abs() / z_chi;
        assert!(
            rel <= 1e-6,
            "recovered z must match the chi-square z, rel={rel} z_chi={z_chi} z_p={z_p}"
        );
    }

    /// Replay stores `1.0` when the file omitted `p_value`. That sentinel is
    /// not a chi-square, so an `lrt` row with no stored SE is dropped.
    #[test]
    fn an_absent_p_value_column_does_not_invert_the_sentinel() {
        let (phe, chrom) = arcs();
        let mut row = make_row(&phe, &chrom, Some(0.3), None);
        row.regression_type = RegressionType::FirthRegression;
        row.chi_square = None;
        row.p_value = 1.0;
        row.p_value_absent = true;
        let (se, resolution) = resolve_firth_standard_error(&row);
        assert_eq!(se, None);
        assert_eq!(resolution, FirthSeResolution::Dropped);
    }

    #[test]
    fn score_spa_and_fisher_rows_are_not_recomputed_from_chi_square() {
        let (phe, chrom) = arcs();
        for regression_type in [RegressionType::ScoreTest, RegressionType::SPA] {
            let mut row = make_row(&phe, &chrom, Some(0.25), Some(0.1));
            row.regression_type = regression_type;
            row.chi_square = Some(25.0);
            let c = MetaContribution::from_input_row(&row, 0).expect("usable");
            assert_eq!(c.se, 0.1, "{:?}", row.regression_type);
        }
    }

    #[test]
    fn variant_key_shares_interned_arcs_without_allocating() {
        let (phe, _chrom) = arcs();
        let variant_id: Arc<str> = Arc::from("chr1:1:A:G");
        let key = VariantKey::new(Arc::clone(&phe), Arc::clone(&variant_id));
        assert!(Arc::ptr_eq(&key.phenotype_id, &phe));
        assert!(Arc::ptr_eq(&key.variant_id, &variant_id));
        assert_eq!(&*key.variant_id, "chr1:1:A:G");
    }
}
