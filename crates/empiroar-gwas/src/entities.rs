//! Core entities and data structures for GWAS analysis
//!
//! This module contains the fundamental data structures used throughout the GWAS
//! pipeline, including result types, configuration objects, and intermediate
//! data structures for computations.

use std::sync::Arc;

use croaring::Bitmap;
use ndarray::Array2;

use super::logistic_null_model_fit::LogisticNullFit;
pub(crate) use super::vectorized_batch_processor::{
    FisherDecision, FisherHeadline, FisherOpportunity,
};

mod effect_allele;
mod error;
mod result;

pub use error::{
    GwasError, GwasErrorKind, GwasErrorLedger, GwasErrorPayload, GwasErrorRecord,
    GwasErrorRecorder, GwasErrorSummary, GwasErrorTotals, GwasWorkUnit, LocoCoverageNumerics,
    LocoSkipCause,
};
pub use result::{emitted_headline_p_value, AssociationResult, ResultStatus};

/// Firth null model fit containing the direct linear predictor (offset).
///
/// Approximate Firth regression (Firth 1993; Mbatchou et al. 2021): the
/// Firth-penalized covariate fit is made once per phenotype and sample set
/// (and, under LOCO, per chromosome scope), and each variant then fits a
/// single Firth-penalized coefficient on the residualized genotype with this
/// linear predictor held fixed as an offset.
#[derive(Debug, Clone)]
pub struct FirthNullFit {
    /// Direct linear predictor from Firth null model: X*β_firth + LOCO_offset
    /// Shape: [n_samples]
    ///
    /// This is the offset used for single-parameter Firth optimization of individual variants.
    /// It contains the bias-corrected covariate effects plus any LOCO offsets.
    pub firth_offset: ndarray::Array1<f64>,

    /// Mapping from master sample indices to the dense storage layout used
    /// by `firth_offset`. Production fits built by the null-model precompute
    /// path carry an ancestry-specific mapping; test-only fits whose offsets
    /// are already in master sample space carry an identity mapping
    /// (`DenseIndexMap::identity(n_samples)`).
    pub dense_indexing: super::logistic_null_model_fit::DenseIndexMap,
}

/// Null model representation for binary traits.
///
/// Note: Quantitative traits are residualized on covariates up front and do
/// not require explicit null models. Only binary traits need null model
/// fitting.
///
/// Stored behind `Arc` in the processor's `null_models` cache so consumers
/// share the same fit identity instead of cloning the inner
/// `LogisticNullFit` / `FirthNullFit` on every lookup.
#[derive(Debug)]
pub enum NullModel {
    /// Logistic regression null model for binary traits (standard logistic)
    Logistic(LogisticNullFit),
    /// Firth regression null model for binary traits (Firth-penalized)
    Firth(FirthNullFit),
}

impl NullModel {
    /// Get the trait type associated with this null model
    pub fn trait_type(&self) -> &'static str {
        match self {
            NullModel::Logistic(_) => "binary",
            NullModel::Firth(_) => "binary_firth",
        }
    }

    /// Get the number of observations used in fitting
    pub fn n_observations(&self) -> usize {
        match self {
            NullModel::Logistic(fit) => fit.residuals.len(),
            NullModel::Firth(fit) => fit.firth_offset.len(),
        }
    }

    /// Get residuals for downstream processing  
    pub fn residuals(&self) -> &ndarray::Array1<f64> {
        match self {
            NullModel::Logistic(fit) => &fit.residuals,
            NullModel::Firth(_) => {
                panic!("Firth null models do not have residuals - use firth_offset instead")
            }
        }
    }
}

/// Allele counts for binary GWAS contingency structure (cases/controls × ref/alt alleles).
#[derive(Debug, Clone, Copy)]
pub struct BinaryAlleleCounts {
    pub alt_cases: u32,
    pub ref_cases: u32,
    pub alt_controls: u32,
    pub ref_controls: u32,
    pub min_cell_count: u32,
}

impl BinaryAlleleCounts {
    /// All-zero counts. Quantitative rows pass this so a single
    /// [`BinaryContingencyTable::for_row`] constructor serves both BT and QT.
    pub const ZERO: Self = Self {
        alt_cases: 0,
        ref_cases: 0,
        alt_controls: 0,
        ref_controls: 0,
        min_cell_count: 0,
    };
}

pub fn compute_binary_allele_counts(
    valid_cases: &Bitmap,
    valid_controls: &Bitmap,
    encoded_homs: &Bitmap,
    hets: &Bitmap,
) -> BinaryAlleleCounts {
    let case_alt_homs = valid_cases.and_cardinality(encoded_homs) as u32;
    let case_hets = valid_cases.and_cardinality(hets) as u32;
    let control_alt_homs = valid_controls.and_cardinality(encoded_homs) as u32;
    let control_hets = valid_controls.and_cardinality(hets) as u32;

    let alt_cases = (case_alt_homs * 2) + case_hets;
    let alt_controls = (control_alt_homs * 2) + control_hets;
    let ref_cases = (valid_cases.cardinality() as u32 * 2).saturating_sub(alt_cases);
    let ref_controls = (valid_controls.cardinality() as u32 * 2).saturating_sub(alt_controls);

    let min_cell_count = alt_cases.min(ref_cases).min(alt_controls).min(ref_controls);

    BinaryAlleleCounts {
        alt_cases,
        ref_cases,
        alt_controls,
        ref_controls,
        min_cell_count,
    }
}

/// Results of contingency table calculations for a binary phenotype and variant
///
/// Single source of truth for per-row sample-count fields reported by GWAS.
/// All emitters (Fisher, score, Firth, linear) consume a prebuilt instance; they
/// never construct one themselves. The single associated constructor
/// [`BinaryContingencyTable::for_row`] owns the invariant
/// `n + n_gt_missing == phenotype_base_count` so BT and QT cannot drift.
///
/// Field semantics (path-independent):
/// - `n` = |eligible cohort − variant.missings|, where the eligible cohort is
///   `master ∩ ancestry ∩ loco − phenotype.missing` (BT) or
///   `master ∩ ancestry ∩ loco ∩ qt_present` (QT).
/// - `n_gt_missing = |eligible cohort ∩ variant.missings| = phenotype_base_count − n`.
///   The column always counts them. The score mean-imputes them to the
///   per-SNP average when the usable-weight gate retains
///   every called carrier. When that gate drops a called carrier, those
///   missing calls are scored as dosage 0. The sample stays in the null fit.
/// - For binary rows: `n_cases = (n_alt_cases + n_ref_cases) / 2` and
///   `n_controls = n − n_cases`.
/// - For quantitative rows (`RegressionType::is_quantitative()`):
///   `n_cases = 0` and `n_controls = 0`. The case/control concept does not
///   apply, so the seam zeroes them rather than inheriting `n − 0 = n`.
///   QT emitters may still populate `n_alt_alleles`/`n_ref_alleles` and
///   `min_cell_count` from genotype buckets before writing output rows.
/// - Cell counts are computed from the same valid intersection, so
///   `2 * n_cases == n_alt_cases + n_ref_cases` holds by construction for
///   binary rows.
/// - [`BinaryContingencyTable::allele_frequencies`] reports ALT frequency over
///   those same cells. `aaf` is null only when no allele was observed.
///   `aaf_cases` / `aaf_controls` are null when `n_cases` / `n_controls` is 0,
///   which is every quantitative row and any binary arm that is entirely
///   genotype-missing. The gate reads those counts, not `regression_type`.
#[derive(Debug, Clone, Copy)]
pub struct BinaryContingencyTable {
    pub n_alt_cases: u32,
    pub n_alt_controls: u32,
    pub n_ref_cases: u32,
    pub n_ref_controls: u32,
    pub n: u32,
    pub n_cases: u32,
    pub n_controls: u32,
    pub n_alt_alleles: u32,
    pub n_ref_alleles: u32,
    pub min_cell_count: u32,
    pub n_gt_missing: u32,
}

impl BinaryContingencyTable {
    /// Single seam for per-row table construction, shared by BT and QT.
    ///
    /// `regression_type` selects the case/control semantics:
    /// - Binary regressions derive `n_cases = (alt_cases + ref_cases) / 2` and
    ///   `n_controls = n − n_cases` from `counts`.
    /// - Quantitative regressions zero both fields (case/control is undefined
    ///   for QT). Callers that pass [`BinaryAlleleCounts::ZERO`] get zero
    ///   case/control and allele cells, while `n_gt_missing = cohort.count() − n`
    ///   stays consistent with the BT path.
    #[inline]
    pub fn for_row(
        counts: &BinaryAlleleCounts,
        n: u32,
        cohort: &super::eligible_cohort::PhenotypeEligibleCohort,
        regression_type: &RegressionType,
    ) -> Self {
        let phenotype_base_count = cohort.count();
        assert!(
            n <= phenotype_base_count,
            "n must not exceed phenotype_base_count",
        );
        let n_gt_missing = phenotype_base_count - n;
        let (n_cases, n_controls) = if regression_type.is_quantitative() {
            (0, 0)
        } else {
            let n_cases = (counts.alt_cases + counts.ref_cases) / 2;
            (n_cases, n - n_cases)
        };
        Self {
            n_alt_cases: counts.alt_cases,
            n_alt_controls: counts.alt_controls,
            n_ref_cases: counts.ref_cases,
            n_ref_controls: counts.ref_controls,
            n,
            n_cases,
            n_controls,
            n_alt_alleles: counts.alt_cases + counts.alt_controls,
            n_ref_alleles: counts.ref_cases + counts.ref_controls,
            min_cell_count: counts.min_cell_count,
            n_gt_missing,
        }
    }

    /// Calculate the minor allele count (MAC).
    /// MAC = min(n_alt_alleles, n_ref_alleles)
    #[inline]
    pub fn minor_allele_count(&self) -> u32 {
        self.n_alt_alleles.min(self.n_ref_alleles)
    }

    /// ALT allele frequencies over the row's valid intersect.
    ///
    /// Overall uses the allele totals. Each arm is null when that arm has no
    /// samples (`n_cases` / `n_controls` is 0), which is how a quantitative
    /// row reports that case/control frequency does not apply. A monomorphic
    /// arm with samples is `0.0` or `1.0`, not null.
    #[inline]
    pub(crate) fn allele_frequencies(&self) -> AlleleFrequencies {
        let arm = |n: u32, alt, reference| {
            if n == 0 {
                None
            } else {
                empiroar_core::contingency::allele_frequency(alt, reference)
            }
        };
        AlleleFrequencies {
            overall: empiroar_core::contingency::allele_frequency(
                self.n_alt_alleles,
                self.n_ref_alleles,
            ),
            cases: arm(self.n_cases, self.n_alt_cases, self.n_ref_cases),
            controls: arm(self.n_controls, self.n_alt_controls, self.n_ref_controls),
        }
    }

    /// Fisher's exact p-value of the 2x2 allele table.
    #[inline]
    pub(crate) fn fisher_exact_p_value(&self) -> f64 {
        empiroar_regression::fast_fisher_exact_p_value(
            self.n_alt_cases as i32,
            self.n_ref_cases as i32,
            self.n_alt_controls as i32,
            self.n_ref_controls as i32,
        )
    }

    /// Unadjusted 2x2 cross-product odds ratio: `(a*d)/(b*c)`.
    ///
    /// Returns `None` for quantitative rows (all cells zero) so callers can
    /// uniformly call this on every row regardless of trait type.
    ///
    /// Saturation cases:
    /// - `n_alt_controls == 0` or `n_ref_cases == 0` (denominator zero):
    ///   conventionally `Some(f32::INFINITY)` — alt allele is fully
    ///   concentrated in cases.
    /// - `n_ref_controls == 0` with non-zero denominator: yields `Some(0.0)`
    ///   naturally from the divide — alt allele is fully concentrated in
    ///   controls (protective in the limit).
    #[inline]
    pub fn odds_ratio(&self) -> Option<f32> {
        let all_zero = self.n_alt_cases == 0
            && self.n_ref_cases == 0
            && self.n_alt_controls == 0
            && self.n_ref_controls == 0;
        if all_zero {
            return None;
        }
        if self.n_alt_controls == 0 || self.n_ref_cases == 0 {
            return Some(f32::INFINITY);
        }
        let or = (self.n_alt_cases as f32 * self.n_ref_controls as f32)
            / (self.n_alt_controls as f32 * self.n_ref_cases as f32);
        Some(or)
    }

    fn fisher_exact_neg_log10_p(&self) -> Option<f64> {
        let counts = empiroar_regression::ContingencyCounts::new(
            self.n_alt_cases,
            self.n_alt_controls,
            self.n_ref_cases,
            self.n_ref_controls,
        )?;
        Some(empiroar_regression::fisher_exact_two_sided_neg_log10_p(
            counts,
        ))
    }
}

/// ALT allele frequencies for one GWAS row.
///
/// `pub(crate)` because only the writer and the conditional summary consume
/// it; sumstats derives the same quantity from the counts through
/// [`empiroar_core::contingency::allele_frequency`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AlleleFrequencies {
    pub(crate) overall: Option<f64>,
    pub(crate) cases: Option<f64>,
    pub(crate) controls: Option<f64>,
}

impl AlleleFrequencies {
    /// Minor-allele frequency, `min(aaf, 1 - aaf)`. `None` when no allele
    /// was observed.
    #[inline]
    pub(crate) fn minor(&self) -> Option<f64> {
        self.overall.map(|aaf| aaf.min(1.0 - aaf))
    }
}

/// Type of regression to be used for analysis
///
/// This enumeration represents the statistical methods that can be
/// applied in the GWAS analysis. The appropriate method is selected
/// based on characteristics of the data such as minor allele frequency
/// and cell counts in the contingency table.
#[allow(clippy::upper_case_acronyms)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegressionType {
    LogisticRegression,
    FirthRegression,
    ScoreTest,
    SPA,
    FisherExact,
    /// Quantitative traits.
    LinearRegression,
    /// No regression was run.
    None,
}

impl RegressionType {
    /// Discriminant count. The meta allow-list indexes a mask by this.
    ///
    /// A variant added to [`Self::ALL`] without an [`Self::index`] arm fails
    /// the exhaustive match. An entry whose [`Self::index`] is not its
    /// position in [`Self::ALL`] fails the const check below. A variant left
    /// out of [`Self::ALL`] is not seen by that check.
    pub const COUNT: usize = Self::ALL.len();

    /// Every discriminant, in declaration order.
    ///
    /// Adding a variant without an [`Self::index`] arm fails to compile.
    /// Adding one to this array without growing the length fails to compile.
    /// An entry whose [`Self::index`] is not its position fails the const
    /// check. A variant left out of this array is not seen here.
    pub const ALL: [Self; 7] = [
        Self::LogisticRegression,
        Self::FirthRegression,
        Self::ScoreTest,
        Self::SPA,
        Self::FisherExact,
        Self::LinearRegression,
        Self::None,
    ];

    /// Unique index into [`Self::ALL`] and the allow-list mask.
    #[inline]
    pub const fn index(&self) -> usize {
        match self {
            Self::LogisticRegression => 0,
            Self::FirthRegression => 1,
            Self::ScoreTest => 2,
            Self::SPA => 3,
            Self::FisherExact => 4,
            Self::LinearRegression => 5,
            Self::None => 6,
        }
    }

    /// Inverse of [`Self::label`].
    #[must_use]
    pub fn parse_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.label() == label)
    }

    #[inline]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::LogisticRegression => "LogisticRegression",
            Self::FirthRegression => "FirthRegression",
            Self::ScoreTest => "ScoreTest",
            Self::SPA => "SPA",
            Self::FisherExact => "FisherExact",
            Self::LinearRegression => "LinearRegression",
            Self::None => "None",
        }
    }

    /// True only for quantitative-trait regressions (`LinearRegression`).
    ///
    /// `BinaryContingencyTable::for_row` consults this to decide whether to
    /// zero `n_cases`/`n_controls`: quantitative rows have no case/control
    /// concept, so emitting `n_controls = n` (the cohort size) would be wrong.
    #[inline]
    pub const fn is_quantitative(&self) -> bool {
        matches!(self, Self::LinearRegression)
    }
}

/// An [`RegressionType::ALL`] entry whose index is not its position fails
/// compilation. A variant left out of `ALL` is not seen by this check.
const _: () = {
    let mut i = 0;
    while i < RegressionType::COUNT {
        let kind = &RegressionType::ALL[i];
        if kind.index() != i {
            panic!("regression type index is not its position in ALL");
        }
        i += 1;
    }
};

/// Pair of variant and phenotype with associated metadata
///
/// This structure represents the basic unit of analysis in GWAS:
/// a single variant tested against a single phenotype.
/// It serves as an identifier for tracking results through the pipeline.
///
/// Uses Arc<str> for phenotype_id to reduce memory allocation overhead
/// when the same phenotype is tested across many variants.
#[derive(Debug, Clone)]
pub struct VariantPhenotypePair {
    pub variant_id: String,
    /// Phenotype ID using Arc<str> for memory efficiency (shared across variants)
    pub phenotype_id: Arc<str>,
}

/// Cached sample intersection result
///
/// This structure holds the intermediate results of sample intersection
/// between genotype and phenotype data. It contains bitmaps representing
/// the valid samples for each category (cases, controls, ref alleles, alt alleles)
/// which are used to compute contingency tables efficiently.
///
/// Caching these results improves performance when the same intersection
/// is needed for multiple analyses.
#[derive(Debug, Clone)]
pub struct SampleIntersection {
    pub cases: Bitmap,
    pub controls: Bitmap,
    pub ref_alleles: Bitmap,
    pub alt_alleles: Bitmap,
    pub sample_count: u32,
    pub n_dropped: u32,
    // Real allele counts by case/control status
    pub case_ref_count: u32,
    pub case_alt_count: u32,
    pub control_ref_count: u32,
    pub control_alt_count: u32,
}

/// Preprocessed data for a phenotype to avoid recalculation during batch processing
///
/// This structure contains precomputed data for a phenotype that can be reused
/// across multiple batches of variants. It includes:
/// - Fitted null model for logistic regression
/// - Valid sample information as bitmaps and vectors
/// - Case/control bitmaps and counts
/// - Subset covariate matrix for valid samples
///
/// This optimization significantly improves performance by avoiding redundant
/// null model fitting and sample processing for each batch.
#[derive(Clone)]
pub struct PhenotypePreprocessedData {
    /// Phenotype ID
    pub phenotype_id: String,
    /// Fitted null model for logistic regression
    pub null_fit: LogisticNullFit,
    /// Valid sample indices (as bitmap for efficient operations)
    pub valid_samples: Bitmap,
    /// Valid sample indices (as vector for array indexing)
    pub valid_sample_indices: Vec<u32>,
    /// Phenotype values stored as bitmap for efficient case lookup
    pub case_bitmap: Bitmap,
    /// Number of valid samples
    pub n_valid_samples: usize,
    /// Case count - for convenience and performance monitoring
    pub case_count: usize,
    /// Control count - for convenience and performance monitoring
    pub control_count: usize,
    /// Subset of covariates for valid samples only
    pub subset_covariates: Array2<f64>,
}

/// Batch processing results with detailed statistics
///
/// This structure contains not only the association results but also
/// detailed performance and processing statistics for monitoring and
/// optimization purposes.
#[derive(Debug, Clone)]
pub struct BatchProcessingResult {
    /// The association test results
    pub results: Vec<AssociationResult>,
    /// Processing time breakdown by regression type
    pub timing_stats: ProcessingTimingStats,
    /// Sample and variant statistics
    pub batch_stats: BatchStatistics,
}

/// Timing statistics for different parts of the processing pipeline
#[derive(Debug, Clone)]
pub struct ProcessingTimingStats {
    /// Total processing time in milliseconds
    pub total_time_ms: f64,
    /// Time spent on Fisher's exact tests
    pub fisher_time_ms: f64,
    /// Time spent on logistic regression
    pub logistic_time_ms: f64,
    /// Time spent on sample intersection
    pub intersection_time_ms: f64,
    /// Time spent on table generation
    pub table_generation_time_ms: f64,
}

/// Statistics about the batch being processed
#[derive(Debug, Clone)]
pub struct BatchStatistics {
    /// Number of variants processed
    pub n_variants: usize,
    /// Number of phenotypes processed
    pub n_phenotypes: usize,
    /// Total number of variant-phenotype pairs tested
    pub n_tests: usize,
    /// Number of tests using Fisher's exact test
    pub n_fisher_tests: usize,
    /// Number of tests using logistic regression
    pub n_logistic_tests: usize,
    /// Number of tests skipped or failed
    pub n_skipped_tests: usize,
}

/// Emitted rows counted by terminal `regression_type`. Each row lands in at
/// most one counter. A `LogisticRegression` or `None` row, or a `FisherExact`
/// row without a route stamp, lands in none; `results_count` still counts it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RegressionCounts {
    /// Number of terminal score-test rows (no SPA/Firth correction replaced the headline)
    pub n_score_tests: u64,
    /// Number of terminal SPA-corrected rows (disjoint from `n_score_tests`)
    pub n_spa_tests: u64,
    /// Number of terminal Firth-regression rows (disjoint from score/SPA buckets)
    pub n_firth_regressions: u64,
    /// Number of terminal Fisher's exact test rows
    pub n_fisher_exact: u64,
    /// `n_fisher_exact` split by the rule that chose Fisher. Absent on a
    /// document written before the split.
    #[serde(default)]
    pub n_fisher_exact_by_route: FisherRouteCounts,
    /// Number of terminal linear-regression rows (quantitative traits)
    pub n_linear_regressions: u64,
}

impl RegressionCounts {
    /// One emitted row, counted by its terminal `regression_type`.
    ///
    /// A `FisherExact` row is split by the route stamped at emit. A missing
    /// stamp is a producer bug and is not classified from `error_kind`.
    pub(crate) fn count_row(
        &mut self,
        regression_type: &RegressionType,
        fisher_route: Option<FisherRoute>,
    ) {
        match regression_type {
            RegressionType::ScoreTest => self.n_score_tests += 1,
            RegressionType::SPA => self.n_spa_tests += 1,
            RegressionType::FirthRegression => self.n_firth_regressions += 1,
            RegressionType::FisherExact => {
                debug_assert!(
                    fisher_route.is_some(),
                    "FisherExact row reached the counter without a route stamp"
                );
                if let Some(route) = fisher_route {
                    self.n_fisher_exact += 1;
                    self.n_fisher_exact_by_route.record(route);
                }
            }
            RegressionType::LinearRegression => self.n_linear_regressions += 1,
            RegressionType::LogisticRegression | RegressionType::None => {}
        }
    }

    pub(crate) fn add(&mut self, other: &Self) {
        let Self {
            n_score_tests,
            n_spa_tests,
            n_firth_regressions,
            n_fisher_exact,
            n_fisher_exact_by_route,
            n_linear_regressions,
        } = other;
        self.n_score_tests += n_score_tests;
        self.n_spa_tests += n_spa_tests;
        self.n_firth_regressions += n_firth_regressions;
        self.n_fisher_exact += n_fisher_exact;
        self.n_fisher_exact_by_route.add(n_fisher_exact_by_route);
        self.n_linear_regressions += n_linear_regressions;
    }

    /// Rows across every counter.
    pub(crate) fn total(&self) -> u64 {
        self.by_label().iter().map(|(_, rows)| rows).sum()
    }

    /// Every counter as `(regression_type label, rows)`, in the order the
    /// end-of-run summary lists them.
    pub(crate) fn by_label(&self) -> [(&'static str, u64); 5] {
        [
            (RegressionType::ScoreTest.label(), self.n_score_tests),
            (RegressionType::SPA.label(), self.n_spa_tests),
            (
                RegressionType::FirthRegression.label(),
                self.n_firth_regressions,
            ),
            (RegressionType::FisherExact.label(), self.n_fisher_exact),
            (
                RegressionType::LinearRegression.label(),
                self.n_linear_regressions,
            ),
        ]
    }

    /// Whether a counter only binary traits reach holds rows.
    pub(crate) fn has_binary_rows(&self) -> bool {
        self.total() > self.n_linear_regressions
    }
}

/// Regression statistics for a sample set (per-sample-set metadata output):
/// terminal-provenance counts and total processing time.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RegressionStatistics {
    #[serde(flatten)]
    pub counts: RegressionCounts,
    /// Total processing time in seconds for this sample set
    pub processing_time_seconds: f64,
}

/// One phenotype's emitted rows inside one sample set.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PhenotypeRegressionStats {
    pub phenotype_id: String,
    /// Rows written, including any whose type has no counter in `counts`.
    pub results_count: u64,
    #[serde(flatten)]
    pub counts: RegressionCounts,
}

/// The rule that made a row's terminal type `FisherExact`. Stamped from the
/// [`FisherOpportunity`] that emitted, not read back from `error_kind`.
/// Score computation and a failed fit share [`Self::FailedFit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FisherRoute {
    FewSamples,
    CalledCell,
    SparseCorrection,
    FailedFit,
    NoNullModel,
}

impl FisherRoute {
    pub(crate) fn of_opportunity(opportunity: &FisherOpportunity<'_>) -> Self {
        match opportunity {
            FisherOpportunity::FewSamples => Self::FewSamples,
            FisherOpportunity::LowCalledCell { .. } => Self::CalledCell,
            FisherOpportunity::SparseCorrection { .. } => Self::SparseCorrection,
            FisherOpportunity::ScoreError | FisherOpportunity::FailedFit { .. } => Self::FailedFit,
            FisherOpportunity::NoNullModel { .. } => Self::NoNullModel,
        }
    }
}

/// `FisherExact` rows counted by [`FisherRoute`]. The fields sum to
/// `n_fisher_exact`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FisherRouteCounts {
    pub few_samples: u64,
    pub called_cell: u64,
    pub sparse_correction: u64,
    pub failed_fit: u64,
    pub no_null_model: u64,
}

impl FisherRouteCounts {
    pub(crate) fn record(&mut self, route: FisherRoute) {
        let slot = match route {
            FisherRoute::FewSamples => &mut self.few_samples,
            FisherRoute::CalledCell => &mut self.called_cell,
            FisherRoute::SparseCorrection => &mut self.sparse_correction,
            FisherRoute::FailedFit => &mut self.failed_fit,
            FisherRoute::NoNullModel => &mut self.no_null_model,
        };
        *slot += 1;
    }

    pub(crate) fn add(&mut self, other: &Self) {
        self.few_samples += other.few_samples;
        self.called_cell += other.called_cell;
        self.sparse_correction += other.sparse_correction;
        self.failed_fit += other.failed_fit;
        self.no_null_model += other.no_null_model;
    }

    #[cfg(test)]
    pub(crate) fn total(&self) -> u64 {
        self.few_samples
            + self.called_cell
            + self.sparse_correction
            + self.failed_fit
            + self.no_null_model
    }
}

impl RegressionStatistics {
    /// Check if any regressions were performed
    pub fn has_regressions(&self) -> bool {
        self.counts.total() > 0
    }
}

#[cfg(test)]
mod contingency_table_constructor_tests {
    use super::*;
    use crate::eligible_cohort::PhenotypeEligibleCohort;
    use croaring::Bitmap;

    fn allele_counts(
        alt_cases: u32,
        ref_cases: u32,
        alt_controls: u32,
        ref_controls: u32,
    ) -> BinaryAlleleCounts {
        BinaryAlleleCounts {
            alt_cases,
            ref_cases,
            alt_controls,
            ref_controls,
            min_cell_count: alt_cases.min(ref_cases).min(alt_controls).min(ref_controls),
        }
    }

    fn cohort_with_count(phenotype_base_count: u32) -> PhenotypeEligibleCohort {
        let mut bm = Bitmap::new();
        for i in 0..phenotype_base_count {
            bm.add(i);
        }
        PhenotypeEligibleCohort::build(bm, None, |_, _| {})
    }

    /// Convenience: build a binary-trait row. Any non-quantitative
    /// `RegressionType` is equivalent here because the seam only branches on
    /// `is_quantitative()`.
    fn binary_row(
        counts: &BinaryAlleleCounts,
        n: u32,
        cohort: &PhenotypeEligibleCohort,
    ) -> BinaryContingencyTable {
        BinaryContingencyTable::for_row(counts, n, cohort, &RegressionType::ScoreTest)
    }

    fn quantitative_row(
        counts: &BinaryAlleleCounts,
        n: u32,
        cohort: &PhenotypeEligibleCohort,
    ) -> BinaryContingencyTable {
        BinaryContingencyTable::for_row(counts, n, cohort, &RegressionType::LinearRegression)
    }

    #[test]
    fn for_row_derives_n_cases_and_n_controls_from_allele_counts() {
        // 100 cases, 200 controls -> 2 * n_cases = 200 alleles, 2 * n_controls = 400 alleles.
        let counts = allele_counts(50, 150, 80, 320);
        let cohort = cohort_with_count(350);
        let table = binary_row(&counts, /* n */ 300, &cohort);

        assert_eq!(table.n, 300);
        assert_eq!(table.n_cases, 100, "(alt_cases + ref_cases) / 2");
        assert_eq!(table.n_controls, 200, "n - n_cases");
        assert_eq!(table.n_gt_missing, 50, "phenotype_base_count - n");
        assert_eq!(table.n_alt_alleles, 130);
        assert_eq!(table.n_ref_alleles, 470);
        assert_eq!(table.min_cell_count, 50);
    }

    #[test]
    fn for_row_satisfies_two_n_cases_equals_alt_plus_ref() {
        let counts = allele_counts(13, 27, 41, 79);
        let n =
            (counts.alt_cases + counts.ref_cases + counts.alt_controls + counts.ref_controls) / 2;
        let cohort = cohort_with_count(n);
        let table = binary_row(&counts, n, &cohort);

        assert_eq!(2 * table.n_cases, table.n_alt_cases + table.n_ref_cases);
        assert_eq!(
            2 * table.n_controls,
            table.n_alt_controls + table.n_ref_controls
        );
        assert_eq!(table.n_gt_missing, 0);
    }

    #[test]
    fn for_row_n_plus_n_gt_missing_equals_phenotype_base_count() {
        let counts = allele_counts(2, 18, 30, 70);
        let cohort = cohort_with_count(100);
        let table = binary_row(&counts, /* n */ 60, &cohort);
        assert_eq!(table.n + table.n_gt_missing, 100);
    }

    #[test]
    fn for_row_zeros_n_cases_and_n_controls_for_quantitative() {
        // Regression guard: on the QT path `BinaryAlleleCounts::ZERO` plus a
        // non-empty cohort would produce `n_controls = n` (the entire cohort)
        // because `n_cases = 0` ⇒ `n - 0 = n`. With the regression-type-aware
        // seam, QT rows must report `n_controls = 0`.
        let cohort = cohort_with_count(1000);
        let table = quantitative_row(&BinaryAlleleCounts::ZERO, /* n */ 920, &cohort);

        assert_eq!(table.n, 920);
        assert_eq!(table.n_gt_missing, 80);
        assert_eq!(table.n_cases, 0);
        assert_eq!(table.n_controls, 0, "QT rows have no controls");
        assert_eq!(table.n_alt_cases, 0);
        assert_eq!(table.n_alt_controls, 0);
        assert_eq!(table.n_ref_cases, 0);
        assert_eq!(table.n_ref_controls, 0);
        assert_eq!(table.n_alt_alleles, 0);
        assert_eq!(table.n_ref_alleles, 0);
        assert_eq!(table.min_cell_count, 0);
    }

    #[test]
    fn for_row_keeps_qt_case_control_zero_even_with_nonzero_counts() {
        let cohort = cohort_with_count(100);
        let counts = BinaryAlleleCounts {
            alt_cases: 7,
            ref_cases: 9,
            alt_controls: 11,
            ref_controls: 13,
            min_cell_count: 7,
        };
        let table = quantitative_row(&counts, /* n */ 80, &cohort);

        assert_eq!(table.n, 80);
        assert_eq!(table.n_gt_missing, 20);
        assert_eq!(table.n_cases, 0, "QT rows must keep cases at zero");
        assert_eq!(table.n_controls, 0, "QT rows must keep controls at zero");
        assert_eq!(table.n_alt_alleles, 18);
        assert_eq!(table.n_ref_alleles, 22);
        assert_eq!(table.min_cell_count, 7);
    }

    #[test]
    fn allele_frequencies_bt_hand_computed() {
        // 3/6 cases, 3/8 controls, 6/14 overall.
        let counts = allele_counts(3, 3, 3, 5);
        let cohort = cohort_with_count(7);
        let table = binary_row(&counts, 7, &cohort);
        let frequencies = table.allele_frequencies();
        assert_eq!(frequencies.overall, Some(6.0 / 14.0));
        assert_eq!(frequencies.cases, Some(3.0 / 6.0));
        assert_eq!(frequencies.controls, Some(3.0 / 8.0));
    }

    #[test]
    fn allele_frequencies_qt_null_case_control() {
        // QT zeroes the arms, then the emitter overwrites the totals.
        let cohort = cohort_with_count(8);
        let mut table = quantitative_row(&BinaryAlleleCounts::ZERO, 7, &cohort);
        table.n_alt_alleles = 6;
        table.n_ref_alleles = 8;
        let frequencies = table.allele_frequencies();
        assert_eq!(frequencies.overall, Some(6.0 / 14.0));
        assert_eq!(frequencies.cases, None);
        assert_eq!(frequencies.controls, None);
    }

    #[test]
    fn allele_frequencies_qt_ignores_nonzero_cells() {
        // for_row copies non-zero cells for QT but still zeroes n_cases and
        // n_controls. The arm gate must follow those counts, not the cells.
        let cohort = cohort_with_count(100);
        let counts = BinaryAlleleCounts {
            alt_cases: 7,
            ref_cases: 9,
            alt_controls: 11,
            ref_controls: 13,
            min_cell_count: 7,
        };
        let table = quantitative_row(&counts, 80, &cohort);
        let frequencies = table.allele_frequencies();
        assert_eq!(frequencies.overall, Some(18.0 / 40.0));
        assert_eq!(frequencies.cases, None);
        assert_eq!(frequencies.controls, None);
    }

    #[test]
    fn allele_frequencies_null_when_arm_empty() {
        // Every case is genotype-missing: n_cases is 0, so aaf_cases is null
        // even though the overall frequency is defined.
        let counts = allele_counts(0, 0, 4, 6);
        let cohort = cohort_with_count(5);
        let table = binary_row(&counts, 5, &cohort);
        assert_eq!(table.n_cases, 0);
        let frequencies = table.allele_frequencies();
        assert_eq!(frequencies.overall, Some(4.0 / 10.0));
        assert_eq!(frequencies.cases, None);
        assert_eq!(frequencies.controls, Some(4.0 / 10.0));
    }

    #[test]
    fn allele_frequencies_all_zero_table_is_all_none() {
        let cohort = cohort_with_count(1);
        let table = binary_row(&BinaryAlleleCounts::ZERO, 0, &cohort);
        let frequencies = table.allele_frequencies();
        assert_eq!(frequencies.overall, None);
        assert_eq!(frequencies.cases, None);
        assert_eq!(frequencies.controls, None);
    }

    #[test]
    fn for_row_handles_zero_n_gt_missing_when_cohort_equals_n() {
        let counts = allele_counts(5, 5, 5, 5);
        let cohort = cohort_with_count(10);
        let table = binary_row(&counts, /* n */ 10, &cohort);
        assert_eq!(table.n_gt_missing, 0);
        assert_eq!(table.n_cases, 5);
        assert_eq!(table.n_controls, 5);
    }

    #[test]
    #[should_panic(expected = "n must not exceed phenotype_base_count")]
    fn for_row_asserts_n_le_phenotype_base_count() {
        let counts = allele_counts(0, 0, 0, 0);
        let cohort = cohort_with_count(10);
        let _ = binary_row(&counts, /* n */ 11, &cohort);
    }

    #[test]
    fn odds_ratio_computes_cross_product_for_well_formed_table() {
        // a=20, b=10, c=30, d=60 -> (20*60)/(10*30) = 4.0
        let counts = allele_counts(20, 10, 30, 60);
        let cohort = cohort_with_count(60);
        let table = binary_row(&counts, /* n */ 60, &cohort);
        let or = table.odds_ratio().expect("well-formed table has finite OR");
        assert!((or - 4.0).abs() < 1e-6, "expected OR=4.0, got {or}");
    }

    #[test]
    fn odds_ratio_returns_zero_when_n_ref_controls_is_zero() {
        // Numerator zero, denominator non-zero: alt is fully concentrated in
        // controls (protective in the limit). OR = (a * 0) / (b * c) = 0.
        let counts = allele_counts(5, 5, 5, 0);
        let cohort = cohort_with_count(8);
        let table = binary_row(&counts, /* n */ 8, &cohort);
        assert_eq!(table.odds_ratio(), Some(0.0_f32));
    }

    #[test]
    fn odds_ratio_returns_zero_when_n_alt_cases_is_zero() {
        // Numerator zero, denominator non-zero: alt absent from cases.
        // OR = (0 * d) / (b * c) = 0.
        let counts = allele_counts(0, 5, 5, 5);
        let cohort = cohort_with_count(8);
        let table = binary_row(&counts, /* n */ 8, &cohort);
        assert_eq!(table.odds_ratio(), Some(0.0_f32));
    }

    #[test]
    fn odds_ratio_returns_infinity_when_n_ref_cases_is_zero() {
        // Denominator zero: every case carries alt. OR = (a * d) / (b * 0) -> +inf.
        let counts = allele_counts(5, 0, 5, 5);
        let cohort = cohort_with_count(8);
        let table = binary_row(&counts, /* n */ 8, &cohort);
        assert_eq!(table.odds_ratio(), Some(f32::INFINITY));
    }

    #[test]
    fn odds_ratio_returns_infinity_when_n_alt_controls_is_zero() {
        // Denominator zero: alt absent from controls (every alt carrier is a
        // case). OR = (a * d) / (0 * c) -> +inf.
        let counts = allele_counts(5, 5, 0, 5);
        let cohort = cohort_with_count(8);
        let table = binary_row(&counts, /* n */ 8, &cohort);
        assert_eq!(table.odds_ratio(), Some(f32::INFINITY));
    }

    #[test]
    fn odds_ratio_returns_infinity_when_singleton_alt_concentrated_in_cases() {
        // The canonical "1 alt case, 0 alt controls" saturation: alt is
        // concentrated in cases, denominator goes to 0, OR -> +inf.
        let counts = allele_counts(1, 100, 0, 100);
        let cohort = cohort_with_count(100);
        let table = binary_row(&counts, /* n */ 100, &cohort);
        assert_eq!(table.odds_ratio(), Some(f32::INFINITY));
    }

    #[test]
    fn odds_ratio_returns_zero_when_singleton_alt_concentrated_in_controls() {
        // Mirror of the singleton-cases case: 0 alt cases, 1 alt control.
        // Numerator goes to 0, OR = 0.
        let counts = allele_counts(0, 100, 1, 100);
        let cohort = cohort_with_count(100);
        let table = binary_row(&counts, /* n */ 100, &cohort);
        assert_eq!(table.odds_ratio(), Some(0.0_f32));
    }

    #[test]
    fn odds_ratio_returns_none_for_quantitative_row() {
        let cohort = cohort_with_count(100);
        let table = quantitative_row(&BinaryAlleleCounts::ZERO, /* n */ 100, &cohort);
        assert_eq!(table.odds_ratio(), None);
    }

    #[test]
    fn regression_type_is_quantitative_only_for_linear() {
        assert!(RegressionType::LinearRegression.is_quantitative());
        assert!(!RegressionType::LogisticRegression.is_quantitative());
        assert!(!RegressionType::FirthRegression.is_quantitative());
        assert!(!RegressionType::ScoreTest.is_quantitative());
        assert!(!RegressionType::SPA.is_quantitative());
        assert!(!RegressionType::FisherExact.is_quantitative());
        assert!(!RegressionType::None.is_quantitative());
    }

    #[test]
    fn regression_type_indexes_are_declaration_order_and_unique() {
        let indexes: Vec<usize> = RegressionType::ALL
            .iter()
            .map(RegressionType::index)
            .collect();
        assert_eq!(indexes, (0..RegressionType::COUNT).collect::<Vec<_>>());
    }

    #[test]
    fn regression_type_label_maps_spa_to_wire_value() {
        assert_eq!(RegressionType::SPA.label(), "SPA");
        assert_eq!(RegressionType::ScoreTest.label(), "ScoreTest");
        assert_eq!(RegressionType::FirthRegression.label(), "FirthRegression");
        assert_eq!(RegressionType::FisherExact.label(), "FisherExact");
        assert_eq!(RegressionType::LinearRegression.label(), "LinearRegression");
        assert_eq!(
            RegressionType::LogisticRegression.label(),
            "LogisticRegression"
        );
        assert_eq!(RegressionType::None.label(), "None");
    }

    #[test]
    fn regression_statistics_has_regressions_counts_spa() {
        let stats = RegressionStatistics {
            counts: RegressionCounts {
                n_spa_tests: 2,
                ..Default::default()
            },
            processing_time_seconds: 1.0,
        };
        assert!(stats.has_regressions());
        assert_eq!(stats.counts.total(), 2);

        let all = RegressionStatistics {
            counts: RegressionCounts {
                n_score_tests: 1,
                n_spa_tests: 1,
                n_firth_regressions: 1,
                n_fisher_exact: 1,
                n_fisher_exact_by_route: Default::default(),
                n_linear_regressions: 1,
            },
            processing_time_seconds: 0.0,
        };
        assert_eq!(all.counts.total(), 5);
    }

    /// The sidecar keeps the flat `regression_stats` shape after the counts
    /// moved into their own value.
    #[test]
    fn regression_statistics_serializes_flat() {
        let stats = RegressionStatistics {
            counts: RegressionCounts {
                n_score_tests: 3,
                ..Default::default()
            },
            processing_time_seconds: 1.5,
        };
        let json = serde_json::to_value(&stats).unwrap();
        assert_eq!(json["n_score_tests"], 3);
        assert_eq!(json["processing_time_seconds"], 1.5);
        assert!(json.get("counts").is_none());
        let back: RegressionStatistics = serde_json::from_value(json).unwrap();
        assert_eq!(back.counts.n_score_tests, 3);
    }

    #[test]
    fn by_label_lists_every_counter_in_display_order() {
        let mut counts = RegressionCounts::default();
        counts.count_row(&RegressionType::LinearRegression, None);
        counts.count_row(&RegressionType::ScoreTest, None);
        counts.count_row(&RegressionType::ScoreTest, None);
        counts.count_row(&RegressionType::None, None);
        assert_eq!(
            counts.by_label(),
            [
                ("ScoreTest", 2),
                ("SPA", 0),
                ("FirthRegression", 0),
                ("FisherExact", 0),
                ("LinearRegression", 1)
            ]
        );
        assert_eq!(counts.total(), 3);
        assert!(counts.has_binary_rows());
        assert!(!RegressionCounts {
            n_linear_regressions: 4,
            ..Default::default()
        }
        .has_binary_rows());
    }
}
