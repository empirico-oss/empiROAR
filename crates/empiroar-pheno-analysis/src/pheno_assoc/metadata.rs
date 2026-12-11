//! Run-level metadata for pheno-assoc.
//!
//! The analysis-specific payload ([`PhenoAssocAnalysisMetadata`]) carries
//! inputs, parameters, per-sample-set/per-column dimensions, timing, and the
//! drained error summary. The run's [`empiroar_runtime::run_metadata::RunSession`]
//! wraps it in the shared envelope and writes a single JSONL line under
//! `<output_root>/metadata/pheno_assoc_run__{run_id}.jsonl`, matching the
//! GWAS/WGR/meta convention so the SDK `JsonlMetadataEngine` discovers it.

use std::collections::BTreeMap;

use empiroar_repos::covariate_repo::CovariateMissingnessMetadata;
use empiroar_runtime::run_metadata::RunKind;
use empiroar_storage::create_storage_backend;
use serde::{Deserialize, Serialize};

use crate::pheno_assoc::correlation_gate::CorrelationGate;

/// Sidecar identity: `analysis_type = "pheno_assoc"`, written to
/// `pheno_assoc_run__{run_id}.jsonl` (the SDK `PhenoAssocResults._RUN_PREFIX`).
pub const PHENO_ASSOC_RUN: RunKind = RunKind::new("pheno_assoc", "pheno_assoc_run");

/// Inputs section: the resolved paths that fed the run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhenoAssocInputs {
    pub predictor_data_path: String,
    pub response_data_path: String,
    pub output_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub covariate_data_path: Option<String>,
}

/// Which axes had their quantitative columns z-scored.
///
/// A pair rather than two loose bools so the legacy single-flag fallback lives
/// in one place instead of being re-derived per field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct NormalizeAxes {
    // Flattened into `PhenoAssocParameters`, so these carry the axis prefix the
    // wire format needs rather than relying on the container for context.
    #[serde(rename = "normalize_predictors")]
    pub predictors: bool,
    #[serde(rename = "normalize_responses")]
    pub responses: bool,
}

impl NormalizeAxes {
    /// Both axes set the same way, which is what the superseded run-wide
    /// `normalize` flag meant.
    pub fn both(normalize: bool) -> Self {
        Self {
            predictors: normalize,
            responses: normalize,
        }
    }
}

/// Serialized field names, so the reader and the `#[serde(flatten)]` writer
/// cannot drift apart.
const NORMALIZE_PREDICTORS_KEY: &str = "normalize_predictors";
const NORMALIZE_RESPONSES_KEY: &str = "normalize_responses";
/// The superseded run-wide flag. Retained for *reading* older sidecars only; no
/// code path writes it.
const LEGACY_NORMALIZE_KEY: &str = "normalize";

/// Read the per-axis flags, falling back to the superseded run-wide `normalize`
/// key when *both* per-axis ones are absent.
///
/// The old flag applied to quantitative columns on both axes, so mapping it onto
/// both is a faithful reading rather than a guess. Defaulting the per-axis
/// fields to `false` instead would report every pre-split run as having
/// normalized nothing — a silent wrong answer for exactly the runs a consumer
/// most needs to interpret, since the default was `true`.
///
/// Exactly three shapes are reachable, because both writers emit their whole
/// parameter object in one `serde_json::to_string` of a struct with non-optional
/// flags:
///
/// - both per-axis keys — every sidecar written since the axis split;
/// - `normalize` alone — every sidecar written by the shipped engine before it;
/// - neither — a document that predates normalization being recorded at all,
///   read as "no information" rather than failing, since a metadata read must
///   not break on a document this old.
///
/// One axis key without the other is not one of them. No writer can produce it,
/// so it means the document was truncated or hand-edited, and the legacy flag
/// cannot repair it: filling the missing axis from `normalize` (or from `false`)
/// would emit a value that no run ever recorded, indistinguishable from a
/// recorded one. That is strictly worse than refusing to parse — a corrupt
/// sidecar should surface as a corrupt sidecar — so this case is a hard
/// deserialization error.
fn normalize_axes_or_legacy_flag<'de, D>(deserializer: D) -> Result<NormalizeAxes, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error as _;

    let raw = BTreeMap::<String, serde_json::Value>::deserialize(deserializer)?;
    let flag = |key: &str| raw.get(key).and_then(serde_json::Value::as_bool);

    match (
        flag(NORMALIZE_PREDICTORS_KEY),
        flag(NORMALIZE_RESPONSES_KEY),
    ) {
        (Some(predictors), Some(responses)) => Ok(NormalizeAxes {
            predictors,
            responses,
        }),
        // Neither per-axis key: the legacy run-wide flag if present, else no
        // information at all.
        (None, None) => Ok(NormalizeAxes::both(
            flag(LEGACY_NORMALIZE_KEY).unwrap_or(false),
        )),
        (present, _) => {
            let (found, missing) = if present.is_some() {
                (NORMALIZE_PREDICTORS_KEY, NORMALIZE_RESPONSES_KEY)
            } else {
                (NORMALIZE_RESPONSES_KEY, NORMALIZE_PREDICTORS_KEY)
            };
            Err(D::Error::custom(format!(
                "pheno-assoc run metadata has `{found}` but not `{missing}`; no writer emits \
                 one axis flag without the other, so this document is corrupt and the missing \
                 axis cannot be recovered"
            )))
        }
    }
}

/// Parameters section: the knobs that shaped the analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhenoAssocParameters {
    pub num_threads: usize,
    pub block_size: usize,
    pub min_samples: usize,
    /// Whether each axis's quantitative columns were z-scored. Recorded
    /// separately because the axes are normalized independently, so a single
    /// value could not describe a run that standardized only one of them.
    ///
    /// A sidecar written when this was one run-wide `normalize` flag is read
    /// with that flag's value applied to *both* axes, which is exactly what it
    /// meant (see [`normalize_axes_or_legacy_flag`]).
    #[serde(flatten, deserialize_with = "normalize_axes_or_legacy_flag")]
    pub normalize_axes: NormalizeAxes,
    pub logistic_ols_fallback: bool,
    /// Whether per-response covariate screening ran. Recorded so a consumer can
    /// tell "no covariates were dropped" from "screening never ran", which are
    /// indistinguishable from an empty remediation list alone.
    pub covariate_preflight_auto_remediate: bool,
    /// Whether incomplete covariate samples were dropped rather than failing the
    /// run. Defaults to false when reading a sidecar written before the flag
    /// existed.
    #[serde(default)]
    pub allow_missing_covariates: bool,
    /// The effective p-value reporting floor. Recorded so a result set is
    /// self-describing: a consumer seeing a p-value exactly equal to this knows
    /// it was floored rather than computed, and can recover the true value from
    /// `test_statistic`.
    pub output_min_p: f64,
    /// The preflight gate in force, or absent when no term was configured.
    ///
    /// `Option` rather than a sentinel, and `skip_serializing_if` rather than
    /// always-emitted, for two reasons: an old sidecar deserializes unchanged, and
    /// "no gate ran" stays distinguishable from "a gate ran at some thresholds". A
    /// run whose results are missing rows must say so in its own metadata, which is
    /// what makes a gated output set self-describing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation_gate: Option<PhenoAssocGateParameters>,
    pub write_mode: String,
    pub sample_id_column: String,
    /// Columns the model used. `None` on an intercept-only run, and on a
    /// failed run that never opened the covariate file.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub covariate_list: Option<Vec<String>>,
}

/// The preflight gate's per-term thresholds as recorded on a run.
///
/// Each term is absent when it was not configured, so the sidecar reads as the
/// list of statistics that could decline a pair — which is exactly what a consumer
/// comparing two output sets needs, since the gate decides *which rows exist*.
///
/// # Why the whole gate is recorded rather than only the terms that fired
///
/// A configured term can be inert for a whole run: `adjusted_p` is unavailable for
/// every pair of a covariate-free run, because there is nothing to adjust for, so
/// an adjusted-only gate there declines nothing. That run's outputs are identical
/// to an ungated run's, and without this field the only way to tell the two apart
/// would be wall clock. Recording what was *asked for* makes the inert case visible
/// instead of invisible.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhenoAssocGateParameters {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adjusted_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unadjusted_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fisher_p: Option<f64>,
}

impl PhenoAssocGateParameters {
    /// Project the run's resolved gate, or `None` when no term is configured.
    ///
    /// Takes the *effective* gate (post-validation), so a run whose configured
    /// threshold was out of range records the term as off rather than reporting a
    /// number the fits never used.
    pub fn from_gate(gate: CorrelationGate) -> Option<Self> {
        gate.is_enabled().then(|| Self {
            adjusted_p: gate.adjusted_p_threshold(),
            unadjusted_p: gate.unadjusted_p_threshold(),
            fisher_p: gate.fisher_p_threshold(),
        })
    }
}

/// One response column whose covariate design was screened down before fitting.
///
/// Only responses that actually lost a column are recorded, so an empty list
/// with `covariate_preflight_auto_remediate = true` means every design was
/// already fittable.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhenoAssocCovariateRemediation {
    pub response_id: String,
    /// Covariate names dropped for this response, in design column order.
    pub dropped_covariates: Vec<String>,
    /// Why they were dropped: `low_contrast`, `rank_deficiency`, or `separation`.
    pub reason: String,
    /// Whether dropping them produced a fittable design (`remediated`) or the
    /// design remained unusable (`unrescuable`).
    pub outcome: String,
}

/// Per-model-kind pair counts (how many pairs used each regression model).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PairModelCounts {
    pub linear: usize,
    pub logistic: usize,
}

/// Per-sample-set dimensions and cohort accounting.
///
/// pheno-assoc analyzes a single named sample set per run, but the shape
/// mirrors the GWAS/WGR `sample_sets` list so downstream consumers branch
/// uniformly.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhenoAssocSampleSetMetadata {
    pub sample_set_id: String,
    /// Master (complete-input-intersection) sample count.
    pub intersected_sample_count: usize,
    /// Samples with a fully-valid covariate row (equals master count for the
    /// intercept-only design).
    pub covariate_valid_sample_count: usize,
    pub n_predictors: usize,
    /// Response columns *requested* on the response axis.
    pub n_responses: usize,
    /// Response columns this run actually visited: `n_responses` less the
    /// partitions `append-skip-existing` pruned before any data was read. Equal
    /// to `n_responses` in every other write mode.
    ///
    /// Recorded because `results_count` and `n_self_pairs_skipped` both range
    /// over visited pairs, so the requested axis alone cannot reconcile them.
    /// Absent from sidecars written before this field existed, where it
    /// deserializes as zero — see [`PhenoAssocAnalysisMetadata::n_responses_fit`]
    /// for why zero is the honest default there.
    #[serde(default)]
    pub n_responses_fit: usize,
    /// Number of covariate columns in the design (excludes the intercept).
    pub n_covariates: usize,
    /// Completeness of the sample-set universe against used covariates.
    /// Present whenever covariates were used, including all-zero drops.
    /// Absent for intercept-only runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariate_missingness: Option<CovariateMissingnessMetadata>,
    /// Result rows written for this sample set: one per visited (predictor,
    /// response) pair, less the pairs skipped as self-pairs (see
    /// `n_self_pairs_skipped`).
    pub results_count: usize,
    pub output_partition_root: String,
    pub pair_model_counts: PairModelCounts,
}

/// Drained error-ledger summary (totals only, self-contained for JSON).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PhenoAssocExceptionSummary {
    /// Result rows emitted with an exception caveat (e.g. logistic OLS
    /// fallback).
    pub n_rows_with_exceptions: u64,
    /// Distinct pairs that produced no estimate (failure disposition).
    pub work_units_with_failures: u64,
    /// Per-exception-kind row counts (stable snake_case kind name -> count).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub exceptions_per_kind: BTreeMap<String, u64>,
    /// Per-failure-kind work-unit counts.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub failures_per_kind: BTreeMap<String, u64>,
    /// Distinct pairs carrying a diagnostic record — a pair that was declined
    /// on purpose rather than attempted and failed (e.g. `preflight_screened`).
    ///
    /// Reported separately from `work_units_with_failures` precisely so a run
    /// that screens most of its grid does not read as a run that failed most of
    /// it. Defaults to zero for a sidecar written before diagnostics existed.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub work_units_with_diagnostics: u64,
    /// Per-diagnostic-kind work-unit counts.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub diagnostics_per_kind: BTreeMap<String, u64>,
}

/// `skip_serializing_if` predicate for `u64` counts that are absent when zero,
/// so a run with no diagnostics serialises byte-identically to a sidecar written
/// before the field existed. Sibling of [`is_zero`], which serves the `usize`
/// counts; serde resolves the predicate by name, so the two cannot share one.
fn is_zero_u64(value: &u64) -> bool {
    *value == 0
}

/// Coarse run timing in wall-clock seconds. `total_seconds` is the run's total
/// wall clock (also stored on the envelope); the phase splits let perf
/// consumers attribute cost. `load_seconds` covers only the once-per-run
/// resident inputs (sample intersection, covariates, column-name discovery);
/// per-block predictor/response column reads are streamed inside the fit loop
/// and therefore fall under `fit_seconds`, which is the wall time of the
/// rayon-parallel, prefetch-overlapped fit blocks (includes scheduling and
/// streamed IO), not aggregate CPU time.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhenoAssocTiming {
    pub total_seconds: f64,
    pub load_seconds: f64,
    pub fit_seconds: f64,
    pub write_seconds: f64,
}

/// Verbose cost attribution for one run, emitted only by builds with the
/// `pheno-assoc-profiling` feature enabled.
///
/// **Temporary.** This exists to answer where `PhenoAssocTiming::fit_seconds`
/// goes; it is expected to be removed once the bottlenecks it finds are fixed.
/// Deliberately a separate object rather than new fields on
/// [`PhenoAssocTiming`], so removing it is one field deletion and the stable
/// four-number timing surface (and its consumers) stay untouched.
///
/// # Reading these numbers
///
/// - Everything under `pair_phases` is **aggregate CPU time summed across rayon
///   workers**, not wall clock. It is expected to exceed `fit_seconds`, by up to
///   roughly the worker count. A value exceeding `fit_seconds * threads` is a
///   bug, not a finding.
/// - `block_io` load seconds are measured on the prefetch helper thread and
///   therefore **overlap** the fit they run behind; they are not subtractable
///   from `fit_seconds`. The `*_stall_seconds` figures are the part that did cost
///   wall clock: the fit loop blocked waiting for IO.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhenoAssocProfile {
    /// Pairs that contributed phase measurements. Should equal the run's row
    /// count; a shortfall means pairs returned before being instrumented.
    pub pairs_measured: u64,
    pub block_io: PhenoAssocBlockIoProfile,
    pub pair_phases: PhenoAssocPairPhaseProfile,
    pub screening: PhenoAssocScreenProfile,
    /// What the preflight gate declined, split by model kind. Omitted on a run
    /// that recorded nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation_gate: Option<PhenoAssocGateProfile>,
    pub staging: PhenoAssocStagingProfile,
    pub saturation: PhenoAssocSaturationProfile,
}

/// Pairs the preflight gate declined, split by the model that would have run.
///
/// # Why a separate profile rather than reading the iteration histogram
///
/// The histogram's `screened` column already counts declines, but only for
/// **logistic** pairs -- it is bucketed by IRLS iteration count, and an OLS pair
/// has none. Since the correlation gate covers the quantitative path (unlike the
/// 2x2 screen it replaced), a linear decline would otherwise be counted nowhere at
/// all, and the gate's reach on a quantitative run would be invisible except as
/// wall clock.
///
/// The split by kind is the actionable part: a logistic decline avoids up to
/// `MAX_ITER` passes over the cohort, while a linear one avoids a single direct
/// solve. Equal counts on the two axes are very unequal savings, so a combined
/// total would mis-size the gate on any mixed run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PhenoAssocGateProfile {
    /// Logistic pairs declined before IRLS. The expensive kind to skip.
    pub declined_logistic: u64,
    /// Linear pairs declined before the OLS slope. Cheaper per pair, but the only
    /// coverage the screen otherwise lacks.
    pub declined_linear: u64,
}

#[cfg(feature = "pheno-assoc-profiling")]
impl PhenoAssocGateProfile {
    /// Whether any pair was declined. Used to omit the field on a run whose gate
    /// was off or never fired, rather than emitting zeros that read as a measured
    /// "the gate declined nothing" when no gate ran at all — the parameters block
    /// is where that distinction lives.
    pub(crate) fn is_empty(&self) -> bool {
        self.declined_logistic == 0 && self.declined_linear == 0
    }
}

/// Per-axis block IO cost, separating overlapped load from real stall.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhenoAssocBlockIoProfile {
    pub predictor_load_seconds: f64,
    pub predictor_loads: u64,
    /// Columns materialized, summed over loads. Exceeds the axis width when the
    /// axis is re-read: this is the direct measure of block re-read cost.
    pub predictor_columns_loaded: u64,
    pub predictor_stall_seconds: f64,
    pub response_load_seconds: f64,
    pub response_loads: u64,
    pub response_columns_loaded: u64,
    pub response_stall_seconds: f64,
}

/// The five phases of one pair fit, summed over all pairs and workers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhenoAssocPairPhaseProfile {
    /// Complete-case cohort rebuild.
    pub cohort_seconds: f64,
    /// Cohort design/vector assembly.
    pub fill_seconds: f64,
    /// Covariate residualization (Cholesky of `Z'Z` per pair).
    pub residualize_seconds: f64,
    pub correlation_seconds: f64,
    /// OLS slope or logistic IRLS. Split by kind via the existing
    /// `pair_model_counts` denominators.
    pub regression_seconds: f64,
    /// Time in the Fisher's-exact kernel, excluded from `regression_seconds`.
    ///
    /// Its own line because the kernel's cost is not a per-table constant: it walks
    /// the hypergeometric support, so it scales with the margins (measured 222
    /// iterations at n=1,000 rising to ~2,524 at n=450,939).
    ///
    /// Paid by **every** binary-on-binary pair with a readable 2x2, whether or not
    /// any gate term reads it, since `fisher_p` became an unconditional output
    /// column. So this is the price of the column rather than the price of
    /// gating, and it is what a change making the column conditional again --
    /// or to cap the support walk -- has to be argued against. Measured at 13.7
    /// ns/iteration, 0.09% of a fit. Zero on a run with no binary-on-binary pairs.
    #[serde(default)]
    pub fisher_seconds: f64,
    /// Hypergeometric support size summed over every table the kernel walked.
    ///
    /// `fisher_seconds / fisher_support_total` is ns-per-iteration, which is what
    /// projects the kernel's cost to other cohort sizes. Without it,
    /// `fisher_seconds` alone cannot distinguish "the kernel is slow" from "these
    /// tables were large".
    #[serde(default)]
    pub fisher_support_total: u64,
    /// IRLS iterations summed over logistic pairs. Already computed by
    /// `logistic_irls` and discards; iterations per pair is the
    /// strongest single predictor of BT cost.
    pub irls_iterations: u64,
    /// Step-halving attempts inside IRLS. A large ratio to `irls_iterations`
    /// means the Newton step is repeatedly overshooting.
    pub irls_step_halvings: u64,
    /// Iteration counts bucketed and cross-tabulated against separation status.
    ///
    /// The mean above cannot distinguish "half the pairs sit at the cap" from
    /// "most converge at 8 and a few run to 50", and those two want opposite
    /// fixes. Omitted on builds/runs that recorded nothing so the field can be
    /// removed with the rest of the temporary surface.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iteration_histogram: Option<PhenoAssocIterationHistogram>,
}

/// Per-pair IRLS iteration counts bucketed by cost and split by whether the
/// pair's 2x2 cross-tab shows separation.
///
/// The split is the actionable part. Iterations spent on a *separated* pair are
/// pure waste: no finite estimate exists, so the cross-tab could have rejected the
/// pair for free. Iterations on an *ordinary* pair are the solver genuinely
/// working, and reducing those needs a different intervention (initialization,
/// tolerance) that a separation check cannot touch. A single histogram without the
/// split would size neither.
///
/// Only logistic pairs are counted; OLS has no iteration to bucket.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PhenoAssocIterationHistogram {
    /// Pairs whose cross-tab has every cell comfortably populated.
    pub ordinary: PhenoAssocIterationBuckets,
    /// Pairs with a thin (but non-empty) cell: the MLE is near the boundary.
    /// Measured, never rejected -- see `pheno_assoc::contingency`.
    pub quasi_separated: PhenoAssocIterationBuckets,
    /// Pairs with an empty cell, where the MLE diverges and no finite estimate
    /// exists.
    pub separated: PhenoAssocIterationBuckets,
    /// Logistic pairs whose separation status could not be determined because at
    /// least one axis is quantitative, so no 2x2 table exists.
    pub unclassified: PhenoAssocIterationBuckets,
}

// Accumulation is only ever performed by the profiler, which is compiled out in a
// default build. The *types* stay unconditional so the sidecar still deserializes
// a profiled run's metadata anywhere.
#[cfg(feature = "pheno-assoc-profiling")]
impl PhenoAssocIterationHistogram {
    /// Fold another histogram in, class by class.
    pub(crate) fn merge(&mut self, other: &Self) {
        self.ordinary.merge(&other.ordinary);
        self.quasi_separated.merge(&other.quasi_separated);
        self.separated.merge(&other.separated);
        self.unclassified.merge(&other.unclassified);
    }

    /// Whether any pair was recorded at all. Used to omit the field entirely on a
    /// run with no logistic pairs, rather than emitting four zero blocks that
    /// would read as a measured result.
    pub(crate) fn is_empty(&self) -> bool {
        self.ordinary.pairs == 0
            && self.quasi_separated.pairs == 0
            && self.separated.pairs == 0
            && self.unclassified.pairs == 0
    }
}

/// Iteration-count buckets for one separation class.
///
/// Bucket edges are fixed rather than configurable: they exist to answer one
/// question (is the cost a broad shift or a tail at the cap?) and comparing runs
/// requires they not move.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PhenoAssocIterationBuckets {
    /// 1-5 iterations: the well-conditioned regime.
    pub iters_1_5: u64,
    pub iters_6_10: u64,
    pub iters_11_20: u64,
    pub iters_21_49: u64,
    /// Pairs that exhausted `MAX_ITER` rather than converging. Every one is a
    /// fit that ran to the cap and reported whatever iterate it happened to hold.
    pub iters_at_cap: u64,
    /// Pairs in this class, and their summed iterations, so a share of total
    /// iteration cost is computable without re-deriving it from bucket midpoints.
    pub pairs: u64,
    pub iterations: u64,
    /// Pairs in this class the preflight gate declined.
    ///
    /// This cross-tab is the actionable part of the gate's instrumentation: it
    /// answers whether the gate is firing on **ordinary** pairs, where it saves a
    /// genuine multi-iteration fit, or on **quasi-separated** ones that IRLS would
    /// have bailed out of cheaply anyway — in which case the measured speedup is
    /// smaller than the declined-pair count suggests.
    ///
    /// A subset of `pairs`, not a separate class: a declined pair still has a
    /// cross-tab status, so giving it its own histogram row would break the
    /// invariant that the four classes partition the logistic pairs.
    ///
    /// **Logistic pairs only**, because this whole histogram is bucketed by IRLS
    /// iteration count. Declines on the quantitative path — which the correlation
    /// gate reaches and the 2x2 screen could not — are counted in
    /// [`PhenoAssocGateProfile`] instead. Named for the mechanism rather than the
    /// statistic, so the field survived the screen it was introduced for being
    /// replaced.
    #[serde(default)]
    pub screened: u64,
}

#[cfg(feature = "pheno-assoc-profiling")]
impl PhenoAssocIterationBuckets {
    /// Credit one logistic pair's iteration count to the right bucket.
    ///
    /// `screened` records whether the preflight gate declined the pair, so the
    /// gate's reach is visible *within* each separation class rather than only
    /// as a run total.
    pub(crate) fn add(&mut self, iterations: u32, screened: bool) {
        self.pairs += 1;
        self.iterations += u64::from(iterations);
        if screened {
            self.screened += 1;
        }
        // `0` shares the first bucket with `1-5`: a zero means the fit produced no
        // iterate (an OLS fallback, or a pre-check rejection), which is the
        // cheapest possible outcome and belongs at the cheap end rather than in a
        // bucket of its own that would only ever be read as "1-5, plus".
        match iterations {
            0..=5 => self.iters_1_5 += 1,
            6..=10 => self.iters_6_10 += 1,
            11..=20 => self.iters_11_20 += 1,
            21..=49 => self.iters_21_49 += 1,
            _ => self.iters_at_cap += 1,
        }
    }

    /// Fold another accumulator in, for the worker-local -> shared merge.
    pub(crate) fn merge(&mut self, other: &Self) {
        self.iters_1_5 += other.iters_1_5;
        self.iters_6_10 += other.iters_6_10;
        self.iters_11_20 += other.iters_11_20;
        self.iters_21_49 += other.iters_21_49;
        self.iters_at_cap += other.iters_at_cap;
        self.pairs += other.pairs;
        self.iterations += other.iterations;
        self.screened += other.screened;
    }
}

/// Per-response covariate screening cost. Memoized by `response_id`, so cost is
/// `O(n_responses)`, not per pair -- `screen_cache_hits` makes that visible.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhenoAssocScreenProfile {
    pub screen_seconds: f64,
    pub screen_calls: u64,
    pub screen_cache_hits: u64,
}

/// Staging write cost, from the engine side and the staging repository side.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhenoAssocStagingProfile {
    pub store_batch_seconds: f64,
    /// Calls into staging. The scheduler batches one call per response per
    /// predictor block, so this is `n_predictor_blocks x n_responses` -- and,
    /// because each batch carries a single `response_id`, it should equal
    /// `staged_files_written`.
    pub store_batch_calls: u64,
    /// Rows offered to staging. The staging repository partitions by
    /// `response_id`, so a batch spanning R responses would become R files:
    /// compare against `staged_files_written` to size write amplification.
    pub store_batch_rows: u64,
    /// Staged parquet files the background writer actually created.
    ///
    /// `staged_rows_written / staged_files_written` near `1.0` means every staged
    /// file holds a single row: each one costs a `create` + Arrow writer + close,
    /// and they are all written by one background thread. Measured at exactly
    /// `1.0` before the scheduler grouped its batches by response, when a
    /// predictor-keyed batch fanned out into one file per row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub staged_files_written: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub staged_rows_written: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_rows_per_staged_file: Option<f64>,
    /// Per-step breakdown of `write_seconds`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finalize: Option<PhenoAssocFinalizeProfile>,
}

/// The six steps behind `PhenoAssocTiming::write_seconds`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhenoAssocFinalizeProfile {
    pub writer_join_seconds: f64,
    pub pending_compaction_seconds: f64,
    pub wait_for_compactions_seconds: f64,
    pub final_compaction_seconds: f64,
    pub coordinator_shutdown_seconds: f64,
    pub cleanup_seconds: f64,
    pub total_seconds: f64,
}

/// Observables for "were the workers actually busy?".
///
/// A predictor block narrower than the pool cannot saturate it regardless of how
/// fast the fits are, which distinguishes a slow-fit problem from a starved-pool
/// problem.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhenoAssocSaturationProfile {
    pub rayon_threads: u64,
    pub blocks_fit: u64,
    pub mean_predictor_block_columns: f64,
    pub min_predictor_block_columns: u64,
    pub mean_min_chunk: f64,
}

/// One axis column's accumulated cost, for the temporary distribution sidecar.
///
/// `total_seconds` sums every pair this column took part in -- the streaming loop
/// re-reads the inner axis once per outer block, so that is many pairs. Per-fit
/// cost is `mean_pair_seconds`, not `total_seconds`.
#[cfg(feature = "pheno-assoc-profiling")]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhenoAssocAxisCost {
    pub id: String,
    pub pairs: u64,
    pub total_seconds: f64,
    pub max_pair_seconds: f64,
    pub mean_pair_seconds: f64,
    pub irls_iterations: u64,
    pub logistic_pairs: u64,
    /// Response axis only; `None` for predictors.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_cases: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_controls: Option<u64>,
}

/// One retained slow pair, for the temporary distribution sidecar.
#[cfg(feature = "pheno-assoc-profiling")]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhenoAssocSlowPair {
    pub predictor_id: String,
    pub response_id: String,
    pub total_seconds: f64,
    pub cohort_seconds: f64,
    pub fill_seconds: f64,
    pub residualize_seconds: f64,
    pub correlation_seconds: f64,
    pub regression_seconds: f64,
    pub is_logistic: bool,
    pub irls_iterations: u64,
    pub irls_step_halvings: u64,
}

/// Analysis-specific payload embedded under `analysis_specific`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhenoAssocAnalysisMetadata {
    pub inputs: PhenoAssocInputs,
    pub parameters: PhenoAssocParameters,
    pub total_results_count: usize,
    pub n_predictors: usize,
    /// Response columns *requested* on the response axis.
    pub n_responses: usize,
    /// Response columns this run actually visited (see
    /// [`PhenoAssocSampleSetMetadata::n_responses_fit`]). The row-count identity
    /// below is stated against this, not `n_responses`.
    ///
    /// Deserializes as zero for a sidecar written before the field existed. That
    /// is deliberate rather than defaulting to `n_responses`: serde cannot see a
    /// sibling field, and silently substituting the requested axis would restate
    /// the very falsehood this field exists to fix. Zero is out of range for a
    /// run that fit anything, so a consumer can detect "not recorded".
    #[serde(default)]
    pub n_responses_fit: usize,
    pub sample_set_ids: Vec<String>,
    pub sample_sets: Vec<PhenoAssocSampleSetMetadata>,
    pub timing: PhenoAssocTiming,
    /// Verbose cost attribution. `None` unless the run was produced by a build
    /// with `pheno-assoc-profiling` enabled, so a default build serializes
    /// exactly as it did before this field existed. Temporary; see
    /// [`PhenoAssocProfile`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<PhenoAssocProfile>,
    pub exception_summary: PhenoAssocExceptionSummary,
    /// Per-response covariate screening actions, sorted by `response_id`.
    /// Omitted from JSON when nothing was dropped, so a run without screening
    /// (or one whose designs were all fittable) serializes exactly as before.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariate_remediations: Vec<PhenoAssocCovariateRemediation>,
    /// Fitted column id -> the covariate name excluded whenever that column is
    /// the pair's own predictor or response.
    ///
    /// Self-covariate exclusion is always on, so this is the only run-level
    /// record of which columns had their design narrowed. Restricted to columns
    /// this run actually fits, so it is actionable rather than a restatement of
    /// the covariate list. `BTreeMap` keeps the serialized order deterministic;
    /// omitted from JSON when empty, so a run with no collision serializes
    /// exactly as before.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub self_covariate_exclusions: BTreeMap<String, String>,
    /// Pairs skipped because the predictor and the response are the same column.
    ///
    /// Recorded so a consumer can reconcile `total_results_count` against the
    /// grid this run visited without re-deriving the axis intersection:
    ///
    /// ```text
    /// total_results_count = n_predictors * n_responses_fit - n_self_pairs_skipped
    /// ```
    ///
    /// Counted over the pairs this run actually visited, which is why the
    /// identity uses `n_responses_fit` rather than the requested `n_responses`.
    /// On an `append-skip-existing` resume a pruned response yields neither a row
    /// nor a diagonal skip, so the requested axis would over-count the grid by
    /// exactly `n_predictors * (n_responses - n_responses_fit)`.
    ///
    /// Omitted from JSON when zero, so a run with disjoint axes serializes
    /// exactly as before.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub n_self_pairs_skipped: usize,
}

/// `skip_serializing_if` predicate for count fields that are absent when zero.
fn is_zero(value: &usize) -> bool {
    *value == 0
}

/// Raw run facts the engine captures, before they are shaped into the nested
/// metadata payload. Keeping assembly in [`build_pheno_assoc_metadata`] leaves
/// `run_pheno_assoc` as orchestration only (SRP): it gathers these scalars and
/// hands them over, rather than composing the `analysis_specific` tree inline.
pub struct PhenoAssocRunFacts {
    pub output_root: String,
    pub inputs: PhenoAssocInputs,
    pub parameters: PhenoAssocParameters,
    pub sample_set_id: String,
    pub n_master_samples: usize,
    pub covariate_valid_sample_count: usize,
    /// Present whenever covariates were used, including all-zero drops.
    pub covariate_missingness: Option<CovariateMissingnessMetadata>,
    pub n_predictors: usize,
    pub n_responses: usize,
    /// Response columns actually visited, after `append-skip-existing` pruning.
    pub n_responses_fit: usize,
    pub n_covariates: usize,
    pub rows_written: usize,
    pub pair_model_counts: PairModelCounts,
    pub timing: PhenoAssocTiming,
    /// Verbose cost attribution, `None` on a default (unprofiled) build.
    pub profile: Option<PhenoAssocProfile>,
    pub exception_summary: PhenoAssocExceptionSummary,
    /// Per-response covariate screening actions. Empty unless screening ran and
    /// dropped something.
    pub covariate_remediations: Vec<PhenoAssocCovariateRemediation>,
    /// Fitted column id -> excluded covariate name. Empty unless a fitted
    /// column is also a covariate.
    pub self_covariate_exclusions: BTreeMap<String, String>,
    /// Pairs skipped because both axes are the same column. Zero unless the
    /// predictor and response column lists overlap.
    pub n_self_pairs_skipped: usize,
}

/// Shape the flat run facts into the nested [`PhenoAssocAnalysisMetadata`].
///
/// pheno-assoc analyzes a single named sample set per run, so the
/// `sample_sets` list holds exactly one entry (shaped like GWAS/WGR so
/// downstream consumers branch uniformly).
pub fn build_pheno_assoc_metadata(facts: PhenoAssocRunFacts) -> PhenoAssocAnalysisMetadata {
    let sample_set = PhenoAssocSampleSetMetadata {
        sample_set_id: facts.sample_set_id.clone(),
        intersected_sample_count: facts.n_master_samples,
        covariate_valid_sample_count: facts.covariate_valid_sample_count,
        n_predictors: facts.n_predictors,
        n_responses: facts.n_responses,
        n_responses_fit: facts.n_responses_fit,
        n_covariates: facts.n_covariates,
        covariate_missingness: facts.covariate_missingness,
        results_count: facts.rows_written,
        output_partition_root: format!(
            "{}/sample_set_id={}",
            facts.output_root, facts.sample_set_id
        ),
        pair_model_counts: facts.pair_model_counts,
    };

    PhenoAssocAnalysisMetadata {
        inputs: facts.inputs,
        parameters: facts.parameters,
        total_results_count: facts.rows_written,
        n_predictors: facts.n_predictors,
        n_responses: facts.n_responses,
        n_responses_fit: facts.n_responses_fit,
        sample_set_ids: vec![facts.sample_set_id],
        sample_sets: vec![sample_set],
        timing: facts.timing,
        profile: facts.profile,
        exception_summary: facts.exception_summary,
        covariate_remediations: facts.covariate_remediations,
        self_covariate_exclusions: facts.self_covariate_exclusions,
        n_self_pairs_skipped: facts.n_self_pairs_skipped,
    }
}

/// Empty payload for a run that failed after the id was assigned.
///
/// Inputs known at assignment are recorded; counters stay zero so a later
/// lookup can tell this id from a run that never started.
pub fn failed_run_payload(
    config: &crate::pheno_assoc::PhenoAssocConfig,
) -> PhenoAssocAnalysisMetadata {
    PhenoAssocAnalysisMetadata {
        inputs: PhenoAssocInputs {
            predictor_data_path: config.predictor_data_path.clone(),
            response_data_path: config.response_data_path.clone(),
            output_path: config.output_path.clone(),
            covariate_data_path: config.covariate_data_path.clone(),
        },
        parameters: PhenoAssocParameters {
            num_threads: config.num_threads,
            block_size: config.block_size,
            min_samples: config.effective_min_samples(),
            normalize_axes: NormalizeAxes {
                predictors: config.normalize_predictors,
                responses: config.normalize_responses,
            },
            logistic_ols_fallback: config.logistic_ols_fallback,
            covariate_preflight_auto_remediate: config.covariate_preflight_auto_remediate,
            allow_missing_covariates: config.allow_missing_covariates,
            output_min_p: config.effective_p_value_floor().min_p(),
            correlation_gate: None,
            write_mode: config.write_mode.to_string(),
            sample_id_column: config.sample_id_column.clone(),
            covariate_list: config.covariate_list.clone(),
        },
        total_results_count: 0,
        n_predictors: 0,
        n_responses: 0,
        n_responses_fit: 0,
        sample_set_ids: vec![config.sample_set_id.clone()],
        sample_sets: Vec::new(),
        timing: PhenoAssocTiming {
            total_seconds: 0.0,
            load_seconds: 0.0,
            fit_seconds: 0.0,
            write_seconds: 0.0,
        },
        profile: None,
        exception_summary: PhenoAssocExceptionSummary::default(),
        covariate_remediations: Vec::new(),
        self_covariate_exclusions: BTreeMap::new(),
        n_self_pairs_skipped: 0,
    }
}

/// Relative path of the temporary per-axis cost distribution artifact.
pub fn pheno_assoc_profile_relative_path(run_id: &str) -> String {
    format!("metadata/pheno_assoc_profile__{run_id}.json")
}

/// Write the verbose cost distribution beside the run-metadata sidecar.
///
/// A separate artifact rather than a field on the envelope: at production width
/// this is thousands of per-column rows, which does not belong in a document the
/// SDK, the perf gate, and the e2e checks all parse. Temporary, like the rest of
/// the profiling surface.
///
/// A failure here is logged, not propagated: losing a diagnostic artifact
/// must never fail a run that produced correct results. A remote root
/// consumes the accepted storage policy, and the best-effort write only
/// warns when that policy is missing.
pub fn write_pheno_assoc_profile_distribution(output_root: &str, run_id: &str, json: &str) {
    let root = output_root.trim_end_matches('/');
    let storage = match create_storage_backend(root) {
        Ok(storage) => storage,
        Err(e) => {
            log::warn!("could not write pheno-assoc profile distribution: {e}");
            return;
        }
    };
    let metadata_dir = storage.join_path(root, "metadata");
    if let Err(e) = storage.create_dir_all(&metadata_dir) {
        log::warn!("could not create metadata dir for profile distribution: {e}");
        return;
    }
    let path = storage.join_path(root, &pheno_assoc_profile_relative_path(run_id));
    match storage.write_file(&path, json.as_bytes().to_vec()) {
        Ok(()) => log::info!("wrote pheno-assoc profile distribution to {path}"),
        Err(e) => log::warn!("could not write pheno-assoc profile distribution: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_runtime::run_metadata::{
        read_run_metadata, EnvelopeErrorTotals, ResourceProfileSummary, RunAnnotations, RunId,
        RunReport, RunSession,
    };
    use empiroar_storage::{LocalStorageBackend, WriteMode};
    use tempfile::tempdir;

    fn sample_analysis() -> PhenoAssocAnalysisMetadata {
        let mut exceptions_per_kind = BTreeMap::new();
        exceptions_per_kind.insert("logistic_ols_fallback".to_string(), 2);
        PhenoAssocAnalysisMetadata {
            inputs: PhenoAssocInputs {
                predictor_data_path: "predictors/".to_string(),
                response_data_path: "responses/".to_string(),
                output_path: "out/".to_string(),
                covariate_data_path: Some("cov/".to_string()),
            },
            parameters: PhenoAssocParameters {
                num_threads: 8,
                block_size: 512,
                min_samples: 3,
                normalize_axes: NormalizeAxes::both(true),
                logistic_ols_fallback: true,
                covariate_preflight_auto_remediate: false,
                allow_missing_covariates: false,
                output_min_p: f64::MIN_POSITIVE,
                correlation_gate: None,
                write_mode: "error-if-exists".to_string(),
                sample_id_column: "person_id".to_string(),
                covariate_list: Some(vec!["age".to_string(), "sex".to_string()]),
            },
            total_results_count: 6,
            n_predictors: 3,
            n_responses: 2,
            n_responses_fit: 2,
            sample_set_ids: vec!["all_samples".to_string()],
            sample_sets: vec![PhenoAssocSampleSetMetadata {
                sample_set_id: "all_samples".to_string(),
                intersected_sample_count: 100,
                covariate_valid_sample_count: 98,
                n_predictors: 3,
                n_responses: 2,
                n_responses_fit: 2,
                n_covariates: 2,
                covariate_missingness: None,
                results_count: 6,
                output_partition_root: "out/sample_set_id=all_samples".to_string(),
                pair_model_counts: PairModelCounts {
                    linear: 3,
                    logistic: 3,
                },
            }],
            timing: PhenoAssocTiming {
                total_seconds: 12.5,
                load_seconds: 3.0,
                fit_seconds: 8.5,
                write_seconds: 1.0,
            },
            profile: None,
            exception_summary: PhenoAssocExceptionSummary {
                n_rows_with_exceptions: 2,
                work_units_with_failures: 1,
                exceptions_per_kind,
                failures_per_kind: BTreeMap::new(),
                work_units_with_diagnostics: 0,
                diagnostics_per_kind: BTreeMap::new(),
            },
            covariate_remediations: Vec::new(),
            self_covariate_exclusions: BTreeMap::new(),
            n_self_pairs_skipped: 0,
        }
    }

    /// The payload, resource profile, and error totals land in one envelope
    /// line under the pheno-assoc prefix, and the payload reads back typed.
    #[test]
    fn a_report_writes_one_envelope_line_that_round_trips_the_payload() {
        let dir = tempdir().unwrap();
        let root = dir.path().to_str().unwrap();
        let annotations = RunAnnotations {
            run_id: Some(RunId::parse("run-1").unwrap()),
            description: Some("predictor screen".to_string()),
            tags: vec!["ci".to_string()],
        };
        let totals = EnvelopeErrorTotals {
            work_units_with_failures: 1,
            ..EnvelopeErrorTotals::default()
        };
        let profile = ResourceProfileSummary {
            mem_resident_min_gib: 1.0,
            mem_resident_max_gib: 4.0,
            mem_resident_mean_gib: 2.5,
            cpu_min_pct: 10.0,
            cpu_max_pct: 780.0,
            cpu_mean_pct: 400.0,
        };
        RunSession::open(PHENO_ASSOC_RUN, annotations, root, WriteMode::ErrorIfExists)
            .unwrap()
            .with_parameter_report(
                crate::pheno_assoc::parameter_report::parameter_report(
                    &crate::pheno_assoc::config::PhenoAssocConfig {
                        predictor_data_path: "predictors/".into(),
                        response_data_path: "responses/".into(),
                        covariate_data_path: Some("cov/".into()),
                        output_path: root.to_string(),
                        predictors: None,
                        responses: None,
                        covariate_list: None,
                        sample_id_column: "person_id".into(),
                        sample_set_id: "all_samples".into(),
                        block_size: 512,
                        min_samples: None,
                        normalize_predictors: true,
                        normalize_responses: true,
                        logistic_ols_fallback: true,
                        covariate_preflight_auto_remediate: false,
                        allow_missing_covariates: false,
                        output_min_p: None,
                        correlation_gate_adjusted_p: None,
                        correlation_gate_unadjusted_p: None,
                        correlation_gate_fisher_p: None,
                        write_mode: WriteMode::ErrorIfExists,
                        num_threads: 1,
                        annotations: empiroar_runtime::run_metadata::RunAnnotations::default(),
                        resource_profile_enabled: false,
                        resource_profile_interval_seconds: 10.0,
                        resource_profile_output_timeseries: None,
                    },
                    &std::collections::BTreeSet::new(),
                    empiroar_runtime::parameter_report::ParameterSource::Cli,
                    false,
                )
                .expect("report"),
            )
            .run(
                |_| {
                    let report = RunReport::ok(sample_analysis())
                        .with_resource_profile(Some(profile))
                        .with_error_totals(Some(totals));
                    Ok::<_, Box<dyn std::error::Error>>(((), report))
                },
                || unreachable!("work succeeded"),
            )
            .unwrap();

        let entries: Vec<_> = std::fs::read_dir(dir.path().join("metadata"))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(entries, ["pheno_assoc_run__run-1.jsonl"]);

        let value =
            read_run_metadata(&LocalStorageBackend::new(), root, PHENO_ASSOC_RUN, "run-1").unwrap();
        assert_eq!(value["analysis_type"], "pheno_assoc");
        assert_eq!(value["status"], "completed_with_failures");
        assert_eq!(value["error_totals"]["work_units_with_failures"], 1);
        assert_eq!(value["description"], "predictor screen");
        assert_eq!(value["resource_profile"]["mem_resident_max_gib"], 4.0);
        let analysis = &value["analysis_specific"];
        assert_eq!(analysis["sample_sets"][0]["intersected_sample_count"], 100);
        assert_eq!(analysis["sample_sets"][0]["pair_model_counts"]["linear"], 3);
        assert_eq!(analysis["timing"]["fit_seconds"], 8.5);
        assert_eq!(
            analysis["exception_summary"]["exceptions_per_kind"]["logistic_ols_fallback"],
            2
        );
        let back: PhenoAssocAnalysisMetadata =
            serde_json::from_value(analysis.clone()).expect("payload deserializes");
        assert_eq!(back.total_results_count, 6);
        assert_eq!(back.sample_sets.len(), 1);
    }

    fn sample_facts() -> PhenoAssocRunFacts {
        let mut exceptions_per_kind = BTreeMap::new();
        exceptions_per_kind.insert("logistic_ols_fallback".to_string(), 2);
        PhenoAssocRunFacts {
            output_root: "out".to_string(),
            inputs: PhenoAssocInputs {
                predictor_data_path: "p/".to_string(),
                response_data_path: "o/".to_string(),
                output_path: "out/".to_string(),
                covariate_data_path: None,
            },
            parameters: PhenoAssocParameters {
                num_threads: 4,
                block_size: 256,
                min_samples: 3,
                normalize_axes: NormalizeAxes::both(true),
                logistic_ols_fallback: true,
                covariate_preflight_auto_remediate: false,
                allow_missing_covariates: false,
                output_min_p: f64::MIN_POSITIVE,
                correlation_gate: None,
                write_mode: "overwrite".to_string(),
                sample_id_column: "person_id".to_string(),
                covariate_list: None,
            },
            sample_set_id: "all_samples".to_string(),
            n_master_samples: 50,
            covariate_valid_sample_count: 50,
            covariate_missingness: None,
            n_predictors: 3,
            n_responses: 2,
            n_responses_fit: 2,
            n_covariates: 0,
            rows_written: 6,
            pair_model_counts: PairModelCounts {
                linear: 4,
                logistic: 2,
            },
            timing: PhenoAssocTiming {
                total_seconds: 5.0,
                load_seconds: 1.0,
                fit_seconds: 3.5,
                write_seconds: 0.5,
            },
            profile: None,
            exception_summary: PhenoAssocExceptionSummary {
                n_rows_with_exceptions: 2,
                work_units_with_failures: 0,
                exceptions_per_kind,
                failures_per_kind: BTreeMap::new(),
                work_units_with_diagnostics: 0,
                diagnostics_per_kind: BTreeMap::new(),
            },
            covariate_remediations: vec![PhenoAssocCovariateRemediation {
                response_id: "resp_b".to_string(),
                dropped_covariates: vec!["age_copy".to_string()],
                reason: "rank_deficiency".to_string(),
                outcome: "remediated".to_string(),
            }],
            self_covariate_exclusions: BTreeMap::from([("bmi".to_string(), "bmi".to_string())]),
            n_self_pairs_skipped: 2,
        }
    }

    #[test]
    fn build_shapes_single_sample_set() {
        let analysis = &build_pheno_assoc_metadata(sample_facts());
        assert_eq!(analysis.total_results_count, 6);
        assert_eq!(analysis.sample_set_ids, vec!["all_samples".to_string()]);
        // pheno-assoc analyzes exactly one sample set per run.
        assert_eq!(analysis.sample_sets.len(), 1);
        let ss = &analysis.sample_sets[0];
        assert_eq!(ss.results_count, 6);
        assert_eq!(ss.pair_model_counts.linear, 4);
        assert_eq!(
            ss.output_partition_root, "out/sample_set_id=all_samples",
            "partition root is derived from output_root + sample_set_id"
        );
        assert_eq!(
            analysis
                .self_covariate_exclusions
                .get("bmi")
                .map(String::as_str),
            Some("bmi"),
            "the self-exclusion map must reach the analysis payload"
        );
        assert_eq!(
            analysis.n_self_pairs_skipped, 2,
            "the skipped-self-pair count must reach the analysis payload"
        );
    }

    /// The documented row-count identity is over the *visited* response axis, so
    /// a pruned resume must still reconcile. Facts describing a 3 x 4 requested
    /// grid of which only 2 responses were visited (1 diagonal skipped) write
    /// `3 * 2 - 1 = 5` rows, which the requested axis would mis-predict as 11.
    #[test]
    fn row_count_identity_holds_over_the_visited_response_axis() {
        let mut facts = sample_facts();
        facts.n_responses = 4;
        facts.n_responses_fit = 2;
        facts.n_self_pairs_skipped = 1;
        facts.rows_written = facts.n_predictors * facts.n_responses_fit - 1;

        let analysis = build_pheno_assoc_metadata(facts);
        assert_eq!(
            analysis.total_results_count,
            analysis.n_predictors * analysis.n_responses_fit - analysis.n_self_pairs_skipped,
            "the identity must hold against the visited axis"
        );
        assert_ne!(
            analysis.total_results_count,
            analysis.n_predictors * analysis.n_responses - analysis.n_self_pairs_skipped,
            "the requested axis must not be mistaken for the visited one, or the \
             test would not pin the distinction"
        );
        let sample_set = &analysis.sample_sets[0];
        assert_eq!(
            sample_set.n_responses_fit, 2,
            "the visited count must also reach the per-sample-set entry"
        );
        assert_eq!(sample_set.n_responses, 4);
    }

    /// A sidecar written before `n_responses_fit` existed must still parse, and
    /// must report zero rather than silently restating the requested axis: a
    /// consumer has to be able to tell "not recorded" from a real visited count.
    #[test]
    fn n_responses_fit_round_trips_and_defaults_when_absent() {
        let mut analysis = sample_analysis();
        analysis.n_responses_fit = 2;
        let json = serde_json::to_string(&analysis).expect("serialize");
        let back: PhenoAssocAnalysisMetadata = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.n_responses_fit, 2);

        let mut value: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
        let object = value.as_object_mut().unwrap();
        object.remove("n_responses_fit");
        object["sample_sets"][0]
            .as_object_mut()
            .unwrap()
            .remove("n_responses_fit");

        let legacy: PhenoAssocAnalysisMetadata =
            serde_json::from_value(value).expect("a sidecar without the field must still parse");
        assert_eq!(legacy.n_responses_fit, 0);
        assert_eq!(legacy.sample_sets[0].n_responses_fit, 0);
        assert_eq!(
            legacy.n_responses, 2,
            "the requested axis must not be overwritten by the missing-field default"
        );
    }

    /// Per-axis flags round-trip and are serialized as two distinct keys, so a
    /// consumer can tell which axis was standardized.
    #[test]
    fn per_axis_normalize_flags_round_trip_independently() {
        let mut analysis = sample_analysis();
        analysis.parameters.normalize_axes = NormalizeAxes {
            predictors: false,
            responses: true,
        };
        let json = serde_json::to_string(&analysis).expect("serialize");

        let value: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
        assert_eq!(value["parameters"]["normalize_predictors"], false);
        assert_eq!(value["parameters"]["normalize_responses"], true);
        assert!(
            value["parameters"].get("normalize").is_none(),
            "the superseded run-wide key must not be written: {json}"
        );

        let back: PhenoAssocAnalysisMetadata = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(
            back.parameters.normalize_axes,
            NormalizeAxes {
                predictors: false,
                responses: true,
            }
        );
    }

    /// A sidecar written when `normalize` was one run-wide flag must be read
    /// with that flag applied to BOTH axes, which is what it meant. Defaulting
    /// the per-axis fields to `false` would report every pre-split run as having
    /// normalized nothing, even though the flag defaulted to `true`.
    #[test]
    fn a_legacy_run_wide_normalize_flag_is_read_onto_both_axes() {
        for legacy in [true, false] {
            let mut value = serde_json::to_value(sample_analysis()).expect("to_value");
            let parameters = value["parameters"].as_object_mut().unwrap();
            parameters.remove("normalize_predictors");
            parameters.remove("normalize_responses");
            parameters.insert("normalize".to_string(), legacy.into());

            let back: PhenoAssocAnalysisMetadata =
                serde_json::from_value(value).expect("a pre-split sidecar must still parse");
            assert_eq!(
                back.parameters.normalize_axes,
                NormalizeAxes::both(legacy),
                "the legacy flag applied to quantitative columns on both axes"
            );
            // Flattening the axis pair must not swallow its sibling parameters.
            assert_eq!(back.parameters.block_size, 512);
            assert_eq!(back.parameters.write_mode, "error-if-exists");
            assert!(back.parameters.logistic_ols_fallback);
        }
    }

    /// Neither the per-axis keys nor the legacy one: report `false` rather than
    /// failing the parse, since a metadata read must not break on a document
    /// this old (it predates normalization being recorded at all).
    #[test]
    fn absent_normalize_keys_report_neither_axis() {
        let mut value = serde_json::to_value(sample_analysis()).expect("to_value");
        let parameters = value["parameters"].as_object_mut().unwrap();
        parameters.remove("normalize_predictors");
        parameters.remove("normalize_responses");

        let back: PhenoAssocAnalysisMetadata = serde_json::from_value(value).expect("parses");
        assert_eq!(back.parameters.normalize_axes, NormalizeAxes::both(false));
    }

    /// One axis key without the other is unreachable from any writer that ever
    /// shipped: both emit the whole parameter object at once, from a struct
    /// whose flags are not optional. So it means a truncated or hand-edited
    /// document, and the legacy flag cannot repair it — synthesizing the missing
    /// axis would fabricate a value no run recorded, indistinguishable from a
    /// recorded one. Fail loudly instead.
    #[test]
    fn a_half_written_normalize_document_is_rejected() {
        for (present, missing) in [
            ("normalize_predictors", "normalize_responses"),
            ("normalize_responses", "normalize_predictors"),
        ] {
            // Even with the legacy flag available to "fill in" the gap, the
            // document must be rejected rather than half-guessed.
            for legacy in [None, Some(true)] {
                let mut value = serde_json::to_value(sample_analysis()).expect("to_value");
                let parameters = value["parameters"].as_object_mut().unwrap();
                parameters.remove(missing);
                if let Some(legacy) = legacy {
                    parameters.insert("normalize".to_string(), legacy.into());
                }

                let err = serde_json::from_value::<PhenoAssocAnalysisMetadata>(value)
                    .expect_err("a half-written normalize document must not parse");
                let message = err.to_string();
                assert!(
                    message.contains(present) && message.contains(missing),
                    "the error must name both the key found and the one missing: {message}"
                );
            }
        }
    }

    /// The count is omitted when no pair was skipped, so a run with disjoint
    /// axes serializes exactly as it did before self-pair skipping existed.
    #[test]
    fn zero_self_pairs_skipped_is_omitted_from_json() {
        let value = serde_json::to_value(sample_analysis()).expect("serialize");
        assert!(
            value.get("n_self_pairs_skipped").is_none(),
            "a zero count must not be serialized: {value}"
        );
    }

    /// A non-zero count round-trips, and a sidecar written before the field
    /// existed still parses.
    #[test]
    fn self_pairs_skipped_round_trips_and_defaults_when_absent() {
        let mut analysis = sample_analysis();
        analysis.n_self_pairs_skipped = 3;
        let json = serde_json::to_string(&analysis).expect("serialize");
        let back: PhenoAssocAnalysisMetadata = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.n_self_pairs_skipped, 3);

        let mut value: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
        value
            .as_object_mut()
            .unwrap()
            .remove("n_self_pairs_skipped");
        let legacy: PhenoAssocAnalysisMetadata =
            serde_json::from_value(value).expect("a sidecar without the field must still parse");
        assert_eq!(legacy.n_self_pairs_skipped, 0);
    }

    /// The map is omitted entirely when nothing collided, so a run without a
    /// self-covariate collision serializes exactly as it did before this rule
    /// existed. An always-on rule must not add a key to every sidecar.
    #[test]
    fn empty_self_covariate_exclusions_are_omitted_from_json() {
        let value = serde_json::to_value(sample_analysis()).expect("serialize");
        assert!(
            value.get("self_covariate_exclusions").is_none(),
            "an empty map must not be serialized: {value}"
        );
    }

    /// A populated map round-trips, and a sidecar written *before* this field
    /// existed still parses (the field defaults rather than failing), so older
    /// runs stay readable.
    #[test]
    fn self_covariate_exclusions_round_trip_and_default_when_absent() {
        let mut analysis = sample_analysis();
        analysis.self_covariate_exclusions =
            BTreeMap::from([("bmi".to_string(), "bmi".to_string())]);
        let json = serde_json::to_string(&analysis).expect("serialize");
        let back: PhenoAssocAnalysisMetadata = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(
            back.self_covariate_exclusions
                .get("bmi")
                .map(String::as_str),
            Some("bmi")
        );

        // Drop the key to emulate a sidecar written without it.
        let mut value: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
        value
            .as_object_mut()
            .unwrap()
            .remove("self_covariate_exclusions");
        let legacy: PhenoAssocAnalysisMetadata =
            serde_json::from_value(value).expect("a sidecar without the field must still parse");
        assert!(legacy.self_covariate_exclusions.is_empty());
    }

    fn golden_config() -> crate::pheno_assoc::PhenoAssocConfig {
        crate::pheno_assoc::PhenoAssocConfig {
            predictor_data_path: "/data/predictors.parquet".into(),
            response_data_path: "/data/responses.parquet".into(),
            covariate_data_path: Some("/data/covariates.parquet".into()),
            output_path: "/results/pheno-assoc".into(),
            predictors: Some(vec!["bmi".into(), "ldl".into(), "hdl".into()]),
            responses: Some(vec!["t2d".into(), "cad".into()]),
            covariate_list: Some(vec!["age".into(), "sex".into()]),
            sample_id_column: "person_id".into(),
            sample_set_id: "EUR".into(),
            block_size: 256,
            min_samples: Some(20),
            normalize_predictors: true,
            normalize_responses: false,
            logistic_ols_fallback: true,
            covariate_preflight_auto_remediate: true,
            allow_missing_covariates: false,
            output_min_p: Some(1e-300),
            correlation_gate_adjusted_p: Some(0.05),
            correlation_gate_unadjusted_p: None,
            correlation_gate_fisher_p: None,
            write_mode: WriteMode::Overwrite,
            num_threads: 4,
            annotations: RunAnnotations::default(),
            resource_profile_enabled: true,
            resource_profile_interval_seconds: 5.0,
            resource_profile_output_timeseries: None,
        }
    }

    #[test]
    fn pheno_assoc_golden_sidecars() {
        let config = golden_config();
        let mut facts = sample_facts();
        facts.output_root = config.output_path.clone();
        facts.inputs = failed_run_payload(&config).inputs;
        facts.parameters = failed_run_payload(&config).parameters;
        facts.parameters.correlation_gate = Some(PhenoAssocGateParameters {
            adjusted_p: Some(0.05),
            unadjusted_p: None,
            fisher_p: None,
        });
        facts.sample_set_id = config.sample_set_id.clone();
        facts.n_covariates = 2;
        facts.exception_summary.work_units_with_failures = 1;
        facts.exception_summary.failures_per_kind =
            BTreeMap::from([("constant_predictor".to_string(), 1)]);
        let totals = EnvelopeErrorTotals {
            n_rows_with_exceptions: 2,
            work_units_planned: 6,
            work_units_with_results: 5,
            work_units_with_exceptions: 2,
            work_units_with_failures: 1,
            work_units_with_diagnostics: 0,
            exceptions_per_kind: BTreeMap::from([("logistic_ols_fallback".to_string(), 2)]),
            failures_per_kind: BTreeMap::from([("constant_predictor".to_string(), 1)]),
            diagnostics_per_kind: BTreeMap::new(),
        };
        let report = RunReport::ok(build_pheno_assoc_metadata(facts))
            .with_resource_profile(Some(ResourceProfileSummary {
                mem_resident_min_gib: 1.0,
                mem_resident_max_gib: 4.0,
                mem_resident_mean_gib: 2.5,
                cpu_min_pct: 10.0,
                cpu_max_pct: 90.0,
                cpu_mean_pct: 55.0,
            }))
            .with_error_totals(Some(totals));
        let golden = empiroar_run_metadata_conformance::Golden::new(
            "pheno-assoc",
            PHENO_ASSOC_RUN,
            empiroar_run_metadata_conformance::ENVELOPE_SCHEMA,
        )
        .with_parameter_report(
            crate::pheno_assoc::parameter_report::parameter_report(
                &config,
                &std::collections::BTreeSet::new(),
                empiroar_runtime::parameter_report::ParameterSource::Cli,
                false,
            )
            .expect("pheno-assoc report"),
        );
        let completed = golden.completed(report);
        let failed = golden.failed(|| failed_run_payload(&config));
        assert_eq!(completed["status"], "completed_with_failures");
        assert_eq!(completed["error_totals"]["work_units_with_failures"], 1);
        assert_eq!(
            failed["analysis_specific"]["sample_set_ids"],
            serde_json::json!(["EUR"])
        );
    }

    /// Storage-policy behavior of the profile-distribution writer, the one
    /// remaining direct remote creation this module makes: it makes no
    /// policy request of its own. A local root is setup-free; a remote root
    /// with nothing accepted is refused with the named missing-policy
    /// diagnosis (the write only warns); a remote root under a policy this
    /// test — the in-crate composition root — accepts proceeds to the named
    /// empty-bucket store error with the runtime built lazily from the
    /// accepted record. This is the only in-crate test that accepts a
    /// policy; every sibling test writes to local roots, so the shared test
    /// process keeps its one consistent policy.
    #[test]
    fn profile_distribution_writer_consumes_the_accepted_policy() {
        use empiroar_settings::{Source, Sourced};
        use empiroar_storage::{
            configure_storage_policy, storage_runtime_state, StorageRuntimeState, StorageWorkers,
        };

        let selected = StorageWorkers::from_settings(&Sourced::new(
            5,
            Source::Env {
                name: "EMPIROAR_STORAGE_WORKERS",
            },
        ));

        // A local root is setup-free: no policy accepted, no runtime built.
        let local_root = tempdir().expect("local root");
        write_pheno_assoc_profile_distribution(
            local_root.path().to_str().expect("local root is UTF-8"),
            "run1",
            "{}",
        );
        assert_eq!(
            storage_runtime_state(),
            StorageRuntimeState::Unconfigured,
            "a local distribution write must not accept a policy or build a runtime"
        );

        // An unconfigured remote root: the backend creation is refused
        // before the store is constructed and the best-effort write only
        // warns, leaving the owner Unconfigured.
        write_pheno_assoc_profile_distribution("gs:///missing-bucket/root", "run1", "{}");
        assert_eq!(
            storage_runtime_state(),
            StorageRuntimeState::Unconfigured,
            "the refused remote distribution write must leave the owner unconfigured"
        );

        // The in-crate composition root accepts the policy once (no
        // runtime built); the remote write then dies on the empty bucket
        // and only warns, with the runtime built lazily from the accepted
        // policy. The owner-state transition is the observable, since the
        // write returns ().
        configure_storage_policy(&selected).expect("the in-crate root accepts the policy");
        assert_eq!(
            storage_runtime_state(),
            StorageRuntimeState::AcceptedOnly(selected.clone()),
            "acceptance alone must not construct the runtime"
        );
        write_pheno_assoc_profile_distribution("gs:///missing-bucket/root", "run1", "{}");
        assert_eq!(
            storage_runtime_state(),
            StorageRuntimeState::RuntimeAvailable(selected),
            "the remote distribution write consumes the accepted policy, \
              building the runtime lazily from it"
        );
    }
}
