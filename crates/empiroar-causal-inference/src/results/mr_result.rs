//! The MR estimate table: one row per (exposure, outcome, method).
//!
//! # Why the diagnostic columns are wide and nullable
//!
//! Different methods report genuinely different quantities — an intercept only
//! means something for the regression-with-intercept estimator, an invalid-
//! instrument count only for the ones that select. Rather than one table per
//! method, this is one wide table where a method fills the columns it has. That
//! keeps every estimate for a pair on comparable rows, which is what a caller
//! comparing methods actually wants, and it is the same choice the GWAS result
//! schema makes with its per-estimator columns.
//!
//! A row is emitted even when estimation failed, carrying `error_kind` and
//! `error_details` with the estimates null. Absence would be indistinguishable
//! from "this pair was never attempted".

use std::error::Error;
use std::sync::{Arc, LazyLock};

use arrow::datatypes::{DataType, Schema};
use arrow::record_batch::RecordBatch;
use empiroar_parquet::PartitionedSchema;
use empiroar_results::ArrowResultRecord;
use empiroar_runtime::run_errors::ErrorKind;
use empiroar_storage::partition_columns;
use parquet::file::properties::WriterProperties;

use crate::error::CausalErrorKind;
use crate::estimate::{MrDiagnostics, MrEstimate};
use crate::results::{
    batch_from_columns, col, column_index, opt_bool_col, opt_f64_col, opt_str_col, opt_u32_col,
    schema_from_columns, str_col, u32_col, ColumnSpec,
};

/// Hive partition columns, in path order.
///
/// Partitioned on the outcome only. One row per (exposure, outcome, method) is a
/// small table — a hundred exposures against fifty outcomes with six methods is
/// thirty thousand rows — so a second partition level would produce many tiny
/// files for no pruning benefit.
///
/// The per-instrument table does not earn two levels: two levels there means one
/// Hive directory per ordered pair, which is the write cost the argument above
/// rejects, only K times larger. See
/// [`mr_instrument::PARTITION_COLUMNS`](crate::results::mr_instrument::PARTITION_COLUMNS).
/// All three tables partition on the outcome alone.
pub const PARTITION_COLUMNS: &[&str] = &[partition_columns::OUTCOME_ID];

/// The diagnostic columns of a row, mapped from [`MrDiagnostics`] in one place.
///
/// # Why this is a separate struct and not a partly-filled `MrResult`
///
/// Keeping it as a partly-filled `MrResult` would mean a helper returns a whole
/// `MrResult` with the identity fields set to `Arc::from("")` and zeros, and both
/// constructors overwrite them with struct-update syntax. Two problems, both about
/// what happens *later* rather than what the code does at the time:
///
/// - A newly added required column inherited the placeholder in both constructors
///   instead of failing to compile. `""` and `0` are valid values of their types,
///   so nothing objected. **This is the reason that mattered.**
/// - A leaked `Arc::from("")` `outcome_id` would abort the run at the first write:
///   the partition layer rejects an empty value in every profile
///   (`PartitionValueError::Empty`). Loud rather than silent. The placeholder is
///   still worth removing, but for the reason above, not because such rows would be
///   silently mis-partitioned.
///
/// A skeleton `MrResult` *is* a `MrResult`, which is exactly why it could stand in
/// for a real row. This struct cannot: it holds no identity fields, so
/// [`MrResult::from_estimate`] and [`MrResult::failed`] must name every identity
/// field explicitly, and a newly added required one is a compile error in both.
/// The original rationale — one mapping from diagnostics so the two constructors
/// cannot diverge — is preserved; only the "and it doubles as a row" part is gone.
///
/// Note this is deliberately *not* [`MrDiagnostics`] itself, even though the
/// fields below mirror it. `MrDiagnostics` carries a fourteenth field,
/// `n_environments: Option<u32>`, which is **not** a diagnostic column here:
/// `MrResult::n_environments` is a non-nullable `u32`, and it comes from
/// [`FitEnvironments`] on the [`MrFitScope`] — the same place the id list comes
/// from, so the count and the list it counts cannot disagree. Embedding
/// `MrDiagnostics` wholesale would give that column a second source. The old
/// skeleton silently dropped the diagnostics-side value, so this is a pre-existing
/// divergence made visible rather than one introduced here; it wants resolving when
/// a multi-environment method actually populates it, and the resolution is most
/// likely that the diagnostics field goes away rather than that the column gains a
/// second source.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MrDiagnosticColumns {
    pub heterogeneity_q: Option<f64>,
    pub heterogeneity_p: Option<f64>,
    pub i_squared: Option<f64>,
    pub egger_intercept: Option<f64>,
    pub egger_intercept_se: Option<f64>,
    pub egger_intercept_p: Option<f64>,
    pub mean_f_statistic: Option<f64>,
    /// `None` for closed-form methods, which never iterate.
    pub converged: Option<bool>,
    pub iterations: Option<u32>,
    pub n_invalid_instruments: Option<u32>,
    pub bootstrap_replicates: Option<u32>,
    pub eills_gamma: Option<f64>,
    pub eills_lambda: Option<f64>,
}

impl From<&MrDiagnostics> for MrDiagnosticColumns {
    /// The single mapping from what a method reported to what the table carries.
    ///
    /// The source is **destructured exhaustively, deliberately without `..`**, so
    /// adding a field to [`MrDiagnostics`] is a *compile error here* rather than a
    /// silently unmapped column. That is the whole point of writing this out by
    /// hand instead of deriving it: a hand-written mapping that used
    /// `diagnostics.field` accessors would compile happily while quietly ignoring
    /// a new diagnostic, which is the failure this crate keeps finding in its own
    /// contracts.
    ///
    /// The one field bound to `_` is `n_environments`, and that omission is
    /// deliberate rather than an oversight — see this type's docs for why the
    /// column has a different source. Binding it explicitly means the omission is
    /// re-affirmed at the point it happens, and a reader who thinks it is a bug
    /// finds the reasoning one line away.
    fn from(diagnostics: &MrDiagnostics) -> Self {
        let MrDiagnostics {
            heterogeneity_q,
            heterogeneity_p,
            i_squared,
            egger_intercept,
            egger_intercept_se,
            egger_intercept_p,
            mean_f_statistic,
            converged,
            iterations,
            n_invalid_instruments,
            bootstrap_replicates,
            eills_gamma,
            eills_lambda,
            n_environments: _,
        } = *diagnostics;

        MrDiagnosticColumns {
            heterogeneity_q,
            heterogeneity_p,
            i_squared,
            egger_intercept,
            egger_intercept_se,
            egger_intercept_p,
            mean_f_statistic,
            converged,
            iterations,
            n_invalid_instruments,
            bootstrap_replicates,
            eills_gamma,
            eills_lambda,
        }
    }
}

/// The datasets one fit combined: the joined id list and how many there were.
///
/// # Why two columns became one value object
///
/// `environment_ids: String` and `n_environments: u32` were independent
/// constructor parameters, so an empty list beside a count of seven type-checked —
/// and both columns are written out for a reader to reconcile against each other.
/// Deriving the count from the list at construction makes the disagreement
/// unrepresentable, which is the same reasoning [`ExposureEffect::from_wald`](crate::estimate::ExposureEffect::from_wald)
/// applies to a p-value that must not disagree with its own point estimate.
///
/// It also removes two adjacent, differently-typed-but-independently-passed
/// parameters from both constructors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FitEnvironments {
    ids: String,
    n: u32,
}

impl FitEnvironments {
    /// A fit over a single dataset: one environment, and nothing to list.
    ///
    /// `environment_ids` stays empty rather than naming the one dataset, which is
    /// the column's existing convention — "empty for a single-dataset fit". The
    /// count is 1, not 0: a single-dataset fit has one environment, and it is the
    /// only honest answer for a table whose consumers group by it.
    pub fn single_dataset() -> Self {
        FitEnvironments {
            ids: String::new(),
            n: 1,
        }
    }

    /// A fit combining several datasets, joined **and** counted from one list.
    ///
    /// Comma-joined, matching how the caveat kinds join in the same table.
    pub fn combined<'a>(ids: impl IntoIterator<Item = &'a str>) -> Self {
        let ids: Vec<&str> = ids.into_iter().collect();
        debug_assert!(
            !ids.is_empty(),
            "a fit combines at least one dataset; use FitEnvironments::single_dataset \
             for the one-dataset case"
        );
        FitEnvironments {
            n: ids.len() as u32,
            ids: ids.join(","),
        }
    }

    pub fn ids(&self) -> &str {
        &self.ids
    }

    pub fn count(&self) -> u32 {
        self.n
    }
}

impl Default for FitEnvironments {
    /// Single-dataset, which is what every method except the multi-environment
    /// ones does.
    fn default() -> Self {
        FitEnvironments::single_dataset()
    }
}

/// The analysis a set of result rows belongs to.
///
/// # Why these three travel together
///
/// `outcome_id` and `analysis_type` were adjacent `Arc<str>` parameters of both
/// constructors, so every permutation type-checked. That is the trap `data.rs`
/// measured at a 10x wrong answer and role-grouped its arrays against, and it is
/// worse here than there: `outcome_id` is the Hive partition value, so transposing
/// the two writes every row of the analysis to a directory named after the *method*
/// and labels the analysis with a trait id. Both are legal partition values, so
/// nothing objects — the run succeeds and the output is filed under a name no
/// reader will look for.
///
/// Named fields do not make the swap impossible, but they make it a wrong *word*
/// at the call site rather than a wrong *position*, which is reviewable and
/// greppable. The environments ride along because they are equally a property of
/// the analysis rather than of one estimate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MrFitScope {
    /// The effect trait, and the partition value of every row built from this
    /// scope.
    pub outcome_id: Arc<str>,
    /// The analysis label, e.g. `"mr_ivw_fe"`.
    pub analysis_type: Arc<str>,
    /// The datasets the fit combined.
    pub environments: FitEnvironments,
}

/// Why a fit produced no estimate: the taxonomy label and the detail behind it.
///
/// Two adjacent `&str` parameters before this, where transposing them puts prose
/// in the column consumers group by and a taxonomy label in the column they read
/// for context — silent, and only visible to whoever queries the table months
/// later. Prefer [`FailureCause::classified`], which takes the kind from the
/// taxonomy instead of a hand-typed string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FailureCause<'a> {
    /// The stable label, normally a [`CausalErrorKind::serde_name`].
    pub kind: &'a str,
    pub detail: &'a str,
}

impl<'a> FailureCause<'a> {
    /// A cause from the taxonomy, so the column carries the ledger's own name for
    /// the kind and the two cannot drift.
    ///
    /// Kept alongside the struct literal rather than replacing it because not every
    /// row-worthy failure has a [`CausalErrorKind`]: `CausalError::InvalidParameter`
    /// (which `ivw_fe` returns for the wrong exposure count),
    /// `CausalError::Sumstat`, and `CausalError::Ld` all report
    /// [`CausalError::kind`](crate::error::CausalError::kind) as `None`, and inventing taxonomy entries for them is a
    /// decision this crate has deliberately not made yet.
    ///
    /// Debug-asserts that the kind is not an `Exception`, mirroring
    /// [`MrEstimate::with_caveat`]'s assertion from the other side: an `Exception`
    /// accompanies an estimate and belongs in
    /// [`MrEstimate::caveats`](crate::estimate::MrEstimate::caveats), so putting one
    /// on an estimate-less row would claim the row both does and does not carry a
    /// result. `Diagnostic` **is** allowed — that is
    /// [`CausalErrorKind::ScreenedBeforeFitting`] and the per-pair recording mode
    /// the `screen` module describes.
    pub fn classified(kind: CausalErrorKind, detail: &'a str) -> Self {
        debug_assert_ne!(
            kind.disposition(),
            empiroar_runtime::run_errors::Disposition::Exception,
            "{} accompanies an estimate, so it is a caveat rather than a failure cause",
            kind.serde_name()
        );
        FailureCause {
            kind: kind.serde_name(),
            detail,
        }
    }
}

/// A fit that produced no estimate.
///
/// Carries `exposure_ids` rather than one `exposure_id` because a failure has the
/// same shape as the success it did not become — see [`MrResult::failed`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FailedFit<'a> {
    /// The exposures the fit was estimating, in the model's exposure order. One
    /// entry for univariable MR.
    pub exposure_ids: &'a [Arc<str>],
    pub method_id: &'a Arc<str>,
    /// Instruments handed to the method. `n_instruments_used` is 0 by definition
    /// for a failure, so it is not an input.
    pub n_instruments_supplied: u32,
    pub cause: FailureCause<'a>,
}

/// One method's estimate for one exposure against one outcome.
///
/// Field order is the schema contract.
#[derive(Debug, Clone, PartialEq)]
pub struct MrResult {
    /// The effect trait. Partition column.
    pub outcome_id: Arc<str>,
    /// The cause trait.
    pub exposure_id: Arc<str>,
    pub method_id: Arc<str>,
    pub analysis_type: Arc<str>,
    /// Exposures in the model: 1 for univariable, more for multivariable. A
    /// multivariable fit emits one row per exposure, each carrying this count, so
    /// a reader can tell a univariable estimate from one exposure of a joint fit.
    pub n_exposures: u32,
    /// Comma-joined dataset identifiers for multi-dataset methods; empty for a
    /// single-dataset fit.
    pub environment_ids: String,
    pub n_environments: u32,
    pub beta: Option<f64>,
    pub standard_error: Option<f64>,
    pub z: Option<f64>,
    pub p_value: Option<f64>,
    pub ci_low: Option<f64>,
    pub ci_high: Option<f64>,
    pub n_instruments_supplied: u32,
    /// Instruments the method weighted. Lower than supplied when the method
    /// performs its own invalid-instrument selection.
    pub n_instruments_used: u32,
    /// The diagnostic columns, mapped from what the method reported. Nested so a
    /// row cannot be assembled from a diagnostics-only placeholder — see
    /// [`MrDiagnosticColumns`].
    pub diagnostics: MrDiagnosticColumns,
    /// Set when estimation failed or carried a caveat; the estimates are null in
    /// the failure case and present in the caveat case.
    ///
    /// So this column alone does not tell a reader which happened —
    /// [`MrResult::has_estimate`] is the discriminator, and it is why an
    /// `Exception`-disposition kind here is not a contradiction. Caveats arrive
    /// through `MrEstimate::caveats`; failures through [`MrResult::failed`]. When
    /// more than one caveat applies the kinds are comma-joined, as
    /// `environment_ids` joins its list.
    pub error_kind: Option<String>,
    pub error_details: Option<String>,
}

impl MrResult {
    /// Build the rows for a successful estimate — one per exposure.
    pub fn from_estimate(scope: &MrFitScope, estimate: &MrEstimate) -> Vec<MrResult> {
        let n_exposures = estimate.effects.len() as u32;
        estimate
            .effects
            .iter()
            .map(|effect| MrResult {
                outcome_id: scope.outcome_id.clone(),
                exposure_id: effect.exposure_id.clone(),
                method_id: Arc::from(estimate.method_id),
                analysis_type: scope.analysis_type.clone(),
                n_exposures,
                environment_ids: scope.environments.ids().to_string(),
                n_environments: scope.environments.count(),
                beta: Some(effect.beta),
                standard_error: Some(effect.se),
                z: Some(effect.z),
                p_value: Some(effect.p_value),
                ci_low: Some(effect.ci_low),
                ci_high: Some(effect.ci_high),
                n_instruments_supplied: estimate.instruments.supplied() as u32,
                n_instruments_used: estimate.instruments.used() as u32,
                diagnostics: MrDiagnosticColumns::from(&estimate.diagnostics),
                // Rendered by the estimate, which owns both the caveats and the
                // diagnostics they are justified from. This writer deliberately
                // knows nothing about what any individual kind means — see
                // [`MrEstimate::caveat_details`].
                error_kind: estimate.caveat_kinds(),
                error_details: estimate.caveat_details(),
            })
            .collect()
    }

    /// The rows recording that a fit failed — one per exposure, as for a success.
    ///
    /// Emitted rather than skipped: a missing row cannot be distinguished from a
    /// pair that was never attempted, and "we tried and it failed for this
    /// reason" is the more useful of the two facts.
    ///
    /// Every column is named here rather than inherited from a placeholder, which
    /// is what makes a newly added required column a compile error in this
    /// constructor as well as in [`MrResult::from_estimate`].
    ///
    /// # Why this returns a `Vec` and takes an exposure *list*
    ///
    /// Hardcoding `n_exposures: 1`, `environment_ids: ""`, `n_environments: 0` would
    /// be wrong. Those are not properties of a failure — they are properties of the
    /// fit that failed, and for a multivariable or multi-environment method they
    /// would simply be wrong: a joint fit over four exposures across three datasets
    /// that fails would emit a row claiming one exposure and *zero* environments. Failures are exactly the rows an audit
    /// table exists for, so any consumer grouping by `n_exposures` or
    /// `n_environments` miscounted precisely where it mattered, and `failed` could
    /// not stand in for `from_estimate` — a substitutability defect, not only an
    /// accuracy one.
    ///
    /// The shape comes from the same places for both constructors: the exposure
    /// count from the exposure list, the environments from the scope. A univariable
    /// failure passes a one-element slice and gets one row with `n_exposures: 1` and
    /// `n_environments: 1`.
    pub fn failed(scope: &MrFitScope, fit: &FailedFit<'_>) -> Vec<MrResult> {
        debug_assert!(
            !fit.exposure_ids.is_empty(),
            "a fit that failed was still estimating something; an empty exposure list \
             yields no rows, which is indistinguishable from never having tried"
        );
        let n_exposures = fit.exposure_ids.len() as u32;
        fit.exposure_ids
            .iter()
            .map(|exposure_id| MrResult {
                outcome_id: scope.outcome_id.clone(),
                exposure_id: exposure_id.clone(),
                method_id: fit.method_id.clone(),
                analysis_type: scope.analysis_type.clone(),
                n_exposures,
                environment_ids: scope.environments.ids().to_string(),
                n_environments: scope.environments.count(),
                beta: None,
                standard_error: None,
                z: None,
                p_value: None,
                ci_low: None,
                ci_high: None,
                n_instruments_supplied: fit.n_instruments_supplied,
                // Nothing was weighted, so 0 is the true answer rather than a
                // placeholder.
                n_instruments_used: 0,
                diagnostics: MrDiagnosticColumns::default(),
                error_kind: Some(fit.cause.kind.to_string()),
                error_details: Some(fit.cause.detail.to_string()),
            })
            .collect()
    }

    /// True when this row carries an estimate rather than only a failure.
    pub fn has_estimate(&self) -> bool {
        self.beta.is_some() && self.standard_error.is_some()
    }
}

/// The canonical column table: the single source of truth for names, types,
/// nullability, and the projection that fills each column.
fn build_columns() -> Vec<ColumnSpec<MrResult>> {
    vec![
        col!(partition_columns::OUTCOME_ID, DataType::Utf8, false, |r| {
            str_col(r, |r| &r.outcome_id)
        }),
        col!(partition_columns::EXPOSURE_ID, DataType::Utf8, false, |r| {
            str_col(r, |r| &r.exposure_id)
        }),
        col!("method_id", DataType::Utf8, false, |r| str_col(r, |r| {
            &r.method_id
        })),
        col!("analysis_type", DataType::Utf8, false, |r| str_col(
            r,
            |r| { &r.analysis_type }
        )),
        col!("n_exposures", DataType::UInt32, false, |r| u32_col(
            r,
            |r| r.n_exposures
        )),
        col!("environment_ids", DataType::Utf8, false, |r| str_col(
            r,
            |r| &r.environment_ids
        )),
        col!("n_environments", DataType::UInt32, false, |r| u32_col(
            r,
            |r| r.n_environments
        )),
        col!("beta", DataType::Float64, true, |r| opt_f64_col(r, |r| r
            .beta)),
        col!("standard_error", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.standard_error
        )),
        col!("z", DataType::Float64, true, |r| opt_f64_col(r, |r| r.z)),
        col!("p_value", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.p_value
        )),
        col!("ci_low", DataType::Float64, true, |r| opt_f64_col(r, |r| r
            .ci_low)),
        col!("ci_high", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.ci_high
        )),
        col!("n_instruments_supplied", DataType::UInt32, false, |r| {
            u32_col(r, |r| r.n_instruments_supplied)
        }),
        col!("n_instruments_used", DataType::UInt32, false, |r| u32_col(
            r,
            |r| r.n_instruments_used
        )),
        col!("heterogeneity_q", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.diagnostics.heterogeneity_q
        )),
        col!("heterogeneity_p", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.diagnostics.heterogeneity_p
        )),
        col!("i_squared", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.diagnostics.i_squared
        )),
        col!("egger_intercept", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.diagnostics.egger_intercept
        )),
        col!("egger_intercept_se", DataType::Float64, true, |r| {
            opt_f64_col(r, |r| r.diagnostics.egger_intercept_se)
        }),
        col!("egger_intercept_p", DataType::Float64, true, |r| {
            opt_f64_col(r, |r| r.diagnostics.egger_intercept_p)
        }),
        col!("mean_f_statistic", DataType::Float64, true, |r| {
            opt_f64_col(r, |r| r.diagnostics.mean_f_statistic)
        }),
        col!("converged", DataType::Boolean, true, |r| opt_bool_col(
            r,
            |r| r.diagnostics.converged
        )),
        col!("iterations", DataType::UInt32, true, |r| opt_u32_col(
            r,
            |r| r.diagnostics.iterations
        )),
        col!("n_invalid_instruments", DataType::UInt32, true, |r| {
            opt_u32_col(r, |r| r.diagnostics.n_invalid_instruments)
        }),
        col!("bootstrap_replicates", DataType::UInt32, true, |r| {
            opt_u32_col(r, |r| r.diagnostics.bootstrap_replicates)
        }),
        col!("eills_gamma", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.diagnostics.eills_gamma
        )),
        col!("eills_lambda", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.diagnostics.eills_lambda
        )),
        col!("error_kind", DataType::Utf8, true, |r| opt_str_col(
            r,
            |r| r.error_kind.as_deref()
        )),
        col!("error_details", DataType::Utf8, true, |r| opt_str_col(
            r,
            |r| r.error_details.as_deref()
        )),
    ]
}

static COLUMNS: LazyLock<Vec<ColumnSpec<MrResult>>> = LazyLock::new(build_columns);
static COLUMN_INDEX: LazyLock<std::collections::HashMap<&'static str, usize>> =
    LazyLock::new(|| column_index(&COLUMNS));

/// Canonical (logical) schema, including the Hive partition columns.
pub fn mr_results_schema() -> Schema {
    schema_from_columns(&COLUMNS)
}

/// The table split into file columns and Hive-path columns.
pub fn mr_results_partitioned_schema() -> PartitionedSchema {
    PartitionedSchema::from_logical(Arc::new(mr_results_schema()), PARTITION_COLUMNS)
        .expect("MR result partition columns must all be Utf8 fields of the logical schema")
}

/// Physical schema: the logical schema minus the partition columns.
pub fn mr_results_physical_schema() -> Schema {
    (**mr_results_partitioned_schema().physical()).clone()
}

/// Materialize rows against either schema.
pub fn mr_results_to_record_batch(
    records: &[MrResult],
    schema: Arc<Schema>,
) -> Result<RecordBatch, arrow::error::ArrowError> {
    batch_from_columns(records, schema, &COLUMNS, &COLUMN_INDEX, "MR result")
}

impl ArrowResultRecord for MrResult {
    fn schema() -> Arc<Schema> {
        Arc::new(mr_results_physical_schema())
    }

    fn writer_props() -> WriterProperties {
        crate::results::causal_writer_props(&mr_results_physical_schema())
    }

    fn populate_record_batch(
        records: &[Self],
        schema: &Schema,
    ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
        mr_results_to_record_batch(records, Arc::new(schema.clone())).map_err(Into::into)
    }

    /// The Hive path value for `column`, returned verbatim.
    ///
    /// This carried a `debug_assert` against an empty `outcome_id`, on the stated
    /// grounds that an empty value would write rows to a path ending `outcome_id=`
    /// while the run reported success. **That was wrong**, and the assertion is
    /// gone. `empiroar_storage::partition_encoding::validate_partition_value`
    /// rejects an empty value with `PartitionValueError::Empty` in *every* profile,
    /// and `build_partition_segment` calls it before formatting the segment — so
    /// every write path (`PartitionConfig::build_segment`, `PartitionedShardSink`,
    /// `PartitionedSchema::partition_path`) already fails hard. Rows cannot land at
    /// `outcome_id=`.
    ///
    /// Removed rather than kept as belt-and-braces for two reasons. It asserted a
    /// property nothing can violate, and it covered **one of the four** partition
    /// levels across the three tables here (`MrInstrumentRow` has two,
    /// `CausalNetworkRow` one) — an asymmetric guard implies the others are checked,
    /// which is worse than no guard. Every other `ArrowResultRecord` implementor in
    /// the workspace returns its field verbatim; this matches.
    ///
    /// The constraint that *does* bite is the charset, not emptiness: a partition
    /// value may contain only `[A-Za-z0-9._-]`, and a GWAS `phenotype_id` need not.
    /// That is checked early, before O(K²) pair fits, by
    /// [`crate::results::validate_trait_id`] — see its docs for why the write-time
    /// rejection is too late to be the only guard.
    fn partition_value(&self, column: &str) -> Option<&str> {
        match column {
            c if c == partition_columns::OUTCOME_ID => Some(&self.outcome_id),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimate::{ExposureEffect, InstrumentCounts};
    use empiroar_regression::PValueFloor;

    fn estimate() -> MrEstimate {
        MrEstimate::univariable(
            "ivw_fe",
            ExposureEffect::from_wald(Arc::from("ldl"), 0.4, 0.1, PValueFloor::default()),
            InstrumentCounts::all_used(12),
            MrDiagnostics {
                heterogeneity_q: Some(3.2),
                i_squared: Some(0.1),
                mean_f_statistic: Some(45.0),
                ..Default::default()
            },
        )
    }

    fn scope() -> MrFitScope {
        MrFitScope {
            outcome_id: Arc::from("cad"),
            analysis_type: Arc::from("mr_ivw_fe"),
            environments: FitEnvironments::single_dataset(),
        }
    }

    fn row() -> MrResult {
        MrResult::from_estimate(&scope(), &estimate())
            .pop()
            .expect("one exposure")
    }

    /// The alignment guard every result type in the workspace carries: the
    /// declared schema and the produced batch must agree exactly.
    #[test]
    fn mr_result_batch_matches_its_declared_schema() {
        empiroar_results::verify_schema_alignment(&[row()])
            .expect("declared schema must match the materialized batch");
    }

    #[test]
    fn the_record_schema_is_the_physical_schema() {
        assert_eq!(
            MrResult::schema().fields().len(),
            mr_results_physical_schema().fields().len()
        );
        assert!(mr_results_physical_schema()
            .field_with_name(partition_columns::OUTCOME_ID)
            .is_err());
    }

    /// The logical schema keeps the partition columns, because that is the shape
    /// exported to Python readers, which reconstruct them from the path.
    #[test]
    fn the_logical_schema_keeps_its_partition_columns() {
        let schema = mr_results_schema();
        assert!(schema
            .field_with_name(partition_columns::OUTCOME_ID)
            .is_ok());
        assert!(schema
            .field_with_name(partition_columns::EXPOSURE_ID)
            .is_ok());
    }

    /// Only the outcome partitions this table; the exposure stays an ordinary
    /// column, so it must survive into the file body.
    #[test]
    fn the_exposure_is_a_file_column_not_a_path_column() {
        assert_eq!(PARTITION_COLUMNS, &[partition_columns::OUTCOME_ID]);
        assert!(mr_results_physical_schema()
            .field_with_name(partition_columns::EXPOSURE_ID)
            .is_ok());
    }

    #[test]
    fn the_partition_value_is_the_outcome() {
        let row = row();
        assert_eq!(
            row.partition_value(partition_columns::OUTCOME_ID),
            Some("cad")
        );
        assert_eq!(row.partition_value("nope"), None);
    }

    #[test]
    fn an_estimate_round_trips_into_a_row() {
        let row = row();
        assert_eq!(row.exposure_id.as_ref(), "ldl");
        assert_eq!(row.method_id.as_ref(), "ivw_fe");
        assert_eq!(row.beta, Some(0.4));
        assert_eq!(row.standard_error, Some(0.1));
        assert_eq!(row.n_instruments_used, 12);
        assert_eq!(row.diagnostics.heterogeneity_q, Some(3.2));
        assert_eq!(row.diagnostics.mean_f_statistic, Some(45.0));
        assert!(row.has_estimate());
        assert_eq!(row.error_kind, None);
    }

    /// A multivariable fit emits one row per exposure, each recording how many
    /// exposures were in the model, so a joint fit is distinguishable from a set
    /// of univariable ones.
    #[test]
    fn a_multivariable_estimate_emits_one_row_per_exposure() {
        let floor = PValueFloor::default();
        let estimate = MrEstimate {
            method_id: "ivw_fe",
            effects: vec![
                ExposureEffect::from_wald(Arc::from("ldl"), 0.4, 0.1, floor),
                ExposureEffect::from_wald(Arc::from("bmi"), 0.1, 0.05, floor),
            ],
            instruments: InstrumentCounts::all_used(30),
            diagnostics: MrDiagnostics::default(),
            caveats: Vec::new(),
        };

        let rows = MrResult::from_estimate(&scope(), &estimate);
        assert_eq!(rows.len(), 2);
        for row in &rows {
            assert_eq!(row.n_exposures, 2);
            assert_eq!(row.outcome_id.as_ref(), "cad");
        }
        assert_eq!(rows[1].exposure_id.as_ref(), "bmi");
        assert_eq!(rows[1].beta, Some(0.1));
    }

    /// A caveated estimate must reach the table, not just the log. `WeakInstruments`
    /// is declared `Disposition::Exception` — "a result row WAS emitted, with
    /// caveat; the row carries the kind in its `error_kind` column" — and this is
    /// the assertion that the declaration holds. Without the `caveats` channel,
    /// `from_estimate` would hardcode `error_kind: None` and a weak-instrument fit
    /// would be invisible here.
    #[test]
    fn a_caveated_estimate_carries_its_kind_and_keeps_its_estimate() {
        let caveated = estimate().with_caveat(CausalErrorKind::WeakInstruments);
        let row = MrResult::from_estimate(&scope(), &caveated)
            .pop()
            .expect("one exposure");

        assert_eq!(row.error_kind.as_deref(), Some("weak_instruments"));
        // The detail carries the number that justifies the caveat, taken from the
        // diagnostics so it cannot disagree with the column beside it.
        assert_eq!(
            row.error_details.as_deref(),
            Some("mean instrument F = 45.00")
        );
        // Crucially still an estimate: an exception caveats a finite result, it
        // does not replace it. This is what distinguishes it from `failed`.
        assert!(row.has_estimate());
        assert_eq!(row.beta, Some(0.4));
        empiroar_results::verify_schema_alignment(&[row])
            .expect("a caveated row must satisfy the schema too");
    }

    /// A clean fit leaves both error columns null, so `error_kind` stays a usable
    /// filter for "something was wrong with this row".
    #[test]
    fn an_uncaveated_estimate_leaves_the_error_columns_null() {
        let row = row();
        assert_eq!(row.error_kind, None);
        assert_eq!(row.error_details, None);
        assert!(row.has_estimate());
    }

    /// Several caveats comma-join, matching how `environment_ids` joins a list
    /// into one Utf8 column in this same table.
    #[test]
    fn multiple_caveats_comma_join_in_declaration_order() {
        let twice = estimate()
            .with_caveat(CausalErrorKind::WeakInstruments)
            .with_caveat(CausalErrorKind::WeakInstruments);
        let row = MrResult::from_estimate(&scope(), &twice)
            .pop()
            .expect("one exposure");
        assert_eq!(
            row.error_kind.as_deref(),
            Some("weak_instruments,weak_instruments")
        );
        assert!(
            row.error_details.as_deref().unwrap().contains("; "),
            "{row:?}"
        );
    }

    /// Every exposure of a multivariable fit carries the caveat: the weakness is a
    /// property of the instrument set, which is shared across the joint fit.
    #[test]
    fn a_caveat_reaches_every_exposure_row_of_a_multivariable_fit() {
        let floor = PValueFloor::default();
        let estimate = MrEstimate {
            method_id: "ivw_fe",
            effects: vec![
                ExposureEffect::from_wald(Arc::from("ldl"), 0.4, 0.1, floor),
                ExposureEffect::from_wald(Arc::from("bmi"), 0.1, 0.05, floor),
            ],
            instruments: InstrumentCounts::all_used(30),
            diagnostics: MrDiagnostics::default(),
            caveats: Vec::new(),
        }
        .with_caveat(CausalErrorKind::WeakInstruments);

        let rows = MrResult::from_estimate(&scope(), &estimate);
        assert_eq!(rows.len(), 2);
        for row in &rows {
            assert_eq!(row.error_kind.as_deref(), Some("weak_instruments"));
            // No mean F on these diagnostics, so the detail degrades to prose
            // rather than to an empty string.
            assert_eq!(
                row.error_details.as_deref(),
                Some("mean instrument F below threshold")
            );
        }
    }

    /// A failure row must be emitted rather than skipped, so "attempted and
    /// failed" is distinguishable from "never attempted".
    #[test]
    fn a_failure_row_carries_its_reason_with_null_estimates() {
        let exposures: Vec<Arc<str>> = vec![Arc::from("ldl")];
        let method_id: Arc<str> = Arc::from("ivw_fe");
        let row = MrResult::failed(
            &scope(),
            &FailedFit {
                exposure_ids: &exposures,
                method_id: &method_id,
                n_instruments_supplied: 2,
                cause: FailureCause::classified(
                    CausalErrorKind::InsufficientInstruments,
                    "1 instrument after selection",
                ),
            },
        )
        .pop()
        .expect("one exposure");

        assert!(!row.has_estimate());
        assert_eq!(row.beta, None);
        assert_eq!(row.p_value, None);
        assert_eq!(row.error_kind.as_deref(), Some("insufficient_instruments"));
        assert_eq!(
            row.error_details.as_deref(),
            Some("1 instrument after selection")
        );
        assert_eq!(row.n_instruments_supplied, 2);
        assert_eq!(row.n_instruments_used, 0, "nothing was weighted");
        empiroar_results::verify_schema_alignment(&[row])
            .expect("a failure row must satisfy the schema too");
    }

    /// **The regression this constructor guards against.** A joint fit over three
    /// exposures across three datasets that fails must report three exposures and
    /// three environments; reporting one and *zero* would invent a shape no fit
    /// ever had.
    ///
    /// Failures are the rows an audit table exists for, so a consumer grouping by
    /// `n_exposures` or `n_environments` miscounted exactly where accuracy mattered
    /// most: it saw a multivariable failure as a univariable one, and a
    /// three-dataset fit as belonging to no dataset at all.
    #[test]
    fn a_failed_multivariable_fit_reports_its_real_shape() {
        let scope = MrFitScope {
            outcome_id: Arc::from("cad"),
            analysis_type: Arc::from("mvmr_ivw"),
            environments: FitEnvironments::combined(["cohort_a", "finngen", "bbj"]),
        };
        let exposures: Vec<Arc<str>> = ["ldl", "bmi", "sbp"]
            .iter()
            .map(|e| Arc::from(*e))
            .collect();
        let method_id: Arc<str> = Arc::from("ivw_fe");

        let rows = MrResult::failed(
            &scope,
            &FailedFit {
                exposure_ids: &exposures,
                method_id: &method_id,
                n_instruments_supplied: 12,
                cause: FailureCause::classified(
                    CausalErrorKind::SingularMatrix,
                    "the exposure design matrix is rank 2 for 3 exposures",
                ),
            },
        );

        assert_eq!(rows.len(), 3, "one row per exposure, as for a success");
        for (row, exposure) in rows.iter().zip(&exposures) {
            assert_eq!(&row.exposure_id, exposure);
            assert_eq!(row.n_exposures, 3, "not 1");
            assert_eq!(row.n_environments, 3, "not 0");
            assert_eq!(row.environment_ids, "cohort_a,finngen,bbj");
            assert!(!row.has_estimate());
            assert_eq!(row.error_kind.as_deref(), Some("singular_matrix"));
        }
        empiroar_results::verify_schema_alignment(&rows).expect("failure rows satisfy the schema");
    }

    /// The substitutability property, stated as a comparison: on the same scope,
    /// the two constructors must agree on every column that describes the *shape*
    /// of the fit rather than its result. This is what "`failed` can stand in for
    /// `from_estimate`" means, and it is what was false before.
    #[test]
    fn the_two_constructors_agree_on_the_shape_columns() {
        let floor = PValueFloor::default();
        let exposures: Vec<Arc<str>> = ["ldl", "bmi"].iter().map(|e| Arc::from(*e)).collect();
        let scope = MrFitScope {
            outcome_id: Arc::from("cad"),
            analysis_type: Arc::from("mvmr_ivw"),
            environments: FitEnvironments::combined(["cohort_a", "finngen"]),
        };
        let method_id: Arc<str> = Arc::from("ivw_fe");

        let succeeded = MrResult::from_estimate(
            &scope,
            &MrEstimate {
                method_id: "ivw_fe",
                effects: exposures
                    .iter()
                    .map(|e| ExposureEffect::from_wald(e.clone(), 0.4, 0.1, floor))
                    .collect(),
                instruments: InstrumentCounts::all_used(12),
                diagnostics: MrDiagnostics::default(),
                caveats: Vec::new(),
            },
        );
        let failed = MrResult::failed(
            &scope,
            &FailedFit {
                exposure_ids: &exposures,
                method_id: &method_id,
                n_instruments_supplied: 12,
                cause: FailureCause::classified(CausalErrorKind::NonConvergence, "100 iterations"),
            },
        );

        assert_eq!(succeeded.len(), failed.len());
        for (ok, bad) in succeeded.iter().zip(&failed) {
            assert_eq!(ok.outcome_id, bad.outcome_id);
            assert_eq!(ok.exposure_id, bad.exposure_id);
            assert_eq!(ok.method_id, bad.method_id);
            assert_eq!(ok.analysis_type, bad.analysis_type);
            assert_eq!(ok.n_exposures, bad.n_exposures);
            assert_eq!(ok.environment_ids, bad.environment_ids);
            assert_eq!(ok.n_environments, bad.n_environments);
            assert_eq!(ok.n_instruments_supplied, bad.n_instruments_supplied);
            // And they differ on exactly what they should: whether there is a result.
            assert!(ok.has_estimate() && !bad.has_estimate());
        }
    }

    /// The environments cannot disagree with their own count, because there is only
    /// one input to disagree with.
    #[test]
    fn environments_are_counted_from_the_list_they_name() {
        let single = FitEnvironments::single_dataset();
        assert_eq!(single.count(), 1);
        assert_eq!(
            single.ids(),
            "",
            "the single-dataset convention is an empty id list, not a named one"
        );
        assert_eq!(FitEnvironments::default(), single);

        let combined = FitEnvironments::combined(["cohort_a", "finngen", "bbj"]);
        assert_eq!(combined.count(), 3);
        assert_eq!(combined.ids(), "cohort_a,finngen,bbj");

        // One dataset named explicitly is still one environment, and unlike
        // `single_dataset` it carries the name.
        let named = FitEnvironments::combined(["cohort_a"]);
        assert_eq!(named.count(), 1);
        assert_eq!(named.ids(), "cohort_a");
    }

    /// An `Exception` kind accompanies an estimate, so it is a caveat rather than a
    /// failure cause. Asserted from this side too, mirroring
    /// `MrEstimate::with_caveat`'s assertion from the other: between them, a kind
    /// cannot be filed as both.
    #[test]
    #[should_panic(expected = "accompanies an estimate")]
    #[cfg(debug_assertions)]
    fn an_exception_kind_cannot_be_a_failure_cause() {
        let _ = FailureCause::classified(CausalErrorKind::WeakInstruments, "mean F 4.1");
    }

    /// A deliberate decline **is** allowed as a failure cause: it emits an
    /// estimate-less row, which is what `Disposition::Diagnostic` means and what
    /// `screen`'s per-pair recording mode needs.
    #[test]
    fn a_diagnostic_kind_is_a_legitimate_failure_cause() {
        let cause = FailureCause::classified(
            CausalErrorKind::ScreenedBeforeFitting,
            "trait correlation 0.02 below 0.05",
        );
        assert_eq!(cause.kind, "screened_before_fitting");

        let exposures: Vec<Arc<str>> = vec![Arc::from("ldl")];
        let method_id: Arc<str> = Arc::from("ivw_fe");
        let row = MrResult::failed(
            &scope(),
            &FailedFit {
                exposure_ids: &exposures,
                method_id: &method_id,
                n_instruments_supplied: 8,
                cause,
            },
        )
        .pop()
        .expect("one exposure");
        assert_eq!(row.error_kind.as_deref(), Some("screened_before_fitting"));
        assert!(!row.has_estimate());
    }

    /// A batch built against the physical schema must omit exactly the partition
    /// columns and keep every other column in declaration order.
    #[test]
    fn the_physical_batch_omits_only_the_partition_columns() {
        let logical = mr_results_to_record_batch(&[row()], Arc::new(mr_results_schema()))
            .expect("logical batch");
        let physical = mr_results_to_record_batch(&[row()], Arc::new(mr_results_physical_schema()))
            .expect("physical batch");

        assert_eq!(physical.num_columns(), logical.num_columns() - 1);
        assert_eq!(physical.num_rows(), 1);
    }

    /// An unknown field must be an error, not a column of nulls: silently
    /// tolerating it would let a reader see missing data instead of a failure.
    #[test]
    fn an_unknown_schema_field_is_rejected() {
        let bogus = Schema::new(vec![arrow::datatypes::Field::new(
            "not_a_column",
            DataType::Utf8,
            true,
        )]);
        let err = mr_results_to_record_batch(&[row()], Arc::new(bogus)).expect_err("must reject");
        assert!(err.to_string().contains("not_a_column"), "{err}");
    }

    /// Column order is the schema contract, and `registry`'s module docs tell the
    /// parallel method tracks to **append only, never reorder**. This pins the
    /// order so that rule is enforced rather than merely documented: a track that
    /// inserts a column mid-table fails here, and one that appends updates only
    /// the tail of this list — a reviewable diff, and a mergeable one when two
    /// tracks each append.
    ///
    /// It also guards the `MrDiagnosticColumns` nesting: moving the diagnostic
    /// fields into a nested struct must not change the flat column layout, and
    /// this is what says so. Verified by transposing two entries and watching it
    /// fail.
    #[test]
    fn the_column_order_is_the_schema_contract() {
        let schema = mr_results_schema();
        let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(
            names,
            vec![
                "outcome_id",
                "exposure_id",
                "method_id",
                "analysis_type",
                "n_exposures",
                "environment_ids",
                "n_environments",
                "beta",
                "standard_error",
                "z",
                "p_value",
                "ci_low",
                "ci_high",
                "n_instruments_supplied",
                "n_instruments_used",
                "heterogeneity_q",
                "heterogeneity_p",
                "i_squared",
                "egger_intercept",
                "egger_intercept_se",
                "egger_intercept_p",
                "mean_f_statistic",
                "converged",
                "iterations",
                "n_invalid_instruments",
                "bootstrap_replicates",
                "eills_gamma",
                "eills_lambda",
                "error_kind",
                "error_details",
            ],
            "column order changed; append only, never reorder"
        );
    }

    /// Both constructors must map diagnostics through the one shared conversion —
    /// the original reason a shared helper existed, preserved through the
    /// restructure.
    #[test]
    fn both_constructors_map_diagnostics_through_one_conversion() {
        assert_eq!(
            row().diagnostics,
            MrDiagnosticColumns::from(&estimate().diagnostics),
            "from_estimate must not transform diagnostics on the way in"
        );
        let exposures: Vec<Arc<str>> = vec![Arc::from("ldl")];
        let method_id: Arc<str> = Arc::from("ivw_fe");
        assert_eq!(
            MrResult::failed(
                &scope(),
                &FailedFit {
                    exposure_ids: &exposures,
                    method_id: &method_id,
                    n_instruments_supplied: 2,
                    cause: FailureCause {
                        kind: "k",
                        detail: "d"
                    },
                },
            )
            .pop()
            .expect("one exposure")
            .diagnostics,
            MrDiagnosticColumns::default(),
            "a failure row's diagnostic columns must all be null"
        );
        // And the default really is all-absent, not all-zero.
        assert_eq!(
            MrDiagnosticColumns::default(),
            MrDiagnosticColumns::from(&MrDiagnostics::default())
        );
    }

    #[test]
    fn column_names_are_unique() {
        let schema = mr_results_schema();
        let mut names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        let total = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), total, "duplicate column in mr_results_schema");
    }
}
