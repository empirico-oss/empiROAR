//! Result record + Arrow schema for the pheno-assoc engine.

use std::collections::HashMap;
use std::error::Error;
use std::sync::{Arc, LazyLock};

use arrow::array::{ArrayRef, Float64Builder, StringBuilder, UInt32Builder};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use empiroar_parquet::PartitionedSchema;
use empiroar_results::ArrowResultRecord;
use empiroar_storage::partition_columns;
use parquet::file::properties::WriterProperties;

use crate::pheno_common::ColumnKind;

/// The regression model that ran for a result row. The schema `test_type`
/// string is exactly this enum's [`TestType::label`] projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TestType {
    /// Linear (OLS) regression for a quantitative response.
    Linear,
    /// Logistic (IRLS) regression for a binary response.
    Logistic,
}

impl TestType {
    /// Stable lowercase label used in the `test_type` column.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            TestType::Linear => "linear",
            TestType::Logistic => "logistic",
        }
    }
}

/// Which solver actually produced a row's `beta`, and therefore what scale that
/// `beta` is on.
///
/// # Why this is a separate column from `test_type`
///
/// [`TestType`] answers "which model did the response type dictate", and is
/// stamped before any fit runs — so it is the same on a fitted row, a
/// gate-declined row, and a failure row. That makes it the right column for
/// counting binary vs quantitative responses, and the wrong one for reading a
/// coefficient's units: a requested-logistic pair whose IRLS failed recoverably
/// reports a *linear probability* coefficient while still being `test_type =
/// logistic` (see `model.rs`'s OLS fallback). Overwriting `test_type` there
/// would make `linear` mean two non-comparable things — "quantitative response,
/// OLS" and "binary response, LPM" — and silently corrupt the response-type
/// count.
///
/// So the two facts are orthogonal and get one column each. `test_type` is the
/// model family asked for; this is the estimator that answered.
///
/// # The scale contract
///
/// | variant | `beta` scale | `odds_ratio` |
/// |---|---|---|
/// | [`Estimator::LogisticIrls`] | log-odds | `exp(beta)`, populated |
/// | [`Estimator::Ols`] | response units (SD units when `normalize_responses`) | null |
/// | [`Estimator::LinearProbability`] | probability difference | null |
///
/// This makes `odds_ratio IS NOT NULL` and `estimator = 'logistic_irls'`
/// equivalent, with the latter saying *why* rather than leaving a reader to
/// infer it from a null in a neighbouring column.
///
/// Note this is not a *complete* scale key on a run with a quantitative axis:
/// within a single estimator, `normalize_predictors` puts `beta` on a
/// per-predictor-SD basis and `normalize_responses` on a per-response-SD basis. The
/// four moment columns are what undo that, one factor per axis —
/// `beta / predictor_sd * response_sd`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Estimator {
    /// Logistic IRLS converged and produced a Wald coefficient. The only
    /// estimator that yields an odds ratio.
    LogisticIrls,
    /// Ordinary least squares on a quantitative response.
    Ols,
    /// Ordinary least squares on a 0/1 response — the linear probability model
    /// the logistic path falls back to for a recoverable IRLS failure. Shares
    /// OLS's code path but not its interpretation, which is why it is a distinct
    /// variant rather than reported as [`Estimator::Ols`].
    LinearProbability,
}

impl Estimator {
    /// Stable lowercase label used in the `estimator` column.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Estimator::LogisticIrls => "logistic_irls",
            Estimator::Ols => "ols",
            Estimator::LinearProbability => "linear_probability",
        }
    }
}

/// One (predictor, response, sample_set) association result: regression
/// coefficient, correlation (adjusted + unadjusted), provenance, and any
/// error/exception context. Estimate fields are `Option` so failed pairs are
/// emitted as rows with `error_kind` set and estimates null.
///
/// Field order is the single source of truth for
/// [`pheno_assoc_results_schema`]'s column order, verified by the
/// schema/record alignment test (and mirrored by `PhenoAssocResultRecord` in
/// Python, which is constructed positionally).
///
/// The order leads with the identifiers (`response_id` first, since it is also
/// the inner Hive partition key) and then the headline estimate columns
/// (`p_value`, `beta`, `standard_error`), so a reader sees the association
/// before the provenance and diagnostic columns. Hive path order is unaffected:
/// it is fixed by [`PARTITION_COLUMNS`].
#[derive(Debug, Clone)]
pub struct PhenoAssocResult {
    pub response_id: String,
    pub predictor_id: String,
    pub sample_set_id: String,

    pub p_value: Option<f64>,
    pub beta: Option<f64>,
    pub standard_error: Option<f64>,

    pub n_samples: u32,
    /// Case/control split of the response over the pair's complete-case cohort;
    /// null for a quantitative response.
    pub n_response_cases: Option<u32>,
    pub n_response_controls: Option<u32>,

    pub test_type: TestType,
    /// The solver that produced this row's `beta`, and so the scale that `beta`
    /// is on; see [`Estimator`] for the scale table.
    ///
    /// `None` exactly when no estimate is reported: a gate-declined row, a
    /// failure row, or an exact-fit logistic OLS fallback whose numerics were
    /// withheld. In every case `estimator.is_some()` stays equivalent to
    /// `beta.is_some()`. It names the solver that produced the reported
    /// coefficient, not the solver that would have run: stamping
    /// `logistic_irls` on a pair that never reached IRLS would break the
    /// `estimator = 'logistic_irls'` ⇒ odds-ratio-present reading that is the
    /// whole point of the column.
    pub estimator: Option<Estimator>,
    /// Detected type of the response column (`binary` / `quantitative`), from the
    /// same auto-detection that produces [`Self::predictor_type`].
    ///
    /// Reported rather than left to be inferred from `test_type`. The two agree
    /// today (`binary` ⟺ `logistic`), but that agreement is an accident of there
    /// being exactly one model per response type: a future third `test_type` value
    /// (Firth, say) would break it, and every consumer counting binary vs
    /// quantitative responses off `test_type` would silently under-count. Naming
    /// the response type directly makes the two axes symmetric and decouples the
    /// count from the model taxonomy.
    pub response_type: ColumnKind,
    /// Detected type of the predictor column (`binary` / `quantitative`).
    /// Binary predictors enter the design as a 0/1 numeric column and are never
    /// z-scored.
    pub predictor_type: ColumnKind,

    pub odds_ratio: Option<f64>,
    pub test_statistic: Option<f64>,
    /// Two-sided Fisher's exact p on the pair's *unadjusted* 2x2 cross-tab,
    /// populated for **every** binary-on-binary pair **regardless of gate
    /// configuration** — it is an unconditional column, not a gate byproduct,
    /// which is what lets a gate threshold be re-tuned offline from a retained
    /// ungated run. `None` in exactly one case: either axis is quantitative, so
    /// there is no table (manufacturing one by thresholding a continuous column
    /// would report a statistic about a dichotomization nobody asked for).
    ///
    /// A third test statistic for the same pair, which is why it sits at the end
    /// of the `odds_ratio` / `test_statistic` group rather than beside
    /// `p_unadjusted` / `p_adjusted` — those are *correlation* p-values from a
    /// different family, and adjacency would invite reading this as a third
    /// correlation.
    ///
    /// # Reported always, gated never
    ///
    /// Two degenerate table shapes yield a p that is safe to *report* and unsafe
    /// to *gate on*, so the two questions get two functions: `fisher_exact_p`
    /// (this column) and `gate_may_read_fisher_p` (the gate's term). A constant
    /// axis has a p of exactly `1.0`, and `1.0 >= T` for every threshold, so a
    /// gate reading it would relabel every constant-axis pair `preflight_screened`
    /// and destroy the precise `constant_response` / `constant_predictor`
    /// diagnosis. A separated table's two-sided p is bimodal — `(0, 1, 100, 900)`
    /// gives exactly `1.0` while the mirrored `(100, 100, 0, 900)` gives `6.4e-86`
    /// — so its value says only which side the empty cell sits on.
    ///
    /// **Interpretation caveat, not a null.** A tiny `fisher_p` beside
    /// `error_kind = separation` is not evidence of an estimable association; it
    /// locates the empty cell. That is checkable from the row itself
    /// (`error_kind` plus the four `n_*_cases` / `n_*_controls` counts) rather than
    /// erased, which is the whole reason the value is reported.
    pub fisher_p: Option<f64>,

    /// Case/control split of the predictor over the same cohort; null for a
    /// quantitative predictor.
    pub n_predictor_cases: Option<u32>,
    pub n_predictor_controls: Option<u32>,

    pub r_unadjusted: Option<f64>,
    pub r2_unadjusted: Option<f64>,
    pub p_unadjusted: Option<f64>,
    pub r_adjusted: Option<f64>,
    pub r2_adjusted: Option<f64>,
    pub p_adjusted: Option<f64>,

    /// Pre-normalization mean/sd of the response column, retained so a z-scored
    /// `beta` can be returned to raw response units — the symmetric counterpart of
    /// the predictor pair below, and the only columns that invert
    /// `--normalize-responses` (on by default).
    ///
    /// Scoped to the response column over the **master** intersection cohort, not
    /// to the pair's own complete-case cohort, because that is the SD the engine
    /// divided by: `beta_z = beta_raw * sd_master` exactly. A cohort-scoped divisor
    /// would make `beta`'s unit depend on the *other* axis's missingness, so two
    /// rows with identical biology would report different `beta`s and sorting the
    /// all-by-all matrix by effect size would sort partly by data-collection
    /// artifact. Invariant across every row a phenotype appears in, which is what
    /// keeps `beta` on one unit across the matrix.
    ///
    /// Null when the column carried no computable moments (an empty or fully
    /// missing column); `None` for the same reason on both axes.
    pub response_mean: Option<f64>,
    pub response_sd: Option<f64>,

    /// Pre-normalization mean/sd of the predictor column, retained so a z-scored
    /// `beta` can be returned to raw predictor units. Master-scoped, for the
    /// reasons given on [`Self::response_mean`].
    pub predictor_mean: Option<f64>,
    pub predictor_sd: Option<f64>,

    pub error_kind: Option<String>,
    pub error_details: Option<String>,
}

/// One column in the pheno-assoc result schema: its name, Arrow type, and the
/// projection from [`PhenoAssocResult`] to an Arrow array.
///
/// This is the single source of truth. Both [`pheno_assoc_results_schema`] and
/// [`build_column`] are derived from [`pheno_assoc_columns`], so a column's
/// name, type, nullability, and value accessor live in exactly one place and
/// cannot drift apart. Adding a column is one entry here plus its
/// [`PhenoAssocResult`] field (the record/schema alignment test pins the
/// correspondence; the value round-trip test pins that the accessor reads the
/// right field).
struct ColumnSpec {
    name: &'static str,
    data_type: DataType,
    nullable: bool,
    build: fn(&[PhenoAssocResult]) -> ArrayRef,
}

impl ColumnSpec {
    fn field(&self) -> Field {
        Field::new(self.name, self.data_type.clone(), self.nullable)
    }
}

/// Collect an `Option<f64>` projection into a nullable Float64 column.
fn opt_f64(
    records: &[PhenoAssocResult],
    get: impl Fn(&PhenoAssocResult) -> Option<f64>,
) -> ArrayRef {
    let mut b = Float64Builder::with_capacity(records.len());
    for r in records {
        b.append_option(get(r));
    }
    Arc::new(b.finish())
}

/// Collect an `Option<u32>` projection into a nullable UInt32 column.
fn opt_u32(
    records: &[PhenoAssocResult],
    get: impl Fn(&PhenoAssocResult) -> Option<u32>,
) -> ArrayRef {
    let mut b = UInt32Builder::with_capacity(records.len());
    for r in records {
        b.append_option(get(r));
    }
    Arc::new(b.finish())
}

/// Collect a `&str` projection into a non-null Utf8 column.
fn str_col(records: &[PhenoAssocResult], get: impl Fn(&PhenoAssocResult) -> &str) -> ArrayRef {
    let mut b = StringBuilder::new();
    for r in records {
        b.append_value(get(r));
    }
    Arc::new(b.finish())
}

/// Collect an `Option<&str>` projection into a nullable Utf8 column.
fn opt_str_col(
    records: &[PhenoAssocResult],
    get: impl Fn(&PhenoAssocResult) -> Option<&str>,
) -> ArrayRef {
    let mut b = StringBuilder::new();
    for r in records {
        b.append_option(get(r));
    }
    Arc::new(b.finish())
}

fn u32_col(records: &[PhenoAssocResult], get: impl Fn(&PhenoAssocResult) -> u32) -> ArrayRef {
    let mut b = UInt32Builder::with_capacity(records.len());
    for r in records {
        b.append_value(get(r));
    }
    Arc::new(b.finish())
}

/// The canonical column table, built once. Both the schema and the Arrow
/// builders read from this single instance, so the `Vec` (each entry holding a
/// `DataType` and a fn pointer) is not rebuilt on every `store_batch`.
static PHENO_ASSOC_COLUMNS: LazyLock<Vec<ColumnSpec>> = LazyLock::new(build_pheno_assoc_columns);

/// Name -> index into [`PHENO_ASSOC_COLUMNS`], so [`results_to_record_batch`]
/// resolves each schema field to its projection in O(1) rather than scanning
/// the spec table per field (O(fields^2) per batch on the hot
/// streaming write path).
static PHENO_ASSOC_COLUMN_INDEX: LazyLock<HashMap<&'static str, usize>> = LazyLock::new(|| {
    PHENO_ASSOC_COLUMNS
        .iter()
        .enumerate()
        .map(|(i, spec)| (spec.name, i))
        .collect()
});

/// The canonical column table.
fn pheno_assoc_columns() -> &'static [ColumnSpec] {
    &PHENO_ASSOC_COLUMNS
}

/// The pheno-assoc result columns in canonical (logical) order, including the
/// Hive partition columns `sample_set_id` and `response_id`.
///
/// This drives both the schema and the Arrow builders; see [`ColumnSpec`].
fn build_pheno_assoc_columns() -> Vec<ColumnSpec> {
    macro_rules! col {
        ($name:expr, $ty:expr, $nullable:expr, $build:expr) => {
            ColumnSpec {
                name: $name,
                data_type: $ty,
                nullable: $nullable,
                build: $build,
            }
        };
    }

    vec![
        col!(partition_columns::RESPONSE_ID, DataType::Utf8, false, |r| {
            str_col(r, |r| &r.response_id)
        }),
        col!("predictor_id", DataType::Utf8, false, |r| str_col(r, |r| {
            &r.predictor_id
        })),
        col!(
            partition_columns::SAMPLE_SET_ID,
            DataType::Utf8,
            false,
            |r| str_col(r, |r| &r.sample_set_id)
        ),
        col!("p_value", DataType::Float64, true, |r| opt_f64(r, |r| r
            .p_value)),
        col!("beta", DataType::Float64, true, |r| opt_f64(r, |r| r.beta)),
        col!("standard_error", DataType::Float64, true, |r| opt_f64(
            r,
            |r| r.standard_error
        )),
        col!("n_samples", DataType::UInt32, false, |r| u32_col(r, |r| r
            .n_samples)),
        col!("n_response_cases", DataType::UInt32, true, |r| opt_u32(
            r,
            |r| r.n_response_cases
        )),
        col!("n_response_controls", DataType::UInt32, true, |r| opt_u32(
            r,
            |r| r.n_response_controls
        )),
        col!("test_type", DataType::Utf8, false, |r| str_col(r, |r| r
            .test_type
            .label())),
        col!("estimator", DataType::Utf8, true, |r| opt_str_col(r, |r| r
            .estimator
            .map(Estimator::label))),
        col!("response_type", DataType::Utf8, false, |r| str_col(
            r,
            |r| r.response_type.label()
        )),
        col!("predictor_type", DataType::Utf8, false, |r| str_col(
            r,
            |r| r.predictor_type.label()
        )),
        col!("odds_ratio", DataType::Float64, true, |r| opt_f64(r, |r| r
            .odds_ratio)),
        col!("test_statistic", DataType::Float64, true, |r| opt_f64(
            r,
            |r| r.test_statistic
        )),
        col!("fisher_p", DataType::Float64, true, |r| opt_f64(r, |r| r
            .fisher_p)),
        col!("n_predictor_cases", DataType::UInt32, true, |r| opt_u32(
            r,
            |r| r.n_predictor_cases
        )),
        col!("n_predictor_controls", DataType::UInt32, true, |r| {
            opt_u32(r, |r| r.n_predictor_controls)
        }),
        col!("r_unadjusted", DataType::Float64, true, |r| opt_f64(
            r,
            |r| r.r_unadjusted
        )),
        col!("r2_unadjusted", DataType::Float64, true, |r| opt_f64(
            r,
            |r| r.r2_unadjusted
        )),
        col!("p_unadjusted", DataType::Float64, true, |r| opt_f64(
            r,
            |r| r.p_unadjusted
        )),
        col!("r_adjusted", DataType::Float64, true, |r| opt_f64(r, |r| r
            .r_adjusted)),
        col!("r2_adjusted", DataType::Float64, true, |r| opt_f64(
            r,
            |r| r.r2_adjusted
        )),
        col!("p_adjusted", DataType::Float64, true, |r| opt_f64(r, |r| r
            .p_adjusted)),
        col!("response_mean", DataType::Float64, true, |r| opt_f64(
            r,
            |r| r.response_mean
        )),
        col!("response_sd", DataType::Float64, true, |r| opt_f64(
            r,
            |r| r.response_sd
        )),
        col!("predictor_mean", DataType::Float64, true, |r| opt_f64(
            r,
            |r| r.predictor_mean
        )),
        col!("predictor_sd", DataType::Float64, true, |r| opt_f64(
            r,
            |r| r.predictor_sd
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

/// Canonical (logical) Arrow schema for pheno-assoc results.
///
/// One row per (predictor, response, sample_set). Column order and types are
/// derived from [`pheno_assoc_columns`], the single source of truth verified
/// against [`PhenoAssocResult`] by the schema/record alignment test.
///
/// This is the *logical* schema, including the Hive partition columns
/// `sample_set_id` and `response_id`. Result files themselves carry the
/// [`pheno_assoc_physical_schema`] projection; readers reconstruct the partition
/// columns from the directory path.
pub fn pheno_assoc_results_schema() -> Schema {
    Schema::new(
        pheno_assoc_columns()
            .iter()
            .map(ColumnSpec::field)
            .collect::<Vec<_>>(),
    )
}

/// The pheno-assoc result table: [`pheno_assoc_results_schema`] split into the
/// columns that land in the file and the [`PARTITION_COLUMNS`] that live in the
/// Hive path.
///
/// Declaring the split here is what keeps [`pheno_assoc_physical_schema`] from
/// drifting out of the logical schema, and it is the object
/// [`empiroar_results::PartitionConfig`] is built from, so the partition-column
/// list cannot disagree with the file schema.
///
/// `from_logical` also validates in both directions — it errors if a named
/// partition column is absent from the logical schema, or is not `Utf8` (Hive
/// path segments are strings), so a typo'd or removed column fails loudly
/// instead of silently stripping nothing.
pub fn pheno_assoc_partitioned_schema() -> PartitionedSchema {
    PartitionedSchema::from_logical(Arc::new(pheno_assoc_results_schema()), PARTITION_COLUMNS)
        .expect("pheno-assoc partition columns must all be Utf8 fields of the logical schema")
}

/// Physical Arrow schema for pheno-assoc result *files*.
///
/// This is [`pheno_assoc_results_schema`] minus the partition columns
/// (`sample_set_id`, `response_id`), which are encoded in the Hive-style
/// directory path rather than duplicated in every row of the file body. Mirrors
/// GWAS's `gwas_physical_schema`, so both analyses honor the same Hive contract
/// and readers reconstruct partition columns from the path using the logical
/// schema.
///
/// Derived from [`pheno_assoc_partitioned_schema`] by an order-preserving
/// filter, so the declaration order of [`pheno_assoc_results_schema`] is
/// retained for every remaining column.
pub fn pheno_assoc_physical_schema() -> Schema {
    (**pheno_assoc_partitioned_schema().physical()).clone()
}

/// Column names that partition the output directory tree, in path order.
/// Sourced from the canonical [`partition_columns`] constants so the writer,
/// the scanner, and [`empiroar_results::PartitionConfig::validate`] agree.
pub const PARTITION_COLUMNS: &[&str] = &[
    partition_columns::SAMPLE_SET_ID,
    partition_columns::RESPONSE_ID,
];

impl ArrowResultRecord for PhenoAssocResult {
    /// The staging engine writes and compacts files, so this is the *physical*
    /// schema: partition columns live in the path, not the file body.
    fn schema() -> Arc<Schema> {
        Arc::new(pheno_assoc_physical_schema())
    }

    fn writer_props() -> WriterProperties {
        // Resolved against the same schema `Self::schema()` returns: the
        // in-file column set, as for GWAS and meta.
        crate::pheno_common::default_pheno_writer_props(&pheno_assoc_physical_schema())
    }

    fn populate_record_batch(
        records: &[Self],
        schema: &Schema,
    ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
        results_to_record_batch(records, Arc::new(schema.clone())).map_err(Into::into)
    }

    fn partition_value(&self, column: &str) -> Option<&str> {
        match column {
            c if c == partition_columns::SAMPLE_SET_ID => Some(&self.sample_set_id),
            c if c == partition_columns::RESPONSE_ID => Some(&self.response_id),
            _ => None,
        }
    }
}

/// Materialize a slice of results into an Arrow [`RecordBatch`] matching
/// `schema`.
///
/// `schema` may be either [`pheno_assoc_results_schema`] (logical, partition
/// columns included) or [`pheno_assoc_physical_schema`] (file body). Columns are
/// emitted in `schema` order and only for the fields it declares, so one
/// materialization path serves both without a second builder set to drift out of
/// sync. An unknown field name is an error rather than a silently-dropped
/// column.
pub fn results_to_record_batch(
    records: &[PhenoAssocResult],
    schema: Arc<Schema>,
) -> Result<RecordBatch, arrow::error::ArrowError> {
    let specs = pheno_assoc_columns();
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
    for field in schema.fields() {
        let spec = PHENO_ASSOC_COLUMN_INDEX
            .get(field.name().as_str())
            .map(|&i| &specs[i])
            .ok_or_else(|| {
                arrow::error::ArrowError::SchemaError(format!(
                    "pheno-assoc schema field '{}' has no PhenoAssocResult projection",
                    field.name()
                ))
            })?;
        columns.push((spec.build)(records));
    }
    RecordBatch::try_new(schema, columns)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Array, Float64Array, StringArray, UInt32Array};

    fn sample_record() -> PhenoAssocResult {
        PhenoAssocResult {
            response_id: "T2D".into(),
            predictor_id: "prot".into(),
            sample_set_id: "all_samples".into(),
            p_value: Some(1e-6),
            beta: Some(0.5),
            standard_error: Some(0.1),
            n_samples: 100,
            n_response_cases: Some(30),
            n_response_controls: Some(70),
            test_type: TestType::Logistic,
            estimator: Some(Estimator::LogisticIrls),
            response_type: ColumnKind::Binary,
            predictor_type: ColumnKind::Quantitative,
            odds_ratio: Some(0.5f64.exp()),
            test_statistic: Some(5.0),
            fisher_p: None,
            n_predictor_cases: None,
            n_predictor_controls: None,
            r_unadjusted: Some(0.2),
            r2_unadjusted: Some(0.04),
            p_unadjusted: Some(0.01),
            r_adjusted: Some(0.18),
            r2_adjusted: Some(0.0324),
            p_adjusted: Some(0.02),
            response_mean: Some(0.3),
            response_sd: Some(0.46),
            predictor_mean: Some(1.0),
            predictor_sd: Some(0.5),
            error_kind: None,
            error_details: None,
        }
    }

    /// The logical column order is a published contract (consumers read the
    /// file body positionally and the Python record mirrors it), so it is pinned
    /// literally rather than left to whatever the spec table happens to say.
    /// Identifiers lead, then the headline estimate, then counts, provenance,
    /// and diagnostics.
    #[test]
    fn logical_schema_column_order_is_pinned() {
        let actual: Vec<String> = pheno_assoc_results_schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        assert_eq!(
            actual,
            vec![
                "response_id",
                "predictor_id",
                "sample_set_id",
                "p_value",
                "beta",
                "standard_error",
                "n_samples",
                "n_response_cases",
                "n_response_controls",
                "test_type",
                "estimator",
                "response_type",
                "predictor_type",
                "odds_ratio",
                "test_statistic",
                "fisher_p",
                "n_predictor_cases",
                "n_predictor_controls",
                "r_unadjusted",
                "r2_unadjusted",
                "p_unadjusted",
                "r_adjusted",
                "r2_adjusted",
                "p_adjusted",
                "response_mean",
                "response_sd",
                "predictor_mean",
                "predictor_sd",
                "error_kind",
                "error_details",
            ]
        );
    }

    /// Every logical schema field must have a record projection, so the batch is
    /// full-width and type-compatible with the declared schema.
    #[test]
    fn logical_schema_matches_record_batch_columns() {
        let schema = Arc::new(pheno_assoc_results_schema());
        let record = sample_record();
        let batch =
            results_to_record_batch(std::slice::from_ref(&record), schema.clone()).expect("batch");
        assert_eq!(batch.num_columns(), schema.fields().len());
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(batch.schema(), schema);
    }

    /// The physical schema (what actually lands in a file) must also materialize
    /// cleanly through the same path, since the staging engine writes it.
    #[test]
    fn physical_schema_matches_record_batch_columns() {
        let schema = Arc::new(pheno_assoc_physical_schema());
        let record = sample_record();
        let batch =
            results_to_record_batch(std::slice::from_ref(&record), schema.clone()).expect("batch");
        assert_eq!(batch.num_columns(), schema.fields().len());
        assert_eq!(batch.schema(), schema);
    }

    /// The physical schema is exactly the logical one minus the Hive partition
    /// columns, in the same relative order. Partition values live in the
    /// directory path, so duplicating them per row would be dead weight.
    #[test]
    fn physical_schema_drops_exactly_the_partition_columns() {
        let logical: Vec<String> = pheno_assoc_results_schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        let physical: Vec<String> = pheno_assoc_physical_schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();

        for column in PARTITION_COLUMNS {
            assert!(
                logical.contains(&column.to_string()),
                "logical schema must expose partition column {column}"
            );
            assert!(
                !physical.contains(&column.to_string()),
                "physical schema must not carry partition column {column}"
            );
        }
        let expected: Vec<String> = logical
            .into_iter()
            .filter(|c| !PARTITION_COLUMNS.contains(&c.as_str()))
            .collect();
        assert_eq!(physical, expected, "relative order is preserved");
    }

    /// `ArrowResultRecord::schema` is what the staging writer uses; it must be
    /// the physical schema or partition columns would be written into the body.
    #[test]
    fn record_schema_is_the_physical_schema() {
        assert_eq!(
            PhenoAssocResult::schema().as_ref(),
            &pheno_assoc_physical_schema()
        );
    }

    /// `pheno_assoc_partitioned_schema` is the single declaration of which
    /// columns live in the path, and it is what `PartitionConfig` is built from.
    /// Pinning it here means the physical schema and the partition-column list
    /// cannot drift apart independently.
    #[test]
    fn partitioned_schema_declares_the_canonical_partition_columns() {
        assert_eq!(
            pheno_assoc_partitioned_schema().partition_columns(),
            PARTITION_COLUMNS,
            "the table's path columns are the declared partition columns, in path order"
        );
    }

    /// The same alignment check through the trait the staging engine actually
    /// calls, so the schema-driven builder is pinned against
    /// `PhenoAssocResult::schema()` rather than only against
    /// `pheno_assoc_physical_schema()` directly.
    #[test]
    fn pheno_assoc_result_batch_matches_its_declared_schema() {
        empiroar_results::verify_schema_alignment(std::slice::from_ref(&sample_record()))
            .expect("PhenoAssocResult must materialize its declared schema");
    }

    /// Partition routing must resolve both configured columns from the record;
    /// a `None` here would fail the write with a missing-partition-value error.
    #[test]
    fn partition_values_resolve_for_every_partition_column() {
        let record = sample_record();
        assert_eq!(
            record.partition_value(partition_columns::SAMPLE_SET_ID),
            Some("all_samples")
        );
        assert_eq!(
            record.partition_value(partition_columns::RESPONSE_ID),
            Some("T2D")
        );
        assert_eq!(record.partition_value("predictor_id"), None);
    }

    #[test]
    fn test_type_label_projection_is_stable() {
        assert_eq!(TestType::Linear.label(), "linear");
        assert_eq!(TestType::Logistic.label(), "logistic");
    }

    #[test]
    fn predictor_type_label_projection_is_stable() {
        assert_eq!(ColumnKind::Binary.label(), "binary");
        assert_eq!(ColumnKind::Quantitative.label(), "quantitative");
    }

    /// The two type columns must be independently addressable. They share a type
    /// (`ColumnKind`) and a projection shape (non-null `Utf8` off `.label()`), so a
    /// transposed accessor is invisible to the schema-shape and label tests — and
    /// it is exactly the mistake that would make `response_type` a duplicate of
    /// `predictor_type` on every row of a mixed run.
    ///
    /// Asserted in **both** orientations, because a single fixture only rules out
    /// one direction of the swap.
    #[test]
    fn the_two_type_columns_are_independently_addressable() {
        let schema = Arc::new(pheno_assoc_results_schema());
        let read = |record: &PhenoAssocResult, name: &str| -> String {
            let batch = results_to_record_batch(std::slice::from_ref(record), schema.clone())
                .expect("batch");
            let idx = schema.index_of(name).expect(name);
            batch
                .column(idx)
                .as_any()
                .downcast_ref::<StringArray>()
                .expect(name)
                .value(0)
                .to_string()
        };

        for (response, predictor) in [
            (ColumnKind::Binary, ColumnKind::Quantitative),
            (ColumnKind::Quantitative, ColumnKind::Binary),
        ] {
            let mut record = sample_record();
            record.response_type = response;
            record.predictor_type = predictor;
            assert_eq!(read(&record, "response_type"), response.label());
            assert_eq!(read(&record, "predictor_type"), predictor.label());
        }
    }

    /// These labels are what a consumer writes in a `WHERE` clause to select a
    /// `beta` scale, so they are a published contract: renaming one silently
    /// turns a working filter into one that matches nothing.
    #[test]
    fn estimator_label_projection_is_stable() {
        assert_eq!(Estimator::LogisticIrls.label(), "logistic_irls");
        assert_eq!(Estimator::Ols.label(), "ols");
        assert_eq!(Estimator::LinearProbability.label(), "linear_probability");
    }

    /// The three labels must be distinct, which is the property that makes
    /// `GROUP BY estimator` a partition of the fitted rows by `beta` scale. A
    /// copy-paste collision in [`Estimator::label`] would silently merge two
    /// scales into one bucket — the exact defect this column exists to prevent.
    #[test]
    fn estimator_labels_are_distinct() {
        let labels = [
            Estimator::LogisticIrls.label(),
            Estimator::Ols.label(),
            Estimator::LinearProbability.label(),
        ];
        let unique: std::collections::HashSet<&str> = labels.iter().copied().collect();
        assert_eq!(
            unique.len(),
            labels.len(),
            "each estimator must have its own label: {labels:?}"
        );
    }

    /// Value-level round-trip: every schema column must carry its own record
    /// field. This is what the name/order alignment test cannot see — a
    /// transposed accessor (e.g. `n_predictor_cases` reading
    /// `n_response_cases`) keeps the schema shape intact but corrupts values.
    /// Each field gets a distinct sentinel so a swap surfaces as a mismatch.
    #[test]
    fn every_column_projects_its_own_record_field() {
        let record = PhenoAssocResult {
            response_id: "response_id".into(),
            predictor_id: "predictor_id".into(),
            sample_set_id: "sample_set_id".into(),
            p_value: Some(13.0),
            beta: Some(10.0),
            standard_error: Some(11.0),
            n_samples: 1,
            n_response_cases: Some(2),
            n_response_controls: Some(3),
            test_type: TestType::Linear,
            // A pairing that only a transposed accessor could produce: `linear`
            // with `linear_probability` is contradictory as a real row (the LPM
            // is a logistic-path fallback), which is exactly what makes it a
            // sentinel — if the two columns ever read the same field, one of
            // these assertions fails.
            estimator: Some(Estimator::LinearProbability),
            // The two type columns must differ, or a transposed accessor would
            // read the same string from either field and pass. The pairing is also
            // contradictory as a real row (`quantitative` response with `linear`
            // `test_type` is consistent, but this row's `estimator` is the
            // binary-only LPM), which is the point of a sentinel.
            response_type: ColumnKind::Quantitative,
            predictor_type: ColumnKind::Binary,
            odds_ratio: Some(14.0),
            test_statistic: Some(12.0),
            fisher_p: Some(23.0),
            n_predictor_cases: Some(4),
            n_predictor_controls: Some(5),
            r_unadjusted: Some(15.0),
            r2_unadjusted: Some(16.0),
            p_unadjusted: Some(17.0),
            r_adjusted: Some(18.0),
            r2_adjusted: Some(19.0),
            p_adjusted: Some(20.0),
            response_mean: Some(24.0),
            response_sd: Some(25.0),
            predictor_mean: Some(21.0),
            predictor_sd: Some(22.0),
            error_kind: Some("error_kind".into()),
            error_details: Some("error_details".into()),
        };

        let schema = Arc::new(pheno_assoc_results_schema());
        let batch =
            results_to_record_batch(std::slice::from_ref(&record), schema.clone()).expect("batch");

        let str_at = |name: &str| -> Option<String> {
            let idx = schema.index_of(name).expect(name);
            let arr = batch
                .column(idx)
                .as_any()
                .downcast_ref::<StringArray>()
                .expect(name);
            arr.is_valid(0).then(|| arr.value(0).to_string())
        };
        let u32_at = |name: &str| -> Option<u32> {
            let idx = schema.index_of(name).expect(name);
            let arr = batch
                .column(idx)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .expect(name);
            arr.is_valid(0).then(|| arr.value(0))
        };
        let f64_at = |name: &str| -> Option<f64> {
            let idx = schema.index_of(name).expect(name);
            let arr = batch
                .column(idx)
                .as_any()
                .downcast_ref::<Float64Array>()
                .expect(name);
            arr.is_valid(0).then(|| arr.value(0))
        };
        assert_eq!(
            str_at(partition_columns::RESPONSE_ID).as_deref(),
            Some("response_id")
        );
        assert_eq!(str_at("predictor_id").as_deref(), Some("predictor_id"));
        assert_eq!(
            str_at(partition_columns::SAMPLE_SET_ID).as_deref(),
            Some("sample_set_id")
        );
        assert_eq!(f64_at("p_value"), Some(13.0));
        assert_eq!(f64_at("beta"), Some(10.0));
        assert_eq!(f64_at("standard_error"), Some(11.0));
        assert_eq!(u32_at("n_samples"), Some(1));
        assert_eq!(u32_at("n_response_cases"), Some(2));
        assert_eq!(u32_at("n_response_controls"), Some(3));
        assert_eq!(str_at("test_type").as_deref(), Some("linear"));
        assert_eq!(str_at("estimator").as_deref(), Some("linear_probability"));
        assert_eq!(str_at("response_type").as_deref(), Some("quantitative"));
        assert_eq!(str_at("predictor_type").as_deref(), Some("binary"));
        assert_eq!(f64_at("odds_ratio"), Some(14.0));
        assert_eq!(f64_at("test_statistic"), Some(12.0));
        assert_eq!(f64_at("fisher_p"), Some(23.0));
        assert_eq!(u32_at("n_predictor_cases"), Some(4));
        assert_eq!(u32_at("n_predictor_controls"), Some(5));
        assert_eq!(f64_at("r_unadjusted"), Some(15.0));
        assert_eq!(f64_at("r2_unadjusted"), Some(16.0));
        assert_eq!(f64_at("p_unadjusted"), Some(17.0));
        assert_eq!(f64_at("r_adjusted"), Some(18.0));
        assert_eq!(f64_at("r2_adjusted"), Some(19.0));
        assert_eq!(f64_at("p_adjusted"), Some(20.0));
        assert_eq!(f64_at("response_mean"), Some(24.0));
        assert_eq!(f64_at("response_sd"), Some(25.0));
        assert_eq!(f64_at("predictor_mean"), Some(21.0));
        assert_eq!(f64_at("predictor_sd"), Some(22.0));
        assert_eq!(str_at("error_kind").as_deref(), Some("error_kind"));
        assert_eq!(str_at("error_details").as_deref(), Some("error_details"));
    }

    /// Nullable columns must round-trip a `None` as an Arrow null, not a
    /// placeholder value — the failed-pair rows depend on it.
    #[test]
    fn nullable_columns_round_trip_none() {
        let mut record = sample_record();
        record.n_response_cases = None;
        record.n_predictor_cases = None;
        record.beta = None;
        record.error_kind = None;
        // Null on every row with a quantitative axis, which is every row of a
        // quantitative-response run — a placeholder there would read as a 2x2
        // statistic on a pair that has no 2x2.
        record.fisher_p = None;
        // Null on every row where no estimate is reported, which is where a placeholder would
        // do the most damage: an `estimator` string on an estimate-less row would
        // read as "this solver produced these numbers".
        record.estimator = None;
        // Null when the column carried no computable moments. A placeholder would
        // be worse here than elsewhere: these are the columns a reader *divides*
        // `beta` by, so a `0.0` sentinel would produce an infinity rather than a
        // visible absence.
        record.response_mean = None;
        record.response_sd = None;

        let schema = Arc::new(pheno_assoc_results_schema());
        let batch =
            results_to_record_batch(std::slice::from_ref(&record), schema.clone()).expect("batch");

        for name in [
            "n_response_cases",
            "n_predictor_cases",
            "beta",
            "error_kind",
            "fisher_p",
            "estimator",
            "response_mean",
            "response_sd",
        ] {
            let idx = schema.index_of(name).expect(name);
            assert!(batch.column(idx).is_null(0), "{name} should be null");
        }
    }

    /// An exact fit reports `test_statistic = ±inf` (the limit of
    /// `beta / standard_error` as the residual error vanishes), so the column
    /// must carry infinity through Arrow rather than coercing it to a null or a
    /// finite sentinel. Both would misrepresent the row: a null reads as "no
    /// test was run", and a sentinel is indistinguishable from a measurement.
    ///
    /// Asserted at the batch layer because that is where a `Float64Array`
    /// builder would be the thing to swallow it; `is_valid` plus an explicit
    /// `is_infinite` check pins both halves.
    #[test]
    fn an_infinite_test_statistic_survives_the_arrow_projection() {
        let schema = Arc::new(pheno_assoc_results_schema());
        let idx = schema.index_of("test_statistic").expect("test_statistic");

        for statistic in [f64::INFINITY, f64::NEG_INFINITY] {
            let mut record = sample_record();
            record.test_statistic = Some(statistic);
            let batch = results_to_record_batch(std::slice::from_ref(&record), schema.clone())
                .expect("batch");
            let arr = batch
                .column(idx)
                .as_any()
                .downcast_ref::<Float64Array>()
                .expect("float column");
            assert!(
                arr.is_valid(0),
                "an infinite statistic is a value, not a null"
            );
            assert_eq!(
                arr.value(0),
                statistic,
                "the sign of the limit must survive: it carries the direction \
                 of the exact relationship"
            );
        }
    }

    /// A schema field with no record projection must error loudly rather than
    /// silently yielding a narrower batch.
    #[test]
    fn unknown_schema_field_errors() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "not_a_field",
            DataType::Utf8,
            true,
        )]));
        let record = sample_record();
        let err = results_to_record_batch(std::slice::from_ref(&record), schema)
            .expect_err("unknown field must error");
        assert!(
            err.to_string().contains("not_a_field"),
            "error names the field: {err}"
        );
    }
}
