//! Result tables.
//!
//! Three tables, because causal inference produces three genuinely different
//! grains and flattening them would lose information:
//!
//! - [`mr_result::MrResult`] — one row per (exposure, outcome, method): the
//!   estimate and its diagnostics.
//! - [`mr_instrument::MrInstrumentRow`] — one row per (exposure, outcome,
//!   variant): what each instrument contributed, or why it was excluded. This is
//!   the table that makes an estimate auditable; without it a reported instrument
//!   count cannot be reconciled against the input.
//! - [`network_edge::CausalNetworkRow`] — one row per ordered trait pair: the
//!   recovered direct effect.
//!
//! All three name the cause `exposure_id` and the effect `outcome_id`, including
//! the network table, so one set of partition columns and one mental model covers
//! everything.
//!
//! # The column table pattern
//!
//! Each table declares a `ColumnSpec` list: name, type, nullability, and the
//! projection that builds the Arrow array. Schema and builders are both derived
//! from that one list, so a column's type cannot drift from the code that fills
//! it, and adding a column is one appended entry — which is what lets the
//! parallel method tracks extend these tables without colliding.
//!
//! The machinery is generic over the record type because there are three tables.
//! Pheno-assoc has the same pattern written concretely, having only one.

pub mod mr_instrument;
pub mod mr_result;
mod network_edge;

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{ArrayRef, BooleanBuilder, Float64Builder, StringBuilder, UInt32Builder};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use empiroar_parquet::{DictionaryPolicy, ParquetWriteOptions};
use empiroar_storage::partition_encoding::build_partition_segment;
use parquet::file::properties::WriterProperties;

use crate::error::CausalError;

pub use mr_instrument::{mr_instruments_results_schema, MrInstrumentRow};
pub use mr_result::{
    mr_results_schema, FailedFit, FailureCause, FitEnvironments, MrDiagnosticColumns, MrFitScope,
    MrResult,
};
pub use network_edge::{causal_network_results_schema, CausalNetworkRow};

/// One column: its Arrow field and the projection that materializes it.
pub(crate) struct ColumnSpec<R> {
    pub(crate) name: &'static str,
    pub(crate) data_type: DataType,
    pub(crate) nullable: bool,
    pub(crate) build: fn(&[R]) -> ArrayRef,
}

impl<R> ColumnSpec<R> {
    pub(crate) fn field(&self) -> Field {
        Field::new(self.name, self.data_type.clone(), self.nullable)
    }
}

/// Declare a [`ColumnSpec`] compactly.
macro_rules! col {
    ($name:expr, $ty:expr, $nullable:expr, $build:expr) => {
        $crate::results::ColumnSpec {
            name: $name,
            data_type: $ty,
            nullable: $nullable,
            build: $build,
        }
    };
}
pub(crate) use col;

pub(crate) fn f64_col<R>(records: &[R], get: impl Fn(&R) -> f64) -> ArrayRef {
    let mut builder = Float64Builder::with_capacity(records.len());
    for record in records {
        builder.append_value(get(record));
    }
    Arc::new(builder.finish())
}

pub(crate) fn opt_f64_col<R>(records: &[R], get: impl Fn(&R) -> Option<f64>) -> ArrayRef {
    let mut builder = Float64Builder::with_capacity(records.len());
    for record in records {
        builder.append_option(get(record));
    }
    Arc::new(builder.finish())
}

pub(crate) fn u32_col<R>(records: &[R], get: impl Fn(&R) -> u32) -> ArrayRef {
    let mut builder = UInt32Builder::with_capacity(records.len());
    for record in records {
        builder.append_value(get(record));
    }
    Arc::new(builder.finish())
}

pub(crate) fn opt_u32_col<R>(records: &[R], get: impl Fn(&R) -> Option<u32>) -> ArrayRef {
    let mut builder = UInt32Builder::with_capacity(records.len());
    for record in records {
        builder.append_option(get(record));
    }
    Arc::new(builder.finish())
}

pub(crate) fn bool_col<R>(records: &[R], get: impl Fn(&R) -> bool) -> ArrayRef {
    let mut builder = BooleanBuilder::with_capacity(records.len());
    for record in records {
        builder.append_value(get(record));
    }
    Arc::new(builder.finish())
}

pub(crate) fn opt_bool_col<R>(records: &[R], get: impl Fn(&R) -> Option<bool>) -> ArrayRef {
    let mut builder = BooleanBuilder::with_capacity(records.len());
    for record in records {
        builder.append_option(get(record));
    }
    Arc::new(builder.finish())
}

pub(crate) fn str_col<R>(records: &[R], get: impl Fn(&R) -> &str) -> ArrayRef {
    let mut builder = StringBuilder::new();
    for record in records {
        builder.append_value(get(record));
    }
    Arc::new(builder.finish())
}

pub(crate) fn opt_str_col<R>(records: &[R], get: impl Fn(&R) -> Option<&str>) -> ArrayRef {
    let mut builder = StringBuilder::new();
    for record in records {
        builder.append_option(get(record));
    }
    Arc::new(builder.finish())
}

/// The Arrow schema a column table declares, in declaration order.
pub(crate) fn schema_from_columns<R>(columns: &[ColumnSpec<R>]) -> Schema {
    Schema::new(columns.iter().map(ColumnSpec::field).collect::<Vec<_>>())
}

/// Name to spec index, so batch assembly resolves each field in constant time
/// rather than scanning the table per field.
pub(crate) fn column_index<R>(columns: &[ColumnSpec<R>]) -> HashMap<&'static str, usize> {
    columns
        .iter()
        .enumerate()
        .map(|(index, spec)| (spec.name, index))
        .collect()
}

/// Materialize `records` into a batch matching `schema`.
///
/// `schema` may be either the logical schema or the physical one: columns are
/// emitted in `schema` order and only for the fields it declares, so one
/// materialization path serves both. An unknown field is an error rather than a
/// silently dropped column — the failure mode where a reader sees a column of
/// nulls instead of a hard error is the one worth preventing.
pub(crate) fn batch_from_columns<R>(
    records: &[R],
    schema: Arc<Schema>,
    columns: &[ColumnSpec<R>],
    index: &HashMap<&'static str, usize>,
    table: &str,
) -> Result<RecordBatch, arrow::error::ArrowError> {
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
    for field in schema.fields() {
        let spec = index
            .get(field.name().as_str())
            .map(|&i| &columns[i])
            .ok_or_else(|| {
                arrow::error::ArrowError::SchemaError(format!(
                    "{table} schema field '{}' has no record projection",
                    field.name()
                ))
            })?;
        arrays.push((spec.build)(records));
    }
    RecordBatch::try_new(schema, arrays)
}

/// Parquet write options shared by the causal result tables.
///
/// Dictionary encoding is limited to the genuinely low-cardinality string
/// columns. `method_id` and `analysis_type` are near-constant within a file;
/// `error_kind`, `exclusion_reason`, and the allele columns draw from small fixed
/// sets. `variant_id` is deliberately absent: it is the varying axis of the
/// per-instrument table and therefore near-unique per file, where a dictionary
/// costs space rather than saving it.
///
/// `outcome_id` is absent because it is the one partition column of all three
/// tables: present in the Hive path and not in the file body, so listing it would
/// be inert.
///
/// `exposure_id` is a different case, and worth stating rather than leaving to
/// inference. It **is** a file column now, in all three tables — the
/// per-instrument table stopped partitioning on it (see
/// `mr_instrument::PARTITION_COLUMNS`) and the other two never did. It is left
/// out of the allowlist because this one option set serves three tables whose
/// cardinality for that column differs by orders of magnitude: within one
/// outcome's file it repeats once per candidate variant in the instrument table,
/// once per method in the estimate table, and **not at all** in the network table,
/// which carries one row per ordered pair. A dictionary entry would help the first
/// two and be inert-to-harmful in the third, and this crate has measured neither.
/// Resolving it means one option set per table rather than one allowlist edit,
/// which is why it is recorded here instead of guessed at.
pub fn causal_write_options() -> ParquetWriteOptions {
    ParquetWriteOptions::default().with_dictionary(DictionaryPolicy::OnlyColumns(
        [
            "method_id",
            "analysis_type",
            "error_kind",
            "error_details",
            "exclusion_reason",
            "effect_allele",
            "other_allele",
            "chrom",
            "environment_ids",
        ]
        .iter()
        .map(|c| c.to_string())
        .collect(),
    ))
}

/// Writer properties for a causal result table.
///
/// Takes the schema because per-column encodings are derived from it rather than
/// hand-listed.
pub fn causal_writer_props(schema: &Schema) -> WriterProperties {
    causal_write_options().build(schema)
}

/// Check that `trait_id` can serve as a Hive partition value, before any work is
/// done with it.
///
/// # Why this is not paranoia
///
/// Trait ids become the `outcome_id` / `exposure_id` partition columns of all
/// three tables above, and a partition value may contain only `[A-Za-z0-9._-]`.
/// A GWAS `phenotype_id` is under no such obligation: when `--phenotypes` is
/// omitted, GWAS auto-discovers *every* phenotype column in the input schema,
/// raw names included — `empiroar-gwas`'s own preflight cites
/// `"Body mass index (BMI)"`, whose spaces and parentheses are both illegal. MR
/// reads those ids through `SumstatSource::trait_id`, so an unusable id is a
/// realistic input rather than a defensive case.
///
/// # Why it must be called early
///
/// The writer already rejects a bad value, so nothing corrupt can reach disk —
/// but it rejects it *at the first write*, and an all-pairs MR run performs O(K²)
/// pair fits before writing anything. Discovering the problem there throws away
/// the entire run's compute for a defect that was visible from the trait list.
/// This is the same reasoning behind `validate_resolved_partition_values` in
/// `empiroar-gwas`, which validates resolved ids at the config boundary.
///
/// # Why it delegates
///
/// It calls [`build_partition_segment`] — the function the writer itself uses —
/// rather than reimplementing the charset. Two layers that decide the same
/// question independently eventually disagree; delegating makes that impossible,
/// and a test pins the two verdicts together.
///
/// Note it deliberately uses `build_partition_segment` and **not** the laxer
/// `validate_partition_value`: the latter accepts the literal
/// `__HIVE_DEFAULT_PARTITION__` sentinel, which the writer then rejects as a
/// reserved value. A preflight built on the laxer check would pass an id that
/// still fails at write time, which is worse than no preflight — it would make
/// the guarantee look stronger than it is.
pub fn validate_trait_id(role: &'static str, trait_id: &str) -> Result<(), CausalError> {
    build_partition_segment(role, trait_id).map_err(|err| CausalError::InvalidTraitId {
        role,
        trait_id: trait_id.to_string(),
        detail: err.to_string(),
    })?;
    Ok(())
}

/// [`validate_trait_id`] over a whole trait list, failing on the first bad id.
///
/// The network entry point: a K-trait network should validate all K up front, for
/// the same reason
/// [`MrMethodParams::effective_max_network_traits`](crate::registry::MrMethodParams::effective_max_network_traits)
/// bounds K up front — fail before the expensive part, not during it.
pub fn validate_trait_ids(role: &'static str, trait_ids: &[Arc<str>]) -> Result<(), CausalError> {
    for trait_id in trait_ids {
        validate_trait_id(role, trait_id)?;
    }
    Ok(())
}

#[cfg(test)]
mod trait_id_tests {
    use super::*;
    use empiroar_storage::partition_columns;

    const OUTCOME: &str = partition_columns::OUTCOME_ID;

    #[test]
    fn conventional_trait_ids_are_accepted() {
        for id in [
            "cad",
            "ldl_cholesterol",
            "BMI",
            "trait-1",
            "cohort.30760.irnt",
            "IL6R",
        ] {
            validate_trait_id(OUTCOME, id)
                .unwrap_or_else(|e| panic!("{id} should be a legal partition value: {e}"));
        }
    }

    /// The case `empiroar-gwas`'s own preflight cites: when `--phenotypes` is
    /// omitted GWAS auto-discovers every phenotype column, raw names included, and
    /// a raw name carries spaces and parentheses. This is the realistic input this
    /// check exists for, not a contrived one.
    #[test]
    fn a_raw_gwas_phenotype_name_is_rejected_by_role_and_value() {
        let err = validate_trait_id(OUTCOME, "Body mass index (BMI)")
            .expect_err("spaces and parentheses are outside [A-Za-z0-9._-]");
        assert!(matches!(
            err,
            CausalError::InvalidTraitId {
                role: "outcome_id",
                ..
            }
        ));
        let rendered = err.to_string();
        assert!(rendered.contains("outcome_id"), "{rendered}");
        assert!(rendered.contains("Body mass index (BMI)"), "{rendered}");
    }

    #[test]
    fn an_empty_trait_id_is_rejected() {
        let err = validate_trait_id(OUTCOME, "").expect_err("empty is not a partition value");
        assert!(matches!(err, CausalError::InvalidTraitId { .. }));
        assert!(err.to_string().contains("outcome_id"), "{err}");
    }

    /// **This is the test that justifies delegating to `build_partition_segment`
    /// rather than the laxer `validate_partition_value`.** The latter accepts the
    /// reserved null sentinel, which the writer then refuses — so a preflight built
    /// on it would pass an id that still dies at write time, making the guarantee
    /// look stronger than it is.
    #[test]
    fn the_reserved_null_sentinel_is_rejected() {
        let err = validate_trait_id(OUTCOME, "__HIVE_DEFAULT_PARTITION__")
            .expect_err("the sentinel is reserved for the null path");
        assert!(matches!(err, CausalError::InvalidTraitId { .. }));
        // The laxer check would have let this through; assert that it would, so the
        // reason for the choice is visible rather than folklore.
        assert!(
            empiroar_storage::partition_encoding::validate_partition_value(
                "__HIVE_DEFAULT_PARTITION__"
            )
            .is_ok(),
            "if the laxer check now rejects the sentinel, this test's premise is stale"
        );
    }

    /// Pins the two layers together: whatever this helper says about an id, the
    /// writer must say the same. A charset change in `empiroar-storage` that this
    /// crate did not follow shows up here rather than in a failed overnight run.
    #[test]
    fn the_verdict_always_matches_the_writer() {
        for id in [
            "cad",
            "ldl_cholesterol",
            "Body mass index (BMI)",
            "",
            "__HIVE_DEFAULT_PARTITION__",
            "trait/with/slashes",
            "café",
            "a b",
            "ok.but-fine_1",
        ] {
            let ours = validate_trait_id(OUTCOME, id).is_ok();
            let writers = build_partition_segment(OUTCOME, id).is_ok();
            assert_eq!(ours, writers, "disagreement on {id:?}");
        }
    }

    #[test]
    fn a_list_fails_on_the_first_bad_id_and_names_it() {
        let ids: Vec<Arc<str>> = ["cad", "ldl", "Body mass index (BMI)", "t2d"]
            .iter()
            .map(|s| Arc::from(*s))
            .collect();
        let err = validate_trait_ids(OUTCOME, &ids).expect_err("one id is illegal");
        assert!(err.to_string().contains("Body mass index (BMI)"), "{err}");

        let all_fine: Vec<Arc<str>> = ["cad", "ldl", "t2d"]
            .iter()
            .map(|s| Arc::from(*s))
            .collect();
        validate_trait_ids(OUTCOME, &all_fine).expect("all legal");
    }

    /// A bad trait id aborts the run rather than producing a row, so it must carry
    /// no taxonomy entry — the per-pair ledger would misreport it as an analysis
    /// failure of some work unit.
    #[test]
    fn an_invalid_trait_id_has_no_taxonomy_kind() {
        let err = validate_trait_id(OUTCOME, "a b").expect_err("illegal");
        assert_eq!(err.kind(), None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Partition columns live in the Hive path, so a dictionary entry for one
    /// would be inert. Catching it here prevents a misleading allowlist.
    ///
    /// `outcome_id` is the only such column across all three tables. `exposure_id`
    /// is deliberately **not** asserted against: it is a file column now, so its
    /// absence from the allowlist is an unmeasured compression trade rather than a
    /// structural fact — see [`causal_write_options`]. Asserting it here would pin
    /// that trade as though it had been decided.
    #[test]
    fn the_dictionary_allowlist_names_no_partition_column() {
        let options = causal_write_options();
        let allowlisted = match &options.dictionary {
            DictionaryPolicy::OnlyColumns(columns) => columns.clone(),
            other => panic!("expected an allowlist, got {other:?}"),
        };
        let partition_column = empiroar_storage::partition_columns::OUTCOME_ID;
        assert!(
            !allowlisted.iter().any(|c| c == partition_column),
            "{partition_column} is a path column, so dictionary-encoding it is inert"
        );
        // The premise of the assertion above: every table partitions on the
        // outcome and nothing else, so there is exactly one path column to check.
        for columns in [
            mr_result::PARTITION_COLUMNS,
            mr_instrument::PARTITION_COLUMNS,
            network_edge::PARTITION_COLUMNS,
        ] {
            assert_eq!(
                columns,
                &[partition_column],
                "a table that regained a second partition level needs its own \
                 entry in this check"
            );
        }
    }

    /// `variant_id` is near-unique per file, where a dictionary costs space.
    #[test]
    fn the_high_cardinality_variant_column_is_not_dictionary_encoded() {
        let allowlisted = match &causal_write_options().dictionary {
            DictionaryPolicy::OnlyColumns(columns) => columns.clone(),
            other => panic!("expected an allowlist, got {other:?}"),
        };
        assert!(!allowlisted.iter().any(|c| c == "variant_id"));
        assert!(allowlisted.iter().any(|c| c == "method_id"));
    }
}
