//! The per-instrument table: one row per (exposure, outcome, variant).
//!
//! # Why this table exists
//!
//! An MR estimate is a weighted average over instruments, and its credibility
//! rests entirely on which instruments went into it. A result that reports "14
//! instruments" from a candidate set of 30 is uninterpretable without knowing
//! what happened to the other 16 — dropped for LD, for weak association, for
//! failing to harmonize, or judged pleiotropic by the method itself. Those are
//! very different situations, and the first three are configuration problems the
//! caller can act on.
//!
//! So every candidate variant gets a row, whether or not it was used, with a
//! reason when it was not. The invariant worth holding onto: for any
//! (exposure, outcome), `count(selected) + count(excluded)` equals the candidate
//! set, and `count(selected)` equals the estimate's `n_instruments_used`.

use std::error::Error;
use std::sync::{Arc, LazyLock};

use arrow::datatypes::{DataType, Schema};
use arrow::record_batch::RecordBatch;
use empiroar_parquet::PartitionedSchema;
use empiroar_results::ArrowResultRecord;
use empiroar_storage::partition_columns;
use parquet::file::properties::WriterProperties;

use crate::data::ExclusionReason;
use crate::results::{
    batch_from_columns, bool_col, col, column_index, opt_f64_col, opt_str_col, schema_from_columns,
    str_col, u32_col, ColumnSpec,
};

/// Hive partition columns, in path order.
///
/// # One level, not two — the directory count is what binds
///
/// Partitioning on `outcome_id` **and** `exposure_id` would suit this, the largest of
/// the three tables, on the grounds that "pruning to a single (outcome, exposure)
/// pair is the common read". That read argument is true; the write cost it ignores
/// is what decides the layout.
///
/// A second level means **one Hive directory per ordered pair**. At the workload
/// this crate is designed for — K = 15,000 traits, so K(K−1) = 2.25×10⁸ ordered
/// pairs — that is 2.25×10⁸ directories unscreened, and still 2.25×10⁶ at the
/// f = 1% of pairs [`crate::screen`] is there to leave surviving. Screening
/// reduces how many rows are written; it does not change the fact that each
/// surviving pair claims a directory of its own.
///
/// That count lands on the write path four times over.
/// `StagingResultsRepository` keys `partition_batch_counts`,
/// `chromosome_partitions`, `completed_compactions`, and `failed_compactions` on
/// the partition string, each behind its own `Mutex`, and submits **one
/// compaction task per partition**. So per-pair partitioning turns bookkeeping
/// that should be O(K) into O(K²) map entries behind single locks, and one
/// compaction per pair.
///
/// It also makes one-row files the default rather than an accident. `pheno-assoc`
/// measured this exact failure: 82,330 rows became 82,330 one-row files and
/// **580 MB written to produce 8.6 MB**, because batches were accumulated along
/// the parallel axis rather than the partition axis. With a directory per pair
/// there is no batching axis left to get right — a pair's rows are all a pair
/// has.
///
/// # What is given up, stated plainly
///
/// Reading one pair is a file read plus a predicate on
/// the `exposure_id` file column. Parquet can still skip row groups by that
/// column's min/max statistics, but only to the extent rows for one exposure are
/// **contiguous** within the file — which nothing here guarantees, and which is a
/// property of how a runner batches, not of this schema. So the honest statement
/// is that pair-level reads got cheaper to *write* and no better than
/// row-group-filtered to *read*, and a runner that wants selective statistics
/// owes it a clustering choice.
///
/// `mr_results` and `causal_network` already partition on the outcome alone. All
/// three agree, which is also what makes one set of partition columns a
/// meaningful shared vocabulary rather than a per-table accident.
pub const PARTITION_COLUMNS: &[&str] = &[partition_columns::OUTCOME_ID];

/// One candidate instrument's contribution to one exposure-outcome analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct MrInstrumentRow {
    /// Partition column.
    pub outcome_id: Arc<str>,
    /// An ordinary file column, not a path column — see `PARTITION_COLUMNS` for
    /// why one Hive directory per pair was the wrong trade.
    pub exposure_id: Arc<str>,
    pub variant_id: Arc<str>,
    pub chrom: Arc<str>,
    pub position: u32,
    /// The allele both effects refer to after harmonization.
    pub effect_allele: Arc<str>,
    pub other_allele: Arc<str>,
    /// True when harmonization flipped this variant's effect allele relative to
    /// the exposure dataset's original orientation.
    ///
    /// Recorded because a flip is the one harmonization step that changes the
    /// sign of an estimate, and because the LD matrix must have been flipped in
    /// step. A run where these flags disagree with the LD orientation produces
    /// plausible wrong answers, so the flags are written out to be checkable.
    pub allele_flipped: bool,
    pub beta_exposure: Option<f64>,
    pub se_exposure: Option<f64>,
    pub p_value_exposure: Option<f64>,
    pub beta_outcome: Option<f64>,
    pub se_outcome: Option<f64>,
    pub p_value_outcome: Option<f64>,
    pub eaf_exposure: Option<f64>,
    pub eaf_outcome: Option<f64>,
    /// Inverse-variance weight this instrument carried, when it was used.
    pub weight: Option<f64>,
    /// Instrument strength, `(beta_exposure / se_exposure)^2`.
    pub f_statistic: Option<f64>,
    /// Per-instrument Wald ratio, `beta_outcome / beta_exposure`.
    pub wald_ratio: Option<f64>,
    /// The pooled estimate recomputed without this instrument, for influence
    /// diagnostics.
    pub leave_one_out_beta: Option<f64>,
    /// False when the instrument was excluded; then `exclusion_reason` is set.
    pub selected: bool,
    /// The reason label, borrowed from the closed [`ExclusionReason`] vocabulary
    /// rather than copied into a `String`.
    ///
    /// [`ExclusionReason::label`] already returns `&'static str` from a set of
    /// eight, so an `Option<String>` would allocate once per excluded row to
    /// hold a copy of a string literal. This is the largest of the three tables —
    /// one row per candidate variant per surviving pair — so that allocation was
    /// the one place a per-row `malloc` was being paid for nothing.
    ///
    /// `exclusion_detail` stays owned: [`ExclusionReason::detail`] formats the
    /// numbers behind the verdict, so there is no static string to borrow.
    pub exclusion_reason: Option<&'static str>,
    pub exclusion_detail: Option<String>,
}

impl MrInstrumentRow {
    /// Record an exclusion, filling both reason columns from one value so a row
    /// cannot carry a reason label without its numbers.
    pub fn excluded(mut self, reason: &ExclusionReason) -> Self {
        self.selected = false;
        self.exclusion_reason = Some(reason.label());
        self.exclusion_detail = Some(reason.detail());
        self
    }

    /// True when the row is internally consistent: a selected instrument carries
    /// no exclusion reason, and an excluded one does.
    ///
    /// The pairing is easy to break when rows are assembled field by field, and a
    /// broken pairing makes the audit trail lie in the most confusing way — a row
    /// that claims to be both used and dropped.
    pub fn is_consistent(&self) -> bool {
        self.selected == self.exclusion_reason.is_none()
    }
}

fn build_columns() -> Vec<ColumnSpec<MrInstrumentRow>> {
    vec![
        col!(partition_columns::OUTCOME_ID, DataType::Utf8, false, |r| {
            str_col(r, |r| &r.outcome_id)
        }),
        col!(partition_columns::EXPOSURE_ID, DataType::Utf8, false, |r| {
            str_col(r, |r| &r.exposure_id)
        }),
        col!("variant_id", DataType::Utf8, false, |r| str_col(r, |r| {
            &r.variant_id
        })),
        col!(partition_columns::CHROM, DataType::Utf8, false, |r| {
            str_col(r, |r| &r.chrom)
        }),
        col!("position", DataType::UInt32, false, |r| u32_col(r, |r| r
            .position)),
        col!("effect_allele", DataType::Utf8, false, |r| str_col(
            r,
            |r| &r.effect_allele
        )),
        col!("other_allele", DataType::Utf8, false, |r| str_col(r, |r| {
            &r.other_allele
        })),
        col!("allele_flipped", DataType::Boolean, false, |r| bool_col(
            r,
            |r| r.allele_flipped
        )),
        col!("beta_exposure", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.beta_exposure
        )),
        col!("se_exposure", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.se_exposure
        )),
        col!("p_value_exposure", DataType::Float64, true, |r| {
            opt_f64_col(r, |r| r.p_value_exposure)
        }),
        col!("beta_outcome", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.beta_outcome
        )),
        col!("se_outcome", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.se_outcome
        )),
        col!("p_value_outcome", DataType::Float64, true, |r| {
            opt_f64_col(r, |r| r.p_value_outcome)
        }),
        col!("eaf_exposure", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.eaf_exposure
        )),
        col!("eaf_outcome", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.eaf_outcome
        )),
        col!("weight", DataType::Float64, true, |r| opt_f64_col(r, |r| r
            .weight)),
        col!("f_statistic", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.f_statistic
        )),
        col!("wald_ratio", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.wald_ratio
        )),
        col!("leave_one_out_beta", DataType::Float64, true, |r| {
            opt_f64_col(r, |r| r.leave_one_out_beta)
        }),
        col!("selected", DataType::Boolean, false, |r| bool_col(r, |r| r
            .selected)),
        col!("exclusion_reason", DataType::Utf8, true, |r| opt_str_col(
            r,
            |r| r.exclusion_reason
        )),
        col!("exclusion_detail", DataType::Utf8, true, |r| opt_str_col(
            r,
            |r| r.exclusion_detail.as_deref()
        )),
    ]
}

static COLUMNS: LazyLock<Vec<ColumnSpec<MrInstrumentRow>>> = LazyLock::new(build_columns);
static COLUMN_INDEX: LazyLock<std::collections::HashMap<&'static str, usize>> =
    LazyLock::new(|| column_index(&COLUMNS));

/// Canonical (logical) schema, including the Hive partition columns.
pub fn mr_instruments_results_schema() -> Schema {
    schema_from_columns(&COLUMNS)
}

pub fn mr_instruments_partitioned_schema() -> PartitionedSchema {
    PartitionedSchema::from_logical(Arc::new(mr_instruments_results_schema()), PARTITION_COLUMNS)
        .expect("MR instrument partition columns must all be Utf8 fields of the logical schema")
}

pub fn mr_instruments_physical_schema() -> Schema {
    (**mr_instruments_partitioned_schema().physical()).clone()
}

pub fn mr_instruments_to_record_batch(
    records: &[MrInstrumentRow],
    schema: Arc<Schema>,
) -> Result<RecordBatch, arrow::error::ArrowError> {
    batch_from_columns(records, schema, &COLUMNS, &COLUMN_INDEX, "MR instrument")
}

impl ArrowResultRecord for MrInstrumentRow {
    fn schema() -> Arc<Schema> {
        Arc::new(mr_instruments_physical_schema())
    }

    fn writer_props() -> WriterProperties {
        crate::results::causal_writer_props(&mr_instruments_physical_schema())
    }

    fn populate_record_batch(
        records: &[Self],
        schema: &Schema,
    ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
        mr_instruments_to_record_batch(records, Arc::new(schema.clone())).map_err(Into::into)
    }

    /// The Hive path value for `column`.
    ///
    /// Answers for `outcome_id` only. `exposure_id` is deliberately **not**
    /// answered even though the field exists: it is a file column now, and a
    /// record that volunteered a path value for a non-partition column would read
    /// as though the layout were still two levels.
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

    fn selected_row() -> MrInstrumentRow {
        MrInstrumentRow {
            outcome_id: Arc::from("cad"),
            exposure_id: Arc::from("ldl"),
            variant_id: Arc::from("1:1000:A:G"),
            chrom: Arc::from("1"),
            position: 1000,
            effect_allele: Arc::from("G"),
            other_allele: Arc::from("A"),
            allele_flipped: false,
            beta_exposure: Some(0.2),
            se_exposure: Some(0.02),
            p_value_exposure: Some(1e-20),
            beta_outcome: Some(0.1),
            se_outcome: Some(0.01),
            p_value_outcome: Some(1e-10),
            eaf_exposure: Some(0.3),
            eaf_outcome: Some(0.31),
            weight: Some(10_000.0),
            f_statistic: Some(100.0),
            wald_ratio: Some(0.5),
            leave_one_out_beta: Some(0.49),
            selected: true,
            exclusion_reason: None,
            exclusion_detail: None,
        }
    }

    #[test]
    fn mr_instrument_batch_matches_its_declared_schema() {
        empiroar_results::verify_schema_alignment(&[selected_row()])
            .expect("declared schema must match the materialized batch");
    }

    /// Only the outcome is stripped into the path. The exposure has to survive
    /// into the file body, because dropping it from the partition key without
    /// keeping the column would lose which pair a row belongs to entirely.
    #[test]
    fn only_the_outcome_is_stripped_from_the_file_schema() {
        let physical = mr_instruments_physical_schema();
        assert!(physical
            .field_with_name(partition_columns::OUTCOME_ID)
            .is_err());
        assert!(
            physical
                .field_with_name(partition_columns::EXPOSURE_ID)
                .is_ok(),
            "the exposure is a file column now, and a row that lost it could not \
             be attributed to a pair"
        );
        // chrom stays a file column here: this table is not partitioned by it.
        assert!(physical.field_with_name(partition_columns::CHROM).is_ok());
    }

    #[test]
    fn the_logical_schema_keeps_both_trait_columns() {
        let schema = mr_instruments_results_schema();
        assert!(schema
            .field_with_name(partition_columns::OUTCOME_ID)
            .is_ok());
        assert!(schema
            .field_with_name(partition_columns::EXPOSURE_ID)
            .is_ok());
    }

    /// One level, and the exposure is not volunteered as a path value — see
    /// [`PARTITION_COLUMNS`].
    #[test]
    fn the_only_partition_value_is_the_outcome() {
        let row = selected_row();
        assert_eq!(PARTITION_COLUMNS, &[partition_columns::OUTCOME_ID]);
        assert_eq!(
            row.partition_value(partition_columns::OUTCOME_ID),
            Some("cad")
        );
        assert_eq!(row.partition_value(partition_columns::EXPOSURE_ID), None);
        assert_eq!(row.partition_value(partition_columns::CHROM), None);
    }

    /// The property the layout change exists for, as an executable statement:
    /// every exposure against one outcome resolves to **one** partition, so the
    /// directory count is O(K) rather than O(K²).
    ///
    /// Written over the partitioned schema's own path builder rather than over
    /// `partition_value` alone, so it fails if either the column list or the
    /// record's answers regain a second level.
    #[test]
    fn every_exposure_against_one_outcome_lands_in_one_partition() {
        let partitioned = mr_instruments_partitioned_schema();
        let mut paths: Vec<String> = Vec::new();
        for exposure in ["ldl", "bmi", "sbp", "hdl"] {
            let mut row = selected_row();
            row.exposure_id = Arc::from(exposure);
            let values: Vec<(&str, Option<&str>)> = PARTITION_COLUMNS
                .iter()
                .map(|&column| {
                    (
                        column,
                        Some(
                            row.partition_value(column)
                                .expect("every partition column must resolve"),
                        ),
                    )
                })
                .collect();
            paths.push(
                partitioned
                    .partition_path(&values)
                    .expect("legal partition values"),
            );
        }

        paths.sort_unstable();
        paths.dedup();
        assert_eq!(
            paths,
            vec!["outcome_id=cad".to_string()],
            "four exposures must share one directory; a per-pair layout is the \
             O(K²) Hive-directory failure this table was changed to avoid"
        );
    }

    /// Excluding a row must set the flag and both reason columns together, so a
    /// row cannot claim to be used and dropped at once.
    #[test]
    fn excluding_a_row_sets_the_flag_and_both_reason_columns() {
        let row = selected_row().excluded(&ExclusionReason::LdPruned {
            retained: Arc::from("1:900:C:T"),
            r2: 0.87,
        });

        assert!(!row.selected);
        assert_eq!(row.exclusion_reason, Some("ld_pruned"));
        let detail = row.exclusion_detail.expect("detail");
        assert!(detail.contains("0.87"), "{detail}");
        assert!(detail.contains("1:900:C:T"), "{detail}");
    }

    #[test]
    fn a_selected_row_and_an_excluded_row_are_both_consistent() {
        assert!(selected_row().is_consistent());
        assert!(selected_row()
            .excluded(&ExclusionReason::MissingInOutcome)
            .is_consistent());
    }

    /// The pairing is easy to break when rows are built field by field, so it is
    /// checkable rather than merely documented.
    #[test]
    fn a_row_claiming_to_be_both_used_and_dropped_is_inconsistent() {
        let mut contradictory = selected_row();
        contradictory.exclusion_reason = Some("ld_pruned");
        assert!(!contradictory.is_consistent());

        let mut silent_drop = selected_row();
        silent_drop.selected = false;
        assert!(
            !silent_drop.is_consistent(),
            "an excluded row with no reason is the case that makes an audit trail useless"
        );
    }

    /// An excluded row still has to satisfy the schema: it is written out, which
    /// is the entire point of the table.
    #[test]
    fn an_excluded_row_satisfies_the_schema() {
        let row = selected_row().excluded(&ExclusionReason::WeakInstrument {
            f_statistic: 3.1,
            threshold: 10.0,
        });
        empiroar_results::verify_schema_alignment(&[row]).expect("excluded rows are written too");
    }

    #[test]
    fn the_physical_batch_omits_only_the_partition_column() {
        let logical = mr_instruments_to_record_batch(
            &[selected_row()],
            Arc::new(mr_instruments_results_schema()),
        )
        .expect("logical batch");
        let physical = mr_instruments_to_record_batch(
            &[selected_row()],
            Arc::new(mr_instruments_physical_schema()),
        )
        .expect("physical batch");

        assert_eq!(physical.num_columns(), logical.num_columns() - 1);
    }

    #[test]
    fn column_names_are_unique() {
        let schema = mr_instruments_results_schema();
        let mut names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        let total = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), total, "duplicate column");
    }
}
