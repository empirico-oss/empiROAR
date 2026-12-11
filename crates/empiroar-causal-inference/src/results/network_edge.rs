//! The causal-network table: one row per ordered trait pair.
//!
//! # Direct effects, and why every pair gets a row
//!
//! The estimate here is the **direct** effect — the edge weight after effects
//! propagating through other traits are removed — which is a different quantity
//! from the pairwise MR estimate that fed the recovery. Both are reported, in
//! adjacent columns, because the difference between them is the interesting part:
//! a large total effect with a near-zero direct effect means the relationship runs
//! through another trait in the network.
//!
//! Every ordered pair appears, including pairs whose edge was not significant.
//! Omitting them would make "tested and found absent" indistinguishable from
//! "not tested", which for a network is the difference between a claim about the
//! absence of an edge and no claim at all.
//!
//! Naming follows the other causal tables — `exposure_id` is the cause and
//! `outcome_id` the effect — so one set of partition columns covers all three.

use std::error::Error;
use std::sync::{Arc, LazyLock};

use arrow::datatypes::{DataType, Schema};
use arrow::record_batch::RecordBatch;
use empiroar_parquet::PartitionedSchema;
use empiroar_results::ArrowResultRecord;
use empiroar_storage::partition_columns;
use parquet::file::properties::WriterProperties;

use crate::results::{
    batch_from_columns, bool_col, col, column_index, f64_col, opt_f64_col, opt_str_col,
    schema_from_columns, str_col, u32_col, ColumnSpec,
};

/// Hive partition columns, in path order. Partitioned on the effect trait, as the
/// estimate table is.
pub const PARTITION_COLUMNS: &[&str] = &[partition_columns::OUTCOME_ID];

/// One recovered edge of a causal network.
#[derive(Debug, Clone, PartialEq)]
pub struct CausalNetworkRow {
    /// The effect trait. Partition column.
    pub outcome_id: Arc<str>,
    /// The cause trait.
    pub exposure_id: Arc<str>,
    pub method_id: Arc<str>,
    pub analysis_type: Arc<str>,
    /// Traits in the network this edge was recovered within. An edge is only
    /// meaningful relative to the set of traits adjusted for, so the size of that
    /// set belongs on the row.
    pub n_traits: u32,
    /// Direct effect: the edge weight.
    pub direct_beta: Option<f64>,
    pub direct_se: Option<f64>,
    pub direct_p_value: Option<f64>,
    /// The pairwise total effect this edge was recovered from, carried alongside
    /// so the two can be compared without a second query.
    pub total_beta: Option<f64>,
    pub total_se: Option<f64>,
    /// Family-wise threshold applied across the edges tested.
    pub significance_threshold: f64,
    /// True when `direct_p_value` is at or below the threshold.
    pub significant: bool,
    /// Spectral radius of the recovered network. A run-level property repeated on
    /// each row, because a row read in isolation is not interpretable without it:
    /// at or above 1 the network has no stable equilibrium.
    pub spectral_radius: f64,
    pub bootstrap_replicates: u32,
    pub error_kind: Option<String>,
    pub error_details: Option<String>,
}

impl CausalNetworkRow {
    /// True when the recovered network had a stable equilibrium, which is the
    /// precondition for reading any of its edges causally.
    pub fn is_contractive(&self) -> bool {
        self.spectral_radius < 1.0
    }
}

fn build_columns() -> Vec<ColumnSpec<CausalNetworkRow>> {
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
        col!("n_traits", DataType::UInt32, false, |r| u32_col(r, |r| r
            .n_traits)),
        col!("direct_beta", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.direct_beta
        )),
        col!("direct_se", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.direct_se
        )),
        col!("direct_p_value", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.direct_p_value
        )),
        col!("total_beta", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.total_beta
        )),
        col!("total_se", DataType::Float64, true, |r| opt_f64_col(
            r,
            |r| r.total_se
        )),
        col!("significance_threshold", DataType::Float64, false, |r| {
            f64_col(r, |r| r.significance_threshold)
        }),
        col!("significant", DataType::Boolean, false, |r| bool_col(
            r,
            |r| r.significant
        )),
        col!("spectral_radius", DataType::Float64, false, |r| f64_col(
            r,
            |r| r.spectral_radius
        )),
        col!("bootstrap_replicates", DataType::UInt32, false, |r| {
            u32_col(r, |r| r.bootstrap_replicates)
        }),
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

static COLUMNS: LazyLock<Vec<ColumnSpec<CausalNetworkRow>>> = LazyLock::new(build_columns);
static COLUMN_INDEX: LazyLock<std::collections::HashMap<&'static str, usize>> =
    LazyLock::new(|| column_index(&COLUMNS));

/// Canonical (logical) schema, including the Hive partition column.
pub fn causal_network_results_schema() -> Schema {
    schema_from_columns(&COLUMNS)
}

pub fn causal_network_partitioned_schema() -> PartitionedSchema {
    PartitionedSchema::from_logical(Arc::new(causal_network_results_schema()), PARTITION_COLUMNS)
        .expect("causal network partition columns must all be Utf8 fields of the logical schema")
}

pub fn causal_network_physical_schema() -> Schema {
    (**causal_network_partitioned_schema().physical()).clone()
}

pub fn causal_network_to_record_batch(
    records: &[CausalNetworkRow],
    schema: Arc<Schema>,
) -> Result<RecordBatch, arrow::error::ArrowError> {
    batch_from_columns(records, schema, &COLUMNS, &COLUMN_INDEX, "causal network")
}

impl ArrowResultRecord for CausalNetworkRow {
    fn schema() -> Arc<Schema> {
        Arc::new(causal_network_physical_schema())
    }

    fn writer_props() -> WriterProperties {
        crate::results::causal_writer_props(&causal_network_physical_schema())
    }

    fn populate_record_batch(
        records: &[Self],
        schema: &Schema,
    ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
        causal_network_to_record_batch(records, Arc::new(schema.clone())).map_err(Into::into)
    }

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

    fn row() -> CausalNetworkRow {
        CausalNetworkRow {
            outcome_id: Arc::from("cad"),
            exposure_id: Arc::from("ldl"),
            method_id: Arc::from("mr2g"),
            analysis_type: Arc::from("causal_network_mr2g"),
            n_traits: 15,
            direct_beta: Some(0.34),
            direct_se: Some(0.08),
            direct_p_value: Some(2e-5),
            total_beta: Some(0.41),
            total_se: Some(0.07),
            significance_threshold: 0.05 / 210.0,
            significant: true,
            spectral_radius: 0.62,
            bootstrap_replicates: 1_000,
            error_kind: None,
            error_details: None,
        }
    }

    #[test]
    fn causal_network_batch_matches_its_declared_schema() {
        empiroar_results::verify_schema_alignment(&[row()])
            .expect("declared schema must match the materialized batch");
    }

    #[test]
    fn the_outcome_is_the_only_path_column() {
        let physical = causal_network_physical_schema();
        assert!(physical
            .field_with_name(partition_columns::OUTCOME_ID)
            .is_err());
        assert!(physical
            .field_with_name(partition_columns::EXPOSURE_ID)
            .is_ok());
    }

    #[test]
    fn the_logical_schema_keeps_its_partition_column() {
        assert!(causal_network_results_schema()
            .field_with_name(partition_columns::OUTCOME_ID)
            .is_ok());
    }

    #[test]
    fn the_partition_value_is_the_effect_trait() {
        assert_eq!(
            row().partition_value(partition_columns::OUTCOME_ID),
            Some("cad")
        );
    }

    /// Both the direct and the total effect are on the row: the difference between
    /// them is what says whether a relationship runs through another trait.
    #[test]
    fn a_row_carries_both_the_direct_and_the_total_effect() {
        let row = row();
        assert_eq!(row.direct_beta, Some(0.34));
        assert_eq!(row.total_beta, Some(0.41));
    }

    #[test]
    fn contractivity_is_readable_from_a_single_row() {
        assert!(row().is_contractive());

        let unstable = CausalNetworkRow {
            spectral_radius: 1.2,
            ..row()
        };
        assert!(!unstable.is_contractive());
    }

    /// A non-significant edge is still written, so "tested and absent" is
    /// distinguishable from "not tested".
    #[test]
    fn a_non_significant_edge_is_still_a_row() {
        let absent = CausalNetworkRow {
            direct_beta: Some(0.01),
            direct_se: Some(0.09),
            direct_p_value: Some(0.91),
            significant: false,
            ..row()
        };
        assert!(!absent.significant);
        empiroar_results::verify_schema_alignment(&[absent])
            .expect("non-significant edges are written too");
    }

    #[test]
    fn the_physical_batch_omits_only_the_partition_column() {
        let logical =
            causal_network_to_record_batch(&[row()], Arc::new(causal_network_results_schema()))
                .expect("logical batch");
        let physical =
            causal_network_to_record_batch(&[row()], Arc::new(causal_network_physical_schema()))
                .expect("physical batch");
        assert_eq!(physical.num_columns(), logical.num_columns() - 1);
    }

    #[test]
    fn column_names_are_unique() {
        let schema = causal_network_results_schema();
        let mut names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        let total = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), total, "duplicate column");
    }
}
