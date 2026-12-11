//! Rewrite an empiroar GWAS or meta parquet tree into encodings old Spark can read.
//!
//! The input root's first Hive level decides the tree: `sample_set_id=` is a
//! single-variant GWAS tree, `phenotype_id=` is a meta-analysis tree. A
//! prototype behind [`empiroar_experimental`]. Result layout, flag names, and
//! the `analysis_type` written into the sidecar may change with no deprecation
//! cycle. The crate depends on `empiroar-gwas` only for the logical schemas and
//! the writer properties used to build synthetic inputs; it does not call the
//! GWAS or meta runner.

mod derived;
mod encoding;
mod error;
mod funnel;
mod kind;
mod layout;
mod plan;
mod predicate;
mod read;
mod run;
mod write;

pub use encoding::spark_safe_writer_props;
pub use error::FilterError;
pub use funnel::PartitionFunnel;
pub use kind::ResultKind;
pub use layout::OutputLayout;
pub use plan::{FilterPlan, DEFAULT_HIT_THRESHOLDS, DEFAULT_MAC_MIN, DEFAULT_MCC_MIN};
pub use run::{
    preview_parameter_report, run_filter, run_filter_with_part_cap, FilterReportInputs,
    GwasFilterSummary, GWAS_FILTER_RUN,
};
pub use write::SparkSafeSink;

/// Rows per rolling part file. A cap, not a target: a larger batch is sliced.
///
/// Production runs use this value. A test that must observe a roll passes a
/// smaller cap to [`run_filter_with_part_cap`]; it does not change this.
pub const PART_ROW_CAP: u64 = 1_000_000;
