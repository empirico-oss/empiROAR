//! IVW meta-analysis for empiroar GWAS runs, in two modes over one core.
//!
//! Both entry points share the same pivot, aggregators, output schema, and
//! run-metadata contract; only the row source differs:
//!
//! - **Inline streaming.** As an active multi-cohort `empiroar gwas`
//!   invocation's streaming runner emits per-block, per-cohort
//!   [`crate::gwas::AssociationResult`]s, an
//!   [`inline_observer::MetaBlockObserver`] consumes them, pivots to
//!   `(phenotype, variant)` contribution sets, runs the configured
//!   aggregator, and writes pooled records to a separate output directory.
//! - **Offline replay** (`empiroar meta`). A
//!   [`parquet_source::ParquetGwasResultsSource`] reads an existing
//!   partitioned GWAS Parquet tree and drives the same sink via
//!   [`replay_driver::MetaReplayDriver`]. Inline and replay are verified to
//!   produce identical results.
//!
//! # Pipeline (inline)
//!
//! ```text
//!   StreamingGwasRunner
//!         |
//!         |  on_results(&[AssociationResult])  per cohort within a block
//!         v
//!   MetaBlockObserver --(mpsc)--> meta worker thread
//!         |                         |
//!         |                         |   pivot, aggregate
//!         v                         v
//!   GWAS Parquet output       Meta Parquet output (separate dir)
//! ```
//!
//! # Assumptions
//!
//! - **Literal `genetic_entity_id` join.** Cohorts must share identical
//!   `chr:pos:ref:alt` encoding so identical `genetic_entity_id` strings represent
//!   the same physical variant. Within a single empiroar GWAS invocation this
//!   holds by construction; the replay path assumes it of the input tree.
//!   Cross-cohort allele harmonization is not handled by this module.
//! - **All cohorts use the same alt allele encoding.** Effect-size sign is
//!   meaningful only when every cohort tests the same A1 allele.
//!
//! # Out of scope
//!
//! - Additional random-effects estimators beyond DL (Paule-Mandel, REML).
//! - tau-squared output columns and random-effects heterogeneity diagnostics.
//! - METAL-style weighted-Z fallback.
//! - External summary-statistic formats (PLINK assoc, REGENIE HTPv4, generic TSV).
//! - Allele harmonization (ref/alt swap detection, strand flips, AT/CG ambiguity).

// Submodules are crate-private implementation detail. The externally-consumed
// surface is re-exported below as a curated facade so consumers depend on a
// small, stable slice rather than the internal module layout.
pub(crate) mod aggregator;
pub(crate) mod clock;
pub(crate) mod cohort_resolver;
pub(crate) mod contribution;
pub(crate) mod debug_timing;
pub(crate) mod inline_observer;
pub(crate) mod input_row;
pub(crate) mod metadata;
pub(crate) mod parameter_report;
pub(crate) mod parquet_source;
pub(crate) mod regression_allowlist;
pub(crate) mod replay_driver;
pub(crate) mod replay_schedule;
pub(crate) mod replay_window;
pub(crate) mod result_record;
pub(crate) mod sink;
pub(crate) mod sink_builder;

// In-crate test modules, so they can construct `MetaContribution` and the
// concrete aggregators without exposing them.
// In-process aggregator throughput (ignored; run by hand in release).
#[cfg(test)]
mod aggregate_throughput_tests;
// PLINK 1.9 numerical oracle for the aggregators, and the forward-error
// bounds it shares with the 50-digit reference gates.
#[cfg(test)]
mod plink_oracle_binary_tests;
#[cfg(test)]
mod plink_oracle_support;
#[cfg(test)]
mod plink_oracle_tests;
#[cfg(test)]
mod precision_bounds;
// Golden of `gwas_physical_schema()` for the end-to-end meta oracle.
#[cfg(test)]
mod replay_schema_golden_tests;

// Curated public facade. Only the items an external consumer (the `empiroar`
// facade CLI, its tests, and the pyo3 schema bridge) actually names are
// re-exported. `MetaSink` is re-exported as an opaque handle: callers thread it
// from the builder into the driver/observer without naming its internals, whose
// methods are `pub(crate)`.
pub use aggregator::{
    all_meta_method_descriptors, lookup_meta_method_descriptor, MetaMethodDescriptor,
    IVW_FE_METHOD_DESCRIPTOR, IVW_RE_DL_METHOD_DESCRIPTOR,
};
pub use cohort_resolver::CohortResolver;
// `MetaWorkerDurations` is not named externally but appears in the public
// `MetaRunOutcome.durations` field, so it must stay reachable (E0446).
pub use contribution::CohortAdmission;
pub use inline_observer::{MetaBlockObserver, MetaWorkerDurations};
pub use metadata::{
    CohortFirthSeSource, FirthSeProvenance, FirthSeRunPolicy, MetaAnalysisMetadata, MetaRunContext,
    PhenotypeCohorts,
};
pub use parameter_report::{
    parameter_report as meta_parameter_report, MetaInvocation, MetaReportConfig,
    DOCUMENTED_NON_CLAP as META_DOCUMENTED_NON_CLAP, REPORT_ALLOWLIST as META_REPORT_ALLOWLIST,
};
pub use parquet_source::{DriveStats, ListedReplaySource, ParquetGwasResultsSource};
pub use regression_allowlist::RegressionAllowlist;
pub use replay_driver::MetaReplayDriver;
pub use replay_schedule::{replay_compaction_workers, replay_writer_pool, ReplaySchedule};
pub use result_record::{
    default_meta_writer_props, meta_physical_schema, meta_results_schema, HeterogeneityStatus,
    MetaResult, META_METHOD_IVW_FE, META_METHOD_IVW_RE_DL,
};
// `MetaCounters` / `MetaRunOutcome` are surfaced through re-exported public
// signatures (`MetaBlockObserver::outcome`, `MetaReplayDriver::run`, the
// `finalize`/collision seam); `MetaSink` is the opaque handle threaded from the
// builder into the driver/observer.
pub use sink::{MetaCounters, MetaRunOutcome, MetaSink, REPLAY_SOFT_FAIL_PREFIX};
pub use sink_builder::{existing_planned_meta_partition_pairs, MetaSinkBuilder};
