//! Shared run-error taxonomy used by every operation that aggregates
//! per-run errors into metadata (GWAS, WGR, pheno-assoc, pairwise MR, and
//! IVW meta-analysis). `variant-qc` writes its own sidecar through
//! `RunSession` and does not record this ledger.
//!
//! # Vocabulary
//!
//! - **error**: umbrella term for the topic.
//! - **work unit**: the smallest planned unit one operation schedules
//!   and at which a record is meaningful. GWAS triplets, WGR phenotype
//!   pairs, etc. See [`WorkUnit`].
//! - **exception**: a result row WAS emitted, with caveat carried in the
//!   row's `error_kind` column.
//! - **failure**: no result row was emitted; the metadata record is the
//!   only signal.
//! - **diagnostic**: informational work-unit-level record. Rows may
//!   exist but the record is not on them (e.g. cohort-trimming,
//!   partial-convergence).
//!
//! [`Disposition`] is a `const fn` property of every [`ErrorKind`]
//! variant. It determines which top-level array the record drains into.
//!
//! # Naming conventions
//!
//! - Use `error_*` names for umbrella/container APIs and fields
//!   (`error_summary`, `ErrorSummary`, `ErrorLedger`, `ErrorRecorder`).
//! - Use `exception` / `failure` / `diagnostic` only for disposition
//!   semantics (record arrays, counter buckets, and kind-level behavior).
//!
//! # Wire shape
//!
//! Every operation's `metadata.json` gains an `error_summary` block that
//! follows the same three-array shape:
//!
//! ```json
//! {
//!   "totals": { ... },
//!   "exceptions": [...],
//!   "failures":   [...],
//!   "diagnostics": [...]
//! }
//! ```
//!
//! Counter naming convention (used in [`ErrorTotals`]):
//! - `n_rows_with_exceptions`: row-count aggregate over Exception kinds.
//! - `work_units_planned` / `work_units_with_results` /
//!   `work_units_with_exceptions` / `work_units_with_failures` /
//!   `work_units_with_diagnostics`: work-unit-count aggregates derived
//!   from records.
//! - `exceptions_per_kind`: per-kind row counts (Exception only — the
//!   `exceptions_` prefix already implies the row-count unit).
//! - `failures_per_kind` / `diagnostics_per_kind`: per-kind work-unit
//!   counts (one per record).
//!
//! # Two consumer patterns
//!
//! 1. **Concurrent recording** -> use [`ErrorLedger`] behind
//!    [`ErrorRecorder`]. Many writers can record into one ledger from
//!    parallel threads; the runner drains it once at metadata time.
//! 2. **Post-hoc construction** -> use [`SummaryBuilder`]. Single-threaded
//!    sites that already collect failures into a Vec build the
//!    [`ErrorSummary`] directly without going through the concurrent
//!    ledger.
//!
//! Both produce the same `ErrorSummary<W, K, P>` shape.

mod builder;
mod kind;
mod ledger;
mod payload;
mod record;
mod row_adapter;
mod summary;
mod work_unit;

pub use builder::SummaryBuilder;
pub use kind::{Disposition, ErrorKind};
pub use ledger::{ErrorLedger, ErrorRecorder, NoOpRecorder};
pub use payload::Payload;
pub use record::ErrorRecord;
pub use row_adapter::{RowToRecorderAggregator, WorkUnitId};
pub use summary::{ErrorSummary, ErrorTotals};
pub use work_unit::WorkUnit;
