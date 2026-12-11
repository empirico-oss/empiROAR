//! Unit tests for `run_errors::RowToRecorderAggregator`.
//!
//! The aggregator is a pure per-batch accumulator that fans pre-aggregated
//! events into an `ErrorRecorder`. These tests pin its two invariants: work
//! units are deduplicated (build closure runs once per unique work unit), and
//! `flush_into` emits exactly one `mark_emitted_batch` plus one `record_batch`
//! per distinct kind. Failures are observed against a real `ErrorLedger` so the
//! forwarded events are checked through the drained summary, not just internal
//! state.

use std::cell::Cell;
use std::sync::Arc;

use empiroar_runtime::run_errors::{
    Disposition, ErrorKind, ErrorLedger, RowToRecorderAggregator, WorkUnitId,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RowKind {
    DroppedRow,
    BlockUnreadable,
}

impl ErrorKind for RowKind {
    fn disposition(self) -> Disposition {
        match self {
            RowKind::DroppedRow => Disposition::Exception,
            RowKind::BlockUnreadable => Disposition::Failure,
        }
    }

    fn serde_name(self) -> &'static str {
        match self {
            RowKind::DroppedRow => "dropped_row",
            RowKind::BlockUnreadable => "block_unreadable",
        }
    }

    fn stable_prefix(self) -> &'static str {
        match self {
            RowKind::DroppedRow => "Row dropped",
            RowKind::BlockUnreadable => "Block unreadable",
        }
    }
}

/// The work-unit value object the recorder consumes. Built from the id triple.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
struct Scope {
    sample_set: String,
    phenotype: String,
    chromosome: String,
}

type Payload = ();
type Agg = RowToRecorderAggregator<Scope, RowKind, Payload>;
type Ledger = ErrorLedger<Scope, RowKind, Payload>;

fn id(a: &str, b: &str, c: &str) -> WorkUnitId {
    (
        Arc::<str>::from(a),
        Arc::<str>::from(b),
        Arc::<str>::from(c),
    )
}

fn scope_from_id(wid: &WorkUnitId) -> Scope {
    Scope {
        sample_set: wid.0.to_string(),
        phenotype: wid.1.to_string(),
        chromosome: wid.2.to_string(),
    }
}

#[test]
fn new_and_default_start_empty() {
    let a: Agg = RowToRecorderAggregator::new();
    let b: Agg = RowToRecorderAggregator::default();
    assert_eq!(a.unique_work_unit_count(), 0);
    assert_eq!(b.unique_work_unit_count(), 0);
}

#[test]
fn observe_work_unit_is_idempotent_and_builds_once() {
    let mut agg: Agg = RowToRecorderAggregator::new();
    let build_calls = Cell::new(0u32);
    let mut build = |wid: &WorkUnitId| {
        build_calls.set(build_calls.get() + 1);
        scope_from_id(wid)
    };

    agg.observe_work_unit(id("s", "p", "1"), &mut build);
    agg.observe_work_unit(id("s", "p", "1"), &mut build); // duplicate

    assert_eq!(agg.unique_work_unit_count(), 1);
    assert_eq!(
        build_calls.get(),
        1,
        "build closure must run once per unique work unit, not once per observation"
    );
}

#[test]
fn observe_work_unit_counts_distinct_ids() {
    let mut agg: Agg = RowToRecorderAggregator::new();
    agg.observe_work_unit(id("s", "p", "1"), scope_from_id);
    agg.observe_work_unit(id("s", "p", "2"), scope_from_id);
    agg.observe_work_unit(id("s", "p2", "1"), scope_from_id);
    assert_eq!(agg.unique_work_unit_count(), 3);
}

#[test]
fn observe_failure_alone_does_not_register_work_unit() {
    let mut agg: Agg = RowToRecorderAggregator::new();
    agg.observe_failure(id("s", "p", "1"), RowKind::DroppedRow, Some("d".into()));
    assert_eq!(
        agg.unique_work_unit_count(),
        0,
        "observe_failure must not populate the emitted-work-unit set"
    );
}

#[test]
fn flush_empty_marks_nothing_and_records_nothing() {
    let agg: Agg = RowToRecorderAggregator::new();
    let ledger: Ledger = ErrorLedger::new(None);
    agg.flush_into(&ledger, scope_from_id);

    let summary = ledger.drain_into_summary();
    assert!(summary.exceptions.is_empty());
    assert!(summary.failures.is_empty());
    assert!(summary.diagnostics.is_empty());
    assert_eq!(summary.totals.work_units_planned, 0);
}

#[test]
fn flush_marks_observed_work_units_as_emitted() {
    let mut agg: Agg = RowToRecorderAggregator::new();
    agg.observe_work_unit(id("s", "p", "1"), scope_from_id);
    agg.observe_work_unit(id("s", "p", "2"), scope_from_id);

    let ledger: Ledger = ErrorLedger::new(None);
    agg.flush_into(&ledger, scope_from_id);

    // mark_emitted_batch auto-registers unplanned work units, so both are
    // planned and both count as having results.
    assert_eq!(ledger.work_units_planned(), 2);
    assert_eq!(ledger.work_units_with_results(), 2);
}

#[test]
fn flush_forwards_failures_without_observe_as_records_only() {
    let mut agg: Agg = RowToRecorderAggregator::new();
    agg.observe_failure(id("s", "p", "1"), RowKind::DroppedRow, Some("d".into()));

    let ledger: Ledger = ErrorLedger::new(None);
    agg.flush_into(&ledger, scope_from_id);

    let summary = ledger.drain_into_summary();
    assert_eq!(summary.exceptions.len(), 1);
    assert_eq!(summary.exceptions[0].n_rows, 1);
    assert_eq!(summary.exceptions[0].example_detail.as_deref(), Some("d"));
    assert_eq!(
        summary.totals.work_units_with_results, 0,
        "a failure-only work unit was never emitted"
    );
}

#[test]
fn observe_failure_accumulates_count_and_keeps_first_detail() {
    let mut agg: Agg = RowToRecorderAggregator::new();
    agg.observe_failure(id("s", "p", "1"), RowKind::DroppedRow, Some("first".into()));
    agg.observe_failure(
        id("s", "p", "1"),
        RowKind::DroppedRow,
        Some("second".into()),
    );

    let ledger: Ledger = ErrorLedger::new(None);
    agg.flush_into(&ledger, scope_from_id);

    let summary = ledger.drain_into_summary();
    assert_eq!(summary.exceptions.len(), 1);
    assert_eq!(summary.exceptions[0].n_rows, 2);
    assert_eq!(
        summary.exceptions[0].example_detail.as_deref(),
        Some("first"),
        "detail is captured once at first observation"
    );
}

#[test]
fn observe_failure_captures_none_when_first_detail_is_none() {
    // Unlike the ledger's OnceLock (first non-None wins), the aggregator's
    // tuple is set at insert time — a leading None is kept even if a later
    // call supplies a detail.
    let mut agg: Agg = RowToRecorderAggregator::new();
    agg.observe_failure(id("s", "p", "1"), RowKind::DroppedRow, None);
    agg.observe_failure(id("s", "p", "1"), RowKind::DroppedRow, Some("late".into()));

    let ledger: Ledger = ErrorLedger::new(None);
    agg.flush_into(&ledger, scope_from_id);

    let summary = ledger.drain_into_summary();
    assert_eq!(summary.exceptions.len(), 1);
    assert_eq!(summary.exceptions[0].n_rows, 2);
    assert_eq!(summary.exceptions[0].example_detail, None);
}

#[test]
fn flush_emits_one_record_batch_per_kind_with_exact_counts() {
    // DroppedRow (Exception): wu1 x3, wu2 x1. BlockUnreadable (Failure): wu1 x1.
    let mut agg: Agg = RowToRecorderAggregator::new();
    for _ in 0..3 {
        agg.observe_failure(id("s", "p", "1"), RowKind::DroppedRow, Some("d1".into()));
    }
    agg.observe_failure(id("s", "p", "2"), RowKind::DroppedRow, Some("d2".into()));
    agg.observe_failure(
        id("s", "p", "1"),
        RowKind::BlockUnreadable,
        Some("blk".into()),
    );

    let build_calls = Cell::new(0u32);
    let mut build = |wid: &WorkUnitId| {
        build_calls.set(build_calls.get() + 1);
        scope_from_id(wid)
    };

    let ledger: Ledger = ErrorLedger::new(None);
    agg.flush_into(&ledger, &mut build);

    // build closure runs once per (kind, work_unit) pair: DroppedRow:wu1,
    // DroppedRow:wu2, BlockUnreadable:wu1 = 3.
    assert_eq!(build_calls.get(), 3);

    let summary = ledger.drain_into_summary();

    // Exceptions: two work units, row counts summed per work unit.
    assert_eq!(summary.exceptions.len(), 2);
    assert_eq!(summary.totals.n_rows_with_exceptions, 4);
    assert_eq!(
        summary.totals.exceptions_per_kind.get("dropped_row"),
        Some(&4)
    );
    let wu1_exc = summary
        .exceptions
        .iter()
        .find(|r| r.work_unit.phenotype == "p" && r.work_unit.chromosome == "1")
        .unwrap();
    assert_eq!(wu1_exc.n_rows, 3);
    let wu2_exc = summary
        .exceptions
        .iter()
        .find(|r| r.work_unit.chromosome == "2")
        .unwrap();
    assert_eq!(wu2_exc.n_rows, 1);

    // Failures: one BlockUnreadable record (per-kind count = record count).
    assert_eq!(summary.failures.len(), 1);
    assert_eq!(
        summary.totals.failures_per_kind.get("block_unreadable"),
        Some(&1)
    );
}
