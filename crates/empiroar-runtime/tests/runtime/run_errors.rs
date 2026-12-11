//! Unit tests for `crate::run_errors`.
//!
//! Cover the disposition-routing contract, summary derivation, ledger
//! drain semantics, and JSON wire shape.

use std::sync::Arc;

use empiroar_runtime::run_errors::{
    Disposition, ErrorKind, ErrorLedger, ErrorRecorder, ErrorSummary, NoOpRecorder, SummaryBuilder,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
struct DummyScope {
    op: String,
    chunk: String,
}

impl DummyScope {
    fn new(op: &str, chunk: &str) -> Self {
        Self {
            op: op.to_string(),
            chunk: chunk.to_string(),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum DummyKind {
    DroppedRow,
    BlockUnreadable,
    HighMissingnessFlagged,
    NoResultsEmitted,
}

impl ErrorKind for DummyKind {
    fn disposition(self) -> Disposition {
        match self {
            DummyKind::DroppedRow => Disposition::Exception,
            DummyKind::BlockUnreadable => Disposition::Failure,
            DummyKind::HighMissingnessFlagged => Disposition::Diagnostic,
            DummyKind::NoResultsEmitted => Disposition::Failure,
        }
    }

    fn serde_name(self) -> &'static str {
        match self {
            DummyKind::DroppedRow => "dropped_row",
            DummyKind::BlockUnreadable => "block_unreadable",
            DummyKind::HighMissingnessFlagged => "high_missingness_flagged",
            DummyKind::NoResultsEmitted => "no_results_emitted",
        }
    }

    fn stable_prefix(self) -> &'static str {
        match self {
            DummyKind::DroppedRow => "Row dropped",
            DummyKind::BlockUnreadable => "Block unreadable",
            DummyKind::HighMissingnessFlagged => "High missingness flagged",
            DummyKind::NoResultsEmitted => "No results emitted",
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "payload_kind", rename_all = "snake_case")]
enum DummyPayload {
    #[default]
    Flat,
    Missingness {
        rate: u32,
    },
}

type Sum = ErrorSummary<DummyScope, DummyKind, DummyPayload>;
type Ledger = ErrorLedger<DummyScope, DummyKind, DummyPayload>;

#[test]
fn disposition_classifies_every_kind() {
    assert_eq!(DummyKind::DroppedRow.disposition(), Disposition::Exception);
    assert_eq!(
        DummyKind::BlockUnreadable.disposition(),
        Disposition::Failure
    );
    assert_eq!(
        DummyKind::HighMissingnessFlagged.disposition(),
        Disposition::Diagnostic
    );
    assert_eq!(
        DummyKind::NoResultsEmitted.disposition(),
        Disposition::Failure
    );
}

#[test]
fn summary_builder_buckets_records_by_disposition() {
    let mut builder: SummaryBuilder<DummyScope, DummyKind, DummyPayload> = SummaryBuilder::new();
    builder.record_exception(
        DummyScope::new("op", "chunk_a"),
        DummyKind::DroppedRow,
        17,
        Some("singular at row 5".to_string()),
    );
    builder.record_failure(
        DummyScope::new("op", "chunk_b"),
        DummyKind::BlockUnreadable,
        Some("EOF mid-block".to_string()),
    );
    builder.record_diagnostic(
        DummyScope::new("op", "chunk_a"),
        DummyKind::HighMissingnessFlagged,
        DummyPayload::Missingness { rate: 13 },
        None,
    );
    let summary = builder
        .with_work_units_planned(2)
        .with_work_units_with_results(1)
        .finish();

    assert_eq!(summary.exceptions.len(), 1);
    assert_eq!(summary.failures.len(), 1);
    assert_eq!(summary.diagnostics.len(), 1);

    assert_eq!(summary.exceptions[0].n_rows, 17);
    assert_eq!(summary.failures[0].n_rows, 0);
    assert_eq!(summary.diagnostics[0].n_rows, 0);
    assert!(matches!(
        summary.diagnostics[0].payload,
        DummyPayload::Missingness { rate: 13 }
    ));
}

#[test]
fn totals_sum_rows_for_exceptions_and_count_records_for_others() {
    let mut builder: SummaryBuilder<DummyScope, DummyKind, DummyPayload> = SummaryBuilder::new();
    builder.record_exception(DummyScope::new("op", "a"), DummyKind::DroppedRow, 100, None);
    builder.record_exception(DummyScope::new("op", "b"), DummyKind::DroppedRow, 42, None);
    builder.record_failure(DummyScope::new("op", "c"), DummyKind::BlockUnreadable, None);
    builder.record_diagnostic(
        DummyScope::new("op", "a"),
        DummyKind::HighMissingnessFlagged,
        DummyPayload::Missingness { rate: 4 },
        None,
    );
    let summary = builder.finish();

    assert_eq!(summary.totals.n_rows_with_exceptions, 142);
    assert_eq!(summary.totals.work_units_with_exceptions, 2);
    assert_eq!(summary.totals.work_units_with_failures, 1);
    assert_eq!(summary.totals.work_units_with_diagnostics, 1);
    assert_eq!(
        summary.totals.exceptions_per_kind.get("dropped_row"),
        Some(&142)
    );
    assert_eq!(
        summary.totals.failures_per_kind.get("block_unreadable"),
        Some(&1)
    );
    assert_eq!(
        summary
            .totals
            .diagnostics_per_kind
            .get("high_missingness_flagged"),
        Some(&1)
    );
}

#[test]
fn ledger_record_then_drain_routes_into_three_arrays() {
    let ledger: Ledger = ErrorLedger::new(Some(DummyKind::NoResultsEmitted));
    let scope_a = DummyScope::new("op", "a");
    let scope_b = DummyScope::new("op", "b");

    ledger.register_planned([scope_a.clone(), scope_b.clone()]);
    ledger.record(&scope_a, DummyKind::DroppedRow, Some("first"));
    ledger.record(&scope_a, DummyKind::DroppedRow, Some("second_ignored"));
    ledger.record(&scope_b, DummyKind::BlockUnreadable, Some("eof"));
    ledger.record_with_payload(
        &scope_a,
        DummyKind::HighMissingnessFlagged,
        DummyPayload::Missingness { rate: 9 },
        None,
    );
    ledger.mark_emitted_batch(&[scope_a.clone()]);

    let summary: Sum = ledger.drain_into_summary();

    assert_eq!(summary.exceptions.len(), 1);
    assert_eq!(summary.exceptions[0].n_rows, 2);
    assert_eq!(
        summary.exceptions[0].example_detail.as_deref(),
        Some("first")
    );

    // failures: BlockUnreadable for scope_b + synthesized NoResultsEmitted for scope_b.
    assert_eq!(summary.failures.len(), 2);
    let kinds: Vec<_> = summary.failures.iter().map(|r| r.kind).collect();
    assert!(kinds.contains(&DummyKind::BlockUnreadable));
    assert!(kinds.contains(&DummyKind::NoResultsEmitted));

    // scope_a was emitted, so no NoResultsEmitted synthesised for it even though
    // a was the diagnostic scope.
    assert!(!summary
        .failures
        .iter()
        .any(|r| r.kind == DummyKind::NoResultsEmitted && r.work_unit == scope_a));

    assert_eq!(summary.diagnostics.len(), 1);
    assert!(matches!(
        summary.diagnostics[0].payload,
        DummyPayload::Missingness { rate: 9 }
    ));
}

#[test]
fn record_batch_aggregates_counts_and_keeps_first_detail() {
    let ledger: Ledger = ErrorLedger::new(None);
    let scope = DummyScope::new("op", "x");
    ledger.record_batch(
        DummyKind::DroppedRow,
        &[
            (scope.clone(), 100, Some("first".to_string())),
            (scope.clone(), 42, Some("ignored".to_string())),
        ],
    );
    let summary = ledger.drain_into_summary();
    assert_eq!(summary.exceptions.len(), 1);
    assert_eq!(summary.exceptions[0].n_rows, 142);
    assert_eq!(
        summary.exceptions[0].example_detail.as_deref(),
        Some("first")
    );
}

#[test]
fn record_many_fans_out_across_scopes() {
    let ledger: Ledger = ErrorLedger::new(None);
    let scopes = vec![
        DummyScope::new("op", "1"),
        DummyScope::new("op", "2"),
        DummyScope::new("op", "3"),
    ];
    ledger.record_many(&scopes, DummyKind::BlockUnreadable, Some("missing"));
    let summary = ledger.drain_into_summary();
    assert_eq!(summary.failures.len(), 3);
    for r in &summary.failures {
        assert_eq!(r.kind, DummyKind::BlockUnreadable);
        assert_eq!(r.example_detail.as_deref(), Some("missing"));
    }
}

#[test]
fn drain_is_destructive_and_idempotent_on_empty_state() {
    let ledger: Ledger = ErrorLedger::new(Some(DummyKind::NoResultsEmitted));
    let scope = DummyScope::new("op", "z");
    ledger.register_planned([scope.clone()]);
    ledger.record(&scope, DummyKind::DroppedRow, None);
    let _ = ledger.drain_into_summary();
    let again = ledger.drain_into_summary();
    assert!(again.exceptions.is_empty());
    assert!(again.failures.is_empty());
    assert!(again.diagnostics.is_empty());
    assert_eq!(again.totals.work_units_planned, 0);
}

#[test]
fn no_op_recorder_is_a_drop_in_replacement() {
    let recorder: Arc<dyn ErrorRecorder<DummyScope, DummyKind, DummyPayload>> =
        Arc::new(NoOpRecorder);
    let scope = DummyScope::new("op", "noop");
    recorder.record(&scope, DummyKind::DroppedRow, Some("ignored"));
    recorder.record_batch(
        DummyKind::DroppedRow,
        &[(scope.clone(), 5, Some("ignored".to_string()))],
    );
    recorder.record_many(&[scope.clone()], DummyKind::BlockUnreadable, None);
    recorder.mark_emitted_batch(&[scope]);
}

#[test]
fn json_wire_shape_omits_n_rows_for_non_exception_records() {
    let mut builder: SummaryBuilder<DummyScope, DummyKind, DummyPayload> = SummaryBuilder::new();
    builder.record_exception(
        DummyScope::new("op", "a"),
        DummyKind::DroppedRow,
        7,
        Some("first".into()),
    );
    builder.record_failure(DummyScope::new("op", "b"), DummyKind::BlockUnreadable, None);
    builder.record_diagnostic(
        DummyScope::new("op", "a"),
        DummyKind::HighMissingnessFlagged,
        DummyPayload::Missingness { rate: 3 },
        None,
    );
    let summary = builder.finish();

    let json = serde_json::to_string(&summary).expect("serialize");
    assert!(json.contains(r#""kind":"dropped_row""#));
    assert!(json.contains(r#""n_rows":7"#));
    assert!(json.contains(r#""kind":"block_unreadable""#));
    assert!(json.contains(r#""kind":"high_missingness_flagged""#));
    // Failure record must not emit n_rows (since 0 is meaningless).
    let block_record_idx = json.find(r#""kind":"block_unreadable""#).unwrap();
    let next_record_start = json[block_record_idx..]
        .find('}')
        .map(|i| block_record_idx + i)
        .unwrap_or(json.len());
    let block_segment = &json[block_record_idx..next_record_start];
    assert!(
        !block_segment.contains("n_rows"),
        "Failure record should omit n_rows: {block_segment}"
    );
    // Diagnostic record carries payload.
    assert!(json.contains(r#""payload_kind":"missingness""#));
    // Default payload does not appear on Exception/Failure with Flat payload.
    let exc_idx = json.find(r#""kind":"dropped_row""#).unwrap();
    let exc_end = json[exc_idx..]
        .find('}')
        .map(|i| exc_idx + i)
        .unwrap_or(json.len());
    assert!(
        !json[exc_idx..exc_end].contains("payload"),
        "Default payload should not appear on the wire"
    );
}

#[test]
fn deserializes_round_trip() {
    let mut builder: SummaryBuilder<DummyScope, DummyKind, DummyPayload> = SummaryBuilder::new();
    builder.record_exception(
        DummyScope::new("op", "a"),
        DummyKind::DroppedRow,
        3,
        Some("d".into()),
    );
    let summary: Sum = builder.with_work_units_planned(5).finish();

    let json = serde_json::to_string(&summary).expect("serialize");
    let parsed: Sum = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(parsed.totals.n_rows_with_exceptions, 3);
    assert_eq!(parsed.exceptions.len(), 1);
    assert_eq!(parsed.exceptions[0].n_rows, 3);
}

// -----------------------------------------------------------------
// ErrorSummary::is_empty vs has_records
// -----------------------------------------------------------------

#[test]
fn default_summary_is_empty_and_has_no_records() {
    let summary: Sum = ErrorSummary::default();
    assert!(summary.is_empty());
    assert!(!summary.has_records());
}

#[test]
fn planned_only_summary_is_not_empty_but_has_no_records() {
    // The distinguishing clause: work_units_planned > 0 makes the summary
    // non-empty even though it carries no records.
    let summary: Sum = SummaryBuilder::new().with_work_units_planned(5).finish();
    assert!(
        !summary.is_empty(),
        "a planned-but-empty summary is not empty"
    );
    assert!(
        !summary.has_records(),
        "has_records only reflects the three record arrays"
    );
}

#[test]
fn has_records_is_true_for_each_disposition_alone() {
    let mut exc: SummaryBuilder<DummyScope, DummyKind, DummyPayload> = SummaryBuilder::new();
    exc.record_exception(DummyScope::new("op", "a"), DummyKind::DroppedRow, 1, None);
    assert!(exc.finish().has_records());

    let mut fail: SummaryBuilder<DummyScope, DummyKind, DummyPayload> = SummaryBuilder::new();
    fail.record_failure(DummyScope::new("op", "a"), DummyKind::BlockUnreadable, None);
    assert!(fail.finish().has_records());

    let mut diag: SummaryBuilder<DummyScope, DummyKind, DummyPayload> = SummaryBuilder::new();
    diag.record_diagnostic(
        DummyScope::new("op", "a"),
        DummyKind::HighMissingnessFlagged,
        DummyPayload::Missingness { rate: 1 },
        None,
    );
    assert!(diag.finish().has_records());
}

// -----------------------------------------------------------------
// bucket_into_summary edge cases (via SummaryBuilder)
// -----------------------------------------------------------------

#[test]
fn n_rows_with_exceptions_saturates_on_overflow() {
    // Two distinct work units each contributing u64::MAX rows must saturate
    // rather than wrap or panic.
    let mut builder: SummaryBuilder<DummyScope, DummyKind, DummyPayload> = SummaryBuilder::new();
    builder.record_exception(
        DummyScope::new("op", "a"),
        DummyKind::DroppedRow,
        u64::MAX,
        None,
    );
    builder.record_exception(
        DummyScope::new("op", "b"),
        DummyKind::DroppedRow,
        u64::MAX,
        None,
    );
    let summary = builder.finish();
    assert_eq!(summary.totals.n_rows_with_exceptions, u64::MAX);
    // The per-kind subtotal must saturate identically to the aggregate.
    assert_eq!(
        summary.totals.exceptions_per_kind.get("dropped_row"),
        Some(&u64::MAX)
    );
}

#[test]
fn work_units_dedup_while_row_counts_sum() {
    // Same work unit twice: work-unit count dedups to 1, but row counts sum.
    let mut builder: SummaryBuilder<DummyScope, DummyKind, DummyPayload> = SummaryBuilder::new();
    builder.record_exception(DummyScope::new("op", "a"), DummyKind::DroppedRow, 10, None);
    builder.record_exception(DummyScope::new("op", "a"), DummyKind::DroppedRow, 5, None);
    let summary = builder.finish();

    assert_eq!(summary.totals.work_units_with_exceptions, 1);
    assert_eq!(summary.totals.n_rows_with_exceptions, 15);
    assert_eq!(
        summary.totals.exceptions_per_kind.get("dropped_row"),
        Some(&15)
    );
}

#[test]
fn planned_and_results_counts_pass_through_verbatim() {
    let summary: Sum = SummaryBuilder::new()
        .with_work_units_planned(7)
        .with_work_units_with_results(3)
        .finish();
    assert_eq!(summary.totals.work_units_planned, 7);
    assert_eq!(summary.totals.work_units_with_results, 3);
}

// -----------------------------------------------------------------
// SummaryBuilder record_count + deterministic sort
// -----------------------------------------------------------------

#[test]
fn builder_record_count_tracks_all_dispositions() {
    let mut builder: SummaryBuilder<DummyScope, DummyKind, DummyPayload> = SummaryBuilder::new();
    assert_eq!(builder.record_count(), 0);
    builder.record_exception(DummyScope::new("op", "a"), DummyKind::DroppedRow, 1, None);
    builder.record_failure(DummyScope::new("op", "b"), DummyKind::BlockUnreadable, None);
    builder.record_diagnostic(
        DummyScope::new("op", "c"),
        DummyKind::HighMissingnessFlagged,
        DummyPayload::Missingness { rate: 1 },
        None,
    );
    assert_eq!(builder.record_count(), 3);
}

#[test]
fn finish_sorts_records_by_work_unit_json() {
    // Insert out of order; finish() must sort by (work_unit_json, serde_name).
    let mut builder: SummaryBuilder<DummyScope, DummyKind, DummyPayload> = SummaryBuilder::new();
    builder.record_exception(DummyScope::new("op", "c"), DummyKind::DroppedRow, 1, None);
    builder.record_exception(DummyScope::new("op", "a"), DummyKind::DroppedRow, 1, None);
    builder.record_exception(DummyScope::new("op", "b"), DummyKind::DroppedRow, 1, None);
    let summary = builder.finish();

    let chunks: Vec<&str> = summary
        .exceptions
        .iter()
        .map(|r| r.work_unit.chunk.as_str())
        .collect();
    assert_eq!(chunks, vec!["a", "b", "c"]);
}

// -----------------------------------------------------------------
// ErrorLedger residual paths
// -----------------------------------------------------------------

#[test]
fn ledger_planned_getters_track_registration_and_emission() {
    let ledger: Ledger = ErrorLedger::new(None);
    let a = DummyScope::new("op", "a");
    let b = DummyScope::new("op", "b");
    ledger.register_planned([a.clone(), b.clone()]);
    assert_eq!(ledger.work_units_planned(), 2);
    assert_eq!(ledger.work_units_with_results(), 0);

    ledger.mark_emitted_batch(&[a]);
    assert_eq!(ledger.work_units_with_results(), 1);
}

#[test]
fn ledger_register_planned_dedups() {
    let ledger: Ledger = ErrorLedger::new(None);
    let a = DummyScope::new("op", "a");
    ledger.register_planned([a.clone(), a.clone(), DummyScope::new("op", "b")]);
    assert_eq!(ledger.work_units_planned(), 2);
}

#[test]
fn ledger_mark_emitted_auto_registers_unplanned_work_unit() {
    let ledger: Ledger = ErrorLedger::new(None);
    ledger.mark_emitted_batch(&[DummyScope::new("op", "a")]);
    assert_eq!(ledger.work_units_planned(), 1);
    assert_eq!(ledger.work_units_with_results(), 1);
}

#[test]
fn ledger_record_batch_skips_zero_count_pairs() {
    let ledger: Ledger = ErrorLedger::new(None);
    let a = DummyScope::new("op", "a");
    let b = DummyScope::new("op", "b");
    ledger.record_batch(
        DummyKind::DroppedRow,
        &[(a, 0, Some("dropped".into())), (b.clone(), 3, None)],
    );
    let summary = ledger.drain_into_summary();
    assert_eq!(summary.exceptions.len(), 1);
    assert_eq!(summary.exceptions[0].work_unit, b);
    assert_eq!(summary.exceptions[0].n_rows, 3);
}

#[test]
fn ledger_record_with_payload_sets_payload_once() {
    let ledger: Ledger = ErrorLedger::new(None);
    let scope = DummyScope::new("op", "a");
    ledger.record_with_payload(
        &scope,
        DummyKind::HighMissingnessFlagged,
        DummyPayload::Missingness { rate: 9 },
        None,
    );
    ledger.record_with_payload(
        &scope,
        DummyKind::HighMissingnessFlagged,
        DummyPayload::Missingness { rate: 99 },
        None,
    );
    let summary = ledger.drain_into_summary();
    assert_eq!(summary.diagnostics.len(), 1);
    assert!(matches!(
        summary.diagnostics[0].payload,
        DummyPayload::Missingness { rate: 9 }
    ));
}

#[test]
fn no_op_recorder_record_with_payload_is_a_noop() {
    let recorder: Arc<dyn ErrorRecorder<DummyScope, DummyKind, DummyPayload>> =
        Arc::new(NoOpRecorder);
    recorder.record_with_payload(
        &DummyScope::new("op", "a"),
        DummyKind::HighMissingnessFlagged,
        DummyPayload::Missingness { rate: 1 },
        Some("ignored"),
    );
}
