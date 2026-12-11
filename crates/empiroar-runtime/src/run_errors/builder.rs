//! Single-threaded post-hoc construction of [`ErrorSummary`].
//!
//! Use this when error data is already collected in a `Vec` (typical of
//! a serial runner finaliser). Use [`super::ErrorLedger`] when many
//! threads emit error events concurrently during execution.
//!
//! [`ErrorSummary`]: crate::run_errors::ErrorSummary

use serde::Serialize;

use super::kind::ErrorKind;
use super::payload::Payload;
use super::record::ErrorRecord;
use super::summary::{bucket_into_summary, ErrorSummary};
use super::work_unit::WorkUnit;

/// Accumulator that turns a stream of `(work_unit, kind, ...)` tuples
/// into a fully-bucketed [`ErrorSummary`]. Single-threaded; one builder
/// per summary.
///
/// Stores records in a flat `Vec` and calls into the same bucketing
/// pass that [`super::ErrorLedger`] uses, so the two consumer patterns
/// produce identical wire output.
pub struct SummaryBuilder<W, K, P>
where
    W: WorkUnit,
    K: ErrorKind + Serialize + serde::de::DeserializeOwned,
    P: Payload,
{
    records: Vec<ErrorRecord<W, K, P>>,
    work_units_planned: u64,
    work_units_with_results: u64,
}

impl<W, K, P> SummaryBuilder<W, K, P>
where
    W: WorkUnit,
    K: ErrorKind + Serialize + serde::de::DeserializeOwned,
    P: Payload,
{
    /// New empty builder.
    pub fn new() -> Self {
        Self {
            records: Vec::new(),
            work_units_planned: 0,
            work_units_with_results: 0,
        }
    }

    /// Set the planned-work-unit count (size of the cross product the
    /// run registered up front). Used by the summary's
    /// `work_units_planned` counter and the `no_results_emitted`
    /// synthesis at drain time (handled separately by callers that
    /// need it).
    pub fn with_work_units_planned(mut self, n: u64) -> Self {
        self.work_units_planned = n;
        self
    }

    /// Set the number of distinct planned work units that emitted at
    /// least one row.
    pub fn with_work_units_with_results(mut self, n: u64) -> Self {
        self.work_units_with_results = n;
        self
    }

    /// Record one Exception event with `n_rows` rows and an optional
    /// example detail. Caller is responsible for supplying a kind whose
    /// disposition is `Exception`.
    pub fn record_exception(
        &mut self,
        work_unit: W,
        kind: K,
        n_rows: u64,
        example_detail: Option<String>,
    ) {
        self.records.push(ErrorRecord {
            work_unit,
            kind,
            n_rows,
            example_detail,
            payload: P::default(),
        });
    }

    /// Record one Failure event. Caller is responsible for supplying a
    /// kind whose disposition is `Failure`.
    pub fn record_failure(&mut self, work_unit: W, kind: K, example_detail: Option<String>) {
        self.records.push(ErrorRecord {
            work_unit,
            kind,
            n_rows: 0,
            example_detail,
            payload: P::default(),
        });
    }

    /// Record one Diagnostic event with a structured payload. Caller
    /// is responsible for supplying a kind whose disposition is
    /// `Diagnostic`.
    pub fn record_diagnostic(
        &mut self,
        work_unit: W,
        kind: K,
        payload: P,
        example_detail: Option<String>,
    ) {
        self.records.push(ErrorRecord {
            work_unit,
            kind,
            n_rows: 0,
            example_detail,
            payload,
        });
    }

    /// Number of records accumulated so far (across dispositions).
    pub fn record_count(&self) -> usize {
        self.records.len()
    }

    /// Bucket the accumulated records by disposition, derive totals,
    /// sort each array deterministically, and return the summary.
    pub fn finish(self) -> ErrorSummary<W, K, P> {
        let mut summary = bucket_into_summary(
            self.records,
            self.work_units_planned,
            self.work_units_with_results,
        );
        sort_summary_records(&mut summary);
        summary
    }
}

impl<W, K, P> Default for SummaryBuilder<W, K, P>
where
    W: WorkUnit,
    K: ErrorKind + Serialize + serde::de::DeserializeOwned,
    P: Payload,
{
    fn default() -> Self {
        Self::new()
    }
}

/// Sort each array in a summary by `(work_unit_json, kind.serde_name())`
/// so JSONL diffs are deterministic. Uses the JSON-form of `work_unit`
/// so the generic ordering does not depend on `Ord` being implemented
/// for `W`.
pub(super) fn sort_summary_records<W, K, P>(summary: &mut ErrorSummary<W, K, P>)
where
    W: WorkUnit,
    K: ErrorKind + Serialize + serde::de::DeserializeOwned,
    P: Payload,
{
    sort_one(&mut summary.exceptions);
    sort_one(&mut summary.failures);
    sort_one(&mut summary.diagnostics);
}

fn sort_one<W, K, P>(records: &mut [ErrorRecord<W, K, P>])
where
    W: WorkUnit,
    K: ErrorKind + Serialize + serde::de::DeserializeOwned,
    P: Payload,
{
    records.sort_by_cached_key(|r| {
        let work_unit_json =
            serde_json::to_string(&r.work_unit).expect("WorkUnit::Serialize must not fail");
        (work_unit_json, r.kind.serde_name())
    });
}
