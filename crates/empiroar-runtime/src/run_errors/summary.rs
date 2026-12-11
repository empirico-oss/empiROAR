//! Run-level error summary and aggregate counters.

use std::collections::{HashMap, HashSet};
use std::marker::PhantomData;

use serde::{Deserialize, Serialize};

use super::kind::{Disposition, ErrorKind};
use super::payload::Payload;
use super::record::ErrorRecord;
use super::work_unit::WorkUnit;

/// Aggregate counters derived from the records in [`ErrorSummary`].
///
/// All counters are computed once at summary construction; consumers
/// read them straight from the JSON without re-deriving from records.
///
/// `K` is a phantom marker so the counter names stay consistent with
/// the operation's kind enum without storing any kind values directly.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct ErrorTotals<K: ErrorKind> {
    /// Sum of `n_rows` across Exception-disposition records. Tells
    /// consumers "how many result rows in this run were emitted with a
    /// caveat".
    pub n_rows_with_exceptions: u64,
    /// Size of the planned work-unit set the run registered up front.
    pub work_units_planned: u64,
    /// Number of distinct planned work units that emitted at least one
    /// result row.
    pub work_units_with_results: u64,
    /// Number of distinct work units carrying at least one Exception
    /// record.
    pub work_units_with_exceptions: u64,
    /// Number of distinct work units carrying at least one Failure
    /// record. Includes synthesised `*::no_results_emitted` records so
    /// a work unit that produced zero rows is counted here.
    pub work_units_with_failures: u64,
    /// Number of distinct work units carrying at least one Diagnostic
    /// record.
    pub work_units_with_diagnostics: u64,
    /// Per-Exception-kind row counts. Keys are
    /// [`ErrorKind::serde_name`] strings. (Values are row counts; the
    /// `exceptions_` prefix already implies the row-count unit.)
    #[serde(default)]
    pub exceptions_per_kind: HashMap<String, u64>,
    /// Per-Failure-kind work-unit counts (one per record).
    #[serde(default)]
    pub failures_per_kind: HashMap<String, u64>,
    /// Per-Diagnostic-kind work-unit counts (one per record).
    #[serde(default)]
    pub diagnostics_per_kind: HashMap<String, u64>,
    #[serde(skip)]
    _kind_marker: PhantomData<fn() -> K>,
}

// Manual `Default` impl. `PhantomData<fn() -> K>` is itself `Default` for
// any `K`, so this is straightforward; we keep it manual so `K` itself
// does not need to implement `Default`.
impl<K: ErrorKind> Default for ErrorTotals<K> {
    fn default() -> Self {
        Self {
            n_rows_with_exceptions: 0,
            work_units_planned: 0,
            work_units_with_results: 0,
            work_units_with_exceptions: 0,
            work_units_with_failures: 0,
            work_units_with_diagnostics: 0,
            exceptions_per_kind: HashMap::new(),
            failures_per_kind: HashMap::new(),
            diagnostics_per_kind: HashMap::new(),
            _kind_marker: PhantomData,
        }
    }
}

/// Run-level error report carrying three disposition-typed arrays plus
/// derived totals.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound(
    serialize = "W: Serialize, K: Serialize, P: Serialize",
    deserialize = "W: serde::de::DeserializeOwned, K: serde::de::DeserializeOwned, \
                   P: serde::de::DeserializeOwned"
))]
pub struct ErrorSummary<W, K, P>
where
    W: WorkUnit,
    K: ErrorKind + Serialize + serde::de::DeserializeOwned,
    P: Payload,
{
    pub totals: ErrorTotals<K>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exceptions: Vec<ErrorRecord<W, K, P>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<ErrorRecord<W, K, P>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<ErrorRecord<W, K, P>>,
}

// Manual `Default` impl that does NOT require `W` and `K` to be
// `Default` (the default summary is empty totals + empty Vecs).
impl<W, K, P> Default for ErrorSummary<W, K, P>
where
    W: WorkUnit,
    K: ErrorKind + Serialize + serde::de::DeserializeOwned,
    P: Payload,
{
    fn default() -> Self {
        Self {
            totals: ErrorTotals::default(),
            exceptions: Vec::new(),
            failures: Vec::new(),
            diagnostics: Vec::new(),
        }
    }
}

impl<W, K, P> ErrorSummary<W, K, P>
where
    W: WorkUnit,
    K: ErrorKind + Serialize + serde::de::DeserializeOwned,
    P: Payload,
{
    /// `true` when no records and no planned work units have been
    /// registered.
    pub fn is_empty(&self) -> bool {
        self.exceptions.is_empty()
            && self.failures.is_empty()
            && self.diagnostics.is_empty()
            && self.totals.work_units_planned == 0
    }

    /// `true` when at least one record exists in any disposition array.
    pub fn has_records(&self) -> bool {
        !self.exceptions.is_empty() || !self.failures.is_empty() || !self.diagnostics.is_empty()
    }
}

/// Bucket records by `kind.disposition()` and derive the totals in a
/// single O(N) pass.
///
/// Used by both [`crate::run_errors::ErrorLedger::drain_into_summary`]
/// and [`crate::run_errors::SummaryBuilder::finish`] so the bucketing
/// logic lives in exactly one place.
pub(super) fn bucket_into_summary<W, K, P>(
    records: Vec<ErrorRecord<W, K, P>>,
    work_units_planned: u64,
    work_units_with_results: u64,
) -> ErrorSummary<W, K, P>
where
    W: WorkUnit,
    K: ErrorKind + Serialize + serde::de::DeserializeOwned,
    P: Payload,
{
    let mut exceptions: Vec<ErrorRecord<W, K, P>> = Vec::new();
    let mut failures: Vec<ErrorRecord<W, K, P>> = Vec::new();
    let mut diagnostics: Vec<ErrorRecord<W, K, P>> = Vec::new();

    let mut n_rows_with_exceptions: u64 = 0;
    let mut work_units_with_exceptions: HashSet<W> = HashSet::new();
    let mut work_units_with_failures: HashSet<W> = HashSet::new();
    let mut work_units_with_diagnostics: HashSet<W> = HashSet::new();
    let mut exceptions_per_kind: HashMap<String, u64> = HashMap::new();
    let mut failures_per_kind: HashMap<String, u64> = HashMap::new();
    let mut diagnostics_per_kind: HashMap<String, u64> = HashMap::new();

    for record in records {
        match record.kind.disposition() {
            Disposition::Exception => {
                n_rows_with_exceptions = n_rows_with_exceptions.saturating_add(record.n_rows);
                work_units_with_exceptions.insert(record.work_unit.clone());
                let per_kind = exceptions_per_kind
                    .entry(record.kind.serde_name().to_string())
                    .or_insert(0);
                // Saturate to match `n_rows_with_exceptions`: the per-kind
                // subtotal can never exceed the aggregate, so both cap at
                // u64::MAX rather than one wrapping while the other saturates.
                *per_kind = per_kind.saturating_add(record.n_rows);
                exceptions.push(record);
            }
            Disposition::Failure => {
                work_units_with_failures.insert(record.work_unit.clone());
                *failures_per_kind
                    .entry(record.kind.serde_name().to_string())
                    .or_insert(0) += 1;
                failures.push(record);
            }
            Disposition::Diagnostic => {
                work_units_with_diagnostics.insert(record.work_unit.clone());
                *diagnostics_per_kind
                    .entry(record.kind.serde_name().to_string())
                    .or_insert(0) += 1;
                diagnostics.push(record);
            }
        }
    }

    ErrorSummary {
        totals: ErrorTotals {
            n_rows_with_exceptions,
            work_units_planned,
            work_units_with_results,
            work_units_with_exceptions: work_units_with_exceptions.len() as u64,
            work_units_with_failures: work_units_with_failures.len() as u64,
            work_units_with_diagnostics: work_units_with_diagnostics.len() as u64,
            exceptions_per_kind,
            failures_per_kind,
            diagnostics_per_kind,
            _kind_marker: PhantomData,
        },
        exceptions,
        failures,
        diagnostics,
    }
}
