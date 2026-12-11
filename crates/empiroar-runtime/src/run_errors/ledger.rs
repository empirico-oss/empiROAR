//! Concurrent ledger for error recording.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;

use dashmap::DashMap;
use serde::Serialize;

use super::builder::sort_summary_records;
use super::kind::{Disposition, ErrorKind};
use super::payload::Payload;
use super::record::ErrorRecord;
use super::summary::{bucket_into_summary, ErrorSummary};
use super::work_unit::WorkUnit;

/// Write-side trait every recording site depends on.
///
/// Splitting the writer trait from the concrete ledger keeps the
/// boundary surface minimal: callers receive `Arc<dyn ErrorRecorder<...>>`
/// and never see the planned-set or drain-time API. Tests and code
/// paths that don't surface errors use [`NoOpRecorder`].
pub trait ErrorRecorder<W, K, P>: Send + Sync
where
    W: WorkUnit,
    K: ErrorKind,
    P: Payload,
{
    /// Record one event. Increments the `(work_unit, kind)` count by 1
    /// and captures `detail` as `example_detail` on first call
    /// (set-once).
    fn record(&self, work_unit: &W, kind: K, detail: Option<&str>);

    /// Record one event with a structured payload. Set-once on the
    /// `(work_unit, kind)` payload; the count increments by 1.
    fn record_with_payload(&self, work_unit: &W, kind: K, payload: P, detail: Option<&str>);

    /// Bulk-aggregated row-failure recording used by the per-batch hot
    /// path. Each tuple is `(work_unit, count, example_detail)`; counts
    /// are summed atomically per `(work_unit, kind)`.
    fn record_batch(&self, kind: K, pairs: &[(W, u64, Option<String>)]);

    /// Fan a single event across many work units (e.g. one cause
    /// across every chromosome in the run). Equivalent to calling
    /// `record(&work_unit, kind, detail)` for every work unit.
    fn record_many(&self, work_units: &[W], kind: K, detail: Option<&str>);

    /// Mark a batch of work units as having emitted at least one
    /// result row. Used by the counting repo to flip `emitted` bits so
    /// the drain-time pass can synthesise records for unmarked planned
    /// work units (e.g. GWAS `no_results_emitted`).
    fn mark_emitted_batch(&self, work_units: &[W]);
}

struct LedgerEntry<P> {
    count: AtomicU64,
    example_detail: OnceLock<String>,
    payload: OnceLock<P>,
}

impl<P> LedgerEntry<P> {
    fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            example_detail: OnceLock::new(),
            payload: OnceLock::new(),
        }
    }
}

struct PlannedEntry {
    emitted: AtomicBool,
}

impl PlannedEntry {
    fn new() -> Self {
        Self {
            emitted: AtomicBool::new(false),
        }
    }
}

/// Concurrent error ledger.
///
/// Many writers can record events from parallel threads via
/// [`ErrorRecorder`]; the runner drains the ledger once at metadata
/// time via [`ErrorLedger::drain_into_summary`].
///
/// Concurrency model: every public method is safe to call from any
/// thread. `record*` writes go through `DashMap` shard locks;
/// `mark_emitted_batch` and `drain_into_summary` take per-entry atomic
/// snapshots; `register_planned` is intended for single-threaded run
/// setup.
pub struct ErrorLedger<W, K, P>
where
    W: WorkUnit,
    K: ErrorKind,
    P: Payload,
{
    entries: DashMap<(W, K), LedgerEntry<P>>,
    planned: DashMap<W, PlannedEntry>,
    /// Synthetic-record kind for work units that were planned but never
    /// `mark_emitted_batch`'d. Operations that don't
    /// want drain-time synthesis pass `None`.
    no_results_kind: Option<K>,
}

impl<W, K, P> ErrorLedger<W, K, P>
where
    W: WorkUnit,
    K: ErrorKind,
    P: Payload,
{
    /// New ledger that synthesises a `no_results_kind` record for every
    /// planned work unit still unmarked at drain time. Pass `None` to
    /// skip synthesis (operations whose summary doesn't model "missing
    /// results" as a kind).
    pub fn new(no_results_kind: Option<K>) -> Self {
        Self {
            entries: DashMap::new(),
            planned: DashMap::new(),
            no_results_kind,
        }
    }

    /// Pre-seed the planned work-unit set. After this call, every work
    /// unit has a `PlannedEntry` whose `emitted` bit is `false`.
    pub fn register_planned<I>(&self, work_units: I)
    where
        I: IntoIterator<Item = W>,
    {
        for work_unit in work_units {
            self.planned
                .entry(work_unit)
                .or_insert_with(PlannedEntry::new);
        }
    }

    /// Number of planned work units the ledger was seeded with.
    pub fn work_units_planned(&self) -> u64 {
        self.planned.len() as u64
    }

    /// Number of planned work units that have been observed via
    /// `mark_emitted_batch`.
    pub fn work_units_with_results(&self) -> u64 {
        self.planned
            .iter()
            .filter(|entry| entry.value().emitted.load(Ordering::Acquire))
            .count() as u64
    }

    /// Drain the ledger into a fully-bucketed [`ErrorSummary`] sorted
    /// deterministically. After this call the ledger is empty.
    pub fn drain_into_summary(&self) -> ErrorSummary<W, K, P>
    where
        K: Serialize + serde::de::DeserializeOwned,
    {
        let mut records: Vec<ErrorRecord<W, K, P>> = Vec::with_capacity(self.entries.len());
        for entry in self.entries.iter() {
            let count = entry.value().count.load(Ordering::Acquire);
            if count == 0 {
                continue;
            }
            let (work_unit, kind) = entry.key().clone();
            let payload = entry.value().payload.get().cloned().unwrap_or_default();
            records.push(ErrorRecord {
                work_unit,
                kind,
                n_rows: match kind.disposition() {
                    Disposition::Exception => count,
                    _ => 0,
                },
                example_detail: entry.value().example_detail.get().cloned(),
                payload,
            });
        }
        let work_units_planned = self.work_units_planned();
        let work_units_with_results = self.work_units_with_results();
        if let Some(kind) = self.no_results_kind {
            for planned in self.planned.iter() {
                if planned.value().emitted.load(Ordering::Acquire) {
                    continue;
                }
                records.push(ErrorRecord {
                    work_unit: planned.key().clone(),
                    kind,
                    n_rows: 0,
                    example_detail: None,
                    payload: P::default(),
                });
            }
        }
        let mut summary = bucket_into_summary(records, work_units_planned, work_units_with_results);
        sort_summary_records(&mut summary);
        self.entries.clear();
        self.planned.clear();
        summary
    }

    fn record_increment(&self, work_unit: &W, kind: K, count: u64, detail: Option<&str>) {
        let key = (work_unit.clone(), kind);
        let entry = self.entries.entry(key).or_insert_with(LedgerEntry::new);
        entry.count.fetch_add(count, Ordering::AcqRel);
        if let Some(text) = detail {
            entry.example_detail.get_or_init(|| text.to_string());
        }
    }
}

impl<W, K, P> ErrorRecorder<W, K, P> for ErrorLedger<W, K, P>
where
    W: WorkUnit,
    K: ErrorKind,
    P: Payload,
{
    fn record(&self, work_unit: &W, kind: K, detail: Option<&str>) {
        self.record_increment(work_unit, kind, 1, detail);
    }

    fn record_with_payload(&self, work_unit: &W, kind: K, payload: P, detail: Option<&str>) {
        let key = (work_unit.clone(), kind);
        let entry = self.entries.entry(key).or_insert_with(LedgerEntry::new);
        entry.count.fetch_add(1, Ordering::AcqRel);
        entry.payload.get_or_init(|| payload);
        if let Some(text) = detail {
            entry.example_detail.get_or_init(|| text.to_string());
        }
    }

    fn record_batch(&self, kind: K, pairs: &[(W, u64, Option<String>)]) {
        for (work_unit, count, detail) in pairs {
            if *count == 0 {
                continue;
            }
            self.record_increment(work_unit, kind, *count, detail.as_deref());
        }
    }

    fn record_many(&self, work_units: &[W], kind: K, detail: Option<&str>) {
        for work_unit in work_units {
            self.record_increment(work_unit, kind, 1, detail);
        }
    }

    fn mark_emitted_batch(&self, work_units: &[W]) {
        for work_unit in work_units {
            let entry = self
                .planned
                .entry(work_unit.clone())
                .or_insert_with(PlannedEntry::new);
            entry.emitted.store(true, Ordering::Release);
        }
    }
}

/// No-op recorder for tests and CLI tooling that bypasses the metadata
/// writer entirely.
pub struct NoOpRecorder;

impl<W, K, P> ErrorRecorder<W, K, P> for NoOpRecorder
where
    W: WorkUnit,
    K: ErrorKind,
    P: Payload,
{
    fn record(&self, _: &W, _: K, _: Option<&str>) {}
    fn record_with_payload(&self, _: &W, _: K, _: P, _: Option<&str>) {}
    fn record_batch(&self, _: K, _: &[(W, u64, Option<String>)]) {}
    fn record_many(&self, _: &[W], _: K, _: Option<&str>) {}
    fn mark_emitted_batch(&self, _: &[W]) {}
}
