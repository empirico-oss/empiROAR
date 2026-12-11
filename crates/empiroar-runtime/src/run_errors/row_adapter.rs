//! Per-batch (work_unit, kind, detail) aggregator for row-emitting
//! operations.
//!
//! Bridges the gap between a row-table operation (whose output table
//! carries `error_kind` + `error_details` columns alongside
//! work-unit-identifying columns) and an [`super::ErrorRecorder`].
//! Operations call [`RowToRecorderAggregator::observe_work_unit`] for
//! every row to accumulate the unique work units seen in a batch, and
//! [`RowToRecorderAggregator::observe_failure`] when the row carries a
//! non-`Ok` kind. [`RowToRecorderAggregator::flush_into`] then forwards
//! the pre-aggregated events to the recorder in
//! `O(unique_work_unit_categories_in_batch)` calls instead of one call
//! per row.
//!
//! The aggregator is specialised to the GWAS three-string triplet shape,
//! which is the only row-emitting op. If a
//! second op with a different work-unit arity appears, lift the
//! `WorkUnitId` triple into an associated type.

use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::Arc;

use super::kind::ErrorKind;
use super::ledger::ErrorRecorder;
use super::payload::Payload;
use super::work_unit::WorkUnit;

/// Triple of `Arc<str>` handles used as a fast equality / hash key
/// inside the aggregator's per-batch maps. The work-unit value object
/// the recorder ultimately sees is constructed once at flush time.
pub type WorkUnitId = (Arc<str>, Arc<str>, Arc<str>);

/// Per-batch aggregator. `W` is the work-unit value object the
/// recorder consumes; `K` is the operation's error-kind enum; `P` is
/// the operation's payload (unused for row-emitting ops, so the
/// aggregator never constructs a payload — `flush_into` always emits
/// via [`ErrorRecorder::record_batch`] with `n_rows` counts).
pub struct RowToRecorderAggregator<W, K, P>
where
    W: WorkUnit,
    K: ErrorKind,
    P: Payload,
{
    /// Unique work units seen in this batch. Stored as `(WorkUnitId ->
    /// W)` so the value object the recorder needs is built once per
    /// unique work unit, not once per row.
    unique_work_units: HashMap<WorkUnitId, W>,
    /// Per-(kind, work_unit) row counts with the first-seen `detail`
    /// captured. Outer key is the kind so `flush_into` can issue one
    /// [`ErrorRecorder::record_batch`] call per kind.
    failures_by_kind: HashMap<K, HashMap<WorkUnitId, (u64, Option<String>)>>,
    _payload: PhantomData<fn() -> P>,
}

impl<W, K, P> Default for RowToRecorderAggregator<W, K, P>
where
    W: WorkUnit,
    K: ErrorKind,
    P: Payload,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<W, K, P> RowToRecorderAggregator<W, K, P>
where
    W: WorkUnit,
    K: ErrorKind,
    P: Payload,
{
    pub fn new() -> Self {
        Self {
            unique_work_units: HashMap::new(),
            failures_by_kind: HashMap::new(),
            _payload: PhantomData,
        }
    }

    /// Mark the work unit as observed in this batch. Idempotent per
    /// `work_unit_id`; the operation's value-object work unit is built
    /// only the first time. Returns a borrow of the `WorkUnitId` so
    /// callers can chain into [`Self::observe_failure`] without
    /// re-cloning.
    pub fn observe_work_unit<F>(&mut self, work_unit_id: WorkUnitId, build_work_unit: F)
    where
        F: FnOnce(&WorkUnitId) -> W,
    {
        if let std::collections::hash_map::Entry::Vacant(e) =
            self.unique_work_units.entry(work_unit_id)
        {
            let key = e.key().clone();
            e.insert(build_work_unit(&key));
        }
    }

    /// Increment the count for `(kind, work_unit_id)` by 1 and capture
    /// `detail` as the example detail on first observation (set-once
    /// per `(kind, work_unit_id)` within this batch).
    pub fn observe_failure(&mut self, work_unit_id: WorkUnitId, kind: K, detail: Option<String>) {
        let bucket = self.failures_by_kind.entry(kind).or_default();
        let entry = bucket.entry(work_unit_id).or_insert((0, detail));
        entry.0 += 1;
    }

    /// Number of unique work units observed in this batch.
    pub fn unique_work_unit_count(&self) -> usize {
        self.unique_work_units.len()
    }

    /// Drain the aggregator into the recorder: one
    /// [`ErrorRecorder::mark_emitted_batch`] for the full set of
    /// unique work units, plus one [`ErrorRecorder::record_batch`] per
    /// distinct kind observed. After this call the aggregator is
    /// empty.
    ///
    /// `build_work_unit_from_id` rebuilds the per-kind work-unit
    /// values because `record_batch` consumes owned `W` values; the
    /// aggregator's `unique_work_units` map is consumed for
    /// `mark_emitted_batch`.
    pub fn flush_into<F>(
        mut self,
        recorder: &dyn ErrorRecorder<W, K, P>,
        mut build_work_unit_from_id: F,
    ) where
        F: FnMut(&WorkUnitId) -> W,
    {
        let emitted_work_units: Vec<W> = self.unique_work_units.drain().map(|(_, v)| v).collect();
        recorder.mark_emitted_batch(&emitted_work_units);

        for (kind, per_work_unit) in self.failures_by_kind.drain() {
            let pairs: Vec<(W, u64, Option<String>)> = per_work_unit
                .into_iter()
                .map(|(work_unit_id, (count, detail))| {
                    let work_unit = build_work_unit_from_id(&work_unit_id);
                    (work_unit, count, detail)
                })
                .collect();
            recorder.record_batch(kind, &pairs);
        }
    }
}
