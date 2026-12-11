//! Derived concurrency caps for offline meta replay.
//!
//! None of these are CLI flags. `--threads` is the worker budget; the rest
//! follow from it so a Batch launch that omitted the flag still uses the
//! installed pool. An explicit `--compaction-workers` still wins.

use crate::meta::replay_window::{DEFAULT_EMIT_CHUNK, DEFAULT_UNRESOLVED_CAP};

/// Process-wide in-flight object GETs. Overlaps GCS latency without opening
/// one connection per cohort of every resident group.
pub(crate) const DEFAULT_INFLIGHT_GETS: usize = 16;

/// Groups whose position bands are resident at once. Four bands, not one
/// pivot per core.
pub(crate) const MAX_RESIDENT_GROUPS: usize = 4;

/// Staging writers. Encode while groups keep pooling.
pub(crate) const MAX_STAGING_WRITERS: usize = 4;

/// Compaction workers when the operator did not pass `--compaction-workers`.
/// The clap default is 2; that is not an explicit choice.
pub(crate) const DEFAULT_REPLAY_COMPACTION_WORKERS: usize = 8;

/// Rows per decoded batch, the unit one cohort file feeds the merge.
///
/// A sorted group holds about one batch per open file, so 30 files stay
/// under [`DEFAULT_UNRESOLVED_CAP`]. Each file keeps the batch being fed plus
/// one look-ahead, about 2 MB decoded at the meta projection; a remote file
/// also holds its open row group's fetched column chunks. A feed's fixed
/// work (drain bound, permit, three small vectors) is amortised over 8,192
/// row inserts. 1,024 measured no faster; 65,536 was slower and held more.
pub(crate) const DEFAULT_READ_BATCH: usize = 8_192;

/// Caps the scheduled drive reads. Group jobs run on std threads sized by
/// `groups_in_flight`, not on one thread per core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplaySchedule {
    /// `(chrom, phenotype)` groups in flight.
    pub groups_in_flight: usize,
    /// Unresolved variants one group holds before it spills.
    pub unresolved_cap: usize,
    /// Rows per sink call, for streamed rows and for a group's tail or
    /// spill merge.
    pub emit_chunk: usize,
    /// Rows per decoded batch a cohort file feeds the merge.
    pub read_batch: usize,
    /// Process-wide in-flight object GETs.
    pub inflight_gets: usize,
}

impl ReplaySchedule {
    /// `threads` is the installed pool size (`num_cpus` when `--threads` was
    /// omitted).
    pub fn from_threads(threads: usize) -> Self {
        Self {
            groups_in_flight: threads.clamp(1, MAX_RESIDENT_GROUPS),
            unresolved_cap: DEFAULT_UNRESOLVED_CAP,
            emit_chunk: DEFAULT_EMIT_CHUNK,
            read_batch: DEFAULT_READ_BATCH,
            inflight_gets: DEFAULT_INFLIGHT_GETS,
        }
    }
}

/// Staging writer threads for a replay on `threads`.
pub fn replay_writer_pool(threads: usize) -> usize {
    threads.clamp(1, MAX_STAGING_WRITERS)
}

/// Compaction workers for a replay on `threads`. `flag` is the clap value of
/// `--compaction-workers`; `explicit` is true only when the operator passed
/// it, and then it wins (`0` is raised to 1). Otherwise `min(8, threads)`.
pub fn replay_compaction_workers(threads: usize, flag: usize, explicit: bool) -> usize {
    if explicit {
        flag.max(1)
    } else {
        threads.clamp(1, DEFAULT_REPLAY_COMPACTION_WORKERS)
    }
}

/// Process-wide GET budget. `permits` is the number still available.
///
/// Replay workers are sync and may already be inside the object-store
/// runtime, so this is a mutex and a condvar rather than an async semaphore.
pub(crate) struct GetBudget {
    available: std::sync::Mutex<usize>,
    cv: std::sync::Condvar,
    in_flight: std::sync::atomic::AtomicUsize,
    peak: std::sync::atomic::AtomicUsize,
}

impl GetBudget {
    pub(crate) fn new(inflight: usize) -> Self {
        Self {
            available: std::sync::Mutex::new(inflight.max(1)),
            cv: std::sync::Condvar::new(),
            in_flight: std::sync::atomic::AtomicUsize::new(0),
            peak: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    pub(crate) fn peak_in_flight(&self) -> usize {
        self.peak.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Permit for one read that may issue range GETs: one row-group open or
/// one `next_batch`.
///
/// A row group stays open across feeds, so a permit is not held between
/// batches. Whether the reader fetches a row group's column chunks on its
/// first batch or page by page, each fetch happens inside one of these
/// calls, so concurrent range GETs stay bounded. Fetched chunk memory is
/// bounded by open files, not by permits. Footer suffix reads do not take
/// one. A local file takes a permit too, so the read path is one code path.
pub(crate) struct GetPermit {
    budget: std::sync::Arc<GetBudget>,
    held: bool,
}

impl GetPermit {
    pub(crate) fn acquire(budget: &std::sync::Arc<GetBudget>) -> Self {
        let mut available = budget
            .available
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            if empiroar_core::cancel::is_cancelled() {
                return Self {
                    budget: std::sync::Arc::clone(budget),
                    held: false,
                };
            }
            if *available > 0 {
                *available -= 1;
                let now = budget
                    .in_flight
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    + 1;
                budget
                    .peak
                    .fetch_max(now, std::sync::atomic::Ordering::Relaxed);
                return Self {
                    budget: std::sync::Arc::clone(budget),
                    held: true,
                };
            }
            let (guard, _) = budget
                .cv
                .wait_timeout(available, std::time::Duration::from_millis(50))
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            available = guard;
        }
    }
}

impl Drop for GetPermit {
    fn drop(&mut self) {
        if !self.held {
            return;
        }
        let mut available = self
            .budget
            .available
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *available += 1;
        self.budget
            .in_flight
            .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        self.budget.cv.notify_one();
    }
}

/// Shared GET budget. `inflight` permits.
pub(crate) fn get_budget(inflight: usize) -> std::sync::Arc<GetBudget> {
    std::sync::Arc::new(GetBudget::new(inflight))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn omitted_compaction_flag_raises_with_threads_up_to_eight() {
        let one = ReplaySchedule::from_threads(1);
        assert_eq!(one.groups_in_flight, 1);
        assert_eq!(one.unresolved_cap, 250_000);
        assert_eq!(one.emit_chunk, 65_536);
        assert_eq!(one.read_batch, 8_192);
        assert_eq!(one.inflight_gets, 16);
        assert_eq!(replay_writer_pool(1), 1);
        assert_eq!(replay_compaction_workers(1, 2, false), 1);

        assert_eq!(ReplaySchedule::from_threads(22).groups_in_flight, 4);
        assert_eq!(replay_writer_pool(22), 4);
        assert_eq!(replay_compaction_workers(22, 2, false), 8);
    }

    #[test]
    fn explicit_compaction_flag_wins_including_the_clap_default_value() {
        assert_eq!(replay_compaction_workers(22, 2, true), 2);
        assert_eq!(replay_compaction_workers(22, 0, true), 1);
    }
}
