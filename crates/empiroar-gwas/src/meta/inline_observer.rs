//! Async [`BlockObserver`](crate::gwas::block_observer::BlockObserver) shim
//! that runs IVW meta-analysis alongside an active GWAS invocation.
//!
//! The shim is decomposed into three single-responsibility pieces:
//!
//! - [`MetaBlockObserver`] forwards lifecycle events onto an mpsc channel and
//!   harvests the worker thread's summary at run-complete. Owns no business
//!   logic.
//! - The internal worker thread owns timing accumulators and a [`MetaSink`]
//!   the streaming runner drives via lifecycle messages. The pivot,
//!   aggregator, filter, repository, and counters all live inside the sink.
//! - [`MetaWorkerDurations`] / [`MetaWorkerSummary`] track the
//!   streaming-specific timing telemetry emitted at thread join; replay mode
//!   does not populate these.
//!
//! The mpsc channel carries `Vec<AssociationResult>` (the streaming runner's
//! native batch shape, which is owned data); the worker converts each row to
//! a borrowed [`MetaInputRow`] on the recv-loop stack and passes the
//! resulting iterator straight into [`MetaSink::accept`]. `MetaInputRow`
//! never crosses a channel.

use std::error::Error;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::block_observer::BlockObserver;
use crate::entities::AssociationResult;
use crate::meta::clock::{system_clock, Clock};
use crate::meta::input_row::MetaInputRow;
use crate::meta::sink::{MetaCounters, MetaRunOutcome, MetaSink};

/// Terminal outcome of the meta worker thread.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum MetaWorkerTerminalStatus {
    #[default]
    Ok,
    Failed {
        error_message: String,
    },
    /// The sink's finalize or abort was cancelled: the run's cancel, not a
    /// meta failure.
    Cancelled,
}

/// Worker-side timing accumulators captured at thread join.
///
/// `worker_active` is the time the worker spent handling messages;
/// `recv_idle` is the time it spent blocked in `rx.recv()`. The
/// `first_results_at` / `worker_exit_at` instants anchor the wall-clock
/// window from the first non-empty `on_results` to worker thread exit.
/// `gwas_handoff_at` is set by the observer when `on_run_complete` is
/// invoked and the GWAS-side stops feeding results; together with
/// `worker_exit_at` it pins the post-GWAS drain window.
#[derive(Debug, Clone, Default)]
pub struct MetaWorkerDurations {
    pub worker_started_at: Option<Instant>,
    pub worker_active: Duration,
    pub recv_idle: Duration,
    pub first_results_at: Option<Instant>,
    pub worker_exit_at: Option<Instant>,
    pub gwas_handoff_at: Option<Instant>,
    /// Wall-clock the GWAS-side observer spent blocked in `send()` on the full
    /// bounded channel. Non-zero means the meta worker fell behind and
    /// backpressure throttled the GWAS compute thread. Since the production repo
    /// offloads write I/O to its own thread, sustained blocking points at
    /// aggregation compute (or a synchronous test sink), not disk speed.
    /// Stamped on the observer thread, folded into the summary at run-complete.
    pub send_blocked: Duration,
}

impl MetaWorkerDurations {
    /// Wall-clock seconds spanning `first_results_at -> worker_exit_at`.
    /// Returns `0.0` if the worker never received a non-empty batch.
    pub fn worker_window_seconds(&self) -> f64 {
        match (self.first_results_at, self.worker_exit_at) {
            (Some(start), Some(end)) => end.saturating_duration_since(start).as_secs_f64(),
            _ => 0.0,
        }
    }

    /// Wall-clock seconds the worker spent doing real work between
    /// `recv` calls (sum of per-message active windows). Mirrors the
    /// `worker_active` accumulator as a serializable scalar.
    pub fn worker_active_seconds(&self) -> f64 {
        self.worker_active.as_secs_f64()
    }

    /// Wall-clock seconds the worker spent blocked in `recv()`.
    pub fn recv_idle_seconds(&self) -> f64 {
        self.recv_idle.as_secs_f64()
    }

    /// Wall-clock seconds the GWAS-side observer spent blocked in `send()`
    /// due to bounded-channel backpressure.
    pub fn send_blocked_seconds(&self) -> f64 {
        self.send_blocked.as_secs_f64()
    }

    /// Wall-clock seconds from worker-thread start to first non-empty
    /// results batch.
    pub fn startup_to_first_results_seconds(&self) -> Option<f64> {
        match (self.worker_started_at, self.first_results_at) {
            (Some(start), Some(first)) => {
                Some(first.saturating_duration_since(start).as_secs_f64())
            }
            _ => None,
        }
    }

    /// Wall-clock seconds spanning worker-thread start to worker-thread exit.
    pub fn lifecycle_total_seconds(&self) -> Option<f64> {
        match (self.worker_started_at, self.worker_exit_at) {
            (Some(start), Some(end)) => Some(end.saturating_duration_since(start).as_secs_f64()),
            _ => None,
        }
    }

    /// Wall-clock seconds spanning `gwas_handoff_at -> worker_exit_at`.
    /// Returns `None` until both anchors are set; this lets the metadata
    /// writer encode the field as `null` rather than a fabricated zero
    /// when the observer was torn down before run-complete fired.
    pub fn post_gwas_drain_seconds(&self) -> Option<f64> {
        match (self.gwas_handoff_at, self.worker_exit_at) {
            (Some(start), Some(end)) => Some(end.saturating_duration_since(start).as_secs_f64()),
            _ => None,
        }
    }
}

/// Single value object the worker emits at thread join.
///
/// `MetaCounters` stays focused on run-end count telemetry while durations are
/// modeled as a sibling value object, so timing changes do not force counter
/// shape changes (and vice versa).
#[derive(Debug, Clone, Default)]
pub struct MetaWorkerSummary {
    pub counters: MetaCounters,
    pub durations: MetaWorkerDurations,
    pub terminal_status: MetaWorkerTerminalStatus,
}

impl MetaWorkerSummary {
    /// Project the streaming-specific summary onto the unified
    /// [`MetaRunOutcome`] shape both modes return to the metadata writer.
    pub fn into_outcome(self) -> MetaRunOutcome {
        let error_message = match self.terminal_status {
            MetaWorkerTerminalStatus::Ok => None,
            MetaWorkerTerminalStatus::Failed { error_message } => Some(error_message),
            MetaWorkerTerminalStatus::Cancelled => {
                Some(empiroar_core::cancel::Cancelled.to_string())
            }
        };
        MetaRunOutcome {
            counters: self.counters,
            durations: Some(self.durations),
            error_message,
        }
    }
}

/// The resume a run-failing inline meta error names.
pub(crate) enum ResumeRemedy {
    /// No resume can replay meta from this run's GWAS output.
    None,
    /// The GWAS output is not complete.
    FinishGwasAndMeta,
    /// The GWAS output is complete.
    FinishMeta,
}

/// The message of a run-failing inline meta error.
pub(crate) fn inline_meta_failure(error: impl std::fmt::Display, remedy: ResumeRemedy) -> String {
    let remedy = match remedy {
        ResumeRemedy::None => "",
        ResumeRemedy::FinishGwasAndMeta => {
            ". Resume with --write-mode append-skip-existing to finish GWAS and meta"
        }
        ResumeRemedy::FinishMeta => {
            ". GWAS output is complete; resume with --write-mode append-skip-existing to \
             finish meta"
        }
    };
    format!("inline meta-analysis failed: {error}{remedy}")
}

/// Lifecycle messages forwarded from the observer shim to the worker.
enum WorkerMsg {
    /// Per-cohort batch to pivot. Owned `Vec` because the GWAS runner reuses
    /// its own buffers between flushes; cloning is unavoidable here.
    Results(Vec<AssociationResult>),
    /// Block boundary; flush pivot through aggregator + sink.
    BlockComplete,
    /// Every cohort's GWAS partitions of `phenotype_ids` on `chrom` are
    /// published. Flush the pivot, publish their meta partitions, then
    /// reply. A worker that already failed replies with that failure.
    PublishPhenotypes {
        chrom: String,
        phenotype_ids: Vec<Arc<str>>,
        reply: mpsc::Sender<Result<(), PublishError>>,
    },
    /// The run finished. The worker finalizes the sink when the channel
    /// closes after this. A channel that closes without it, or a worker
    /// that failed, aborts the sink: committed partitions stay, the rest
    /// roll back.
    Finish,
}

/// Why the worker did not publish: the run was cancelled, or the worker
/// failed with this message.
type PublishError = Box<dyn Error + Send + Sync>;

/// Worker-side state. Owned by the worker thread; never escapes it.
struct WorkerState {
    sink: MetaSink,
    durations: MetaWorkerDurations,
    terminal_status: MetaWorkerTerminalStatus,
    clock: Arc<dyn Clock>,
}

impl WorkerState {
    /// The worker's failure while it handles messages. A cancel is only
    /// recorded once the sink ends, after the last message.
    fn failure(&self) -> Option<&str> {
        match &self.terminal_status {
            MetaWorkerTerminalStatus::Failed { error_message } => Some(error_message),
            MetaWorkerTerminalStatus::Ok | MetaWorkerTerminalStatus::Cancelled => None,
        }
    }

    fn has_terminal_failure(&self) -> bool {
        self.failure().is_some()
    }

    fn mark_failed_once(&mut self, error_message: String) {
        if !self.has_terminal_failure() {
            self.terminal_status = MetaWorkerTerminalStatus::Failed { error_message };
        }
    }

    /// Publish the meta partitions of `phenotype_ids` on `chrom`, unless the
    /// worker already failed. A failed publication is the worker's terminal
    /// failure; a cancel returns [`Cancelled`] and is left to the run's
    /// abort.
    ///
    /// [`Cancelled`]: empiroar_core::cancel::Cancelled
    fn publish(&mut self, chrom: &str, phenotype_ids: &[Arc<str>]) -> Result<(), PublishError> {
        if let Some(error_message) = self.failure() {
            return Err(error_message.into());
        }
        self.sink
            .publish_partitions(chrom, phenotype_ids)
            .map_err(|e| -> PublishError {
                if e.is::<empiroar_core::cancel::Cancelled>()
                    || empiroar_core::cancel::is_cancelled()
                {
                    return Box::new(empiroar_core::cancel::Cancelled);
                }
                let error_message = format!("publishing meta partitions on {chrom} failed: {e}");
                log::error!("meta worker: {}", error_message);
                self.mark_failed_once(error_message.clone());
                error_message.into()
            })
    }

    fn note_first_results(&mut self) {
        if self.durations.first_results_at.is_none() {
            self.durations.first_results_at = Some(self.clock.now());
        }
    }
}

/// Forwarding [`BlockObserver`] shim. Owns no business logic; routes events
/// to the worker thread through an mpsc channel.
pub struct MetaBlockObserver {
    sender: Mutex<Option<SyncSender<WorkerMsg>>>,
    worker: Mutex<Option<JoinHandle<MetaWorkerSummary>>>,
    summary: Mutex<Option<MetaWorkerSummary>>,
    /// Shared clock the observer uses to stamp the GWAS handoff anchor.
    /// Worker holds an independent clone so its recv-loop sampling stays
    /// uncoupled from observer-side timestamps.
    clock: Arc<dyn Clock>,
    /// Nanoseconds the observer thread spent blocked in `send()` on a full
    /// bounded channel. Accumulated across the run and folded into
    /// [`MetaWorkerDurations::send_blocked`] at run-complete. Atomic because
    /// `send` runs on the GWAS thread while the summary is read elsewhere.
    send_blocked_nanos: AtomicU64,
    /// Whether a failure names the `append-skip-existing` resume: only when
    /// that resume can replay meta from this run's GWAS output.
    resume_remedy: bool,
}

impl MetaBlockObserver {
    /// Spawn the worker thread with the system monotonic clock. Callers that
    /// need a deterministic clock for tests use [`Self::start_with_clock`].
    ///
    /// A new inline run recomputes the LRT width for every Firth row.
    pub fn start(sink: MetaSink) -> Result<Self, Box<dyn Error>> {
        Self::start_with_clock(sink, system_clock())
    }

    /// Same as [`Self::start`] but lets the caller inject a [`Clock`].
    /// Production code uses [`crate::meta::clock::SystemClock`]; tests use a
    /// stub.
    pub(crate) fn start_with_clock(
        sink: MetaSink,
        clock: Arc<dyn Clock>,
    ) -> Result<Self, Box<dyn Error>> {
        let worker_clock = clock.clone();
        // One block emits up to `n_cohorts` `Results` messages plus one
        // `BlockComplete`; doubling that lets one block sit in flight while the
        // worker drains the prior one. Capacity tracks cohort count from the
        // sink's own resolver, so the bound is derived, not a magic constant.
        let capacity = (sink.n_cohorts() + 1) * 2;
        let mut state = WorkerState {
            sink,
            durations: MetaWorkerDurations {
                worker_started_at: Some(worker_clock.now()),
                ..MetaWorkerDurations::default()
            },
            terminal_status: MetaWorkerTerminalStatus::Ok,
            clock: worker_clock,
        };

        let (tx, rx) = mpsc::sync_channel::<WorkerMsg>(capacity);
        let handle = std::thread::Builder::new()
            .name("empiroar-meta-worker".into())
            .spawn(move || {
                let mut last_recv_start = state.clock.now();
                let mut finish_requested = false;
                while let Ok(msg) = rx.recv() {
                    let recv_done = state.clock.now();
                    state.durations.recv_idle +=
                        recv_done.saturating_duration_since(last_recv_start);

                    match msg {
                        WorkerMsg::Finish => finish_requested = true,
                        WorkerMsg::PublishPhenotypes {
                            chrom,
                            phenotype_ids,
                            reply,
                        } => {
                            let _ = reply.send(state.publish(&chrom, &phenotype_ids));
                        }
                        _ if state.has_terminal_failure() => {}
                        WorkerMsg::Results(batch) => {
                            state.note_first_results();
                            // Convert `&AssociationResult` -> `MetaInputRow<'_>` on
                            // the recv-loop stack. Borrowed rows never escape this
                            // scope, so no lifetime extends into the channel or
                            // the sink across messages.
                            state
                                .sink
                                .accept(batch.iter().map(MetaInputRow::from_association));
                        }
                        WorkerMsg::BlockComplete => {
                            if let Err(e) = state.sink.flush_block() {
                                let error_message = format!("block flush failed: {e}");
                                log::error!("meta worker: {}", error_message);
                                state.mark_failed_once(error_message);
                            }
                        }
                    }

                    let work_done = state.clock.now();
                    state.durations.worker_active += work_done.saturating_duration_since(recv_done);
                    last_recv_start = work_done;
                }
                state.durations.worker_exit_at = Some(state.clock.now());
                let finalizes = finish_requested && !state.has_terminal_failure();
                let WorkerState {
                    sink,
                    durations,
                    mut terminal_status,
                    ..
                } = state;
                // Finalize only a finished run whose worker did not fail:
                // finalizing publishes every staged partition, including one
                // that is missing rows. Otherwise abort, which keeps only the
                // partitions already published and committed.
                let (ending, action) = if finalizes {
                    (sink.finalize(), "finalize")
                } else {
                    (sink.abort().map(|()| MetaCounters::default()), "abort")
                };
                let counters = ending.unwrap_or_else(|error| {
                    let cancelled = error.is::<empiroar_core::cancel::Cancelled>()
                        || empiroar_core::cancel::is_cancelled();
                    if !matches!(terminal_status, MetaWorkerTerminalStatus::Failed { .. }) {
                        terminal_status = if cancelled {
                            MetaWorkerTerminalStatus::Cancelled
                        } else {
                            let error_message = format!("meta sink {action} failed: {error}");
                            log::error!("meta worker: {}", error_message);
                            MetaWorkerTerminalStatus::Failed { error_message }
                        };
                    }
                    MetaCounters::default()
                });
                MetaWorkerSummary {
                    counters,
                    durations,
                    terminal_status,
                }
            })?;

        Ok(Self {
            sender: Mutex::new(Some(tx)),
            worker: Mutex::new(Some(handle)),
            summary: Mutex::new(None),
            clock,
            send_blocked_nanos: AtomicU64::new(0),
            resume_remedy: false,
        })
    }

    /// Name the `append-skip-existing` resume in a failure. Set only when
    /// that resume can replay meta from the run's GWAS output.
    pub(crate) fn with_resume_remedy(mut self) -> Self {
        self.resume_remedy = true;
        self
    }

    /// A run-failing meta error, with the resume that finishes the outputs
    /// when one can. `gwas_complete` says the GWAS output is finalized.
    fn failure(&self, error: impl std::fmt::Display, gwas_complete: bool) -> Box<dyn Error> {
        let remedy = match (self.resume_remedy, gwas_complete) {
            (false, _) => ResumeRemedy::None,
            (true, true) => ResumeRemedy::FinishMeta,
            (true, false) => ResumeRemedy::FinishGwasAndMeta,
        };
        inline_meta_failure(error, remedy).into()
    }

    /// Counters captured at run end. Returns `None` until `on_run_complete`
    /// has been called.
    pub fn counters(&self) -> Option<MetaCounters> {
        self.summary
            .lock()
            .unwrap()
            .as_ref()
            .map(|s| s.counters.clone())
    }

    /// Wall-clock seconds of the meta-analysis worker window: from the first
    /// non-empty `on_results` to worker thread exit. Returns `None` until
    /// `on_run_complete` has been called.
    pub fn duration_seconds(&self) -> Option<f64> {
        self.summary
            .lock()
            .unwrap()
            .as_ref()
            .map(|s| s.durations.worker_window_seconds())
    }

    /// Full run-end summary. Returns `None` until `on_run_complete` has been
    /// called.
    #[cfg(test)]
    pub(crate) fn summary(&self) -> Option<MetaWorkerSummary> {
        self.summary.lock().unwrap().clone()
    }

    /// Take the run-end summary as a [`MetaRunOutcome`]. Returns `None`
    /// until `on_run_complete` has been called; subsequent calls clone the
    /// stored summary.
    pub fn outcome(&self) -> Option<MetaRunOutcome> {
        self.summary
            .lock()
            .unwrap()
            .as_ref()
            .cloned()
            .map(MetaWorkerSummary::into_outcome)
    }

    fn send(&self, msg: WorkerMsg) -> Result<(), Box<dyn Error>> {
        if let Some(tx) = &*self.sender.lock().unwrap() {
            // Measure time blocked in the bounded-channel `send`. When the
            // worker keeps up this is ~0; sustained non-zero values mean
            // backpressure is throttling the GWAS compute thread. Uses the
            // real monotonic clock rather than the injected `Clock`: the
            // stubbed clock exists to pin the worker's deterministic sampling
            // sequence, and consuming its deltas on the observer thread would
            // corrupt that sequence.
            let start = Instant::now();
            let result = tx.send(msg);
            let blocked = start.elapsed();
            self.send_blocked_nanos
                .fetch_add(blocked.as_nanos() as u64, Ordering::Relaxed);
            result.map_err(|e| Box::<dyn Error>::from(e.to_string()))?;
        }
        Ok(())
    }

    /// Close the channel and join the worker, once. `None` when it was
    /// already joined.
    fn close_and_join(&self) -> Option<std::thread::Result<MetaWorkerSummary>> {
        self.sender.lock().unwrap().take();
        let handle = self.worker.lock().unwrap().take();
        handle.map(JoinHandle::join)
    }
}

impl BlockObserver for MetaBlockObserver {
    fn on_results(&self, results: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
        if results.is_empty() {
            return Ok(());
        }
        // Cloning is unavoidable here because the worker owns the data while
        // it pivots; the GWAS runner reuses its own buffers between flushes.
        self.send(WorkerMsg::Results(results.to_vec()))
    }

    fn on_block_complete(&self, _block_id: u64) -> Result<(), Box<dyn Error>> {
        self.send(WorkerMsg::BlockComplete)
    }

    /// Meta partitions publish at [`Self::on_phenotypes_published`]. A
    /// chromosome-wide compaction here would compact a partition before it
    /// is sealed, and its commit would then be skipped.
    fn on_chrom_complete(&self, _chrom: &str) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    /// Publish the meta partitions of `phenotype_ids` on `chrom` and wait
    /// for the worker. Every cohort's rows for them are in, so each is
    /// complete. A worker that failed, now or earlier, returns that error,
    /// which stops the run, naming the resume when one can finish it; a
    /// cancel stays [`Cancelled`](empiroar_core::cancel::Cancelled).
    fn on_phenotypes_published(
        &self,
        chrom: &str,
        phenotype_ids: &[Arc<str>],
    ) -> Result<(), Box<dyn Error>> {
        let (reply, replied) = mpsc::channel();
        self.send(WorkerMsg::PublishPhenotypes {
            chrom: chrom.to_string(),
            phenotype_ids: phenotype_ids.to_vec(),
            reply,
        })?;
        match replied.recv() {
            Ok(Ok(())) => Ok(()),
            Ok(Err(error)) if error.is::<empiroar_core::cancel::Cancelled>() => Err(error),
            Ok(Err(error)) => Err(self.failure(error, false)),
            Err(_) => Err("the meta worker exited before publishing its partitions".into()),
        }
    }

    /// Finalize the meta sink. A worker that failed, or a finalize that
    /// failed, fails the run: the meta output is incomplete. A finalize the
    /// run's cancel interrupted returns [`Cancelled`](empiroar_core::cancel::Cancelled). The runner
    /// calls this after the GWAS repository finalized, so the error says
    /// the GWAS output is complete and, when it can, names the resume that
    /// replays the missing meta partitions from it.
    fn on_run_complete(&self) -> Result<(), Box<dyn Error>> {
        // Stamp the GWAS handoff anchor BEFORE dropping the sender so the
        // post-drain window includes the worker's tail-flush latency.
        let handoff_at = self.clock.now();
        // A worker that already exited makes this send fail; the join
        // reports why.
        let _ = self.send(WorkerMsg::Finish);
        let send_blocked = Duration::from_nanos(self.send_blocked_nanos.load(Ordering::Relaxed));
        let Some(joined) = self.close_and_join() else {
            return Ok(());
        };
        let mut summary = joined.unwrap_or_else(|_| MetaWorkerSummary {
            terminal_status: MetaWorkerTerminalStatus::Failed {
                error_message: "meta worker thread panicked".to_string(),
            },
            ..MetaWorkerSummary::default()
        });
        summary.durations.gwas_handoff_at = Some(handoff_at);
        summary.durations.send_blocked = send_blocked;
        let ended: Result<(), Box<dyn Error>> = match &summary.terminal_status {
            MetaWorkerTerminalStatus::Ok => Ok(()),
            MetaWorkerTerminalStatus::Failed { error_message } => {
                Err(self.failure(error_message, true))
            }
            MetaWorkerTerminalStatus::Cancelled => Err(Box::new(empiroar_core::cancel::Cancelled)),
        };
        *self.summary.lock().unwrap() = Some(summary);
        ended
    }

    /// Abort the meta sink: partitions published at
    /// [`Self::on_phenotypes_published`] stay, the rest roll back. No
    /// outcome is recorded.
    fn on_run_failed(&self) {
        if let Some(Err(_)) = self.close_and_join() {
            log::error!("meta worker thread panicked");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::entities::{
        AssociationResult, BinaryContingencyTable, RegressionType, VariantPhenotypePair,
    };
    use crate::meta::aggregator::InverseVarianceFE;
    use crate::meta::cohort_resolver::CohortResolver;
    use crate::meta::result_record::MetaResult;
    use crate::meta::sink::MinCohortFilter;
    use crate::results_repo::ResultsRepository;

    /// In-memory `ResultsRepository<MetaResult>` for observer tests. Mirrors
    /// the recording sink in `crate::meta::sink::tests` but lives here too
    /// so the observer-side tests can assert reach-the-sink semantics
    /// without coupling to test-only items in another module.
    struct RecordingSink {
        batches: Mutex<Vec<Vec<MetaResult>>>,
        published: Mutex<Vec<String>>,
        finalized: Mutex<bool>,
        aborted: Mutex<bool>,
    }

    impl RecordingSink {
        fn new() -> Self {
            Self {
                batches: Mutex::new(Vec::new()),
                published: Mutex::new(Vec::new()),
                finalized: Mutex::new(false),
                aborted: Mutex::new(false),
            }
        }

        fn total_records(&self) -> usize {
            self.batches.lock().unwrap().iter().map(Vec::len).sum()
        }

        /// `(finalized, aborted)`.
        fn ended(&self) -> (bool, bool) {
            (
                *self.finalized.lock().unwrap(),
                *self.aborted.lock().unwrap(),
            )
        }
    }

    impl ResultsRepository<MetaResult> for RecordingSink {
        fn store_batch(&self, results: &[MetaResult]) -> Result<(), Box<dyn Error>> {
            self.batches.lock().unwrap().push(results.to_vec());
            Ok(())
        }

        fn on_partition_complete(&self, partition_key: &str) -> Result<(), Box<dyn Error>> {
            self.published
                .lock()
                .unwrap()
                .push(partition_key.to_string());
            Ok(())
        }

        fn finalize(&self) -> Result<(), Box<dyn Error>> {
            *self.finalized.lock().unwrap() = true;
            Ok(())
        }

        fn abort(&self) -> Result<(), Box<dyn Error>> {
            *self.aborted.lock().unwrap() = true;
            Ok(())
        }
    }

    /// Sink whose `store_batch` always errors, so the worker's `flush_block`
    /// fails. Records whether the worker finalized or aborted it.
    #[derive(Default)]
    struct FailingStoreSink {
        finalized: Mutex<bool>,
        aborted: Mutex<bool>,
    }

    impl ResultsRepository<MetaResult> for FailingStoreSink {
        fn store_batch(&self, _results: &[MetaResult]) -> Result<(), Box<dyn Error>> {
            Err("simulated store failure".into())
        }

        fn finalize(&self) -> Result<(), Box<dyn Error>> {
            *self.finalized.lock().unwrap() = true;
            Ok(())
        }

        fn abort(&self) -> Result<(), Box<dyn Error>> {
            *self.aborted.lock().unwrap() = true;
            Ok(())
        }
    }

    struct PanicSink;

    impl ResultsRepository<MetaResult> for PanicSink {
        fn store_batch(&self, _results: &[MetaResult]) -> Result<(), Box<dyn Error>> {
            panic!("simulated worker panic in store_batch")
        }

        fn finalize(&self) -> Result<(), Box<dyn Error>> {
            Ok(())
        }
    }

    /// Sink that sleeps in `store_batch` so the meta worker stalls while the
    /// observer keeps enqueuing messages, forcing the bounded channel to fill
    /// and `send()` to block. Used to prove backpressure is measured.
    struct SlowSink {
        delay: Duration,
    }

    impl ResultsRepository<MetaResult> for SlowSink {
        fn store_batch(&self, _results: &[MetaResult]) -> Result<(), Box<dyn Error>> {
            std::thread::sleep(self.delay);
            Ok(())
        }

        fn finalize(&self) -> Result<(), Box<dyn Error>> {
            Ok(())
        }
    }

    fn empty_table() -> BinaryContingencyTable {
        BinaryContingencyTable {
            n_alt_cases: 0,
            n_alt_controls: 0,
            n_ref_cases: 0,
            n_ref_controls: 0,
            n: 0,
            n_cases: 0,
            n_controls: 0,
            n_alt_alleles: 0,
            n_ref_alleles: 0,
            min_cell_count: 10,
            n_gt_missing: 0,
        }
    }

    fn make_ar(
        sample_set: &str,
        phenotype: &str,
        variant_id: &str,
        beta: Option<f32>,
        se: Option<f32>,
    ) -> AssociationResult {
        AssociationResult {
            variant_phenotype_pair: VariantPhenotypePair {
                variant_id: variant_id.to_string(),
                phenotype_id: Arc::from(phenotype),
            },
            sample_set_id: Arc::from(sample_set),
            chromosome: Arc::from(
                empiroar_core::chromosome::from_variant_id(variant_id)
                    .map(|c| c.into_owned())
                    .unwrap_or_else(|| "unknown".to_string()),
            ),
            position: empiroar_core::variant_id::extract_position(variant_id).unwrap_or(0),
            p_value: 0.5,
            score_p_value: None,
            firth_p_value: None,
            spa_p_value: None,
            fe_p_value: None,
            error_details: None,
            error_kind: None,
            result_status: crate::entities::ResultStatus::Ok,
            score_beta: None,
            firth_beta: None,
            score_odds_ratio: None,
            firth_odds_ratio: None,
            contingency_odds_ratio: None,
            beta,
            standard_error: se,
            chi_square: None,
            score_statistic: None,
            score_variance: None,
            regression_type: RegressionType::ScoreTest,
            table: empty_table(),
            forced_firth: None,
            forced_firth_attempted: None,
            genotype_recoded: None,
            reoriented: false,
            fisher_route: None,
            alleles: Some(Arc::new(
                empiroar_core::variant_alleles::VariantAlleles::new(Arc::from("A"), Arc::from("G")),
            )),
        }
    }

    fn build_observer(
        cohorts: &[&str],
        min: usize,
        require_all: bool,
        repo: Arc<dyn ResultsRepository<MetaResult>>,
    ) -> MetaBlockObserver {
        let names: Vec<String> = cohorts.iter().map(|s| s.to_string()).collect();
        let resolver = Arc::new(CohortResolver::new(names));
        let agg = Arc::new(InverseVarianceFE::new(resolver.clone()));
        let filter = MinCohortFilter {
            min_cohorts: min,
            require_all_cohorts: require_all,
            n_cohorts: resolver.len(),
        };
        let sink = MetaSink::new(
            agg,
            resolver,
            filter,
            repo,
            crate::meta::regression_allowlist::RegressionAllowlist::ALL,
        )
        .with_min_cohort_mcc(0);
        MetaBlockObserver::start(sink).expect("start observer")
    }

    #[test]
    fn observer_reaches_sink_through_mpsc_lifecycle() {
        let recorder = Arc::new(RecordingSink::new());
        let obs = build_observer(
            &["pop1", "pop2"],
            2,
            false,
            recorder.clone() as Arc<dyn ResultsRepository<MetaResult>>,
        );
        let block = vec![
            make_ar("pop1", "phe", "chr1:10:A:G", Some(0.1), Some(0.05)),
            make_ar("pop2", "phe", "chr1:10:A:G", Some(0.2), Some(0.05)),
        ];
        obs.on_results(&block).unwrap();
        obs.on_block_complete(0).unwrap();
        obs.on_chrom_complete("chr1").unwrap();
        obs.on_run_complete().unwrap();
        assert_eq!(obs.counters().unwrap().n_meta_records, 1);
        assert_eq!(recorder.total_records(), 1);
        assert!(*recorder.finalized.lock().unwrap());
    }

    /// One study, one converged Firth row carrying a curvature SE and a
    /// chi-square far above the floor. A new inline run pools the LRT width.
    #[test]
    fn one_study_inline_firth_meta_pools_the_lrt_width() {
        let beta = 0.3_f32;
        let curvature_se = 0.4_f32;
        let chi_square = 25.0_f64;
        let expected = (f64::from(beta) / chi_square.sqrt()) as f32;
        let recorder = Arc::new(RecordingSink::new());
        let resolver = Arc::new(CohortResolver::new(vec!["pop1".to_string()]));
        let sink = MetaSink::new(
            Arc::new(InverseVarianceFE::new(resolver.clone())),
            resolver,
            MinCohortFilter {
                min_cohorts: 1,
                require_all_cohorts: false,
                n_cohorts: 1,
            },
            recorder.clone() as Arc<dyn ResultsRepository<MetaResult>>,
            crate::meta::regression_allowlist::RegressionAllowlist::ALL,
        )
        .with_min_cohort_mcc(0);
        let obs = MetaBlockObserver::start(sink).expect("start observer");
        let mut row = make_ar("pop1", "phe", "chr1:10:A:G", Some(beta), Some(curvature_se));
        row.regression_type = RegressionType::FirthRegression;
        row.chi_square = Some(chi_square);
        obs.on_results(&[row]).unwrap();
        obs.on_block_complete(0).unwrap();
        obs.on_run_complete().unwrap();

        let records = recorder.batches.lock().unwrap().concat();
        assert_eq!(records.len(), 1);
        assert_eq!(obs.counters().unwrap().n_excluded_low_mcc, 0);
        let rel = (records[0].meta_se - expected).abs() / expected;
        assert!(rel < 1e-6, "meta_se {} vs {expected}", records[0].meta_se);
        // A one-study meta headline should agree with the GWAS LRT, not
        // with the p-value implied by the stored curvature width.
        let gwas_log_p = crate::firth::lrt_pvalue_one_df(chi_square).log10();
        let meta_log_p = records[0].meta_p_value.log10();
        assert!(
            (meta_log_p - gwas_log_p).abs() <= 1e-6 * gwas_log_p.abs(),
            "one-study meta log10(p) {meta_log_p} vs GWAS LRT {gwas_log_p}"
        );
        let counters = obs.counters().unwrap();
        assert_eq!(counters.n_firth_se_recomputed, 1);
    }

    fn both_cohorts(variant_id: &str) -> Vec<AssociationResult> {
        vec![
            make_ar("pop1", "phe", variant_id, Some(0.1), Some(0.05)),
            make_ar("pop2", "phe", variant_id, Some(0.2), Some(0.05)),
        ]
    }

    /// A failed block flush leaves the meta output missing rows. The run
    /// fails, and the sink is aborted rather than finalized, so no
    /// partition missing rows is published.
    #[test]
    fn a_failed_block_flush_fails_the_run_and_aborts_the_sink() {
        let repo = Arc::new(FailingStoreSink::default());
        let obs = build_observer(&["pop1", "pop2"], 2, false, repo.clone());

        obs.on_results(&both_cohorts("chr1:100:A:G")).unwrap();
        obs.on_block_complete(0).unwrap();
        let error = obs
            .on_run_complete()
            .expect_err("a failed meta worker fails the run")
            .to_string();
        assert!(error.contains("block flush failed"), "{error}");
        assert!(error.contains("simulated store failure"), "{error}");
        assert!(
            !error.contains("append-skip-existing"),
            "a run whose meta cannot be replayed names no resume: {error}"
        );
        assert_eq!(
            (
                *repo.finalized.lock().unwrap(),
                *repo.aborted.lock().unwrap()
            ),
            (false, true),
            "(finalized, aborted)"
        );
    }

    /// Publishing waits for the worker: the rows are stored and their
    /// partition published when it returns, and the worker keeps running
    /// for the next slice.
    #[test]
    fn publishing_phenotypes_waits_for_the_worker_and_keeps_it() {
        let recorder = Arc::new(RecordingSink::new());
        let obs = build_observer(&["pop1", "pop2"], 2, false, recorder.clone());
        obs.on_results(&both_cohorts("chr1:10:A:G")).unwrap();
        obs.on_block_complete(1).unwrap();
        obs.on_phenotypes_published("chr1", &[Arc::from("phe")])
            .unwrap();
        assert_eq!(recorder.total_records(), 1);
        assert_eq!(
            recorder.published.lock().unwrap().as_slice(),
            ["phenotype_id=phe/chrom=chr1"]
        );
        assert!(obs.summary().is_none(), "the worker is not joined");
        obs.on_run_complete().unwrap();
        assert_eq!(recorder.ended(), (true, false), "(finalized, aborted)");
    }

    /// A run whose resume can replay meta names that resume: mid-scan,
    /// where GWAS is not complete, and at run end, where it is.
    #[test]
    fn a_resumable_run_names_the_resume_in_its_meta_failure() {
        let failing = || {
            let obs = build_observer(
                &["pop1", "pop2"],
                2,
                false,
                Arc::new(FailingStoreSink::default()),
            )
            .with_resume_remedy();
            obs.on_results(&both_cohorts("chr1:10:A:G")).unwrap();
            obs.on_block_complete(1).unwrap();
            obs
        };
        let mid_scan = failing()
            .on_phenotypes_published("chr1", &[Arc::from("phe")])
            .expect_err("a failed worker")
            .to_string();
        assert!(
            mid_scan.starts_with("inline meta-analysis failed: "),
            "{mid_scan}"
        );
        assert!(
            mid_scan
                .ends_with("Resume with --write-mode append-skip-existing to finish GWAS and meta"),
            "{mid_scan}"
        );
        let at_end = failing()
            .on_run_complete()
            .expect_err("a failed worker")
            .to_string();
        assert!(
            at_end.ends_with(
                "GWAS output is complete; resume with --write-mode append-skip-existing to \
                 finish meta"
            ),
            "{at_end}"
        );
    }

    /// A worker that failed refuses every later publication with its
    /// error, so the run stops before it scans the next slice.
    #[test]
    fn a_failed_worker_refuses_to_publish() {
        let repo = Arc::new(FailingStoreSink::default());
        let obs = build_observer(&["pop1", "pop2"], 2, false, repo.clone());
        obs.on_results(&both_cohorts("chr1:10:A:G")).unwrap();
        obs.on_block_complete(1).unwrap();
        for _ in 0..2 {
            let error = obs
                .on_phenotypes_published("chr1", &[Arc::from("phe")])
                .expect_err("a failed worker publishes nothing")
                .to_string();
            assert!(error.contains("simulated store failure"), "{error}");
        }
        assert!(obs.summary().is_none(), "the worker is not joined");
        obs.on_run_failed();
        assert_eq!(
            (
                *repo.finalized.lock().unwrap(),
                *repo.aborted.lock().unwrap()
            ),
            (false, true),
            "(finalized, aborted)"
        );
    }

    /// A failed run aborts the meta repository, which keeps only what was
    /// published, and records no outcome.
    #[test]
    fn a_failed_run_aborts_the_meta_repository_instead_of_finalizing() {
        let recorder = Arc::new(RecordingSink::new());
        let obs = build_observer(&["pop1", "pop2"], 2, false, recorder.clone());
        obs.on_results(&both_cohorts("chr1:10:A:G")).unwrap();
        obs.on_block_complete(1).unwrap();
        obs.on_run_failed();
        assert_eq!(recorder.ended(), (false, true), "(finalized, aborted)");
        assert!(obs.outcome().is_none());
        obs.on_run_complete()
            .expect("a joined worker has nothing left to finalize");
        assert_eq!(recorder.ended(), (false, true), "(finalized, aborted)");
    }

    /// `on_run_failed` after a completed run, as when another observer's
    /// `on_run_complete` failed, leaves the finalized sink alone.
    #[test]
    fn a_failed_run_after_completion_does_not_abort() {
        let recorder = Arc::new(RecordingSink::new());
        let obs = build_observer(&["pop1", "pop2"], 2, false, recorder.clone());
        obs.on_results(&both_cohorts("chr1:10:A:G")).unwrap();
        obs.on_block_complete(1).unwrap();
        obs.on_run_complete().unwrap();
        obs.on_run_failed();
        assert_eq!(recorder.ended(), (true, false), "(finalized, aborted)");
        assert!(obs.outcome().is_some());
    }

    /// Sink whose publication is cancelled.
    struct CancelledPublication;

    impl ResultsRepository<MetaResult> for CancelledPublication {
        fn store_batch(&self, _: &[MetaResult]) -> Result<(), Box<dyn Error>> {
            Ok(())
        }

        fn on_partition_complete(&self, _: &str) -> Result<(), Box<dyn Error>> {
            Err(Box::new(empiroar_core::cancel::Cancelled))
        }

        fn finalize(&self) -> Result<(), Box<dyn Error>> {
            Ok(())
        }
    }

    /// A cancel during publication reaches the runner as `Cancelled`, so its
    /// abort runs, and does not mark the worker failed.
    #[test]
    fn a_cancelled_publication_stays_typed() {
        let obs = build_observer(&["pop1", "pop2"], 2, false, Arc::new(CancelledPublication));
        obs.on_results(&both_cohorts("chr1:10:A:G")).unwrap();
        obs.on_block_complete(1).unwrap();
        let error = obs
            .on_phenotypes_published("chr1", &[Arc::from("phe")])
            .expect_err("a cancelled publication");
        assert!(error.is::<empiroar_core::cancel::Cancelled>(), "{error}");
        obs.on_run_complete()
            .expect("a cancelled publication is not a worker failure");
    }

    /// Sink whose finalize is cancelled.
    struct CancelledFinalize;

    impl ResultsRepository<MetaResult> for CancelledFinalize {
        fn store_batch(&self, _: &[MetaResult]) -> Result<(), Box<dyn Error>> {
            Ok(())
        }

        fn finalize(&self) -> Result<(), Box<dyn Error>> {
            Err(Box::new(empiroar_core::cancel::Cancelled))
        }
    }

    /// A finalize the run's cancel interrupted reaches the runner as
    /// `Cancelled`, not as a meta failure.
    #[test]
    fn a_cancelled_finalize_stays_typed() {
        let obs = build_observer(&["pop1", "pop2"], 2, false, Arc::new(CancelledFinalize))
            .with_resume_remedy();
        obs.on_results(&both_cohorts("chr1:10:A:G")).unwrap();
        obs.on_block_complete(1).unwrap();
        let error = obs
            .on_run_complete()
            .expect_err("a cancelled finalize ends the run");
        assert!(error.is::<empiroar_core::cancel::Cancelled>(), "{error}");
        assert_eq!(
            obs.summary().unwrap().terminal_status,
            MetaWorkerTerminalStatus::Cancelled
        );
    }

    /// An observer dropped without either end, as when a runner panics,
    /// aborts its sink rather than finalizing it.
    #[test]
    fn a_dropped_observer_aborts_its_sink() {
        let recorder = Arc::new(RecordingSink::new());
        let obs = build_observer(&["pop1", "pop2"], 2, false, recorder.clone());
        obs.on_results(&both_cohorts("chr1:10:A:G")).unwrap();
        obs.on_block_complete(1).unwrap();
        let worker = obs.worker.lock().unwrap().take().unwrap();
        drop(obs);
        worker.join().expect("the worker ends");
        assert_eq!(recorder.ended(), (false, true), "(finalized, aborted)");
    }

    #[test]
    fn bounded_channel_backpressure_is_measured_when_worker_lags() {
        // A slow sink stalls the worker on every block flush; the observer
        // enqueues far more messages than the bounded-channel capacity, so
        // `send()` must block and accumulate `send_blocked`.
        let slow = Arc::new(SlowSink {
            delay: Duration::from_millis(5),
        });
        let obs = build_observer(
            &["pop1", "pop2"],
            2,
            false,
            slow as Arc<dyn ResultsRepository<MetaResult>>,
        );

        // Capacity is (n_cohorts + 1) * 2 = 6; push many more messages than
        // that while the worker is stalled in store_batch.
        for i in 0..40u32 {
            let vid = format!("chr1:{}:A:G", (i + 1) * 10);
            let block = vec![
                make_ar("pop1", "phe", &vid, Some(0.1), Some(0.05)),
                make_ar("pop2", "phe", &vid, Some(0.2), Some(0.05)),
            ];
            obs.on_results(&block).unwrap();
            obs.on_block_complete(i as u64).unwrap();
        }
        obs.on_run_complete().unwrap();

        let summary = obs.summary().expect("summary captured at run-complete");
        assert!(
            summary.durations.send_blocked > Duration::ZERO,
            "backpressure must accumulate send_blocked when the worker lags; got {:?}",
            summary.durations.send_blocked
        );
        // All work still completes: one meta record per distinct variant.
        assert_eq!(summary.counters.n_meta_records, 40);
    }

    #[test]
    fn captures_meta_duration_after_run_complete() {
        let recorder = Arc::new(RecordingSink::new());
        let obs = build_observer(
            &["pop1", "pop2"],
            2,
            false,
            recorder as Arc<dyn ResultsRepository<MetaResult>>,
        );
        let block = vec![
            make_ar("pop1", "phe", "chr1:10:A:G", Some(0.1), Some(0.05)),
            make_ar("pop2", "phe", "chr1:10:A:G", Some(0.2), Some(0.05)),
        ];
        obs.on_results(&block).unwrap();
        obs.on_block_complete(0).unwrap();
        obs.on_run_complete().unwrap();
        assert!(obs.duration_seconds().is_some());
        assert!(obs.duration_seconds().unwrap() >= 0.0);
    }

    #[test]
    fn worker_summary_carries_counters_and_durations() {
        let recorder = Arc::new(RecordingSink::new());
        let obs = build_observer(
            &["pop1", "pop2"],
            2,
            false,
            recorder as Arc<dyn ResultsRepository<MetaResult>>,
        );
        let block = vec![
            make_ar("pop1", "phe", "chr1:10:A:G", Some(0.1), Some(0.05)),
            make_ar("pop2", "phe", "chr1:10:A:G", Some(0.2), Some(0.05)),
        ];
        obs.on_results(&block).unwrap();
        obs.on_block_complete(0).unwrap();
        obs.on_run_complete().unwrap();
        let summary = obs.summary().expect("summary captured at run-complete");
        assert_eq!(summary.counters.n_meta_records, 1);
        assert!(summary.durations.first_results_at.is_some());
        assert!(summary.durations.worker_exit_at.is_some());
        assert!(summary.durations.worker_active > Duration::ZERO);
    }

    #[test]
    fn outcome_projects_summary_to_unified_shape() {
        let recorder = Arc::new(RecordingSink::new());
        let obs = build_observer(
            &["pop1", "pop2"],
            2,
            false,
            recorder as Arc<dyn ResultsRepository<MetaResult>>,
        );
        let block = vec![
            make_ar("pop1", "phe", "chr1:10:A:G", Some(0.1), Some(0.05)),
            make_ar("pop2", "phe", "chr1:10:A:G", Some(0.2), Some(0.05)),
        ];
        obs.on_results(&block).unwrap();
        obs.on_block_complete(0).unwrap();
        obs.on_run_complete().unwrap();
        let outcome = obs.outcome().expect("outcome captured at run-complete");
        assert_eq!(outcome.counters.n_meta_records, 1);
        assert!(outcome.durations.is_some(), "streaming populates durations");
        assert!(outcome.error_message.is_none());
    }

    #[test]
    fn injected_clock_pins_worker_window_seconds() {
        use crate::meta::clock::test_support::StubClock;
        let names = vec!["pop1".to_string(), "pop2".to_string()];
        let resolver = Arc::new(CohortResolver::new(names));
        let agg = Arc::new(InverseVarianceFE::new(resolver.clone()));
        let filter = MinCohortFilter {
            min_cohorts: 2,
            require_all_cohorts: false,
            n_cohorts: resolver.len(),
        };
        let recorder = Arc::new(RecordingSink::new());
        let sink = MetaSink::new(
            agg,
            resolver,
            filter,
            recorder.clone() as Arc<dyn ResultsRepository<MetaResult>>,
            crate::meta::regression_allowlist::RegressionAllowlist::ALL,
        )
        .with_min_cohort_mcc(0);
        // The recv loop samples the clock for `last_recv_start`, then
        // `recv_done` and `work_done` per message, plus once more for
        // `worker_exit_at`. The observer also samples once for `first_results_at`
        // and once for `gwas_handoff_at`. Pad enough deltas for any
        // interleaving the runtime picks.
        let clock = Arc::new(StubClock::new(vec![
            Duration::from_millis(0),  // worker_started_at
            Duration::from_millis(0),  // last_recv_start
            Duration::from_millis(10), // recv_done for Results
            Duration::from_millis(0),  // first_results_at
            Duration::from_millis(20), // work_done for Results
            Duration::from_millis(5),  // recv_done for BlockComplete
            Duration::from_millis(30), // work_done for BlockComplete
            Duration::from_millis(7),  // worker_exit_at
            Duration::from_millis(0),  // gwas_handoff_at
            Duration::from_millis(0),  // pad
        ]));
        let obs = MetaBlockObserver::start_with_clock(sink, clock).expect("start observer");
        let block = vec![
            make_ar("pop1", "phe", "chr1:10:A:G", Some(0.1), Some(0.05)),
            make_ar("pop2", "phe", "chr1:10:A:G", Some(0.2), Some(0.05)),
        ];
        obs.on_results(&block).unwrap();
        obs.on_block_complete(0).unwrap();
        obs.on_run_complete().unwrap();
        let summary = obs.summary().unwrap();
        let window = summary.durations.worker_window_seconds();
        assert!(
            window > 0.0,
            "worker_window must be positive when clock advances: got {}",
            window
        );
    }

    /// GWAS rows of `pop2` at or past position 300 are refused, so a run
    /// over [`chr1_then_two_chr2_blocks`] fails inside chr2's second block,
    /// after chr2's first block reached meta from both cohorts.
    struct RefusesLateChr2Pop2;

    impl ResultsRepository<AssociationResult> for RefusesLateChr2Pop2 {
        fn store_batch(&self, results: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
            match results.iter().find(|row| {
                &*row.chromosome == "chr2" && &*row.sample_set_id == "pop2" && row.position >= 300
            }) {
                Some(row) => Err(format!(
                    "simulated GWAS store failure at {}",
                    row.variant_phenotype_pair.variant_id
                )
                .into()),
                None => Ok(()),
            }
        }

        fn finalize(&self) -> Result<(), Box<dyn Error>> {
            Ok(())
        }
    }

    /// A quantitative run over two 20-sample sets: chr1 at positions 100
    /// and 200 in one block, then chr2 at 100 to 400 in two blocks.
    fn chr1_then_two_chr2_blocks(dir: &std::path::Path) -> crate::run::GwasConfig {
        use empiroar_core::genetic_utils::ETXRoaringGenotype;
        use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;

        let mut config = crate::test_support::two_row_group_gwas_config(dir);
        let sample_ids: Vec<String> = (0..40u32).map(|i| format!("S{i}")).collect();
        let loci = [
            ("chr1", 100u32),
            ("chr1", 200),
            ("chr2", 100),
            ("chr2", 200),
        ]
        .into_iter()
        .chain([("chr2", 300), ("chr2", 400)]);
        let genotypes: Vec<ETXRoaringGenotype> = loci
            .enumerate()
            .map(|(i, (chrom, position))| {
                let mut genotype = ETXRoaringGenotype::new(format!("{chrom}:{position}:A:G"));
                for sample in 0..40u32 {
                    match sample % (3 + i as u32) {
                        0 => genotype.encoded_homs.add(sample),
                        1 => genotype.hets.add(sample),
                        _ => {}
                    }
                }
                genotype
            })
            .collect();
        let dataset = dir.join("two-chromosomes.roar");
        ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids.clone())
            .output_path(dataset.to_str().unwrap())
            .description("chr1 then two chr2 blocks")
            .rows_per_batch(1)
            .batches_per_file(2)
            .threads(1)
            .build()
            .expect("build fixture dataset");
        config.genetic_data_path = dataset.to_string_lossy().into_owned();
        config.chromosomes = Vec::new();
        config.cli_sample_sets = ["pop1", "pop2"]
            .into_iter()
            .zip(sample_ids.chunks(20))
            .map(|(name, ids)| {
                let path = dir.join(format!("{name}.txt"));
                std::fs::write(&path, ids.join("\n")).unwrap();
                format!("{name}={}", path.display())
            })
            .collect();
        config
    }

    fn parquet_files(root: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut found = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|ext| ext == "parquet") {
                    found.push(path.strip_prefix(root).unwrap().to_path_buf());
                }
            }
        }
        found.sort();
        found
    }

    /// A GWAS store that fails inside chr2, after chr2's first block reached
    /// meta, leaves no meta partition for chr2: the failed run aborts the
    /// meta sink instead of finalizing it. chr1's meta partition, published
    /// and committed when the scan left chr1, stays.
    #[test]
    fn a_failing_gwas_store_leaves_no_meta_partition_for_its_chromosome() {
        let temp = tempfile::tempdir().unwrap();
        let config = chr1_then_two_chr2_blocks(temp.path());
        let mut runner = crate::run::prepare_gwas_pipeline(
            config.clone(),
            crate::run::SharedRunHandles::default(),
            None,
            None,
            config.write_mode,
        )
        .expect("fixture prepares")
        .into_run()
        .expect("a fresh output root is not skipped")
        .streaming_runner
        .with_results_repository(Box::new(RefusesLateChr2Pop2));
        let staging = temp.path().join("meta-staging");
        let meta_out = temp.path().join("meta");
        let resolver = Arc::new(CohortResolver::new(vec![
            "pop1".to_string(),
            "pop2".to_string(),
        ]));
        let sink = crate::meta::MetaSinkBuilder::new(
            staging.to_str().unwrap(),
            "meta-stage",
            "meta-run",
            meta_out.to_str().unwrap(),
            Arc::new(empiroar_storage::LocalStorageBackend::new()),
            resolver,
        )
        .min_cohort_mcc(0)
        .commit_partitions()
        .build()
        .expect("meta sink");
        let observer = Arc::new(MetaBlockObserver::start(sink).expect("start observer"));
        runner.add_block_observer(observer.clone());

        let error = runner.run().expect_err("the GWAS store fails").to_string();
        assert!(
            error.contains("simulated GWAS store failure at chr2:300"),
            "{error}"
        );
        assert_eq!(parquet_files(&staging), Vec::<std::path::PathBuf>::new());
        assert_eq!(
            parquet_files(&meta_out),
            [std::path::PathBuf::from(
                "phenotype_id=qt/chrom=chr1/meta-run-part-001.parquet"
            )]
        );
    }

    #[test]
    fn on_run_complete_fails_when_the_worker_panics() {
        let obs = build_observer(&["pop1", "pop2"], 2, false, Arc::new(PanicSink));
        obs.on_results(&both_cohorts("chr1:10:A:G")).unwrap();
        obs.on_block_complete(0).unwrap();
        let error = obs
            .on_run_complete()
            .expect_err("a worker panic fails the run")
            .to_string();
        assert!(error.contains("panicked"), "{error}");
        let summary = obs.summary().expect("summary captured at run-complete");
        match summary.terminal_status {
            MetaWorkerTerminalStatus::Failed { error_message } => {
                assert!(
                    error_message.contains("panicked"),
                    "unexpected error message: {error_message}"
                );
            }
            other => panic!("expected failed terminal status when worker panics: {other:?}"),
        }
    }
}
