//! Partition compaction coordinator.
//!
//! Dispatches per-partition compaction jobs to a bounded worker pool while
//! enforcing a single-writer-per-partition invariant. The state machine
//! guarantees that at most one worker is ever active for a given partition
//! key, even under bursty / duplicate / overlapping submissions, so
//! concurrent writes to the same final object (e.g. GCS `data.parquet`) can
//! never happen.
//!
//! Within a single partition, ordering is preserved because compaction work
//! is funnelled through a single executor closure (`compact_partition`),
//! which itself merges existing-final and sorted-by-filename staging files
//! deterministically. Parallelism is therefore *across* partitions only.

use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use empiroar_core::cancel::CANCELLED_MESSAGE;
use log::{debug, error};

use super::{CancellationState, CompactionRequest, QueueReclamation};

enum CoordinatorMessage {
    Compact(CompactionRequest),
    Cancel,
}

/// Closure invoked by a worker for a single partition.
pub(super) type CompactionFn = Arc<dyn Fn(&str) -> Result<(), CompactionError> + Send + Sync>;

pub(super) enum CompactionError {
    Cancelled,
    Failed(String),
}

/// Per-partition state: at most one worker is active per key, with a single
/// pending-rerun bit to coalesce overlapping submissions while a worker is
/// already running.
#[derive(Debug, Clone, Copy, Default)]
struct PartitionState {
    active: bool,
    pending_rerun: bool,
}

/// Shared state for outstanding work tracking. The counter is the single
/// source of truth for "how much work has been submitted but not yet
/// completed", enabling deterministic `wait_idle` semantics.
type Outstanding = Arc<(Mutex<usize>, Condvar)>;
type JobReceiver = Arc<Mutex<Option<Receiver<String>>>>;

/// Coordinator that fans submitted compaction requests out to a bounded pool
/// of workers, deduplicating by partition key.
///
/// The per-partition state map lives inside the router and worker threads via
/// shared `Arc` handles; the coordinator struct itself only holds the
/// lifecycle handles plus the outstanding-work counter that drives
/// `wait_idle`.
pub(super) struct PartitionCompactionCoordinator {
    request_tx: Mutex<Option<Sender<CoordinatorMessage>>>,
    router_handle: Mutex<Option<JoinHandle<()>>>,
    worker_handles: Mutex<Vec<JoinHandle<()>>>,
    job_rx: JobReceiver,
    outstanding: Outstanding,
    cancelled: Arc<CancellationState>,
    reclamation: Arc<QueueReclamation>,
}

impl PartitionCompactionCoordinator {
    /// Construct a coordinator with `num_workers` workers.
    ///
    /// `completed` and `failed` are shared registries owned by the caller so
    /// the rest of the repository can read result state without holding a
    /// reference to the coordinator.
    ///
    /// `num_workers` is clamped to at least 1 internally so callers don't
    /// need to enforce the same invariant; this is the single source of
    /// truth for the minimum pool size.
    ///
    /// Workers run `compaction_fn` for each scheduled partition. `cancelled`
    /// shares the repository's stop request, and `reclamation` owns disposal
    /// of queued requests after cancellation.
    pub(super) fn new_with_cancellation(
        num_workers: usize,
        completed: Arc<Mutex<HashSet<String>>>,
        failed: Arc<Mutex<HashMap<String, String>>>,
        compaction_fn: CompactionFn,
        cancelled: Arc<CancellationState>,
        reclamation: Arc<QueueReclamation>,
    ) -> Self {
        let num_workers = num_workers.max(1);
        debug!(
            "Compaction coordinator pool size: {} worker(s)",
            num_workers
        );

        let (request_tx, request_rx) = mpsc::channel::<CoordinatorMessage>();
        let (job_tx, job_rx) = mpsc::channel::<String>();
        let job_rx = Arc::new(Mutex::new(Some(job_rx)));
        let state: Arc<Mutex<HashMap<String, PartitionState>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let outstanding: Outstanding = Arc::new((Mutex::new(0usize), Condvar::new()));
        let router_handle = Self::spawn_router(
            request_rx,
            state.clone(),
            job_tx.clone(),
            outstanding.clone(),
            cancelled.clone(),
            reclamation.clone(),
        );

        let worker_handles = Self::spawn_workers(
            num_workers,
            job_rx.clone(),
            state,
            outstanding.clone(),
            completed,
            failed,
            compaction_fn,
            cancelled.clone(),
        );

        // Drop the local job_tx clone so workers exit as soon as the router exits
        // (the router holds the only remaining live sender for the job channel).
        drop(job_tx);

        Self {
            request_tx: Mutex::new(Some(request_tx)),
            router_handle: Mutex::new(Some(router_handle)),
            worker_handles: Mutex::new(worker_handles),
            job_rx,
            outstanding,
            cancelled,
            reclamation,
        }
    }

    /// Submit a chromosome-grouped compaction request. Returns Err if the
    /// coordinator has already been shut down.
    pub(super) fn submit(&self, request: CompactionRequest) -> Result<(), String> {
        let tx_guard = self.request_tx.lock().unwrap();
        if cancellation_requested(&self.cancelled) {
            return Err(CANCELLED_MESSAGE.into());
        }
        let tx = match tx_guard.as_ref() {
            Some(tx) => tx,
            None => return Err("coordinator already shut down".into()),
        };
        // Increment outstanding before sending so wait_idle never returns
        // prematurely between submit() and router pickup.
        increment_outstanding(&self.outstanding);
        if let Err(e) = tx.send(CoordinatorMessage::Compact(request)) {
            decrement_outstanding(&self.outstanding);
            return Err(e.to_string());
        }
        Ok(())
    }

    /// Block until all submitted work has been processed.
    pub(super) fn wait_idle(&self) -> bool {
        let (lock, cvar) = &*self.outstanding;
        let mut g = lock.lock().unwrap();
        while *g > 0 {
            if cancellation_requested(&self.cancelled) {
                return false;
            }
            g = cvar
                .wait_timeout(g, std::time::Duration::from_millis(10))
                .unwrap()
                .0;
        }
        true
    }

    /// Shut the coordinator down: stop accepting submissions, drain the
    /// in-flight queue, and join all background threads. Idempotent.
    pub(super) fn shutdown(&self) {
        // Drop the public sender so the router exits after draining requests.
        let dropped = {
            let mut tx_guard = self.request_tx.lock().unwrap();
            tx_guard.take().is_some()
        };
        if !dropped {
            return;
        }
        debug!("compaction coordinator: dropped request channel sender");

        if let Some(handle) = self.router_handle.lock().unwrap().take() {
            if let Err(e) = handle.join() {
                error!("compaction router thread panicked: {:?}", e);
            }
        }

        // Wait for workers to finish any jobs the router dispatched.
        let drained = self.wait_idle();
        if !drained {
            self.cancelled.request();
            self.hand_off_queued_jobs();
        }

        // Workers exit when they observe the job channel has no senders.
        let mut workers = self.worker_handles.lock().unwrap();
        for h in workers.drain(..) {
            if let Err(e) = h.join() {
                error!("compaction worker thread panicked: {:?}", e);
            }
        }
        if !drained {
            clear_outstanding(&self.outstanding);
        }
    }

    /// Stop accepting work, discard queued jobs, and join the currently active
    /// compactions after they return from their current atomic operation.
    pub(super) fn cancel(&self) {
        self.cancelled.request();
        let dropped = {
            let mut tx_guard = self.request_tx.lock().unwrap();
            if let Some(tx) = tx_guard.as_ref() {
                let _ = tx.send(CoordinatorMessage::Cancel);
            }
            tx_guard.take().is_some()
        };
        if !dropped {
            return;
        }

        if let Some(handle) = self.router_handle.lock().unwrap().take() {
            if let Err(e) = handle.join() {
                error!(
                    "compaction router thread panicked during cancellation: {:?}",
                    e
                );
            }
        }
        self.hand_off_queued_jobs();

        let mut workers = self.worker_handles.lock().unwrap();
        for handle in workers.drain(..) {
            if let Err(e) = handle.join() {
                error!(
                    "compaction worker thread panicked during cancellation: {:?}",
                    e
                );
            }
        }
        clear_outstanding(&self.outstanding);
    }

    fn hand_off_queued_jobs(&self) {
        if let Some(receiver) = self.job_rx.lock().unwrap().take() {
            self.reclamation
                .hand_off("compaction-job-reclaimer", None, receiver);
        }
    }

    fn spawn_router(
        request_rx: Receiver<CoordinatorMessage>,
        state: Arc<Mutex<HashMap<String, PartitionState>>>,
        job_tx: Sender<String>,
        outstanding: Outstanding,
        cancelled: Arc<CancellationState>,
        reclamation: Arc<QueueReclamation>,
    ) -> JoinHandle<()> {
        #[cfg(feature = "otel")]
        let otel_cx = empiroar_runtime::otel_capture_context!();
        #[cfg(feature = "otel")]
        let tracing_parent = tracing::Span::current();

        thread::Builder::new()
            .name("compaction-router".into())
            .spawn(move || {
                #[cfg(feature = "otel")]
                let _entered = tracing_parent.enter();
                #[cfg(feature = "otel")]
                let _otel_ctx_guard = empiroar_runtime::telemetry::attach_context(&otel_cx);
                Self::run_router(
                    request_rx,
                    state,
                    job_tx,
                    outstanding,
                    cancelled,
                    reclamation,
                );
            })
            .expect("failed to spawn compaction-router thread")
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_workers(
        num_workers: usize,
        job_rx: JobReceiver,
        state: Arc<Mutex<HashMap<String, PartitionState>>>,
        outstanding: Outstanding,
        completed: Arc<Mutex<HashSet<String>>>,
        failed: Arc<Mutex<HashMap<String, String>>>,
        compaction_fn: CompactionFn,
        cancelled: Arc<CancellationState>,
    ) -> Vec<JoinHandle<()>> {
        let mut handles = Vec::with_capacity(num_workers);
        for worker_idx in 0..num_workers {
            let worker_rx = job_rx.clone();
            let worker_state = state.clone();
            let worker_outstanding = outstanding.clone();
            let worker_completed = completed.clone();
            let worker_failed = failed.clone();
            let worker_fn = compaction_fn.clone();
            let worker_cancelled = cancelled.clone();

            #[cfg(feature = "otel")]
            let otel_cx = empiroar_runtime::otel_capture_context!();
            #[cfg(feature = "otel")]
            let tracing_parent = tracing::Span::current();

            let handle = thread::Builder::new()
                .name(format!("compaction-worker-{}", worker_idx))
                .spawn(move || {
                    #[cfg(feature = "otel")]
                    let _entered = tracing_parent.enter();
                    #[cfg(feature = "otel")]
                    let _otel_ctx_guard = empiroar_runtime::telemetry::attach_context(&otel_cx);
                    Self::run_worker(
                        worker_rx,
                        worker_state,
                        worker_outstanding,
                        worker_completed,
                        worker_failed,
                        worker_fn,
                        worker_cancelled,
                    );
                })
                .expect("failed to spawn compaction-worker thread");
            handles.push(handle);
        }
        handles
    }

    fn run_router(
        rx: Receiver<CoordinatorMessage>,
        state: Arc<Mutex<HashMap<String, PartitionState>>>,
        job_tx: Sender<String>,
        outstanding: Outstanding,
        cancelled: Arc<CancellationState>,
        reclamation: Arc<QueueReclamation>,
    ) {
        debug!("compaction router thread started");
        loop {
            if cancellation_requested(&cancelled) {
                reclamation.hand_off("compaction-request-reclaimer", None, rx);
                break;
            }
            let request = match rx.recv() {
                Ok(CoordinatorMessage::Cancel) => {
                    reclamation.hand_off("compaction-request-reclaimer", None, rx);
                    break;
                }
                Ok(message @ CoordinatorMessage::Compact(_))
                    if cancellation_requested(&cancelled) =>
                {
                    reclamation.hand_off("compaction-request-reclaimer", Some(message), rx);
                    break;
                }
                Ok(CoordinatorMessage::Compact(request)) => request,
                Err(_) => break,
            };
            for partition_key in &request.partition_keys {
                if cancellation_requested(&cancelled) {
                    break;
                }
                Self::dispatch_or_mark_pending(partition_key, &state, &job_tx, &outstanding);
            }
            // The request itself is fully routed; release the +1 from submit().
            decrement_outstanding(&outstanding);
        }
        debug!("compaction router thread exiting");
    }

    fn dispatch_or_mark_pending(
        partition_key: &str,
        state: &Arc<Mutex<HashMap<String, PartitionState>>>,
        job_tx: &Sender<String>,
        outstanding: &Outstanding,
    ) {
        let should_send = {
            let mut state_map = state.lock().unwrap();
            let entry = state_map.entry(partition_key.to_string()).or_default();
            if entry.active {
                entry.pending_rerun = true;
                false
            } else {
                entry.active = true;
                true
            }
        };
        if !should_send {
            return;
        }
        // Account for the new dispatch so wait_idle covers the worker run.
        increment_outstanding(outstanding);
        if let Err(e) = job_tx.send(partition_key.to_string()) {
            error!(
                "compaction job channel send failed for '{}': {}",
                partition_key, e
            );
            // Revert state and outstanding so callers don't deadlock on wait_idle.
            {
                let mut state_map = state.lock().unwrap();
                if let Some(s) = state_map.get_mut(partition_key) {
                    s.active = false;
                    s.pending_rerun = false;
                }
            }
            decrement_outstanding(outstanding);
        }
    }

    fn run_worker(
        rx: JobReceiver,
        state: Arc<Mutex<HashMap<String, PartitionState>>>,
        outstanding: Outstanding,
        completed: Arc<Mutex<HashSet<String>>>,
        failed: Arc<Mutex<HashMap<String, String>>>,
        compaction_fn: CompactionFn,
        cancelled: Arc<CancellationState>,
    ) {
        debug!("compaction worker thread started");
        while let Some(mut current) = recv_next_job(&rx) {
            if cancellation_requested(&cancelled) {
                break;
            }
            // Drain pending reruns inline so a single worker stays attached to
            // the partition until no further submissions are outstanding for it.
            // This preserves the single-writer-per-partition invariant and
            // avoids cross-worker handoff for the same key.
            loop {
                Self::execute_one(&compaction_fn, &current, &completed, &failed);
                if cancellation_requested(&cancelled) {
                    break;
                }
                match Self::reconcile_after_run(&state, &current) {
                    NextAction::Rerun(key) => current = key,
                    NextAction::Done => break,
                }
            }
            decrement_outstanding(&outstanding);
            if cancellation_requested(&cancelled) {
                break;
            }
        }
        debug!("compaction worker thread exiting");
    }

    fn execute_one(
        compaction_fn: &CompactionFn,
        partition_key: &str,
        completed: &Arc<Mutex<HashSet<String>>>,
        failed: &Arc<Mutex<HashMap<String, String>>>,
    ) {
        match compaction_fn(partition_key) {
            Ok(()) => {
                debug!("compaction succeeded for '{}'", partition_key);
                completed.lock().unwrap().insert(partition_key.to_string());
                failed.lock().unwrap().remove(partition_key);
            }
            Err(CompactionError::Cancelled) => {}
            Err(CompactionError::Failed(e)) => {
                error!("compaction failed for '{}': {}", partition_key, e);
                failed.lock().unwrap().insert(partition_key.to_string(), e);
            }
        }
    }

    fn reconcile_after_run(
        state: &Arc<Mutex<HashMap<String, PartitionState>>>,
        partition_key: &str,
    ) -> NextAction {
        let mut state_map = state.lock().unwrap();
        let entry = state_map.entry(partition_key.to_string()).or_default();
        if entry.pending_rerun {
            entry.pending_rerun = false;
            NextAction::Rerun(partition_key.to_string())
        } else {
            // Remove the now-idle entry to keep the state map bounded.
            state_map.remove(partition_key);
            NextAction::Done
        }
    }
}

impl Drop for PartitionCompactionCoordinator {
    fn drop(&mut self) {
        self.shutdown();
    }
}

enum NextAction {
    Rerun(String),
    Done,
}

fn recv_next_job(rx: &JobReceiver) -> Option<String> {
    let guard = rx.lock().unwrap();
    guard.as_ref()?.recv().ok()
}

fn increment_outstanding(outstanding: &Outstanding) {
    let (lock, _) = &**outstanding;
    let mut g = lock.lock().unwrap();
    *g += 1;
}

fn decrement_outstanding(outstanding: &Outstanding) {
    let (lock, cvar) = &**outstanding;
    let mut g = lock.lock().unwrap();
    if *g > 0 {
        *g -= 1;
    }
    if *g == 0 {
        cvar.notify_all();
    }
}

fn clear_outstanding(outstanding: &Outstanding) {
    let (lock, cvar) = &**outstanding;
    *lock.lock().unwrap() = 0;
    cvar.notify_all();
}

fn cancellation_requested(state: &CancellationState) -> bool {
    state.is_cancelled()
}
