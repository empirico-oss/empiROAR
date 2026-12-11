//! Background staging writer and detached queue reclamation.
//!
//! The writer thread is the only producer of staged parquet files. Cancellation
//! hands the remaining channel to a reclamation thread so operational joins do
//! not wait on payload destructors.

use std::error::Error;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use arrow::datatypes::Schema;
use log::{debug, error};
use parquet::arrow::ArrowWriter;

use empiroar_core::cancel;

use crate::record::ArrowResultRecord;

use super::finalize::StagingFinalizeProfile;

/// Pass-through [`Write`] that records total bytes forwarded (for metrics
/// without buffering the full file). Byte accounting is only read to emit an
/// OTEL metric, so the counter exists only under the `otel` feature.
pub(super) struct CountingWriter<W> {
    inner: W,
    #[cfg(feature = "otel")]
    bytes: u64,
}

impl<W: Write> CountingWriter<W> {
    pub(super) fn new(inner: W) -> Self {
        Self {
            inner,
            #[cfg(feature = "otel")]
            bytes: 0,
        }
    }
}

impl<W: Write> Write for CountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        #[cfg(feature = "otel")]
        {
            self.bytes += n as u64;
        }
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Request to write a batch of results to local staging.
pub(super) struct WriteRequest<T> {
    pub(super) staging_path: PathBuf,
    pub(super) results: Vec<T>,
    /// Accepted-write ticket. The publisher records it after the `.tmp`
    /// rename so a later write finishing first cannot satisfy a wait for
    /// this one.
    pub(super) ticket: u64,
}

pub(super) enum WriterMessage<T> {
    Write(WriteRequest<T>),
    Cancel,
}

#[derive(Default)]
pub(super) struct CancellationState {
    explicit: AtomicBool,
}

impl CancellationState {
    pub(super) fn request(&self) {
        self.explicit.store(true, Ordering::Relaxed);
    }

    pub(super) fn is_cancelled(&self) -> bool {
        self.explicit.load(Ordering::Relaxed) || cancel::is_cancelled()
    }
}

#[derive(Default)]
pub(super) struct QueueReclamation {
    pending: Mutex<usize>,
}

struct ReclamationTicket {
    tracker: Arc<QueueReclamation>,
}

impl Drop for ReclamationTicket {
    fn drop(&mut self) {
        let mut pending = self
            .tracker
            .pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *pending -= 1;
    }
}

impl QueueReclamation {
    pub(super) fn hand_off<T: Send + 'static>(
        self: &Arc<Self>,
        name: &str,
        first: Option<T>,
        receiver: Receiver<T>,
    ) {
        *self.pending.lock().unwrap() += 1;
        let tracker = self.clone();
        let ticket = ReclamationTicket {
            tracker: tracker.clone(),
        };
        let spawn_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            thread::Builder::new()
                .name(name.to_string())
                .spawn(move || {
                    let _ticket = ticket;
                    if let Some(value) = first {
                        tracker.drop_payload(value);
                    }
                    while let Ok(value) = receiver.recv() {
                        tracker.drop_payload(value);
                    }
                })
        }));
        match spawn_result {
            Ok(Ok(_handle)) => {}
            Ok(Err(error)) => error!(
                "Queue reclamation failure: failed to spawn thread '{}': {}",
                name, error
            ),
            Err(_) => error!(
                "Queue reclamation failure: thread '{}' panicked while spawning",
                name
            ),
        }
    }

    fn drop_payload<T>(&self, value: T) {
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(value))).is_err() {
            error!("Queue reclamation failure: queued payload destructor panicked");
        }
    }

    pub(super) fn pending(&self) -> usize {
        *self.pending.lock().unwrap()
    }
}

/// One shared queue and the threads that drain it.
///
/// `store_batch` sends on `tx`. Shutdown drops that sender, then joins every
/// handle, so a pool drains the same way a single writer thread does: no
/// staged file is still open when compaction or cleanup starts.
///
/// A size of one is a single writer thread, the historical shape. A larger
/// pool adds a dispatcher that is the only reader of the shared receiver, so
/// cancellation can move that receiver to reclamation without racing another
/// `recv`. Workers then block on private inboxes.
pub(super) struct WriterPool<T> {
    tx: Mutex<Option<Sender<WriterMessage<T>>>>,
    handles: Mutex<Vec<JoinHandle<()>>>,
    /// Set by the dispatcher as it exits. Cancel waits on this instead of
    /// joining the dispatcher, because the dispatcher may be inside
    /// `hand_off` while a reclamation thread drops the queue. Joining it
    /// would wait on those destructors, which cancel must not do.
    dispatcher_stopped: Arc<AtomicBool>,
}

impl<T> WriterPool<T> {
    pub(super) fn new(
        tx: Sender<WriterMessage<T>>,
        handles: Vec<JoinHandle<()>>,
        dispatcher_stopped: Arc<AtomicBool>,
    ) -> Self {
        Self {
            tx: Mutex::new(Some(tx)),
            handles: Mutex::new(handles),
            dispatcher_stopped,
        }
    }

    /// Send one write. Holds the sender lock only for the send, so concurrent
    /// `store_batch` callers serialize on the channel handoff and not on the
    /// parquet encode.
    pub(super) fn send(&self, message: WriterMessage<T>) -> Result<(), Box<dyn Error>> {
        let tx_guard = self
            .tx
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(tx) = tx_guard.as_ref() else {
            return Err("Writer channel already closed".into());
        };
        tx.send(message)
            .map_err(|e| Box::<dyn Error>::from(e.to_string()))
    }

    /// Ask the dispatcher to stop the pool without writing queued batches.
    ///
    /// The dispatcher, not a worker, owns the shared receiver. On `Cancel` it
    /// hands that receiver to reclamation and closes every worker inbox.
    /// This waits until that hand-off has been *issued*, not until the
    /// reclamation thread finishes dropping payloads. [`Self::shutdown`] then
    /// joins writers that are no longer holding the queue.
    pub(super) fn request_cancel(&self) {
        let tx_guard = self
            .tx
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(tx) = tx_guard.as_ref() {
            let _ = tx.send(WriterMessage::Cancel);
        }
        drop(tx_guard);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !self.dispatcher_stopped.load(Ordering::Acquire) {
            if std::time::Instant::now() >= deadline {
                debug!("staging writer dispatcher did not stop before cancel wait elapsed");
                break;
            }
            thread::yield_now();
        }
    }

    /// Drop the sender and join every writer. Idempotent.
    ///
    /// Dropping the sender is the drain edge: each loop exits on `recv` error
    /// once the queue is empty. A panic on any thread is recorded unless the
    /// repository is already cancelling, matching the single-thread path.
    pub(super) fn shutdown(
        &self,
        cancelled: &CancellationState,
        writer_error: &Mutex<Option<String>>,
    ) -> f64 {
        let start = std::time::Instant::now();
        {
            let mut tx_guard = self
                .tx
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if tx_guard.take().is_some() {
                debug!("Dropped writer channel sender");
            }
        }
        let mut handles = self
            .handles
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for handle in handles.drain(..) {
            debug!("Waiting for writer thread to complete...");
            match handle.join() {
                Ok(()) => debug!("Writer thread completed successfully"),
                Err(payload) => {
                    error!("Writer thread panicked: {:?}", payload);
                    if !cancelled.is_cancelled() {
                        record_writer_error(
                            writer_error,
                            format!("Writer thread panicked: {payload:?}"),
                        );
                    }
                }
            }
        }
        start.elapsed().as_secs_f64()
    }
}

/// Spawn `pool_size` writers on one queue.
///
/// Zero is clamped to one. A size of one is the historical writer: that
/// thread is the only reader of the shared receiver, so cancel can hand the
/// receiver to reclamation exactly as before. A larger pool adds one
/// dispatcher that owns the shared receiver and fans writes onto private
/// inboxes, which is what lets cancellation hand the remainder off without a
/// second thread blocked in `recv` on the same receiver.
///
/// Batch numbers are still assigned by the caller before the send, so file
/// names stay `batch-{num}-{process_id}.parquet` at every pool size.
pub(super) fn spawn_writer_pool<T: ArrowResultRecord + Clone + Send + 'static>(
    pool_size: usize,
    _staging_dir: PathBuf,
    schema: Arc<Schema>,
    profile: Arc<Mutex<StagingFinalizeProfile>>,
    cancelled: Arc<CancellationState>,
    reclamation: Arc<QueueReclamation>,
    writer_error: Arc<Mutex<Option<String>>>,
) -> WriterPool<T> {
    let pool_size = pool_size.max(1);
    let (tx, rx) = std::sync::mpsc::channel::<WriterMessage<T>>();
    if pool_size == 1 {
        return spawn_single_writer(
            tx,
            rx,
            schema,
            profile,
            cancelled,
            reclamation,
            writer_error,
        );
    }
    let mut inboxes = Vec::with_capacity(pool_size);
    let mut inbox_txs = Vec::with_capacity(pool_size);
    for _ in 0..pool_size {
        let (inbox_tx, inbox_rx) = std::sync::mpsc::channel::<WriterMessage<T>>();
        inbox_txs.push(inbox_tx);
        inboxes.push(inbox_rx);
    }
    let inbox_txs = Arc::new(Mutex::new(inbox_txs));

    let dispatcher_stopped = Arc::new(AtomicBool::new(false));
    let dispatcher_cancelled = Arc::clone(&cancelled);
    let dispatcher_reclamation = Arc::clone(&reclamation);
    let dispatcher_inboxes = Arc::clone(&inbox_txs);
    let dispatcher_stopped_flag = Arc::clone(&dispatcher_stopped);
    let dispatcher_profile = Arc::clone(&profile);
    let dispatcher_writer_error = Arc::clone(&writer_error);
    #[cfg(feature = "otel")]
    let dispatcher_otel_cx = empiroar_runtime::otel_capture_context!();
    #[cfg(feature = "otel")]
    let dispatcher_parent = tracing::Span::current();
    let dispatcher = thread::Builder::new()
        .name("staging-writer-dispatch".into())
        .spawn(move || {
            #[cfg(feature = "otel")]
            let _entered = dispatcher_parent.enter();
            #[cfg(feature = "otel")]
            let _otel_ctx_guard = empiroar_runtime::telemetry::attach_context(&dispatcher_otel_cx);
            dispatch_writes(
                rx,
                dispatcher_inboxes,
                dispatcher_cancelled,
                dispatcher_reclamation,
                dispatcher_stopped_flag,
                dispatcher_profile,
                dispatcher_writer_error,
            );
        })
        .expect("failed to spawn staging writer dispatcher");

    let mut handles = Vec::with_capacity(pool_size + 1);
    handles.push(dispatcher);
    for (worker_idx, inbox_rx) in inboxes.into_iter().enumerate() {
        let schema = Arc::clone(&schema);
        let profile = Arc::clone(&profile);
        let cancelled = Arc::clone(&cancelled);
        let writer_error = Arc::clone(&writer_error);

        #[cfg(feature = "otel")]
        let otel_cx = empiroar_runtime::otel_capture_context!();
        #[cfg(feature = "otel")]
        let tracing_parent = tracing::Span::current();

        let handle = thread::Builder::new()
            .name(format!("staging-writer-{worker_idx}"))
            .spawn(move || {
                #[cfg(feature = "otel")]
                let _entered = tracing_parent.enter();
                #[cfg(feature = "otel")]
                let _otel_ctx_guard = empiroar_runtime::telemetry::attach_context(&otel_cx);
                pooled_writer_loop(inbox_rx, schema, profile, cancelled, writer_error);
            })
            .expect("failed to spawn staging writer thread");
        handles.push(handle);
    }
    WriterPool::new(tx, handles, dispatcher_stopped)
}

/// The size-1 pool. One thread owns the receiver, so cancel hands that
/// receiver to reclamation from the writer loop itself. No dispatcher.
fn spawn_single_writer<T: ArrowResultRecord + Clone + Send + 'static>(
    tx: Sender<WriterMessage<T>>,
    rx: Receiver<WriterMessage<T>>,
    schema: Arc<Schema>,
    profile: Arc<Mutex<StagingFinalizeProfile>>,
    cancelled: Arc<CancellationState>,
    reclamation: Arc<QueueReclamation>,
    writer_error: Arc<Mutex<Option<String>>>,
) -> WriterPool<T> {
    // Already stopped: there is no dispatcher for `request_cancel` to wait on.
    // The writer loop itself hands the queue off and then exits, and
    // `shutdown_writer` joins that thread.
    let dispatcher_stopped = Arc::new(AtomicBool::new(true));
    #[cfg(feature = "otel")]
    let otel_cx = empiroar_runtime::otel_capture_context!();
    #[cfg(feature = "otel")]
    let tracing_parent = tracing::Span::current();
    let handle = thread::Builder::new()
        .name("staging-writer-0".into())
        .spawn(move || {
            #[cfg(feature = "otel")]
            let _entered = tracing_parent.enter();
            #[cfg(feature = "otel")]
            let _otel_ctx_guard = empiroar_runtime::telemetry::attach_context(&otel_cx);
            background_writer_loop(rx, schema, profile, cancelled, reclamation, writer_error);
        })
        .expect("failed to spawn staging writer thread");
    WriterPool::new(tx, vec![handle], dispatcher_stopped)
}

/// Fan one shared queue onto per-worker inboxes.
///
/// Round-robin is enough: each message is one staged file, and disjoint
/// partitions have no order constraint across files. Cancellation takes the
/// receiver out of this loop and hands it to reclamation, then drops the
/// inbox senders so every writer exits without writing the remainder.
fn dispatch_writes<T: Send + 'static>(
    rx: Receiver<WriterMessage<T>>,
    inbox_txs: Arc<Mutex<Vec<Sender<WriterMessage<T>>>>>,
    cancelled: Arc<CancellationState>,
    reclamation: Arc<QueueReclamation>,
    dispatcher_stopped: Arc<AtomicBool>,
    profile: Arc<Mutex<StagingFinalizeProfile>>,
    writer_error: Arc<Mutex<Option<String>>>,
) {
    let mut next = 0usize;
    let mut receiver = Some(rx);
    let mut reclaim: Option<WriterMessage<T>> = None;
    let mut hand_off = false;
    while let Some(rx) = receiver.as_ref() {
        if cancelled.is_cancelled() {
            hand_off = true;
            break;
        }
        match rx.recv() {
            Ok(WriterMessage::Cancel) => {
                hand_off = true;
                break;
            }
            Ok(message) if cancelled.is_cancelled() => {
                reclaim = Some(message);
                hand_off = true;
                break;
            }
            Ok(WriterMessage::Write(request)) => {
                let guard = inbox_txs
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if guard.is_empty() {
                    retire_dropped_write(request.ticket, &profile, &writer_error);
                    break;
                }
                let idx = next % guard.len();
                next = next.wrapping_add(1);
                let ticket = request.ticket;
                if guard[idx].send(WriterMessage::Write(request)).is_err() {
                    // The inbox sender is closed, so this worker will not
                    // publish. Retire the ticket before leaving, or
                    // `on_partition_complete` polls the hole until the
                    // partition wait bound.
                    retire_dropped_write(ticket, &profile, &writer_error);
                    break;
                }
            }
            Err(_) => break,
        }
    }
    // Close the inboxes before publishing the stop flag. `request_cancel`
    // waits on that flag and then joins the writers; if an inbox sender were
    // still alive, a writer blocked in `recv` would not have exited yet.
    inbox_txs
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clear();
    // Publish the stop before the hand-off. `hand_off` only spawns; the flag
    // is what `request_cancel` waits on, and it must not wait for the
    // reclamation thread to drop the queue.
    dispatcher_stopped.store(true, Ordering::Release);
    if hand_off {
        if let Some(rx) = receiver.take() {
            reclamation.hand_off("staging-write-reclaimer", reclaim, rx);
        }
    }
}

/// One pooled writer. Its inbox sender is owned by the dispatcher, which
/// drops it on cancel and on a normal drain. This loop therefore never hands
/// a receiver to reclamation: the shared queue is the dispatcher's.
fn pooled_writer_loop<T: ArrowResultRecord + Clone + Send + 'static>(
    rx: Receiver<WriterMessage<T>>,
    schema: Arc<Schema>,
    profile: Arc<Mutex<StagingFinalizeProfile>>,
    cancelled: Arc<CancellationState>,
    writer_error: Arc<Mutex<Option<String>>>,
) {
    debug!("Background writer thread started");
    loop {
        if cancelled.is_cancelled() {
            break;
        }
        let Ok(WriterMessage::Write(request)) = rx.recv() else {
            break;
        };
        if cancelled.is_cancelled() {
            break;
        }
        write_one(&request, &schema, &profile, &writer_error);
    }
    debug!("Background writer thread exiting");
}

/// Background writer loop for the size-1 pool.
///
/// This thread is the only reader of the shared receiver, so cancellation
/// hands that receiver to reclamation and returns without dropping the
/// remainder. The `.tmp` rename inside [`write_batch_to_local`] is unchanged:
/// a compaction scan of `*.parquet` cannot observe a 0-byte file.
pub(super) fn background_writer_loop<T: ArrowResultRecord + Clone + Send + 'static>(
    rx: Receiver<WriterMessage<T>>,
    schema: Arc<Schema>,
    profile: Arc<Mutex<StagingFinalizeProfile>>,
    cancelled: Arc<CancellationState>,
    reclamation: Arc<QueueReclamation>,
    writer_error: Arc<Mutex<Option<String>>>,
) {
    debug!("Background writer thread started");

    loop {
        if cancelled.is_cancelled() {
            // This thread owns the receiver, so it can hand the remainder to
            // reclamation and return without dropping those payloads itself.
            reclamation.hand_off("staging-write-reclaimer", None, rx);
            break;
        }
        let request = match rx.recv() {
            Ok(WriterMessage::Cancel) => {
                reclamation.hand_off("staging-write-reclaimer", None, rx);
                break;
            }
            Ok(message) if cancelled.is_cancelled() => {
                reclamation.hand_off("staging-write-reclaimer", Some(message), rx);
                break;
            }
            Ok(WriterMessage::Write(request)) => request,
            Err(_) => break,
        };
        write_one(&request, &schema, &profile, &writer_error);
    }

    debug!("Background writer thread exiting");
}

fn write_one<T: ArrowResultRecord + Clone + Send + 'static>(
    request: &WriteRequest<T>,
    schema: &Schema,
    profile: &Mutex<StagingFinalizeProfile>,
    writer_error: &Mutex<Option<String>>,
) {
    if let Some(parent) = request.staging_path.parent() {
        if let Err(e) = fs::create_dir_all(parent) {
            error!("Failed to create staging directory {:?}: {}", parent, e);
            record_writer_error(
                writer_error,
                format!("Failed to create staging directory {parent:?}: {e}"),
            );
            // The ticket was accepted before enqueue. Returning here never
            // publishes, so retire it the same way a failed send does.
            // Otherwise this partition's wait stays open until the bound.
            retire_unpublished_ticket(profile, request.ticket);
            return;
        }
    }

    if let Err(e) = write_batch_to_local(&request.results, &request.staging_path, schema) {
        error!("Failed to write batch to {:?}: {}", request.staging_path, e);
        record_writer_error(
            writer_error,
            format!("Failed to write batch to {:?}: {e}", request.staging_path),
        );
        retire_unpublished_ticket(profile, request.ticket);
        return;
    }
    // Counted on the success path only, so the ratio against rows reflects
    // files that actually exist on disk.
    if let Ok(mut p) = profile.lock() {
        p.staged_files_written += 1;
        p.staged_rows_written += request.results.len() as u64;
        p.note_published(request.ticket);
    }
    debug!(
        "Wrote {} results to {:?}",
        request.results.len(),
        request.staging_path
    );
}

/// A dispatcher dropped a `Write` because an inbox was closed or empty.
///
/// The ticket was accepted before enqueue and no file will exist. Record
/// the drop so a later wait returns the writer error instead of sitting
/// on the hole, and retire the ticket the same way a failed encode does.
fn retire_dropped_write(
    ticket: u64,
    profile: &Mutex<StagingFinalizeProfile>,
    writer_error: &Mutex<Option<String>>,
) {
    record_writer_error(
        writer_error,
        format!("staging writer inbox closed before ticket {ticket} was published"),
    );
    retire_unpublished_ticket(profile, ticket);
}

/// Close a ticket that will never rename. Matches the failed-send path in
/// `store_batch`: the ticket was taken, no file exists, and a later wait
/// must not sit on the hole.
fn retire_unpublished_ticket(profile: &Mutex<StagingFinalizeProfile>, ticket: u64) {
    let mut recorded = profile
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    recorded.note_retired(ticket);
}

/// Keep the first writer-thread failure. Later batches still log; they do
/// not replace the error `finalize` will return.
pub(super) fn record_writer_error(slot: &Mutex<Option<String>>, message: String) {
    let mut guard = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if guard.is_none() {
        *guard = Some(message);
    }
}

/// Write a batch of results to a local parquet file.
#[cfg_attr(
    feature = "otel",
    tracing::instrument(skip_all, name = "staging_results_repo.write_batch_to_local")
)]
pub(super) fn write_batch_to_local<T: ArrowResultRecord>(
    results: &[T],
    path: &Path,
    schema: &Schema,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    if results.is_empty() {
        return Ok(());
    }

    // Materialize through the record type's own Arrow surface so staging
    // writes and direct writes stay byte-compatible across record kinds.
    let record_batch = T::populate_record_batch(results, schema)?;

    let props = super::compaction::staging_writer_props(&record_batch.schema());

    // Publish by rename. `File::create(path)` makes a 0-byte `.parquet`
    // visible before the footer lands, and `compact_partition` lists
    // `*.parquet` without waiting — that is `EOF("Parquet file too small")`.
    // A `.tmp` sibling is ignored by that scan; rename is the happens-after
    // edge that makes a complete file appear.
    let tmp_path = {
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".tmp");
        PathBuf::from(tmp)
    };
    let write_result = (|| -> Result<(), Box<dyn Error + Send + Sync>> {
        let file = fs::File::create(&tmp_path)?;
        let mut counting = CountingWriter::new(file);
        {
            let mut writer =
                ArrowWriter::try_new(&mut counting, record_batch.schema(), Some(props))?;
            writer.write(&record_batch)?;
            writer.close()?;
        }
        #[cfg(feature = "otel")]
        empiroar_runtime::telemetry::record_results_parquet_bytes_written(counting.bytes);
        Ok(())
    })();
    if let Err(e) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    fs::rename(&tmp_path, path)?;

    Ok(())
}
