//! Numbered cloud log segments.
//!
//! A bucket cannot append, so while a cloud run is open its log is uploaded as
//! `logs/{object}.d/part-NNNNNN.log`. One thread, not the storage runtime,
//! uploads the complete lines past its cursor every [`UploadSchedule::interval`],
//! or sooner once [`UploadSchedule::max_segment_bytes`] is waiting. `finish`
//! joins that thread before it publishes one `.log` and deletes the parts. A
//! cancelled run uploads its tail as one more part and does not publish. A hard
//! kill leaves the parts already uploaded.
//!
//! Policy: 45 s or 8 MiB, whichever comes first. A tick reads only new bytes and
//! cuts at the last complete newline. A failed put retries the same part number.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, RecvTimeoutError};
#[cfg(test)]
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use empiroar_storage::create_storage_backend;
#[cfg(test)]
use empiroar_storage::{InMemoryStorageBackend, StorageBackend};

use super::{warn_logging, RunLogOutcome, RunLogSink, Shutdown};

#[path = "segments_upload.rs"]
pub(super) mod segments_upload;
#[path = "segments_writer.rs"]
pub(super) mod segments_writer;

use segments_upload::{upload_until_stopped, Uploader};
use segments_writer::{spool_len, SegmentWriter, UploadSchedule};

/// Outcome of opening a cloud sink. A refusal is console-only; it does not
/// fail the analysis.
pub(super) enum CloudOpen {
    Ready {
        spool: PathBuf,
        sink: Box<dyn RunLogSink>,
    },
    Refused(String),
}

/// Cloud sink whose storage the session tests can inspect. Production opens
/// through [`cloud_sink`]; this exists so a cancel finish can be checked for
/// the `run cancelled:` part without a live bucket.
#[cfg(test)]
pub(super) struct InspectableCloud {
    sink: Option<CloudSegments>,
    storage: Arc<InMemoryStorageBackend>,
    object_name: String,
    output_root: String,
}

#[cfg(test)]
impl InspectableCloud {
    pub(super) fn start(output_root: &str, object_name: &str, spool: PathBuf) -> Self {
        let storage = Arc::new(InMemoryStorageBackend::new());
        let schedule = UploadSchedule {
            interval: Duration::from_secs(3600),
            poll: Duration::from_secs(3600),
            ..UploadSchedule::default()
        };
        let writer = SegmentWriter::new(
            storage.clone(),
            output_root,
            object_name.to_string(),
            &schedule,
        );
        let sink = CloudSegments::start(writer, spool, schedule).expect("inspectable cloud sink");
        Self {
            sink: Some(sink),
            storage,
            object_name: object_name.to_string(),
            output_root: output_root.trim_end_matches('/').to_string(),
        }
    }

    pub(super) fn part_bytes(&self, part: u32) -> Option<Vec<u8>> {
        let path = format!(
            "{}/logs/{}.d/part-{part:06}.log",
            self.output_root, self.object_name
        );
        self.storage.read_file(&path).ok()
    }

    pub(super) fn published(&self) -> Option<Vec<u8>> {
        let path = format!("{}/logs/{}", self.output_root, self.object_name);
        self.storage.read_file(&path).ok()
    }

    pub(super) fn take_sink(&mut self) -> Box<dyn RunLogSink> {
        Box::new(self.sink.take().expect("inspectable sink"))
    }
}

/// Open the cloud sink for `object_name`, or refuse when this run id already
/// has parts. The numbering is not resumed.
///
/// The storage client is created here, on the session thread, through the
/// checked storage owner, consuming the policy the composition root
/// accepted — the run log never selects or installs a policy behind the
/// process's back. A missing acceptance is refused by name and the session
/// falls back to console-only: the run itself never fails on the log's
/// account. The uploader thread only calls that client; it is not the
/// storage runtime.
pub(super) fn cloud_sink(output_root: &str, object_name: &str) -> CloudOpen {
    // After the client exists and before the uploader starts. Tests stall
    // here to prove a second open cannot pass the slot while this call holds
    // `Reserved`. Production installs no hook.
    notify_cloud_sink_entered();
    let storage = match create_storage_backend(output_root) {
        Ok(storage) => storage,
        Err(err) => return CloudOpen::Refused(err.to_string()),
    };
    let schedule = UploadSchedule::default();
    let writer = SegmentWriter::new(storage, output_root, object_name.to_string(), &schedule);
    match writer.has_existing_parts() {
        Ok(true) => {
            return CloudOpen::Refused(
                "an earlier attempt with this run id left uploaded parts".to_string(),
            );
        }
        Ok(false) => {}
        Err(err) => return CloudOpen::Refused(err),
    }
    let spool =
        std::env::temp_dir().join(format!("empiroar-run-{}-{object_name}", std::process::id()));
    match CloudSegments::start(writer, spool.clone(), schedule) {
        Ok(sink) => CloudOpen::Ready {
            spool,
            sink: Box::new(sink),
        },
        Err(err) => CloudOpen::Refused(err.to_string()),
    }
}

fn notify_join_stop_sent() {
    #[cfg(test)]
    {
        // The finish test arms this on the thread that calls `join`, so a
        // concurrent test cannot take the rendezvous. An unarmed join returns
        // here. Production compiles this function empty.
        let gate = JOIN_STOP_GATE.with(|slot| slot.borrow_mut().take());
        if let Some(gate) = gate {
            gate.wait();
        }
    }
}

fn notify_cloud_sink_entered() {
    #[cfg(test)]
    {
        let armed = CLOUD_SINK_ARMED.swap(false, std::sync::atomic::Ordering::SeqCst);
        if !armed {
            return;
        }
        if let Some(gate) = CLOUD_SINK_GATE.get() {
            gate.entered.wait();
            gate.release.wait();
        }
    }
}

#[cfg(test)]
pub(super) struct CloudSinkGate {
    pub entered: std::sync::Barrier,
    pub release: std::sync::Barrier,
}

#[cfg(test)]
static CLOUD_SINK_GATE: std::sync::OnceLock<CloudSinkGate> = std::sync::OnceLock::new();

#[cfg(test)]
static CLOUD_SINK_ARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// Barrier the current thread's next `join` waits on after sending stop.
#[cfg(test)]
thread_local! {
    static JOIN_STOP_GATE: std::cell::RefCell<Option<Arc<std::sync::Barrier>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn arm_join_stop_on_this_thread(gate: Arc<std::sync::Barrier>) {
    JOIN_STOP_GATE.with(|slot| *slot.borrow_mut() = Some(gate));
}

/// Arm the one gate the next `cloud_sink` waits on, and return it.
///
/// The session test stalls that open so a second open can prove the slot
/// stays `Reserved` for the whole call. The gate fires once. Production
/// never calls this.
#[cfg(test)]
pub(super) fn arm_cloud_sink_gate() -> &'static CloudSinkGate {
    let gate = CLOUD_SINK_GATE.get_or_init(|| CloudSinkGate {
        entered: std::sync::Barrier::new(2),
        release: std::sync::Barrier::new(2),
    });
    CLOUD_SINK_ARMED.store(true, std::sync::atomic::Ordering::SeqCst);
    gate
}

/// Cloud sink. The uploader thread owns the writer until `finish` joins it.
pub(super) struct CloudSegments {
    pub(super) uploader: Option<Uploader>,
    /// Copied from the schedule at start. `join` reads it after the uploader
    /// thread has taken the schedule.
    join_timeout: Duration,
    /// Set when a worker is detached: the uploader join, the tail upload,
    /// or publish. `shutdown` reports that so the session leaves the slot
    /// reserved. A later `join` is a no-op once the uploader was taken.
    pub(super) detach_in_flight: bool,
}

impl CloudSegments {
    fn start(
        writer: SegmentWriter,
        spool: PathBuf,
        schedule: UploadSchedule,
    ) -> std::io::Result<Self> {
        let (stop, stopped) = mpsc::sync_channel(1);
        let handle = thread::Builder::new()
            .name("empiroar-log-upload".to_string())
            .spawn(move || upload_until_stopped(writer, &spool, schedule, &stopped))?;
        Ok(Self {
            uploader: Some(Uploader { stop, handle }),
            join_timeout: schedule.join_timeout,
            detach_in_flight: false,
        })
    }

    /// Stop the uploader and take its writer back once its last put returned.
    ///
    /// A put still inside `upload_one` is not cancelled. `join_timeout` is
    /// how long this waits for that put. On timeout the thread is detached
    /// (`Drop` of the taken handle) and this returns `None`, so `finish`
    /// does not publish over a put that may still land. Takes `uploader`
    /// either way, so a later `Drop` cannot detach a second thread.
    fn join(&mut self) -> Result<SegmentWriter, JoinError> {
        let Some(uploader) = self.uploader.take() else {
            return if self.detach_in_flight {
                Err(JoinError::TimedOut)
            } else {
                Err(JoinError::Stopped)
            };
        };
        let _ = uploader.stop.send(());
        notify_join_stop_sent();
        let (tx, rx) = mpsc::channel();
        let waiting = thread::Builder::new()
            .name("empiroar-log-join".to_string())
            .spawn(move || {
                let _ = tx.send(uploader.handle.join().ok());
            });
        let Ok(waiting) = waiting else {
            // `uploader` was moved into the spawn closure that did not start,
            // so its `JoinHandle` drop detaches the uploader. Record the
            // timeout so a later `shutdown` keeps the slot reserved.
            self.detach_in_flight = true;
            return Err(JoinError::TimedOut);
        };
        match rx.recv_timeout(self.join_budget()) {
            Ok(Some(writer)) => Ok(writer),
            Ok(None) => Err(JoinError::Panicked),
            Err(RecvTimeoutError::Timeout) => {
                // The waiter blocks in `JoinHandle::join` until the uploader
                // returns, then exits. Detach it. `uploader` was already
                // taken, so `Drop` cannot join the same thread again.
                self.detach_in_flight = true;
                drop(waiting);
                Err(JoinError::TimedOut)
            }
            Err(RecvTimeoutError::Disconnected) => Err(JoinError::Panicked),
        }
    }

    fn join_budget(&self) -> Duration {
        // The schedule lives on the uploader thread. The sink records the
        // same budget at start so `finish` does not need the writer to
        // decide how long to wait.
        self.join_timeout
    }
}

enum JoinError {
    Stopped,
    TimedOut,
    Panicked,
}

impl Drop for CloudSegments {
    fn drop(&mut self) {
        // Detach without joining when `shutdown` or `finish` did not take the
        // uploader. That is a hard kill, or a sink dropped outside the session
        // slot. Do not put. Parts already uploaded stay. The thread exits on
        // its next poll. An owned session joins before it releases the slot,
        // so this path is not how a live session returns the slot to `Empty`.
        drop(self.uploader.take());
    }
}

impl RunLogSink for CloudSegments {
    fn shutdown(&mut self) -> Shutdown {
        // Stop and join. Do not publish and do not upload a tail. A timed-out
        // join detaches the uploader; the caller must not treat that as the
        // thread having exited. A panic has already exited it, so the slot
        // may be released.
        if self.detach_in_flight {
            return Shutdown::TimedOut;
        }
        match self.join() {
            Ok(_) | Err(JoinError::Stopped | JoinError::Panicked) => Shutdown::Exited,
            Err(JoinError::TimedOut) => Shutdown::TimedOut,
        }
    }

    fn finish(&mut self, outcome: &RunLogOutcome, spool: &Path) -> Result<(), String> {
        let kept = || format!("local spool kept at {}", spool.display());
        let mut writer = match self.join() {
            Ok(writer) => writer,
            Err(JoinError::TimedOut) => {
                return Err(format!(
                    "run log uploader did not return within {:?}; {}",
                    self.join_timeout,
                    kept()
                ));
            }
            Err(JoinError::Stopped | JoinError::Panicked) => {
                return Err(format!("run log uploader stopped unexpectedly; {}", kept()));
            }
        };
        // `finish_active` already dropped the session worker, so `spool_len` is
        // the flushed length, including the terminal `run failed:` or
        // `run cancelled:` line.
        let len = spool_len(spool);
        if *outcome == RunLogOutcome::Cancelled {
            // Complete lines, then any torn fragment. A live tick keeps only
            // complete lines so the next tick can finish them; cancel removes
            // the spool, so the fragment has to be a part now. The cancel
            // marker is already in `len`.
            if let Err(err) = writer.upload_cancel_tail_deadline(spool, len, self.join_timeout) {
                if err.is_timed_out() {
                    self.detach_in_flight = true;
                }
                return Err(format!("{err}; {}", kept()));
            }
            let _ = fs::remove_file(spool);
            log::info!("Run log parts are under {}", writer.prefix);
            return Ok(());
        }
        // The last tick may have failed and left the cursor behind the flushed
        // tail. Upload through `len` before publish. A failed put must not
        // publish a prefix that stops at the stale cursor, and must not delete
        // parts that already landed.
        if let Err(err) = writer.upload_through_deadline(spool, len, self.join_timeout) {
            if err.is_timed_out() {
                self.detach_in_flight = true;
            }
            return Err(format!(
                "{err}; parts kept under {}; {}",
                writer.prefix,
                kept()
            ));
        }
        if let Err(err) = writer.publish(spool, self.join_timeout) {
            if err.is_timed_out() {
                self.detach_in_flight = true;
            }
            return Err(format!(
                "{err}; parts kept under {}; {}",
                writer.prefix,
                kept()
            ));
        }
        writer.delete_parts();
        let _ = fs::remove_file(spool);
        log::info!(
            "Wrote run log to {}",
            writer
                .storage
                .join_path(&writer.logs_dir, &writer.object_name)
        );
        Ok(())
    }
}

#[path = "segments_tests.rs"]
#[cfg(test)]
pub(super) mod segments_tests;
// `run_log` tests call `segments::tests::...`. This crate's `--cfg test` unit
// compile does not see that caller, so the re-export looks unused here.
#[cfg(test)]
#[allow(unused_imports)]
pub(super) use segments_tests::tests;
