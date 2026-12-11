//! One run-log session per process.
//!
//! Analysis crates emit through `log`. Dispatch opens a [`RunLogSession`] with
//! the same run id that lands in run metadata, and finishes it with the
//! analysis outcome. Formatted lines are enqueued to a lossy session worker,
//! not written on the caller thread. A logging failure, including a full
//! disk, is a warning. It does not change the analysis `Result`.
//!
//! A cloud output root spools locally and uploads numbered segments while the
//! run is in progress; see [`segments`]. A local root never uses segments: the
//! spool is the final file.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};

use empiroar_storage::is_remote;

use crate::logging::{self, filter_banner};

pub(super) mod segments;

use segments::{cloud_sink, CloudOpen};

/// Why a session is closing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunLogOutcome {
    /// The analysis returned `Ok`.
    Success,
    /// The analysis returned `Err`. The display text is written into the log
    /// before the sink closes.
    Failed(String),
    /// Cooperative cancel (`empiroar_core::cancel`). The sink uploads a tail
    /// only. It does not publish the concatenated object.
    Cancelled,
}

/// Policy captured at `open`.
///
/// `--log` is not a field here. It is a process file tee installed by
/// [`crate::logging::init_logging_with`] before the session opens and before
/// the first log line, so those lines land in that file. This policy only
/// decides whether the output-root run log opens.
#[derive(Debug, Clone, Default)]
pub struct RunLogPolicy {
    /// `--no-log`: leave the slot empty. The run id is still assigned by the
    /// caller; this session just does not write `{root}/logs/`.
    pub disabled: bool,
}

/// Whether `shutdown` observed the uploader thread exit.
///
/// A panic is `Exited`: the thread is gone, and holding the slot would make
/// every later open in this process console-only. `TimedOut` is the only
/// outcome that leaves the slot reserved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shutdown {
    Exited,
    TimedOut,
}

/// Closes the spool. Local and cloud differ only here.
///
/// `finish` detaches the session queue and drops its worker guard before
/// calling this, so the spool length is the worker's flushed length.
pub trait RunLogSink: Send {
    /// Publish or close. A failure is returned to the session, which logs a
    /// warning and does not fail the analysis.
    fn finish(&mut self, outcome: &RunLogOutcome, spool: &Path) -> Result<(), String>;

    /// Stop a live uploader. Does not publish and does not upload a tail.
    /// Local sinks have nothing to join.
    ///
    /// `Exited` means the uploader thread is gone, including after a panic,
    /// so the caller may release the slot. `TimedOut` means a put is still
    /// in flight: the caller must leave the slot reserved. A later open in
    /// this process stays console-only rather than numbering
    /// `part-000001.log` over a put that can still land. After this returns,
    /// `Drop` must not join or detach that thread again.
    fn shutdown(&mut self) -> Shutdown {
        Shutdown::Exited
    }
}

/// The spool file is the final `{output}/logs/{command}_run__{run_id}.log`.
pub struct LocalFile {
    final_path: PathBuf,
}

impl LocalFile {
    pub fn new(final_path: PathBuf) -> Self {
        Self { final_path }
    }

    pub fn final_path(&self) -> &Path {
        &self.final_path
    }
}

impl RunLogSink for LocalFile {
    fn finish(&mut self, _outcome: &RunLogOutcome, spool: &Path) -> Result<(), String> {
        if spool == self.final_path.as_path() {
            return Ok(());
        }
        if let Some(parent) = self.final_path.parent() {
            fs::create_dir_all(parent).map_err(|err| err.to_string())?;
        }
        fs::copy(spool, &self.final_path).map_err(|err| err.to_string())?;
        Ok(())
    }
}

/// In-memory stand-in for sink tests. Records the spool bytes it was asked to close.
#[derive(Debug, Default)]
pub struct RecordingSink {
    pub finished: Option<(RunLogOutcome, Vec<u8>)>,
    pub fail: bool,
}

impl RunLogSink for RecordingSink {
    fn finish(&mut self, outcome: &RunLogOutcome, spool: &Path) -> Result<(), String> {
        if self.fail {
            return Err("recording sink forced failure".to_string());
        }
        let bytes = fs::read(spool).unwrap_or_default();
        self.finished = Some((outcome.clone(), bytes));
        Ok(())
    }
}

struct SessionInner {
    command: String,
    run_id: String,
    /// Direct handle for the banner and the terminal `run failed:` line.
    /// Analysis lines go through `guard`, not this handle.
    writer: Option<File>,
    /// Dropped after the queue is detached. That drop flushes the worker
    /// before the outcome line and `sink.finish`.
    guard: Option<tracing_appender::non_blocking::WorkerGuard>,
    spool: PathBuf,
    sink: Box<dyn RunLogSink>,
}

enum SlotState {
    Empty,
    /// Reserved while the sink is built and while `finish` owns the session.
    /// A cloud open sets this before `cloud_sink` and does not drop it back
    /// to `Empty` until that uploader has joined or the session is installed.
    /// The mutex is released across the list so a second open can observe
    /// `Reserved` and refuse; holding the mutex there would stall the slot
    /// for a network round trip.
    Reserved,
    Open(SessionInner),
}

struct Slot {
    state: SlotState,
}

fn slot() -> &'static Mutex<Slot> {
    static SLOT: OnceLock<Mutex<Slot>> = OnceLock::new();
    SLOT.get_or_init(|| {
        Mutex::new(Slot {
            state: SlotState::Empty,
        })
    })
}

/// Serializes every test that opens a run-log session, in this crate and in
/// dependents.
///
/// The slot is process-wide. A runtime lib test, a dispatch unit test, and an
/// integration `cli::run` can all call `open` in one `cargo test` process.
/// Without one shared lock the second open is console-only and its log file
/// is never created.
#[doc(hidden)]
pub fn logging_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|err| err.into_inner())
}

/// Hold the session lock for `duration`, then release it.
///
/// The latency bench uses this to stall the session slot. Production logging
/// does not take that lock: formatted lines enqueue to the session worker.
/// Production code does not call this.
#[doc(hidden)]
pub fn hold_session_lock_for(duration: std::time::Duration) {
    let guard = slot().lock().unwrap_or_else(|err| err.into_inner());
    std::thread::sleep(duration);
    drop(guard);
}

/// Object name under `{output}/logs/`.
pub fn run_log_object_name(command: &str, run_id: &str) -> String {
    let command = command.replace('-', "_");
    format!("{command}_run__{run_id}.log")
}

fn output_is_cloud(output_root: &str) -> bool {
    is_remote(output_root.trim())
}

fn open_append(path: &Path) -> io::Result<File> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    OpenOptions::new().create(true).append(true).open(path)
}

/// The one active run log. `open` never fails the caller.
pub struct RunLogSession {
    owned: bool,
    /// `{command}_run__{run_id}.log` when this session owns the slot.
    object_name: Option<String>,
}

impl RunLogSession {
    /// Open the session for `run_id`.
    ///
    /// On a full disk, a second open, or `--no-log`, this returns a session
    /// that finishes as a no-op. The warning is written to the `log` facade
    /// when a subscriber is installed, and to stderr otherwise.
    ///
    /// A cloud root creates its storage client through the checked storage
    /// owner, consuming the policy the composition root accepted. A missing
    /// acceptance is refused by the named missing-setup diagnosis — never an
    /// implicit default, never a run failure: the open falls back to
    /// console-only and the process-wide slot is released for a later open.
    pub fn open(output_root: &str, command: &str, run_id: &str, policy: RunLogPolicy) -> Self {
        if policy.disabled || output_root.trim().is_empty() || run_id.trim().is_empty() {
            return Self {
                owned: false,
                object_name: None,
            };
        }
        let object = run_log_object_name(command, run_id);
        // Mark `Reserved` before `cloud_sink`. That call lists parts and
        // starts the uploader. The state, not the mutex, is what a second
        // open checks: holding the mutex across the list would stall every
        // other slot user for a network round trip, and a test that opens
        // again from inside `cloud_sink` would deadlock. The uploader thread
        // does not take this mutex.
        {
            let mut guard = match slot().lock() {
                Ok(guard) => guard,
                Err(err) => {
                    warn_logging(format!("run log slot poisoned: {err}"));
                    return Self {
                        owned: false,
                        object_name: None,
                    };
                }
            };
            if !matches!(guard.state, SlotState::Empty) {
                warn_logging(
                    "a run log session is already open; this open is console-only".to_string(),
                );
                return Self {
                    owned: false,
                    object_name: None,
                };
            }
            guard.state = SlotState::Reserved;
        }
        let built = if output_is_cloud(output_root) {
            match cloud_sink(output_root, &object) {
                CloudOpen::Ready { spool, sink } => Ok((spool, sink)),
                CloudOpen::Refused(message) => Err(message),
            }
        } else {
            let root = PathBuf::from(output_root);
            let final_path = root.join("logs").join(&object);
            Ok((
                final_path.clone(),
                Box::new(LocalFile::new(final_path)) as Box<dyn RunLogSink>,
            ))
        };
        let (spool, mut sink) = match built {
            Ok(ready) => ready,
            Err(message) => {
                // `cloud_sink` refused before it returned a live sink. There
                // is no uploader to join. Clear only a reservation this open
                // still owns.
                release_reserved_slot();
                warn_logging(format!(
                    "run log open failed for {command} {run_id}: {message}; continuing console-only"
                ));
                return Self {
                    owned: false,
                    object_name: None,
                };
            }
        };

        let mut guard = match slot().lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                let mut guard = poisoned.into_inner();
                if matches!(guard.state, SlotState::Reserved) {
                    release_slot_after_sink_shutdown(&mut guard, &mut sink);
                } else {
                    // The reservation belongs to someone else. Join this
                    // uploader without publishing and without clearing their
                    // slot.
                    let _ = sink.shutdown();
                }
                drop(guard);
                drop(sink);
                warn_logging("run log slot poisoned; continuing console-only".to_string());
                return Self {
                    owned: false,
                    object_name: None,
                };
            }
        };
        if !matches!(guard.state, SlotState::Reserved) {
            // A finish that lost this reservation, or a second open, owns
            // the slot now. Join without publishing and without clearing it.
            drop(guard);
            let _ = sink.shutdown();
            drop(sink);
            warn_logging(
                "a run log session is already open; this open is console-only".to_string(),
            );
            return Self {
                owned: false,
                object_name: None,
            };
        }

        let writer = match open_append(&spool) {
            Ok(mut file) => {
                let banner = filter_banner();
                if let Err(err) = writeln!(file, "{banner}") {
                    release_slot_after_sink_shutdown(&mut guard, &mut sink);
                    drop(guard);
                    drop(sink);
                    warn_logging(format!(
                        "run log banner failed for {command} {run_id}: {err}"
                    ));
                    return Self {
                        owned: false,
                        object_name: None,
                    };
                }
                match file.try_clone() {
                    Ok(cloned) => {
                        let worker = logging::attach_session_queue(cloned);
                        (file, worker)
                    }
                    Err(err) => {
                        release_slot_after_sink_shutdown(&mut guard, &mut sink);
                        drop(guard);
                        drop(sink);
                        warn_logging(format!(
                            "run log queue failed for {command} {run_id}: {err}; continuing console-only"
                        ));
                        logging::detach_session_queue();
                        return Self {
                            owned: false,
                            object_name: None,
                        };
                    }
                }
            }
            Err(err) => {
                release_slot_after_sink_shutdown(&mut guard, &mut sink);
                drop(guard);
                drop(sink);
                warn_logging(format!(
                    "run log open failed for {command} {run_id}: {err}; continuing console-only"
                ));
                return Self {
                    owned: false,
                    object_name: None,
                };
            }
        };

        let (writer, worker) = writer;
        guard.state = SlotState::Open(SessionInner {
            command: command.to_string(),
            run_id: run_id.to_string(),
            writer: Some(writer),
            guard: Some(worker),
            spool,
            sink,
        });
        Self {
            owned: true,
            object_name: Some(object),
        }
    }

    /// Object name under `{output}/logs/` when this session owns the slot.
    ///
    /// `None` is a console-only open. Callers that require a published log
    /// must treat that as failure rather than as success. The name is
    /// `{command}_run__{run_id}.log`, the same string [`run_log_object_name`]
    /// returns for the id dispatch embedded in the open.
    pub fn object_name(&self) -> Option<&str> {
        self.object_name.as_deref()
    }

    /// Append a line on the caller thread. Tests use this. Production
    /// formatted lines enqueue through the session worker instead, so a
    /// compute thread does not take the session mutex.
    pub fn write_line(line: &str) {
        let mut guard = match slot().lock() {
            Ok(guard) => guard,
            Err(_) => return,
        };
        let SlotState::Open(inner) = &mut guard.state else {
            return;
        };
        if let Some(writer) = inner.writer.as_mut() {
            let _ = writeln!(writer, "{line}");
        }
    }

    /// Flush, log the outcome, and ask the sink to close. Idempotent.
    pub fn finish(self, outcome: RunLogOutcome) {
        if !self.owned {
            return;
        }
        finish_active(outcome);
    }
}

impl Drop for RunLogSession {
    fn drop(&mut self) {
        if !self.owned {
            return;
        }
        // Stop the queue, flush the writer, join the uploader, then release
        // the process-wide slot. No failure line and no `sink.finish`: those
        // belong to `finish`. Join does not publish and does not upload a
        // tail. A process kill still leaves already-uploaded parts; this is
        // only the in-process drop.
        //
        // `finish` already took the slot, so this take is `None` on that
        // path. A drop without `finish` (Python unwind, panic) must not leave
        // the slot occupied or every later `open` in the process is
        // console-only. Only an owned session reaches here, so a console-only
        // handle cannot clear someone else's session.
        logging::detach_session_queue();
        let mut guard = match slot().lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        // Hold the slot as `Reserved` only while an `Open` session is taken.
        // `finish` already set `Empty`; replacing that with `Reserved` and
        // then returning would leave the next open console-only.
        let taken = std::mem::replace(&mut guard.state, SlotState::Reserved);
        let SlotState::Open(mut inner) = taken else {
            guard.state = taken;
            return;
        };
        drop(inner.guard.take());
        if let Some(writer) = inner.writer.as_mut() {
            let _ = writer.flush();
        }
        // Join, then empty the slot, before this guard is dropped. A second
        // open cannot start another uploader until the join returns. A
        // timed-out join leaves the slot `Reserved`: the detached put can
        // still land `part-000001.log`. The uploader thread does not take
        // this mutex.
        release_slot_after_sink_shutdown(&mut guard, &mut inner.sink);
    }
}

/// Join `sink`, then set the slot to `Empty` only when that join observed
/// the uploader exit. Call only while the slot is held and this open still
/// owns it (`Reserved`, or `Open` taken back to `Reserved`). A timed-out
/// shutdown leaves the slot `Reserved`, so a later open stays console-only
/// instead of sharing `part-000001.log` with a put still in flight. The
/// uploader thread does not take this mutex. A panicked uploader has
/// exited, so that outcome releases the slot.
fn release_slot_after_sink_shutdown(guard: &mut Slot, sink: &mut Box<dyn RunLogSink>) {
    if sink.shutdown() == Shutdown::Exited {
        guard.state = SlotState::Empty;
    }
}

/// Clear a reservation that never started an uploader, or whose uploader
/// this open is about to join itself.
fn release_reserved_slot() {
    if let Ok(mut guard) = slot().lock() {
        if matches!(guard.state, SlotState::Reserved) {
            guard.state = SlotState::Empty;
        }
    }
}

fn finish_active(outcome: RunLogOutcome) {
    let mut guard = match slot().lock() {
        Ok(guard) => guard,
        Err(err) => {
            warn_logging(format!("run log finish failed: {err}"));
            return;
        }
    };
    // Keep the slot reserved until `sink.finish` returns, including success,
    // failure, and cancel. Releasing it here let a second open pass the
    // empty check and start another uploader on `part-000001.log` while this
    // put was still in flight. The uploader thread does not take this mutex.
    let Some(mut inner) = take_open_as_reserved(&mut guard) else {
        logging::detach_session_queue();
        return;
    };
    // Drop the worker while the slot is still reserved, but not while this
    // thread holds the mutex. `tracing-appender` can flush on a thread that
    // emits, and an emit that calls back into the slot would deadlock.
    drop(guard);
    logging::detach_session_queue();
    drop(inner.guard.take());
    if let Some(writer) = inner.writer.as_mut() {
        let _ = writer.flush();
    }
    // Tests clear `Reserved` here, before the outcome line. Production
    // installs no hook, so the confirm below still sees the reservation
    // this finish took. A lost finish must not append that line to a spool
    // a later open may now own, and must not publish.
    notify_before_finish_confirm();

    // Confirm the reservation, then drop the mutex before `sink.finish`.
    // The uploader join can take as long as the in-flight put. Holding the
    // mutex across that join would stall every other slot user, and a sink
    // that called back into the slot would deadlock. `Reserved` is what
    // keeps a second open from starting another uploader; the mutex is not.
    {
        let guard = match slot().lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if !matches!(guard.state, SlotState::Reserved) {
            drop(guard);
            // This finish does not own the parts. `finish` publishes and
            // deletes `part-000001.log` onward, including parts a later open
            // is still uploading. Join only, the same close `Drop` uses.
            warn_logging(
                "run log finish lost the slot reservation; shutting down without publishing"
                    .to_string(),
            );
            // A timed-out shutdown leaves the slot reserved. Releasing it
            // here would let the next open number over the detached put.
            let _ = inner.sink.shutdown();
            return;
        }
    }
    match &outcome {
        RunLogOutcome::Failed(message) => {
            if let Some(writer) = inner.writer.as_mut() {
                let _ = writeln!(writer, "run failed: {message}");
            }
        }
        // `Cancelled` carries no message. The marker is written here, not in
        // the sink, so a local file cancel records it too. Drop does not.
        RunLogOutcome::Cancelled => {
            if let Some(writer) = inner.writer.as_mut() {
                let _ = writeln!(writer, "run cancelled:");
            }
        }
        RunLogOutcome::Success => {}
    }
    if let Some(mut writer) = inner.writer.take() {
        let _ = writer.flush();
    }
    if let Err(err) = inner.sink.finish(&outcome, &inner.spool) {
        warn_logging(format!(
            "run log close failed for {} {}: {err}",
            inner.command, inner.run_id
        ));
    }
    // `finish` joined, or timed out and detached. A timed-out uploader can
    // still land `part-000001.log`. Leave the slot reserved in that case so
    // the next open in this process stays console-only. A panic has already
    // exited the thread, so it releases the slot. The CLI then
    // `process::exit`s; this reservation is for the in-process caller.
    let joined = inner.sink.shutdown();
    let mut guard = match slot().lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    if joined == Shutdown::Exited && matches!(guard.state, SlotState::Reserved) {
        guard.state = SlotState::Empty;
    }
}

/// Take `Open` and leave `Reserved` in its place. `None` when the slot was
/// not open; the previous state is restored.
fn take_open_as_reserved(guard: &mut MutexGuard<'_, Slot>) -> Option<SessionInner> {
    let taken = std::mem::replace(&mut guard.state, SlotState::Reserved);
    match taken {
        SlotState::Open(inner) => Some(inner),
        other => {
            guard.state = other;
            None
        }
    }
}

fn notify_before_finish_confirm() {
    #[cfg(test)]
    {
        if let Some(hook) = BEFORE_FINISH_CONFIRM
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .take()
        {
            hook();
        }
    }
}

#[cfg(test)]
static BEFORE_FINISH_CONFIRM: std::sync::Mutex<Option<fn()>> = std::sync::Mutex::new(None);

/// Install the hook `finish_active` calls once, after the flush and before
/// it confirms `Reserved`. The lost-reservation test clears the slot here.
/// Production never calls this, and the slot starts empty.
#[cfg(test)]
fn install_before_finish_confirm(hook: fn()) {
    *BEFORE_FINISH_CONFIRM
        .lock()
        .unwrap_or_else(|err| err.into_inner()) = Some(hook);
}

pub(super) fn warn_logging(message: String) {
    if log::log_enabled!(log::Level::Warn) {
        log::warn!("{message}");
    } else {
        eprintln!("empiroar: {message}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_root(label: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "empiroar-run-log-{label}-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn local_finish_writes_the_final_file_including_the_error() {
        let _serial = logging_test_lock();
        let root = unique_root("local");
        let session = RunLogSession::open(
            root.to_str().unwrap(),
            "gwas",
            "abc123",
            RunLogPolicy::default(),
        );
        assert!(session.owned);
        RunLogSession::write_line("hello");
        session.finish(RunLogOutcome::Failed("boom".to_string()));

        let path = root.join("logs").join("gwas_run__abc123.log");
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("logging:"), "{text}");
        assert!(text.contains("hello"), "{text}");
        assert!(text.contains("run failed: boom"), "{text}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn log_info_lands_in_the_named_run_log() {
        // A formatted `log` line lands in the named run log, not only the
        // banner. `log::info!` is
        // bridged by the process `LogTracer` to the subscriber the logging
        // owner already installed; a `with_default` subscriber would not see
        // it.
        let _serial = logging_test_lock();
        logging::init_logging();
        log::set_max_level(log::LevelFilter::Info);
        let root = unique_root("spool");
        let session = RunLogSession::open(
            root.to_str().unwrap(),
            "gwas",
            "spool1",
            RunLogPolicy::default(),
        );
        assert!(session.owned);
        log::info!("analysis_spool_marker_spool1");
        session.finish(RunLogOutcome::Success);

        let path = root.join("logs").join("gwas_run__spool1.log");
        let text = fs::read_to_string(&path).unwrap();
        assert!(
            text.contains("logging:"),
            "banner missing from run log: {text}"
        );
        assert!(
            text.contains("analysis_spool_marker_spool1"),
            "analysis line missing from run log: {text}"
        );
        assert!(
            text.contains("[INFO]"),
            "formatted severity missing from run log: {text}"
        );
        assert!(
            !text.contains("run failed:"),
            "success run log must not be only a failure line: {text}"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn successful_finish_keeps_a_formatted_info_line() {
        let _serial = logging_test_lock();
        logging::init_logging();
        log::set_max_level(log::LevelFilter::Info);
        let root = unique_root("success-info");
        let session = RunLogSession::open(
            root.to_str().unwrap(),
            "gwas",
            "ok1",
            RunLogPolicy::default(),
        );
        assert!(session.owned);
        log::info!("analysis_info_marker_ok1");
        session.finish(RunLogOutcome::Success);

        let path = root.join("logs").join("gwas_run__ok1.log");
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("logging:"), "{text}");
        assert!(
            text.contains("analysis_info_marker_ok1"),
            "formatted info line missing from spool: {text}"
        );
        assert!(
            !text.contains("run failed:"),
            "success spool must not contain a failure line: {text}"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn failed_finish_keeps_the_formatted_line_and_the_error() {
        let _serial = logging_test_lock();
        logging::init_logging();
        log::set_max_level(log::LevelFilter::Info);
        let root = unique_root("failed-info");
        let session = RunLogSession::open(
            root.to_str().unwrap(),
            "wgr",
            "bad1",
            RunLogPolicy::default(),
        );
        log::info!("analysis_info_marker_bad1");
        session.finish(RunLogOutcome::Failed("boom".to_string()));

        let path = root.join("logs").join("wgr_run__bad1.log");
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("analysis_info_marker_bad1"), "{text}");
        assert!(text.contains("run failed: boom"), "{text}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn disabled_policy_leaves_no_file() {
        let _serial = logging_test_lock();
        let root = unique_root("disabled");
        let session = RunLogSession::open(
            root.to_str().unwrap(),
            "ld",
            "id1",
            RunLogPolicy {
                disabled: true,
                ..RunLogPolicy::default()
            },
        );
        session.finish(RunLogOutcome::Success);
        assert!(!root.join("logs").exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn drop_without_finish_releases_the_slot_for_a_later_open() {
        let _serial = logging_test_lock();
        let root = unique_root("drop-releases");
        let first = RunLogSession::open(
            root.to_str().unwrap(),
            "gwas",
            "first",
            RunLogPolicy::default(),
        );
        assert!(first.owned);
        RunLogSession::write_line("first-line");
        drop(first);

        let second_root = unique_root("drop-releases-second");
        let second = RunLogSession::open(
            second_root.to_str().unwrap(),
            "gwas",
            "second",
            RunLogPolicy::default(),
        );
        assert!(
            second.owned,
            "a dropped session must not leave the slot occupied"
        );
        RunLogSession::write_line("second-line");
        second.finish(RunLogOutcome::Success);

        let second_path = second_root.join("logs").join("gwas_run__second.log");
        let second_text = fs::read_to_string(&second_path).unwrap();
        assert!(
            second_text.contains("second-line"),
            "second session was console-only: {second_text}"
        );
        assert!(
            !second_text.contains("run failed:"),
            "success finish must not write a failure line: {second_text}"
        );

        let first_path = root.join("logs").join("gwas_run__first.log");
        let first_text = fs::read_to_string(&first_path).unwrap();
        assert!(first_text.contains("logging:"), "{first_text}");
        assert!(
            !first_text.contains("run failed:"),
            "drop must not write a failure line: {first_text}"
        );
        assert!(
            !first_text.contains("run cancelled:"),
            "drop without finish must not write a cancel marker: {first_text}"
        );
        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&second_root);
    }

    #[test]
    fn local_cancel_writes_run_cancelled_and_drop_does_not() {
        let _serial = logging_test_lock();
        let root = unique_root("local-cancel");
        let session = RunLogSession::open(
            root.to_str().unwrap(),
            "gwas",
            "cancel1",
            RunLogPolicy::default(),
        );
        assert!(session.owned);
        RunLogSession::write_line("hello");
        session.finish(RunLogOutcome::Cancelled);

        let path = root.join("logs").join("gwas_run__cancel1.log");
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("hello"), "{text}");
        assert!(text.contains("run cancelled:"), "{text}");
        assert!(!text.contains("run failed:"), "{text}");

        let dropped_root = unique_root("local-cancel-drop");
        let dropped = RunLogSession::open(
            dropped_root.to_str().unwrap(),
            "gwas",
            "cancel-drop",
            RunLogPolicy::default(),
        );
        RunLogSession::write_line("still-open");
        drop(dropped);
        let dropped_text =
            fs::read_to_string(dropped_root.join("logs").join("gwas_run__cancel-drop.log"))
                .unwrap();
        assert!(
            !dropped_text.contains("run cancelled:"),
            "drop must not write the cancel marker: {dropped_text}"
        );
        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&dropped_root);
    }

    /// `finish_active` writes `run cancelled:` before the sink uploads. The
    /// part contains that line, and cancel does not publish `logs/{object}`.
    #[test]
    fn cancel_finish_uploads_a_part_containing_run_cancelled() {
        let _serial = logging_test_lock();
        let cloud_root = unique_root("cloud-cancel");
        let object = "gwas_run__cancel-cloud.log";
        let spool = cloud_root.join(object);
        let mut cloud = segments::InspectableCloud::start("gs://bucket/out", object, spool.clone());
        let cloud_session = RunLogSession::open(
            cloud_root.to_str().unwrap(),
            "gwas",
            "cancel-cloud",
            RunLogPolicy::default(),
        );
        assert!(cloud_session.owned);
        {
            let mut guard = slot().lock().unwrap_or_else(|err| err.into_inner());
            let SlotState::Open(inner) = &mut guard.state else {
                panic!("the open session occupies the slot");
            };
            // The local open already installed a sink. Shut it down before
            // replacing it. Point the writer at the cloud spool so the marker
            // lands in the file the sink uploads.
            let _ = inner.sink.shutdown();
            inner.sink = cloud.take_sink();
            inner.spool = spool.clone();
            inner.writer = Some(
                OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&spool)
                    .unwrap(),
            );
            if let Some(writer) = inner.writer.as_mut() {
                let _ = writeln!(writer, "cloud-hello");
                let _ = writer.flush();
            }
        }
        cloud_session.finish(RunLogOutcome::Cancelled);
        let uploaded = cloud
            .part_bytes(1)
            .expect("cancel uploads the tail as a part");
        let uploaded = String::from_utf8_lossy(&uploaded);
        assert!(
            uploaded.contains("run cancelled:"),
            "cancel part missing the marker: {uploaded}"
        );
        assert!(
            cloud.published().is_none(),
            "cancel must not publish the concatenated object"
        );
        let _ = fs::remove_dir_all(&cloud_root);
    }

    #[test]
    fn second_open_is_console_only() {
        let _serial = logging_test_lock();
        let root = unique_root("second");
        let first = RunLogSession::open(
            root.to_str().unwrap(),
            "pca",
            "id1",
            RunLogPolicy::default(),
        );
        let second = RunLogSession::open(
            root.to_str().unwrap(),
            "pca",
            "id2",
            RunLogPolicy::default(),
        );
        assert!(!second.owned);
        second.finish(RunLogOutcome::Success);
        first.finish(RunLogOutcome::Success);
        assert!(root.join("logs").join("pca_run__id1.log").is_file());
        assert!(!root.join("logs").join("pca_run__id2.log").exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn full_disk_open_does_not_panic() {
        let _serial = logging_test_lock();
        let session = RunLogSession::open(
            "/proc/does-not-exist-empiroar/out",
            "gwas",
            "id",
            RunLogPolicy::default(),
        );
        assert!(!session.owned);
        session.finish(RunLogOutcome::Success);
    }

    #[test]
    fn a_local_root_does_not_create_segment_parts() {
        let _serial = logging_test_lock();
        let root = unique_root("local-no-parts");
        let session = RunLogSession::open(
            root.to_str().unwrap(),
            "gwas",
            "local1",
            RunLogPolicy::default(),
        );
        assert!(session.owned);
        session.finish(RunLogOutcome::Success);
        assert!(root.join("logs").join("gwas_run__local1.log").is_file());
        assert!(
            !root.join("logs").join("gwas_run__local1.log.d").exists(),
            "a local spool is the final file"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn object_name_uses_the_metadata_run_id() {
        assert_eq!(
            run_log_object_name("gwas-conditional", "abc"),
            "gwas_conditional_run__abc.log"
        );
    }

    struct TimeoutShutdownSink;

    impl RunLogSink for TimeoutShutdownSink {
        fn shutdown(&mut self) -> Shutdown {
            Shutdown::TimedOut
        }

        fn finish(&mut self, _outcome: &RunLogOutcome, _spool: &Path) -> Result<(), String> {
            Err("run log uploader did not return within 200ms".to_string())
        }
    }

    #[test]
    fn a_timed_out_finish_keeps_the_slot_reserved() {
        let _serial = logging_test_lock();
        let root = unique_root("finish-timeout-holds-slot");
        let session = RunLogSession::open(
            root.to_str().unwrap(),
            "gwas",
            "timeout1",
            RunLogPolicy::default(),
        );
        assert!(session.owned);
        {
            let mut guard = slot().lock().unwrap_or_else(|err| err.into_inner());
            let SlotState::Open(inner) = &mut guard.state else {
                panic!("the open session occupies the slot");
            };
            inner.sink = Box::new(TimeoutShutdownSink);
        }
        session.finish(RunLogOutcome::Failed("missing loco".to_string()));

        let during = RunLogSession::open(
            root.to_str().unwrap(),
            "gwas",
            "timeout2",
            RunLogPolicy::default(),
        );
        assert!(
            !during.owned,
            "a later open must stay console-only while the timed-out uploader may still land part 1"
        );
        during.finish(RunLogOutcome::Success);
        assert!(!root.join("logs").join("gwas_run__timeout2.log").exists());
        // The reservation is the production contract. This process is shared
        // with the other session tests, so clear it before returning.
        {
            let mut guard = slot().lock().unwrap_or_else(|err| err.into_inner());
            guard.state = SlotState::Empty;
        }
        let _ = fs::remove_dir_all(&root);
    }

    struct PanickedShutdownSink;

    impl RunLogSink for PanickedShutdownSink {
        fn shutdown(&mut self) -> Shutdown {
            Shutdown::Exited
        }

        fn finish(&mut self, _outcome: &RunLogOutcome, _spool: &Path) -> Result<(), String> {
            Err("run log uploader stopped unexpectedly".to_string())
        }
    }

    #[test]
    fn a_panicked_uploader_releases_the_slot() {
        let _serial = logging_test_lock();
        let root = unique_root("panicked-uploader-releases-slot");
        let session = RunLogSession::open(
            root.to_str().unwrap(),
            "gwas",
            "panic1",
            RunLogPolicy::default(),
        );
        assert!(session.owned);
        {
            let mut guard = slot().lock().unwrap_or_else(|err| err.into_inner());
            let SlotState::Open(inner) = &mut guard.state else {
                panic!("the open session occupies the slot");
            };
            inner.sink = Box::new(PanickedShutdownSink);
        }
        session.finish(RunLogOutcome::Failed("uploader panicked".to_string()));

        let next = RunLogSession::open(
            root.to_str().unwrap(),
            "gwas",
            "panic2",
            RunLogPolicy::default(),
        );
        assert!(
            next.owned,
            "a panicked uploader has exited, so the next open must own the slot"
        );
        next.finish(RunLogOutcome::Success);
        assert!(root.join("logs").join("gwas_run__panic2.log").is_file());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_timed_out_publish_keeps_the_slot_reserved() {
        let _serial = logging_test_lock();
        let root = unique_root("publish-timeout-holds-slot");
        let session = RunLogSession::open(
            root.to_str().unwrap(),
            "gwas",
            "pub1",
            RunLogPolicy::default(),
        );
        assert!(session.owned);
        let spool = root.join("logs").join("gwas_run__pub1.log");
        let release = segments::tests::install_stalling_publish_sink(
            spool,
            std::time::Duration::from_millis(200),
            |sink| {
                let mut guard = slot().lock().unwrap_or_else(|err| err.into_inner());
                let SlotState::Open(inner) = &mut guard.state else {
                    panic!("the open session occupies the slot");
                };
                inner.sink = sink;
            },
        );
        session.finish(RunLogOutcome::Failed("missing loco".to_string()));

        let during = RunLogSession::open(
            root.to_str().unwrap(),
            "gwas",
            "pub2",
            RunLogPolicy::default(),
        );
        assert!(
            !during.owned,
            "a later open must stay console-only while the timed-out publish may still land"
        );
        during.finish(RunLogOutcome::Success);
        assert!(!root.join("logs").join("gwas_run__pub2.log").exists());
        {
            let mut guard = slot().lock().unwrap_or_else(|err| err.into_inner());
            guard.state = SlotState::Empty;
        }
        release.wait();
        let _ = fs::remove_dir_all(&root);
    }

    /// `finish` blocks in the sink while the slot stays `Reserved`, so a
    /// second open in the same process cannot start another uploader.
    struct BlockingFinishSink {
        entered: std::sync::Arc<std::sync::Barrier>,
        release: std::sync::Arc<std::sync::Barrier>,
        saw_reserved: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    impl RunLogSink for BlockingFinishSink {
        fn finish(&mut self, _outcome: &RunLogOutcome, _spool: &Path) -> Result<(), String> {
            let guard = slot().try_lock();
            let reserved = match guard {
                Ok(guard) => matches!(guard.state, SlotState::Reserved),
                Err(std::sync::TryLockError::WouldBlock) => false,
                Err(std::sync::TryLockError::Poisoned(err)) => {
                    matches!(err.into_inner().state, SlotState::Reserved)
                }
            };
            self.saw_reserved
                .store(reserved, std::sync::atomic::Ordering::SeqCst);
            self.entered.wait();
            self.release.wait();
            Ok(())
        }
    }

    #[test]
    fn finish_keeps_the_slot_reserved_until_the_sink_returns() {
        let _serial = logging_test_lock();
        let root = unique_root("finish-holds-slot");
        let session = RunLogSession::open(
            root.to_str().unwrap(),
            "gwas",
            "hold1",
            RunLogPolicy::default(),
        );
        assert!(session.owned);

        let entered = std::sync::Arc::new(std::sync::Barrier::new(2));
        let release = std::sync::Arc::new(std::sync::Barrier::new(2));
        let saw_reserved = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        {
            let mut guard = slot().lock().unwrap_or_else(|err| err.into_inner());
            let SlotState::Open(inner) = &mut guard.state else {
                panic!("the open session occupies the slot");
            };
            inner.sink = Box::new(BlockingFinishSink {
                entered: std::sync::Arc::clone(&entered),
                release: std::sync::Arc::clone(&release),
                saw_reserved: std::sync::Arc::clone(&saw_reserved),
            });
        }

        let finish = std::thread::spawn(move || {
            session.finish(RunLogOutcome::Success);
        });
        entered.wait();
        assert!(
            saw_reserved.load(std::sync::atomic::Ordering::SeqCst),
            "finish must leave the slot unlocked and Reserved while the sink is in flight"
        );

        let during = RunLogSession::open(
            root.to_str().unwrap(),
            "gwas",
            "hold2",
            RunLogPolicy::default(),
        );
        assert!(
            !during.owned,
            "a second open during finish must stay console-only"
        );
        during.finish(RunLogOutcome::Success);
        assert!(
            !root.join("logs").join("gwas_run__hold2.log").exists(),
            "the refused open must not write a second log"
        );

        release.wait();
        finish.join().expect("finish thread");
        assert!(root.join("logs").join("gwas_run__hold1.log").is_file());

        let after = RunLogSession::open(
            root.to_str().unwrap(),
            "gwas",
            "hold3",
            RunLogPolicy::default(),
        );
        assert!(after.owned, "the slot is free once finish returns");
        after.finish(RunLogOutcome::Success);
        assert!(root.join("logs").join("gwas_run__hold3.log").is_file());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_second_cloud_open_stays_console_only_while_the_first_is_in_cloud_sink() {
        let _serial = logging_test_lock();
        let gate = segments::arm_cloud_sink_gate();

        let first = std::thread::spawn(|| {
            RunLogSession::open(
                "gs://bucket/out",
                "gwas",
                "cloud-hold",
                RunLogPolicy::default(),
            )
        });
        gate.entered.wait();

        let second = RunLogSession::open(
            "gs://bucket/out",
            "gwas",
            "cloud-hold-2",
            RunLogPolicy::default(),
        );
        assert!(
            !second.owned,
            "a second open during cloud_sink must stay console-only"
        );
        second.finish(RunLogOutcome::Success);

        gate.release.wait();
        let first = first.join().expect("first cloud open");
        // `gs://` builds a cloud sink; nothing in this lib binary accepts a
        // policy, so the open ends console-only. The claim under test is
        // the slot: the second open did not own a session while the first
        // was inside `cloud_sink`.
        first.finish(RunLogOutcome::Success);
    }

    struct LostReservationSink {
        published: std::sync::Arc<std::sync::atomic::AtomicBool>,
        shut_down: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    impl RunLogSink for LostReservationSink {
        fn shutdown(&mut self) -> Shutdown {
            self.shut_down
                .store(true, std::sync::atomic::Ordering::SeqCst);
            Shutdown::Exited
        }

        fn finish(&mut self, _outcome: &RunLogOutcome, _spool: &Path) -> Result<(), String> {
            self.published
                .store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
    }

    fn clear_reservation_before_confirm() {
        let mut guard = slot().lock().unwrap_or_else(|err| err.into_inner());
        if matches!(guard.state, SlotState::Reserved) {
            guard.state = SlotState::Empty;
        }
    }

    #[test]
    fn a_finish_that_lost_its_reservation_shuts_down_without_publishing() {
        let _serial = logging_test_lock();
        install_before_finish_confirm(clear_reservation_before_confirm);
        let root = unique_root("lost-reservation");
        let session = RunLogSession::open(
            root.to_str().unwrap(),
            "gwas",
            "lost1",
            RunLogPolicy::default(),
        );
        assert!(session.owned);

        let published = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let shut_down = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        {
            let mut guard = slot().lock().unwrap_or_else(|err| err.into_inner());
            let SlotState::Open(inner) = &mut guard.state else {
                panic!("the open session occupies the slot");
            };
            inner.sink = Box::new(LostReservationSink {
                published: std::sync::Arc::clone(&published),
                shut_down: std::sync::Arc::clone(&shut_down),
            });
        }

        session.finish(RunLogOutcome::Failed("boom".to_string()));
        // The hook cleared the reservation and this finish did not restore
        // it. Put the slot back so a later test in this process can open.
        {
            let mut guard = slot().lock().unwrap_or_else(|err| err.into_inner());
            if !matches!(guard.state, SlotState::Empty) {
                guard.state = SlotState::Empty;
            }
        }
        assert!(
            shut_down.load(std::sync::atomic::Ordering::SeqCst),
            "a lost reservation shuts the uploader down"
        );
        assert!(
            !published.load(std::sync::atomic::Ordering::SeqCst),
            "a lost reservation does not publish or delete parts"
        );
        let text =
            fs::read_to_string(root.join("logs").join("gwas_run__lost1.log")).unwrap_or_default();
        assert!(
            !text.contains("run failed:"),
            "the lost finish must not publish the outcome line: {text}"
        );
        let _ = fs::remove_dir_all(&root);
    }
}
