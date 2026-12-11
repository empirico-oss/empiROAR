//! Process-wide logging subscriber, driven by a resolved settings snapshot.
//!
//! One subscriber is installed once. It owns the `EnvFilter` and a fmt layer.
//! `log` records enter through `tracing_log::LogTracer`. Analysis crates keep
//! calling `log`. The run-log file is a process-global slot owned by
//! [`crate::run_log`], not a second logger.
//!
//! The engine itself reads no environment: [`init_logging_with`] translates a
//! resolved [`ResolvedSettings`] snapshot (level, format, target,
//! file tee, each with its settings provenance) into the subscriber, the
//! console writer, and the file tee. The no-argument adapters
//! [`init_logging`]/[`init_quiet_logging`] capture the environment once and
//! resolve it through the settings resolver before applying it.
//!
//! Ownership contract (the settings branch's, re-hosted on this engine): an
//! equivalent later request is idempotent — it re-syncs the file tee, which
//! reopens the file after an unlink; an incompatible later request is refused
//! by name with both configurations; an unopenable or remote (`://`) log file
//! at first apply is a named error and nothing is installed.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, Once, OnceLock};

use empiroar_settings::{
    resolve_settings, EnvMap, ExplicitSettings, LogFormat, LogTarget, ResolveInputs,
    ResolvedSettings, Sourced,
};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::reload;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::EnvFilter;

static INSTALL_ONCE: Once = Once::new();
/// Serializes [`init_logging_with`]. Two first-time calls otherwise publish,
/// then the `call_once` winner installs its own filter over the loser's.
static INIT_LOCK: Mutex<()> = Mutex::new(());
/// Rendered failure of the one subscriber-install attempt, if it failed. An
/// external `try_init` failure never clears, so every later first apply is
/// refused with the same named error instead of half-applying.
static INSTALL_FAILURE: Mutex<Option<String>> = Mutex::new(None);
/// Reload handle for the subscriber's `EnvFilter`. Exists after the first
/// successful install; the filter is re-published on every later apply so a
/// reset test process reuses the same subscriber.
static FILTER_RELOAD: Mutex<Option<reload::Handle<EnvFilter, tracing_subscriber::Registry>>> =
    Mutex::new(None);
/// The applied configuration record: the values the process is running with,
/// with their settings provenance. [`applied_configuration`] is the one reader
/// outside this module (the run-log banner).
static APPLIED: Mutex<Option<LoggingConfiguration>> = Mutex::new(None);
/// Format chosen by the applied snapshot, read per event so an
/// environment change after init never leaks into the rendered lines.
static FORMAT_JSON: AtomicBool = AtomicBool::new(false);

fn gcp_severity(level: tracing::Level) -> &'static str {
    match level {
        tracing::Level::TRACE | tracing::Level::DEBUG => "DEBUG",
        tracing::Level::INFO => "INFO",
        tracing::Level::WARN => "WARNING",
        tracing::Level::ERROR => "ERROR",
    }
}

#[derive(Default)]
struct MessageVisitor {
    message: String,
}

impl tracing::field::Visit for MessageVisitor {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            let rendered = format!("{value:?}");
            self.message = rendered
                .strip_prefix('"')
                .and_then(|rest| rest.strip_suffix('"'))
                .unwrap_or(&rendered)
                .to_string();
        }
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        if field.name() == "message" {
            self.message = value.to_string();
        }
    }
}

fn event_message(event: &tracing::Event<'_>) -> String {
    let mut visitor = MessageVisitor::default();
    event.record(&mut visitor);
    visitor.message
}

/// Plain line: `[2026-09-24 18:01:02][INFO] message`. No target. Scrapers match
/// this shape. `trace_id=` is prefixed when the span has one.
pub fn format_plain_line(level: tracing::Level, message: &str) -> String {
    format_plain_line_with_trace(level, message, None)
}

pub fn format_plain_line_with_trace(
    level: tracing::Level,
    message: &str,
    trace_id: Option<&str>,
) -> String {
    let prefix = trace_prefix(trace_id);
    format!(
        "{prefix}[{}][{}] {message}",
        chrono::Local::now().format("%Y-%m-%d %H:%M:%S"),
        gcp_severity(level)
    )
}

/// JSON line. `message` is escaped with `serde_json`.
pub fn format_json_line(level: tracing::Level, target: &str, message: &str) -> String {
    format_json_line_with_trace(level, target, message, None)
}

pub fn format_json_line_with_trace(
    level: tracing::Level,
    target: &str,
    message: &str,
    trace_id: Option<&str>,
) -> String {
    let mut value = serde_json::json!({
        "severity": gcp_severity(level),
        "timestamp": chrono::Local::now().format("%Y-%m-%dT%H:%M:%S%.3f%:z").to_string(),
        "target": target,
        "message": message,
    });
    if let Some(trace_id) = trace_id {
        value["trace_id"] = serde_json::Value::String(trace_id.to_owned());
    }
    value.to_string()
}

fn trace_prefix(trace_id: Option<&str>) -> String {
    trace_id
        .map(|trace_id| format!("trace_id={trace_id} "))
        .unwrap_or_default()
}

fn sync_log_max_level(level: &str) {
    log::set_max_level(log::LevelFilter::from_str(level).expect("a resolved root log level"));
}

fn build_filter(level: &str) -> EnvFilter {
    EnvFilter::try_new(level).expect("a resolved root log level")
}

fn publish_filter(filter: EnvFilter) {
    let Some(handle) = FILTER_RELOAD.lock().ok().and_then(|guard| guard.clone()) else {
        return;
    };
    if let Err(err) = handle.reload(filter) {
        eprintln!("empiroar: logging filter reload failed: {err}");
    }
}

/// Bound of the lossy console queue. A stalled stderr pipe fills this queue;
/// further lines are dropped and the compute thread still returns.
///
/// The file tee and the run-log session spool use the same
/// bound. A full queue drops the line.
pub const CONSOLE_QUEUE_BOUND: usize = 128_000;

/// Lossy console writer. `tracing-appender`'s worker owns the real stderr or
/// stdout write. A full queue drops the line. A blocked pipe stalls that
/// worker, not the compute thread that enqueued the line.
///
/// The file tee and the run-log spool are separate queues. The file worker
/// is not the console worker, so a slow disk does not fill the stderr queue.
/// A failure to open the file leaves the console writer alone. [`TeeWriter`]
/// clones the published queue on each write, so a later apply can swap the
/// destination without a second subscriber. The lookup is the same short
/// handle clone the session queue takes; the enqueue stays lossy.
///
/// The run-log spool is a third queue, attached after this subscriber is
/// installed. [`TeeWriter`] looks that slot up on each write too. Capturing
/// it here would freeze `None` from init, which runs before dispatch opens
/// the session.
#[derive(Clone)]
struct ConsoleHandle {
    inner: tracing_appender::non_blocking::NonBlocking,
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for ConsoleHandle {
    type Writer = TeeWriter;

    fn make_writer(&'a self) -> Self::Writer {
        TeeWriter {
            console: self.inner.clone(),
            file: file_queue(),
            session: session_queue(),
        }
    }
}

struct TeeWriter {
    console: tracing_appender::non_blocking::NonBlocking,
    file: Option<tracing_appender::non_blocking::NonBlocking>,
    session: Option<tracing_appender::non_blocking::NonBlocking>,
}

impl Write for TeeWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let written = self.console.write(buf)?;
        let line = &buf[..written];
        if let Some(file) = &mut self.file {
            let _ = file.write_all(line);
        }
        if let Some(session) = &mut self.session {
            let _ = session.write_all(line);
        }
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.console.flush()?;
        if let Some(file) = &mut self.file {
            let _ = file.flush();
        }
        if let Some(session) = &mut self.session {
            let _ = session.flush();
        }
        Ok(())
    }
}

type SessionQueue = tracing_appender::non_blocking::NonBlocking;

fn session_slot() -> &'static Mutex<Option<SessionQueue>> {
    static SLOT: OnceLock<Mutex<Option<SessionQueue>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

fn session_queue() -> Option<SessionQueue> {
    session_slot()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .clone()
}

/// Attach the run-log worker. A previous attachment is replaced so a finished
/// file stops receiving lines. The caller drops the returned guard after it
/// has stopped accepting lines; that drop flushes the worker.
pub fn attach_session_queue(writer: File) -> tracing_appender::non_blocking::WorkerGuard {
    let (queue, guard) = non_blocking_writer(writer);
    let mut slot = session_slot().lock().unwrap_or_else(|err| err.into_inner());
    *slot = Some(queue);
    guard
}

/// Stop accepting lines into the session queue. Dropping the [`WorkerGuard`]
/// from [`attach_session_queue`] is what flushes the worker.
pub fn detach_session_queue() {
    if let Ok(mut slot) = session_slot().lock() {
        *slot = None;
    }
}

type FileQueue = tracing_appender::non_blocking::NonBlocking;

struct FileTee {
    path: Option<PathBuf>,
    queue: Option<FileQueue>,
    /// Lives until the next swap. Dropped only after the slot no longer
    /// points at it, so a writer that already cloned the queue can finish.
    guard: Option<tracing_appender::non_blocking::WorkerGuard>,
}

fn file_slot() -> &'static Mutex<FileTee> {
    static SLOT: OnceLock<Mutex<FileTee>> = OnceLock::new();
    SLOT.get_or_init(|| {
        Mutex::new(FileTee {
            path: None,
            queue: None,
            guard: None,
        })
    })
}

fn file_queue() -> Option<FileQueue> {
    file_slot()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .queue
        .clone()
}

/// Point the file tee at `wanted`. An unchanged open path keeps its file.
/// `None` closes the tee. A path that cannot be opened warns and leaves the
/// previous destination in place, so a failed swap does not drop lines that
/// were already being teed. The analysis continues either way.
///
/// The same path string is not enough. A rename or unlink leaves the worker
/// on the old inode, so a missing directory entry or a changed file id
/// reopens. The file is opened before the slot lock. The lock is the same
/// short clone the session queue takes on each formatted line; it is not
/// held across the open.
fn sync_file_tee(wanted: Option<&Path>) {
    let unchanged = {
        let slot = file_slot().lock().unwrap_or_else(|err| err.into_inner());
        slot.path.as_deref() == wanted
            && (wanted.is_none() || (slot.queue.is_some() && tee_identity_matches(wanted)))
    };
    if unchanged {
        return;
    }
    let (queue, guard) = open_file_queue(wanted);
    // A failed open warns inside `open_file_queue` and leaves the previous
    // destination in place.
    if wanted.is_some() && queue.is_none() {
        return;
    }
    let mut slot = file_slot().lock().unwrap_or_else(|err| err.into_inner());
    slot.path = wanted.map(Path::to_path_buf);
    slot.queue = queue;
    let previous = std::mem::replace(&mut slot.guard, guard);
    drop(slot);
    drop(previous);
    remember_tee_identity(wanted);
}

fn non_blocking_writer<W>(
    writer: W,
) -> (
    tracing_appender::non_blocking::NonBlocking,
    tracing_appender::non_blocking::WorkerGuard,
)
where
    W: io::Write + Send + 'static,
{
    tracing_appender::non_blocking::NonBlockingBuilder::default()
        .buffered_lines_limit(CONSOLE_QUEUE_BOUND)
        .lossy(true)
        .finish(writer)
}

/// The installed console worker's join handle.
///
/// `console_handle` runs once per process (inside `INSTALL_ONCE`), so this
/// slot holds the one guard. It stays `Some` for the process's lifetime so
/// the worker keeps draining console lines for embedders; the CLI binary
/// takes it at exit via [`flush_log_workers`].
static CONSOLE_WORKER_GUARD: OnceLock<Mutex<Option<tracing_appender::non_blocking::WorkerGuard>>> =
    OnceLock::new();

fn console_worker_guard_slot() -> &'static Mutex<Option<tracing_appender::non_blocking::WorkerGuard>>
{
    CONSOLE_WORKER_GUARD.get_or_init(|| Mutex::new(None))
}

/// The console writer for the target the applied configuration selected.
///
/// The target is install-time: the writer is created exactly once, inside the
/// one subscriber install, from the first applied configuration.
fn console_handle(stdout: bool) -> ConsoleHandle {
    let (inner, guard) = if stdout {
        non_blocking_writer(io::stdout())
    } else {
        non_blocking_writer(io::stderr())
    };
    // The worker lives for the process: the guard is kept in a slot rather
    // than forgotten, so [`flush_log_workers`] can join it on CLI exit.
    *console_worker_guard_slot()
        .lock()
        .unwrap_or_else(|err| err.into_inner()) = Some(guard);
    ConsoleHandle { inner }
}

/// Join the `--log` file-tee worker so every line already enqueued is on
/// disk, then reopen the same path.
///
/// The tee worker is asynchronous. A caller that reads the file as soon as
/// the last `log` call returns races that worker: under the CI profile the
/// ERROR line is still in the queue when the read happens, so the file is
/// empty. Dropping the [`WorkerGuard`] is the join, the same one
/// [`flush_log_workers`] uses at process exit. The console worker stays
/// installed — an embedder's process keeps running — and the applied path
/// is put back so a later line still tees.
///
/// A tee that was never opened is a no-op. The run-log session spool is
/// not this worker; its own guard still flushes the per-run file.
pub fn flush_file_tee() {
    let previous = {
        let mut slot = file_slot().lock().unwrap_or_else(|err| err.into_inner());
        let path = slot.path.clone();
        let queue = slot.queue.take();
        let guard = slot.guard.take();
        // Clear the path before the join so a line formatted during the
        // drop cannot enqueue into the worker being stopped. `sync_file_tee`
        // below puts the same path back.
        slot.path = None;
        (path, queue, guard)
    };
    drop(previous.1);
    drop(previous.2);
    if let Some(path) = previous.0.as_deref() {
        sync_file_tee(Some(path));
    }
}

/// Join every process-lifetime log worker so every enqueued line is
/// written before the CLI process tears down.
///
/// Two workers outlive the run that filled them, and both are async: the
/// console worker and the `--log` file tee. A process that exits right
/// after its last line — `process::exit` skips destructors, and even a
/// normal return races the threads — kills them before they drain their
/// queues, so the terminal lines are lost. Both CLI mains drop
/// [`LogWorkersDrainGuard`] before `process::exit`, after all dispatch
/// output is enqueued. Dropping each [`WorkerGuard`] is what joins its worker, and
/// tracing-appender bounds that join internally (a 100 ms shutdown send
/// and a 1 s flush wait), so a stalled destination delays the exit
/// briefly rather than hanging it.
///
/// The file tee is retired first — path, queue, and guard together, the
/// same atomic slot swap [`sync_file_tee`] performs — so no line can be
/// enqueued into a worker that is being stopped, and its guard is dropped
/// before the console guard: the tee writer writes the console copy first,
/// so the console worker is the one that can still be accepting lines
/// while the file worker drains.
///
/// The run-log session spool is *not* touched: its queue is attached by
/// [`attach_session_queue`] and its guard is owned and dropped by the
/// session itself, so draining the process workers never truncates an
/// open run session. An embedder must not call this: its process stays
/// alive, and lines written after the join would be lossy-dropped by the
/// stopped workers (a lossy worker accepts the write and drops the line
/// rather than erroring, so the tee writer's other copies still land).
/// Idempotent — a second call finds both slots empty and does nothing.
pub fn flush_log_workers() {
    let file = {
        let mut slot = file_slot().lock().unwrap_or_else(|err| err.into_inner());
        std::mem::replace(
            &mut *slot,
            FileTee {
                path: None,
                queue: None,
                guard: None,
            },
        )
    };
    remember_tee_identity(None);
    drop(file.guard);
    let console = console_worker_guard_slot()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .take();
    drop(console);
}

/// Drop guard that joins the process-lifetime log workers on every exit
/// path out of a CLI `main` — including a panic unwind.
///
/// A straight-line drop of this guard covers the ordinary exits:
/// `process::exit` skips destructors, so both CLI mains drop the guard
/// before they call it. A panic in dispatch — including a rayon worker
/// panic re-raised on the main thread — unwinds out of `main` without
/// reaching that drop, and the lines enqueued just before the panic are
/// exactly the context a post-mortem needs. The CLI mains hold this guard
/// across their body, so the unwind drops it and its [`Drop`] performs the
/// same [`flush_log_workers`] call. A `process::exit` taken while the guard
/// is still alive skips that drain; the parse-time exits do that, and they
/// do it before any line is enqueued.
///
/// `process::exit` skips destructors, so both CLI mains drop the guard
/// explicitly before exiting. A panic unwind still drops it when the scope
/// ends. Both drains are idempotent,
/// and the parse-time exits that happen before any logger exists simply
/// never drop the guard — nothing has been enqueued, so there is nothing
/// to drain.
///
/// An embedder must not hold this guard for the same reason it must not
/// call [`flush_log_workers`]: its process stays alive, and the stopped
/// workers drop later lines lossily.
///
/// # Examples
///
/// ```
/// use empiroar_runtime::logging::LogWorkersDrainGuard;
///
/// let _drain = LogWorkersDrainGuard;
/// // Dispatch runs here: a panic unwinding past this point still drains.
/// drop(_drain); // the explicit pre-`process::exit` drop a CLI main makes
/// ```
pub struct LogWorkersDrainGuard;

impl Drop for LogWorkersDrainGuard {
    fn drop(&mut self) {
        flush_log_workers();
    }
}

fn open_file_queue(
    path: Option<&Path>,
) -> (
    Option<tracing_appender::non_blocking::NonBlocking>,
    Option<tracing_appender::non_blocking::WorkerGuard>,
) {
    let Some(path) = path else {
        return (None, None);
    };
    match open_log_file(path) {
        Ok(file) => {
            let (writer, guard) = non_blocking_writer(file);
            (Some(writer), Some(guard))
        }
        Err(err) => {
            eprintln!(
                "empiroar: log file {} could not be opened ({err}); continuing without it.",
                path.display()
            );
            (None, None)
        }
    }
}

fn file_identity(meta: &fs::Metadata) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    (meta.dev(), meta.ino())
}

/// `true` when `path` is the directory entry the tee last opened.
///
/// A matching path string with a missing entry, or a different device and
/// inode, means the worker is still appending to the old file.
fn tee_identity_matches(path: Option<&Path>) -> bool {
    let Some(path) = path else {
        return true;
    };
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    let Some(opened) = opened_tee_identity() else {
        return false;
    };
    file_identity(&meta) == opened
}

fn tee_identity_slot() -> &'static Mutex<Option<(u64, u64)>> {
    static SLOT: OnceLock<Mutex<Option<(u64, u64)>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

fn opened_tee_identity() -> Option<(u64, u64)> {
    *tee_identity_slot()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
}

fn remember_tee_identity(path: Option<&Path>) {
    let identity = path
        .and_then(|path| fs::metadata(path).ok())
        .map(|meta| file_identity(&meta));
    *tee_identity_slot()
        .lock()
        .unwrap_or_else(|err| err.into_inner()) = identity;
}

fn open_log_file(path: &Path) -> io::Result<File> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    File::options().create(true).append(true).open(path)
}

fn path_is_uri(path: &Path) -> bool {
    path.to_str().is_some_and(|text| text.contains("://"))
}

fn install_subscriber(console: ConsoleHandle, filter: EnvFilter) -> anyhow::Result<()> {
    let _ = tracing_log::LogTracer::init();
    let (filter, handle) = reload::Layer::new(filter);
    if let Ok(mut slot) = FILTER_RELOAD.lock() {
        *slot = Some(handle);
    }
    let layer = tracing_subscriber::fmt::layer()
        .with_ansi(false)
        .with_target(false)
        .with_writer(console)
        .event_format(EmpiroarFormat);
    let subscriber = tracing_subscriber::registry().with(filter).with(layer);
    // The OpenTelemetry layer is the other layer of this same subscriber.
    // Its tracer reads the global provider, which `init_tracing` sets later.
    // That call does not install a second subscriber.
    #[cfg(feature = "otel")]
    let subscriber = subscriber.with(otel_layer());
    subscriber.try_init().map_err(|err| anyhow::anyhow!(err))?;
    Ok(())
}

/// OpenTelemetry layer bound to the process-global tracer.
///
/// Installed beside the fmt layer on the one subscriber. The subscriber type
/// is inferred at the `.with` call. `opentelemetry::global::tracer` reads the
/// provider `init_tracing` sets, including a provider set after this layer.
/// Before that call the provider is a noop, so spans are not exported.
#[cfg(feature = "otel")]
pub fn otel_layer<S>(
) -> tracing_opentelemetry::OpenTelemetryLayer<S, opentelemetry::global::BoxedTracer>
where
    S: tracing::Subscriber + for<'span> tracing_subscriber::registry::LookupSpan<'span>,
{
    tracing_opentelemetry::layer().with_tracer(opentelemetry::global::tracer("empiroar"))
}

/// Fmt event that renders plain lines, or JSON when the applied snapshot
/// selected the JSON format.
pub struct EmpiroarFormat;

impl<S, N> tracing_subscriber::fmt::FormatEvent<S, N> for EmpiroarFormat
where
    S: tracing::Subscriber + for<'lookup> tracing_subscriber::registry::LookupSpan<'lookup>,
    N: for<'writer> tracing_subscriber::fmt::FormatFields<'writer> + 'static,
{
    fn format_event(
        &self,
        ctx: &tracing_subscriber::fmt::FmtContext<'_, S, N>,
        mut writer: tracing_subscriber::fmt::format::Writer<'_>,
        event: &tracing::Event<'_>,
    ) -> std::fmt::Result {
        let message = event_message(event);
        let level = *event.metadata().level();
        let trace_id = span_trace_id(ctx.lookup_current());
        let line = if FORMAT_JSON.load(Ordering::Relaxed) {
            format_json_line_with_trace(
                level,
                event.metadata().target(),
                &message,
                trace_id.as_deref(),
            )
        } else {
            format_plain_line_with_trace(level, &message, trace_id.as_deref())
        };
        writeln!(writer, "{line}")
    }
}

/// `trace_id` of the current span, when the OpenTelemetry layer has recorded one.
///
/// `tracing-opentelemetry` 0.33 made its per-span `OtelData` private and instead
/// activates the span's OpenTelemetry context on the entering thread (the layer
/// default), so the attached context is authoritative here. It also covers the
/// `opentelemetry::global::tracer` spans the CLI opens around a command.
fn span_trace_id<S>(span: Option<tracing_subscriber::registry::SpanRef<'_, S>>) -> Option<String>
where
    S: tracing::Subscriber + for<'lookup> tracing_subscriber::registry::LookupSpan<'lookup>,
{
    #[cfg(feature = "otel")]
    {
        let _ = span;
        crate::telemetry::current_trace_id()
    }
    #[cfg(not(feature = "otel"))]
    {
        let _ = span;
        None
    }
}

/// The effective logging configuration of one apply request — or of the
/// configuration already applied process-wide — with every value's safe
/// provenance label.
///
/// This is the unit the conflict check compares and reports. Two
/// configurations are equivalent when their effective values (filter
/// directive, format, target, log file) agree; the sources and the quiet
/// profile are labels for diagnostics, not identity, so the same values
/// arriving from a different tier re-apply idempotently.
///
/// # Examples
///
/// ```
/// use empiroar_runtime::logging::LoggingConfiguration;
///
/// let configuration = LoggingConfiguration::default();
/// // The unset default: no value was requested from any tier.
/// assert_eq!(configuration.filter.value, "info");
/// assert_eq!(configuration.file.value, None);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoggingConfiguration {
    /// Effective Rust root level and where it came from.
    pub filter: Sourced<String>,
    /// Output format and where it came from.
    pub format: Sourced<LogFormat>,
    /// Output target and where it came from.
    pub target: Sourced<LogTarget>,
    /// Resolved explicit log file (any tier) and where it came from; `None`
    /// means no file tee.
    pub file: Sourced<Option<PathBuf>>,
    /// Echo of the resolution profile that shaped the default level.
    pub quiet: bool,
}

impl Default for LoggingConfiguration {
    /// The unset default request: `info`/plain/stderr/no file, all defaults.
    fn default() -> Self {
        LoggingConfiguration {
            filter: Sourced::new("info".to_owned(), empiroar_settings::Source::Default),
            format: Sourced::new(LogFormat::Plain, empiroar_settings::Source::Default),
            target: Sourced::new(LogTarget::Stderr, empiroar_settings::Source::Default),
            file: Sourced::new(None, empiroar_settings::Source::Default),
            quiet: false,
        }
    }
}

impl std::fmt::Display for LoggingConfiguration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let file = self
            .file
            .value
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "unset".to_owned());
        write!(
            f,
            "filter {} ({}), format {} ({}), target {} ({}), log file {} ({})",
            self.filter.value,
            self.filter.source,
            self.format.value.as_str(),
            self.format.source,
            self.target.value.as_str(),
            self.target.source,
            file,
            self.file.source,
        )?;
        if self.quiet {
            write!(f, ", quiet profile")?;
        }
        Ok(())
    }
}

/// Everything that can go wrong applying a resolved logging snapshot to the
/// process-wide subscriber.
///
/// Producing one of these never terminates the process: the caller — an
/// entry point, or an embedding host such as Python through PyO3 — decides
/// how to report the failure (the CLI exits 2; PyO3 raises
/// `ProcessSettingsError`).
#[derive(Debug)]
pub enum LoggingInitError {
    /// The resolved log file could not be opened. Nothing is installed when
    /// this is returned: the caller sees the process exactly as it was.
    LogFileOpen {
        /// The path that failed to open.
        path: PathBuf,
        /// The underlying open failure.
        source: std::io::Error,
    },
    /// The resolved log file is a remote URI (`://`). A URI scheme is not a
    /// local file; per-run remote logs belong to the run log beside the
    /// output, not to the process file tee.
    RemoteLogFile {
        /// The refused path.
        path: PathBuf,
    },
    /// A later request disagrees with the configuration already applied to
    /// the process. The prior configuration stays in force.
    Incompatible {
        /// The configuration the process is already running with.
        applied: Box<LoggingConfiguration>,
        /// The refused request, with its own provenance labels.
        requested: Box<LoggingConfiguration>,
    },
    /// The global default subscriber was installed outside this module, so
    /// empiroar's fmt layer cannot be installed. The payload is the
    /// rendered `TryInitError`.
    ExternalSubscriberInstalled(String),
}

impl std::fmt::Display for LoggingInitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoggingInitError::LogFileOpen { path, source } => {
                write!(
                    f,
                    "log file {} could not be opened: {source}",
                    path.display()
                )
            }
            LoggingInitError::RemoteLogFile { path } => {
                write!(
                    f,
                    "log file {} is not a local path; a URI scheme is not a file (per-run \
                     remote logs belong to the run log beside the output root)",
                    path.display()
                )
            }
            LoggingInitError::Incompatible { applied, requested } => write!(
                f,
                "process logging is already initialized with {applied}; the later request \
                 ({requested}) is incompatible and was not applied — pass an equivalent \
                 configuration, or start a separate process for different logging settings"
            ),
            LoggingInitError::ExternalSubscriberInstalled(source) => write!(
                f,
                "logging was already initialized from outside empiroar's logging module; \
                 cannot install the subscriber ({source})"
            ),
        }
    }
}

impl std::error::Error for LoggingInitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LoggingInitError::LogFileOpen { source, .. } => Some(source),
            LoggingInitError::RemoteLogFile { .. }
            | LoggingInitError::Incompatible { .. }
            | LoggingInitError::ExternalSubscriberInstalled(_) => None,
        }
    }
}

/// The configuration applied to the process, for the run-log banner.
///
/// `None` before the first successful [`init_logging_with`].
pub(crate) fn applied_configuration() -> Option<LoggingConfiguration> {
    APPLIED
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .clone()
}

/// Extract the engine-relevant configuration from a resolved snapshot.
fn requested_configuration(snapshot: &ResolvedSettings) -> LoggingConfiguration {
    let level = &snapshot.logging.level;
    LoggingConfiguration {
        filter: Sourced::new(level.value.as_rust_str().to_owned(), level.source.clone()),
        format: snapshot.logging.format.clone(),
        target: snapshot.logging.target.clone(),
        file: snapshot.logging.file.clone(),
        quiet: snapshot.quiet,
    }
}

/// Two configurations are equivalent when their effective values agree.
///
/// Sources and the quiet profile are labels, not identity: the same values
/// from a different tier — or a quiet resolution that produced the same
/// filter — are the same resource request and re-apply idempotently.
fn equivalent_effective(applied: &LoggingConfiguration, requested: &LoggingConfiguration) -> bool {
    applied.filter.value == requested.filter.value
        && applied.format.value == requested.format.value
        && applied.target.value == requested.target.value
        && applied.file.value == requested.file.value
}

/// Apply a resolved settings snapshot as the process logging configuration.
///
/// This is the typed entry of the logging owner. It translates the
/// snapshot's resolved level, format, target, and log file into
/// the one subscriber, the console writer, and the file tee **without
/// reading any environment variable** — the entry point captured the
/// environment once when it resolved the snapshot, and a mid-process
/// environment change must not leak into logging.
///
/// The first successful request installs the subscriber and records the
/// applied configuration. A later request with equivalent effective values —
/// whatever tier supplied them, and whatever the quiet profile was — is
/// idempotent: it re-publishes the filter and re-syncs the file tee, which
/// reopens the file after an unlink (a failed reopen warns and keeps the
/// previous tee). A later request with different effective values is refused
/// with [`LoggingInitError::Incompatible`] naming both configurations and
/// their sources; the previously applied configuration stays in force.
///
/// # Arguments
///
/// * `snapshot` — a resolved snapshot from any tier mix. Only
///   `snapshot.logging` and `snapshot.quiet` are consulted; the runtime and
///   BLAS sections belong to other resource owners.
///
/// # Errors
///
/// * [`LoggingInitError::RemoteLogFile`] when the resolved log file is a
///   URI (`://`). Nothing is installed.
/// * [`LoggingInitError::LogFileOpen`] when the resolved log file cannot be
///   opened. Nothing is installed, so an embedded host cannot be terminated
///   by a bad log path — the caller decides.
/// * [`LoggingInitError::Incompatible`] for a later, different request.
/// * [`LoggingInitError::ExternalSubscriberInstalled`] when another
///   subscriber owns the global default.
///
/// # Examples
///
/// ```
/// use empiroar_settings::{resolve_settings, EnvMap, ExplicitSettings, LogLevel, ResolveInputs};
/// use empiroar_runtime::logging::init_logging_with;
///
/// let env = EnvMap::default();
/// let snapshot = resolve_settings(ResolveInputs {
///     env: &env,
///     selected: None,
///     explicit: ExplicitSettings::new().with_log_level(LogLevel::Debug),
///     quiet: false,
/// })
/// .unwrap();
/// // Applying an equivalent snapshot again is idempotent (this doctest runs
/// // in its own process, so the first call is the process's only request).
/// init_logging_with(&snapshot).unwrap();
/// init_logging_with(&snapshot).unwrap();
/// ```
pub fn init_logging_with(snapshot: &ResolvedSettings) -> Result<(), LoggingInitError> {
    let requested = requested_configuration(snapshot);
    let _init = INIT_LOCK.lock().unwrap_or_else(|err| err.into_inner());
    if let Some(applied) = applied_configuration() {
        if equivalent_effective(&applied, &requested) {
            // Idempotent re-request: re-publish the filter into the installed
            // subscriber (the reload handle exists), and re-sync the file tee
            // so an unlinked file is reopened. A failed reopen warns inside
            // `sync_file_tee` and keeps the previous tee.
            publish_filter(build_filter(&requested.filter.value));
            sync_log_max_level(&requested.filter.value);
            FORMAT_JSON.store(
                matches!(requested.format.value, LogFormat::Json),
                Ordering::Relaxed,
            );
            sync_file_tee(requested.file.value.as_deref());
            return Ok(());
        }
        return Err(LoggingInitError::Incompatible {
            applied: Box::new(applied),
            requested: Box::new(requested),
        });
    }
    // First apply: every fallible step runs before anything is installed, so
    // a refused request leaves the process untouched (in a fresh process
    // `log::max_level()` is still `Off`).
    let file = match requested.file.value.as_ref() {
        Some(path) if path_is_uri(path) => {
            return Err(LoggingInitError::RemoteLogFile { path: path.clone() });
        }
        Some(path) => {
            Some(
                open_log_file(path).map_err(|source| LoggingInitError::LogFileOpen {
                    path: path.clone(),
                    source,
                })?,
            )
        }
        None => None,
    };
    // The validation open is dropped here: `sync_file_tee` opens its own
    // handle so the identity bookkeeping (reopen-on-unlink) has one path.
    drop(file);
    let filter = build_filter(&requested.filter.value);
    let format_json = matches!(requested.format.value, LogFormat::Json);
    let stdout = matches!(requested.target.value, LogTarget::Stdout);
    INSTALL_ONCE.call_once(|| {
        FORMAT_JSON.store(format_json, Ordering::Relaxed);
        let console = console_handle(stdout);
        if let Err(err) = install_subscriber(console, filter.clone()) {
            *INSTALL_FAILURE
                .lock()
                .unwrap_or_else(|err| err.into_inner()) = Some(err.to_string());
        }
    });
    if let Some(message) = INSTALL_FAILURE
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .clone()
    {
        return Err(LoggingInitError::ExternalSubscriberInstalled(message));
    }
    publish_filter(filter);
    sync_log_max_level(&requested.filter.value);
    FORMAT_JSON.store(format_json, Ordering::Relaxed);
    sync_file_tee(requested.file.value.as_deref());
    *APPLIED.lock().unwrap_or_else(|err| err.into_inner()) = Some(requested);
    Ok(())
}

/// Effective filter description written as the first line of a run log.
///
/// Reads the applied configuration (the filter plus its settings source), so
/// the banner describes what the process is actually running with; a session
/// opened before any apply writes `logging: not initialized`.
pub fn filter_banner() -> String {
    match applied_configuration() {
        Some(applied) => format!(
            "logging: {} ({})",
            applied.filter.value, applied.filter.source
        ),
        None => "logging: not initialized".to_owned(),
    }
}

/// Capture the process environment for the adapters' one resolution run.
///
/// Non-UTF-8 entries are skipped rather than panicking (`std::env::vars`
/// would): every logging input is a UTF-8 grammar, and a process must not die
/// over an unrelated malformed variable.
fn capture_process_environment() -> EnvMap {
    EnvMap::from_iter(
        std::env::vars_os()
            .filter_map(|(key, value)| Some((key.into_string().ok()?, value.into_string().ok()?))),
    )
}

/// Resolve the current environment and apply it (adapter shared by the two
/// no-argument entry points).
///
/// Failures print to stderr and leave any applied configuration untouched.
fn init_from_environment(quiet: bool) {
    let env = capture_process_environment();
    let snapshot = match resolve_settings(ResolveInputs {
        env: &env,
        selected: None,
        explicit: ExplicitSettings::new(),
        quiet,
    }) {
        Ok(snapshot) => snapshot,
        Err(error) => {
            eprintln!("empiroar: logging settings could not be resolved: {error}");
            return;
        }
    };
    if let Err(error) = init_logging_with(&snapshot) {
        eprintln!("empiroar: logging initialization failed: {error}");
    }
}

/// Initialize logging from the current process environment (normal profile).
///
/// Env inputs, resolved through the settings resolver (see the settings
/// crate's contract for the full table):
/// - `EMPIROAR_LOG_LEVEL`: one root level (default `INFO`); accepts level
///   names case-insensitively. Module filters are invalid.
/// - `EMPIROAR_LOG_FORMAT`: `plain` (default) or `json`.
/// - `EMPIROAR_LOG_TARGET`: `stderr` (default) or `stdout`.
/// - `EMPIROAR_LOG_FILE`: when set to a non-empty path, tee logs to that
///   file. A remote URI or an unopenable path fails the init by name.
///
/// Resolution failures and init failures (an unopenable log file, an
/// incompatible re-request) print to stderr; a refused request leaves the
/// previously applied configuration in force.
pub fn init_logging() {
    init_from_environment(false);
}

/// As [`init_logging`], with a default level of `WARNING` instead of `INFO`
/// when `EMPIROAR_LOG_LEVEL` is unset.
pub fn init_quiet_logging() {
    init_from_environment(true);
}

/// Reset the applied-configuration tracker for the next in-crate test.
///
/// The subscriber is deliberately kept: the global default can be installed
/// only once per process, so later tests re-publish into it exactly as a
/// later apply in one process would. Only the tracked configuration — the
/// part whose conflict rules are under test — is cleared, plus the file tee.
#[doc(hidden)]
pub fn reset_applied_logging_for_tests() {
    *APPLIED.lock().unwrap_or_else(|err| err.into_inner()) = None;
    sync_file_tee(None);
}

#[cfg(test)]
mod tests;
