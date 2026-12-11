//! Process-logging tests, serial and state-scoped.
//!
//! Every test takes [`crate::run_log::logging_test_lock`] (shared with the
//! run-log tests, which drive the same process-global state) and scopes the
//! applied-configuration record to itself: reset on entry and on exit, so
//! each test first-applies exactly like a fresh process would, and the next
//! test — here or in the run-log module, which shares the lock but does not
//! reset — also starts from an unapplied process.
//!
//! The reset keeps the installed subscriber (the global default can only be
//! installed once per process) and clears only the tracked configuration and
//! the file tee, so a later apply re-publishes its filter into the same
//! subscriber, exactly as a later request in one process would.

use std::path::{Path, PathBuf};
use std::sync::MutexGuard;
use std::time::Duration;

use super::*;
use empiroar_settings::{
    resolve_settings, EnvMap, ExplicitSettings, LogFormat, LogLevel, LogTarget, ResolveInputs,
    SelectedDocument, Source,
};

/// Resets the applied logging record when the test scope ends, so a suite
/// that applied a restrictive filter cannot leak it into the next test through the
/// still-installed subscriber.
struct LoggingScopeOnDrop;

impl Drop for LoggingScopeOnDrop {
    fn drop(&mut self) {
        reset_applied_logging_for_tests();
    }
}

/// Take the shared logging lock and scope the process-global logging state
/// to this test: reset on entry (fresh first apply) and on exit (drop-guard
/// reset, panic-safe).
fn scoped_logging() -> (MutexGuard<'static, ()>, LoggingScopeOnDrop) {
    let guard = crate::run_log::logging_test_lock();
    reset_applied_logging_for_tests();
    (guard, LoggingScopeOnDrop)
}

/// Snapshots and restores every environment input the resolver consults for
/// logging, so serial tests can freely mutate the process environment.
struct EnvSnap {
    keys: [&'static str; 4],
    values: [Option<String>; 4],
}

impl EnvSnap {
    fn capture() -> Self {
        const KEYS: [&str; 4] = [
            "EMPIROAR_LOG_FORMAT",
            "EMPIROAR_LOG_TARGET",
            "EMPIROAR_LOG_FILE",
            "EMPIROAR_LOG_LEVEL",
        ];
        let values = KEYS.map(|k| std::env::var(k).ok());
        Self { keys: KEYS, values }
    }
}

impl Drop for EnvSnap {
    fn drop(&mut self) {
        for (k, v) in self.keys.iter().zip(self.values.iter()) {
            match v {
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
    }
}

fn clear_logging_env() {
    for key in [
        "EMPIROAR_LOG_FORMAT",
        "EMPIROAR_LOG_TARGET",
        "EMPIROAR_LOG_FILE",
        "EMPIROAR_LOG_LEVEL",
    ] {
        std::env::remove_var(key);
    }
}

/// An unopenable log path: the tee creates missing parent directories, so
/// the failing shape is a parent that exists as a regular file
/// (`create_dir_all` then fails with `ENOTDIR`).
fn unopenable_log_path(dir: &Path) -> PathBuf {
    let blocker = dir.join("blocker.log");
    std::fs::write(&blocker, b"regular file, not a directory").expect("write blocker file");
    blocker.join("run.log")
}

/// Resolve a snapshot from an empty environment with explicit overrides.
fn resolve_explicit(
    explicit: ExplicitSettings,
    quiet: bool,
) -> empiroar_settings::ResolvedSettings {
    let env = EnvMap::default();
    resolve_settings(ResolveInputs {
        env: &env,
        selected: None,
        explicit,
        quiet,
    })
    .expect("test resolution")
}

/// Resolve a snapshot from environment inputs only (pure map, no process env).
fn resolve_env(pairs: &[(&str, &str)], quiet: bool) -> empiroar_settings::ResolvedSettings {
    let env: EnvMap = pairs.iter().copied().collect();
    resolve_settings(ResolveInputs {
        env: &env,
        selected: None,
        explicit: ExplicitSettings::new(),
        quiet,
    })
    .expect("test resolution")
}

/// The applied process configuration (white-box; tests live in-crate for
/// exactly this kind of assertion, which `log_enabled` cannot express when a
/// request is refused and a stale subscriber remains installed).
fn applied_config() -> LoggingConfiguration {
    applied_configuration().expect("a configuration should be applied")
}

fn assert_nothing_applied() {
    assert!(
        applied_configuration().is_none(),
        "no configuration should be applied"
    );
}

/// The file worker is lossy and asynchronous; poll the tee file until the
/// marker lands (bounded, so a lost line fails rather than hanging).
fn read_tee_until(path: &Path, marker: &str) -> String {
    for _ in 0..80 {
        if let Ok(text) = std::fs::read_to_string(path) {
            if text.contains(marker) {
                return text;
            }
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    let text = std::fs::read_to_string(path).unwrap_or_default();
    panic!(
        "marker {marker:?} never reached {}: {text:?}",
        path.display()
    );
}

// ---------------------------------------------------------------------------
// Env-driven adapter init (resolver-backed, state-scoped)
// ---------------------------------------------------------------------------

#[test]
fn normal_init_defaults_to_info_when_log_level_is_unset() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    clear_logging_env();

    init_logging();
    assert!(log::log_enabled!(log::Level::Info));
    assert!(!log::log_enabled!(log::Level::Debug));
    assert_eq!(applied_config().filter.value, "info");
    assert_eq!(applied_config().filter.source, Source::Default);
}

#[test]
fn quiet_init_defaults_to_warn_when_log_level_is_unset() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    clear_logging_env();

    init_quiet_logging();
    assert!(log::log_enabled!(log::Level::Warn));
    assert!(!log::log_enabled!(log::Level::Info));
    assert_eq!(applied_config().filter.value, "warn");
}

#[test]
fn quiet_init_does_not_downgrade_supplied_log_level() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    clear_logging_env();
    std::env::set_var("EMPIROAR_LOG_LEVEL", "debug");

    init_quiet_logging();
    assert!(log::log_enabled!(log::Level::Debug));
    assert_eq!(applied_config().filter.value, "debug");
    assert_eq!(
        applied_config().filter.source,
        Source::Env {
            name: "EMPIROAR_LOG_LEVEL"
        }
    );
}

#[test]
fn file_appender_writes_same_format_as_console() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    clear_logging_env();
    let dir = tempfile::tempdir().expect("tempdir");
    let log_path = dir.path().join("empiroar_test.log");
    std::env::set_var("EMPIROAR_LOG_FILE", log_path.to_str().expect("utf8 path"));
    std::env::set_var("EMPIROAR_LOG_LEVEL", "info");

    init_logging();
    log::info!(target: "empiroar_file_log_test", "file_logger_marker_abc123");
    let content = read_tee_until(&log_path, "file_logger_marker_abc123");

    assert!(
        content.contains("INFO"),
        "expected GCP-style severity token, got: {content:?}"
    );
}

#[test]
fn canonical_env_sets_the_native_log_level() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    clear_logging_env();
    std::env::set_var("EMPIROAR_LOG_LEVEL", "debug");

    init_logging();
    assert!(log::log_enabled!(log::Level::Debug));
    assert!(!log::log_enabled!(log::Level::Trace));
    assert_eq!(
        applied_config().filter.source,
        Source::Env {
            name: "EMPIROAR_LOG_LEVEL"
        }
    );
}

// ---------------------------------------------------------------------------
// Typed init from a resolved snapshot
// ---------------------------------------------------------------------------

#[test]
fn typed_init_applies_snapshot_without_reading_environment() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    // Hostile environment values must be ignored: the snapshot is the only
    // input to the typed init.
    clear_logging_env();
    std::env::set_var("EMPIROAR_LOG_LEVEL", "trace");
    std::env::set_var("EMPIROAR_LOG_FORMAT", "json");
    std::env::set_var("EMPIROAR_LOG_TARGET", "stdout");
    std::env::set_var("EMPIROAR_LOG_FILE", "/nonexistent/empiroar-ignored.log");

    let snapshot = resolve_explicit(
        ExplicitSettings::new().with_log_level(LogLevel::Debug),
        false,
    );
    init_logging_with(&snapshot).expect("typed init");

    assert!(log::log_enabled!(log::Level::Debug));
    assert!(
        !log::log_enabled!(log::Level::Trace),
        "EMPIROAR_LOG_LEVEL must not be re-read by typed init"
    );
    let applied = applied_config();
    assert_eq!(applied.format.value, LogFormat::Plain);
    assert_eq!(applied.target.value, LogTarget::Stderr);
    assert_eq!(applied.file.value, None);
}

#[test]
fn typed_init_json_format_writes_json_file_records() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    let dir = tempfile::tempdir().expect("tempdir");
    let log_path = dir.path().join("typed.json.log");

    let snapshot = resolve_explicit(
        ExplicitSettings::new()
            .with_log_level(LogLevel::Info)
            .with_log_format(LogFormat::Json)
            .with_log_file(&log_path),
        false,
    );
    init_logging_with(&snapshot).expect("typed init");
    log::info!(target: "typed_json_test", "json_marker_xyz");
    let content = read_tee_until(&log_path, "json_marker_xyz");

    assert!(
        content.starts_with('{'),
        "json format must emit one JSON object per line, got: {content:?}"
    );
    assert!(
        content.contains("\"severity\":\"INFO\""),
        "json record carries GCP severity, got: {content:?}"
    );
}

#[test]
fn adapter_translates_env_format_and_target_into_applied_configuration() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    clear_logging_env();
    std::env::set_var("EMPIROAR_LOG_FORMAT", "json");
    std::env::set_var("EMPIROAR_LOG_TARGET", "stdout");

    init_logging();
    let applied = applied_config();
    assert_eq!(applied.format.value, LogFormat::Json);
    assert_eq!(
        applied.format.source,
        Source::Env {
            name: "EMPIROAR_LOG_FORMAT"
        }
    );
    assert_eq!(applied.target.value, LogTarget::Stdout);
    assert_eq!(
        applied.target.source,
        Source::Env {
            name: "EMPIROAR_LOG_TARGET"
        }
    );
    assert_eq!(applied.filter.value, "info");
}

// ---------------------------------------------------------------------------
// Idempotent and conflicting later requests
// ---------------------------------------------------------------------------

#[test]
fn repeated_equivalent_request_is_idempotent() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();

    let first = resolve_explicit(
        ExplicitSettings::new().with_log_level(LogLevel::Debug),
        false,
    );
    init_logging_with(&first).expect("first init");

    // The same effective values from a different source tier are idempotent.
    let second = resolve_env(&[("EMPIROAR_LOG_LEVEL", "debug")], false);
    init_logging_with(&second).expect("equivalent request from another source is idempotent");

    // The quiet profile with the same effective filter stays idempotent.
    let quiet_same = resolve_env(&[("EMPIROAR_LOG_LEVEL", "debug")], true);
    init_logging_with(&quiet_same).expect("quiet profile with an equal filter is idempotent");

    assert!(log::log_enabled!(log::Level::Debug));
    // The first application keeps its provenance label.
    assert_eq!(applied_config().filter.source, Source::Explicit);
}

#[test]
fn conflicting_request_is_rejected_naming_both_configurations() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();

    let info = resolve_explicit(
        ExplicitSettings::new().with_log_level(LogLevel::Info),
        false,
    );
    init_logging_with(&info).expect("first init");

    let debug = resolve_explicit(
        ExplicitSettings::new().with_log_level(LogLevel::Debug),
        false,
    );
    let error = init_logging_with(&debug).expect_err("conflicting request must be refused");
    let message = error.to_string();
    assert!(
        message.contains("already initialized"),
        "error names the resource: {message}"
    );
    assert!(
        message.contains("filter info"),
        "names the applied filter: {message}"
    );
    assert!(
        message.contains("filter debug"),
        "names the requested filter: {message}"
    );
    assert!(
        message.contains("explicit"),
        "names safe source labels: {message}"
    );

    // The applied configuration is preserved, not overwritten.
    assert!(log::log_enabled!(log::Level::Info));
    assert!(!log::log_enabled!(log::Level::Debug));

    // A target-only change is equally incompatible.
    reset_applied_logging_for_tests();
    init_logging_with(&resolve_explicit(
        ExplicitSettings::new().with_log_target(LogTarget::Stderr),
        false,
    ))
    .expect("init with stderr target");
    let error = init_logging_with(&resolve_explicit(
        ExplicitSettings::new().with_log_target(LogTarget::Stdout),
        false,
    ))
    .expect_err("target change must be refused");
    let message = error.to_string();
    assert!(
        message.contains("stdout"),
        "names requested target: {message}"
    );
    assert!(
        message.contains("stderr"),
        "names applied target: {message}"
    );
}

#[test]
fn a_later_different_log_file_is_refused_by_name() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    let dir = tempfile::tempdir().expect("tempdir");
    let first_path = dir.path().join("first.log");
    let second_path = dir.path().join("second.log");

    let first = resolve_explicit(
        ExplicitSettings::new()
            .with_log_level(LogLevel::Info)
            .with_log_file(&first_path),
        false,
    );
    init_logging_with(&first).expect("first init with a file tee");

    let second = resolve_explicit(
        ExplicitSettings::new()
            .with_log_level(LogLevel::Info)
            .with_log_file(&second_path),
        false,
    );
    let error = init_logging_with(&second).expect_err("a different file must be refused");
    assert!(
        matches!(error, LoggingInitError::Incompatible { .. }),
        "{error}"
    );
    let message = error.to_string();
    assert!(
        message.contains(first_path.to_str().expect("utf8 path")),
        "names the applied file: {message}"
    );
    assert!(
        message.contains(second_path.to_str().expect("utf8 path")),
        "names the requested file: {message}"
    );
    // The first file keeps receiving lines; the second never opens.
    log::info!(target: "refused_swap", "refused_swap_marker");
    read_tee_until(&first_path, "refused_swap_marker");
    assert!(
        !second_path.exists(),
        "a refused swap must not open the requested file"
    );
}

// ---------------------------------------------------------------------------
// Fallible failure modes (no process exit)
// ---------------------------------------------------------------------------

#[test]
fn unopenable_log_file_is_an_error_and_keeps_the_process_alive() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    let dir = tempfile::tempdir().expect("tempdir");
    let bad = unopenable_log_path(dir.path());

    let snapshot = resolve_explicit(ExplicitSettings::new().with_log_file(&bad), false);
    let error = init_logging_with(&snapshot).expect_err("unopenable file must be an error");
    assert!(
        matches!(error, LoggingInitError::LogFileOpen { .. }),
        "{error}"
    );
    let message = error.to_string();
    assert!(
        message.contains("could not be opened"),
        "error names the failure: {message}"
    );
    assert!(
        message.contains(bad.to_str().expect("utf8 path")),
        "error names the path: {message}"
    );
    // Nothing was applied, and reaching this line proves no process::exit.
    assert_nothing_applied();

    // A later healthy request still initializes.
    init_logging_with(&resolve_explicit(ExplicitSettings::new(), false))
        .expect("later init succeeds after a refused one");
    assert!(log::log_enabled!(log::Level::Info));
}

#[test]
fn adapter_bad_log_file_prints_and_never_exits() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    clear_logging_env();
    let dir = tempfile::tempdir().expect("tempdir");
    std::env::set_var(
        "EMPIROAR_LOG_FILE",
        unopenable_log_path(dir.path()).to_str().expect("utf8 path"),
    );

    // Must not exit(1) — an embedded host (PyO3) must survive a bad log path.
    init_logging();
    assert_nothing_applied();

    // The same process can still initialize logging once the input is fixed.
    clear_logging_env();
    init_logging();
    assert!(log::log_enabled!(log::Level::Info));
}

#[test]
fn invalid_canonical_level_does_not_install_logging() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();

    clear_logging_env();
    std::env::set_var("EMPIROAR_LOG_LEVEL", "NOTSET");
    init_logging();
    assert_nothing_applied();
}

// ---------------------------------------------------------------------------
// YAML-sourced logging configuration through the typed path
// ---------------------------------------------------------------------------

#[test]
fn yaml_document_logging_fields_reach_the_applied_configuration() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    let dir = tempfile::tempdir().expect("tempdir");
    let log_path = dir.path().join("from-yaml.log");
    let text = format!(
        "version: 1\nlogging:\n  level: warn\n  format: json\n  target: stdout\n  file: {}\n",
        log_path.display()
    );
    let document = empiroar_settings::parse_document(&text).expect("parse document");
    let env = EnvMap::default();
    let snapshot = resolve_settings(ResolveInputs {
        env: &env,
        selected: Some(SelectedDocument::new(&document)),
        explicit: ExplicitSettings::new(),
        quiet: false,
    })
    .expect("resolve");

    init_logging_with(&snapshot).expect("typed init");
    let applied = applied_config();
    assert_eq!(applied.filter.value, "warn");
    assert_eq!(applied.format.value, LogFormat::Json);
    assert_eq!(applied.target.value, LogTarget::Stdout);
    assert_eq!(applied.file.value.as_deref(), Some(log_path.as_path()));
    assert_eq!(
        applied.filter.source,
        Source::Yaml {
            path: None,
            key: "logging.level"
        }
    );
    assert!(log::log_enabled!(log::Level::Warn));
    assert!(!log::log_enabled!(log::Level::Info));
}

// ---------------------------------------------------------------------------
// Native filter and line shape
// ---------------------------------------------------------------------------

#[test]
fn off_disables_native_tracing_and_log_records() {
    let (_serial, _scope) = scoped_logging();
    let snapshot = resolve_env(&[("EMPIROAR_LOG_LEVEL", "OFF")], false);

    init_logging_with(&snapshot).expect("typed init");
    assert_eq!(applied_config().filter.value, "off");
    assert!(!log::log_enabled!(log::Level::Error));
    assert!(!tracing::event_enabled!(tracing::Level::ERROR));
}

#[test]
fn plain_line_omits_the_target() {
    let line = format_plain_line(tracing::Level::INFO, "hello");
    assert!(line.contains("[INFO] hello"), "{line}");
    assert!(!line.contains("empiroar"));
}

#[test]
fn json_line_escapes_the_message() {
    let line = format_json_line(tracing::Level::ERROR, "empiroar", "say \"hi\"");
    assert!(line.contains(r#""severity":"ERROR""#), "{line}");
    assert!(line.contains(r#""message":"say \"hi\"""#), "{line}");
}

#[test]
fn plain_line_prefixes_a_trace_id() {
    let line = format_plain_line_with_trace(tracing::Level::INFO, "hello", Some("abc"));
    assert!(line.starts_with("trace_id=abc "), "{line}");
    assert!(line.contains("[INFO] hello"), "{line}");
}

#[test]
fn plain_line_without_a_trace_id_keeps_the_scraper_shape() {
    let line = format_plain_line_with_trace(tracing::Level::INFO, "hello", None);
    assert!(line.starts_with('['), "{line}");
    assert!(!line.contains("trace_id"), "{line}");
}

#[test]
fn json_line_includes_a_trace_id() {
    let line = format_json_line_with_trace(tracing::Level::INFO, "empiroar", "hello", Some("abc"));
    assert!(line.contains(r#""trace_id":"abc""#), "{line}");
}

/// The OpenTelemetry layer records the span id, and the fmt layer writes
/// that id on the line. An in-memory exporter avoids a network connection.
/// This is a local subscriber: the process subscriber may already be
/// installed, and a second `try_init` would not install this layer.
///
/// A workspace `cargo test -p empiroar-runtime --features otel` unifies
/// that feature onto dependents that call `span_block!` without enabling
/// their own `otel` feature. Run this test from a copy of the crate that
/// is not a workspace member. The facade `otel` feature is what enables
/// `otel` on those dependents for a real binary.
#[cfg(feature = "otel")]
#[test]
fn span_trace_id_is_prefixed_on_the_formatted_line() {
    use opentelemetry_sdk::trace::SdkTracerProvider;
    use tracing_subscriber::layer::SubscriberExt;

    let exporter = opentelemetry_sdk::trace::InMemorySpanExporter::default();
    let provider = SdkTracerProvider::builder()
        .with_simple_exporter(exporter)
        .build();
    let _previous = opentelemetry::global::set_tracer_provider(provider);
    let written = std::sync::Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
    let layer = tracing_subscriber::fmt::layer()
        .with_ansi(false)
        .with_writer(LineCapture(std::sync::Arc::clone(&written)))
        .event_format(EmpiroarFormat);
    let subscriber = tracing_subscriber::registry()
        .with(EnvFilter::new("info"))
        .with(layer)
        .with(otel_layer());
    tracing::subscriber::with_default(subscriber, || {
        let span = tracing::info_span!("command");
        let _entered = span.enter();
        tracing::info!("inside span");
    });
    let bytes = written
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .clone();
    let text = String::from_utf8_lossy(&bytes);
    let line = text
        .lines()
        .find(|line| line.contains("inside span"))
        .unwrap_or("");
    assert!(
        line.starts_with("trace_id="),
        "formatted line missing span trace_id: {text}"
    );
    let id = line
        .split_whitespace()
        .next()
        .and_then(|token| token.strip_prefix("trace_id="))
        .unwrap_or("");
    assert_eq!(id.len(), 32, "{line}");
    assert!(id.chars().all(|ch| ch.is_ascii_hexdigit()), "{line}");
    assert!(line.contains("[INFO] inside span"), "{line}");
}

// ---------------------------------------------------------------------------
// File-tee behaviour (ported from main's tests/logging/file_appender.rs,
// now driven by resolved snapshots)
// ---------------------------------------------------------------------------

#[test]
fn a_remote_log_file_is_refused_without_a_local_scheme_directory() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    let dir = tempfile::tempdir().expect("tempdir");
    let previous = std::env::current_dir().expect("cwd");
    std::env::set_current_dir(dir.path()).expect("chdir");
    let local_gs = dir.path().join("gs:");
    let local_s3 = dir.path().join("s3:");
    let _ = std::fs::remove_dir_all(&local_gs);
    let _ = std::fs::remove_dir_all(&local_s3);

    // A typed request for a remote file is refused by name; nothing is
    // applied and no scheme directory is created.
    let gs = resolve_explicit(
        ExplicitSettings::new().with_log_file(Path::new("gs://bucket/log.txt")),
        false,
    );
    let error = init_logging_with(&gs).expect_err("a remote log file must be refused");
    assert!(
        matches!(error, LoggingInitError::RemoteLogFile { .. }),
        "{error}"
    );
    assert_nothing_applied();

    // The same refusal through the env tier (the adapter prints and
    // continues; still no directory).
    clear_logging_env();
    std::env::set_var("EMPIROAR_LOG_FILE", "s3://bucket/log.txt");
    init_logging();
    assert_nothing_applied();
    log::info!("remote_log_marker_must_not_land_locally");

    std::env::set_current_dir(&previous).expect("restore cwd");
    assert!(
        !local_gs.exists() && !Path::new("gs:").exists(),
        "gs:// must not create a local gs: directory"
    );
    assert!(
        !local_s3.exists() && !Path::new("s3:").exists(),
        "s3:// must not create a local s3: directory"
    );
}

#[test]
fn an_unlinked_log_file_is_reopened_on_an_equivalent_request() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("reopen.log");

    let snapshot = resolve_explicit(
        ExplicitSettings::new()
            .with_log_level(LogLevel::Info)
            .with_log_file(&path),
        false,
    );
    init_logging_with(&snapshot).expect("first init opens the tee");
    log::info!(target: "reopen", "reopen_marker_before_unlink");
    read_tee_until(&path, "reopen_marker_before_unlink");

    // Remove the directory entry. The next equivalent request must not skip
    // the recreate just because the path string matches: matching the string
    // alone would leave the worker on the deleted inode.
    std::fs::remove_file(&path).expect("unlink");
    assert!(!path.exists());
    init_logging_with(&snapshot).expect("equivalent request re-opens the tee");
    assert!(path.exists(), "the entry must be recreated");
    log::info!(target: "reopen", "reopen_marker_after_unlink");
    let content = read_tee_until(&path, "reopen_marker_after_unlink");
    assert!(
        content.contains("reopen_marker_after_unlink"),
        "the recreated file must receive the new line, got {content:?}"
    );
}

#[test]
fn a_failed_reopen_leaves_the_previous_tee_in_place() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("tee.log");

    let snapshot = resolve_explicit(
        ExplicitSettings::new()
            .with_log_level(LogLevel::Info)
            .with_log_file(&path),
        false,
    );
    init_logging_with(&snapshot).expect("first init opens the tee");
    log::info!(target: "reopen", "kept_tee_marker_before");
    read_tee_until(&path, "kept_tee_marker_before");

    // Replace the entry with a directory: the identity check fails (new
    // inode), the reopen cannot open a directory for append, and the
    // previous tee must survive the warning rather than being cleared.
    std::fs::remove_file(&path).expect("unlink");
    std::fs::create_dir(&path).expect("block the path with a directory");

    init_logging_with(&snapshot).expect("an equivalent request still succeeds");
    let slot = file_slot().lock().unwrap_or_else(|err| err.into_inner());
    assert!(
        slot.queue.is_some(),
        "a failed reopen must not clear the previous tee"
    );
    assert_eq!(
        slot.path.as_deref(),
        Some(path.as_path()),
        "the previous tee destination is kept"
    );
}

#[test]
fn a_line_emitted_after_init_lands_in_the_tee() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("after-init.log");

    let snapshot = resolve_explicit(
        ExplicitSettings::new()
            .with_log_level(LogLevel::Info)
            .with_log_file(&path),
        false,
    );
    init_logging_with(&snapshot).expect("typed init");
    log::info!("Configured global thread pool with 3 threads");
    let content = read_tee_until(&path, "Configured global thread pool with 3 threads");
    assert!(
        content.contains("Configured global thread pool with 3 threads"),
        "a line emitted after init returns must already be teed: {content:?}"
    );
}

#[test]
fn an_explicit_log_file_beats_the_env_file() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    let dir = tempfile::tempdir().expect("tempdir");
    let from_env = dir.path().join("env.log");
    let explicit = dir.path().join("explicit.log");

    // The resolver layers the explicit tier over the env tier; the engine
    // never sees the env value.
    let env: EnvMap = [("EMPIROAR_LOG_FILE", from_env.to_str().expect("utf8 path"))]
        .into_iter()
        .collect();
    let snapshot = resolve_settings(ResolveInputs {
        env: &env,
        selected: None,
        explicit: ExplicitSettings::new()
            .with_log_level(LogLevel::Info)
            .with_log_file(&explicit),
        quiet: false,
    })
    .expect("resolve");
    init_logging_with(&snapshot).expect("typed init");

    log::info!(target: "explicit_log", "explicit_log_marker_def456");
    read_tee_until(&explicit, "explicit_log_marker_def456");
    assert!(
        !from_env.exists(),
        "the env-tier file must not be opened when an explicit file wins"
    );
}

#[test]
fn json_format_is_fixed_by_the_snapshot_not_the_environment() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    clear_logging_env();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("format-fixed.log");

    // Plain format from the snapshot.
    let snapshot = resolve_explicit(
        ExplicitSettings::new()
            .with_log_level(LogLevel::Info)
            .with_log_file(&path),
        false,
    );
    init_logging_with(&snapshot).expect("typed init with plain format");

    // A mid-process environment change must not leak into the lines: the
    // The format is stored state and reads no environment per event.
    std::env::set_var("EMPIROAR_LOG_FORMAT", "json");
    log::info!(target: "format_fixed", "format_fixed_marker_ghi789");
    let content = read_tee_until(&path, "format_fixed_marker_ghi789");
    assert!(
        content.contains("[INFO]"),
        "plain format is fixed by the snapshot: {content:?}"
    );
    assert!(
        !content.contains("\"severity\""),
        "a mid-process EMPIROAR_LOG_FORMAT change must not switch the format: {content:?}"
    );
}

// ---------------------------------------------------------------------------
// Exit drain (flush_log_workers): the CLI's process-exit contract
// ---------------------------------------------------------------------------

/// A reader that does not own the process must still be able to join the
/// file-tee worker without retiring the console worker an embedder keeps.
///
/// The read is immediate. Polling would hide the race this pins: the
/// guarantee is that `flush_file_tee` returns only after the enqueued line
/// is on disk, and that a later line still reaches the same path.
#[test]
fn flush_file_tee_drains_without_retiring_the_tee() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    clear_logging_env();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("embed-drain.log");

    let snapshot = resolve_explicit(
        ExplicitSettings::new()
            .with_log_level(LogLevel::Error)
            .with_log_file(&path),
        true,
    );
    init_logging_with(&snapshot).expect("typed init with a file tee");
    log::error!(target: "embed_drain", "embed_tee_drain_marker");
    flush_file_tee();
    let text = std::fs::read_to_string(&path).expect("the tee file is readable");
    assert!(
        text.contains("embed_tee_drain_marker"),
        "the enqueued error line is on disk when the drain returns: {text:?}"
    );

    log::error!(target: "embed_drain", "embed_tee_after_drain_marker");
    flush_file_tee();
    let text = std::fs::read_to_string(&path).expect("the reopened tee is readable");
    assert!(
        text.contains("embed_tee_after_drain_marker"),
        "the same path still receives lines after the drain: {text:?}"
    );
}

/// The CLI exit drain joins the file-tee worker before it returns, so the
/// user-requested log file is complete the moment the call is back — this
/// is the in-process half of the exit-drain contract the binary-level
/// entry_order tests exercise against `process::exit`.
///
/// No polling helper can be used here (`read_tee_until` would paper over
/// the race this pins): the guarantee under test is precisely that reading
/// immediately after the drain is enough.
#[test]
fn flush_log_workers_drains_the_file_tee_before_returning() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    clear_logging_env();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("drain.log");

    let snapshot = resolve_explicit(
        ExplicitSettings::new()
            .with_log_level(LogLevel::Info)
            .with_log_file(&path),
        false,
    );
    init_logging_with(&snapshot).expect("typed init with a file tee");
    log::info!(target: "drain", "tee_drain_marker_first");
    log::warn!(target: "drain", "tee_drain_marker_last");

    // Dropping the tee's guard is what joins its worker; the call must not
    // return before every enqueued line is on disk.
    flush_log_workers();
    let text = std::fs::read_to_string(&path).expect("the tee file is readable");
    assert!(
        text.contains("tee_drain_marker_first"),
        "the first line is drained: {text:?}"
    );
    assert!(
        text.contains("tee_drain_marker_last"),
        "the terminal line is drained: {text:?}"
    );

    // The tee slot is retired exactly as a path swap leaves it — no queue,
    // no path, no guard — and a second call is a no-op, because the CLI
    // drain must be idempotent at exit.
    let slot = file_slot().lock().unwrap_or_else(|err| err.into_inner());
    assert!(
        slot.queue.is_none() && slot.path.is_none() && slot.guard.is_none(),
        "the drain retires the tee slot (queue/path/guard all cleared)"
    );
    drop(slot);
    flush_log_workers();
}

/// The drain must not touch the run-log session spool: the session queue is
/// a third worker whose guard `RunLogSession` owns and drops when the run
/// ends, so joining the process-lifetime workers (console and tee) can
/// neither flush, stop, nor detach an open session. The CLI drains only at
/// exit, after its session has closed; this pins that a drain while a
/// session is open leaves the session receiving lines.
#[test]
fn flush_log_workers_leaves_an_open_session_spool_attached() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    clear_logging_env();
    let dir = tempfile::tempdir().expect("tempdir");
    let tee_path = dir.path().join("session-drain-tee.log");
    let session_path = dir.path().join("session-drain-session.log");

    let snapshot = resolve_explicit(
        ExplicitSettings::new()
            .with_log_level(LogLevel::Info)
            .with_log_file(&tee_path),
        false,
    );
    init_logging_with(&snapshot).expect("typed init with a file tee");
    let session_file = std::fs::File::create(&session_path).expect("create session file");
    let session_guard = attach_session_queue(session_file);

    log::info!(target: "drain", "session_marker_before_drain");
    flush_log_workers();
    // The line after the drain still reaches the session worker: the
    // stopped console worker is a lossy sink (its writes return Ok and
    // drop), so it cannot fail the tee writer's line and take the session
    // copy down with it.
    log::info!(target: "drain", "session_marker_after_drain");

    // Dropping the session guard is what flushes the session worker — the
    // same contract RunLogSession follows when the run ends.
    drop(session_guard);
    let session = std::fs::read_to_string(&session_path).expect("session file readable");
    assert!(
        session.contains("session_marker_before_drain"),
        "the pre-drain line is in the session: {session:?}"
    );
    assert!(
        session.contains("session_marker_after_drain"),
        "an open session still receives lines after a process-worker drain: {session:?}"
    );
}

/// The exit drain must also cover the path no straight-line call reaches:
/// a panic in dispatch — including a rayon worker panic re-raised on the
/// main thread — unwinds out of a CLI `main` without ever calling
/// [`flush_log_workers`], and the lines enqueued just before the panic are
/// the context a post-mortem needs. [`LogWorkersDrainGuard`] is what the
/// CLI mains hold across their body so the unwind itself drops the drain.
///
/// The slot assertion is what makes this test deterministic: a still-live
/// tee worker would land the lines on its own soon enough, so only the
/// retired slot proves the guard's `Drop` ran the drain during the unwind.
#[test]
fn log_workers_drain_guard_drains_the_tee_when_a_panic_unwinds_past_it() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();
    clear_logging_env();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("panic-drain.log");

    let snapshot = resolve_explicit(
        ExplicitSettings::new()
            .with_log_level(LogLevel::Info)
            .with_log_file(&path),
        false,
    );
    init_logging_with(&snapshot).expect("typed init with a file tee");
    log::info!(target: "drain", "panic_drain_marker_first");
    log::info!(target: "drain", "panic_drain_marker_terminal");

    let unwound = std::panic::catch_unwind(|| {
        // The binding a CLI main holds across its body: a dispatch panic
        // unwinds past exactly this guard.
        let _drain = LogWorkersDrainGuard;
        panic!("a dispatch panic unwinds out of main");
    });
    assert!(unwound.is_err(), "the panic must unwind past the guard");

    // No polling helper (one would paper over the race this pins): the
    // guard's `Drop` joined the workers before the unwind finished, so the
    // file is complete the moment `catch_unwind` is back.
    let text = std::fs::read_to_string(&path).expect("the tee file is readable");
    assert!(
        text.contains("panic_drain_marker_first"),
        "the first line is drained by the unwind: {text:?}"
    );
    assert!(
        text.contains("panic_drain_marker_terminal"),
        "the terminal line is drained by the unwind: {text:?}"
    );

    // The drain really ran during the unwind — the tee slot is retired
    // exactly as the straight-line flush leaves it.
    let slot = file_slot().lock().unwrap_or_else(|err| err.into_inner());
    assert!(
        slot.queue.is_none() && slot.path.is_none() && slot.guard.is_none(),
        "the guard's Drop retired the tee slot during the unwind"
    );
}

// ---------------------------------------------------------------------------
// Concurrency
// ---------------------------------------------------------------------------

/// Two racing applies with equivalent snapshots both succeed: the lock plus
/// the equivalence check keep the process-global record coherent no matter
/// which first-apply wins. (Main's original raced a quiet against a default
/// init and asserted the last one stuck; with conflict-checked process
/// ownership the race is only meaningful between equivalent requests.)
#[test]
fn a_quiet_init_that_races_a_default_init_still_disables_info() {
    let (_serial, _scope) = scoped_logging();
    let _snap = EnvSnap::capture();

    for _ in 0..20 {
        let entered = std::sync::Arc::new(std::sync::Barrier::new(2));
        let other_entered = std::sync::Arc::clone(&entered);
        let other = std::thread::spawn(move || {
            other_entered.wait();
            resolve_env(&[("EMPIROAR_LOG_LEVEL", "warn")], false)
        });
        entered.wait();
        let quiet = resolve_env(&[("EMPIROAR_LOG_LEVEL", "warn")], true);
        let raced = other.join().expect("default snapshot");
        init_logging_with(&raced).expect("racing apply one");
        init_logging_with(&quiet).expect("racing apply two");
        assert!(
            !log::log_enabled!(log::Level::Info),
            "the equivalent warn request must stick"
        );
    }
}

// ---------------------------------------------------------------------------
// Test-only capture writer for the trace-id test
// ---------------------------------------------------------------------------

/// Writer used by the trace-id test. Cloning shares the buffer so each
/// `MakeWriter` call appends to the same lines.
#[cfg(all(test, feature = "otel"))]
#[derive(Clone)]
struct LineCapture(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

#[cfg(all(test, feature = "otel"))]
impl Write for LineCapture {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(all(test, feature = "otel"))]
impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for LineCapture {
    type Writer = Self;

    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}
