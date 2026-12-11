//! Binary-level entry-order tests for the `empiroar` executable.
//!
//! These run the actual binary (`CARGO_BIN_EXE_empiroar`) as a subprocess
//! with a scrubbed environment, asserting the observable contract of the
//! unified parse/resolve/init order: help/version/no-arg/parse-error exits
//! happen with no settings resolution, `--show-effective-settings` prints the
//! snapshot JSON, and named settings errors precede any analysis. The
//! `otel`-feature-gated test verifies that the logging and tracing filters
//! use the same resolved level. The exit-drain tests pin what the
//! order leaves behind on the way out: the `--log` file tee and the console
//! worker are both non-blocking queues, and the binary must join them
//! before it exits or its last lines die with the process.
//!
//! The child environment is emptied (`env_clear`) rather than filtered: the
//! binary needs no inherited variables before dispatch, and a fully
//! controlled environment is the strongest determinism available — no
//! ambient `EMPIROAR_*` or `OTEL_*` can flip an assertion.

use std::process::Command;

/// A scrubbed child invocation of the `empiroar` binary.
fn empiroar(args: &[&str], env: &[(&str, &str)]) -> std::process::Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_empiroar"));
    command.env_clear();
    for (key, value) in env {
        command.env(key, value);
    }
    command
        .args(args)
        .output()
        .expect("the empiroar binary runs")
}

const INVALID_LEVEL_ENV: &[(&str, &str)] = &[("EMPIROAR_LOG_LEVEL", "empiroar=debug")];
const LOG_LEVEL_ENV_NAME: &str = "EMPIROAR_LOG_LEVEL";

// A complete command that reaches resource initialization and then fails on
// missing inputs. Top-level help is an initialization-free exit.
const PROBE_ARGS: &[&str] = &[
    "variant-filter",
    "--input",
    "/nonexistent/g",
    "--output",
    "/nonexistent/o",
];

fn run_probe(args: &[&str], env: &[(&str, &str)]) -> std::process::Output {
    let mut argv = args.to_vec();
    argv.extend_from_slice(PROBE_ARGS);
    empiroar(&argv, env)
}

#[test]
fn help_exits_zero_without_resolving_settings() {
    let output = empiroar(&["--help"], INVALID_LEVEL_ENV);
    assert_eq!(output.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("Usage: empiroar"),
        "help on stdout: {stdout}"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains(LOG_LEVEL_ENV_NAME),
        "help must not resolve settings: {stderr}"
    );
}

#[test]
fn version_exits_zero_without_resolving_settings() {
    let output = empiroar(&["--version"], INVALID_LEVEL_ENV);
    assert_eq!(output.status.code(), Some(0));
    assert!(!output.stdout.is_empty(), "version prints on stdout");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains(LOG_LEVEL_ENV_NAME),
        "version must not resolve settings: {stderr}"
    );
}

#[test]
fn no_args_prints_usage_without_resolving_settings() {
    let output = empiroar(&[], INVALID_LEVEL_ENV);
    assert_eq!(output.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("Usage: empiroar"),
        "usage on stdout: {stdout}"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains(LOG_LEVEL_ENV_NAME),
        "no-arg exit must not resolve settings: {stderr}"
    );
}

#[test]
fn parse_errors_exit_two_without_resolving_settings() {
    let output = empiroar(&["--definitely-invalid"], INVALID_LEVEL_ENV);
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--definitely-invalid"),
        "clap names the bad argument: {stderr}"
    );
    assert!(
        !stderr.contains(LOG_LEVEL_ENV_NAME),
        "parse errors must not resolve settings: {stderr}"
    );
}

#[test]
fn inspection_prints_the_snapshot_json() {
    let output = empiroar(&["--show-effective-settings"], &[]);
    assert_eq!(output.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let snapshot: serde_json::Value =
        serde_json::from_str(&stdout).expect("inspection stdout is the snapshot JSON");
    // Same machine-readable shape the Python console entry prints: every
    // value with its source, defaults here because the environment is empty.
    assert_eq!(snapshot["runtime"]["threads"]["source"], "default");
    assert_eq!(snapshot["blas"]["threads"], {
        let mut v = serde_json::Map::new();
        v.insert("source".into(), "default".into());
        v.insert("value".into(), "auto".into());
        serde_json::Value::Object(v)
    });
    assert_eq!(
        snapshot["logging"]["level"]["value"], "INFO",
        "default root level with an empty environment"
    );
}

#[test]
fn a_settings_error_on_a_run_line_exits_two_before_analysis() {
    let missing = "/nonexistent/empiroar-settings-missing.yaml";
    let output = run_probe(&["--settings", missing], &[]);
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty(), "nothing but the error is printed");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(missing) && stderr.contains("does not exist"),
        "named error on stderr: {stderr}"
    );
}

#[test]
fn a_zero_thread_count_on_a_run_line_is_a_named_error() {
    let output = run_probe(&["--threads", "0"], &[]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("runtime.threads"),
        "the field is named: {stderr}"
    );
}

#[test]
fn a_run_rejects_an_invalid_canonical_level_after_a_successful_parse() {
    let output = run_probe(&[], INVALID_LEVEL_ENV);
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(LOG_LEVEL_ENV_NAME) && stderr.contains("empiroar=debug"),
        "the run path reports the rejected input: {stderr}"
    );
}

#[test]
fn canonical_log_level_controls_native_logging_and_legacy_inputs_are_ignored() {
    let old_env = [
        ("EMPIROAR_RUST_LOG", "off"),
        ("RUST_LOG", "empiroar=bad-level"),
        ("LOG_FORMAT", "JSON"),
        ("LOG_TARGET", "STDOUT"),
    ];
    let argv = ["--threads", "3"];
    let marker = "Configured global thread pool with 3 threads from explicit";

    let defaults = run_probe(&argv, &[]);
    let with_old_env = run_probe(&argv, &old_env);
    assert_eq!(defaults.status.code(), Some(1));
    assert_eq!(with_old_env.status.code(), Some(1));
    for output in [&defaults, &with_old_env] {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(marker), "{stderr}");
        assert!(!stderr.contains("bad-level"), "{stderr}");
        assert!(!String::from_utf8_lossy(&output.stdout).contains(marker));
    }

    let mut env = old_env.to_vec();
    env.push(("EMPIROAR_LOG_LEVEL", "oFf"));
    let quiet = run_probe(&argv, &env);
    assert_eq!(quiet.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&quiet.stderr);
    assert!(!stderr.contains(marker), "{stderr}");
}

/// The installed budget is observable with its provenance: the
/// first run logs the effective count *and the settings tier that supplied
/// it*, so a user can see which tier won. Each subprocess is a fresh process,
/// so each line below is a first install in its own process.
#[test]
fn a_run_logs_the_installed_thread_budget_and_its_source() {
    let output = run_probe(&["--threads", "3"], &[]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Configured global thread pool with 3 threads from explicit"),
        "the explicit tier is named: {stderr}"
    );

    let output = run_probe(&[], &[("EMPIROAR_THREADS", "3")]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Configured global thread pool with 3 threads from env(EMPIROAR_THREADS)"),
        "the env tier is named: {stderr}"
    );
}

#[test]
fn a_typed_logging_init_failure_stops_the_run_before_work() {
    // A typed logging-init failure is a named error BEFORE
    // work. A complete analysis command with an unopenable log file
    // must exit 2 with the named error and no output -- dispatch never
    // ran, so the analysis never starts without its requested logger.
    // The engine creates missing parent *directories* for the log file, so
    // the unopenable shape is a parent component that exists as a regular
    // file.
    let parent = std::env::temp_dir().join(format!(
        "empiroar-entry-order-parent-file-{}",
        std::process::id()
    ));
    std::fs::write(&parent, "not a directory").expect("write the parent file");
    let log_path = parent.join("run.log");
    let output = run_probe(
        &[],
        &[("EMPIROAR_LOG_FILE", log_path.to_str().expect("utf8 path"))],
    );
    let _ = std::fs::remove_file(&parent);
    assert_eq!(output.status.code(), Some(2));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.is_empty(), "dispatch never ran: {stdout}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("logging initialization failed"),
        "named error on stderr: {stderr}"
    );
}

/// Logging and the OTEL layer share the canonical root level. The endpoint points
/// at a local port nobody serves; the channel connects lazily, so
/// initialization succeeds and export failures happen in the background,
/// which is enough to observe the ordering.
#[cfg(feature = "otel")]
#[test]
fn otel_build_uses_the_canonical_log_level() {
    let output = run_probe(
        &[],
        &[
            ("EMPIROAR_LOG_LEVEL", "debug"),
            ("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4317"),
        ],
    );
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("OpenTelemetry tracing and metrics enabled"),
        "OTEL initialized with the canonical level: {stderr}"
    );
}

/// Inspection must exit before the OTEL providers exist on the OTEL build
/// too — the parse-first order is what makes that uniform across funnels.
#[cfg(feature = "otel")]
#[test]
fn otel_build_inspection_exits_before_otel_initialization() {
    let output = empiroar(
        &["--show-effective-settings"],
        &[
            ("EMPIROAR_LOG_LEVEL", "debug"),
            ("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4317"),
        ],
    );
    assert_eq!(output.status.code(), Some(0));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("OpenTelemetry tracing and metrics enabled"),
        "inspection must not initialize OTEL: {stderr}"
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("runtime"),
        "the snapshot prints on stdout: {stdout}"
    );
}

// ---------------------------------------------------------------------------
// Exit-drain regression: the `--log` tee and the console worker
// must both survive the process exit that follows their last line.
//
// Both destinations are `tracing-appender` non-blocking workers: the line is
// handed to a queue and a worker thread writes it later. `process::exit`
// skips destructors, so the binary must join the workers before it exits —
// the 9486565b fix joined only the console worker, and the `--log` tee (a
// second worker whose guard lives in a process slot) was still truncated at
// exit. The OTEL build additionally returned through its preflight `?`s
// without any drain at all. These tests are the direct coverage that gap
// had none of.
// ---------------------------------------------------------------------------

/// Drive `runs` scrubbed children of the binary, each with its own explicit
/// `--log` tee, in `concurrency`-sized waves, and require every child's tee
/// (and optionally its stderr) to hold the marker line.
///
/// Why repeated *concurrent* children rather than one: the defect is an
/// exit race — a worker thread dying with the process before it drains its
/// queue — so it is probabilistic per child (measured at ~2.5% serially and
/// ~18% under 10-way load on one dev machine; 20–46% in the reproduction probe),
/// and a single child proves nothing. Concurrent children also load the
/// scheduler the way a busy CI runner does, which is when the race bites
/// hardest. The drain under test is deterministic — the fixed binary joins
/// both workers before exiting — so on fixed code every child keeps every
/// line and the loop cannot flake; repetition only sharpens the failure a
/// broken drain produces.
/// The eight parameters are the drain-probe matrix (describe label, repeat
/// count, concurrency, argv, env, expected exit, marker, stderr assertion);
/// collapsing them into a struct would obscure every call site's probe shape,
/// so the width is allowed deliberately.
#[allow(clippy::too_many_arguments)]
fn assert_every_child_drains_the_marker(
    describe: &str,
    runs: usize,
    concurrency: usize,
    child_args: &[&str],
    child_env: &[(&str, &str)],
    expected_exit: i32,
    marker: &str,
    assert_stderr_marker: bool,
) {
    let root = std::env::temp_dir().join(format!(
        "empiroar-exit-drain-{describe}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&root).expect("create the probe root");

    let mut wrong_exit = 0usize;
    let mut lost_tee = 0usize;
    let mut lost_stderr = 0usize;
    let mut done = 0usize;
    while done < runs {
        let wave = (runs - done).min(concurrency);
        let first = done;
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(wave);
            for index in 0..wave {
                let path = root.join(format!("run{}.log", first + index));
                let log = path.to_str().expect("utf8 path").to_owned();
                handles.push(scope.spawn(move || {
                    let mut argv: Vec<&str> = vec!["--log", log.as_str()];
                    argv.extend_from_slice(child_args);
                    empiroar(&argv, child_env)
                }));
            }
            for (index, handle) in handles.into_iter().enumerate() {
                let output = handle.join().expect("probe thread");
                let tee = std::fs::read_to_string(root.join(format!("run{}.log", first + index)))
                    .unwrap_or_default();
                if output.status.code() != Some(expected_exit) {
                    wrong_exit += 1;
                }
                if !tee.contains(marker) {
                    lost_tee += 1;
                }
                if assert_stderr_marker && !String::from_utf8_lossy(&output.stderr).contains(marker)
                {
                    lost_stderr += 1;
                }
            }
        });
        done += wave;
    }
    let _ = std::fs::remove_dir_all(&root);

    assert_eq!(
        wrong_exit, 0,
        "{describe}: every child must exit {expected_exit}"
    );
    assert_eq!(
        lost_tee, 0,
        "{describe}: {lost_tee}/{runs} children lost the terminal line from the --log tee"
    );
    assert_eq!(
        lost_stderr, 0,
        "{describe}: {lost_stderr}/{runs} children lost the terminal line from stderr"
    );
}

/// The ordinary exit keeps the `--log` tee whole: the tee's guard lives in a
/// process slot and was never dropped at exit, so the user-requested log
/// file lost its tail lines — 39/200 short runs and ~1000 lines on a
/// 20000-line run. A synchronous file appender flushes every record, so it
/// does not have this loss.
///
/// A missing-input analysis reaches the thread-pool owner and then exits
/// through ordinary dispatch failure. The queued line must survive that exit.
#[test]
fn a_log_file_tee_keeps_its_terminal_line_across_cli_exit() {
    assert_every_child_drains_the_marker(
        "ordinary-exit",
        24,
        6,
        &[
            "--threads",
            "3",
            "variant-filter",
            "--input",
            "/nonexistent/g",
            "--output",
            "/nonexistent/o",
        ],
        &[],
        1,
        "Configured global thread pool with 3 threads from explicit",
        false,
    );
}

/// An early-error exit drains too: `EMPIROAR_BLAS_THREADS=2` is refused by
/// every backend the non-aarch64 targets link — Apple Accelerate serves
/// only `1`/`auto`, the static sequential MKL layer is structurally
/// one-thread, and the fallback target refuses any count — so the run
/// folds into exit 1 after the thread-pool line is enqueued and before
/// any dispatch. Linux aarch64 is the one supported target that does not
/// refuse it: its system OpenBLAS serves an explicit count through the
/// runtime controls (a count is refused only when those controls are
/// absent), so the same child would exit 0 there and break the
/// every-child-must-exit-1 assertion deterministically. The cfg gate is
/// exactly the target set that refuses the request, so the test stays
/// valid wherever it runs.
#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
#[test]
fn a_log_file_tee_keeps_its_terminal_line_across_an_early_error_exit() {
    assert_every_child_drains_the_marker(
        "early-error-exit",
        24,
        6,
        &[
            "--threads",
            "3",
            "variant-filter",
            "--input",
            "/nonexistent/g",
            "--output",
            "/nonexistent/o",
        ],
        &[("EMPIROAR_BLAS_THREADS", "2")],
        1,
        "Configured global thread pool with 3 threads from explicit",
        false,
    );
}

/// The OTEL build's preflight `?` hole: the checked BLAS policy runs after
/// `init_tracing` has already enqueued lines, and a preflight failure
/// returned through `main`'s `Err` without any drain — losing the console copy along with the tee copy (measured at
/// 25%/13% per child on the undrained build). Same child shape as the
/// default-build early-error test, pinning both destinations on the OTEL
/// build where the hole was.
///
/// No `OTEL_EXPORTER_OTLP_ENDPOINT` is set on purpose: with one, the
/// telemetry guard's shutdown blocks on the unreachable endpoint at exit,
/// and that delay — not the drain — is what would keep the lines. The
/// endpoint-less child exits in milliseconds, which is exactly the window
/// the drain has to cover.
///
/// Gated off on linux aarch64 for the same reason as the default-build
/// early-error test: the system OpenBLAS there serves `=2`, so the child
/// would exit 0 instead of 1.
#[cfg(all(
    feature = "otel",
    not(all(target_os = "linux", target_arch = "aarch64"))
))]
#[test]
fn otel_build_failed_command_exits_1_without_a_second_error_line() {
    // Issue 936. The OTEL `main` must not return `Err` and let the runtime
    // print the error on the way out. It exits with the code after the
    // drain. The analysis error is already in the log; this path must not
    // print it a second time.
    let output = empiroar(
        &[
            "variant-filter",
            "--input",
            "/nonexistent/g",
            "--output",
            "/nonexistent/o",
        ],
        &[],
    );
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    let error_lines = stderr
        .lines()
        .filter(|line| line.contains("empiroar:"))
        .count();
    assert_eq!(
        error_lines, 0,
        "the OTEL exit must not add an empiroar: line: {stderr}"
    );
}

#[test]
fn otel_build_early_error_exit_drains_console_and_tee() {
    assert_every_child_drains_the_marker(
        "otel-early-error-exit",
        24,
        6,
        &[
            "--threads",
            "3",
            "variant-filter",
            "--input",
            "/nonexistent/g",
            "--output",
            "/nonexistent/o",
        ],
        &[("EMPIROAR_BLAS_THREADS", "2")],
        1,
        "Configured global thread pool with 3 threads from explicit",
        true,
    );
}
