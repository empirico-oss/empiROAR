//! Whole-process OTEL lifecycle (the `otel` feature build).
//!
//! One canonical level drives the console filter, the OTEL layer, and the
//! live run log. The analysis fails on its missing input after initialization.
//! The local OTEL endpoint connects lazily, so export failures are unrelated.

/// A scrubbed child invocation of the `empiroar` binary (the same helper
/// shape as `entry_order.rs`; `env_clear` gives the strongest determinism
/// — no ambient `EMPIROAR_*` or `OTEL_*` can flip an
/// assertion). Feature-gated with its only caller so a non-OTEL build
/// compiles the file to nothing.
#[cfg(feature = "otel")]
fn empiroar(args: &[&str], env: &[(&str, &str)]) -> std::process::Output {
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_empiroar"));
    command.env_clear();
    for (key, value) in env {
        command.env(key, value);
    }
    command
        .args(args)
        .output()
        .expect("the empiroar binary runs")
}

/// The published run log under `{output}/logs/`.
///
/// The run id is assigned at dispatch, so the test reads the one `.log`
/// file the failing run published. The session writes the banner and the
/// terminal `run failed:` line straight to that file (the line queues only
/// carry the streamed log records), so the content is deterministic once
/// the process has exited.
#[cfg(feature = "otel")]
fn published_run_log(output: &std::path::Path) -> String {
    let logs = output.join("logs");
    let entries =
        std::fs::read_dir(&logs).unwrap_or_else(|err| panic!("the run publishes {logs:?}: {err}"));
    let mut text = String::new();
    let mut count = 0;
    for entry in entries {
        let path = entry.expect("readable logs directory entry").path();
        if path.extension().is_some_and(|extension| extension == "log") {
            count += 1;
            text.push_str(&std::fs::read_to_string(&path).expect("the published run log reads"));
        }
    }
    assert_eq!(count, 1, "exactly one run log is published under {logs:?}");
    text
}

#[cfg(feature = "otel")]
#[test]
fn an_analysis_run_applies_the_canonical_level_to_logging_and_otel() {
    // A creatable local output keeps the run alive past setup so the run
    // log publishes before the missing genetic input fails the run. The
    // directories are unique per test process (there is no tempfile
    // dev-dep here) and removed again afterwards.
    let warn_output = std::env::temp_dir().join(format!(
        "empiroar-otel-lifecycle-{}-gwas-warn-out",
        std::process::id()
    ));
    let debug_output = std::env::temp_dir().join(format!(
        "empiroar-otel-lifecycle-{}-gwas-debug-out",
        std::process::id()
    ));
    let arguments = &[
        "gwas",
        "--genetic-data",
        "/nonexistent/genetic-data.roar",
        "--phenotype-data",
        "/nonexistent/phenotypes.parquet",
    ];

    // Run 1: `warn` suppresses the info-level initialization line.
    let warn_run = empiroar(
        &[
            arguments.as_slice(),
            &["--output", warn_output.to_str().expect("utf8 path")],
        ]
        .concat(),
        &[
            ("EMPIROAR_LOG_LEVEL", "warn"),
            ("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4317"),
        ],
    );
    let warn_stderr = String::from_utf8_lossy(&warn_run.stderr).into_owned();
    let warn_run_log = published_run_log(&warn_output);
    let _ = std::fs::remove_dir_all(&warn_output);
    assert_eq!(
        warn_run.status.code(),
        Some(1),
        "the run fails on its inputs: {warn_stderr}"
    );

    assert!(
        !warn_stderr.contains("OpenTelemetry tracing and metrics enabled"),
        "the applied warn filter suppresses info lines: {warn_stderr}"
    );
    // The published banner records the actual filter and its provenance.
    assert_eq!(
        warn_run_log.lines().next(),
        Some("logging: warn (env(EMPIROAR_LOG_LEVEL))"),
        "the banner is the applied level: {warn_run_log}"
    );
    // The analysis itself ran and failed on its inputs after
    // initialization: the failure line lands in the published run log, so
    // exit 1 is the analysis error, not an init failure.
    assert!(
        warn_run_log.contains("run failed:"),
        "the failed analysis is captured in the run log: {warn_run_log}"
    );

    // Run 2: `debug` lets the same initialization and analysis lines through.
    let debug_run = empiroar(
        &[
            arguments.as_slice(),
            &["--output", debug_output.to_str().expect("utf8 path")],
        ]
        .concat(),
        &[
            ("EMPIROAR_LOG_LEVEL", "debug"),
            ("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4317"),
        ],
    );
    let debug_stderr = String::from_utf8_lossy(&debug_run.stderr).into_owned();
    let debug_run_log = published_run_log(&debug_output);
    let _ = std::fs::remove_dir_all(&debug_output);
    assert_eq!(
        debug_run.status.code(),
        Some(1),
        "the run fails on its inputs: {debug_stderr}"
    );

    assert!(
        debug_stderr.contains("OpenTelemetry tracing and metrics enabled"),
        "the canonical level allows the OTEL initialization message: {debug_stderr}"
    );
    assert!(
        debug_stderr.contains("Using the following data sources"),
        "dispatch reached the analysis: {debug_stderr}"
    );
    assert_eq!(
        debug_run_log.lines().next(),
        Some("logging: debug (env(EMPIROAR_LOG_LEVEL))"),
        "the banner is the applied level: {debug_run_log}"
    );
}
