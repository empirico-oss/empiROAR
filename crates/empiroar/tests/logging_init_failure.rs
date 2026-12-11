//! Facade in-process regression: a typed logging-init failure must stop the
//! run before any work — a named stderr error, exit code 2,
//! and no logger installed.
//!
//! This is its own integration-test binary on purpose: the shapes set
//! `EMPIROAR_LOG_FILE`/`EMPIROAR_LOG_LEVEL` in the *process* environment,
//! which every other suite's funnels capture — sharing a binary would race.
//! The two shapes run sequentially inside one test for the same reason.
//! The CLI-subprocess view of the same contract (stderr text, empty stdout)
//! is covered by the Python and binary subprocess suites.

use empiroar::cli::run_from_argv;

/// Remove every environment input the settings resolver consults so the
/// only variable in each shape below is the one the test sets.
fn scrub_resolver_env() {
    for key in [
        "EMPIROAR_SETTINGS_FILE",
        "EMPIROAR_THREADS",
        "EMPIROAR_STORAGE_WORKERS",
        "EMPIROAR_BLAS_THREADS",
        "EMPIROAR_LOG_LEVEL",
        "EMPIROAR_LOG_FORMAT",
        "EMPIROAR_LOG_TARGET",
        "EMPIROAR_LOG_FILE",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ] {
        std::env::remove_var(key);
    }
}

#[test]
fn typed_logging_init_failures_stop_the_run_without_installing_a_logger() {
    // Shape 1: an unopenable resolved log file. The engine creates missing
    // parent *directories*, so the unopenable shape is a parent component
    // that exists as a regular file.
    scrub_resolver_env();
    let parent = std::env::temp_dir().join(format!(
        "empiroar-facade-parent-file-{}",
        std::process::id()
    ));
    std::fs::write(&parent, "not a directory").expect("write the parent file");
    std::env::set_var("EMPIROAR_LOG_FILE", parent.join("run.log"));
    let exit_code = run_from_argv([
        "empiroar",
        "variant-filter",
        "--input",
        "/nonexistent/g",
        "--output",
        "/nonexistent/o",
    ]);
    let _ = std::fs::remove_file(&parent);
    assert_eq!(exit_code, 2);
    // The failed request left the process without a logger: nothing was
    // applied, so the work that never started also has no side effects.
    assert_eq!(log::max_level(), log::LevelFilter::Off);

    // Shape 2: an unmappable Python fallback for the Rust root level. The
    // snapshot resolves (inspection keeps NOTSET inspectable), but the
    // logging tier cannot apply it: named error, exit 2, still no logger.
    scrub_resolver_env();
    std::env::set_var("EMPIROAR_LOG_LEVEL", "NOTSET");
    let exit_code = run_from_argv([
        "empiroar",
        "variant-filter",
        "--input",
        "/nonexistent/g",
        "--output",
        "/nonexistent/o",
    ]);
    assert_eq!(exit_code, 2);
    assert_eq!(log::max_level(), log::LevelFilter::Off);
}
