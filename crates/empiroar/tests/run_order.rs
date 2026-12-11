//! Integration tests for the run path's initialization order.
//!
//! The counterpart of `settings_inspection.rs` (which asserts every
//! early-exit path leaves the logger uninstalled): these tests run commands
//! that *do* proceed past the shared settings funnel, so they observe a
//! logger installed from the resolved snapshot before dispatch runs. They
//! live in their own integration-test binary on purpose — an applied
//! logging configuration is process-global and would defeat the `Off`
//! assertions of the other file.

use empiroar::cli::run_from_argv;

/// Remove every environment input the settings resolver consults so the
/// resolved snapshot (and therefore the installed logging configuration) is
/// deterministic regardless of the invoking environment.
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
fn a_parsed_run_installs_logging_from_the_snapshot_before_dispatch() {
    scrub_resolver_env();
    // A parsed analysis installs logging before dispatch fails on its input.
    // `help` now exits before resource initialization.
    let exit_code = run_from_argv([
        "empiroar",
        "variant-filter",
        "--input",
        "/nonexistent/g",
        "--output",
        "/nonexistent/o",
    ]);
    assert_eq!(exit_code, 1);
    // The logger was installed from the resolved snapshot: the global max
    // level moved off its process-start `Off` default.
    assert_ne!(log::max_level(), log::LevelFilter::Off);
}

#[cfg(feature = "gwas")]
#[test]
fn an_analysis_run_logs_before_its_inputs_are_read() {
    scrub_resolver_env();
    // A real analysis command: settings resolve, logging installs, the
    // pool configures, and only then does the analysis fail on its missing
    // inputs — exit 1 with the logger in place, proving initialization
    // happened before the analysis, not after it.
    let exit_code = run_from_argv([
        "empiroar",
        "gwas",
        "--genetic-data",
        "/nonexistent/g",
        "--phenotype-data",
        "/nonexistent/p",
        "--output",
        "/nonexistent/o",
    ]);
    assert_eq!(exit_code, 1);
    assert_ne!(log::max_level(), log::LevelFilter::Off);
}
