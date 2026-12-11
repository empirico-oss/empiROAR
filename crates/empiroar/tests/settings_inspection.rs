//! Integration tests for the parse-first CLI entry order.
//!
//! The facade [`run_from_argv`](empiroar::cli::run_from_argv) — the same
//! function the Python console entry reaches through pyo3 `run_cli` — must
//! parse the full command line **before** any initialization: clap's
//! help/version/parse errors and the settings steps exit or run with no
//! logger installed. The logger is the one initialization observable from
//! inside the process: applying a logging configuration raises the `log`
//! crate's global max level off its process-start `Off` default, so
//! asserting the filter is unchanged proves no logger was installed. The
//! runs that *do* install logging live in `run_order.rs` (their own test
//! binary, because an installed logger is process-global and would defeat
//! the `Off` assertions here). The full end-to-end behavior (stdout JSON
//! shape, stderr naming) is covered by the Python subprocess tests in
//! `python/empiroar/tests/test_settings_inspection.py`, the repo's
//! convention for CLI end-to-end checks.

use empiroar::cli::run_from_argv;

/// Remove every environment input the settings resolver consults so an
/// ambient `EMPIROAR_THREADS`/`EMPIROAR_LOG_LEVEL` on a developer machine cannot flip
/// an exit-code assertion (the same scrubbing the Python subprocess tests
/// apply to their child environments).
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
fn inspection_exits_zero_without_installing_a_logger() {
    scrub_resolver_env();
    let exit_code = run_from_argv(["empiroar", "--show-effective-settings"]);
    assert_eq!(exit_code, 0);
    // No logger was installed: the log crate's global filter is still at its
    // process-start default, the faithful witness that nothing initialized.
    assert_eq!(log::max_level(), log::LevelFilter::Off);
}

#[test]
fn inspection_honors_flags_placed_around_a_subcommand_token() {
    scrub_resolver_env();
    // The root flags are clap globals: both placements parse, and the
    // inspection still exits before any resource exists.
    let before = run_from_argv(["empiroar", "--show-effective-settings", "help"]);
    assert_eq!(before, 0);
    assert_eq!(log::max_level(), log::LevelFilter::Off);

    let after = run_from_argv(["empiroar", "help", "--show-effective-settings"]);
    assert_eq!(after, 0);
    assert_eq!(log::max_level(), log::LevelFilter::Off);
}

#[cfg(feature = "gwas")]
#[test]
fn inspection_honors_flags_around_a_complete_gwas_line() {
    scrub_resolver_env();
    // A *complete* subcommand line parses and inspects without validating
    // the analysis inputs (they are only read at dispatch, which never
    // happens); the paths below deliberately do not exist.
    let exit_code = run_from_argv([
        "empiroar",
        "gwas",
        "--genetic-data",
        "/nonexistent/g",
        "--phenotype-data",
        "/nonexistent/p",
        "--output",
        "/nonexistent/o",
        "--show-effective-settings",
    ]);
    assert_eq!(exit_code, 0);
    assert_eq!(log::max_level(), log::LevelFilter::Off);
}

#[test]
fn an_incomplete_subcommand_line_is_claps_error_even_for_inspection() {
    scrub_resolver_env();
    // With the full parse running first, an incomplete subcommand line is
    // clap's usage error: exit code 2 and still no logger. The parse itself
    // is the single grammar; no separate scan tolerates incomplete lines.
    let exit_code = run_from_argv(["empiroar", "--show-effective-settings", "gwas"]);
    assert_eq!(exit_code, 2);
    assert_eq!(log::max_level(), log::LevelFilter::Off);
}

#[test]
fn help_and_version_exit_zero_without_installing_a_logger() {
    scrub_resolver_env();
    assert_eq!(run_from_argv(["empiroar", "--help"]), 0);
    assert_eq!(log::max_level(), log::LevelFilter::Off);
    assert_eq!(run_from_argv(["empiroar", "--version"]), 0);
    assert_eq!(log::max_level(), log::LevelFilter::Off);
}

#[test]
fn parse_errors_exit_two_without_installing_a_logger() {
    scrub_resolver_env();
    assert_eq!(run_from_argv(["empiroar", "--definitely-invalid"]), 2);
    assert_eq!(log::max_level(), log::LevelFilter::Off);
}

#[test]
fn no_args_prints_usage_without_installing_a_logger() {
    scrub_resolver_env();
    // The no-arg exit, like help/version, is a path that initializes nothing:
    // the logger and the pool are not set up before the missing command is found.
    assert_eq!(run_from_argv(["empiroar"]), 0);
    assert_eq!(log::max_level(), log::LevelFilter::Off);
}

#[test]
fn inspection_reports_a_missing_selected_file_as_a_named_error() {
    scrub_resolver_env();
    let exit_code = run_from_argv([
        "empiroar",
        "--settings",
        "/nonexistent/empiroar-settings-missing.yaml",
        "--show-effective-settings",
    ]);
    assert_eq!(exit_code, 2);
    // The error path must not have initialized a logger either.
    assert_eq!(log::max_level(), log::LevelFilter::Off);
}

#[test]
fn a_settings_error_on_a_run_line_exits_two_before_any_initialization() {
    scrub_resolver_env();
    // A settings input error must precede analysis: exit 2, no logger, no
    // pool — the run never starts.
    let exit_code = run_from_argv([
        "empiroar",
        "--settings",
        "/nonexistent/empiroar-settings-missing.yaml",
        "variant-filter",
        "--input",
        "/nonexistent/g",
        "--output",
        "/nonexistent/o",
    ]);
    assert_eq!(exit_code, 2);
    assert_eq!(log::max_level(), log::LevelFilter::Off);
}

#[test]
fn a_zero_thread_count_on_a_run_line_is_a_named_settings_error() {
    scrub_resolver_env();
    // `--threads 0` parses as a usize; the resolver rejects it by name
    // before the pool is created, exit code 2 like every input error.
    let exit_code = run_from_argv([
        "empiroar",
        "--threads",
        "0",
        "variant-filter",
        "--input",
        "/nonexistent/g",
        "--output",
        "/nonexistent/o",
    ]);
    assert_eq!(exit_code, 2);
    assert_eq!(log::max_level(), log::LevelFilter::Off);
}
