//! Integration tests for the checked global thread budget.
//!
//! The rayon global pool and the installed-budget record are process-global,
//! so this file is its own integration-test binary on purpose (the same
//! isolation rule the settings/logging suites apply): the whole lifecycle —
//! first install, idempotent re-request, conflicting request — runs inside one
//! test function, serially, against the real global pool of a fresh process.
//!
//! What is pinned here:
//!
//! - the **first** budget request configures the pool and is remembered with
//!   its provenance (value *and* source), observable through
//!   [`empiroar::cli::installed_thread_budget`] and `rayon::current_num_threads()`;
//! - an **equal** budget from a *different* source is idempotent (the record
//!   keeps the original provenance; no re-configuration happens);
//! - a **differing** budget fails by name with both counts and both sources
//!   before any work — the run funnel exits nonzero and the installed record
//!   is untouched;
//! - every subsequent CLI run in the process is checked (no first-wins
//!   swallow).
//!
//! The companion `thread_budget_external_pool.rs` binary covers the
//! externally-initialized pool diagnosis.

use empiroar::cli::run_from_argv;

/// Remove every environment input the settings resolver consults so the
/// resolved budget is exactly what each invocation requests, regardless of
/// the invoking environment.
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

/// A budget request shaped like the resolver's `runtime.threads` output.
fn budget(threads: u32, source: empiroar_settings::Source) -> empiroar_settings::Sourced<u32> {
    empiroar_settings::Sourced::new(threads, source)
}

// The missing-input probe reaches resource preflight; help initializes nothing.
fn run_probe(threads: &str) -> i32 {
    run_from_argv([
        "empiroar",
        "--threads",
        threads,
        "--no-log",
        "variant-filter",
        "--input",
        "/nonexistent/g",
        "--output",
        "/nonexistent/o",
    ])
}

/// The full lifecycle in one serial test: every step below either installs
/// or compares against the process-global budget record this binary shares.
#[test]
fn the_thread_budget_lifecycle_is_checked_on_every_run() {
    scrub_resolver_env();

    // ------------------------------------------------------------------
    // First install, through the real CLI funnel.
    // ------------------------------------------------------------------
    let exit = run_probe("3");
    assert_eq!(
        exit, 1,
        "the first budget request reaches the missing input"
    );
    // The record carries the effective count and its safe source, and the
    // pool actually has that many threads.
    assert_eq!(
        empiroar::cli::installed_thread_budget(),
        Some(budget(3, empiroar_settings::Source::Explicit)),
        "first install records count and source"
    );
    assert_eq!(
        rayon::current_num_threads(),
        3,
        "the installed budget sized the global pool"
    );

    // ------------------------------------------------------------------
    // Equal budget from a different source: idempotent.
    // ------------------------------------------------------------------
    empiroar::cli::configure_thread_pool_checked(&budget(
        3,
        empiroar_settings::Source::Env {
            name: "EMPIROAR_THREADS",
        },
    ))
    .expect("an equal budget from another source is idempotent");
    // The original provenance is what stays recorded; the equal request
    // never re-installed anything.
    assert_eq!(
        empiroar::cli::installed_thread_budget(),
        Some(budget(3, empiroar_settings::Source::Explicit)),
        "an idempotent request leaves the first provenance in place"
    );

    // A second CLI run with the same budget still reaches dispatch.
    let exit = run_probe("3");
    assert_eq!(
        exit, 1,
        "repeating the equal budget reaches the missing input"
    );

    // ------------------------------------------------------------------
    // Differing budget: fails by name with both counts and both sources,
    // before the run's work, and leaves the record untouched.
    // ------------------------------------------------------------------
    let error = empiroar::cli::configure_thread_pool_checked(&budget(
        8,
        empiroar_settings::Source::Env {
            name: "EMPIROAR_THREADS",
        },
    ))
    .expect_err("a differing budget must fail");
    let message = error.to_string();
    assert!(
        message.contains("thread pool") || message.contains("runtime.threads"),
        "the error names the resource: {message}"
    );
    assert!(
        message.contains("3") && message.contains("8"),
        "the error reports both counts: {message}"
    );
    assert!(
        message.contains("explicit") && message.contains("env(EMPIROAR_THREADS)"),
        "the error reports both sources: {message}"
    );
    assert_eq!(
        empiroar::cli::installed_thread_budget(),
        Some(budget(3, empiroar_settings::Source::Explicit)),
        "the refused request left the installed record untouched"
    );

    // End to end through the funnel: the conflicting run exits nonzero
    // before its dispatch — without that check the run would return 0 here and
    // silently keep the first budget.
    let exit = run_probe("8");
    assert_eq!(exit, 1, "the conflicting CLI run stops before work");
    assert_eq!(
        rayon::current_num_threads(),
        3,
        "the refused request never reconfigured the pool"
    );

    // An equal later request still reaches dispatch after the refusal.
    let exit = run_probe("3");
    assert_eq!(exit, 1, "an equal later request reaches the missing input");
}
