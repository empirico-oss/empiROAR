//! Entry point for the `empiroar` binary without OpenTelemetry.

use empiroar::cli;

/// Parse argv, configure threading, and run with the same exit-code contract as
/// [`empiroar::cli::run_from_argv`].
///
/// The parse/resolve/init order is the shared one (see
/// [`empiroar::cli::prepare_run_from_argv`]): full clap parse first, then
/// `--show-effective-settings` inspection, no-arg usage, settings snapshot
/// resolution, and typed logging — all before pool setup and dispatch.
/// The pool is sized from the **resolved** `runtime.threads` budget and
/// checked against the process's installed
/// budget: a differing budget stops the run by name before
/// any work.
// The OTEL main drives the same shared head via `prepare_run_from_argv` and
// then dispatches through the SDK's `run` directly so it can wrap the command in a
// span and flush traces, so under that feature this function has no caller;
// it remains the funnel for every other build of the binary.
#[cfg_attr(feature = "otel", allow(dead_code))]
pub fn run_from_argv<I, T>(argv: I) -> i32
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let (cli, snapshot) = match empiroar::cli::prepare_run_from_argv(argv) {
        Ok(pair) => pair,
        Err(exit_code) => return exit_code,
    };
    // SIGTERM only. Installed after logging so a failed install is visible, and
    // before dispatch so a preemption during the run reaches `request_cancel`.
    // Not installed in `empiroar::cli::run_from_argv`: Python embedders call that.
    crate::signals::install_sigterm_handler();

    if cli::low_mem_wgr_requested(cli.command.as_ref()) {
        #[cfg(feature = "wgr")]
        empiroar::wgr::cap_low_mem_malloc_arenas();
    }
    if let Err(e) = cli::configure_thread_pool_checked(&snapshot.runtime.threads) {
        eprintln!("{e}");
        return 1;
    }

    // Accept the storage policy at this composition root: side-effect-free
    // (no Tokio runtime is built here), and a later run whose snapshot
    // conflicts with the already-accepted policy stops by name before any
    // work.
    if let Err(e) = empiroar::storage::configure_storage_policy(
        &empiroar::storage::StorageWorkers::from_settings(&snapshot.runtime.storage_workers),
    ) {
        eprintln!("{e}");
        return 1;
    }

    // The resolved `blas.threads` policy is applied and verified on the
    // linked backend before the dispatch: an equal
    // effective policy is idempotent, a differing supported policy stops
    // the run by name with both values and both sources, and a request the
    // backend cannot serve stops it with the backend-specific remedy.
    if let Err(e) = empiroar::blas::configure_blas_policy_checked(
        &snapshot.blas.threads,
        empiroar::cli::blas_operation(cli.command.as_ref()),
        snapshot.runtime.threads.value,
    ) {
        eprintln!("{e}");
        return 1;
    }

    let result = cli::run(cli, &snapshot.runtime.threads);
    // The success-only run-log upload product was retired in this merge: the
    // live numbered-part `RunLogSession` owns run-log capture, so no
    // end-of-run upload hook remains.

    match result {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}
