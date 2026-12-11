mod cli;
mod signals;

// Keep the selected native BLAS backend linked even in a minimal CLI build
// with no BLAS-using analysis enabled.
#[cfg(feature = "mkl")]
use ndarray_linalg as _;

#[cfg(not(feature = "otel"))]
fn main() {
    // The drain hangs off a drop guard: a panic in dispatch —
    // including a rayon worker panic re-raised on the main thread — unwinds
    // out of `main` without reaching any straight-line call, and the
    // console queue (entry_order pins stderr lines) and the `--log` file
    // tee would lose their undrained lines. The unwind drops the guard,
    // so it drains too.
    let _drain = empiroar::logging::LogWorkersDrainGuard;
    let exit_code = cli::run_from_argv(std::env::args());
    // `process::exit` skips destructors, so the guard is dropped
    // explicitly first: the drain must join both workers before the
    // process tears down (a second drain is an idempotent no-op).
    drop(_drain);
    std::process::exit(exit_code);
}

#[cfg(feature = "otel")]
fn main() {
    use opentelemetry::trace::Tracer;

    // The exit drain hangs off a drop guard: a panic in
    // dispatch — including a rayon worker panic re-raised on the main
    // thread — unwinds out of `main` without reaching any straight-line
    // `flush_log_workers`, and the console queue and `--log` tee would
    // lose their undrained lines. The guard covers the *return* paths of
    // this main the same way (its `Drop` is the drain, on `Ok` and `Err`
    // alike). The parse-time exits below run `process::exit` while the
    // guard is alive but before anything is enqueued — the exit skips the
    // guard's drop, and there is nothing to drain anyway.
    let _drain = empiroar::logging::LogWorkersDrainGuard;

    // Order: the full clap parse runs first (help/version/parse errors exit
    // before anything is initialized), then the shared settings funnel —
    // inspection, no-arg usage, snapshot resolution, typed logging — and only
    // then the OTEL providers, pool, and dispatch. The command span is created
    // after the parse.
    let (cli, snapshot) = match empiroar::cli::prepare_run_from_argv(std::env::args_os()) {
        Ok(pair) => pair,
        // Every early exit below happens before the logging install —
        // parse errors, inspection, no-arg usage, settings errors, and
        // logging-init failures all print through `eprintln!` with no
        // logger installed — so no line has been enqueued and there is
        // nothing to drain.
        Err(exit_code) => std::process::exit(exit_code),
    };
    // SIGTERM only. Installed after logging so a failed install is visible,
    // and before dispatch so a preemption during the run reaches
    // `request_cancel`.
    signals::install_sigterm_handler();

    // The whole post-parse body runs inside one result-returning closure so
    // the drain below executes on every return path: the resource preflights
    // fire after `init_tracing` has already enqueued lines, and returning
    // through their `?`s would skip the drain entirely. The closure keeps the parse outside it — `help` and
    // the other installed-logging paths must keep flowing through the drain
    // exactly as they did before.
    let result = (|| -> Result<(), Box<dyn std::error::Error>> {
        // Logging is installed from the resolved snapshot above; OTEL follows it
        // (both before analysis).
        let _otel_guard = empiroar::telemetry::init_tracing();

        // The pool is sized from the resolved `runtime.threads` budget and
        // checked against the process's installed budget: a
        // differing budget fails by name before the traced dispatch below.
        if empiroar::cli::low_mem_wgr_requested(cli.command.as_ref()) {
            #[cfg(feature = "wgr")]
            empiroar::wgr::cap_low_mem_malloc_arenas();
        }
        empiroar::cli::configure_thread_pool_checked(&snapshot.runtime.threads)?;

        // Accept the storage policy at this composition root: side-effect-free
        // (no Tokio runtime is built here), and a later run whose snapshot
        // conflicts with the already-accepted policy fails by name before
        // the traced dispatch below.
        empiroar::storage::configure_storage_policy(
            &empiroar::storage::StorageWorkers::from_settings(&snapshot.runtime.storage_workers),
        )?;

        // The resolved `blas.threads` policy is applied and verified on the
        // linked backend before the traced dispatch: an equal
        // effective policy is idempotent, a differing supported policy fails by
        // name with both values and both sources, and a request the backend
        // cannot serve fails with the backend-specific remedy.
        empiroar::blas::configure_blas_policy_checked(
            &snapshot.blas.threads,
            empiroar::cli::blas_operation(cli.command.as_ref()),
            snapshot.runtime.threads.value,
        )?;

        let result = {
            if _otel_guard.is_some()
                && !matches!(
                    cli.command.as_ref(),
                    Some(empiroar::cli::Commands::OtelTrace(_))
                )
            {
                let tracer = opentelemetry::global::tracer("empiroar");
                let cmd = cli.command.as_ref().unwrap();
                let name = format!("empiroar.{}", empiroar::cli::command_span_name(cmd));
                tracer.in_span(name, |_cx| {
                    empiroar::cli::run(cli, &snapshot.runtime.threads)
                })
            } else {
                empiroar::cli::run(cli, &snapshot.runtime.threads)
            }
        };

        // The success-only run-log upload product was retired in this merge: the
        // live numbered-part `RunLogSession` owns run-log capture, so no
        // end-of-run upload hook remains between dispatch and trace flush.

        empiroar::telemetry::flush_traces();

        if let Some(guard) = _otel_guard {
            guard.shutdown();
            // `process::exit` skips `Drop`. The runtime's exporter threads
            // are non-daemon; leaving the guard alive would keep the process
            // RUNNING after the analysis had already finished.
            drop(guard);
        }

        result
    })();

    // Same exit-race drain as the non-otel main. Drop the guard before
    // `process::exit`: that call skips destructors, and a return from `main`
    // waits for every non-daemon thread. A log-upload or publish thread that
    // `finish` detached after its deadline would keep this process, and the
    // Batch task, `RUNNING` after the analysis had already failed.
    drop(_drain);
    // The analysis error is already logged (`dispatch_log_outcome` writes
    // it at error, and `finish` appends `run failed:`). Printing it again
    // here would double the line the non-OTEL path prints once, in
    // `run_from_argv`, before this exit.
    std::process::exit(if result.is_ok() { 0 } else { 1 });
}
