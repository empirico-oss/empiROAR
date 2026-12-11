//! PyO3 extension: the typed Python surface over the native tool execution
//! contract. Config classes map to [`empiroar::cli`] args (no argv parsing
//! in the hot path), `Tool.run` dispatches through the adapter module
//! ([`tool_dispatch`]) to the facade's per-command entry points, and the
//! conditional-GWAS pair and `run_cli` keep their dedicated functions.

mod bridge;
mod chromosome;
mod config;
mod error;
mod filesystem;
mod genotype_compression;
mod input_ref;
mod metadata_records;
mod records;
mod run_metadata;
mod schema;
mod settings;
mod tool;
mod tool_dispatch;

#[cfg(test)]
mod config_alignment_tests;

use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Mutex, TryLockError};
use std::time::Duration;

use pyo3::exceptions::PyKeyboardInterrupt;
use pyo3::prelude::*;

#[cfg(feature = "experimental")]
use crate::config::{
    BurdenConfig, FinemapSusiexConfig, GwasFilterConfig, HailFilterConfig, MrConfig,
    MulticomboConfig, SampleConfig,
};
use crate::config::{
    ConvertConfig, GrmConfig, GwasConditionalConfig, GwasConditionalLociConfig, GwasConfig,
    KingConfig, LdClumpConfig, LdConfig, LdPruneConfig, MetaConfig, PcaConfig, PhenoAssocConfig,
    ProjectionConfig, SampleQcConfig, VariantFilterConfig, VariantQcConfig, WgrConfig,
};
use crate::error::EmpiroarError;
use crate::filesystem::{_FilesystemSpec, extract_filesystem_spec, PyScheme};
use crate::genotype_compression::PyGenotypeColumnCompression;
#[cfg(feature = "experimental")]
use crate::schema::{
    finemap_susiex_schema_ipc, mr_instruments_results_schema_ipc, mr_results_schema_ipc,
    multicombo_manifest_schema_ipc,
};
use crate::schema::{
    gwas_results_schema_ipc, ld_clump_schema_ipc, ld_pairs_schema_ipc, meta_results_schema_ipc,
    pheno_assoc_results_schema_ipc, sample_qc_results_schema_ipc, variant_qc_results_schema_ipc,
    wgr_schema_ipc,
};
use crate::tool::Tool;

static ANALYSIS_MUTEX: Mutex<()> = Mutex::new(());

const CONCURRENT_RUN_MESSAGE: &str = "another empiroar analysis is already running";

/// Cadence at which the driver thread re-acquires the GIL to poll for a pending
/// Python signal. 50 ms keeps interrupt latency imperceptible while the poll
/// itself (a `check_signals` call every 50 ms) is free relative to the run.
const SIGNAL_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Resolves a completed worker outcome according to the cancellation contract:
/// the first exact Python signal error, native cancellation, a worker
/// cancellation marker, an ordinary worker error, then success.
fn resolve_cancellable_outcome<T>(
    signal_error: Option<PyErr>,
    native_cancelled: bool,
    outcome: Result<T, String>,
) -> PyResult<T> {
    if let Some(error) = signal_error {
        return Err(error);
    }
    if native_cancelled {
        return Err(PyKeyboardInterrupt::new_err(
            empiroar_core::cancel::CANCELLED_MESSAGE,
        ));
    }

    match outcome {
        Ok(value) => Ok(value),
        Err(message) if empiroar_core::cancel::is_cancelled_message(&message) => {
            Err(PyKeyboardInterrupt::new_err(message))
        }
        Err(message) => Err(EmpiroarError::new_err(message)),
    }
}

/// Runs the GIL-releasing native `work` on a helper thread while this (the
/// pyfunction) thread periodically re-acquires the GIL to observe Python
/// signals. On a pending `KeyboardInterrupt`, `SystemExit`, or custom signal
/// handler exception, the exact first [`PyErr`] is retained and the
/// process-global cancellation flag is set; runners observe it at their next
/// coarse checkpoint and unwind with [`empiroar_core::cancel::Cancelled`].
///
/// This replaces the bare `py.detach(|| work().map_err(|e| format!("{e}")))`
/// pattern every entrypoint used: `py.detach` already released the GIL, but no
/// one ever called `check_signals`, so a notebook interrupt was a no-op until
/// the native call returned.
///
/// Error mapping preserves prior behavior for genuine failures (`EmpiroarError`)
/// and additionally surfaces a cancellation as a Python `KeyboardInterrupt`.
///
/// The tool dispatch adapter's shared drive calls this — it is the single
/// run path for every tool, so it stays the sole owner of the analysis
/// mutex and the signal precedence rules.
pub(crate) fn run_cancellable<T, F>(py: Python<'_>, work: F) -> PyResult<T>
where
    T: Send,
    F: FnOnce() -> Result<T, String> + Send,
{
    run_cancellable_with_signal_check(py, work, SIGNAL_POLL_INTERVAL, || py.check_signals())
}

fn run_cancellable_with_signal_check<T, F, C>(
    py: Python<'_>,
    work: F,
    poll_interval: Duration,
    mut check_signals: C,
) -> PyResult<T>
where
    T: Send,
    F: FnOnce() -> Result<T, String> + Send,
    C: FnMut() -> PyResult<()>,
{
    // Never wait for this lock while holding the GIL: the active driver must be
    // able to reacquire it to poll signals and finish. A poisoned mutex still
    // grants this caller exclusive ownership, so recover the guard deliberately.
    let _analysis_guard = match ANALYSIS_MUTEX.try_lock() {
        Ok(guard) => guard,
        Err(TryLockError::WouldBlock) => {
            return Err(EmpiroarError::new_err(CONCURRENT_RUN_MESSAGE));
        }
        Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
    };
    empiroar_core::cancel::reset_cancel();

    // `thread::scope` lets `work` borrow non-'static references (the `args` /
    // `cmd` built above) without cloning them into the helper thread.
    let mut signal_error = None;
    let outcome: Result<T, String> = std::thread::scope(|scope| {
        let (sender, receiver) = mpsc::sync_channel(1);
        let receiver = Mutex::new(receiver);
        let handle = scope.spawn(move || {
            // This helper thread is where the native analysis actually
            // runs, and the one thread-local BLAS backend (Apple
            // Accelerate) keeps its threading model per thread, so the
            // recorded policy must be applied *here* before any work —
            // the preflight applied it on the Rayon workers (deliberately
            // not on the unrelated Python caller), but this helper thread
            // did not exist yet.
            // With no recorded policy this is a no-op (the backend's own
            // default governs); a backend that cannot re-assert and verify
            // the policy fails by name instead of running unverified.
            let result = match empiroar::blas::apply_blas_policy_on_this_thread() {
                Ok(()) => work(),
                Err(error) => Err(format!("{error}")),
            };
            let _ = sender.send(result);
        });

        let received = loop {
            match py.detach(|| {
                receiver
                    .lock()
                    .expect("completion receiver mutex poisoned")
                    .recv_timeout(poll_interval)
            }) {
                Ok(result) => {
                    // Close the race where a signal becomes pending just as the
                    // worker completes, before success/error mapping occurs.
                    if let Err(error) = check_signals() {
                        if signal_error.is_none() {
                            signal_error = Some(error);
                        }
                        empiroar_core::cancel::request_cancel();
                    }
                    break Some(result);
                }
                Err(RecvTimeoutError::Timeout) => {
                    if let Err(error) = check_signals() {
                        if signal_error.is_none() {
                            signal_error = Some(error);
                        }
                        empiroar_core::cancel::request_cancel();
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    // A worker panic drops the sender. Close the same pending
                    // signal race as normal completion before joining and
                    // applying the controlled panic mapping.
                    if let Err(error) = check_signals() {
                        if signal_error.is_none() {
                            signal_error = Some(error);
                        }
                        empiroar_core::cancel::request_cancel();
                    }
                    break None;
                }
            }
        };

        match (received, handle.join()) {
            (_, Err(_)) => Err("native worker thread panicked".to_string()),
            (Some(result), Ok(())) => result,
            (None, Ok(())) => Err("native worker completion channel disconnected".to_string()),
        }
    });

    resolve_cancellable_outcome(signal_error, empiroar_core::cancel::is_cancelled(), outcome)
}

fn resolve_run_id_on_config(run_id: &mut Option<String>) -> PyResult<String> {
    let resolved = empiroar::RunId::from_optional(run_id.as_deref())
        .map_err(|e| EmpiroarError::new_err(e.to_string()))?
        .to_string();
    *run_id = Some(resolved.clone());
    Ok(resolved)
}

#[pyfunction]
fn run_gwas_conditional(py: Python<'_>, config: &GwasConditionalConfig) -> PyResult<String> {
    let flags = config.embed_log_flags();
    // The shared preflight owns the per-run setup the older main path did
    // ad hoc: the typed `log`/`quiet` layers into the snapshot, and the
    // resolved thread budget (not the raw run-level field) feeds the
    // facade. The storage policy the preflight accepted is consumed by
    // the facade's remote paths through the owner, never forwarded.
    let threads = settings::preflight_process_settings(
        config.threads,
        &flags,
        empiroar::blas::BlasOperation::Gwas,
    )?;
    let run_id = {
        let mut base = config.base.borrow_mut(py);
        resolve_run_id_on_config(&mut base.run_id)?
    };
    let cmd = empiroar::cli::SupportedPythonCommand::GwasConditional(
        bridge::gwas_conditional_args_from_config(py, config)?,
    );
    run_cancellable(py, || {
        empiroar::cli::run_python_subcommand(cmd, &threads, flags).map_err(|e| format!("{e}"))
    })?;
    Ok(run_id)
}

#[pyfunction]
fn run_gwas_conditional_loci(
    py: Python<'_>,
    config: &GwasConditionalLociConfig,
) -> PyResult<(String, String)> {
    let flags = config.embed_log_flags();
    // The shared preflight owns the per-run setup (see `run_gwas_conditional`).
    let threads = settings::preflight_process_settings(
        config.threads,
        &flags,
        empiroar::blas::BlasOperation::Gwas,
    )?;
    let run_id = {
        let mut base = config.base.borrow_mut(py);
        resolve_run_id_on_config(&mut base.run_id)?
    };
    let args = bridge::gwas_conditional_loci_args_from_config(py, config)?;
    let run_root = run_cancellable(py, || {
        empiroar::cli::run_gwas_conditional_loci(&args, &threads, flags).map_err(|e| format!("{e}"))
    })?;
    Ok((run_id, run_root))
}

/// Citation for the build that is running.
///
/// The string is built in Rust, from the version and commit this extension
/// embedded, so it cannot disagree with `empiroar citation`.
#[pyfunction]
#[pyo3(signature = (bibtex=false))]
fn citation(bibtex: bool) -> String {
    let citation = empiroar::Citation::for_this_build();
    if bibtex {
        citation.bibtex()
    } else {
        citation.plain()
    }
}

#[pyfunction]
fn run_cli(py: Python<'_>) -> PyResult<i32> {
    let argv: Vec<String> = py
        .import("sys")?
        .getattr("argv")?
        .extract::<Vec<String>>()?;
    // The console CLI resolves its own settings through the shared facade
    // funnel inside run_from_argv (full parse → snapshot resolution → typed
    // logging → pool). It deliberately does NOT pre-mark the pool as
    // configured here: a later typed run (config.run()) preflights its own
    // request against what this run actually applied.
    run_cancellable(py, || Ok(empiroar::cli::run_from_argv(argv)))
}

#[pymodule]
fn _empiroar(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "_CONFIG_ALIAS_REMOVALS",
        config::DEPRECATED_CONFIG_ALIASES.to_vec(),
    )?;
    m.add_class::<GwasConfig>()?;
    m.add_class::<GwasConditionalConfig>()?;
    m.add_class::<GwasConditionalLociConfig>()?;
    m.add_class::<MetaConfig>()?;
    m.add_class::<WgrConfig>()?;
    m.add_class::<PcaConfig>()?;
    m.add_class::<ProjectionConfig>()?;
    m.add_class::<GrmConfig>()?;
    m.add_class::<KingConfig>()?;
    m.add_class::<ConvertConfig>()?;
    #[cfg(feature = "experimental")]
    m.add_class::<BurdenConfig>()?;
    m.add_class::<VariantQcConfig>()?;
    m.add_class::<VariantFilterConfig>()?;
    #[cfg(feature = "experimental")]
    m.add_class::<SampleConfig>()?;
    m.add_class::<SampleQcConfig>()?;
    m.add_class::<LdConfig>()?;
    m.add_class::<LdPruneConfig>()?;
    m.add_class::<LdClumpConfig>()?;
    m.add_class::<PhenoAssocConfig>()?;
    #[cfg(feature = "experimental")]
    m.add_class::<MrConfig>()?;
    #[cfg(feature = "experimental")]
    m.add_class::<GwasFilterConfig>()?;
    #[cfg(feature = "experimental")]
    m.add_class::<HailFilterConfig>()?;
    #[cfg(feature = "experimental")]
    m.add_class::<FinemapSusiexConfig>()?;
    #[cfg(feature = "experimental")]
    m.add_class::<MulticomboConfig>()?;
    m.add_class::<Tool>()?;
    m.add_class::<crate::tool::RunHandle>()?;
    // Metadata payload records, owning the engines' own summary structs
    // (see `metadata_records` module docs). The LD family rides on
    // `Tool.run`'s handles; `PairwiseMrCounts` is the MR envelope's
    // `analysis_specific.counts` record. Pheno-assoc/MR have no record:
    // their envelopes already persist the richer fields a summary projection
    // would duplicate.
    m.add_class::<crate::metadata_records::LdChromosomeStats>()?;
    m.add_class::<crate::metadata_records::LdReportSummary>()?;
    m.add_class::<crate::metadata_records::LdPruneChromosomeStats>()?;
    m.add_class::<crate::metadata_records::LdPruneSampleSetSummary>()?;
    m.add_class::<crate::metadata_records::LdClumpUnitSummary>()?;
    #[cfg(feature = "experimental")]
    m.add_class::<crate::metadata_records::PairwiseMrCounts>()?;
    m.add_class::<PyGenotypeColumnCompression>()?;
    m.add_class::<_FilesystemSpec>()?;
    m.add_class::<PyScheme>()?;
    m.add_class::<settings::PySourcedValue>()?;
    m.add_class::<settings::PyRuntimeSettings>()?;
    m.add_class::<settings::PyBlasSettings>()?;
    m.add_class::<settings::PyLoggingSettings>()?;
    m.add_class::<settings::PyProcessSettings>()?;
    m.add_function(wrap_pyfunction!(extract_filesystem_spec, m)?)?;
    // Generated with the tool identity table in `config_generated.rs`; the
    // Rust-side registration is here because `#[pymodule]` lives in this file.
    m.add_function(wrap_pyfunction!(crate::config::tool_by_name, m)?)?;
    m.add_function(wrap_pyfunction!(gwas_results_schema_ipc, m)?)?;
    m.add_function(wrap_pyfunction!(variant_qc_results_schema_ipc, m)?)?;
    m.add_function(wrap_pyfunction!(sample_qc_results_schema_ipc, m)?)?;
    m.add_function(wrap_pyfunction!(wgr_schema_ipc, m)?)?;
    m.add_function(wrap_pyfunction!(meta_results_schema_ipc, m)?)?;
    m.add_function(wrap_pyfunction!(ld_pairs_schema_ipc, m)?)?;
    m.add_function(wrap_pyfunction!(ld_clump_schema_ipc, m)?)?;
    m.add_function(wrap_pyfunction!(pheno_assoc_results_schema_ipc, m)?)?;
    #[cfg(feature = "experimental")]
    m.add_function(wrap_pyfunction!(mr_results_schema_ipc, m)?)?;
    #[cfg(feature = "experimental")]
    m.add_function(wrap_pyfunction!(mr_instruments_results_schema_ipc, m)?)?;
    #[cfg(feature = "experimental")]
    m.add_function(wrap_pyfunction!(finemap_susiex_schema_ipc, m)?)?;
    #[cfg(feature = "experimental")]
    m.add_function(wrap_pyfunction!(multicombo_manifest_schema_ipc, m)?)?;
    m.add_function(wrap_pyfunction!(chromosome::canonical_chromosome, m)?)?;
    m.add_function(wrap_pyfunction!(chromosome::chromosome_sort_key, m)?)?;
    m.add_function(wrap_pyfunction!(run_metadata::run_metadata_file_names, m)?)?;
    m.add_function(wrap_pyfunction!(run_metadata::ld_report_output_root, m)?)?;
    m.add_function(wrap_pyfunction!(run_metadata::resolve_run_log_location, m)?)?;
    m.add_function(wrap_pyfunction!(records::translate_gwas_batch, m)?)?;
    m.add_function(wrap_pyfunction!(records::translate_wgr_batch, m)?)?;
    m.add_function(wrap_pyfunction!(records::translate_meta_batch, m)?)?;
    m.add_function(wrap_pyfunction!(records::translate_ld_pair_batch, m)?)?;
    m.add_function(wrap_pyfunction!(records::translate_ld_clump_batch, m)?)?;
    m.add_function(wrap_pyfunction!(records::translate_pheno_assoc_batch, m)?)?;
    #[cfg(feature = "experimental")]
    m.add_function(wrap_pyfunction!(records::translate_mr_batch, m)?)?;
    #[cfg(feature = "experimental")]
    m.add_function(wrap_pyfunction!(
        records::translate_mr_instruments_batch,
        m
    )?)?;
    // The module-level run entry points: the conditional-GWAS pair (no
    // generated `Tool` descriptor covers those analyses yet) and the CLI shim.
    // Every other tool runs through `Tool.run`.
    m.add_function(wrap_pyfunction!(run_gwas_conditional, m)?)?;
    m.add_function(wrap_pyfunction!(run_gwas_conditional_loci, m)?)?;
    m.add_function(wrap_pyfunction!(citation, m)?)?;
    m.add_function(wrap_pyfunction!(run_cli, m)?)?;
    m.add_function(wrap_pyfunction!(settings::inspect_process_settings, m)?)?;
    m.add_function(wrap_pyfunction!(settings::configure_process_settings, m)?)?;
    m.add_function(wrap_pyfunction!(settings::effective_python_log_level, m)?)?;
    m.add("EmpiroarError", m.py().get_type::<EmpiroarError>())?;
    m.add(
        "ProcessSettingsError",
        m.py().get_type::<crate::error::ProcessSettingsError>(),
    )?;
    Ok(())
}

#[cfg(test)]
mod cancellable_tests {
    use super::*;
    use pyo3::exceptions::PyValueError;
    use std::sync::Mutex;
    use std::time::Instant;

    // `run_cancellable` and the cancellation flag are process-global, so these
    // tests must not run concurrently with each other (the default test harness
    // is multi-threaded). Serialize them on a shared mutex.
    static SERIALIZE: Mutex<()> = Mutex::new(());

    #[test]
    fn first_python_signal_error_preserves_exact_type_and_message_over_success() {
        let _guard = SERIALIZE.lock().unwrap();
        Python::initialize();
        Python::attach(|py| {
            let error = PyValueError::new_err("custom signal handler failed");
            let out = resolve_cancellable_outcome(Some(error), false, Ok("done"));
            let error = out.expect_err("the Python signal error must override success");

            assert!(error.is_instance_of::<PyValueError>(py));
            assert_eq!(error.value(py).to_string(), "custom signal handler failed");

            for (native_cancelled, outcome) in [
                (false, Err(empiroar_core::cancel::Cancelled.to_string())),
                (false, Err("ordinary failure".to_string())),
                (true, Ok("done")),
            ] {
                let error = resolve_cancellable_outcome(
                    Some(PyValueError::new_err("custom signal handler failed")),
                    native_cancelled,
                    outcome,
                )
                .expect_err("the first Python error must have highest precedence");
                assert!(error.is_instance_of::<PyValueError>(py));
                assert_eq!(error.value(py).to_string(), "custom signal handler failed");
            }
        });
    }

    #[test]
    fn native_cancellation_precedes_ordinary_worker_failure() {
        let _guard = SERIALIZE.lock().unwrap();
        Python::initialize();
        Python::attach(|py| {
            let out: PyResult<()> =
                resolve_cancellable_outcome(None, true, Err("ordinary failure".to_string()));
            let error = out.expect_err("native cancellation must override worker failure");

            assert!(error.is_instance_of::<PyKeyboardInterrupt>(py));
            assert_eq!(
                error.value(py).to_string(),
                empiroar_core::cancel::CANCELLED_MESSAGE
            );
        });
    }

    #[test]
    fn immediate_worker_completion_wakes_without_poll_interval_delay() {
        let _guard = SERIALIZE.lock().unwrap();
        Python::initialize();
        Python::attach(|py| {
            let started = Instant::now();
            let test_poll_interval = Duration::from_secs(1);
            let out: PyResult<()> = run_cancellable_with_signal_check(
                py,
                || Ok(()),
                test_poll_interval,
                || py.check_signals(),
            );

            out.unwrap();
            assert!(
                started.elapsed() < Duration::from_millis(250),
                "immediate completion waited for the signal polling interval: {:?}",
                started.elapsed()
            );
        });
    }

    #[test]
    fn concurrent_run_is_rejected_without_cancelling_active_run() {
        let _guard = SERIALIZE.lock().unwrap();
        Python::initialize();
        let (started_sender, started_receiver) = mpsc::sync_channel(0);
        let (release_sender, release_receiver) = mpsc::sync_channel(0);

        let active = std::thread::spawn(move || {
            Python::attach(|py| {
                run_cancellable(py, move || {
                    started_sender.send(()).unwrap();
                    release_receiver.recv().unwrap();
                    assert!(!empiroar_core::cancel::is_cancelled());
                    Ok(())
                })
            })
        });
        started_receiver.recv().unwrap();

        Python::attach(|py| {
            let out: PyResult<()> = run_cancellable(py, || Ok(()));
            let error = out.expect_err("a concurrent native analysis must be rejected");
            assert!(error.is_instance_of::<EmpiroarError>(py));
            assert_eq!(
                error.value(py).to_string(),
                "another empiroar analysis is already running"
            );
        });

        release_sender.send(()).unwrap();
        active.join().unwrap().unwrap();
    }

    #[test]
    fn pending_interrupt_at_worker_completion_overrides_success() {
        let _guard = SERIALIZE.lock().unwrap();
        Python::initialize();
        Python::attach(|py| {
            let out: PyResult<()> = run_cancellable_with_signal_check(
                py,
                || Ok(()),
                SIGNAL_POLL_INTERVAL,
                || Err(PyValueError::new_err("pending at completion")),
            );
            let error = out.expect_err("a completion-edge interrupt must override success");
            assert!(error.is_instance_of::<PyValueError>(py));
            assert_eq!(error.value(py).to_string(), "pending at completion");
        });
    }

    #[test]
    fn worker_panic_disconnects_and_maps_to_controlled_error() {
        let _guard = SERIALIZE.lock().unwrap();
        Python::initialize();
        Python::attach(|py| {
            let out: PyResult<()> = run_cancellable(py, || panic!("worker exploded"));
            let error = out.expect_err("a worker panic must not escape or deadlock");
            assert!(error.is_instance_of::<EmpiroarError>(py));
            assert_eq!(error.value(py).to_string(), "native worker thread panicked");
        });
    }

    #[test]
    fn pending_python_error_at_worker_disconnect_precedes_panic_mapping() {
        let _guard = SERIALIZE.lock().unwrap();
        Python::initialize();
        Python::attach(|py| {
            let out: PyResult<()> = run_cancellable_with_signal_check(
                py,
                || panic!("worker exploded"),
                SIGNAL_POLL_INTERVAL,
                || Err(PyValueError::new_err("pending at disconnect")),
            );
            let error = out.expect_err("the pending Python error must override worker panic");

            assert!(error.is_instance_of::<PyValueError>(py));
            assert_eq!(error.value(py).to_string(), "pending at disconnect");
        });
    }

    #[test]
    fn run_cli_shares_active_run_guard() {
        let _guard = SERIALIZE.lock().unwrap();
        Python::initialize();
        let (started_sender, started_receiver) = mpsc::sync_channel(0);
        let (release_sender, release_receiver) = mpsc::sync_channel(0);
        let active = std::thread::spawn(move || {
            Python::attach(|py| {
                run_cancellable(py, move || {
                    started_sender.send(()).unwrap();
                    release_receiver.recv().unwrap();
                    Ok(())
                })
            })
        });
        started_receiver.recv().unwrap();

        Python::attach(|py| {
            py.import("sys")
                .unwrap()
                .setattr("argv", vec!["empiroar", "--definitely-invalid"])
                .unwrap();
            let error = run_cli(py).expect_err("run_cli must share the analysis guard");
            assert!(error.is_instance_of::<EmpiroarError>(py));
            assert_eq!(error.value(py).to_string(), CONCURRENT_RUN_MESSAGE);
        });

        release_sender.send(()).unwrap();
        active.join().unwrap().unwrap();
    }

    #[test]
    fn run_cli_preserves_integer_exit_codes() {
        let _guard = SERIALIZE.lock().unwrap();
        Python::initialize();
        Python::attach(|py| {
            py.import("sys")
                .unwrap()
                .setattr("argv", vec!["empiroar", "--definitely-invalid"])
                .unwrap();

            assert_eq!(run_cli(py).unwrap(), 2);
        });
    }

    #[test]
    fn poisoned_analysis_mutex_is_recovered_with_exclusive_ownership() {
        let _guard = SERIALIZE.lock().unwrap();
        Python::initialize();
        let poisoner = std::thread::spawn(|| {
            let _guard = ANALYSIS_MUTEX
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            panic!("poison analysis mutex for test");
        });
        assert!(poisoner.join().is_err());

        Python::attach(|py| {
            let out: PyResult<&str> = run_cancellable(py, || Ok("recovered"));
            assert_eq!(out.unwrap(), "recovered");
        });
    }

    /// A successful run returns its value, observes a cleared flag at entry even
    /// when a prior run left one set, and never surfaces an interrupt.
    #[test]
    fn success_resets_stale_flag_and_returns_value() {
        let _guard = SERIALIZE.lock().unwrap();
        Python::initialize();
        Python::attach(|py| {
            empiroar_core::cancel::request_cancel(); // stale flag from a prior run
            let out: PyResult<String> = run_cancellable(py, || {
                // reset_cancel() runs at entry, so the work never inherits a
                // stale cancellation from a previous call.
                assert!(!empiroar_core::cancel::is_cancelled());
                Ok("done".to_string())
            });
            assert_eq!(out.unwrap(), "done");
        });
    }

    /// A work closure that reports a cancellation (the shape the runners produce
    /// when they observe the flag mid-run) is surfaced as a Python
    /// `KeyboardInterrupt`, not a generic `EmpiroarError`.
    #[test]
    fn cancelled_work_maps_to_keyboard_interrupt() {
        let _guard = SERIALIZE.lock().unwrap();
        Python::initialize();
        Python::attach(|py| {
            let out: PyResult<String> =
                run_cancellable(py, || Err(empiroar_core::cancel::Cancelled.to_string()));
            let err = out.expect_err("cancellation must be an error");
            assert!(
                err.is_instance_of::<PyKeyboardInterrupt>(py),
                "expected KeyboardInterrupt, got {err:?}"
            );
        });
    }

    /// A worker that misses the cancellation checkpoint can still return
    /// successfully. The wrapper must honor the process-global flag so the
    /// pending interrupt is not reported as success.
    #[test]
    fn successful_work_with_cancelled_flag_maps_to_keyboard_interrupt() {
        let _guard = SERIALIZE.lock().unwrap();
        Python::initialize();
        Python::attach(|py| {
            let out: PyResult<String> = run_cancellable(py, || {
                empiroar_core::cancel::request_cancel();
                Ok("done".to_string())
            });
            let err = out.expect_err("cancellation must override a successful worker result");
            assert!(
                err.is_instance_of::<PyKeyboardInterrupt>(py),
                "expected KeyboardInterrupt, got {err:?}"
            );
        });
    }

    /// A genuine failure keeps the existing `EmpiroarError` mapping.
    #[test]
    fn ordinary_failure_maps_to_empiroar_error() {
        let _guard = SERIALIZE.lock().unwrap();
        Python::initialize();
        Python::attach(|py| {
            let out: PyResult<String> =
                run_cancellable(py, || Err("boom: something broke".to_string()));
            let err = out.expect_err("failure must be an error");
            assert!(
                err.is_instance_of::<EmpiroarError>(py),
                "expected EmpiroarError, got {err:?}"
            );
            assert!(!err.is_instance_of::<PyKeyboardInterrupt>(py));
        });
    }
}

/// The module-surface contract: the superseded module-level run entry points
/// are not registered by the extension — every tool runs through `Tool.run` —
/// while the conditional-GWAS pair (no generated `Tool` descriptor covers
/// those analyses yet) and `run_cli` stay registered beside the typed run
/// surface.
#[cfg(test)]
mod run_entry_point_surface_tests {
    use pyo3::prelude::*;
    use pyo3::types::PyModule;

    /// The entry points the extension must not register. `pc_project` never
    /// carried the `run_` prefix but is the same superseded surface:
    /// `ProjectionConfig.tool()` replaces it like every other tool.
    const REMOVED: &[&str] = &[
        "run_gwas",
        "run_meta",
        "run_wgr",
        "run_pca",
        "run_grm",
        "run_king",
        "pc_project",
        "run_convert",
        "run_burden",
        "run_variant_filter",
        "run_sample",
        "run_ld",
        "run_ld_prune",
        "run_ld_clump",
        "run_mr",
        "run_pheno_assoc",
    ];

    fn extension(py: Python<'_>) -> Bound<'_, PyModule> {
        let module = PyModule::new(py, "run_surface").expect("module creation must succeed");
        crate::_empiroar(&module).expect("extension must register");
        module
    }

    #[test]
    fn module_registers_only_the_retained_run_entry_points() {
        Python::initialize();
        Python::attach(|py| {
            let module = extension(py);
            for removed in REMOVED {
                assert!(
                    module.getattr(removed).is_err(),
                    "the extension must not register {removed}; \
                     the tool runs through Tool.run"
                );
            }
            // The survivors: the conditional-GWAS pair and the CLI shim,
            // plus the typed run surface that superseded everything else.
            for retained in [
                "run_gwas_conditional",
                "run_gwas_conditional_loci",
                "run_cli",
                "Tool",
                "RunHandle",
                "tool_by_name",
            ] {
                assert!(
                    module.getattr(retained).is_ok(),
                    "the extension must keep {retained} registered"
                );
            }
        });
    }
}
