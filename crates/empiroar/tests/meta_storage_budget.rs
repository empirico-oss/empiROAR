//! End-to-end storage-policy acceptance and consumption for the `empiroar
//! meta` dispatch.
//!
//! The standalone meta replay creates its remote backends in the facade
//! handler — the meta output root and the GWAS input root. Under the
//! storage-policy owner the **entry funnel** ([`run_from_argv`]: clap
//! parse, settings resolution, pool, policy acceptance, dispatch) accepts
//! the resolved `runtime.storage_workers` at its composition root before
//! any dispatch, and the handler's backends merely *consume* that accepted
//! policy. This test drives the real funnel with an env-resolved policy
//! and a remote `--output`, and observes the process-global owner:
//!
//! - the funnel **accepts** the selected policy (the resolved count and
//!   its env source), and the meta output backend consumes it — the run
//!   fails with the named empty-bucket store error (exit 1), never a
//!   policy refusal and never a conflict;
//! - the runtime is built lazily by that first remote acquisition
//!   (`RuntimeAvailable`), not by the acceptance itself;
//! - a **second invocation whose resolved policy conflicts** (a different
//!   `EMPIROAR_STORAGE_WORKERS`) is refused at the funnel's acceptance,
//!   before any work — exit 1 — and the first accepted record survives
//!   the refusal untouched.
//!
//! This binary is its own integration-test process (the same isolation rule
//! the thread-budget suites apply) because it plays the composition root
//! once with a policy no other test in this file disagrees with. The
//! remote root is an empty-bucket `gs:///` URI: the owner check precedes
//! store construction, which fails with a named error before any request
//! is issued, so the whole test is hermetic (no credentials, no network).

use empiroar::cli::run_from_argv;
use empiroar::storage::{storage_runtime_state, StorageRuntimeState, StorageWorkers};
use empiroar_settings::{Source, Sourced};

/// Remove every environment input the settings resolver consults so the
/// resolved budgets are exactly what each step requests, regardless of the
/// invoking environment.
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
fn the_meta_dispatch_accepts_the_policy_at_the_root_and_consumes_it_at_the_backend() {
    scrub_resolver_env();
    std::env::set_var("EMPIROAR_STORAGE_WORKERS", "5");
    // Make the thread tier differ from the storage tier so a thread-count
    // forwarder in the meta handler would be observable as a mismatch.
    std::env::set_var("EMPIROAR_THREADS", "8");

    // The output root is created first in the handler; under the accepted
    // policy the empty bucket fails store construction, and the GWAS input
    // root is never reached.
    let exit = run_from_argv([
        "empiroar",
        "meta",
        "--output",
        "gs:///missing-bucket/meta",
        "--gwas-output",
        "/unused-local-gwas-root",
    ]);
    assert_eq!(
        exit, 1,
        "the empty bucket fails the meta run after the policy is consumed"
    );

    let selected = StorageWorkers::from_settings(&Sourced::new(
        5,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    ));
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected),
        "the funnel accepted the env-resolved policy and the meta output \
          backend consumed it, building the runtime lazily from that one record"
    );

    // A second invocation whose resolved policy conflicts is refused at
    // the funnel's own acceptance — before any work, so exit 1 — and the
    // first accepted record survives the refusal untouched. (The named
    // conflict message, with both counts and both source labels, is pinned
    // by the storage owner's own suites and the gwas/wgr contract
    // binaries, where the typed error is reachable.)
    std::env::set_var("EMPIROAR_STORAGE_WORKERS", "7");
    let exit = run_from_argv([
        "empiroar",
        "meta",
        "--output",
        "gs:///missing-bucket/meta",
        "--gwas-output",
        "/unused-local-gwas-root",
    ]);
    assert_eq!(
        exit, 1,
        "a conflicting resolved policy must be refused at the root, before the run"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(StorageWorkers::from_settings(&Sourced::new(
            5,
            Source::Env {
                name: "EMPIROAR_STORAGE_WORKERS",
            },
        ))),
        "the refused invocation left the first accepted record in place"
    );

    std::env::remove_var("EMPIROAR_STORAGE_WORKERS");
    std::env::remove_var("EMPIROAR_THREADS");
}
