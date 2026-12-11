//! End-to-end storage-policy acceptance for the `empiroar experimental mr`
//! dispatch.
//!
//! The MR wrinkle this pins: the facade's panel-discovery site creates its
//! GWAS-tree backend, and a remote `--gwas-results` root must not install a
//! one-worker storage runtime that conflicts with the resolved budget every
//! other remote creation of the run uses. Under the
//! accepted-policy contract that hazard is structural: nothing below the
//! composition root can select or install a policy at all, and the entry
//! funnel ([`run_from_argv`]: clap parse, settings resolution, pool check,
//! storage acceptance, dispatch) is the one place the resolved
//! `runtime.storage_workers` policy is accepted. This test drives the
//! real funnel with an env-resolved `runtime.storage_workers` that
//! differs from the env-resolved thread count, and a remote
//! `--gwas-results` root, and observes the process-global record:
//!
//! - the funnel accepted the *selected* storage policy (value and
//!   settings source) — a forwarder that accepted a literal `1` or a
//!   thread-count-derived budget instead would surface as the wrong
//!   record or a named conflict here;
//! - the run fails with the named empty-bucket store error (exit 1), not
//!   a budget conflict — the discovery backend consumes the accepted
//!   policy like every other remote creation of the run.
//!
//! This binary is its own integration-test process (the same isolation
//! rule the thread-budget suites apply). The remote root is an
//! empty-bucket `gs:///` URI: the accepted policy lets store construction
//! proceed and the bucket check fails it with a named error, so no
//! credentials and no network are needed.

#![cfg(feature = "causal-inference")]

use empiroar::cli::run_from_argv;
use empiroar::storage::{accepted_storage_policy, StorageWorkers};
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
fn the_experimental_mr_funnel_accepts_the_selected_storage_policy() {
    scrub_resolver_env();
    std::env::set_var("EMPIROAR_STORAGE_WORKERS", "5");
    // Make the thread tier differ from the storage tier so a thread-count
    // forwarder behind the funnel is observable as a mismatch rather than a
    // coincidence.
    std::env::set_var("EMPIROAR_THREADS", "8");

    let local_output = tempfile::tempdir().expect("output tempdir");

    let exit = run_from_argv([
        "empiroar",
        "experimental",
        "mr",
        // The remote GWAS tree makes panel discovery the run's first (and
        // only) remote caller; the run never reaches the sink or a read.
        "--gwas-results",
        "gs:///missing-bucket/gwas",
        "--output",
        local_output
            .path()
            .join("out")
            .to_str()
            .expect("fixture path is UTF-8"),
    ]);
    assert_eq!(
        exit, 1,
        "the empty bucket fails the mr run after the policy acceptance"
    );

    let selected = StorageWorkers::from_settings(&Sourced::new(
        5,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    ));
    assert_eq!(
        accepted_storage_policy(),
        Some(selected),
        "the entry funnel must accept the env-resolved storage policy, not a \
         literal 1 or a thread-derived count"
    );

    std::env::remove_var("EMPIROAR_STORAGE_WORKERS");
    std::env::remove_var("EMPIROAR_THREADS");
}
