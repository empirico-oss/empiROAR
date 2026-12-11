//! Entry-point acceptance of the storage policy.
//!
//! Every CLI entry funnel ACCEPTS the resolved `runtime.storage_workers`
//! policy at the composition root — for a local-only run too, since accepting
//! a policy is a side-effect-free record — while the storage Tokio runtime
//! itself stays lazy: it is built only on the first remote acquisition, so a
//! local-only run constructs no runtime. A later local-only run whose
//! snapshot conflicts with the already-accepted policy is refused at the
//! boundary, before any work, and the refusal leaves the accepted record
//! untouched. This binary is its own integration-test process (the same
//! isolation rule the thread-budget suites apply) because it accepts storage
//! policies through the real funnel and observes the process-global owner
//! record, which no other test in this file may disagree with.

use empiroar::cli::run_from_argv;
use empiroar::storage::{
    accepted_storage_policy, storage_runtime_state, StorageRuntimeState, StorageWorkers,
};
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

fn settings_budget(count: u32, source: Source) -> StorageWorkers {
    StorageWorkers::from_settings(&Sourced::new(count, source))
}

fn run_probe() -> i32 {
    run_from_argv([
        "empiroar",
        "--threads",
        "4",
        "--no-log",
        "variant-filter",
        "--input",
        "/nonexistent/g",
        "--output",
        "/nonexistent/o",
    ])
}

#[test]
fn a_local_only_run_accepts_policy_without_a_runtime_and_a_conflict_fails_at_the_boundary() {
    scrub_resolver_env();

    // Every run in this process resolves the same thread budget (`--threads
    // 4`): the Rayon pool is a process-global checked owner too, so varying
    // threads here would fail these runs on the *pool* conflict instead of
    // exercising the storage boundary.
    //
    // A local-only missing-input run through the real funnel ACCEPTS its
    // resolved storage policy without constructing the runtime: acceptance
    // is the entry-point contract, and laziness of the runtime is the
    // storage owner's.
    std::env::set_var("EMPIROAR_STORAGE_WORKERS", "4");
    let accepted = settings_budget(
        4,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );
    let exit = run_probe();
    assert_eq!(exit, 1, "the local-only run reaches its missing input");
    assert_eq!(
        accepted_storage_policy(),
        Some(accepted.clone()),
        "the local-only run accepts its resolved storage policy at the boundary"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(accepted.clone()),
        "a local-only run accepts the policy but constructs no storage runtime"
    );
    std::env::remove_var("EMPIROAR_STORAGE_WORKERS");

    // An equal effective count from another tier is idempotent at the
    // boundary: with the env override gone, `--threads 4` derives the same
    // storage count, and the FIRST accepted provenance is retained.
    let exit = run_probe();
    assert_eq!(
        exit, 1,
        "an equal storage policy from another tier is idempotent at the boundary"
    );
    assert_eq!(
        accepted_storage_policy(),
        Some(accepted.clone()),
        "the equal request left the first accepted provenance in place"
    );

    // A later LOCAL-ONLY run whose snapshot requests a different storage
    // policy fails by name at the entry boundary, before any work, and the
    // refusal leaves the accepted record untouched.
    std::env::set_var("EMPIROAR_STORAGE_WORKERS", "5");
    let exit = run_probe();
    assert_eq!(
        exit, 1,
        "the conflicting snapshot must stop the run before any work"
    );
    assert_eq!(
        accepted_storage_policy(),
        Some(accepted.clone()),
        "the refused run left the accepted record untouched"
    );

    // A FAILED analysis retains the accepted policy: this run passes the
    // boundary checks, dispatches, and fails on its missing inputs — the
    // accepted record is neither released nor changed by a failed run, and
    // no remote I/O happened, so the runtime stays unbuilt.
    #[cfg(feature = "gwas")]
    {
        std::env::remove_var("EMPIROAR_STORAGE_WORKERS");
        let exit = run_from_argv([
            "empiroar",
            "--threads",
            "4",
            "gwas",
            "--genetic-data",
            "/nonexistent/g",
            "--phenotype-data",
            "/nonexistent/p",
            "--output",
            "/nonexistent/o",
        ]);
        assert_eq!(exit, 1, "the analysis fails on its missing inputs");
        assert_eq!(
            accepted_storage_policy(),
            Some(accepted.clone()),
            "a failed analysis retains the accepted policy"
        );
    }

    // No run in this file performed remote I/O, so the runtime was never
    // constructed: acceptance and runtime existence stayed distinct end to
    // end, including on the refused and failed paths.
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(settings_budget(
            4,
            Source::Env {
                name: "EMPIROAR_STORAGE_WORKERS",
            }
        )),
        "no local-only run ever constructed the storage runtime"
    );
    std::env::remove_var("EMPIROAR_STORAGE_WORKERS");
}
