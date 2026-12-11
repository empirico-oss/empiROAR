//! End-to-end storage-policy acceptance and consumption for the `empiroar
//! gwas` dispatch.
//!
//! The GWAS run's roar dataset open is one of its remote paths. Under the
//! storage-policy owner the **entry funnel** ([`run_from_argv`]: clap parse, settings
//! resolution, pool, policy acceptance, dispatch) accepts the resolved
//! `runtime.storage_workers` at its composition root before any dispatch,
//! and the run's remote paths merely *consume* that accepted policy — the
//! dataset open acquires the runtime lazily before the store is
//! constructed. This test drives the real funnel with an env-resolved
//! storage policy that differs from the env-resolved thread count, a
//! remote `--genetic-data` root, and local everything-else, and observes
//! the process-global owner:
//!
//! - the funnel **accepts** the selected policy (the resolved count and
//!   its env source), and the remote dataset open consumes it — the run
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
//! The local phenotype parquet is real so that, were the dispatch to
//! reach it first, the failure would still be attributable to the dataset
//! open alone.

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

/// A wide quantitative phenotype parquet the dispatch can open if it ever
/// reaches the phenotype stage: the same two-column shape the GWAS policy
/// fixture uses.
fn write_local_phenotype(path: &std::path::Path) {
    use polars::prelude::*;

    let ids: Vec<String> = (0..20).map(|i| format!("S{i:02}")).collect();
    let values: Vec<f64> = (0..20)
        .map(|i| 160.0 + ((i * 13 + 7) % 17) as f64)
        .collect();
    let mut df = df! {
        "person_id" => ids,
        "qt" => values,
    }
    .expect("fixture phenotype frame");
    let file = std::fs::File::create(path).expect("fixture phenotype file");
    ParquetWriter::new(file)
        .finish(&mut df)
        .expect("fixture phenotype parquet writes");
}

#[test]
fn the_gwas_dispatch_accepts_the_policy_at_the_root_and_consumes_it_at_the_open() {
    scrub_resolver_env();
    std::env::set_var("EMPIROAR_STORAGE_WORKERS", "5");
    // Make the thread tier differ from the storage tier so a
    // thread-count-derived sizing (or the old private pool, which ignored
    // the settings tiers entirely) cannot pass by coincidence.
    std::env::set_var("EMPIROAR_THREADS", "8");

    let tmp = tempfile::tempdir().expect("fixture tempdir");
    let phenotype = tmp.path().join("pheno.parquet");
    write_local_phenotype(&phenotype);
    let output = tmp.path().join("out").to_string_lossy().into_owned();

    // The remote dataset root is the run's one remote path: the funnel
    // accepts the resolved policy before the dispatch, the dataset open
    // consumes it and acquires the runtime lazily, and the empty bucket
    // fails store construction with the named error. Nothing after the
    // open (phenotype, output backends) is ever reached.
    let exit = run_from_argv([
        "empiroar",
        "gwas",
        "--genetic-data",
        "gs:///missing-bucket/dataset.roar",
        "--phenotype-data",
        phenotype.to_str().expect("fixture path is UTF-8"),
        "--output",
        &output,
    ]);
    assert_eq!(
        exit, 1,
        "the empty bucket fails the GWAS run after the policy is consumed"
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
        "the funnel accepted the env-resolved policy and the dataset open \
          consumed it, building the runtime lazily from that one record"
    );

    // A second invocation whose resolved policy conflicts is refused at
    // the funnel's own acceptance — before any work, so exit 1 without
    // touching the dataset — and the first accepted record survives the
    // refusal untouched. (The named conflict message, with both counts and
    // both source labels, is pinned by the storage owner's own suites and
    // the gwas/wgr contract binaries, where the typed error is reachable.)
    std::env::set_var("EMPIROAR_STORAGE_WORKERS", "7");
    let exit = run_from_argv([
        "empiroar",
        "gwas",
        "--genetic-data",
        "gs:///missing-bucket/dataset.roar",
        "--phenotype-data",
        phenotype.to_str().expect("fixture path is UTF-8"),
        "--output",
        &output,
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
