//! End-to-end storage-policy acceptance and consumption for the
//! `empiroar ld-clump` dispatch.
//!
//! The ld-clump wrinkle: the pre-migration
//! facade reused the resolved *thread* count to size the remote
//! object-store runtime behind sumstats discovery (and fell back to a
//! single worker whenever `--threads` was unset), so discovery could
//! install a storage budget that disagreed with the one every other
//! remote creation of the run uses. Under the storage-policy owner the
//! **entry funnel** ([`run_from_argv`]: clap parse, settings resolution,
//! pool, policy acceptance, dispatch) accepts the resolved
//! `runtime.storage_workers` at its composition root before any dispatch,
//! and the run's remote paths merely *consume* that accepted policy —
//! discovery acquires the runtime lazily before the store is constructed.
//! This test drives the real funnel with an env-resolved storage policy
//! that differs from the env-resolved thread count, a local roar fixture
//! for `--genetic-data` (the repository opens before discovery), and a
//! remote `--parquet-results` root, and observes the process-global owner:
//!
//! - the funnel **accepts** the selected policy (the resolved count and
//!   its env source), and the discovery backend consumes it — the run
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

/// Build the smallest local roar dataset the ld-clump repository open
/// accepts: a handful of positional variants over a small cohort.
fn build_local_roar_fixture() -> tempfile::TempDir {
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;

    let dir = tempfile::tempdir().expect("fixture tempdir");
    let mut variants = Vec::new();
    for i in 0..5u32 {
        let mut g = ETXRoaringGenotype::new(format!("chr21:{}00:A:T", 100 + i));
        for s in (i * 10)..(i * 10 + 20) {
            g.encoded_homs.add(s);
        }
        variants.push(g);
    }
    let sample_ids: Vec<String> = (0..60).map(|i| format!("s{i}")).collect();
    ParquetGenotypeRepository::build_dataset(&variants, sample_ids)
        .output_path(
            dir.path()
                .join("dataset.roar")
                .to_str()
                .expect("fixture path is UTF-8"),
        )
        .description("ld-clump storage-policy fixture")
        .rows_per_batch(4)
        .batches_per_file(2)
        .threads(1)
        .build()
        .expect("fixture dataset builds");
    dir
}

#[test]
fn the_ld_clump_dispatch_accepts_the_policy_at_the_root_and_consumes_it_at_discovery() {
    scrub_resolver_env();
    std::env::set_var("EMPIROAR_STORAGE_WORKERS", "5");
    // Make the thread tier differ from the storage tier so a
    // thread-count-derived sizing (the pre-migration forwarder behind
    // discovery) cannot pass by coincidence.
    std::env::set_var("EMPIROAR_THREADS", "8");

    let fixture = build_local_roar_fixture();
    let dataset = fixture
        .path()
        .join("dataset.roar")
        .to_str()
        .expect("fixture path is UTF-8")
        .to_owned();
    let local_output = fixture
        .path()
        .join("out")
        .to_str()
        .expect("fixture path is UTF-8")
        .to_owned();

    // The repository over this local roar dataset opens before the
    // discovery source is constructed; the remote parquet-results root
    // then makes discovery the run's first (and only) remote path. The
    // funnel accepts the resolved policy before the dispatch, discovery
    // consumes it and acquires the runtime lazily, and the empty bucket
    // fails store construction with the named error.
    let exit = run_from_argv([
        "empiroar",
        "ld-clump",
        "--genetic-data",
        &dataset,
        "--output",
        &local_output,
        "--parquet-results",
        "gs:///missing-bucket/assoc",
        "--parquet-variant-id-field",
        "snp",
        "--parquet-p-field",
        "p",
        "--parquet-chrom-field",
        "c",
        "--parquet-pos-field",
        "pos",
    ]);
    assert_eq!(
        exit, 1,
        "the empty bucket fails the ld-clump run after the policy is consumed"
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
        "the funnel accepted the env-resolved policy and the discovery backend \
          consumed it, building the runtime lazily from that one record — \
          never the thread count"
    );

    // A second invocation whose resolved policy conflicts is refused at
    // the funnel's own acceptance — before any work, so exit 1 without
    // touching the dataset — and the first accepted record survives the
    // refusal untouched. (The named conflict message, with both counts and
    // both source labels, is pinned by the storage owner's own suites and
    // the ld/pheno contract binaries, where the typed error is reachable.)
    std::env::set_var("EMPIROAR_STORAGE_WORKERS", "7");
    let exit = run_from_argv([
        "empiroar",
        "ld-clump",
        "--genetic-data",
        &dataset,
        "--output",
        &local_output,
        "--parquet-results",
        "gs:///missing-bucket/assoc",
        "--parquet-variant-id-field",
        "snp",
        "--parquet-p-field",
        "p",
        "--parquet-chrom-field",
        "c",
        "--parquet-pos-field",
        "pos",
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
