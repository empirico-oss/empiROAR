//! Composition-root storage-policy acceptance tests for the genetic-utils
//! engines.
//!
//! The genetic-utils configs and helpers take no `runtime.storage_workers`
//! budget. Every remote storage creation — the run sessions' output
//! backends, the genotype dataset opens, the per-engine output backends,
//! the reference-loadings read, and the scattered-GRM gather's parts read
//! and gathered write — consumes the policy a composition root accepted
//! (`configure_storage_policy`), and no genetic-utils code selects or
//! installs a policy. This binary is its own integration-test process
//! (the same isolation rule the storage lifecycle suites apply) and runs
//! one serial test against the real process-global owner:
//!
//! - **local setup-free** — a full local PCA run succeeds with *nothing*
//!   accepted and no runtime constructed, with no budget argument to
//!   pass and no dummy value to invent;
//! - **unconfigured remote paths fail before side effects** — the PCA and
//!   GRM run sessions' output backends, the PCA genotype dataset open,
//!   the KING output backend (KING has no session, so its per-site
//!   backend is the run's first remote creation), the projection run
//!   session's output backend, the reference-loadings read, the query
//!   dataset open, and the scattered-GRM gather's parts read and
//!   gathered write all fail with the named `PolicyNotAccepted`
//!   diagnosis (naming the composition-root remedy) rather than the
//!   empty-bucket store error, proving the refusal happens before any
//!   store/client construction, and each leaves the owner
//!   `Unconfigured`;
//! - after this test's own composition root **accepts a policy**, the
//!   same remote sites proceed past the owner and die on the named
//!   empty-bucket store error, with the runtime built lazily from the
//!   accepted policy (`RuntimeAvailable`) — never a conflict, because a
//!   genetic-utils run makes no policy request at all;
//! - a **differing later acceptance** at the root is refused with the
//!   typed conflict naming both counts and both source labels, and the
//!   first accepted record survives it.
//!
//! Every remote step uses an empty-bucket `gs:///` URI: the owner check
//! precedes store construction, and the empty bucket fails construction
//! with a named error before any request is issued, so the whole test is
//! hermetic (no credentials, no network).

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genetic_utils::{
    gather_scattered_sparse, pc_project, run_grm, run_king, run_pca, GrmComputeMode, GrmConfig,
    GrmOutputFormat, KingConfig, PcaConfig, ProjectionConfig,
};
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_settings::Source;
use empiroar_storage::{
    configure_storage_policy, storage_runtime_state, StorageRuntimeState, WriteMode,
};

/// A remote root that fails store construction with a named error after
/// the owner has accepted a policy: an empty `gs` bucket.
const REMOTE_ROOT: &str = "gs:///missing-bucket/out";

/// A budget request shaped like the resolver's `runtime.storage_workers`
/// output, so the composition-root acceptance is exactly what an entry
/// funnel would accept.
fn settings_budget(count: u32, source: Source) -> empiroar_storage::StorageWorkers {
    empiroar_storage::StorageWorkers::from_settings(&empiroar_settings::Sourced::new(count, source))
}

/// The named missing-setup diagnosis: the message names the
/// composition-root remedy and never falls back to a default runtime.
fn assert_policy_not_accepted(error: &dyn std::error::Error, site: &str) {
    let message = error.to_string();
    assert!(
        message.contains("storage policy not accepted"),
        "{site} fails with the named missing-policy diagnosis: {message}"
    );
    assert!(
        message.contains("configure_storage_policy"),
        "{site} names the composition-root remedy: {message}"
    );
    assert!(
        !message.contains("Missing bucket"),
        "{site} is refused before store construction, so the empty-bucket \
          store error must not surface: {message}"
    );
}

/// The owner must still be `Unconfigured`: nothing the failed step did
/// may accept a policy or build a runtime.
fn assert_owner_unconfigured(site: &str) {
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "{site} must leave the owner unconfigured"
    );
}

/// Build a tiny local dataset: `n_samples` samples, `n_variants` variants,
/// with a deterministic pseudo-random genotype pattern that keeps every
/// variant polymorphic (the same fixture shape the PCA end-to-end suite
/// uses).
fn build_dataset(dir: &std::path::Path, n_samples: usize, n_variants: usize) -> String {
    let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("S{i:04}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> = (0..n_variants)
        .map(|v| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 1000 + v as u32));
            for s in 0..n_samples {
                match (s * 3 + v * 7) % 5 {
                    0 | 1 => {}
                    2 | 3 => {
                        g.hets.add(s as u32);
                    }
                    _ => {
                        g.encoded_homs.add(s as u32);
                    }
                }
            }
            g
        })
        .collect();

    let roar_dir = dir.join("dataset.roar");
    let path = roar_dir.to_str().expect("roar path").to_string();
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(&path)
        .description("genetic-utils storage-policy fixture")
        .rows_per_batch(8)
        .batches_per_file(1)
        .build()
        .expect("build dataset");
    path
}

/// A local PCA run's config over the fixture dataset.
fn pca_config(dataset: &str, output: &str, k: usize) -> PcaConfig {
    let mut config = PcaConfig::with_required_paths(dataset, output);
    config.k = k;
    config.block_size = 8;
    // Deliberately different from any accepted policy so a
    // thread-count-derived sizing cannot pass by coincidence; the thread
    // budget stays genuine analysis parallelism and remote I/O sizing is
    // the composition root's policy alone.
    config.num_threads = Some(8);
    config
}

/// A local GRM run's config over the fixture dataset.
fn grm_config(dataset: &str, output: &str) -> GrmConfig {
    let mut config = GrmConfig::with_required_paths(dataset, output);
    config.block_size = 8;
    config.min_maf = 0.0;
    config.num_screen_markers = 16;
    config.band_size = 8;
    config.num_threads = Some(8);
    config
}

/// A KING run's config over the fixture dataset (table output, the
/// default shape; KING has no run session).
fn king_config(dataset: &str, output: &str) -> KingConfig {
    let mut config = KingConfig::with_required_paths(dataset, output);
    config.block_size = 8;
    config.num_threads = Some(8);
    config
}

/// A projection run's config (the loadings root is the caller's).
fn projection_config(dataset: &str, loadings: &str, output: &str) -> ProjectionConfig {
    let mut config = ProjectionConfig::with_required_paths(dataset, loadings, output);
    config.block_size = 8;
    config.num_threads = Some(8);
    config
}

/// A real local `loadings` root, written by a local reference PCA with
/// `--loadings`, so the projection arms below exercise the real read
/// path rather than a hand-built fixture.
fn reference_loadings(tmp: &std::path::Path, dataset: &str) -> String {
    let out = tmp.join("reference");
    let mut config = pca_config(dataset, out.to_str().expect("utf8"), 2);
    config.compute_loadings = true;
    run_pca(config).expect("the local reference PCA must succeed");
    out.join("loadings").to_str().expect("utf8").to_string()
}

/// Scatter a two-part screen-refine GRM locally, so the gather arms
/// below read real scattered parts (the same production path the
/// gather's own tests and the GCTA oracle drive).
fn scatter_local_parts(tmp: &std::path::Path, dataset: &str) -> String {
    let scatter = tmp.join("scattered");
    for part in 1..=2 {
        let mut config = grm_config(dataset, scatter.to_str().expect("utf8"));
        config.sample_set_id = "EUR".to_string();
        config.compute_mode = GrmComputeMode::ScreenRefine;
        config.relatedness_cutoff = Some(0.05);
        config.grm_part = Some((part, 2));
        config.output_formats = [GrmOutputFormat::Parquet].into_iter().collect();
        run_grm(config).unwrap_or_else(|e| panic!("scatter part {part}/2: {e}"));
    }
    scatter.to_str().expect("utf8").to_string()
}

#[test]
fn genetic_utils_remote_paths_consume_the_accepted_policy() {
    let tmp = tempfile::tempdir().expect("fixture tempdir");
    let dataset = build_dataset(tmp.path(), 20, 40);
    let selected = settings_budget(
        5,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );

    // ------------------------------------------------------------------
    // Local setup-free: a full local PCA run succeeds with nothing
    // accepted and no runtime constructed. There is no budget argument
    // to pass — a local run cannot consult a policy it was never handed.
    // ------------------------------------------------------------------
    let local_out = tmp.path().join("pca_local");
    run_pca(pca_config(&dataset, local_out.to_str().expect("utf8"), 5))
        .expect("the local fixture run must succeed");
    assert_owner_unconfigured("the local PCA run");

    // The reference loadings the projection arms read (still fully
    // local: the owner stays unconfigured through this write too).
    let loadings = reference_loadings(tmp.path(), &dataset);
    assert_owner_unconfigured("the local reference-PCA loadings write");

    // ------------------------------------------------------------------
    // Unconfigured remote paths: every site fails with the named
    // PolicyNotAccepted diagnosis — naming the composition-root remedy —
    // before any store is constructed (the empty-bucket store error must
    // not surface), and installs nothing.
    // ------------------------------------------------------------------
    // The PCA run session's output backend: `run_pca` opens its
    // `RunSession` on the output root before any work.
    let error = run_pca(pca_config(&dataset, REMOTE_ROOT, 5))
        .expect_err("an unconfigured remote output must fail before the run");
    assert_policy_not_accepted(&*error, "the PCA run-session output backend");

    // The remote genotype dataset open behind an otherwise local run:
    // the session on the local output opens, then the repository open is
    // the run's one remote creation. The same budget-free constructor
    // serves GRM, KING, and the projection's query/reference opens.
    let local_out = tmp.path().join("pca_remote_input");
    let mut config = pca_config(&dataset, local_out.to_str().expect("utf8"), 5);
    config.genetic_data_path = "gs:///missing-bucket/dataset.roar".to_string();
    let error =
        run_pca(config).expect_err("an unconfigured remote genotype input must fail at the open");
    assert_policy_not_accepted(&*error, "the genetic-utils genotype dataset open");

    // The GRM run session's output backend.
    let error = run_grm(grm_config(&dataset, REMOTE_ROOT))
        .expect_err("an unconfigured remote output must fail before the run");
    assert_policy_not_accepted(&*error, "the GRM run-session output backend");

    // The KING output backend: KING has no run session, so this per-site
    // backend is the run's first remote creation (local dataset, remote
    // output root).
    let error = run_king(king_config(&dataset, REMOTE_ROOT), None)
        .expect_err("an unconfigured remote KING output must fail before the run");
    assert_policy_not_accepted(&*error, "the KING output backend");

    // The projection run session's output backend.
    let error = pc_project(projection_config(&dataset, &loadings, REMOTE_ROOT))
        .expect_err("an unconfigured remote projection output must fail before the run");
    assert_policy_not_accepted(&*error, "the projection run-session output backend");

    // The reference-loadings read: a remote `--loadings` root behind an
    // otherwise local run (local output, local query dataset), refused at
    // the backend the loadings are read through.
    let local_out = tmp.path().join("project_remote_loadings");
    let error = pc_project(projection_config(
        &dataset,
        REMOTE_ROOT,
        local_out.to_str().expect("utf8"),
    ))
    .expect_err("an unconfigured remote loadings read must fail at the backend");
    assert_policy_not_accepted(&*error, "the projection reference-loadings read");

    // The query dataset open: real local loadings, local output, remote
    // query dataset — the repository open is the run's one remote
    // creation in that shape.
    let local_out = tmp.path().join("project_remote_query");
    let error = pc_project(projection_config(
        REMOTE_ROOT,
        &loadings,
        local_out.to_str().expect("utf8"),
    ))
    .expect_err("an unconfigured remote query dataset must fail at the open");
    assert_policy_not_accepted(&*error, "the projection query dataset open");

    // The scattered-GRM gather's parts read: a remote `--grm-input` root
    // is refused at the read backend before the parts are listed.
    let sample_ids: Vec<String> = (0..3).map(|i| format!("s{i}")).collect();
    let error = gather_scattered_sparse(
        REMOTE_ROOT,
        "/unused-local-output",
        "EUR",
        &[GrmOutputFormat::GctaSp],
        WriteMode::ErrorIfExists,
        || Ok(sample_ids.clone()),
    )
    .expect_err("an unconfigured remote parts read must fail at the backend");
    assert_policy_not_accepted(&*error, "the scattered-GRM gather parts read");

    // The gather's gathered write: real local scattered parts behind a
    // remote `--output` root, refused at the write backend before the
    // parts are read.
    let scattered = scatter_local_parts(tmp.path(), &dataset);
    let error = gather_scattered_sparse(
        &scattered,
        REMOTE_ROOT,
        "EUR",
        &[GrmOutputFormat::GctaSp],
        WriteMode::ErrorIfExists,
        || Ok(sample_ids.clone()),
    )
    .expect_err("an unconfigured remote gathered write must fail at the backend");
    assert_policy_not_accepted(&*error, "the scattered-GRM gather write backend");

    assert_owner_unconfigured("the refused remote genetic-utils sites");

    // ------------------------------------------------------------------
    // Composition-root acceptance: this test is the process's composition
    // root, so it accepts the selected policy once — creating no runtime
    // by itself — and the same remote sites then proceed past the owner
    // and die on the named empty-bucket store error, with the runtime
    // built lazily from the accepted policy. No genetic-utils call can
    // conflict any more: it makes no policy request at all.
    // ------------------------------------------------------------------
    configure_storage_policy(&selected).expect("the composition root accepts the policy");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(selected.clone()),
        "acceptance alone must not construct the runtime"
    );

    // The PCA run session's output backend under the accepted policy.
    let error = run_pca(pca_config(&dataset, REMOTE_ROOT, 5))
        .expect_err("under the accepted policy the empty bucket fails store construction");
    let message = error.to_string();
    assert!(
        message.contains("Missing bucket"),
        "under the accepted policy the remote output proceeds to the named \
          empty-bucket store error: {message}"
    );
    assert!(
        !message.contains("storage policy not accepted"),
        "a configured remote output is not a policy refusal: {message}"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected.clone()),
        "the first remote acquisition builds the runtime from the accepted policy"
    );

    // The KING output backend under the same accepted policy: proceeds to
    // the same named store error.
    let error = run_king(king_config(&dataset, REMOTE_ROOT), None)
        .expect_err("under the accepted policy the KING output fails at store construction");
    let message = error.to_string();
    assert!(
        message.contains("Missing bucket"),
        "the configured KING output proceeds to the named empty-bucket \
          store error: {message}"
    );

    // The gather's parts read under the same accepted policy.
    let error = gather_scattered_sparse(
        REMOTE_ROOT,
        "/unused-local-output",
        "EUR",
        &[GrmOutputFormat::GctaSp],
        WriteMode::ErrorIfExists,
        || Ok(sample_ids.clone()),
    )
    .expect_err("under the accepted policy the gather parts read fails at store construction");
    let message = error.to_string();
    assert!(
        message.contains("Missing bucket"),
        "the configured gather parts read proceeds to the named empty-bucket \
          store error: {message}"
    );
    assert!(
        !message.contains("storage runtime conflict"),
        "a genetic-utils run makes no policy request, so it can never conflict: {message}"
    );

    // The accepted record and its provenance survived every consumed run.
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected.clone()),
        "the accepted record keeps the composition root's policy and provenance"
    );

    // ------------------------------------------------------------------
    // A differing later acceptance at the root is refused with the typed
    // conflict naming both counts and both source labels — the root-level
    // guard this contract pins beside the per-site consumption above — and
    // the first accepted record survives the refusal untouched.
    // ------------------------------------------------------------------
    let differing = settings_budget(
        7,
        Source::Yaml {
            path: None,
            key: "runtime.storage_workers",
        },
    );
    let conflict = configure_storage_policy(&differing)
        .expect_err("a differing count must conflict at the root");
    let message = conflict.to_string();
    assert!(
        message.contains("storage runtime conflict"),
        "the differing acceptance surfaces the typed conflict: {message}"
    );
    assert!(
        message.contains("7 worker(s) from yaml(runtime.storage_workers)"),
        "the conflict names the requested count and its settings label: {message}"
    );
    assert!(
        message.contains("5 worker(s) from env(EMPIROAR_STORAGE_WORKERS)"),
        "the conflict names the accepted count and its settings label: {message}"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected),
        "the refused request left the first accepted record in place"
    );
}
