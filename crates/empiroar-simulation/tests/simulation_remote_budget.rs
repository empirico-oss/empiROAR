//! Composition-root storage-policy acceptance tests for the simulation
//! pipeline.
//!
//! The simulation entry points carry no storage budget. Remote storage
//! creation (the reference pass's FASTA backend, the ingest's output backend,
//! the missingness rewrite's input reader and output backend, and the
//! orchestrator's backends over the same) consumes the policy a composition
//! root accepted. The storage-policy owner change
//! removes that transport: the entry points take only their configs, a
//! remote path consumes the policy a composition root accepted
//! (`configure_storage_policy`), and no simulation code selects or installs
//! a policy. The wire-level `storage_workers` override (the field
//! `reference_from_tree` has always carried) is resolved by the pyo3
//! composition root as the explicit tier of the same settings layering —
//! pinned in the extension crate's own tests — and never reaches the
//! algorithms. This binary is its own integration-test process (the same
//! isolation rule the storage lifecycle suites apply) and runs one serial
//! test against the real process-global owner:
//!
//! - **local setup-free** — full local `reference_from_tree` and
//!   `trees_to_roar` runs succeed with *nothing* accepted and no runtime
//!   constructed, with no budget argument to pass and no dummy value to
//!   invent;
//! - **unconfigured remote paths fail before side effects** — the
//!   reference pass's FASTA backend, the missingness rewrite's input
//!   reader and output backend, the ingest's output backend, and the
//!   orchestrator's ingest backend all fail with the named
//!   `PolicyNotAccepted` diagnosis (naming the composition-root remedy)
//!   rather than the empty-bucket store error, proving the refusal happens
//!   before any store/client construction, and each leaves the owner
//!   `Unconfigured`;
//! - after this test's own composition root **accepts a policy**, the same
//!   remote sites proceed past the owner and die on the named
//!   empty-bucket store error, with the runtime built lazily from the
//!   accepted policy (`RuntimeAvailable`) — never a conflict, because a
//!   simulation run makes no policy request at all;
//! - a **differing later acceptance** at the root is refused with the
//!   typed conflict naming both counts and both source labels, and the
//!   first accepted record survives it.
//!
//! Every remote step uses an empty-bucket `gs:///` URI: the owner check
//! precedes store construction, and the empty bucket fails construction
//! with a named error before any request is issued, so the whole test is
//! hermetic (no credentials, no network).

use empiroar_settings::Source;
use empiroar_simulation::fixtures;
use empiroar_simulation::pipeline::cohort::{simulate_cohort_to_roar, SimulateCohortConfig};
use empiroar_simulation::pipeline::missingness::{add_missingness, AddMissingnessConfig};
use empiroar_simulation::pipeline::reference::{reference_from_tree, ReferenceFromTreeConfig};
use empiroar_simulation::pipeline::trees_to_roar::{trees_to_roar, TreesToRoarConfig};
use empiroar_storage::{configure_storage_policy, storage_runtime_state, StorageRuntimeState};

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

/// The site proceeded past the owner and died on the empty bucket.
fn assert_missing_bucket(error: &dyn std::error::Error, site: &str) {
    let message = error.to_string();
    assert!(
        message.contains("Missing bucket"),
        "{site} proceeds to the named empty-bucket store error under the \
          accepted policy: {message}"
    );
    assert!(
        !message.contains("storage policy not accepted"),
        "{site} is not a policy refusal under the accepted policy: {message}"
    );
    assert!(
        !message.contains("storage runtime conflict"),
        "{site} makes no policy request, so it can never conflict: {message}"
    );
}

/// One fixture workspace: a dumped three-tree cohort, so the laziness step
/// and the missingness step share one tempdir.
struct Fixture {
    dir: tempfile::TempDir,
    trees: String,
}

impl Fixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().expect("fixture tempdir");
        let trees_path = dir.path().join("cohort.trees");
        fixtures::dump(&fixtures::three_tree_diploid_cohort(), &trees_path).expect("dump trees");
        Fixture {
            trees: trees_path.to_str().expect("utf8 path").to_owned(),
            dir,
        }
    }

    fn path(&self, name: &str) -> String {
        self.dir
            .path()
            .join(name)
            .to_str()
            .expect("utf8 path")
            .to_owned()
    }
}

#[test]
fn simulation_remote_paths_consume_the_accepted_policy() {
    let fixture = Fixture::new();

    let selected = settings_budget(
        5,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );

    // ------------------------------------------------------------------
    // Local setup-free: a full local reference pass and a full local
    // ingest succeed with nothing accepted and no runtime constructed.
    // There is no budget argument to pass — a local run cannot consult a
    // policy it was never handed.
    // ------------------------------------------------------------------
    let reference = ReferenceFromTreeConfig::new(fixture.trees.clone(), fixture.path("ref.fasta"));
    reference_from_tree(&reference).expect("the local reference pass must succeed");

    let ingest = TreesToRoarConfig::new(fixture.trees.clone(), fixture.path("local_out.roar"));
    let local_dataset = fixture.path("local_out.roar");
    let written = trees_to_roar(&ingest).expect("the local ingest must succeed");
    assert_eq!(written.rows_written, 6, "the fixture cohort's rows");
    assert_owner_unconfigured("the local simulation runs");

    // ------------------------------------------------------------------
    // Unconfigured remote paths: every site fails with the named
    // PolicyNotAccepted diagnosis — naming the composition-root remedy —
    // before any store is constructed (the empty-bucket store error must
    // not surface), and installs nothing.
    // ------------------------------------------------------------------
    // The reference pass's FASTA backend: local trees, remote FASTA.
    let reference =
        ReferenceFromTreeConfig::new(fixture.trees.clone(), format!("{REMOTE_ROOT}/ref.fasta"));
    let error = reference_from_tree(&reference)
        .expect_err("an unconfigured remote FASTA must fail before the run");
    assert_policy_not_accepted(&error, "the reference pass's FASTA backend");

    // The ingest's output backend: local trees, remote output root.
    let ingest = TreesToRoarConfig::new(fixture.trees.clone(), format!("{REMOTE_ROOT}/out.roar"));
    let error = trees_to_roar(&ingest)
        .expect_err("an unconfigured remote ingest output must fail before the run");
    assert_policy_not_accepted(&error, "the ingest's output backend");

    // The missingness rewrite's input reader: remote input, local output.
    let mask = AddMissingnessConfig::new(
        format!("{REMOTE_ROOT}/input.roar"),
        fixture.path("local_masked.roar"),
        0.1,
    );
    let error = add_missingness(&mask)
        .expect_err("an unconfigured remote missingness input must fail at the open");
    assert_policy_not_accepted(&error, "the missingness rewrite's input reader");

    // The missingness rewrite's output backend: the local dataset the
    // laziness step wrote, remote masked-output root.
    let mask = AddMissingnessConfig::new(
        local_dataset.clone(),
        format!("{REMOTE_ROOT}/masked.roar"),
        0.1,
    );
    let error = add_missingness(&mask)
        .expect_err("an unconfigured remote missingness output must fail at the open");
    assert_policy_not_accepted(&error, "the missingness rewrite's output backend");

    // The orchestrator's ingest backend: its output root is the run's
    // first remote creation when no reference is requested.
    let orchestrated =
        SimulateCohortConfig::new(fixture.trees.clone(), format!("{REMOTE_ROOT}/coh.roar"));
    let error = simulate_cohort_to_roar(&orchestrated)
        .expect_err("an unconfigured remote orchestrated output must fail at the open");
    assert_policy_not_accepted(&error, "the orchestrator's ingest backend");

    assert_owner_unconfigured("the refused remote simulation sites");

    // ------------------------------------------------------------------
    // Composition-root acceptance: this test is the process's composition
    // root, so it accepts the selected policy once — creating no runtime
    // by itself — and the same remote sites then proceed past the owner
    // and die on the named empty-bucket store error, with the runtime
    // built lazily from the accepted policy. No simulation call can
    // conflict any more: it makes no policy request at all.
    // ------------------------------------------------------------------
    configure_storage_policy(&selected).expect("the composition root accepts the policy");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(selected.clone()),
        "acceptance alone must not construct the runtime"
    );

    // The reference pass's FASTA backend under the accepted policy.
    let reference =
        ReferenceFromTreeConfig::new(fixture.trees.clone(), format!("{REMOTE_ROOT}/ref.fasta"));
    let error = reference_from_tree(&reference)
        .expect_err("under the accepted policy the empty bucket fails store construction");
    assert_missing_bucket(&error, "the reference pass's FASTA backend");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected.clone()),
        "the first remote acquisition builds the runtime from the accepted policy"
    );

    // The ingest's output backend under the same accepted policy.
    let ingest = TreesToRoarConfig::new(fixture.trees.clone(), format!("{REMOTE_ROOT}/out.roar"));
    let error = trees_to_roar(&ingest)
        .expect_err("under the accepted policy the ingest output fails at store construction");
    assert_missing_bucket(&error, "the ingest's output backend");

    // The missingness rewrite's input reader under the same policy.
    let mask = AddMissingnessConfig::new(
        format!("{REMOTE_ROOT}/input.roar"),
        fixture.path("local_masked.roar"),
        0.1,
    );
    let error = add_missingness(&mask)
        .expect_err("under the accepted policy the remote input fails at store construction");
    assert_missing_bucket(&error, "the missingness rewrite's input reader");

    // The orchestrator's ingest backend under the same policy.
    let orchestrated =
        SimulateCohortConfig::new(fixture.trees.clone(), format!("{REMOTE_ROOT}/coh.roar"));
    let error = simulate_cohort_to_roar(&orchestrated)
        .expect_err("under the accepted policy the orchestrated ingest fails at the open");
    assert_missing_bucket(&error, "the orchestrator's ingest backend");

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
