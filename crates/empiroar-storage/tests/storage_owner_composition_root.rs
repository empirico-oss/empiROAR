//! Composition-root acceptance and cross-entry consumption (transitional
//! wrappers deleted).
//!
//! This binary replaces the pre-owner `ordering_helper_before_backend` /
//! `ordering_backend_before_helper` pair, which pinned the
//! *first-remote-caller-wins* ordering this change deliberately removes:
//! under the accepted-policy contract there is no ordering question — the
//! policy is accepted at the composition root (`configure_storage_policy`),
//! and every remote entry afterwards *consumes* it. Which entry runs first
//! does not size anything.
//!
//! It is its own integration-test process (the same isolation rule the
//! lifecycle and helper suites apply) and runs one serial test:
//!
//! - **local-only run** — a first, local-only acceptance records the
//!   policy (count and provenance) without remote I/O and without
//!   constructing a runtime; local helpers stay setup-free in between;
//! - **second local-only run** — a later acceptance of a different count
//!   fails by name *before any work*, even though neither run performed
//!   remote I/O — the invariant-2 scenario;
//! - **injection into accepted-only** — an owned runtime claimed with an
//!   equal count becomes the process runtime; the accepted policy and
//!   its first provenance are unchanged and the state moves to
//!   `RuntimeAvailable` (an accepted-only policy is never mistaken for
//!   an initialized runtime);
//! - **both orderings consume** — a remote helper before the analysis
//!   backend and the backend before the helper both consume the same
//!   accepted policy (equal requests from other tiers are idempotent).
//!
//! Well-formed-bucket roots (`gs://empiroar-storage-root-test/...`,
//! credentials scrubbed) are reserved for steps whose store construction
//! must succeed without issuing a request. Helper steps use empty-bucket
//! `gs:///` URIs whose store construction fails with a named error after
//! the owner's pass, keeping the whole test hermetic.

use empiroar_settings::{Source, Sourced};
use empiroar_storage::{
    configure_storage_policy, create_storage_backend, file_exists, inject_storage_runtime,
    read_text_file, storage_runtime_state, StorageRuntimeState, StorageWorkers,
};

/// A policy request shaped like the resolver's `runtime.storage_workers`
/// output.
fn settings_policy(count: u32, source: Source) -> StorageWorkers {
    StorageWorkers::from_settings(&Sourced::new(count, source))
}

/// The selected policy this process's composition root accepts.
fn selected_policy() -> StorageWorkers {
    settings_policy(
        4,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    )
}

/// Keep the remote factory hermetic: scrub every credential input the GCS
/// builder consults so the store constructs (no request is ever issued)
/// regardless of the invoking machine's ADC setup.
fn scrub_gcs_credential_env() {
    for key in [
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GOOGLE_GHA_CREDS_PATH",
        "CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE",
        "EMPIROAR_GCS_BEARER_TOKEN",
    ] {
        std::env::remove_var(key);
    }
}

/// Build a caller-owned runtime for the injection step.
fn owned_runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .thread_name("root-test-owned-runtime")
        .enable_all()
        .build()
        .expect("build the owned fixture runtime")
}

#[test]
fn composition_root_acceptance_replaces_first_remote_caller_ordering() {
    scrub_gcs_credential_env();
    let selected = selected_policy();

    // ------------------------------------------------------------------
    // A first, local-only run: its composition root accepts the policy —
    // count and provenance recorded — without any remote I/O and without
    // constructing a runtime. Local helpers stay setup-free in between.
    // ------------------------------------------------------------------
    configure_storage_policy(&selected).expect("the first run's root accepts the policy");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(selected.clone()),
        "the accepted policy exists without a runtime"
    );

    let temp = tempfile::tempdir().unwrap();
    let note = temp.path().join("note.txt");
    std::fs::write(&note, "root-fixture-content").unwrap();
    let note_str = note.to_string_lossy().into_owned();
    assert!(file_exists(&note_str).expect("local helper between the runs"));
    assert_eq!(
        read_text_file(&note_str).expect("local read between the runs"),
        "root-fixture-content"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(selected.clone()),
        "the local-only work constructed no runtime"
    );

    // ------------------------------------------------------------------
    // The second, local-only run whose snapshot requests a different
    // count is refused at ITS composition root, before any
    // output/session/analysis work — even though neither run performed
    // remote I/O.
    // ------------------------------------------------------------------
    let error = configure_storage_policy(&settings_policy(
        8,
        Source::Yaml {
            path: None,
            key: "runtime.storage_workers",
        },
    ))
    .expect_err("the conflicting local-only run must be refused before work");
    let message = error.to_string();
    assert!(
        message.contains("storage runtime conflict"),
        "the refusal is the typed conflict: {message}"
    );
    assert!(
        message.contains("4 worker(s) from env(EMPIROAR_STORAGE_WORKERS)"),
        "the accepted policy's count and source are named: {message}"
    );
    assert!(
        message.contains("8 worker(s) from yaml(runtime.storage_workers)"),
        "the refused request's count and source are named: {message}"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(selected.clone()),
        "the refused run released nothing"
    );

    // An equal acceptance from another tier passes — an SDK/CLI request
    // agreeing with the accepted policy is fine from any tier.
    configure_storage_policy(&settings_policy(4, Source::Explicit))
        .expect("an equal later acceptance passes");

    // ------------------------------------------------------------------
    // Injection into the accepted-only state: an owned runtime claimed
    // with an equal count becomes the process runtime, the first
    // provenance is retained, and the state distinguishes the now-built
    // runtime from the earlier accepted-only phase.
    // ------------------------------------------------------------------
    inject_storage_runtime(
        owned_runtime(),
        settings_policy(
            4,
            Source::Yaml {
                path: None,
                key: "runtime.storage_workers",
            },
        ),
    )
    .expect("an equal owned runtime is admitted against the accepted policy");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected.clone()),
        "the injected runtime is available while the first provenance is kept"
    );

    // ------------------------------------------------------------------
    // Both orderings consume the accepted policy. Helper before backend:
    // the remote helper's store construction (empty bucket: named error,
    // no request) happens after the owner's pass on the accepted policy.
    // ------------------------------------------------------------------
    let error = read_text_file("gs:///missing-bucket/dataset/notes.txt")
        .expect_err("the empty bucket fails store construction after the owner's pass");
    assert!(
        error.to_string().contains("Missing bucket"),
        "the helper consumed the accepted policy, not a conflict: {error}"
    );
    let helper_first = storage_runtime_state();
    assert_eq!(
        helper_first,
        StorageRuntimeState::RuntimeAvailable(selected.clone())
    );

    // Backend after helper (and, in reverse, the backend of the next
    // phase first): the factory on a well-formed root constructs its
    // store without a request, consuming the same accepted policy.
    let backend = create_storage_backend("gs://empiroar-storage-root-test/analysis")
        .expect("the analysis backend consumes the accepted policy");
    drop(backend);

    // Backend first, helper second: after a backend consumed the policy,
    // the budget-free helper with an equal (implicit) request proceeds to
    // its own store construction (store error, never a conflict) — no
    // helper signature carries a budget argument any more.
    let error = file_exists("gs:///missing-bucket/probe.txt")
        .expect_err("the empty bucket fails the helper's store construction");
    assert!(
        error.to_string().contains("Missing bucket"),
        "an equal helper request consumes the accepted policy: {error}"
    );

    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected),
        "the terminal state is the accepted policy with its runtime, first provenance kept"
    );
}
