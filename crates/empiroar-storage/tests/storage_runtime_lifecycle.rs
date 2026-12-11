//! Integration tests for the accepted-policy storage owner.
//!
//! The accepted policy record and the shared Tokio runtime are
//! process-global, so this file is its own integration-test binary on
//! purpose (the same isolation rule the thread-budget and settings suites
//! apply): the whole lifecycle runs inside one test function, serially,
//! against the real process-global owner of a fresh process. The pure
//! decision table is pinned without globals in `backend.rs`; everything
//! here exercises the real owner, the budget-free factory/helpers, and
//! `create_storage_backend_from_store`.
//!
//! What is pinned here, per the task-2 contract:
//!
//! - **local laziness** — the budget-free helpers keep local paths
//!   functional with *no setup at all* and construct no runtime;
//! - **missing setup is named** — an unconfigured remote helper fails with
//!   the `PolicyNotAccepted` diagnosis (naming the composition-root
//!   remedy) *before* any store/client construction or network side
//!   effect, and the direct accessor refuses the same way;
//! - **acceptance without runtime** — `configure_storage_policy` records
//!   the policy (count and provenance) while the owner state stays
//!   `AcceptedOnly`: an accepted policy is never misrepresented as an
//!   initialized runtime;
//! - **acceptance conflicts** — a second, conflicting acceptance fails by
//!   name even though neither run performed remote I/O (the local-only
//!   invariant 2 scenario);
//! - **idempotence and validation** — an equal count from another tier
//!   keeps the first provenance; zero and overflowing counts are refused
//!   by name;
//! - **lazy acquisition** — the direct accessor builds exactly one runtime
//!   from the accepted policy and is observable as `RuntimeAvailable`;
//! - **injection** — into a built runtime, an equal claim is idempotent
//!   (pointer-stable) and a differing one conflicts without state change;
//! - budget-free remote factory/from-store entries consume the accepted
//!   policy.

use empiroar_settings::{Source, Sourced};
use empiroar_storage::{
    accepted_storage_policy, configure_storage_policy, create_storage_backend,
    create_storage_backend_from_store, file_exists, inject_storage_runtime, read_text_file,
    storage_runtime, storage_runtime_state, StorageRuntimeError, StorageRuntimeState,
    StorageWorkers,
};
use object_store::memory::InMemory;
use object_store::ObjectStore;
use std::sync::Arc;

/// A policy request shaped like the resolver's `runtime.storage_workers`
/// output, so the assertions compare against exactly what a composition
/// root would hand the owner.
fn settings_policy(count: u32, source: Source) -> StorageWorkers {
    StorageWorkers::from_settings(&Sourced::new(count, source))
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

/// Build a caller-owned runtime for the injection steps: a caller already
/// holds a Tokio runtime and hands it to the storage owner instead of
/// asking for one to be built.
fn owned_runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .thread_name("lifecycle-test-owned-runtime")
        .enable_all()
        .build()
        .expect("build the owned fixture runtime")
}

/// The full lifecycle in one serial test: every step below either accepts,
/// compares against, or builds from the process-global owner this binary
/// shares.
#[test]
fn the_storage_owner_separates_policy_acceptance_from_runtime_construction() {
    scrub_gcs_credential_env();

    // ------------------------------------------------------------------
    // Unconfigured: no policy, no runtime. Local budget-free helpers need
    // no setup and construct nothing — invariant 4.
    // ------------------------------------------------------------------
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "a fresh process owns neither policy nor runtime"
    );
    assert_eq!(accepted_storage_policy(), None);

    let temp = tempfile::tempdir().unwrap();
    let note = temp.path().join("note.txt");
    std::fs::write(&note, "lifecycle-content").unwrap();
    let note_str = note.to_string_lossy().into_owned();
    let dir_str = temp.path().to_string_lossy().to_string();

    let backend = create_storage_backend(&dir_str).expect("local backends need no setup");
    assert!(backend.is_directory(&dir_str).unwrap());
    assert!(file_exists(&note_str).expect("local existence check needs no setup"));
    assert_eq!(
        read_text_file(&note_str).expect("local text read needs no setup"),
        "lifecycle-content"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "local-only helper use must not construct a storage runtime"
    );

    // ------------------------------------------------------------------
    // Missing setup is named, before any client/network side effect: the
    // empty-bucket URI would fail store construction with "Missing
    // bucket", so observing the policy diagnosis instead proves the check
    // precedes store construction — invariant 5.
    // ------------------------------------------------------------------
    let error = file_exists("gs:///missing-bucket/probe.txt")
        .expect_err("an unconfigured remote helper must fail");
    let message = error.to_string();
    assert!(
        message.contains("storage policy not accepted"),
        "the missing-setup diagnosis is the named policy error: {message}"
    );
    assert!(
        message.contains("configure_storage_policy"),
        "the remedy names the acceptance API: {message}"
    );
    assert!(
        message.contains("composition root"),
        "the remedy names where acceptance belongs: {message}"
    );
    assert!(
        !message.contains("Missing bucket"),
        "the refusal fired before store construction: {message}"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "the refused remote call accepted nothing"
    );
    let error = storage_runtime().expect_err("the direct accessor refuses without policy");
    assert!(
        matches!(error, StorageRuntimeError::PolicyNotAccepted),
        "the direct accessor names the missing policy: {error}"
    );

    // ------------------------------------------------------------------
    // Acceptance WITHOUT runtime: configure validates and records the
    // count and provenance, creating no Tokio runtime, thread, client, or
    // remote I/O — invariant 1. An accepted-only policy is deliberately
    // distinct from an initialized runtime in the diagnostics.
    // ------------------------------------------------------------------
    let accepted = settings_policy(4, Source::Explicit);
    configure_storage_policy(&accepted).expect("the first acceptance records the policy");
    assert_eq!(accepted_storage_policy(), Some(accepted.clone()));
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(accepted.clone()),
        "an accepted policy without a runtime is not an initialized runtime"
    );

    // ------------------------------------------------------------------
    // Invariant 2: a second, local-only acceptance of a DIFFERENT count
    // fails by name even though neither run performed remote I/O — the
    // acceptance at the composition root is the only policy decision.
    // ------------------------------------------------------------------
    let error = configure_storage_policy(&settings_policy(
        8,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    ))
    .expect_err("the conflicting second acceptance must fail before work");
    assert!(
        matches!(error, StorageRuntimeError::Conflict { .. }),
        "the conflicting acceptance is a typed conflict: {error}"
    );
    let message = error.to_string();
    assert!(
        message.contains("storage runtime conflict"),
        "the conflict names the resource: {message}"
    );
    assert!(
        message.contains("4") && message.contains("8"),
        "both counts are reported: {message}"
    );
    assert!(
        message.contains("explicit") && message.contains("env(EMPIROAR_STORAGE_WORKERS)"),
        "both source labels are reported: {message}"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(accepted.clone()),
        "the refused acceptance released nothing"
    );

    // An equal acceptance from another tier is idempotent and keeps the
    // FIRST provenance — invariant 3.
    configure_storage_policy(&settings_policy(4, Source::Derived))
        .expect("an equal acceptance is idempotent");
    configure_storage_policy(&settings_policy(
        4,
        Source::Yaml {
            path: None,
            key: "runtime.storage_workers",
        },
    ))
    .expect("an equal direct acceptance is idempotent");
    assert_eq!(
        accepted_storage_policy(),
        Some(accepted.clone()),
        "idempotent acceptances keep the first provenance"
    );

    // ------------------------------------------------------------------
    // Validation: zero and overflowing counts are refused by name and
    // accept nothing.
    // ------------------------------------------------------------------
    let error = configure_storage_policy(&settings_policy(0, Source::Explicit))
        .expect_err("a zero count must be refused");
    assert!(matches!(error, StorageRuntimeError::Invalid { .. }));
    assert_eq!(
        accepted_storage_policy(),
        Some(accepted.clone()),
        "the refused zero acceptance changed nothing"
    );
    let error = StorageWorkers::from_call_site(usize::MAX)
        .expect_err("an overflowing count is refused at construction");
    assert!(matches!(error, StorageRuntimeError::Invalid { .. }));

    // ------------------------------------------------------------------
    // Lazy acquisition: the direct accessor builds exactly one runtime
    // from the accepted policy and hands the same one out afterwards —
    // invariants 5 and 6.
    // ------------------------------------------------------------------
    let runtime = storage_runtime().expect("lazy acquisition from the accepted policy");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(accepted.clone()),
        "acquisition is observable as a built runtime"
    );
    assert!(
        std::ptr::eq(storage_runtime().expect("second acquisition"), runtime),
        "the runtime is built exactly once"
    );

    // ------------------------------------------------------------------
    // Budget-free remote entries consume the accepted policy: the factory
    // acquires (already built here) before its store constructs
    // (hermetic: no request is ever issued), and from-store wraps an
    // externally provided store whose I/O runs on the shared runtime.
    // ------------------------------------------------------------------
    let backend = create_storage_backend("gs://empiroar-storage-lifecycle-test/prefix")
        .expect("the remote factory consumes the accepted policy");
    drop(backend);

    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let backend = create_storage_backend_from_store(
        Arc::clone(&store),
        "gs://empiroar-storage-lifecycle-test/prefix",
    )
    .expect("wrap the in-memory store");
    backend
        .write_file("prefix/obj.bin", vec![1, 2, 3])
        .expect("in-memory I/O runs on the shared runtime");

    // ------------------------------------------------------------------
    // Injection into a built runtime — invariant 8: an equal claim is
    // satisfied by the existing runtime (the passed one is dropped
    // unused, pointer-stable), and a differing one conflicts without
    // changing policy or runtime.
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
    .expect("an equal injection into the built runtime is idempotent");
    assert!(
        std::ptr::eq(storage_runtime().unwrap(), runtime),
        "an equal injection does not replace the built runtime"
    );
    let error = inject_storage_runtime(owned_runtime(), settings_policy(8, Source::Explicit))
        .expect_err("a differing injection conflicts");
    assert!(matches!(error, StorageRuntimeError::Conflict { .. }));
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(accepted.clone()),
        "the refused injection changed nothing"
    );

    // Local paths stay setup-free even with the runtime built.
    let backend = create_storage_backend(&dir_str).expect("local paths stay setup-free");
    assert!(backend.is_directory(&dir_str).unwrap());
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(accepted),
        "the terminal state is the accepted policy with its built runtime"
    );
}
