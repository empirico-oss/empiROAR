//! Budget-free storage-helper tests against the accepted-policy owner
//! (transitional wrappers deleted).
//!
//! `file_exists`, `read_text_file`, and the shard glob are the helpers a
//! run reaches *before* any analysis backend exists. Under the
//! accepted-policy contract they take **no budget argument**: local paths
//! work with no setup at all, and remote paths consume the policy a
//! composition root already accepted, failing with the named
//! `PolicyNotAccepted` diagnosis before any store/client construction
//! when nothing was accepted. This binary is its own integration-test
//! process (the same isolation rule the lifecycle suite applies) and runs
//! one serial test:
//!
//! - **local setup-free** — the helpers keep local paths functional with
//!   nothing accepted and construct no runtime;
//! - **unconfigured remote** — every remote helper fails with the named
//!   policy diagnosis *before* store construction (the empty-bucket URI
//!   would fail with "Missing bucket" if construction were reached);
//! - **root acceptance** — configuring the policy at the test root (the
//!   way composition roots will) lets the remote helpers proceed to
//!   store construction, and an equal acceptance from another tier keeps
//!   the first provenance.
//!
//! Every remote step uses an empty-bucket `gs:///` URI so the whole test
//! is hermetic (no credentials, no network).

use empiroar_settings::{Source, Sourced};
use empiroar_storage::{
    accepted_storage_policy, configure_storage_policy, expand_shard_glob, file_exists,
    read_text_file, storage_runtime_state, StorageRuntimeState, StorageWorkers,
};

/// A policy request shaped like the resolver's `runtime.storage_workers`
/// output, so assertions compare against exactly what a composition root
/// would accept.
fn settings_policy(count: u32, source: Source) -> StorageWorkers {
    StorageWorkers::from_settings(&Sourced::new(count, source))
}

#[test]
fn the_storage_helpers_consume_the_accepted_policy() {
    // ------------------------------------------------------------------
    // Local setup-free: the budget-free helpers keep local paths
    // functional with NOTHING accepted and construct no runtime.
    // ------------------------------------------------------------------
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("chr1.txt");
    std::fs::write(&file, "helper-content").unwrap();
    let file_str = file.to_string_lossy().into_owned();
    let pattern = format!("{}/*.txt", temp.path().display());

    assert!(file_exists(&file_str).expect("local file exists with no setup"));
    assert_eq!(
        read_text_file(&file_str).expect("local read with no setup"),
        "helper-content"
    );
    let globbed = expand_shard_glob(&pattern, &["txt"]).expect("local glob with no setup");
    assert_eq!(globbed, vec![file_str.clone()]);
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "local-only helper use must not accept a policy or construct a runtime"
    );

    // ------------------------------------------------------------------
    // Unconfigured remote: every helper fails with the named policy
    // diagnosis BEFORE store construction — the empty-bucket URI would
    // fail with "Missing bucket" if construction were reached.
    // ------------------------------------------------------------------
    for error in [
        file_exists("gs:///missing-bucket/probe.txt")
            .expect_err("unconfigured remote existence check")
            .to_string(),
        read_text_file("gs:///missing-bucket/probe.txt")
            .expect_err("unconfigured remote text read")
            .to_string(),
        expand_shard_glob("gs:///missing-bucket/chr*.txt", &["txt"])
            .expect_err("unconfigured remote glob")
            .to_string(),
    ] {
        assert!(
            error.contains("storage policy not accepted"),
            "the named missing-setup diagnosis: {error}"
        );
        assert!(
            !error.contains("Missing bucket"),
            "the refusal fired before store construction: {error}"
        );
    }
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "the refused remote helpers accepted nothing"
    );

    // ------------------------------------------------------------------
    // Root acceptance: configuring the selected policy at this test's
    // root (the composition-root pattern) lets the remote helpers proceed
    // to store construction, which the empty bucket fails with a named
    // error — after the owner's pass.
    // ------------------------------------------------------------------
    let selected = settings_policy(
        5,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );
    configure_storage_policy(&selected).expect("accept the selected policy at the test root");

    let error = file_exists("gs:///missing-bucket/probe.txt")
        .expect_err("the empty bucket fails store construction after the owner's pass");
    assert!(
        error.to_string().contains("Missing bucket"),
        "the store failure is the named empty-bucket error: {error}"
    );
    assert_eq!(
        accepted_storage_policy(),
        Some(selected.clone()),
        "the first remote helper consumed the accepted policy"
    );

    // An equal acceptance from another tier is idempotent and keeps the
    // first provenance.
    configure_storage_policy(&settings_policy(
        5,
        Source::Yaml {
            path: None,
            key: "runtime.storage_workers",
        },
    ))
    .expect("an equal acceptance from another tier is idempotent");
    assert_eq!(
        accepted_storage_policy(),
        Some(selected),
        "the equal acceptance kept the first provenance"
    );
}
