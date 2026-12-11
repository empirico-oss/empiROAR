//! Composition-root storage-policy tests for the run-log cloud sink.
//!
//! `RunLogSession::open` takes no storage budget. A cloud root consumes the
//! policy a composition root accepted (`configure_storage_policy`), so the
//! dispatch/embed funnels carry no budget for the log's account, and a local
//! root never consults the
//! owner at all. The sink stays best-effort — a refusal never fails the
//! analysis, the session falls back to console-only, and the process-wide
//! slot is released for a later open. This binary is its own
//! integration-test process (the same isolation rule the storage
//! lifecycle suites apply) and runs one serial test against the real
//! process-global owner and the real process-wide run-log slot:
//!
//! - **local setup-free** — a local open with *nothing* accepted owns the
//!   slot and finishes to its final log file;
//! - **unconfigured remote refusal** — an empty-bucket cloud root with
//!   nothing accepted is refused by the named missing-policy diagnosis
//!   *before any store is constructed*: the open is console-only, no
//!   local scheme directory appears, and the owner stays `Unconfigured`;
//!   the slot is released, so a later open still owns the session — the
//!   best-effort contract;
//! - after this test's own composition root **accepts a policy**, the
//!   same cloud root proceeds past the owner and dies on the named
//!   empty-bucket store error, still console-only (a log failure never
//!   fails the run), with the runtime built lazily from the accepted
//!   policy (`RuntimeAvailable`) and the slot released again;
//! - a **differing later acceptance** at the root is refused with the
//!   typed conflict naming both counts and both source labels, and the
//!   first accepted record survives it.
//!
//! The remote step uses an empty-bucket `gs:///` URI: the owner check
//! precedes store construction, and the empty bucket fails construction
//! with a named error before any request is issued, so the whole test is
//! hermetic (no credentials, no network).

use std::fs;

use empiroar_runtime::run_log::{RunLogOutcome, RunLogPolicy, RunLogSession};

use empiroar_settings::Source;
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

fn unique_root(label: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!(
        "empiroar-run-log-policy-{label}-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4()
    ));
    fs::create_dir_all(&path).unwrap();
    path
}

#[test]
fn the_run_log_cloud_sink_consumes_the_accepted_policy() {
    // The run-log slot is process-wide: hold the shared test lock so a
    // sibling test in this binary cannot open between the assertions.
    let _serial = empiroar_runtime::run_log::logging_test_lock();

    let selected = settings_budget(
        5,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );

    // ------------------------------------------------------------------
    // Local setup-free: a local open with nothing accepted owns the slot
    // and finishes to its final file. There is no budget argument to
    // pass — a local root never consults the storage-policy owner.
    // ------------------------------------------------------------------
    let local_root = unique_root("local");
    let session = RunLogSession::open(
        local_root.to_str().expect("utf8 root"),
        "gwas",
        "local1",
        RunLogPolicy::default(),
    );
    assert!(
        session.object_name().is_some(),
        "a local open needs no storage setup"
    );
    RunLogSession::write_line("local-hello");
    session.finish(RunLogOutcome::Success);
    let local_log = fs::read_to_string(local_root.join("logs").join("gwas_run__local1.log"))
        .expect("the local session wrote its final file");
    assert!(local_log.contains("local-hello"), "{local_log}");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "a local run-log open must not accept or build anything"
    );

    // ------------------------------------------------------------------
    // Unconfigured remote refusal: the cloud root is refused by the named
    // missing-policy diagnosis *before* any store is constructed. The
    // open is best-effort console-only — never a panic, never a run
    // failure — no local scheme directory appears, the owner stays
    // `Unconfigured`, and the slot is released for a later open.
    // ------------------------------------------------------------------
    let refused = RunLogSession::open(REMOTE_ROOT, "gwas", "cloud1", RunLogPolicy::default());
    assert!(
        refused.object_name().is_none(),
        "an unconfigured cloud root must fall back to console-only"
    );
    refused.finish(RunLogOutcome::Success);
    assert!(
        !std::path::Path::new("gs:").exists(),
        "a refused cloud open must not create a local scheme directory"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "the refused cloud open must not accept a policy or build a runtime"
    );

    // The slot was released by the refusal: a later local open owns the
    // session again — the best-effort fallback leaves nothing occupied.
    let follow_up_root = unique_root("follow-up");
    let follow_up = RunLogSession::open(
        follow_up_root.to_str().expect("utf8 root"),
        "gwas",
        "follow1",
        RunLogPolicy::default(),
    );
    assert!(
        follow_up.object_name().is_some(),
        "the refused cloud open must release the slot for a later open"
    );
    follow_up.finish(RunLogOutcome::Success);

    // ------------------------------------------------------------------
    // Composition-root acceptance: this test is the process's
    // composition root, so it accepts the selected policy once — creating
    // no runtime by itself — and the same cloud root then proceeds past
    // the owner and dies on the named empty-bucket store error. The open
    // is still console-only (a log failure never fails the run), the
    // runtime is built lazily from the accepted policy, and the slot is
    // released again.
    // ------------------------------------------------------------------
    configure_storage_policy(&selected).expect("the composition root accepts the policy");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(selected.clone()),
        "acceptance alone must not construct the runtime"
    );

    let sink_failed = RunLogSession::open(REMOTE_ROOT, "gwas", "cloud2", RunLogPolicy::default());
    assert!(
        sink_failed.object_name().is_none(),
        "the empty-bucket store error must stay best-effort console-only"
    );
    sink_failed.finish(RunLogOutcome::Success);
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected.clone()),
        "the sink's store construction built the runtime lazily from the \
          accepted policy"
    );

    // The slot was released by the sink failure too: a later open owns it.
    let follow_up_root = unique_root("follow-up-cloud");
    let follow_up = RunLogSession::open(
        follow_up_root.to_str().expect("utf8 root"),
        "gwas",
        "follow2",
        RunLogPolicy::default(),
    );
    assert!(
        follow_up.object_name().is_some(),
        "the failed cloud open must release the slot for a later open"
    );
    follow_up.finish(RunLogOutcome::Success);

    // ------------------------------------------------------------------
    // A differing later acceptance at the root is refused with the typed
    // conflict naming both counts and both source labels — the root-level
    // guard — and the first accepted record survives the refusal
    // untouched. A run-log session consumes the owner; it never selects
    // a policy, so no open below can ever conflict on its own.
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

    // The record survived the refusal: another open under the surviving
    // accepted policy consumes it (the same named store error, not a
    // policy refusal) and stays best-effort.
    let still_console = RunLogSession::open(REMOTE_ROOT, "gwas", "cloud3", RunLogPolicy::default());
    assert!(
        still_console.object_name().is_none(),
        "still best-effort console-only"
    );
    still_console.finish(RunLogOutcome::Success);
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected),
        "the refused request left the first accepted record in place"
    );

    let _ = fs::remove_dir_all(&local_root);
    let _ = fs::remove_dir_all(&follow_up_root);
}
