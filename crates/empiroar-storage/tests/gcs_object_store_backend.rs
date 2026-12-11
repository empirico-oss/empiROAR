//! Live-GCS integration test for `ObjectStoreBackend`.
//!
//! Verifies that `from_remote_path` can initialize a backend against a real
//! `gs://` output root and that a `write_file` / `read_file` round trip survives
//! an actual GCS round trip (credentials, bucket scoping, and prefix joining all
//! exercised end to end).
//!
//! The test is environment-gated, not `#[ignore]`-gated: it runs wherever the
//! GCS inputs are exported (a manual, opt-in run; CI does not set them) and
//! skips with a message everywhere else, so `cargo test --workspace` stays
//! green on machines without GCS inputs.

use empiroar_storage::{
    configure_storage_policy, ObjectStoreBackend, StorageBackend, StorageWorkers,
};
use std::time::{SystemTime, UNIX_EPOCH};

/// Output root for the probe: `GCS_OUTPUT_BUCKET` + `GCS_OUTPUT_RELATIVE_PATH`.
fn gcs_output_root() -> Option<String> {
    let bucket = std::env::var("GCS_OUTPUT_BUCKET")
        .ok()
        .filter(|v| !v.is_empty())?;
    let relative = std::env::var("GCS_OUTPUT_RELATIVE_PATH")
        .ok()
        .filter(|v| !v.is_empty())?;
    Some(format!(
        "{}/{}",
        bucket.trim_end_matches('/'),
        relative.trim_matches('/')
    ))
}

#[test]
fn write_then_read_roundtrip_against_gcs() {
    let Some(root) = gcs_output_root() else {
        eprintln!(
            "skipping: GCS_OUTPUT_BUCKET / GCS_OUTPUT_RELATIVE_PATH are not set; \
             this test only runs where CI exports a live GCS output root"
        );
        return;
    };

    configure_storage_policy(&StorageWorkers::from_call_site(2).expect("positive test policy"))
        .expect("the test root must accept a storage policy before remote I/O");

    let backend = ObjectStoreBackend::from_remote_path(&root)
        .expect("ObjectStoreBackend must initialize against a real GCS path");

    // The attempt-scoped relative path keeps runs apart; the nanos + pid make
    // probes within one run unique even under parallel re-runs.
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock must advance")
        .as_nanos();
    let probe_path = format!(
        "rust-objectstore-probe/run-{}/probe-{}.txt",
        unique,
        std::process::id()
    );

    let payload = format!("empiroar gcs integration probe {unique}\n").into_bytes();
    backend
        .write_file(&probe_path, payload.clone())
        .expect("write_file against GCS must succeed");

    assert!(
        backend
            .exists(&probe_path)
            .expect("exists probe must not error"),
        "probe object must exist after write_file"
    );

    let read_back = backend
        .read_file(&probe_path)
        .expect("read_file against GCS must succeed");
    assert_eq!(read_back, payload, "read-back must match the written bytes");

    backend
        .remove_file(&probe_path)
        .expect("cleanup of the probe object must succeed");
    assert!(
        !backend
            .exists(&probe_path)
            .expect("exists probe after removal must not error"),
        "probe object must be gone after remove_file"
    );
}
