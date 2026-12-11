//! Compare-and-swap (`write_file_conditional`) tests for `LocalStorageBackend`.
//!
//! These exercise the real filesystem paths — `O_EXCL` create and the
//! flock-guarded read/compare/temp-rename update — including many concurrent
//! OS threads, which the in-memory unit tests cannot cover.

use empiroar_storage::{ConditionalWriteError, LocalStorageBackend, StorageBackend};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

fn path_in(dir: &tempfile::TempDir, name: &str) -> String {
    dir.path().join(name).to_string_lossy().to_string()
}

#[test]
fn create_only_write_then_conflict() {
    let dir = tempfile::tempdir().unwrap();
    let backend = LocalStorageBackend::new();
    let path = path_in(&dir, "meta.json");

    backend
        .write_file_conditional(&path, b"first".to_vec(), None)
        .expect("first create must succeed");
    let err = backend
        .write_file_conditional(&path, b"second".to_vec(), None)
        .expect_err("second create must conflict");
    assert!(matches!(err, ConditionalWriteError::AlreadyExists));
    assert_eq!(backend.read_file(&path).unwrap(), b"first");
}

#[test]
fn create_only_write_creates_parent_dirs() {
    let dir = tempfile::tempdir().unwrap();
    let backend = LocalStorageBackend::new();
    let path = path_in(&dir, "nested/deeper/meta.json");

    let version = backend
        .write_file_conditional(&path, b"payload".to_vec(), None)
        .expect("create must materialize parent directories");
    let (bytes, read_version) = backend.read_file_with_version(&path).unwrap().unwrap();
    assert_eq!(bytes, b"payload");
    assert_eq!(read_version, version);
}

#[test]
fn cas_round_trip_and_stale_rejection() {
    let dir = tempfile::tempdir().unwrap();
    let backend = LocalStorageBackend::new();
    let path = path_in(&dir, "meta.json");

    let v0 = backend
        .write_file_conditional(&path, b"v0".to_vec(), None)
        .unwrap();
    let v1 = backend
        .write_file_conditional(&path, b"v1".to_vec(), Some(&v0))
        .expect("CAS with current version must succeed");
    assert_eq!(backend.read_file(&path).unwrap(), b"v1");

    // v0 is stale.
    let err = backend
        .write_file_conditional(&path, b"v2".to_vec(), Some(&v0))
        .expect_err("stale CAS must fail");
    assert!(matches!(err, ConditionalWriteError::PreconditionFailed));
    assert_eq!(backend.read_file(&path).unwrap(), b"v1");

    // v1 still works.
    backend
        .write_file_conditional(&path, b"v2".to_vec(), Some(&v1))
        .expect("CAS with the latest version must succeed");
    assert_eq!(backend.read_file(&path).unwrap(), b"v2");
}

#[test]
fn read_with_version_none_for_absent() {
    let dir = tempfile::tempdir().unwrap();
    let backend = LocalStorageBackend::new();
    let path = path_in(&dir, "absent.json");
    assert!(backend.read_file_with_version(&path).unwrap().is_none());
}

#[test]
fn cas_keeps_sidecar_files_hidden() {
    // The lock/temp sidecars must be dot-prefixed so a user browsing the
    // dataset directory sees only the real object, not `.lock`/`.tmp` clutter.
    let dir = tempfile::tempdir().unwrap();
    let backend = LocalStorageBackend::new();
    let path = path_in(&dir, "meta.json");

    let v0 = backend
        .write_file_conditional(&path, b"v0".to_vec(), None)
        .unwrap();
    backend
        .write_file_conditional(&path, b"v1".to_vec(), Some(&v0))
        .unwrap();

    let visible: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| !name.starts_with('.'))
        .collect();
    assert_eq!(
        visible,
        vec!["meta.json".to_string()],
        "only the real object should be visible; got {visible:?}"
    );
    // No visible temp file lingers after a successful swap.
    assert!(!dir.path().join("meta.json.tmp").exists());
}

#[test]
fn cas_against_deleted_object_fails_precondition() {
    let dir = tempfile::tempdir().unwrap();
    let backend = LocalStorageBackend::new();
    let path = path_in(&dir, "meta.json");

    let v0 = backend
        .write_file_conditional(&path, b"v0".to_vec(), None)
        .unwrap();
    std::fs::remove_file(&path).unwrap();
    let err = backend
        .write_file_conditional(&path, b"v1".to_vec(), Some(&v0))
        .expect_err("CAS against a removed object must fail");
    assert!(matches!(err, ConditionalWriteError::PreconditionFailed));
}

#[test]
fn concurrent_creates_elect_exactly_one_winner() {
    let dir = tempfile::tempdir().unwrap();
    let backend = Arc::new(LocalStorageBackend::new());
    let path = path_in(&dir, "claim");
    let wins = Arc::new(AtomicUsize::new(0));
    let barrier = Arc::new(Barrier::new(16));

    let handles: Vec<_> = (0..16)
        .map(|i| {
            let backend = Arc::clone(&backend);
            let wins = Arc::clone(&wins);
            let barrier = Arc::clone(&barrier);
            let path = path.clone();
            std::thread::spawn(move || {
                barrier.wait();
                if backend
                    .write_file_conditional(&path, format!("w{i}").into_bytes(), None)
                    .is_ok()
                {
                    wins.fetch_add(1, Ordering::SeqCst);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(
        wins.load(Ordering::SeqCst),
        1,
        "exactly one create must win"
    );
}

#[test]
fn concurrent_cas_writers_all_converge_via_retry() {
    // The metadata-commit loop under real flock contention: each writer appends
    // its id via read -> merge-own -> CAS with bounded retry. Every writer must
    // land, and the final object must contain each contribution exactly once —
    // proving no lost update across the flock-guarded swap.
    let dir = tempfile::tempdir().unwrap();
    let backend = Arc::new(LocalStorageBackend::new());
    let path = path_in(&dir, "list");
    backend
        .write_file_conditional(&path, b"".to_vec(), None)
        .unwrap();

    let handles: Vec<_> = (0..12)
        .map(|i| {
            let backend = Arc::clone(&backend);
            let path = path.clone();
            std::thread::spawn(move || {
                let token = format!("[{i}]");
                for _ in 0..5000 {
                    let (bytes, version) = backend.read_file_with_version(&path).unwrap().unwrap();
                    let mut merged = bytes.clone();
                    merged.extend_from_slice(token.as_bytes());
                    match backend.write_file_conditional(&path, merged, Some(&version)) {
                        Ok(_) => return,
                        Err(ConditionalWriteError::PreconditionFailed) => continue,
                        Err(e) => panic!("unexpected CAS error: {e}"),
                    }
                }
                panic!("writer {i} exhausted retries");
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }

    let final_str = String::from_utf8(backend.read_file(&path).unwrap()).unwrap();
    for i in 0..12 {
        assert_eq!(
            final_str.matches(&format!("[{i}]")).count(),
            1,
            "writer {i} must appear exactly once in {final_str:?}"
        );
    }
}
