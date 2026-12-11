// --- Conditional write (CAS) coverage for ObjectStoreBackend ---
//
// These run against a real object_store::memory::InMemory store, so they
// exercise the actual put_opts / PutMode::Create / PutMode::Update path and the
// AlreadyExists / Precondition -> ConditionalWriteError mapping — not a
// hand-rolled stand-in.

#[test]
fn object_store_conditional_create_succeeds_once_then_conflicts() {
    let storage = create_mock_storage();
    storage
        .write_file_conditional("meta.json", b"first".to_vec(), None)
        .expect("first create must succeed");
    let err = storage
        .write_file_conditional("meta.json", b"second".to_vec(), None)
        .expect_err("second create must conflict");
    assert!(matches!(err, ConditionalWriteError::AlreadyExists));
    assert_eq!(storage.read_file("meta.json").unwrap(), b"first");
}

#[test]
fn object_store_conditional_cas_round_trip_and_stale_rejection() {
    let storage = create_mock_storage();
    let v0 = storage
        .write_file_conditional("meta.json", b"v0".to_vec(), None)
        .unwrap();
    let v1 = storage
        .write_file_conditional("meta.json", b"v1".to_vec(), Some(&v0))
        .expect("CAS with current version must succeed");
    assert_eq!(storage.read_file("meta.json").unwrap(), b"v1");

    // v0 is stale; the object_store must reject with Precondition.
    let err = storage
        .write_file_conditional("meta.json", b"v2".to_vec(), Some(&v0))
        .expect_err("stale CAS must fail");
    assert!(matches!(err, ConditionalWriteError::PreconditionFailed));
    assert_eq!(storage.read_file("meta.json").unwrap(), b"v1");

    // v1 still works.
    storage
        .write_file_conditional("meta.json", b"v2".to_vec(), Some(&v1))
        .expect("CAS with the latest version must succeed");
    assert_eq!(storage.read_file("meta.json").unwrap(), b"v2");
}

#[test]
fn object_store_read_with_version_none_for_absent() {
    let storage = create_mock_storage();
    assert!(storage
        .read_file_with_version("absent.json")
        .unwrap()
        .is_none());
}

#[test]
fn object_store_read_with_version_matches_written_version() {
    let storage = create_mock_storage();
    let written = storage
        .write_file_conditional("meta.json", b"payload".to_vec(), None)
        .unwrap();
    let (bytes, read_version) = storage
        .read_file_with_version("meta.json")
        .unwrap()
        .unwrap();
    assert_eq!(bytes, b"payload");
    // The version read back must be usable for a CAS: writing against it wins.
    assert_eq!(read_version, written);
    storage
        .write_file_conditional("meta.json", b"next".to_vec(), Some(&read_version))
        .expect("CAS against the just-read version must succeed");
}

#[test]
fn object_store_read_merge_cas_commit_loop_converges() {
    // The metadata-commit pattern, over the real object_store CAS:
    // read -> append own token -> CAS, retrying on Precondition. A single
    // backend instance is shared, mirroring one process; this guards that the
    // etag round-trips correctly across repeated updates.
    let storage = create_mock_storage();
    storage
        .write_file_conditional("list", b"".to_vec(), None)
        .unwrap();

    for i in 0..25 {
        let token = format!("[{i}]");
        loop {
            let (bytes, version) = storage.read_file_with_version("list").unwrap().unwrap();
            let mut merged = bytes.clone();
            merged.extend_from_slice(token.as_bytes());
            match storage.write_file_conditional("list", merged, Some(&version)) {
                Ok(_) => break,
                Err(ConditionalWriteError::PreconditionFailed) => continue,
                Err(e) => panic!("unexpected CAS error: {e}"),
            }
        }
    }

    let final_str = String::from_utf8(storage.read_file("list").unwrap()).unwrap();
    for i in 0..25 {
        assert_eq!(
            final_str.matches(&format!("[{i}]")).count(),
            1,
            "token {i} must appear exactly once"
        );
    }
}
