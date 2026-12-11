#[test]
fn cancellation_restores_every_path_published_earlier_in_the_run() {
    let temp_dir = TempDir::new().unwrap();
    let storage = Arc::new(BlockingUploadStorage::default());
    let replaced_key = "sample_set_id=eur/phenotype_id=replaced/chrom=chr1";
    let created_key = "sample_set_id=eur/phenotype_id=created/chrom=chr1";
    let inflight_key = "sample_set_id=eur/phenotype_id=inflight/chrom=chr2";
    let replaced_path = format!("memory://final/{replaced_key}/data.parquet");
    let original = encoded_test_record(7);
    storage
        .inner
        .write_file(&replaced_path, original.clone())
        .unwrap();
    let repo = Arc::new(
        StagingResultsRepository::<TestRecord>::new(
            temp_dir.path().join("staging").to_str().unwrap(),
            "run-journal",
            "memory://final",
            storage.clone(),
            make_partition_config(),
            2,
        )
        .unwrap(),
    );
    repo.store_batch(&[TestRecord::new("replaced", "eur", "chr1", 8)])
        .unwrap();
    repo.store_batch(&[TestRecord::new("created", "eur", "chr1", 9)])
        .unwrap();
    wait_for_staged_files(&repo, 2);
    repo.trigger_compaction_for_chromosome("chr1").unwrap();
    repo.wait_for_compactions();
    assert_ne!(storage.read_file(&replaced_path).unwrap(), original);
    assert!(storage
        .file_exists(&format!("memory://final/{created_key}/data.parquet"))
        .unwrap());

    let (upload_started_rx, release_upload) = storage.pause_next_upload();
    repo.store_batch(&[TestRecord::new("inflight", "eur", "chr2", 10)])
        .unwrap();
    wait_for_staged_files(&repo, 3);
    repo.trigger_compaction_for_chromosome("chr2").unwrap();
    upload_started_rx
        .recv_timeout(Duration::from_secs(2))
        .unwrap();
    let cancel_repo = repo.clone();
    let (done_tx, done_rx) = mpsc::sync_channel(1);
    let cancel_handle = std::thread::spawn(move || {
        let _ = done_tx.send(cancel_repo.cancel().map_err(|error| error.to_string()));
    });
    await_condition("cancel must interrupt the upload", || repo.cancelled.is_cancelled());
    release_upload.send(()).unwrap();
    done_rx
        .recv_timeout(Duration::from_secs(2))
        .unwrap()
        .unwrap();
    cancel_handle.join().unwrap();

    assert_eq!(storage.read_file(&replaced_path).unwrap(), original);
    assert!(!storage
        .file_exists(&format!("memory://final/{created_key}/data.parquet"))
        .unwrap());
    assert!(!storage
        .file_exists(&format!("memory://final/{inflight_key}/data.parquet"))
        .unwrap());
}

#[test]
fn finalize_cancellation_with_compaction_failure_rolls_back_other_publications() {
    if isolate_global_cancellation_test(
        "finalize_cancellation_with_compaction_failure_rolls_back_other_publications",
    ) {
        return;
    }
    cancel::reset_cancel();
    let _reset = ResetGlobalCancellation;
    let temp_dir = TempDir::new().unwrap();
    let storage = Arc::new(BlockingUploadStorage::default());
    let replaced_path =
        "memory://final/sample_set_id=eur/phenotype_id=replaced/chrom=chr1/data.parquet";
    let created_path =
        "memory://final/sample_set_id=eur/phenotype_id=created/chrom=chr1/data.parquet";
    let inflight_path =
        "memory://final/sample_set_id=eur/phenotype_id=inflight/chrom=chr2/data.parquet";
    let original = encoded_test_record(7);
    storage
        .inner
        .write_file(replaced_path, original.clone())
        .unwrap();
    let repo = Arc::new(
        StagingResultsRepository::<TestRecord>::new(
            temp_dir.path().join("staging").to_str().unwrap(),
            "finalize-hard-rollback",
            "memory://final",
            storage.clone(),
            make_partition_config(),
            1,
        )
        .unwrap(),
    );
    repo.store_batch(&[TestRecord::new("replaced", "eur", "chr1", 8)])
        .unwrap();
    repo.store_batch(&[TestRecord::new("created", "eur", "chr1", 9)])
        .unwrap();
    wait_for_staged_files(&repo, 2);
    repo.trigger_compaction_for_chromosome("chr1").unwrap();
    repo.wait_for_compactions();
    assert!(storage.file_exists(created_path).unwrap());
    assert_ne!(storage.read_file(replaced_path).unwrap(), original);

    *storage.fail_remove_path.lock().unwrap() = Some(inflight_path.to_string());
    let (upload_started_rx, release_upload) = storage.pause_next_upload();
    repo.store_batch(&[TestRecord::new("inflight", "eur", "chr2", 10)])
        .unwrap();
    let finalize_repo = repo.clone();
    let finalize = std::thread::spawn(move || finalize_repo.finalize().map_err(|e| e.to_string()));
    upload_started_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("in-flight publication must start");
    cancel::request_cancel();
    release_upload.send(()).unwrap();

    let error = finalize.join().unwrap().unwrap_err();
    assert!(error.contains("rollback failure"));
    assert!(!cancel::is_cancelled_message(&error));
    assert_eq!(storage.read_file(replaced_path).unwrap(), original);
    assert!(!storage.file_exists(created_path).unwrap());
    assert!(storage.file_exists(inflight_path).unwrap());
    assert!(repo.staging_dir().exists());
    assert_eq!(repo.finalize().unwrap_err().to_string(), error);
}

#[test]
fn repeated_compaction_restores_the_original_pre_run_before_image() {
    let temp_dir = TempDir::new().unwrap();
    let storage = Arc::new(InMemoryStorageBackend::new());
    let key = "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1";
    let final_path = format!("memory://final/{key}/data.parquet");
    let original = encoded_test_record(1);
    storage.write_file(&final_path, original.clone()).unwrap();
    let repo = StagingResultsRepository::<TestRecord>::new(
        temp_dir.path().join("staging").to_str().unwrap(),
        "repeat-journal",
        "memory://final",
        storage.clone(),
        make_partition_config(),
        1,
    )
    .unwrap();

    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 2)])
        .unwrap();
    wait_for_staged_files(&repo, 1);
    repo.trigger_compaction_for_chromosome("chr1").unwrap();
    repo.wait_for_compactions();
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 3)])
        .unwrap();
    wait_for_staged_files(&repo, 2);
    repo.trigger_compaction_for_chromosome("chr1").unwrap();
    repo.wait_for_compactions();

    repo.cancel().unwrap();
    assert_eq!(storage.read_file(&final_path).unwrap(), original);
}

fn ambiguous_storage(fail_remove_path: Option<&str>) -> Arc<BlockingUploadStorage> {
    Arc::new(BlockingUploadStorage {
        fail_upload_after_write: AtomicBool::new(true),
        fail_remove_path: Mutex::new(fail_remove_path.map(str::to_owned)),
        ..Default::default()
    })
}

#[test]
fn failed_compaction_does_not_corrupt_other_partitions_and_can_be_retried() {
    let temp_dir = TempDir::new().unwrap();
    let storage = ambiguous_storage(None);
    let repo = memory_repo(&temp_dir, "retry-compaction", storage.clone(), 2);
    let failed = "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1";
    let good = "sample_set_id=eur/phenotype_id=good/chrom=chr1";
    let good_path = format!("memory://final/{good}/data.parquet");
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 1)])
        .unwrap();
    repo.on_partition_complete(failed).unwrap();
    repo.wait_for_compactions();
    assert_eq!(storage.write_invocations.load(Ordering::Relaxed), 1);
    assert!(!storage.file_exists(MEMORY_FINAL_FILE).unwrap());
    assert_eq!(walk_parquet_files(&repo.staging_dir().join(failed)).len(), 1);
    assert_eq!(repo.get_compacted_file_count(), 0);

    repo.store_batch(&[TestRecord::new("good", "eur", "chr1", 2)])
        .unwrap();
    repo.on_partition_complete(good).unwrap();
    repo.wait_for_compactions();
    assert_eq!(memory_partition_positions(&storage.inner, &good_path), vec![2]);
    assert!(!storage.file_exists(MEMORY_FINAL_FILE).unwrap());

    repo.on_partition_complete(failed).unwrap();
    repo.wait_for_compactions();
    repo.finalize().expect("a successful retry clears the earlier failure");
    assert_eq!(memory_partition_positions(&storage.inner, MEMORY_FINAL_FILE), vec![1]);
    assert_eq!(memory_partition_positions(&storage.inner, &good_path), vec![2]);
}

#[test]
fn backend_without_exact_removal_cannot_construct_a_staging_repository() {
    let temp_dir = TempDir::new().unwrap();
    let storage = Arc::new(BlockingUploadStorage {
        disable_exact_removal: true,
        ..Default::default()
    });
    let staging = temp_dir.path().join("staging");

    let result = StagingResultsRepository::<TestRecord>::new(
        staging.to_str().unwrap(),
        "unsupported-removal",
        "memory://final",
        storage,
        make_partition_config(),
        1,
    );

    let error = match result {
        Ok(_) => panic!("unsupported backend must be rejected"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("exact file removal"));
    assert!(
        !staging.exists(),
        "construction must fail before staging starts"
    );
}

#[test]
fn ambiguous_create_failure_removes_published_object_and_preserves_staging() {
    let temp_dir = TempDir::new().unwrap();
    let storage = ambiguous_storage(None);
    let repo = StagingResultsRepository::<TestRecord>::new(
        temp_dir.path().join("staging").to_str().unwrap(),
        "ambiguous-create",
        "memory://final",
        storage.clone(),
        make_partition_config(),
        1,
    )
    .unwrap();
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 1)])
        .unwrap();

    let error = repo
        .finalize()
        .expect_err("ambiguous upload must fail finalize");
    let final_path = "memory://final/sample_set_id=eur/phenotype_id=pheno1/chrom=chr1/data.parquet";
    assert!(error.to_string().contains("ambiguous upload failure"));
    assert!(!storage.file_exists(final_path).unwrap());
    assert!(repo.staging_dir().exists());
    let repeated = repo
        .finalize()
        .expect_err("failed finalization must remain a terminal error");
    assert!(repeated.to_string().contains("ambiguous upload failure"));
}

#[test]
fn ambiguous_replace_failure_restores_previous_bytes_and_preserves_staging() {
    let temp_dir = TempDir::new().unwrap();
    let storage = ambiguous_storage(None);
    let final_path = "memory://final/sample_set_id=eur/phenotype_id=pheno1/chrom=chr1/data.parquet";
    let previous = encoded_test_record(7);
    storage
        .inner
        .write_file(final_path, previous.clone())
        .unwrap();
    let repo = StagingResultsRepository::<TestRecord>::new(
        temp_dir.path().join("staging").to_str().unwrap(),
        "ambiguous-replace",
        "memory://final",
        storage.clone(),
        make_partition_config(),
        1,
    )
    .unwrap();
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 8)])
        .unwrap();

    repo.finalize()
        .expect_err("ambiguous replacement must fail");
    assert_eq!(storage.read_file(final_path).unwrap(), previous);
    assert!(repo.staging_dir().exists());
}

#[test]
fn ambiguous_upload_and_rollback_failure_returns_hard_error_and_preserves_staging() {
    let temp_dir = TempDir::new().unwrap();
    let storage = ambiguous_storage(Some(MEMORY_FINAL_FILE));
    let repo = StagingResultsRepository::<TestRecord>::new(
        temp_dir.path().join("staging").to_str().unwrap(),
        "ambiguous-rollback-failure",
        "memory://final",
        storage,
        make_partition_config(),
        1,
    )
    .unwrap();
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 1)])
        .unwrap();

    let error = repo.finalize().unwrap_err().to_string();
    assert!(error.contains("ambiguous upload failure"));
    assert!(error.contains("rollback failure"));
    assert!(!cancel::is_cancelled_message(&error));
    assert!(repo.staging_dir().exists());
    let repeated = repo
        .finalize()
        .expect_err("rollback failure must never become finalized success");
    assert!(repeated.to_string().contains("rollback failure"));
}

#[test]
fn rollback_failure_after_cancellation_is_hard_error_and_preserves_staging() {
    let temp_dir = TempDir::new().unwrap();
    let storage = Arc::new(BlockingUploadStorage {
        fail_remove_path: Mutex::new(Some(MEMORY_FINAL_FILE.to_owned())),
        ..Default::default()
    });
    let (upload_started_rx, release_upload) = storage.pause_next_upload();
    let repo = Arc::new(
        StagingResultsRepository::<TestRecord>::new(
            temp_dir.path().join("staging").to_str().unwrap(),
            "rollback-failure",
            "memory://final",
            storage,
            make_partition_config(),
            1,
        )
        .unwrap(),
    );
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 1)])
        .unwrap();
    wait_for_staged_files(&repo, 1);
    repo.trigger_compaction_for_chromosome("chr1").unwrap();
    upload_started_rx
        .recv_timeout(Duration::from_secs(2))
        .unwrap();

    let cancel_repo = repo.clone();
    let (done_tx, done_rx) = mpsc::sync_channel(1);
    let handle = std::thread::spawn(move || {
        let _ = done_tx.send(cancel_repo.cancel().map_err(|error| error.to_string()));
    });
    await_condition("cancel must interrupt the upload", || repo.cancelled.is_cancelled());
    release_upload.send(()).unwrap();

    let error = done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("rollback failure must not deadlock")
        .unwrap_err();
    handle.join().unwrap();
    assert!(error.contains("rollback failure"));
    assert!(!cancel::is_cancelled_message(&error));
    assert!(repo.staging_dir().exists());
}

#[test]
fn cancellation_joins_operational_threads_before_slow_queued_payloads_are_reclaimed() {
    let temp_dir = TempDir::new().unwrap();
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let drop_gate = Arc::new((Mutex::new(false), Condvar::new()));
    let (dropped, drops) = mpsc::channel();
    let (started_tx, started_rx) = mpsc::channel();
    let repo = Arc::new(
        StagingResultsRepository::<SlowDropRecord>::new(
            temp_dir.path().join("staging").to_str().unwrap(),
            "slow-drop",
            temp_dir.path().join("final").to_str().unwrap(),
            Arc::new(LocalStorageBackend::new()),
            make_partition_config(),
            1,
        )
        .unwrap(),
    );
    repo.store_batch(&[SlowDropRecord::blocked(
        dropped.clone(),
        gate.clone(),
        started_tx,
    )])
    .unwrap();
    started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    for position in 1..26 {
        repo.store_batch(&[SlowDropRecord::queued(
            position,
            dropped.clone(),
            drop_gate.clone(),
        )])
        .unwrap();
    }

    let cancel_repo = repo.clone();
    let (done_tx, done_rx) = mpsc::sync_channel(1);
    let handle = std::thread::spawn(move || {
        let _ = done_tx.send(cancel_repo.cancel().map_err(|error| error.to_string()));
    });
    await_condition("cancel must reach the writer", || repo.cancelled.is_cancelled());
    *gate.0.lock().unwrap() = true;
    gate.1.notify_all();
    done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("cancel must not wait for queued payload destructors")
        .unwrap();
    handle.join().unwrap();
    drops.try_recv().expect("the active payload must have been dropped");
    assert!(
        matches!(drops.try_recv(), Err(mpsc::TryRecvError::Empty)),
        "only the active payload may be dropped before cancellation returns"
    );
    assert_eq!(repo.finalize_profile().staged_files_written, 1);
    assert!(repo.finalize().unwrap_err().downcast_ref::<Cancelled>().is_some());
    assert!(!repo.staging_dir().exists());
    assert!(walk_parquet_files(&temp_dir.path().join("final")).is_empty());
    *drop_gate.0.lock().unwrap() = true;
    drop_gate.1.notify_all();
    for _ in 1..26 {
        drops.recv_timeout(Duration::from_secs(2)).expect("queued payload must be reclaimed");
    }
    assert!(matches!(drops.try_recv(), Err(mpsc::TryRecvError::Empty)));
}

/// Abort is terminal and must not be reported later as successful commit.
#[test]
fn finalize_after_abort_remains_an_error() {
    let temp_dir = TempDir::new().unwrap();
    let staging_dir = temp_dir.path().join("staging");
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();

    let repo = StagingResultsRepository::<TestRecord>::new(
        staging_dir.to_str().unwrap(),
        "test-run",
        final_dir.to_str().unwrap(),
        Arc::new(LocalStorageBackend::new()),
        make_partition_config(),
        TEST_COMPACTION_WORKERS,
    )
    .unwrap();
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 1)])
        .unwrap();

    repo.abort().expect("abort removes staging");
    let error = repo
        .finalize()
        .expect_err("an aborted repository was not committed");
    assert!(error.to_string().contains("aborted"));
    assert!(
        walk_parquet_files(&final_dir).is_empty(),
        "an aborted run must stay absent from the final output"
    );
}

#[test]
fn recompaction_casts_divergent_existing_file_to_canonical_schema() {
    let temp_dir = TempDir::new().unwrap();
    let staging_dir = temp_dir.path().join("staging");
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();

    let key = "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1";
    seed_divergent_final_file(&final_dir, key, &[10, 20, 30]);

    let storage = Arc::new(LocalStorageBackend::new());
    let repo = StagingResultsRepository::<TestRecord>::new(
        staging_dir.to_str().unwrap(),
        "test-run",
        final_dir.to_str().unwrap(),
        storage,
        make_partition_config(),
        TEST_COMPACTION_WORKERS,
    )
    .unwrap();

    repo.store_batch(&[
        TestRecord::new("pheno1", "eur", "chr1", 40),
        TestRecord::new("pheno1", "eur", "chr1", 50),
    ])
    .unwrap();
    repo.finalize().unwrap();

    // read_partition_positions downcasts to UInt32Array and panics if the
    // merged column is not canonical, so it validates the cast directly.
    let mut positions = read_partition_positions(&final_dir, key);
    positions.sort_unstable();
    assert_eq!(positions, vec![10, 20, 30, 40, 50]);
}

/// An existing final file that is missing a canonical column cannot be
/// cast to the canonical schema. Compaction must surface this as an error
/// and finalize must preserve staging (data-loss guard) rather than
/// silently dropping rows.
#[test]
fn recompaction_errors_when_existing_file_missing_canonical_column() {
    let temp_dir = TempDir::new().unwrap();
    let staging_dir = temp_dir.path().join("staging");
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();

    let key = "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1";
    seed_final_file_missing_column(&final_dir, key);

    let storage = Arc::new(LocalStorageBackend::new());
    let repo = StagingResultsRepository::<TestRecord>::new(
        staging_dir.to_str().unwrap(),
        "test-run",
        final_dir.to_str().unwrap(),
        storage,
        make_partition_config(),
        TEST_COMPACTION_WORKERS,
    )
    .unwrap();

    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 40)])
        .unwrap();

    let err = repo
        .finalize()
        .expect_err("compaction of a schema-incompatible existing file must fail");
    assert!(
        err.to_string().contains("Compaction failed"),
        "finalize should report compaction failure: {}",
        err
    );
    assert!(
        repo.staging_dir().exists(),
        "staging must be preserved on compaction failure"
    );
}

/// `commit` shrinks the journal. A capture after a partial commit must not
/// reuse a live entry's directory, or `rollback_all` restores one path from
/// another path's before-image.
#[test]
fn journal_entries_stay_distinct_after_a_commit() {
    let temp_dir = TempDir::new().unwrap();
    let journal = PublicationJournal::new(temp_dir.path());
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let file = |name: &str| temp_dir.path().join(name);
    let path = |name: &str| file(name).to_str().unwrap().to_string();
    for name in ["a", "b", "c"] {
        std::fs::write(file(&format!("before-{name}")), format!("{name}0")).unwrap();
        std::fs::write(file(name), format!("{name}1")).unwrap();
    }

    journal
        .capture(&path("a"), Some(&file("before-a")))
        .unwrap();
    journal
        .capture(&path("b"), Some(&file("before-b")))
        .unwrap();
    journal.commit(&path("a")).unwrap();
    journal
        .capture(&path("c"), Some(&file("before-c")))
        .unwrap();
    journal.rollback_all(&storage).unwrap();

    let contents: Vec<_> = ["a", "b", "c"]
        .map(|name| std::fs::read_to_string(file(name)).unwrap())
        .into();
    assert_eq!(contents, ["a1", "b0", "c0"]);
}

/// Commit reports whether it committed, and leaves no `entry-<N>` behind
/// for the committed path: on disk an `entry-<N>` always means uncommitted.
#[test]
fn commit_reports_whether_it_committed_and_retires_the_entry_directory() {
    let temp_dir = TempDir::new().unwrap();
    let journal = PublicationJournal::new(temp_dir.path());
    let published = temp_dir.path().join("published").to_str().unwrap().to_string();
    let pending = temp_dir.path().join("pending").to_str().unwrap().to_string();
    journal.capture(&published, None).unwrap();
    journal.capture(&pending, None).unwrap();

    assert!(journal.commit(&published).unwrap());
    assert!(!journal.commit(&published).unwrap(), "already committed");
    assert!(!journal.commit("never-published").unwrap());

    let mut names: Vec<String> = std::fs::read_dir(&journal.root)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, ["entry-00000001"]);
    assert_eq!(
        std::fs::read_to_string(journal.root.join("entry-00000001/path")).unwrap(),
        pending
    );
}

/// A commit whose rename to `committed-<N>` fails returns the error and
/// leaves the entry uncommitted, so rollback still restores the path.
#[cfg(unix)]
#[test]
fn a_commit_that_cannot_rename_its_entry_leaves_it_to_rollback() {
    use std::os::unix::fs::PermissionsExt;

    let temp_dir = TempDir::new().unwrap();
    let journal = PublicationJournal::new(&temp_dir.path().join("staging"));
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let before = temp_dir.path().join("before");
    let published = temp_dir.path().join("published");
    std::fs::write(&before, "original").unwrap();
    std::fs::write(&published, "published").unwrap();
    let path = published.to_str().unwrap().to_string();
    journal.capture(&path, Some(&before)).unwrap();

    let read_only = std::fs::Permissions::from_mode(0o555);
    std::fs::set_permissions(&journal.root, read_only).unwrap();
    let committed = journal.commit(&path);
    std::fs::set_permissions(&journal.root, std::fs::Permissions::from_mode(0o755)).unwrap();

    assert!(committed.is_err(), "the rename into a read-only root fails");
    journal.rollback_all(&storage).unwrap();
    assert_eq!(std::fs::read_to_string(&published).unwrap(), "original");
    assert!(journal.commit(&path).unwrap(), "the entry is still uncommitted");
}
