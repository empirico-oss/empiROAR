/// Staging is transient; only the final file should have the record type's
/// tuned codec and statistics.
#[test]
fn staged_files_are_cheap_but_the_final_file_keeps_the_record_types_properties() {
    use parquet::basic::Compression;

    let temp_dir = TempDir::new().unwrap();
    let repo = local_repo(&temp_dir, "codec-split");
    let key = "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1";
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 1)])
        .unwrap();

    wait_for_staged_files(&repo, 1);
    let staged = walk_parquet_files(repo.staging_dir()).pop().unwrap();
    let staged_meta =
        ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(staged).unwrap()).unwrap();
    let staged_col = staged_meta.metadata().row_group(0).column(0);
    assert_eq!(staged_col.compression(), Compression::LZ4_RAW);
    assert!(staged_col.statistics().is_none());

    repo.finalize().unwrap();
    let final_path = temp_dir.path().join("final").join(key).join("data.parquet");
    let final_meta =
        ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(final_path).unwrap()).unwrap();
    let final_col = final_meta.metadata().row_group(0).column(0);
    assert_eq!(
        final_col.compression(),
        Compression::ZSTD(ZstdLevel::try_new(1).unwrap())
    );
    assert!(final_col.statistics().is_some());
}

fn repo_with_blocked_writer(
    temp_dir: &TempDir,
    active_write: &Arc<(Mutex<bool>, Condvar)>,
) -> Arc<StagingResultsRepository<BlockingRecord>> {
    let (started_tx, started_rx) = mpsc::channel();
    let repo = Arc::new(
        StagingResultsRepository::<BlockingRecord>::new(
            temp_dir.path().join("staging").to_str().unwrap(),
            "blocked-writer",
            temp_dir.path().join("final").to_str().unwrap(),
            Arc::new(LocalStorageBackend::new()),
            make_partition_config(),
            1,
        )
        .unwrap(),
    );
    repo.store_batch(&[BlockingRecord::blocked(0, active_write.clone(), started_tx)])
        .unwrap();
    started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    for position in 1..32 {
        repo.store_batch(&[BlockingRecord::new(position)]).unwrap();
    }
    repo
}

#[test]
fn ordinary_abort_discards_queued_writes_and_waits_only_for_the_active_write() {
    let temp_dir = TempDir::new().unwrap();
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let repo = repo_with_blocked_writer(&temp_dir, &gate);

    let abort_repo = repo.clone();
    let (done_tx, done_rx) = mpsc::sync_channel(1);
    let abort_handle = std::thread::spawn(move || {
        let _ = done_tx.send(abort_repo.abort().map_err(|error| error.to_string()));
    });
    await_condition("abort must stop accepting writes", || {
        repo.store_batch(&[BlockingRecord::new(100)]).is_err()
    });
    assert!(matches!(done_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
    *gate.0.lock().unwrap() = true;
    gate.1.notify_all();

    done_rx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
    abort_handle.join().unwrap();
    assert_eq!(repo.finalize_profile().staged_files_written, 1);
    assert!(!repo.staging_dir().exists());
    assert!(walk_parquet_files(&temp_dir.path().join("final")).is_empty());
}

#[test]
fn global_cancellation_during_finalize_discards_queued_writes_and_returns_cancelled() {
    if isolate_global_cancellation_test(
        "global_cancellation_during_finalize_discards_queued_writes_and_returns_cancelled",
    ) {
        return;
    }
    cancel::reset_cancel();
    let _reset = ResetGlobalCancellation;
    let temp_dir = TempDir::new().unwrap();
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let repo = repo_with_blocked_writer(&temp_dir, &gate);

    let finalize_repo = repo.clone();
    let finalize = std::thread::spawn(move || {
        let error = finalize_repo.finalize().expect_err("finalize must cancel");
        assert!(error.downcast_ref::<Cancelled>().is_some());
    });
    await_condition("finalize must close write admission", || {
        repo.store_batch(&[BlockingRecord::new(100)]).is_err()
    });
    cancel::request_cancel();
    *gate.0.lock().unwrap() = true;
    gate.1.notify_all();

    finalize.join().unwrap();
    assert_eq!(repo.finalize_profile().staged_files_written, 1);
    assert!(!repo.staging_dir().exists());
    assert!(walk_parquet_files(&temp_dir.path().join("final")).is_empty());
    assert!(repo.finalize().unwrap_err().downcast_ref::<Cancelled>().is_some());
}

fn memory_repo(
    temp_dir: &TempDir,
    run: &str,
    storage: Arc<dyn StorageBackend>,
    workers: usize,
) -> StagingResultsRepository<TestRecord> {
    StagingResultsRepository::new(
        temp_dir.path().join("staging").to_str().unwrap(),
        run,
        "memory://final",
        storage,
        make_partition_config(),
        workers,
    )
    .unwrap()
}

/// Interrupt a running finalize at a storage boundary, then join both
/// callers. `cancel` owns the request, while finalize owns the rollback.
fn cancel_blocked_finalize(
    repo: Arc<StagingResultsRepository<TestRecord>>,
    entered: mpsc::Receiver<()>,
    resume: Sender<()>,
) {
    let finalizer = repo.clone();
    let (finalize_tx, finalize_rx) = mpsc::channel();
    let finalize = std::thread::spawn(move || {
        let result = finalizer.finalize().map_err(|error| {
            assert!(error.downcast_ref::<Cancelled>().is_some(), "{error}");
            error.to_string()
        });
        finalize_tx.send(result).unwrap();
    });
    entered.recv_timeout(Duration::from_secs(2)).unwrap();

    let canceller = repo.clone();
    let (cancel_tx, cancel_rx) = mpsc::channel();
    let cancel = std::thread::spawn(move || cancel_tx.send(canceller.cancel()).unwrap());
    await_condition("cancel must reach the finalizer", || repo.cancelled.is_cancelled());
    assert!(matches!(cancel_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
    resume.send(()).unwrap();

    assert_eq!(
        finalize_rx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap_err(),
        CANCELLED_MESSAGE
    );
    cancel_rx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
    finalize.join().unwrap();
    cancel.join().unwrap();
}

#[test]
fn explicit_cancel_racing_finalize_joins_cleanup_and_rolls_back() {
    let temp_dir = TempDir::new().unwrap();
    let storage = Arc::new(BlockingUploadStorage::default());
    let (entered, resume) = storage.pause_next_upload();
    let repo = Arc::new(memory_repo(&temp_dir, "upload-cancel", storage.clone(), 1));
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 1)])
        .unwrap();

    cancel_blocked_finalize(repo.clone(), entered, resume);

    assert!(!storage.file_exists(MEMORY_FINAL_FILE).unwrap());
    assert_eq!(repo.get_compacted_file_count(), 0);
    assert!(walk_parquet_files(repo.staging_dir()).is_empty());
}

#[test]
fn ordinary_abort_discards_queued_compactions_after_the_active_upload() {
    let temp_dir = TempDir::new().unwrap();
    let storage = Arc::new(BlockingUploadStorage::default());
    let repo = Arc::new(memory_repo(&temp_dir, "abort-compactions", storage.clone(), 1));
    let earlier_key = "sample_set_id=eur/phenotype_id=earlier/chrom=chr2";
    let earlier_path = format!("memory://final/{earlier_key}/data.parquet");
    repo.store_batch(&[TestRecord::new("earlier", "eur", "chr2", 7)]).unwrap();
    repo.on_partition_complete(earlier_key).unwrap();
    repo.wait_for_compactions();
    assert_eq!(memory_partition_positions(&storage.inner, &earlier_path), vec![7]);

    let (entered, resume) = storage.pause_next_upload();
    for phenotype in ["active", "queued-1", "queued-2"] {
        repo.store_batch(&[TestRecord::new(phenotype, "eur", "chr1", 1)])
            .unwrap();
    }
    wait_for_staged_files(&repo, 4);
    repo.trigger_compaction_for_chromosome("chr1").unwrap();
    entered.recv_timeout(Duration::from_secs(2)).unwrap();

    let abort_repo = repo.clone();
    let (done_tx, done_rx) = mpsc::channel();
    let abort = std::thread::spawn(move || done_tx.send(abort_repo.abort().map_err(|error| error.to_string())).unwrap());
    await_condition("abort must request cancellation", || repo.cancelled.is_cancelled());
    assert!(matches!(done_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
    resume.send(()).unwrap();
    done_rx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
    abort.join().unwrap();

    assert_eq!(
        storage.write_invocations.load(Ordering::Relaxed),
        2,
        "only the earlier and in-flight uploads may execute"
    );
    assert!(storage.list_all_objects_with_prefix("memory://final").unwrap().is_empty());
    assert!(walk_parquet_files(repo.staging_dir()).is_empty());
    repo.abort().expect("abort is idempotent");
}

/// A partition published through `on_partition_complete` is committed once
/// its compaction succeeds, so a later cancel keeps it. A chromosome trigger
/// then compacts it again with no new rows, beside a sibling partition that
/// was only compacted, not published: the recompaction captures no new
/// before-image, so the cancel leaves the published partition as it was and
/// restores the sibling to the object the run found.
#[test]
fn cancel_keeps_a_published_partition_and_restores_an_unpublished_one() {
    let temp_dir = TempDir::new().unwrap();
    let storage = Arc::new(InMemoryStorageBackend::new());
    let repo =
        memory_repo(&temp_dir, "publish-then-cancel", storage.clone(), 2).with_partition_commits();
    let published_key = "sample_set_id=eur/phenotype_id=published/chrom=chr1";
    let published_path = format!("memory://final/{published_key}/data.parquet");
    let staged_path =
        "memory://final/sample_set_id=eur/phenotype_id=staged/chrom=chr1/data.parquet";
    let before_image = encoded_test_record(7);
    storage.write_file(staged_path, before_image.clone()).unwrap();

    repo.store_batch(&[TestRecord::new("published", "eur", "chr1", 1)])
        .unwrap();
    repo.on_partition_complete(published_key).unwrap();
    repo.wait_for_compactions();
    let published = storage.read_file(&published_path).unwrap();

    repo.store_batch(&[TestRecord::new("staged", "eur", "chr1", 8)])
        .unwrap();
    wait_for_staged_files(&repo, 2);
    repo.trigger_compaction_for_chromosome("chr1").unwrap();
    repo.wait_for_compactions();
    assert_eq!(memory_partition_positions(&storage, staged_path), vec![7, 8]);

    repo.cancel().unwrap();

    assert_eq!(storage.read_file(&published_path).unwrap(), published);
    assert_eq!(memory_partition_positions(&storage, &published_path), vec![1]);
    assert_eq!(storage.read_file(staged_path).unwrap(), before_image);
}

/// A compaction that started before the partition was published may have
/// listed only some of its staged files, so its success commits nothing.
/// The rerun that `on_partition_complete` queued is the one that commits;
/// a cancel during that rerun rolls the partition back to what the run
/// found rather than keeping the first compaction's partial file.
#[test]
fn a_compaction_started_before_publication_does_not_commit_it() {
    let temp_dir = TempDir::new().unwrap();
    let storage = Arc::new(BlockingUploadStorage::default());
    let repo = Arc::new(
        memory_repo(&temp_dir, "early-compaction", storage.clone(), 1).with_partition_commits(),
    );
    let key = "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1";

    let (first_entered, first_resume) = storage.pause_next_upload();
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 1)])
        .unwrap();
    wait_for_staged_files(&repo, 1);
    repo.trigger_compaction_for_chromosome("chr1").unwrap();
    first_entered.recv_timeout(Duration::from_secs(2)).unwrap();
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 2)])
        .unwrap();
    wait_for_staged_files(&repo, 2);
    repo.on_partition_complete(key).unwrap();

    let (rerun_entered, rerun_resume) = storage.pause_next_upload();
    first_resume.send(()).unwrap();
    rerun_entered.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(memory_partition_positions(&storage.inner, MEMORY_FINAL_FILE), vec![1, 2]);

    let cancel_repo = repo.clone();
    let cancel = std::thread::spawn(move || cancel_repo.cancel().map_err(|e| e.to_string()));
    await_condition("cancel must reach the rerun", || repo.cancelled.is_cancelled());
    rerun_resume.send(()).unwrap();
    cancel.join().unwrap().unwrap();

    assert!(!storage.file_exists(MEMORY_FINAL_FILE).unwrap());
}

/// Without `with_partition_commits`, the repository a meta-analysis uses,
/// `on_partition_complete` only compacts: the partition rolls back with the
/// run, and a later store into it is accepted and merged.
#[test]
fn without_partition_commits_a_completed_partition_rolls_back_with_the_run() {
    let temp_dir = TempDir::new().unwrap();
    let storage = Arc::new(InMemoryStorageBackend::new());
    let repo = memory_repo(&temp_dir, "no-commits", storage.clone(), 1);
    let key = "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1";
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 1)])
        .unwrap();
    repo.on_partition_complete(key).unwrap();
    repo.wait_for_compactions();
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 2)])
        .unwrap();
    repo.on_partition_complete(key).unwrap();
    repo.wait_for_compactions();
    assert_eq!(memory_partition_positions(&storage, MEMORY_FINAL_FILE), vec![1, 2]);

    repo.cancel().unwrap();

    assert!(!storage.file_exists(MEMORY_FINAL_FILE).unwrap());
}

/// Compaction publishes through `copy_file_from_local`, so the backend
/// never receives a `Vec` of the compacted file.
#[test]
fn compaction_publishes_in_chunks_smaller_than_the_compacted_file() {
    let temp_dir = TempDir::new().unwrap();
    let storage = Arc::new(InMemoryStorageBackend::new());
    storage.set_copy_chunk_bytes(64);
    let repo = memory_repo(&temp_dir, "bounded-publish", storage.clone(), 1);

    storage.write_file(MEMORY_FINAL_FILE, encoded_test_record(1)).unwrap();
    let rows: Vec<_> = (2..40)
        .map(|position| TestRecord::new("pheno1", "eur", "chr1", position))
        .collect();
    repo.store_batch(&rows).unwrap();
    repo.finalize().unwrap();

    let published = storage.read_file(MEMORY_FINAL_FILE).unwrap();
    assert!(published.len() > storage.max_copy_chunk_seen());
    assert!(storage.max_copy_chunk_seen() <= 64);
    assert_eq!(
        memory_partition_positions(&storage, MEMORY_FINAL_FILE),
        (1..40).collect::<Vec<_>>()
    );
}

const MEMORY_FINAL_FILE: &str = "memory://final/sample_set_id=eur/phenotype_id=pheno1/chrom=chr1/data.parquet";

#[test]
fn cancellation_while_downloading_the_before_image_never_starts_upload() {
    let temp_dir = TempDir::new().unwrap();
    let (pause, entered, resume) = StoragePause::pair();
    let storage = Arc::new(BlockingUploadStorage {
        before_image_pause: Mutex::new(Some(pause)),
        ..Default::default()
    });
    let original = encoded_test_record(7);
    storage.write_file(MEMORY_FINAL_FILE, original.clone()).unwrap();
    let repo = Arc::new(memory_repo(&temp_dir, "capture-cancel", storage.clone(), 1));
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 8)])
        .unwrap();

    cancel_blocked_finalize(repo, entered, resume);

    assert_eq!(storage.write_invocations.load(Ordering::Relaxed), 0);
    assert_eq!(storage.read_file(MEMORY_FINAL_FILE).unwrap(), original);
}

#[test]
fn cancellation_after_publication_commit_cannot_undo_success() {
    let temp_dir = TempDir::new().unwrap();
    let storage = Arc::new(InMemoryStorageBackend::new());
    let repo = memory_repo(&temp_dir, "commit-boundary", storage.clone(), 1);
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 1)])
        .unwrap();
    // The last storage call precedes commit. The successful finalize call,
    // not a completed upload, is the public boundary after which cancel loses.
    repo.finalize().unwrap();

    assert!(repo.cancel().unwrap_err().to_string().contains("committed"));
    repo.finalize().expect("a committed run stays committed");
    assert_eq!(memory_partition_positions(&storage, MEMORY_FINAL_FILE), vec![1]);
    assert!(!repo.staging_dir().exists());
}
