// ------------------------------------------------------------------
// Run-named leaves: CompactedFileName::RunPart through the fluent
// with_compacted_file_name configuration.
// ------------------------------------------------------------------

/// A repository configured to publish `<published_run_id>-part-001.parquet`
/// — the shape every run-named caller builds: one `new` (with a staging
/// id that stays separate from the published id) plus the fluent
/// leaf-name choice.
fn run_named_repo(
    temp_dir: &TempDir,
    staging_run_id: &str,
    published_run_id: &str,
    final_dir: &Path,
) -> StagingResultsRepository<TestRecord> {
    StagingResultsRepository::<TestRecord>::new(
        temp_dir.path().join("staging").to_str().unwrap(),
        staging_run_id,
        final_dir.to_str().unwrap(),
        Arc::new(LocalStorageBackend::new()),
        make_partition_config(),
        TEST_COMPACTION_WORKERS,
    )
    .unwrap()
    .with_compacted_file_name(CompactedFileName::first_run_part(published_run_id).unwrap())
}

/// Seed a pre-existing leaf (another run's part) directly under a
/// partition's final directory, returning the bytes written so a test
/// can assert the run left them untouched.
fn seed_leaf(final_dir: &Path, partition_key: &str, leaf_name: &str, position: u32) -> Vec<u8> {
    let bytes = encoded_test_record(position);
    let partition_dir = final_dir.join(partition_key);
    std::fs::create_dir_all(&partition_dir).unwrap();
    std::fs::write(partition_dir.join(leaf_name), &bytes).unwrap();
    bytes
}

/// The sorted leaf names a partition directory holds. The staging tree is
/// a different root, so these are exactly the published objects.
fn leaf_names(final_dir: &Path, partition_key: &str) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(final_dir.join(partition_key))
        .unwrap_or_else(|e| panic!("partition dir must list: {e}"))
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    names.sort_unstable();
    names
}

/// A repository built without the fluent configuration keeps publishing
/// `data.parquet`: the default every existing caller relies on.
#[test]
fn default_repository_still_publishes_data_parquet() {
    let temp_dir = TempDir::new().unwrap();
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();
    let key = "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1";

    let repo = StagingResultsRepository::<TestRecord>::new(
        temp_dir.path().join("staging").to_str().unwrap(),
        "test-run",
        final_dir.to_str().unwrap(),
        Arc::new(LocalStorageBackend::new()),
        make_partition_config(),
        TEST_COMPACTION_WORKERS,
    )
    .unwrap();
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 7)])
        .unwrap();
    repo.finalize().unwrap();

    assert_eq!(
        leaf_names(&final_dir, key),
        vec!["data.parquet".to_string()]
    );
}

/// A repository built with [`CompactedFileName::first_run_part`] publishes
/// under the run's own leaf and nothing else: the partition directory
/// holds exactly that leaf.
#[test]
fn named_repository_publishes_its_run_part_leaf() {
    let temp_dir = TempDir::new().unwrap();
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();
    let key = "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1";

    let repo = run_named_repo(&temp_dir, "staging-uuid", "run-a", &final_dir);
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 7)])
        .unwrap();
    repo.finalize().unwrap();

    assert_eq!(
        leaf_names(&final_dir, key),
        vec!["run-a-part-001.parquet".to_string()]
    );
    assert_eq!(
        read_leaf_positions(&final_dir, key, "run-a-part-001.parquet"),
        vec![7]
    );
}

/// Repeated compaction within one run (mid-run rolling compaction plus
/// finalize's orphan rescan) merges the run's own leaf with itself:
/// exactly one leaf exists after finalize, holding every staged row in
/// staged order, the earlier compaction's rows first.
#[test]
fn named_repository_recompacts_its_own_leaf_within_a_run() {
    let temp_dir = TempDir::new().unwrap();
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();
    let key = "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1";

    let repo = run_named_repo(&temp_dir, "staging-uuid", "run-a", &final_dir);
    repo.store_batch(&[
        TestRecord::new("pheno1", "eur", "chr1", 1),
        TestRecord::new("pheno1", "eur", "chr1", 2),
    ])
    .unwrap();
    wait_for_staged_files(&repo, 1);
    repo.trigger_compaction_for_chromosome("chr1").unwrap();
    repo.wait_for_compactions();
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 3)])
        .unwrap();
    wait_for_staged_files(&repo, 2);
    repo.finalize().unwrap();

    assert_eq!(
        leaf_names(&final_dir, key),
        vec!["run-a-part-001.parquet".to_string()]
    );
    assert_eq!(
        read_leaf_positions(&final_dir, key, "run-a-part-001.parquet"),
        vec![1, 2, 3]
    );
}

/// A same-named pre-existing leaf (a same-run-id retry) is merged: the
/// leaf's original rows come first, then this run's staged rows.
#[test]
fn named_repository_merges_a_preexisting_leaf_with_the_same_name() {
    let temp_dir = TempDir::new().unwrap();
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();
    let key = "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1";
    seed_leaf(&final_dir, key, "run-a-part-001.parquet", 5);

    let repo = run_named_repo(&temp_dir, "staging-uuid", "run-a", &final_dir);
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 6)])
        .unwrap();
    repo.finalize().unwrap();

    assert_eq!(
        leaf_names(&final_dir, key),
        vec!["run-a-part-001.parquet".to_string()]
    );
    assert_eq!(
        read_leaf_positions(&final_dir, key, "run-a-part-001.parquet"),
        vec![5, 6]
    );
}

/// Cancel rolls back only the run's own target leaf: a sibling leaf
/// another run published in the same partition keeps its bytes, and the
/// run's leaf is absent again.
#[test]
fn named_repository_cancellation_removes_only_its_leaf() {
    let temp_dir = TempDir::new().unwrap();
    let storage = Arc::new(InMemoryStorageBackend::new());
    let key = "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1";
    let sibling_path = format!("memory://final/{key}/run-b-part-001.parquet");
    let run_leaf_path = format!("memory://final/{key}/run-a-part-001.parquet");
    let sibling = encoded_test_record(3);
    storage.write_file(&sibling_path, sibling.clone()).unwrap();

    let repo = StagingResultsRepository::<TestRecord>::new(
        temp_dir.path().join("staging").to_str().unwrap(),
        "cancel-named",
        "memory://final",
        storage.clone(),
        make_partition_config(),
        1,
    )
    .unwrap()
    .with_compacted_file_name(CompactedFileName::first_run_part("run-a").unwrap());
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 4)])
        .unwrap();
    wait_for_staged_files(&repo, 1);
    repo.trigger_compaction_for_chromosome("chr1").unwrap();
    repo.wait_for_compactions();
    assert!(storage.file_exists(&run_leaf_path).unwrap());

    repo.cancel().unwrap();

    assert!(
        !storage.file_exists(&run_leaf_path).unwrap(),
        "cancel must remove the run's own leaf"
    );
    assert_eq!(
        storage.read_file(&sibling_path).unwrap(),
        sibling,
        "cancel must not touch leaves the run never wrote"
    );
}

/// Finalize with nothing stored publishes no leaf at all, named or not.
/// Characterization of the existing empty-partition path (`wrote_rows ==
/// false` publishes nothing).
#[test]
fn named_repository_with_no_rows_publishes_nothing() {
    let temp_dir = TempDir::new().unwrap();
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();

    let repo = run_named_repo(&temp_dir, "staging-uuid", "run-a", &final_dir);
    repo.finalize().unwrap();

    assert!(
        walk_parquet_files(&final_dir).is_empty(),
        "an empty run must publish nothing"
    );
}

/// Two different run IDs append into one partition: each run publishes
/// its own leaf, the earlier run's leaf bytes stay identical, and a
/// reader unioning the leaves sees both runs' rows.
#[test]
fn two_runs_append_into_one_partition_leaving_the_earlier_leaf_untouched() {
    let temp_dir = TempDir::new().unwrap();
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();
    let key = "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1";

    let first = run_named_repo(&temp_dir, "staging-uuid-1", "run-a", &final_dir);
    first
        .store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 1)])
        .unwrap();
    first.finalize().unwrap();
    let first_leaf = final_dir.join(key).join("run-a-part-001.parquet");
    let first_bytes = std::fs::read(&first_leaf).unwrap();

    let second = run_named_repo(&temp_dir, "staging-uuid-2", "run-b", &final_dir);
    second
        .store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 2)])
        .unwrap();
    second.finalize().unwrap();

    assert_eq!(
        leaf_names(&final_dir, key),
        vec![
            "run-a-part-001.parquet".to_string(),
            "run-b-part-001.parquet".to_string(),
        ]
    );
    assert_eq!(
        std::fs::read(&first_leaf).unwrap(),
        first_bytes,
        "the earlier run's leaf must stay byte-identical"
    );
    let mut unioned = read_leaf_positions(&final_dir, key, "run-a-part-001.parquet");
    unioned.extend(read_leaf_positions(
        &final_dir,
        key,
        "run-b-part-001.parquet",
    ));
    unioned.sort_unstable();
    assert_eq!(unioned, vec![1, 2]);
}

/// A permitted same-ID append (same session run id, fresh staging UUID)
/// merge-compacts only its own target leaf: the sibling leaf another run
/// published keeps its bytes, and the target leaf holds both
/// invocations' rows.
#[test]
fn same_id_compaction_preserves_sibling_leaves() {
    let temp_dir = TempDir::new().unwrap();
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();
    let key = "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1";

    let first = run_named_repo(&temp_dir, "staging-uuid-1", "run-a", &final_dir);
    first
        .store_batch(&[
            TestRecord::new("pheno1", "eur", "chr1", 1),
            TestRecord::new("pheno1", "eur", "chr1", 2),
        ])
        .unwrap();
    first.finalize().unwrap();

    let sibling_bytes = seed_leaf(&final_dir, key, "run-b-part-001.parquet", 99);

    let second = run_named_repo(&temp_dir, "staging-uuid-2", "run-a", &final_dir);
    second
        .store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 3)])
        .unwrap();
    second.finalize().unwrap();

    assert_eq!(
        leaf_names(&final_dir, key),
        vec![
            "run-a-part-001.parquet".to_string(),
            "run-b-part-001.parquet".to_string(),
        ]
    );
    assert_eq!(
        read_leaf_positions(&final_dir, key, "run-a-part-001.parquet"),
        vec![1, 2, 3],
        "the same-ID retry must merge into its own leaf"
    );
    assert_eq!(
        std::fs::read(final_dir.join(key).join("run-b-part-001.parquet")).unwrap(),
        sibling_bytes,
        "the sibling leaf must stay byte-identical"
    );
}
