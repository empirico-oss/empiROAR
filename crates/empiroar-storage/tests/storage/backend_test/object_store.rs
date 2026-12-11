// ==================== ObjectStoreBackend Tests ====================

#[test]
fn test_object_store_write_and_exists() {
    let storage = create_mock_storage();

    // Initially doesn't exist
    assert!(!storage.exists("test/file.txt").unwrap());

    // Write and check
    storage
        .write_file("test/file.txt", b"Hello".to_vec())
        .unwrap();
    assert!(storage.exists("test/file.txt").unwrap());
}

#[test]
fn test_object_store_copy_file_to_local_streams_to_disk() {
    let storage = create_mock_storage();
    let temp_dir = TempDir::new().unwrap();

    // Use content large enough to require multiple streamed chunks.
    let source_content = vec![0xAB; 2 * 1024 * 1024];
    storage
        .write_file("cloud/path/large_file.bin", source_content.clone())
        .unwrap();

    let destination = temp_dir.path().join("staging").join("large_file.bin");
    storage
        .copy_file_to_local("cloud/path/large_file.bin", &destination)
        .unwrap();

    let copied = std::fs::read(&destination).unwrap();
    assert_eq!(copied.len(), source_content.len());
    assert_eq!(copied, source_content);
}

#[test]
fn test_object_store_copy_file_to_local_large_object_completes_and_finalizes() {
    let storage = create_mock_storage();
    let temp_dir = TempDir::new().unwrap();

    // Exceeds default resumable threshold (64 MiB) to exercise range-based path.
    let source_content = vec![0xCD; 70 * 1024 * 1024];
    storage
        .write_file("cloud/path/large_resumable.bin", source_content.clone())
        .unwrap();

    let destination = temp_dir.path().join("staging").join("large_resumable.bin");
    storage
        .copy_file_to_local("cloud/path/large_resumable.bin", &destination)
        .unwrap();

    let copied = std::fs::read(&destination).unwrap();
    assert_eq!(copied.len(), source_content.len());
    assert_eq!(copied, source_content);

    let partial_path = destination.with_extension("partial");
    assert!(!partial_path.exists());
}

#[test]
fn test_object_store_copy_file_to_local_resumes_from_interrupted_range() {
    ensure_storage_runtime();
    let inner = Arc::new(InMemory::new());
    let flaky_store = Arc::new(FailSecondRangeOnceStore::new(Arc::clone(&inner)));
    let storage: Arc<dyn StorageBackend> =
        Arc::new(ObjectStoreBackend::over_store(flaky_store.clone(), "gs://bucket").unwrap());
    let temp_dir = TempDir::new().unwrap();

    // Use a payload larger than the resumable threshold (64 MiB).
    let source_content = vec![0xEF; 70 * 1024 * 1024];
    storage
        .write_file(
            "cloud/path/interrupted_resumable.bin",
            source_content.clone(),
        )
        .unwrap();

    let destination = temp_dir
        .path()
        .join("staging")
        .join("interrupted_resumable.bin");
    storage
        .copy_file_to_local("cloud/path/interrupted_resumable.bin", &destination)
        .unwrap();

    let copied = std::fs::read(&destination).unwrap();
    assert_eq!(copied, source_content);

    let ranges = flaky_store.observed_ranges();
    let first_start = 0_u64;
    let second_start = 8_u64 * 1024 * 1024;
    let first_chunk_requests = ranges.iter().filter(|r| r.start == first_start).count();
    let second_chunk_requests = ranges.iter().filter(|r| r.start == second_start).count();

    // "True resume" means we do not restart from byte 0 after a later chunk failure.
    assert_eq!(
        first_chunk_requests, 1,
        "expected first chunk to be requested exactly once, got ranges: {:?}",
        ranges
    );
    // Failure on second chunk should cause a retry of that same range.
    assert!(
        second_chunk_requests >= 2,
        "expected second chunk range to be retried at least once, got ranges: {:?}",
        ranges
    );
}

#[test]
fn test_object_store_directory_exists_with_contents() {
    let storage = create_mock_storage();

    // Create a file inside a "directory"
    storage
        .write_file("mydir/file.txt", b"content".to_vec())
        .unwrap();

    // Directory should "exist" because it has contents
    assert!(storage.exists("mydir").unwrap());
}

#[test]
fn test_object_store_list_directory() {
    let storage = create_mock_storage();

    // Create some files in different "directories"
    storage
        .write_file("root/file1.txt", b"content1".to_vec())
        .unwrap();
    storage
        .write_file("root/file2.txt", b"content2".to_vec())
        .unwrap();
    storage
        .write_file("root/subdir/file3.txt", b"content3".to_vec())
        .unwrap();
    storage
        .write_file("root/logs/keep.log", b"keep".to_vec())
        .unwrap();
    storage
        .write_file("root/logs-old/old.log", b"old".to_vec())
        .unwrap();

    let entries = storage.list_directory("root").unwrap();
    // Should contain file1.txt, file2.txt, and subdir (as a "directory")
    assert!(entries.contains(&"file1.txt".to_string()));
    assert!(entries.contains(&"file2.txt".to_string()));
    assert!(entries.contains(&"subdir".to_string()));
    // One path segment. `logs-old` must not collapse into `logs`, or overwrite
    // misses the run-log child and deletes the root.
    assert!(entries.contains(&"logs".to_string()));
    assert!(entries.contains(&"logs-old".to_string()));
    assert!(!entries.iter().any(|name| name.contains('/')));
}

/// A prefix listing that fails must not look like an empty prefix.
///
/// `is_directory` and the not-found branch of `exists` must not map
/// `list.next() == Err` to `Ok(false)`; a convert would then copy the prefix
/// key as one object.
#[derive(Debug)]
struct ListNotFoundStore {
    inner: Arc<InMemory>,
}

impl Display for ListNotFoundStore {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "ListNotFoundStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for ListNotFoundStore {
    async fn put_opts(
        &self,
        location: &ObjectPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> ObjectStoreResult<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjectPath,
        opts: PutMultipartOptions,
    ) -> ObjectStoreResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &ObjectPath,
        _options: GetOptions,
    ) -> ObjectStoreResult<GetResult> {
        // `head` defaults to this method. NotFound is what sends `exists`
        // into the prefix-list branch under test.
        Err(object_store::Error::NotFound {
            path: location.to_string(),
            source: Box::new(std::io::Error::other("no object at prefix key")),
        })
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, ObjectStoreResult<ObjectPath>>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        _prefix: Option<&ObjectPath>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
        futures::stream::once(async {
            Err(object_store::Error::NotFound {
                path: "prefix".to_string(),
                source: Box::new(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "simulated prefix list failure",
                )),
            })
        })
        .boxed()
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> ObjectStoreResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &ObjectPath,
        to: &ObjectPath,
        options: CopyOptions,
    ) -> ObjectStoreResult<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

#[test]
fn object_store_prefix_list_error_is_not_an_empty_directory() {
    ensure_storage_runtime();
    let storage = Arc::new(
        ObjectStoreBackend::over_store(
            Arc::new(ListNotFoundStore {
                inner: Arc::new(InMemory::new()),
            }),
            "gs://bucket",
        )
        .unwrap(),
    );

    let directory = storage
        .is_directory("prune")
        .expect_err("a prefix list error must not become Ok(false)");
    assert!(
        directory
            .to_string()
            .contains("simulated prefix list failure"),
        "{directory}"
    );

    let exists = storage
        .exists("prune")
        .expect_err("a not-found object's prefix list error must not become Ok(false)");
    assert!(
        exists.to_string().contains("simulated prefix list failure"),
        "{exists}"
    );
}

#[test]
fn test_object_store_is_directory() {
    let storage = create_mock_storage();

    // Create a file inside a "directory"
    storage
        .write_file("mydir/file.txt", b"content".to_vec())
        .unwrap();

    // mydir is a "directory" (has children)
    assert!(storage.is_directory("mydir").unwrap());

    // file.txt is not a directory
    assert!(!storage.is_directory("mydir/file.txt").unwrap());
}

#[test]
fn test_object_store_has_parquet_files() {
    let storage = create_mock_storage();

    // Initially no parquet files (only a txt file)
    storage
        .write_file("mydir/file.txt", b"content".to_vec())
        .unwrap();
    let has_parquet = storage.has_parquet_files("mydir").unwrap();
    assert!(
        !has_parquet,
        "Directory with only .txt files should not have parquet files"
    );

    // Add a parquet file
    storage
        .write_file("mydir/data.parquet", b"parquet data".to_vec())
        .unwrap();
    assert!(
        storage.exists("mydir/data.parquet").unwrap(),
        "Parquet file should exist after writing"
    );

    // Check has_parquet_files
    let has_parquet = storage.has_parquet_files("mydir").unwrap();
    assert!(
        has_parquet,
        "Directory with .parquet file should have parquet files"
    );
}

#[test]
fn test_object_store_has_parquet_files_only_immediate_children() {
    let storage = create_mock_storage();

    // Create parquet file in subdirectory
    storage
        .write_file("mydir/subdir/data.parquet", b"parquet data".to_vec())
        .unwrap();
    assert!(
        storage.exists("mydir/subdir/data.parquet").unwrap(),
        "File should exist"
    );

    // mydir should not have immediate parquet files (only in subdir)
    let has_parquet_mydir = storage.has_parquet_files("mydir").unwrap();
    assert!(
        !has_parquet_mydir,
        "mydir should not have immediate parquet files"
    );

    // subdir should have parquet files
    let has_parquet_subdir = storage.has_parquet_files("mydir/subdir").unwrap();
    assert!(has_parquet_subdir, "mydir/subdir should have parquet files");
}

#[test]
fn test_object_store_remove_dir_all() {
    let storage = create_mock_storage();

    // Create several files in a "directory"
    storage
        .write_file("to_remove/file1.txt", b"content1".to_vec())
        .unwrap();
    storage
        .write_file("to_remove/file2.txt", b"content2".to_vec())
        .unwrap();
    storage
        .write_file("to_remove/subdir/file3.txt", b"content3".to_vec())
        .unwrap();

    assert!(storage.exists("to_remove").unwrap());

    storage.remove_dir_all("to_remove").unwrap();

    assert!(!storage.exists("to_remove/file1.txt").unwrap());
    assert!(!storage.exists("to_remove/file2.txt").unwrap());
    assert!(!storage.exists("to_remove/subdir/file3.txt").unwrap());
}

#[test]
fn test_object_store_join_path() {
    let storage = create_mock_storage();

    assert_eq!(storage.join_path("base/path", "subdir"), "base/path/subdir");
    assert_eq!(
        storage.join_path("base/path/", "subdir"),
        "base/path/subdir"
    );
    assert_eq!(
        storage.join_path("base/path", "/subdir"),
        "base/path/subdir"
    );
    assert_eq!(storage.join_path("", "subdir"), "subdir");
    assert_eq!(storage.join_path("base", ""), "base");
}

#[test]
fn test_object_store_create_dir_is_noop() {
    let storage = create_mock_storage();

    // create_dir_all should succeed but not actually create anything
    // (directories are implicit in object stores)
    storage.create_dir_all("some/nested/path").unwrap();

    // The path doesn't "exist" as a directory until it has contents
    assert!(!storage.exists("some/nested/path").unwrap());
}

#[test]
fn test_object_store_with_prefix() {
    let storage = create_mock_storage_with_prefix("myprefix");

    // Write a file (should be prefixed)
    storage.write_file("file.txt", b"content".to_vec()).unwrap();

    // Should exist with the logical path
    assert!(storage.exists("file.txt").unwrap());
}

// ==================== Factory Function Tests ====================

#[test]
fn test_create_storage_backend_local() {
    let temp_dir = TempDir::new().unwrap();
    let path = temp_dir.path().to_string_lossy().to_string();

    // Local path: the budget-free factory never consults storage policy,
    // so a local-only round of backend creation needs no setup.
    let storage = create_storage_backend(&path).unwrap();

    // Should be able to perform local operations
    storage.create_dir_all(&format!("{}/subdir", path)).unwrap();
    assert!(storage.exists(&format!("{}/subdir", path)).unwrap());
}

// ==================== list_all_objects_with_prefix Tests ====================

#[test]
fn test_local_list_all_objects_with_prefix_returns_all_nested_files() {
    let temp_dir = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();
    let root = temp_dir.path().to_string_lossy().to_string();

    // Create nested directory structure mimicking partition layout
    let paths = [
        "sample_set_id=EUR/chrom=1/phenotype_id=pheno1/data.parquet",
        "sample_set_id=EUR/chrom=1/phenotype_id=pheno2/data.parquet",
        "sample_set_id=EUR/chrom=2/phenotype_id=pheno1/data.parquet",
        "sample_set_id=AFR/chrom=1/phenotype_id=pheno1/data.parquet",
    ];

    for path in &paths {
        let full_path = format!("{}/{}", root, path);
        let parent = std::path::Path::new(&full_path).parent().unwrap();
        std::fs::create_dir_all(parent).unwrap();
        std::fs::write(&full_path, b"test").unwrap();
    }

    // Single call should return all files
    let results = storage.list_all_objects_with_prefix(&root).unwrap();

    assert_eq!(results.len(), 4, "Should find all 4 parquet files");
    for path in &paths {
        assert!(
            results.iter().any(|r| r.ends_with(path) || r == *path),
            "Should contain path: {}",
            path
        );
    }
}

#[test]
fn test_local_list_all_objects_with_prefix_filters_by_prefix() {
    let temp_dir = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();
    let root = temp_dir.path().to_string_lossy().to_string();

    // Create files in different prefixes
    let eur_path = format!("{}/sample_set_id=EUR/data.parquet", root);
    let afr_path = format!("{}/sample_set_id=AFR/data.parquet", root);

    std::fs::create_dir_all(std::path::Path::new(&eur_path).parent().unwrap()).unwrap();
    std::fs::create_dir_all(std::path::Path::new(&afr_path).parent().unwrap()).unwrap();
    std::fs::write(&eur_path, b"test").unwrap();
    std::fs::write(&afr_path, b"test").unwrap();

    // List only EUR prefix
    let eur_prefix = format!("{}/sample_set_id=EUR", root);
    let results = storage.list_all_objects_with_prefix(&eur_prefix).unwrap();

    assert_eq!(results.len(), 1, "Should only find EUR file");
    assert!(
        results[0].ends_with("data.parquet"),
        "Should be the parquet file"
    );
}

#[test]
fn test_object_store_list_all_objects_with_prefix_returns_all_nested_files() {
    let storage = create_mock_storage();

    // Create nested partition structure
    storage
        .write_file(
            "sample_set_id=EUR/chrom=1/phenotype_id=pheno1/data.parquet",
            b"test".to_vec(),
        )
        .unwrap();
    storage
        .write_file(
            "sample_set_id=EUR/chrom=1/phenotype_id=pheno2/data.parquet",
            b"test".to_vec(),
        )
        .unwrap();
    storage
        .write_file(
            "sample_set_id=EUR/chrom=2/phenotype_id=pheno1/data.parquet",
            b"test".to_vec(),
        )
        .unwrap();
    storage
        .write_file(
            "sample_set_id=AFR/chrom=1/phenotype_id=pheno1/data.parquet",
            b"test".to_vec(),
        )
        .unwrap();

    // Single call should return all files (this is the key optimization!)
    let results = storage.list_all_objects_with_prefix("").unwrap();

    assert_eq!(
        results.len(),
        4,
        "Should find all 4 parquet files in single call"
    );
}

#[test]
fn test_object_store_list_all_objects_with_prefix_filters_by_prefix() {
    let storage = create_mock_storage();

    // Create files in different sample_set prefixes
    storage
        .write_file("sample_set_id=EUR/data.parquet", b"test".to_vec())
        .unwrap();
    storage
        .write_file("sample_set_id=AFR/data.parquet", b"test".to_vec())
        .unwrap();
    storage
        .write_file("other/data.txt", b"test".to_vec())
        .unwrap();

    // List only EUR prefix - enables filtered partition scanning
    let results = storage
        .list_all_objects_with_prefix("sample_set_id=EUR")
        .unwrap();

    assert_eq!(
        results.len(),
        1,
        "Should only find EUR file, not AFR or other"
    );
    assert!(
        results[0].ends_with("data.parquet") || results[0] == "data.parquet",
        "Should be the parquet file, got: {}",
        results[0]
    );
}

#[test]
fn test_object_store_list_all_objects_empty_prefix_returns_all() {
    let storage = create_mock_storage();

    storage.write_file("a/file1.txt", b"test".to_vec()).unwrap();
    storage.write_file("b/file2.txt", b"test".to_vec()).unwrap();
    storage
        .write_file("c/d/file3.txt", b"test".to_vec())
        .unwrap();

    // Empty prefix should return everything
    let results = storage.list_all_objects_with_prefix("").unwrap();

    assert_eq!(results.len(), 3, "Should find all 3 files");
}

#[test]
fn test_object_store_list_all_objects_nonexistent_prefix_returns_empty() {
    let storage = create_mock_storage();

    storage
        .write_file("existing/file.txt", b"test".to_vec())
        .unwrap();

    // Non-existent prefix should return empty
    let results = storage.list_all_objects_with_prefix("nonexistent").unwrap();

    assert!(
        results.is_empty(),
        "Should return empty for non-existent prefix"
    );
}
