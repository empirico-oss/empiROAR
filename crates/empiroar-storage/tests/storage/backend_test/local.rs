// ==================== LocalStorageBackend Tests ====================

#[test]
fn test_local_storage_exists_false_for_nonexistent() {
    let storage = LocalStorageBackend::new();
    assert!(!storage
        .exists("/nonexistent/path/that/does/not/exist")
        .unwrap());
}

#[test]
fn test_local_storage_create_and_exists() {
    let temp_dir = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();
    let test_dir = temp_dir.path().join("test_subdir");
    let test_path = test_dir.to_string_lossy().to_string();

    assert!(!storage.exists(&test_path).unwrap());
    storage.create_dir_all(&test_path).unwrap();
    assert!(storage.exists(&test_path).unwrap());
}

#[test]
fn test_local_storage_write_and_read() {
    let temp_dir = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();
    let file_path = temp_dir.path().join("test_file.txt");
    let file_path_str = file_path.to_string_lossy().to_string();

    let data = b"Hello, World!".to_vec();
    storage.write_file(&file_path_str, data.clone()).unwrap();

    assert!(storage.exists(&file_path_str).unwrap());
    // Verify content
    let content = std::fs::read(&file_path).unwrap();
    assert_eq!(content, data);
}

#[test]
fn test_local_storage_copy_file_to_local() {
    let temp_dir = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();

    let source = temp_dir.path().join("source.txt");
    let destination = temp_dir.path().join("nested").join("copied.txt");
    std::fs::write(&source, b"local-copy-content").unwrap();

    storage
        .copy_file_to_local(&source.to_string_lossy(), &destination)
        .unwrap();

    let copied = std::fs::read(&destination).unwrap();
    assert_eq!(copied, b"local-copy-content");
}

#[test]
fn test_local_storage_list_directory() {
    let temp_dir = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();
    let root = temp_dir.path().to_string_lossy().to_string();

    // Create some files and directories
    std::fs::create_dir(temp_dir.path().join("subdir1")).unwrap();
    std::fs::create_dir(temp_dir.path().join("subdir2")).unwrap();
    std::fs::write(temp_dir.path().join("file1.txt"), "content").unwrap();

    let entries = storage.list_directory(&root).unwrap();
    assert!(entries.contains(&"subdir1".to_string()));
    assert!(entries.contains(&"subdir2".to_string()));
    assert!(entries.contains(&"file1.txt".to_string()));
}

#[test]
fn test_local_storage_list_directory_missing_directory_is_empty() {
    let temp_dir = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();
    let missing = temp_dir.path().join("never-created");

    let entries = storage.list_directory(&missing.to_string_lossy()).unwrap();
    assert!(
        entries.is_empty(),
        "a genuinely missing directory is the one absence that lists as empty"
    );
}

#[test]
fn test_local_storage_list_directory_empty_directory_is_empty() {
    let temp_dir = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();

    let entries = storage
        .list_directory(&temp_dir.path().to_string_lossy())
        .unwrap();
    assert!(entries.is_empty());
}

#[test]
fn test_local_storage_list_directory_propagates_metadata_failure() {
    let storage = LocalStorageBackend::new();

    // NUL forces a stat failure regardless of platform or privileges.
    let err = storage
        .list_directory("occupied\0list-denied-by-nul")
        .expect_err("a metadata failure must not read as an empty listing");

    let message = err.to_string();
    assert!(
        message.contains("occupied\0list-denied-by-nul"),
        "the backend must name the listed path, got: {message}"
    );
    assert!(
        err.source().is_some(),
        "the I/O failure must remain reachable as the error source"
    );
}

#[test]
fn test_local_storage_list_directory_regular_file_open_failure_names_path() {
    let temp_dir = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();
    let file = temp_dir.path().join("not-a-directory.parquet");
    std::fs::write(&file, "content").unwrap();

    // A regular file makes read_dir fail without relying on permissions.
    let err = storage
        .list_directory(&file.to_string_lossy())
        .expect_err("listing a regular file must error, not return an empty listing");

    let expected = file.to_string_lossy().to_string();
    let message = err.to_string();
    assert!(
        message.contains(&expected),
        "the backend must name the listed path, got: {message}"
    );
}

#[test]
fn test_local_storage_is_directory() {
    let temp_dir = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();

    let dir_path = temp_dir.path().join("subdir");
    std::fs::create_dir(&dir_path).unwrap();
    let file_path = temp_dir.path().join("file.txt");
    std::fs::write(&file_path, "content").unwrap();

    assert!(storage.is_directory(&dir_path.to_string_lossy()).unwrap());
    assert!(!storage.is_directory(&file_path.to_string_lossy()).unwrap());
}

#[test]
fn test_local_storage_has_parquet_files() {
    let temp_dir = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();
    let root = temp_dir.path().to_string_lossy().to_string();

    // Initially no parquet files
    assert!(!storage.has_parquet_files(&root).unwrap());

    // Add a non-parquet file
    std::fs::write(temp_dir.path().join("file.txt"), "content").unwrap();
    assert!(!storage.has_parquet_files(&root).unwrap());

    // Add a parquet file
    std::fs::write(temp_dir.path().join("data.parquet"), "content").unwrap();
    assert!(storage.has_parquet_files(&root).unwrap());
}

#[test]
fn test_local_storage_has_parquet_files_missing_directory_is_unoccupied() {
    let temp_dir = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();
    let missing = temp_dir.path().join("never-created");

    assert!(!storage
        .has_parquet_files(&missing.to_string_lossy())
        .unwrap());
}

#[test]
fn test_local_storage_has_parquet_files_scans_immediate_children_only() {
    let temp_dir = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();
    let root = temp_dir.path().to_string_lossy().to_string();

    std::fs::create_dir(temp_dir.path().join("nested")).unwrap();
    std::fs::write(
        temp_dir.path().join("nested").join("data.parquet"),
        "content",
    )
    .unwrap();
    std::fs::write(temp_dir.path().join("data.PARQUET"), "content").unwrap();
    std::fs::write(temp_dir.path().join("data.parquet.bak"), "content").unwrap();
    assert!(!storage.has_parquet_files(&root).unwrap());

    let file_path = temp_dir.path().join("plain.txt");
    std::fs::write(&file_path, "content").unwrap();
    assert!(!storage
        .has_parquet_files(&file_path.to_string_lossy())
        .unwrap());

    // Occupancy matches names, not entry types.
    std::fs::create_dir(temp_dir.path().join("occupies.parquet")).unwrap();
    assert!(storage.has_parquet_files(&root).unwrap());
}

#[test]
fn test_local_storage_has_parquet_files_propagates_metadata_failure() {
    let storage = LocalStorageBackend::new();

    // NUL forces a stat failure regardless of platform or privileges.
    let err = storage
        .has_parquet_files("occupied\0probe-denied-by-nul")
        .expect_err("a metadata failure must not read as unoccupied");

    let message = err.to_string();
    assert!(
        message.contains("occupied\0probe-denied-by-nul"),
        "the backend must name the probed path, got: {message}"
    );
    assert!(
        err.source().is_some(),
        "the I/O failure must remain reachable as the error source"
    );
}

#[cfg(unix)]
#[test]
fn test_local_storage_has_parquet_files_symlink_loop_propagates_metadata_failure() {
    use std::os::unix::fs::symlink;

    let temp_dir = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();

    // A symlink loop fails stat even under root.
    let a = temp_dir.path().join("a");
    let b = temp_dir.path().join("b");
    symlink(&b, &a).unwrap();
    symlink(&a, &b).unwrap();

    let err = storage
        .has_parquet_files(&a.to_string_lossy())
        .expect_err("a symlink-loop stat failure must not read as unoccupied");

    let expected = a.to_string_lossy().to_string();
    let message = err.to_string();
    assert!(
        message.contains(&expected),
        "the backend must name the probed path, got: {message}"
    );
    assert!(
        err.source().is_some(),
        "the I/O failure must remain reachable as the error source"
    );
}

#[cfg(unix)]
#[test]
fn test_local_storage_has_parquet_files_unreadable_directory_propagates_open_failure() {
    use std::os::unix::fs::PermissionsExt;

    let temp_dir = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();

    // Probe permissions first: root can still read mode-000 directories.
    let blocked = temp_dir.path().join("blocked");
    std::fs::create_dir(&blocked).unwrap();
    std::fs::write(blocked.join("part-0.parquet"), "content").unwrap();
    std::fs::set_permissions(&blocked, std::fs::Permissions::from_mode(0o000)).unwrap();

    let readable_as_root = std::fs::read_dir(&blocked).is_ok();
    let result = storage.has_parquet_files(&blocked.to_string_lossy());

    // Restore before any assertion so the tempdir can always be cleaned up.
    std::fs::set_permissions(&blocked, std::fs::Permissions::from_mode(0o755)).unwrap();

    if readable_as_root {
        eprintln!("skipped: running with privileges that bypass directory permissions");
        return;
    }

    let err = result.expect_err("an unreadable occupied directory must not read as unoccupied");
    let expected = blocked.to_string_lossy().to_string();
    let message = err.to_string();
    assert!(
        message.contains(&expected),
        "the backend must name the probed directory, got: {message}"
    );
}

#[test]
fn test_local_storage_remove_dir_all() {
    let temp_dir = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();

    let subdir = temp_dir.path().join("to_remove");
    std::fs::create_dir(&subdir).unwrap();
    std::fs::write(subdir.join("file.txt"), "content").unwrap();

    let subdir_str = subdir.to_string_lossy().to_string();
    assert!(storage.exists(&subdir_str).unwrap());

    storage.remove_dir_all(&subdir_str).unwrap();
    assert!(!storage.exists(&subdir_str).unwrap());
}

#[test]
fn test_local_storage_join_path() {
    let storage = LocalStorageBackend::new();

    assert_eq!(
        storage.join_path("/base/path", "subdir"),
        "/base/path/subdir"
    );
    assert_eq!(
        storage.join_path("/base/path/", "subdir"),
        "/base/path/subdir"
    );
    assert_eq!(storage.join_path("base/path", "subdir"), "base/path/subdir");
}
