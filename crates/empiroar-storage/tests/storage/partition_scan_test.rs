//! Tests for partition scanning utilities.

use empiroar_storage::{
    scan_existing_partitions, scan_existing_partitions_prefix_based,
    scan_existing_partitions_with_storage, LocalStorageBackend, StorageBackend,
};
use std::fs;
use std::path::Path;

#[test]
fn test_scan_existing_partitions_empty_dir() {
    let temp_dir = tempfile::tempdir().unwrap();
    let partition_columns = vec![
        "sample_set_id".to_string(),
        "chrom".to_string(),
        "phenotype_id".to_string(),
    ];

    let result = scan_existing_partitions(temp_dir.path(), &partition_columns).unwrap();
    assert!(result.is_empty());
}

#[test]
fn test_scan_existing_partitions_nonexistent_dir() {
    let partition_columns = vec!["sample_set_id".to_string(), "chrom".to_string()];

    let result =
        scan_existing_partitions(Path::new("/nonexistent/path"), &partition_columns).unwrap();
    assert!(result.is_empty());
}

#[test]
fn test_scan_existing_partitions_with_data() {
    let temp_dir = tempfile::tempdir().unwrap();
    let partition_columns = vec![
        "sample_set_id".to_string(),
        "chrom".to_string(),
        "phenotype_id".to_string(),
    ];

    // Create partition directory structure with parquet files
    let partition_path = temp_dir
        .path()
        .join("sample_set_id=EUR")
        .join("chrom=1")
        .join("phenotype_id=pheno1");
    fs::create_dir_all(&partition_path).unwrap();
    fs::write(partition_path.join("data.parquet"), b"dummy").unwrap();

    let result = scan_existing_partitions(temp_dir.path(), &partition_columns).unwrap();
    assert_eq!(result.len(), 1);
    assert!(result.contains("sample_set_id=EUR/chrom=1/phenotype_id=pheno1"));
}

#[test]
fn test_scan_existing_partitions_partial_coverage() {
    let temp_dir = tempfile::tempdir().unwrap();
    let partition_columns = vec![
        "sample_set_id".to_string(),
        "chrom".to_string(),
        "phenotype_id".to_string(),
    ];

    // Create multiple partition directories
    let partitions = vec![
        ("EUR", "1", "pheno1"),
        ("EUR", "2", "pheno1"),
        ("AFR", "1", "pheno1"),
    ];

    for (sample_set, chrom, pheno) in &partitions {
        let path = temp_dir
            .path()
            .join(format!("sample_set_id={}", sample_set))
            .join(format!("chrom={}", chrom))
            .join(format!("phenotype_id={}", pheno));
        fs::create_dir_all(&path).unwrap();
        fs::write(path.join("data.parquet"), b"dummy").unwrap();
    }

    // Create a partition directory without parquet file (should not be counted)
    let empty_partition = temp_dir
        .path()
        .join("sample_set_id=EUR")
        .join("chrom=3")
        .join("phenotype_id=pheno1");
    fs::create_dir_all(&empty_partition).unwrap();

    let result = scan_existing_partitions(temp_dir.path(), &partition_columns).unwrap();
    assert_eq!(result.len(), 3);
    assert!(result.contains("sample_set_id=EUR/chrom=1/phenotype_id=pheno1"));
    assert!(result.contains("sample_set_id=EUR/chrom=2/phenotype_id=pheno1"));
    assert!(result.contains("sample_set_id=AFR/chrom=1/phenotype_id=pheno1"));
    // Empty partition should not be included
    assert!(!result.contains("sample_set_id=EUR/chrom=3/phenotype_id=pheno1"));
}

#[test]
fn test_scan_existing_partitions_different_column_order() {
    let temp_dir = tempfile::tempdir().unwrap();
    // Different column order: phenotype_id first
    let partition_columns = vec!["phenotype_id".to_string(), "sample_set_id".to_string()];

    // Create partition with different column order
    let partition_path = temp_dir
        .path()
        .join("phenotype_id=pheno1")
        .join("sample_set_id=EUR");
    fs::create_dir_all(&partition_path).unwrap();
    fs::write(partition_path.join("results.parquet"), b"dummy").unwrap();

    let result = scan_existing_partitions(temp_dir.path(), &partition_columns).unwrap();
    assert_eq!(result.len(), 1);
    assert!(result.contains("phenotype_id=pheno1/sample_set_id=EUR"));
}

#[test]
fn test_scan_with_storage_backend() {
    let temp_dir = tempfile::tempdir().unwrap();
    let storage = LocalStorageBackend::new();
    let partition_columns = vec![
        "sample_set_id".to_string(),
        "chrom".to_string(),
        "phenotype_id".to_string(),
    ];

    // Create WGR-style partition structure
    let partition_path = temp_dir
        .path()
        .join("sample_set_id=eur")
        .join("chrom=chr1")
        .join("phenotype_id=pheno1");
    fs::create_dir_all(&partition_path).unwrap();
    fs::write(partition_path.join("offsets.parquet"), b"dummy").unwrap();

    let root = temp_dir.path().to_string_lossy().to_string();
    let result =
        scan_existing_partitions_with_storage(&root, &partition_columns, &storage).unwrap();

    assert_eq!(result.len(), 1);
    assert!(result.contains("sample_set_id=eur/chrom=chr1/phenotype_id=pheno1"));
}

/// A backend whose object listing always fails, delegating everything else to a
/// real local backend.
///
/// The swallow this pins was found in CI as a transient GCS `401`, but the
/// degradation lived in `partition_scan`, *above* the [`StorageBackend`] trait —
/// so it applied identically to local, S3, GCS and every other implementation.
/// This double is deliberately backend-shaped rather than GCS-shaped to say so.
struct FailingListBackend {
    inner: LocalStorageBackend,
}

impl FailingListBackend {
    fn new() -> Self {
        Self {
            inner: LocalStorageBackend::new(),
        }
    }
}

type StorageResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

impl StorageBackend for FailingListBackend {
    fn list_all_objects_with_prefix(&self, _prefix: &str) -> StorageResult<Vec<String>> {
        Err("simulated durable listing failure (e.g. 401 after retries)".into())
    }

    fn exists(&self, path: &str) -> StorageResult<bool> {
        self.inner.exists(path)
    }
    fn list_directory(&self, path: &str) -> StorageResult<Vec<String>> {
        self.inner.list_directory(path)
    }
    fn is_directory(&self, path: &str) -> StorageResult<bool> {
        self.inner.is_directory(path)
    }
    fn create_dir_all(&self, path: &str) -> StorageResult<()> {
        self.inner.create_dir_all(path)
    }
    fn remove_dir_all(&self, path: &str) -> StorageResult<()> {
        self.inner.remove_dir_all(path)
    }
    fn remove_file(&self, path: &str) -> StorageResult<()> {
        self.inner.remove_file(path)
    }
    fn supports_exact_file_removal(&self) -> bool {
        self.inner.supports_exact_file_removal()
    }
    fn write_file(&self, path: &str, data: Vec<u8>) -> StorageResult<()> {
        self.inner.write_file(path, data)
    }
    fn read_file(&self, path: &str) -> StorageResult<Vec<u8>> {
        self.inner.read_file(path)
    }
    fn copy_file_to_local(&self, src: &str, dest: &Path) -> StorageResult<()> {
        self.inner.copy_file_to_local(src, dest)
    }
    fn file_exists(&self, path: &str) -> StorageResult<bool> {
        self.inner.file_exists(path)
    }
    fn has_parquet_files(&self, path: &str) -> StorageResult<bool> {
        self.inner.has_parquet_files(path)
    }
    fn join_path(&self, base: &str, component: &str) -> String {
        self.inner.join_path(base, component)
    }
}

/// A failed listing must never read as "no existing partitions".
///
/// An empty set is indistinguishable from a fresh output path, so a swallowed
/// failure makes `append-skip-existing` rewrite completed partitions and
/// `error-if-exists` miss a conflict — data loss on a zero-exit-code run.
#[test]
fn scan_propagates_a_listing_failure_instead_of_returning_an_empty_set() {
    let temp_dir = tempfile::tempdir().unwrap();
    let storage = FailingListBackend::new();
    let partition_columns = vec!["sample_set_id".to_string(), "chrom".to_string()];

    // Real partitions exist on disk; only the listing is broken. A swallowing
    // implementation would report zero of them.
    let partition_path = temp_dir.path().join("sample_set_id=eur").join("chrom=chr1");
    fs::create_dir_all(&partition_path).unwrap();
    fs::write(partition_path.join("part-0.parquet"), b"dummy").unwrap();

    let root = temp_dir.path().to_string_lossy().to_string();
    let err = scan_existing_partitions_with_storage(&root, &partition_columns, &storage)
        .expect_err("a failed listing must surface as an error");

    let message = err.to_string();
    assert!(
        message.contains(&root),
        "error must name the prefix that failed to list, got: {message}"
    );
    assert!(
        message.contains("simulated durable listing failure"),
        "error must carry the backend cause, got: {message}"
    );
}

/// The same, through the low-level entry point, so a caller cannot reach the
/// swallowing behaviour by picking the other function.
#[test]
fn prefix_based_scan_propagates_a_listing_failure() {
    let temp_dir = tempfile::tempdir().unwrap();
    let storage = FailingListBackend::new();
    let root = temp_dir.path().to_string_lossy().to_string();

    let result =
        scan_existing_partitions_prefix_based(&root, &["sample_set_id".to_string()], &storage);

    assert!(result.is_err(), "prefix-based scan must not swallow either");
}

/// A missing root is still `Ok(empty)`, not an error — a first run into a fresh
/// output path must not be broken by the strictness above.
#[test]
fn scan_of_a_missing_root_is_ok_and_empty() {
    let storage = LocalStorageBackend::new();
    let result = scan_existing_partitions_with_storage(
        "/nonexistent/empiroar/partition/root",
        &["sample_set_id".to_string()],
        &storage,
    )
    .expect("a missing root lists as empty, which is not a failure");
    assert!(result.is_empty());
}

/// The defect is not remote-only: the local backend's recursive walk propagates
/// an unreadable directory, and the scan must surface that too.
#[cfg(unix)]
#[test]
fn local_backend_walk_failure_also_propagates() {
    use std::os::unix::fs::PermissionsExt;

    let temp_dir = tempfile::tempdir().unwrap();
    let blocked = temp_dir.path().join("sample_set_id=eur");
    fs::create_dir_all(&blocked).unwrap();
    fs::write(blocked.join("part-0.parquet"), b"dummy").unwrap();
    fs::set_permissions(&blocked, fs::Permissions::from_mode(0o000)).unwrap();

    // Root can read through a 000 directory, which would make this vacuous.
    let readable_as_root = fs::read_dir(&blocked).is_ok();
    let root = temp_dir.path().to_string_lossy().to_string();
    let result = scan_existing_partitions_with_storage(
        &root,
        &["sample_set_id".to_string()],
        &LocalStorageBackend::new(),
    );

    // Restore before any assertion so the tempdir can always be cleaned up.
    fs::set_permissions(&blocked, fs::Permissions::from_mode(0o755)).unwrap();

    if readable_as_root {
        eprintln!("skipped: running with privileges that bypass directory permissions");
        return;
    }
    assert!(
        result.is_err(),
        "an unreadable partition directory must not read as 'no partitions'"
    );
}
