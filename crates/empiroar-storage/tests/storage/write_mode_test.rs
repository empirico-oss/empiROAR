//! Tests for WriteMode enum and the shared `apply_write_mode` preflight.

use empiroar_storage::{
    apply_write_mode, LocalStorageBackend, StorageBackend, WriteMode, WriteModeAction,
    WriteModeError,
};
use std::path::Path;
use std::str::FromStr;
use std::sync::Mutex;
use tempfile::TempDir;

#[test]
fn test_write_mode_from_str_error_if_exists() {
    assert_eq!(
        WriteMode::from_str("error-if-exists").unwrap(),
        WriteMode::ErrorIfExists
    );
}

#[test]
fn test_write_mode_from_str_overwrite() {
    assert_eq!(
        WriteMode::from_str("overwrite").unwrap(),
        WriteMode::Overwrite
    );
}

/// `append-naive` was removed: both historical spellings fall through
/// to the generic invalid-value error, which lists exactly the three
/// surviving modes so a migrated command line is spelled out for the user.
#[test]
fn test_write_mode_from_str_append_naive_is_rejected() {
    for spelling in ["append-naive", "appendnaive"] {
        let err = WriteMode::from_str(spelling)
            .expect_err("append-naive must no longer parse; it was removed");
        assert!(
            err.contains(&format!("Invalid write mode: '{spelling}'")),
            "error should quote the invalid input, got: {err}"
        );
        for opt in ["error-if-exists", "overwrite", "append-skip-existing"] {
            assert!(
                err.contains(opt),
                "error should list valid option {opt:?}, got: {err}"
            );
        }
    }
}

#[test]
fn test_write_mode_from_str_append_skip_existing() {
    assert_eq!(
        WriteMode::from_str("append-skip-existing").unwrap(),
        WriteMode::AppendSkipExisting
    );
}

#[test]
fn test_write_mode_from_str_invalid() {
    for spelling in [
        "",
        "invalid",
        "append",
        "errorifexists",
        "appendskipexisting",
        "Overwrite",
    ] {
        assert!(WriteMode::from_str(spelling).is_err(), "{spelling}");
    }
}

#[test]
fn test_write_mode_from_str_invalid_message_lists_valid_options() {
    // The error payload must name the offending input and enumerate the valid
    // options, so a mistyped CLI flag produces an actionable message.
    let err = WriteMode::from_str("append-skip").unwrap_err();
    assert!(
        err.contains("Invalid write mode: 'append-skip'"),
        "error should quote the invalid input, got: {err}"
    );
    for opt in ["error-if-exists", "overwrite", "append-skip-existing"] {
        assert!(
            err.contains(opt),
            "error should list valid option {opt:?}, got: {err}"
        );
    }
}

/// Display and FromStr agree for every surviving mode, so a rendered mode
/// string (run metadata, receipts, `--write-mode` help) always re-parses.
#[test]
fn test_write_mode_display_from_str_round_trips_the_three_modes() {
    for mode in [
        WriteMode::ErrorIfExists,
        WriteMode::Overwrite,
        WriteMode::AppendSkipExisting,
    ] {
        let rendered = mode.to_string();
        assert_eq!(
            WriteMode::from_str(&rendered).unwrap(),
            mode,
            "round trip failed for {rendered}"
        );
    }
}

#[test]
fn test_write_mode_from_str_does_not_trim_whitespace() {
    // Leading/trailing whitespace is not stripped, so " overwrite " is invalid
    // even though "overwrite" is valid. Pins the exact matching contract.
    assert!(WriteMode::from_str(" overwrite ").is_err());
    assert!(WriteMode::from_str("overwrite ").is_err());
}

#[test]
fn test_write_mode_default() {
    assert_eq!(WriteMode::default(), WriteMode::ErrorIfExists);
}

/// Partition directory holding one parquet file, plus a sibling non-parquet
/// file so `Overwrite` can be shown to clear the whole directory.
fn populated_partition(temp: &TempDir) -> String {
    let dir = temp.path().join("chrom=1");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("part-00000000.parquet"), b"parquet").unwrap();
    std::fs::write(dir.join("_SUCCESS"), b"").unwrap();
    dir.to_str().unwrap().to_string()
}

fn missing_partition(temp: &TempDir) -> String {
    temp.path().join("chrom=2").to_str().unwrap().to_string()
}

#[test]
fn apply_write_mode_creates_absent_directory_for_every_mode() {
    for mode in [
        WriteMode::ErrorIfExists,
        WriteMode::Overwrite,
        WriteMode::AppendSkipExisting,
    ] {
        let temp = TempDir::new().unwrap();
        let dir = missing_partition(&temp);
        let storage = LocalStorageBackend::new();

        let action = apply_write_mode(&storage, &dir, mode).unwrap();

        assert_eq!(action, WriteModeAction::Proceed, "mode {mode}");
        assert!(
            std::path::Path::new(&dir).is_dir(),
            "mode {mode}: Proceed must guarantee the directory exists"
        );
    }
}

#[test]
fn apply_write_mode_error_if_exists_fails_on_existing_parquet() {
    let temp = TempDir::new().unwrap();
    let dir = populated_partition(&temp);
    let storage = LocalStorageBackend::new();

    let err = apply_write_mode(&storage, &dir, WriteMode::ErrorIfExists)
        .expect_err("existing parquet files must fail error-if-exists");

    match &err {
        WriteModeError::PartitionExists { dir: reported } => assert_eq!(reported, &dir),
        other => panic!("expected PartitionExists, got {other:?}"),
    }
    // The message names the directory so an operator can act on it.
    assert!(err.to_string().contains(&dir), "message: {err}");
    // Nothing was removed.
    assert!(std::path::Path::new(&dir)
        .join("part-00000000.parquet")
        .exists());
}

#[test]
fn apply_write_mode_overwrite_clears_existing_partition() {
    let temp = TempDir::new().unwrap();
    let dir = populated_partition(&temp);
    let storage = LocalStorageBackend::new();

    let action = apply_write_mode(&storage, &dir, WriteMode::Overwrite).unwrap();

    assert_eq!(action, WriteModeAction::Proceed);
    assert!(std::path::Path::new(&dir).is_dir(), "directory recreated");
    assert_eq!(
        std::fs::read_dir(&dir).unwrap().count(),
        0,
        "overwrite clears the whole partition directory, parquet or not"
    );
}

#[test]
fn apply_write_mode_append_skip_existing_skips_and_preserves_files() {
    let temp = TempDir::new().unwrap();
    let dir = populated_partition(&temp);
    let storage = LocalStorageBackend::new();

    let action = apply_write_mode(&storage, &dir, WriteMode::AppendSkipExisting).unwrap();

    assert_eq!(action, WriteModeAction::Skip);
    assert!(std::path::Path::new(&dir)
        .join("part-00000000.parquet")
        .exists());
}

#[test]
fn apply_write_mode_ignores_non_parquet_content() {
    // A directory with only non-parquet files is not an "existing partition",
    // matching `has_parquet_files` semantics.
    let temp = TempDir::new().unwrap();
    let dir = temp.path().join("chrom=3");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("metadata.json"), b"{}").unwrap();
    let dir = dir.to_str().unwrap().to_string();
    let storage = LocalStorageBackend::new();

    assert_eq!(
        apply_write_mode(&storage, &dir, WriteMode::ErrorIfExists).unwrap(),
        WriteModeAction::Proceed
    );
    assert!(
        std::path::Path::new(&dir).join("metadata.json").exists(),
        "unrelated files are left alone"
    );
}

#[test]
fn apply_write_mode_surfaces_storage_failures_with_context() {
    // A path whose parent is a regular file cannot be turned into a directory.
    // The existence probe fails closed on an unlistable path, so it must report
    // the probe failure rather than treating the partition as empty.
    let temp = TempDir::new().unwrap();
    let blocker = temp.path().join("blocker");
    std::fs::write(&blocker, b"x").unwrap();
    let dir = blocker.join("chrom=1").to_str().unwrap().to_string();
    let storage = LocalStorageBackend::new();

    let err = apply_write_mode(&storage, &dir, WriteMode::ErrorIfExists)
        .expect_err("probe under a file must fail");

    match &err {
        WriteModeError::Storage { context, .. } => {
            assert!(
                context == &format!("stat {dir}"),
                "context should name the failed operation, got: {context}"
            );
        }
        other => panic!("expected Storage, got {other:?}"),
    }
    assert!(std::error::Error::source(&err).is_some());
}

#[test]
fn apply_write_mode_works_against_an_object_store_style_backend() {
    // In-memory backend: `create_dir_all` is a no-op and `has_parquet_files` is
    // prefix-based, the same shape as an object store.
    use empiroar_storage::InMemoryStorageBackend;

    let storage = InMemoryStorageBackend::new();
    storage
        .write_file("/out/chrom=1/part-00000000.parquet", b"parquet".to_vec())
        .unwrap();

    assert_eq!(
        apply_write_mode(&storage, "/out/chrom=1", WriteMode::AppendSkipExisting).unwrap(),
        WriteModeAction::Skip
    );
    assert_eq!(
        apply_write_mode(&storage, "/out/chrom=2", WriteMode::ErrorIfExists).unwrap(),
        WriteModeAction::Proceed
    );

    apply_write_mode(&storage, "/out/chrom=1", WriteMode::Overwrite).unwrap();
    assert!(!storage
        .file_exists("/out/chrom=1/part-00000000.parquet")
        .unwrap());
}

/// Injects probe failures even under root; real filesystem mutations ensure
/// preservation assertions catch side effects as well as attempted calls.
struct FailingProbeBackend {
    inner: LocalStorageBackend,
    probe_calls: Mutex<Vec<String>>,
    mutation_calls: Mutex<Vec<String>>,
}

impl FailingProbeBackend {
    fn new() -> Self {
        Self {
            inner: LocalStorageBackend::new(),
            probe_calls: Mutex::new(Vec::new()),
            mutation_calls: Mutex::new(Vec::new()),
        }
    }

    fn record(&self, call: String) {
        self.mutation_calls.lock().unwrap().push(call);
    }

    fn probes(&self) -> Vec<String> {
        self.probe_calls.lock().unwrap().clone()
    }

    fn mutations(&self) -> Vec<String> {
        self.mutation_calls.lock().unwrap().clone()
    }
}

type StorageResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

impl StorageBackend for FailingProbeBackend {
    fn has_parquet_files(&self, path: &str) -> StorageResult<bool> {
        self.probe_calls.lock().unwrap().push(path.to_string());
        Err("simulated occupancy-probe failure (e.g. unreadable partition directory)".into())
    }

    fn create_dir_all(&self, path: &str) -> StorageResult<()> {
        self.record(format!("create_dir_all {path}"));
        self.inner.create_dir_all(path)
    }
    fn remove_dir_all(&self, path: &str) -> StorageResult<()> {
        self.record(format!("remove_dir_all {path}"));
        self.inner.remove_dir_all(path)
    }
    fn remove_file(&self, path: &str) -> StorageResult<()> {
        self.record(format!("remove_file {path}"));
        self.inner.remove_file(path)
    }
    fn write_file(&self, path: &str, data: Vec<u8>) -> StorageResult<()> {
        // Default copy_file_from_local also publishes through write_file.
        self.record(format!("write_file {path}"));
        self.inner.write_file(path, data)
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
    fn supports_exact_file_removal(&self) -> bool {
        self.inner.supports_exact_file_removal()
    }
    fn read_file(&self, path: &str) -> StorageResult<Vec<u8>> {
        self.inner.read_file(path)
    }
    fn copy_file_to_local(&self, source_path: &str, destination_path: &Path) -> StorageResult<()> {
        self.inner.copy_file_to_local(source_path, destination_path)
    }
    fn file_exists(&self, path: &str) -> StorageResult<bool> {
        self.inner.file_exists(path)
    }
    fn join_path(&self, base: &str, component: &str) -> String {
        self.inner.join_path(base, component)
    }
    fn list_all_objects_with_prefix(&self, prefix: &str) -> StorageResult<Vec<String>> {
        self.inner.list_all_objects_with_prefix(prefix)
    }
}

#[test]
fn apply_write_mode_propagates_a_probe_failure_without_mutating_output() {
    for mode in [
        WriteMode::ErrorIfExists,
        WriteMode::AppendSkipExisting,
        WriteMode::Overwrite,
    ] {
        let temp = TempDir::new().unwrap();
        let dir = populated_partition(&temp);
        let storage = FailingProbeBackend::new();

        let err = apply_write_mode(&storage, &dir, mode)
            .expect_err("a failed occupancy probe must fail the preflight");

        match &err {
            WriteModeError::Storage { context, .. } => {
                assert!(
                    context.starts_with("stat "),
                    "mode {mode}: context should name the failed probe, got: {context}"
                );
                assert!(
                    context.contains(&dir),
                    "mode {mode}: context should name the directory, got: {context}"
                );
            }
            other => panic!("mode {mode}: expected Storage, got {other:?}"),
        }
        assert!(std::error::Error::source(&err).is_some(), "mode {mode}");
        assert!(
            err.to_string()
                .contains("simulated occupancy-probe failure"),
            "mode {mode}: message should carry the cause, got: {err}"
        );

        assert_eq!(storage.probes(), std::slice::from_ref(&dir), "mode {mode}");
        assert!(
            storage.mutations().is_empty(),
            "mode {mode}: output must not be mutated after a failed probe, attempted {:?}",
            storage.mutations()
        );

        assert!(
            Path::new(&dir).join("part-00000000.parquet").exists(),
            "mode {mode}: existing parquet must survive a failed probe"
        );
        assert!(
            Path::new(&dir).join("_SUCCESS").exists(),
            "mode {mode}: non-parquet entries must survive a failed probe"
        );
        assert_eq!(
            std::fs::read_dir(&dir).unwrap().count(),
            2,
            "mode {mode}: a failed probe must neither create nor delete entries"
        );
    }
}
