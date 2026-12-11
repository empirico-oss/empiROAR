//! In-memory `StorageBackend` implementation for testing.
//!
//! Backed by a `Mutex<HashMap<String, Vec<u8>>>` where keys are full paths.
//! Path join mirrors `ObjectStoreBackend::join_path` when `base` starts with
//! `gs://`, so emitting through this backend with a `gs://...` root exercises
//! the same key shape the GCS backend would produce.
//!
//! Intentionally implements only the operations the fold-assignment workflow
//! requires. Unsupported operations panic with a descriptive message so tests
//! cannot silently pass on untested code paths.

use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::Mutex;

use super::backend::StorageBackend;
use super::conditional::{content_hash, ConditionalWriteError, ObjectVersion, VersionedRead};

/// In-memory storage backend for tests.
#[derive(Debug, Default)]
pub struct InMemoryStorageBackend {
    /// Absolute path to file bytes.
    files: Mutex<HashMap<String, Vec<u8>>>,
    /// Largest slice a chunked copy appended. Proves the copy did not hand
    /// `write_file` one `Vec` of the whole source.
    max_copy_chunk: std::sync::atomic::AtomicUsize,
    /// Next `copy_file_from_local` fails before writing. The run-log close
    /// path uses this to prove a sink error keeps the spool.
    fail_next_copy: AtomicBool,
    /// `None` uses [`super::backend::COPY_CHUNK_BYTES`]. Tests set a smaller
    /// size so chunking is observable without a multi-GB file.
    copy_chunk_bytes: std::sync::atomic::AtomicUsize,
}

impl InMemoryStorageBackend {
    pub fn new() -> Self {
        Self::default()
    }

    /// Largest chunk a `copy_file_from_local` appended into the map.
    pub fn max_copy_chunk_seen(&self) -> usize {
        self.max_copy_chunk
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The next `copy_file_from_local` returns an error and writes nothing.
    pub fn fail_next_copy(&self) {
        self.fail_next_copy
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Override the copy chunk size. `0` restores the production size.
    pub fn set_copy_chunk_bytes(&self, bytes: usize) {
        self.copy_chunk_bytes
            .store(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// Returns a snapshot of every stored (path, bytes) pair. Order is
    /// unspecified; callers should sort by path if they need determinism.
    pub fn snapshot(&self) -> Vec<(String, Vec<u8>)> {
        self.files
            .lock()
            .expect("in-memory storage mutex poisoned")
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    fn is_object_store_style(base: &str) -> bool {
        // Any non-local scheme uses the same "trim + /" join semantics the
        // ObjectStoreBackend applies for GCS keys.
        base.starts_with("gs://") || base.starts_with("s3://") || base.starts_with("memory://")
    }
}

impl StorageBackend for InMemoryStorageBackend {
    fn exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        let files = self.files.lock().expect("in-memory storage mutex poisoned");
        if files.contains_key(path) {
            return Ok(true);
        }
        let prefix = format!("{}/", path.trim_end_matches('/'));
        Ok(files.keys().any(|k| k.starts_with(&prefix)))
    }

    fn list_directory(&self, path: &str) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
        // Return the immediate child names (files and sub-"directory" prefixes)
        // under `path`, mirroring the object-store prefix listing semantics.
        let files = self.files.lock().expect("in-memory storage mutex poisoned");
        let prefix = format!("{}/", path.trim_end_matches('/'));
        let mut names: Vec<String> = Vec::new();
        for key in files.keys() {
            let Some(rest) = key.strip_prefix(&prefix) else {
                continue;
            };
            // Immediate child = first path segment after the prefix.
            let child = rest.split('/').next().unwrap_or(rest);
            if !child.is_empty() && !names.iter().any(|n| n == child) {
                names.push(child.to_string());
            }
        }
        names.sort();
        Ok(names)
    }

    fn is_directory(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        let files = self.files.lock().expect("in-memory storage mutex poisoned");
        let prefix = format!("{}/", path.trim_end_matches('/'));
        Ok(files.keys().any(|k| k.starts_with(&prefix)))
    }

    fn create_dir_all(&self, _path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
        // Object-store semantics: no-op. Local-style tests also treat this as
        // a no-op; files are materialized on `write_file`.
        Ok(())
    }

    fn remove_dir_all(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
        let mut files = self.files.lock().expect("in-memory storage mutex poisoned");
        let prefix = format!("{}/", path.trim_end_matches('/'));
        files.retain(|k, _| !k.starts_with(&prefix) && k != path);
        Ok(())
    }

    fn remove_file(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.files
            .lock()
            .expect("in-memory storage mutex poisoned")
            .remove(path);
        Ok(())
    }

    fn supports_exact_file_removal(&self) -> bool {
        true
    }

    fn write_file(&self, path: &str, data: Vec<u8>) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.files
            .lock()
            .expect("in-memory storage mutex poisoned")
            .insert(path.to_string(), data);
        Ok(())
    }

    fn copy_file_from_local(
        &self,
        source_path: &Path,
        destination_path: &str,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        if self
            .fail_next_copy
            .swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            return Err("in-memory copy forced failure".into());
        }
        let max_copy_chunk = &self.max_copy_chunk;
        let files = &self.files;
        let chunk_bytes = self
            .copy_chunk_bytes
            .load(std::sync::atomic::Ordering::Relaxed);
        let chunk_bytes = if chunk_bytes == 0 {
            super::backend::COPY_CHUNK_BYTES
        } else {
            chunk_bytes
        };
        super::backend::copy_file_from_local_chunked(
            source_path,
            destination_path,
            chunk_bytes,
            |destination, offset, chunk| {
                max_copy_chunk.fetch_max(chunk.len(), std::sync::atomic::Ordering::Relaxed);
                let mut files = files.lock().expect("in-memory storage mutex poisoned");
                let entry = files.entry(destination.to_string()).or_default();
                if offset == 0 {
                    entry.clear();
                }
                let start = usize::try_from(offset)
                    .map_err(|err| format!("copy offset does not fit usize: {err}"))?;
                if entry.len() < start {
                    return Err(format!(
                        "copy chunk at {offset} extends past the {} bytes already stored",
                        entry.len()
                    )
                    .into());
                }
                entry.truncate(start);
                entry.extend_from_slice(chunk);
                Ok(())
            },
        )
    }

    fn read_file(&self, path: &str) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
        let files = self.files.lock().expect("in-memory storage mutex poisoned");
        files
            .get(path)
            .cloned()
            .ok_or_else(|| format!("InMemoryStorageBackend: file not found: {}", path).into())
    }

    fn copy_file_to_local(
        &self,
        source_path: &str,
        destination_path: &Path,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let data = self.read_file(source_path)?;
        if let Some(parent) = destination_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(destination_path, data)?;
        Ok(())
    }

    fn file_exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        Ok(self
            .files
            .lock()
            .expect("in-memory storage mutex poisoned")
            .contains_key(path))
    }

    fn has_parquet_files(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        let files = self.files.lock().expect("in-memory storage mutex poisoned");
        let prefix = format!("{}/", path.trim_end_matches('/'));
        Ok(files
            .keys()
            .any(|k| k.starts_with(&prefix) && k.ends_with(".parquet")))
    }

    fn join_path(&self, base: &str, component: &str) -> String {
        if Self::is_object_store_style(base) {
            let base = base.trim_end_matches('/');
            let component = component.trim_start_matches('/');
            if base.is_empty() {
                component.to_string()
            } else if component.is_empty() {
                base.to_string()
            } else {
                format!("{}/{}", base, component)
            }
        } else {
            Path::new(base)
                .join(component)
                .to_string_lossy()
                .to_string()
        }
    }

    fn list_all_objects_with_prefix(
        &self,
        prefix: &str,
    ) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
        let files = self.files.lock().expect("in-memory storage mutex poisoned");
        let trimmed = prefix.trim_end_matches('/');
        let dir_prefix = format!("{}/", trimmed);
        let mut results: Vec<String> = files
            .keys()
            .filter_map(|k| {
                if k == trimmed {
                    None
                } else {
                    k.strip_prefix(&dir_prefix).map(|rel| rel.to_string())
                }
            })
            .collect();
        results.sort();
        Ok(results)
    }

    fn read_file_with_version(
        &self,
        path: &str,
    ) -> Result<Option<VersionedRead>, Box<dyn Error + Send + Sync>> {
        let files = self.files.lock().expect("in-memory storage mutex poisoned");
        Ok(files
            .get(path)
            .map(|bytes| (bytes.clone(), ObjectVersion::from_content(bytes))))
    }

    fn write_file_conditional(
        &self,
        path: &str,
        data: Vec<u8>,
        expected: Option<&ObjectVersion>,
    ) -> Result<ObjectVersion, ConditionalWriteError> {
        // Holding the map lock for the whole check-then-swap makes the CAS
        // atomic against other writers on this backend instance.
        let mut files = self.files.lock().expect("in-memory storage mutex poisoned");
        match expected {
            None => {
                if files.contains_key(path) {
                    return Err(ConditionalWriteError::AlreadyExists);
                }
            }
            Some(version) => {
                let expected_hash = version.as_content_hash().ok_or_else(|| {
                    ConditionalWriteError::Storage(
                        "in-memory backend received a non-content-hash version token".into(),
                    )
                })?;
                match files.get(path) {
                    Some(current) if content_hash(current) == expected_hash => {}
                    _ => return Err(ConditionalWriteError::PreconditionFailed),
                }
            }
        }
        let new_version = ObjectVersion::from_content(&data);
        files.insert(path.to_string(), data);
        Ok(new_version)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_write_read_round_trip() {
        let backend = InMemoryStorageBackend::new();
        backend
            .write_file("gs://bucket/out/file.tsv", b"hello".to_vec())
            .unwrap();
        let bytes = backend.read_file("gs://bucket/out/file.tsv").unwrap();
        assert_eq!(bytes, b"hello".to_vec());
    }

    #[test]
    fn test_gs_join_path_matches_object_store_semantics() {
        let backend = InMemoryStorageBackend::new();
        let joined = backend.join_path("gs://bucket/root/", "/fold_assignments/f.tsv");
        assert_eq!(joined, "gs://bucket/root/fold_assignments/f.tsv");
    }

    #[test]
    fn test_local_join_path_uses_filesystem_semantics() {
        let backend = InMemoryStorageBackend::new();
        let joined = backend.join_path("/tmp/out", "fold_assignments/f.tsv");
        assert_eq!(joined, "/tmp/out/fold_assignments/f.tsv");
    }

    #[test]
    fn test_file_exists_vs_exists() {
        let backend = InMemoryStorageBackend::new();
        backend
            .write_file("gs://b/root/a/b.tsv", b"x".to_vec())
            .unwrap();

        assert!(backend.file_exists("gs://b/root/a/b.tsv").unwrap());
        assert!(!backend.file_exists("gs://b/root/a").unwrap());

        assert!(backend.exists("gs://b/root/a/b.tsv").unwrap());
        assert!(backend.exists("gs://b/root/a").unwrap());
        assert!(backend.is_directory("gs://b/root/a").unwrap());
        assert!(!backend.is_directory("gs://b/root/a/b.tsv").unwrap());
    }

    #[test]
    fn test_create_dir_all_is_noop() {
        let backend = InMemoryStorageBackend::new();
        backend.create_dir_all("gs://b/root/a").unwrap();
        assert!(!backend.exists("gs://b/root/a").unwrap());
    }

    #[test]
    fn test_snapshot_round_trip() {
        let backend = InMemoryStorageBackend::new();
        backend
            .write_file("gs://b/out/1.tsv", b"a".to_vec())
            .unwrap();
        backend
            .write_file("gs://b/out/2.tsv", b"bb".to_vec())
            .unwrap();

        let mut snap = backend.snapshot();
        snap.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(snap.len(), 2);
        assert_eq!(snap[0].0, "gs://b/out/1.tsv");
        assert_eq!(snap[0].1, b"a".to_vec());
        assert_eq!(snap[1].0, "gs://b/out/2.tsv");
        assert_eq!(snap[1].1, b"bb".to_vec());
    }

    #[test]
    fn test_remove_dir_all_removes_prefix() {
        let backend = InMemoryStorageBackend::new();
        backend
            .write_file("gs://b/out/a/1.tsv", b"a".to_vec())
            .unwrap();
        backend
            .write_file("gs://b/out/b/2.tsv", b"b".to_vec())
            .unwrap();

        backend.remove_dir_all("gs://b/out/a").unwrap();

        assert!(!backend.exists("gs://b/out/a").unwrap());
        assert!(backend.exists("gs://b/out/b/2.tsv").unwrap());
    }

    #[test]
    fn test_read_file_missing_key_errors_with_path() {
        let backend = InMemoryStorageBackend::new();
        let err = backend
            .read_file("gs://bucket/missing")
            .expect_err("reading an unwritten key must error");
        assert_eq!(
            err.to_string(),
            "InMemoryStorageBackend: file not found: gs://bucket/missing"
        );
    }

    #[test]
    fn test_copy_file_to_local_missing_source_errors() {
        let backend = InMemoryStorageBackend::new();
        let temp_dir = tempfile::tempdir().unwrap();
        let temp = temp_dir.path().join("out.bin");
        let err = backend
            .copy_file_to_local("gs://bucket/missing", &temp)
            .expect_err("copying an unwritten key must error");
        assert!(
            err.to_string()
                .contains("InMemoryStorageBackend: file not found:"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_list_directory_returns_immediate_children() {
        let backend = InMemoryStorageBackend::new();
        backend
            .write_file("gs://bucket/root/a.parquet", vec![1])
            .unwrap();
        backend
            .write_file("gs://bucket/root/sub/b.parquet", vec![2])
            .unwrap();
        backend
            .write_file("gs://bucket/root/sub/c.parquet", vec![3])
            .unwrap();
        // Immediate children of root: the file and the sub-"directory" prefix.
        let children = backend.list_directory("gs://bucket/root").unwrap();
        assert_eq!(children, vec!["a.parquet".to_string(), "sub".to_string()]);
        // One level deeper.
        let sub = backend.list_directory("gs://bucket/root/sub").unwrap();
        assert_eq!(sub, vec!["b.parquet".to_string(), "c.parquet".to_string()]);
        // Empty for an unknown prefix.
        assert!(backend
            .list_directory("gs://bucket/nope")
            .unwrap()
            .is_empty());
    }

    #[test]
    fn conditional_create_succeeds_once_then_conflicts() {
        let backend = InMemoryStorageBackend::new();
        backend
            .write_file_conditional("gs://b/meta.json", b"first".to_vec(), None)
            .expect("first create must succeed");
        let err = backend
            .write_file_conditional("gs://b/meta.json", b"second".to_vec(), None)
            .expect_err("second create must conflict");
        assert!(matches!(err, ConditionalWriteError::AlreadyExists));
        // Original bytes are untouched by the failed create.
        assert_eq!(backend.read_file("gs://b/meta.json").unwrap(), b"first");
    }

    #[test]
    fn conditional_cas_succeeds_on_matching_version() {
        let backend = InMemoryStorageBackend::new();
        let v0 = backend
            .write_file_conditional("gs://b/meta.json", b"v0".to_vec(), None)
            .unwrap();
        let v1 = backend
            .write_file_conditional("gs://b/meta.json", b"v1".to_vec(), Some(&v0))
            .expect("CAS with current version must succeed");
        assert_ne!(v0, v1);
        assert_eq!(backend.read_file("gs://b/meta.json").unwrap(), b"v1");
    }

    #[test]
    fn conditional_cas_rejects_stale_version() {
        let backend = InMemoryStorageBackend::new();
        let stale = backend
            .write_file_conditional("gs://b/meta.json", b"v0".to_vec(), None)
            .unwrap();
        // Someone else advances the object.
        backend
            .write_file_conditional("gs://b/meta.json", b"v1".to_vec(), Some(&stale))
            .unwrap();
        // Our write against the now-stale version must fail.
        let err = backend
            .write_file_conditional("gs://b/meta.json", b"v2".to_vec(), Some(&stale))
            .expect_err("stale CAS must fail");
        assert!(matches!(err, ConditionalWriteError::PreconditionFailed));
        assert_eq!(backend.read_file("gs://b/meta.json").unwrap(), b"v1");
    }

    #[test]
    fn conditional_cas_on_missing_object_fails_precondition() {
        let backend = InMemoryStorageBackend::new();
        let phantom = ObjectVersion::from_content(b"never written");
        let err = backend
            .write_file_conditional("gs://b/absent.json", b"x".to_vec(), Some(&phantom))
            .expect_err("CAS against absent object must fail");
        assert!(matches!(err, ConditionalWriteError::PreconditionFailed));
    }

    #[test]
    fn read_with_version_returns_none_for_absent() {
        let backend = InMemoryStorageBackend::new();
        assert!(backend
            .read_file_with_version("gs://b/absent.json")
            .unwrap()
            .is_none());
    }

    #[test]
    fn concurrent_creates_elect_exactly_one_winner() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let backend = Arc::new(InMemoryStorageBackend::new());
        let wins = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(std::sync::Barrier::new(8));

        let handles: Vec<_> = (0..8)
            .map(|i| {
                let backend = Arc::clone(&backend);
                let wins = Arc::clone(&wins);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    let payload = format!("writer-{i}").into_bytes();
                    if backend
                        .write_file_conditional("gs://b/claim", payload, None)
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

    /// `copy_file_from_local` must not require the caller to hand `write_file`
    /// a `Vec` the size of the source. A few-megabyte file copied with a tiny
    /// chunk is enough to prove the helper chunks; the object is still the
    /// whole source.
    #[test]
    fn copy_file_from_local_chunks_instead_of_one_vec() {
        use std::io::Write;

        let backend = InMemoryStorageBackend::new();
        let temp = tempfile::NamedTempFile::new().unwrap();
        let payload: Vec<u8> = (0..3 * 1024 * 1024).map(|i| (i % 251) as u8).collect();
        {
            let mut file = std::fs::File::create(temp.path()).unwrap();
            file.write_all(&payload).unwrap();
        }

        backend.set_copy_chunk_bytes(64 * 1024);
        backend
            .copy_file_from_local(temp.path(), "memory://bucket/logs/run.log")
            .unwrap();

        let stored = backend.read_file("memory://bucket/logs/run.log").unwrap();
        assert_eq!(stored, payload);
        assert!(
            backend.max_copy_chunk_seen() <= 64 * 1024,
            "a chunked copy must not assemble the whole file before write_file; saw {}",
            backend.max_copy_chunk_seen()
        );
    }

    #[test]
    fn concurrent_cas_writers_all_converge_via_retry() {
        use std::sync::Arc;

        // Model the metadata-commit loop: each writer appends its own id to a
        // JSON-ish list via read -> merge-own -> CAS, retrying on conflict.
        // With bounded retry every writer must eventually land, and the final
        // object must contain every contribution exactly once.
        let backend = Arc::new(InMemoryStorageBackend::new());
        backend
            .write_file_conditional("gs://b/list", b"".to_vec(), None)
            .unwrap();

        let handles: Vec<_> = (0..8)
            .map(|i| {
                let backend = Arc::clone(&backend);
                std::thread::spawn(move || {
                    let token = format!("[{i}]");
                    for _ in 0..1000 {
                        let (bytes, version) = backend
                            .read_file_with_version("gs://b/list")
                            .unwrap()
                            .unwrap();
                        let mut merged = bytes.clone();
                        merged.extend_from_slice(token.as_bytes());
                        match backend.write_file_conditional("gs://b/list", merged, Some(&version))
                        {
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

        let final_bytes = backend.read_file("gs://b/list").unwrap();
        let final_str = String::from_utf8(final_bytes).unwrap();
        for i in 0..8 {
            assert_eq!(
                final_str.matches(&format!("[{i}]")).count(),
                1,
                "writer {i} must appear exactly once in {final_str:?}"
            );
        }
    }
}
