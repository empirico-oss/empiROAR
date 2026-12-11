//! Storage backend abstraction for local filesystem and cloud storage.
//!
//! This module provides a unified interface for filesystem operations that works
//! with both local filesystems and cloud object stores (GCS, S3).

use crate::conditional::{ConditionalWriteError, ObjectVersion, VersionedRead};
use crate::scheme::{is_remote, parse_remote};
use log::{debug, info};
use std::error::Error;
use std::fs;
use std::io;
use std::path::Path;
use std::sync::Arc;

/// Bound on how much of a local file the default `copy_file_from_local` holds
/// at once. A debug cloud log can be multiple gigabytes; reading it into one
/// `Vec` before `write_file` is what OOMs the process at close.
pub const COPY_CHUNK_BYTES: usize = 8 * 1024 * 1024;

/// Stream `source_path` into `destination` one chunk at a time.
///
/// `write_chunk(offset, bytes)` appends that slice. `offset == 0` is the
/// first chunk, including the empty slice written for a zero-length source.
/// The caller of a copy never builds a `Vec` of the file. `chunk_bytes` is
/// the test seam; production uses [`COPY_CHUNK_BYTES`].
pub fn copy_file_from_local_chunked(
    source_path: &Path,
    destination_path: &str,
    chunk_bytes: usize,
    mut write_chunk: impl FnMut(&str, u64, &[u8]) -> Result<(), Box<dyn Error + Send + Sync>>,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    let chunk_bytes = chunk_bytes.max(1);
    let mut file = fs::File::open(source_path)?;
    let mut buf = vec![0u8; chunk_bytes];
    let mut offset: u64 = 0;
    loop {
        let mut filled = 0usize;
        while filled < buf.len() {
            match io::Read::read(&mut file, &mut buf[filled..])? {
                0 => break,
                n => filled += n,
            }
        }
        if filled == 0 {
            if offset == 0 {
                write_chunk(destination_path, 0, &[])?;
            }
            return Ok(());
        }
        write_chunk(destination_path, offset, &buf[..filled])?;
        offset += filled as u64;
        if filled < buf.len() {
            return Ok(());
        }
    }
}

mod local;
mod object_store;
mod policy;
mod retry;

pub use local::LocalStorageBackend;
pub use object_store::ObjectStoreBackend;
pub use policy::{
    accepted_storage_policy, configure_storage_policy, inject_storage_runtime, storage_runtime,
    storage_runtime_state, StorageRuntimeError, StorageRuntimeState, StorageWorkers,
    StorageWorkersSource,
};
pub use retry::{error_is_not_found, retrying_store};

/// Wrap an I/O-layer error as a fatal [`ConditionalWriteError::Storage`].
pub(super) fn cas_storage_err(
    err: impl Into<Box<dyn Error + Send + Sync>>,
) -> ConditionalWriteError {
    ConditionalWriteError::Storage(err.into())
}

/// Build a sibling path for `target` by wrapping its file name with `prefix`
/// and `suffix` (e.g. `dir/meta.json` -> `dir/.meta.json.lock`). Keeping the
/// sidecar in the same directory ensures the temp/rename stays on one
/// filesystem; the leading dot keeps it hidden from casual directory browsing.
pub(super) fn sidecar_path(target: &Path, prefix: &str, suffix: &str) -> std::path::PathBuf {
    let file_name = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let sidecar_name = format!("{prefix}{file_name}{suffix}");
    match target.parent() {
        Some(parent) => parent.join(sidecar_name),
        None => std::path::PathBuf::from(sidecar_name),
    }
}

/// Copy file bytes without preserving source permission bits.
///
/// `fs::copy` calls `fchmod` to preserve those bits. On a GCS-FUSE mount that
/// syscall returns EPERM before any payload is copied. `io::copy`
/// uses `copy_file_range` / `sendfile` and falls back to a read/write loop, and
/// does not call `fchmod`. The destination mode is whatever `File::create`
/// gets from the process umask.
///
/// The returned handle is the descriptor that received the bytes. The caller
/// syncs that handle: dropping it and reopening the path can discard a close
/// error from the writeback, and on a FUSE mount the second open is not the
/// descriptor `sendfile` wrote.
pub(super) fn copy_file_bytes(source: &Path, destination: &Path) -> io::Result<(fs::File, u64)> {
    let mut input = fs::File::open(source)?;
    let expected = input.metadata()?.len();
    let mut output = fs::File::create(destination)?;
    let copied = io::copy(&mut input, &mut output)?;
    if copied != expected {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("copied {copied} bytes of a {expected}-byte source"),
        ));
    }
    Ok((output, copied))
}

/// Abstraction over filesystem operations for local and cloud storage.
///
/// This trait provides a unified interface that works for both local filesystems
/// and cloud object stores like GCS. Implementations handle the differences
/// between true filesystems (with directories) and object stores (with prefixes).
pub trait StorageBackend: Send + Sync {
    /// Check if a path exists (file or directory).
    fn exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>>;

    /// List entries in a directory (returns relative names).
    /// For object stores, this lists objects/prefixes at the given prefix level.
    ///
    /// The returned names are immediate children, one path segment each.
    ///
    /// A name of `logs/` or `logs/file` is not the run-log directory. Callers
    /// that preserve a child named exactly `logs` delete the root when the
    /// listing returns anything else.
    fn list_directory(&self, path: &str) -> Result<Vec<String>, Box<dyn Error + Send + Sync>>;

    /// Check if path is a directory (has children).
    /// For object stores, checks if any objects exist with this prefix.
    fn is_directory(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>>;

    /// Create directory (no-op for object stores since they don't have real directories).
    fn create_dir_all(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>>;

    /// Remove directory recursively.
    /// For object stores, deletes all objects with the given prefix; a prefix
    /// outside the backend's root is refused.
    fn remove_dir_all(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>>;

    /// Remove exactly one file or object, without treating its path as a prefix.
    fn remove_file(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>>;

    /// Whether exact single-file removal is implemented by this backend.
    fn supports_exact_file_removal(&self) -> bool;

    /// Write bytes to a file.
    fn write_file(&self, path: &str, data: Vec<u8>) -> Result<(), Box<dyn Error + Send + Sync>>;

    /// Read bytes from a file.
    fn read_file(&self, path: &str) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>>;

    /// Read at most `len` bytes starting at byte `offset`.
    ///
    /// This is the ranged-read seam that lets a block-compressed format (bgzf
    /// VCF/BCF) be read at arbitrary offsets straight out of object storage,
    /// instead of staging the whole object to local disk first — which would
    /// bound a bulk run by local scratch space rather than by network.
    ///
    /// Returns fewer than `len` bytes when the range runs past the end of the
    /// object, and an empty vector when `offset` is at or past the end. That is
    /// short-read semantics, matching [`std::io::Read`], so a reader adapter can
    /// treat a short result as end-of-file rather than as an error.
    ///
    /// The default implementation is **correct but reads the whole object**, so
    /// every existing backend keeps working unchanged; backends that can issue a
    /// real ranged request override it.
    fn read_range(
        &self,
        path: &str,
        offset: u64,
        len: usize,
    ) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let data = self.read_file(path)?;
        let start = usize::try_from(offset)
            .unwrap_or(usize::MAX)
            .min(data.len());
        let end = start.saturating_add(len).min(data.len());
        Ok(data[start..end].to_vec())
    }

    /// Size of the object at `path`, in bytes.
    ///
    /// Callers of [`read_range`] use this to bound their requests so no request
    /// ever runs past the end of the object. The default implementation reads
    /// the object to measure it; backends with a metadata call override it.
    ///
    /// [`read_range`]: StorageBackend::read_range
    fn file_size(&self, path: &str) -> Result<u64, Box<dyn Error + Send + Sync>> {
        Ok(self.read_file(path)?.len() as u64)
    }

    /// An opaque tag that changes whenever the object at `path` changes.
    ///
    /// Callers that cache a derived artifact beside an input — a parsed index, a
    /// sidecar — compare this against the tag recorded when the cache was built,
    /// and rebuild when it differs. The value is compared only for equality; its
    /// internal shape is a backend's own business and must not be parsed.
    ///
    /// `Ok(None)` means the backend cannot supply one, which is the default. A
    /// caller must then either accept a weaker check (size alone) or refuse to
    /// use its cache — silently trusting a cache with no version evidence is the
    /// one thing it must not do.
    fn file_version_tag(
        &self,
        _path: &str,
    ) -> Result<Option<String>, Box<dyn Error + Send + Sync>> {
        Ok(None)
    }

    /// Copy a file to a local destination path.
    ///
    /// For cloud object stores this should stream to disk instead of buffering
    /// the full object in memory.
    fn copy_file_to_local(
        &self,
        source_path: &str,
        destination_path: &Path,
    ) -> Result<(), Box<dyn Error + Send + Sync>>;

    /// Publish a finished local file as the object at `destination_path`.
    ///
    /// The mirror of [`copy_file_to_local`], and the seam that keeps a writer's
    /// peak memory independent of its output size. [`write_file`] takes an owned
    /// `Vec<u8>`, so a caller that has spooled a multi-gigabyte export to disk
    /// has to read all of it back before a single byte is sent; a backend that
    /// can upload in parts overrides this and never holds more than its part
    /// budget.
    ///
    /// The source is read, not consumed: the caller still owns it afterwards and
    /// is responsible for removing it.
    ///
    /// The default reads the whole file, which is correct for a backend that
    /// only has [`write_file`]. It is also what OOMs on a multi-GB spool, so
    /// the backends a cloud close can hit do not use it: [`ObjectStoreBackend`]
    /// uploads in parts, and [`crate::InMemoryStorageBackend`] streams through
    /// [`copy_file_from_local_chunked`].
    ///
    /// [`copy_file_to_local`]: StorageBackend::copy_file_to_local
    /// [`write_file`]: StorageBackend::write_file
    /// [`copy_file_from_local_chunked`]: copy_file_from_local_chunked
    /// [`ObjectStoreBackend`]: ObjectStoreBackend
    fn copy_file_from_local(
        &self,
        source_path: &Path,
        destination_path: &str,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let data = fs::read(source_path)?;
        self.write_file(destination_path, data)
    }

    /// Check if a file exists (not a directory).
    fn file_exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>>;

    /// Check if directory has any .parquet files.
    fn has_parquet_files(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>>;

    /// Join path components (handles different path separators).
    fn join_path(&self, base: &str, component: &str) -> String;

    /// List all objects recursively under a path prefix.
    /// Returns full relative paths of all objects (not just immediate children).
    ///
    /// This is optimized for cloud object stores where a single API call can
    /// return all objects with a given prefix, avoiding the need for recursive
    /// directory traversal which would require O(directories) API calls.
    ///
    /// For example, with prefix "output/sample_set_id=EUR", this returns paths like:
    /// - "sample_set_id=EUR/chrom=1/phenotype_id=pheno1/data.parquet"
    /// - "sample_set_id=EUR/chrom=1/phenotype_id=pheno2/data.parquet"
    ///
    /// This enables efficient partition scanning for append-skip-existing mode:
    /// instead of recursively listing each directory level (660k+ API calls for
    /// large partition counts), a single prefix list retrieves all objects.
    ///
    /// The prefix can also be used for filtered queries - e.g., scanning only
    /// partitions for a specific sample_set without querying the entire directory.
    ///
    /// For local filesystem, this falls back to recursive directory walking.
    fn list_all_objects_with_prefix(
        &self,
        prefix: &str,
    ) -> Result<Vec<String>, Box<dyn Error + Send + Sync>>;

    /// Read a file together with an opaque [`ObjectVersion`] identifying the
    /// revision that was read.
    ///
    /// Returns `Ok(None)` when the file does not exist. The returned version is
    /// only meaningful when passed back to [`write_file_conditional`] on the
    /// same backend, enabling a read-modify-write compare-and-swap.
    ///
    /// The default implementation returns an "unsupported" error so backends
    /// that do not participate in concurrent commits (e.g. test doubles) need
    /// not implement it.
    ///
    /// [`write_file_conditional`]: StorageBackend::write_file_conditional
    fn read_file_with_version(
        &self,
        path: &str,
    ) -> Result<Option<VersionedRead>, Box<dyn Error + Send + Sync>> {
        let _ = path;
        Err(format!(
            "read_file_with_version is not supported by {}",
            std::any::type_name::<Self>()
        )
        .into())
    }

    /// Write a file only if the object's current state matches `expected`.
    ///
    /// - `expected == None` requests create-only semantics: the write fails
    ///   with [`ConditionalWriteError::AlreadyExists`] if any object is already
    ///   present at `path`.
    /// - `expected == Some(version)` requests compare-and-swap: the write fails
    ///   with [`ConditionalWriteError::PreconditionFailed`] if the object has
    ///   changed (or was removed) since `version` was read.
    ///
    /// On success the object is atomically replaced. Callers implementing a
    /// commit loop should retry on `PreconditionFailed` (re-read, re-merge,
    /// re-CAS) and surface `AlreadyExists` as a claim conflict.
    ///
    /// The default implementation returns [`ConditionalWriteError::Storage`]
    /// wrapping an "unsupported" error.
    fn write_file_conditional(
        &self,
        path: &str,
        data: Vec<u8>,
        expected: Option<&ObjectVersion>,
    ) -> Result<ObjectVersion, ConditionalWriteError> {
        let _ = (path, data, expected);
        Err(ConditionalWriteError::Storage(
            format!(
                "write_file_conditional is not supported by {}",
                std::any::type_name::<Self>()
            )
            .into(),
        ))
    }
}

/// Create the appropriate storage backend based on the path.
///
/// Returns an object-store backend for remote paths (`gs://`, `s3://`),
/// otherwise a local filesystem backend. For remote paths the shared
/// runtime is **acquired** — built lazily from the accepted policy, exactly
/// once — *before* the store/client is constructed, so an unconfigured
/// process fails with the named [`StorageRuntimeError::PolicyNotAccepted`]
/// diagnosis before any client or network side effect exists, and every
/// remote operation fans out on the policy the composition root accepted.
/// Local backends never touch the runtime, so a local-only run constructs
/// no Tokio runtime whatever the selected settings request.
///
/// # Arguments
///
/// * `path` — the storage path; the `gs://`/`s3://` prefix selects the
///   object-store backend, anything else the local one.
///
/// # Errors
///
/// Propagates [`StorageRuntimeError`] (as the boxed error) when no policy
/// has been accepted or the runtime cannot be built, and the
/// store-construction failures of the remote backend.
pub fn create_storage_backend(
    path: &str,
) -> Result<Arc<dyn StorageBackend>, Box<dyn Error + Send + Sync>> {
    debug!("Creating object-store backend for path: {}", path);
    if is_remote(path) {
        info!("Creating object-store backend for path: {}", path);
        // Acquire before any store/client construction — the ordering that
        // makes missing setup fail without side effects.
        storage_runtime()?;
        Ok(Arc::new(ObjectStoreBackend::from_remote_path(path)?))
    } else {
        debug!("Creating local storage backend for path: {}", path);
        Ok(Arc::new(LocalStorageBackend::new()))
    }
}

/// Create a storage backend from an existing object store (for testing with
/// InMemory).
///
/// Wrapping an externally provided store constructs no client and performs
/// no I/O, so nothing is checked here; the store's operations acquire the
/// shared runtime lazily — from the accepted policy — exactly like any
/// other remote path, so an unconfigured process fails with the named
/// missing-setup diagnosis at the first actual operation, before any
/// request is issued.
///
/// # Arguments
///
/// * `store` — the object store to wrap.
/// * `root` — the remote URI identifying the bucket and key prefix.
pub fn create_storage_backend_from_store(
    store: Arc<dyn ::object_store::ObjectStore>,
    root: &str,
) -> Result<Arc<dyn StorageBackend>, Box<dyn Error + Send + Sync>> {
    let location =
        parse_remote(root).ok_or_else(|| format!("not a gs:// or s3:// root: {root}"))?;
    Ok(Arc::new(ObjectStoreBackend::new(store, location)))
}

/// Check if a file exists (not a directory), local or remote (`gs://`,
/// `s3://`).
///
/// Both branches use the path's [`StorageBackend`], so a probe that cannot
/// look is an error rather than `false`. The local branch needs no setup at
/// all and never touches the runtime; the remote branch creates its backend
/// through [`create_storage_backend`], consuming the policy a composition
/// root accepted — with nothing accepted the call fails with the named
/// [`StorageRuntimeError::PolicyNotAccepted`] diagnosis before any
/// store/client construction or network side effect.
///
/// # Arguments
///
/// * `path` — the file to check; the `gs://`/`s3://` prefix selects the
///   object-store backend, anything else the local one.
pub fn file_exists(path: &str) -> io::Result<bool> {
    probe_path(path, "check file", |backend| backend.file_exists(path))
}

/// Check if a directory (or, on an object store, a non-empty prefix) exists.
///
/// Same backend routing and setup contract as [`file_exists`].
pub fn path_is_directory(path: &str) -> io::Result<bool> {
    probe_path(path, "check directory", |backend| {
        backend.is_directory(path)
    })
}

fn probe_path(
    path: &str,
    action: &str,
    probe: impl FnOnce(&dyn StorageBackend) -> Result<bool, Box<dyn Error + Send + Sync>>,
) -> io::Result<bool> {
    let backend = create_storage_backend(path)
        .map_err(|e| io::Error::other(format!("Failed to create storage backend: {}", e)))?;
    probe(backend.as_ref()).map_err(|e| {
        io::Error::new(
            io_error_kind(e.as_ref()),
            format!("Failed to {action} '{path}': {e}"),
        )
    })
}

/// Kind of the first `io::Error` in `error`'s source chain, so a caller can
/// still tell an invalid filename from a permission failure after the
/// message is rewrapped.
fn io_error_kind(error: &(dyn Error + 'static)) -> io::ErrorKind {
    let mut current = Some(error);
    while let Some(e) = current {
        if let Some(io_error) = e.downcast_ref::<io::Error>() {
            return io_error.kind();
        }
        current = e.source();
    }
    io::ErrorKind::Other
}

/// Read a whole file as UTF-8 text, local or remote (`gs://`, `s3://`).
///
/// The local branch needs no setup at all and never touches the runtime;
/// the remote branch creates its backend through [`create_storage_backend`],
/// consuming the policy a composition root accepted — with nothing accepted
/// the call fails with the named
/// [`StorageRuntimeError::PolicyNotAccepted`] diagnosis before any
/// store/client construction or network side effect.
///
/// # Arguments
///
/// * `path` — the file to read; the `gs://`/`s3://` prefix selects the
///   object-store backend, anything else the local one.
pub fn read_text_file(path: &str) -> io::Result<String> {
    if is_remote(path) {
        let backend = create_storage_backend(path)
            .map_err(|e| io::Error::other(format!("Failed to create storage backend: {}", e)))?;
        let bytes = backend
            .read_file(path)
            .map_err(|e| io::Error::other(format!("Failed to read '{}': {}", path, e)))?;
        return String::from_utf8(bytes).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Non-UTF8 content in '{}': {}", path, e),
            )
        });
    }

    fs::read_to_string(path)
}

/// Accept the shared storage policy for in-crate tests and acquire the
/// runtime.
///
/// Remote I/O consumes the policy a composition root accepted, so this
/// fixture is the in-crate root: it accepts one budget every such test
/// agrees on — acceptances are idempotent for equal counts, and cargo
/// runs this module's tests in parallel against the one process-global
/// owner, so a test requesting a different count would conflict by
/// design. The label is the interim call-site one: a test accepting a
/// fixed count is exactly that. The runtime itself is built lazily by the
/// acquisition, sized by the accepted policy.
#[cfg(test)]
pub(crate) fn ensure_test_storage_runtime() -> &'static tokio::runtime::Runtime {
    configure_storage_policy(&StorageWorkers::from_call_site(2).expect("positive test budget"))
        .expect("in-crate tests share one accepted storage policy");
    storage_runtime().expect("lazily built from the accepted policy")
}

#[cfg(test)]
mod tests {
    use super::local::LocalStorageBackend;
    use super::*;
    use std::fs;

    /// The whole point of the default `read_range` implementation is that a
    /// backend which does not override it still returns exactly the same bytes as
    /// one that does. If these ever diverge, a VCF read over one backend would
    /// decode different variants than over another.
    #[test]
    fn read_range_default_and_local_override_agree() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("payload.bin");
        let data: Vec<u8> = (0..=255u8).cycle().take(5000).collect();
        fs::write(&path, &data).unwrap();
        let path_str = path.to_str().unwrap();

        // InMemoryStorageBackend does not override read_range, so it exercises
        // the trait default; LocalStorageBackend exercises the seek override.
        let in_memory = crate::in_memory::InMemoryStorageBackend::new();
        in_memory.write_file(path_str, data.clone()).unwrap();
        let local = LocalStorageBackend::new();

        for (offset, len) in [(0u64, 1usize), (0, 5000), (1, 4999), (2500, 100), (4999, 1)] {
            let via_default = in_memory.read_range(path_str, offset, len).unwrap();
            let via_override = local.read_range(path_str, offset, len).unwrap();
            let expected = &data[offset as usize..offset as usize + len];
            assert_eq!(via_default, expected, "default impl at {offset}+{len}");
            assert_eq!(via_override, expected, "local override at {offset}+{len}");
        }
    }

    /// Short-read semantics are load-bearing: a reader adapter treats a short
    /// result as end-of-file. Erroring instead, or padding with zeros, would
    /// either abort a legitimate read or silently corrupt the tail.
    #[test]
    fn read_range_past_end_returns_short_read_not_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("small.bin");
        fs::write(&path, b"0123456789").unwrap();
        let path_str = path.to_str().unwrap();

        let in_memory = crate::in_memory::InMemoryStorageBackend::new();
        in_memory
            .write_file(path_str, b"0123456789".to_vec())
            .unwrap();
        let local = LocalStorageBackend::new();

        for backend in [
            &in_memory as &dyn StorageBackend,
            &local as &dyn StorageBackend,
        ] {
            // Straddling the end truncates to what exists.
            assert_eq!(
                backend.read_range(path_str, 8, 100).unwrap(),
                b"89".to_vec()
            );
            // Exactly at the end, and past it, are both empty rather than errors.
            assert!(backend.read_range(path_str, 10, 5).unwrap().is_empty());
            assert!(backend.read_range(path_str, 999, 5).unwrap().is_empty());
            // A zero-length request never touches the object.
            assert!(backend.read_range(path_str, 0, 0).unwrap().is_empty());
        }
    }

    #[test]
    fn file_size_agrees_across_default_and_override() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sized.bin");
        fs::write(&path, vec![7u8; 1234]).unwrap();
        let path_str = path.to_str().unwrap();

        let in_memory = crate::in_memory::InMemoryStorageBackend::new();
        in_memory.write_file(path_str, vec![7u8; 1234]).unwrap();

        assert_eq!(
            LocalStorageBackend::new().file_size(path_str).unwrap(),
            1234
        );
        assert_eq!(in_memory.file_size(path_str).unwrap(), 1234);
    }
}
