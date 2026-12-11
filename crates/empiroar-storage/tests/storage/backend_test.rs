//! Tests for StorageBackend implementations.
//!
//! Tests LocalStorageBackend and ObjectStoreBackend via InMemory mock.

use empiroar_storage::{
    configure_storage_policy, create_storage_backend, file_exists, path_is_directory,
    ConditionalWriteError, InMemoryStorageBackend, LocalStorageBackend, ObjectStoreBackend,
    StorageBackend, StorageWorkers,
};
use futures::stream::BoxStream;
use futures::StreamExt;
use object_store::memory::InMemory;
use object_store::path::Path as ObjectPath;
use object_store::{
    CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    Result as ObjectStoreResult,
};
use std::fmt::{Display, Formatter};
use std::ops::Range;
use std::sync::Arc;
use std::sync::Mutex;
use tempfile::TempDir;

// Helper to create an in-memory storage backend for testing
fn create_mock_storage() -> Arc<dyn StorageBackend> {
    ensure_storage_runtime();
    let store = Arc::new(InMemory::new());
    Arc::new(ObjectStoreBackend::over_store(store, "gs://bucket").unwrap())
}

fn create_mock_storage_with_prefix(prefix: &str) -> Arc<dyn StorageBackend> {
    ensure_storage_runtime();
    let store = Arc::new(InMemory::new());
    Arc::new(ObjectStoreBackend::over_store(store, &format!("gs://bucket/{prefix}")).unwrap())
}

/// Accept the shared storage policy for this test binary (the test root).
///
/// Remote I/O consumes the policy a composition root accepted, and this
/// binary's object-store backends drive remote-shaped I/O against
/// in-memory stores. Every test in this file accepts the same one —
/// acceptances are idempotent for equal counts, and cargo runs this
/// binary's tests in parallel against the one process-global owner, so a
/// differing count would conflict by design. The runtime itself is built
/// lazily by the first acquisition, sized by the accepted policy.
fn ensure_storage_runtime() {
    configure_storage_policy(&StorageWorkers::from_call_site(2).expect("positive test policy"))
        .expect("this test binary shares one accepted storage policy");
}

#[test]
fn free_probes_route_local_paths_through_the_fail_closed_backend() {
    let temp = TempDir::new().unwrap();
    let file = temp.path().join("prune.in");
    std::fs::write(&file, b"chr1:1:A:T\n").unwrap();
    let file = file.to_str().unwrap();
    let dir = temp.path().to_str().unwrap();
    let missing = temp.path().join("missing");
    let missing = missing.to_str().unwrap();

    assert!(file_exists(file).unwrap());
    assert!(!path_is_directory(file).unwrap());
    assert!(
        !file_exists(dir).unwrap(),
        "a directory is not a file, as documented"
    );
    assert!(path_is_directory(dir).unwrap());
    assert!(!file_exists(missing).unwrap());
    assert!(!path_is_directory(missing).unwrap());

    // The kind survives the message rewrap, so a caller can tell an invalid
    // filename from a real probe failure.
    let under_file = format!("{file}/child");
    let too_long = temp.path().join("x".repeat(512));
    for (path, kind) in [
        (under_file.as_str(), std::io::ErrorKind::NotADirectory),
        (
            too_long.to_str().unwrap(),
            std::io::ErrorKind::InvalidFilename,
        ),
    ] {
        let err =
            file_exists(path).expect_err("file_exists must not read a stat failure as absent");
        assert!(err.to_string().contains("failed to stat"), "{path}: {err}");
        assert_eq!(err.kind(), kind, "{path}");
        let err = path_is_directory(path)
            .expect_err("path_is_directory must not read a stat failure as absent");
        assert!(err.to_string().contains("failed to stat"), "{path}: {err}");
        assert_eq!(err.kind(), kind, "{path}");
    }
}

#[test]
fn local_remove_file_is_exact_and_preserves_siblings() {
    let temp = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();
    let target = temp.path().join("data.parquet");
    let sibling = temp.path().join("data.parquet.backup");
    storage
        .write_file(target.to_str().unwrap(), vec![1])
        .unwrap();
    storage
        .write_file(sibling.to_str().unwrap(), vec![2])
        .unwrap();

    storage.remove_file(target.to_str().unwrap()).unwrap();

    assert!(!target.exists());
    assert_eq!(std::fs::read(sibling).unwrap(), vec![2]);
}

#[test]
fn in_memory_remove_file_is_exact_and_preserves_siblings() {
    let storage = InMemoryStorageBackend::new();
    storage.write_file("out/data.parquet", vec![1]).unwrap();
    storage
        .write_file("out/data.parquet.backup", vec![2])
        .unwrap();

    storage.remove_file("out/data.parquet").unwrap();

    assert!(!storage.file_exists("out/data.parquet").unwrap());
    assert_eq!(
        storage.read_file("out/data.parquet.backup").unwrap(),
        vec![2]
    );
}

#[test]
fn object_store_remove_file_is_exact_and_preserves_siblings() {
    let storage = create_mock_storage();
    storage.write_file("out/data.parquet", vec![1]).unwrap();
    storage
        .write_file("out/data.parquet.backup", vec![2])
        .unwrap();

    storage.remove_file("out/data.parquet").unwrap();

    assert!(!storage.file_exists("out/data.parquet").unwrap());
    assert_eq!(
        storage.read_file("out/data.parquet.backup").unwrap(),
        vec![2]
    );
}

#[derive(Debug)]
struct FailSecondRangeOnceStore {
    inner: Arc<InMemory>,
    // (all observed bounded ranges, already_failed_second_range)
    state: Mutex<(Vec<Range<u64>>, bool)>,
}

impl FailSecondRangeOnceStore {
    fn new(inner: Arc<InMemory>) -> Self {
        Self {
            inner,
            state: Mutex::new((Vec::new(), false)),
        }
    }

    fn observed_ranges(&self) -> Vec<Range<u64>> {
        let guard = self.state.lock().expect("state lock poisoned");
        guard.0.clone()
    }
}

impl Display for FailSecondRangeOnceStore {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "FailSecondRangeOnceStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for FailSecondRangeOnceStore {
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
        options: GetOptions,
    ) -> ObjectStoreResult<GetResult> {
        if let Some(GetRange::Bounded(range)) = options.range.clone() {
            let mut guard = self.state.lock().expect("state lock poisoned");
            guard.0.push(range.clone());

            // Default resumable chunk is 8MiB. Fail once on the second chunk.
            let second_chunk_start = 8 * 1024 * 1024;
            if range.start == second_chunk_start && !guard.1 {
                guard.1 = true;
                return Err(object_store::Error::Generic {
                    store: "test",
                    source: Box::new(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "simulated transient timeout during second range",
                    )),
                });
            }
        }
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, ObjectStoreResult<ObjectPath>>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
        self.inner.list(prefix)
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

/// Records every multipart part so the upload's memory bound is observable
/// rather than asserted in prose.
#[derive(Debug)]
struct RecordingMultipartStore {
    inner: Arc<InMemory>,
    parts: Arc<Mutex<Vec<usize>>>,
    multipart_uploads: Arc<Mutex<usize>>,
    whole_puts: Arc<Mutex<usize>>,
}

impl RecordingMultipartStore {
    fn new() -> Self {
        Self {
            inner: Arc::new(InMemory::new()),
            parts: Arc::new(Mutex::new(Vec::new())),
            multipart_uploads: Arc::new(Mutex::new(0)),
            whole_puts: Arc::new(Mutex::new(0)),
        }
    }

    fn part_sizes(&self) -> Vec<usize> {
        self.parts.lock().expect("parts lock poisoned").clone()
    }

    fn multipart_count(&self) -> usize {
        *self
            .multipart_uploads
            .lock()
            .expect("multipart lock poisoned")
    }

    fn whole_put_count(&self) -> usize {
        *self.whole_puts.lock().expect("puts lock poisoned")
    }
}

impl Display for RecordingMultipartStore {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "RecordingMultipartStore")
    }
}

#[derive(Debug)]
struct RecordingUpload {
    inner: Box<dyn MultipartUpload>,
    parts: Arc<Mutex<Vec<usize>>>,
}

#[async_trait::async_trait]
impl MultipartUpload for RecordingUpload {
    fn put_part(&mut self, data: PutPayload) -> object_store::UploadPart {
        self.parts
            .lock()
            .expect("parts lock poisoned")
            .push(data.content_length());
        self.inner.put_part(data)
    }

    async fn complete(&mut self) -> ObjectStoreResult<PutResult> {
        self.inner.complete().await
    }

    async fn abort(&mut self) -> ObjectStoreResult<()> {
        self.inner.abort().await
    }
}

#[async_trait::async_trait]
impl ObjectStore for RecordingMultipartStore {
    async fn put_opts(
        &self,
        location: &ObjectPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> ObjectStoreResult<PutResult> {
        *self.whole_puts.lock().expect("puts lock poisoned") += 1;
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjectPath,
        opts: PutMultipartOptions,
    ) -> ObjectStoreResult<Box<dyn MultipartUpload>> {
        *self
            .multipart_uploads
            .lock()
            .expect("multipart lock poisoned") += 1;
        let inner = self.inner.put_multipart_opts(location, opts).await?;
        Ok(Box::new(RecordingUpload {
            inner,
            parts: Arc::clone(&self.parts),
        }))
    }

    async fn get_opts(
        &self,
        location: &ObjectPath,
        options: GetOptions,
    ) -> ObjectStoreResult<GetResult> {
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, ObjectStoreResult<ObjectPath>>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
        self.inner.list(prefix)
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

/// Returns `PermissionDenied` from `put_multipart_opts`, matching the GCS XML
/// `POST ?uploads=` 403 that AoU pet accounts observe.
#[derive(Debug)]
struct DenyMultipartStore {
    inner: Arc<InMemory>,
}

impl DenyMultipartStore {
    fn new() -> Self {
        Self {
            inner: Arc::new(InMemory::new()),
        }
    }
}

impl Display for DenyMultipartStore {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "DenyMultipartStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for DenyMultipartStore {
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
        _opts: PutMultipartOptions,
    ) -> ObjectStoreResult<Box<dyn MultipartUpload>> {
        Err(object_store::Error::PermissionDenied {
            path: location.to_string(),
            source: Box::new(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "403 Forbidden: AccessDenied",
            )),
        })
    }

    async fn get_opts(
        &self,
        location: &ObjectPath,
        options: GetOptions,
    ) -> ObjectStoreResult<GetResult> {
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, ObjectStoreResult<ObjectPath>>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
        self.inner.list(prefix)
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

/// The upload must never hold the whole object: parts are capped, so peak
/// memory is a function of the part budget and not of the export size. This is
/// what lets a whole-genome fileset be written to S3 from a machine that could
/// not hold it in RAM.
#[test]
fn a_large_upload_is_split_into_bounded_parts() {
    const PART: usize = 16 * 1024 * 1024;
    ensure_storage_runtime();
    let store = Arc::new(RecordingMultipartStore::new());
    let backend = ObjectStoreBackend::over_store(store.clone(), "s3://bucket").unwrap();

    let temp = TempDir::new().unwrap();
    let source = temp.path().join("big.bin");
    // Two full parts and a short tail, so both the full-part and the
    // final-flush paths are exercised.
    let payload: Vec<u8> = (0..(2 * PART + 1024)).map(|i| (i % 251) as u8).collect();
    std::fs::write(&source, &payload).unwrap();

    backend
        .copy_file_from_local(&source, "out/big.bin")
        .unwrap();

    assert_eq!(
        store.multipart_count(),
        1,
        "an object past the threshold must go through multipart"
    );
    let parts = store.part_sizes();
    assert!(
        parts.iter().all(|size| *size <= PART),
        "no part may exceed the configured size; saw {parts:?}"
    );
    assert_eq!(
        parts.iter().sum::<usize>(),
        payload.len(),
        "every byte must be uploaded exactly once"
    );
    assert_eq!(
        backend.read_file("out/big.bin").unwrap(),
        payload,
        "the reassembled object must be byte-identical to the source"
    );
}

/// Under the old single-PUT threshold the upload is one short part. The
/// caller of `copy_file_from_local` does not build a `Vec` of the file.
#[test]
fn a_small_upload_is_one_short_part() {
    ensure_storage_runtime();
    let store = Arc::new(RecordingMultipartStore::new());
    let backend = ObjectStoreBackend::over_store(store.clone(), "s3://bucket").unwrap();

    let temp = TempDir::new().unwrap();
    let source = temp.path().join("small.bin");
    std::fs::write(&source, vec![9u8; 4096]).unwrap();

    backend
        .copy_file_from_local(&source, "out/small.bin")
        .unwrap();

    assert_eq!(store.multipart_count(), 1);
    assert_eq!(store.whole_put_count(), 0);
    assert_eq!(store.part_sizes(), vec![4096]);
    assert_eq!(backend.read_file("out/small.bin").unwrap(), vec![9u8; 4096]);
}

/// `over_store` labels an InMemory store `gs://` and must keep `put_multipart`.
/// Branching on the URI scheme alone would send this path at the XML host.
#[test]
fn over_store_labeled_gs_still_uses_put_multipart() {
    ensure_storage_runtime();
    let store = Arc::new(RecordingMultipartStore::new());
    let backend = ObjectStoreBackend::over_store(store.clone(), "gs://bucket").unwrap();

    let temp = TempDir::new().unwrap();
    let source = temp.path().join("small.bin");
    std::fs::write(&source, vec![7u8; 2048]).unwrap();

    backend
        .copy_file_from_local(&source, "out/small.bin")
        .unwrap();

    assert_eq!(store.multipart_count(), 1);
    assert_eq!(store.whole_put_count(), 0);
    assert_eq!(store.part_sizes(), vec![2048]);
}

/// A `put_multipart` 403 must name the missing GCS permission, the object key,
/// and that the call was the XML `POST ?uploads=` initiate — not a generic
/// privileges error that operators cannot act on.
#[test]
fn put_multipart_permission_denied_names_the_missing_permission() {
    ensure_storage_runtime();
    let store = Arc::new(DenyMultipartStore::new());
    let backend = ObjectStoreBackend::over_store(store, "s3://bucket").unwrap();

    let temp = TempDir::new().unwrap();
    let source = temp.path().join("run.log");
    std::fs::write(&source, b"log-bytes").unwrap();

    let err = backend
        .copy_file_from_local(&source, "logs/gwas_run__id.log")
        .expect_err("multipart denial must surface");
    let msg = err.to_string();
    assert!(
        msg.contains("storage.multipartUploads.create"),
        "missing permission name: {msg}"
    );
    assert!(
        msg.contains("logs/gwas_run__id.log"),
        "missing object key: {msg}"
    );
    assert!(
        msg.contains("object_store::put_multipart (XML POST ?uploads=)"),
        "missing initiate identity: {msg}"
    );
}

/// A file larger than the old single-buffer threshold must be uploaded in
/// parts no bigger than the chunk the test asks for. The caller does not
/// pass a `Vec` of the file.
#[test]
fn copy_file_from_local_bounds_the_part_buffer() {
    const CHUNK: usize = 64 * 1024;
    // `upload_local_file` resolves the runtime through `storage_runtime()?`,
    // so the part-buffer contract needs the owner installed even when the
    // test runs in isolation: without this the outcome depended on a sibling
    // test having installed it first (order-dependent under the harness).
    ensure_storage_runtime();
    let store = Arc::new(RecordingMultipartStore::new());
    let backend = ObjectStoreBackend::over_store(store.clone(), "s3://bucket").unwrap();

    let temp = TempDir::new().unwrap();
    let source = temp.path().join("chunked.bin");
    let payload: Vec<u8> = (0..(3 * CHUNK + 100)).map(|i| (i % 251) as u8).collect();
    std::fs::write(&source, &payload).unwrap();

    backend
        .upload_local_file(&source, "out/chunked.bin", payload.len() as u64, CHUNK, 1)
        .unwrap();

    let parts = store.part_sizes();
    assert!(
        parts.len() > 1,
        "a file past the chunk must be more than one part: {parts:?}"
    );
    assert!(
        parts.iter().all(|size| *size <= CHUNK),
        "no part may exceed the chunk; saw {parts:?}"
    );
    assert_eq!(parts.iter().sum::<usize>(), payload.len());
    assert_eq!(backend.read_file("out/chunked.bin").unwrap(), payload);
}

/// The local override must make the destination appear whole. A copy straight
/// onto the target would leave a truncated file readable for the length of the
/// copy, which for an export is long enough for a concurrent reader to hit.
#[test]
fn a_local_upload_leaves_no_partial_file_behind() {
    let temp = TempDir::new().unwrap();
    let backend = LocalStorageBackend::new();
    let source = temp.path().join("source.bin");
    let target = temp.path().join("dest").join("target.bin");
    std::fs::write(&source, vec![5u8; 1024]).unwrap();

    backend
        .copy_file_from_local(&source, target.to_str().unwrap())
        .unwrap();

    assert_eq!(std::fs::read(&target).unwrap(), vec![5u8; 1024]);
    assert!(source.exists(), "the source must not be consumed");
    let leftovers: Vec<String> = std::fs::read_dir(target.parent().unwrap())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name != "target.bin")
        .collect();
    assert!(
        leftovers.is_empty(),
        "the staging file must be gone: {leftovers:?}"
    );
}

/// A zero-length source is a successful publish of an empty object, not a
/// short copy. The previous target bytes must not remain.
#[test]
fn local_publish_of_an_empty_source_replaces_the_target() {
    let temp = TempDir::new().unwrap();
    let backend = LocalStorageBackend::new();
    let source = temp.path().join("empty.bin");
    let target = temp.path().join("target.bin");
    std::fs::write(&source, b"").unwrap();
    std::fs::write(&target, b"previous").unwrap();

    backend
        .copy_file_from_local(&source, target.to_str().unwrap())
        .unwrap();

    assert_eq!(std::fs::read(&target).unwrap(), b"");
    assert!(
        !publish_sidecar(&target).exists(),
        "the staging file must be gone"
    );
}

/// An existing target is replaced whole. The previous bytes must not remain,
/// and the `.publish` sidecar must not survive the rename.
#[test]
fn local_publish_replaces_an_existing_target_without_a_partial() {
    let temp = TempDir::new().unwrap();
    let backend = LocalStorageBackend::new();
    let source = temp.path().join("source.bin");
    let target = temp.path().join("target.bin");
    let marker = b"old-marker";
    let payload = b"new-payload-bytes";
    std::fs::write(&target, marker).unwrap();
    std::fs::write(&source, payload).unwrap();

    backend
        .copy_file_from_local(&source, target.to_str().unwrap())
        .unwrap();

    assert_eq!(std::fs::read(&target).unwrap(), payload);
    assert_ne!(std::fs::read(&target).unwrap(), marker);
    assert!(source.exists(), "the source must not be consumed");
    assert!(
        !publish_sidecar(&target).exists(),
        "the staging file must be gone after a successful rename"
    );
}

/// Rename of the sidecar onto a directory fails. The error path must remove
/// the sidecar so a later retry does not inherit a partial publish.
#[test]
fn local_publish_removes_the_sidecar_when_rename_fails() {
    let temp = TempDir::new().unwrap();
    let backend = LocalStorageBackend::new();
    let source = temp.path().join("source.bin");
    let destination = temp.path().join("target-dir");
    std::fs::write(&source, b"payload").unwrap();
    std::fs::create_dir(&destination).unwrap();

    let err = backend
        .copy_file_from_local(&source, destination.to_str().unwrap())
        .expect_err("renaming a file onto a directory must fail");
    let message = err.to_string();
    assert!(
        message.contains("Is a directory") || message.contains("directory"),
        "unexpected rename error: {message}"
    );
    assert!(
        !publish_sidecar(&destination).exists(),
        "a failed rename must remove the sidecar"
    );
    assert!(destination.is_dir(), "the existing directory must stay");
    assert!(source.exists(), "the source must not be consumed");
}

fn publish_sidecar(target: &std::path::Path) -> std::path::PathBuf {
    let name = target.file_name().unwrap().to_string_lossy();
    target.parent().unwrap().join(format!(".{name}.publish"))
}

/// Mode `File::create` applies in this process, recorded from a sibling of the
/// destination rather than from umask. Publish and download must match that
/// mode, not the source mode `fs::copy` would `fchmod` onto the destination.
#[cfg(unix)]
fn assert_copy_matches_create_mode_not_source(
    source: &std::path::Path,
    target: &std::path::Path,
    payload: &[u8],
) {
    use std::os::unix::fs::PermissionsExt;

    let probe = target.with_file_name(format!(
        "{}.create-probe",
        target.file_name().unwrap().to_string_lossy()
    ));
    let probe_file = std::fs::File::create(&probe).unwrap();
    probe_file.sync_all().unwrap();
    drop(probe_file);
    let created_mode = std::fs::metadata(&probe).unwrap().permissions().mode() & 0o777;
    let source_mode = std::fs::metadata(source).unwrap().permissions().mode() & 0o777;
    let target_mode = std::fs::metadata(target).unwrap().permissions().mode() & 0o777;

    assert_ne!(
        source_mode, created_mode,
        "the source mode must be one File::create cannot produce, or this test does not lock the regression"
    );
    assert_eq!(
        target_mode, created_mode,
        "copy must leave the destination at the File::create mode, not fchmod it"
    );
    assert_ne!(
        target_mode, source_mode,
        "copy must not preserve the source mode"
    );
    assert_eq!(std::fs::read(target).unwrap(), payload);
    let _ = std::fs::remove_file(probe);
}

#[cfg(unix)]
#[test]
fn local_publish_does_not_preserve_source_mode() {
    use std::os::unix::fs::PermissionsExt;

    let temp = TempDir::new().unwrap();
    let backend = LocalStorageBackend::new();
    let source = temp.path().join("source.bin");
    let target = temp.path().join("nested").join("target.bin");
    let payload = b"mode-independent-payload";
    std::fs::write(&source, payload).unwrap();
    let mut permissions = std::fs::metadata(&source).unwrap().permissions();
    // `0o707` is outside every umask mask of `0o666`, so `File::create` cannot
    // land on it. `0o600` can, and then the old `fchmod` path and this path
    // would look the same.
    permissions.set_mode(0o707);
    std::fs::set_permissions(&source, permissions).unwrap();

    backend
        .copy_file_from_local(&source, target.to_str().unwrap())
        .unwrap();

    assert_copy_matches_create_mode_not_source(&source, &target, payload);
    assert!(source.exists(), "the source must not be consumed");
    assert!(
        !publish_sidecar(&target).exists(),
        "the staging file must be gone"
    );
}

#[cfg(unix)]
#[test]
fn local_copy_to_local_does_not_preserve_source_mode() {
    use std::os::unix::fs::PermissionsExt;

    let temp = TempDir::new().unwrap();
    let backend = LocalStorageBackend::new();
    let source = temp.path().join("source.bin");
    let destination = temp.path().join("nested").join("copied.bin");
    let payload = b"download-bytes";
    std::fs::write(&source, payload).unwrap();
    let mut permissions = std::fs::metadata(&source).unwrap().permissions();
    permissions.set_mode(0o707);
    std::fs::set_permissions(&source, permissions).unwrap();

    backend
        .copy_file_to_local(&source.to_string_lossy(), &destination)
        .unwrap();

    assert_copy_matches_create_mode_not_source(&source, &destination, payload);
    assert!(source.exists(), "the source must not be consumed");
}

/// The default trait implementation and the overrides must agree, or a format
/// would land different bytes depending on where it was written.
#[test]
fn the_default_upload_and_the_overrides_agree() {
    let temp = TempDir::new().unwrap();
    let source = temp.path().join("payload.bin");
    let payload: Vec<u8> = (0..5000u32).map(|i| (i % 256) as u8).collect();
    std::fs::write(&source, &payload).unwrap();

    // InMemoryStorageBackend does not override the method, so it exercises the
    // trait default.
    let in_memory = InMemoryStorageBackend::new();
    in_memory
        .copy_file_from_local(&source, "out/payload.bin")
        .unwrap();
    assert_eq!(in_memory.read_file("out/payload.bin").unwrap(), payload);

    let object_store = create_mock_storage();
    object_store
        .copy_file_from_local(&source, "out/payload.bin")
        .unwrap();
    assert_eq!(object_store.read_file("out/payload.bin").unwrap(), payload);

    let local = LocalStorageBackend::new();
    let target = temp.path().join("copied.bin");
    local
        .copy_file_from_local(&source, target.to_str().unwrap())
        .unwrap();
    assert_eq!(std::fs::read(&target).unwrap(), payload);
}

include!("backend_test/local.rs");
include!("backend_test/object_store.rs");
include!("backend_test/path_and_uri.rs");
include!("backend_test/conditional_write.rs");
