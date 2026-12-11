//! Object-store [`StorageBackend`](super::StorageBackend) for `gs://` and `s3://`.

use super::retry::{
    block_on_probe, run_with_retry, wrap_put_multipart_error, MultipartConfig, RangeCopyConfig,
    RetryPolicy,
};
use super::{cas_storage_err, storage_runtime, StorageBackend, COPY_CHUNK_BYTES};
use crate::conditional::{ConditionalWriteError, ObjectVersion, VersionedRead};
use crate::gcs_resumable::GcsResumableClient;
use crate::s3_io_profiling::{phases as s3_phases, S3IoProfiler};
use crate::scheme::{is_remote, parse_remote, RemoteLocation, Scheme};
use crate::store_factory::{
    build_google_cloud_storage, build_object_store, default_client_options,
};
use futures::StreamExt;
use log::{debug, info};
use object_store::path::Path as ObjectPath;
use object_store::ObjectStore;
use object_store::ObjectStoreExt;
use std::error::Error;
use std::fs;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

/// GCS implementation of StorageBackend using object_store.
///
/// This implementation uses the object_store crate for GCS operations,
/// with a shared tokio runtime for async operations.
pub struct ObjectStoreBackend {
    store: Arc<dyn ObjectStore>,
    /// The `scheme://bucket/prefix` this backend was built for. `store` is
    /// scoped to `location.bucket`; `location.prefix` roots scheme-less keys.
    location: RemoteLocation,
    /// Present only when this backend cloned a GCS credential provider at
    /// construction. `over_store` leaves this `None` even if `location` is
    /// `gs://`, so an InMemory stand-in never hits the XML host.
    gcs_resumable: Option<GcsResumableClient>,
}

impl ObjectStoreBackend {
    /// Create a backend over `store`, which must be scoped to
    /// `location.bucket`.
    ///
    /// The store is passed through [`S3IoProfiler::observe`] so that every HEAD,
    /// LIST and whole-object read this backend issues is accounted for. This is
    /// the only layer that sees them: the LISTs the read path issues (output
    /// partition scans, conditional-loci discovery) all reach the object store
    /// from here, so instrumenting anything above this crate would count GETs and
    /// never a LIST. A no-op returning the same `Arc` unless `s3-io-profiling` is
    /// enabled.
    pub(super) fn new(store: Arc<dyn ObjectStore>, location: RemoteLocation) -> Self {
        Self::with_gcs_resumable(store, location, None)
    }

    fn with_gcs_resumable(
        store: Arc<dyn ObjectStore>,
        location: RemoteLocation,
        gcs_resumable: Option<GcsResumableClient>,
    ) -> Self {
        Self {
            store: S3IoProfiler::global().observe(store, s3_phases::STORAGE_BACKEND),
            location,
            gcs_resumable,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_gcs_resumable_for_test(
        root: &str,
        store: Arc<dyn ObjectStore>,
        client: GcsResumableClient,
    ) -> Self {
        let location = parse_remote(root).expect("test root must be gs:// or s3://");
        Self::with_gcs_resumable(store, location, Some(client))
    }

    #[cfg(test)]
    pub(crate) fn gcs_xml_host(&self) -> Option<&str> {
        self.gcs_resumable
            .as_ref()
            .map(GcsResumableClient::xml_host)
    }

    /// A backend rooted at `root` (`gs://bucket/prefix` or `s3://...`) over
    /// `store`, which stands in for that bucket.
    #[cfg(feature = "test-util")]
    pub fn over_store(
        store: Arc<dyn ObjectStore>,
        root: &str,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let location =
            parse_remote(root).ok_or_else(|| format!("not a gs:// or s3:// root: {root}"))?;
        Ok(Self::new(store, location))
    }

    /// Create from a remote object-store path (`gs://bucket/prefix` or
    /// `s3://bucket/prefix`).
    ///
    /// GCS builds the concrete client so the credential provider can be cloned
    /// before the store is type-erased. S3 still goes through
    /// [`build_object_store`]. Both share the same per-scheme credential policy.
    pub fn from_remote_path(remote_path: &str) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let location = parse_remote(remote_path).ok_or_else(|| {
            format!("Invalid remote path, must start with gs:// or s3://: {remote_path}")
        })?;

        debug!(
            "Creating {} storage backend: bucket='{}', prefix='{}'",
            location.scheme.uri_prefix(),
            location.bucket,
            location.prefix
        );

        if location.scheme == Scheme::Gcs {
            let gcs = build_google_cloud_storage(&location, default_client_options())?;
            let credentials = gcs.credentials().clone();
            debug!(
                "Object-store client initialized for bucket '{}'",
                location.bucket
            );
            return Ok(Self::with_gcs_resumable(
                Arc::new(gcs),
                location,
                Some(GcsResumableClient::new(credentials)?),
            ));
        }

        let store = build_object_store(&location, default_client_options())?;
        debug!(
            "Object-store client initialized for bucket '{}'",
            location.bucket
        );

        Ok(Self::new(store, location))
    }

    /// The object key `path` addresses.
    ///
    /// A `gs://` / `s3://` URI names its exact key in this backend's bucket,
    /// whatever the prefix: the fileset, sidecar and glob callers address
    /// siblings of the root, so no containment is enforced here (a recursive
    /// delete adds it, see [`Self::owned_dir`]). A URI for another
    /// scheme or bucket is an error, because `store` cannot reach it. A
    /// scheme-less key is joined under the prefix unless it already starts
    /// with it.
    fn to_object_path(&self, path: &str) -> Result<ObjectPath, Box<dyn Error + Send + Sync>> {
        if is_remote(path) {
            return match self.location.key_of(path) {
                Some(key) => Ok(ObjectPath::from(key)),
                None => Err(format!(
                    "object-store backend rooted at '{}' cannot address '{path}': \
                     a full URI must name the backend's scheme and bucket",
                    self.location
                )
                .into()),
            };
        }
        let prefix = self.location.prefix.as_str();
        Ok(if prefix.is_empty() || path.starts_with(prefix) {
            ObjectPath::from(path)
        } else if path.is_empty() {
            ObjectPath::from(prefix)
        } else {
            ObjectPath::from(format!("{prefix}/{path}"))
        })
    }

    /// The key of the directory `path` names, refused unless it is the root or
    /// a directory under it on a `/` boundary. Reads and single-key writes may
    /// address siblings of the root (see [`Self::to_object_path`]); a recursive
    /// delete may not, because a bucket URI (`gs://b`), a sibling, or a string
    /// extension of the prefix would reach objects this backend does not own.
    /// A bucket-rooted backend owns the whole bucket.
    fn owned_dir(&self, path: &str) -> Result<ObjectPath, Box<dyn Error + Send + Sync>> {
        let dir = self.to_object_path(path)?;
        if dir.prefix_matches(&ObjectPath::from(self.location.prefix.as_str())) {
            return Ok(dir);
        }
        Err(format!(
            "object-store backend rooted at '{}' refuses to remove '{path}': \
             a recursive delete must target the root or a directory under it",
            self.location
        )
        .into())
    }

    /// Stream `source_path` in `part_bytes` slices.
    ///
    /// `part_bytes` is the peak buffer. A failed upload is aborted rather than
    /// left behind: S3 and GCS keep the parts of an incomplete multipart upload
    /// and bill for them until a lifecycle rule reaps them, and dropping the
    /// handle does not clean up on either store. Production uses
    /// [`COPY_CHUNK_BYTES`] under the multipart threshold and
    /// [`MultipartConfig::part_bytes`] above it.
    pub fn upload_local_file(
        &self,
        source_path: &Path,
        destination_path: &str,
        size: u64,
        part_bytes: usize,
        max_in_flight: usize,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        use object_store::WriteMultipart;
        use tokio::io::AsyncReadExt;

        let obj_path = self.to_object_path(destination_path)?;
        let part_bytes = part_bytes.max(1);
        let source = source_path.to_path_buf();
        info!(
            "Starting multipart upload: '{}' ({} bytes) -> '{}' [part={} in_flight={}]",
            source.display(),
            size,
            destination_path,
            part_bytes,
            max_in_flight
        );

        storage_runtime()?.block_on(async move {
            let upload = self
                .store
                .put_multipart(&obj_path)
                .await
                .map_err(|err| wrap_put_multipart_error(err, obj_path.as_ref()))?;
            let mut writer = WriteMultipart::new_with_chunk_size(upload, part_bytes);
            let mut file = tokio::fs::File::open(&source).await?;
            let mut buffer = vec![0u8; part_bytes];

            let outcome = async {
                loop {
                    let mut filled = 0usize;
                    // `read` may return short mid-file, so fill the part before
                    // handing it over; otherwise every short read would become
                    // an undersized part and S3 rejects those.
                    while filled < buffer.len() {
                        match file.read(&mut buffer[filled..]).await? {
                            0 => break,
                            n => filled += n,
                        }
                    }
                    if filled == 0 {
                        return Ok::<(), Box<dyn Error + Send + Sync>>(());
                    }
                    // Backpressure before buffering the next part, not after:
                    // waiting afterwards would already have the part in memory
                    // and the bound would be one part looser than advertised.
                    writer.wait_for_capacity(max_in_flight).await?;
                    writer.put(bytes::Bytes::copy_from_slice(&buffer[..filled]));
                    if filled < buffer.len() {
                        return Ok(());
                    }
                }
            }
            .await;

            if let Err(err) = outcome {
                // Best-effort: the upload already failed, and reporting the
                // abort's own error instead would hide the cause.
                let _ = writer.abort().await;
                return Err(err);
            }

            writer.finish().await?;
            info!(
                "Completed multipart upload: '{}' -> '{}'",
                source.display(),
                destination_path
            );
            Ok(())
        })
    }
}

#[path = "listing.rs"]
mod listing;

/// GCS reliability behavior.
///
/// Staged copies ([`RetryPolicy::copy`]):
/// - retries transient transport failures up to 3 attempts
/// - exponential backoff from 0.5s
/// - resumable range copy for objects >= 64 MiB
/// - resumable chunk size 8 MiB
///
/// Single idempotent requests — `put`, whole-object `get`, and metadata probes
/// ([`RetryPolicy::object_store`]):
/// - retries transient transport failures *and* spurious auth rejections up to
///   4 attempts
/// - exponential backoff from 0.25s
impl StorageBackend for ObjectStoreBackend {
    fn exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        let obj_path = self.to_object_path(path)?;

        block_on_probe(|| async {
            // Try to get metadata for the exact path
            match self.store.head(&obj_path).await {
                Ok(_) => Ok(true),
                Err(object_store::Error::NotFound { .. }) => {
                    // Not a file, check if it's a "directory" (has objects with this prefix).
                    // A list error is not an empty prefix: callers would then treat the
                    // prefix as a single object and copy a key that does not exist.
                    let prefix =
                        ObjectPath::from(format!("{}/", obj_path.as_ref().trim_end_matches('/')));
                    let mut list = self.store.list(Some(&prefix));
                    match list.next().await {
                        Some(Ok(_)) => Ok(true),
                        Some(Err(error)) => Err(Box::new(error) as Box<dyn Error + Send + Sync>),
                        None => Ok(false),
                    }
                }
                Err(e) => Err(Box::new(e) as Box<dyn Error + Send + Sync>),
            }
        })
    }

    fn list_directory(&self, path: &str) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
        let obj_path = self.to_object_path(path)?;
        let prefix_str = format!("{}/", obj_path.as_ref().trim_end_matches('/'));
        let prefix = ObjectPath::from(prefix_str.as_str());

        let names = block_on_probe(|| async {
            let result = self.store.list_with_delimiter(Some(&prefix)).await?;
            let mut names = Vec::new();
            listing::collect_immediate_children(&result, prefix.as_ref(), &mut names);
            Ok(names)
        })?;
        Ok(names)
    }

    fn is_directory(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        let obj_path = self.to_object_path(path)?;
        let prefix = ObjectPath::from(format!("{}/", obj_path.as_ref().trim_end_matches('/')));

        block_on_probe(|| async {
            let mut list = self.store.list(Some(&prefix));
            match list.next().await {
                Some(Ok(_)) => Ok(true),
                Some(Err(error)) => Err(Box::new(error) as Box<dyn Error + Send + Sync>),
                None => Ok(false),
            }
        })
    }

    fn create_dir_all(&self, _path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
        // No-op for object stores - directories are implicit
        Ok(())
    }

    fn remove_dir_all(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
        let obj_path = self.owned_dir(path)?;
        let prefix = ObjectPath::from(format!("{}/", obj_path.as_ref().trim_end_matches('/')));

        storage_runtime()?.block_on(async {
            // List all objects with this prefix
            let mut list = self.store.list(Some(&prefix));
            let mut paths_to_delete = Vec::new();

            while let Some(result) = list.next().await {
                match result {
                    Ok(meta) => paths_to_delete.push(meta.location),
                    Err(e) => return Err(Box::new(e) as Box<dyn Error + Send + Sync>),
                }
            }

            // Delete all found objects
            for path in paths_to_delete {
                debug!("Deleting object: {}", path);
                self.store.delete(&path).await?;
            }

            Ok(())
        })
    }

    fn remove_file(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
        let obj_path = self.to_object_path(path)?;
        storage_runtime()?.block_on(async {
            self.store
                .delete(&obj_path)
                .await
                .map_err(|error| Box::new(error) as Box<dyn Error + Send + Sync>)
        })
    }

    fn supports_exact_file_removal(&self) -> bool {
        true
    }

    fn write_file(&self, path: &str, data: Vec<u8>) -> Result<(), Box<dyn Error + Send + Sync>> {
        let obj_path = self.to_object_path(path)?;
        let payload = bytes::Bytes::from(data);

        // Same policy as the metadata probes: a full-object `put` is idempotent,
        // so transient transport and auth failures are both worth repeating.
        storage_runtime()?.block_on(run_with_retry(RetryPolicy::object_store(), || async {
            self.store
                .put(&obj_path, payload.clone().into())
                .await
                .map(|_| ())
                .map_err(|e| Box::new(e) as Box<dyn Error + Send + Sync>)
        }))
    }

    fn read_file(&self, path: &str) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
        let obj_path = self.to_object_path(path)?;

        // Whole-object read, so re-reading on a transient failure is safe. Unlike
        // `copy_file_to_local` there is no partial file to unwind.
        block_on_probe(|| async {
            let result = self.store.get(&obj_path).await?;
            let bytes = result.bytes().await?;
            Ok(bytes.to_vec())
        })
    }

    fn read_range(
        &self,
        path: &str,
        offset: u64,
        len: usize,
    ) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let obj_path = self.to_object_path(path)?;
        let retry_cfg = RetryPolicy::copy();
        let requested: Range<u64> = offset..offset.saturating_add(len as u64);

        storage_runtime()?.block_on(async {
            // Fast path: one ranged GET and no HEAD. This is called once per
            // decoded block on the ingest hot path, so an extra metadata round
            // trip per call would double read latency. Callers bound their
            // requests with `file_size`, so the clamping path below is cold.
            let first = run_with_retry(retry_cfg, || async {
                self.store
                    .get_range(&obj_path, requested.clone())
                    .await
                    .map_err(|e| Box::new(e) as Box<dyn Error + Send + Sync>)
            })
            .await;

            let err = match first {
                Ok(bytes) => return Ok(bytes.to_vec()),
                Err(err) => err,
            };

            // Cold path: the request may simply have run past the end of the
            // object, which stores reject rather than truncate. Establish the
            // real size and retry clamped. If HEAD fails, or the range was
            // already in bounds, the original error is the honest one to report.
            let size = match self.store.head(&obj_path).await {
                Ok(meta) => meta.size,
                Err(_) => return Err(err),
            };
            if offset >= size {
                return Ok(Vec::new());
            }
            let clamped: Range<u64> = offset..requested.end.min(size);
            if clamped == requested {
                return Err(err);
            }
            let bytes = run_with_retry(retry_cfg, || async {
                self.store
                    .get_range(&obj_path, clamped.clone())
                    .await
                    .map_err(|e| Box::new(e) as Box<dyn Error + Send + Sync>)
            })
            .await?;
            Ok(bytes.to_vec())
        })
    }

    fn file_size(&self, path: &str) -> Result<u64, Box<dyn Error + Send + Sync>> {
        let obj_path = self.to_object_path(path)?;
        block_on_probe(|| async { Ok(self.store.head(&obj_path).await?.size) })
    }

    fn file_version_tag(&self, path: &str) -> Result<Option<String>, Box<dyn Error + Send + Sync>> {
        let obj_path = self.to_object_path(path)?;
        block_on_probe(|| async {
            let meta = self.store.head(&obj_path).await?;
            // An ETag is the object store's own answer to "did this change", and
            // is strictly better evidence than a timestamp: an overwrite that
            // preserves both size and mtime still changes it.
            Ok(match meta.e_tag {
                Some(tag) => Some(format!("etag:{tag}")),
                None => Some(format!("mtime:{}", meta.last_modified.to_rfc3339())),
            })
        })
    }

    fn copy_file_to_local(
        &self,
        source_path: &str,
        destination_path: &Path,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        use tokio::io::AsyncWriteExt;

        let obj_path = self.to_object_path(source_path)?;
        let destination = destination_path.to_path_buf();
        let retry_cfg = RetryPolicy::copy();
        let range_cfg = RangeCopyConfig::default();

        storage_runtime()?.block_on(async {
            if let Some(parent) = destination.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }

            let meta = self.store.head(&obj_path).await?;
            let object_size = meta.size;
            let use_resumable = object_size >= range_cfg.threshold_bytes as u64;
            const PROGRESS_LOG_INTERVAL_BYTES: u64 = 256 * 1024 * 1024;
            info!(
                "Starting GCS staged copy: '{}' ({} bytes) -> '{}' [mode={}]",
                source_path,
                object_size,
                destination.display(),
                if use_resumable { "resumable-range" } else { "stream" }
            );

            let partial_path = destination.with_extension("partial");
            let _ = tokio::fs::remove_file(&partial_path).await;

            if use_resumable {
                let mut next_progress_log = PROGRESS_LOG_INTERVAL_BYTES;
                let mut output = tokio::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&partial_path)
                    .await?;
                let mut offset: u64 = 0;
                while offset < object_size {
                    let end = (offset + range_cfg.chunk_bytes as u64).min(object_size);
                    let range: Range<u64> = offset..end;
                    let bytes = match run_with_retry(retry_cfg, || async {
                        self.store
                            .get_range(&obj_path, range.clone())
                            .await
                            .map_err(|e| Box::new(e) as Box<dyn Error + Send + Sync>)
                    })
                    .await
                    {
                        Ok(bytes) => bytes,
                        Err(err) => {
                            let _ = tokio::fs::remove_file(&partial_path).await;
                            return Err(err);
                        }
                    };
                    output.write_all(&bytes).await?;
                    offset = end;
                    if offset >= next_progress_log || offset == object_size {
                        let pct = if object_size > 0 {
                            (offset as f64 / object_size as f64) * 100.0
                        } else {
                            100.0
                        };
                        info!(
                            "GCS staged copy progress '{}' -> '{}': {}/{} bytes ({:.1}%)",
                            source_path,
                            destination.display(),
                            offset,
                            object_size,
                            pct
                        );
                        while next_progress_log <= offset {
                            next_progress_log += PROGRESS_LOG_INTERVAL_BYTES;
                        }
                    }
                }
                output.flush().await?;
                output.sync_all().await?;
            } else {
                let stream_result = run_with_retry(retry_cfg, || async {
                    let mut next_progress_log = PROGRESS_LOG_INTERVAL_BYTES;
                    let mut output = tokio::fs::File::create(&partial_path).await?;
                    let result = self.store.get(&obj_path).await;
                    match result {
                        Ok(get_result) => {
                            let mut stream = get_result.into_stream();
                            let mut downloaded_bytes: u64 = 0;
                            while let Some(chunk) = stream.next().await {
                                match chunk {
                                    Ok(bytes) => {
                                        output.write_all(&bytes).await?;
                                        downloaded_bytes += bytes.len() as u64;
                                        if downloaded_bytes >= next_progress_log
                                            || downloaded_bytes == object_size
                                        {
                                            let pct = if object_size > 0 {
                                                (downloaded_bytes as f64 / object_size as f64) * 100.0
                                            } else {
                                                100.0
                                            };
                                            info!(
                                                "GCS staged copy progress '{}' -> '{}': {}/{} bytes ({:.1}%)",
                                                source_path,
                                                destination.display(),
                                                downloaded_bytes,
                                                object_size,
                                                pct
                                            );
                                            while next_progress_log <= downloaded_bytes {
                                                next_progress_log += PROGRESS_LOG_INTERVAL_BYTES;
                                            }
                                        }
                                    }
                                    Err(err) => {
                                        return Err(Box::new(err) as Box<dyn Error + Send + Sync>);
                                    }
                                }
                            }
                            output.flush().await?;
                            output.sync_all().await?;
                            Ok(())
                        }
                        Err(err) => Err(Box::new(err) as Box<dyn Error + Send + Sync>),
                    }
                })
                .await;
                if let Err(err) = stream_result {
                    let _ = tokio::fs::remove_file(&partial_path).await;
                    return Err(err);
                }
            }

            tokio::fs::rename(&partial_path, &destination).await?;
            info!(
                "Completed GCS staged copy: '{}' -> '{}'",
                source_path,
                destination.display()
            );
            Ok(())
        })
    }

    fn copy_file_from_local(
        &self,
        source_path: &Path,
        destination_path: &str,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        if let Some(gcs) = &self.gcs_resumable {
            let obj_path = self.to_object_path(destination_path)?;
            let size = fs::metadata(source_path)?.len();
            return storage_runtime()?.block_on(gcs.upload(
                &self.location.bucket,
                obj_path.as_ref(),
                source_path,
                size,
            ));
        }
        let config = MultipartConfig::default();
        let size = fs::metadata(source_path)?.len();
        // Below the multipart threshold the old path was `fs::read` of the
        // spool. The part buffer is `COPY_CHUNK_BYTES`, not the file. Above
        // the threshold keep the 16 MiB part: S3 rejects a non-final part
        // under 5 MiB.
        let part_bytes = if size < config.threshold_bytes {
            COPY_CHUNK_BYTES
        } else {
            config.part_bytes
        };
        self.upload_local_file(
            source_path,
            destination_path,
            size,
            part_bytes,
            config.max_in_flight,
        )
    }

    fn file_exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        let obj_path = self.to_object_path(path)?;

        block_on_probe(|| async {
            match self.store.head(&obj_path).await {
                Ok(_) => Ok(true),
                Err(object_store::Error::NotFound { .. }) => Ok(false),
                Err(e) => Err(Box::new(e) as Box<dyn Error + Send + Sync>),
            }
        })
    }

    fn has_parquet_files(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        let obj_path = self.to_object_path(path)?;
        let prefix_str = format!("{}/", obj_path.as_ref().trim_end_matches('/'));
        let prefix = ObjectPath::from(prefix_str.as_str());

        block_on_probe(|| async {
            // Use list_with_delimiter for consistent behavior with list_directory
            let result = self.store.list_with_delimiter(Some(&prefix)).await?;

            // Check immediate files (not directories/common_prefixes)
            for obj in result.objects {
                if obj.location.as_ref().ends_with(".parquet") {
                    return Ok(true);
                }
            }

            Ok(false)
        })
    }

    fn join_path(&self, base: &str, component: &str) -> String {
        let base = base.trim_end_matches('/');
        let component = component.trim_start_matches('/');
        if base.is_empty() {
            component.to_string()
        } else if component.is_empty() {
            base.to_string()
        } else {
            format!("{}/{}", base, component)
        }
    }

    fn list_all_objects_with_prefix(
        &self,
        prefix: &str,
    ) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
        let obj_path = self.to_object_path(prefix)?;
        let prefix_str = if obj_path.as_ref().is_empty() {
            String::new()
        } else {
            format!("{}/", obj_path.as_ref().trim_end_matches('/'))
        };
        let list_prefix = if prefix_str.is_empty() {
            None
        } else {
            Some(ObjectPath::from(prefix_str.as_str()))
        };

        block_on_probe(|| async {
            // Single API call to list ALL objects with this prefix.
            // This is the key optimization: instead of recursive list_with_delimiter calls
            // (one per directory level), we get all objects in one streaming call.
            // For 660k partitions, this reduces API calls from ~660k to 1.
            let mut results = Vec::new();
            let mut stream = self.store.list(list_prefix.as_ref());

            while let Some(item) = stream.next().await {
                match item {
                    Ok(meta) => {
                        let full_path = meta.location.as_ref();
                        // Extract relative path from prefix
                        let relative = if let Some(ref p) = list_prefix {
                            full_path.strip_prefix(p.as_ref()).unwrap_or(full_path)
                        } else {
                            full_path
                        };
                        // Trim leading slash that may remain after prefix stripping
                        let relative = relative.trim_start_matches('/');
                        if !relative.is_empty() {
                            results.push(relative.to_string());
                        }
                    }
                    Err(e) => {
                        // Never swallow a mid-stream list failure. This listing
                        // drives append-skip-existing partition scans, so a
                        // silently truncated result reads as "those partitions
                        // do not exist" and rewrites completed work. Propagate
                        // instead and let the retry policy re-list.
                        return Err(Box::new(e) as Box<dyn Error + Send + Sync>);
                    }
                }
            }

            Ok(results)
        })
    }

    fn read_file_with_version(
        &self,
        path: &str,
    ) -> Result<Option<VersionedRead>, Box<dyn Error + Send + Sync>> {
        let obj_path = self.to_object_path(path)?;

        storage_runtime()?.block_on(async {
            match self.store.get(&obj_path).await {
                Ok(result) => {
                    let version = ObjectVersion::from_etag(
                        result.meta.e_tag.clone(),
                        result.meta.version.clone(),
                    );
                    let bytes = result.bytes().await?;
                    Ok(Some((bytes.to_vec(), version)))
                }
                Err(object_store::Error::NotFound { .. }) => Ok(None),
                Err(e) => Err(Box::new(e) as Box<dyn Error + Send + Sync>),
            }
        })
    }

    fn write_file_conditional(
        &self,
        path: &str,
        data: Vec<u8>,
        expected: Option<&ObjectVersion>,
    ) -> Result<ObjectVersion, ConditionalWriteError> {
        use object_store::{PutMode, PutOptions, UpdateVersion};

        let obj_path = self
            .to_object_path(path)
            .map_err(ConditionalWriteError::Storage)?;
        let mode = match expected {
            None => PutMode::Create,
            Some(version) => {
                let (e_tag, version) = version.as_etag().ok_or_else(|| {
                    ConditionalWriteError::Storage(
                        "object store backend received a non-e-tag version token".into(),
                    )
                })?;
                PutMode::Update(UpdateVersion { e_tag, version })
            }
        };
        let options = PutOptions {
            mode,
            ..Default::default()
        };
        let payload = bytes::Bytes::from(data);

        // `cas_storage_err` maps the typed policy-not-accepted diagnosis
        // into the CAS error taxonomy — a conditional write without an
        // accepted storage policy is a storage failure the caller can
        // name, not a panic.
        storage_runtime().map_err(cas_storage_err)?.block_on(async {
            match self
                .store
                .put_opts(&obj_path, payload.into(), options)
                .await
            {
                Ok(result) => Ok(ObjectVersion::from_etag(result.e_tag, result.version)),
                Err(object_store::Error::AlreadyExists { .. }) => {
                    Err(ConditionalWriteError::AlreadyExists)
                }
                Err(object_store::Error::Precondition { .. }) => {
                    Err(ConditionalWriteError::PreconditionFailed)
                }
                Err(e) => Err(ConditionalWriteError::Storage(
                    Box::new(e) as Box<dyn Error + Send + Sync>
                )),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::ensure_test_storage_runtime;
    use super::super::retry::error_is_not_found;
    use super::*;
    use std::io;
    use std::sync::Arc;

    /// A missing object from the in-memory store is `object_store::Error::NotFound`,
    /// not `io::Error`. Callers that classify a 404 must match that variant.
    #[test]
    fn object_store_not_found_is_absence_and_permission_denied_is_not() {
        ensure_test_storage_runtime();
        let store = Arc::new(object_store::memory::InMemory::new());
        let backend = ObjectStoreBackend::over_store(store, "gs://bucket/prefix").expect("gs root");
        let missing = backend
            .read_file("gs://bucket/prefix/phenotype_404/rows/parts/part-0")
            .expect_err("absent key");
        assert!(
            error_is_not_found(missing.as_ref()),
            "in-memory 404 must classify as absence: {missing:?}"
        );
        // InMemory delete of an absent key succeeds. GCS delete of an absent
        // object is `object_store::Error::NotFound`, which is not an `io::Error`.
        let delete = object_store::Error::NotFound {
            path: "gs://bucket/prefix/phenotype_404/part-0.parquet".into(),
            source: object_store::Error::Generic {
                store: "gcs",
                source: "no data".into(),
            }
            .into(),
        };
        assert!(error_is_not_found(&delete), "{delete:?}");

        let denied = object_store::Error::PermissionDenied {
            path: "gs://bucket/phenotype_404/rows/parts/part-0".into(),
            source: object_store::Error::Generic {
                store: "memory",
                source: "denied".into(),
            }
            .into(),
        };
        assert!(
            !error_is_not_found(&denied),
            "a path containing 404 is not absence"
        );
        let local = io::Error::new(io::ErrorKind::NotFound, "no such file");
        assert!(error_is_not_found(&local));
        let other = io::Error::other("connection reset");
        assert!(!error_is_not_found(&other));
    }

    #[test]
    fn from_remote_path_rejects_non_remote_prefix() {
        for bad in ["/local/path", "bucket/prefix", "memory://x", ""] {
            let msg = match ObjectStoreBackend::from_remote_path(bad) {
                Ok(_) => panic!("non-remote path {bad:?} must be rejected"),
                Err(e) => e.to_string(),
            };
            assert!(
                msg.contains("Invalid remote path, must start with gs:// or s3://"),
                "unexpected error for {bad:?}: {msg}"
            );
            assert!(msg.contains(bad) || bad.is_empty());
        }
    }

    #[test]
    fn from_remote_path_accepts_gcs_and_s3() {
        for good in ["gs://bucket/prefix", "s3://bucket/prefix"] {
            ObjectStoreBackend::from_remote_path(good)
                .unwrap_or_else(|e| panic!("remote path {good:?} must build: {e}"));
        }
    }

    #[test]
    fn from_remote_path_gcs_holds_the_resumable_client() {
        let gcs = ObjectStoreBackend::from_remote_path("gs://bucket/prefix")
            .expect("gcs backend must build");
        assert_eq!(
            gcs.gcs_xml_host(),
            Some(crate::gcs_resumable::XML_HOST),
            "production gs:// must clone credentials onto the XML resumable client"
        );
        let s3 = ObjectStoreBackend::from_remote_path("s3://bucket/prefix")
            .expect("s3 backend must build");
        assert_eq!(
            s3.gcs_xml_host(),
            None,
            "s3:// must keep put_multipart rather than the GCS XML client"
        );
    }
}
