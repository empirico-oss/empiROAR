//! Parquet file open path: local `File` handles, remote object-store bytes,
//! and the footer plan the block planner reuses so a later row-group read
//! does not fetch the same suffix again.

use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bytes::Bytes;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_identity::sample_utils::SampleIndex;
use empiroar_storage::s3_io_profiling::{phases as s3_phases, S3IoProfiler};
use log::debug;
use object_store::ObjectStore;
use object_store::ObjectStoreExt;
use parquet::arrow::arrow_reader::{ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
use parquet::arrow::ProjectionMask;
use tokio::runtime::Runtime;

use crate::parquet_utils::{ChromosomeFileMapping, ParquetDatasetMetadata};

use super::{check_cancelled, GenericResult, ParquetGenotypeRepository};

/// The shared storage runtime every object-store operation in this crate
/// runs on.
///
/// Remote parquet I/O runs on the policy the run's composition root
/// accepted, and a remote read before any policy is accepted fails by name
/// rather than building anything.
///
/// # Errors
///
/// [`empiroar_storage::StorageRuntimeError::PolicyNotAccepted`] when no
/// storage policy has been accepted yet — the message names the
/// composition-root remedy. Every caller that reaches this is on a remote
/// path, so a missing acceptance is always a wiring gap, never a reason
/// to pick a count.
pub(super) fn object_store_runtime() -> Result<&'static Runtime, Box<dyn Error>> {
    empiroar_storage::storage_runtime().map_err(|e| -> Box<dyn Error> { Box::new(e) })
}

/// Max in-flight remote parquet footer reads during block planning, and of the
/// id-column reads that count selected variants per row group. Bounded so
/// a wide panel does not open thousands of concurrent object-store requests; the
/// shared runtime has four workers, so a small multiple keeps them busy without
/// oversubscribing.
pub(super) const REMOTE_FOOTER_CONCURRENCY: usize = 16;

/// Block size requested by the id- and interval-oriented reads
/// ([`ParquetGenotypeRepository::plan_row_group_blocks`]).
///
/// `form_blocks_from_row_groups` splits a row group whenever the block being
/// filled has fewer free slots than the row group has rows, and a split segment
/// disables the id `RowFilter` *pushdown*: the partial segment uses
/// `start_offset`/`variant_count` as a post-decode slice, which a filter that
/// drops rows would invalidate, so
/// [`ParquetGenotypeRepository::process_block_oriented_from_metadata`] only
/// pushes the filter down for full segments. The selection is still *enforced*
/// on a partial segment — [`RowGroupWithOffset::select_rows`] applies the id set
/// after the slice — so a split never leaks an unlisted variant; it only forfeits
/// the pushdown's decode savings. Row-group sizes are a per-dataset write option,
/// so no finite constant can guarantee whole segments; requesting an unbounded
/// block keeps every segment whole regardless, and
/// [`ParquetGenotypeRepository::split_blocks_by_row_group`] then restores
/// per-row-group chunking for streaming.
pub(super) const UNSPLIT_BLOCK_VARIANTS: usize = usize::MAX;

/// One file's footer, reduced to the per-row-group facts block planning needs
/// ([`super::RowGroupRows::from_footer`]). Computed once per file
/// (concurrently for remote inputs) so Phase 3 does no I/O.
pub(super) struct FileFooterPlan {
    pub(super) row_groups: Vec<super::RowGroupRows>,
    /// The parsed footer this plan was derived from, retained so the row-group
    /// reads that follow can reuse it.
    ///
    /// Without this the footer is paid for twice on every remote read: once here
    /// during planning, then again inside each `read_row_group_async_*`, which
    /// would build a `ParquetRecordBatchStreamBuilder` from scratch and so
    /// re-fetched the same suffix bytes. On a fixture whose footer carries
    /// statistics for 20 row groups that doubling was 66 KB of the 68 KB a
    /// single-variant read transferred -- the column chunks the read actually
    /// wanted were 720 bytes. Reading three row groups paid it four times over.
    ///
    /// The cost is memory: `ParquetMetaData::memory_size` measures ~8.1 KB per
    /// row group for this schema (170 KB at 20 row groups, 820 KB at 100,
    /// 3.26 MB at 400), retained per *file* and shared by `Arc` across that
    /// file's selected row groups. At the writer's defaults of 10 row groups per
    /// file that is ~85 KB per candidate file, held only while the returned
    /// blocks are alive. It is charged on the remote path alone: local reads are
    /// served from an open `File` and re-read nothing over a network.
    pub(super) metadata: Arc<parquet::file::metadata::ParquetMetaData>,
}

impl FileFooterPlan {
    pub(super) fn from_metadata(
        metadata: &Arc<parquet::file::metadata::ParquetMetaData>,
    ) -> GenericResult<Self> {
        check_cancelled()?;
        Ok(Self {
            row_groups: super::RowGroupRows::from_footer(metadata),
            metadata: Arc::clone(metadata),
        })
    }
}

/// `metadata.json` read from `store` on the shared runtime and parsed, its
/// `conversion_report.json` inference read through `inference_storage`.
fn read_store_metadata(
    store: &Arc<dyn ObjectStore>,
    path_str: &str,
    inference_storage: &dyn empiroar_storage::StorageBackend,
) -> GenericResult<ParquetDatasetMetadata> {
    let metadata_bytes = object_store_runtime()?
        .block_on(async {
            use object_store::path::Path as ObjectPath;
            let path = ObjectPath::from("metadata.json");
            let result = store
                .get(&path)
                .await
                .map_err(|e| format!("Failed to get metadata.json: {}", e))?;
            result
                .bytes()
                .await
                .map_err(|e| format!("Failed to read metadata bytes: {}", e))
        })
        .map_err(|e: String| -> Box<dyn Error> { e.into() })?;
    S3IoProfiler::global()
        .record_whole_object_get(s3_phases::DATASET_METADATA, metadata_bytes.len() as u64);
    Ok(crate::parquet_utils::parse_parquet_dataset_metadata(
        metadata_bytes.to_vec(),
        path_str,
        inference_storage,
    )
    .map_err(|e| format!("Failed to load dataset metadata: {}", e))?)
}

/// Open an async parquet stream builder for `file_path`, reusing a footer
/// [`ParquetGenotypeRepository::plan_blocks`] already fetched when one is
/// available.
///
/// `ParquetRecordBatchStreamBuilder::new` re-reads the footer over the network,
/// so on the remote path it re-pays for bytes planning has already transferred.
/// All three row-group readers face the same choice, so it is made once here.
///
/// `options` only takes effect on the fresh-footer branch. `ArrowReaderMetadata::try_new`
/// derives a schema from metadata already in hand and issues no read, so a reused footer
/// carries only the indexes planning happened to load — notably, `with_page_index(true)`
/// cannot pull an offset index in after the fact.
pub(super) async fn open_row_group_stream_builder(
    reader: parquet::arrow::async_reader::SpawnedReader<
        crate::parquet_async::ObjectStoreParquetReader,
    >,
    file_path: &str,
    footer: Option<&Arc<parquet::file::metadata::ParquetMetaData>>,
    options: ArrowReaderOptions,
) -> GenericResult<
    parquet::arrow::ParquetRecordBatchStreamBuilder<
        parquet::arrow::async_reader::SpawnedReader<crate::parquet_async::ObjectStoreParquetReader>,
    >,
> {
    use parquet::arrow::arrow_reader::ArrowReaderMetadata;
    use parquet::arrow::ParquetRecordBatchStreamBuilder;

    match footer {
        Some(metadata) => {
            let reader_metadata = ArrowReaderMetadata::try_new(Arc::clone(metadata), options)
                .map_err(|e| -> Box<dyn Error> {
                    std::io::Error::other(format!(
                        "Failed to reuse parquet metadata for '{file_path}': {e}"
                    ))
                    .into()
                })?;
            Ok(ParquetRecordBatchStreamBuilder::new_with_metadata(
                reader,
                reader_metadata,
            ))
        }
        None => ParquetRecordBatchStreamBuilder::new_with_options(reader, options)
            .await
            .map_err(|e| -> Box<dyn Error> {
                std::io::Error::other(format!(
                    "Failed to read parquet metadata for '{file_path}': {e}"
                ))
                .into()
            }),
    }
}

/// Wrapper for parquet file reader types.
///
/// Local files use `File` handles for seek-based random I/O (OS page cache managed,
/// no heap-pinned copies). GCS files use `Cursor<Bytes>` for in-memory access.
///
/// Implements `ChunkReader` so it can be passed directly to `ParquetRecordBatchReaderBuilder`.
pub enum ParquetReader {
    LocalFile(File),
    CloudBytes(std::io::Cursor<Bytes>),
}

impl std::io::Read for ParquetReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            ParquetReader::LocalFile(f) => {
                let n = f.read(buf)?;
                // Counted here rather than at the row-group level because this is
                // where bytes actually leave storage: the difference between the
                // two is exactly the page-level skipping the offset index buys.
                crate::decode_io_stats::record_storage_read(n as u64);
                Ok(n)
            }
            // Already resident in memory — `download_remote` accounted for the
            // fetch, so counting these reads again would double-count.
            ParquetReader::CloudBytes(c) => c.read(buf),
        }
    }
}

impl std::io::Seek for ParquetReader {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        match self {
            ParquetReader::LocalFile(f) => f.seek(pos),
            ParquetReader::CloudBytes(c) => c.seek(pos),
        }
    }
}

impl parquet::file::reader::Length for ParquetReader {
    fn len(&self) -> u64 {
        match self {
            ParquetReader::LocalFile(f) => {
                let mut file = f.try_clone().unwrap();
                std::io::Seek::seek(&mut file, std::io::SeekFrom::End(0)).unwrap_or(0)
            }
            ParquetReader::CloudBytes(c) => c.get_ref().len() as u64,
        }
    }
}

impl parquet::file::reader::ChunkReader for ParquetReader {
    type T = ParquetReader;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        match self {
            ParquetReader::LocalFile(f) => {
                let mut cloned = f.try_clone().map_err(|e| {
                    parquet::errors::ParquetError::General(format!("Failed to clone file: {}", e))
                })?;
                std::io::Seek::seek(&mut cloned, std::io::SeekFrom::Start(start)).map_err(|e| {
                    parquet::errors::ParquetError::General(format!("Failed to seek: {}", e))
                })?;
                Ok(ParquetReader::LocalFile(cloned))
            }
            ParquetReader::CloudBytes(c) => {
                let mut cursor = std::io::Cursor::new(c.get_ref().clone());
                cursor.set_position(start);
                Ok(ParquetReader::CloudBytes(cursor))
            }
        }
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<Bytes> {
        match self {
            ParquetReader::LocalFile(f) => {
                let mut file = f.try_clone().map_err(|e| {
                    parquet::errors::ParquetError::General(format!("Failed to clone file: {}", e))
                })?;
                std::io::Seek::seek(&mut file, std::io::SeekFrom::Start(start)).map_err(|e| {
                    parquet::errors::ParquetError::General(format!("Failed to seek: {}", e))
                })?;
                let mut buf = vec![0u8; length];
                std::io::Read::read_exact(&mut file, &mut buf).map_err(|e| {
                    parquet::errors::ParquetError::General(format!("Failed to read: {}", e))
                })?;
                crate::decode_io_stats::record_storage_read(length as u64);
                Ok(Bytes::from(buf))
            }
            ParquetReader::CloudBytes(c) => {
                let data = c.get_ref();
                let end = (start as usize + length).min(data.len());
                Ok(data.slice(start as usize..end))
            }
        }
    }
}

/// Build a prefix-scoped object store for `location` through the shared
/// `empiroar_storage` factory.
///
/// A local adapter rather than a second implementation: the store construction,
/// the credential policy and the `PrefixStore` wrapping all live in
/// [`empiroar_storage::build_prefixed_object_store`]; this only adapts its
/// `Send + Sync` error into this module's [`GenericResult`].
pub(super) fn build_prefixed_object_store(
    location: &empiroar_storage::RemoteLocation,
) -> GenericResult<Arc<dyn ObjectStore>> {
    empiroar_storage::build_prefixed_object_store(
        location,
        empiroar_storage::default_client_options(),
    )
    .map_err(|e| -> Box<dyn Error> { e })
}

/// Parquet file loader that handles both local filesystem and remote object
/// stores (GCS, S3).
///
/// For remote: uses the shared storage runtime + `PrefixStore`-wrapped `ObjectStore`.
/// For local: uses `File::open` for seek-based random I/O (no tokio overhead,
/// kernel-managed page cache, no heap-pinned file copies).
#[derive(Clone)]
pub struct ParquetFileLoader {
    /// Remote object store (None for local filesystem)
    store: Option<Arc<dyn ObjectStore>>,
    /// Base path for local filesystem (empty for remote)
    base_path: PathBuf,
    /// Phase that whole-object downloads by this loader are booked to. Set at
    /// construction because a repository shares one loader across all of its
    /// readers, so the constructor is the only place the caller is still
    /// distinguishable. See `s3_phases::GENOTYPE_WHOLE_FILE` /
    /// `s3_phases::ROOT_LOADER_WHOLE_FILE`.
    io_phase: &'static str,
}

impl ParquetFileLoader {
    /// Create a loader for local filesystem access (direct File I/O, no tokio).
    pub fn new_local(base_path: PathBuf) -> Self {
        Self {
            store: None,
            base_path,
            io_phase: s3_phases::GENOTYPE_WHOLE_FILE,
        }
    }

    /// Create a loader for remote object-store access (GCS, S3); uses the shared
    /// tokio runtime.
    ///
    /// Whole-object downloads are booked to
    /// [`GENOTYPE_WHOLE_FILE`](s3_phases::GENOTYPE_WHOLE_FILE): this constructor is
    /// how `ParquetGenotypeRepository` builds its own loader, so every caller
    /// reading genotypes through the repository lands in that row.
    pub fn new_remote(store: Arc<dyn ObjectStore>) -> Self {
        Self {
            store: Some(store),
            base_path: PathBuf::new(),
            io_phase: s3_phases::GENOTYPE_WHOLE_FILE,
        }
    }

    /// Construct a loader rooted at `root` (local path or a remote
    /// `scheme://bucket/prefix`, e.g. `gs://` or `s3://`).
    ///
    /// Mirrors `create_storage_backend` for object-store dispatch: a remote
    /// scheme builds a bucket-scoped object store (via the shared
    /// `empiroar_storage::build_object_store` factory, so credentials resolve
    /// through one policy) wrapped in a `PrefixStore`; anything else builds a
    /// local-filesystem loader. Relative paths passed to `open_builder` are
    /// resolved against `root`.
    ///
    /// A local root needs no setup at all and never consults the storage
    /// owner; a remote root consumes the policy a composition root accepted
    /// through [`empiroar_storage::configure_storage_policy`], acquiring the
    /// runtime *before* the object store is constructed — so a remote root
    /// with nothing accepted fails by name with
    /// [`empiroar_storage::StorageRuntimeError::PolicyNotAccepted`], and no
    /// store or client is constructed on the way out.
    ///
    /// Whole-object downloads are booked to
    /// [`ROOT_LOADER_WHOLE_FILE`](s3_phases::ROOT_LOADER_WHOLE_FILE) rather than to
    /// the genotype row, because every caller of this constructor reads GWAS
    /// results or sumstats parquet, not genotypes. Splitting the two rows here --
    /// at the only place where the caller is distinguishable, since a repository
    /// shares one loader across all of its readers -- is what lets a
    /// discovery-side change and a genotype-side change be measured independently.
    pub fn from_root_path(root: &str) -> GenericResult<Self> {
        match empiroar_storage::parse_remote(root) {
            Some(location) => {
                // Fail fast on a missing acceptance: the first fetch would
                // fail the same way, but naming the contract at construction
                // is louder for a wiring gap.
                object_store_runtime()?;
                Ok(Self {
                    store: Some(build_prefixed_object_store(&location)?),
                    base_path: PathBuf::new(),
                    io_phase: s3_phases::ROOT_LOADER_WHOLE_FILE,
                })
            }
            None => Ok(Self::new_local(PathBuf::from(root))),
        }
    }

    /// Download file bytes from the remote object store via the shared runtime.
    fn download_remote(&self, relative_path: &str) -> GenericResult<Bytes> {
        check_cancelled()?;
        let store = self
            .store
            .as_ref()
            .ok_or("download_remote called on local loader")?;
        use object_store::path::Path as ObjectPath;
        debug!("Downloading from object store: {}", relative_path);
        let start = std::time::Instant::now();
        let bytes = object_store_runtime()?
            .block_on(async {
                let path = ObjectPath::from(relative_path);
                let result = store
                    .get(&path)
                    .await
                    .map_err(|e| format!("Failed to get '{}': {}", relative_path, e))?;
                result
                    .bytes()
                    .await
                    .map_err(|e| format!("Failed to read bytes from '{}': {}", relative_path, e))
            })
            .map_err(|e: String| -> Box<dyn Error> { e.into() })?;
        check_cancelled()?;
        let elapsed = start.elapsed();
        S3IoProfiler::global().record_whole_object_get(self.io_phase, bytes.len() as u64);
        let size_mb = bytes.len() as f64 / (1024.0 * 1024.0);
        debug!(
            "Downloaded '{}': {:.1} MB in {:.2?} ({:.1} MB/s)",
            relative_path,
            size_mb,
            elapsed,
            size_mb / elapsed.as_secs_f64()
        );
        // The whole-file fetch *is* this path's storage read; the cursor reads
        // that follow are memory, so they are deliberately not counted.
        crate::decode_io_stats::record_storage_read(bytes.len() as u64);
        Ok(bytes)
    }

    /// Open a file and create a ParquetRecordBatchReaderBuilder.
    /// Local: File::open (seek-based random I/O, kernel page cache).
    /// GCS: download to Bytes (in-memory).
    pub fn open_builder(
        &self,
        relative_path: &str,
    ) -> GenericResult<ParquetRecordBatchReaderBuilder<ParquetReader>> {
        self.open_builder_with_options(relative_path, ArrowReaderOptions::new())
    }

    /// [`Self::open_builder`] with explicit reader options.
    ///
    /// The option that matters for genotype decoding is
    /// `with_page_index(true)`, which is what lets a `RowFilter` suppress
    /// *page reads* rather than merely suppressing materialization. Without the
    /// offset index, `SerializedPageReader` is in its `Values` state: skipping
    /// rows means reading and decompressing pages sequentially until enough rows
    /// have gone by, so a filter that keeps 0.7% of a row group still pays for
    /// every page up to the last match. With the index loaded it is in the
    /// `Pages` state and a skip pops a `PageLocation` with no I/O at all, so
    /// only pages that actually hold wanted rows are fetched.
    ///
    /// On a panel whose `genotypes` column has one multi-MiB page per row group
    /// this changes only the *number* of range requests (large win on object
    /// storage, no change in bytes); on a small-page panel it is what turns the
    /// byte savings on.
    pub fn open_builder_with_options(
        &self,
        relative_path: &str,
        options: ArrowReaderOptions,
    ) -> GenericResult<ParquetRecordBatchReaderBuilder<ParquetReader>> {
        let reader = if self.store.is_some() {
            let bytes = self.download_remote(relative_path)?;
            ParquetReader::CloudBytes(std::io::Cursor::new(bytes))
        } else {
            let full_path = self.base_path.join(relative_path);
            let file = File::open(&full_path)
                .map_err(|e| format!("Failed to open '{}': {}", full_path.display(), e))?;
            check_cancelled()?;
            ParquetReader::LocalFile(file)
        };
        let builder = ParquetRecordBatchReaderBuilder::try_new_with_options(reader, options)
            .map_err(|e| -> Box<dyn Error> {
                format!(
                    "Failed to create parquet reader for '{}': {}",
                    relative_path, e
                )
                .into()
            })?;
        check_cancelled()?;
        Ok(builder)
    }

    /// Open a file and create a reader for specific row groups.
    pub fn open_reader(
        &self,
        relative_path: &str,
        row_groups: Option<Vec<usize>>,
    ) -> GenericResult<parquet::arrow::arrow_reader::ParquetRecordBatchReader> {
        let builder = self.open_builder(relative_path)?;
        let reader = if let Some(rg_indices) = row_groups {
            builder.with_row_groups(rg_indices).build()
        } else {
            builder.build()
        }
        .map_err(|e| format!("Failed to build reader for '{}': {}", relative_path, e))?;
        check_cancelled()?;
        Ok(reader)
    }

    /// Fetch this object's parquet footer without a whole-object GET.
    ///
    /// Used by the GWAS meta replay reader. Genotype reads still go through
    /// [`Self::open_builder`] and the block planner.
    ///
    /// Remote: suffix range request through [`ObjectStoreParquetReader`].
    /// Local: a seek on the open file, which is not `download_remote`.
    /// The returned metadata is what a later row-group read passes back so
    /// the file pays for the suffix once. The Arrow schema is derived from
    /// that metadata and issues no column-chunk read.
    pub fn parquet_footer(&self, relative_path: &str) -> GenericResult<CachedParquetFooter> {
        if self.store.is_some() {
            self.parquet_footer_remote(relative_path)
        } else {
            let builder = self.open_builder(relative_path)?;
            Ok(CachedParquetFooter {
                metadata: Arc::clone(builder.metadata()),
                arrow_schema: builder.schema().clone(),
            })
        }
    }

    fn parquet_footer_remote(&self, relative_path: &str) -> GenericResult<CachedParquetFooter> {
        let store = self
            .store
            .as_ref()
            .ok_or("parquet_footer_remote called on local loader")?;
        let runtime = object_store_runtime()?;
        let store = Arc::clone(store);
        let relative_path = relative_path.to_string();
        let handle = runtime.handle().clone();
        runtime.block_on(async move { footer_from_store(store, &relative_path, &handle).await })
    }

    /// Footer range reads for `relative_paths`, at most `concurrency` at once.
    ///
    /// A remote discover that calls [`Self::parquet_footer`] once per file
    /// waits out each suffix GET before starting the next. This issues the
    /// same suffix read. Each slot is that path's footer or its read error;
    /// the caller decides whether a failed path fails the scan. After a
    /// cancel, a path not yet read carries the [`Cancelled`] message. Local
    /// loaders still open each file with `File`. Order matches
    /// `relative_paths`.
    ///
    /// [`Cancelled`]: empiroar_core::cancel::Cancelled
    pub fn parquet_footers(
        &self,
        relative_paths: &[String],
        concurrency: usize,
    ) -> GenericResult<Vec<Result<CachedParquetFooter, String>>> {
        if relative_paths.is_empty() {
            return Ok(Vec::new());
        }
        let Some(store) = self.store.as_ref() else {
            return Ok(relative_paths
                .iter()
                .map(|path| self.parquet_footer(path).map_err(|e| e.to_string()))
                .collect());
        };
        let limit = concurrency.max(1);
        let store = Arc::clone(store);
        let paths = relative_paths.to_vec();
        let runtime = object_store_runtime()?;
        let handle = runtime.handle().clone();
        runtime.block_on(async move {
            use futures::stream::{self, StreamExt};
            let mut indexed = stream::iter(paths.into_iter().enumerate())
                .map(|(index, path)| {
                    let store = Arc::clone(&store);
                    let handle = handle.clone();
                    async move {
                        if empiroar_core::cancel::is_cancelled() {
                            return (index, Err(empiroar_core::cancel::Cancelled.to_string()));
                        }
                        let footer = footer_from_store(store, &path, &handle)
                            .await
                            .map_err(|e| e.to_string());
                        (index, footer)
                    }
                })
                .buffer_unordered(limit)
                .collect::<Vec<_>>()
                .await;
            indexed.sort_by_key(|(index, _)| *index);
            Ok(indexed.into_iter().map(|(_, footer)| footer).collect())
        })
    }

    /// Open a projected reader for one row group, reusing `footer` when the
    /// caller already loaded it. Each decoded batch holds at most
    /// `batch_rows` rows.
    ///
    /// `footer: None` fetches the suffix. A remote data read then issues range
    /// GETs for that row group's column chunks, not a whole-object GET.
    /// `open_builder` is unchanged and still downloads the object on the
    /// remote path.
    pub fn open_row_group_reader(
        &self,
        relative_path: &str,
        row_group_index: usize,
        footer: Option<&Arc<parquet::file::metadata::ParquetMetaData>>,
        projection: ProjectionMask,
        batch_rows: usize,
    ) -> GenericResult<RowGroupBatchReader> {
        let batch_rows = batch_rows.max(1);
        if self.store.is_some() {
            self.open_row_group_reader_remote(
                relative_path,
                row_group_index,
                footer,
                projection,
                batch_rows,
            )
        } else {
            self.open_row_group_reader_local(
                relative_path,
                row_group_index,
                footer,
                projection,
                batch_rows,
            )
        }
    }

    fn open_row_group_reader_local(
        &self,
        relative_path: &str,
        row_group_index: usize,
        footer: Option<&Arc<parquet::file::metadata::ParquetMetaData>>,
        projection: ProjectionMask,
        batch_rows: usize,
    ) -> GenericResult<RowGroupBatchReader> {
        use parquet::arrow::arrow_reader::ArrowReaderMetadata;

        let full_path = self.base_path.join(relative_path);
        let file = File::open(&full_path)
            .map_err(|e| format!("Failed to open '{}': {}", full_path.display(), e))?;
        check_cancelled()?;
        let file_metadata = match footer {
            Some(metadata) => {
                let reader_metadata =
                    ArrowReaderMetadata::try_new(Arc::clone(metadata), ArrowReaderOptions::new())
                        .map_err(|e| -> Box<dyn Error> {
                        format!("Failed to reuse parquet metadata for '{relative_path}': {e}")
                            .into()
                    })?;
                parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::new_with_metadata(
                    file,
                    reader_metadata,
                )
            }
            None => parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
                .map_err(|e| -> Box<dyn Error> {
                    format!("Failed to create parquet reader for '{relative_path}': {e}").into()
                })?,
        };
        let reader = file_metadata
            .with_projection(projection)
            .with_row_groups(vec![row_group_index])
            .with_batch_size(batch_rows)
            .build()
            .map_err(|e| format!("Failed to build row-group reader for '{relative_path}': {e}"))?;
        check_cancelled()?;
        Ok(RowGroupBatchReader::Sync { reader })
    }

    fn open_row_group_reader_remote(
        &self,
        relative_path: &str,
        row_group_index: usize,
        footer: Option<&Arc<parquet::file::metadata::ParquetMetaData>>,
        projection: ProjectionMask,
        batch_rows: usize,
    ) -> GenericResult<RowGroupBatchReader> {
        use parquet::arrow::async_reader::SpawnedReader;

        let store = self
            .store
            .as_ref()
            .ok_or("open_row_group_reader_remote called on local loader")?;
        let reader = SpawnedReader::new(
            crate::parquet_async::ObjectStoreParquetReader::new(
                Arc::clone(store),
                object_store::path::Path::from(relative_path),
            ),
            object_store_runtime()?.handle().clone(),
        );
        // Build only. `next_batch` polls one batch so the caller can drop it
        // before the next range GET. The stream is `Send`; I/O runs on the
        // handle this reader was spawned with.
        let opened = object_store_runtime()?.block_on(async move {
            let builder = open_row_group_stream_builder(
                reader,
                relative_path,
                footer,
                ArrowReaderOptions::new(),
            )
            .await?;
            let stream = builder
                .with_projection(projection)
                .with_row_groups(vec![row_group_index])
                .with_batch_size(batch_rows)
                .build()
                .map_err(|e| {
                    format!("Failed to build row-group stream for '{relative_path}': {e}")
                })?;
            check_cancelled()?;
            Ok::<_, Box<dyn Error>>(stream)
        })?;
        Ok(RowGroupBatchReader::Remote { stream: opened })
    }
}

/// Footer plus the Arrow schema derived from it.
///
/// GWAS meta discover loads this once per file. A later row-group read passes
/// [`Self::metadata`] back so the suffix is not fetched again. `arrow_schema`
/// is the unprojected file schema; projecting it issues no I/O. Genotype
/// planning keeps its own footer cache.
#[derive(Clone)]
pub struct CachedParquetFooter {
    metadata: Arc<parquet::file::metadata::ParquetMetaData>,
    arrow_schema: Arc<arrow::datatypes::Schema>,
}

impl CachedParquetFooter {
    pub fn metadata(&self) -> &Arc<parquet::file::metadata::ParquetMetaData> {
        &self.metadata
    }

    pub fn arrow_schema(&self) -> &Arc<arrow::datatypes::Schema> {
        &self.arrow_schema
    }
}

async fn footer_from_store(
    store: Arc<dyn ObjectStore>,
    relative_path: &str,
    handle: &tokio::runtime::Handle,
) -> GenericResult<CachedParquetFooter> {
    use parquet::arrow::async_reader::SpawnedReader;

    let reader = SpawnedReader::new(
        crate::parquet_async::ObjectStoreParquetReader::new(
            store,
            object_store::path::Path::from(relative_path),
        ),
        handle.clone(),
    );
    let builder = parquet::arrow::ParquetRecordBatchStreamBuilder::new(reader)
        .await
        .map_err(|e| -> Box<dyn Error> {
            format!("Failed to read parquet footer for '{relative_path}': {e}").into()
        })?;
    Ok(CachedParquetFooter {
        metadata: Arc::clone(builder.metadata()),
        arrow_schema: builder.schema().clone(),
    })
}

/// One row group's reader.
///
/// Public so the GWAS meta replay reader can poll one batch at a time and
/// keep the row group open across its own work. Genotype streaming does not
/// use this type.
///
/// The remote arm polls one batch at a time. The local arm is a sync reader.
/// Either way the reader keeps no decoded batch: the caller owns every batch
/// it was handed.
pub enum RowGroupBatchReader {
    Sync {
        reader: parquet::arrow::arrow_reader::ParquetRecordBatchReader,
    },
    Remote {
        stream: RemoteRowGroupStream,
    },
}

type RemoteRowGroupStream = parquet::arrow::async_reader::ParquetRecordBatchStream<
    parquet::arrow::async_reader::SpawnedReader<crate::parquet_async::ObjectStoreParquetReader>,
>;

impl RowGroupBatchReader {
    /// Next decoded batch of this row group.
    ///
    /// `Ok(None)` is the end of the group.
    pub fn next_batch(&mut self) -> GenericResult<Option<arrow::record_batch::RecordBatch>> {
        match self {
            Self::Sync { reader } => match reader.next() {
                Some(batch) => batch.map(Some).map_err(|e| -> Box<dyn Error> { e.into() }),
                None => Ok(None),
            },
            Self::Remote { stream } => object_store_runtime()?.block_on(async {
                use futures::StreamExt;
                match stream.next().await {
                    Some(batch) => batch.map(Some).map_err(|e| -> Box<dyn Error> { e.into() }),
                    None => Ok(None),
                }
            }),
        }
    }
}

impl ParquetGenotypeRepository {
    /// Test-only: re-point an already-opened local repository at an object
    /// store, forcing the remote (concurrent-footer) `plan_blocks` branch while
    /// reusing the local metadata. `base_path` is cleared so relative file paths
    /// resolve against the store prefix, matching a real remote repo.
    #[cfg(test)]
    pub(super) fn with_object_store_for_test(mut self, store: Arc<dyn ObjectStore>) -> Self {
        self.file_loader = ParquetFileLoader::new_remote(Arc::clone(&store));
        self.store = Some(store);
        self.base_path = PathBuf::new();
        self
    }

    /// Re-set the streaming batch size on an already-opened repository.
    ///
    /// [`Self::new_with_config`] takes this as a constructor argument, which
    /// forces a caller that derives the value *from the dataset's own metadata*
    /// to open the repository twice: once to read the metadata, then again to
    /// apply the number it computed. Opening is not free — on a remote dataset
    /// it is a whole-object GET of `metadata.json` plus a re-parse of the full
    /// sample-id list — so such callers open once and set the value here.
    ///
    /// `row_groups_per_batch` is only ever read when a variant stream is
    /// constructed, so changing it after open is equivalent to having passed it
    /// to the constructor. `0` is rejected in favour of the caller's existing
    /// value rather than silently falling back to the environment default, so
    /// this cannot quietly reconfigure a repository that was opened deliberately.
    pub fn with_row_groups_per_batch(mut self, row_groups_per_batch: usize) -> Self {
        if row_groups_per_batch > 0 {
            self.row_groups_per_batch = row_groups_per_batch;
        }
        self
    }

    /// Narrow an opened repository to a chromosome subset, before any read.
    ///
    /// Every partition of a requested chromosome is kept, and every read path,
    /// `metadata.file_mappings` consumer and `total_entity_count` afterwards sees
    /// only the subset, so files of other chromosomes are never opened. `None`
    /// or an empty subset keeps the whole dataset. The subset is checked by
    /// [`resolve_chromosome_subset`](crate::parquet_utils::resolve_chromosome_subset):
    /// a requested chromosome the dataset lacks, or a present alias spelling of
    /// one, is an error and leaves the repository untouched.
    ///
    /// Afterwards `metadata` describes the subset rather than `metadata.json`, so
    /// a narrowed repository must never be the source of a metadata write.
    pub fn retain_chromosomes(&mut self, requested: Option<&[String]>) -> GenericResult<()> {
        let Some(requested) = requested.filter(|r| !r.is_empty()) else {
            return Ok(());
        };
        let selection = crate::parquet_utils::resolve_chromosome_subset(
            requested,
            self.metadata.file_mappings.iter().map(|m| m.chrom.as_str()),
        )
        .map_err(|e| format!("--chromosomes: {e}"))?;
        let requested_set: std::collections::HashSet<&str> =
            selection.as_slice().iter().map(String::as_str).collect();

        self.metadata
            .file_mappings
            .retain(|m| requested_set.contains(m.chrom.as_str()));
        self.chrom_file_map
            .retain(|chrom, _| requested_set.contains(chrom.as_str()));
        self.metadata.total_entity_count = self
            .metadata
            .file_mappings
            .iter()
            .map(|m| m.row_count)
            .sum();
        Ok(())
    }

    /// Create a new repository from a dataset path
    ///
    /// Uses default configuration (1 row group per batch for better parallelization)
    ///
    /// A local dataset opens exactly as before and never consults the
    /// storage owner. A **remote** (`gs://`/`s3://`) dataset open consumes
    /// the policy a composition root accepted through
    /// [`empiroar_storage::configure_storage_policy`], acquiring the runtime
    /// before the object store is constructed — a remote open with nothing
    /// accepted fails by name with
    /// [`empiroar_storage::StorageRuntimeError::PolicyNotAccepted`], so no
    /// path here can silently size remote I/O.
    pub fn new(dataset_path: impl AsRef<Path>) -> GenericResult<Self> {
        // Use 1 row group per batch for better parallelization
        // This ensures multiple smaller batches rather than fewer large batches
        Self::new_with_config(dataset_path, 1)
    }

    /// Create a new repository with custom configuration
    ///
    /// # Arguments
    /// * `dataset_path` - Path to the dataset directory containing metadata.json and parquet files
    /// * `row_groups_per_batch` - Number of Parquet row groups to load at once when streaming variants
    ///   Higher values use more memory but can improve performance by reducing the number of
    ///   separate processing batches.
    ///
    /// # Environment Variables
    /// * `GWAS_ROW_GROUPS_PER_BATCH` - Can also be set via environment variable, but constructor parameter takes precedence
    ///
    /// Remote-path contract: see [`Self::new`].
    pub fn new_with_config(
        dataset_path: impl AsRef<Path>,
        row_groups_per_batch: usize,
    ) -> GenericResult<Self> {
        Self::open_with_config(dataset_path, row_groups_per_batch)
    }

    /// The one constructor core: remote opens acquire the accepted
    /// policy's runtime *before* any store or client is constructed
    /// (nothing accepted is the named missing-policy refusal), and every
    /// later parquet fetch runs on that one runtime. Local paths never
    /// touch the storage owner.
    fn open_with_config(
        dataset_path: impl AsRef<Path>,
        row_groups_per_batch: usize,
    ) -> GenericResult<Self> {
        // Check if environment variable is set and use it as a fallback
        let row_groups_per_batch = if row_groups_per_batch > 0 {
            row_groups_per_batch
        } else {
            std::env::var("GWAS_ROW_GROUPS_PER_BATCH")
                .map(|v| v.parse::<usize>().unwrap_or(5))
                .unwrap_or(5)
        };

        let path_str = dataset_path.as_ref().to_str().ok_or("Invalid path")?;

        let (base_path, store, metadata) =
            if let Some(location) = empiroar_storage::parse_remote(path_str) {
                debug!(
                    "Remote dataset initialization ({}): bucket='{}', prefix='{}'",
                    location.scheme.uri_prefix(),
                    location.bucket,
                    location.prefix
                );

                // A remote open requires the accepted policy's runtime before
                // anything is constructed: nothing accepted is the named
                // missing-policy refusal (no store, client, or network side
                // effect exists on the way out), and the runtime is built
                // lazily from the policy exactly once — no path here can build
                // a pool of its own choosing.
                object_store_runtime()?;

                let remote_store = build_prefixed_object_store(&location)?;
                // The reference-used inference inside the parse reads
                // `conversion_report.json` through the same accepted policy as
                // the metadata read — the same shared runtime already held
                // above.
                let inference_storage: std::sync::Arc<dyn empiroar_storage::StorageBackend> =
                    empiroar_storage::create_storage_backend(path_str)
                        .map_err(|e| -> Box<dyn Error> { e })?;
                let metadata =
                    read_store_metadata(&remote_store, path_str, inference_storage.as_ref())?;

                (PathBuf::new(), Some(remote_store), metadata)
            } else {
                // Local filesystem: read the entire metadata file into memory in one
                // syscall (avoids BufReader's small chunked reads) and parse via
                // simd_json which is consistently 3-5x faster than serde_json on
                // ASCII-numeric JSON like our 452k sample-id list.
                let base_path = dataset_path.as_ref().to_path_buf();
                let metadata_path = base_path.join("metadata.json");
                let metadata_buf = std::fs::read(&metadata_path)
                    .map_err(|e| format!("Failed to read metadata file: {}", e))?;
                let metadata = crate::parquet_utils::parse_parquet_dataset_metadata(
                    metadata_buf,
                    path_str,
                    &empiroar_storage::LocalStorageBackend::new(),
                )
                .map_err(|e| format!("Failed to load dataset metadata: {}", e))?;

                (base_path, None, metadata)
            };

        Self::from_parsed_metadata(base_path, store, metadata, row_groups_per_batch)
    }

    /// A repository over parsed `metadata`, read from `base_path` or from
    /// `store`: its file map with repeated paths settled, the chromosome map
    /// and the sample index.
    fn from_parsed_metadata(
        base_path: PathBuf,
        store: Option<Arc<dyn ObjectStore>>,
        mut metadata: ParquetDatasetMetadata,
        row_groups_per_batch: usize,
    ) -> GenericResult<Self> {
        let repeats = crate::parquet_utils::drop_repeated_paths(&mut metadata.file_mappings)
            .map_err(|e| format!("Failed to load dataset metadata: {e}"))?;
        if !repeats.is_empty() {
            let counted = metadata.file_mappings.iter().all(|m| m.row_count > 0);
            if counted {
                metadata.total_entity_count =
                    metadata.file_mappings.iter().map(|m| m.row_count).sum();
            }
            log::warn!(
                "{}",
                crate::parquet_utils::repeated_paths_warning(
                    &repeats,
                    (!counted).then_some(metadata.total_entity_count)
                )
            );
        }

        let file_loader = if let Some(ref s) = store {
            ParquetFileLoader::new_remote(s.clone())
        } else {
            ParquetFileLoader::new_local(base_path.clone())
        };

        // Build chromosome to file mapping by scanning all files
        let mut chrom_file_map: HashMap<String, Vec<ChromosomeFileMapping>> = HashMap::new();

        for mapping in &metadata.file_mappings {
            chrom_file_map
                .entry(mapping.chrom.clone())
                .or_default()
                .push(mapping.clone());
        }

        // Sort chromosome file mappings by position for efficient range queries
        for mappings in chrom_file_map.values_mut() {
            mappings.sort_by(|a, b| a.min_pos.cmp(&b.min_pos));
        }

        // Build the unified sample index: master sample-id list + id->index
        // lookup, owned by `Arc<SampleIndex>` so downstream collaborators
        // (`SampleSet::from_sample_ids`, `CachedSampleFilter::new`) can borrow
        // the same lookup table instead of rebuilding it each time.
        let sample_index = Arc::new(SampleIndex::from_borrowed(&metadata.sample_ids));

        Ok(Self {
            base_path,
            metadata,
            chrom_file_map,
            row_groups_per_batch,
            sample_index,
            store,
            file_loader,
        })
    }

    /// A repository over a dataset whose `metadata.json` and files live in
    /// `store`, opened as a remote dataset is once its store is built.
    #[cfg(test)]
    pub(super) fn open_store_for_test(store: Arc<dyn ObjectStore>) -> GenericResult<Self> {
        let metadata = read_store_metadata(
            &store,
            "memory://dataset",
            &empiroar_storage::LocalStorageBackend::new(),
        )?;
        Self::from_parsed_metadata(PathBuf::new(), Some(store), metadata, 1)
    }

    /// Borrow the master sample index. Use this in preference to
    /// `metadata.sample_ids` whenever a caller needs id->index lookup.
    pub fn sample_index(&self) -> &Arc<SampleIndex> {
        &self.sample_index
    }

    /// Create a new parquet dataset from genotypes (private implementation)
    ///
    /// This is a private/internal function that creates a new dataset without requiring
    /// an existing repository instance. Use the DatasetBuilder for the public API.
    pub(super) fn create_dataset(
        genotypes: &[ETXRoaringGenotype],
        sample_ids: Vec<String>,
        output_path: &str,
        description: &str,
        rows_per_batch: Option<usize>,
        batches_per_file: Option<usize>,
        num_threads: Option<usize>,
        coding: crate::parquet_utils::DatasetCodingMetadata,
    ) -> GenericResult<usize> {
        let rows_written = crate::parquet_utils::write_genotypes_to_parquet_dataset(
            genotypes,
            sample_ids,
            output_path,
            description,
            rows_per_batch,
            batches_per_file,
            num_threads,
            coding,
        )?;

        Ok(rows_written)
    }

    /// Create a new parquet dataset with chromosome filtering (private implementation)
    ///
    /// This is a private/internal function that creates a new dataset with optional
    /// chromosome filtering without requiring an existing repository instance.
    /// Use the DatasetBuilder for the public API.
    pub(super) fn create_dataset_filtered(
        genotypes: &[ETXRoaringGenotype],
        sample_ids: Vec<String>,
        output_path: &str,
        description: &str,
        chromosome_filter: Option<&[String]>,
        rows_per_batch: Option<usize>,
        batches_per_file: Option<usize>,
        num_threads: Option<usize>,
        coding: crate::parquet_utils::DatasetCodingMetadata,
    ) -> GenericResult<usize> {
        let rows_written = crate::parquet_utils::write_genotypes_to_parquet_dataset_filtered(
            genotypes,
            sample_ids,
            output_path,
            description,
            chromosome_filter,
            rows_per_batch,
            batches_per_file,
            num_threads,
            coding,
        )?;

        Ok(rows_written)
    }
}
