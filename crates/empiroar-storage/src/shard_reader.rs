//! Byte-level access to one input shard, local or remote.
//!
//! # What this is for
//!
//! Every seekable genotype container the pipeline ingests has the same shape of
//! problem: the decoder wants `Read + Seek` over a byte stream, and an object
//! store offers neither. bgzf is the motivating case — a `VirtualPosition` is a
//! (block offset, within-block offset) pair, so seeking to one means seeking the
//! *underlying* file to the block offset — but it is not the only one. A BGEN
//! reader seeks to a variant block offset; a PGEN reader seeks to a record
//! offset resolved from the header's per-vblock table. A local file supplies
//! `Seek` natively; an object store does not, so [`RangeReader`] builds it out
//! of [`StorageBackend::read_range`].
//!
//! The alternative — staging every shard to local disk first — needs scratch
//! space proportional to the whole cohort, which is exactly what a
//! thousand-shard bulk ingest does not have. Staging remains available as an
//! explicit opt-in for networks too slow for per-batch round trips; see
//! [`RemoteAccess`].
//!
//! # Why it lives in `empiroar-storage`
//!
//! Nothing here knows what a variant is. The module's entire non-`std` surface is
//! [`StorageBackend`] — `read_range` for [`RangeReader`] and `copy_file_to_local`
//! for [`RemoteAccess::Stage`] — which this crate owns. It was written inside
//! `empiroar-vcf` because VCF was the first format to need it; keeping it there
//! would have forced a second and third format either to depend on the VCF crate
//! (dragging in a pinned `noodles`) or to reimplement ranged readahead.

use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::StorageBackend;

/// Default readahead window for [`RangeReader`].
///
/// Sized so the sequential index-building pass costs one ranged GET per 4 MiB
/// rather than one per bgzf block (a bgzf block holds at most 64 KiB
/// uncompressed, so per-block GETs would be ~64x the request count). Also the
/// per-reader memory floor, which is why it is not larger by default: a
/// `ReaderPool` holds one live reader per (worker, shard).
pub const DEFAULT_READ_BLOCK_BYTES: usize = 4 * 1024 * 1024;

/// How remote shard bytes are obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum RemoteAccess {
    /// Ranged reads straight from object storage. Needs no local scratch space,
    /// so it is the only mode that scales to a cohort larger than local disk.
    #[default]
    Range,
    /// Copy the whole object to the working directory first, then read it as a
    /// local file. Costs scratch space equal to the shard but turns every
    /// subsequent read into a local seek — worth it on a link too slow for
    /// per-batch round trips.
    Stage,
}

/// Where a shard's bytes live, and how to open a fresh reader over them.
///
/// Cloned per worker thread rather than shared: a format reader carries a cursor
/// (a bgzf reader's is a `VirtualPosition`), so concurrent windows of the same
/// shard must not share one. Cloning a handle is cheap (a path, or an `Arc` and a
/// URI); opening a reader from it is not, which is why callers pool them per
/// (worker, shard) — `empiroar_vcf::source` is the incumbent example.
#[derive(Clone)]
pub enum ShardHandle {
    /// A local path, read through a plain `File`. No indirection and no
    /// readahead buffer beyond the `BufReader` — the OS page cache is better at
    /// this than we are.
    Local(PathBuf),
    /// An object-store URI, read through [`RangeReader`].
    Remote {
        storage: Arc<dyn StorageBackend>,
        uri: String,
        len: u64,
        block_bytes: usize,
    },
}

impl fmt::Debug for ShardHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Local(path) => f.debug_tuple("Local").field(path).finish(),
            Self::Remote { uri, len, .. } => f
                .debug_struct("Remote")
                .field("uri", uri)
                .field("len", len)
                .finish_non_exhaustive(),
        }
    }
}

impl ShardHandle {
    /// A handle for a local path. Errors if the file cannot be stat'd, so a
    /// missing shard is reported at planning time rather than mid-decode.
    pub fn local(path: impl Into<PathBuf>) -> io::Result<Self> {
        let path = path.into();
        let _ = std::fs::metadata(&path)?;
        Ok(Self::Local(path))
    }

    /// A handle for a remote URI. The length is fetched once here so
    /// [`RangeReader`] can answer `SeekFrom::End` without a per-seek HEAD.
    pub fn remote(
        storage: Arc<dyn StorageBackend>,
        uri: impl Into<String>,
        block_bytes: usize,
    ) -> io::Result<Self> {
        let uri = uri.into();
        let len = storage
            .file_size(&uri)
            .map_err(|e| io::Error::other(format!("failed to size {uri}: {e}")))?;
        Ok(Self::Remote {
            storage,
            uri,
            len,
            block_bytes: block_bytes.max(1),
        })
    }

    /// A stable identifier for this shard, used in error messages, in the
    /// deterministic shard ordering, and as the sidecar naming base.
    pub fn uri(&self) -> String {
        match self {
            Self::Local(path) => path.to_string_lossy().into_owned(),
            Self::Remote { uri, .. } => uri.clone(),
        }
    }

    /// Total compressed length in bytes.
    pub fn len(&self) -> io::Result<u64> {
        match self {
            Self::Local(path) => Ok(std::fs::metadata(path)?.len()),
            Self::Remote { len, .. } => Ok(*len),
        }
    }

    pub fn is_empty(&self) -> io::Result<bool> {
        Ok(self.len()? == 0)
    }

    /// An opaque tag that changes when the shard's bytes change.
    ///
    /// Used only for equality, to decide whether a cached sidecar still
    /// describes this file. `Ok(None)` means the backend cannot supply one, in
    /// which case a caller has size alone to go on — see
    /// `empiroar_vcf::index::ShardFingerprint`, which records exactly that
    /// distinction rather than papering over it.
    pub fn version_tag(&self) -> io::Result<Option<String>> {
        match self {
            Self::Local(path) => {
                let modified = std::fs::metadata(path)?.modified()?;
                Ok(Some(match modified.duration_since(std::time::UNIX_EPOCH) {
                    Ok(d) => format!("mtime:{}", d.as_nanos()),
                    Err(e) => format!("mtime:-{}", e.duration().as_nanos()),
                }))
            }
            Self::Remote { storage, uri, .. } => storage
                .file_version_tag(uri)
                .map_err(|e| io::Error::other(format!("failed to version {uri}: {e}"))),
        }
    }

    /// Open a fresh byte reader positioned at offset 0.
    ///
    /// Boxed because the two arms have different types and the caller only ever
    /// wants `Read + Seek`; the dynamic dispatch cost is per *read call on a
    /// buffer*, not per byte, and is invisible next to bgzf inflation.
    pub fn open(&self) -> io::Result<Box<dyn ReadSeek>> {
        match self {
            Self::Local(path) => Ok(Box::new(BufReader::with_capacity(
                64 * 1024,
                File::open(path)?,
            ))),
            Self::Remote {
                storage,
                uri,
                len,
                block_bytes,
            } => Ok(Box::new(RangeReader::new(
                Arc::clone(storage),
                uri.clone(),
                *len,
                *block_bytes,
            ))),
        }
    }
}

/// The capability set bgzf needs from an underlying byte source.
pub trait ReadSeek: Read + Seek + Send {}
impl<T: Read + Seek + Send> ReadSeek for T {}

/// `Read + Seek` over an object-store object, backed by ranged GETs and a single
/// readahead block.
///
/// One block is cached, not a window of blocks: the two access patterns that
/// matter are a forward sequential scan (index building) and a seek followed by
/// a short forward read (a batch), and both are served by one block plus at most
/// one refill. A multi-block cache would add eviction policy for no measured
/// gain, while costing the per-reader memory that the reader pool multiplies by
/// worker count.
pub struct RangeReader {
    storage: Arc<dyn StorageBackend>,
    uri: String,
    len: u64,
    block_bytes: usize,
    /// Logical stream position, which may sit outside the cached block.
    pos: u64,
    /// Cached bytes, and the object offset they start at. Empty until the first
    /// read; `block_start` is meaningless while `block` is empty.
    block: Vec<u8>,
    block_start: u64,
}

impl RangeReader {
    pub fn new(
        storage: Arc<dyn StorageBackend>,
        uri: String,
        len: u64,
        block_bytes: usize,
    ) -> Self {
        Self {
            storage,
            uri,
            len,
            block_bytes: block_bytes.max(1),
            pos: 0,
            block: Vec::new(),
            block_start: 0,
        }
    }

    pub fn uri(&self) -> &str {
        &self.uri
    }

    /// Object length in bytes.
    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Bytes of the cached block at or after `self.pos`, refilling if `pos` is
    /// outside it. An empty slice means end of object.
    fn cached_at_pos(&mut self) -> io::Result<&[u8]> {
        if self.pos >= self.len {
            return Ok(&[]);
        }

        let block_end = self.block_start.saturating_add(self.block.len() as u64);
        let hit = !self.block.is_empty() && self.pos >= self.block_start && self.pos < block_end;

        if !hit {
            // Align the fetch to a multiple of `block_bytes` so a sequential
            // scan issues each range exactly once instead of re-fetching
            // overlapping windows every time the cursor crosses a boundary.
            let aligned = (self.pos / self.block_bytes as u64) * self.block_bytes as u64;
            let want = usize::try_from(self.len - aligned)
                .unwrap_or(self.block_bytes)
                .min(self.block_bytes);
            let bytes = self
                .storage
                .read_range(&self.uri, aligned, want)
                .map_err(|e| {
                    io::Error::other(format!(
                        "range read of {} bytes at offset {} in {} failed: {e}",
                        want, aligned, self.uri
                    ))
                })?;
            if bytes.is_empty() {
                // The object is shorter than `len` claimed — it was truncated or
                // replaced under us. Reporting EOF here would hand the decoder a
                // silently short stream, so it is an error.
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!(
                        "{} returned no bytes at offset {} though its length is {}; \
                         the object changed while it was being read",
                        self.uri, aligned, self.len
                    ),
                ));
            }
            self.block = bytes;
            self.block_start = aligned;
        }

        let offset = usize::try_from(self.pos - self.block_start).unwrap_or(usize::MAX);
        Ok(self.block.get(offset..).unwrap_or(&[]))
    }
}

impl Read for RangeReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let available = self.cached_at_pos()?;
        if available.is_empty() {
            return Ok(0);
        }
        let n = available.len().min(buf.len());
        buf[..n].copy_from_slice(&available[..n]);
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for RangeReader {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        // Seeking past the end is legal for a reader (the subsequent read
        // reports EOF); seeking to a negative offset is not, and must be an
        // error rather than a wrap to a huge position.
        let target = match from {
            SeekFrom::Start(offset) => offset,
            SeekFrom::End(delta) => checked_offset(self.len, delta)?,
            SeekFrom::Current(delta) => checked_offset(self.pos, delta)?,
        };
        self.pos = target;
        Ok(target)
    }

    fn stream_position(&mut self) -> io::Result<u64> {
        Ok(self.pos)
    }
}

fn checked_offset(base: u64, delta: i64) -> io::Result<u64> {
    let target = if delta >= 0 {
        base.checked_add(delta as u64)
    } else {
        base.checked_sub(delta.unsigned_abs())
    };
    target.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("seek to an invalid position: {base} offset by {delta}"),
        )
    })
}

/// Resolve one input path into a [`ShardHandle`], honouring `access`.
///
/// `stage_dir` is only consulted for [`RemoteAccess::Stage`]; the caller owns
/// its lifetime (in convert, a `TempWorkspaceGuard`), because a staged file must
/// outlive every reader opened over it.
pub fn open_shard(
    uri: &str,
    storage: &Arc<dyn StorageBackend>,
    access: RemoteAccess,
    block_bytes: usize,
    stage_dir: Option<&Path>,
) -> io::Result<ShardHandle> {
    if !crate::is_remote(uri) {
        return ShardHandle::local(uri);
    }
    match access {
        RemoteAccess::Range => ShardHandle::remote(Arc::clone(storage), uri, block_bytes),
        RemoteAccess::Stage => {
            let dir = stage_dir.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "staging was requested but no working directory was supplied",
                )
            })?;
            std::fs::create_dir_all(dir)?;
            let local = dir.join(staged_file_name(uri));
            storage
                .copy_file_to_local(uri, &local)
                .map_err(|e| io::Error::other(format!("failed to stage {uri}: {e}")))?;
            ShardHandle::local(local)
        }
    }
}

/// Deterministic local name for a staged object.
///
/// Deterministic so a re-run inside the same working directory reuses the staged
/// copy, and prefixed with a hash of the full URI so two shards with the same
/// basename in different prefixes cannot collide — a real case for
/// `s3://bucket/cohortA/chr1.vcf.gz` alongside `.../cohortB/chr1.vcf.gz`.
fn staged_file_name(uri: &str) -> String {
    let basename = uri.rsplit('/').next().unwrap_or(uri);
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in uri.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x1000_0000_01b3);
    }
    format!("{hash:016x}-{basename}")
}
