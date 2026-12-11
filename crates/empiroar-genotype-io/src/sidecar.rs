//! Sidecar persistence for formats whose container is sequential.
//!
//! # What a sidecar is for
//!
//! [`GenotypeBatchSource::next_batch`] is stateless random access by
//! chromosome-local emitted-row ordinal, and the parquet writer derives its
//! whole work plan from row counts it must know before writing anything. A
//! bgzipped VCF and a BGEN variant stream both offer neither: they are
//! sequential, and neither records how many ROAR rows it will yield.
//!
//! The answer in both cases is one sequential pass that records a row count and
//! a byte anchor every `stride` rows, cached beside the shard so the second run
//! skips the scan. This module owns the parts of that arrangement that have
//! nothing to do with any particular format: where the cache file goes, what
//! evidence proves it still describes its shard, and the discipline that a
//! cache is never allowed to fail a run.
//!
//! # What lives here and what does not
//!
//! Here: the file naming, [`SidecarPolicy`], [`SourceFingerprint`], and the
//! load/store pair. All of it is format-blind.
//!
//! Not here: the anchors themselves, and the scan that produces them. What an
//! anchor *means* is format semantics — a VCF anchor carries a bgzf virtual
//! position and a multiallelic row offset, a BGEN anchor carries a variant
//! block offset — and a shared type spanning both would be a union of two
//! vocabularies with no common operation. Each format crate owns its anchor
//! type and its scanner, and hands the result here as an opaque payload.
//!
//! [`GenotypeBatchSource::next_batch`]: crate::parquet_utils::GenotypeBatchSource::next_batch

use std::io;
use std::path::Path;

use empiroar_storage::shard_reader::ShardHandle;
use empiroar_storage::StorageBackend;
use log::{debug, warn};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

/// Suffix appended to a shard URI to name its sidecar.
///
/// One extension for every format rather than one each: the sidecar is keyed by
/// the shard it sits beside, so `cohort.vcf.gz.roaridx` and `cohort.bgen.roaridx`
/// already cannot collide. [`SourceFingerprint::format_tag`] is what stops a
/// sidecar being read as another format's, and it does so by content rather
/// than by filename, which also covers a file that was renamed.
pub const SIDECAR_EXTENSION: &str = "roaridx";

/// The default sidecar location for a shard: its own URI plus
/// [`SIDECAR_EXTENSION`].
///
/// Beside the shard rather than in a central cache directory so a sidecar
/// travels with the data it describes, and so two runs over the same cohort
/// share one without being told where to look.
pub fn sidecar_uri_for(shard_uri: &str) -> String {
    format!("{shard_uri}.{SIDECAR_EXTENSION}")
}

/// Where a shard's sidecar goes when its own prefix cannot be written to.
///
/// A read-only input mount is the ordinary case, not an exception, so this
/// location has to be one the load path also looks at — a cache written where
/// nobody looks is worse than no cache, because it costs the write and still
/// re-scans every run.
///
/// The name is a digest of the shard URI *plus* its basename: the basename alone
/// collides between two cohorts' `chr1.vcf.gz`, and under a glob like
/// `s3://bucket/*/chr1.vcf.gz` that collision is two threads writing one path in
/// a single run. The digest keeps it unique; the basename keeps the directory
/// legible. FNV-1a rather than `DefaultHasher` because the name must be
/// identical on the next run, and on the next Rust release.
pub fn working_dir_sidecar_for(dir: &Path, shard_uri: &str) -> String {
    let basename = shard_uri
        .rsplit('/')
        .next()
        .filter(|name| !name.is_empty())
        .unwrap_or("shard");
    let digest = format!("{:016x}", fnv1a64(shard_uri.as_bytes()));
    dir.join(format!("{digest}-{basename}.{SIDECAR_EXTENSION}"))
        .to_string_lossy()
        .into_owned()
}

/// FNV-1a, hand-rolled so the digest is stable across Rust releases.
///
/// Two callers depend on that stability for different reasons: the
/// working-directory sidecar name has to be the same on every run for the cache
/// to be worth having, and a format's decode-policy digest is compared against
/// one written by an earlier build.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hasher = Fnv1a64::new();
    hasher.write(bytes);
    hasher.finish()
}

/// Incremental [`fnv1a64`]: feeding the same bytes in any number of `write`
/// calls gives the same digest as one call over their concatenation.
///
/// Deliberately not a [`std::hash::Hasher`]: that trait's integer methods
/// write native-endian bytes, which would make a stored digest differ
/// between platforms. Callers encode integers themselves, little-endian.
#[derive(Debug, Clone)]
pub struct Fnv1a64(u64);

impl Fnv1a64 {
    pub const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    pub fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    pub fn finish(&self) -> u64 {
        self.0
    }
}

impl Default for Fnv1a64 {
    fn default() -> Self {
        Self::new()
    }
}

/// How aggressively to use the on-disk anchor cache.
///
/// Shared vocabulary rather than one enum per format: the four behaviours are a
/// property of caching, not of VCF or BGEN, and a second copy would be a second
/// place for `Auto` to stop meaning what it says.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SidecarPolicy {
    /// Reuse a matching sidecar; build and try to write one otherwise. Default.
    #[default]
    Auto,
    /// Like `Auto`, but a failure to write the sidecar is an error rather than a
    /// warning — for a pipeline that means to pay the indexing cost once.
    Write,
    /// Reuse a matching sidecar, never write one. For a read-only input mount,
    /// or a shared prefix that should not accumulate files.
    ReadOnly,
    /// Never read and never write. Escape hatch for a filesystem whose mtime
    /// granularity is too coarse to detect a same-size edit within one tick.
    Off,
}

impl SidecarPolicy {
    /// Whether a matching sidecar may be reused.
    pub fn reads(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Whether a freshly built index may be cached.
    pub fn writes(self) -> bool {
        matches!(self, Self::Auto | Self::Write)
    }
}

/// Evidence that a sidecar still describes the file it was built from.
///
/// Equality of the whole struct is the reuse test. Every field is load-bearing:
/// the bytes may change (`size_bytes`, `version_tag`), the meaning of an anchor
/// may change (`format_version`), the number of rows a record produces may
/// change (`policy`) — and that last one leaves the file untouched, which is
/// exactly the case a file-only fingerprint would miss.
///
/// The serialized field names are fixed by the VCF sidecar shape that predates
/// this module and is pinned to a literal by
/// `the_serialized_sidecar_shape_is_pinned_to_a_literal`. `format_tag` is
/// `#[serde(default)]` so a sidecar written before it existed still loads, and
/// reads as the empty string — which no format claims, so such a sidecar is
/// rebuilt rather than misread.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceFingerprint {
    /// Shard length in bytes.
    pub size_bytes: u64,
    /// Backend version tag, or `None` when the backend cannot supply one.
    ///
    /// `None` is recorded rather than substituted so a `None`-to-`Some`
    /// transition (a backend gaining the capability) invalidates the sidecar
    /// instead of being read as a match.
    pub version_tag: Option<String>,
    /// The owning format's sidecar layout version at write time.
    pub format_version: u32,
    /// The owning format's decode-policy digest at write time.
    pub policy: String,
    /// Which format wrote this sidecar.
    ///
    /// Guards the one case the other fields cannot: two formats sharing
    /// [`SIDECAR_EXTENSION`], where a size-and-mtime match would otherwise let
    /// one crate deserialize the other's anchors into its own shape.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub format_tag: String,
}

impl SourceFingerprint {
    /// Fingerprint the shard as it is right now.
    ///
    /// `policy` is the caller's own decode-policy digest, because only the
    /// format knows which of its options change the row count.
    pub fn capture(
        shard: &ShardHandle,
        format_tag: &str,
        format_version: u32,
        policy: String,
    ) -> io::Result<Self> {
        Ok(Self {
            size_bytes: shard.len()?,
            version_tag: shard.version_tag()?,
            format_version,
            policy,
            format_tag: format_tag.to_string(),
        })
    }
}

/// Read and deserialize a sidecar, returning `Ok(None)` when it cannot be used.
///
/// A sidecar is a cache, so every reason not to trust one — absent, unreadable,
/// malformed — resolves to "rebuild it", never to a failed run. Staleness is the
/// caller's to judge, because only it can compare a [`SourceFingerprint`]
/// against the shard.
///
/// The distinction is logged: "the sidecar was silently ignored every time" and
/// "the sidecar was used" have very different performance and are otherwise
/// indistinguishable from the outside.
pub fn load_sidecar<T: DeserializeOwned>(
    storage: &dyn StorageBackend,
    sidecar_uri: &str,
) -> io::Result<Option<T>> {
    let exists = storage
        .file_exists(sidecar_uri)
        .map_err(|e| io::Error::other(format!("failed to probe {sidecar_uri}: {e}")))?;
    if !exists {
        return Ok(None);
    }

    let bytes = match storage.read_file(sidecar_uri) {
        Ok(bytes) => bytes,
        Err(e) => {
            warn!("ignoring unreadable index sidecar {sidecar_uri}: {e}");
            return Ok(None);
        }
    };
    match serde_json::from_slice(&bytes) {
        Ok(value) => Ok(Some(value)),
        Err(e) => {
            warn!("ignoring malformed index sidecar {sidecar_uri}: {e}");
            Ok(None)
        }
    }
}

/// Serialize and write a sidecar.
///
/// Callers treat failure as non-fatal under [`SidecarPolicy::Auto`] — a
/// read-only shard directory is normal, and losing the cache is not losing the
/// run.
pub fn store_sidecar<T: Serialize>(
    value: &T,
    storage: &dyn StorageBackend,
    sidecar_uri: &str,
) -> io::Result<()> {
    let bytes = serde_json::to_vec(value)
        .map_err(|e| io::Error::other(format!("failed to serialize index: {e}")))?;
    storage
        .write_file(sidecar_uri, bytes)
        .map_err(|e| io::Error::other(format!("failed to write {sidecar_uri}: {e}")))
}

/// Note in the log why a cached sidecar was rejected.
///
/// A helper rather than a bare `debug!` at each call site so the two formats
/// report a rebuild the same way, which is what makes the log greppable when a
/// cohort is unexpectedly slow.
pub fn log_sidecar_rejected(shard_uri: &str, sidecar_uri: &str, reason: &str) {
    debug!("rebuilding index for {shard_uri}: sidecar {sidecar_uri} {reason}");
}
