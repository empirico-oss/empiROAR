//! Compare-and-swap (conditional write) primitives for [`StorageBackend`].
//!
//! These types support race-free metadata commits from concurrent writers
//! targeting one dataset. A writer reads an object together with
//! its [`ObjectVersion`], merges in its own contribution, then writes back
//! *conditionally*: the write lands only if the object is unchanged since the
//! read (or, for the first writer, only if the object does not yet exist).
//!
//! ## Version token semantics
//!
//! [`ObjectVersion`] is opaque. Two representations exist so each backend uses
//! its native precondition mechanism:
//!
//! - **object stores** (GCS/S3): the object's `e_tag`/`version`, matched via
//!   `object_store`'s `PutMode::Update`.
//! - **local FS / in-memory**: a content hash of the bytes read.
//!
//! Content-hash tokens carry a benign ABA property: if the object is rewritten
//! to different bytes and then back to the exact bytes a writer read, that
//! writer's CAS succeeds. This is sound for the metadata-commit use case
//! because the merged result is a pure function of the base bytes — applying
//! the merge onto identical base bytes yields the identical result, so no
//! update is lost. Do not reuse these tokens where ABA would matter.
//!
//! [`StorageBackend`]: crate::StorageBackend

use std::error::Error;
use std::fmt;

/// Object bytes paired with the [`ObjectVersion`] identifying the revision
/// they were read at. Returned by
/// [`StorageBackend::read_file_with_version`](crate::StorageBackend::read_file_with_version).
pub type VersionedRead = (Vec<u8>, ObjectVersion);

/// Opaque version token identifying a specific revision of a stored object.
///
/// Obtained from [`StorageBackend::read_file_with_version`] and passed back to
/// [`StorageBackend::write_file_conditional`] to perform a compare-and-swap.
/// Tokens are only meaningful to the backend that produced them.
///
/// [`StorageBackend::read_file_with_version`]: crate::StorageBackend::read_file_with_version
/// [`StorageBackend::write_file_conditional`]: crate::StorageBackend::write_file_conditional
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectVersion {
    repr: VersionRepr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum VersionRepr {
    /// Object-store precondition: HTTP entity tag and/or version id.
    Etag {
        e_tag: Option<String>,
        version: Option<String>,
    },
    /// Local/in-memory precondition: a hash of the object's bytes.
    ContentHash(u64),
}

impl ObjectVersion {
    /// Build a token from an object store's `e_tag`/`version` metadata.
    pub(crate) fn from_etag(e_tag: Option<String>, version: Option<String>) -> Self {
        Self {
            repr: VersionRepr::Etag { e_tag, version },
        }
    }

    /// Build a content-hash token from the bytes just read.
    pub(crate) fn from_content(bytes: &[u8]) -> Self {
        Self {
            repr: VersionRepr::ContentHash(content_hash(bytes)),
        }
    }

    /// Object-store `(e_tag, version)` if this is an e-tag token.
    pub(crate) fn as_etag(&self) -> Option<(Option<String>, Option<String>)> {
        match &self.repr {
            VersionRepr::Etag { e_tag, version } => Some((e_tag.clone(), version.clone())),
            VersionRepr::ContentHash(_) => None,
        }
    }

    /// Content hash if this is a content-hash token.
    pub(crate) fn as_content_hash(&self) -> Option<u64> {
        match self.repr {
            VersionRepr::ContentHash(h) => Some(h),
            VersionRepr::Etag { .. } => None,
        }
    }
}

/// Stable FNV-1a 64-bit hash. Deterministic across processes and builds, so
/// content-hash tokens produced by one writer are comparable by another.
pub(crate) fn content_hash(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// Failure modes of [`StorageBackend::write_file_conditional`].
///
/// The two precondition variants are distinguished from genuine I/O failures so
/// a commit loop can retry on [`PreconditionFailed`](Self::PreconditionFailed)
/// (re-read, re-merge, re-CAS) and surface [`AlreadyExists`](Self::AlreadyExists)
/// as a caller-visible claim conflict, while treating [`Storage`](Self::Storage)
/// as fatal.
#[derive(Debug)]
pub enum ConditionalWriteError {
    /// Create-mode write (`expected == None`) found an existing object.
    AlreadyExists,
    /// CAS write (`expected == Some(_)`) found the object changed or absent.
    PreconditionFailed,
    /// The underlying storage operation failed for another reason.
    Storage(Box<dyn Error + Send + Sync>),
}

impl fmt::Display for ConditionalWriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyExists => write!(f, "object already exists"),
            Self::PreconditionFailed => {
                write!(f, "object changed since it was read (precondition failed)")
            }
            Self::Storage(err) => write!(f, "storage error during conditional write: {err}"),
        }
    }
}

impl Error for ConditionalWriteError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Storage(err) => Some(err.as_ref()),
            Self::AlreadyExists | Self::PreconditionFailed => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_hash_is_deterministic_and_distinguishes_bytes() {
        assert_eq!(content_hash(b"hello"), content_hash(b"hello"));
        assert_ne!(content_hash(b"hello"), content_hash(b"hell0"));
        // Empty input hashes to the FNV offset basis.
        assert_eq!(content_hash(b""), 0xcbf2_9ce4_8422_2325);
    }

    #[test]
    fn content_version_round_trips_and_compares_by_bytes() {
        let v1 = ObjectVersion::from_content(b"abc");
        let v2 = ObjectVersion::from_content(b"abc");
        let v3 = ObjectVersion::from_content(b"abd");
        assert_eq!(v1, v2);
        assert_ne!(v1, v3);
        assert_eq!(v1.as_content_hash(), Some(content_hash(b"abc")));
        assert!(v1.as_etag().is_none());
    }

    #[test]
    fn etag_version_exposes_etag_not_content_hash() {
        let v = ObjectVersion::from_etag(Some("etag-1".to_string()), None);
        assert_eq!(v.as_etag(), Some((Some("etag-1".to_string()), None)));
        assert!(v.as_content_hash().is_none());
    }
}
