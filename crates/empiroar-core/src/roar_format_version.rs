//! On-disk `.roar` format version and reader compatibility policy.
//!
//! The format version is the single source of truth for whether a binary can
//! interpret a dataset's schema and bitmap semantics. It is distinct from
//! `package_version` (which records the release that last touched metadata and
//! changes every release even when the on-disk contract is unchanged).
//!
//! Compatibility policy (Hail-style):
//! - Backward-compatible reads: a reader opens any dataset whose version is at
//!   or below [`READER_MAX_ROAR_FORMAT_VERSION`], applying per-version read
//!   shims where the physical layout changed (e.g. the v2 `id` -> v3
//!   `genetic_entity_id` column fallback).
//! - Not forward-compatible: opening a dataset newer than the reader supports
//!   fails loudly ([`check_reader_compatibility`]) instead of silently
//!   misinterpreting bitmap semantics.
//! - No mixed-version writes: the writer always emits partitions at
//!   [`CURRENT_ROAR_FORMAT_VERSION`], and appending onto a dataset stamped at a
//!   different version is refused. A single dataset therefore never interleaves
//!   partitions with incompatible on-disk layouts. To add partitions to an
//!   older dataset, re-convert it (or overwrite), which re-stamps every
//!   partition at the current version. Reading the older dataset in place
//!   remains supported via the read shims above.
//!
//! Version map:
//! - `1` — legacy / Tier-C: core parquet columns; `encoded_homs` holds ALT
//!   homs; `minor_allele_encoded` absent or false.
//! - `2` — orientation columns (`encoded_allele_is_alt`, `encoded_allele_flip`),
//!   optional `info` struct, Tier-A minor-allele bitmap encoding when
//!   `minor_allele_encoded=true`.
//! - `3` — genotype identity column renamed `id` -> `genetic_entity_id`
//!   (entity-typing vocabulary). Readers accept v2 datasets by
//!   falling back to the legacy `id` column when `genetic_entity_id` is absent,
//!   so no re-conversion is required.

use std::fmt;

/// Version stamped onto metadata written by this binary.
pub const CURRENT_ROAR_FORMAT_VERSION: u32 = 3;

/// Highest on-disk format version this binary can read.
pub const READER_MAX_ROAR_FORMAT_VERSION: u32 = 3;

/// Version assumed when `roar_format_version` is absent (pre-versioning datasets).
pub const LEGACY_ROAR_FORMAT_VERSION: u32 = 1;

/// `#[serde(default = ...)]` target: legacy datasets without the field read as v1.
pub const fn legacy_roar_format_version() -> u32 {
    LEGACY_ROAR_FORMAT_VERSION
}

/// A dataset's on-disk format version exceeds what this binary can read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncompatibleRoarFormatVersion {
    pub found: u32,
    pub reader_max: u32,
}

impl fmt::Display for IncompatibleRoarFormatVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "incompatible .roar format version: reader supports <= {}, dataset is {}; upgrade empiroar",
            self.reader_max, self.found
        )
    }
}

impl std::error::Error for IncompatibleRoarFormatVersion {}

/// Reject datasets newer than [`READER_MAX_ROAR_FORMAT_VERSION`].
#[inline]
pub fn check_reader_compatibility(found: u32) -> Result<(), IncompatibleRoarFormatVersion> {
    if found > READER_MAX_ROAR_FORMAT_VERSION {
        Err(IncompatibleRoarFormatVersion {
            found,
            reader_max: READER_MAX_ROAR_FORMAT_VERSION,
        })
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_within_reader_max() {
        assert!(CURRENT_ROAR_FORMAT_VERSION <= READER_MAX_ROAR_FORMAT_VERSION);
    }

    #[test]
    fn legacy_default_is_one() {
        assert_eq!(legacy_roar_format_version(), 1);
    }

    #[test]
    fn reader_accepts_legacy_and_current() {
        assert!(check_reader_compatibility(LEGACY_ROAR_FORMAT_VERSION).is_ok());
        assert!(check_reader_compatibility(CURRENT_ROAR_FORMAT_VERSION).is_ok());
    }

    #[test]
    fn reader_rejects_too_new() {
        let err = check_reader_compatibility(READER_MAX_ROAR_FORMAT_VERSION + 1).unwrap_err();
        assert_eq!(err.found, READER_MAX_ROAR_FORMAT_VERSION + 1);
        assert_eq!(err.reader_max, READER_MAX_ROAR_FORMAT_VERSION);
    }
}
