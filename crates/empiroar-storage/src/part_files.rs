//! Naming conventions for `part-*.parquet` files in a partition directory.
//!
//! Appending writers need the next unused part index. The scan is shared by
//! `empiroar-genotype-io` (`get_next_file_index_with_storage`) and
//! `empiroar-variant-ops` (`next_part_index`), which both delegate here.

use crate::backend::StorageBackend;
use std::error::Error;

/// Filename prefix for numbered parquet part files.
pub const PART_FILE_PREFIX: &str = "part-";

/// Parse the numeric index out of a `part-<index>.parquet` file name.
///
/// Returns `None` for any other name, including a non-numeric or negative
/// index. Zero padding is accepted (`part-00000007.parquet` → `7`), so the
/// zero-padded and unpadded conventions in use across the workspace both scan
/// correctly.
pub fn parse_part_index(file_name: &str) -> Option<usize> {
    file_name
        .strip_prefix(PART_FILE_PREFIX)
        .and_then(|rest| rest.strip_suffix(".parquet"))
        .and_then(|index| index.parse::<usize>().ok())
}

/// Next unused `part-*` index in `dir`: `max(existing) + 1`, or `0` when the
/// directory holds no numbered part files.
///
/// Non-`part-*` parquet files (`data.parquet`, `offsets-<uuid>.parquet`) are
/// ignored, so a directory written by a different naming convention yields `0`.
///
/// Requires [`StorageBackend::list_directory`], which
/// [`crate::InMemoryStorageBackend`] does not implement.
pub fn next_part_index(
    storage: &dyn StorageBackend,
    dir: &str,
) -> Result<usize, Box<dyn Error + Send + Sync>> {
    let entries = storage.list_directory(dir)?;
    let max_index = entries
        .iter()
        .filter_map(|entry| parse_part_index(entry))
        .max();
    Ok(max_index.map(|index| index + 1).unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::LocalStorageBackend;

    #[test]
    fn parses_padded_and_unpadded_indices() {
        assert_eq!(parse_part_index("part-0.parquet"), Some(0));
        assert_eq!(parse_part_index("part-7.parquet"), Some(7));
        assert_eq!(parse_part_index("part-00000007.parquet"), Some(7));
    }

    #[test]
    fn rejects_other_names() {
        assert_eq!(parse_part_index("data.parquet"), None);
        assert_eq!(parse_part_index("part-x.parquet"), None);
        assert_eq!(parse_part_index("part--1.parquet"), None);
        assert_eq!(parse_part_index("part-3.parquet.tmp"), None);
        assert_eq!(parse_part_index("offsets-abc.parquet"), None);
    }

    #[test]
    fn next_index_is_zero_for_empty_or_unnumbered_dir() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();
        assert_eq!(next_part_index(&storage, dir).unwrap(), 0);

        std::fs::write(temp.path().join("data.parquet"), b"x").unwrap();
        assert_eq!(next_part_index(&storage, dir).unwrap(), 0);
    }

    #[test]
    fn next_index_follows_max_existing_part() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();

        std::fs::write(temp.path().join("part-0.parquet"), b"x").unwrap();
        std::fs::write(temp.path().join("part-00000004.parquet"), b"x").unwrap();
        std::fs::write(temp.path().join("metadata.json"), b"{}").unwrap();

        assert_eq!(next_part_index(&storage, dir).unwrap(), 5);
    }

    #[test]
    fn next_index_propagates_listing_failure() {
        let storage = LocalStorageBackend::new();

        // NUL forces a metadata failure without relying on filesystem permissions.
        let err = next_part_index(&storage, "occupied\0part-scan-denied-by-nul")
            .expect_err("a listing failure must not read as an empty directory");

        assert!(
            err.source().is_some(),
            "the I/O failure must remain reachable as the error source"
        );
    }
}
