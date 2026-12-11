//! Partition scanning utilities for detecting existing partitions.
//!
//! This module provides efficient scanning of partitioned output directories
//! to determine which partitions already exist. It's optimized for cloud storage
//! with prefix-based listing that reduces API calls from O(partitions) to O(1).

use log::debug;
use std::collections::HashSet;
use std::error::Error;
use std::path::Path;

use super::backend::{LocalStorageBackend, StorageBackend};

/// Scan output directory and return set of existing partition keys using a storage backend.
///
/// Uses prefix-based listing for optimal performance with cloud storage.
/// A single API call retrieves all objects, then parses paths to extract partition keys.
/// This reduces API calls from O(partitions) to O(1) for GCS/S3.
///
/// # Arguments
/// * `root_dir` - Root directory to scan
/// * `partition_columns` - Expected partition columns in order (e.g., ["sample_set_id", "chrom", "phenotype_id"])
/// * `storage` - Storage backend to use for filesystem operations
///
/// # Returns
/// HashSet of partition key strings (e.g., "sample_set_id=EUR/chrom=1/phenotype_id=pheno1")
///
/// # Errors
///
/// Returns an error if the underlying listing fails. See
/// [`scan_existing_partitions_prefix_based`] for why this is never degraded to
/// an empty set.
///
/// # Performance Note
///
/// For 660k partitions, this approach uses 1 streaming API call instead of ~660k recursive calls.
/// See `scan_existing_partitions_prefix_based` for implementation details.
pub fn scan_existing_partitions_with_storage(
    root_dir: &str,
    partition_columns: &[String],
    storage: &dyn StorageBackend,
) -> Result<HashSet<String>, Box<dyn Error + Send + Sync>> {
    // Use prefix-based scanning for optimal cloud storage performance
    scan_existing_partitions_prefix_based(root_dir, partition_columns, storage)
}

/// Scan output directory using local filesystem (backward compatibility).
///
/// # Errors
///
/// Returns an error if the directory walk fails (a missing root is not an
/// error; it lists as empty).
pub fn scan_existing_partitions(
    root_dir: &Path,
    partition_columns: &[String],
) -> Result<HashSet<String>, Box<dyn Error + Send + Sync>> {
    let storage = LocalStorageBackend::new();
    let root_str = root_dir.to_string_lossy().to_string();
    scan_existing_partitions_with_storage(&root_str, partition_columns, &storage)
}

/// Scan existing partitions using prefix-based listing (optimized for cloud storage).
///
/// Instead of recursively listing directories (O(partitions) API calls for GCS),
/// this uses a single prefix list to get all .parquet files, then extracts
/// partition keys from the file paths.
///
/// # Performance
///
/// For 660k partitions:
/// - Recursive approach: ~660,000+ API calls (one per directory at each level)
/// - Prefix approach: 1 streaming API call
///
/// # How it works
///
/// 1. Single API call lists ALL objects under the root prefix
/// 2. Filters to only .parquet files
/// 3. Extracts partition keys from file paths by parsing directory structure
///
/// # Example
///
/// For file path "sample_set_id=EUR/chrom=1/phenotype_id=pheno1/data.parquet"
/// with partition_columns ["sample_set_id", "chrom", "phenotype_id"],
/// extracts key "sample_set_id=EUR/chrom=1/phenotype_id=pheno1"
///
/// # Filtered Queries
///
/// The prefix parameter enables filtered scanning without querying the entire directory.
/// For example, to scan only EUR partitions:
/// ```ignore
/// scan_existing_partitions_prefix_based(
///     "output/sample_set_id=EUR",  // Only scan EUR partitions
///     &["chrom", "phenotype_id"],  // Remaining partition columns
///     storage
/// )
/// ```
///
/// # Arguments
/// * `root_dir` - Root directory to scan (or a sub-prefix for filtered queries)
/// * `partition_columns` - Expected partition columns in order
/// * `storage` - Storage backend to use
///
/// # Returns
/// HashSet of partition key strings relative to root_dir
///
/// # Errors
///
/// Returns an error if the backend cannot list `root_dir`. This is deliberately
/// **not** degraded to an empty set: an empty set is indistinguishable from
/// "nothing has been written yet", so a swallowed listing failure makes
/// [`WriteMode::AppendSkipExisting`] rewrite completed partitions and
/// [`WriteMode::ErrorIfExists`] miss a conflict — silent data loss with a
/// zero-exit-code run. The backend already retries transient failures and
/// spurious auth rejections before returning here, so an error at this point is
/// a durable failure that callers whose correctness depends on the answer must
/// propagate. Callers that only report the count may log and continue, but that
/// choice belongs at the call site where it is visible, not here.
///
/// A missing or empty root is not a failure: every backend lists it as an empty
/// set, so a first run into a fresh output path still returns `Ok`.
///
/// [`WriteMode::AppendSkipExisting`]: crate::WriteMode::AppendSkipExisting
/// [`WriteMode::ErrorIfExists`]: crate::WriteMode::ErrorIfExists
pub fn scan_existing_partitions_prefix_based(
    root_dir: &str,
    partition_columns: &[String],
    storage: &dyn StorageBackend,
) -> Result<HashSet<String>, Box<dyn Error + Send + Sync>> {
    let mut existing_partitions = HashSet::new();

    // Get all objects under the root prefix in a single API call
    let all_objects = storage.list_all_objects_with_prefix(root_dir).map_err(
        |e| -> Box<dyn Error + Send + Sync> {
            format!(
                "failed to list objects under '{root_dir}' while scanning for existing \
                 partitions: {e}"
            )
            .into()
        },
    )?;

    if all_objects.is_empty() {
        return Ok(existing_partitions);
    }

    debug!(
        "Found {} objects under prefix '{}'",
        all_objects.len(),
        root_dir
    );

    // Filter to only parquet files and extract partition keys
    for object_path in all_objects {
        // Only consider parquet files
        if !object_path.ends_with(".parquet") {
            continue;
        }

        // Extract partition key from the path
        // Path format: "col1=val1/col2=val2/.../colN=valN/filename.parquet"
        if let Some(partition_key) =
            extract_partition_key_from_path(&object_path, partition_columns)
        {
            existing_partitions.insert(partition_key);
        }
    }

    debug!(
        "Extracted {} unique partition keys",
        existing_partitions.len()
    );
    Ok(existing_partitions)
}

/// Extract partition key from an object path.
///
/// Given a path like "sample_set_id=EUR/chrom=1/phenotype_id=pheno1/data.parquet"
/// and partition columns ["sample_set_id", "chrom", "phenotype_id"],
/// returns "sample_set_id=EUR/chrom=1/phenotype_id=pheno1"
fn extract_partition_key_from_path(path: &str, partition_columns: &[String]) -> Option<String> {
    let parts: Vec<&str> = path.split('/').collect();

    // Need at least partition_columns.len() + 1 parts (partitions + filename)
    if parts.len() < partition_columns.len() + 1 {
        return None;
    }

    // Validate that the path matches expected partition structure
    let mut key_parts = Vec::with_capacity(partition_columns.len());

    for (i, expected_col) in partition_columns.iter().enumerate() {
        let part = parts[i];

        // Validate the segment via the shared parser (first-`=` split + charset),
        // but push the *raw* segment verbatim: the returned key is compared for
        // set-equality against writer-produced keys, so it must be byte-identical
        // (including any `__HIVE_DEFAULT_PARTITION__` sentinel). A parse error or a
        // column mismatch means the path doesn't match the expected structure.
        match crate::partition_encoding::parse_partition_segment(part) {
            Ok((col, _value)) if col == expected_col.as_str() => {
                key_parts.push(part.to_string());
            }
            _ => return None,
        }
    }

    Some(key_parts.join("/"))
}

#[cfg(test)]
use std::fs;

#[test]
fn test_scan_existing_partitions_empty_dir() {
    let temp_dir = tempfile::tempdir().unwrap();
    let partition_columns = vec![
        "sample_set_id".to_string(),
        "chrom".to_string(),
        "phenotype_id".to_string(),
    ];

    let result = scan_existing_partitions(temp_dir.path(), &partition_columns).unwrap();
    assert!(result.is_empty());
}

#[test]
fn test_scan_existing_partitions_nonexistent_dir() {
    let partition_columns = vec!["sample_set_id".to_string(), "chrom".to_string()];

    let result =
        scan_existing_partitions(Path::new("/nonexistent/path"), &partition_columns).unwrap();
    assert!(result.is_empty());
}

#[test]
fn test_scan_existing_partitions_with_data() {
    let temp_dir = tempfile::tempdir().unwrap();
    let partition_columns = vec![
        "sample_set_id".to_string(),
        "chrom".to_string(),
        "phenotype_id".to_string(),
    ];

    // Create partition directory structure with parquet files
    let partition_path = temp_dir
        .path()
        .join("sample_set_id=EUR")
        .join("chrom=1")
        .join("phenotype_id=pheno1");
    fs::create_dir_all(&partition_path).unwrap();
    fs::write(partition_path.join("data.parquet"), b"dummy").unwrap();

    let result = scan_existing_partitions(temp_dir.path(), &partition_columns).unwrap();
    assert_eq!(result.len(), 1);
    assert!(result.contains("sample_set_id=EUR/chrom=1/phenotype_id=pheno1"));
}

#[test]
fn test_scan_existing_partitions_partial_coverage() {
    let temp_dir = tempfile::tempdir().unwrap();
    let partition_columns = vec![
        "sample_set_id".to_string(),
        "chrom".to_string(),
        "phenotype_id".to_string(),
    ];

    // Create multiple partition directories
    let partitions = vec![
        ("EUR", "1", "pheno1"),
        ("EUR", "2", "pheno1"),
        ("AFR", "1", "pheno1"),
    ];

    for (sample_set, chrom, pheno) in &partitions {
        let path = temp_dir
            .path()
            .join(format!("sample_set_id={}", sample_set))
            .join(format!("chrom={}", chrom))
            .join(format!("phenotype_id={}", pheno));
        fs::create_dir_all(&path).unwrap();
        fs::write(path.join("data.parquet"), b"dummy").unwrap();
    }

    // Create a partition directory without parquet file (should not be counted)
    let empty_partition = temp_dir
        .path()
        .join("sample_set_id=EUR")
        .join("chrom=3")
        .join("phenotype_id=pheno1");
    fs::create_dir_all(&empty_partition).unwrap();

    let result = scan_existing_partitions(temp_dir.path(), &partition_columns).unwrap();
    assert_eq!(result.len(), 3);
    assert!(result.contains("sample_set_id=EUR/chrom=1/phenotype_id=pheno1"));
    assert!(result.contains("sample_set_id=EUR/chrom=2/phenotype_id=pheno1"));
    assert!(result.contains("sample_set_id=AFR/chrom=1/phenotype_id=pheno1"));
    // Empty partition should not be included
    assert!(!result.contains("sample_set_id=EUR/chrom=3/phenotype_id=pheno1"));
}

#[test]
fn test_scan_existing_partitions_different_column_order() {
    let temp_dir = tempfile::tempdir().unwrap();
    // Different column order: phenotype_id first
    let partition_columns = vec!["phenotype_id".to_string(), "sample_set_id".to_string()];

    // Create partition with different column order
    let partition_path = temp_dir
        .path()
        .join("phenotype_id=pheno1")
        .join("sample_set_id=EUR");
    fs::create_dir_all(&partition_path).unwrap();
    fs::write(partition_path.join("results.parquet"), b"dummy").unwrap();

    let result = scan_existing_partitions(temp_dir.path(), &partition_columns).unwrap();
    assert_eq!(result.len(), 1);
    assert!(result.contains("phenotype_id=pheno1/sample_set_id=EUR"));
}
