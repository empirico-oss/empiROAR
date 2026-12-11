//! Write mode for partitioned output operations.
//!
//! This module defines the `WriteMode` enum which controls how output operations
//! handle existing partitions, plus [`apply_write_mode`] — the single
//! implementation of "apply write-mode policy to one partition directory" that
//! every one-file-per-partition writer shares.

use crate::backend::StorageBackend;
use serde::{Deserialize, Serialize};
use std::error::Error;
use std::fmt;
use std::str::FromStr;

/// Write mode for partitioned output
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum WriteMode {
    /// Exit with error if any partition already exists (default, Spark-like behavior)
    #[default]
    ErrorIfExists,
    /// Delete existing partition directories and write fresh
    Overwrite,
    /// Skip partitions that already have parquet files
    AppendSkipExisting,
}

impl WriteMode {
    pub const ALL: [Self; 3] = [
        Self::ErrorIfExists,
        Self::Overwrite,
        Self::AppendSkipExisting,
    ];
}

impl fmt::Display for WriteMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            WriteMode::ErrorIfExists => "error-if-exists",
            WriteMode::Overwrite => "overwrite",
            WriteMode::AppendSkipExisting => "append-skip-existing",
        })
    }
}

impl FromStr for WriteMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "error-if-exists" => Ok(WriteMode::ErrorIfExists),
            "overwrite" => Ok(WriteMode::Overwrite),
            "append-skip-existing" => Ok(WriteMode::AppendSkipExisting),
            _ => Err(format!(
                "Invalid write mode: '{}'. Valid options: error-if-exists, overwrite, append-skip-existing",
                s
            )),
        }
    }
}

/// Outcome of applying write-mode policy to one partition directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteModeAction {
    /// Write the partition. The directory has been created (where the backend
    /// has real directories) and cleared if the mode asked for it.
    Proceed,
    /// The partition already holds parquet files and the mode says leave it
    /// alone. The caller must not write.
    Skip,
}

/// Failure while applying write-mode policy to a partition directory.
///
/// Hand-written (no `thiserror`) to match the house style used elsewhere in the
/// workspace.
#[derive(Debug)]
pub enum WriteModeError {
    /// The directory already contains parquet files and the mode is
    /// [`WriteMode::ErrorIfExists`].
    PartitionExists { dir: String },
    /// A storage operation (stat / remove / create) failed.
    Storage {
        /// Human-readable operation context, e.g. `"stat /out/chrom=1"`.
        context: String,
        source: Box<dyn Error + Send + Sync>,
    },
}

impl fmt::Display for WriteModeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WriteModeError::PartitionExists { dir } => {
                write!(f, "partition already exists (error-if-exists mode): {dir}")
            }
            WriteModeError::Storage { context, source } => write!(f, "{context}: {source}"),
        }
    }
}

impl Error for WriteModeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            WriteModeError::PartitionExists { .. } => None,
            WriteModeError::Storage { source, .. } => Some(source.as_ref()),
        }
    }
}

/// Apply write-mode policy to one partition directory.
///
/// This is the shared implementation of the preflight every
/// one-file-per-partition parquet writer needs:
///
/// | Mode | Existing parquet files | Action |
/// |---|---|---|
/// | [`WriteMode::ErrorIfExists`] | yes | [`WriteModeError::PartitionExists`] |
/// | [`WriteMode::Overwrite`] | yes | `remove_dir_all` then create → `Proceed` |
/// | [`WriteMode::AppendSkipExisting`] | yes | log at info → `Skip` |
/// | any | no | create → `Proceed` |
///
/// Every mode probes for existing parquet: the three surviving modes each
/// need the answer, and on object stores the probe is one network round trip
/// per partition.
///
/// On [`WriteModeAction::Proceed`] `create_dir_all` has been called, so the
/// directory exists on backends that have real directories (it is a no-op for
/// object stores, which need no directory to accept a write).
pub fn apply_write_mode(
    storage: &dyn StorageBackend,
    dir: &str,
    mode: WriteMode,
) -> Result<WriteModeAction, WriteModeError> {
    let has_existing =
        storage
            .has_parquet_files(dir)
            .map_err(|source| WriteModeError::Storage {
                context: format!("stat {dir}"),
                source,
            })?;

    match mode {
        WriteMode::ErrorIfExists if has_existing => {
            return Err(WriteModeError::PartitionExists {
                dir: dir.to_string(),
            });
        }
        WriteMode::Overwrite if has_existing => {
            storage
                .remove_dir_all(dir)
                .map_err(|source| WriteModeError::Storage {
                    context: format!("overwrite {dir}"),
                    source,
                })?;
        }
        WriteMode::AppendSkipExisting if has_existing => {
            log::info!("Skipping existing partition (append-skip-existing): {dir}");
            return Ok(WriteModeAction::Skip);
        }
        _ => {}
    }

    storage
        .create_dir_all(dir)
        .map_err(|source| WriteModeError::Storage {
            context: format!("create {dir}"),
            source,
        })?;
    Ok(WriteModeAction::Proceed)
}

/// Child name dispatch uses for `{output}/logs/`. Exact equality: `logsummary`
/// and `logs-old` are not the run-log directory.
pub fn is_run_log_dir_name(name: &str) -> bool {
    name == "logs"
}

/// Delete analysis children of `output_path`, leaving the child named `logs`
/// untouched whether that child is a directory prefix or a file key.
///
/// Files are removed by exact key. Directories are removed by the
/// delimiter-bounded prefix `{child}/`, never by a prefix that also matches a
/// sibling whose name merely starts with the child name. `remove_dir_all` on
/// the backends this crate ships already appends that delimiter; a child path
/// of `logs` therefore does not match `logs-old`, and a child path of
/// `logsummary` does not match `logs`. The root is removed only when the
/// listing has no child named exactly `logs`. A listing that returns the
/// child as `logs/` or as a nested key would miss that name and delete the
/// root, which is why [`crate::ObjectStoreBackend::list_directory`] keeps one
/// path segment.
pub fn clear_analysis_output(
    backend: &dyn StorageBackend,
    output_path: &str,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    let children = backend.list_directory(output_path)?;
    if !children.iter().any(|name| is_run_log_dir_name(name)) {
        backend.remove_dir_all(output_path)?;
        return Ok(());
    }
    for name in children {
        if is_run_log_dir_name(&name) {
            continue;
        }
        let child = backend.join_path(output_path, &name);
        if backend.is_directory(&child)? {
            // `{child}/`, not `{child}`. Both backends already bound the
            // prefix with a trailing delimiter; passing the joined child
            // keeps `logs-old/` out of a delete of `logs` and the reverse.
            backend.remove_dir_all(&child)?;
        } else {
            backend.remove_file(&child)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod clear_analysis_tests {
    use super::*;
    use crate::InMemoryStorageBackend;

    fn seed(backend: &InMemoryStorageBackend) {
        backend
            .write_file(
                "gs://bucket/out/logs/variant_filter_run__id.log",
                b"keep".to_vec(),
            )
            .unwrap();
        backend
            .write_file("gs://bucket/out/logsummary/notes.txt", b"sib".to_vec())
            .unwrap();
        backend
            .write_file("gs://bucket/out/logs-old/old.log", b"old".to_vec())
            .unwrap();
        backend
            .write_file("gs://bucket/out/results/part.parquet", b"data".to_vec())
            .unwrap();
        backend
            .write_file("gs://bucket/out/stray.txt", b"file".to_vec())
            .unwrap();
    }

    #[test]
    fn clear_analysis_output_keeps_logs_and_drops_prefix_siblings() {
        let backend = InMemoryStorageBackend::new();
        seed(&backend);

        clear_analysis_output(&backend, "gs://bucket/out").expect("clear");

        assert_eq!(
            backend
                .read_file("gs://bucket/out/logs/variant_filter_run__id.log")
                .expect("logs object must survive"),
            b"keep"
        );
        for gone in [
            "gs://bucket/out/logsummary/notes.txt",
            "gs://bucket/out/logs-old/old.log",
            "gs://bucket/out/results/part.parquet",
            "gs://bucket/out/stray.txt",
        ] {
            assert!(backend.read_file(gone).is_err(), "{gone} must be deleted");
        }
    }

    /// A file key whose name is exactly `logs` is the run-log name as a file.
    /// Preserve it. A sibling `logs-old` is still deleted.
    #[test]
    fn clear_analysis_output_preserves_a_file_named_logs() {
        let backend = InMemoryStorageBackend::new();
        backend
            .write_file("gs://bucket/out/logs", b"file-logs".to_vec())
            .unwrap();
        backend
            .write_file("gs://bucket/out/logs-old/old.log", b"old".to_vec())
            .unwrap();
        backend
            .write_file("gs://bucket/out/stray.txt", b"file".to_vec())
            .unwrap();

        clear_analysis_output(&backend, "gs://bucket/out").expect("clear");

        assert_eq!(
            backend.read_file("gs://bucket/out/logs").unwrap(),
            b"file-logs"
        );
        assert!(backend
            .read_file("gs://bucket/out/logs-old/old.log")
            .is_err());
        assert!(backend.read_file("gs://bucket/out/stray.txt").is_err());
    }
}
