//! Write-mode decision for one partition directory.
//!
//! [`apply_write_mode`] treats a partition as present when it holds a
//! `.parquet` file. Prune partitions are text (`prune.in`, `prune.out`,
//! `clusters.tsv`), so the presence check has to be the caller's marker.
//! This type is that decision. It does not encode parquet or prune rows.

use crate::backend::StorageBackend;
use crate::write_mode::{WriteMode, WriteModeAction, WriteModeError};

/// Names that mean "this partition already has output".
///
/// A partition is occupied when any listed name is a file in the directory.
/// Callers that write parquet pass a parquet file name; prune passes its
/// three text names. An empty list is never occupied.
#[derive(Debug, Clone, Copy)]
pub struct PartitionMarker<'a> {
    names: &'a [&'a str],
}

impl<'a> PartitionMarker<'a> {
    /// Marker that is present when any of `names` exists as a file.
    pub fn any_of(names: &'a [&'a str]) -> Self {
        Self { names }
    }

    /// Names this marker treats as proof the partition is occupied.
    pub fn names(self) -> &'a [&'a str] {
        self.names
    }
}

/// Applies write-mode policy using a caller-supplied marker.
#[derive(Debug, Default)]
pub struct PartitionWrite;

impl PartitionWrite {
    /// Apply `mode` to `dir`.
    ///
    /// `Proceed` has created the directory. `Skip` leaves an occupied
    /// directory untouched.
    pub fn prepare(
        storage: &dyn StorageBackend,
        dir: &str,
        mode: WriteMode,
        marker: PartitionMarker<'_>,
    ) -> Result<WriteModeAction, WriteModeError> {
        let occupied = marker_present(storage, dir, marker)?;

        match mode {
            WriteMode::ErrorIfExists if occupied => {
                return Err(WriteModeError::PartitionExists {
                    dir: dir.to_string(),
                });
            }
            WriteMode::Overwrite if occupied => {
                storage
                    .remove_dir_all(dir)
                    .map_err(|source| WriteModeError::Storage {
                        context: format!("overwrite {dir}"),
                        source,
                    })?;
            }
            WriteMode::AppendSkipExisting if occupied => {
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

    /// Whether `dir` already holds any name in `marker`.
    ///
    /// A missing directory is unoccupied. This is a read: it does not create
    /// or delete anything.
    pub fn occupied(
        storage: &dyn StorageBackend,
        dir: &str,
        marker: PartitionMarker<'_>,
    ) -> Result<bool, WriteModeError> {
        marker_present(storage, dir, marker)
    }
}

fn marker_present(
    storage: &dyn StorageBackend,
    dir: &str,
    marker: PartitionMarker<'_>,
) -> Result<bool, WriteModeError> {
    for name in marker.names {
        let path = storage.join_path(dir, name);
        let exists = storage
            .file_exists(&path)
            .map_err(|source| WriteModeError::Storage {
                context: format!("stat {path}"),
                source,
            })?;
        if exists {
            return Ok(true);
        }
    }
    Ok(false)
}
