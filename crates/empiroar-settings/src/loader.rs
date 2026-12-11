//! Loading the explicitly selected settings document from disk.
//!
//! File **selection** (choosing between `--settings`, the
//! `EMPIROAR_SETTINGS_FILE` environment input, and no file) belongs to the
//! entry point — this module never reads the environment and never discovers
//! files (no working-directory search, and `testkit.settings.yaml` is never
//! interpreted as a runtime document). Given a path that was already
//! explicitly selected, it reads and parses the document, naming the path in
//! every error so a caller without a logger can still print a precise
//! diagnosis.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::document::{parse_document_at, parse_log_level_at, SettingsDocument};
use crate::error::SettingsError;
use crate::values::LogLevel;

/// Read and parse the explicitly selected settings document at `path`.
///
/// # Arguments
///
/// * `path` — the file an entry point explicitly selected. Its absence is a
///   terminal [`SettingsError::SelectedFileMissing`]: the environment
///   selector is not a fallback for a bad explicit selection.
///
/// # Errors
///
/// Returns a [`SettingsError`] naming `path` for a missing/unreadable file,
/// and delegates document validation to the strict parser with the path
/// attached so version/unknown-key/null errors name the file too.
pub fn load_document(path: impl AsRef<Path>) -> Result<SettingsDocument, SettingsError> {
    let path = path.as_ref();
    let yaml = fs::read_to_string(path).map_err(|source| match source.kind() {
        io::ErrorKind::NotFound => SettingsError::SelectedFileMissing {
            path: PathBuf::from(path),
            source,
        },
        _ => SettingsError::SelectedFileUnreadable {
            path: PathBuf::from(path),
            source,
        },
    })?;
    parse_document_at(&yaml, Some(path))
}

/// Load the selected document for an entry point that may have none.
///
/// This is the loader boundary of the contract's selection table: `None`
/// (no `--settings` and no `EMPIROAR_SETTINGS_FILE`) is valid and resolves
/// to `Ok(None)` — no file is read and no `version` is required, because
/// there is no document. Empty-string selectors are rejected by the entry
/// point before this call; passing one here would surface as a
/// [`SettingsError::SelectedFileMissing`] naming the empty path.
///
/// # Arguments
///
/// * `selected` — the path the entry point explicitly selected, if any.
///
/// # Examples
///
/// ```
/// use empiroar_settings::load_selected_document;
///
/// // No selected document is a valid, version-free state.
/// assert!(load_selected_document(None).unwrap().is_none());
/// ```
pub fn load_selected_document(
    selected: Option<&Path>,
) -> Result<Option<SettingsDocument>, SettingsError> {
    match selected {
        Some(path) => load_document(path).map(Some),
        None => Ok(None),
    }
}

/// Load only `logging.level` for an import-time logger query.
///
/// A missing selected path is treated as absent because parent processes may
/// intentionally set `EMPIROAR_SETTINGS_FILE` for a future child. Full
/// inspection and native-run preflight continue to use
/// [`load_selected_document`] and therefore reject that same missing path.
/// Existing files still receive strict YAML/version/root/logging-section and
/// level validation, while unrelated fields are deferred to the full
/// resolver.
///
/// # Arguments
///
/// * `selected` — the already-selected settings path, if any.
///
/// # Errors
///
/// Returns a named error for an unreadable existing file, malformed YAML, an
/// invalid version/root/logging section, or an invalid
/// `logging.level` value.
pub fn load_selected_log_level(selected: Option<&Path>) -> Result<Option<LogLevel>, SettingsError> {
    let Some(path) = selected else {
        return Ok(None);
    };
    let yaml = match fs::read_to_string(path) {
        Ok(yaml) => yaml,
        Err(source) if source.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(SettingsError::SelectedFileUnreadable {
                path: PathBuf::from(path),
                source,
            })
        }
    };
    parse_log_level_at(&yaml, Some(path))
}
