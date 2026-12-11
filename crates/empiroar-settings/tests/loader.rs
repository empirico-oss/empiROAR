//! File-loading tests for the explicitly selected settings document.
//!
//! The task-1 contract keeps file **selection** in the entry point (no
//! working-directory discovery, no `testkit.settings.yaml`) and the crate
//! only **loads and parses** whatever path was explicitly selected. These
//! tests pin that boundary: a selected path must exist and be readable, its
//! contents are validated by the same strict parser as `tests/document_parser.rs`
//! with the path named in every error, and `None` (no selected document) is a
//! valid input that resolves to no document rather than an error or a version
//! requirement.

use std::path::PathBuf;

use empiroar_settings::{load_document, load_selected_document, SettingsError};

fn write_settings(dir: &tempfile::TempDir, name: &str, contents: &str) -> PathBuf {
    let path = dir.path().join(name);
    std::fs::write(&path, contents).expect("write settings fixture");
    path
}

#[test]
fn valid_selected_document_loads_from_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = write_settings(
        &dir,
        "settings.yaml",
        "version: 1\nruntime:\n  threads: 8\nblas:\n  threads: auto\n",
    );
    let doc = load_document(&path).expect("valid document loads");
    assert_eq!(doc.version(), 1);
    assert_eq!(doc.runtime().expect("runtime section").threads(), Some(8));
    assert!(doc.blas().is_some());
}

#[test]
fn missing_selected_file_is_a_named_error_naming_the_path() {
    let dir = tempfile::tempdir().expect("tempdir");
    let missing = dir.path().join("does-not-exist.yaml");
    let err = load_document(&missing).unwrap_err();
    match &err {
        SettingsError::SelectedFileMissing { path, .. } => assert_eq!(path, &missing),
        other => panic!("expected SelectedFileMissing, got {other:?}"),
    }
    let message = err.to_string();
    assert!(
        message.contains("does-not-exist.yaml"),
        "message names the selected path: {message}"
    );
}

#[test]
fn unreadable_selected_file_is_a_named_error() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Reading a directory fails with EISDIR (or the platform equivalent)
    // without depending on permission bits, which root-runners ignore.
    let not_a_file: &std::path::Path = dir.path();
    assert!(not_a_file.is_dir());
    let err = load_document(not_a_file).unwrap_err();
    match &err {
        SettingsError::SelectedFileUnreadable { path, .. } => assert_eq!(path, not_a_file),
        other => panic!("expected SelectedFileUnreadable, got {other:?}"),
    }
    assert!(err
        .to_string()
        .contains(not_a_file.to_string_lossy().as_ref()));
}

#[test]
fn malformed_selected_file_is_a_named_error_naming_the_path() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = write_settings(&dir, "bad.yaml", "version: [1, 2\n");
    let err = load_document(&path).unwrap_err();
    match &err {
        SettingsError::MalformedYaml {
            path: Some(found), ..
        } => assert_eq!(found, &path),
        other => panic!("expected MalformedYaml with the path, got {other:?}"),
    }
    assert!(err.to_string().contains("bad.yaml"));
}

#[test]
fn validation_errors_from_a_selected_file_name_the_path() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = write_settings(&dir, "v2.yaml", "version: 2\n");
    let err = load_document(&path).unwrap_err();
    match &err {
        SettingsError::UnsupportedVersion {
            path: Some(found), ..
        } => assert_eq!(found, &path),
        other => panic!("expected UnsupportedVersion with the path, got {other:?}"),
    }

    let path = write_settings(&dir, "tools.yaml", "version: 1\ntools: {}\n");
    let err = load_document(&path).unwrap_err();
    match &err {
        SettingsError::UnknownKey {
            path: Some(found), ..
        } => assert_eq!(found, &path),
        other => panic!("expected UnknownKey with the path, got {other:?}"),
    }
}

#[test]
fn no_selected_document_resolves_to_none_without_a_version_requirement() {
    // The contract: "no file: defaults plus env-only behavior; no version is
    // required because there is no document". At this crate boundary that is
    // `Ok(None)` — nothing is read from disk and nothing global is touched.
    let doc = load_selected_document(None).expect("no selection is valid");
    assert!(doc.is_none());
}

#[test]
fn selected_document_is_returned_as_some() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = write_settings(&dir, "settings.yaml", "version: 1\n");
    let doc = load_selected_document(Some(path.as_path()))
        .expect("selected document loads")
        .expect("a selected document is Some");
    assert_eq!(doc.version(), 1);
}

#[test]
fn missing_selected_document_in_the_optional_loader_is_a_named_error() {
    let dir = tempfile::tempdir().expect("tempdir");
    let missing = dir.path().join("absent.yaml");
    let err = load_selected_document(Some(missing.as_path())).unwrap_err();
    assert!(matches!(err, SettingsError::SelectedFileMissing { .. }));
}
