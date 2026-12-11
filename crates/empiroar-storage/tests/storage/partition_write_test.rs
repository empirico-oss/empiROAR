//! `PartitionWrite` decides whether a partition directory may be written.
//!
//! The marker is caller-supplied. Parquet writers pass `part-*.parquet` style
//! names; prune passes `prune.in`. `apply_write_mode` only sees `.parquet`.

use empiroar_storage::{
    LocalStorageBackend, PartitionMarker, PartitionWrite, WriteMode, WriteModeAction,
    WriteModeError,
};
use tempfile::TempDir;

const PRUNE_MARKERS: &[&str] = &["prune.in", "prune.out", "clusters.tsv"];

fn prune_marker() -> PartitionMarker<'static> {
    PartitionMarker::any_of(PRUNE_MARKERS)
}

fn dir_with(temp: &TempDir, name: &str, files: &[&str]) -> String {
    let dir = temp.path().join(name);
    std::fs::create_dir_all(&dir).unwrap();
    for file in files {
        std::fs::write(dir.join(file), b"x").unwrap();
    }
    dir.to_str().unwrap().to_string()
}

#[test]
fn prepare_skips_prune_partition_that_already_holds_prune_in() {
    let temp = TempDir::new().unwrap();
    let dir = dir_with(&temp, "chrom=1", &["prune.in", "prune.out", "clusters.tsv"]);
    let storage = LocalStorageBackend::new();

    let action = PartitionWrite::prepare(
        &storage,
        &dir,
        WriteMode::AppendSkipExisting,
        prune_marker(),
    )
    .unwrap();

    assert_eq!(action, WriteModeAction::Skip);
    assert!(std::path::Path::new(&dir).join("prune.in").is_file());
}

#[test]
fn prepare_refuses_prune_partition_under_error_if_exists() {
    let temp = TempDir::new().unwrap();
    let dir = dir_with(&temp, "chrom=1", &["prune.in"]);
    let storage = LocalStorageBackend::new();

    let err = PartitionWrite::prepare(&storage, &dir, WriteMode::ErrorIfExists, prune_marker())
        .expect_err("an existing prune marker must fail error-if-exists");

    match err {
        WriteModeError::PartitionExists { dir: reported } => assert_eq!(reported, dir),
        other => panic!("expected PartitionExists, got {other:?}"),
    }
}

#[test]
fn prepare_proceeds_when_directory_holds_unrelated_files() {
    let temp = TempDir::new().unwrap();
    let dir = dir_with(&temp, "chrom=1", &["metadata.json"]);
    let storage = LocalStorageBackend::new();

    let action =
        PartitionWrite::prepare(&storage, &dir, WriteMode::ErrorIfExists, prune_marker()).unwrap();

    assert_eq!(action, WriteModeAction::Proceed);
    assert!(std::path::Path::new(&dir).join("metadata.json").is_file());
}

#[test]
fn prepare_overwrite_removes_prune_files_and_recreates_directory() {
    let temp = TempDir::new().unwrap();
    let dir = dir_with(&temp, "chrom=1", &["prune.in", "notes.txt"]);
    let storage = LocalStorageBackend::new();

    let action =
        PartitionWrite::prepare(&storage, &dir, WriteMode::Overwrite, prune_marker()).unwrap();

    assert_eq!(action, WriteModeAction::Proceed);
    assert!(std::path::Path::new(&dir).is_dir());
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
}

#[test]
fn occupied_is_true_when_any_marker_exists_and_false_otherwise() {
    let temp = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();
    let missing = temp
        .path()
        .join("chrom=missing")
        .to_str()
        .unwrap()
        .to_string();
    let unrelated = dir_with(&temp, "chrom=unrelated", &["metadata.json"]);
    let marker = prune_marker();

    assert!(!PartitionWrite::occupied(&storage, &missing, marker).unwrap());
    assert!(!PartitionWrite::occupied(&storage, &unrelated, marker).unwrap());
    for name in PRUNE_MARKERS {
        let dir = dir_with(&temp, &format!("chrom={name}"), &[*name]);
        assert!(
            PartitionWrite::occupied(&storage, &dir, marker).unwrap(),
            "{name} must occupy the partition"
        );
    }
}
