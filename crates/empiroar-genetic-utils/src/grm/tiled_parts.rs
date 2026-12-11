//! The tiled parquet parts of one sample set,
//! `<root>/grm/sample_set_id=<id>/grm_part=<P>/`, the `_grm_parts.json`
//! marker recording the part count `K` they were scattered into, and the
//! `grm_part=<P>/_part_complete.json` marker each part writes last.
//!
//! The first part to open for writing creates the set marker; every later part
//! reads it and refuses another `K`, so the parts of two scatters never mix.
//! A part without its completion marker did not finish: skip and the gather
//! refuse it, and the gather checks the recorded file and cell counts
//! against what it reads. Parts written before the markers existed are
//! refused the same way, and overwrite replaces its own part without
//! creating a set marker over marker-less siblings.
//!
//! The claim only reads, so a refused run or one whose input fails to open
//! leaves the set as it was. A part with a set marker to read claims with
//! that read and two existence checks; only a set without one is listed.

use empiroar_parquet::PreparedTableWrite;
use empiroar_storage::{partition_columns, ConditionalWriteError, StorageBackend, WriteMode};
use serde::{Deserialize, Serialize};

use crate::grm::dense_banded::DenseGrmBand;
use crate::grm::entities::GrmError;
use crate::grm::output;

const MARKER_FILE_NAME: &str = "_grm_parts.json";
const COMPLETION_FILE_NAME: &str = "_part_complete.json";

#[derive(Debug, Serialize, Deserialize)]
struct GrmPartsMarker {
    num_parts: usize,
}

/// What a finished part wrote, recorded in its completion marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct PartCompletion {
    part: usize,
    num_parts: usize,
    /// Parquet files in the part directory.
    files: usize,
    /// Lower-triangle cells across those files.
    cells: usize,
}

/// A part claimed for writing. Nothing has been written for it yet.
#[derive(Debug)]
pub(crate) struct ClaimedPart {
    set: TiledPartSet,
    part: (usize, usize),
    mode: WriteMode,
    /// The set has no parts and no marker: this part records `K`.
    records_count: bool,
}

impl ClaimedPart {
    /// Open the part for writing, once its input is open.
    ///
    /// Records `K` when the claim found an empty set, then prepares the part
    /// directory. Under overwrite the old completion marker is removed first,
    /// so an interrupted rewrite reads as unfinished, and then the old
    /// directory.
    pub(crate) fn open(self, storage: &dyn StorageBackend) -> Result<OpenPart, GrmError> {
        if self.records_count {
            self.set.create_marker(storage, self.part)?;
        }
        let completion = self.set.completion_path(storage, self.part.0);
        let prepare_mode = match self.mode {
            WriteMode::Overwrite => {
                if file_exists(storage, &completion)? {
                    storage
                        .remove_file(&completion)
                        .map_err(|e| GrmError::Io(format!("remove {completion}: {e}")))?;
                }
                WriteMode::Overwrite
            }
            // The claim found the part absent; a part that appeared since is refused.
            WriteMode::ErrorIfExists | WriteMode::AppendSkipExisting => WriteMode::ErrorIfExists,
        };
        let slot = output::prepare_grm_part_table(
            &self.set.root,
            &self.set.sample_set_id,
            self.part.0,
            prepare_mode,
            storage,
        )?
        .ok_or_else(|| GrmError::Io("a part slot was declined after its claim".to_string()))?;
        Ok(OpenPart {
            slot,
            completion,
            record: PartCompletion {
                part: self.part.0,
                num_parts: self.part.1,
                files: 0,
                cells: 0,
            },
        })
    }
}

/// A part being written. Counts what it writes for its completion marker.
pub(crate) struct OpenPart {
    slot: PreparedTableWrite,
    completion: String,
    record: PartCompletion,
}

impl OpenPart {
    /// The `(P, K)` this part was claimed as.
    pub(crate) fn part(&self) -> (usize, usize) {
        (self.record.part, self.record.num_parts)
    }

    /// Write one dense band as its own file.
    pub(crate) fn write_dense_band(
        &mut self,
        band: &DenseGrmBand,
        sample_ids: &[String],
        cutoff: Option<f64>,
        storage: &dyn StorageBackend,
    ) -> Result<(), GrmError> {
        let cells =
            output::write_dense_band_parquet(band, sample_ids, cutoff, &self.slot, storage)?;
        self.count(cells);
        Ok(())
    }

    /// Write the part's sparse cells as its one file.
    pub(crate) fn write_cells(
        &mut self,
        rows: &[(usize, usize, f64)],
        sample_ids: &[String],
        storage: &dyn StorageBackend,
    ) -> Result<(), GrmError> {
        let cells = output::write_sparse_part_parquet(rows, sample_ids, &self.slot, storage)?;
        self.count(cells);
        Ok(())
    }

    /// Record the part finished: the last write of the part. A part that
    /// wrote no file (it owns no rows or band pairs) first writes a zero-row
    /// one, so it is visible on object stores.
    pub(crate) fn finish(mut self, storage: &dyn StorageBackend) -> Result<(), GrmError> {
        if self.record.files == 0 {
            self.write_cells(&[], &[], storage)?;
        }
        let bytes = serde_json::to_vec(&self.record)
            .map_err(|e| GrmError::Io(format!("encode {}: {e}", self.completion)))?;
        match storage.write_file_conditional(&self.completion, bytes, None) {
            Ok(_) => Ok(()),
            Err(ConditionalWriteError::AlreadyExists) => Err(GrmError::Refused(format!(
                "grm: {} appeared while part {} of {} was being written; another run wrote \
                 the same part. Rerun it with --write-mode overwrite.",
                self.completion, self.record.part, self.record.num_parts
            ))),
            Err(e) => Err(GrmError::Io(format!("create {}: {e}", self.completion))),
        }
    }

    fn count(&mut self, cells: usize) {
        self.record.files += 1;
        self.record.cells += cells;
    }
}

/// A part the gather may read, with the counts its completion marker records.
pub(crate) struct CompletedPart {
    pub(crate) dir: String,
    record: PartCompletion,
}

impl CompletedPart {
    /// Refuse a part whose files or cells differ from what it recorded.
    pub(crate) fn verify(&self, files: usize, cells: usize) -> Result<(), GrmError> {
        if files == self.record.files && cells == self.record.cells {
            return Ok(());
        }
        Err(GrmError::InvalidInput(format!(
            "{} holds {files} parquet file(s) and {cells} cell(s), but its {COMPLETION_FILE_NAME} \
             records {} and {}. Rerun part {} with --write-mode overwrite before gathering.",
            self.dir, self.record.files, self.record.cells, self.record.part
        )))
    }
}

/// One sample set's tiled part directory and its marker.
#[derive(Debug, Clone)]
pub(crate) struct TiledPartSet {
    root: String,
    sample_set_id: String,
    sample_dir: String,
    marker: String,
}

impl TiledPartSet {
    /// The part set under `root`. Rejects a `sample_set_id` that is not a
    /// valid partition value. Does no I/O.
    pub(crate) fn at(
        storage: &dyn StorageBackend,
        root: &str,
        sample_set_id: &str,
    ) -> Result<Self, GrmError> {
        let sample_dir = output::sample_set_dir(storage, root, sample_set_id)?;
        let marker = storage.join_path(&sample_dir, MARKER_FILE_NAME);
        Ok(Self {
            root: root.to_owned(),
            sample_set_id: sample_set_id.to_owned(),
            sample_dir,
            marker,
        })
    }

    /// Claim part `part` of `num_parts` under `mode`, before its input is
    /// opened. Writes nothing.
    ///
    /// `Ok(None)` is `append-skip-existing` finding the part finished under a
    /// set marker that records the same `K`: nothing is computed or written.
    /// A whole-result GRM in the sample set is refused under every mode: a
    /// part beside it would be read as one matrix with it.
    pub(crate) fn claim(
        &self,
        storage: &dyn StorageBackend,
        (part, num_parts): (usize, usize),
        mode: WriteMode,
    ) -> Result<Option<ClaimedPart>, GrmError> {
        self.refuse_whole_result(storage, (part, num_parts))?;
        let records_count = match self.recorded_parts(storage)? {
            Some(recorded) => {
                self.require_count(recorded, (part, num_parts))?;
                false
            }
            None => self.claim_unmarked(storage, (part, num_parts), mode)?,
        };
        let part_dir = self.part_dir(storage, part);
        match mode {
            WriteMode::Overwrite => {}
            WriteMode::ErrorIfExists => {
                if has_parquet(storage, &part_dir)? {
                    output::refuse_present("grm", &[part_dir])?;
                }
            }
            WriteMode::AppendSkipExisting => {
                if self
                    .completion_record(storage, (part, num_parts))?
                    .is_some()
                {
                    log::info!(
                        "grm: part {part} of {num_parts} is already written ({part_dir}); \
                         skipping it (append-skip-existing)"
                    );
                    return Ok(None);
                }
                if has_parquet(storage, &part_dir)? {
                    return Err(GrmError::Refused(format!(
                        "grm: part {part} of {num_parts} at '{part_dir}' holds parquet but no \
                         {COMPLETION_FILE_NAME}, so it did not finish (or an earlier release \
                         wrote it) and --write-mode append-skip-existing cannot keep it. Rerun \
                         part {part} with --write-mode overwrite."
                    )));
                }
            }
        }
        Ok(Some(ClaimedPart {
            set: self.clone(),
            part: (part, num_parts),
            mode,
            records_count,
        }))
    }

    /// The parts a gather reads, `grm_part=1..=K` in order, once the set is
    /// known to hold exactly those parts and each recorded its completion.
    pub(crate) fn complete_parts(
        &self,
        storage: &dyn StorageBackend,
    ) -> Result<Vec<CompletedPart>, GrmError> {
        let Some(num_parts) = self.recorded_parts(storage)? else {
            return Err(self.unrecorded_gather_input(storage)?);
        };
        let mut found = vec![false; num_parts];
        let mut unexpected = Vec::new();
        for name in self.listed_parts(storage)? {
            match part_number(&name).filter(|p| (1..=num_parts).contains(p)) {
                Some(part) => found[part - 1] = true,
                None => unexpected.push(name),
            }
        }
        let missing: Vec<String> = (1..=num_parts)
            .filter(|part| !found[part - 1])
            .map(part_dir_name)
            .collect();
        if !missing.is_empty() || !unexpected.is_empty() {
            let mut problems = Vec::new();
            if !missing.is_empty() {
                problems.push(format!("missing {}", missing.join(", ")));
            }
            if !unexpected.is_empty() {
                problems.push(format!("unexpected {}", unexpected.join(", ")));
            }
            return Err(GrmError::InvalidInput(format!(
                "'{}' is not a complete scatter of num_parts {num_parts} (recorded in {}): {}. \
                 Run every --grm-part P/{num_parts} into it, and remove parts of any other \
                 scatter, before gathering.",
                self.sample_dir,
                MARKER_FILE_NAME,
                problems.join("; ")
            )));
        }
        (1..=num_parts)
            .map(|part| self.completed_part(storage, (part, num_parts)))
            .collect()
    }

    fn completed_part(
        &self,
        storage: &dyn StorageBackend,
        (part, num_parts): (usize, usize),
    ) -> Result<CompletedPart, GrmError> {
        let dir = self.part_dir(storage, part);
        let Some(record) = self.completion_record(storage, (part, num_parts))? else {
            return Err(GrmError::InvalidInput(format!(
                "{dir} has no {COMPLETION_FILE_NAME}, so part {part} did not finish (or an \
                 earlier release wrote it). Rerun part {part} with --write-mode overwrite; for \
                 a scatter from an earlier release, delete '{}' and rerun every part.",
                self.sample_dir
            )));
        };
        Ok(CompletedPart { dir, record })
    }

    /// Part `part`'s completion record, `None` when it has none. A record that
    /// does not parse, or names another part or `K`, is refused: skip and the
    /// gather read it the same way.
    fn completion_record(
        &self,
        storage: &dyn StorageBackend,
        (part, num_parts): (usize, usize),
    ) -> Result<Option<PartCompletion>, GrmError> {
        let path = self.completion_path(storage, part);
        let read = storage
            .read_file_with_version(&path)
            .map_err(|e| GrmError::Io(format!("read {path}: {e}")))?;
        let Some((bytes, _)) = read else {
            return Ok(None);
        };
        let unusable = |problem: String| {
            GrmError::Refused(format!(
                "grm: {path} {problem}, so part {part} of {num_parts} cannot be trusted. Rerun \
                 part {part} with --write-mode overwrite."
            ))
        };
        let record: PartCompletion = serde_json::from_slice(&bytes)
            .map_err(|e| unusable(format!("is not a completion record ({e})")))?;
        if (record.part, record.num_parts) != (part, num_parts) {
            return Err(unusable(format!(
                "records part {} of {}",
                record.part, record.num_parts
            )));
        }
        Ok(Some(record))
    }

    /// The claim of an empty or marker-less set. Returns whether this part
    /// records `K` when it opens.
    fn claim_unmarked(
        &self,
        storage: &dyn StorageBackend,
        (part, num_parts): (usize, usize),
        mode: WriteMode,
    ) -> Result<bool, GrmError> {
        let listed = self.listed_parts(storage)?;
        if listed.is_empty() {
            return Ok(true);
        }
        // A sibling of this scatter creates the marker before its directory.
        if let Some(recorded) = self.recorded_parts(storage)? {
            self.require_count(recorded, (part, num_parts))?;
            return Ok(false);
        }
        let own = part_dir_name(part);
        let has_siblings = listed.iter().any(|name| *name != own);
        match mode {
            WriteMode::Overwrite if has_siblings => {
                log::warn!(
                    "grm: replacing {own} in '{}', which holds other parts written without \
                     {MARKER_FILE_NAME}. No marker is created over them, so grm-gather \
                     refuses this sample set until '{}' is deleted and every part rerun.",
                    self.sample_dir,
                    self.sample_dir
                );
                Ok(false)
            }
            WriteMode::Overwrite => Ok(true),
            WriteMode::ErrorIfExists | WriteMode::AppendSkipExisting => {
                Err(GrmError::Refused(format!(
                    "grm: refusing to add part {part} of {num_parts} to '{}': it holds {} \
                     written without {MARKER_FILE_NAME}, so the part count they belong to \
                     is unknown and --write-mode {mode} cannot tell them from this \
                     scatter. Delete '{}' and rerun every part.",
                    self.sample_dir,
                    listed.join(", "),
                    self.sample_dir
                )))
            }
        }
    }

    fn refuse_whole_result(
        &self,
        storage: &dyn StorageBackend,
        (part, num_parts): (usize, usize),
    ) -> Result<(), GrmError> {
        let whole = output::whole_result_file(storage, &self.sample_dir);
        if !file_exists(storage, &whole)? {
            return Ok(());
        }
        Err(GrmError::Refused(format!(
            "grm: refusing to write part {part} of {num_parts} into '{}': it holds a \
             whole-result GRM ({whole}), and a part beside it would be read as one matrix \
             with it. Delete '{}', or choose another --output or --sample-set-id.",
            self.sample_dir, self.sample_dir
        )))
    }

    fn create_marker(
        &self,
        storage: &dyn StorageBackend,
        (part, num_parts): (usize, usize),
    ) -> Result<(), GrmError> {
        let bytes = serde_json::to_vec(&GrmPartsMarker { num_parts })
            .map_err(|e| GrmError::Io(format!("encode {}: {e}", self.marker)))?;
        match storage.write_file_conditional(&self.marker, bytes, None) {
            Ok(_) => Ok(()),
            Err(ConditionalWriteError::AlreadyExists) => match self.recorded_parts(storage)? {
                Some(recorded) => self.require_count(recorded, (part, num_parts)),
                None => Err(GrmError::Io(format!(
                    "{} was created by another part and then removed",
                    self.marker
                ))),
            },
            Err(e) => Err(GrmError::Io(format!("create {}: {e}", self.marker))),
        }
    }

    fn require_count(
        &self,
        recorded: usize,
        (part, num_parts): (usize, usize),
    ) -> Result<(), GrmError> {
        if recorded == num_parts {
            return Ok(());
        }
        Err(GrmError::Refused(format!(
            "grm: this run writes part {part} of {num_parts}, but '{}' records num_parts \
             {recorded}; parts scattered into different counts cannot share a sample set. \
             Rerun with --grm-part {part}/{recorded}, write this scatter to another \
             --output or --sample-set-id, or delete '{}' to start over.",
            self.marker, self.sample_dir
        )))
    }

    fn recorded_parts(&self, storage: &dyn StorageBackend) -> Result<Option<usize>, GrmError> {
        let read = storage
            .read_file_with_version(&self.marker)
            .map_err(|e| GrmError::Io(format!("read {}: {e}", self.marker)))?;
        let Some((bytes, _)) = read else {
            return Ok(None);
        };
        let unusable = |problem: String| {
            GrmError::Refused(format!(
                "grm: {} {problem}, so the part count of '{}' is unknown. Delete '{}' and rerun \
                 every part.",
                self.marker, self.sample_dir, self.sample_dir
            ))
        };
        let marker: GrmPartsMarker = serde_json::from_slice(&bytes)
            .map_err(|e| unusable(format!("is not a part-count marker ({e})")))?;
        if marker.num_parts == 0 {
            return Err(unusable("records num_parts 0".to_string()));
        }
        Ok(Some(marker.num_parts))
    }

    /// The `grm_part=*` entry names under the sample set, sorted.
    fn listed_parts(&self, storage: &dyn StorageBackend) -> Result<Vec<String>, GrmError> {
        let prefix = format!("{}=", partition_columns::GRM_PART);
        let mut names: Vec<String> = storage
            .list_directory(&self.sample_dir)
            .map_err(|e| GrmError::Io(format!("list {}: {e}", self.sample_dir)))?
            .iter()
            .filter_map(|entry| entry.trim_end_matches('/').rsplit('/').next())
            .filter(|name| name.starts_with(&prefix))
            .map(str::to_owned)
            .collect();
        names.sort_by_key(|name| (part_number(name), name.clone()));
        Ok(names)
    }

    fn part_dir(&self, storage: &dyn StorageBackend, part: usize) -> String {
        storage.join_path(&self.sample_dir, &part_dir_name(part))
    }

    fn completion_path(&self, storage: &dyn StorageBackend, part: usize) -> String {
        storage.join_path(&self.part_dir(storage, part), COMPLETION_FILE_NAME)
    }

    fn unrecorded_gather_input(&self, storage: &dyn StorageBackend) -> Result<GrmError, GrmError> {
        let exists = storage
            .exists(&self.sample_dir)
            .map_err(|e| GrmError::Io(format!("stat {}: {e}", self.sample_dir)))?;
        if !exists {
            return Ok(GrmError::InvalidInput(format!(
                "no GRM partitions found at {}",
                self.sample_dir
            )));
        }
        Ok(GrmError::InvalidInput(format!(
            "'{}' records no {MARKER_FILE_NAME}, so the part count its parts were scattered \
             into is unknown (they were written before the marker existed). Delete '{}', \
             rerun every --grm-part P/K, then gather.",
            self.sample_dir, self.sample_dir
        )))
    }
}

fn file_exists(storage: &dyn StorageBackend, path: &str) -> Result<bool, GrmError> {
    storage
        .file_exists(path)
        .map_err(|e| GrmError::Io(format!("stat {path}: {e}")))
}

fn has_parquet(storage: &dyn StorageBackend, dir: &str) -> Result<bool, GrmError> {
    storage
        .has_parquet_files(dir)
        .map_err(|e| GrmError::Io(format!("stat {dir}: {e}")))
}

fn part_dir_name(part: usize) -> String {
    format!("{}={part}", partition_columns::GRM_PART)
}

fn part_number(name: &str) -> Option<usize> {
    name.strip_prefix(partition_columns::GRM_PART)?
        .strip_prefix('=')?
        .parse()
        .ok()
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use empiroar_storage::{InMemoryStorageBackend, ObjectVersion, VersionedRead};

    use super::*;

    const SAMPLE_DIR: &str = "/out/grm/sample_set_id=EUR";
    const MARKER: &str = "/out/grm/sample_set_id=EUR/_grm_parts.json";

    /// Counts marker reads and directory listings against an in-memory store.
    #[derive(Default)]
    struct CountingStorage {
        inner: InMemoryStorageBackend,
        reads: AtomicUsize,
        listings: AtomicUsize,
    }

    impl StorageBackend for CountingStorage {
        fn exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
            self.inner.exists(path)
        }
        fn file_exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
            self.inner.file_exists(path)
        }
        fn list_directory(&self, path: &str) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
            self.listings.fetch_add(1, Ordering::Relaxed);
            self.inner.list_directory(path)
        }
        fn is_directory(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
            self.inner.is_directory(path)
        }
        fn create_dir_all(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
            self.inner.create_dir_all(path)
        }
        fn remove_dir_all(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
            self.inner.remove_dir_all(path)
        }
        fn remove_file(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
            self.inner.remove_file(path)
        }
        fn supports_exact_file_removal(&self) -> bool {
            true
        }
        fn write_file(
            &self,
            path: &str,
            data: Vec<u8>,
        ) -> Result<(), Box<dyn Error + Send + Sync>> {
            self.inner.write_file(path, data)
        }
        fn read_file(&self, path: &str) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
            self.inner.read_file(path)
        }
        fn copy_file_to_local(
            &self,
            source_path: &str,
            destination_path: &std::path::Path,
        ) -> Result<(), Box<dyn Error + Send + Sync>> {
            self.inner.copy_file_to_local(source_path, destination_path)
        }
        fn has_parquet_files(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
            self.inner.has_parquet_files(path)
        }
        fn join_path(&self, base: &str, component: &str) -> String {
            self.inner.join_path(base, component)
        }
        fn list_all_objects_with_prefix(
            &self,
            prefix: &str,
        ) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
            self.inner.list_all_objects_with_prefix(prefix)
        }
        fn read_file_with_version(
            &self,
            path: &str,
        ) -> Result<Option<VersionedRead>, Box<dyn Error + Send + Sync>> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.inner.read_file_with_version(path)
        }
        fn write_file_conditional(
            &self,
            path: &str,
            data: Vec<u8>,
            expected: Option<&ObjectVersion>,
        ) -> Result<ObjectVersion, ConditionalWriteError> {
            self.inner.write_file_conditional(path, data, expected)
        }
    }

    fn set(storage: &dyn StorageBackend) -> TiledPartSet {
        TiledPartSet::at(storage, "/out", "EUR").unwrap()
    }

    /// A part file written by a release without either marker.
    fn legacy_part(storage: &dyn StorageBackend, part: usize) {
        storage
            .write_file(
                &format!("{SAMPLE_DIR}/grm_part={part}/part-00000000.parquet"),
                b"legacy".to_vec(),
            )
            .unwrap();
    }

    /// Claim, open, write one zero-row file and finish part `part`.
    fn finished_part(storage: &dyn StorageBackend, part: (usize, usize)) {
        set(storage)
            .claim(storage, part, WriteMode::ErrorIfExists)
            .unwrap()
            .expect("a fresh part is claimed")
            .open(storage)
            .unwrap()
            .finish(storage)
            .unwrap();
    }

    fn recorded(storage: &dyn StorageBackend) -> Option<serde_json::Value> {
        storage
            .file_exists(MARKER)
            .unwrap()
            .then(|| serde_json::from_slice(&storage.read_file(MARKER).unwrap()).unwrap())
    }

    #[test]
    fn the_claim_writes_nothing_and_opening_records_the_part_count() {
        let storage = InMemoryStorageBackend::new();

        let claimed = set(&storage)
            .claim(&storage, (2, 4), WriteMode::ErrorIfExists)
            .unwrap()
            .expect("a fresh part is claimed");
        assert!(storage.snapshot().is_empty(), "the claim only reads");

        claimed.open(&storage).unwrap().finish(&storage).unwrap();
        assert_eq!(
            recorded(&storage),
            Some(serde_json::json!({"num_parts": 4}))
        );
        let completion: serde_json::Value = serde_json::from_slice(
            &storage
                .read_file(&format!("{SAMPLE_DIR}/grm_part=2/{COMPLETION_FILE_NAME}"))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            completion,
            serde_json::json!({"part": 2, "num_parts": 4, "files": 1, "cells": 0}),
            "an empty part writes one zero-row file and records it"
        );
    }

    #[test]
    fn a_marked_set_costs_one_read_and_no_listing_per_part() {
        let storage = CountingStorage::default();
        finished_part(&storage, (1, 8));
        storage.reads.store(0, Ordering::Relaxed);
        storage.listings.store(0, Ordering::Relaxed);

        for part in 2..=8 {
            finished_part(&storage, (part, 8));
        }

        assert!(storage.reads.load(Ordering::Relaxed) <= 7);
        assert_eq!(storage.listings.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn skip_declines_a_finished_part_and_refuses_an_unfinished_one() {
        let storage = InMemoryStorageBackend::new();
        finished_part(&storage, (1, 2));
        let before = storage.snapshot();
        let claimed = set(&storage)
            .claim(&storage, (1, 2), WriteMode::AppendSkipExisting)
            .unwrap();
        assert!(claimed.is_none());
        assert_eq!(storage.snapshot(), before);

        storage
            .remove_file(&format!("{SAMPLE_DIR}/grm_part=1/{COMPLETION_FILE_NAME}"))
            .unwrap();
        let err = set(&storage)
            .claim(&storage, (1, 2), WriteMode::AppendSkipExisting)
            .expect_err("a part with no completion marker did not finish")
            .to_string();
        assert!(err.contains(COMPLETION_FILE_NAME), "{err}");
        assert!(err.contains("--write-mode overwrite"), "{err}");
    }

    #[test]
    fn error_if_exists_refuses_a_written_part_with_the_overwrite_remedy() {
        let storage = InMemoryStorageBackend::new();
        finished_part(&storage, (1, 2));

        let err = set(&storage)
            .claim(&storage, (1, 2), WriteMode::ErrorIfExists)
            .expect_err("an existing part must be refused")
            .to_string();

        assert!(
            err.starts_with("grm: refusing to write over existing output"),
            "{err}"
        );
        assert!(err.contains("--write-mode overwrite"), "{err}");
    }

    #[test]
    fn error_if_exists_and_skip_refuse_parts_that_record_no_count() {
        for mode in [WriteMode::ErrorIfExists, WriteMode::AppendSkipExisting] {
            let storage = InMemoryStorageBackend::new();
            legacy_part(&storage, 1);
            let before = storage.snapshot();

            let err = set(&storage)
                .claim(&storage, (2, 2), mode)
                .expect_err("marker-less parts must be refused")
                .to_string();

            assert!(err.contains("grm_part=1"), "{mode}: {err}");
            assert!(err.contains(MARKER_FILE_NAME), "{mode}: {err}");
            assert_eq!(storage.snapshot(), before, "{mode}");
        }
    }

    #[test]
    fn overwrite_deletes_the_old_part_only_when_it_opens() {
        let storage = InMemoryStorageBackend::new();
        finished_part(&storage, (1, 2));
        let before = storage.snapshot();

        let claimed = set(&storage)
            .claim(&storage, (1, 2), WriteMode::Overwrite)
            .unwrap()
            .expect("overwrite claims the part");
        assert_eq!(storage.snapshot(), before, "the claim deletes nothing");

        claimed.open(&storage).unwrap();
        assert!(!storage
            .file_exists(&format!("{SAMPLE_DIR}/grm_part=1/{COMPLETION_FILE_NAME}"))
            .unwrap());
        assert!(!storage
            .has_parquet_files(&format!("{SAMPLE_DIR}/grm_part=1"))
            .unwrap());
    }

    #[test]
    fn overwrite_beside_unmarked_siblings_replaces_its_part_and_records_no_count() {
        let storage = InMemoryStorageBackend::new();
        legacy_part(&storage, 1);
        legacy_part(&storage, 2);

        set(&storage)
            .claim(&storage, (2, 2), WriteMode::Overwrite)
            .unwrap()
            .expect("overwrite claims the part")
            .open(&storage)
            .unwrap();

        assert_eq!(recorded(&storage), None);
        assert!(!storage
            .has_parquet_files(&format!("{SAMPLE_DIR}/grm_part=2"))
            .unwrap());
        assert!(storage
            .has_parquet_files(&format!("{SAMPLE_DIR}/grm_part=1"))
            .unwrap());
    }

    #[test]
    fn overwrite_of_the_only_unmarked_part_records_the_count() {
        let storage = InMemoryStorageBackend::new();
        legacy_part(&storage, 1);

        set(&storage)
            .claim(&storage, (1, 3), WriteMode::Overwrite)
            .unwrap()
            .expect("overwrite claims the part")
            .open(&storage)
            .unwrap();

        assert_eq!(
            recorded(&storage),
            Some(serde_json::json!({"num_parts": 3}))
        );
    }

    #[test]
    fn overwrite_does_not_cross_a_different_recorded_count() {
        let storage = InMemoryStorageBackend::new();
        finished_part(&storage, (1, 4));
        let before = storage.snapshot();

        let err = set(&storage)
            .claim(&storage, (1, 2), WriteMode::Overwrite)
            .expect_err("another K must be refused")
            .to_string();

        assert!(err.contains("num_parts 4"), "{err}");
        assert!(err.contains(&format!("delete '{SAMPLE_DIR}'")), "{err}");
        assert_eq!(storage.snapshot(), before);
    }

    #[test]
    fn the_second_of_two_first_parts_with_different_counts_is_refused_when_it_opens() {
        let storage = InMemoryStorageBackend::new();
        let first = set(&storage)
            .claim(&storage, (1, 4), WriteMode::ErrorIfExists)
            .unwrap()
            .expect("an empty set is claimed");
        finished_part(&storage, (1, 2));

        let err = first
            .open(&storage)
            .err()
            .expect("the racing count must be refused")
            .to_string();

        assert!(err.contains("num_parts 2"), "{err}");
        assert_eq!(
            recorded(&storage),
            Some(serde_json::json!({"num_parts": 2}))
        );
    }

    #[test]
    fn gather_lists_exactly_the_recorded_parts_in_order() {
        let storage = InMemoryStorageBackend::new();
        for part in [3, 1, 2] {
            finished_part(&storage, (part, 3));
        }

        let dirs: Vec<String> = set(&storage)
            .complete_parts(&storage)
            .unwrap()
            .into_iter()
            .map(|part| part.dir)
            .collect();
        assert_eq!(
            dirs,
            (1..=3)
                .map(|p| format!("{SAMPLE_DIR}/grm_part={p}"))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn gather_refuses_a_part_without_its_completion_marker() {
        let storage = InMemoryStorageBackend::new();
        finished_part(&storage, (1, 2));
        set(&storage)
            .claim(&storage, (2, 2), WriteMode::ErrorIfExists)
            .unwrap()
            .unwrap()
            .open(&storage)
            .unwrap()
            .write_cells(&[], &[], &storage)
            .unwrap();

        let err = set(&storage)
            .complete_parts(&storage)
            .err()
            .expect("an unfinished part must be refused")
            .to_string();

        assert!(err.contains("grm_part=2"), "{err}");
        assert!(err.contains(COMPLETION_FILE_NAME), "{err}");
    }
}
