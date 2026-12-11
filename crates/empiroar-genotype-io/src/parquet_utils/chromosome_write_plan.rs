//! Per-chromosome write planning for writers of a `chrom=<C>/part-<N>.parquet`
//! roar dataset, the commit that retires what an overwrite replaced, and the
//! retirement of a whole dataset by a run that writes none.
//!
//! Planning costs one directory listing per chromosome, and the post-commit
//! cleanup one more per replaced chromosome. Nothing here lists the dataset
//! root recursively.

use std::collections::HashSet;
use std::error::Error;
use std::path::Path;
use std::sync::Mutex;

use empiroar_storage::part_files::parse_part_index;
use empiroar_storage::partition_encoding::{build_partition_segment, PartitionValueError};
use empiroar_storage::{is_remote, StorageBackend, WriteMode};

use super::chromosome_claim::{claim_holder, foreign_claim_message};
use super::{
    commit_metadata_incremental_cas, ChromosomeFileMapping, ClaimOwner, MetadataContribution,
    ParquetDatasetMetadata,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkWriteAction {
    Write,
    SkipExisting,
}

#[derive(Debug, Clone)]
pub struct ChromWritePlan {
    pub start_file_index: usize,
    /// An overwrite of a chromosome that already has parts. The new parts are
    /// written after them, and the old ones are removed only once the new
    /// metadata is committed (see [`ReplacedChromosomes`]).
    pub replaces_existing: bool,
    pub chunk_actions: Vec<ChunkWriteAction>,
    /// Part files of this chromosome that no catalog references and that the
    /// run's own claim attributes to an earlier attempt of it. The run
    /// removes them (see [`ChromWritePlan::clear_uncommitted_parts`]) before
    /// rewriting the chromosome, so a resume leaves nothing unreferenced.
    pub uncommitted_parts: Vec<String>,
}

impl ChromWritePlan {
    /// Remove the part files an interrupted attempt of this chromosome left,
    /// once the caller holds the chromosome's claim.
    ///
    /// Planning only reads, so a refusal elsewhere in the run leaves the
    /// output untouched; this is the first write that undoes an earlier
    /// attempt, and it runs after the claim is staked so no other writer can
    /// be racing the removal. Errs on the first file that cannot be removed:
    /// writing beside a part that should have been cleared would leave it
    /// unreferenced in the output.
    ///
    /// # Arguments
    /// * `base_path` - the dataset root.
    /// * `chrom` - the chromosome this plan was made for.
    /// * `storage` - the backend holding the dataset.
    pub fn clear_uncommitted_parts(
        &self,
        base_path: &str,
        chrom: &str,
        storage: &dyn StorageBackend,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        if self.uncommitted_parts.is_empty() {
            return Ok(());
        }
        let chrom_dir = chrom_dir_path(base_path, chrom, storage)?;
        for part in &self.uncommitted_parts {
            storage.remove_file(&storage.join_path(&chrom_dir, part))?;
        }
        log::info!(
            "chrom={chrom}: removed {} uncommitted part(s) left by an interrupted run of this owner",
            self.uncommitted_parts.len()
        );
        Ok(())
    }
}

/// The chromosomes an overwrite is replacing, or a retirement is removing.
///
/// Under [`commit_replacing`], their old parts stay on disk while the new ones
/// are written beside them, so the committed metadata is the switch from one
/// dataset to the other. A run that fails, or that wrote no parts, never
/// commits and leaves the previous dataset readable; [`commit_replacing`]
/// refuses the second case with [`EmptyOverwrite`]. Under
/// [`retire_replacing`], removing the catalog is the switch to no dataset.
/// Either way the old parts are deleted only after the switch, and that
/// deletion is best effort: the run has already succeeded, so a part it cannot
/// remove is left unreferenced for the next overwrite of that chromosome.
#[derive(Debug, Default)]
pub struct ReplacedChromosomes(Mutex<Vec<String>>);

impl ReplacedChromosomes {
    /// Every file of each of `chromosomes` is to be removed, whatever a plan
    /// would find in it.
    pub(crate) fn all(chromosomes: Vec<String>) -> Self {
        Self(Mutex::new(chromosomes))
    }

    pub fn record(&self, plan: &ChromWritePlan, chrom: &str) {
        if plan.replaces_existing {
            self.0
                .lock()
                .expect("replaced chromosome list poisoned")
                .push(chrom.to_owned());
        }
    }

    fn chromosomes(&self) -> Vec<String> {
        self.0
            .lock()
            .expect("replaced chromosome list poisoned")
            .clone()
    }

    /// Delete every file in each replaced chromosome's directory that
    /// `committed` does not reference. That is what clearing the directory
    /// before the write would leave, including an `append-skip-existing`
    /// `.claim` marker, which would otherwise block the next appender. `held`
    /// names the files in the logs, e.g. "the overwrite replaced".
    ///
    /// A local directory left with nothing in it is removed too, so the next
    /// run does not plan a chromosome that no longer exists. Object stores have
    /// no directory to remove.
    ///
    /// Each failure is logged and skipped, so one file or chromosome that
    /// cannot be cleaned does not keep the others from being cleaned.
    fn remove_superseded_parts(
        self,
        base_path: &str,
        committed: &[ChromosomeFileMapping],
        held: &str,
        storage: &dyn StorageBackend,
    ) {
        let chromosomes = self
            .0
            .into_inner()
            .expect("replaced chromosome list poisoned");
        for chrom in chromosomes {
            let keep: HashSet<&str> = committed
                .iter()
                .filter(|mapping| mapping.chrom == chrom)
                .filter_map(|mapping| Path::new(&mapping.file_path).file_name()?.to_str())
                .collect();
            let chrom_dir = match chrom_dir_path(base_path, &chrom, storage) {
                Ok(dir) => dir,
                Err(e) => {
                    log::warn!("chrom={chrom}: not cleaned up: {e}");
                    continue;
                }
            };
            let entries = match storage.list_directory(&chrom_dir) {
                Ok(entries) => entries,
                Err(e) => {
                    log::warn!(
                        "chrom={chrom}: could not list {chrom_dir} to remove the files {held} \
                         ({e}); they are unreferenced by metadata.json and the next overwrite \
                         of chrom={chrom} removes them"
                    );
                    continue;
                }
            };
            let mut removed = 0usize;
            let mut left_behind = Vec::new();
            for entry in entries
                .iter()
                .filter(|entry| !entry.ends_with('/') && !keep.contains(entry.as_str()))
            {
                let path = storage.join_path(&chrom_dir, entry);
                match storage.remove_file(&path) {
                    Ok(()) => removed += 1,
                    Err(e) => left_behind.push(format!("{path} ({e})")),
                }
            }
            log::info!("chrom={chrom}: removed {removed} file(s) {held}");
            if !left_behind.is_empty() {
                log::warn!(
                    "chrom={chrom}: could not remove {} file(s) {held}: {}; they are \
                     unreferenced by metadata.json and the next overwrite of chrom={chrom} \
                     removes them",
                    left_behind.len(),
                    left_behind.join(", ")
                );
            } else if keep.is_empty() && !is_remote(&chrom_dir) {
                // Non-recursive: anything this cleanup did not remove keeps
                // the directory, and with it a reason to look again.
                if let Err(e) = std::fs::remove_dir(&chrom_dir) {
                    log::debug!("chrom={chrom}: kept {chrom_dir}: {e}");
                }
            }
        }
    }
}

/// An overwrite that wrote no parts would commit an empty catalog over the
/// chromosomes it replaces and then delete them. Refused instead, so the
/// previous dataset stays as it was.
#[derive(Debug)]
pub struct EmptyOverwrite {
    replaced: Vec<String>,
}

impl std::fmt::Display for EmptyOverwrite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the overwrite wrote no parts, so it would replace chrom {} with nothing; \
             nothing was committed and the previous dataset is unchanged",
            self.replaced.join(", ")
        )
    }
}

impl Error for EmptyOverwrite {}

/// Commit `contribution`, then delete the parts of every chromosome it
/// replaced. The one commit path for writers that plan with
/// [`plan_chromosome_writes`].
///
/// Errs with [`EmptyOverwrite`] when an overwrite brings no new parts but
/// replaces some, before anything is committed; otherwise only when the commit
/// does. Once it succeeds the dataset is the new one, so a failure to delete
/// the replaced parts is logged, not returned, and the caller goes on to its
/// post-commit steps (reports, run metrics).
pub fn commit_replacing(
    base_path: &str,
    contribution: MetadataContribution,
    write_mode: WriteMode,
    replaced: ReplacedChromosomes,
    storage: &dyn StorageBackend,
) -> Result<(), Box<dyn Error>> {
    if write_mode == WriteMode::Overwrite && contribution.new_file_mappings.is_empty() {
        let replaced = replaced.chromosomes();
        if !replaced.is_empty() {
            return Err(Box::new(EmptyOverwrite { replaced }));
        }
    }
    let committed = contribution.new_file_mappings.clone();
    commit_metadata_incremental_cas(base_path, contribution, write_mode, storage)?;
    replaced.remove_superseded_parts(base_path, &committed, OVERWRITE_REPLACED, storage);
    Ok(())
}

const OVERWRITE_REPLACED: &str = "the overwrite replaced";

/// Remove the catalog when `remove_catalog`, then every file of each of
/// `replaced`'s chromosomes. The one retirement path for a writer that leaves
/// its output holding no dataset.
///
/// Errs only when the catalog cannot be removed, and then removes no part, so
/// the dataset stays readable. Once the catalog is gone there is no dataset,
/// so a failure to delete a part is logged, not returned; the part is left
/// unreferenced, and an `error-if-exists` survey reports it.
pub(crate) fn retire_replacing(
    base_path: &str,
    remove_catalog: bool,
    replaced: ReplacedChromosomes,
    storage: &dyn StorageBackend,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    if remove_catalog {
        storage.remove_file(&storage.join_path(base_path, "metadata.json"))?;
    }
    replaced.remove_superseded_parts(base_path, &[], "the retired dataset held", storage);
    Ok(())
}

/// `chrom=<C>` under `base_path`. The value is validated, so a chromosome name
/// cannot step outside the dataset.
fn chrom_dir_path(
    base_path: &str,
    chrom: &str,
    storage: &dyn StorageBackend,
) -> Result<String, PartitionValueError> {
    Ok(storage.join_path(base_path, &build_partition_segment("chrom", chrom)?))
}

/// What one listing of a chromosome directory says about its parts and claim.
struct ExistingParts {
    /// `part-*.parquet` and any other `.parquet` file, sorted.
    parquet_files: Vec<String>,
    next_index: usize,
    has_claim: bool,
}

impl ExistingParts {
    fn list(
        base_path: &str,
        chrom: &str,
        storage: &dyn StorageBackend,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let entries = storage.list_directory(&chrom_dir_path(base_path, chrom, storage)?)?;
        let mut parquet_files: Vec<String> = entries
            .iter()
            .filter(|entry| entry.ends_with(".parquet"))
            .cloned()
            .collect();
        parquet_files.sort();
        Ok(Self {
            parquet_files,
            next_index: entries
                .iter()
                .filter_map(|entry| parse_part_index(entry))
                .max()
                .map_or(0, |index| index + 1),
            has_claim: entries.iter().any(|entry| entry == CLAIM_MARKER),
        })
    }
}

const CLAIM_MARKER: &str = ".claim";

fn has_overlap(metadata: &ParquetDatasetMetadata, chrom: &str, min_pos: u32, max_pos: u32) -> bool {
    metadata
        .file_mappings
        .iter()
        .any(|m| m.chrom == chrom && !(max_pos < m.min_pos || min_pos > m.max_pos))
}

/// Plan how one chromosome is written under `write_mode`, from one directory
/// listing of it. Writes nothing.
///
/// Under `append-skip-existing` the catalog decides what is already done: a
/// chunk is skipped only when `existing_metadata` maps an overlapping range.
/// Parts on disk that the catalog does not map were never committed, so they
/// are never a reason to skip. A chromosome the catalog does not map but that
/// holds parts is therefore one of:
/// * claimed by `claim_owner`: an interrupted attempt of this run. It is
///   rewritten, and its parts are listed in [`ChromWritePlan::uncommitted_parts`]
///   for the caller to clear once it holds the claim;
/// * claimed by another owner, or by an unidentifiable marker: refused, naming
///   the holder (the claim error `claim_chromosome` raises, earlier);
/// * not claimed at all: refused, because no one can say whether the parts are
///   complete, in flight or abandoned, and skipping them would silently
///   omit the chromosome from the catalog.
///
/// A foreign claim is refused whether or not parts exist, so a run's refusal
/// comes before the first claim it would stake.
///
/// # Arguments
/// * `base_path` - the dataset root.
/// * `chrom` - the chromosome to plan.
/// * `write_mode` - the run's write mode.
/// * `existing_metadata` - the committed catalog, if any.
/// * `chunk_ranges` - the inclusive position span of each chunk to write.
/// * `claim_owner` - the owner the caller will stake `.claim` markers as.
///   Callers that do not claim pass `None`, which makes every
///   `append-skip-existing` chromosome with unmapped parts unattributable.
/// * `storage` - the backend holding the dataset.
pub fn plan_chromosome_writes(
    base_path: &str,
    chrom: &str,
    write_mode: WriteMode,
    existing_metadata: Option<&ParquetDatasetMetadata>,
    chunk_ranges: &[(u32, u32)],
    claim_owner: Option<&ClaimOwner>,
    storage: &dyn StorageBackend,
) -> Result<ChromWritePlan, Box<dyn Error + Send + Sync>> {
    let existing = ExistingParts::list(base_path, chrom, storage)?;
    let chrom_has_existing_data = !existing.parquet_files.is_empty();
    let existing_chrom_mapping_count = existing_metadata
        .map(|meta| {
            meta.file_mappings
                .iter()
                .filter(|m| m.chrom == chrom)
                .count()
        })
        .unwrap_or(0);
    let has_existing_overlap_info = existing_chrom_mapping_count > 0;

    match write_mode {
        WriteMode::ErrorIfExists => {
            if chrom_has_existing_data || has_existing_overlap_info {
                return Err(format!(
                    "Cannot write chromosome '{}' in error-if-exists mode: output already contains parquet files",
                    chrom
                )
                .into());
            }
            Ok(ChromWritePlan {
                start_file_index: 0,
                replaces_existing: false,
                chunk_actions: vec![ChunkWriteAction::Write; chunk_ranges.len()],
                uncommitted_parts: Vec::new(),
            })
        }
        WriteMode::Overwrite => Ok(ChromWritePlan {
            start_file_index: if chrom_has_existing_data {
                existing.next_index
            } else {
                0
            },
            replaces_existing: chrom_has_existing_data,
            chunk_actions: vec![ChunkWriteAction::Write; chunk_ranges.len()],
            uncommitted_parts: Vec::new(),
        }),
        WriteMode::AppendSkipExisting => {
            let own_claim = match (claim_owner, existing.has_claim) {
                (Some(owner), true) => {
                    let marker = storage
                        .join_path(&chrom_dir_path(base_path, chrom, storage)?, CLAIM_MARKER);
                    let holder = claim_holder(&marker, storage);
                    if holder.as_deref() != Some(owner.token()) {
                        return Err(foreign_claim_message(chrom, &marker, holder.as_deref()).into());
                    }
                    Some(owner)
                }
                _ => None,
            };

            if let Some(meta) = existing_metadata.filter(|_| has_existing_overlap_info) {
                let chunk_actions = chunk_ranges
                    .iter()
                    .map(|(min_pos, max_pos)| {
                        if has_overlap(meta, chrom, *min_pos, *max_pos) {
                            ChunkWriteAction::SkipExisting
                        } else {
                            ChunkWriteAction::Write
                        }
                    })
                    .collect();
                return Ok(ChromWritePlan {
                    start_file_index: existing.next_index,
                    replaces_existing: false,
                    chunk_actions,
                    uncommitted_parts: Vec::new(),
                });
            }

            // The catalog maps nothing of this chromosome, so whatever parts
            // it holds were never committed.
            if chrom_has_existing_data && own_claim.is_none() {
                return Err(unattributable_parts_message(chrom, &existing.parquet_files).into());
            }
            Ok(ChromWritePlan {
                start_file_index: 0,
                replaces_existing: false,
                chunk_actions: vec![ChunkWriteAction::Write; chunk_ranges.len()],
                uncommitted_parts: existing.parquet_files,
            })
        }
    }
}

fn unattributable_parts_message(chrom: &str, parts: &[String]) -> String {
    format!(
        "chromosome {chrom} holds {} part file(s) ({}) that metadata.json does not reference \
         and that no {CLAIM_MARKER} marker attributes to a run, so append-skip-existing cannot \
         tell whether they are complete, in flight or abandoned, and will not skip the \
         chromosome or write beside them. Remove chrom={chrom}/ if they are abandoned, or \
         rerun with --write-mode overwrite",
        parts.len(),
        parts.join(", ")
    )
}

/// Local storage for tests that counts listings and injects failures.
#[cfg(test)]
pub(crate) mod test_storage {
    use std::error::Error;
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use empiroar_storage::{
        ConditionalWriteError, LocalStorageBackend, ObjectVersion, StorageBackend, VersionedRead,
    };

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum StorageOp {
        ListDirectory,
        RemoveFile,
        WriteFile,
    }

    /// Local storage that counts directory listings, and whose `op` fails for
    /// every path ending in `path_suffix`.
    pub(crate) struct FaultyStorage {
        inner: LocalStorageBackend,
        fault: Option<(StorageOp, &'static str)>,
        /// Request process cancellation once a write to a path ending in this
        /// suffix has landed.
        cancel_after_write: Option<&'static str>,
        pub(crate) listings: AtomicUsize,
        pub(crate) recursive_listings: AtomicUsize,
    }

    impl FaultyStorage {
        pub(crate) fn failing(op: StorageOp, path_suffix: &'static str) -> Self {
            Self {
                fault: Some((op, path_suffix)),
                ..Self::counting()
            }
        }

        pub(crate) fn cancelling_after_write(path_suffix: &'static str) -> Self {
            Self {
                cancel_after_write: Some(path_suffix),
                ..Self::counting()
            }
        }

        pub(crate) fn counting() -> Self {
            Self {
                inner: LocalStorageBackend::new(),
                fault: None,
                cancel_after_write: None,
                listings: AtomicUsize::new(0),
                recursive_listings: AtomicUsize::new(0),
            }
        }

        fn inject(&self, op: StorageOp, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
            match self.fault {
                Some((fault, suffix)) if fault == op && path.ends_with(suffix) => {
                    Err(format!("injected {op:?} failure for {path}").into())
                }
                _ => Ok(()),
            }
        }
    }

    impl StorageBackend for FaultyStorage {
        fn exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
            self.inner.exists(path)
        }
        fn list_directory(&self, path: &str) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
            self.listings.fetch_add(1, Ordering::Relaxed);
            self.inject(StorageOp::ListDirectory, path)?;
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
            self.inject(StorageOp::RemoveFile, path)?;
            self.inner.remove_file(path)
        }
        fn supports_exact_file_removal(&self) -> bool {
            self.inner.supports_exact_file_removal()
        }
        fn write_file(
            &self,
            path: &str,
            data: Vec<u8>,
        ) -> Result<(), Box<dyn Error + Send + Sync>> {
            self.inject(StorageOp::WriteFile, path)?;
            self.inner.write_file(path, data)?;
            if self
                .cancel_after_write
                .is_some_and(|suffix| path.ends_with(suffix))
            {
                empiroar_core::cancel::request_cancel();
            }
            Ok(())
        }
        fn read_file(&self, path: &str) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
            self.inner.read_file(path)
        }
        fn copy_file_to_local(
            &self,
            source_path: &str,
            destination_path: &Path,
        ) -> Result<(), Box<dyn Error + Send + Sync>> {
            self.inner.copy_file_to_local(source_path, destination_path)
        }
        fn file_exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
            self.inner.file_exists(path)
        }
        fn has_parquet_files(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
            self.listings.fetch_add(1, Ordering::Relaxed);
            self.inner.has_parquet_files(path)
        }
        fn join_path(&self, base: &str, component: &str) -> String {
            self.inner.join_path(base, component)
        }
        fn list_all_objects_with_prefix(
            &self,
            prefix: &str,
        ) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
            self.recursive_listings.fetch_add(1, Ordering::Relaxed);
            self.inner.list_all_objects_with_prefix(prefix)
        }
        fn read_file_with_version(
            &self,
            path: &str,
        ) -> Result<Option<VersionedRead>, Box<dyn Error + Send + Sync>> {
            self.inner.read_file_with_version(path)
        }
        fn write_file_conditional(
            &self,
            path: &str,
            data: Vec<u8>,
            expected: Option<&ObjectVersion>,
        ) -> Result<ObjectVersion, ConditionalWriteError> {
            self.inject(StorageOp::WriteFile, path)
                .map_err(ConditionalWriteError::Storage)?;
            self.inner.write_file_conditional(path, data, expected)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_storage::{FaultyStorage, StorageOp};
    use super::*;
    use crate::parquet_utils::read_existing_metadata_with_storage;
    use empiroar_storage::LocalStorageBackend;
    use std::fs;
    use std::sync::atomic::Ordering;

    fn metadata_with_mapping(chrom: &str, min_pos: u32, max_pos: u32) -> ParquetDatasetMetadata {
        ParquetDatasetMetadata {
            total_sample_count: 1,
            total_entity_count: 1,
            sample_ids: vec!["s1".to_string()],
            description: "test".to_string(),
            file_mappings: vec![ChromosomeFileMapping {
                chrom: chrom.to_string(),
                min_pos,
                max_pos,
                file_path: format!("chrom={}/part-0.parquet", chrom),
                row_count: 0,
            }],
            roar_format_version: empiroar_core::CURRENT_ROAR_FORMAT_VERSION,
            package_version: "test".to_string(),
            last_updated_utc: "test".to_string(),
            duration_seconds: None,
            resource_profile: None,
            reference_used: false,
            minor_allele_encoded: false,
            reference_unaligned_variants: None,
            genetic_entity_type: Default::default(),
            hard_calls: None,
        }
    }

    #[test]
    fn error_if_exists_fails_on_existing_chrom_files() {
        let temp_dir = tempfile::tempdir().unwrap();
        let chrom_dir = temp_dir.path().join("chrom=chr1");
        fs::create_dir_all(&chrom_dir).unwrap();
        fs::write(chrom_dir.join("part-0.parquet"), b"x").unwrap();

        let err = plan_chromosome_writes(
            temp_dir.path().to_str().unwrap(),
            "chr1",
            WriteMode::ErrorIfExists,
            None,
            &[(100, 200)],
            None,
            &LocalStorageBackend::new(),
        )
        .expect_err("existing parquet files must be rejected in ErrorIfExists mode");

        // The rejection must be the specific existing-files-in-ErrorIfExists
        // error (naming the chromosome and the mode), not any other failure
        // (e.g. a bad path). Asserting only `is_err()` would not distinguish.
        let msg = err.to_string();
        assert!(
            msg.contains("error-if-exists") && msg.contains("chr1"),
            "error must name the mode and chromosome, got: {msg}"
        );
    }

    #[test]
    fn error_if_exists_succeeds_when_chrom_dir_is_empty() {
        // Control for the test above: with no pre-existing parquet files,
        // ErrorIfExists must PLAN a normal write — proving the error there is
        // triggered by the existing files, not by ErrorIfExists per se.
        let temp_dir = tempfile::tempdir().unwrap();

        let plan = plan_chromosome_writes(
            temp_dir.path().to_str().unwrap(),
            "chr1",
            WriteMode::ErrorIfExists,
            None,
            &[(100, 200)],
            None,
            &LocalStorageBackend::new(),
        )
        .expect("empty output dir must be writable in ErrorIfExists mode");

        assert_eq!(plan.start_file_index, 0);
        assert!(!plan.replaces_existing);
        assert_eq!(plan.chunk_actions, vec![ChunkWriteAction::Write]);
    }

    /// An overwrite writes after the existing parts instead of deleting them
    /// first, so they stay readable until the new metadata is committed.
    #[test]
    fn overwrite_writes_beside_the_parts_it_replaces() {
        let temp_dir = tempfile::tempdir().unwrap();
        let chrom_dir = temp_dir.path().join("chrom=chr1");
        fs::create_dir_all(&chrom_dir).unwrap();
        fs::write(chrom_dir.join("part-0.parquet"), b"x").unwrap();
        fs::write(chrom_dir.join("part-1.parquet"), b"x").unwrap();

        let plan = plan_chromosome_writes(
            temp_dir.path().to_str().unwrap(),
            "chr1",
            WriteMode::Overwrite,
            None,
            &[(100, 200)],
            None,
            &LocalStorageBackend::new(),
        )
        .unwrap();
        assert!(plan.replaces_existing);
        assert_eq!(plan.start_file_index, 2);
        assert_eq!(plan.chunk_actions, vec![ChunkWriteAction::Write]);
        assert!(
            chrom_dir.join("part-0.parquet").exists(),
            "planning deletes nothing"
        );
    }

    #[test]
    fn an_overwrite_of_an_empty_chromosome_starts_at_zero() {
        let temp_dir = tempfile::tempdir().unwrap();
        let plan = plan_chromosome_writes(
            temp_dir.path().to_str().unwrap(),
            "chr1",
            WriteMode::Overwrite,
            None,
            &[(100, 200)],
            None,
            &LocalStorageBackend::new(),
        )
        .unwrap();
        assert!(!plan.replaces_existing);
        assert_eq!(plan.start_file_index, 0);
    }

    /// After the commit only the parts the new metadata references remain, as
    /// if the directory had been cleared before the write.
    #[test]
    fn superseded_parts_are_removed_and_committed_ones_kept() {
        let temp_dir = tempfile::tempdir().unwrap();
        let base = temp_dir.path().to_str().unwrap();
        let chrom_dir = temp_dir.path().join("chrom=chr1");
        fs::create_dir_all(&chrom_dir).unwrap();
        for name in [
            "part-0.parquet",
            "part-1.parquet",
            "part-2.parquet",
            ".claim",
        ] {
            fs::write(chrom_dir.join(name), b"x").unwrap();
        }
        let storage = LocalStorageBackend::new();
        let plan = plan_chromosome_writes(
            base,
            "chr1",
            WriteMode::Overwrite,
            None,
            &[(100, 200)],
            None,
            &storage,
        )
        .unwrap();
        let replaced = ReplacedChromosomes::default();
        replaced.record(&plan, "chr1");
        let committed = [ChromosomeFileMapping {
            chrom: "chr1".to_owned(),
            min_pos: 100,
            max_pos: 200,
            file_path: "chrom=chr1/part-2.parquet".to_owned(),
            row_count: 1,
        }];
        replaced.remove_superseded_parts(base, &committed, OVERWRITE_REPLACED, &storage);

        let mut left: Vec<String> = fs::read_dir(&chrom_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        assert_eq!(left, ["part-2.parquet"]);
    }

    /// The listing budget: one per chromosome to plan, one more per replaced
    /// chromosome to clean up, and never a recursive listing of the root.
    #[test]
    fn an_overwrite_lists_each_chromosome_at_most_twice_and_never_the_root() {
        let storage = FaultyStorage::counting();
        let pending = PendingOverwrite::over_with(&["chr1", "chr2", "chr3"], &storage);
        assert_eq!(storage.listings.load(Ordering::Relaxed), 3, "one per plan");

        let (dir, result) = pending.commit(&storage);
        result.unwrap();
        assert_eq!(storage.listings.load(Ordering::Relaxed), 6);
        assert_eq!(storage.recursive_listings.load(Ordering::Relaxed), 0);
        assert_eq!(files_in(&dir, "chr2"), ["part-2.parquet"]);
    }

    /// An overwrite whose commit keeps nothing of a chromosome removes the
    /// directory itself, `.claim` included, at one listing.
    #[test]
    fn a_replaced_chromosome_the_commit_keeps_nothing_of_is_removed_whole() {
        let storage = FaultyStorage::counting();
        let mut pending = PendingOverwrite::over_with(&["chr1", "chr2"], &storage);
        fs::write(pending.dir.path().join("chrom=chr2/.claim"), b"x").unwrap();
        pending
            .contribution
            .new_file_mappings
            .retain(|mapping| mapping.chrom == "chr1");
        let listed_by_plans = storage.listings.load(Ordering::Relaxed);

        let (dir, result) = pending.commit(&storage);
        result.unwrap();

        assert!(!dir.path().join("chrom=chr2").exists());
        assert_eq!(files_in(&dir, "chr1"), ["part-2.parquet"]);
        assert_eq!(
            storage.listings.load(Ordering::Relaxed) - listed_by_plans,
            2
        );
    }

    /// A chromosome name is a path segment, validated before it reaches a
    /// listing or a delete.
    #[test]
    fn a_chromosome_name_that_steps_outside_the_dataset_is_refused() {
        let temp_dir = tempfile::tempdir().unwrap();
        let err = plan_chromosome_writes(
            temp_dir.path().to_str().unwrap(),
            "chr1/../x",
            WriteMode::Overwrite,
            None,
            &[],
            None,
            &LocalStorageBackend::new(),
        )
        .expect_err("a '/' in a chromosome name must be refused");
        assert!(err.to_string().contains("chr1/../x"), "{err}");
    }

    #[test]
    fn cleanup_never_follows_a_chromosome_name_outside_the_dataset() {
        let root = tempfile::tempdir().unwrap();
        let base = root.path().join("dataset");
        // `chrom=x/../..` under `base` would resolve to `root` itself.
        fs::create_dir_all(base.join("chrom=x")).unwrap();
        fs::write(root.path().join("bystander.txt"), b"keep").unwrap();
        let replaced = ReplacedChromosomes::all(vec!["x/../..".to_owned()]);

        replaced.remove_superseded_parts(
            base.to_str().unwrap(),
            &[],
            OVERWRITE_REPLACED,
            &LocalStorageBackend::new(),
        );

        assert!(root.path().join("bystander.txt").exists());
        assert!(base.exists());
    }

    /// An overwrite with no new parts would commit an empty catalog and delete
    /// what it replaced. It is refused before the commit instead.
    #[test]
    fn an_overwrite_with_no_new_parts_is_refused_and_removes_nothing() {
        let mut pending = PendingOverwrite::over(&["chr1", "chr2"]);
        for chrom in ["chr1", "chr2"] {
            fs::remove_file(
                pending
                    .dir
                    .path()
                    .join(format!("chrom={chrom}/part-2.parquet")),
            )
            .unwrap();
        }
        pending.contribution.new_file_mappings.clear();

        let (dir, result) = pending.commit(&LocalStorageBackend::new());

        let err = result.expect_err("an empty overwrite must be refused");
        assert!(
            err.contains("would replace chrom chr1, chr2 with nothing"),
            "{err}"
        );
        assert!(!dir.path().join("metadata.json").exists());
        for chrom in ["chr1", "chr2"] {
            assert_eq!(files_in(&dir, chrom), ["part-0.parquet", "part-1.parquet"]);
        }
    }

    /// The per-file cleanup touches only files: a subdirectory stays, and so
    /// does the chromosome directory that holds it.
    #[test]
    fn cleanup_leaves_a_subdirectory_and_its_parent_in_place() {
        let mut pending = PendingOverwrite::over(&["chr1", "chr2"]);
        fs::create_dir_all(pending.dir.path().join("chrom=chr2/nested")).unwrap();
        fs::write(pending.dir.path().join("chrom=chr2/nested/keep.txt"), b"x").unwrap();
        pending
            .contribution
            .new_file_mappings
            .retain(|mapping| mapping.chrom == "chr1");

        let (dir, result) = pending.commit(&LocalStorageBackend::new());
        result.unwrap();

        assert_eq!(files_in(&dir, "chr2"), ["nested"]);
        assert!(dir.path().join("chrom=chr2/nested/keep.txt").exists());
    }

    /// A chromosome the catalog maps is skipped from one listing, whatever
    /// parts sit beside the committed one.
    #[test]
    fn a_skip_plan_lists_its_chromosome_once() {
        let temp_dir = tempfile::tempdir().unwrap();
        let chrom_dir = temp_dir.path().join("chrom=chr1");
        fs::create_dir_all(&chrom_dir).unwrap();
        fs::write(chrom_dir.join("part-0.parquet"), b"x").unwrap();
        fs::write(chrom_dir.join("part-4.parquet"), b"x").unwrap();
        let storage = FaultyStorage::counting();
        let metadata = metadata_with_mapping("chr1", 100, 200);

        let plan = plan_chromosome_writes(
            temp_dir.path().to_str().unwrap(),
            "chr1",
            WriteMode::AppendSkipExisting,
            Some(&metadata),
            &[(100, 200)],
            None,
            &storage,
        )
        .unwrap();
        assert_eq!(plan.start_file_index, 5);
        assert_eq!(plan.chunk_actions, vec![ChunkWriteAction::SkipExisting]);
        assert_eq!(storage.listings.load(Ordering::Relaxed), 1);
    }

    fn new_part(chrom: &str, part: &str) -> ChromosomeFileMapping {
        ChromosomeFileMapping {
            chrom: chrom.to_owned(),
            min_pos: 100,
            max_pos: 200,
            file_path: format!("chrom={chrom}/{part}"),
            row_count: 1,
        }
    }

    fn contribution_of(new_file_mappings: Vec<ChromosomeFileMapping>) -> MetadataContribution {
        MetadataContribution {
            sample_ids: vec!["s1".to_owned()],
            description: "test".to_owned(),
            new_file_mappings,
            duration_seconds: None,
            resource_profile: None,
            coding: Default::default(),
        }
    }

    /// An overwrite of `chromosomes`, each holding `part-0` and `part-1` from
    /// the previous run, that has written its new part beside them and has yet
    /// to commit.
    struct PendingOverwrite {
        dir: tempfile::TempDir,
        replaced: ReplacedChromosomes,
        contribution: MetadataContribution,
    }

    impl PendingOverwrite {
        fn over(chromosomes: &[&str]) -> Self {
            Self::over_with(chromosomes, &LocalStorageBackend::new())
        }

        fn over_with(chromosomes: &[&str], storage: &dyn StorageBackend) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let base = dir.path().to_str().unwrap();
            let replaced = ReplacedChromosomes::default();
            let mut new_file_mappings = Vec::new();
            for &chrom in chromosomes {
                let chrom_dir = dir.path().join(format!("chrom={chrom}"));
                fs::create_dir_all(&chrom_dir).unwrap();
                fs::write(chrom_dir.join("part-0.parquet"), b"old").unwrap();
                fs::write(chrom_dir.join("part-1.parquet"), b"old").unwrap();
                let plan = plan_chromosome_writes(
                    base,
                    chrom,
                    WriteMode::Overwrite,
                    None,
                    &[(100, 200)],
                    None,
                    storage,
                )
                .unwrap();
                replaced.record(&plan, chrom);
                let part = format!("part-{}.parquet", plan.start_file_index);
                fs::write(chrom_dir.join(&part), b"new").unwrap();
                new_file_mappings.push(new_part(chrom, &part));
            }
            Self {
                dir,
                replaced,
                contribution: contribution_of(new_file_mappings),
            }
        }

        fn commit(self, storage: &dyn StorageBackend) -> (tempfile::TempDir, Result<(), String>) {
            let result = commit_replacing(
                self.dir.path().to_str().unwrap(),
                self.contribution,
                WriteMode::Overwrite,
                self.replaced,
                storage,
            )
            .map_err(|e| e.to_string());
            (self.dir, result)
        }
    }

    fn files_in(dir: &tempfile::TempDir, chrom: &str) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir.path().join(format!("chrom={chrom}")))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    fn committed_paths(dir: &tempfile::TempDir) -> Vec<String> {
        read_existing_metadata_with_storage(
            dir.path().to_str().unwrap(),
            &LocalStorageBackend::new(),
        )
        .unwrap()
        .expect("metadata.json is committed")
        .file_mappings
        .into_iter()
        .map(|m| m.file_path)
        .collect()
    }

    /// Once the new metadata is committed the run has succeeded, so a part that
    /// cannot be removed is left behind rather than failing the run, and the
    /// rest of the cleanup still happens.
    #[test]
    fn a_part_that_cannot_be_removed_after_the_commit_does_not_fail_the_run() {
        let storage = FaultyStorage::failing(StorageOp::RemoveFile, "chrom=chr1/part-0.parquet");
        let (dir, result) = PendingOverwrite::over(&["chr1", "chr2"]).commit(&storage);

        result.expect("cleanup after a successful commit is best effort");
        assert_eq!(
            committed_paths(&dir),
            ["chrom=chr1/part-2.parquet", "chrom=chr2/part-2.parquet"]
        );
        assert_eq!(files_in(&dir, "chr1"), ["part-0.parquet", "part-2.parquet"]);
        assert_eq!(files_in(&dir, "chr2"), ["part-2.parquet"]);
    }

    #[test]
    fn a_chromosome_that_cannot_be_listed_after_the_commit_does_not_stop_the_others() {
        let storage = FaultyStorage::failing(StorageOp::ListDirectory, "chrom=chr1");
        let (dir, result) = PendingOverwrite::over(&["chr1", "chr2"]).commit(&storage);

        result.expect("cleanup after a successful commit is best effort");
        assert_eq!(
            committed_paths(&dir),
            ["chrom=chr1/part-2.parquet", "chrom=chr2/part-2.parquet"]
        );
        assert_eq!(
            files_in(&dir, "chr1"),
            ["part-0.parquet", "part-1.parquet", "part-2.parquet"]
        );
        assert_eq!(files_in(&dir, "chr2"), ["part-2.parquet"]);
    }

    /// Without a commit the previous dataset is still the live one, so the
    /// failure is the run's, and none of its parts may be deleted.
    #[test]
    fn a_failed_commit_fails_the_run_and_removes_nothing() {
        let storage = FaultyStorage::failing(StorageOp::WriteFile, "metadata.json");
        let (dir, result) = PendingOverwrite::over(&["chr1"]).commit(&storage);

        let err = result.expect_err("a commit failure must propagate");
        assert!(err.contains("injected"), "unexpected error: {err}");
        assert!(!dir.path().join("metadata.json").exists());
        assert_eq!(
            files_in(&dir, "chr1"),
            ["part-0.parquet", "part-1.parquet", "part-2.parquet"]
        );
    }

    #[test]
    fn the_next_overwrite_removes_a_part_an_earlier_cleanup_left_behind() {
        let storage = FaultyStorage::failing(StorageOp::RemoveFile, "chrom=chr1/part-0.parquet");
        let (dir, result) = PendingOverwrite::over(&["chr1"]).commit(&storage);
        result.unwrap();
        assert_eq!(files_in(&dir, "chr1"), ["part-0.parquet", "part-2.parquet"]);

        let base = dir.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();
        let plan = plan_chromosome_writes(
            base,
            "chr1",
            WriteMode::Overwrite,
            None,
            &[(100, 200)],
            None,
            &storage,
        )
        .unwrap();
        assert_eq!(plan.start_file_index, 3);
        let replaced = ReplacedChromosomes::default();
        replaced.record(&plan, "chr1");
        fs::write(dir.path().join("chrom=chr1/part-3.parquet"), b"newer").unwrap();
        commit_replacing(
            base,
            contribution_of(vec![new_part("chr1", "part-3.parquet")]),
            WriteMode::Overwrite,
            replaced,
            &storage,
        )
        .unwrap();

        assert_eq!(files_in(&dir, "chr1"), ["part-3.parquet"]);
    }

    #[test]
    fn append_skip_existing_skips_overlapping_ranges() {
        let temp_dir = tempfile::tempdir().unwrap();
        let metadata = metadata_with_mapping("chr1", 100, 200);

        let plan = plan_chromosome_writes(
            temp_dir.path().to_str().unwrap(),
            "chr1",
            WriteMode::AppendSkipExisting,
            Some(&metadata),
            &[(150, 250), (300, 350)],
            None,
            &LocalStorageBackend::new(),
        )
        .unwrap();

        assert_eq!(
            plan.chunk_actions,
            vec![ChunkWriteAction::SkipExisting, ChunkWriteAction::Write]
        );
    }

    /// An `append-skip-existing` chromosome directory with `parts` and,
    /// when `claim_owner` is given, a claim marker naming it.
    fn append_dir(parts: &[&str], claim_owner: Option<&str>) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let chrom_dir = dir.path().join("chrom=chr1");
        fs::create_dir_all(&chrom_dir).unwrap();
        for part in parts {
            fs::write(chrom_dir.join(part), b"x").unwrap();
        }
        if let Some(owner) = claim_owner {
            fs::write(
                chrom_dir.join(".claim"),
                format!(r#"{{"chrom":"chr1","owner":"{owner}","claimed_at_utc":"t"}}"#),
            )
            .unwrap();
        }
        dir
    }

    fn plan_append(
        dir: &tempfile::TempDir,
        metadata: Option<&ParquetDatasetMetadata>,
        owner: Option<&ClaimOwner>,
    ) -> Result<ChromWritePlan, String> {
        plan_chromosome_writes(
            dir.path().to_str().unwrap(),
            "chr1",
            WriteMode::AppendSkipExisting,
            metadata,
            &[(100, 200), (300, 400)],
            owner,
            &LocalStorageBackend::new(),
        )
        .map_err(|e| e.to_string())
    }

    /// Parts the catalog does not map were never committed, so they are not
    /// "already present". Under the run's own claim they are an interrupted
    /// attempt: the chromosome is rewritten from index 0 and the parts are
    /// listed for clearing. A catalog that maps nothing of the chromosome
    /// (absent, or mapping another one) makes no difference.
    #[test]
    fn uncommitted_parts_under_the_runs_own_claim_are_resumed() {
        let dir = append_dir(&["part-0.parquet", "part-3.parquet"], Some("run:mine"));
        let owner = ClaimOwner::new("run:mine");
        let other_chrom = metadata_with_mapping("chr2", 100, 200);

        for metadata in [None, Some(&other_chrom)] {
            let plan = plan_append(&dir, metadata, Some(&owner)).unwrap();
            assert_eq!(
                plan.chunk_actions,
                vec![ChunkWriteAction::Write, ChunkWriteAction::Write]
            );
            assert_eq!(plan.start_file_index, 0);
            assert_eq!(plan.uncommitted_parts, ["part-0.parquet", "part-3.parquet"]);
            assert!(!plan.replaces_existing);
        }
        assert!(dir.path().join("chrom=chr1/part-0.parquet").exists());
    }

    /// Clearing removes the parts and leaves the claim the run goes on to
    /// hold, so another appender stays refused after the run commits.
    #[test]
    fn clearing_uncommitted_parts_keeps_the_claim() {
        let dir = append_dir(&["part-0.parquet", "part-3.parquet"], Some("run:mine"));
        let plan = plan_append(&dir, None, Some(&ClaimOwner::new("run:mine"))).unwrap();

        plan.clear_uncommitted_parts(
            dir.path().to_str().unwrap(),
            "chr1",
            &LocalStorageBackend::new(),
        )
        .unwrap();

        let left: Vec<_> = fs::read_dir(dir.path().join("chrom=chr1"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(left, [".claim"]);
    }

    /// The old rule skipped these parts to protect a concurrent writer. That
    /// writer holds a claim, and the claim is what refuses the second one.
    #[test]
    fn parts_under_another_owners_claim_are_refused_naming_the_owner() {
        let dir = append_dir(&["part-0.parquet"], Some("run:writer-a"));

        let err = plan_append(&dir, None, Some(&ClaimOwner::new("run:writer-b")))
            .expect_err("a concurrent writer's chromosome must be refused");

        assert!(
            err.contains("chromosome chr1") && err.contains("held by run:writer-a"),
            "{err}"
        );
        assert!(err.contains("EMPIROAR_RUN_ID"), "{err}");
    }

    /// Another owner's claim is refused with or without parts, and over a
    /// catalog that maps the chromosome, as `claim_chromosome` would refuse it.
    #[test]
    fn a_foreign_claim_is_refused_whatever_else_the_chromosome_holds() {
        let owner = ClaimOwner::new("run:writer-b");
        let mapped = metadata_with_mapping("chr1", 100, 200);

        let empty = append_dir(&[], Some("run:writer-a"));
        assert!(plan_append(&empty, None, Some(&owner)).is_err());
        let committed = append_dir(&["part-0.parquet"], Some("run:writer-a"));
        assert!(plan_append(&committed, Some(&mapped), Some(&owner)).is_err());
    }

    #[test]
    fn a_claim_marker_that_names_no_owner_is_refused_as_unidentified() {
        let dir = append_dir(&["part-0.parquet"], None);
        fs::write(dir.path().join("chrom=chr1/.claim"), b"legacy prose").unwrap();

        let err = plan_append(&dir, None, Some(&ClaimOwner::new("run:mine"))).unwrap_err();

        assert!(err.contains("an unidentified owner"), "{err}");
    }

    /// No claim, so nothing says the parts are complete, in flight or
    /// abandoned. The chromosome is refused, naming the chromosome and parts,
    /// rather than skipped into a catalog that omits it. A caller that does
    /// not claim gets the same answer.
    #[test]
    fn unclaimed_uncommitted_parts_are_refused_not_skipped() {
        let dir = append_dir(&["part-0.parquet", "part-1.parquet"], None);

        for owner in [Some(ClaimOwner::new("run:mine")), None] {
            let err = plan_append(&dir, None, owner.as_ref())
                .expect_err("unattributable parts must be refused");
            assert!(
                err.contains("chromosome chr1")
                    && err.contains("part-0.parquet, part-1.parquet")
                    && err.contains("no .claim marker"),
                "{err}"
            );
        }
    }

    /// Once the catalog maps the chromosome the committed parts decide the
    /// skip, and parts beside them are left alone (an overlapping chunk is
    /// skipped, a new one is written after them).
    #[test]
    fn a_catalog_mapped_chromosome_is_skipped_from_the_catalog() {
        let dir = append_dir(&["part-0.parquet", "part-1.parquet"], Some("run:mine"));
        let metadata = metadata_with_mapping("chr1", 100, 200);

        let plan = plan_append(&dir, Some(&metadata), Some(&ClaimOwner::new("run:mine"))).unwrap();

        assert_eq!(
            plan.chunk_actions,
            vec![ChunkWriteAction::SkipExisting, ChunkWriteAction::Write]
        );
        assert_eq!(plan.start_file_index, 2);
        assert!(plan.uncommitted_parts.is_empty());
    }

    /// The single-writer fresh-append base case: `AppendSkipExisting` with no
    /// metadata and no parquet files on disk must write every chunk. This is the
    /// common first-append path — a regression flipping it to `SkipExisting`
    /// would silently drop all data with no other planner test catching it (the
    /// metadata-present and files-present sub-cases are covered separately).
    #[test]
    fn append_skip_existing_writes_all_when_metadata_absent_and_no_files() {
        let temp_dir = tempfile::tempdir().unwrap();

        let plan = plan_chromosome_writes(
            temp_dir.path().to_str().unwrap(),
            "chr1",
            WriteMode::AppendSkipExisting,
            None,
            &[(100, 200), (300, 400)],
            None,
            &LocalStorageBackend::new(),
        )
        .unwrap();

        assert_eq!(
            plan.chunk_actions,
            vec![ChunkWriteAction::Write, ChunkWriteAction::Write],
            "fresh append with no metadata and no files must write every chunk"
        );
        assert_eq!(plan.start_file_index, 0);
        assert!(!plan.replaces_existing);
    }

    /// `has_overlap` is a per-chunk membership test against the existing
    /// mappings, so the decision must not depend on the order chunks are
    /// presented in. A non-overlapping chunk placed *before* an overlapping one
    /// (min_pos lower than the earlier chunk) must still resolve independently.
    #[test]
    fn append_skip_existing_overlap_decision_is_order_independent() {
        let temp_dir = tempfile::tempdir().unwrap();
        let metadata = metadata_with_mapping("chr1", 500, 600);

        // Chunks intentionally non-monotonic: the second chunk has a lower
        // min_pos than the first, and only the third overlaps the existing
        // [500, 600] mapping.
        let plan = plan_chromosome_writes(
            temp_dir.path().to_str().unwrap(),
            "chr1",
            WriteMode::AppendSkipExisting,
            Some(&metadata),
            &[(700, 800), (100, 200), (550, 650)],
            None,
            &LocalStorageBackend::new(),
        )
        .unwrap();

        assert_eq!(
            plan.chunk_actions,
            vec![
                ChunkWriteAction::Write,
                ChunkWriteAction::Write,
                ChunkWriteAction::SkipExisting,
            ],
            "overlap must be decided per chunk regardless of chunk ordering"
        );
    }
}
