//! Durable before-images for paths this run publishes.
//!
//! Capture copies the previous object into the journal directory so rollback
//! restores what the run found, not an intermediate re-compaction. Commit
//! drops one path's rollback data once its partition is published; discard
//! drops the rest at the run's publication commit point.
//!
//! On-disk contract, under `<staging>/_publication_journal/`. No production
//! code reads it: rollback works from the in-memory entries. The subprocess
//! tests in `tests/end_to_end_tests/benchmarks/phenotype_slices`
//! (`resume.py`) read `entry-<N>/path` to tell an uncommitted leaf from a
//! committed one, so a layout change must update them.
//!
//! - `entry-<N>/` is an uncommitted publication. `path` holds the final
//!   path, and either `before.bin` (the object the run found) or `absent`
//!   (there was none).
//! - `committed-<N>/` is a committed publication: the object at its `path`
//!   stays as published. Commit renames `entry-<N>` to `committed-<N>`
//!   before anything else and then deletes it, so a directory left behind by
//!   a failed delete or a kill never reads as uncommitted.
//! - `<N>` comes from a per-run counter and is never reused within a run.
//! - The whole directory is deleted when the run commits at finalize. After
//!   a cancel or abort it stays with the `committed-<N>` directories already
//!   deleted and every `entry-<N>` already restored. A restored entry keeps
//!   its `before.bin` copy. After a kill nothing deletes it.
//!
//! An `entry-<N>` a kill leaves behind:
//!
//! - With `absent`, in a repository with partition commits, an object at
//!   `path` may stay (roll forward) or be removed. Capture runs only after
//!   the leaf is encoded from every staged batch of its partition, and such
//!   a repository compacts a partition only once it is sealed (every
//!   accepted write landed, later stores refused) or at finalize after the
//!   writers joined. Given an atomic `copy_file_from_local` (the local
//!   backend renames a synced temp file), the object is missing or holds all
//!   of the partition's rows. Without partition commits, a partition
//!   compacted on completion can still take later writes, so its leaf may
//!   hold only some rows.
//! - With `before.bin`, the object at `path` merged an earlier leaf, and
//!   only restoring `before.bin` recovers what the run found. Nothing
//!   implements that restore.

use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use empiroar_storage::StorageBackend;
use log::warn;

#[derive(Clone)]
enum BeforeImage {
    Absent,
    Persisted(PathBuf),
}

#[derive(Clone)]
struct Entry {
    number: u64,
    before: BeforeImage,
}

#[derive(Default)]
struct Entries {
    by_path: HashMap<String, Entry>,
    /// Names entry directories. Not `by_path.len()`: `commit` shrinks the
    /// map, and a reused name overwrites a live entry's before-image.
    next: u64,
}

pub(super) struct PublicationJournal {
    pub(super) root: PathBuf,
    entries: Mutex<Entries>,
}

impl PublicationJournal {
    pub(super) fn new(staging_root: &Path) -> Self {
        Self {
            root: staging_root.join("_publication_journal"),
            entries: Mutex::new(Entries::default()),
        }
    }

    fn entry_dir(&self, number: u64) -> PathBuf {
        self.root.join(format!("entry-{number:08}"))
    }

    fn committed_dir(&self, number: u64) -> PathBuf {
        self.root.join(format!("committed-{number:08}"))
    }

    /// Record the object that existed before this run publishes `final_path`.
    ///
    /// `previous` is a local file, not a buffer. The before-image is a path
    /// copy into the journal, so a re-compaction of a multi-gigabyte object
    /// does not hold that object in RAM just to be able to roll it back.
    /// The first capture of a path wins; a later rerun of the same key is a
    /// no-op so rollback restores what the run found, not an intermediate.
    pub(super) fn capture(
        &self,
        final_path: &str,
        previous: Option<&Path>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let mut entries = self.entries.lock().unwrap();
        if entries.by_path.contains_key(final_path) {
            return Ok(());
        }
        let number = entries.next;
        entries.next += 1;
        let entry_dir = self.entry_dir(number);
        fs::create_dir_all(&entry_dir)?;
        fs::write(entry_dir.join("path"), final_path.as_bytes())?;
        let before = match previous {
            Some(source) => {
                let before_path = entry_dir.join("before.bin");
                fs::copy(source, &before_path)?;
                BeforeImage::Persisted(before_path)
            }
            None => {
                fs::write(entry_dir.join("absent"), [])?;
                BeforeImage::Absent
            }
        };
        entries
            .by_path
            .insert(final_path.to_string(), Entry { number, before });
        Ok(())
    }

    /// Restore every path that has not been committed.
    pub(super) fn rollback_all(
        &self,
        storage: &Arc<dyn StorageBackend>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let entries = self.entries.lock().unwrap().by_path.clone();
        let mut failures = Vec::new();
        for (path, entry) in entries {
            let result = match entry.before {
                BeforeImage::Absent => storage.remove_file(&path),
                BeforeImage::Persisted(before_path) => {
                    storage.copy_file_from_local(&before_path, &path)
                }
            };
            if let Err(error) = result {
                failures.push(format!("{}: {}", path, error));
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(format!("run publication rollback failed: {}", failures.join("; ")).into())
        }
    }

    /// Commit one published path, so a later rollback leaves it as
    /// published. Returns whether this call committed an entry: `false`
    /// when the path has none, because it is already committed or this run
    /// never published it.
    ///
    /// The rename to `committed-<N>` is the commit, on disk first and then
    /// in memory; a failed rename is returned and leaves the entry
    /// uncommitted. Deleting the renamed directory afterwards only reclaims
    /// disk, so its failure is a warning.
    pub(super) fn commit(&self, final_path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        let mut entries = self.entries.lock().unwrap();
        let Some(number) = entries.by_path.get(final_path).map(|entry| entry.number) else {
            return Ok(false);
        };
        let committed = self.committed_dir(number);
        fs::rename(self.entry_dir(number), &committed)?;
        entries.by_path.remove(final_path);
        drop(entries);
        if let Err(error) = fs::remove_dir_all(&committed) {
            warn!(
                "Committed {final_path}, but could not remove {}: {error}",
                committed.display()
            );
        }
        Ok(true)
    }

    /// Commit all publications by discarding their rollback data.
    ///
    /// Callers perform their final cancellation check immediately before this
    /// method. Once discard starts, publication is committed: a later interrupt
    /// cannot retroactively turn the successful result into cancellation.
    pub(super) fn discard(&self) -> Result<(), Box<dyn Error + Send + Sync>> {
        if self.root.exists() {
            fs::remove_dir_all(&self.root)?;
        }
        self.entries.lock().unwrap().by_path.clear();
        Ok(())
    }
}
