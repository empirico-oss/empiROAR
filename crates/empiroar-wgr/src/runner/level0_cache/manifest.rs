//! `manifest.json`: the record that makes a phenotype's Level 0 cache entry
//! complete. It names the build, the universe, the inputs, and every block
//! file of one write, and it is written last, through a temporary file and a
//! rename, so a reader sees either a whole manifest or none.

use super::fingerprint::Level0Inputs;
use super::{Level0CacheDir, Level0CacheMiss};
use crate::entities::WgrError;
use serde::{Deserialize, Serialize};
use std::io::{ErrorKind, Write as _};
use std::path::{Path, PathBuf};

const MANIFEST_FILE: &str = "manifest.json";

/// Bumped when the manifest or block layout changes.
const MANIFEST_VERSION: u32 = 1;

/// What wrote a manifest. Read on its own before the rest, so a manifest
/// from another layout or build is a clean miss even when the rest of it
/// would not parse.
///
/// The build is part of the key so that no entry is reused across a code or
/// library change: the full git commit the binary was built from, the
/// target architecture, and the BLAS backend. Uncommitted edits under one
/// commit are not seen. Nor are CPU dispatch paths inside one BLAS build, so
/// a cache shared across mixed CPUs reproduces the floating-point results of
/// whichever node wrote each entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::runner) struct ManifestHeader {
    version: u32,
    commit: String,
    arch: String,
    blas: String,
}

impl ManifestHeader {
    /// This binary's header, or `None` when it was built without a known
    /// commit, in which case no entry can be trusted to match it.
    pub(super) fn current() -> Option<Self> {
        Self::for_commit(empiroar_runtime::run_metadata::get_git_commit_hash_full())
    }

    /// `None` unless `commit` is a full 40-character hex SHA: a branch name,
    /// tag, or short SHA does not name one build.
    pub(super) fn for_commit(commit: &str) -> Option<Self> {
        let full_sha = commit.len() == 40 && commit.bytes().all(|b| b.is_ascii_hexdigit());
        full_sha.then(|| Self {
            version: MANIFEST_VERSION,
            commit: commit.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            blas: empiroar_runtime::run_metadata::blas_backend().to_string(),
        })
    }
}

impl std::fmt::Display for ManifestHeader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "layout {}, commit {}, {} with {}",
            self.version, self.commit, self.arch, self.blas
        )
    }
}

/// `level0_{chromosome}_block{index}.{write_id}.features.parquet`.
pub(super) fn block_file_name(chromosome: &str, block_index: usize, write_id: &str) -> String {
    format!("{BLOCK_PREFIX}{chromosome}_block{block_index}.{write_id}{BLOCK_SUFFIX}")
}

const BLOCK_PREFIX: &str = "level0_";
const BLOCK_SUFFIX: &str = ".features.parquet";

/// The write id in a name [`block_file_name`] made, or `None` if `name` is
/// not one: a path, another layout, or an id that is not hex.
fn write_id_of(name: &str) -> Option<&str> {
    if name.contains(['/', '\\']) || !name.starts_with(BLOCK_PREFIX) {
        return None;
    }
    let (_, write_id) = name.strip_suffix(BLOCK_SUFFIX)?.rsplit_once('.')?;
    (!write_id.is_empty() && write_id.bytes().all(|b| b.is_ascii_hexdigit())).then_some(write_id)
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct Level0Manifest {
    #[serde(flatten)]
    header: ManifestHeader,
    universe: String,
    inputs: Level0Inputs,
    /// Block file names in the phenotype's directory. Each carries the id of
    /// the write that made it, so a manifest never names another write's
    /// blocks.
    blocks: Vec<String>,
}

impl Level0Manifest {
    pub(super) fn new(cache: &Level0CacheDir, inputs: &Level0Inputs, blocks: Vec<String>) -> Self {
        Self {
            header: cache.header.clone(),
            universe: cache.universe.clone(),
            inputs: inputs.clone(),
            blocks,
        }
    }

    pub(super) fn path(phenotype_dir: &Path) -> PathBuf {
        phenotype_dir.join(MANIFEST_FILE)
    }

    /// The block files the entry in `phenotype_dir` offers a run on `cache`
    /// with `inputs`, or why it offers none. Only the manifest is read;
    /// whether the files exist is the caller's. A manifest that exists but
    /// cannot be read, whose header matches but whose body does not parse, or
    /// whose blocks are not bare names of one write, is an error.
    pub(super) fn accepted_blocks(
        phenotype_dir: &Path,
        cache: &Level0CacheDir,
        inputs: &Level0Inputs,
    ) -> Result<Result<Vec<String>, Level0CacheMiss>, WgrError> {
        let path = Self::path(phenotype_dir);
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == ErrorKind::NotFound => {
                return Ok(Err(Level0CacheMiss::NoManifest))
            }
            Err(e) => {
                return Err(WgrError::IoError(format!(
                    "Failed to read Level 0 manifest {}: {e}",
                    path.display()
                )))
            }
        };
        let invalid = |e: serde_json::Error| {
            WgrError::InvalidInput(format!(
                "Level 0 manifest {} is not valid: {e}",
                path.display()
            ))
        };
        let header: ManifestHeader = serde_json::from_slice(&bytes).map_err(invalid)?;
        if header != cache.header {
            return Ok(Err(Level0CacheMiss::Version {
                cached: Box::new(header),
                current: Box::new(cache.header.clone()),
            }));
        }
        let manifest: Self = serde_json::from_slice(&bytes).map_err(invalid)?;
        let mut write_ids = manifest.blocks.iter().map(|name| write_id_of(name));
        let first = write_ids.next().flatten();
        if write_ids.any(|id| id.is_none() || id != first)
            || (first.is_none() && !manifest.blocks.is_empty())
        {
            return Err(WgrError::InvalidInput(format!(
                "Level 0 manifest {} lists blocks that are not files of one write",
                path.display()
            )));
        }
        Ok(if manifest.universe != cache.universe {
            Err(Level0CacheMiss::Universe)
        } else if let Some(input) = inputs.first_difference(&manifest.inputs) {
            Err(Level0CacheMiss::InputChanged(input))
        } else if manifest.blocks.is_empty() {
            Err(Level0CacheMiss::NoBlocks)
        } else {
            Ok(manifest.blocks)
        })
    }

    /// Writes `manifest.json.{write_id}.tmp`, syncs it, and renames it over
    /// `manifest.json`. The temporary file is removed on failure.
    pub(super) fn write(&self, phenotype_dir: &Path, write_id: &str) -> Result<(), WgrError> {
        let path = Self::path(phenotype_dir);
        let staged = phenotype_dir.join(format!("{MANIFEST_FILE}.{write_id}.tmp"));
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|e| WgrError::ComputationError(format!("Failed to encode manifest: {e}")))?;
        let result = std::fs::create_dir_all(phenotype_dir)
            .and_then(|()| {
                let mut file = std::fs::File::create(&staged)?;
                file.write_all(&bytes)?;
                file.sync_all()
            })
            .and_then(|()| std::fs::rename(&staged, &path));
        result.map_err(|e| {
            let _ = std::fs::remove_file(&staged);
            WgrError::IoError(format!(
                "Failed to write Level 0 manifest {}: {e}",
                path.display()
            ))
        })
    }
}
