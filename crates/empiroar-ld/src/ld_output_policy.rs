//! Write-mode decision for `ld` output, before any genotype is read.
//!
//! Single-file output replaces an existing parquet at the output path under
//! `overwrite` and refuses it otherwise; the `ld` entry has already refused
//! `append-skip-existing` for it. Sharded output applies the mode to each
//! `chrom=` directory. `append-skip-existing` claims the chromosomes that will
//! be written and leaves an occupied `chrom=` directory unclaimed; other modes
//! do not claim.

use std::io;
use std::path::Path;

use empiroar_genotype_io::parquet_utils::{
    claim_chromosome, parse_parquet_dataset_metadata, ClaimOwner,
};
use empiroar_storage::partition_encoding::build_partition_segment;
use empiroar_storage::{
    normalize_root, normalized_roots_overlap, StorageBackend, WriteMode, WriteModeError,
};

/// Chromosomes this run will write.
///
/// A non-empty `requested` list is that set. An empty list is `dataset`,
/// which the repository already deduplicated from `file_mappings`.
#[cfg(test)]
fn chromosomes_for_ld(requested: &[String], dataset: &[String]) -> Vec<String> {
    if !requested.is_empty() {
        return requested.to_vec();
    }
    dataset.to_vec()
}

/// Refuse an LD output that this run would delete out from under the read.
///
/// LD does not clear the output root. The destructive writes are:
///
/// - Sharded: `remove_dir_all` of each occupied `{output}/chrom=<C>/`. That
///   reaches a genotype part when the output is the dataset root, contains
///   it, or is one of those chromosome directories. A new file inside the
///   dataset (`dataset/ld.parquet`) is not a directory delete and is allowed.
/// - Single-file: `remove_file` of the output path alone. That reaches a
///   genotype part only when the output is that part, or a directory that
///   contains one.
///
/// `file_mappings` in `metadata.json` names the parts. A resolve failure is
/// returned as-is: an unreadable alias is not treated as a distinct path.
pub fn refuse_ld_output_overlap(
    genetic_data: &str,
    output: &str,
    partitioned: bool,
) -> io::Result<()> {
    let genetic = normalize_root(genetic_data).map_err(overlap_io)?;
    let output_norm = normalize_root(output).map_err(overlap_io)?;
    let mappings = genotype_part_paths(genetic_data)?;
    let deletes_input = if partitioned {
        sharded_output_deletes_input(&genetic, &output_norm, &mappings)
    } else {
        single_file_output_deletes_part(&genetic, &output_norm, &mappings)
    };
    if deletes_input {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("refusing to write output onto the input tree at {genetic_data}"),
        ));
    }
    Ok(())
}

fn overlap_io(err: empiroar_storage::RootOverlapError) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, err)
}

fn genotype_part_paths(genetic_data: &str) -> io::Result<Vec<String>> {
    let storage = empiroar_storage::create_storage_backend(genetic_data).map_err(|err| {
        io::Error::other(format!(
            "storage backend for genotype metadata '{genetic_data}': {err}"
        ))
    })?;
    let metadata_path = storage.join_path(genetic_data, "metadata.json");
    let bytes = storage.read_file(&metadata_path).map_err(|err| {
        io::Error::other(format!("read genotype metadata '{metadata_path}': {err}"))
    })?;
    let metadata = parse_parquet_dataset_metadata(bytes, genetic_data, storage.as_ref())?;
    Ok(metadata
        .file_mappings
        .iter()
        .map(|mapping| resolved_part(storage.as_ref(), genetic_data, &mapping.file_path))
        .collect())
}

fn resolved_part(storage: &dyn StorageBackend, genetic_data: &str, file_path: &str) -> String {
    let joined = if empiroar_storage::is_remote(file_path) || Path::new(file_path).is_absolute() {
        file_path.to_string()
    } else {
        storage.join_path(genetic_data, file_path)
    };
    normalize_root(&joined).unwrap_or(joined)
}

/// Sharded overwrite deletes `{output}/chrom=<C>/`. That reaches a genotype
/// part when the output is the dataset root, contains it, or is one of those
/// chromosome directories. A new file directly inside the dataset is not.
fn sharded_output_deletes_input(genetic: &str, output: &str, parts: &[String]) -> bool {
    if normalized_roots_overlap(genetic, output) && !is_file_directly_inside(genetic, output) {
        return true;
    }
    parts.iter().any(|part| {
        let chrom_dir = parent_of(part);
        output == chrom_dir || path_contains(output, &chrom_dir) || path_contains(output, part)
    })
}

/// Single-file overwrite deletes the file at `output` and nothing else.
fn single_file_output_deletes_part(genetic: &str, output: &str, parts: &[String]) -> bool {
    let metadata = join_under(genetic, "metadata.json");
    if output == metadata || path_contains(output, &metadata) {
        return true;
    }
    parts
        .iter()
        .any(|part| output == part || path_contains(output, part))
}

/// `dataset/ld.parquet` sits inside the dataset and is not a directory the
/// sharded writer would `remove_dir_all`.
fn is_file_directly_inside(parent: &str, child: &str) -> bool {
    let Some(rest) = strip_child(parent, child) else {
        return false;
    };
    !rest.contains('/') && !rest.contains('\\')
}

fn path_contains(parent: &str, child: &str) -> bool {
    strip_child(parent, child).is_some()
}

fn strip_child<'a>(parent: &str, child: &'a str) -> Option<&'a str> {
    let rest = child.strip_prefix(parent)?;
    let rest = rest.strip_prefix(['/', '\\'])?;
    if rest.is_empty() {
        None
    } else {
        Some(rest)
    }
}

fn join_under(root: &str, relative: &str) -> String {
    let joined = if empiroar_storage::is_remote(root) {
        format!("{}/{}", root.trim_end_matches('/'), relative)
    } else {
        Path::new(root)
            .join(relative)
            .to_string_lossy()
            .into_owned()
    };
    normalize_root(&joined).unwrap_or(joined)
}

fn parent_of(path: &str) -> String {
    if empiroar_storage::is_remote(path) {
        return empiroar_storage::parent_dir(path);
    }
    Path::new(path)
        .parent()
        .map(|parent| parent.to_string_lossy().into_owned())
        .filter(|parent| !parent.is_empty())
        .unwrap_or_else(|| path.to_string())
}

/// Prepare a single-file `--output`.
///
/// `overwrite` removes an existing parquet file at the output path, and any
/// other mode refuses it. A single file has no unit to skip, so the `ld`
/// entry refuses `append-skip-existing` before this runs. The parent directory
/// is created on proceed.
pub fn prepare_single_file(
    storage: &dyn StorageBackend,
    output_uri: &str,
    mode: WriteMode,
) -> io::Result<()> {
    let exists = storage
        .file_exists(output_uri)
        .map_err(|err| io::Error::other(format!("stat {output_uri}: {err}")))?;
    if exists && mode == WriteMode::Overwrite {
        storage
            .remove_file(output_uri)
            .map_err(|err| io::Error::other(format!("overwrite {output_uri}: {err}")))?;
    } else if exists {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            WriteModeError::PartitionExists {
                dir: output_uri.to_string(),
            }
            .to_string(),
        ));
    }
    let parent = empiroar_storage::parent_dir(output_uri);
    storage
        .create_dir_all(&parent)
        .map_err(|err| io::Error::other(format!("create {parent}: {err}")))?;
    Ok(())
}

/// Whether `chrom=<chromosome>/` already holds a parquet part.
///
/// A missing directory is unoccupied. This is a read: it does not create the
/// directory or apply overwrite.
pub fn shard_occupied(
    storage: &dyn StorageBackend,
    root: &str,
    chromosome: &str,
) -> io::Result<bool> {
    let segment = build_partition_segment("chrom", chromosome)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err.to_string()))?;
    let dir = storage.join_path(root, &segment);
    storage
        .has_parquet_files(&dir)
        .map_err(|err| io::Error::other(format!("stat {dir}: {err}")))
}

/// Stake chromosome claims under `root` when `mode` is `append-skip-existing`.
pub fn claim_ld_chromosomes(
    storage: &dyn StorageBackend,
    root: &str,
    chromosomes: &[String],
    mode: WriteMode,
    owner: &ClaimOwner,
) -> io::Result<()> {
    if mode != WriteMode::AppendSkipExisting {
        return Ok(());
    }
    for chrom in chromosomes {
        claim_chromosome(root, chrom, owner, storage)
            .map_err(|err| io::Error::other(format!("ld claim for chromosome {chrom}: {err}")))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_storage::LocalStorageBackend;

    #[test]
    fn empty_target_uses_the_dataset_chromosome_list() {
        let claimed = chromosomes_for_ld(&[], &["chr2".to_string(), "chr1".to_string()]);
        assert_eq!(claimed, vec!["chr2".to_string(), "chr1".to_string()]);
    }

    #[test]
    fn requested_targets_are_claimed_as_given() {
        let claimed = chromosomes_for_ld(&["chr21".to_string()], &["chr1".to_string()]);
        assert_eq!(claimed, vec!["chr21".to_string()]);
    }

    #[test]
    fn error_if_exists_refuses_an_existing_single_file() {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("pairs.parquet");
        std::fs::write(&output, b"old").unwrap();
        let storage = LocalStorageBackend::new();

        let err = prepare_single_file(&storage, output.to_str().unwrap(), WriteMode::ErrorIfExists)
            .expect_err("existing parquet must be refused");

        assert!(err.to_string().contains("pairs.parquet"), "{err}");
        assert_eq!(std::fs::read(&output).unwrap(), b"old");
    }

    #[test]
    fn overwrite_removes_an_existing_single_file_and_creates_a_missing_parent() {
        let temp = tempfile::tempdir().unwrap();
        let existing = temp.path().join("pairs.parquet");
        std::fs::write(&existing, b"old").unwrap();
        let nested = temp.path().join("fresh").join("pairs.parquet");
        let storage = LocalStorageBackend::new();

        prepare_single_file(&storage, existing.to_str().unwrap(), WriteMode::Overwrite).unwrap();
        prepare_single_file(&storage, nested.to_str().unwrap(), WriteMode::Overwrite).unwrap();

        assert!(!existing.exists(), "overwrite removes the old file");
        assert!(nested.parent().unwrap().is_dir(), "the parent is created");
    }

    #[test]
    fn skip_that_bypassed_admission_refuses_an_existing_single_file() {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("pairs.parquet");
        std::fs::write(&output, b"old").unwrap();
        let storage = LocalStorageBackend::new();

        let err = prepare_single_file(
            &storage,
            output.to_str().unwrap(),
            WriteMode::AppendSkipExisting,
        )
        .expect_err("a single file is never skipped or replaced under skip");

        assert!(err.to_string().contains("pairs.parquet"), "{err}");
        assert_eq!(std::fs::read(&output).unwrap(), b"old");
    }

    #[test]
    fn sharded_append_skip_existing_skips_a_chromosome_that_holds_parquet() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_str().unwrap();
        let chrom_dir = temp.path().join("chrom=chr1");
        std::fs::create_dir_all(&chrom_dir).unwrap();
        std::fs::write(chrom_dir.join("part-0000.parquet"), b"kept").unwrap();
        let storage = LocalStorageBackend::new();

        assert!(shard_occupied(&storage, root, "chr1").unwrap());
        assert_eq!(
            std::fs::read(chrom_dir.join("part-0000.parquet")).unwrap(),
            b"kept"
        );
    }

    #[test]
    fn append_skip_existing_claims_and_a_second_owner_fails() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();
        let chromosomes = vec!["chr1".to_string()];

        claim_ld_chromosomes(
            &storage,
            root,
            &chromosomes,
            WriteMode::AppendSkipExisting,
            &ClaimOwner::new("run:a"),
        )
        .unwrap();

        let err = claim_ld_chromosomes(
            &storage,
            root,
            &chromosomes,
            WriteMode::AppendSkipExisting,
            &ClaimOwner::new("run:b"),
        )
        .expect_err("a foreign claim must fail");
        assert!(err.to_string().contains("chr1"), "{err}");
    }

    #[test]
    fn append_skip_existing_claims_only_the_planner_kept_chromosomes() {
        // `ld_plan_chromosomes` (parquet_ld) owns occupancy filtering and
        // hands `claim_ld_chromosomes` the post-filter keep set, exactly as
        // this test does: a finished chromosome is not in the list, so it
        // stays unclaimed and a later resume under a different owner can
        // skip it.
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_str().unwrap();
        let occupied = temp.path().join("chrom=chr1");
        std::fs::create_dir_all(&occupied).unwrap();
        std::fs::write(occupied.join("part-0000.parquet"), b"kept").unwrap();
        let storage = LocalStorageBackend::new();

        claim_ld_chromosomes(
            &storage,
            root,
            &["chr2".to_string()],
            WriteMode::AppendSkipExisting,
            &ClaimOwner::new("run:resume"),
        )
        .unwrap();

        assert!(
            !occupied.join(".claim").exists(),
            "a finished chromosome must stay unclaimed so another owner can resume"
        );
        assert!(temp.path().join("chrom=chr2").join(".claim").is_file());
    }

    #[test]
    fn default_mode_does_not_write_a_claim() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();

        claim_ld_chromosomes(
            &storage,
            root,
            &["chr1".to_string()],
            WriteMode::ErrorIfExists,
            &ClaimOwner::new("run:a"),
        )
        .unwrap();

        assert!(!temp.path().join("chrom=chr1").join(".claim").exists());
    }
}
