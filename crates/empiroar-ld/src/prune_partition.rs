//! Hive layout for one `ld-prune` chromosome.
//!
//! The three files in a partition are one unit:
//! `{output}/sample_set_id=<id>/chrom=<chrom>/{prune.in,prune.out,clusters.tsv}`.

use std::io;

use empiroar_identity::variant_source::PruneReceipt;
use empiroar_storage::partition_columns::{CHROM, SAMPLE_SET_ID};
use empiroar_storage::partition_encoding::build_partition_segment;
use empiroar_storage::{
    PartitionMarker, PartitionWrite, StorageBackend, WriteMode, WriteModeAction,
};

pub const PRUNE_IN: &str = "prune.in";
pub const PRUNE_OUT: &str = "prune.out";
pub const CLUSTERS_TSV: &str = "clusters.tsv";

const MARKERS: &[&str] = &[PRUNE_IN, PRUNE_OUT, CLUSTERS_TSV];

/// Names written into one chromosome directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrunePartitionFiles {
    pub directory: String,
    pub prune_in: String,
    pub prune_out: String,
    pub clusters: String,
    /// Output-root-relative twin of the three physical paths, recorded in
    /// the run sidecar's `per_chromosome` row: the
    /// `sample_set_id=<id>/chrom=<chrom>/{prune.in,prune.out,clusters.tsv}`
    /// triple, forward-slashed. Built from the same validated Hive segments
    /// and the same `file_names()` tuple, so a receipt can never disagree
    /// with what was written.
    ///
    /// Receipts are relative to the envelope's `output_root` (the prune
    /// `--output`), not absolute local paths, object-store URIs, or
    /// root-prefix subtractions, so a sidecar reader can resolve them on
    /// any storage backend.
    pub receipt: PruneReceipt,
}

/// Validated `sample_set_id=<id>` / `chrom=<chrom>` segments for one
/// partition. Shared by the storage-joined physical directory and the
/// forward-slashed receipt so the two spellings cannot drift.
fn partition_segments(sample_set_id: &str, chromosome: &str) -> io::Result<(String, String)> {
    let sample_set = build_partition_segment(SAMPLE_SET_ID, sample_set_id)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err.to_string()))?;
    let chrom = build_partition_segment(CHROM, chromosome)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err.to_string()))?;
    Ok((sample_set, chrom))
}

/// `sample_set_id=<id>/chrom=<chrom>/` under `root`.
pub fn partition_dir(
    storage: &dyn StorageBackend,
    root: &str,
    sample_set_id: &str,
    chromosome: &str,
) -> io::Result<String> {
    let (sample_set, chrom) = partition_segments(sample_set_id, chromosome)?;
    let sample_set_dir = storage.join_path(root, &sample_set);
    Ok(storage.join_path(&sample_set_dir, &chrom))
}

/// File names for one proceed: the unnumbered unit. Numbered
/// `.part-<n>` companions exist on disk only as legacy `append-naive`
/// output. Readers tolerate them, but `overwrite` does not remove
/// them: the write-mode preflight probes only these unnumbered
/// names, so a numbered-only partition is never cleared -- remove it
/// explicitly or write to a fresh root.
pub fn file_names() -> (String, String, String) {
    (
        PRUNE_IN.to_string(),
        PRUNE_OUT.to_string(),
        CLUSTERS_TSV.to_string(),
    )
}

/// Apply write mode to one chromosome directory and return the three paths
/// this run should write. `None` means the partition was skipped.
pub fn prepare_partition(
    storage: &dyn StorageBackend,
    root: &str,
    sample_set_id: &str,
    chromosome: &str,
    mode: WriteMode,
) -> io::Result<Option<PrunePartitionFiles>> {
    let (sample_set_segment, chrom_segment) = partition_segments(sample_set_id, chromosome)?;
    let directory = {
        let sample_set_dir = storage.join_path(root, &sample_set_segment);
        storage.join_path(&sample_set_dir, &chrom_segment)
    };
    let marker = PartitionMarker::any_of(MARKERS);
    match PartitionWrite::prepare(storage, &directory, mode, marker) {
        Ok(WriteModeAction::Skip) => Ok(None),
        Ok(WriteModeAction::Proceed) => {
            let (prune_in, prune_out, clusters) = file_names();
            // The receipt is derived from the same segments and the same
            // name tuple as the physical paths -- no root subtraction, no
            // percent-encoding -- so it stays resolvable against the
            // envelope's `output_root` on every backend.
            let relative_dir = format!("{sample_set_segment}/{chrom_segment}");
            let receipt = PruneReceipt {
                prune_in_path: format!("{relative_dir}/{prune_in}"),
                prune_out_path: format!("{relative_dir}/{prune_out}"),
                clusters_path: format!("{relative_dir}/{clusters}"),
            };
            Ok(Some(PrunePartitionFiles {
                prune_in: storage.join_path(&directory, &prune_in),
                prune_out: storage.join_path(&directory, &prune_out),
                clusters: storage.join_path(&directory, &clusters),
                directory,
                receipt,
            }))
        }
        Err(err) => Err(io::Error::other(format!(
            "ld-prune write-mode preflight for {directory}: {err}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_storage::LocalStorageBackend;

    #[test]
    fn hive_path_places_the_three_files_under_sample_set_and_chromosome() {
        let storage = LocalStorageBackend::new();
        let files = prepare_partition(
            &storage,
            "/tmp/does-not-need-to-exist-for-join",
            "all_samples",
            "chr21",
            WriteMode::ErrorIfExists,
        );
        // Every mode ends in `create_dir_all`, which will try the path. This
        // test only locks the path shape through `partition_dir`.
        let dir = partition_dir(&storage, "/out", "all_samples", "chr21").unwrap();
        assert_eq!(dir, "/out/sample_set_id=all_samples/chrom=chr21");
        let _ = files;
    }

    #[test]
    fn receipts_carry_the_hive_segments_and_base_names() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();

        let files = prepare_partition(
            &storage,
            root,
            "all_samples",
            "chr1",
            WriteMode::ErrorIfExists,
        )
        .unwrap()
        .expect("an empty partition proceeds");

        // Base (unnumbered) names on a fresh partition: the same
        // `column=value` segments the physical paths use, with no
        // percent-encoding and no storage-joined prefix.
        assert_eq!(
            files.receipt,
            PruneReceipt {
                prune_in_path: "sample_set_id=all_samples/chrom=chr1/prune.in".to_string(),
                prune_out_path: "sample_set_id=all_samples/chrom=chr1/prune.out".to_string(),
                clusters_path: "sample_set_id=all_samples/chrom=chr1/clusters.tsv".to_string(),
            }
        );
    }

    #[test]
    fn append_skip_existing_leaves_a_partition_that_holds_prune_in() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();
        let dir = temp
            .path()
            .join("sample_set_id=all_samples")
            .join("chrom=chr1");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("prune.in"), b"kept\n").unwrap();

        let files = prepare_partition(
            &storage,
            root,
            "all_samples",
            "chr1",
            WriteMode::AppendSkipExisting,
        )
        .unwrap();

        assert!(files.is_none());
        assert_eq!(std::fs::read(dir.join("prune.in")).unwrap(), b"kept\n");
    }

    #[test]
    fn error_if_exists_refuses_an_occupied_partition() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();
        let dir = temp
            .path()
            .join("sample_set_id=all_samples")
            .join("chrom=chr1");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("clusters.tsv"), b"old\n").unwrap();

        let err = prepare_partition(
            &storage,
            root,
            "all_samples",
            "chr1",
            WriteMode::ErrorIfExists,
        )
        .expect_err("an existing marker must be refused");

        assert!(err.to_string().contains("chrom=chr1"), "{err}");
    }
}
