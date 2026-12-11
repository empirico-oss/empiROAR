//! Decide what a variant-list argument names. The only place a value is
//! interpreted.

use std::error::Error;
use std::io;

use empiroar_storage::partition_columns::{CHROM, SAMPLE_SET_ID};
use empiroar_storage::partition_encoding::{parse_partition_segment, PartitionValue};
use empiroar_storage::StorageBackend;

use super::VariantSourceError;

/// Whether the flag also accepts inline ids (`chr1:1:A:T,chr1:2:G:C`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InlineIds {
    /// A value that names nothing on storage is parsed as inline ids.
    Accepted,
    /// A value that names nothing on storage is a missing-file error.
    Rejected,
}

/// What a variant-list argument names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VariantListSource {
    /// A one-id-per-line file, local or remote.
    File { path: String },
    /// An `ld-prune` output root: a directory (or prefix) holding
    /// `metadata/ld_prune_run__<run_id>.jsonl`.
    PruneRoot { root: String },
    /// One `sample_set_id=<id>` directory of an `ld-prune` root. `path` is the
    /// value as passed, `root` its parent, `sample_set_id` the decoded
    /// partition value.
    PrunePartition {
        path: String,
        root: String,
        sample_set_id: String,
    },
    /// Inline ids, only produced under [`InlineIds::Accepted`].
    Inline { ids: Vec<String> },
}

impl VariantListSource {
    /// Classify `value`.
    ///
    /// - A regular file is `File`.
    /// - A directory with `metadata/` is `PruneRoot`. So is one whose first
    ///   run is still writing: no `metadata/` yet, only `sample_set_id=<id>`
    ///   directories of `chrom=<c>` directories, at least one holding a
    ///   `.claim` marker. A trailing slash and a `gs://` / `s3://` prefix
    ///   behave like a local directory.
    /// - A `sample_set_id=<id>` directory whose parent is such a root is
    ///   `PrunePartition`.
    /// - A `chrom=<c>` directory under such a partition is
    ///   [`VariantSourceError::ChromosomeDirectory`], whose message points at
    ///   the partition and at the chromosome's `prune.in`.
    /// - Any other directory is [`VariantSourceError::Directory`].
    /// - Nothing on storage (including a value the filesystem rejects as a
    ///   name, such as an inline list longer than `NAME_MAX`) is `Inline`
    ///   under [`InlineIds::Accepted`] and
    ///   [`VariantSourceError::Missing`] under [`InlineIds::Rejected`].
    ///   Under `Accepted`, a value without a comma that looks like a path
    ///   (a `/` or `\`, or a list-file extension) is still `Missing`: a
    ///   mistyped `prune/` must not become a one-id list.
    /// - Any other probe failure is [`VariantSourceError::Storage`].
    pub fn classify(
        value: &str,
        storage: &dyn StorageBackend,
        inline: InlineIds,
        flag: &str,
    ) -> Result<Self, VariantSourceError> {
        let path = trim_trailing_slash(value);
        let probe_error = |source| VariantSourceError::storage(flag, value)(source);
        let present = match storage.file_exists(path) {
            Ok(true) => {
                return Ok(Self::File {
                    path: path.to_string(),
                })
            }
            Ok(false) => match storage.is_directory(path) {
                Ok(is_dir) => is_dir,
                Err(e) if names_nothing(e.as_ref()) => false,
                Err(e) => return Err(probe_error(e)),
            },
            Err(e) if names_nothing(e.as_ref()) => false,
            Err(e) => return Err(probe_error(e)),
        };
        if present {
            return classify_directory(value, path, storage, flag);
        }
        let path_shaped = !value.contains(',')
            && crate::variant_utils::looks_like_variant_list_path_candidate(value);
        if inline == InlineIds::Rejected || path_shaped {
            return Err(VariantSourceError::Missing {
                flag: flag.to_string(),
                path: value.to_string(),
                inline,
            });
        }
        let ids = crate::variant_utils::parse_inline_variant_id_csv(value);
        if ids.is_empty() {
            return Err(VariantSourceError::EmptyList {
                flag: flag.to_string(),
                path: value.to_string(),
            });
        }
        Ok(Self::Inline { ids })
    }

    /// The value as the user passed it, or `None` for inline ids, which are
    /// never recorded.
    pub fn display_path(&self) -> Option<&str> {
        match self {
            Self::File { path } => Some(path),
            Self::PruneRoot { root } => Some(root),
            Self::PrunePartition { path, .. } => Some(path),
            Self::Inline { .. } => None,
        }
    }
}

/// `value` is an existing directory (or object prefix); `path` is `value`
/// without its trailing slash.
fn classify_directory(
    value: &str,
    path: &str,
    storage: &dyn StorageBackend,
    flag: &str,
) -> Result<VariantListSource, VariantSourceError> {
    let probe_error = |source| VariantSourceError::storage(flag, value)(source);
    if is_prune_root(path, storage).map_err(probe_error)? {
        return Ok(VariantListSource::PruneRoot {
            root: value.to_string(),
        });
    }
    if let Some((parent, name)) = split_last_segment(path) {
        if let Some(sample_set_id) = partition_value(name, SAMPLE_SET_ID) {
            if is_prune_root(parent, storage).map_err(probe_error)? {
                return Ok(VariantListSource::PrunePartition {
                    path: value.to_string(),
                    root: parent.to_string(),
                    sample_set_id: sample_set_id.to_string(),
                });
            }
        }
        if partition_value(name, CHROM).is_some() {
            if let Some((root, partition_name)) = split_last_segment(parent) {
                if partition_value(partition_name, SAMPLE_SET_ID).is_some()
                    && is_prune_root(root, storage).map_err(probe_error)?
                {
                    return Err(VariantSourceError::ChromosomeDirectory {
                        flag: flag.to_string(),
                        path: value.to_string(),
                        partition: parent.to_string(),
                        prune_in: storage.join_path(path, "prune.in"),
                    });
                }
            }
        }
    }
    Err(VariantSourceError::Directory {
        flag: flag.to_string(),
        path: value.to_string(),
    })
}

fn is_prune_root(
    dir: &str,
    storage: &dyn StorageBackend,
) -> Result<bool, Box<dyn Error + Send + Sync>> {
    Ok(storage.is_directory(&storage.join_path(dir, "metadata"))?
        || holds_claims_only(dir, storage)?)
}

/// `dir` looks like an `ld-prune` root before its first envelope: a run
/// stakes `chrom=<c>/.claim` markers when it starts but writes `metadata/`
/// only when it ends.
///
/// Every child must be a `sample_set_id=<id>` directory and every child of
/// those a `chrom=<c>` directory, and some `chrom=<c>/.claim` must exist.
/// The whole tree is checked whatever the listing order, but the first
/// child that breaks the layout ends the check, so a plain directory costs
/// one listing. Once a claim is found no further marker is probed.
fn holds_claims_only(
    dir: &str,
    storage: &dyn StorageBackend,
) -> Result<bool, Box<dyn Error + Send + Sync>> {
    let sample_sets = storage.list_directory(dir)?;
    let sample_sets: Vec<&str> = sample_sets
        .iter()
        .map(|child| child.trim_end_matches('/'))
        .collect();
    if sample_sets.is_empty()
        || !sample_sets
            .iter()
            .all(|child| partition_value(child, SAMPLE_SET_ID).is_some())
    {
        return Ok(false);
    }
    let mut found_claim = false;
    for sample_set in sample_sets {
        let set_dir = storage.join_path(dir, sample_set);
        for chromosome in storage.list_directory(&set_dir)? {
            let chromosome = chromosome.trim_end_matches('/');
            if partition_value(chromosome, CHROM).is_none() {
                return Ok(false);
            }
            if !found_claim {
                let marker = storage.join_path(&storage.join_path(&set_dir, chromosome), ".claim");
                found_claim = storage.file_exists(&marker)?;
            }
        }
    }
    Ok(found_claim)
}

/// The decoded value of a `column=value` segment, when `segment` is one for
/// `column` with a concrete value.
pub(super) fn partition_value<'a>(segment: &'a str, column: &str) -> Option<&'a str> {
    match parse_partition_segment(segment) {
        Ok((col, PartitionValue::Value(value))) if col == column => Some(value),
        _ => None,
    }
}

pub(super) fn trim_trailing_slash(value: &str) -> &str {
    let trimmed = value.trim_end_matches('/');
    if trimmed.is_empty() {
        value
    } else {
        trimmed
    }
}

/// `(parent, last segment)`. A bare relative name's parent is `.`; a URL's
/// bucket (`gs://bucket`) has none.
fn split_last_segment(path: &str) -> Option<(&str, &str)> {
    match path.rsplit_once('/') {
        None => Some((".", path)),
        Some((parent, name)) => {
            (!parent.is_empty() && !parent.ends_with(['/', ':'])).then_some((parent, name))
        }
    }
}

/// A probe failure that means "this value is not a path": nothing there, or
/// a name the filesystem refuses (an inline id list longer than `NAME_MAX`).
/// Backends box their errors, so the `io::Error` may sit anywhere in the chain.
fn names_nothing(error: &(dyn Error + 'static)) -> bool {
    let mut current = Some(error);
    while let Some(e) = current {
        if let Some(io) = e.downcast_ref::<io::Error>() {
            return matches!(
                io.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::InvalidFilename
            );
        }
        current = e.source();
    }
    false
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use empiroar_storage::{InMemoryStorageBackend, LocalStorageBackend};

    use super::super::test_fixtures::{written, CountingBackend, PruneTree};
    use super::*;

    const FLAG: &str = "--variants";

    fn local_tree() -> (tempfile::TempDir, PruneTree) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("prune").to_string_lossy().into_owned();
        let tree = PruneTree::new(Arc::new(LocalStorageBackend::new()), &root);
        tree.prune_in("eur", "chr1", "chr1:1:A:T\n");
        tree.envelope(
            "A",
            "2026-01-01T00:00:00Z",
            "ok",
            &[],
            &[("eur", &[written("chr1")])],
        );
        (dir, tree)
    }

    fn classify(
        tree: &PruneTree,
        value: &str,
        inline: InlineIds,
    ) -> Result<VariantListSource, VariantSourceError> {
        VariantListSource::classify(value, tree.storage.as_ref(), inline, FLAG)
    }

    #[test]
    fn regular_file_is_a_file_source() {
        let (_dir, tree) = local_tree();
        let file = tree.path("kept.txt");
        tree.write("kept.txt", "rs1\n");
        assert_eq!(
            classify(&tree, &file, InlineIds::Accepted).unwrap(),
            VariantListSource::File { path: file }
        );
    }

    #[test]
    fn prune_root_with_and_without_trailing_slash() {
        let (_dir, tree) = local_tree();
        for value in [tree.root.clone(), format!("{}/", tree.root)] {
            assert_eq!(
                classify(&tree, &value, InlineIds::Rejected).unwrap(),
                VariantListSource::PruneRoot {
                    root: value.clone()
                }
            );
        }
    }

    #[test]
    fn sample_set_directory_under_a_root_is_a_partition() {
        let (_dir, tree) = local_tree();
        let partition = tree.path("sample_set_id=eur");
        for value in [partition.clone(), format!("{partition}/")] {
            assert_eq!(
                classify(&tree, &value, InlineIds::Rejected).unwrap(),
                VariantListSource::PrunePartition {
                    path: value.clone(),
                    root: tree.root.clone(),
                    sample_set_id: "eur".to_string(),
                }
            );
        }
    }

    #[test]
    fn chromosome_directory_points_at_its_partition_and_prune_in() {
        let (_dir, tree) = local_tree();
        let chrom_dir = tree.path("sample_set_id=eur/chrom=chr1");
        let err = classify(&tree, &format!("{chrom_dir}/"), InlineIds::Accepted).unwrap_err();
        let partition = tree.path("sample_set_id=eur");
        let prune_in = format!("{chrom_dir}/prune.in");
        match &err {
            VariantSourceError::ChromosomeDirectory {
                partition: p,
                prune_in: f,
                ..
            } => {
                assert_eq!(p, &partition);
                assert_eq!(f, &prune_in);
            }
            other => panic!("expected ChromosomeDirectory, got {other:?}"),
        }
        assert_eq!(
            err.to_string(),
            format!(
                "--variants '{chrom_dir}/' is one chromosome of an ld-prune partition. Pass \
                 '{partition}' for the whole partition, or '{prune_in}' for one chromosome"
            )
        );
    }

    #[test]
    fn directory_without_metadata_is_a_directory_error() {
        let (_dir, tree) = local_tree();
        tree.write("other/notes.txt", "x");
        let plain = tree.path("other");
        let err = classify(&tree, &plain, InlineIds::Accepted).unwrap_err();
        assert!(
            matches!(err, VariantSourceError::Directory { ref path, .. } if path == &plain),
            "{err:?}"
        );
        assert!(err.to_string().contains("no metadata/ directory"));
    }

    const CLAIM: &str =
        r#"{"chrom":"chr1","owner":"host:a/pid:1","claimed_at_utc":"2026-01-01T00:00:05Z"}"#;

    /// A first run's layout before it writes `metadata/`: claims only, one
    /// partition with a part file already written.
    fn claims_only_trees() -> (tempfile::TempDir, [PruneTree; 2]) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("prune").to_string_lossy().into_owned();
        let trees = [
            PruneTree::new(Arc::new(LocalStorageBackend::new()), &root),
            PruneTree::new(Arc::new(InMemoryStorageBackend::new()), "gs://bucket/prune"),
        ];
        for tree in &trees {
            tree.claim("eur", "chr1", CLAIM);
            tree.claim("eur", "chr2", CLAIM);
            tree.write("sample_set_id=eur/chrom=chr1/prune.in.tmp", "x\n");
            tree.claim("afr", "chr1", CLAIM);
        }
        (dir, trees)
    }

    #[test]
    fn claim_layout_without_metadata_is_a_prune_root_on_every_backend() {
        let (_dir, trees) = claims_only_trees();
        for tree in &trees {
            assert!(!tree.storage.is_directory(&tree.path("metadata")).unwrap());
            for value in [tree.root.clone(), format!("{}/", tree.root)] {
                assert_eq!(
                    classify(tree, &value, InlineIds::Rejected).unwrap(),
                    VariantListSource::PruneRoot { root: value }
                );
            }
            let partition = tree.path("sample_set_id=afr");
            assert_eq!(
                classify(tree, &partition, InlineIds::Rejected).unwrap(),
                VariantListSource::PrunePartition {
                    path: partition.clone(),
                    root: tree.root.clone(),
                    sample_set_id: "afr".to_string(),
                }
            );
            let err = classify(
                tree,
                &tree.path("sample_set_id=eur/chrom=chr2"),
                InlineIds::Accepted,
            )
            .unwrap_err();
            assert!(
                matches!(err, VariantSourceError::ChromosomeDirectory { .. }),
                "{err:?}"
            );
        }
    }

    #[test]
    fn claim_layout_needs_a_claim_and_nothing_else() {
        // The in-memory backend lists in sorted order, so each claim below is
        // found before the child that breaks the layout.
        let not_roots: [(&str, &[(&str, &str)]); 7] = [
            (
                "no claim",
                &[("sample_set_id=eur/chrom=chr1/prune.in", "a\n")],
            ),
            (
                "a stray file beside the sample sets",
                &[
                    ("sample_set_id=eur/chrom=chr1/.claim", CLAIM),
                    ("notes.txt", "x"),
                ],
            ),
            (
                "a stray file in a sample set",
                &[
                    ("sample_set_id=eur/README", "x"),
                    ("sample_set_id=eur/chrom=chr1/.claim", CLAIM),
                ],
            ),
            (
                "an empty partition value",
                &[("sample_set_id=/chrom=chr1/.claim", CLAIM)],
            ),
            (
                "a claim not under chrom=",
                &[("sample_set_id=eur/.claim", CLAIM)],
            ),
            (
                "a claim listed before a later stray child",
                &[
                    ("sample_set_id=afr/chrom=chr1/.claim", CLAIM),
                    ("sample_set_id=eur/chrom=chr1/.claim", CLAIM),
                    ("sample_set_id=eur/zz-notes.txt", "x"),
                ],
            ),
            (
                "a claim listed before a later invalid chromosome",
                &[
                    ("sample_set_id=afr/chrom=chr1/.claim", CLAIM),
                    ("sample_set_id=eur/chrom=/x", "x"),
                ],
            ),
        ];
        for (case, files) in not_roots {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path().join("prune").to_string_lossy().into_owned();
            let trees = [
                PruneTree::new(Arc::new(LocalStorageBackend::new()), &root),
                PruneTree::new(Arc::new(InMemoryStorageBackend::new()), "gs://bucket/prune"),
            ];
            for tree in &trees {
                for (path, body) in files {
                    tree.write(path, body);
                }
                let err = classify(tree, &tree.root, InlineIds::Rejected).unwrap_err();
                assert!(
                    matches!(err, VariantSourceError::Directory { .. }),
                    "{case}: {err:?}"
                );
            }
        }
    }

    #[test]
    fn plain_directory_is_listed_once() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("plain").to_string_lossy().into_owned();
        let inner = PruneTree::new(Arc::new(LocalStorageBackend::new()), &root);
        for name in ["a.txt", "sample_set_id=eur/chrom=chr1/.claim", "z.txt"] {
            inner.write(name, CLAIM);
        }
        let counting = Arc::new(CountingBackend::new(Arc::clone(&inner.storage)));
        let tree = PruneTree::new(counting.clone(), &root);
        let err = classify(&tree, &root, InlineIds::Rejected).unwrap_err();
        assert!(
            matches!(err, VariantSourceError::Directory { .. }),
            "{err:?}"
        );
        assert_eq!(counting.listings(), HashMap::from([(root, 1)]));
    }

    #[test]
    fn absent_value_is_inline_only_when_accepted() {
        let (_dir, tree) = local_tree();
        let value = " chr1:1:A:T, ,chr1:2:G:C ";
        assert_eq!(
            classify(&tree, value, InlineIds::Accepted).unwrap(),
            VariantListSource::Inline {
                ids: vec!["chr1:1:A:T".to_string(), "chr1:2:G:C".to_string()]
            }
        );
        let err = classify(&tree, value, InlineIds::Rejected).unwrap_err();
        assert!(matches!(err, VariantSourceError::Missing { .. }), "{err:?}");
        assert_eq!(
            err.to_string(),
            format!(
                "--variants '{value}' does not exist. Pass an existing variant list file or an \
                 ld-prune output directory"
            )
        );
    }

    #[test]
    fn inline_list_longer_than_name_max_is_inline() {
        let (_dir, tree) = local_tree();
        let ids: Vec<String> = (1..=40).map(|i| format!("chr1:{i}000:A:T")).collect();
        let value = ids.join(",");
        assert!(value.len() > 255);
        assert_eq!(
            classify(&tree, &value, InlineIds::Accepted).unwrap(),
            VariantListSource::Inline { ids }
        );

        let long_id = format!("chr1:1:A:{}", "T".repeat(300));
        assert_eq!(
            classify(&tree, &long_id, InlineIds::Accepted).unwrap(),
            VariantListSource::Inline {
                ids: vec![long_id.clone()]
            }
        );
    }

    #[test]
    fn comma_list_containing_a_slash_is_still_inline() {
        let (_dir, tree) = local_tree();
        let ids: Vec<String> = (1..=30)
            .map(|i| format!("chr1:{i}00:A:<INS/{i}>"))
            .collect();
        let value = ids.join(",");
        assert!(value.len() > 255);
        assert_eq!(
            classify(&tree, &value, InlineIds::Accepted).unwrap(),
            VariantListSource::Inline { ids }
        );
    }

    #[test]
    fn missing_path_shaped_value_is_missing_even_when_inline_is_accepted() {
        let (_dir, tree) = local_tree();
        let typo = format!("{}/", tree.path("prnue"));
        let err = classify(&tree, &typo, InlineIds::Accepted).unwrap_err();
        assert!(
            matches!(
                err,
                VariantSourceError::Missing {
                    inline: InlineIds::Accepted,
                    ..
                }
            ),
            "{err:?}"
        );
        assert_eq!(
            err.to_string(),
            format!(
                "--variants '{typo}' does not exist. Pass an existing variant list file or an \
                 ld-prune output directory, or inline ids as a comma-separated list (for \
                 example: chr1:100:A:T,chr1:200:G:C)"
            )
        );

        let memory = PruneTree::new(Arc::new(InMemoryStorageBackend::new()), "gs://bucket/x");
        let err = classify(&memory, "variants.txt", InlineIds::Accepted).unwrap_err();
        assert!(matches!(err, VariantSourceError::Missing { .. }), "{err:?}");
    }

    #[test]
    fn missing_single_variant_id_is_inline() {
        let (_dir, tree) = local_tree();
        assert_eq!(
            classify(&tree, "chr1:1:A:T", InlineIds::Accepted).unwrap(),
            VariantListSource::Inline {
                ids: vec!["chr1:1:A:T".to_string()]
            }
        );
    }

    #[test]
    fn separators_only_is_an_empty_list() {
        let (_dir, tree) = local_tree();
        let err = classify(&tree, " , ,", InlineIds::Accepted).unwrap_err();
        assert!(
            matches!(err, VariantSourceError::EmptyList { .. }),
            "{err:?}"
        );
    }

    #[test]
    fn probe_failure_other_than_absence_is_a_storage_error() {
        let (_dir, tree) = local_tree();
        tree.write("kept.txt", "rs1\n");
        let under_a_file = tree.path("kept.txt/child");
        for flag in ["--variants", "--condition-list"] {
            let err = VariantListSource::classify(
                &under_a_file,
                tree.storage.as_ref(),
                InlineIds::Accepted,
                flag,
            )
            .unwrap_err();
            assert!(
                matches!(&err, VariantSourceError::Storage { flag: named, path, .. }
                    if named == flag && path == &under_a_file),
                "{err:?}"
            );
            assert!(
                err.to_string().starts_with(&format!(
                    "{flag}: could not read variant list source '{under_a_file}': "
                )),
                "{err}"
            );
        }
    }

    #[test]
    fn object_store_root_classifies_like_a_local_one() {
        let tree = PruneTree::new(Arc::new(InMemoryStorageBackend::new()), "gs://bucket/prune");
        tree.prune_in("eur", "chr1", "chr1:1:A:T\n");
        tree.envelope(
            "A",
            "2026-01-01T00:00:00Z",
            "ok",
            &[],
            &[("eur", &[written("chr1")])],
        );
        assert_eq!(
            classify(&tree, "gs://bucket/prune/", InlineIds::Accepted).unwrap(),
            VariantListSource::PruneRoot {
                root: "gs://bucket/prune/".to_string()
            }
        );
        assert_eq!(
            classify(
                &tree,
                "gs://bucket/prune/sample_set_id=eur/",
                InlineIds::Accepted
            )
            .unwrap(),
            VariantListSource::PrunePartition {
                path: "gs://bucket/prune/sample_set_id=eur/".to_string(),
                root: "gs://bucket/prune".to_string(),
                sample_set_id: "eur".to_string(),
            }
        );
        let err = classify(
            &tree,
            "gs://bucket/prune/sample_set_id=eur/chrom=chr1",
            InlineIds::Accepted,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains(
                "Pass 'gs://bucket/prune/sample_set_id=eur' for the whole partition, or \
                 'gs://bucket/prune/sample_set_id=eur/chrom=chr1/prune.in'"
            ),
            "{err}"
        );
        assert_eq!(
            classify(&tree, "gs://bucket/prune/kept.txt", InlineIds::Rejected)
                .unwrap_err()
                .to_string(),
            "--variants 'gs://bucket/prune/kept.txt' does not exist. Pass an existing variant \
             list file or an ld-prune output directory"
        );
    }
}
