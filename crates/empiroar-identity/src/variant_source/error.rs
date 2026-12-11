//! Typed failures of variant-list resolution.
//!
//! Every message names the flag, the path as the user passed it, and the next
//! action. Partition paths are printed already encoded so they can be copied.

use std::error::Error;
use std::fmt;

use super::InlineIds;

/// Why a chromosome of a prune root has no owning run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnownedCause {
    /// The newest evidence is a `status=failed` envelope's row, or the claim
    /// of a failed run. A failed envelope lists no sample sets, so the claim
    /// is the only record of the chromosome it was working on.
    FailedRun { run_id: String },
    /// The newest evidence is a `.claim` marker of a writer that left no
    /// envelope since: still running, or crashed.
    Claimed { owner: String },
    /// The newest evidence is a completed envelope's row without a receipt
    /// (a write-time skip). `run_ids` are every completed run that recorded
    /// the chromosome without one.
    NoReceipt { run_ids: Vec<String> },
}

#[derive(Debug)]
pub enum VariantSourceError {
    /// A storage probe or read could not complete.
    Storage {
        flag: String,
        path: String,
        source: Box<dyn Error + Send + Sync>,
    },
    /// A value named nothing on storage: any value under a file-only flag, or
    /// a path-shaped value without a comma under a flag that takes inline ids.
    Missing {
        flag: String,
        path: String,
        inline: InlineIds,
    },
    /// A directory that is not an `ld-prune` root or partition.
    Directory { flag: String, path: String },
    /// A `chrom=<c>` directory of a prune partition.
    ChromosomeDirectory {
        flag: String,
        path: String,
        partition: String,
        prune_in: String,
    },
    /// The source resolved to zero ids.
    EmptyList { flag: String, path: String },
    /// A root's `metadata/` holds no `ld_prune_run__*.jsonl` envelope, and no
    /// sample set holds a claim of a run still writing.
    NoPruneRuns { flag: String, root: String },
    /// An envelope could not be parsed, or records a receipt outside its own
    /// partition.
    MalformedManifest {
        flag: String,
        path: String,
        detail: String,
    },
    /// A root has several sample sets and the binding matches none of them.
    /// `partitions` are copyable `<root>/sample_set_id=<id>` paths.
    AmbiguousSampleSet {
        flag: String,
        root: String,
        sample_sets: Vec<String>,
        partitions: Vec<String>,
    },
    /// A `PrunePartition` named a sample set no envelope records and no
    /// claim marks as in progress.
    UnknownSampleSet {
        flag: String,
        root: String,
        requested: String,
        sample_sets: Vec<String>,
    },
    /// A chromosome some envelope expected has no owning run.
    UnownedPartition {
        flag: String,
        root: String,
        sample_set_id: String,
        chromosome: String,
        cause: UnownedCause,
    },
}

impl fmt::Display for VariantSourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage { flag, path, source } => {
                write!(f, "{flag}: could not read variant list source '{path}': {source}")
            }
            Self::Missing {
                flag,
                path,
                inline: InlineIds::Rejected,
            } => write!(
                f,
                "{flag} '{path}' does not exist. Pass an existing variant list file or an \
                 ld-prune output directory"
            ),
            Self::Missing {
                flag,
                path,
                inline: InlineIds::Accepted,
            } => write!(
                f,
                "{flag} '{path}' does not exist. Pass an existing variant list file or an \
                 ld-prune output directory, or inline ids as a comma-separated list (for \
                 example: chr1:100:A:T,chr1:200:G:C)"
            ),
            Self::Directory { flag, path } => write!(
                f,
                "{flag} '{path}' is a directory but not an ld-prune output (it has no metadata/ \
                 directory). Pass a variant list file, an ld-prune output directory, or one of \
                 its sample_set_id=<id> directories"
            ),
            Self::ChromosomeDirectory {
                flag,
                path,
                partition,
                prune_in,
            } => write!(
                f,
                "{flag} '{path}' is one chromosome of an ld-prune partition. Pass '{partition}' \
                 for the whole partition, or '{prune_in}' for one chromosome"
            ),
            Self::EmptyList { flag, path } => write!(
                f,
                "{flag} '{path}' contains no variant ids. Pass a list with at least one id"
            ),
            Self::NoPruneRuns { flag, root } => write!(
                f,
                "{flag} '{root}' has a metadata/ directory but no ld_prune_run__*.jsonl run \
                 metadata. Run ld-prune into it first, or pass a variant list file"
            ),
            Self::MalformedManifest { flag, path, detail } => write!(
                f,
                "{flag}: ld-prune run metadata '{path}' is malformed: {detail}. Restore that file from \
                 the run that wrote it, or remove it if that run's output is gone"
            ),
            Self::AmbiguousSampleSet {
                flag,
                root,
                sample_sets,
                ..
            } if sample_sets.is_empty() => write!(
                f,
                "{flag} '{root}' records no ld-prune sample set. Re-run ld-prune into it, or pass \
                 a variant list file"
            ),
            Self::AmbiguousSampleSet {
                flag,
                root,
                sample_sets,
                partitions,
            } => write!(
                f,
                "{flag} '{root}' has sample sets {}. Pass one of: {}",
                sample_sets.join(", "),
                partitions.join(", ")
            ),
            Self::UnknownSampleSet {
                flag,
                root,
                requested,
                sample_sets,
            } if sample_sets.is_empty() => write!(
                f,
                "{flag} '{root}/sample_set_id={requested}' names sample set {requested}, but no \
                 ld-prune run under '{root}' recorded any sample set. Re-run ld-prune into it, or \
                 pass a variant list file"
            ),
            Self::UnknownSampleSet {
                flag,
                root,
                requested,
                sample_sets,
            } => {
                let partitions: Vec<String> = sample_sets
                    .iter()
                    .map(|id| format!("{root}/sample_set_id={id}"))
                    .collect();
                write!(
                    f,
                    "{flag} '{root}/sample_set_id={requested}' names sample set {requested}, \
                     which no ld-prune run under '{root}' recorded (have: {}). Pass one of: {}",
                    sample_sets.join(", "),
                    partitions.join(", ")
                )
            }
            Self::UnownedPartition {
                flag,
                root,
                sample_set_id,
                chromosome,
                cause,
            } => {
                let partition = format!(
                    "{flag} '{root}' chromosome {chromosome} for sample set {sample_set_id}"
                );
                match cause {
                    UnownedCause::FailedRun { run_id } => write!(
                        f,
                        "{partition} has no completed run (run {run_id} failed). Re-run ld-prune \
                         with --target-chromosomes {chromosome} --write-mode overwrite to finish it"
                    ),
                    UnownedCause::Claimed { owner } => write!(
                        f,
                        "{partition} is claimed by {owner} but not finished. Wait for that run, \
                         or once it has exited, re-run ld-prune with --target-chromosomes \
                         {chromosome} --write-mode overwrite"
                    ),
                    UnownedCause::NoReceipt { run_ids } => write!(
                        f,
                        "{partition} has no prune.in receipt (recorded by run {} without one). \
                         Re-run ld-prune with --target-chromosomes {chromosome} \
                         --write-mode overwrite to record it",
                        run_ids.join(", ")
                    ),
                }
            }
        }
    }
}

impl VariantSourceError {
    /// Wraps a failed probe or read of `path` for `flag`.
    pub(super) fn storage(
        flag: &str,
        path: &str,
    ) -> impl FnOnce(Box<dyn Error + Send + Sync>) -> Self {
        let (flag, path) = (flag.to_string(), path.to_string());
        move |source| Self::Storage { flag, path, source }
    }

    pub(super) fn malformed(flag: &str, path: &str, detail: String) -> Self {
        Self::MalformedManifest {
            flag: flag.to_string(),
            path: path.to_string(),
            detail,
        }
    }
}

impl Error for VariantSourceError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Storage { source, .. } => Some(source.as_ref()),
            _ => None,
        }
    }
}
