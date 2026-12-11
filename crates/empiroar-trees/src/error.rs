//! One error type for the crate.
//!
//! Every fallible boundary in this crate ends up crossing
//! [`GenotypeBatchSource::next_batch`], whose signature is `io::Result`. That
//! constrains the design more than it looks: an error raised deep inside a
//! carrier walk has to survive the trip out as an `io::Error` without losing the
//! information a user needs, because the alternative — swallowing it and
//! returning an empty batch — makes the writer commit a *truncated* dataset and
//! exit 0. So [`TreesError`] carries structured context and converts into
//! `io::Error` rather than being replaced by one at the seam.
//!
//! [`GenotypeBatchSource::next_batch`]: empiroar_genotype_io::parquet_utils::genotype_source::GenotypeBatchSource::next_batch

use std::fmt;
use std::io;
use std::path::PathBuf;

/// Anything that can go wrong turning a tree sequence into ROAR.
#[derive(Debug)]
pub enum TreesError {
    /// A `.trees` file could not be opened or parsed.
    TreesLoad {
        path: PathBuf,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The tree sequence is not a diploid cohort. The issue fixes `ploidy = 2`;
    /// anything else is rejected up front rather than silently mis-decoded, since
    /// a wrong ploidy produces a plausible-looking dataset with every genotype
    /// wrong.
    Ploidy {
        /// What the individual table actually implies, as a human-readable
        /// description (`"individual 41 has 1 node"`, `"no individual table"`).
        detail: String,
    },
    /// A tskit call failed.
    Tskit {
        /// What was being attempted, in the crate's own vocabulary rather than
        /// tskit's — `"seek to 91_240_331 on chr1"`, not `"tsk_tree_seek"`.
        context: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The tskit iterator did not land where it was asked to. Its own contract is
    /// weak enough here (see [`crate::trees::cursor`]) that this is checked on
    /// every seek rather than assumed.
    CursorDesync {
        expected_bp: u32,
        got_interval: (f64, f64),
    },
    /// A reference pass and an ingest pass disagree about the plan. Both derive
    /// their positions from the same policy, so a mismatch means the two passes
    /// would write a dataset whose REF alleles do not correspond to its
    /// positions — an error, never a warning.
    PlanFingerprintMismatch {
        chrom: String,
        expected: u64,
        found: u64,
    },
    /// A site cannot be turned into one or more biallelic rows.
    Alleles { site_position: f64, detail: String },
    /// The chromosome breakpoint specification is not usable.
    ChromSpec { detail: String },
    /// A downstream I/O failure, kept whole.
    Io(io::Error),
    /// A configuration value is out of range or self-contradictory.
    Config { detail: String },
}

impl fmt::Display for TreesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TreesLoad { path, source } => {
                write!(
                    f,
                    "failed to load tree sequence {}: {source}",
                    path.display()
                )
            }
            Self::Ploidy { detail } => write!(
                f,
                "tree sequence is not diploid, which this converter requires: {detail}"
            ),
            Self::Tskit { context, source } => write!(f, "tskit failure while {context}: {source}"),
            Self::CursorDesync {
                expected_bp,
                got_interval,
            } => write!(
                f,
                "tree cursor desync: sought bp {expected_bp} but landed on tree spanning \
                 [{}, {}); refusing to emit rows from the wrong tree",
                got_interval.0, got_interval.1
            ),
            Self::PlanFingerprintMismatch {
                chrom,
                expected,
                found,
            } => write!(
                f,
                "plan fingerprint mismatch on {chrom}: the reference was written for plan \
                 {expected:#018x} but this ingest computed {found:#018x}. The two passes would \
                 disagree about variant positions; regenerate the reference from the same \
                 .trees and the same position policy"
            ),
            Self::Alleles {
                site_position,
                detail,
            } => write!(f, "site at position {site_position}: {detail}"),
            Self::ChromSpec { detail } => write!(f, "invalid chromosome specification: {detail}"),
            Self::Io(e) => write!(f, "{e}"),
            Self::Config { detail } => write!(f, "invalid configuration: {detail}"),
        }
    }
}

impl std::error::Error for TreesError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::TreesLoad { source, .. } | Self::Tskit { source, .. } => Some(source.as_ref()),
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for TreesError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<TreesError> for io::Error {
    /// Preserve the variant's own kind where one maps, and keep the whole error as
    /// the `io::Error` payload so `next_batch`'s caller can still print the
    /// structured context.
    fn from(e: TreesError) -> Self {
        match e {
            TreesError::Io(inner) => inner,
            other => {
                let kind = match &other {
                    TreesError::TreesLoad { .. } => io::ErrorKind::NotFound,
                    TreesError::Ploidy { .. }
                    | TreesError::Alleles { .. }
                    | TreesError::ChromSpec { .. }
                    | TreesError::Config { .. } => io::ErrorKind::InvalidInput,
                    TreesError::CursorDesync { .. }
                    | TreesError::PlanFingerprintMismatch { .. }
                    | TreesError::Tskit { .. } => io::ErrorKind::InvalidData,
                    TreesError::Io(_) => unreachable!("handled above"),
                };
                io::Error::new(kind, other)
            }
        }
    }
}

/// Convenience alias used throughout the crate.
pub type Result<T> = std::result::Result<T, TreesError>;

#[cfg(test)]
mod tests {
    use super::*;

    /// The round trip through `io::Error` is what the `GenotypeBatchSource` seam
    /// forces, so it is asserted rather than assumed: the message a user sees
    /// must survive it.
    #[test]
    fn cursor_desync_survives_conversion_to_io_error() {
        let err = TreesError::CursorDesync {
            expected_bp: 91_240_331,
            got_interval: (0.0, 12.5),
        };
        let rendered = err.to_string();
        let io_err: io::Error = err.into();
        assert_eq!(io_err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(io_err.to_string(), rendered);
        assert!(
            io_err.to_string().contains("91240331") || io_err.to_string().contains("91_240_331")
        );
    }

    /// An `io::Error` that merely passes through must not be re-wrapped: the
    /// writer stack inspects `ErrorKind`, and a `NotFound` turned into `Other`
    /// changes retry behaviour upstream.
    #[test]
    fn io_errors_round_trip_unchanged() {
        let original = io::Error::new(io::ErrorKind::PermissionDenied, "nope");
        let back: io::Error = TreesError::from(original).into();
        assert_eq!(back.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(back.to_string(), "nope");
    }
}
