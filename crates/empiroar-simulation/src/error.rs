//! One error type for the crate.
//!
//! Every fallible boundary in this crate ends up crossing
//! [`GenotypeBatchSource::next_batch`], whose signature is `io::Result`. That
//! constrains the design more than it looks: an error raised deep inside a
//! carrier walk has to survive the trip out as an `io::Error` without losing the
//! information a user needs, because the alternative — swallowing it and
//! returning an empty batch — makes the writer commit a *truncated* dataset and
//! exit 0. So [`SimulationError`] carries structured context and converts into
//! `io::Error` rather than being replaced by one at the seam.
//!
//! # Why this is a wrapper and not one flat enum
//!
//! The reading half of the work — loading a `.trees` file, planning its rows,
//! decoding carriers — moved to `empiroar-trees` and took its failure modes with
//! it as [`TreesError`]. Restating those nine variants here would be a second
//! definition of a taxonomy that only one of the two crates can raise, and the
//! copy would drift the first time a variant gained a field. So this enum holds
//! three things: a tree-sequence failure, kept whole; an I/O failure, kept whole;
//! a configuration value the *generator* rejects, which is the one kind of
//! failure this crate raises on its own; and a failure from `empiroar-convert`,
//! which owns the write half of `trees_to_roar` now that this crate delegates to
//! its `--from trees` ingest rather than composing a fourth copy of it.
//!
//! The convert arm is flat where the other two are whole, and that asymmetry is
//! convert's rather than a choice made here: it reports as `Box<dyn Error>`, so
//! there is no typed error to keep. What *can* be recovered is recovered — a
//! `TreesError` or an `io::Error` raised inside convert is downcast back to its
//! own arm on the way through, which is what keeps a plan-fingerprint mismatch
//! matchable by variant after the move instead of becoming a string.
//!
//! [`GenotypeBatchSource::next_batch`]: empiroar_genotype_io::parquet_utils::genotype_source::GenotypeBatchSource::next_batch

use std::fmt;
use std::io;

use empiroar_trees::TreesError;

/// Anything that can go wrong generating synthetic data from a tree sequence.
#[derive(Debug)]
pub enum SimulationError {
    /// A failure reading or planning the tree sequence, kept whole so the
    /// structured context `empiroar-trees` attached to it survives.
    Trees(TreesError),
    /// A downstream I/O failure, kept whole.
    Io(io::Error),
    /// A configuration value is out of range or self-contradictory.
    Config { detail: String },
    /// A failure inside `empiroar-convert`'s ingest that is neither of the above.
    Convert { detail: String },
}

impl fmt::Display for SimulationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Trees(e) => write!(f, "{e}"),
            Self::Io(e) => write!(f, "{e}"),
            Self::Config { detail } => write!(f, "invalid configuration: {detail}"),
            Self::Convert { detail } => write!(f, "{detail}"),
        }
    }
}

impl std::error::Error for SimulationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Trees(e) => Some(e),
            Self::Io(e) => Some(e),
            Self::Config { .. } | Self::Convert { .. } => None,
        }
    }
}

impl From<io::Error> for SimulationError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<TreesError> for SimulationError {
    fn from(e: TreesError) -> Self {
        Self::Trees(e)
    }
}

impl From<Box<dyn std::error::Error>> for SimulationError {
    /// Recover the typed error convert erased, or keep the message.
    ///
    /// `empiroar-convert` reports as `Box<dyn Error>`, but the two failures a
    /// caller of this crate actually matches on — a plan-fingerprint mismatch and
    /// a policy divergence between the reference pass and the ingest — are
    /// `TreesError`s raised before any genotype is decoded and boxed unchanged on
    /// the way out. Downcasting is what keeps them matchable by variant rather
    /// than by string. The `io::Error` arm is the same argument for an `ErrorKind`
    /// a retry policy upstream may read.
    fn from(e: Box<dyn std::error::Error>) -> Self {
        let e = match e.downcast::<TreesError>() {
            Ok(trees) => return Self::Trees(*trees),
            Err(e) => e,
        };
        match e.downcast::<io::Error>() {
            Ok(io) => Self::Io(*io),
            Err(e) => Self::Convert {
                detail: e.to_string(),
            },
        }
    }
}

impl From<SimulationError> for io::Error {
    /// Preserve the variant's own kind where one maps, and keep the whole error as
    /// the `io::Error` payload so `next_batch`'s caller can still print the
    /// structured context.
    ///
    /// The `Trees` arm delegates rather than choosing a kind of its own: the nine
    /// variants it wraps each have a kind that `empiroar-trees` picked for a stated
    /// reason, and re-deriving them here would be the drift this wrapper exists to
    /// avoid.
    fn from(e: SimulationError) -> Self {
        match e {
            SimulationError::Io(inner) => inner,
            SimulationError::Trees(inner) => inner.into(),
            other @ SimulationError::Config { .. } => {
                io::Error::new(io::ErrorKind::InvalidInput, other)
            }
            other @ SimulationError::Convert { .. } => io::Error::other(other),
        }
    }
}

/// Convenience alias used throughout the crate.
pub type Result<T> = std::result::Result<T, SimulationError>;
