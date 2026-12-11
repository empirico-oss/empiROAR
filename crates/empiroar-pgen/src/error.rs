//! What can go wrong reading a PGEN, in terms that name the fix.

use std::error::Error;
use std::fmt;

pub type PgenResult<T> = Result<T, PgenError>;

/// A track a PGEN record can carry that ROAR has no slot for.
///
/// Kept as a type rather than a string because every one of them has the same
/// shape of remedy — re-export without it — and the `plink2` flag that does so
/// differs per track. A refusal that does not name the flag is a dead end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnsupportedTrack {
    /// Record-type bit 3: hard-calls involving ALT2 and beyond.
    MultiallelicHardCalls,
    /// Record-type bit 4: phase for heterozygous hard-calls.
    HardCallPhase,
}

impl UnsupportedTrack {
    fn what(self) -> &'static str {
        match self {
            Self::MultiallelicHardCalls => "multiallelic hard-calls",
            Self::HardCallPhase => "hard-call phase",
        }
    }

    /// The `plink2` invocation that produces a file without this track.
    fn remedy(self) -> &'static str {
        match self {
            Self::MultiallelicHardCalls => {
                "roar stores one ALT per row and has no multiallelic patch set. Split the site \
                 first: `plink2 --pfile <in> --make-pgen multiallelics=- --out <out>`"
            }
            Self::HardCallPhase => {
                "roar stores three bitmaps per variant and has no slot for phase. Drop it: \
                 `plink2 --pfile <in> --make-pgen erase-phase --out <out>`"
            }
        }
    }
}

/// A PGEN could not be read as written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PgenError {
    /// The first two bytes are not `0x6c 0x1b`.
    NotPgen { magic: Vec<u8> },
    /// The storage-mode byte names a mode this reader does not implement.
    UnsupportedStorageMode { mode: u8, detail: String },
    /// The header describes a layout this reader does not implement.
    UnsupportedHeaderLayout { detail: String },
    /// A record carries a track that cannot be represented.
    UnsupportedTrack {
        variant_index: u32,
        track: UnsupportedTrack,
    },
    /// The file ended inside a field.
    Truncated { what: String, source: String },
    /// The bytes are self-inconsistent.
    Malformed(String),
    /// The PGEN and one of its companions describe different datasets.
    DimensionMismatch {
        what: &'static str,
        in_pgen: u64,
        in_companion: u64,
        companion: String,
    },
    /// A value is legal PGEN but cannot be represented in ROAR.
    Unrepresentable { what: String, remedy: String },
}

impl PgenError {
    pub(crate) fn truncated(what: impl Into<String>, source: impl fmt::Display) -> Self {
        Self::Truncated {
            what: what.into(),
            source: source.to_string(),
        }
    }

    pub(crate) fn malformed(message: impl Into<String>) -> Self {
        Self::Malformed(message.into())
    }
}

impl fmt::Display for PgenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotPgen { magic } => write!(
                f,
                "not a PGEN file: it starts with {magic:02x?}, but every PGEN and PGEN index \
                 starts with 6c 1b"
            ),
            Self::UnsupportedStorageMode { mode, detail } => write!(
                f,
                "PGEN storage mode 0x{mode:02x} is not supported: {detail}"
            ),
            Self::UnsupportedHeaderLayout { detail } => {
                write!(f, "this PGEN header cannot be read: {detail}")
            }
            Self::UnsupportedTrack {
                variant_index,
                track,
            } => write!(
                f,
                "variant #{variant_index} carries {}, which roar cannot represent. {}",
                track.what(),
                track.remedy()
            ),
            Self::Truncated { what, source } => {
                write!(f, "the file ended while reading {what}: {source}")
            }
            Self::Malformed(message) => write!(f, "{message}"),
            Self::DimensionMismatch {
                what,
                in_pgen,
                in_companion,
                companion,
            } => write!(
                f,
                "the .pgen holds {in_pgen} {what} but {companion} describes {in_companion}. They \
                 must describe the same dataset; a companion from a different run would silently \
                 mislabel every row"
            ),
            Self::Unrepresentable { what, remedy } => write!(f, "{what}. {remedy}"),
        }
    }
}

impl Error for PgenError {}

impl From<PgenError> for std::io::Error {
    fn from(error: PgenError) -> Self {
        std::io::Error::new(std::io::ErrorKind::InvalidData, error.to_string())
    }
}
