//! What can go wrong reading a BGEN, in terms that name the fix.

use std::error::Error;
use std::fmt;

pub type BgenResult<T> = Result<T, BgenError>;

/// A BGEN could not be read as written.
///
/// Every variant is distinct because every one has a different remedy, and a
/// refusal that does not name one is a dead end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BgenError {
    /// The magic bytes are neither `"bgen"` nor four zeroes.
    NotBgen { magic: [u8; 4] },
    /// The layout field names a layout this reader does not implement.
    UnsupportedLayout(u32),
    /// The compression field names a codec this reader does not implement.
    UnsupportedCompression(u32),
    /// The file ended inside a field.
    Truncated { what: String, source: String },
    /// A payload would not decompress.
    Decompress { codec: &'static str, source: String },
    /// The bytes are self-inconsistent.
    Malformed(String),
    /// A value is legal BGEN but cannot be represented in ROAR.
    Unrepresentable { what: String, remedy: String },
}

impl fmt::Display for BgenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotBgen { magic } => write!(
                f,
                "not a BGEN file: the magic bytes are {magic:?}, expected \"bgen\" or four zeroes"
            ),
            Self::UnsupportedLayout(value) => write!(
                f,
                "BGEN layout {value} is not supported; this reader implements layout 1 (v1.1) \
                 and layout 2 (v1.2/v1.3). Re-export with `plink2 --export bgen-1.2`"
            ),
            Self::UnsupportedCompression(value) => write!(
                f,
                "BGEN compression code {value} is not supported; this reader implements \
                 uncompressed, zlib, and zstd"
            ),
            Self::Truncated { what, source } => {
                write!(f, "the file ended while reading {what}: {source}")
            }
            Self::Decompress { codec, source } => {
                write!(f, "a genotype block failed to {codec}-decompress: {source}")
            }
            Self::Malformed(message) => write!(f, "{message}"),
            Self::Unrepresentable { what, remedy } => write!(f, "{what}. {remedy}"),
        }
    }
}

impl Error for BgenError {}

impl From<BgenError> for std::io::Error {
    fn from(error: BgenError) -> Self {
        std::io::Error::new(std::io::ErrorKind::InvalidData, error.to_string())
    }
}
