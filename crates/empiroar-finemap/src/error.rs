use std::error::Error;
use std::fmt;

use empiroar_runtime::run_metadata::RunMetadataError;

#[derive(Debug)]
pub enum FinemapError {
    /// A request the run refuses before reading anything.
    Invalid(String),
    /// Reading inputs or writing outputs failed.
    Io(String),
    Metadata(RunMetadataError),
}

impl FinemapError {
    pub(crate) fn io(context: &str, error: impl fmt::Display) -> Self {
        Self::Io(format!("{context}: {error}"))
    }
}

impl fmt::Display for FinemapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) | Self::Io(message) => f.write_str(message),
            Self::Metadata(error) => write!(f, "{error}"),
        }
    }
}

impl Error for FinemapError {}

impl From<RunMetadataError> for FinemapError {
    fn from(error: RunMetadataError) -> Self {
        Self::Metadata(error)
    }
}
