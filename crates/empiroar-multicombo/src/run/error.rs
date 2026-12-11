use std::error::Error;
use std::fmt;

use arrow::error::ArrowError;
use empiroar_genotype_io::synthetic_dataset::SyntheticWriteError;
use empiroar_runtime::parameter_report::ParameterReportError;
use empiroar_runtime::run_metadata::RunMetadataError;
use empiroar_storage::UnsupportedWriteMode;

use super::RunTally;

/// Why an `experimental multicombo` run failed.
#[derive(Debug)]
pub enum MulticomboError {
    /// Every combo was skipped. The manifest was written; the dataset was not.
    AllSkipped {
        message: String,
        tally: Box<RunTally>,
    },
    /// Anything else: a refused invocation, an unreadable input, a failed write.
    Failed(Box<dyn Error>),
}

impl MulticomboError {
    /// A refusal the caller can fix, named after the command.
    pub(super) fn refused(message: impl fmt::Display) -> Self {
        Self::from(format!("experimental multicombo: {message}"))
    }

    /// The counts of a run that evaluated its combos before failing.
    pub(super) fn tally(&self) -> Option<&RunTally> {
        match self {
            Self::AllSkipped { tally, .. } => Some(tally),
            Self::Failed(_) => None,
        }
    }
}

impl fmt::Display for MulticomboError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AllSkipped { message, .. } => f.write_str(message),
            Self::Failed(error) => error.fmt(f),
        }
    }
}

impl Error for MulticomboError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::AllSkipped { .. } => None,
            Self::Failed(error) => error.source(),
        }
    }
}

impl From<Box<dyn Error>> for MulticomboError {
    fn from(error: Box<dyn Error>) -> Self {
        Self::Failed(error)
    }
}

impl From<Box<dyn Error + Send + Sync>> for MulticomboError {
    fn from(error: Box<dyn Error + Send + Sync>) -> Self {
        Self::Failed(error)
    }
}

impl From<String> for MulticomboError {
    fn from(message: String) -> Self {
        Self::Failed(message.into())
    }
}

macro_rules! failed_from {
    ($($error:ty),*) => {
        $(impl From<$error> for MulticomboError {
            fn from(error: $error) -> Self {
                Self::Failed(Box::new(error))
            }
        })*
    };
}

failed_from!(
    ArrowError,
    ParameterReportError,
    RunMetadataError,
    SyntheticWriteError,
    UnsupportedWriteMode
);
