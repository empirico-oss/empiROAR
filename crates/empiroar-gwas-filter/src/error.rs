use std::error::Error;
use std::fmt;

use empiroar_storage::UnsupportedWriteMode;

/// A filter that refused to open or write anything.
#[derive(Debug)]
pub enum FilterError {
    /// `--p-threshold` was outside `(0, 1]`.
    InvalidThreshold { value: f64 },
    /// A `--hit-thresholds` token was outside `(0, 1]`, empty, or not a float.
    InvalidHitThreshold { token: String },
    /// `--where` named a column the detected result schema does not have, named
    /// a column whose type cannot be compared, or used a token the comparison
    /// grammar rejected.
    InvalidWhere { message: String },
    /// `--partition-by` named a column outside the input Hive key, or repeated one.
    InvalidPartitionBy { message: String },
    /// Output root is the input root, or one is a descendant of the other.
    OutputIsInput { path: String },
    /// The selection resolved to no input directories.
    ///
    /// A requested directory that is absent is skipped when some other
    /// requested directory exists. This is the case where skipping leaves
    /// nothing to open, including an omitted selection that matches no
    /// directory. `paths` names the requested directories that were absent;
    /// it is empty when the scan found no children at all.
    NothingSelected { paths: Vec<String> },
    /// The input root has both `sample_set_id=` and `phenotype_id=` children.
    AmbiguousTree { path: String },
    /// The input root has neither a GWAS nor a meta partition level.
    UnrecognizedTree { path: String },
    /// `--sample-set-id` was set on a meta tree, which has no sample-set level.
    SampleSetOnMeta,
    /// `append-skip-existing` was asked to write a `--partition-by` that does
    /// not match the scheme already on the output root.
    ///
    /// `existing` and `requested` are comma-separated Hive columns in path
    /// order. An empty string is a flat directory.
    PartitionSchemeMismatch { existing: String, requested: String },
    /// The output root has both a Hive directory and parquet files in the
    /// root, so `append-skip-existing` cannot tell which scheme to continue.
    AmbiguousOutputScheme { path: String },
    /// The requested `--write-mode` is not one this command supports.
    UnsupportedWriteMode(UnsupportedWriteMode),
    /// A write-mode, storage, or parquet failure.
    Io { message: String },
}

impl fmt::Display for FilterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidThreshold { value } => {
                write!(f, "--p-threshold must be in (0, 1], got {value}")
            }
            Self::InvalidHitThreshold { token } => {
                write!(f, "--hit-thresholds token {token:?} must be in (0, 1]")
            }
            Self::InvalidWhere { message } => write!(f, "--where: {message}"),
            Self::InvalidPartitionBy { message } => write!(f, "--partition-by: {message}"),
            Self::OutputIsInput { path } => {
                write!(f, "refusing to write output onto the input tree at {path}")
            }
            Self::NothingSelected { paths } => {
                write!(f, "no phenotype partition matched the selection")?;
                for path in paths {
                    write!(f, "\nmissing partition: {path}")?;
                }
                Ok(())
            }
            Self::AmbiguousTree { path } => write!(
                f,
                "{path} has both sample_set_id= and phenotype_id= directories; a GWAS tree starts at sample_set_id= and a meta tree starts at phenotype_id="
            ),
            Self::UnrecognizedTree { path } => write!(
                f,
                "{path} is neither a GWAS tree (sample_set_id=) nor a meta tree (phenotype_id=)"
            ),
            Self::SampleSetOnMeta => write!(
                f,
                "--sample-set-id selects a GWAS partition; a meta tree has no sample_set_id level"
            ),
            Self::PartitionSchemeMismatch {
                existing,
                requested,
            } => {
                let requested = display_scheme(requested);
                write!(
                    f,
                    "append-skip-existing cannot change the output partition scheme from \
                     {} to {requested}; write to a new output root, or repeat this run \
                     with {}",
                    display_scheme(existing),
                    partition_by_flag(existing),
                )
            }
            Self::AmbiguousOutputScheme { path } => write!(
                f,
                "{path} has both Hive partition directories and parquet files in the root, \
                 so append-skip-existing cannot tell which partition scheme to continue; \
                 write to a new output root"
            ),
            Self::UnsupportedWriteMode(refusal) => write!(f, "{refusal}"),
            Self::Io { message } => write!(f, "{message}"),
        }
    }
}

fn display_scheme(scheme: &str) -> String {
    if scheme.is_empty() {
        "a flat directory".to_string()
    } else {
        scheme.to_string()
    }
}

/// A flag spelling the user can pass. An empty scheme is `--partition-by ''`.
fn partition_by_flag(scheme: &str) -> String {
    if scheme.is_empty() {
        "--partition-by ''".to_string()
    } else {
        format!("--partition-by {scheme}")
    }
}

impl Error for FilterError {}

impl From<UnsupportedWriteMode> for FilterError {
    fn from(refusal: UnsupportedWriteMode) -> Self {
        Self::UnsupportedWriteMode(refusal)
    }
}

impl From<std::io::Error> for FilterError {
    fn from(error: std::io::Error) -> Self {
        Self::Io {
            message: error.to_string(),
        }
    }
}

impl From<empiroar_runtime::run_metadata::RunMetadataError> for FilterError {
    fn from(error: empiroar_runtime::run_metadata::RunMetadataError) -> Self {
        Self::Io {
            message: error.to_string(),
        }
    }
}

impl From<empiroar_runtime::parameter_report::ParameterReportError> for FilterError {
    fn from(error: empiroar_runtime::parameter_report::ParameterReportError) -> Self {
        Self::Io {
            message: error.to_string(),
        }
    }
}
