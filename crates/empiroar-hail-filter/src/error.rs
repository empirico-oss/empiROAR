use std::fmt;

use empiroar_storage::UnsupportedWriteMode;

/// Failures from spec checks, part decoding, and Arrow materialization.
#[derive(Debug)]
pub enum HailError {
    SpecMismatch {
        expected: String,
        found: String,
    },
    TruncatedPart,
    /// A row or globals presence marker was not `1` or `0`.
    BadMarker {
        found: u8,
    },
    BadLeb128,
    AlleleCount {
        found: i64,
    },
    /// A key field the batch cannot map was missing.
    MissingField {
        field: &'static str,
    },
    /// `chrom` is a partition column and the row's hive chrom was not preflighted.
    UnlistedContig {
        contig: String,
    },
    Zstd(String),
    Arrow(String),
    /// `--where` named an unknown column or failed to parse.
    InvalidWhere {
        message: String,
    },
    /// `--partition-by` named a column outside the hail Hive key, repeated one,
    /// omitted `sample_set_id` while more than one sample set was requested,
    /// or named a column whose template value is empty.
    InvalidPartitionBy {
        message: String,
    },
    /// `--hail-tables` used `**`, an unknown or unclosed `{token}`, a token
    /// without its flag, or a glob that was not in the last segment.
    InvalidGlob {
        message: String,
    },
    /// A table's directory id and `phenoname` disagree. Ancestry reads it
    /// from each row. META reads it once from globals.
    PhenotypeMismatch {
        table: String,
        expected: String,
        found: String,
    },
    /// The requested `--write-mode` is not one this command supports.
    UnsupportedWriteMode(UnsupportedWriteMode),
    /// A write-mode, storage, or parquet failure.
    Io {
        message: String,
    },
    /// `--p-threshold` is outside `(0, 1]`.
    InvalidThreshold {
        value: f64,
    },
    /// A `--hit-thresholds` token was outside `(0, 1]`, empty, or not a float.
    InvalidHitThreshold {
        token: String,
    },
    /// `--gwas-results` could not be opened, or the sample-set selection is
    /// missing or ambiguous. A missing phenotype directory is not this error.
    GwasKeys {
        message: String,
    },
}

impl fmt::Display for HailError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SpecMismatch { expected, found } => {
                write!(f, "hail spec mismatch: expected {expected}, found {found}")
            }
            Self::TruncatedPart => write!(f, "truncated hail part"),
            Self::BadMarker { found } => {
                write!(f, "hail presence marker {found} is not 0 or 1")
            }
            Self::BadLeb128 => write!(f, "bad LEB128"),
            Self::AlleleCount { found } => {
                write!(f, "allele count {found} is not 2")
            }
            Self::MissingField { field } => {
                write!(f, "missing required field {field}")
            }
            Self::UnlistedContig { contig } => {
                write!(f, "contig {contig} is outside the preflight set 1-22,X")
            }
            Self::Zstd(message) => write!(f, "zstd: {message}"),
            Self::Arrow(message) => write!(f, "arrow: {message}"),
            Self::InvalidWhere { message } => write!(f, "--where: {message}"),
            Self::InvalidPartitionBy { message } => write!(f, "--partition-by: {message}"),
            Self::InvalidGlob { message } => write!(f, "--hail-tables: {message}"),
            Self::PhenotypeMismatch {
                table,
                expected,
                found,
            } => write!(
                f,
                "phenoname {found} does not match directory id {expected} in {table}"
            ),
            Self::UnsupportedWriteMode(refusal) => write!(f, "{refusal}"),
            Self::Io { message } => write!(f, "{message}"),
            Self::InvalidThreshold { value } => {
                write!(f, "--p-threshold must be in (0, 1], got {value}")
            }
            Self::InvalidHitThreshold { token } => {
                write!(f, "--hit-thresholds values must be in (0, 1], got {token}")
            }
            Self::GwasKeys { message } => write!(f, "--gwas-results: {message}"),
        }
    }
}

impl From<UnsupportedWriteMode> for HailError {
    fn from(refusal: UnsupportedWriteMode) -> Self {
        Self::UnsupportedWriteMode(refusal)
    }
}

impl From<std::io::Error> for HailError {
    fn from(error: std::io::Error) -> Self {
        Self::Io {
            message: error.to_string(),
        }
    }
}

impl From<empiroar_runtime::run_metadata::RunMetadataError> for HailError {
    fn from(error: empiroar_runtime::run_metadata::RunMetadataError) -> Self {
        Self::Io {
            message: error.to_string(),
        }
    }
}

impl From<empiroar_runtime::parameter_report::ParameterReportError> for HailError {
    fn from(error: empiroar_runtime::parameter_report::ParameterReportError) -> Self {
        Self::Io {
            message: error.to_string(),
        }
    }
}

impl From<empiroar_gwas_filter::FilterError> for HailError {
    fn from(error: empiroar_gwas_filter::FilterError) -> Self {
        Self::Io {
            message: error.to_string(),
        }
    }
}

impl std::error::Error for HailError {}

impl From<arrow::error::ArrowError> for HailError {
    fn from(err: arrow::error::ArrowError) -> Self {
        Self::Arrow(err.to_string())
    }
}
