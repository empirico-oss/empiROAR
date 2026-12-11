//! Error types for schema declaration and parquet writing.
//!
//! Hand-written (no `thiserror`) to match the house style used across the
//! workspace.

use arrow::error::ArrowError;
use empiroar_storage::partition_encoding::PartitionValueError;
use empiroar_storage::WriteModeError;
use parquet::errors::ParquetError;
use std::error::Error;
use std::fmt;

/// A schema, partition-column, or column-alignment declaration is invalid.
///
/// Every variant is a programming/configuration error caught before any bytes
/// are written, never a transient I/O failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchemaError {
    /// A declared partition column is absent from the logical schema.
    MissingPartitionColumn { column: String },
    /// A declared partition column is not `Utf8`; Hive path segments are strings.
    NonUtf8PartitionColumn { column: String, data_type: String },
    /// Every column in the logical schema is a partition column, so the file
    /// would carry no data.
    NoDataColumns,
    /// A partition column also appears in the in-file schema, which would write
    /// it twice (once in the path, once in the file).
    PartitionColumnInFileSchema { column: String },
    /// The partition values supplied for a write do not name exactly the
    /// partition columns this table declares.
    PartitionColumnSetMismatch {
        declared: Vec<String>,
        supplied: Vec<String>,
    },
    /// A record batch's schema is not the declared in-file schema.
    BatchSchemaMismatch { expected: String, actual: String },
    /// A partition column carries more than one distinct value in a batch, so
    /// dropping it would discard information.
    NonConstantPartitionColumn { column: String },
    /// A partition column's value in a batch disagrees with the value declared
    /// for the partition being written.
    PartitionValueMismatch {
        column: String,
        declared: String,
        found: String,
    },
    /// A partition value is not a legal Hive path segment.
    InvalidPartitionValue(PartitionValueError),
    /// A column named by the schema was not supplied.
    MissingColumn { column: String },
    /// A column was supplied that the schema does not name.
    UnknownColumn { column: String },
    /// The same column was supplied twice.
    DuplicateColumn { column: String },
}

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SchemaError::MissingPartitionColumn { column } => write!(
                f,
                "partition column '{column}' is not present in the logical schema"
            ),
            SchemaError::NonUtf8PartitionColumn { column, data_type } => write!(
                f,
                "partition column '{column}' must be Utf8, found {data_type}"
            ),
            SchemaError::NoDataColumns => write!(
                f,
                "every column is a partition column; the file would carry no data"
            ),
            SchemaError::PartitionColumnInFileSchema { column } => write!(
                f,
                "partition column '{column}' must not appear in the in-file schema"
            ),
            SchemaError::PartitionColumnSetMismatch { declared, supplied } => write!(
                f,
                "partition values {supplied:?} do not match the declared partition columns {declared:?}"
            ),
            SchemaError::BatchSchemaMismatch { expected, actual } => write!(
                f,
                "batch schema does not match declared file schema for this table: expected {expected}, got {actual}"
            ),
            SchemaError::NonConstantPartitionColumn { column } => write!(
                f,
                "partition column '{column}' is not constant within the batch"
            ),
            SchemaError::PartitionValueMismatch {
                column,
                declared,
                found,
            } => write!(
                f,
                "partition column '{column}' holds '{found}' but the partition being written declares '{declared}'"
            ),
            SchemaError::InvalidPartitionValue(error) => error.fmt(f),
            SchemaError::MissingColumn { column } => {
                write!(f, "no array supplied for schema column '{column}'")
            }
            SchemaError::UnknownColumn { column } => {
                write!(f, "column '{column}' is not in the schema")
            }
            SchemaError::DuplicateColumn { column } => {
                write!(f, "column '{column}' was supplied more than once")
            }
        }
    }
}

impl Error for SchemaError {}

impl From<PartitionValueError> for SchemaError {
    fn from(error: PartitionValueError) -> Self {
        SchemaError::InvalidPartitionValue(error)
    }
}

/// A parquet write failed.
#[derive(Debug)]
pub enum ParquetWriteError {
    /// The write was rejected before any bytes were produced because the
    /// schema, partition columns, or batches do not line up.
    Schema(SchemaError),
    /// Write-mode preflight against the partition directory failed.
    WriteMode(WriteModeError),
    /// The parquet encoder failed.
    Parquet(ParquetError),
    /// Arrow rejected a record batch.
    Arrow(ArrowError),
    /// A storage operation failed.
    Storage {
        /// Human-readable operation context, e.g. `"write /out/part-0.parquet"`.
        context: String,
        source: Box<dyn Error + Send + Sync>,
    },
}

impl fmt::Display for ParquetWriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParquetWriteError::Schema(error) => error.fmt(f),
            ParquetWriteError::WriteMode(error) => error.fmt(f),
            ParquetWriteError::Parquet(error) => write!(f, "parquet: {error}"),
            ParquetWriteError::Arrow(error) => write!(f, "arrow: {error}"),
            ParquetWriteError::Storage { context, source } => write!(f, "{context}: {source}"),
        }
    }
}

impl Error for ParquetWriteError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            ParquetWriteError::Schema(error) => Some(error),
            ParquetWriteError::WriteMode(error) => Some(error),
            ParquetWriteError::Parquet(error) => Some(error),
            ParquetWriteError::Arrow(error) => Some(error),
            ParquetWriteError::Storage { source, .. } => Some(source.as_ref()),
        }
    }
}

impl ParquetWriteError {
    /// True when the failure is an invalid Hive partition value, i.e. bad
    /// caller input rather than an I/O or encoding fault.
    ///
    /// Adopters map this onto their own "invalid input" variant while
    /// everything else becomes an I/O error.
    pub fn is_invalid_partition_value(&self) -> bool {
        matches!(
            self,
            ParquetWriteError::Schema(SchemaError::InvalidPartitionValue(_))
        )
    }
}

impl From<SchemaError> for ParquetWriteError {
    fn from(error: SchemaError) -> Self {
        ParquetWriteError::Schema(error)
    }
}

impl From<PartitionValueError> for ParquetWriteError {
    fn from(error: PartitionValueError) -> Self {
        ParquetWriteError::Schema(SchemaError::InvalidPartitionValue(error))
    }
}

impl From<WriteModeError> for ParquetWriteError {
    fn from(error: WriteModeError) -> Self {
        ParquetWriteError::WriteMode(error)
    }
}

impl From<ParquetError> for ParquetWriteError {
    fn from(error: ParquetError) -> Self {
        ParquetWriteError::Parquet(error)
    }
}

impl From<ArrowError> for ParquetWriteError {
    fn from(error: ArrowError) -> Self {
        ParquetWriteError::Arrow(error)
    }
}
