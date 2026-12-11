//! Partition configuration shared by staging/consolidation result sinks.
//!
//! `PartitionConfig` is record-type agnostic: it derives Hive-style partition
//! keys from any [`ArrowResultRecord`] via that trait's `partition_value`. The
//! valid column names are the single source of truth in
//! [`empiroar_storage::partition_columns`], so writer and scanner sides agree.

use arrow::datatypes::{Field, Schema};
use empiroar_parquet::PartitionedSchema;
use empiroar_storage::partition_columns;
use empiroar_storage::partition_encoding::{build_partition_segment, PartitionValueError};

use crate::record::ArrowResultRecord;

/// Configuration for partitioned output: the record type's declared table.
///
/// Built from a [`PartitionedSchema`] rather than a bare column list so the
/// partition columns are declared **once**, by the record type, alongside the
/// in-file schema they were stripped from. Declaring them in several independent
/// places — the physical-schema filter, `partition_value`'s match arms, and the
/// list handed to this type — would leave nothing enforcing agreement. Keeping
/// them in one place, and
/// [`StagingResultsRepository::new`](crate::StagingResultsRepository::new)
/// checks the file schema against `T::schema()` via
/// [`PartitionConfig::check_file_schema_within`], so a config built from the
/// wrong record type's table is rejected instead of silently producing a path
/// that does not match the file. An order-preserving subset is accepted only
/// for a record type that opts in.
///
/// There is no `write_mode` field. The staging/compaction engine never reads
/// one: that engine always merge-compacts
/// into the final output, so callers enforce write mode against the output root
/// before constructing a repository (GWAS's `ErrorIfExists` preflight in
/// `run.rs`, pheno-assoc's `build_staging_repo`).
#[derive(Debug, Clone)]
pub struct PartitionConfig {
    table: PartitionedSchema,
}

impl PartitionConfig {
    /// Configure partitioned output for a record type's declared table.
    ///
    /// Rejects a table with no partition columns (this engine writes Hive
    /// directories, so there must be at least one) and any column outside
    /// [`empiroar_storage::partition_columns::ALL`], which is the vocabulary the
    /// partition scanner and skip-manifest machinery share.
    pub fn new(table: PartitionedSchema) -> Result<Self, InvalidPartitionColumns> {
        if table.partition_columns().is_empty() {
            return Err(InvalidPartitionColumns::Empty);
        }
        for column in table.partition_columns() {
            if !partition_columns::ALL.contains(&column.as_str()) {
                return Err(InvalidPartitionColumns::NotCanonical {
                    column: column.clone(),
                });
            }
        }
        Ok(Self { table })
    }

    /// The partition columns in path order, which determines the directory
    /// hierarchy.
    pub fn partition_columns(&self) -> &[String] {
        self.table.partition_columns()
    }

    /// The in-file schema this config will write.
    pub fn file_schema(&self) -> &std::sync::Arc<Schema> {
        self.table.physical()
    }

    /// Error unless the file schema equals `canonical` or is an
    /// order-preserving subset of it, field for field.
    ///
    /// A reordered, retyped, or unknown field is a mismatch: parquet readers
    /// and the writer properties are pinned to the canonical declaration
    /// order and types.
    pub(crate) fn check_file_schema_within(
        &self,
        canonical: &Schema,
    ) -> Result<(), FileSchemaMismatch> {
        let configured = self.table.physical();
        if file_schema_is_ordered_subset(configured.fields(), canonical.fields()) {
            return Ok(());
        }
        Err(FileSchemaMismatch {
            configured: field_names(configured.fields()),
            canonical: field_names(canonical.fields()),
        })
    }

    /// Partition value for a record and configured column.
    ///
    /// A configured partition column that a record does not populate is a
    /// programming/config error: silently routing such rows into a
    /// `col=unknown` partition hides the misconfiguration and corrupts the
    /// layout, so this surfaces as an error at write time.
    fn build_segment<T: ArrowResultRecord>(
        record: &T,
        column: &str,
    ) -> Result<String, PartitionConfigError> {
        let value = record
            .partition_value(column)
            .ok_or_else(|| MissingPartitionValue {
                column: column.to_string(),
            })?;
        Ok(build_partition_segment(column, value)?)
    }

    /// Build the full partition path for a record under `root`.
    pub fn build_partition_path<T: ArrowResultRecord>(
        &self,
        root: &str,
        record: &T,
    ) -> Result<String, PartitionConfigError> {
        let mut parts = vec![root.trim_end_matches('/').to_string()];
        for column in self.partition_columns() {
            parts.push(Self::build_segment(record, column)?);
        }
        Ok(parts.join("/"))
    }

    /// Extract the partition key (relative Hive path) from a record.
    pub fn extract_partition_key<T: ArrowResultRecord>(
        &self,
        record: &T,
    ) -> Result<String, PartitionConfigError> {
        let columns = self.partition_columns();
        let mut parts = Vec::with_capacity(columns.len());
        for col in columns {
            parts.push(Self::build_segment(record, col)?);
        }
        Ok(parts.join("/"))
    }
}

fn field_names(fields: &[std::sync::Arc<Field>]) -> Vec<String> {
    fields.iter().map(|field| field.name().clone()).collect()
}

/// Two-pointer walk: every configured field must appear in `canonical`, in
/// order, with the same type and nullability. Extra canonical fields may sit
/// between configured ones.
fn file_schema_is_ordered_subset(
    configured: &[std::sync::Arc<Field>],
    canonical: &[std::sync::Arc<Field>],
) -> bool {
    let mut canonical_at = 0;
    for field in configured {
        let Some(found) = canonical[canonical_at..]
            .iter()
            .position(|candidate| candidate.name() == field.name())
        else {
            return false;
        };
        if canonical[canonical_at + found].as_ref() != field.as_ref() {
            return false;
        }
        canonical_at += found + 1;
    }
    true
}

/// The configured file schema is not an order-preserving subset of the
/// record type's canonical schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FileSchemaMismatch {
    configured: Vec<String>,
    canonical: Vec<String>,
}

impl std::fmt::Display for FileSchemaMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "partition config file schema is not an ordered subset of the record schema: config has {:?}, record type has {:?}",
            self.configured, self.canonical
        )
    }
}

impl std::error::Error for FileSchemaMismatch {}

/// A declared partition-column list this engine cannot write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidPartitionColumns {
    /// The table declares no partition columns at all.
    Empty,
    /// A declared column is outside [`empiroar_storage::partition_columns::ALL`].
    NotCanonical {
        /// The offending column name.
        column: String,
    },
}

impl std::fmt::Display for InvalidPartitionColumns {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "partitioned output needs at least one partition column"),
            Self::NotCanonical { column } => write!(
                f,
                "invalid partition column '{}'; valid columns are: {}",
                column,
                partition_columns::ALL.join(", ")
            ),
        }
    }
}

impl std::error::Error for InvalidPartitionColumns {}

/// A configured partition column that a record did not populate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingPartitionValue {
    /// The configured column whose value was absent.
    pub column: String,
}

impl std::fmt::Display for MissingPartitionValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "record is missing a value for configured partition column '{}'",
            self.column
        )
    }
}

impl std::error::Error for MissingPartitionValue {}

/// Failure to derive a valid Hive partition segment from a result record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PartitionConfigError {
    /// The record does not populate a configured partition column.
    MissingValue(MissingPartitionValue),
    /// The record's concrete value is not valid for a Hive partition segment.
    InvalidValue(PartitionValueError),
}

impl std::fmt::Display for PartitionConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingValue(error) => error.fmt(f),
            Self::InvalidValue(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for PartitionConfigError {}

impl From<MissingPartitionValue> for PartitionConfigError {
    fn from(error: MissingPartitionValue) -> Self {
        Self::MissingValue(error)
    }
}

impl From<PartitionValueError> for PartitionConfigError {
    fn from(error: PartitionValueError) -> Self {
        Self::InvalidValue(error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_record::TestRecord;

    use arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;

    #[test]
    fn canonical_columns_are_accepted_in_path_order() {
        let config = PartitionConfig::new(TestRecord::table(&[
            partition_columns::SAMPLE_SET_ID,
            partition_columns::CHROM,
        ]))
        .expect("both columns are canonical");

        assert_eq!(
            config.partition_columns(),
            [partition_columns::SAMPLE_SET_ID, partition_columns::CHROM],
            "path order is the declared order, not schema order"
        );
    }

    #[test]
    fn a_non_canonical_column_is_rejected_by_name() {
        // Declared on a schema of its own, since a column outside `ALL` cannot
        // appear in any real record type's schema.
        let logical = Arc::new(Schema::new(vec![
            Field::new("not_a_column", DataType::Utf8, false),
            Field::new("position", DataType::UInt32, false),
        ]));
        let table = PartitionedSchema::from_logical(logical, &["not_a_column"]).unwrap();

        assert_eq!(
            PartitionConfig::new(table).unwrap_err(),
            InvalidPartitionColumns::NotCanonical {
                column: "not_a_column".to_string()
            }
        );
    }

    /// An unpartitioned table cannot configure partitioned output. The
    /// single-file writers (`ld_clump`, the WGR caches, resource profile) are
    /// exactly this shape, which is why they use `write_parquet_table` instead.
    #[test]
    fn a_table_with_no_partition_columns_is_rejected() {
        let table = TestRecord::table(&[]);

        assert_eq!(
            PartitionConfig::new(table).unwrap_err(),
            InvalidPartitionColumns::Empty
        );
    }

    fn schema(fields: Vec<(&str, DataType, bool)>) -> Schema {
        Schema::new(
            fields
                .into_iter()
                .map(|(name, data_type, nullable)| Field::new(name, data_type, nullable))
                .collect::<Vec<_>>(),
        )
    }

    fn config_with_file(fields: Vec<(&str, DataType, bool)>) -> PartitionConfig {
        let physical = Arc::new(schema(fields));
        PartitionConfig::new(
            PartitionedSchema::from_file(physical, &[partition_columns::SAMPLE_SET_ID]).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn equal_file_schema_is_within() {
        let fields = vec![
            ("position", DataType::UInt32, false),
            ("p_value", DataType::Float64, false),
        ];
        let config = config_with_file(fields.clone());
        config
            .check_file_schema_within(&schema(fields))
            .expect("an equal file schema is within the canonical schema");
    }

    #[test]
    fn ordered_subset_is_within() {
        let config = config_with_file(vec![
            ("genetic_entity_id", DataType::Utf8, false),
            ("p_value", DataType::Float64, false),
        ]);
        config
            .check_file_schema_within(&schema(vec![
                ("genetic_entity_id", DataType::Utf8, false),
                ("position", DataType::UInt32, false),
                ("p_value", DataType::Float64, false),
            ]))
            .expect("an order-preserving subset is within");
    }

    #[test]
    fn reordered_subset_is_rejected() {
        let config = config_with_file(vec![
            ("p_value", DataType::Float64, false),
            ("genetic_entity_id", DataType::Utf8, false),
        ]);
        let err = config
            .check_file_schema_within(&schema(vec![
                ("genetic_entity_id", DataType::Utf8, false),
                ("p_value", DataType::Float64, false),
            ]))
            .expect_err("a reordered subset is not within");
        assert!(err.to_string().contains("p_value"), "{err}");
    }

    #[test]
    fn retyped_field_is_rejected() {
        let config = config_with_file(vec![("position", DataType::Int64, false)]);
        let err = config
            .check_file_schema_within(&schema(vec![("position", DataType::UInt32, false)]))
            .expect_err("a retyped field is not the same field");
        assert!(err.to_string().contains("position"), "{err}");
    }

    #[test]
    fn unknown_field_is_rejected() {
        let config = config_with_file(vec![("extra", DataType::Utf8, false)]);
        let err = config
            .check_file_schema_within(&schema(vec![("position", DataType::UInt32, false)]))
            .expect_err("an unknown field is not within");
        assert!(err.to_string().contains("extra"), "{err}");
    }

    #[test]
    fn partition_key_rejects_disallowed_value_characters() {
        let config =
            PartitionConfig::new(TestRecord::table(&[partition_columns::PHENOTYPE_ID])).unwrap();
        let record = TestRecord::new("invalid/value", "eur", "chr1", 1);

        let error = config.extract_partition_key(&record).unwrap_err();

        assert!(error.to_string().contains("invalid/value"));
    }
}
