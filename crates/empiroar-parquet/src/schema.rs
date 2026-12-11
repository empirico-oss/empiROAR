//! [`PartitionedSchema`] — the logical (row) schema, the declared partition
//! columns, and the in-file (physical) schema as one object.
//!
//! Hive-partitioned output splits a row across two places: the partition
//! columns live in the directory path, the rest live in the file. Today each
//! record type declares that split more than once — `wgr_physical_schema()`
//! hand-writes its two in-file fields alongside a five-field logical schema, so
//! adding a logical column silently misses the physical one, with no test and
//! no compile error to catch it. Declaring the split once, here, closes that.

use crate::error::SchemaError;
use arrow::array::{Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use empiroar_storage::partition_encoding::build_partition_segment_opt;
use std::sync::Arc;

/// A table's in-file schema plus the partition columns that live in its path.
///
/// Construct with [`PartitionedSchema::from_logical`] when the record type has a
/// full row schema that includes the partition columns (GWAS, meta, WGR), or
/// with [`PartitionedSchema::from_file`] when the partition value was never a
/// column at all — only a directory constant (PCA, GRM, projection). Forcing the
/// latter group to invent a logical schema purely so it can be stripped again
/// would be ceremony.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionedSchema {
    logical: Option<Arc<Schema>>,
    physical: Arc<Schema>,
    partition_columns: Vec<String>,
}

impl PartitionedSchema {
    /// Derive the in-file schema by removing `partition_columns` from `logical`.
    ///
    /// Validates at construction that every partition column exists in
    /// `logical`, that each is `Utf8` (Hive path segments are strings), and that
    /// at least one non-partition column remains. A typo'd or absent partition
    /// column errors here instead of silently stripping nothing.
    pub fn from_logical(
        logical: Arc<Schema>,
        partition_columns: &[&str],
    ) -> Result<Self, SchemaError> {
        for column in partition_columns {
            let field = logical.field_with_name(column).map_err(|_| {
                SchemaError::MissingPartitionColumn {
                    column: (*column).to_string(),
                }
            })?;
            if field.data_type() != &DataType::Utf8 {
                return Err(SchemaError::NonUtf8PartitionColumn {
                    column: (*column).to_string(),
                    data_type: field.data_type().to_string(),
                });
            }
        }

        let physical_fields: Vec<Arc<Field>> = logical
            .fields()
            .iter()
            .filter(|field| !partition_columns.contains(&field.name().as_str()))
            .cloned()
            .collect();
        if physical_fields.is_empty() {
            return Err(SchemaError::NoDataColumns);
        }

        Ok(Self {
            physical: Arc::new(Schema::new(physical_fields)),
            logical: Some(logical),
            partition_columns: owned(partition_columns),
        })
    }

    /// Declare an in-file schema that already excludes the partition columns.
    ///
    /// Validates that no partition column appears in `physical`, so a table
    /// cannot write a partition column both in its path and in its file.
    pub fn from_file(
        physical: Arc<Schema>,
        partition_columns: &[&str],
    ) -> Result<Self, SchemaError> {
        for column in partition_columns {
            if physical.field_with_name(column).is_ok() {
                return Err(SchemaError::PartitionColumnInFileSchema {
                    column: (*column).to_string(),
                });
            }
        }
        Ok(Self {
            logical: None,
            physical,
            partition_columns: owned(partition_columns),
        })
    }

    /// The full row schema, when the table has one.
    ///
    /// `None` for tables built with [`PartitionedSchema::from_file`], whose
    /// partition values were never columns.
    pub fn logical(&self) -> Option<&Arc<Schema>> {
        self.logical.as_ref()
    }

    /// The in-file schema: what a parquet file for this table actually contains.
    pub fn physical(&self) -> &Arc<Schema> {
        &self.physical
    }

    pub fn partition_columns(&self) -> &[String] {
        &self.partition_columns
    }

    /// Hive path segments for `values`, in the order given, joined with `/`.
    ///
    /// `None` values become the `__HIVE_DEFAULT_PARTITION__` sentinel. Values
    /// are validated by
    /// [`empiroar_storage::partition_encoding::build_partition_segment_opt`], so
    /// a value containing `/` or `=` is rejected rather than silently corrupting
    /// the layout.
    pub fn partition_path(&self, values: &[(&str, Option<&str>)]) -> Result<String, SchemaError> {
        self.check_partition_values(values)?;
        let mut segments = Vec::with_capacity(values.len());
        for (column, value) in values {
            segments.push(build_partition_segment_opt(column, *value)?);
        }
        Ok(segments.join("/"))
    }

    /// Error unless `values` names exactly this table's partition columns.
    ///
    /// Catches both a value supplied for an undeclared column and a declared
    /// column with no value — either of which would put the file somewhere a
    /// reader does not expect.
    pub fn check_partition_values(
        &self,
        values: &[(&str, Option<&str>)],
    ) -> Result<(), SchemaError> {
        let mut supplied: Vec<String> = values
            .iter()
            .map(|(column, _)| (*column).to_string())
            .collect();
        let mut declared = self.partition_columns.clone();
        supplied.sort();
        declared.sort();
        if supplied != declared {
            return Err(SchemaError::PartitionColumnSetMismatch {
                declared,
                supplied: values
                    .iter()
                    .map(|(column, _)| (*column).to_string())
                    .collect(),
            });
        }
        Ok(())
    }

    /// Project a logical batch down to [`Self::physical`], verifying each
    /// partition column is constant and equals its declared value first.
    ///
    /// Opt-in: no current write site needs it, because they all build physical
    /// batches directly. It exists for a caller that genuinely holds logical
    /// batches, and is never invoked by the writer — dropping a non-constant
    /// column would destroy data, so this errors instead.
    pub fn to_physical_batch(
        &self,
        batch: &RecordBatch,
        values: &[(&str, Option<&str>)],
    ) -> Result<RecordBatch, SchemaError> {
        self.check_partition_values(values)?;

        for (column, declared) in values {
            let index = batch.schema().index_of(column).map_err(|_| {
                SchemaError::MissingPartitionColumn {
                    column: (*column).to_string(),
                }
            })?;
            let array = batch.column(index);
            let strings = array
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| SchemaError::NonUtf8PartitionColumn {
                    column: (*column).to_string(),
                    data_type: array.data_type().to_string(),
                })?;
            for row in 0..strings.len() {
                let found = if strings.is_null(row) {
                    None
                } else {
                    Some(strings.value(row))
                };
                if found != *declared {
                    // A differing value is either drift against the declared
                    // partition or a batch spanning two partitions; both are
                    // reported the same way, since either would silently move
                    // rows.
                    return Err(if row == 0 {
                        SchemaError::PartitionValueMismatch {
                            column: (*column).to_string(),
                            declared: declared.unwrap_or("<null>").to_string(),
                            found: found.unwrap_or("<null>").to_string(),
                        }
                    } else {
                        SchemaError::NonConstantPartitionColumn {
                            column: (*column).to_string(),
                        }
                    });
                }
            }
        }

        let keep: Vec<usize> = batch
            .schema()
            .fields()
            .iter()
            .enumerate()
            .filter(|(_, field)| !self.partition_columns.contains(field.name()))
            .map(|(index, _)| index)
            .collect();
        let projected = batch
            .project(&keep)
            .map_err(|e| SchemaError::BatchSchemaMismatch {
                expected: format!("{:?}", self.physical.fields()),
                actual: format!("projection failed: {e}"),
            })?;
        if projected.schema() != self.physical {
            return Err(SchemaError::BatchSchemaMismatch {
                expected: format!("{:?}", self.physical.fields()),
                actual: format!("{:?}", projected.schema().fields()),
            });
        }
        Ok(projected)
    }
}

fn owned(columns: &[&str]) -> Vec<String> {
    columns.iter().map(|c| (*c).to_string()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Float64Array, StringArray};

    fn logical() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("sample_set_id", DataType::Utf8, false),
            Field::new("chrom", DataType::Utf8, false),
            Field::new("variant_id", DataType::Utf8, false),
            Field::new("beta", DataType::Float64, false),
        ]))
    }

    #[test]
    fn physical_is_logical_minus_partition_columns() {
        let table =
            PartitionedSchema::from_logical(logical(), &["sample_set_id", "chrom"]).unwrap();

        let names: Vec<&str> = table
            .physical()
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect();
        assert_eq!(names, vec!["variant_id", "beta"]);
        assert_eq!(table.partition_columns(), ["sample_set_id", "chrom"]);
        assert_eq!(table.logical().unwrap(), &logical());
    }

    #[test]
    fn physical_union_partition_columns_equals_logical() {
        // The invariant that closes the drift hole: nobody can add a logical
        // column that the physical schema misses.
        let table =
            PartitionedSchema::from_logical(logical(), &["sample_set_id", "chrom"]).unwrap();

        let mut recombined: Vec<String> = table
            .physical()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        recombined.extend(table.partition_columns().iter().cloned());
        recombined.sort();
        let mut expected: Vec<String> = logical()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        expected.sort();
        assert_eq!(recombined, expected);
    }

    #[test]
    fn rejects_partition_column_absent_from_logical_schema() {
        let err = PartitionedSchema::from_logical(logical(), &["sampleset_id"]).unwrap_err();
        assert_eq!(
            err,
            SchemaError::MissingPartitionColumn {
                column: "sampleset_id".to_string()
            }
        );
    }

    #[test]
    fn rejects_non_utf8_partition_column() {
        let err = PartitionedSchema::from_logical(logical(), &["beta"]).unwrap_err();
        assert!(matches!(err, SchemaError::NonUtf8PartitionColumn { .. }));
    }

    #[test]
    fn rejects_stripping_every_column() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "sample_set_id",
            DataType::Utf8,
            false,
        )]));
        assert_eq!(
            PartitionedSchema::from_logical(schema, &["sample_set_id"]).unwrap_err(),
            SchemaError::NoDataColumns
        );
    }

    #[test]
    fn from_file_rejects_partition_column_in_the_file_schema() {
        let err = PartitionedSchema::from_file(logical(), &["sample_set_id"]).unwrap_err();
        assert_eq!(
            err,
            SchemaError::PartitionColumnInFileSchema {
                column: "sample_set_id".to_string()
            }
        );
    }

    #[test]
    fn physical_preserves_declaration_order_for_interleaved_partition_columns() {
        // `make_wgr_schema()`'s shape: the partition columns are not a leading
        // or trailing run, they are interleaved with the data columns. A
        // derivation that concatenated "data fields" and "path fields" would
        // reorder the file, changing the parquet layout silently. Filtering in
        // place cannot.
        let interleaved = Arc::new(Schema::new(vec![
            Field::new("sample_set_id", DataType::Utf8, false),
            Field::new("sample_id", DataType::Utf8, false),
            Field::new("phenotype_id", DataType::Utf8, false),
            Field::new("chrom", DataType::Utf8, false),
            Field::new("loco_offset", DataType::Float64, false),
            Field::new("trait_type", DataType::Utf8, true),
        ]));
        let table = PartitionedSchema::from_logical(
            interleaved.clone(),
            &["sample_set_id", "phenotype_id", "chrom"],
        )
        .unwrap();

        assert_eq!(
            table
                .physical()
                .fields()
                .iter()
                .map(|f| f.name().as_str())
                .collect::<Vec<_>>(),
            vec!["sample_id", "loco_offset", "trait_type"],
            "in-file columns keep their relative order from the logical schema"
        );
        assert_eq!(
            table.logical().unwrap(),
            &interleaved,
            "the logical schema is stored verbatim, not rebuilt"
        );
    }

    #[test]
    fn from_file_without_partition_columns_is_the_schema_verbatim() {
        // The unpartitioned single-file sites (WGR caches, ld_clump, resource
        // profile) construct this way; there is no partition directory at all.
        let schema = Arc::new(Schema::new(vec![
            Field::new("timestamp", DataType::Int64, false),
            Field::new("cpu_percent", DataType::Float64, false),
        ]));
        let table = PartitionedSchema::from_file(schema.clone(), &[]).unwrap();

        assert_eq!(table.physical(), &schema);
        assert!(table.logical().is_none());
        assert!(table.partition_columns().is_empty());
        assert_eq!(table.partition_path(&[]).unwrap(), "");
    }

    #[test]
    fn from_file_has_no_logical_schema() {
        let physical = Arc::new(Schema::new(vec![Field::new(
            "sample_id",
            DataType::Utf8,
            false,
        )]));
        let table = PartitionedSchema::from_file(physical.clone(), &["sample_set_id"]).unwrap();
        assert!(table.logical().is_none());
        assert_eq!(table.physical(), &physical);
    }

    #[test]
    fn partition_path_encodes_values_in_the_order_given() {
        let table =
            PartitionedSchema::from_logical(logical(), &["sample_set_id", "chrom"]).unwrap();
        let path = table
            .partition_path(&[("sample_set_id", Some("EUR")), ("chrom", Some("1"))])
            .unwrap();
        assert_eq!(path, "sample_set_id=EUR/chrom=1");
    }

    #[test]
    fn partition_path_uses_the_hive_null_sentinel() {
        let table = PartitionedSchema::from_logical(logical(), &["chrom"]).unwrap();
        let path = table.partition_path(&[("chrom", None)]).unwrap();
        assert_eq!(path, "chrom=__HIVE_DEFAULT_PARTITION__");
    }

    #[test]
    fn partition_path_rejects_an_illegal_value() {
        let table = PartitionedSchema::from_logical(logical(), &["chrom"]).unwrap();
        let err = table.partition_path(&[("chrom", Some("a/b"))]).unwrap_err();
        assert!(matches!(err, SchemaError::InvalidPartitionValue(_)));
    }

    #[test]
    fn partition_values_must_name_exactly_the_declared_columns() {
        let table =
            PartitionedSchema::from_logical(logical(), &["sample_set_id", "chrom"]).unwrap();

        // Misspelled column.
        assert!(matches!(
            table
                .check_partition_values(&[("sampleset_id", Some("EUR")), ("chrom", Some("1"))])
                .unwrap_err(),
            SchemaError::PartitionColumnSetMismatch { .. }
        ));
        // Declared column with no value.
        assert!(matches!(
            table
                .check_partition_values(&[("sample_set_id", Some("EUR"))])
                .unwrap_err(),
            SchemaError::PartitionColumnSetMismatch { .. }
        ));
        // Order is free.
        table
            .check_partition_values(&[("chrom", Some("1")), ("sample_set_id", Some("EUR"))])
            .unwrap();
    }

    fn logical_batch(chroms: Vec<&str>) -> RecordBatch {
        let rows = chroms.len();
        RecordBatch::try_new(
            logical(),
            vec![
                Arc::new(StringArray::from(vec!["EUR"; rows])),
                Arc::new(StringArray::from(chroms)),
                Arc::new(StringArray::from(vec!["v1"; rows])),
                Arc::new(Float64Array::from(vec![0.5; rows])),
            ],
        )
        .unwrap()
    }

    #[test]
    fn to_physical_batch_drops_verified_partition_columns() {
        let table =
            PartitionedSchema::from_logical(logical(), &["sample_set_id", "chrom"]).unwrap();
        let batch = logical_batch(vec!["1", "1"]);

        let physical = table
            .to_physical_batch(
                &batch,
                &[("sample_set_id", Some("EUR")), ("chrom", Some("1"))],
            )
            .unwrap();

        assert_eq!(&physical.schema(), table.physical());
        assert_eq!(physical.num_rows(), 2);
    }

    #[test]
    fn to_physical_batch_rejects_a_non_constant_partition_column() {
        let table = PartitionedSchema::from_logical(logical(), &["chrom"]).unwrap();
        let batch = logical_batch(vec!["1", "2"]);

        let err = table
            .to_physical_batch(&batch, &[("chrom", Some("1"))])
            .unwrap_err();
        assert_eq!(
            err,
            SchemaError::NonConstantPartitionColumn {
                column: "chrom".to_string()
            }
        );
    }

    #[test]
    fn to_physical_batch_rejects_a_value_disagreeing_with_the_partition() {
        let table = PartitionedSchema::from_logical(logical(), &["chrom"]).unwrap();
        let batch = logical_batch(vec!["2", "2"]);

        let err = table
            .to_physical_batch(&batch, &[("chrom", Some("1"))])
            .unwrap_err();
        assert_eq!(
            err,
            SchemaError::PartitionValueMismatch {
                column: "chrom".to_string(),
                declared: "1".to_string(),
                found: "2".to_string(),
            }
        );
    }
}
