//! Output split: Hive path columns versus columns that stay in the file.

use std::sync::Arc;

use arrow::datatypes::Schema;
use empiroar_parquet::PartitionedSchema;

use crate::error::FilterError;

/// The detected tree's logical schema plus the caller's partition subset.
#[derive(Debug, Clone)]
pub struct OutputLayout {
    table: PartitionedSchema,
}

impl OutputLayout {
    /// In-file schema with no partition columns of its own.
    ///
    /// The sink writes Hive keys the caller passes; they are not stripped from
    /// `physical`. Hail-filter uses this because its file schema is not the
    /// GWAS logical schema and its path columns are not GWAS fields.
    pub fn from_physical(physical: Arc<Schema>) -> Self {
        Self {
            table: PartitionedSchema::from_file(physical, &[])
                .expect("an empty partition list cannot collide with the file schema"),
        }
    }

    /// `partition_columns` is empty for a flat directory. Order is the path order.
    pub fn new(logical: Arc<Schema>, partition_columns: &[String]) -> Result<Self, FilterError> {
        let names: Vec<&str> = partition_columns.iter().map(String::as_str).collect();
        let table = PartitionedSchema::from_logical(logical, &names).map_err(|error| {
            FilterError::InvalidPartitionBy {
                message: error.to_string(),
            }
        })?;
        Ok(Self { table })
    }

    pub fn physical(&self) -> &Arc<Schema> {
        self.table.physical()
    }

    pub fn partition_columns(&self) -> &[String] {
        self.table.partition_columns()
    }
}
