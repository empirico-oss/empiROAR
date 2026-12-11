//! Minimal `ArrowResultRecord` used by the crate's own tests.
//!
//! Kept behind `#[cfg(test)]` so it never ships in the public surface: the
//! staging engine is generic, so the tests supply their own trivial record
//! type rather than depending on any domain crate.

use std::error::Error;
use std::sync::Arc;

use arrow::array::UInt32Builder;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use empiroar_parquet::PartitionedSchema;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;

use crate::record::ArrowResultRecord;

/// Trivial record: three partition dimensions plus a numeric `position` used
/// to assert ordering/row counts.
///
/// Models the production shape deliberately: the partition dimensions live in
/// the Hive path only, so the *file* schema is `position` alone. A fixture whose
/// file carried its own partition columns would contradict the invariant every
/// production record type now satisfies, and
/// [`StagingResultsRepository::new`](crate::StagingResultsRepository::new)
/// rejects a config whose table disagrees with `schema()`.
#[derive(Debug, Clone)]
pub struct TestRecord {
    pub phenotype_id: String,
    pub sample_set_id: String,
    pub chrom: String,
    pub position: u32,
}

impl TestRecord {
    pub fn new(phenotype_id: &str, sample_set_id: &str, chrom: &str, position: u32) -> Self {
        Self {
            phenotype_id: phenotype_id.to_string(),
            sample_set_id: sample_set_id.to_string(),
            chrom: chrom.to_string(),
            position,
        }
    }

    /// The table for this record type under a chosen partition set.
    ///
    /// `from_file` rather than `from_logical`: the partition values are never
    /// file columns here, so there is no logical row to strip them from. That
    /// also means `physical()` is `schema()` for *any* partition set, which is
    /// what lets one fixture record serve tests that partition two and three
    /// levels deep.
    pub fn table(partition_columns: &[&str]) -> PartitionedSchema {
        PartitionedSchema::from_file(Self::schema(), partition_columns)
            .expect("partition columns are never file columns for TestRecord")
    }
}

impl ArrowResultRecord for TestRecord {
    fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![Field::new(
            "position",
            DataType::UInt32,
            false,
        )]))
    }

    fn writer_props() -> WriterProperties {
        WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::try_new(1).unwrap()))
            .build()
    }

    fn populate_record_batch(
        records: &[Self],
        schema: &Schema,
    ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
        let mut position = UInt32Builder::new();
        for r in records {
            position.append_value(r.position);
        }

        Ok(RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![Arc::new(position.finish())],
        )?)
    }

    fn partition_value(&self, column: &str) -> Option<&str> {
        use empiroar_storage::partition_columns;
        match column {
            c if c == partition_columns::SAMPLE_SET_ID => Some(&self.sample_set_id),
            c if c == partition_columns::PHENOTYPE_ID => Some(&self.phenotype_id),
            c if c == partition_columns::CHROM => Some(&self.chrom),
            _ => None,
        }
    }
}
