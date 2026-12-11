//! Repository and record traits for partitioned result sinks.
//!
//! These traits are the seam that keeps the staging/consolidation engine
//! record-type agnostic. A concrete result type (GWAS `AssociationResult`,
//! meta `MetaResult`, pheno-assoc `PhenoAssocResult`, ...) implements
//! [`ArrowResultRecord`]; the engine materializes batches and derives
//! partition keys purely through the trait.

use std::error::Error;
use std::sync::Arc;

use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use parquet::file::properties::WriterProperties;

/// Repository sink for batched writes of a record type `T`.
///
/// Generic over the record type so the same staging+compaction engine works
/// for any result kind. Implementors buffer, partition, and manage any thread
/// coordination required to deliver records to durable storage.
pub trait ResultsRepository<T>: Send + Sync {
    /// Store a batch of records. Empty slices are a no-op.
    fn store_batch(&self, results: &[T]) -> Result<(), Box<dyn Error>>;

    /// Per-partition publication hook.
    ///
    /// Called once every record of `partition_key` (the partition's relative
    /// Hive path) has been passed to [`Self::store_batch`]. A repository that
    /// publishes partitions individually makes this one durable here, so a
    /// later abort or cancel keeps it; storing into it afterwards is an
    /// error. The default does nothing and leaves the partition to
    /// `finalize`.
    fn on_partition_complete(&self, _partition_key: &str) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    /// Whether [`Self::on_partition_complete`] seals the partition, so a
    /// later store into it is refused. A producer that could return to a
    /// partition it completed must not do so against a repository that
    /// seals. The default is `false`.
    fn seals_partitions(&self) -> bool {
        false
    }

    /// Finalize storage (flush buffers, join threads, release resources).
    fn finalize(&self) -> Result<(), Box<dyn Error>>;

    /// Abandon pending work without publishing a partial result.
    fn abort(&self) -> Result<(), Box<dyn Error>> {
        Ok(())
    }
}

/// A shared repository forwards every call to the repository it shares, so
/// handing out an `Arc` of a sink cannot drop a lifecycle call.
impl<T, R: ResultsRepository<T> + ?Sized> ResultsRepository<T> for Arc<R> {
    fn store_batch(&self, results: &[T]) -> Result<(), Box<dyn Error>> {
        (**self).store_batch(results)
    }

    fn on_partition_complete(&self, partition_key: &str) -> Result<(), Box<dyn Error>> {
        (**self).on_partition_complete(partition_key)
    }

    fn seals_partitions(&self) -> bool {
        (**self).seals_partitions()
    }

    fn finalize(&self) -> Result<(), Box<dyn Error>> {
        (**self).finalize()
    }

    fn abort(&self) -> Result<(), Box<dyn Error>> {
        (**self).abort()
    }
}

/// A record type that knows how to describe its Arrow schema, writer
/// properties, partition columns, and how to convert a slice of records into
/// an Arrow [`RecordBatch`].
///
/// Intentionally minimal so the same partitioned-staging engine works for any
/// record kind.
pub trait ArrowResultRecord: Send + Sync {
    /// Whether [`StagingResultsRepository`](crate::StagingResultsRepository) may
    /// be constructed with a file schema that is a proper ordered subset of
    /// [`schema`](Self::schema).
    ///
    /// Default `false`. An implementor that ignores the passed schema and emits
    /// a fixed column vector must leave this unset: a subset config would then
    /// fail `RecordBatch::try_new` on the writer thread, and that failure fails
    /// the run. `AssociationResult` is the implementor that builds by column
    /// name and opts in.
    const SUPPORTS_COLUMN_SUBSET: bool = false;

    /// Canonical Arrow schema for this record type.
    fn schema() -> Arc<Schema>
    where
        Self: Sized;

    /// Default Parquet writer properties (compression, encoding hints).
    fn writer_props() -> WriterProperties
    where
        Self: Sized;

    /// Materialize a slice of records into an Arrow [`RecordBatch`].
    ///
    /// `schema` is the configured in-file schema: either
    /// [`schema`](Self::schema) or, when [`SUPPORTS_COLUMN_SUBSET`](Self::SUPPORTS_COLUMN_SUBSET)
    /// is `true`, an order-preserving subset of it. It is passed in so the
    /// caller and the implementation share one instance instead of rebuilding
    /// it per batch. Only `AssociationResult` opts in; the other implementors
    /// emit a fixed-order column vector and are configured only with their
    /// full table.
    ///
    /// Implementations may reject an empty slice. Conformance to the schema is
    /// pinned per implementor by [`verify_schema_alignment`].
    fn populate_record_batch(
        records: &[Self],
        schema: &Schema,
    ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>>
    where
        Self: Sized;

    /// Value of the named partition column for a single record, or `None` if
    /// the record does not contribute to that column.
    fn partition_value(&self, column: &str) -> Option<&str>;
}

/// Conformance check for one [`ArrowResultRecord`] implementor: materializing
/// `records` against [`ArrowResultRecord::schema`] must yield a batch with that
/// exact schema and one row per record.
///
/// Worth pinning because the failure mode is silent in the places it is not.
/// Every write path hands `batch.schema()` — not the declared schema — to the
/// parquet writer, and [`StagingResultsRepository`](crate::StagingResultsRepository)
/// *tolerates* drift by casting columns to the target schema at compaction
/// time. So a column added to `schema()` and forgotten in the builder shows up
/// as a runtime error deep in a write, or as a cast, rather than as a
/// compile error. This is the check the Python-side
/// `test_schema_alignment.py` has always had and the Rust side did not.
///
/// It is a crate function rather than a test helper because the implementors
/// live in `empiroar-gwas` and `empiroar-pheno-analysis`, above this crate:
/// each owning crate calls this from its own tests over a representative
/// record.
///
/// `records` must be non-empty — one representative record is enough, and some
/// implementors (`MetaResult`, `AssociationResult`) reject an empty slice by
/// contract.
pub fn verify_schema_alignment<T>(records: &[T]) -> Result<(), Box<dyn Error + Send + Sync>>
where
    T: ArrowResultRecord + Sized,
{
    if records.is_empty() {
        return Err("verify_schema_alignment needs at least one record".into());
    }

    let declared = T::schema();
    let batch = T::populate_record_batch(records, &declared)?;
    let produced = batch.schema();

    let declared_names: Vec<&str> = declared
        .fields()
        .iter()
        .map(|f| f.name().as_str())
        .collect();
    let produced_names: Vec<&str> = produced
        .fields()
        .iter()
        .map(|f| f.name().as_str())
        .collect();
    if produced_names != declared_names {
        return Err(format!(
            "materialized columns do not match the declared schema\n  declared: {declared_names:?}\n  produced: {produced_names:?}"
        )
        .into());
    }

    for (want, got) in declared.fields().iter().zip(produced.fields()) {
        if want != got {
            return Err(format!(
                "column `{}` does not match the declared schema: declared {:?} (nullable {}), produced {:?} (nullable {})",
                want.name(),
                want.data_type(),
                want.is_nullable(),
                got.data_type(),
                got.is_nullable(),
            )
            .into());
        }
    }

    if batch.num_rows() != records.len() {
        return Err(format!(
            "materialized {} rows from {} records",
            batch.num_rows(),
            records.len()
        )
        .into());
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_record::TestRecord;

    use arrow::array::{StringBuilder, UInt32Builder};
    use arrow::datatypes::{DataType, Field};
    use parquet::file::properties::WriterProperties;

    /// Counts every lifecycle call it receives.
    #[derive(Default)]
    struct CallCounts(std::sync::Mutex<Vec<&'static str>>);

    impl ResultsRepository<TestRecord> for CallCounts {
        fn store_batch(&self, _: &[TestRecord]) -> Result<(), Box<dyn Error>> {
            self.0.lock().unwrap().push("store_batch");
            Ok(())
        }

        fn on_partition_complete(&self, _: &str) -> Result<(), Box<dyn Error>> {
            self.0.lock().unwrap().push("on_partition_complete");
            Ok(())
        }

        fn seals_partitions(&self) -> bool {
            self.0.lock().unwrap().push("seals_partitions");
            true
        }

        fn finalize(&self) -> Result<(), Box<dyn Error>> {
            self.0.lock().unwrap().push("finalize");
            Ok(())
        }

        fn abort(&self) -> Result<(), Box<dyn Error>> {
            self.0.lock().unwrap().push("abort");
            Ok(())
        }
    }

    /// A shared handle forwards every method, including the ones with a
    /// default that a hand-written decorator could silently keep.
    #[test]
    fn a_shared_repository_forwards_every_call() {
        let inner = Arc::new(CallCounts::default());
        let shared: Box<dyn ResultsRepository<TestRecord>> = Box::new(Arc::clone(&inner));
        shared
            .store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 1)])
            .unwrap();
        shared
            .on_partition_complete("sample_set_id=eur/phenotype_id=pheno1/chrom=chr1")
            .unwrap();
        assert!(shared.seals_partitions());
        shared.finalize().unwrap();
        shared.abort().unwrap();
        assert_eq!(
            *inner.0.lock().unwrap(),
            [
                "store_batch",
                "on_partition_complete",
                "seals_partitions",
                "finalize",
                "abort"
            ]
        );
    }

    #[test]
    fn test_record_batch_matches_its_declared_schema() {
        verify_schema_alignment(&[TestRecord::new("pheno1", "eur", "chr1", 1)])
            .expect("TestRecord must materialize its declared schema");
    }

    #[test]
    fn empty_records_are_rejected() {
        let err = verify_schema_alignment::<TestRecord>(&[])
            .expect_err("an empty slice cannot verify anything");
        assert!(err.to_string().contains("at least one record"), "{err}");
    }

    /// A record type whose builder omits a declared column. Proves the check is
    /// not vacuous: without it, this drift surfaces only at write time.
    struct DropsAColumn;

    impl ArrowResultRecord for DropsAColumn {
        fn schema() -> Arc<Schema> {
            Arc::new(Schema::new(vec![
                Field::new("kept", DataType::Utf8, false),
                Field::new("dropped", DataType::UInt32, false),
            ]))
        }

        fn writer_props() -> WriterProperties {
            WriterProperties::builder().build()
        }

        fn populate_record_batch(
            records: &[Self],
            _schema: &Schema,
        ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
            let mut kept = StringBuilder::new();
            for _ in records {
                kept.append_value("x");
            }
            Ok(RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new("kept", DataType::Utf8, false)])),
                vec![Arc::new(kept.finish())],
            )?)
        }

        fn partition_value(&self, _column: &str) -> Option<&str> {
            None
        }
    }

    #[test]
    fn a_dropped_column_is_reported_by_name() {
        let err = verify_schema_alignment(&[DropsAColumn])
            .expect_err("a batch missing a declared column must not verify");
        let msg = err.to_string();
        assert!(
            msg.contains("dropped"),
            "error should name the columns: {msg}"
        );
    }

    /// A record type whose builder retypes a declared column.
    struct RetypesAColumn;

    impl ArrowResultRecord for RetypesAColumn {
        fn schema() -> Arc<Schema> {
            Arc::new(Schema::new(vec![Field::new(
                "count",
                DataType::UInt32,
                false,
            )]))
        }

        fn writer_props() -> WriterProperties {
            WriterProperties::builder().build()
        }

        fn populate_record_batch(
            records: &[Self],
            _schema: &Schema,
        ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
            let mut count = StringBuilder::new();
            for _ in records {
                count.append_value("1");
            }
            Ok(RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new(
                    "count",
                    DataType::Utf8,
                    false,
                )])),
                vec![Arc::new(count.finish())],
            )?)
        }

        fn partition_value(&self, _column: &str) -> Option<&str> {
            None
        }
    }

    #[test]
    fn a_retyped_column_is_reported_with_both_types() {
        let err = verify_schema_alignment(&[RetypesAColumn])
            .expect_err("a batch whose column type drifted must not verify");
        let msg = err.to_string();
        assert!(msg.contains("count"), "error should name the column: {msg}");
        assert!(
            msg.contains("UInt32") && msg.contains("Utf8"),
            "error should report both types: {msg}"
        );
    }

    /// A record type that materializes fewer rows than it was given.
    struct DropsARow;

    impl ArrowResultRecord for DropsARow {
        fn schema() -> Arc<Schema> {
            Arc::new(Schema::new(vec![Field::new(
                "position",
                DataType::UInt32,
                false,
            )]))
        }

        fn writer_props() -> WriterProperties {
            WriterProperties::builder().build()
        }

        fn populate_record_batch(
            records: &[Self],
            schema: &Schema,
        ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
            let mut position = UInt32Builder::new();
            for _ in records.iter().skip(1) {
                position.append_value(1);
            }
            Ok(RecordBatch::try_new(
                Arc::new(schema.clone()),
                vec![Arc::new(position.finish())],
            )?)
        }

        fn partition_value(&self, _column: &str) -> Option<&str> {
            None
        }
    }

    #[test]
    fn a_dropped_row_is_reported() {
        let err = verify_schema_alignment(&[DropsARow, DropsARow])
            .expect_err("a batch shorter than its input must not verify");
        assert!(
            err.to_string()
                .contains("materialized 1 rows from 2 records"),
            "{err}"
        );
    }
}
