//! Parquet output for projected PC scores.
//!
//! Projected scores reuse the PCA scores schema
//! (`sample_set_id, sample_id, PC1..PCk`) so reference and projected scores are
//! directly comparable / unionable. They are written under
//! `<output>/projected_scores/sample_set_id=<id>/part-*.parquet`. A small
//! `projection_qc` table records the reference/used variant counts for
//! provenance.

use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, StringArray, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;

use empiroar_storage::{StorageBackend, WriteMode};

use crate::entities::PcaError;
use crate::output::{make_pca_scores_schema, write_table};
use crate::projection::ProjectionResult;

/// Schema for the projection QC table.
///
/// `sample_set_id` lives only in the Hive partition path, not in-file.
pub fn make_projection_qc_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("n_reference_variants", DataType::UInt64, false),
        Field::new("n_variants_used", DataType::UInt64, false),
        Field::new("overlap_fraction", DataType::Float64, false),
    ]))
}

/// Build the projected scores `RecordBatch` (`n_query_samples` rows).
pub fn projected_scores_record_batch(result: &ProjectionResult) -> Result<RecordBatch, PcaError> {
    let k = result.k;
    let schema = make_pca_scores_schema(k);

    let mut columns: Vec<ArrayRef> = Vec::with_capacity(k + 1);
    columns.push(Arc::new(StringArray::from(result.sample_ids.clone())));
    for pc in 0..k {
        let col: Vec<f64> = result.scores.column(pc).to_vec();
        columns.push(Arc::new(Float64Array::from(col)));
    }
    RecordBatch::try_new(schema, columns)
        .map_err(|e| PcaError::ComputationError(format!("projected scores record batch: {e}")))
}

/// Build the projection QC `RecordBatch` (single row).
pub fn projection_qc_record_batch(result: &ProjectionResult) -> Result<RecordBatch, PcaError> {
    let schema = make_projection_qc_schema();
    let overlap = if result.n_reference_variants > 0 {
        result.n_variants_used as f64 / result.n_reference_variants as f64
    } else {
        0.0
    };
    let columns: Vec<ArrayRef> = vec![
        Arc::new(UInt64Array::from(vec![result.n_reference_variants as u64])),
        Arc::new(UInt64Array::from(vec![result.n_variants_used as u64])),
        Arc::new(Float64Array::from(vec![overlap])),
    ];
    RecordBatch::try_new(schema, columns)
        .map_err(|e| PcaError::ComputationError(format!("projection qc record batch: {e}")))
}

/// Write the projected scores and QC tables under `output_path`.
///
/// Each batch is built inside the closure, i.e. only after the write-mode
/// preflight has cleared that partition.
pub fn write_projection_result(
    result: &ProjectionResult,
    output_path: &str,
    sample_set_id: &str,
    write_mode: WriteMode,
    storage: &dyn StorageBackend,
) -> Result<(), PcaError> {
    let root = output_path.trim_end_matches('/');
    write_table(
        storage,
        root,
        "projected_scores",
        sample_set_id,
        write_mode,
        make_pca_scores_schema(result.k),
        || projected_scores_record_batch(result),
    )?;
    write_table(
        storage,
        root,
        "projection_qc",
        sample_set_id,
        write_mode,
        make_projection_qc_schema(),
        || projection_qc_record_batch(result),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::ProjectionResult;
    use empiroar_storage::InMemoryStorageBackend;
    use ndarray::array;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    fn sample_result() -> ProjectionResult {
        ProjectionResult {
            scores: array![[1.0, 2.0], [3.0, 4.0]],
            sample_ids: vec!["s1".to_string(), "s2".to_string()],
            k: 2,
            n_variants_used: 8,
            n_reference_variants: 10,
        }
    }

    /// Regression: neither projection table carries an in-file
    /// `sample_set_id` column (it lives only in the Hive partition path), so a
    /// naive Hive-partitioned read merges cleanly.
    #[test]
    fn projection_physical_schemas_drop_sample_set_id() {
        let storage = InMemoryStorageBackend::new();
        let result = sample_result();
        write_projection_result(&result, "/out", "EUR", WriteMode::Overwrite, &storage).unwrap();

        for kind in ["projected_scores", "projection_qc"] {
            let dir = format!("/out/{kind}/sample_set_id=EUR");
            let file = storage.join_path(&dir, "part-00000000.parquet");
            let bytes = storage.read_file(&file).unwrap();
            let schema = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes))
                .unwrap()
                .schema()
                .clone();
            assert!(
                schema.field_with_name("sample_set_id").is_err(),
                "{kind}: sample_set_id must not be an in-file column; schema: {schema:?}"
            );
        }
    }

    /// An `append-skip-existing` re-run must decide to skip *before* the
    /// projected-scores batch is materialized.
    ///
    /// The poison result below carries one more sample id than the scores matrix
    /// has rows, so building its batch fails. The test can only pass if the
    /// writer never builds it.
    #[test]
    fn skipped_tables_never_materialize_their_record_batch() {
        let storage = InMemoryStorageBackend::new();
        write_projection_result(
            &sample_result(),
            "/out",
            "EUR",
            WriteMode::Overwrite,
            &storage,
        )
        .unwrap();

        let mut poison = sample_result();
        poison.sample_ids.push("extra".to_string());
        assert!(
            projected_scores_record_batch(&poison).is_err(),
            "poison result must be unbuildable, or this test proves nothing"
        );

        write_projection_result(
            &poison,
            "/out",
            "EUR",
            WriteMode::AppendSkipExisting,
            &storage,
        )
        .expect("skip-existing must return before building any batch");
    }

    /// A `sample_set_id` that would corrupt the Hive partition layout is
    /// rejected by the writer before any file is created.
    #[test]
    fn write_projection_result_rejects_bad_sample_set_id() {
        let storage = InMemoryStorageBackend::new();
        let result = sample_result();
        let err =
            write_projection_result(&result, "/out", "bad/id", WriteMode::Overwrite, &storage)
                .expect_err("sample_set_id with '/' must be rejected");
        assert!(
            matches!(err, PcaError::InvalidInput(_)),
            "expected InvalidInput, got: {err:?}"
        );
    }
}
