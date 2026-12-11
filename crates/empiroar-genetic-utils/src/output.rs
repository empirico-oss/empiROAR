//! Parquet output: scores, eigenvalues, and (optional) loadings.
//!
//! Each table is written under `<output>/<kind>/sample_set_id=<id>/` so the
//! three result kinds stay separate but share the `sample_set_id` partition
//! convention used elsewhere in empiroar. Write-mode preflight and parquet
//! encoding come from the shared writer in `empiroar-parquet`.

use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, StringArray, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use empiroar_storage::{StorageBackend, WriteMode};
use ndarray::Array2;

use crate::entities::{PcaError, PcaResult};

/// Schema for the PC scores table: `sample_id, PC1..PCk`.
///
/// `sample_set_id` is **not** an in-file column: it is encoded only in the Hive
/// partition path (`.../sample_set_id=<id>/`) and reconstructed by readers from
/// the directory layout.
pub fn make_pca_scores_schema(k: usize) -> Arc<Schema> {
    let mut fields = vec![Field::new("sample_id", DataType::Utf8, false)];
    for pc in 1..=k {
        fields.push(Field::new(format!("PC{pc}"), DataType::Float64, false));
    }
    Arc::new(Schema::new(fields))
}

/// Schema for the eigenvalues table: `pc_index, eigenvalue`.
///
/// `sample_set_id` lives only in the Hive partition path, not in-file.
pub fn make_pca_eigenvalues_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("pc_index", DataType::UInt32, false),
        Field::new("eigenvalue", DataType::Float64, false),
    ]))
}

/// Schema for the loadings table: `variant_id, PC1..PCk, af`.
///
/// The trailing `af` column is the reference allele frequency for each variant,
/// persisted so PC projection can apply the reference center/scale without
/// re-streaming the reference dataset. It is appended last so readers that
/// select `PC*` by name are unaffected.
///
/// `sample_set_id` lives only in the Hive partition path, not in-file.
pub fn make_pca_loadings_schema(k: usize) -> Arc<Schema> {
    let mut fields = vec![Field::new("variant_id", DataType::Utf8, false)];
    for pc in 1..=k {
        fields.push(Field::new(format!("PC{pc}"), DataType::Float64, false));
    }
    fields.push(Field::new("af", DataType::Float64, false));
    Arc::new(Schema::new(fields))
}

/// Build the scores `RecordBatch` (`n_samples` rows).
pub fn scores_record_batch(result: &PcaResult) -> Result<RecordBatch, PcaError> {
    let k = result.scores.ncols();
    let schema = make_pca_scores_schema(k);

    let mut columns: Vec<ArrayRef> = Vec::with_capacity(k + 1);
    columns.push(Arc::new(StringArray::from(result.sample_ids.clone())));
    for pc in 0..k {
        let col: Vec<f64> = result.scores.column(pc).to_vec();
        columns.push(Arc::new(Float64Array::from(col)));
    }
    RecordBatch::try_new(schema, columns)
        .map_err(|e| PcaError::ComputationError(format!("scores record batch: {e}")))
}

/// Build the eigenvalues `RecordBatch` (`k` rows, 1-based `pc_index`).
pub fn eigenvalues_record_batch(result: &PcaResult) -> Result<RecordBatch, PcaError> {
    let k = result.eigenvalues.len();
    let schema = make_pca_eigenvalues_schema();
    let columns: Vec<ArrayRef> = vec![
        Arc::new(UInt32Array::from((1..=k as u32).collect::<Vec<u32>>())),
        Arc::new(Float64Array::from(result.eigenvalues.to_vec())),
    ];
    RecordBatch::try_new(schema, columns)
        .map_err(|e| PcaError::ComputationError(format!("eigenvalues record batch: {e}")))
}

/// The three arrays a loadings table needs, present only when loadings were
/// computed.
///
/// One place decides whether a result has loadings, so the writer's "is there a
/// loadings table at all?" question and the batch builder cannot drift.
fn loadings_parts(result: &PcaResult) -> Option<(&Array2<f64>, &[String], &[f64])> {
    match (&result.loadings, &result.variant_ids, &result.loadings_af) {
        (Some(loadings), Some(variant_ids), Some(af)) => Some((loadings, variant_ids, af)),
        _ => None,
    }
}

fn loadings_batch(
    (loadings, variant_ids, af): (&Array2<f64>, &[String], &[f64]),
) -> Result<RecordBatch, PcaError> {
    let k = loadings.ncols();
    let schema = make_pca_loadings_schema(k);

    let mut columns: Vec<ArrayRef> = Vec::with_capacity(k + 2);
    columns.push(Arc::new(StringArray::from(variant_ids.to_vec())));
    for pc in 0..k {
        let col: Vec<f64> = loadings.column(pc).to_vec();
        columns.push(Arc::new(Float64Array::from(col)));
    }
    columns.push(Arc::new(Float64Array::from(af.to_vec())));
    RecordBatch::try_new(schema, columns)
        .map_err(|e| PcaError::ComputationError(format!("loadings record batch: {e}")))
}

/// Write all result tables to `<output>/<kind>/sample_set_id=<id>/`.
///
/// Each table's batch is built inside the closure, i.e. only after the
/// write-mode preflight has cleared that partition.
pub fn write_pca_result(
    result: &PcaResult,
    output_path: &str,
    sample_set_id: &str,
    write_mode: WriteMode,
    storage: &dyn StorageBackend,
) -> Result<(), PcaError> {
    let root = output_path.trim_end_matches('/');

    write_table(
        storage,
        root,
        "scores",
        sample_set_id,
        write_mode,
        make_pca_scores_schema(result.scores.ncols()),
        || scores_record_batch(result),
    )?;
    write_table(
        storage,
        root,
        "eigenvalues",
        sample_set_id,
        write_mode,
        make_pca_eigenvalues_schema(),
        || eigenvalues_record_batch(result),
    )?;
    // Absent loadings write no table at all, so the preflight must not run
    // either: an `overwrite` re-run would otherwise clear a loadings partition
    // it never replaces.
    if let Some(parts @ (loadings, _, _)) = loadings_parts(result) {
        write_table(
            storage,
            root,
            "loadings",
            sample_set_id,
            write_mode,
            make_pca_loadings_schema(loadings.ncols()),
            || loadings_batch(parts),
        )?;
    }
    Ok(())
}

/// Write one table via the shared parquet writer, mapping its error onto
/// [`PcaError`] so this crate's public error type is unchanged.
///
/// `build` runs only when the write-mode preflight clears the partition, so a
/// skipped partition costs a directory stat instead of a materialized batch.
/// `file_schema` must therefore be derivable without the batch.
///
/// An invalid `sample_set_id` stays `InvalidInput` (caller's fault); everything
/// else — storage, encoding, write-mode conflict — is `Io`.
pub(crate) fn write_table(
    storage: &dyn StorageBackend,
    root: &str,
    kind: &str,
    sample_set_id: &str,
    write_mode: WriteMode,
    file_schema: Arc<Schema>,
    build: impl FnOnce() -> Result<RecordBatch, PcaError>,
) -> Result<(), PcaError> {
    let prepared = crate::parquet_output::prepare_sample_set_table(
        storage,
        root,
        kind,
        sample_set_id,
        write_mode,
        file_schema,
    )
    .map_err(|e| map_write_error(sample_set_id, e))?;
    let Some(prepared) = prepared else {
        return Ok(());
    };

    crate::parquet_output::write_prepared_sample_set_table(
        storage,
        prepared,
        &build()?,
        &empiroar_parquet::ParquetWriteOptions::default(),
    )
    .map(|_| ())
    .map_err(|e| map_write_error(sample_set_id, e))
}

fn map_write_error(sample_set_id: &str, e: empiroar_parquet::ParquetWriteError) -> PcaError {
    if e.is_invalid_partition_value() {
        PcaError::InvalidInput(format!("invalid sample_set_id '{sample_set_id}': {e}"))
    } else {
        PcaError::Io(e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array1};

    fn sample_result(with_loadings: bool) -> PcaResult {
        let scores = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let loadings = if with_loadings {
            Some(array![[0.1, 0.2], [0.3, 0.4]])
        } else {
            None
        };
        let variant_ids = if with_loadings {
            Some(vec!["v1".to_string(), "v2".to_string()])
        } else {
            None
        };
        let loadings_af = if with_loadings {
            Some(vec![0.25, 0.4])
        } else {
            None
        };
        PcaResult {
            eigenvalues: Array1::from(vec![9.0, 4.0]),
            scores,
            loadings,
            sample_ids: vec!["s1".to_string(), "s2".to_string(), "s3".to_string()],
            variant_ids,
            loadings_af,
            n_variants_used: 2,
        }
    }

    /// Build the loadings `RecordBatch` (`n_variants_used` rows). Returns `None`
    /// when the result carries no loadings.
    pub fn loadings_record_batch(result: &PcaResult) -> Result<Option<RecordBatch>, PcaError> {
        loadings_parts(result).map(loadings_batch).transpose()
    }

    #[test]
    fn record_batches_align_with_their_schemas() {
        let result = sample_result(true);

        let scores = scores_record_batch(&result).unwrap();
        assert_eq!(scores.num_columns(), 1 + 2); // sample_id, PC1, PC2
        assert_eq!(scores.num_rows(), 3);
        assert_eq!(scores.schema(), make_pca_scores_schema(2));

        let eig = eigenvalues_record_batch(&result).unwrap();
        assert_eq!(eig.num_rows(), 2);
        assert_eq!(eig.schema(), make_pca_eigenvalues_schema());

        let loadings = loadings_record_batch(&result).unwrap().unwrap();
        assert_eq!(loadings.num_columns(), 1 + 2 + 1); // variant_id, PC1, PC2, af
        assert_eq!(loadings.num_rows(), 2);
        assert_eq!(loadings.schema(), make_pca_loadings_schema(2));
    }

    #[test]
    fn loadings_batch_absent_when_not_computed() {
        let result = sample_result(false);
        assert!(loadings_record_batch(&result).unwrap().is_none());
    }

    /// Regression: none of the three written PCA parquet tables carries an
    /// in-file `sample_set_id` column (it lives only in the Hive partition
    /// path), so a naive Hive-partitioned read merges cleanly.
    #[test]
    fn pca_physical_schemas_drop_sample_set_id() {
        use empiroar_storage::InMemoryStorageBackend;
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

        let storage = InMemoryStorageBackend::new();
        let result = sample_result(true);
        write_pca_result(&result, "/out", "EUR", WriteMode::Overwrite, &storage).unwrap();

        for kind in ["scores", "eigenvalues", "loadings"] {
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

    /// An `append-skip-existing` re-run must decide to skip *before* each table's
    /// batch is materialized (loadings are `n_variants × k` f64 copies).
    ///
    /// The poison result below carries one more sample id than the scores matrix
    /// has rows, so building the scores batch fails with `ComputationError`. The
    /// test can only pass if the writer never builds it.
    #[test]
    fn skipped_tables_never_materialize_their_record_batch() {
        use empiroar_storage::InMemoryStorageBackend;

        let storage = InMemoryStorageBackend::new();
        write_pca_result(
            &sample_result(true),
            "/out",
            "EUR",
            WriteMode::Overwrite,
            &storage,
        )
        .unwrap();

        let mut poison = sample_result(true);
        poison.sample_ids.push("extra".to_string());
        assert!(
            scores_record_batch(&poison).is_err(),
            "poison result must be unbuildable, or this test proves nothing"
        );

        write_pca_result(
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
    fn write_pca_result_rejects_bad_sample_set_id() {
        use empiroar_storage::InMemoryStorageBackend;

        let storage = InMemoryStorageBackend::new();
        let result = sample_result(true);
        let err = write_pca_result(&result, "/out", "a=b", WriteMode::Overwrite, &storage)
            .expect_err("sample_set_id with '=' must be rejected");
        assert!(
            matches!(err, PcaError::InvalidInput(_)),
            "expected InvalidInput, got: {err:?}"
        );
    }
}
