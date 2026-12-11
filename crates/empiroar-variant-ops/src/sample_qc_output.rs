//! Hive-partitioned sample-qc results.
//!
//! One file per sample set, under `{output}/sample_set_id=<id>/part-<n>.parquet`,
//! one row per sample. Field names and order follow Hail's `hl.sample_qc`
//! struct; `n_filtered`, `dp_stats`, and `gq_stats` are omitted because ROAR
//! stores neither entry filters nor DP/GQ.

use std::error::Error;
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use empiroar_identity::sample_utils::SampleSet;
use empiroar_parquet::{
    prepare_parquet_table, record_batch_by_name, ParquetWriteOptions, PartitionedSchema,
    PreparedTableWrite, TableWrite, WriteOutcome,
};
use empiroar_storage::partition_columns::{self, SAMPLE_QC_PARTITION_COLUMNS};
use empiroar_storage::{StorageBackend, WriteMode};

use crate::sample_qc::SampleQcCounts;

const COUNT_COLUMNS: &[&str] = &[
    "n_called",
    "n_not_called",
    "n_hom_ref",
    "n_het",
    "n_hom_var",
    "n_non_ref",
    "n_singleton",
    "n_snp",
    "n_insertion",
    "n_deletion",
    "n_transition",
    "n_transversion",
    "n_star",
];

const RATIO_COLUMNS: &[&str] = &["r_ti_tv", "r_het_hom_var", "r_insertion_deletion"];

/// The full row, including the `sample_set_id` partition column.
///
/// `call_rate` and the three ratios are nullable: null is Hail's
/// divide-by-zero result, and `call_rate` is null when no variant was read.
pub fn sample_qc_results_schema() -> Schema {
    let mut fields = vec![
        Field::new(partition_columns::SAMPLE_SET_ID, DataType::Utf8, false),
        Field::new("sample_id", DataType::Utf8, false),
        Field::new("call_rate", DataType::Float64, true),
    ];
    fields.extend(
        COUNT_COLUMNS
            .iter()
            .map(|name| Field::new(*name, DataType::Int64, false)),
    );
    fields.extend(
        RATIO_COLUMNS
            .iter()
            .map(|name| Field::new(*name, DataType::Float64, true)),
    );
    Schema::new(fields)
}

/// [`sample_qc_results_schema`] split into the path column and the in-file columns.
pub fn sample_qc_partitioned_schema() -> PartitionedSchema {
    PartitionedSchema::from_logical(
        Arc::new(sample_qc_results_schema()),
        SAMPLE_QC_PARTITION_COLUMNS,
    )
    .expect("sample-qc partition column is a Utf8 field of sample_qc_results_schema")
}

/// Apply write-mode policy to every sample set's partition, before any
/// genotype is read. `None` is `append-skip-existing` declining that set.
pub(crate) fn prepare_sample_qc_partitions(
    storage: &dyn StorageBackend,
    root: &str,
    table: &PartitionedSchema,
    sample_sets: &[SampleSet],
    write_mode: WriteMode,
) -> Result<Vec<Option<PreparedTableWrite>>, Box<dyn Error>> {
    sample_sets
        .iter()
        .map(|set| {
            let partition = [(
                partition_columns::SAMPLE_SET_ID,
                Some(set.sample_set_id.as_str()),
            )];
            Ok(prepare_parquet_table(
                storage,
                TableWrite {
                    root,
                    subdir: None,
                    partition: &partition,
                    file_name: "part-0.parquet",
                    write_mode,
                },
                table,
            )?)
        })
        .collect()
}

/// Encode one sample set's rows and write them into its prepared partition.
pub(crate) fn write_sample_qc_partition(
    storage: &dyn StorageBackend,
    prepared: PreparedTableWrite,
    table: &PartitionedSchema,
    sample_ids: &[Arc<str>],
    rows: impl Iterator<Item = (u32, SampleQcCounts)>,
) -> Result<usize, Box<dyn Error>> {
    let batch = sample_qc_batch(table, sample_ids, rows)?;
    match prepared.write(
        storage,
        std::slice::from_ref(&batch),
        &ParquetWriteOptions::default(),
    )? {
        WriteOutcome::Written { rows, .. } => Ok(rows),
        WriteOutcome::Skipped => Ok(0),
    }
}

fn sample_qc_batch(
    table: &PartitionedSchema,
    sample_ids: &[Arc<str>],
    rows: impl Iterator<Item = (u32, SampleQcCounts)>,
) -> Result<RecordBatch, Box<dyn Error>> {
    let (lower, _) = rows.size_hint();
    let mut ids: Vec<&str> = Vec::with_capacity(lower);
    let mut counts: Vec<SampleQcCounts> = Vec::with_capacity(lower);
    for (idx, row) in rows {
        let id = sample_ids
            .get(idx as usize)
            .ok_or_else(|| format!("sample index {idx} is outside the dataset's sample ids"))?;
        ids.push(id);
        counts.push(row);
    }

    let int = |f: fn(&SampleQcCounts) -> i64| -> ArrayRef {
        Arc::new(Int64Array::from_iter_values(counts.iter().map(f)))
    };
    let float = |f: fn(&SampleQcCounts) -> Option<f64>| -> ArrayRef {
        Arc::new(Float64Array::from_iter(counts.iter().map(f)))
    };
    let columns: Vec<(&str, ArrayRef)> = vec![
        ("sample_id", Arc::new(StringArray::from(ids))),
        ("call_rate", float(|c| c.call_rate)),
        ("n_called", int(|c| c.n_called)),
        ("n_not_called", int(|c| c.n_not_called)),
        ("n_hom_ref", int(|c| c.n_hom_ref)),
        ("n_het", int(|c| c.n_het)),
        ("n_hom_var", int(|c| c.n_hom_var)),
        ("n_non_ref", int(|c| c.n_non_ref)),
        ("n_singleton", int(|c| c.n_singleton)),
        ("n_snp", int(|c| c.n_snp)),
        ("n_insertion", int(|c| c.n_insertion)),
        ("n_deletion", int(|c| c.n_deletion)),
        ("n_transition", int(|c| c.n_transition)),
        ("n_transversion", int(|c| c.n_transversion)),
        ("n_star", int(|c| c.n_star)),
        ("r_ti_tv", float(|c| c.r_ti_tv)),
        ("r_het_hom_var", float(|c| c.r_het_hom_var)),
        ("r_insertion_deletion", float(|c| c.r_insertion_deletion)),
    ];
    Ok(record_batch_by_name(table.physical(), columns)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_storage::LocalStorageBackend;

    fn counts() -> SampleQcCounts {
        SampleQcCounts {
            n_called: 3,
            n_not_called: 1,
            n_hom_ref: 1,
            n_het: 1,
            n_hom_var: 1,
            n_non_ref: 2,
            n_singleton: 0,
            n_snp: 3,
            n_insertion: 0,
            n_deletion: 0,
            n_transition: 3,
            n_transversion: 0,
            n_star: 0,
            call_rate: Some(0.75),
            r_ti_tv: None,
            r_het_hom_var: Some(1.0),
            r_insertion_deletion: None,
        }
    }

    #[test]
    fn physical_schema_drops_the_partition_column() {
        let table = sample_qc_partitioned_schema();
        assert_eq!(table.partition_columns(), &["sample_set_id".to_string()]);
        assert!(table.physical().field_with_name("sample_set_id").is_err());
        assert!(table.physical().field_with_name("sample_id").is_ok());
        assert!(table.physical().field_with_name("n_filtered").is_err());
    }

    #[test]
    fn batch_matches_the_physical_schema() {
        let table = sample_qc_partitioned_schema();
        let ids: Vec<Arc<str>> = vec![Arc::from("S0"), Arc::from("S1")];
        let batch = sample_qc_batch(&table, &ids, [(1, counts())].into_iter()).unwrap();
        assert_eq!(batch.schema(), *table.physical());
        assert_eq!(batch.num_rows(), 1);
    }

    #[test]
    fn append_skip_existing_declines_a_written_set() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();
        let table = sample_qc_partitioned_schema();
        let sets = [SampleSet::all_samples(2, "EUR".into())];
        let ids: Vec<Arc<str>> = vec![Arc::from("S0"), Arc::from("S1")];

        let prepared =
            prepare_sample_qc_partitions(&storage, root, &table, &sets, WriteMode::ErrorIfExists)
                .unwrap();
        let slot = prepared.into_iter().next().unwrap().unwrap();
        let written = write_sample_qc_partition(
            &storage,
            slot,
            &table,
            &ids,
            [(0, counts()), (1, counts())].into_iter(),
        )
        .unwrap();
        assert_eq!(written, 2);
        assert!(tmp
            .path()
            .join("sample_set_id=EUR")
            .join("part-0.parquet")
            .is_file());

        let again = prepare_sample_qc_partitions(
            &storage,
            root,
            &table,
            &sets,
            WriteMode::AppendSkipExisting,
        )
        .unwrap();
        assert!(again[0].is_none());

        let err =
            prepare_sample_qc_partitions(&storage, root, &table, &sets, WriteMode::ErrorIfExists)
                .unwrap_err()
                .to_string();
        assert!(err.contains("partition already exists"), "{err}");
    }
}
