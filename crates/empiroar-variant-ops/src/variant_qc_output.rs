//! Hive-partitioned variant-qc results.
//!
//! One file per `(sample_set_id, chrom)`, under
//! `{output}/sample_set_id=<id>/chrom=<chrom>/part-<n>.parquet`. Partition
//! columns live in the path. Write-mode policy is
//! [`empiroar_storage::apply_write_mode`], applied once per partition by
//! [`empiroar_parquet::write_parquet_table`].
//!
//! Chromosome is the ROAR dataset partition the variant was read from. Variant
//! ids are not required to be `chrom:pos:ref:alt`, so the id is never parsed
//! to recover it.

use std::collections::BTreeMap;
use std::error::Error;
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, StringArray, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use empiroar_genotype_io::parquet_utils::{claim_chromosome, ChromosomeFileMapping, ClaimOwner};
use empiroar_parquet::{
    record_batch_by_name, write_parquet_table, ParquetWriteOptions, PartitionedSchema, TableWrite,
    WriteOutcome,
};
use empiroar_storage::partition_columns::{self, VARIANT_QC_PARTITION_COLUMNS};
use empiroar_storage::partition_encoding::build_partition_segment;
use empiroar_storage::{StorageBackend, WriteMode};

use crate::variant_qc::VariantQCMetrics;

/// Columns present in every variant-qc file, in declaration order.
const SCALAR_COLUMNS: &[&str] = &[
    "genetic_entity_id",
    "n_het",
    "n_hom_alt",
    "n_hom_ref",
    "n_missing",
    "n_not_missing",
    "ac",
    "aaf",
    "maf",
    "mac",
    "hwe_pvalue",
];

/// Optional sample-id list columns, in declaration order.
const LIST_COLUMNS: &[&str] = &[
    "het_sample_ids",
    "hom_alt_sample_ids",
    "missing_sample_ids",
    "hom_ref_sample_ids",
];

/// The full row, including the partition columns that live in the path.
///
/// List columns are always present and nullable. A run that did not request
/// sample ids writes nulls, so a later append into the same dataset does not
/// change the file schema.
pub fn variant_qc_results_schema() -> Schema {
    let mut fields = vec![
        Field::new(partition_columns::SAMPLE_SET_ID, DataType::Utf8, false),
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new(partition_columns::CHROM, DataType::Utf8, false),
    ];
    for name in &SCALAR_COLUMNS[1..] {
        let nullable = *name == "hwe_pvalue";
        let data_type = if name_is_float(name) {
            DataType::Float64
        } else {
            DataType::UInt32
        };
        fields.push(Field::new(*name, data_type, nullable));
    }
    for name in LIST_COLUMNS {
        fields.push(Field::new(
            *name,
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, false))),
            true,
        ));
    }
    Schema::new(fields)
}

/// The variant-qc table: [`variant_qc_results_schema`] split into path columns
/// and the columns that land in the file.
pub fn variant_qc_partitioned_schema() -> PartitionedSchema {
    PartitionedSchema::from_logical(
        Arc::new(variant_qc_results_schema()),
        VARIANT_QC_PARTITION_COLUMNS,
    )
    .expect("variant-qc partition columns are Utf8 fields of variant_qc_results_schema")
}

fn name_is_float(name: &str) -> bool {
    matches!(name, "aaf" | "maf" | "hwe_pvalue")
}

/// One metric row plus the chromosome partition it belongs to.
pub struct PartitionedQcMetric<'a> {
    pub chrom: &'a str,
    pub metric: &'a VariantQCMetrics,
}

/// Distinct chromosome names this run will write.
///
/// A non-empty `requested` list is claimed as given. An empty list means every
/// chromosome in the already-open ROAR dataset, taken from `file_mappings.chrom`
/// rather than parsed out of variant ids. Empty names are dropped. Order is
/// first-seen so two runs over the same metadata claim the same set.
pub fn chromosomes_to_claim(
    requested: &[String],
    file_mappings: &[ChromosomeFileMapping],
) -> Vec<String> {
    if !requested.is_empty() {
        return requested.to_vec();
    }
    let mut seen = std::collections::HashSet::new();
    let mut chromosomes = Vec::new();
    for mapping in file_mappings {
        if mapping.chrom.is_empty() || !seen.insert(mapping.chrom.clone()) {
            continue;
        }
        chromosomes.push(mapping.chrom.clone());
    }
    chromosomes
}

/// Stake `chrom=<chromosome>` under every sample-set partition this run writes.
///
/// `AppendSkipExisting` is the mode concurrent per-chromosome jobs share one
/// output root under. The claim is the same marker `convert` and
/// `variant-filter` write, placed under each `sample_set_id=` directory because
/// that is the parent of the chromosome partition. A marker held by another
/// owner fails the run before any genotype is read. The same owner may
/// re-enter, so a resumed `--run-id` keeps its own chromosomes.
pub fn claim_variant_qc_chromosomes(
    storage: &dyn StorageBackend,
    root: &str,
    sample_set_ids: &[String],
    chromosomes: &[String],
    owner: &ClaimOwner,
) -> Result<(), Box<dyn Error>> {
    for sample_set_id in sample_set_ids {
        let sample_set_dir = storage.join_path(
            root.trim_end_matches('/'),
            &build_partition_segment(partition_columns::SAMPLE_SET_ID, sample_set_id)?,
        );
        for chrom in chromosomes {
            claim_chromosome(&sample_set_dir, chrom, owner, storage)
                .map_err(|err| -> Box<dyn Error> { err.to_string().into() })?;
        }
    }
    Ok(())
}

/// Write `rows` into `{root}/sample_set_id=<id>/chrom=<chrom>/`.
///
/// `AppendSkipExisting` leaves a partition that already holds parquet and
/// reports it in [`QcWriteReport::skipped_partitions`]. An empty `rows` writes
/// nothing.
pub fn write_variant_qc_results(
    storage: &dyn StorageBackend,
    root: &str,
    rows: &[PartitionedQcMetric<'_>],
    write_mode: WriteMode,
) -> Result<QcWriteReport, Box<dyn Error>> {
    let mut groups: BTreeMap<(&str, &str), Vec<&VariantQCMetrics>> = BTreeMap::new();
    for row in rows {
        if row.chrom.is_empty() {
            return Err(format!(
                "variant '{}' has no ROAR chromosome partition; refusing to invent one from the variant id",
                row.metric.variant_id
            )
            .into());
        }
        groups
            .entry((row.metric.sample_set_id.as_str(), row.chrom))
            .or_default()
            .push(row.metric);
    }

    let table = variant_qc_partitioned_schema();
    let options = ParquetWriteOptions::default();
    let mut report = QcWriteReport::default();
    for ((sample_set_id, chrom), metrics) in groups {
        let batch = metrics_batch(&table, &metrics)?;
        let partition = [
            (partition_columns::SAMPLE_SET_ID, Some(sample_set_id)),
            (partition_columns::CHROM, Some(chrom)),
        ];
        match write_parquet_table(
            storage,
            TableWrite {
                root,
                subdir: None,
                partition: &partition,
                file_name: "part-0.parquet",
                write_mode,
            },
            &table,
            std::slice::from_ref(&batch),
            &options,
        )? {
            WriteOutcome::Written { rows, .. } => report.rows_written += rows,
            WriteOutcome::Skipped => report.skipped_partitions += 1,
        }
    }
    Ok(report)
}

/// What one results write did, split so a caller can log skips without
/// inspecting the filesystem.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QcWriteReport {
    pub rows_written: usize,
    pub skipped_partitions: usize,
}

fn metrics_batch(
    table: &PartitionedSchema,
    metrics: &[&VariantQCMetrics],
) -> Result<arrow::record_batch::RecordBatch, Box<dyn Error>> {
    let genetic_entity_id = string_column(metrics, |metric| Some(metric.variant_id.as_str()));
    let columns = vec![
        ("genetic_entity_id", genetic_entity_id),
        ("n_het", uint_column(metrics, |metric| metric.n_het)),
        ("n_hom_alt", uint_column(metrics, |metric| metric.n_hom_alt)),
        ("n_hom_ref", uint_column(metrics, |metric| metric.n_hom_ref)),
        ("n_missing", uint_column(metrics, |metric| metric.n_missing)),
        (
            "n_not_missing",
            uint_column(metrics, |metric| metric.n_not_missing),
        ),
        ("ac", uint_column(metrics, |metric| metric.ac)),
        ("aaf", float_column(metrics, |metric| Some(metric.aaf))),
        ("maf", float_column(metrics, |metric| Some(metric.maf))),
        ("mac", uint_column(metrics, |metric| metric.mac)),
        (
            "hwe_pvalue",
            float_column(metrics, |metric| metric.hwe_pvalue),
        ),
        (
            "het_sample_ids",
            list_column(metrics, |metric| metric.het_sample_ids.as_deref()),
        ),
        (
            "hom_alt_sample_ids",
            list_column(metrics, |metric| metric.hom_alt_sample_ids.as_deref()),
        ),
        (
            "missing_sample_ids",
            list_column(metrics, |metric| metric.missing_sample_ids.as_deref()),
        ),
        (
            "hom_ref_sample_ids",
            list_column(metrics, |metric| metric.hom_ref_sample_ids.as_deref()),
        ),
    ];
    Ok(record_batch_by_name(table.physical(), columns)?)
}

fn string_column(
    metrics: &[&VariantQCMetrics],
    value: impl Fn(&VariantQCMetrics) -> Option<&str>,
) -> ArrayRef {
    Arc::new(StringArray::from(
        metrics
            .iter()
            .map(|metric| value(metric).map(str::to_string))
            .collect::<Vec<_>>(),
    ))
}

fn uint_column(
    metrics: &[&VariantQCMetrics],
    value: impl Fn(&VariantQCMetrics) -> u32,
) -> ArrayRef {
    Arc::new(UInt32Array::from(
        metrics
            .iter()
            .map(|metric| value(metric))
            .collect::<Vec<_>>(),
    ))
}

fn float_column(
    metrics: &[&VariantQCMetrics],
    value: impl Fn(&VariantQCMetrics) -> Option<f64>,
) -> ArrayRef {
    Arc::new(Float64Array::from(
        metrics
            .iter()
            .map(|metric| value(metric))
            .collect::<Vec<_>>(),
    ))
}

fn list_column(
    metrics: &[&VariantQCMetrics],
    value: impl Fn(&VariantQCMetrics) -> Option<&[String]>,
) -> ArrayRef {
    let item = Arc::new(Field::new("item", DataType::Utf8, false));
    let mut builder =
        arrow::array::ListBuilder::new(arrow::array::StringBuilder::new()).with_field(item);
    for metric in metrics {
        match value(metric) {
            Some(ids) => {
                for id in ids {
                    builder.values().append_value(id);
                }
                builder.append(true);
            }
            None => builder.append(false),
        }
    }
    Arc::new(builder.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_storage::LocalStorageBackend;

    fn metric(sample_set_id: &str, variant_id: &str) -> VariantQCMetrics {
        VariantQCMetrics {
            sample_set_id: sample_set_id.to_string(),
            variant_id: variant_id.to_string(),
            chrom: "chr1".to_string(),
            n_het: 1,
            n_hom_alt: 0,
            n_hom_ref: 3,
            n_missing: 0,
            n_not_missing: 4,
            ac: 1,
            aaf: 0.125,
            maf: 0.125,
            mac: 1,
            hwe_pvalue: None,
            het_sample_ids: None,
            hom_alt_sample_ids: None,
            missing_sample_ids: None,
            hom_ref_sample_ids: None,
        }
    }

    #[test]
    fn physical_schema_drops_the_partition_columns() {
        let physical = variant_qc_partitioned_schema();
        assert_eq!(
            physical.partition_columns(),
            &["sample_set_id".to_string(), "chrom".to_string()]
        );
        assert!(physical
            .physical()
            .field_with_name("sample_set_id")
            .is_err());
        assert!(physical.physical().field_with_name("chrom").is_err());
        assert!(physical
            .physical()
            .field_with_name("genetic_entity_id")
            .is_ok());
    }

    #[test]
    fn append_skip_existing_leaves_a_written_partition() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();
        let eur = metric("EUR", "chr1:1:A:G");
        let rows = [PartitionedQcMetric {
            chrom: "chr1",
            metric: &eur,
        }];
        let first =
            write_variant_qc_results(&storage, root, &rows, WriteMode::ErrorIfExists).unwrap();
        assert_eq!(first.rows_written, 1);

        let second =
            write_variant_qc_results(&storage, root, &rows, WriteMode::AppendSkipExisting).unwrap();
        assert_eq!(second.skipped_partitions, 1);
        assert_eq!(second.rows_written, 0);

        let afr = metric("AFR", "chr1:1:A:G");
        let added = [PartitionedQcMetric {
            chrom: "chr1",
            metric: &afr,
        }];
        let third = write_variant_qc_results(&storage, root, &added, WriteMode::AppendSkipExisting)
            .unwrap();
        assert_eq!(third.rows_written, 1);
        assert_eq!(third.skipped_partitions, 0);
    }

    #[test]
    fn append_skip_existing_claim_refuses_a_chromosome_held_by_another_owner() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();
        let sample_sets = vec!["all_samples".to_string()];
        let chromosomes = vec!["chr21".to_string()];
        claim_variant_qc_chromosomes(
            &storage,
            root,
            &sample_sets,
            &chromosomes,
            &ClaimOwner::new("run:first"),
        )
        .unwrap();

        let err = claim_variant_qc_chromosomes(
            &storage,
            root,
            &sample_sets,
            &chromosomes,
            &ClaimOwner::new("run:second"),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("chr21"), "{err}");
        assert!(err.contains("run:first"), "{err}");

        claim_variant_qc_chromosomes(
            &storage,
            root,
            &sample_sets,
            &chromosomes,
            &ClaimOwner::new("run:first"),
        )
        .expect("the same owner re-enters its own claim");
    }

    fn partition_dir(
        root: &std::path::Path,
        sample_set_id: &str,
        chrom: &str,
    ) -> std::path::PathBuf {
        root.join(format!("sample_set_id={sample_set_id}"))
            .join(format!("chrom={chrom}"))
    }

    fn part_names(dir: &std::path::Path) -> Vec<String> {
        let mut names: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    fn genetic_entity_ids(path: &std::path::Path) -> Vec<String> {
        use arrow::array::Array;
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

        let file = std::fs::File::open(path).unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .build()
            .unwrap();
        let mut ids = Vec::new();
        for batch in reader {
            let batch = batch.unwrap();
            let column = batch
                .column_by_name("genetic_entity_id")
                .unwrap()
                .as_any()
                .downcast_ref::<arrow::array::StringArray>()
                .unwrap();
            for index in 0..column.len() {
                ids.push(column.value(index).to_string());
            }
        }
        ids
    }

    #[test]
    fn empty_rows_write_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();

        let report =
            write_variant_qc_results(&storage, root, &[], WriteMode::ErrorIfExists).unwrap();

        assert_eq!(report.rows_written, 0);
        assert_eq!(report.skipped_partitions, 0);
        assert!(!tmp.path().join("sample_set_id=EUR").exists());
        assert!(
            std::fs::read_dir(tmp.path()).unwrap().next().is_none(),
            "an empty batch must not create a sample_set_id directory"
        );
    }

    #[test]
    fn path_chrom_is_the_partition_not_a_parse_of_the_variant_id() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();
        let row = metric("EUR", "rs1");
        let rows = [PartitionedQcMetric {
            chrom: "chr1",
            metric: &row,
        }];

        let report =
            write_variant_qc_results(&storage, root, &rows, WriteMode::ErrorIfExists).unwrap();
        assert_eq!(report.rows_written, 1);

        let path = partition_dir(tmp.path(), "EUR", "chr1").join("part-0.parquet");
        assert!(path.is_file(), "expected {path:?}");
        assert_eq!(genetic_entity_ids(&path), vec!["rs1".to_string()]);
        assert!(!partition_dir(tmp.path(), "EUR", "rs1").exists());
    }

    #[test]
    fn error_if_exists_refuses_an_existing_partition_and_leaves_its_bytes() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();
        let row = metric("EUR", "rs1");
        let rows = [PartitionedQcMetric {
            chrom: "chr1",
            metric: &row,
        }];
        write_variant_qc_results(&storage, root, &rows, WriteMode::ErrorIfExists).unwrap();

        let path = partition_dir(tmp.path(), "EUR", "chr1").join("part-0.parquet");
        let before = std::fs::read(&path).unwrap();

        let err = write_variant_qc_results(&storage, root, &rows, WriteMode::ErrorIfExists)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("partition already exists"),
            "expected error-if-exists refusal, got {err}"
        );
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }

    #[test]
    fn overwrite_replaces_part_0() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();
        let first_row = metric("EUR", "rs1");
        let first = [PartitionedQcMetric {
            chrom: "chr1",
            metric: &first_row,
        }];
        write_variant_qc_results(&storage, root, &first, WriteMode::ErrorIfExists).unwrap();

        let path = partition_dir(tmp.path(), "EUR", "chr1").join("part-0.parquet");
        let before = std::fs::read(&path).unwrap();

        let second_row = metric("EUR", "rs2");
        let second = [PartitionedQcMetric {
            chrom: "chr1",
            metric: &second_row,
        }];
        let report =
            write_variant_qc_results(&storage, root, &second, WriteMode::Overwrite).unwrap();
        assert_eq!(report.rows_written, 1);

        let after = std::fs::read(&path).unwrap();
        assert_ne!(after, before);
        assert_eq!(genetic_entity_ids(&path), vec!["rs2".to_string()]);
        assert_eq!(
            part_names(&partition_dir(tmp.path(), "EUR", "chr1")),
            vec!["part-0.parquet".to_string()]
        );
    }

    #[test]
    fn empty_chrom_refuses_to_invent_one_from_the_variant_id() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();
        let row = metric("EUR", "chr1:1:A:G");
        let rows = [PartitionedQcMetric {
            chrom: "",
            metric: &row,
        }];

        let err = write_variant_qc_results(&storage, root, &rows, WriteMode::ErrorIfExists)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("refusing to invent one from the variant id"),
            "{err}"
        );
        assert!(err.contains("chr1:1:A:G"), "{err}");
        assert!(!tmp.path().join("sample_set_id=EUR").exists());
        let chrom_dirs: Vec<_> = walkdir_chroms(tmp.path());
        assert!(chrom_dirs.is_empty(), "{chrom_dirs:?}");
    }

    fn walkdir_chroms(root: &std::path::Path) -> Vec<String> {
        let mut found = Vec::new();
        let Ok(entries) = std::fs::read_dir(root) else {
            return found;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("chrom=") {
                found.push(name);
            }
            if entry.path().is_dir() {
                found.extend(walkdir_chroms(&entry.path()));
            }
        }
        found
    }

    /// Overwrite clears a directory that holds a numbered part beside the
    /// unnumbered one — the leaf shape a legacy `append-naive` output left
    /// behind — and leaves only the fresh write.
    #[test]
    fn overwrite_after_two_parts_leaves_only_part_0() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();
        let first_row = metric("EUR", "rs1");
        let first = [PartitionedQcMetric {
            chrom: "chr1",
            metric: &first_row,
        }];
        write_variant_qc_results(&storage, root, &first, WriteMode::Overwrite).unwrap();
        // Seed the numbered companion directly: no surviving mode writes one,
        // so the shape exists on disk only as legacy output.
        let dir = partition_dir(tmp.path(), "EUR", "chr1");
        std::fs::write(dir.join("part-1.parquet"), b"legacy part").unwrap();

        assert_eq!(
            part_names(&dir),
            vec!["part-0.parquet".to_string(), "part-1.parquet".to_string()]
        );

        let replacement = metric("EUR", "rs-replaced");
        let rows = [PartitionedQcMetric {
            chrom: "chr1",
            metric: &replacement,
        }];
        write_variant_qc_results(&storage, root, &rows, WriteMode::Overwrite).unwrap();

        assert_eq!(part_names(&dir), vec!["part-0.parquet".to_string()]);
        assert!(!dir.join("part-1.parquet").exists());
        assert_eq!(
            genetic_entity_ids(&dir.join("part-0.parquet")),
            vec!["rs-replaced".to_string()]
        );
    }

    #[test]
    fn append_skip_existing_skips_the_written_chrom_and_writes_the_other() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();
        let existing = metric("EUR", "rs-existing");
        let seeded = [PartitionedQcMetric {
            chrom: "chr1",
            metric: &existing,
        }];
        write_variant_qc_results(&storage, root, &seeded, WriteMode::ErrorIfExists).unwrap();

        let chr1_path = partition_dir(tmp.path(), "EUR", "chr1").join("part-0.parquet");
        let before = std::fs::read(&chr1_path).unwrap();

        let skip = metric("EUR", "rs-should-not-land");
        let write = metric("EUR", "rs-chr2");
        let batch = [
            PartitionedQcMetric {
                chrom: "chr1",
                metric: &skip,
            },
            PartitionedQcMetric {
                chrom: "chr2",
                metric: &write,
            },
        ];
        let report =
            write_variant_qc_results(&storage, root, &batch, WriteMode::AppendSkipExisting)
                .unwrap();
        assert_eq!(report.skipped_partitions, 1);
        assert_eq!(report.rows_written, 1);
        assert_eq!(std::fs::read(&chr1_path).unwrap(), before);
        assert_eq!(
            genetic_entity_ids(&partition_dir(tmp.path(), "EUR", "chr2").join("part-0.parquet")),
            vec!["rs-chr2".to_string()]
        );
    }

    /// Path chrom and `VariantQCMetrics.chrom` are independent. The writer
    /// partitions on `PartitionedQcMetric.chrom` and never reads `metric.chrom`,
    /// so a disagreement is written under the wrapper chrom and the metric
    /// field is not stored in the file.
    #[test]
    fn path_chrom_wins_when_it_disagrees_with_metric_chrom() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();
        let mut row = metric("EUR", "rs1");
        row.chrom = "chr9".to_string();
        let rows = [PartitionedQcMetric {
            chrom: "chr1",
            metric: &row,
        }];

        write_variant_qc_results(&storage, root, &rows, WriteMode::ErrorIfExists).unwrap();

        let written = partition_dir(tmp.path(), "EUR", "chr1").join("part-0.parquet");
        assert!(written.is_file(), "expected {written:?}");
        assert!(!partition_dir(tmp.path(), "EUR", "chr9").exists());
        assert_eq!(genetic_entity_ids(&written), vec!["rs1".to_string()]);
        assert!(variant_qc_partitioned_schema()
            .physical()
            .field_with_name("chrom")
            .is_err());
    }
}
