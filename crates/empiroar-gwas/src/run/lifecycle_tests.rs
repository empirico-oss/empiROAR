use std::path::{Path, PathBuf};

use empiroar_core::PhenotypePlan;
use empiroar_runtime::run_metadata::RunId;
use empiroar_storage::WriteMode;

use super::{execute_gwas_analysis, is_result_leaf, GwasConfig};
use crate::test_support::{
    alternating_cases, minimal_gwas_config, runnable_gwas_config, runnable_gwas_config_with_chroms,
    two_row_group_gwas_config, write_phenotype_columns,
};

/// The batches of every result leaf under `root`, keyed by the leaf's
/// partition directory relative to `root`, with the leaves of one
/// partition concatenated in name order. Readers union the leaves of a
/// partition, so a partition holding several runs' leaves is one row set.
fn result_leaf_batches(
    root: &Path,
) -> std::collections::BTreeMap<PathBuf, Vec<arrow::record_batch::RecordBatch>> {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let mut by_partition: std::collections::BTreeMap<PathBuf, Vec<(PathBuf, Vec<u8>)>> =
        std::collections::BTreeMap::new();
    for (path, bytes) in parquet_files(root) {
        if !is_result_leaf(root, &path) {
            continue;
        }
        let partition = path
            .parent()
            .unwrap()
            .strip_prefix(root)
            .unwrap()
            .to_path_buf();
        by_partition
            .entry(partition)
            .or_default()
            .push((path, bytes));
    }
    by_partition
        .into_iter()
        .map(|(partition, mut leaves)| {
            leaves.sort();
            let mut batches = Vec::new();
            for (path, bytes) in leaves {
                let reader = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes))
                    .unwrap_or_else(|e| panic!("footer {}: {e}", path.display()))
                    .build()
                    .unwrap_or_else(|e| panic!("reader {}: {e}", path.display()));
                batches.extend(reader.map(|batch| {
                    batch.unwrap_or_else(|e| panic!("batch {}: {e}", path.display()))
                }));
            }
            (partition, batches)
        })
        .collect()
}

/// Every result row under `root`, by partition directory relative to it,
/// each partition's rows rendered and sorted. Writers do not fix row order
/// within a partition, so this is what two runs' outputs compare by.
fn sorted_rows(root: &Path) -> std::collections::BTreeMap<PathBuf, Vec<String>> {
    use arrow::util::display::{ArrayFormatter, FormatOptions};
    let options = FormatOptions::default().with_null("null");
    result_leaf_batches(root)
        .into_iter()
        .map(|(partition, batches)| {
            let mut rows = Vec::new();
            for batch in &batches {
                let formatters: Vec<_> = batch
                    .columns()
                    .iter()
                    .map(|column| ArrayFormatter::try_new(column.as_ref(), &options).unwrap())
                    .collect();
                for row in 0..batch.num_rows() {
                    let cells: Vec<String> = formatters
                        .iter()
                        .map(|formatter| formatter.value(row).to_string())
                        .collect();
                    rows.push(cells.join("|"));
                }
            }
            rows.sort();
            (partition, rows)
        })
        .collect()
}

fn regression_type_counts(
    batches: &std::collections::BTreeMap<PathBuf, Vec<arrow::record_batch::RecordBatch>>,
) -> std::collections::BTreeMap<String, usize> {
    use arrow::array::{Array, StringArray};
    let mut counts = std::collections::BTreeMap::new();
    for file_batches in batches.values() {
        for batch in file_batches {
            let column = batch
                .column_by_name("regression_type")
                .unwrap_or_else(|| panic!("regression_type column"));
            let values = column
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap_or_else(|| panic!("regression_type is utf8"));
            for i in 0..values.len() {
                if values.is_valid(i) {
                    *counts.entry(values.value(i).to_string()).or_insert(0) += 1;
                } else {
                    *counts.entry(String::from("<null>")).or_insert(0) += 1;
                }
            }
        }
    }
    counts
}

#[test]
fn prefetch_depth_1_and_2_write_identical_result_parquet() {
    use empiroar_genotype_io::genetic_entity_repo::{
        BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
    };

    let temp = tempfile::tempdir().unwrap();
    let base = two_row_group_gwas_config(temp.path());
    let repo = ParquetGenotypeRepository::new(&base.genetic_data_path)
        .expect("open two row-group fixture");
    let planned = repo
        .plan_blocks(&BlockPlanRequest::new(base.block_size))
        .expect("plan blocks");
    assert!(
        planned.len() >= 2,
        "fixture must yield at least two planned blocks, got {}",
        planned.len()
    );
    assert!(
        planned.iter().any(|block| block.row_groups.len() >= 2),
        "depth 1 must have a multi-segment block to stay serial over"
    );

    let run = |depth: usize, read_concurrency: usize, name: &str| -> std::path::PathBuf {
        let mut config = base.clone();
        config.prefetch_depth = depth;
        config.prefetch_read_concurrency = read_concurrency;
        config.output_path = temp.path().join(name).display().to_string();
        config.working_dir = temp
            .path()
            .join(format!("{name}-work"))
            .display()
            .to_string();
        pin(&mut config, &format!("prefetch-{name}"));
        execute_gwas_analysis(config.clone()).expect("prefetch run succeeds");
        std::path::PathBuf::from(config.output_path)
    };

    let out_sync = run(1, 0, "depth1");
    let out_prefetch = run(2, 0, "depth2");
    let out_serial_pool = run(2, 1, "depth2-concurrency1");
    let out_wide_pool = run(2, 8, "depth2-concurrency8");
    let sync_batches = result_leaf_batches(&out_sync);
    let prefetch_batches = result_leaf_batches(&out_prefetch);
    let serial_pool_batches = result_leaf_batches(&out_serial_pool);
    let wide_pool_batches = result_leaf_batches(&out_wide_pool);
    assert!(
        !sync_batches.is_empty(),
        "depth 1 must write result parquet"
    );
    assert_eq!(
        sync_batches, prefetch_batches,
        "result parquet columns must match at prefetch depth 1 and 2"
    );
    assert_eq!(
        sync_batches, serial_pool_batches,
        "read concurrency 1 must match depth 1 parquet"
    );
    assert_eq!(
        sync_batches, wide_pool_batches,
        "read concurrency 8 must match depth 1 parquet"
    );
    let sync_types = regression_type_counts(&sync_batches);
    let prefetch_types = regression_type_counts(&prefetch_batches);
    assert_eq!(
        sync_types, prefetch_types,
        "regression_type counts must match at prefetch depth 1 and 2"
    );
    assert_eq!(sync_types, regression_type_counts(&serial_pool_batches));
    assert_eq!(sync_types, regression_type_counts(&wide_pool_batches));
    assert!(
        sync_types.values().copied().sum::<usize>() > 0,
        "fixture must emit at least one result row"
    );
}

fn pin(config: &mut GwasConfig, run_id: &str) {
    config.annotations.run_id = Some(RunId::parse(run_id).unwrap());
}

fn sidecar(root: &Path, file_name: &str) -> PathBuf {
    root.join("metadata").join(file_name)
}

fn read_json(path: &Path) -> serde_json::Value {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_slice(&bytes).expect("sidecar json")
}

fn gwas_sidecar(config: &GwasConfig, run_id: &str) -> PathBuf {
    sidecar(
        Path::new(&config.output_path),
        &format!("gwas_run__{run_id}.jsonl"),
    )
}

fn meta_sidecar(meta_dir: &Path, run_id: &str) -> PathBuf {
    sidecar(meta_dir, &format!("meta_ivw_fe__{run_id}.jsonl"))
}

/// Every `.parquet` under `root`, sorted, with its bytes.
fn parquet_files(root: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "parquet") {
                let bytes = std::fs::read(&path).unwrap();
                out.push((path, bytes));
            }
        }
    }
    out.sort();
    out
}

fn mtimes(files: &[(PathBuf, Vec<u8>)]) -> Vec<std::time::SystemTime> {
    files
        .iter()
        .map(|(path, _)| std::fs::metadata(path).unwrap().modified().unwrap())
        .collect()
}

fn parquet_row_count(bytes: &[u8]) -> usize {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let reader = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes.to_vec()))
        .expect("result leaf footer")
        .build()
        .expect("result leaf reader");
    reader
        .map(|batch| batch.expect("result leaf batch").num_rows())
        .sum()
}

/// Append a second copy of every row group. Compaction reads the file as
/// parquet, so a byte-level concatenation is not a second copy it can merge.
fn double_parquet_rows(path: &Path) {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::arrow::ArrowWriter;
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes))
        .unwrap_or_else(|e| panic!("footer {}: {e}", path.display()));
    let schema = builder.schema().clone();
    let reader = builder.build().expect("result leaf reader");
    let batches: Vec<_> = reader
        .map(|batch| batch.expect("result leaf batch"))
        .collect();
    let file = std::fs::File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
    for batch in batches.iter().chain(batches.iter()) {
        writer.write(batch).unwrap();
    }
    writer.close().unwrap();
}

/// Rows per partition directory under `root`, summing every result leaf
/// the directory holds. Keyed by the partition directory (the leaf's
/// parent, relative to `root`) rather than by file path: a leaf is named
/// after the run that wrote it, so names vary across runs of the same plan.
/// Current write modes do not add a second run's leaf to an occupied
/// partition, but readers must still include legacy `data.parquet` and
/// every leaf in compatible externally produced or legacy multi-leaf
/// datasets. Sidecar files are not result rows.
fn partition_row_counts(root: &Path) -> std::collections::BTreeMap<PathBuf, usize> {
    let mut counts: std::collections::BTreeMap<PathBuf, usize> = std::collections::BTreeMap::new();
    for (path, bytes) in parquet_files(root) {
        if !is_result_leaf(root, &path) {
            continue;
        }
        let partition = path
            .parent()
            .unwrap()
            .strip_prefix(root)
            .unwrap()
            .to_path_buf();
        *counts.entry(partition).or_insert(0) += parquet_row_count(&bytes);
    }
    counts
}

/// The leaf file names each partition directory under `root` holds, keyed
/// by the partition directory relative to `root`, names sorted.
fn partition_leaf_names(root: &Path) -> std::collections::BTreeMap<PathBuf, Vec<String>> {
    let mut leaves: std::collections::BTreeMap<PathBuf, Vec<String>> =
        std::collections::BTreeMap::new();
    for (path, _) in parquet_files(root) {
        if !is_result_leaf(root, &path) {
            continue;
        }
        let partition = path
            .parent()
            .unwrap()
            .strip_prefix(root)
            .unwrap()
            .to_path_buf();
        leaves
            .entry(partition)
            .or_default()
            .push(path.file_name().unwrap().to_string_lossy().into_owned());
    }
    for names in leaves.values_mut() {
        names.sort();
    }
    leaves
}

// Stage files are included, not submodules, so harness filters stay
// `run::lifecycle_tests::<test>`. Included files share this module in both
// directions, including the parent import of the private `is_result_leaf`
// helper.
include!("lifecycle_tests/write_mode.rs");
include!("lifecycle_tests/degenerate_binary.rs");
include!("lifecycle_tests/inline_meta.rs");
include!("lifecycle_tests/publication.rs");
include!("lifecycle_tests/occupancy.rs");
include!("lifecycle_tests/run_summary.rs");
