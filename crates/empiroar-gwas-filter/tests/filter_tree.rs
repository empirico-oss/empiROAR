//! Synthetic GWAS trees written with the real GWAS writer properties.
//!
//! The input therefore contains BYTE_STREAM_SPLIT. A filter that copies those
//! encodings, uses a strict `<`, or reads an unselected directory fails here.

use std::fs::{self, File};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, Float64Array, RecordBatch, StringArray, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use empiroar_gwas::meta::{default_meta_writer_props, meta_physical_schema};
use empiroar_gwas::results_repo::{default_gwas_writer_props, gwas_physical_schema};
use empiroar_gwas_filter::{
    run_filter, run_filter_with_part_cap, FilterError, FilterPlan, FilterReportInputs,
    GwasFilterSummary, PART_ROW_CAP,
};
use empiroar_runtime::parameter_report::ParameterSource;
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_storage::WriteMode;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, Encoding};
use parquet::file::metadata::{PageIndexPolicy, ParquetMetaDataReader};
use polars::io::HiveOptions;
use polars::polars_utils::pl_path::PlRefPath;
use polars::prelude::{LazyFrame, ScanArgsParquet};

const THRESHOLD: f64 = 0.05;
const BELOW: f64 = 0.049;
const EQUAL: f64 = 0.05;
const ABOVE: f64 = 0.051;

struct Row {
    variant: String,
    position: u32,
    p_value: Option<f64>,
    beta: f32,
    n_alt: u32,
    n_ref: u32,
    min_cell: u32,
    error_kind: Option<String>,
}

fn tree(root: &Path, partitions: &[(&str, &str, &str, &[Row])]) {
    for (sample, phenotype, chrom, rows) in partitions {
        let dir = root
            .join(format!("sample_set_id={sample}"))
            .join(format!("phenotype_id={phenotype}"))
            .join(format!("chrom={chrom}"));
        fs::create_dir_all(&dir).unwrap();
        write_physical(&dir.join("part-000.parquet"), rows);
    }
}

fn write_physical(path: &Path, rows: &[Row]) {
    write_physical_groups(path, &[rows]);
}

/// One parquet file, one row group per slice. A slice shorter than the scan
/// batch is one decoded batch, so a multi-slice file forces the sink to append.
fn write_physical_groups(path: &Path, groups: &[&[Row]]) {
    let schema = gwas_physical_schema();
    let file = File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(
        file,
        Arc::new(schema.clone()),
        Some(default_gwas_writer_props()),
    )
    .unwrap();
    for rows in groups {
        writer.write(&physical_batch(&schema, rows)).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
}

fn physical_batch(schema: &Schema, rows: &[Row]) -> RecordBatch {
    let n = rows.len();
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
    for field in schema.fields() {
        columns.push(fill(field, rows, n));
    }
    RecordBatch::try_new(Arc::new(schema.clone()), columns).unwrap()
}

fn fill(field: &Field, rows: &[Row], n: usize) -> ArrayRef {
    match field.name().as_str() {
        "genetic_entity_id" => utf8(rows.iter().map(|row| Some(row.variant.clone())).collect()),
        "position" => Arc::new(UInt32Array::from(
            rows.iter().map(|row| row.position).collect::<Vec<_>>(),
        )),
        "effect_allele" => utf8(vec![Some("A".to_string()); n]),
        "other_allele" => utf8(vec![Some("G".to_string()); n]),
        "p_value" => Arc::new(Float64Array::from(
            rows.iter().map(|row| row.p_value).collect::<Vec<_>>(),
        )),
        "n_alt_alleles" => Arc::new(UInt32Array::from(
            rows.iter().map(|row| row.n_alt).collect::<Vec<_>>(),
        )),
        "n_ref_alleles" => Arc::new(UInt32Array::from(
            rows.iter().map(|row| row.n_ref).collect::<Vec<_>>(),
        )),
        "min_cell_count" => Arc::new(UInt32Array::from(
            rows.iter().map(|row| row.min_cell).collect::<Vec<_>>(),
        )),
        "error_kind" => utf8(rows.iter().map(|row| row.error_kind.clone()).collect()),
        "regression_type" => utf8(vec![Some("score".to_string()); n]),
        _name if field.data_type() == &DataType::Float64 => {
            Arc::new(Float64Array::from(vec![Some(0.1); n]))
        }
        _name if field.data_type() == &DataType::Float32 => {
            Arc::new(arrow::array::Float32Array::from(
                rows.iter().map(|row| Some(row.beta)).collect::<Vec<_>>(),
            ))
        }
        _name if field.data_type() == &DataType::UInt32 => {
            Arc::new(UInt32Array::from(vec![1u32; n]))
        }
        _name if field.data_type() == &DataType::Boolean => {
            Arc::new(arrow::array::BooleanArray::from(vec![Some(false); n]))
        }
        name if field.data_type() == &DataType::Utf8 && field.is_nullable() => {
            let _ = name;
            utf8(vec![None; n])
        }
        name => panic!("unfilled physical column {name} {:?}", field.data_type()),
    }
}

fn utf8(values: Vec<Option<String>>) -> ArrayRef {
    Arc::new(StringArray::from(values))
}

fn row(variant: &str, position: u32, p_value: Option<f64>, beta: f32) -> Row {
    Row {
        variant: variant.into(),
        position,
        p_value,
        beta,
        n_alt: 40,
        n_ref: 160,
        min_cell: 20,
        error_kind: None,
    }
}

fn standard_rows() -> Vec<Row> {
    vec![
        row("below", 1, Some(BELOW), 0.1),
        row("equal", 2, Some(EQUAL), 0.2),
        row("above", 3, Some(ABOVE), 0.3),
        row("null", 4, None, 0.4),
    ]
}

fn run(
    input: &Path,
    output: &Path,
    phenotypes: Option<Vec<String>>,
    sample_sets: Option<Vec<String>>,
    chromosomes: Option<Vec<String>>,
    where_expr: Option<&str>,
    partition_by: Option<Vec<String>>,
) -> Result<GwasFilterSummary, FilterError> {
    run_mode(
        input,
        output,
        phenotypes,
        sample_sets,
        chromosomes,
        where_expr,
        partition_by,
        WriteMode::ErrorIfExists,
        None,
        2,
    )
}

fn run_mode(
    input: &Path,
    output: &Path,
    phenotypes: Option<Vec<String>>,
    sample_sets: Option<Vec<String>>,
    chromosomes: Option<Vec<String>>,
    where_expr: Option<&str>,
    partition_by: Option<Vec<String>>,
    write_mode: WriteMode,
    row_cap: Option<usize>,
    threads: usize,
) -> Result<GwasFilterSummary, FilterError> {
    let plan = FilterPlan::validate(
        input.to_string_lossy().as_ref(),
        output.to_string_lossy().as_ref(),
        THRESHOLD,
        phenotypes,
        sample_sets,
        chromosomes,
        where_expr.map(str::to_string),
        partition_by,
    )?;
    let inputs = FilterReportInputs {
        where_expr: where_expr.map(str::to_string),
        partition_by: plan.partition_by().join(",").into(),
        ..FilterReportInputs::default()
    };
    match row_cap {
        Some(row_cap) => run_filter_with_part_cap(
            &plan,
            RunAnnotations::default(),
            write_mode,
            threads,
            &std::collections::BTreeSet::new(),
            ParameterSource::Cli,
            &inputs,
            row_cap,
        ),
        None => run_filter(
            &plan,
            RunAnnotations::default(),
            write_mode,
            threads,
            &std::collections::BTreeSet::new(),
            ParameterSource::Cli,
            &inputs,
        ),
    }
}

fn rows_on_disk(root: &Path) -> usize {
    parquet_files(root)
        .iter()
        .map(|path| read_back(path).height())
        .sum()
}

fn read_back(path: &Path) -> polars::prelude::DataFrame {
    let no_hive = ScanArgsParquet {
        hive_options: HiveOptions {
            enabled: Some(false),
            ..Default::default()
        },
        ..Default::default()
    };
    LazyFrame::scan_parquet(PlRefPath::try_from_path(path).unwrap(), no_hive)
        .unwrap()
        .collect()
        .unwrap()
}

fn parquet_files(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                if path.file_name().and_then(|name| name.to_str()) != Some("metadata") {
                    stack.push(path);
                }
            } else if path.extension().and_then(|ext| ext.to_str()) == Some("parquet") {
                files.push(path);
            }
        }
    }
    files.sort();
    files
}

fn variants(frame: &polars::prelude::DataFrame) -> Vec<String> {
    frame
        .column("genetic_entity_id")
        .unwrap()
        .str()
        .unwrap()
        .no_null_iter()
        .map(|value| value.to_string())
        .collect()
}

fn arrow_batch(path: &Path) -> RecordBatch {
    let file = File::open(path).unwrap();
    let mut reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap();
    reader.next().unwrap().unwrap()
}

fn file_metadata(path: &Path) -> parquet::file::metadata::ParquetMetaData {
    let file = File::open(path).unwrap();
    let mut reader = ParquetMetaDataReader::new().with_page_index_policy(PageIndexPolicy::Optional);
    reader.try_parse(&file).unwrap();
    reader.finish().unwrap()
}

fn column_index(meta: &parquet::file::metadata::ParquetMetaData, name: &str) -> usize {
    meta.file_metadata()
        .schema_descr()
        .columns()
        .iter()
        .position(|column| column.name() == name)
        .unwrap()
}

fn sidecar_body(output: &Path) -> String {
    let metadata = output.join("metadata");
    let sidecars: Vec<PathBuf> = fs::read_dir(&metadata)
        .unwrap()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("jsonl"))
        .collect();
    assert_eq!(sidecars.len(), 1);
    fs::read_to_string(&sidecars[0]).unwrap()
}

fn parquet_files_if_any(root: &Path) -> Vec<PathBuf> {
    if !root.exists() {
        return Vec::new();
    }
    parquet_files(root)
}

/// Three chromosomes of one phenotype, two kept rows each. Default
/// `--partition-by phenotype_id` maps all three to one output directory.
fn multi_chrom_tree(root: &Path) {
    let rows = standard_rows();
    let rows = rows.as_slice();
    tree(
        root,
        &[
            ("ss", "bmi", "1", rows),
            ("ss", "bmi", "2", rows),
            ("ss", "bmi", "3", rows),
        ],
    );
}

fn assert_six_rows_one_phenotype_dir(output: &Path, summary: &GwasFilterSummary) {
    let files = parquet_files(output);
    assert!(!files.is_empty(), "no parquet under {}", output.display());
    assert!(
        files
            .iter()
            .all(|path| path.to_string_lossy().contains("phenotype_id=bmi")),
        "every file belongs to the shared phenotype directory: {files:?}"
    );
    let dirs: std::collections::BTreeSet<_> = files
        .iter()
        .map(|path| path.parent().unwrap().to_path_buf())
        .collect();
    assert_eq!(dirs.len(), 1, "chromosomes must share one output directory");
    assert_eq!(rows_on_disk(output), 6, "rows on disk, not the summary");
    assert_eq!(summary.rows_kept, 6);
    assert_eq!(summary.files_written, files.len() as u64);
    let mut chroms = Vec::new();
    for file in &files {
        let frame = read_back(file);
        chroms.extend(
            frame
                .column("chrom")
                .unwrap()
                .str()
                .unwrap()
                .no_null_iter()
                .map(|value| value.to_string()),
        );
    }
    chroms.sort();
    assert_eq!(chroms, ["1", "1", "2", "2", "3", "3"]);
}

fn jsonl_names(output: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(output.join("metadata"))
        .unwrap()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().to_string())
        .filter(|name| name.ends_with(".jsonl"))
        .collect();
    names.sort();
    names
}

struct MetaRow {
    variant: String,
    meta_p_value: f64,
    n_studies: u16,
}

fn meta_tree(root: &Path, partitions: &[(&str, &str, &[MetaRow])]) {
    for (phenotype, chrom, rows) in partitions {
        let dir = root
            .join(format!("phenotype_id={phenotype}"))
            .join(format!("chrom={chrom}"));
        fs::create_dir_all(&dir).unwrap();
        write_meta(&dir.join("part-000.parquet"), rows);
    }
}

fn write_meta(path: &Path, rows: &[MetaRow]) {
    let schema = empiroar_gwas::meta::meta_physical_schema();
    let file = File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(
        file,
        Arc::new(schema.clone()),
        Some(empiroar_gwas::meta::default_meta_writer_props()),
    )
    .unwrap();
    writer.write(&meta_batch(&schema, rows)).unwrap();
    writer.close().unwrap();
}

fn meta_batch(schema: &Schema, rows: &[MetaRow]) -> RecordBatch {
    let n = rows.len();
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
    for field in schema.fields() {
        columns.push(meta_fill(field, rows, n));
    }
    RecordBatch::try_new(Arc::new(schema.clone()), columns).unwrap()
}

fn meta_fill(field: &Field, rows: &[MetaRow], n: usize) -> ArrayRef {
    match field.name().as_str() {
        "genetic_entity_id" => utf8(rows.iter().map(|row| Some(row.variant.clone())).collect()),
        "position" => Arc::new(UInt32Array::from(vec![1u32; n])),
        "meta_method" => utf8(vec![Some("IVW_FE".to_string()); n]),
        "meta_p_value" => Arc::new(Float64Array::from(
            rows.iter()
                .map(|row| Some(row.meta_p_value))
                .collect::<Vec<_>>(),
        )),
        "n_studies" => Arc::new(arrow::array::UInt16Array::from(
            rows.iter().map(|row| row.n_studies).collect::<Vec<_>>(),
        )),
        "direction" | "cohorts_included" | "regression_types" => {
            utf8(vec![Some("+".to_string()); n])
        }
        "consistent_test_type" => Arc::new(arrow::array::BooleanArray::from(vec![true; n])),
        _name if field.data_type() == &DataType::Float64 => {
            Arc::new(Float64Array::from(vec![Some(0.1); n]))
        }
        _name if field.data_type() == &DataType::Float32 => {
            Arc::new(arrow::array::Float32Array::from(vec![Some(0.2f32); n]))
        }
        _name if field.data_type() == &DataType::UInt32 => {
            Arc::new(UInt32Array::from(vec![1u32; n]))
        }
        name => panic!("unfilled meta column {name} {:?}", field.data_type()),
    }
}

// Stage files are included, not submodules, so this binary's test paths stay
// `filter_tree::<test>`. Included files share this module in both directions.
// They live under filter_tree/ because Cargo auto-discovers every tests/*.rs
// as its own integration binary, and that binary cannot see the helpers defined here.
include!("filter_tree/selection.rs");
include!("filter_tree/append.rs");
include!("filter_tree/write_and_meta.rs");
