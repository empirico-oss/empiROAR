//! Burden definition loading from parquet.
//!
//! Reads the five columns the aggregator needs (`gene`, `burden_id`,
//! `transcript_id`, `freq`, `burden_positions_list`) using safe owned-`String`
//! extraction over `StringArray`/`StringViewArray`.

use std::fs::File;
use std::io;
use std::path::Path;

use arrow::array::{Array, Float64Array, ListArray, StringArray, StringViewArray};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// One burden mask: a gene-level grouping of member variant ids.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct BurdenDefinition {
    pub(crate) gene: String,
    pub(crate) burden_id: String,
    pub(crate) transcript_id: String,
    pub(crate) freq: f64,
    /// Member variant ids (`chr:pos:ref:alt`) OR-combined into the pseudo-variant.
    pub(crate) burden_positions: Vec<String>,
}

impl BurdenDefinition {
    /// Deterministic pseudo-variant id: `gene:{gene}:{burden_id}:{transcript_id}:{freq}`.
    pub(crate) fn pseudo_variant_id(&self) -> String {
        format!(
            "gene:{}:{}:{}:{}",
            self.gene, self.burden_id, self.transcript_id, self.freq
        )
    }
}

/// Load burden definitions from a parquet file, directory, or glob pattern.
///
/// Directories and globs are read in parallel across files. Any per-file read
/// failure fails the whole load (fail-fast): a partial success would silently
/// drop entire masks, so the caller must see the error rather than a truncated
/// definition set.
pub(crate) fn load_burden_definitions(path: &Path) -> io::Result<Vec<BurdenDefinition>> {
    let files = resolve_input_files(path)?;
    if files.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("No parquet files found for burden path: {}", path.display()),
        ));
    }

    let per_file: Vec<Vec<BurdenDefinition>> = files
        .par_iter()
        .map(|file_path| {
            empiroar_core::cancel::check_cancelled_io()?;
            load_from_file(file_path).map_err(|e| {
                io::Error::new(
                    e.kind(),
                    format!(
                        "Failed to load burden definitions from {}: {}",
                        file_path.display(),
                        e
                    ),
                )
            })
        })
        .collect::<io::Result<_>>()?;

    Ok(per_file.into_iter().flatten().collect())
}

fn resolve_input_files(path: &Path) -> io::Result<Vec<std::path::PathBuf>> {
    let path_str = path.to_string_lossy();
    let has_glob = path_str.contains('*') || path_str.contains('?') || path_str.contains('[');

    if has_glob {
        return glob::glob(&path_str)
            .map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Invalid glob pattern '{}': {}", path_str, e),
                )
            })?
            .filter_map(Result::ok)
            .map(Ok)
            .collect();
    }

    if path.is_dir() {
        return std::fs::read_dir(path)?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|p| p.is_file() && p.extension().is_some_and(|ext| ext == "parquet"))
            .map(Ok)
            .collect();
    }

    Ok(vec![path.to_path_buf()])
}

fn load_from_file(file_path: &Path) -> io::Result<Vec<BurdenDefinition>> {
    let file = File::open(file_path)?;
    let mut reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
        .build()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let mut definitions = Vec::new();
    loop {
        empiroar_core::cancel::check_cancelled_io()?;
        let Some(batch_result) = reader.next() else {
            break;
        };
        let batch = batch_result.map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        definitions.extend(extract_definitions(&batch)?);
    }
    Ok(definitions)
}

fn extract_definitions(batch: &RecordBatch) -> io::Result<Vec<BurdenDefinition>> {
    let gene = string_column(batch, "gene")?;
    let burden_id = string_column(batch, "burden_id")?;
    let transcript_id = string_column(batch, "transcript_id")?;
    let freq = float_column(batch, "freq")?;
    let burden_positions = list_column(batch, "burden_positions_list")?;

    let mut definitions = Vec::with_capacity(batch.num_rows());
    for row in 0..batch.num_rows() {
        let positions_value = burden_positions.value(row);
        let positions = string_array_values(positions_value.as_ref());
        definitions.push(BurdenDefinition {
            gene: gene.value(row).to_string(),
            burden_id: burden_id.value(row).to_string(),
            transcript_id: transcript_id.value(row).to_string(),
            freq: freq.value(row),
            burden_positions: positions,
        });
    }
    Ok(definitions)
}

fn column<'a>(batch: &'a RecordBatch, name: &str) -> io::Result<&'a dyn Array> {
    batch
        .column_by_name(name)
        .map(|c| c.as_ref())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Missing '{}' column", name),
            )
        })
}

/// Wrapper providing owned string access over `StringArray`/`StringViewArray`.
enum StringColumn {
    Utf8(StringArray),
    Utf8View(StringViewArray),
}

impl StringColumn {
    fn value(&self, row: usize) -> &str {
        match self {
            StringColumn::Utf8(a) => a.value(row),
            StringColumn::Utf8View(a) => a.value(row),
        }
    }
}

fn string_column(batch: &RecordBatch, name: &str) -> io::Result<StringColumn> {
    let array = column(batch, name)?;
    if let Some(a) = array.as_any().downcast_ref::<StringArray>() {
        Ok(StringColumn::Utf8(a.clone()))
    } else if let Some(a) = array.as_any().downcast_ref::<StringViewArray>() {
        Ok(StringColumn::Utf8View(a.clone()))
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Column '{}' is not a string array", name),
        ))
    }
}

fn float_column(batch: &RecordBatch, name: &str) -> io::Result<Float64Array> {
    column(batch, name)?
        .as_any()
        .downcast_ref::<Float64Array>()
        .cloned()
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Column '{}' is not a Float64Array", name),
            )
        })
}

fn list_column(batch: &RecordBatch, name: &str) -> io::Result<ListArray> {
    column(batch, name)?
        .as_any()
        .downcast_ref::<ListArray>()
        .cloned()
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Column '{}' is not a ListArray", name),
            )
        })
}

fn string_array_values(array: &dyn Array) -> Vec<String> {
    if let Some(a) = array.as_any().downcast_ref::<StringArray>() {
        a.iter().flatten().map(|s| s.to_string()).collect()
    } else if let Some(a) = array.as_any().downcast_ref::<StringViewArray>() {
        a.iter().flatten().map(|s| s.to_string()).collect()
    } else {
        Vec::new()
    }
}
