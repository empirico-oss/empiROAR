//! Per-partition counts. Not a second retention filter.
//!
//! `rows_read` is the parquet file row count, including row groups the p-value
//! statistics skip. `rows_p_kept` is what the sink writes. MAC and hit counts
//! are subsets of those written rows.

use std::collections::BTreeMap;

use arrow::array::{Array, AsArray, Float64Array};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use serde::Serialize;

use crate::error::FilterError;
use crate::plan::InputPartition;

/// What one partition scan returns besides the batches it wrote.
pub struct ScanOutcome {
    pub funnel: PartitionFunnel,
}

/// One opened partition. A missing directory is not a funnel row.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PartitionFunnel {
    pub sample_set_id: String,
    pub phenotype_id: String,
    pub chrom: String,
    /// Rows in the opened files, before the p filter.
    pub rows_read: u64,
    /// Rows with a non-null finite headline p.
    pub rows_with_p: u64,
    /// `rows_with_p` whose `error_kind` is null. Meta has no `error_kind`.
    pub rows_without_error: u64,
    /// Passed the p-threshold and `--where`. These are the written rows.
    pub rows_p_kept: u64,
    /// Subset of `rows_p_kept` with `passes_mac`. A count, not a drop.
    pub rows_mac_kept: u64,
    /// Subset of `rows_mac_kept` at or below each `--hit-thresholds` token.
    pub hits_at: BTreeMap<String, u64>,
}

impl PartitionFunnel {
    pub fn new(partition: &InputPartition, hit_keys: &[String]) -> Self {
        Self {
            sample_set_id: partition.sample_set_id.clone(),
            phenotype_id: partition.phenotype_id.clone(),
            chrom: partition.chrom.clone(),
            rows_read: 0,
            rows_with_p: 0,
            rows_without_error: 0,
            rows_p_kept: 0,
            rows_mac_kept: 0,
            hits_at: hit_keys.iter().map(|key| (key.clone(), 0)).collect(),
        }
    }

    pub fn add_file_rows(&mut self, rows: u64) {
        self.rows_read += rows;
    }

    /// Finite headline-p rows from parquet null counts, including rows the
    /// p-threshold later drops. Error presence is not in those statistics,
    /// so `rows_without_error` stays at `rows_with_p` until a decoded batch
    /// subtracts its error rows.
    pub fn note_rows_with_p(&mut self, rows: u64) {
        self.rows_with_p += rows;
        self.rows_without_error += rows;
    }

    /// Finite-p error rows the retention predicate dropped. Called once the
    /// reader has finished, because the predicate runs during decode.
    pub fn note_dropped_errors(&mut self, rows: u64) {
        self.rows_without_error = self.rows_without_error.saturating_sub(rows);
    }

    /// Error rows among p-cut survivors, before `--where`. `rows_with_p` was
    /// already taken from statistics. Rows the p cut drops are subtracted by
    /// `note_dropped_errors`. An error row `--where` later drops is still an
    /// error row. A finite-p row with no `error_kind` stays in the count.
    pub fn observe_survivors(&mut self, batch: &RecordBatch) -> Result<(), FilterError> {
        let Some(error) = batch.column_by_name("error_kind") else {
            return Ok(());
        };
        for index in 0..batch.num_rows() {
            if !error.is_null(index) {
                self.rows_without_error = self.rows_without_error.saturating_sub(1);
            }
        }
        Ok(())
    }

    /// Count a written row. `p_value` already passed the retention bound.
    pub fn observe_kept(
        &mut self,
        p_value: f64,
        passes_mac: bool,
        hit_thresholds: &[(String, f64)],
    ) {
        self.rows_p_kept += 1;
        if !passes_mac {
            return;
        }
        self.rows_mac_kept += 1;
        for (token, bound) in hit_thresholds {
            if p_value <= *bound {
                *self.hits_at.entry(token.clone()).or_insert(0) += 1;
            }
        }
    }
}

pub(crate) fn headline_p(batch: &RecordBatch, name: &str) -> Result<Float64Array, FilterError> {
    let array = batch.column_by_name(name).ok_or_else(|| FilterError::Io {
        message: format!("input batch is missing column {name}"),
    })?;
    let casted = match array.data_type() {
        DataType::Float64 => {
            return Ok(array
                .as_primitive::<arrow::datatypes::Float64Type>()
                .clone())
        }
        DataType::Float32 => cast(array, &DataType::Float64).map_err(|error| FilterError::Io {
            message: format!("{name}: {error}"),
        })?,
        other => {
            return Err(FilterError::Io {
                message: format!("{name} must be Float64 or Float32, got {other}"),
            })
        }
    };
    Ok(casted
        .as_primitive::<arrow::datatypes::Float64Type>()
        .clone())
}

pub(crate) fn p_at(values: &Float64Array, index: usize) -> Option<f64> {
    values.is_valid(index).then(|| values.value(index))
}

/// Counts finite-p `error_kind` rows the retention predicate drops.
///
/// The arrow row filter owns the predicate and runs it while decoding.
/// `observe_survivors` never sees those dropped rows, so the scan reads
/// this counter after the reader finishes.
#[derive(Clone, Debug, Default)]
pub(crate) struct DroppedErrorCount {
    inner: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl DroppedErrorCount {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn add(&self, rows: u64) {
        self.inner
            .fetch_add(rows, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn get(&self) -> u64 {
        self.inner.load(std::sync::atomic::Ordering::Relaxed)
    }
}
