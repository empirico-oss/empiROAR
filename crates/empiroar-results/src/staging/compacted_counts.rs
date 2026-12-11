//! Counts of partitions this repository has already compacted.
//!
//! Callers read these after `finalize`. A missing segment, or a `NULL`
//! sentinel, contributes nothing rather than a synthetic bucket.

use std::collections::HashMap;

use empiroar_storage::partition_encoding::{parse_partition_segment, PartitionValue};

use crate::record::ArrowResultRecord;

use super::StagingResultsRepository;

impl<T: ArrowResultRecord + Clone + Send + 'static> StagingResultsRepository<T> {
    /// Total count of compacted files written to final storage.
    ///
    /// Equals the number of unique partitions that had data. Call after
    /// `finalize()` for an accurate count.
    pub fn get_compacted_file_count(&self) -> u64 {
        self.completed_compactions.lock().unwrap().len() as u64
    }

    /// Count of compacted files grouped by the value of one partition column.
    ///
    /// Takes the column rather than hardcoding `sample_set_id`: this engine is
    /// record-agnostic — it serves GWAS, meta, and pheno-assoc, which partition
    /// by different columns — so baking one domain's column name into it was a
    /// layering violation. GWAS passes `partition_columns::SAMPLE_SET_ID`.
    ///
    /// Keys with no segment for `column` (meta is not partitioned by
    /// `sample_set_id`, for instance) contribute nothing, and a `NULL` sentinel
    /// segment is skipped rather than counted under a synthetic name.
    pub fn get_compacted_partitions_by_column(&self, column: &str) -> HashMap<String, u64> {
        let compacted = self.completed_compactions.lock().unwrap();
        let mut by_value: HashMap<String, u64> = HashMap::new();
        for key in compacted.iter() {
            if let Some(value) = partition_value_from_key(key, column) {
                *by_value.entry(value).or_insert(0) += 1;
            }
        }
        by_value
    }
}

/// Extract one partition column's value from a compacted partition key.
pub(super) fn partition_value_from_key(key: &str, column: &str) -> Option<String> {
    key.split('/')
        .find_map(|part| match parse_partition_segment(part) {
            Ok((parsed, PartitionValue::Value(value))) if parsed == column => {
                Some(value.to_string())
            }
            _ => None,
        })
}
