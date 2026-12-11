//! Generic partitioned result sinks: staging to local disk plus parallel
//! per-partition compaction into one file per partition on any
//! [`empiroar_storage::StorageBackend`].
//!
//! The engine is record-type agnostic via [`ArrowResultRecord`]. Domain crates
//! (GWAS, meta-analysis, pheno-analysis, causal-inference) implement that trait on
//! their own row types and reuse [`StagingResultsRepository`] and
//! [`PartitionConfig`] without forking the staging/consolidation logic.
//!
//! [`merge_by_partition`] is the other half of using that engine well: an engine whose
//! parallel axis differs from its partition axis must re-align the two *before*
//! staging, or the repository writes one file per row. That module carries the
//! measurement and the fix.

mod compacted_file_name;
mod partition_batch;
mod partition_config;
mod record;
mod staging;

#[cfg(test)]
mod test_record;

pub use compacted_file_name::CompactedFileName;
pub use partition_batch::{items_per_write_group, merge_by_partition, PartitionRows};
pub use partition_config::{
    InvalidPartitionColumns, MissingPartitionValue, PartitionConfig, PartitionConfigError,
};
pub use record::{verify_schema_alignment, ArrowResultRecord, ResultsRepository};
pub use staging::{CompactionRequest, StagingFinalizeProfile, StagingResultsRepository};
