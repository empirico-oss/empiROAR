//! Shared parquet-write primitives for the empiroar workspace.
//!
//! Every crate that emits parquet configures compression and column encodings
//! through [`ParquetWriteOptions`], and every "small result table, one file per
//! partition" write goes through [`write_parquet_table`], or through
//! [`prepare_parquet_table`] when the batch is expensive enough that it should
//! only be built once the write-mode preflight has cleared the partition. The
//! alternative — what this crate replaces — was a hand-rolled `ArrowWriter` plus
//! a copy of the write-mode match at each site, with seven of them silently
//! inheriting parquet-rs' `UNCOMPRESSED` default.
//!
//! # Layering
//!
//! This is a leaf crate: `arrow`, `parquet`, `log`, and `empiroar-storage` only.
//! It therefore sits *below* both `empiroar-runtime` and `empiroar-results` and
//! is reachable from every write site. Homing these primitives in
//! `empiroar-results` instead would have created a cycle
//! (`empiroar-runtime` → `empiroar-results` → `empiroar-runtime`) and forced
//! `genetic-utils`, `ld`, and `wgr` to compile the staging engine they do not
//! use.
//!
//! For an unbounded stream that must land in one file, use
//! [`ParallelParquetSink`]; to split that stream into row-bounded
//! `<column>=<value>/part-NNNN.parquet` shards, use [`PartitionedShardSink`].
//!
//! # What lives elsewhere
//!
//! - High-volume streaming writes with staging and compaction:
//!   `empiroar-results`.
//! - Concurrent multi-process append to a shared dataset with one
//!   `metadata.json`: genotype-io's metadata-CAS + `.claim` model.
//! - Write-mode policy against a partition directory:
//!   [`empiroar_storage::apply_write_mode`], which is arrow-free so the convert
//!   planner and variant-filter claim path can use it too.

pub mod batch;
pub mod error;
pub mod options;
pub mod parallel_sink;
pub mod partitioned_sink;
pub mod schema;
pub mod table_write;

pub use batch::record_batch_by_name;
pub use error::{ParquetWriteError, SchemaError};
pub use options::{DictionaryPolicy, ParquetCompression, ParquetWriteOptions};
pub use parallel_sink::{CancellationClose, ParallelParquetSink};
pub use partitioned_sink::{PartitionedShardSink, RollingShardWriter};
pub use schema::PartitionedSchema;
pub use table_write::{
    prepare_parquet_table, write_parquet_table, PreparedTableWrite, TableWrite, WriteOutcome,
};
