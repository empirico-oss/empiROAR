//! Storage abstraction module for local filesystem and cloud storage.
//!
//! This module provides a unified interface for filesystem operations that works
//! with both local filesystems and cloud object stores (GCS and S3). It also
//! includes utilities for partitioned output, write modes, and work filtering.
//!
//! # Components
//!
//! - `StorageBackend`: Trait for filesystem operations (local and cloud)
//! - `WriteMode`: Enum for controlling output behavior (error, overwrite, append)
//! - `apply_write_mode`: shared write-mode preflight for one partition directory
//! - `WriteModeSupport::admit`: refuse a mode an output plan does not support,
//!   once, at a domain's entry point
//! - Partition scanning utilities for detecting existing partitions
//! - `PartitionWorkFilter`: Compute remaining work based on existing partitions
//! - `ShardHandle` / `RangeReader`: `Read + Seek` over one input shard, local or
//!   remote, so a format decoder never learns whether its bytes came from a file
//!   or an object store

pub mod backend;
mod conditional;
pub mod fileset;
mod gcs_builder;
mod gcs_resumable;
mod in_memory;
pub mod output_spool;
pub mod part_files;
pub mod partition_columns;
pub mod partition_encoding;
mod partition_scan;
mod partition_write;
mod path_overlap;
mod s3_builder;
pub mod s3_io_profiling;
mod scheme;
pub mod shard_glob;
pub mod shard_reader;
mod store_factory;
mod work_filter;
mod write_admission;
mod write_mode;

pub use backend::{
    accepted_storage_policy, configure_storage_policy, copy_file_from_local_chunked,
    create_storage_backend, create_storage_backend_from_store, error_is_not_found, file_exists,
    inject_storage_runtime, path_is_directory, read_text_file, retrying_store, storage_runtime,
    storage_runtime_state, LocalStorageBackend, ObjectStoreBackend, StorageBackend,
    StorageRuntimeError, StorageRuntimeState, StorageWorkers, StorageWorkersSource,
    COPY_CHUNK_BYTES,
};

pub use conditional::{ConditionalWriteError, ObjectVersion, VersionedRead};
pub use in_memory::InMemoryStorageBackend;
pub use partition_scan::{
    scan_existing_partitions, scan_existing_partitions_prefix_based,
    scan_existing_partitions_with_storage,
};
pub use partition_write::{PartitionMarker, PartitionWrite};
pub use path_overlap::{
    normalize_root, normalized_roots_overlap, refuse_overlapping_output, roots_overlap,
    RootOverlapError,
};
pub use scheme::{
    is_remote, parent_dir, parse_remote, scheme_of, strip_scheme_and_bucket, RemoteLocation, Scheme,
};
pub use shard_glob::{expand_shard_glob, scan_prefix_for_pattern};
pub use shard_reader::{
    open_shard, RangeReader, ReadSeek, RemoteAccess, ShardHandle, DEFAULT_READ_BLOCK_BYTES,
};
pub use store_factory::{
    build_object_store, build_prefixed_object_store, default_client_options, REMOTE_CONNECT_TIMEOUT,
};
/// The Tokio runtime type behind [`storage_runtime`], re-exported so direct
/// object-store callers can name the handle the checked owner hands out
/// without taking a direct `tokio` dependency.
pub use tokio::runtime::Runtime as StorageRuntime;
pub use work_filter::{
    compute_skip_manifest, PartitionWorkFilter, WorkManifest, WorkSummary, ALL_PARTITIONS_EXIST_LOG,
};
pub use write_admission::{AdmittedWritePlan, UnsupportedWriteMode, WriteModeSupport};
pub use write_mode::{
    apply_write_mode, clear_analysis_output, is_run_log_dir_name, WriteMode, WriteModeAction,
    WriteModeError,
};
