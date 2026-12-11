//! Storage backend, write mode, partition scan, and work filter tests.

#[path = "storage/backend_test.rs"]
mod backend_test;

#[path = "storage/conditional_write_test.rs"]
mod conditional_write_test;

#[path = "storage/write_mode_test.rs"]
mod write_mode_test;

#[path = "storage/partition_write_test.rs"]
mod partition_write_test;

#[path = "storage/partition_scan_test.rs"]
mod partition_scan_test;

#[path = "storage/work_filter_test.rs"]
mod work_filter_test;

#[path = "storage/legacy_dataset_tiers_test.rs"]
mod legacy_dataset_tiers_test;

#[path = "storage/shard_reader_test.rs"]
mod shard_reader_test;

#[path = "storage/output_spool_test.rs"]
mod output_spool_test;

#[path = "storage/fileset_test.rs"]
mod fileset_test;
