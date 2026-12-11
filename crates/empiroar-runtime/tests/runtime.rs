//! Runtime run errors, metadata schema, and resource profile tests.
//!
//! The logging tests live in-crate as a `#[cfg(test)]` module
//! (`src/logging/tests.rs`) because the applied-configuration tracker is
//! process-global state those tests must reset between
//! cases; see that module for the isolation contract.

#[path = "runtime/run_errors.rs"]
mod run_errors;

#[path = "runtime/row_adapter_test.rs"]
mod row_adapter_test;

#[path = "runtime/run_metadata_test.rs"]
mod run_metadata_test;

#[path = "runtime/metadata_schema_test.rs"]
mod metadata_schema_test;

#[path = "runtime/resource_profile_test.rs"]
mod resource_profile_test;
