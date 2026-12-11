//! Genotype call serialization module
//!
//! This module provides efficient serialization and deserialization capabilities
//! for genotype call data structures, particularly bitmap-based genotype representations
//! used in genetic analysis pipelines.
//!
//! # Architecture
//!
//! The module is organized around several key concepts:
//!
//! ## Core Traits
//! - `GenotypeSerializer`: Defines the interface for serializing and deserializing genotype call data
//!
//! ## Implementations
//! - `PortableGenotypeSerializer`: Default implementation using Roaring Bitmap's portable format
//!   for efficient storage and cross-platform compatibility
//!
//! # Usage
//!
//! The primary use case is serializing `ETXRoaringGenotype` structures which contain
//! bitmap representations of heterozygous calls, encoded-allele homozygotes, and missing calls
//! for efficient storage in Parquet files and other data formats.

mod class_overlap;
pub mod portable_scope;
pub mod serializers;
pub mod traits;

pub(crate) use class_overlap::ensure_disjoint_classes;
pub use class_overlap::GenotypeClassOverlap;
// Re-export all public items for convenience
pub use serializers::*;
pub use traits::*;

/// Test-only instrumentation hooks. Compiled out of release builds.
///
/// Used by RowFilter pushdown regression tests to assert that bitmap
/// deserialisation only happens for rows that pass the parquet predicate.
/// Enabled only in `#[cfg(test)]`; the call sites in `decode_batch_into_oriented`
/// and `decode_batch_into_genotype_batch` are similarly gated, so production
/// builds incur zero overhead.
#[cfg(test)]
pub mod testing {
    use std::cell::Cell;

    thread_local! {
        // Thread-local rather than a process-global atomic: the lib-test binary
        // runs every test concurrently, and *any* test that decodes a batch hits
        // `record_deserialize`. A shared global counter would let one test's
        // decodes leak into another's measurement (the RowFilter pushdown tests
        // assert an exact count), which surfaced as flaky failures under the
        // slower, more-interleaved llvm-cov coverage runs. Scoping the counter to
        // the calling thread isolates each test. The count-sensitive tests decode
        // tiny batches inline (`with_min_len(ROW_PAR_THRESHOLD)` keeps the
        // per-row `par_iter` on the caller's thread), so every increment they
        // care about lands on the same thread that reads it.
        static DESERIALIZE_COUNT: Cell<usize> = const { Cell::new(0) };
    }

    /// Increment the per-thread deserialise counter. Called from
    /// `decode_batch_into_oriented` and `decode_batch_into_genotype_batch`
    /// once per arrow row that the parquet reader hands back to us. With
    /// RowFilter active, the count equals (allowlist hits) instead of
    /// (row group size).
    pub fn record_deserialize() {
        DESERIALIZE_COUNT.with(|c| c.set(c.get() + 1));
    }

    /// Read the current deserialise count for the calling thread.
    pub fn deserialize_count() -> usize {
        DESERIALIZE_COUNT.with(Cell::get)
    }

    /// Reset the counter for the calling thread at the start of a test.
    pub fn reset_deserialize_count() {
        DESERIALIZE_COUNT.with(|c| c.set(0));
    }
}
