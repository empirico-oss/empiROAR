//! Per-sample quality metrics with Hail `hl.sample_qc` parity.
//!
//! One pass over genotypes serves every sample set. Per-variant work touches
//! only het, stored-hom, and missing carriers; see [`accumulator`] for how
//! hom-ALT calls on complemented rows are recovered without being visited, and
//! [`slots`] for how accumulator memory is bounded.

mod accumulator;
mod allele_type;
#[cfg(test)]
mod equivalence_tests;
#[cfg(test)]
#[path = "../tests/variant/scoped_decode_sample_qc.rs"]
mod scoped_decode_sample_qc;

mod kernel;
mod runner;
mod sliced;
mod slots;

pub use accumulator::{SampleQcCounts, VariantTotals};
pub use allele_type::AlleleBucket;
pub use runner::{run_sample_qc, SampleQcOutcome, SampleQcRunnerConfig};
pub use slots::{BudgetSource, BudgetTooSmall, MemoryBudget, SlotPlan};
