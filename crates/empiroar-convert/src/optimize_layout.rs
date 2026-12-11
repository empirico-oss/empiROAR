//! Layout optimization for `.roar` datasets.
//!
//! Layout optimization is a stage in any input-format-to-roar conversion: it
//! rewrites the output's `metadata.json:sample_ids` so that a downstream
//! cohort filter `S` (master ∩ ancestry ∩ ¬phenotype.missing) collapses to a
//! `run` container instead of a sparse bitmap. Primary order is by
//! sample-set membership (each declared sample set becomes a contiguous
//! block); secondary order within a block is supplied by an
//! [`OrderingStrategy`] (typically a Hilbert-curve index over a handful of
//! covariates).
//!
//! Architectural shape:
//!
//! - [`SamplePermutation`] is the **sole value object** that represents a
//!   new sample ordering. It holds both the ordered ID list (consumed by
//!   the metadata writer) and a `CachedSampleFilter` (consumed by the
//!   per-variant bitmap remap). Collaborators borrow either view; nothing
//!   else tracks the order.
//! - [`OrderingStrategy`] is the extension slot for *how* to compute an
//!   ordering. New strategies plug in as new impls; the orchestrator does
//!   not change.
//! - `ReorderingGenotypeSource` (sibling submodule) decorates any
//!   `GenotypeBatchSource` with a per-batch bitmap remap driven by a single
//!   `SamplePermutation`. The decorator is optional — when no optimization
//!   inputs are supplied, the convert pipeline routes around it.
//!
//! See "Layout Optimization" in `docs/user-guide/convert.md` for when
//! reordering helps and the user-facing CLI.

use std::error::Error;
use std::fmt;

mod hilbert;
mod ordering_strategy;
mod permutation;
mod reordering_source;
mod resolution;

pub use ordering_strategy::{
    CovariateView, HilbertCurveStrategy, OrderingError, OrderingStrategy, SingleCovariateStrategy,
};
pub use permutation::SamplePermutation;
pub use reordering_source::ReorderingGenotypeSource;
pub use resolution::{
    LayoutOptimization, LayoutOptimizationRequest, LayoutOptimizationSpec, NO_INPUTS_WARNING,
};

/// Errors produced by the layout-optimization pipeline. Distinguished from
/// generic conversion errors so the CLI can surface precise validation
/// messages when sample-set inputs are misshapen.
#[derive(Debug)]
pub enum OptimizeError {
    /// A sample ID in a supplied group is not in the dataset's master
    /// sample list. Carries the offending ID for diagnostics.
    UnknownSampleId(String),
    /// A sample ID appears more than once across the supplied groups.
    DuplicateSampleId(String),
    /// The set union of supplied groups does not cover every master sample.
    MissingMasterSamples { missing: usize, total: usize },
    /// The supplied group structure has the wrong total size.
    SizeMismatch { supplied: usize, expected: usize },
}

impl fmt::Display for OptimizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownSampleId(id) => write!(
                f,
                "sample id '{id}' is not present in the dataset's master sample list"
            ),
            Self::DuplicateSampleId(id) => {
                write!(f, "sample id '{id}' appears more than once across groups")
            }
            Self::MissingMasterSamples { missing, total } => write!(
                f,
                "supplied groups cover only {} of {} master samples; \
                 every master sample must appear exactly once",
                total - missing,
                total
            ),
            Self::SizeMismatch { supplied, expected } => write!(
                f,
                "supplied groups contain {} samples but the master list has {}",
                supplied, expected
            ),
        }
    }
}

impl Error for OptimizeError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimize_error_display_names_offending_id() {
        assert_eq!(
            OptimizeError::UnknownSampleId("zz".into()).to_string(),
            "sample id 'zz' is not present in the dataset's master sample list"
        );
        assert_eq!(
            OptimizeError::DuplicateSampleId("aa".into()).to_string(),
            "sample id 'aa' appears more than once across groups"
        );
    }

    #[test]
    fn optimize_error_display_reports_coverage_and_size() {
        // MissingMasterSamples prints (total - missing) covered of total.
        assert_eq!(
            OptimizeError::MissingMasterSamples {
                missing: 3,
                total: 10,
            }
            .to_string(),
            "supplied groups cover only 7 of 10 master samples; \
             every master sample must appear exactly once"
        );
        assert_eq!(
            OptimizeError::SizeMismatch {
                supplied: 4,
                expected: 6,
            }
            .to_string(),
            "supplied groups contain 4 samples but the master list has 6"
        );
    }
}
