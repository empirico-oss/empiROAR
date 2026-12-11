//! Deciding, once, what rows a tree sequence produces.
//!
//! The reference pass and the ingest pass must agree exactly on positions, REF/ALT
//! labelling and row order. Rather than documenting that as a convention, both
//! consume the same [`chrom_plan::ChromPlan`], and the ingest pass re-checks a
//! fingerprint the reference pass wrote down.

pub mod alleles;
pub mod chrom_plan;
pub mod chroms;
pub mod cohort;
pub mod isolation;
pub mod ploidy;
pub mod policy;
pub mod positions;

pub use alleles::{split_site, split_site_into, BiallelicRow, SiteMutation, SplitScratch};
pub use cohort::{ChromLayout, PlannedCohort, RunIrregularities, DEFAULT_CHROM};
pub use policy::{AlleleLabelling, PlanFingerprint, PlanFingerprintBuilder, PlanPolicy};
pub use positions::{PositionIrregularity, PositionMapper};
