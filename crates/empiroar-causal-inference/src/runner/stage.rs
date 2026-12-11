//! What identifies a causal stage, and the run facilities every stage shares.
//!
//! # Why a stage needs an identity of its own
//!
//! This crate's shape is one entry point per topology — see [`super::run_config`] — and
//! [`CausalRunConfig`](super::CausalRunConfig) deliberately invites a caller to run
//! several of them under **one run id**, because that is what makes their sidecars
//! joinable. That invitation is what makes a stage identity load-bearing rather than
//! decorative: the sidecar's filename is `<prefix>__<run_id>.jsonl`, so two stages
//! sharing a run id and an output root and a prefix write *the same file*, and the
//! second either overwrites the first or is refused by it.
//!
//! One [`RunKind`] per stage for both the discriminant and the prefix removes the
//! collision by construction. This follows meta-analysis's `MetaMethodDescriptor`,
//! which carries `analysis_type` and `metadata_file_prefix` for the same reason: two
//! analyses from one crate writing into one output root.
//!
//! # What is shared, and what is deliberately not
//!
//! The envelope is identical for every stage and is written by the run's
//! [`RunSession`](empiroar_runtime::run_metadata::RunSession) from the stage's
//! [`RunKind`] and the annotations on [`CausalRunConfig`](super::CausalRunConfig).
//! Each stage supplies only its own `analysis_specific` payload.
//!
//! What is *not* shared is the payload: a stage's parameters, counts, and timings are
//! the stage's own, and a struct holding the union of every stage's fields would report
//! zeros for whichever stage did not run. See [`super::metadata`] for the pairwise one.

use empiroar_runtime::run_errors::ErrorSummary;
use empiroar_runtime::run_metadata::RunKind;
use serde::{Deserialize, Serialize};

use crate::error::CausalErrorKind;

/// The pairwise-MR stage, driven by [`run_pairwise_mr`](super::run_pairwise_mr).
///
/// Named for the topology rather than for the crate. `causal_mr` would have been the
/// obvious choice and is the wrong one: a multi-environment stage is also MR, so the
/// name would stop discriminating exactly when the second stage arrives — which is the
/// moment the discriminant starts being read.
pub const PAIRWISE_MR_STAGE: RunKind = RunKind::new("causal_pairwise_mr", "causal_pairwise_mr");

/// Every stage this crate can run.
///
/// Exists for the uniqueness test below and for a reader enumerating the sidecars an
/// output root may hold. Append a stage here when you add one; the test is what turns
/// forgetting into a failure rather than a collision.
pub const ALL_STAGES: &[RunKind] = &[PAIRWISE_MR_STAGE];

/// The error-summary shape this crate drains into, over whatever work unit a stage keys.
///
/// Generic in the work unit because that is the part a stage chooses: the pairwise stage
/// keys on the exposure (see [`CausalWorkUnit`](super::CausalWorkUnit) for the O(K²)
/// argument that forced it), and a network stage's unit is neither an exposure nor a
/// pair. What every stage shares is the kind and the empty context, which is what this
/// alias fixes.
pub type CausalErrorSummary<W> = ErrorSummary<W, CausalErrorKind, ()>;

/// How a stage's wall clock divides, in the three parts every stage has.
///
/// Shared rather than per stage because the split is structural: a stage reads and
/// computes, then it compacts and uploads, and the difference between those two is what
/// an operator needs to know before tuning either. Only the *meaning* of
/// [`Self::fit_seconds`] varies — pair fits here, a network solve in a recovery stage —
/// and that is a matter of which stage wrote the document, which the discriminant
/// already says.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CausalTiming {
    pub total_seconds: f64,
    /// The stage's compute phase: everything from its first source read to its last
    /// estimate. For the pairwise stage that is where both the O(K) per-exposure loads
    /// and the O(K²) per-pair loads live.
    pub fit_seconds: f64,
    /// Compaction and upload, i.e. `finalize`.
    pub write_seconds: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// The property this module exists for. Two stages sharing a run id must not resolve
    /// to one filename, and the discriminant a reader switches on must identify exactly
    /// one stage. Both are asserted over [`ALL_STAGES`] so adding a stage that reuses
    /// either string fails here rather than by overwriting a sidecar in production.
    #[test]
    fn no_two_stages_share_a_discriminant_or_a_sidecar_path() {
        let discriminants: HashSet<&str> = ALL_STAGES.iter().map(|s| s.analysis_type()).collect();
        assert_eq!(
            discriminants.len(),
            ALL_STAGES.len(),
            "a repeated analysis_type makes the discriminant unparseable"
        );

        let names: HashSet<String> = ALL_STAGES.iter().map(|s| s.file_name("run-1")).collect();
        assert_eq!(
            names.len(),
            ALL_STAGES.len(),
            "two stages under one run id would overwrite each other's sidecar"
        );
    }

    #[test]
    fn the_pairwise_sidecar_is_named_for_the_stage_and_the_run() {
        assert_eq!(PAIRWISE_MR_STAGE.analysis_type(), "causal_pairwise_mr");
        assert_eq!(
            PAIRWISE_MR_STAGE.file_name("run-1"),
            "causal_pairwise_mr__run-1.jsonl"
        );
    }
}
