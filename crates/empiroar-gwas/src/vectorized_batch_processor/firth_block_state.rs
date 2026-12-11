use std::sync::Arc;

use crate::entities::GwasError;

/// Outcome of resolving the Firth state for a single
/// `(phenotype, sample_set, chromosome)` triplet at block setup.
///
/// Built once per phenotype in the score-path block-setup pass and consumed
/// by every variant of that phenotype inside the parallel pair iterator.
/// The precompute-failure case is preserved as a distinct variant so per-row
/// consumers can stamp the canonical triplet-level cause without re-probing
/// the failure DashMap on the hot path.
pub(super) enum FirthBlockState {
    /// The block's projection holds the pair's Firth null state, gathered
    /// once with the projection and shared by every block and reprocess
    /// target that reads that projection from its home; a transient
    /// projection serves its own block only.
    OnProjection,

    /// The projection holds no usable Firth null state (a projection sample
    /// has no finite Firth offset): the error every Firth row of the pair
    /// carries, built once.
    Unavailable { error: Arc<GwasError> },

    /// Firth null precompute failed for this triplet during precompute.
    /// The reason is preserved so per-row consumers can attach it to
    /// `error_details` without re-probing the failure DashMap on the
    /// hot path.
    PrecomputeFailed { reason: Arc<str> },

    /// Firth fallback is disabled for this run (configuration), or the pair
    /// has no Firth null fit and no recorded Firth precompute failure. Per-row
    /// consumers must not branch into the Firth path on this state.
    Disabled,
}
