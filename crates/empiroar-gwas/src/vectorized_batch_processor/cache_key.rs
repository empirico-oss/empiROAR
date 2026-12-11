//! Covariate-eligible planner cache identity.
//!
//! Equality is the sample-set id plus the shared ancestry `Arc` allocation.
//! Equal bitmap contents from a different allocation miss.

use std::sync::Arc;

use croaring::Bitmap;

/// Cache identity for one covariate-eligible planner mask.
///
/// `sample_set_id` is stored separately so a clear can drop every ancestry
/// key for that set. `ancestry` is `None` when no bitmap was supplied.
/// Otherwise it is the `Arc` the sample set fills once and the block loop
/// passes through `with_shared_ancestry_filter`. That loop does not clone
/// the bitmap. Equal contents from a different allocation miss, which is
/// correct, and the production caller reuses the allocation so later blocks
/// hit.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct CovariateEligibleCacheKey {
    pub(super) sample_set_id: String,
    ancestry: Option<AncestryBitmapId>,
}

/// Identity of one ancestry bitmap allocation. Pointer identity of a borrowed
/// `&Bitmap` is not used: the block loop shares the sample set's `Arc`.
/// Equality is that allocation.
#[derive(Debug, Clone)]
pub(super) struct AncestryBitmapId {
    bitmap: Arc<Bitmap>,
}

impl PartialEq for AncestryBitmapId {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.bitmap, &other.bitmap)
    }
}

impl Eq for AncestryBitmapId {}

impl std::hash::Hash for AncestryBitmapId {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.bitmap).hash(state);
    }
}

impl CovariateEligibleCacheKey {
    pub(super) fn new(sample_set_id: &str, ancestry: Option<AncestryBitmapId>) -> Self {
        Self {
            sample_set_id: sample_set_id.to_string(),
            ancestry,
        }
    }
}

impl AncestryBitmapId {
    pub(super) fn of(bitmap: Arc<Bitmap>) -> Self {
        Self { bitmap }
    }
}
