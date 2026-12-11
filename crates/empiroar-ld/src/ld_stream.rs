//! Shared streaming / QC / pack pipeline for windowed LD work.
//!
//! Both the LD-prune engine ([`crate::ld_prune`]) and the window-LD pairwise
//! reporter ([`crate::parquet_ld`]) need the same per-chromosome streaming
//! primitive: decode Roar blocks (optionally prefetched on a background
//! thread), sort within block, evaluate per-sample-set variant QC, assign a
//! monotonic per-chromosome `seq`, and (when the dense fast path is on)
//! build packed bit-planes + bitset-missing structures so each pair routes
//! to the cheapest bit-identical kernel.
//!
//! That pipeline grew up inside `ld_prune` (where it is still defined). This
//! module is the crate-visible facade that re-exports the genuinely
//! prune-agnostic pieces so the reporter can reuse them verbatim rather than
//! maintaining a second, drift-prone decode path. The prune-specific types
//! ([`crate::ld_prune::model::ChromContext`], the conflict graph, the
//! strategies) intentionally stay private to `ld_prune`.

pub(crate) use crate::ld_prune::kernel::{
    classify_pair, classify_pair_icld, pair_ld_metrics_icld, pair_ld_metrics_signed_icld,
    pair_ld_metrics_signed_with_planes, pair_ld_metrics_with_planes, pair_r2_icld,
    pair_r2_with_planes, PairCounters,
};
pub(crate) use crate::ld_prune::model::PreparedVariant;
pub(crate) use crate::ld_prune::source::{decode_block_range, decode_block_range_counted};
