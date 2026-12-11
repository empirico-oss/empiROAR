//! Validation-only reference: sequential priority-MIS over the
//! windowed-r2 conflict graph.
//!
//! Purpose: provide a canonical, obviously-correct algorithm so we can
//! test the conjecture "greedy window-sweep == priority MIS,
//! priority = (MAF, earlier seq)" against
//! [`super::sweep::resolve_graph`] and against the cached golden
//! kept-sets — before committing to a parallel-rounds engine
//! built on that conjecture.
//!
//! Algorithm:
//! 1. Invert the [`ConflictGraph`]'s forward-only successor lists into a
//!    symmetric adjacency `adj[v] = { u : (u,v) in conflict graph }`.
//!    Each forward edge `(anchor, partner)` contributes both
//!    `partner ∈ adj[anchor]` and `anchor ∈ adj[partner]`.
//! 2. Sort all seqs descending by priority. Higher priority wins; ties
//!    resolved by smaller seq. The priority predicate intentionally
//!    mirrors [`super::pair_rule::decide_pair`] exactly — including the
//!    same tie slop on the MAF margin — so that any divergence
//!    we observe is the algorithm's, not a tiebreak rounding artifact.
//! 3. Sweep in priority order: each undecided node becomes a survivor
//!    and removes all its still-undecided neighbors. The result is the
//!    unique maximal independent set with the "highest priority always
//!    wins" property.
//!
//! Returns the alive mask, ready to be diffed against
//! [`super::sweep::ScanOutputs::alive`].
//!
//! Not wired into production dispatch (`#[cfg(test)]` only); lives next
//! to the engines so test code under [`super::tests`] can call it
//! through the existing module hierarchy without re-exposing any
//! crate-internal API.

use std::cmp::Ordering;

use super::model::{ConflictGraph, VariantMeta};
use super::pair_rule::priority_higher;

/// Decide which of two variants has higher priority. Returns
/// `Ordering::Greater` if `a` beats `b`. Mirrors
/// [`super::pair_rule::decide_pair`] exactly: `a` wins iff `a.maf`
/// strictly dominates `b.maf` past the tie slop, with ties
/// broken by smaller seq (i.e. earlier position, since seq is monotonic
/// with position per chromosome).
///
/// Total order on real-data MAFs (biobank-scale MAC step ~1.1e-6 is eight orders of
/// magnitude wider than the tie slop (2^-45 ≈ 2.8e-14), so its band is
/// effectively unreachable on the production fixture). Adversarial
/// floats within the slop can in principle violate transitivity at the
/// limit; if fuzz tests trip that, it surfaces as a divergence here AND
/// in `decide_pair`, which is itself useful information.
fn priority_cmp(a_seq: usize, a_maf: f64, b_seq: usize, b_maf: f64) -> Ordering {
    // Delegates to the shared [`super::pair_rule::priority_higher`] total
    // order so the reference and the parallel MIS engine cannot drift.
    if priority_higher(a_seq, a_maf, b_seq, b_maf) {
        Ordering::Greater
    } else if priority_higher(b_seq, b_maf, a_seq, a_maf) {
        Ordering::Less
    } else {
        Ordering::Equal
    }
}

/// Run sequential priority MIS over the conflict graph. Returns the
/// alive mask `alive[seq] == true` iff `seq` is kept.
///
/// Output shape matches [`super::sweep::ScanOutputs::alive`] for
/// direct equality comparison.
#[cfg(test)]
pub(super) fn priority_mis(graph: &ConflictGraph, variant_meta: &[VariantMeta]) -> Vec<bool> {
    let n = variant_meta.len();
    debug_assert_eq!(n, graph.len(), "graph and meta length must agree");

    // Step 1: symmetric adjacency. Forward edges only flow earlier->later,
    // so each (anchor, partner) edge becomes two adjacency entries. Build
    // into Vec<Vec<usize>>; cheap relative to the rest of validation work.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for anchor in 0..n {
        for edge in graph.successors_of(anchor) {
            adj[anchor].push(edge.partner_seq);
            adj[edge.partner_seq].push(anchor);
        }
    }

    // Step 2: sort seqs by priority, descending (highest first).
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        // Reverse: we want descending, so swap a/b.
        priority_cmp(b, variant_meta[b].maf, a, variant_meta[a].maf)
    });

    // Step 3: sweep. `removed` short-circuits once a higher-priority
    // neighbor has claimed a seq. Survivors stamp every neighbor as
    // removed exactly once; the canonical priority-MIS invariant
    // ("highest priority always survives among any clique") holds by
    // construction.
    let mut kept = vec![false; n];
    let mut removed = vec![false; n];
    for v in order {
        if removed[v] {
            continue;
        }
        kept[v] = true;
        for &u in &adj[v] {
            removed[u] = true;
        }
    }
    kept
}
