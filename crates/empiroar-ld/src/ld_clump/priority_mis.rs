//! Deterministic parallel priority maximal-independent-set clump-lead
//! selection.
//!
//! The clump lead set is the lexicographically-first MIS of the
//! lead-eligible conflict graph under `(p asc, seq asc)` priority. This
//! engine computes it in two phases:
//!
//! 1. **Parallel conflict-graph build.** For each lead-eligible variant,
//!    find its in-window lead-eligible neighbours with `r2 > clump_r2`.
//!    The expensive exact-r² work fans out across rayon; forward edges
//!    (`b_seq > a_seq`) are computed once and mirrored into a symmetric
//!    adjacency list.
//! 2. **Priority-MIS rounds (Jones–Plassmann).** Each round, every
//!    still-undecided vertex that outranks all of its undecided neighbours
//!    is admitted to the MIS (a "local maximum"); its undecided neighbours
//!    are then removed. A strict total priority order guarantees no two
//!    adjacent vertices are admitted in the same round and that the
//!    highest-priority undecided vertex is always admitted, so the loop
//!    makes progress every round and converges to the **same** lead set as
//!    the sequential greedy ([`super::greedy`]), independent of thread
//!    count.

use rayon::prelude::*;

use super::model::{priority_higher, ChromClumpContext, ChromosomeClumper, LeadSelection};

const UNDECIDED: u8 = 0;
const KEPT: u8 = 1;
const REMOVED: u8 = 2;

/// Dispatch tag for the parallel priority-MIS strategy.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct PriorityMisClumper;

/// One forward conflict edge discovered in phase 1 (`a_local < b_local` in
/// lead-eligible-local index space).
struct ForwardEdge {
    a_local: usize,
    b_local: usize,
}

impl ChromosomeClumper for PriorityMisClumper {
    fn select_leads(&self, ctx: &ChromClumpContext<'_>) -> LeadSelection {
        let n = ctx.variants.len();
        // Lead-eligible variants, ascending seq (== position) order.
        let le: Vec<usize> = (0..n).filter(|&i| ctx.lead_eligible[i]).collect();
        let n_le = le.len();
        let mut is_lead = vec![false; n];
        if n_le == 0 {
            return LeadSelection {
                is_lead,
                comparisons: 0,
                r2_bound_skipped: 0,
            };
        }

        // Map global seq -> lead-eligible-local index for in-window filtering.
        let mut local_of: Vec<usize> = vec![usize::MAX; n];
        for (local, &seq) in le.iter().enumerate() {
            local_of[seq] = local;
        }

        // Phase 1: parallel forward-edge discovery. Each lead-eligible
        // variant scans its in-window lead-eligible neighbours with a
        // greater seq and records edges above the r² threshold.
        let per_vertex: Vec<(Vec<ForwardEdge>, u64, u64)> = (0..n_le)
            .into_par_iter()
            .map(|a_local| {
                let a_seq = le[a_local];
                // Forward window: `(a_seq, hi]`. `window_bounds` guarantees
                // `hi < n` and `lo <= a_seq`, so the lower bound never binds.
                let (_, hi) = ctx.window_bounds(a_seq);
                let mut edges = Vec::new();
                let mut comparisons = 0u64;
                let mut r2_bound_skipped = 0u64;
                let mut b_seq = a_seq + 1;
                while b_seq <= hi {
                    let b_local = local_of[b_seq];
                    if b_local != usize::MAX {
                        // b_seq is lead-eligible.
                        if ctx.r2_bound_skips(a_seq, b_seq) {
                            r2_bound_skipped += 1;
                        } else {
                            let r2 = ctx.pair_r2(a_seq, b_seq);
                            comparisons += 1;
                            if ctx.is_edge(r2) {
                                edges.push(ForwardEdge { a_local, b_local });
                            }
                        }
                    }
                    b_seq += 1;
                }
                (edges, comparisons, r2_bound_skipped)
            })
            .collect();

        let mut comparisons = 0u64;
        let mut r2_bound_skipped = 0u64;
        let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); n_le];
        for (edges, c, s) in &per_vertex {
            comparisons += c;
            r2_bound_skipped += s;
            for e in edges {
                adjacency[e.a_local].push(e.b_local);
                adjacency[e.b_local].push(e.a_local);
            }
        }

        // Phase 2: deterministic priority-MIS rounds.
        let mut state = vec![UNDECIDED; n_le];
        let priority_of = |local: usize| (le[local], ctx.p_by_seq[le[local]]);
        loop {
            // Parallel decide: a vertex is admitted this round iff it
            // outranks every still-undecided neighbour (reads a frozen
            // snapshot of `state`).
            let admit: Vec<bool> = (0..n_le)
                .into_par_iter()
                .map(|i| {
                    if state[i] != UNDECIDED {
                        return false;
                    }
                    let (i_seq, i_p) = priority_of(i);
                    adjacency[i].iter().all(|&j| {
                        if state[j] != UNDECIDED {
                            true
                        } else {
                            let (j_seq, j_p) = priority_of(j);
                            priority_higher(i_seq, i_p, j_seq, j_p)
                        }
                    })
                })
                .collect();

            // Serial apply (sole writer): admit local maxima and remove
            // their undecided neighbours.
            let mut changed = false;
            for i in 0..n_le {
                if admit[i] && state[i] == UNDECIDED {
                    state[i] = KEPT;
                    changed = true;
                    // Remove i's still-undecided neighbours. The immutable
                    // borrow of `adjacency` is disjoint from the `state` writes.
                    for &j in &adjacency[i] {
                        if state[j] == UNDECIDED {
                            state[j] = REMOVED;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        for (local, &s) in state.iter().enumerate() {
            if s == KEPT {
                is_lead[le[local]] = true;
            }
        }

        LeadSelection {
            is_lead,
            comparisons,
            r2_bound_skipped,
        }
    }
}
