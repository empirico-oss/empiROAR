//! Pair-probe adapters for [`super::sweep`].
//!
//! The sweep owns cursor rules and who-dies. A [`ConflictWalk`] only
//! answers: from this scanner's resume point, what is the next
//! above-threshold live partner inside the current window (and its r²)?
//! Generic monomorphization keeps the graph edge walk and the live r²
//! kernel inlined — no `dyn` on the per-pair path.

use crate::ld_prune::R2BoundSkip;
use std::collections::VecDeque;

use super::kernel::{classify_pair, pair_r2_with_planes, PairCounters};
use super::model::{ConflictGraph, PreparedVariant, VariantMeta};
use super::pair_rule::above_threshold;

/// Next above-threshold live partner, or window end.
///
/// Dead partners and below-threshold pairs are skipped inside the walk
/// without reporting; the sweep therefore only updates the resume cursor
/// on a conflict (later SNP dies → `partner + 1`) or on window end
/// (`right + 1`).
pub(super) trait ConflictWalk {
    fn next_conflict(
        &mut self,
        scanner: usize,
        from: usize,
        right_inclusive: usize,
        window_right_pos: u64,
        alive: &[bool],
        variant_meta: &[VariantMeta],
    ) -> Option<(usize, f64)>;
}

/// Precomputed forward-edge walk. Complexity is O(edges from `from`),
/// not O(window): below-threshold pairs are absent from the graph.
pub(super) struct GraphWalk<'a> {
    pub graph: &'a ConflictGraph,
}

impl ConflictWalk for GraphWalk<'_> {
    #[inline]
    fn next_conflict(
        &mut self,
        scanner: usize,
        from: usize,
        right_inclusive: usize,
        window_right_pos: u64,
        alive: &[bool],
        variant_meta: &[VariantMeta],
    ) -> Option<(usize, f64)> {
        let edges = self.graph.successors_of(scanner);
        let begin = edges
            .binary_search_by_key(&from, |e| e.partner_seq)
            .unwrap_or_else(|idx| idx);
        for edge in &edges[begin..] {
            if edge.partner_seq > right_inclusive {
                break;
            }
            if variant_meta[edge.partner_seq].position > window_right_pos {
                break;
            }
            if !alive[edge.partner_seq] {
                continue;
            }
            return Some((edge.partner_seq, edge.r2));
        }
        None
    }
}

/// Indexed access to a prepared genotype by per-chromosome seq.
pub(super) trait GenotypeAt {
    fn at(&self, seq: usize) -> &PreparedVariant;
}

/// Sliding window over a `VecDeque` whose front is `front_seq`.
pub(super) struct SlidingGenotypes<'a> {
    pub buf: &'a VecDeque<PreparedVariant>,
    pub front_seq: usize,
}

impl GenotypeAt for SlidingGenotypes<'_> {
    #[inline]
    fn at(&self, seq: usize) -> &PreparedVariant {
        debug_assert!(seq >= self.front_seq, "genotype seq evicted from window");
        let idx = seq - self.front_seq;
        debug_assert!(idx < self.buf.len(), "genotype seq not yet loaded");
        &self.buf[idx]
    }
}

impl GenotypeAt for [PreparedVariant] {
    #[inline]
    fn at(&self, seq: usize) -> &PreparedVariant {
        &self[seq]
    }
}

/// Per-chromosome tallies of what the live walk did with each candidate
/// pair. Diagnostic only — no decision reads these — but they are what
/// lets a benchmark attribute a wall-time change to per-pair kernel cost
/// versus the amount of work skipped.
#[derive(Debug, Default)]
pub(super) struct ScanCounters {
    /// Pair routing and the total `comparisons` count.
    pub pairs: PairCounters,
    /// Candidates short-circuited because the partner was already pruned.
    pub skipped_dead: u64,
    /// Candidates short-circuited because the genotype r² upper bound
    /// cannot reach the threshold, so no exact r² was evaluated.
    pub r2_bound_skipped: u64,
}

/// Live r² walk: sequential partners from `from`, with the r² bound skip and
/// packed-kernel dispatch. Genotype access and scan telemetry stay on this
/// adapter so the sweep never learns that genotypes exist.
pub(super) struct LiveWalk<'a, G: GenotypeAt + ?Sized> {
    pub genotypes: &'a G,
    pub r2_threshold: f64,
    pub r2_bound_skip: R2BoundSkip,
    pub total_samples_for_ld: u32,
    pub counters: &'a mut ScanCounters,
}

impl<G: GenotypeAt + ?Sized> ConflictWalk for LiveWalk<'_, G> {
    #[inline]
    fn next_conflict(
        &mut self,
        scanner: usize,
        from: usize,
        right_inclusive: usize,
        window_right_pos: u64,
        alive: &[bool],
        variant_meta: &[VariantMeta],
    ) -> Option<(usize, f64)> {
        let mut p = from;
        while p <= right_inclusive {
            if variant_meta[p].position > window_right_pos {
                break;
            }
            if !alive[p] {
                self.counters.skipped_dead += 1;
                p += 1;
                continue;
            }
            let scanner_pv = self.genotypes.at(scanner);
            let partner_pv = self.genotypes.at(p);
            if self.r2_bound_skip.skips_pair_counted(
                scanner_pv,
                partner_pv,
                self.total_samples_for_ld,
                self.r2_threshold,
                &mut self.counters.pairs,
            ) {
                self.counters.r2_bound_skipped += 1;
                p += 1;
                continue;
            }
            let r2 = pair_r2_with_planes(scanner_pv, partner_pv, self.total_samples_for_ld);
            self.counters
                .pairs
                .record(classify_pair(scanner_pv, partner_pv));
            if !above_threshold(r2, self.r2_threshold) {
                p += 1;
                continue;
            }
            return Some((p, r2));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::ld_prune::model::{ConflictEdge, ConflictGraph};

    fn meta(id: &str, pos: u64, maf: f64) -> VariantMeta {
        VariantMeta {
            variant_id: id.to_string(),
            chrom: Arc::from("chr1"),
            position: pos,
            maf,
        }
    }

    #[test]
    fn graph_walk_skips_dead_partner_and_returns_next_live_conflict() {
        let m = vec![meta("A", 0, 0.5), meta("B", 10, 0.3), meta("C", 20, 0.4)];
        let mut graph = ConflictGraph::with_capacity(3);
        graph.push_edge(
            0,
            ConflictEdge {
                partner_seq: 1,
                r2: 0.4,
            },
        );
        graph.push_edge(
            0,
            ConflictEdge {
                partner_seq: 2,
                r2: 0.5,
            },
        );
        let mut walk = GraphWalk { graph: &graph };
        let alive = [true, false, true];
        let hit = walk.next_conflict(0, 1, 2, 1_000_000, &alive, &m);
        assert_eq!(hit, Some((2, 0.5)));
    }

    #[test]
    fn graph_walk_window_end_when_remaining_edges_are_dead() {
        let m = vec![meta("A", 0, 0.5), meta("B", 10, 0.3)];
        let mut graph = ConflictGraph::with_capacity(2);
        graph.push_edge(
            0,
            ConflictEdge {
                partner_seq: 1,
                r2: 0.4,
            },
        );
        let mut walk = GraphWalk { graph: &graph };
        let alive = [true, false];
        let hit = walk.next_conflict(0, 1, 1, 1_000_000, &alive, &m);
        assert_eq!(hit, None);
    }

    #[test]
    fn graph_walk_resume_skips_earlier_edges() {
        let m = vec![meta("A", 0, 0.5), meta("B", 10, 0.3), meta("C", 20, 0.4)];
        let mut graph = ConflictGraph::with_capacity(3);
        graph.push_edge(
            0,
            ConflictEdge {
                partner_seq: 1,
                r2: 0.4,
            },
        );
        graph.push_edge(
            0,
            ConflictEdge {
                partner_seq: 2,
                r2: 0.5,
            },
        );
        let mut walk = GraphWalk { graph: &graph };
        let alive = [true, true, true];
        let hit = walk.next_conflict(0, 2, 2, 1_000_000, &alive, &m);
        assert_eq!(hit, Some((2, 0.5)));
    }
}
