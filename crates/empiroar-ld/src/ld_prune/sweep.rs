//! The window sweep: the one place empiroar decides which variants an
//! LD-prune run removes.
//!
//! Both engines share this loop. What differs is only how a pair's r² is
//! obtained, which is inverted behind
//! [`super::conflict_walk::ConflictWalk`] — the streaming engine measures
//! it from genotypes on demand, the two-phase engine reads it from a
//! precomputed graph. This module owns the window, the fixpoint, and the
//! resume cursor; [`super::pair_rule`] owns who dies.
//!
//! # Behaviour spec
//!
//! 1. **Window.** Each QC-passing seq in turn is a window `origin`. The
//!    inclusive right edge is the last seq inside both the count cap and
//!    the bp cap ([`window_right_inclusive`]); an origin with no partner
//!    is skipped. The window slides one variant at a time — a wider step
//!    is not part of this path.
//! 2. **Fixpoint.** At each origin, pass over the live scanners in
//!    `[origin, right)` repeatedly until a pass removes nobody. Removing
//!    one variant can expose or retire a conflict for another, so a single
//!    pass is not enough to settle a window. The rightmost seq is never a
//!    scanner: it has no later in-window partner.
//! 3. **Resume cursor.** Each scanner `s` carries a monotonic `resume[s]`,
//!    initially `s + 1`, so an ordered pair `(s, p)` is decided at most
//!    once for the whole chromosome rather than once per pass and once per
//!    overlapping origin. This is the difference between O(pairs) and
//!    O(pairs × passes × window) work.
//! 4. **Inner walk.** From `resume[s]`, the probe reports the nearest
//!    conflicting live partner, or window-end. Dead partners and
//!    below-threshold pairs are skipped inside the probe and do **not**
//!    move the cursor — a below-threshold pair may become decisive later
//!    only through a *different* scanner, and a dead partner tells us
//!    nothing about `s`. On a conflict, apply [`super::pair_rule::decide_pair`]
//!    and stop: one removal per scanner per pass. If the partner died,
//!    `resume[s] = p + 1`; if the scanner died its cursor is moot. On
//!    window-end, `resume[s] = right + 1`.
//!
//! A scanner whose cursor already sits past `right` is skipped outright:
//! the probe could only report window-end and the cursor could not move,
//! so the visit is provably a no-op.

use std::sync::Arc;

use super::conflict_walk::{ConflictWalk, GenotypeAt, GraphWalk, LiveWalk};
use super::model::{ConflictGraph, VariantMeta};
use super::pair_rule::{decide_pair, PairOutcome};
use super::resolve::{DecisionTrace, RawClusterEdge, UnionFind};

/// Inclusive right edge of the window whose left edge is `origin`, in
/// per-chromosome seq space: the largest `right` such that every seq in
/// `[origin, right]` satisfies BOTH caps — `right <= origin +
/// window_variants` and `pos[right] - pos[origin] <= window_bp`. Returns
/// `None` when only the origin fits, since a lone variant has no partner.
///
/// Empiroar applies the two caps independently, so a pair is compared only
/// when it is inside both. Callers pass a non-binding sentinel for
/// whichever cap the run does not use.
#[inline]
pub(super) fn window_right_inclusive(
    variant_meta: &[VariantMeta],
    origin: usize,
    window_variants: usize,
    window_bp: u64,
) -> Option<usize> {
    let num_variants = variant_meta.len();
    if origin >= num_variants {
        return None;
    }
    let pos_cap = variant_meta[origin].position.saturating_add(window_bp);
    let count_cap = origin.saturating_add(window_variants);
    let mut right = origin;
    while right + 1 < num_variants {
        let next = right + 1;
        if next > count_cap {
            break;
        }
        if variant_meta[next].position > pos_cap {
            break;
        }
        right = next;
    }
    if right == origin {
        None
    } else {
        Some(right)
    }
}

/// Read-only inputs handed to [`resolve_graph`]. Owned by the caller.
pub(super) struct ScanInputs<'a> {
    pub chrom: &'a str,
    pub graph: &'a ConflictGraph,
    pub variant_meta: &'a [VariantMeta],
    pub window_variants: usize,
    pub window_bp: u64,
    /// Optional diagnostic sink. When `Some`, every prune decision is
    /// logged so a trace can be diffed against an external oracle.
    pub trace: Option<Arc<DecisionTrace>>,
}

/// Output of one chromosome's graph resolve.
pub(super) struct ScanOutputs {
    pub alive: Vec<bool>,
    pub clusters: Vec<RawClusterEdge>,
    pub union: UnionFind,
}

/// Shared decision state: who is alive, how far each scanner has
/// conclusively walked, union-find, and the cluster trail.
pub(super) struct SweepState {
    pub alive: Vec<bool>,
    pub resume: Vec<usize>,
    pub union: UnionFind,
    pub clusters: Vec<RawClusterEdge>,
}

impl SweepState {
    pub fn new() -> Self {
        Self {
            alive: Vec::new(),
            resume: Vec::new(),
            union: UnionFind::new(),
            clusters: Vec::new(),
        }
    }

    pub fn with_len(n: usize) -> Self {
        let mut union = UnionFind::new();
        for _ in 0..n {
            union.add_node();
        }
        Self {
            alive: vec![true; n],
            resume: (0..n).map(|s| s + 1).collect(),
            union,
            clusters: Vec::new(),
        }
    }

    /// Append one QC-passing variant (streaming engines grow seq by seq).
    pub fn push(&mut self) {
        let seq = self.alive.len();
        self.alive.push(true);
        self.resume.push(seq + 1);
        self.union.add_node();
    }

    /// Retire `loser` in favour of `winner`, recording the r² that killed
    /// it. The three pieces of removal bookkeeping — the alive mask, the
    /// prune chain, and the cluster trail — only make sense together, so
    /// they are written in one place rather than by each call site.
    fn record_removal(&mut self, loser: usize, winner: usize, loser_id: &str, r2: f64) {
        self.alive[loser] = false;
        self.union.union_into(loser, winner);
        self.clusters.push(RawClusterEdge {
            clustered_id: loser_id.to_string(),
            r2_at_removal: r2,
        });
    }

    /// Move `scanner`'s cursor forward to `to`, never backwards. An origin
    /// slide can leave a cursor already past the new window's right edge.
    fn advance_resume(&mut self, scanner: usize, to: usize) {
        if to > self.resume[scanner] {
            self.resume[scanner] = to;
        }
    }
}

/// Chromosome / window constants the sweep needs that are not walk state.
pub(super) struct SweepCtx<'a> {
    pub chrom: &'a str,
    pub window_bp: u64,
    pub trace: Option<&'a DecisionTrace>,
}

/// Run the window sweep over a precomputed conflict graph.
pub(super) fn resolve_graph(inputs: &ScanInputs<'_>) -> ScanOutputs {
    let num_variants = inputs.variant_meta.len();
    debug_assert_eq!(num_variants, inputs.graph.len());
    let mut state = SweepState::with_len(num_variants);
    if num_variants == 0 {
        return ScanOutputs {
            alive: state.alive,
            clusters: state.clusters,
            union: state.union,
        };
    }
    let mut walk = GraphWalk {
        graph: inputs.graph,
    };
    let ctx = SweepCtx {
        chrom: inputs.chrom,
        window_bp: inputs.window_bp,
        trace: inputs.trace.as_deref(),
    };
    for origin in 0..num_variants {
        let Some(right) = window_right_inclusive(
            inputs.variant_meta,
            origin,
            inputs.window_variants,
            inputs.window_bp,
        ) else {
            continue;
        };
        sweep_origin(
            &mut state,
            &mut walk,
            origin,
            right,
            inputs.variant_meta,
            &ctx,
        );
    }
    ScanOutputs {
        alive: state.alive,
        clusters: state.clusters,
        union: state.union,
    }
}

/// Run the window sweep over a fully resident genotype slice (tiling).
pub(super) fn resolve_live<G: GenotypeAt + ?Sized>(
    state: &mut SweepState,
    walk: &mut LiveWalk<'_, G>,
    meta: &[VariantMeta],
    window_variants: usize,
    ctx: &SweepCtx<'_>,
) {
    let n = meta.len();
    for origin in 0..n {
        let Some(right) = window_right_inclusive(meta, origin, window_variants, ctx.window_bp)
        else {
            continue;
        };
        sweep_origin(state, walk, origin, right, meta, ctx);
    }
}

/// Fixpoint at one origin: repeat passes over live scanners in
/// `[origin, right)` until a pass removes nobody.
pub(super) fn sweep_origin<W: ConflictWalk>(
    state: &mut SweepState,
    walk: &mut W,
    origin: usize,
    right: usize,
    meta: &[VariantMeta],
    ctx: &SweepCtx<'_>,
) {
    let scanner_max = right.saturating_sub(1);
    if scanner_max < origin {
        return;
    }
    loop {
        let mut any_prune = false;
        for scanner in origin..=scanner_max {
            // A cursor already past `right` means this scanner has
            // conclusively cleared the whole window: the walk can only
            // report window-end, and `advance_resume` could not move a
            // cursor that is already at or beyond `right + 1`. Skipping is
            // therefore exact, and it is what keeps the fixpoint passes
            // from costing O(window) probes once a window has settled.
            if !state.alive[scanner] || state.resume[scanner] > right {
                continue;
            }
            if scan_scanner(state, walk, scanner, origin, right, meta, ctx) {
                any_prune = true;
            }
        }
        if !any_prune {
            break;
        }
    }
}

fn scan_scanner<W: ConflictWalk>(
    state: &mut SweepState,
    walk: &mut W,
    scanner: usize,
    origin: usize,
    right: usize,
    meta: &[VariantMeta],
    ctx: &SweepCtx<'_>,
) -> bool {
    let window_right_pos = meta[origin].position.saturating_add(ctx.window_bp);
    let from = state.resume[scanner];
    let hit = walk.next_conflict(scanner, from, right, window_right_pos, &state.alive, meta);
    let Some((partner, r2)) = hit else {
        state.advance_resume(scanner, right + 1);
        return false;
    };

    let scanner_meta = &meta[scanner];
    let partner_meta = &meta[partner];
    let (loser_seq, winner_seq, trace_outcome) =
        match decide_pair(scanner_meta.maf, partner_meta.maf) {
            PairOutcome::ScannerDies => (scanner, partner, "scanner_dies"),
            PairOutcome::PartnerDies => (partner, scanner, "partner_dies"),
        };
    state.record_removal(loser_seq, winner_seq, &meta[loser_seq].variant_id, r2);
    if let Some(trace) = ctx.trace {
        trace.log_decision(
            ctx.chrom,
            scanner,
            &scanner_meta.variant_id,
            scanner_meta.position,
            scanner_meta.maf,
            partner,
            &partner_meta.variant_id,
            partner_meta.position,
            partner_meta.maf,
            r2,
            trace_outcome,
        );
    }
    if loser_seq == partner {
        state.resume[scanner] = partner + 1;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::super::conflict_walk::ConflictWalk;
    use super::super::model::{ConflictEdge, ConflictGraph};
    use super::*;

    fn meta(id: &str, pos: u64, maf: f64) -> VariantMeta {
        VariantMeta {
            variant_id: id.to_string(),
            chrom: Arc::from("chr1"),
            position: pos,
            maf,
        }
    }

    fn run(
        meta: Vec<VariantMeta>,
        edges: Vec<(usize, usize, f64)>,
        window_variants: usize,
        window_bp: u64,
    ) -> ScanOutputs {
        let mut graph = ConflictGraph::with_capacity(meta.len());
        for (a, b, r2) in edges {
            graph.push_edge(a, ConflictEdge { partner_seq: b, r2 });
        }
        let inputs = ScanInputs {
            chrom: "chr1",
            graph: &graph,
            variant_meta: &meta,
            window_variants,
            window_bp,
            trace: None,
        };
        resolve_graph(&inputs)
    }

    /// Scripted pair probe: records `(scanner, from)` and returns queued
    /// answers so cursor tests do not go through a genotype kernel.
    struct ScriptedWalk {
        answers: std::collections::VecDeque<Option<(usize, f64)>>,
        calls: Vec<(usize, usize)>,
    }

    impl ScriptedWalk {
        fn new(answers: Vec<Option<(usize, f64)>>) -> Self {
            Self {
                answers: answers.into(),
                calls: Vec::new(),
            }
        }
    }

    impl ConflictWalk for ScriptedWalk {
        fn next_conflict(
            &mut self,
            scanner: usize,
            from: usize,
            _right_inclusive: usize,
            _window_right_pos: u64,
            _alive: &[bool],
            _variant_meta: &[VariantMeta],
        ) -> Option<(usize, f64)> {
            self.calls.push((scanner, from));
            self.answers
                .pop_front()
                .expect("scripted walk ran out of answers")
        }
    }

    fn sweep_ctx() -> SweepCtx<'static> {
        SweepCtx {
            chrom: "chr1",
            window_bp: 1_000_000,
            trace: None,
        }
    }

    #[test]
    fn later_dies_advances_resume_to_partner_plus_one() {
        let m = vec![meta("A", 0, 0.50), meta("B", 10, 0.30), meta("C", 20, 0.40)];
        let mut state = SweepState::with_len(3);
        let mut walk = ScriptedWalk::new(vec![Some((1, 0.4))]);
        let ctx = sweep_ctx();
        let pruned = scan_scanner(&mut state, &mut walk, 0, 0, 2, &m, &ctx);
        assert!(pruned);
        assert!(state.alive[0]);
        assert!(!state.alive[1], "later/lower-MAF partner dies");
        assert_eq!(state.resume[0], 2);
        assert_eq!(walk.calls, vec![(0, 1)]);
    }

    #[test]
    fn scanner_dies_leaves_resume_unused() {
        let m = vec![meta("A", 0, 0.20), meta("B", 10, 0.50)];
        let mut state = SweepState::with_len(2);
        let mut walk = ScriptedWalk::new(vec![Some((1, 0.4))]);
        let ctx = sweep_ctx();
        let pruned = scan_scanner(&mut state, &mut walk, 0, 0, 1, &m, &ctx);
        assert!(pruned);
        assert!(!state.alive[0]);
        assert!(state.alive[1]);
        assert_eq!(
            state.resume[0], 1,
            "scanner died; resume stays at the initial s+1"
        );
    }

    #[test]
    fn clean_window_advances_resume_to_right_plus_one() {
        let m = vec![meta("A", 0, 0.5), meta("B", 10, 0.4), meta("C", 20, 0.3)];
        let mut state = SweepState::with_len(3);
        let mut walk = ScriptedWalk::new(vec![None]);
        let ctx = sweep_ctx();
        let pruned = scan_scanner(&mut state, &mut walk, 0, 0, 2, &m, &ctx);
        assert!(!pruned);
        assert_eq!(state.resume[0], 3);
        assert_eq!(walk.calls, vec![(0, 1)]);
    }

    #[test]
    fn clean_window_does_not_retreat_resume() {
        let m = vec![meta("A", 0, 0.5), meta("B", 10, 0.4), meta("C", 20, 0.3)];
        let mut state = SweepState::with_len(3);
        state.resume[0] = 10;
        let mut walk = ScriptedWalk::new(vec![None]);
        let ctx = sweep_ctx();
        let pruned = scan_scanner(&mut state, &mut walk, 0, 0, 2, &m, &ctx);
        assert!(!pruned);
        assert_eq!(state.resume[0], 10);
    }

    #[test]
    fn skip_dead_then_later_partner_dies_keeps_earlier() {
        let m = vec![meta("A", 0, 0.50), meta("B", 10, 0.10), meta("C", 20, 0.20)];
        let alive = run(m, vec![(0, 1, 0.4), (0, 2, 0.4)], 1024, 1_000_000).alive;
        // Pass 1 scanner 0: first live edge is B (lower MAF) → B dies.
        // Pass 2 scanner 0: next live edge is C → C dies. A kept.
        // Resume evolution for this shape is pinned by the ScriptedWalk
        // tests (`later_dies_advances_resume_to_partner_plus_one`).
        assert!(alive[0]);
        assert!(!alive[1]);
        assert!(!alive[2]);
    }

    #[test]
    fn cascade_b_dies_via_immediate_forward_neighbour() {
        let m = vec![
            meta("W", 0, 0.46),
            meta("B", 10, 0.42),
            meta("A", 20, 0.45),
            meta("C", 30, 0.29),
        ];
        let alive = run(
            m,
            vec![(0, 1, 0.38), (1, 2, 0.58), (1, 3, 0.27)],
            1024,
            1_000_000,
        )
        .alive;
        assert!(alive[0], "W alive (only conflict was B, who died)");
        assert!(!alive[1], "B dies via scanner W (W has higher MAF)");
        assert!(alive[2], "A alive (no surviving conflict)");
        assert!(alive[3], "C alive (only conflict was B, who died)");
    }

    #[test]
    fn triangle_keeps_highest_maf() {
        let m = vec![meta("A", 0, 0.30), meta("B", 10, 0.50), meta("C", 20, 0.40)];
        let alive = run(
            m,
            vec![(0, 1, 0.30), (0, 2, 0.30), (1, 2, 0.30)],
            1024,
            1_000_000,
        )
        .alive;
        assert!(!alive[0]);
        assert!(alive[1]);
        assert!(!alive[2]);
    }

    #[test]
    fn maf_tie_later_dies() {
        let m = vec![meta("A", 0, 0.30), meta("B", 10, 0.30)];
        let alive = run(m, vec![(0, 1, 0.30)], 1024, 1_000_000).alive;
        assert!(alive[0]);
        assert!(!alive[1]);
    }

    #[test]
    fn out_of_count_window_not_evaluated() {
        let m = vec![meta("A", 0, 0.50), meta("B", 10, 0.50), meta("C", 20, 0.30)];
        let alive = run(
            m,
            vec![(0, 1, 0.30), (0, 2, 0.30), (1, 2, 0.30)],
            1,
            1_000_000,
        )
        .alive;
        assert!(alive[0]);
        assert!(!alive[1]);
        assert!(alive[2]);
    }

    #[test]
    fn out_of_kb_window_not_evaluated() {
        let m = vec![meta("A", 0, 0.50), meta("B", 1_000_001, 0.30)];
        let alive = run(m, vec![(0, 1, 0.30)], 1024, 1_000_000).alive;
        assert!(alive[0]);
        assert!(alive[1]);
    }

    #[test]
    fn no_edges_all_kept() {
        let m = vec![meta("A", 0, 0.3), meta("B", 10, 0.4), meta("C", 20, 0.5)];
        let alive = run(m, vec![], 1024, 1_000_000).alive;
        assert!(alive[0]);
        assert!(alive[1]);
        assert!(alive[2]);
    }
}
