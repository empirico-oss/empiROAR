//! Union-find prune chains and chromosome finalisation — how a scan's
//! removal decisions become the final kept / pruned / cluster output.
//!
//! Strategy implementations call [`UnionFind::union_into`] to record an
//! immediate prune link and [`finalize_chromosome`] once the
//! per-chromosome scan completes. The decision *rule* lives in
//! [`super::pair_rule`] and the window sweep in [`super::sweep`]; keeping
//! output shaping here is what lets every engine share one materialisation
//! path.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Mutex;

use log::warn;

use super::model::{ChromosomePruneResult, VariantMeta};
use super::{ChromosomeStats, KeptVariant, PrunedVariant};

/// Raw cluster edge produced inside a per-chromosome scan: the variant
/// that died plus the r² that triggered its removal. Final representatives
/// are resolved through union-find chains in [`finalize_chromosome`], so we
/// only carry the clustered side here (carrying the immediate
/// representative would duplicate union-find state).
#[derive(Debug, Clone)]
pub(super) struct RawClusterEdge {
    pub clustered_id: String,
    pub r2_at_removal: f64,
}

/// Public cluster output: the final retained representative on the left,
/// the variant that was clustered into it on the right, plus the r² that
/// triggered the prune.
#[derive(Debug, Clone)]
pub struct ClusterRecord {
    pub representative_id: String,
    pub clustered_id: String,
    pub r2_at_removal: f64,
    /// Chromosome the clustered variant was pruned on. The hive writer uses
    /// this so a cluster row lands in the same partition as that variant.
    pub chrom: String,
}

/// Hidden diagnostic sink. When constructed, opens a TSV file and writes a
/// header; each `log_decision` call appends one tab-separated row. Used by
/// the `--debug-decisions` CLI flag to dump every above-threshold pair
/// empiroar evaluates (along with which side died), so we can correlate
/// empiroar's prune sequence with PLINK 1.9's behaviour when the two
/// disagree. Thread-safe via an internal `Mutex<BufWriter<File>>`.
///
/// **Diagnostic-only**: not part of any normal output. Off by default.
pub(super) struct DecisionTrace {
    writer: Mutex<BufWriter<File>>,
}

impl DecisionTrace {
    pub fn new(path: &Path) -> std::io::Result<Self> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writeln!(
            writer,
            "chrom\tscanner_seq\tscanner_id\tscanner_pos\tscanner_maf\tpartner_seq\tpartner_id\tpartner_pos\tpartner_maf\tr2\toutcome"
        )?;
        Ok(Self {
            writer: Mutex::new(writer),
        })
    }

    /// Append one row for a conflicting pair, always ordered with the
    /// earlier seq as `scanner`. `outcome` is `"scanner_dies"` or
    /// `"partner_dies"`. r² and MAFs are the exact values the scan saw at
    /// decision time.
    #[allow(clippy::too_many_arguments)]
    pub fn log_decision(
        &self,
        chrom: &str,
        scanner_seq: usize,
        scanner_id: &str,
        scanner_pos: u64,
        scanner_maf: f64,
        partner_seq: usize,
        partner_id: &str,
        partner_pos: u64,
        partner_maf: f64,
        r2: f64,
        outcome: &str,
    ) {
        let mut w = self.writer.lock().unwrap();
        let _ = writeln!(
            w,
            "{chrom}\t{scanner_seq}\t{scanner_id}\t{scanner_pos}\t{scanner_maf:.10}\t{partner_seq}\t{partner_id}\t{partner_pos}\t{partner_maf:.10}\t{r2:.10}\t{outcome}"
        );
    }

    /// Flush before drop so partial traces are useful when a run errors out
    /// halfway through.
    pub fn flush(&self) {
        let mut w = self.writer.lock().unwrap();
        let _ = w.flush();
    }
}

impl Drop for DecisionTrace {
    fn drop(&mut self) {
        self.flush();
    }
}

/// Path-compression union-find over `meta_index` values. When variant `X`
/// is pruned by variant `Y` we call `union_into(X, Y)` to set the parent
/// chain; `find(X)` after [`Self::finalize`] returns the root, which for a
/// valid prune chain is the final retained variant.
pub(super) struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    pub fn new() -> Self {
        Self { parent: Vec::new() }
    }

    pub fn add_node(&mut self) -> usize {
        let id = self.parent.len();
        self.parent.push(id);
        id
    }

    /// Mark `child` as pointing to `parent` (the surviving representative
    /// at the time of removal). Idempotent if already linked; ignores
    /// self-links. The first prune decision wins, matching greedy order.
    pub fn union_into(&mut self, child: usize, parent: usize) {
        if child == parent {
            return;
        }
        if self.parent[child] == child {
            self.parent[child] = parent;
        }
    }

    /// The immediate parent recorded for `child`. BEFORE [`Self::finalize`]
    /// (no path compression yet), this is the immediate winner that pruned
    /// `child` (or `child` itself if it was never pruned / is a root). The
    /// tiling engine reads this to recover raw prune edges per tile.
    pub(super) fn immediate_parent(&self, child: usize) -> usize {
        self.parent[child]
    }

    pub fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = self.parent[x];
        }
        x
    }

    /// Compress every node to its root in a single sweep so subsequent
    /// `find` calls are O(1). Cheap because finalisation happens once,
    /// after the per-chromosome scan finishes.
    pub fn finalize(&mut self) {
        for i in 0..self.parent.len() {
            let _ = self.find(i);
        }
    }

    #[cfg(test)]
    pub(super) fn parent_slice(&self) -> &[usize] {
        &self.parent
    }
}

/// Materialise the per-chromosome kept/pruned/cluster outputs from the
/// scan's raw artefacts. Sorts everything by position / clustered id so
/// callers get deterministic, easy-to-diff lists regardless of which
/// strategy populated `kept_indices` / `raw_clusters`.
#[allow(clippy::too_many_arguments)]
pub(super) fn finalize_chromosome(
    chrom: &str,
    variant_meta: &[VariantMeta],
    mut union: UnionFind,
    kept_indices: Vec<usize>,
    raw_clusters: Vec<RawClusterEdge>,
    mut stats: ChromosomeStats,
    comparisons: u64,
    skipped_dead: u64,
) -> ChromosomePruneResult {
    stats.comparisons = comparisons;
    stats.skipped_dead = skipped_dead;
    union.finalize();
    let kept_set: HashSet<usize> = kept_indices.into_iter().collect();

    let mut kept: Vec<KeptVariant> = Vec::with_capacity(kept_set.len());
    let mut pruned: Vec<PrunedVariant> = Vec::new();

    for (idx, meta) in variant_meta.iter().enumerate() {
        if kept_set.contains(&idx) {
            kept.push(KeptVariant {
                variant_id: meta.variant_id.clone(),
                chrom: meta.chrom.to_string(),
                position: meta.position,
                maf: meta.maf,
            });
            continue;
        }
        let rep_root = union.find(idx);
        if !kept_set.contains(&rep_root) {
            // Defensive: a valid prune chain always terminates at a kept
            // root. If somehow it does not, keep the variant rather than
            // silently dropping it, and surface a warning.
            warn!(
                "ld-prune: variant '{}' on {} resolved to non-kept root {} (defensive keep)",
                meta.variant_id, chrom, rep_root
            );
            kept.push(KeptVariant {
                variant_id: meta.variant_id.clone(),
                chrom: meta.chrom.to_string(),
                position: meta.position,
                maf: meta.maf,
            });
            continue;
        }
        let rep_meta = &variant_meta[rep_root];
        pruned.push(PrunedVariant {
            variant_id: meta.variant_id.clone(),
            chrom: meta.chrom.to_string(),
            position: meta.position,
            maf: meta.maf,
            representative_id: rep_meta.variant_id.clone(),
            // Stamped below from the immediate prune edge that killed
            // this variant; chain-resolved representative is already set
            // above so downstream readers see the final survivor.
            r2_at_removal: 0.0,
        });
    }

    // Map clustered_id -> immediate r² so each `PrunedVariant` reports the
    // r² that actually triggered its removal (the immediate pair r², not a
    // chain product).
    let mut immediate_r2: HashMap<&str, f64> = HashMap::with_capacity(raw_clusters.len());
    for edge in &raw_clusters {
        immediate_r2.insert(edge.clustered_id.as_str(), edge.r2_at_removal);
    }
    for p in pruned.iter_mut() {
        if let Some(r2) = immediate_r2.get(p.variant_id.as_str()) {
            p.r2_at_removal = *r2;
        }
    }

    // Emit cluster records with the final retained representative on the
    // left side. Skip self-loops (a variant resolved to itself).
    let id_to_index: HashMap<&str, usize> = variant_meta
        .iter()
        .enumerate()
        .map(|(i, m)| (m.variant_id.as_str(), i))
        .collect();
    let mut resolved_clusters: Vec<ClusterRecord> = Vec::with_capacity(raw_clusters.len());
    for edge in &raw_clusters {
        let Some(&idx) = id_to_index.get(edge.clustered_id.as_str()) else {
            continue;
        };
        let rep_root = union.find(idx);
        let rep_id = variant_meta[rep_root].variant_id.clone();
        if rep_id == edge.clustered_id {
            continue;
        }
        resolved_clusters.push(ClusterRecord {
            representative_id: rep_id,
            clustered_id: edge.clustered_id.clone(),
            r2_at_removal: edge.r2_at_removal,
            chrom: chrom.to_string(),
        });
    }

    kept.sort_by_key(|k| k.position);
    pruned.sort_by_key(|p| p.position);
    resolved_clusters.sort_by(|a, b| a.clustered_id.cmp(&b.clustered_id));

    stats.kept = kept.len();
    stats.pruned = pruned.len();

    ChromosomePruneResult {
        stats,
        kept,
        pruned,
        clusters: resolved_clusters,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn union_find_chain_compresses_to_root() {
        let mut uf = UnionFind::new();
        for _ in 0..5 {
            uf.add_node();
        }
        uf.union_into(0, 1);
        uf.union_into(1, 2);
        uf.union_into(2, 3);
        uf.union_into(3, 4);
        uf.finalize();
        for i in 0..5 {
            assert_eq!(uf.find(i), 4);
        }
    }

    #[test]
    fn union_into_idempotent_on_already_linked_child() {
        let mut uf = UnionFind::new();
        for _ in 0..3 {
            uf.add_node();
        }
        uf.union_into(0, 1);
        uf.union_into(0, 2);
        assert_eq!(uf.parent_slice()[0], 1);
    }
}
