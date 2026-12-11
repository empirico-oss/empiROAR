//! An owned tree sequence, plus the table reads the planner needs.
//!
//! Two jobs, both about keeping tskit contained:
//!
//! 1. **Ownership.** `tskit::TreeSequence` is `Send + Sync` (its `tsk_treeseq_t`
//!    is immutable once built), which is the single fact that makes this crate's
//!    read path work: [`GenotypeBatchSource`] is called concurrently and out of
//!    order, and each call needs its own forward cursor over one shared sequence.
//!    [`crate::plan::PlannedCohort`] owns the `Arc<TreeSeqHandle>` that is
//!    shared across chromosomes and the two reference passes.
//!    [`crate::source::TreesGenotypeSource`] *borrows* that handle for `'ts` so
//!    dropping the source frees every pooled tree; an `Arc` clone on the source
//!    is not a leak hatch.
//! 2. **Translation.** Table rows come back as plain Rust — `f64`, `i32`,
//!    `&[u8]` — so `plan` and `decode` never name a tskit type. Accessors are
//!    indexed and borrow-scoped rather than returning `Vec`s: at tens of millions
//!    of sites, materialising the site and mutation tables would cost more memory
//!    than the entire decode path.
//!
//! [`GenotypeBatchSource`]: empiroar_genotype_io::parquet_utils::genotype_source::GenotypeBatchSource

use std::path::{Path, PathBuf};

use crate::error::{Result, TreesError};

/// One row of the site table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawSite<'a> {
    /// Position in the tree sequence's own continuous coordinate space. This is
    /// *not* a base-pair position yet; see [`crate::plan::positions`].
    pub position: f64,
    /// The ancestral state, empty when the site records none.
    pub ancestral_state: &'a [u8],
}

/// One row of the edge table.
///
/// No borrow, unlike [`RawSite`] and [`RawMutation`]: an edge carries no state
/// bytes, only four scalars.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawEdge {
    /// `[left, right)` in the tree sequence's coordinate space — the span over
    /// which `child` has `parent` above it.
    pub left: f64,
    pub right: f64,
    pub parent: i32,
    pub child: i32,
}

/// One row of the mutation table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawMutation<'a> {
    /// Index into the site table.
    pub site: i32,
    /// The node below which this mutation's carriers sit.
    pub node: i32,
    /// Parent mutation index, or `-1`.
    pub parent: i32,
    /// The derived state, empty when the mutation records none.
    pub derived_state: &'a [u8],
}

/// A loaded tree sequence.
pub struct TreeSeqHandle {
    inner: tskit::TreeSequence,
    /// Where it came from, for error messages. Fixtures get a synthetic label.
    origin: PathBuf,
}

impl TreeSeqHandle {
    /// Load a `.trees` file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let as_str = path.to_str().ok_or_else(|| TreesError::Config {
            detail: format!("tree sequence path is not valid UTF-8: {}", path.display()),
        })?;
        let inner = tskit::TreeSequence::load(as_str).map_err(|e| TreesError::TreesLoad {
            path: path.to_path_buf(),
            source: Box::new(e),
        })?;
        Ok(Self {
            inner,
            origin: path.to_path_buf(),
        })
    }

    /// Wrap an in-memory tree sequence. Used by [`crate::fixtures`]; `origin` is a
    /// label that appears in error messages, not a real path.
    // Test-only: production code reaches a handle through `open`, which is the only
    // entry point that names a path on disk. See the `fixtures` gate in `lib.rs`.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn from_tree_sequence(inner: tskit::TreeSequence, origin: impl Into<PathBuf>) -> Self {
        Self {
            inner,
            origin: origin.into(),
        }
    }

    pub fn origin(&self) -> &Path {
        &self.origin
    }

    /// The tskit sequence, for [`crate::trees::cursor`] only. Nothing else in the
    /// crate may reach a tskit iterator; see [`crate::trees`].
    pub(crate) fn inner(&self) -> &tskit::TreeSequence {
        &self.inner
    }

    /// Length of the tree sequence's coordinate space.
    pub fn sequence_length(&self) -> f64 {
        f64::from(self.inner.tables().sequence_length())
    }

    /// Number of *sample nodes* — twice the number of diploid individuals.
    pub fn num_sample_nodes(&self) -> usize {
        usize::try_from(u64::from(self.inner.num_samples())).unwrap_or(usize::MAX)
    }

    pub fn num_trees(&self) -> usize {
        usize::try_from(u64::from(self.inner.num_trees())).unwrap_or(usize::MAX)
    }

    pub fn num_sites(&self) -> usize {
        usize::try_from(u64::from(self.inner.tables().sites().num_rows())).unwrap_or(usize::MAX)
    }

    pub fn num_mutations(&self) -> usize {
        usize::try_from(u64::from(self.inner.tables().mutations().num_rows())).unwrap_or(usize::MAX)
    }

    pub fn num_nodes(&self) -> usize {
        usize::try_from(u64::from(self.inner.tables().nodes().num_rows())).unwrap_or(usize::MAX)
    }

    pub fn num_individuals(&self) -> usize {
        usize::try_from(u64::from(self.inner.tables().individuals().num_rows()))
            .unwrap_or(usize::MAX)
    }

    pub fn num_edges(&self) -> usize {
        usize::try_from(u64::from(self.inner.tables().edges().num_rows())).unwrap_or(usize::MAX)
    }

    /// Edge table row `row`, or `None` when out of range.
    ///
    /// The one table read that is about *coverage* rather than about a site. An
    /// edge is the span over which its child has a parent, and
    /// [`crate::plan::isolation`] sums those spans per sample node to find the
    /// nodes that are unparented somewhere. tskit 0.16.3's `EdgeTable` exposes
    /// only per-row accessors — there is no column slice to borrow — so this
    /// translates a row the same way [`TreeSeqHandle::site`] and
    /// [`TreeSeqHandle::mutation`] do, and the caller scans.
    pub fn edge(&self, row: usize) -> Option<RawEdge> {
        let id = i32::try_from(row).ok()?;
        let edges = self.inner.tables().edges();
        Some(RawEdge {
            left: f64::from(edges.left(id)?),
            right: f64::from(edges.right(id)?),
            parent: i32::from(edges.parent(id)?),
            child: i32::from(edges.child(id)?),
        })
    }

    /// Site table row `row`, or `None` when out of range.
    pub fn site(&self, row: usize) -> Option<RawSite<'_>> {
        let id = i32::try_from(row).ok()?;
        let sites = self.inner.tables().sites();
        let position = f64::from(sites.position(id)?);
        Some(RawSite {
            position,
            ancestral_state: sites.ancestral_state(id).unwrap_or(&[]),
        })
    }

    /// Mutation table row `row`, or `None` when out of range.
    ///
    /// tskit guarantees the mutation table is sorted by site (and within a site,
    /// parents before children), which is what lets the planner group mutations
    /// per site with a single forward scan instead of an index.
    pub fn mutation(&self, row: usize) -> Option<RawMutation<'_>> {
        let id = i32::try_from(row).ok()?;
        let muts = self.inner.tables().mutations();
        Some(RawMutation {
            site: i32::from(muts.site(id)?),
            node: i32::from(muts.node(id)?),
            parent: i32::from(muts.parent(id)?),
            derived_state: muts.derived_state(id).unwrap_or(&[]),
        })
    }

    /// The individual a node belongs to, or `None` when the node has none.
    pub fn node_individual(&self, node: i32) -> Option<i32> {
        let id = i32::from(self.inner.tables().nodes().individual(node)?);
        (id >= 0).then_some(id)
    }

    /// Whether a node is flagged as a sample.
    pub fn node_is_sample(&self, node: i32) -> bool {
        self.inner
            .tables()
            .nodes()
            .flags(node)
            .is_some_and(|f| f.is_sample())
    }

    /// The sample nodes, in tskit's own order — which is the order that defines
    /// haplotype columns, and therefore the order sample ids must follow.
    pub fn sample_nodes(&self) -> impl Iterator<Item = i32> + '_ {
        self.inner.sample_nodes().iter().map(|n| i32::from(*n))
    }
}

/// Hand-written because `tskit::TreeSequence` is not `Debug`, and because the
/// useful summary of a tree sequence is its shape rather than its contents —
/// a derived impl on the pointer would print nothing an assertion failure can use.
impl std::fmt::Debug for TreeSeqHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TreeSeqHandle")
            .field("origin", &self.origin)
            .field("sequence_length", &self.sequence_length())
            .field("sample_nodes", &self.num_sample_nodes())
            .field("individuals", &self.num_individuals())
            .field("trees", &self.num_trees())
            .field("sites", &self.num_sites())
            .field("mutations", &self.num_mutations())
            .finish()
    }
}

// `tskit::TreeSequence` asserts both, and this handle adds only a `PathBuf`.
// Stated explicitly because the whole read path depends on it: without `Sync`,
// `TreesGenotypeSource` could not implement `GenotypeBatchSource`.
static_assert_send_sync!(TreeSeqHandle);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;

    #[test]
    fn table_reads_come_back_as_plain_rust() {
        let h = fixtures::three_tree_diploid_cohort();
        assert_eq!(h.num_trees(), 3);
        assert_eq!(h.num_sample_nodes(), 8);
        assert_eq!(h.num_individuals(), 4);
        let s0 = h.site(0).expect("site 0 exists");
        assert!(s0.position >= 0.0);
        assert!(!s0.ancestral_state.is_empty());
        assert!(h.site(h.num_sites()).is_none(), "out of range site is None");
    }

    #[test]
    fn every_sample_node_maps_to_an_individual() {
        let h = fixtures::three_tree_diploid_cohort();
        for node in h.sample_nodes() {
            assert!(h.node_is_sample(node));
            assert!(
                h.node_individual(node).is_some(),
                "sample node {node} has no individual, which the ploidy check relies on"
            );
        }
    }

    /// The edge accessor exists for the coverage pass, so what it has to get right
    /// is the span and the child: an edge read with `left` and `right` swapped, or
    /// with the parent where the child belongs, would make every coverage sum wrong
    /// and the isolation scan silent.
    #[test]
    fn edge_rows_come_back_as_spans_with_their_child() {
        let h = fixtures::three_tree_diploid_cohort();
        assert_eq!(h.num_edges(), 24, "the fixture's documented edge list");
        let total: f64 = (0..h.num_edges())
            .map(|row| {
                let edge = h.edge(row).expect("edge row");
                assert!(edge.left < edge.right, "edge {row} is not a forward span");
                assert!(edge.parent != edge.child, "edge {row} is a self-loop");
                edge.right - edge.left
            })
            .sum();
        // The constant right clade's four edges and the two spine edges span the
        // whole sequence; the left clade's three re-pairings are six edges each
        // over one tree's third of it.
        assert_eq!(total, 6.0 * 300.0 + 18.0 * 100.0);
        assert!(
            h.edge(h.num_edges()).is_none(),
            "one past the edge table is None"
        );
    }

    #[test]
    fn a_missing_file_is_a_trees_load_error_not_a_panic() {
        let err = TreeSeqHandle::load("/nonexistent/nope.trees").expect_err("should fail");
        assert!(matches!(err, TreesError::TreesLoad { .. }));
    }
}
