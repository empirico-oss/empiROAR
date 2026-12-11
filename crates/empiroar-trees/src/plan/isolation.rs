//! Which sample nodes can be *isolated* anywhere, decided once from the edge table.
//!
//! # What is being fixed
//!
//! A sample node with no parent and no children over a tree's interval inherited
//! from nothing. tskit calls it *isolated*, reports `-1` for it in
//! `variant.genotypes`, and its own VCF writer defaults to
//! `isolated_as_missing=True` and emits `.|.`. The carrier walk cannot see such a
//! sample at all — it is below no mutation, so it simply never appears — and a
//! decoder that took "not a carrier" to mean "hom-ref" would write a reference
//! genotype for an individual that has no ancestry to have inherited one from.
//! That is a fabricated call, not a conservative one, and this module is what
//! keeps it out of the dataset.
//!
//! There is no policy flag. tskit's answer is missing, an invented hom-ref is
//! wrong at every cohort size, and a second code path is a second thing to get
//! wrong — so the behaviour is unconditional.
//!
//! # Why this is not `O(num_samples)` per site
//!
//! The naive rule — ask every sample node whether it is isolated, at every site —
//! is exactly the cost [`crate::decode::carriers`] is built never to pay: at 500k
//! diploids and tens of millions of sites it is a million predicate calls per row
//! against a carrier set that is usually a handful of samples. It would also make
//! the overwhelmingly common case — a fully coalesced msprime run, in which
//! nothing is ever isolated — pay the most.
//!
//! So the work is split in two, and the common case pays for neither half:
//!
//! 1. **Candidates, once per tree sequence.** A sample node can only be isolated
//!    somewhere if its *parent-edge coverage* is less than the sequence length. A
//!    node has at most one parent at any position, so its parent-edge intervals
//!    are disjoint and the sum of their lengths is exactly the measure of the
//!    region where it has ancestry above it. One pass over the edge table
//!    accumulating `right - left` per sample node therefore answers the question
//!    exactly, in `O(num_edges)` time and `O(num_sample_nodes)` memory — the
//!    coverage array is indexed by haplotype slot through [`SampleColumns`], not
//!    by node id, so an ARG with tens of millions of internal nodes costs nothing
//!    beyond its cohort.
//! 2. **Resolution, once per tree.** Whether a candidate is *actually* isolated
//!    depends only on the tree, so [`IsolationCandidates::resolve_into`] is
//!    driven per tree rather than per row and [`crate::source`] caches the result
//!    on the cursor's tree index. Its cost is the candidate count, which is zero
//!    for a coalesced run.
//!
//! A fully coalesced sequence yields no candidates, and the whole path collapses
//! to one `Bitmap::is_empty` check per row.
//!
//! # The direction of the coverage tolerance
//!
//! Coverage is accumulated in `f64`, so the comparison against the sequence
//! length needs a tolerance, and the two directions are not symmetric:
//!
//! * **Under-counting coverage** admits a candidate that turns out not to be
//!   isolated anywhere. That is free — step 2 resolves every candidate exactly
//!   against the tree, so a spurious candidate costs two array loads per tree and
//!   changes no genotype.
//! * **Over-counting coverage** excludes a node that *is* isolated somewhere, and
//!   the result is the fabricated hom-ref this module exists to prevent.
//!
//! The comparison is therefore biased toward admitting: a node is a candidate
//! unless its coverage reaches `sequence_length` to within
//! [`COVERAGE_RELATIVE_TOLERANCE`]. The tolerance is relative because the error
//! is: summing `k` interval widths that partition `[0, L)` leaves a residual on
//! the order of `k` times the unit round-off of `L`, so an absolute tolerance
//! would be wrong by the same factor the coordinate space spans. `1e-12` is about
//! four thousand times `f64::EPSILON`, which covers a per-node edge count in the
//! thousands and still leaves the tolerance well below the resolution at which a
//! site is even addressable: [`crate::plan::positions`] rounds a coordinate to an
//! integer base pair, and at a coordinate space of `1e9` the tolerance is a
//! thousandth of one base pair. An ancestry gap narrower than that is not a gap
//! a `.trees` producer can express a site inside.

use croaring::Bitmap;

use crate::error::{Result, TreesError};
use crate::plan::ploidy::{SampleColumns, PLOIDY};
use crate::trees::cursor::TreeCursor;
use crate::trees::handle::TreeSeqHandle;

/// Slack on the "is this node's coverage the whole sequence?" comparison,
/// relative to the sequence length. See the module docs for why it is relative
/// and why it is biased toward admitting a candidate.
const COVERAGE_RELATIVE_TOLERANCE: f64 = 1e-12;

/// A sample node that is unparented somewhere, and the column it belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Candidate {
    node: i32,
    column: u32,
}

/// The sample nodes a tree sequence could isolate, and nothing else.
///
/// One per tree sequence, shared behind an `Arc` exactly as [`SampleColumns`] is:
/// coverage is a property of the whole coordinate space, so a per-chromosome copy
/// would re-derive one answer once per chromosome and invite the two to disagree.
/// Deliberately a type of its own rather than a field on `SampleColumns`, which
/// is about mapping nodes to columns and has no business holding an ancestry fact.
pub struct IsolationCandidates {
    /// Ascending by sample-node id, which is the order the node table hands them
    /// out in. Empty for every fully coalesced tree sequence, which is what makes
    /// the decode path's fast test an emptiness check.
    candidates: Vec<Candidate>,
    /// Sample nodes examined, for the `Debug` line and for a report that wants to
    /// say how small the candidate set is relative to the cohort.
    sample_nodes: usize,
}

impl IsolationCandidates {
    /// Scan the edge table for sample nodes whose ancestry does not cover the
    /// whole coordinate space.
    ///
    /// `columns` must be the cohort's own map: it is what bounds the coverage
    /// array to the sample nodes and what turns a node into the column a missing
    /// call is recorded against.
    pub fn scan(handle: &TreeSeqHandle, columns: &SampleColumns) -> Result<Self> {
        let individuals = columns.num_individuals();
        // Once per scan rather than once per candidate, matching the carrier
        // walk: a cohort whose columns do not fit a `u32` cannot index a ROAR
        // bitmap at all, so the failure belongs to the cohort and not to a node.
        u32::try_from(individuals).map_err(|_| TreesError::Config {
            detail: format!(
                "{individuals} genotype columns do not fit a u32, so they cannot index a ROAR \
                 bitmap"
            ),
        })?;

        let sequence_length = handle.sequence_length();
        let mut coverage = vec![0.0f64; columns.num_haplotypes()];
        for row in 0..handle.num_edges() {
            let edge = handle.edge(row).ok_or_else(|| short_edge_table(row))?;
            // Internal children are the overwhelming majority of the edge table
            // and contribute nothing: only a *sample* node's coverage can make a
            // genotype missing.
            let Some((column, haplotype)) = columns.column_of(edge.child) else {
                continue;
            };
            coverage[column * PLOIDY + usize::from(haplotype)] += edge.right - edge.left;
        }

        let covered = sequence_length * (1.0 - COVERAGE_RELATIVE_TOLERANCE);
        let mut candidates = Vec::new();
        let mut sample_nodes = 0usize;
        for node in handle.sample_nodes() {
            sample_nodes += 1;
            // `None` is unreachable — the node came out of the sample-node list,
            // and `SampleColumns` was built from that same list — and skipping is
            // the wrong response either way, so it is reported. A node with no
            // column has no bitmap index to be missing in.
            let (column, haplotype) =
                columns.column_of(node).ok_or_else(|| TreesError::Config {
                    detail: format!(
                        "sample node {node} has no genotype column, so its ancestry cannot be \
                     resolved; the column map and the tree sequence must be the same cohort's"
                    ),
                })?;
            if coverage[column * PLOIDY + usize::from(haplotype)] < covered {
                candidates.push(Candidate {
                    node,
                    column: column as u32,
                });
            }
        }
        Ok(Self {
            candidates,
            sample_nodes,
        })
    }

    /// True when no sample node can be isolated anywhere.
    ///
    /// The whole fast path: a coalesced run answers `true` and every row below
    /// skips the isolation work entirely.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.candidates.is_empty()
    }

    /// How many sample nodes have an ancestry gap.
    ///
    /// Haplotypes, not individuals: a diploid with one gap contributes one.
    #[inline]
    pub fn len(&self) -> usize {
        self.candidates.len()
    }

    /// The sample nodes to be resolved, ascending. For tests and diagnostics.
    pub fn nodes(&self) -> impl Iterator<Item = i32> + '_ {
        self.candidates.iter().map(|c| c.node)
    }

    /// The genotype columns those nodes belong to, with duplicates, in node order.
    pub fn columns(&self) -> impl Iterator<Item = u32> + '_ {
        self.candidates.iter().map(|c| c.column)
    }

    /// Replace `out` with the columns that are genuinely isolated in `cursor`'s
    /// current tree.
    ///
    /// Columns, not haplotypes, and that collapse is the rule rather than a
    /// convenience: `ETXRoaringGenotype`'s three bitmaps are indexed by
    /// individual and carry no half-missing state, so an individual with *either*
    /// haplotype isolated is missing. That is the same convention
    /// `empiroar-vcf`'s `HalfCallPolicy` already applies to a `./1` — default
    /// `Missing`, "never inventing a call" — reached here by the same reasoning
    /// rather than invented for this format.
    ///
    /// Takes `out` rather than returning a `Bitmap` so a cached one is refilled in
    /// place: the caller resolves once per tree and holds the result across every
    /// row of it.
    pub fn resolve_into(&self, cursor: &TreeCursor<'_>, out: &mut Bitmap) {
        out.clear();
        for candidate in &self.candidates {
            if cursor.is_isolated(candidate.node) {
                // Idempotent, which is what makes the two haplotypes of a fully
                // isolated individual one missing column rather than two.
                out.add(candidate.column);
            }
        }
    }
}

/// Hand-written for the same reason [`SampleColumns`]'s is: the useful summary is
/// how few candidates there are against the cohort, and a derived impl would put
/// every one of them into a failing assertion.
impl std::fmt::Debug for IsolationCandidates {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IsolationCandidates")
            .field("candidates", &self.candidates.len())
            .field("sample_nodes", &self.sample_nodes)
            .finish()
    }
}

fn short_edge_table(row: usize) -> TreesError {
    TreesError::Tskit {
        context: format!("reading edge table row {row}"),
        source: "the edge table is shorter than its own row count".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;

    fn scan(handle: &TreeSeqHandle) -> IsolationCandidates {
        let columns = SampleColumns::from_trees(handle).expect("fixtures are diploid");
        IsolationCandidates::scan(handle, &columns).expect("the edge table reads")
    }

    /// The fast path, asserted on the candidate set rather than on timing: every
    /// coalesced fixture in the crate must produce *no* candidate, so the decode
    /// path's whole isolation cost is one emptiness check per row.
    #[test]
    fn a_fully_coalesced_cohort_yields_no_candidates() {
        for (label, handle) in [
            ("three tree", fixtures::three_tree_diploid_cohort()),
            ("multiallelic", fixtures::multiallelic_diploid_cohort()),
            ("colliding", fixtures::colliding_position_cohort()),
            ("nested", fixtures::nested_mutation_diploid_cohort()),
            ("thrice mutated", fixtures::thrice_mutated_site_cohort()),
        ] {
            let candidates = scan(&handle);
            assert!(
                candidates.is_empty(),
                "{label} isolates nobody, but the scan proposed {:?}",
                candidates.nodes().collect::<Vec<_>>()
            );
            assert_eq!(candidates.len(), 0);
        }
    }

    /// The zero-coverage case: two sample nodes that appear in no edge at all.
    #[test]
    fn a_sample_node_with_no_edges_is_a_candidate() {
        let handle = fixtures::isolated_individual_cohort();
        let candidates = scan(&handle);
        assert_eq!(candidates.nodes().collect::<Vec<_>>(), vec![4, 5]);
        assert_eq!(
            candidates.columns().collect::<Vec<_>>(),
            vec![fixtures::ISOLATED_COLUMN, fixtures::ISOLATED_COLUMN],
            "both haplotypes of one individual, which resolve to one column"
        );
    }

    /// The case a scan that only looked for *absence* from the edge table would
    /// miss: n3 has a parent edge, over half the sequence. Coverage is the test,
    /// not presence.
    #[test]
    fn a_partially_covered_sample_node_is_a_candidate() {
        let handle = fixtures::partial_ancestry_cohort();
        let candidates = scan(&handle);
        assert_eq!(
            candidates.nodes().collect::<Vec<_>>(),
            vec![3],
            "n0, n1 and n2 span the whole sequence; n3 spans half of it"
        );
        assert_eq!(candidates.columns().collect::<Vec<_>>(), vec![1]);
    }

    /// Candidacy is a question about the whole coordinate space; isolation is a
    /// question about one tree. The two must not be confused, and this fixture is
    /// where they differ: n3 is a candidate everywhere and isolated only in the
    /// second tree.
    #[test]
    fn a_candidate_resolves_per_tree_rather_than_once() {
        let handle = fixtures::partial_ancestry_cohort();
        let candidates = scan(&handle);
        let mut resolved = Bitmap::new();
        let mut cursor = TreeCursor::from_start(&handle).expect("a cursor over the fixture");

        assert!(cursor.advance(), "tree 0");
        assert_eq!(cursor.interval(), (0.0, 100.0));
        candidates.resolve_into(&cursor, &mut resolved);
        assert!(
            resolved.is_empty(),
            "n3 has a parent over [0, 100), so nothing is isolated there"
        );

        assert!(cursor.advance(), "tree 1");
        assert_eq!(cursor.interval(), (100.0, 200.0));
        candidates.resolve_into(&cursor, &mut resolved);
        assert_eq!(
            resolved.iter().collect::<Vec<_>>(),
            vec![1],
            "n3 loses its parent at 100, so its individual is uncalled from there on"
        );
    }

    /// Both haplotypes of a fully isolated individual are candidates, and they
    /// must resolve to *one* column — the bitmaps are indexed by individual.
    #[test]
    fn two_isolated_haplotypes_resolve_to_one_missing_column() {
        let handle = fixtures::isolated_individual_cohort();
        let candidates = scan(&handle);
        let mut resolved = Bitmap::new();
        let mut cursor = TreeCursor::from_start(&handle).expect("a cursor over the fixture");
        assert!(cursor.advance());
        candidates.resolve_into(&cursor, &mut resolved);
        assert_eq!(
            resolved.iter().collect::<Vec<_>>(),
            vec![fixtures::ISOLATED_COLUMN]
        );
        assert_eq!(
            resolved.cardinality(),
            1,
            "one individual, not two haplotypes"
        );
    }

    /// `resolve_into` refills rather than accumulates. A cached bitmap is reused
    /// across trees, so a resolution that only added would leave a column missing
    /// on every tree after the one that isolated it.
    #[test]
    fn resolving_clears_what_an_earlier_tree_left_behind() {
        let handle = fixtures::partial_ancestry_cohort();
        let candidates = scan(&handle);
        let mut resolved = Bitmap::new();

        // Second tree first, so the buffer genuinely holds a stale column.
        let mut cursor = TreeCursor::at_position(&handle, 150.0, 150).expect("seek");
        assert!(cursor.advance());
        candidates.resolve_into(&cursor, &mut resolved);
        assert_eq!(resolved.iter().collect::<Vec<_>>(), vec![1]);

        let mut first = TreeCursor::from_start(&handle).expect("cursor");
        assert!(first.advance());
        candidates.resolve_into(&first, &mut resolved);
        assert!(
            resolved.is_empty(),
            "the first tree isolates nobody, so the buffer must come back empty"
        );
    }

    /// The tolerance's direction. A node covered to within the tolerance is not a
    /// candidate; one short by more than it is. Asserted through a coverage sum
    /// built here rather than through a fixture, because the interesting widths
    /// are unrepresentable as a tree sequence.
    #[test]
    fn the_coverage_comparison_admits_a_gap_and_ignores_round_off() {
        let length = 1.0e9_f64;
        let threshold = length * (1.0 - COVERAGE_RELATIVE_TOLERANCE);
        assert!(
            length - 4.0 * f64::EPSILON * length >= threshold,
            "a few ulps of accumulated round-off must not look like an ancestry gap"
        );
        assert!(
            length - 1.0 < threshold,
            "a gap of a whole base pair must be admitted as a candidate"
        );
        assert!(
            threshold < length,
            "the threshold must be strictly short of the sequence length"
        );
    }
}
