//! Validating diploidy and building the node to sample-column map.
//!
//! This is the single place that decides how a tskit sample node becomes a
//! genotype column. Everything downstream — carrier walks, bitmap building,
//! `get_sample_ids` — reads that decision from [`SampleColumns`] rather than
//! re-deriving it, because two call sites deriving it independently is exactly
//! how a dataset ends up with its haplotypes paired one way and its sample ids
//! ordered another.
//!
//! # Why the check is up front and fatal
//!
//! A tree sequence whose individuals do not own two sample nodes each still
//! converts: every carrier still lands in *some* column, the row count is still
//! right, and the output still opens. The genotypes are simply wrong — a
//! haploid cohort read as diploid turns every carrier into a het of an
//! individual it does not belong to. There is no downstream check that catches
//! that, so it is rejected here, before a single row is planned, and the message
//! names the individual and what it actually had.

use crate::error::{Result, TreesError};
use crate::trees::handle::TreeSeqHandle;

/// The only ploidy this converter supports. The design fixes it at 2; it is a
/// constant rather than a parameter so that the arithmetic relating haplotype
/// slots to columns cannot drift from the validation that guarantees it.
pub const PLOIDY: usize = 2;

/// Prefix for generated sample ids.
///
/// The individual table may carry metadata with real identifiers in it, but
/// tskit metadata is a schema-less byte blob whose encoding is per-producer;
/// parsing it is deliberately out of scope for this prototype, so ids are
/// always generated. If that changes, this is the seam to change.
pub const DEFAULT_SAMPLE_ID_PREFIX: &str = "tsk_";

/// Floor on the zero-padded width of a generated sample id.
///
/// Padding exists so that a lexicographic sort of the sample ids equals their
/// column order, which is what a user joining a phenotype table by string id
/// expects. The floor keeps the width — and therefore the ids themselves —
/// unchanged across every cohort size up to a million individuals, so a fixture
/// growing from 9 to 10 individuals does not rename every sample.
const SAMPLE_ID_MIN_DIGITS: usize = 6;

/// Marks a node that is not a sample, in the node-indexed lookup.
const NOT_A_SAMPLE: i32 = -1;

/// The mapping from tskit sample nodes to ROAR genotype columns.
///
/// One column per diploid individual, in individual-table order. Built once per
/// run and shared; nothing here is mutable after construction.
pub struct SampleColumns {
    /// Indexed by node id, sized to the whole node table: the packed slot
    /// `column * PLOIDY + haplotype`, or [`NOT_A_SAMPLE`].
    ///
    /// A `Vec` and not a `HashMap` because this is read once per carrier, and a
    /// carrier walk over tens of millions of variants performs billions of
    /// lookups: a `Vec` index is a single dependent load, while a `HashMap` adds
    /// a hash and a probe loop to each one. Sizing it to the full node table
    /// rather than to the sample nodes wastes 4 bytes per internal node — a few
    /// tens of MB at the 500k-sample target — and buys an unconditional index
    /// with no offset arithmetic and no branch for the non-sample case.
    node_slot: Vec<i32>,
    /// Column to individual-table row. Kept so an error or a metadata record can
    /// name the tskit individual a column came from, which is not recoverable
    /// from the column index when the table contains individuals that own no
    /// sample nodes.
    individual_rows: Vec<i32>,
    /// Column-ordered sample ids, ready for `GenotypeBatchSource::get_sample_ids`.
    sample_ids: Vec<String>,
}

impl SampleColumns {
    /// Validate diploidy and build the map, using [`DEFAULT_SAMPLE_ID_PREFIX`].
    pub fn from_trees(handle: &TreeSeqHandle) -> Result<Self> {
        Self::from_trees_with_prefix(handle, DEFAULT_SAMPLE_ID_PREFIX)
    }

    /// As [`SampleColumns::from_trees`], with a caller-chosen sample id prefix.
    pub fn from_trees_with_prefix(handle: &TreeSeqHandle, prefix: &str) -> Result<Self> {
        let num_individuals = handle.num_individuals();
        let num_nodes = handle.num_nodes();
        let num_sample_nodes = handle.num_sample_nodes();

        // Both checks precede the per-node walk so that a tree sequence with no
        // cohort at all is reported as such, rather than as whichever of its nodes
        // happens to be visited first.
        if num_sample_nodes == 0 {
            return Err(TreesError::Ploidy {
                detail: "the node table flags no nodes as samples, so there is no cohort to \
                         convert"
                    .to_owned(),
            });
        }
        if num_individuals == 0 {
            return Err(TreesError::Ploidy {
                detail: format!(
                    "{num_sample_nodes} sample nodes but an empty individual table: haplotypes \
                     cannot be paired into diploid genotypes without one. Simulate with \
                     msprime.sim_ancestry(ploidy=2), which writes an individual per sample"
                ),
            });
        }

        // Counts and node slots are separate: the slots hold only the first two
        // nodes seen, but the count is exact, so an over-ploid individual can be
        // reported with the number it actually had instead of "more than two".
        let mut counts = vec![0u32; num_individuals];
        let mut nodes = vec![[NOT_A_SAMPLE; PLOIDY]; num_individuals];

        for node in handle.sample_nodes() {
            let individual = handle
                .node_individual(node)
                .ok_or_else(|| orphan_sample_node(node))?;
            let individual = usize::try_from(individual)
                .ok()
                .filter(|i| *i < num_individuals)
                .ok_or_else(|| TreesError::Ploidy {
                    detail: format!(
                        "sample node {node} names individual {individual}, which is outside the \
                         individual table (0..{num_individuals})"
                    ),
                })?;
            counts[individual] += 1;
            let seen = counts[individual] as usize;
            if seen <= PLOIDY {
                nodes[individual][seen - 1] = node;
            }
        }

        for (individual, &count) in counts.iter().enumerate() {
            // Zero is not an error: a tree sequence may carry ancestral or
            // otherwise non-sampled individuals, and they simply do not become
            // columns. Only an individual that owns *some* sample node makes a
            // claim about ploidy.
            if count == 0 || count as usize == PLOIDY {
                continue;
            }
            return Err(TreesError::Ploidy {
                detail: format!(
                    "individual {individual} owns {count} sample {node_word} ({owned}), but this \
                     converter requires exactly {PLOIDY}, one per haplotype",
                    node_word = if count == 1 { "node" } else { "nodes" },
                    owned = describe_owned_nodes(&nodes[individual], count),
                ),
            });
        }

        let num_columns = counts.iter().filter(|c| **c > 0).count();
        let width = sample_id_width(num_columns);
        let mut node_slot = vec![NOT_A_SAMPLE; num_nodes];
        let mut individual_rows = Vec::with_capacity(num_columns);
        let mut sample_ids = Vec::with_capacity(num_columns);

        // Column order comes from the individual table, not from the order sample
        // nodes appear in the node table. The two coincide for msprime output, but
        // node order is an artefact of how the tables were built: re-sorting or
        // simplifying a tree sequence may renumber nodes, and a column order
        // derived from them would silently permute the cohort — every genotype
        // attributed to the wrong sample, with nothing in the output to show it.
        for (individual, &count) in counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let column = individual_rows.len();
            let mut pair = nodes[individual];
            // Haplotype 0 is the lower node id. Same argument as above one level
            // down: within an individual, iteration order is a table artefact,
            // while the node ids are data.
            pair.sort_unstable();
            for (haplotype, &node) in pair.iter().enumerate() {
                let slot =
                    i32::try_from(column * PLOIDY + haplotype).map_err(|_| TreesError::Ploidy {
                        detail: format!(
                            "cohort of {num_columns} individuals exceeds the addressable \
                             haplotype space"
                        ),
                    })?;
                // Unreachable for a table-consistent tree sequence — the node came
                // out of the node table — but an out-of-range write would either
                // panic or, with `get_mut`, silently drop a haplotype.
                let cell = usize::try_from(node)
                    .ok()
                    .and_then(|n| node_slot.get_mut(n))
                    .ok_or_else(|| TreesError::Ploidy {
                        detail: format!(
                            "sample node {node} of individual {individual} is outside the node \
                             table (0..{num_nodes})"
                        ),
                    })?;
                *cell = slot;
            }
            // Individual indices originate as i32 table row ids, so this cannot
            // fail; the fallback avoids a panic in library code rather than
            // describing a reachable state.
            individual_rows.push(i32::try_from(individual).unwrap_or(i32::MAX));
            sample_ids.push(format!("{prefix}{column:0width$}"));
        }

        Ok(Self {
            node_slot,
            individual_rows,
            sample_ids,
        })
    }

    /// Number of diploid individuals, which is the number of genotype columns.
    #[inline]
    pub fn num_individuals(&self) -> usize {
        self.individual_rows.len()
    }

    /// Number of haplotypes — twice [`SampleColumns::num_individuals`].
    #[inline]
    pub fn num_haplotypes(&self) -> usize {
        self.individual_rows.len() * PLOIDY
    }

    /// The column and haplotype a sample node belongs to, or `None` when the node
    /// is not a sample.
    ///
    /// O(1) and branch-light: this runs once per carrier, and the carrier walk is
    /// the whole decode path.
    #[inline]
    pub fn column_of(&self, node: i32) -> Option<(usize, u8)> {
        let slot = self.slot_of(node)?;
        Some((slot / PLOIDY, (slot % PLOIDY) as u8))
    }

    /// The column a sample node belongs to, ignoring which haplotype it is.
    ///
    /// The bitmap builder needs only this: a het and a hom-alt differ by how many
    /// of an individual's haplotypes carry the allele, not by which.
    #[inline]
    pub fn individual_of(&self, node: i32) -> Option<usize> {
        Some(self.slot_of(node)? / PLOIDY)
    }

    #[inline]
    fn slot_of(&self, node: i32) -> Option<usize> {
        let slot = *self.node_slot.get(usize::try_from(node).ok()?)?;
        if slot == NOT_A_SAMPLE {
            return None;
        }
        usize::try_from(slot).ok()
    }

    /// Column-ordered sample ids. `get_sample_ids` clones this.
    pub fn sample_ids(&self) -> &[String] {
        &self.sample_ids
    }

    /// The individual-table row a column came from, for diagnostics.
    pub fn individual_row(&self, column: usize) -> Option<i32> {
        self.individual_rows.get(column).copied()
    }
}

/// A sample node that belongs to no individual.
///
/// Extracted so the message is written once and reads as prose: a tree sequence
/// converted from a VCF has no individual table at all, and the fix is upstream
/// in how the simulation was authored, not in this converter.
fn orphan_sample_node(node: i32) -> TreesError {
    TreesError::Ploidy {
        detail: format!(
            "sample node {node} belongs to no individual, so it cannot be paired with another \
             haplotype into a diploid genotype. Simulate with msprime.sim_ancestry(ploidy=2), \
             which writes an individual per sample"
        ),
    }
}

/// The node ids an over- or under-ploid individual owns, for its error message.
///
/// Only the first two are recorded during the count pass, so the rendering says
/// "including" whenever there are more — a truncated list that claimed to be
/// complete would be worse than no list.
fn describe_owned_nodes(nodes: &[i32; PLOIDY], count: u32) -> String {
    let listed: Vec<String> = nodes
        .iter()
        .filter(|n| **n != NOT_A_SAMPLE)
        .map(|n| n.to_string())
        .collect();
    let joined = listed.join(", ");
    if count as usize > listed.len() {
        format!("including nodes {joined}")
    } else if listed.len() == 1 {
        format!("node {joined}")
    } else {
        format!("nodes {joined}")
    }
}

/// Zero-padded width for a cohort of `num_columns` individuals.
fn sample_id_width(num_columns: usize) -> usize {
    let mut remaining = num_columns.saturating_sub(1);
    let mut digits = 1;
    while remaining >= 10 {
        remaining /= 10;
        digits += 1;
    }
    digits.max(SAMPLE_ID_MIN_DIGITS)
}

/// Hand-written: `node_slot` has one entry per node in the tree sequence, so a
/// derived impl would dump tens of millions of integers into a test failure.
impl std::fmt::Debug for SampleColumns {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SampleColumns")
            .field("individuals", &self.num_individuals())
            .field("haplotypes", &self.num_haplotypes())
            .field("nodes_indexed", &self.node_slot.len())
            .field("first_sample_id", &self.sample_ids.first())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;

    #[test]
    fn each_individual_owns_two_haplotypes_of_one_column() {
        let h = fixtures::three_tree_diploid_cohort();
        let cols = SampleColumns::from_trees(&h).expect("fixture is diploid");
        assert_eq!(cols.num_individuals(), fixtures::COHORT_INDIVIDUALS);
        assert_eq!(cols.num_haplotypes(), fixtures::COHORT_INDIVIDUALS * 2);
        for individual in 0..fixtures::COHORT_INDIVIDUALS {
            let node = i32::try_from(individual * 2).unwrap();
            assert_eq!(cols.column_of(node), Some((individual, 0)));
            assert_eq!(cols.column_of(node + 1), Some((individual, 1)));
            assert_eq!(cols.individual_of(node), Some(individual));
            assert_eq!(cols.individual_of(node + 1), Some(individual));
        }
    }

    /// Column order must follow the individual table. Asserted through the pairing
    /// rather than through a count, because a permuted cohort has the right count.
    #[test]
    fn column_order_follows_the_individual_table() {
        let h = fixtures::three_tree_diploid_cohort();
        let cols = SampleColumns::from_trees(&h).expect("fixture is diploid");
        let columns: Vec<usize> = (0..8)
            .map(|node| cols.individual_of(node).expect("sample node"))
            .collect();
        assert_eq!(columns, vec![0, 0, 1, 1, 2, 2, 3, 3]);
        for column in 0..fixtures::COHORT_INDIVIDUALS {
            assert_eq!(
                cols.individual_row(column),
                Some(i32::try_from(column).unwrap())
            );
        }
    }

    /// The sentinel path. An internal node handed to `column_of` must be rejected,
    /// not folded into column 0 — a decoder that walked carriers from the wrong
    /// tree would otherwise attribute internal nodes to a real sample.
    #[test]
    fn internal_and_out_of_range_nodes_have_no_column() {
        let h = fixtures::three_tree_diploid_cohort();
        let cols = SampleColumns::from_trees(&h).expect("fixture is diploid");
        for node in [8, 12, fixtures::ROOT_NODE] {
            assert_eq!(cols.column_of(node), None, "node {node} is not a sample");
        }
        assert_eq!(cols.column_of(-1), None);
        assert_eq!(
            cols.column_of(i32::try_from(h.num_nodes()).unwrap()),
            None,
            "one past the node table"
        );
    }

    #[test]
    fn sample_ids_are_column_ordered_and_zero_padded() {
        let h = fixtures::three_tree_diploid_cohort();
        let cols = SampleColumns::from_trees(&h).expect("fixture is diploid");
        assert_eq!(
            cols.sample_ids(),
            ["tsk_000000", "tsk_000001", "tsk_000002", "tsk_000003"]
        );
        let prefixed =
            SampleColumns::from_trees_with_prefix(&h, "sim").expect("fixture is diploid");
        assert_eq!(prefixed.sample_ids()[3], "sim000003");
    }

    /// Padding must be wide enough for the largest column, and stable below the
    /// floor: a sorted list of ids has to stay in column order.
    #[test]
    fn sample_id_width_is_stable_below_a_million_and_grows_above_it() {
        assert_eq!(sample_id_width(1), SAMPLE_ID_MIN_DIGITS);
        assert_eq!(sample_id_width(500_000), SAMPLE_ID_MIN_DIGITS);
        assert_eq!(sample_id_width(1_000_000), SAMPLE_ID_MIN_DIGITS);
        assert_eq!(sample_id_width(1_000_001), 7);
        assert_eq!(sample_id_width(0), SAMPLE_ID_MIN_DIGITS);
    }

    #[test]
    fn a_haploid_cohort_is_rejected_naming_the_individual() {
        let h = fixtures::cohort_with_ploidies(&[2, 1, 2], 0);
        let err = SampleColumns::from_trees(&h).expect_err("individual 1 is haploid");
        let TreesError::Ploidy { detail } = &err else {
            panic!("expected a ploidy error, got {err:?}");
        };
        assert!(
            detail.contains("individual 1 owns 1 sample node (node 2)"),
            "message must name the offending individual and its count: {detail}"
        );
    }

    #[test]
    fn an_over_ploid_individual_is_rejected_with_its_actual_count() {
        let h = fixtures::cohort_with_ploidies(&[2, 3], 0);
        let err = SampleColumns::from_trees(&h).expect_err("individual 1 is triploid");
        let TreesError::Ploidy { detail } = &err else {
            panic!("expected a ploidy error, got {err:?}");
        };
        assert!(
            detail.contains("individual 1 owns 3 sample nodes (including nodes 2, 3)"),
            "the exact count is what makes the message actionable: {detail}"
        );
    }

    #[test]
    fn a_sample_node_without_an_individual_is_rejected() {
        let h = fixtures::cohort_with_ploidies(&[2], 2);
        let err = SampleColumns::from_trees(&h).expect_err("two orphan haplotypes");
        assert!(
            matches!(&err, TreesError::Ploidy { detail } if detail.contains("no individual")),
            "got {err:?}"
        );
    }

    #[test]
    fn sample_nodes_without_an_individual_table_are_rejected() {
        let h = fixtures::cohort_with_ploidies(&[], 2);
        let err = SampleColumns::from_trees(&h).expect_err("no individual table");
        assert!(
            matches!(&err, TreesError::Ploidy { detail }
                     if detail.contains("empty individual table")),
            "the empty table is the actionable fact, not whichever node was visited first: {err:?}"
        );
    }

    /// An individual that owns no sample node is not a ploidy violation, and must
    /// not become a column either — otherwise the cohort gains a phantom sample
    /// whose genotypes are all hom-ref.
    #[test]
    fn individuals_owning_no_sample_nodes_are_not_columns() {
        let h = fixtures::cohort_with_ploidies(&[2, 0, 2], 0);
        let cols = SampleColumns::from_trees(&h).expect("zero-node individuals are allowed");
        assert_eq!(cols.num_individuals(), 2);
        assert_eq!(cols.individual_row(1), Some(2), "column 1 is individual 2");
        assert_eq!(cols.individual_of(2), Some(1));
    }
}
