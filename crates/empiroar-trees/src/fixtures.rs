//! Deterministic tree sequences built in-process.
//!
//! Rust tests must not need Python. msprime is the tool users reach for to
//! *author* a simulation and is a dependency of the Python package, but nothing in
//! `cargo test` may depend on a Python interpreter being present — so the fixtures
//! here are assembled from tskit's table API directly. They are small,
//! hand-verifiable, and their topology is written down in the doc comments so a
//! failing assertion can be checked by reading rather than by re-deriving.
//!
//! [`scaled_diploid_cohort`] is the one exception, and licensing is why it is here
//! rather than in a benchmark harness that calls msprime. msprime is GPLv3 and is
//! deliberately absent from the workspace lock and from every dependency group, so
//! a *measurement* of this stack cannot be driven by a real ARG without putting a
//! GPL package between the benchmark and anyone who might run it. Its topology is
//! documented in the same `text` block convention as the others even though no
//! individual row of it is worth reading by hand: what has to be checkable there is
//! the shape, the determinism and the allele-frequency spectrum, because those are
//! what decide whether a number measured over it means anything.

use std::path::Path;

use crate::error::{Result, TreesError};
use crate::plan::ploidy::PLOIDY;
use crate::plan::policy::splitmix64;
use crate::trees::handle::TreeSeqHandle;

/// The root node of [`three_tree_diploid_cohort`]. Every sample sits below it in
/// every tree, which makes it the natural node to assert a full carrier walk
/// against.
pub const ROOT_NODE: i32 = 16;

/// Number of diploid individuals in [`three_tree_diploid_cohort`].
pub const COHORT_INDIVIDUALS: usize = 4;

/// A four-individual diploid cohort with three trees and six sites.
///
/// ```text
/// coordinate space: [0, 300)
/// individuals:      0=(n0,n1) 1=(n2,n3) 2=(n4,n5) 3=(n6,n7)
/// sample nodes:     0..=7        (time 0)
/// internal:         8..=13 (time 1)   14=L, 15=R (time 5)   16=root (time 10)
///
/// right clade is constant across all three trees:  15 -> {4,5,6,7}
/// left clade re-pairs at each of the two breakpoints:
///   tree 0  [  0, 100):  14 -> { 8 -> (0,1),  9 -> (2,3) }
///   tree 1  [100, 200):  14 -> {10 -> (0,2), 11 -> (1,3) }
///   tree 2  [200, 300):  14 -> {12 -> (0,3), 13 -> (1,2) }
///
/// sites (position, ancestral, mutation node, derived):
///   tree 0:  10.0 A -> n8  T      (carriers 0,1  -> individual 0 is a hom-alt)
///            50.0 C -> n3  G      (carriers 3    -> individual 1 is a het)
///   tree 1: 110.0 G -> n10 A      (carriers 0,2  -> individuals 0 and 1 both het)
///           150.0 T -> n1  C      (carriers 1    -> individual 0 is a het)
///   tree 2: 210.0 A -> n12 G      (carriers 0,3  -> individuals 0 and 1 both het)
///           250.0 C -> n5  T      (carriers 5    -> individual 2 is a het)
/// ```
///
/// The re-pairing is deliberate: a node id means different carriers in different
/// trees, so a decoder that caches carriers across a breakpoint, or that reads a
/// site from the wrong tree, produces visibly wrong genotypes rather than
/// plausible ones.
pub fn three_tree_diploid_cohort() -> TreeSeqHandle {
    let mut t = tskit::TableCollection::new(300.0).expect("sequence length is valid");

    for _ in 0..COHORT_INDIVIDUALS {
        t.add_individual(tskit::IndividualFlags::default(), None, None)
            .expect("individual row");
    }
    // Sample nodes, two per individual, in individual order — which is what makes
    // haplotype column 2i / 2i+1 correspond to individual i.
    for i in 0..COHORT_INDIVIDUALS {
        for _ in 0..2 {
            t.add_node(
                tskit::NodeFlags::new_sample(),
                0.0,
                -1,
                i32::try_from(i).expect("small index"),
            )
            .expect("sample node");
        }
    }
    // 8..=13: the six re-pairing internal nodes of the left clade.
    for _ in 0..6 {
        t.add_node(tskit::NodeFlags::default(), 1.0, -1, -1)
            .expect("internal node");
    }
    let left = t
        .add_node(tskit::NodeFlags::default(), 5.0, -1, -1)
        .expect("left clade");
    let right = t
        .add_node(tskit::NodeFlags::default(), 5.0, -1, -1)
        .expect("right clade");
    let root = t
        .add_node(tskit::NodeFlags::default(), 10.0, -1, -1)
        .expect("root");
    assert_eq!(
        i32::from(root),
        ROOT_NODE,
        "ROOT_NODE must track the fixture"
    );

    for (l, r, parent, child) in [
        // constant right clade
        (0.0, 300.0, i32::from(right), 4),
        (0.0, 300.0, i32::from(right), 5),
        (0.0, 300.0, i32::from(right), 6),
        (0.0, 300.0, i32::from(right), 7),
        // tree 0
        (0.0, 100.0, 8, 0),
        (0.0, 100.0, 8, 1),
        (0.0, 100.0, 9, 2),
        (0.0, 100.0, 9, 3),
        (0.0, 100.0, i32::from(left), 8),
        (0.0, 100.0, i32::from(left), 9),
        // tree 1
        (100.0, 200.0, 10, 0),
        (100.0, 200.0, 10, 2),
        (100.0, 200.0, 11, 1),
        (100.0, 200.0, 11, 3),
        (100.0, 200.0, i32::from(left), 10),
        (100.0, 200.0, i32::from(left), 11),
        // tree 2
        (200.0, 300.0, 12, 0),
        (200.0, 300.0, 12, 3),
        (200.0, 300.0, 13, 1),
        (200.0, 300.0, 13, 2),
        (200.0, 300.0, i32::from(left), 12),
        (200.0, 300.0, i32::from(left), 13),
        // spine
        (0.0, 300.0, i32::from(root), i32::from(left)),
        (0.0, 300.0, i32::from(root), i32::from(right)),
    ] {
        t.add_edge(l, r, parent, child).expect("edge row");
    }

    // A mutation's time must be no younger than its node's, so each entry carries
    // one explicitly rather than sharing a constant.
    for (position, ancestral, node, mutation_time, derived) in [
        (10.0, b"A", 8i32, 1.5, b"T"),
        (50.0, b"C", 3, 0.5, b"G"),
        (110.0, b"G", 10, 1.5, b"A"),
        (150.0, b"T", 1, 0.5, b"C"),
        (210.0, b"A", 12, 1.5, b"G"),
        (250.0, b"C", 5, 0.5, b"T"),
    ] {
        let site = t.add_site(position, Some(ancestral)).expect("site row");
        t.add_mutation(site, node, -1, mutation_time, Some(derived))
            .expect("mutation row");
    }

    finalize(t, "fixture:three_tree_diploid_cohort")
}

/// A cohort with hand-chosen ploidies, for the rejection paths.
///
/// `nodes_per_individual[i]` is how many sample nodes individual `i` owns;
/// `unattached_sample_nodes` further sample nodes belong to no individual at all
/// (`individual = -1`, which is what a tree sequence converted from a VCF looks
/// like). All sample nodes are children of one root, so the result is a valid
/// single-tree sequence over `[0, 100)` with no sites.
///
/// ```text
/// cohort_with_ploidies(&[1, 1, 1], 0)  three haploid individuals
/// cohort_with_ploidies(&[3], 0)        one triploid individual
/// cohort_with_ploidies(&[2], 2)        one diploid plus two orphan haplotypes
/// cohort_with_ploidies(&[], 2)         sample nodes but no individual table
/// ```
///
/// Parameterised rather than shipped as one fixture per shape because the
/// ploidy check has to name *which* individual is wrong and *what* it had, and
/// that message is only worth asserting against several different wrong shapes.
pub fn cohort_with_ploidies(
    nodes_per_individual: &[usize],
    unattached_sample_nodes: usize,
) -> TreeSeqHandle {
    let mut t = tskit::TableCollection::new(100.0).expect("sequence length is valid");

    for _ in nodes_per_individual {
        t.add_individual(tskit::IndividualFlags::default(), None, None)
            .expect("individual row");
    }
    let mut sample_nodes = Vec::new();
    for (individual, count) in nodes_per_individual.iter().enumerate() {
        for _ in 0..*count {
            sample_nodes.push(
                t.add_node(
                    tskit::NodeFlags::new_sample(),
                    0.0,
                    -1,
                    i32::try_from(individual).expect("small index"),
                )
                .expect("sample node"),
            );
        }
    }
    for _ in 0..unattached_sample_nodes {
        sample_nodes.push(
            t.add_node(tskit::NodeFlags::new_sample(), 0.0, -1, -1)
                .expect("unattached sample node"),
        );
    }
    let root = t
        .add_node(tskit::NodeFlags::default(), 1.0, -1, -1)
        .expect("root");
    for child in sample_nodes {
        t.add_edge(0.0, 100.0, root, child).expect("edge row");
    }

    finalize(t, "fixture:cohort_with_ploidies")
}

/// Number of diploid individuals in [`multiallelic_diploid_cohort`].
pub const MULTIALLELIC_INDIVIDUALS: usize = 3;

/// A three-individual diploid cohort whose first site carries three ALTs.
///
/// ```text
/// coordinate space: [0, 100)   one tree, no breakpoints
/// individuals:      0=(n0,n1) 1=(n2,n3) 2=(n4,n5)
/// internal:         6 -> (0,1)   7 -> (2,3)   8 -> (4,5)   (time 1)
///                   9 = root -> {6, 7, 8}                  (time 2)
///
/// sites and mutations, in mutation-table row order:
///   site 0  position 20.4  ancestral A
///     row 0  node 6  time 1.8  derived G   (carriers 0,1  -> individual 0 hom-alt)
///     row 1  node 7  time 1.2  derived T   (carriers 2,3  -> individual 1 hom-alt)
///     row 2  node 5  time 0.5  derived C   (carrier  5    -> individual 2 het)
///   site 1  position 60.0  ancestral C
///     row 3  node 0  time 0.5  derived T   (carrier  0    -> individual 0 het)
/// ```
///
/// Four rows: `bp 20 A>C`, `bp 20 A>G`, `bp 20 A>T`, `bp 60 C>T`. The mutation
/// times are deliberately distinct so the mutation table's row order is fixed by
/// tskit's sort (site, then time descending) rather than by a tie-break, and they
/// are chosen so that order — `G`, `T`, `C` — is *not* the ALT order. ALT order
/// comes from the derived-state bytes, so the three rows of site 0 reference
/// mutation rows 2, 0 and 1 in that sequence; a planner that grouped mutations in
/// table order would pass this fixture's row count and positions and still hand
/// the decoder the wrong carriers for every ALT.
pub fn multiallelic_diploid_cohort() -> TreeSeqHandle {
    let mut t = tskit::TableCollection::new(100.0).expect("sequence length is valid");

    for _ in 0..MULTIALLELIC_INDIVIDUALS {
        t.add_individual(tskit::IndividualFlags::default(), None, None)
            .expect("individual row");
    }
    for i in 0..MULTIALLELIC_INDIVIDUALS {
        for _ in 0..2 {
            t.add_node(
                tskit::NodeFlags::new_sample(),
                0.0,
                -1,
                i32::try_from(i).expect("small index"),
            )
            .expect("sample node");
        }
    }
    // 6, 7, 8: one parent per individual pair, so a mutation above a pair makes
    // that individual a hom-alt and cannot touch any other.
    for _ in 0..3 {
        t.add_node(tskit::NodeFlags::default(), 1.0, -1, -1)
            .expect("internal node");
    }
    let root = t
        .add_node(tskit::NodeFlags::default(), 2.0, -1, -1)
        .expect("root");

    for (parent, child) in [
        (6, 0),
        (6, 1),
        (7, 2),
        (7, 3),
        (8, 4),
        (8, 5),
        (i32::from(root), 6),
        (i32::from(root), 7),
        (i32::from(root), 8),
    ] {
        t.add_edge(0.0, 100.0, parent, child).expect("edge row");
    }

    let multiallelic = t.add_site(20.4, Some(b"A")).expect("site row");
    for (node, time, derived) in [(6i32, 1.8, b"G"), (7, 1.2, b"T"), (5, 0.5, b"C")] {
        t.add_mutation(multiallelic, node, -1, time, Some(derived))
            .expect("mutation row");
    }
    let biallelic = t.add_site(60.0, Some(b"C")).expect("site row");
    t.add_mutation(biallelic, 0, -1, 0.5, Some(b"T"))
        .expect("mutation row");

    finalize(t, "fixture:multiallelic_diploid_cohort")
}

/// A two-individual diploid cohort whose two sites round to the same base pair.
///
/// ```text
/// coordinate space: [0, 10)   one tree
/// individuals:      0=(n0,n1) 1=(n2,n3)
/// internal:         4 -> (0,1)   5 -> (2,3)   (time 1)   6 = root -> {4, 5}  (time 2)
///
/// sites (position, ancestral, mutation node, derived):
///   4.2  A -> n0  T      (carrier 0 -> individual 0 het)
///   4.4  C -> n2  G      (carrier 2 -> individual 1 het)
/// ```
///
/// Both positions round to bp 4, so the second site must be bumped to bp 5: one
/// bumped site, a maximum bump of 1 bp, and positions that remain strictly
/// increasing. The two sites carry different ancestral states so that a plan which
/// silently merged them — rather than bumping — would also get a REF wrong, which
/// is the failure the bump policy exists to avoid.
pub fn colliding_position_cohort() -> TreeSeqHandle {
    let mut t = tskit::TableCollection::new(10.0).expect("sequence length is valid");

    for _ in 0..2 {
        t.add_individual(tskit::IndividualFlags::default(), None, None)
            .expect("individual row");
    }
    for individual in 0..2i32 {
        for _ in 0..2 {
            t.add_node(tskit::NodeFlags::new_sample(), 0.0, -1, individual)
                .expect("sample node");
        }
    }
    for _ in 0..2 {
        t.add_node(tskit::NodeFlags::default(), 1.0, -1, -1)
            .expect("internal node");
    }
    let root = t
        .add_node(tskit::NodeFlags::default(), 2.0, -1, -1)
        .expect("root");

    for (parent, child) in [
        (4, 0),
        (4, 1),
        (5, 2),
        (5, 3),
        (i32::from(root), 4),
        (i32::from(root), 5),
    ] {
        t.add_edge(0.0, 10.0, parent, child).expect("edge row");
    }

    for (position, ancestral, node, derived) in [(4.2, b"A", 0i32, b"T"), (4.4, b"C", 2, b"G")] {
        let site = t.add_site(position, Some(ancestral)).expect("site row");
        t.add_mutation(site, node, -1, 0.5, Some(derived))
            .expect("mutation row");
    }

    finalize(t, "fixture:colliding_position_cohort")
}

/// Number of diploid individuals in [`nested_mutation_diploid_cohort`].
pub const NESTED_MUTATION_INDIVIDUALS: usize = 4;

/// A four-individual diploid cohort whose mutations override one another.
///
/// ```text
/// coordinate space: [0, 100)   one tree, no breakpoints
/// individuals:      0=(n0,n1) 1=(n2,n3) 2=(n4,n5) 3=(n6,n7)
/// internal:         8 -> (0,1)  9 -> (2,3)  10 -> (4,5)  11 -> (6,7)   (time 1)
///                   12 -> (8,9)  13 -> (10,11)                         (time 2)
///                   14 = root -> {12, 13}                              (time 3)
///
/// sites and mutations, in mutation-table row order:
///   site 0  position 10.0  ancestral A
///     row 0  node 12  time 2.5  derived T   (samples 0,1,2,3)
///     row 1  node  9  time 1.5  derived C   (samples 2,3; nested inside row 0)
///   site 1  position 50.0  ancestral G
///     row 2  node  4  time 0.8  derived A   (sample 4)
///     row 3  node  4  time 0.4  derived A   (sample 4 again; same state)
/// ```
///
/// The rows, and the only correct carriers for them: `bp 10 A>C` is an alt-hom
/// individual 1, `bp 10 A>T` is an alt-hom individual 0 *and nothing else*, and
/// `bp 50 G>A` is a het individual 2.
///
/// Two shapes that one carrier walk per mutation gets wrong:
///
/// * Individual 1's haplotypes lie below both of site 0's mutations, and the later
///   one in table order decides their state, so they are `C` and not `T`. A
///   decoder that unioned the carriers of the `T` row's own mutation would report
///   individual 1 as a second alt-hom there, doubling that row's allele count with
///   a genotype that is internally consistent and that no downstream check looks
///   at.
/// * Sample 4 is covered twice at site 1, by two mutations of the *same* derived
///   state, which therefore belong to the same row. A decoder that added up
///   carrier visits would count two copies and write an alt-hom where the
///   individual is a het.
///
/// A mutation back to the ancestral state is the textbook form of the first shape.
/// It is [`reverting_mutation_cohort`]'s subject rather than this one's, because it
/// differs in what the *plan* does with it — it owns no row — while reaching the
/// decoder through the identical ordering rule. Keeping the two apart is what makes
/// this fixture a check on the rule alone, with every mutation still owning a row.
pub fn nested_mutation_diploid_cohort() -> TreeSeqHandle {
    let mut t = tskit::TableCollection::new(100.0).expect("sequence length is valid");

    for _ in 0..NESTED_MUTATION_INDIVIDUALS {
        t.add_individual(tskit::IndividualFlags::default(), None, None)
            .expect("individual row");
    }
    for i in 0..NESTED_MUTATION_INDIVIDUALS {
        for _ in 0..2 {
            t.add_node(
                tskit::NodeFlags::new_sample(),
                0.0,
                -1,
                i32::try_from(i).expect("small index"),
            )
            .expect("sample node");
        }
    }
    // 8..=11 pair each individual's haplotypes, 12 and 13 pair the pairs: a
    // mutation therefore has a node available for every carrier set the tests need,
    // from one haplotype up to half the cohort.
    for _ in 0..4 {
        t.add_node(tskit::NodeFlags::default(), 1.0, -1, -1)
            .expect("internal node");
    }
    for _ in 0..2 {
        t.add_node(tskit::NodeFlags::default(), 2.0, -1, -1)
            .expect("clade node");
    }
    let root = t
        .add_node(tskit::NodeFlags::default(), 3.0, -1, -1)
        .expect("root");

    for (parent, child) in [
        (8, 0),
        (8, 1),
        (9, 2),
        (9, 3),
        (10, 4),
        (10, 5),
        (11, 6),
        (11, 7),
        (12, 8),
        (12, 9),
        (13, 10),
        (13, 11),
        (i32::from(root), 12),
        (i32::from(root), 13),
    ] {
        t.add_edge(0.0, 100.0, parent, child).expect("edge row");
    }

    // Mutation parents are set by hand rather than left at -1: tskit checks that a
    // mutation's time does not exceed its parent mutation's, and a nested mutation
    // with no declared parent would make the pair look independent — which is the
    // very thing the fixture is here to distinguish.
    let overridden = t.add_site(10.0, Some(b"A")).expect("site row");
    let ancestral_mutation = t
        .add_mutation(overridden, 12, -1, 2.5, Some(b"T"))
        .expect("mutation row");
    t.add_mutation(
        overridden,
        9,
        i32::from(ancestral_mutation),
        1.5,
        Some(b"C"),
    )
    .expect("mutation row");

    let recurrent = t.add_site(50.0, Some(b"G")).expect("site row");
    let first = t
        .add_mutation(recurrent, 4, -1, 0.8, Some(b"A"))
        .expect("mutation row");
    t.add_mutation(recurrent, 4, i32::from(first), 0.4, Some(b"A"))
        .expect("mutation row");

    finalize(t, "fixture:nested_mutation_diploid_cohort")
}

/// A two-individual diploid cohort with a haplotype covered *three* times over.
///
/// ```text
/// coordinate space: [0, 100)   one tree, no breakpoints
/// individuals:      0=(n0,n1) 1=(n2,n3)
/// internal:         4 -> (0,1)   5 -> (2,3)      (time 1)
///                   6 = root -> {4, 5}           (time 2)
///
/// sites and mutations, in mutation-table row order:
///   site 0  position 10.0  ancestral G
///     row 0  node 0  time 0.9  derived A
///     row 1  node 2  time 0.6  derived A
///     row 2  node 0  time 0.5  derived A   (parent row 0)
///     row 3  node 0  time 0.2  derived A   (parent row 2)
/// ```
///
/// Every mutation carries the same derived state, so all four belong to one
/// planned row, and the only correct genotype is two hets: node 0 is one
/// haplotype of individual 0 however many times it is mutated, and node 2 is one
/// haplotype of individual 1.
///
/// What this fixture reaches that [`nested_mutation_diploid_cohort`] does not is
/// the *length* of a per-haplotype run. There, the longest run is two visits, which
/// a scan that advanced only once past the start of a run would still resolve
/// correctly by accident. Here node 0 contributes three visits to one slot, so a
/// scan that stops early both picks the wrong winner and leaves the run's tail to
/// be read as a second run of the same slot -- counting one haplotype twice and
/// reporting individual 0 as an alt-hom.
pub fn thrice_mutated_site_cohort() -> TreeSeqHandle {
    let mut t = tskit::TableCollection::new(100.0).expect("sequence length is valid");

    for _ in 0..2 {
        t.add_individual(tskit::IndividualFlags::default(), None, None)
            .expect("individual row");
    }
    for i in 0..2 {
        for _ in 0..2 {
            t.add_node(tskit::NodeFlags::new_sample(), 0.0, -1, i)
                .expect("sample node");
        }
    }
    for _ in 0..2 {
        t.add_node(tskit::NodeFlags::default(), 1.0, -1, -1)
            .expect("internal node");
    }
    let root = t
        .add_node(tskit::NodeFlags::default(), 2.0, -1, -1)
        .expect("root");

    for (parent, child) in [
        (4, 0),
        (4, 1),
        (5, 2),
        (5, 3),
        (i32::from(root), 4),
        (i32::from(root), 5),
    ] {
        t.add_edge(0.0, 100.0, parent, child).expect("edge row");
    }

    // Chained parents for the three mutations on node 0, for the same reason
    // `nested_mutation_diploid_cohort` sets them: tskit rejects a mutation whose
    // time exceeds its parent's, and leaving them at -1 would describe three
    // independent mutations of one branch rather than one lineage of overrides.
    let site = t.add_site(10.0, Some(b"G")).expect("site row");
    let first = t
        .add_mutation(site, 0, -1, 0.9, Some(b"A"))
        .expect("mutation row");
    // The other individual's mutation sits between them in time, so the sort leaves
    // the three-visit run interleaved in the mutation table rather than contiguous.
    t.add_mutation(site, 2, -1, 0.6, Some(b"A"))
        .expect("mutation row");
    let second = t
        .add_mutation(site, 0, i32::from(first), 0.5, Some(b"A"))
        .expect("mutation row");
    t.add_mutation(site, 0, i32::from(second), 0.2, Some(b"A"))
        .expect("mutation row");

    finalize(t, "fixture:thrice_mutated_site_cohort")
}

/// Number of diploid individuals in [`reverting_mutation_cohort`].
pub const REVERTING_MUTATION_INDIVIDUALS: usize = 4;

/// A four-individual diploid cohort whose mutations revert to the ancestral state.
///
/// ```text
/// coordinate space: [0, 100)   one tree, no breakpoints
/// individuals:      0=(n0,n1) 1=(n2,n3) 2=(n4,n5) 3=(n6,n7)
/// internal:         8 -> (0,1)  9 -> (2,3)  10 -> (4,5)  11 -> (6,7)   (time 1)
///                   12 -> (8,9)  13 -> (10,11)                         (time 2)
///                   14 = root -> {12, 13}                              (time 3)
///
/// sites and mutations, in mutation-table row order:
///   site 0  position 10.0  ancestral A
///     row 0  node 12  time 2.5  derived T   (samples 0,1,2,3)
///     row 1  node  9  time 1.5  derived A   (samples 2,3; reverts row 0)
///   site 1  position 30.0  ancestral G
///     row 2  node 10  time 1.5  derived G   (samples 4,5; the site's only mutation)
///   site 2  position 50.0  ancestral C
///     row 3  node  8  time 1.8  derived T   (samples 0,1)
///     row 4  node 11  time 1.2  derived C   (samples 6,7; below no other mutation)
///   site 3  position 70.0  ancestral A
///     row 5  node 13  time 2.6  derived C   (samples 4,5,6,7)
///     row 6  node 12  time 2.5  derived T   (samples 0,1,2,3)
///     row 7  node  9  time 1.5  derived A   (samples 2,3; reverts row 6)
/// ```
///
/// A mutation whose derived state *is* the ancestral state is a **reversion**, and
/// the four shapes here are the four ways one can appear. It has no ALT of its own
/// — a row whose REF equals its ALT is not a variant — so it contributes no row,
/// while still sitting in the mutation table where the decode path's last-write-
/// wins rule picks it up and takes the haplotypes it covers *off* the row of the
/// mutation it reverts:
///
/// * **site 0**, an ALT plus a reversion of it, is the textbook case. One row,
///   `bp 10 A>T`, whose only carrier is individual 0: individual 1's haplotypes lie
///   below both mutations and the later one in table order returns them to `A`.
/// * **site 1**, whose *only* mutation is a reversion, is the case that has to
///   produce **zero** rows. Every haplotype's final state is the ancestral one, so
///   the site is monomorphic and counted as such — indistinguishable to the planner
///   from a site with no mutations at all.
/// * **site 2** carries a reversion on a node below no other mutation, so it
///   reverts nothing and is a no-op. It must still cost the `bp 50 C>T` row
///   nothing: individual 3 was never a carrier and must not become one.
/// * **site 3** is a three-state site with a reversion. `bp 70 A>C` and
///   `bp 70 A>T` are rows; the reversion is not a third ALT, and individual 1 is
///   absent from both.
///
/// The row that makes this a distinct fixture from
/// [`nested_mutation_diploid_cohort`] is site 1's: there is no ALT anywhere for a
/// carrier bitmap to be about, so the site vanishes from the plan while its
/// mutation stays in the table. Nothing else in the crate produces a site that
/// carries mutations and no rows.
pub fn reverting_mutation_cohort() -> TreeSeqHandle {
    let mut t = tskit::TableCollection::new(100.0).expect("sequence length is valid");

    for _ in 0..REVERTING_MUTATION_INDIVIDUALS {
        t.add_individual(tskit::IndividualFlags::default(), None, None)
            .expect("individual row");
    }
    for i in 0..REVERTING_MUTATION_INDIVIDUALS {
        for _ in 0..2 {
            t.add_node(
                tskit::NodeFlags::new_sample(),
                0.0,
                -1,
                i32::try_from(i).expect("small index"),
            )
            .expect("sample node");
        }
    }
    // The same balanced shape as `nested_mutation_diploid_cohort`: 8..=11 pair each
    // individual's haplotypes and 12, 13 pair the pairs, so a reversion has a node
    // available both below the mutation it reverts and beside one it does not.
    for _ in 0..4 {
        t.add_node(tskit::NodeFlags::default(), 1.0, -1, -1)
            .expect("internal node");
    }
    for _ in 0..2 {
        t.add_node(tskit::NodeFlags::default(), 2.0, -1, -1)
            .expect("clade node");
    }
    let root = t
        .add_node(tskit::NodeFlags::default(), 3.0, -1, -1)
        .expect("root");

    for (parent, child) in [
        (8, 0),
        (8, 1),
        (9, 2),
        (9, 3),
        (10, 4),
        (10, 5),
        (11, 6),
        (11, 7),
        (12, 8),
        (12, 9),
        (13, 10),
        (13, 11),
        (i32::from(root), 12),
        (i32::from(root), 13),
    ] {
        t.add_edge(0.0, 100.0, parent, child).expect("edge row");
    }

    // Parents are declared wherever one mutation really does sit below another, for
    // the reason `nested_mutation_diploid_cohort` declares its own: tskit checks a
    // mutation's time against its parent's, and a reversion left at -1 would
    // describe an independent mutation that happens to name the ancestral state
    // rather than the return of a lineage to it.
    let overridden = t.add_site(10.0, Some(b"A")).expect("site row");
    let derived = t
        .add_mutation(overridden, 12, -1, 2.5, Some(b"T"))
        .expect("mutation row");
    t.add_mutation(overridden, 9, i32::from(derived), 1.5, Some(b"A"))
        .expect("mutation row");

    let reversion_only = t.add_site(30.0, Some(b"G")).expect("site row");
    t.add_mutation(reversion_only, 10, -1, 1.5, Some(b"G"))
        .expect("mutation row");

    // No parent here on purpose: node 11 lies below nothing at this site, so the
    // reversion reverts nothing and every haplotype it covers was already ancestral.
    let no_op = t.add_site(50.0, Some(b"C")).expect("site row");
    t.add_mutation(no_op, 8, -1, 1.8, Some(b"T"))
        .expect("mutation row");
    t.add_mutation(no_op, 11, -1, 1.2, Some(b"C"))
        .expect("mutation row");

    // 2.6 rather than another 2.5 so the sort fixes this site's table order by time
    // rather than by a tie-break, as `multiallelic_diploid_cohort` does.
    let three_state = t.add_site(70.0, Some(b"A")).expect("site row");
    t.add_mutation(three_state, 13, -1, 2.6, Some(b"C"))
        .expect("mutation row");
    let reverted = t
        .add_mutation(three_state, 12, -1, 2.5, Some(b"T"))
        .expect("mutation row");
    t.add_mutation(three_state, 9, i32::from(reverted), 1.5, Some(b"A"))
        .expect("mutation row");

    finalize(t, "fixture:reverting_mutation_cohort")
}

/// Number of diploid individuals in [`isolated_individual_cohort`].
pub const ISOLATED_COHORT_INDIVIDUALS: usize = 3;

/// The column of [`isolated_individual_cohort`]'s isolated individual.
pub const ISOLATED_COLUMN: u32 = 2;

/// A three-individual diploid cohort one of whose individuals has no ancestry.
///
/// ```text
/// coordinate space: [0, 100)   one tree
/// individuals:      0=(n0,n1) 1=(n2,n3) 2=(n4,n5)
/// internal:         6 = root -> {0, 1, 2, 3}   (time 1)
///
/// edges:  (0, 100, 6, 0)  (6, 1)  (6, 2)  (6, 3)
///         n4 and n5 have *no* edge at all, in either direction
///
/// sites and mutations, in mutation-table row order:
///   site 0  position 10.0  ancestral A
///     row 0  node 0  time 0.7  derived T
///     row 1  node 1  time 0.6  derived T   (so individual 0 is an alt-hom)
///     row 2  node 2  time 0.5  derived T   (one haplotype: individual 1 is a het)
///   site 1  position 50.0  ancestral C
///     row 3  node 2  time 0.5  derived G   (individual 1 is a het)
/// ```
///
/// Individual 2 is **isolated** in tskit's terms at every position: neither of
/// its sample nodes has a parent or a child, so neither inherited anything.
/// tskit reports `-1` for it and `write_vcf` emits `.|.`; this crate emits a ROAR
/// missing call, which is what [`crate::plan::isolation`] exists for. Nothing
/// below any mutation ever mentions it, so a reader that only unions carriers
/// calls it hom-ref — a genotype no data supports.
///
/// The measured arrays of the single tree, which is what
/// [`crate::trees::cursor::TreeCursor::is_isolated`] reads:
///
/// ```text
/// parent_array     = [6, 6, 6, 6, -1, -1, -1, -1]
/// left_child_array = [-1, -1, -1, -1, -1, -1, 0, -1]
/// ```
///
/// Node 6 has a null parent too, and is *not* isolated: it has a left child. The
/// two conditions are both needed, and this fixture is where that is visible.
///
/// Site 0 is the shape a disjointness check needs: an alt-hom, a het and a
/// missing individual on one row.
pub fn isolated_individual_cohort() -> TreeSeqHandle {
    let mut t = tskit::TableCollection::new(100.0).expect("sequence length is valid");

    for _ in 0..ISOLATED_COHORT_INDIVIDUALS {
        t.add_individual(tskit::IndividualFlags::default(), None, None)
            .expect("individual row");
    }
    for i in 0..ISOLATED_COHORT_INDIVIDUALS {
        for _ in 0..2 {
            t.add_node(
                tskit::NodeFlags::new_sample(),
                0.0,
                -1,
                i32::try_from(i).expect("small index"),
            )
            .expect("sample node");
        }
    }
    let root = t
        .add_node(tskit::NodeFlags::default(), 1.0, -1, -1)
        .expect("root");

    // Only the first two individuals' haplotypes are attached. The third's are
    // left edge-free, which is the whole fixture: an isolated individual is not a
    // malformed tree sequence, it is one with an ancestry gap.
    for child in 0..4 {
        t.add_edge(0.0, 100.0, root, child).expect("edge row");
    }

    let carried = t.add_site(10.0, Some(b"A")).expect("site row");
    for (node, time) in [(0i32, 0.7), (1, 0.6), (2, 0.5)] {
        t.add_mutation(carried, node, -1, time, Some(b"T"))
            .expect("mutation row");
    }
    let het = t.add_site(50.0, Some(b"C")).expect("site row");
    t.add_mutation(het, 2, -1, 0.5, Some(b"G"))
        .expect("mutation row");

    finalize(t, "fixture:isolated_individual_cohort")
}

/// Number of diploid individuals in [`partial_ancestry_cohort`].
pub const PARTIAL_ANCESTRY_INDIVIDUALS: usize = 2;

/// A two-individual diploid cohort where one haplotype's ancestry stops halfway.
///
/// ```text
/// coordinate space: [0, 200)
/// individuals:      0=(n0,n1) 1=(n2,n3)
/// internal:         4 = root   (time 1)
///
/// edges:  (0, 200, 4, 0)  (0, 200, 4, 1)  (0, 200, 4, 2)
///         (0, 100, 4, 3)     <- n3's only parent edge, half the sequence
///
/// trees:  [  0, 100):  4 -> {0, 1, 2, 3}
///         [100, 200):  4 -> {0, 1, 2}, and n3 isolated
///
/// sites (position, ancestral, mutation node, derived):
///   10.0  A -> n0  T   (individual 0 is a het; nothing is missing here)
///  150.0  C -> n2  G   (n2 carries the ALT, n3 is isolated)
/// ```
///
/// Two things no fully isolated individual can show:
///
/// * **Coverage, not presence.** n3 *has* a parent edge, so a candidate scan that
///   asked whether a sample node appears in the edge table at all would find
///   nothing here. It is short of the sequence length, which is the only test
///   that catches a partial gap — see [`crate::plan::isolation`].
/// * **Half-isolated wins.** At bp 150 individual 1 has one isolated haplotype
///   and one carrying the ALT. The individual's call is *missing*, not het:
///   `ETXRoaringGenotype` indexes by individual and has no half-missing state,
///   the same rule `empiroar-vcf` applies to a `./1`. A decoder that merely
///   unioned the isolated columns into `missings` would leave column 1 in `hets`
///   as well and break the format's pairwise disjointness.
pub fn partial_ancestry_cohort() -> TreeSeqHandle {
    let mut t = tskit::TableCollection::new(200.0).expect("sequence length is valid");

    for _ in 0..PARTIAL_ANCESTRY_INDIVIDUALS {
        t.add_individual(tskit::IndividualFlags::default(), None, None)
            .expect("individual row");
    }
    for i in 0..PARTIAL_ANCESTRY_INDIVIDUALS {
        for _ in 0..2 {
            t.add_node(
                tskit::NodeFlags::new_sample(),
                0.0,
                -1,
                i32::try_from(i).expect("small index"),
            )
            .expect("sample node");
        }
    }
    let root = t
        .add_node(tskit::NodeFlags::default(), 1.0, -1, -1)
        .expect("root");

    for (right, child) in [(200.0, 0), (200.0, 1), (200.0, 2), (100.0, 3)] {
        t.add_edge(0.0, right, root, child).expect("edge row");
    }

    for (position, ancestral, node, derived) in [(10.0, b"A", 0i32, b"T"), (150.0, b"C", 2, b"G")] {
        let site = t.add_site(position, Some(ancestral)).expect("site row");
        t.add_mutation(site, node, -1, 0.5, Some(derived))
            .expect("mutation row");
    }

    finalize(t, "fixture:partial_ancestry_cohort")
}

/// Coordinate units between consecutive sites of [`scaled_diploid_cohort`].
///
/// Eight rather than one so `round(position)` is injective over the whole site
/// table however many sites are asked for. A generator whose sites collided would
/// spend the run exercising [`crate::plan::positions`]'s bump rule and report a
/// measurement of that instead of of the decode — and the bump count is folded
/// into the plan fingerprint, so it would also make two runs of the same shape
/// harder to compare. Sites sit at the midpoint of their span for the related
/// reason that bp 0 is clamped up to `MIN_BP`, which would make the first row the
/// one row whose position is not its own.
const SITE_SPACING: f64 = 8.0;

/// The nucleotide vocabulary [`scaled_diploid_cohort`] labels its sites from.
///
/// Single nucleotides because [`crate::plan::AlleleLabelling::RequireNucleotide`]
/// is the default policy: a binary mutation model's `"0"`/`"1"` states would be
/// refused, and a generator that had to be run under the relabelling arm would be
/// measuring a policy no production run uses.
const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];

/// The shape of a [`scaled_diploid_cohort`].
///
/// A struct rather than four positional arguments because three of them are
/// `usize` and a transposition compiles: `(individuals, sites, trees)` and
/// `(individuals, trees, sites)` are both plausible readings, and the run that
/// results from the wrong one succeeds and reports a throughput for a cohort
/// nobody asked about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScaledCohort {
    /// Diploid individuals, so `PLOIDY x individuals` sample nodes and that many
    /// genotype columns.
    pub individuals: usize,
    /// Trees, which is one more than the number of recombination breakpoints.
    pub trees: usize,
    /// Sites. Each is biallelic, so this is also the planned row count.
    pub sites: usize,
    /// Seed for the per-tree leaf permutations and for the mutation-node draw.
    pub seed: u64,
}

/// A balanced binary cohort of any size, re-paired at every breakpoint.
///
/// ```text
/// coordinate space: [0, 8 x sites)
/// individuals:      i = (n_2i, n_2i+1)                  for i in 0..individuals
/// sample nodes:     0 .. 2 x individuals                (time 0)
/// level k > 0:      ceil(2 x individuals / 2^k) nodes   (time k), ids contiguous
///                   level k's node j parents level k-1's nodes 2j and 2j+1;
///                   the last node of an odd level is unary
/// root:             the single node of the topmost level
///
/// trees:            [L t / T, L (t+1) / T)              for t in 0..trees
/// level-1 edges:    written per tree, over that tree's leaf permutation
///                   (tree 0 is the identity, so its level-1 nodes pair each
///                    individual's own two haplotypes)
/// level-k edges:    k > 1, constant over the whole of [0, L)
///
/// sites:            position 8s + 4, ancestral BASES[s mod 4], one mutation
/// ```
///
/// # Why the leaves are re-paired per tree
///
/// The same reason [`three_tree_diploid_cohort`] re-pairs its left clade, at a
/// size where it matters: a node id means a different carrier set in every tree,
/// so a decode that reused a cached answer across a breakpoint, or that read a
/// site from the neighbouring tree, produces visibly wrong genotypes instead of
/// plausible ones. That also makes the per-tree work real — a benchmark over a
/// single-tree sequence measures one carrier walk repeated, which is the one shape
/// [`crate::source`]'s pooled cursor makes artificially cheap.
///
/// Only the level-1 edges are per tree. Everything above is constant, which costs
/// `trees x 2 x individuals` edges rather than `trees x 4 x individuals` and
/// changes nothing about the property: a level-`k` node's leaf set is the union of
/// the level-1 sets below it, so re-pairing the leaves re-pairs every clade above
/// them too.
///
/// # Why the mutation nodes are drawn from a geometric level distribution
///
/// [`crate::decode::budget`] is explicit that the mean site of a 500k-diploid
/// neutral cohort has tens of thousands of carriers while the median sits near
/// `sqrt(n)`. A generator that put every mutation on a leaf would therefore
/// benchmark the cheapest row the format has — a two-byte array container — and
/// prove nothing about the row the ceiling was sized for.
///
/// So a mutation's node is drawn by *level*: level `k` covers `2^k` haplotypes, and
/// the level is drawn with probability proportional to `2^-k`. Carrier count is
/// therefore distributed as `1 / i` over the counts the topology can represent
/// (`1, 2, 4, ... 2^kmax`), which is the standard neutral site-frequency spectrum
/// restricted to powers of two — roughly half the sites singletons, a quarter
/// doubletons, and a thin tail reaching a quarter of the cohort. Within a level the
/// node is uniform, so the carriers are spread across the cohort rather than
/// clustered in one clade.
///
/// The root level is excluded. A mutation on the root makes every individual a
/// derived homozygote, which is a *fixed* site rather than a segregating one; minor
/// encoding would complement every one of them, so the rows would measure the
/// complement path instead of the carrier walk.
///
/// # Memory
///
/// The node table is `O(individuals)`, the edge table `O(trees x individuals)` and
/// the site and mutation tables `O(sites)`. Nothing here is
/// `O(individuals x sites)`: no genotype is materialised, which is the same
/// property the read path has.
///
/// Pair it with [`dump`] to get a real `.trees` file, which is what a benchmark
/// wants — the load path and `TreeSeqHandle::load` are part of what it measures.
pub fn scaled_diploid_cohort(shape: ScaledCohort) -> Result<TreeSeqHandle> {
    let ScaledCohort {
        individuals,
        trees,
        sites,
        seed,
    } = shape;
    if individuals == 0 || trees == 0 || sites == 0 {
        return Err(TreesError::Config {
            detail: format!(
                "a scaled cohort needs at least one individual, one tree and one site; got \
                 {individuals}, {trees} and {sites}"
            ),
        });
    }
    if trees > sites {
        return Err(TreesError::Config {
            detail: format!(
                "{trees} trees over {sites} sites would put more than one breakpoint inside one \
                 site's spacing, so most trees would hold no site and the run would measure the \
                 tree iterator rather than the decode; cap the tree count at the site count"
            ),
        });
    }
    let haplotypes = individuals
        .checked_mul(PLOIDY)
        .ok_or_else(|| TreesError::Config {
            detail: format!("{shape:?} does not fit in this machine's address space"),
        })?;
    let levels = level_layout(haplotypes);
    // The node id type is tskit's `tsk_id_t`, an i32, and every table below is
    // built before anything would notice a wrapped one. Checked here so an
    // over-large request is a configuration error naming the ceiling rather than an
    // unrelated tskit failure a million rows later.
    let (top_first, top_count) = *levels.last().expect("the sample level is always present");
    let total_nodes = top_first as usize + top_count;
    if total_nodes > i32::MAX as usize {
        return Err(TreesError::Config {
            detail: format!(
                "{individuals} diploids need {total_nodes} nodes, past the {} that tskit's node \
                 ids can address",
                i32::MAX
            ),
        });
    }

    let sequence_length = SITE_SPACING * sites as f64;
    let mut t = tskit::TableCollection::new(sequence_length).expect("a positive sequence length");
    for _ in 0..individuals {
        t.add_individual(tskit::IndividualFlags::default(), None, None)
            .expect("individual row");
    }
    // Two per individual, in individual order, which is what makes haplotype 2i /
    // 2i+1 correspond to individual i — the same convention every other fixture
    // here follows and the one `SampleColumns` reads.
    for individual in 0..individuals {
        for _ in 0..PLOIDY {
            t.add_node(
                tskit::NodeFlags::new_sample(),
                0.0,
                -1,
                i32::try_from(individual).expect("bounded by the node-id check above"),
            )
            .expect("sample node");
        }
    }
    for (level, (first, count)) in levels.iter().enumerate().skip(1) {
        for offset in 0..*count {
            let node = t
                .add_node(tskit::NodeFlags::default(), level as f64, -1, -1)
                .expect("internal node");
            debug_assert_eq!(
                i32::from(node),
                *first + offset as i32,
                "the layout's id arithmetic must match the order nodes are added in"
            );
        }
    }

    // Levels above the first are constant across the whole coordinate space, so
    // they are written once. A node beyond its parent level's count is the unary
    // tail of an odd level and simply has no sibling.
    for level in 2..levels.len() {
        let (first, count) = levels[level];
        let (child_first, child_count) = levels[level - 1];
        for offset in 0..count {
            for child in [2 * offset, 2 * offset + 1] {
                if child < child_count {
                    t.add_edge(
                        0.0,
                        sequence_length,
                        first + offset as i32,
                        child_first + child as i32,
                    )
                    .expect("edge row");
                }
            }
        }
    }

    // One permutation buffer for the whole run, refilled per tree: the cost is
    // `O(haplotypes)` per tree either way, and a fresh allocation per tree would be
    // the one place in this function that scaled with the tree count.
    let (level_one_first, level_one_count) = levels[1];
    let mut leaves: Vec<i32> = Vec::with_capacity(haplotypes);
    for tree in 0..trees {
        let left = sequence_length * tree as f64 / trees as f64;
        let right = sequence_length * (tree + 1) as f64 / trees as f64;
        fill_leaf_permutation(&mut leaves, haplotypes, seed, tree);
        for offset in 0..level_one_count {
            for child in [2 * offset, 2 * offset + 1] {
                if child < haplotypes {
                    t.add_edge(left, right, level_one_first + offset as i32, leaves[child])
                        .expect("edge row");
                }
            }
        }
    }

    // The root level carries no mutation; see the doc comment.
    let top_level = levels.len() - 2;
    let mut draw = Stream::new(splitmix64(seed ^ SITE_STREAM_SALT));
    for site in 0..sites {
        let level = draw.geometric_level(top_level);
        let (first, count) = levels[level];
        let node = first + draw.below(count) as i32;
        let ancestral = site % BASES.len();
        // `1 + below(3)` rather than `below(4)`: a derived state equal to the
        // ancestral one is a site with no ALT, which the planner drops as
        // monomorphic, and a run whose row count silently fell short of its site
        // count would report throughput per row that was never decoded.
        let derived = (ancestral + 1 + draw.below(BASES.len() - 1)) % BASES.len();
        let row = t
            .add_site(
                SITE_SPACING * site as f64 + SITE_SPACING / 2.0,
                Some(&[BASES[ancestral]]),
            )
            .expect("site row");
        // Half a level above the node it sits on, which is strictly below the
        // parent level's own time: tskit rejects a mutation older than its node's
        // parent, and every level here is exactly one time unit above the last.
        t.add_mutation(row, node, -1, level as f64 + 0.5, Some(&[BASES[derived]]))
            .expect("mutation row");
    }

    Ok(finalize(t, "fixture:scaled_diploid_cohort"))
}

/// Salt that keeps the site draw's stream disjoint from the permutation streams.
///
/// Without it, changing `--sites` would consume a different prefix of one shared
/// stream and silently change the topology, which would make two runs of different
/// site counts incomparable in the one dimension a scaling table varies.
const SITE_STREAM_SALT: u64 = 0x5C41_4C45_4453_4954;

/// The contiguous node-id range of every level of a balanced binary tree.
///
/// `levels[0]` is the sample nodes, `levels[k]` is `(first id, count)` for the
/// internal level at time `k`, and the last entry is always the single root. Pure
/// arithmetic rather than a record of what was added, so the mutation draw can ask
/// for a level's id range without keeping a node-id list per level — which at
/// cohort scale would be the only `O(individuals log individuals)` allocation in
/// the generator.
fn level_layout(haplotypes: usize) -> Vec<(i32, usize)> {
    let mut levels = vec![(0i32, haplotypes)];
    let mut next_id = haplotypes;
    let mut count = haplotypes;
    while count > 1 {
        count = count.div_ceil(2);
        // Saturating rather than checked: `scaled_diploid_cohort` compares the
        // total against `i32::MAX` once the layout is built, which is where an
        // over-large cohort is refused by name.
        levels.push((i32::try_from(next_id).unwrap_or(i32::MAX), count));
        next_id += count;
    }
    levels
}

/// Refill `leaves` with this tree's pairing of the sample nodes.
///
/// Tree 0 is the identity, so its level-1 nodes pair each individual's own two
/// haplotypes — the shape [`three_tree_diploid_cohort`]'s tree 0 has, and the one
/// that makes a level-1 mutation there a single alt-homozygote rather than two
/// heterozygotes.
///
/// Keyed on the tree index rather than drawn from a running stream, so the topology
/// is a function of `(seed, individuals, trees)` alone: adding sites must not move
/// a breakpoint's pairing, or two rows of a scaling table would not be the same
/// cohort.
fn fill_leaf_permutation(leaves: &mut Vec<i32>, haplotypes: usize, seed: u64, tree: usize) {
    leaves.clear();
    leaves.extend((0..haplotypes).map(|node| node as i32));
    if tree == 0 {
        return;
    }
    let mut stream = Stream::new(splitmix64(seed ^ tree as u64));
    for i in (1..haplotypes).rev() {
        leaves.swap(i, stream.below(i + 1));
    }
}

/// A deterministic stream over the crate's one mixer.
///
/// [`crate::plan::policy`] owns every hash primitive this crate uses, for the
/// reason stated there — a mixer that exists in two places is a mixer that can
/// drift — so this is a state wrapper and not a second generator. Iterating
/// `splitmix64` over its own output is not the published splitmix64 *sequence*,
/// which advances an additive state; it is a fixed function of the previous draw,
/// which is all a fixture needs and is one fewer constant to keep in step.
struct Stream(u64);

impl Stream {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = splitmix64(self.0);
        self.0
    }

    /// A value in `0..bound`, by the widening-multiply reduction.
    ///
    /// Not `% bound`: the modulo's bias is concentrated on the smallest residues,
    /// which for a leaf permutation means the low-numbered haplotypes — that is,
    /// the first individuals — are slightly over-represented as swap partners. The
    /// multiply's bias is `bound / 2^64` and needs no rejection loop.
    fn below(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        ((u128::from(self.next_u64()) * bound as u128) >> 64) as usize
    }

    /// A level in `0..=top`, drawn with probability proportional to `2^-level`.
    ///
    /// See [`scaled_diploid_cohort`] for why that is the distribution: it makes the
    /// carrier count `1 / i` over the counts the topology represents, which is the
    /// neutral site-frequency spectrum the cost model in
    /// [`crate::decode::budget`] is written against.
    fn geometric_level(&mut self, top: usize) -> usize {
        // `sum(2^-k, k = 0..=top)`, which the draw is scaled by so the tail level
        // takes the leftover mass rather than being unreachable.
        let total = 2.0 - 2f64.powi(-(top as i32));
        let mut remaining = self.unit() * total;
        let mut weight = 1.0;
        for level in 0..top {
            if remaining < weight {
                return level;
            }
            remaining -= weight;
            weight *= 0.5;
        }
        top
    }

    /// A value in `[0, 1)`, from the 53 bits an `f64` mantissa can hold exactly.
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Sort, index and wrap a hand-built table collection.
fn finalize(mut t: tskit::TableCollection, label: &str) -> TreeSeqHandle {
    t.full_sort(tskit::TableSortOptions::default())
        .expect("hand-built tables sort");
    t.build_index().expect("hand-built tables index");
    let ts = t
        .tree_sequence(tskit::TreeSequenceFlags::default())
        .expect("hand-built tables form a valid tree sequence");
    TreeSeqHandle::from_tree_sequence(ts, label)
}

/// Write a fixture to a `.trees` file, for tests that must exercise the load path
/// or the CLI.
pub fn dump(handle: &TreeSeqHandle, path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    let as_str = path.to_str().ok_or_else(|| TreesError::Config {
        detail: format!("dump path is not valid UTF-8: {}", path.display()),
    })?;
    handle
        .inner()
        .dump(as_str, tskit::TableOutputOptions::default())
        .map_err(|e| TreesError::Tskit {
            context: format!("writing a fixture to {}", path.display()),
            source: Box::new(e),
        })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fixture_has_the_shape_its_docs_claim() {
        let h = three_tree_diploid_cohort();
        assert_eq!(h.num_trees(), 3);
        assert_eq!(h.num_sites(), 6);
        assert_eq!(h.num_mutations(), 6);
        assert_eq!(h.num_individuals(), COHORT_INDIVIDUALS);
        assert_eq!(h.num_sample_nodes(), COHORT_INDIVIDUALS * 2);
        assert_eq!(h.sequence_length(), 300.0);
    }

    /// The doc comment claims a mutation-table row order, and every expectation in
    /// the planner tests is written against it, so the claim is asserted here
    /// rather than left to tskit's sort to honour silently.
    #[test]
    fn the_multiallelic_fixture_orders_its_mutations_as_its_docs_claim() {
        let h = multiallelic_diploid_cohort();
        assert_eq!(h.num_trees(), 1);
        assert_eq!(h.num_sites(), 2);
        assert_eq!(h.num_mutations(), 4);
        assert_eq!(h.num_individuals(), MULTIALLELIC_INDIVIDUALS);

        let states: Vec<(i32, Vec<u8>)> = (0..h.num_mutations())
            .map(|row| {
                let m = h.mutation(row).expect("mutation row");
                (m.node, m.derived_state.to_vec())
            })
            .collect();
        assert_eq!(
            states,
            vec![
                (6, b"G".to_vec()),
                (7, b"T".to_vec()),
                (5, b"C".to_vec()),
                (0, b"T".to_vec()),
            ]
        );
        assert_eq!(h.site(0).expect("site 0").position, 20.4);
        assert_eq!(h.site(1).expect("site 1").position, 60.0);
    }

    #[test]
    fn the_colliding_fixture_has_two_sites_that_round_together() {
        let h = colliding_position_cohort();
        assert_eq!(h.num_sites(), 2);
        let positions: Vec<f64> = (0..h.num_sites())
            .map(|row| h.site(row).expect("site row").position)
            .collect();
        assert_eq!(positions, vec![4.2, 4.4]);
        assert_eq!(
            positions
                .iter()
                .map(|p| p.round() as u32)
                .collect::<Vec<_>>(),
            vec![4, 4],
            "the whole point of the fixture is that rounding is not injective here"
        );
    }

    /// The doc comment's mutation-table order is what the decode expectations are
    /// written against, and the nesting is what the fixture exists for, so both the
    /// order and the parent links are asserted here.
    #[test]
    fn the_nested_mutation_fixture_orders_and_parents_its_mutations_as_its_docs_claim() {
        let h = nested_mutation_diploid_cohort();
        assert_eq!(h.num_trees(), 1);
        assert_eq!(h.num_sites(), 2);
        assert_eq!(h.num_mutations(), 4);
        assert_eq!(h.num_individuals(), NESTED_MUTATION_INDIVIDUALS);

        let rows: Vec<(i32, i32, i32, Vec<u8>)> = (0..h.num_mutations())
            .map(|row| {
                let m = h.mutation(row).expect("mutation row");
                (m.site, m.node, m.parent, m.derived_state.to_vec())
            })
            .collect();
        assert_eq!(
            rows,
            vec![
                (0, 12, -1, b"T".to_vec()),
                (0, 9, 0, b"C".to_vec()),
                (1, 4, -1, b"A".to_vec()),
                (1, 4, 2, b"A".to_vec()),
            ],
            "a nested mutation must follow the one it overrides"
        );
    }

    /// The reverting fixture's whole content is *which* mutations name the
    /// ancestral state and where they sit, so the table is asserted row by row
    /// rather than left to the doc comment. In particular site 1 must keep its one
    /// mutation: a fixture whose reversion-only site lost it would be an ordinary
    /// monomorphic site, and the zero-row case would pass vacuously.
    #[test]
    fn the_reverting_fixture_orders_and_parents_its_mutations_as_its_docs_claim() {
        let h = reverting_mutation_cohort();
        assert_eq!(h.num_trees(), 1);
        assert_eq!(h.num_sites(), 4);
        assert_eq!(h.num_mutations(), 8);
        assert_eq!(h.num_individuals(), REVERTING_MUTATION_INDIVIDUALS);

        let rows: Vec<(i32, i32, i32, Vec<u8>)> = (0..h.num_mutations())
            .map(|row| {
                let m = h.mutation(row).expect("mutation row");
                (m.site, m.node, m.parent, m.derived_state.to_vec())
            })
            .collect();
        assert_eq!(
            rows,
            vec![
                (0, 12, -1, b"T".to_vec()),
                (0, 9, 0, b"A".to_vec()),
                (1, 10, -1, b"G".to_vec()),
                (2, 8, -1, b"T".to_vec()),
                (2, 11, -1, b"C".to_vec()),
                (3, 13, -1, b"C".to_vec()),
                (3, 12, -1, b"T".to_vec()),
                (3, 9, 6, b"A".to_vec()),
            ]
        );

        let reverting: Vec<usize> = (0..h.num_mutations())
            .filter(|row| {
                let m = h.mutation(*row).expect("mutation row");
                let site = h.site(m.site as usize).expect("site row");
                m.derived_state == site.ancestral_state
            })
            .collect();
        assert_eq!(
            reverting,
            vec![1, 2, 4, 7],
            "one reversion per shape the fixture is built to cover"
        );
    }

    /// The fixture is only a fixture if the two haplotypes really are edge-free:
    /// one stray edge and every isolation test below it passes vacuously.
    #[test]
    fn the_isolated_fixture_leaves_one_individuals_haplotypes_edge_free() {
        let h = isolated_individual_cohort();
        assert_eq!(h.num_trees(), 1);
        assert_eq!(h.num_individuals(), ISOLATED_COHORT_INDIVIDUALS);
        assert_eq!(h.num_sample_nodes(), ISOLATED_COHORT_INDIVIDUALS * 2);

        let touched: Vec<i32> = (0..h.num_edges())
            .map(|row| h.edge(row).expect("edge row").child)
            .collect();
        assert_eq!(touched, vec![0, 1, 2, 3], "only the first two individuals");
        assert!(
            (0..h.num_edges()).all(|row| h.edge(row).expect("edge row").parent == 6),
            "every edge hangs off the root, so nodes 4 and 5 appear nowhere"
        );
    }

    /// The coverage claim the candidate scan rests on, asserted off the table
    /// rather than left to the doc comment: n3's one edge is half the sequence.
    #[test]
    fn the_partial_ancestry_fixture_covers_one_haplotype_halfway() {
        let h = partial_ancestry_cohort();
        assert_eq!(h.sequence_length(), 200.0);
        assert_eq!(h.num_trees(), 2, "the short edge is a breakpoint");
        let spans: Vec<(i32, f64, f64)> = (0..h.num_edges())
            .map(|row| {
                let e = h.edge(row).expect("edge row");
                (e.child, e.left, e.right)
            })
            .collect();
        assert_eq!(
            spans,
            vec![
                (0, 0.0, 200.0),
                (1, 0.0, 200.0),
                (2, 0.0, 200.0),
                (3, 0.0, 100.0),
            ]
        );
    }

    /// A shape small enough to assert against exactly, and large enough that the
    /// level layout has a unary tail: 5 diploids is 10 haplotypes, whose levels are
    /// 10, 5, 3, 2, 1.
    fn small_scale() -> ScaledCohort {
        ScaledCohort {
            individuals: 5,
            trees: 3,
            sites: 12,
            seed: 0x51_2E_5A_11,
        }
    }

    /// Every number in the doc comment's `text` block, read back off the tables.
    ///
    /// The tree count above all: the generator's claim is that it re-pairs the
    /// leaves at every breakpoint, and the only evidence for that in the built
    /// sequence is tskit agreeing that the edge table changes `trees - 1` times.
    /// A generator that wrote one tree's edges over the whole space would satisfy
    /// every other assertion here.
    #[test]
    fn the_scaled_generator_has_the_shape_its_docs_claim() {
        let shape = small_scale();
        let h = scaled_diploid_cohort(shape).expect("a runnable shape");
        assert_eq!(h.num_individuals(), shape.individuals);
        assert_eq!(h.num_sample_nodes(), shape.individuals * PLOIDY);
        assert_eq!(h.num_sites(), shape.sites);
        assert_eq!(h.num_mutations(), shape.sites, "one mutation per site");
        assert_eq!(h.num_trees(), shape.trees, "one tree per breakpoint span");
        assert_eq!(h.sequence_length(), SITE_SPACING * shape.sites as f64);
        assert_eq!(
            h.num_nodes(),
            10 + 5 + 3 + 2 + 1,
            "the sample level plus one node per balanced-pairing level"
        );

        let positions: Vec<f64> = (0..h.num_sites())
            .map(|row| h.site(row).expect("site row").position)
            .collect();
        assert_eq!(&positions[..3], &[4.0, 12.0, 20.0]);
        let bp: Vec<u32> = positions.iter().map(|p| p.round() as u32).collect();
        let mut distinct = bp.clone();
        distinct.dedup();
        assert_eq!(
            distinct, bp,
            "sites must round to distinct base pairs, or the run measures the bump rule"
        );
    }

    /// The plan is what a run's row count and its fingerprint come from, so the
    /// generator's output has to plan cleanly under the *default* policy — no
    /// relabelling, no bumped position, no monomorphic site. Each of those would
    /// make a measured rows/second figure a rate over rows that were never decoded.
    #[test]
    fn a_scaled_cohort_plans_one_clean_row_per_site_under_the_default_policy() {
        let shape = small_scale();
        let h = scaled_diploid_cohort(shape).expect("a runnable shape");
        let spec = crate::plan::chroms::ChromSpec::single("chr1", h.sequence_length())
            .expect("canonical label");
        let plan = crate::plan::chrom_plan::ChromPlan::build(
            &h,
            &spec,
            "chr1",
            &crate::plan::PlanPolicy::default(),
        )
        .expect("the generated states are nucleotides, so nothing is refused");
        assert_eq!(plan.row_count(), shape.sites);
        assert_eq!(plan.site_count(), shape.sites);
        assert!(
            plan.irregularities().is_clean(),
            "got {:?}",
            plan.irregularities()
        );
    }

    /// Determinism is the whole contract of the seed: a scaling table whose rows
    /// were different cohorts would not be a scaling table. Compared over the edge
    /// and mutation tables rather than over a summary, because the counts are
    /// identical by construction for any seed and it is the topology that has to
    /// match.
    #[test]
    fn the_same_seed_builds_the_identical_tree_sequence_and_a_different_one_does_not() {
        let shape = small_scale();
        let topology = |shape: ScaledCohort| {
            let h = scaled_diploid_cohort(shape).expect("a runnable shape");
            let edges: Vec<(i32, i32, f64, f64)> = (0..h.num_edges())
                .map(|row| {
                    let e = h.edge(row).expect("edge row");
                    (e.parent, e.child, e.left, e.right)
                })
                .collect();
            let mutations: Vec<(i32, Vec<u8>)> = (0..h.num_mutations())
                .map(|row| {
                    let m = h.mutation(row).expect("mutation row");
                    (m.node, m.derived_state.to_vec())
                })
                .collect();
            (edges, mutations)
        };
        assert_eq!(topology(shape), topology(shape));
        assert_ne!(
            topology(shape),
            topology(ScaledCohort {
                seed: shape.seed ^ 1,
                ..shape
            })
        );
    }

    /// Changing the site count must not move a breakpoint's pairing, or two rows of
    /// a scaling table that varies `--sites` are measuring two different topologies
    /// and their rows/second figures cannot be compared.
    ///
    /// Asserted over the level-1 edges' parent/child pairs alone: the intervals
    /// necessarily differ, because the coordinate space is sized from the site
    /// count.
    #[test]
    fn the_site_count_does_not_disturb_the_leaf_permutations() {
        let shape = small_scale();
        let pairings = |sites: usize| {
            let h = scaled_diploid_cohort(ScaledCohort { sites, ..shape }).expect("runnable");
            let mut pairs: Vec<(i32, i32)> = (0..h.num_edges())
                .map(|row| {
                    let e = h.edge(row).expect("edge row");
                    (e.parent, e.child)
                })
                .filter(|(_, child)| *child < (shape.individuals * PLOIDY) as i32)
                .collect();
            pairs.sort_unstable();
            pairs
        };
        assert_eq!(pairings(shape.sites), pairings(shape.sites * 3));
    }

    /// The claim the cost model depends on: carrier counts span leaves through
    /// near-root clades, with the low counts dominating.
    ///
    /// Measured through the real source rather than derived from the mutation
    /// nodes' levels, because what the budget is written against is the cardinality
    /// of the bitmaps a batch holds, and that is only observable after a decode.
    /// The cohort is wide enough (64 diploids, 6 levels below the root) that the
    /// spectrum has somewhere to spread and large enough a sample (4 096 sites)
    /// that the shares are stable without a seeded expectation per site.
    #[test]
    fn the_scaled_generator_spreads_carrier_counts_over_a_neutral_like_spectrum() {
        use crate::decode::budget::{BatchBudget, RowCostModel, TreeSeqFootprint};
        use crate::plan::isolation::IsolationCandidates;
        use crate::source::TreesGenotypeSource;
        use empiroar_genotype_io::parquet_utils::genotype_source::GenotypeBatchSource;
        use std::sync::Arc;

        let individuals = 64;
        let sites = 4_096;
        let h = scaled_diploid_cohort(ScaledCohort {
            individuals,
            trees: 4,
            sites,
            seed: 0x5F_EC_77_02,
        })
        .expect("a runnable shape");
        let spec = crate::plan::chroms::ChromSpec::single("chr1", h.sequence_length())
            .expect("canonical label");
        let plan = Arc::new(
            crate::plan::chrom_plan::ChromPlan::build(
                &h,
                &spec,
                "chr1",
                &crate::plan::PlanPolicy::default(),
            )
            .expect("plans"),
        );
        let isolation = Arc::new(
            IsolationCandidates::scan(&h, plan.sample_columns()).expect("the edge table reads"),
        );
        let source = TreesGenotypeSource::new(
            &h,
            vec![Arc::clone(&plan)],
            isolation,
            BatchBudget::new(
                RowCostModel::new(individuals, 1),
                TreeSeqFootprint::of(&h),
                1 << 40,
                1,
            )
            .expect("a terabyte fits"),
        )
        .expect("one plan over one cohort");
        let batch = source
            .next_batch("chr1", 0, plan.row_count())
            .expect("the whole chromosome");
        assert_eq!(batch.len(), sites);

        let mut carriers: Vec<u64> = batch
            .rows
            .iter()
            .map(|row| {
                let g = row.genotype();
                g.hets.cardinality() + g.encoded_homs.cardinality()
            })
            .collect();
        carriers.sort_unstable();
        let singletons = carriers.iter().filter(|c| **c == 1).count();
        let max = *carriers.last().expect("rows were decoded");
        let median = carriers[carriers.len() / 2];

        assert!(
            max >= individuals as u64 / 8,
            "the tail must reach a near-root clade, got a maximum of {max} carriers out of \
             {individuals}"
        );
        assert!(
            median * 8 < max,
            "a spectrum whose median ({median}) is within an octave of its maximum ({max}) is \
             not the 1/i shape the cost model is written against"
        );
        // The level draw gives level 0 a share of `1 / (2 - 2^-kmax)`, just over a
        // half, and every level-0 mutation is on a single haplotype and therefore a
        // single carrier. A generous band, because a level-1 mutation whose two
        // leaves happen to be one individual's own haplotypes also lands here.
        let share = singletons as f64 / sites as f64;
        assert!(
            (0.35..0.75).contains(&share),
            "single-carrier rows are {share} of the sites, which is not the ~1/2 a 1/i \
             spectrum puts on the leaves"
        );
    }

    /// The parameters a caller can get wrong, refused by name rather than producing
    /// a cohort that measures something else.
    #[test]
    fn an_unrunnable_scaled_shape_is_refused_with_its_own_numbers() {
        let shape = small_scale();
        for (label, bad) in [
            (
                "no individual",
                ScaledCohort {
                    individuals: 0,
                    ..shape
                },
            ),
            ("no tree", ScaledCohort { trees: 0, ..shape }),
            ("no site", ScaledCohort { sites: 0, ..shape }),
            (
                "more trees than sites",
                ScaledCohort {
                    trees: shape.sites + 1,
                    ..shape
                },
            ),
        ] {
            assert!(
                matches!(scaled_diploid_cohort(bad), Err(TreesError::Config { .. })),
                "{label} must be refused"
            );
        }
    }

    /// The level layout is the generator's id arithmetic, and it has to be right
    /// for the unary tail of an odd level as well as for a power of two.
    #[test]
    fn the_level_layout_pairs_down_to_one_root_including_odd_levels() {
        assert_eq!(level_layout(2), vec![(0, 2), (2, 1)]);
        assert_eq!(level_layout(8), vec![(0, 8), (8, 4), (12, 2), (14, 1)]);
        assert_eq!(
            level_layout(10),
            vec![(0, 10), (10, 5), (15, 3), (18, 2), (20, 1)],
            "5 pairs down to 3 with a unary tail, then 2, then the root"
        );
    }

    #[test]
    fn a_dumped_fixture_reloads_identically() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fixture.trees");
        let original = three_tree_diploid_cohort();
        dump(&original, &path).expect("dump");
        let reloaded = TreeSeqHandle::load(&path).expect("reload");
        assert_eq!(reloaded.num_trees(), original.num_trees());
        assert_eq!(reloaded.num_sites(), original.num_sites());
        assert_eq!(reloaded.num_sample_nodes(), original.num_sample_nodes());
        for row in 0..original.num_sites() {
            assert_eq!(reloaded.site(row), original.site(row), "site row {row}");
        }
    }
}
