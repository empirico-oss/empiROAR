//! An independent oracle for the decode path.
//!
//! Every other test in this crate checks the pipeline against expectations written
//! by hand from a fixture's documented topology. That catches a regression, but it
//! cannot catch a *shared* misunderstanding: if the topology was read wrong when
//! the fixture was authored, the implementation and the expectation are wrong
//! together and agree with each other. Nothing in the suite would notice.
//!
//! This file removes that risk by computing the genotypes a second time from the
//! tree sequence itself, using a different algorithm over a different tskit data
//! structure:
//!
//! * the implementation walks **down** from a mutation's node across the tree's
//!   sample list (`Tree::samples`, which needs `TreeFlags::SAMPLE_LISTS`), while
//! * this oracle walks **up** from every sample node across the parent array
//!   (`Tree::parents`), and takes the most recent mutation on the path.
//!
//! The oracle deliberately builds its trees with `TreeFlags::default()`, so it does
//! not even have a sample list to consult. The only thing the two share is the
//! `.trees` file, which this file re-loads from disk rather than borrowing the
//! fixture's in-memory handle. They therefore agree only if both are right.
//!
//! `ts.genotype_matrix()` is the conventional oracle and is deliberately not used:
//! it is O(sites x samples), which is the one thing the issue forbids, so a test
//! written against it could never be re-pointed at a cohort-scale input. The
//! bottom-up walk has the same per-site cost as the matrix but holds one site at a
//! time.
//!
//! # Isolated samples are modelled here, not skipped
//!
//! A sample with no ancestry over a tree's interval inherited nothing, so tskit
//! calls it *isolated* and reports its genotype as unknown. A bottom-up walk would
//! otherwise resolve such a haplotype to the site's ancestral state — it meets no
//! mutation on its way to a root it does not have — and so would agree with the
//! fabricated hom-ref the reader would write. Teaching the oracle the rule keeps
//! it an *independent* check of the behaviour rather than an abstention from it;
//! skipping such fixtures would have left the new path with no second opinion at
//! all, which is the whole point of this file.
//!
//! The independence survives, because the two derive the rule's halves from
//! different arrays. The reader asks `left_child` whether the node has children;
//! this oracle asks which nodes appear as somebody's *parent*, read off the parent
//! array it is already walking. A shared misunderstanding of what a parent is
//! would show up in the genotypes long before it showed up here.

use std::collections::BTreeMap;

use empiroar_genotype_io::parquet_utils::genotype_source::GenotypeBatchSource;
use empiroar_genotype_io::parquet_utils::{OrientedVariantRow, RoarGenotypeSource};
use empiroar_simulation::fixtures;
use empiroar_simulation::pipeline::trees_to_roar::{trees_to_roar, TreesToRoarConfig};
use empiroar_trees::trees::handle::TreeSeqHandle;
use tskit::StreamingIterator;

const PLOIDY: usize = 2;

/// What every sample haplotype carries at one site, and what the site calls
/// ancestral. `haplotype_alleles` is indexed by position in `ts.sample_nodes()`,
/// which is the order that defines haplotype columns.
struct SiteOracle {
    position: f64,
    ancestral: Vec<u8>,
    haplotype_alleles: Vec<Vec<u8>>,
    /// Whether each haplotype is isolated in the tree covering this site, in the
    /// same order. Where this is true `haplotype_alleles` holds the ancestral
    /// state and means nothing: the haplotype met no mutation because it has no
    /// path to walk, not because it inherited the ancestral allele.
    isolated_haplotypes: Vec<bool>,
}

/// One mutation, reduced to what the oracle needs.
struct OracleMutation {
    node: i32,
    derived: Vec<u8>,
}

/// Compute, for every site, the allele each sample haplotype carries — bottom-up.
///
/// For one site the rule tskit defines is: walk from the sample toward the root and
/// take the first mutation you meet; that mutation's derived state is the allele. If
/// none is met, the allele is the site's ancestral state. "First" is by depth, and
/// two mutations on the *same* node are ordered parent-before-child in the mutation
/// table, so the later table row is the more recent one and wins.
///
/// This is the whole of the recurrent- and back-mutation semantics, and it is
/// expressed here without reference to sample lists, subtree membership, or any of
/// the machinery `decode::carriers` uses.
fn oracle(ts: &tskit::TreeSequence) -> Vec<SiteOracle> {
    let sample_nodes: Vec<i32> = ts.sample_nodes().iter().map(|n| i32::from(*n)).collect();
    let tables = ts.tables();
    let sites = tables.sites();
    let mutations = tables.mutations();

    // Group mutations by site, keeping mutation-table order within each site.
    let num_mutations = u64::from(mutations.num_rows()) as usize;
    let mut by_site: BTreeMap<i32, Vec<OracleMutation>> = BTreeMap::new();
    for row in 0..num_mutations {
        let id = i32::try_from(row).expect("mutation row fits i32");
        let site = i32::from(mutations.site(id).expect("mutation row in range"));
        let node = i32::from(mutations.node(id).expect("mutation row in range"));
        let derived = mutations.derived_state(id).unwrap_or(&[]).to_vec();
        by_site
            .entry(site)
            .or_default()
            .push(OracleMutation { node, derived });
    }

    let num_sites = u64::from(sites.num_rows()) as usize;
    let mut out = Vec::with_capacity(num_sites);

    // Sites are sorted by position, so one forward pass over the trees covers them
    // all. `TreeFlags::default()` is the point: no sample lists, no sample counts.
    let mut trees = ts
        .tree_iterator(tskit::TreeFlags::default())
        .expect("build a tree iterator");
    let mut current: Option<(f64, f64)> = None;
    let mut advanced = false;

    for row in 0..num_sites {
        let id = i32::try_from(row).expect("site row fits i32");
        let position = f64::from(sites.position(id).expect("site row in range"));
        let ancestral = sites.ancestral_state(id).unwrap_or(&[]).to_vec();

        // Advance to the tree covering `position`.
        loop {
            if let Some((left, right)) = current {
                if position >= left && position < right {
                    break;
                }
            }
            // `advance` returns `()`; exhaustion shows up as `get() == None`.
            trees.advance();
            let tree = trees
                .get()
                .unwrap_or_else(|| panic!("ran out of trees before site position {position}"));
            advanced = true;
            let (l, r) = tree.interval();
            current = Some((f64::from(l), f64::from(r)));
        }
        assert!(advanced, "the first site must have advanced the iterator");
        let tree = trees.get().expect("a covering tree is materialised");

        let empty = Vec::new();
        let site_mutations = by_site.get(&id).unwrap_or(&empty);

        // "Has a child" from the parent array rather than from `left_child`: a
        // node has children exactly when it is somebody's parent, which is the
        // same fact the implementation reads off the other array.
        let parent_array = tree.parent_array();
        let mut has_child = vec![false; parent_array.len()];
        for parent in parent_array {
            if let Ok(index) = usize::try_from(i32::from(*parent)) {
                has_child[index] = true;
            }
        }
        let isolated_haplotypes: Vec<bool> = sample_nodes
            .iter()
            .map(|sample| {
                let index = usize::try_from(*sample).expect("a node id is non-negative");
                i32::from(parent_array[index]) < 0 && !has_child[index]
            })
            .collect();

        let mut haplotype_alleles = Vec::with_capacity(sample_nodes.len());
        for sample in &sample_nodes {
            // Depth of every node on the path from this sample to the root.
            // `parents` yields strict ancestors, so the sample itself is depth 0.
            let mut depth: BTreeMap<i32, usize> = BTreeMap::new();
            depth.insert(*sample, 0);
            for (step, ancestor) in tree.parents(*sample).enumerate() {
                depth.insert(i32::from(ancestor), step + 1);
            }

            // Most recent mutation above this sample: smallest depth, and on a tie
            // the later mutation-table row.
            let mut best: Option<(usize, &OracleMutation)> = None;
            for mutation in site_mutations {
                let Some(d) = depth.get(&mutation.node) else {
                    continue;
                };
                let better = match best {
                    None => true,
                    Some((best_depth, _)) => *d <= best_depth,
                };
                if better {
                    best = Some((*d, mutation));
                }
            }
            haplotype_alleles.push(match best {
                Some((_, mutation)) => mutation.derived.clone(),
                None => ancestral.clone(),
            });
        }

        out.push(SiteOracle {
            position,
            ancestral,
            haplotype_alleles,
            isolated_haplotypes,
        });
    }
    out
}

/// The oracle's per-individual copy count of one allele at one site.
fn copies_of(
    site: &SiteOracle,
    allele: &[u8],
    node_individual: &[i32],
    individuals: usize,
) -> Vec<u8> {
    let mut counts = vec![0u8; individuals];
    for (slot, carried) in site.haplotype_alleles.iter().enumerate() {
        if carried.as_slice() != allele {
            continue;
        }
        let individual = node_individual[slot];
        counts[usize::try_from(individual).expect("individual id is non-negative")] += 1;
    }
    counts
}

/// The individuals whose call is unknown at one site, ascending.
///
/// *Either* haplotype isolated makes the individual missing. The bitmaps are
/// indexed by individual and carry no half-missing state, so half an unknown
/// genotype is an unknown genotype — the same rule `empiroar-vcf` applies to a
/// `./1`, and the same one tskit's VCF writer applies when it emits `.|.` for an
/// individual any of whose haplotype genotypes came back negative.
fn missing_individuals(site: &SiteOracle, node_individual: &[i32], individuals: usize) -> Vec<u32> {
    let mut missing = vec![false; individuals];
    for (slot, isolated) in site.isolated_haplotypes.iter().enumerate() {
        if !*isolated {
            continue;
        }
        let individual = node_individual[slot];
        missing[usize::try_from(individual).expect("individual id is non-negative")] = true;
    }
    missing
        .iter()
        .enumerate()
        .filter(|(_, m)| **m)
        .map(|(i, _)| i as u32)
        .collect()
}

struct Workspace {
    _dir: tempfile::TempDir,
    trees: String,
    output: String,
}

fn workspace(handle: &TreeSeqHandle, name: &str) -> Workspace {
    let dir = tempfile::tempdir().expect("temp dir");
    let trees = dir.path().join(format!("{name}.trees"));
    fixtures::dump(handle, &trees).expect("dump the fixture");
    let output = dir.path().join(format!("{name}.roar"));
    Workspace {
        trees: trees.to_str().expect("utf8").to_owned(),
        output: output.to_str().expect("utf8").to_owned(),
        _dir: dir,
    }
}

fn read_chrom(dataset: &str, chrom: &str) -> Vec<OrientedVariantRow> {
    let source = RoarGenotypeSource::new(dataset, 8).expect("reopen the dataset");
    let count = source.get_variants_per_chrom(chrom);
    let batch = source
        .next_batch(chrom, 0, count)
        .expect("read the chromosome back");
    assert_eq!(
        batch.rows.len(),
        count,
        "the reader served fewer rows than it claims"
    );
    batch.rows
}

/// Run one fixture through the ingest and check every written row against the
/// bottom-up oracle.
fn cross_check(handle: TreeSeqHandle, name: &str, expected_individuals: usize) {
    let workspace = workspace(&handle, name);
    let report = trees_to_roar(&TreesToRoarConfig::new(&workspace.trees, &workspace.output))
        .expect("ingest the fixture");

    // Re-loaded from disk rather than reusing `handle`, so the oracle shares no
    // in-memory state with the run it is checking.
    let reloaded = tskit::TreeSequence::load(workspace.trees.as_str()).expect("reload the fixture");
    let sites = oracle(&reloaded);

    let node_individual: Vec<i32> = reloaded
        .sample_nodes()
        .iter()
        .map(|n| {
            i32::from(
                reloaded
                    .tables()
                    .nodes()
                    .individual(*n)
                    .expect("sample node in range"),
            )
        })
        .collect();
    assert!(
        node_individual.iter().all(|i| *i >= 0),
        "every sample node must belong to an individual for a ploidy-2 cohort"
    );
    assert_eq!(
        node_individual.len(),
        expected_individuals * PLOIDY,
        "the fixture should be {expected_individuals} diploid individuals"
    );

    // Position -> oracle site. `pos = round(position)`, and these fixtures are
    // chosen to have no rounding collisions, so the map is total and injective;
    // the collision-bump rule has its own tests.
    let mut by_pos: BTreeMap<u32, &SiteOracle> = BTreeMap::new();
    for site in &sites {
        let pos = site.position.round() as u32;
        assert!(
            by_pos.insert(pos, site).is_none(),
            "fixture {name} has a rounding collision at bp {pos}; this oracle assumes none"
        );
    }

    let rows = read_chrom(&workspace.output, "chr1");
    assert_eq!(
        rows.len() as u64,
        report.rows_written,
        "the reader must serve exactly the rows the ingest reported"
    );
    assert!(!rows.is_empty(), "fixture {name} wrote no rows to check");

    let mut checked = 0usize;
    for row in &rows {
        let metadata = row.metadata();
        let site = by_pos
            .get(&metadata.pos)
            .unwrap_or_else(|| panic!("row at bp {} matches no site in {name}", metadata.pos));

        let orientation = row.orientation();
        assert!(
            !orientation.encoded_allele_flip,
            "bp {} in {name} came back complemented; this oracle compares raw carrier sets and \
             would have to learn the complement rule before it could check a flipped row",
            metadata.pos
        );
        let encoded = if orientation.encoded_allele_is_alt {
            metadata.alt_allele.as_bytes()
        } else {
            metadata.ref_allele.as_bytes()
        };

        // Without a reference the ancestral state is REF, which is worth asserting
        // separately: it is what makes `derived == ALT` the meaning of this row.
        assert_eq!(
            metadata.ref_allele.as_bytes(),
            site.ancestral.as_slice(),
            "bp {} in {name}: a Tier C row's REF should be the site's ancestral state",
            metadata.pos
        );

        let counts = copies_of(site, encoded, &node_individual, expected_individuals);
        let expected_missings = missing_individuals(site, &node_individual, expected_individuals);
        // A missing individual is in no carrier bitmap however many copies its
        // callable haplotype carries: missing wins, and the filter here is what
        // makes that the oracle's claim rather than the implementation's.
        let uncalled = |individual: usize| expected_missings.contains(&(individual as u32));
        let expected_hets: Vec<u32> = counts
            .iter()
            .enumerate()
            .filter(|(i, c)| **c == 1 && !uncalled(*i))
            .map(|(i, _)| i as u32)
            .collect();
        let expected_homs: Vec<u32> = counts
            .iter()
            .enumerate()
            .filter(|(i, c)| **c == 2 && !uncalled(*i))
            .map(|(i, _)| i as u32)
            .collect();

        let genotype = row.genotype();
        assert_eq!(
            genotype.hets.to_vec(),
            expected_hets,
            "bp {} in {name}: heterozygotes disagree with the bottom-up oracle",
            metadata.pos
        );
        assert_eq!(
            genotype.encoded_homs.to_vec(),
            expected_homs,
            "bp {} in {name}: homozygotes disagree with the bottom-up oracle",
            metadata.pos
        );
        assert_eq!(
            genotype.missings.to_vec(),
            expected_missings,
            "bp {} in {name}: uncalled individuals disagree with the bottom-up oracle",
            metadata.pos
        );
        checked += 1;
    }
    assert_eq!(checked, rows.len(), "every row must be cross-checked");
}

#[test]
fn three_tree_cohort_genotypes_match_an_independent_bottom_up_walk() {
    cross_check(
        fixtures::three_tree_diploid_cohort(),
        "three_tree",
        fixtures::COHORT_INDIVIDUALS,
    );
}

/// The case the top-down walk is most likely to get wrong: a mutation nested under
/// another at the same site, where a sample's allele is decided by the *nearer* of
/// the two. A decoder that let the ancestral mutation win would pass every
/// single-mutation fixture and fail here.
#[test]
fn nested_mutation_genotypes_match_an_independent_bottom_up_walk() {
    cross_check(
        fixtures::nested_mutation_diploid_cohort(),
        "nested",
        fixtures::NESTED_MUTATION_INDIVIDUALS,
    );
}

/// A multiallelic site is split into one biallelic row per derived allele, so the
/// oracle checks each row against the copy count of that row's own ALT — which is
/// what catches a split that attributes one allele's carriers to another.
#[test]
fn multiallelic_split_rows_match_an_independent_bottom_up_walk() {
    cross_check(
        fixtures::multiallelic_diploid_cohort(),
        "multiallelic",
        fixtures::MULTIALLELIC_INDIVIDUALS,
    );
}

/// A mutation back to the ancestral state, which owns no row and yet decides the
/// state of every haplotype below it.
///
/// The bottom-up walk knows nothing of rows: it resolves each haplotype's allele
/// and a reverted one comes back as the ancestral state, which is not the ALT of
/// any row the site produced. It therefore judges the planner's decision to drop
/// the reversion as well as the decoder's handling of it — a split that had kept a
/// `A>A` row would put every non-carrier in the cohort on it and fail here, and one
/// that dropped the reversion from the *table*'s reach would hand the `A>T` row back
/// the haplotypes the reversion took.
///
/// The fixture's reversion-only site is what makes the row *count* part of the
/// check: `rows_written` is compared against what the reader serves, and the site
/// contributes to neither.
#[test]
fn reverting_mutations_match_an_independent_bottom_up_walk() {
    cross_check(
        fixtures::reverting_mutation_cohort(),
        "reverting",
        fixtures::REVERTING_MUTATION_INDIVIDUALS,
    );
}

/// A case the reader must get right, end to end. One haplotype's ancestry
/// stops halfway along the sequence, so the individual is uncalled from the
/// breakpoint on — including at a site where its *other* haplotype carries the
/// ALT, which the reader would otherwise write as a het. Both sides derive that
/// independently: the reader from `parent`/`left_child`, this oracle from which
/// nodes are somebody's parent.
#[test]
fn a_half_isolated_individual_matches_an_independent_bottom_up_walk() {
    cross_check(
        fixtures::partial_ancestry_cohort(),
        "partial_ancestry",
        fixtures::PARTIAL_ANCESTRY_INDIVIDUALS,
    );
}
