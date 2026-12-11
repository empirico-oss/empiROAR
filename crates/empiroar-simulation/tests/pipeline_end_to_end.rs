//! The three operations end to end, through the reader a consumer would use.
//!
//! Every unit test in this crate stops at a boundary its own module owns: the
//! planner checks which rows exist, the source checks a window's batches, `align`
//! checks orientation, `reference` checks FASTA bytes. None of them proves the
//! artefact is a *valid ROAR dataset*, because the parquet writer, the genotype
//! schema and `metadata.json` all sit between the last value a pipeline function
//! returns and the first thing a consumer sees. So every assertion here is made
//! against what comes back out of [`RoarGenotypeSource`] — the same reader GWAS
//! opens a dataset with — and never against a file merely existing.
//!
//! The expectations are the ones written down in
//! [`fixtures::three_tree_diploid_cohort`]'s doc comment. They are stated here as
//! individual-level genotypes rather than as node sets so that a failure names the
//! sample whose dosage is wrong.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use empiroar_convert::convert::ReferenceUnalignedVariants;
use empiroar_genotype_io::parquet_utils::genotype_source::GenotypeBatchSource;
use empiroar_genotype_io::parquet_utils::{OrientedVariantRow, RoarGenotypeSource};
use empiroar_simulation::error::SimulationError;
use empiroar_simulation::fixtures;
use empiroar_simulation::pipeline::cohort::{
    simulate_cohort_to_roar, MissingnessStep, SimulateCohortConfig,
};
use empiroar_simulation::pipeline::missingness::{add_missingness, AddMissingnessConfig};
use empiroar_simulation::pipeline::reference::{reference_from_tree, ReferenceFromTreeConfig};
use empiroar_simulation::pipeline::trees_to_roar::{
    ingest as ingest_planned_cohort, trees_to_roar, TreesToRoarConfig,
};
use empiroar_simulation::reference::ReferenceReport;
use empiroar_simulation::StepTimings;
use empiroar_storage::{LocalStorageBackend, StorageBackend};
use empiroar_trees::plan::ploidy::SampleColumns;
use empiroar_trees::plan::ChromLayout;
use empiroar_trees::plan::PlanFingerprint;
use empiroar_trees::plan::{PlanPolicy, PlannedCohort};
use empiroar_trees::TreesError;

/// One row the fixture's site table implies, as the dataset must hold it.
struct FixtureRow {
    pos: u32,
    /// The site's ancestral state, which is REF unless the position was drawn
    /// alt-major.
    ancestral: &'static str,
    /// The mutation's derived state, which is the counted allele.
    derived: &'static str,
    /// Individuals carrying one copy of the derived allele.
    hets: &'static [u32],
    /// Individuals carrying two.
    derived_homs: &'static [u32],
}

/// The six sites of [`fixtures::three_tree_diploid_cohort`], resolved from its
/// documented carrier nodes to the individuals those nodes belong to.
///
/// Positions are `round(site.position)` with no collisions in this fixture, so
/// they are the site coordinates unchanged — which is what makes a wrong-tree or
/// wrong-chromosome decode visible as a wrong genotype at a right position rather
/// than as a shifted row.
const FIXTURE_ROWS: [FixtureRow; 6] = [
    // 10.0 A>T on node 8, which parents nodes 0 and 1 — both haplotypes of
    // individual 0, so the only homozygote in the fixture.
    FixtureRow {
        pos: 10,
        ancestral: "A",
        derived: "T",
        hets: &[],
        derived_homs: &[0],
    },
    // 50.0 C>G on sample node 3: individual 1's second haplotype.
    FixtureRow {
        pos: 50,
        ancestral: "C",
        derived: "G",
        hets: &[1],
        derived_homs: &[],
    },
    // 110.0 G>A on node 10, which in tree 1 parents nodes 0 and 2 — one
    // haplotype each of individuals 0 and 1.
    FixtureRow {
        pos: 110,
        ancestral: "G",
        derived: "A",
        hets: &[0, 1],
        derived_homs: &[],
    },
    // 150.0 T>C on sample node 1: individual 0's second haplotype.
    FixtureRow {
        pos: 150,
        ancestral: "T",
        derived: "C",
        hets: &[0],
        derived_homs: &[],
    },
    // 210.0 A>G on node 12, which in tree 2 parents nodes 0 and 3 — the
    // re-paired clade, so a decoder reading tree 1 here reports individual 1's
    // other haplotype and this row fails.
    FixtureRow {
        pos: 210,
        ancestral: "A",
        derived: "G",
        hets: &[0, 1],
        derived_homs: &[],
    },
    // 250.0 C>T on sample node 5: individual 2.
    FixtureRow {
        pos: 250,
        ancestral: "C",
        derived: "T",
        hets: &[2],
        derived_homs: &[],
    },
];

/// Genotype calls in the fixture: one per individual per row.
const FIXTURE_CALLS: u64 = FIXTURE_ROWS.len() as u64 * fixtures::COHORT_INDIVIDUALS as u64;

/// A temp directory with the fixture dumped into it, plus the paths a run uses.
///
/// The `.trees` file is written rather than the in-process handle being reused,
/// because the load path is part of what these tests cover: a pipeline entry point
/// takes a path, and a fixture handed in directly would skip `TreeSeqHandle::load`.
struct Workspace {
    dir: tempfile::TempDir,
    trees: String,
}

impl Workspace {
    fn new() -> Self {
        let dir = tempfile::tempdir().expect("tempdir");
        let trees = dir.path().join("cohort.trees");
        fixtures::dump(&fixtures::three_tree_diploid_cohort(), &trees).expect("dump fixture");
        Self {
            trees: utf8(&trees),
            dir,
        }
    }

    fn path(&self, name: &str) -> String {
        utf8(&self.dir.path().join(name))
    }
}

fn utf8(path: &Path) -> String {
    path.to_str().expect("temp paths are utf8").to_owned()
}

/// Every row of one chromosome, read back through the production reader in one
/// window.
fn read_chrom(dataset: &str, chrom: &str) -> Vec<OrientedVariantRow> {
    let source = RoarGenotypeSource::new(dataset, 8).expect("reopen the written dataset");
    let count = source.get_variants_per_chrom(chrom);
    let batch = source
        .next_batch(chrom, 0, count)
        .expect("read the whole chromosome back");
    assert_eq!(
        batch.rows.len(),
        count,
        "the reader must serve every row it claims for {chrom}"
    );
    batch.rows
}

fn positions(rows: &[OrientedVariantRow]) -> Vec<u32> {
    rows.iter().map(|row| row.metadata().pos).collect()
}

/// Assert one row carries the labels and the genotypes the fixture implies.
///
/// The labels depend on orientation and the genotypes do not, which is the whole
/// content of "alt-major is realised as `Swapped`": an alt-major position keeps the
/// same carriers and relabels which allele is REF. The stored bitmaps are the
/// decoder's either way because the derived allele is the minor allele at every
/// fixture row — at most two copies out of eight — so minor encoding never
/// complements one.
fn assert_row_matches_fixture(row: &OrientedVariantRow, expected: &FixtureRow, chrom: &str) {
    let metadata = row.metadata();
    assert_eq!(metadata.pos, expected.pos, "row position");
    assert_eq!(metadata.chrom, chrom);

    let (ref_allele, alt_allele) = if row.orientation().encoded_allele_is_alt {
        (expected.ancestral, expected.derived)
    } else {
        (expected.derived, expected.ancestral)
    };
    assert_eq!(
        (metadata.ref_allele.as_str(), metadata.alt_allele.as_str()),
        (ref_allele, alt_allele),
        "labels at {chrom}:{}",
        expected.pos
    );
    assert_eq!(
        metadata.id,
        format!("{chrom}:{}:{ref_allele}:{alt_allele}", expected.pos),
        "the variant id must be rebuilt from the labels that were written"
    );

    let genotype = row.genotype();
    assert_eq!(
        genotype.hets.to_vec(),
        expected.hets,
        "heterozygotes at {chrom}:{}",
        expected.pos
    );
    assert_eq!(
        genotype.encoded_homs.to_vec(),
        expected.derived_homs,
        "derived-allele homozygotes at {chrom}:{}",
        expected.pos
    );
    assert!(
        genotype.missings.is_empty(),
        "a tree sequence with no isolated samples has no missing call at {chrom}:{}",
        expected.pos
    );
}

/// The three bitmaps of a ROAR row are pairwise disjoint, hom-ref being the
/// implicit complement. A rewrite that adds a sample to `missings` without
/// removing it from `hets` breaks every downstream count while still reading back
/// as a well-formed dataset, so it is asserted on the read-back rows rather than
/// trusted.
fn assert_bitmaps_disjoint(row: &OrientedVariantRow) {
    let genotype = row.genotype();
    let id = &genotype.variant_id;
    assert!(
        !genotype.hets.intersect(&genotype.encoded_homs),
        "hets and encoded_homs overlap on {id}"
    );
    assert!(
        !genotype.hets.intersect(&genotype.missings),
        "hets and missings overlap on {id}"
    );
    assert!(
        !genotype.encoded_homs.intersect(&genotype.missings),
        "encoded_homs and missings overlap on {id}"
    );
}

fn step_names(timings: &empiroar_simulation::StepTimings) -> Vec<String> {
    timings.steps().iter().map(|s| s.step.clone()).collect()
}

/// The orchestrated run: reference, ingest, no mask. The dataset must read back
/// with exactly the fixture's genotypes.
#[test]
fn an_orchestrated_cohort_reads_back_with_every_genotype_the_fixture_documents() {
    let workspace = Workspace::new();
    let output = workspace.path("cohort.roar");
    let fasta = workspace.path("cohort.fasta");

    let result = simulate_cohort_to_roar(
        &SimulateCohortConfig::new(&workspace.trees, &output).with_reference(&fasta),
    )
    .expect("orchestrated run");

    assert_eq!(
        result.dataset_path, output,
        "with no mask the ingested dataset is the answer"
    );
    assert_eq!(result.individuals, fixtures::COHORT_INDIVIDUALS);
    assert!(result.missingness.is_none());
    assert!(
        result.irregularities.is_clean(),
        "the fixture's positions collide with nothing and every site has a mutation"
    );

    let reference = result.reference.as_ref().expect("the reference pass ran");
    assert_eq!(reference.contigs_written, 1);
    assert_eq!(reference.rows, FIXTURE_ROWS.len() as u64);
    assert_eq!(reference.tally.positions, FIXTURE_ROWS.len() as u64);

    let ingest = &result.ingest;
    assert!(ingest.reference_used, "a reference informed the labels");
    assert!(ingest.minor_allele_encoded);
    assert_eq!(ingest.rows_planned, FIXTURE_ROWS.len() as u64);
    assert_eq!(ingest.rows_written, FIXTURE_ROWS.len() as u64);
    assert_eq!(
        ingest.unaligned_variants,
        Some(ReferenceUnalignedVariants::Keep)
    );
    let alignment = ingest
        .alignment
        .as_ref()
        .expect("a reference was consulted");
    assert_eq!(alignment.total_input, FIXTURE_ROWS.len());
    assert_eq!(
        alignment.total_kept,
        FIXTURE_ROWS.len(),
        "every planned position has a base in the FASTA, so nothing can be unaligned"
    );

    let rows = read_chrom(&output, "chr1");
    assert_eq!(rows.len(), FIXTURE_ROWS.len());
    for (row, expected) in rows.iter().zip(FIXTURE_ROWS.iter()) {
        assert_row_matches_fixture(row, expected, "chr1");
        assert_bitmaps_disjoint(row);
    }

    // Pass one decided which positions are alt-major; pass two realised them
    // through the production aligner. Comparing the two counts ties the FASTA to
    // the dataset without pinning which positions the draw happened to select.
    let swapped = rows
        .iter()
        .filter(|row| !row.orientation().encoded_allele_is_alt)
        .count() as u64;
    assert_eq!(
        swapped, reference.tally.alt_major_positions,
        "exactly the positions written alt-major must come back Swapped"
    );

    // The bitmap column order and `metadata.json`'s sample list are the same
    // ordering, and the plan's column map is the one definition of it.
    let columns = SampleColumns::from_trees(&fixtures::three_tree_diploid_cohort())
        .expect("the fixture is diploid");
    let source = RoarGenotypeSource::new(&output, 8).expect("reopen");
    assert_eq!(source.get_sample_ids(), columns.sample_ids());
    assert_eq!(source.get_chromosomes(), vec!["chr1".to_owned()]);

    let names = step_names(&result.timings);
    assert_eq!(
        &names[..3],
        &[
            "load_trees".to_owned(),
            "plan".to_owned(),
            "scan_isolation".to_owned()
        ],
        "loading, planning and the isolation scan are shared work and are recorded once, \
         unprefixed"
    );
    assert!(
        names.iter().any(|n| n == "reference.write_reference"),
        "got {names:?}"
    );
    assert!(
        names.iter().any(|n| n == "ingest.write_chroms"),
        "got {names:?}"
    );
    assert!(
        names[3..]
            .iter()
            .all(|n| n.starts_with("reference.") || n.starts_with("ingest.")),
        "every step of a pass must be attributed to it: {names:?}"
    );
    assert!(result.total_seconds > 0.0);
}

/// Alt-major orientation, forced on every position so the assertion is exact.
///
/// At the default one percent the draw selects nothing in a six-row fixture, which
/// would make the `Swapped` path untested here. Setting the fraction to one makes
/// every position's reference base the derived allele, and the property to prove is
/// that this changes the *labels* and not the *calls*: an implementation that
/// realised alt-major by flipping bitmaps instead of by relabelling would pass a
/// count of swapped rows and report every genotype inverted.
#[test]
fn positions_written_alt_major_come_back_swapped_with_their_calls_unchanged() {
    let workspace = Workspace::new();
    let output = workspace.path("cohort.roar");
    let fasta = workspace.path("altmajor.fasta");

    let mut config = SimulateCohortConfig::new(&workspace.trees, &output).with_reference(&fasta);
    config.policy.alt_major_fraction = 1.0;
    let result = simulate_cohort_to_roar(&config).expect("orchestrated run");

    let reference = result.reference.as_ref().expect("the reference pass ran");
    assert_eq!(
        reference.tally.alt_major_positions,
        FIXTURE_ROWS.len() as u64,
        "every position was asked for alt-major and none of these rows declines"
    );
    assert_eq!(reference.tally.declined_wide_alt, 0);
    assert_eq!(reference.tally.declined_shared_position, 0);

    let rows = read_chrom(&output, "chr1");
    for (row, expected) in rows.iter().zip(FIXTURE_ROWS.iter()) {
        assert!(
            !row.orientation().encoded_allele_is_alt,
            "the reference base is the derived allele at {}, so the row is Swapped",
            expected.pos
        );
        assert!(
            row.orientation().encoded_allele_flip,
            "the derived allele is minor but is now labelled REF, so storage is flipped"
        );
        assert_row_matches_fixture(row, expected, "chr1");
        assert_bitmaps_disjoint(row);
    }
}

/// The one check in this crate whose absence produces silently wrong data.
///
/// Only the fingerprint is mutated: the policy, the contig list, the row count and
/// every base in the FASTA still describe a six-row chr1, so nothing but the
/// fingerprint comparison can tell that the report is not the one written for
/// this plan. A warning here would write a dataset whose REF alleles belong to
/// other rows.
#[test]
fn a_tampered_reference_report_stops_the_ingest_before_anything_is_written() {
    let workspace = Workspace::new();
    let output = workspace.path("cohort.roar");
    let fasta = workspace.path("cohort.fasta");
    let storage = LocalStorageBackend::new();

    let reference = reference_from_tree(&ReferenceFromTreeConfig::new(&workspace.trees, &fasta))
        .expect("reference pass");
    let mut report = ReferenceReport::read(&reference.report_path, &storage).expect("read report");
    let original = report.contigs[0].fingerprint.value();
    report.contigs[0].fingerprint = PlanFingerprint::from_value(original ^ 1);
    report
        .write(&reference.report_path, &storage)
        .expect("rewrite report");

    let err =
        trees_to_roar(&TreesToRoarConfig::new(&workspace.trees, &output).with_reference(&fasta))
            .expect_err("a report written for another plan must fail the run");
    match err {
        SimulationError::Trees(TreesError::PlanFingerprintMismatch {
            chrom,
            expected,
            found,
        }) => {
            assert_eq!(chrom, "chr1");
            assert_eq!(expected, original ^ 1, "the report's claim");
            assert_eq!(found, original, "what this ingest actually planned");
        }
        other => panic!("expected PlanFingerprintMismatch, got {other:?}"),
    }
    assert!(
        !storage
            .file_exists(&format!("{output}/metadata.json"))
            .unwrap_or(false),
        "the check must run before the dataset is committed"
    );
}

/// Two chromosomes over one coordinate space, each in its own coordinates.
///
/// The regression this guards is the one `plan::chroms` exists for: a planner that
/// fed the raw site coordinate to the position mapper would write chr2's sites at
/// 150, 210 and 250 instead of at 1, 60 and 100, and every REF base and every
/// downstream join on `chr2` would be off by chr1's length. A single-chromosome run
/// cannot see it, because there the local coordinate is the global one.
///
/// The end-to-end counterpart of `empiroar-trees`'
/// `source::tests::two_chromosomes_from_one_tree_sequence_do_not_leak_rows`, which
/// pins the same spec and the same three expected positions per chromosome at the
/// *source*. Both levels are worth having: the source test reads batches straight
/// out of the decoder and so cannot see a writer or a partitioner that reassembled
/// the coordinates on the way to parquet, which is the failure a multi-chromosome
/// biobank-scale layout would hit and the one this test is here for.
#[test]
fn a_two_chromosome_run_writes_one_partition_per_chromosome_in_local_coordinates() {
    let workspace = Workspace::new();
    let output = workspace.path("cohort.roar");

    let mut config = SimulateCohortConfig::new(&workspace.trees, &output);
    config.chroms = ChromLayout::spec("chr1:0-150,chr2:150-300");
    let result = simulate_cohort_to_roar(&config).expect("two-chromosome run");

    let written: Vec<&str> = result
        .ingest
        .chroms
        .iter()
        .map(|c| c.chrom.as_str())
        .collect();
    assert_eq!(written, ["chr1", "chr2"], "in spec write order");
    assert_eq!(result.ingest.rows_written, FIXTURE_ROWS.len() as u64);

    let storage = LocalStorageBackend::new();
    let mut partitions: Vec<String> = storage
        .list_directory(&output)
        .expect("list the dataset root")
        .into_iter()
        .filter(|name| name.starts_with("chrom="))
        .collect();
    partitions.sort();
    assert_eq!(
        partitions,
        ["chrom=chr1", "chrom=chr2"],
        "chromosome is the only partition key, so a two-chromosome spec is exactly two \
         partitions — a third would mean a chromosome had been written under a name the \
         spec never declared"
    );
    for chrom in ["chr1", "chr2"] {
        let partition = format!("{output}/chrom={chrom}");
        let entries = storage
            .list_directory(&partition)
            .expect("list the partition directory");
        assert!(
            entries.iter().any(|name| name.ends_with(".parquet")),
            "{partition} must hold its own parquet files; it contains {entries:?}"
        );
    }

    let chr1 = read_chrom(&output, "chr1");
    let chr2 = read_chrom(&output, "chr2");
    assert_eq!(positions(&chr1), vec![10, 50, 110]);
    assert_eq!(
        positions(&chr2),
        vec![1, 60, 100],
        "chr2's sites are at local 0, 60 and 100; local 0 clamps up to the 1-based minimum"
    );

    // Every row, not only the one asserted in full below. A variant id is built from
    // the chromosome and the local position together, so a row that kept the global
    // coordinate but the right label — or the reverse — is only visible by checking
    // the pair on each row of each partition.
    for (chrom, rows) in [("chr1", &chr1), ("chr2", &chr2)] {
        for row in rows.iter() {
            let metadata = row.metadata();
            assert_eq!(metadata.chrom, chrom);
            assert!(
                metadata
                    .id
                    .starts_with(&format!("{chrom}:{}:", metadata.pos)),
                "row {} of {chrom} is labelled from another chromosome or another position",
                metadata.id
            );
        }
    }

    // The genotypes must survive the split unchanged: the same site read on chr2 is
    // the same mutation and the same carriers, at a different bp.
    let last = chr2.last().expect("chr2 has rows");
    assert_eq!(last.genotype().hets.to_vec(), FIXTURE_ROWS[5].hets);
    assert_eq!(last.metadata().id, "chr2:100:C:T");
}

/// Two ingests in one process, each releasing the tree sequence it read.
///
/// This is the long-lived-driver case, and it is the shape `--from trees` is
/// documented for: a cohort too large for one process is authored as one `.trees`
/// file per chromosome, and a driver that ingests several of them in sequence must
/// not accumulate one resident ARG per file. At the cohort sizes this direction
/// targets that is gigabytes apiece, held by nothing that looks like it is holding
/// them.
///
/// `empiroar-trees`' `source` module already pins the property at its own level
/// (`dropping_a_source_frees_the_tree_sequence_it_read` and
/// `sources_built_in_sequence_each_free_their_own_tree_sequence`), and this is
/// deliberately not a third copy of those. What the source cannot speak for is the
/// whole composed stack above it — the aligner-free decorator chain, the
/// `ParquetSerializingSource`, the per-chromosome fan-out and the rayon pool the
/// write installs — any one of which could keep a clone of the handle alive past
/// the ingest that built it. So the `Weak` is taken from the `PlannedCohort`'s own
/// `Arc`, which is the only strong reference a correct run ever has, and it is
/// checked after both the cohort and everything the ingest built from it are gone.
///
/// The two datasets are read back as well: a run that released its tree sequence by
/// failing to read it would satisfy the release assertion and nothing else.
#[test]
fn two_sequential_ingests_each_release_the_tree_sequence_they_read() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Two genuinely different tree sequences, not one file ingested twice: a driver
    // reuses its process, not its input, and a cache keyed on the handle would be
    // invisible to a repeat of the same file.
    let cases = [
        (
            "three_tree",
            fixtures::three_tree_diploid_cohort(),
            fixtures::COHORT_INDIVIDUALS,
            vec![
                (10u32, "A", "T"),
                (50, "C", "G"),
                (110, "G", "A"),
                (150, "T", "C"),
                (210, "A", "G"),
                (250, "C", "T"),
            ],
        ),
        (
            "multiallelic",
            fixtures::multiallelic_diploid_cohort(),
            fixtures::MULTIALLELIC_INDIVIDUALS,
            // One site at bp 20 split into its three ALTs, then the biallelic one.
            vec![
                (20u32, "A", "C"),
                (20, "A", "G"),
                (20, "A", "T"),
                (60, "C", "T"),
            ],
        ),
    ];

    let mut released = Vec::new();
    for (label, handle, individuals, expected) in cases {
        let trees = utf8(&dir.path().join(format!("{label}.trees")));
        let output = utf8(&dir.path().join(format!("{label}.roar")));
        fixtures::dump(&handle, &trees).expect("dump fixture");
        // The fixture handle is the test's own and has nothing to do with the
        // ingest's; dropped here so the only tree sequence alive during the run is
        // the one the cohort loaded.
        drop(handle);

        let mut timings = StepTimings::new();
        let cohort = PlannedCohort::load(
            &trees,
            &ChromLayout::default(),
            &PlanPolicy::default(),
            &mut timings,
        )
        .expect("plan the cohort");
        let resident = Arc::downgrade(cohort.handle());
        assert!(
            resident.upgrade().is_some(),
            "the cohort must hold the tree sequence it just planned, or this proves nothing"
        );

        let result = ingest_planned_cohort(&cohort, &TreesToRoarConfig::new(&trees, &output))
            .expect("ingest");
        assert_eq!(result.rows_written, expected.len() as u64);
        assert_eq!(result.individuals, individuals);

        drop(cohort);
        assert!(
            resident.upgrade().is_none(),
            "{label}'s tree sequence outlived the ingest that read it; something in the \
             composed stack kept a clone of the handle"
        );
        released.push((label, resident));

        let rows = read_chrom(&output, "chr1");
        assert_eq!(
            rows.iter()
                .map(|row| {
                    let m = row.metadata();
                    (m.pos, m.ref_allele.clone(), m.alt_allele.clone())
                })
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|(pos, r, a)| (*pos, (*r).to_owned(), (*a).to_owned()))
                .collect::<Vec<_>>(),
            "{label} did not read back as the rows its site table implies"
        );
        for row in &rows {
            assert_bitmaps_disjoint(row);
        }
    }

    // Re-checked at the end rather than only in the loop: the first ingest's handle
    // has to still be gone after the second one has run, which is the accumulation
    // the test is named for and which a per-iteration check alone cannot see.
    for (label, resident) in &released {
        assert!(
            resident.upgrade().is_none(),
            "{label}'s tree sequence came back after a later ingest"
        );
    }
}

/// A mask must remove the calls it marks missing, not merely add bits.
///
/// The rewritten dataset is compared row by row against the unmasked one from the
/// same run: same positions, same labels, same orientation, and carriers reduced by
/// exactly the masked set. That last equality is what fails if the mask were applied
/// after minor encoding, or if `hets` were left holding a sample now in `missings`.
#[test]
fn masking_a_cohort_removes_the_calls_it_marks_missing_and_keeps_the_bitmaps_disjoint() {
    let workspace = Workspace::new();
    let output = workspace.path("cohort.roar");
    let masked = workspace.path("masked.roar");

    let result = simulate_cohort_to_roar(
        &SimulateCohortConfig::new(&workspace.trees, &output)
            .with_missingness(MissingnessStep::new(&masked, 0.5)),
    )
    .expect("run with a mask");

    assert_eq!(
        result.dataset_path, masked,
        "the masked dataset is what a caller should read"
    );
    let step = result.missingness.as_ref().expect("the mask ran");
    assert_eq!(step.input_path, output);
    assert_eq!(step.rows_written, FIXTURE_ROWS.len() as u64);
    assert!((step.genotype_probability - 0.5).abs() < 1e-12);
    assert!(
        !step.reference_used,
        "no reference was supplied to the ingest, and a mask changes no label"
    );
    assert!(
        step.minor_allele_encoded,
        "the input's coding claim is carried forward, not re-derived"
    );

    let before = read_chrom(&output, "chr1");
    let after = read_chrom(&masked, "chr1");
    assert_eq!(after.len(), before.len(), "a mask drops no row");

    let mut masked_calls = 0u64;
    for (original, rewritten) in before.iter().zip(after.iter()) {
        assert_eq!(rewritten.metadata().pos, original.metadata().pos);
        assert_eq!(rewritten.metadata().id, original.metadata().id);
        assert_eq!(
            rewritten.orientation().encoded_allele_is_alt,
            original.orientation().encoded_allele_is_alt
        );
        assert_eq!(
            rewritten.orientation().encoded_allele_flip,
            original.orientation().encoded_allele_flip,
            "a rewrite must preserve storage orientation, not re-decide it"
        );

        // The input has no missing call, so whatever is missing now is the mask.
        assert!(original.genotype().missings.is_empty());
        let mask = &rewritten.genotype().missings;
        assert_eq!(
            rewritten.genotype().hets.to_vec(),
            original.genotype().hets.andnot(mask).to_vec(),
            "every masked carrier must leave hets at {}",
            original.metadata().pos
        );
        assert_eq!(
            rewritten.genotype().encoded_homs.to_vec(),
            original.genotype().encoded_homs.andnot(mask).to_vec(),
            "every masked carrier must leave encoded_homs at {}",
            original.metadata().pos
        );
        assert_bitmaps_disjoint(rewritten);
        masked_calls += mask.cardinality();
    }

    // Six rows over four individuals is 24 draws, so the realised fraction is a
    // wide band around the requested one rather than a tight estimate. The band is
    // what distinguishes a working mask from one that masks nothing or everything;
    // the exact set is pinned by the total-mask and reproducibility tests below.
    assert!(
        masked_calls > 0 && masked_calls < FIXTURE_CALLS,
        "at p=0.5 over {FIXTURE_CALLS} calls the mask must be neither vacuous nor total, \
         got {masked_calls}"
    );
    let realised = masked_calls as f64 / FIXTURE_CALLS as f64;
    assert!(
        (realised - step.genotype_probability).abs() < 0.35,
        "realised {realised} is implausible for p={}",
        step.genotype_probability
    );
}

/// A total mask is the one rate whose outcome is exact, so it is where the mask's
/// effect on the stored bitmaps is asserted without a distributional argument.
#[test]
fn a_total_mask_leaves_no_called_genotype_in_the_rewritten_dataset() {
    let workspace = Workspace::new();
    let output = workspace.path("cohort.roar");
    let masked = workspace.path("masked.roar");

    trees_to_roar(&TreesToRoarConfig::new(&workspace.trees, &output)).expect("ingest");
    let result =
        add_missingness(&AddMissingnessConfig::new(&output, &masked, 1.0)).expect("total mask");
    assert_eq!(result.rows_written, FIXTURE_ROWS.len() as u64);
    assert_eq!(result.individuals, fixtures::COHORT_INDIVIDUALS);

    let all_individuals: Vec<u32> = (0..fixtures::COHORT_INDIVIDUALS as u32).collect();
    for row in read_chrom(&masked, "chr1") {
        let genotype = row.genotype();
        assert_eq!(
            genotype.missings.to_vec(),
            all_individuals,
            "every genotype of {} is missing at p=1",
            genotype.variant_id
        );
        assert!(genotype.hets.is_empty());
        assert!(genotype.encoded_homs.is_empty());
        assert_bitmaps_disjoint(&row);
    }
}

/// The seed is the whole reason the mask is reproducible, and the property has to
/// hold across two separate runs of the operation — not merely across two reads of
/// one dataset, which any implementation satisfies.
#[test]
fn the_same_seed_masks_the_same_calls_and_a_different_seed_does_not() {
    let workspace = Workspace::new();
    let output = workspace.path("cohort.roar");
    trees_to_roar(&TreesToRoarConfig::new(&workspace.trees, &output)).expect("ingest");

    let missing_sets = |target: &str, seed: u64| -> BTreeMap<u32, Vec<u32>> {
        let mut config = AddMissingnessConfig::new(&output, target, 0.4);
        config.seed = seed;
        add_missingness(&config).expect("mask");
        read_chrom(target, "chr1")
            .iter()
            .map(|row| (row.metadata().pos, row.genotype().missings.to_vec()))
            .collect()
    };

    let first = missing_sets(&workspace.path("a.roar"), 7);
    let again = missing_sets(&workspace.path("b.roar"), 7);
    let other = missing_sets(&workspace.path("c.roar"), 8);

    assert_eq!(
        first, again,
        "the same seed over the same dataset must mask the same genotypes"
    );
    assert_ne!(
        first, other,
        "a different seed must produce a different mask, or the seed is being ignored"
    );
    assert!(
        first.values().any(|samples| !samples.is_empty()),
        "the comparison only means something if something was masked"
    );
}
