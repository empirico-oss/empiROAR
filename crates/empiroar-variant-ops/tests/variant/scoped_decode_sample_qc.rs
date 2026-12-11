//! Scoped sample-qc equals a full decode on the samples the configured sets count.

use std::collections::HashMap;
use std::sync::Mutex;

use crate::sample_qc::{
    run_sample_qc, AlleleBucket, MemoryBudget, SampleQcCounts, SampleQcRunnerConfig,
};
use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{DatasetGenotypeCoding, VariantOrientation};
use empiroar_genotype_io::container_scope::{ContainerScope, CONTAINER_WIDTH};
use empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, IdentityColumns, ParquetGenotypeRepository,
};
use empiroar_genotype_io::parquet_utils::DatasetCodingMetadata;
use empiroar_identity::sample_utils::SampleSet;

use super::runner::run_sample_qc_with_planning;

use crate::variant_qc_timing::PhaseTimer;

/// Process counters are cumulative. One test at a time keeps a delta honest.
static DECODE_COUNTERS: Mutex<()> = Mutex::new(());

const MASTER_CONTAINERS: u32 = 3;

fn sample_in(container: u32, offset: u32) -> u32 {
    container * CONTAINER_WIDTH + offset
}

fn orientation(encoded_allele_is_alt: bool, encoded_allele_flip: bool) -> VariantOrientation {
    VariantOrientation::from_parquet_columns(encoded_allele_is_alt, encoded_allele_flip)
}

fn genotype(
    variant_id: &str,
    hets: &[u32],
    encoded_homs: &[u32],
    missings: &[u32],
    encoded_allele_is_alt: bool,
    encoded_allele_flip: bool,
) -> ETXRoaringGenotype {
    let mut hets_bitmap = Bitmap::new();
    let mut alternate_homs_bitmap = Bitmap::new();
    let mut missings_bitmap = Bitmap::new();
    for &index in hets {
        hets_bitmap.add(index);
    }
    for &index in encoded_homs {
        alternate_homs_bitmap.add(index);
    }
    for &index in missings {
        missings_bitmap.add(index);
    }
    ETXRoaringGenotype::from_bitmaps(
        variant_id.to_string(),
        hets_bitmap,
        alternate_homs_bitmap,
        missings_bitmap,
        orientation(encoded_allele_is_alt, encoded_allele_flip),
    )
}

struct CodingCase {
    name: &'static str,
    minor_allele_encoded: bool,
    reference_used: bool,
    encoded_allele_is_alt: bool,
    encoded_allele_flip: bool,
}

fn coding_cases() -> Vec<CodingCase> {
    vec![
        CodingCase {
            name: "direct-storage",
            minor_allele_encoded: false,
            reference_used: false,
            encoded_allele_is_alt: true,
            encoded_allele_flip: false,
        },
        CodingCase {
            name: "flipped-minor-encoded",
            minor_allele_encoded: true,
            reference_used: false,
            encoded_allele_is_alt: true,
            encoded_allele_flip: true,
        },
        CodingCase {
            name: "unflipped-minor-encoded",
            minor_allele_encoded: true,
            reference_used: false,
            encoded_allele_is_alt: true,
            encoded_allele_flip: false,
        },
        CodingCase {
            name: "reference-swapped",
            minor_allele_encoded: false,
            reference_used: true,
            encoded_allele_is_alt: false,
            encoded_allele_flip: false,
        },
    ]
}

/// Three containers. The configured union touches 0 and 1.
///
/// `inside` is absent from every stored bitmap. On a flipped row that is
/// hom-alt. `outside` is a stored hom-ref in the container the union misses.
fn build_dataset(coding: &CodingCase) -> (tempfile::TempDir, String) {
    let tmp = tempfile::tempdir().unwrap();
    let roar = tmp.path().join("dataset.roar");
    let n_samples = CONTAINER_WIDTH * MASTER_CONTAINERS;
    let sample_ids: Vec<String> = (0..n_samples).map(|index| format!("S{index}")).collect();
    let inside = sample_in(0, 7);
    let inside_mate = sample_in(0, 9);
    let second = sample_in(1, 11);
    let second_mate = sample_in(1, 13);
    let outside = sample_in(2, 3);
    let genotypes = vec![
        genotype(
            "chr1:1000:A:T",
            &[second, second_mate],
            &[outside],
            &[],
            coding.encoded_allele_is_alt,
            coding.encoded_allele_flip,
        ),
        genotype(
            "chr1:2000:C:G",
            &[],
            &[inside],
            &[second],
            coding.encoded_allele_is_alt,
            coding.encoded_allele_flip,
        ),
        genotype(
            "chr1:3000:G:A",
            &[inside_mate, sample_in(2, 5)],
            &[],
            &[sample_in(2, 17)],
            coding.encoded_allele_is_alt,
            coding.encoded_allele_flip,
        ),
    ];
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar.to_str().unwrap())
        .description("scoped sample-qc")
        .rows_per_batch(2)
        .batches_per_file(1)
        .coding(DatasetCodingMetadata::new(
            coding.reference_used,
            coding.minor_allele_encoded,
            None,
        ))
        .build()
        .unwrap();
    (tmp, roar.to_str().unwrap().to_string())
}

fn configured_sets() -> Vec<SampleSet> {
    vec![
        SampleSet::from_indices(
            &[
                sample_in(0, 7),
                sample_in(0, 9),
                sample_in(2, 5),
                sample_in(2, 17),
            ],
            "first".to_string(),
        ),
        SampleSet::from_indices(&[sample_in(1, 11), sample_in(1, 13)], "second".to_string()),
    ]
}

/// Containers 0 and 1. The counted set also names an id in container 2.
fn planning_bitmap() -> Bitmap {
    Bitmap::of(&[
        sample_in(0, 7),
        sample_in(0, 9),
        sample_in(1, 11),
        sample_in(1, 13),
    ])
}

fn runner_config() -> SampleQcRunnerConfig {
    SampleQcRunnerConfig {
        num_threads: 1,
        batch_size: 10,
        budget: MemoryBudget::resolve(Some(64)),
    }
}

fn run(
    repo: &ParquetGenotypeRepository,
    sample_sets: &[SampleSet],
) -> crate::sample_qc::SampleQcOutcome {
    let coding = DatasetGenotypeCoding::from_dataset_metadata(
        repo.metadata.minor_allele_encoded,
        repo.metadata.reference_used,
    );
    run_sample_qc(
        repo,
        coding,
        sample_sets,
        None,
        None,
        runner_config(),
        &PhaseTimer::new(),
    )
    .unwrap()
}

fn run_planned(
    repo: &ParquetGenotypeRepository,
    sample_sets: &[SampleSet],
    planning: &Bitmap,
) -> crate::sample_qc::SampleQcOutcome {
    let coding = DatasetGenotypeCoding::from_dataset_metadata(
        repo.metadata.minor_allele_encoded,
        repo.metadata.reference_used,
    );
    run_sample_qc_with_planning(
        repo,
        coding,
        sample_sets,
        planning,
        None,
        None,
        runner_config(),
        &PhaseTimer::new(),
    )
    .unwrap()
}

/// Counts from a full-master complement restricted to `universe`, not from
/// another `run_sample_qc`. A sample outside `universe` contributes nothing.
fn oracle_counts(
    repo: &ParquetGenotypeRepository,
    sets: &[SampleSet],
    universe: &Bitmap,
) -> HashMap<(usize, u32), SampleQcCounts> {
    let coding = DatasetGenotypeCoding::from_dataset_metadata(
        repo.metadata.minor_allele_encoded,
        repo.metadata.reference_used,
    );
    let blocks = repo.plan_blocks(&BlockPlanRequest::new(10)).unwrap();
    let rows = ParquetGenotypeRepository::process_block_oriented_from_metadata(&blocks[0]).unwrap();
    let identities = ParquetGenotypeRepository::process_block_identities_from_metadata(
        &blocks[0],
        IdentityColumns::LocusAndAlleles,
    )
    .unwrap();
    let mut out = HashMap::new();
    for (set_idx, set) in sets.iter().enumerate() {
        for sample in set.samples.iter() {
            if !universe.contains(sample) {
                continue;
            }
            let mut n_called = 0i64;
            let mut n_het = 0i64;
            let mut n_hom_var = 0i64;
            let mut n_singleton = 0i64;
            let mut n_transition = 0i64;
            let mut n_transversion = 0i64;
            let n_variants = rows.len() as i64;
            for row in &rows {
                let decoded = coding
                    .into_alt_coded_for_analysis_within(row.genotype.clone(), universe)
                    .unwrap();
                let g = decoded.genotype();
                if g.missings.contains(sample) {
                    continue;
                }
                n_called += 1;
                let dosage = if g.hets.contains(sample) {
                    n_het += 1;
                    1
                } else if g.encoded_homs.contains(sample) {
                    n_hom_var += 1;
                    2
                } else {
                    0
                };
                let alleles = identities
                    .get(&row.genotype.variant_id)
                    .and_then(|identity| identity.alleles.as_deref());
                let bucket = alleles.map_or(AlleleBucket::Other, |pair| {
                    AlleleBucket::classify(pair.reference(), pair.alternate())
                });
                match bucket {
                    AlleleBucket::Transition => n_transition += dosage,
                    AlleleBucket::Transversion => n_transversion += dosage,
                    _ => {}
                }
                let set_ac: i64 = set
                    .samples
                    .iter()
                    .filter(|idx| universe.contains(*idx))
                    .map(|idx| {
                        if g.missings.contains(idx) {
                            0
                        } else if g.hets.contains(idx) {
                            1
                        } else if g.encoded_homs.contains(idx) {
                            2
                        } else {
                            0
                        }
                    })
                    .sum();
                if dosage == 1 && set_ac == 1 {
                    n_singleton += 1;
                }
            }
            let n_not_called = n_variants - n_called;
            out.insert(
                (set_idx, sample),
                SampleQcCounts {
                    n_called,
                    n_not_called,
                    n_hom_ref: n_called - n_het - n_hom_var,
                    n_het,
                    n_hom_var,
                    n_non_ref: n_het + n_hom_var,
                    n_singleton,
                    n_snp: n_transition + n_transversion,
                    n_insertion: 0,
                    n_deletion: 0,
                    n_transition,
                    n_transversion,
                    n_star: 0,
                    call_rate: (n_variants != 0).then_some(n_called as f64 / n_variants as f64),
                    r_ti_tv: (n_transversion != 0)
                        .then_some(n_transition as f64 / n_transversion as f64),
                    r_het_hom_var: (n_hom_var != 0).then_some(n_het as f64 / n_hom_var as f64),
                    r_insertion_deletion: None,
                },
            );
        }
    }
    out
}

fn counts_for(
    outcome: &crate::sample_qc::SampleQcOutcome,
    sets: &[SampleSet],
    set: usize,
    sample: u32,
) -> SampleQcCounts {
    outcome
        .rows_for(set, &sets[set])
        .find(|(idx, _)| *idx == sample)
        .map(|(_, counts)| counts)
        .unwrap_or_else(|| panic!("sample {sample} missing from set {set}"))
}

#[test]
fn scoped_sample_qc_matches_full_decode_on_the_configured_union() {
    let _guard = DECODE_COUNTERS.lock().unwrap();
    let inside = sample_in(0, 7);
    let second = sample_in(1, 11);
    for coding in coding_cases() {
        let (_tmp, path) = build_dataset(&coding);
        let repo = ParquetGenotypeRepository::new(&path).unwrap();
        assert_eq!(
            repo.metadata.minor_allele_encoded, coding.minor_allele_encoded,
            "{}",
            coding.name
        );
        let sets = configured_sets();
        let master_len = (CONTAINER_WIDTH * MASTER_CONTAINERS) as u32;
        let planning = planning_bitmap();
        let scope = ContainerScope::from_samples(&planning, master_len);
        let mut materialized = Bitmap::new();
        for range in scope.materialized_ranges(master_len) {
            materialized.add_range(range.start..range.end);
        }
        let expected = oracle_counts(&repo, &sets, &materialized);

        let before = DecodeIoSnapshot::capture();
        let scoped = run_planned(&repo, &sets, &planning);
        let delta = DecodeIoSnapshot::capture().delta(&before);
        assert!(
            delta.containers_skipped > 0,
            "{} subset must skip the untouched container, got skipped={} decoded={}",
            coding.name,
            delta.containers_skipped,
            delta.containers_decoded
        );
        assert!(delta.containers_decoded > 0, "{}", coding.name);
        assert!(delta.decoded_payload_bytes > 0, "{}", coding.name);

        for (set_idx, sample) in [(0, inside), (1, second)] {
            let got = counts_for(&scoped, &sets, set_idx, sample);
            let want = expected[&(set_idx, sample)];
            assert_eq!(got, want, "{} sample {sample}", coding.name);
        }
        let skipped = sample_in(2, 5);
        assert!(
            !materialized.contains(skipped),
            "{} planning materialized the skipped-container member",
            coding.name
        );
        // Direct storage's implicit class is hom-ref. The trap is the
        // complemented rows, where an undecoded in-set sample must not
        // inherit the seeded hom-alt.
        if coding.encoded_allele_flip || !coding.encoded_allele_is_alt {
            let zero = SampleQcCounts {
                n_called: 0,
                n_not_called: 0,
                n_hom_ref: 0,
                n_het: 0,
                n_hom_var: 0,
                n_non_ref: 0,
                n_singleton: 0,
                n_snp: 0,
                n_insertion: 0,
                n_deletion: 0,
                n_transition: 0,
                n_transversion: 0,
                n_star: 0,
                call_rate: None,
                r_ti_tv: None,
                r_het_hom_var: None,
                r_insertion_deletion: None,
            };
            for skipped_member in [skipped, sample_in(2, 17)] {
                assert_eq!(
                    counts_for(&scoped, &sets, 0, skipped_member),
                    zero,
                    "{} skipped-container member {}",
                    coding.name,
                    skipped_member
                );
            }
        }
        let outside = sample_in(2, 3);
        let scoped_blocks = repo
            .plan_blocks(&BlockPlanRequest::new(10).with_decode_scope(&planning))
            .unwrap();
        let rows =
            ParquetGenotypeRepository::process_block_oriented_from_metadata(&scoped_blocks[0])
                .unwrap();
        assert!(
            rows.iter()
                .all(|row| !row.genotype.encoded_homs.contains(outside)
                    && !row.genotype.hets.contains(outside)
                    && !row.genotype.missings.contains(outside)),
            "{} scoped decode still materialized the outside sample",
            coding.name
        );
        assert!(
            !scoped.rows_for(0, &sets[0]).any(|(idx, _)| idx == outside),
            "{} outside sample moved a configured-set counter",
            coding.name
        );

        let full_sets = [SampleSet::all_samples(master_len, "full".to_string())];
        let before_full = DecodeIoSnapshot::capture();
        let _full_again = run(&repo, &full_sets);
        let full_delta = DecodeIoSnapshot::capture().delta(&before_full);
        assert_eq!(
            full_delta.containers_skipped, 0,
            "{} full-cohort run skipped containers",
            coding.name
        );
    }
}
