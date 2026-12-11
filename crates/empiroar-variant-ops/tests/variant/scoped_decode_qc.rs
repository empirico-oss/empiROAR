//! Scoped variant-qc equals a full decode on the samples the configured sets count.

use std::collections::HashMap;

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{
    hom_ref_bitmap_complement_into, DatasetGenotypeCoding, VariantOrientation,
};
use empiroar_genotype_io::container_scope::CONTAINER_WIDTH;
use empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};
use empiroar_genotype_io::parquet_utils::DatasetCodingMetadata;
use empiroar_identity::sample_utils::SampleSet;
use empiroar_variant_ops::variant_qc::{
    StorageCodingContext, VariantQCConfig, VariantQCMetrics, VariantQCRunner,
};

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

fn build_dataset(coding: &CodingCase) -> (tempfile::TempDir, String) {
    let tmp = tempfile::tempdir().unwrap();
    let roar = tmp.path().join("dataset.roar");
    let n_samples = CONTAINER_WIDTH * MASTER_CONTAINERS;
    let sample_ids: Vec<String> = (0..n_samples).map(|index| format!("S{index}")).collect();
    let kept = sample_in(0, 7);
    let second_only = sample_in(1, 11);
    let outside = sample_in(2, 3);
    // Stored calls sit in the container the subset does not observe. On a
    // flipped or reference-swapped row the counted hom-alt class is the
    // complement, so a wrong `0..master_n` flip paints `second_only`.
    let genotypes = vec![
        genotype(
            "chr1:1000:A:T",
            &[outside, second_only],
            &[],
            &[],
            coding.encoded_allele_is_alt,
            coding.encoded_allele_flip,
        ),
        genotype(
            "chr1:2000:C:G",
            &[],
            &[outside],
            &[kept],
            coding.encoded_allele_is_alt,
            coding.encoded_allele_flip,
        ),
    ];
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar.to_str().unwrap())
        .description("scoped variant-qc")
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

fn storage_coding(repo: &ParquetGenotypeRepository) -> StorageCodingContext {
    StorageCodingContext {
        dataset_coding: DatasetGenotypeCoding::from_dataset_metadata(
            repo.metadata.minor_allele_encoded,
            repo.metadata.reference_used,
        ),
        master_n_samples: repo.metadata.sample_ids.len() as u32,
    }
}

fn run_qc(repo: &ParquetGenotypeRepository, sample_sets: &[SampleSet]) -> Vec<VariantQCMetrics> {
    VariantQCRunner::new(repo, VariantQCConfig::default(), storage_coding(repo))
        .run_qc_analysis(sample_sets, None)
        .unwrap()
        .metrics
}

fn metric_key(metric: &VariantQCMetrics) -> (String, String) {
    (metric.sample_set_id.clone(), metric.variant_id.clone())
}

fn assert_metrics_equal(coding: &str, scoped: &[VariantQCMetrics], expected: &[VariantQCMetrics]) {
    assert_eq!(scoped.len(), expected.len(), "{coding}: metric count");
    let mut expected_by_key = HashMap::new();
    for metric in expected {
        expected_by_key.insert(metric_key(metric), metric);
    }
    for metric in scoped {
        let expected = expected_by_key
            .get(&metric_key(metric))
            .unwrap_or_else(|| panic!("{coding}: missing {:?}", metric_key(metric)));
        assert_eq!(metric.n_het, expected.n_het, "{coding} het");
        assert_eq!(metric.n_hom_alt, expected.n_hom_alt, "{coding} hom-alt");
        assert_eq!(metric.n_hom_ref, expected.n_hom_ref, "{coding} hom-ref");
        assert_eq!(metric.n_missing, expected.n_missing, "{coding} missing");
        assert_eq!(metric.ac, expected.ac, "{coding} ac");
        assert_eq!(metric.mac, expected.mac, "{coding} mac");
    }
}

fn configured_sets() -> Vec<SampleSet> {
    vec![
        SampleSet::from_indices(&[sample_in(0, 7)], "first".to_string()),
        SampleSet::from_indices(&[sample_in(1, 11)], "second".to_string()),
    ]
}

fn union_of(sets: &[SampleSet]) -> Bitmap {
    let mut union = Bitmap::new();
    for set in sets {
        union |= &set.samples;
    }
    union
}

/// Full-master complement of the stored row, then the same intersection the
/// runner uses. This is the oracle a scoped decode has to match.
fn expected_from_full_decode(
    repo: &ParquetGenotypeRepository,
    sets: &[SampleSet],
) -> Vec<VariantQCMetrics> {
    let master_n = repo.metadata.sample_ids.len() as u32;
    let blocks = repo.plan_blocks(&BlockPlanRequest::new(10)).unwrap();
    let rows = ParquetGenotypeRepository::process_block_oriented_from_metadata(&blocks[0]).unwrap();
    let coding = storage_coding(repo).dataset_coding;
    let mut expected = Vec::new();
    for set in sets {
        for row in &rows {
            let stored = &row.genotype;
            let mut hom_alt = stored.encoded_homs.clone();
            if coding.requires_alt_complement(stored) {
                let mut complemented = Bitmap::new();
                hom_ref_bitmap_complement_into(
                    &mut complemented,
                    &stored.hets,
                    &stored.encoded_homs,
                    &stored.missings,
                    master_n,
                );
                hom_alt = complemented;
            }
            let n_het = stored.hets.and_cardinality(&set.samples);
            let n_hom_alt = hom_alt.and_cardinality(&set.samples);
            let n_missing = stored.missings.and_cardinality(&set.samples);
            let n_total = set.samples.cardinality();
            let n_hom_ref = (n_total - n_missing - n_hom_alt - n_het) as u32;
            let n_not_missing = n_total as u32 - n_missing as u32;
            let ac = n_het as u32 + 2 * n_hom_alt as u32;
            let aaf = if n_not_missing == 0 {
                0.0
            } else {
                ac as f64 / (2.0 * n_not_missing as f64)
            };
            let mac = if aaf < 0.5 {
                ac
            } else {
                n_not_missing * 2 - ac
            };
            expected.push(VariantQCMetrics {
                sample_set_id: set.sample_set_id.clone(),
                variant_id: stored.variant_id.clone(),
                chrom: "chr1".to_string(),
                n_het: n_het as u32,
                n_hom_alt: n_hom_alt as u32,
                n_hom_ref,
                n_missing: n_missing as u32,
                n_not_missing,
                ac,
                aaf,
                maf: if aaf < 0.5 { aaf } else { 1.0 - aaf },
                mac,
                hwe_pvalue: None,
                het_sample_ids: None,
                hom_alt_sample_ids: None,
                missing_sample_ids: None,
                hom_ref_sample_ids: None,
            });
        }
    }
    expected
}

#[test]
fn scoped_variant_qc_matches_full_decode_on_the_configured_union() {
    let _guard = crate::decode_counters::lock();
    for coding in coding_cases() {
        let (_tmp, path) = build_dataset(&coding);
        let repo = ParquetGenotypeRepository::new(&path).unwrap();
        assert_eq!(
            repo.metadata.minor_allele_encoded, coding.minor_allele_encoded,
            "{}",
            coding.name
        );
        assert_eq!(
            repo.metadata.reference_used, coding.reference_used,
            "{}",
            coding.name
        );
        let sets = configured_sets();
        let expected = expected_from_full_decode(&repo, &sets);

        let before = DecodeIoSnapshot::capture();
        let scoped = run_qc(&repo, &sets);
        let delta = DecodeIoSnapshot::capture().delta(&before);
        assert!(
            delta.containers_skipped > 0,
            "{} subset must skip the untouched container, got {}",
            coding.name,
            delta.containers_skipped
        );
        assert!(delta.containers_decoded > 0, "{}", coding.name);
        assert!(delta.decoded_payload_bytes > 0, "{}", coding.name);

        let second = scoped
            .iter()
            .find(|metric| metric.sample_set_id == "second" && metric.variant_id == "chr1:1000:A:T")
            .unwrap_or_else(|| panic!("{} missing second-set metric", coding.name));
        let expected_second = expected
            .iter()
            .find(|metric| metric.sample_set_id == "second" && metric.variant_id == "chr1:1000:A:T")
            .unwrap();
        assert_eq!(
            second.n_hom_alt, expected_second.n_hom_alt,
            "{} sample only in the second set was not counted",
            coding.name
        );
        assert_eq!(
            second.n_het + second.n_hom_alt + second.n_hom_ref + second.n_missing,
            1,
            "{} second set did not account for its only sample",
            coding.name
        );
        assert_metrics_equal(&coding.name, &scoped, &expected);

        let outside = sample_in(2, 3);
        let universe = union_of(&sets);
        let scoped_blocks = repo
            .plan_blocks(&BlockPlanRequest::new(10).with_decode_scope(&universe))
            .unwrap();
        let rows =
            ParquetGenotypeRepository::process_block_oriented_from_metadata(&scoped_blocks[0])
                .unwrap();
        let mut scratch = ETXRoaringGenotype::new("scratch".to_string());
        for row in &rows {
            let decoded = storage_coding(&repo)
                .dataset_coding
                .alt_coded_for_analysis_within(&row.genotype, &universe, &mut scratch)
                .unwrap();
            assert!(
                !decoded.genotype().encoded_homs.contains(outside),
                "{} paints the outside index as hom-alt",
                coding.name
            );
        }

        let full_set = SampleSet::all_samples(
            (CONTAINER_WIDTH * MASTER_CONTAINERS) as u32,
            "full".to_string(),
        );
        let before_full = DecodeIoSnapshot::capture();
        let _full = run_qc(&repo, &[full_set]);
        let full_delta = DecodeIoSnapshot::capture().delta(&before_full);
        assert_eq!(
            full_delta.containers_skipped, 0,
            "{} full-union run skipped containers",
            coding.name
        );
    }
}
