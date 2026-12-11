//! Scanning and random access, end to end over synthetic shards.
//!
//! Every fixture here gives its samples **distinct call classes** — hom-ref,
//! het, hom-alt, missing. Both known orientation traps flip hom-ref against
//! hom-alt, so an assertion that inspected only homozygotes, or only the
//! non-reference calls, would pass with either bug present.

use std::sync::Arc;

use empiroar_bgen::plan::{BgenIngestPlan, BgenPlanOptions};
use empiroar_bgen::report::{BgenIngestTally, ReportContext};
use empiroar_bgen::scan::BgenShardIndex;
use empiroar_bgen::semantics::{resolve_hard_calls, BgenDecodeOptions};
use empiroar_bgen::source::BgenGenotypeSource;
use empiroar_core::hard_call_rule::{
    resolve_hard_call_rule, HardCallChoice, HardCallRule, RuleSupport, SourceField,
};
use empiroar_genotype_io::parquet_utils::GenotypeBatchSource;
use empiroar_genotype_io::sidecar::{sidecar_uri_for, SidecarPolicy};
use empiroar_storage::shard_reader::ShardHandle;
use empiroar_storage::{LocalStorageBackend, StorageBackend};
use tempfile::TempDir;

use super::fixture::{one, BgenFixture, FixtureVariant, SampleProbabilities};

/// Four samples, one per call class, so an inversion cannot hide.
///
/// Under the default 0.9 floor: sample 0 is hom-ref, 1 is het, 2 is hom-alt,
/// 3 is flagged missing by the file.
fn four_call_classes(bits: u8) -> Vec<SampleProbabilities> {
    let full = one(bits);
    vec![
        SampleProbabilities::diploid([full, 0]),
        SampleProbabilities::diploid([0, full]),
        SampleProbabilities::diploid([0, 0]),
        SampleProbabilities::diploid_missing(),
    ]
}

fn write_fixture(dir: &TempDir, name: &str, fixture: &BgenFixture) -> String {
    let path = dir.path().join(name);
    std::fs::write(&path, fixture.build()).expect("fixture must write");
    path.to_string_lossy().into_owned()
}

fn probability(min_probability: f32) -> BgenDecodeOptions {
    BgenDecodeOptions {
        hard_calls: Some(
            resolve_hard_calls(
                "cohort.bgen",
                Some(HardCallChoice::Probability { min_probability }),
            )
            .unwrap(),
        ),
        ..BgenDecodeOptions::default()
    }
}

/// The default floor.
fn decode_options() -> BgenDecodeOptions {
    probability(0.9)
}

fn plan_options(stride: usize) -> BgenPlanOptions {
    BgenPlanOptions {
        decode: decode_options(),
        stride,
        sidecar: SidecarPolicy::Off,
        ..BgenPlanOptions::default()
    }
}

fn storage() -> Arc<dyn StorageBackend> {
    Arc::new(LocalStorageBackend::new())
}

fn plan_glob(dir: &TempDir, pattern: &str, options: &BgenPlanOptions) -> Arc<BgenIngestPlan> {
    let full = dir.path().join(pattern);
    Arc::new(
        BgenIngestPlan::build(&full.to_string_lossy(), options, &storage())
            .expect("the cohort must plan"),
    )
}

/// The four call classes, read back through the production source.
fn classes(
    source: &BgenGenotypeSource,
    chrom: &str,
    ordinal: usize,
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let batch = source.next_batch(chrom, ordinal, 1).expect("a batch");
    let row = &batch.rows[0];
    (
        row.genotype().hets.to_vec(),
        row.genotype().encoded_homs.to_vec(),
        row.genotype().missings.to_vec(),
    )
}

#[test]
fn a_single_shard_decodes_all_four_call_classes() {
    let dir = TempDir::new().unwrap();
    let fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"]).with_variant(
        FixtureVariant::new("chr1", 100, "v1", &["A", "G"]).with_samples(four_call_classes(8)),
    );
    write_fixture(&dir, "cohort.bgen", &fixture);

    let plan = plan_glob(&dir, "*.bgen", &plan_options(1000));
    assert_eq!(plan.sample_ids(), &["s0", "s1", "s2", "s3"]);
    assert_eq!(plan.rows_per_chrom("chr1"), 1);

    let source = BgenGenotypeSource::open(Arc::clone(&plan));
    let (hets, homs, missings) = classes(&source, "chr1", 0);
    assert_eq!(hets, vec![1], "sample 1 is the heterozygote");
    assert_eq!(homs, vec![2], "sample 2 is the ALT homozygote");
    assert_eq!(missings, vec![3], "sample 3 is the no-call");
    // Sample 0 appears in none of them, which is how ROAR stores hom-ref.
}

#[test]
fn the_row_identity_is_rewritten_as_canonical_cpra() {
    let dir = TempDir::new().unwrap();
    let fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"]).with_variant(
        FixtureVariant::new("chr1", 100, "some_internal_id", &["AC", "G"])
            .with_samples(four_call_classes(8)),
    );
    write_fixture(&dir, "cohort.bgen", &fixture);
    let plan = plan_glob(&dir, "*.bgen", &plan_options(1000));
    let source = BgenGenotypeSource::open(plan);

    let batch = source.next_batch("chr1", 0, 1).unwrap();
    assert_eq!(batch.rows[0].metadata().id, "chr1:100:AC:G");
    assert_eq!(batch.rows[0].metadata().ref_allele, "AC");
    assert_eq!(batch.rows[0].metadata().alt_allele, "G");
}

#[test]
fn every_layout_and_codec_combination_reads_the_same_calls() {
    for codec in [0u32, 1, 2] {
        let dir = TempDir::new().unwrap();
        let fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"])
            .compression(codec)
            .with_variant(
                FixtureVariant::new("chr1", 100, "v1", &["A", "G"])
                    .with_samples(four_call_classes(8)),
            );
        write_fixture(&dir, "cohort.bgen", &fixture);
        let plan = plan_glob(&dir, "*.bgen", &plan_options(1000));
        let source = BgenGenotypeSource::open(plan);
        let (hets, homs, missings) = classes(&source, "chr1", 0);
        assert_eq!(hets, vec![1], "codec {codec}");
        assert_eq!(homs, vec![2], "codec {codec}");
        assert_eq!(missings, vec![3], "codec {codec}");
    }
}

/// The legacy case a scanner most easily desynchronises on: no per-block length
/// prefix at all.
#[test]
fn a_layout_one_uncompressed_shard_reads_correctly() {
    let dir = TempDir::new().unwrap();
    // Layout 1 stores three explicit u16 probabilities scaled by 32768.
    let fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"])
        .layout1()
        .with_variant(
            FixtureVariant::new("chr1", 100, "v1", &["A", "G"]).with_layout1(vec![
                [32768, 0, 0],
                [0, 32768, 0],
                [0, 0, 32768],
                [0, 0, 0],
            ]),
        );
    write_fixture(&dir, "legacy.bgen", &fixture);

    let plan = plan_glob(&dir, "*.bgen", &plan_options(1000));
    let source = BgenGenotypeSource::open(plan);
    let (hets, homs, missings) = classes(&source, "chr1", 0);
    assert_eq!(hets, vec![1]);
    assert_eq!(homs, vec![2]);
    assert_eq!(missings, vec![3], "three zero probabilities means no call");
}

#[test]
fn a_layout_one_shard_without_the_leading_sample_count_still_reads() {
    let dir = TempDir::new().unwrap();
    let fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"])
        .layout1()
        .without_leading_sample_count()
        .with_variant(
            FixtureVariant::new("chr1", 100, "v1", &["A", "G"]).with_layout1(vec![
                [32768, 0, 0],
                [0, 32768, 0],
                [0, 0, 32768],
                [0, 0, 0],
            ]),
        );
    write_fixture(&dir, "legacy.bgen", &fixture);

    let plan = plan_glob(&dir, "*.bgen", &plan_options(1000));
    let source = BgenGenotypeSource::open(plan);
    let (hets, homs, _) = classes(&source, "chr1", 0);
    assert_eq!(hets, vec![1]);
    assert_eq!(homs, vec![2]);
}

#[test]
fn a_sixteen_bit_depth_reads_the_same_calls_as_eight() {
    let dir = TempDir::new().unwrap();
    let fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"]).with_variant(
        FixtureVariant::new("chr1", 100, "v1", &["A", "G"])
            .with_bits(16)
            .with_samples(four_call_classes(16)),
    );
    write_fixture(&dir, "b16.bgen", &fixture);
    let plan = plan_glob(&dir, "*.bgen", &plan_options(1000));
    let source = BgenGenotypeSource::open(plan);
    let (hets, homs, missings) = classes(&source, "chr1", 0);
    assert_eq!((hets, homs, missings), (vec![1], vec![2], vec![3]));
}

/// A depth that is not a multiple of eight is where a reader that re-aligned
/// between samples would start returning other people's genotypes.
#[test]
fn a_non_byte_aligned_bit_depth_reads_correctly() {
    let dir = TempDir::new().unwrap();
    let fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"]).with_variant(
        FixtureVariant::new("chr1", 100, "v1", &["A", "G"])
            .with_bits(5)
            .with_samples(four_call_classes(5)),
    );
    write_fixture(&dir, "b5.bgen", &fixture);
    let plan = plan_glob(&dir, "*.bgen", &plan_options(1000));
    let source = BgenGenotypeSource::open(plan);
    let (hets, homs, missings) = classes(&source, "chr1", 0);
    assert_eq!((hets, homs, missings), (vec![1], vec![2], vec![3]));
}

#[test]
fn a_haploid_sample_is_called_at_its_own_ploidy() {
    let dir = TempDir::new().unwrap();
    let full = one(8);
    let fixture = BgenFixture::new(&["hap_ref", "hap_alt", "dip_het", "missing"]).with_variant(
        FixtureVariant::new("chrX", 100, "v1", &["A", "G"]).with_samples(vec![
            SampleProbabilities::haploid(full),
            SampleProbabilities::haploid(0),
            SampleProbabilities::diploid([0, full]),
            SampleProbabilities::diploid_missing(),
        ]),
    );
    write_fixture(&dir, "chrx.bgen", &fixture);

    let plan = plan_glob(&dir, "*.bgen", &plan_options(1000));
    let source = BgenGenotypeSource::open(plan);
    let (hets, homs, missings) = classes(&source, "chrX", 0);
    assert_eq!(hets, vec![2], "only the diploid sample is a heterozygote");
    assert_eq!(
        homs,
        vec![1],
        "a haploid ALT call is a homozygote, not a het: read as a het it would \
         contribute one copy where the cohort carries one of one"
    );
    assert_eq!(missings, vec![3]);
}

/// A three-allele site becomes two ROAR rows, and the second row must ask about
/// the second ALT rather than repeating the first.
#[test]
fn a_multiallelic_site_becomes_one_row_per_alt() {
    let dir = TempDir::new().unwrap();
    let full = one(8);
    // Triallelic diploid: colex genotypes (0,0) (0,1) (1,1) (0,2) (1,2) (2,2).
    // Five stored, sixth inferred.
    let fixture = BgenFixture::new(&["hom_ref", "het_alt1", "hom_alt2", "missing"]).with_variant(
        FixtureVariant::new("chr1", 100, "v1", &["A", "G", "T"]).with_samples(vec![
            SampleProbabilities {
                ploidy: 2,
                missing: false,
                values: vec![full, 0, 0, 0, 0],
            },
            SampleProbabilities {
                ploidy: 2,
                missing: false,
                values: vec![0, full, 0, 0, 0],
            },
            SampleProbabilities {
                ploidy: 2,
                missing: false,
                values: vec![0, 0, 0, 0, 0],
            },
            SampleProbabilities {
                ploidy: 2,
                missing: true,
                values: vec![0, 0, 0, 0, 0],
            },
        ]),
    );
    write_fixture(&dir, "multi.bgen", &fixture);

    let plan = plan_glob(&dir, "*.bgen", &plan_options(1000));
    assert_eq!(plan.rows_per_chrom("chr1"), 2, "one row per ALT");
    let source = BgenGenotypeSource::open(plan);

    let batch = source.next_batch("chr1", 0, 2).unwrap();
    assert_eq!(batch.rows.len(), 2);
    assert_eq!(batch.rows[0].metadata().id, "chr1:100:A:G");
    assert_eq!(batch.rows[1].metadata().id, "chr1:100:A:T");

    // Row for ALT G: sample 1 carries one copy; sample 2's T/T is not a G call.
    assert_eq!(batch.rows[0].genotype().hets.to_vec(), vec![1]);
    assert!(batch.rows[0].genotype().encoded_homs.is_empty());
    assert_eq!(batch.rows[0].genotype().missings.to_vec(), vec![2, 3]);
    // Row for ALT T: sample 2 is the hom-alt; sample 1's A/G is not a T call.
    assert!(batch.rows[1].genotype().hets.is_empty());
    assert_eq!(batch.rows[1].genotype().encoded_homs.to_vec(), vec![2]);
    assert_eq!(batch.rows[1].genotype().missings.to_vec(), vec![1, 3]);
}

/// Source-missing tallies are per variant block, not per emitted ALT row.
#[test]
fn a_multiallelic_site_counts_source_missing_once_per_variant() {
    let dir = TempDir::new().unwrap();
    let full = one(8);
    let fixture = BgenFixture::new(&["hom_ref", "het_alt1", "hom_alt2", "missing"]).with_variant(
        FixtureVariant::new("chr1", 100, "v1", &["A", "G", "T"]).with_samples(vec![
            SampleProbabilities {
                ploidy: 2,
                missing: false,
                values: vec![full, 0, 0, 0, 0],
            },
            SampleProbabilities {
                ploidy: 2,
                missing: false,
                values: vec![0, full, 0, 0, 0],
            },
            SampleProbabilities {
                ploidy: 2,
                missing: false,
                values: vec![0, 0, 0, 0, 0],
            },
            SampleProbabilities {
                ploidy: 2,
                missing: true,
                values: vec![0, 0, 0, 0, 0],
            },
        ]),
    );
    write_fixture(&dir, "multi_missing.bgen", &fixture);

    let plan = plan_glob(&dir, "*.bgen", &plan_options(1000));
    let tally = Arc::new(BgenIngestTally::new());
    let source = BgenGenotypeSource::with_tally(plan.clone(), tally.clone());
    source.next_batch("chr1", 0, 2).unwrap();

    let report = tally.snapshot(ReportContext {
        options: plan.decode_options(),
        hard_calls: plan.hard_calls(),
        sample_identity: plan.sample_identity(),
        layouts: vec![],
        compressions: vec![],
        bit_depths: vec![],
        variants_scanned: 1,
        rows_emitted: 999,
        multiallelic_sites: 1,
        alts_skipped: 0,
    });
    assert_eq!(report.rows_emitted, 2, "two ALT rows decoded this batch");
    assert_eq!(
        report.source_missing, 1,
        "one sample flagged missing in the source block"
    );
}

/// Four samples in four call classes for a triallelic diploid site.
///
/// Colex order for three alleles at ploidy two is (0,0) (0,1) (1,1) (0,2) (1,2)
/// (2,2): five stored values, the sixth inferred. So sample 2 stores nothing at
/// all and is the (2,2) hom-alt-for-ALT-2, which is the case a decoder that read
/// the inferred slot wrongly would get backwards.
fn triallelic_call_classes(bits: u8) -> Vec<SampleProbabilities> {
    let full = one(bits);
    let sample = |values: Vec<u32>| SampleProbabilities {
        ploidy: 2,
        missing: false,
        values,
    };
    vec![
        sample(vec![full, 0, 0, 0, 0]),
        sample(vec![0, full, 0, 0, 0]),
        sample(vec![0, 0, 0, 0, 0]),
        SampleProbabilities {
            ploidy: 2,
            missing: true,
            values: vec![0, 0, 0, 0, 0],
        },
    ]
}

/// An anchor written *at* one of a multiallelic site's rows rather than at its
/// first.
///
/// This is the one path in the design whose failure is silent. `alt_to_skip`
/// says how many of the anchored site's rows already went out; a reader that
/// ignored it would serve every later ordinal one row off — arithmetically
/// valid, pointing at the wrong ALT, with nothing raising an error. Anchors land
/// mid-site whenever the emitted-row count is not a multiple of the stride at a
/// site boundary, which a leading biallelic variant arranges here and which real
/// cohorts arrange constantly.
#[test]
fn an_anchor_landing_mid_multiallelic_site_resolves_to_the_right_alt() {
    let dir = TempDir::new().unwrap();
    // One biallelic site then three triallelic ones: 1 + 2 + 2 + 2 = 7 rows, so
    // an even stride cannot align with the two-row sites.
    let mut fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"]).with_variant(
        FixtureVariant::new("chr1", 100, "bi", &["A", "G"]).with_samples(four_call_classes(8)),
    );
    for (index, pos) in [200u32, 300, 400].into_iter().enumerate() {
        fixture = fixture.with_variant(
            FixtureVariant::new("chr1", pos, &format!("tri{index}"), &["A", "G", "T"])
                .with_samples(triallelic_call_classes(8)),
        );
    }
    write_fixture(&dir, "straddle.bgen", &fixture);

    let expected_ids = [
        "chr1:100:A:G",
        "chr1:200:A:G",
        "chr1:200:A:T",
        "chr1:300:A:G",
        "chr1:300:A:T",
        "chr1:400:A:G",
        "chr1:400:A:T",
    ];

    let plan = plan_glob(&dir, "*.bgen", &plan_options(2));
    assert_eq!(plan.rows_per_chrom("chr1"), expected_ids.len());

    // Pin the precondition, so this test cannot quietly stop covering the path
    // it exists for: at stride 2 the anchors for ordinals 2, 4 and 6 all fall on
    // a triallelic site's *second* row.
    let index = &plan.shards()[0].index;
    for ordinal in [2usize, 4, 6] {
        let hint = index
            .seek_hint("chr1", ordinal)
            .expect("every ordinal has an anchor");
        assert_eq!(
            hint.anchor.alt_to_skip, 1,
            "ordinal {ordinal} must be anchored at the second ALT of its site"
        );
        assert_eq!(
            hint.rows_to_advance, 0,
            "an exact stride multiple needs no fast-forward"
        );
    }

    // Each of those ordinals must resolve to the *second* ALT, not the first.
    let source = BgenGenotypeSource::open(Arc::clone(&plan));
    for ordinal in [2usize, 4, 6] {
        let batch = source.next_batch("chr1", ordinal, 1).expect("a batch");
        assert_eq!(batch.rows.len(), 1);
        assert_eq!(batch.rows[0].metadata().id, expected_ids[ordinal]);
        // The ALT-2 row: sample 2 is its hom-alt and sample 1's A/G is not a
        // call for it, so a row serving ALT 1 instead would show a het.
        assert_eq!(
            classes(&source, "chr1", ordinal),
            (vec![], vec![2], vec![1, 3])
        );
    }

    // And the whole chromosome must read the same however it is sliced, at every
    // stride — including the odd ones, where the anchor also carries a non-zero
    // fast-forward.
    for stride in [1usize, 2, 3, 5, 7] {
        let plan = plan_glob(&dir, "*.bgen", &plan_options(stride));
        let source = BgenGenotypeSource::open(plan);
        for batch_size in [1usize, 2, 3, 7] {
            let mut collected = Vec::new();
            let mut ordinal = 0usize;
            loop {
                let batch = source.next_batch("chr1", ordinal, batch_size).unwrap();
                if batch.rows.is_empty() {
                    break;
                }
                ordinal += batch.rows.len();
                collected.extend(batch.rows.iter().map(|r| r.metadata().id.clone()));
            }
            assert_eq!(
                collected, expected_ids,
                "stride {stride}, batch size {batch_size}"
            );
        }
    }
}

/// The property the whole anchor design rests on: reading in batches must agree
/// with reading the whole chromosome at once, for every batch size.
#[test]
fn batched_access_matches_a_sequential_decode() {
    let dir = TempDir::new().unwrap();
    let mut fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"]);
    for i in 0..25u32 {
        fixture = fixture.with_variant(
            FixtureVariant::new("chr1", 100 + i * 10, &format!("v{i}"), &["A", "G"])
                .with_samples(four_call_classes(8)),
        );
    }
    write_fixture(&dir, "many.bgen", &fixture);

    for stride in [1usize, 2, 4, 7, 25, 100] {
        let plan = plan_glob(&dir, "*.bgen", &plan_options(stride));
        let source = BgenGenotypeSource::open(plan);

        let whole = source.next_batch("chr1", 0, 25).unwrap();
        assert_eq!(whole.rows.len(), 25, "stride {stride}");

        for batch_size in [1usize, 3, 8] {
            let mut collected = Vec::new();
            let mut ordinal = 0usize;
            loop {
                let batch = source.next_batch("chr1", ordinal, batch_size).unwrap();
                if batch.rows.is_empty() {
                    break;
                }
                ordinal += batch.rows.len();
                collected.extend(batch.rows.iter().map(|r| r.metadata().id.clone()));
            }
            let expected: Vec<String> =
                whole.rows.iter().map(|r| r.metadata().id.clone()).collect();
            assert_eq!(
                collected, expected,
                "stride {stride}, batch size {batch_size}"
            );
        }
    }
}

/// A batch can straddle a shard boundary, because `rows_per_batch` has no
/// relationship to how a cohort happens to be sharded.
#[test]
fn a_cohort_glob_concatenates_shards_into_one_ordinal_space() {
    let dir = TempDir::new().unwrap();
    for (name, start) in [("a.bgen", 100u32), ("b.bgen", 500), ("c.bgen", 900)] {
        let mut fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"]);
        for i in 0..3u32 {
            fixture = fixture.with_variant(
                FixtureVariant::new(
                    "chr1",
                    start + i * 10,
                    &format!("v{start}_{i}"),
                    &["A", "G"],
                )
                .with_samples(four_call_classes(8)),
            );
        }
        write_fixture(&dir, name, &fixture);
    }

    let plan = plan_glob(&dir, "*.bgen", &plan_options(2));
    assert_eq!(plan.rows_per_chrom("chr1"), 9);
    let source = BgenGenotypeSource::open(plan);

    let batch = source.next_batch("chr1", 2, 5).expect("a straddling batch");
    let ids: Vec<&str> = batch
        .rows
        .iter()
        .map(|r| r.metadata().id.as_str())
        .collect();
    assert_eq!(
        ids,
        vec![
            "chr1:120:A:G",
            "chr1:500:A:G",
            "chr1:510:A:G",
            "chr1:520:A:G",
            "chr1:900:A:G"
        ],
        "a batch must walk shard spans rather than stopping at a file boundary"
    );
}

#[test]
fn reading_past_the_end_of_a_chromosome_yields_an_empty_batch() {
    let dir = TempDir::new().unwrap();
    let fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"]).with_variant(
        FixtureVariant::new("chr1", 100, "v1", &["A", "G"]).with_samples(four_call_classes(8)),
    );
    write_fixture(&dir, "one.bgen", &fixture);
    let plan = plan_glob(&dir, "*.bgen", &plan_options(1000));
    let source = BgenGenotypeSource::open(plan);

    assert!(source.next_batch("chr1", 1, 10).unwrap().rows.is_empty());
    assert!(source.next_batch("chr9", 0, 10).unwrap().rows.is_empty());
}

// ---------------------------------------------------------------------------
// Sample identity
// ---------------------------------------------------------------------------

#[test]
fn a_shard_without_embedded_identifiers_needs_a_sample_file() {
    let dir = TempDir::new().unwrap();
    let fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"])
        .without_embedded_samples()
        .with_variant(
            FixtureVariant::new("chr1", 100, "v1", &["A", "G"]).with_samples(four_call_classes(8)),
        );
    write_fixture(&dir, "anon.bgen", &fixture);

    let err = BgenIngestPlan::build(
        &dir.path().join("*.bgen").to_string_lossy(),
        &plan_options(1000),
        &storage(),
    )
    .expect_err("a nameless cohort must be refused");
    assert!(err.to_string().contains("--bgen-sample"), "{err}");
}

#[test]
fn an_oxford_sample_file_supplies_the_cohort_when_the_shard_does_not() {
    let dir = TempDir::new().unwrap();
    let fixture = BgenFixture::new(&["ignored0", "ignored1", "ignored2", "ignored3"])
        .without_embedded_samples()
        .with_variant(
            FixtureVariant::new("chr1", 100, "v1", &["A", "G"]).with_samples(four_call_classes(8)),
        );
    write_fixture(&dir, "anon.bgen", &fixture);

    let sample_path = dir.path().join("cohort.sample");
    std::fs::write(
        &sample_path,
        "ID_1 ID_2 missing\n0 0 0\nfam0 alpha 0\nfam1 beta 0\nfam2 gamma 0\nfam3 delta 0\n",
    )
    .unwrap();

    let mut options = plan_options(1000);
    options.sample_file = Some(sample_path.to_string_lossy().into_owned());
    let plan = plan_glob(&dir, "*.bgen", &options);
    assert_eq!(
        plan.sample_ids(),
        &["alpha", "beta", "gamma", "delta"],
        "ID_2 is the identifier column"
    );
    assert_eq!(
        plan.sample_identity(),
        empiroar_bgen::report::SampleIdentitySource::SampleFile
    );
}

#[test]
fn a_sample_file_disagreeing_with_embedded_identifiers_is_refused() {
    let dir = TempDir::new().unwrap();
    let fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"]).with_variant(
        FixtureVariant::new("chr1", 100, "v1", &["A", "G"]).with_samples(four_call_classes(8)),
    );
    write_fixture(&dir, "cohort.bgen", &fixture);

    let sample_path = dir.path().join("wrong.sample");
    std::fs::write(
        &sample_path,
        "ID_1 ID_2 missing\n0 0 0\ns0 s0 0\ns1 sX 0\ns2 s2 0\ns3 s3 0\n",
    )
    .unwrap();

    let mut options = plan_options(1000);
    options.sample_file = Some(sample_path.to_string_lossy().into_owned());
    let err = BgenIngestPlan::build(
        &dir.path().join("*.bgen").to_string_lossy(),
        &options,
        &storage(),
    )
    .expect_err("a disagreement must be refused rather than resolved");
    assert!(err.to_string().contains("disagree"), "{err}");
}

// ---------------------------------------------------------------------------
// Cohort refusals, before anything is written
// ---------------------------------------------------------------------------

#[test]
fn shards_from_different_cohorts_are_refused() {
    let dir = TempDir::new().unwrap();
    for (name, samples, pos) in [
        ("a.bgen", vec!["s0", "s1", "s2", "s3"], 100u32),
        ("b.bgen", vec!["s0", "s1", "s2", "s9"], 500),
    ] {
        let fixture = BgenFixture::new(&samples).with_variant(
            FixtureVariant::new("chr1", pos, "v", &["A", "G"]).with_samples(four_call_classes(8)),
        );
        write_fixture(&dir, name, &fixture);
    }
    let err = BgenIngestPlan::build(
        &dir.path().join("*.bgen").to_string_lossy(),
        &plan_options(1000),
        &storage(),
    )
    .expect_err("a foreign cohort must be refused");
    assert!(
        err.to_string().contains("do not share a sample set"),
        "{err}"
    );
}

#[test]
fn shards_with_overlapping_positions_are_refused() {
    let dir = TempDir::new().unwrap();
    for (name, start) in [("a.bgen", 100u32), ("b.bgen", 110)] {
        let mut fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"]);
        for i in 0..3u32 {
            fixture = fixture.with_variant(
                FixtureVariant::new(
                    "chr1",
                    start + i * 10,
                    &format!("v{start}_{i}"),
                    &["A", "G"],
                )
                .with_samples(four_call_classes(8)),
            );
        }
        write_fixture(&dir, name, &fixture);
    }
    let err = BgenIngestPlan::build(
        &dir.path().join("*.bgen").to_string_lossy(),
        &plan_options(1000),
        &storage(),
    )
    .expect_err("overlapping shards must be refused");
    assert!(err.to_string().contains("overlap"), "{err}");
}

// ---------------------------------------------------------------------------
// The sidecar
// ---------------------------------------------------------------------------

/// A warm run must plan exactly what a cold run planned. A sidecar that produced
/// different ordinals would corrupt the dataset while looking faster.
#[test]
fn a_warm_sidecar_run_plans_exactly_what_the_cold_run_planned() {
    let dir = TempDir::new().unwrap();
    let mut fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"]);
    for i in 0..10u32 {
        fixture = fixture.with_variant(
            FixtureVariant::new("chr1", 100 + i * 10, &format!("v{i}"), &["A", "G"])
                .with_samples(four_call_classes(8)),
        );
    }
    let path = write_fixture(&dir, "cohort.bgen", &fixture);

    let mut options = plan_options(4);
    options.sidecar = SidecarPolicy::Auto;

    let cold = plan_glob(&dir, "*.bgen", &options);
    assert!(
        std::path::Path::new(&sidecar_uri_for(&path)).exists(),
        "Auto must write a sidecar"
    );
    let warm = plan_glob(&dir, "*.bgen", &options);

    assert_eq!(cold.rows_per_chrom("chr1"), warm.rows_per_chrom("chr1"));
    let cold_ids: Vec<String> = BgenGenotypeSource::open(cold)
        .next_batch("chr1", 0, 10)
        .unwrap()
        .rows
        .iter()
        .map(|r| r.metadata().id.clone())
        .collect();
    let warm_ids: Vec<String> = BgenGenotypeSource::open(warm)
        .next_batch("chr1", 0, 10)
        .unwrap()
        .rows
        .iter()
        .map(|r| r.metadata().id.clone())
        .collect();
    assert_eq!(cold_ids, warm_ids);
}

#[test]
fn a_sidecar_built_under_another_decode_policy_is_not_reused() {
    let dir = TempDir::new().unwrap();
    let fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"]).with_variant(
        FixtureVariant::new("chr1", 100, "v1", &["A", "G"]).with_samples(four_call_classes(8)),
    );
    let path = write_fixture(&dir, "cohort.bgen", &fixture);
    let handle = ShardHandle::local(&path).unwrap();
    let backend = LocalStorageBackend::new();

    let built = BgenShardIndex::build(&handle, 4, &decode_options()).unwrap();
    let sidecar = sidecar_uri_for(&path);
    built.store(&backend, &sidecar).unwrap();

    let other = probability(0.5);
    let loaded = BgenShardIndex::load(&backend, &sidecar, &handle, 4, &other).unwrap();
    assert!(
        loaded.is_none(),
        "a sidecar built under another policy must be rebuilt, not reused"
    );

    let same = BgenShardIndex::load(&backend, &sidecar, &handle, 4, &decode_options()).unwrap();
    assert!(same.is_some(), "the matching policy must reuse it");
}

#[test]
fn a_sidecar_built_at_another_stride_is_not_reused() {
    let dir = TempDir::new().unwrap();
    let fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"]).with_variant(
        FixtureVariant::new("chr1", 100, "v1", &["A", "G"]).with_samples(four_call_classes(8)),
    );
    let path = write_fixture(&dir, "cohort.bgen", &fixture);
    let handle = ShardHandle::local(&path).unwrap();
    let backend = LocalStorageBackend::new();

    let sidecar = sidecar_uri_for(&path);
    BgenShardIndex::build(&handle, 4, &decode_options())
        .unwrap()
        .store(&backend, &sidecar)
        .unwrap();

    assert!(
        BgenShardIndex::load(&backend, &sidecar, &handle, 8, &decode_options())
            .unwrap()
            .is_none()
    );
}

#[test]
fn sidecar_off_leaves_nothing_behind() {
    let dir = TempDir::new().unwrap();
    let fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"]).with_variant(
        FixtureVariant::new("chr1", 100, "v1", &["A", "G"]).with_samples(four_call_classes(8)),
    );
    let path = write_fixture(&dir, "cohort.bgen", &fixture);
    plan_glob(&dir, "*.bgen", &plan_options(1000));
    assert!(!std::path::Path::new(&sidecar_uri_for(&path)).exists());
}

// ---------------------------------------------------------------------------
// Truncation and corruption
// ---------------------------------------------------------------------------

/// A truncated shard must be an error, never a short read served as "no more
/// variants" — that is how a partial dataset gets committed as complete.
#[test]
fn a_truncated_shard_is_an_error_rather_than_a_short_chromosome() {
    let dir = TempDir::new().unwrap();
    let mut fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"]);
    for i in 0..5u32 {
        fixture = fixture.with_variant(
            FixtureVariant::new("chr1", 100 + i * 10, &format!("v{i}"), &["A", "G"])
                .with_samples(four_call_classes(8)),
        );
    }
    let bytes = fixture.build();
    let path = dir.path().join("truncated.bgen");
    std::fs::write(&path, &bytes[..bytes.len() - 20]).unwrap();

    let err = BgenIngestPlan::build(
        &dir.path().join("*.bgen").to_string_lossy(),
        &plan_options(1000),
        &storage(),
    )
    .expect_err("a truncated shard must be refused at plan time");
    let message = err.to_string();
    assert!(
        message.contains("ended") || message.contains("declares"),
        "{message}"
    );
}

// ---------------------------------------------------------------------------
// The hard-call rule
// ---------------------------------------------------------------------------

/// Plan `hard_calls` over a pattern that matches nothing, so the refusal is
/// shown to come before any file is listed or opened.
fn refusal(dir: &TempDir, hard_calls: Option<HardCallRule>) -> String {
    BgenIngestPlan::build(
        &dir.path().join("missing.bgen").to_string_lossy(),
        &BgenPlanOptions {
            decode: BgenDecodeOptions {
                hard_calls,
                ..BgenDecodeOptions::default()
            },
            ..plan_options(1000)
        },
        &storage(),
    )
    .expect_err("refused")
    .to_string()
}

/// A direct library caller cannot reach a decode with no rule: every BGEN
/// stores probabilities, so there is nothing to default to.
#[test]
fn a_plan_without_a_hard_call_rule_is_refused_before_anything_is_opened() {
    let dir = TempDir::new().unwrap();
    let pattern = dir.path().join("missing.bgen");
    let message = refusal(&dir, None);
    assert!(
        message.starts_with(&format!(
            "{} stores genotype probabilities, not hard calls. Choose how hard calls are made:",
            pattern.display()
        )),
        "{message}"
    );
    assert!(message.contains("--hard-calls probability"), "{message}");
    assert!(message.contains("--hard-calls dosage"), "{message}");
    assert!(!message.contains("--hard-calls file"), "{message}");
}

#[test]
fn a_plan_under_file_is_refused_because_a_bgen_stores_no_hard_calls() {
    let dir = TempDir::new().unwrap();
    let message = refusal(&dir, Some(HardCallRule::file(SourceField::Probabilities)));
    assert!(
        message.contains(
            "--hard-calls file cannot be used with {}: a BGEN file stores genotype \
             probabilities, not hard calls."
                .replace("{}", &dir.path().join("missing.bgen").to_string_lossy())
                .as_str()
        ),
        "{message}"
    );
}

/// A rule resolved against another format names the field it read there. The
/// BGEN decode reads only the probabilities, so recording that field would be
/// false provenance.
#[test]
fn a_rule_read_from_another_field_is_refused() {
    let dir = TempDir::new().unwrap();
    let gp = RuleSupport {
        file: Ok(SourceField::Gt),
        probability: Ok(SourceField::Gp),
        dosage: Ok(SourceField::Ds),
    };
    let from_gp = resolve_hard_call_rule(
        "cohort.vcf",
        None,
        &gp,
        Some(HardCallChoice::Probability {
            min_probability: 0.9,
        }),
    )
    .unwrap();
    let message = refusal(&dir, Some(from_gp));
    assert!(
        message.starts_with("hard-call rule probability (GP, min probability 0.9) cannot decode"),
        "{message}"
    );

    let merged = from_gp
        .merged_with(decode_options().hard_calls.unwrap())
        .expect("same choice");
    let message = refusal(&dir, Some(merged));
    assert!(message.contains("names no field to read"), "{message}");
}

/// The source states its own rule, which is how a concatenated cohort learns it.
#[test]
fn the_source_reports_the_rule_its_plan_decodes_by() {
    let dir = TempDir::new().unwrap();
    let fixture = BgenFixture::new(&["s0", "s1", "s2", "s3"]).with_variant(
        FixtureVariant::new("chr1", 100, "v1", &["A", "G"]).with_samples(four_call_classes(8)),
    );
    write_fixture(&dir, "cohort.bgen", &fixture);
    let options = BgenPlanOptions {
        decode: probability(0.7),
        ..plan_options(1000)
    };
    let source = BgenGenotypeSource::open(plan_glob(&dir, "*.bgen", &options));
    let rule = source.hard_calls().expect("a BGEN source states its rule");
    assert_eq!(
        rule.choice(),
        HardCallChoice::Probability {
            min_probability: 0.7
        }
    );
    assert_eq!(
        rule.read_field("cohort.bgen"),
        Ok(SourceField::Probabilities)
    );
}
