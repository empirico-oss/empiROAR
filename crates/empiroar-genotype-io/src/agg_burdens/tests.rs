//! Gene burden aggregation tests.
//!
//! Exercises the streaming read path (`plan_blocks` + id-allowlist row filter),
//! Tier A/B orientation decode correctness, cross-block folding, and the
//! partitioned roar output. Fixtures write a real roar dataset on disk, so
//! these live as crate-internal tests (they need only `pub(crate)` burden
//! internals plus the crate's own dataset-writing helpers).

use std::io;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, ListArray, StringArray};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use croaring::Bitmap;
use parquet::arrow::arrow_writer::ArrowWriter;
use tempfile::tempdir;

use empiroar_core::cancel::Cancelled;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::VariantOrientation;
use empiroar_storage::WriteMode;

use crate::agg_burdens::aggregator::BurdenAggregation;
use crate::agg_burdens::definition::BurdenDefinition;
use crate::agg_burdens::output::{admit_burden_output, BurdenTarget};
use crate::agg_burdens::{aggregate_gene_burdens, load_burden_definitions, process_gene_burdens};

use crate::cancel_isolation::CancelChild;
use crate::genetic_entity_repo::{BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository};
use crate::genotype_parquet_write::GenotypeShardWriteOptions;
use crate::parquet_utils::genotype_source::{
    GenotypeBatch, GenotypeBatchSource, ParquetSerializingSource, VariantMetadata,
};
use crate::parquet_utils::oriented_variant_row::OrientedVariantRow;
use crate::parquet_utils::{
    make_genotypes_schema, write_chrom_partitions_with_mappings, write_metadata_file_incremental,
    ChromosomeFileMapping, DatasetCodingMetadata,
};
use crate::synthetic_dataset::SyntheticRow;
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;

#[test]
fn cancelled_definition_task_is_not_treated_as_an_empty_mask_set() {
    let Some(cancel) = CancelChild::enter(
        "agg_burdens::tests::cancelled_definition_task_is_not_treated_as_an_empty_mask_set",
    ) else {
        return;
    };
    cancel.request();

    let err = load_burden_definitions(Path::new("missing.parquet"))
        .expect_err("cancelled definition load");

    assert_eq!(err.kind(), std::io::ErrorKind::Interrupted);
    assert!(empiroar_core::cancel::is_cancelled_message(
        &err.to_string()
    ));
}

#[test]
fn cancellation_before_burden_metadata_commit_omits_metadata() {
    let Some(_cancel) = CancelChild::enter(
        "agg_burdens::tests::cancellation_before_burden_metadata_commit_omits_metadata",
    ) else {
        return;
    };
    // The cancel lands once the part is written, so only the check before the
    // commit can stop the run.
    let cancelled_after_parts =
        || Arc::new(FaultyStorage::cancelling_after_write(".parquet")) as Arc<dyn StorageBackend>;

    let dir = tempdir().unwrap();
    let fresh = dir.path().join("fresh.roar");
    let err = target(&fresh, WriteMode::ErrorIfExists, cancelled_after_parts())
        .write(aggregation_over(&["chr1"]))
        .expect_err("cancelled before the commit");
    assert!(empiroar_core::cancel::is_cancelled_message(
        &err.to_string()
    ));
    assert!(err.downcast_ref::<Cancelled>().is_some(), "{err:?}");
    assert!(
        fresh.join("chrom=chr1/part-0.parquet").exists(),
        "the part was written"
    );
    assert!(!fresh.join("metadata.json").exists());
    empiroar_core::cancel::reset_cancel();

    let existing = dir.path().join("existing.roar");
    target(&existing, WriteMode::ErrorIfExists, local())
        .write(aggregation_over(&["chr1", "chr2"]))
        .unwrap();
    let before = snapshot(&existing);
    let err = target(&existing, WriteMode::Overwrite, cancelled_after_parts())
        .write(aggregation_over(&["chr1"]))
        .expect_err("cancelled before the commit");
    assert!(empiroar_core::cancel::is_cancelled_message(
        &err.to_string()
    ));
    assert!(err.downcast_ref::<Cancelled>().is_some(), "{err:?}");
    let after = snapshot(&existing);
    let new_parts: Vec<&String> = after
        .keys()
        .filter(|path| !before.contains_key(*path))
        .collect();
    assert_eq!(
        new_parts,
        ["chrom=chr1/part-1.parquet"],
        "the new part is left unreferenced"
    );
    assert!(
        before
            .iter()
            .all(|(path, bytes)| after.get(path) == Some(bytes)),
        "every byte of the previous dataset, metadata.json included, is unchanged"
    );
}

/// With the flag set before the read, the aggregation returns the
/// `Cancelled` itself, not an I/O-shaped or stringified error.
#[test]
fn a_cancelled_aggregation_fails_with_cancelled() {
    let Some(cancel) =
        CancelChild::enter("agg_burdens::tests::a_cancelled_aggregation_fails_with_cancelled")
    else {
        return;
    };
    let dir = tempdir().unwrap();
    let dataset = dir.path().join("dataset");
    let burden_file = dir.path().join("burdens.parquet");
    write_roar_dataset(
        &dataset,
        vec![tier_c("chr1:1000:A:T", 1000, vec![1], vec![], vec![])],
        false,
        false,
    );
    write_burden_file(&burden_file, &[("GENE1", &["chr1:1000:A:T"])]);
    let definitions = load_burden_definitions(&burden_file).unwrap();
    cancel.request();

    let err = aggregate_gene_burdens(dataset.to_str().unwrap(), &definitions, 5000)
        .err()
        .expect("a cancelled aggregation");

    assert!(err.downcast_ref::<Cancelled>().is_some(), "{err:?}");
}

const SAMPLE_COUNT: usize = 12;

/// A member variant to place in the fixture roar dataset.
struct FixtureVariant {
    id: String,
    pos: u32,
    hets: Vec<u32>,
    encoded_homs: Vec<u32>,
    missings: Vec<u32>,
    orientation: VariantOrientation,
}

impl FixtureVariant {
    fn to_genotype(&self) -> ETXRoaringGenotype {
        let mut hets = Bitmap::new();
        hets.add_many(&self.hets);
        let mut alt = Bitmap::new();
        alt.add_many(&self.encoded_homs);
        let mut miss = Bitmap::new();
        miss.add_many(&self.missings);
        ETXRoaringGenotype::from_bitmaps(self.id.clone(), hets, alt, miss, self.orientation)
    }
}

/// Minimal in-memory source for writing one chromosome of a fixture roar
/// dataset.
struct FixtureSource {
    chrom: String,
    sample_ids: Vec<String>,
    variants: Vec<FixtureVariant>,
}

impl GenotypeBatchSource for FixtureSource {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        let end = (start + count).min(self.variants.len());
        if chrom != self.chrom || start >= end {
            return Ok(GenotypeBatch::default());
        }
        let rows = self.variants[start..end]
            .iter()
            .map(|v| {
                let metadata = VariantMetadata {
                    chrom: chrom.to_string(),
                    pos: v.pos,
                    id: v.id.clone(),
                    ref_allele: "A".to_string(),
                    alt_allele: "T".to_string(),
                    info: Default::default(),
                };
                OrientedVariantRow::new(metadata, v.orientation, v.to_genotype())
            })
            .collect();
        Ok(GenotypeBatch::new(rows))
    }

    fn get_chromosomes(&self) -> Vec<String> {
        vec![self.chrom.clone()]
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        if chrom == self.chrom {
            self.variants.len()
        } else {
            0
        }
    }

    fn get_sample_ids(&self) -> Vec<String> {
        self.sample_ids.clone()
    }
}

fn sample_ids() -> Vec<String> {
    sample_ids_of(SAMPLE_COUNT)
}

fn sample_ids_of(count: usize) -> Vec<String> {
    (0..count).map(|i| format!("s{i}")).collect()
}

/// Write a fixture roar dataset (partitioned + metadata.json), each variant
/// under the chromosome its id names.
fn write_roar_dataset(
    dir: &Path,
    variants: Vec<FixtureVariant>,
    minor_allele_encoded: bool,
    reference_used: bool,
) {
    write_roar_dataset_of(
        dir,
        sample_ids(),
        variants,
        minor_allele_encoded,
        reference_used,
    );
}

fn write_roar_dataset_of(
    dir: &Path,
    sample_ids: Vec<String>,
    variants: Vec<FixtureVariant>,
    minor_allele_encoded: bool,
    reference_used: bool,
) {
    let mut by_chrom: BTreeMap<String, Vec<FixtureVariant>> = BTreeMap::new();
    for variant in variants {
        let chrom = variant.id.split(':').next().unwrap().to_owned();
        by_chrom.entry(chrom).or_default().push(variant);
    }
    let options = GenotypeShardWriteOptions {
        rows_per_batch: 1000,
        batches_per_file: 1,
        ..Default::default()
    };
    let base = dir.to_string_lossy().to_string();
    let mut mappings: Vec<ChromosomeFileMapping> = Vec::new();
    let mut rows_written = 0;
    for (chrom, variants) in by_chrom {
        let source = ParquetSerializingSource::new(FixtureSource {
            chrom: chrom.clone(),
            sample_ids: sample_ids.clone(),
            variants,
        });
        let result = write_chrom_partitions_with_mappings(
            &base,
            &chrom,
            0,
            make_genotypes_schema(),
            &source,
            &options,
        )
        .unwrap();
        rows_written += result.rows_written;
        mappings.extend(result.file_mappings);
    }
    write_metadata_file_incremental(
        &base,
        sample_ids,
        rows_written,
        "fixture",
        mappings,
        WriteMode::Overwrite,
        None,
        None,
        DatasetCodingMetadata::new(reference_used, minor_allele_encoded, None),
    )
    .unwrap();
}

/// Write a burden-definition parquet with the given masks.
///
/// Each `(gene, members)` entry becomes one burden row.
fn write_burden_file(path: &Path, masks: &[(&str, &[&str])]) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("gene", DataType::Utf8, false),
        Field::new("burden_id", DataType::Utf8, false),
        Field::new("transcript_id", DataType::Utf8, false),
        Field::new("freq", DataType::Float64, false),
        Field::new(
            "burden_positions_list",
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, false))),
            false,
        ),
    ]));

    let mut all_members: Vec<&str> = Vec::new();
    let mut offsets: Vec<i32> = vec![0];
    for (_, members) in masks {
        all_members.extend_from_slice(members);
        offsets.push(all_members.len() as i32);
    }
    let positions = ListArray::try_new(
        Arc::new(Field::new("item", DataType::Utf8, false)),
        OffsetBuffer::new(offsets.into()),
        Arc::new(StringArray::from(all_members)),
        None,
    )
    .unwrap();

    let genes: Vec<&str> = masks.iter().map(|(g, _)| *g).collect();
    let n = masks.len();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(genes)) as ArrayRef,
            Arc::new(StringArray::from(vec!["MASK"; n])) as ArrayRef,
            Arc::new(StringArray::from(vec!["TX"; n])) as ArrayRef,
            Arc::new(Float64Array::from(vec![0.01; n])) as ArrayRef,
            Arc::new(positions) as ArrayRef,
        ],
    )
    .unwrap();

    let file = std::fs::File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

/// Read every pseudo-variant back from an output roar dataset.
fn read_outputs(dir: &Path) -> Vec<ETXRoaringGenotype> {
    let repo = ParquetGenotypeRepository::new(dir).unwrap();
    let mut variants: Vec<ETXRoaringGenotype> = Vec::new();
    for batch in repo.stream_variants(0, None).unwrap() {
        variants.extend(batch.unwrap());
    }
    variants
}

/// Read the single pseudo-variant back from an output roar dataset.
fn read_single_output(dir: &Path) -> ETXRoaringGenotype {
    let mut variants = read_outputs(dir);
    assert_eq!(variants.len(), 1, "expected exactly one pseudo-variant");
    variants.pop().unwrap()
}

fn tier_c(id: &str, pos: u32, hets: Vec<u32>, alt: Vec<u32>, miss: Vec<u32>) -> FixtureVariant {
    FixtureVariant {
        id: id.to_string(),
        pos,
        hets,
        encoded_homs: alt,
        missings: miss,
        orientation: VariantOrientation::PROVISIONAL_PLINK,
    }
}

#[test]
fn tier_c_aggregation_round_trips_through_partitioned_output() {
    let dir = tempdir().unwrap();
    let dataset = dir.path().join("dataset");
    let output = dir.path().join("output");
    let burden_file = dir.path().join("burdens.parquet");

    write_roar_dataset(
        &dataset,
        vec![
            tier_c("chr1:1000:A:T", 1000, vec![1, 5, 9], vec![], vec![]),
            tier_c("chr1:2000:A:T", 2000, vec![], vec![2, 6, 10], vec![]),
            tier_c("chr1:3000:A:T", 3000, vec![], vec![], vec![3, 7, 11]),
        ],
        false,
        false,
    );
    write_burden_file(
        &burden_file,
        &[(
            "GENE1",
            &["chr1:1000:A:T", "chr1:2000:A:T", "chr1:3000:A:T"],
        )],
    );

    let summary = process_gene_burdens(
        dataset.to_str().unwrap(),
        burden_file.to_str().unwrap(),
        output.to_str().unwrap(),
        5000,
        WriteMode::Overwrite,
    )
    .unwrap();

    assert_eq!(summary.definitions_loaded, 1);
    assert_eq!(summary.burdens_written, 1);
    assert_eq!(summary.sample_count, SAMPLE_COUNT);

    let burden = read_single_output(&output);
    assert!(burden.variant_id.starts_with("gene:GENE1:MASK:TX:"));
    // OR of member hets / alt-homs.
    for s in [1u32, 5, 9] {
        assert!(burden.hets.contains(s), "het {s} missing");
    }
    for s in [2u32, 6, 10] {
        assert!(burden.encoded_homs.contains(s), "alt-hom {s} missing");
    }
    // AND of missings: no sample missing in all three members.
    assert!(burden.missings.is_empty(), "missings should be empty");
}

/// Carrier slots of a burden row; `overlap` counts samples in both slots.
#[derive(Debug, PartialEq, Eq)]
struct CarrierCounts {
    hets: u64,
    encoded_homs: u64,
    overlap: u64,
}

impl CarrierCounts {
    fn of(burden: &ETXRoaringGenotype) -> Self {
        Self {
            hets: burden.hets.cardinality(),
            encoded_homs: burden.encoded_homs.cardinality(),
            overlap: burden.hets.and_cardinality(&burden.encoded_homs),
        }
    }
}

/// `(SOLO, PAIR)` carrier counts over 50 samples, with SOLO = {A} and
/// PAIR = {A, B}. A: hets 0..17, hom-alt 17..33. B: hom-alt at 0..8, which are
/// het at A. Under minor-allele encoding B is a flipped row whose stored minor
/// homs 8..50 decode to that same hom-alt set.
fn solo_and_pair_counts(
    block_size: usize,
    minor_allele_encoded: bool,
) -> (CarrierCounts, CarrierCounts) {
    let dir = tempdir().unwrap();
    let dataset = dir.path().join("dataset");
    let output = dir.path().join("output");
    let burden_file = dir.path().join("burdens.parquet");

    let b = if minor_allele_encoded {
        FixtureVariant {
            id: "chr1:2000:A:T".to_string(),
            pos: 2000,
            hets: vec![],
            encoded_homs: (8..50).collect(),
            missings: vec![],
            orientation: VariantOrientation::from_parquet_columns(true, true),
        }
    } else {
        tier_c("chr1:2000:A:T", 2000, vec![], (0..8).collect(), vec![])
    };
    write_roar_dataset_of(
        &dataset,
        sample_ids_of(50),
        vec![
            tier_c(
                "chr1:1000:A:T",
                1000,
                (0..17).collect(),
                (17..33).collect(),
                vec![],
            ),
            b,
        ],
        minor_allele_encoded,
        false,
    );
    write_burden_file(
        &burden_file,
        &[
            ("SOLO", &["chr1:1000:A:T"]),
            ("PAIR", &["chr1:1000:A:T", "chr1:2000:A:T"]),
        ],
    );

    let expected_blocks = if block_size == 1 { 2 } else { 1 };
    assert_eq!(
        planned_block_count(&dataset, &["chr1:1000:A:T", "chr1:2000:A:T"], block_size),
        expected_blocks,
        "block_size {block_size}"
    );
    process_gene_burdens(
        dataset.to_str().unwrap(),
        burden_file.to_str().unwrap(),
        output.to_str().unwrap(),
        block_size,
        WriteMode::Overwrite,
    )
    .unwrap();

    let rows = read_outputs(&output);
    let counts = |gene: &str| {
        CarrierCounts::of(
            rows.iter()
                .find(|b| b.variant_id.starts_with(&format!("gene:{gene}:")))
                .unwrap(),
        )
    };
    (counts("SOLO"), counts("PAIR"))
}

fn planned_block_count(dataset: &Path, member_ids: &[&str], block_size: usize) -> usize {
    let repo = ParquetGenotypeRepository::new(dataset.to_str().unwrap()).unwrap();
    let ids = member_ids.iter().map(|id| id.to_string()).collect();
    let plan = VariantSelectionPlan::new(None, vec![], Some(ids));
    repo.plan_blocks(&BlockPlanRequest::new(block_size).with_selection_plan(&plan))
        .unwrap()
        .len()
}

#[test]
fn a_sample_het_at_one_member_and_hom_alt_at_another_is_hom_alt_in_the_burden() {
    // Block size 1 puts A and B in separate blocks, so their het and hom-alt
    // bits only meet in `BurdenAccumulator::merge`.
    for block_size in [5000, 1] {
        for minor_allele_encoded in [false, true] {
            let case =
                format!("block_size {block_size}, minor_allele_encoded {minor_allele_encoded}");
            let (solo, pair) = solo_and_pair_counts(block_size, minor_allele_encoded);
            assert_eq!(
                solo,
                CarrierCounts {
                    hets: 17,
                    encoded_homs: 16,
                    overlap: 0
                },
                "{case}"
            );
            // Acceptance numbers: n_alt_alleles 57, n_ref_alleles 43.
            assert_eq!(
                pair,
                CarrierCounts {
                    hets: 9,
                    encoded_homs: 24,
                    overlap: 0
                },
                "{case}"
            );
        }
    }
}

#[test]
fn burden_output_is_self_describing_as_gene_burden() {
    use empiroar_core::genetic_entity_type::GeneticEntityType;

    let dir = tempdir().unwrap();
    let dataset = dir.path().join("dataset");
    let output = dir.path().join("output");
    let burden_file = dir.path().join("burdens.parquet");

    write_roar_dataset(
        &dataset,
        vec![tier_c("chr1:1000:A:T", 1000, vec![1, 5, 9], vec![], vec![])],
        false,
        false,
    );
    write_burden_file(&burden_file, &[("GENE1", &["chr1:1000:A:T"])]);

    process_gene_burdens(
        dataset.to_str().unwrap(),
        burden_file.to_str().unwrap(),
        output.to_str().unwrap(),
        5000,
        WriteMode::Overwrite,
    )
    .unwrap();

    // The source variant dataset is Variant; the burden output is GeneBurden.
    let source_repo = ParquetGenotypeRepository::new(dataset.to_str().unwrap()).unwrap();
    assert_eq!(
        source_repo.metadata.genetic_entity_type,
        GeneticEntityType::Variant
    );

    let burden_repo = ParquetGenotypeRepository::new(output.to_str().unwrap()).unwrap();
    assert_eq!(
        burden_repo.metadata.genetic_entity_type,
        GeneticEntityType::GeneBurden,
        "burden output must be self-describing as GeneBurden"
    );
    assert_eq!(
        burden_repo.genetic_entity_type(),
        GeneticEntityType::GeneBurden,
        "trait accessor must surface the dataset entity type"
    );
}

#[test]
fn tier_b_swapped_rows_decode_to_alt_carriers() {
    // Tier B: reference-aligned dataset. A swapped row (encoded_allele_is_alt=false)
    // stores REF homozygotes in `encoded_homs`; after decode, ALT homs must be
    // the complement (non-carrier, non-missing) samples. The raw (undecoded) path
    // would mis-report samples {0,1} as ALT homs; the decoded path must not.
    let dir = tempdir().unwrap();
    let dataset = dir.path().join("dataset");
    let output_decoded = dir.path().join("output_decoded");
    let burden_file = dir.path().join("burdens.parquet");

    // Swapped variant: hets={4}, stored encoded_homs={0,1} are actually REF homs,
    // missings={11}. Non-missing samples not het and not stored-hom => true ALT homs.
    let swapped = FixtureVariant {
        id: "chr1:1000:A:T".to_string(),
        pos: 1000,
        hets: vec![4],
        encoded_homs: vec![0, 1],
        missings: vec![11],
        orientation: VariantOrientation::from_parquet_columns(false, false),
    };
    write_roar_dataset(&dataset, vec![swapped], false, true);
    write_burden_file(&burden_file, &[("GENE1", &["chr1:1000:A:T"])]);

    process_gene_burdens(
        dataset.to_str().unwrap(),
        burden_file.to_str().unwrap(),
        output_decoded.to_str().unwrap(),
        5000,
        WriteMode::Overwrite,
    )
    .unwrap();

    let burden = read_single_output(&output_decoded);

    // Het carriers are orientation-invariant.
    assert!(burden.hets.contains(4));
    // Stored "encoded_homs" {0,1} were REF homs -> must NOT be ALT-hom carriers.
    assert!(!burden.encoded_homs.contains(0), "sample 0 is REF hom");
    assert!(!burden.encoded_homs.contains(1), "sample 1 is REF hom");
    // Samples 2,3,5..10 (non-missing, non-het, non-stored-hom) are true ALT homs.
    for s in [2u32, 3, 5, 6, 7, 8, 9, 10] {
        assert!(
            burden.encoded_homs.contains(s),
            "sample {s} should be ALT hom"
        );
    }
    // Single-member burden: missings == the member's missings.
    assert!(burden.missings.contains(11));
}

#[test]
fn tier_a_flip_rows_decode_to_alt_carriers() {
    // Tier A: minor-encoded dataset (`minor_allele_encoded=true`). A flipped row
    // (`encoded_allele_flip=true`) stores full-cohort minor homozygotes in the
    // `encoded_homs` slot; decode must complement them to recover ALT homs.
    // The raw (undecoded) path would mis-report the stored minor homs {0,1} as
    // ALT-hom carriers.
    let dir = tempdir().unwrap();
    let dataset = dir.path().join("dataset");
    let output = dir.path().join("output");
    let burden_file = dir.path().join("burdens.parquet");

    // Flip row: hets={4}, stored encoded_homs={0,1} are minor homs,
    // missings={11}. After decode, ALT homs are the non-missing, non-het,
    // non-stored complement.
    let flipped = FixtureVariant {
        id: "chr1:1000:A:T".to_string(),
        pos: 1000,
        hets: vec![4],
        encoded_homs: vec![0, 1],
        missings: vec![11],
        orientation: VariantOrientation::from_parquet_columns(true, true),
    };
    write_roar_dataset(&dataset, vec![flipped], true, false);
    write_burden_file(&burden_file, &[("GENE1", &["chr1:1000:A:T"])]);

    process_gene_burdens(
        dataset.to_str().unwrap(),
        burden_file.to_str().unwrap(),
        output.to_str().unwrap(),
        5000,
        WriteMode::Overwrite,
    )
    .unwrap();

    let burden = read_single_output(&output);

    // Het carriers are orientation-invariant.
    assert!(burden.hets.contains(4));
    // Stored minor homs {0,1} must NOT be ALT-hom carriers after decode.
    assert!(!burden.encoded_homs.contains(0), "sample 0 is minor hom");
    assert!(!burden.encoded_homs.contains(1), "sample 1 is minor hom");
    // Non-missing, non-het, non-stored samples are the decoded ALT homs.
    for s in [2u32, 3, 5, 6, 7, 8, 9, 10] {
        assert!(
            burden.encoded_homs.contains(s),
            "sample {s} should be ALT hom after Tier-A decode"
        );
    }
    assert!(burden.missings.contains(11));
}

#[test]
fn burden_with_absent_member_is_still_emitted() {
    let dir = tempdir().unwrap();
    let dataset = dir.path().join("dataset");
    let output = dir.path().join("output");
    let burden_file = dir.path().join("burdens.parquet");

    write_roar_dataset(
        &dataset,
        vec![tier_c("chr1:1000:A:T", 1000, vec![1], vec![], vec![])],
        false,
        false,
    );
    // Second member does not exist in the dataset.
    write_burden_file(
        &burden_file,
        &[("GENE1", &["chr1:1000:A:T", "chr1:9999:A:T"])],
    );

    let summary = process_gene_burdens(
        dataset.to_str().unwrap(),
        burden_file.to_str().unwrap(),
        output.to_str().unwrap(),
        5000,
        WriteMode::Overwrite,
    )
    .unwrap();

    assert_eq!(summary.burdens_written, 1);
    let burden = read_single_output(&output);
    assert!(burden.hets.contains(1));
}

#[test]
fn load_burden_definitions_reads_all_columns() {
    let dir = tempdir().unwrap();
    let burden_file = dir.path().join("burdens.parquet");
    write_burden_file(
        &burden_file,
        &[("GENE1", &["chr1:1000:A:T", "chr1:2000:A:T"])],
    );

    let defs = load_burden_definitions(&burden_file).unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].gene, "GENE1");
    assert_eq!(defs[0].burden_id, "MASK");
    assert_eq!(defs[0].transcript_id, "TX");
    assert_eq!(defs[0].freq, 0.01);
    assert_eq!(defs[0].burden_positions.len(), 2);
}

#[test]
fn load_burden_definitions_empty_directory_errors() {
    let dir = tempdir().unwrap();
    let err = load_burden_definitions(dir.path()).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
}

#[test]
fn load_burden_definitions_glob_no_match_errors() {
    let dir = tempdir().unwrap();
    let pattern = dir.path().join("*.parquet");
    let err = load_burden_definitions(&pattern).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
}

#[test]
fn load_burden_definitions_invalid_glob_errors() {
    // An unclosed character class is an invalid glob pattern.
    let dir = tempdir().unwrap();
    let pattern = dir.path().join("[invalid");
    let err = load_burden_definitions(&pattern).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
}

#[test]
fn load_burden_definitions_fails_fast_on_unreadable_file() {
    // A directory load with one valid and one corrupt parquet must fail rather
    // than silently dropping the corrupt file's masks.
    let dir = tempdir().unwrap();
    let load_dir = dir.path().join("defs");
    std::fs::create_dir(&load_dir).unwrap();
    write_burden_file(
        &load_dir.join("good.parquet"),
        &[("GENE1", &["chr1:1:A:T"])],
    );
    std::fs::write(load_dir.join("bad.parquet"), b"not a parquet file").unwrap();

    let err = load_burden_definitions(&load_dir).unwrap_err();
    assert!(
        err.to_string().contains("bad.parquet"),
        "error should name the failing file: {err}"
    );
}

#[test]
fn aggregation_only_loads_member_variants() {
    // Dataset has 3 variants; the mask references only 1. The aggregation must
    // succeed loading just the member (id-allowlist row filter), and the other
    // variants must not appear in the aggregated output.
    let dir = tempdir().unwrap();
    let dataset = dir.path().join("dataset");

    write_roar_dataset(
        &dataset,
        vec![
            tier_c("chr1:1000:A:T", 1000, vec![1], vec![], vec![]),
            tier_c("chr1:2000:A:T", 2000, vec![2], vec![], vec![]),
            tier_c("chr1:3000:A:T", 3000, vec![3], vec![], vec![]),
        ],
        false,
        false,
    );

    let burden_file = dir.path().join("burdens.parquet");
    write_burden_file(&burden_file, &[("GENE1", &["chr1:2000:A:T"])]);
    let defs = load_burden_definitions(&burden_file).unwrap();

    let agg = aggregate_gene_burdens(dataset.to_str().unwrap(), &defs, 5000).unwrap();
    assert_eq!(agg.burdens.len(), 1);
    let burden = &agg.burdens[0];
    // Only the referenced member's carrier (sample 2) is present.
    assert!(burden.hets().contains(2));
    assert!(!burden.hets().contains(1));
    assert!(!burden.hets().contains(3));
    assert_eq!(burden.chrom(), "chr1");
    assert_eq!(burden.pos(), 2000);
}

#[test]
fn members_folded_across_multiple_blocks() {
    // Small block size forces members into separate decode blocks; the
    // streaming fold + merge must still combine them correctly.
    let dir = tempdir().unwrap();
    let dataset = dir.path().join("dataset");
    let burden_file = dir.path().join("burdens.parquet");

    write_roar_dataset(
        &dataset,
        vec![
            tier_c("chr1:1000:A:T", 1000, vec![1], vec![], vec![0, 2]),
            tier_c("chr1:2000:A:T", 2000, vec![5], vec![], vec![0, 3]),
            tier_c("chr1:3000:A:T", 3000, vec![9], vec![], vec![0, 4]),
        ],
        false,
        false,
    );
    write_burden_file(
        &burden_file,
        &[(
            "GENE1",
            &["chr1:1000:A:T", "chr1:2000:A:T", "chr1:3000:A:T"],
        )],
    );
    let defs = load_burden_definitions(&burden_file).unwrap();

    // block_size = 1 => one variant per block, exercising the merge path.
    let agg = aggregate_gene_burdens(dataset.to_str().unwrap(), &defs, 1).unwrap();
    assert_eq!(agg.burdens.len(), 1);
    let g = &agg.burdens[0];
    for s in [1u32, 5, 9] {
        assert!(
            g.hets().contains(s),
            "het {s} missing after cross-block fold"
        );
    }
    // AND of missings: only sample 0 is missing in all three members.
    assert!(g.missings().contains(0));
    assert!(!g.missings().contains(2));
    assert!(!g.missings().contains(3));
    assert!(!g.missings().contains(4));
}

#[test]
fn shared_member_contributes_to_multiple_burdens() {
    let dir = tempdir().unwrap();
    let dataset = dir.path().join("dataset");
    let burden_file = dir.path().join("burdens.parquet");

    write_roar_dataset(
        &dataset,
        vec![
            tier_c("chr1:1000:A:T", 1000, vec![1], vec![], vec![]),
            tier_c("chr1:2000:A:T", 2000, vec![2], vec![], vec![]),
        ],
        false,
        false,
    );

    // Two burdens sharing chr1:1000:A:T: GENE1 = {1000}; GENE2 = {1000, 2000}.
    write_burden_file(
        &burden_file,
        &[
            ("GENE1", &["chr1:1000:A:T"]),
            ("GENE2", &["chr1:1000:A:T", "chr1:2000:A:T"]),
        ],
    );

    let defs = load_burden_definitions(&burden_file).unwrap();
    let agg = aggregate_gene_burdens(dataset.to_str().unwrap(), &defs, 5000).unwrap();
    assert_eq!(agg.burdens.len(), 2);

    let gene1 = agg
        .burdens
        .iter()
        .find(|b| b.id().starts_with("gene:GENE1:"))
        .unwrap();
    let gene2 = agg
        .burdens
        .iter()
        .find(|b| b.id().starts_with("gene:GENE2:"))
        .unwrap();
    assert!(gene1.hets().contains(1));
    assert!(!gene1.hets().contains(2));
    assert!(gene2.hets().contains(1));
    assert!(gene2.hets().contains(2));
}

/// `(id, chrom, pos, hets, encoded_homs, missings)` of each aggregated row.
type RowSlots = (String, String, u32, Vec<u32>, Vec<u32>, Vec<u32>);

fn aggregated_rows(
    dataset: &Path,
    definitions: &[BurdenDefinition],
    block_size: usize,
) -> Vec<RowSlots> {
    aggregate_gene_burdens(dataset.to_str().unwrap(), definitions, block_size)
        .unwrap()
        .burdens
        .iter()
        .map(|row| {
            (
                row.id().to_owned(),
                row.chrom().to_owned(),
                row.pos(),
                row.hets().to_vec(),
                row.encoded_homs().to_vec(),
                row.missings().to_vec(),
            )
        })
        .collect()
}

/// Block size 1 gives each member its own block. Rayon may still fold several
/// blocks into one job's state, so this pins the result across block sizes
/// but does not guarantee `SparseAccumulators::merge` runs; the merge itself
/// is tested directly in `aggregator::tests`.
#[test]
fn per_member_blocks_aggregate_to_the_single_block_result() {
    let dir = tempdir().unwrap();
    let dataset = dir.path().join("dataset");
    let burden_file = dir.path().join("burdens.parquet");
    // Reference-aligned, so chr1:200 can be stored swapped: its stored homs are
    // REF homs and its ALT homs are the called rest, {2, 3}.
    let swapped = FixtureVariant {
        id: "chr1:200:A:T".to_string(),
        pos: 200,
        hets: vec![4],
        encoded_homs: vec![0, 1, 5, 6, 7, 8, 9, 10],
        missings: vec![11],
        orientation: VariantOrientation::from_parquet_columns(false, false),
    };
    write_roar_dataset(
        &dataset,
        vec![
            tier_c("chr1:100:A:T", 100, vec![1], vec![], vec![11]),
            swapped,
            tier_c("chr2:300:A:T", 300, vec![5], vec![], vec![10, 11]),
        ],
        false,
        true,
    );
    // chr1:200 is shared by SHARED and CROSS; CROSS also spans chr2 and names
    // a member the dataset lacks.
    write_burden_file(
        &burden_file,
        &[
            ("SHARED", &["chr1:100:A:T", "chr1:200:A:T"]),
            ("CROSS", &["chr2:300:A:T", "chr1:200:A:T", "chr1:999:A:T"]),
            ("CHR2", &["chr2:300:A:T"]),
        ],
    );
    let definitions = load_burden_definitions(&burden_file).unwrap();
    let repo = ParquetGenotypeRepository::new(dataset.to_str().unwrap()).unwrap();
    let members = ["chr1:100:A:T", "chr1:200:A:T", "chr2:300:A:T"].map(String::from);
    let plan = VariantSelectionPlan::new(None, vec![], Some(members.to_vec()));
    let blocks = repo
        .plan_blocks(&BlockPlanRequest::new(1).with_selection_plan(&plan))
        .unwrap();
    assert_eq!(
        blocks.len(),
        3,
        "block size 1 must give each member its own block"
    );

    let single_block = aggregated_rows(&dataset, &definitions, 5000);
    let per_member = aggregated_rows(&dataset, &definitions, 1);

    assert_eq!(per_member, single_block);
    let row = |gene: &str, chrom: &str, pos, hets: Vec<u32>, homs: Vec<u32>, missings: Vec<u32>| {
        (
            format!("gene:{gene}:MASK:TX:0.01"),
            chrom.to_owned(),
            pos,
            hets,
            homs,
            missings,
        )
    };
    assert_eq!(
        single_block,
        [
            row("SHARED", "chr1", 100, vec![1, 4], vec![2, 3], vec![11]),
            // Lowest-ordered member chromosome, minimum member position there.
            row("CROSS", "chr1", 200, vec![4, 5], vec![2, 3], vec![11]),
            row("CHR2", "chr2", 300, vec![5], vec![], vec![10, 11]),
        ]
    );
}

/// Two definitions with the same gene, mask, transcript and frequency name one
/// pseudo-variant id; the run is refused rather than storing two rows a reader
/// cannot tell apart.
#[test]
fn duplicate_burden_definitions_are_refused_and_create_no_dataset() {
    let dir = tempdir().unwrap();
    let dataset = dir.path().join("dataset");
    let output = dir.path().join("output");
    let burden_file = dir.path().join("burdens.parquet");
    write_roar_dataset(
        &dataset,
        vec![
            tier_c("chr1:100:A:T", 100, vec![1], vec![], vec![]),
            tier_c("chr1:200:A:T", 200, vec![2], vec![], vec![]),
        ],
        false,
        false,
    );
    write_burden_file(
        &burden_file,
        &[("GENE1", &["chr1:100:A:T"]), ("GENE1", &["chr1:200:A:T"])],
    );

    let error = process_gene_burdens(
        dataset.to_str().unwrap(),
        burden_file.to_str().unwrap(),
        output.to_str().unwrap(),
        5000,
        WriteMode::ErrorIfExists,
    )
    .expect_err("a repeated pseudo-variant id must be refused")
    .to_string();

    assert!(
        error.contains("more than one row has the id `gene:GENE1:MASK:TX:0.01`"),
        "{error}"
    );
    assert!(!output.exists());
}

// ---------------------------------------------------------------------------
// --write-mode
// ---------------------------------------------------------------------------

use crate::parquet_utils::chromosome_write_plan::test_storage::{FaultyStorage, StorageOp};
use crate::parquet_utils::read_existing_metadata;
use empiroar_storage::{LocalStorageBackend, StorageBackend};
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

fn local() -> Arc<dyn StorageBackend> {
    Arc::new(LocalStorageBackend::new())
}

fn target(output: &Path, mode: WriteMode, storage: Arc<dyn StorageBackend>) -> BurdenTarget {
    let admitted = admit_burden_output(output.to_str().unwrap(), mode).unwrap();
    BurdenTarget::survey(&admitted, storage).unwrap()
}

/// One burden per chromosome in `chromosomes`, each with sample 0 a carrier.
fn aggregation_over(chromosomes: &[&str]) -> BurdenAggregation {
    let burdens = chromosomes
        .iter()
        .map(|&chrom| {
            SyntheticRow::new(
                format!("gene:GENE_{chrom}:MASK:TX:0.01"),
                chrom.to_owned(),
                100,
                Bitmap::of(&[0]),
                Bitmap::new(),
                Bitmap::new(),
            )
            .unwrap()
        })
        .collect();
    BurdenAggregation {
        burdens,
        sample_ids: sample_ids(),
        sample_count: SAMPLE_COUNT,
    }
}

fn snapshot(root: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(root, &path, out);
            } else {
                let relative = path.strip_prefix(root).unwrap().to_string_lossy();
                out.insert(relative.into_owned(), std::fs::read(&path).unwrap());
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, root, &mut out);
    out
}

/// Every part file under `root` and every part `metadata.json` references,
/// as `chrom=<C>/part-<N>.parquet`.
fn parts_on_disk_and_referenced(root: &Path) -> (Vec<String>, Vec<String>) {
    let mut on_disk: Vec<String> = snapshot(root)
        .into_keys()
        .filter(|path| path.ends_with(".parquet"))
        .collect();
    on_disk.sort();
    let mut referenced: Vec<String> = read_existing_metadata(root.to_str().unwrap())
        .unwrap()
        .expect("metadata.json")
        .file_mappings
        .into_iter()
        .map(|m| m.file_path)
        .collect();
    referenced.sort();
    (on_disk, referenced)
}

/// The rerun names a dataset and a burden file that do not exist, so a
/// refusal of the output proves it was checked before any input was read.
#[test]
fn a_burden_rerun_under_error_if_exists_refuses_before_reading_and_changes_nothing() {
    let dir = tempdir().unwrap();
    let output = dir.path().join("burdens.roar");
    target(&output, WriteMode::ErrorIfExists, local())
        .write(aggregation_over(&["chr1"]))
        .unwrap();
    let before = snapshot(&output);

    let error = process_gene_burdens(
        "/missing/dataset.roar",
        "/missing/burdens.parquet",
        output.to_str().unwrap(),
        5000,
        WriteMode::ErrorIfExists,
    )
    .expect_err("an existing burden dataset must be refused")
    .to_string();

    assert!(
        error.contains("it already holds a burden dataset"),
        "{error}"
    );
    assert_eq!(snapshot(&output), before);
}

#[test]
fn append_skip_existing_is_refused_before_any_input_is_read() {
    let dir = tempdir().unwrap();
    let output = dir.path().join("burdens.roar");

    let error = process_gene_burdens(
        "/missing/dataset.roar",
        "/missing/burdens.parquet",
        output.to_str().unwrap(),
        5000,
        WriteMode::AppendSkipExisting,
    )
    .expect_err("a burden dataset has no unit to skip")
    .to_string();

    assert_eq!(
        error,
        "experimental burden: --write-mode append-skip-existing is not supported for a burden dataset; \
         supported: error-if-exists, overwrite"
    );
    assert!(!output.exists());
}

/// The chr2 parts of the first run are referenced by no catalog once the
/// second run commits, so they must be gone too.
#[test]
fn an_overwrite_with_fewer_chromosomes_leaves_no_unreferenced_part() {
    let dir = tempdir().unwrap();
    let output = dir.path().join("burdens.roar");
    target(&output, WriteMode::ErrorIfExists, local())
        .write(aggregation_over(&["chr1", "chr2", "chr3"]))
        .unwrap();

    let storage = Arc::new(FaultyStorage::counting());
    target(&output, WriteMode::Overwrite, storage.clone())
        .write(aggregation_over(&["chr1"]))
        .unwrap();

    let (on_disk, referenced) = parts_on_disk_and_referenced(&output);
    assert_eq!(on_disk, referenced);
    assert_eq!(referenced, ["chrom=chr1/part-1.parquet"]);
    for retired in ["chrom=chr2", "chrom=chr3"] {
        assert!(
            !output.join(retired).exists(),
            "{retired}: a retired chromosome's directory must go too, or the next survey lists it"
        );
    }
    // One root listing, then at most a plan and a cleanup per chromosome.
    assert_eq!(storage.listings.load(Ordering::Relaxed), 1 + 2 * 3);
    assert_eq!(storage.recursive_listings.load(Ordering::Relaxed), 0);
}

#[test]
fn an_overwrite_whose_commit_fails_leaves_the_previous_dataset_readable() {
    let dir = tempdir().unwrap();
    let output = dir.path().join("burdens.roar");
    target(&output, WriteMode::ErrorIfExists, local())
        .write(aggregation_over(&["chr1", "chr2"]))
        .unwrap();
    let metadata_before = std::fs::read(output.join("metadata.json")).unwrap();

    let failing = Arc::new(FaultyStorage::failing(
        StorageOp::WriteFile,
        "metadata.json",
    ));
    target(&output, WriteMode::Overwrite, failing)
        .write(aggregation_over(&["chr1"]))
        .expect_err("the injected commit failure must fail the run");

    assert_eq!(
        std::fs::read(output.join("metadata.json")).unwrap(),
        metadata_before
    );
    let (on_disk, referenced) = parts_on_disk_and_referenced(&output);
    assert!(referenced.iter().all(|part| on_disk.contains(part)));
    let repo = ParquetGenotypeRepository::new(output.to_str().unwrap()).unwrap();
    assert_eq!(repo.metadata.total_entity_count, 2);
}

/// A mask/dataset mismatch aggregates nothing. Under overwrite that must not
/// retire the previous dataset: nothing is written, committed or deleted.
#[test]
fn an_overwrite_that_aggregates_nothing_leaves_the_previous_dataset_unchanged() {
    let dir = tempdir().unwrap();
    let output = dir.path().join("burdens.roar");
    target(&output, WriteMode::ErrorIfExists, local())
        .write(aggregation_over(&["chr1", "chr2"]))
        .unwrap();
    let before = snapshot(&output);

    let error = target(&output, WriteMode::Overwrite, local())
        .write(aggregation_over(&[]))
        .expect_err("an empty aggregation is refused")
        .to_string();

    assert!(
        error.contains("no burden resolved a member variant; nothing was written"),
        "{error}"
    );
    assert_eq!(
        snapshot(&output),
        before,
        "no byte of the output may change"
    );
    let repo = ParquetGenotypeRepository::new(output.to_str().unwrap()).unwrap();
    assert_eq!(repo.metadata.total_entity_count, 2);
}

/// The same refusal on a fresh output: no burden, no dataset.
#[test]
fn an_aggregation_with_no_burdens_is_refused_and_creates_no_dataset() {
    let dir = tempdir().unwrap();
    let output = dir.path().join("burdens.roar");

    target(&output, WriteMode::ErrorIfExists, local())
        .write(aggregation_over(&[]))
        .expect_err("an empty aggregation is refused");

    assert!(!output.exists());
}

/// Parts with no catalog are what a run that failed before its commit leaves.
/// The refusal says so, and still names the recovery.
#[test]
fn uncommitted_parts_of_an_interrupted_run_are_refused_as_such() {
    let dir = tempdir().unwrap();
    let output = dir.path().join("burdens.roar");
    std::fs::create_dir_all(output.join("chrom=chr1")).unwrap();
    std::fs::write(output.join("chrom=chr1/part-0.parquet"), b"partial").unwrap();

    let admitted = admit_burden_output(output.to_str().unwrap(), WriteMode::ErrorIfExists).unwrap();
    let error = BurdenTarget::survey(&admitted, local())
        .err()
        .expect("uncommitted parts must be refused")
        .to_string();

    assert!(
        error.contains("the uncommitted parts of an earlier run that did not finish"),
        "{error}"
    );
    assert!(error.contains("Pass --write-mode overwrite"), "{error}");
}
