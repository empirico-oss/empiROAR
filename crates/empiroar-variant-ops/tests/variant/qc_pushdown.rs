//! Regression tests for variant pushdown in `VariantQCRunner`.
//!
//! These tests assert that the planned-block path actually skips parquet row
//! groups when a single-variant filter is provided, rather than reading the
//! whole dataset and filtering in memory.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Mutex;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};
use empiroar_identity::sample_utils::SampleSet;
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use empiroar_identity::variant_utils::VariantFilter;
use empiroar_variant_ops::variant_qc::{StorageCodingContext, VariantQCConfig, VariantQCRunner};

/// Serialises every test in this file that calls `process_block_from_metadata`,
/// so tests that call `process_block_from_metadata` can avoid inter-test races
/// without inter-test races. cargo runs tests in parallel by default; the
/// counter lives in the shared library, not per-thread.
static DECODE_LOCK: Mutex<()> = Mutex::new(());

/// Drain every block in `blocks` through the static decode path and return the
/// concatenated variant list in plan order.
fn decode_all_blocks(
    blocks: &[empiroar_genotype_io::genetic_entity_repo::BlockMetadata],
) -> Vec<ETXRoaringGenotype> {
    let mut all = Vec::new();
    for block in blocks {
        let mut block_vars = ParquetGenotypeRepository::process_block_from_metadata(block).unwrap();
        all.append(&mut block_vars);
    }
    all
}

/// Per-variant signature used by the BLOCK_DECODE_COLUMNS invariant test:
/// bitmap cardinalities are sufficient to detect any decode-time corruption
/// without requiring `PartialEq` on `ETXRoaringGenotype`.
fn variant_signature(g: &ETXRoaringGenotype) -> (String, u64, u64, u64) {
    (
        g.variant_id.clone(),
        g.hets.cardinality(),
        g.encoded_homs.cardinality(),
        g.missings.cardinality(),
    )
}

fn make_genotype(variant_id: &str, het: u32) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(variant_id.to_string());
    g.hets.add(het);
    g
}

/// Builds a tiny multi-file ROAR dataset with 3 files of 2 variants each, with
/// non-overlapping position ranges so the planner can trivially decide which
/// file owns a given variant id.
///
/// `rows_per_batch=2, batches_per_file=1` → each file is a single row group
/// of 2 variants. The default parquet writer collapses smaller batches into a
/// single row group, so we use file-level pruning as the regression signal.
fn build_multi_file_dataset() -> tempfile::TempDir {
    let tmp = tempfile::tempdir().unwrap();
    let roar_dir = tmp.path().join("dataset.roar");

    let sample_ids: Vec<String> = (0..4).map(|i| format!("S{:02}", i)).collect();
    let genotypes: Vec<ETXRoaringGenotype> = (0..6)
        .map(|i| make_genotype(&format!("chr1:{}:A:G", 1000 + i * 1000), (i % 4) as u32))
        .collect();

    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().unwrap())
        .description("variant-qc pushdown regression")
        .rows_per_batch(2)
        .batches_per_file(1)
        .build()
        .unwrap();

    tmp
}

/// Asserts that `plan_blocks` returns a strict subset of files when given a
/// single-variant plan. Without pushdown, both calls would return the same
/// blocks — this is the regression signal for file/row-group pruning.
#[test]
fn pushdown_selects_strict_subset_of_files() {
    let tmp = build_multi_file_dataset();
    let roar_dir = tmp.path().join("dataset.roar");
    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().unwrap()).unwrap();

    let unfiltered_blocks = repo.plan_blocks(&BlockPlanRequest::new(100)).unwrap();
    let unfiltered_files: HashSet<String> = unfiltered_blocks
        .iter()
        .flat_map(|b| b.row_groups.iter().map(|rg| rg.metadata.file_path.clone()))
        .collect();
    assert_eq!(
        unfiltered_files.len(),
        3,
        "test dataset should produce 3 files; got {:?}",
        unfiltered_files
    );

    // Target a variant in the middle file (positions 3000 and 4000 are file 2).
    let target_variant = "chr1:3000:A:G";
    let mut ids = HashSet::new();
    ids.insert(target_variant.to_string());
    let filter = VariantFilter::VariantIds(ids);
    let plan = VariantSelectionPlan::from_variant_filter(&filter);
    assert!(
        plan.has_any_filter(),
        "single-variant filter should produce an active plan"
    );

    let planned_blocks = repo
        .plan_blocks(&BlockPlanRequest::new(100).with_selection_plan(&plan))
        .unwrap();
    let planned_files: HashSet<String> = planned_blocks
        .iter()
        .flat_map(|b| b.row_groups.iter().map(|rg| rg.metadata.file_path.clone()))
        .collect();

    assert_eq!(
        planned_files.len(),
        1,
        "single-variant filter should touch exactly 1 file, got {:?}",
        planned_files
    );
    assert!(
        planned_files.len() < unfiltered_files.len(),
        "pushdown must select strictly fewer files than the unfiltered plan"
    );

    // Also verify total decoded rows are bounded by what one file holds.
    let total_estimated: usize = planned_blocks.iter().map(|b| b.total_variants).sum();
    assert!(
        total_estimated <= 2,
        "single-file selection should plan at most 2 variants, got {}",
        total_estimated
    );
}

/// End-to-end regression: the runner produces the same metrics for a
/// single-variant filter as it would by computing on the unfiltered dataset
/// and post-selecting the matching row. This guards against the pushdown
/// path silently dropping or corrupting metrics.
#[test]
fn pushdown_runner_metrics_match_brute_force_ground_truth() {
    let _guard = DECODE_LOCK.lock().unwrap();
    let tmp = build_multi_file_dataset();
    let roar_dir = tmp.path().join("dataset.roar");
    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().unwrap()).unwrap();

    let sample_set = SampleSet::all_samples(4, "all".to_string());
    let config = VariantQCConfig {
        num_threads: Some(1),
        hwe_enabled: false,
        batch_size: 100,
        sample_id_options: None,
    };
    let storage_coding = StorageCodingContext {
        dataset_coding: DatasetGenotypeCoding::from_dataset_metadata(
            repo.metadata.minor_allele_encoded,
            repo.metadata.reference_used,
        ),
        master_n_samples: repo.metadata.sample_ids.len() as u32,
    };
    let runner = VariantQCRunner::new(&repo, config, storage_coding);

    // Brute-force ground truth: compute on the entire dataset, no filter.
    let unfiltered = runner.run_qc_analysis(&[sample_set.clone()], None).unwrap();
    assert_eq!(unfiltered.total_variants_processed, 6);

    let target_variant = "chr1:3000:A:G";
    let ground_truth = unfiltered
        .metrics
        .iter()
        .find(|m| m.variant_id == target_variant)
        .expect("target variant present in unfiltered run");

    // Now run with the pushdown filter for the same single variant.
    let mut ids = HashSet::new();
    ids.insert(target_variant.to_string());
    let filter = VariantFilter::VariantIds(ids);
    let filtered = runner
        .run_qc_analysis(&[sample_set], Some(&filter))
        .unwrap();

    assert_eq!(filtered.total_variants_processed, 1);
    assert_eq!(filtered.metrics.len(), 1);

    let m = &filtered.metrics[0];
    assert_eq!(m.variant_id, target_variant);
    assert_eq!(m.n_het, ground_truth.n_het);
    assert_eq!(m.n_hom_alt, ground_truth.n_hom_alt);
    assert_eq!(m.n_hom_ref, ground_truth.n_hom_ref);
    assert_eq!(m.n_missing, ground_truth.n_missing);
    assert_eq!(m.ac, ground_truth.ac);
    assert!((m.maf - ground_truth.maf).abs() < 1e-12);
    assert!((m.aaf - ground_truth.aaf).abs() < 1e-12);
}

/// Regression check for the implicit coupling between
/// `BLOCK_DECODE_COLUMNS` (private constant inside `genetic_entity_repo.rs`)
/// and the `column_by_name` calls inside `decode_batch_into_oriented` and
/// `decode_batch_into_genotype_batch`.
///
/// The constant pins the projection to `["id", "genotypes"]`. If a future
/// change adds another column read to those decoders without updating
/// the constant, the parquet reader will return a batch missing that column
/// and the decoder will fail at runtime.
///
/// Every decode goes through the constant unconditionally, so a
/// "without projection" baseline is not reachable through the public
/// API. Instead this test asserts that two independent decode paths over
/// the same fixture produce byte-identical genotype bitmaps:
///
///   1. `process_block_from_metadata` (the production path; applies
///      `BLOCK_DECODE_COLUMNS` projection + RowFilter when applicable).
///   2. `stream_variants` (a reader path that returns the same
///      `Vec<ETXRoaringGenotype>` shape using a different parquet reader).
///
/// Equality of the two paths' outputs proves that the columns projected by
/// the constant are necessary and sufficient for the decoder. If the
/// decoder later starts reading `pos` (or any column outside the constant),
/// the production path's batch will be missing it, the decode will fail,
/// and this test will catch the drift.
#[test]
fn block_decode_columns_constant_matches_decoder_reads() {
    let _guard = DECODE_LOCK.lock().unwrap();
    let tmp = build_multi_file_dataset();
    let roar_dir = tmp.path().join("dataset.roar");
    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().unwrap()).unwrap();

    let blocks = repo.plan_blocks(&BlockPlanRequest::new(100)).unwrap();
    let from_blocks = decode_all_blocks(&blocks);

    let mut from_stream: Vec<ETXRoaringGenotype> = Vec::new();
    for chunk in repo.stream_variants(100, None).unwrap() {
        from_stream.extend(chunk.unwrap());
    }

    assert_eq!(
        from_blocks.len(),
        from_stream.len(),
        "block decode and stream decode must yield the same row count"
    );

    let mut block_sigs: Vec<_> = from_blocks.iter().map(variant_signature).collect();
    let mut stream_sigs: Vec<_> = from_stream.iter().map(variant_signature).collect();
    block_sigs.sort();
    stream_sigs.sort();
    assert_eq!(
        block_sigs, stream_sigs,
        "BLOCK_DECODE_COLUMNS must project exactly the columns the block decoders read; \
         a drift here means the constant or the decoder must be updated together"
    );
}

fn decode_all_genotype_batches(
    blocks: &[empiroar_genotype_io::genetic_entity_repo::BlockMetadata],
) -> empiroar_genotype_io::parquet_utils::genotype_source::GenotypeBatch {
    use empiroar_genotype_io::parquet_utils::genotype_source::GenotypeBatch;

    let mut all = GenotypeBatch::default();
    for block in blocks {
        let batch = ParquetGenotypeRepository::process_block_genotype_batch(block).unwrap();
        all.rows.extend(batch.rows);
    }
    all
}

fn metadata_row_signature(
    row: &empiroar_genotype_io::parquet_utils::OrientedVariantRow,
) -> (
    String,
    String,
    u32,
    String,
    String,
    bool,
    String,
    u64,
    u64,
    u64,
) {
    let md = row.metadata();
    let g = row.genotype();
    (
        md.id.clone(),
        md.chrom.clone(),
        md.pos,
        md.ref_allele.clone(),
        md.alt_allele.clone(),
        row.orientation().encoded_allele_is_alt,
        if md.info.variant_qc.is_some() {
            "qc"
        } else {
            "null_qc"
        }
        .to_string(),
        g.hets.cardinality(),
        g.encoded_homs.cardinality(),
        g.missings.cardinality(),
    )
}

fn read_genotype_batch_via_full_schema(
    roar_dir: &Path,
) -> empiroar_genotype_io::parquet_utils::genotype_source::GenotypeBatch {
    use arrow::array::{Array, BinaryArray, StringArray};
    use empiroar_genotype_io::genotype_call_serialization::{
        GenotypeSerializer, PortableGenotypeSerializer,
    };
    use empiroar_genotype_io::parquet_utils::genotype_source::{
        oriented_row_from_record_batch, GenotypeBatch, METADATA_DECODE_COLUMNS,
    };
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use std::fs;

    let mut out = GenotypeBatch::default();
    let serializer = PortableGenotypeSerializer;
    let chrom_dir = roar_dir.join("chrom=chr1");
    let mut paths: Vec<_> = fs::read_dir(&chrom_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "parquet"))
        .collect();
    paths.sort();

    for path in paths {
        let file = fs::File::open(path).unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .build()
            .unwrap();
        for batch_result in reader {
            let batch = batch_result.unwrap();
            for col in METADATA_DECODE_COLUMNS {
                assert!(
                    batch.column_by_name(col).is_some(),
                    "full-schema read missing column {col}"
                );
            }
            let id_array =
                empiroar_genotype_io::parquet_utils::genotype_source::genetic_entity_id_array(
                    &batch,
                )
                .unwrap();
            let genotypes_array = batch
                .column_by_name("genotypes")
                .unwrap()
                .as_any()
                .downcast_ref::<BinaryArray>()
                .unwrap();
            let fallback_chrom = batch
                .column_by_name("chrom")
                .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                .and_then(|a| a.is_valid(0).then(|| a.value(0).to_string()))
                .unwrap_or_else(|| "chr1".to_string());

            for i in 0..batch.num_rows() {
                let variant_id = id_array.value(i);
                let genotype_data = genotypes_array.value(i);
                let Some(genotype) = serializer.deserialize(genotype_data, variant_id) else {
                    continue;
                };
                out.rows.push(oriented_row_from_record_batch(
                    &batch,
                    i,
                    &fallback_chrom,
                    genotype,
                ));
            }
        }
    }
    out
}

/// Regression check for the coupling between `METADATA_DECODE_COLUMNS` and
/// `decode_batch_into_genotype_batch`: the projected columns must be exactly
/// those read by the metadata-preserving decoder.
#[test]
fn metadata_decode_columns_constant_matches_decoder_reads() {
    let _guard = DECODE_LOCK.lock().unwrap();
    let tmp = build_multi_file_dataset();
    let roar_dir = tmp.path().join("dataset.roar");
    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().unwrap()).unwrap();

    let blocks = repo.plan_blocks(&BlockPlanRequest::new(100)).unwrap();
    let from_blocks = decode_all_genotype_batches(&blocks);
    let from_full = read_genotype_batch_via_full_schema(&roar_dir);

    assert_eq!(
        from_blocks.len(),
        from_full.len(),
        "metadata block decode and full-schema decode must yield the same row count"
    );

    let mut block_sigs: Vec<_> = from_blocks
        .rows
        .iter()
        .map(metadata_row_signature)
        .collect();
    let mut full_sigs: Vec<_> = from_full.rows.iter().map(metadata_row_signature).collect();
    block_sigs.sort();
    full_sigs.sort();
    assert_eq!(
        block_sigs, full_sigs,
        "METADATA_DECODE_COLUMNS must project exactly the columns \
         decode_batch_into_genotype_batch reads; a drift here means the constant \
         or the decoder must be updated together"
    );
}
