//! Integration tests for the streaming IVW meta-analysis pipeline.
//!
//! These tests exercise the file-level contract of the inline observer:
//! end-to-end Parquet output, partition layout, schema, and pooled-effect
//! numerical correctness. The aggregator math is covered exhaustively in the
//! lib unit tests; here we validate the boundary between the observer and
//! disk.

use std::any::Any;
use std::collections::HashMap;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use arrow::array::{Float32Array, StringArray, UInt16Array, UInt32Array};
use croaring::Bitmap;
use ndarray::Array1;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::phenotype::PhenotypeBitmap;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockMetadata, GenericResult, GeneticEntityIterator, GenotypeRepository,
    ParquetGenotypeRepository,
};
use empiroar_gwas::block_observer::BlockObserver;
use empiroar_gwas::entities::{
    AssociationResult, BinaryContingencyTable, RegressionType, ResultStatus, VariantPhenotypePair,
};
use empiroar_gwas::meta::{
    CohortAdmission, CohortResolver, MetaBlockObserver, MetaSinkBuilder, IVW_FE_METHOD_DESCRIPTOR,
};
use empiroar_gwas::streaming_runner::StreamingGwasRunner;
use empiroar_gwas::vectorized_batch_processor::VectorizedBatchConfig;
use empiroar_identity::sample_utils::SampleSet;
use empiroar_repos::phenotype_repo::PhenotypeRepository;
use empiroar_storage::{LocalStorageBackend, StorageBackend};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use tempfile::{tempdir, TempDir};

/// Build a meta-analysis pipeline observer for the integration tests.
///
/// Provides matching staging and final-output directories under the supplied
/// `TempDir`. The returned `final_dir` is the partitioned-Parquet root the
/// tests read from after the run completes.
fn build_test_observer(
    work_dir: &TempDir,
    cohorts: &[String],
) -> (Arc<MetaBlockObserver>, PathBuf) {
    let staging = work_dir.path().join("staging");
    let final_dir = work_dir.path().join("final");
    std::fs::create_dir_all(&staging).unwrap();
    std::fs::create_dir_all(&final_dir).unwrap();
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let resolver = Arc::new(CohortResolver::new(cohorts.to_vec()));
    let sink = MetaSinkBuilder::new(
        staging.to_str().unwrap(),
        "test-run",
        "test-run",
        final_dir.to_str().unwrap(),
        storage,
        resolver,
    )
    .min_cohorts(2)
    // These rows carry a stored SE. The production MCC default of 5 and
    // the MAC default of 100 are separate contracts; this file pins schema,
    // pooling, and direction, so admission is off.
    .min_cohort_mcc(0)
    .cohort_admission(CohortAdmission::OFF)
    .build()
    .expect("build sink");
    let observer = Arc::new(MetaBlockObserver::start(sink).expect("start observer"));
    (observer, final_dir)
}

fn empty_table() -> BinaryContingencyTable {
    BinaryContingencyTable {
        n_alt_cases: 0,
        n_alt_controls: 0,
        n_ref_cases: 0,
        n_ref_controls: 0,
        n: 1000,
        n_cases: 100,
        n_controls: 900,
        n_alt_alleles: 500,
        n_ref_alleles: 1500,
        min_cell_count: 10,
        n_gt_missing: 0,
    }
}

fn make_ar(
    sample_set: &str,
    phenotype: &str,
    variant_id: &str,
    beta: Option<f32>,
    se: Option<f32>,
) -> AssociationResult {
    let chrom = empiroar_core::chromosome::from_variant_id(variant_id)
        .map(|c| c.into_owned())
        .unwrap_or_else(|| "unknown".to_string());
    let position = empiroar_core::variant_id::extract_position(variant_id).unwrap_or(0);
    AssociationResult {
        variant_phenotype_pair: VariantPhenotypePair {
            variant_id: variant_id.to_string(),
            phenotype_id: Arc::from(phenotype),
        },
        sample_set_id: Arc::from(sample_set),
        chromosome: Arc::from(chrom),
        position,
        p_value: 0.5,
        score_p_value: None,
        firth_p_value: None,
        spa_p_value: None,
        fe_p_value: None,
        error_details: None,
        error_kind: None,
        result_status: ResultStatus::Ok,
        score_beta: None,
        firth_beta: None,
        score_odds_ratio: None,
        firth_odds_ratio: None,
        contingency_odds_ratio: None,
        beta,
        standard_error: se,
        chi_square: None,
        score_statistic: None,
        score_variance: None,
        regression_type: RegressionType::ScoreTest,
        table: empty_table(),
        forced_firth: None,
        forced_firth_attempted: None,
        genotype_recoded: None,
        reoriented: false,
        alleles: {
            let alt = variant_id.rsplit(':').next().unwrap_or("G");
            let reference = variant_id.split(':').nth(2).unwrap_or("A");
            Some(Arc::new(
                empiroar_core::variant_alleles::VariantAlleles::new(
                    Arc::from(reference),
                    Arc::from(alt),
                ),
            ))
        },
        fisher_route: None,
    }
}

/// Read a partitioned meta-output directory into a single `RecordBatch`.
///
/// Physical part files do not contain the partition columns
/// (`phenotype_id`, `chrom`): they are encoded only in the
/// Hive-style directory path (`.../phenotype_id=<P>/chrom=<C>/*.parquet`). This
/// helper reconstructs those columns from the path and re-inserts them at their
/// logical positions (index 1 = `phenotype_id`, index 2 = `chrom`, per
/// `meta_results_schema()`), so the assertions below can index the full logical
/// schema exactly as a real Hive reader would surface it.
fn read_parquet_dir(dir: &Path) -> arrow::record_batch::RecordBatch {
    use arrow::array::ArrayRef;
    use arrow::datatypes::{DataType, Field, Schema};

    let entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir {:?}: {}", dir, e))
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "parquet"))
        .collect();
    assert!(!entries.is_empty(), "no parquet files under {:?}", dir);

    let mut all_batches = Vec::new();
    for path in &entries {
        let file = std::fs::File::open(path).unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .build()
            .unwrap();
        for batch in reader {
            all_batches.push(batch.unwrap());
        }
    }
    assert!(!all_batches.is_empty(), "no batches in {:?}", dir);
    let physical = arrow::compute::concat_batches(&all_batches[0].schema(), &all_batches).unwrap();

    // Reconstruct partition values from the directory path (Hive inference).
    let (phenotype_id, chrom) = partition_values_from_path(dir);
    let n = physical.num_rows();
    let phenotype_arr: ArrayRef = Arc::new(StringArray::from(vec![phenotype_id.as_str(); n]));
    let chrom_arr: ArrayRef = Arc::new(StringArray::from(vec![chrom.as_str(); n]));

    // Insert phenotype_id at logical index 1 and chrom at logical index 2,
    // keeping every other physical column in its original relative order.
    let mut fields: Vec<Field> = Vec::with_capacity(physical.num_columns() + 2);
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(physical.num_columns() + 2);
    // index 0: genetic_entity_id (first physical column)
    fields.push(physical.schema().field(0).clone());
    columns.push(physical.column(0).clone());
    // index 1, 2: reconstructed partition columns
    fields.push(Field::new("phenotype_id", DataType::Utf8, false));
    columns.push(phenotype_arr);
    fields.push(Field::new("chrom", DataType::Utf8, false));
    columns.push(chrom_arr);
    // remaining physical columns (position onward)
    for i in 1..physical.num_columns() {
        fields.push(physical.schema().field(i).clone());
        columns.push(physical.column(i).clone());
    }

    arrow::record_batch::RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

/// Extract `(phenotype_id, chrom)` from a `.../phenotype_id=<P>/chrom=<C>` path.
fn partition_values_from_path(dir: &Path) -> (String, String) {
    let mut phenotype_id = None;
    let mut chrom = None;
    for comp in dir.components() {
        let seg = comp.as_os_str().to_string_lossy();
        if let Some(v) = seg.strip_prefix("phenotype_id=") {
            phenotype_id = Some(v.to_string());
        } else if let Some(v) = seg.strip_prefix("chrom=") {
            chrom = Some(v.to_string());
        }
    }
    (
        phenotype_id.unwrap_or_else(|| panic!("no phenotype_id= segment in {:?}", dir)),
        chrom.unwrap_or_else(|| panic!("no chrom= segment in {:?}", dir)),
    )
}

#[test]
fn meta_pipeline_writes_partitioned_parquet_with_expected_schema() {
    let dir = tempdir().unwrap();
    let cohorts = vec!["pop1".to_string(), "pop2".to_string()];
    let (observer, final_dir) = build_test_observer(&dir, &cohorts);

    // Two cohorts × two phenotypes × one chromosome.
    observer
        .on_results(&[
            make_ar("pop1", "phe1", "chr1:100:A:G", Some(0.10), Some(0.05)),
            make_ar("pop1", "phe2", "chr1:100:A:G", Some(0.20), Some(0.05)),
        ])
        .unwrap();
    observer
        .on_results(&[
            make_ar("pop2", "phe1", "chr1:100:A:G", Some(0.15), Some(0.05)),
            make_ar("pop2", "phe2", "chr1:100:A:G", Some(0.25), Some(0.05)),
        ])
        .unwrap();
    observer.on_block_complete(0).unwrap();
    observer.on_chrom_complete("chr1").unwrap();
    observer.on_run_complete().unwrap();

    // Partition layout: phenotype_id=*/chrom=*
    for phen in &["phe1", "phe2"] {
        let part_dir = final_dir
            .join(format!("phenotype_id={}", phen))
            .join("chrom=chr1");
        let batch = read_parquet_dir(&part_dir);
        assert_eq!(
            batch.num_rows(),
            1,
            "partition {} has wrong row count",
            phen
        );

        // Schema (column count + a sampled name). Column indices follow
        // `meta_results_schema()` in src/meta/result_record.rs.
        assert_eq!(batch.num_columns(), 23);
        let schema = batch.schema();
        let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(names[0], "genetic_entity_id");
        assert_eq!(names[1], "phenotype_id");
        assert_eq!(names[4], "meta_method");
        assert_eq!(names[5], "meta_beta");
        assert_eq!(names[7], "meta_z");
        assert_eq!(names[11], "n_studies");
        assert_eq!(names[12], "direction");

        let phenotype_id_arr = batch
            .column(1)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(phenotype_id_arr.value(0), *phen);

        let meta_method = batch
            .column(4)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(meta_method.value(0), IVW_FE_METHOD_DESCRIPTOR.method_id);

        let n_studies = batch
            .column(11)
            .as_any()
            .downcast_ref::<UInt16Array>()
            .unwrap();
        assert_eq!(n_studies.value(0), 2);

        let direction = batch
            .column(12)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(direction.value(0), "++");
    }
}

#[test]
fn meta_pipeline_drops_variants_with_only_one_cohort_at_default_min() {
    let dir = tempdir().unwrap();
    let cohorts = vec!["pop1".to_string(), "pop2".to_string()];
    let (observer, final_dir) = build_test_observer(&dir, &cohorts);

    // Variant 1: present in both cohorts; should emit.
    // Variant 2: present in pop1 only; should be filtered.
    observer
        .on_results(&[
            make_ar("pop1", "phe", "chr1:100:A:G", Some(0.1), Some(0.05)),
            make_ar("pop1", "phe", "chr1:200:A:G", Some(0.2), Some(0.05)),
        ])
        .unwrap();
    observer
        .on_results(&[make_ar(
            "pop2",
            "phe",
            "chr1:100:A:G",
            Some(0.15),
            Some(0.05),
        )])
        .unwrap();
    observer.on_block_complete(0).unwrap();
    observer.on_run_complete().unwrap();

    let batch = read_parquet_dir(&final_dir.join("phenotype_id=phe").join("chrom=chr1"));
    assert_eq!(batch.num_rows(), 1);

    let variant_id = batch
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(variant_id.value(0), "chr1:100:A:G");
}

#[test]
fn meta_pipeline_partitions_by_chromosome() {
    let dir = tempdir().unwrap();
    let cohorts = vec!["pop1".to_string(), "pop2".to_string()];
    let (observer, final_dir) = build_test_observer(&dir, &cohorts);

    observer
        .on_results(&[
            make_ar("pop1", "phe", "chr1:1:A:G", Some(0.1), Some(0.05)),
            make_ar("pop1", "phe", "chr2:1:A:G", Some(0.2), Some(0.05)),
        ])
        .unwrap();
    observer
        .on_results(&[
            make_ar("pop2", "phe", "chr1:1:A:G", Some(0.15), Some(0.05)),
            make_ar("pop2", "phe", "chr2:1:A:G", Some(0.25), Some(0.05)),
        ])
        .unwrap();
    observer.on_block_complete(0).unwrap();
    observer.on_run_complete().unwrap();

    for chrom in &["chr1", "chr2"] {
        let part = final_dir
            .join("phenotype_id=phe")
            .join(format!("chrom={}", chrom));
        let batch = read_parquet_dir(&part);
        assert_eq!(batch.num_rows(), 1, "{} partition", chrom);
    }
}

#[test]
fn meta_pipeline_n_studies_reflects_usable_contributions_only() {
    let dir = tempdir().unwrap();
    let cohorts = vec!["pop1".to_string(), "pop2".to_string(), "pop3".to_string()];
    let (observer, final_dir) = build_test_observer(&dir, &cohorts);

    // pop1: usable. pop2: NaN beta (classify declines it). pop3: usable.
    observer
        .on_results(&[
            make_ar("pop1", "phe", "chr1:1:A:G", Some(0.1), Some(0.05)),
            make_ar("pop2", "phe", "chr1:1:A:G", Some(f32::NAN), Some(0.05)),
            make_ar("pop3", "phe", "chr1:1:A:G", Some(0.2), Some(0.05)),
        ])
        .unwrap();
    observer.on_block_complete(0).unwrap();
    observer.on_run_complete().unwrap();

    let batch = read_parquet_dir(&final_dir.join("phenotype_id=phe").join("chrom=chr1"));
    assert_eq!(batch.num_rows(), 1);

    let n_studies = batch
        .column(11)
        .as_any()
        .downcast_ref::<UInt16Array>()
        .unwrap();
    assert_eq!(n_studies.value(0), 2);

    let direction = batch
        .column(12)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(direction.value(0), "+?+");

    let cohorts_included = batch
        .column(13)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(cohorts_included.value(0), "pop1,pop3");
}

#[test]
fn meta_pipeline_aggregate_counts_match_cohort_sums() {
    let dir = tempdir().unwrap();
    let cohorts = vec!["pop1".to_string(), "pop2".to_string()];
    let (observer, final_dir) = build_test_observer(&dir, &cohorts);

    observer
        .on_results(&[
            make_ar("pop1", "phe", "chr1:1:A:G", Some(0.1), Some(0.05)),
            make_ar("pop2", "phe", "chr1:1:A:G", Some(0.2), Some(0.05)),
        ])
        .unwrap();
    observer.on_block_complete(0).unwrap();
    observer.on_run_complete().unwrap();

    let batch = read_parquet_dir(&final_dir.join("phenotype_id=phe").join("chrom=chr1"));

    let n_samples_total = batch
        .column(18)
        .as_any()
        .downcast_ref::<UInt32Array>()
        .unwrap();
    // Each contribution carries n=1000 in the empty_table fixture; two cohorts -> 2000.
    assert_eq!(n_samples_total.value(0), 2000);

    let n_alt_total = batch
        .column(21)
        .as_any()
        .downcast_ref::<UInt32Array>()
        .unwrap();
    // n_alt_alleles per cohort = 500; total = 1000.
    assert_eq!(n_alt_total.value(0), 1000);
}

// The aggregator-contract and observer failure cases live in in-crate unit
// tests (`src/meta/aggregator.rs`, `src/meta/inline_observer.rs`) so they
// exercise the crate-private descriptor constructor and sink wiring without
// forcing those internals onto the public API.

// ---- Streaming inline-meta / ALT-orientation consistency ------------------
//
// The ALT-centric BT emit re-orientation folds the ALT reorientation into
// `finalize_with_fisher_fallback`, which runs at both `StreamingGwasRunner`
// finalize seams. Both the inline meta pipeline and any other `BlockObserver`
// consume rows via the *same* `notify_observers_results` call. This test
// proves those two consumers see the identical reoriented row: an alt-major
// variant fed through two cohorts must produce an inline-meta `direction`
// string whose per-cohort signs match the ALT-oriented per-cohort `beta`
// values a second observer captures from that same call.
//
// Note: `StreamingGwasRunner::with_result_capture()` collects results via a
// *separate* in-memory path (`process_blocks_for_sample_set` fed straight
// into `all_results`) that does not call `notify_observers_results`, so it
// cannot be used here to read back the same rows the meta observer sees; a
// second `BlockObserver` is used instead to capture rows from the identical
// fan-out call.

const META_STREAM_SAMPLE_COUNT: usize = 60;

/// Single alt-major variant (`chr1:400:T:C`): 30 alt-hom + 20 het + 10
/// ref-hom over 60 samples (alt=80, ref=40 alleles), shared by both cohorts
/// so each cohort's emitted row is independently re-oriented to ALT.
///
/// Written as a real ROAR so the planned-block decode supplies the stored
/// T/C alleles; inline meta drops rows without a stored effect allele.
fn meta_stream_alt_major_repo(dir: &Path, sample_ids: &[String]) -> ParquetGenotypeRepository {
    let mut variant = ETXRoaringGenotype::new("chr1:400:T:C".to_string());
    for i in 0..30 {
        variant.encoded_homs.add(i);
    }
    for i in 30..50 {
        variant.hets.add(i);
    }
    let roar = dir.join("alt_major.roar");
    ParquetGenotypeRepository::build_dataset(&[variant], sample_ids.to_vec())
        .output_path(roar.to_str().unwrap())
        .description("meta stream alt-major fixture")
        .rows_per_batch(1)
        .batches_per_file(1)
        .threads(1)
        .build()
        .expect("write alt-major roar");
    ParquetGenotypeRepository::new(&roar).expect("open alt-major roar")
}

/// One control heterozygote (`chr1:401:A:G` at sample 30). With 15 cases in
/// 60 samples the row effective MAC is 1 and the expected min cell
/// is 0.25, so both live Firth ceilings (MAC 100, EMCC 3) are breached.
#[derive(Debug, Clone)]
struct MetaStreamRareCarrierGenotypeRepo {
    variant: ETXRoaringGenotype,
}

impl MetaStreamRareCarrierGenotypeRepo {
    fn new() -> Self {
        let mut variant = ETXRoaringGenotype::new("chr1:401:A:G".to_string());
        variant.hets.add(30);
        Self { variant }
    }
}

impl GenotypeRepository for MetaStreamRareCarrierGenotypeRepo {
    fn plan_blocks(
        &self,
        _request: &empiroar_genotype_io::genetic_entity_repo::BlockPlanRequest<'_>,
    ) -> GenericResult<Vec<BlockMetadata>> {
        Ok(Vec::new())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn get_by_variant_id(&self, variant_id: &str) -> GenericResult<Option<ETXRoaringGenotype>> {
        Ok((self.variant.variant_id == variant_id).then(|| self.variant.clone()))
    }

    fn get_by_variant_ids(
        &self,
        variant_ids: &[String],
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        let rows = if variant_ids.contains(&self.variant.variant_id) {
            vec![self.variant.clone()]
        } else {
            Vec::new()
        };
        Ok(Box::new(std::iter::once(Ok(rows))))
    }

    fn stream_by_position(
        &self,
        _chromosome: &str,
        _start_pos: u64,
        _end_pos: u64,
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        Ok(Box::new(std::iter::once(Ok(vec![self.variant.clone()]))))
    }

    fn stream_variants(
        &self,
        _chunk_size: usize,
        _sample_filter: Option<&[String]>,
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        Ok(Box::new(std::iter::once(Ok(vec![self.variant.clone()]))))
    }
}

/// Binary phenotype shared by both cohorts: cases at indices 0..15 (all
/// within the alt-hom block), giving both cohorts a non-trivial, same-signed
/// effect so the meta `direction` string is deterministic ("++" or "--").
#[derive(Debug, Clone)]
struct MetaStreamPhenotypeRepo {
    sample_ids: Vec<String>,
    phenotypes: Vec<PhenotypeBitmap>,
}

impl MetaStreamPhenotypeRepo {
    fn new(sample_ids: Vec<String>) -> Self {
        let mut cases = Bitmap::new();
        for i in 0..15 {
            cases.add(i as u32);
        }
        let phenotypes = vec![PhenotypeBitmap {
            id: "PHE1".to_string(),
            cases,
            missing: Bitmap::new(),
        }];
        Self {
            sample_ids,
            phenotypes,
        }
    }
}

impl PhenotypeRepository for MetaStreamPhenotypeRepo {
    fn get_binary_phenotypes(&self) -> Result<Vec<PhenotypeBitmap>, Box<dyn Error>> {
        Ok(self.phenotypes.clone())
    }

    fn get_binary_phenotypes_by_ids(
        &self,
        ids: &[String],
    ) -> Result<Vec<PhenotypeBitmap>, Box<dyn Error>> {
        Ok(self
            .phenotypes
            .iter()
            .filter(|p| ids.contains(&p.id))
            .cloned()
            .collect())
    }

    fn get_original_sample_ids(&self) -> &[String] {
        &self.sample_ids
    }

    fn get_quantitative_phenotypes(
        &self,
        _phenotype_ids: &[String],
    ) -> Result<HashMap<String, (Array1<f64>, Vec<bool>)>, Box<dyn Error>> {
        Ok(HashMap::new())
    }

    fn supports_quantitative_traits(&self) -> bool {
        false
    }

    fn detect_trait_types(
        &self,
        ids: &[String],
    ) -> Result<HashMap<String, empiroar_repos::phenotype_repo::PhenotypeType>, Box<dyn Error>>
    {
        let mut out = HashMap::new();
        for id in ids {
            out.insert(
                id.clone(),
                empiroar_repos::phenotype_repo::PhenotypeType::Binary,
            );
        }
        Ok(out)
    }
}

/// Every public field and the Firth Fisher fallback are set here, so a changed
/// default cannot move this fixture. The SPA Fisher fallback has no public
/// setter and stays at its default; SPA is off here.
fn meta_stream_config() -> VectorizedBatchConfig {
    let mut config = VectorizedBatchConfig::default();
    config.batch_size = 64;
    config.set_min_cell_count_threshold(0);
    config.set_fet_sparse_fallback(
        empiroar_gwas::run::defaults::GWAS_FET_MAX_MAC,
        empiroar_gwas::run::defaults::GWAS_FET_MAX_EMCC,
    );
    config.enable_firth_fallback = true;
    config.firth_pvalue_threshold = 0.05;
    config.firth_sparse_mac_threshold = 50;
    config.concurrent_batches = 1;
    config.consistent_test_type_across_sample_sets = false;
    config.consistent_test_type_mcc_threshold = 5;
    config.consistent_test_type_mac_threshold = 100;
    config.consistent_test_type_p_threshold = 0.005;
    config.min_qt_samples = 10;
    config.fe_score_row_mode = empiroar_gwas::FeScoreRowMode::Off;
    config.spa_enabled = false;
    config.covariate_preflight_auto_remediate = false;
    config.spa_z_threshold = 1.959_963_984_540_054;
    config.spa_pthresh = 0.05;
    config.min_effective_mac_filter = None;
    config.max_effective_mac_filter = None;
    config.common_carrier_threshold = 1000;
    config
}

/// Observer that captures every row it receives via `on_results`, mirroring
/// exactly the rows the meta observer sees from the same fan-out call.
#[derive(Default)]
struct CapturingBlockObserver {
    captured: Mutex<Vec<AssociationResult>>,
}

impl BlockObserver for CapturingBlockObserver {
    fn on_results(&self, results: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
        self.captured.lock().unwrap().extend_from_slice(results);
        Ok(())
    }

    fn on_block_complete(&self, _block_id: u64) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn on_chrom_complete(&self, _chrom: &str) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn on_run_complete(&self) -> Result<(), Box<dyn Error>> {
        Ok(())
    }
}

/// Feeds one alt-major variant through two cohorts sharing the same case
/// pattern, with both a `MetaBlockObserver` and a `CapturingBlockObserver`
/// registered on the runner. Asserts that the inline-meta `direction`/
/// `meta_beta` sign agrees with the ALT-oriented per-cohort `beta` values the
/// capturing observer records from the same `notify_observers_results` calls
/// -- proving both consumers read the identical reoriented row.
#[test]
fn streaming_inline_meta_direction_matches_alt_oriented_cohort_betas() {
    let sample_ids: Vec<String> = (0..META_STREAM_SAMPLE_COUNT)
        .map(|i| format!("s{:03}", i))
        .collect();
    let phenotype_repo = Box::new(MetaStreamPhenotypeRepo::new(sample_ids.clone()));

    let cohorts = vec!["cohortA".to_string(), "cohortB".to_string()];
    let work_dir = tempdir().expect("work dir");
    let genotype_repo = Arc::new(meta_stream_alt_major_repo(work_dir.path(), &sample_ids));
    let staging = work_dir.path().join("staging");
    let final_dir = work_dir.path().join("final");
    std::fs::create_dir_all(&staging).unwrap();
    std::fs::create_dir_all(&final_dir).unwrap();
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let resolver = Arc::new(CohortResolver::new(cohorts.clone()));
    let sink = MetaSinkBuilder::new(
        staging.to_str().unwrap(),
        "meta-stream-test",
        "meta-stream-test",
        final_dir.to_str().unwrap(),
        storage,
        resolver,
    )
    .min_cohorts(2)
    // Cases sit entirely in the alt-hom block, so one 2x2 cell is zero.
    // The default gate of 5 would drop both cohorts before this direction
    // pin can run. The gate itself is covered in the sink unit tests.
    .min_cohort_mcc(0)
    .cohort_admission(CohortAdmission::OFF)
    .build()
    .expect("build meta sink");
    let meta_observer = Arc::new(MetaBlockObserver::start(sink).expect("start observer"));
    let capture_observer = Arc::new(CapturingBlockObserver::default());

    let sample_sets: Vec<SampleSet> = cohorts
        .iter()
        .map(|id| SampleSet::all_samples(META_STREAM_SAMPLE_COUNT as u32, id.clone()))
        .collect();

    // The fixture is saturated. Disable the Firth sample bounds so this pin
    // still reaches the pooled ALT-oriented row it is named for.
    let mut config = meta_stream_config();
    config.set_fet_sparse_fallback(0, 0.0);
    let mut runner =
        StreamingGwasRunner::new(genotype_repo, phenotype_repo, sample_ids, config, false)
            .expect("runner")
            .with_sample_sets(sample_sets);
    runner.add_block_observer(meta_observer.clone());
    runner.add_block_observer(capture_observer.clone());

    runner.run().expect("run");

    let results = capture_observer.captured.lock().unwrap().clone();
    assert_eq!(
        results.len(),
        2,
        "expected exactly one row per cohort for the single alt-major variant"
    );

    let mut beta_by_cohort: HashMap<String, f32> = HashMap::new();
    for row in &results {
        let beta = row.beta.expect("ALT-oriented beta must be present");
        assert!(
            beta.is_finite() && beta.abs() > 1e-6,
            "cohort {} should have a non-trivial ALT-oriented effect: beta={beta}",
            row.sample_set_id
        );
        beta_by_cohort.insert(row.sample_set_id.to_string(), beta);
    }
    assert_eq!(beta_by_cohort.len(), 2, "both cohorts must report a beta");

    let beta_a = beta_by_cohort["cohortA"];
    let beta_b = beta_by_cohort["cohortB"];
    assert_eq!(
        beta_a.signum(),
        beta_b.signum(),
        "both cohorts share the same alt-major genotype and case pattern, so \
         their ALT-oriented betas must agree in sign: cohortA={beta_a:.6} cohortB={beta_b:.6}"
    );
    assert!(
        beta_a > 0.0,
        "every case carries two ALT copies, so the ALT-oriented beta is positive: {beta_a:.6}"
    );

    let batch = read_parquet_dir(&final_dir.join("phenotype_id=PHE1").join("chrom=chr1"));
    assert_eq!(batch.num_rows(), 1, "expected a single pooled meta row");

    let direction = batch
        .column(12)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .value(0);
    let meta_beta = batch
        .column(5)
        .as_any()
        .downcast_ref::<Float32Array>()
        .unwrap()
        .value(0);

    assert_eq!(
        direction, "++",
        "inline meta direction must reflect the ALT-oriented sign shared by both \
         cohorts: direction={direction} cohortA={beta_a:.6} cohortB={beta_b:.6}"
    );
    assert_eq!(
        meta_beta.signum(),
        beta_a.signum(),
        "pooled meta_beta sign must match the ALT-oriented per-cohort beta sign: \
         meta_beta={meta_beta:.6} cohortA={beta_a:.6}"
    );
}

/// One control heterozygote under the live Firth ceilings. MAC 1 and expected
/// min cell 0.25 both breach MAC 100 and EMCC 3, so both cohorts emit Fisher with a
/// zero contingency odds ratio. Inline meta counts them and writes no pooled
/// row.
#[test]
fn saturated_fisher_cohorts_are_counted_and_not_pooled_by_inline_meta() {
    let sample_ids: Vec<String> = (0..META_STREAM_SAMPLE_COUNT)
        .map(|i| format!("s{:03}", i))
        .collect();
    let genotype_repo = std::sync::Arc::new(MetaStreamRareCarrierGenotypeRepo::new());
    let phenotype_repo = Box::new(MetaStreamPhenotypeRepo::new(sample_ids.clone()));
    let cohorts = vec!["cohortA".to_string(), "cohortB".to_string()];
    let work_dir = tempdir().expect("work dir");
    let final_dir = work_dir.path().join("final");
    std::fs::create_dir_all(work_dir.path().join("staging")).unwrap();
    std::fs::create_dir_all(&final_dir).unwrap();
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let sink = MetaSinkBuilder::new(
        work_dir.path().join("staging").to_str().unwrap(),
        "meta-stream-test",
        "meta-stream-test",
        final_dir.to_str().unwrap(),
        storage,
        Arc::new(CohortResolver::new(cohorts.clone())),
    )
    .min_cohorts(2)
    .min_cohort_mcc(0)
    .cohort_admission(CohortAdmission::OFF)
    .build()
    .expect("build meta sink");
    let capture_observer = Arc::new(CapturingBlockObserver::default());
    let sample_sets: Vec<SampleSet> = cohorts
        .iter()
        .map(|id| SampleSet::all_samples(META_STREAM_SAMPLE_COUNT as u32, id.clone()))
        .collect();
    // The one-carrier score p is not below 0.05. Open the Firth gate so this
    // pin measures the live ceilings, not the p threshold.
    let mut config = meta_stream_config();
    config.firth_pvalue_threshold = 1.0;
    let mut runner =
        StreamingGwasRunner::new(genotype_repo, phenotype_repo, sample_ids, config, false)
            .expect("runner")
            .with_sample_sets(sample_sets);
    runner.add_block_observer(Arc::new(
        MetaBlockObserver::start(sink).expect("start observer"),
    ));
    runner.add_block_observer(capture_observer.clone());
    runner.run().expect("run");

    let results = capture_observer.captured.lock().unwrap().clone();
    assert_eq!(results.len(), 2);
    for row in &results {
        assert_eq!(row.regression_type, RegressionType::FisherExact);
        assert_eq!(row.table.n_alt_alleles, 1);
        assert!(
            row.error_details
                .as_deref()
                .is_some_and(|details| details.contains("firth skipped")),
            "live ceilings must replace Firth, got {:?}",
            row.error_details
        );
        assert_eq!(row.contingency_odds_ratio, Some(0.0));
        let beta = row.beta.expect("contingency log-odds");
        assert!(beta.is_infinite() && beta.is_sign_negative());
        assert_eq!(row.result_status, ResultStatus::OkWithCaveat);
    }
    assert!(
        !final_dir
            .join("phenotype_id=PHE1")
            .join("chrom=chr1")
            .exists(),
        "saturated Fisher cohorts must not produce a pooled meta row"
    );
}
