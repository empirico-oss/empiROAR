//! Writer-path parquet and run-metadata oracle for the default Fisher routes.
//!
//! `fisher_written_oracle` stores a prebuilt row and does not write a sidecar.
//! A default run's failed Firth fit is in the crate-internal
//! `streaming_runner::failed_fit_written_oracle`: no data drives that failure
//! end to end.

use std::fs;
use std::path::{Path, PathBuf};

use arrow::array::{Array, Float64Array, StringArray, UInt32Array};
use arrow::record_batch::RecordBatch;
use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::phenotype::CaseCountGate;
use empiroar_core::phenotype::QuantitativeSampleFloor;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_gwas::binary_correction::BinaryCorrection;
use empiroar_gwas::run::defaults::{
    GWAS_FET_MAX_EMCC, GWAS_FET_MAX_MAC, GWAS_FIRTH_SPARSE_MAC_THRESHOLD, GWAS_FIRTH_THRESHOLD,
    GWAS_MIN_CELL_COUNT, GWAS_SAMPLE_ID_COLUMN,
};
use empiroar_gwas::run::{execute_gwas_analysis, GwasConfig, PhenotypeSlicing, VariantQcCliPolicy};
use empiroar_gwas::vectorized_batch_processor::FeScoreRowMode;
use empiroar_gwas::{GwasOutputSchema, PhenotypePlan, RegressionType};
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_runtime::run_metadata::RunId;
use empiroar_storage::WriteMode;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use polars::prelude::{Column, DataFrame, ParquetWriter};

const N_SAMPLES: u32 = 1000;
const N_CASES: u32 = 30;
const CEILING_MAC: u32 = 100;
const FEW_CALLED: u32 = 8;
const PHENOTYPE_ID: &str = "ceiling";
const SPARSE_VARIANT: &str = "chr1:100:A:G";
const FEW_VARIANT: &str = "chr1:200:A:C";
const RUN_ID: &str = "fet-route-written-oracle";

fn range_bitmap(start: u32, end: u32) -> Bitmap {
    let mut bitmap = Bitmap::new();
    bitmap.add_range(start..end);
    bitmap
}

fn sparse_ceiling_genotype() -> ETXRoaringGenotype {
    let mut genotype = ETXRoaringGenotype::new(SPARSE_VARIANT.to_string());
    // 59 case ALT alleles and 41 control ALT alleles. One case stays
    // heterozygous: a zero case-reference cell fails the score test before
    // the Firth skip. 100 control heterozygotes score at p = 0.064, above
    // the default Firth gate of 0.05, and stay ScoreTest.
    genotype.encoded_homs = range_bitmap(0, N_CASES - 1);
    genotype.hets = range_bitmap(N_CASES - 1, N_CASES).or(&range_bitmap(N_CASES, N_CASES + 41));
    genotype
}

fn few_samples_genotype() -> ETXRoaringGenotype {
    let mut genotype = ETXRoaringGenotype::new(FEW_VARIANT.to_string());
    genotype.hets = range_bitmap(0, 4).or(&range_bitmap(N_CASES, N_CASES + 4));
    genotype.missings = range_bitmap(4, N_CASES).or(&range_bitmap(N_CASES + 4, N_SAMPLES));
    genotype
}

fn write_dataset(dir: &Path, sample_ids: &[String]) -> PathBuf {
    let genotypes = [sparse_ceiling_genotype(), few_samples_genotype()];
    let path = dir.join("dataset.roar");
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids.to_vec())
        .output_path(path.to_str().expect("utf8"))
        .description("inclusive Fisher ceiling and few-samples routes")
        .rows_per_batch(2)
        .batches_per_file(1)
        .threads(1)
        .build()
        .expect("build fixture dataset");
    path
}

fn write_phenotypes(dir: &Path, sample_ids: &[String]) -> PathBuf {
    let values: Vec<f64> = (0..N_SAMPLES)
        .map(|index| if index < N_CASES { 1.0 } else { 0.0 })
        .collect();
    let mut frame = DataFrame::new_infer_height(vec![
        Column::new(GWAS_SAMPLE_ID_COLUMN.into(), sample_ids.to_vec()),
        Column::new(PHENOTYPE_ID.into(), values),
    ])
    .expect("phenotype frame");
    let path = dir.join("phenotypes.parquet");
    let file = fs::File::create(&path).expect("create phenotype parquet");
    ParquetWriter::new(file)
        .finish(&mut frame)
        .expect("write phenotype parquet");
    path
}

fn gwas_config(dir: &Path, roar: &Path, pheno: &Path) -> GwasConfig {
    GwasConfig {
        genetic_data_path: roar.to_str().expect("utf8").to_string(),
        phenotype_data_path: pheno.to_str().expect("utf8").to_string(),
        covariate_data_path: None,
        output_path: dir.join("out").to_str().expect("utf8").to_string(),
        num_threads: 1,
        phenotype_plan: PhenotypePlan::from_requested(Some(vec![PHENOTYPE_ID.to_string()])),
        block_size: 2,
        phenotype_slicing: PhenotypeSlicing::OnePass,
        variant_list: None,
        variant_list_sources: Vec::new(),
        loco_root_config: empiroar_gwas::loco_offset_repo::LocoRootConfig::default(),
        firth_threshold: GWAS_FIRTH_THRESHOLD,
        firth_sparse_mac_threshold: GWAS_FIRTH_SPARSE_MAC_THRESHOLD,
        sample_set_config_file: None,
        cli_sample_sets: Vec::new(),
        min_cell_count_threshold: GWAS_MIN_CELL_COUNT,
        chromosomes: vec!["chr1".to_string()],
        regional_analyses: Vec::new(),
        covariate_list: None,
        trait_type: Some("binary".to_string()),
        write_mode: WriteMode::Overwrite,
        annotations: RunAnnotations {
            run_id: Some(RunId::parse(RUN_ID).expect("run id")),
            ..RunAnnotations::default()
        },
        working_dir: dir.join("staging").to_str().expect("utf8").to_string(),
        consistent_test_type_across_sample_sets: false,
        consistent_test_type_mcc_threshold: 5,
        consistent_test_type_mac_threshold: 100,
        consistent_test_type_p_threshold: 0.0,
        consistent_test_type_trigger_mcc: 25,
        fe_score_row_mode: FeScoreRowMode::Off,
        binary_correction: BinaryCorrection::Firth,
        covariate_preflight_auto_remediate: false,
        allow_missing_covariates: false,
        allow_missing_loco_offsets: false,
        spa_pthresh: 0.0,
        spa_z_threshold: 0.0,
        fet_max_mac: GWAS_FET_MAX_MAC,
        fet_max_emcc: GWAS_FET_MAX_EMCC,
        min_effective_mac_filter: None,
        max_effective_mac_filter: None,
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
        sample_id_column: GWAS_SAMPLE_ID_COLUMN.to_string(),
        variant_qc_cli_policy: VariantQcCliPolicy::default(),
        num_compaction_workers: None,
        meta_output_dir: None,
        meta_method: String::new(),
        meta_min_cohorts: 0,
        meta_min_cohort_mcc: 5,
        meta_cohort_admission: empiroar_gwas::meta::CohortAdmission::new(0, 100),
        meta_regression_types: empiroar_gwas::meta::RegressionAllowlist::DEFAULT,
        meta_require_all_cohorts: false,
        meta_compaction_workers: 1,
        conditioning_covariates: Vec::new(),
        return_results_in_memory: false,
        output_schema: GwasOutputSchema::all(),
        prefetch_depth: 1,
        prefetch_read_concurrency: 0,
        case_count_gate: CaseCountGate::off(),
        quantitative_sample_floor: QuantitativeSampleFloor::default_floor(),
        common_carrier_threshold: 1000,
    }
}

fn result_parquet(root: &Path) -> Vec<PathBuf> {
    let mut stack = vec![root.to_path_buf()];
    let mut leaves = Vec::new();
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let relative = path.strip_prefix(root).unwrap_or(&path);
            let excluded = relative.components().any(|component| {
                component.as_os_str() == "metadata" || component.as_os_str() == "logs"
            });
            if path
                .extension()
                .is_some_and(|extension| extension == "parquet")
                && !excluded
            {
                leaves.push(path);
            }
        }
    }
    leaves.sort();
    leaves
}

fn read_batches(paths: &[PathBuf]) -> Vec<RecordBatch> {
    paths
        .iter()
        .flat_map(|path| {
            let file =
                fs::File::open(path).unwrap_or_else(|err| panic!("open {}: {err}", path.display()));
            ParquetRecordBatchReaderBuilder::try_new(file)
                .expect("parquet reader")
                .build()
                .expect("parquet batches")
                .map(|batch| batch.expect("batch"))
                .collect::<Vec<_>>()
        })
        .collect()
}

struct WrittenRow {
    regression_type: String,
    error_kind: Option<String>,
    error_details: Option<String>,
    p_value: Option<f64>,
    n_samples: u32,
    n_cases: u32,
    n_alt_alleles: u32,
}

fn string_at(batch: &RecordBatch, name: &str, row: usize) -> Option<String> {
    let array = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("column {name}"))
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap_or_else(|| panic!("{name} is not utf8"));
    (!array.is_null(row)).then(|| array.value(row).to_string())
}

fn u32_at(batch: &RecordBatch, name: &str, row: usize) -> u32 {
    let array = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("column {name}"))
        .as_any()
        .downcast_ref::<UInt32Array>()
        .unwrap_or_else(|| panic!("{name} is not u32"));
    assert!(!array.is_null(row), "{name} is null");
    array.value(row)
}

fn f64_at(batch: &RecordBatch, name: &str, row: usize) -> Option<f64> {
    let array = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("column {name}"))
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap_or_else(|| panic!("{name} is not f64"));
    (!array.is_null(row)).then(|| array.value(row))
}

fn written_rows(batches: &[RecordBatch]) -> std::collections::BTreeMap<String, WrittenRow> {
    let mut rows = std::collections::BTreeMap::new();
    for batch in batches {
        for index in 0..batch.num_rows() {
            let variant_id =
                string_at(batch, "genetic_entity_id", index).expect("genetic_entity_id");
            let previous = rows.insert(
                variant_id.clone(),
                WrittenRow {
                    regression_type: string_at(batch, "regression_type", index)
                        .expect("regression_type"),
                    error_kind: string_at(batch, "error_kind", index),
                    error_details: string_at(batch, "error_details", index),
                    p_value: f64_at(batch, "p_value", index),
                    n_samples: u32_at(batch, "n_samples", index),
                    n_cases: u32_at(batch, "n_cases", index),
                    n_alt_alleles: u32_at(batch, "n_alt_alleles", index),
                },
            );
            assert!(previous.is_none(), "duplicate variant {variant_id}");
        }
    }
    rows
}

fn read_sidecar(output: &Path) -> serde_json::Value {
    let path = output
        .join("metadata")
        .join(format!("gwas_run__{RUN_ID}.jsonl"));
    let bytes = fs::read(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    serde_json::from_slice(&bytes).expect("sidecar json")
}

#[test]
fn written_default_ceilings_and_few_samples_take_fisher() {
    let temp = tempfile::tempdir().expect("tempdir");
    let sample_ids: Vec<String> = (0..N_SAMPLES).map(|index| format!("s{index}")).collect();
    let roar = write_dataset(temp.path(), &sample_ids);
    let pheno = write_phenotypes(temp.path(), &sample_ids);
    let config = gwas_config(temp.path(), &roar, &pheno);
    let captured = execute_gwas_analysis(config.clone()).expect("gwas");
    assert!(
        captured.is_none(),
        "persisted run returns no in-memory rows"
    );

    let output = Path::new(&config.output_path);
    let leaves = result_parquet(output);
    assert!(!leaves.is_empty(), "writer must emit a result parquet");
    let rows = written_rows(&read_batches(&leaves));
    assert_eq!(
        rows.keys().cloned().collect::<Vec<_>>(),
        vec![SPARSE_VARIANT.to_string(), FEW_VARIANT.to_string()]
    );

    let sparse = &rows[SPARSE_VARIANT];
    assert_eq!(sparse.n_samples, N_SAMPLES);
    assert_eq!(sparse.n_cases, N_CASES);
    assert_eq!(sparse.n_alt_alleles, CEILING_MAC);
    assert_eq!(sparse.regression_type, RegressionType::FisherExact.label());
    assert_eq!(
        sparse.error_kind.as_deref(),
        Some("regression_skipped_low_sample_bound")
    );
    let details = sparse.error_details.as_deref().expect("skip details");
    assert!(
        details.contains("--fet-max-mac") && details.contains("--fet-max-emcc"),
        "{details}"
    );
    assert!(
        details.contains("effective MAC 100 <= --fet-max-mac 100")
            && details.contains("expected min cell count 3.000000 <= --fet-max-emcc 3"),
        "{details}"
    );
    let sparse_p = sparse.p_value.expect("sparse headline p");
    assert!(sparse_p.is_finite() && sparse_p > 0.0, "{sparse_p}");

    let few = &rows[FEW_VARIANT];
    assert_eq!(few.n_samples, FEW_CALLED);
    assert_eq!(few.regression_type, RegressionType::FisherExact.label());
    assert_eq!(
        few.error_kind.as_deref(),
        Some("fisher_fallback_insufficient_samples_for_regression")
    );
    let few_p = few.p_value.expect("few-samples headline p");
    assert!(few_p.is_finite(), "{few_p}");

    let sidecar = read_sidecar(output);
    let parameters = &sidecar["analysis_specific"]["parameters"];
    assert_eq!(parameters["fet_max_mac"], GWAS_FET_MAX_MAC);
    assert_eq!(parameters["fet_max_emcc"], GWAS_FET_MAX_EMCC);
    assert_eq!(parameters["min_cell_count_threshold"], GWAS_MIN_CELL_COUNT);
    let routes = &sidecar["analysis_specific"]["sample_sets"][0]["regression_stats"]
        ["n_fisher_exact_by_route"];
    assert_eq!(routes["sparse_correction"], 1);
    assert_eq!(routes["few_samples"], 1);
    assert_eq!(routes["called_cell"], 0);
    assert_eq!(routes["failed_fit"], 0);
    assert_eq!(routes["no_null_model"], 0);
    assert_eq!(
        sidecar["analysis_specific"]["sample_sets"][0]["regression_stats"]["n_fisher_exact"],
        2
    );
}
