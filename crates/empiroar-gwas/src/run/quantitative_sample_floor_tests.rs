use std::path::{Path, PathBuf};

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::phenotype::QuantitativeSampleFloor;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_runtime::run_metadata::RunId;
use polars::prelude::*;

use super::{execute_gwas_analysis, GwasConfig};

const PHENOTYPE: &str = "qt";

fn ids(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("S{i}")).collect()
}

fn called_genotype(variant_id: &str, n: u32) -> ETXRoaringGenotype {
    let mut genotype = ETXRoaringGenotype::new(variant_id.to_string());
    for sample in 0..n {
        match sample % 3 {
            0 => genotype.encoded_homs.add(sample),
            1 => genotype.hets.add(sample),
            _ => {}
        }
    }
    genotype
}

fn write_genotype(dir: &Path, sample_ids: &[String]) -> PathBuf {
    let genotype = called_genotype("chr1:100:A:G", sample_ids.len() as u32);
    let path = dir.join("dataset.roar");
    ParquetGenotypeRepository::build_dataset(&[genotype], sample_ids.to_vec())
        .output_path(path.to_str().unwrap())
        .description("quantitative sample floor fixture")
        .rows_per_batch(10)
        .batches_per_file(1)
        .threads(1)
        .build()
        .expect("build fixture dataset");
    path
}

fn write_phenotype(path: &Path, sample_ids: &[String]) {
    let values: Vec<f64> = sample_ids
        .iter()
        .enumerate()
        .map(|(i, _)| (i % 5) as f64 * 0.4 + 0.15)
        .collect();
    let mut frame = df!(
        "person_id" => sample_ids.to_vec(),
        PHENOTYPE => values,
    )
    .unwrap();
    let mut file = std::fs::File::create(path).unwrap();
    ParquetWriter::new(&mut file).finish(&mut frame).unwrap();
}

fn write_covariate(path: &Path, sample_ids: &[String]) {
    let age: Vec<f64> = sample_ids
        .iter()
        .enumerate()
        .map(|(i, _)| 20.0 + i as f64)
        .collect();
    let mut frame = df!(
        "person_id" => sample_ids.to_vec(),
        "age" => age,
    )
    .unwrap();
    let mut file = std::fs::File::create(path).unwrap();
    ParquetWriter::new(&mut file).finish(&mut frame).unwrap();
}

fn floor_config(dir: &Path, n: usize, floor: u32, covariate: bool) -> GwasConfig {
    let sample_ids = ids(n);
    let genetic = write_genotype(dir, &sample_ids);
    let phenotype = dir.join("phenotypes.parquet");
    write_phenotype(&phenotype, &sample_ids);
    let mut config = crate::test_support::minimal_gwas_config(dir.join("out").to_str().unwrap());
    config.genetic_data_path = genetic.to_string_lossy().into_owned();
    config.phenotype_data_path = phenotype.to_string_lossy().into_owned();
    config.phenotype_plan =
        empiroar_core::PhenotypePlan::from_requested(Some(vec![PHENOTYPE.to_string()]));
    config.trait_type = Some("quantitative".to_string());
    config.chromosomes = vec!["chr1".to_string()];
    config.min_effective_mac_filter = Some(0);
    config.quantitative_sample_floor =
        QuantitativeSampleFloor::try_from_flag(floor).expect("floor");
    config.annotations.run_id = Some(RunId::parse(&format!("qt-floor-{n}-{floor}")).unwrap());
    if covariate {
        let cov = dir.join("covariates.parquet");
        write_covariate(&cov, &sample_ids);
        config.covariate_data_path = Some(cov.to_string_lossy().into_owned());
        config.covariate_list = Some(vec!["age".to_string()]);
    }
    config
}

/// `floor_config` with `pcs` covariates `pc1..`, independent of each other.
fn principal_component_config(dir: &Path, n: usize, pcs: usize) -> GwasConfig {
    let mut config = floor_config(dir, n, 3, false);
    let sample_ids = ids(n);
    let names: Vec<String> = (1..=pcs).map(|j| format!("pc{j}")).collect();
    let mut columns = vec![Column::new("person_id".into(), sample_ids.clone())];
    for (j, name) in names.iter().enumerate() {
        let values: Vec<f64> = (0..n)
            .map(|i| ((i + 1) as f64 * (j + 2) as f64 * 0.7).sin())
            .collect();
        columns.push(Column::new(name.as_str().into(), values));
    }
    let mut frame = DataFrame::new_infer_height(columns).unwrap();
    let path = dir.join("covariates.parquet");
    let mut file = std::fs::File::create(&path).unwrap();
    ParquetWriter::new(&mut file).finish(&mut frame).unwrap();
    config.covariate_data_path = Some(path.to_string_lossy().into_owned());
    config.covariate_list = Some(names);
    config
}

#[derive(Debug)]
struct LinearRow {
    variant_id: String,
    phenotype_id: String,
    p_value: f64,
    beta: f64,
}

fn read_linear_rows(config: &GwasConfig) -> Vec<LinearRow> {
    let root = Path::new(&config.output_path);
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|ext| ext == "parquet") {
                files.push(path);
            }
        }
    }
    let mut rows = Vec::new();
    for path in files {
        let frame = ParquetReader::new(std::fs::File::open(&path).expect("open result"))
            .finish()
            .expect("read result");
        let regression = frame
            .column("regression_type")
            .expect("regression_type")
            .str()
            .expect("regression_type utf8");
        let variant_id = frame
            .column("genetic_entity_id")
            .expect("genetic_entity_id")
            .str()
            .expect("genetic_entity_id utf8");
        let phenotype_id = path
            .components()
            .filter_map(|component| component.as_os_str().to_str())
            .find_map(|component| component.strip_prefix("phenotype_id="))
            .unwrap_or("");
        let p_value = frame
            .column("p_value")
            .expect("p_value")
            .f64()
            .expect("p f64");
        let beta = frame.column("beta").expect("beta").f32().expect("beta f32");
        for index in 0..frame.height() {
            if regression.get(index) != Some("LinearRegression") {
                continue;
            }
            rows.push(LinearRow {
                variant_id: variant_id.get(index).unwrap_or("").to_string(),
                phenotype_id: phenotype_id.to_string(),
                p_value: p_value.get(index).unwrap_or(f64::NAN),
                beta: beta.get(index).map(f64::from).unwrap_or(f64::NAN),
            });
        }
    }
    rows
}

fn sidecar(config: &GwasConfig) -> serde_json::Value {
    let run_id = config.annotations.run_id.as_ref().unwrap();
    let path = Path::new(&config.output_path)
        .join("metadata")
        .join(format!("gwas_run__{run_id}.jsonl"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_slice(&bytes).expect("sidecar json")
}

#[test]
fn nine_samples_emit_under_the_default_and_are_declined_under_ten() {
    let kept = tempfile::tempdir().unwrap();
    let config = floor_config(kept.path(), 9, 3, false);
    execute_gwas_analysis(config.clone())
        .unwrap_or_else(|err| panic!("default floor admits 9: {err}"));
    let rows = read_linear_rows(&config);
    assert_eq!(
        rows.len(),
        1,
        "one variant, one quantitative pair: {rows:?}"
    );
    assert!(
        rows[0].p_value.is_finite(),
        "LinearRegression p must be finite: {}",
        rows[0].p_value
    );
    assert!(rows[0].beta.is_finite(), "beta {}", rows[0].beta);
    let json = sidecar(&config);
    let kept_records = json["analysis_specific"]["error_summary"]["diagnostics"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        kept_records
            .iter()
            .all(|record| record["kind"] != "quantitative_sample_floor"),
        "a pair at or above the floor writes no floor diagnostic: {kept_records:?}"
    );
    assert_eq!(json["analysis_specific"]["parameters"]["min_qt_samples"], 3);

    let dropped = tempfile::tempdir().unwrap();
    let config = floor_config(dropped.path(), 9, 10, false);
    execute_gwas_analysis(config.clone())
        .expect("explicit floor of 10 declines the pair and still succeeds");
    let rows = read_linear_rows(&config);
    assert!(
        rows.is_empty(),
        "9 complete samples under floor 10 write no row: {rows:?}"
    );
    let json = sidecar(&config);
    let records = json["analysis_specific"]["error_summary"]["diagnostics"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let floor: Vec<_> = records
        .iter()
        .filter(|record| record["kind"] == "quantitative_sample_floor")
        .collect();
    assert_eq!(
        floor.len(),
        1,
        "one chromosome, one diagnostic: {records:?}"
    );
    assert_eq!(floor[0]["payload"]["n_complete"], 9);
    assert_eq!(floor[0]["payload"]["min_qt_samples"], 10);
    assert_eq!(
        floor[0]["payload"]["payload_kind"],
        "quantitative_sample_floor"
    );
    assert_eq!(json["status"], "ok");
}

/// The cohort clears the floor. One variant is missing on enough cohort
/// samples that its called count does not. That variant writes no row
/// and no floor diagnostic. The fully called sibling still emits.
#[test]
fn a_variant_called_count_below_the_floor_writes_no_row() {
    let dir = tempfile::tempdir().unwrap();
    let n = 9usize;
    let sample_ids = ids(n);
    let called = called_genotype("chr1:100:A:G", n as u32);
    let mut sparse = called_genotype("chr1:200:A:G", n as u32);
    for sample in 2..n as u32 {
        sparse.missings.add(sample);
    }
    // A well-formed genotype: a missing call is in no called class.
    sparse.encoded_homs.andnot_inplace(&sparse.missings.clone());
    sparse.hets.andnot_inplace(&sparse.missings.clone());
    let genetic = dir.path().join("dataset.roar");
    ParquetGenotypeRepository::build_dataset(&[called, sparse], sample_ids.clone())
        .output_path(genetic.to_str().unwrap())
        .description("called-count floor fixture")
        .rows_per_batch(10)
        .batches_per_file(1)
        .threads(1)
        .build()
        .expect("build fixture dataset");
    let phenotype = dir.path().join("phenotypes.parquet");
    write_phenotype(&phenotype, &sample_ids);
    let mut config =
        crate::test_support::minimal_gwas_config(dir.path().join("out").to_str().unwrap());
    config.genetic_data_path = genetic.to_string_lossy().into_owned();
    config.phenotype_data_path = phenotype.to_string_lossy().into_owned();
    config.phenotype_plan =
        empiroar_core::PhenotypePlan::from_requested(Some(vec![PHENOTYPE.to_string()]));
    config.trait_type = Some("quantitative".to_string());
    config.chromosomes = vec!["chr1".to_string()];
    config.min_effective_mac_filter = Some(0);
    config.quantitative_sample_floor = QuantitativeSampleFloor::default_floor();
    config.annotations.run_id = Some(RunId::parse("qt-called-floor").unwrap());
    config.write_mode = empiroar_storage::WriteMode::Overwrite;
    execute_gwas_analysis(config.clone())
        .unwrap_or_else(|err| panic!("called-count miss must not fail the run: {err}"));
    let rows = read_linear_rows(&config);
    assert_eq!(
        rows.len(),
        1,
        "only the fully called variant emits: {rows:?}"
    );
    assert_eq!(rows[0].variant_id, "chr1:100:A:G");
    let json = sidecar(&config);
    let diagnostics = json["analysis_specific"]["error_summary"]["diagnostics"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        diagnostics
            .iter()
            .all(|record| record["kind"] != "quantitative_sample_floor"),
        "a per-variant miss is silent: {diagnostics:?}"
    );
    let failures = json["analysis_specific"]["error_summary"]["failures"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        failures
            .iter()
            .all(|record| record["kind"] != "no_results_emitted"),
        "a silent per-variant miss is not a planned failure: {failures:?}"
    );
}

/// `--phenotype-batch-size 1` loads the second quantitative phenotype
/// after planning. A below-floor second phenotype is still a floor
/// diagnostic, and the run stays `ok`.
#[test]
fn later_phenotype_slice_below_the_floor_is_a_diagnostic() {
    let dir = tempfile::tempdir().unwrap();
    let n = 9usize;
    let sample_ids = ids(n);
    let genetic = write_genotype(dir.path(), &sample_ids);
    let phenotype = dir.path().join("phenotypes.parquet");
    let kept: Vec<f64> = sample_ids
        .iter()
        .enumerate()
        .map(|(i, _)| (i % 5) as f64 * 0.4 + 0.15)
        .collect();
    let mut dropped = vec![f64::NAN; n];
    dropped[0] = 1.0;
    dropped[1] = 2.0;
    let mut frame = df!(
        "person_id" => sample_ids.clone(),
        "qt_kept" => kept,
        "qt_dropped" => dropped,
    )
    .unwrap();
    let mut file = std::fs::File::create(&phenotype).unwrap();
    ParquetWriter::new(&mut file).finish(&mut frame).unwrap();

    let mut config =
        crate::test_support::minimal_gwas_config(dir.path().join("out").to_str().unwrap());
    config.genetic_data_path = genetic.to_string_lossy().into_owned();
    config.phenotype_data_path = phenotype.to_string_lossy().into_owned();
    config.phenotype_plan = empiroar_core::PhenotypePlan::from_requested(Some(vec![
        "qt_kept".to_string(),
        "qt_dropped".to_string(),
    ]));
    config.trait_type = Some("quantitative".to_string());
    config.chromosomes = vec!["chr1".to_string()];
    config.min_effective_mac_filter = Some(0);
    config.quantitative_sample_floor = QuantitativeSampleFloor::default_floor();
    config.phenotype_slicing = crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(1));
    config.annotations.run_id = Some(RunId::parse("qt-floor-batch").unwrap());
    config.write_mode = empiroar_storage::WriteMode::Overwrite;
    execute_gwas_analysis(config.clone())
        .unwrap_or_else(|err| panic!("a later-slice floor miss must not fail the run: {err}"));

    let rows = read_linear_rows(&config);
    assert_eq!(rows.len(), 1, "only the first slice emits: {rows:?}");
    assert_eq!(rows[0].phenotype_id, "qt_kept");
    assert!(rows[0].p_value.is_finite(), "{}", rows[0].p_value);

    let json = sidecar(&config);
    assert_eq!(json["status"], "ok");
    let diagnostics = json["analysis_specific"]["error_summary"]["diagnostics"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let floor: Vec<_> = diagnostics
        .iter()
        .filter(|record| record["kind"] == "quantitative_sample_floor")
        .collect();
    assert_eq!(floor.len(), 1, "{diagnostics:?}");
    assert_eq!(floor[0]["work_unit"]["phenotype_id"], "qt_dropped");
    assert_eq!(floor[0]["payload"]["n_complete"], 2);
    assert_eq!(floor[0]["payload"]["min_qt_samples"], 3);
    let failures = json["analysis_specific"]["error_summary"]["failures"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        failures
            .iter()
            .all(|record| record["kind"] != "no_results_emitted"),
        "the declined later slice is not also a planned failure: {failures:?}"
    );
}

#[test]
fn two_samples_emit_no_row_under_the_default_floor() {
    let dir = tempfile::tempdir().unwrap();
    let config = floor_config(dir.path(), 2, 3, false);
    execute_gwas_analysis(config.clone())
        .expect("a below-floor pair is a diagnostic, not a failure");
    let rows = read_linear_rows(&config);
    assert!(
        rows.is_empty(),
        "intercept-only residual df is n - 2: {rows:?}"
    );
    let json = sidecar(&config);
    let records = json["analysis_specific"]["error_summary"]["diagnostics"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let floor: Vec<_> = records
        .iter()
        .filter(|record| record["kind"] == "quantitative_sample_floor")
        .collect();
    assert_eq!(floor.len(), 1, "{records:?}");
    assert_eq!(floor[0]["payload"]["n_complete"], 2);
    assert_eq!(floor[0]["payload"]["min_qt_samples"], 3);
}

#[test]
fn residual_df_still_drops_a_pair_that_clears_the_sample_floor() {
    residual_df_skip(floor_config, 3);
}

/// Five samples and an intercept plus ten covariates: the pair clears the
/// sample floor, its covariate fit has fewer samples than columns, and the
/// run drops it through the same residual-df skip.
#[test]
fn fewer_samples_than_covariates_take_the_residual_df_skip() {
    residual_df_skip(|dir, n, _, _| principal_component_config(dir, n, 10), 5);
}

fn residual_df_skip(config_for: impl Fn(&Path, usize, u32, bool) -> GwasConfig, n: usize) {
    // n = 3 with one covariate: residual df of y ~ Q + g is n - rank(Q) - 1 = 0.
    let dir = tempfile::tempdir().unwrap();
    let config = config_for(dir.path(), n, 3, true);
    execute_gwas_analysis(config.clone()).expect("residual-df skip is silent and the run succeeds");
    let rows = read_linear_rows(&config);
    assert!(
        rows.is_empty(),
        "n >= floor is not enough when residual df is below 1: {rows:?}"
    );
    let json = sidecar(&config);
    let records = json["analysis_specific"]["error_summary"]["diagnostics"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        records
            .iter()
            .all(|record| record["kind"] != "quantitative_sample_floor"),
        "residual-df skip is not a sample-floor diagnostic: {records:?}"
    );
}
