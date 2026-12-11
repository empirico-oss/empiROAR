//! An overlapping pheno-assoc output is refused before the output tree is cleared.
//!
//! Overwrite of a parent of the predictor directory deletes that directory
//! after sample ids are read and before the fit loop loads the trait columns.

use std::fs;
use std::path::Path;

use empiroar_pheno_analysis::{run_pheno_assoc, PhenoAssocConfig};
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_storage::WriteMode;
use polars::prelude::*;

fn write_wide(dir: &Path, name: &str, rows: &[(&str, f64)]) {
    fs::create_dir_all(dir).unwrap();
    let ids: Vec<&str> = rows.iter().map(|(id, _)| *id).collect();
    let values: Vec<f64> = rows.iter().map(|(_, value)| *value).collect();
    let frame = DataFrame::new_infer_height(vec![
        Series::new("person_id".into(), ids).into(),
        Series::new(name.into(), values).into(),
    ])
    .unwrap();
    let path = dir.join(format!("{name}.parquet"));
    let mut file = fs::File::create(&path).unwrap();
    ParquetWriter::new(&mut file)
        .finish(&mut frame.clone())
        .unwrap();
}

fn tree_bytes(root: &Path) -> Vec<(String, Vec<u8>)> {
    let mut files = Vec::new();
    for entry in fs::read_dir(root).unwrap() {
        let entry = entry.unwrap();
        if entry.path().extension().is_some_and(|ext| ext == "parquet") {
            files.push((
                entry.file_name().to_string_lossy().into_owned(),
                fs::read(entry.path()).unwrap(),
            ));
        }
    }
    files.sort_by(|left, right| left.0.cmp(&right.0));
    assert!(!files.is_empty(), "fixture must contain a parquet");
    files
}

fn config_for(predictor: &Path, response: &Path, output: &Path) -> PhenoAssocConfig {
    PhenoAssocConfig {
        predictor_data_path: predictor.to_string_lossy().into_owned(),
        response_data_path: response.to_string_lossy().into_owned(),
        covariate_data_path: None,
        output_path: output.to_string_lossy().into_owned(),
        predictors: Some(vec!["protein".to_string()]),
        responses: Some(vec!["trait".to_string()]),
        covariate_list: None,
        sample_id_column: "person_id".to_string(),
        sample_set_id: "all_samples".to_string(),
        block_size: 8,
        min_samples: None,
        normalize_predictors: false,
        normalize_responses: false,
        logistic_ols_fallback: false,
        covariate_preflight_auto_remediate: false,
        allow_missing_covariates: false,
        output_min_p: None,
        correlation_gate_adjusted_p: None,
        correlation_gate_unadjusted_p: None,
        correlation_gate_fisher_p: None,
        write_mode: WriteMode::Overwrite,
        num_threads: 1,
        annotations: RunAnnotations::default(),
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 1.0,
        resource_profile_output_timeseries: None,
    }
}

#[test]
fn overwrite_of_a_parent_of_the_predictor_leaves_predictor_bytes() {
    let temp = tempfile::tempdir().unwrap();
    let results = temp.path().join("results");
    let proteins = results.join("proteins");
    write_wide(
        &proteins,
        "protein",
        &[("s1", 1.0), ("s2", 2.0), ("s3", 3.0)],
    );
    let response = temp.path().join("response");
    write_wide(&response, "trait", &[("s1", 0.0), ("s2", 1.0), ("s3", 0.0)]);
    let before = tree_bytes(&proteins);

    let error = run_pheno_assoc(config_for(&proteins, &response, &results))
        .expect_err("a parent output must be refused");
    let message = error.to_string();
    assert!(
        message.starts_with("refusing to write output onto the input tree at "),
        "{message}"
    );
    assert!(!message.contains("failed to resolve"), "{message}");
    assert_eq!(tree_bytes(&proteins), before);
}

/// The response path is a second input. Omitting it from the refuse list
/// would still clear a parent of that table before the fit reads it.
#[test]
fn overwrite_of_a_parent_of_the_response_leaves_response_bytes() {
    let temp = tempfile::tempdir().unwrap();
    let results = temp.path().join("results");
    let traits = results.join("traits");
    write_wide(&traits, "trait", &[("s1", 0.0), ("s2", 1.0), ("s3", 0.0)]);
    let predictor = temp.path().join("proteins");
    write_wide(
        &predictor,
        "protein",
        &[("s1", 1.0), ("s2", 2.0), ("s3", 3.0)],
    );
    let before = tree_bytes(&traits);

    let error = run_pheno_assoc(config_for(&predictor, &traits, &results))
        .expect_err("a parent of the response must be refused");
    let message = error.to_string();
    assert!(
        message.starts_with("refusing to write output onto the input tree at "),
        "{message}"
    );
    assert_eq!(tree_bytes(&traits), before);
}
