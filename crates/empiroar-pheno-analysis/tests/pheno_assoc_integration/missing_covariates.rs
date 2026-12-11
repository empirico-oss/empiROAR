// Included into `pheno_assoc_integration`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

/// Incomplete-covariate fixtures for `--allow-missing-covariates`.
///
/// N=20, with D = {s0 missing row, s1 null age} in the mixed case. Values are
/// a function of the sample index encoded in the id, so a complete-case
/// restriction writes the same numbers as the dropped-from-full run.
const COV_MISSING_N: usize = 20;

fn cov_missing_ids() -> Vec<String> {
    (0..COV_MISSING_N).map(|i| format!("s{i}")).collect()
}

fn cov_missing_index(id: &str) -> usize {
    id.trim_start_matches('s')
        .parse()
        .expect("fixture ids are s<index>")
}

fn write_cov_missing_predictors(dir: &Path, ids: &[String]) -> Result<(), Box<dyn Error>> {
    let x: Vec<f64> = ids.iter().map(|id| cov_missing_index(id) as f64).collect();
    write_parquet(
        dir,
        "predictors.parquet",
        DataFrame::new_infer_height(vec![
            Series::new("person_id".into(), ids.to_vec()).into(),
            Series::new("x".into(), x).into(),
        ])?,
    )
}

fn write_cov_missing_responses(dir: &Path, ids: &[String]) -> Result<(), Box<dyn Error>> {
    let y: Vec<f64> = ids
        .iter()
        .map(|id| {
            let i = cov_missing_index(id);
            let x = i as f64;
            let age = (i % 10) as f64;
            1.0 + 2.0 * x + 0.5 * age
        })
        .collect();
    write_parquet(
        dir,
        "responses.parquet",
        DataFrame::new_infer_height(vec![
            Series::new("person_id".into(), ids.to_vec()).into(),
            Series::new("y".into(), y).into(),
        ])?,
    )
}

fn write_cov_missing_covariates(
    dir: &Path,
    rows: &[(String, Option<f64>)],
) -> Result<(), Box<dyn Error>> {
    let ids: Vec<String> = rows.iter().map(|(id, _)| id.clone()).collect();
    let ages: Vec<Option<f64>> = rows.iter().map(|(_, age)| *age).collect();
    write_parquet(
        dir,
        "covariates.parquet",
        DataFrame::new_infer_height(vec![
            Series::new("person_id".into(), ids).into(),
            Series::new("age".into(), ages).into(),
        ])?,
    )
}

fn cov_missing_config(
    predictor_dir: &Path,
    response_dir: &Path,
    covariate_dir: Option<&Path>,
    output_dir: &Path,
    allow_missing: bool,
) -> PhenoAssocConfig {
    let dummy = predictor_dir;
    let mut config = base_config(
        predictor_dir,
        response_dir,
        covariate_dir.unwrap_or(dummy),
        output_dir,
        WriteMode::Overwrite,
    );
    if covariate_dir.is_none() {
        config.covariate_data_path = None;
        config.covariate_list = None;
    }
    config.allow_missing_covariates = allow_missing;
    config.min_samples = Some(3);
    config.predictors = Some(vec!["x".to_string()]);
    config.responses = Some(vec!["y".to_string()]);
    config
}

fn read_pheno_sidecar(output: &Path, run_id: &str) -> Result<serde_json::Value, Box<dyn Error>> {
    let path = output
        .join("metadata")
        .join(format!("pheno_assoc_run__{run_id}.jsonl"));
    let content = std::fs::read_to_string(&path)?;
    let line = content.lines().next().ok_or("empty metadata file")?;
    Ok(serde_json::from_str(line)?)
}

fn pair_beta_and_n(output: &Path) -> Result<(f64, u32), Box<dyn Error>> {
    let df = read_results(output)?;
    assert_eq!(df.height(), 1, "1 predictor x 1 response");
    let beta = f64_at(&df, "beta", 0).ok_or("beta missing")?;
    let n_samples = u32_at(&df, "n_samples", 0).ok_or("n_samples missing")?;
    Ok((beta, n_samples))
}

/// Default policy must fail when a predictor∩response sample has no covariate
/// row, and the error must name `--allow-missing-covariates`.
#[test]
fn missing_covariate_row_errors_without_allow_flag() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let ids = cov_missing_ids();
    let predictor_dir = tmp.path().join("predictors");
    let response_dir = tmp.path().join("responses");
    let covariate_dir = tmp.path().join("covariates");
    let output_dir = tmp.path().join("out");

    write_cov_missing_predictors(&predictor_dir, &ids)?;
    write_cov_missing_responses(&response_dir, &ids)?;
    let cov_rows: Vec<(String, Option<f64>)> = ids
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != 0)
        .map(|(i, id)| (id.clone(), Some((i % 10) as f64)))
        .collect();
    write_cov_missing_covariates(&covariate_dir, &cov_rows)?;

    let err = run_pheno_assoc(cov_missing_config(
        &predictor_dir,
        &response_dir,
        Some(&covariate_dir),
        &output_dir,
        false,
    ))
    .expect_err("incomplete covariates must fail by default");
    assert!(
        err.to_string().contains("--allow-missing-covariates"),
        "error must name the flag: {err}"
    );
    Ok(())
}

/// Default policy must fail when a predictor∩response sample has a null used
/// covariate cell.
#[test]
fn null_covariate_cell_errors_without_allow_flag() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let ids = cov_missing_ids();
    let predictor_dir = tmp.path().join("predictors");
    let response_dir = tmp.path().join("responses");
    let covariate_dir = tmp.path().join("covariates");
    let output_dir = tmp.path().join("out");

    write_cov_missing_predictors(&predictor_dir, &ids)?;
    write_cov_missing_responses(&response_dir, &ids)?;
    let cov_rows: Vec<(String, Option<f64>)> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| {
            let age = if i == 0 { None } else { Some((i % 10) as f64) };
            (id.clone(), age)
        })
        .collect();
    write_cov_missing_covariates(&covariate_dir, &cov_rows)?;

    let err = run_pheno_assoc(cov_missing_config(
        &predictor_dir,
        &response_dir,
        Some(&covariate_dir),
        &output_dir,
        false,
    ))
    .expect_err("a null covariate cell must fail by default");
    assert!(
        err.to_string().contains("--allow-missing-covariates"),
        "error must name the flag: {err}"
    );
    Ok(())
}

#[test]
fn duplicate_covariate_sample_id_errors() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let ids = cov_missing_ids();
    let predictor_dir = tmp.path().join("predictors");
    let response_dir = tmp.path().join("responses");
    let covariate_dir = tmp.path().join("covariates");
    write_cov_missing_predictors(&predictor_dir, &ids)?;
    write_cov_missing_responses(&response_dir, &ids)?;
    let mut cov_rows: Vec<(String, Option<f64>)> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.clone(), Some((i % 10) as f64)))
        .collect();
    cov_rows.push((ids[0].clone(), Some(99.0)));
    write_cov_missing_covariates(&covariate_dir, &cov_rows)?;

    let err = run_pheno_assoc(cov_missing_config(
        &predictor_dir,
        &response_dir,
        Some(&covariate_dir),
        &tmp.path().join("out"),
        false,
    ))
    .expect_err("a sample on two covariate rows must error rather than take the first");
    let msg = err.to_string();
    assert!(
        msg.contains("1 duplicated sample ID(s)") && msg.contains(&format!("\"{}\"", ids[0])),
        "error must name the duplicated sample: {msg}"
    );
    Ok(())
}

/// Dropping incomplete covariates with the flag on is equivalent to restricting
/// every input to the complete IDs and running with the flag off.
#[test]
fn allow_missing_covariates_matches_complete_case_restriction() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let ids = cov_missing_ids();
    // D = {s0 missing row, s1 null age}.
    let complete: Vec<String> = ids[2..].to_vec();
    let n_dropped = ids.len() - complete.len();

    let pred_a = tmp.path().join("a_predictors");
    let resp_a = tmp.path().join("a_responses");
    let cov_a = tmp.path().join("a_covariates");
    let out_a = tmp.path().join("a_out");
    write_cov_missing_predictors(&pred_a, &ids)?;
    write_cov_missing_responses(&resp_a, &ids)?;
    let cov_rows: Vec<(String, Option<f64>)> = ids
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != 0)
        .map(|(i, id)| {
            let age = if i == 1 { None } else { Some((i % 10) as f64) };
            (id.clone(), age)
        })
        .collect();
    write_cov_missing_covariates(&cov_a, &cov_rows)?;

    let pred_b = tmp.path().join("b_predictors");
    let resp_b = tmp.path().join("b_responses");
    let cov_b = tmp.path().join("b_covariates");
    let out_b = tmp.path().join("b_out");
    write_cov_missing_predictors(&pred_b, &complete)?;
    write_cov_missing_responses(&resp_b, &complete)?;
    let complete_cov: Vec<(String, Option<f64>)> = complete
        .iter()
        .map(|id| {
            let i = cov_missing_index(id);
            (id.clone(), Some((i % 10) as f64))
        })
        .collect();
    write_cov_missing_covariates(&cov_b, &complete_cov)?;

    let summary_a = run_pheno_assoc(cov_missing_config(
        &pred_a,
        &resp_a,
        Some(&cov_a),
        &out_a,
        true,
    ))?;
    let summary_b = run_pheno_assoc(cov_missing_config(
        &pred_b,
        &resp_b,
        Some(&cov_b),
        &out_b,
        false,
    ))?;

    let (beta_a, n_a) = pair_beta_and_n(&out_a)?;
    let (beta_b, n_b) = pair_beta_and_n(&out_b)?;
    assert_eq!(
        n_a, n_b,
        "complete-case n_samples must match the restricted run"
    );
    assert!(
        (beta_a - beta_b).abs() < 1e-10,
        "complete-case beta {beta_a} must match restricted beta {beta_b}"
    );
    assert_eq!(
        summary_a.n_master_samples, summary_b.n_master_samples,
        "master counts must match after the drop"
    );

    let meta_a = read_pheno_sidecar(&out_a, &summary_a.run_id)?;
    let sample_set = &meta_a["analysis_specific"]["sample_sets"][0];
    assert_eq!(
        meta_a["analysis_specific"]["parameters"]["allow_missing_covariates"],
        true
    );
    assert_eq!(
        sample_set["intersected_sample_count"].as_u64(),
        Some(summary_b.n_master_samples as u64)
    );
    assert_eq!(
        sample_set["covariate_valid_sample_count"].as_u64(),
        Some(summary_a.n_master_samples as u64)
    );
    let missingness = &sample_set["covariate_missingness"];
    assert_eq!(
        missingness["n_samples_dropped_missing_covariates"].as_u64(),
        Some(n_dropped as u64)
    );
    assert_eq!(
        missingness["n_samples_missing_covariate_row"].as_u64(),
        Some(1)
    );
    assert_eq!(
        missingness["n_samples_nonfinite_covariate_values"].as_u64(),
        Some(1)
    );

    let meta_b = read_pheno_sidecar(&out_b, &summary_b.run_id)?;
    let missingness_b = &meta_b["analysis_specific"]["sample_sets"][0]["covariate_missingness"];
    assert_eq!(
        missingness_b["n_samples_dropped_missing_covariates"].as_u64(),
        Some(0),
        "a complete restricted run still records zero-drop missingness"
    );
    Ok(())
}

/// Intercept-only runs skip completeness and still produce a result row.
#[test]
fn intercept_only_skips_covariate_completeness() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let ids = cov_missing_ids();
    let predictor_dir = tmp.path().join("predictors");
    let response_dir = tmp.path().join("responses");
    let output_dir = tmp.path().join("out");

    write_cov_missing_predictors(&predictor_dir, &ids)?;
    write_cov_missing_responses(&response_dir, &ids)?;

    let summary = run_pheno_assoc(cov_missing_config(
        &predictor_dir,
        &response_dir,
        None,
        &output_dir,
        false,
    ))?;
    assert_eq!(summary.n_master_samples, COV_MISSING_N);
    assert_eq!(summary.rows_written, 1);
    let (_, n_samples) = pair_beta_and_n(&output_dir)?;
    assert_eq!(n_samples, COV_MISSING_N as u32);

    let meta = read_pheno_sidecar(&output_dir, &summary.run_id)?;
    assert!(
        meta["analysis_specific"]["sample_sets"][0]
            .get("covariate_missingness")
            .is_none(),
        "intercept-only runs omit covariate_missingness"
    );
    Ok(())
}
