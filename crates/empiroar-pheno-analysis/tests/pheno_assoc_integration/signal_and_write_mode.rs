// Included into `pheno_assoc_integration`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

#[test]
fn recovers_signal_and_emits_correlation_and_error_rows() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let predictor_dir = tmp.path().join("predictors");
    let response_dir = tmp.path().join("responses");
    let covariate_dir = tmp.path().join("covariates");
    let output_dir = tmp.path().join("out");

    write_predictors(&predictor_dir)?;
    write_responses(&response_dir)?;
    write_covariates(&covariate_dir)?;

    let config = PhenoAssocConfig {
        predictor_data_path: predictor_dir.to_string_lossy().to_string(),
        response_data_path: response_dir.to_string_lossy().to_string(),
        covariate_data_path: Some(covariate_dir.to_string_lossy().to_string()),
        output_path: output_dir.to_string_lossy().to_string(),
        predictors: None,
        responses: None,
        covariate_list: Some(vec!["age".to_string()]),
        sample_id_column: "person_id".to_string(),
        sample_set_id: "all_samples".to_string(),
        block_size: 2,
        min_samples: Some(10),
        // Do not normalize so the recovered beta is in raw units (~2.0).
        normalize_predictors: false,
        normalize_responses: false,
        logistic_ols_fallback: true,
        covariate_preflight_auto_remediate: false,
        allow_missing_covariates: false,
        output_min_p: None,
        correlation_gate_adjusted_p: None,
        correlation_gate_unadjusted_p: None,
        correlation_gate_fisher_p: None,
        write_mode: WriteMode::Overwrite,
        num_threads: 2,
        annotations: RunAnnotations::default(),
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
    };

    let summary = run_pheno_assoc(config)?;
    // 3 predictors x 2 responses = 6 rows.
    assert_eq!(summary.rows_written, 6);
    assert_eq!(summary.n_predictors, 3);
    assert_eq!(summary.n_responses, 2);

    // Run metadata sidecar is written under metadata/ with the run id used by
    // the summary, and carries the analysis payload the SDK/perf check read.
    let metadata_path = output_dir
        .join("metadata")
        .join(format!("pheno_assoc_run__{}.jsonl", summary.run_id));
    assert!(
        metadata_path.is_file(),
        "run-metadata sidecar missing at {metadata_path:?}"
    );
    let meta_line = std::fs::read_to_string(&metadata_path)?;
    let meta: serde_json::Value = serde_json::from_str(meta_line.trim())?;
    assert_eq!(meta["analysis_type"], "pheno_assoc");
    assert_eq!(meta["run_id"], summary.run_id);
    assert!(meta["duration_seconds"].as_f64().unwrap() >= 0.0);
    assert_eq!(meta["analysis_specific"]["total_results_count"], 6);
    assert_eq!(
        meta["analysis_specific"]["sample_sets"][0]["sample_set_id"],
        "all_samples"
    );

    let df = read_results(&output_dir)?;
    assert_eq!(df.height(), 6);

    // Locate the (prot_signal, qt_response) linear row.
    let predictor_ids = df.column("predictor_id")?.str()?;
    let response_ids = df.column("response_id")?.str()?;
    let test_types = df.column("test_type")?.str()?;
    let error_kinds = df.column("error_kind")?.str()?;

    let mut signal_qt_row = None;
    let mut constant_qt_row = None;
    for i in 0..df.height() {
        let p = predictor_ids.get(i).unwrap_or("");
        let o = response_ids.get(i).unwrap_or("");
        if p == "prot_signal" && o == "qt_response" {
            signal_qt_row = Some(i);
        }
        if p == "prot_constant" && o == "qt_response" {
            constant_qt_row = Some(i);
        }
    }

    // Signal row: linear, finite beta close to the planted 2.0 (covariate
    // adjusted), correlation columns populated.
    let sr = signal_qt_row.expect("prot_signal x qt_response row present");
    assert_eq!(test_types.get(sr), Some("linear"));
    assert_eq!(error_kinds.get(sr), None);
    let beta = f64_at(&df, "beta", sr).expect("beta present");
    assert!((beta - 2.0).abs() < 0.2, "beta {beta} not near 2.0");
    assert!(f64_at(&df, "r_unadjusted", sr).is_some());
    assert!(f64_at(&df, "r_adjusted", sr).is_some());
    // Partial correlation should be strong (signal drives qt beyond age).
    let r_adjusted = f64_at(&df, "r_adjusted", sr).unwrap();
    assert!(
        r_adjusted.abs() > 0.5,
        "partial r {r_adjusted} unexpectedly weak"
    );

    // The fitted row names the solver behind its `beta`, through the parquet
    // round-trip.
    assert_eq!(
        str_at(&df, "estimator", sr).as_deref(),
        Some("ols"),
        "a quantitative response is fitted by OLS"
    );

    // Constant predictor row: degenerate design => error_kind set, beta null.
    let cr = constant_qt_row.expect("prot_constant x qt_response row present");
    assert!(
        error_kinds.get(cr).is_some(),
        "constant predictor should yield an error_kind row"
    );
    assert!(
        f64_at(&df, "beta", cr).is_none(),
        "constant predictor row should have null beta"
    );
    // No solver ran, so no estimator is named — the round-trip must preserve the
    // null rather than writing a placeholder string.
    assert_eq!(
        str_at(&df, "estimator", cr),
        None,
        "a row with no fit must not name an estimator"
    );

    // The missing-heavy predictor still yields rows with reduced n.
    Ok(())
}

/// The staging engine compacts each `response_id` partition into exactly one
/// leaf named after the run that wrote it
/// (`<run-id>-part-001.parquet`, no per-block `part-*.parquet` sprawl), and the
/// union of partitions carries every result row. This is the observable
/// contract of the staging + consolidation rewrite under run-named leaves.
#[test]
fn output_is_one_run_named_leaf_per_response_partition() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let predictor_dir = tmp.path().join("predictors");
    let response_dir = tmp.path().join("responses");
    let covariate_dir = tmp.path().join("covariates");
    let output_dir = tmp.path().join("out");

    write_predictors(&predictor_dir)?;
    write_responses(&response_dir)?;
    write_covariates(&covariate_dir)?;

    let config = PhenoAssocConfig {
        predictor_data_path: predictor_dir.to_string_lossy().to_string(),
        response_data_path: response_dir.to_string_lossy().to_string(),
        covariate_data_path: Some(covariate_dir.to_string_lossy().to_string()),
        output_path: output_dir.to_string_lossy().to_string(),
        predictors: None,
        responses: None,
        covariate_list: Some(vec!["age".to_string()]),
        sample_id_column: "person_id".to_string(),
        sample_set_id: "all_samples".to_string(),
        // Small block size forces multiple staged batches per partition, so a
        // passing single-file assertion proves compaction actually merges.
        block_size: 1,
        min_samples: Some(10),
        normalize_predictors: false,
        normalize_responses: false,
        logistic_ols_fallback: true,
        covariate_preflight_auto_remediate: false,
        allow_missing_covariates: false,
        output_min_p: None,
        correlation_gate_adjusted_p: None,
        correlation_gate_unadjusted_p: None,
        correlation_gate_fisher_p: None,
        write_mode: WriteMode::Overwrite,
        num_threads: 4,
        annotations: RunAnnotations::default(),
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
    };

    let summary = run_pheno_assoc(config)?;
    assert_eq!(summary.rows_written, 6);
    let expected_leaf = format!("{}-part-001.parquet", summary.run_id);

    // Two responses => two partitions, each with exactly the run's own leaf.
    let sample_set_dir = output_dir.join("sample_set_id=all_samples");
    let mut partition_dirs: Vec<_> = std::fs::read_dir(&sample_set_dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    partition_dirs.sort();
    assert_eq!(
        partition_dirs.len(),
        2,
        "expected one partition dir per response, got {partition_dirs:?}"
    );

    let mut total_rows = 0usize;
    for dir in &partition_dirs {
        let parquet_files: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().map(|x| x == "parquet").unwrap_or(false))
            .collect();
        assert_eq!(
            parquet_files.len(),
            1,
            "partition {dir:?} must compact to exactly one parquet file, got {parquet_files:?}"
        );
        assert_eq!(
            parquet_files[0].file_name().unwrap().to_string_lossy(),
            expected_leaf,
            "compacted file must be named after the run that wrote it"
        );

        let df = LazyFrame::scan_parquet(
            PlRefPath::try_from_path(&parquet_files[0])?,
            ScanArgsParquet::default(),
        )?
        .collect()?;
        total_rows += df.height();
    }

    // Row-count parity: partitions together hold all 6 (predictor x response) rows.
    assert_eq!(total_rows, 6, "compacted partitions must retain every row");
    Ok(())
}

/// `WriteMode::ErrorIfExists` against a pre-existing output path must fail
/// before overwriting anything.
#[test]
fn write_mode_error_if_exists_fails_on_existing_output() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let (predictor_dir, response_dir, covariate_dir, output_dir) = setup_trio(tmp.path())?;

    // Seed a pre-existing output path.
    std::fs::create_dir_all(&output_dir)?;
    std::fs::write(output_dir.join("sentinel"), b"pre-existing")?;

    let config = base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::ErrorIfExists,
    );

    let result = run_pheno_assoc(config);
    assert!(
        result.is_err(),
        "ErrorIfExists must reject a pre-existing output path"
    );
    assert!(
        output_dir.join("sentinel").exists(),
        "ErrorIfExists must not remove the existing output"
    );
    Ok(())
}

/// A root whose only child is `logs/` is the directory dispatch creates when
/// it opens the run log. That is not prior analysis output, so
/// `ErrorIfExists` must proceed and leave the log in place.
#[test]
fn write_mode_error_if_exists_allows_a_logs_only_output() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let (predictor_dir, response_dir, covariate_dir, output_dir) = setup_trio(tmp.path())?;

    let log_path = output_dir.join("logs").join("keep.log");
    std::fs::create_dir_all(log_path.parent().unwrap())?;
    std::fs::write(&log_path, b"open-run-log")?;

    let summary = run_pheno_assoc(base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::ErrorIfExists,
    ))?;
    assert_eq!(summary.rows_written, 6);
    assert_eq!(read_results(&output_dir)?.height(), 6);
    assert_eq!(
        std::fs::read(&log_path)?,
        b"open-run-log",
        "ErrorIfExists must leave the run log in place"
    );
    Ok(())
}

/// `WriteMode::Overwrite` against a pre-existing output must replace prior
/// contents so no stale rows survive.
#[test]
fn write_mode_overwrite_replaces_prior_output() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let (predictor_dir, response_dir, covariate_dir, output_dir) = setup_trio(tmp.path())?;

    // Seed a stale run-named leaf that must not survive an overwrite run.
    let stale_partition = output_dir
        .join("sample_set_id=all_samples")
        .join("response_id=stale_response");
    std::fs::create_dir_all(&stale_partition)?;
    std::fs::write(stale_partition.join("prior-run-part-001.parquet"), b"stale")?;

    let config = base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::Overwrite,
    );

    let summary = run_pheno_assoc(config)?;
    assert_eq!(summary.rows_written, 6);

    assert!(
        !stale_partition.exists(),
        "Overwrite must remove stale partitions from the prior output"
    );
    let df = read_results(&output_dir)?;
    assert_eq!(
        df.height(),
        6,
        "Overwrite output must contain only the fresh rows"
    );
    Ok(())
}

/// `WriteMode::Overwrite` replaces analysis output but must not delete
/// `{output}/logs/`. The open run log lives there.
#[test]
fn write_mode_overwrite_preserves_logs_and_removes_analysis_output() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let (predictor_dir, response_dir, covariate_dir, output_dir) = setup_trio(tmp.path())?;

    let log_path = output_dir.join("logs").join("keep.log");
    std::fs::create_dir_all(log_path.parent().unwrap())?;
    std::fs::write(&log_path, b"open-run-log")?;
    std::fs::write(output_dir.join("sentinel"), b"stale-analysis")?;

    let summary = run_pheno_assoc(base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::Overwrite,
    ))?;
    assert_eq!(summary.rows_written, 6);
    assert!(
        !output_dir.join("sentinel").exists(),
        "Overwrite must delete analysis children other than logs/"
    );
    assert_eq!(
        std::fs::read(&log_path)?,
        b"open-run-log",
        "Overwrite must leave logs/ untouched"
    );
    assert_eq!(read_results(&output_dir)?.height(), 6);
    Ok(())
}

/// An omitted covariate list uses every non-id column, and the sidecar
/// records that resolved list.
#[test]
fn omitted_covariates_are_recorded_as_every_non_id_column() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let (predictor_dir, response_dir, covariate_dir, output_dir) = setup_trio(tmp.path())?;
    let frame = DataFrame::new_infer_height(vec![
        Series::new("person_id".into(), sample_ids()).into(),
        Series::new(
            "age".into(),
            (0..N).map(|i| (i % 50) as f64).collect::<Vec<_>>(),
        )
        .into(),
        Series::new(
            "bmi".into(),
            (0..N).map(|i| 20.0 + (i % 7) as f64).collect::<Vec<_>>(),
        )
        .into(),
    ])?;
    // Replace the trio's age-only file so the directory has one schema.
    write_parquet(&covariate_dir, "covariates.parquet", frame)?;

    let mut config = base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::Overwrite,
    );
    config.covariate_list = None;
    let summary = run_pheno_assoc(annotated(config, "pa-all-cov"))?;
    assert!(summary.rows_written > 0);

    let doc = sidecar(&output_dir, "pa-all-cov")?;
    assert_eq!(
        doc["analysis_specific"]["parameters"]["covariate_list"],
        serde_json::json!(["age", "bmi"])
    );
    let resolved = doc["parameter_resolution"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["name"] == "covariate_list")
        .expect("covariate_list entry");
    assert_eq!(resolved["value"], serde_json::json!(["age", "bmi"]));
    assert_eq!(resolved["origin"], "default");
    Ok(())
}
