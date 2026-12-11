// ---------------------------------------------------------------------------
// Error paths: empty dir, missing sample-id column, malformed parquet,
// zero sample overlap.
// ---------------------------------------------------------------------------

#[test]
fn test_get_available_sample_ids_empty_dir_errors() {
    let temp_dir = tempdir().unwrap();
    let empty = temp_dir.path().join("empty");
    std::fs::create_dir_all(&empty).unwrap();

    let repo = ParquetCovariateRepository::new(&empty, vec!["1".to_string()], Some("eid".into()));
    let err = repo
        .get_available_sample_ids()
        .expect_err("empty dir must error");
    assert!(
        err.to_string()
            .contains("a directory is a parquet input; delimited cohorts are a single file"),
        "unexpected error: {err}"
    );
    assert!(err.to_string().contains("empty"), "unexpected error: {err}");
}

#[test]
fn test_validate_covariates_empty_dir_errors() {
    let temp_dir = tempdir().unwrap();
    let empty = temp_dir.path().join("empty");
    std::fs::create_dir_all(&empty).unwrap();

    let repo = ParquetCovariateRepository::new(&empty, vec!["1".to_string()], Some("eid".into()));
    let err = repo
        .validate_covariates()
        .expect_err("empty dir must error");
    assert!(
        err.to_string()
            .contains("a directory is a parquet input; delimited cohorts are a single file"),
        "unexpected error: {err}"
    );
    assert!(err.to_string().contains("empty"), "unexpected error: {err}");
}

#[test]
fn test_get_covariates_missing_sample_id_column_errors() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    // Schema uses person_id; repo is configured to expect eid.
    let df = df! {
        "person_id" => [1, 2, 3],
        "Sex" => [0, 1, 0],
        "PC1" => [0.1, 0.2, 0.3],
    }?;
    create_test_parquet(temp_dir.path(), "cov.parquet", df)?;

    let repo = ParquetCovariateRepository::new(
        temp_dir.path(),
        vec!["1".to_string(), "2".to_string(), "3".to_string()],
        Some("eid".to_string()),
    );

    let err = repo
        .get_covariates()
        .expect_err("missing sample-id column must error");
    assert!(
        err.to_string()
            .contains("Sample ID column 'eid' not found in covariate data"),
        "unexpected error: {err}"
    );
    Ok(())
}

#[test]
fn test_validate_covariates_malformed_parquet_errors() {
    let temp_dir = tempdir().unwrap();
    let dir = temp_dir.path().join("malformed");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("bad.parquet"), b"not a parquet file").unwrap();

    let repo = ParquetCovariateRepository::new(&dir, vec!["1".to_string()], Some("eid".into()));
    let err = repo
        .validate_covariates()
        .expect_err("malformed parquet must error");
    // Polars scans lazily, so the failure surfaces either at scan setup or at
    // schema collection; both are covariate-schema read failures.
    let msg = err.to_string();
    assert!(
        msg.contains("Failed to collect covariate schema")
            || msg.contains("Failed to scan parquet file"),
        "unexpected error: {msg}"
    );
}

#[test]
fn test_get_covariates_zero_sample_overlap_errors() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let df = df! {
        "eid" => [1, 2, 3],
        "Sex" => [0, 1, 0],
        "PC1" => [0.1, 0.2, 0.3],
    }?;
    create_test_parquet(temp_dir.path(), "cov.parquet", df)?;

    // Master sample IDs disjoint from the parquet's eids.
    let repo = ParquetCovariateRepository::new(
        temp_dir.path(),
        vec!["99".to_string(), "98".to_string()],
        Some("eid".to_string()),
    );

    let err = repo.get_covariates().expect_err("zero overlap must error");
    assert!(
        err.to_string()
            .contains("No matching sample IDs found in covariates"),
        "unexpected error: {err}"
    );
    Ok(())
}

