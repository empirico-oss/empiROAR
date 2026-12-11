#[test]
fn test_duplicate_sample_id_in_one_file_errors_from_every_entry_point() -> Result<(), Box<dyn Error>>
{
    let temp_dir = tempdir()?;
    let df = df! {
        "person_id" => ["s1", "s2", "s1", "s3", "s3"],
        "age" => [30.0, 40.0, 31.0, 50.0, 50.0],
    }?;
    let universe = ids(&["s1", "s2", "s3"]);
    let repo = completeness_repo(temp_dir.path(), df, universe.clone(), &["age"])?;
    let expect = |result: Result<(), Box<dyn Error>>, entry_point: &str| {
        let err = result.expect_err(entry_point);
        assert_duplicate_error(err.as_ref(), "person_id", 2, &["s1", "s3"]);
    };

    expect(repo.get_covariates().map(drop), "get_covariates");
    expect(
        repo.get_aligned_covariates(&universe).map(drop),
        "get_aligned_covariates",
    );
    expect(
        repo.get_available_sample_ids().map(drop),
        "get_available_sample_ids",
    );
    expect(
        repo.sample_completeness(&universe, &ids(&["age"]))
            .map(drop),
        "sample_completeness",
    );
    Ok(())
}

#[test]
fn test_duplicate_sample_id_across_files_is_an_error() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    create_test_parquet(
        temp_dir.path(),
        "part1.parquet",
        df! { "eid" => [1, 2, 3], "Sex" => [0, 1, 0] }?,
    )?;
    create_test_parquet(
        temp_dir.path(),
        "part2.parquet",
        df! { "eid" => [4, 2], "Sex" => [1, 1] }?,
    )?;
    let repo = ParquetCovariateRepository::new(
        temp_dir.path(),
        ids(&["1", "2", "3", "4"]),
        Some("eid".to_string()),
    );

    let err = repo
        .get_available_sample_ids()
        .expect_err("a sample on a row in each of two files is a duplicate");
    assert_duplicate_error(err.as_ref(), "eid", 1, &["2"]);
    Ok(())
}

#[test]
fn test_duplicate_sample_id_error_bounds_the_reported_ids() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let labels: Vec<String> = (0..7).map(|i| format!("d{i}")).collect();
    let person_id: Vec<String> = labels.iter().chain(labels.iter()).cloned().collect();
    let age = vec![1.0; person_id.len()];
    let repo = completeness_repo(
        temp_dir.path(),
        df! { "person_id" => person_id, "age" => age }?,
        labels.clone(),
        &["age"],
    )?;

    let err = repo.get_covariates().expect_err("seven duplicated IDs");
    assert_duplicate_error(err.as_ref(), "person_id", 7, &["d0", "d4"]);
    assert!(
        !err.to_string().contains("\"d5\""),
        "at most five IDs are listed: {err}"
    );
    Ok(())
}

#[test]
fn test_repeated_empty_and_null_sample_ids_are_not_duplicates() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let df = df! {
        "person_id" => [Some("s1"), Some(""), None, Some(""), None, Some("s2")],
        "age" => [30.0, 1.0, 2.0, 3.0, 4.0, 40.0],
    }?;
    let universe = ids(&["s1", "s2"]);
    let repo = completeness_repo(temp_dir.path(), df, universe.clone(), &["age"])?;

    assert_eq!(repo.get_available_sample_ids()?, universe);
    assert_eq!(
        repo.sample_completeness(&universe, &ids(&["age"]))?
            .complete_ids(),
        universe.as_slice()
    );
    Ok(())
}

#[test]
fn delimited_covariates_match_parquet_including_integer_pc1_cast() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let parquet_df = df! {
        "eid" => ["s1", "s2", "s3"],
        "Sex" => [0i32, 1, 0],
        "PC1" => [1i32, 2, 3],
    }?;
    create_test_parquet(temp_dir.path(), "covariates.parquet", parquet_df)?;
    let csv_path = temp_dir.path().join("covariates.csv");
    std::fs::write(&csv_path, "eid,Sex,PC1\ns1,0,1\ns2,1,2\ns3,0,3\n")?;

    let sample_ids = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];
    let parquet_repo = ParquetCovariateRepository::new_with_covariates(
        temp_dir.path().join("covariates.parquet"),
        sample_ids.clone(),
        Some("eid".to_string()),
        Some(vec!["Sex".to_string(), "PC1".to_string()]),
    );
    let csv_repo = ParquetCovariateRepository::new_with_covariates(
        &csv_path,
        sample_ids,
        Some("eid".to_string()),
        Some(vec!["Sex".to_string(), "PC1".to_string()]),
    );

    let parquet = parquet_repo.get_covariates()?;
    let csv = csv_repo.get_covariates()?;
    assert_eq!(parquet.column("PC1")?.dtype(), &DataType::Float64);
    assert_eq!(csv.column("PC1")?.dtype(), &DataType::Float64);
    let parquet_pc1: Vec<f64> = parquet.column("PC1")?.f64()?.no_null_iter().collect();
    let csv_pc1: Vec<f64> = csv.column("PC1")?.f64()?.no_null_iter().collect();
    assert_eq!(parquet_pc1, csv_pc1);
    assert_eq!(parquet_pc1, vec![1.0, 2.0, 3.0]);
    Ok(())
}

#[test]
fn delimited_covariate_duplicate_sample_id_is_invalid_data() {
    let temp_dir = tempdir().unwrap();
    let path = temp_dir.path().join("covariates.tsv");
    std::fs::write(&path, "eid\tSex\tPC1\ns1\t0\t1\ns1\t1\t2\n").unwrap();
    let repo = ParquetCovariateRepository::new_with_covariates(
        &path,
        vec!["s1".to_string()],
        Some("eid".to_string()),
        Some(vec!["Sex".to_string(), "PC1".to_string()]),
    );
    let err = repo.get_covariates().unwrap_err();
    let message = err.to_string();
    assert!(message.contains("duplicated sample ID"));
    assert!(message.contains("s1"));
    assert!(message.contains("eid"));
}

#[test]
fn delimited_covariate_null_tokens_stay_null() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let path = temp_dir.path().join("covariates.csv");
    std::fs::write(&path, "eid,Sex,PC1\n0001,0,NA\n0002,1,\n")?;
    let repo = ParquetCovariateRepository::new_with_covariates(
        &path,
        vec!["0001".to_string(), "0002".to_string()],
        Some("eid".to_string()),
        Some(vec!["Sex".to_string(), "PC1".to_string()]),
    );
    let df = repo.get_covariates()?;
    let ids: Vec<String> = df
        .column("eid")?
        .cast(&DataType::String)?
        .str()?
        .no_null_iter()
        .map(str::to_string)
        .collect();
    assert_eq!(ids, vec!["0001".to_string(), "0002".to_string()]);
    let pc1: Vec<Option<f64>> = df.column("PC1")?.f64()?.iter().collect();
    assert_eq!(pc1, vec![None, None]);
    Ok(())
}

#[test]
fn delimited_covariate_text_column_is_rejected_before_cast() {
    let temp_dir = tempdir().unwrap();
    let path = temp_dir.path().join("covariates.csv");
    std::fs::write(&path, "eid,Age\ns1,red\n").unwrap();
    let repo = ParquetCovariateRepository::new_with_covariates(
        &path,
        vec!["s1".to_string()],
        Some("eid".to_string()),
        Some(vec!["Age".to_string()]),
    );
    let message = repo.get_covariates().unwrap_err().to_string();
    assert!(message.contains("not numeric or boolean"), "{message}");
    assert!(message.contains("Age"), "{message}");
}

#[test]
fn remote_delimited_covariate_path_is_rejected() {
    let repo = ParquetCovariateRepository::new_with_covariates(
        "s3://bucket/covariates.tsv",
        vec!["s1".to_string()],
        Some("eid".to_string()),
        Some(vec!["Sex".to_string()]),
    );
    let err = repo.get_covariates().unwrap_err();
    let message = err.to_string();
    assert!(message.contains("delimited inputs are local in this version"));
    assert!(message.contains("s3://bucket/covariates.tsv"));
}

#[test]
fn test_get_available_sample_ids_subset_scenario() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;

    let test_df = df! {
        "eid" => [100, 200, 300],
        "Sex" => [0, 1, 0],
        "PC1" => [0.1, 0.2, 0.3],
    }?;

    create_test_parquet(temp_dir.path(), "subset.parquet", test_df)?;

    let master_sample_ids = vec![
        "100".to_string(),
        "150".to_string(),
        "200".to_string(),
        "250".to_string(),
        "300".to_string(),
        "350".to_string(),
    ];

    let repo = ParquetCovariateRepository::new(
        temp_dir.path(),
        master_sample_ids,
        Some("eid".to_string()),
    );

    let available_ids = repo.get_available_sample_ids()?;

    assert_eq!(
        available_ids.len(),
        3,
        "Should return only 3 samples with covariate data"
    );
    assert!(available_ids.contains(&"100".to_string()));
    assert!(available_ids.contains(&"200".to_string()));
    assert!(available_ids.contains(&"300".to_string()));
    assert!(!available_ids.contains(&"150".to_string()));
    assert!(!available_ids.contains(&"250".to_string()));
    assert!(!available_ids.contains(&"350".to_string()));

    Ok(())
}

#[test]
fn test_covariate_validation_result_captures_missing() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;

    // Create test data with only some covariates
    let test_df = df! {
        "eid" => [1, 2, 3],
        "Sex" => [0, 1, 0],
        "PC1" => [0.1, 0.2, 0.3],
        // Note: PC2 and NonExistent are NOT in the data
    }?;

    create_test_parquet(temp_dir.path(), "test.parquet", test_df)?;

    let sample_ids = vec!["1".to_string(), "2".to_string(), "3".to_string()];

    // Request covariates that partially exist
    let custom_covariates = vec![
        "PC1".to_string(),
        "Sex".to_string(),
        "PC2".to_string(),         // Does NOT exist
        "NonExistent".to_string(), // Does NOT exist
    ];

    let repo = ParquetCovariateRepository::new_with_covariates(
        temp_dir.path(),
        sample_ids,
        Some("eid".to_string()),
        Some(custom_covariates),
    );

    let message = repo
        .validate_covariates()
        .expect_err("a missing requested column is an error")
        .to_string();
    assert!(message.contains("PC2"), "{message}");
    assert!(message.contains("NonExistent"), "{message}");

    Ok(())
}

#[test]
fn test_covariate_validation_result_all_found() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;

    let test_df = df! {
        "eid" => [1, 2],
        "Sex" => [0, 1],
        "PC1" => [0.1, 0.2],
    }?;

    create_test_parquet(temp_dir.path(), "test.parquet", test_df)?;

    let sample_ids = vec!["1".to_string(), "2".to_string()];
    let custom_covariates = vec!["PC1".to_string(), "Sex".to_string()];

    let repo = ParquetCovariateRepository::new_with_covariates(
        temp_dir.path(),
        sample_ids,
        Some("eid".to_string()),
        Some(custom_covariates),
    );

    let validation = repo.validate_covariates()?;

    assert_eq!(validation.found.len(), 2);
    assert!(
        validation.missing.is_empty(),
        "Should have no missing covariates"
    );
    assert!(
        !validation.has_missing(),
        "has_missing() should return false"
    );

    Ok(())
}

#[test]
fn test_covariate_validation_result_all_missing() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;

    let test_df = df! {
        "eid" => [1, 2],
        "SomeOtherColumn" => [0, 1],
    }?;

    create_test_parquet(temp_dir.path(), "test.parquet", test_df)?;

    let sample_ids = vec!["1".to_string(), "2".to_string()];
    let custom_covariates = vec!["PC1".to_string(), "Sex".to_string()];

    let repo = ParquetCovariateRepository::new_with_covariates(
        temp_dir.path(),
        sample_ids,
        Some("eid".to_string()),
        Some(custom_covariates),
    );

    let message = repo
        .validate_covariates()
        .expect_err("every requested column missing is an error")
        .to_string();
    assert!(message.contains("PC1"), "{message}");
    assert!(message.contains("Sex"), "{message}");

    Ok(())
}

#[test]
fn test_get_covariates_with_missing_still_returns_valid_df() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;

    let test_df = df! {
        "eid" => [1, 2, 3],
        "Sex" => [0, 1, 0],
        "PC1" => [0.1, 0.2, 0.3],
    }?;

    create_test_parquet(temp_dir.path(), "test.parquet", test_df)?;

    let sample_ids = vec!["1".to_string(), "2".to_string(), "3".to_string()];

    // Request mix of existing and non-existing covariates
    let custom_covariates = vec![
        "PC1".to_string(),
        "NonExistent".to_string(),
        "Sex".to_string(),
    ];

    let repo = ParquetCovariateRepository::new_with_covariates(
        temp_dir.path(),
        sample_ids,
        Some("eid".to_string()),
        Some(custom_covariates),
    );

    let message = repo
        .get_covariates()
        .expect_err("a missing requested column fails the load")
        .to_string();
    assert!(message.contains("NonExistent"), "{message}");

    Ok(())
}

#[test]
fn test_wrong_sample_id_column_errors_with_helpful_message() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;

    let test_df = df! {
        "person_id" => ["s1", "s2", "s3"],
        "PC1" => [0.1, 0.2, 0.3],
        "age" => [30.0, 40.0, 50.0],
    }?;

    create_test_parquet(temp_dir.path(), "test.parquet", test_df)?;

    let sample_ids = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];
    let custom_covariates = vec!["PC1".to_string(), "age".to_string()];

    let repo = ParquetCovariateRepository::new_with_covariates(
        temp_dir.path(),
        sample_ids,
        Some("eid".to_string()),
        Some(custom_covariates),
    );

    let result = repo.get_available_sample_ids();
    assert!(
        result.is_err(),
        "Should fail when sample_id_column is missing from parquet"
    );

    let error_msg = result.unwrap_err().to_string();
    assert!(
        error_msg.contains("eid"),
        "Error should mention the requested column 'eid', got: {}",
        error_msg
    );
    assert!(
        error_msg.contains("person_id"),
        "Error should list available columns including 'person_id', got: {}",
        error_msg
    );

    Ok(())
}

#[test]
fn test_correct_sample_id_column_with_custom_covariates() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;

    let test_df = df! {
        "person_id" => ["s1", "s2", "s3"],
        "PC1" => [0.1, 0.2, 0.3],
        "age" => [30.0, 40.0, 50.0],
    }?;

    create_test_parquet(temp_dir.path(), "test.parquet", test_df)?;

    let sample_ids = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];
    let custom_covariates = vec!["PC1".to_string(), "age".to_string()];

    let repo = ParquetCovariateRepository::new_with_covariates(
        temp_dir.path(),
        sample_ids,
        Some("person_id".to_string()),
        Some(custom_covariates),
    );

    let available_ids = repo.get_available_sample_ids()?;
    assert_eq!(available_ids.len(), 3);

    let result = repo.get_covariates()?;
    assert_eq!(result.height(), 3);

    let cols: Vec<String> = result
        .get_column_names()
        .iter()
        .filter(|&c| c.as_str() != "person_id" && c.as_str() != "master_index")
        .map(|s| s.to_string())
        .collect();
    assert_eq!(cols.len(), 2);
    assert!(cols.contains(&"PC1".to_string()));
    assert!(cols.contains(&"age".to_string()));

    Ok(())
}

#[test]
fn test_null_covariate_repository_validation() -> Result<(), Box<dyn Error>> {
    let sample_ids = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];
    let repo = NullCovariateRepository::new(sample_ids, "eid");

    let validation = repo.validate_covariates()?;

    // NullCovariateRepository provides "intercept" and has no missing covariates
    assert_eq!(validation.found.len(), 1);
    assert!(validation.found.contains(&"intercept".to_string()));
    assert!(validation.missing.is_empty());
    assert!(!validation.has_missing());

    Ok(())
}
