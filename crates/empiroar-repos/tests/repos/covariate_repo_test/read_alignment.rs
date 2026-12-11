#[test]
fn test_get_covariates() -> Result<(), Box<dyn Error>> {
    // Create a temporary directory
    let temp_dir = tempdir()?;

    // Create test data with the correct schema
    let df1 = df! {
        "eid" => [1, 2, 3],
        "FID" => [101, 102, 103],
        "IID" => [1001, 1002, 1003],
        "Sex" => [0, 1, 0],
        "BMI" => [22.1, 23.5, 25.0],
        "PC1" => [0.01, 0.02, 0.03]
    }?;

    let df2 = df! {
        "eid" => [4, 5],
        "FID" => [104, 105],
        "IID" => [1004, 1005],
        "Sex" => [1, 0],
        "BMI" => [21.0, 26.5],
        "PC1" => [0.04, 0.05]
    }?;

    // Create test Parquet files
    create_test_parquet(temp_dir.path(), "part1.parquet", df1.clone())?;
    create_test_parquet(temp_dir.path(), "part2.parquet", df2.clone())?;

    // Create sample IDs that match the test data
    let sample_ids = vec![
        "1".to_string(),
        "2".to_string(),
        "3".to_string(),
        "4".to_string(),
        "5".to_string(),
    ];

    // Create the repository
    let repo =
        ParquetCovariateRepository::new(temp_dir.path(), sample_ids, Some("eid".to_string()));

    // Get all covariates
    let result = repo.get_covariates()?;

    // Check the result - should have all 5 samples, aligned to the master order
    assert_eq!(result.height(), 5);
    assert!(result
        .column("eid")?
        .i32()?
        .iter()
        .collect::<Vec<_>>()
        .contains(&Some(3)));

    Ok(())
}

#[test]
fn test_empty_directory() {
    // Create an empty temporary directory
    let temp_dir = tempdir().unwrap();

    // Create sample IDs for testing
    let sample_ids = vec!["sample1".to_string(), "sample2".to_string()];

    // Create the repository
    let repo =
        ParquetCovariateRepository::new(temp_dir.path(), sample_ids, Some("eid".to_string()));

    // Trying to get covariates should return an error (no parquet files)
    let result = repo.get_covariates();
    assert!(result.is_err());
}

#[test]
fn test_custom_sample_id_column() -> Result<(), Box<dyn Error>> {
    // Create a temporary directory
    let temp_dir = tempdir()?;

    // Create test data with a different sample ID column
    let test_df = df! {
        "custom_id" => [1, 2, 3],
        "FID" => [101, 102, 103],
        "IID" => [1001, 1002, 1003]
    }?;

    // Create test Parquet file
    create_test_parquet(temp_dir.path(), "test.parquet", test_df.clone())?;

    // Create sample IDs that match the test data (using the custom_id values)
    let sample_ids = vec!["1".to_string(), "2".to_string(), "3".to_string()];

    // Create the repository with custom sample ID column
    let repo =
        ParquetCovariateRepository::new(temp_dir.path(), sample_ids, Some("custom_id".to_string()));

    // Get all covariates
    let result = repo.get_covariates()?;
    assert_eq!(result.height(), 3);

    // Verify data was loaded correctly
    let id_col = result.column("custom_id")?;
    assert_eq!(id_col.get(0).unwrap().to_string(), "1");

    Ok(())
}

#[test]
#[should_panic(expected = "ordered_sample_ids cannot be empty")]
fn test_empty_sample_ids_panics() {
    // Create a temporary directory
    let temp_dir = tempdir().unwrap();

    // Attempting to create repository with empty sample IDs should panic
    let _repo =
        ParquetCovariateRepository::new(temp_dir.path(), Vec::new(), Some("eid".to_string()));
}

#[test]
fn test_sample_order_alignment() -> Result<(), Box<dyn Error>> {
    // Create a temporary directory
    let temp_dir = tempdir()?;

    // Create test data with samples in different order than master
    let test_df = df! {
        "eid" => [4, 1, 3, 2],  // Different order - integers like existing test
        "Sex" => [1, 0, 1, 0],
        "PC1" => [0.4, 0.1, 0.3, 0.2],
        "PC2" => [4.0, 1.0, 3.0, 2.0]  // Values that track the original sample
    }?;

    // Create test Parquet file
    create_test_parquet(temp_dir.path(), "test_alignment.parquet", test_df)?;

    // Master sample IDs in specific order (1, 2, 3, 4)
    let master_sample_ids = vec![
        "1".to_string(),
        "2".to_string(),
        "3".to_string(),
        "4".to_string(),
    ];

    // Create the repository
    let repo = ParquetCovariateRepository::new(
        temp_dir.path(),
        master_sample_ids,
        Some("eid".to_string()),
    );

    // Get aligned covariates
    let result = repo.get_covariates()?;

    // Verify: should have 4 samples in correct order
    assert_eq!(result.height(), 4, "Should have 4 samples");

    // Verify: master_index should be sequential (0, 1, 2, 3)
    let master_index_col = result.column("master_index")?;
    let master_indices: Vec<i32> = master_index_col.i32()?.no_null_iter().collect();
    assert_eq!(
        master_indices,
        vec![0, 1, 2, 3],
        "master_index should be sequential"
    );

    // Verify: eid column should be in master sample order (1, 2, 3, 4)
    let eid_col = result.column("eid")?;
    let sample_order: Vec<i32> = eid_col.i32()?.no_null_iter().collect();
    assert_eq!(
        sample_order,
        vec![1, 2, 3, 4],
        "Samples should be in master sample ID order"
    );

    // Verify: PC2 values should match the reordered samples
    // Original: eid=4->PC2=4.0, eid=1->PC2=1.0, eid=3->PC2=3.0, eid=2->PC2=2.0
    // Expected after reordering to 1,2,3,4: [1.0, 2.0, 3.0, 4.0]
    let pc2_col = result.column("PC2")?;
    let pc2_values: Vec<f64> = pc2_col.f64()?.no_null_iter().collect();
    assert_eq!(
        pc2_values,
        vec![1.0, 2.0, 3.0, 4.0],
        "PC2 values should reflect the reordered samples"
    );

    Ok(())
}

#[test]
fn test_sample_order_alignment_with_missing_samples() -> Result<(), Box<dyn Error>> {
    // Create a temporary directory
    let temp_dir = tempdir()?;

    // Create test data with more samples than master (some should be filtered out)
    let test_df = df! {
        "eid" => [9, 2, 8, 1, 7],  // Only 1 and 2 should match master
        "Sex" => [99, 0, 88, 1, 77],  // Distinct values to track alignment
        "PC1" => [9.9, 0.2, 8.8, 0.1, 7.7]
    }?;

    // Create test Parquet file
    create_test_parquet(temp_dir.path(), "test_missing.parquet", test_df)?;

    // Master sample IDs - only subset of test data (1, 2)
    let master_sample_ids = vec!["1".to_string(), "2".to_string()];

    // Create the repository
    let repo = ParquetCovariateRepository::new(
        temp_dir.path(),
        master_sample_ids,
        Some("eid".to_string()),
    );

    // Get aligned covariates
    let result = repo.get_covariates()?;

    // Verify: should have only 2 samples (9, 8, 7 filtered out)
    assert_eq!(result.height(), 2, "Should have only 2 matching samples");

    // Verify: samples should be in master order (1, 2)
    let eid_col = result.column("eid")?;
    let sample_order: Vec<i32> = eid_col.i32()?.no_null_iter().collect();
    assert_eq!(sample_order, vec![1, 2], "Should be ordered 1, 2");

    // Verify: Sex values should match the reordered samples (1->1, 2->0)
    let sex_col = result.column("Sex")?;
    let sex_values: Vec<i32> = sex_col.i32()?.no_null_iter().collect();
    assert_eq!(
        sex_values,
        vec![1, 0],
        "Sex values should match reordered samples"
    );

    // Verify: master_index should still be sequential
    let master_index_col = result.column("master_index")?;
    let master_indices: Vec<i32> = master_index_col.i32()?.no_null_iter().collect();
    assert_eq!(
        master_indices,
        vec![0, 1],
        "master_index should be sequential"
    );

    Ok(())
}

#[test]
fn test_custom_covariates() -> Result<(), Box<dyn Error>> {
    // Create a temporary directory
    let temp_dir = tempdir()?;

    // Create test data with multiple covariates
    let test_df = df! {
        "eid" => [1, 2, 3, 4],
        "Sex" => [0, 1, 0, 1],
        "PC1" => [0.1, 0.2, 0.3, 0.4],
        "PC2" => [1.0, 2.0, 3.0, 4.0],
        "PC3" => [10.0, 20.0, 30.0, 40.0],
        "EstimatedAge" => [30.0, 40.0, 50.0, 60.0],
        "BMI" => [22.0, 23.0, 24.0, 25.0],  // Not in default covariates
    }?;

    // Create test Parquet file
    create_test_parquet(temp_dir.path(), "test_custom.parquet", test_df)?;

    // Create sample IDs
    let sample_ids = vec![
        "1".to_string(),
        "2".to_string(),
        "3".to_string(),
        "4".to_string(),
    ];

    // Test 1: Omit the list. Every non-id column is used, including BMI.
    let repo_default = ParquetCovariateRepository::new(
        temp_dir.path(),
        sample_ids.clone(),
        Some("eid".to_string()),
    );
    let result_default = repo_default.get_covariates()?;

    let mut default_cols: Vec<String> = result_default
        .get_column_names()
        .iter()
        .filter(|&c| c.as_str() != "eid" && c.as_str() != "master_index")
        .map(|s| s.to_string())
        .collect();
    default_cols.sort();

    assert_eq!(
        default_cols,
        vec![
            "BMI".to_string(),
            "EstimatedAge".to_string(),
            "PC1".to_string(),
            "PC2".to_string(),
            "PC3".to_string(),
            "Sex".to_string(),
        ]
    );

    // Test 2: Use custom covariates (only PC1 and Sex)
    let custom_covariates = vec!["PC1".to_string(), "Sex".to_string()];
    let repo_custom = ParquetCovariateRepository::new_with_covariates(
        temp_dir.path(),
        sample_ids.clone(),
        Some("eid".to_string()),
        Some(custom_covariates.clone()),
    );
    let result_custom = repo_custom.get_covariates()?;

    let custom_cols: Vec<String> = result_custom
        .get_column_names()
        .iter()
        .filter(|&c| c.as_str() != "eid" && c.as_str() != "master_index")
        .map(|s| s.to_string())
        .collect();

    assert_eq!(
        custom_cols.len(),
        2,
        "Should have exactly 2 custom covariates"
    );
    assert!(
        custom_cols.contains(&"PC1".to_string()),
        "Should include PC1"
    );
    assert!(
        custom_cols.contains(&"Sex".to_string()),
        "Should include Sex"
    );
    assert!(
        !custom_cols.contains(&"PC2".to_string()),
        "Should NOT include PC2 (not in custom list)"
    );
    assert!(
        !custom_cols.contains(&"EstimatedAge".to_string()),
        "Should NOT include EstimatedAge (not in custom list)"
    );

    // Test 3: A requested column that is absent is an error, not a skipped column.
    let custom_covariates_with_missing = vec![
        "PC1".to_string(),
        "NonExistentCol".to_string(),
        "Sex".to_string(),
    ];
    let repo_custom_missing = ParquetCovariateRepository::new_with_covariates(
        temp_dir.path(),
        sample_ids,
        Some("eid".to_string()),
        Some(custom_covariates_with_missing),
    );
    let message = repo_custom_missing
        .validate_covariates()
        .expect_err("a missing requested column is an error")
        .to_string();
    assert!(message.contains("NonExistentCol"), "{message}");

    Ok(())
}

#[test]
fn test_custom_covariates_alignment() -> Result<(), Box<dyn Error>> {
    // Test that custom covariates work correctly with sample alignment
    let temp_dir = tempdir()?;

    // Create test data with samples in different order
    let test_df = df! {
        "eid" => [3, 1, 4, 2],  // Different order
        "Sex" => [1, 0, 1, 0],
        "PC1" => [0.3, 0.1, 0.4, 0.2],
        "PC2" => [3.0, 1.0, 4.0, 2.0],
    }?;

    create_test_parquet(temp_dir.path(), "test_alignment_custom.parquet", test_df)?;

    // Master sample IDs in order (1, 2, 3, 4)
    let master_sample_ids = vec![
        "1".to_string(),
        "2".to_string(),
        "3".to_string(),
        "4".to_string(),
    ];

    // Use custom covariates (only PC1)
    let custom_covariates = vec!["PC1".to_string()];
    let repo = ParquetCovariateRepository::new_with_covariates(
        temp_dir.path(),
        master_sample_ids.clone(),
        Some("eid".to_string()),
        Some(custom_covariates),
    );

    let result = repo.get_covariates()?;

    // Verify alignment: samples should be in master order (1, 2, 3, 4)
    let eid_col = result.column("eid")?;
    let sample_order: Vec<i32> = eid_col.i32()?.no_null_iter().collect();
    assert_eq!(
        sample_order,
        vec![1, 2, 3, 4],
        "Samples should be in master order"
    );

    // Verify PC1 values match reordered samples (1→0.1, 2→0.2, 3→0.3, 4→0.4)
    let pc1_col = result.column("PC1")?;
    let pc1_values: Vec<f64> = pc1_col.f64()?.no_null_iter().collect();
    assert_eq!(
        pc1_values,
        vec![0.1, 0.2, 0.3, 0.4],
        "PC1 values should match reordered samples"
    );

    // Verify only PC1 is included (not PC2)
    let cols: Vec<String> = result
        .get_column_names()
        .iter()
        .filter(|&c| c.as_str() != "eid" && c.as_str() != "master_index")
        .map(|s| s.to_string())
        .collect();
    assert_eq!(cols, vec!["PC1".to_string()], "Should only have PC1");

    Ok(())
}

#[test]
fn test_single_parquet_file() -> Result<(), Box<dyn Error>> {
    // Test that repository can handle a single Parquet file path (not just directories)
    let temp_dir = tempdir()?;

    // Create test data
    let test_df = df! {
        "eid" => [1, 2, 3, 4],
        "Sex" => [0, 1, 0, 1],
        "PC1" => [0.1, 0.2, 0.3, 0.4],
        "PC2" => [1.0, 2.0, 3.0, 4.0],
        "EstimatedAge" => [30.0, 40.0, 50.0, 60.0],
    }?;

    // Create a single Parquet file
    let single_file_path = temp_dir.path().join("covariates.parquet");
    let file = std::fs::File::create(&single_file_path)?;
    ParquetWriter::new(file).finish(&mut test_df.clone())?;

    // Create sample IDs
    let sample_ids = vec![
        "1".to_string(),
        "2".to_string(),
        "3".to_string(),
        "4".to_string(),
    ];

    // Create repository pointing directly to the file (not the directory)
    let repo = ParquetCovariateRepository::new(
        &single_file_path,
        sample_ids.clone(),
        Some("eid".to_string()),
    );

    // Get covariates - should work with single file
    let result = repo.get_covariates()?;

    // Verify the result
    assert_eq!(result.height(), 4, "Should have 4 samples");
    // Should have eid, master_index, Sex, PC1, PC2, EstimatedAge (PC3-PC10 won't be included since they don't exist in the data)
    assert!(
        result.width() >= 6,
        "Should have at least eid, master_index, Sex, PC1, PC2, EstimatedAge"
    );

    // Verify data integrity
    let eid_col = result.column("eid")?;
    let sample_order: Vec<i32> = eid_col.i32()?.no_null_iter().collect();
    assert_eq!(sample_order, vec![1, 2, 3, 4], "Samples should be in order");

    // Verify PC1 values are correct
    let pc1_col = result.column("PC1")?;
    let pc1_values: Vec<f64> = pc1_col.f64()?.no_null_iter().collect();
    assert_eq!(
        pc1_values,
        vec![0.1, 0.2, 0.3, 0.4],
        "PC1 values should match"
    );

    Ok(())
}

#[test]
fn test_single_parquet_file_with_custom_covariates() -> Result<(), Box<dyn Error>> {
    // Test single file with custom covariates
    let temp_dir = tempdir()?;

    // Create test data
    let test_df = df! {
        "eid" => [1, 2, 3],
        "Sex" => [0, 1, 0],
        "PC1" => [0.1, 0.2, 0.3],
        "PC2" => [1.0, 2.0, 3.0],
        "BMI" => [22.0, 23.0, 24.0],
    }?;

    // Create a single Parquet file
    let single_file_path = temp_dir.path().join("test_covariates.parquet");
    let file = std::fs::File::create(&single_file_path)?;
    ParquetWriter::new(file).finish(&mut test_df.clone())?;

    // Create sample IDs
    let sample_ids = vec!["1".to_string(), "2".to_string(), "3".to_string()];

    // Use custom covariates (only PC1 and Sex)
    let custom_covariates = vec!["PC1".to_string(), "Sex".to_string()];
    let repo = ParquetCovariateRepository::new_with_covariates(
        &single_file_path,
        sample_ids,
        Some("eid".to_string()),
        Some(custom_covariates),
    );

    // Get covariates
    let result = repo.get_covariates()?;

    // Verify only PC1 and Sex are included (not PC2 or BMI)
    let cols: Vec<String> = result
        .get_column_names()
        .iter()
        .filter(|&c| c.as_str() != "eid" && c.as_str() != "master_index")
        .map(|s| s.to_string())
        .collect();

    assert_eq!(cols.len(), 2, "Should have exactly 2 custom covariates");
    assert!(cols.contains(&"PC1".to_string()), "Should include PC1");
    assert!(cols.contains(&"Sex".to_string()), "Should include Sex");
    assert!(!cols.contains(&"PC2".to_string()), "Should NOT include PC2");
    assert!(!cols.contains(&"BMI".to_string()), "Should NOT include BMI");

    Ok(())
}

#[test]
fn test_single_file_vs_directory_equivalence() -> Result<(), Box<dyn Error>> {
    // Test that a single file produces the same results as putting it in a directory
    let temp_dir = tempdir()?;

    // Create test data
    let test_df = df! {
        "eid" => [2, 1, 4, 3],  // Different order to test alignment
        "Sex" => [1, 0, 1, 0],
        "PC1" => [0.2, 0.1, 0.4, 0.3],
        "PC2" => [2.0, 1.0, 4.0, 3.0],
    }?;

    // Create single file
    let single_file_path = temp_dir.path().join("single.parquet");
    let file1 = std::fs::File::create(&single_file_path)?;
    ParquetWriter::new(file1).finish(&mut test_df.clone())?;

    // Create directory with the same file
    let dir_path = temp_dir.path().join("dir");
    std::fs::create_dir_all(&dir_path)?;
    let dir_file_path = dir_path.join("single.parquet");
    let file2 = std::fs::File::create(&dir_file_path)?;
    ParquetWriter::new(file2).finish(&mut test_df.clone())?;

    // Master sample IDs
    let master_sample_ids = vec![
        "1".to_string(),
        "2".to_string(),
        "3".to_string(),
        "4".to_string(),
    ];

    // Test single file
    let repo_single = ParquetCovariateRepository::new(
        &single_file_path,
        master_sample_ids.clone(),
        Some("eid".to_string()),
    );
    let result_single = repo_single.get_covariates()?;

    // Test directory
    let repo_dir = ParquetCovariateRepository::new(
        &dir_path,
        master_sample_ids.clone(),
        Some("eid".to_string()),
    );
    let result_dir = repo_dir.get_covariates()?;

    // Both should produce identical results
    assert_eq!(
        result_single.height(),
        result_dir.height(),
        "Both should have same number of rows"
    );
    assert_eq!(
        result_single.width(),
        result_dir.width(),
        "Both should have same number of columns"
    );

    // Verify sample order is identical
    let eid_single: Vec<i32> = result_single
        .column("eid")?
        .i32()?
        .no_null_iter()
        .collect();
    let eid_dir: Vec<i32> = result_dir
        .column("eid")?
        .i32()?
        .no_null_iter()
        .collect();
    assert_eq!(eid_single, eid_dir, "Sample order should be identical");

    // Verify PC1 values are identical
    let pc1_single: Vec<f64> = result_single
        .column("PC1")?
        .f64()?
        .no_null_iter()
        .collect();
    let pc1_dir: Vec<f64> = result_dir
        .column("PC1")?
        .f64()?
        .no_null_iter()
        .collect();
    assert_eq!(pc1_single, pc1_dir, "PC1 values should be identical");

    Ok(())
}

#[test]
fn test_single_file_invalid_extension() {
    // Test that providing a non-parquet file produces an error
    let temp_dir = tempdir().unwrap();

    // An unrecognized extension is still rejected. `.txt` is a delimited input.
    let invalid_file = temp_dir.path().join("covariates.xlsx");
    std::fs::write(&invalid_file, "not parquet data").unwrap();

    let sample_ids = vec!["1".to_string(), "2".to_string()];
    let repo = ParquetCovariateRepository::new(&invalid_file, sample_ids, Some("eid".to_string()));

    // Getting covariates should fail because file doesn't have .parquet extension
    let result = repo.get_covariates();
    assert!(result.is_err(), "Should fail for non-parquet file");

    if let Err(e) = result {
        let error_msg = e.to_string();
        assert!(
            error_msg.contains("covariates.xlsx"),
            "Error should name the path, got: {error_msg}"
        );
    }
}

#[test]
fn test_get_available_sample_ids_null_repo() -> Result<(), Box<dyn Error>> {
    let sample_ids = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];
    let repo = NullCovariateRepository::new(sample_ids.clone(), "eid");

    let available_ids = repo.get_available_sample_ids()?;

    assert_eq!(available_ids.len(), 3, "Should return all sample IDs");
    assert_eq!(available_ids, sample_ids, "Should match input sample IDs");

    Ok(())
}

#[test]
fn test_get_available_sample_ids_parquet_repo() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;

    let test_df = df! {
        "eid" => [1, 2, 3, 4, 5],
        "Sex" => [0, 1, 0, 1, 0],
        "PC1" => [0.1, 0.2, 0.3, 0.4, 0.5],
    }?;

    create_test_parquet(temp_dir.path(), "test.parquet", test_df)?;

    let master_sample_ids = vec![
        "1".to_string(),
        "2".to_string(),
        "3".to_string(),
        "4".to_string(),
        "5".to_string(),
        "6".to_string(),
        "7".to_string(),
    ];

    let repo = ParquetCovariateRepository::new(
        temp_dir.path(),
        master_sample_ids,
        Some("eid".to_string()),
    );

    let available_ids = repo.get_available_sample_ids()?;

    assert_eq!(
        available_ids.len(),
        5,
        "Should return 5 sample IDs that have covariate data"
    );
    assert!(
        available_ids.contains(&"1".to_string()),
        "Should contain sample 1"
    );
    assert!(
        available_ids.contains(&"2".to_string()),
        "Should contain sample 2"
    );
    assert!(
        available_ids.contains(&"3".to_string()),
        "Should contain sample 3"
    );
    assert!(
        available_ids.contains(&"4".to_string()),
        "Should contain sample 4"
    );
    assert!(
        available_ids.contains(&"5".to_string()),
        "Should contain sample 5"
    );
    assert!(
        !available_ids.contains(&"6".to_string()),
        "Should NOT contain sample 6 (no data)"
    );
    assert!(
        !available_ids.contains(&"7".to_string()),
        "Should NOT contain sample 7 (no data)"
    );

    Ok(())
}

#[test]
fn test_get_available_sample_ids_multiple_files() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;

    let df1 = df! {
        "eid" => [1, 2, 3],
        "Sex" => [0, 1, 0],
        "PC1" => [0.1, 0.2, 0.3],
    }?;

    let df2 = df! {
        "eid" => [4, 5],
        "Sex" => [1, 0],
        "PC1" => [0.4, 0.5],
    }?;

    create_test_parquet(temp_dir.path(), "part1.parquet", df1)?;
    create_test_parquet(temp_dir.path(), "part2.parquet", df2)?;

    let master_sample_ids = vec![
        "1".to_string(),
        "2".to_string(),
        "3".to_string(),
        "4".to_string(),
        "5".to_string(),
        "6".to_string(),
    ];

    let repo = ParquetCovariateRepository::new(
        temp_dir.path(),
        master_sample_ids,
        Some("eid".to_string()),
    );

    let available_ids = repo.get_available_sample_ids()?;

    assert_eq!(
        available_ids.len(),
        5,
        "Should return 5 unique sample IDs across all files"
    );
    for i in 1..=5 {
        assert!(
            available_ids.contains(&i.to_string()),
            "Should contain sample {}",
            i
        );
    }
    assert!(
        !available_ids.contains(&"6".to_string()),
        "Should NOT contain sample 6"
    );

    Ok(())
}
