//! Parquet covariate alignment and explicit-empty selection for WGR inputs.

use polars::prelude::*;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use tempfile::tempdir;

use empiroar_repos::covariate_repo::{CovariateRepository, ParquetCovariateRepository};

/// Helper to create test Parquet files
fn create_test_parquet(dir: &Path, name: &str, data: DataFrame) -> Result<(), Box<dyn Error>> {
    let file_path = dir.join(name);
    let file = std::fs::File::create(file_path)?;
    ParquetWriter::new(file).finish(&mut data.clone())?;
    Ok(())
}

#[test]
fn test_wgr_config_custom_covariates_with_reordering() -> Result<(), Box<dyn Error>> {
    // Test that custom covariates work correctly with sample reordering
    // This simulates the real-world scenario where covariate data has samples
    // in a different order than the genotype repository

    let temp_dir = tempdir()?;

    // Create test data with samples in DIFFERENT order than master
    let test_df = df! {
        "eid" => ["3", "1", "4", "2"],  // Different order
        "Sex" => [1, 0, 1, 0],
        "PC1" => [0.3, 0.1, 0.4, 0.2],
        "PC2" => [3.0, 1.0, 4.0, 2.0],  // Values track the original sample
    }?;

    create_test_parquet(temp_dir.path(), "test_reorder.parquet", test_df)?;

    // Master sample IDs in order (1, 2, 3, 4)
    let master_sample_ids = vec![
        "1".to_string(),
        "2".to_string(),
        "3".to_string(),
        "4".to_string(),
    ];

    // Use custom covariates (only PC1 and Sex)
    let custom_covariates = vec!["PC1".to_string(), "Sex".to_string()];
    let repo = Arc::new(ParquetCovariateRepository::new_with_covariates(
        temp_dir.path().join("test_reorder.parquet"),
        master_sample_ids.clone(),
        Some("eid".to_string()),
        Some(custom_covariates.clone()),
    ));

    let covariates = repo.get_covariates()?;

    // Verify samples are in master order (1, 2, 3, 4)
    let eid_col = covariates.column("eid")?;
    let eid_values: Vec<&str> = eid_col.str()?.no_null_iter().collect();
    assert_eq!(
        eid_values,
        vec!["1", "2", "3", "4"],
        "Samples should be in master order"
    );

    // Verify PC1 values match reordered samples (1→0.1, 2→0.2, 3→0.3, 4→0.4)
    let pc1_col = covariates.column("PC1")?;
    let pc1_values: Vec<f64> = pc1_col.f64()?.no_null_iter().collect();
    assert_eq!(
        pc1_values,
        vec![0.1, 0.2, 0.3, 0.4],
        "PC1 values should match reordered samples"
    );

    // Verify Sex values match reordered samples (1→0, 2→0, 3→1, 4→1)
    let sex_col = covariates.column("Sex")?;
    let sex_values: Vec<i32> = sex_col.i32()?.no_null_iter().collect();
    assert_eq!(
        sex_values,
        vec![0, 0, 1, 1],
        "Sex values should match reordered samples"
    );

    // Verify only PC1 and Sex are included
    let cols: Vec<String> = covariates
        .get_column_names()
        .iter()
        .filter(|&c| c.as_str() != "eid" && c.as_str() != "master_index")
        .map(|s| s.to_string())
        .collect();
    assert_eq!(cols.len(), 2, "Should have exactly 2 custom covariates");
    assert!(cols.contains(&"PC1".to_string()));
    assert!(cols.contains(&"Sex".to_string()));
    assert!(!cols.contains(&"PC2".to_string()), "Should NOT include PC2");

    println!("Custom covariates with reordering test passed!");
    println!("   - Samples correctly reordered from [3,1,4,2] to [1,2,3,4]");
    println!("   - PC1 values: {:?}", pc1_values);
    println!("   - Sex values: {:?}", sex_values);

    Ok(())
}

#[test]
fn test_wgr_config_empty_custom_covariates_list() -> Result<(), Box<dyn Error>> {
    // Test that an empty custom covariate list results in no covariates
    // (not a fallback to defaults - you asked for nothing, you get nothing)
    // This shouldn't happen in practice, but good to verify the behavior

    let temp_dir = tempdir()?;

    let test_df = df! {
        "eid" => ["1", "2"],
        "Sex" => [0, 1],
        "PC1" => [0.1, 0.2],
        "PC2" => [1.0, 2.0],
    }?;

    create_test_parquet(temp_dir.path(), "test_empty.parquet", test_df)?;

    let sample_ids = vec!["1".to_string(), "2".to_string()];

    // Create with empty custom covariate list
    let repo = Arc::new(ParquetCovariateRepository::new_with_covariates(
        temp_dir.path().join("test_empty.parquet"),
        sample_ids.clone(),
        Some("eid".to_string()),
        Some(Vec::new()), // Empty list
    ));

    let covariates = repo.get_covariates()?;

    // With empty custom list, should get no covariates (only eid and master_index)
    let cols: Vec<String> = covariates
        .get_column_names()
        .iter()
        .filter(|&c| c.as_str() != "eid" && c.as_str() != "master_index")
        .map(|s| s.to_string())
        .collect();

    println!("Columns with empty custom list: {:?}", cols);
    assert_eq!(
        cols.len(),
        0,
        "Empty custom list should result in no covariates"
    );

    println!("Empty custom covariates list test passed!");
    println!("   - Empty custom list correctly returns no covariates");

    Ok(())
}
