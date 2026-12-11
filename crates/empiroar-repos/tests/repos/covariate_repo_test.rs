use polars::prelude::*;
use std::error::Error;
use std::path::Path;
use tempfile::tempdir;

use empiroar_repos::covariate_repo::{
    CovariateColumnNullCount, CovariateMissingnessMetadata, CovariateRepository,
    CovariateSampleCompleteness, MissingCovariatePolicy, NullCovariateRepository,
    ParquetCovariateRepository,
};

// Helper to create test Parquet files
fn create_test_parquet(dir: &Path, name: &str, data: DataFrame) -> Result<(), Box<dyn Error>> {
    let file_path = dir.join(name);
    let file = std::fs::File::create(file_path)?;
    ParquetWriter::new(file).finish(&mut data.clone())?;
    Ok(())
}

fn assert_duplicate_error(err: &dyn Error, column: &str, n_duplicated: usize, examples: &[&str]) {
    let msg = err.to_string();
    assert!(
        msg.contains(&format!("{n_duplicated} duplicated sample ID(s)")),
        "error must count duplicated IDs: {msg}"
    );
    assert!(
        msg.contains(&format!("'{column}'")),
        "error must name the sample ID column: {msg}"
    );
    for id in examples {
        assert!(
            msg.contains(&format!("\"{id}\"")),
            "error must name {id}: {msg}"
        );
    }
    assert!(
        msg.contains("deduplicate"),
        "error must tell the user to deduplicate: {msg}"
    );
}

// ---------------------------------------------------------------------------
// sample_completeness
// ---------------------------------------------------------------------------

fn completeness_repo(
    dir: &Path,
    df: DataFrame,
    universe: Vec<String>,
    used: &[&str],
) -> Result<ParquetCovariateRepository, Box<dyn Error>> {
    completeness_repo_with_id(dir, df, universe, used, "person_id")
}

fn completeness_repo_with_id(
    dir: &Path,
    df: DataFrame,
    universe: Vec<String>,
    used: &[&str],
    sample_id_column: &str,
) -> Result<ParquetCovariateRepository, Box<dyn Error>> {
    create_test_parquet(dir, "cov.parquet", df)?;
    Ok(ParquetCovariateRepository::new_with_covariates(
        dir,
        universe,
        Some(sample_id_column.to_string()),
        Some(used.iter().map(|s| (*s).to_string()).collect()),
    ))
}

fn ids(labels: &[&str]) -> Vec<String> {
    labels.iter().map(|s| (*s).to_string()).collect()
}

/// Asserts `report`'s counts through the sidecar projection, which is how they
/// leave the crate. `column_nulls` lists every used column in order.
fn assert_counts(
    report: &CovariateSampleCompleteness,
    missing_row: usize,
    nonfinite: usize,
    column_nulls: &[(&str, usize)],
) {
    let meta = CovariateMissingnessMetadata::from(report);
    assert_eq!(
        meta.n_samples_missing_covariate_row, missing_row,
        "missing row"
    );
    assert_eq!(
        meta.n_samples_nonfinite_covariate_values, nonfinite,
        "non-finite value"
    );
    assert_eq!(
        meta.n_samples_dropped_missing_covariates,
        missing_row + nonfinite,
        "incomplete"
    );
    let expected: Vec<CovariateColumnNullCount> = column_nulls
        .iter()
        .map(|(name, n_null)| CovariateColumnNullCount {
            name: (*name).to_string(),
            n_null: *n_null,
        })
        .collect();
    assert_eq!(meta.covariate_column_null_counts, expected);
}

// Stage files are included, not submodules, so this binary's test paths stay
// `covariate_repo_test::<test>`. Included files share this module in both
// directions. They live under covariate_repo_test/ because Cargo auto-discovers
// every tests/*.rs as its own integration binary, and that binary cannot see
// the helpers defined here.
include!("covariate_repo_test/read_alignment.rs");
include!("covariate_repo_test/duplicates_delimited.rs");
include!("covariate_repo_test/error_paths.rs");
include!("covariate_repo_test/completeness.rs");
