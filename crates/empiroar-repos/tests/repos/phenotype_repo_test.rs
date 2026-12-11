use empiroar_repos::phenotype_repo::{
    detect_phenotype_type, ParquetPhenotypeRepository, ParquetWidePhenotypeRepo,
    PhenotypeRepository, PhenotypeType,
};
use ndarray::Array1;
use polars::prelude::*;
use std::error::Error;
use std::fs;
use std::path::Path;
use tempfile::tempdir;

fn create_test_phenotype_parquet(dir_path: &Path) -> Result<(), Box<dyn Error>> {
    // Create sample data with matching lengths
    let eids = Series::new(
        "eid".into(),
        &[
            "sample1", "sample1", "sample2", "sample2", "sample3", "sample3", "sample4", "sample5",
        ],
    );

    let fieldnames = Series::new(
        "FieldName".into(),
        &[
            "Phenotype1",
            "Phenotype2",
            "Phenotype1",
            "Phenotype2",
            "Phenotype1",
            "Phenotype2",
            "Phenotype1",
            "Phenotype2",
        ],
    );

    let case_controls = Series::new("CASE_CONTROL".into(), &[1, 2, 2, 1, 1, 2, 1, 1]);

    // Create DataFrame
    let mut df =
        DataFrame::new_infer_height(vec![eids.into(), fieldnames.into(), case_controls.into()])?;

    // Write parquet file
    let file_path = dir_path.join("phenotypes.parquet");
    let mut file = std::fs::File::create(file_path)?;
    ParquetWriter::new(&mut file).finish(&mut df)?;

    Ok(())
}

fn create_test_wide_phenotype_parquet(dir_path: &Path) -> Result<(), Box<dyn Error>> {
    // Create sample data in wide format
    let eids = StringChunked::new(
        "eid".into(),
        &["sample1", "sample2", "sample3", "sample4", "sample5"],
    )
    .into_series();

    let phenotype1 = Int32Chunked::new(
        "Phenotype1".into(),
        &[
            Some(1), // sample1: control
            Some(2), // sample2: case
            Some(1), // sample3: control
            Some(1), // sample4: control
            Some(1), // sample5: control
        ],
    )
    .into_series();

    let phenotype2 = Int32Chunked::new(
        "Phenotype2".into(),
        &[
            Some(2), // sample1: case
            Some(1), // sample2: control
            Some(2), // sample3: case
            Some(1), // sample4: control
            Some(1), // sample5: control
        ],
    )
    .into_series();

    // Create DataFrame with wide format
    let mut df =
        DataFrame::new_infer_height(vec![eids.into(), phenotype1.into(), phenotype2.into()])?;

    // Write parquet file
    let file_path = dir_path.join("phenotypes_wide.parquet");
    let mut file = std::fs::File::create(file_path)?;
    ParquetWriter::new(&mut file).finish(&mut df)?;

    Ok(())
}

#[test]
fn test_parquet_phenotype_repository() -> Result<(), Box<dyn Error>> {
    // Create a temporary directory
    let temp_dir = tempdir()?;
    let phenotype_dir = temp_dir.path().join("phenotypes");
    fs::create_dir_all(&phenotype_dir)?;

    // Create test phenotype data
    create_test_phenotype_parquet(&phenotype_dir)?;

    // Create ordered sample IDs in non-sequential order to test correct handling
    let ordered_sample_ids = vec![
        "sample3".to_string(),
        "sample5".to_string(),
        "sample1".to_string(),
        "sample4".to_string(),
        "sample2".to_string(),
    ];

    // Create repository
    let repo = ParquetPhenotypeRepository::new(
        &phenotype_dir,
        ordered_sample_ids,
        Some("eid".to_string()),
    );

    // Test get_binary_phenotypes
    let all_phenotypes = repo.get_binary_phenotypes()?;
    assert_eq!(all_phenotypes.len(), 2, "Should have 2 phenotypes");

    // Find phenotypes by ID
    let phenotype1 = all_phenotypes
        .iter()
        .find(|p| p.id == "Phenotype1")
        .expect("Phenotype1 should exist");

    let phenotype2 = all_phenotypes
        .iter()
        .find(|p| p.id == "Phenotype2")
        .expect("Phenotype2 should exist");

    // Verify phenotype1 has expected case count
    assert_eq!(
        phenotype1.cases.cardinality(),
        1,
        "Phenotype1 should have 1 case"
    );

    // Verify phenotype2 has expected case count
    assert_eq!(
        phenotype2.cases.cardinality(),
        2,
        "Phenotype2 should have 2 cases"
    );

    // Test get_binary_phenotypes_by_ids
    let specific_phenotypes = repo.get_binary_phenotypes_by_ids(&["Phenotype1".to_string()])?;
    assert_eq!(
        specific_phenotypes.len(),
        1,
        "Should have 1 filtered phenotype"
    );
    assert_eq!(
        specific_phenotypes[0].id, "Phenotype1",
        "Should be Phenotype1"
    );

    Ok(())
}

#[test]
fn test_wide_parquet_phenotype_repository() -> Result<(), Box<dyn Error>> {
    // Create a temporary directory
    let temp_dir = tempdir()?;
    let phenotype_dir = temp_dir.path().join("phenotypes_wide");
    fs::create_dir_all(&phenotype_dir)?;

    // Create test phenotype data in wide format
    create_test_wide_phenotype_parquet(&phenotype_dir)?;

    // Create ordered sample IDs in non-sequential order to test correct handling
    let ordered_sample_ids = vec![
        "sample3".to_string(),
        "sample5".to_string(),
        "sample1".to_string(),
        "sample4".to_string(),
        "sample2".to_string(),
    ];

    // Create repository
    let repo =
        ParquetWidePhenotypeRepo::new(&phenotype_dir, ordered_sample_ids, Some("eid".to_string()));

    // Test get_binary_phenotypes
    let all_phenotypes = repo.get_binary_phenotypes()?;
    assert_eq!(all_phenotypes.len(), 2, "Should have 2 phenotypes");

    // Find phenotypes by ID
    let phenotype1 = all_phenotypes
        .iter()
        .find(|p| p.id == "Phenotype1")
        .expect("Phenotype1 should exist");

    let phenotype2 = all_phenotypes
        .iter()
        .find(|p| p.id == "Phenotype2")
        .expect("Phenotype2 should exist");

    // Verify phenotype1 has expected case count (sample2 is a case)
    assert_eq!(
        phenotype1.cases.cardinality(),
        1,
        "Phenotype1 should have 1 case"
    );
    assert!(
        phenotype1.cases.contains(4),
        "Sample2 should be a case for Phenotype1"
    ); // Index 4 is sample2

    // Verify phenotype2 has expected case count (sample1 and sample3 are cases)
    assert_eq!(
        phenotype2.cases.cardinality(),
        2,
        "Phenotype2 should have 2 cases"
    );
    assert!(
        phenotype2.cases.contains(2),
        "Sample1 should be a case for Phenotype2"
    ); // Index 2 is sample1
    assert!(
        phenotype2.cases.contains(0),
        "Sample3 should be a case for Phenotype2"
    ); // Index 0 is sample3

    // Test get_binary_phenotypes_by_ids
    let specific_phenotypes = repo.get_binary_phenotypes_by_ids(&["Phenotype1".to_string()])?;
    assert_eq!(
        specific_phenotypes.len(),
        1,
        "Should have 1 filtered phenotype"
    );
    assert_eq!(
        specific_phenotypes[0].id, "Phenotype1",
        "Should be Phenotype1"
    );

    Ok(())
}

#[test]
fn test_custom_sample_id_column() -> Result<(), Box<dyn Error>> {
    // Create a temporary directory
    let temp_dir = tempdir()?;
    let phenotype_dir = temp_dir.path().join("phenotypes_custom");
    fs::create_dir_all(&phenotype_dir)?;

    // Create test phenotype data with custom sample ID column
    let custom_ids = Series::new(
        "subject_id".into(),
        &[
            "sample1", "sample1", "sample2", "sample2", "sample3", "sample3", "sample4", "sample5",
        ],
    );

    let fieldnames = Series::new(
        "FieldName".into(),
        &[
            "Phenotype1",
            "Phenotype2",
            "Phenotype1",
            "Phenotype2",
            "Phenotype1",
            "Phenotype2",
            "Phenotype1",
            "Phenotype2",
        ],
    );

    let case_controls = Series::new("CASE_CONTROL".into(), &[1, 2, 2, 1, 1, 2, 1, 1]);

    // Create DataFrame
    let mut df = DataFrame::new_infer_height(vec![
        custom_ids.into(),
        fieldnames.into(),
        case_controls.into(),
    ])?;

    // Write parquet file
    let file_path = phenotype_dir.join("phenotypes.parquet");
    let mut file = std::fs::File::create(file_path)?;
    ParquetWriter::new(&mut file).finish(&mut df)?;

    // Create ordered sample IDs
    let ordered_sample_ids = vec![
        "sample3".to_string(),
        "sample5".to_string(),
        "sample1".to_string(),
        "sample4".to_string(),
        "sample2".to_string(),
    ];

    // Create repository with custom sample ID column
    let repo = ParquetPhenotypeRepository::new(
        &phenotype_dir,
        ordered_sample_ids,
        Some("subject_id".to_string()),
    );

    // Test get_binary_phenotypes
    let all_phenotypes = repo.get_binary_phenotypes()?;
    assert_eq!(all_phenotypes.len(), 2, "Should have 2 phenotypes");

    // Find phenotypes by ID
    let phenotype1 = all_phenotypes
        .iter()
        .find(|p| p.id == "Phenotype1")
        .expect("Phenotype1 should exist");

    let phenotype2 = all_phenotypes
        .iter()
        .find(|p| p.id == "Phenotype2")
        .expect("Phenotype2 should exist");

    // Verify phenotype1 has expected case count
    assert_eq!(
        phenotype1.cases.cardinality(),
        1,
        "Phenotype1 should have 1 case"
    );

    // Verify phenotype2 has expected case count
    assert_eq!(
        phenotype2.cases.cardinality(),
        2,
        "Phenotype2 should have 2 cases"
    );

    Ok(())
}

#[test]
fn test_wide_custom_sample_id_column() -> Result<(), Box<dyn Error>> {
    // Create a temporary directory
    let temp_dir = tempdir()?;
    let phenotype_dir = temp_dir.path().join("phenotypes_wide_custom");
    fs::create_dir_all(&phenotype_dir)?;

    // Create sample data in wide format with custom sample ID column
    let custom_ids = StringChunked::new(
        "subject_id".into(),
        &["sample1", "sample2", "sample3", "sample4", "sample5"],
    )
    .into_series();

    let phenotype1 = Int32Chunked::new(
        "Phenotype1".into(),
        &[
            Some(1), // sample1: control
            Some(2), // sample2: case
            Some(1), // sample3: control
            Some(1), // sample4: control
            Some(1), // sample5: control
        ],
    )
    .into_series();

    let phenotype2 = Int32Chunked::new(
        "Phenotype2".into(),
        &[
            Some(2), // sample1: case
            Some(1), // sample2: control
            Some(2), // sample3: case
            Some(1), // sample4: control
            Some(1), // sample5: control
        ],
    )
    .into_series();

    // Create DataFrame with wide format
    let mut df = DataFrame::new_infer_height(vec![
        custom_ids.into(),
        phenotype1.into(),
        phenotype2.into(),
    ])?;

    // Write parquet file
    let file_path = phenotype_dir.join("phenotypes_wide.parquet");
    let mut file = std::fs::File::create(file_path)?;
    ParquetWriter::new(&mut file).finish(&mut df)?;

    // Create ordered sample IDs
    let ordered_sample_ids = vec![
        "sample3".to_string(),
        "sample5".to_string(),
        "sample1".to_string(),
        "sample4".to_string(),
        "sample2".to_string(),
    ];

    // Create repository with custom sample ID column
    let repo = ParquetWidePhenotypeRepo::new(
        &phenotype_dir,
        ordered_sample_ids,
        Some("subject_id".to_string()),
    );

    // Test get_binary_phenotypes
    let all_phenotypes = repo.get_binary_phenotypes()?;
    assert_eq!(all_phenotypes.len(), 2, "Should have 2 phenotypes");

    // Find phenotypes by ID
    let phenotype1 = all_phenotypes
        .iter()
        .find(|p| p.id == "Phenotype1")
        .expect("Phenotype1 should exist");

    let phenotype2 = all_phenotypes
        .iter()
        .find(|p| p.id == "Phenotype2")
        .expect("Phenotype2 should exist");

    // Verify phenotype1 has expected case count (sample2 is a case)
    assert_eq!(
        phenotype1.cases.cardinality(),
        1,
        "Phenotype1 should have 1 case"
    );
    assert!(
        phenotype1.cases.contains(4),
        "Sample2 should be a case for Phenotype1"
    ); // Index 4 is sample2

    // Verify phenotype2 has expected case count (sample1 and sample3 are cases)
    assert_eq!(
        phenotype2.cases.cardinality(),
        2,
        "Phenotype2 should have 2 cases"
    );
    assert!(
        phenotype2.cases.contains(2),
        "Sample1 should be a case for Phenotype2"
    ); // Index 2 is sample1
    assert!(
        phenotype2.cases.contains(0),
        "Sample3 should be a case for Phenotype2"
    ); // Index 0 is sample3

    Ok(())
}

#[test]
fn test_get_binary_non_null_sample_ids() -> Result<(), Box<dyn Error>> {
    // Create a temporary directory
    let temp_dir = tempdir()?;
    let phenotype_dir = temp_dir.path().join("phenotypes_with_missing");
    fs::create_dir_all(&phenotype_dir)?;

    // Create test data with some samples having missing data
    // Use wide format for easier testing
    let sample_ids = StringChunked::new(
        "eid".into(),
        &[
            "sample1", "sample2", "sample3", "sample4", "sample5", "sample6",
        ],
    )
    .into_series();

    let phenotype1 = Int32Chunked::new(
        "Phenotype1".into(),
        &[
            Some(1), // sample1: control (has data)
            Some(2), // sample2: case (has data)
            None,    // sample3: missing data
            Some(1), // sample4: control (has data)
            None,    // sample5: missing data
            Some(2), // sample6: case (has data)
        ],
    )
    .into_series();

    let phenotype2 = Int32Chunked::new(
        "Phenotype2".into(),
        &[
            Some(2), // sample1: case (has data)
            None,    // sample2: missing data
            None,    // sample3: missing data
            Some(1), // sample4: control (has data)
            Some(1), // sample5: control (has data) - has data in this phenotype
            None,    // sample6: missing data
        ],
    )
    .into_series();

    // Create DataFrame with wide format
    let mut df = DataFrame::new_infer_height(vec![
        sample_ids.into(),
        phenotype1.into(),
        phenotype2.into(),
    ])?;

    // Write parquet file
    let file_path = phenotype_dir.join("phenotypes_wide.parquet");
    let mut file = std::fs::File::create(file_path)?;
    ParquetWriter::new(&mut file).finish(&mut df)?;

    // Create ordered sample IDs
    let ordered_sample_ids = vec![
        "sample1".to_string(),
        "sample2".to_string(),
        "sample3".to_string(),
        "sample4".to_string(),
        "sample5".to_string(),
        "sample6".to_string(),
    ];

    // Create repository
    let repo = ParquetWidePhenotypeRepo::new(
        &phenotype_dir,
        ordered_sample_ids.clone(),
        Some("eid".to_string()),
    );

    // Test get_binary_non_null_sample_ids with both phenotypes
    let phenotype_ids = vec!["Phenotype1".to_string(), "Phenotype2".to_string()];
    let non_null_ids = repo.get_binary_non_null_sample_ids(&phenotype_ids)?;

    // Expected non-null samples:
    // - sample1: has data in both phenotypes (control, case)
    // - sample2: has data in phenotype1 only (case, missing)
    // - sample3: missing in both phenotypes - SHOULD NOT BE INCLUDED
    // - sample4: has data in both phenotypes (control, control)
    // - sample5: has data in phenotype2 only (missing, control)
    // - sample6: has data in phenotype1 only (case, missing)
    let expected_non_null = vec![
        "sample1".to_string(),
        "sample2".to_string(),
        "sample4".to_string(),
        "sample5".to_string(),
        "sample6".to_string(),
    ];

    // Sort both vectors for comparison since IndexSet preserves order but we want to ensure correctness
    let mut actual_sorted = non_null_ids.clone();
    actual_sorted.sort();
    let mut expected_sorted = expected_non_null.clone();
    expected_sorted.sort();

    assert_eq!(
        actual_sorted, expected_sorted,
        "Non-null sample IDs should match expected (excluding sample3 which has no data)"
    );

    assert_eq!(
        non_null_ids.len(),
        5,
        "Should have 5 samples with phenotype data"
    );
    assert!(
        !non_null_ids.contains(&"sample3".to_string()),
        "sample3 should not be included as it has missing data in all phenotypes"
    );

    // Test that the method returns IDs in a consistent order (IndexSet preserves order)
    let non_null_ids_second_call = repo.get_binary_non_null_sample_ids(&phenotype_ids)?;
    assert_eq!(
        non_null_ids, non_null_ids_second_call,
        "Multiple calls should return same order due to IndexSet"
    );

    // Test with empty phenotypes
    let empty_phenotypes = repo.get_binary_phenotypes_by_ids(&[])?;
    assert!(
        empty_phenotypes.is_empty(),
        "Should have no phenotypes when filtering by empty list"
    );

    // Test get_original_sample_ids for completeness
    let original_ids = repo.get_original_sample_ids();
    assert_eq!(
        original_ids.len(),
        6,
        "Should have all 6 original sample IDs"
    );
    assert_eq!(
        original_ids, &ordered_sample_ids,
        "Original sample IDs should match input"
    );

    Ok(())
}

#[test]
fn test_get_binary_non_null_sample_ids_regular_format() -> Result<(), Box<dyn Error>> {
    // Test the regular (long) format repository as well
    let temp_dir = tempdir()?;
    let phenotype_dir = temp_dir.path().join("phenotypes_regular_missing");
    fs::create_dir_all(&phenotype_dir)?;

    // Create test data in regular format with some missing data
    let eids = Series::new(
        "eid".into(),
        &[
            "sample1", "sample1", "sample2", "sample2", "sample4", "sample4",
        ], // Note: sample3 is completely missing from data, sample5 and sample6 not included
    );

    let fieldnames = Series::new(
        "FieldName".into(),
        &[
            "Phenotype1",
            "Phenotype2",
            "Phenotype1",
            "Phenotype2",
            "Phenotype1",
            "Phenotype2",
        ],
    );

    let case_controls = Series::new(
        "CASE_CONTROL".into(),
        &[1, 2, 2, 1, 1, 1], // sample1: control,case  sample2: case,control  sample4: control,control
    );

    // Create DataFrame
    let mut df =
        DataFrame::new_infer_height(vec![eids.into(), fieldnames.into(), case_controls.into()])?;

    // Write parquet file
    let file_path = phenotype_dir.join("phenotypes.parquet");
    let mut file = std::fs::File::create(file_path)?;
    ParquetWriter::new(&mut file).finish(&mut df)?;

    // Create ordered sample IDs including some that don't have data
    let ordered_sample_ids = vec![
        "sample1".to_string(),
        "sample2".to_string(),
        "sample3".to_string(), // Missing from parquet data
        "sample4".to_string(),
        "sample5".to_string(), // Missing from parquet data
    ];

    // Create repository
    let repo = ParquetPhenotypeRepository::new(
        &phenotype_dir,
        ordered_sample_ids,
        Some("eid".to_string()),
    );

    // Test get_binary_non_null_sample_ids with both phenotypes
    let phenotype_ids = vec!["Phenotype1".to_string(), "Phenotype2".to_string()];
    let non_null_ids = repo.get_binary_non_null_sample_ids(&phenotype_ids)?;

    // Expected: sample1, sample2, sample4 (sample3 and sample5 are missing)
    let expected_non_null = ["sample1", "sample2", "sample4"];

    let mut actual_sorted = non_null_ids.clone();
    actual_sorted.sort();
    let mut expected_sorted: Vec<String> =
        expected_non_null.iter().map(|s| s.to_string()).collect();
    expected_sorted.sort();

    assert_eq!(
        actual_sorted, expected_sorted,
        "Non-null sample IDs should match expected (excluding missing samples)"
    );

    assert_eq!(
        non_null_ids.len(),
        3,
        "Should have 3 samples with phenotype data"
    );
    assert!(
        !non_null_ids.contains(&"sample3".to_string()),
        "sample3 should not be included as it's missing from data"
    );
    assert!(
        !non_null_ids.contains(&"sample5".to_string()),
        "sample5 should not be included as it's missing from data"
    );

    Ok(())
}

/// Pins `ParquetWidePhenotypeRepo::get_available_phenotype_ids` to
/// `TabularSource::schema_names`: the schema of the lexicographically first
/// parquet shard, minus the sample-id column. Both shards in this fixture
/// share columns, so the result is that shard's phenotype names. Regression
/// guard for the GCS preflight path, which must not call `std::fs::read_dir`
/// on `gs://...` and crashed with `Os { code: 2 }`.
#[test]
fn test_get_available_phenotype_ids_uses_shared_discovery() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let phenotype_dir = temp_dir.path().join("phenotypes_discovery");
    fs::create_dir_all(&phenotype_dir)?;

    let shard_a_eids = StringChunked::new("eid".into(), &["sample1", "sample2"]).into_series();
    let shard_a_pheno1 = Int32Chunked::new("Phenotype1".into(), &[Some(1), Some(2)]).into_series();
    let shard_a_pheno2 = Int32Chunked::new("Phenotype2".into(), &[Some(2), Some(1)]).into_series();
    let mut shard_a = DataFrame::new_infer_height(vec![
        shard_a_eids.into(),
        shard_a_pheno1.into(),
        shard_a_pheno2.into(),
    ])?;
    let mut file_a = std::fs::File::create(phenotype_dir.join("shard_a.parquet"))?;
    ParquetWriter::new(&mut file_a).finish(&mut shard_a)?;

    let shard_b_eids = StringChunked::new("eid".into(), &["sample3", "sample4"]).into_series();
    let shard_b_pheno1 = Int32Chunked::new("Phenotype1".into(), &[Some(1), Some(1)]).into_series();
    let shard_b_pheno2 = Int32Chunked::new("Phenotype2".into(), &[Some(1), Some(2)]).into_series();
    let mut shard_b = DataFrame::new_infer_height(vec![
        shard_b_eids.into(),
        shard_b_pheno1.into(),
        shard_b_pheno2.into(),
    ])?;
    let mut file_b = std::fs::File::create(phenotype_dir.join("shard_b.parquet"))?;
    ParquetWriter::new(&mut file_b).finish(&mut shard_b)?;

    let repo = ParquetWidePhenotypeRepo::new(
        &phenotype_dir,
        vec![
            "sample1".to_string(),
            "sample2".to_string(),
            "sample3".to_string(),
            "sample4".to_string(),
        ],
        Some("eid".to_string()),
    );

    let mut available = repo.get_available_phenotype_ids()?;
    available.sort();
    assert_eq!(
        available,
        vec!["Phenotype1".to_string(), "Phenotype2".to_string()],
        "Discovery should return phenotype columns from a sharded parquet directory and exclude the sample-id column"
    );

    Ok(())
}

fn write_delimited(path: &Path, body: &str) {
    std::fs::write(path, body).unwrap();
}

fn bitmap_signature(
    bitmaps: &[empiroar_core::phenotype::PhenotypeBitmap],
) -> Vec<(String, Vec<u32>, Vec<u32>)> {
    let mut rows: Vec<_> = bitmaps
        .iter()
        .map(|bitmap| {
            (
                bitmap.id.clone(),
                bitmap.cases.iter().collect::<Vec<_>>(),
                bitmap.missing.iter().collect::<Vec<_>>(),
            )
        })
        .collect();
    rows.sort();
    rows
}

fn quantitative_signature(
    values: &std::collections::HashMap<String, (Array1<f64>, Vec<bool>)>,
) -> Vec<(String, Vec<String>, Vec<bool>)> {
    let mut rows: Vec<_> = values
        .iter()
        .map(|(id, (array, missing))| {
            let rendered = array
                .iter()
                .map(|value| {
                    if value.is_nan() {
                        "NaN".to_string()
                    } else {
                        format!("{value}")
                    }
                })
                .collect();
            (id.clone(), rendered, missing.clone())
        })
        .collect();
    rows.sort();
    rows
}

/// A parquet file, a TSV, and a CSV of the same wide table produce the same
/// bitmaps, quantitative arrays, and missing masks, including an all-null column.
#[test]
fn delimited_wide_phenotype_matches_parquet_bitmaps_and_quantitative() -> Result<(), Box<dyn Error>>
{
    let temp_dir = tempdir()?;
    let sample_ids = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];
    let requested = vec![
        "bt01".to_string(),
        "bt12".to_string(),
        "bt012".to_string(),
        "qt".to_string(),
        "all_null".to_string(),
    ];

    let eids = StringChunked::new("eid".into(), &["s1", "s2", "s3"]).into_series();
    let bt01 = Int32Chunked::new("bt01".into(), &[Some(0), Some(1), None]).into_series();
    let bt12 = Int32Chunked::new("bt12".into(), &[Some(1), Some(2), Some(1)]).into_series();
    let bt012 = Int32Chunked::new("bt012".into(), &[Some(0), Some(1), Some(2)]).into_series();
    let qt = Float64Chunked::new("qt".into(), &[Some(1.5), None, Some(2.5)]).into_series();
    let all_null = Float64Chunked::new("all_null".into(), &[None, None, None]).into_series();
    let mut df = DataFrame::new_infer_height(vec![
        eids.into(),
        bt01.into(),
        bt12.into(),
        bt012.into(),
        qt.into(),
        all_null.into(),
    ])?;
    let parquet_path = temp_dir.path().join("pheno.parquet");
    let mut file = std::fs::File::create(&parquet_path)?;
    ParquetWriter::new(&mut file).finish(&mut df)?;

    let body = "\
eid\tbt01\tbt12\tbt012\tqt\tall_null
s1\t0\t1\t0\t1.5\tNA
s2\t1\t2\t1\t\t
s3\tNA\t1\t2\t2.5\tNaN
";
    let tsv_path = temp_dir.path().join("pheno.tsv");
    write_delimited(&tsv_path, body);
    write_delimited(&temp_dir.path().join("pheno.csv"), &body.replace('\t', ","));

    let load = |path: &Path| {
        let repo = ParquetWidePhenotypeRepo::new(path, sample_ids.clone(), Some("eid".to_string()));
        repo.detect_and_load_phenotypes(&requested)
    };
    let parquet = load(&parquet_path)?;
    let tsv = load(&tsv_path)?;
    let csv = load(&temp_dir.path().join("pheno.csv"))?;

    assert_eq!(
        bitmap_signature(&parquet.binary_phenotypes),
        bitmap_signature(&tsv.binary_phenotypes)
    );
    assert_eq!(
        bitmap_signature(&parquet.binary_phenotypes),
        bitmap_signature(&csv.binary_phenotypes)
    );
    assert_eq!(
        quantitative_signature(&parquet.quantitative_phenotypes),
        quantitative_signature(&tsv.quantitative_phenotypes)
    );
    assert_eq!(
        quantitative_signature(&parquet.quantitative_phenotypes),
        quantitative_signature(&csv.quantitative_phenotypes)
    );
    // An all-null column classifies as binary 1/2 (no 0 and no 2) and is
    // returned with every sample missing, in both containers. The delimited
    // column is inferred as String and pinned to Float64 nulls before
    // classification; it is not filled with 0.0, which would be controls.
    for loaded in [&parquet, &tsv, &csv] {
        let all_null = loaded
            .binary_phenotypes
            .iter()
            .find(|bitmap| bitmap.id == "all_null")
            .expect("an all-null column is returned");
        assert!(all_null.cases.is_empty());
        assert_eq!(all_null.missing.cardinality(), sample_ids.len() as u64);
        assert!(!loaded.quantitative_phenotypes.contains_key("all_null"));
    }
    Ok(())
}

/// A non-numeric column that was not requested must not be parsed.
#[test]
fn delimited_projection_skips_non_numeric_decoy_column() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let path = temp_dir.path().join("pheno.csv");
    write_delimited(
        &path,
        "eid,bt01,qt,decoy,extra1,extra2\n\
s1,0,1.5,red,a,b\n\
s2,1,2.5,blue,c,d\n",
    );
    let repo = ParquetWidePhenotypeRepo::new(
        &path,
        vec!["s1".to_string(), "s2".to_string()],
        Some("eid".to_string()),
    );
    let loaded = repo.detect_and_load_phenotypes(&["bt01".to_string(), "qt".to_string()])?;
    assert_eq!(loaded.binary_phenotypes.len(), 1);
    assert!(loaded.quantitative_phenotypes.contains_key("qt"));
    assert!(!loaded.quantitative_phenotypes.contains_key("decoy"));
    Ok(())
}

/// GWAS loads binary columns through the bitmap entry point, not typed load.
#[test]
fn delimited_bitmap_load_casts_and_skips_unselected_text() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let path = temp_dir.path().join("pheno.csv");
    write_delimited(
        &path,
        "eid,bt01,decoy\n\
s1,0,red\n\
s2,1,blue\n\
s3,NA,green\n",
    );
    let repo = ParquetWidePhenotypeRepo::new(
        &path,
        vec!["s1".to_string(), "s2".to_string(), "s3".to_string()],
        Some("eid".to_string()),
    );
    let bitmaps = repo.get_binary_phenotypes_by_ids(&["bt01".to_string()])?;
    assert_eq!(bitmaps.len(), 1);
    assert_eq!(bitmaps[0].id, "bt01");
    assert!(bitmaps[0].cases.contains(1));
    assert!(!bitmaps[0].cases.contains(0));
    assert!(bitmaps[0].missing.contains(2));
    Ok(())
}

/// A repeated id that is not in the caller's sample list is dropped, matching parquet.
#[test]
fn delimited_duplicate_outside_ordered_samples_is_skipped() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let path = temp_dir.path().join("pheno.csv");
    write_delimited(&path, "eid,bt01\nother,0\nother,1\ns1,1\n");
    let repo =
        ParquetWidePhenotypeRepo::new(&path, vec!["s1".to_string()], Some("eid".to_string()));
    let bitmaps = repo.get_binary_phenotypes_by_ids(&["bt01".to_string()])?;
    assert_eq!(bitmaps.len(), 1);
    assert!(bitmaps[0].cases.contains(0));
    Ok(())
}

/// Disagreeing rows for a known id fail instead of keeping the last write.
#[test]
fn delimited_disagreeing_duplicate_is_an_error() {
    let temp_dir = tempdir().unwrap();
    let path = temp_dir.path().join("pheno.csv");
    write_delimited(&path, "eid,bt01\ns1,0\ns1,1\n");
    let repo =
        ParquetWidePhenotypeRepo::new(&path, vec!["s1".to_string()], Some("eid".to_string()));
    let err = repo
        .get_binary_phenotypes_by_ids(&["bt01".to_string()])
        .unwrap_err();
    let message = err.to_string();
    assert!(message.contains("duplicate sample id"));
    assert!(message.contains("s1"));
}

#[test]
fn delimited_duplicate_sample_id_is_invalid_data() {
    let temp_dir = tempdir().unwrap();
    let path = temp_dir.path().join("pheno.tsv");
    write_delimited(&path, "eid\tbt01\ns1\t0\ns1\t1\n");
    let repo =
        ParquetWidePhenotypeRepo::new(&path, vec!["s1".to_string()], Some("eid".to_string()));
    let err = repo
        .detect_and_load_phenotypes(&["bt01".to_string()])
        .unwrap_err();
    let message = err.to_string();
    assert!(message.contains("duplicate sample id"));
    assert!(message.contains("s1"));
    assert!(message.contains("pheno.tsv"));
}

#[test]
fn delimited_exact_fieldname_case_control_is_rejected() {
    let temp_dir = tempdir().unwrap();
    let path = temp_dir.path().join("long.csv");
    write_delimited(&path, "FieldName,CASE_CONTROL\nheight,1\n");
    let repo = ParquetWidePhenotypeRepo::new(&path, vec!["height".to_string()], None);
    let err = repo.get_available_phenotype_ids().unwrap_err();
    let message = err.to_string();
    assert!(message.contains("delimited long format is not supported"));
    assert!(message.contains("wide layout"));
    assert!(message.contains("long.csv"));
}

#[test]
fn wide_file_containing_fieldname_column_still_loads() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let path = temp_dir.path().join("wide.csv");
    write_delimited(&path, "eid,FieldName,height\ns1,label,1.5\n");
    let repo =
        ParquetWidePhenotypeRepo::new(&path, vec!["s1".to_string()], Some("eid".to_string()));
    let ids = repo.get_available_phenotype_ids()?;
    assert!(ids.contains(&"FieldName".to_string()));
    assert!(ids.contains(&"height".to_string()));
    let loaded = repo.detect_and_load_phenotypes(&["height".to_string()])?;
    assert!(loaded.quantitative_phenotypes.contains_key("height"));
    Ok(())
}

/// Mock repository that detects phenotypes as Quantitative but doesn't support QT loading.
/// This simulates the bug scenario where trait_types says Quantitative but data is missing.
struct MockQuantitativeDetectingRepo {
    sample_ids: Vec<String>,
    phenotypes: Vec<empiroar_core::phenotype::PhenotypeBitmap>,
}

impl empiroar_repos::phenotype_repo::PhenotypeRepository for MockQuantitativeDetectingRepo {
    fn get_binary_phenotypes(
        &self,
    ) -> Result<Vec<empiroar_core::phenotype::PhenotypeBitmap>, Box<dyn Error>> {
        Ok(self.phenotypes.clone())
    }

    fn get_binary_phenotypes_by_ids(
        &self,
        ids: &[String],
    ) -> Result<Vec<empiroar_core::phenotype::PhenotypeBitmap>, Box<dyn Error>> {
        Ok(self
            .phenotypes
            .iter()
            .filter(|p| ids.contains(&p.id))
            .cloned()
            .collect())
    }

    fn get_original_sample_ids(&self) -> &[String] {
        &self.sample_ids
    }

    // Override detect_trait_types to return Quantitative for all phenotypes
    // This simulates a repository that can detect QT but can't load them
    fn detect_trait_types(
        &self,
        ids: &[String],
    ) -> Result<
        std::collections::HashMap<String, empiroar_repos::phenotype_repo::PhenotypeType>,
        Box<dyn Error>,
    > {
        let mut result = std::collections::HashMap::new();
        for id in ids {
            // Force detection to Quantitative to test the fallback behavior
            result.insert(
                id.clone(),
                empiroar_repos::phenotype_repo::PhenotypeType::Quantitative,
            );
        }
        Ok(result)
    }

    // Default: does NOT support quantitative traits
    fn supports_quantitative_traits(&self) -> bool {
        false
    }
}

#[test]
fn test_detect_and_load_falls_back_to_binary_when_qt_not_supported() -> Result<(), Box<dyn Error>> {
    use croaring::Bitmap;
    use empiroar_core::phenotype::PhenotypeBitmap;
    use empiroar_repos::phenotype_repo::{PhenotypeRepository, PhenotypeType};

    // Create a mock repository that detects phenotypes as Quantitative
    // but doesn't support QT loading
    let sample_ids = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];

    let mut cases = Bitmap::new();
    cases.add(1); // s2 is a case

    let phenotypes = vec![PhenotypeBitmap {
        id: "QT_Phenotype".to_string(),
        cases: cases.clone(),
        missing: Bitmap::new(),
    }];

    let repo = MockQuantitativeDetectingRepo {
        sample_ids,
        phenotypes,
    };

    // Verify preconditions: detect_trait_types returns Quantitative
    let trait_types = repo.detect_trait_types(&["QT_Phenotype".to_string()])?;
    assert_eq!(
        trait_types.get("QT_Phenotype"),
        Some(&PhenotypeType::Quantitative),
        "Mock should detect as Quantitative"
    );
    assert!(
        !repo.supports_quantitative_traits(),
        "Mock should NOT support QT loading"
    );

    // The FIX: detect_and_load_phenotypes should handle this gracefully
    let result = repo.detect_and_load_phenotypes(&["QT_Phenotype".to_string()])?;

    // Verify the fix:
    // 1. Phenotype should be loaded as Binary (not missing from both collections)
    assert_eq!(
        result.binary_phenotypes.len(),
        1,
        "Phenotype should be loaded as Binary when QT not supported"
    );
    assert_eq!(
        result.binary_phenotypes[0].id, "QT_Phenotype",
        "Binary phenotype should have correct ID"
    );

    // 2. quantitative_phenotypes should be empty (QT not supported)
    assert!(
        result.quantitative_phenotypes.is_empty(),
        "QT phenotypes should be empty when not supported"
    );

    // 3. trait_types should reflect the ACTUAL loaded type (Binary), not detected type
    assert_eq!(
        result.trait_types.get("QT_Phenotype"),
        Some(&PhenotypeType::Binary),
        "trait_types should reflect Binary (actual loaded type), not Quantitative (detected type)"
    );

    Ok(())
}

/// Bug A end-to-end repro at the repository level.
///
/// Wide-format parquet input with one true binary column and one continuous QT
/// column whose integer-truncated values look like ambiguous binary
/// ({0, 2, null}) — the configuration that aborts WGR auto-detection
/// with "Ambiguous phenotype encoding". After the fix, `detect_and_load_phenotypes`
/// must succeed, place the BT in `binary_phenotypes`, the QT in
/// `quantitative_phenotypes` with continuous values preserved, and report the
/// correct types in `trait_types`.
#[test]
fn test_detect_and_load_handles_ambiguous_binary_qt_column() -> Result<(), Box<dyn Error>> {
    use empiroar_repos::phenotype_repo::PhenotypeType;

    let temp_dir = tempdir()?;
    let parquet_dir = temp_dir.path().join("ambiguous_qt");
    fs::create_dir(&parquet_dir)?;
    let parquet_path = parquet_dir.join("data.parquet");

    let ordered_sample_ids: Vec<String> = (1..=6).map(|i| format!("s{}", i)).collect();

    let eids =
        StringChunked::new("eid".into(), &["s1", "s2", "s3", "s4", "s5", "s6"]).into_series();

    // True binary column (0/1 encoding with one null).
    let bt_col = Int32Chunked::new(
        "BT".into(),
        &[Some(0), Some(1), None, Some(1), Some(0), Some(1)],
    )
    .into_series();

    // QT column whose integer-truncated values are {0, 2, null} (the failing
    // shape from C0427418-style data: continuous values in [0, 2.x] plus nulls).
    let qt_col = Float64Chunked::new(
        "QT".into(),
        &[Some(0.418), None, Some(2.0), Some(2.7), Some(1.7), None],
    )
    .into_series();

    let df = DataFrame::new_infer_height(vec![eids.into(), bt_col.into(), qt_col.into()])
        .expect("Failed to create DataFrame");
    let mut file = fs::File::create(&parquet_path)?;
    ParquetWriter::new(&mut file)
        .finish(&mut df.clone())
        .expect("Failed to write parquet file");

    let repo = ParquetWidePhenotypeRepo::new(
        &parquet_dir,
        ordered_sample_ids.clone(),
        Some("eid".to_string()),
    );

    let load_result = repo.detect_and_load_phenotypes(&["BT".to_string(), "QT".to_string()])?;

    assert_eq!(
        load_result.binary_phenotypes.len(),
        1,
        "BT column should be loaded as binary"
    );
    assert_eq!(load_result.binary_phenotypes[0].id, "BT");

    assert_eq!(
        load_result.quantitative_phenotypes.len(),
        1,
        "QT column with ambiguous-binary integer truncation should be loaded as QT, not aborted"
    );
    let (qt_values, qt_missing) = load_result
        .quantitative_phenotypes
        .get("QT")
        .expect("QT column missing from quantitative_phenotypes");
    assert!((qt_values[0] - 0.418).abs() < 1e-6);
    assert!(qt_values[1].is_nan());
    assert!((qt_values[2] - 2.0).abs() < 1e-6);
    assert!((qt_values[3] - 2.7).abs() < 1e-6);
    assert!((qt_values[4] - 1.7).abs() < 1e-6);
    assert!(qt_values[5].is_nan());
    assert_eq!(qt_missing, &vec![false, true, false, false, false, true]);

    assert_eq!(
        load_result.trait_types.get("BT"),
        Some(&PhenotypeType::Binary)
    );
    assert_eq!(
        load_result.trait_types.get("QT"),
        Some(&PhenotypeType::Quantitative)
    );

    Ok(())
}

// ---------------------------------------------------------------------------
// detect_phenotype_type — pure classification over the finite-value cardinality
// ---------------------------------------------------------------------------

#[test]
fn detect_phenotype_type_all_nan_is_quantitative() {
    // No finite values -> falls through to (None, None) -> Quantitative.
    let arr = Array1::from(vec![f64::NAN, f64::NAN, f64::NAN]);
    assert_eq!(detect_phenotype_type(&arr), PhenotypeType::Quantitative);
}

#[test]
fn detect_phenotype_type_empty_is_quantitative() {
    let arr = Array1::<f64>::zeros(0);
    assert_eq!(detect_phenotype_type(&arr), PhenotypeType::Quantitative);
}

#[test]
fn detect_phenotype_type_single_unique_value_is_quantitative() {
    // Exactly one distinct finite value -> (Some, None) -> Quantitative.
    let arr = Array1::from(vec![1.0, 1.0, 1.0]);
    assert_eq!(detect_phenotype_type(&arr), PhenotypeType::Quantitative);
}

#[test]
fn detect_phenotype_type_exactly_two_unique_values_is_binary() {
    let arr = Array1::from(vec![0.0, 1.0, 0.0, 1.0]);
    assert_eq!(detect_phenotype_type(&arr), PhenotypeType::Binary);
}

#[test]
fn detect_phenotype_type_three_unique_values_is_quantitative() {
    // A third distinct value triggers the early Quantitative return.
    let arr = Array1::from(vec![0.0, 1.0, 2.0]);
    assert_eq!(detect_phenotype_type(&arr), PhenotypeType::Quantitative);
}

#[test]
fn detect_phenotype_type_near_duplicates_within_tolerance_count_as_one() {
    // Difference below the 1e-10 tolerance is treated as the same value, so
    // this is a single unique value -> Quantitative (not Binary).
    let arr = Array1::from(vec![1.0, 1.0 + 1e-11, 1.0 - 1e-11]);
    assert_eq!(detect_phenotype_type(&arr), PhenotypeType::Quantitative);
}

#[test]
fn detect_phenotype_type_ignores_non_finite_values() {
    // INFINITY is skipped as non-finite, leaving a single finite value.
    let arr = Array1::from(vec![f64::INFINITY, 1.0, f64::NEG_INFINITY]);
    assert_eq!(detect_phenotype_type(&arr), PhenotypeType::Quantitative);

    // Two finite values plus an infinity -> Binary (infinity does not count).
    let arr2 = Array1::from(vec![f64::INFINITY, 0.0, 1.0]);
    assert_eq!(detect_phenotype_type(&arr2), PhenotypeType::Binary);
}

// ---------------------------------------------------------------------------
// Phenotype repositories over empty / missing / malformed directories
// ---------------------------------------------------------------------------

#[test]
fn wide_repo_available_ids_empty_dir_errors() {
    let temp = tempdir().unwrap();
    let empty_dir = temp.path().join("empty");
    fs::create_dir_all(&empty_dir).unwrap();

    let repo =
        ParquetWidePhenotypeRepo::new(&empty_dir, vec!["s1".to_string()], Some("eid".into()));
    let err = repo
        .get_available_phenotype_ids()
        .expect_err("empty dir must error");
    assert!(
        err.to_string()
            .contains("a directory is a parquet input; delimited cohorts are a single file"),
        "unexpected error: {err}"
    );
}

#[test]
fn wide_repo_available_ids_missing_dir_errors() {
    let temp = tempdir().unwrap();
    let missing = temp.path().join("does_not_exist");

    let repo = ParquetWidePhenotypeRepo::new(&missing, vec!["s1".to_string()], Some("eid".into()));
    let err = repo
        .get_available_phenotype_ids()
        .expect_err("missing dir must error");
    assert!(
        err.to_string().contains("Path does not exist"),
        "unexpected error: {err}"
    );
}

#[test]
fn long_repo_binary_phenotypes_empty_dir_errors() {
    let temp = tempdir().unwrap();
    let empty_dir = temp.path().join("empty");
    fs::create_dir_all(&empty_dir).unwrap();

    let repo =
        ParquetPhenotypeRepository::new(&empty_dir, vec!["s1".to_string()], Some("eid".into()));
    let err = repo
        .get_binary_phenotypes()
        .expect_err("empty dir must error");
    assert!(
        err.to_string()
            .contains("No parquet files found in directory"),
        "unexpected error: {err}"
    );
}

#[test]
fn long_repo_binary_phenotypes_missing_dir_errors() {
    let temp = tempdir().unwrap();
    let missing = temp.path().join("does_not_exist");

    let repo =
        ParquetPhenotypeRepository::new(&missing, vec!["s1".to_string()], Some("eid".into()));
    let err = repo
        .get_binary_phenotypes()
        .expect_err("missing dir must error");
    assert!(
        err.to_string()
            .contains("Path is neither a file nor a directory"),
        "unexpected error: {err}"
    );
}

#[test]
fn wide_repo_malformed_parquet_errors() {
    let temp = tempdir().unwrap();
    let dir = temp.path().join("malformed");
    fs::create_dir_all(&dir).unwrap();
    // A file with a .parquet extension but non-parquet bytes: discovery accepts
    // it by extension, then the scan fails.
    fs::write(dir.join("bad.parquet"), b"this is not parquet").unwrap();

    let repo = ParquetWidePhenotypeRepo::new(&dir, vec!["s1".to_string()], Some("eid".into()));
    let err = repo
        .get_binary_phenotypes()
        .expect_err("malformed parquet must error");
    // The identity loader surfaces a read/parse failure; the message varies with
    // where the lazy scan first materializes, so assert it is a parquet failure.
    let msg = err.to_string();
    assert!(
        msg.contains("parquet") || msg.contains("Parquet"),
        "expected a parquet read error, got: {msg}"
    );
}

#[test]
fn get_binary_non_null_sample_ids_empty_ids_returns_empty() {
    let temp = tempdir().unwrap();
    let dir = temp.path().join("wide");
    fs::create_dir_all(&dir).unwrap();
    create_test_wide_phenotype_parquet(&dir).unwrap();

    let repo = ParquetWidePhenotypeRepo::new(
        &dir,
        vec!["sample1".to_string(), "sample2".to_string()],
        Some("eid".into()),
    );
    // No phenotypes requested -> early Ok(empty) return, no error.
    let ids = repo.get_binary_non_null_sample_ids(&[]).unwrap();
    assert!(ids.is_empty());
}

// ---------------------------------------------------------------------------
// Streamed availability over a sharded wide table
// ---------------------------------------------------------------------------

const SHARDED_N: usize = 40;

fn sharded_sample_ids() -> Vec<String> {
    (0..SHARDED_N).map(|i| format!("S{i}")).collect()
}

/// Two shards over disjoint samples: `a` holds S0..S30, `b` holds S30..S40
/// and one column `a` lacks. `bt` uses the 0/1 encoding with nulls, `qt`
/// has a null and a NaN, and S39 has no value in any column.
fn write_sharded_wide_table(dir: &Path) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(dir)?;
    let ids = sharded_sample_ids();
    let bt = |i: usize| (i % 7 != 3).then_some(f64::from(u8::from(i.is_multiple_of(3))));
    let qt = |i: usize| match i {
        8 => None,
        9 => Some(f64::NAN),
        _ => Some(i as f64 * 0.25),
    };
    let mut shard_a = df!(
        "eid" => &ids[..30],
        "bt" => (0..30).map(bt).collect::<Vec<_>>(),
        "qt" => (0..30).map(qt).collect::<Vec<_>>(),
    )?;
    let mut shard_b = df!(
        "eid" => &ids[30..],
        "bt" => (30..SHARDED_N).map(|i| (i != 39).then(|| bt(i)).flatten()).collect::<Vec<_>>(),
        "qt" => (30..SHARDED_N).map(|i| (i != 39).then(|| qt(i)).flatten()).collect::<Vec<_>>(),
        "only_b" => (30..SHARDED_N).map(|i| (i != 39).then_some(f64::from(u8::from(i % 2 == 0)))).collect::<Vec<_>>(),
    )?;
    ParquetWriter::new(fs::File::create(dir.join("a.parquet"))?).finish(&mut shard_a)?;
    ParquetWriter::new(fs::File::create(dir.join("b.parquet"))?).finish(&mut shard_b)?;
    Ok(())
}

fn sharded_repo(dir: &Path) -> ParquetWidePhenotypeRepo {
    ParquetWidePhenotypeRepo::new(dir, sharded_sample_ids(), Some("eid".into()))
}

fn requested() -> Vec<String> {
    ["bt", "qt", "only_b"].map(String::from).to_vec()
}

/// The availability stream and every later slice load share one open
/// table: within the scan budget each shard's scan is opened once for the
/// run, however many loads follow.
#[test]
fn wide_repo_opens_each_shard_scan_once() -> Result<(), Box<dyn Error>> {
    use empiroar_repos::phenotype_repo::load_phenotypes;
    use empiroar_repos::sample_intersection::PhenotypeAvailability;

    let temp = tempdir()?;
    let dir = temp.path().join("wide");
    write_sharded_wide_table(&dir)?;
    let repo = sharded_repo(&dir);
    assert_eq!(
        repo.get_available_phenotype_ids()?,
        requested(),
        "discovery lists every shard's columns, in first-seen order"
    );
    assert_eq!(
        repo.scans_opened(),
        2,
        "discovery opens and keeps each shard's scan"
    );

    PhenotypeAvailability::stream(&repo, &requested(), None, SHARDED_N, Vec::new())?;
    for id in requested() {
        let slice = load_phenotypes(&repo, std::slice::from_ref(&id), None)?;
        assert_eq!(slice.trait_types.len(), 1, "{id}");
    }
    let explicit = load_phenotypes(
        &repo,
        &requested()[1..2],
        Some(&PhenotypeType::Quantitative),
    )?;
    assert_eq!(explicit.quantitative_phenotypes.len(), 1);
    assert_eq!(repo.scans_opened(), 2, "one scan per shard");
    Ok(())
}

/// An explicit quantitative load over row shards has a value for every
/// shard's samples; a stored NaN is missing, as under auto-detection.
#[test]
fn explicit_quantitative_load_keeps_every_row_shards_samples() -> Result<(), Box<dyn Error>> {
    use empiroar_repos::phenotype_repo::load_phenotypes;

    let temp = tempdir()?;
    let dir = temp.path().join("wide");
    write_sharded_wide_table(&dir)?;
    let loaded = load_phenotypes(
        &sharded_repo(&dir),
        &["qt".to_string()],
        Some(&PhenotypeType::Quantitative),
    )?;
    let (_, missing) = &loaded.quantitative_phenotypes["qt"];
    let present: Vec<usize> = (0..SHARDED_N).filter(|&i| !missing[i]).collect();
    let expected: Vec<usize> = (0..SHARDED_N)
        .filter(|&i| ![8, 9, 39].contains(&i))
        .collect();
    assert_eq!(present, expected, "S8 null, S9 NaN, S39 absent");
    Ok(())
}

/// `take_unobserved` removes, under every trait rule, the columns no listed
/// sample has a value for, from the loaded data and the trait types, and
/// keeps every column with one observed sample.
#[test]
fn take_unobserved_removes_columns_without_a_listed_value() -> Result<(), Box<dyn Error>> {
    use empiroar_repos::phenotype_repo::load_phenotypes;

    let temp = tempdir()?;
    let path = temp.path().join("pheno.parquet");
    let mut frame = df!(
        "eid" => ["s1", "s2", "unlisted"],
        "bt" => [Some(1.0), None, Some(0.0)],
        "bt_empty" => [None, None, Some(1.0)],
        "qt_empty" => [None, Some(f64::NAN), Some(2.5)],
    )?;
    ParquetWriter::new(fs::File::create(&path)?).finish(&mut frame)?;
    let repo = ParquetWidePhenotypeRepo::new(
        &path,
        vec!["s1".to_string(), "s2".to_string()],
        Some("eid".to_string()),
    );
    let requested: Vec<String> = ["bt", "bt_empty", "qt_empty"].map(String::from).to_vec();
    for rule in [None, Some(PhenotypeType::Quantitative)] {
        let mut loaded = load_phenotypes(&repo, &requested, rule.as_ref())?;
        assert_eq!(loaded.trait_types.len(), 3, "{rule:?}: every column loads");
        assert_eq!(
            loaded.take_unobserved(2),
            ["bt_empty", "qt_empty"],
            "{rule:?}"
        );
        let ids: Vec<&String> = loaded.trait_types.keys().collect();
        assert_eq!(ids, ["bt"], "{rule:?}");
        let kept = loaded.binary_phenotypes.len() + loaded.quantitative_phenotypes.len();
        assert_eq!(kept, 1, "{rule:?}");
    }
    let mut binary = load_phenotypes(&repo, &requested[..2], Some(&PhenotypeType::Binary))?;
    assert_eq!(binary.take_unobserved(2), ["bt_empty"]);
    assert_eq!(binary.binary_phenotypes.len(), 1);
    Ok(())
}

fn overwrite_trailing_magic(path: &Path) -> Result<(), Box<dyn Error>> {
    use std::io::{Seek, SeekFrom, Write};
    let mut file = fs::OpenOptions::new().write(true).open(path)?;
    file.seek(SeekFrom::End(-4))?;
    file.write_all(b"XXXX")?;
    Ok(())
}

/// Black-box footer reuse: after one load, both shards' footers are made
/// unreadable. A later load of another column still succeeds, which it can
/// only do from the footers the first load parsed; a new repository fails.
#[test]
fn a_later_load_reads_columns_through_the_parsed_footers() -> Result<(), Box<dyn Error>> {
    use empiroar_repos::phenotype_repo::load_phenotypes;

    let temp = tempdir()?;
    let dir = temp.path().join("wide");
    write_sharded_wide_table(&dir)?;
    let repo = sharded_repo(&dir);
    load_phenotypes(&repo, &["bt".to_string()], None)?;
    overwrite_trailing_magic(&dir.join("a.parquet"))?;
    overwrite_trailing_magic(&dir.join("b.parquet"))?;

    let later = load_phenotypes(&repo, &["qt".to_string(), "only_b".to_string()], None)?;
    assert_eq!(later.trait_types.len(), 2);
    let (_, qt_missing) = &later.quantitative_phenotypes["qt"];
    assert_eq!(
        qt_missing.iter().filter(|m| **m).count(),
        3,
        "S8 null, S9 NaN, S39 absent"
    );
    assert!(load_phenotypes(&sharded_repo(&dir), &["qt".to_string()], None).is_err());
    Ok(())
}
