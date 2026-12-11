#[test]
fn test_sample_completeness_missing_row() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let df = df! {
        "person_id" => ["s1", "s2"],
        "age" => [30.0, 40.0],
        "PC1" => [0.1, 0.2],
    }?;
    let universe = ids(&["s1", "s2", "s3"]);
    let repo = completeness_repo(temp_dir.path(), df, universe.clone(), &["age", "PC1"])?;

    let report = repo.sample_completeness(&universe, &ids(&["age", "PC1"]))?;

    assert_eq!(report.complete_ids(), ids(&["s1", "s2"]));
    assert!(!report.is_complete());
    assert_counts(&report, 1, 0, &[("age", 1), ("PC1", 1)]);
    Ok(())
}

#[test]
fn test_sample_completeness_parquet_null() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let df = df! {
        "person_id" => ["s1", "s2", "s3"],
        "age" => [Some(30.0), None, Some(50.0)],
        "PC1" => [Some(0.1), Some(0.2), Some(0.3)],
    }?;
    let universe = ids(&["s1", "s2", "s3"]);
    let repo = completeness_repo(temp_dir.path(), df, universe.clone(), &["age", "PC1"])?;

    let report = repo.sample_completeness(&universe, &ids(&["age", "PC1"]))?;

    assert_eq!(report.complete_ids(), ids(&["s1", "s3"]));
    assert_counts(&report, 0, 1, &[("age", 1), ("PC1", 0)]);
    Ok(())
}

#[test]
fn test_sample_completeness_nan() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let df = df! {
        "person_id" => ["s1", "s2", "s3"],
        "age" => [30.0, f64::NAN, 50.0],
        "PC1" => [0.1, 0.2, 0.3],
    }?;
    let universe = ids(&["s1", "s2", "s3"]);
    let repo = completeness_repo(temp_dir.path(), df, universe.clone(), &["age", "PC1"])?;

    let report = repo.sample_completeness(&universe, &ids(&["age", "PC1"]))?;

    assert_eq!(report.complete_ids(), ids(&["s1", "s3"]));
    assert_counts(&report, 0, 1, &[("age", 1), ("PC1", 0)]);
    Ok(())
}

#[test]
fn test_sample_completeness_inf() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let df = df! {
        "person_id" => ["s1", "s2", "s3"],
        "age" => [30.0, f64::INFINITY, 50.0],
        "PC1" => [0.1, 0.2, 0.3],
    }?;
    let universe = ids(&["s1", "s2", "s3"]);
    let repo = completeness_repo(temp_dir.path(), df, universe.clone(), &["age", "PC1"])?;

    let report = repo.sample_completeness(&universe, &ids(&["age", "PC1"]))?;

    assert_eq!(report.complete_ids(), ids(&["s1", "s3"]));
    assert_counts(&report, 0, 1, &[("age", 1), ("PC1", 0)]);
    Ok(())
}

/// s1 complete, s2 without a covariate row, s3 with a null age.
fn mixed_completeness(dir: &Path) -> Result<CovariateSampleCompleteness, Box<dyn Error>> {
    let df = df! {
        "person_id" => ["s1", "s3"],
        "age" => [Some(30.0), None],
        "PC1" => [Some(0.1), Some(0.2)],
    }?;
    let universe = ids(&["s1", "s2", "s3"]);
    let repo = completeness_repo(dir, df, universe.clone(), &["age", "PC1"])?;
    repo.sample_completeness(&universe, &ids(&["age", "PC1"]))
}

#[test]
fn test_sample_completeness_mixed() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let report = mixed_completeness(temp_dir.path())?;

    assert_eq!(report.complete_ids(), ids(&["s1"]));
    assert_counts(&report, 1, 1, &[("age", 2), ("PC1", 1)]);
    Ok(())
}

#[test]
fn test_sample_completeness_missing_row_counts_in_every_column() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let df = df! {
        "person_id" => ["s1"],
        "age" => [30.0],
        "PC1" => [0.1],
        "PC2" => [1.0],
    }?;
    let universe = ids(&["s1", "s_missing"]);
    let used = ids(&["age", "PC1", "PC2"]);
    let repo = completeness_repo(
        temp_dir.path(),
        df,
        universe.clone(),
        &["age", "PC1", "PC2"],
    )?;

    let report = repo.sample_completeness(&universe, &used)?;

    assert_eq!(report.complete_ids(), ids(&["s1"]));
    assert_counts(&report, 1, 0, &[("age", 1), ("PC1", 1), ("PC2", 1)]);
    Ok(())
}

#[test]
fn test_sample_completeness_restrict_to() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let report = mixed_completeness(temp_dir.path())?;

    let restricted = report.restrict_to(&ids(&["s1", "s3"]));
    assert_eq!(restricted.complete_ids(), ids(&["s1"]));
    assert_counts(&restricted, 0, 1, &[("age", 1), ("PC1", 0)]);

    let only_missing = report.restrict_to(&ids(&["s2"]));
    assert!(only_missing.complete_ids().is_empty());
    assert_counts(&only_missing, 1, 0, &[("age", 1), ("PC1", 1)]);

    let only_complete = report.restrict_to(&ids(&["s3", "s1"]));
    assert_eq!(
        only_complete.complete_ids(),
        ids(&["s1"]),
        "complete_ids must preserve subset order"
    );

    drop(temp_dir);
    let after_drop = report.restrict_to(&ids(&["s1"]));
    assert_eq!(after_drop.complete_ids(), ids(&["s1"]));
    assert!(after_drop.is_complete());
    Ok(())
}

#[test]
fn test_sample_completeness_null_repository_all_complete() -> Result<(), Box<dyn Error>> {
    let universe = ids(&["s1", "s2", "s3"]);
    let repo = NullCovariateRepository::new(universe.clone(), "person_id");

    let report = repo.sample_completeness(&universe, &ids(&["age", "PC1"]))?;

    assert_eq!(report.complete_ids(), universe);
    assert!(report.is_complete());
    assert_counts(&report, 0, 0, &[("age", 0), ("PC1", 0)]);
    Ok(())
}

#[test]
fn test_missing_covariate_policy_error_vs_drop() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let report = mixed_completeness(temp_dir.path())?;
    assert!(!report.is_complete());

    assert_eq!(
        MissingCovariatePolicy::from_allow_missing(false),
        MissingCovariatePolicy::ErrorOnIncomplete
    );
    assert_eq!(
        MissingCovariatePolicy::from_allow_missing(true),
        MissingCovariatePolicy::DropIncomplete
    );

    MissingCovariatePolicy::ErrorOnIncomplete
        .resolve_for(&["set_a"], report.clone())
        .expect_err("ErrorOnIncomplete must fail on an incomplete sample");

    let cohort = MissingCovariatePolicy::DropIncomplete
        .resolve_for(&["set_a"], report.clone())
        .expect("DropIncomplete must keep complete samples");
    assert_eq!(cohort.sample_ids(), report.complete_ids());
    assert_eq!(
        CovariateMissingnessMetadata::from(&cohort),
        CovariateMissingnessMetadata::from(&report),
        "the cohort records the report it was resolved from"
    );
    assert_eq!(cohort.into_sample_ids(), ids(&["s1"]));
    Ok(())
}

#[test]
fn test_complete_report_resolves_under_either_policy() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let complete = mixed_completeness(temp_dir.path())?.restrict_to(&ids(&["s1"]));

    for policy in [
        MissingCovariatePolicy::ErrorOnIncomplete,
        MissingCovariatePolicy::DropIncomplete,
    ] {
        let cohort = policy.resolve_for(&[], complete.clone())?;
        assert_eq!(cohort.sample_ids(), ids(&["s1"]), "{policy:?}");
    }
    Ok(())
}

#[test]
fn test_sample_completeness_empty_used_columns() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let df = df! {
        "person_id" => ["s1"],
        "age" => [30.0],
    }?;
    let universe = ids(&["s1", "s_missing"]);
    let repo = completeness_repo(temp_dir.path(), df, universe.clone(), &["age"])?;

    let report = repo.sample_completeness(&universe, &[])?;

    assert_eq!(report.complete_ids(), universe);
    assert!(report.is_complete());
    assert_counts(&report, 0, 0, &[]);
    Ok(())
}

/// Nothing is dropped under the default policy, so the error counts
/// incomplete samples. Sample IDs are never listed.
#[test]
fn test_incomplete_covariates_error_display() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let report = mixed_completeness(temp_dir.path())?;

    let err = MissingCovariatePolicy::ErrorOnIncomplete
        .resolve_for(&["set_a"], report)
        .expect_err("incomplete samples must error by default");
    assert_eq!(
        err.to_string(),
        "Incomplete covariates for sample set 'set_a': 2 incomplete samples \
         (1 missing covariate row, 1 non-finite covariate values). \
         Per-column null counts: age=2, PC1=1. Remaining complete samples: 1. \
         Set --allow-missing-covariates to drop incomplete samples."
    );
    Ok(())
}

#[test]
fn test_incomplete_covariates_error_names_every_sample_set() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let report = mixed_completeness(temp_dir.path())?;

    let msg = MissingCovariatePolicy::ErrorOnIncomplete
        .resolve_for(&["A", "B"], report)
        .expect_err("incomplete samples must error by default")
        .to_string();
    assert!(
        msg.starts_with("Incomplete covariates for sample sets 'A', 'B': 2 incomplete samples"),
        "error must name every attributed sample set: {msg}"
    );
    Ok(())
}

#[test]
fn test_sample_completeness_string_covariate_is_error() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let df = df! {
        "person_id" => ["s1", "s2"],
        "Sex" => ["M", "F"],
    }?;
    let universe = ids(&["s1", "s2"]);
    let repo = completeness_repo(temp_dir.path(), df, universe.clone(), &["Sex"])?;

    let err = repo
        .validate_covariates()
        .expect_err("string covariate must fail at validation");
    let msg = err.to_string();
    assert!(
        msg.contains("not numeric"),
        "validation must name the dtype problem: {msg}"
    );
    assert!(
        msg.contains("Sex"),
        "validation must name the column: {msg}"
    );

    let err = repo
        .sample_completeness(&universe, &ids(&["Sex"]))
        .expect_err("string covariate must not be laundered into nulls");
    let msg = err.to_string();
    assert!(
        msg.contains("not numeric") || msg.contains("cannot be used in the design matrix"),
        "completeness must fail loudly on a string column: {msg}"
    );
    assert!(
        msg.contains("Sex"),
        "completeness must name the column: {msg}"
    );
    Ok(())
}

#[test]
fn test_parquet_repository_reads_files_once() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let cov_dir = temp_dir.path().join("cov");
    std::fs::create_dir_all(&cov_dir)?;
    let df = df! {
        "person_id" => ["s1", "s2", "s3"],
        "age" => [Some(30.0), None, Some(50.0)],
    }?;
    let universe = ids(&["s1", "s2", "s3", "s4"]);
    let repo = completeness_repo(&cov_dir, df, universe.clone(), &["age"])?;

    assert_eq!(repo.get_available_sample_ids()?, ids(&["s1", "s2", "s3"]));
    std::fs::remove_dir_all(&cov_dir)?;

    let report = repo.sample_completeness(&universe, &ids(&["age"]))?;
    assert_eq!(report.complete_ids(), ids(&["s1", "s3"]));
    assert_counts(&report, 1, 1, &[("age", 2)]);
    assert_eq!(
        repo.get_aligned_covariates(&ids(&["s3", "s1"]))?.height(),
        2
    );
    assert_eq!(repo.get_covariates()?.height(), 3);

    let fresh = ParquetCovariateRepository::new_with_covariates(
        &cov_dir,
        universe,
        Some("person_id".to_string()),
        Some(ids(&["age"])),
    );
    assert!(
        fresh.get_available_sample_ids().is_err(),
        "a repository that never loaded must still need the files"
    );
    Ok(())
}

#[test]
fn test_parquet_repository_does_not_cache_load_errors() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let cov_dir = temp_dir.path().join("cov");
    std::fs::create_dir_all(&cov_dir)?;
    let repo = ParquetCovariateRepository::new_with_covariates(
        &cov_dir,
        ids(&["s1"]),
        Some("person_id".to_string()),
        Some(ids(&["age"])),
    );
    assert!(repo.get_available_sample_ids().is_err());

    create_test_parquet(
        &cov_dir,
        "cov.parquet",
        df! { "person_id" => ["s1"], "age" => [30.0] }?,
    )?;
    assert_eq!(repo.get_available_sample_ids()?, ids(&["s1"]));
    Ok(())
}

#[test]
fn test_sample_completeness_boolean_covariate_is_complete() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let df = df! {
        "person_id" => ["s1", "s2"],
        "Sex" => [true, false],
    }?;
    let universe = ids(&["s1", "s2"]);
    let repo = completeness_repo(temp_dir.path(), df, universe.clone(), &["Sex"])?;

    assert_eq!(repo.validate_covariates()?.found, ids(&["Sex"]));
    let report = repo.sample_completeness(&universe, &ids(&["Sex"]))?;
    assert_eq!(report.complete_ids(), universe);
    assert!(report.is_complete());

    let aligned = repo.get_aligned_covariates(&universe)?;
    let sex: Vec<Option<f64>> = aligned
        .column("Sex")?
        .cast(&DataType::Float64)?
        .f64()?
        .iter()
        .collect();
    assert_eq!(sex, vec![Some(1.0), Some(0.0)]);
    Ok(())
}

fn covariate_names(df: &DataFrame) -> Vec<String> {
    df.get_column_names()
        .iter()
        .map(|name| name.to_string())
        .filter(|name| name != "eid" && name != "person_id" && name != "master_index")
        .collect()
}

/// Omitting the covariate list uses every non-id column, including columns
/// outside the old default list.
#[test]
fn omitted_covariate_list_uses_every_non_id_column() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let test_df = df! {
        "eid" => [1, 2, 3, 4],
        "Sex" => [0, 1, 0, 1],
        "PC1" => [0.1, 0.2, 0.3, 0.4],
        "EstimatedAge" => [30.0, 40.0, 50.0, 60.0],
        "BMI" => [22.0, 23.0, 24.0, 25.0],
        "noise" => [1.0, 2.0, 3.0, 4.0],
    }?;
    create_test_parquet(temp_dir.path(), "wide.parquet", test_df)?;

    let repo = ParquetCovariateRepository::new(
        temp_dir.path(),
        vec!["1".into(), "2".into(), "3".into(), "4".into()],
        Some("eid".to_string()),
    );

    let validation = repo.validate_covariates()?;
    assert!(
        validation.missing.is_empty(),
        "an omitted list has nothing to report missing: {:?}",
        validation.missing
    );
    let mut found = validation.found.clone();
    found.sort();
    assert_eq!(
        found,
        vec![
            "BMI".to_string(),
            "EstimatedAge".to_string(),
            "PC1".to_string(),
            "Sex".to_string(),
            "noise".to_string(),
        ]
    );

    let mut loaded = covariate_names(&repo.get_covariates()?);
    loaded.sort();
    assert_eq!(loaded, found);
    Ok(())
}

/// FID, IID, and the other id aliases stay out of the design even when they
/// are not the configured sample-id column.
#[test]
fn omitted_covariate_list_skips_id_aliases() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let test_df = df! {
        "person_id" => ["s1", "s2"],
        "FID" => ["f1", "f2"],
        "IID" => ["i1", "i2"],
        "eid" => ["e1", "e2"],
        "age" => [30.0, 40.0],
    }?;
    create_test_parquet(temp_dir.path(), "ids.parquet", test_df)?;

    let repo = ParquetCovariateRepository::new(
        temp_dir.path(),
        vec!["s1".into(), "s2".into()],
        Some("person_id".to_string()),
    );

    assert_eq!(repo.validate_covariates()?.found, vec!["age".to_string()]);
    let loaded = covariate_names(&repo.get_covariates()?);
    assert_eq!(loaded, vec!["age".to_string()]);
    Ok(())
}

/// A stray string column is an error that names the column and the
/// `--covariates` remedy. It is not dropped.
#[test]
fn omitted_list_rejects_non_numeric_column_by_name() {
    let temp_dir = tempdir().unwrap();
    let test_df = df! {
        "eid" => ["s1", "s2"],
        "age" => [30.0, 40.0],
        "batch" => ["A", "B"],
    }
    .unwrap();
    create_test_parquet(temp_dir.path(), "mixed.parquet", test_df).unwrap();

    let repo = ParquetCovariateRepository::new(
        temp_dir.path(),
        vec!["s1".into(), "s2".into()],
        Some("eid".to_string()),
    );

    let message = repo.validate_covariates().unwrap_err().to_string();
    assert!(message.contains("batch"), "{message}");
    assert!(message.contains("--covariates"), "{message}");
}

/// A requested column that is absent changes the design, so it is an error
/// rather than a warning that continues on the intersection.
#[test]
fn requested_missing_covariate_is_an_error() {
    let temp_dir = tempdir().unwrap();
    let test_df = df! {
        "eid" => [1, 2],
        "PC1" => [0.1, 0.2],
        "Sex" => [0, 1],
    }
    .unwrap();
    create_test_parquet(temp_dir.path(), "partial.parquet", test_df).unwrap();

    let repo = ParquetCovariateRepository::new_with_covariates(
        temp_dir.path(),
        vec!["1".into(), "2".into()],
        Some("eid".to_string()),
        Some(vec!["PC1".into(), "TypoCol".into(), "Sex".into()]),
    );

    let message = repo.validate_covariates().unwrap_err().to_string();
    assert!(message.contains("TypoCol"), "{message}");
    assert!(
        repo.get_covariates().is_err(),
        "a missing requested column must fail the load, not shrink the design"
    );
}

/// An explicit id alias must not be recorded as used and then dropped, or
/// fitted, depending on the caller.
#[test]
fn requested_id_alias_is_an_error() {
    let temp_dir = tempdir().unwrap();
    let test_df = df! {
        "person_id" => ["s1", "s2"],
        "FID" => [1.0, 2.0],
        "age" => [30.0, 40.0],
    }
    .unwrap();
    create_test_parquet(temp_dir.path(), "ids.parquet", test_df).unwrap();

    let repo = ParquetCovariateRepository::new_with_covariates(
        temp_dir.path(),
        vec!["s1".into(), "s2".into()],
        Some("person_id".to_string()),
        Some(vec!["FID".into(), "age".into()]),
    );

    let message = repo.validate_covariates().unwrap_err().to_string();
    assert!(message.contains("FID"), "{message}");
    assert!(message.contains("--covariates"), "{message}");
    assert!(repo.get_covariates().is_err());
}

#[test]
fn test_sample_completeness_null_boolean_is_incomplete() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let df = df! {
        "person_id" => ["s1", "s2", "s3"],
        "Sex" => [Some(true), None, Some(false)],
    }?;
    let universe = ids(&["s1", "s2", "s3"]);
    let repo = completeness_repo(temp_dir.path(), df, universe.clone(), &["Sex"])?;

    let report = repo.sample_completeness(&universe, &ids(&["Sex"]))?;

    assert_eq!(report.complete_ids(), ids(&["s1", "s3"]));
    assert_counts(&report, 0, 1, &[("Sex", 1)]);
    Ok(())
}

#[test]
fn test_sample_completeness_numeric_string_covariate_is_error() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let df = df! {
        "person_id" => ["s1", "s2"],
        "age" => ["30", "40"],
    }?;
    let universe = ids(&["s1", "s2"]);
    let repo = completeness_repo(temp_dir.path(), df, universe.clone(), &["age"])?;

    let err = repo
        .sample_completeness(&universe, &ids(&["age"]))
        .expect_err("numeric values stored as strings must not be parsed");
    assert!(err.to_string().contains("age"), "unexpected error: {err}");
    Ok(())
}

/// A universe disjoint from the file must not report every sample as a missing
/// row; the duplicate must not be masked by that fallback.
#[test]
fn test_sample_completeness_duplicate_outside_universe_is_an_error() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let df = df! {
        "person_id" => ["s1", "s1"],
        "age" => [30.0, 31.0],
    }?;
    let repo = completeness_repo(temp_dir.path(), df, ids(&["s1"]), &["age"])?;

    let err = repo
        .sample_completeness(&ids(&["zz"]), &ids(&["age"]))
        .expect_err("a duplicated covariate ID is an error regardless of the universe");
    assert_duplicate_error(err.as_ref(), "person_id", 1, &["s1"]);
    Ok(())
}

#[test]
fn test_sample_completeness_custom_sample_id_column() -> Result<(), Box<dyn Error>> {
    let temp_dir = tempdir()?;
    let df = df! {
        "subject_id" => ["s1", "s2", "s3"],
        "age" => [Some(30.0), None, Some(50.0)],
        "PC1" => [Some(0.1), Some(0.2), Some(0.3)],
    }?;
    let universe = ids(&["s1", "s2", "s3"]);
    let repo = completeness_repo_with_id(
        temp_dir.path(),
        df,
        universe.clone(),
        &["age", "PC1"],
        "subject_id",
    )?;

    assert_eq!(repo.sample_id_column(), "subject_id");
    let report = repo.sample_completeness(&universe, &ids(&["age", "PC1"]))?;

    assert_eq!(report.complete_ids(), ids(&["s1", "s3"]));
    assert_counts(&report, 0, 1, &[("age", 1), ("PC1", 0)]);
    Ok(())
}
