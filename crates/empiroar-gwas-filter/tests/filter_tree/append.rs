#[test]
fn error_if_exists_refuses_an_existing_output_partition_before_writing() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    tree(&input, &[("ss", "pheno", "1", &standard_rows())]);
    let output = tmp.path().join("out");
    let existing = output.join("phenotype_id=pheno");
    fs::create_dir_all(&existing).unwrap();
    fs::write(existing.join("already.parquet"), b"not-replaced").unwrap();
    let err = run(&input, &output, None, None, None, None, None).unwrap_err();
    assert!(matches!(err, FilterError::Io { .. }));
    assert_eq!(
        fs::read(existing.join("already.parquet")).unwrap(),
        b"not-replaced"
    );
    assert!(parquet_files(&output)
        .iter()
        .all(|path| path.ends_with("already.parquet")));
}

#[test]
fn sidecar_prefix_and_counts_match_files_written() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    tree(
        &input,
        &[
            ("ss", "bmi", "1", &standard_rows()),
            ("ss", "sbp", "1", &standard_rows()),
        ],
    );
    let output = tmp.path().join("out");
    let summary = run(&input, &output, None, None, None, None, None).unwrap();
    let files = parquet_files(&output);
    assert_eq!(summary.files_written, files.len() as u64);
    assert_eq!(summary.rows_kept, 4);
    let metadata = output.join("metadata");
    let sidecars: Vec<PathBuf> = fs::read_dir(&metadata)
        .unwrap()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("jsonl"))
        .collect();
    assert_eq!(sidecars.len(), 1);
    let name = sidecars[0].file_name().unwrap().to_string_lossy();
    assert!(name.starts_with("gwas_filter_run__"));
    let body = fs::read_to_string(&sidecars[0]).unwrap();
    assert!(
        body.contains("\"analysis_type\":\"gwas_filter\"")
            || body.contains("\"analysis_type\": \"gwas_filter\"")
    );
    assert!(body.contains(&summary.run_id));
}

#[test]
fn input_file_is_opened_by_the_arrow_reader() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    tree(&input, &[("ss", "pheno", "1", &standard_rows())]);
    let file = File::open(parquet_files(&input).remove(0)).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap();
    let batch = reader.into_iter().next().unwrap().unwrap();
    assert_eq!(batch.num_rows(), 4);
}

#[test]
fn chromosomes_of_one_phenotype_share_an_output_directory() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    multi_chrom_tree(&input);

    let fresh = tmp.path().join("error-if-exists");
    let summary = run_mode(
        &input,
        &fresh,
        None,
        None,
        None,
        None,
        None,
        WriteMode::ErrorIfExists,
        None,
        2,
    )
    .unwrap_or_else(|error| panic!("shared directory must not trip error-if-exists: {error}"));
    assert_six_rows_one_phenotype_dir(&fresh, &summary);

    let overwrite = tmp.path().join("overwrite");
    let existing = overwrite.join("phenotype_id=bmi");
    fs::create_dir_all(&existing).unwrap();
    fs::write(existing.join("stale.parquet"), b"stale").unwrap();
    let summary = run_mode(
        &input,
        &overwrite,
        None,
        None,
        None,
        None,
        None,
        WriteMode::Overwrite,
        None,
        2,
    )
    .unwrap();
    assert_six_rows_one_phenotype_dir(&overwrite, &summary);
    assert!(
        parquet_files(&overwrite)
            .iter()
            .all(|path| path.file_name().unwrap() != "stale.parquet"),
        "overwrite removes the previous part before any chromosome writes"
    );

    let append = tmp.path().join("append");
    fs::create_dir_all(append.join("phenotype_id=bmi")).unwrap();
    fs::write(
        append.join("phenotype_id=bmi").join("already.parquet"),
        b"kept",
    )
    .unwrap();
    let summary = run_mode(
        &input,
        &append,
        None,
        None,
        None,
        None,
        None,
        WriteMode::AppendSkipExisting,
        None,
        2,
    )
    .unwrap();
    assert_eq!(summary.rows_kept, 0);
    assert_eq!(summary.files_written, 0);
    assert_eq!(
        fs::read(append.join("phenotype_id=bmi").join("already.parquet")).unwrap(),
        b"kept"
    );
    assert_eq!(parquet_files(&append).len(), 1);
}

/// `append-skip-existing` refuses a `--partition-by` that does not match the
/// scheme already on disk. The other modes still write the requested scheme.
#[test]
fn append_skip_existing_refuses_a_different_partition_scheme() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    tree(&input, &[("ss", "pheno", "1", &standard_rows())]);

    let output = tmp.path().join("out");
    run_mode(
        &input,
        &output,
        None,
        None,
        None,
        None,
        Some(vec!["phenotype_id".into(), "chrom".into()]),
        WriteMode::ErrorIfExists,
        None,
        1,
    )
    .unwrap();
    let before = parquet_files(&output);
    assert!(
        before
            .iter()
            .any(|path| path.to_string_lossy().contains("chrom=")),
        "the first run must leave a chrom= directory: {before:?}"
    );

    let err = run_mode(
        &input,
        &output,
        None,
        None,
        None,
        None,
        Some(vec!["phenotype_id".into()]),
        WriteMode::AppendSkipExisting,
        None,
        1,
    )
    .unwrap_err();
    match err {
        FilterError::PartitionSchemeMismatch {
            existing,
            requested,
        } => {
            assert_eq!(existing, "phenotype_id,chrom");
            assert_eq!(requested, "phenotype_id");
        }
        other => panic!("expected a scheme mismatch, got {other}"),
    }
    assert_eq!(
        parquet_files(&output),
        before,
        "a refused skip-existing run must not add or replace a part"
    );

    // A matching scheme still skips the occupied phenotype/chrom directory.
    let summary = run_mode(
        &input,
        &output,
        None,
        None,
        None,
        None,
        Some(vec!["phenotype_id".into(), "chrom".into()]),
        WriteMode::AppendSkipExisting,
        None,
        1,
    )
    .unwrap();
    assert_eq!(summary.files_written, 0);
    assert_eq!(parquet_files(&output), before);
}

#[test]
fn append_skip_existing_keeps_a_scheme_that_is_not_in_canonical_order() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    tree(&input, &[("ss", "pheno", "1", &standard_rows())]);
    for columns in [
        vec!["chrom".to_string(), "phenotype_id".to_string()],
        vec!["sample_set_id".to_string(), "chrom".to_string()],
        vec!["phenotype_id".to_string(), "sample_set_id".to_string()],
    ] {
        let output = tmp.path().join(columns.join("-"));
        run_mode(
            &input,
            &output,
            None,
            None,
            None,
            None,
            Some(columns.clone()),
            WriteMode::ErrorIfExists,
            None,
            1,
        )
        .unwrap();
        let before = parquet_files(&output);
        let summary = run_mode(
            &input,
            &output,
            None,
            None,
            None,
            None,
            Some(columns),
            WriteMode::AppendSkipExisting,
            None,
            1,
        )
        .unwrap_or_else(|error| panic!("identical rerun must skip, got {error}"));
        assert_eq!(summary.files_written, 0);
        assert_eq!(parquet_files(&output), before);
    }
}

#[test]
fn append_skip_existing_reads_a_flat_scheme_from_the_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    tree(&input, &[("ss", "pheno", "1", &standard_rows())]);
    let output = tmp.path().join("out");
    run_mode(
        &input,
        &output,
        None,
        None,
        None,
        None,
        Some(Vec::new()),
        WriteMode::ErrorIfExists,
        None,
        1,
    )
    .unwrap();
    assert!(
        parquet_files(&output)
            .iter()
            .all(|path| path.parent() == Some(output.as_path())),
        "a flat run writes parquet in the output root"
    );

    let err = run_mode(
        &input,
        &output,
        None,
        None,
        None,
        None,
        Some(vec!["phenotype_id".into()]),
        WriteMode::AppendSkipExisting,
        None,
        1,
    )
    .unwrap_err();
    match err {
        FilterError::PartitionSchemeMismatch {
            existing,
            requested,
        } => {
            assert_eq!(existing, "");
            assert_eq!(requested, "phenotype_id");
        }
        other => panic!("expected a flat-scheme mismatch, got {other}"),
    }
}

#[test]
fn a_refused_scheme_change_writes_no_failed_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    tree(&input, &[("ss", "pheno", "1", &standard_rows())]);
    let output = tmp.path().join("out");
    run_mode(
        &input,
        &output,
        None,
        None,
        None,
        None,
        Some(Vec::new()),
        WriteMode::ErrorIfExists,
        None,
        1,
    )
    .unwrap();
    let before = jsonl_names(&output);

    let err = run_mode(
        &input,
        &output,
        None,
        None,
        None,
        None,
        Some(vec!["phenotype_id".into()]),
        WriteMode::AppendSkipExisting,
        None,
        1,
    )
    .unwrap_err();
    let message = err.to_string();
    assert!(
        message.contains("--partition-by ''"),
        "the recovery flag must be passable: {message}"
    );
    assert_eq!(
        jsonl_names(&output),
        before,
        "a refused skip-existing run must not write a failed sidecar"
    );

    // The original flat scheme still appends. A failed document for the
    // refused scheme would have made this look like a mismatch.
    let summary = run_mode(
        &input,
        &output,
        None,
        None,
        None,
        None,
        Some(Vec::new()),
        WriteMode::AppendSkipExisting,
        None,
        1,
    )
    .unwrap();
    assert_eq!(summary.files_written, 0);
}

#[test]
fn append_skip_existing_refuses_a_root_that_mixes_hive_and_flat_parquet() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    tree(&input, &[("ss", "pheno", "1", &standard_rows())]);
    let output = tmp.path().join("out");
    run_mode(
        &input,
        &output,
        None,
        None,
        None,
        None,
        Some(vec!["phenotype_id".into()]),
        WriteMode::ErrorIfExists,
        None,
        1,
    )
    .unwrap();
    fs::write(output.join("flat.parquet"), b"flat").unwrap();

    let err = run_mode(
        &input,
        &output,
        None,
        None,
        None,
        None,
        Some(vec!["phenotype_id".into()]),
        WriteMode::AppendSkipExisting,
        None,
        1,
    )
    .unwrap_err();
    assert!(matches!(err, FilterError::AmbiguousOutputScheme { .. }));
    assert!(output.join("flat.parquet").is_file());
}

#[test]
fn error_if_exists_and_overwrite_accept_a_different_partition_scheme() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    tree(&input, &[("ss", "pheno", "1", &standard_rows())]);

    let error_root = tmp.path().join("error");
    run_mode(
        &input,
        &error_root,
        None,
        None,
        None,
        None,
        Some(vec!["chrom".into()]),
        WriteMode::ErrorIfExists,
        None,
        1,
    )
    .unwrap();
    // The new scheme's directory is absent, so error-if-exists writes beside
    // the existing chrom= tree.
    run_mode(
        &input,
        &error_root,
        None,
        None,
        None,
        None,
        Some(vec!["phenotype_id".into()]),
        WriteMode::ErrorIfExists,
        None,
        1,
    )
    .unwrap();
    let names: Vec<String> = parquet_files(&error_root)
        .iter()
        .map(|path| path.to_string_lossy().to_string())
        .collect();
    assert!(names.iter().any(|path| path.contains("chrom=")));
    assert!(names.iter().any(|path| path.contains("phenotype_id=")));

    let overwrite_root = tmp.path().join("overwrite");
    run_mode(
        &input,
        &overwrite_root,
        None,
        None,
        None,
        None,
        Some(vec!["chrom".into()]),
        WriteMode::ErrorIfExists,
        None,
        1,
    )
    .unwrap();
    run_mode(
        &input,
        &overwrite_root,
        None,
        None,
        None,
        None,
        Some(vec!["phenotype_id".into()]),
        WriteMode::Overwrite,
        None,
        1,
    )
    .unwrap();
    assert!(parquet_files(&overwrite_root)
        .iter()
        .any(|path| path.to_string_lossy().contains("phenotype_id=")));
}
