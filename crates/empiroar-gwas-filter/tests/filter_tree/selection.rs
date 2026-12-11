#[test]
fn threshold_keeps_equal_drops_null_and_above() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    let output = tmp.path().join("out");
    tree(&input, &[("ss", "pheno", "1", &standard_rows())]);
    run(&input, &output, None, None, None, None, None).unwrap();
    let files = parquet_files(&output);
    assert_eq!(files.len(), 1);
    let frame = read_back(&files[0]);
    let mut kept = variants(&frame);
    kept.sort();
    assert_eq!(kept, ["below", "equal"]);
    let p = frame.column("p_value").unwrap().f64().unwrap();
    let values: Vec<f64> = p.no_null_iter().collect();
    assert!(values.iter().any(|value| *value == EQUAL));
    assert!(values.iter().all(|value| *value <= THRESHOLD));
}

#[test]
fn where_ands_with_threshold_and_a_bad_expression_writes_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    let output = tmp.path().join("out");
    tree(&input, &[("ss", "pheno", "1", &standard_rows())]);
    let summary = run(&input, &output, None, None, None, Some("beta > 0.15"), None)
        .unwrap_or_else(|error| panic!("where failed: {error}"));
    let files = parquet_files(&output);
    assert!(
        !files.is_empty(),
        "where wrote no parquet under {}",
        output.display()
    );
    let frame = read_back(&files[0]);
    assert_eq!(variants(&frame), ["equal"]);
    // `below` has a finite p and no error_kind. `--where` drops it. It stays
    // in rows_without_error: that count is finite-p rows minus error rows.
    let funnel = &summary.funnel;
    assert_eq!(funnel.len(), 1);
    assert_eq!(funnel[0].rows_with_p, 3);
    assert_eq!(funnel[0].rows_without_error, 3);

    // `below` is a finite-p error row that `--where` drops. It still leaves
    // rows_without_error. `equal` and `above` have no error_kind.
    let mut error_row = row("below", 1, Some(BELOW), 0.1);
    error_row.error_kind = Some("did_not_converge".into());
    let with_error = vec![
        error_row,
        row("equal", 2, Some(EQUAL), 0.2),
        row("above", 3, Some(ABOVE), 0.3),
    ];
    let error_input = tmp.path().join("error-in");
    let error_output = tmp.path().join("error-out");
    tree(&error_input, &[("ss", "pheno", "1", &with_error)]);
    let error_summary = run(
        &error_input,
        &error_output,
        None,
        None,
        None,
        Some("beta > 0.15"),
        None,
    )
    .unwrap();
    assert_eq!(error_summary.funnel[0].rows_with_p, 3);
    assert_eq!(error_summary.funnel[0].rows_without_error, 2);

    let bad = tmp.path().join("bad");
    let err = run(
        &input,
        &bad,
        None,
        None,
        None,
        Some("not_a_column > 1"),
        None,
    )
    .unwrap_err();
    assert!(matches!(err, FilterError::InvalidWhere { .. }));
    assert!(
        !bad.exists()
            || fs::read_dir(&bad)
                .map(|entries| entries.count())
                .unwrap_or(0)
                == 0,
        "a bad --where must not create the output directory"
    );
    assert!(fs::read_dir(bad.join("metadata")).is_err());

    let syntax = tmp.path().join("syntax");
    let err = run(&input, &syntax, None, None, None, Some("beta >>>"), None).unwrap_err();
    let message = err.to_string();
    assert!(
        message.contains("column <op> literal") && message.contains('>'),
        "a rejected token must name the grammar: {message}"
    );
    assert!(
        !syntax.exists()
            || fs::read_dir(&syntax)
                .map(|entries| entries.count())
                .unwrap_or(0)
                == 0
    );
}

#[test]
fn default_partition_is_phenotype_only_and_identity_is_in_the_file() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    let output = tmp.path().join("out");
    tree(&input, &[("cohort", "bmi", "2", &standard_rows())]);
    run(&input, &output, None, None, None, None, None).unwrap();
    let files = parquet_files(&output);
    assert_eq!(files.len(), 1);
    assert!(files[0].to_string_lossy().contains("phenotype_id=bmi"));
    assert!(!files[0].to_string_lossy().contains("sample_set_id="));
    assert!(!files[0].to_string_lossy().contains("/chrom="));
    let frame = read_back(&files[0]);
    let sample = frame.column("sample_set_id").unwrap().str().unwrap();
    let chrom = frame.column("chrom").unwrap().str().unwrap();
    assert!(sample.no_null_iter().all(|value| value == "cohort"));
    assert!(chrom.no_null_iter().all(|value| value == "2"));
}

#[test]
fn partition_by_two_keys_and_flat_split_path_and_file() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    tree(&input, &[("cohort", "bmi", "2", &standard_rows())]);

    let nested = tmp.path().join("nested");
    run(
        &input,
        &nested,
        None,
        None,
        None,
        None,
        Some(vec!["sample_set_id".into(), "phenotype_id".into()]),
    )
    .unwrap();
    let nested_files = parquet_files(&nested);
    let nested_path = nested_files[0].to_string_lossy();
    assert!(nested_path.contains("sample_set_id=cohort"));
    assert!(nested_path.contains("phenotype_id=bmi"));
    assert!(!nested_path.contains("/chrom="));
    let nested_frame = read_back(&nested_files[0]);
    assert!(nested_frame.column("sample_set_id").is_err());
    assert!(nested_frame.column("phenotype_id").is_err());
    assert!(nested_frame
        .column("chrom")
        .unwrap()
        .str()
        .unwrap()
        .no_null_iter()
        .all(|value| value == "2"));

    let flat = tmp.path().join("flat");
    run(&input, &flat, None, None, None, None, Some(Vec::new())).unwrap();
    let flat_files = parquet_files(&flat);
    assert_eq!(flat_files[0].parent().unwrap(), flat.as_path());
    let flat_frame = read_back(&flat_files[0]);
    assert!(flat_frame
        .column("sample_set_id")
        .unwrap()
        .str()
        .unwrap()
        .no_null_iter()
        .all(|value| value == "cohort"));
    assert!(flat_frame
        .column("phenotype_id")
        .unwrap()
        .str()
        .unwrap()
        .no_null_iter()
        .all(|value| value == "bmi"));
    assert!(flat_frame
        .column("chrom")
        .unwrap()
        .str()
        .unwrap()
        .no_null_iter()
        .all(|value| value == "2"));
}

#[test]
fn written_files_are_snappy_plain_with_page_stats() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    let output = tmp.path().join("out");
    tree(&input, &[("ss", "pheno", "1", &standard_rows())]);
    let input_file = parquet_files(&input).remove(0);
    let input_meta = file_metadata(&input_file);
    let p_value = column_index(&input_meta, "p_value");
    assert!(input_meta
        .row_group(0)
        .column(p_value)
        .encodings()
        .any(|encoding| encoding == Encoding::BYTE_STREAM_SPLIT));

    run(&input, &output, None, None, None, None, None).unwrap();
    let output_file = parquet_files(&output).remove(0);
    let meta = file_metadata(&output_file);
    for group in 0..meta.num_row_groups() {
        for column in 0..meta.row_group(group).num_columns() {
            let chunk = meta.row_group(group).column(column);
            assert_eq!(chunk.compression(), Compression::SNAPPY);
            let encodings: Vec<Encoding> = chunk.encodings().collect();
            assert!(
                !encodings.contains(&Encoding::BYTE_STREAM_SPLIT),
                "{encodings:?}"
            );
            assert!(
                !encodings.contains(&Encoding::DELTA_BINARY_PACKED),
                "{encodings:?}"
            );
        }
    }
    let p_value = column_index(&meta, "p_value");
    assert!(meta
        .row_group(0)
        .column(p_value)
        .column_index_offset()
        .is_some());
}

#[test]
fn phenotype_and_chromosome_flags_do_not_open_unselected_directories() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    tree(
        &input,
        &[
            ("ss", "keep", "1", &standard_rows()),
            ("ss", "drop", "1", &standard_rows()),
            ("ss", "keep", "9", &standard_rows()),
        ],
    );
    let unselected = input
        .join("sample_set_id=ss")
        .join("phenotype_id=drop")
        .join("chrom=1");
    let mut perms = fs::metadata(&unselected).unwrap().permissions();
    perms.set_mode(0o000);
    fs::set_permissions(&unselected, perms).unwrap();

    let output = tmp.path().join("out");
    let summary = run(
        &input,
        &output,
        Some(vec!["keep".into()]),
        None,
        Some(vec!["1".into()]),
        None,
        None,
    )
    .unwrap();
    // `keep` has chrom=1 and chrom=9. Only chrom=1 was selected; chrom=9 and
    // phenotype `drop` stay closed.
    assert_eq!(summary.partitions_scanned, 1);
    assert!(summary.missing.is_empty());
    let frame = read_back(&parquet_files(&output)[0]);
    assert!(variants(&frame).contains(&"equal".to_string()));

    let mut restore = fs::metadata(&unselected).unwrap().permissions();
    restore.set_mode(0o755);
    fs::set_permissions(&unselected, restore).unwrap();

    let missing_out = tmp.path().join("missing-one");
    let summary = run(
        &input,
        &missing_out,
        Some(vec!["keep".into(), "absent".into()]),
        None,
        None,
        None,
        None,
    )
    .unwrap();
    // No chromosome filter, so both chrom directories of `keep` are opened.
    // `absent` is one missing phenotype directory, not one row per chrom.
    assert_eq!(summary.partitions_scanned, 2);
    assert_eq!(summary.missing_partitions, 1);
    assert_eq!(summary.missing.len(), 1);
    assert_eq!(summary.missing[0].sample_set_id, "ss");
    assert_eq!(summary.missing[0].phenotype_id, "absent");
    assert!(summary.missing[0].chrom.is_empty());
    assert!(summary.missing[0].path.contains("phenotype_id=absent"));
    let body = sidecar_body(&missing_out);
    assert!(
        body.contains("\"phenotype_id\":\"absent\"")
            || body.contains("\"phenotype_id\": \"absent\"")
    );
    assert!(body.contains("phenotype_id=absent"));
    let kept = parquet_files(&missing_out);
    assert!(kept
        .iter()
        .all(|path| path.to_string_lossy().contains("phenotype_id=keep")));
    assert!(!kept
        .iter()
        .any(|path| path.to_string_lossy().contains("phenotype_id=absent")));

    let nowhere = tmp.path().join("nowhere");
    let err = run(
        &input,
        &nowhere,
        Some(vec!["absent".into()]),
        None,
        None,
        None,
        None,
    )
    .unwrap_err();
    assert!(matches!(err, FilterError::NothingSelected { .. }));
    assert!(
        !nowhere.exists()
            || fs::read_dir(&nowhere)
                .map(|entries| entries.count())
                .unwrap_or(0)
                == 0,
        "a selection that matches nothing must not write a success sidecar"
    );
    assert!(fs::read_dir(nowhere.join("metadata")).is_err());
}

/// Production shape: sample sets omitted, two ancestries, one requested
/// phenotype missing under one ancestry. The present directories are written.
/// The missing phenotype directory is recorded once, with chrom empty, and
/// is not opened.
#[test]
fn omitted_sample_set_skips_a_phenotype_missing_under_one_ancestry() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    tree(
        &input,
        &[
            ("eur", "EM_236", "1", &standard_rows()),
            ("eur", "EM_239.21", "1", &standard_rows()),
            ("mid", "EM_236", "1", &standard_rows()),
        ],
    );
    let absent = input
        .join("sample_set_id=mid")
        .join("phenotype_id=EM_239.21");
    assert!(!absent.exists());

    let output = tmp.path().join("out");
    let summary = run(
        &input,
        &output,
        Some(vec!["EM_236".into(), "EM_239.21".into()]),
        None,
        None,
        None,
        None,
    )
    .unwrap_or_else(|error| {
        panic!("a missing ancestry directory must not fail the slice: {error}")
    });
    assert_eq!(summary.partitions_scanned, 3);
    assert_eq!(summary.missing_partitions, 1);
    assert_eq!(summary.missing.len(), 1);
    let miss = &summary.missing[0];
    assert_eq!(miss.sample_set_id, "mid");
    assert_eq!(miss.phenotype_id, "EM_239.21");
    assert!(
        miss.chrom.is_empty(),
        "a missing phenotype directory is one record, not one per chromosome"
    );
    assert!(miss
        .path
        .ends_with("sample_set_id=mid/phenotype_id=EM_239.21"));
    assert_eq!(summary.rows_kept, 6);
    let files = parquet_files(&output);
    let names: Vec<String> = files
        .iter()
        .map(|path| path.to_string_lossy().to_string())
        .collect();
    assert!(names
        .iter()
        .any(|path| path.contains("phenotype_id=EM_236")));
    assert!(names
        .iter()
        .any(|path| path.contains("phenotype_id=EM_239.21")));
    assert_eq!(files.len(), 3);

    let body = sidecar_body(&output);
    let doc: serde_json::Value = serde_json::from_str(body.lines().next().unwrap()).unwrap();
    assert_eq!(doc["status"], "ok");
    let recorded = &doc["analysis_specific"]["missing"];
    assert!(recorded.is_array());
    assert_eq!(recorded.as_array().unwrap().len(), 1);
    assert_eq!(recorded[0]["sample_set_id"], "mid");
    assert_eq!(recorded[0]["phenotype_id"], "EM_239.21");
    assert_eq!(recorded[0]["chrom"], "");
    assert_eq!(
        recorded[0]["path"], miss.path,
        "sidecar path must be the missing directory"
    );
    assert_eq!(doc["analysis_specific"]["missing_partitions"], 1);
    assert_eq!(doc["analysis_specific"]["partitions_scanned"], 3);
}

#[test]
fn an_explicit_phenotype_that_exists_nowhere_is_nothing_selected() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    tree(&input, &[("mid", "EM_236", "1", &standard_rows())]);
    let output = tmp.path().join("out");
    let err = run(
        &input,
        &output,
        Some(vec!["EM_239.21".into()]),
        None,
        None,
        None,
        None,
    )
    .unwrap_err();
    let message = err.to_string();
    let missing = input
        .join("sample_set_id=mid")
        .join("phenotype_id=EM_239.21");
    assert!(
        message.contains("no phenotype partition matched the selection"),
        "{message}"
    );
    assert!(
        message.contains(&missing.to_string_lossy().to_string()),
        "the error must name the missing phenotype directory: {message}"
    );
    assert!(matches!(
        err,
        FilterError::NothingSelected { paths } if paths.iter().any(|path| path.ends_with("phenotype_id=EM_239.21"))
    ));
    assert!(
        !output.exists()
            || fs::read_dir(&output)
                .map(|entries| entries.count())
                .unwrap_or(0)
                == 0
    );
    assert!(parquet_files_if_any(&output).is_empty());
    assert!(fs::read_dir(output.join("metadata")).is_err());
}

#[test]
fn an_explicit_absent_sample_set_is_recorded_and_the_present_one_is_written() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    tree(
        &input,
        &[
            ("eur", "bmi", "1", &standard_rows()),
            ("eur", "bmi", "2", &standard_rows()),
        ],
    );
    let output = tmp.path().join("out");
    let summary = run(
        &input,
        &output,
        None,
        Some(vec!["eur".into(), "mid".into()]),
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(summary.partitions_scanned, 2);
    assert_eq!(summary.missing_partitions, 1);
    assert_eq!(summary.missing.len(), 1);
    let miss = &summary.missing[0];
    assert_eq!(miss.sample_set_id, "mid");
    assert!(miss.phenotype_id.is_empty());
    assert!(miss.chrom.is_empty());
    assert!(miss.path.ends_with("sample_set_id=mid"));
    assert_eq!(summary.rows_kept, 4);
    let files = parquet_files(&output);
    assert_eq!(files.len(), 2, "each opened chrom directory is written");
    assert!(files
        .iter()
        .all(|path| path.to_string_lossy().contains("phenotype_id=bmi")));

    let body = sidecar_body(&output);
    let doc: serde_json::Value = serde_json::from_str(body.lines().next().unwrap()).unwrap();
    assert_eq!(doc["status"], "ok");
    let recorded = &doc["analysis_specific"]["missing"][0];
    assert_eq!(recorded["sample_set_id"], miss.sample_set_id);
    assert_eq!(recorded["phenotype_id"], "");
    assert_eq!(recorded["chrom"], "");
    assert_eq!(recorded["path"], miss.path);
    assert_eq!(doc["analysis_specific"]["missing_partitions"], 1);
    assert_eq!(doc["analysis_specific"]["partitions_scanned"], 2);
}

#[test]
fn an_empty_input_with_every_selection_omitted_is_unrecognized() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    fs::create_dir_all(&input).unwrap();
    let output = tmp.path().join("out");
    let err = run(&input, &output, None, None, None, None, None).unwrap_err();
    // Detection runs before the selection scan. A root with neither
    // sample_set_id= nor phenotype_id= is not a tree, so it never reaches
    // NothingSelected.
    assert!(matches!(err, FilterError::UnrecognizedTree { .. }));
    assert!(
        !output.exists()
            || fs::read_dir(&output)
                .map(|entries| entries.count())
                .unwrap_or(0)
                == 0
    );
    assert!(fs::read_dir(output.join("metadata")).is_err());
}

#[test]
fn omitted_phenotypes_scan_every_phenotype_partition() {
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
    run(&input, &output, None, None, None, None, None).unwrap();
    let files = parquet_files(&output);
    assert_eq!(files.len(), 2);
    let names: Vec<String> = files
        .iter()
        .map(|path| path.to_string_lossy().to_string())
        .collect();
    assert!(names.iter().any(|path| path.contains("phenotype_id=bmi")));
    assert!(names.iter().any(|path| path.contains("phenotype_id=sbp")));
}
