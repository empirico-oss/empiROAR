#[test]
fn flat_output_keeps_every_chromosome_in_one_directory() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    multi_chrom_tree(&input);
    let output = tmp.path().join("flat");
    let summary = run_mode(
        &input,
        &output,
        None,
        None,
        None,
        None,
        Some(Vec::new()),
        WriteMode::ErrorIfExists,
        None,
        2,
    )
    .unwrap_or_else(|error| panic!("flat shared directory must not trip error-if-exists: {error}"));
    let files = parquet_files(&output);
    assert!(
        files
            .iter()
            .all(|path| path.parent() == Some(output.as_path())),
        "flat writes sit in the output root: {files:?}"
    );
    assert_eq!(rows_on_disk(&output), 6);
    assert_eq!(summary.rows_kept, 6);
    assert_eq!(summary.files_written, files.len() as u64);
    let mut chroms = Vec::new();
    for file in &files {
        chroms.extend(
            read_back(file)
                .column("chrom")
                .unwrap()
                .str()
                .unwrap()
                .no_null_iter()
                .map(|value| value.to_string()),
        );
    }
    chroms.sort();
    assert_eq!(chroms, ["1", "1", "2", "2", "3", "3"]);
}

#[test]
fn part_files_roll_at_the_injected_row_cap() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    let rows: Vec<Row> = (0..12)
        .map(|index| row(&format!("v{index}"), index, Some(BELOW), 0.1))
        .collect();
    let dir = input
        .join("sample_set_id=ss")
        .join("phenotype_id=bmi")
        .join("chrom=1");
    fs::create_dir_all(&dir).unwrap();
    // Four row groups of three rows. The scan batch is 65_536, so each group
    // arrives as its own batch and the cap of 5 must append across batches.
    write_physical_groups(
        &dir.join("part-000.parquet"),
        &[&rows[0..3], &rows[3..6], &rows[6..9], &rows[9..12]],
    );
    let input_groups = file_metadata(&dir.join("part-000.parquet")).num_row_groups();
    assert!(
        input_groups > 1,
        "the fixture must decode as more than one batch"
    );
    let output = tmp.path().join("out");
    let cap = 5usize;
    let summary = run_mode(
        &input,
        &output,
        None,
        None,
        None,
        None,
        None,
        WriteMode::ErrorIfExists,
        Some(cap),
        2,
    )
    .unwrap();
    let files = parquet_files(&output);
    // 12 kept rows at a cap of 5: three parts (5, 5, 2), each one row group.
    assert_eq!(
        files.len(),
        3,
        "file count must follow the cap, not the batch"
    );
    assert_eq!(summary.files_written, 3);
    assert_eq!(summary.rows_kept, 12);
    assert_eq!(rows_on_disk(&output), 12);
    let mut groups = 0usize;
    for file in &files {
        let meta = file_metadata(file);
        assert!(
            meta.num_row_groups() > 0,
            "{} has no row group",
            file.display()
        );
        groups += meta.num_row_groups();
        for group in 0..meta.num_row_groups() {
            assert!(
                meta.row_group(group).num_rows() <= i64::try_from(cap).unwrap(),
                "row group exceeds the injected cap"
            );
        }
    }
    assert!(
        groups > 1,
        "a roll must leave more than one row group across the parts"
    );
    assert_eq!(PART_ROW_CAP, 1_000_000);
}

#[test]
fn a_later_file_error_deletes_parts_this_attempt_published() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    let dir = input
        .join("sample_set_id=ss")
        .join("phenotype_id=bmi")
        .join("chrom=1");
    fs::create_dir_all(&dir).unwrap();
    let rows: Vec<Row> = (0..3)
        .map(|index| row(&format!("v{index}"), index + 1, Some(BELOW), 0.1))
        .collect();
    write_physical(&dir.join("part-000.parquet"), &rows);
    // Listed after part-000. The scan publishes the first file at the cap,
    // then this unreadable file fails the partition.
    fs::write(dir.join("part-001.parquet"), b"not parquet").unwrap();

    let output = tmp.path().join("out");
    let err = run_mode(
        &input,
        &output,
        None,
        None,
        None,
        None,
        None,
        WriteMode::ErrorIfExists,
        Some(1),
        2,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("part-001.parquet"),
        "the second file must be the failure: {err}"
    );
    assert!(
        parquet_files(&output).is_empty(),
        "a failed attempt must leave no parquet, got {:?}",
        parquet_files(&output)
    );

    fs::remove_file(dir.join("part-001.parquet")).unwrap();
    write_physical(&dir.join("part-001.parquet"), &rows);
    run_mode(
        &input,
        &output,
        None,
        None,
        None,
        None,
        None,
        WriteMode::ErrorIfExists,
        Some(1),
        2,
    )
    .unwrap_or_else(|error| panic!("error-if-exists retry must proceed: {error}"));
    assert!(!parquet_files(&output).is_empty());
}

#[test]
fn a_failed_attempt_leaves_parquet_that_existed_before_it() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    let dir = input
        .join("sample_set_id=ss")
        .join("phenotype_id=bmi")
        .join("chrom=1");
    fs::create_dir_all(&dir).unwrap();
    let rows = [row("kept", 10, Some(BELOW), 0.1)];
    write_physical(&dir.join("part-000.parquet"), &rows);
    fs::write(dir.join("part-001.parquet"), b"not parquet").unwrap();

    let output = tmp.path().join("out");
    let prior = output.join("phenotype_id=bmi").join("already.parquet");
    fs::create_dir_all(prior.parent().unwrap()).unwrap();
    fs::write(&prior, b"prior").unwrap();

    let err = run_mode(
        &input,
        &output,
        None,
        None,
        None,
        None,
        None,
        WriteMode::AppendSkipExisting,
        Some(1),
        2,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("part-001.parquet"),
        "append must still scan and fail the second file: {err}"
    );
    assert_eq!(fs::read(&prior).unwrap(), b"prior");
    assert_eq!(parquet_files(&output).len(), 1);
}

#[test]
fn a_sibling_partition_is_discarded_when_another_worker_fails() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    let rows = [row("kept", 10, Some(BELOW), 0.1)];
    // `a_ok` sorts before `bad`. One thread scans it first, so the sibling
    // publishes before the corrupt file fails. Two threads can fail `bad`
    // before `ok` starts and never exercise the discard.
    let ok = input
        .join("sample_set_id=ss")
        .join("phenotype_id=a_ok")
        .join("chrom=1");
    let bad = input
        .join("sample_set_id=ss")
        .join("phenotype_id=bad")
        .join("chrom=1");
    fs::create_dir_all(&ok).unwrap();
    fs::create_dir_all(&bad).unwrap();
    write_physical(&ok.join("part-000.parquet"), &rows);
    fs::write(bad.join("part-000.parquet"), b"not parquet").unwrap();

    let output = tmp.path().join("out");
    let err = run_mode(
        &input,
        &output,
        None,
        None,
        None,
        None,
        None,
        WriteMode::ErrorIfExists,
        Some(1),
        1,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("part-000.parquet"),
        "the corrupt partition must fail the run: {err}"
    );
    assert!(
        parquet_files(&output).is_empty(),
        "the sibling directory must have no parquet from this attempt: {:?}",
        parquet_files(&output)
    );

    fs::remove_file(bad.join("part-000.parquet")).unwrap();
    write_physical(&bad.join("part-000.parquet"), &rows);
    let summary = run_mode(
        &input,
        &output,
        None,
        None,
        None,
        None,
        None,
        WriteMode::ErrorIfExists,
        Some(1),
        1,
    )
    .unwrap_or_else(|error| panic!("error-if-exists retry must proceed: {error}"));
    assert_eq!(rows_on_disk(&output), 2);
    assert_eq!(summary.rows_kept, 2);
    let sibling = parquet_files(&output.join("phenotype_id=a_ok"));
    assert_eq!(
        sibling.len(),
        1,
        "retry must write the sibling: {sibling:?}"
    );
}

#[test]
fn overwrite_with_an_aliased_output_leaves_the_input_intact() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    multi_chrom_tree(&input);
    let before = rows_on_disk(&input);
    assert_eq!(before, 12);
    let input_bytes: Vec<Vec<u8>> = parquet_files(&input)
        .iter()
        .map(|path| fs::read(path).unwrap())
        .collect();

    let aliased = tmp.path().join(".").join("in");
    let err = run_mode(
        &input,
        &aliased,
        None,
        None,
        None,
        None,
        Some(vec![
            "sample_set_id".into(),
            "phenotype_id".into(),
            "chrom".into(),
        ]),
        WriteMode::Overwrite,
        None,
        1,
    )
    .unwrap_err();
    assert!(
        matches!(err, FilterError::OutputIsInput { .. }),
        "aliased overwrite must be refused: {err}"
    );
    assert_eq!(rows_on_disk(&input), before);
    let after: Vec<Vec<u8>> = parquet_files(&input)
        .iter()
        .map(|path| fs::read(path).unwrap())
        .collect();
    assert_eq!(after, input_bytes);

    let nested = input.join("nested");
    let err = run_mode(
        &input,
        &nested,
        None,
        None,
        None,
        None,
        Some(vec![
            "sample_set_id".into(),
            "phenotype_id".into(),
            "chrom".into(),
        ]),
        WriteMode::Overwrite,
        None,
        1,
    )
    .unwrap_err();
    assert!(matches!(err, FilterError::OutputIsInput { .. }), "{err}");
    assert_eq!(rows_on_disk(&input), before);
    assert!(!nested.exists());
}

#[test]
fn position_and_n_samples_filter_and_an_unsupported_type_writes_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    tree(&input, &[("ss", "pheno", "1", &standard_rows())]);

    let position = tmp.path().join("position");
    run(
        &input,
        &position,
        None,
        None,
        None,
        Some("position > 1"),
        None,
    )
    .unwrap_or_else(|error| panic!("position > 1: {error}"));
    let frame = read_back(&parquet_files(&position)[0]);
    let mut kept = variants(&frame);
    kept.sort();
    // position 1 is the below-threshold row. The headline bound still drops
    // null and above, so only the equal row survives both filters.
    assert_eq!(kept, ["equal"]);

    let samples = tmp.path().join("samples");
    run(
        &input,
        &samples,
        None,
        None,
        None,
        Some("n_samples > 0"),
        None,
    )
    .unwrap_or_else(|error| panic!("n_samples > 0: {error}"));
    assert_eq!(variants(&read_back(&parquet_files(&samples)[0])).len(), 2);

    let derived = tmp.path().join("derived");
    let summary = run(&input, &derived, None, None, None, None, None).unwrap();
    let frame = read_back(&parquet_files(&derived)[0]);
    assert!(frame.column("mac").is_ok());
    assert!(frame.column("passes_mac").is_ok());
    assert_eq!(summary.mac_min, 20);
    assert_eq!(summary.funnel.len(), 1);
    assert_eq!(summary.funnel[0].rows_p_kept, 2);

    let rejected = tmp.path().join("rejected");
    let err = run(
        &input,
        &rejected,
        None,
        None,
        None,
        Some("not_a_column > 1"),
        None,
    )
    .unwrap_err();
    assert!(matches!(err, FilterError::InvalidWhere { .. }));
    assert!(
        !rejected.exists(),
        "a compile rejection must not create the output directory"
    );
}

#[test]
fn derived_columns_and_funnel_match_a_hand_built_tree() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    let mut null_p = row("null-p", 1, None, 0.1);
    null_p.n_alt = 40;
    let mut error = row("error", 2, Some(1e-6), 0.1);
    error.error_kind = Some("firth_non_convergence".into());
    error.n_alt = 40;
    error.min_cell = 11;
    let mut above = row("above", 3, Some(0.2), 0.1);
    above.n_alt = 40;
    above.error_kind = Some("above_cut_error".into());
    let mut boundary = row("mac-eq", 4, Some(1e-4), 0.1);
    boundary.n_alt = 20;
    boundary.n_ref = 80;
    boundary.min_cell = 10;
    let mut below_mac = row("mac-lt", 5, Some(1e-4), 0.1);
    below_mac.n_alt = 19;
    below_mac.n_ref = 80;
    below_mac.min_cell = 11;
    let mut cell = row("cell", 6, Some(1e-9), 0.1);
    cell.n_alt = 30;
    cell.min_cell = 11;
    tree(
        &input,
        &[(
            "eur",
            "EM_202.2",
            "1",
            &[null_p, error, above, boundary, below_mac, cell],
        )],
    );
    let output = tmp.path().join("out");
    let summary = run(&input, &output, None, None, None, None, None).unwrap();
    let frame = read_back(&parquet_files(&output)[0]);
    let mut kept = variants(&frame);
    kept.sort();
    assert_eq!(kept, ["cell", "error", "mac-eq", "mac-lt"]);

    let mac = frame.column("mac").unwrap().u32().unwrap();
    let passes_mac = frame.column("passes_mac").unwrap().bool().unwrap();
    let passes_mcc = frame.column("passes_mcc").unwrap().bool().unwrap();
    let ids = variants(&frame);
    for (index, id) in ids.iter().enumerate() {
        match id.as_str() {
            "mac-eq" => {
                assert_eq!(mac.get(index), Some(20));
                assert!(passes_mac.get(index).unwrap());
                assert!(
                    !passes_mcc.get(index).unwrap(),
                    "MCC equal to 10 fails strict >"
                );
            }
            "mac-lt" => {
                assert_eq!(mac.get(index), Some(19));
                assert!(!passes_mac.get(index).unwrap());
                assert!(passes_mcc.get(index).unwrap());
            }
            "cell" => {
                assert!(passes_mac.get(index).unwrap());
                assert!(passes_mcc.get(index).unwrap());
            }
            "error" => {
                assert!(frame
                    .column("error_kind")
                    .unwrap()
                    .str()
                    .unwrap()
                    .get(index)
                    .is_some());
            }
            other => panic!("unexpected kept row {other}"),
        }
    }

    assert_eq!(summary.funnel.len(), 1);
    let funnel = &summary.funnel[0];
    assert_eq!(funnel.sample_set_id, "eur");
    assert_eq!(funnel.phenotype_id, "EM_202.2");
    assert_eq!(funnel.chrom, "1");
    assert_eq!(funnel.rows_read, 6);
    assert_eq!(funnel.rows_with_p, 5);
    // Five finite-p rows, two with error_kind: the kept error and the row
    // above the p cut. The above-cut error must leave the without-error count.
    assert_eq!(funnel.rows_without_error, 3);
    assert_eq!(funnel.rows_p_kept, 4);
    assert_eq!(funnel.rows_mac_kept, 3);
    assert_eq!(funnel.hits_at.get("5e-8").copied(), Some(1));
    assert_eq!(summary.mac_min, 20);
    assert_eq!(summary.mcc_min, 10);
}

#[test]
fn a_pruned_row_group_still_drops_its_error_rows_from_the_funnel() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    let dir = input
        .join("sample_set_id=eur")
        .join("phenotype_id=EM_202.2")
        .join("chrom=1");
    fs::create_dir_all(&dir).unwrap();
    let keep = row("keep", 1, Some(1e-9), 0.1);
    let mut above_a = row("above-a", 2, Some(0.5), 0.1);
    above_a.error_kind = Some("pruned".into());
    let mut above_b = row("above-b", 3, Some(0.6), 0.1);
    above_b.error_kind = Some("pruned".into());
    write_physical_groups(
        &dir.join("part-000.parquet"),
        &[&[keep], &[above_a, above_b]],
    );
    let output = tmp.path().join("out");
    let summary = run(&input, &output, None, None, None, None, None).unwrap();
    assert_eq!(summary.funnel[0].rows_read, 3);
    assert_eq!(summary.funnel[0].rows_with_p, 3);
    assert_eq!(summary.funnel[0].rows_without_error, 1);
    assert_eq!(summary.funnel[0].rows_p_kept, 1);
}

#[test]
fn a_meta_tree_writes_mac_and_keeps_passes_mcc_false() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    let dir = input.join("phenotype_id=EM_202.2").join("chrom=1");
    fs::create_dir_all(&dir).unwrap();
    let schema = meta_physical_schema();
    let n = 2;
    let mut columns: Vec<ArrayRef> = Vec::new();
    for field in schema.fields() {
        let column: ArrayRef = match field.name().as_str() {
            "genetic_entity_id" => utf8(vec![Some("keep".into()), Some("drop".into())]),
            "position" => Arc::new(UInt32Array::from(vec![10u32, 20])),
            "meta_p_value" => Arc::new(Float64Array::from(vec![Some(1e-6), Some(0.2)])),
            "n_alt_alleles_total" => Arc::new(UInt32Array::from(vec![20u32, 40])),
            "n_ref_alleles_total" => Arc::new(UInt32Array::from(vec![80u32, 60])),
            "meta_mcc" => Arc::new(UInt32Array::from(vec![50u32, 50])),
            name if field.data_type() == &DataType::Float64 => {
                let _ = name;
                Arc::new(Float64Array::from(vec![Some(0.1); n]))
            }
            name if field.data_type() == &DataType::Float32 => {
                let _ = name;
                Arc::new(arrow::array::Float32Array::from(vec![Some(0.1); n]))
            }
            name if field.data_type() == &DataType::UInt32 => {
                let _ = name;
                Arc::new(UInt32Array::from(vec![1u32; n]))
            }
            name if field.data_type() == &DataType::UInt16 => {
                let _ = name;
                Arc::new(arrow::array::UInt16Array::from(vec![1u16; n]))
            }
            name if field.data_type() == &DataType::Boolean => {
                let _ = name;
                Arc::new(arrow::array::BooleanArray::from(vec![Some(true); n]))
            }
            name => {
                let _ = name;
                utf8(vec![Some("x".into()); n])
            }
        };
        columns.push(column);
    }
    let batch = RecordBatch::try_new(Arc::new(schema.clone()), columns).unwrap();
    let file = File::create(dir.join("part-000.parquet")).unwrap();
    let mut writer =
        ArrowWriter::try_new(file, Arc::new(schema), Some(default_meta_writer_props())).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    let output = tmp.path().join("out");
    let summary = run(&input, &output, None, None, None, None, None).unwrap();
    assert_eq!(summary.rows_kept, 1);
    assert_eq!(summary.funnel[0].sample_set_id, "");
    assert_eq!(summary.funnel[0].rows_without_error, 2);
    let file = File::open(parquet_files(&output)[0].clone()).unwrap();
    let batch = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let ids = batch
        .column_by_name("genetic_entity_id")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(ids.value(0), "keep");
    let mac = batch
        .column_by_name("mac")
        .unwrap()
        .as_any()
        .downcast_ref::<UInt32Array>()
        .unwrap();
    assert_eq!(mac.value(0), 20);
    let passes_mac = batch
        .column_by_name("passes_mac")
        .unwrap()
        .as_any()
        .downcast_ref::<arrow::array::BooleanArray>()
        .unwrap();
    let passes_mcc = batch
        .column_by_name("passes_mcc")
        .unwrap()
        .as_any()
        .downcast_ref::<arrow::array::BooleanArray>()
        .unwrap();
    assert!(passes_mac.value(0));
    assert!(
        !passes_mcc.value(0),
        "meta passes_mcc stays false even when meta_mcc is above the bound"
    );

    let bad = FilterPlan::validate_bounds(
        input.to_string_lossy().as_ref(),
        tmp.path().join("bad").to_string_lossy().as_ref(),
        THRESHOLD,
        None,
        None,
        None,
        None,
        None,
        20,
        10,
        "0,1e-3",
    );
    assert!(
        bad.is_err(),
        "a hit threshold of 0 fails before any file opens"
    );
    assert!(!tmp.path().join("bad").exists());
}

#[test]
fn a_meta_tree_filters_on_meta_p_value_and_keeps_the_meta_schema() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("in");
    let rows = [
        MetaRow {
            variant: "below".into(),
            meta_p_value: BELOW,
            n_studies: 2,
        },
        MetaRow {
            variant: "equal".into(),
            meta_p_value: EQUAL,
            n_studies: 1,
        },
        MetaRow {
            variant: "above".into(),
            meta_p_value: ABOVE,
            n_studies: 3,
        },
    ];
    meta_tree(&input, &[("bmi", "1", &rows), ("ldl", "2", &rows)]);
    let input_file = parquet_files(&input).remove(0);
    let input_meta = file_metadata(&input_file);
    let headline = column_index(&input_meta, "meta_p_value");
    assert!(input_meta
        .row_group(0)
        .column(headline)
        .encodings()
        .any(|encoding| encoding == Encoding::BYTE_STREAM_SPLIT));

    let output = tmp.path().join("out");
    let summary = run(
        &input,
        &output,
        Some(vec!["bmi".into()]),
        None,
        None,
        Some("n_studies >= 2"),
        None,
    )
    .unwrap_or_else(|error| panic!("meta filter failed: {error}"));
    assert_eq!(summary.result_kind, "meta");
    assert_eq!(summary.partitions_scanned, 1);
    let files = parquet_files(&output);
    assert_eq!(files.len(), 1);
    assert!(files[0].to_string_lossy().contains("phenotype_id=bmi"));
    assert!(!files[0].to_string_lossy().contains("sample_set_id="));
    // Polars 0.46 cannot build a series from UInt16 (`n_studies`), so the
    // written row is read through the Arrow reader the scan itself uses.
    let batch = arrow_batch(&files[0]);
    let ids = batch
        .column_by_name("genetic_entity_id")
        .unwrap()
        .as_string::<i32>();
    let mut kept: Vec<String> = (0..ids.len())
        .map(|index| ids.value(index).to_string())
        .collect();
    kept.sort();
    assert_eq!(kept, ["below"]);
    assert!(batch.column_by_name("meta_p_value").is_some());
    assert!(
        batch.column_by_name("p_value").is_none(),
        "an empiroar meta-analysis tree is filtered on meta_p_value, not the GWAS p_value column"
    );
    let studies = batch
        .column_by_name("n_studies")
        .expect("meta n_studies survives the filter")
        .as_any()
        .downcast_ref::<arrow::array::UInt16Array>()
        .unwrap();
    assert_eq!(studies.value(0), 2);
    let meta = file_metadata(&files[0]);
    let written = column_index(&meta, "meta_p_value");
    let encodings: Vec<Encoding> = meta.row_group(0).column(written).encodings().collect();
    assert!(!encodings.contains(&Encoding::BYTE_STREAM_SPLIT));

    let sample_set = tmp.path().join("sample-set");
    let err = run(
        &input,
        &sample_set,
        None,
        Some(vec!["ss".into()]),
        None,
        None,
        None,
    )
    .unwrap_err();
    assert!(matches!(err, FilterError::SampleSetOnMeta));
    assert!(!sample_set.join("metadata").exists());

    let unselected = tmp.path().join("unselected");
    let summary = run(
        &input,
        &unselected,
        None,
        None,
        None,
        None,
        Some(Vec::new()),
    )
    .unwrap_or_else(|error| panic!("unselected meta scan failed: {error}"));
    assert_eq!(summary.result_kind, "meta");
    assert_eq!(summary.partitions_scanned, 2);
    assert_eq!(summary.rows_kept, 4);
    let files = parquet_files(&unselected);
    let written = arrow_batch(&files[0]);
    let names: Vec<String> = written
        .schema()
        .fields()
        .iter()
        .map(|field| field.name().to_string())
        .collect();
    assert!(names.iter().any(|name| name == "phenotype_id"), "{names:?}");
    assert!(names.iter().any(|name| name == "chrom"), "{names:?}");
    assert!(names.iter().any(|name| name == "meta_p_value"), "{names:?}");
    assert!(!names.iter().any(|name| name == "p_value"), "{names:?}");
}
