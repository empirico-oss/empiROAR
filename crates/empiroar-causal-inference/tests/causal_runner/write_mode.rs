fn file_bytes(paths: &[PathBuf]) -> Vec<Vec<u8>> {
    assert!(!paths.is_empty(), "no result files");
    paths
        .iter()
        .map(|path| std::fs::read(path).expect("result file"))
        .collect()
}

fn parquet_row_count(path: &Path) -> usize {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let file = std::fs::File::open(path).expect("result parquet");
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("result parquet footer")
        .build()
        .expect("result parquet reader");
    reader
        .map(|batch| batch.expect("result parquet batch").num_rows())
        .sum()
}

/// A second copy of every row group, so a merge of the next run is visible
/// as a row count rather than only as different bytes.
fn double_parquet_rows(path: &Path) {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::arrow::ArrowWriter;
    let file = std::fs::File::open(path).expect("result parquet");
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("result parquet footer");
    let schema = builder.schema().clone();
    let batches: Vec<_> = builder
        .build()
        .expect("result parquet reader")
        .map(|batch| batch.expect("result parquet batch"))
        .collect();
    let mut writer =
        ArrowWriter::try_new(std::fs::File::create(path).expect("rewrite"), schema, None)
            .expect("writer");
    for batch in batches.iter().chain(batches.iter()) {
        writer.write(batch).expect("write batch");
    }
    writer.close().expect("close");
}

/// The leaf a run publishes in every partition it writes: part 1 of its own
/// metadata run id. One leaf per written partition;
/// the `001` leaves room for a future multipart writer without implementing
/// one here.
///
/// A helper rather than a string literal per test, because the name is a
/// cross-test contract: it appears in assertions about publication, append
/// coexistence, and overwrite cleanup.
fn run_part_leaf(run_id: &str) -> String {
    format!("{run_id}-part-001.parquet")
}

/// The fixture's plumbing with a different run id and write mode, for the
/// multi-run tests: `annotations` carries the run id, so both are overridden
/// together rather than one drifting from the other.
fn run_config_as(run_id: &str, write_mode: WriteMode, fixture: &Fixture) -> CausalRunConfig {
    CausalRunConfig {
        annotations: RunAnnotations {
            run_id: Some(RunId::parse(run_id).unwrap()),
            ..RunAnnotations::default()
        },
        write_mode,
        ..fixture.run_config()
    }
}

/// A repeated run id under `ErrorIfExists` is refused by the run session before any
/// source is touched, so the results and the surviving sidecar are unchanged.
#[test]
fn a_repeated_run_id_is_refused_before_results_change() {
    let fixture = Fixture::new();
    let sources = panel(2);
    let run_config = CausalRunConfig {
        write_mode: WriteMode::ErrorIfExists,
        ..fixture.run_config()
    };
    run_with(&run_config, &fixture.config(), &as_sources(&sources), None).expect("first run");
    let results = file_bytes(&fixture.final_files(tables::MR_RESULTS));
    let sidecar = fixture.metadata();
    let reads: Vec<_> = sources.iter().map(|s| (s.scans(), s.loads())).collect();

    let err = run_with(&run_config, &fixture.config(), &as_sources(&sources), None)
        .expect_err("a repeated run id must be refused");
    assert!(
        matches!(err, CausalError::RunMetadata(_)) && err.to_string().contains("already exists"),
        "{err}"
    );
    assert_eq!(
        sources
            .iter()
            .map(|s| (s.scans(), s.loads()))
            .collect::<Vec<_>>(),
        reads
    );
    assert_eq!(
        file_bytes(&fixture.final_files(tables::MR_RESULTS)),
        results
    );
    assert_eq!(fixture.metadata(), sidecar);
}

/// Under `Overwrite` a repeated run id replaces the results and the sidecar together,
/// and the sidecar describes the second run's grid.
#[test]
fn an_overwrite_rerun_replaces_results_and_sidecar_together() {
    let fixture = Fixture::new();
    let sources = panel(3);
    run(&fixture, &fixture.config(), &as_sources(&sources), None).expect("full grid");
    let results = file_bytes(&fixture.final_files(tables::MR_RESULTS));
    let rewritten = fixture
        .final_files(tables::MR_RESULTS)
        .into_iter()
        .find(|path| {
            path.parent()
                .and_then(|parent| parent.file_name())
                .is_some_and(|name| name == "outcome_id=trait1")
                && path
                    .file_name()
                    .is_some_and(|name| name == std::ffi::OsStr::new(&run_part_leaf("test-run")))
        })
        .expect("the full grid writes trait1");
    let first_run_rows = parquet_row_count(&rewritten);
    double_parquet_rows(&rewritten);
    let rewritten_rows_before = parquet_row_count(&rewritten);
    assert_eq!(
        rewritten_rows_before,
        first_run_rows * 2,
        "the seed must add rows the second run did not write"
    );
    let omitted = fixture
        .final_files(tables::MR_RESULTS)
        .into_iter()
        .find(|path| {
            path.parent()
                .and_then(|parent| parent.file_name())
                .is_some_and(|name| name == "outcome_id=trait2")
                && path
                    .file_name()
                    .is_some_and(|name| name == std::ffi::OsStr::new(&run_part_leaf("test-run")))
        })
        .expect("the full grid writes trait2");
    let omitted_rows = parquet_row_count(&omitted);
    assert_eq!(
        fixture.metadata()["analysis_specific"]["inputs"]["n_pairs_planned"],
        9
    );

    let narrowed = PairwiseMrConfig {
        pairs: PairPolicy::ExposuresVsOutcomes {
            exposures: vec!["trait0".to_string()],
            outcomes: vec!["trait1".to_string()],
        },
        ..fixture.config()
    };
    let summary = run(&fixture, &narrowed, &as_sources(&sources), None).expect("narrowed rerun");
    assert_eq!(summary.n_pairs, 1);

    assert_ne!(
        file_bytes(&fixture.final_files(tables::MR_RESULTS)),
        results
    );
    let sidecar = fixture.metadata();
    assert_eq!(sidecar["status"], "ok");
    let specific = &sidecar["analysis_specific"];
    assert_eq!(
        specific["parameters"]["pair_policy"],
        "exposures_vs_outcomes"
    );
    assert_eq!(specific["inputs"]["n_pairs_planned"], 1);
    let rewritten_after = fixture
        .final_files(tables::MR_RESULTS)
        .into_iter()
        .find(|path| path == &rewritten)
        .expect("the rewritten outcome partition stays");
    assert_eq!(
        parquet_row_count(&rewritten_after),
        summary.n_pairs,
        "the rewritten outcome equals the second run ({}), not the seeded {}",
        summary.n_pairs,
        rewritten_rows_before
    );
    let omitted_after = fixture
        .final_files(tables::MR_RESULTS)
        .into_iter()
        .find(|path| path == &omitted)
        .expect("an outcome this rerun does not rewrite stays");
    assert_eq!(
        parquet_row_count(&omitted_after),
        omitted_rows,
        "overwrite must not clear an outcome partition this run does not write"
    );
}

// ---------------------------------------------------------------------------
// Run-named leaves
// ---------------------------------------------------------------------------

/// **The run-naming contract test.** Both tables name every leaf after the run's own
/// metadata run id, for an id the operator pinned and for one the session
/// generated, so the filename never exposes a staging UUID or an internal id
/// the sidecar does not record.
///
/// The sidecar is the identity the name must agree with: a reader discovers
/// runs by their sidecars and their rows by the leaves, and the two must join
/// on the same string.
#[test]
fn both_tables_name_their_leaves_after_the_effective_run_id() {
    // The pinned id: the fixture's "test-run".
    let fixture = Fixture::new();
    let sources = panel(2);
    let summary =
        run(&fixture, &fixture.config(), &as_sources(&sources), None).expect("the run succeeds");
    assert_eq!(summary.run_id, "test-run");
    for table in tables::PAIRWISE {
        let files = fixture.final_files(table);
        assert!(!files.is_empty(), "{table} wrote leaves");
        for path in &files {
            assert_eq!(
                path.file_name().unwrap(),
                std::ffi::OsStr::new(&run_part_leaf("test-run")),
                "{table} must name every leaf after the run's own id: {path:?}"
            );
        }
    }
    assert_eq!(fixture.metadata()["run_id"], "test-run");

    // The generated id: no annotation pins one, so the session assigns it and
    // the leaves and the sidecar must carry that same id.
    let generated = Fixture::new();
    let run_config = CausalRunConfig {
        annotations: RunAnnotations::default(),
        ..generated.run_config()
    };
    let summary = run_with(
        &run_config,
        &generated.config(),
        &as_sources(&sources),
        None,
    )
    .expect("the generated-id run succeeds");
    let run_id = summary.run_id.clone();
    assert!(!run_id.is_empty(), "the session must assign a run id");
    for table in tables::PAIRWISE {
        let files = generated.final_files(table);
        assert!(!files.is_empty(), "{table} wrote leaves");
        for path in &files {
            assert_eq!(
                path.file_name().unwrap(),
                std::ffi::OsStr::new(&run_part_leaf(&run_id)),
                "{table} must name every leaf after the generated id: {path:?}"
            );
        }
    }
    let sidecar = generated.metadata_for(&run_id);
    assert_eq!(
        sidecar["run_id"], run_id,
        "the leaf name and the sidecar must join on one id"
    );
    assert_eq!(sidecar["analysis_type"], "causal_pairwise_mr");
}

/// Overwrite keeps this stage's existing cleanup scope — whole planned outcome
/// partitions — so a *different-id* overwrite removes the old id's leaves
/// exactly where the run writes and nowhere else. A partition the rerun does
/// not plan keeps the old id's leaf untouched.
#[test]
fn a_different_id_overwrite_replaces_only_the_planned_partitions_leaves() {
    let fixture = Fixture::new();
    let sources = panel(3);
    run(&fixture, &fixture.config(), &as_sources(&sources), None).expect("full grid");

    let narrowed = PairwiseMrConfig {
        pairs: PairPolicy::ExposuresVsOutcomes {
            exposures: vec!["trait0".to_string()],
            outcomes: vec!["trait1".to_string()],
        },
        ..fixture.config()
    };
    run_with(
        &run_config_as("second-run", WriteMode::Overwrite, &fixture),
        &narrowed,
        &as_sources(&sources),
        None,
    )
    .expect("the narrowed rerun");

    for table in tables::PAIRWISE {
        // The planned partition was removed with the directory, so only the
        // new id's leaf is in it: the old id's leaf must not survive beside it.
        assert_eq!(
            fixture.partition_leaves(table, "trait1"),
            vec![PathBuf::from(fixture.output())
                .join(table)
                .join("outcome_id=trait1")
                .join(run_part_leaf("second-run"))],
            "{table}: overwrite removes the planned partition, then publishes the new id's leaf"
        );
        // A partition this rerun does not plan keeps the old id's leaf.
        for unplanned in ["trait0", "trait2"] {
            assert_eq!(
                fixture.partition_leaves(table, unplanned),
                vec![PathBuf::from(fixture.output())
                    .join(table)
                    .join(format!("outcome_id={unplanned}"))
                    .join(run_part_leaf("test-run"))],
                "{table} outcome {unplanned}: not planned by the rerun, so its old leaf stays"
            );
        }
    }
    // Both sidecars survive: different ids, different files.
    assert_eq!(fixture.metadata_for("test-run")["run_id"], "test-run");
    assert_eq!(fixture.metadata_for("second-run")["run_id"], "second-run");
}

/// A loader failure after the run id is assigned is recorded as `status=failed`.
#[test]
fn an_input_load_failure_writes_a_failed_sidecar() {
    let fixture = Fixture::new();
    let run_config = CausalRunConfig {
        annotations: RunAnnotations {
            run_id: Some(RunId::parse("test-run").unwrap()),
            description: Some("missing panel".to_string()),
            tags: vec!["cohort".to_string()],
            ..RunAnnotations::default()
        },
        ..fixture.run_config()
    };
    let err = run_pairwise_mr(&run_config, &fixture.config(), || {
        Err::<PairwiseMrInputs<'_>, _>(CausalError::Output("gwas tree missing".to_string()))
    })
    .expect_err("the load failure is the run error");
    assert!(err.to_string().contains("gwas tree missing"), "{err}");

    let sidecar = fixture.metadata();
    assert_eq!(sidecar["status"], "failed");
    assert_eq!(sidecar["run_id"], "test-run");
    assert_eq!(sidecar["description"], "missing panel");
    assert_eq!(sidecar["tags"], serde_json::json!(["cohort"]));
    assert_eq!(sidecar["analysis_specific"]["inputs"]["n_traits"], 0);
}

/// An exposure no variant instruments has no pairs at all, rather than K failed ones. It
/// is recorded once, and the pair accounting still closes over its whole row of the
/// grid — which is what stops a legitimately uninstrumented trait from reading as lost
/// pairs.
#[test]
fn an_exposure_with_no_instruments_is_recorded_once_and_still_accounted_for() {
    let fixture = Fixture::new();
    let instrumented = Arc::new(CountingSource::new(
        "instrumented",
        vec![row("1:100:A:G", 100, 0.10, "A", "G")],
    ));
    let mut null_row = row("1:100:A:G", 100, 0.10, "A", "G");
    null_row.p_value = 0.5;
    let uninstrumented = Arc::new(CountingSource::new("uninstrumented", vec![null_row]));

    let summary = run(
        &fixture,
        &fixture.config(),
        &[
            instrumented.clone() as Arc<dyn SumstatSource>,
            uninstrumented.clone() as Arc<dyn SumstatSource>,
        ],
        None,
    )
    .expect("one dead exposure is not a failed run");

    assert_eq!(summary.counts.exposures_without_instruments, 1);
    assert_eq!(
        summary.error_counts.get("insufficient_instruments"),
        Some(&1),
        "recorded once against the exposure, not once per pair"
    );
    assert!(summary.pairs_accounted_for(1));
    assert_eq!(
        uninstrumented.loads(),
        1,
        "it was never loaded as an exposure, only as the other trait's outcome"
    );
}
