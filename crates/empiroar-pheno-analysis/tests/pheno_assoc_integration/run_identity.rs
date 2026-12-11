// Included into `pheno_assoc_integration`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

fn annotated(mut config: PhenoAssocConfig, run_id: &str) -> PhenoAssocConfig {
    config.annotations = RunAnnotations {
        run_id: Some(RunId::parse(run_id).unwrap()),
        description: Some("lifecycle".to_string()),
        ..RunAnnotations::default()
    };
    config
}

/// Every result parquet under `output` with its bytes, in path order.
fn result_file_bytes(output: &Path) -> Result<Vec<(std::path::PathBuf, Vec<u8>)>, Box<dyn Error>> {
    let mut files = Vec::new();
    let mut pending = vec![output.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir)? {
            let path = entry?.path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|ext| ext == "parquet") {
                let bytes = std::fs::read(&path)?;
                files.push((path, bytes));
            }
        }
    }
    files.sort();
    assert!(
        !files.is_empty(),
        "no result files under {}",
        output.display()
    );
    Ok(files)
}

fn sidecar(output: &Path, run_id: &str) -> Result<serde_json::Value, Box<dyn Error>> {
    let root = output.to_str().ok_or("non-utf8 output")?;
    Ok(read_run_metadata(
        &LocalStorageBackend::new(),
        root,
        PHENO_ASSOC_RUN,
        run_id,
    )?)
}

/// Sorted `*.parquet` leaf names directly inside one response partition.
///
/// A partition is the union of its leaves, so this is the complete set of
/// published objects for the `(sample_set_id, response_id)` pair — staging
/// scratch lives under a different root entirely.
fn partition_leaves(
    output: &Path,
    sample_set_id: &str,
    response_id: &str,
) -> Result<Vec<String>, Box<dyn Error>> {
    let dir = output
        .join(format!("sample_set_id={sample_set_id}"))
        .join(format!("response_id={response_id}"));
    let mut names: Vec<String> = std::fs::read_dir(&dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|name| name.ends_with(".parquet"))
        .collect();
    names.sort_unstable();
    Ok(names)
}

/// The published leaf path for one run inside one response partition.
fn leaf_path(
    output: &Path,
    sample_set_id: &str,
    response_id: &str,
    leaf: &str,
) -> std::path::PathBuf {
    output
        .join(format!("sample_set_id={sample_set_id}"))
        .join(format!("response_id={response_id}"))
        .join(leaf)
}

/// Scan one leaf with Hive inference explicitly disabled: a path under
/// `key=value/` directories would otherwise re-append the partition columns,
/// masking what the file actually stores. Returns a `LazyFrame` so callers
/// can project or limit before collecting.
fn scan_leaf_direct(path: &Path) -> Result<LazyFrame, Box<dyn Error>> {
    let no_hive = ScanArgsParquet {
        hive_options: HiveOptions {
            enabled: Some(false),
            ..Default::default()
        },
        ..Default::default()
    };
    Ok(LazyFrame::scan_parquet(PlRefPath::try_from_path(path)?, no_hive)?)
}

/// The leaf name a run's first part publishes under.
fn run_leaf(run_id: &str) -> String {
    format!("{run_id}-part-001.parquet")
}

/// A repeated run id under `ErrorIfExists` is refused by the run session
/// before the output root is inspected, so neither the results nor the
/// surviving sidecar change.
#[test]
fn rerun_with_the_same_run_id_is_refused_before_results_change() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let (predictor_dir, response_dir, covariate_dir, output_dir) = setup_trio(tmp.path())?;
    let config = || {
        annotated(
            base_config(
                &predictor_dir,
                &response_dir,
                &covariate_dir,
                &output_dir,
                WriteMode::ErrorIfExists,
            ),
            "pa-1",
        )
    };
    run_pheno_assoc(config())?;
    let results = result_file_bytes(&output_dir)?;
    let sidecar_path = sidecar_path(
        &LocalStorageBackend::new(),
        output_dir.to_str().unwrap(),
        PHENO_ASSOC_RUN,
        "pa-1",
    );
    let sidecar_before = std::fs::read(&sidecar_path)?;

    let err = run_pheno_assoc(config()).expect_err("a repeated run id must be refused");
    assert!(
        matches!(
            err.downcast_ref::<RunMetadataError>(),
            Some(RunMetadataError::SidecarExists { .. })
        ),
        "expected the session to refuse the repeated run id, got: {err}"
    );
    assert_eq!(result_file_bytes(&output_dir)?, results);
    assert_eq!(std::fs::read(&sidecar_path)?, sidecar_before);
    Ok(())
}

/// `WriteMode::Overwrite` with a repeated run id replaces the results and the
/// sidecar together, and the sidecar describes the second run.
#[test]
fn overwrite_rerun_replaces_results_and_sidecar_together() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let (predictor_dir, response_dir, covariate_dir, output_dir) = setup_trio(tmp.path())?;
    let config = |write_mode| {
        annotated(
            base_config(
                &predictor_dir,
                &response_dir,
                &covariate_dir,
                &output_dir,
                write_mode,
            ),
            "pa-1",
        )
    };
    run_pheno_assoc(config(WriteMode::ErrorIfExists))?;
    assert_eq!(read_results(&output_dir)?.height(), 6);

    let mut rerun = config(WriteMode::Overwrite);
    rerun.predictors = Some(vec!["prot_signal".to_string()]);
    let summary = run_pheno_assoc(rerun)?;
    assert_eq!(summary.run_id, "pa-1");

    assert_eq!(read_results(&output_dir)?.height(), 2);
    // The rerun publishes its own run-named leaf; the cleanup scope
    // removed the first invocation's leaves so each partition holds exactly
    // one leaf again.
    for response in ["qt_response", "bt_response"] {
        assert_eq!(
            partition_leaves(&output_dir, "all_samples", response)?,
            vec![run_leaf("pa-1")],
            "an overwrite rerun must replace prior leaves with its own"
        );
    }
    let doc = sidecar(&output_dir, "pa-1")?;
    assert_eq!(doc["status"], "ok");
    assert_eq!(doc["description"], "lifecycle");
    assert_eq!(doc["analysis_specific"]["total_results_count"], 2);
    assert_eq!(
        doc["analysis_specific"]["parameters"]["write_mode"],
        "overwrite"
    );
    Ok(())
}

/// A caller-pinned run id names the published leaf of every partition,
/// and no legacy `data.parquet` is written alongside it. The sidecar is keyed
/// by the same id the leaves are named after.
#[test]
fn pinned_run_id_names_published_leaves() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let (predictor_dir, response_dir, covariate_dir, output_dir) = setup_trio(tmp.path())?;

    let summary = run_pheno_assoc(annotated(
        base_config(
            &predictor_dir,
            &response_dir,
            &covariate_dir,
            &output_dir,
            WriteMode::Overwrite,
        ),
        "pa-leaf-1",
    ))?;
    assert_eq!(summary.run_id, "pa-leaf-1");

    for response in ["qt_response", "bt_response"] {
        let leaves = partition_leaves(&output_dir, "all_samples", response)?;
        assert_eq!(
            leaves,
            vec![run_leaf("pa-leaf-1")],
            "partition for {response} must hold exactly the run's own leaf"
        );
    }
    assert_eq!(
        sidecar(&output_dir, "pa-leaf-1")?["run_id"],
        "pa-leaf-1",
        "the sidecar must be keyed by the same id the leaves are named after"
    );
    Ok(())
}

/// An automatically generated run id also reaches the leaf name. The
/// filename exposes the metadata identity without opening the metadata or
/// the parquet contents: the only leaf of each partition is named after the
/// id the sidecar is keyed by.
#[test]
fn generated_run_id_names_leaves_matching_the_metadata_sidecar() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let (predictor_dir, response_dir, covariate_dir, output_dir) = setup_trio(tmp.path())?;

    let summary = run_pheno_assoc(base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::Overwrite,
    ))?;
    let run_id = summary.run_id.clone();
    assert!(!run_id.is_empty(), "a generated run id must be non-empty");

    for response in ["qt_response", "bt_response"] {
        assert_eq!(
            partition_leaves(&output_dir, "all_samples", response)?,
            vec![run_leaf(&run_id)],
            "partition for {response} must be named after the generated run id"
        );
    }
    // The metadata sidecar is keyed by — and records — the same id.
    assert_eq!(
        sidecar(&output_dir, &run_id)?["run_id"].as_str(),
        Some(run_id.as_str()),
        "leaf naming and metadata must agree on the run id"
    );
    Ok(())
}

/// `WriteMode::AppendSkipExisting` must skip partitions that already hold
/// output rather than re-writing them. A second full run over an output that
/// already contains every partition writes nothing new, so the row count and
/// `rows_written` stay flat instead of doubling.
#[test]
fn write_mode_append_skip_existing_skips_all_existing_partitions() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let (predictor_dir, response_dir, covariate_dir, output_dir) = setup_trio(tmp.path())?;

    let first = run_pheno_assoc(base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::AppendSkipExisting,
    ))?;
    assert_eq!(first.rows_written, 6);
    assert_eq!(read_results(&output_dir)?.height(), 6);
    assert_eq!(
        fitted_pair_counts(&output_dir, &first.run_id)?,
        (3, 3),
        "first run fits every pair: 3 predictors x (qt linear, bt logistic)"
    );

    // Every partition (one per response) already exists, so the second run must
    // skip all rows: no new writes, and the output is unchanged.
    let second = run_pheno_assoc(base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::AppendSkipExisting,
    ))?;
    assert_eq!(
        second.rows_written, 0,
        "AppendSkipExisting must not re-write partitions that already exist"
    );
    assert_eq!(
        read_results(&output_dir)?.height(),
        6,
        "AppendSkipExisting must leave existing partitions untouched"
    );
    // Skipped partitions must not be fit: with every response already on disk,
    // the resume run fits zero pairs, so pair_model_counts stays at zero rather
    // than counting re-fit-then-discarded work.
    assert_eq!(
        fitted_pair_counts(&output_dir, &second.run_id)?,
        (0, 0),
        "resume run must not fit any already-written pair"
    );
    Ok(())
}

/// `WriteMode::AppendSkipExisting` with partial coverage writes only the
/// partitions that do not yet exist. Seeding just the `qt_response` partition
/// and then running over both responses must write only `bt_response`'s rows.
#[test]
fn write_mode_append_skip_existing_writes_only_missing_partitions() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let (predictor_dir, response_dir, covariate_dir, output_dir) = setup_trio(tmp.path())?;

    // First run restricted to a single response, so only `response_id=qt_response`
    // exists on disk afterward.
    let mut seed = base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::AppendSkipExisting,
    );
    seed.responses = Some(vec!["qt_response".to_string()]);
    let seeded = run_pheno_assoc(seed)?;
    assert_eq!(seeded.rows_written, 3, "one response x three predictors");
    assert_eq!(read_results(&output_dir)?.height(), 3);

    // Full run over both responses: qt_response already exists and is skipped,
    // so only bt_response's three rows are written.
    let full = run_pheno_assoc(base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::AppendSkipExisting,
    ))?;
    assert_eq!(
        full.rows_written, 3,
        "only the missing bt_response partition should be written"
    );
    // Only the missing response is fit; the pre-existing qt_response (linear)
    // partition is skipped before fitting. So the resume run fits three
    // logistic pairs (bt_response x 3 predictors) and zero linear pairs, proving
    // the correct response type was skipped rather than the counts merely summing
    // to three.
    assert_eq!(
        fitted_pair_counts(&output_dir, &full.run_id)?,
        (0, 3),
        "only the missing bt_response's logistic pairs should be fit"
    );

    let df = read_results(&output_dir)?;
    assert_eq!(
        df.height(),
        6,
        "output must hold both responses with no duplicated qt_response rows"
    );
    Ok(())
}

/// A canonical, order-independent projection of a result set: per (predictor,
/// response) pair, the model label plus estimates and error kind. Used to prove
/// streaming is invariant to block boundaries.
///
/// Estimates are compared by their raw bit pattern (`f64::to_bits`) rather than
/// as floats so the comparison is exact and NaN-safe: identical computation
/// must yield identical bits, and a degenerate pair emitting `NaN` compares
/// equal to itself (whereas `NaN != NaN` would make a correct run look
/// non-invariant). `None` stays distinct from any bit pattern.
type PairKey = (String, String);
type PairValue = (String, Option<u64>, Option<u64>, Option<String>);

fn canonical_rows(output: &Path) -> Result<Vec<(PairKey, PairValue)>, Box<dyn Error>> {
    let df = read_results(output)?;
    let predictor = df.column("predictor_id")?.str()?;
    let response = df.column("response_id")?.str()?;
    let test_type = df.column("test_type")?.str()?;
    let error_kind = df.column("error_kind")?.str()?;

    let mut rows = Vec::with_capacity(df.height());
    for i in 0..df.height() {
        let key = (
            predictor.get(i).unwrap_or("").to_string(),
            response.get(i).unwrap_or("").to_string(),
        );
        let value = (
            test_type.get(i).unwrap_or("").to_string(),
            f64_at(&df, "beta", i).map(f64::to_bits),
            f64_at(&df, "p_value", i).map(f64::to_bits),
            error_kind.get(i).map(str::to_string),
        );
        rows.push((key, value));
    }
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(rows)
}

fn run_at_block_size(block_size: usize) -> Result<Vec<(PairKey, PairValue)>, Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let (predictor_dir, response_dir, covariate_dir, output_dir) = setup_trio(tmp.path())?;
    let mut config = base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::Overwrite,
    );
    config.block_size = block_size;
    run_pheno_assoc(config)?;
    canonical_rows(&output_dir)
}

/// Streaming both axes in blocks must not change the result set: a fully
/// streamed run (block_size = 1, so every predictor and response is its own
/// block) must produce byte-identical estimates and identical model labels to a
/// run that loads everything in a single block. This pins the invariant that
/// block boundaries are a memory/scheduling concern only, never a correctness
/// one.
#[test]
fn results_are_invariant_to_block_size() -> Result<(), Box<dyn Error>> {
    let singleton_blocks = run_at_block_size(1)?;
    let single_large_block = run_at_block_size(64)?;

    assert_eq!(
        singleton_blocks.len(),
        6,
        "3 predictors x 2 responses = 6 rows regardless of blocking"
    );
    assert_eq!(
        singleton_blocks, single_large_block,
        "streamed block size must not change estimates, model labels, or error kinds"
    );
    Ok(())
}

/// The fitted-pair model split must also be block-size invariant: 3 predictors
/// x (1 linear qt response, 1 logistic bt response) = (3 linear, 3 logistic) no
/// matter how the axes are chunked.
#[test]
fn fitted_pair_counts_are_invariant_to_block_size() -> Result<(), Box<dyn Error>> {
    fn counts_at(block_size: usize) -> Result<(u64, u64), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let (predictor_dir, response_dir, covariate_dir, output_dir) = setup_trio(tmp.path())?;
        let mut config = base_config(
            &predictor_dir,
            &response_dir,
            &covariate_dir,
            &output_dir,
            WriteMode::Overwrite,
        );
        config.block_size = block_size;
        let summary = run_pheno_assoc(config)?;
        fitted_pair_counts(&output_dir, &summary.run_id)
    }

    assert_eq!(
        counts_at(1)?,
        (3, 3),
        "singleton blocks fit every pair once"
    );
    assert_eq!(
        counts_at(64)?,
        (3, 3),
        "single large block fits the same pairs"
    );
    Ok(())
}

/// Full canonical projection keyed by (predictor, response), including the raw
/// estimate bits, so two runs can be compared pair-by-pair. Unlike
/// [`canonical_rows`] this keeps beta and p_value bit patterns and the model
/// label, which is what proves the axis-orientation branch is a scheduling
/// concern only.
fn canonical_map(
    output: &Path,
) -> Result<std::collections::HashMap<PairKey, PairValue>, Box<dyn Error>> {
    Ok(canonical_rows(output)?.into_iter().collect())
}

/// Assert every ordered `(predictor, response)` pair present in both result
/// sets carries a byte-identical row (model label, beta bits, p_value bits,
/// error kind). Returns the number of pairs compared so callers can pin that
/// the intended shared grid was actually exercised, rather than silently
/// comparing an empty intersection.
fn assert_shared_pairs_identical(
    lhs: &std::collections::HashMap<PairKey, PairValue>,
    rhs: &std::collections::HashMap<PairKey, PairValue>,
) -> usize {
    let mut compared = 0;
    for (key, lhs_value) in lhs {
        if let Some(rhs_value) = rhs.get(key) {
            assert_eq!(
                lhs_value, rhs_value,
                "pair {key:?} must be identical across axis orientations"
            );
            compared += 1;
        }
    }
    compared
}

/// Write a set of shared quantitative columns that can serve on either axis, so
/// the same column name can be a predictor in one run and a response in another.
/// Distinct, deterministic per-column signals keep every pair non-degenerate.
fn write_shared_columns(dir: &Path, file: &str, names: &[&str]) -> Result<(), Box<dyn Error>> {
    let mut columns: Vec<Column> = vec![Series::new("person_id".into(), sample_ids()).into()];
    for (c, name) in names.iter().enumerate() {
        let values: Vec<f64> = (0..N)
            .map(|i| {
                let x = i as f64;
                // A distinct linear+sinusoidal signal per column so no two
                // columns are collinear and every ordered pair is well posed.
                (c as f64 + 1.0) * x / 50.0 + ((i + c) as f64 * 0.7).sin()
            })
            .collect();
        columns.push(Series::new((*name).into(), values).into());
    }
    write_parquet(dir, file, DataFrame::new_infer_height(columns)?)
}

/// Build a config over shared-column inputs with an explicit predictor/response
/// selection and a block size small enough to force multi-block streaming.
fn shared_column_config(
    predictor_dir: &Path,
    response_dir: &Path,
    output_dir: &Path,
    predictors: &[&str],
    responses: &[&str],
    block_size: usize,
) -> PhenoAssocConfig {
    PhenoAssocConfig {
        predictor_data_path: predictor_dir.to_string_lossy().to_string(),
        response_data_path: response_dir.to_string_lossy().to_string(),
        covariate_data_path: None,
        output_path: output_dir.to_string_lossy().to_string(),
        predictors: Some(predictors.iter().map(|s| s.to_string()).collect()),
        responses: Some(responses.iter().map(|s| s.to_string()).collect()),
        covariate_list: None,
        sample_id_column: "person_id".to_string(),
        sample_set_id: "all_samples".to_string(),
        block_size,
        min_samples: Some(10),
        normalize_predictors: false,
        normalize_responses: false,
        logistic_ols_fallback: true,
        covariate_preflight_auto_remediate: false,
        allow_missing_covariates: false,
        output_min_p: None,
        correlation_gate_adjusted_p: None,
        correlation_gate_unadjusted_p: None,
        correlation_gate_fisher_p: None,
        write_mode: WriteMode::Overwrite,
        num_threads: 2,
        annotations: RunAnnotations::default(),
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
    }
}

/// The runner picks the outer streaming axis by column count
/// (`n_predictors <= n_responses` streams predictors on the outside, otherwise
/// responses), producing two structurally different nested-loop code paths.
/// That choice is a read-scheduling concern only: for any (predictor, response)
/// pair fit under both branches, the emitted row must be byte-identical.
///
/// Run A uses 3 predictors x 4 responses (`3 <= 4` => predictor-outer). Run B
/// swaps the axis roles to 4 predictors x 3 responses (`4 > 3` =>
/// response-outer) over the same shared columns. The ordered pairs common to
/// both runs must match exactly, proving the swap does not perturb results.
/// A block size of 1 forces both branches to stream in multiple blocks rather
/// than collapsing to a single-block degenerate case.
///
/// Both axes draw from the same shared column set, so each run's grid also
/// contains self-pairs, which are skipped rather than fit. Row counts are
/// therefore `P * R - |intersection|`. The axes are one column wider than the
/// row-count arithmetic strictly needs so the shared off-diagonal grid stays
/// larger than the diagonal the skip removes: six ordered pairs are still fit
/// under both orientations.
#[test]
fn axis_orientation_branch_does_not_change_results() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let predictor_dir = tmp.path().join("predictors");
    let response_dir = tmp.path().join("responses");

    // Both inputs expose the same four columns so a name can be a predictor in
    // one run and a response in another.
    let shared = ["c0", "c1", "c2", "c3"];
    write_shared_columns(&predictor_dir, "predictors.parquet", &shared)?;
    write_shared_columns(&response_dir, "responses.parquet", &shared)?;

    // Run A: 3 predictors x 4 responses -> predictor-outer branch.
    let out_a = tmp.path().join("out_a");
    let summary_a = run_pheno_assoc(shared_column_config(
        &predictor_dir,
        &response_dir,
        &out_a,
        &["c0", "c1", "c2"],
        &["c0", "c1", "c2", "c3"],
        1,
    ))?;
    // {c0,c1,c2} x {c0..c3}: 12 pairs less the 3 self-pairs (c0, c1, c2).
    assert_eq!(
        summary_a.rows_written, 9,
        "3 predictors x 4 responses, less the 3 shared-name self-pairs"
    );
    assert_eq!(summary_a.self_pairs_skipped, 3);

    // Run B: 4 predictors x 3 responses -> response-outer branch.
    let out_b = tmp.path().join("out_b");
    let summary_b = run_pheno_assoc(shared_column_config(
        &predictor_dir,
        &response_dir,
        &out_b,
        &["c0", "c1", "c2", "c3"],
        &["c0", "c1", "c2"],
        1,
    ))?;
    // {c0..c3} x {c0,c1,c2}: 12 pairs less the same 3 self-pairs.
    assert_eq!(
        summary_b.rows_written, 9,
        "4 predictors x 3 responses, less the 3 shared-name self-pairs"
    );
    assert_eq!(summary_b.self_pairs_skipped, 3);

    let map_a = canonical_map(&out_a)?;
    let map_b = canonical_map(&out_b)?;

    // The off-diagonal ordered pairs over {c0,c1,c2} are fit by both runs --
    // under opposite streaming orientations. Their rows must be byte-identical
    // (model label, beta bits, p_value bits, error kind). The three diagonal
    // pairs are skipped by both runs, so 9 - 3 = 6 shared pairs remain.
    let compared = assert_shared_pairs_identical(&map_a, &map_b);
    assert_eq!(
        compared, 6,
        "every off-diagonal shared ordered pair is compared"
    );
    assert!(
        map_a.keys().chain(map_b.keys()).all(|(p, r)| p != r),
        "neither orientation may emit a diagonal row"
    );

    Ok(())
}

/// The swap decision is `predictor_names.len() <= n_responses_to_fit`, so the
/// equality case (`n_predictors == n_responses`) is the `<=` boundary and must
/// resolve to the predictor-outer branch. This pins that the boundary lands on
/// predictor-outer and that the branch it selects still produces rows identical
/// to the response-outer path.
///
/// The equal run is 3 predictors x 3 responses (`3 <= 3` => predictor-outer).
/// The reference run is 4 predictors x 3 responses (`4 > 3` => response-outer)
/// over the same shared columns, so the off-diagonal ordered pairs in
/// {c0,c1,c2}x{c0,c1,c2} are fit under both branches and must match exactly. A
/// block size of 1 forces multi-block streaming so the equal case cannot
/// collapse to a single block.
///
/// Both axes share column names, so each grid's diagonal is skipped and the row
/// counts are `P * R - |intersection|`.
#[test]
fn equal_axis_counts_use_predictor_outer_and_match_response_outer() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let predictor_dir = tmp.path().join("predictors");
    let response_dir = tmp.path().join("responses");

    let shared = ["c0", "c1", "c2", "c3"];
    write_shared_columns(&predictor_dir, "predictors.parquet", &shared)?;
    write_shared_columns(&response_dir, "responses.parquet", &shared)?;

    // Equal counts: 3 predictors x 3 responses -> `3 <= 3` -> predictor-outer.
    let out_equal = tmp.path().join("out_equal");
    let summary_equal = run_pheno_assoc(shared_column_config(
        &predictor_dir,
        &response_dir,
        &out_equal,
        &["c0", "c1", "c2"],
        &["c0", "c1", "c2"],
        1,
    ))?;
    assert_eq!(
        summary_equal.rows_written, 6,
        "3 predictors x 3 responses, less the 3 self-pairs"
    );
    assert_eq!(summary_equal.self_pairs_skipped, 3);

    // Response-outer reference: 4 predictors x 3 responses -> `4 > 3`.
    let out_ref = tmp.path().join("out_ref");
    let summary_ref = run_pheno_assoc(shared_column_config(
        &predictor_dir,
        &response_dir,
        &out_ref,
        &["c0", "c1", "c2", "c3"],
        &["c0", "c1", "c2"],
        1,
    ))?;
    assert_eq!(
        summary_ref.rows_written, 9,
        "4 predictors x 3 responses, less the 3 self-pairs"
    );

    let map_equal = canonical_map(&out_equal)?;
    let map_ref = canonical_map(&out_ref)?;
    let compared = assert_shared_pairs_identical(&map_equal, &map_ref);
    assert_eq!(
        compared, 6,
        "every off-diagonal {{c0,c1,c2}}x{{c0,c1,c2}} pair must be fit under \
         both branches"
    );
    Ok(())
}

/// `AppendSkipExisting` prunes already-written response partitions from
/// `response_names_to_fit` *before* the swap decision, which compares
/// `predictor_names.len()` against `n_responses_to_fit` (the pruned count), not
/// the full `n_responses`. So resuming a run can flip the outer axis relative to
/// the first run over the same grid. This pins that the flip is still a
/// scheduling concern only: the resumed run's rows are byte-identical to a fresh
/// full run of the same logical grid.
///
/// Grid: 3 predictors x 3 responses. A seed run writes 2 of the 3 response
/// partitions, so the resume sees `n_responses_to_fit = 1`. `3 > 1` =>
/// response-outer on resume, whereas a fresh full run has `3 <= 3` =>
/// predictor-outer. Comparing the resumed output against a fresh full run proves
/// the branch flip does not perturb any row.
///
/// Both axes share column names, so the diagonal is skipped. The skip is
/// per-visited-pair, so the seed accounts for the two self-pairs in the response
/// partitions it wrote and the resume accounts for the remaining one — which is
/// what keeps each run's `self_pairs_skipped` consistent with its own
/// `rows_written`.
#[test]
fn append_skip_existing_prune_flips_axis_but_preserves_rows() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let predictor_dir = tmp.path().join("predictors");
    let response_dir = tmp.path().join("responses");

    let shared = ["c0", "c1", "c2"];
    write_shared_columns(&predictor_dir, "predictors.parquet", &shared)?;
    write_shared_columns(&response_dir, "responses.parquet", &shared)?;

    // Reference: a fresh full 3x3 run. `3 <= 3` => predictor-outer.
    let out_full = tmp.path().join("out_full");
    let full = run_pheno_assoc(shared_column_config(
        &predictor_dir,
        &response_dir,
        &out_full,
        &["c0", "c1", "c2"],
        &["c0", "c1", "c2"],
        1,
    ))?;
    assert_eq!(
        full.rows_written, 6,
        "3 predictors x 3 responses, less the 3 self-pairs"
    );
    assert_eq!(full.self_pairs_skipped, 3);

    // Resume path over a separate output. Seed two response partitions, then run
    // the full grid under AppendSkipExisting so only c2 remains to fit.
    let out_resume = tmp.path().join("out_resume");
    let mut seed = shared_column_config(
        &predictor_dir,
        &response_dir,
        &out_resume,
        &["c0", "c1", "c2"],
        &["c0", "c1"],
        1,
    );
    seed.write_mode = WriteMode::AppendSkipExisting;
    let seeded = run_pheno_assoc(seed)?;
    assert_eq!(
        seeded.rows_written, 4,
        "seed writes c0 and c1 responses, less their 2 self-pairs"
    );
    assert_eq!(
        seeded.self_pairs_skipped, 2,
        "the seed visits (c0,c0) and (c1,c1) only"
    );

    let mut resume = shared_column_config(
        &predictor_dir,
        &response_dir,
        &out_resume,
        &["c0", "c1", "c2"],
        &["c0", "c1", "c2"],
        1,
    );
    resume.write_mode = WriteMode::AppendSkipExisting;
    let resumed = run_pheno_assoc(resume)?;
    // With c0 and c1 pruned, n_responses_to_fit == 1, so `3 > 1` => the resume
    // run takes the response-outer branch even though the full grid is square.
    assert_eq!(
        resumed.rows_written, 2,
        "only the missing c2 response partition is written on resume, less its \
         own self-pair"
    );
    assert_eq!(
        resumed.self_pairs_skipped, 1,
        "the resume visits only the (c2,c2) diagonal pair"
    );

    let map_full = canonical_map(&out_full)?;
    let map_resume = canonical_map(&out_resume)?;
    assert_eq!(
        map_resume.len(),
        6,
        "resumed output holds the full off-diagonal 3x3 grid after seed + resume"
    );
    // Every pair -- those written by the seed's predictor-outer path and those
    // written by the resume's response-outer path -- must match the fresh full
    // run exactly, proving the mid-feature axis flip is result-invariant.
    let compared = assert_shared_pairs_identical(&map_full, &map_resume);
    assert_eq!(
        compared, 6,
        "all six off-diagonal pairs compared across the branch flip"
    );
    Ok(())
}
