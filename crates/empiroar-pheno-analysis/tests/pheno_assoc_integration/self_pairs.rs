// Included into `pheno_assoc_integration`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

// ---- Self-pair skipping ----

/// `n_self_pairs_skipped` from the run metadata, or `None` when the key is
/// absent (the shape a run with disjoint axes must still produce).
fn self_pairs_skipped_in_metadata(
    output: &Path,
    run_id: &str,
) -> Result<Option<u64>, Box<dyn Error>> {
    let path = output
        .join("metadata")
        .join(format!("pheno_assoc_run__{run_id}.jsonl"));
    let content = std::fs::read_to_string(&path)?;
    let line = content.lines().next().ok_or("empty metadata file")?;
    let value: serde_json::Value = serde_json::from_str(line)?;
    Ok(value["analysis_specific"]["n_self_pairs_skipped"].as_u64())
}

/// The ordered (predictor, response) pairs present in the written results.
fn written_pairs(output: &Path) -> Result<Vec<(String, String)>, Box<dyn Error>> {
    let df = read_results(output)?;
    let predictors = df.column("predictor_id")?.str()?;
    let responses = df.column("response_id")?.str()?;
    let mut pairs: Vec<(String, String)> = (0..df.height())
        .map(|i| {
            (
                predictors.get(i).unwrap_or_default().to_string(),
                responses.get(i).unwrap_or_default().to_string(),
            )
        })
        .collect();
    pairs.sort();
    Ok(pairs)
}

/// An all-by-all run over overlapping axes must emit no diagonal row.
///
/// Before self-pair skipping, each of the three shared columns produced a
/// degenerate self-row (`r = 1`, `p` at the reporting floor) that no consumer
/// could distinguish from a real association by schema alone. The row-count
/// contract is therefore `P * R - |intersection|`, not `P * R`.
///
/// `block_size` is 2 over 3 columns per axis, so the diagonal is spread across
/// multiple block pairs rather than confined to one, which is where a
/// block-local skip would leak rows.
#[test]
fn overlapping_axes_emit_no_diagonal_rows() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let shared_dir = tmp.path().join("shared");
    let output_dir = tmp.path().join("out");
    let axis = ["c0", "c1", "c2"];
    write_shared_columns(&shared_dir, "data.parquet", &axis)?;

    // Both axes read the same table with the same selection: the fully
    // overlapping all-by-all case the driver notebook runs.
    let config = shared_column_config(&shared_dir, &shared_dir, &output_dir, &axis, &axis, 2);
    let summary = run_pheno_assoc(config)?;

    let p = axis.len();
    let expected_rows = p * p - p;
    assert_eq!(
        summary.rows_written, expected_rows,
        "a fully overlapping {p}x{p} grid yields P * R - |intersection| rows"
    );
    assert_eq!(
        summary.self_pairs_skipped, p,
        "every column on both axes is one skipped self-pair"
    );
    assert_eq!(
        summary.rows_written + summary.self_pairs_skipped,
        summary.n_predictors * summary.n_responses_fit,
        "the summary must let a caller reconcile against the visited grid"
    );
    assert_eq!(
        summary.n_responses_fit, summary.n_responses,
        "a fresh run prunes nothing, so the visited axis is the requested one"
    );

    let pairs = written_pairs(&output_dir)?;
    assert_eq!(
        pairs.len(),
        expected_rows,
        "no extra or missing rows on disk"
    );
    assert!(
        pairs
            .iter()
            .all(|(predictor, response)| predictor != response),
        "no row may regress a column on itself: {pairs:?}"
    );
    // Every off-diagonal ordered pair is still present: skipping must not
    // suppress the reverse direction, which is a genuinely different fit.
    let expected_pairs: Vec<(String, String)> = {
        let mut expected: Vec<(String, String)> = axis
            .iter()
            .flat_map(|p| axis.iter().map(move |r| (p.to_string(), r.to_string())))
            .filter(|(p, r)| p != r)
            .collect();
        expected.sort();
        expected
    };
    assert_eq!(pairs, expected_pairs);

    assert_eq!(
        self_pairs_skipped_in_metadata(&output_dir, &summary.run_id)?,
        Some(p as u64),
        "the sidecar count must agree with the summary"
    );

    Ok(())
}

/// A partial overlap is the general case: only the shared names are skipped, and
/// the unshared columns keep the full product.
#[test]
fn partial_axis_overlap_skips_only_the_shared_columns() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let shared_dir = tmp.path().join("shared");
    let output_dir = tmp.path().join("out");
    write_shared_columns(&shared_dir, "data.parquet", &["c0", "c1", "c2", "c3"])?;

    // predictors {c0, c1, c2} x responses {c2, c3}: the intersection is {c2}.
    let predictors = ["c0", "c1", "c2"];
    let responses = ["c2", "c3"];
    let config = shared_column_config(
        &shared_dir,
        &shared_dir,
        &output_dir,
        &predictors,
        &responses,
        2,
    );
    let summary = run_pheno_assoc(config)?;

    assert_eq!(summary.self_pairs_skipped, 1, "only c2 collides");
    assert_eq!(summary.rows_written, predictors.len() * responses.len() - 1);

    let pairs = written_pairs(&output_dir)?;
    assert!(
        !pairs.contains(&("c2".to_string(), "c2".to_string())),
        "the one diagonal pair is absent: {pairs:?}"
    );
    assert!(
        pairs.contains(&("c2".to_string(), "c3".to_string())),
        "a shared column is still fit against the columns it differs from"
    );
    assert!(
        pairs.contains(&("c0".to_string(), "c2".to_string())),
        "a shared column is still a valid response for a different predictor"
    );

    Ok(())
}

/// The row-count fields of one run's metadata sidecar:
/// `(n_predictors, n_responses, n_responses_fit, total_results_count,
/// n_self_pairs_skipped)`. Read from JSON rather than the typed struct so the
/// assertion pins the wire format a Python consumer actually sees, including the
/// omit-when-zero shape of `n_self_pairs_skipped`.
fn row_count_facts_in_metadata(
    output: &Path,
    run_id: &str,
) -> Result<(u64, u64, u64, u64, u64), Box<dyn Error>> {
    let path = output
        .join("metadata")
        .join(format!("pheno_assoc_run__{run_id}.jsonl"));
    let content = std::fs::read_to_string(&path)?;
    let line = content.lines().next().ok_or("empty metadata file")?;
    let value: serde_json::Value = serde_json::from_str(line)?;
    let analysis = &value["analysis_specific"];
    let field = |key: &str| -> Result<u64, Box<dyn Error>> {
        analysis[key]
            .as_u64()
            .ok_or_else(|| format!("`{key}` missing from the sidecar").into())
    };
    Ok((
        field("n_predictors")?,
        field("n_responses")?,
        field("n_responses_fit")?,
        field("total_results_count")?,
        // Omitted when zero, which is the documented shape.
        analysis["n_self_pairs_skipped"].as_u64().unwrap_or(0),
    ))
}

/// Self-pair skipping and an `append-skip-existing` resume interact, and the
/// documented row-count identity has to survive that interaction.
///
/// `n_self_pairs_skipped` and `total_results_count` are both tallied over the
/// pairs a run *visits*, but the requested response axis (`n_responses`) is not
/// pruned. So an identity stated as
/// `total_results_count = n_predictors * n_responses - n_self_pairs_skipped`
/// is false on any resume: a pruned response contributes neither a row nor a
/// diagonal skip, leaving `n_predictors` phantom rows per pruned column.
/// `n_responses_fit` is the visited count the identity must be stated against.
///
/// Two phases over overlapping axes ({c0,c1,c2} on both sides, so the diagonal
/// is non-empty in each phase):
///
/// 1. seed `{c0,c1}` responses under `append-skip-existing` — nothing to prune,
///    so `n_responses_fit == n_responses` and the requested-axis form happens to
///    hold too;
/// 2. resume the full `{c0,c1,c2}` response axis — c0 and c1 are pruned, so
///    `n_responses_fit == 1` while `n_responses == 3`. Here the two forms
///    diverge: the true count is `3 * 1 - 1 = 2`, the requested-axis form
///    predicts `3 * 3 - 1 = 8`.
///
/// `block_size` is 2 over 3 columns so the diagonal is spread across block pairs
/// in phase 1, where a block-local skip would leak rows.
#[test]
fn append_skip_existing_resume_keeps_the_row_count_identity_true() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let shared_dir = tmp.path().join("shared");
    let output_dir = tmp.path().join("out");
    let axis = ["c0", "c1", "c2"];
    write_shared_columns(&shared_dir, "data.parquet", &axis)?;

    // Asserts the identity the sidecar and the summary both claim, over the
    // axis each run actually visited.
    let assert_identity =
        |summary: &PhenoAssocSummary, phase: &str| -> Result<(), Box<dyn Error>> {
            assert_eq!(
                summary.rows_written,
                summary.n_predictors * summary.n_responses_fit - summary.self_pairs_skipped,
                "{phase}: the summary identity must hold over the visited axis"
            );
            let (n_predictors, n_responses, n_responses_fit, total, skipped) =
                row_count_facts_in_metadata(&output_dir, &summary.run_id)?;
            assert_eq!(
                (
                    n_predictors as usize,
                    n_responses as usize,
                    n_responses_fit as usize,
                    total as usize,
                    skipped as usize,
                ),
                (
                    summary.n_predictors,
                    summary.n_responses,
                    summary.n_responses_fit,
                    summary.rows_written,
                    summary.self_pairs_skipped,
                ),
                "{phase}: the sidecar must agree with the summary field for field"
            );
            assert_eq!(
                total,
                n_predictors * n_responses_fit - skipped,
                "{phase}: the sidecar identity must hold over the visited axis"
            );
            Ok(())
        };

    // Phase 1: seed two of the three response partitions. Nothing exists yet, so
    // nothing is pruned and the visited axis equals the requested one.
    let mut seed = shared_column_config(
        &shared_dir,
        &shared_dir,
        &output_dir,
        &axis,
        &["c0", "c1"],
        2,
    );
    seed.write_mode = WriteMode::AppendSkipExisting;
    let seeded = run_pheno_assoc(seed)?;
    assert_eq!(
        (seeded.n_responses, seeded.n_responses_fit),
        (2, 2),
        "an unpruned run's visited axis equals its requested axis"
    );
    assert_eq!(
        seeded.self_pairs_skipped, 2,
        "the seed visits the (c0,c0) and (c1,c1) diagonal pairs"
    );
    assert_eq!(seeded.rows_written, 3 * 2 - 2);
    assert_identity(&seeded, "seed")?;

    // Phase 2: resume over the full response axis. c0 and c1 already hold
    // output, so only c2 is visited.
    let mut resume = shared_column_config(&shared_dir, &shared_dir, &output_dir, &axis, &axis, 2);
    resume.write_mode = WriteMode::AppendSkipExisting;
    let resumed = run_pheno_assoc(resume)?;
    assert_eq!(
        (resumed.n_responses, resumed.n_responses_fit),
        (3, 1),
        "the resume requests three responses and visits only the unwritten one"
    );
    assert_eq!(
        resumed.self_pairs_skipped, 1,
        "only the (c2,c2) diagonal pair is visited on resume"
    );
    assert_eq!(
        resumed.rows_written, 2,
        "3 predictors x the 1 visited response, less its (c2,c2) diagonal"
    );
    assert_identity(&resumed, "resume")?;

    // The phase-2 divergence is the whole point: pin that the requested axis
    // really would have given a different (wrong) answer, so this test cannot
    // pass vacuously if `n_responses_fit` were wired to `n_responses`.
    assert_ne!(
        resumed.rows_written,
        resumed.n_predictors * resumed.n_responses - resumed.self_pairs_skipped,
        "the requested-axis form must be observably false on this resume"
    );

    // The two phases together cover the full off-diagonal grid exactly once, so
    // the identity holding per run also composes to the right total on disk.
    let pairs = written_pairs(&output_dir)?;
    assert_eq!(
        pairs.len(),
        seeded.rows_written + resumed.rows_written,
        "seed and resume rows accumulate without duplication"
    );
    assert_eq!(pairs.len(), axis.len() * axis.len() - axis.len());
    assert!(
        pairs
            .iter()
            .all(|(predictor, response)| predictor != response),
        "no diagonal row may survive either phase: {pairs:?}"
    );

    Ok(())
}
