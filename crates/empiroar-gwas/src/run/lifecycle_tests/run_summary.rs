// End-of-run summary: the sidecar's per-phenotype counts match the
// written rows, and the log ends with the summary block, then the sidecar
// path.

/// `run`'s result and the info lines this workspace logged on this thread
/// while it ran, in order. A multi-line record is one entry.
fn logged<R>(run: impl FnOnce() -> R) -> (R, Vec<String>) {
    let census = crate::log_census::CensusGuard::install_info();
    census.reset();
    let result = {
        let _noted = crate::log_census::NotedCall::enter().expect("census owns the logger");
        run()
    };
    (result, census.noted_lines())
}

fn line_index(lines: &[String], prefix: &str) -> usize {
    lines
        .iter()
        .position(|line| line.starts_with(prefix))
        .unwrap_or_else(|| panic!("no line starts with {prefix:?} in {lines:#?}"))
}

/// The sidecar's `phenotype_stats`, summed per regression type label.
fn sidecar_type_counts(sidecar: &serde_json::Value) -> std::collections::BTreeMap<String, usize> {
    const FIELDS: [(&str, &str); 5] = [
        ("n_score_tests", "ScoreTest"),
        ("n_spa_tests", "SPA"),
        ("n_firth_regressions", "FirthRegression"),
        ("n_fisher_exact", "FisherExact"),
        ("n_linear_regressions", "LinearRegression"),
    ];
    let mut counts = std::collections::BTreeMap::new();
    for sample_set in sidecar["analysis_specific"]["sample_sets"].as_array().unwrap() {
        for phenotype in sample_set["phenotype_stats"].as_array().into_iter().flatten() {
            for (field, label) in FIELDS {
                let rows = phenotype[field].as_u64().unwrap() as usize;
                if rows > 0 {
                    *counts.entry(label.to_string()).or_insert(0) += rows;
                }
            }
        }
    }
    counts
}

fn write_mixed_phenotypes(config: &mut GwasConfig) {
    let qt: Vec<f64> = (0..60u32).map(|i| f64::from(i % 5) * 0.3 + f64::from(i % 7) * 0.1).collect();
    write_phenotype_columns(config, &[("bt", alternating_cases()), ("qt", qt)]);
    config.phenotype_plan =
        PhenotypePlan::from_requested(Some(vec!["bt".to_string(), "qt".to_string()]));
    config.trait_type = None;
}

/// An auto-detect run with one binary and one quantitative column records
/// per-phenotype counts that equal the written rows, and its log ends with
/// a summary naming both trait types, then the sidecar path.
#[test]
fn a_mixed_auto_detect_run_ends_with_both_trait_types_then_the_sidecar_path() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    write_mixed_phenotypes(&mut config);
    pin(&mut config, "mixed-summary");

    let (result, lines) = logged(|| execute_gwas_analysis(config.clone()));
    result.expect("mixed run");

    let sidecar_path = gwas_sidecar(&config, "mixed-summary");
    let sidecar = read_json(&sidecar_path);
    let written = regression_type_counts(&result_leaf_batches(Path::new(&config.output_path)));
    assert!(written.contains_key("LinearRegression"), "{written:?}");
    assert!(written.len() > 1, "the binary column must write rows: {written:?}");
    assert_eq!(sidecar_type_counts(&sidecar), written);
    for sample_set in sidecar["analysis_specific"]["sample_sets"].as_array().unwrap() {
        let ids: Vec<&str> = sample_set["phenotype_stats"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["phenotype_id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, ["bt", "qt"], "sorted per sample set");
    }

    let completed = line_index(&lines, "GWAS completed:");
    let summary = line_index(&lines, "GWAS run summary:");
    let wrote = line_index(&lines, "Wrote gwas run metadata to ");
    assert!(completed < summary && summary + 1 == wrote, "{lines:#?}");
    let block = &lines[summary];
    assert!(block.contains("\n  strategy: trait type auto-detect; "), "{block}");
    assert!(block.contains("\n  binary: 2 pairs (1 phenotype, 2 sample sets), "), "{block}");
    assert!(
        block.contains("\n  quantitative: 2 pairs (1 phenotype, 2 sample sets), "),
        "{block}"
    );
    assert!(
        lines[wrote].ends_with(&sidecar_path.display().to_string()),
        "{}",
        lines[wrote]
    );

    // A resume with every partition present scans nothing and still ends
    // with the block.
    config.write_mode = WriteMode::AppendSkipExisting;
    pin(&mut config, "mixed-resume");
    let (result, lines) = logged(|| execute_gwas_analysis(config.clone()));
    result.expect("resume");
    let block = &lines[line_index(&lines, "GWAS run summary:")];
    assert!(block.ends_with("\n  rows written: 0"), "{block}");

    // Reusing the first run id keeps its sidecar, which a zero-row block
    // would misdescribe, so no block is logged.
    pin(&mut config, "mixed-summary");
    let (result, lines) = logged(|| execute_gwas_analysis(config.clone()));
    result.expect("resume under the first run id");
    assert!(
        !lines.iter().any(|line| line.starts_with("GWAS run summary:")),
        "{lines:#?}"
    );
    assert_eq!(read_json(&sidecar_path), sidecar, "the first document stays");
}

/// Inline meta prints its own block before the GWAS block, each followed
/// by its sidecar path. A quantitative-only run reports no binary group.
#[test]
fn inline_meta_prints_its_block_before_the_gwas_block() {
    let temp = tempfile::tempdir().unwrap();
    let meta_dir = temp.path().join("meta");
    let mut config = runnable_gwas_config(temp.path());
    config.meta_output_dir = Some(meta_dir.display().to_string());
    pin(&mut config, "meta-summary");

    let (result, lines) = logged(|| execute_gwas_analysis(config.clone()));
    result.expect("inline meta run");

    let meta_block = line_index(&lines, "Meta-analysis run summary:");
    let meta_wrote = line_index(&lines, "Wrote meta_ivw_fe run metadata to ");
    let gwas_block = line_index(&lines, "GWAS run summary:");
    let gwas_wrote = line_index(&lines, "Wrote gwas run metadata to ");
    assert!(
        meta_block + 1 == meta_wrote && meta_wrote < gwas_block && gwas_block + 1 == gwas_wrote,
        "{lines:#?}"
    );
    let meta = read_json(&meta_sidecar(&meta_dir, "meta-summary"));
    let records = meta["analysis_specific"]["n_meta_records"].as_u64().unwrap();
    assert!(
        lines[meta_block].contains(&format!("\n  {records} variants written")),
        "{}",
        lines[meta_block]
    );
    let block = &lines[gwas_block];
    assert!(block.contains("\n  quantitative: 2 pairs (1 phenotype, 2 sample sets), "), "{block}");
    assert!(!block.contains("\n  binary: "), "{block}");
    assert!(block.contains("; inline meta-analysis on ("), "{block}");
}

/// A failed run records its error on the sidecar, and the log names the
/// failed sidecar, then the one-line strategy.
#[test]
fn a_failed_run_records_its_error_and_logs_the_failed_sidecar_then_the_strategy() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    config.phenotype_data_path = temp.path().join("missing").display().to_string();
    pin(&mut config, "failed-summary");

    let (result, lines) = logged(|| execute_gwas_analysis(config.clone()));
    let error = result.expect_err("a missing phenotype input must fail").to_string();

    let sidecar = read_json(&gwas_sidecar(&config, "failed-summary"));
    assert_eq!(sidecar["status"], "failed");
    assert_eq!(sidecar["analysis_specific"]["error_message"], error);
    let wrote = line_index(&lines, "Wrote failed gwas run metadata to ");
    let strategy = line_index(&lines, "GWAS strategy: trait type ");
    assert_eq!(wrote + 1, strategy, "{lines:#?}");
    assert!(
        !lines.iter().any(|line| line.starts_with("GWAS run summary:")),
        "a failed run has no summary block: {lines:#?}"
    );
}
