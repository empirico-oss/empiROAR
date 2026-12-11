#[test]
fn inline_meta_writes_its_sidecar_under_the_gwas_run_id() {
    let temp = tempfile::tempdir().unwrap();
    let meta_dir = temp.path().join("meta");
    let mut config = runnable_gwas_config(temp.path());
    config.meta_output_dir = Some(meta_dir.display().to_string());
    pin(&mut config, "gwas-meta");
    config.annotations.tags = vec!["inline".to_string()];
    execute_gwas_analysis(config.clone()).expect("run succeeds");

    let gwas = read_json(&gwas_sidecar(&config, "gwas-meta"));
    let meta = read_json(&meta_sidecar(&meta_dir, "gwas-meta"));
    assert_eq!(gwas["status"], "ok");
    assert_eq!(meta["status"], "ok");
    assert_eq!(meta["analysis_type"], "meta_ivw_fe");
    assert_eq!(meta["run_id"], "gwas-meta");
    assert_eq!(meta["tags"], serde_json::json!(["inline"]));
    let analysis = &meta["analysis_specific"];
    assert_eq!(analysis["cohorts"], serde_json::json!(["pop1", "pop2"]));
    assert!(analysis["n_meta_records"].as_u64().unwrap() > 0);
    assert!(analysis.get("status").is_none());
    assert!(!parquet_files(&meta_dir).is_empty());
}

#[test]
fn a_gwas_failure_fails_the_inline_meta_sidecar_too() {
    let temp = tempfile::tempdir().unwrap();
    let meta_dir = temp.path().join("meta");
    let mut config = runnable_gwas_config(temp.path());
    config.meta_output_dir = Some(meta_dir.display().to_string());
    config.phenotype_data_path = temp.path().join("missing").display().to_string();
    pin(&mut config, "gwas-meta-failed");

    execute_gwas_analysis(config.clone()).expect_err("a missing phenotype input must fail");

    let gwas = read_json(&gwas_sidecar(&config, "gwas-meta-failed"));
    let meta = read_json(&meta_sidecar(&meta_dir, "gwas-meta-failed"));
    assert_eq!(gwas["status"], "failed");
    assert_eq!(meta["status"], "failed");
    assert_eq!(meta["run_id"], "gwas-meta-failed");
    assert_eq!(meta["analysis_specific"]["min_cohorts"], 2);
}

/// A meta partition that cannot be compacted leaves the meta output
/// incomplete, so the run fails and both sidecars say so.
#[test]
fn a_meta_compaction_failure_fails_the_run() {
    let temp = tempfile::tempdir().unwrap();
    let meta_dir = temp.path().join("meta");
    let mut config = runnable_gwas_config(temp.path());
    config.meta_output_dir = Some(meta_dir.display().to_string());
    pin(&mut config, "meta-compaction-fails");
    // A regular file where the partition's directory goes.
    std::fs::create_dir_all(meta_dir.join("phenotype_id=qt")).unwrap();
    std::fs::write(meta_dir.join("phenotype_id=qt").join("chrom=chr1"), b"").unwrap();

    let error = execute_gwas_analysis(config.clone())
        .expect_err("a meta compaction failure must fail the run")
        .to_string();
    assert!(error.contains("inline meta-analysis failed"), "{error}");
    assert!(error.contains("Compaction failed"), "{error}");
    let gwas = read_json(&gwas_sidecar(&config, "meta-compaction-fails"));
    let meta = read_json(&meta_sidecar(&meta_dir, "meta-compaction-fails"));
    assert_eq!(gwas["status"], "failed");
    assert_eq!(meta["status"], "failed");
}

#[test]
fn an_inline_meta_collision_fails_before_any_gwas_work() {
    let temp = tempfile::tempdir().unwrap();
    let meta_dir = temp.path().join("meta");
    let mut config = runnable_gwas_config(temp.path());
    config.meta_output_dir = Some(meta_dir.display().to_string());
    pin(&mut config, "gwas-meta-collide");
    execute_gwas_analysis(config.clone()).expect("first run succeeds");
    let meta_before = std::fs::read(meta_sidecar(&meta_dir, "gwas-meta-collide")).unwrap();
    let meta_results_before = parquet_files(&meta_dir);

    config.output_path = temp.path().join("out-2").display().to_string();
    let err = execute_gwas_analysis(config.clone())
        .expect_err("the meta sidecar of this run id already exists");
    assert!(err.to_string().contains("already exists"), "{err}");

    assert!(parquet_files(Path::new(&config.output_path)).is_empty());
    assert_eq!(
        read_json(&gwas_sidecar(&config, "gwas-meta-collide"))["status"],
        "failed"
    );
    assert_eq!(
        std::fs::read(meta_sidecar(&meta_dir, "gwas-meta-collide")).unwrap(),
        meta_before
    );
    assert_eq!(parquet_files(&meta_dir), meta_results_before);
}

/// The inline path: a fresh GWAS root into a meta dir that
/// already holds a planned `(phenotype_id, chrom)` partition must refuse
/// under the default `error-if-exists` before any association compute.
/// The GWAS write-mode preflight scans `--output` only, so without a
/// meta-side preflight this run merge-compacted into the populated meta
/// partition.
#[test]
fn inline_meta_error_if_exists_refuses_a_populated_meta_dir_before_compute() {
    let temp = tempfile::tempdir().unwrap();
    let meta_dir = temp.path().join("meta");
    let mut first = runnable_gwas_config(temp.path());
    first.meta_output_dir = Some(meta_dir.display().to_string());
    pin(&mut first, "gwas-meta-x1");
    execute_gwas_analysis(first).expect("first run succeeds");
    let meta_before = parquet_files(&meta_dir);
    assert_eq!(meta_before.len(), 1);

    // A fresh GWAS root keeps the GWAS-side checks clean, isolating the
    // meta-dir refusal to the meta sink builder's own preflight.
    let temp2 = tempfile::tempdir().unwrap();
    let mut second = runnable_gwas_config(temp2.path());
    second.output_path = temp2.path().join("out").display().to_string();
    second.meta_output_dir = Some(meta_dir.display().to_string());
    pin(&mut second, "gwas-meta-x2");
    let err = execute_gwas_analysis(second.clone())
        .expect_err("a populated meta dir must conflict under error-if-exists");
    assert!(err.to_string().contains("error-if-exists"), "{err}");
    assert!(
        err.to_string().contains("phenotype_id=qt/chrom=chr1"),
        "the error must name the conflicting meta partition: {err}"
    );
    assert_eq!(parquet_files(&meta_dir), meta_before);
    assert!(
        parquet_files(Path::new(&second.output_path)).is_empty(),
        "the refusal precedes any GWAS compute"
    );
}

/// The allowed resume: under `append-skip-existing`, an inline run whose
/// GWAS root is fresh (every cohort recomputed) skips the meta partitions
/// that already exist byte-identically and writes only the missing ones.
#[test]
fn inline_meta_append_skip_existing_skips_present_and_writes_missing_partitions() {
    let temp = tempfile::tempdir().unwrap();
    let meta_dir = temp.path().join("meta");
    let mut first = runnable_gwas_config_with_chroms(temp.path(), &[("chr1", 100)]);
    first.meta_output_dir = Some(meta_dir.display().to_string());
    pin(&mut first, "gwas-meta-y1");
    execute_gwas_analysis(first).expect("chr1 run succeeds");
    let meta_before = parquet_files(&meta_dir);
    assert_eq!(meta_before.len(), 1);
    let (chr1_path, chr1_bytes) = meta_before
        .iter()
        .find(|(p, _)| p.ends_with("chrom=chr1/gwas-meta-y1-part-001.parquet"))
        .cloned()
        .expect("chr1 meta partition");

    let temp2 = tempfile::tempdir().unwrap();
    let mut second =
        runnable_gwas_config_with_chroms(temp2.path(), &[("chr1", 100), ("chr2", 200)]);
    second.output_path = temp2.path().join("out").display().to_string();
    second.meta_output_dir = Some(meta_dir.display().to_string());
    second.write_mode = WriteMode::AppendSkipExisting;
    pin(&mut second, "gwas-meta-y2");
    execute_gwas_analysis(second).expect("skip-existing inline meta run succeeds");

    let meta_after = parquet_files(&meta_dir);
    let (chr1_after, chr1_bytes_after) = meta_after
        .iter()
        .find(|(p, _)| p.ends_with("chrom=chr1/gwas-meta-y1-part-001.parquet"))
        .cloned()
        .expect("chr1 meta partition after the resume");
    assert_eq!(chr1_after, chr1_path);
    assert_eq!(
        chr1_bytes_after, chr1_bytes,
        "the skipped meta partition must stay byte-identical"
    );
    assert!(meta_after
        .iter()
        .any(|(p, _)| p.ends_with("chrom=chr2/gwas-meta-y2-part-001.parquet")));
    assert_eq!(meta_after.len(), 2);
}

/// The inline resume that must be refused: under
/// `--meta-require-all-cohorts`, when the GWAS skip manifest leaves some
/// cohorts of a missing meta partition to compute and others not, a replay
/// could not require a cohort that may never write. The run refuses up front
/// and points at standalone `empiroar meta` over the full GWAS root.
#[test]
fn inline_meta_append_skip_existing_refuses_partial_cohort_meta_partitions() {
    let temp = tempfile::tempdir().unwrap();
    let gwas_root = temp.path().join("out");
    let mut first = runnable_gwas_config(temp.path());
    first.meta_require_all_cohorts = true;
    first.meta_output_dir = Some(temp.path().join("meta-1").display().to_string());
    pin(&mut first, "gwas-meta-z1");
    execute_gwas_analysis(first).expect("first run succeeds");
    let gwas_before = parquet_files(&gwas_root);
    assert_eq!(gwas_before.len(), 2);

    // Leave the resume exactly one GWAS work unit (pop1's (qt, chr1)) by
    // removing pop1's partition: the runner recomputes pop1 only, so a
    // fresh meta partition (qt, chr1) would pool pop1 alone.
    let pop1_root = gwas_root.join("sample_set_id=pop1");
    std::fs::remove_dir_all(&pop1_root).unwrap();

    let mut second = runnable_gwas_config(temp.path());
    second.meta_require_all_cohorts = true;
    second.output_path = gwas_root.display().to_string();
    second.meta_output_dir = Some(temp.path().join("meta-2").display().to_string());
    second.write_mode = WriteMode::AppendSkipExisting;
    pin(&mut second, "gwas-meta-z2");
    let err = execute_gwas_analysis(second)
        .expect_err("an inline meta partition built from a cohort subset must be refused");
    assert!(err.to_string().contains("append-skip-existing"), "{err}");
    assert!(
        err.to_string().contains("empiroar meta"),
        "the refusal must point at standalone replay: {err}"
    );

    // Refused up front: the fresh meta dir stays empty and the GWAS root
    // did not advance (pop2's missing partition was not recomputed).
    assert!(parquet_files(&temp.path().join("meta-2")).is_empty());
    assert_eq!(
        parquet_files(&gwas_root).len(),
        gwas_before.len() - 1,
        "only the manually removed pop1 partition may be absent"
    );
    assert!(!pop1_root.exists());
}

/// When every sample set's GWAS partition of a (phenotype, chromosome)
/// exists and only its meta partition is missing, a resume replays that
/// meta partition from the GWAS output, into a fresh meta root or
/// beside the meta partitions that exist, plain, under
/// `--meta-require-all-cohorts` and one phenotype per slice. It equals a
/// clean run's, the GWAS output is not rewritten, and the sidecar names the
/// replay's cohorts and Firth SE sources.
#[test]
fn inline_meta_append_skip_existing_replays_missing_meta_when_gwas_is_complete() {
    let cases: [(&str, fn(&mut GwasConfig)); 3] = [
        ("plain", |_| {}),
        ("require-all", |config| {
            config.meta_require_all_cohorts = true
        }),
        ("batched", |config| {
            let qt = |scale: f64| -> Vec<f64> {
                (0..60u32)
                    .map(|i| f64::from(i % 3) * scale + f64::from((i * 7) % 11) * 0.1)
                    .collect()
            };
            write_phenotype_columns(config, &[("qt", qt(0.7)), ("qt_b", qt(0.4))]);
            config.phenotype_slicing =
                crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(1));
        }),
    ];
    for (case, configure) in cases {
        let temp = tempfile::tempdir().unwrap();
        let meta_dir = temp.path().join("meta");
        let fresh_meta_dir = temp.path().join("meta-fresh");
        let mut config =
            runnable_gwas_config_with_chroms(temp.path(), &[("chr1", 100), ("chr2", 200)]);
        configure(&mut config);
        config.meta_output_dir = Some(meta_dir.display().to_string());
        pin(&mut config, "complete-gwas-first");
        execute_gwas_analysis(config.clone()).expect("first run completes GWAS and meta");
        let gwas_before = parquet_files(Path::new(&config.output_path));
        let clean_meta = sorted_rows(&meta_dir);
        assert!(clean_meta.len() >= 2, "{case}");
        std::fs::remove_dir_all(meta_dir.join("phenotype_id=qt/chrom=chr2")).unwrap();
        let kept_meta = parquet_files(&meta_dir);

        config.write_mode = WriteMode::AppendSkipExisting;
        for (run_id, output) in [
            ("complete-gwas-fresh-meta", &fresh_meta_dir),
            ("complete-gwas-partial-meta", &meta_dir),
        ] {
            config.meta_output_dir = Some(output.display().to_string());
            pin(&mut config, run_id);
            execute_gwas_analysis(config.clone())
                .unwrap_or_else(|err| panic!("{case} {run_id}: the resume replays: {err}"));
            assert_eq!(
                parquet_files(Path::new(&config.output_path)),
                gwas_before,
                "{case} {run_id}"
            );
            assert_eq!(sorted_rows(output), clean_meta, "{case} {run_id}");
            let meta = read_json(&meta_sidecar(output, run_id));
            assert_eq!(meta["status"], "ok", "{case} {run_id}");
            let analysis = &meta["analysis_specific"];
            assert!(
                analysis["n_meta_records"].as_u64().unwrap() > 0,
                "{case} {run_id}: the replayed rows are counted"
            );
            assert_eq!(
                analysis["cohorts"],
                serde_json::json!(["pop1", "pop2"]),
                "{case} {run_id}"
            );
            assert_eq!(
                analysis["firth_se_sources"],
                serde_json::json!([
                    {"cohort": "pop1", "source": "chi_square"},
                    {"cohort": "pop2", "source": "chi_square"},
                ]),
                "{case} {run_id}"
            );
        }
        let kept_after: Vec<_> = parquet_files(&meta_dir)
            .into_iter()
            .filter(|(path, _)| !path.to_string_lossy().contains("qt/chrom=chr2"))
            .collect();
        assert_eq!(
            kept_after, kept_meta,
            "{case}: the existing meta partitions are kept"
        );
    }
}

/// A binary phenotype forced through Firth: a resume that replays its meta
/// partitions from the GWAS output writes the meta rows a clean inline run
/// writes, bit for bit.
#[test]
fn a_binary_firth_meta_replay_equals_the_inline_rows() {
    let temp = tempfile::tempdir().unwrap();
    let meta_dir = temp.path().join("meta");
    let mut config = runnable_gwas_config_with_chroms(temp.path(), &[("chr1", 100), ("chr2", 200)]);
    write_binary_phenotype(&config, |i| (i * 7 + i / 5) % 3 == 0);
    config.firth_threshold = 1.0;
    config.fet_max_mac = 0;
    config.fet_max_emcc = 0.0;
    config.min_cell_count_threshold = 0;
    config.meta_min_cohort_mcc = 0;
    config.meta_output_dir = Some(meta_dir.display().to_string());
    pin(&mut config, "firth-inline");
    execute_gwas_analysis(config.clone()).expect("inline run");
    let types = regression_type_counts(&result_leaf_batches(Path::new(&config.output_path)));
    assert!(
        types.get("FirthRegression").copied().unwrap_or(0) > 0,
        "the fixture must reach Firth: {types:?}"
    );
    let inline = sorted_rows(&meta_dir);
    let firth_pooled = inline
        .values()
        .flatten()
        .filter(|row| row.contains("FirthRegression"))
        .count();
    assert!(firth_pooled > 0, "meta must pool Firth rows: {inline:?}");

    std::fs::remove_dir_all(meta_dir.join("phenotype_id=bt")).unwrap();
    config.write_mode = WriteMode::AppendSkipExisting;
    pin(&mut config, "firth-replay");
    execute_gwas_analysis(config.clone()).expect("the resume replays every meta partition");
    let replayed = sorted_rows(&meta_dir);
    assert_eq!(
        replayed.keys().collect::<Vec<_>>(),
        inline.keys().collect::<Vec<_>>()
    );
    for (partition, rows) in &inline {
        assert_eq!(&replayed[partition], rows, "{}", partition.display());
    }
}

/// Three 20-sample sets; `pop3` (samples 40..60) has no controls, so its
/// binary pairs are declined and it never writes a GWAS partition. Score
/// and Firth rows reach meta instead of Fisher's exact.
fn three_sets_one_without_controls(dir: &Path) -> GwasConfig {
    let mut config = runnable_gwas_config(dir);
    write_binary_phenotype(&config, |i| i >= 40 || i % 3 == 0);
    config.cli_sample_sets = ["pop1", "pop2", "pop3"]
        .into_iter()
        .enumerate()
        .map(|(set, name)| {
            let ids: Vec<String> = (set * 20..(set + 1) * 20)
                .map(|i| format!("S{i}"))
                .collect();
            let path = dir.join(format!("{name}.txt"));
            std::fs::write(&path, ids.join("\n")).unwrap();
            format!("{name}={}", path.display())
        })
        .collect();
    config.fet_max_mac = 0;
    config.fet_max_emcc = 0.0;
    config.min_cell_count_threshold = 0;
    config.meta_min_cohort_mcc = 0;
    config.meta_output_dir = Some(dir.join("meta").display().to_string());
    config
}

/// A sample set without controls never writes its GWAS partition, so a
/// resume always computes it while the other sets' partitions exist
/// With the meta partition gone, the resume replays it with every
/// set, the declined one taking its `?` slot, and its rows equal the clean
/// run's.
#[test]
fn a_resume_replays_a_meta_partition_a_declined_sample_set_never_writes() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = three_sets_one_without_controls(temp.path());
    let meta_dir = PathBuf::from(config.meta_output_dir.clone().unwrap());
    pin(&mut config, "declined-first");
    execute_gwas_analysis(config.clone()).expect("clean run succeeds");
    assert_eq!(
        written_sample_sets(&config),
        ["sample_set_id=pop1", "sample_set_id=pop2"]
    );
    let clean_meta = sorted_rows(&meta_dir);
    let rows: Vec<&String> = clean_meta.values().flatten().collect();
    assert!(!rows.is_empty(), "the two writing sets pool");
    assert!(
        rows.iter().all(|row| row.contains("|++?|")
            || row.contains("|+-?|")
            || row.contains("|-+?|")
            || row.contains("|--?|")),
        "pop3 takes the empty direction slot: {rows:?}"
    );

    std::fs::remove_dir_all(meta_dir.join("phenotype_id=bt")).unwrap();
    config.write_mode = WriteMode::AppendSkipExisting;
    pin(&mut config, "declined-resume");
    execute_gwas_analysis(config.clone())
        .unwrap_or_else(|err| panic!("the resume must not refuse a declined set: {err}"));
    assert_eq!(sorted_rows(&meta_dir), clean_meta);
    let meta = read_json(&meta_sidecar(&meta_dir, "declined-resume"));
    assert_eq!(meta["status"], "ok");
    assert!(
        meta["analysis_specific"].get("warnings").is_none(),
        "an absent run cohort is an empty slot, not a warning: {meta}"
    );
}

/// Under `--meta-require-all-cohorts` a resume cannot tell a set that will
/// write from one that never will, so a declined set makes it refuse, and
/// the refusal says why and points to standalone `meta`.
#[test]
fn a_require_all_resume_refuses_a_pair_a_declined_set_never_writes() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = three_sets_one_without_controls(temp.path());
    config.meta_require_all_cohorts = true;
    pin(&mut config, "require-all-first");
    execute_gwas_analysis(config.clone()).expect("clean run succeeds");

    config.write_mode = WriteMode::AppendSkipExisting;
    pin(&mut config, "require-all-resume");
    let error = execute_gwas_analysis(config)
        .expect_err("a declined set makes a require-all resume refuse")
        .to_string();
    assert!(error.contains("case-gated or degenerate"), "{error}");
    assert!(error.contains("empiroar meta"), "{error}");
}

/// A resume that streams chr2 and then fails replaying chr1 (a regular
/// file holds chr1's meta partition directory) records a failed meta
/// sidecar that still counts the rows the scan streamed.
#[test]
fn a_failed_resume_replay_counts_the_streamed_meta_rows() {
    let temp = tempfile::tempdir().unwrap();
    let meta_dir = temp.path().join("meta");
    let mut config = runnable_gwas_config_with_chroms(temp.path(), &[("chr1", 100), ("chr2", 200)]);
    config.meta_output_dir = Some(meta_dir.display().to_string());
    pin(&mut config, "streamed-first");
    execute_gwas_analysis(config.clone()).expect("clean run");
    let first = read_json(&meta_sidecar(&meta_dir, "streamed-first"));
    let per_chromosome = first["analysis_specific"]["n_meta_records"]
        .as_u64()
        .unwrap()
        / 2;
    assert!(per_chromosome > 0);

    let gwas_root = PathBuf::from(&config.output_path);
    // chr2: no GWAS and no meta partition, so the scan streams both.
    for set in ["pop1", "pop2"] {
        std::fs::remove_dir_all(
            gwas_root.join(format!("sample_set_id={set}/phenotype_id=qt/chrom=chr2")),
        )
        .unwrap();
    }
    // chr1: pop1's GWAS partition only, so the pair is replayed.
    std::fs::remove_dir_all(gwas_root.join("sample_set_id=pop1/phenotype_id=qt/chrom=chr1"))
        .unwrap();
    std::fs::remove_dir_all(meta_dir.join("phenotype_id=qt")).unwrap();
    let blocker = meta_dir.join("phenotype_id=qt").join("chrom=chr1");
    std::fs::create_dir_all(blocker.parent().unwrap()).unwrap();
    std::fs::write(&blocker, b"").unwrap();

    config.write_mode = WriteMode::AppendSkipExisting;
    pin(&mut config, "streamed-resume");
    let error = execute_gwas_analysis(config)
        .expect_err("the chr1 replay cannot write")
        .to_string();
    assert!(
        error.starts_with("inline meta-analysis failed: replaying"),
        "{error}"
    );
    assert!(error.ends_with("to finish meta"), "{error}");
    let meta = read_json(&meta_sidecar(&meta_dir, "streamed-resume"));
    assert_eq!(meta["status"], "failed");
    assert_eq!(
        meta["analysis_specific"]["n_meta_records"].as_u64(),
        Some(per_chromosome),
        "{meta}"
    );
}

/// A resume that must replay meta refuses an `--output-schema` without a
/// column replay reads, naming it.
#[test]
fn a_resume_refuses_a_meta_replay_its_output_schema_cannot_serve() {
    let temp = tempfile::tempdir().unwrap();
    let meta_dir = temp.path().join("meta");
    let mut config = runnable_gwas_config(temp.path());
    let names: Vec<String> = crate::results_repo::gwas_results_schema()
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .filter(|name| name != "chi_square")
        .collect();
    config.output_schema = crate::results_repo::GwasOutputSchema::try_from_names(&names).unwrap();
    config.meta_output_dir = Some(meta_dir.display().to_string());
    pin(&mut config, "reduced-first");
    execute_gwas_analysis(config.clone()).expect("first run");
    std::fs::remove_dir_all(meta_dir.join("phenotype_id=qt")).unwrap();

    config.write_mode = WriteMode::AppendSkipExisting;
    pin(&mut config, "reduced-resume");
    let error = execute_gwas_analysis(config)
        .expect_err("replay cannot read the omitted column")
        .to_string();
    assert!(
        error.contains("--output-schema omits chi_square"),
        "{error}"
    );
    assert!(parquet_files(&meta_dir).is_empty());
}
