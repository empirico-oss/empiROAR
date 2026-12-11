#[test]
fn a_missing_input_after_id_assignment_writes_status_failed() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = minimal_gwas_config(temp.path().to_str().unwrap());
    config.genetic_data_path = temp.path().join("missing.roar").display().to_string();
    pin(&mut config, "failed-run-1");
    config.annotations.description = Some("failed gwas".to_string());
    config.annotations.tags = vec!["failed".to_string()];

    execute_gwas_analysis(config.clone()).expect_err("a missing genotype dataset must fail");

    let json = read_json(&gwas_sidecar(&config, "failed-run-1"));
    assert_eq!(json["status"], "failed");
    assert_eq!(json["run_id"], "failed-run-1");
    assert_eq!(json["description"], "failed gwas");
    assert_eq!(json["tags"], serde_json::json!(["failed"]));
    let analysis = &json["analysis_specific"];
    assert_eq!(
        analysis["inputs"]["genetic_data_path"],
        config.genetic_data_path
    );
    assert_eq!(analysis["parameters"]["write_mode"], "error-if-exists");
    assert_eq!(analysis["parameters"]["block_size"], config.block_size);
}

#[test]
fn a_rerun_under_error_if_exists_fails_before_results_change() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    pin(&mut config, "gwas-rerun");
    execute_gwas_analysis(config.clone()).expect("first run succeeds");

    let path = gwas_sidecar(&config, "gwas-rerun");
    let sidecar_before = std::fs::read(&path).unwrap();
    let results_before = parquet_files(Path::new(&config.output_path));
    assert!(!results_before.is_empty(), "the first run writes results");
    let mtimes_before = mtimes(&results_before);

    let err = execute_gwas_analysis(config.clone()).expect_err("a repeated run id must fail");
    assert!(err.to_string().contains("already exists"), "{err}");
    assert_eq!(std::fs::read(&path).unwrap(), sidecar_before);
    let results_after = parquet_files(Path::new(&config.output_path));
    assert_eq!(results_after, results_before);
    assert_eq!(mtimes(&results_after), mtimes_before);
}

/// A persisted run publishes each non-empty partition as one leaf named
/// after the run's session id — the id in the sidecar file name — and
/// the Hive directories keep their `sample_set_id=` / `phenotype_id=` /
/// `chrom=` order.
#[test]
fn a_persisted_run_names_each_leaf_after_its_run_id() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    pin(&mut config, "gwas-named");
    execute_gwas_analysis(config.clone()).expect("run succeeds");

    let leaves = partition_leaf_names(Path::new(&config.output_path));
    assert!(
        !leaves.is_empty(),
        "the fixture writes partitions: {leaves:?}"
    );
    for (partition, names) in &leaves {
        assert_eq!(
            names,
            &["gwas-named-part-001.parquet".to_string()],
            "exactly one leaf per partition, named after the run id: {partition:?}"
        );
        let components: Vec<String> = partition
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect();
        assert!(
            components.len() == 3
                && components[0].starts_with("sample_set_id=")
                && components[1].starts_with("phenotype_id=")
                && components[2].starts_with("chrom="),
            "the Hive directories keep their order: {components:?}"
        );
    }
    assert!(
        !parquet_files(Path::new(&config.output_path))
            .iter()
            .any(|(path, _)| path.file_name().is_some_and(|n| n == "data.parquet")),
        "a named run writes no legacy data.parquet"
    );
}

/// The session run id — the one `metadata/gwas_run__<id>.jsonl` carries,
/// not the fresh staging UUID — names the leaves. An unpinned run
/// generates its id, and the leaves follow it.
#[test]
fn an_unpinned_run_names_leaves_after_its_sidecar_run_id() {
    let temp = tempfile::tempdir().unwrap();
    let config = runnable_gwas_config(temp.path());
    execute_gwas_analysis(config.clone()).expect("unpinned run succeeds");

    let metadata = Path::new(&config.output_path).join("metadata");
    let sidecars: Vec<PathBuf> = std::fs::read_dir(&metadata)
        .unwrap()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("gwas_run__"))
        })
        .collect();
    assert_eq!(sidecars.len(), 1, "one GWAS sidecar: {sidecars:?}");
    let run_id = sidecars[0]
        .file_name()
        .unwrap()
        .to_str()
        .unwrap()
        .strip_prefix("gwas_run__")
        .unwrap()
        .strip_suffix(".jsonl")
        .unwrap()
        .to_string();
    let json = read_json(&sidecars[0]);
    assert_eq!(json["run_id"], run_id, "the sidecar carries the same id");
    let expected_leaf = format!("{run_id}-part-001.parquet");

    let leaves = partition_leaf_names(Path::new(&config.output_path));
    assert!(!leaves.is_empty(), "the fixture writes partitions");
    for (partition, names) in &leaves {
        assert_eq!(
            names,
            std::slice::from_ref(&expected_leaf),
            "partition {partition:?} names its leaf after the session run id"
        );
    }
}

#[test]
fn an_overwrite_rerun_replaces_results_and_sidecar() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    pin(&mut config, "gwas-overwrite");
    execute_gwas_analysis(config.clone()).expect("first run succeeds");
    let first = read_json(&gwas_sidecar(&config, "gwas-overwrite"));
    // A second copy of every row group. A merge-compaction keeps those
    // rows; an overwrite that replaces the partition does not. The sidecar
    // count cannot tell the two apart. A fresh run id is what lets the
    // seeded file through the session's same-id collision check.
    for (path, _) in parquet_files(Path::new(&config.output_path)) {
        if is_result_leaf(Path::new(&config.output_path), &path) {
            double_parquet_rows(&path);
        }
    }
    let seeded_rows = partition_row_counts(Path::new(&config.output_path));
    let expected_rows: std::collections::BTreeMap<_, _> = seeded_rows
        .iter()
        .map(|(partition, count)| (partition.clone(), count / 2))
        .collect();
    assert!(
        !expected_rows.is_empty() && expected_rows.values().all(|count| *count > 0),
        "the seeded file must hold a whole second copy: {seeded_rows:?}"
    );
    // Legacy output in one partition: a version that wrote `data.parquet`
    // leaves that name behind, and overwrite must remove it with the rest
    // of the partition directory, not only this run's own leaf name.
    let legacy_partition = {
        let leaves = partition_leaf_names(Path::new(&config.output_path));
        let partition = leaves.keys().next().unwrap().clone();
        let names = leaves.get(&partition).unwrap();
        assert_eq!(
            names.len(),
            1,
            "the first run leaves one leaf per partition: {names:?}"
        );
        let leaf = Path::new(&config.output_path)
            .join(&partition)
            .join(&names[0]);
        std::fs::rename(&leaf, leaf.with_file_name("data.parquet"))
            .expect("rename the partition's first-run leaf to the legacy name");
        partition
    };
    let mtimes_before = mtimes(&parquet_files(Path::new(&config.output_path)));

    config.write_mode = WriteMode::Overwrite;
    config.annotations.run_id = Some(RunId::parse("gwas-overwrite-2").unwrap());
    config.annotations.description = Some("second".to_string());
    execute_gwas_analysis(config.clone()).expect("an overwrite rerun succeeds");

    let second = read_json(&gwas_sidecar(&config, "gwas-overwrite-2"));
    assert_eq!(second["status"], "ok");
    assert_eq!(second["description"], "second");
    assert_ne!(second["created_at"], first["created_at"]);
    assert_eq!(
        second["analysis_specific"]["total_results_count"],
        first["analysis_specific"]["total_results_count"]
    );
    let mtimes_after = mtimes(&parquet_files(Path::new(&config.output_path)));
    assert_eq!(mtimes_after.len(), mtimes_before.len());
    assert!(mtimes_after
        .iter()
        .zip(&mtimes_before)
        .all(|(after, before)| after > before));
    let rows_after = partition_row_counts(Path::new(&config.output_path));
    assert_eq!(
        rows_after, expected_rows,
        "overwrite replaces each rewritten partition; a merge would keep the seeded rows"
    );
    // Every rewritten partition holds exactly the new run's leaf: the
    // seeded first-run leaf and the renamed legacy `data.parquet` are
    // both removed with the partition directory.
    for (partition, names) in partition_leaf_names(Path::new(&config.output_path)) {
        let expected = ["gwas-overwrite-2-part-001.parquet".to_string()];
        assert_eq!(
            names, expected,
            "each rewritten partition holds only the new run's leaf: {partition:?}"
        );
    }
    assert!(
        !parquet_files(Path::new(&config.output_path))
            .iter()
            .any(|(path, _)| path.file_name().is_some_and(|n| n == "data.parquet")),
        "the legacy leaf in {legacy_partition:?} is removed with its partition"
    );
}

/// A chromosome this rerun does not recompute keeps the seeded row count.
/// The rewritten chromosome's row count is the first run, not the seed.
///
/// Both files are doubled first. A replace and a merge of an undoubled
/// file write the same count, so that seed is what makes either bug fail.
#[test]
fn an_overwrite_chromosome_subset_replaces_only_the_rewritten_chrom() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = crate::test_support::runnable_gwas_config_with_chroms(
        temp.path(),
        &[("chr1", 100), ("chr2", 100)],
    );
    pin(&mut config, "gwas-overwrite-subset");
    execute_gwas_analysis(config.clone()).expect("two-chrom run succeeds");
    let first_run_rows = partition_row_counts(Path::new(&config.output_path));
    assert!(
        first_run_rows
            .keys()
            .any(|path| path.components().any(|c| c.as_os_str() == "chrom=chr1")),
        "chr1 was written: {first_run_rows:?}"
    );
    assert!(
        first_run_rows
            .keys()
            .any(|path| path.components().any(|c| c.as_os_str() == "chrom=chr2")),
        "chr2 was written: {first_run_rows:?}"
    );
    for (path, _) in parquet_files(Path::new(&config.output_path)) {
        if is_result_leaf(Path::new(&config.output_path), &path) {
            double_parquet_rows(&path);
        }
    }
    let seeded_rows = partition_row_counts(Path::new(&config.output_path));
    for (path, first) in &first_run_rows {
        assert_eq!(
            seeded_rows.get(path),
            Some(&(*first * 2)),
            "{path:?} must hold a second copy before the rerun"
        );
    }

    config.chromosomes = vec!["chr1".to_string()];
    config.write_mode = WriteMode::Overwrite;
    config.annotations.run_id = Some(RunId::parse("gwas-overwrite-chr1").unwrap());
    execute_gwas_analysis(config.clone()).expect("chr1 overwrite succeeds");

    let rows_after = partition_row_counts(Path::new(&config.output_path));
    for (path, seeded) in &seeded_rows {
        let after = rows_after.get(path).unwrap_or_else(|| {
            panic!("{path:?} was deleted; overwrite must leave unrecomputed partitions")
        });
        if path.components().any(|c| c.as_os_str() == "chrom=chr2") {
            assert_eq!(
                after, seeded,
                "{path:?} was not recomputed, so the seeded rows stay"
            );
        } else {
            let first = first_run_rows.get(path).expect("rewritten path existed");
            assert_eq!(
                after, first,
                "{path:?} equals the first run ({first}), not the seeded {seeded}"
            );
        }
    }
    // Leaf names: the rewritten chromosome holds only the new run's
    // leaf, while the untouched chromosome keeps the first run's seeded
    // leaf (byte for byte, per the row counts above).
    for (partition, names) in partition_leaf_names(Path::new(&config.output_path)) {
        let expected = if partition
            .components()
            .any(|c| c.as_os_str() == "chrom=chr2")
        {
            "gwas-overwrite-subset-part-001.parquet"
        } else {
            "gwas-overwrite-chr1-part-001.parquet"
        };
        assert_eq!(
            names,
            [expected.to_string()],
            "each partition holds exactly its run's leaf: {partition:?}"
        );
    }
}
