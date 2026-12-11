#[test]
fn an_in_memory_run_writes_no_sidecar() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    config.return_results_in_memory = true;
    pin(&mut config, "gwas-in-memory");
    let rows = execute_gwas_analysis(config.clone())
        .expect("run succeeds")
        .expect("in-memory runs return their rows");
    assert!(!rows.is_empty());
    assert!(!Path::new(&config.output_path).join("metadata").exists());
    assert!(
        parquet_files(Path::new(&config.output_path)).is_empty(),
        "an in-memory run writes no result leaves"
    );
}

/// Column names of every result leaf under `root`, one list per leaf.
fn result_leaf_columns(root: &Path) -> Vec<Vec<String>> {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    parquet_files(root)
        .into_iter()
        .filter(|(path, _)| is_result_leaf(root, path))
        .map(|(path, bytes)| {
            let reader = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes))
                .unwrap_or_else(|e| panic!("footer {}: {e}", path.display()));
            reader
                .schema()
                .fields()
                .iter()
                .map(|field| field.name().to_string())
                .collect()
        })
        .collect()
}

#[test]
fn a_subset_output_schema_writes_only_those_columns() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    config.output_schema =
        crate::results_repo::GwasOutputSchema::try_from_names_allowing_partial(&[
            "p_value".to_string(),
            "position".to_string(),
            "genetic_entity_id".to_string(),
            "beta".to_string(),
        ])
        .expect("subset");
    pin(&mut config, "gwas-subset");
    execute_gwas_analysis(config.clone()).expect("subset run succeeds");

    let columns = result_leaf_columns(Path::new(&config.output_path));
    assert!(!columns.is_empty(), "the subset run writes result leaves");
    for file_columns in &columns {
        assert_eq!(
            file_columns,
            &[
                "genetic_entity_id".to_string(),
                "position".to_string(),
                "p_value".to_string(),
                "beta".to_string()
            ],
            "physical columns stay in catalog order"
        );
    }
    let json = read_json(&gwas_sidecar(&config, "gwas-subset"));
    assert_eq!(
        json["analysis_specific"]["parameters"]["output_columns"],
        serde_json::json!([
            "genetic_entity_id",
            "phenotype_id",
            "sample_set_id",
            "chrom",
            "position",
            "p_value",
            "beta"
        ])
    );
}

fn subset_schema() -> crate::results_repo::GwasOutputSchema {
    crate::results_repo::GwasOutputSchema::try_from_names_allowing_partial(&[
        "genetic_entity_id".to_string(),
        "position".to_string(),
        "p_value".to_string(),
        "beta".to_string(),
    ])
    .expect("subset")
}

/// Overwrite replaces the planned partitions, so a different column set is
/// not a merge and is not refused. The rewritten file is the subset.
#[test]
fn overwrite_subset_over_full_replaces_the_planned_partitions() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    pin(&mut config, "gwas-overwrite-schema-base");
    execute_gwas_analysis(config.clone()).expect("full run succeeds");
    let before = partition_row_counts(Path::new(&config.output_path));
    assert!(!before.is_empty());

    config.write_mode = WriteMode::Overwrite;
    config.output_schema = subset_schema();
    config.annotations.run_id = Some(RunId::parse("gwas-overwrite-schema").unwrap());
    execute_gwas_analysis(config.clone()).expect("overwrite replaces rather than merges");

    let columns = result_leaf_columns(Path::new(&config.output_path));
    assert!(!columns.is_empty());
    for file_columns in &columns {
        assert_eq!(
            file_columns,
            &[
                "genetic_entity_id".to_string(),
                "position".to_string(),
                "p_value".to_string(),
                "beta".to_string()
            ]
        );
    }
    let rows = partition_row_counts(Path::new(&config.output_path));
    assert_eq!(
        rows, before,
        "the replacement is this run's rows, not a merge"
    );
    assert_eq!(
        read_json(&gwas_sidecar(&config, "gwas-overwrite-schema"))["status"],
        "ok"
    );
}

#[test]
fn append_skip_existing_subset_is_allowed() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    pin(&mut config, "gwas-skip-base");
    execute_gwas_analysis(config.clone()).expect("full run succeeds");
    let before = parquet_files(Path::new(&config.output_path));

    config.write_mode = WriteMode::AppendSkipExisting;
    config.output_schema = subset_schema();
    config.annotations.run_id = Some(RunId::parse("gwas-skip-subset").unwrap());
    execute_gwas_analysis(config.clone())
        .expect("append-skip-existing does not merge, so a different schema is not a conflict");
    assert_eq!(parquet_files(Path::new(&config.output_path)), before);
    assert_eq!(
        read_json(&gwas_sidecar(&config, "gwas-skip-subset"))["status"],
        "ok"
    );
}

#[test]
fn error_if_exists_is_unchanged_by_the_schema_preflight() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    pin(&mut config, "gwas-exists-base");
    execute_gwas_analysis(config.clone()).expect("full run succeeds");

    config.output_schema = subset_schema();
    config.annotations.run_id = Some(RunId::parse("gwas-exists-subset").unwrap());
    let err = execute_gwas_analysis(config).expect_err("error-if-exists still refuses");
    let rendered = err.to_string();
    assert!(
        rendered.contains("already exist"),
        "error-if-exists keeps its own message, got: {rendered}"
    );
    assert!(
        !rendered.contains("cannot merge into existing GWAS output"),
        "{rendered}"
    );
}

/// Under `append-skip-existing` a resume scores and plans only the
/// partitions that do not exist, along each axis a run can add to: a
/// phenotype, a sample set, a chromosome. A pair the manifest omits, or a
/// whole sample set it omits, is complete. The existing leaves keep their
/// bytes, the missing ones are written, and nothing skipped drains as
/// `no_results_emitted`. At width 1 on the phenotype axis the first slice
/// (`qt`) is complete and only the second has work. `bt` goes through the
/// binary selector and `qt` through the quantitative one.
#[test]
fn a_resume_scores_and_plans_only_the_partitions_that_do_not_exist() {
    let temp = tempfile::tempdir().unwrap();
    let axes: [(&str, fn(&mut GwasConfig), &str, &str); 3] = [
        (
            "phenotype",
            |config| {
                config.phenotype_plan = PhenotypePlan::from_requested(Some(vec!["qt".to_string()]));
            },
            "phenotype_id=qt",
            "phenotype_id=bt",
        ),
        (
            "sample-set",
            |config| config.cli_sample_sets.truncate(1),
            "sample_set_id=pop1",
            "sample_set_id=pop2",
        ),
        (
            "chromosome",
            |config| config.chromosomes = vec!["chr1".to_string()],
            "chrom=chr1",
            "chrom=chr2",
        ),
    ];
    for (axis, narrow_first_run, kept, added) in axes {
        for (width, batch_size) in [
            ("unbatched", None),
            ("width-1", std::num::NonZeroUsize::new(1)),
        ] {
            let name = format!("{axis}-{width}");
            let dir = temp.path().join(&name);
            std::fs::create_dir_all(&dir).unwrap();
            let mut config =
                runnable_gwas_config_with_chroms(&dir, &[("chr1", 100), ("chr2", 100)]);
            write_phenotype_columns(
                &config,
                &[
                    ("qt", quantitative_values(3, 7)),
                    ("bt", alternating_cases()),
                ],
            );
            config.phenotype_plan =
                PhenotypePlan::from_requested(Some(vec!["qt".to_string(), "bt".to_string()]));
            config.chromosomes = vec!["chr1".to_string(), "chr2".to_string()];

            let mut first = config.clone();
            narrow_first_run(&mut first);
            let first_id = format!("{name}-first");
            pin(&mut first, &first_id);
            execute_gwas_analysis(first.clone()).expect("the first run succeeds");
            assert_eq!(
                planned_work_units(&first, &first_id),
                4,
                "{name}: a fresh run plans each of its sets x phenotypes x chromosomes"
            );
            let root = PathBuf::from(&config.output_path);
            let kept_before = partition_leaves(&root, kept);
            assert_eq!(kept_before.len(), 4, "{name}: the first run writes {kept}");
            assert!(partition_leaves(&root, added).is_empty(), "{name}");

            config.write_mode = WriteMode::AppendSkipExisting;
            config.phenotype_slicing = crate::run::PhenotypeSlicing::width(batch_size);
            let resume_id = format!("{name}-resume");
            pin(&mut config, &resume_id);
            execute_gwas_analysis(config.clone()).expect("the resume succeeds");

            assert_eq!(
                partition_leaves(&root, kept),
                kept_before,
                "{name}: {kept} keeps its leaf set and bytes"
            );
            let written = partition_leaves(&root, added);
            assert_eq!(written.len(), 4, "{name}: the resume writes {added}");
            assert!(written
                .iter()
                .all(|(_, bytes)| parquet_row_count(bytes) > 0));
            let json = read_json(&gwas_sidecar(&config, &resume_id));
            assert_eq!(
                json["status"], "ok",
                "{name}: a skipped triplet is not no_results_emitted: {}",
                json["analysis_specific"]["error_summary"]
            );
            assert_eq!(
                planned_work_units(&config, &resume_id),
                4,
                "{name}: only the {added} triplets are planned"
            );
        }
    }
}

/// A phenotype slice rescans every block, but a block's variant-QC counts
/// belong to its sample set once. The resume makes the first slice skip the
/// chr1 block (its `qt` partitions exist), so only a later slice evaluates
/// it: counting the first pass only, once per set, or on every pass all
/// give a different total.
#[test]
fn phenotype_batches_count_variant_qc_once_per_block() {
    use empiroar_genotype_io::genetic_entity_repo::{
        BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
    };

    let temp = tempfile::tempdir().unwrap();
    let qc_after_resume = |name: &str, batch_size: Option<std::num::NonZeroUsize>| {
        let dir = temp.path().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let mut config = runnable_gwas_config_with_chroms(&dir, &[("chr1", 100), ("chr2", 100)]);
        let blocks = ParquetGenotypeRepository::new(&config.genetic_data_path)
            .and_then(|repo| repo.plan_blocks(&BlockPlanRequest::new(config.block_size)))
            .expect("plan blocks");
        assert!(blocks.len() >= 2, "one block per chromosome at least");
        write_phenotype_columns(
            &config,
            &[
                ("qt", quantitative_values(3, 7)),
                ("qt2", quantitative_values(5, 3)),
                ("qt3", quantitative_values(7, 5)),
            ],
        );
        config.variant_qc_cli_policy.global_defaults.min_mac = Some(20);
        config.chromosomes = vec!["chr1".to_string()];
        config.phenotype_plan = PhenotypePlan::from_requested(Some(vec!["qt".to_string()]));
        pin(&mut config, &format!("{name}-chr1"));
        execute_gwas_analysis(config.clone()).expect("chr1 qt run");

        config.chromosomes = vec!["chr1".to_string(), "chr2".to_string()];
        config.phenotype_plan =
            PhenotypePlan::from_requested(Some(["qt", "qt2", "qt3"].map(str::to_string).to_vec()));
        config.write_mode = WriteMode::AppendSkipExisting;
        config.phenotype_slicing = crate::run::PhenotypeSlicing::width(batch_size);
        let run_id = format!("{name}-resume");
        pin(&mut config, &run_id);
        execute_gwas_analysis(config.clone()).expect("resume run");
        read_json(&gwas_sidecar(&config, &run_id))["analysis_specific"]["variant_filtering"]
            ["sample_set_qc"]
            .clone()
    };

    let expected = qc_after_resume("unbatched", None);
    assert!(
        expected
            .as_array()
            .is_some_and(|sets| sets.len() == 2
                && sets.iter().all(|set| set["stats"]["total_input"] == 2 * 3)),
        "each sample set counts the six fixture variants once: {expected}"
    );
    assert_eq!(
        qc_after_resume("width-1", std::num::NonZeroUsize::new(1)),
        expected
    );
}

fn planned_work_units(config: &GwasConfig, run_id: &str) -> serde_json::Value {
    read_json(&gwas_sidecar(config, run_id))["analysis_specific"]["error_summary"]["totals"]
        ["work_units_planned"]
        .clone()
}

/// Result leaves under `root` with `segment` (for example `chrom=chr1`) in
/// their partition path, with bytes.
fn partition_leaves(root: &Path, segment: &str) -> Vec<(PathBuf, Vec<u8>)> {
    parquet_files(root)
        .into_iter()
        .filter(|(path, _)| {
            is_result_leaf(root, path) && path.components().any(|c| c.as_os_str() == segment)
        })
        .collect()
}

/// Sixty quantitative values: a period-`a` term plus a `b`-scrambled term.
fn quantitative_values(a: u32, b: u32) -> Vec<f64> {
    (0..60)
        .map(|i| f64::from(i % a) * 0.7 + f64::from((i * b) % 11) * 0.1)
        .collect()
}

/// Replace the fixture's phenotype table with two quantitative columns
/// (`qt`, `qt2`) over the same sixty samples, so one run can plan each
/// phenotype separately into the same output root.
fn write_two_quantitative_phenotypes(config: &GwasConfig) {
    let qt2: Vec<f64> = (0..60)
        .map(|i| f64::from(i % 5) * 0.4 + f64::from((i * 3) % 7) * 0.2)
        .collect();
    write_phenotype_columns(config, &[("qt", quantitative_values(3, 7)), ("qt2", qt2)]);
}

/// `error-if-exists` must refuse only the partitions this run plans to
/// write. A second run over the same sample sets and chromosome whose
/// phenotype is disjoint from the existing partitions succeeds, and both
/// runs' partitions stay readable from the one root.
#[test]
fn error_if_exists_allows_a_disjoint_phenotype_into_one_sample_set() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    write_two_quantitative_phenotypes(&config);
    config.phenotype_plan = PhenotypePlan::from_requested(Some(vec!["qt".to_string()]));
    pin(&mut config, "gwas-exists-qt");
    execute_gwas_analysis(config.clone()).expect("first phenotype run succeeds");

    config.phenotype_plan = PhenotypePlan::from_requested(Some(vec!["qt2".to_string()]));
    config.annotations.run_id = Some(RunId::parse("gwas-exists-qt2").unwrap());
    execute_gwas_analysis(config.clone())
        .expect("a disjoint phenotype under the same sample set is not a conflict");

    let rows = partition_row_counts(Path::new(&config.output_path));
    for phenotype in ["qt", "qt2"] {
        let segment = format!("phenotype_id={phenotype}");
        let leaves: Vec<_> = rows
            .keys()
            .filter(|path| path.components().any(|c| c.as_os_str() == segment.as_str()))
            .collect();
        assert!(
            leaves.iter().all(|path| rows[*path] > 0),
            "phenotype {phenotype} must hold readable rows: {rows:?}"
        );
        assert_eq!(
            leaves.len(),
            2,
            "both sample sets must carry phenotype {phenotype}: {rows:?}"
        );
    }
}

/// The chromosome twin of the disjoint-phenotype case: a rerun that plans
/// only a chromosome the first run did not write succeeds under
/// `error-if-exists`, and both chromosomes stay readable from one root.
#[test]
fn error_if_exists_allows_a_disjoint_chromosome_into_one_sample_set() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config_with_chroms(temp.path(), &[("chr1", 100), ("chr2", 100)]);
    config.chromosomes = vec!["chr1".to_string()];
    pin(&mut config, "gwas-exists-chr1");
    execute_gwas_analysis(config.clone()).expect("chr1 run succeeds");

    config.chromosomes = vec!["chr2".to_string()];
    config.annotations.run_id = Some(RunId::parse("gwas-exists-chr2").unwrap());
    execute_gwas_analysis(config.clone())
        .expect("a disjoint chromosome under the same sample set is not a conflict");

    let rows = partition_row_counts(Path::new(&config.output_path));
    for chrom in ["chr1", "chr2"] {
        let segment = format!("chrom={chrom}");
        let leaves: Vec<_> = rows
            .keys()
            .filter(|path| path.components().any(|c| c.as_os_str() == segment.as_str()))
            .collect();
        assert_eq!(
            leaves.len(),
            2,
            "both sample sets must carry chrom {chrom}: {rows:?}"
        );
        assert!(
            leaves.iter().all(|path| rows[*path] > 0),
            "chrom {chrom} must hold readable rows: {rows:?}"
        );
    }
}

/// The refusal must count the exact overlap with the planned leaves. The
/// rerun plans only `chr1` over a root that holds both chromosomes, so
/// the conflict is the two `chr1` leaves (one per sample set) — not every
/// existing partition under the planned sample sets (four) — and the run
/// fails before compute, leaving the root byte-identical.
#[test]
fn error_if_exists_overlap_fails_before_compute_with_the_exact_conflict_count() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config_with_chroms(temp.path(), &[("chr1", 100), ("chr2", 100)]);
    config.chromosomes = vec!["chr1".to_string(), "chr2".to_string()];
    pin(&mut config, "gwas-exists-overlap-base");
    execute_gwas_analysis(config.clone()).expect("two-chrom run succeeds");
    let before = parquet_files(Path::new(&config.output_path));
    let mtimes_before = mtimes(&before);

    config.chromosomes = vec!["chr1".to_string()];
    config.annotations.run_id = Some(RunId::parse("gwas-exists-overlap").unwrap());
    let err = execute_gwas_analysis(config.clone())
        .expect_err("a planned leaf that already exists is a conflict");
    let rendered = err.to_string();
    assert!(
        rendered.contains("already exist"),
        "error-if-exists keeps its message, got: {rendered}"
    );
    assert!(
        rendered.contains("2 conflicting partition(s) found"),
        "the count is the exact planned overlap (2), not every existing partition (4): {rendered}"
    );
    let after = parquet_files(Path::new(&config.output_path));
    assert_eq!(after, before, "the refusal lands before any write");
    assert_eq!(mtimes(&after), mtimes_before);
    let failed = read_json(&gwas_sidecar(&config, "gwas-exists-overlap"));
    assert_eq!(failed["status"], "failed");
    assert_eq!(failed["analysis_specific"]["total_results_count"], 0);
}

/// A root that already holds `logs/` and `metadata/` sidecars from an
/// earlier run has no result partitions, so `error-if-exists` has no
/// conflict to report and the run succeeds.
#[test]
fn error_if_exists_ignores_a_root_that_holds_only_logs_and_metadata() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    pin(&mut config, "gwas-exists-sidecars");
    let root = Path::new(&config.output_path);
    std::fs::create_dir_all(root.join("logs")).unwrap();
    std::fs::create_dir_all(root.join("metadata")).unwrap();
    std::fs::write(root.join("logs/gwas_run__other.log"), "log\n").unwrap();
    std::fs::write(root.join("metadata/gwas_run__other.jsonl"), "{}\n").unwrap();
    execute_gwas_analysis(config.clone()).expect("logs and metadata sidecars are not partitions");

    let rows = partition_row_counts(root);
    assert!(!rows.is_empty(), "the run writes its results: {rows:?}");
}

#[test]
fn a_default_run_omits_output_columns_and_writes_the_full_file_schema() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    pin(&mut config, "gwas-all-columns");
    execute_gwas_analysis(config.clone()).expect("default run succeeds");

    let json = read_json(&gwas_sidecar(&config, "gwas-all-columns"));
    assert!(json["analysis_specific"]["parameters"]
        .get("output_columns")
        .is_none());
    let columns = result_leaf_columns(Path::new(&config.output_path));
    let expected: Vec<String> = crate::results_repo::gwas_physical_schema()
        .fields()
        .iter()
        .map(|field| field.name().to_string())
        .collect();
    assert!(columns.iter().all(|file| file == &expected));
}
