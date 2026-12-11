// --- sample_qc_config_from_args --------------------------------------------

#[test]
fn sample_qc_defaults_to_all_samples_with_auto_budget() {
    let argv = vec!["--genetic-data", "g.roar", "-o", "out"];
    let cfg = sample_qc_config_from_args(parse_sample_qc(&argv), &resolved(3)).expect("config");
    assert_eq!(cfg.num_threads, 3);
    assert_eq!(cfg.batch_size, 10_000);
    assert_eq!(cfg.sample_sets.len(), 1);
    assert_eq!(cfg.sample_sets[0].name, "all_samples");
    assert!(cfg.sample_sets[0].all_samples);
    assert_eq!(cfg.memory_mib, None);
    assert_eq!(cfg.write_mode, WriteMode::ErrorIfExists);
    assert!(cfg.chromosomes.is_empty());
    assert!(cfg.variant_list_file.is_none());
}

/// Writes one sample-id file per name into `dir` and returns `NAME=PATH`
/// values for `--sample-set`. The identity parser checks that the file exists.
fn sample_qc_sample_set_values(dir: &std::path::Path, names: &[&str]) -> Vec<String> {
    names
        .iter()
        .map(|name| {
            let path = dir.join(format!("{name}.txt"));
            std::fs::write(&path, "s1\n").expect("write sample file");
            format!("{name}={}", path.display())
        })
        .collect()
}

#[test]
fn sample_qc_sample_sets_replace_the_default_set_unless_all_samples_is_given() {
    let dir = tempfile::tempdir().expect("tempdir");
    let only = sample_qc_sample_set_values(dir.path(), &["eur"]);
    let only_sets = vec![
        "--genetic-data",
        "g.roar",
        "-o",
        "out",
        "--sample-set",
        only[0].as_str(),
    ];
    let cfg =
        sample_qc_config_from_args(parse_sample_qc(&only_sets), &resolved(1)).expect("config");
    assert_eq!(cfg.sample_sets.len(), 1);
    assert_eq!(cfg.sample_sets[0].name, "eur");
    assert!(!cfg.sample_sets[0].all_samples);
    assert_eq!(
        cfg.sample_sets[0].sample_file.as_deref(),
        Some(dir.path().join("eur.txt").to_str().unwrap())
    );

    let both = sample_qc_sample_set_values(dir.path(), &["sample_set_2"]);
    let with_all = vec![
        "--genetic-data",
        "g.roar",
        "-o",
        "out",
        "--all-samples",
        "--sample-set",
        both[0].as_str(),
    ];
    let cfg =
        sample_qc_config_from_args(parse_sample_qc(&with_all), &resolved(1)).expect("config");
    let names: Vec<&str> = cfg.sample_sets.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["all_samples", "sample_set_2"]);
    assert!(cfg.sample_sets[0].all_samples);
    assert!(!cfg.sample_sets[1].all_samples);
}

#[test]
fn sample_qc_named_all_samples_collides_with_the_flag() {
    let dir = tempfile::tempdir().expect("tempdir");
    let values = sample_qc_sample_set_values(dir.path(), &["all_samples"]);
    let argv = vec![
        "--genetic-data",
        "g.roar",
        "-o",
        "out",
        "--all-samples",
        "--sample-set",
        values[0].as_str(),
    ];
    let error = sample_qc_config_from_args(parse_sample_qc(&argv), &resolved(1)).unwrap_err();
    let message = error.to_string();
    assert!(message.contains("all_samples"), "{message}");
    assert!(message.contains("--all-samples"), "{message}");
    assert!(
        message.contains("collides with --all-samples"),
        "{message}"
    );
}

#[test]
fn sample_qc_duplicate_sample_set_id_keeps_the_later_path() {
    let dir = tempfile::tempdir().expect("tempdir");
    let first = dir.path().join("first.txt");
    let second = dir.path().join("second.txt");
    std::fs::write(&first, "s1\n").expect("write first");
    std::fs::write(&second, "s2\n").expect("write second");
    let first_arg = format!("eur={}", first.display());
    let second_arg = format!("eur={}", second.display());
    let argv = vec![
        "--genetic-data",
        "g.roar",
        "-o",
        "out",
        "--sample-set",
        first_arg.as_str(),
        "--sample-set",
        second_arg.as_str(),
    ];
    let cfg = sample_qc_config_from_args(parse_sample_qc(&argv), &resolved(1)).expect("config");
    assert_eq!(cfg.sample_sets.len(), 1);
    assert_eq!(cfg.sample_sets[0].name, "eur");
    assert_eq!(
        cfg.sample_sets[0].sample_file.as_deref(),
        Some(second.to_str().unwrap())
    );

    let mut sets = Vec::new();
    let mut index_by_id = std::collections::HashMap::new();
    assert!(super::super::sample_qc::replace_or_push(
        &mut sets,
        &mut index_by_id,
        SampleSetConfig {
            name: "eur".to_string(),
            sample_file: Some(first.display().to_string()),
            sample_indices: None,
            all_samples: false,
        },
    )
    .is_none());
    let warning = super::super::sample_qc::replace_or_push(
        &mut sets,
        &mut index_by_id,
        SampleSetConfig {
            name: "eur".to_string(),
            sample_file: Some(second.display().to_string()),
            sample_indices: None,
            all_samples: false,
        },
    )
    .expect("a repeated id warns");
    assert!(
        warning.contains("sample-qc: sample_set 'eur' replaces earlier --sample-set path"),
        "{warning}"
    );
    assert!(warning.contains(&format!("Old: {}", first.display())), "{warning}");
    assert!(warning.contains(&format!("New: {}", second.display())), "{warning}");
    assert_eq!(sets[0].sample_file.as_deref(), Some(second.to_str().unwrap()));
}

#[test]
fn sample_qc_rejects_a_sample_set_id_that_cannot_be_a_partition() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("ids.txt");
    std::fs::write(&path, "s1\n").expect("write sample file");
    let path = path.display().to_string();
    // `=` is the `ID=PATH` separator, so an id that contains `=` cannot reach
    // this boundary: `split_once` takes it as the path. The ids this flag
    // can express and `build_partition_segment` rejects are `/`, space, and
    // empty.
    for id in ["EUR/x", "has space", ""] {
        let value = format!("{id}={path}");
        let argv = vec![
            "--genetic-data",
            "g.roar",
            "-o",
            "out",
            "--sample-set",
            value.as_str(),
        ];
        let error = sample_qc_config_from_args(parse_sample_qc(&argv), &resolved(1))
            .expect_err("an illegal partition id must fail at the config boundary");
        let message = error.to_string();
        assert!(
            message.contains(&format!("Invalid sample_set_id '{id}'")),
            "{message}"
        );
    }
}

#[test]
fn sample_qc_forwards_budget_filters_and_write_mode() {
    let argv = vec![
        "--genetic-data",
        "g.roar",
        "-o",
        "out",
        "--sample-qc-memory-mib",
        "4096",
        "--variant-list",
        "v.txt",
        "--chromosomes",
        "chr1,chr2",
        "--batch-size",
        "500",
        "--write-mode",
        "overwrite",
    ];
    let cfg = sample_qc_config_from_args(parse_sample_qc(&argv), &resolved(1)).expect("config");
    assert_eq!(cfg.memory_mib, Some(4096));
    assert_eq!(cfg.variant_list_file.as_deref(), Some("v.txt"));
    assert_eq!(
        cfg.chromosomes,
        vec!["chr1".to_string(), "chr2".to_string()]
    );
    assert_eq!(cfg.batch_size, 500);
    assert_eq!(cfg.write_mode, WriteMode::Overwrite);
}

/// The retired spelling must be refused by clap itself, before any mapping or
/// I/O, so this path deliberately does not exist.
#[test]
fn sample_qc_sample_file_is_rejected_at_parse_time() {
    let error = Cli::try_parse_from([
        "empiroar",
        "sample-qc",
        "--genetic-data",
        "missing.roar",
        "--output",
        "unused-output",
        "--sample-file",
        "missing.txt",
    ])
    .expect_err("--sample-file must be rejected by clap");

    assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
    assert_eq!(error.exit_code(), 2);
    assert!(error.to_string().contains("--sample-file"), "{error}");
}

