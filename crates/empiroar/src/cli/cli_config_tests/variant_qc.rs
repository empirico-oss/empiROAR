// --- variant_qc_config_from_args -------------------------------------------

/// Writes one sample-id file per name into `dir` and returns
/// `NAME=PATH` values for `--sample-set`.
fn variant_qc_sample_set_values(dir: &std::path::Path, names: &[&str]) -> Vec<String> {
    names
        .iter()
        .map(|name| {
            let path = dir.join(format!("{name}.txt"));
            std::fs::write(&path, "s1\ns2\n").expect("write sample file");
            format!("{name}={}", path.display())
        })
        .collect()
}

fn variant_qc_argv_with_sets<'a>(values: &'a [String], extra: &[&'a str]) -> Vec<&'a str> {
    let mut argv = vec!["--genetic-data", "g.roar", "-o", "out"];
    for value in values {
        argv.extend(["--sample-set", value.as_str()]);
    }
    argv.extend_from_slice(extra);
    argv
}

#[test]
fn variant_qc_without_sample_sets_defaults_to_all_samples() {
    let argv = vec!["--genetic-data", "g.roar", "-o", "out"];
    let cfg =
        variant_qc_config_from_args(parse_variant_qc(&argv), &resolved(1)).expect("config");
    assert_eq!(cfg.sample_sets.len(), 1);
    assert_eq!(cfg.sample_sets[0].name, "all_samples");
    assert!(cfg.sample_sets[0].all_samples);
}

#[test]
fn variant_qc_named_sample_sets_keep_their_ids_and_order() {
    let dir = tempfile::tempdir().expect("tempdir");
    let values = variant_qc_sample_set_values(dir.path(), &["EUR", "AFR", "EAS"]);
    let argv = variant_qc_argv_with_sets(&values, &[]);
    let cfg =
        variant_qc_config_from_args(parse_variant_qc(&argv), &resolved(1)).expect("config");
    let names: Vec<&str> = cfg.sample_sets.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["EUR", "AFR", "EAS"]);
    assert!(cfg.sample_sets.iter().all(|s| !s.all_samples));
    let eur = dir.path().join("EUR.txt");
    assert_eq!(
        cfg.sample_sets[0].sample_file.as_deref(),
        Some(eur.to_str().unwrap())
    );
}

#[test]
fn variant_qc_all_samples_with_named_sets_adds_all_samples_once() {
    let dir = tempfile::tempdir().expect("tempdir");
    let values = variant_qc_sample_set_values(dir.path(), &["EUR", "AFR"]);
    let argv = variant_qc_argv_with_sets(&values, &["--all-samples"]);
    let cfg =
        variant_qc_config_from_args(parse_variant_qc(&argv), &resolved(1)).expect("config");
    let names: Vec<&str> = cfg.sample_sets.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["all_samples", "EUR", "AFR"]);
}

#[test]
fn variant_qc_named_all_samples_collides_with_the_flag() {
    let dir = tempfile::tempdir().expect("tempdir");
    let values = variant_qc_sample_set_values(dir.path(), &["all_samples"]);
    let argv = variant_qc_argv_with_sets(&values, &["--all-samples"]);
    let error = variant_qc_config_from_args(parse_variant_qc(&argv), &resolved(1)).unwrap_err();
    assert!(error.to_string().contains("collides with --all-samples"));
}

#[test]
fn variant_qc_sample_set_config_jsonl_names_the_sets() {
    let dir = tempfile::tempdir().expect("tempdir");
    let afr = dir.path().join("afr.txt");
    let eur = dir.path().join("eur.txt");
    std::fs::write(&afr, "s1\n").unwrap();
    std::fs::write(&eur, "s2\n").unwrap();
    let jsonl = dir.path().join("sets.jsonl");
    std::fs::write(
        &jsonl,
        format!(
            "{{\"sample_set_id\":\"AFR\",\"sample_set_ids\":\"{}\"}}\n\
             {{\"sample_set_id\":\"EUR\",\"sample_set_ids\":\"{}\"}}\n",
            afr.display(),
            eur.display()
        ),
    )
    .unwrap();
    let jsonl = jsonl.to_str().unwrap();
    let argv = vec![
        "--genetic-data",
        "g.roar",
        "-o",
        "out",
        "--sample-set-config",
        jsonl,
    ];
    let cfg =
        variant_qc_config_from_args(parse_variant_qc(&argv), &resolved(1)).expect("config");
    let names: Vec<&str> = cfg.sample_sets.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["AFR", "EUR"]);
}

/// Writes a sample-set JSONL declaring `(id, sample_file)` rows in order and
/// returns its path. Sample files are created next to it so the identity
/// layer's existence checks pass.
fn variant_qc_sample_set_jsonl(
    dir: &std::path::Path,
    rows: &[(&str, &std::path::Path)],
) -> String {
    let body: String = rows
        .iter()
        .map(|(id, path)| {
            format!(
                "{{\"sample_set_id\":\"{id}\",\"sample_set_ids\":\"{}\"}}\n",
                path.display()
            )
        })
        .collect();
    let jsonl = dir.join("sets.jsonl");
    std::fs::write(&jsonl, body).expect("write sets jsonl");
    jsonl.to_str().expect("utf-8 path").to_string()
}

/// The migration for the retired positional `--sample-file a --sample-file b`:
/// the operator now names the sets, and the ids are exactly the names given
/// with no implicit `all_samples`.
#[test]
fn variant_qc_named_sample_set_1_and_2_replace_the_retired_positional_ids() {
    let dir = tempfile::tempdir().expect("tempdir");
    let values = variant_qc_sample_set_values(dir.path(), &["sample_set_1", "sample_set_2"]);
    let argv = variant_qc_argv_with_sets(&values, &[]);
    let cfg =
        variant_qc_config_from_args(parse_variant_qc(&argv), &resolved(1)).expect("config");
    let names: Vec<&str> = cfg.sample_sets.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["sample_set_1", "sample_set_2"]);
    assert!(cfg.sample_sets.iter().all(|s| !s.all_samples));
    let first = dir.path().join("sample_set_1.txt");
    let second = dir.path().join("sample_set_2.txt");
    assert_eq!(
        cfg.sample_sets[0].sample_file.as_deref(),
        Some(first.to_str().unwrap())
    );
    assert_eq!(
        cfg.sample_sets[1].sample_file.as_deref(),
        Some(second.to_str().unwrap())
    );
}

/// The migration for `--all-samples --sample-file a`: legacy numbering counted
/// `all_samples`, so the migrated name is spelled `sample_set_2` explicitly.
#[test]
fn variant_qc_explicit_all_samples_with_sample_set_2_keeps_both_ids_in_order() {
    let dir = tempfile::tempdir().expect("tempdir");
    let values = variant_qc_sample_set_values(dir.path(), &["sample_set_2"]);
    let argv = variant_qc_argv_with_sets(&values, &["--all-samples"]);
    let cfg =
        variant_qc_config_from_args(parse_variant_qc(&argv), &resolved(1)).expect("config");
    let names: Vec<&str> = cfg.sample_sets.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["all_samples", "sample_set_2"]);
    assert!(cfg.sample_sets[0].all_samples);
    assert!(!cfg.sample_sets[1].all_samples);
}

#[test]
fn variant_qc_cli_sample_set_with_a_new_id_is_appended_after_the_jsonl_sets() {
    let dir = tempfile::tempdir().expect("tempdir");
    let afr = dir.path().join("afr.txt");
    let eur = dir.path().join("eur.txt");
    std::fs::write(&afr, "s1\n").unwrap();
    std::fs::write(&eur, "s2\n").unwrap();
    let jsonl = variant_qc_sample_set_jsonl(dir.path(), &[("AFR", afr.as_path())]);
    let cli_set = format!("EUR={}", eur.display());
    let argv = vec![
        "--genetic-data",
        "g.roar",
        "-o",
        "out",
        "--sample-set-config",
        jsonl.as_str(),
        "--sample-set",
        cli_set.as_str(),
    ];
    let cfg =
        variant_qc_config_from_args(parse_variant_qc(&argv), &resolved(1)).expect("config");
    let names: Vec<&str> = cfg.sample_sets.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["AFR", "EUR"]);
    assert!(cfg.sample_sets.iter().all(|s| !s.all_samples));
}

#[test]
fn variant_qc_cli_sample_set_with_a_jsonl_id_replaces_it_in_place() {
    let dir = tempfile::tempdir().expect("tempdir");
    let afr = dir.path().join("afr.txt");
    let eur = dir.path().join("eur.txt");
    let eur_override = dir.path().join("eur_override.txt");
    for path in [&afr, &eur, &eur_override] {
        std::fs::write(path, "s1\n").unwrap();
    }
    let jsonl = variant_qc_sample_set_jsonl(
        dir.path(),
        &[("EUR", eur.as_path()), ("AFR", afr.as_path())],
    );
    let cli_set = format!("EUR={}", eur_override.display());
    let argv = vec![
        "--genetic-data",
        "g.roar",
        "-o",
        "out",
        "--sample-set-config",
        jsonl.as_str(),
        "--sample-set",
        cli_set.as_str(),
    ];
    let cfg =
        variant_qc_config_from_args(parse_variant_qc(&argv), &resolved(1)).expect("config");
    let names: Vec<&str> = cfg.sample_sets.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["EUR", "AFR"]);
    assert_eq!(
        cfg.sample_sets[0].sample_file.as_deref(),
        Some(eur_override.to_str().unwrap())
    );
}

/// An empty `--sample-set-config` file is refused by the identity layer
/// rather than silently falling back to the default `all_samples` set.
#[test]
fn variant_qc_empty_sample_set_config_file_is_an_error() {
    let dir = tempfile::tempdir().expect("tempdir");
    let jsonl = dir.path().join("empty.jsonl");
    std::fs::write(&jsonl, "").unwrap();
    let jsonl = jsonl.to_str().unwrap();
    let argv = vec![
        "--genetic-data",
        "g.roar",
        "-o",
        "out",
        "--sample-set-config",
        jsonl,
    ];
    let error = variant_qc_config_from_args(parse_variant_qc(&argv), &resolved(1)).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("No valid sample set configurations found"),
        "{error}"
    );
}

/// The retired spelling must be refused by clap itself, before any mapping or
/// I/O, so these paths deliberately do not exist.
#[test]
fn variant_qc_sample_file_is_rejected_at_parse_time() {
    let error = Cli::try_parse_from([
        "empiroar",
        "variant-qc",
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

/// Coexistence with a named set does not report a conflict between two
/// supported flags: the retired flag is unknown on its own.
#[test]
fn variant_qc_sample_file_with_named_sample_set_is_still_an_unknown_argument() {
    let result = VariantQcTestCli::try_parse_from([
        "variant-qc",
        "--genetic-data",
        "g.roar",
        "-o",
        "out",
        "--sample-file",
        "s1.txt",
        "--sample-set",
        "EUR=eur.txt",
    ]);
    let Err(error) = result else {
        panic!("--sample-file must be rejected even beside --sample-set");
    };
    assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
}

#[test]
fn variant_qc_all_samples_flag_yields_single_all_samples_set() {
    let argv = vec!["--genetic-data", "g.roar", "-o", "out", "--all-samples"];
    let cfg =
        variant_qc_config_from_args(parse_variant_qc(&argv), &resolved(2)).expect("config");
    assert_eq!(cfg.num_threads, 2);
    assert!(!cfg.hwe_enabled);
    assert_eq!(cfg.sample_sets.len(), 1);
    assert_eq!(cfg.sample_sets[0].name, "all_samples");
    assert!(cfg.sample_sets[0].all_samples);
    assert_eq!(cfg.write_mode, empiroar_storage::WriteMode::ErrorIfExists);
}

#[test]
fn variant_qc_write_mode_is_forwarded() {
    let argv = vec![
        "--genetic-data",
        "g.roar",
        "-o",
        "out",
        "--all-samples",
        "--write-mode",
        "append-skip-existing",
    ];
    let cfg = variant_qc_config_from_args(
        parse_variant_qc(&argv),
        &Sourced::new(1, Source::Explicit),
    )
    .expect("config");
    assert_eq!(
        cfg.write_mode,
        empiroar_storage::WriteMode::AppendSkipExisting
    );
    assert!(cfg.chromosomes.is_empty());
}

#[test]
fn variant_qc_chromosomes_are_forwarded() {
    let argv = vec![
        "--genetic-data",
        "g.roar",
        "-o",
        "out",
        "--all-samples",
        "--chromosomes",
        "chr21, chr22",
    ];
    let cfg = variant_qc_config_from_args(
        parse_variant_qc(&argv),
        &Sourced::new(1, Source::Explicit),
    )
    .expect("config");
    assert_eq!(
        cfg.chromosomes,
        vec!["chr21".to_string(), "chr22".to_string()]
    );
}

#[test]
fn variant_qc_missing_sample_ids_flag_implies_include_sample_ids() {
    let argv = vec![
        "--genetic-data",
        "g.roar",
        "-o",
        "out",
        "--all-samples",
        "--missing-sample-ids",
    ];
    let cfg =
        variant_qc_config_from_args(parse_variant_qc(&argv), &resolved(2)).expect("config");
    // include_sample_ids is OR-ed with the missing/ref flags.
    assert!(cfg.include_missing_sample_ids);
    assert!(cfg.include_sample_ids);
}

#[test]
fn variant_qc_hwe_flag_enables_hardy_weinberg() {
    let argv = vec![
        "--genetic-data",
        "g.roar",
        "-o",
        "out",
        "--all-samples",
        "--hwe",
    ];
    let cfg =
        variant_qc_config_from_args(parse_variant_qc(&argv), &resolved(2)).expect("config");
    assert!(cfg.hwe_enabled);
}


#[test]
fn variant_qc_clap_fields_have_a_report_entry_or_an_allowlist_entry() {
    use clap::CommandFactory;
    let args = parse_variant_qc(&["--genetic-data", "g.roar", "--output", "out"]);
    let config = variant_qc_config_from_args(args, &resolved(1)).expect("config");
    let report = empiroar_variant_ops::parameter_report(
        &config,
        &std::collections::BTreeSet::new(),
        empiroar_runtime::parameter_report::ParameterSource::Cli,
        false,
    )
    .expect("report");
    assert_alignment(
        &VariantQcTestCli::command(),
        &report,
        &[
            ("genetic_data", "genetic_data_path"),
            ("output", "output_path"),
            ("hwe", "hwe_enabled"),
            ("variant_list", "variant_list_file"),
            ("region", "regions"),
            ("missing_sample_ids", "include_missing_sample_ids"),
            ("ref_sample_ids", "include_ref_sample_ids"),
            ("sample_ids", "include_sample_ids"),
            ("threads", "num_threads"),
        ],
        empiroar_variant_ops::VARIANT_QC_REPORT_ALLOWLIST,
        // Sidecar aggregate of --sample-set / --sample-set-config /
        // --all-samples. Those flags are their own entries.
        &["sample_sets"],
        "VariantQcArgs",
    );
    let metadata = empiroar_variant_ops::variant_qc_sidecar_json(&config);
    assert_report_matches_sidecar(&report, &metadata, &[]);
}

#[test]
fn variant_qc_region_is_parsed_beside_the_variant_list() {
    let argv = vec![
        "--genetic-data",
        "g.roar",
        "-o",
        "out",
        "--variant-list",
        "ids.txt",
        "--region",
        "chr7:5-15,8:1-2",
    ];
    let cfg =
        variant_qc_config_from_args(parse_variant_qc(&argv), &resolved(1)).expect("config");
    assert_eq!(cfg.variant_list_file.as_deref(), Some("ids.txt"));
    assert_eq!(region_strings(&cfg.regions), vec!["chr7:5-15", "chr8:1-2"]);
}

#[test]
fn variant_qc_region_invalid_interval_is_an_error() {
    let argv = vec![
        "--genetic-data",
        "g.roar",
        "-o",
        "out",
        "--region",
        "chr7:five-15",
    ];
    let err = variant_qc_config_from_args(parse_variant_qc(&argv), &resolved(1))
        .expect_err("bad start");
    assert!(err.to_string().contains("--region"), "{err}");
}
