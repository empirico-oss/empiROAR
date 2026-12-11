// --- wgr_config_from_args --------------------------------------------------

#[test]
fn wgr_maps_required_paths_and_phenotype_list() {
    let cfg = wgr_config_from_args(parse_wgr(&wgr_required()), &resolved(3))
        .expect("config")
        .config;
    assert_eq!(cfg.genetic_data_path, "g.roar");
    assert_eq!(cfg.phenotype_data_path, "p.parquet");
    assert_eq!(cfg.covariate_data_path, "c.parquet");
    assert_eq!(cfg.output_path, "out");
    assert_eq!(cfg.num_threads, 3);
    assert_eq!(cfg.target_phenotypes, vec!["PH1".to_string()]);
    // Defaults from embed_defaults / clap.
    assert_eq!(cfg.sample_set_id, "all_samples");
    assert_eq!(cfg.write_mode, WriteMode::ErrorIfExists);
    assert_eq!(cfg.gram_strategy, GramStrategy::Independent);
    assert!(cfg.chromosomes.is_empty());
}

#[test]
fn wgr_splits_multiple_phenotypes_on_comma() {
    let mut argv = wgr_required();
    // Replace the single "PH1" value with a CSV list.
    let idx = argv.iter().position(|s| *s == "PH1").unwrap();
    argv[idx] = "A, B ,C";
    let cfg = wgr_config_from_args(parse_wgr(&argv), &resolved(2))
        .expect("config")
        .config;
    assert_eq!(
        cfg.target_phenotypes,
        vec!["A".to_string(), "B".to_string(), "C".to_string()]
    );
}

#[test]
fn wgr_parses_shared_corrected_gram_strategy() {
    let mut argv = wgr_required();
    argv.extend(["--gram-strategy", "shared-corrected"]);
    let cfg = wgr_config_from_args(parse_wgr(&argv), &resolved(2))
        .expect("config")
        .config;
    assert_eq!(cfg.gram_strategy, GramStrategy::SharedCorrected);
}

#[test]
fn wgr_splits_covariates_and_trims_whitespace() {
    let mut argv = wgr_required();
    argv.extend(["--covariates", "age, sex ,PC1"]);
    let cfg = wgr_config_from_args(parse_wgr(&argv), &resolved(2))
        .expect("config")
        .config;
    assert_eq!(
        cfg.covariate_list,
        Some(vec![
            "age".to_string(),
            "sex".to_string(),
            "PC1".to_string()
        ])
    );
}

#[test]
fn wgr_requires_phenotypes_when_none_supplied() {
    let argv = vec![
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "--covariate-data",
        "c.parquet",
        "-o",
        "out",
    ];
    let err = wgr_config_from_args(parse_wgr(&argv), &resolved(2)).expect_err("must error");
    assert!(
        err.to_string()
            .contains("Provide phenotypes or phenotype_list_file"),
        "unexpected error: {err}"
    );
}

#[test]
fn wgr_rejects_zero_phenotype_batch_size() {
    let mut argv = wgr_required();
    argv.extend(["--phenotype-batch-size", "0"]);
    let err = wgr_config_from_args(parse_wgr(&argv), &resolved(2)).expect_err("must error");
    assert!(
        err.to_string()
            .contains("--phenotype-batch-size must be >= 1"),
        "unexpected error: {err}"
    );
}

#[test]
fn wgr_low_mem_rejects_phenotype_batch_size() {
    for width in ["2", "1"] {
        let mut argv = wgr_required();
        argv.extend(["--low-mem", "--phenotype-batch-size", width]);
        let err = wgr_config_from_args(parse_wgr(&argv), &resolved(1)).expect_err("must error");
        assert!(
            err.to_string()
                .contains("--low-mem cannot be combined with --phenotype-batch-size"),
            "unexpected error: {err}"
        );
    }
}

#[test]
fn wgr_low_mem_rejects_level0_caching() {
    let mut argv = wgr_required();
    argv.extend(["--low-mem", "--enable-level0-caching"]);
    let err = wgr_config_from_args(parse_wgr(&argv), &resolved(1)).expect_err("must error");
    assert!(
        err.to_string()
            .contains("--low-mem cannot be combined with --enable-level0-caching"),
        "unexpected error: {err}"
    );
}

/// Writes `prune.in` (v1..v3) and `candidates.txt` (v3, v4) for the
/// variant-list tests. The variant-QC policy checks `--variant-list` and
/// `--variant-list-override` paths for existence while the config is built;
/// `--variants` is not opened until the cohort plan resolves.
fn wgr_variant_list_files(dir: &std::path::Path) -> (String, String) {
    let write = |name: &str, ids: &str| {
        let path = dir.join(name);
        std::fs::write(&path, ids).expect("write variant list");
        path.to_str().expect("utf-8 path").to_string()
    };
    (
        write("prune.in", "v1\nv2\nv3\n"),
        write("candidates.txt", "v3\nv4\n"),
    )
}

/// The `--phenotype-list` and `--variant-list` paths do not exist, so the
/// conflict must fire before the phenotype list is read and before the
/// variant-QC policy checks the list file.
#[test]
fn wgr_rejects_variants_with_variant_list() {
    let argv = [
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "--covariate-data",
        "c.parquet",
        "-o",
        "out",
        "--phenotype-list",
        "missing_phenotypes.txt",
        "--variants",
        "prune.in",
        "--variant-list",
        "missing_candidates.txt",
    ];
    let err = wgr_config_from_args(parse_wgr(&argv), &resolved(1)).expect_err("must error");
    let message = err.to_string();
    assert!(
        message.contains("--variants cannot be combined with --variant-list"),
        "unexpected error: {message}"
    );
    assert!(
        message.contains("Drop --variants")
            && message.contains("--variant-list-override ID=<list>"),
        "the remedy must say to drop --variants: {message}"
    );
}

#[test]
fn wgr_accepts_variants_with_a_per_cohort_override() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (variants, variant_list) = wgr_variant_list_files(dir.path());
    let override_arg = format!("EUR={variant_list}");
    let mut argv = wgr_required();
    argv.extend([
        "--variants",
        &variants,
        "--variant-list-override",
        &override_arg,
    ]);
    let cfg = wgr_config_from_args(parse_wgr(&argv), &resolved(1))
        .expect("--variants with --variant-list-override")
        .config;
    assert_eq!(cfg.variants.as_deref(), Some(variants.as_str()));
    assert_eq!(
        cfg.variant_qc
            .sample_set_overrides
            .get("EUR")
            .and_then(|qc| qc.variant_list_filter.as_deref()),
        Some(variant_list.as_str())
    );
}

#[test]
fn wgr_blank_variants_does_not_conflict_with_variant_list() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (_, variant_list) = wgr_variant_list_files(dir.path());
    let mut argv = wgr_required();
    argv.extend(["--variants", " ", "--variant-list", &variant_list]);
    let cfg = wgr_config_from_args(parse_wgr(&argv), &resolved(1))
        .expect("a blank --variants is unset")
        .config;
    assert_eq!(
        cfg.variant_qc.global_defaults.variant_list_filter.as_deref(),
        Some(variant_list.as_str())
    );
}

#[test]
fn wgr_blank_variant_list_reports_the_empty_list_not_the_conflict() {
    let mut argv = wgr_required();
    argv.extend(["--variants", "prune.in", "--variant-list", " "]);
    let err = wgr_config_from_args(parse_wgr(&argv), &resolved(1)).expect_err("must error");
    let message = err.to_string();
    assert!(
        message.contains("cannot be empty") && !message.contains("cannot be combined"),
        "unexpected error: {message}"
    );
}

#[test]
fn wgr_accepts_variants_or_variant_list_alone() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (variants, variant_list) = wgr_variant_list_files(dir.path());

    let mut argv = wgr_required();
    argv.extend(["--variants", &variants]);
    let cfg = wgr_config_from_args(parse_wgr(&argv), &resolved(1))
        .expect("--variants alone")
        .config;
    assert_eq!(cfg.variants.as_deref(), Some(variants.as_str()));
    assert!(cfg.variant_qc.global_defaults.variant_list_filter.is_none());

    let mut argv = wgr_required();
    argv.extend(["--variant-list", &variant_list]);
    let cfg = wgr_config_from_args(parse_wgr(&argv), &resolved(1))
        .expect("--variant-list alone")
        .config;
    assert!(cfg.variants.is_none());
    assert_eq!(
        cfg.variant_qc.global_defaults.variant_list_filter.as_deref(),
        Some(variant_list.as_str())
    );
}

#[test]
fn wgr_low_mem_alone_leaves_batch_width_unset() {
    let mut argv = wgr_required();
    argv.push("--low-mem");
    let cfg = wgr_config_from_args(parse_wgr(&argv), &resolved(1))
        .expect("config")
        .config;
    assert_eq!(cfg.level0_schedule, Level0Schedule::LowMem);
    assert!(cfg.phenotype_batch_size.is_none());
}

#[test]
fn wgr_rejects_unknown_trait_type() {
    let mut args = parse_wgr(&wgr_required());
    args.trait_type = Some("ordinal".into());
    let err = wgr_config_from_args(args, &resolved(2)).expect_err("must error");
    assert!(
        err.to_string().contains("Invalid trait type 'ordinal'"),
        "unexpected error: {err}"
    );
}

#[test]
fn wgr_maps_the_shared_resource_profile_interval() {
    for (value, expected) in [
        ("0", 10.0),
        ("-1", 10.0),
        ("inf", 10.0),
        ("0.01", 0.1),
        ("0.1", 0.1),
        ("2.5", 2.5),
    ] {
        // `=` keeps the negative value from being interpreted as a short flag.
        let flag = format!("--resource-profile-interval={value}");
        let mut argv = wgr_required();
        argv.push(&flag);
        let cfg = wgr_config_from_args(parse_wgr(&argv), &resolved(2))
            .expect("config")
            .config;
        assert_eq!(cfg.resource_profile_interval_seconds, expected, "{flag}");
    }
}

#[test]
fn wgr_omitted_min_qt_samples_is_3_and_zero_is_rejected() {
    let omitted = wgr_config_from_args(parse_wgr(&wgr_required()), &resolved(1))
        .expect("config")
        .config;
    assert_eq!(omitted.quantitative_sample_floor.get(), 3);

    let mut argv = wgr_required();
    argv.extend(["--min-qt-samples", "10", "--trait-type", "quantitative"]);
    let explicit = wgr_config_from_args(parse_wgr(&argv), &resolved(1))
        .expect("quantitative plus the floor")
        .config;
    assert_eq!(explicit.quantitative_sample_floor.get(), 10);
    assert_eq!(explicit.trait_type.as_deref(), Some("quantitative"));

    let mut zero = wgr_required();
    zero.extend(["--min-qt-samples", "0"]);
    let err = wgr_config_from_args(parse_wgr(&zero), &resolved(1))
        .expect_err("0 is not a quantitative sample floor");
    assert!(
        err.to_string()
            .contains("--min-qt-samples must be at least 1"),
        "{err}"
    );

    let omitted_report = empiroar_wgr::parameter_report(
        &omitted,
        &CaseCountGate::off(),
        &std::collections::BTreeSet::new(),
        empiroar_runtime::parameter_report::ParameterSource::Cli,
        false,
    )
    .expect("omitted report");
    let omitted_entry = omitted_report
        .entries()
        .iter()
        .find(|entry| entry.name() == "min_qt_samples")
        .expect("min_qt_samples");
    assert_eq!(
        omitted_entry.origin(),
        empiroar_runtime::parameter_report::ParameterOrigin::Default
    );
    assert_eq!(omitted_entry.value(), &serde_json::json!(3));

    let mut reported = wgr_required();
    reported.extend(["--min-qt-samples", "10"]);
    let mut explicit_args = parse_wgr(&reported);
    let matches = WgrTestCli::command()
        .try_get_matches_from(std::iter::once("wgr").chain(reported.iter().copied()))
        .expect("matches");
    explicit_args.set_occurrences(&matches, false);
    let explicit = wgr_config_from_args(explicit_args.clone(), &resolved(1))
        .expect("config")
        .config;
    let explicit_report = empiroar_wgr::parameter_report(
        &explicit,
        &CaseCountGate::off(),
        &explicit_args.occurrences,
        empiroar_runtime::parameter_report::ParameterSource::Cli,
        false,
    )
    .expect("explicit report");
    let explicit_entry = explicit_report
        .entries()
        .iter()
        .find(|entry| entry.name() == "min_qt_samples")
        .expect("min_qt_samples");
    assert_eq!(
        explicit_entry.origin(),
        empiroar_runtime::parameter_report::ParameterOrigin::Explicit
    );
    assert_eq!(explicit_entry.value(), &serde_json::json!(10));
}

#[test]
fn wgr_forwards_both_sides_to_the_shared_case_count_gate() {
    let mut argv = wgr_required();
    argv.extend([
        "--min-case-count",
        "10",
        "--min-case-count-override",
        "EUR=2",
        "--min-control-count",
        "40",
        "--min-control-count-override",
        "EUR=3",
    ]);
    let parsed = wgr_config_from_args(parse_wgr(&argv), &resolved(1)).expect("config");
    let gate = parsed.case_count_gate;
    assert_eq!((gate.min_cases, gate.min_controls), (Some(10), Some(40)));
    assert_eq!(gate.case_overrides.get("EUR"), Some(&2));
    assert_eq!(gate.control_overrides.get("EUR"), Some(&3));
}
