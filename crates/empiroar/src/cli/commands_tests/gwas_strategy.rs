#[test]
fn output_schema_is_canonical_regardless_of_flag_order() {
    let config = gwas_config(&[
        "--genetic-data",
        "/tmp/g",
        "--phenotype-data",
        "/tmp/p",
        "--output",
        "/tmp/out",
        "--output-schema-allow-partial",
        "--output-schema",
        "position,genetic_entity_id,p_value",
    ]);
    let recorded = config
        .output_schema
        .recorded_columns()
        .expect("a subset is recorded");
    assert_eq!(
        recorded,
        vec![
            "genetic_entity_id".to_string(),
            "phenotype_id".to_string(),
            "sample_set_id".to_string(),
            "chrom".to_string(),
            "position".to_string(),
            "p_value".to_string(),
        ]
    );
}

#[test]
fn output_schema_without_the_partial_flag_requires_interpretability_columns() {
    let err = gwas_config_from_args(
        GwasTestCli::try_parse_from([
            "gwas",
            "--genetic-data",
            "/tmp/g",
            "--phenotype-data",
            "/tmp/p",
            "--output",
            "/tmp/out",
            "--output-schema",
            "genetic_entity_id,position,p_value",
        ])
        .expect("clap accepts the token")
        .g,
        &resolved(1),
    )
    .expect_err("a p-value-only schema is a config error");
    let message = err.to_string();
    assert!(message.contains("regression_type"), "{message}");
    assert!(message.contains("error_kind"), "{message}");
    assert!(message.contains("standard_error"), "{message}");
}

#[test]
fn output_schema_typo_names_the_closest_column() {
    let err = gwas_config_from_args(
        GwasTestCli::try_parse_from([
            "gwas",
            "--genetic-data",
            "/tmp/g",
            "--phenotype-data",
            "/tmp/p",
            "--output",
            "/tmp/out",
            "--output-schema",
            "pvalue",
        ])
        .expect("clap accepts the token")
        .g,
        &Sourced::new(1, Source::Explicit),
    )
    .expect_err("an unknown column is a config error");
    let message = err.to_string();
    assert!(
        message.contains("unknown --output-schema column 'pvalue'")
            && message.contains("did you mean 'p_value'?"),
        "{message}"
    );
}

#[test]
fn gwas_explicit_zero_meta_compaction_workers_is_stored_as_one() {
    let argv = [
        "gwas",
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "-o",
        "out",
        "--meta-output-dir",
        "meta_out",
        "--meta-compaction-workers",
        "0",
    ];
    let parsed = GwasTestCli::try_parse_from(argv).expect("parse");
    let matches = GwasTestCli::command()
        .try_get_matches_from(argv)
        .expect("matches");
    let mut args = parsed.g;
    args.set_occurrences(&matches, false);
    let config = gwas_config_from_args(args.clone(), &resolved(1)).expect("config");
    assert_eq!(config.meta_compaction_workers, 1);
    let report = empiroar_gwas::parameter_report(
        &config,
        &args.occurrences,
        empiroar_runtime::parameter_report::ParameterSource::Cli,
        args.threads_explicit,
        args.output_schema_allow_partial,
        None,
        None,
    )
    .expect("gwas report");
    let gwas_workers = report
        .entries()
        .iter()
        .find(|entry| entry.name() == "meta_compaction_workers")
        .expect("meta_compaction_workers");
    assert_eq!(
        gwas_workers.origin(),
        empiroar_runtime::parameter_report::ParameterOrigin::Explicit
    );
    assert_eq!(gwas_workers.value(), &serde_json::json!(1));
    let meta = empiroar_gwas::meta::meta_parameter_report(
        &empiroar_gwas::meta::MetaReportConfig {
            gwas_output: config.output_path.clone(),
            output: config.meta_output_dir.clone().expect("meta dir"),
            cohorts: None,
            meta_method: config.meta_method.clone(),
            min_cohorts: config.meta_min_cohorts,
            min_cohort_mcc: config.meta_min_cohort_mcc,
            min_mcc: config.meta_cohort_admission.min_mcc(),
            min_mac: config.meta_cohort_admission.min_mac(),
            regression_types: config.meta_regression_types.as_csv(),
            require_all_cohorts: config.meta_require_all_cohorts,
            allow_missing_headline_columns: false,
            compaction_workers: config.meta_compaction_workers,
            target_chromosomes: config.chromosomes.clone(),
            phenotypes: Vec::new(),
            working_dir: config.working_dir.clone(),
            write_mode: config.write_mode.to_string(),
            resource_profile: config.resource_profile_enabled,
            resource_profile_interval: config.resource_profile_interval_seconds,
            resource_profile_output_timeseries: config
                .resource_profile_output_timeseries
                .clone(),
            num_threads: config.num_threads,
            replay_groups_in_flight: 1,
            replay_unresolved_cap: 250_000,
            replay_inflight_gets: 16,
            replay_writer_pool: 1,
        },
        &args.occurrences,
        empiroar_runtime::parameter_report::ParameterSource::Cli,
        args.threads_explicit,
    )
    .expect("meta report");
    let workers = meta
        .entries()
        .iter()
        .find(|entry| entry.name() == "compaction_workers")
        .expect("compaction_workers");
    assert_eq!(workers.value(), &serde_json::json!(1));
}

#[test]
fn default_gwas_strategy_log_states_firth_and_does_not_warn() {
    let report = strategy_from(&[
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "--output",
        "out",
        "--trait-type",
        "binary",
    ]);
    let text = report.format_block();
    assert!(
        text.contains("Firth when the score p-value is below 0.05"),
        "{text}"
    );
    assert!(!text.contains("saddle point approximation:"), "{text}");
    assert!(!text.contains("inline meta-analysis:"), "{text}");
    assert!(!text.contains("one test type across sample sets"), "{text}");
    assert!(!text.contains("null model offsets:"), "{text}");
    assert!(report.warning_lines().is_empty(), "{text}");
    assert!(report.strategy.firth_fallback_enabled);
    assert!(!report.strategy.meta_enabled);
}

#[test]
fn spa_strategy_runs_spa_alone_and_a_threshold_never_adds_firth() {
    let spa_only = spa_strategy(&["--binary-correction", "spa"]);
    let spa_text = spa_only.format_block();
    assert!(
        spa_text.contains("no Firth (--binary-correction spa)"),
        "{spa_text}"
    );
    assert!(spa_text.contains("saddle point approximation: on"), "{spa_text}");
    assert!(!spa_only.strategy.firth_fallback_enabled);
    assert!(spa_only.warning_lines().is_empty(), "{spa_text}");

    let with_threshold =
        spa_strategy(&["--binary-correction", "spa", "--firth-threshold", "0.01"]);
    assert!(!with_threshold.strategy.firth_fallback_enabled);
    assert_eq!(
        with_threshold.warning_lines(),
        vec!["--firth-threshold 0.01 is set but has no effect \
             (requires --binary-correction firth)"
            .to_string()]
    );
}

#[test]
fn inert_spa_pthresh_and_meta_flags_warn_with_their_enabling_condition() {
    let report = strategy_from(&[
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "--output",
        "out",
        "--spa-pthresh",
        "0.05",
        "--meta-method",
        "IVW_FE",
        "--meta-min-cohorts",
        "2",
        "--meta-compaction-workers",
        "2",
    ]);
    let warnings = report.warning_lines();
    assert!(
        warnings.iter().any(|line| line.contains("--spa-pthresh")
            && line.contains("requires --binary-correction spa")),
        "{warnings:?}"
    );
    assert!(
        warnings
            .iter()
            .any(|line| line.contains("--meta-method") && line.contains("--meta-output-dir")),
        "{warnings:?}"
    );
    assert!(!report.strategy.meta_enabled);
    assert!(report
        .strategy
        .inert_parameters
        .iter()
        .any(|name| name == "--spa-pthresh"));
}

#[test]
fn meta_output_dir_strategy_records_meta_enabled() {
    let report = strategy_from(&[
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "--output",
        "out",
        "--meta-output-dir",
        "meta_out",
        "--meta-method",
        "IVW_FE",
    ]);
    assert!(report.strategy.meta_enabled);
    assert!(report.strategy.inline_meta.contains("IVW_FE"));
    assert!(report.warning_lines().is_empty());
}

#[test]
fn none_strategy_keeps_the_score_test_and_warns_on_firth_tuning() {
    let report = strategy_from(&[
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "--output",
        "out",
        "--binary-correction",
        "none",
        "--firth-sparse-mac-threshold",
        "50",
    ]);
    assert!(!report.strategy.firth_fallback_enabled);
    assert_eq!(
        report.strategy.correction,
        "none (--binary-correction none)"
    );
    assert_eq!(
        report.strategy.inert_parameters,
        vec!["--firth-sparse-mac-threshold".to_string()]
    );
}

#[test]
fn zero_firth_threshold_is_rejected_with_the_replacement_flag() {
    for value in ["0", "-0.1", "1.5"] {
        let flag = format!("--firth-threshold={value}");
        let error = GwasTestCli::try_parse_from([
            "gwas",
            "--genetic-data",
            "g.roar",
            "--phenotype-data",
            "p.parquet",
            "--output",
            "out",
            &flag,
        ])
        .err()
        .expect("out-of-range --firth-threshold must not parse")
        .to_string();
        assert!(
            error.contains("use --binary-correction none or spa to run without Firth"),
            "{value}: {error}"
        );
    }
}

#[test]
fn resolve_compaction_workers_caps_default_at_sixteen() {
    assert_eq!(resolve_compaction_workers(8, None), 8);
    assert_eq!(resolve_compaction_workers(16, None), 16);
    assert_eq!(
        resolve_compaction_workers(64, None),
        DEFAULT_COMPACTION_WORKER_CAP
    );
}

#[test]
fn resolve_compaction_workers_override_bypasses_cap() {
    assert_eq!(resolve_compaction_workers(8, Some(32)), 32);
    assert_eq!(resolve_compaction_workers(64, Some(48)), 48);
}

#[test]
fn resolve_compaction_workers_clamps_zero_to_one() {
    assert_eq!(resolve_compaction_workers(0, None), 1);
    assert_eq!(resolve_compaction_workers(8, Some(0)), 1);
}

#[test]
fn gwas_maps_default_and_overridden_firth_sparse_mac_threshold() {
    for (extra, expected) in [
        (&[][..], 50),
        (&["--firth-sparse-mac-threshold", "37"][..], 37),
    ] {
        let parsed = gwas_with_filters(extra);
        assert_eq!(parsed.firth_sparse_mac_threshold, expected, "{extra:?}");
        assert_eq!(parsed.phenotype_slicing, empiroar_gwas::run::PhenotypeSlicing::OnePass);
    }
}

#[test]
fn gwas_rejects_zero_phenotype_batch_size() {
    let err = gwas_config_from_args(
        GwasTestCli::try_parse_from([
            "gwas",
            "--genetic-data",
            "genetic.roar",
            "--phenotype-data",
            "phenotypes.parquet",
            "-o",
            "out",
            "--phenotype-batch-size",
            "0",
        ])
        .expect("clap accepts the token")
        .g,
        &Sourced::new(1, Source::Explicit),
    )
    .expect_err("zero batch size");
    assert!(
        err.to_string()
            .contains("--phenotype-batch-size must be >= 1"),
        "unexpected error: {err}"
    );
}

const GWAS_BASE_ARGV: [&str; 7] = [
    "gwas",
    "--genetic-data",
    "genetic.roar",
    "--phenotype-data",
    "phenotypes.parquet",
    "-o",
    "out",
];

fn gwas_argv<'a>(extra: &[&'a str]) -> Vec<&'a str> {
    GWAS_BASE_ARGV.iter().copied().chain(extra.iter().copied()).collect()
}

#[test]
fn gwas_memory_budget_conflicts_with_phenotype_batch_size() {
    let Err(error) = GwasTestCli::try_parse_from(gwas_argv(&[
        "--memory-budget",
        "64",
        "--phenotype-batch-size",
        "8",
    ])) else {
        panic!("clap accepted both --memory-budget and --phenotype-batch-size");
    };
    assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
}

#[test]
fn gwas_slice_flags_map_to_one_slicing_and_default_to_one_pass() {
    let config = |extra: &[&str]| {
        gwas_config_from_args(
            GwasTestCli::try_parse_from(gwas_argv(extra)).expect("parse").g,
            &Sourced::new(1, Source::Explicit),
        )
        .expect("config")
    };
    assert_eq!(config(&[]).phenotype_slicing, empiroar_gwas::run::PhenotypeSlicing::OnePass);
    assert_eq!(
        config(&["--phenotype-batch-size", "8"]).phenotype_slicing,
        empiroar_gwas::run::PhenotypeSlicing::Width(std::num::NonZeroUsize::new(8).expect("non-zero"))
    );
    for (spelling, canonical) in [
        ("48", "48GiB"),
        ("48G", "48GiB"),
        ("48GiB", "48GiB"),
        ("12.5", "12.5GiB"),
        ("auto", "auto"),
    ] {
        let empiroar_gwas::run::PhenotypeSlicing::Budget(budget) =
            config(&["--memory-budget", spelling]).phenotype_slicing
        else {
            panic!("{spelling} is not a budget");
        };
        assert_eq!(budget.to_string(), canonical, "{spelling}");
    }
}

/// The conversion CLI and Python dispatch share refuses a width with a
/// budget; clap refuses the pair only on the CLI.
#[test]
fn gwas_config_from_args_refuses_a_width_with_a_budget() {
    let mut args =
        crate::cli::args::GwasArgs::with_required_paths("genetic.roar", "phenotypes.parquet", "out");
    args.phenotype_batch_size = Some(8);
    args.memory_budget = Some("48".parse().expect("budget"));
    args.phenotype_list = Some("/nonexistent/phenotypes.txt".to_string());
    let error = gwas_config_from_args(args, &Sourced::new(1, Source::Explicit))
        .expect_err("refused");
    assert!(
        error.to_string().contains("exclusive"),
        "the conflict wins over the unread phenotype list: {error}"
    );
}

#[test]
fn gwas_memory_budget_refuses_a_bad_value_at_parse() {
    for bad in ["lots", "0", "48GB", "1e3", "+48", ".5", "48."] {
        let Err(error) = GwasTestCli::try_parse_from(gwas_argv(&["--memory-budget", bad])) else {
            panic!("clap accepted --memory-budget {bad}");
        };
        assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation, "{bad}");
        let message = error.to_string();
        assert!(message.contains("positive size in GiB"), "{message}");
        assert_eq!(message.matches("--memory-budget").count(), 1, "{message}");
    }
}

#[test]
fn gwas_parameter_report_records_a_file_list_as_source_and_count() {
    let ids = (0..8)
        .map(|index| format!("chr9:{index}:A:T"))
        .collect::<Vec<_>>()
        .join("\n");
    let path = std::env::temp_dir().join(format!(
        "empiroar_variant_list_report_{}.txt",
        std::process::id()
    ));
    std::fs::write(&path, ids).expect("write variant list");
    let path = path.to_str().unwrap();
    let argv = [
        "gwas",
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "-o",
        "out",
        "--variant-list",
        path,
    ];
    let parsed = GwasTestCli::try_parse_from(argv).expect("parse");
    let matches = GwasTestCli::command()
        .try_get_matches_from(argv)
        .expect("matches");
    let mut args = parsed.g;
    args.set_occurrences(&matches, false);
    let config = gwas_config_from_args(args.clone(), &resolved(1)).expect("config");
    assert_eq!(config.variant_list.as_deref(), Some(path));
    assert!(config.regional_analyses.is_empty());
    let report = crate::cli::gwas_parameter_report(&args, &resolved(1)).expect("report");
    let entry = report
        .entries()
        .iter()
        .find(|entry| entry.name() == "variant_list")
        .expect("variant_list");
    assert_eq!(entry.value()["source"], serde_json::json!(path));
    assert_eq!(entry.value()["count"], serde_json::json!(8));
    let rendered = format!("{}{}", report.to_json(), report.format_banner("gwas", None));
    assert!(!rendered.contains("chr9:3:A:T"));
    let _ = std::fs::remove_file(path);
}

#[test]
fn gwas_parameter_report_records_an_interval_only_file_as_source_and_zero_count() {
    let interval = "chr1:1000-2000";
    let path = std::env::temp_dir().join(format!(
        "empiroar_variant_list_intervals_{}.txt",
        std::process::id()
    ));
    std::fs::write(&path, format!("{interval}\n")).expect("write interval list");
    let path = path.to_str().unwrap();
    let argv = [
        "gwas",
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "-o",
        "out",
        "--variant-list",
        path,
    ];
    let parsed = GwasTestCli::try_parse_from(argv).expect("parse");
    let matches = GwasTestCli::command()
        .try_get_matches_from(argv)
        .expect("matches");
    let mut args = parsed.g;
    args.set_occurrences(&matches, false);
    let config = gwas_config_from_args(args.clone(), &resolved(1)).expect("config");
    assert_eq!(config.variant_list.as_deref(), Some(path));
    assert!(
        config.regional_analyses.is_empty(),
        "intervals are split in prepare, not stored by the CLI"
    );
    let report = crate::cli::gwas_parameter_report(&args, &resolved(1)).expect("report");
    let entry = report
        .entries()
        .iter()
        .find(|entry| entry.name() == "variant_list")
        .expect("variant_list");
    assert_eq!(entry.value()["source"], serde_json::json!(path));
    assert_eq!(entry.value()["count"], serde_json::json!(0));
    assert!(entry.value().as_array().is_none());
    let rendered = format!("{}{}", report.to_json(), report.format_banner("gwas", None));
    assert!(
        !rendered.contains(interval),
        "interval token landed in the report as an id"
    );
    let _ = std::fs::remove_file(path);
}

#[test]
fn gwas_parameter_report_records_an_inline_list_as_inline() {
    let raw = "chr7:1:A:T,chr7:2:G:C,chr7:3:C:A,chr7:4:T:G,chr7:5:A:C,chr7:6:G:T";
    let argv = [
        "gwas",
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "-o",
        "out",
        "--variant-list",
        raw,
    ];
    let parsed = GwasTestCli::try_parse_from(argv).expect("parse");
    let matches = GwasTestCli::command()
        .try_get_matches_from(argv)
        .expect("matches");
    let mut args = parsed.g;
    args.set_occurrences(&matches, false);
    let config = gwas_config_from_args(args.clone(), &resolved(1)).expect("config");
    assert_eq!(config.variant_list.as_deref(), Some(raw));
    let report = crate::cli::gwas_parameter_report(&args, &resolved(1)).expect("report");
    let entry = report
        .entries()
        .iter()
        .find(|entry| entry.name() == "variant_list")
        .expect("variant_list");
    assert_eq!(entry.value()["source"], serde_json::json!("inline"));
    assert_eq!(entry.value()["count"], serde_json::json!(6));
    assert!(entry.value().as_array().is_none());
    let rendered = format!("{}{}", report.to_json(), report.format_banner("gwas", None));
    assert!(
        !rendered.contains(raw),
        "inline ids landed in the report or banner"
    );
    assert!(!rendered.contains("chr7:3:C:A"));
}

#[test]
fn gwas_parameter_report_records_a_path_shaped_inline_list_as_inline() {
    let dir = std::env::temp_dir().join(format!("empiroar_ids_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("directory");
    let raw = format!(
        "{}/missing.txt,chr5:1:A:T,chr5:2:G:C",
        dir.to_str().expect("utf8")
    );
    let argv = [
        "gwas",
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "-o",
        "out",
        "--variant-list",
        raw.as_str(),
    ];
    let parsed = GwasTestCli::try_parse_from(argv).expect("parse");
    let matches = GwasTestCli::command()
        .try_get_matches_from(argv)
        .expect("matches");
    let mut args = parsed.g;
    args.set_occurrences(&matches, false);
    let config = gwas_config_from_args(args.clone(), &resolved(1)).expect("config");
    assert_eq!(config.variant_list.as_deref(), Some(raw.as_str()));
    let report = crate::cli::gwas_parameter_report(&args, &resolved(1)).expect("report");
    let rendered = format!("{}{}", report.to_json(), report.format_banner("gwas", None));
    assert!(
        !rendered.contains(&raw),
        "path-shaped inline list landed in the report or banner"
    );
    assert!(rendered.contains("inline"), "{rendered}");
    assert!(!rendered.contains("chr5:1:A:T"));
    assert!(!rendered.contains("chr5:2:G:C"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gwas_parameter_report_records_an_inline_filter_override_as_inline() {
    let raw = "chr6:1:A:T,chr6:2:G:C,chr6:3:C:A";
    let argv = [
        "gwas",
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "-o",
        "out",
        "--variant-list-override",
        &format!("pop1={raw}"),
    ];
    let parsed = GwasTestCli::try_parse_from(argv).expect("parse");
    let matches = GwasTestCli::command()
        .try_get_matches_from(argv)
        .expect("matches");
    let mut args = parsed.g;
    args.set_occurrences(&matches, false);
    let report = crate::cli::gwas_parameter_report(&args, &resolved(1)).expect("report");
    let rendered = format!("{}{}", report.to_json(), report.format_banner("gwas", None));
    assert!(
        !rendered.contains(raw),
        "override ids landed in the report or banner"
    );
    assert!(rendered.contains("inline"), "{rendered}");
    assert_eq!(
        report
            .entries()
            .iter()
            .find(|entry| entry.name() == "variant_list_override")
            .expect("override")
            .value()["pop1"],
        serde_json::json!("inline")
    );
}

#[test]
fn parse_gwas_config_accepts_inline_variant_list_ids() {
    let parsed = gwas_config(&[
        "--genetic-data",
        "genetic.roar",
        "--phenotype-data",
        "phenotypes.parquet",
        "-o",
        "out",
        "--variant-list",
        "chr1:1:A:T,chr1:2:G:C",
    ]);
    assert_eq!(
        parsed.variant_list.as_deref(),
        Some("chr1:1:A:T,chr1:2:G:C")
    );
    assert!(parsed.regional_analyses.is_empty());
}

#[test]
fn parse_gwas_config_accepts_inline_variant_list_intervals() {
    let parsed = gwas_config(&[
        "--genetic-data",
        "genetic.roar",
        "--phenotype-data",
        "phenotypes.parquet",
        "-o",
        "out",
        "--variant-list",
        "chr1:10-20,2:30-40",
    ]);
    assert_eq!(parsed.variant_list.as_deref(), Some("chr1:10-20,2:30-40"));
    assert!(
        parsed.regional_analyses.is_empty(),
        "the CLI stores the source; prepare splits intervals"
    );
    let intervals = empiroar_identity::variant_utils::SampleSetAllowlists::new(&[], &[], None)
        .load_selection(
            "chr1:10-20,2:30-40",
            &empiroar_identity::variant_source::SampleSetBinding::Cohort,
            "--variant-list",
        )
        .expect("intervals still parse")
        .regional_intervals;
    assert_eq!(
        intervals,
        vec![
            RegionalInterval {
                chromosome: "chr1".to_string(),
                start_pos: 10,
                end_pos: 20,
            },
            RegionalInterval {
                chromosome: "chr2".to_string(),
                start_pos: 30,
                end_pos: 40,
            },
        ]
    );
}

#[test]
fn parse_gwas_config_accepts_mixed_variant_ids_and_intervals() {
    let parsed = gwas_config(&[
        "--genetic-data",
        "genetic.roar",
        "--phenotype-data",
        "phenotypes.parquet",
        "-o",
        "out",
        "--variant-list",
        "chr1:1:A:T,chr1:100-200",
    ]);
    assert_eq!(
        parsed.variant_list.as_deref(),
        Some("chr1:1:A:T,chr1:100-200")
    );
    let selection = empiroar_identity::variant_utils::SampleSetAllowlists::new(&[], &[], None)
        .load_selection(
            "chr1:1:A:T,chr1:100-200",
            &empiroar_identity::variant_source::SampleSetBinding::Cohort,
            "--variant-list",
        )
        .expect("mixed list still splits");
    assert!(selection
        .allowlist
        .as_ref()
        .is_some_and(|ids| ids.contains("chr1:1:A:T") && ids.len() == 1));
    assert_eq!(
        selection.regional_intervals,
        vec![RegionalInterval {
            chromosome: "chr1".to_string(),
            start_pos: 100,
            end_pos: 200,
        }]
    );
}

#[test]
fn parse_gwas_config_rejects_missing_variant_list_path_like_value() {
    let err = gwas_config_from_args(
        GwasTestCli::try_parse_from([
            "gwas",
            "--genetic-data",
            "g.roar",
            "--phenotype-data",
            "p.parquet",
            "-o",
            "out",
            "--variant-list",
            "missing_variants.txt",
        ])
        .expect("clap should accept argv")
        .g,
        &resolved(2),
    )
    .expect_err("path-like missing variant-list should fail");
    assert!(err.to_string().contains("does not exist"));
}
