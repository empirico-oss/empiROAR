#[test]
fn retired_loco_flag_exits_before_writing_a_metadata_sidecar() {
    let dir = tempfile::tempdir().expect("tempdir");
    let output = dir.path().to_str().expect("utf8 tempdir");
    let code = crate::cli::run_from_argv([
        "empiroar",
        "gwas",
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "--output",
        output,
        "--loco-offsets",
        "offsets.txt",
    ]);
    assert_eq!(code, 2);
    assert!(
        !dir.path().join("metadata").exists(),
        "a retired LOCO flag must not write a metadata sidecar"
    );
}

#[test]
fn gwas_maps_default_disabled_and_overridden_effective_mac_bounds() {
    let default = gwas_with_filters(&[]);
    assert_eq!(default.min_effective_mac_filter, Some(1));
    assert_eq!(default.max_effective_mac_filter, None);
    assert_eq!(
        default.fet_max_mac,
        empiroar_gwas::run::defaults::GWAS_FET_MAX_MAC
    );
    assert_eq!(
        default.fet_max_emcc,
        empiroar_gwas::run::defaults::GWAS_FET_MAX_EMCC
    );
    assert!(default.runs_firth());
    assert!(!default.runs_spa());
    assert!((default.firth_threshold - 0.05).abs() < f64::EPSILON);

    for (extra, min, max) in [
        (&["--min-effective-mac-filter", "0"][..], None, None),
        (
            &["--min-effective-mac-filter", "12", "--max-effective-mac-filter", "400"][..],
            Some(12),
            Some(400),
        ),
    ] {
        let config = gwas_with_filters(extra);
        assert_eq!(
            (config.min_effective_mac_filter, config.max_effective_mac_filter),
            (min, max),
            "{extra:?}"
        );
    }
}

/// An omitted `--common-carrier-threshold` is the live writer default.
#[test]
fn gwas_config_defaults_common_carrier_threshold_to_one_thousand() {
    let argv = [
        "gwas",
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "-o",
        "out",
    ];
    let parsed = GwasTestCli::try_parse_from(argv).expect("parse");
    assert_eq!(parsed.g.common_carrier_threshold, 1000);
    assert_eq!(gwas_config(&argv[1..]).common_carrier_threshold, 1000);
}

/// Every clap field on `GwasArgs` is a report name or an allowlist entry.
///
/// Lives here because `empiroar-gwas` cannot depend on the CLI crate.
/// Adding a clap field without a report entry fails. A report name that
/// is not a clap field fails unless it is in `DOCUMENTED_NON_CLAP`.
#[test]
fn gwas_clap_fields_have_a_report_entry_or_an_allowlist_entry() {
    use std::collections::BTreeSet;

    use clap::CommandFactory;

    let config = gwas_config(&[
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "-o",
        "out",
    ]);
    let report = empiroar_gwas::parameter_report::parameter_report(
        &config,
        &BTreeSet::new(),
        empiroar_runtime::parameter_report::ParameterSource::Cli,
        false,
        false,
        None,
        None,
    )
    .expect("report");
    // Clap id -> report name, when they differ.
    let renamed = [
        ("genetic_data", "genetic_data_path"),
        ("phenotype_data", "phenotype_data_path"),
        ("covariate_data", "covariate_data_path"),
        ("output", "output_path"),
        ("fet_min_cell_count", "min_cell_count_threshold"),
        ("covariates", "covariate_list"),
        ("target_chromosomes", "chromosomes"),
        (
            "consistent_test_type_mcc",
            "consistent_test_type_mcc_threshold",
        ),
        (
            "consistent_test_type_mac",
            "consistent_test_type_mac_threshold",
        ),
        ("output_schema", "output_columns"),
        ("min_case_count_override", "min_case_count_overrides"),
        ("min_control_count_override", "min_control_count_overrides"),
        ("threads", "num_threads"),
        ("phenotypes", "phenotype_list"),
    ];
    let documented: Vec<_> = empiroar_gwas::DOCUMENTED_NON_CLAP
        .iter()
        .copied()
        .chain(["spa_enabled"])
        .collect();
    assert_alignment(
        &GwasTestCli::command(),
        &report,
        &renamed,
        empiroar_gwas::parameter_report::REPORT_ALLOWLIST,
        &documented,
        "GwasArgs",
    );
}

#[test]
fn gwas_no_flag_argv_marks_required_inputs_explicit_and_a_passed_default_explicit() {
    use clap::CommandFactory;
    use empiroar_runtime::parameter_report::{ParameterKind, ParameterOrigin};

    let argv = [
        "gwas",
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "--output",
        "out",
        "--firth-threshold",
        "0.05",
    ];
    let parsed = GwasTestCli::try_parse_from(argv).expect("parse");
    let matches = GwasTestCli::command()
        .try_get_matches_from(argv)
        .expect("matches");
    let mut args = parsed.g;
    args.set_occurrences(&matches, false);
    let config = gwas_config_from_args(args.clone(), &resolved(1)).expect("config");
    let report = empiroar_gwas::parameter_report::parameter_report(
        &config,
        &args.occurrences,
        empiroar_runtime::parameter_report::ParameterSource::Cli,
        args.threads_explicit,
        args.output_schema_allow_partial,
        None,
        None,
    )
    .expect("report");

    for name in ["genetic_data_path", "phenotype_data_path", "output_path"] {
        let entry = report
            .entries()
            .iter()
            .find(|entry| entry.name() == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(entry.kind(), ParameterKind::Input);
        assert_eq!(entry.origin(), ParameterOrigin::Explicit, "{name}");
        assert_eq!(
            entry.source(),
            Some(empiroar_runtime::parameter_report::ParameterSource::Cli)
        );
    }
    let firth = report
        .entries()
        .iter()
        .find(|entry| entry.name() == "firth_threshold")
        .expect("firth");
    assert_eq!(firth.origin(), ParameterOrigin::Explicit);
    assert_eq!(firth.value(), &serde_json::json!(0.05));
    let block = report
        .entries()
        .iter()
        .find(|entry| entry.name() == "block_size")
        .expect("block");
    assert_eq!(block.origin(), ParameterOrigin::Default);
    let derived = report
        .entries()
        .iter()
        .find(|entry| entry.name() == "consistent_test_type_p_threshold")
        .expect("p threshold");
    assert_eq!(derived.origin(), ParameterOrigin::Derived);
    assert!(report
        .to_json()
        .as_array()
        .expect("array")
        .iter()
        .any(|entry| { entry["name"] == "firth_threshold" && entry["origin"] == "explicit" }));
}

/// Every clap field on `GwasConditionalArgs` is a report name or an
/// allowlist entry. Flattened GWAS ids are included.
#[test]
fn gwas_conditional_clap_fields_have_a_report_entry_or_an_allowlist_entry() {
    use clap::CommandFactory;

    use crate::cli::args::GwasConditionalArgs;
    use crate::cli::commands::gwas_conditional_config_from_args;

    #[derive(Parser)]
    struct ConditionalTestCli {
        #[command(flatten)]
        a: GwasConditionalArgs,
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let samples = dir.path().join("samples.txt");
    std::fs::write(&samples, "s1\n").expect("samples");
    let argv = [
        "gwas-conditional",
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "--phenotypes",
        "bmi",
        "--sample-set",
        &format!("eur={}", samples.display()),
        "--region",
        "chr1:1-1000",
        "--output",
        "out",
        "--p-stop-threshold",
        "5e-8",
    ];
    let parsed = ConditionalTestCli::try_parse_from(argv).expect("parse");
    let matches = ConditionalTestCli::command()
        .try_get_matches_from(argv)
        .expect("matches");
    let mut args = parsed.a;
    args.set_occurrences(&matches, false);
    let config = gwas_conditional_config_from_args(args.clone(), &resolved(1)).expect("config");
    let report = empiroar_gwas::conditional_parameter_report(
        &config,
        &args.occurrences,
        empiroar_runtime::parameter_report::ParameterSource::Cli,
        args.threads_explicit,
        args.gwas.output_schema_allow_partial,
        None,
    )
    .expect("report");
    let renamed = [
        ("genetic_data", "genetic_data_path"),
        ("phenotype_data", "phenotype_data_path"),
        ("covariate_data", "covariate_data_path"),
        ("output", "output_path"),
        ("fet_min_cell_count", "min_cell_count_threshold"),
        ("covariates", "covariate_list"),
        ("target_chromosomes", "chromosomes"),
        (
            "consistent_test_type_mcc",
            "consistent_test_type_mcc_threshold",
        ),
        (
            "consistent_test_type_mac",
            "consistent_test_type_mac_threshold",
        ),
        ("output_schema", "output_columns"),
        ("min_case_count_override", "min_case_count_overrides"),
        ("min_control_count_override", "min_control_count_overrides"),
        ("threads", "num_threads"),
        ("phenotypes", "phenotype_list"),
        ("region", "regions"),
        ("anchor_variant", "anchor_variants"),
        ("locus_strategy", "strategy"),
    ];
    assert_alignment(
        &ConditionalTestCli::command(),
        &report,
        &renamed,
        empiroar_gwas::CONDITIONAL_REPORT_ALLOWLIST,
        empiroar_gwas::CONDITIONAL_DOCUMENTED_NON_CLAP,
        "GwasConditionalArgs",
    );
    let stop = report
        .entries()
        .iter()
        .find(|entry| entry.name() == "p_stop_threshold")
        .expect("p_stop_threshold");
    assert_eq!(
        stop.origin(),
        empiroar_runtime::parameter_report::ParameterOrigin::Explicit
    );
    assert_eq!(
        stop.source(),
        Some(empiroar_runtime::parameter_report::ParameterSource::Cli)
    );
    let payload = empiroar_gwas::gwas_conditional_analysis_json(&config);
    let parameters = payload["parameters"].as_object().expect("parameters");
    for (name, value) in parameters {
        let entry = report
            .entries()
            .iter()
            .find(|entry| entry.name() == name)
            .unwrap_or_else(|| panic!("missing sidecar parameter {name}"));
        assert_eq!(entry.value(), value, "{name}");
    }
}

#[test]
fn gwas_conditional_loci_clap_fields_have_a_report_entry_or_an_allowlist_entry() {
    use clap::CommandFactory;

    use crate::cli::args::GwasConditionalLociArgs;
    use crate::cli::commands::gwas_conditional_loci_config_from_args;

    #[derive(Parser)]
    struct LociTestCli {
        #[command(flatten)]
        a: GwasConditionalLociArgs,
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let samples = dir.path().join("samples.txt");
    std::fs::write(&samples, "s1\n").expect("samples");
    let argv = [
        "gwas-conditional-loci",
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "--phenotypes",
        "bmi",
        "--sample-set",
        &format!("eur={}", samples.display()),
        "--gwas-output",
        "gwas_out",
        "--output",
        "out",
        "--buffer-bp",
        "500000",
    ];
    let parsed = LociTestCli::try_parse_from(argv).expect("parse");
    let matches = LociTestCli::command()
        .try_get_matches_from(argv)
        .expect("matches");
    let mut args = parsed.a;
    args.set_occurrences(&matches, false);
    let config =
        gwas_conditional_loci_config_from_args(args.clone(), &resolved(1)).expect("config");
    let report = empiroar_gwas::conditional_loci_parameter_report(
        &config,
        &args.occurrences,
        empiroar_runtime::parameter_report::ParameterSource::Cli,
        args.threads_explicit,
        args.gwas.output_schema_allow_partial,
        None,
    )
    .expect("report");
    let renamed = [
        ("genetic_data", "genetic_data_path"),
        ("phenotype_data", "phenotype_data_path"),
        ("covariate_data", "covariate_data_path"),
        ("fet_min_cell_count", "min_cell_count_threshold"),
        ("covariates", "covariate_list"),
        (
            "consistent_test_type_mcc",
            "consistent_test_type_mcc_threshold",
        ),
        (
            "consistent_test_type_mac",
            "consistent_test_type_mac_threshold",
        ),
        ("output_schema", "output_columns"),
        ("min_case_count_override", "min_case_count_overrides"),
        ("min_control_count_override", "min_control_count_overrides"),
        ("threads", "num_threads"),
        ("phenotypes", "phenotype_list"),
        ("locus_strategy", "strategy"),
        ("output", "output_path"),
        ("target_chromosomes", "chromosomes"),
    ];
    assert_alignment(
        &LociTestCli::command(),
        &report,
        &renamed,
        empiroar_gwas::CONDITIONAL_LOCI_REPORT_ALLOWLIST,
        empiroar_gwas::CONDITIONAL_LOCI_DOCUMENTED_NON_CLAP,
        "GwasConditionalLociArgs",
    );
    let buffer = report
        .entries()
        .iter()
        .find(|entry| entry.name() == "buffer_bp")
        .expect("buffer_bp");
    assert_eq!(
        buffer.origin(),
        empiroar_runtime::parameter_report::ParameterOrigin::Explicit
    );
    let parameters = empiroar_gwas::conditional_loci_parameters_json(&config);
    for (name, value) in parameters.as_object().expect("parameters") {
        let entry = report
            .entries()
            .iter()
            .find(|entry| entry.name() == name)
            .unwrap_or_else(|| panic!("missing sidecar parameter {name}"));
        assert_eq!(entry.value(), value, "{name}");
    }
}

#[test]
fn meta_clap_fields_have_a_report_entry_or_an_allowlist_entry() {
    use clap::CommandFactory;

    use crate::cli::args::MetaArgs;
    use crate::cli::commands::meta_config_from_args;

    #[derive(Parser)]
    struct MetaTestCli {
        #[command(flatten)]
        a: MetaArgs,
    }

    let argv = [
        "meta",
        "--gwas-output",
        "gwas_out",
        "--output",
        "out",
        "--min-cohorts",
        "2",
    ];
    let parsed = MetaTestCli::try_parse_from(argv).expect("parse");
    let matches = MetaTestCli::command()
        .try_get_matches_from(argv)
        .expect("matches");
    let mut args = parsed.a;
    args.set_occurrences(&matches, false);
    let config = meta_config_from_args(args.clone(), &resolved(1)).expect("config");
    let report_config = empiroar_gwas::meta::MetaReportConfig {
        gwas_output: config.gwas_output.clone(),
        output: config.output.clone(),
        cohorts: config.cohorts.clone(),
        meta_method: config.method.method_id.to_string(),
        min_cohorts: config.min_cohorts,
        min_cohort_mcc: config.min_cohort_mcc,
        min_mcc: config.cohort_admission.min_mcc(),
        min_mac: config.cohort_admission.min_mac(),
        regression_types: config.regression_types.as_csv(),
        require_all_cohorts: config.require_all_cohorts,
        allow_missing_headline_columns: config.allow_missing_headline_columns,
        compaction_workers: config.compaction_workers,
        target_chromosomes: config.target_chromosomes.clone(),
        phenotypes: config.phenotypes.clone(),
        working_dir: config.working_dir.clone(),
        write_mode: config.write_mode.to_string(),
        resource_profile: args.resource_profile,
        resource_profile_interval: config.resource_profile.interval.as_secs_f64(),
        resource_profile_output_timeseries: config
            .resource_profile
            .output_timeseries_path
            .clone(),
        num_threads: 1,
        replay_groups_in_flight: 1,
        replay_unresolved_cap: 250_000,
        replay_inflight_gets: 16,
        replay_writer_pool: 1,
    };
    let report = empiroar_gwas::meta::meta_parameter_report(
        &report_config,
        &args.occurrences,
        empiroar_runtime::parameter_report::ParameterSource::Cli,
        args.threads_explicit,
    )
    .expect("report");
    let renamed = [
        ("meta_method", "aggregator"),
        ("phenotype_list", "phenotypes"),
        ("threads", "num_threads"),
    ];
    assert_alignment(
        &MetaTestCli::command(),
        &report,
        &renamed,
        empiroar_gwas::meta::META_REPORT_ALLOWLIST,
        empiroar_gwas::meta::META_DOCUMENTED_NON_CLAP,
        "MetaArgs",
    );
    let min = report
        .entries()
        .iter()
        .find(|entry| entry.name() == "min_cohorts")
        .expect("min_cohorts");
    assert_eq!(
        min.origin(),
        empiroar_runtime::parameter_report::ParameterOrigin::Explicit
    );
    assert_eq!(
        min.source(),
        Some(empiroar_runtime::parameter_report::ParameterSource::Cli)
    );
    // Sidecar parameter values. `cohorts` is the requested filter here
    // and the resolved list on a finished sidecar, so it is not compared.
    assert_eq!(
        report
            .entries()
            .iter()
            .find(|entry| entry.name() == "aggregator")
            .expect("aggregator")
            .value(),
        &serde_json::json!(config.method.method_id)
    );
    assert_eq!(min.value(), &serde_json::json!(config.min_cohorts));
    assert_eq!(
        report
            .entries()
            .iter()
            .find(|entry| entry.name() == "require_all_cohorts")
            .expect("require_all")
            .value(),
        &serde_json::json!(config.require_all_cohorts)
    );
    assert_eq!(
        report
            .entries()
            .iter()
            .find(|entry| entry.name() == "gwas_output")
            .expect("gwas_output")
            .value(),
        &serde_json::json!(config.gwas_output)
    );
    assert_eq!(
        report
            .entries()
            .iter()
            .find(|entry| entry.name() == "output")
            .expect("output")
            .value(),
        &serde_json::json!(config.output)
    );
}

#[test]
fn meta_explicit_zero_compaction_workers_is_stored_as_one() {
    use clap::CommandFactory;

    use crate::cli::args::MetaArgs;
    use crate::cli::commands::meta_config_from_args;

    #[derive(Parser)]
    struct MetaTestCli {
        #[command(flatten)]
        a: MetaArgs,
    }

    let argv = [
        "meta",
        "--gwas-output",
        "gwas_out",
        "--output",
        "out",
        "--compaction-workers",
        "0",
    ];
    let parsed = MetaTestCli::try_parse_from(argv).expect("parse");
    let matches = MetaTestCli::command()
        .try_get_matches_from(argv)
        .expect("matches");
    let mut args = parsed.a;
    args.set_occurrences(&matches, false);
    let config = meta_config_from_args(args.clone(), &resolved(1)).expect("config");
    assert_eq!(config.compaction_workers, 1);
    let report_config = empiroar_gwas::meta::MetaReportConfig {
        gwas_output: config.gwas_output.clone(),
        output: config.output.clone(),
        cohorts: config.cohorts.clone(),
        meta_method: config.method.method_id.to_string(),
        min_cohorts: config.min_cohorts,
        min_cohort_mcc: config.min_cohort_mcc,
        min_mcc: config.cohort_admission.min_mcc(),
        min_mac: config.cohort_admission.min_mac(),
        regression_types: config.regression_types.as_csv(),
        require_all_cohorts: config.require_all_cohorts,
        allow_missing_headline_columns: config.allow_missing_headline_columns,
        compaction_workers: config.compaction_workers,
        target_chromosomes: config.target_chromosomes.clone(),
        phenotypes: config.phenotypes.clone(),
        working_dir: config.working_dir.clone(),
        write_mode: config.write_mode.to_string(),
        resource_profile: args.resource_profile,
        resource_profile_interval: config.resource_profile.interval.as_secs_f64(),
        resource_profile_output_timeseries: config
            .resource_profile
            .output_timeseries_path
            .clone(),
        num_threads: 1,
        replay_groups_in_flight: 1,
        replay_unresolved_cap: 250_000,
        replay_inflight_gets: 16,
        replay_writer_pool: 1,
    };
    let report = empiroar_gwas::meta::meta_parameter_report(
        &report_config,
        &args.occurrences,
        empiroar_runtime::parameter_report::ParameterSource::Cli,
        args.threads_explicit,
    )
    .expect("report");
    let workers = report
        .entries()
        .iter()
        .find(|entry| entry.name() == "compaction_workers")
        .expect("compaction_workers");
    assert_eq!(
        workers.origin(),
        empiroar_runtime::parameter_report::ParameterOrigin::Explicit
    );
    assert_eq!(workers.value(), &serde_json::json!(1));
}
