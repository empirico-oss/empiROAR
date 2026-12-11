#[test]
fn each_binary_correction_runs_exactly_the_corrections_it_names() {
    for (choice, firth, spa) in [
        ("firth", true, false),
        ("spa", false, true),
        ("none", false, false),
    ] {
        let config = gwas_config_with(&[
            "--binary-correction",
            choice,
            "--covariate-data",
            "c.parquet",
        ]);
        assert_eq!(config.binary_correction.as_str(), choice);
        assert_eq!(config.runs_firth(), firth, "{choice}");
        assert_eq!(config.runs_spa(), spa, "{choice}");
    }
}

#[test]
fn omitted_binary_correction_runs_firth_only() {
    let config = gwas_config_with(&[]);
    assert_eq!(
        config.binary_correction,
        empiroar_gwas::binary_correction::BinaryCorrection::Firth
    );
    assert!(config.runs_firth());
    assert!(!config.runs_spa());
}

#[test]
fn python_binary_correction_is_read_as_stored_whatever_the_occurrence_set() {
    let mut args = GwasArgs::with_required_paths("g.roar", "p.parquet", "out");
    args.covariate_data = Some("c.parquet".into());
    args.binary_correction = crate::cli::args::BinaryCorrection::Spa;
    args.firth_threshold = 0.05;
    args.from_python = true;
    // A `to_dict()` rebuild marks every field explicit. That must not
    // change which corrections run.
    args.occurrences.insert("firth_threshold".into());
    args.occurrences.insert("binary_correction".into());
    let cfg = gwas_config_from_args(args, &resolved(2)).expect("python config");
    assert!(cfg.runs_spa());
    assert!(!cfg.runs_firth());
}

#[test]
fn removed_correction_flags_do_not_parse() {
    for removed in [
        &["--spa"][..],
        &["--firth"],
        &["--no-firth"],
        &["--firth", "0.05"],
    ] {
        let err = GwasTestCli::try_parse_from(
            std::iter::once("gwas")
                .chain(GWAS_REQUIRED)
                .chain(removed.iter().copied()),
        )
        .err()
        .unwrap_or_else(|| panic!("{removed:?} must not parse"));
        assert!(
            err.to_string().contains("unexpected argument"),
            "{removed:?}: {err}"
        );
    }
}

#[test]
fn unknown_binary_correction_lists_the_choices() {
    for bad in ["spa+firth", "spa-firth"] {
        let err = GwasTestCli::try_parse_from(
            std::iter::once("gwas")
                .chain(GWAS_REQUIRED)
                .chain(["--binary-correction", bad]),
        )
        .err()
        .unwrap_or_else(|| panic!("{bad} must not parse"));
        let message = err.to_string();
        let possible = message
            .lines()
            .find(|line| line.contains("possible values"))
            .unwrap_or_else(|| panic!("{bad} listed no choices: {message}"));
        for choice in ["firth", "spa", "none"] {
            assert!(possible.contains(choice), "{bad}: {possible}");
        }
        assert!(
            !possible.contains("spa-firth"),
            "{bad} must not be offered as a choice: {possible}"
        );
    }
}

#[test]
fn spa_choices_require_covariate_data_or_variant_covariates() {
    for trait_type in [&[][..], &["--trait-type", "binary"]] {
        let message =
            gwas_config_error(&[&["--binary-correction", "spa"][..], trait_type].concat());
        assert!(
            message.contains(
                "--binary-correction spa requires covariates (--covariate-data or --variant-covariates)"
            ),
            "{message}"
        );
    }
}

#[test]
fn gwas_config_rejects_invalid_trait_type_before_spa_covariate_check() {
    let mut args = GwasTestCli::try_parse_from(
        std::iter::once("gwas")
            .chain(GWAS_REQUIRED)
            .chain(["--binary-correction", "spa"]),
    )
    .expect("gwas clap")
    .g;
    args.trait_type = Some("nonsense".into());
    let message = gwas_config_from_args(args, &resolved(2))
        .expect_err("config must be refused")
        .to_string();
    assert!(
        message.contains("Invalid trait type 'nonsense'"),
        "{message}"
    );
    assert!(
        !message.contains("--covariate-data"),
        "invalid trait type must not be reported as a missing covariate file: {message}"
    );
}

#[test]
fn conditional_modes_refuse_fixed_variant_covariates() {
    use crate::cli::args::GwasConditionalArgs;
    use crate::cli::commands::gwas_conditional_config_from_args;

    #[derive(Parser)]
    struct ConditionalTestCli {
        #[command(flatten)]
        a: GwasConditionalArgs,
    }

    for correction in [
        &["--binary-correction", "firth"][..],
        &["--binary-correction", "spa"],
    ] {
        let parsed = ConditionalTestCli::try_parse_from(
            [
                &[
                    "gwas-conditional",
                    "--genetic-data",
                    "g.roar",
                    "--phenotype-data",
                    "p.parquet",
                    "--covariate-data",
                    "c.parquet",
                    "--phenotypes",
                    "bmi",
                    "--region",
                    "chr1:1-1000",
                    "--output",
                    "out",
                    "--variant-covariates",
                    "chr1:100:A:T",
                ][..],
                correction,
            ]
            .concat(),
        )
        .expect("parse");
        let err = gwas_conditional_config_from_args(parsed.a, &resolved(1))
            .expect_err("fixed covariates would be dropped");
        assert!(
            err.to_string()
                .contains("--variant-covariates is not supported by gwas-conditional"),
            "{err}"
        );
    }
}

#[test]
fn blank_variant_covariates_do_not_satisfy_spa() {
    let message =
        gwas_config_error(&["--binary-correction", "spa", "--variant-covariates", " , "]);
    assert!(message.contains("--variant-covariates"), "{message}");
}

#[test]
fn covariates_without_covariate_data_do_not_satisfy_spa() {
    let message = gwas_config_error(&["--binary-correction", "spa", "--covariates", "PC1"]);
    assert!(message.contains("--covariate-data"), "{message}");
}

#[test]
fn quantitative_trait_runs_neither_correction_and_reports_the_choice_inert() {
    let argv = ["--trait-type", "quantitative", "--binary-correction", "spa"];
    let config = gwas_config_with(&argv);
    assert!(!config.runs_spa());
    assert!(!config.runs_firth());

    let report = strategy_from(&[&GWAS_REQUIRED[..], &argv[..]].concat());
    assert_eq!(
        report.strategy.inert_parameters,
        vec!["--binary-correction".to_string()]
    );
}

#[test]
fn gwas_maps_the_shared_case_and_control_count_gate() {
    use empiroar_core::phenotype::BinaryCountGateSide::{Both, Case, Control};

    let unset = gwas_with_filters(&[]).case_count_gate;
    assert_eq!(unset, CaseCountGate::off());
    assert!(!unset.is_active());

    let parsed = gwas_with_filters(&["--trait-type", "quantitative"]);
    assert_eq!(parsed.trait_type.as_deref(), Some("quantitative"));
    assert!(!parsed.case_count_gate.is_active());

    for (flag, override_flag, side) in [
        ("--min-case-count", "--min-case-count-override", Case),
        ("--min-control-count", "--min-control-count-override", Control),
    ] {
        let err = gwas_config_error(&["--trait-type", "quantitative", flag, "10"]);
        assert_eq!(
            err,
            "--min-case-count and --min-control-count require a binary trait; --trait-type quantitative was set",
            "quantitative with {flag}"
        );
        let parsed = gwas_with_filters(&["--trait-type", "binary", flag, "10"]);
        assert_eq!(parsed.trait_type.as_deref(), Some("binary"));
        let gate = parsed.case_count_gate;
        let (cases, controls) = match side {
            Case => (Some(10), None),
            Control => (None, Some(10)),
            Both => unreachable!("each case exercises one side"),
        };
        assert_eq!((gate.min_cases, gate.min_controls), (cases, controls));
        assert!(gate.case_overrides.is_empty() && gate.control_overrides.is_empty());

        let gate = gwas_with_filters(&[
            flag, "10", override_flag, "EUR=0", override_flag, "AFR=4", override_flag, "AFR=2",
        ])
        .case_count_gate;
        let (active, inactive, overrides) = match side {
            Case => (gate.min_cases, gate.min_controls, &gate.case_overrides),
            Control => (gate.min_controls, gate.min_cases, &gate.control_overrides),
            Both => unreachable!("each case exercises one side"),
        };
        assert_eq!((active, inactive), (Some(10), None));
        assert_eq!(overrides.get("EUR"), Some(&0));
        assert_eq!(overrides.get("AFR"), Some(&2), "last override wins");
        assert!(gate.evaluate("EUR", 0, 0).is_none(), "{override_flag}");
        assert_eq!(gate.evaluate("AFR", 1, 1).unwrap().side, side);
    }
}

#[test]
fn gwas_omitted_min_qt_samples_is_3_and_zero_is_rejected() {
    let omitted = gwas_config(&[
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "-o",
        "out",
    ]);
    assert_eq!(omitted.quantitative_sample_floor.get(), 3);

    let explicit = gwas_with_filters(&["--min-qt-samples", "10"]);
    assert_eq!(explicit.quantitative_sample_floor.get(), 10);

    let err = gwas_config_from_args(
        GwasTestCli::try_parse_from([
            "gwas",
            "--genetic-data",
            "g.roar",
            "--phenotype-data",
            "p.parquet",
            "-o",
            "out",
            "--min-qt-samples",
            "0",
        ])
        .expect("clap accepts 0; the config boundary rejects it")
        .g,
        &resolved(1),
    )
    .expect_err("0 is not a quantitative sample floor");
    assert!(
        err.to_string()
            .contains("--min-qt-samples must be at least 1"),
        "{err}"
    );

    let omitted_report = empiroar_gwas::parameter_report(
        &omitted,
        &std::collections::BTreeSet::new(),
        empiroar_runtime::parameter_report::ParameterSource::Cli,
        false,
        false,
        None,
        None,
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

    let mut explicit_args = GwasTestCli::try_parse_from([
        "gwas",
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "-o",
        "out",
        "--min-qt-samples",
        "10",
    ])
    .expect("parse")
    .g;
    let matches = GwasTestCli::command()
        .try_get_matches_from([
            "gwas",
            "--genetic-data",
            "g.roar",
            "--phenotype-data",
            "p.parquet",
            "-o",
            "out",
            "--min-qt-samples",
            "10",
        ])
        .expect("matches");
    explicit_args.set_occurrences(&matches, false);
    let explicit_config =
        gwas_config_from_args(explicit_args.clone(), &resolved(1)).expect("config");
    let explicit_report = empiroar_gwas::parameter_report(
        &explicit_config,
        &explicit_args.occurrences,
        empiroar_runtime::parameter_report::ParameterSource::Cli,
        false,
        false,
        None,
        None,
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

    // Combining the floor with an explicit quantitative trait type is valid.
    let quantitative =
        gwas_with_filters(&["--trait-type", "quantitative", "--min-qt-samples", "10"]);
    assert_eq!(quantitative.trait_type.as_deref(), Some("quantitative"));
    assert_eq!(quantitative.quantitative_sample_floor.get(), 10);
}

#[test]
fn gwas_config_rejects_min_effective_mac_above_max() {
    let err = gwas_config_from_args(
        GwasTestCli::try_parse_from([
            "gwas",
            "--genetic-data",
            "g.roar",
            "--phenotype-data",
            "p.parquet",
            "-o",
            "out",
            "--min-effective-mac-filter",
            "500",
            "--max-effective-mac-filter",
            "100",
        ])
        .expect("clap should accept argv")
        .g,
        &resolved(2),
    )
    .expect_err("inverted row-level effective MAC bounds should fail");
    assert!(err.to_string().contains("min_effective_mac_filter"));
}

#[test]
fn the_cross_ancestry_trigger_is_set_apart_from_the_called_cell_route() {
    let both = gwas_config_with(&[
        "--consistent-test-type-trigger-mcc",
        "7",
        "--fet-min-cell-count",
        "30",
    ]);
    assert_eq!(both.consistent_test_type_trigger_mcc, 7);
    assert_eq!(both.min_cell_count_threshold, 30);

    let cell_only = gwas_config_with(&["--fet-min-cell-count", "3"]);
    assert_eq!(cell_only.min_cell_count_threshold, 3);
    assert_eq!(cell_only.consistent_test_type_trigger_mcc, 25);
}

#[test]
fn fet_min_cell_count_sets_the_called_cell_threshold() {
    assert_eq!(
        gwas_config_with(&["--fet-min-cell-count", "9"]).min_cell_count_threshold,
        9
    );
    assert_eq!(gwas_config_with(&[]).min_cell_count_threshold, 0);
}
