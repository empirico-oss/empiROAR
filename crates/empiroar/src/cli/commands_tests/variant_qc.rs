#[test]
fn variant_qc_cli_policy_maps_absent_and_explicit_global_defaults() {
    assert!(gwas_with_filters(&[]).variant_qc_cli_policy.is_empty());
    let parsed =
        gwas_with_filters(&["--min-mac", "20", "--max-missing", "0.05"]);
    let g = &parsed.variant_qc_cli_policy.global_defaults;
    assert_eq!(g.min_mac, Some(20));
    assert_eq!(g.max_missingness, Some(0.05));
    assert!(parsed.variant_qc_cli_policy.sample_set_overrides.is_empty());
}

#[test]
fn variant_qc_cli_policy_parses_global_variant_list_filter() {
    let variants = write_temp_variant_list_file("global_variant_list_filter");
    let parsed = gwas_with_filters(&["--variant-list", variants.as_str()]);
    let g = &parsed.variant_qc_cli_policy.global_defaults;
    assert_eq!(
        g.variant_list_filter.as_deref(),
        Some(variants.as_str()),
        "global variant-list filter should populate CLI policy defaults"
    );
}

#[test]
fn variant_qc_cli_policy_accepts_inline_global_variant_list_filter() {
    let parsed = gwas_with_filters(&["--variant-list", "chr1:1:A:T,chr1:2:G:C"]);
    let g = &parsed.variant_qc_cli_policy.global_defaults;
    assert_eq!(
        g.variant_list_filter.as_deref(),
        Some("chr1:1:A:T,chr1:2:G:C")
    );
}

#[test]
fn variant_qc_cli_policy_parses_per_sample_set_overrides() {
    let parsed = gwas_with_filters(&[
        "--min-mac-override",
        "pop1=10",
        "--min-mac-override",
        "pop2=25",
        "--max-missing-override",
        "pop2=0.02",
    ]);
    let overrides = &parsed.variant_qc_cli_policy.sample_set_overrides;
    assert_eq!(overrides.get("pop1").unwrap().min_mac, Some(10));
    assert_eq!(overrides.get("pop2").unwrap().min_mac, Some(25));
    assert_eq!(overrides.get("pop2").unwrap().max_missingness, Some(0.02));
}

#[test]
fn variant_qc_cli_policy_parses_per_sample_set_variant_list_overrides() {
    let pop1 = write_temp_variant_list_file("pop1_variant_list_override");
    let pop2 = write_temp_variant_list_file("pop2_variant_list_override");
    let pop1_override = format!("pop1={}", pop1);
    let pop2_override = format!("pop2={}", pop2);
    let parsed = gwas_with_filters(&[
        "--variant-list-override",
        pop1_override.as_str(),
        "--variant-list-override",
        pop2_override.as_str(),
    ]);
    let overrides = &parsed.variant_qc_cli_policy.sample_set_overrides;
    assert_eq!(
        overrides
            .get("pop1")
            .unwrap()
            .variant_list_filter
            .as_deref(),
        Some(pop1.as_str())
    );
    assert_eq!(
        overrides
            .get("pop2")
            .unwrap()
            .variant_list_filter
            .as_deref(),
        Some(pop2.as_str())
    );
}

#[test]
fn variant_qc_cli_policy_resolution_prefers_override_then_jsonl_then_global() {
    let parsed = gwas_with_filters(&[
        "--min-mac",
        "5",
        "--min-mac-override",
        "pop1=50",
    ]);
    let resolved = parsed.variant_qc_cli_policy.resolve("pop1", None);
    assert_eq!(
        resolved.min_mac,
        Some(50),
        "per-sample-set override should win over global"
    );

    let jsonl = SampleSetVariantQcConfig {
        min_mac: Some(15),
        ..Default::default()
    };
    let resolved_pop2 = parsed.variant_qc_cli_policy.resolve("pop2", Some(&jsonl));
    assert_eq!(
        resolved_pop2.min_mac,
        Some(15),
        "JSONL value should win over global when no override"
    );

    let resolved_pop3 = parsed.variant_qc_cli_policy.resolve("pop3", None);
    assert_eq!(
        resolved_pop3.min_mac,
        Some(5),
        "global default should apply when no override or JSONL"
    );
}

#[test]
fn variant_qc_cli_policy_variant_list_precedence_is_override_then_jsonl_then_global() {
    let global = write_temp_variant_list_file("variant_list_global");
    let override_file = write_temp_variant_list_file("variant_list_override");
    let override_arg = format!("pop1={}", override_file);
    let parsed = gwas_with_filters(&[
        "--variant-list",
        global.as_str(),
        "--variant-list-override",
        override_arg.as_str(),
    ]);
    let resolved_pop1 = parsed.variant_qc_cli_policy.resolve("pop1", None);
    assert_eq!(
        resolved_pop1.variant_list_filter.as_deref(),
        Some(override_file.as_str()),
        "per-sample-set variant-list override should win over global"
    );

    let jsonl = SampleSetVariantQcConfig {
        variant_list_filter: Some("jsonl.txt".to_string()),
        ..Default::default()
    };
    let resolved_pop2 = parsed.variant_qc_cli_policy.resolve("pop2", Some(&jsonl));
    assert_eq!(
        resolved_pop2.variant_list_filter.as_deref(),
        Some("jsonl.txt"),
        "JSONL variant-list should win over global when no override"
    );

    let resolved_pop3 = parsed.variant_qc_cli_policy.resolve("pop3", None);
    assert_eq!(
        resolved_pop3.variant_list_filter.as_deref(),
        Some(global.as_str()),
        "global variant-list should apply when neither override nor JSONL list is set"
    );
}

#[test]
fn variant_qc_cli_policy_rejects_invalid_format() {
    let err = gwas_config_from_args(
        GwasTestCli::try_parse_from([
            "gwas",
            "--genetic-data",
            "g.roar",
            "--phenotype-data",
            "p.parquet",
            "-o",
            "out",
            "--min-mac-override",
            "no_equals_here",
        ])
        .expect("clap should accept argv")
        .g,
        &resolved(2),
    )
    .expect_err("missing '=' should fail");
    assert!(err.to_string().contains("Expected: SAMPLE_SET=VALUE"));
}

#[test]
fn variant_qc_cli_policy_rejects_min_above_max_global() {
    let err = gwas_config_from_args(
        GwasTestCli::try_parse_from([
            "gwas",
            "--genetic-data",
            "g.roar",
            "--phenotype-data",
            "p.parquet",
            "-o",
            "out",
            "--min-mac",
            "100",
            "--max-mac",
            "50",
        ])
        .expect("clap should accept argv")
        .g,
        &resolved(2),
    )
    .expect_err("inverted bounds should fail");
    assert!(err.to_string().contains("min_mac"));
}

#[test]
fn variant_covariates_satisfy_the_spa_covariate_requirement() {
    let config = gwas_config_with(&[
        "--binary-correction",
        "spa",
        "--variant-covariates",
        "chr1:100:A:T",
    ]);
    assert!(config.runs_spa());
    assert!(!config.runs_firth());
    assert!(config.covariate_data_path.is_none());
    assert!(config.conditioning_covariates.is_empty());
}
