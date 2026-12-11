// --- grm_config_from_args --------------------------------------------------

#[test]
fn grm_maps_required_paths_and_saige_defaults() {
    let cfg = grm_config_from_args(
        parse_grm(&["--genetic-data", "g.roar", "-o", "out"]),
        &resolved(4),
    )
    .expect("config");
    assert_eq!(cfg.genetic_data_path, "g.roar");
    assert_eq!(cfg.output_path, "out");
    assert_eq!(cfg.num_threads, Some(4));
    // SAIGE-style defaults from embed_defaults.
    assert_eq!(cfg.compute_mode, GrmComputeMode::ScreenRefine);
    assert_eq!(cfg.relatedness_cutoff, Some(0.05));
    assert_eq!(cfg.min_maf, 0.01);
    assert_eq!(cfg.max_missing_rate, 0.15);
    assert_eq!(cfg.num_screen_markers, 2000);
    assert!(!cfg.set_diagonal_one);
    // Default output format is native parquet only.
    assert_eq!(cfg.output_formats.len(), 1);
    assert!(cfg.output_formats.contains(&GrmOutputFormat::Parquet));
}

#[test]
fn grm_parses_multiple_output_formats() {
    let cfg = grm_config_from_args(
        parse_grm(&[
            "--genetic-data",
            "g.roar",
            "-o",
            "out",
            "--output-formats",
            "parquet,saige-mtx,gcta-sp",
        ]),
        &resolved(2),
    )
    .expect("config");
    assert_eq!(cfg.output_formats.len(), 3);
    assert!(cfg.output_formats.contains(&GrmOutputFormat::SaigeMtx));
    assert!(cfg.output_formats.contains(&GrmOutputFormat::GctaSp));
}

#[test]
fn grm_no_cutoff_clears_the_relatedness_threshold() {
    let cfg = grm_config_from_args(
        parse_grm(&[
            "--genetic-data",
            "g.roar",
            "-o",
            "out",
            "--compute-mode",
            "dense",
            "--no-cutoff",
        ]),
        &resolved(2),
    )
    .expect("config");
    assert_eq!(cfg.compute_mode, GrmComputeMode::Dense);
    assert_eq!(cfg.relatedness_cutoff, None);
}

#[test]
fn grm_rejects_unknown_output_format() {
    let mut args = GrmArgs::with_required_paths("g.roar", "out");
    args.output_formats = "bogus".into();
    let err = grm_config_from_args(args, &resolved(2)).expect_err("should reject unknown format");
    assert!(err.to_string().contains("bogus"), "got: {err}");
}


#[test]
fn grm_clap_fields_have_a_report_entry_or_an_allowlist_entry() {
    use clap::CommandFactory;
    let args = GrmArgs::with_required_paths("g.roar", "out");
    let config = grm_config_from_args(args, &resolved(1)).expect("config");
    let threads = config.num_threads.unwrap_or_else(num_cpus::get);
    let report = empiroar_genetic_utils::grm_parameter_report(
        &config,
        &std::collections::BTreeSet::new(),
        empiroar_runtime::parameter_report::ParameterSource::Cli,
        false,
        threads,
    )
    .expect("report");
    assert_alignment(
        &GrmTestCli::command(),
        &report,
        &[
            ("genetic_data", "genetic_data_path"),
            ("output", "output_path"),
            ("sample_list", "sample_list_path"),
            ("target_chromosomes", "chromosomes"),
            ("variants", "variant_list_path"),
            ("screen_markers", "num_screen_markers"),
            ("diagonal_one", "set_diagonal_one"),
            ("no_cutoff", "relatedness_cutoff"),
            ("threads", "num_threads"),
        ],
        empiroar_genetic_utils::GRM_REPORT_ALLOWLIST,
        &["sample_list_count", "variant_list_count", "grm_num_parts"],
        "GrmArgs",
    );
    let threads = report
        .entries()
        .iter()
        .find(|entry| entry.name() == "num_threads")
        .expect("num_threads")
        .value()
        .as_u64()
        .expect("thread count") as usize;
    let metadata = empiroar_genetic_utils::grm_sidecar_json(&config, threads);
    assert_report_matches_sidecar(&report, &metadata, &[]);
}
