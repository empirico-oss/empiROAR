#[test]
fn pca_k_zero_is_rejected_during_clap_parsing() {
    let error = Cli::try_parse_from([
        "empiroar",
        "pca",
        "--genetic-data",
        "g.roar",
        "--output",
        "out",
        "--k",
        "0",
    ])
    .expect_err("--k 0 must be a clap usage error");

    assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
    assert_eq!(error.exit_code(), 2);
    assert!(error.to_string().contains("must be >= 1"));
}

// --- pca_config_from_args --------------------------------------------------

fn pca_required() -> Vec<&'static str> {
    vec!["--genetic-data", "g.roar", "-o", "out"]
}

#[test]
fn pca_maps_defaults_and_paths() {
    let cfg = pca_config_from_args(parse_pca(&pca_required()), &resolved(2)).expect("config");
    assert_eq!(cfg.genetic_data_path, "g.roar");
    assert_eq!(cfg.output_path, "out");
    assert_eq!(cfg.k, 10);
    assert_eq!(cfg.num_threads, Some(2));
    assert_eq!(cfg.solver, PcaSolverKind::Exact);
    assert_eq!(cfg.missingness_mode, MissingnessMode::MeanImpute);
    assert_eq!(cfg.score_scaling, ScoreScaling::Scaled);
    // No --gram-free / --no-gram-free => auto (None).
    assert_eq!(cfg.gram_free, None);
}

#[test]
fn pca_rejects_zero_components() {
    let mut args = PcaArgs::with_required_paths("g.roar", "out");
    args.k = 0;
    let err = pca_config_from_args(args, &resolved(2)).expect_err("must error");
    assert!(
        err.to_string().contains("--k must be >= 1"),
        "unexpected error: {err}"
    );
}

#[test]
fn pca_randomized_solver_is_parsed() {
    let mut argv = pca_required();
    argv.extend(["--solver", "randomized"]);
    let cfg = pca_config_from_args(parse_pca(&argv), &resolved(2)).expect("config");
    assert_eq!(cfg.solver, PcaSolverKind::Randomized);
}

#[test]
fn pca_gram_free_flag_forces_streaming() {
    let mut argv = pca_required();
    argv.push("--gram-free");
    let cfg = pca_config_from_args(parse_pca(&argv), &resolved(2)).expect("config");
    assert_eq!(cfg.gram_free, Some(true));
}

#[test]
fn pca_no_gram_free_flag_forces_dense_gram() {
    let mut argv = pca_required();
    argv.push("--no-gram-free");
    let cfg = pca_config_from_args(parse_pca(&argv), &resolved(2)).expect("config");
    assert_eq!(cfg.gram_free, Some(false));
}

#[test]
fn pca_rejects_unknown_solver() {
    let mut args = PcaArgs::with_required_paths("g.roar", "out");
    args.solver = "svd-lite".into();
    let err = pca_config_from_args(args, &resolved(2)).expect_err("must error");
    // Error originates from PcaSolverKind::from_str.
    assert!(
        err.to_string().to_lowercase().contains("svd-lite")
            || err.to_string().to_lowercase().contains("solver"),
        "unexpected error: {err}"
    );
}


#[test]
fn pca_clap_fields_have_a_report_entry_or_an_allowlist_entry() {
    use clap::CommandFactory;
    let args = PcaArgs::with_required_paths("g.roar", "out");
    let config = pca_config_from_args(args, &resolved(1)).expect("config");
    let threads = config.num_threads.unwrap_or_else(num_cpus::get);
    let report = empiroar_genetic_utils::pca_parameter_report(
        &config,
        &std::collections::BTreeSet::new(),
        empiroar_runtime::parameter_report::ParameterSource::Cli,
        false,
        threads,
    )
    .expect("report");
    assert_alignment(
        &PcaTestCli::command(),
        &report,
        &[
            ("genetic_data", "genetic_data_path"),
            ("output", "output_path"),
            ("sample_list", "sample_list_path"),
            ("target_chromosomes", "chromosomes"),
            ("variants", "variant_list_path"),
            ("power_iterations", "power_iterations"),
            ("threads", "num_threads"),
            ("no_gram_free", "gram_free"),
        ],
        empiroar_genetic_utils::PCA_REPORT_ALLOWLIST,
        &["sample_list_count", "variant_list_count"],
        "PcaArgs",
    );
    let threads = report
        .entries()
        .iter()
        .find(|entry| entry.name() == "num_threads")
        .expect("num_threads")
        .value()
        .as_u64()
        .expect("thread count") as usize;
    let metadata = empiroar_genetic_utils::pca_sidecar_json(&config, threads);
    assert_report_matches_sidecar(&report, &metadata, &[]);
}


#[test]
fn pca_passed_default_k_is_explicit_cli() {
    use clap::CommandFactory;
    use empiroar_runtime::parameter_report::ParameterOrigin;

    let argv = [
        "empiroar",
        "pca",
        "--genetic-data",
        "g.roar",
        "--output",
        "out",
        "--k",
        "10",
    ];
    let mut cli = Cli::try_parse_from(argv).expect("parse");
    crate::cli::attach_genotype_occurrences(&mut cli, &argv.map(std::ffi::OsString::from));
    let crate::cli::Commands::Pca(args) = cli.command.unwrap() else {
        panic!("pca");
    };
    assert!(args.occurrences.contains("k"));
    let config = pca_config_from_args(args.clone(), &resolved(1)).expect("config");
    let threads = config.num_threads.unwrap_or_else(num_cpus::get);
    let report = empiroar_genetic_utils::pca_parameter_report(
        &config,
        &args.occurrences,
        empiroar_runtime::parameter_report::ParameterSource::Cli,
        args.threads_explicit,
        threads,
    )
    .expect("report");
    let k = report
        .entries()
        .iter()
        .find(|entry| entry.name() == "k")
        .expect("k");
    assert_eq!(k.origin(), ParameterOrigin::Explicit);
    assert_eq!(
        k.source(),
        Some(empiroar_runtime::parameter_report::ParameterSource::Cli)
    );
    assert_eq!(k.value(), &serde_json::json!(10));
    let _ = PcaTestCli::command();
}
