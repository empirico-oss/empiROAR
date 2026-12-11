// --- projection_config_from_args -------------------------------------------

#[test]
fn projection_maps_required_paths_and_defaults() {
    let argv = vec![
        "--genetic-data",
        "query.roar",
        "--loadings",
        "ref_loadings",
        "-o",
        "proj_out",
    ];
    let cfg = projection_config_from_args(parse_project(&argv), &resolved(1)).expect("config");
    assert_eq!(cfg.genetic_data_path, "query.roar");
    assert_eq!(cfg.loadings_path, "ref_loadings");
    assert_eq!(cfg.output_path, "proj_out");
    assert_eq!(cfg.num_threads, Some(1));
    assert_eq!(cfg.reference_genetic_data_path, None);
    assert_eq!(cfg.write_mode, WriteMode::ErrorIfExists);
}

#[test]
fn projection_carries_reference_genetic_data_path() {
    let argv = vec![
        "--genetic-data",
        "query.roar",
        "--loadings",
        "ref_loadings",
        "-o",
        "proj_out",
        "--reference-genetic-data",
        "ref.roar",
    ];
    let cfg = projection_config_from_args(parse_project(&argv), &resolved(2)).expect("config");
    assert_eq!(cfg.reference_genetic_data_path.as_deref(), Some("ref.roar"));
}


#[test]
fn pca_project_clap_fields_have_a_report_entry_or_an_allowlist_entry() {
    use clap::CommandFactory;
    let args = ProjectArgs::with_required_paths("q.roar", "loadings", "out");
    let config = projection_config_from_args(args, &resolved(1)).expect("config");
    let threads = config.num_threads.unwrap_or_else(num_cpus::get);
    let report = empiroar_genetic_utils::pca_project_parameter_report(
        &config,
        &std::collections::BTreeSet::new(),
        empiroar_runtime::parameter_report::ParameterSource::Cli,
        false,
        threads,
    )
    .expect("report");
    assert_alignment(
        &ProjectTestCli::command(),
        &report,
        &[
            ("genetic_data", "genetic_data_path"),
            ("loadings", "loadings_path"),
            ("output", "output_path"),
            ("sample_list", "sample_list_path"),
            ("reference_genetic_data", "reference_genetic_data_path"),
            ("reference_sample_list", "reference_sample_list_path"),
            ("threads", "num_threads"),
        ],
        empiroar_genetic_utils::PCA_PROJECT_REPORT_ALLOWLIST,
        &["sample_list_count", "reference_sample_list_count"],
        "ProjectArgs",
    );
    let threads = report
        .entries()
        .iter()
        .find(|entry| entry.name() == "num_threads")
        .expect("num_threads")
        .value()
        .as_u64()
        .expect("thread count") as usize;
    let metadata = empiroar_genetic_utils::project_sidecar_json(&config, threads);
    assert_report_matches_sidecar(&report, &metadata, &[]);
}
