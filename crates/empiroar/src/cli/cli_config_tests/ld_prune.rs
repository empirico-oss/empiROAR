// --- ld_prune_config_from_args ---------------------------------------------

fn ld_prune_required() -> Vec<&'static str> {
    vec!["--genetic-data", "g.roar", "-o", "out"]
}

#[test]
fn ld_prune_maps_thresholds_and_defaults() {
    let cfg = ld_prune_config_from_args(parse_ld_prune(&ld_prune_required()), &resolved(4))
        .expect("config");
    assert_eq!(cfg.genetic_data_path, "g.roar");
    assert_eq!(cfg.output_dir.to_str().unwrap(), "out");
    assert_eq!(cfg.r2_threshold, 0.1);
    assert_eq!(cfg.window_kb, 10_000);
    assert_eq!(cfg.window_variants, 1024);
    assert_eq!(cfg.num_threads, 4);
    assert!(cfg.target_chromosomes.is_empty());
}

#[test]
fn ld_prune_clap_rejects_r2_above_one() {
    let mut argv = ld_prune_required();
    argv.extend(["--r2", "1.5"]);
    let err =
        LdPruneTestCli::try_parse_from(std::iter::once("ld-prune").chain(argv.iter().copied()))
            .expect_err("clap must reject an out-of-range r2");
    assert!(
        err.to_string().contains("value must be in [0, 1]"),
        "unexpected error: {err}"
    );
}

#[test]
fn ld_prune_clap_rejects_zero_window_kb() {
    let mut argv = ld_prune_required();
    argv.extend(["--window-kb", "0"]);
    let err =
        LdPruneTestCli::try_parse_from(std::iter::once("ld-prune").chain(argv.iter().copied()))
            .expect_err("clap must reject a zero window");
    assert!(
        err.to_string().contains("value must be > 0"),
        "unexpected error: {err}"
    );
}

#[test]
fn ld_prune_clap_rejects_window_variants_below_two() {
    let mut argv = ld_prune_required();
    argv.extend(["--window-variants", "1"]);
    let err =
        LdPruneTestCli::try_parse_from(std::iter::once("ld-prune").chain(argv.iter().copied()))
            .expect_err("clap must reject too few window variants");
    assert!(
        err.to_string().contains("value must be >= 2"),
        "unexpected error: {err}"
    );
}

#[test]
fn ld_prune_rejects_include_samples_with_sample_set() {
    let mut argv = ld_prune_required();
    argv.extend([
        "--include-samples",
        "keep.txt",
        "--sample-set",
        "pop1=p1.txt",
    ]);
    let err =
        LdPruneTestCli::try_parse_from(std::iter::once("ld-prune").chain(argv.iter().copied()))
            .expect_err("clap must reject conflicting sample selectors");
    assert!(
        err.to_string()
            .contains("--include-samples <INCLUDE_SAMPLES>' cannot be used with '--sample-set"),
        "unexpected error: {err}"
    );
}

#[test]
fn ld_prune_carries_qc_thresholds_into_global_config() {
    let mut argv = ld_prune_required();
    argv.extend(["--min-mac", "5", "--max-missing", "0.1"]);
    let cfg = ld_prune_config_from_args(parse_ld_prune(&argv), &resolved(2)).expect("config");
    assert_eq!(cfg.variant_qc_global.min_mac, Some(5));
    assert_eq!(cfg.variant_qc_global.max_missingness, Some(0.1));
}

