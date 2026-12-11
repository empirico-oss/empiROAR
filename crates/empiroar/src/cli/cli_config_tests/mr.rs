// --- experimental mr -------------------------------------------------------

/// The full-grid default and the plain field mappings, asserted as exact values
/// rather than as "a config was produced".
#[cfg(feature = "causal-inference")]
#[test]
fn mr_defaults_to_the_full_grid_and_maps_the_run_knobs() {
    use empiroar_experimental::causal_inference::runner::{
        PairPolicy, DEFAULT_INSTRUMENT_P_THRESHOLD,
    };

    let argv = vec![
        "--gwas-results",
        "gwas",
        "-o",
        "out",
        "--tags",
        "a, b",
        "--run-id",
        "rid",
    ];
    let (run, config) = mr_configs_from_args(&parse_mr(&argv), &resolved(4)).expect("config");

    assert_eq!(run.output_path, "out");
    assert_eq!(run.num_threads, 4);
    assert_eq!(
        run.annotations.run_id.as_ref().map(|id| id.as_str()),
        Some("rid")
    );
    assert_eq!(run.annotations.tags, vec!["a".to_string(), "b".to_string()]);
    assert_eq!(run.write_mode, WriteMode::ErrorIfExists);

    assert_eq!(config.methods, vec!["ivw_fe".to_string()]);
    assert_eq!(config.pairs, PairPolicy::FullGrid);
    assert_eq!(
        config.instrument_p_threshold,
        DEFAULT_INSTRUMENT_P_THRESHOLD
    );
    assert_eq!(config.chromosomes, None);
    assert_eq!(config.trait_correlation_floor, None);
}

/// `--exposures` with `--outcomes` is the cross product, in the order given.
#[cfg(feature = "causal-inference")]
#[test]
fn mr_exposures_with_outcomes_is_a_cross_product() {
    use empiroar_experimental::causal_inference::runner::PairPolicy;

    let argv = vec![
        "--gwas-results",
        "gwas",
        "-o",
        "out",
        "--exposures",
        "bmi,ldl",
        "--outcomes",
        "cad",
    ];
    let (_, config) = mr_configs_from_args(&parse_mr(&argv), &resolved(2)).expect("config");
    assert_eq!(
        config.pairs,
        PairPolicy::ExposuresVsOutcomes {
            exposures: vec!["bmi".to_string(), "ldl".to_string()],
            outcomes: vec!["cad".to_string()],
        }
    );
}

/// One side of the cross product without the other is a half-written intent:
/// defaulting the missing side to "everything" would turn a typo into a
/// K-times-larger run, so it is refused.
#[cfg(feature = "causal-inference")]
#[test]
fn mr_one_sided_cross_product_is_refused() {
    let exposures_only = vec!["--gwas-results", "g", "-o", "o", "--exposures", "bmi"];
    let err = mr_configs_from_args(&parse_mr(&exposures_only), &resolved(2))
        .expect_err("must reject");
    assert!(err.to_string().contains("--outcomes"), "{err}");

    let outcomes_only = vec!["--gwas-results", "g", "-o", "o", "--outcomes", "cad"];
    let err =
        mr_configs_from_args(&parse_mr(&outcomes_only), &resolved(2)).expect_err("must reject");
    assert!(err.to_string().contains("--exposures"), "{err}");
}

/// Two ways of choosing pairs at once is refused rather than resolved by
/// precedence: silently ignoring one would fit a different set than was asked
/// for and report success.
#[cfg(feature = "causal-inference")]
#[test]
fn mr_pair_list_cannot_be_combined_with_a_cross_product() {
    let argv = vec![
        "--gwas-results",
        "g",
        "-o",
        "o",
        "--pair-list",
        "pairs.txt",
        "--exposures",
        "bmi",
        "--outcomes",
        "cad",
    ];
    let err = mr_configs_from_args(&parse_mr(&argv), &resolved(2)).expect_err("must reject");
    let rendered = err.to_string();
    assert!(rendered.contains("--pair-list"), "{rendered}");
    assert!(rendered.contains("--exposures"), "{rendered}");
}

/// A screen floor with no matrix declines nothing, which is indistinguishable
/// from no floor at all — so it is an error rather than a silent no-op.
#[cfg(feature = "causal-inference")]
#[test]
fn mr_trait_correlation_floor_without_a_matrix_is_refused() {
    let argv = vec![
        "--gwas-results",
        "g",
        "-o",
        "o",
        "--trait-correlation-floor",
        "0.05",
    ];
    let err = mr_configs_from_args(&parse_mr(&argv), &resolved(2)).expect_err("must reject");
    assert!(err.to_string().contains("--trait-correlation"), "{err}");
}

/// The default discovery threshold is the one flag an allowlist can silently
/// undo, so supplying a list without stating a threshold is refused rather than
/// defaulted: a list clumped at a looser p1 would lose most of its variants to
/// 5e-8 before the allowlist was ever consulted.
#[cfg(feature = "causal-inference")]
#[test]
fn mr_instrument_allowlist_without_an_explicit_threshold_is_refused() {
    let argv = vec![
        "--gwas-results",
        "g",
        "-o",
        "o",
        "--instrument-allowlist",
        "allowlist.parquet",
    ];
    let err = mr_configs_from_args(&parse_mr(&argv), &resolved(2)).expect_err("must reject");
    let rendered = err.to_string();
    assert!(rendered.contains("--instrument-allowlist"), "{rendered}");
    assert!(rendered.contains("--instrument-p-threshold"), "{rendered}");
}

/// Stated together, they are accepted and the stated threshold is what the stage
/// gets — not the default it displaces.
#[cfg(feature = "causal-inference")]
#[test]
fn mr_instrument_allowlist_with_an_explicit_threshold_forwards_it() {
    let argv = vec![
        "--gwas-results",
        "g",
        "-o",
        "o",
        "--instrument-allowlist",
        "allowlist.parquet",
        "--instrument-p-threshold",
        "1e-5",
    ];
    let (_, config) = mr_configs_from_args(&parse_mr(&argv), &resolved(2))
        .expect("both flags together parse");
    assert_eq!(config.instrument_p_threshold, 1e-5);
}

/// Making the flag optional must not move the default: a run that says nothing
/// about instruments still discovers at the engine's own constant.
#[cfg(feature = "causal-inference")]
#[test]
fn mr_without_a_threshold_still_discovers_at_the_engine_default() {
    use empiroar_experimental::causal_inference::runner::DEFAULT_INSTRUMENT_P_THRESHOLD;

    let argv = vec!["--gwas-results", "g", "-o", "o"];
    let (_, config) =
        mr_configs_from_args(&parse_mr(&argv), &resolved(2)).expect("a bare run parses");
    assert_eq!(
        config.instrument_p_threshold, DEFAULT_INSTRUMENT_P_THRESHOLD,
        "the CLI must not carry its own copy of the default"
    );
}

/// The screen's knobs reach the stage config when the matrix is supplied.
#[cfg(feature = "causal-inference")]
#[test]
fn mr_forwards_the_screen_and_the_chromosome_restriction() {
    use empiroar_experimental::causal_inference::DeclineRecording;

    let argv = vec![
        "--gwas-results",
        "g",
        "-o",
        "o",
        "--trait-correlation",
        "p.parquet",
        "--trait-correlation-floor",
        "0.05",
        "--decline-recording",
        "per-pair",
        "--chromosomes",
        "1, 2",
    ];
    let (_, config) = mr_configs_from_args(&parse_mr(&argv), &resolved(2)).expect("config");
    assert_eq!(config.trait_correlation_floor, Some(0.05));
    assert_eq!(config.decline_recording, DeclineRecording::PerPair);
    assert_eq!(
        config.chromosomes,
        Some(vec!["1".to_string(), "2".to_string()])
    );
}

/// The two method params the shipped path actually reads are forwarded; the
/// rest belong to methods that do not exist yet and are deliberately not flags.
#[cfg(feature = "causal-inference")]
#[test]
fn mr_forwards_the_method_params_it_exposes() {
    let argv = vec![
        "--gwas-results",
        "g",
        "-o",
        "o",
        "--output-min-p",
        "1e-30",
        "--weak-instrument-f-threshold",
        "12.5",
    ];
    let (_, config) = mr_configs_from_args(&parse_mr(&argv), &resolved(2)).expect("config");
    assert_eq!(config.method_params.p_value_floor, 1e-30);
    assert_eq!(config.method_params.weak_instrument_f_threshold, 12.5);
}

/// An unknown spelling names what it expected rather than falling back to the
/// default, which would silently change how a calibration run records.
#[cfg(feature = "causal-inference")]
#[test]
fn mr_rejects_an_unknown_decline_recording() {
    let parsed = MrTestCli::try_parse_from(
        [
            "test",
            "--gwas-results",
            "g",
            "-o",
            "o",
            "--decline-recording",
            "sometimes",
        ]
        .iter()
        .copied(),
    );
    let err = parsed.expect_err("must reject").to_string();
    assert!(err.contains("counts"), "{err}");
    assert!(err.contains("per-pair"), "{err}");
}

