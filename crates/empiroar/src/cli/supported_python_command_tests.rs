//! Tests that lock CLI parse, run-id assignment, and dispatch log placement.
//!
//! The module path stays `cli::supported_python_command_tests`: one test
//! re-executes itself through `--exact` on that path.

use super::*;
use clap::Parser;

/// The run-log slot is process-wide. Hold this for the whole test, not
/// only around `open`: a parallel runtime test can take the slot between
/// the open and the file assertion.
fn logging_test_lock() -> std::sync::MutexGuard<'static, ()> {
    empiroar_runtime::run_log::logging_test_lock()
}

#[cfg(feature = "gwas")]
#[test]
fn clap_minimal_gwas_matches_embed_template() {
    let cli = Cli::try_parse_from([
        "empiroar",
        "gwas",
        "--genetic-data",
        "g",
        "--phenotype-data",
        "p",
        "--output",
        "o",
    ])
    .expect("parse");
    let parsed = match cli.command {
        Some(Commands::Gwas(a)) => a,
        _ => panic!("expected gwas"),
    };
    let embed = GwasArgs::with_required_paths("g", "p", "o");
    assert_eq!(parsed, embed);
}

#[cfg(feature = "convert")]
#[test]
fn clap_convert_bed_glob_matches_embed_template() {
    let cli = Cli::try_parse_from([
        "empiroar",
        "convert",
        "--bed-glob",
        "/g/*.bed",
        "--output",
        "/out",
    ])
    .expect("parse");
    let parsed = match cli.command {
        Some(Commands::Convert(a)) => a,
        _ => panic!("expected convert"),
    };
    let embed = ConvertArgs::for_bed_glob("/out", "/g/*.bed");
    assert_eq!(parsed, embed);
}

#[cfg(feature = "wgr")]
#[test]
fn clap_wgr_minimal_with_phenotypes_matches_embed_template() {
    let cli = Cli::try_parse_from([
        "empiroar",
        "wgr",
        "--genetic-data",
        "g",
        "--phenotype-data",
        "p",
        "--covariate-data",
        "c",
        "--output",
        "o",
        "--phenotypes",
        "y1",
    ])
    .expect("parse");
    let parsed = match cli.command {
        Some(Commands::Wgr(a)) => a,
        _ => panic!("expected wgr"),
    };
    let embed = WgrArgs {
        phenotypes: Some("y1".into()),
        ..WgrArgs::with_required_paths("g", "p", "c", "o")
    };
    assert_eq!(parsed, embed);
}

/// The five Layer-1 tools all take a direct `--run-id` that lands on the
/// args struct, independent of the metadata-sidecar annotation slot the
/// analysis tools use. One test per command, parsed off the real `Cli`.
#[cfg(feature = "convert")]
#[test]
fn convert_parses_a_direct_run_id() {
    let cli = Cli::try_parse_from([
        "empiroar",
        "convert",
        "--bed-glob",
        "/g/*.bed",
        "--output",
        "/out",
        "--run-id",
        "x",
    ])
    .expect("parse");
    let Commands::Convert(args) = cli.command.expect("subcommand") else {
        panic!("expected convert");
    };
    assert_eq!(args.annotations.run_id.as_deref(), Some("x"));
}

#[cfg(feature = "pca")]
#[test]
fn king_parses_a_direct_run_id() {
    let cli = Cli::try_parse_from([
        "empiroar",
        "king",
        "--genetic-data",
        "g",
        "--output",
        "o",
        "--run-id",
        "x",
    ])
    .expect("parse");
    let Commands::King(args) = cli.command.expect("subcommand") else {
        panic!("expected king");
    };
    assert_eq!(args.annotations.run_id.as_deref(), Some("x"));
}

#[cfg(feature = "variant-filter")]
#[test]
fn variant_filter_parses_a_direct_run_id() {
    let cli = Cli::try_parse_from([
        "empiroar",
        "variant-filter",
        "--input",
        "in",
        "--output",
        "out",
        "--run-id",
        "x",
    ])
    .expect("parse");
    let Commands::VariantFilter(args) = cli.command.expect("subcommand") else {
        panic!("expected variant-filter");
    };
    assert_eq!(args.annotations.run_id.as_deref(), Some("x"));
}

#[cfg(feature = "sample")]
#[test]
fn sample_parses_a_direct_run_id() {
    let cli = Cli::try_parse_from([
        "empiroar",
        "experimental",
        "sample",
        "--input",
        "in",
        "--output",
        "out",
        "--run-id",
        "x",
    ])
    .expect("parse");
    let Commands::Experimental(crate::cli::ExperimentalArgs {
        command: crate::cli::ExperimentalCommands::Sample(args),
    }) = cli.command.expect("subcommand")
    else {
        panic!("expected sample");
    };
    assert_eq!(args.annotations.run_id.as_deref(), Some("x"));
}

#[cfg(feature = "burden")]
#[test]
fn burden_parses_a_direct_run_id() {
    let cli = Cli::try_parse_from([
        "empiroar",
        "experimental",
        "burden",
        "--input",
        "in",
        "--burdens",
        "b",
        "--output",
        "out",
        "--run-id",
        "x",
    ])
    .expect("parse");
    let Commands::Experimental(crate::cli::ExperimentalArgs {
        command: crate::cli::ExperimentalCommands::Burden(args),
    }) = cli.command.expect("subcommand")
    else {
        panic!("expected burden");
    };
    assert_eq!(args.annotations.run_id.as_deref(), Some("x"));
}

#[cfg(feature = "gwas-filter")]
#[test]
fn gwas_filter_parses_under_experimental_and_requires_p_threshold() {
    let cli = Cli::try_parse_from([
        "empiroar",
        "experimental",
        "gwas-filter",
        "--gwas-results",
        "gwas",
        "--output",
        "out",
        "--p-threshold",
        "1e-5",
    ])
    .expect("parse");
    let Some(Commands::Experimental(experimental)) = cli.command else {
        panic!("expected experimental");
    };
    #[allow(irrefutable_let_patterns)]
    let crate::cli::args::ExperimentalCommands::GwasFilter(args) = experimental.command
    else {
        panic!("expected gwas-filter");
    };
    assert_eq!(args.p_threshold, 1e-5);
    assert_eq!(args.partition_by, "phenotype_id");

    let missing = Cli::try_parse_from([
        "empiroar",
        "experimental",
        "gwas-filter",
        "--gwas-results",
        "gwas",
        "--output",
        "out",
    ]);
    assert!(missing.is_err(), "missing --p-threshold must fail clap");

    let help = Cli::try_parse_from(["empiroar", "experimental", "--help"]);
    let err = help.expect_err("help is a clap error exit");
    let text = err.to_string();
    assert!(
        text.contains("gwas-filter"),
        "experimental help must list gwas-filter: {text}"
    );

    let flag_help = Cli::try_parse_from(["empiroar", "experimental", "gwas-filter", "--help"]);
    let flag_text = flag_help
        .expect_err("help is a clap error exit")
        .to_string();
    assert!(
        flag_text.contains("not a Polars expression")
            && flag_text.contains("column <op> literal")
            && flag_text.contains("is null")
            && flag_text.contains("s3://")
            && flag_text.contains("gs://"),
        "--where help must name the comparison grammar, and paths must accept s3:// and gs://: {flag_text}"
    );

    let empty = Cli::try_parse_from([
        "empiroar",
        "experimental",
        "gwas-filter",
        "--gwas-results",
        "gwas",
        "--output",
        "out",
        "--p-threshold",
        "1e-5",
        "--phenotypes",
        "",
    ])
    .expect("an empty --phenotypes still parses");
    let Some(Commands::Experimental(experimental)) = empty.command else {
        panic!("expected experimental");
    };
    #[allow(irrefutable_let_patterns)]
    let crate::cli::args::ExperimentalCommands::GwasFilter(args) = experimental.command
    else {
        panic!("expected gwas-filter");
    };
    let err = crate::cli::commands::experimental_gwas_filter::execute_gwas_filter(
        &args,
        &empiroar_settings::Sourced::new(1, empiroar_settings::Source::Default),
    )
    .expect_err("an explicit empty phenotype selection must fail");
    let message = err.to_string();
    assert!(
        message.contains("empty --phenotypes"),
        "empty selection must not scan every phenotype: {message}"
    );
}

#[cfg(feature = "hail-filter")]
#[test]
fn hail_filter_parses_under_experimental_and_requires_p_threshold() {
    let cli = Cli::try_parse_from([
        "empiroar",
        "experimental",
        "hail-filter",
        "--hail-tables",
        "tables",
        "--output",
        "out",
        "--p-threshold",
        "1e-5",
        "--sample-set-id",
        "EUR",
        "--callset",
        "exome",
        "--phenotype-id",
        "SS_834",
    ])
    .expect("parse");
    let Some(Commands::Experimental(experimental)) = cli.command else {
        panic!("expected experimental");
    };
    #[allow(irrefutable_let_patterns)]
    let crate::cli::args::ExperimentalCommands::HailFilter(args) = experimental.command
    else {
        panic!("expected hail-filter");
    };
    assert_eq!(args.p_threshold, 1e-5);
    assert_eq!(
        args.sample_set_id.as_deref(),
        Some(["EUR".to_string()].as_slice())
    );
    assert_eq!(args.callset.as_deref(), Some("exome"));
    assert_eq!(
        args.phenotype_id.as_deref(),
        Some(["SS_834".to_string()].as_slice())
    );

    let repeated = Cli::try_parse_from([
        "empiroar",
        "experimental",
        "hail-filter",
        "--hail-tables",
        "tables",
        "--output",
        "out",
        "--p-threshold",
        "1e-5",
        "--sample-set-id",
        "AFR,EUR",
        "--sample-set-id",
        "AMR",
        "--callset",
        "exome",
    ])
    .expect("repeated sample-set-id");
    let Some(Commands::Experimental(experimental)) = repeated.command else {
        panic!("expected experimental");
    };
    #[allow(irrefutable_let_patterns)]
    let crate::cli::args::ExperimentalCommands::HailFilter(args) = experimental.command
    else {
        panic!("expected hail-filter");
    };
    assert_eq!(
        args.sample_set_id.as_deref(),
        Some(["AFR".to_string(), "EUR".to_string(), "AMR".to_string()].as_slice())
    );
    assert_eq!(args.partition_by, "phenotype_id");

    let concrete = Cli::try_parse_from([
        "empiroar",
        "experimental",
        "hail-filter",
        "--hail-tables",
        "tables",
        "--output",
        "out",
        "--p-threshold",
        "1e-5",
    ])
    .expect("a concrete path needs no sample-set-id");
    let Some(Commands::Experimental(experimental)) = concrete.command else {
        panic!("expected experimental");
    };
    #[allow(irrefutable_let_patterns)]
    let crate::cli::args::ExperimentalCommands::HailFilter(args) = experimental.command
    else {
        panic!("expected hail-filter");
    };
    assert!(args.sample_set_id.is_none());
    assert!(args.callset.is_none());
    assert!(args.phenotype_id.is_none());

    let missing_threshold = Cli::try_parse_from([
        "empiroar",
        "experimental",
        "hail-filter",
        "--hail-tables",
        "tables",
        "--output",
        "out",
        "--sample-set-id",
        "EUR",
        "--callset",
        "exome",
    ]);
    assert!(
        missing_threshold.is_err(),
        "missing --p-threshold must fail clap"
    );

    let help = Cli::try_parse_from(["empiroar", "experimental", "--help"]);
    let err = help.expect_err("help is a clap error exit");
    let text = err.to_string();
    assert!(
        text.contains("hail-filter"),
        "experimental help must list hail-filter: {text}"
    );
}

#[cfg(feature = "finemap")]
#[test]
fn finemap_susiex_parses_under_experimental_and_lists_in_help() {
    let cli = Cli::try_parse_from([
        "empiroar",
        "experimental",
        "finemap-susiex",
        "--gwas-output",
        "gwas",
        "--phenotype",
        "ldl",
        "--genetic-data",
        "cohort.roar",
        "--sample-set",
        "EUR=eur.txt",
        "--sample-set",
        "AFR=afr.txt",
        "--region",
        "1:1000-2000",
        "--zscore-source",
        "signed-p",
        "--output",
        "out",
    ])
    .expect("parse");
    let Some(Commands::Experimental(experimental)) = cli.command else {
        panic!("expected experimental");
    };
    #[allow(irrefutable_let_patterns)]
    let crate::cli::args::ExperimentalCommands::FinemapSusiex(args) = experimental.command
    else {
        panic!("expected finemap-susiex");
    };
    assert_eq!(args.sample_set, ["EUR=eur.txt", "AFR=afr.txt"]);
    assert_eq!(args.region, ["1:1000-2000"]);
    assert_eq!(args.n_sig, 5);
    assert_eq!(args.level, 0.95);
    assert!(!args.mult_step);
    assert_eq!(
        args.zscore_source,
        crate::cli::args::SusiexZScoreSource::SignedP
    );
    assert_eq!(args.sample_size, crate::cli::args::SusiexSampleSize::Max);

    let missing = Cli::try_parse_from([
        "empiroar",
        "experimental",
        "finemap-susiex",
        "--gwas-output",
        "gwas",
        "--output",
        "out",
    ]);
    assert!(missing.is_err(), "missing --phenotype must fail clap");

    let help = Cli::try_parse_from(["empiroar", "experimental", "--help"]);
    let text = help.expect_err("help is a clap error exit").to_string();
    assert!(
        text.contains("finemap-susiex"),
        "experimental help must list finemap-susiex: {text}"
    );
}
/// Every path under `root`, relative and sorted.
#[cfg(feature = "multicombo")]
fn tree(root: &std::path::Path) -> Vec<std::path::PathBuf> {
    fn walk(dir: &std::path::Path, root: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("read_dir") {
            let path = entry.expect("entry").path();
            out.push(path.strip_prefix(root).expect("under root").to_path_buf());
            if path.is_dir() {
                walk(&path, root, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(root, root, &mut out);
    out.sort();
    out
}

/// An `--output` at or inside `--input` is refused before the run log
/// opens, so the source dataset gains no `logs/` (or anything else), even
/// when the combos file or write mode would be refused too.
#[cfg(feature = "multicombo")]
#[test]
fn multicombo_refuses_an_output_in_the_input_before_the_run_log() {
    let _slot = logging_test_lock();
    let dir = tempfile::tempdir().expect("tempdir");
    let input = dir.path().join("cohort.roar");
    std::fs::create_dir(&input).expect("input dir");
    std::fs::write(input.join("metadata.json"), "{}").expect("metadata");
    let combos = dir.path().join("combos.jsonl");
    std::fs::write(&combos, "not json\n").expect("combos");
    let before = tree(&input);
    let input_arg = input.to_str().expect("utf-8").to_owned();
    for (output, mode) in [
        (input.join("combos.roar"), "error-if-exists"),
        (input.clone(), "overwrite"),
        (input.join("combos.roar"), "append-skip-existing"),
    ] {
        let output = output.to_str().expect("utf-8").to_owned();
        let cli = Cli::try_parse_from([
            "empiroar",
            "experimental",
            "multicombo",
            "--input",
            &input_arg,
            "--combos",
            combos.to_str().expect("utf-8"),
            "--output",
            &output,
            "--write-mode",
            mode,
        ])
        .expect("parse");
        let err = super::run(cli, &super::test_budget(1)).expect_err("refused");
        assert!(
            err.to_string()
                .starts_with(&format!("experimental multicombo: --output '{output}'")),
            "{err}"
        );
        assert_eq!(tree(&input), before, "--input gained a path ({mode})");
    }
}

/// The overlap refusal is logged like a failed run, so an explicit `--log`
/// tee outside `--input` records it, and still nothing appears under
/// `--input`.
#[cfg(feature = "multicombo")]
#[test]
fn multicombo_overlap_refusal_reaches_an_explicit_log_tee() {
    let _slot = logging_test_lock();
    let dir = tempfile::tempdir().expect("tempdir");
    let input = dir.path().join("cohort.roar");
    std::fs::create_dir(&input).expect("input dir");
    let tee = dir.path().join("explicit.log");
    let output = input.join("combos.roar");
    let output = output.to_str().expect("utf-8");
    empiroar_runtime::logging::reset_applied_logging_for_tests();
    let env = empiroar_settings::EnvMap::default();
    let snapshot = empiroar_settings::resolve_settings(empiroar_settings::ResolveInputs {
        env: &env,
        selected: None,
        explicit: empiroar_settings::ExplicitSettings::new()
            .with_log_level(empiroar_settings::LogLevel::Warn)
            .with_log_file(&tee),
        quiet: true,
    })
    .expect("test snapshot");
    empiroar_runtime::logging::init_logging_with(&snapshot).expect("apply the tee");
    let cli = Cli::try_parse_from([
        "empiroar",
        "experimental",
        "multicombo",
        "--input",
        input.to_str().expect("utf-8"),
        "--combos",
        "/nonexistent/combos.jsonl",
        "--output",
        output,
    ])
    .expect("parse");
    let err = super::run(cli, &super::test_budget(1)).expect_err("refused");
    empiroar_runtime::logging::flush_file_tee();
    let text = std::fs::read_to_string(&tee).unwrap_or_else(|err| panic!("{tee:?}: {err}"));
    assert!(text.contains(&err.to_string()), "tee: {text}");
    assert!(
        text.contains(&format!(
            "experimental multicombo: --output '{output}' is inside the --input dataset"
        )),
        "tee: {text}"
    );
    assert_eq!(tree(&input), Vec::<std::path::PathBuf>::new());
}

#[cfg(feature = "multicombo")]
#[test]
fn multicombo_parses_under_experimental_and_lists_in_help() {
    let cli = Cli::try_parse_from([
        "empiroar",
        "experimental",
        "multicombo",
        "--input",
        "in.roar",
        "--combos",
        "combos.jsonl",
        "--output",
        "out.roar",
        "--write-mode",
        "overwrite",
    ])
    .expect("parse");
    let Some(Commands::Experimental(experimental)) = cli.command else {
        panic!("expected experimental");
    };
    #[allow(irrefutable_let_patterns)]
    let crate::cli::args::ExperimentalCommands::Multicombo(args) = experimental.command
    else {
        panic!("expected multicombo");
    };
    assert_eq!(args.combos, "combos.jsonl");
    assert_eq!(
        args.missing_policy,
        empiroar_experimental::multicombo::MissingPolicy::NullIfAmbiguous
    );
    assert!(!args.no_allele_swap_remap);
    assert_eq!(args.write_mode, empiroar_storage::WriteMode::Overwrite);

    let missing = Cli::try_parse_from([
        "empiroar",
        "experimental",
        "multicombo",
        "--input",
        "in.roar",
        "--output",
        "out.roar",
    ]);
    assert!(missing.is_err(), "missing --combos must fail clap");

    let help = Cli::try_parse_from(["empiroar", "experimental", "--help"]);
    let text = help.expect_err("help is a clap error exit").to_string();
    assert!(
        text.contains("multicombo"),
        "experimental help must list multicombo: {text}"
    );
}

/// Parse `argv`, then assert [`run_log_target`] names the expected root
/// and object command. The facade is the one source for log placement;
/// [`open_dispatch_log`] must land on exactly this path.
fn assert_log_target(argv: &[&str], output_root: &str, command: &str) {
    let cli = Cli::try_parse_from(std::iter::once("empiroar").chain(argv.iter().copied()))
        .expect("parse");
    let target = super::dispatch_log::run_log_target(cli.command.as_ref().expect("subcommand"))
        .expect("command writes a log");
    assert_eq!(
        target,
        super::dispatch_log::RunLogTarget {
            output_root: output_root.to_string(),
            command: command.to_string(),
        }
    );
}

#[cfg(feature = "gwas")]
#[test]
fn run_log_target_names_the_plain_gwas_log() {
    assert_log_target(
        &[
            "gwas",
            "--genetic-data",
            "g",
            "--phenotype-data",
            "p",
            "--output",
            "out",
        ],
        "out",
        "gwas",
    );
}

#[cfg(feature = "gwas")]
#[test]
fn run_log_target_names_conditional_gwas() {
    assert_log_target(
        &[
            "gwas-conditional",
            "--genetic-data",
            "g",
            "--phenotype-data",
            "p",
            "--output",
            "out",
        ],
        "out",
        "gwas-conditional",
    );
}

/// A resolved `--meta-method` names the log from the method metadata
/// prefix; an unknown id stays `meta` so the handler error is recorded.
#[cfg(feature = "gwas")]
#[test]
fn run_log_target_uses_the_meta_method_prefix() {
    for (method, prefix) in [("IVW_FE", "meta_ivw_fe"), ("NOT_A_METHOD", "meta")] {
        let cmd = Commands::Meta(meta_args_for_log(
            "out",
            method,
            "00000000-0000-0000-0000-000000000001",
        ));
        let target = super::dispatch_log::run_log_target(&cmd).expect("meta writes a log");
        assert_eq!(
            target,
            super::dispatch_log::RunLogTarget {
                output_root: "out".to_string(),
                command: prefix.to_string(),
            }
        );
    }
}

#[cfg(feature = "causal-inference")]
#[test]
fn run_log_target_names_experimental_mr() {
    assert_log_target(
        &[
            "experimental",
            "mr",
            "--gwas-results",
            "/g",
            "--output",
            "o",
        ],
        "o",
        "experimental-mr",
    );
}

/// A roar ingest writes a dataset directory, so the log lives inside the
/// `--output` itself. An export (`--to vcf` or `--to plink`)
/// writes a file there, so the log goes in the parent.
#[cfg(feature = "convert")]
#[test]
fn run_log_target_places_convert_logs_at_dir_or_parent() {
    assert_log_target(
        &["convert", "--bed-glob", "/g/*.bed", "--output", "/out"],
        "/out",
        "convert",
    );
    // An explicit `--to roar` is the default spelled out: still a dataset
    // directory, so the log lives inside `--output`.
    assert_log_target(
        &[
            "convert", "--from", "roar", "--to", "roar", "--input", "/x", "--output", "/out",
        ],
        "/out",
        "convert",
    );
    assert_log_target(
        &[
            "convert",
            "--from",
            "roar",
            "--to",
            "vcf",
            "--input",
            "/x",
            "--output",
            "/out/b.vcf",
        ],
        "/out",
        "convert",
    );
    assert_log_target(
        &[
            "convert", "--from", "roar", "--to", "plink", "--input", "/x", "--output", "/out/b",
        ],
        "/out",
        "convert",
    );
}

/// A partitioned ld report roots its log at the shard directory; a
/// single-file report parents it, like every sidecar beside it.
#[cfg(feature = "ld")]
#[test]
fn run_log_target_places_ld_logs_at_dir_or_parent() {
    assert_log_target(
        &[
            "ld",
            "--genetic-data",
            "g",
            "--output",
            "/out",
            "--partition-shard-rows",
            "500",
        ],
        "/out",
        "ld",
    );
    assert_log_target(
        &[
            "ld",
            "--genetic-data",
            "g",
            "--output",
            "/out/pairs.parquet",
        ],
        "/out",
        "ld",
    );
}

#[test]
fn run_log_target_is_none_for_commands_without_a_log() {
    assert!(super::dispatch_log::run_log_target(&Commands::Help).is_none());
}

/// Drives one annotation-less tool through [`run`] with missing inputs,
/// then asserts the failed run's log exists in `log_dir` under exactly
/// the caller's canonicalized id. The `--run-id "  wf-1  "` trimming is
/// shared by every tool through the slot helper.
fn assert_run_id_names_the_log(log_root: &std::path::Path, argv: &[&str], object: &str) {
    let mut with_id: Vec<String> = argv.iter().map(|token| (*token).to_string()).collect();
    with_id.extend(["--run-id".to_string(), "  wf-1  ".to_string()]);
    let cli =
        Cli::try_parse_from(std::iter::once("empiroar".to_string()).chain(with_id)).expect("parse");
    let err = super::run(cli, &super::test_budget(1)).expect_err("missing inputs fail the handler");
    assert!(
        !err.to_string().is_empty(),
        "the handler error must name the failure"
    );
    let path = log_root.join("logs").join(object);
    assert!(path.is_file(), "missing {}", path.display());
}

/// The direct slot names the run log for all five tools: convert (roar
/// root and export parent), king, variant-filter, sample and burden.
#[test]
fn explicit_run_id_names_the_log_for_annotation_less_tools() {
    let _slot = logging_test_lock();
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();

    #[cfg(feature = "convert")]
    {
        // Default `--to roar` writes a dataset directory at `--output`,
        // so the log lives inside it.
        let output = root.join("convert-roar").to_string_lossy().into_owned();
        assert_run_id_names_the_log(
            &root.join("convert-roar"),
            &[
                "convert",
                "--bed-glob",
                "/nonexistent/*.bed",
                "--output",
                &output,
            ],
            "convert_run__wf-1.log",
        );

        // An export writes a file at `--output`, so the log lives in the
        // parent directory.
        let out_dir = root.join("out");
        std::fs::create_dir_all(&out_dir).expect("export parent");
        let vcf = out_dir.join("b.vcf").to_string_lossy().into_owned();
        assert_run_id_names_the_log(
            &out_dir,
            &[
                "convert",
                "--from",
                "roar",
                "--to",
                "vcf",
                "--input",
                "/nonexistent/a.roar",
                "--output",
                &vcf,
            ],
            "convert_run__wf-1.log",
        );
    }

    #[cfg(feature = "pca")]
    {
        let output = root.join("king-out").to_string_lossy().into_owned();
        assert_run_id_names_the_log(
            &root.join("king-out"),
            &[
                "king",
                "--genetic-data",
                "/nonexistent/g",
                "--output",
                &output,
            ],
            "king_run__wf-1.log",
        );
    }

    #[cfg(feature = "variant-filter")]
    {
        let output = root.join("vf-out").to_string_lossy().into_owned();
        assert_run_id_names_the_log(
            &root.join("vf-out"),
            &[
                "variant-filter",
                "--input",
                "/nonexistent/in.roar",
                "--output",
                &output,
            ],
            "variant_filter_run__wf-1.log",
        );
    }

    #[cfg(feature = "sample")]
    {
        let output = root.join("sample-out").to_string_lossy().into_owned();
        assert_run_id_names_the_log(
            &root.join("sample-out"),
            &[
                "experimental",
                "sample",
                "--input",
                "/nonexistent/in.roar",
                "--output",
                &output,
            ],
            "sample_run__wf-1.log",
        );
    }

    #[cfg(feature = "burden")]
    {
        let output = root.join("burden-out").to_string_lossy().into_owned();
        assert_run_id_names_the_log(
            &root.join("burden-out"),
            &[
                "experimental",
                "burden",
                "--input",
                "/nonexistent/in",
                "--burdens",
                "/nonexistent/b",
                "--output",
                &output,
            ],
            "burden_run__wf-1.log",
        );
    }
}

/// An omitted direct id is generated by dispatch, written back onto the
/// args, and is the name of the log that was opened.
#[cfg(feature = "convert")]
#[test]
fn omitted_direct_run_id_is_generated_and_written_back() {
    let _slot = logging_test_lock();
    let dir = tempfile::tempdir().expect("tempdir");
    let output = dir.path().join("roar").to_string_lossy().into_owned();
    let mut cli = Cli {
        command: Some(Commands::Convert(args::ConvertArgs::for_bed_glob(
            output,
            "/nonexistent/*.bed",
        ))),
        threads: None,
        settings: None,
        show_effective_settings: false,
        log: None,
        no_log: false,
        quiet: false,
    };

    let session = super::dispatch_log::open_dispatch_log(&mut cli)
        .expect("an omitted id is not invalid")
        .expect("a default run opens a log");
    let Commands::Convert(assigned) = cli.command.as_ref().unwrap() else {
        panic!("convert");
    };
    let id = assigned
        .annotations
        .run_id
        .as_deref()
        .expect("dispatch writes the generated id back onto the args");
    assert!(
        empiroar_runtime::run_metadata::RunId::parse(id).is_ok(),
        "the generated id is canonical"
    );
    super::dispatch_log::finish_dispatch_log(Some(session), &Ok::<(), &str>(()));
    let path = dir
        .path()
        .join("roar")
        .join("logs")
        .join(format!("convert_run__{id}.log"));
    assert!(path.is_file(), "missing {}", path.display());
}

/// An invalid direct override is an `Err(RunIdError)` from dispatch: no
/// handler runs, no path is joined, nothing is created, and the argv
/// entry point exits 1. The raw string stays on the args.
///
/// The argv path accepts process settings before validating the run id.
/// Its logger cannot be reset by the run-log slot lock, so this regression
/// needs a fresh process rather than inheriting another test's immutable
/// logging policy and failing the settings preflight instead.
#[cfg(feature = "convert")]
#[test]
fn invalid_direct_run_id_fails_before_the_handler_and_creates_no_file() {
    const CHILD_ENV: &str = "EMPIROAR_INVALID_DIRECT_RUN_ID_CHILD";
    if std::env::var_os(CHILD_ENV).is_none() {
        let mut command = std::process::Command::new(std::env::current_exe().expect("test binary"));
        // Scrub the resolver's inputs only in the child: changing the
        // parent's environment would race parallel settings tests.
        for name in [
            "EMPIROAR_SETTINGS_FILE",
            "EMPIROAR_THREADS",
            "EMPIROAR_STORAGE_WORKERS",
            "EMPIROAR_BLAS_THREADS",
            "EMPIROAR_LOG_LEVEL",
            "EMPIROAR_LOG_FORMAT",
            "EMPIROAR_LOG_TARGET",
            "EMPIROAR_LOG_FILE",
        ] {
            command.env_remove(name);
        }
        let child = command
            .env(CHILD_ENV, "1")
            .args([
                "--exact",
                "cli::supported_python_command_tests::invalid_direct_run_id_fails_before_the_handler_and_creates_no_file",
                "--nocapture",
            ])
            .output()
            .expect("run-id regression child runs");
        let stdout = String::from_utf8_lossy(&child.stdout);
        let stderr = String::from_utf8_lossy(&child.stderr);
        assert!(
            child.status.success(),
            "run-id child failed: {stdout}{stderr}"
        );
        // A mistyped --exact filter exits successfully without asserting
        // anything; require proof that the existing regression executed.
        assert!(
            stdout.contains("1 passed"),
            "child ran no test: {stdout}{stderr}"
        );
        return;
    }
    let _serial = logging_test_lock();
    for raw in ["../x", ".hidden", &"a".repeat(129), "bad id"] {
        let dir = tempfile::tempdir().expect("tempdir");
        let parent = dir.path().parent().expect("temp parent").to_path_buf();
        let escaped = parent.join("x");
        let escaped_before = escaped.exists();

        let output = dir.path().to_string_lossy().into_owned();
        let mut args = args::ConvertArgs::for_bed_glob(output.clone(), "/nonexistent/*.bed");
        args.annotations.run_id = Some(raw.to_string());
        let mut cli = Cli {
            command: Some(Commands::Convert(args)),
            threads: None,
            settings: None,
            show_effective_settings: false,
            log: None,
            no_log: false,
            quiet: false,
        };

        assert!(
            matches!(
                super::dispatch_log::open_dispatch_log(&mut cli),
                Err(super::dispatch_log::DispatchLogError::RunId(
                    empiroar_runtime::run_metadata::RunIdError::InvalidPathSegment
                ))
            ),
            "invalid run id {raw:?} must be rejected before the handler"
        );
        let Commands::Convert(assigned) = cli.command.as_ref().unwrap() else {
            panic!("convert");
        };
        assert_eq!(
            assigned.annotations.run_id.as_deref(),
            Some(raw),
            "the raw string stays on the args for {raw:?}"
        );

        let entries = std::fs::read_dir(dir.path())
            .expect("temp output dir")
            .collect::<Result<Vec<_>, _>>()
            .expect("read output dir");
        assert!(
            entries.is_empty(),
            "invalid run id {raw:?} created {:?}",
            entries.iter().map(|entry| entry.path()).collect::<Vec<_>>()
        );
        assert!(!dir.path().join("logs").exists());
        assert!(!dir.path().join("x").exists());
        if !escaped_before {
            assert!(
                !escaped.exists(),
                "invalid run id {raw:?} created {}",
                escaped.display()
            );
        }

        // The argv path surfaces the same pre-handler error as exit code 1.
        assert_eq!(
            super::run_from_argv([
                "empiroar",
                "convert",
                "--bed-glob",
                "/nonexistent/*.bed",
                "--output",
                &output,
                "--run-id",
                raw,
            ]),
            1,
            "run_from_argv must exit 1 for {raw:?}"
        );
        assert!(
            !dir.path().join("logs").exists(),
            "the argv path must not create logs for {raw:?}"
        );
    }
}

/// `--no-log` still binds and validates the direct id: a valid one is
/// written back with no `logs/` created, an invalid one still errors.
#[cfg(feature = "convert")]
#[test]
fn no_log_binds_direct_run_id_without_creating_a_log() {
    let _slot = logging_test_lock();
    let dir = tempfile::tempdir().expect("tempdir");
    let output = dir.path().to_string_lossy().into_owned();

    let mut valid = Cli::try_parse_from([
        "empiroar",
        "convert",
        "--bed-glob",
        "/nonexistent/*.bed",
        "--output",
        &output,
        "--no-log",
        "--run-id",
        "wf-1",
    ])
    .expect("parse");
    let session = super::dispatch_log::open_dispatch_log(&mut valid)
        .expect("wf-1 parses")
        .expect("no_log still returns a session");
    let Commands::Convert(assigned) = valid.command.as_ref().unwrap() else {
        panic!("convert");
    };
    assert_eq!(
        assigned.annotations.run_id.as_deref(),
        Some("wf-1"),
        "no_log still binds the caller's id"
    );
    super::dispatch_log::finish_dispatch_log(Some(session), &Ok::<(), &str>(()));
    assert!(
        !dir.path().join("logs").exists(),
        "no_log must not create {{output}}/logs/"
    );

    let mut invalid = Cli::try_parse_from([
        "empiroar",
        "convert",
        "--bed-glob",
        "/nonexistent/*.bed",
        "--output",
        &output,
        "--no-log",
        "--run-id",
        "../x",
    ])
    .expect("parse");
    assert!(
        super::dispatch_log::open_dispatch_log(&mut invalid).is_err(),
        "an invalid id stays an error under --no-log"
    );
    assert!(!dir.path().join("logs").exists());
}

#[cfg(feature = "gwas")]
#[test]
fn dispatch_assigns_one_id_to_the_log_and_the_metadata_writer() {
    let _serial = logging_test_lock();
    let dir = tempfile::tempdir().expect("tempdir");
    let output = dir.path().to_string_lossy().into_owned();
    let args = GwasArgs::with_required_paths("/nonexistent/g", "/nonexistent/p", &output);
    assert!(args.annotations.run_id.is_none());
    let mut cli = Cli {
        command: Some(Commands::Gwas(args)),
        threads: None,
        settings: None,
        show_effective_settings: false,
        log: None,
        no_log: false,
        quiet: false,
    };
    let session = super::dispatch_log::open_dispatch_log(&mut cli)
        .expect("an annotation override never fails dispatch early")
        .expect("a default run opens a log");
    let Commands::Gwas(assigned) = cli.command.as_ref().unwrap() else {
        panic!("gwas");
    };
    let id = assigned
        .annotations
        .run_id
        .as_deref()
        .expect("dispatch writes the id the metadata writer reads");
    let annotations =
        empiroar_runtime::run_metadata::RunAnnotations::try_from(&assigned.annotations)
            .expect("assigned id parses");
    assert_eq!(annotations.resolve_run_id().as_str(), id);

    super::dispatch_log::finish_dispatch_log(Some(session), &Err::<(), _>("boom"));
    let path = dir.path().join("logs").join(format!("gwas_run__{id}.log"));
    let text = std::fs::read_to_string(&path).expect("default run writes the named log");
    assert!(text.contains("run failed: boom"), "{text}");
}

/// An override `RunId::parse` rejects is an error before any path is joined.
/// The raw string stays on the args.
#[cfg(feature = "gwas")]
#[test]
fn invalid_run_id_fails_before_any_file_is_created() {
    let _serial = logging_test_lock();
    for raw in ["../x", ".hidden", &"a".repeat(129), "bad id"] {
        let dir = tempfile::tempdir().expect("tempdir");
        let parent = dir.path().parent().expect("temp parent").to_path_buf();
        let escaped = parent.join("x");
        let escaped_before = escaped.exists();

        let output = dir.path().to_string_lossy().into_owned();
        let mut args = GwasArgs::with_required_paths("/nonexistent/g", "/nonexistent/p", &output);
        args.annotations.run_id = Some(raw.to_string());
        let mut cli = Cli {
            command: Some(Commands::Gwas(args)),
            threads: None,
            log: None,
            no_log: false,
            quiet: false,
            settings: None,
            show_effective_settings: false,
        };

        assert!(
            matches!(
                super::dispatch_log::open_dispatch_log(&mut cli),
                Err(super::dispatch_log::DispatchLogError::RunId(
                    empiroar_runtime::run_metadata::RunIdError::InvalidPathSegment
                ))
            ),
            "invalid run id {raw:?} must be rejected before the handler"
        );

        let Commands::Gwas(assigned) = cli.command.as_ref().unwrap() else {
            panic!("gwas");
        };
        assert_eq!(assigned.annotations.run_id.as_deref(), Some(raw));
        assert!(
            empiroar_runtime::run_metadata::RunAnnotations::try_from(&assigned.annotations)
                .is_err(),
            "the raw override must still fail RunAnnotations for {raw:?}"
        );

        let entries = std::fs::read_dir(dir.path())
            .expect("temp output dir")
            .collect::<Result<Vec<_>, _>>()
            .expect("read output dir");
        assert!(
            entries.is_empty(),
            "invalid run id {raw:?} created {:?}",
            entries.iter().map(|entry| entry.path()).collect::<Vec<_>>()
        );
        assert!(!dir.path().join("x").exists());
        assert!(!dir.path().join("logs").exists());
        if !escaped_before {
            assert!(
                !escaped.exists(),
                "invalid run id {raw:?} created {}",
                escaped.display()
            );
        }
    }
}

#[cfg(feature = "gwas")]
#[test]
fn explicit_run_id_opens_the_named_log_and_is_stored() {
    let _serial = logging_test_lock();
    let dir = tempfile::tempdir().expect("tempdir");
    let output = dir.path().to_string_lossy().into_owned();
    let mut args = GwasArgs::with_required_paths("/nonexistent/g", "/nonexistent/p", &output);
    args.annotations.run_id = Some("  run-1  ".to_string());
    let mut cli = Cli {
        command: Some(Commands::Gwas(args)),
        threads: None,
        log: None,
        no_log: false,
        quiet: false,
        settings: None,
        show_effective_settings: false,
    };

    let session = super::dispatch_log::open_dispatch_log(&mut cli)
        .expect("an annotation override never fails dispatch early")
        .expect("a valid explicit id opens a log");
    let Commands::Gwas(assigned) = cli.command.as_ref().unwrap() else {
        panic!("gwas");
    };
    assert_eq!(assigned.annotations.run_id.as_deref(), Some("run-1"));
    super::dispatch_log::finish_dispatch_log(Some(session), &Ok::<(), &str>(()));

    // The opened session must land on exactly the facade's target: the
    // dispatch path and the Python resolver run the same code.
    let target = super::dispatch_log::run_log_target(cli.command.as_ref().unwrap())
        .expect("gwas has a target");
    assert_eq!(target.command, "gwas");
    let path = std::path::Path::new(&target.output_root).join("logs").join(
        empiroar_runtime::run_log::run_log_object_name(&target.command, "run-1"),
    );
    assert!(path.is_file(), "missing {}", path.display());
}

#[cfg(feature = "gwas")]
#[test]
fn meta_log_uses_the_method_metadata_prefix() {
    assert_meta_log_name("IVW_FE", "meta_ivw_fe", "fe boom");
    assert_meta_log_name("IVW_RE_DL", "meta_ivw_re_dl", "re boom");
    assert_meta_log_name("NOT_A_METHOD", "meta", "unknown boom");
}

#[cfg(feature = "gwas")]
fn assert_meta_log_name(method_id: &str, log_prefix: &str, error: &str) {
    let _slot = logging_test_lock();
    let dir = tempfile::tempdir().expect("tempdir");
    let output = dir.path().to_string_lossy().into_owned();
    let run_id = "00000000-0000-0000-0000-0000000000aa";
    let mut cli = Cli {
        command: Some(Commands::Meta(meta_args_for_log(
            &output, method_id, run_id,
        ))),
        threads: None,
        log: None,
        no_log: false,
        quiet: false,
        settings: None,
        show_effective_settings: false,
    };
    assert_eq!(
        super::command_span_name(cli.command.as_ref().unwrap()),
        "meta"
    );
    let session = super::dispatch_log::open_dispatch_log(&mut cli)
        .expect("a preset meta id parses")
        .expect("meta opens a run log");
    super::dispatch_log::finish_dispatch_log(Some(session), &Err::<(), _>(error));
    let path = dir
        .path()
        .join("logs")
        .join(format!("{log_prefix}_run__{run_id}.log"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!(
            "expected {path:?} for method {method_id} ({err}); logs={:?}",
            std::fs::read_dir(dir.path().join("logs"))
                .map(|entries| {
                    entries
                        .filter_map(|entry| entry.ok())
                        .map(|entry| entry.file_name())
                        .collect::<Vec<_>>()
                })
                .ok()
        )
    });
    assert!(text.contains(&format!("run failed: {error}")), "{text}");
    assert!(
        !dir.path()
            .join("logs")
            .join(format!("meta_run__{run_id}.log"))
            .exists()
            || log_prefix == "meta",
        "a resolved method must not also write the generic meta log"
    );
}

#[cfg(feature = "gwas")]
fn meta_args_for_log(output: &str, method_id: &str, run_id: &str) -> MetaArgs {
    MetaArgs {
        gwas_output: "/nonexistent/gwas".into(),
        output: output.into(),
        cohorts: None,
        meta_method: method_id.into(),
        min_cohorts: 2,
        min_cohort_mcc: 5,
        min_mcc: 0,
        min_mac: 100,
        regression_types: "LogisticRegression,FirthRegression,ScoreTest,SPA,LinearRegression"
            .into(),
        require_all_cohorts: false,
        allow_missing_headline_columns: false,
        compaction_workers: 2,
        target_chromosomes: None,
        phenotypes: None,
        phenotype_list: None,
        working_dir: "/tmp/empiroar/meta".into(),
        write_mode: empiroar_storage::WriteMode::ErrorIfExists,
        annotations: args::RunAnnotationArgs {
            run_id: Some(run_id.into()),
            ..args::RunAnnotationArgs::default()
        },
        resource_profile: false,
        resource_profile_interval: 10.0,
        resource_profile_output_timeseries: None,
        occurrences: std::collections::BTreeSet::new(),
        threads_explicit: false,
        from_python: false,
    }
}

#[cfg(feature = "gwas")]
#[test]
fn no_log_skips_the_run_log_but_still_assigns_the_run_id() {
    let _slot = logging_test_lock();
    let dir = tempfile::tempdir().expect("tempdir");
    let output = dir.path().to_string_lossy().into_owned();
    let mut cli = Cli {
        command: Some(Commands::Gwas(args::GwasArgs::with_required_paths(
            "/nonexistent/g",
            "/nonexistent/p",
            &output,
        ))),
        threads: None,
        log: None,
        no_log: true,
        quiet: false,
        settings: None,
        show_effective_settings: false,
    };
    let session = super::dispatch_log::open_dispatch_log(&mut cli)
        .expect("an omission generates an id")
        .expect("no_log still returns a session");
    let Commands::Gwas(assigned) = cli.command.as_ref().unwrap() else {
        panic!("gwas");
    };
    let id = assigned
        .annotations
        .run_id
        .as_deref()
        .expect("the metadata sidecar still needs its run id");
    assert!(
        empiroar_runtime::run_metadata::RunAnnotations::try_from(&assigned.annotations).is_ok(),
        "assigned id parses"
    );
    super::dispatch_log::finish_dispatch_log(Some(session), &Ok::<(), &str>(()));
    assert!(
        !dir.path()
            .join("logs")
            .join(format!("gwas_run__{id}.log"))
            .exists(),
        "no_log must not create the per-run log"
    );
    assert!(!dir.path().join("logs").exists());
}

#[cfg(feature = "gwas")]
#[test]
fn a_remote_log_flag_does_not_create_a_local_scheme_directory() {
    let _slot = logging_test_lock();
    let dir = tempfile::tempdir().expect("tempdir");
    let previous = std::env::current_dir().expect("cwd");
    std::env::set_current_dir(dir.path()).expect("chdir");
    let output = dir.path().join("out");
    std::fs::create_dir(&output).expect("output");
    // The output directory only needs to exist for the chdir guard; the
    // run itself never dispatches (the refusal happens at logging init).
    let _args = args::GwasArgs::with_required_paths(
        "/nonexistent/g",
        "/nonexistent/p",
        output.to_string_lossy().as_ref(),
    );
    // A remote `--log` (the explicit tier of `logging.file`) is refused
    // by name through the settings owner; nothing is installed.
    empiroar_runtime::logging::reset_applied_logging_for_tests();
    let env = empiroar_settings::EnvMap::default();
    let snapshot = empiroar_settings::resolve_settings(empiroar_settings::ResolveInputs {
        env: &env,
        selected: None,
        explicit: empiroar_settings::ExplicitSettings::new()
            .with_log_file(std::path::Path::new("gs://bucket/log.txt")),
        quiet: false,
    })
    .expect("resolution succeeds; the refusal is at apply time");
    let error = empiroar_runtime::logging::init_logging_with(&snapshot)
        .expect_err("a remote log file is refused by name");
    assert!(
        matches!(
            error,
            empiroar_runtime::logging::LoggingInitError::RemoteLogFile { .. }
        ),
        "{error}"
    );
    assert!(
        empiroar_runtime::logging::filter_banner().contains("not initialized"),
        "nothing is applied after the refusal"
    );
    // The env tier refuses the same way (best-effort print, no install).
    std::env::remove_var("EMPIROAR_LOG_FILE");
    std::env::set_var("EMPIROAR_LOG_FILE", "s3://bucket/x");
    let env: empiroar_settings::EnvMap = [("EMPIROAR_LOG_FILE", "s3://bucket/x")]
        .into_iter()
        .collect();
    let snapshot = empiroar_settings::resolve_settings(empiroar_settings::ResolveInputs {
        env: &env,
        selected: None,
        explicit: empiroar_settings::ExplicitSettings::new(),
        quiet: false,
    })
    .expect("resolution succeeds; the refusal is at apply time");
    let error = empiroar_runtime::logging::init_logging_with(&snapshot)
        .expect_err("a remote env log file is refused by name");
    assert!(
        matches!(
            error,
            empiroar_runtime::logging::LoggingInitError::RemoteLogFile { .. }
        ),
        "{error}"
    );
    std::env::remove_var("EMPIROAR_LOG_FILE");
    std::env::set_current_dir(&previous).expect("restore cwd");
    assert!(
        !dir.path().join("gs:").exists() && !std::path::Path::new("gs:").exists(),
        "gs:// --log must not create a local gs: directory"
    );
    assert!(
        !dir.path().join("s3:").exists() && !std::path::Path::new("s3:").exists(),
        "EMPIROAR_LOG_FILE=s3:// must not create a local s3: directory"
    );
}

#[cfg(all(feature = "convert", feature = "ld"))]
#[test]
fn file_valued_output_logs_beside_the_file_not_inside_it() {
    let convert = [
        "empiroar",
        "convert",
        "--from",
        "roar",
        "--to",
        "vcf",
        "-i",
        "a.roar",
        "-o",
        "out/b.vcf",
    ];
    let cli = Cli::try_parse_from(convert).expect("convert parses");
    let Commands::Convert(args) = cli.command.as_ref().unwrap() else {
        panic!("convert");
    };
    assert_eq!(
        super::dispatch_log::log_output_root(&Commands::Convert(args.clone())).as_deref(),
        Some("out")
    );

    let plink = [
        "empiroar",
        "convert",
        "--to",
        "plink",
        "-i",
        "a.roar",
        "-o",
        "out/prefix",
    ];
    let cli = Cli::try_parse_from(plink).expect("plink export parses");
    let Commands::Convert(args) = cli.command.as_ref().unwrap() else {
        panic!("convert");
    };
    assert_eq!(
        super::dispatch_log::log_output_root(&Commands::Convert(args.clone())).as_deref(),
        Some("out")
    );

    let ingest = [
        "empiroar",
        "convert",
        "--from",
        "vcf",
        "--vcf",
        "in.vcf",
        "-o",
        "out/a.roar",
    ];
    let cli = Cli::try_parse_from(ingest).expect("ingest parses");
    let Commands::Convert(args) = cli.command.as_ref().unwrap() else {
        panic!("convert");
    };
    assert_eq!(
        super::dispatch_log::log_output_root(&Commands::Convert(args.clone())).as_deref(),
        Some("out/a.roar")
    );

    let ld = [
        "empiroar",
        "ld",
        "--genetic-data",
        "g.roar",
        "-o",
        "out/pairs.parquet",
    ];
    let cli = Cli::try_parse_from(ld).expect("ld parses");
    let Commands::Ld(args) = cli.command.as_ref().unwrap() else {
        panic!("ld");
    };
    assert_eq!(
        super::dispatch_log::log_output_root(&Commands::Ld(args.clone())).as_deref(),
        Some("out")
    );

    let sharded = [
        "empiroar",
        "ld",
        "--genetic-data",
        "g.roar",
        "-o",
        "out/pairs.parquet",
        "--partition-shard-rows",
        "10",
    ];
    let cli = Cli::try_parse_from(sharded).expect("sharded ld parses");
    let Commands::Ld(args) = cli.command.as_ref().unwrap() else {
        panic!("ld");
    };
    assert_eq!(
        super::dispatch_log::log_output_root(&Commands::Ld(args.clone())).as_deref(),
        Some("out/pairs.parquet")
    );
}

/// Opening the session, not only computing the root string, must create
/// `out/logs/` beside the file and must not turn the file path into a
/// directory. A trailing slash and a remote export use the same parent.
#[cfg(all(feature = "convert", feature = "ld"))]
#[test]
fn opening_a_file_valued_output_creates_logs_beside_the_file() {
    let _serial = logging_test_lock();
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("out");
    std::fs::create_dir_all(&out).expect("out");
    let vcf = out.join("b.vcf");
    let vcf_arg = vcf.to_string_lossy().into_owned();
    let convert = [
        "empiroar", "convert", "--from", "roar", "--to", "vcf", "-i", "a.roar", "-o", &vcf_arg,
    ];
    let mut cli = Cli::try_parse_from(convert).expect("convert parses");
    let session = super::dispatch_log::open_dispatch_log(&mut cli)
        .expect("an omission generates an id")
        .expect("export opens a log");
    super::dispatch_log::finish_dispatch_log(Some(session), &Ok::<(), &str>(()));
    assert!(out.join("logs").is_dir(), "export log lives beside the vcf");
    assert!(
        !vcf.exists(),
        "opening the log must not create the vcf path as a directory"
    );

    let parquet = out.join("pairs.parquet");
    let parquet_arg = format!("{}/", parquet.to_string_lossy());
    let ld = [
        "empiroar",
        "ld",
        "--genetic-data",
        "g.roar",
        "-o",
        &parquet_arg,
        "--run-id",
        "ld-slash",
    ];
    let mut cli = Cli::try_parse_from(ld).expect("ld parses");
    let session = super::dispatch_log::open_dispatch_log(&mut cli)
        .expect("ld-slash parses")
        .expect("ld opens a log");
    super::dispatch_log::finish_dispatch_log(Some(session), &Ok::<(), &str>(()));
    assert!(
        out.join("logs").join("ld_run__ld-slash.log").is_file(),
        "a trailing slash still parents to the directory that holds the file"
    );
    assert!(
        !parquet.exists(),
        "opening the log must not create pairs.parquet/"
    );

    fn assert_remote_export_owns_session(output: &str) {
        let remote = [
            "empiroar", "convert", "--from", "roar", "--to", "vcf", "-i", "a.roar", "-o", output,
        ];
        let mut cli = Cli::try_parse_from(remote).expect("remote export parses");
        assert_eq!(
            super::dispatch_log::log_output_root(cli.command.as_ref().unwrap()).as_deref(),
            Some("gs://bucket/dir"),
            "export {output} parents to the directory that holds the object"
        );
        // The published object is `{parent}/logs/convert_run__{id}.log`.
        // Convert has no sidecar, so the id is the one dispatch assigns
        // before open. A cloud open lists `logs/{object}.d/` on the real
        // bucket; this test has no bucket, and a 403 there must refuse
        // rather than hide `part-000001.log`. The owned session is proved
        // on the local opens above. This arm proves the remote key.
        let command = cli.command.as_mut().expect("convert command");
        let run_id = super::dispatch_log::assign_dispatch_run_id(command)
            .expect("generated convert id parses")
            .expect("convert carries annotations");
        let object = empiroar_runtime::run_log::run_log_object_name("convert", &run_id);
        assert_eq!(
            format!("gs://bucket/dir/logs/{object}"),
            format!("gs://bucket/dir/logs/convert_run__{run_id}.log")
        );
    }

    assert_remote_export_owns_session("gs://bucket/dir/exp.vcf.gz");
    assert_remote_export_owns_session("gs://bucket/dir/exp.vcf.gz/");
    assert!(!std::path::Path::new("gs:").exists());
    assert!(!dir.path().join("gs:").exists());
}

#[cfg(feature = "pca")]
#[test]
fn grm_gather_writes_its_run_log_under_the_output_directory() {
    let _slot = logging_test_lock();
    let dir = tempfile::tempdir().expect("tempdir");
    let output = dir.path().to_string_lossy().into_owned();
    let mut cli = Cli {
        command: Some(Commands::GrmGather(
            args::GrmGatherArgs::with_required_paths("/nonexistent/grm", "/nonexistent/g", &output),
        )),
        threads: None,
        log: None,
        no_log: false,
        quiet: false,
        settings: None,
        show_effective_settings: false,
    };
    assert_eq!(
        super::dispatch_log::log_output_root(cli.command.as_ref().unwrap()).as_deref(),
        Some(output.as_str())
    );
    let session = super::dispatch_log::open_dispatch_log(&mut cli)
        .expect("an omission generates an id")
        .expect("grm-gather opens a run log");
    super::dispatch_log::finish_dispatch_log(Some(session), &Err::<(), _>("gather boom"));
    let logs = dir.path().join("logs");
    let log_file = std::fs::read_dir(&logs)
        .expect("grm-gather creates logs/ under --output")
        .find_map(|entry| {
            let path = entry.ok()?.path();
            let name = path.file_name()?.to_str()?.to_string();
            name.starts_with("grm_gather_run__").then_some(path)
        })
        .expect("logs/grm_gather_run__{id}.log");
    let text = std::fs::read_to_string(&log_file).expect("gather log is readable");
    assert!(text.contains("run failed: gather boom"), "{text}");
}

/// A width with a memory budget is refused before the dispatch log opens:
/// nothing is created under `--output`, for every GWAS command.
#[cfg(feature = "gwas")]
#[test]
fn gwas_commands_refuse_a_width_with_a_budget_before_the_dispatch_log() {
    let dir = tempfile::tempdir().expect("temp dir");
    let output = dir.path().join("out");
    let output_arg = output.to_string_lossy().into_owned();
    let shared = [
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "--phenotypes",
        "bmi",
        "--output",
        output_arg.as_str(),
    ];
    let argvs: [Vec<&str>; 3] = [
        [&["empiroar", "gwas"][..], &shared].concat(),
        [
            &["empiroar", "gwas-conditional"][..],
            &shared,
            &["--region", "chr1:1-1000"],
        ]
        .concat(),
        [
            &["empiroar", "gwas-conditional-loci"][..],
            &shared,
            &["--gwas-output", "g_out"],
        ]
        .concat(),
    ];
    for argv in argvs {
        let mut cli = Cli::try_parse_from(&argv).expect("parse");
        let gwas = match cli.command.as_mut().expect("a command") {
            Commands::Gwas(args) => args,
            Commands::GwasConditional(args) => &mut args.gwas,
            Commands::GwasConditionalLoci(args) => &mut args.gwas,
            _ => unreachable!("a GWAS command"),
        };
        gwas.phenotype_batch_size = Some(8);
        gwas.memory_budget = Some("48".parse().expect("budget"));
        let refusal = super::dispatch_log::open_dispatch_log(&mut cli)
            .err()
            .expect("refused before the log opens");
        assert!(
            refusal.to_string().contains("exclusive"),
            "{argv:?}: {refusal}"
        );
        assert!(!output.exists(), "{argv:?} created {}", output.display());
    }
}
