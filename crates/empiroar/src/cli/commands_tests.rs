#[cfg(test)]
mod tests {
    use crate::cli::args::{ConvertArgs, GwasArgs};
    use crate::cli::commands::report_alignment::assert_alignment;
    use crate::cli::commands::{convert_config_from_args, gwas_config_from_args};
    use clap::{CommandFactory, Parser};
    use empiroar_settings::{Source, Sourced};

    /// An explicit-tier resolved thread budget — the shape every mapping
    /// takes (these tests assert non-thread fields, so
    /// any budget keeps them meaningful).
    fn resolved(count: u32) -> Sourced<u32> {
        Sourced::new(count, Source::Explicit)
    }

    use empiroar_convert::run::{ConvertConfig, ConvertInputFormat, ConvertOutputFormat};
    use empiroar_core::phenotype::CaseCountGate;
    use empiroar_gwas::run::{
        resolve_compaction_workers, GwasConfig, DEFAULT_COMPACTION_WORKER_CAP,
    };
    use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
    use empiroar_identity::variant_utils::RegionalInterval;
    use empiroar_storage::WriteMode;

    /// Flattened so `GwasArgs` can be parsed in isolation (same flags as the `gwas` subcommand).
    #[derive(Parser)]
    struct GwasTestCli {
        #[command(flatten)]
        g: GwasArgs,
    }

    /// Flattened so `ConvertArgs` can be parsed in isolation.
    #[derive(Parser)]
    struct ConvertTestCli {
        #[command(flatten)]
        c: ConvertArgs,
    }

    fn gwas_config(argv: &[&str]) -> GwasConfig {
        gwas_config_from_args(
            GwasTestCli::try_parse_from(std::iter::once("gwas").chain(argv.iter().copied()))
                .expect("gwas clap")
                .g,
            &resolved(2),
        )
        .expect("gwas config")
    }

    fn strategy_from(argv: &[&str]) -> empiroar_gwas::GwasStrategyReport {
        let full: Vec<&str> = std::iter::once("gwas")
            .chain(argv.iter().copied())
            .collect();
        let parsed = GwasTestCli::try_parse_from(&full).expect("parse");
        let matches = GwasTestCli::command()
            .try_get_matches_from(&full)
            .expect("matches");
        let mut args = parsed.g;
        args.set_occurrences(&matches, false);
        let config = gwas_config_from_args(args.clone(), &resolved(1)).expect("config");
        empiroar_gwas::GwasStrategyReport::from_invocation(&empiroar_gwas::GwasInvocation {
            config,
            explicit: args.occurrences,
            source: empiroar_runtime::parameter_report::ParameterSource::Cli,
            threads_explicit: args.threads_explicit,
            output_schema_allow_partial: args.output_schema_allow_partial,
            variant_list_source: None,
            variant_list_id_count: None,
        })
    }

    const SPA_ARGV: [&str; 8] = [
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "--covariate-data",
        "c.parquet",
        "--output",
        "out",
    ];

    fn spa_strategy(extra: &[&str]) -> empiroar_gwas::GwasStrategyReport {
        strategy_from(&[&SPA_ARGV[..], extra].concat())
    }

    fn convert_config(argv: &[&str]) -> ConvertConfig {
        convert_config_from_args(
            ConvertTestCli::try_parse_from(std::iter::once("convert").chain(argv.iter().copied()))
                .expect("convert clap")
                .c,
            &resolved(2),
        )
        .expect("convert config")
    }

    fn write_temp_variant_list_file(test_name: &str) -> String {
        let path = std::env::temp_dir().join(format!(
            "empiroar_variant_list_{}_{}.txt",
            test_name,
            std::process::id()
        ));
        std::fs::write(&path, "chr1:1:A:T\n").expect("write temp variant list");
        path.to_str().unwrap().to_string()
    }

    /// Parse `empiroar convert ... <retired_flag>` through the production
    /// top-level parser and require clap itself to refuse it.
    ///
    /// Going through `Cli` (not the flattened `ConvertTestCli`) matches what the
    /// shipped binary parses. The input path never exists and the output is a
    /// placeholder: the refusal must come from the parser, before any
    /// configuration mapping, I/O, log initialization or output creation.
    fn assert_retired_convert_flag_is_an_unknown_argument(retired_flag: &str) {
        use crate::cli::Cli;
        use clap::error::ErrorKind;

        let outcome = Cli::try_parse_from([
            "empiroar",
            "convert",
            "--input",
            "missing.roar",
            "--output",
            "unused-output",
            retired_flag,
        ]);
        let Err(err) = outcome else {
            panic!("{retired_flag} must not parse, but clap accepted it");
        };
        assert_eq!(
            err.kind(),
            ErrorKind::UnknownArgument,
            "{retired_flag}: {err}"
        );
        assert!(err.to_string().contains(retired_flag), "{err}");
    }

    /// A helper that maps argv to the error string, for the several mode-matrix
    /// refusals below that differ only in what they refuse.
    fn convert_config_error(argv: &[&str]) -> String {
        convert_config_from_args(
            ConvertTestCli::try_parse_from(std::iter::once("convert").chain(argv.iter().copied()))
                .expect("convert clap")
                .c,
            &resolved(2),
        )
        .expect_err("expected the mode matrix to refuse this combination")
        .to_string()
    }

    const BGEN_INGEST: &[&str] = &["--from", "bgen", "--bgen", "x.bgen", "-o", "out.roar"];

    fn bgen_with<'a>(extra: &[&'a str]) -> Vec<&'a str> {
        BGEN_INGEST.iter().chain(extra).copied().collect()
    }

    fn gwas_with_filters(extra: &[&str]) -> GwasConfig {
        let mut argv: Vec<&str> = vec![
            "--genetic-data",
            "g.roar",
            "--phenotype-data",
            "p.parquet",
            "-o",
            "out",
        ];
        argv.extend_from_slice(extra);
        gwas_config(&argv)
    }

    const GWAS_REQUIRED: [&str; 6] = [
        "--genetic-data",
        "g.roar",
        "--phenotype-data",
        "p.parquet",
        "--output",
        "out",
    ];

    fn gwas_config_with(extra: &[&str]) -> GwasConfig {
        gwas_config(&[&GWAS_REQUIRED[..], extra].concat())
    }

    #[test]
    fn missing_loco_offsets_fail_unless_the_flag_allows_them() {
        assert!(!gwas_config_with(&[]).allow_missing_loco_offsets);
        assert!(gwas_config_with(&["--allow-missing-loco-offsets"]).allow_missing_loco_offsets);
    }

    #[test]
    fn gwas_target_chromosomes_are_canonicalized() {
        let config = gwas_config_with(&["--target-chromosomes", "21, chr1,X"]);
        assert_eq!(
            config.chromosomes,
            vec!["chr21".to_string(), "chr1".to_string(), "chrX".to_string()]
        );
    }

    #[test]
    fn gwas_target_chromosomes_reject_an_unknown_token() {
        let message = gwas_config_error(&["--target-chromosomes", "chr1,chrUn"]);
        assert!(message.contains("'chrUn'"), "{message}");
    }

    /// WGR `--block-size` and sample-qc and variant-qc `--batch-size` refuse
    /// 0 at parse time.
    #[test]
    fn wgr_and_qc_sizes_must_hold_a_variant() {
        for argv in [
            ["empiroar", "wgr", "--block-size", "0"],
            ["empiroar", "sample-qc", "--batch-size", "0"],
            ["empiroar", "variant-qc", "--batch-size", "0"],
        ] {
            let refused = crate::cli::Cli::try_parse_from(argv)
                .err()
                .expect("a size of 0 is refused");
            assert_eq!(
                refused.kind(),
                clap::error::ErrorKind::ValueValidation,
                "{argv:?}: {refused}"
            );
            assert!(refused.to_string().contains(argv[2]), "{refused}");
        }
    }

    #[test]
    fn gwas_block_size_must_hold_a_variant() {
        let parse = |size: &str| {
            GwasTestCli::try_parse_from(
                std::iter::once("gwas")
                    .chain(GWAS_REQUIRED)
                    .chain(["--block-size", size]),
            )
        };
        let refused = parse("0").err().expect("--block-size 0 is refused");
        assert!(refused.to_string().contains("--block-size"), "{refused}");
        assert_eq!(parse("1").expect("1 parses").g.block_size, 1);
    }

    fn gwas_config_error(extra: &[&str]) -> String {
        gwas_config_from_args(
            GwasTestCli::try_parse_from(
                std::iter::once("gwas")
                    .chain(GWAS_REQUIRED)
                    .chain(extra.iter().copied()),
            )
            .expect("gwas clap")
            .g,
            &resolved(2),
        )
        .expect_err("config must be refused")
        .to_string()
    }

    include!("commands_tests/meta_min_cohorts.rs");
    include!("commands_tests/convert_ingest.rs");
    include!("commands_tests/convert_export.rs");
    include!("commands_tests/gwas_strategy.rs");
    include!("commands_tests/gwas_filters.rs");
    include!("commands_tests/gwas_filters_correction.rs");
    include!("commands_tests/variant_qc.rs");
}
