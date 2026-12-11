//! Falsifiable tests for the `*_config_from_args` builders that map parsed
//! clap args onto domain configs (WGR, LD-prune, PCA, projection, variant
//! filter, variant QC, stepwise-conditional GWAS) plus the shared
//! `parse_chromosomes_from_opt` helper.
//!
//! The plain GWAS and Convert builders are covered separately in
//! `commands_tests.rs`.
//!
//! Pattern (mirrors `commands_tests.rs`): a local `#[derive(Parser)]` wrapper
//! `#[command(flatten)]`s the target `*Args` so it can be parsed in isolation
//! with the same flags as the real subcommand; each test then asserts an exact
//! config field value or a specific error message — never a smoke/type check.
#[cfg(test)]
mod tests {
    use crate::cli::args::{
        GrmArgs, LdPruneArgs, PcaArgs, ProjectArgs, SampleQcArgs, VariantFilterArgs, VariantQcArgs,
        WgrArgs,
    };
    #[cfg(feature = "causal-inference")]
    use crate::cli::commands::mr_configs_from_args;
    use crate::cli::commands::report_alignment::assert_alignment;
    use crate::cli::commands::{
        grm_config_from_args, ld_prune_config_from_args, pca_config_from_args,
        projection_config_from_args, sample_qc_config_from_args, variant_filter_config_from_args,
        variant_qc_config_from_args, wgr_config_from_args,
    };
    use crate::cli::common::parse_chromosomes_from_opt;
    use crate::cli::Cli;
    use clap::{CommandFactory, Parser};
    use empiroar_settings::{Source, Sourced};

    /// An explicit-tier resolved thread budget — the shape every mapping
    /// takes. The old tests passed `Some(n)` / `None`
    /// options; the sites that passed `None` asserted nothing about threads,
    /// so any budget keeps them meaningful.
    fn resolved(count: u32) -> Sourced<u32> {
        Sourced::new(count, Source::Explicit)
    }

    use empiroar_core::phenotype::CaseCountGate;
    use empiroar_genetic_utils::{
        GrmComputeMode, GrmOutputFormat, MissingnessMode, PcaSolverKind, ScoreScaling,
    };
    use empiroar_storage::WriteMode;
    use empiroar_variant_ops::run::SampleSetConfig;
    use empiroar_wgr::{GramStrategy, Level0Schedule};

    // --- flatten-parse wrappers ------------------------------------------------

    #[cfg(feature = "causal-inference")]
    #[derive(Parser, Debug)]
    struct MrTestCli {
        #[command(flatten)]
        a: crate::cli::args::MrArgs,
    }
    #[cfg(feature = "causal-inference")]
    fn parse_mr(argv: &[&str]) -> crate::cli::args::MrArgs {
        let mut full = vec!["test"];
        full.extend_from_slice(argv);
        MrTestCli::parse_from(full).a
    }

    #[derive(Parser)]
    struct WgrTestCli {
        #[command(flatten)]
        a: WgrArgs,
    }
    #[derive(Parser, Debug)]
    struct LdPruneTestCli {
        #[command(flatten)]
        a: LdPruneArgs,
    }
    #[derive(Parser)]
    struct PcaTestCli {
        #[command(flatten)]
        a: PcaArgs,
    }
    #[derive(Parser)]
    struct ProjectTestCli {
        #[command(flatten)]
        a: ProjectArgs,
    }
    #[derive(Parser)]
    struct GrmTestCli {
        #[command(flatten)]
        a: GrmArgs,
    }
    #[derive(Parser)]
    struct VariantFilterTestCli {
        #[command(flatten)]
        a: VariantFilterArgs,
    }
    #[derive(Parser)]
    struct VariantQcTestCli {
        #[command(flatten)]
        a: VariantQcArgs,
    }
    #[derive(Parser)]
    struct SampleQcTestCli {
        #[command(flatten)]
        a: SampleQcArgs,
    }

    fn parse_wgr(argv: &[&str]) -> WgrArgs {
        WgrTestCli::try_parse_from(std::iter::once("wgr").chain(argv.iter().copied()))
            .expect("wgr clap parse")
            .a
    }
    fn parse_ld_prune(argv: &[&str]) -> LdPruneArgs {
        LdPruneTestCli::try_parse_from(std::iter::once("ld-prune").chain(argv.iter().copied()))
            .expect("ld-prune clap parse")
            .a
    }
    fn parse_pca(argv: &[&str]) -> PcaArgs {
        PcaTestCli::try_parse_from(std::iter::once("pca").chain(argv.iter().copied()))
            .expect("pca clap parse")
            .a
    }

    fn parse_project(argv: &[&str]) -> ProjectArgs {
        ProjectTestCli::try_parse_from(std::iter::once("project").chain(argv.iter().copied()))
            .expect("project clap parse")
            .a
    }
    fn parse_grm(argv: &[&str]) -> GrmArgs {
        GrmTestCli::try_parse_from(std::iter::once("grm").chain(argv.iter().copied()))
            .expect("grm clap parse")
            .a
    }
    fn parse_variant_filter(argv: &[&str]) -> VariantFilterArgs {
        VariantFilterTestCli::try_parse_from(
            std::iter::once("variant-filter").chain(argv.iter().copied()),
        )
        .expect("variant-filter clap parse")
        .a
    }
    fn parse_variant_qc(argv: &[&str]) -> VariantQcArgs {
        VariantQcTestCli::try_parse_from(std::iter::once("variant-qc").chain(argv.iter().copied()))
            .expect("variant-qc clap parse")
            .a
    }
    fn parse_sample_qc(argv: &[&str]) -> SampleQcArgs {
        SampleQcTestCli::try_parse_from(std::iter::once("sample-qc").chain(argv.iter().copied()))
            .expect("sample-qc clap parse")
            .a
    }

    /// Minimal required WGR args (paths + at least one phenotype) so individual
    /// tests only need to add the flag under test.
    fn wgr_required() -> Vec<&'static str> {
        vec![
            "--genetic-data",
            "g.roar",
            "--phenotype-data",
            "p.parquet",
            "--covariate-data",
            "c.parquet",
            "-o",
            "out",
            "--phenotypes",
            "PH1",
        ]
    }

    /// Parameter entries equal `analysis_specific.parameters`. Input entries
    /// equal `analysis_specific.inputs`, with a null standing in for a key the
    /// sidecar omits when empty. `skip` names values that depend on a thread
    /// count the two builders resolve differently.
    fn assert_report_matches_sidecar(
        report: &empiroar_runtime::parameter_report::ParameterReport,
        metadata: &serde_json::Value,
        skip: &[&str],
    ) {
        let parameters = metadata["parameters"].as_object().expect("parameters");
        for (name, value) in parameters {
            if skip.contains(&name.as_str()) {
                continue;
            }
            let entry = report
                .entries()
                .iter()
                .find(|entry| entry.name() == name)
                .unwrap_or_else(|| panic!("missing parameter {name}"));
            assert_eq!(entry.value(), value, "{name}");
        }
        let inputs = metadata["inputs"].as_object().expect("inputs");
        for entry in report.entries() {
            if entry.kind() != empiroar_runtime::parameter_report::ParameterKind::Input {
                continue;
            }
            if skip.contains(&entry.name()) {
                continue;
            }
            let expected = inputs
                .get(entry.name())
                .cloned()
                .unwrap_or(serde_json::Value::Null);
            assert_eq!(entry.value(), &expected, "{}", entry.name());
        }
    }

    // Stage files are included from inside this module so they see the
    // wrappers, parsers, and shared helpers above. Paths are relative to
    // this file.
    include!("cli_config_tests/chromosomes.rs");
    include!("cli_config_tests/wgr.rs");
    include!("cli_config_tests/ld_prune.rs");
    include!("cli_config_tests/pca.rs");
    include!("cli_config_tests/project.rs");
    include!("cli_config_tests/grm.rs");
    include!("cli_config_tests/variant_filter.rs");
    include!("cli_config_tests/sample_qc.rs");
    include!("cli_config_tests/variant_qc.rs");
    include!("cli_config_tests/mr.rs");
    include!("cli_config_tests/gwas_conditional.rs");
}
