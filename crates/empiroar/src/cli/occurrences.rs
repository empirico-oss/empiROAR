//! Attach clap occurrence sets the parser drops when it builds `Cli`.
//!
//! `Cli::parse` drops `ArgMatches`. These functions re-parse only to read
//! presence, then store it on the `#[arg(skip)]` fields the parameter report
//! reads. A constructed `Cli` that never calls them keeps an empty set.

use super::args::{Cli, Commands};

/// Copy GWAS-family command-line occurrences onto `cli` from the argv that
/// produced it.
///
/// `Cli::parse` drops `ArgMatches`. This re-parses only to read presence, then
/// stores it on the `#[arg(skip)]` fields of `GwasArgs`, `GwasConditionalArgs`,
/// `GwasConditionalLociArgs`, and `MetaArgs`. Another command is unchanged. A
/// constructed `Cli` that never calls this keeps an empty set, so a report
/// built from it is entirely `default` or `derived`.
pub fn attach_gwas_occurrences(cli: &mut Cli, argv: &[std::ffi::OsString]) {
    #[cfg(feature = "gwas")]
    {
        use clap::CommandFactory;
        let Ok(matches) = Cli::command().try_get_matches_from(argv.iter().cloned()) else {
            return;
        };
        let threads_explicit = crate::cli::argv::command_line_occurrence(&matches, "threads");
        match cli.command.as_mut() {
            Some(Commands::Gwas(args)) => {
                let Some(sub) = matches.subcommand_matches("gwas") else {
                    return;
                };
                args.set_occurrences(sub, threads_explicit);
            }
            Some(Commands::GwasConditional(args)) => {
                let Some(sub) = matches.subcommand_matches("gwas-conditional") else {
                    return;
                };
                args.set_occurrences(sub, threads_explicit);
            }
            Some(Commands::GwasConditionalLoci(args)) => {
                let Some(sub) = matches.subcommand_matches("gwas-conditional-loci") else {
                    return;
                };
                args.set_occurrences(sub, threads_explicit);
            }
            Some(Commands::Meta(args)) => {
                let Some(sub) = matches.subcommand_matches("meta") else {
                    return;
                };
                args.set_occurrences(sub, threads_explicit);
            }
            _ => {}
        }
    }
    #[cfg(not(feature = "gwas"))]
    {
        let _ = (cli, argv);
    }
}

/// Copy pca / pca-project / grm / variant-qc occurrences onto `cli`.
///
/// Same contract as [`attach_gwas_occurrences`]: `Cli::parse` drops
/// `ArgMatches`, so this re-parses only to read presence. Other commands are
/// unchanged. A constructed `Cli` that never calls this keeps an empty set.
pub fn attach_genotype_occurrences(cli: &mut Cli, argv: &[std::ffi::OsString]) {
    use clap::CommandFactory;
    let Ok(matches) = Cli::command().try_get_matches_from(argv.iter().cloned()) else {
        return;
    };
    let threads_explicit = crate::cli::argv::command_line_occurrence(&matches, "threads");
    match cli.command.as_mut() {
        #[cfg(feature = "pca")]
        Some(Commands::Pca(args)) => {
            if let Some(sub) = matches.subcommand_matches("pca") {
                args.set_occurrences(sub, threads_explicit);
            }
        }
        #[cfg(feature = "pca")]
        Some(Commands::Project(args)) => {
            if let Some(sub) = matches.subcommand_matches("pca-project") {
                args.set_occurrences(sub, threads_explicit);
            }
        }
        #[cfg(feature = "pca")]
        Some(Commands::Grm(args)) => {
            if let Some(sub) = matches.subcommand_matches("grm") {
                args.set_occurrences(sub, threads_explicit);
            }
        }
        #[cfg(feature = "variant-qc")]
        Some(Commands::VariantQc(args)) => {
            if let Some(sub) = matches.subcommand_matches("variant-qc") {
                args.set_occurrences(sub, threads_explicit);
            }
        }
        #[cfg(feature = "sample-qc")]
        Some(Commands::SampleQc(args)) => {
            if let Some(sub) = matches.subcommand_matches("sample-qc") {
                args.set_occurrences(sub, threads_explicit);
            }
        }
        _ => {}
    }
}

/// Copy convert, variant-filter, sample, burden, king, and grm-gather
/// occurrences onto `cli`.
///
/// These tools write no sidecar. Same contract as
/// [`attach_gwas_occurrences`]: `Cli::parse` drops `ArgMatches`, so this
/// re-parses only to read presence. Other commands are unchanged. A
/// constructed `Cli` that never calls this keeps an empty set.
pub fn attach_no_sidecar_occurrences(cli: &mut Cli, argv: &[std::ffi::OsString]) {
    use clap::CommandFactory;
    let Ok(matches) = Cli::command().try_get_matches_from(argv.iter().cloned()) else {
        return;
    };
    let threads_explicit = crate::cli::argv::command_line_occurrence(&matches, "threads");
    match cli.command.as_mut() {
        #[cfg(feature = "convert")]
        Some(Commands::Convert(args)) => {
            if let Some(sub) = matches.subcommand_matches("convert") {
                args.set_occurrences(sub, threads_explicit);
            }
        }
        #[cfg(feature = "variant-filter")]
        Some(Commands::VariantFilter(args)) => {
            if let Some(sub) = matches.subcommand_matches("variant-filter") {
                args.set_occurrences(sub, threads_explicit);
            }
        }
        #[cfg(feature = "sample")]
        Some(Commands::Experimental(crate::cli::ExperimentalArgs {
            command: crate::cli::ExperimentalCommands::Sample(args),
        })) => {
            if let Some(sub) = matches
                .subcommand_matches("experimental")
                .and_then(|group| group.subcommand_matches("sample"))
            {
                args.set_occurrences(sub, threads_explicit);
            }
        }
        #[cfg(feature = "burden")]
        Some(Commands::Experimental(crate::cli::ExperimentalArgs {
            command: crate::cli::ExperimentalCommands::Burden(args),
        })) => {
            if let Some(sub) = matches
                .subcommand_matches("experimental")
                .and_then(|group| group.subcommand_matches("burden"))
            {
                args.set_occurrences(sub, threads_explicit);
            }
        }
        #[cfg(feature = "pca")]
        Some(Commands::King(args)) => {
            if let Some(sub) = matches.subcommand_matches("king") {
                args.set_occurrences(sub, threads_explicit);
            }
        }
        #[cfg(feature = "pca")]
        Some(Commands::GrmGather(args)) => {
            if let Some(sub) = matches.subcommand_matches("grm-gather") {
                args.set_occurrences(sub, threads_explicit);
            }
        }
        _ => {}
    }
}

/// [`attach_no_sidecar_occurrences`] using `std::env::args_os()`.
///
/// The binary's `main` parses with `Cli::try_parse` and does not keep argv.
/// Call this before [`run`] so these reports see the same command line.
pub fn attach_no_sidecar_occurrences_from_env(cli: &mut Cli) {
    let argv: Vec<std::ffi::OsString> = std::env::args_os().collect();
    attach_no_sidecar_occurrences(cli, &argv);
}

/// [`attach_genotype_occurrences`] using `std::env::args_os()`.
///
/// The binary's `main` parses with `Cli::try_parse` and does not keep argv.
/// Call this before [`run`] so these reports see the same command line.
pub fn attach_genotype_occurrences_from_env(cli: &mut Cli) {
    let argv: Vec<std::ffi::OsString> = std::env::args_os().collect();
    attach_genotype_occurrences(cli, &argv);
}

/// [`attach_gwas_occurrences`] using `std::env::args_os()`.
///
/// The binary's `main` parses with `Cli::try_parse` and does not keep argv.
/// Call this before [`run`] so the GWAS report sees the same command line.
pub fn attach_gwas_occurrences_from_env(cli: &mut Cli) {
    let argv: Vec<std::ffi::OsString> = std::env::args_os().collect();
    attach_gwas_occurrences(cli, &argv);
}

/// Copy `ld` / `ld-prune` / `ld-clump` command-line occurrences onto `cli`.
///
/// Same contract as [`attach_gwas_occurrences`]: `Cli::parse` drops
/// `ArgMatches`, so this re-parses only to read presence. A non-LD command is
/// unchanged. A constructed `Cli` that never calls this keeps an empty set.
pub fn attach_ld_occurrences(cli: &mut Cli, argv: &[std::ffi::OsString]) {
    #[cfg(feature = "ld")]
    {
        use clap::CommandFactory;
        let Ok(matches) = Cli::command().try_get_matches_from(argv.iter().cloned()) else {
            return;
        };
        let threads_explicit = crate::cli::argv::command_line_occurrence(&matches, "threads");
        match cli.command.as_mut() {
            Some(Commands::Ld(args)) => {
                let Some(sub) = matches.subcommand_matches("ld") else {
                    return;
                };
                args.set_occurrences(sub, threads_explicit);
            }
            Some(Commands::LdPrune(args)) => {
                let Some(sub) = matches.subcommand_matches("ld-prune") else {
                    return;
                };
                args.set_occurrences(sub, threads_explicit);
            }
            Some(Commands::LdClump(args)) => {
                let Some(sub) = matches.subcommand_matches("ld-clump") else {
                    return;
                };
                args.set_occurrences(sub, threads_explicit);
            }
            _ => {}
        }
    }
    #[cfg(not(feature = "ld"))]
    {
        let _ = (cli, argv);
    }
}

/// [`attach_ld_occurrences`] using `std::env::args_os()`.
///
/// The binary's `main` parses with `Cli::try_parse` and does not keep argv.
/// Call this before [`run`] so the LD reports see the same command line.
pub fn attach_ld_occurrences_from_env(cli: &mut Cli) {
    let argv: Vec<std::ffi::OsString> = std::env::args_os().collect();
    attach_ld_occurrences(cli, &argv);
}

/// Copy wgr, pheno-assoc, and experimental-mr occurrences onto `cli`.
///
/// Same contract as [`attach_gwas_occurrences`]: `Cli::parse` drops
/// `ArgMatches`, so the binary re-parses only to read presence. A command
/// this function does not own is unchanged. A constructed `Cli` that never
/// calls this keeps an empty set.
pub fn attach_association_occurrences(cli: &mut Cli, argv: &[std::ffi::OsString]) {
    use clap::CommandFactory;
    let Ok(matches) = Cli::command().try_get_matches_from(argv.iter().cloned()) else {
        return;
    };
    let threads_explicit = crate::cli::argv::command_line_occurrence(&matches, "threads");
    match cli.command.as_mut() {
        #[cfg(feature = "wgr")]
        Some(Commands::Wgr(args)) => {
            if let Some(sub) = matches.subcommand_matches("wgr") {
                args.set_occurrences(sub, threads_explicit);
            }
        }
        #[cfg(feature = "pheno-analysis")]
        Some(Commands::PhenoAssoc(args)) => {
            if let Some(sub) = matches.subcommand_matches("pheno-assoc") {
                args.set_occurrences(sub, threads_explicit);
            }
        }
        #[cfg(any(
            feature = "finemap",
            feature = "multicombo",
            feature = "causal-inference",
            feature = "gwas-filter",
            feature = "hail-filter"
        ))]
        Some(Commands::Experimental(experimental)) => {
            if let Some(experimental_matches) = matches.subcommand_matches("experimental") {
                match &mut experimental.command {
                    #[cfg(feature = "causal-inference")]
                    crate::cli::args::ExperimentalCommands::Mr(args) => {
                        if let Some(sub) = experimental_matches.subcommand_matches("mr") {
                            args.set_occurrences(sub, threads_explicit);
                        }
                    }
                    #[cfg(feature = "gwas-filter")]
                    crate::cli::args::ExperimentalCommands::GwasFilter(args) => {
                        if let Some(sub) = experimental_matches.subcommand_matches("gwas-filter") {
                            args.set_occurrences(sub, threads_explicit);
                        }
                    }
                    #[cfg(feature = "hail-filter")]
                    crate::cli::args::ExperimentalCommands::HailFilter(args) => {
                        if let Some(sub) = experimental_matches.subcommand_matches("hail-filter") {
                            args.set_occurrences(sub, threads_explicit);
                        }
                    }
                    #[cfg(feature = "finemap")]
                    crate::cli::args::ExperimentalCommands::FinemapSusiex(args) => {
                        if let Some(sub) = experimental_matches.subcommand_matches("finemap-susiex")
                        {
                            args.set_occurrences(sub, threads_explicit);
                        }
                    }
                    #[cfg(feature = "multicombo")]
                    crate::cli::args::ExperimentalCommands::Multicombo(args) => {
                        if let Some(sub) = experimental_matches.subcommand_matches("multicombo") {
                            args.set_occurrences(sub, threads_explicit);
                        }
                    }
                    #[cfg(feature = "burden")]
                    crate::cli::ExperimentalCommands::Burden(_) => {}
                    #[cfg(feature = "sample")]
                    crate::cli::ExperimentalCommands::Sample(_) => {}
                }
            }
        }
        _ => {}
    }
}

/// [`attach_association_occurrences`] using `std::env::args_os()`.
pub fn attach_association_occurrences_from_env(cli: &mut Cli) {
    let argv: Vec<std::ffi::OsString> = std::env::args_os().collect();
    attach_association_occurrences(cli, &argv);
}

#[cfg(test)]
mod tests {
    use super::super::args::{Cli, Commands};
    use super::super::{Source, Sourced};
    use clap::Parser;

    #[cfg(feature = "wgr")]
    #[test]
    fn attach_association_occurrences_marks_a_default_valued_wgr_flag_explicit() {
        let argv: Vec<std::ffi::OsString> = [
            "empiroar",
            "--threads",
            "4",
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
            "--block-size",
            "1000",
        ]
        .into_iter()
        .map(std::ffi::OsString::from)
        .collect();
        let mut cli = Cli::try_parse_from(argv.iter().cloned()).expect("parse");
        assert!(matches!(
            &cli.command,
            Some(Commands::Wgr(args)) if args.occurrences.is_empty() && !args.threads_explicit
        ));
        super::attach_association_occurrences(&mut cli, &argv);
        let Some(Commands::Wgr(args)) = cli.command else {
            panic!("expected wgr");
        };
        assert!(args.occurrences.contains("block_size"));
        assert!(args.threads_explicit);
        assert!(!args.from_python);
        let threads = Sourced::new(cli.threads.expect("--threads") as u32, Source::Explicit);
        let parsed =
            super::super::commands::wgr_config_from_args(args.clone(), &threads).expect("config");
        let report = empiroar_wgr::parameter_report(
            &parsed.config,
            &parsed.case_count_gate,
            &args.occurrences,
            empiroar_runtime::parameter_report::ParameterSource::Cli,
            args.threads_explicit,
        )
        .expect("report");
        let block = report
            .entries()
            .iter()
            .find(|entry| entry.name() == "variants_per_block")
            .expect("variants_per_block");
        assert_eq!(
            block.origin(),
            empiroar_runtime::parameter_report::ParameterOrigin::Explicit
        );
        assert_eq!(
            block.source(),
            Some(empiroar_runtime::parameter_report::ParameterSource::Cli)
        );
        assert_eq!(block.value(), &serde_json::json!(1000));
    }

    #[cfg(feature = "pheno-analysis")]
    #[test]
    fn attach_association_occurrences_marks_a_default_valued_pheno_flag_explicit() {
        let argv: Vec<std::ffi::OsString> = [
            "empiroar",
            "pheno-assoc",
            "--predictor-data",
            "p",
            "--response-data",
            "r",
            "--output",
            "o",
            "--normalize-predictors",
            "true",
        ]
        .into_iter()
        .map(std::ffi::OsString::from)
        .collect();
        let mut cli = Cli::try_parse_from(argv.iter().cloned()).expect("parse");
        super::attach_association_occurrences(&mut cli, &argv);
        let Some(Commands::PhenoAssoc(args)) = cli.command else {
            panic!("expected pheno-assoc");
        };
        assert!(args.occurrences.contains("normalize_predictors"));
        let config = super::super::commands::pheno_assoc_config_from_args(
            args.clone(),
            &Sourced::new(1, Source::Explicit),
        )
        .expect("config");
        let report = empiroar_pheno_analysis::parameter_report(
            &config,
            &args.occurrences,
            empiroar_runtime::parameter_report::ParameterSource::Cli,
            args.threads_explicit,
        )
        .expect("report");
        let flag = report
            .entries()
            .iter()
            .find(|entry| entry.name() == "normalize_predictors")
            .expect("normalize_predictors");
        assert_eq!(
            flag.origin(),
            empiroar_runtime::parameter_report::ParameterOrigin::Explicit
        );
        assert_eq!(flag.value(), &serde_json::json!(true));
    }

    #[cfg(feature = "causal-inference")]
    #[test]
    fn attach_association_occurrences_marks_a_default_valued_mr_flag_explicit() {
        let argv: Vec<std::ffi::OsString> = [
            "empiroar",
            "experimental",
            "mr",
            "--gwas-results",
            "gwas",
            "--output",
            "o",
            "--instrument-p-threshold",
            "5e-8",
        ]
        .into_iter()
        .map(std::ffi::OsString::from)
        .collect();
        let mut cli = Cli::try_parse_from(argv.iter().cloned()).expect("parse");
        super::attach_association_occurrences(&mut cli, &argv);
        let Some(Commands::Experimental(experimental)) = cli.command else {
            panic!("expected experimental");
        };
        let crate::cli::args::ExperimentalCommands::Mr(args) = experimental.command else {
            panic!("expected mr");
        };
        assert!(args.occurrences.contains("instrument_p_threshold"));
        let (run, config) =
            super::super::commands::mr_configs_from_args(&args, &Sourced::new(1, Source::Explicit))
                .expect("config");
        let report = empiroar_experimental::causal_inference::parameter_report(
            &run,
            &config,
            &empiroar_experimental::causal_inference::MrInputPaths {
                gwas_results: args.gwas_results.clone(),
                ..Default::default()
            },
        )
        .expect("report");
        let threshold = report
            .entries()
            .iter()
            .find(|entry| entry.name() == "instrument_p_threshold")
            .expect("instrument_p_threshold");
        assert_eq!(
            threshold.origin(),
            empiroar_runtime::parameter_report::ParameterOrigin::Explicit
        );
        assert_eq!(
            threshold.source(),
            Some(empiroar_runtime::parameter_report::ParameterSource::Cli)
        );
    }
}
