//! Mapping tests for the resolved `runtime.threads` budget.
//!
//! Every `*_config_from_args` builder consumes the **resolved** thread budget
//! (effective count plus its settings source) instead of defaulting to
//! `num_cpus` when the flag is unset, so the domain parallelism a command
//! runs with can never disagree with the global pool: the pool is sized from
//! the same `Sourced<u32>` by `configure_thread_pool_checked`.
//! These tests resolve a real snapshot through the shared entry-point
//! resolver with env / YAML / explicit tiers and assert each mapping
//! materializes exactly that budget:
//!
//! - unwrap-style mappings (GWAS, WGR, convert, LD-prune, variant QC / filter /
//!   sample, pheno-assoc, MR) materialize the count directly;
//! - the PCA family (pca, grm, king, projection) materializes it into the
//!   pass-through `Option`;
//! - MR receives a real count — never a zero sentinel;
//! - an explicit `--threads`/config `threads` value still wins, because it is
//!   the *explicit tier* of the resolution that produced the budget.
//!
//! The CLI-visible twins of these mappings — the log lines that echo the
//! count the engines actually use (WGR's `Parsed num_threads`, window LD's
//! `Threads:`) and the ld-clump discovery budget, which has no pure config
//! builder — are covered end-to-end by
//! `python/empiroar/tests/test_thread_budget_mapping.py` driving the shipped
//! `empiroar` console script in fresh subprocesses.
#[cfg(test)]
mod tests {
    use crate::cli::args::{
        ConvertArgs, GrmArgs, GwasArgs, GwasConditionalArgs, GwasConditionalLociArgs, KingArgs,
        LdPruneArgs, PcaArgs, PhenoAssocArgs, ProjectArgs, VariantFilterArgs, VariantQcArgs,
        WgrArgs,
    };
    use crate::cli::commands::{
        convert_config_from_args, grm_config_from_args, gwas_conditional_config_from_args,
        gwas_conditional_loci_config_from_args, gwas_config_from_args, king_config_from_args,
        ld_prune_config_from_args, pca_config_from_args, projection_config_from_args,
        variant_filter_config_from_args, variant_qc_config_from_args, wgr_config_from_args,
    };
    #[cfg(feature = "sample")]
    use crate::cli::{commands::sample_config_from_args, SampleArgs};
    // A private sibling module: reachable from this descendant of `commands`
    // without widening the crate-internal surface for the non-test build.
    use crate::cli::commands::pheno_assoc::pheno_assoc_config_from_args;
    use crate::cli::settings::{resolve_process_settings, ProcessSettingsRequest};
    use clap::Parser;
    use empiroar_settings::{EnvMap, Source, Sourced};

    // --- flatten-parse wrappers (same pattern as cli_config_tests.rs) --------

    macro_rules! parse_args {
        ($fn_name:ident, $wrapper:ident, $args:ty, $subcommand:literal) => {
            #[derive(Parser)]
            struct $wrapper {
                #[command(flatten)]
                a: $args,
            }

            fn $fn_name(argv: &[&str]) -> $args {
                $wrapper::try_parse_from(std::iter::once($subcommand).chain(argv.iter().copied()))
                    .expect(concat!($subcommand, " clap parse"))
                    .a
            }
        };
    }

    parse_args!(gwas_args, GwasTestCli, GwasArgs, "gwas");
    parse_args!(convert_args, ConvertTestCli, ConvertArgs, "convert");
    parse_args!(wgr_args, WgrTestCli, WgrArgs, "wgr");
    parse_args!(pca_args, PcaTestCli, PcaArgs, "pca");
    parse_args!(project_args, ProjectTestCli, ProjectArgs, "project");
    parse_args!(grm_args, GrmTestCli, GrmArgs, "grm");
    parse_args!(king_args, KingTestCli, KingArgs, "king");
    parse_args!(
        variant_qc_args,
        VariantQcTestCli,
        VariantQcArgs,
        "variant-qc"
    );
    parse_args!(
        variant_filter_args,
        VariantFilterTestCli,
        VariantFilterArgs,
        "variant-filter"
    );
    // Burden's row lives in the storage-mapping suite: its
    // engine is single-threaded, so there is no thread mapping here and no
    // argv fixture is needed.
    #[cfg(feature = "sample")]
    parse_args!(sample_args, SampleTestCli, SampleArgs, "sample");
    parse_args!(ld_prune_args, LdPruneTestCli, LdPruneArgs, "ld-prune");
    parse_args!(
        pheno_assoc_args,
        PhenoAssocTestCli,
        PhenoAssocArgs,
        "pheno-assoc"
    );
    parse_args!(
        gwas_conditional_args,
        GwasConditionalTestCli,
        GwasConditionalArgs,
        "gwas-conditional"
    );
    parse_args!(
        gwas_conditional_loci_args,
        GwasConditionalLociTestCli,
        GwasConditionalLociArgs,
        "gwas-conditional-loci"
    );

    /// Minimal valid argv per command: only the required flags, so each
    /// assertion below is about the thread budget and nothing else.
    fn minimal_argv(command: &str) -> Vec<&'static str> {
        match command {
            "gwas" | "gwas-conditional" | "gwas-conditional-loci" => vec![
                "--genetic-data",
                "g.roar",
                "--phenotype-data",
                "p.parquet",
                "--output",
                "out",
            ],
            "meta" => vec!["--gwas-output", "gwas-root", "--output", "out"],
            "convert" => vec![
                "--bed", "in.bed", "--bim", "in.bim", "--fam", "in.fam", "--output", "out",
            ],
            "wgr" => vec![
                "--genetic-data",
                "g.roar",
                "--phenotype-data",
                "p.parquet",
                "--covariate-data",
                "c.parquet",
                "--output",
                "out",
                "--phenotypes",
                "PH1",
            ],
            "pca" | "grm" | "king" => vec!["--genetic-data", "g.roar", "--output", "out"],
            "variant-qc" => vec![
                "--genetic-data",
                "g.roar",
                "--output",
                "out",
                // Explicitly select the all_samples set for this fixture.
                "--all-samples",
            ],
            "project" => vec![
                "--genetic-data",
                "q.roar",
                "--loadings",
                "ref-loadings",
                "--output",
                "out",
            ],
            "grm-gather" => vec![
                "--grm-input",
                "scattered-grm",
                "--genetic-data",
                "g.roar",
                "--output",
                "out",
            ],
            "variant-filter" => vec!["--input", "in.roar", "--output", "out.roar"],
            "sample" => vec!["--input", "in.roar", "--output", "out", "--count", "3"],
            "ld-prune" => vec!["--genetic-data", "g.roar", "--output", "out"],
            "pheno-assoc" => vec![
                "--predictor-data",
                "pred.parquet",
                "--response-data",
                "resp.parquet",
                "--output",
                "out",
            ],
            other => panic!("unknown minimal argv for {other}"),
        }
    }

    // --- budget resolution through the shared entry-point resolver ----------

    /// Resolve a snapshot with `EMPIROAR_THREADS` set and nothing else.
    fn env_thread_budget(count: &str) -> Sourced<u32> {
        let env: EnvMap = [("EMPIROAR_THREADS", count)].into_iter().collect();
        resolve_thread_budget(&env, None)
    }

    /// Resolve a snapshot from the given env and optional explicit `--threads`.
    fn resolve_thread_budget(env: &EnvMap, explicit: Option<usize>) -> Sourced<u32> {
        let snapshot = resolve_process_settings(ProcessSettingsRequest {
            env,
            settings_selector: None,
            threads: explicit,
            log_file: None,
            quiet: false,
        })
        .expect("settings resolve");
        snapshot.runtime.threads
    }

    /// Assert every command mapping materializes exactly this budget, i.e.
    /// that the domain parallelism equals the budget that sized the pool.
    ///
    /// `count` is `budget.value` passed separately only for clearer assertion
    /// messages; the equality between the two is the point being pinned.
    fn assert_every_mapping_uses(budget: &Sourced<u32>) {
        let count = budget.value as usize;

        // Unwrap-style mappings: the count lands in a non-optional field.
        let config =
            gwas_config_from_args(gwas_args(&minimal_argv("gwas")), budget).expect("gwas config");
        assert_eq!(config.num_threads, count, "gwas");

        let config =
            wgr_config_from_args(wgr_args(&minimal_argv("wgr")), budget).expect("wgr config");
        assert_eq!(config.config.num_threads, count, "wgr");

        let config = convert_config_from_args(convert_args(&minimal_argv("convert")), budget)
            .expect("convert config");
        assert_eq!(config.num_threads, count, "convert");

        let config = ld_prune_config_from_args(ld_prune_args(&minimal_argv("ld-prune")), budget)
            .expect("ld-prune config");
        assert_eq!(config.num_threads, count, "ld-prune");

        let config =
            variant_qc_config_from_args(variant_qc_args(&minimal_argv("variant-qc")), budget)
                .expect("variant-qc config");
        assert_eq!(config.num_threads, count, "variant-qc");

        let config = variant_filter_config_from_args(
            variant_filter_args(&minimal_argv("variant-filter")),
            budget,
        )
        .expect("variant-filter config");
        assert_eq!(config.num_threads, count, "variant-filter");

        #[cfg(feature = "sample")]
        {
            let config = sample_config_from_args(sample_args(&minimal_argv("sample")), budget)
                .expect("sample config");
            assert_eq!(config.num_threads, count, "sample");
        }

        let config =
            pheno_assoc_config_from_args(pheno_assoc_args(&minimal_argv("pheno-assoc")), budget)
                .expect("pheno-assoc config");
        assert_eq!(config.num_threads, count, "pheno-assoc");

        // The conditional wrappers reuse the GWAS base mapping, so the budget
        // reaches them through the same field. The loci variant additionally
        // requires exactly one phenotype and a discovery source.
        let mut conditional_argv = minimal_argv("gwas-conditional");
        conditional_argv.extend(["--region", "chr1:1-1000"]);
        let config =
            gwas_conditional_config_from_args(gwas_conditional_args(&conditional_argv), budget)
                .expect("gwas-conditional config");
        assert_eq!(config.base.num_threads, count, "gwas-conditional");

        // The loci mode requires exactly one configured sample set (and one
        // phenotype) at mapping time; a two-line id file satisfies it without
        // touching a dataset.
        let samples = tempfile::tempdir().expect("tempdir for sample-set fixture");
        let sample_file = samples.path().join("samples.txt");
        std::fs::write(&sample_file, "sample_1\nsample_2\n").expect("write sample-set fixture");
        let sample_set = format!(
            "eur={}",
            sample_file.to_str().expect("fixture path is UTF-8")
        );
        let loci_tokens: Vec<String> = minimal_argv("gwas-conditional-loci")
            .into_iter()
            .map(str::to_owned)
            .chain(
                [
                    "--gwas-output",
                    "gwas-root",
                    "--phenotypes",
                    "PH1",
                    "--sample-set",
                    sample_set.as_str(),
                ]
                .map(str::to_owned),
            )
            .collect();
        let loci_tokens: Vec<&str> = loci_tokens.iter().map(String::as_str).collect();
        let config = gwas_conditional_loci_config_from_args(
            gwas_conditional_loci_args(&loci_tokens),
            budget,
        )
        .expect("gwas-conditional-loci config");
        assert_eq!(config.base.num_threads, count, "gwas-conditional-loci");

        // PCA family: the mapping materializes the budget into the previously
        // pass-through `Option` instead of leaving it for the domain to
        // default (to num_cpus) when no flag was given.
        let config =
            pca_config_from_args(pca_args(&minimal_argv("pca")), budget).expect("pca config");
        assert_eq!(config.num_threads, Some(count), "pca");

        let config =
            grm_config_from_args(grm_args(&minimal_argv("grm")), budget).expect("grm config");
        assert_eq!(config.num_threads, Some(count), "grm");

        let config =
            king_config_from_args(king_args(&minimal_argv("king")), budget).expect("king config");
        assert_eq!(config.num_threads, Some(count), "king");

        let config = projection_config_from_args(project_args(&minimal_argv("project")), budget)
            .expect("projection config");
        assert_eq!(config.num_threads, Some(count), "projection");

        // Burden's row moved to the storage-mapping suite:
        // its engine is single-threaded, and the budget its mapping now
        // consumes is the storage twin (the dataset read).
    }

    #[test]
    fn env_resolved_threads_reach_every_command_mapping() {
        let budget = env_thread_budget("5");
        assert_eq!(budget.value, 5);
        assert_eq!(
            budget.source,
            Source::Env {
                name: "EMPIROAR_THREADS"
            }
        );
        assert_every_mapping_uses(&budget);
    }

    #[test]
    fn yaml_resolved_threads_reach_every_command_mapping() {
        let temp = tempfile::tempdir().expect("tempdir");
        let file = temp.path().join("settings.yaml");
        std::fs::write(&file, "version: 1\nruntime:\n  threads: 3\n")
            .expect("write settings document");
        let file = file.to_str().expect("temp path is UTF-8").to_owned();

        let env: EnvMap = [("EMPIROAR_SETTINGS_FILE", file.as_str())]
            .into_iter()
            .collect();
        let budget = resolve_thread_budget(&env, None);
        assert_eq!(budget.value, 3);
        assert_eq!(
            budget.source,
            Source::Yaml {
                path: Some(std::path::PathBuf::from(&file)),
                key: "runtime.threads"
            }
        );
        assert_every_mapping_uses(&budget);
    }

    #[test]
    fn explicit_threads_still_override_the_env_tier() {
        // An explicit `--threads` / Python config `threads` value remains the
        // per-run override: it is the explicit tier of the resolution that
        // produces the budget, so the mapping sees it, not the env value.
        let env: EnvMap = [("EMPIROAR_THREADS", "5")].into_iter().collect();
        let budget = resolve_thread_budget(&env, Some(7));
        assert_eq!(budget.value, 7);
        assert_eq!(budget.source, Source::Explicit);
        assert_every_mapping_uses(&budget);
    }

    #[cfg(feature = "causal-inference")]
    #[test]
    fn mr_receives_the_effective_count_never_the_zero_sentinel() {
        use crate::cli::args::MrArgs;

        #[derive(Parser)]
        struct MrTestCli {
            #[command(flatten)]
            a: MrArgs,
        }
        let args =
            MrTestCli::try_parse_from(["mr", "--gwas-results", "gwas-root", "--output", "out"])
                .expect("mr clap parse")
                .a;

        // Env-sourced budget (no --threads anywhere): the mapping must
        // carry the effective budget itself, not defer to num_cpus inside
        // the engine.
        let budget = env_thread_budget("5");
        let (run, _config) =
            crate::cli::commands::mr_configs_from_args(&args, &budget).expect("mr config");
        assert_eq!(run.num_threads, 5);
    }

    #[cfg(feature = "causal-inference")]
    #[test]
    fn explicit_mr_threads_still_override_the_env_tier() {
        use crate::cli::args::MrArgs;

        #[derive(Parser)]
        struct MrTestCli {
            #[command(flatten)]
            a: MrArgs,
        }
        let args =
            MrTestCli::try_parse_from(["mr", "--gwas-results", "gwas-root", "--output", "out"])
                .expect("mr clap parse")
                .a;

        let env: EnvMap = [("EMPIROAR_THREADS", "5")].into_iter().collect();
        let budget = resolve_thread_budget(&env, Some(9));
        let (run, _config) =
            crate::cli::commands::mr_configs_from_args(&args, &budget).expect("mr config");
        assert_eq!(run.num_threads, 9);
    }
}
