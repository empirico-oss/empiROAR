//! Canonical rendering of typed clap arguments back into executable argv tokens.
//!
//! The handwritten code in this module owns token placement, shell quoting, and
//! render errors. Per-command field rendering is generated from `cli/args.rs` in
//! `argv_generated.rs`, keeping Python CLI execution and native clap parsing on
//! the same argument definition. Run `cargo xtask codegen` after changing CLI
//! arguments; the generated round-trip tests enforce that rendered tokens parse
//! back to the same canonical argument values.

use std::fmt::{Display, Formatter};

use super::args::*;
use clap::ValueEnum;

#[cfg(test)]
#[derive(Debug)]
pub(crate) struct RendererArgManifest {
    args_type: &'static str,
    id: &'static str,
    long: &'static str,
    action: &'static str,
    hidden: bool,
    flattened: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ArgvRenderError {
    ConflictingArguments {
        left: &'static str,
        right: &'static str,
    },
}

impl Display for ArgvRenderError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ConflictingArguments { left, right } => {
                write!(formatter, "{left} conflicts with {right}")
            }
        }
    }
}

impl std::error::Error for ArgvRenderError {}

trait CliArgv {
    fn append_argv_tokens(&self, tokens: &mut Vec<String>) -> Result<(), ArgvRenderError>;
}

fn push_value(tokens: &mut Vec<String>, flag: &str, value: impl Display) {
    let value = value.to_string();
    if value.starts_with('-') {
        tokens.push(format!("{flag}={value}"));
    } else {
        tokens.extend([flag.to_string(), value]);
    }
}

fn push_value_enum<T: ValueEnum>(tokens: &mut Vec<String>, flag: &str, value: &T) {
    let value = value
        .to_possible_value()
        .expect("clap ValueEnum variants must have a possible value");
    push_value(tokens, flag, value.get_name());
}

/// Global flags that sit before the subcommand, next to `--threads`.
///
/// `log` / `no_log` / `quiet` are stored on `Cli` and on each Python config the
/// same way `threads` is. Rendering them here keeps `to_argv_tokens` able to
/// rebuild an argv that clap accepts, including the `--log` / `--no-log` conflict.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GlobalLogFlags<'a> {
    pub log: Option<&'a str>,
    pub no_log: bool,
    pub quiet: bool,
}

fn push_global_log_flags(tokens: &mut Vec<String>, flags: GlobalLogFlags<'_>) {
    if let Some(path) = flags.log {
        push_value(tokens, "--log", path);
    }
    if flags.no_log {
        tokens.push("--no-log".to_string());
    }
    if flags.quiet {
        tokens.push("--quiet".to_string());
    }
}

fn command_only_tokens(
    threads: Option<usize>,
    flags: GlobalLogFlags<'_>,
    command: &str,
) -> Vec<String> {
    let mut tokens = Vec::new();
    if let Some(threads) = threads {
        push_value(&mut tokens, "--threads", threads);
    }
    push_global_log_flags(&mut tokens, flags);
    tokens.push(command.to_string());
    tokens
}

fn command_tokens(
    threads: Option<usize>,
    flags: GlobalLogFlags<'_>,
    command: &str,
    args: &impl CliArgv,
) -> Result<Vec<String>, ArgvRenderError> {
    let mut tokens = command_only_tokens(threads, flags, command);
    args.append_argv_tokens(&mut tokens)?;
    Ok(tokens)
}

pub fn shell_quote(value: &str) -> String {
    if !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_@%+=:,./-".contains(&byte))
    {
        value.to_string()
    } else {
        format!("'{}'", value.replace('\'', "'\"'\"'"))
    }
}

pub fn shell_join(tokens: &[String]) -> String {
    tokens
        .iter()
        .map(|token| shell_quote(token))
        .collect::<Vec<_>>()
        .join(" ")
}

#[allow(clippy::needless_borrows_for_generic_args, clippy::vec_init_then_push)]
pub(crate) mod generated {
    use super::*;
    include!("argv_generated.rs");
}

// Re-exports live in the generated file so a new tool cannot omit its function.
// The include is outside `generated` and names `generated::`, which is this module.
include!("occurrences_generated.rs");

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    use clap::{Args, Command, CommandFactory, Parser};

    type ComparableManifest = (String, String, String, String, bool, bool);

    fn clap_arg_ids<T: Args>() -> BTreeSet<String> {
        T::augment_args(Command::new("argv-oracle"))
            .get_arguments()
            .map(|arg| arg.get_id().as_str().to_string())
            .collect()
    }

    fn runtime_manifest<T: Args>(
        args_type: &str,
        flattened_ids: &BTreeSet<String>,
    ) -> Vec<ComparableManifest> {
        T::augment_args(Command::new("argv-oracle"))
            .get_arguments()
            .map(|arg| {
                (
                    args_type.to_string(),
                    arg.get_id().as_str().to_string(),
                    arg.get_long()
                        .expect("renderer args must have long names")
                        .to_string(),
                    format!("{:?}", arg.get_action()),
                    arg.is_hide_set(),
                    flattened_ids.contains(arg.get_id().as_str()),
                )
            })
            .collect()
    }

    #[test]
    fn shell_join_quotes_spaces_quotes_and_empty_values() {
        assert_eq!(
            shell_join(&["plain".into(), "two words".into(), "it's".into(), "".into()]),
            "plain 'two words' 'it'\"'\"'s' ''"
        );
    }

    #[test]
    fn push_value_uses_equals_for_hyphen_prefixed_values() {
        let mut tokens = Vec::new();
        push_value(&mut tokens, "--value", "-leading");
        assert_eq!(tokens, ["--value=-leading"]);
    }

    #[test]
    fn generated_all_field_fixtures_round_trip_through_clap() {
        for fixture in generated::generated_roundtrip_fixtures() {
            let parsed = Cli::try_parse_from(&fixture).unwrap_or_else(|error| {
                panic!("generated fixture failed to parse: {fixture:?}: {error}")
            });
            let rendered = parsed
                .command
                .as_ref()
                .unwrap()
                .to_argv_tokens(parsed.threads, parsed.log_flags())
                .unwrap();
            let mut reparsed_argv = vec!["empiroar".to_string()];
            reparsed_argv.extend(rendered);
            let reparsed = Cli::try_parse_from(&reparsed_argv).unwrap_or_else(|error| {
                panic!("rendered fixture failed to parse: {reparsed_argv:?}: {error}")
            });
            assert_eq!(reparsed, parsed, "fixture: {fixture:?}");
        }
    }

    /// The generated fixture omits a `conflicts_with` target, so each GWAS
    /// command's `--phenotype-batch-size` (the target of `--memory-budget`)
    /// is round tripped here, beside its `--memory-budget`.
    #[cfg(feature = "gwas")]
    #[test]
    fn gwas_slice_flags_round_trip_through_clap_for_every_gwas_command() {
        for (command, required) in [
            ("gwas", &[][..]),
            ("gwas-conditional", &[][..]),
            ("gwas-conditional-loci", &["--gwas-output", "gwas"][..]),
        ] {
            for flag in [["--phenotype-batch-size", "8"], ["--memory-budget", "48"]] {
                let mut argv = vec![
                    "empiroar",
                    command,
                    "--genetic-data",
                    "g",
                    "--phenotype-data",
                    "p",
                    "--output",
                    "o",
                ];
                argv.extend(required);
                argv.extend(flag);
                let parsed = Cli::try_parse_from(&argv).expect("parse");
                let mut rendered = vec!["empiroar".to_string()];
                rendered.extend(
                    parsed
                        .command
                        .as_ref()
                        .unwrap()
                        .to_argv_tokens(parsed.threads, parsed.log_flags())
                        .unwrap(),
                );
                assert!(
                    rendered.iter().any(|token| token == flag[0]),
                    "{command} {flag:?}: {rendered:?}"
                );
                assert_eq!(
                    Cli::try_parse_from(&rendered).expect("reparse"),
                    parsed,
                    "{command} {flag:?}"
                );
            }
        }
    }

    fn subcommand_matches<'a>(
        matches: &'a clap::ArgMatches,
        path: &[&str],
    ) -> &'a clap::ArgMatches {
        path.iter().fold(matches, |current, name| {
            current
                .subcommand_matches(name)
                .unwrap_or_else(|| panic!("missing subcommand {name}"))
        })
    }

    #[cfg(feature = "gwas")]
    fn gwas_occurrence_set(extra: &[&str]) -> BTreeSet<&'static str> {
        let mut argv = vec![
            "empiroar",
            "gwas",
            "--genetic-data",
            "g",
            "--phenotype-data",
            "p",
            "--output",
            "o",
        ];
        argv.extend(extra);
        let matches = Cli::command()
            .try_get_matches_from(argv)
            .expect("gwas argv parses");
        generated::gwas_occurrences(subcommand_matches(&matches, &["gwas"]))
    }

    #[cfg(feature = "gwas")]
    #[test]
    fn gwas_occurrence_set_tracks_absent_default_and_non_default_flags() {
        let absent = gwas_occurrence_set(&[]);
        assert!(!absent.contains("block_size"));
        assert!(!absent.contains("binary_correction"));
        assert!(absent.contains("genetic_data"));
        assert!(!absent.contains("threads"));
        assert!(!absent.contains("run_id"));

        // The clap default is 20000. Present at that value is still explicit.
        let at_default = gwas_occurrence_set(&["--block-size", "20000"]);
        assert!(at_default.contains("block_size"));
        assert!(!at_default.contains("binary_correction"));

        let overridden =
            gwas_occurrence_set(&["--block-size", "32", "--binary-correction", "firth"]);
        assert!(overridden.contains("block_size"));
        assert!(overridden.contains("binary_correction"));
        assert!(!overridden.iter().any(|id| id.contains('-')));
    }

    #[test]
    fn generated_extractor_names_every_projected_field_except_the_allowlist() {
        let excluded = generated::OCCURRENCE_EXCLUSIONS
            .iter()
            .copied()
            .collect::<BTreeSet<_>>();
        let mut missing = Vec::new();
        for arg in generated::GENERATED_ARGV_MANIFEST {
            if excluded.contains(arg.id) || arg.args_type == "Cli" {
                continue;
            }
            let function = match arg.args_type {
                "GwasArgs" => "gwas_occurrences",
                "WgrArgs" => "wgr_occurrences",
                "MetaArgs" => "meta_occurrences",
                "PcaArgs" => "pca_occurrences",
                "ProjectArgs" => "pca_project_occurrences",
                "GrmArgs" => "grm_occurrences",
                "KingArgs" => "king_occurrences",
                "ConvertArgs" => "convert_occurrences",
                "VariantQcArgs" => "variant_qc_occurrences",
                "SampleQcArgs" => "sample_qc_occurrences",
                "VariantFilterArgs" => "variant_filter_occurrences",
                "SampleArgs" => "sample_occurrences",
                "BurdenArgs" => "burden_occurrences",
                "LdArgs" => "ld_occurrences",
                "LdPruneArgs" => "ld_prune_occurrences",
                "LdClumpArgs" => "ld_clump_occurrences",
                "PhenoAssocArgs" => "pheno_assoc_occurrences",
                "MrArgs" => "mr_occurrences",
                "GwasFilterArgs" => "gwas_filter_occurrences",
                "HailFilterArgs" => "hail_filter_occurrences",
                "FinemapSusiexArgs" => "finemap_susiex_occurrences",
                "MulticomboArgs" => "multicombo_occurrences",
                // Not a TOOLS row. Conditional configs are hand-written; gather,
                // otel-trace, and citation have no generated Python config.
                // Citation prints and exits, so it has no occurrence set.
                "GwasConditionalArgs"
                | "GwasConditionalLociArgs"
                | "GrmGatherArgs"
                | "OtelTraceArgs"
                | "CitationArgs"
                | "ExperimentalArgs" => continue,
                other => {
                    missing.push(format!("{other}.{} has no extractor", arg.id));
                    continue;
                }
            };
            let body = include_str!("argv_generated.rs");
            let start = body
                .find(&format!("pub fn {function}("))
                .unwrap_or_else(|| panic!("{function} missing"));
            let rest = &body[start..];
            let end = rest
                .find("\nimpl ")
                .or_else(|| rest.find("\npub fn "))
                .unwrap_or(rest.len());
            if !rest[..end].contains(&format!("\"{}\"", arg.id)) {
                missing.push(format!("{function} omits {}", arg.id));
            }
        }
        assert!(missing.is_empty(), "{}", missing.join("\n"));
    }

    #[test]
    fn generated_command_coverage_matches_clap_subcommands() {
        let mut generated = generated::generated_supported_commands();
        generated.sort_unstable();
        let command = Cli::command();
        let mut clap = command
            .get_subcommands()
            .map(|command| command.get_name())
            .collect::<Vec<_>>();
        clap.sort_unstable();
        assert_eq!(generated, clap);
    }

    #[test]
    fn generated_renderer_manifest_matches_independent_clap_metadata() {
        let none = BTreeSet::new();
        let mut runtime = Vec::new();
        macro_rules! include_args {
            ($feature:literal, $type:ty, $flattened:expr) => {
                #[cfg(feature = $feature)]
                runtime.extend(runtime_manifest::<$type>(stringify!($type), $flattened));
            };
        }
        let annotations = clap_arg_ids::<RunAnnotationArgs>();
        let thresholds = clap_arg_ids::<VariantQcThresholdArgs>();
        let overrides = clap_arg_ids::<SampleSetQcOverrideArgs>();
        let mut gwas_flat = annotations.clone();
        gwas_flat.extend(thresholds.iter().cloned());
        gwas_flat.extend(overrides.iter().cloned());
        let mut convert_flat = annotations.clone();
        convert_flat.extend(thresholds.iter().cloned());
        include_args!("gwas", GwasArgs, &gwas_flat);
        #[cfg(feature = "gwas")]
        let gwas_ids = clap_arg_ids::<GwasArgs>();
        include_args!("gwas", GwasConditionalArgs, &gwas_ids);
        include_args!("gwas", GwasConditionalLociArgs, &gwas_ids);
        include_args!("gwas", MetaArgs, &annotations);
        include_args!("convert", ConvertArgs, &convert_flat);
        include_args!("wgr", WgrArgs, &gwas_flat);
        include_args!("pca", PcaArgs, &annotations);
        include_args!("pca", ProjectArgs, &annotations);
        include_args!("pca", GrmArgs, &annotations);
        include_args!("pca", GrmGatherArgs, &annotations);
        include_args!("pca", KingArgs, &annotations);
        include_args!("variant-qc", VariantQcArgs, &annotations);
        include_args!("sample-qc", SampleQcArgs, &annotations);
        include_args!("variant-filter", VariantFilterArgs, &convert_flat);
        include_args!("sample", SampleArgs, &annotations);
        include_args!("burden", BurdenArgs, &annotations);
        include_args!("ld", LdPruneArgs, &convert_flat);
        include_args!("ld", LdClumpArgs, &annotations);
        include_args!("ld", LdArgs, &convert_flat);
        include_args!("pheno-analysis", PhenoAssocArgs, &annotations);
        include_args!("causal-inference", MrArgs, &annotations);
        include_args!("gwas-filter", GwasFilterArgs, &annotations);
        include_args!("hail-filter", HailFilterArgs, &annotations);
        #[cfg(feature = "finemap")]
        include_args!("finemap", FinemapSusiexArgs, &annotations);
        #[cfg(feature = "multicombo")]
        include_args!("multicombo", MulticomboArgs, &annotations);
        include_args!("otel", OtelTraceArgs, &none);
        runtime.extend(runtime_manifest::<CitationArgs>("CitationArgs", &none));

        let mut generated = generated::GENERATED_ARGV_MANIFEST
            .iter()
            .map(|arg| {
                (
                    arg.args_type.to_string(),
                    arg.id.to_string(),
                    arg.long.to_string(),
                    arg.action.to_string(),
                    arg.hidden,
                    arg.flattened,
                )
            })
            .collect::<Vec<_>>();
        runtime.sort_by(|left, right| (&left.0, &left.1).cmp(&(&right.0, &right.1)));
        generated.sort_by(|left, right| (&left.0, &left.1).cmp(&(&right.0, &right.1)));
        let generated_set = generated.iter().cloned().collect::<BTreeSet<_>>();
        let runtime_set = runtime.iter().cloned().collect::<BTreeSet<_>>();
        assert_eq!(
            generated,
            runtime,
            "generated only: {:?}; runtime only: {:?}",
            generated_set.difference(&runtime_set).collect::<Vec<_>>(),
            runtime_set.difference(&generated_set).collect::<Vec<_>>()
        );
    }

    /// Effective long help for argument `id` of `T`, as `--help` would show it.
    ///
    /// Reads real clap metadata so the check follows the doc comment users see.
    /// Falls back to short help because clap only populates long help when the
    /// comment has more than one paragraph.
    #[cfg(feature = "ld")]
    fn effective_help<T: Args>(id: &str) -> String {
        let command = T::augment_args(Command::new("help-oracle"));
        let arg = command
            .get_arguments()
            .find(|arg| arg.get_id().as_str() == id)
            .unwrap_or_else(|| panic!("missing clap argument `{id}`"));
        arg.get_long_help()
            .or_else(|| arg.get_help())
            .unwrap_or_else(|| panic!("argument `{id}` has no help"))
            .to_string()
    }

    #[cfg(feature = "ld")]
    #[test]
    fn ld_clump_bound_skip_help_uses_clump_threshold() {
        let prune_help = effective_help::<LdPruneArgs>("r2_bound_skip");
        assert!(prune_help.contains("below `--r2`"), "{prune_help}");
        let window_help = effective_help::<LdArgs>("r2_bound_skip");
        assert!(window_help.contains("below `--r2`"), "{window_help}");

        let clump = LdClumpArgs::augment_args(Command::new("ld-clump"));
        let default_of = |id: &str| {
            clump
                .get_arguments()
                .find(|arg| arg.get_id().as_str() == id)
                .and_then(|arg| arg.get_default_values().first())
                .map(|value| value.to_string_lossy().into_owned())
        };
        assert_eq!(default_of("clump_mode").as_deref(), Some("greedy"));
        assert_eq!(default_of("r2_bound_skip").as_deref(), Some("exact"));

        let clump_help = effective_help::<LdClumpArgs>("r2_bound_skip");
        // The exact/fast/off policy explanation must remain complete.
        for policy in ["`exact` (default)", "`fast`", "`off`"] {
            assert!(
                clump_help.contains(policy),
                "{policy} missing: {clump_help}"
            );
        }
        assert!(clump_help.contains("below `--r2`"), "{clump_help}");
    }

    #[cfg(feature = "ld")]
    #[test]
    fn hidden_ld_prune_debug_decisions_survives_render_and_parse() {
        let parsed = Cli::try_parse_from([
            "empiroar",
            "ld-prune",
            "--genetic-data",
            "/g",
            "--output",
            "/o",
            "--debug-decisions",
            "/debug.jsonl",
        ])
        .unwrap();
        let Commands::LdPrune(args) = parsed.command.as_ref().unwrap() else {
            panic!("expected ld-prune")
        };

        let rendered = args
            .to_argv_tokens(None, GlobalLogFlags::default())
            .unwrap();
        assert_eq!(
            rendered[rendered
                .iter()
                .position(|v| v == "--debug-decisions")
                .unwrap()
                + 1],
            "/debug.jsonl"
        );
        let reparsed =
            Cli::try_parse_from(std::iter::once("empiroar".to_string()).chain(rendered)).unwrap();
        assert_eq!(reparsed.command, parsed.command);
    }
}
