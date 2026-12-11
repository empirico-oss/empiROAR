//! CLI module: command dispatch and usage.
//!
//! Argument parsing uses clap (`args`); dispatch calls per-command `run` handlers.

pub mod args;
pub mod argv;
pub mod commands;
mod common;
pub mod embed_defaults;
pub mod settings;
pub mod tool_execution;
pub mod validate;

mod dispatch_log;
mod embed_entry;
mod occurrences;
#[cfg(feature = "otel")]
mod otel_trace;
#[cfg(test)]
mod supported_python_command_tests;
mod usage;
// GWAS and WGR are the only callers. `convert` builds with
// `--no-default-features --features convert`, which does not link
// `empiroar-variant-ops`, so this module stays off in that graph.
#[cfg(any(feature = "gwas", feature = "wgr"))]
mod variant_qc_args;

pub use dispatch_log::{run_log_target, EmbedLogFlags, RunLogTarget};
#[cfg(feature = "gwas")]
pub use embed_entry::run_gwas_conditional_loci;
#[cfg(feature = "causal-inference")]
pub use embed_entry::run_mr;
#[cfg(feature = "pheno-analysis")]
pub use embed_entry::run_pheno_assoc;
#[cfg(feature = "ld")]
pub use embed_entry::{run_ld_clump, run_ld_prune, run_ld_report};
pub use embed_entry::{run_python_subcommand, SupportedPythonCommand};
pub use occurrences::{
    attach_association_occurrences, attach_association_occurrences_from_env,
    attach_genotype_occurrences, attach_genotype_occurrences_from_env, attach_gwas_occurrences,
    attach_gwas_occurrences_from_env, attach_ld_occurrences, attach_ld_occurrences_from_env,
    attach_no_sidecar_occurrences, attach_no_sidecar_occurrences_from_env,
};
pub use usage::{is_usage_only, print_usage};

#[cfg(feature = "burden")]
pub(crate) mod burden;
#[cfg(feature = "convert")]
pub(crate) mod convert;
#[cfg(feature = "finemap")]
mod experimental_finemap_susiex;
#[cfg(feature = "gwas-filter")]
mod experimental_gwas_filter;
#[cfg(feature = "hail-filter")]
mod experimental_hail_filter;
#[cfg(feature = "causal-inference")]
mod experimental_mr;
#[cfg(feature = "multicombo")]
mod experimental_multicombo;
#[cfg(feature = "pca")]
mod grm;
#[cfg(feature = "pca")]
pub(crate) mod grm_gather;
#[cfg(feature = "gwas")]
mod gwas;
#[cfg(feature = "pca")]
pub(crate) mod king;
#[cfg(feature = "ld")]
mod ld;
#[cfg(feature = "ld")]
mod ld_clump;
#[cfg(feature = "ld")]
mod ld_prune;
#[cfg(feature = "gwas")]
pub mod meta;
#[cfg(feature = "pca")]
mod pca;
#[cfg(feature = "pheno-analysis")]
mod pheno_assoc;
#[cfg(feature = "pca")]
mod project;
#[cfg(feature = "sample")]
pub(crate) mod sample;
#[cfg(feature = "sample-qc")]
mod sample_qc;
#[cfg(feature = "variant-filter")]
pub(crate) mod variant_filter;
#[cfg(feature = "variant-qc")]
mod variant_qc;
#[cfg(feature = "wgr")]
mod wgr;

#[cfg(feature = "burden")]
pub use burden::parameter_report as burden_parameter_report;
#[cfg(feature = "convert")]
pub use convert::parameter_report as convert_parameter_report;
#[cfg(feature = "finemap")]
pub use experimental_finemap_susiex::parameter_report as finemap_susiex_parameter_report;
#[cfg(feature = "gwas-filter")]
pub use experimental_gwas_filter::parameter_report as gwas_filter_parameter_report;
#[cfg(feature = "hail-filter")]
pub use experimental_hail_filter::parameter_report as hail_filter_parameter_report;
#[cfg(feature = "causal-inference")]
pub use experimental_mr::parameter_report as mr_parameter_report;
#[cfg(feature = "multicombo")]
pub use experimental_multicombo::parameter_report as multicombo_parameter_report;
#[cfg(feature = "pca")]
pub use grm::parameter_report as grm_parameter_report;
#[cfg(feature = "pca")]
pub use grm_gather::parameter_report as grm_gather_parameter_report;
#[cfg(feature = "gwas")]
pub use gwas::conditional_loci_parameter_report as gwas_conditional_loci_parameter_report;
#[cfg(feature = "gwas")]
pub use gwas::conditional_parameter_report as gwas_conditional_parameter_report;
#[cfg(feature = "gwas")]
pub use gwas::parameter_report as gwas_parameter_report;
#[cfg(feature = "pca")]
pub use king::parameter_report as king_parameter_report;
#[cfg(feature = "ld")]
pub use ld::parameter_report as ld_parameter_report;
#[cfg(feature = "ld")]
pub use ld_clump::parameter_report as ld_clump_parameter_report;
#[cfg(feature = "ld")]
pub use ld_prune::parameter_report as ld_prune_parameter_report;
#[cfg(feature = "gwas")]
pub use meta::parameter_report as meta_parameter_report;
#[cfg(feature = "pca")]
pub use pca::parameter_report as pca_parameter_report;
#[cfg(feature = "pheno-analysis")]
pub use pheno_assoc::parameter_report as pheno_assoc_parameter_report;
#[cfg(feature = "pca")]
pub use project::parameter_report as pca_project_parameter_report;
#[cfg(feature = "sample")]
pub use sample::parameter_report as sample_parameter_report;
#[cfg(feature = "sample-qc")]
pub use sample_qc::parameter_report as sample_qc_parameter_report;
#[cfg(feature = "variant-filter")]
pub use variant_filter::parameter_report as variant_filter_parameter_report;
#[cfg(feature = "variant-qc")]
pub use variant_qc::parameter_report as variant_qc_parameter_report;
#[cfg(feature = "wgr")]
pub use wgr::parameter_report as wgr_parameter_report;

#[cfg(feature = "burden")]
pub use args::BurdenArgs;
#[cfg(feature = "convert")]
pub use args::ConvertArgs;
#[cfg(feature = "finemap")]
pub use args::FinemapSusiexArgs;
#[cfg(feature = "pca")]
pub use args::GrmArgs;
#[cfg(feature = "gwas")]
pub use args::GwasArgs;
#[cfg(feature = "gwas")]
pub use args::GwasConditionalArgs;
#[cfg(feature = "gwas")]
pub use args::GwasConditionalLociArgs;
#[cfg(feature = "gwas-filter")]
pub use args::GwasFilterArgs;
#[cfg(feature = "hail-filter")]
pub use args::HailFilterArgs;
#[cfg(feature = "pca")]
pub use args::KingArgs;
#[cfg(feature = "gwas")]
pub use args::MetaArgs;
#[cfg(feature = "causal-inference")]
pub use args::MrArgs;
#[cfg(feature = "multicombo")]
pub use args::MulticomboArgs;
#[cfg(feature = "pca")]
pub use args::PcaArgs;
#[cfg(feature = "pheno-analysis")]
pub use args::PhenoAssocArgs;
#[cfg(feature = "pca")]
pub use args::ProjectArgs;
#[cfg(feature = "sample")]
pub use args::SampleArgs;
#[cfg(feature = "sample-qc")]
pub use args::SampleQcArgs;
#[cfg(feature = "variant-filter")]
pub use args::VariantFilterArgs;
#[cfg(feature = "variant-qc")]
pub use args::VariantQcArgs;
#[cfg(feature = "wgr")]
pub use args::WgrArgs;
pub use args::{Cli, Commands};
#[cfg(any(
    feature = "finemap",
    feature = "multicombo",
    feature = "causal-inference",
    feature = "gwas-filter",
    feature = "hail-filter",
    feature = "burden",
    feature = "sample"
))]
pub use args::{ExperimentalArgs, ExperimentalCommands};
#[cfg(feature = "ld")]
pub use args::{LdArgs, LdClumpArgs, LdPruneArgs};

use std::error::Error;

use dispatch_log::{finish_dispatch_log, open_dispatch_log};

/// Select whether the next command can call BLAS.
///
/// This belongs at the composition root because only dispatch knows whether
/// the next analysis can call BLAS and therefore may claim process policy.
/// `auto` is one inner thread for every BLAS-capable operation; the variant
/// only distinguishes commands that must not record a policy. PCA's
/// data-dependent engine selection is still a BLAS-capable analysis at
/// preflight: deciding the engine requires opening the dataset.
///
/// # Arguments
///
/// * `command` — the parsed command that will run, or `None` for a bare invocation.
///
/// # Returns
///
/// The operation context consumed by the checked BLAS owner.
pub fn blas_operation(command: Option<&Commands>) -> crate::blas::BlasOperation {
    match command {
        #[cfg(feature = "gwas")]
        Some(
            Commands::Gwas(_) | Commands::GwasConditional(_) | Commands::GwasConditionalLoci(_),
        ) => crate::blas::BlasOperation::Gwas,
        #[cfg(feature = "wgr")]
        Some(Commands::Wgr(_)) => crate::blas::BlasOperation::Wgr,
        #[cfg(feature = "pca")]
        Some(Commands::Pca(args)) if args.gram_free => crate::blas::BlasOperation::PcaStreaming,
        #[cfg(feature = "pheno-analysis")]
        Some(Commands::PhenoAssoc(_)) => crate::blas::BlasOperation::PhenoAssoc,
        #[cfg(feature = "gwas")]
        Some(Commands::Meta(_)) => crate::blas::BlasOperation::NoBlas,
        #[cfg(feature = "convert")]
        Some(Commands::Convert(_)) => crate::blas::BlasOperation::NoBlas,
        #[cfg(feature = "pca")]
        Some(Commands::GrmGather(_) | Commands::King(_)) => crate::blas::BlasOperation::NoBlas,
        #[cfg(feature = "variant-qc")]
        Some(Commands::VariantQc(_)) => crate::blas::BlasOperation::NoBlas,
        #[cfg(feature = "sample-qc")]
        Some(Commands::SampleQc(_)) => crate::blas::BlasOperation::NoBlas,
        #[cfg(feature = "variant-filter")]
        Some(Commands::VariantFilter(_)) => crate::blas::BlasOperation::NoBlas,
        #[cfg(feature = "sample")]
        Some(Commands::Experimental(ExperimentalArgs {
            command: ExperimentalCommands::Sample(_),
        })) => crate::blas::BlasOperation::NoBlas,
        #[cfg(feature = "burden")]
        Some(Commands::Experimental(ExperimentalArgs {
            command: ExperimentalCommands::Burden(_),
        })) => crate::blas::BlasOperation::NoBlas,
        #[cfg(feature = "ld")]
        Some(Commands::Ld(_) | Commands::LdPrune(_) | Commands::LdClump(_)) => {
            crate::blas::BlasOperation::NoBlas
        }
        #[cfg(feature = "otel")]
        Some(Commands::OtelTrace(_)) => crate::blas::BlasOperation::NoBlas,
        #[cfg(feature = "gwas-filter")]
        Some(Commands::Experimental(args))
            if matches!(
                args.command,
                crate::cli::args::ExperimentalCommands::GwasFilter(_)
            ) =>
        {
            crate::blas::BlasOperation::NoBlas
        }
        #[cfg(feature = "hail-filter")]
        Some(Commands::Experimental(args))
            if matches!(
                args.command,
                crate::cli::args::ExperimentalCommands::HailFilter(_)
            ) =>
        {
            crate::blas::BlasOperation::NoBlas
        }
        #[cfg(feature = "finemap")]
        Some(Commands::Experimental(args))
            if matches!(
                args.command,
                crate::cli::args::ExperimentalCommands::FinemapSusiex(_)
            ) =>
        {
            crate::blas::BlasOperation::NoBlas
        }
        #[cfg(feature = "multicombo")]
        Some(Commands::Experimental(args))
            if matches!(
                args.command,
                crate::cli::args::ExperimentalCommands::Multicombo(_)
            ) =>
        {
            crate::blas::BlasOperation::NoBlas
        }
        Some(Commands::Citation(_) | Commands::Help) | None => crate::blas::BlasOperation::NoBlas,
        _ => crate::blas::BlasOperation::BackendDefault,
    }
}

/// Command name used for the OTEL root span when that feature is on.
///
/// The run log uses [`dispatch_log_command`] instead: `meta` names its log from
/// the method metadata prefix, while this span stays `meta`.
pub fn command_span_name(cmd: &Commands) -> &'static str {
    match cmd {
        #[cfg(feature = "gwas")]
        Commands::Gwas(_) => "gwas",
        #[cfg(feature = "gwas")]
        Commands::GwasConditional(_) => "gwas-conditional",
        #[cfg(feature = "gwas")]
        Commands::GwasConditionalLoci(_) => "gwas-conditional-loci",
        #[cfg(feature = "gwas")]
        Commands::Meta(_) => "meta",
        #[cfg(feature = "convert")]
        Commands::Convert(_) => "convert",
        #[cfg(feature = "wgr")]
        Commands::Wgr(_) => "wgr",
        #[cfg(feature = "pca")]
        Commands::Pca(_) => "pca",
        #[cfg(feature = "pca")]
        Commands::Project(_) => "pca-project",
        #[cfg(feature = "pca")]
        Commands::Grm(_) => "grm",
        #[cfg(feature = "pca")]
        Commands::GrmGather(_) => "grm-gather",
        #[cfg(feature = "pca")]
        Commands::King(_) => "king",
        #[cfg(feature = "variant-qc")]
        Commands::VariantQc(_) => "variant-qc",
        #[cfg(feature = "sample-qc")]
        Commands::SampleQc(_) => "sample-qc",
        #[cfg(feature = "variant-filter")]
        Commands::VariantFilter(_) => "variant-filter",
        #[cfg(feature = "ld")]
        Commands::LdPrune(_) => "ld-prune",
        #[cfg(feature = "ld")]
        Commands::LdClump(_) => "ld-clump",
        #[cfg(feature = "ld")]
        Commands::Ld(_) => "ld",
        #[cfg(feature = "pheno-analysis")]
        Commands::PhenoAssoc(_) => "pheno-assoc",
        #[cfg(any(
            feature = "finemap",
            feature = "multicombo",
            feature = "causal-inference",
            feature = "gwas-filter",
            feature = "hail-filter",
            feature = "burden",
            feature = "sample"
        ))]
        Commands::Experimental(args) => match &args.command {
            #[cfg(feature = "causal-inference")]
            ExperimentalCommands::Mr(_) => "experimental-mr",
            #[cfg(feature = "gwas-filter")]
            ExperimentalCommands::GwasFilter(_) => "experimental-gwas-filter",
            #[cfg(feature = "hail-filter")]
            ExperimentalCommands::HailFilter(_) => "experimental-hail-filter",
            #[cfg(feature = "finemap")]
            ExperimentalCommands::FinemapSusiex(_) => "experimental-finemap-susiex",
            #[cfg(feature = "multicombo")]
            ExperimentalCommands::Multicombo(_) => "experimental-multicombo",
            #[cfg(feature = "burden")]
            ExperimentalCommands::Burden(_) => "burden",
            #[cfg(feature = "sample")]
            ExperimentalCommands::Sample(_) => "sample",
        },
        Commands::Citation(_) => "citation",
        Commands::Help => "help",
        #[cfg(feature = "otel")]
        Commands::OtelTrace(_) => "otel-trace",
    }
}

/// Print the citation for this build. `prepare_run_from_argv`, `run`, and
/// `dispatch` all call this so the text cannot drift.
fn print_citation(args: &args::CitationArgs) {
    let citation = empiroar_runtime::Citation::for_this_build();
    let text = if args.bibtex {
        citation.bibtex()
    } else {
        citation.plain()
    };
    println!("{text}");
}

/// Run the parsed CLI: dispatch to subcommand handlers.
pub fn run(mut cli: Cli, threads: &empiroar_settings::Sourced<u32>) -> Result<(), Box<dyn Error>> {
    // The run-log session consumes the accepted policy on a cloud root
    // (best-effort: a refusal is console-only), and every analysis
    // dispatched below consumes that same accepted policy directly.
    if is_usage_only(&cli) {
        print_usage();
        return Ok(());
    }
    // Citation is build-time text. Print it before the log session so a
    // direct `run` caller gets the same output as `prepare_run_from_argv`
    // and no log line.
    if let Some(Commands::Citation(args)) = &cli.command {
        print_citation(args);
        return Ok(());
    }
    let log_session = open_dispatch_log(&mut cli)?;
    let result = dispatch(&cli, threads);
    finish_dispatch_log(log_session, &result);
    // Object-store I/O counters are process-wide, so a complete total can only be
    // reported once the whole subcommand is done. This is the one funnel every
    // entry point passes through -- `empiroar-cli`'s two `main` variants and its
    // own `run_from_argv`, this crate's `run_from_argv`, and the pyo3 bindings --
    // so reporting here, rather than at each process boundary, is what keeps the
    // emission independent of which of them dispatched. A no-op unless the
    // `s3-io-profiling` feature is enabled.
    // Counters are process-wide and never reset, so a second `run` in one process
    // (possible only through the pyo3 bindings) reports cumulative totals.
    empiroar_storage::s3_io_profiling::S3IoProfiler::global().report("empiroar");
    result
}

pub(super) fn dispatch(
    cli: &Cli,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<(), Box<dyn Error>> {
    match &cli.command {
        None => {
            print_usage();
            Ok(())
        }
        Some(Commands::Citation(args)) => {
            print_citation(args);
            Ok(())
        }
        Some(Commands::Help) => {
            print_usage();
            Ok(())
        }
        #[cfg(feature = "gwas")]
        Some(Commands::Gwas(args)) => gwas::run(args, threads),
        #[cfg(feature = "gwas")]
        Some(Commands::GwasConditional(args)) => gwas::run_conditional(args, threads),
        #[cfg(feature = "gwas")]
        Some(Commands::GwasConditionalLoci(args)) => gwas::run_conditional_loci(args, threads),
        #[cfg(feature = "gwas")]
        Some(Commands::Meta(args)) => meta::run(args, threads),
        #[cfg(feature = "convert")]
        Some(Commands::Convert(args)) => convert::run(args, threads),
        #[cfg(feature = "wgr")]
        Some(Commands::Wgr(args)) => wgr::run(args, threads),
        #[cfg(feature = "pca")]
        Some(Commands::Pca(args)) => pca::run(args, threads),
        #[cfg(feature = "pca")]
        Some(Commands::Project(args)) => project::run(args, threads),
        #[cfg(feature = "pca")]
        Some(Commands::Grm(args)) => grm::run(args, threads),
        #[cfg(feature = "pca")]
        Some(Commands::GrmGather(args)) => grm_gather::run(args, threads),
        #[cfg(feature = "pca")]
        Some(Commands::King(args)) => king::run(args, threads),
        #[cfg(feature = "variant-qc")]
        Some(Commands::VariantQc(args)) => variant_qc::run(args, threads),
        #[cfg(feature = "sample-qc")]
        Some(Commands::SampleQc(args)) => sample_qc::run(args, threads),
        #[cfg(feature = "variant-filter")]
        Some(Commands::VariantFilter(args)) => variant_filter::run(args, threads),
        #[cfg(feature = "ld")]
        Some(Commands::LdPrune(args)) => ld_prune::run(args, threads),
        #[cfg(feature = "ld")]
        Some(Commands::LdClump(args)) => ld_clump::run(args, threads),
        #[cfg(feature = "ld")]
        Some(Commands::Ld(args)) => ld::run(args, threads),
        #[cfg(feature = "pheno-analysis")]
        Some(Commands::PhenoAssoc(args)) => pheno_assoc::run(args, threads),
        #[cfg(any(
            feature = "finemap",
            feature = "multicombo",
            feature = "causal-inference",
            feature = "gwas-filter",
            feature = "hail-filter",
            feature = "burden",
            feature = "sample"
        ))]
        Some(Commands::Experimental(args)) => match &args.command {
            #[cfg(feature = "causal-inference")]
            ExperimentalCommands::Mr(mr) => experimental_mr::run(mr, threads),
            #[cfg(feature = "gwas-filter")]
            ExperimentalCommands::GwasFilter(args) => experimental_gwas_filter::run(args, threads),
            #[cfg(feature = "hail-filter")]
            ExperimentalCommands::HailFilter(args) => experimental_hail_filter::run(args, threads),
            #[cfg(feature = "finemap")]
            ExperimentalCommands::FinemapSusiex(args) => {
                experimental_finemap_susiex::run(args, threads)
            }
            #[cfg(feature = "multicombo")]
            ExperimentalCommands::Multicombo(args) => experimental_multicombo::run(args, threads),
            #[cfg(feature = "burden")]
            ExperimentalCommands::Burden(args) => burden::run(args, threads),
            #[cfg(feature = "sample")]
            ExperimentalCommands::Sample(args) => sample::run(args, threads),
        },
        #[cfg(feature = "otel")]
        Some(Commands::OtelTrace(args)) => otel_trace::run_otel_trace_command(args),
        #[allow(unreachable_patterns)]
        Some(_) => Err("subcommand not enabled in this build".into()),
    }
}

/// Parse, inspect, and resolve the process settings for one argv run.
///
/// The pinned order: clap parse (a parse error prints without any logger),
/// `--show-effective-settings` (exits with the rendered snapshot), a bare
/// invocation (usage, exit 0), then the settings resolution and typed
/// logging init ([`settings::resolve_and_init_logging`]). A settings or
/// logging error is reported by name and stops the run before any work.
/// Returns the parsed CLI and resolved snapshot for resource preflights.
pub fn prepare_run_from_argv<I, T>(
    argv: I,
) -> Result<(Cli, empiroar_settings::ResolvedSettings), i32>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    use clap::Parser;

    let argv: Vec<std::ffi::OsString> = argv.into_iter().map(Into::into).collect();
    let mut cli = match Cli::try_parse_from(argv.iter().cloned()) {
        Ok(cli) => cli,
        Err(e) => {
            e.print().ok();
            return Err(e.exit_code());
        }
    };
    attach_gwas_occurrences(&mut cli, &argv);
    attach_genotype_occurrences(&mut cli, &argv);
    attach_ld_occurrences(&mut cli, &argv);
    attach_association_occurrences(&mut cli, &argv);
    attach_no_sidecar_occurrences(&mut cli, &argv);

    // Inspection exits before any process resource exists — including the
    // logger — with the snapshot resolved from the parsed root fields.
    if cli.show_effective_settings {
        return Err(settings::inspect_effective_settings(&cli));
    }

    // A bare invocation prints usage and exits successfully without
    // resolving settings or installing a logger: the no-arg exit code stays
    // pinned beside help/version as a "no logger init" path.
    if is_usage_only(&cli) {
        print_usage();
        return Err(0);
    }
    // Citation reads only values embedded at build time. It prints before
    // settings resolution and the thread pool, so the output is the citation
    // and nothing else.
    if let Some(Commands::Citation(args)) = &cli.command {
        print_citation(args);
        return Err(0);
    }

    match settings::resolve_and_init_logging(&cli) {
        Ok(snapshot) => Ok((cli, snapshot)),
        Err(exit_code) => Err(exit_code),
    }
}

/// Run the CLI from an argv iterator (for example `std::env::args()` or Python `sys.argv`).
///
/// Parses the full command line first, then resolves the process settings
/// snapshot and installs typed logging, then configures the Rayon pool from
/// the **resolved** `runtime.threads` budget and dispatches (see
/// [`prepare_run_from_argv`] for the shared order). The pool request is
/// checked against the process's installed budget: a differing budget stops
/// the run by name before any work instead of being silently ignored. The
/// resolved `runtime.storage_workers` policy is **accepted** here, at this
/// composition root, for every run — local-only runs included, because
/// acceptance is a side-effect-free record — while the storage Tokio runtime
/// itself stays lazy (it is built on the first remote acquisition), and a
/// later run whose snapshot conflicts with the already-accepted policy stops
/// here the same way, before any work. The resolved `blas.threads` policy is
/// applied and verified on the linked backend before the dispatch. The
/// dispatched command receives the same resolved thread budget, so its
/// domain parallelism is the pool's budget; its remote storage creations
/// consume the accepted storage policy directly, never a forwarded
/// budget. Returns a process exit code (0 on success).
pub use common::configure_thread_pool_checked;

/// True when this argv is `wgr --low-mem`. The arena cap has to run before
/// the process thread pool starts, so the check lives next to that install.
pub fn low_mem_wgr_requested(command: Option<&Commands>) -> bool {
    match command {
        #[cfg(feature = "wgr")]
        Some(Commands::Wgr(args)) => args.low_mem,
        _ => false,
    }
}
pub use common::installed_thread_budget;
pub use empiroar_settings::{Source, Sourced};

pub fn run_from_argv<I, T>(argv: I) -> i32
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let (cli, snapshot) = match prepare_run_from_argv(argv) {
        Ok(pair) => pair,
        Err(exit_code) => return exit_code,
    };

    // The resolved budget — effective count and source — sizes the pool; the
    // raw --threads flag is only one tier that could have supplied it. The
    // same budget is what dispatch feeds into every command mapping, so
    // domain parallelism and the pool agree by construction.
    // Low-mem WGR uses the process pool for the trait loop. Its arena cap
    // has to precede that pool's first allocation.
    if low_mem_wgr_requested(cli.command.as_ref()) {
        #[cfg(feature = "wgr")]
        empiroar_wgr::cap_low_mem_malloc_arenas();
    }
    if let Err(e) = common::configure_thread_pool_checked(&snapshot.runtime.threads) {
        eprintln!("{e}");
        return 1;
    }

    // Accept the storage policy (side-effect-free, no runtime built); a
    // snapshot conflicting with the already-accepted policy stops here by
    // name, with both counts and both sources, before any work starts.
    if let Err(e) = empiroar_storage::configure_storage_policy(
        &empiroar_storage::StorageWorkers::from_settings(&snapshot.runtime.storage_workers),
    ) {
        eprintln!("{e}");
        return 1;
    }

    // The resolved `blas.threads` policy is applied and verified on the
    // linked backend before the dispatch: an equal effective policy is
    // idempotent, a differing supported policy stops the run by name with
    // both values and sources, and a request the backend cannot serve stops
    // it with the backend-specific remedy.
    if let Err(e) = crate::blas::configure_blas_policy_checked(
        &snapshot.blas.threads,
        blas_operation(cli.command.as_ref()),
        snapshot.runtime.threads.value,
    ) {
        eprintln!("{e}");
        return 1;
    }

    let result = run(cli, &snapshot.runtime.threads);

    match result {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

/// A test's typed thread budget: an explicit-tier value like an
/// entry-point preflight would resolve.
#[cfg(test)]
pub(crate) fn test_budget(count: u32) -> empiroar_settings::Sourced<u32> {
    empiroar_settings::Sourced::new(count, empiroar_settings::Source::Explicit)
}
