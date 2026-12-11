//! Typed embed entry points that open the same run log as CLI dispatch.
//!
//! These do not parse argv. The caller has already resolved process settings;
//! each entry binds the run id, opens the session, and dispatches.

use std::error::Error;

use super::args::{Cli, Commands};
#[cfg(any(feature = "burden", feature = "sample"))]
use super::args::{ExperimentalArgs, ExperimentalCommands};
use super::dispatch_log::EmbedLogFlags;

#[cfg(feature = "burden")]
use super::BurdenArgs;
#[cfg(feature = "convert")]
use super::ConvertArgs;
#[cfg(feature = "pca")]
use super::GrmArgs;
#[cfg(feature = "gwas")]
use super::GwasArgs;
#[cfg(feature = "gwas")]
use super::GwasConditionalArgs;
#[cfg(feature = "gwas")]
use super::GwasConditionalLociArgs;
#[cfg(feature = "pca")]
use super::KingArgs;
#[cfg(feature = "ld")]
use super::LdArgs;
#[cfg(feature = "ld")]
use super::LdClumpArgs;
#[cfg(feature = "ld")]
use super::LdPruneArgs;
#[cfg(feature = "gwas")]
use super::MetaArgs;
#[cfg(feature = "causal-inference")]
use super::MrArgs;
#[cfg(feature = "pca")]
use super::PcaArgs;
#[cfg(feature = "pheno-analysis")]
use super::PhenoAssocArgs;
#[cfg(feature = "pca")]
use super::ProjectArgs;
#[cfg(feature = "sample")]
use super::SampleArgs;
#[cfg(feature = "sample-qc")]
use super::SampleQcArgs;
#[cfg(feature = "variant-filter")]
use super::VariantFilterArgs;
#[cfg(feature = "variant-qc")]
use super::VariantQcArgs;
#[cfg(feature = "wgr")]
use super::WgrArgs;

/// Subcommands supported by the Python extension and other embedders (typed args, no argv).
#[derive(Debug)]
pub enum SupportedPythonCommand {
    #[cfg(feature = "gwas")]
    Gwas(GwasArgs),
    #[cfg(feature = "gwas")]
    GwasConditional(GwasConditionalArgs),
    #[cfg(feature = "gwas")]
    GwasConditionalLoci(GwasConditionalLociArgs),
    #[cfg(feature = "gwas")]
    Meta(MetaArgs),
    #[cfg(feature = "convert")]
    Convert(ConvertArgs),
    #[cfg(feature = "wgr")]
    Wgr(WgrArgs),
    #[cfg(feature = "pca")]
    Pca(PcaArgs),
    #[cfg(feature = "pca")]
    Project(ProjectArgs),
    #[cfg(feature = "pca")]
    Grm(GrmArgs),
    #[cfg(feature = "pca")]
    King(KingArgs),
    #[cfg(feature = "variant-qc")]
    VariantQc(VariantQcArgs),
    #[cfg(feature = "variant-filter")]
    VariantFilter(VariantFilterArgs),
    #[cfg(feature = "sample")]
    Sample(SampleArgs),
    #[cfg(feature = "burden")]
    Burden(BurdenArgs),
    #[cfg(feature = "sample-qc")]
    SampleQc(SampleQcArgs),
}

/// Run a supported embed subcommand with the same run-log session as the binary.
///
/// The caller (the PyO3 preflight) has already resolved the process settings,
/// applied typed logging, and configured the pool from the resolved budget;
/// this entry only opens the per-run session and dispatches. The run id is
/// the one already on the args, or a generated id written back onto them
/// before the handler runs, so the log and the metadata sidecar share it.
///
/// `flags` is the typed Python config's `log` / `no_log` / `quiet`. The CLI
/// reads those from argv; this is the path that does not parse argv.
pub fn run_python_subcommand(
    cmd: SupportedPythonCommand,
    threads: &empiroar_settings::Sourced<u32>,
    flags: EmbedLogFlags,
) -> Result<(), Box<dyn Error>> {
    // No logging init and no pool sizing here: the PyO3 preflight already
    // applied the resolved snapshot to the process. This entry only opens
    // the per-run session and dispatches.
    let mut cli = Cli {
        command: Some(python_command(cmd)),
        threads: None,
        settings: None,
        show_effective_settings: false,
        log: flags.log.clone(),
        no_log: flags.no_log,
        quiet: flags.quiet,
    };
    let log_session = super::dispatch_log::open_dispatch_log(&mut cli)?;
    let result = super::dispatch(&cli, threads);
    super::dispatch_log::finish_dispatch_log(log_session, &result);
    result
}

fn python_command(cmd: SupportedPythonCommand) -> Commands {
    match cmd {
        #[cfg(feature = "gwas")]
        SupportedPythonCommand::Gwas(args) => Commands::Gwas(args),
        #[cfg(feature = "gwas")]
        SupportedPythonCommand::GwasConditional(args) => Commands::GwasConditional(args),
        #[cfg(feature = "gwas")]
        SupportedPythonCommand::GwasConditionalLoci(args) => Commands::GwasConditionalLoci(args),
        #[cfg(feature = "gwas")]
        SupportedPythonCommand::Meta(args) => Commands::Meta(args),
        #[cfg(feature = "convert")]
        SupportedPythonCommand::Convert(args) => Commands::Convert(args),
        #[cfg(feature = "wgr")]
        SupportedPythonCommand::Wgr(args) => Commands::Wgr(args),
        #[cfg(feature = "pca")]
        SupportedPythonCommand::Pca(args) => Commands::Pca(args),
        #[cfg(feature = "pca")]
        SupportedPythonCommand::Project(args) => Commands::Project(args),
        #[cfg(feature = "pca")]
        SupportedPythonCommand::Grm(args) => Commands::Grm(args),
        #[cfg(feature = "pca")]
        SupportedPythonCommand::King(args) => Commands::King(args),
        #[cfg(feature = "variant-qc")]
        SupportedPythonCommand::VariantQc(args) => Commands::VariantQc(args),
        #[cfg(feature = "variant-filter")]
        SupportedPythonCommand::VariantFilter(args) => Commands::VariantFilter(args),
        #[cfg(feature = "sample")]
        SupportedPythonCommand::Sample(args) => Commands::Experimental(ExperimentalArgs {
            command: ExperimentalCommands::Sample(args),
        }),
        #[cfg(feature = "burden")]
        SupportedPythonCommand::Burden(args) => Commands::Experimental(ExperimentalArgs {
            command: ExperimentalCommands::Burden(args),
        }),
        #[cfg(feature = "sample-qc")]
        SupportedPythonCommand::SampleQc(args) => Commands::SampleQc(args),
    }
}

/// Run genome-wide conditional-loci analysis for an embedder (for example the
/// Python bindings) and return the resolved run-artifact root
/// (`{output}/conditional_loci/{label}_{pheno}_{sample_set}_{run_id}`) so it can
/// locate the `per_round/` and `summary/` datasets directly.
///
/// Opens the same run log as [`run`]. The run id is `args.gwas.annotations.run_id`,
/// or a generated id written onto the args when it is unset.
#[cfg(feature = "gwas")]
pub fn run_gwas_conditional_loci(
    args: &GwasConditionalLociArgs,
    threads: &empiroar_settings::Sourced<u32>,
    flags: EmbedLogFlags,
) -> Result<String, Box<dyn Error>> {
    let mut args = args.clone();
    let session = super::dispatch_log::open_embed_log(
        &mut args.gwas.annotations,
        &args.gwas.output,
        "gwas-conditional-loci",
        &flags,
    )?;
    let result = super::gwas::execute_conditional_loci(&args, threads);
    super::dispatch_log::finish_dispatch_log(
        Some(session),
        &result.as_ref().map(|_| ()).map_err(|err| err.to_string()),
    );
    result.map(|outcome| outcome.run_root)
}

/// Run the window LD report for an embedder (for example the Python bindings).
///
/// Returns the engine [`empiroar_ld::parquet_ld::LdReportSummary`]. The sidecar
/// id is `args.annotations.run_id`, or a generated id written onto the args
/// when it is unset. The run log uses that same id.
#[cfg(feature = "ld")]
pub fn run_ld_report(
    args: &LdArgs,
    threads: &empiroar_settings::Sourced<u32>,
    flags: EmbedLogFlags,
) -> Result<empiroar_ld::parquet_ld::LdReportSummary, Box<dyn Error>> {
    let mut args = args.clone();
    let output_root = empiroar_ld::run_metadata::ld_report_output_root(
        &args.output,
        args.partition_shard_rows > 0,
    );
    let session =
        super::dispatch_log::open_embed_log(&mut args.annotations, &output_root, "ld", &flags)?;
    let result = super::commands::execute_ld_report(&args, threads);
    super::dispatch_log::finish_dispatch_log(
        Some(session),
        &result.as_ref().map(|_| ()).map_err(|err| err.to_string()),
    );
    result
}

/// Run LD pruning for an embedder (for example the Python bindings).
///
/// Returns the per-sample-set [`empiroar_ld::ld_prune::SampleSetSummary`] list.
/// The sidecar id is `args.annotations.run_id`, or a generated id written onto
/// the args when it is unset. The run log uses that same id.
#[cfg(feature = "ld")]
pub fn run_ld_prune(
    args: &LdPruneArgs,
    threads: &empiroar_settings::Sourced<u32>,
    flags: EmbedLogFlags,
) -> Result<Vec<empiroar_ld::ld_prune::SampleSetSummary>, Box<dyn Error>> {
    let mut args = args.clone();
    let session = super::dispatch_log::open_embed_log(
        &mut args.annotations,
        &args.output,
        "ld-prune",
        &flags,
    )?;
    let result = super::commands::ld_prune_config_from_args(args.clone(), threads)
        .and_then(super::commands::execute_ld_prune);
    super::dispatch_log::finish_dispatch_log(
        Some(session),
        &result.as_ref().map(|_| ()).map_err(|err| err.to_string()),
    );
    result
}

/// Run LD clumping for an embedder (for example the Python bindings).
///
/// Returns the per-`(sample_set, phenotype)` [`empiroar_ld::ld_clump::ClumpUnitSummary`] list.
/// The sidecar id is `args.annotations.run_id`, or a generated id written onto
/// the args when it is unset. The run log uses that same id.
#[cfg(feature = "ld")]
pub fn run_ld_clump(
    args: &LdClumpArgs,
    threads: &empiroar_settings::Sourced<u32>,
    flags: EmbedLogFlags,
) -> Result<Vec<empiroar_ld::ld_clump::ClumpUnitSummary>, Box<dyn Error>> {
    let mut args = args.clone();
    let session = super::dispatch_log::open_embed_log(
        &mut args.annotations,
        &args.output,
        "ld-clump",
        &flags,
    )?;
    let result = super::ld_clump::execute_ld_clump(&args, threads);
    super::dispatch_log::finish_dispatch_log(
        Some(session),
        &result.as_ref().map(|_| ()).map_err(|err| err.to_string()),
    );
    result
}

/// Run pheno-assoc for an embedder (for example the Python bindings).
///
/// Returns the [`empiroar_pheno_analysis::PhenoAssocSummary`], whose `run_id`
/// is `args.annotations.run_id` or the id written onto the args here. The run
/// log uses that same id.
#[cfg(feature = "pheno-analysis")]
pub fn run_pheno_assoc(
    args: &PhenoAssocArgs,
    threads: &empiroar_settings::Sourced<u32>,
    flags: EmbedLogFlags,
) -> Result<empiroar_pheno_analysis::PhenoAssocSummary, Box<dyn Error>> {
    let mut args = args.clone();
    let session = super::dispatch_log::open_embed_log(
        &mut args.annotations,
        &args.output,
        "pheno-assoc",
        &flags,
    )?;
    let result = super::pheno_assoc::execute(&args, threads);
    super::dispatch_log::finish_dispatch_log(
        Some(session),
        &result.as_ref().map(|_| ()).map_err(|err| err.to_string()),
    );
    result
}

/// Run pairwise MR for an embedder (for example the Python bindings).
///
/// Opens a run-log session before the analysis and finishes it on every
/// outcome, the same close [`run_python_subcommand`] uses.
///
/// Returns the [`empiroar_experimental::causal_inference::runner::PairwiseMrSummary`],
/// whose `run_id` is `args.annotations.run_id` or the id written onto the args
/// here. The run log uses that same id. One entry point per topology, matching
/// the engine's shape: a multi-environment or network stage gets its own beside
/// this one rather than a mode flag on it.
#[cfg(feature = "causal-inference")]
pub fn run_mr(
    args: &MrArgs,
    threads: &empiroar_settings::Sourced<u32>,
    flags: EmbedLogFlags,
) -> Result<empiroar_experimental::causal_inference::runner::PairwiseMrSummary, Box<dyn Error>> {
    let mut args = args.clone();
    let session = super::dispatch_log::open_embed_log(
        &mut args.annotations,
        &args.output,
        "experimental-mr",
        &flags,
    )?;
    let result = super::experimental_mr::execute(&args, threads);
    super::dispatch_log::finish_dispatch_log(
        Some(session),
        &result.as_ref().map(|_| ()).map_err(|err| err.to_string()),
    );
    result
}

#[cfg(test)]
mod tests {
    use super::super::args;
    #[cfg(feature = "gwas")]
    use super::super::GwasArgs;
    #[cfg(feature = "wgr")]
    use super::super::WgrArgs;
    #[cfg(feature = "pca")]
    use super::super::{GrmArgs, KingArgs};

    /// The run-log slot is process-wide. Hold this for the whole test, not
    /// only around `open`: a parallel runtime test can take the slot between
    /// the open and the file assertion.
    fn logging_test_lock() -> std::sync::MutexGuard<'static, ()> {
        empiroar_runtime::run_log::logging_test_lock()
    }

    #[cfg(feature = "gwas")]
    #[test]
    fn run_python_subcommand_gwas_smoke_missing_inputs_returns_err() {
        let _slot = logging_test_lock();
        let args =
            GwasArgs::with_required_paths("/nonexistent/g", "/nonexistent/p", "/nonexistent/o");
        let r = super::run_python_subcommand(
            super::SupportedPythonCommand::Gwas(args),
            &super::super::test_budget(1),
            super::EmbedLogFlags::default(),
        );
        assert!(r.is_err());
    }

    #[cfg(feature = "wgr")]
    #[test]
    fn run_python_subcommand_wgr_smoke_missing_inputs_returns_err() {
        let _slot = logging_test_lock();
        let mut args = WgrArgs::with_required_paths(
            "/nonexistent/g",
            "/nonexistent/p",
            "/nonexistent/c",
            "/nonexistent/o",
        );
        args.annotations.run_id = Some("00000000-0000-0000-0000-000000000002".into());
        let r = super::run_python_subcommand(
            super::SupportedPythonCommand::Wgr(args),
            &super::super::test_budget(1),
            super::EmbedLogFlags::default(),
        );
        assert!(r.is_err());
    }

    #[cfg(feature = "pca")]
    #[test]
    fn run_python_subcommand_grm_smoke_missing_inputs_returns_err() {
        let _slot = logging_test_lock();
        let args = GrmArgs::with_required_paths("/nonexistent/g", "/nonexistent/o");
        let r = super::run_python_subcommand(
            super::SupportedPythonCommand::Grm(args),
            &super::super::test_budget(1),
            super::EmbedLogFlags::default(),
        );
        assert!(r.is_err());
    }

    #[cfg(feature = "pca")]
    #[test]
    fn run_python_subcommand_king_smoke_missing_inputs_returns_err() {
        let _slot = logging_test_lock();
        let args = KingArgs::with_required_paths("/nonexistent/g", "/nonexistent/o");
        let r = super::run_python_subcommand(
            super::SupportedPythonCommand::King(args),
            &super::super::test_budget(1),
            super::EmbedLogFlags::default(),
        );
        assert!(r.is_err());
    }

    /// The shared dispatch resolves one identity: the config's explicit id
    /// names the log, even when the engine then fails on missing inputs.
    #[cfg(feature = "pca")]
    #[test]
    fn king_explicit_id_names_the_log() {
        let _slot = logging_test_lock();
        let dir = tempfile::tempdir().expect("tempdir");
        let output = dir.path().to_string_lossy().into_owned();
        let mut args = KingArgs::with_required_paths("/nonexistent/g", output);
        args.annotations.run_id = Some("wf-1".to_string());
        let err = super::run_python_subcommand(
            super::SupportedPythonCommand::King(args),
            &super::super::test_budget(1),
            super::EmbedLogFlags::default(),
        )
        .expect_err("missing inputs fail the king engine");
        assert!(!err.to_string().is_empty(), "the engine error is kept");
        let path = dir.path().join("logs").join("king_run__wf-1.log");
        assert!(path.is_file(), "missing {}", path.display());
    }

    #[cfg(feature = "gwas")]
    #[test]
    fn embed_no_log_skips_the_run_log_the_typed_entry_opens() {
        let _slot = logging_test_lock();
        let dir = tempfile::tempdir().expect("tempdir");
        let output = dir.path().to_string_lossy().into_owned();
        let args = args::GwasArgs::with_required_paths("/nonexistent/g", "/nonexistent/p", &output);
        let err = super::run_python_subcommand(
            super::SupportedPythonCommand::Gwas(args),
            &super::super::test_budget(1),
            super::EmbedLogFlags {
                no_log: true,
                ..super::EmbedLogFlags::default()
            },
        )
        .expect_err("missing inputs fail the analysis");
        assert!(!err.to_string().is_empty());
        assert!(
            !dir.path().join("logs").exists(),
            "typed no_log must not create {{output}}/logs/"
        );
    }

    #[cfg(feature = "gwas")]
    #[test]
    fn embed_log_tees_the_failed_line_into_the_requested_file() {
        let _slot = logging_test_lock();
        let dir = tempfile::tempdir().expect("tempdir");
        let output = dir.path().to_string_lossy().into_owned();
        let tee = dir.path().join("explicit.log");
        let args = args::GwasArgs::with_required_paths("/nonexistent/g", "/nonexistent/p", &output);
        // The tee is process logging, not a session option: apply it through
        // the settings owner exactly as the pyo3 preflight would, then the
        // dispatch entry emits the failed line into it.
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
        let _ = super::run_python_subcommand(
            super::SupportedPythonCommand::Gwas(args),
            &super::super::test_budget(1),
            super::EmbedLogFlags::default(),
        );
        // The tee worker is async. CI's optimized profile returns from the
        // failed line before that worker has written it; the drain is the
        // join, and the read that follows must not poll.
        empiroar_runtime::logging::flush_file_tee();
        let text = std::fs::read_to_string(&tee).unwrap_or_else(|err| panic!("{tee:?}: {err}"));
        assert!(
            text.contains("ERROR") || text.contains("error"),
            "the explicit tee must contain the failed line: {text}"
        );
        // The banner names the applied snapshot's filter and its source.
        let banner = empiroar_runtime::logging::filter_banner();
        assert!(
            banner.contains("warn"),
            "quiet banner must name the warn directive: {banner}"
        );
        assert!(
            banner.contains("explicit"),
            "the banner names the explicit tier: {banner}"
        );
        assert!(
            !log::log_enabled!(log::Level::Info),
            "the applied warn filter must leave info disabled: {banner}"
        );
    }
}
