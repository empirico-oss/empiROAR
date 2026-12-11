//! Per-run log placement, open, and close for one CLI dispatch.
//!
//! The public facade is [`run_log_target`]: CLI dispatch and the Python
//! resolver share it so naming and roots cannot drift. [`open_dispatch_log`]
//! opens exactly that target after assigning the run id.

#[cfg(any(
    feature = "finemap",
    feature = "multicombo",
    feature = "causal-inference",
    feature = "gwas-filter",
    feature = "hail-filter",
    feature = "burden",
    feature = "sample"
))]
use super::args::ExperimentalCommands;
use super::args::{self, Cli, Commands};

pub(crate) fn command_output_root(cmd: &Commands) -> Option<&str> {
    match cmd {
        #[cfg(feature = "gwas")]
        Commands::Gwas(args) => Some(args.output.as_str()),
        #[cfg(feature = "gwas")]
        Commands::GwasConditional(args) => Some(args.gwas.output.as_str()),
        #[cfg(feature = "gwas")]
        Commands::GwasConditionalLoci(args) => Some(args.gwas.output.as_str()),
        #[cfg(feature = "gwas")]
        Commands::Meta(args) => Some(args.output.as_str()),
        #[cfg(feature = "convert")]
        Commands::Convert(args) => Some(args.output.as_str()),
        #[cfg(feature = "wgr")]
        Commands::Wgr(args) => Some(args.output.as_str()),
        #[cfg(feature = "pca")]
        Commands::Pca(args) => Some(args.output.as_str()),
        #[cfg(feature = "pca")]
        Commands::Project(args) => Some(args.output.as_str()),
        #[cfg(feature = "pca")]
        Commands::Grm(args) => Some(args.output.as_str()),
        #[cfg(feature = "pca")]
        Commands::GrmGather(args) => Some(args.output.as_str()),
        #[cfg(feature = "pca")]
        Commands::King(args) => Some(args.output.as_str()),
        #[cfg(feature = "variant-qc")]
        Commands::VariantQc(args) => Some(args.output.as_str()),
        #[cfg(feature = "sample-qc")]
        Commands::SampleQc(args) => Some(args.output.as_str()),
        #[cfg(feature = "variant-filter")]
        Commands::VariantFilter(args) => Some(args.output.as_str()),
        #[cfg(feature = "ld")]
        Commands::LdPrune(args) => Some(args.output.as_str()),
        #[cfg(feature = "ld")]
        Commands::LdClump(args) => Some(args.output.as_str()),
        #[cfg(feature = "ld")]
        Commands::Ld(args) => Some(args.output.as_str()),
        #[cfg(feature = "pheno-analysis")]
        Commands::PhenoAssoc(args) => Some(args.output.as_str()),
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
            ExperimentalCommands::Mr(mr) => Some(mr.output.as_str()),
            #[cfg(feature = "gwas-filter")]
            ExperimentalCommands::GwasFilter(args) => Some(args.output.as_str()),
            #[cfg(feature = "hail-filter")]
            ExperimentalCommands::HailFilter(args) => Some(args.output.as_str()),
            #[cfg(feature = "finemap")]
            ExperimentalCommands::FinemapSusiex(args) => Some(args.output.as_str()),
            #[cfg(feature = "multicombo")]
            ExperimentalCommands::Multicombo(args) => Some(args.output.as_str()),
            #[cfg(feature = "burden")]
            ExperimentalCommands::Burden(args) => Some(args.output.as_str()),
            #[cfg(feature = "sample")]
            ExperimentalCommands::Sample(args) => Some(args.output.as_str()),
        },
        Commands::Citation(_) | Commands::Help => None,
        #[cfg(feature = "otel")]
        Commands::OtelTrace(_) => None,
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

/// The run annotations every tool carries; `None` for the commands that run
/// no tool.
pub(crate) fn command_annotations(cmd: &mut Commands) -> Option<&mut args::RunAnnotationArgs> {
    use args::RunAnnotated;
    let annotations = match cmd {
        #[cfg(feature = "gwas")]
        Commands::Gwas(args) => args.annotations_mut(),
        #[cfg(feature = "gwas")]
        Commands::GwasConditional(args) => args.annotations_mut(),
        #[cfg(feature = "gwas")]
        Commands::GwasConditionalLoci(args) => args.annotations_mut(),
        #[cfg(feature = "gwas")]
        Commands::Meta(args) => args.annotations_mut(),
        #[cfg(feature = "convert")]
        Commands::Convert(args) => args.annotations_mut(),
        #[cfg(feature = "wgr")]
        Commands::Wgr(args) => args.annotations_mut(),
        #[cfg(feature = "pca")]
        Commands::Pca(args) => args.annotations_mut(),
        #[cfg(feature = "pca")]
        Commands::Project(args) => args.annotations_mut(),
        #[cfg(feature = "pca")]
        Commands::Grm(args) => args.annotations_mut(),
        #[cfg(feature = "pca")]
        Commands::GrmGather(args) => args.annotations_mut(),
        #[cfg(feature = "pca")]
        Commands::King(args) => args.annotations_mut(),
        #[cfg(feature = "variant-qc")]
        Commands::VariantQc(args) => args.annotations_mut(),
        #[cfg(feature = "sample-qc")]
        Commands::SampleQc(args) => args.annotations_mut(),
        #[cfg(feature = "variant-filter")]
        Commands::VariantFilter(args) => args.annotations_mut(),
        #[cfg(feature = "ld")]
        Commands::LdPrune(args) => args.annotations_mut(),
        #[cfg(feature = "ld")]
        Commands::LdClump(args) => args.annotations_mut(),
        #[cfg(feature = "ld")]
        Commands::Ld(args) => args.annotations_mut(),
        #[cfg(feature = "pheno-analysis")]
        Commands::PhenoAssoc(args) => args.annotations_mut(),
        #[cfg(any(
            feature = "finemap",
            feature = "multicombo",
            feature = "causal-inference",
            feature = "gwas-filter",
            feature = "hail-filter",
            feature = "burden",
            feature = "sample"
        ))]
        Commands::Experimental(experimental) => match &mut experimental.command {
            #[cfg(feature = "causal-inference")]
            ExperimentalCommands::Mr(args) => args.annotations_mut(),
            #[cfg(feature = "gwas-filter")]
            ExperimentalCommands::GwasFilter(args) => args.annotations_mut(),
            #[cfg(feature = "hail-filter")]
            ExperimentalCommands::HailFilter(args) => args.annotations_mut(),
            #[cfg(feature = "finemap")]
            ExperimentalCommands::FinemapSusiex(args) => args.annotations_mut(),
            #[cfg(feature = "multicombo")]
            ExperimentalCommands::Multicombo(args) => args.annotations_mut(),
            #[cfg(feature = "burden")]
            ExperimentalCommands::Burden(args) => args.annotations_mut(),
            #[cfg(feature = "sample")]
            ExperimentalCommands::Sample(args) => args.annotations_mut(),
        },
        #[cfg(feature = "otel")]
        Commands::OtelTrace(_) => return None,
        Commands::Citation(_) | Commands::Help => return None,
    };
    Some(annotations)
}

/// Id for the run log, assigned on the command's annotations so the log and,
/// where the tool writes one, the run record share it.
///
/// `Ok(None)` is a command that runs no tool. An invalid caller override is
/// [`empiroar_runtime::run_metadata::RunIdError`] before any handler runs; the
/// raw string stays on the args.
pub(crate) fn assign_dispatch_run_id(
    cmd: &mut Commands,
) -> Result<Option<String>, empiroar_runtime::run_metadata::RunIdError> {
    command_annotations(cmd)
        .map(args::RunAnnotationArgs::assign_run_id)
        .transpose()
}

/// Assign the run id on `annotations`, then open the embed entry's run log
/// with it. An invalid override is an error before any path is joined, the
/// same policy [`open_dispatch_log`] applies.
pub(crate) fn open_embed_log(
    annotations: &mut args::RunAnnotationArgs,
    output_root: &str,
    command: &str,
    flags: &EmbedLogFlags,
) -> Result<empiroar_runtime::run_log::RunLogSession, empiroar_runtime::run_metadata::RunIdError> {
    let run_id = annotations.assign_run_id()?;
    Ok(empiroar_runtime::run_log::RunLogSession::open(
        output_root,
        command,
        &run_id,
        flags.policy(),
    ))
}

/// Directory that owns `{root}/logs/` and, where the command writes one,
/// `{root}/metadata/`.
///
/// Most commands pass `--output` as that directory. A single-file `ld` report
/// and a `convert` export pass a file or a fileset prefix. Opening the log on
/// that path creates `pairs.parquet/logs/` or `out.vcf/logs/` and turns the
/// result path into a directory. The sidecar writer for `ld` already uses the
/// parent ([`empiroar_ld::run_metadata::ld_report_output_root`]).
pub(crate) fn log_output_root(cmd: &Commands) -> Option<String> {
    match cmd {
        #[cfg(feature = "ld")]
        Commands::Ld(args) => Some(empiroar_ld::run_metadata::ld_report_output_root(
            &args.output,
            args.partition_shard_rows > 0,
        )),
        #[cfg(feature = "convert")]
        Commands::Convert(args) => Some(convert_log_root(args)),
        _ => command_output_root(cmd).map(str::to_string),
    }
}

/// Roar ingest writes a dataset directory at `--output`. An export writes a
/// file or a fileset prefix there, so the log goes in the parent directory.
///
/// `--to roar` is the only directory output. Every other `--to` value is an
/// export file or prefix.
#[cfg(feature = "convert")]
pub(crate) fn convert_log_root(args: &args::ConvertArgs) -> String {
    let writes_directory = args.to == args::OutputFormat::Roar;
    if writes_directory {
        args.output.clone()
    } else {
        empiroar_storage::parent_dir(&args.output)
    }
}

pub(crate) fn dispatch_log_policy(cli: &Cli) -> empiroar_runtime::run_log::RunLogPolicy {
    empiroar_runtime::run_log::RunLogPolicy {
        disabled: cli.no_log,
    }
}

/// `log` / `no_log` / `quiet` from a typed Python config.
///
/// The CLI reads these from argv. `Tool.run` and the retained conditional
/// entry points do not parse argv, so the binding passes the config fields
/// here. [`Self::policy`] is what the per-run session opens with. `log` and
/// `quiet` reach the process through the settings preflight that resolved
/// the caller's snapshot (`--log` is the explicit tier of `logging.file`,
/// `--quiet` the quiet profile).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EmbedLogFlags {
    pub log: Option<String>,
    pub no_log: bool,
    pub quiet: bool,
}

impl EmbedLogFlags {
    pub fn policy(&self) -> empiroar_runtime::run_log::RunLogPolicy {
        empiroar_runtime::run_log::RunLogPolicy {
            disabled: self.no_log,
        }
    }
}

/// Object name for `{output}/logs/{name}_run__{id}.log`.
///
/// Same as [`command_span_name`] except `meta`, whose log matches the sidecar
/// prefix (`meta_ivw_fe`, `meta_ivw_re_dl`). An unresolved `--meta-method`
/// stays `meta` so the handler's unknown-method error is still recorded.
pub(crate) fn dispatch_log_command(cmd: &Commands) -> String {
    match cmd {
        #[cfg(feature = "gwas")]
        Commands::Meta(args) => meta_log_command(&args.meta_method),
        other => super::command_span_name(other).to_string(),
    }
}

#[cfg(feature = "gwas")]
pub(crate) fn meta_log_command(method_id: &str) -> String {
    crate::gwas::meta::lookup_meta_method_descriptor(method_id)
        .map(|method| method.metadata_file_prefix.to_string())
        .unwrap_or_else(|| "meta".to_string())
}

/// Log root and object-name command for one dispatch.
///
/// The object name is [`empiroar_runtime::run_log::run_log_object_name`]
/// applied to `command` and a run id. The facade is deliberately one public
/// function: the Python location resolver calls it so CLI dispatch and the
/// bindings cannot drift on naming or roots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunLogTarget {
    /// Directory that owns `{root}/logs/`.
    pub output_root: String,
    /// Command prefix in `{output_root}/logs/{command}_run__{id}.log`.
    pub command: String,
}

/// Where this command's run log is written; None when it writes no run log
/// (help, otel-trace, or no output root).
///
/// [`open_dispatch_log`] opens exactly this target, so the CLI and the Python
/// resolver share one source for placement.
pub fn run_log_target(cmd: &Commands) -> Option<RunLogTarget> {
    let command = dispatch_log_command(cmd);
    if command == "help" || command == "otel-trace" {
        return None;
    }
    Some(RunLogTarget {
        output_root: log_output_root(cmd)?,
        command,
    })
}

/// Refusals a command makes before its run log opens, because opening the
/// log creates `{output}/logs/`. Multicombo refuses an `--output` at or
/// inside `--input`; the GWAS commands refuse a width with a memory budget.
fn refuse_before_log(cmd: &Commands) -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(feature = "gwas")]
    use super::commands::refuse_width_with_budget as slice_flags;
    match cmd {
        #[cfg(feature = "gwas")]
        Commands::Gwas(args) => slice_flags(args),
        #[cfg(feature = "gwas")]
        Commands::GwasConditional(args) => slice_flags(&args.gwas),
        #[cfg(feature = "gwas")]
        Commands::GwasConditionalLoci(args) => slice_flags(&args.gwas),
        #[cfg(feature = "multicombo")]
        Commands::Experimental(experimental) => match &experimental.command {
            ExperimentalCommands::Multicombo(multicombo) => {
                super::experimental_multicombo::refuse_before_log(multicombo)
            }
            #[allow(unreachable_patterns)]
            _ => Ok(()),
        },
        _ => Ok(()),
    }
}

/// Why [`open_dispatch_log`] opened nothing and the run must stop.
#[derive(Debug)]
pub(crate) enum DispatchLogError {
    /// An invalid caller run-id override. No path was joined with it.
    RunId(empiroar_runtime::run_metadata::RunIdError),
    /// A command's refusal that must precede anything under its output.
    Refused(Box<dyn std::error::Error>),
}

impl std::fmt::Display for DispatchLogError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RunId(error) => error.fmt(f),
            Self::Refused(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for DispatchLogError {}

impl From<empiroar_runtime::run_metadata::RunIdError> for DispatchLogError {
    fn from(error: empiroar_runtime::run_metadata::RunIdError) -> Self {
        Self::RunId(error)
    }
}

/// Open the dispatch run log, or `None` when the command has no log
/// (help, otel-trace, or no output root).
///
/// Every entry point opens the log here, so a [`refuse_before_log`] refusal
/// always comes first: logged like a failed run (it reaches an explicit
/// `--log` tee, which logging init already opened) and returned before
/// anything exists under `--output`. [`DispatchLogError::RunId`] is an
/// invalid caller override: nothing has run and no path has been joined
/// with the raw string.
pub(crate) fn open_dispatch_log(
    cli: &mut Cli,
) -> Result<Option<empiroar_runtime::run_log::RunLogSession>, DispatchLogError> {
    let Some(cmd) = cli.command.as_mut() else {
        return Ok(None);
    };
    if let Err(refusal) = refuse_before_log(cmd) {
        dispatch_log_outcome(&Err::<(), _>(refusal.to_string()));
        return Err(DispatchLogError::Refused(refusal));
    }
    let Some(target) = run_log_target(cmd) else {
        return Ok(None);
    };
    // Assign before `open`. `--no-log` still needs the id on the args so the
    // run record and the unused log name share it. `open` returns an unowned
    // session when the policy disables the file.
    let Some(run_id) = assign_dispatch_run_id(cmd)? else {
        return Ok(None);
    };
    Ok(Some(empiroar_runtime::run_log::RunLogSession::open(
        &target.output_root,
        &target.command,
        &run_id,
        dispatch_log_policy(cli),
    )))
}

pub(crate) fn finish_dispatch_log(
    session: Option<empiroar_runtime::run_log::RunLogSession>,
    result: &Result<(), impl ToString>,
) {
    let Some(session) = session else {
        return;
    };
    session.finish(dispatch_log_outcome(result));
}

/// Classify the session close from the returned error.
///
/// Python `run_cancellable` can set the process cancel flag after the worker
/// has already returned `Err`. Preferring that flag would close a failed cloud
/// run as cancelled and skip publishing `{command}_run__{id}.log`. A cancel is
/// the returned message, the same marker the bindings use.
pub(crate) fn dispatch_log_outcome(
    result: &Result<(), impl ToString>,
) -> empiroar_runtime::run_log::RunLogOutcome {
    match result {
        Ok(()) => empiroar_runtime::run_log::RunLogOutcome::Success,
        Err(err) => {
            let message = err.to_string();
            // Equality, not `contains`. An analysis error that quotes the
            // marker must stay Failed. Callers that still have the error
            // value match `Cancelled` before stringifying.
            if message == empiroar_core::cancel::CANCELLED_MESSAGE {
                empiroar_runtime::run_log::RunLogOutcome::Cancelled
            } else {
                log::error!("{message}");
                empiroar_runtime::run_log::RunLogOutcome::Failed(message)
            }
        }
    }
}

#[cfg(test)]
mod dispatch_log_outcome_tests {
    use super::dispatch_log_outcome;
    use empiroar_core::cancel::{self, Cancelled};
    use empiroar_runtime::run_log::RunLogOutcome;

    fn hold_cancel_flag() -> std::sync::MutexGuard<'static, ()> {
        let guard = cancel::cancel_test_lock();
        cancel::reset_cancel();
        guard
    }

    #[test]
    fn a_failed_result_stays_failed_when_the_cancel_flag_is_set() {
        let _guard = hold_cancel_flag();
        cancel::request_cancel();
        let outcome = dispatch_log_outcome(&Err::<(), _>("boom: something broke"));
        assert_eq!(
            outcome,
            RunLogOutcome::Failed("boom: something broke".to_string())
        );
        assert!(cancel::is_cancelled(), "the flag is not the classifier");
    }

    #[test]
    fn a_cancel_marker_closes_as_cancelled_without_the_flag() {
        let _guard = hold_cancel_flag();
        assert!(!cancel::is_cancelled());
        let outcome = dispatch_log_outcome(&Err::<(), _>(Cancelled.to_string()));
        assert_eq!(outcome, RunLogOutcome::Cancelled);
    }

    #[test]
    fn a_message_that_quotes_the_cancel_marker_stays_failed() {
        let _guard = hold_cancel_flag();
        let message = format!("analysis failed: {}", cancel::CANCELLED_MESSAGE);
        let outcome = dispatch_log_outcome(&Err::<(), _>(message.clone()));
        assert_eq!(outcome, RunLogOutcome::Failed(message));
    }

    #[test]
    fn an_exact_cancel_marker_closes_as_cancelled() {
        let _guard = hold_cancel_flag();
        let outcome = dispatch_log_outcome(&Err::<(), _>(cancel::CANCELLED_MESSAGE.to_string()));
        assert_eq!(outcome, RunLogOutcome::Cancelled);
    }

    #[test]
    fn success_stays_success_when_the_cancel_flag_is_set() {
        let _guard = hold_cancel_flag();
        cancel::request_cancel();
        assert_eq!(
            dispatch_log_outcome(&Ok::<(), String>(())),
            RunLogOutcome::Success
        );
    }
}
