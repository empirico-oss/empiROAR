//! GWAS execution entry points, in-memory versus persisted output, and inline meta orchestration.

use std::error::Error;
use std::fs;
use std::sync::{Arc, Mutex};

use log::info;

use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_runtime::parameter_report::{ParameterReport, ParameterSource};
use empiroar_runtime::run_metadata::{RunAnnotations, RunReport, RunSession};
use empiroar_storage::{WriteMode, WriteModeSupport};

use super::inputs::{explicit_schedule, InputsError, PhenotypeTableOptions, RunInputs};
use super::prepare::{prepare_gwas_pipeline, prepare_gwas_pipeline_from, Prepared};
use super::reports::{
    gwas_run_settings_with_explicit, run_persisted, FailedPhenotypeTimings, GwasRunReports,
};
use super::GwasConfig;

/// Handle to an active inline meta-analysis run, captured before the GWAS run
/// so its report can be built afterward.
pub(crate) struct InlineMetaContext {
    pub(crate) observer: Arc<crate::meta::MetaBlockObserver>,
    pub(crate) context: crate::meta::MetaRunContext,
}

/// Run one GWAS from a resolved config; the run id is
/// `config.annotations.run_id`, generated when absent.
///
/// A config that did not pass through the CLI or Python boundary has an empty
/// occurrence set: every report entry is `default` or `derived`. Call
/// [`execute_gwas_analysis_with_occurrences`] when the boundary captured a set.
pub fn execute_gwas_analysis(
    config: GwasConfig,
) -> Result<Option<Vec<crate::AssociationResult>>, Box<dyn Error>> {
    execute_gwas_analysis_with_occurrences(
        config,
        std::collections::BTreeSet::new(),
        ParameterSource::Cli,
        false,
        SharedRunHandles::default(),
    )
}

/// [`execute_gwas_analysis`] with the boundary occurrence set.
///
/// `explicit` is the set of canonical field names the operator passed.
/// Membership, not equality with a default, decides `explicit` versus
/// `default`. `threads_explicit` covers `--threads` / the Python `threads`
/// keyword, which the occurrence extractor excludes. `source` is `Cli` or
/// `Python`.
pub fn execute_gwas_analysis_with_occurrences(
    config: GwasConfig,
    explicit: std::collections::BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
    handles: SharedRunHandles,
) -> Result<Option<Vec<crate::AssociationResult>>, Box<dyn Error>> {
    execute_gwas_analysis_with_report_flags(
        config,
        explicit,
        source,
        threads_explicit,
        false,
        None,
        handles,
    )
}

/// [`execute_gwas_analysis_with_occurrences`] plus flags that do not survive
/// on [`GwasConfig`]. `output_schema_allow_partial` is the CLI/Python flag;
/// the schema object keeps only the resolved columns.
pub fn execute_gwas_analysis_with_report_flags(
    config: GwasConfig,
    explicit: std::collections::BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
    output_schema_allow_partial: bool,
    variant_list_source: Option<String>,
    handles: SharedRunHandles,
) -> Result<Option<Vec<crate::AssociationResult>>, Box<dyn Error>> {
    let invocation = crate::parameter_report::GwasInvocation {
        config,
        explicit,
        source,
        threads_explicit,
        output_schema_allow_partial,
        variant_list_source,
        variant_list_id_count: None,
    };
    execute_gwas_invocation(invocation, handles)
}

/// The fixed per-run costs a caller that calls [`execute_gwas_analysis`] in a
/// loop should pay once instead of once per call.
///
/// Both are I/O against the same paths with the same arguments every time: the
/// genotype repository open is a whole-object GET of `metadata.json`, and the
/// LOCO open lists the configured roots and reads every listed
/// `sample_set_id=/chrom=/phenotype_id=` partition once to count coverage. The
/// conditional orchestrators call [`execute_gwas_analysis`] once per
/// conditioning round, so both become per-round costs there.
///
/// `Default::default()` — no open repository, an empty cache — reproduces the
/// behaviour of a run that shares nothing: the repository and the LOCO roots
/// are opened here, and the cache is dropped after preparation, so each
/// chromosome's offsets live only while its scope is open.
#[derive(Clone, Default)]
pub struct SharedRunHandles {
    /// Must have come from [`open_genotype_repository`] for the same
    /// `config.genetic_data_path` and `config.block_size`. `None` opens one per
    /// call.
    pub genotype_repository: Option<Arc<ParquetGenotypeRepository>>,
    /// The opened LOCO roots: listing, coverage counts, and the last
    /// chromosome read, which a next round asking for the same first
    /// (phenotypes, chromosome) reuses. Keyed on the open arguments, so a
    /// cache shared with a call that asks for different sample sets,
    /// phenotypes or chromosomes reopens rather than answering from the
    /// wrong offsets.
    pub loco_offsets: Arc<crate::loco_offset_repo::LocoOffsetCache>,
}

/// [`execute_gwas_analysis`], reusing per-run state the caller already built.
///
/// Only handles are shared. Everything the run derives from them — sample ids,
/// the sample index, the dataset coding, the runner and processor that consume
/// the offsets — is still derived per call, so sharing cannot change a result.
pub fn execute_gwas_analysis_with_shared_handles(
    config: GwasConfig,
    handles: SharedRunHandles,
) -> Result<Option<Vec<crate::AssociationResult>>, Box<dyn Error>> {
    execute_gwas_analysis_with_occurrences(
        config,
        std::collections::BTreeSet::new(),
        ParameterSource::Cli,
        false,
        handles,
    )
}

fn execute_gwas_invocation(
    invocation: crate::parameter_report::GwasInvocation,
    handles: SharedRunHandles,
) -> Result<Option<Vec<crate::AssociationResult>>, Box<dyn Error>> {
    let config = &invocation.config;
    let write_mode = WriteModeSupport {
        overwrite: true,
        append_skip_existing: true,
    }
    .admit(
        (),
        config.write_mode,
        "gwas",
        "per-(sample set, chromosome, phenotype) partitions",
    )?
    .mode();
    let report = invocation
        .parameter_report()
        .map_err(|error| format!("GWAS parameter report: {error}"))?;
    // `#[instrument]` resolves the OTel parent from thread-local `Context::current()`, which can
    // drift from the tracing span stack and produce a new root trace. Use the same explicit
    // context-sync pattern as `span_block!` so the parent is always the tracing-stack span
    // (`empiroar.gwas` from `run_command_in_otel_span`).
    #[cfg(feature = "otel")]
    let _otel_ctx_guard = {
        use ::tracing_opentelemetry::OpenTelemetrySpanExt;
        ::tracing::Span::current().context().attach()
    };
    #[cfg(feature = "otel")]
    let _span =
        ::tracing::info_span!(target: "empiroar", "commands.execute_gwas_analysis").entered();

    // In-memory runs (one conditional round) write no sidecar and do not log
    // a parameter banner or a resolved-strategy block. The conditional runner
    // logs its own parameter report only.
    let result = if invocation.config.return_results_in_memory {
        execute_in_memory(invocation.config, handles, write_mode)
    } else {
        execute_persisted(invocation, handles, report, write_mode).map(|()| None)
    };

    #[cfg(feature = "otel")]
    empiroar_runtime::telemetry::clear_gwas_run_id();
    #[cfg(feature = "otel")]
    empiroar_runtime::telemetry::flush_traces();

    result
}

fn execute_in_memory(
    config: GwasConfig,
    handles: SharedRunHandles,
    write_mode: WriteMode,
) -> Result<Option<Vec<crate::AssociationResult>>, Box<dyn Error>> {
    #[cfg(feature = "otel")]
    empiroar_runtime::telemetry::set_gwas_run_id(config.annotations.resolve_run_id().as_str());
    match prepare_gwas_pipeline(config, handles, None, None, write_mode)? {
        Prepared::Run(prepared) => run_in_memory(*prepared),
        Prepared::Complete(_) => Ok(None),
    }
}

/// Stepwise conditional analysis: all pipeline configuration (covariates +
/// conditioning, sample sets, QC, LOCO, regional filter, trait type) is
/// applied; enable result capture, apply variant filtering, run, and return
/// the association rows directly, skipping the staging/compaction sink.
pub(super) fn run_in_memory(
    prepared: super::prepare::PreparedGwas,
) -> Result<Option<Vec<crate::AssociationResult>>, Box<dyn Error>> {
    let mut streaming_runner = prepared.streaming_runner.with_result_capture();
    if let Some(target_variant_ids) = prepared.variant_ids_to_load {
        streaming_runner = streaming_runner.with_allowlist(target_variant_ids);
    }
    info!("Running region GWAS with in-memory result capture (conditional analysis)");
    Ok(streaming_runner.run()?.into_rows())
}

/// A run that writes partitions: its sidecar session starts before any input
/// is opened, and the inline meta session (when configured) starts beside it,
/// so a GWAS failure records `status=failed` in both. A `--memory-budget` run
/// opens its inputs and checks the budget first; a budget it cannot meet is
/// the one failure that writes neither sidecar.
fn execute_persisted(
    invocation: crate::parameter_report::GwasInvocation,
    handles: SharedRunHandles,
    report: ParameterReport,
    write_mode: WriteMode,
) -> Result<(), Box<dyn Error>> {
    let config = invocation.config;
    let opened = RunSession::open(
        crate::metadata::GWAS_RUN,
        config.annotations.clone(),
        config.output_path.clone(),
        write_mode,
    );
    let session = match opened {
        Ok(session) => session,
        Err(error) => {
            // A rejection before the session still logs the resolved report.
            // There is no sidecar to store it on.
            report.log(
                "gwas",
                config.annotations.run_id.as_ref().map(|id| id.as_str()),
            );
            crate::resolved_strategy::from_config(&config, &invocation.explicit).log();
            return Err(error.into());
        }
    };
    let session = session.with_parameter_report(report.clone());
    report.log("gwas", Some(session.run_id().as_str()));
    #[cfg(feature = "otel")]
    empiroar_runtime::telemetry::set_gwas_run_id(session.run_id().as_str());
    // Filled by the work closure when the runner returns `Err`. `failed_payload`
    // runs only after that return, so a scored pass is still on the document
    // `session.fail` writes. Empty until prepare finishes, which is correct:
    // a failure before prepare has no phenotype timings.
    let failed_timings: Arc<Mutex<Option<FailedPhenotypeTimings>>> = Arc::new(Mutex::new(None));
    let failed_timings_for_payload = Arc::clone(&failed_timings);
    let inline = crate::parameter_report::GwasInvocation {
        config: config.clone(),
        explicit: invocation.explicit,
        source: invocation.source,
        threads_explicit: invocation.threads_explicit,
        output_schema_allow_partial: invocation.output_schema_allow_partial,
        variant_list_source: invocation.variant_list_source.clone(),
        variant_list_id_count: invocation.variant_list_id_count,
    };
    crate::resolved_strategy::GwasStrategyReport::from_invocation(&inline).log();
    // Only a budget the run cannot meet stops here, with no sidecar. Any
    // other error reaches the session, which records the failed run.
    let inputs = match config
        .validate_run()
        .map_err(InputsError::Failed)
        .and_then(|()| RunInputs::resolve(&config, handles, PhenotypeTableOptions::default()))
    {
        Ok(inputs) => Ok(inputs),
        Err(InputsError::Budget(refusal)) => return Err(refusal),
        Err(InputsError::Failed(error)) => Err(error),
    };
    // Every sidecar this run writes, failed or fully resumed, records the
    // width chosen before the session: the `--phenotype-batch-size` value
    // always, a budget's once it is decided. A budgeted run that fails
    // before its decision has no width; its parameter report still names
    // `--memory-budget`.
    let settings = crate::metadata::GwasRunSettings {
        scheduling: match &inputs {
            Ok(inputs) => inputs.schedule(),
            Err(_) => explicit_schedule(&config),
        },
        ..gwas_run_settings_with_explicit(&config, &inline.explicit)
    };
    let failed_settings = settings.clone();
    let strategy_line = settings
        .resolved_strategy
        .as_ref()
        .map(crate::resolved_strategy::ResolvedGwasStrategy::brief_line);
    let outcome = session.run_reporting(
        |gwas| {
            let report = match InlineMeta::start(&inline, gwas, write_mode)? {
                None => {
                    execute_persisted_body(
                        config,
                        inputs?,
                        settings,
                        None,
                        gwas,
                        write_mode,
                        &failed_timings,
                    )?
                    .gwas
                }
                Some(meta) => meta.run(|plan| {
                    execute_persisted_body(
                        config,
                        inputs?,
                        settings,
                        Some(plan),
                        gwas,
                        write_mode,
                        &failed_timings,
                    )
                })?,
            };
            Ok(((), report))
        },
        |error| {
            let recorded = failed_timings_for_payload
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take();
            let payload = match recorded {
                Some(recorded) => crate::metadata::GwasRunMetadata::without_results_with_timings(
                    failed_settings.clone(),
                    &recorded.sample_set_inputs,
                    Some(&recorded.phenotype_chunk_seconds),
                ),
                None => crate::metadata::GwasRunMetadata::without_results(failed_settings),
            };
            payload.failed_with(error)
        },
    );
    if let (Err(_), Some(line)) = (&outcome, &strategy_line) {
        info!("GWAS strategy: {line}");
    }
    outcome
}

/// The inline meta sidecar session and what the GWAS body needs to feed it.
struct InlineMeta {
    session: RunSession,
    plan: InlineMetaPlan,
}

/// Inline meta configuration fixed when its session starts.
///
/// `storage` serves `output_dir`, which may sit in another bucket than
/// `--output`, so the plan builds its own sink rather than letting the GWAS
/// body hand it the `--output` backend.
pub(crate) struct InlineMetaPlan {
    pub(crate) context: crate::meta::MetaRunContext,
    pub(crate) output_dir: String,
    pub(crate) storage: Arc<dyn empiroar_storage::StorageBackend>,
    /// The meta session's own run id, retained here so the published leaf
    /// name (`<session_run_id>-part-001.parquet`) comes from the meta session
    /// itself. It equals the parent GWAS id — the session is opened
    /// with the GWAS run id — but the plan deliberately does not rely on
    /// that: the fresh GWAS staging UUID stays a separate value, and a future
    /// meta-specific id would flow through unchanged.
    pub(crate) session_run_id: String,
}

impl InlineMetaPlan {
    pub(crate) fn new(
        config: &GwasConfig,
        method: crate::meta::MetaMethodDescriptor,
        output_dir: String,
        storage: Arc<dyn empiroar_storage::StorageBackend>,
        session_run_id: String,
    ) -> Self {
        Self {
            context: crate::meta::MetaRunContext {
                method,
                cohorts: Vec::new(),
                min_cohorts: config.meta_min_cohorts,
                require_all_cohorts: config.meta_require_all_cohorts,
                firth_se: crate::meta::FirthSeProvenance::inline(),
                min_cohort_mcc: config.meta_min_cohort_mcc,
                min_mcc: config.meta_cohort_admission.min_mcc(),
                min_mac: config.meta_cohort_admission.min_mac(),
                regression_types: config.meta_regression_types.as_csv(),
                warnings: Vec::new(),
            },
            output_dir,
            storage,
            session_run_id,
        }
    }

    /// The meta sink under `config`'s meta gates, staging under its working
    /// directory and writing `output_dir` through this plan's backend.
    ///
    /// `staging_run_id` keys the local scratch tree and stays independent
    /// of the session id that names the published leaf.
    pub(crate) fn sink_builder<'a>(
        &'a self,
        config: &'a GwasConfig,
        staging_run_id: &'a str,
        resolver: Arc<crate::meta::CohortResolver>,
    ) -> crate::meta::MetaSinkBuilder<'a> {
        crate::meta::MetaSinkBuilder::new(
            &config.working_dir,
            staging_run_id,
            &self.session_run_id,
            &self.output_dir,
            self.storage.clone(),
            resolver,
        )
        .method(self.context.method)
        .min_cohorts(config.meta_min_cohorts)
        .min_cohort_mcc(config.meta_min_cohort_mcc)
        .cohort_admission(config.meta_cohort_admission)
        .regression_types(config.meta_regression_types.clone())
        .require_all_cohorts(config.meta_require_all_cohorts)
        .compaction_workers(config.meta_compaction_workers)
    }
}

/// The inline meta plan is the cross product of the resolved GWAS phenotype
/// and chromosome axes. Both the all-skipped probe and sink must use it.
pub(crate) fn planned_inline_meta_partitions(
    phenotypes: &[String],
    chromosomes: &[String],
) -> Vec<(String, String)> {
    phenotypes
        .iter()
        .flat_map(|phenotype| {
            chromosomes
                .iter()
                .map(move |chrom| (phenotype.clone(), chrom.clone()))
        })
        .collect()
}

/// The inline meta report. Provenance is the GWAS occurrence set: the
/// meta flags are GWAS flags (`meta_output_dir`, `meta_method`, ...).
fn inline_meta_report(
    config: &GwasConfig,
    output_dir: &str,
    write_mode: WriteMode,
    explicit: &std::collections::BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
) -> Result<ParameterReport, Box<dyn Error>> {
    crate::meta::parameter_report::parameter_report_with_names(
        &crate::meta::MetaReportConfig {
            gwas_output: config.output_path.clone(),
            output: output_dir.to_string(),
            cohorts: None,
            meta_method: config.meta_method.clone(),
            min_cohorts: config.meta_min_cohorts,
            min_cohort_mcc: config.meta_min_cohort_mcc,
            min_mcc: config.meta_cohort_admission.min_mcc(),
            min_mac: config.meta_cohort_admission.min_mac(),
            regression_types: config.meta_regression_types.as_csv(),
            require_all_cohorts: config.meta_require_all_cohorts,
            allow_missing_headline_columns: false,
            compaction_workers: config.meta_compaction_workers,
            target_chromosomes: config.chromosomes.clone(),
            phenotypes: config
                .phenotype_plan
                .requested()
                .unwrap_or_default()
                .to_vec(),
            working_dir: config.working_dir.clone(),
            write_mode: write_mode.to_string(),
            resource_profile: config.resource_profile_enabled,
            resource_profile_interval: config.resource_profile_interval_seconds,
            resource_profile_output_timeseries: config.resource_profile_output_timeseries.clone(),
            num_threads: config.num_threads,
            replay_groups_in_flight: 1,
            replay_unresolved_cap: crate::meta::replay_window::DEFAULT_UNRESOLVED_CAP,
            replay_inflight_gets: crate::meta::replay_schedule::DEFAULT_INFLIGHT_GETS,
            replay_writer_pool: 1,
        },
        explicit,
        source,
        threads_explicit,
        true,
    )
    .map_err(|error| format!("inline meta parameter report: {error}").into())
}

impl InlineMeta {
    /// Start the meta session under the GWAS run id, or `None` without
    /// `--meta-output-dir`.
    fn start(
        invocation: &crate::parameter_report::GwasInvocation,
        gwas: &RunSession,
        write_mode: WriteMode,
    ) -> Result<Option<Self>, Box<dyn Error>> {
        let config = &invocation.config;
        let Some(output_dir) = config.meta_output_dir.clone() else {
            return Ok(None);
        };
        let method = crate::meta::lookup_meta_method_descriptor(&config.meta_method).ok_or_else(
            || -> Box<dyn Error> {
                let known: Vec<&str> = crate::meta::all_meta_method_descriptors()
                    .iter()
                    .map(|m| m.method_id)
                    .collect();
                format!(
                    "unknown --meta-method '{}'; known methods: [{}]",
                    config.meta_method,
                    known.join(", ")
                )
                .into()
            },
        )?;
        let annotations = RunAnnotations {
            run_id: Some(gwas.run_id().clone()),
            ..gwas.annotations().clone()
        };
        let storage = empiroar_storage::create_storage_backend(&output_dir)
            .map_err(|e| format!("failed to construct meta output storage backend: {e}"))?;
        let report = inline_meta_report(
            config,
            &output_dir,
            write_mode,
            &invocation.explicit,
            invocation.source,
            invocation.threads_explicit,
        )?;
        let opened = RunSession::start(
            storage.clone(),
            method.run_kind(),
            annotations,
            output_dir.clone(),
            write_mode,
        );
        let session = match opened {
            Ok(session) => session,
            Err(error) => {
                report.log("meta", Some(gwas.run_id().as_str()));
                return Err(error.into());
            }
        };
        let session = session.with_parameter_report(report.clone());
        // The GWAS session already logged. This is the one meta banner.
        report.log("meta", Some(gwas.run_id().as_str()));
        // Read the id before the session moves into `Self`: the plan retains
        // the meta session's own id — not the GWAS id — because that id names
        // the published meta leaves, so the leaf-naming identity stays owned
        // by the session that writes the sidecar and cannot drift from it.
        let session_run_id = session.run_id().to_string();
        Ok(Some(Self {
            session,
            plan: InlineMetaPlan::new(config, method, output_dir, storage, session_run_id),
        }))
    }

    /// Run the GWAS `body` inside the meta session and return its GWAS report.
    fn run(
        self,
        body: impl FnOnce(&InlineMetaPlan) -> Result<GwasRunReports, Box<dyn Error>>,
    ) -> Result<RunReport<crate::metadata::GwasRunMetadata>, Box<dyn Error>> {
        let Self { session, plan } = self;
        let failed_context = plan.context.clone();
        session.run_reporting::<_, _, Box<dyn Error>>(
            |_| {
                let reports = body(&plan)?;
                let meta = reports
                    .meta
                    .ok_or("inline meta-analysis produced no report for its session")?;
                Ok((reports.gwas, meta))
            },
            |error| super::meta_resume::failed_inline_meta_payload(failed_context, error.as_ref()),
        )
    }
}

pub(crate) fn execute_persisted_body(
    config: GwasConfig,
    inputs: RunInputs,
    settings: crate::metadata::GwasRunSettings,
    meta: Option<&InlineMetaPlan>,
    session: &RunSession,
    write_mode: WriteMode,
    failed_timings: &Mutex<Option<FailedPhenotypeTimings>>,
) -> Result<GwasRunReports, Box<dyn Error>> {
    match prepare_gwas_pipeline_from(config.clone(), inputs, Some(session), meta, write_mode)? {
        Prepared::Run(prepared) => {
            record_variant_list_count(session, &prepared)?;
            run_persisted(*prepared, settings, meta, session.run_id(), failed_timings)
        }
        Prepared::Complete(resume) => {
            // Every GWAS partition exists: the resume replays the meta
            // partitions it lacks without a scan.
            let meta = meta
                .map(|plan| -> Result<_, Box<dyn Error>> {
                    let replay = match &resume {
                        Some(resume) => resume.replay(plan, &config)?,
                        None => None,
                    };
                    Ok(super::meta_resume::inline_meta_report(
                        plan.context.clone(),
                        None,
                        replay,
                    ))
                })
                .transpose()?;
            Ok(GwasRunReports {
                gwas: crate::metadata::GwasRunMetadata::without_results(settings).into_report(),
                meta,
            })
        }
    }
}

/// Write prepare's allowlist length into the report the session already
/// stored. The display report omitted the count so it would not read the
/// file; this is that same load.
fn record_variant_list_count(
    session: &RunSession,
    prepared: &super::prepare::PreparedGwas,
) -> Result<(), Box<dyn Error>> {
    let Some(count) = prepared.global_variant_id_count else {
        return Ok(());
    };
    let value = crate::parameter_report::variant_list_count_value(
        prepared.config.variant_list.as_deref(),
        count,
    );
    let report = session
        .parameter_report()
        .replace_value("variant_list", value)
        .map_err(|error| format!("GWAS parameter report: {error}"))?;
    session.set_parameter_report(report);
    Ok(())
}

/// Open the genotype repository the way a GWAS run needs it: one read of
/// `metadata.json`, with the streaming batch size derived from the dataset's
/// own metadata afterwards.
///
/// The batch size cannot be known before the repository is open, so the open
/// and the derivation belong together — splitting them would open the repository
/// twice, the first time only to derive the batch size. On a remote
/// dataset each open is a whole-object GET of `metadata.json` plus a re-parse
/// of the full sample-id list, and the conditional round loops call
/// [`execute_gwas_analysis`] once per round. Those callers open here once and
/// pass the shared handle in a [`SharedRunHandles`] to
/// [`execute_gwas_analysis_with_shared_handles`] so the cost is paid once per
/// run.
///
/// A remote dataset consumes the accepted storage policy (runtime
/// acquired lazily before store construction; refused by name when
/// nothing was accepted); a local dataset never consults the owner.
pub fn open_genotype_repository(
    genetic_data_path: impl AsRef<std::path::Path>,
    block_size: usize,
) -> Result<Arc<ParquetGenotypeRepository>, Box<dyn Error>> {
    let repo = ParquetGenotypeRepository::new(genetic_data_path)?;
    let row_groups_per_batch = derive_row_groups_per_batch(
        repo.metadata.total_entity_count,
        repo.metadata.file_mappings.len(),
        block_size,
    );
    Ok(Arc::new(
        repo.with_row_groups_per_batch(row_groups_per_batch),
    ))
}

/// How many parquet row groups a variant stream should read per batch so that a
/// batch holds roughly `block_size` variants.
///
/// The dataset writer emits ten row groups per file, so the mean row-group size
/// is `total_variants / (file_count * 10)`. A dataset whose `metadata.json`
/// reports no variants or no files falls back to an assumed 300 variants per row
/// group; the second guard catches a dataset small enough that the estimate
/// floors to zero, which would otherwise divide by it.
pub(crate) fn derive_row_groups_per_batch(
    total_variants: usize,
    file_count: usize,
    block_size: usize,
) -> usize {
    let estimated_variants_per_row_group = if total_variants > 0 && file_count > 0 {
        total_variants / (file_count * 10)
    } else {
        300
    };
    if estimated_variants_per_row_group > 0 {
        std::cmp::max(1, block_size / estimated_variants_per_row_group)
    } else {
        std::cmp::max(1, block_size / 1000)
    }
}

pub fn setup_gwas_environment(config: &GwasConfig) -> Result<(), Box<dyn Error>> {
    empiroar_runtime::span_block!("commands.setup_gwas_environment", {
        // No environment is written here: the BLAS thread policy belongs to the
        // run funnels' checked owner, so command setup only prepares the output
        // location and reports the run's inputs below.
        if !empiroar_storage::is_remote(&config.output_path) {
            fs::create_dir_all(&config.output_path)?;
        }

        info!("Using the following data sources:");
        info!("  - Genetic data: {}", config.genetic_data_path);
        info!(
            "  - Phenotype data: {} (wide format)",
            config.phenotype_data_path
        );
        if let Some(ref cov_path) = config.covariate_data_path {
            info!("  - Covariate data: {}", cov_path);
            if let Some(ref cov_list) = config.covariate_list {
                info!("  - Requested covariates: {}", cov_list.join(", "));
            } else {
                info!("  - Covariates: every non-id column");
            }
        } else {
            info!("  - Covariate data: None (running without covariates, intercept only)");
        }
        info!("  - Output path: {}", config.output_path);
        info!("  - Number of threads: {}", config.num_threads);

        Ok::<_, Box<dyn Error>>(())
    })
}

#[cfg(test)]
mod repository_wrapper_tests {
    use std::sync::Arc;

    use empiroar_results::StagingResultsRepository;

    use crate::results_repo::{CountingResultsRepository, ResultsRepository};
    use crate::streaming_runner::runner_tests::{
        repository_publications, two_chromosome_runner, Recording, RecordingRepository,
    };

    #[test]
    fn a_counted_repository_hears_each_partition_before_finalize() {
        let temp = tempfile::tempdir().unwrap();
        let recording = Arc::new(Recording::default());
        let runner = two_chromosome_runner(temp.path(), None);
        let counting = CountingResultsRepository::new(
            Box::new(RecordingRepository {
                recording: Arc::clone(&recording),
                refuses: |_| false,
            }),
            None,
            runner.error_ledger().clone(),
            runner.processor_string_interner(),
        );
        let mut runner = runner.with_results_repository(Box::new(Arc::new(counting)));

        runner.run().expect("two-chromosome run");

        let both = ["qt_a", "qt_b"];
        let mut events = recording.events();
        assert_eq!(events.pop().as_deref(), Some("repository:finalize"));
        let half = events.len() / 2;
        let (chr1, chr2) = events.split_at_mut(half);
        for (published, chrom) in [(chr1, "chr1"), (chr2, "chr2")] {
            published.sort();
            let mut expected = repository_publications(chrom, &both);
            expected.sort();
            assert_eq!(published, expected.as_slice(), "{chrom}");
        }
    }

    /// The runner holds the staging repository through a shared handle, so
    /// a partition published through it must reach staging.
    #[test]
    fn a_shared_staging_repository_publishes_each_partition_before_finalize() {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::test_support::runnable_gwas_config(temp.path());
        config.return_results_in_memory = true;
        let rows = super::execute_gwas_analysis(config)
            .expect("in-memory run")
            .expect("in-memory runs return rows");
        let partition_config =
            crate::PartitionConfig::new(crate::results_repo::gwas_partitioned_schema()).unwrap();
        let mut keys: Vec<String> = rows
            .iter()
            .map(|row| partition_config.extract_partition_key(row).unwrap())
            .collect();
        keys.sort();
        keys.dedup();

        let staging = Arc::new(
            StagingResultsRepository::new(
                temp.path().join("wrapper-staging").to_str().unwrap(),
                "wrapper-run",
                temp.path().join("published").to_str().unwrap(),
                Arc::new(empiroar_storage::LocalStorageBackend::new()),
                partition_config,
                1,
            )
            .unwrap()
            .with_partition_commits(),
        );
        let shared: Box<dyn ResultsRepository<crate::AssociationResult>> =
            Box::new(Arc::clone(&staging));
        shared.store_batch(&rows).unwrap();
        for key in &keys {
            shared.on_partition_complete(key).unwrap();
        }
        staging.wait_for_compactions();

        assert_eq!(staging.get_compacted_file_count(), keys.len() as u64);
        let error = shared
            .store_batch(&rows[..1])
            .expect_err("a published partition refuses a store");
        assert!(error.to_string().contains("already published"), "{error}");
        shared.finalize().unwrap();
    }
}
