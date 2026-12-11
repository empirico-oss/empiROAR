//! Persisted-run reports, failed-phenotype timings, and LOCO scope logging.

use std::error::Error;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use log::{debug, info, warn};

use empiroar_results::{CompactedFileName, StagingResultsRepository};
use empiroar_runtime::resource_profile::{
    write_resource_profile_timeseries, ResourceProfileConfig, ResourceProfileSession,
};
use empiroar_runtime::run_metadata::{RunId, RunReport, RunSession};

use crate::streaming_runner::StreamingGwasRunner;
use crate::PartitionConfig;

use super::config::{resolve_compaction_workers, DEFAULT_COMPACTION_WORKER_CAP};
use super::execute::{InlineMetaContext, InlineMetaPlan};
use super::prepare::PreparedGwas;
use super::GwasConfig;

/// Inline `--meta-output-dir` needs at least one configured sample set.
/// Zero is refused here; a positive count proceeds to the sink builder.
pub(crate) fn inline_meta_sample_set_requirement(n_sample_sets: usize) -> Result<(), String> {
    if n_sample_sets < 1 {
        return Err(format!(
            "--meta-output-dir requires at least 1 sample set; got {n_sample_sets}"
        ));
    }
    Ok(())
}

/// Sample-set rows and phenotype-chunk seconds a failed sidecar can still
/// report. The body stores this before returning `Err`; `failed_payload`
/// reads it after `work` returns.
pub(crate) struct FailedPhenotypeTimings {
    pub(crate) sample_set_inputs: Vec<crate::metadata::SampleSetInput>,
    pub(crate) phenotype_chunk_seconds:
        std::collections::HashMap<String, std::collections::HashMap<String, f64>>,
}

/// Terminal reports of a persisted run: GWAS always, meta when inline.
pub(crate) struct GwasRunReports {
    pub(crate) gwas: RunReport<crate::metadata::GwasRunMetadata>,
    pub(crate) meta: Option<RunReport<crate::meta::MetaAnalysisMetadata>>,
}

/// Write the columns the covariate file contributed into the parameter
/// report the sidecar stores.
pub(crate) fn record_resolved_covariates(
    session: &RunSession,
    found: &[String],
) -> Result<(), Box<dyn Error>> {
    let value = if found.is_empty() {
        serde_json::Value::Null
    } else {
        serde_json::json!(found)
    };
    let report = session
        .parameter_report()
        .replace_value("covariate_list", value)
        .map_err(|error| format!("GWAS parameter report: {error}"))?;
    session.set_parameter_report(report);
    Ok(())
}

/// The config-derived part of the GWAS payload.
pub(crate) fn gwas_run_settings_with_explicit(
    config: &GwasConfig,
    explicit: &std::collections::BTreeSet<String>,
) -> crate::metadata::GwasRunSettings {
    crate::parameter_report::gwas_run_settings_with_explicit(config, explicit)
}

/// Publish this run's results as `<session-run-id>-part-001.parquet` leaves.
///
/// `output_run_id` is the session's run id (the one in
/// `metadata/gwas_run__<id>.jsonl`), not the staging id below: it names the
/// published leaf, whose name therefore varies by run. No supported write mode
/// adds a second run's leaf to an occupied partition. Readers still union every
/// `*.parquet` for compatibility with legacy `data.parquet` and externally
/// produced or legacy multi-leaf datasets.
pub(crate) fn run_persisted(
    prepared: PreparedGwas,
    settings: crate::metadata::GwasRunSettings,
    meta: Option<&InlineMetaPlan>,
    output_run_id: &RunId,
    failed_timings: &Mutex<Option<FailedPhenotypeTimings>>,
) -> Result<GwasRunReports, Box<dyn Error>> {
    let PreparedGwas {
        config,
        write_mode,
        mut streaming_runner,
        variant_ids_to_load,
        work_manifest,
        planned_chromosomes,
        planned_phenotype_ids,
        final_storage,
        found_covariates,
        dropped_covariates,
        intersection,
        sample_set_inputs,
        sample_set_qc_metadata,
        variant_list_sources,
        global_variant_id_count,
        meta_resume,
    } = prepared;
    let mut settings = settings;
    if !variant_list_sources.is_empty() {
        settings.paths.variant_list_sources = variant_list_sources;
    }
    // Fresh per invocation so two runs that share `working_dir` and a
    // pinned `--run-id` cannot compact each other's staged rows. The staging
    // id isolates staging only; the session id in `output_run_id` names the
    // published leaf. Write-mode policy decides which partitions are skipped
    // or replaced independently of either identity.
    let staging_run_id = RunId::generate().to_string();

    // The catalog is still the declaration. `--output-schema` projects it;
    // the default is the full table. The identity pass still reads the file
    // schema so an allele column in that projection loads ref/alt.
    let partition_config = PartitionConfig::new(config.output_schema.partitioned_schema())?;
    streaming_runner =
        streaming_runner.with_identity_columns_for_schema(partition_config.file_schema().as_ref());

    let compaction_workers =
        resolve_compaction_workers(config.num_threads, config.num_compaction_workers);
    if config.num_compaction_workers.is_none() && config.num_threads > DEFAULT_COMPACTION_WORKER_CAP
    {
        info!(
            "Compaction pool capped at {} (num_threads={}, override with --num-compaction-workers)",
            DEFAULT_COMPACTION_WORKER_CAP, config.num_threads
        );
    }

    let staging_repo = StagingResultsRepository::new(
        &config.working_dir,
        &staging_run_id,
        &config.output_path,
        final_storage.clone(),
        partition_config.clone(),
        compaction_workers,
    )
    .map_err(|e| format!("Failed to create staging repository: {}", e))?
    .with_compacted_file_name(
        // `RunId`'s charset already guarantees a path-safe name; the
        // constructor re-validates as defence in depth. The message mapping
        // (not `?`) is deliberate: std has no `From<Box<dyn Error + Send +
        // Sync>> for Box<dyn Error>`, so the Send+Sync box cannot convert
        // implicitly into this run's error type. Unreachable in practice.
        CompactedFileName::first_run_part(output_run_id.as_str())
            .map_err(|e| format!("invalid run id for the published leaf: {e}"))?,
    )
    .with_partition_commits();
    let staging_repo_arc = Arc::new(staging_repo);
    let recorder: std::sync::Arc<crate::entities::GwasErrorRecorder> =
        streaming_runner.error_ledger().clone();
    let interner = streaming_runner.processor_string_interner();
    let counting_repo = Arc::new(crate::results_repo::CountingResultsRepository::new(
        Box::new(staging_repo_arc.clone()),
        Some(partition_config),
        recorder,
        interner,
    ));
    let counting_repo_clone = counting_repo.clone();

    streaming_runner = streaming_runner.with_results_repository(Box::new(counting_repo.clone()));
    debug!("Results repository configured with local staging and partition compaction");

    // Inline (streaming) meta-analysis: when `--meta-output-dir` is set, register
    // a meta observer on the runner so GWAS results are aggregated across cohorts
    // as they stream. A meta partition is published and committed once every
    // cohort's GWAS partition of it is, so a cancel keeps matching GWAS and meta
    // partitions. `None` leaves the runner untouched.
    let meta_inline_context: Option<InlineMetaContext> = if let Some(plan) = meta {
        let method = plan.context.method;
        let cohorts: Vec<String> = streaming_runner
            .sample_set_ids()
            .iter()
            .map(|s| s.to_string())
            .collect();
        if let Err(message) = inline_meta_sample_set_requirement(cohorts.len()) {
            store_failed_phenotype_timings(failed_timings, &sample_set_inputs, &streaming_runner);
            return Err(message.into());
        }
        info!(
            "Streaming meta-analysis enabled: output={} method={} cohorts={} min_cohorts={} min_cohort_mcc={} require_all={} min_mcc={} min_mac={} regression_types={} compaction_workers={}",
            plan.output_dir,
            method.method_id,
            cohorts.len(),
            config.meta_min_cohorts,
            config.meta_min_cohort_mcc,
            config.meta_require_all_cohorts,
            config.meta_cohort_admission.min_mcc(),
            config.meta_cohort_admission.min_mac(),
            config.meta_regression_types.as_csv(),
            config.meta_compaction_workers,
        );
        let context = crate::meta::MetaRunContext {
            cohorts: cohorts.clone(),
            ..plan.context.clone()
        };
        let resolver = Arc::new(crate::meta::CohortResolver::new(cohorts));
        // The phenotype and chromosome axes this GWAS run writes. Meta
        // partitions are phenotype/chrom, so this is what overwrite replaces.
        let planned_meta = super::execute::planned_inline_meta_partitions(
            &planned_phenotype_ids,
            &planned_chromosomes,
        );
        // The sink stages under the fresh `staging_run_id` UUID but names its
        // published leaves after the meta session's own id, which the plan
        // retained when its session started. A resume's sink skips the
        // partitions the meta output holds and those it replays after the
        // scan.
        let builder = plan
            .sink_builder(&config, &staging_run_id, resolver)
            .write_mode(write_mode)
            .commit_partitions();
        let builder = match &meta_resume {
            Some(resume) => builder
                .planned_partitions(resume.streamed(planned_meta))
                .precomputed_skip(resume.skipped()),
            None => builder.planned_partitions(planned_meta),
        };
        let sink = builder.build().map_err(|err| {
            store_failed_phenotype_timings(failed_timings, &sample_set_inputs, &streaming_runner);
            err
        })?;
        let observer = crate::meta::MetaBlockObserver::start(sink).map_err(|err| {
            store_failed_phenotype_timings(failed_timings, &sample_set_inputs, &streaming_runner);
            err
        })?;
        let observer = Arc::new(if super::meta_resume::replay_supported(&config) {
            observer.with_resume_remedy()
        } else {
            observer
        });
        streaming_runner.add_block_observer(observer.clone());
        Some(InlineMetaContext { observer, context })
    } else {
        None
    };

    if let Some(manifest) = work_manifest {
        streaming_runner = streaming_runner.with_work_manifest(manifest);
    }

    let resource_profile_config = ResourceProfileConfig {
        enabled: config.resource_profile_enabled,
        interval: Duration::from_secs_f64(config.resource_profile_interval_seconds),
        output_timeseries_path: config.resource_profile_output_timeseries.clone(),
    };
    let resource_profile_session = ResourceProfileSession::start(resource_profile_config);

    let (run_result, start_time) =
        empiroar_runtime::span_block!("commands.execute_gwas_analysis.gwas_run", {
            let start_time = Instant::now();

            if let Some(target_variant_ids) = variant_ids_to_load.clone() {
                info!(
                    "Applying variant filtering to {} variants",
                    target_variant_ids.len()
                );
                streaming_runner = streaming_runner.with_allowlist(target_variant_ids);
            }

            info!("Running GWAS with optimized block-based parallel processing...");
            let run_result = streaming_runner.run().map(|outcome| outcome.slices());
            Ok::<_, Box<dyn Error>>((run_result, start_time))
        })?;

    // Flush the gwas_run span and any store_batch / write_batch_to_local spans that
    // completed during the GWAS execution. Without this, the batch exporter's periodic
    // timer may silently lose them if its export attempt races with transient conditions.
    #[cfg(feature = "otel")]
    empiroar_runtime::telemetry::flush_traces();

    let executed_slices = match run_result {
        Ok(slices) => slices,
        Err(err) => {
            resource_profile_session.abort();
            // The runner snapshotted before returning. Copy that into the cell
            // `failed_payload` reads, with the sample-set inputs prepare already
            // built. A failure before this function has neither.
            store_failed_phenotype_timings(failed_timings, &sample_set_inputs, &streaming_runner);
            return Err(err);
        }
    };

    // The run completed Ok, which only happens after the runner's
    // on_run_complete drains the meta worker and stores its summary. Taken
    // before the replay, so a failed replay's sidecar counts these too. The
    // GWAS output is complete: replay the meta partitions the resume left
    // to it.
    let finished_meta = (|| -> Result<_, Box<dyn Error>> {
        let streamed = meta_inline_context
            .map(|ctx| -> Result<_, Box<dyn Error>> {
                let outcome = ctx.observer.outcome().ok_or_else(|| -> Box<dyn Error> {
                    "meta observer outcome missing: on_run_complete did not run".into()
                })?;
                Ok((ctx.context, outcome))
            })
            .transpose()?;
        let replay = match (meta, &meta_resume) {
            (Some(plan), Some(resume)) => {
                resume
                    .replay(plan, &config)
                    .map_err(|err| match &streamed {
                        Some((_, outcome)) => {
                            super::meta_resume::count_streamed(err, &outcome.counters)
                        }
                        None => err,
                    })?
            }
            _ => None,
        };
        Ok((streamed, replay))
    })();
    let (streamed, meta_replay) = match finished_meta {
        Ok(finished) => finished,
        Err(err) => {
            resource_profile_session.abort();
            store_failed_phenotype_timings(failed_timings, &sample_set_inputs, &streaming_runner);
            return Err(err);
        }
    };

    let resource_profile_outcome = resource_profile_session.finish();

    // The time-series sink can live under a different (remote) root than
    // the run output, so its backend consumes the accepted storage policy,
    // exactly like the output root — a local path never consults the
    // owner. The write itself is best-effort — see the `warn` below.
    if let (Some(timeseries_path), Some(samples)) = (
        resource_profile_outcome.output_timeseries_path.as_deref(),
        resource_profile_outcome.samples.as_deref(),
    ) {
        let timeseries_result = empiroar_storage::create_storage_backend(timeseries_path)
            .map_err(|e| e.to_string())
            .and_then(|timeseries_storage| {
                write_resource_profile_timeseries(
                    samples,
                    timeseries_path,
                    timeseries_storage.as_ref(),
                )
                .map_err(|e| e.to_string())
            });
        if let Err(err) = timeseries_result {
            warn!(
                "Resource profile time series write failed; continuing without it: {}",
                err
            );
        }
    }

    let elapsed = start_time.elapsed();
    info!("Results exported successfully to: {}", config.output_path);

    let meta_report = streamed.map(|(context, outcome)| {
        super::meta_resume::inline_meta_report(context, Some(outcome), meta_replay)
            .with_resource_profile(resource_profile_outcome.summary.clone())
    });

    let variant_qc_filter_stats = streaming_runner.get_variant_qc_filter_stats();
    if !variant_qc_filter_stats.is_empty() {
        info!("Variant QC filter summary:");
        let mut entries: Vec<_> = variant_qc_filter_stats.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        for (sample_set_id, stats) in entries {
            info!(
                "  '{}': {} input -> {} passed ({} rejected) breakdown: min_mac={} max_mac={} min_maf={} max_maf={} max_missing={}",
                sample_set_id,
                stats.total_input,
                stats.passed,
                stats.total_rejected(),
                stats.rejected_by_min_mac,
                stats.rejected_by_max_mac,
                stats.rejected_by_min_maf,
                stats.rejected_by_max_maf,
                stats.rejected_by_max_missingness,
            );
        }
    }
    let row_effective_mac_filter_stats = streaming_runner.get_row_effective_mac_filter_stats();
    if !row_effective_mac_filter_stats.is_empty() {
        info!("Row-level effective MAC filter summary:");
        let mut entries: Vec<_> = row_effective_mac_filter_stats.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        for (sample_set_id, stats) in entries {
            info!(
                "  '{}': dropped={} (below_min={} above_max={})",
                sample_set_id,
                stats.total_dropped(),
                stats.dropped_below_min,
                stats.dropped_above_max,
            );
        }
    }

    let error_ledger = streaming_runner.error_ledger().clone();
    let work_units_planned = error_ledger.work_units_planned();
    let work_units_with_results = error_ledger.work_units_with_results();
    let error_summary = error_ledger.drain_into_summary();
    if error_summary.has_records() {
        warn!(
            "Surfaced {} exception(s), {} failure(s), {} diagnostic(s) ({} planned scopes, {} with results); details in run metadata error_summary",
            error_summary.exceptions.len(),
            error_summary.failures.len(),
            error_summary.diagnostics.len(),
            work_units_planned,
            work_units_with_results
        );
    }

    let gwas_report =
        empiroar_runtime::span_block!("commands.execute_gwas_analysis.gwas_run_report", {
            let variants_considered_count = streaming_runner.variants_considered_count();
            let variant_filtering = crate::metadata::finalize_variant_filtering_metadata(
                sample_set_qc_metadata,
                variant_qc_filter_stats.clone(),
                variants_considered_count,
                global_variant_id_count.map(|count| count as u64),
            );
            let mut variant_filtering = variant_filtering;
            let mut row_filter_entries = row_effective_mac_filter_stats
                .iter()
                .filter_map(|(sample_set_id, stats)| {
                    let total = stats.total_dropped();
                    if total == 0 {
                        return None;
                    }
                    Some(crate::metadata::RowEffectiveMacFilterStatsMetadata {
                        sample_set_id: sample_set_id.clone(),
                        dropped_below_min: stats.dropped_below_min,
                        dropped_above_max: stats.dropped_above_max,
                        total_dropped: total,
                    })
                })
                .collect::<Vec<_>>();
            row_filter_entries.sort_by(|a, b| a.sample_set_id.cmp(&b.sample_set_id));
            variant_filtering.row_effective_mac_filter = row_filter_entries;
            let sample_set_timings = streaming_runner.get_sample_set_timings();
            let phenotype_chunk_seconds = streaming_runner.phenotype_chunk_seconds();
            let actual_file_counts = staging_repo_arc.get_compacted_partitions_by_column(
                empiroar_storage::partition_columns::SAMPLE_SET_ID,
            );

            let covariate_list = if found_covariates.is_empty() {
                None
            } else {
                Some(found_covariates)
            };
            // Covariate-preflight summary: present only when the phase ran.
            let covariate_preflight =
                crate::metadata::CovariatePreflightMetadata::from_remediations(
                    config.covariate_preflight_auto_remediate,
                    streaming_runner.covariate_preflight_remediations(),
                );
            let metadata_inputs = crate::metadata::GwasMetadataInputs {
                settings,
                metrics: crate::metadata::GwasRunMetrics {
                    compute_seconds: elapsed.as_secs_f64(),
                    variants_processed_count: variants_considered_count,
                },
                artifacts: crate::metadata::GwasRunArtifacts {
                    run_stats: counting_repo_clone.get_stats(),
                    sample_set_inputs,
                    sample_set_timings: Some(sample_set_timings),
                    phenotype_chunk_seconds: Some(phenotype_chunk_seconds),
                    compacted_file_counts: Some(actual_file_counts),
                },
                reporting: crate::metadata::GwasReporting {
                    resource_profile: resource_profile_outcome.summary.clone(),
                    covariate_list,
                    dropped_covariates,
                    variant_filtering: Some(variant_filtering),
                    covariate_preflight,
                    error_summary: Some(error_summary),
                    gated_sample_sets: streaming_runner.gated_sample_sets().to_vec(),
                    executed_slices,
                },
                global_sample_intersection: intersection.global_intersection().clone(),
            };
            crate::metadata::gwas_run_report(metadata_inputs)
        });

    Ok(GwasRunReports {
        gwas: gwas_report,
        meta: meta_report,
    })
}

/// Copy snapshotted phenotype-chunk seconds into the cell `failed_payload`
/// reads. Does not snapshot again: the runner already copied processor
/// counters before returning `Err`, and a second copy would see an empty map.
pub(crate) fn store_failed_phenotype_timings(
    failed_timings: &Mutex<Option<FailedPhenotypeTimings>>,
    sample_set_inputs: &[crate::metadata::SampleSetInput],
    streaming_runner: &StreamingGwasRunner,
) {
    let recorded = FailedPhenotypeTimings {
        sample_set_inputs: sample_set_inputs.to_vec(),
        phenotype_chunk_seconds: streaming_runner.phenotype_chunk_seconds(),
    };
    *failed_timings
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(recorded);
}

/// Log effective offset-read provenance for `scope` and resolved `roots`.
/// Runs without any configured root do not load offsets, so emitting scope
/// provenance for them would misleadingly describe work that never happens.
pub(crate) fn log_loco_scope(
    roots: &[(String, Option<String>)],
    scope: &crate::loco_offset_repo::LocoLoadScope,
) {
    if roots.iter().any(|(_, root)| root.is_some()) {
        info!("{}", scope.provenance_log_line());
    }
}
