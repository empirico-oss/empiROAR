//! `empiroar meta` subcommand handler.
//!
//! Thin orchestration layer: resolves args via
//! [`super::commands::meta_config_from_args`], starts the run's sidecar
//! session, then wires together
//! [`crate::gwas::meta::ParquetGwasResultsSource`],
//! [`crate::gwas::meta::MetaSinkBuilder`], and
//! [`crate::gwas::meta::MetaReplayDriver`] to run IVW
//! meta-analysis on existing GWAS Parquet output. Every named step is a
//! single-responsibility collaborator.

use log::{info, warn};
use std::error::Error;
use std::sync::Arc;

use empiroar_runtime::resource_profile::{
    write_resource_profile_timeseries, ResourceProfileSession,
};
use empiroar_runtime::run_metadata::{RunReport, RunSession};

use super::args::MetaArgs;
use super::commands::{meta_config_from_args, MetaReplayConfig};
use crate::gwas::meta::{
    existing_planned_meta_partition_pairs, FirthSeProvenance, MetaAnalysisMetadata,
    MetaReplayDriver, MetaRunContext, MetaSinkBuilder, ParquetGwasResultsSource,
    REPLAY_SOFT_FAIL_PREFIX,
};
use crate::storage::{create_storage_backend, StorageBackend};

/// Run a replay and record it in `{output}/metadata/`. A replay whose worker
/// failed still writes its `status=failed` sidecar, then exits non-zero.
/// The report `run` logs and stores. Does not log.
pub fn parameter_report(
    a: &MetaArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<empiroar_runtime::parameter_report::ParameterReport, Box<dyn Error>> {
    let config = meta_config_from_args(a.clone(), threads)?;
    let source = if a.from_python {
        empiroar_runtime::parameter_report::ParameterSource::Python
    } else {
        empiroar_runtime::parameter_report::ParameterSource::Cli
    };
    Ok(crate::gwas::meta::meta_parameter_report(
        &meta_report_config(&config, a, threads),
        &a.occurrences,
        source,
        a.threads_explicit,
    )?)
}

pub fn run(a: &MetaArgs, threads: &empiroar_settings::Sourced<u32>) -> Result<(), Box<dyn Error>> {
    info!("Starting offline IVW meta-analysis replay...");

    let config = meta_config_from_args(a.clone(), threads)?;
    let source = if a.from_python {
        empiroar_runtime::parameter_report::ParameterSource::Python
    } else {
        empiroar_runtime::parameter_report::ParameterSource::Cli
    };
    let report = crate::gwas::meta::meta_parameter_report(
        &meta_report_config(&config, a, threads),
        &a.occurrences,
        source,
        a.threads_explicit,
    )
    .map_err(|error| format!("meta parameter report: {error}"))?;

    // The meta output and the GWAS input can live under different roots (and,
    // on GCS, different buckets). A backend built from a `gs://` path binds to
    // that specific bucket/prefix, so discovery must use a backend rooted at
    // `--gwas-output` and the sink a backend rooted at `--output`; sharing one
    // would list the wrong bucket and fail with "no parquet files found".
    let storage: Arc<dyn StorageBackend> =
        create_storage_backend(&config.output).map_err(|e| -> Box<dyn Error> {
            format!("failed to construct meta output storage backend: {e}").into()
        })?;
    let opened = RunSession::start(
        storage.clone(),
        config.method.run_kind(),
        config.annotations.clone(),
        config.output.clone(),
        config.write_mode,
    );
    let session = match opened {
        Ok(session) => session,
        Err(error) => {
            report.log(
                "meta",
                config.annotations.run_id.as_ref().map(|id| id.as_str()),
            );
            return Err(error.into());
        }
    };
    let session = session.with_parameter_report(report.clone());
    report.log("meta", Some(session.run_id().as_str()));
    let worker_failure = session.run_reporting(
        |session| replay(&config, storage, session.run_id().as_str()),
        |error| {
            // Discover has not resolved. The requested list is the only
            // cohort record, and `warnings` is the skip record of a run that
            // pooled. This path did not pool. The sidecar records the same
            // message the command returns.
            let mut payload = context(
                &config,
                config.cohorts.clone().unwrap_or_default(),
                Vec::new(),
            )
            .without_results();
            payload.error_message = Some(error.to_string());
            payload
        },
    )?;
    match worker_failure {
        None => Ok(()),
        Some(message) => Err(message.into()),
    }
}

/// Drive the replay. Returns the worker's failure message, if any, beside the
/// terminal report.
fn replay(
    config: &MetaReplayConfig,
    storage: Arc<dyn StorageBackend>,
    run_id: &str,
) -> Result<(Option<String>, RunReport<MetaAnalysisMetadata>), Box<dyn Error>> {
    let gwas_storage: Arc<dyn StorageBackend> = create_storage_backend(&config.gwas_output)
        .map_err(|e| -> Box<dyn Error> {
            format!("failed to construct GWAS input storage backend: {e}").into()
        })?;

    // A chromosome or phenotype filter is a Hive prefix: an unselected
    // directory is not listed. A cohort that lacks the requested directory
    // contributes nothing; the value is an error only when no cohort has it.
    // `--cohorts` is that prefix only on the Hive walk. Both axes omitted
    // is one prefix list, then the cohort names.
    //
    // Append-skip-existing: the output scan needs the planned keys, and
    // those keys are only known after the GWAS listing. Discover lists
    // once and does not footer-read until the caller passes the skip set.
    // The full plan is the list before the drop. "Every planned partition
    // already exists" compares against it, not against the leaves that
    // remain. A non-skip mode skips nothing; its output scan stays in the
    // sink builder.
    let listed_at = std::time::Instant::now();
    let listed = ParquetGwasResultsSource::list_for_headline_policy(
        &config.gwas_output,
        gwas_storage,
        config.cohorts.as_deref(),
        config.allow_missing_headline_columns,
        &config.target_chromosomes,
        &config.phenotypes,
        config.require_all_cohorts,
    )?;
    let planned = listed.listed_partitions().to_vec();
    let warnings = listed.cohort_warnings().to_vec();
    info!(
        "Replay phase: hive list done in {:.1}s, planned_partitions={}",
        listed_at.elapsed().as_secs_f64(),
        planned.len()
    );
    let precomputed_skip = if config.write_mode == crate::storage::WriteMode::AppendSkipExisting {
        let scanned_at = std::time::Instant::now();
        let skip =
            existing_planned_meta_partition_pairs(storage.as_ref(), &config.output, &planned)?;
        info!(
            "Replay phase: output scan done in {:.1}s, skip_partitions={}",
            scanned_at.elapsed().as_secs_f64(),
            skip.len()
        );
        skip
    } else {
        Vec::new()
    };
    let footers_at = std::time::Instant::now();
    let source = listed.finish(&precomputed_skip)?;
    info!(
        "Replay phase: footer scan done in {:.1}s",
        footers_at.elapsed().as_secs_f64()
    );
    let resolver = source.resolver().clone();
    let firth_se = source.firth_se_provenance().clone();
    info!(
        "Replay configured: gwas_output={} output={} cohorts={} method={} min_cohorts={} require_all={} min_mcc={} min_mac={} regression_types={} compaction_workers={} groups_in_flight={} unresolved_cap={} inflight_gets={} writer_pool={}",
        config.gwas_output,
        config.output,
        resolver.len(),
        config.method.method_id,
        config.min_cohorts,
        config.require_all_cohorts,
        config.cohort_admission.min_mcc(),
        config.cohort_admission.min_mac(),
        config.regression_types.as_csv(),
        config.compaction_workers,
        config.replay.groups_in_flight,
        config.replay.unresolved_cap,
        config.replay.inflight_gets,
        config.writer_pool,
    );

    // The staging id must be unique per invocation: the sink stages under
    // `working_dir/<staging_run_id>/` and finalize recursively scans that tree.
    // A wall-clock millisecond id is not unique — two replays in the same
    // process (e.g. a fixed- and random-effects arm) can start within the same
    // millisecond, share a staging tree, and have finalize compact both methods'
    // rows into each arm's output. Reuse the per-run id instead.
    //
    // The same per-run id also names the published leaf
    // (`<run-id>-part-001.parquet`) — passed separately so the two roles stay
    // distinct inputs of the builder rather than one assumed value: staging
    // isolates the scratch tree, the session id labels the output.
    let sink = MetaSinkBuilder::new(
        &config.working_dir,
        run_id,
        run_id,
        &config.output,
        storage,
        resolver.clone(),
    )
    .method(config.method)
    .min_cohorts(config.min_cohorts)
    .min_cohort_mcc(config.min_cohort_mcc)
    .cohort_admission(config.cohort_admission)
    .regression_types(config.regression_types.clone())
    .require_all_cohorts(config.require_all_cohorts)
    .write_mode(config.write_mode)
    .planned_partitions(planned.clone())
    .precomputed_skip(precomputed_skip.clone())
    .compaction_workers(config.compaction_workers)
    .writer_pool_size(config.writer_pool)
    .build()?;

    if !precomputed_skip.is_empty() {
        if precomputed_skip.len() == planned.len() {
            info!("{}", crate::storage::ALL_PARTITIONS_EXIST_LOG);
        } else {
            info!(
                "Skipping {} already-existing meta partition(s) (append-skip-existing)",
                precomputed_skip.len()
            );
        }
    }

    let profile_session = ResourceProfileSession::start(config.resource_profile.clone());
    let outcome = MetaReplayDriver::new(source, sink)
        .with_schedule(config.replay)
        .run();
    let profile_outcome = profile_session.finish();
    // The series may live under a different root than `--output`. A write
    // failure is a warning and the run still completes. The sidecar summary
    // does not record whether the series file was written.
    if let (Some(timeseries_path), Some(samples)) = (
        profile_outcome.output_timeseries_path.as_deref(),
        profile_outcome.samples.as_deref(),
    ) {
        let timeseries_result = create_storage_backend(timeseries_path)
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

    let counters = &outcome.counters;
    info!(
        "Meta-analysis: {} records emitted; skipped_min_cohorts={} excluded_low_mcc={} dropped_min_mcc={} dropped_min_mac={} dropped_regression_type={} unrecognized_regression_type={} dropped_bad_se={} dropped_no_usable_se={} dropped_fisher_se_from_p={} dropped_saturated_fisher_exact={} dropped_null_headline={} dropped_no_allele={} dropped_duplicate_cohort={} duplicate_cohort_divergent={}",
        counters.n_meta_records,
        counters.n_skipped_min_cohorts,
        counters.n_excluded_low_mcc,
        counters.n_dropped_min_mcc,
        counters.n_dropped_min_mac,
        counters.n_dropped_regression_type,
        counters.n_unrecognized_regression_type,
        counters.n_dropped_bad_se,
        counters.n_dropped_no_usable_se,
        counters.n_dropped_fisher_se_from_p,
        counters.n_dropped_saturated_fisher_exact,
        counters.n_dropped_null_headline,
        counters.n_dropped_no_allele,
        counters.n_dropped_duplicate_cohort,
        counters.n_duplicate_cohort_divergent,
    );
    counters.warn_if_duplicate_cohort_divergent();
    counters.warn_if_allele_mismatch();
    counters.warn_if_dropped_no_allele();
    counters.warn_if_unrecognized_regression_type();
    if let Some(message) = outcome.soft_fail_message(REPLAY_SOFT_FAIL_PREFIX) {
        warn!("{}", message);
    }

    let worker_failure = outcome.error_message.clone();
    let mut report_context = context(config, resolver.cohorts().to_vec(), warnings);
    report_context.firth_se = firth_se;
    let report = report_context
        .report(outcome)
        .with_resource_profile(profile_outcome.summary);
    Ok((worker_failure, report))
}

fn meta_report_config(
    config: &MetaReplayConfig,
    args: &MetaArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> crate::gwas::meta::MetaReportConfig {
    crate::gwas::meta::MetaReportConfig {
        gwas_output: config.gwas_output.clone(),
        output: config.output.clone(),
        cohorts: config.cohorts.clone(),
        meta_method: config.method.method_id.to_string(),
        min_cohorts: config.min_cohorts,
        min_cohort_mcc: config.min_cohort_mcc,
        min_mcc: config.cohort_admission.min_mcc(),
        min_mac: config.cohort_admission.min_mac(),
        regression_types: config.regression_types.as_csv(),
        require_all_cohorts: config.require_all_cohorts,
        allow_missing_headline_columns: config.allow_missing_headline_columns,
        compaction_workers: config.compaction_workers,
        target_chromosomes: config.target_chromosomes.clone(),
        phenotypes: config.phenotypes.clone(),
        working_dir: config.working_dir.clone(),
        write_mode: config.write_mode.to_string(),
        resource_profile: args.resource_profile,
        resource_profile_interval: config.resource_profile.interval.as_secs_f64(),
        resource_profile_output_timeseries: config.resource_profile.output_timeseries_path.clone(),
        num_threads: super::common::effective_thread_count(threads),
        replay_groups_in_flight: config.replay.groups_in_flight,
        replay_unresolved_cap: config.replay.unresolved_cap,
        replay_inflight_gets: config.replay.inflight_gets,
        replay_writer_pool: config.writer_pool,
    }
}

fn context(
    config: &MetaReplayConfig,
    cohorts: Vec<String>,
    warnings: Vec<String>,
) -> MetaRunContext {
    MetaRunContext {
        method: config.method,
        cohorts,
        min_cohorts: config.min_cohorts,
        require_all_cohorts: config.require_all_cohorts,
        firth_se: FirthSeProvenance::default(),
        min_cohort_mcc: config.min_cohort_mcc,
        min_mcc: config.cohort_admission.min_mcc(),
        min_mac: config.cohort_admission.min_mac(),
        regression_types: config.regression_types.as_csv(),
        warnings,
    }
}
