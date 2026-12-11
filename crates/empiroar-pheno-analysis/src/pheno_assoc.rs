//! The pheno-assoc association engine.
//!
//! Orchestration only. It resolves the master sample intersection and the
//! per-sample covariate-valid mask, then streams both predictor and response
//! columns from parquet in bounded blocks (never holding all of either axis in
//! memory) via [`streaming::ColumnBlockStream`]. Each response block is fit
//! against every predictor block through the [`scheduler`], which fans the
//! (predictor x response) product across the rayon pool, records exceptions into
//! a shared error ledger, and offloads rows to the staging results repository.
//! Append-skip-existing prunes already-written response partitions before any
//! data is read.

mod cohort;
mod config;
mod contingency;
mod correlation_gate;
mod covariate_screen;
pub(crate) mod metadata;
mod model;
mod pair_fitter;
pub(crate) mod parameter_report;
pub(crate) mod profiling;
mod results;
mod scheduler;
mod self_covariate;
mod self_pair;
mod streaming;

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::error::Error;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use empiroar_repos::covariate_repo::{
    CovariateMissingnessMetadata, CovariateRepository, CovariateUniverse, MissingCovariatePolicy,
    ParquetCovariateRepository,
};
use empiroar_repos::phenotype_repo::{ParquetWidePhenotypeRepo, PhenotypeRepository};
use empiroar_results::{
    CompactedFileName, PartitionConfig, ResultsRepository, StagingResultsRepository,
};
use empiroar_runtime::parameter_report::ParameterSource;
use empiroar_runtime::resource_profile::{ResourceProfileConfig, ResourceProfileSession};
use empiroar_runtime::run_errors::ErrorLedger;
use empiroar_runtime::run_metadata::{EnvelopeErrorTotals, RunReport, RunSession};
use empiroar_storage::{WriteMode, WriteModeSupport};
use ndarray::Array2;

pub use config::PhenoAssocConfig;
pub use results::{pheno_assoc_physical_schema, pheno_assoc_results_schema, PhenoAssocResult};

use crate::pheno_assoc::covariate_screen::CovariateScreenCache;
use crate::pheno_assoc::metadata::{
    build_pheno_assoc_metadata, failed_run_payload, write_pheno_assoc_profile_distribution,
    NormalizeAxes, PairModelCounts, PhenoAssocAnalysisMetadata, PhenoAssocExceptionSummary,
    PhenoAssocGateParameters, PhenoAssocInputs, PhenoAssocParameters, PhenoAssocRunFacts,
    PhenoAssocTiming, PHENO_ASSOC_RUN,
};
use crate::pheno_assoc::profiling::{PhenoAssocProfiler, ProfileAxis};
pub(crate) use crate::pheno_assoc::results::PARTITION_COLUMNS;
use crate::pheno_assoc::scheduler::{fit_block, FitContext, FitTallies};
use crate::pheno_assoc::self_covariate::SelfCovariateExclusions;
use crate::pheno_assoc::streaming::{
    Axis, ColumnBlockStream, SkipExistingFilter, TypedColumn, TypedColumnSource,
};
use crate::pheno_common::{ColumnKind, PhenoErrorKind, PhenoWorkUnit};

/// Upper bound on compaction worker threads, mirroring the GWAS cap. Beyond a
/// handful of workers, per-partition compaction is IO-bound and more threads
/// only add contention (and, on object stores, QPS pressure).
const MAX_COMPACTION_WORKERS: usize = 16;

/// Summary returned by a completed run.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PhenoAssocSummary {
    /// Run id used for the metadata sidecar (`pheno_assoc_run__{run_id}.jsonl`).
    pub run_id: String,
    /// Number of result rows written: one per visited (predictor, response)
    /// pair, less the pairs skipped as self-pairs. "Visited" excludes responses
    /// pruned by `append-skip-existing`; see `n_responses_fit`.
    pub rows_written: usize,
    /// Number of predictor columns analyzed.
    pub n_predictors: usize,
    /// Number of response columns *requested* on the response axis.
    pub n_responses: usize,
    /// Number of response columns this run actually visited.
    ///
    /// Equal to `n_responses` in every write mode except `append-skip-existing`,
    /// which prunes already-written response partitions before any data is read.
    /// Row accounting is over the visited axis, not the requested one — see
    /// `self_pairs_skipped`. Defaults to zero when deserializing a summary
    /// produced before this field existed.
    #[serde(default)]
    pub n_responses_fit: usize,
    /// Master (complete-input-intersection) sample count.
    pub n_master_samples: usize,
    /// Pairs skipped because the predictor and response are the same column.
    ///
    /// Carried on the summary as well as in the metadata sidecar so a caller can
    /// reconcile `rows_written` against the grid this run actually visited:
    ///
    /// ```text
    /// rows_written = n_predictors * n_responses_fit - self_pairs_skipped
    /// ```
    ///
    /// The identity is stated against `n_responses_fit` rather than
    /// `n_responses` because both sides range over visited pairs only: a
    /// response pruned by `append-skip-existing` contributes neither a row nor a
    /// diagonal skip, so the requested axis would over-count the grid by exactly
    /// the pruned columns. Defaults to zero when deserializing a summary
    /// produced before self-pair skipping existed.
    #[serde(default)]
    pub self_pairs_skipped: usize,
    /// Per-error-kind counts (serde name -> count) drained from the ledger.
    pub error_counts: HashMap<String, usize>,
}

/// Run a pheno-assoc analysis to completion.
///
/// A config that did not pass through the CLI or Python boundary has an empty
/// occurrence set: every report entry is `default` or `derived`.
pub fn run_pheno_assoc(config: PhenoAssocConfig) -> Result<PhenoAssocSummary, Box<dyn Error>> {
    run_pheno_assoc_with_occurrences(config, BTreeSet::new(), ParameterSource::Cli, false)
}

/// [`run_pheno_assoc`] with the boundary occurrence set.
///
/// `explicit` is the set of canonical field names the operator passed.
/// Membership, not equality with a default, decides origin.
/// `threads_explicit` covers `--threads` / the Python `threads` keyword.
pub fn run_pheno_assoc_with_occurrences(
    config: PhenoAssocConfig,
    explicit: BTreeSet<String>,
    source: ParameterSource,
    threads_explicit: bool,
) -> Result<PhenoAssocSummary, Box<dyn Error>> {
    let write_mode = WriteModeSupport {
        overwrite: true,
        append_skip_existing: true,
    }
    .admit(
        (),
        config.write_mode,
        "pheno-assoc",
        "per-(predictor, response) partitions",
    )?
    .mode();
    let invocation = parameter_report::PhenoAssocInvocation {
        config,
        explicit,
        source,
        threads_explicit,
    };
    let report = invocation
        .parameter_report()
        .map_err(|error| format!("pheno-assoc parameter report: {error}"))?;
    let config = &invocation.config;
    let opened = RunSession::open(
        PHENO_ASSOC_RUN,
        config.annotations.clone(),
        config.output_path.trim_end_matches('/'),
        write_mode,
    );
    let session = match opened {
        Ok(session) => session,
        Err(error) => {
            report.log(
                "pheno-assoc",
                config.annotations.run_id.as_ref().map(|id| id.as_str()),
            );
            return Err(error.into());
        }
    };
    let session = session.with_parameter_report(report.clone());
    report.log("pheno-assoc", Some(session.run_id().as_str()));
    let config = config.clone();
    session.run(
        |session| run_pheno_assoc_body(&config, session, write_mode),
        || failed_run_payload(&config),
    )
}

fn run_pheno_assoc_body(
    config: &PhenoAssocConfig,
    session: &RunSession,
    write_mode: WriteMode,
) -> Result<(PhenoAssocSummary, RunReport<PhenoAssocAnalysisMetadata>), Box<dyn Error>> {
    let run_id = session.run_id().as_str();
    let run_start = Instant::now();
    // Before any input is read. The clear lives in `build_staging_repo`,
    // after the id scan, so a parent output would otherwise delete a tree
    // the fit still needs. Every write mode writes into that tree.
    refuse_overlapping_pheno_inputs(config)?;

    let resource_session = ResourceProfileSession::start(ResourceProfileConfig {
        enabled: config.resource_profile_enabled,
        interval: Duration::from_secs_f64(parameter_report::clamped_profile_interval(
            config.resource_profile_interval_seconds,
        )),
        output_timeseries_path: config.resource_profile_output_timeseries.clone(),
    });

    // Load phase: inputs, cohort intersection, covariates, typed columns.
    let load_start = Instant::now();

    // 1. Resolve the master sample order: predictor ∩ response, then (when
    //    covariates are present) complete-case covariate completeness against
    //    that universe. An incomplete sample errors unless
    //    `--allow-missing-covariates`.
    let predictor_ids = read_sample_ids(&config.predictor_data_path, &config.sample_id_column)?;
    let response_ids = read_sample_ids(&config.response_data_path, &config.sample_id_column)?;

    let universe = CovariateUniverse::from_analysis_cohort(intersect_preserving_order(
        &predictor_ids,
        &response_ids,
    ));
    let covariate_repo = open_covariate_repository(&config, &universe);
    let (master, covariate_missingness) =
        apply_covariate_completeness(&config, covariate_repo.as_deref(), universe, session)?;
    if master.is_empty() {
        return Err("no samples shared across predictor, response, and covariate inputs".into());
    }
    let n_master = master.len();

    // 2. Build repositories aligned to the master sample order.
    let predictor_repo = ParquetWidePhenotypeRepo::new(
        &config.predictor_data_path,
        master.clone(),
        Some(config.sample_id_column.clone()),
    );
    let response_repo = ParquetWidePhenotypeRepo::new(
        &config.response_data_path,
        master.clone(),
        Some(config.sample_id_column.clone()),
    );

    // 3. Resolve predictor / response column id lists (schema-only discovery).
    let predictor_names = resolve_selection(&predictor_repo, &config.predictors)?;
    let response_names = resolve_selection(&response_repo, &config.responses)?;
    if predictor_names.is_empty() {
        return Err("no predictor columns selected".into());
    }
    if response_names.is_empty() {
        return Err("no response columns selected".into());
    }

    // 4. Covariates + per-sample covariate-valid mask.
    let LoadedCovariates {
        matrix: covariates,
        valid: covariate_valid,
        names: covariate_names,
    } = load_covariates(covariate_repo.as_deref(), &master)?;
    let n_covariates = covariates.ncols();
    let covariate_valid_count = covariate_valid.iter().filter(|v| **v).count();

    // `load_seconds` covers only the resident, once-per-run inputs: master
    // intersection (already done above), covariates, and column-name discovery.
    // Per-block predictor/response column reads happen inside the streamed fit
    // loop and are attributed to `fit_seconds`.
    let load_seconds = load_start.elapsed().as_secs_f64();

    // Build the staging repository and, for append-skip-existing, a filter that
    // prunes already-written response partitions from the name list before any
    // data is read.
    let (staging_repo, skip_filter) = build_staging_repo(config, run_id, write_mode)?;
    let sample_set_id = config.sample_set_id.as_str();
    let response_names_to_fit = match skip_filter.as_ref() {
        Some(filter) => filter.retain_unwritten(sample_set_id, response_names.clone()),
        None => response_names.clone(),
    };
    // The axis every row-count and self-pair tally ranges over. Captured before
    // the name list is moved into its stream, and reported alongside the full
    // `response_names.len()` so a consumer can tell a pruned resume from a run
    // whose axis really was that narrow.
    let n_responses_fit = response_names_to_fit.len();

    // Self-covariate exclusion resolves once per run, not per pair: the
    // name -> covariate-column map depends only on the covariate list. Always
    // on (no flag), because keeping a covariate that *is* the fitted column is
    // never the model the user asked for; see `self_covariate` for why the
    // numeric covariate preflight cannot detect this.
    let self_covariate_exclusions = SelfCovariateExclusions::resolve(&covariate_names);
    // Resolved once here and reused for both the operator warning and the run
    // metadata, so the log and the sidecar cannot disagree.
    let self_covariate_collisions = self_covariate_exclusions.reporting_map(
        predictor_names
            .iter()
            .chain(response_names.iter())
            .map(String::as_str),
    );
    log_self_covariate_collisions(&self_covariate_collisions);

    let ledger: ErrorLedger<PhenoWorkUnit, PhenoErrorKind, ()> = ErrorLedger::new(None);
    let tallies = FitTallies::default();
    let ctx = FitContext {
        sample_set_id,
        covariates: &covariates,
        covariate_valid: covariate_valid.as_slice(),
        self_covariate_exclusions: &self_covariate_exclusions,
        min_samples: config.effective_min_samples(),
        logistic_ols_fallback: config.logistic_ols_fallback,
        p_value_floor: config.effective_p_value_floor(),
        correlation_gate: config.effective_correlation_gate(),
    };
    let repo_ref: &dyn ResultsRepository<PhenoAssocResult> = &staging_repo;

    // Stream both axes in bounded blocks, placing the axis with fewer columns
    // on the outside. Only the read side is asymmetric: the inner axis is
    // re-loaded once per outer block, so putting the narrower axis outside means
    // the wider axis is re-read `ceil(narrower / block_size)` times instead of
    // `ceil(wider / block_size)`. The write side is orientation-independent --
    // every (predictor, response) pair still produces exactly one row, and the
    // scheduler stages a block's rows as one batch per response, so each response
    // partition (the partition key) accumulates one staged file per predictor
    // block it appears in regardless of which axis is outer; compaction then
    // collapses those to one file per partition. Each axis prefetches its next
    // block on a helper thread so the rayon fit pool never stalls at a load
    // barrier. Skipped responses were pruned from `response_names_to_fit`, so
    // every fitted pair is also staged.
    // Covariate screening state for the whole run. Declared out here (not inside
    // the fit block) because the run metadata reports the accumulated decisions
    // after the fit loop finishes.
    //
    // Interior mutability rather than a `&mut` capture: both traversal orders
    // nest the two streams' `FnMut` closures, so the inner closure would
    // otherwise need a mutable borrow living across the outer one.
    let screen_cache: RefCell<CovariateScreenCache> = RefCell::new(CovariateScreenCache::new(
        config.covariate_preflight_auto_remediate,
    ));

    // Verbose cost attribution. A no-op ZST unless the crate was built with
    // `pheno-assoc-profiling`, so this costs nothing in a default build.
    let profiler = PhenoAssocProfiler::new();

    let fit_start = Instant::now();
    if !response_names_to_fit.is_empty() && !predictor_names.is_empty() {
        let response_stream = ColumnBlockStream::new(
            response_names_to_fit,
            config.block_size,
            TypedColumnSource::new(
                &response_repo,
                Axis::Response,
                n_master,
                config.normalize_responses,
            ),
            ProfileAxis::Response,
            &profiler,
        );
        let predictor_stream = ColumnBlockStream::new(
            predictor_names.clone(),
            config.block_size,
            TypedColumnSource::new(
                &predictor_repo,
                Axis::Predictor,
                n_master,
                config.normalize_predictors,
            ),
            ProfileAxis::Predictor,
            &profiler,
        );

        // THE COVARIATE PREFLIGHT HOOK: immediately before `fit_block`, on the
        // resident response block, so screening sees the actual response values
        // and can decide per response column. Screening is memoized by
        // `response_id`, so a response revisited on a later block pass (the
        // inner axis is re-read once per outer block) reuses its first decision
        // rather than re-screening, and every visit therefore fits the identical
        // design. Decisions are then borrowed immutably for the whole block, so
        // the rayon fan-out needs no synchronization.
        let fit_pair_blocks = |predictor_block: &[TypedColumn], response_block: &[TypedColumn]| {
            {
                let mut cache = screen_cache.borrow_mut();
                for response in response_block {
                    let guard = PhenoAssocProfiler::start();
                    let outcome = cache.screen_response(
                        response,
                        &covariates,
                        covariate_valid.as_slice(),
                        &covariate_names,
                    );
                    profiler.record_screen(guard, outcome.is_cache_hit());
                    // Case/control split for the response axis, so a slow response
                    // in the cost distribution is explainable: BT cost tracks case
                    // count through IRLS iterations. Recorded here rather than in
                    // the pair fitter, where it would be recomputed per pair.
                    //
                    // Passed as a closure, not a value: the walk is `O(n_master)`
                    // and its only consumer is the profile artifact, so a default
                    // build must not run it at all. The profiler also memoises by
                    // response id, so a response revisited on a later block pass
                    // does not walk again.
                    profiler
                        .record_response_split(&response.id, || binary_response_split(response));
                }
            }
            let cache = screen_cache.borrow();
            let response_ids: Vec<&str> = response_block.iter().map(|r| r.id.as_str()).collect();
            let selection = cache.selection_for_block(&response_ids);
            fit_block(
                predictor_block,
                response_block,
                &ctx,
                &selection,
                &ledger,
                &tallies,
                &profiler,
                repo_ref,
            )
        };

        let fit_result = if predictor_names.len() <= n_responses_fit {
            // Fewer predictors than responses: load each predictor block once.
            predictor_stream.for_each_block_prefetched(|predictor_block| {
                response_stream.for_each_block_prefetched(|response_block| {
                    fit_pair_blocks(&predictor_block, &response_block)
                })
            })
        } else {
            // Fewer responses than predictors: load each response block once.
            response_stream.for_each_block_prefetched(|response_block| {
                predictor_stream.for_each_block_prefetched(|predictor_block| {
                    fit_pair_blocks(&predictor_block, &response_block)
                })
            })
        };
        abort_staging_on_error(&staging_repo, fit_result)?;
    }
    let fit_seconds = fit_start.elapsed().as_secs_f64();

    if empiroar_core::cancel::is_cancelled() {
        let cancelled: Result<(), Box<dyn Error>> = Err(Box::new(empiroar_core::cancel::Cancelled));
        abort_staging_on_error(&staging_repo, cancelled)?;
    }

    // Compact staged batches into one file per partition and clean up staging.
    let write_start = Instant::now();
    staging_repo.finalize()?;
    let write_seconds = write_start.elapsed().as_secs_f64();

    let rows_written = tallies.rows.load(Ordering::Relaxed);
    let self_pairs_skipped = tallies.self_pairs_skipped.load(Ordering::Relaxed);
    let model_counts = PairModelCounts {
        linear: tallies.linear.load(Ordering::Relaxed),
        logistic: tallies.logistic.load(Ordering::Relaxed),
    };

    let (error_counts, exception_summary, error_totals) = drain_error_summary(&ledger);
    let resource_outcome = resource_session.finish();
    let total_seconds = run_start.elapsed().as_secs_f64();

    // Gather run facts and delegate metadata shaping; the runner stays
    // orchestration only.
    let facts = PhenoAssocRunFacts {
        output_root: config.output_path.trim_end_matches('/').to_string(),
        inputs: PhenoAssocInputs {
            predictor_data_path: config.predictor_data_path.clone(),
            response_data_path: config.response_data_path.clone(),
            output_path: config.output_path.clone(),
            covariate_data_path: config.covariate_data_path.clone(),
        },
        parameters: PhenoAssocParameters {
            num_threads: config.num_threads,
            block_size: config.block_size,
            min_samples: ctx.min_samples,
            normalize_axes: NormalizeAxes {
                predictors: config.normalize_predictors,
                responses: config.normalize_responses,
            },
            logistic_ols_fallback: ctx.logistic_ols_fallback,
            covariate_preflight_auto_remediate: config.covariate_preflight_auto_remediate,
            allow_missing_covariates: config.allow_missing_covariates,
            // Read from the fit context, not the config, so metadata reports
            // the floor the fits actually used.
            output_min_p: ctx.p_value_floor.min_p(),
            // Likewise the *effective* gate, so a run whose configured threshold
            // was out of range records "off" rather than the rejected number, and a
            // gate that could never fire (an adjusted term on a covariate-free run)
            // is visible as configured-but-inert rather than inferred from timing.
            correlation_gate: PhenoAssocGateParameters::from_gate(ctx.correlation_gate),
            write_mode: write_mode.to_string(),
            sample_id_column: config.sample_id_column.clone(),
            // Columns the model used. An omitted request is null until the
            // file is read; a failed run that never loaded covariates keeps
            // the requested list.
            covariate_list: if covariate_names.is_empty() {
                None
            } else {
                Some(covariate_names.clone())
            },
        },
        sample_set_id: config.sample_set_id.clone(),
        n_master_samples: n_master,
        covariate_valid_sample_count: covariate_valid_count,
        covariate_missingness,
        n_predictors: predictor_names.len(),
        n_responses: response_names.len(),
        n_responses_fit,
        n_covariates,
        rows_written,
        pair_model_counts: model_counts,
        timing: PhenoAssocTiming {
            total_seconds,
            load_seconds,
            fit_seconds,
            write_seconds,
        },
        // Read after `finalize`, so the step breakdown and staged-file counts are
        // populated rather than zero.
        profile: profiler.snapshot(&staging_repo.finalize_profile()),
        exception_summary,
        covariate_remediations: screen_cache.borrow().remediation_records(&covariate_names),
        // Reported over the columns this run actually fits, so the map answers
        // "which fitted column lost a covariate" rather than restating the
        // covariate list.
        self_covariate_exclusions: self_covariate_collisions,
        n_self_pairs_skipped: self_pairs_skipped,
    };

    // Temporary diagnostic artifact, written before the sidecar so a failure to
    // write the (best-effort) distribution cannot be mistaken for a metadata
    // failure. No-op unless built with `pheno-assoc-profiling`.
    if let Some(distribution) = profiler.distribution_json() {
        write_pheno_assoc_profile_distribution(&config.output_path, run_id, &distribution);
    }

    let report = RunReport::ok(build_pheno_assoc_metadata(facts))
        .with_resource_profile(resource_outcome.summary)
        .with_error_totals(Some(error_totals));
    let summary = PhenoAssocSummary {
        run_id: run_id.to_string(),
        rows_written,
        n_predictors: predictor_names.len(),
        n_responses: response_names.len(),
        n_responses_fit,
        n_master_samples: n_master,
        self_pairs_skipped,
        error_counts,
    };
    Ok((summary, report))
}

#[cfg(test)]
mod failed_sidecar_tests {
    use empiroar_runtime::run_metadata::{RunAnnotations, RunId};
    use empiroar_storage::WriteMode;

    use super::{run_pheno_assoc, PhenoAssocConfig};

    #[test]
    fn missing_inputs_write_failed_sidecar_for_the_assigned_run_id() {
        let temp = tempfile::tempdir().expect("temp dir");
        let output = temp.path().join("out");
        std::fs::create_dir(&output).expect("output dir");
        let predictor = temp.path().join("predictors");
        let response = temp.path().join("responses");
        std::fs::create_dir(&predictor).expect("predictor dir");
        std::fs::create_dir(&response).expect("response dir");

        let config = PhenoAssocConfig {
            predictor_data_path: predictor.to_string_lossy().to_string(),
            response_data_path: response.to_string_lossy().to_string(),
            output_path: output.to_string_lossy().to_string(),
            annotations: RunAnnotations {
                run_id: Some(RunId::parse("failed-pheno-1").unwrap()),
                description: Some("empty intersection".to_string()),
                tags: vec!["failed".to_string()],
            },
            write_mode: WriteMode::ErrorIfExists,
            ..PhenoAssocConfig {
                predictor_data_path: String::new(),
                response_data_path: String::new(),
                covariate_data_path: None,
                output_path: String::new(),
                predictors: None,
                responses: None,
                covariate_list: None,
                sample_id_column: "person_id".to_string(),
                sample_set_id: "all_samples".to_string(),
                block_size: 8,
                min_samples: None,
                normalize_predictors: false,
                normalize_responses: false,
                logistic_ols_fallback: false,
                covariate_preflight_auto_remediate: false,
                allow_missing_covariates: false,
                output_min_p: None,
                correlation_gate_adjusted_p: None,
                correlation_gate_unadjusted_p: None,
                correlation_gate_fisher_p: None,
                write_mode: WriteMode::ErrorIfExists,
                num_threads: 1,
                annotations: RunAnnotations::default(),
                resource_profile_enabled: false,
                resource_profile_interval_seconds: 1.0,
                resource_profile_output_timeseries: None,
            }
        };

        let err = run_pheno_assoc(config).expect_err("empty inputs must fail");
        assert!(
            !err.to_string().contains("metadata"),
            "a metadata-write failure must not replace the original error, got {err}"
        );

        let sidecar = output
            .join("metadata")
            .join("pheno_assoc_run__failed-pheno-1.jsonl");
        assert!(
            sidecar.exists(),
            "expected failed sidecar at {}",
            sidecar.display()
        );
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&sidecar).expect("read sidecar"))
                .expect("sidecar json");
        assert_eq!(json["status"], "failed");
        assert_eq!(json["run_id"], "failed-pheno-1");
        assert_eq!(json["description"], "empty intersection");
        assert_eq!(json["tags"], serde_json::json!(["failed"]));
        assert_eq!(json["analysis_type"], "pheno_assoc");
        assert!(json["created_at"].as_str().is_some_and(|s| !s.is_empty()));
        assert_eq!(
            json["analysis_specific"]["inputs"]["predictor_data_path"],
            predictor.to_string_lossy().as_ref()
        );
        assert_eq!(json["analysis_specific"]["total_results_count"], 0);
    }
}

/// Case/control counts for a response column, over all non-missing samples.
///
/// Only meaningful for a binary response: a quantitative column has no such split
/// and yields `(0, 0)` rather than a thresholded count that would read as real.
/// Counted over the whole master order, not a pair's cohort, because this is a
/// property of the response used to explain its cost -- the per-row cohort counts
/// live on the result rows.
///
/// Values are the densified 0/1 form produced by the wide loader, so this is
/// encoding-agnostic: a PLINK-style 1/2 input has already been mapped.
fn binary_response_split(response: &TypedColumn) -> (u64, u64) {
    if !matches!(response.kind, ColumnKind::Binary) {
        return (0, 0);
    }
    let mut cases = 0u64;
    let mut controls = 0u64;
    for (value, missing) in response
        .column
        .values
        .iter()
        .zip(response.column.missing.iter())
    {
        if *missing {
            continue;
        }
        if *value >= 0.5 {
            cases += 1;
        } else {
            controls += 1;
        }
    }
    (cases, controls)
}

/// Build the staging repository for a run: resolve the compaction worker
/// count from its own settings field (the compaction cap is a
/// purpose-specific limit that stays on `num_threads`), honor the write
/// mode against an existing final output, and stage under a process-local
/// temp directory.
///
/// The published leaf of each partition is named after `run_id` — the
/// session's own id, which callers take from `RunSession::run_id` — as
/// `<run_id>-part-001.parquet`.
///
/// Returns the repository alongside an optional [`SkipExistingFilter`]. The
/// filter is `Some` only for [`WriteMode::AppendSkipExisting`] when the output
/// already holds partitions; callers must apply it to each batch before
/// staging so already-written partitions are skipped rather than duplicated.
fn refuse_overlapping_pheno_inputs(config: &PhenoAssocConfig) -> Result<(), Box<dyn Error>> {
    let mut inputs = vec![
        config.predictor_data_path.as_str(),
        config.response_data_path.as_str(),
    ];
    if let Some(covariates) = config.covariate_data_path.as_deref() {
        inputs.push(covariates);
    }
    empiroar_storage::refuse_overlapping_output(inputs, &config.output_path)?;
    Ok(())
}

fn build_staging_repo(
    config: &PhenoAssocConfig,
    run_id: &str,
    write_mode: WriteMode,
) -> Result<
    (
        StagingResultsRepository<PhenoAssocResult>,
        Option<SkipExistingFilter>,
    ),
    Box<dyn Error>,
> {
    use empiroar_storage::{create_storage_backend, scan_existing_partitions_with_storage};

    let compaction_workers = config.num_threads.clamp(1, MAX_COMPACTION_WORKERS);
    let partition_columns: Vec<String> = PARTITION_COLUMNS.iter().map(|c| c.to_string()).collect();

    // The staging repository always appends into (and compacts within) the
    // final output, so enforce the caller's write mode against a
    // pre-existing output root here rather than delegating to a per-file
    // writer. The backend creation consumes the accepted storage policy —
    // never the compaction count, which is a purpose-specific limit for
    // the staging fan-out below.
    let final_backend = create_storage_backend(&config.output_path)
        .map_err(|e| -> Box<dyn Error> { e.to_string().into() })?;

    let mut skip_filter: Option<SkipExistingFilter> = None;
    if final_backend
        .exists(&config.output_path)
        .map_err(|e| -> Box<dyn Error> { e.to_string().into() })?
    {
        match write_mode {
            WriteMode::ErrorIfExists => {
                // Dispatch opens `{output}/logs/` before the analysis. That
                // directory is not analysis output: a fresh root whose only
                // child is `logs` (or an empty directory) is still a first run.
                if output_holds_analysis(&*final_backend, &config.output_path)? {
                    return Err(format!(
                        "output path '{}' already exists (use overwrite/append)",
                        config.output_path
                    )
                    .into());
                }
            }
            WriteMode::Overwrite => {
                // Leave `logs/` in place. `remove_dir_all` on the whole root
                // would unlink the open run log.
                empiroar_storage::clear_analysis_output(&*final_backend, &config.output_path)
                    .map_err(storage_err)?;
            }
            WriteMode::AppendSkipExisting => {
                // Snapshot the partitions that already hold parquet files so
                // the fit loop can drop rows targeting them before staging.
                // Propagated, never degraded: an empty set from a failed
                // listing would re-fit and re-write every partition that is
                // already complete. `logs/` is not a `col=value` partition, so
                // the scan already ignores it.
                let existing = scan_existing_partitions_with_storage(
                    &config.output_path,
                    &partition_columns,
                    final_backend.as_ref(),
                )
                .map_err(|e| -> Box<dyn Error> { e.to_string().into() })?;
                if !existing.is_empty() {
                    skip_filter = Some(SkipExistingFilter::new(existing));
                }
            }
        }
    }

    // The column list and the in-file schema come from one declaration, the
    // record type's own table. `partition_columns` above is the same
    // `PARTITION_COLUMNS` const that table is built from.
    let partition_config =
        PartitionConfig::new(crate::pheno_assoc::results::pheno_assoc_partitioned_schema())
            .map_err(|e| -> Box<dyn Error> { e.to_string().into() })?;

    // Stage on local temp disk; the process-unique segment is added by the
    // repository itself so concurrent runs sharing a run id stay disjoint.
    let staging_root = std::env::temp_dir().join("empiroar-pheno-assoc");
    let staging_dir = staging_root.to_string_lossy().to_string();

    // Name the published leaf after the run that wrote it. The run id here
    // is the session's own — pinned or generated, the one the metadata
    // sidecar is keyed by — never the staging-isolation UUID the repository
    // derives separately. The filename exposes the metadata identity without
    // opening the metadata or the parquet. `RunId::parse` already admits only `[A-Za-z0-9._-]`
    // that does not start with `-` or `.`; the constructor re-validates so
    // a path-unsafe id can never reach a published object name.
    let compacted_file_name = CompactedFileName::first_run_part(run_id)
        .map_err(|e| -> Box<dyn Error> { format!("pheno-assoc output leaf name: {e}").into() })?;

    let repo = StagingResultsRepository::new(
        &staging_dir,
        run_id,
        &config.output_path,
        final_backend,
        partition_config,
        compaction_workers,
    )
    .map_err(|e| -> Box<dyn Error> { format!("failed to create staging repository: {e}").into() })?
    .with_compacted_file_name(compacted_file_name);

    Ok((repo, skip_filter))
}

fn storage_err(err: Box<dyn Error + Send + Sync>) -> Box<dyn Error> {
    err.to_string().into()
}

/// True when `output_path` holds anything other than the run-log directory.
///
/// An empty root, or a root whose only immediate child is `logs`, is the
/// state dispatch leaves before the analysis writes results. Any other child,
/// including a sibling named `logsummary`, is prior analysis output and must
/// still trip `ErrorIfExists`.
fn output_holds_analysis(
    backend: &dyn empiroar_storage::StorageBackend,
    output_path: &str,
) -> Result<bool, Box<dyn Error>> {
    let children = backend.list_directory(output_path).map_err(storage_err)?;
    Ok(children
        .iter()
        .any(|name| !empiroar_storage::is_run_log_dir_name(name)))
}

/// Propagate a fit-loop result, abandoning staging first on error.
///
/// A fit failure skips `finalize` (no compaction of a partial run), so the
/// process-local staging temp dir would otherwise be orphaned. `abort` joins the
/// background writer before removing the directory: rows queued by the last
/// blocks may still be mid-write, and deleting their parent directory
/// underneath them yields spurious writer errors and partially-removed temp
/// dirs. Ordering only; the fit error itself is returned verbatim. Generic
/// over the repository so the cleanup policy can be tested without a live
/// repository.
fn abort_staging_on_error<R: ResultsRepository<PhenoAssocResult>>(
    staging: &R,
    fit_result: Result<(), Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    let Err(e) = fit_result else {
        return Ok(());
    };
    if let Err(cleanup_err) = staging.abort() {
        log::warn!("failed to clean up staging after fit error: {cleanup_err}");
    }
    Err(e)
}

/// Sample ids for one wide-phenotype input, in first-seen order across **every**
/// parquet shard under `dir`, or the single local delimited file.
///
/// This list is the master sample order that bounds the whole run, so it must
/// span every shard. Reading only one file was a silent-wrong-answer bug: a wide
/// matrix is routinely sharded (the local BT matrix is 6 files / 452,401 rows)
/// and the column loaders iterate all of them, so a single-file read fit on that
/// shard's samples and discarded the rest of the cohort — an
/// `intersected_sample_count` of 13,976 instead of 452,401, with no error and
/// plausible-looking rows. `TabularSource` sorts parquet shards because
/// `fs::read_dir` is unordered; a delimited cohort is one file and keeps file
/// order.
///
/// Only the id column is projected, and only its unique values are materialized:
/// ids are interned into `seen` and the returned `Vec` borrows nothing from the
/// Polars frame, so peak memory is one `String` per *distinct* sample rather than
/// one per row per shard. That matters because this runs once per phenotype
/// input (predictor and response) over the full cohort height before any fitting
/// starts. Covariate completeness is a separate scan, not an id-list intersection.
///
/// Duplicate ids are de-duplicated here (first occurrence wins) so the returned
/// order is a valid master index. That is not the value-load contract: a
/// delimited phenotype or covariate load still errors when a known sample id
/// is repeated.
fn read_sample_ids(dir: &str, sample_id_column: &str) -> Result<Vec<String>, Box<dyn Error>> {
    use polars::prelude::*;

    let source = empiroar_identity::tabular::TabularSource::open(Path::new(dir))?;
    // `TabularSource` sorts parquet shards and visits them in that order. A
    // delimited cohort is one file, so first-seen order inside that file is
    // the file order.
    let mut ordered: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    source.read_in_order(
        |file| {
            // Cast in the query rather than on the collected column so a
            // non-string id column is converted during the scan instead of
            // producing a second full-height copy afterwards.
            source
                .scan(file, sample_id_column)?
                .select([col(sample_id_column).cast(DataType::String)])
                .collect()
                .map_err(std::io::Error::other)
        },
        |_, df| {
            let column = df.column(sample_id_column).map_err(|_| {
                std::io::Error::other(format!(
                    "sample id column '{sample_id_column}' not found in '{dir}'"
                ))
            })?;
            let ids = column.str().map_err(|e| {
                std::io::Error::other(format!(
                    "sample id column '{sample_id_column}' in '{dir}': {e}"
                ))
            })?;
            // Iterating `&str` keeps duplicate rows allocation-free: only a
            // first-seen id is copied out of the Arrow buffer. A null id
            // becomes the empty string, matching `extract_sample_ids`, so it
            // intersects away rather than aborting the run.
            for id in ids.iter() {
                let id = id.unwrap_or_default();
                if !seen.contains(id) {
                    let owned = id.to_string();
                    seen.insert(owned.clone());
                    ordered.push(owned);
                }
            }
            Ok(())
        },
    )?;
    Ok(ordered)
}

/// The run's covariate repository over the predictor ∩ response universe, or
/// `None` for intercept-only runs and an empty universe (which fails as an
/// empty master before any covariate is read).
fn open_covariate_repository(
    config: &PhenoAssocConfig,
    universe: &CovariateUniverse,
) -> Option<Box<dyn CovariateRepository>> {
    let cov_path = config.covariate_data_path.as_deref()?;
    if universe.is_empty() {
        return None;
    }
    Some(Box::new(ParquetCovariateRepository::new_with_covariates(
        cov_path,
        universe.as_slice().to_vec(),
        Some(config.sample_id_column.clone()),
        config.covariate_list.clone(),
    )))
}

/// Write the columns the covariate file contributed into the parameter
/// report the sidecar stores.
fn record_resolved_covariates(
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
        .map_err(|error| format!("pheno-assoc parameter report: {error}"))?;
    session.set_parameter_report(report);
    Ok(())
}

/// Apply covariate completeness to the predictor ∩ response universe.
///
/// Without a repository the universe is returned unchanged with no
/// missingness metadata. With one, the default policy errors if any universe
/// member is missing a row or a finite used-column value;
/// `--allow-missing-covariates` drops those samples (preserving universe
/// order) and records the drop in metadata, including when the drop count is
/// zero.
fn apply_covariate_completeness(
    config: &PhenoAssocConfig,
    repo: Option<&dyn CovariateRepository>,
    universe: CovariateUniverse,
    session: &RunSession,
) -> Result<(Vec<String>, Option<CovariateMissingnessMetadata>), Box<dyn Error>> {
    let Some(repo) = repo else {
        return Ok((universe.as_slice().to_vec(), None));
    };
    let used_columns = repo.validate_covariates()?.found;
    log::info!(
        "Using {} covariates: {}",
        used_columns.len(),
        used_columns.join(", ")
    );
    record_resolved_covariates(session, &used_columns)?;
    let policy = MissingCovariatePolicy::from_allow_missing(config.allow_missing_covariates);
    let completeness = repo.sample_completeness(universe.as_slice(), &used_columns)?;
    let cohort = policy.resolve_for(&[config.sample_set_id.as_str()], completeness)?;
    let metadata = CovariateMissingnessMetadata::from(&cohort);
    Ok((cohort.into_sample_ids(), Some(metadata)))
}

/// Intersection of `a` and `b`, preserving the order of `a`.
fn intersect_preserving_order(a: &[String], b: &[String]) -> Vec<String> {
    let set_b: std::collections::HashSet<&str> = b.iter().map(String::as_str).collect();
    let mut seen = std::collections::HashSet::new();
    a.iter()
        .filter(|id| set_b.contains(id.as_str()) && seen.insert(id.as_str()))
        .cloned()
        .collect()
}

fn resolve_selection(
    repo: &ParquetWidePhenotypeRepo,
    selection: &Option<Vec<String>>,
) -> Result<Vec<String>, Box<dyn Error>> {
    match selection {
        Some(ids) if !ids.is_empty() => Ok(ids.clone()),
        _ => repo.get_available_phenotype_ids(),
    }
}

/// The run's resident covariate design: the matrix in master sample order
/// (columns = covariates, no intercept), the per-sample validity mask, and the
/// column names.
///
/// Names travel with the matrix because a screening decision is only actionable
/// when its dropped columns can be reported by name; keeping them in one value
/// makes the index/name correspondence a single construction-site invariant
/// rather than something every consumer must re-derive.
struct LoadedCovariates {
    matrix: Array2<f64>,
    valid: Vec<bool>,
    names: Vec<String>,
}

/// Load covariates aligned to master order as an `Array2<f64>` (columns =
/// covariates, no intercept) plus a per-sample validity mask and the covariate
/// names. Intercept-only (no repository) yields a zero-column matrix and no
/// names.
///
/// `master` is complete-case filtered, so every master sample must have a row
/// with finite values: a missing row or a non-finite cell is an error naming
/// the sample (and column), and the mask is all-valid either way.
fn load_covariates(
    repo: Option<&dyn CovariateRepository>,
    master: &[String],
) -> Result<LoadedCovariates, Box<dyn Error>> {
    use polars::prelude::*;

    let n = master.len();
    let valid = vec![true; n];
    let Some(repo) = repo else {
        return Ok(LoadedCovariates {
            matrix: Array2::<f64>::zeros((n, 0)),
            valid,
            names: Vec::new(),
        });
    };

    let df = repo.get_aligned_covariates(master)?;
    let sample_id_column = repo.sample_id_column();

    // Covariate columns are the data columns, excluding the sample-id column
    // and any internal id/index columns (e.g. `master_index`) the aligned
    // loader adds.
    let cov_names: Vec<String> = empiroar_repos::covariate_repo::extract_covariate_names(&df)
        .into_iter()
        .filter(|c| c.as_str() != sample_id_column)
        .collect();

    let frame_ids =
        empiroar_identity::sample_utils::extract_sample_ids(df.column(sample_id_column)?)?;
    let id_to_row: HashMap<&str, usize> = frame_ids
        .iter()
        .enumerate()
        .map(|(row, id)| (id.as_str(), row))
        .collect();
    let master_rows: Vec<usize> = master
        .iter()
        .map(|id| {
            id_to_row
                .get(id.as_str())
                .copied()
                .ok_or_else(|| format!("covariate sample '{id}' has no row in the covariate input"))
        })
        .collect::<Result<_, _>>()?;

    let mut matrix = Array2::<f64>::zeros((n, cov_names.len()));
    for (c, name) in cov_names.iter().enumerate() {
        let series = df.column(name)?.cast(&DataType::Float64)?;
        let values: Vec<Option<f64>> = series.f64()?.iter().collect();
        for (i, &row) in master_rows.iter().enumerate() {
            match values[row] {
                Some(v) if v.is_finite() => matrix[[i, c]] = v,
                _ => {
                    return Err(format!(
                        "non-finite value in covariate '{name}' for sample '{}'",
                        master[i]
                    )
                    .into())
                }
            }
        }
    }
    Ok(LoadedCovariates {
        matrix,
        valid,
        names: cov_names,
    })
}

/// Warn once per run about columns that are fitted *and* are covariates.
///
/// Logged at startup rather than per pair: the collision is a property of the
/// input lists, so the operator sees it before the fit loop burns time, and the
/// `n_predictors * n_responses` pair path stays free of logging. The rule is
/// always on, so the warning is the only place a user learns their covariate
/// list overlaps their axes without reading the metadata sidecar.
fn log_self_covariate_collisions(collisions: &BTreeMap<String, String>) {
    if collisions.is_empty() {
        return;
    }
    let names: Vec<&str> = collisions.keys().map(String::as_str).collect();
    log::warn!(
        "self-covariate exclusion: {} fitted column(s) are also covariates and \
         will be dropped from their own pair's design: {}",
        names.len(),
        names.join(", "),
    );
}

/// Drain the ledger once into the flat per-kind counts (returned in the run
/// summary), the structured [`PhenoAssocExceptionSummary`] embedded in the
/// payload, and the envelope's error totals.
fn drain_error_summary(
    ledger: &ErrorLedger<PhenoWorkUnit, PhenoErrorKind, ()>,
) -> (
    HashMap<String, usize>,
    PhenoAssocExceptionSummary,
    EnvelopeErrorTotals,
) {
    let summary = ledger.drain_into_summary();
    let totals = &summary.totals;

    let mut counts = HashMap::new();
    for (name, count) in totals
        .exceptions_per_kind
        .iter()
        .chain(totals.failures_per_kind.iter())
        .chain(totals.diagnostics_per_kind.iter())
    {
        counts.insert(name.clone(), *count as usize);
    }

    let exception_summary = PhenoAssocExceptionSummary {
        n_rows_with_exceptions: totals.n_rows_with_exceptions,
        work_units_with_failures: totals.work_units_with_failures,
        exceptions_per_kind: totals
            .exceptions_per_kind
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect(),
        failures_per_kind: totals
            .failures_per_kind
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect(),
        // Carried through so a screened pair is visible in the *structured*
        // summary, not only in the flat `error_counts` map above. Without this
        // the two would disagree about what the run did.
        work_units_with_diagnostics: totals.work_units_with_diagnostics,
        diagnostics_per_kind: totals
            .diagnostics_per_kind
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect(),
    };
    (counts, exception_summary, EnvelopeErrorTotals::from(totals))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Records whether abort ran and, optionally, forces it to fail so we can
    /// assert the original fit error still wins.
    struct SpyAbort {
        called: AtomicBool,
        fail: bool,
    }

    impl SpyAbort {
        fn new(fail: bool) -> Self {
            Self {
                called: AtomicBool::new(false),
                fail,
            }
        }

        fn called(&self) -> bool {
            self.called.load(Ordering::SeqCst)
        }
    }

    impl ResultsRepository<PhenoAssocResult> for SpyAbort {
        fn store_batch(&self, _: &[PhenoAssocResult]) -> Result<(), Box<dyn Error>> {
            Ok(())
        }

        fn finalize(&self) -> Result<(), Box<dyn Error>> {
            Ok(())
        }

        fn abort(&self) -> Result<(), Box<dyn Error>> {
            self.called.store(true, Ordering::SeqCst);
            if self.fail {
                Err("cleanup failed".into())
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn success_passes_through_without_aborting_staging() {
        let spy = SpyAbort::new(false);
        abort_staging_on_error(&spy, Ok(())).expect("success propagates");
        assert!(!spy.called(), "no abort on the success path");
    }

    #[test]
    fn fit_error_aborts_staging_and_propagates_verbatim() {
        let spy = SpyAbort::new(false);
        let err = abort_staging_on_error(&spy, Err("fit exploded".into()))
            .expect_err("fit error propagates");
        assert!(spy.called(), "staging aborted on fit error");
        assert_eq!(err.to_string(), "fit exploded", "original error surfaced");
    }

    #[test]
    fn abort_failure_does_not_mask_fit_error() {
        let spy = SpyAbort::new(true);
        let err = abort_staging_on_error(&spy, Err("fit exploded".into()))
            .expect_err("fit error propagates");
        assert!(spy.called());
        assert_eq!(
            err.to_string(),
            "fit exploded",
            "abort failure is logged, not returned in place of the fit error"
        );
    }

    // -- read_sample_ids --

    /// One wide-format shard: an id column plus a dummy data column.
    fn write_id_shard(dir: &std::path::Path, file: &str, ids: polars::prelude::Column) {
        use polars::prelude::*;

        std::fs::create_dir_all(dir).expect("shard dir");
        let height = ids.len();
        let values: Vec<f64> = (0..height).map(|i| i as f64).collect();
        let mut df = DataFrame::new_infer_height(vec![ids, Series::new("x".into(), values).into()])
            .expect("shard dataframe");
        let mut out = std::fs::File::create(dir.join(file)).expect("shard file");
        ParquetWriter::new(&mut out)
            .finish(&mut df)
            .expect("write shard");
    }

    /// Shards are visited in sorted filename order, not `fs::read_dir` order, so
    /// the master index is reproducible across machines and reruns.
    #[test]
    fn sample_ids_span_every_shard_in_sorted_file_order() {
        use polars::prelude::*;

        let tmp = tempfile::tempdir().expect("tmp");
        let dir = tmp.path().join("wide");
        // Written b, a, c; must be read a, b, c.
        write_id_shard(
            &dir,
            "part-b.parquet",
            Series::new("person_id".into(), vec!["s3", "s4"]).into(),
        );
        write_id_shard(
            &dir,
            "part-a.parquet",
            Series::new("person_id".into(), vec!["s1", "s2"]).into(),
        );
        write_id_shard(
            &dir,
            "part-c.parquet",
            Series::new("person_id".into(), vec!["s5"]).into(),
        );

        let ids = read_sample_ids(dir.to_str().unwrap(), "person_id").expect("read ids");
        assert_eq!(ids, vec!["s1", "s2", "s3", "s4", "s5"]);
    }

    /// A sample repeated across shards keeps its first-seen position exactly
    /// once: the returned vector is used as a positional master index, so a
    /// duplicate would shift every later sample's row.
    #[test]
    fn a_sample_repeated_across_shards_appears_once_at_first_sight() {
        use polars::prelude::*;

        let tmp = tempfile::tempdir().expect("tmp");
        let dir = tmp.path().join("wide");
        write_id_shard(
            &dir,
            "part-a.parquet",
            Series::new("person_id".into(), vec!["s1", "s2"]).into(),
        );
        write_id_shard(
            &dir,
            "part-b.parquet",
            Series::new("person_id".into(), vec!["s2", "s3"]).into(),
        );

        let ids = read_sample_ids(dir.to_str().unwrap(), "person_id").expect("read ids");
        assert_eq!(ids, vec!["s1", "s2", "s3"]);
    }

    /// Integer id columns are common in cohort exports. The cast happens inside
    /// the scan, and the resulting ids must be the decimal spellings the
    /// covariate and phenotype loaders also produce, or the intersection would
    /// silently empty out.
    #[test]
    fn an_integer_id_column_is_cast_to_its_decimal_spelling() {
        use polars::prelude::*;

        let tmp = tempfile::tempdir().expect("tmp");
        let dir = tmp.path().join("wide");
        write_id_shard(
            &dir,
            "part-a.parquet",
            Series::new("person_id".into(), vec![10i64, 11, 12]).into(),
        );

        let ids = read_sample_ids(dir.to_str().unwrap(), "person_id").expect("read ids");
        assert_eq!(ids, vec!["10", "11", "12"]);
    }

    #[test]
    fn a_missing_id_column_names_the_column_and_the_directory() {
        use polars::prelude::*;

        let tmp = tempfile::tempdir().expect("tmp");
        let dir = tmp.path().join("wide");
        write_id_shard(
            &dir,
            "part-a.parquet",
            Series::new("other_id".into(), vec!["s1"]).into(),
        );

        let err = read_sample_ids(dir.to_str().unwrap(), "person_id")
            .expect_err("a missing id column must not be silently skipped");
        let msg = err.to_string();
        assert!(msg.contains("person_id"), "error names the column: {msg}");
    }

    #[test]
    fn an_input_directory_with_no_parquet_files_is_an_error() {
        let tmp = tempfile::tempdir().expect("tmp");
        let dir = tmp.path().join("empty");
        std::fs::create_dir_all(&dir).expect("dir");

        let err = read_sample_ids(dir.to_str().unwrap(), "person_id")
            .expect_err("an empty input directory must be reported, not fit on zero samples");
        let msg = err.to_string();
        assert!(
            msg.contains("a directory is a parquet input; delimited cohorts are a single file"),
            "{msg}"
        );
        assert!(msg.contains(dir.to_str().unwrap()), "{msg}");
    }

    #[test]
    fn a_local_tsv_sample_id_column_is_read() {
        let tmp = tempfile::tempdir().expect("tmp");
        let path = tmp.path().join("pheno.tsv");
        std::fs::write(&path, "eid\theight\ns2\t1.0\ns1\t2.0\n").unwrap();
        let ids = read_sample_ids(path.to_str().unwrap(), "eid").unwrap();
        assert_eq!(ids, vec!["s2", "s1"]);
    }

    #[test]
    fn a_remote_tsv_is_rejected_before_scan() {
        let err = read_sample_ids("gs://bucket/pheno.tsv", "eid").unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("delimited inputs are local in this version"),
            "{msg}"
        );
        assert!(msg.contains("gs://bucket/pheno.tsv"), "{msg}");
    }

    #[test]
    /// Master-id extraction keeps the first sighting. The value loaders still
    /// reject this file; this test does not cover that rejection.
    fn duplicate_delimited_ids_are_first_seen_here() {
        let tmp = tempfile::tempdir().expect("tmp");
        let path = tmp.path().join("pheno.csv");
        std::fs::write(&path, "eid,height\ns1,1.0\ns1,2.0\ns2,3.0\n").unwrap();
        let ids = read_sample_ids(path.to_str().unwrap(), "eid").unwrap();
        assert_eq!(ids, vec!["s1", "s2"]);
    }

    // -- intersect_preserving_order --

    /// The master order follows `a`, and only ids present in both survive.
    #[test]
    fn intersection_keeps_the_left_order_and_drops_unmatched_ids() {
        let a: Vec<String> = ["s3", "s1", "s2", "s4"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let b: Vec<String> = ["s2", "s4", "s3"].iter().map(|s| s.to_string()).collect();

        assert_eq!(
            intersect_preserving_order(&a, &b),
            vec!["s3", "s2", "s4"],
            "order comes from `a`, membership from `b`"
        );
    }

    // -- load_covariates --

    fn covariate_repo(
        dir: &std::path::Path,
        ids: &[&str],
        age: &[Option<f64>],
        master: &[String],
    ) -> ParquetCovariateRepository {
        use polars::prelude::*;

        let mut df = df! { "person_id" => ids, "age" => age }.expect("covariate frame");
        let path = dir.join("cov.parquet");
        let mut out = std::fs::File::create(&path).expect("covariate file");
        ParquetWriter::new(&mut out)
            .finish(&mut df)
            .expect("write covariates");
        ParquetCovariateRepository::new_with_covariates(
            &path,
            master.to_vec(),
            Some("person_id".to_string()),
            Some(vec!["age".to_string()]),
        )
    }

    fn master(ids: &[&str]) -> Vec<String> {
        ids.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn covariates_load_in_master_order_with_an_all_valid_mask() {
        let tmp = tempfile::tempdir().expect("tmp");
        let master = master(&["s2", "s1"]);
        let repo = covariate_repo(
            tmp.path(),
            &["s1", "s2"],
            &[Some(30.0), Some(40.0)],
            &master,
        );

        let loaded = load_covariates(Some(&repo), &master).expect("complete master");
        assert_eq!(loaded.names, vec!["age"]);
        assert_eq!(loaded.matrix.column(0).to_vec(), vec![40.0, 30.0]);
        assert_eq!(loaded.valid, vec![true, true]);
    }

    /// The master is complete-case filtered before this load, so a non-finite
    /// cell here is a broken invariant, not a sample to mask out.
    #[test]
    fn a_non_finite_covariate_for_a_master_sample_names_the_sample_and_column() {
        let tmp = tempfile::tempdir().expect("tmp");
        let master = master(&["s1", "s2"]);
        let repo = covariate_repo(tmp.path(), &["s1", "s2"], &[Some(30.0), None], &master);

        let err = load_covariates(Some(&repo), &master)
            .err()
            .expect("a null cell for a master sample must fail the load");
        let msg = err.to_string();
        assert!(msg.contains("'age'") && msg.contains("'s2'"), "{msg}");
    }

    #[test]
    fn intercept_only_yields_no_columns_and_an_all_valid_mask() {
        let loaded = load_covariates(None, &master(&["s1", "s2"])).expect("intercept-only");
        assert_eq!(loaded.matrix.dim(), (2, 0));
        assert_eq!(loaded.valid, vec![true, true]);
    }
}
