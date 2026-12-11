//! WGR run-metadata payload assembly.
//!
//! Offset export hands back one [`CohortExportRecord`] per cohort;
//! [`wgr_run_report`] folds them into the [`WgrRunMetadata`] payload of
//! `metadata/wgr_run__{run_id}.jsonl`. The run session in [`crate::run`]
//! writes it.

use std::collections::HashSet;

use crate::entities::{
    GatedPhenotype, Level0Dimensions, QuantitativeFloorSkip, WgrError, WgrErrorKind,
    WgrErrorPayload, WgrErrorRecord, WgrErrorSummary, WgrFailedPhenotype, WgrInputs, WgrParameters,
    WgrPhenotypeResult, WgrPhenotypeRunStatus, WgrRunMetadata, WgrSampleSetMetadata,
    WgrVariantQcMetadata, WgrWorkUnit,
};
use crate::traits::CohortExportRecord;
use empiroar_repos::covariate_repo::CovariateMissingnessMetadata;
use empiroar_repos::sample_intersection::{GlobalSampleIntersection, PhenotypeSampleCounts};
use empiroar_runtime::run_errors::{Disposition, ErrorKind, SummaryBuilder};
use empiroar_runtime::run_metadata::{
    EnvelopeErrorTotals, ResourceProfileSummary, RunKind, RunReport,
};

pub const WGR_RUN: RunKind = RunKind::new("wgr", "wgr_run");

/// Wall-clock timing summary for one cohort's WGR pass. Aggregates the flat
/// L0/L1/data-loading durations into one group so the record stays narrow.
#[derive(Debug, Clone)]
pub struct WgrTimingSummary {
    pub data_loading_seconds: Option<f64>,
    pub duration_level_0_seconds: Option<f64>,
    pub duration_level_1_seconds: Option<f64>,
    pub level0_block_duration_seconds_min: Option<f64>,
    pub level0_block_duration_seconds_max: Option<f64>,
    pub level0_block_duration_seconds_avg: Option<f64>,
    pub shared_preprocess_time_seconds: Option<f64>,
    pub shared_gram_time_seconds: Option<f64>,
}

/// Per-sample-set metadata inputs. One value object per cohort, mapped onto
/// [`WgrSampleSetMetadata`] by [`wgr_run_report`].
pub struct WgrSampleSetInputs {
    pub sample_set_id: String,
    pub sample_count: usize,
    pub intersected_sample_count: usize,
    pub phenotype_sample_counts: Vec<PhenotypeSampleCounts>,
    pub output_partition_root: String,
    pub sample_set_source_path: Option<String>,
    pub fold_assignments_rel_path: Option<String>,
    pub phenotype_results: Vec<WgrPhenotypeResult>,
    /// `None` when the cohort had no active variant filter.
    pub variant_qc: Option<WgrVariantQcMetadata>,
    /// Completeness of used covariates for this cohort. Present whenever
    /// covariates were scanned, including all-zero drop counts.
    pub covariate_missingness: Option<CovariateMissingnessMetadata>,
}

impl From<WgrSampleSetInputs> for WgrSampleSetMetadata {
    fn from(inputs: WgrSampleSetInputs) -> Self {
        Self {
            sample_set_id: inputs.sample_set_id,
            sample_count: inputs.sample_count,
            intersected_sample_count: inputs.intersected_sample_count,
            phenotype_sample_counts: inputs.phenotype_sample_counts,
            phenotype_results: inputs.phenotype_results,
            output_partition_root: inputs.output_partition_root,
            sample_set_source_path: inputs.sample_set_source_path,
            fold_assignments_rel_path: inputs.fold_assignments_rel_path,
            variant_qc: inputs.variant_qc,
            covariate_missingness: inputs.covariate_missingness,
        }
    }
}

/// Reporting-side fields: dropped covariates and the error summary built
/// from `failed_phenotypes + per_phenotype_convergence`.
#[derive(Debug, Clone)]
pub struct WgrReporting {
    pub dropped_covariates: Vec<String>,
    pub error_summary: Option<WgrErrorSummary>,
}

/// Build the run-level WGR error summary by walking `failed_phenotypes`
/// and the convergence diagnostics attached to completed
/// `phenotype_results`. Returns `None` for a clean run (no failures, no
/// partial-convergence diagnostics) so the on-disk JSON keeps the
/// `error_summary` field absent.
///
/// Single-pass: failed-phenotype categorisation runs through
/// [`WgrErrorKind::from_failure`] so the kind is driven by the typed
/// `(stage, error)` pair, not by `Display` strings.
pub fn build_wgr_error_summary(
    sample_set_id: &str,
    failed_phenotypes: &[WgrFailedPhenotype],
    phenotype_results: &[WgrPhenotypeResult],
    gated_phenotypes: &[GatedPhenotype],
    quantitative_floor_skips: &[QuantitativeFloorSkip],
) -> Option<WgrErrorSummary> {
    let mut summary_builder: empiroar_runtime::run_errors::SummaryBuilder<
        WgrWorkUnit,
        WgrErrorKind,
        WgrErrorPayload,
    > = empiroar_runtime::run_errors::SummaryBuilder::new();
    // A skip row is the same work unit as the diagnostic. Count it once.
    let skip_rows = phenotype_results
        .iter()
        .filter(|r| {
            r.status == WgrPhenotypeRunStatus::InsufficientCases
                || r.status == WgrPhenotypeRunStatus::QuantitativeSampleFloor
        })
        .count();
    let work_units_planned = (phenotype_results.len() - skip_rows
        + gated_phenotypes.len()
        + quantitative_floor_skips.len()) as u64;
    let work_units_with_results = phenotype_results
        .iter()
        .filter(|r| {
            r.status != WgrPhenotypeRunStatus::Failed
                && r.status != WgrPhenotypeRunStatus::InsufficientCases
                && r.status != WgrPhenotypeRunStatus::QuantitativeSampleFloor
        })
        .count() as u64;

    for fp in failed_phenotypes {
        let kind = WgrErrorKind::from_failure(fp.stage, &fp.error);
        summary_builder.record_failure(
            WgrWorkUnit::new(sample_set_id.to_string(), fp.phenotype_id.clone()),
            kind,
            Some(fp.error_message()),
        );
    }
    for r in phenotype_results.iter() {
        let Some(convergence) = r.convergence.as_ref() else {
            continue;
        };
        if !convergence.has_partial_convergence() {
            continue;
        }
        summary_builder.record_diagnostic(
            WgrWorkUnit::new(sample_set_id.to_string(), r.phenotype_id.clone()),
            WgrErrorKind::PartialConvergence,
            WgrErrorPayload::Convergence(convergence.clone()),
            None,
        );
    }
    for gated in gated_phenotypes {
        summary_builder.record_diagnostic(
            WgrWorkUnit::new(sample_set_id.to_string(), gated.phenotype_id.clone()),
            WgrErrorKind::InsufficientCases,
            WgrErrorPayload::CaseCountGate {
                n_cases: gated.n_cases,
                n_controls: gated.n_controls,
                threshold: gated.case_threshold.map(|threshold| threshold.value),
                threshold_source: gated.case_threshold.map(|threshold| threshold.source),
                gate: Some(gated.side),
                min_control_count: gated.control_threshold.map(|threshold| threshold.value),
                min_control_count_source: gated.control_threshold.map(|threshold| threshold.source),
            },
            Some(gated.detail()),
        );
    }
    for skipped in quantitative_floor_skips {
        summary_builder.record_diagnostic(
            WgrWorkUnit::new(sample_set_id.to_string(), skipped.phenotype_id.clone()),
            WgrErrorKind::QuantitativeSampleFloor,
            WgrErrorPayload::QuantitativeSampleFloor {
                n_complete: skipped.n_complete,
                min_qt_samples: skipped.floor,
            },
            Some(skipped.detail()),
        );
    }
    let error_summary = summary_builder
        .with_work_units_planned(work_units_planned)
        .with_work_units_with_results(work_units_with_results)
        .finish();
    if error_summary.has_records() {
        Some(error_summary)
    } else {
        None
    }
}

/// Union cohort error summaries into one run-level summary.
///
/// Work units are `(sample_set_id, phenotype_id)`, so concatenating
/// records cannot collide across cohorts. Totals are rebuilt by
/// [`SummaryBuilder::finish`] rather than summed field-by-field, so
/// distinct-work-unit counts and sort order stay identical to a summary
/// built in one pass. Returns `None` when the union has no records, the
/// same contract as [`build_wgr_error_summary`].
pub(crate) fn merge_wgr_error_summaries<'a>(
    summaries: impl IntoIterator<Item = Option<&'a WgrErrorSummary>>,
) -> Option<WgrErrorSummary> {
    let mut builder: SummaryBuilder<WgrWorkUnit, WgrErrorKind, WgrErrorPayload> =
        SummaryBuilder::new();
    let mut work_units_planned = 0u64;
    let mut work_units_with_results = 0u64;
    let mut saw_summary = false;

    for summary in summaries.into_iter().flatten() {
        saw_summary = true;
        work_units_planned = work_units_planned.saturating_add(summary.totals.work_units_planned);
        work_units_with_results =
            work_units_with_results.saturating_add(summary.totals.work_units_with_results);
        for record in summary
            .exceptions
            .iter()
            .chain(summary.failures.iter())
            .chain(summary.diagnostics.iter())
        {
            replay_error_record(&mut builder, record);
        }
    }

    if !saw_summary {
        return None;
    }

    let merged = builder
        .with_work_units_planned(work_units_planned)
        .with_work_units_with_results(work_units_with_results)
        .finish();
    if merged.has_records() {
        Some(merged)
    } else {
        None
    }
}

fn replay_error_record(
    builder: &mut SummaryBuilder<WgrWorkUnit, WgrErrorKind, WgrErrorPayload>,
    record: &WgrErrorRecord,
) {
    match record.kind.disposition() {
        Disposition::Exception => builder.record_exception(
            record.work_unit.clone(),
            record.kind,
            record.n_rows,
            record.example_detail.clone(),
        ),
        Disposition::Failure => builder.record_failure(
            record.work_unit.clone(),
            record.kind,
            record.example_detail.clone(),
        ),
        Disposition::Diagnostic => builder.record_diagnostic(
            record.work_unit.clone(),
            record.kind,
            record.payload.clone(),
            record.example_detail.clone(),
        ),
    }
}

/// Build the Level 0 dimensions block, populated only when the run uses
/// `SharedCorrected` (the only mode in which all phenotypes share a
/// single union-level block shape). Independent mode leaves this `None`
/// and relies on per-phenotype [`crate::entities::PhenotypeDimensions`]
/// attached to each [`WgrPhenotypeResult`].
pub fn build_level0_dimensions(
    config: &crate::entities::WgrConfig,
    timing: &crate::entities::WgrTiming,
    n_samples: usize,
    n_covariates: usize,
) -> Option<Level0Dimensions> {
    if config.gram_strategy != crate::entities::GramStrategy::SharedCorrected {
        return None;
    }
    let n_blocks = timing.n_blocks;
    let variants_per_block = config.variants_per_block;
    let n_lambdas = 5;
    let n_folds = config.cv_folds;
    Some(Level0Dimensions {
        n_union_samples: n_samples,
        n_covariates,
        n_folds,
        n_lambdas,
        n_blocks,
        variants_per_block,
        n_level0_features: n_blocks * n_lambdas,
        gram_matrix_shape: [variants_per_block, variants_per_block],
        genotype_block_shape: [n_samples, variants_per_block],
        projection_xt_shape: [n_covariates, n_samples],
        genotype_block_bytes: n_samples * variants_per_block * 8,
        gram_matrix_bytes: variants_per_block * variants_per_block * 8,
    })
}

/// Configured knobs a failed or empty run can still report.
pub struct WgrRunSettings {
    pub num_threads: usize,
    pub variants_per_block: usize,
    pub write_mode: empiroar_storage::WriteMode,
    /// Requested covariates. `None` means every non-id column.
    pub covariate_list: Option<Vec<String>>,
    pub gram_strategy: crate::GramStrategy,
    pub emit_fold_assignments: bool,
    pub allow_missing_covariates: bool,
    pub min_case_count: Option<u32>,
    pub min_case_count_overrides: Option<std::collections::BTreeMap<String, u32>>,
    pub min_control_count: Option<u32>,
    pub min_control_count_overrides: Option<std::collections::BTreeMap<String, u32>>,
    pub min_qt_samples: u32,
}

/// Schema-valid empty payload for a failed-run sidecar.
pub fn failed_run_payload(inputs: WgrInputs, settings: WgrRunSettings) -> WgrRunMetadata {
    WgrRunMetadata {
        global_sample_intersection: GlobalSampleIntersection::default(),
        inputs,
        parameters: WgrParameters {
            cv_folds: 5,
            variants_per_block: settings.variants_per_block,
            num_threads: settings.num_threads,
            n_covariates: 0,
            write_mode: settings.write_mode.to_string(),
            covariate_list: settings.covariate_list,
            gram_strategy: Some(format!("{:?}", settings.gram_strategy)),
            emit_fold_assignments: settings.emit_fold_assignments.then_some(true),
            allow_missing_covariates: settings.allow_missing_covariates,
            min_case_count: settings.min_case_count,
            min_case_count_overrides: settings.min_case_count_overrides,
            min_control_count: settings.min_control_count,
            min_control_count_overrides: settings.min_control_count_overrides,
            min_qt_samples: settings.min_qt_samples,
        },
        phenotype_ids_processed: Vec::new(),
        sample_set_ids: Vec::new(),
        sample_sets: Vec::new(),
        dropped_covariates: Vec::new(),
        data_loading_seconds: None,
        duration_level_0_seconds: None,
        duration_level_1_seconds: None,
        level0_block_duration_seconds_min: None,
        level0_block_duration_seconds_max: None,
        level0_block_duration_seconds_avg: None,
        shared_preprocess_time_seconds: None,
        shared_gram_time_seconds: None,
        level0_dimensions: None,
        error_summary: None,
    }
}

/// Fold the per-cohort export records (in cohort order) into one run report.
///
/// Inputs, parameters, timing, dimensions, and dropped covariates come from
/// the first cohort; sample sets are concatenated; error summaries are
/// unioned, and their totals drive the run status.
pub(crate) fn wgr_run_report(
    records: Vec<CohortExportRecord>,
    global_sample_intersection: GlobalSampleIntersection,
    resource_profile: Option<ResourceProfileSummary>,
) -> Result<RunReport<WgrRunMetadata>, WgrError> {
    let first = records
        .first()
        .ok_or_else(|| WgrError::InvalidInput("WGR exported no cohorts".to_string()))?;
    let mut inputs = first.inputs.clone();
    // Each export records only its own paths. The list entries ride beside
    // the sample-set rows and are collected here so one sidecar names every set.
    inputs.variant_list_sources = records
        .iter()
        .filter_map(|record| record.variant_list_source.clone())
        .collect();
    let parameters = first.parameters.clone();
    let timing = first.timing.clone();
    let level0_dimensions = first.dimensions.clone();
    let dropped_covariates = first.reporting.dropped_covariates.clone();
    let error_summary =
        merge_wgr_error_summaries(records.iter().map(|r| r.reporting.error_summary.as_ref()));

    let mut seen = HashSet::new();
    let phenotype_ids_processed: Vec<String> = records
        .iter()
        .flat_map(|r| r.phenotype_ids_processed.iter())
        .filter(|id| seen.insert(id.as_str()))
        .cloned()
        .collect();
    let sample_sets: Vec<WgrSampleSetMetadata> = records
        .into_iter()
        .map(|r| WgrSampleSetMetadata::from(r.sample_set))
        .collect();
    let sample_set_ids = sample_sets
        .iter()
        .map(|sample_set| sample_set.sample_set_id.clone())
        .collect();

    let error_totals = error_summary
        .as_ref()
        .map(|s| EnvelopeErrorTotals::from(&s.totals));
    let payload = WgrRunMetadata {
        global_sample_intersection,
        inputs,
        parameters,
        phenotype_ids_processed,
        sample_set_ids,
        sample_sets,
        dropped_covariates,
        data_loading_seconds: timing.data_loading_seconds,
        duration_level_0_seconds: timing.duration_level_0_seconds,
        duration_level_1_seconds: timing.duration_level_1_seconds,
        level0_block_duration_seconds_min: timing.level0_block_duration_seconds_min,
        level0_block_duration_seconds_max: timing.level0_block_duration_seconds_max,
        level0_block_duration_seconds_avg: timing.level0_block_duration_seconds_avg,
        shared_preprocess_time_seconds: timing.shared_preprocess_time_seconds,
        shared_gram_time_seconds: timing.shared_gram_time_seconds,
        level0_dimensions,
        error_summary,
    };
    Ok(RunReport::ok(payload)
        .with_resource_profile(resource_profile)
        .with_error_totals(error_totals))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entities::L1ConvergenceMetadata;
    use empiroar_run_metadata_conformance::Golden;
    use empiroar_runtime::run_metadata::{read_run_metadata, RunAnnotations, RunId, RunSession};
    use empiroar_storage::{InMemoryStorageBackend, StorageBackend, WriteMode};
    use std::sync::Arc;

    fn summary_with(
        planned: u64,
        with_results: u64,
        record: impl FnOnce(&mut SummaryBuilder<WgrWorkUnit, WgrErrorKind, WgrErrorPayload>),
    ) -> WgrErrorSummary {
        let mut builder = SummaryBuilder::new();
        record(&mut builder);
        builder
            .with_work_units_planned(planned)
            .with_work_units_with_results(with_results)
            .finish()
    }

    /// A floor skip and a degenerate failure stay in different buckets.
    /// The skip is a diagnostic and does not become a failure.
    #[test]
    fn a_floor_skip_beside_a_degenerate_failure_is_one_diagnostic() {
        let skipped = QuantitativeFloorSkip {
            phenotype_id: "qt".to_string(),
            n_complete: 2,
            floor: 3,
        };
        let summary = build_wgr_error_summary(
            "AFR",
            &[WgrFailedPhenotype {
                phenotype_id: "bt_empty".to_string(),
                stage: crate::entities::WgrStage::Preprocessing,
                error: WgrError::DegenerateNullModel(
                    empiroar_core::phenotype::DegenerateResponse::NoCases(
                        empiroar_core::phenotype::CaseControlCounts {
                            n_cases: 0,
                            n_controls: 4,
                        },
                    ),
                ),
            }],
            &[],
            &[],
            std::slice::from_ref(&skipped),
        )
        .expect("both records are present");
        assert_eq!(summary.diagnostics.len(), 1);
        assert_eq!(summary.failures.len(), 1);
        assert_eq!(
            summary.diagnostics[0].kind,
            WgrErrorKind::QuantitativeSampleFloor
        );
        assert_eq!(summary.diagnostics[0].work_unit.phenotype_id, "qt");
        assert_eq!(
            summary.diagnostics[0].example_detail.as_deref(),
            Some("Quantitative sample floor (n_complete=2 < min_qt_samples=3)")
        );
        assert_eq!(summary.failures[0].kind, WgrErrorKind::DegenerateNullModel);
        assert_eq!(summary.totals.work_units_planned, 1);
        assert_eq!(summary.totals.work_units_with_results, 0);
        assert_eq!(summary.totals.work_units_with_diagnostics, 1);
        assert_eq!(summary.totals.work_units_with_failures, 1);

        // Without the genuine failure, the same floor skip leaves status ok.
        let row = crate::runner::quantitative_floor_result(&skipped);
        assert!(row.offsets_rel_paths.is_empty());
        assert!(row.cpu_time_level_0_seconds.is_none());
        let floor_only =
            build_wgr_error_summary("AFR", &[], std::slice::from_ref(&row), &[], &[skipped])
                .expect("floor diagnostic");
        assert_eq!(floor_only.diagnostics.len(), 1);
        assert!(floor_only.failures.is_empty());
        let mut record = with_error_summary(cohort_record("AFR", &[]), floor_only);
        record.sample_set.phenotype_results.push(row);
        let envelope = written(report(vec![record]));
        assert_eq!(envelope["status"], "ok");
        assert_eq!(envelope["error_totals"]["work_units_with_diagnostics"], 1);
        assert_eq!(envelope["error_totals"]["work_units_with_failures"], 0);
    }

    #[test]
    fn merge_unions_failure_and_partial_convergence_across_cohorts() {
        let cohort_a = summary_with(2, 1, |builder| {
            builder.record_failure(
                WgrWorkUnit::new("A", "pheno_failed"),
                WgrErrorKind::L0PreprocessingFailed,
                Some("Singular covariate matrix".to_string()),
            );
        });
        let cohort_b = summary_with(3, 3, |builder| {
            builder.record_diagnostic(
                WgrWorkUnit::new("B", "pheno_partial"),
                WgrErrorKind::PartialConvergence,
                WgrErrorPayload::Convergence(L1ConvergenceMetadata {
                    n_non_converged_cells: 1,
                    n_step_halving_exhausted_cells: 0,
                    total_irls_iters: 40,
                }),
                None,
            );
        });

        let merged = merge_wgr_error_summaries([Some(&cohort_a), None, Some(&cohort_b)])
            .expect("merged summary has records");

        assert_eq!(merged.failures.len(), 1);
        assert_eq!(merged.diagnostics.len(), 1);
        assert!(merged.exceptions.is_empty());
        assert_eq!(
            merged.failures[0].work_unit,
            WgrWorkUnit::new("A", "pheno_failed")
        );
        assert_eq!(
            merged.diagnostics[0].work_unit,
            WgrWorkUnit::new("B", "pheno_partial")
        );
        assert!(matches!(
            merged.diagnostics[0].payload,
            WgrErrorPayload::Convergence(_)
        ));
        assert_eq!(merged.totals.work_units_planned, 5);
        assert_eq!(merged.totals.work_units_with_results, 4);
        assert_eq!(merged.totals.work_units_with_failures, 1);
        assert_eq!(merged.totals.work_units_with_diagnostics, 1);
        assert_eq!(
            merged
                .totals
                .failures_per_kind
                .get("l0_preprocessing_failed"),
            Some(&1)
        );
        assert_eq!(
            merged
                .totals
                .diagnostics_per_kind
                .get("partial_convergence"),
            Some(&1)
        );
    }

    #[test]
    fn merge_returns_none_when_every_cohort_is_clean() {
        assert!(merge_wgr_error_summaries([None, None]).is_none());
        let clean = SummaryBuilder::<WgrWorkUnit, WgrErrorKind, WgrErrorPayload>::new()
            .with_work_units_planned(2)
            .with_work_units_with_results(2)
            .finish();
        assert!(merge_wgr_error_summaries([Some(&clean)]).is_none());
    }

    fn cohort_record(sample_set_id: &str, phenotype_ids: &[&str]) -> CohortExportRecord {
        CohortExportRecord {
            sample_set: WgrSampleSetInputs {
                sample_set_id: sample_set_id.to_string(),
                sample_count: 0,
                intersected_sample_count: 0,
                phenotype_sample_counts: Vec::new(),
                output_partition_root: "memory://out".to_string(),
                sample_set_source_path: None,
                fold_assignments_rel_path: None,
                phenotype_results: Vec::new(),
                variant_qc: None,
                covariate_missingness: None,
            },
            timing: WgrTimingSummary {
                data_loading_seconds: Some(1.5),
                duration_level_0_seconds: None,
                duration_level_1_seconds: None,
                level0_block_duration_seconds_min: None,
                level0_block_duration_seconds_max: None,
                level0_block_duration_seconds_avg: None,
                shared_preprocess_time_seconds: None,
                shared_gram_time_seconds: None,
            },
            dimensions: None,
            reporting: WgrReporting {
                dropped_covariates: Vec::new(),
                error_summary: None,
            },
            parameters: WgrParameters {
                cv_folds: 5,
                variants_per_block: 1000,
                num_threads: 1,
                n_covariates: 0,
                write_mode: WriteMode::Overwrite.to_string(),
                covariate_list: None,
                gram_strategy: Some("Independent".to_string()),
                emit_fold_assignments: None,
                allow_missing_covariates: false,
                min_case_count: None,
                min_case_count_overrides: None,
                min_control_count: None,
                min_control_count_overrides: None,
                min_qt_samples: empiroar_core::phenotype::QUANTITATIVE_SAMPLE_FLOOR_DEFAULT,
            },
            inputs: WgrInputs {
                genotype_file_path: None,
                phenotype_file_path: None,
                covariate_file_path: None,
                output_path: "memory://out".to_string(),
                variant_list_sources: Vec::new(),
            },
            phenotype_ids_processed: phenotype_ids.iter().map(|id| id.to_string()).collect(),
            variant_list_source: None,
        }
    }

    fn report(records: Vec<CohortExportRecord>) -> RunReport<WgrRunMetadata> {
        wgr_run_report(records, GlobalSampleIntersection::default(), None).unwrap()
    }

    /// A valid report so the session can write a v3 sidecar. These tests
    /// assert the analysis payload, not the resolution entries.
    fn placeholder_report() -> empiroar_runtime::parameter_report::ParameterReport {
        empiroar_runtime::parameter_report::ParameterReportBuilder::new()
            .defaulted(
                "output_path",
                empiroar_runtime::parameter_report::ParameterKind::Input,
                serde_json::json!("memory://out"),
            )
            .expect("placeholder")
            .build()
            .expect("placeholder")
    }

    /// Terminal document the run session writes for `report`.
    fn written(report: RunReport<WgrRunMetadata>) -> serde_json::Value {
        let storage: Arc<dyn StorageBackend> = Arc::new(InMemoryStorageBackend::new());
        let annotations = RunAnnotations {
            run_id: Some(RunId::parse("bmi-v3").unwrap()),
            ..RunAnnotations::default()
        };
        RunSession::start(
            storage.clone(),
            WGR_RUN,
            annotations,
            "memory://out",
            WriteMode::ErrorIfExists,
        )
        .unwrap()
        .with_parameter_report(placeholder_report())
        .run(
            |_| Ok::<_, Box<dyn std::error::Error>>(((), report)),
            || empty_payload("memory://out"),
        )
        .unwrap();
        read_run_metadata(storage.as_ref(), "memory://out", WGR_RUN, "bmi-v3").unwrap()
    }

    fn with_error_summary(
        mut record: CohortExportRecord,
        summary: WgrErrorSummary,
    ) -> CohortExportRecord {
        record.reporting.error_summary = Some(summary);
        record
    }

    #[test]
    fn report_concatenates_cohorts_and_unions_phenotype_ids_in_order() {
        let envelope = written(report(vec![
            cohort_record("EUR", &["bmi", "ldl"]),
            cohort_record("AFR", &["ldl", "hdl"]),
        ]));
        let payload = &envelope["analysis_specific"];
        assert_eq!(payload["sample_set_ids"], serde_json::json!(["EUR", "AFR"]));
        assert_eq!(payload["sample_sets"][1]["sample_set_id"], "AFR");
        assert_eq!(
            payload["phenotype_ids_processed"],
            serde_json::json!(["bmi", "ldl", "hdl"])
        );
        assert_eq!(payload["data_loading_seconds"], 1.5);
        assert_eq!(payload["parameters"]["write_mode"], "overwrite");
        assert_eq!(envelope["analysis_type"], "wgr");
        assert_eq!(envelope["status"], "ok");
    }

    #[test]
    fn report_rejects_a_run_without_cohorts() {
        let err = wgr_run_report(Vec::new(), GlobalSampleIntersection::default(), None)
            .expect_err("no cohort records is not a run");
        assert!(err.to_string().contains("no cohorts"), "{err}");
    }

    #[test]
    fn report_is_completed_with_failures_when_work_units_failed() {
        let failed = summary_with(2, 1, |builder| {
            builder.record_failure(
                WgrWorkUnit::new("AFR", "hdl"),
                WgrErrorKind::L0PreprocessingFailed,
                Some("Singular covariate matrix".to_string()),
            );
        });
        let envelope = written(report(vec![
            cohort_record("EUR", &["bmi"]),
            with_error_summary(cohort_record("AFR", &["hdl"]), failed),
        ]));
        assert_eq!(envelope["status"], "completed_with_failures");
        assert_eq!(envelope["error_totals"]["work_units_with_failures"], 1);
        assert_eq!(
            envelope["analysis_specific"]["error_summary"]["failures"][0]["work_unit"]
                ["sample_set_id"],
            "AFR"
        );
    }

    #[test]
    fn report_is_ok_when_diagnostics_only() {
        let partial = summary_with(2, 2, |builder| {
            builder.record_diagnostic(
                WgrWorkUnit::new("EUR", "bmi"),
                WgrErrorKind::PartialConvergence,
                WgrErrorPayload::Convergence(L1ConvergenceMetadata {
                    n_non_converged_cells: 1,
                    n_step_halving_exhausted_cells: 0,
                    total_irls_iters: 40,
                }),
                None,
            );
        });
        let envelope = written(report(vec![with_error_summary(
            cohort_record("EUR", &["bmi"]),
            partial,
        )]));
        assert_eq!(envelope["status"], "ok");
        assert_eq!(envelope["error_totals"]["work_units_with_diagnostics"], 1);
        assert_eq!(envelope["error_totals"]["work_units_with_failures"], 0);
    }

    fn empty_payload(output: &str) -> WgrRunMetadata {
        failed_run_payload(
            WgrInputs {
                genotype_file_path: None,
                phenotype_file_path: None,
                covariate_file_path: None,
                output_path: output.to_string(),
                variant_list_sources: Vec::new(),
            },
            WgrRunSettings {
                num_threads: 1,
                variants_per_block: 1,
                write_mode: WriteMode::Overwrite,
                covariate_list: None,
                gram_strategy: crate::GramStrategy::default(),
                emit_fold_assignments: false,
                allow_missing_covariates: false,
                min_case_count: None,
                min_case_count_overrides: None,
                min_control_count: None,
                min_control_count_overrides: None,
                min_qt_samples: empiroar_core::phenotype::QUANTITATIVE_SAMPLE_FLOOR_DEFAULT,
            },
        )
    }

    #[test]
    fn failed_run_payload_records_configured_settings() {
        let payload = empty_payload("out");
        let json = serde_json::to_value(&payload).unwrap();
        assert_eq!(
            json["parameters"]["gram_strategy"],
            format!("{:?}", crate::GramStrategy::default())
        );
        assert!(json["parameters"].get("emit_fold_assignments").is_none());
        assert_eq!(json["parameters"]["write_mode"], "overwrite");
    }

    #[test]
    fn failed_run_payload_keeps_the_covariate_flag_and_case_gate() {
        let payload = failed_run_payload(
            WgrInputs {
                genotype_file_path: None,
                phenotype_file_path: None,
                covariate_file_path: Some("cov.parquet".to_string()),
                output_path: "out".to_string(),
                variant_list_sources: Vec::new(),
            },
            WgrRunSettings {
                num_threads: 1,
                variants_per_block: 1,
                write_mode: WriteMode::Overwrite,
                covariate_list: None,
                gram_strategy: crate::GramStrategy::default(),
                emit_fold_assignments: false,
                allow_missing_covariates: true,
                min_case_count: Some(20),
                min_case_count_overrides: Some(std::collections::BTreeMap::from([(
                    "EUR".to_string(),
                    0,
                )])),
                min_control_count: Some(40),
                min_control_count_overrides: Some(std::collections::BTreeMap::from([(
                    "AFR".to_string(),
                    0,
                )])),
                min_qt_samples: 10,
            },
        );
        let json = serde_json::to_value(&payload).unwrap();
        assert_eq!(json["parameters"]["allow_missing_covariates"], true);
        assert_eq!(json["parameters"]["min_case_count"], 20);
        assert_eq!(json["parameters"]["min_case_count_overrides"]["EUR"], 0);
        assert_eq!(json["parameters"]["min_control_count"], 40);
        assert_eq!(json["parameters"]["min_control_count_overrides"]["AFR"], 0);
        assert!(serde_json::to_value(failed_run_payload(
            WgrInputs {
                genotype_file_path: None,
                phenotype_file_path: None,
                covariate_file_path: None,
                output_path: "out".to_string(),
                variant_list_sources: Vec::new(),
            },
            WgrRunSettings {
                num_threads: 1,
                variants_per_block: 1,
                write_mode: WriteMode::Overwrite,
                covariate_list: None,
                gram_strategy: crate::GramStrategy::default(),
                emit_fold_assignments: false,
                allow_missing_covariates: false,
                min_case_count: None,
                min_case_count_overrides: None,
                min_control_count: None,
                min_control_count_overrides: None,
                min_qt_samples: empiroar_core::phenotype::QUANTITATIVE_SAMPLE_FLOOR_DEFAULT,
            },
        ))
        .unwrap()["parameters"]
            .get("min_control_count")
            .is_none());
    }

    fn golden_phenotype(
        phenotype_id: &str,
        status: crate::WgrPhenotypeRunStatus,
    ) -> crate::entities::WgrPhenotypeResult {
        let completed = matches!(
            status,
            crate::WgrPhenotypeRunStatus::Ok | crate::WgrPhenotypeRunStatus::OkWithCaveat
        );
        let mut offsets = indexmap::IndexMap::new();
        if completed {
            offsets.insert("1".to_string(), format!("loco/{phenotype_id}/chr1.parquet"));
            offsets.insert(
                "21".to_string(),
                format!("loco/{phenotype_id}/chr21.parquet"),
            );
        }
        crate::entities::WgrPhenotypeResult {
            phenotype_id: phenotype_id.to_string(),
            status,
            n_non_null_samples: 900,
            n_cases: Some(200),
            n_controls: Some(700),
            offsets_rel_paths: offsets,
            level0_cache_rel_paths: completed.then(|| vec!["cache/l0_block0.parquet".to_string()]),
            cpu_time_level_0_seconds: completed.then_some(3.5),
            cpu_time_gram_matrix_seconds: completed.then_some(1.25),
            cpu_time_preprocess_seconds: completed.then_some(0.5),
            duration_level_1_seconds: completed.then_some(2.0),
            error_message: (!completed).then(|| "Singular covariate matrix".to_string()),
            error_stage: (!completed).then(|| "preprocessing".to_string()),
            missingness_rate: Some(0.1),
            valid_per_fold: vec![180, 180, 180, 180, 180],
            missing_per_fold: vec![20, 20, 20, 20, 20],
            dimensions: Some(crate::entities::PhenotypeDimensions {
                n_valid_samples: 900,
                n_missing_samples: 100,
                projection_xt_shape: [3, 900],
            }),
            convergence: completed.then_some(L1ConvergenceMetadata {
                n_non_converged_cells: 1,
                n_step_halving_exhausted_cells: 0,
                total_irls_iters: 40,
            }),
        }
    }

    fn golden_cohort(sample_set_id: &str, error_summary: WgrErrorSummary) -> CohortExportRecord {
        let mut record = cohort_record(sample_set_id, &["t2d", "cad"]);
        record.sample_set = WgrSampleSetInputs {
            sample_set_id: sample_set_id.to_string(),
            sample_count: 1000,
            intersected_sample_count: 950,
            phenotype_sample_counts: vec![PhenotypeSampleCounts {
                phenotype_id: "t2d".to_string(),
                non_null_count: 900,
                n_cases: Some(200),
                n_controls: Some(700),
            }],
            output_partition_root: format!("/results/wgr/sample_set_id={sample_set_id}"),
            sample_set_source_path: Some(format!("/data/{sample_set_id}.txt")),
            fold_assignments_rel_path: Some(format!(
                "fold_assignments/fold_assignments__{sample_set_id}.tsv"
            )),
            phenotype_results: vec![
                golden_phenotype("t2d", crate::WgrPhenotypeRunStatus::OkWithCaveat),
                golden_phenotype("cad", crate::WgrPhenotypeRunStatus::Failed),
            ],
            variant_qc: Some(crate::entities::WgrVariantQcMetadata {
                configured_thresholds: crate::entities::WgrVariantQcThresholdsMetadata {
                    min_mac: Some(10),
                    max_mac: None,
                    min_maf: Some(0.01),
                    max_maf: None,
                    max_missing: Some(0.1),
                    variant_list_present: true,
                    variant_list_source: Some("file".to_string()),
                    variant_list_variant_count: Some(500),
                },
                stats: Some(crate::entities::WgrVariantQcFilterStatsMetadata {
                    total_input: 600,
                    passed: 450,
                    rejected_by_min_mac: 50,
                    rejected_by_max_mac: 0,
                    rejected_by_min_maf: 20,
                    rejected_by_max_maf: 0,
                    rejected_by_max_missing: 30,
                    rejected_by_allowlist: 50,
                }),
            }),
            covariate_missingness: None,
        };
        record.timing = WgrTimingSummary {
            data_loading_seconds: Some(1.5),
            duration_level_0_seconds: Some(6.0),
            duration_level_1_seconds: Some(4.0),
            level0_block_duration_seconds_min: Some(0.2),
            level0_block_duration_seconds_max: Some(0.9),
            level0_block_duration_seconds_avg: Some(0.5),
            shared_preprocess_time_seconds: Some(1.0),
            shared_gram_time_seconds: Some(2.0),
        };
        record.dimensions = Some(crate::entities::Level0Dimensions {
            n_union_samples: 1000,
            n_covariates: 3,
            n_folds: 5,
            n_lambdas: 5,
            n_blocks: 4,
            variants_per_block: 500,
            n_level0_features: 20,
            gram_matrix_shape: [500, 500],
            genotype_block_shape: [1000, 500],
            projection_xt_shape: [3, 1000],
            genotype_block_bytes: 4_000_000,
            gram_matrix_bytes: 2_000_000,
        });
        record.reporting = WgrReporting {
            dropped_covariates: vec!["PC20".to_string()],
            error_summary: Some(error_summary),
        };
        record.parameters = WgrParameters {
            cv_folds: 5,
            variants_per_block: 500,
            num_threads: 8,
            n_covariates: 3,
            write_mode: WriteMode::ErrorIfExists.to_string(),
            covariate_list: Some(vec![
                "age".to_string(),
                "sex".to_string(),
                "PC1".to_string(),
            ]),
            gram_strategy: Some("SharedCorrected".to_string()),
            emit_fold_assignments: Some(true),
            allow_missing_covariates: false,
            min_case_count: None,
            min_case_count_overrides: None,
            min_control_count: None,
            min_control_count_overrides: None,
            min_qt_samples: empiroar_core::phenotype::QUANTITATIVE_SAMPLE_FLOOR_DEFAULT,
        };
        record.inputs = WgrInputs {
            genotype_file_path: Some("/data/cohort.roar".to_string()),
            phenotype_file_path: Some("/data/phenotypes.parquet".to_string()),
            covariate_file_path: Some("/data/covariates.parquet".to_string()),
            output_path: "/results/wgr".to_string(),
            variant_list_sources: Vec::new(),
        };
        record
    }

    #[test]
    fn wgr_golden_sidecars() {
        use empiroar_repos::sample_intersection::InputSampleCounts;

        let cohort_summary = |sample_set_id: &str| {
            summary_with(2, 1, |builder| {
                builder.record_failure(
                    WgrWorkUnit::new(sample_set_id, "cad"),
                    WgrErrorKind::L0PreprocessingFailed,
                    Some("Singular covariate matrix".to_string()),
                );
                builder.record_diagnostic(
                    WgrWorkUnit::new(sample_set_id, "t2d"),
                    WgrErrorKind::PartialConvergence,
                    WgrErrorPayload::Convergence(L1ConvergenceMetadata {
                        n_non_converged_cells: 1,
                        n_step_halving_exhausted_cells: 0,
                        total_irls_iters: 40,
                    }),
                    None,
                );
            })
        };
        let intersection = GlobalSampleIntersection {
            before_intersection: InputSampleCounts {
                genotype: 2000,
                covariate: 1950,
            },
            per_phenotype: vec![PhenotypeSampleCounts {
                phenotype_id: "t2d".to_string(),
                non_null_count: 1800,
                n_cases: Some(400),
                n_controls: Some(1400),
            }],
            intersected_count: 1900,
        };
        let report = wgr_run_report(
            vec![
                golden_cohort("AFR", cohort_summary("AFR")),
                golden_cohort("EUR", cohort_summary("EUR")),
            ],
            intersection,
            Some(ResourceProfileSummary {
                mem_resident_min_gib: 1.0,
                mem_resident_max_gib: 4.0,
                mem_resident_mean_gib: 2.5,
                cpu_min_pct: 10.0,
                cpu_max_pct: 90.0,
                cpu_mean_pct: 55.0,
            }),
        )
        .unwrap();
        let golden = Golden::new(
            "wgr",
            WGR_RUN,
            include_str!("../../empiroar/schemas/wgr_run_metadata.schema.json"),
        )
        .with_parameter_report(
            crate::parameter_report::parameter_report(
                &crate::run::SimpleWgrConfig {
                    genetic_data_path: "g.roar".to_string(),
                    phenotype_data_path: "p.parquet".to_string(),
                    covariate_data_path: "c.parquet".to_string(),
                    output_path: "/tmp/out".to_string(),
                    num_threads: 8,
                    target_phenotypes: vec!["t2d".to_string()],
                    chromosomes: Vec::new(),
                    block_size: 500,
                    prefetch_depth: 0,
                    phenotype_batch_size: None,
                    enable_level0_caching: false,
                    level0_cache_dir: None,
                    force_recompute_level0: false,
                    trait_type: None,
                    sample_set_id: "EUR".to_string(),
                    sample_set_config: None,
                    sample_sets: Vec::new(),
                    variants: None,
                    variant_qc: empiroar_variant_ops::VariantQcCliPolicy::default(),
                    covariate_list: Some(vec!["age".to_string(), "sex".to_string()]),
                    allow_missing_covariates: false,
                    write_mode: WriteMode::Overwrite,
                    annotations: empiroar_runtime::run_metadata::RunAnnotations::default(),
                    gram_strategy: crate::GramStrategy::default(),
                    emit_fold_assignments: true,
                    load_fold_assignments_path: None,
                    resource_profile_enabled: false,
                    resource_profile_interval_seconds: 10.0,
                    resource_profile_output_timeseries: None,
                    sample_id_column: "person_id".to_string(),
                    level0_schedule: crate::entities::Level0Schedule::InMemory,
                    quantitative_sample_floor:
                        empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(),
                },
                &empiroar_core::phenotype::CaseCountGate::off(),
                &std::collections::BTreeSet::new(),
                empiroar_runtime::parameter_report::ParameterSource::Cli,
                false,
            )
            .expect("wgr report"),
        );
        let completed = golden.completed(report);
        let failed = golden.failed(|| {
            failed_run_payload(
                golden_cohort("EUR", cohort_summary("EUR")).inputs,
                WgrRunSettings {
                    num_threads: 8,
                    variants_per_block: 500,
                    write_mode: WriteMode::Overwrite,
                    covariate_list: Some(vec!["age".to_string(), "sex".to_string()]),
                    gram_strategy: crate::GramStrategy::default(),
                    emit_fold_assignments: true,
                    allow_missing_covariates: false,
                    min_case_count: None,
                    min_case_count_overrides: None,
                    min_control_count: None,
                    min_control_count_overrides: None,
                    min_qt_samples: empiroar_core::phenotype::QUANTITATIVE_SAMPLE_FLOOR_DEFAULT,
                },
            )
        });
        assert_eq!(completed["status"], "completed_with_failures");
        // Decode the public status values from the checked golden output
        // rather than round-tripping a hand-built enum in isolation.
        let phenotypes = &completed["analysis_specific"]["sample_sets"][0]["phenotype_results"];
        for (i, expected) in [
            WgrPhenotypeRunStatus::OkWithCaveat,
            WgrPhenotypeRunStatus::Failed,
        ]
        .into_iter()
        .enumerate()
        {
            let actual =
                serde_json::from_value::<WgrPhenotypeRunStatus>(phenotypes[i]["status"].clone())
                    .unwrap();
            assert_eq!(actual, expected);
        }
        assert_eq!(
            failed["analysis_specific"]["parameters"]["write_mode"],
            "overwrite"
        );
    }

    fn gated(phenotype_id: &str, n_cases: u32) -> GatedPhenotype {
        GatedPhenotype {
            phenotype_id: phenotype_id.to_string(),
            n_cases,
            n_controls: 840,
            side: empiroar_core::phenotype::BinaryCountGateSide::Case,
            case_threshold: Some(empiroar_core::phenotype::ResolvedThreshold {
                value: 10,
                source: empiroar_core::phenotype::ThresholdSource::Global,
            }),
            control_threshold: None,
        }
    }

    /// Counting the skip row and `gated_phenotypes` would double the planned total.
    #[test]
    fn a_gated_phenotype_is_planned_work_with_no_result() {
        let results = [golden_phenotype("t2d", crate::WgrPhenotypeRunStatus::Ok)];
        let summary = build_wgr_error_summary("EUR", &[], &results, &[gated("rare", 3)], &[])
            .expect("a gated pair records a diagnostic");

        assert_eq!(summary.totals.work_units_planned, 2);
        assert_eq!(summary.totals.work_units_with_results, 1);

        let mut skip = golden_phenotype("rare", crate::WgrPhenotypeRunStatus::InsufficientCases);
        skip.n_cases = Some(3);
        skip.n_controls = Some(840);
        let with_row = build_wgr_error_summary(
            "EUR",
            &[],
            &[results[0].clone(), skip],
            &[gated("rare", 3)],
            &[],
        )
        .expect("the skip row and the gated list are the same work unit");
        assert_eq!(with_row.totals.work_units_planned, 2);
        assert_eq!(with_row.totals.work_units_with_results, 1);
        assert!(summary.failures.is_empty());
        let insufficient: Vec<_> = summary
            .diagnostics
            .iter()
            .filter(|record| record.kind == WgrErrorKind::InsufficientCases)
            .collect();
        assert_eq!(insufficient.len(), 1);
        assert_eq!(insufficient[0].work_unit.phenotype_id, "rare");
        assert_eq!(insufficient[0].work_unit.sample_set_id, "EUR");
        assert!(matches!(
            insufficient[0].payload,
            WgrErrorPayload::CaseCountGate {
                n_cases: 3,
                threshold: Some(10),
                ..
            }
        ));
    }

    /// The cohort that produced no offsets at all: every diagnostic is still
    /// reported and nothing is a failure, which is what keeps the run's
    /// status `ok` rather than `completed_with_failures`.
    #[test]
    fn an_all_gated_cohort_reports_diagnostics_and_no_failures() {
        let summary =
            build_wgr_error_summary("AFR", &[], &[], &[gated("rare", 3), gated("rarer", 1)], &[])
                .expect("an all-gated cohort still carries its diagnostics");

        assert_eq!(summary.totals.work_units_planned, 2);
        assert_eq!(summary.totals.work_units_with_results, 0);
        assert!(summary.failures.is_empty());
        assert_eq!(summary.diagnostics.len(), 2);
        assert!(summary
            .diagnostics
            .iter()
            .all(|record| record.kind == WgrErrorKind::InsufficientCases));
    }

    /// Mixed gated-plus-failed is the combination that decides sidecar
    /// status: the skip must not suppress the failure, and the failure must
    /// not turn the skip into one.
    #[test]
    fn a_gated_skip_does_not_absorb_a_real_failure() {
        let failed = [WgrFailedPhenotype {
            phenotype_id: "empty".to_string(),
            stage: crate::entities::WgrStage::Preprocessing,
            error: WgrError::InvalidInput("no finite values".to_string()),
        }];
        let results = [golden_phenotype(
            "empty",
            crate::WgrPhenotypeRunStatus::Failed,
        )];
        let summary = build_wgr_error_summary("AFR", &failed, &results, &[gated("rare", 3)], &[])
            .expect("a failure and a skip both record");

        assert_eq!(summary.totals.work_units_planned, 2);
        assert_eq!(summary.totals.work_units_with_results, 0);
        assert_eq!(summary.failures.len(), 1);
        assert_eq!(summary.failures[0].work_unit.phenotype_id, "empty");
        assert_eq!(
            summary
                .diagnostics
                .iter()
                .filter(|record| record.kind == WgrErrorKind::InsufficientCases)
                .count(),
            1
        );
    }
}
