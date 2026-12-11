//! Phenotype-chunk timings and the finished-run report.
//!
//! [`phenotype_timings_for`] is the only filter a scored phenotype passes
//! through, shared by a finished report and a failed document. The report
//! folds sample-set stats, timings, and the error summary into
//! [`GwasRunMetadata`].

use log::{debug, warn};
use serde::{Deserialize, Serialize};

use empiroar_repos::sample_intersection::PhenotypeSampleCounts;
use empiroar_runtime::run_metadata::{EnvelopeErrorTotals, RunReport};

use super::qc::SampleSetInput;
use super::strategy::{GwasMetadataInputs, GwasRunArtifacts, GwasRunSettings};
use super::{GwasParameters, GwasRunMetadata, SchedulingMetadata, EFFECT_ALLELE_ORIENTATION_ALT};
use crate::entities::{PhenotypeRegressionStats, RegressionStatistics};
/// One phenotype's summed chunk worker time inside one sample set.
///
/// `chunk_worker_seconds` is the sum of per-task elapsed seconds over the
/// phenotype-major tasks across workers. It is neither CPU time nor wall
/// time: each task's elapsed time includes preemption, lock waits, and page
/// faults. Only binary phenotype-major scoring tasks are timed; quantitative
/// phenotypes, null-model fitting, and bundle construction are excluded.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PhenotypeTiming {
    pub phenotype_id: String,
    pub chunk_worker_seconds: f64,
}

/// Per-sample-set metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SampleSetMetadata {
    /// Sample set identifier
    pub sample_set_id: String,
    /// Number of samples in this set (after intersection with genotype master)
    pub sample_count: usize,
    /// Raw count of samples in the FAM/sample file (before intersection with genotype)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_sample_count: Option<usize>,
    /// Samples from this set that survived the global three-way intersection
    pub intersected_sample_count: usize,
    /// Per-phenotype non-null/case/control counts within this ancestry's intersected samples
    pub phenotype_sample_counts: Vec<PhenotypeSampleCounts>,
    /// Path to sample set source file (FAM or sample list)
    pub sample_set_source_path: Option<String>,
    /// Whether LOCO offsets were used for this sample set
    pub loco_used: bool,
    /// Resolved LOCO root path for this sample set
    pub loco_root_resolved_path: Option<String>,
    /// Number of result rows written for this sample set
    pub results_count: u64,
    /// Number of result files written for this sample set
    pub results_file_count: u64,
    /// Output partition root for this sample set
    pub output_partition_root: String,
    /// Regression statistics (counts and timing per regression type)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub regression_stats: Option<RegressionStatistics>,
    /// Summed per-task elapsed (worker) seconds of binary phenotype-major
    /// scoring tasks for this sample set, sorted by phenotype id. Absent when
    /// the scan recorded no phenotype chunks. A phenotype that occupied every
    /// worker reports about `num_threads` times its wall time, so the total
    /// can exceed `regression_stats.processing_time_seconds`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub phenotype_timings: Vec<PhenotypeTiming>,
    /// Rows written per phenotype by terminal regression type, sorted by
    /// phenotype id. Their `results_count` values sum to this sample set's
    /// `results_count`; their counters sum to `regression_stats` when present.
    /// Absent when this sample set wrote no rows, and on a document written
    /// before the field.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub phenotype_stats: Vec<PhenotypeRegressionStats>,
    /// Covariate completeness facts for this sample set. Present when a
    /// covariate file was used; omitted for intercept-only runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariate_missingness: Option<empiroar_repos::covariate_repo::CovariateMissingnessMetadata>,
}

/// Above this, a phenotype-chunk sum is treated as corrupt and omitted.
/// About 31,688 years; far above any real run, enough to reject `1e20`.
const PHENOTYPE_CHUNK_SECONDS_MAX: f64 = 1e12;

/// Sorted phenotype-chunk timings for one sample set. Non-finite, negative,
/// and values above `1e12` seconds are dropped. An empty map is an empty
/// vec, which the sidecar omits.
///
/// The lookup is the sample-set id on both sides. A no-sample-set run writes
/// the sidecar row as `"all_samples"` and records chunk time under that same
/// id. A recorded key `"default"` is not attached to an `"all_samples"` row.
fn phenotype_timings_for(
    sample_set_id: &str,
    recorded: Option<&std::collections::HashMap<String, std::collections::HashMap<String, f64>>>,
) -> Vec<PhenotypeTiming> {
    let Some(by_sample_set) = recorded else {
        return Vec::new();
    };
    let Some(phenotypes) = by_sample_set.get(sample_set_id) else {
        return Vec::new();
    };
    let mut timings: Vec<PhenotypeTiming> = phenotypes
        .iter()
        .filter(|(_, seconds)| {
            seconds.is_finite() && **seconds >= 0.0 && **seconds <= PHENOTYPE_CHUNK_SECONDS_MAX
        })
        .map(|(phenotype_id, seconds)| PhenotypeTiming {
            phenotype_id: phenotype_id.clone(),
            chunk_worker_seconds: *seconds,
        })
        .collect();
    timings.sort_by(|a, b| a.phenotype_id.cmp(&b.phenotype_id));
    timings
}

/// Sample-set rows for a failed document. Inputs supply identity; timings
/// attach through [`phenotype_timings_for`]. A timing key with no input still
/// gets a row so the scored phenotype is not dropped.
pub(crate) fn failed_sample_sets_with_timings(
    sample_set_inputs: &[SampleSetInput],
    phenotype_chunk_seconds: Option<
        &std::collections::HashMap<String, std::collections::HashMap<String, f64>>,
    >,
) -> Vec<SampleSetMetadata> {
    let mut rows: Vec<SampleSetMetadata> = sample_set_inputs
        .iter()
        .map(|input| SampleSetMetadata {
            phenotype_timings: phenotype_timings_for(&input.sample_set_id, phenotype_chunk_seconds),
            sample_set_id: input.sample_set_id.clone(),
            sample_count: input.sample_count,
            file_sample_count: input.file_sample_count,
            intersected_sample_count: input.intersected_sample_count,
            phenotype_sample_counts: input.phenotype_sample_counts.clone(),
            sample_set_source_path: input.sample_set_source_path.clone(),
            loco_used: input.loco_root_resolved_path.is_some(),
            loco_root_resolved_path: input.loco_root_resolved_path.clone(),
            results_count: 0,
            results_file_count: 0,
            output_partition_root: input.output_partition_root.clone(),
            regression_stats: None,
            phenotype_stats: Vec::new(),
            covariate_missingness: input.covariate_missingness.clone(),
        })
        .collect();
    if let Some(recorded) = phenotype_chunk_seconds {
        for sample_set_id in recorded.keys() {
            let already = rows.iter().any(|row| row.sample_set_id == *sample_set_id);
            if already {
                continue;
            }
            let phenotype_timings = phenotype_timings_for(sample_set_id, phenotype_chunk_seconds);
            if phenotype_timings.is_empty() {
                continue;
            }
            rows.push(SampleSetMetadata {
                sample_set_id: sample_set_id.clone(),
                sample_count: 0,
                file_sample_count: None,
                intersected_sample_count: 0,
                phenotype_sample_counts: Vec::new(),
                sample_set_source_path: None,
                loco_used: false,
                loco_root_resolved_path: None,
                results_count: 0,
                results_file_count: 0,
                output_partition_root: String::new(),
                regression_stats: None,
                phenotype_timings,
                phenotype_stats: Vec::new(),
                covariate_missingness: None,
            });
        }
    }
    rows
}

/// The terminal report of a run that finished: the payload with nested
/// per-sample-set stats, the resource profile, and the error totals that
/// derive `ok` vs `completed_with_failures`.
pub fn gwas_run_report(inputs: GwasMetadataInputs) -> RunReport<GwasRunMetadata> {
    const IMPLAUSIBLE_TIMING_MULTIPLIER: f64 = 2.0;

    fn sanitize_sample_set_timing(
        sample_set_id: &str,
        source: &str,
        timing_seconds: f64,
        run_duration_seconds: f64,
    ) -> Option<f64> {
        if !timing_seconds.is_finite() || timing_seconds < 0.0 {
            warn!(
                "Ignoring invalid processing_time_seconds for sample set '{}' from {}: {}",
                sample_set_id, source, timing_seconds
            );
            return None;
        }
        if run_duration_seconds.is_finite()
            && run_duration_seconds > 0.0
            && timing_seconds > run_duration_seconds * IMPLAUSIBLE_TIMING_MULTIPLIER
        {
            warn!(
                "processing_time_seconds for sample set '{}' from {} looks implausible relative to run duration: {:.3}s vs run {:.3}s",
                sample_set_id, source, timing_seconds, run_duration_seconds
            );
        }
        Some(timing_seconds)
    }

    let GwasMetadataInputs {
        settings,
        metrics,
        artifacts,
        reporting,
        global_sample_intersection,
    } = inputs;
    let GwasRunSettings {
        output_root,
        paths,
        processing,
        output,
        consistent_test_type,
        resolved_strategy,
        scheduling,
    } = settings;

    let GwasRunArtifacts {
        mut run_stats,
        sample_set_inputs,
        sample_set_timings,
        phenotype_chunk_seconds,
        compacted_file_counts,
    } = artifacts;

    if let Some(counts) = compacted_file_counts.as_ref() {
        run_stats.override_file_counts(counts);
    }

    let duration_seconds = metrics.compute_seconds;

    // Build sample set metadata by merging inputs with stats. Skipped
    // sample sets (zero samples or no LOCO phenotypes) won't appear in
    // `run_stats.sample_set_stats` but may still have timing data
    // recorded. Priority for `processing_time_seconds`:
    //   1. `sample_set_timings` (authoritative, from
    //      `StreamingGwasRunner`)
    //   2. `stats.processing_time_seconds` (fallback if timing map not
    //      provided)
    let mut stats_by_sample_set: std::collections::HashMap<
        String,
        crate::results_repo::SampleSetStats,
    > = std::mem::take(&mut run_stats.sample_set_stats)
        .into_iter()
        .map(|stats| (stats.sample_set_id.clone(), stats))
        .collect();
    let sample_sets: Vec<SampleSetMetadata> = sample_set_inputs
        .into_iter()
        .map(|input| {
            let stats = stats_by_sample_set.remove(&input.sample_set_id);

            let regression_stats = if let Some(s) = stats.as_ref() {
                let timing = sample_set_timings
                    .as_ref()
                    .and_then(|t| t.get(&input.sample_set_id).copied())
                    .and_then(|t| {
                        sanitize_sample_set_timing(
                            &input.sample_set_id,
                            "sample_set_timings",
                            t,
                            duration_seconds,
                        )
                    })
                    .or_else(|| {
                        sanitize_sample_set_timing(
                            &input.sample_set_id,
                            "run_stats.sample_set_stats",
                            s.processing_time_seconds,
                            duration_seconds,
                        )
                    })
                    .unwrap_or(0.0);

                Some(RegressionStatistics {
                    counts: s.counts(),
                    processing_time_seconds: timing,
                })
                .filter(|r| r.has_regressions() || r.processing_time_seconds > 0.0)
            } else if let Some(ref timings) = sample_set_timings {
                timings.get(&input.sample_set_id).and_then(|&timing| {
                    let timing = sanitize_sample_set_timing(
                        &input.sample_set_id,
                        "sample_set_timings",
                        timing,
                        duration_seconds,
                    )?;
                    if timing > 0.0 {
                        Some(RegressionStatistics {
                            counts: Default::default(),
                            processing_time_seconds: timing,
                        })
                    } else {
                        None
                    }
                })
            } else {
                None
            };

            let (results_count, results_file_count, phenotype_stats) = stats
                .map_or((0, 0, Vec::new()), |s| {
                    (s.results_count(), s.results_file_count, s.phenotype_stats)
                });
            let phenotype_timings =
                phenotype_timings_for(&input.sample_set_id, phenotype_chunk_seconds.as_ref());

            SampleSetMetadata {
                sample_set_id: input.sample_set_id,
                sample_count: input.sample_count,
                file_sample_count: input.file_sample_count,
                intersected_sample_count: input.intersected_sample_count,
                phenotype_sample_counts: input.phenotype_sample_counts,
                sample_set_source_path: input.sample_set_source_path,
                loco_used: input.loco_root_resolved_path.is_some(),
                loco_root_resolved_path: input.loco_root_resolved_path,
                results_count,
                results_file_count,
                output_partition_root: input.output_partition_root,
                regression_stats,
                phenotype_timings,
                phenotype_stats,
                covariate_missingness: input.covariate_missingness,
            }
        })
        .collect();

    #[cfg(feature = "otel")]
    {
        let mut total_processing_seconds = 0.0f64;
        for ss in &sample_sets {
            if let Some(ref rs) = ss.regression_stats {
                let t = rs.processing_time_seconds;
                if t > 0.0 {
                    empiroar_runtime::telemetry::record_gwas_metadata_sample_set_processing_time(
                        &ss.sample_set_id,
                        t,
                    );
                    total_processing_seconds += t;
                }
            }
        }
        if total_processing_seconds > 0.0 {
            empiroar_runtime::telemetry::record_gwas_metadata_total_processing_time(
                total_processing_seconds,
            );
        }
    }

    let error_summary = reporting.error_summary.and_then(|s| {
        if s.has_records() || s.totals.work_units_planned > 0 {
            Some(s)
        } else {
            None
        }
    });

    let phenotype_ids_processed: Vec<String> =
        run_stats.phenotype_ids_processed.into_iter().collect();

    let parameters = GwasParameters::new(
        processing,
        output,
        consistent_test_type,
        reporting.covariate_list,
    );

    let sample_set_ids: Vec<String> = sample_sets
        .iter()
        .map(|s| s.sample_set_id.clone())
        .collect();

    let results_file_count: u64 = sample_sets.iter().map(|s| s.results_file_count).sum();

    let metadata = GwasRunMetadata {
        global_sample_intersection,
        inputs: paths.into_inputs(output_root),
        parameters,
        total_results_count: run_stats.total_results_count,
        variants_processed_count: metrics.variants_processed_count,
        phenotype_ids_processed,
        sample_set_ids,
        results_file_count,
        sample_sets,
        error_summary,
        gated_sample_sets: reporting.gated_sample_sets,
        dropped_covariates: reporting.dropped_covariates,
        variant_filtering: reporting.variant_filtering,
        covariate_preflight: reporting.covariate_preflight,
        // Emit is ALT-oriented: the BT and QT emit paths both re-orient every
        // beta/OR/contingency cell to the stored ALT allele at the finalize seam,
        // so runs stamp "alt".
        effect_allele_orientation: EFFECT_ALLELE_ORIENTATION_ALT.to_string(),
        resolved_strategy,
        scheduling: scheduling.map(|estimated| {
            SchedulingMetadata::new(
                estimated,
                reporting.executed_slices,
                reporting.resource_profile.as_ref(),
            )
        }),
        error_message: None,
    };

    if log::log_enabled!(log::Level::Debug) {
        if let Ok(pretty_json) = serde_json::to_string_pretty(&metadata) {
            debug!("GWAS run metadata payload:\n{}", pretty_json);
        }
    }

    let error_totals = metadata
        .error_summary
        .as_ref()
        .map(|s| EnvelopeErrorTotals::from(&s.totals));
    metadata
        .into_report()
        .with_resource_profile(reporting.resource_profile)
        .with_error_totals(error_totals)
}
