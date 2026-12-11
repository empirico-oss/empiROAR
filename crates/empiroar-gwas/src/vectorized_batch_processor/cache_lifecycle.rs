//! Sample-set timing reports and the pass-end cache clear.
//!
//! Clearing one sample set drops that set's cache entries and reports its
//! accumulated test timing. Other sample sets stay. Pointer identity of the
//! remaining cache keys is unchanged.

use std::sync::Arc;

use log::debug;

use super::shared::{SampleSetTestTimingAccumulator, SampleSetTestTimingSnapshot};
use super::VectorizedBatchProcessor;

#[inline]
pub(super) fn get_or_create_test_timing_accumulator(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
) -> Arc<SampleSetTestTimingAccumulator> {
    if let Some(existing) = processor.sample_set_test_timing.get(sample_set_id) {
        return Arc::clone(existing.value());
    }
    let new_acc = Arc::new(SampleSetTestTimingAccumulator::default());
    processor
        .sample_set_test_timing
        .entry(sample_set_id.to_string())
        .or_insert_with(|| Arc::clone(&new_acc))
        .clone()
}

pub(super) fn report_and_clear_test_timing(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
) {
    let snapshot = processor
        .sample_set_test_timing
        .remove(sample_set_id)
        .map(|(_, acc)| acc.snapshot());

    let Some(snapshot) = snapshot else {
        return;
    };

    debug!("{}", format_test_timing_line(sample_set_id, &snapshot));

    #[cfg(feature = "otel")]
    {
        let score_seconds = snapshot.score_total_ns as f64 / 1_000_000_000.0;
        let firth_seconds = snapshot.firth_total_ns as f64 / 1_000_000_000.0;
        let fisher_seconds = snapshot.fisher_total_ns as f64 / 1_000_000_000.0;

        empiroar_runtime::telemetry::record_gwas_test_aggregate(
            sample_set_id,
            "score",
            score_seconds,
            snapshot.score_count,
        );
        empiroar_runtime::telemetry::record_gwas_test_operation_aggregate(
            sample_set_id,
            "score",
            "null_fit_lookup_or_prepare",
            snapshot.score_null_fit_lookup_or_prepare_ns as f64 / 1_000_000_000.0,
        );
        empiroar_runtime::telemetry::record_gwas_test_operation_aggregate(
            sample_set_id,
            "score",
            "preprocess_sample_filter",
            snapshot.score_preprocessing_sample_filter_ns as f64 / 1_000_000_000.0,
        );
        empiroar_runtime::telemetry::record_gwas_test_operation_aggregate(
            sample_set_id,
            "score",
            "preprocess_allele_count",
            snapshot.score_preprocessing_allele_count_ns as f64 / 1_000_000_000.0,
        );
        empiroar_runtime::telemetry::record_gwas_test_operation_aggregate(
            sample_set_id,
            "score",
            "residualization",
            snapshot.score_residualization_ns as f64 / 1_000_000_000.0,
        );
        empiroar_runtime::telemetry::record_gwas_test_operation_aggregate(
            sample_set_id,
            "score",
            "residualization_bitmap_intersections",
            snapshot.score_residualization_bitmap_intersections_ns as f64 / 1_000_000_000.0,
        );
        empiroar_runtime::telemetry::record_gwas_test_operation_aggregate(
            sample_set_id,
            "score",
            "residualization_master_index_mapping",
            snapshot.score_residualization_master_index_mapping_ns as f64 / 1_000_000_000.0,
        );
        empiroar_runtime::telemetry::record_gwas_test_operation_aggregate(
            sample_set_id,
            "score",
            "residualization_accumulation",
            snapshot.score_residualization_accumulation_ns as f64 / 1_000_000_000.0,
        );
        empiroar_runtime::telemetry::record_gwas_test_operation_aggregate(
            sample_set_id,
            "score",
            "residualization_accumulation_het_loop",
            snapshot.score_residualization_accumulation_het_loop_ns as f64 / 1_000_000_000.0,
        );
        empiroar_runtime::telemetry::record_gwas_test_operation_aggregate(
            sample_set_id,
            "score",
            "residualization_accumulation_hom_loop",
            snapshot.score_residualization_accumulation_hom_loop_ns as f64 / 1_000_000_000.0,
        );
        empiroar_runtime::telemetry::record_gwas_test_operation_aggregate(
            sample_set_id,
            "score",
            "residualization_accumulation_missing_loop",
            snapshot.score_residualization_accumulation_missing_loop_ns as f64 / 1_000_000_000.0,
        );
        empiroar_runtime::telemetry::record_gwas_test_operation_aggregate(
            sample_set_id,
            "score",
            "residualization_accumulation_intercept_pass1",
            snapshot.score_residualization_accumulation_intercept_pass1_ns as f64 / 1_000_000_000.0,
        );
        empiroar_runtime::telemetry::record_gwas_test_operation_aggregate(
            sample_set_id,
            "score",
            "residualization_accumulation_intercept_pass2",
            snapshot.score_residualization_accumulation_intercept_pass2_ns as f64 / 1_000_000_000.0,
        );
        empiroar_runtime::telemetry::record_gwas_test_operation_aggregate(
            sample_set_id,
            "score",
            "residualization_linear_algebra",
            snapshot.score_residualization_linear_algebra_ns as f64 / 1_000_000_000.0,
        );
        empiroar_runtime::telemetry::record_gwas_test_operation_aggregate(
            sample_set_id,
            "score",
            "score_compute",
            snapshot.score_compute_ns as f64 / 1_000_000_000.0,
        );

        empiroar_runtime::telemetry::record_gwas_test_aggregate(
            sample_set_id,
            "firth",
            firth_seconds,
            snapshot.firth_count,
        );
        empiroar_runtime::telemetry::record_gwas_test_operation_aggregate(
            sample_set_id,
            "firth",
            "null_fit_lookup_or_prepare",
            snapshot.firth_null_fit_lookup_or_prepare_ns as f64 / 1_000_000_000.0,
        );
        empiroar_runtime::telemetry::record_gwas_test_operation_aggregate(
            sample_set_id,
            "firth",
            "carrier_projection_or_residualization",
            snapshot.firth_carrier_projection_or_residualization_ns as f64 / 1_000_000_000.0,
        );
        empiroar_runtime::telemetry::record_gwas_test_operation_aggregate(
            sample_set_id,
            "firth",
            "firth_fit",
            snapshot.firth_fit_ns as f64 / 1_000_000_000.0,
        );
        empiroar_runtime::telemetry::record_gwas_test_aggregate(
            sample_set_id,
            "fisher",
            fisher_seconds,
            snapshot.fisher_count,
        );
        empiroar_runtime::telemetry::record_gwas_test_operation_aggregate(
            sample_set_id,
            "fisher",
            "contingency_and_pvalue",
            snapshot.fisher_contingency_and_pvalue_ns as f64 / 1_000_000_000.0,
        );
    }
}

/// One `key=value` line, space separated, prefixed
/// `gwas_test_timing sample_set=<id>`. Durations are integer nanoseconds.
/// Benchmark harnesses parse this line; keys are a stable contract.
fn format_test_timing_line(sample_set_id: &str, snapshot: &SampleSetTestTimingSnapshot) -> String {
    // No `..`: a new snapshot field must fail to compile until it is logged.
    let SampleSetTestTimingSnapshot {
        score_total_ns,
        score_count,
        score_preprocessing_sample_filter_ns,
        score_preprocessing_allele_count_ns,
        score_null_fit_lookup_or_prepare_ns,
        score_residualization_ns,
        score_residualization_bitmap_intersections_ns,
        score_residualization_master_index_mapping_ns,
        score_residualization_accumulation_ns,
        score_residualization_accumulation_het_loop_ns,
        score_residualization_accumulation_hom_loop_ns,
        score_residualization_accumulation_missing_loop_ns,
        score_residualization_accumulation_intercept_pass1_ns,
        score_residualization_accumulation_intercept_pass2_ns,
        score_residualization_linear_algebra_ns,
        score_compute_ns,
        firth_total_ns,
        firth_count,
        firth_null_fit_lookup_or_prepare_ns,
        #[cfg(feature = "otel")]
            firth_carrier_projection_or_residualization_ns: _,
        #[cfg(feature = "otel")]
            firth_fit_ns: _,
        fisher_total_ns,
        fisher_count,
        fisher_contingency_and_pvalue_ns,
    } = *snapshot;
    format!(
        "gwas_test_timing sample_set={sample_set_id} \
         score_total_ns={score_total_ns} \
         score_count={score_count} \
         score_preprocessing_sample_filter_ns={score_preprocessing_sample_filter_ns} \
         score_preprocessing_allele_count_ns={score_preprocessing_allele_count_ns} \
         score_null_fit_lookup_or_prepare_ns={score_null_fit_lookup_or_prepare_ns} \
         score_residualization_ns={score_residualization_ns} \
         score_residualization_bitmap_intersections_ns={score_residualization_bitmap_intersections_ns} \
         score_residualization_master_index_mapping_ns={score_residualization_master_index_mapping_ns} \
         score_residualization_accumulation_ns={score_residualization_accumulation_ns} \
         score_residualization_accumulation_het_loop_ns={score_residualization_accumulation_het_loop_ns} \
         score_residualization_accumulation_hom_loop_ns={score_residualization_accumulation_hom_loop_ns} \
         score_residualization_accumulation_missing_loop_ns={score_residualization_accumulation_missing_loop_ns} \
         score_residualization_accumulation_intercept_pass1_ns={score_residualization_accumulation_intercept_pass1_ns} \
         score_residualization_accumulation_intercept_pass2_ns={score_residualization_accumulation_intercept_pass2_ns} \
         score_residualization_linear_algebra_ns={score_residualization_linear_algebra_ns} \
         score_compute_ns={score_compute_ns} \
         firth_total_ns={firth_total_ns} \
         firth_count={firth_count} \
         firth_null_fit_lookup_or_prepare_ns={firth_null_fit_lookup_or_prepare_ns} \
         fisher_total_ns={fisher_total_ns} \
         fisher_count={fisher_count} \
         fisher_contingency_and_pvalue_ns={fisher_contingency_and_pvalue_ns}"
    )
}

/// Clear caches for a specific sample set to release memory.
///
/// Call after processing a sample set is complete to free memory before
/// processing the next sample set. This prevents memory accumulation
/// across sample sets.
///
/// # Arguments
/// * `sample_set_id` - The sample set ID whose caches should be cleared
pub(super) fn clear_sample_set_caches(processor: &VectorizedBatchProcessor, sample_set_id: &str) {
    report_and_clear_test_timing(processor, sample_set_id);

    let cleared_null_models = processor.slice_null_fits.clear_sample_set(sample_set_id);
    std::sync::Arc::make_mut(
        &mut processor
            .loco_fit_plan
            .lock()
            .unwrap_or_else(|e| e.into_inner()),
    )
    .clear_sample_set(sample_set_id);

    let cleared_projections = processor
        .bt_slice_projections
        .clear_sample_set(sample_set_id);
    processor.projection_designs.clear_sample_set(sample_set_id);

    let cleared_qt_groups = processor.qt_slice_groups.clear_sample_set(sample_set_id);

    // Clear ancestry-specific caches
    let cleared_residuals = processor.cached_ancestry_residuals.len();
    processor
        .cached_ancestry_residuals
        .retain(|(_, ancestry), _| ancestry != sample_set_id);
    let cleared_residuals = cleared_residuals - processor.cached_ancestry_residuals.len();

    processor.cached_ancestry_indices.remove(sample_set_id);
    processor.cached_ancestry_sample_ids.remove(sample_set_id);

    processor.clear_covariate_eligible_cache(sample_set_id);

    processor.declined.clear_sample_set(sample_set_id);

    debug!(
        "Cleared caches for sample set '{}': {} null models, {} projections, {} qt slice packs, {} ancestry residuals",
        sample_set_id,
        cleared_null_models,
        cleared_projections,
        cleared_qt_groups,
        cleared_residuals
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOGGED_FIELDS: [&str; 22] = [
        "score_total_ns",
        "score_count",
        "score_preprocessing_sample_filter_ns",
        "score_preprocessing_allele_count_ns",
        "score_null_fit_lookup_or_prepare_ns",
        "score_residualization_ns",
        "score_residualization_bitmap_intersections_ns",
        "score_residualization_master_index_mapping_ns",
        "score_residualization_accumulation_ns",
        "score_residualization_accumulation_het_loop_ns",
        "score_residualization_accumulation_hom_loop_ns",
        "score_residualization_accumulation_missing_loop_ns",
        "score_residualization_accumulation_intercept_pass1_ns",
        "score_residualization_accumulation_intercept_pass2_ns",
        "score_residualization_linear_algebra_ns",
        "score_compute_ns",
        "firth_total_ns",
        "firth_count",
        "firth_null_fit_lookup_or_prepare_ns",
        "fisher_total_ns",
        "fisher_count",
        "fisher_contingency_and_pvalue_ns",
    ];

    fn distinct_value(position: u64) -> u64 {
        position * 1_000_000_007
    }

    fn snapshot_with_distinct_values() -> SampleSetTestTimingSnapshot {
        SampleSetTestTimingSnapshot {
            score_total_ns: distinct_value(1),
            score_count: distinct_value(2),
            score_preprocessing_sample_filter_ns: distinct_value(3),
            score_preprocessing_allele_count_ns: distinct_value(4),
            score_null_fit_lookup_or_prepare_ns: distinct_value(5),
            score_residualization_ns: distinct_value(6),
            score_residualization_bitmap_intersections_ns: distinct_value(7),
            score_residualization_master_index_mapping_ns: distinct_value(8),
            score_residualization_accumulation_ns: distinct_value(9),
            score_residualization_accumulation_het_loop_ns: distinct_value(10),
            score_residualization_accumulation_hom_loop_ns: distinct_value(11),
            score_residualization_accumulation_missing_loop_ns: distinct_value(12),
            score_residualization_accumulation_intercept_pass1_ns: distinct_value(13),
            score_residualization_accumulation_intercept_pass2_ns: distinct_value(14),
            score_residualization_linear_algebra_ns: distinct_value(15),
            score_compute_ns: distinct_value(16),
            firth_total_ns: distinct_value(17),
            firth_count: distinct_value(18),
            firth_null_fit_lookup_or_prepare_ns: distinct_value(19),
            #[cfg(feature = "otel")]
            firth_carrier_projection_or_residualization_ns: 0,
            #[cfg(feature = "otel")]
            firth_fit_ns: 0,
            fisher_total_ns: distinct_value(20),
            fisher_count: distinct_value(21),
            fisher_contingency_and_pvalue_ns: distinct_value(22),
        }
    }

    #[test]
    fn test_timing_line_logs_every_field_as_exact_integer() {
        let line = format_test_timing_line("EUR", &snapshot_with_distinct_values());

        let logged: Vec<(&str, String)> = line
            .strip_prefix("gwas_test_timing sample_set=EUR ")
            .expect("line starts with the harness prefix and sample set")
            .split(' ')
            .map(|pair| {
                let (key, value) = pair.split_once('=').expect("every token is key=value");
                (key, value.to_owned())
            })
            .collect();

        let expected: Vec<(&str, String)> = (1..)
            .zip(LOGGED_FIELDS)
            .map(|(position, key)| (key, distinct_value(position).to_string()))
            .collect();
        assert_eq!(logged, expected);
    }
}
