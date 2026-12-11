use super::{
    build_default_input, gwas_run_report, ConsistentTestTypeConfig, CovariatePreflightMetadata,
    CovariatePreflightRemediation, GwasInputPaths, GwasMetadataInputs, GwasOutputConfig,
    GwasProcessingParams, GwasReporting, GwasRunArtifacts, GwasRunMetadata, GwasRunMetrics,
    GwasRunSettings, RowEffectiveMacFilterStatsMetadata, SampleSetInput,
    SampleSetVariantQcMetadata, VariantFilteringMetadata, VariantQcFilterStatsMetadata,
    VariantQcThresholdsMetadata, EFFECT_ALLELE_ORIENTATION_ALT, EFFECT_ALLELE_ORIENTATION_PENDING,
    GWAS_RUN,
};
use crate::metadata::{
    finalize_variant_filtering_metadata, BudgetEstimate, SchedulingEstimate, SchedulingExecuted,
    SliceWidthSource,
};
use empiroar_repos::sample_intersection::{GlobalSampleIntersection, PhenotypeSampleCounts};
use empiroar_run_metadata_conformance::Golden;
use empiroar_runtime::run_metadata::ResourceProfileSummary;
use empiroar_storage::WriteMode;

fn make_intersection(
    genotype_count: usize,
    missing: &[u32],
    cases: &[u32],
) -> empiroar_repos::sample_intersection::SampleIntersectionResult {
    use croaring::Bitmap;
    use empiroar_repos::sample_intersection::{PhenotypeNonNullInfo, SampleIntersectionBuilder};
    let mut builder = SampleIntersectionBuilder::new(genotype_count);
    let mut m = Bitmap::new();
    for &i in missing {
        m.add(i);
    }
    let mut c = Bitmap::new();
    for &i in cases {
        c.add(i);
    }
    builder.add_phenotype(PhenotypeNonNullInfo::from_binary(
        "bt1",
        genotype_count,
        &m,
        &c,
    ));
    builder.build()
}

/// Minimal `GwasRunMetadata` for orientation-marker round-trip tests.
/// Only `effect_allele_orientation` varies across call sites below.
fn minimal_metadata_json(effect_allele_orientation: &str) -> String {
    format!(
        r#"{{
            "run_id": "r1",
            "created_at": "2026-01-01T00:00:00Z",
            "duration_seconds": 1.0,
            "tool_version": "0.1.0",
            "git_commit_hash": "abc",
            "machine_info": {{
                "os": "linux",
                "arch": "x86_64",
                "num_cpus": 1,
                "cpu_info": "test",
                "blas_backend": "test",
                "total_ram_gb": null
            }},
            "global_sample_intersection": {{
                "before_intersection": {{"genotype": 1, "covariate": 1}},
                "per_phenotype": [],
                "intersected_count": 1
            }},
            "inputs": {{
                "genetic_data_path": "g",
                "phenotype_data_path": "p",
                "covariate_data_path": null,
                "output_path": "o"
            }},
            "parameters": {{
                "num_threads": 1,
                "block_size": 1,
                "min_cell_count_threshold": 1,
                "firth_threshold": 0.05,
                "trait_type": null,
                "partition_columns": null,
                "write_mode": "error-if-exists",
                "covariate_list": null,
                "chromosomes": [],
                "consistent_test_type_across_sample_sets": false,
                "consistent_test_type_mcc_threshold": 1,
                "consistent_test_type_mac_threshold": 1,
                "consistent_test_type_p_threshold": 0.05,
                "spa_enabled": false,
                "spa_pthresh": 0.05,
                "spa_fisher_below_mac": 100,
                "spa_fisher_below_emcc": 1,
                "firth_fisher_below_mac": 100,
                "firth_fisher_below_emcc": 1
            }},
            "total_results_count": 0,
            "variants_processed_count": 0,
            "phenotype_ids_processed": [],
            "sample_set_ids": [],
            "results_file_count": 0,
            "sample_sets": [],
            "tags": []{orientation_field}
        }}"#,
        orientation_field = match effect_allele_orientation {
            "" => String::new(),
            value => format!(r#","effect_allele_orientation": "{value}""#),
        }
    )
}

#[test]
fn new_sidecar_serializes_firth_se() {
    let mut metadata: GwasRunMetadata =
        serde_json::from_str(&minimal_metadata_json("alt")).expect("deserialize");
    metadata.parameters.firth_se = "lrt".to_string();
    let serialized = serde_json::to_value(&metadata).expect("serialize");
    assert_eq!(serialized["parameters"]["firth_se"], "lrt");
}

#[test]
fn without_results_default_serializes_firth_se_lrt() {
    let metadata = GwasRunMetadata::without_results(settings(WriteMode::ErrorIfExists));
    let serialized = serde_json::to_value(&metadata).expect("serialize");
    assert_eq!(serialized["parameters"]["firth_se"], "lrt");
}

#[test]
fn effect_allele_orientation_round_trips_alt() {
    let metadata: GwasRunMetadata =
        serde_json::from_str(&minimal_metadata_json("alt")).expect("deserialize");
    assert_eq!(metadata.effect_allele_orientation, "alt");

    let serialized = serde_json::to_string(&metadata).expect("serialize");
    let round_tripped: GwasRunMetadata = serde_json::from_str(&serialized).expect("re-deserialize");
    assert_eq!(round_tripped.effect_allele_orientation, "alt");
}

#[test]
fn absent_binary_correction_deserializes_as_unrecorded_and_stays_absent() {
    let metadata: GwasRunMetadata =
        serde_json::from_str(&minimal_metadata_json("alt")).expect("deserialize");
    assert_eq!(metadata.parameters.binary_correction, None);
    let serialized = serde_json::to_value(&metadata).expect("serialize");
    assert!(serialized["parameters"].get("binary_correction").is_none());
}

#[test]
fn recorded_binary_correction_round_trips_and_rejects_unknown_tokens() {
    let mut value: serde_json::Value =
        serde_json::from_str(&minimal_metadata_json("alt")).expect("parse");
    value["parameters"]["binary_correction"] = serde_json::json!("spa");
    let metadata: GwasRunMetadata = serde_json::from_value(value.clone()).expect("read");
    assert_eq!(
        metadata.parameters.binary_correction,
        Some(crate::binary_correction::BinaryCorrection::Spa)
    );
    let serialized = serde_json::to_value(&metadata).expect("serialize");
    assert_eq!(serialized["parameters"]["binary_correction"], "spa");
    for bad in ["spa_firth", "spa-firth"] {
        value["parameters"]["binary_correction"] = serde_json::json!(bad);
        assert!(
            serde_json::from_value::<GwasRunMetadata>(value.clone()).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn without_results_records_the_binary_correction() {
    let mut settings = settings(WriteMode::ErrorIfExists);
    settings.processing.binary_correction = crate::binary_correction::BinaryCorrection::None;
    let metadata = GwasRunMetadata::without_results(settings);
    let serialized = serde_json::to_value(&metadata).expect("serialize");
    assert_eq!(serialized["parameters"]["binary_correction"], "none");
}

/// A sidecar written before the inclusive rule carries the strict
/// per-correction keys and no `fet_max_*`: it still parses, and the absent
/// inclusive ceilings read as unknown rather than as a disabled route.
#[test]
fn a_sidecar_with_the_strict_ceilings_parses_without_inclusive_ones() {
    let metadata: GwasRunMetadata =
        serde_json::from_str(&minimal_metadata_json("alt")).expect("deserialize");
    assert_eq!(metadata.parameters.fet_max_mac, None);
    assert_eq!(metadata.parameters.fet_max_emcc, None);
    assert_eq!(metadata.parameters.firth_fisher_below_mac, Some(100));
    let written = serde_json::to_value(&metadata.parameters).expect("serialize");
    assert_eq!(written["spa_fisher_below_emcc"], 1);
    assert!(written.get("fet_max_mac").is_none());
}

#[test]
fn firth_se_missing_on_old_sidecar_deserializes_as_wald() {
    let metadata: GwasRunMetadata =
        serde_json::from_str(&minimal_metadata_json("alt")).expect("deserialize");
    assert_eq!(metadata.parameters.firth_se, "wald");
}

#[test]
fn min_qt_samples_missing_on_old_sidecar_deserializes_as_none() {
    let metadata: GwasRunMetadata =
        serde_json::from_str(&minimal_metadata_json("alt")).expect("deserialize");
    assert_eq!(metadata.parameters.min_qt_samples, None);
}

#[test]
fn common_carrier_threshold_missing_on_old_sidecar_deserializes_as_none() {
    let metadata: GwasRunMetadata =
        serde_json::from_str(&minimal_metadata_json("alt")).expect("deserialize");
    assert_eq!(metadata.parameters.common_carrier_threshold, None);
    let serialized = serde_json::to_value(&metadata).expect("serialize");
    assert!(serialized["parameters"]
        .get("common_carrier_threshold")
        .is_none());
}

#[test]
fn without_results_default_serializes_common_carrier_threshold_1000() {
    let metadata = GwasRunMetadata::without_results(settings(WriteMode::ErrorIfExists));
    let serialized = serde_json::to_value(&metadata).expect("serialize");
    assert_eq!(serialized["parameters"]["common_carrier_threshold"], 1000);
}

#[test]
fn effect_allele_orientation_missing_field_defaults_to_legacy_sentinel() {
    // Legacy metadata.json written before this field existed has no
    // `effect_allele_orientation` key at all; the serde default must
    // resolve it to "minor_legacy" rather than failing to deserialize.
    let metadata: GwasRunMetadata =
        serde_json::from_str(&minimal_metadata_json("")).expect("deserialize legacy");
    assert_eq!(metadata.effect_allele_orientation, "minor_legacy");
}

/// Contract guard. The writer stamps
/// `effect_allele_orientation` from `EFFECT_ALLELE_ORIENTATION_ALT` (one
/// referenced literal at the writer, grep `EFFECT_ALLELE_ORIENTATION_ALT`),
/// because every emitted effect is ALT-oriented. This pins the
/// value's spelling as exactly `"alt"` -- the string documented in
/// `docs/user-guide/gwas.md` as the run-level orientation contract and
/// so a rename cannot silently drift the marker away from the documented
/// value. `report_is_written_under_the_gwas_kind` pins that the report
/// carries it.
#[test]
fn alt_orientation_marker_is_the_documented_value() {
    assert_eq!(EFFECT_ALLELE_ORIENTATION_ALT, "alt");
    // The pending sentinel is not written. It stays distinct from the value the
    // writer emits, and from the pre-marker default.
    assert_ne!(
        EFFECT_ALLELE_ORIENTATION_ALT, EFFECT_ALLELE_ORIENTATION_PENDING,
        "the writer emits alt; the retained pending sentinel must differ"
    );
    assert_eq!(EFFECT_ALLELE_ORIENTATION_PENDING, "pending");
}

#[test]
fn subset_run_records_output_columns() {
    let mut settings = settings(WriteMode::ErrorIfExists);
    settings.output.output_columns = Some(vec![
        "genetic_entity_id".to_string(),
        "position".to_string(),
        "p_value".to_string(),
    ]);
    let metadata = GwasRunMetadata::without_results(settings);
    let json = serde_json::to_value(&metadata).expect("serialize");
    assert_eq!(
        json["parameters"]["output_columns"],
        serde_json::json!(["genetic_entity_id", "position", "p_value"])
    );
}

#[test]
fn default_run_omits_output_columns() {
    let metadata = GwasRunMetadata::without_results(settings(WriteMode::ErrorIfExists));
    let json = serde_json::to_value(&metadata).expect("serialize");
    assert!(
        json["parameters"].get("output_columns").is_none(),
        "a default run omits output_columns, got {}",
        json["parameters"]
    );
    let round_trip: GwasRunMetadata =
        serde_json::from_str(&serde_json::to_string(&metadata).unwrap()).expect("deserialize");
    assert!(round_trip.parameters.output_columns.is_none());
}

fn settings(write_mode: WriteMode) -> GwasRunSettings {
    GwasRunSettings {
        output_root: ROOT.to_string(),
        paths: GwasInputPaths {
            genetic_data_path: "g".to_string(),
            phenotype_data_path: "p".to_string(),
            covariate_data_path: None,
            variant_list_sources: Vec::new(),
        },
        processing: GwasProcessingParams::default(),
        output: GwasOutputConfig {
            partition_columns: None,
            write_mode,
            chromosomes: Vec::new(),
            output_columns: None,
        },
        consistent_test_type: ConsistentTestTypeConfig::default(),
        resolved_strategy: None,
        scheduling: None,
    }
}

fn report_inputs() -> GwasMetadataInputs {
    GwasMetadataInputs {
        settings: settings(WriteMode::Overwrite),
        metrics: GwasRunMetrics::default(),
        artifacts: GwasRunArtifacts {
            run_stats: crate::results_repo::RunStats {
                total_results_count: 0,
                results_file_count: 0,
                phenotype_ids_processed: Default::default(),
                sample_set_stats: Vec::new(),
            },
            sample_set_inputs: Vec::new(),
            sample_set_timings: None,
            phenotype_chunk_seconds: None,
            compacted_file_counts: None,
        },
        reporting: GwasReporting::default(),
        global_sample_intersection: GlobalSampleIntersection::default(),
    }
}

const ROOT: &str = "memory://out";

/// The sidecar a GWAS session writes for `inputs`.
fn written(inputs: GwasMetadataInputs) -> serde_json::Value {
    use empiroar_runtime::run_metadata::{read_run_metadata, RunAnnotations, RunId, RunSession};
    use empiroar_storage::StorageBackend;
    let storage: std::sync::Arc<dyn StorageBackend> =
        std::sync::Arc::new(empiroar_storage::InMemoryStorageBackend::new());
    let annotations = RunAnnotations {
        run_id: Some(RunId::parse("bmi-v3").unwrap()),
        ..RunAnnotations::default()
    };
    let failed = GwasRunMetadata::without_results(inputs.settings.clone());
    RunSession::start(
        storage.clone(),
        GWAS_RUN,
        annotations,
        ROOT,
        WriteMode::ErrorIfExists,
    )
    .unwrap()
    .with_parameter_report(crate::parameter_report::placeholder_report())
    .run(
        |_| Ok::<_, Box<dyn std::error::Error>>(((), gwas_run_report(inputs))),
        || failed,
    )
    .unwrap();
    read_run_metadata(storage.as_ref(), ROOT, GWAS_RUN, "bmi-v3").unwrap()
}

fn sample_set_input(id: &str) -> SampleSetInput {
    SampleSetInput {
        sample_set_id: id.to_string(),
        sample_count: 10,
        sample_set_source_path: None,
        loco_root_resolved_path: None,
        output_partition_root: ROOT.to_string(),
        file_sample_count: None,
        intersected_sample_count: 10,
        phenotype_sample_counts: Vec::new(),
        covariate_missingness: None,
    }
}

fn empty_qc_thresholds() -> VariantQcThresholdsMetadata {
    VariantQcThresholdsMetadata {
        min_mac: None,
        max_mac: None,
        min_maf: None,
        max_maf: None,
        max_missing: None,
        variant_list_present: false,
        variant_list_source: None,
        variant_list_variant_count: None,
    }
}

#[test]
fn report_is_written_under_the_gwas_kind() {
    let envelope = written(report_inputs());
    assert_eq!(envelope["analysis_type"], "gwas");
    assert_eq!(envelope["run_id"], "bmi-v3");
    assert_eq!(envelope["status"], "ok");
    assert_eq!(envelope["analysis_specific"]["inputs"]["output_path"], ROOT);
    assert_eq!(
        envelope["analysis_specific"]["effect_allele_orientation"],
        EFFECT_ALLELE_ORIENTATION_ALT
    );
}

#[test]
fn timings_only_sample_set_writes_zero_counts_and_timing() {
    let mut inputs = report_inputs();
    inputs.artifacts.sample_set_inputs = vec![sample_set_input("ss1")];
    inputs.artifacts.sample_set_timings =
        Some(std::collections::HashMap::from([("ss1".to_string(), 3.5)]));
    let envelope = written(inputs);
    let stats = &envelope["analysis_specific"]["sample_sets"][0]["regression_stats"];
    assert_eq!(stats["n_score_tests"], 0);
    assert_eq!(stats["n_spa_tests"], 0);
    assert_eq!(stats["n_firth_regressions"], 0);
    assert_eq!(stats["n_fisher_exact"], 0);
    assert_eq!(stats["n_linear_regressions"], 0);
    assert_eq!(stats["processing_time_seconds"], 3.5);
}

#[test]
fn phenotype_chunk_seconds_land_on_the_sample_set_sorted_by_id() {
    let mut inputs = report_inputs();
    inputs.artifacts.sample_set_inputs = vec![sample_set_input("eur")];
    inputs.artifacts.phenotype_chunk_seconds = Some(std::collections::HashMap::from([(
        "eur".to_string(),
        std::collections::HashMap::from([
            ("slow".to_string(), 1.5),
            ("fast".to_string(), 0.25),
            ("bad".to_string(), f64::NAN),
        ]),
    )]));
    let envelope = written(inputs);
    let timings = &envelope["analysis_specific"]["sample_sets"][0]["phenotype_timings"];
    assert_eq!(timings[0]["phenotype_id"], "fast");
    assert_eq!(timings[0]["chunk_worker_seconds"], 0.25);
    assert_eq!(timings[1]["phenotype_id"], "slow");
    assert_eq!(timings[1]["chunk_worker_seconds"], 1.5);
    assert_eq!(timings.as_array().map(Vec::len), Some(2));
}

/// A no-sample-set sidecar row is `"all_samples"`, the same id the runner
/// records chunk time under. A leftover `"default"` key is not attached to
/// that row. A named set still looks up only its own id.
#[test]
fn phenotype_chunk_seconds_for_all_samples_read_only_that_id() {
    let mut inputs = report_inputs();
    inputs.artifacts.sample_set_inputs =
        vec![sample_set_input("all_samples"), sample_set_input("eur")];
    inputs.artifacts.phenotype_chunk_seconds = Some(std::collections::HashMap::from([
        (
            "all_samples".to_string(),
            std::collections::HashMap::from([
                ("bmi".to_string(), 2.5),
                ("infinite".to_string(), f64::INFINITY),
                ("negative".to_string(), -1.0),
                ("corrupt".to_string(), 1e20),
            ]),
        ),
        (
            "eur".to_string(),
            std::collections::HashMap::from([("height".to_string(), 0.5)]),
        ),
    ]));
    let envelope = written(inputs);
    let sample_sets = envelope["analysis_specific"]["sample_sets"]
        .as_array()
        .expect("sample_sets array");
    let all_samples = sample_sets
        .iter()
        .find(|row| row["sample_set_id"] == "all_samples")
        .expect("all_samples sample-set row");
    let all_samples_timings = &all_samples["phenotype_timings"];
    assert_eq!(all_samples_timings[0]["phenotype_id"], "bmi");
    assert_eq!(all_samples_timings[0]["chunk_worker_seconds"], 2.5);
    assert_eq!(all_samples_timings.as_array().map(Vec::len), Some(1));
    assert!(all_samples_timings.as_array().is_some_and(|rows| {
        !rows.iter().any(|row| {
            row["phenotype_id"] == "infinite"
                || row["phenotype_id"] == "negative"
                || row["phenotype_id"] == "corrupt"
        })
    }));
    let eur = sample_sets
        .iter()
        .find(|row| row["sample_set_id"] == "eur")
        .expect("eur sample-set row");
    assert_eq!(eur["phenotype_timings"][0]["phenotype_id"], "height");
    assert_eq!(eur["phenotype_timings"][0]["chunk_worker_seconds"], 0.5);
    assert!(eur["phenotype_timings"]
        .as_array()
        .is_some_and(|rows| !rows.iter().any(|row| row["phenotype_id"] == "bmi")));
}

/// The implicit input and its recorded chunk seconds share `"all_samples"`.
/// Seconds recorded only under `"default"` stay off that row. A named set
/// still looks up only its own id.
#[test]
fn implicit_input_uses_all_samples_and_does_not_alias_default() {
    let intersection = make_intersection(100, &[10, 20], &[1, 2, 3]);
    let implicit = build_default_input(100, "/output", None, &intersection);
    assert_eq!(implicit.sample_set_id, "all_samples");

    let timings = std::collections::HashMap::from([
        (
            "all_samples".to_string(),
            std::collections::HashMap::from([("bmi".to_string(), 2.5)]),
        ),
        (
            "default".to_string(),
            std::collections::HashMap::from([("leftover".to_string(), 9.0)]),
        ),
        (
            "eur".to_string(),
            std::collections::HashMap::from([("height".to_string(), 0.5)]),
        ),
    ]);
    let payload = GwasRunMetadata::without_results_with_timings(
        settings(WriteMode::ErrorIfExists),
        &[implicit, sample_set_input("eur")],
        Some(&timings),
    );

    let all_samples = payload
        .sample_sets
        .iter()
        .find(|row| row.sample_set_id == "all_samples")
        .expect("all_samples input row");
    assert_eq!(all_samples.phenotype_timings.len(), 1);
    assert_eq!(all_samples.phenotype_timings[0].phenotype_id, "bmi");
    assert_eq!(all_samples.phenotype_timings[0].chunk_worker_seconds, 2.5);
    assert!(all_samples
        .phenotype_timings
        .iter()
        .all(|timing| timing.phenotype_id != "leftover"));

    let eur = payload
        .sample_sets
        .iter()
        .find(|row| row.sample_set_id == "eur")
        .expect("eur input row");
    assert_eq!(eur.phenotype_timings.len(), 1);
    assert_eq!(eur.phenotype_timings[0].phenotype_id, "height");
    assert_eq!(eur.phenotype_timings[0].chunk_worker_seconds, 0.5);

    let leftover = payload
        .sample_sets
        .iter()
        .find(|row| row.sample_set_id == "default")
        .expect("orphan default timing key");
    assert_eq!(leftover.phenotype_timings.len(), 1);
    assert_eq!(leftover.phenotype_timings[0].phenotype_id, "leftover");
    assert_eq!(leftover.phenotype_timings[0].chunk_worker_seconds, 9.0);
    assert_eq!(leftover.sample_count, 0);

    let only_default = std::collections::HashMap::from([(
        "default".to_string(),
        std::collections::HashMap::from([("leftover".to_string(), 9.0)]),
    )]);
    let unmatched = GwasRunMetadata::without_results_with_timings(
        settings(WriteMode::ErrorIfExists),
        &[build_default_input(100, "/output", None, &intersection)],
        Some(&only_default),
    );
    let implicit_row = unmatched
        .sample_sets
        .iter()
        .find(|row| row.sample_set_id == "all_samples")
        .expect("all_samples input row");
    assert!(implicit_row.phenotype_timings.is_empty());
    assert!(unmatched
        .sample_sets
        .iter()
        .any(|row| row.sample_set_id == "default"
            && row.phenotype_timings.len() == 1
            && row.phenotype_timings[0].phenotype_id == "leftover"));
}

#[test]
fn nan_and_negative_timings_are_ignored() {
    let mut inputs = report_inputs();
    inputs.artifacts.sample_set_inputs =
        vec![sample_set_input("nan_ss"), sample_set_input("neg_ss")];
    inputs.artifacts.sample_set_timings = Some(std::collections::HashMap::from([
        ("nan_ss".to_string(), f64::NAN),
        ("neg_ss".to_string(), -1.0),
    ]));
    let envelope = written(inputs);
    let sample_sets = envelope["analysis_specific"]["sample_sets"]
        .as_array()
        .expect("sample_sets array");
    assert_eq!(sample_sets.len(), 2);
    for ss in sample_sets {
        assert!(
            ss.get("regression_stats").is_none() || ss["regression_stats"].is_null(),
            "invalid timings must not emit regression_stats, got {ss}"
        );
    }
}

#[test]
fn timing_exceeding_twice_the_compute_window_is_kept() {
    let mut inputs = report_inputs();
    inputs.metrics.compute_seconds = 10.0;
    inputs.artifacts.sample_set_inputs = vec![sample_set_input("ss1")];
    inputs.artifacts.sample_set_timings =
        Some(std::collections::HashMap::from([("ss1".to_string(), 25.0)]));
    let envelope = written(inputs);
    assert_eq!(
        envelope["analysis_specific"]["sample_sets"][0]["regression_stats"]
            ["processing_time_seconds"],
        25.0
    );
}

#[test]
fn report_is_completed_with_failures_when_work_units_failed() {
    let mut inputs = report_inputs();
    let mut summary = crate::entities::GwasErrorSummary::default();
    summary.totals.work_units_planned = 2;
    summary.totals.work_units_with_failures = 1;
    inputs.reporting.error_summary = Some(summary);
    let envelope = written(inputs);
    assert_eq!(envelope["status"], "completed_with_failures");
    assert_eq!(envelope["error_totals"]["work_units_with_failures"], 1);
}

#[test]
fn report_is_ok_when_diagnostics_only() {
    let mut inputs = report_inputs();
    let mut summary = crate::entities::GwasErrorSummary::default();
    summary.totals.work_units_planned = 2;
    summary.totals.work_units_with_diagnostics = 1;
    summary.totals.work_units_with_failures = 0;
    inputs.reporting.error_summary = Some(summary);
    let envelope = written(inputs);
    assert_eq!(envelope["status"], "ok");
    assert_eq!(envelope["error_totals"]["work_units_with_diagnostics"], 1);
    assert_eq!(envelope["error_totals"]["work_units_with_failures"], 0);
}

#[test]
fn report_persists_write_mode_display_text() {
    let mut inputs = report_inputs();
    inputs.settings.output.write_mode = WriteMode::AppendSkipExisting;
    let envelope = written(inputs);
    assert_eq!(
        envelope["analysis_specific"]["parameters"]["write_mode"],
        "append-skip-existing"
    );
}

#[test]
fn without_results_records_resolved_strategy() {
    let mut settings = settings(WriteMode::ErrorIfExists);
    settings.processing.spa_enabled = true;
    settings.resolved_strategy = Some(crate::resolved_strategy::ResolvedGwasStrategy {
        trait_type: Some("binary".to_string()),
        routing: "score".to_string(),
        correction: "SPA".to_string(),
        spa: "on".to_string(),
        fisher_companion: "off".to_string(),
        null_model_offsets: "none".to_string(),
        inline_meta: "off".to_string(),
        consistent_test_type: "off".to_string(),
        firth_fallback_enabled: false,
        meta_enabled: false,
        loco_configured: false,
        inert_parameters: vec!["--firth-threshold".to_string()],
        binary_test_plan: Vec::new(),
    });
    let payload = GwasRunMetadata::without_results(settings);
    let serialized = serde_json::to_value(&payload).expect("serialize");
    assert_eq!(serialized["resolved_strategy"]["spa"], "on");
    assert_eq!(
        serialized["resolved_strategy"]["firth_fallback_enabled"],
        false
    );
    assert_eq!(
        serialized["resolved_strategy"]["inert_parameters"][0],
        "--firth-threshold"
    );
}

/// A failed document uses the same `phenotype_timings` rows as a finished
/// report. Pass 1's scored phenotype is present; a non-finite value is
/// dropped by the shared filter.
#[test]
fn failed_payload_keeps_phenotype_timings_from_a_scored_pass() {
    let inputs = vec![sample_set_input("eur")];
    let timings = std::collections::HashMap::from([(
        "eur".to_string(),
        std::collections::HashMap::from([
            ("pass1".to_string(), 1.25),
            ("bad".to_string(), f64::NAN),
        ]),
    )]);
    let payload = GwasRunMetadata::without_results_with_timings(
        settings(WriteMode::ErrorIfExists),
        &inputs,
        Some(&timings),
    );
    assert_eq!(payload.sample_set_ids, vec!["eur".to_string()]);
    assert_eq!(payload.sample_sets.len(), 1);
    assert_eq!(payload.sample_sets[0].sample_count, 10);
    assert_eq!(payload.sample_sets[0].phenotype_timings.len(), 1);
    assert_eq!(
        payload.sample_sets[0].phenotype_timings[0].phenotype_id,
        "pass1"
    );
    assert_eq!(
        payload.sample_sets[0].phenotype_timings[0].chunk_worker_seconds,
        1.25
    );
    assert_eq!(payload.total_results_count, 0);

    let empty = GwasRunMetadata::without_results(settings(WriteMode::ErrorIfExists));
    assert!(empty.sample_sets.is_empty());
    assert!(empty
        .sample_sets
        .iter()
        .all(|row| row.phenotype_timings.is_empty()));
}

#[test]
fn without_results_records_the_configured_parameters() {
    let mut settings = settings(WriteMode::AppendSkipExisting);
    settings.processing.block_size = 777;
    let payload = GwasRunMetadata::without_results(settings);
    assert_eq!(payload.parameters.write_mode, "append-skip-existing");
    assert_eq!(payload.parameters.block_size, 777);
    assert_eq!(payload.inputs.genetic_data_path, "g");
    assert_eq!(payload.total_results_count, 0);
    assert!(payload.sample_set_ids.is_empty());
}

#[test]
fn finalize_variant_filtering_metadata_appends_stat_only_sets_and_sorts() {
    let qc = vec![SampleSetVariantQcMetadata {
        sample_set_id: "b".to_string(),
        configured_thresholds: empty_qc_thresholds(),
        stats: None,
    }];
    let mut stats_by_sample_set = std::collections::HashMap::new();
    stats_by_sample_set.insert(
        "a".to_string(),
        crate::variant_qc_filter::VariantQcFilterStats {
            total_input: 4,
            passed: 3,
            rejected_by_min_mac: 1,
            rejected_by_max_mac: 0,
            rejected_by_min_maf: 0,
            rejected_by_max_maf: 0,
            rejected_by_max_missingness: 0,
        },
    );
    let result = finalize_variant_filtering_metadata(qc, stats_by_sample_set, 10, None);
    let ids: Vec<&str> = result
        .sample_set_qc
        .iter()
        .map(|e| e.sample_set_id.as_str())
        .collect();
    assert_eq!(ids, vec!["a", "b"]);
    assert!(result.sample_set_qc[0].stats.is_some());
    assert!(result.sample_set_qc[1].stats.is_none());
}

fn golden_error_summary() -> crate::entities::GwasErrorSummary {
    use crate::entities::{GwasErrorKind, GwasErrorPayload, GwasWorkUnit, LocoCoverageNumerics};
    use std::sync::Arc;
    let unit =
        |ss: &str, p: &str, c: &str| GwasWorkUnit::new(Arc::from(ss), Arc::from(p), Arc::from(c));
    let mut builder = empiroar_runtime::run_errors::SummaryBuilder::new();
    builder.record_exception(
        unit("EUR", "t2d", "21"),
        GwasErrorKind::FirthFit,
        5,
        Some("Firth failed: no convergence".to_string()),
    );
    builder.record_failure(
        unit("AFR", "t2d", "1"),
        GwasErrorKind::LocoSkip,
        Some("Missing LOCO offsets".to_string()),
    );
    builder.record_diagnostic(
        unit("EUR", "t2d", "21"),
        GwasErrorKind::PartialLocoCoverage,
        GwasErrorPayload::LocoCoverage(LocoCoverageNumerics {
            n_cohort_eligible: 9000,
            n_loco_missing: 37,
        }),
        None,
    );
    let mut summary = builder
        .with_work_units_planned(4)
        .with_work_units_with_results(3)
        .finish();
    // A failure's payload is set by the ledger at the recording site.
    for record in &mut summary.failures {
        if record.kind == GwasErrorKind::LocoSkip {
            record.payload = GwasErrorPayload::LocoSkip {
                cause: crate::entities::LocoSkipCause::PartitionAbsent,
            };
        }
    }
    summary
}

/// The report a golden run under `slicing` stores; `flag` is the clap id
/// of the slicing flag it passed.
fn golden_parameter_report(
    slicing: crate::run::PhenotypeSlicing,
    flag: &str,
) -> empiroar_runtime::parameter_report::ParameterReport {
    let settings = golden_settings();
    let mut config = crate::test_support::minimal_gwas_config(&settings.output_root);
    config.genetic_data_path = settings.paths.genetic_data_path.clone();
    config.phenotype_data_path = settings.paths.phenotype_data_path.clone();
    config.covariate_data_path = settings.paths.covariate_data_path.clone();
    config.num_threads = settings.processing.num_threads;
    config.block_size = settings.processing.block_size;
    config.min_cell_count_threshold = settings.processing.min_cell_count_threshold;
    config.firth_threshold = settings.processing.firth_threshold;
    config.trait_type = settings.processing.trait_type.clone();
    config.write_mode = settings.output.write_mode;
    config.chromosomes = settings.output.chromosomes.clone();
    config.consistent_test_type_across_sample_sets = settings.consistent_test_type.enabled;
    config.consistent_test_type_mcc_threshold = settings.consistent_test_type.mcc_threshold;
    config.consistent_test_type_mac_threshold = settings.consistent_test_type.mac_threshold;
    config.consistent_test_type_p_threshold = settings.consistent_test_type.p_threshold;
    config.min_effective_mac_filter = settings.processing.min_effective_mac_filter;
    config.max_effective_mac_filter = settings.processing.max_effective_mac_filter;
    config.spa_pthresh = settings.processing.spa_pthresh;
    config.binary_correction = settings.processing.binary_correction;
    config.allow_missing_covariates = settings.processing.allow_missing_covariates;
    config.phenotype_slicing = slicing;
    crate::parameter_report::parameter_report(
        &config,
        &["binary_correction", "spa_pthresh"]
            .into_iter()
            .chain([flag])
            .map(str::to_string)
            .collect(),
        empiroar_runtime::parameter_report::ParameterSource::Cli,
        false,
        false,
        None,
        None,
    )
    .expect("golden gwas report")
}

fn golden_settings() -> GwasRunSettings {
    GwasRunSettings {
        output_root: "/results/gwas".to_string(),
        paths: GwasInputPaths {
            genetic_data_path: "/data/cohort.roar".to_string(),
            phenotype_data_path: "/data/phenotypes.parquet".to_string(),
            covariate_data_path: Some("/data/covariates.parquet".to_string()),
            variant_list_sources: Vec::new(),
        },
        processing: GwasProcessingParams {
            num_threads: 8,
            block_size: 2000,
            trait_type: Some("binary".to_string()),
            min_effective_mac_filter: Some(5),
            max_effective_mac_filter: Some(100_000),
            spa_enabled: true,
            binary_correction: crate::binary_correction::BinaryCorrection::Spa,
            spa_pthresh: 0.01,
            ..GwasProcessingParams::default()
        },
        output: GwasOutputConfig {
            partition_columns: Some(vec![
                "sample_set_id".to_string(),
                "phenotype_id".to_string(),
                "chrom".to_string(),
            ]),
            write_mode: WriteMode::AppendSkipExisting,
            chromosomes: vec!["1".to_string(), "21".to_string()],
            output_columns: None,
        },
        consistent_test_type: ConsistentTestTypeConfig {
            enabled: true,
            ..ConsistentTestTypeConfig::default()
        },
        resolved_strategy: None,
        scheduling: None,
    }
}

fn golden_sample_set(id: &str, cases: u64, controls: u64) -> SampleSetInput {
    let counts = PhenotypeSampleCounts {
        phenotype_id: "t2d".to_string(),
        non_null_count: (cases + controls) as usize,
        n_cases: Some(cases as usize),
        n_controls: Some(controls as usize),
    };
    SampleSetInput {
        sample_set_id: id.to_string(),
        sample_count: 1000,
        sample_set_source_path: Some(format!("/data/{id}.txt")),
        loco_root_resolved_path: Some(format!("/results/wgr/sample_set_id={id}")),
        output_partition_root: format!("/results/gwas/sample_set_id={id}"),
        file_sample_count: Some(1200),
        intersected_sample_count: 950,
        phenotype_sample_counts: vec![counts],
        covariate_missingness: None,
    }
}

fn golden_stats(id: &str) -> crate::results_repo::SampleSetStats {
    crate::results_repo::SampleSetStats {
        sample_set_id: id.to_string(),
        results_file_count: 2,
        phenotype_stats: vec![crate::entities::PhenotypeRegressionStats {
            phenotype_id: "t2d".to_string(),
            results_count: 300,
            counts: crate::entities::RegressionCounts {
                n_score_tests: 250,
                n_spa_tests: 30,
                n_firth_regressions: 15,
                n_fisher_exact: 5,
                n_fisher_exact_by_route: crate::entities::FisherRouteCounts {
                    called_cell: 3,
                    sparse_correction: 2,
                    ..Default::default()
                },
                n_linear_regressions: 0,
            },
        }],
        processing_time_seconds: 4.0,
    }
}

fn nonzero(value: usize) -> std::num::NonZeroUsize {
    std::num::NonZeroUsize::new(value).expect("non-zero")
}

/// The golden runs' `--memory-budget 4.25` decision over two resolved
/// phenotypes: 3 GiB + 2 x 512 MiB fits and a third phenotype does not, so
/// the budget chooses width 2.
fn golden_budgeted_settings() -> GwasRunSettings {
    GwasRunSettings {
        scheduling: Some(SchedulingEstimate {
            source: SliceWidthSource::Budget(BudgetEstimate {
                budget_bytes: (4 << 30) + (256 << 20),
                baseline_bytes: 3 << 30,
                per_phenotype_bytes: 512 << 20,
                availability_pass_bytes: 1 << 30,
            }),
            width: nonzero(2),
        }),
        ..golden_settings()
    }
}

/// The completed golden's inputs: a profiled resume of the budgeted run in
/// which one of the two phenotypes has partitions left, so the scan runs
/// the chosen width 2 as width 1.
fn golden_inputs() -> GwasMetadataInputs {
    use empiroar_repos::sample_intersection::InputSampleCounts;

    let t2d = PhenotypeSampleCounts {
        phenotype_id: "t2d".to_string(),
        non_null_count: 1850,
        n_cases: Some(400),
        n_controls: Some(1450),
    };
    let resource_profile = ResourceProfileSummary {
        mem_resident_min_gib: 1.0,
        mem_resident_max_gib: 4.0,
        mem_resident_mean_gib: 2.5,
        cpu_min_pct: 10.0,
        cpu_max_pct: 90.0,
        cpu_mean_pct: 55.0,
    };
    GwasMetadataInputs {
        settings: golden_budgeted_settings(),
        metrics: GwasRunMetrics {
            compute_seconds: 10.0,
            variants_processed_count: 150,
        },
        artifacts: GwasRunArtifacts {
            run_stats: crate::results_repo::RunStats {
                total_results_count: 600,
                results_file_count: 4,
                phenotype_ids_processed: ["t2d".to_string()].into_iter().collect(),
                sample_set_stats: vec![golden_stats("AFR"), golden_stats("EUR")],
            },
            sample_set_inputs: vec![
                golden_sample_set("AFR", 150, 750),
                golden_sample_set("EUR", 250, 700),
            ],
            sample_set_timings: Some(std::collections::HashMap::from([("EUR".to_string(), 4.5)])),
            phenotype_chunk_seconds: None,
            compacted_file_counts: Some(std::collections::HashMap::from([("EUR".to_string(), 1)])),
        },
        reporting: GwasReporting {
            resource_profile: Some(resource_profile),
            covariate_list: Some(vec!["age".to_string(), "PC1".to_string()]),
            dropped_covariates: vec!["PC20".to_string()],
            variant_filtering: Some(VariantFilteringMetadata {
                variant_qc_active: true,
                variants_considered_count: 200,
                global_target_variants_present: true,
                global_target_variants_count: Some(180),
                sample_set_qc: vec![SampleSetVariantQcMetadata {
                    sample_set_id: "EUR".to_string(),
                    configured_thresholds: VariantQcThresholdsMetadata {
                        min_mac: Some(10),
                        max_missing: Some(0.05),
                        variant_list_present: true,
                        variant_list_source: Some("file".to_string()),
                        variant_list_variant_count: Some(180),
                        ..empty_qc_thresholds()
                    },
                    stats: Some(VariantQcFilterStatsMetadata {
                        total_input: 180,
                        passed: 150,
                        rejected_by_min_mac: 20,
                        rejected_by_max_mac: 0,
                        rejected_by_min_maf: 0,
                        rejected_by_max_maf: 0,
                        rejected_by_max_missing: 10,
                    }),
                }],
                row_effective_mac_filter: vec![RowEffectiveMacFilterStatsMetadata {
                    sample_set_id: "EUR".to_string(),
                    dropped_below_min: 8,
                    dropped_above_max: 1,
                    total_dropped: 9,
                }],
            }),
            covariate_preflight: Some(CovariatePreflightMetadata {
                auto_remediate: true,
                remediations: vec![CovariatePreflightRemediation {
                    sample_set_id: "AFR".to_string(),
                    phenotype_id: "t2d".to_string(),
                    outcome: "remediated".to_string(),
                    failure_kind: "rank_deficient".to_string(),
                    dropped_covariates: vec!["PC1".to_string()],
                }],
            }),
            error_summary: Some(golden_error_summary()),
            gated_sample_sets: Vec::new(),
            executed_slices: Some(SchedulingExecuted {
                width: nonzero(1),
                slice_count: 1,
                genotype_passes: 1,
            }),
        },
        global_sample_intersection: GlobalSampleIntersection {
            before_intersection: InputSampleCounts {
                genotype: 2000,
                covariate: 1950,
            },
            per_phenotype: vec![t2d],
            intersected_count: 1900,
        },
    }
}

/// The goldens under one slicing flag, each storing the report that flag
/// produces.
fn gwas_golden(slicing: crate::run::PhenotypeSlicing, flag: &str) -> Golden {
    Golden::new(
        "gwas",
        GWAS_RUN,
        include_str!("../../../empiroar/schemas/gwas_run_metadata.schema.json"),
    )
    .with_parameter_report(golden_parameter_report(slicing, flag))
}

#[test]
fn gwas_golden_sidecars() {
    let budgeted = gwas_golden(
        crate::run::PhenotypeSlicing::Budget("4.25".parse().expect("budget")),
        "memory_budget",
    );
    let completed = budgeted.completed(gwas_run_report(golden_inputs()));

    let mut explicit = golden_inputs();
    explicit.reporting.resource_profile = None;
    explicit.settings.scheduling = Some(SchedulingEstimate {
        source: SliceWidthSource::Explicit,
        width: nonzero(1),
    });
    let explicit = gwas_golden(
        crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(1)),
        "phenotype_batch_size",
    )
    .completed_as(
        "fixture-completed-explicit-width",
        gwas_run_report(explicit),
    );

    let failed = budgeted.failed(|| {
        GwasRunMetadata::without_results(golden_budgeted_settings())
            .failed_with(&"Failed to get block metadata: object not found")
    });
    assert_eq!(
        completed["analysis_specific"]["scheduling"]["observed"]["peak_rss_bytes"],
        4u64 << 30
    );
    assert_eq!(
        explicit["analysis_specific"]["scheduling"],
        serde_json::json!({
            "estimated": { "source": "explicit", "width": 1 },
            "executed": { "width": 1, "slice_count": 1, "genotype_passes": 1 }
        })
    );
    let failed_scheduling = &failed["analysis_specific"]["scheduling"];
    assert_eq!(failed_scheduling["estimated"]["source"], "budget");
    assert!(failed_scheduling.get("executed").is_none());
    let memory_budget = |doc: &serde_json::Value| {
        doc["parameter_resolution"]
            .as_array()
            .expect("parameter_resolution")
            .iter()
            .find(|entry| entry["name"] == "memory_budget")
            .map(|entry| entry["value"].clone())
    };
    assert_eq!(memory_budget(&completed), Some("4.25GiB".into()));
    assert_eq!(memory_budget(&failed), Some("4.25GiB".into()));
    assert_eq!(memory_budget(&explicit), None);
    assert_eq!(completed["status"], "completed_with_failures");
    assert_eq!(
        failed["analysis_specific"]["parameters"]["write_mode"],
        "append-skip-existing"
    );
}
