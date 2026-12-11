//! Tests for validating GWAS and WGR metadata against JSON schemas.
//!
//! These tests ensure that the metadata structures we serialize conform to
//! their documented JSON schemas, providing a contract for downstream consumers.

use empiroar_gwas::entities::{
    GwasErrorKind, GwasErrorPayload, GwasErrorSummary, GwasWorkUnit, LocoCoverageNumerics,
    PhenotypeRegressionStats, RegressionCounts, RegressionStatistics,
};
use empiroar_gwas::metadata::{
    BudgetEstimate, ConsistentTestTypeConfig, GwasInputPaths, GwasInputs, GwasOutputConfig,
    GwasParameters, GwasProcessingParams, GwasRunMetadata, GwasRunSettings,
    RowEffectiveMacFilterStatsMetadata, SampleSetMetadata, SampleSetVariantQcMetadata,
    SchedulingEstimate, SchedulingExecuted, SchedulingMetadata, SliceWidthSource,
    VariantFilteringMetadata, VariantQcFilterStatsMetadata, VariantQcThresholdsMetadata, GWAS_RUN,
};
use empiroar_repos::covariate_repo::{CovariateColumnNullCount, CovariateMissingnessMetadata};
use empiroar_repos::sample_intersection::{
    GlobalSampleIntersection, InputSampleCounts, PhenotypeSampleCounts,
};
use empiroar_run_metadata_conformance::validator;
use empiroar_runtime::run_metadata::{
    ResourceProfileSummary, RunKind, RunMetadataEnvelope, RunStatus,
};
use empiroar_wgr::entities::{
    L1ConvergenceMetadata, MachineInfo, WgrErrorKind, WgrErrorPayload, WgrInputs, WgrParameters,
    WgrPhenotypeResult, WgrRunMetadata, WgrSampleSetMetadata, WgrWorkUnit,
};
use empiroar_wgr::metadata::WGR_RUN;
use jsonschema::Validator;
use std::num::NonZeroUsize;

fn load_gwas_schema() -> Validator {
    validator(include_str!(
        "../../../empiroar/schemas/gwas_run_metadata.schema.json"
    ))
}

fn load_wgr_schema() -> Validator {
    validator(include_str!(
        "../../../empiroar/schemas/wgr_run_metadata.schema.json"
    ))
}

fn minimal_parameter_report() -> empiroar_runtime::parameter_report::ParameterReport {
    use empiroar_runtime::parameter_report::{ParameterKind, ParameterReportBuilder};
    ParameterReportBuilder::new()
        .defaulted("block_size", ParameterKind::Parameter, 1)
        .unwrap()
        .build()
        .unwrap()
}

/// The envelope a `RunSession` writes around `payload`, read back from storage.
fn written_envelope<P>(
    kind: RunKind,
    output_root: &str,
    run_id: &str,
    payload: P,
) -> RunMetadataEnvelope<P>
where
    P: serde::Serialize + serde::de::DeserializeOwned + Clone,
{
    use empiroar_runtime::run_metadata::{
        read_run_metadata, RunAnnotations, RunId, RunReport, RunSession,
    };
    use empiroar_storage::{InMemoryStorageBackend, StorageBackend, WriteMode};

    let storage: std::sync::Arc<dyn StorageBackend> =
        std::sync::Arc::new(InMemoryStorageBackend::new());
    let annotations = RunAnnotations {
        run_id: Some(RunId::parse(run_id).unwrap()),
        ..RunAnnotations::default()
    };
    let failed = payload.clone();
    RunSession::start(
        storage.clone(),
        kind,
        annotations,
        output_root,
        WriteMode::ErrorIfExists,
    )
    .unwrap()
    .with_parameter_report(minimal_parameter_report())
    .run(
        |_| Ok::<_, Box<dyn std::error::Error>>(((), RunReport::ok(payload))),
        || failed,
    )
    .unwrap();
    let json = read_run_metadata(storage.as_ref(), output_root, kind, run_id).unwrap();
    serde_json::from_value(json).unwrap()
}

/// Pin the clock, version, and machine stamps so fixtures are deterministic.
fn pin_stamps<P>(
    mut envelope: RunMetadataEnvelope<P>,
    duration_seconds: f64,
    machine_info: MachineInfo,
) -> RunMetadataEnvelope<P> {
    envelope.duration_seconds = duration_seconds;
    envelope.created_at = "2026-02-03T10:30:00Z".to_string();
    envelope.tool_version = "0.1.0".to_string();
    envelope.git_commit_hash = "abc123def456".to_string();
    envelope.machine_info = machine_info;
    envelope.status = RunStatus::Ok;
    envelope
}

fn wrap_gwas(payload: GwasRunMetadata) -> RunMetadataEnvelope<GwasRunMetadata> {
    let envelope = written_envelope(
        GWAS_RUN,
        "/output/gwas",
        "550e8400-e29b-41d4-a716-446655440000",
        payload,
    );
    pin_stamps(
        envelope,
        123.45,
        MachineInfo {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            num_cpus: 8,
            cpu_info: "Intel Xeon".to_string(),
            blas_backend: "Intel MKL (static)".to_string(),
            total_ram_gb: Some(64.0),
        },
    )
}

/// Create a minimal valid GWAS metadata instance for testing
fn create_minimal_gwas_metadata() -> RunMetadataEnvelope<GwasRunMetadata> {
    wrap_gwas(GwasRunMetadata {
        global_sample_intersection: GlobalSampleIntersection {
            before_intersection: InputSampleCounts {
                genotype: 20000,
                covariate: 19000,
            },
            per_phenotype: vec![
                PhenotypeSampleCounts {
                    phenotype_id: "pheno1".to_string(),
                    non_null_count: 18000,
                    n_cases: Some(5000),
                    n_controls: Some(13000),
                },
                PhenotypeSampleCounts {
                    phenotype_id: "pheno2".to_string(),
                    non_null_count: 17000,
                    n_cases: None,
                    n_controls: None,
                },
            ],
            intersected_count: 18500,
        },
        inputs: GwasInputs {
            genetic_data_path: "/data/genotypes.parquet".to_string(),
            phenotype_data_path: "/data/phenotypes.parquet".to_string(),
            covariate_data_path: Some("/data/covariates.parquet".to_string()),
            output_path: "/output/gwas".to_string(),
            variant_list_sources: Vec::new(),
        },
        parameters: GwasParameters {
            num_threads: 4,
            block_size: 1000,
            min_cell_count_threshold: 25,
            firth_threshold: 0.05,
            trait_type: Some("binary".to_string()),
            partition_columns: Some(vec![
                "sample_set_id".to_string(),
                "phenotype_id".to_string(),
            ]),
            write_mode: "error-if-exists".to_string(),
            covariate_list: Some(vec!["PC1".to_string(), "PC2".to_string()]),
            chromosomes: vec!["1".to_string(), "2".to_string()],
            consistent_test_type_across_sample_sets: false,
            consistent_test_type_mcc_threshold: 10,
            consistent_test_type_mac_threshold: 400,
            consistent_test_type_p_threshold: 0.05,
            consistent_test_type_trigger_mcc: Some(25),
            min_effective_mac_filter: None,
            max_effective_mac_filter: None,
            spa_enabled: false,
            binary_correction: Some(empiroar_gwas::binary_correction::BinaryCorrection::Firth),
            spa_pthresh: 0.05,
            fet_max_mac: Some(100),
            fet_max_emcc: Some(3.0),
            spa_fisher_below_mac: None,
            spa_fisher_below_emcc: None,
            firth_fisher_below_mac: None,
            firth_fisher_below_emcc: None,
            allow_missing_covariates: false,
            allow_missing_loco_offsets: Some(false),
            min_case_count: None,
            min_case_count_overrides: None,
            min_control_count: None,
            min_control_count_overrides: None,
            output_columns: None,
            firth_se: "lrt".to_string(),
            common_carrier_threshold: Some(1000),
            min_qt_samples: Some(3),
        },
        total_results_count: 50000,
        variants_processed_count: 10000,
        phenotype_ids_processed: vec!["pheno1".to_string(), "pheno2".to_string()],
        sample_set_ids: vec!["EUR".to_string(), "AFR".to_string()],
        results_file_count: 20,
        sample_sets: vec![
            SampleSetMetadata {
                sample_set_id: "EUR".to_string(),
                sample_count: 10000,
                file_sample_count: Some(12000),
                intersected_sample_count: 9500,
                phenotype_sample_counts: vec![
                    PhenotypeSampleCounts {
                        phenotype_id: "pheno1".to_string(),
                        non_null_count: 9000,
                        n_cases: Some(2500),
                        n_controls: Some(6500),
                    },
                    PhenotypeSampleCounts {
                        phenotype_id: "pheno2".to_string(),
                        non_null_count: 8500,
                        n_cases: None,
                        n_controls: None,
                    },
                ],
                sample_set_source_path: Some("/data/EUR.fam".to_string()),
                loco_used: true,
                loco_root_resolved_path: Some("/data/loco/EUR".to_string()),
                results_count: 30000,
                results_file_count: 12,
                output_partition_root: "/output/gwas/sample_set_id=EUR".to_string(),
                phenotype_timings: Vec::new(),
                regression_stats: Some(RegressionStatistics {
                    counts: RegressionCounts {
                        n_score_tests: 28000,
                        n_spa_tests: 600,
                        n_firth_regressions: 1500,
                        n_fisher_exact: 500,
                        n_fisher_exact_by_route: Default::default(),
                        n_linear_regressions: 0,
                    },
                    processing_time_seconds: 60.5,
                }),
                phenotype_stats: vec![PhenotypeRegressionStats {
                    phenotype_id: "pheno1".to_string(),
                    results_count: 30600,
                    counts: RegressionCounts {
                        n_score_tests: 28000,
                        n_spa_tests: 600,
                        n_firth_regressions: 1500,
                        n_fisher_exact: 500,
                        n_fisher_exact_by_route: Default::default(),
                        n_linear_regressions: 0,
                    },
                }],
                covariate_missingness: None,
            },
            SampleSetMetadata {
                sample_set_id: "AFR".to_string(),
                sample_count: 5000,
                file_sample_count: Some(6000),
                intersected_sample_count: 4800,
                phenotype_sample_counts: vec![
                    PhenotypeSampleCounts {
                        phenotype_id: "pheno1".to_string(),
                        non_null_count: 4500,
                        n_cases: Some(1200),
                        n_controls: Some(3300),
                    },
                    PhenotypeSampleCounts {
                        phenotype_id: "pheno2".to_string(),
                        non_null_count: 4200,
                        n_cases: None,
                        n_controls: None,
                    },
                ],
                sample_set_source_path: Some("/data/AFR.fam".to_string()),
                loco_used: true,
                loco_root_resolved_path: Some("/data/loco/AFR".to_string()),
                results_count: 20000,
                results_file_count: 8,
                output_partition_root: "/output/gwas/sample_set_id=AFR".to_string(),
                phenotype_timings: Vec::new(),
                regression_stats: None,
                phenotype_stats: Vec::new(),
                covariate_missingness: None,
            },
        ],
        error_summary: None,
        gated_sample_sets: Vec::new(),
        dropped_covariates: Vec::new(),
        variant_filtering: None,
        covariate_preflight: None,
        effect_allele_orientation: "alt".to_string(),
        resolved_strategy: None,
        scheduling: None,
        error_message: None,
    })
}

/// Create a full GWAS metadata instance with all optional fields populated
fn create_full_gwas_metadata() -> RunMetadataEnvelope<GwasRunMetadata> {
    let mut metadata = create_minimal_gwas_metadata();
    metadata.tags = vec!["test".to_string(), "v1".to_string()];
    metadata.analysis_specific.error_message = Some("Failed to get block metadata: boom".into());

    metadata.resource_profile = Some(ResourceProfileSummary {
        mem_resident_min_gib: 2.5,
        mem_resident_max_gib: 8.2,
        mem_resident_mean_gib: 5.1,
        cpu_min_pct: 10.0,
        cpu_max_pct: 95.0,
        cpu_mean_pct: 75.0,
    });

    let mut builder: empiroar_runtime::run_errors::SummaryBuilder<
        GwasWorkUnit,
        GwasErrorKind,
        GwasErrorPayload,
    > = empiroar_runtime::run_errors::SummaryBuilder::new();
    {
        // Touch the type alias so unused import warnings stay quiet.
        let _phantom: Option<GwasErrorSummary> = None;
        drop(_phantom);
    }
    let key = |ss: &str, p: &str, c: &str| -> GwasWorkUnit {
        GwasWorkUnit::new(
            std::sync::Arc::from(ss),
            std::sync::Arc::from(p),
            std::sync::Arc::from(c),
        )
    };
    builder.record_exception(
        key("EUR", "pheno1", "21"),
        GwasErrorKind::FirthFit,
        5,
        Some("Firth failed: fit (no convergence)".to_string()),
    );
    builder.record_exception(
        key("EUR", "pheno1", "21"),
        GwasErrorKind::ScoreComputation,
        2,
        None,
    );
    builder.record_failure(
        key("EUR", "pheno3", "1"),
        GwasErrorKind::LocoSkip,
        Some("Missing LOCO offsets".to_string()),
    );
    builder.record_diagnostic(
        key("EUR", "pheno1", "21"),
        GwasErrorKind::PartialLocoCoverage,
        GwasErrorPayload::LocoCoverage(LocoCoverageNumerics {
            n_cohort_eligible: 9000,
            n_loco_missing: 37,
        }),
        None,
    );
    builder.record_diagnostic(
        key("AFR", "pheno2", "22"),
        GwasErrorKind::PartialLocoCoverage,
        GwasErrorPayload::LocoCoverage(LocoCoverageNumerics {
            n_cohort_eligible: 4200,
            n_loco_missing: 12,
        }),
        None,
    );
    metadata.analysis_specific.error_summary = Some(
        builder
            .with_work_units_planned(4)
            .with_work_units_with_results(3)
            .finish(),
    );
    metadata.analysis_specific.dropped_covariates =
        vec!["PC5".to_string(), "NonExistent".to_string()];
    metadata.analysis_specific.variant_filtering = Some(VariantFilteringMetadata {
        variant_qc_active: true,
        variants_considered_count: 10000,
        global_target_variants_present: true,
        global_target_variants_count: Some(500),
        sample_set_qc: vec![SampleSetVariantQcMetadata {
            sample_set_id: "EUR".to_string(),
            configured_thresholds: VariantQcThresholdsMetadata {
                min_mac: Some(10),
                max_mac: None,
                min_maf: Some(0.01),
                max_maf: None,
                max_missing: Some(0.05),
                variant_list_present: true,
                variant_list_source: Some("inline_csv".to_string()),
                variant_list_variant_count: Some(500),
            },
            stats: Some(VariantQcFilterStatsMetadata {
                total_input: 10000,
                passed: 8200,
                rejected_by_min_mac: 1200,
                rejected_by_max_mac: 0,
                rejected_by_min_maf: 400,
                rejected_by_max_maf: 0,
                rejected_by_max_missing: 200,
            }),
        }],
        row_effective_mac_filter: vec![RowEffectiveMacFilterStatsMetadata {
            sample_set_id: "EUR".to_string(),
            dropped_below_min: 80,
            dropped_above_max: 10,
            total_dropped: 90,
        }],
    });
    metadata.analysis_specific.scheduling = Some(SchedulingMetadata::new(
        SchedulingEstimate {
            source: SliceWidthSource::Budget(BudgetEstimate {
                budget_bytes: 48 << 30,
                baseline_bytes: 6 << 30,
                per_phenotype_bytes: 64 << 20,
                availability_pass_bytes: 2 << 30,
            }),
            width: NonZeroUsize::new(600).unwrap(),
        },
        Some(SchedulingExecuted {
            width: NonZeroUsize::new(500).unwrap(),
            slice_count: 1,
            genotype_passes: 1,
        }),
        metadata.resource_profile.as_ref(),
    ));

    metadata
}

fn corrupt_analysis_specific_types(mut json_value: serde_json::Value) -> serde_json::Value {
    json_value["analysis_specific"]["sample_sets"] = serde_json::json!("not-an-array");
    json_value["analysis_specific"]["parameters"] = serde_json::json!(42);
    json_value
}

fn wrap_wgr(payload: WgrRunMetadata) -> RunMetadataEnvelope<WgrRunMetadata> {
    let envelope = written_envelope(
        WGR_RUN,
        "/output/wgr",
        "550e8400-e29b-41d4-a716-446655440001",
        payload,
    );
    pin_stamps(
        envelope,
        300.5,
        MachineInfo {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            num_cpus: 16,
            cpu_info: "AMD EPYC".to_string(),
            blas_backend: "Intel MKL (static)".to_string(),
            total_ram_gb: Some(128.0),
        },
    )
}

/// Create a minimal valid WGR metadata instance for testing
fn create_minimal_wgr_metadata() -> RunMetadataEnvelope<WgrRunMetadata> {
    let mut offsets_rel_paths = indexmap::IndexMap::new();
    offsets_rel_paths.insert("1".to_string(), "offsets/chr1.parquet".to_string());
    offsets_rel_paths.insert("2".to_string(), "offsets/chr2.parquet".to_string());

    wrap_wgr(WgrRunMetadata {
        global_sample_intersection: GlobalSampleIntersection {
            before_intersection: InputSampleCounts {
                genotype: 55000,
                covariate: 53000,
            },
            per_phenotype: vec![PhenotypeSampleCounts {
                phenotype_id: "height".to_string(),
                non_null_count: 48000,
                n_cases: None,
                n_controls: None,
            }],
            intersected_count: 50000,
        },
        inputs: WgrInputs {
            genotype_file_path: Some("/data/genotypes.parquet".to_string()),
            phenotype_file_path: Some("/data/phenotypes.parquet".to_string()),
            covariate_file_path: Some("/data/covariates.parquet".to_string()),
            output_path: "/output/loco".to_string(),
            variant_list_sources: Vec::new(),
        },
        parameters: WgrParameters {
            cv_folds: 5,
            variants_per_block: 1000,
            num_threads: 8,
            n_covariates: 3,
            write_mode: "error-if-exists".to_string(),
            covariate_list: Some(vec![
                "PC1".to_string(),
                "PC2".to_string(),
                "Age".to_string(),
            ]),
            gram_strategy: Some("Independent".to_string()),
            emit_fold_assignments: None,
            allow_missing_covariates: false,
            min_case_count: None,
            min_case_count_overrides: None,
            min_control_count: None,
            min_control_count_overrides: None,
            min_qt_samples: 3,
        },
        phenotype_ids_processed: vec!["height".to_string()],
        sample_set_ids: vec!["EUR".to_string()],
        sample_sets: vec![WgrSampleSetMetadata {
            sample_set_id: "EUR".to_string(),
            sample_count: 55000,
            intersected_sample_count: 50000,
            phenotype_sample_counts: vec![PhenotypeSampleCounts {
                phenotype_id: "height".to_string(),
                non_null_count: 48000,
                n_cases: None,
                n_controls: None,
            }],
            phenotype_results: vec![WgrPhenotypeResult {
                phenotype_id: "height".to_string(),
                status: empiroar_wgr::WgrPhenotypeRunStatus::Ok,
                n_non_null_samples: 48000,
                n_cases: None,
                n_controls: None,
                offsets_rel_paths,
                level0_cache_rel_paths: None,
                cpu_time_level_0_seconds: None,
                cpu_time_gram_matrix_seconds: None,
                cpu_time_preprocess_seconds: None,
                duration_level_1_seconds: None,
                error_message: None,
                error_stage: None,
                missingness_rate: None,
                valid_per_fold: Vec::new(),
                missing_per_fold: Vec::new(),
                dimensions: None,
                convergence: None,
            }],
            output_partition_root: "/output/loco".to_string(),
            sample_set_source_path: None,
            fold_assignments_rel_path: None,
            variant_qc: None,
            covariate_missingness: None,
        }],
        dropped_covariates: vec![],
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
    })
}

/// Create a full WGR metadata instance with all optional fields populated
fn create_full_wgr_metadata() -> RunMetadataEnvelope<WgrRunMetadata> {
    let mut metadata = create_minimal_wgr_metadata();

    metadata.analysis_specific.data_loading_seconds = Some(20.0);
    metadata.analysis_specific.duration_level_0_seconds = Some(180.5);
    metadata.analysis_specific.duration_level_1_seconds = Some(100.0);
    metadata.analysis_specific.level0_block_duration_seconds_min = Some(0.5);
    metadata.analysis_specific.level0_block_duration_seconds_max = Some(2.1);
    metadata.analysis_specific.level0_block_duration_seconds_avg = Some(1.2);
    metadata.analysis_specific.shared_preprocess_time_seconds = Some(45.0);
    metadata.analysis_specific.shared_gram_time_seconds = Some(90.0);

    metadata.resource_profile = Some(ResourceProfileSummary {
        mem_resident_min_gib: 4.0,
        mem_resident_max_gib: 16.5,
        mem_resident_mean_gib: 10.2,
        cpu_min_pct: 20.0,
        cpu_max_pct: 100.0,
        cpu_mean_pct: 85.0,
    });

    metadata.analysis_specific.dropped_covariates = vec!["PC10".to_string()];

    // Override to BT phenotype with case/control counts for full coverage
    metadata.analysis_specific.phenotype_ids_processed = vec!["disease_status".to_string()];
    metadata
        .analysis_specific
        .global_sample_intersection
        .per_phenotype = vec![
        PhenotypeSampleCounts {
            phenotype_id: "disease_status".to_string(),
            non_null_count: 48000,
            n_cases: Some(12500),
            n_controls: Some(35500),
        },
        PhenotypeSampleCounts {
            phenotype_id: "height".to_string(),
            non_null_count: 48000,
            n_cases: None,
            n_controls: None,
        },
    ];

    // Update sample set with BT phenotype result and per-phenotype timing
    let mut offsets = indexmap::IndexMap::new();
    offsets.insert("1".to_string(), "offsets/chr1.parquet".to_string());
    offsets.insert("2".to_string(), "offsets/chr2.parquet".to_string());
    metadata.analysis_specific.sample_sets = vec![WgrSampleSetMetadata {
        sample_set_id: "EUR".to_string(),
        sample_count: 55000,
        intersected_sample_count: 50000,
        phenotype_sample_counts: vec![PhenotypeSampleCounts {
            phenotype_id: "disease_status".to_string(),
            non_null_count: 47000,
            n_cases: Some(12000),
            n_controls: Some(35000),
        }],
        phenotype_results: vec![WgrPhenotypeResult {
            phenotype_id: "disease_status".to_string(),
            status: empiroar_wgr::WgrPhenotypeRunStatus::Ok,
            n_non_null_samples: 47000,
            n_cases: Some(12000),
            n_controls: Some(35000),
            offsets_rel_paths: offsets,
            level0_cache_rel_paths: Some(vec![
                "cache/level0_block0.parquet".to_string(),
                "cache/level0_block1.parquet".to_string(),
            ]),
            cpu_time_level_0_seconds: Some(15.2),
            cpu_time_gram_matrix_seconds: Some(10.0),
            cpu_time_preprocess_seconds: Some(5.1),
            duration_level_1_seconds: Some(100.2),
            error_message: None,
            error_stage: None,
            missingness_rate: None,
            valid_per_fold: Vec::new(),
            missing_per_fold: Vec::new(),
            dimensions: None,
            convergence: None,
        }],
        output_partition_root: "/output/loco".to_string(),
        sample_set_source_path: Some("/data/eur.fam".to_string()),
        variant_qc: None,
        fold_assignments_rel_path: Some(
            "fold_assignments/fold_assignments__550e8400.tsv".to_string(),
        ),
        covariate_missingness: None,
    }];

    metadata
}

#[test]
fn test_gwas_minimal_metadata_conforms_to_schema() {
    let validator = load_gwas_schema();
    let metadata = create_minimal_gwas_metadata();

    let json_value: serde_json::Value =
        serde_json::to_value(&metadata).expect("Failed to serialize GWAS metadata");

    let errors: Vec<String> = validator
        .iter_errors(&json_value)
        .map(|e| format!("  - {}: {}", e.instance_path, e))
        .collect();

    if !errors.is_empty() {
        panic!(
            "Minimal GWAS metadata does not conform to schema:\n{}",
            errors.join("\n")
        );
    }
}

#[test]
fn test_gwas_full_metadata_conforms_to_schema() {
    let validator = load_gwas_schema();
    let metadata = create_full_gwas_metadata();

    let json_value: serde_json::Value =
        serde_json::to_value(&metadata).expect("Failed to serialize GWAS metadata");

    let errors: Vec<String> = validator
        .iter_errors(&json_value)
        .map(|e| format!("  - {}: {}", e.instance_path, e))
        .collect();

    if !errors.is_empty() {
        panic!(
            "Full GWAS metadata does not conform to schema:\n{}",
            errors.join("\n")
        );
    }
}

#[test]
fn test_wgr_minimal_metadata_conforms_to_schema() {
    let validator = load_wgr_schema();
    let metadata = create_minimal_wgr_metadata();

    let json_value: serde_json::Value =
        serde_json::to_value(&metadata).expect("Failed to serialize WGR metadata");

    assert!(json_value["analysis_specific"]["sample_sets"].is_array());
    assert!(json_value["analysis_specific"]["parameters"].is_object());
    assert!(json_value["analysis_specific"]["inputs"].is_object());
    assert!(json_value["analysis_specific"]["global_sample_intersection"].is_object());

    let errors: Vec<String> = validator
        .iter_errors(&json_value)
        .map(|e| format!("  - {}: {}", e.instance_path, e))
        .collect();

    if !errors.is_empty() {
        panic!(
            "Minimal WGR metadata does not conform to schema:\n{}",
            errors.join("\n")
        );
    }
}

#[test]
fn test_wgr_full_metadata_conforms_to_schema() {
    let validator = load_wgr_schema();
    let metadata = create_full_wgr_metadata();

    let json_value: serde_json::Value =
        serde_json::to_value(&metadata).expect("Failed to serialize WGR metadata");

    assert!(json_value["analysis_specific"]["sample_sets"].is_array());
    assert!(json_value["analysis_specific"]["parameters"].is_object());
    assert!(json_value["analysis_specific"]["duration_level_0_seconds"].is_number());
    assert!(json_value["analysis_specific"]["dropped_covariates"].is_array());

    let errors: Vec<String> = validator
        .iter_errors(&json_value)
        .map(|e| format!("  - {}: {}", e.instance_path, e))
        .collect();

    if !errors.is_empty() {
        panic!(
            "Full WGR metadata does not conform to schema:\n{}",
            errors.join("\n")
        );
    }
}

#[test]
fn test_gwas_metadata_with_null_optionals_conforms() {
    let validator = load_gwas_schema();

    // Create metadata with null optional fields
    let metadata = wrap_gwas(GwasRunMetadata {
        global_sample_intersection: GlobalSampleIntersection {
            before_intersection: InputSampleCounts {
                genotype: 1000,
                covariate: 1000,
            },
            per_phenotype: vec![],
            intersected_count: 1000,
        },
        inputs: GwasInputs {
            genetic_data_path: "/data/geno.parquet".to_string(),
            phenotype_data_path: "/data/pheno.parquet".to_string(),
            covariate_data_path: None, // No covariates
            output_path: "/output".to_string(),
            variant_list_sources: Vec::new(),
        },
        parameters: GwasParameters {
            num_threads: 4,
            block_size: 500,
            min_cell_count_threshold: 10,
            firth_threshold: 0.01,
            trait_type: None,        // Auto-detect
            partition_columns: None, // Flat output
            write_mode: "overwrite".to_string(),
            covariate_list: None, // No covariates
            chromosomes: vec!["1".to_string()],
            consistent_test_type_across_sample_sets: false,
            consistent_test_type_mcc_threshold: 10,
            consistent_test_type_mac_threshold: 400,
            consistent_test_type_p_threshold: 0.05,
            consistent_test_type_trigger_mcc: Some(25),
            min_effective_mac_filter: None,
            max_effective_mac_filter: None,
            spa_enabled: false,
            binary_correction: Some(empiroar_gwas::binary_correction::BinaryCorrection::Firth),
            spa_pthresh: 0.05,
            fet_max_mac: Some(100),
            fet_max_emcc: Some(3.0),
            spa_fisher_below_mac: None,
            spa_fisher_below_emcc: None,
            firth_fisher_below_mac: None,
            firth_fisher_below_emcc: None,
            allow_missing_covariates: false,
            allow_missing_loco_offsets: Some(false),
            min_case_count: None,
            min_case_count_overrides: None,
            min_control_count: None,
            min_control_count_overrides: None,
            output_columns: None,
            firth_se: "wald".to_string(),
            common_carrier_threshold: Some(1000),
            min_qt_samples: Some(3),
        },
        total_results_count: 1000,
        variants_processed_count: 500,
        phenotype_ids_processed: vec!["bp".to_string()],
        sample_set_ids: vec!["ALL".to_string()],
        results_file_count: 1,
        sample_sets: vec![SampleSetMetadata {
            sample_set_id: "ALL".to_string(),
            sample_count: 1000,
            file_sample_count: None,
            intersected_sample_count: 1000,
            phenotype_sample_counts: vec![],
            sample_set_source_path: None,
            loco_used: false,
            loco_root_resolved_path: None,
            results_count: 1000,
            results_file_count: 1,
            output_partition_root: "/output".to_string(),
            phenotype_timings: Vec::new(),
            regression_stats: None,
            phenotype_stats: Vec::new(),
            covariate_missingness: None,
        }],
        error_summary: None,
        gated_sample_sets: Vec::new(),
        dropped_covariates: Vec::new(),
        variant_filtering: None,
        covariate_preflight: None,
        effect_allele_orientation: "alt".to_string(),
        resolved_strategy: None,
        scheduling: None,
        error_message: None,
    });

    let json_value: serde_json::Value =
        serde_json::to_value(&metadata).expect("Failed to serialize GWAS metadata");

    let errors: Vec<String> = validator
        .iter_errors(&json_value)
        .map(|e| format!("  - {}: {}", e.instance_path, e))
        .collect();

    if !errors.is_empty() {
        panic!(
            "GWAS metadata with null optionals does not conform to schema:\n{}",
            errors.join("\n")
        );
    }
}

/// A pre-change sidecar omits `parameters.firth_se`. Rust and Python read that
/// as `wald`; the schema must accept the same document.
#[test]
fn test_gwas_schema_accepts_parameters_without_firth_se() {
    let validator = load_gwas_schema();
    let mut json_value =
        serde_json::to_value(create_minimal_gwas_metadata()).expect("serialize minimal metadata");
    let parameters = json_value["analysis_specific"]["parameters"]
        .as_object_mut()
        .expect("parameters object");
    assert!(
        parameters.remove("firth_se").is_some(),
        "the fixture writer must still emit firth_se so this test deletes a real field"
    );
    let errors = schema_errors(&validator, &json_value);
    assert!(
        errors.is_empty(),
        "old document without parameters.firth_se must validate:\n{}",
        errors.join("\n")
    );
}

/// A sidecar written before `--binary-correction` omits
/// `parameters.binary_correction`. The schema accepts that document and every
/// recorded choice, and rejects a token the writer cannot produce.
#[test]
fn test_gwas_schema_binary_correction_is_optional_and_closed() {
    let validator = load_gwas_schema();
    let mut json_value =
        serde_json::to_value(create_minimal_gwas_metadata()).expect("serialize minimal metadata");
    assert_eq!(
        json_value["analysis_specific"]["parameters"]["binary_correction"],
        "firth"
    );
    for choice in empiroar_gwas::binary_correction::BinaryCorrection::ALL {
        json_value["analysis_specific"]["parameters"]["binary_correction"] =
            serde_json::json!(choice);
        let errors = schema_errors(&validator, &json_value);
        assert!(
            errors.is_empty(),
            "{choice} must validate:\n{}",
            errors.join("\n")
        );
    }
    json_value["analysis_specific"]["parameters"]["binary_correction"] =
        serde_json::json!("spa_firth");
    assert!(
        !schema_errors(&validator, &json_value).is_empty(),
        "an unknown binary_correction token must not validate"
    );
    json_value["analysis_specific"]["parameters"]
        .as_object_mut()
        .expect("parameters object")
        .remove("binary_correction");
    let errors = schema_errors(&validator, &json_value);
    assert!(
        errors.is_empty(),
        "old document without parameters.binary_correction must validate:\n{}",
        errors.join("\n")
    );
}

/// A sidecar written before `--min-qt-samples` omits
/// `parameters.min_qt_samples`. Readers treat that absence as the historical
/// hardcoded floor of 10; the schema must accept the same document.
#[test]
fn test_gwas_schema_accepts_parameters_without_min_qt_samples() {
    let validator = load_gwas_schema();
    let mut json_value =
        serde_json::to_value(create_minimal_gwas_metadata()).expect("serialize minimal metadata");
    let parameters = json_value["analysis_specific"]["parameters"]
        .as_object_mut()
        .expect("parameters object");
    assert!(
        parameters.remove("min_qt_samples").is_some(),
        "the fixture writer must still emit min_qt_samples so this test deletes a real field"
    );
    let errors = schema_errors(&validator, &json_value);
    assert!(
        errors.is_empty(),
        "old document without parameters.min_qt_samples must validate:\n{}",
        errors.join("\n")
    );
}

/// A sidecar written before the carrier-count planner omits
/// `parameters.common_carrier_threshold`. Readers treat that absence as
/// unrecorded; the schema must accept the same document.
#[test]
fn test_gwas_schema_accepts_parameters_without_common_carrier_threshold() {
    let validator = load_gwas_schema();
    let mut json_value =
        serde_json::to_value(create_minimal_gwas_metadata()).expect("serialize minimal metadata");
    let parameters = json_value["analysis_specific"]["parameters"]
        .as_object_mut()
        .expect("parameters object");
    assert!(
        parameters.remove("common_carrier_threshold").is_some(),
        "the fixture writer must still emit common_carrier_threshold so this test deletes a real field"
    );
    let errors = schema_errors(&validator, &json_value);
    assert!(
        errors.is_empty(),
        "old document without parameters.common_carrier_threshold must validate:\n{}",
        errors.join("\n")
    );
}

#[test]
fn test_wgr_metadata_with_null_optionals_conforms() {
    let validator = load_wgr_schema();

    let mut offsets_rel_paths = indexmap::IndexMap::new();
    offsets_rel_paths.insert("22".to_string(), "offsets/chr22.parquet".to_string());

    let metadata = wrap_wgr(WgrRunMetadata {
        global_sample_intersection: GlobalSampleIntersection {
            before_intersection: InputSampleCounts {
                genotype: 12000,
                covariate: 12000,
            },
            per_phenotype: vec![PhenotypeSampleCounts {
                phenotype_id: "bmi".to_string(),
                non_null_count: 10000,
                n_cases: None,
                n_controls: None,
            }],
            intersected_count: 10000,
        },
        inputs: WgrInputs {
            genotype_file_path: None,
            phenotype_file_path: None,
            covariate_file_path: None,
            output_path: "/output".to_string(),
            variant_list_sources: Vec::new(),
        },
        parameters: WgrParameters {
            cv_folds: 5,
            variants_per_block: 500,
            num_threads: 32,
            n_covariates: 0,
            write_mode: "overwrite".to_string(),
            covariate_list: None,
            gram_strategy: Some("Independent".to_string()),
            emit_fold_assignments: None,
            allow_missing_covariates: false,
            min_case_count: None,
            min_case_count_overrides: None,
            min_control_count: None,
            min_control_count_overrides: None,
            min_qt_samples: 3,
        },
        phenotype_ids_processed: vec!["bmi".to_string()],
        sample_set_ids: vec!["ALL".to_string()],
        sample_sets: vec![WgrSampleSetMetadata {
            sample_set_id: "ALL".to_string(),
            sample_count: 12000,
            intersected_sample_count: 10000,
            phenotype_sample_counts: vec![],
            phenotype_results: vec![WgrPhenotypeResult {
                phenotype_id: "bmi".to_string(),
                status: empiroar_wgr::WgrPhenotypeRunStatus::Ok,
                n_non_null_samples: 9500,
                n_cases: None,
                n_controls: None,
                offsets_rel_paths,
                level0_cache_rel_paths: None,
                cpu_time_level_0_seconds: None,
                cpu_time_gram_matrix_seconds: None,
                cpu_time_preprocess_seconds: None,
                duration_level_1_seconds: None,
                error_message: None,
                error_stage: None,
                missingness_rate: None,
                valid_per_fold: Vec::new(),
                missing_per_fold: Vec::new(),
                dimensions: None,
                convergence: None,
            }],
            output_partition_root: "/output".to_string(),
            sample_set_source_path: None,
            fold_assignments_rel_path: None,
            variant_qc: None,
            covariate_missingness: None,
        }],
        dropped_covariates: vec![],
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
    });

    let json_value: serde_json::Value =
        serde_json::to_value(&metadata).expect("Failed to serialize WGR metadata");

    let errors: Vec<String> = validator
        .iter_errors(&json_value)
        .map(|e| format!("  - {}: {}", e.instance_path, e))
        .collect();

    if !errors.is_empty() {
        panic!(
            "WGR metadata with null optionals does not conform to schema:\n{}",
            errors.join("\n")
        );
    }
}

fn assert_schema_valid(validator: &Validator, label: &str, value: &serde_json::Value) {
    let errors: Vec<String> = validator
        .iter_errors(value)
        .map(|e| format!("  - {}: {}", e.instance_path, e))
        .collect();
    if !errors.is_empty() {
        panic!("{label} does not conform to schema:\n{}", errors.join("\n"));
    }
}

#[test]
fn failed_gwas_and_wgr_payloads_conform_to_schema() {
    let gwas = GwasRunMetadata::without_results(GwasRunSettings {
        output_root: "/output/gwas".to_string(),
        paths: GwasInputPaths {
            genetic_data_path: "/data/geno".to_string(),
            phenotype_data_path: "/data/pheno".to_string(),
            covariate_data_path: None,
            variant_list_sources: Vec::new(),
        },
        processing: GwasProcessingParams::default(),
        output: GwasOutputConfig {
            partition_columns: None,
            write_mode: empiroar_storage::WriteMode::ErrorIfExists,
            chromosomes: Vec::new(),
            output_columns: None,
        },
        consistent_test_type: ConsistentTestTypeConfig::default(),
        resolved_strategy: None,
        scheduling: Some(SchedulingEstimate {
            source: SliceWidthSource::Explicit,
            width: NonZeroUsize::new(100).unwrap(),
        }),
    });
    assert_eq!(
        serde_json::to_value(gwas.scheduling).unwrap(),
        serde_json::json!({ "estimated": { "source": "explicit", "width": 100 } })
    );
    let mut gwas_envelope = wrap_gwas(gwas);
    gwas_envelope.status = RunStatus::Failed;
    let gwas_json = serde_json::to_value(&gwas_envelope).expect("serialize failed gwas");
    assert_schema_valid(&load_gwas_schema(), "failed GWAS sidecar", &gwas_json);

    let wgr = empiroar_wgr::metadata::failed_run_payload(
        WgrInputs {
            genotype_file_path: Some("/data/geno".to_string()),
            phenotype_file_path: None,
            covariate_file_path: None,
            output_path: "/output/wgr".to_string(),
            variant_list_sources: Vec::new(),
        },
        empiroar_wgr::metadata::WgrRunSettings {
            num_threads: 4,
            variants_per_block: 1000,
            write_mode: empiroar_storage::WriteMode::ErrorIfExists,
            covariate_list: None,
            gram_strategy: empiroar_wgr::GramStrategy::default(),
            emit_fold_assignments: false,
            allow_missing_covariates: false,
            min_case_count: None,
            min_case_count_overrides: None,
            min_control_count: None,
            min_control_count_overrides: None,
            min_qt_samples: 3,
        },
    );
    let mut wgr_envelope = wrap_wgr(wgr);
    wgr_envelope.status = RunStatus::Failed;
    let wgr_json = serde_json::to_value(&wgr_envelope).expect("serialize failed wgr");
    assert_eq!(
        wgr_json["analysis_specific"]["parameters"]["gram_strategy"],
        "Independent"
    );
    assert_schema_valid(&load_wgr_schema(), "failed WGR sidecar", &wgr_json);

    let summarized = create_full_wgr_metadata();
    let summarized_json = serde_json::to_value(&summarized).expect("serialize summarized wgr");
    assert_schema_valid(
        &load_wgr_schema(),
        "summarized WGR sidecar",
        &summarized_json,
    );
}

/// A sidecar written before `--min-qt-samples` omits
/// `parameters.min_qt_samples`. Readers treat that absence as no quantitative
/// floor; the schema must accept the same document.
#[test]
fn test_wgr_schema_accepts_parameters_without_min_qt_samples() {
    let validator = load_wgr_schema();
    let mut json_value =
        serde_json::to_value(create_minimal_wgr_metadata()).expect("serialize minimal metadata");
    let parameters = json_value["analysis_specific"]["parameters"]
        .as_object_mut()
        .expect("parameters object");
    assert!(
        parameters.remove("min_qt_samples").is_some(),
        "the fixture writer must still emit min_qt_samples so this test deletes a real field"
    );
    let errors = schema_errors(&validator, &json_value);
    assert!(
        errors.is_empty(),
        "old document without parameters.min_qt_samples must validate:\n{}",
        errors.join("\n")
    );
}

#[test]
fn wgr_case_count_gate_payload_conforms_and_unset_omits_min_case_count() {
    let validator = load_wgr_schema();

    let unset = serde_json::to_value(create_minimal_wgr_metadata()).unwrap();
    assert!(unset["analysis_specific"]["parameters"]
        .get("min_case_count")
        .is_none());
    assert!(unset["analysis_specific"]["parameters"]
        .get("min_case_count_overrides")
        .is_none());
    assert_schema_valid(&validator, "unset WGR gate", &unset);

    let mut builder: empiroar_runtime::run_errors::SummaryBuilder<
        WgrWorkUnit,
        WgrErrorKind,
        WgrErrorPayload,
    > = empiroar_runtime::run_errors::SummaryBuilder::new();
    builder.record_diagnostic(
        WgrWorkUnit::new("AFR", "rare_afr"),
        WgrErrorKind::InsufficientCases,
        serde_json::from_value(serde_json::json!({
            "payload_kind": "case_count_gate",
            "n_cases": 3,
            "n_controls": 840,
            "threshold": 10,
            "threshold_source": "override"
        }))
        .expect("case_count_gate payload"),
        Some(
            "Insufficient cases (n_cases=3 < min_case_count=10 from override; n_controls=840)"
                .to_string(),
        ),
    );
    let summary = builder
        .with_work_units_planned(1)
        .with_work_units_with_results(0)
        .finish();

    let mut metadata = create_minimal_wgr_metadata();
    metadata.analysis_specific.parameters.min_case_count = Some(10);
    metadata
        .analysis_specific
        .parameters
        .min_case_count_overrides =
        Some(std::collections::BTreeMap::from([("AFR".to_string(), 2)]));
    metadata.analysis_specific.error_summary = Some(summary);
    metadata.analysis_specific.sample_sets[0]
        .phenotype_results
        .clear();
    metadata.analysis_specific.phenotype_ids_processed.clear();

    let json = serde_json::to_value(&metadata).unwrap();
    assert_eq!(
        json["analysis_specific"]["error_summary"]["diagnostics"][0]["kind"],
        "insufficient_cases"
    );
    assert_eq!(
        json["analysis_specific"]["error_summary"]["diagnostics"][0]["payload"]["payload_kind"],
        "case_count_gate"
    );
    assert_schema_valid(&validator, "WGR case_count_gate payload", &json);
}

#[test]
fn test_schema_rejects_invalid_gwas_metadata() {
    let validator = load_gwas_schema();

    // Create invalid metadata missing required fields
    let invalid_json = serde_json::json!({
        "run_id": "not-a-uuid",
        "created_at": "invalid-date",
        // Missing most required fields
    });

    let errors: Vec<_> = validator.iter_errors(&invalid_json).collect();
    assert!(
        !errors.is_empty(),
        "Schema should reject invalid GWAS metadata"
    );
}

#[test]
fn test_schema_rejects_invalid_wgr_metadata() {
    let validator = load_wgr_schema();

    // Create invalid metadata with wrong types
    let invalid_json = serde_json::json!({
        "run_id": 12345,  // Should be string
        "duration_seconds": "not a number",  // Should be number
    });

    let errors: Vec<_> = validator.iter_errors(&invalid_json).collect();
    assert!(
        !errors.is_empty(),
        "Schema should reject invalid WGR metadata"
    );
}

/// Budget fields appear exactly when a budget chose the width.
#[test]
fn test_gwas_schema_ties_the_budget_fields_to_the_width_source() {
    let validator = load_gwas_schema();
    let budgeted = serde_json::to_value(create_full_gwas_metadata()).unwrap();
    assert_schema_valid(&validator, "budgeted scheduling", &budgeted);
    let with_estimated = |edit: &dyn Fn(&mut serde_json::Map<String, serde_json::Value>)| {
        let mut doc = budgeted.clone();
        edit(
            doc["analysis_specific"]["scheduling"]["estimated"]
                .as_object_mut()
                .unwrap(),
        );
        doc
    };
    const BUDGET_FIELDS: [&str; 4] = [
        "budget_bytes",
        "baseline_bytes",
        "per_phenotype_bytes",
        "availability_pass_bytes",
    ];
    let explicit = with_estimated(&|estimated| {
        estimated.insert("source".into(), "explicit".into());
        BUDGET_FIELDS.iter().for_each(|field| {
            estimated.remove(*field);
        });
    });
    assert_schema_valid(&validator, "explicit scheduling", &explicit);

    let explicit_with_a_budget = with_estimated(&|estimated| {
        estimated.insert("source".into(), "explicit".into());
    });
    let budget_without_a_baseline = with_estimated(&|estimated| {
        estimated.remove("baseline_bytes");
    });
    for (label, doc) in [
        ("explicit with budget_bytes", explicit_with_a_budget),
        ("budget without baseline_bytes", budget_without_a_baseline),
    ] {
        assert!(
            validator.iter_errors(&doc).next().is_some(),
            "{label} was accepted"
        );
    }
}

/// Each scheduling object is closed and its counts and source are bounded.
#[test]
fn test_gwas_schema_rejects_malformed_scheduling() {
    let validator = load_gwas_schema();
    let budgeted = serde_json::to_value(create_full_gwas_metadata()).unwrap();
    assert_schema_valid(&validator, "budgeted scheduling", &budgeted);
    let edited = |path: &[&str], edit: &dyn Fn(&mut serde_json::Value)| {
        let mut doc = budgeted.clone();
        let node = path
            .iter()
            .fold(&mut doc["analysis_specific"]["scheduling"], |node, key| {
                &mut node[*key]
            });
        edit(node);
        doc
    };
    let unknown = |node: &mut serde_json::Value| {
        node["unexpected"] = 1.into();
    };
    let cases = [
        ("unknown key in scheduling", edited(&[], &unknown)),
        ("unknown key in estimated", edited(&["estimated"], &unknown)),
        ("unknown key in executed", edited(&["executed"], &unknown)),
        ("unknown key in observed", edited(&["observed"], &unknown)),
        (
            "slice_count 0",
            edited(&["executed", "slice_count"], &|node| *node = 0.into()),
        ),
        (
            "executed width 0",
            edited(&["executed", "width"], &|node| *node = 0.into()),
        ),
        (
            "estimated width 0",
            edited(&["estimated", "width"], &|node| *node = 0.into()),
        ),
        (
            "unknown source",
            edited(&["estimated", "source"], &|node| *node = "guess".into()),
        ),
        (
            "auto without budget fields",
            edited(&["estimated"], &|node| {
                *node = serde_json::json!({ "source": "auto", "width": 600 });
            }),
        ),
        (
            "observed without executed",
            edited(&[], &|node| {
                node.as_object_mut().unwrap().remove("executed");
            }),
        ),
        (
            "scheduling without estimated",
            edited(&[], &|node| {
                node.as_object_mut().unwrap().remove("estimated");
            }),
        ),
    ];
    for (label, doc) in cases {
        assert!(
            validator.iter_errors(&doc).next().is_some(),
            "{label} was accepted"
        );
    }
}

#[test]
fn test_gwas_schema_rejects_wrong_analysis_specific_types() {
    let validator = load_gwas_schema();
    let json_value = serde_json::to_value(&create_minimal_gwas_metadata())
        .expect("Failed to serialize GWAS metadata");
    let invalid = corrupt_analysis_specific_types(json_value);

    let errors: Vec<_> = validator.iter_errors(&invalid).collect();
    assert!(
        !errors.is_empty(),
        "GWAS schema should reject analysis_specific.sample_sets as a string and analysis_specific.parameters as a number"
    );
}

#[test]
fn test_wgr_schema_rejects_wrong_analysis_specific_types() {
    let validator = load_wgr_schema();
    let json_value = serde_json::to_value(&create_minimal_wgr_metadata())
        .expect("Failed to serialize WGR metadata");
    let invalid = corrupt_analysis_specific_types(json_value);

    let errors: Vec<_> = validator.iter_errors(&invalid).collect();
    assert!(
        !errors.is_empty(),
        "WGR schema should reject analysis_specific.sample_sets as a string and analysis_specific.parameters as a number"
    );
}

#[test]
fn test_gwas_roundtrip_serialization() {
    let original = create_full_gwas_metadata();

    // Serialize to JSON
    let json_str = serde_json::to_string(&original).expect("Failed to serialize GWAS metadata");

    // Deserialize back
    let deserialized: RunMetadataEnvelope<GwasRunMetadata> =
        serde_json::from_str(&json_str).expect("Failed to deserialize GWAS metadata");

    // Verify key fields match
    assert_eq!(original.run_id, deserialized.run_id);
    assert_eq!(
        original.analysis_specific.total_results_count,
        deserialized.analysis_specific.total_results_count
    );
    assert_eq!(
        original.analysis_specific.sample_sets.len(),
        deserialized.analysis_specific.sample_sets.len()
    );
}

#[test]
fn test_wgr_roundtrip_serialization() {
    let original = create_full_wgr_metadata();

    // Serialize to JSON
    let json_str = serde_json::to_string(&original).expect("Failed to serialize WGR metadata");

    // Deserialize back
    let deserialized: RunMetadataEnvelope<WgrRunMetadata> =
        serde_json::from_str(&json_str).expect("Failed to deserialize WGR metadata");

    // Verify key fields match
    assert_eq!(original.run_id, deserialized.run_id);
    assert_eq!(
        original
            .analysis_specific
            .global_sample_intersection
            .intersected_count,
        deserialized
            .analysis_specific
            .global_sample_intersection
            .intersected_count,
    );
    assert_eq!(
        original.analysis_specific.sample_sets.len(),
        deserialized.analysis_specific.sample_sets.len()
    );
    assert_eq!(
        original.analysis_specific.sample_sets[0]
            .phenotype_results
            .len(),
        deserialized.analysis_specific.sample_sets[0]
            .phenotype_results
            .len(),
    );
    let pr = &deserialized.analysis_specific.sample_sets[0].phenotype_results[0];
    assert_eq!(pr.phenotype_id, "disease_status");
    assert_eq!(pr.n_non_null_samples, 47000);
    assert_eq!(pr.n_cases, Some(12000));
    assert_eq!(pr.n_controls, Some(35000));
}

#[test]
fn test_gwas_sample_count_funnel_invariants() {
    let metadata = create_full_gwas_metadata();
    let gsi = &metadata.analysis_specific.global_sample_intersection;

    // intersected_count <= min(genotype, covariate)
    assert!(gsi.intersected_count <= gsi.before_intersection.genotype);
    assert!(gsi.intersected_count <= gsi.before_intersection.covariate);

    // Per-phenotype global: non_null_count <= genotype
    for pheno in &gsi.per_phenotype {
        assert!(pheno.non_null_count <= gsi.before_intersection.genotype);
        // BT: cases + controls == non_null_count
        if let (Some(cases), Some(controls)) = (pheno.n_cases, pheno.n_controls) {
            assert_eq!(cases + controls, pheno.non_null_count);
        }
    }

    // Per sample set funnel
    for ss in &metadata.analysis_specific.sample_sets {
        // intersected <= sample_count <= file_sample_count
        assert!(ss.intersected_sample_count <= ss.sample_count);
        if let Some(file_count) = ss.file_sample_count {
            assert!(ss.sample_count <= file_count);
        }
        // Per-phenotype within sample set: non_null <= intersected
        for pheno in &ss.phenotype_sample_counts {
            assert!(pheno.non_null_count <= ss.intersected_sample_count);
            if let (Some(cases), Some(controls)) = (pheno.n_cases, pheno.n_controls) {
                assert_eq!(cases + controls, pheno.non_null_count);
            }
        }
    }
}

/// WGR metadata with `error_summary` populated (a phenotype failed at
/// IRLS L1, plus another completed-with-partial-convergence) must still
/// validate against the schema.
#[test]
fn test_wgr_metadata_with_error_summary_validates() {
    let validator = load_wgr_schema();
    let mut metadata = create_minimal_wgr_metadata();

    use empiroar_wgr::entities::{WgrErrorKind, WgrErrorPayload, WgrWorkUnit};
    let mut wgr_builder: empiroar_runtime::run_errors::SummaryBuilder<
        WgrWorkUnit,
        WgrErrorKind,
        WgrErrorPayload,
    > = empiroar_runtime::run_errors::SummaryBuilder::new();
    wgr_builder.record_failure(
        WgrWorkUnit::new("EUR", "PHENO_RARE"),
        WgrErrorKind::IrlsNonConvergence,
        Some(
            "IRLS did not converge (BT L1 CV) for phenotype 'PHENO_RARE' (5 cells failed)"
                .to_string(),
        ),
    );
    wgr_builder.record_failure(
        WgrWorkUnit::new("EUR", "PHENO_BAD_COV"),
        WgrErrorKind::L0PreprocessingFailed,
        Some("Singular covariate matrix".to_string()),
    );
    wgr_builder.record_diagnostic(
        WgrWorkUnit::new("EUR", "PHENO_BORDERLINE"),
        WgrErrorKind::PartialConvergence,
        WgrErrorPayload::Convergence(L1ConvergenceMetadata {
            n_non_converged_cells: 1,
            n_step_halving_exhausted_cells: 0,
            total_irls_iters: 220,
        }),
        None,
    );
    metadata.analysis_specific.error_summary = Some(
        wgr_builder
            .with_work_units_planned(3)
            .with_work_units_with_results(2)
            .finish(),
    );

    // Attach a per-phenotype convergence record on the existing completed
    // phenotype to exercise the new field's schema constraint.
    metadata.analysis_specific.sample_sets[0].phenotype_results[0].convergence =
        Some(L1ConvergenceMetadata {
            n_non_converged_cells: 0,
            n_step_halving_exhausted_cells: 0,
            total_irls_iters: 137,
        });

    let json_value: serde_json::Value =
        serde_json::to_value(&metadata).expect("Failed to serialize WGR metadata");

    let errors: Vec<String> = validator
        .iter_errors(&json_value)
        .map(|e| format!("  - {}: {}", e.instance_path, e))
        .collect();

    if !errors.is_empty() {
        panic!(
            "WGR metadata with error_summary does not conform to schema:\n{}",
            errors.join("\n")
        );
    }

    // Round-trip back through the deserializer to confirm shape stability.
    let json_str = serde_json::to_string(&metadata).unwrap();
    let parsed: RunMetadataEnvelope<WgrRunMetadata> = serde_json::from_str(&json_str).unwrap();
    let summary = parsed
        .analysis_specific
        .error_summary
        .expect("error_summary missing");
    assert_eq!(summary.failures.len(), 2);
    assert_eq!(summary.diagnostics.len(), 1);
    assert_eq!(
        summary
            .totals
            .failures_per_kind
            .get("irls_non_convergence")
            .copied(),
        Some(1)
    );
    assert!(matches!(
        summary.diagnostics[0].payload,
        WgrErrorPayload::Convergence(_)
    ));
    let conv = parsed.analysis_specific.sample_sets[0].phenotype_results[0]
        .convergence
        .as_ref()
        .expect("convergence should round-trip");
    assert_eq!(conv.total_irls_iters, 137);
}

fn column_null_counts(counts: &[(&str, usize)]) -> Vec<CovariateColumnNullCount> {
    counts
        .iter()
        .map(|&(name, n_null)| CovariateColumnNullCount {
            name: name.to_string(),
            n_null,
        })
        .collect()
}

/// 3 samples without a covariate row plus 2 with a non-finite value.
fn incomplete_covariate_missingness() -> CovariateMissingnessMetadata {
    CovariateMissingnessMetadata {
        n_samples_dropped_missing_covariates: 5,
        n_samples_missing_covariate_row: 3,
        n_samples_nonfinite_covariate_values: 2,
        covariate_column_null_counts: column_null_counts(&[("PC1", 4), ("PC2", 3)]),
    }
}

fn complete_covariate_missingness(columns: &[&str]) -> CovariateMissingnessMetadata {
    let zero_counts: Vec<(&str, usize)> = columns.iter().map(|&name| (name, 0)).collect();
    CovariateMissingnessMetadata {
        n_samples_dropped_missing_covariates: 0,
        n_samples_missing_covariate_row: 0,
        n_samples_nonfinite_covariate_values: 0,
        covariate_column_null_counts: column_null_counts(&zero_counts),
    }
}

fn schema_errors(validator: &Validator, instance: &serde_json::Value) -> Vec<String> {
    validator
        .iter_errors(instance)
        .map(|e| format!("  - {}: {}", e.instance_path, e))
        .collect()
}

fn gwas_metadata_with_covariate_missingness() -> RunMetadataEnvelope<GwasRunMetadata> {
    let mut metadata = create_full_gwas_metadata();
    metadata
        .analysis_specific
        .parameters
        .allow_missing_covariates = true;
    metadata.analysis_specific.sample_sets[0].covariate_missingness =
        Some(incomplete_covariate_missingness());
    metadata.analysis_specific.sample_sets[1].covariate_missingness =
        Some(complete_covariate_missingness(&["PC1", "PC2"]));
    metadata
}

fn wgr_metadata_with_covariate_missingness() -> RunMetadataEnvelope<WgrRunMetadata> {
    let mut metadata = create_full_wgr_metadata();
    metadata
        .analysis_specific
        .parameters
        .allow_missing_covariates = true;
    metadata.analysis_specific.sample_sets[0].covariate_missingness =
        Some(incomplete_covariate_missingness());
    let mut afr = metadata.analysis_specific.sample_sets[0].clone();
    afr.sample_set_id = "AFR".to_string();
    afr.output_partition_root = "/output/loco/sample_set_id=AFR".to_string();
    afr.covariate_missingness = Some(complete_covariate_missingness(&[]));
    metadata.analysis_specific.sample_sets.push(afr);
    metadata.analysis_specific.sample_set_ids = vec!["EUR".to_string(), "AFR".to_string()];
    metadata
}

type JsonMutation = (&'static str, fn(&mut serde_json::Value));

/// Mutations of `sample_sets[0].covariate_missingness` the schema must reject.
fn invalid_covariate_missingness_mutations() -> Vec<JsonMutation> {
    vec![
        ("missing required count", |cm| {
            cm.as_object_mut()
                .unwrap()
                .remove("n_samples_missing_covariate_row");
        }),
        ("negative drop count", |cm| {
            cm["n_samples_dropped_missing_covariates"] = serde_json::json!(-1);
        }),
        ("string column null count", |cm| {
            cm["covariate_column_null_counts"][0]["n_null"] = serde_json::json!("4");
        }),
        ("column entry without name", |cm| {
            cm["covariate_column_null_counts"][0]
                .as_object_mut()
                .unwrap()
                .remove("name");
        }),
        ("column counts not an array", |cm| {
            cm["covariate_column_null_counts"] = serde_json::json!({"PC1": 4});
        }),
    ]
}

fn assert_rejects_invalid_covariate_missingness(validator: &Validator, valid: &serde_json::Value) {
    assert!(schema_errors(validator, valid).is_empty());
    for (label, mutate) in invalid_covariate_missingness_mutations() {
        let mut instance = valid.clone();
        mutate(&mut instance["analysis_specific"]["sample_sets"][0]["covariate_missingness"]);
        let errors = schema_errors(validator, &instance);
        assert!(
            errors
                .iter()
                .any(|e| e.contains("/analysis_specific/sample_sets/0/covariate_missingness")),
            "schema accepted covariate_missingness with {label}; errors: {errors:?}"
        );
    }
}

#[test]
fn test_gwas_metadata_with_covariate_missingness_conforms_to_schema() {
    let metadata = gwas_metadata_with_covariate_missingness();
    let json_value = serde_json::to_value(&metadata).expect("Failed to serialize GWAS metadata");

    let errors = schema_errors(&load_gwas_schema(), &json_value);
    assert!(
        errors.is_empty(),
        "GWAS metadata with covariate_missingness does not conform to schema:\n{}",
        errors.join("\n")
    );
    assert_eq!(
        json_value["analysis_specific"]["parameters"]["allow_missing_covariates"],
        serde_json::json!(true)
    );
    assert_eq!(
        json_value["analysis_specific"]["sample_sets"][0]["covariate_missingness"],
        serde_json::json!({
            "n_samples_dropped_missing_covariates": 5,
            "n_samples_missing_covariate_row": 3,
            "n_samples_nonfinite_covariate_values": 2,
            "covariate_column_null_counts": [
                {"name": "PC1", "n_null": 4},
                {"name": "PC2", "n_null": 3},
            ],
        })
    );
}

#[test]
fn test_wgr_metadata_with_covariate_missingness_conforms_to_schema() {
    let metadata = wgr_metadata_with_covariate_missingness();
    let json_value = serde_json::to_value(&metadata).expect("Failed to serialize WGR metadata");

    let errors = schema_errors(&load_wgr_schema(), &json_value);
    assert!(
        errors.is_empty(),
        "WGR metadata with covariate_missingness does not conform to schema:\n{}",
        errors.join("\n")
    );
    assert_eq!(
        json_value["analysis_specific"]["parameters"]["allow_missing_covariates"],
        serde_json::json!(true)
    );
    assert_eq!(
        json_value["analysis_specific"]["sample_sets"][1]["covariate_missingness"],
        serde_json::json!({
            "n_samples_dropped_missing_covariates": 0,
            "n_samples_missing_covariate_row": 0,
            "n_samples_nonfinite_covariate_values": 0,
            "covariate_column_null_counts": [],
        })
    );
}

#[test]
fn test_gwas_schema_rejects_invalid_covariate_missingness() {
    let json_value = serde_json::to_value(gwas_metadata_with_covariate_missingness()).unwrap();
    assert_rejects_invalid_covariate_missingness(&load_gwas_schema(), &json_value);
}

#[test]
fn test_wgr_schema_rejects_invalid_covariate_missingness() {
    let json_value = serde_json::to_value(wgr_metadata_with_covariate_missingness()).unwrap();
    assert_rejects_invalid_covariate_missingness(&load_wgr_schema(), &json_value);
}

#[test]
fn test_gwas_covariate_missingness_roundtrips() {
    let original = gwas_metadata_with_covariate_missingness();
    let json_str = serde_json::to_string(&original).unwrap();
    let parsed: RunMetadataEnvelope<GwasRunMetadata> = serde_json::from_str(&json_str).unwrap();

    assert!(parsed.analysis_specific.parameters.allow_missing_covariates);
    let missingness =
        |m: &RunMetadataEnvelope<GwasRunMetadata>| -> Vec<Option<CovariateMissingnessMetadata>> {
            m.analysis_specific
                .sample_sets
                .iter()
                .map(|ss| ss.covariate_missingness.clone())
                .collect()
        };
    assert_eq!(missingness(&parsed), missingness(&original));
}

#[test]
fn test_wgr_covariate_missingness_roundtrips() {
    let original = wgr_metadata_with_covariate_missingness();
    let json_str = serde_json::to_string(&original).unwrap();
    let parsed: RunMetadataEnvelope<WgrRunMetadata> = serde_json::from_str(&json_str).unwrap();

    assert!(parsed.analysis_specific.parameters.allow_missing_covariates);
    let missingness =
        |m: &RunMetadataEnvelope<WgrRunMetadata>| -> Vec<Option<CovariateMissingnessMetadata>> {
            m.analysis_specific
                .sample_sets
                .iter()
                .map(|ss| ss.covariate_missingness.clone())
                .collect()
        };
    assert_eq!(missingness(&parsed), missingness(&original));
}

/// Intercept-only runs omit the key, and older sidecars without it still parse.
#[test]
fn test_absent_covariate_missingness_is_omitted_and_parses_as_none() {
    let gwas_json = serde_json::to_value(create_minimal_gwas_metadata()).unwrap();
    let wgr_json = serde_json::to_value(create_minimal_wgr_metadata()).unwrap();
    assert!(gwas_json["analysis_specific"]["sample_sets"][0]
        .get("covariate_missingness")
        .is_none());
    assert!(wgr_json["analysis_specific"]["sample_sets"][0]
        .get("covariate_missingness")
        .is_none());

    let gwas: RunMetadataEnvelope<GwasRunMetadata> = serde_json::from_value(gwas_json).unwrap();
    let wgr: RunMetadataEnvelope<WgrRunMetadata> = serde_json::from_value(wgr_json).unwrap();
    assert!(gwas.analysis_specific.sample_sets[0]
        .covariate_missingness
        .is_none());
    assert!(wgr.analysis_specific.sample_sets[0]
        .covariate_missingness
        .is_none());
}

#[test]
fn test_wgr_sample_count_funnel_invariants() {
    let metadata = create_full_wgr_metadata();
    let gsi = &metadata.analysis_specific.global_sample_intersection;

    // Per-phenotype global counts: non_null <= genotype
    for pheno in &gsi.per_phenotype {
        assert!(pheno.non_null_count <= gsi.before_intersection.genotype);
        if let (Some(cases), Some(controls)) = (pheno.n_cases, pheno.n_controls) {
            assert_eq!(cases + controls, pheno.non_null_count);
        }
    }

    // Per sample set: nested phenotype_results have valid counts
    for ss in &metadata.analysis_specific.sample_sets {
        assert!(ss.intersected_sample_count <= ss.sample_count);
        for pr in &ss.phenotype_results {
            assert!(pr.n_non_null_samples <= ss.intersected_sample_count);
            if let (Some(cases), Some(controls)) = (pr.n_cases, pr.n_controls) {
                assert_eq!(cases + controls, pr.n_non_null_samples);
            }
        }
    }
}

fn load_envelope_schema() -> Validator {
    validator(empiroar_run_metadata_conformance::ENVELOPE_SCHEMA)
}

fn envelope_document(status: &str) -> serde_json::Value {
    serde_json::json!({
        "metadata_schema_version": 3,
        "parameter_resolution": [],
        "analysis_type": "gwas",
        "run_id": "run-failed-sidecar",
        "created_at": "2026-02-03T10:30:00Z",
        "output_root": "/output/gwas",
        "duration_seconds": 1.5,
        "tool_version": "0.1.0",
        "git_commit_hash": "abc123",
        "machine_info": {
            "os": "linux",
            "arch": "x86_64",
            "num_cpus": 1,
            "cpu_info": "test",
            "blas_backend": "test",
            "total_ram_gb": null
        },
        "tags": [],
        "status": status,
        "analysis_specific": {}
    })
}

#[test]
fn envelope_schema_accepts_failed_status() {
    let validator = load_envelope_schema();
    let json_value = envelope_document("failed");
    let errors: Vec<String> = validator
        .iter_errors(&json_value)
        .map(|e| format!("  - {}: {}", e.instance_path, e))
        .collect();
    assert!(
        errors.is_empty(),
        "shared envelope schema must accept status=failed (written on runner Err paths):\n{}",
        errors.join("\n")
    );
}

fn resolution_entry(origin: &str, extra: serde_json::Value) -> serde_json::Value {
    let mut entry = serde_json::json!({
        "name": "block_size",
        "kind": "parameter",
        "value": 10000,
        "origin": origin
    });
    if let (Some(object), Some(extras)) = (entry.as_object_mut(), extra.as_object()) {
        for (key, value) in extras {
            object.insert(key.clone(), value.clone());
        }
    }
    entry
}

fn assert_resolution_rejected(entry: serde_json::Value) {
    let validator = load_envelope_schema();
    let mut document = envelope_document("ok");
    document["parameter_resolution"] = serde_json::json!([entry]);
    let errors: Vec<_> = validator.iter_errors(&document).collect();
    assert!(
        !errors.is_empty(),
        "envelope schema must reject a parameter_resolution entry that breaks the origin pairing"
    );
}

#[test]
fn envelope_schema_rejects_default_entry_with_source() {
    assert_resolution_rejected(resolution_entry(
        "default",
        serde_json::json!({"source": "cli"}),
    ));
}

#[test]
fn envelope_schema_rejects_explicit_entry_without_source() {
    assert_resolution_rejected(resolution_entry("explicit", serde_json::json!({})));
}

#[test]
fn envelope_schema_rejects_derived_entry_without_parents() {
    assert_resolution_rejected(resolution_entry("derived", serde_json::json!({})));
}

#[test]
fn envelope_schema_rejects_unknown_status() {
    let validator = load_envelope_schema();
    let json_value = envelope_document("not-a-status");
    let errors: Vec<_> = validator.iter_errors(&json_value).collect();
    assert!(
        !errors.is_empty(),
        "shared envelope schema should reject an unknown status"
    );
}
