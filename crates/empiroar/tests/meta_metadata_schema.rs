//! JSON-schema conformance tests for meta-analysis run metadata.
//!
//! Validates that the sidecar a meta [`RunSession`] writes for the inline and
//! offline meta paths conforms to the shipped `meta_run_metadata.schema.json`.
//! Mirrors the GWAS/WGR schema tests in `empiroar-runtime`; lives here because
//! the meta types are in `empiroar-gwas` and the schema files ship from this
//! crate.
#![cfg(feature = "gwas")]

use std::error::Error;
use std::sync::Arc;
use std::time::{Duration, Instant};

use empiroar::gwas::meta::{
    CohortFirthSeSource, FirthSeProvenance, FirthSeRunPolicy, MetaAnalysisMetadata, MetaCounters,
    MetaMethodDescriptor, MetaRunContext, MetaRunOutcome, MetaWorkerDurations,
    IVW_FE_METHOD_DESCRIPTOR, IVW_RE_DL_METHOD_DESCRIPTOR,
};
use empiroar_run_metadata_conformance::{validator, Golden};
use empiroar_runtime::run_metadata::{
    read_run_metadata, ResourceProfileSummary, RunAnnotations, RunId, RunReport, RunSession,
};
use empiroar_storage::{InMemoryStorageBackend, StorageBackend, WriteMode};
use jsonschema::Validator;

const ROOT: &str = "memory://output/meta";
const SCHEMA: &str = include_str!("../schemas/meta_run_metadata.schema.json");

fn load_meta_schema() -> Validator {
    validator(SCHEMA)
}

fn context(method: MetaMethodDescriptor, cohorts: &[&str]) -> MetaRunContext {
    MetaRunContext {
        method,
        cohorts: cohorts.iter().map(|c| c.to_string()).collect(),
        min_cohorts: 2,
        require_all_cohorts: false,
        firth_se: FirthSeProvenance::default(),
        min_cohort_mcc: 5,
        min_mcc: 0,
        min_mac: 100,
        regression_types: empiroar_gwas::meta::RegressionAllowlist::DEFAULT.as_csv(),
        warnings: Vec::new(),
    }
}

fn counters() -> MetaCounters {
    let mut counters = MetaCounters::default();
    counters.n_meta_records = 1234;
    counters.n_skipped_min_cohorts = 5;
    counters.n_dropped_bad_se = 1;
    counters.n_dropped_duplicate_cohort = 2;
    counters.n_duplicate_cohort_divergent = 1;
    counters.n_dropped_no_usable_se = 3;
    counters.n_dropped_saturated_fisher_exact = 1;
    counters.n_dropped_null_headline = 2;
    counters.n_excluded_low_mcc = 4;
    counters.n_dropped_fisher_se_from_p = 1;
    counters.n_dropped_min_mcc = 3;
    counters.n_dropped_min_mac = 2;
    counters.n_dropped_regression_type = 6;
    counters.n_unrecognized_regression_type = 0;
    counters.regression_list_admits_none = false;
    counters.n_allele_mismatch = 2;
    counters.n_dropped_no_allele = 3;
    counters.n_heterogeneity_computed = 1200;
    counters.n_heterogeneity_undefined_low_k = 30;
    counters.n_heterogeneity_undefined_invalid_numeric = 4;
    counters.n_firth_se_recomputed = 0;
    counters.n_firth_se_wald_fallback = 0;
    counters.n_firth_se_dropped = 0;
    counters
}

/// The sidecar a meta session writes for `report` (or for `failed` when the
/// work fails before it has one).
fn sidecar(
    method: MetaMethodDescriptor,
    annotations: RunAnnotations,
    work: Result<RunReport<MetaAnalysisMetadata>, &str>,
    failed: MetaAnalysisMetadata,
) -> serde_json::Value {
    let storage: Arc<dyn StorageBackend> = Arc::new(InMemoryStorageBackend::new());
    let annotations = RunAnnotations {
        run_id: Some(RunId::parse("550e8400-e29b-41d4-a716-446655440000").unwrap()),
        ..annotations
    };
    let work_succeeds = work.is_ok();
    let result = RunSession::start(
        storage.clone(),
        method.run_kind(),
        annotations,
        ROOT,
        WriteMode::ErrorIfExists,
    )
    .unwrap()
    .with_parameter_report(meta_report())
    .run(
        |_| {
            work.map(|report| ((), report))
                .map_err(|e| -> Box<dyn Error> { e.into() })
        },
        || failed,
    );
    assert_eq!(result.is_ok(), work_succeeds);
    read_run_metadata(
        storage.as_ref(),
        ROOT,
        method.run_kind(),
        "550e8400-e29b-41d4-a716-446655440000",
    )
    .unwrap()
}

fn minimal_sidecar() -> serde_json::Value {
    let context = context(IVW_FE_METHOD_DESCRIPTOR, &["EUR", "AFR"]);
    sidecar(
        IVW_FE_METHOD_DESCRIPTOR,
        RunAnnotations::default(),
        Ok(context.clone().report(MetaRunOutcome::ok(counters()))),
        context.without_results(),
    )
}

fn assert_conforms(json: &serde_json::Value, label: &str) {
    empiroar_run_metadata_conformance::assert_conforms(&load_meta_schema(), label, json);
}

#[test]
fn meta_minimal_envelope_conforms_to_schema() {
    assert_conforms(&minimal_sidecar(), "Minimal");
}

/// `min_cohorts` of 1 is a legal recorded setting. The default fixtures stay
/// at 2 and 3.
#[test]
fn meta_min_cohorts_one_conforms_to_schema() {
    let context = MetaRunContext {
        min_cohorts: 1,
        ..context(IVW_FE_METHOD_DESCRIPTOR, &["EUR"])
    };
    let json = sidecar(
        IVW_FE_METHOD_DESCRIPTOR,
        RunAnnotations::default(),
        Ok(context.clone().report(MetaRunOutcome::ok(counters()))),
        context.without_results(),
    );
    assert_eq!(json["analysis_specific"]["min_cohorts"], 1);
    assert_conforms(&json, "min_cohorts=1");
}

/// The schema floor is 1. A recorded 0 is not a successful run.
#[test]
fn meta_min_cohorts_zero_does_not_conform_to_schema() {
    let context = MetaRunContext {
        min_cohorts: 0,
        ..context(IVW_FE_METHOD_DESCRIPTOR, &["EUR"])
    };
    let json = sidecar(
        IVW_FE_METHOD_DESCRIPTOR,
        RunAnnotations::default(),
        Ok(context.clone().report(MetaRunOutcome::ok(counters()))),
        context.without_results(),
    );
    let errors = empiroar_run_metadata_conformance::schema_errors(&load_meta_schema(), &json);
    assert!(
        errors.iter().any(|error| error.contains("min_cohorts")),
        "min_cohorts 0 must fail schema validation: {errors:?}"
    );
}

/// The DerSimonian-Laird random-effects variant emits `meta_ivw_re_dl` /
/// `IVW_RE_DL`; the schema must accept it, not just the fixed-effect path.
#[test]
fn meta_re_dl_envelope_conforms_to_schema() {
    let context = context(IVW_RE_DL_METHOD_DESCRIPTOR, &["EUR", "AFR"]);
    let json = sidecar(
        IVW_RE_DL_METHOD_DESCRIPTOR,
        RunAnnotations::default(),
        Ok(context.clone().report(MetaRunOutcome::ok(counters()))),
        context.without_results(),
    );
    assert_eq!(json["analysis_type"], "meta_ivw_re_dl");
    assert_eq!(json["analysis_specific"]["aggregator"], "IVW_RE_DL");
    assert_conforms(&json, "Random-effects");
}

/// A skipped `--cohorts` id is a warning on an otherwise successful sidecar.
#[test]
fn meta_warnings_conform_to_schema() {
    let context = MetaRunContext {
        warnings: vec![
            "--cohorts lists 2 cohort(s) absent from the GWAS output partitions: mid, sas"
                .to_string(),
        ],
        ..context(IVW_FE_METHOD_DESCRIPTOR, &["EUR", "AFR"])
    };
    let json = sidecar(
        IVW_FE_METHOD_DESCRIPTOR,
        RunAnnotations::default(),
        Ok(context.clone().report(MetaRunOutcome::ok(counters()))),
        context.without_results(),
    );
    assert_eq!(
        json["analysis_specific"]["warnings"],
        serde_json::json!([
            "--cohorts lists 2 cohort(s) absent from the GWAS output partitions: mid, sas"
        ])
    );
    assert_eq!(
        json["analysis_specific"]["cohorts"],
        serde_json::json!(["EUR", "AFR"])
    );
    assert_conforms(&json, "Warnings");
}

#[test]
fn meta_full_envelope_conforms_to_schema() {
    let context = MetaRunContext {
        require_all_cohorts: true,
        min_cohorts: 3,
        ..context(IVW_FE_METHOD_DESCRIPTOR, &["EUR", "AFR", "EAS"])
    };
    let now = Instant::now();
    let outcome = MetaRunOutcome {
        durations: Some(MetaWorkerDurations {
            worker_started_at: Some(now - Duration::from_millis(120)),
            worker_active: Duration::from_millis(1234),
            recv_idle: Duration::from_millis(2500),
            first_results_at: Some(now),
            worker_exit_at: Some(now + Duration::from_millis(3780)),
            gwas_handoff_at: Some(now + Duration::from_millis(3730)),
            send_blocked: Duration::from_millis(300),
        }),
        ..MetaRunOutcome::ok(counters())
    };
    let report =
        context
            .clone()
            .report(outcome)
            .with_resource_profile(Some(ResourceProfileSummary {
                mem_resident_min_gib: 1.0,
                mem_resident_max_gib: 8.5,
                mem_resident_mean_gib: 4.2,
                cpu_min_pct: 12.0,
                cpu_max_pct: 95.0,
                cpu_mean_pct: 62.5,
            }));
    let annotations = RunAnnotations::from_cli(None, Some("desc"), Some("ci,v1")).unwrap();
    let json = sidecar(
        IVW_FE_METHOD_DESCRIPTOR,
        annotations,
        Ok(report),
        context.without_results(),
    );
    assert!(json["analysis_specific"]["lifecycle_total_seconds"].is_number());
    assert!(json["resource_profile"].is_object());
    assert_conforms(&json, "Full");
}

#[test]
fn meta_failed_worker_envelope_conforms_to_schema() {
    let context = context(IVW_FE_METHOD_DESCRIPTOR, &["EUR", "AFR"]);
    let outcome = MetaRunOutcome::failed(counters(), "simulated store failure".to_string());
    let json = sidecar(
        IVW_FE_METHOD_DESCRIPTOR,
        RunAnnotations::default(),
        Ok(context.clone().report(outcome)),
        context.without_results(),
    );
    assert_eq!(json["status"], "failed");
    assert_conforms(&json, "Failed-worker");
}

/// Cohorts are the requested `--cohorts`; a replay without them records
/// `cohorts: []`.
#[test]
fn meta_failed_before_outcome_envelope_conforms_to_schema() {
    let context = context(IVW_FE_METHOD_DESCRIPTOR, &[]);
    let json = sidecar(
        IVW_FE_METHOD_DESCRIPTOR,
        RunAnnotations::default(),
        Err("missing GWAS input"),
        context.without_results(),
    );
    assert_eq!(json["status"], "failed");
    assert_conforms(&json, "Failed-before-outcome");
}

/// A replay that mixes `wald` and `lrt` GWAS cohorts records each cohort's
/// source and the `per_cohort` policy.
#[test]
fn meta_per_cohort_firth_se_envelope_conforms_to_schema() {
    let source = |cohort: &str, source: &str| CohortFirthSeSource {
        cohort: cohort.to_string(),
        source: source.to_string(),
    };
    let context = MetaRunContext {
        firth_se: FirthSeProvenance {
            policy: FirthSeRunPolicy::PerCohort,
            sources: vec![source("EUR", "stored_wald"), source("AFR", "chi_square")],
        },
        ..context(IVW_FE_METHOD_DESCRIPTOR, &["EUR", "AFR"])
    };
    let mut counters = counters();
    counters.n_firth_se_recomputed = 7;
    let outcome = MetaRunOutcome::ok(counters);
    let mut json = sidecar(
        IVW_FE_METHOD_DESCRIPTOR,
        RunAnnotations::default(),
        Ok(context.clone().report(outcome)),
        context.without_results(),
    );
    let payload = &mut json["analysis_specific"];
    assert_eq!(payload["firth_se_policy"], "per_cohort");
    assert_eq!(payload["n_firth_se_stored_wald"], 0);
    assert_eq!(payload["firth_se_sources"][0]["source"], "stored_wald");
    // Older documents carry a nonzero count.
    payload["n_firth_se_stored_wald"] = 9.into();
    assert_conforms(&json, "Per-cohort Firth SE");
}

#[test]
fn meta_per_phenotype_cohort_counts_conform_to_schema() {
    let context = context(IVW_FE_METHOD_DESCRIPTOR, &["EUR", "AFR"]);
    let mut json = sidecar(
        IVW_FE_METHOD_DESCRIPTOR,
        RunAnnotations::default(),
        Ok(context.clone().report(MetaRunOutcome::ok(counters()))),
        context.without_results(),
    );
    assert_eq!(
        json["analysis_specific"]["per_phenotype"],
        serde_json::json!([])
    );
    json["analysis_specific"]["per_phenotype"] = serde_json::json!([
        {"phenotype_id": "t2d", "n_cohorts_contributing": 1, "cohorts_missing": ["AFR"]},
    ]);
    assert_conforms(&json, "Per-phenotype cohort counts");
    json["analysis_specific"]["per_phenotype"][0]["n_studies"] = 1.into();
    assert!(
        load_meta_schema().iter_errors(&json).next().is_some(),
        "a per_phenotype entry is a closed object"
    );
}

#[test]
fn meta_envelope_rejects_wrong_discriminant() {
    let validator = load_meta_schema();
    let mut json = minimal_sidecar();
    json["analysis_type"] = "gwas".into();
    assert!(
        validator.iter_errors(&json).next().is_some(),
        "Schema must reject analysis_type values outside {{meta_ivw_fe, meta_ivw_re_dl}}"
    );
}

#[test]
fn meta_envelope_rejects_wrong_aggregator() {
    let validator = load_meta_schema();
    let mut json = minimal_sidecar();
    json["analysis_specific"]["aggregator"] = "weighted_z".into();
    assert!(
        validator.iter_errors(&json).next().is_some(),
        "Schema must reject aggregator values outside {{IVW_FE, IVW_RE_DL}}"
    );
}

fn golden_outcome() -> MetaRunOutcome {
    let now = Instant::now();
    MetaRunOutcome {
        durations: Some(MetaWorkerDurations {
            worker_started_at: Some(now),
            worker_active: Duration::from_millis(1250),
            recv_idle: Duration::from_millis(2500),
            first_results_at: Some(now + Duration::from_millis(125)),
            worker_exit_at: Some(now + Duration::from_millis(3875)),
            gwas_handoff_at: Some(now + Duration::from_millis(3750)),
            send_blocked: Duration::from_millis(250),
        }),
        ..MetaRunOutcome::ok(counters())
    }
}

fn meta_report() -> empiroar_runtime::parameter_report::ParameterReport {
    empiroar::gwas::meta::MetaInvocation::from_config(empiroar::gwas::meta::MetaReportConfig {
        gwas_output: "/gwas".to_string(),
        output: ROOT.to_string(),
        cohorts: Some(vec![
            "EUR".to_string(),
            "AFR".to_string(),
            "EAS".to_string(),
        ]),
        meta_method: "IVW_FE".to_string(),
        min_cohorts: 2,
        min_cohort_mcc: 5,
        min_mcc: 0,
        min_mac: 100,
        regression_types: empiroar_gwas::meta::RegressionAllowlist::DEFAULT.as_csv(),
        require_all_cohorts: false,
        allow_missing_headline_columns: false,
        compaction_workers: 2,
        target_chromosomes: Vec::new(),
        phenotypes: Vec::new(),
        working_dir: "/tmp/empiroar/meta".to_string(),
        write_mode: "error-if-exists".to_string(),
        resource_profile: false,
        resource_profile_interval: 10.0,
        resource_profile_output_timeseries: None,
        num_threads: 1,
        replay_groups_in_flight: 1,
        replay_unresolved_cap: 250_000,
        replay_inflight_gets: 16,
        replay_writer_pool: 1,
    })
    .parameter_report()
    .expect("meta report")
}

fn golden_sidecars(dir: &'static str, method: MetaMethodDescriptor) {
    let golden = Golden::new(dir, method.run_kind(), SCHEMA).with_parameter_report(meta_report());
    let context = MetaRunContext {
        require_all_cohorts: true,
        min_cohorts: 3,
        ..context(method, &["EUR", "AFR", "EAS"])
    };
    let report = context
        .clone()
        .report(golden_outcome())
        .with_resource_profile(Some(ResourceProfileSummary {
            mem_resident_min_gib: 1.0,
            mem_resident_max_gib: 4.0,
            mem_resident_mean_gib: 2.5,
            cpu_min_pct: 10.0,
            cpu_max_pct: 90.0,
            cpu_mean_pct: 55.0,
        }));
    let completed = golden.completed(report);
    let failed = golden.failed(|| {
        MetaRunContext {
            cohorts: Vec::new(),
            ..context
        }
        .without_results()
    });
    assert_eq!(
        completed["analysis_specific"]["lifecycle_total_seconds"],
        3.875
    );
    assert_eq!(
        failed["analysis_specific"]["cohorts"],
        serde_json::json!([])
    );
    assert!(failed["analysis_specific"].get("status").is_none());
}

/// A document written before the row gates existed omits the four fields and
/// still conforms. A new write always emits them. The type-list fields are
/// optional the same way: a sidecar that predates them omits both and still
/// conforms.
#[test]
fn a_sidecar_without_the_admission_fields_still_conforms() {
    let mut json = minimal_sidecar();
    let analysis = json["analysis_specific"].as_object_mut().unwrap();
    for key in [
        "min_mcc",
        "min_mac",
        "n_dropped_min_mcc",
        "n_dropped_min_mac",
        "regression_types",
        "n_dropped_regression_type",
    ] {
        assert!(analysis.remove(key).is_some(), "{key} is written");
    }
    assert_conforms(&json, "pre-admission sidecar");
}

/// A new write emits both allele counters; a document that predates them
/// omits both and still conforms.
#[test]
fn a_sidecar_without_the_allele_counters_still_conforms() {
    let mut json = minimal_sidecar();
    let analysis = json["analysis_specific"].as_object_mut().unwrap();
    assert_eq!(analysis["n_allele_mismatch"], 2);
    assert_eq!(analysis["n_dropped_no_allele"], 3);
    for key in ["n_allele_mismatch", "n_dropped_no_allele"] {
        assert!(analysis.remove(key).is_some(), "{key} is written");
    }
    assert_conforms(&json, "pre-allele-counter sidecar");
}

#[test]
fn meta_ivw_fe_golden_sidecars() {
    golden_sidecars("meta-ivw-fe", IVW_FE_METHOD_DESCRIPTOR);
}

#[test]
fn meta_ivw_re_dl_golden_sidecars() {
    golden_sidecars("meta-ivw-re-dl", IVW_RE_DL_METHOD_DESCRIPTOR);
}
