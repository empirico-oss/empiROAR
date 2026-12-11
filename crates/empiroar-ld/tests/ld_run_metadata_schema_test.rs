//! The LD sidecar a run writes must match the published OpenAPI schemas.
//!
//! The payloads live in `empiroar_ld::run_metadata`. This test stays out of
//! the library crate so the schema validator is not a compute dependency.

use std::error::Error;
use std::sync::Arc;

use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_ld::ld_clump::{ClumpMode, ClumpOutputLayout};
use empiroar_ld::ld_prune::{DenseFastPath, PackMode, PruneMode, R2BoundSkip};
use empiroar_ld::parameter_report::{
    LdClumpResolved, LdProvenance, LdPruneResolved, LdReportResolved,
};
use empiroar_ld::parquet_ld::LdMetrics;
use empiroar_ld::run_metadata::{
    LdClumpAnalysisMetadata, LdClumpInputs, LdClumpParameters, LdPruneAnalysisMetadata,
    LdPruneInputs, LdPruneParameters, LdReportAnalysisMetadata, LdReportInputs, LdReportParameters,
    LdSampleSubsetProvenance, LdVariantQcParameters, LD_CLUMP_RUN, LD_PRUNE_RUN, LD_RUN,
};
use empiroar_run_metadata_conformance::{assert_conforms, schema_errors, validator};
use empiroar_runtime::run_metadata::{
    read_run_metadata, RunAnnotations, RunId, RunKind, RunReport, RunSession,
};
use empiroar_storage::{InMemoryStorageBackend, StorageBackend, WriteMode};
use serde::Serialize;

const ROOT: &str = "memory://ld-out";
const PRUNE_SCHEMA: &str = include_str!("../../empiroar/schemas/ld_prune_run_metadata.schema.json");
const CLUMP_SCHEMA: &str = include_str!("../../empiroar/schemas/ld_clump_run_metadata.schema.json");
const REPORT_SCHEMA: &str = include_str!("../../empiroar/schemas/ld_run_metadata.schema.json");

fn assert_schema_accepts(schema_text: &str, doc: &serde_json::Value) {
    assert_conforms(&validator(schema_text), "LD sidecar", doc);
}

fn start(storage: &Arc<dyn StorageBackend>, kind: RunKind, run_id: &str) -> RunSession {
    let annotations = RunAnnotations {
        run_id: Some(RunId::parse(run_id).unwrap()),
        description: Some("desc".into()),
        tags: vec!["cohort".into(), "wave-1".into()],
    };
    RunSession::start(
        storage.clone(),
        kind,
        annotations,
        ROOT,
        WriteMode::ErrorIfExists,
    )
    .unwrap()
    .with_parameter_report(report_for(kind))
}

fn report_for(kind: RunKind) -> empiroar_runtime::parameter_report::ParameterReport {
    let provenance = LdProvenance::unspecified(1);
    if kind.analysis_type() == "ld" {
        report_resolved()
            .parameter_report(&provenance, None)
            .expect("ld report")
    } else if kind.analysis_type() == "ld-prune" {
        prune_resolved()
            .parameter_report(&provenance, None)
            .expect("prune report")
    } else {
        clump_resolved()
            .parameter_report(&provenance, None)
            .expect("clump report")
    }
}

fn write_ok<P: Serialize>(session: RunSession, payload: P) {
    session
        .run(
            |_| Ok::<_, Box<dyn Error>>(((), RunReport::ok(payload))),
            || unreachable!("work succeeded"),
        )
        .unwrap();
}

fn write_failed<P: Serialize>(session: RunSession, payload: P) {
    let result: Result<(), Box<dyn Error>> =
        session.run(|_| Err("input missing".into()), || payload);
    assert!(result.is_err());
}

fn prune_payload(sample_subset: Option<LdSampleSubsetProvenance>) -> LdPruneAnalysisMetadata {
    LdPruneAnalysisMetadata {
        inputs: LdPruneInputs {
            genetic_data_path: "g.roar".into(),
            output_dir: ROOT.into(),
        },
        parameters: LdPruneParameters {
            r2_threshold: 0.1,
            window_kb: 1000,
            window_variants: 100,
            prune_mode: PruneMode::Parallel,
            dense_fast_path: DenseFastPath::Auto,
            pack_mode: PackMode::All,
            r2_bound_skip: R2BoundSkip::Exact,
            num_threads: 2,
            variant_qc: LdVariantQcParameters::from(&SampleSetVariantQcConfig::default()),
            sample_subset,
            sample_set_files: Vec::new(),
            target_chromosomes: Vec::new(),
            write_mode: "error-if-exists".to_string(),
        },
        sample_sets: Vec::new(),
        skipped_partitions: 0,
    }
}

fn clump_payload() -> LdClumpAnalysisMetadata {
    LdClumpAnalysisMetadata {
        inputs: LdClumpInputs {
            genetic_data_path: "g.roar".into(),
            output_dir: ROOT.into(),
            pvalue_source: "gwas:s3://bucket/gwas".into(),
        },
        parameters: LdClumpParameters {
            clump_p1: 1e-4,
            clump_p2: 1e-2,
            clump_r2: 0.5,
            clump_kb: 250,
            clump_mode: ClumpMode::Greedy,
            output_layout: ClumpOutputLayout::Flat,
            r2_bound_skip: R2BoundSkip::Exact,
            sample_subset: None,
            sample_set_files: vec![LdSampleSubsetProvenance::path_only("eur.txt")],
            target_chromosomes: vec!["21".into()],
            write_mode: "error-if-exists".to_string(),
        },
        units: Vec::new(),
        skipped_units: 0,
    }
}

fn report_resolved() -> LdReportResolved {
    LdReportResolved {
        genetic_data_path: "g.roar".into(),
        output_path: format!("{ROOT}/pairs.parquet"),
        partitioned: false,
        window_kb: 1000,
        window_variants: 100,
        window_r2: Some(0.2),
        all_by_all: false,
        window_dprime: None,
        window_dprime_minor: None,
        window_dprime_signed: None,
        metrics: LdMetrics::R2,
        dense_fast_path: DenseFastPath::Auto,
        pack_mode: PackMode::All,
        r2_bound_skip: R2BoundSkip::Exact,
        inter_chrom: false,
        partition_shard_rows: 0,
        write_mode: "error-if-exists".into(),
        variant_qc: SampleSetVariantQcConfig {
            min_maf: Some(0.01),
            ..SampleSetVariantQcConfig::default()
        },
        include_samples: None,
        target_chromosomes: Vec::new(),
        decode_width: 0,
        prefetch_depth: 0,
        wave_blocks: 0,
        index_variant: Vec::new(),
        index_variant_list: None,
        index_region: None,
        variant_set: Vec::new(),
        variant_set_list: None,
        extended_metrics: false,
        icld_mem_budget_mib: None,
        report_progress: false,
        progress_interval_secs: 10,
    }
}

fn prune_resolved() -> LdPruneResolved {
    LdPruneResolved {
        genetic_data_path: "g.roar".into(),
        output_dir: ROOT.into(),
        r2_threshold: 0.1,
        window_kb: 1000,
        window_variants: 100,
        prune_mode: PruneMode::Parallel,
        prune_batch_size: 0,
        prune_prefetch_depth: 0,
        prune_decode_width: 0,
        prune_tile_blocks: 0,
        prune_tile_halo_blocks: 0,
        prune_wave_blocks: 0,
        debug_decisions: None,
        dense_fast_path: DenseFastPath::Auto,
        pack_mode: PackMode::All,
        r2_bound_skip: R2BoundSkip::Exact,
        write_mode: "error-if-exists".into(),
        variant_qc: SampleSetVariantQcConfig::default(),
        variant_list: None,
        include_samples: None,
        sample_set_config: None,
        sample_set: Vec::new(),
        target_chromosomes: Vec::new(),
        resource_profile: false,
        resource_profile_interval: 10.0,
        resource_profile_output_timeseries: None,
    }
}

fn clump_resolved() -> LdClumpResolved {
    LdClumpResolved {
        genetic_data_path: "g.roar".into(),
        output_dir: ROOT.into(),
        gwas_results: Some("s3://bucket/gwas".into()),
        assoc: None,
        parquet_results: None,
        parquet_variant_id_field: None,
        parquet_ref_field: None,
        parquet_alt_field: None,
        parquet_p_field: None,
        parquet_chrom_field: None,
        parquet_pos_field: None,
        parquet_effect_size_field: None,
        parquet_phenotype_field: None,
        parquet_sample_set_field: None,
        clump_id_field: "SNP".into(),
        clump_p_field: "P".into(),
        clump_chrom_field: None,
        clump_pos_field: None,
        assoc_sample_set: "all_samples".into(),
        assoc_phenotype: "phenotype".into(),
        clump_p1: 1e-4,
        clump_p2: 1e-2,
        clump_r2: 0.5,
        clump_kb: 250,
        clump_mode: ClumpMode::Greedy,
        output_layout: ClumpOutputLayout::Flat,
        r2_bound_skip: R2BoundSkip::Exact,
        phenotype: None,
        phenotype_list: None,
        write_mode: "error-if-exists".into(),
        include_samples: None,
        sample_set_config: None,
        sample_set: vec!["EUR=eur.txt".into()],
        target_chromosomes: vec!["21".into()],
    }
}

fn report_payload() -> LdReportAnalysisMetadata {
    LdReportAnalysisMetadata {
        inputs: LdReportInputs {
            genetic_data_path: "g.roar".into(),
            output_path: format!("{ROOT}/pairs.parquet"),
            partitioned: false,
        },
        parameters: LdReportParameters {
            window_kb: 1000,
            window_variants: 100,
            window_r2: Some(0.2),
            all_by_all: false,
            window_dprime: None,
            window_dprime_minor: None,
            window_dprime_signed: None,
            metrics: LdMetrics::R2,
            dense_fast_path: DenseFastPath::Auto,
            pack_mode: PackMode::All,
            r2_bound_skip: R2BoundSkip::Exact,
            inter_chrom: false,
            partition_shard_rows: 0,
            num_threads: 1,
            variant_qc: LdVariantQcParameters::from(&SampleSetVariantQcConfig {
                min_maf: Some(0.01),
                ..SampleSetVariantQcConfig::default()
            }),
            sample_subset: None,
            target_chromosomes: Vec::new(),
            write_mode: "error-if-exists".to_string(),
        },
        skipped_partitions: 0,
        summary: None,
    }
}

#[test]
fn written_ld_envelopes_match_openapi_schemas() {
    let storage: Arc<dyn StorageBackend> = Arc::new(InMemoryStorageBackend::new());
    write_ok(
        start(&storage, LD_PRUNE_RUN, "prune-ok"),
        prune_payload(Some(LdSampleSubsetProvenance::loaded("keep.txt", 3))),
    );
    write_failed(
        start(&storage, LD_PRUNE_RUN, "prune-failed"),
        prune_payload(Some(LdSampleSubsetProvenance::path_only("keep.txt"))),
    );
    write_failed(
        start(&storage, LD_CLUMP_RUN, "clump-failed"),
        clump_payload(),
    );
    write_ok(start(&storage, LD_RUN, "report-ok"), report_payload());

    let cases = [
        (PRUNE_SCHEMA, LD_PRUNE_RUN, "prune-ok", "ok"),
        (PRUNE_SCHEMA, LD_PRUNE_RUN, "prune-failed", "failed"),
        (CLUMP_SCHEMA, LD_CLUMP_RUN, "clump-failed", "failed"),
        (REPORT_SCHEMA, LD_RUN, "report-ok", "ok"),
    ];
    for (schema_text, kind, run_id, status) in cases {
        let doc = read_run_metadata(storage.as_ref(), ROOT, kind, run_id).unwrap();
        assert_eq!(doc["metadata_schema_version"], 3);
        assert!(
            doc["parameter_resolution"].is_array(),
            "{run_id} missing parameter_resolution"
        );
        assert!(!doc["parameter_resolution"].as_array().unwrap().is_empty());
        assert_eq!(doc["analysis_type"], kind.analysis_type());
        assert_eq!(doc["status"], status, "{run_id}");
        assert_eq!(doc["tags"], serde_json::json!(["cohort", "wave-1"]));
        assert_schema_accepts(schema_text, &doc);
    }
}

/// A complete ld-prune envelope document carrying `sample_sets` verbatim.
///
/// The nested sample-set objects are the subject under test, so they ride
/// inside a real serialized payload rather than being hand-built: the
/// inputs/parameters side stays valid while the sample-set rows vary.
fn prune_doc_with_sample_sets(sample_sets: serde_json::Value) -> serde_json::Value {
    let mut payload = serde_json::to_value(prune_payload(None)).unwrap();
    payload["sample_sets"] = sample_sets;
    serde_json::json!({
        "metadata_schema_version": 3,
        "parameter_resolution": [],
        "analysis_type": "ld-prune",
        "run_id": "r1",
        "created_at": "2026-01-01T00:00:00Z",
        "output_root": ROOT,
        "duration_seconds": 1.0,
        "tool_version": "0",
        "git_commit_hash": "0",
        "machine_info": {
            "os": "linux", "arch": "x86_64", "num_cpus": 1, "cpu_info": "c",
            "blas_backend": "b", "total_ram_gb": null
        },
        "tags": [],
        "status": "ok",
        "analysis_specific": payload,
    })
}

/// One sample-set row whose chromosome stats carry populated write
/// receipts (the shape a post-receipt engine writes).
fn sample_set_with_receipts() -> serde_json::Value {
    serde_json::json!({
        "sample_set_id": "all_samples",
        "r2_threshold": 0.1,
        "window_kb": 1000,
        "window_variants": 100,
        "prune_mode": "parallel",
        "dense_fast_path": "on",
        "dense_fast_path_enabled": true,
        "tie_break": "keep_higher_maf",
        "source_path": "g.roar",
        "sample_count_for_ld": 10,
        "variant_qc": {},
        "total_input": 10,
        "total_qc_pass": 8,
        "total_kept": 6,
        "total_pruned": 2,
        "per_chromosome": [
            [
                "chr1",
                {
                    "input": 10,
                    "qc_pass": 8,
                    "kept": 6,
                    "pruned": 2,
                    "comparisons": 9,
                    "prune_in_path": "sample_set_id=all_samples/chrom=chr1/prune.in",
                    "prune_out_path": "sample_set_id=all_samples/chrom=chr1/prune.out",
                    "clusters_path": "sample_set_id=all_samples/chrom=chr1/clusters.tsv"
                }
            ]
        ],
        "elapsed_seconds": 0.5,
        "package_version": "0.0.0",
        "pruned_at_utc": "2026-01-01T00:00:00Z"
    })
}

/// The newly documented nested defs validate the payloads that exist:
/// rows with receipts, legacy rows without the path keys, minimal sparse
/// objects, and rows carrying unknown forward-compat keys. Nothing that a
/// pre-receipt v2 sidecar could carry is rejected by the nested defs --
/// they document and type-check known fields, imposing none.
#[test]
fn prune_schema_accepts_documented_legacy_and_sparse_nested_sample_sets() {
    let validator = validator(PRUNE_SCHEMA);

    let populated = prune_doc_with_sample_sets(serde_json::json!([sample_set_with_receipts()]));
    assert_conforms(&validator, "populated receipts", &populated);

    // Legacy rows predate the path keys; omitted keys stay accepted.
    let mut legacy = sample_set_with_receipts();
    let stats = legacy["per_chromosome"][0][1].as_object_mut().unwrap();
    stats.remove("prune_in_path");
    stats.remove("prune_out_path");
    stats.remove("clusters_path");
    let doc = prune_doc_with_sample_sets(serde_json::json!([legacy]));
    assert_conforms(&validator, "legacy row without path keys", &doc);

    // Minimal nested objects validate against the documented nested fields
    // of `sample_sets.items`.
    let doc = prune_doc_with_sample_sets(serde_json::json!([{}]));
    assert_conforms(&validator, "minimal sample set", &doc);
    let minimal_pair = serde_json::json!([{ "per_chromosome": [["chr1", {}]] }]);
    let doc = prune_doc_with_sample_sets(minimal_pair);
    assert_conforms(&validator, "minimal chromosome stats", &doc);

    // Unknown nested keys stay accepted, including unknown path-shaped
    // ones a future engine might add.
    let mut future = sample_set_with_receipts();
    future["a_future_engine_field"] = serde_json::json!(42);
    future["per_chromosome"][0][1]["prune_bed_path"] =
        serde_json::json!("sample_set_id=x/chrom=chr1/prune.bed");
    let doc = prune_doc_with_sample_sets(serde_json::json!([future]));
    assert_conforms(&validator, "unknown nested keys", &doc);
}

/// What the nested defs do constrain: known field types when present, and
/// the two-entry pair shape of every `per_chromosome` element.
#[test]
fn prune_schema_rejects_wrong_nested_types_and_pair_length() {
    let validator = validator(PRUNE_SCHEMA);

    let wrong_type = prune_doc_with_sample_sets(serde_json::json!([
        { "per_chromosome": [["chr1", { "prune_in_path": 7 }]] }
    ]));
    assert!(
        !schema_errors(&validator, &wrong_type).is_empty(),
        "a non-string prune_in_path was accepted"
    );

    let one_element = prune_doc_with_sample_sets(serde_json::json!([
        { "per_chromosome": [["chr1"]] }
    ]));
    assert!(
        !schema_errors(&validator, &one_element).is_empty(),
        "a one-element per_chromosome entry was accepted"
    );

    let wrong_counter = prune_doc_with_sample_sets(serde_json::json!([
        { "per_chromosome": [["chr1", { "kept": "many" }]] }
    ]));
    assert!(
        !schema_errors(&validator, &wrong_counter).is_empty(),
        "a non-integer counter was accepted"
    );
}
