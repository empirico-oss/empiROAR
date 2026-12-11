//! Run-metadata payloads for `variant-qc` and `sample-qc`.
//!
//! The variant QC table is
//! `{output}/sample_set_id=<id>/chrom=<chrom>/part-<n>.parquet`; the sample QC
//! table is `{output}/sample_set_id=<id>/part-<n>.parquet`. Each run's
//! [`empiroar_runtime::run_metadata::RunSession`] stamps inputs, parameters,
//! and compact counters into `{output}/metadata/<prefix>__{run_id}.jsonl`.

use empiroar_runtime::run_metadata::RunKind;
use serde::Serialize;

use crate::run::{SampleQcConfig, SampleQcWriteReport, SampleSetConfig, VariantQcConfig};
use crate::sample_qc::{AlleleBucket, SampleQcOutcome};
use crate::variant_qc::VariantQCResults;
use crate::variant_qc_output::QcWriteReport;

pub const VARIANT_QC_RUN: RunKind = RunKind::new("variant-qc", "variant_qc_run");
pub const SAMPLE_QC_RUN: RunKind = RunKind::new("sample-qc", "sample_qc_run");

#[derive(Debug, Clone, Serialize)]
pub(crate) struct VariantQcInputs {
    pub genetic_data_path: String,
    pub output_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub variant_list_file: Option<String>,
    /// `--region` intervals as `chr:start-end`. Empty when no interval was set.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<String>,
    /// Empty when the run read every chromosome.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub chromosomes: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct VariantQcSampleSetParameter {
    pub name: String,
    pub all_samples: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_file: Option<String>,
    pub n_sample_indices: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct VariantQcParameters {
    pub num_threads: usize,
    pub hwe_enabled: bool,
    pub batch_size: usize,
    pub include_sample_ids: bool,
    pub include_missing_sample_ids: bool,
    pub include_ref_sample_ids: bool,
    pub write_mode: String,
    pub sample_sets: Vec<VariantQcSampleSetParameter>,
}

/// Compact counters. Per-variant metrics stay in the parquet table.
///
/// `n_metric_rows` is rows computed. `rows_written` and `skipped_partitions`
/// are the write outcome, so an `append-skip-existing` rerun can report rows
/// that were computed and then left on disk from an earlier run.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct VariantQcSummary {
    pub n_variants_processed: usize,
    pub n_metric_rows: usize,
    pub n_sample_sets: usize,
    pub processing_time_ms: u64,
    pub rows_written: usize,
    pub skipped_partitions: usize,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct VariantQcAnalysisMetadata {
    pub inputs: VariantQcInputs,
    pub parameters: VariantQcParameters,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<VariantQcSummary>,
}

fn sample_set_parameter(set: &SampleSetConfig) -> VariantQcSampleSetParameter {
    VariantQcSampleSetParameter {
        name: set.name.clone(),
        all_samples: set.all_samples,
        sample_file: set.sample_file.clone(),
        n_sample_indices: set.sample_indices.as_ref().map(Vec::len),
    }
}

pub(crate) fn variant_qc_payload(
    config: &VariantQcConfig,
    results: Option<(&VariantQCResults, &QcWriteReport)>,
) -> VariantQcAnalysisMetadata {
    let n_sample_sets = config.sample_sets.len();
    VariantQcAnalysisMetadata {
        inputs: VariantQcInputs {
            genetic_data_path: config.genetic_data_path.clone(),
            output_path: config.output_path.clone(),
            variant_list_file: config.variant_list_file.clone(),
            regions: config.regions.iter().map(ToString::to_string).collect(),
            chromosomes: config.chromosomes.clone(),
        },
        parameters: VariantQcParameters {
            num_threads: config.num_threads,
            hwe_enabled: config.hwe_enabled,
            batch_size: config.batch_size,
            include_sample_ids: config.include_sample_ids,
            include_missing_sample_ids: config.include_missing_sample_ids,
            include_ref_sample_ids: config.include_ref_sample_ids,
            write_mode: config.write_mode.to_string(),
            sample_sets: config
                .sample_sets
                .iter()
                .map(sample_set_parameter)
                .collect(),
        },
        summary: results.map(|(results, report)| VariantQcSummary {
            n_variants_processed: results.total_variants_processed,
            n_metric_rows: results.metrics.len(),
            n_sample_sets,
            processing_time_ms: results.processing_time_ms,
            rows_written: report.rows_written,
            skipped_partitions: report.skipped_partitions,
        }),
    }
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct SampleQcParameters {
    pub num_threads: usize,
    pub batch_size: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_mib: Option<usize>,
    pub write_mode: String,
    pub sample_sets: Vec<VariantQcSampleSetParameter>,
}

/// Variant counts per Hail allele-type bucket.
#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct SampleQcAlleleTypeCounts {
    pub transition: u64,
    pub transversion: u64,
    pub insertion: u64,
    pub deletion: u64,
    pub star: u64,
    pub other: u64,
}

impl SampleQcAlleleTypeCounts {
    fn from_buckets(counts: &[u64; AlleleBucket::COUNT]) -> Self {
        let at = |bucket: AlleleBucket| counts[bucket.index()];
        Self {
            transition: at(AlleleBucket::Transition),
            transversion: at(AlleleBucket::Transversion),
            insertion: at(AlleleBucket::Insertion),
            deletion: at(AlleleBucket::Deletion),
            star: at(AlleleBucket::Star),
            other: at(AlleleBucket::Other),
        }
    }
}

/// Compact counters. Per-sample metrics stay in the parquet table.
///
/// `n_variants_complemented` counts rows whose stored hom bitmap holds hom-REF;
/// their hom-ALT calls are recovered arithmetically. The accumulator fields
/// record the memory plan the run actually used.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct SampleQcSummary {
    pub n_variants_processed: u64,
    pub n_variants_complemented: u64,
    pub n_variants_without_alleles: u64,
    pub variants_by_allele_type: SampleQcAlleleTypeCounts,
    pub n_sample_sets: usize,
    pub rows_written: usize,
    pub skipped_sample_sets: usize,
    pub processing_time_ms: u64,
    pub accumulator_slots: usize,
    pub accumulator_slot_bytes: usize,
    pub memory_budget_bytes: usize,
    pub memory_budget_source: String,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct SampleQcAnalysisMetadata {
    pub inputs: VariantQcInputs,
    pub parameters: SampleQcParameters,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<SampleQcSummary>,
}

/// `results` is `Some((None, _))` when `append-skip-existing` declined every
/// sample set, so no genotype was read.
pub(crate) fn sample_qc_payload(
    config: &SampleQcConfig,
    results: Option<(Option<&SampleQcOutcome>, &SampleQcWriteReport)>,
) -> SampleQcAnalysisMetadata {
    SampleQcAnalysisMetadata {
        inputs: VariantQcInputs {
            genetic_data_path: config.genetic_data_path.clone(),
            output_path: config.output_path.clone(),
            variant_list_file: config.variant_list_file.clone(),
            regions: Vec::new(),
            chromosomes: config.chromosomes.clone(),
        },
        parameters: SampleQcParameters {
            num_threads: config.num_threads,
            batch_size: config.batch_size,
            memory_mib: config.memory_mib,
            write_mode: config.write_mode.to_string(),
            sample_sets: config
                .sample_sets
                .iter()
                .map(sample_set_parameter)
                .collect(),
        },
        summary: results.map(|(outcome, report)| {
            let totals = outcome.map(|o| *o.totals()).unwrap_or_default();
            SampleQcSummary {
                n_variants_processed: totals.n_variants,
                n_variants_complemented: totals.complemented.iter().sum(),
                n_variants_without_alleles: totals.n_without_alleles,
                variants_by_allele_type: SampleQcAlleleTypeCounts::from_buckets(&totals.per_bucket),
                n_sample_sets: config.sample_sets.len(),
                rows_written: report.rows_written,
                skipped_sample_sets: report.skipped_sample_sets,
                processing_time_ms: outcome.map_or(0, |o| o.processing_time_ms),
                accumulator_slots: outcome.map_or(0, |o| o.slot_plan.slots),
                accumulator_slot_bytes: outcome.map_or(0, |o| o.slot_plan.slot_bytes),
                memory_budget_bytes: outcome.map_or(0, |o| o.budget.bytes),
                memory_budget_source: outcome
                    .map_or("none", |o| o.budget.source.as_str())
                    .to_string(),
            }
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
    use empiroar_runtime::run_metadata::{
        read_run_metadata, sidecar_path, RunAnnotations, RunId, RunMetadataError,
    };
    use empiroar_storage::LocalStorageBackend;

    use super::*;
    use crate::run::execute_variant_qc_analysis;

    pub(super) fn test_config(genetic_data_path: &str, output: &str) -> VariantQcConfig {
        VariantQcConfig {
            genetic_data_path: genetic_data_path.to_string(),
            output_path: output.to_string(),
            num_threads: 1,
            hwe_enabled: true,
            batch_size: 1000,
            sample_sets: vec![SampleSetConfig {
                name: "all_samples".to_string(),
                sample_file: None,
                sample_indices: None,
                all_samples: true,
            }],
            include_sample_ids: false,
            include_missing_sample_ids: false,
            include_ref_sample_ids: false,
            variant_list_file: None,
            regions: Vec::new(),
            chromosomes: Vec::new(),
            write_mode: empiroar_storage::WriteMode::ErrorIfExists,
            annotations: RunAnnotations {
                run_id: Some(RunId::parse("qc-1").unwrap()),
                description: Some("panel screen".to_string()),
                tags: vec!["cohort".to_string()],
            },
        }
    }

    fn build_dataset(dir: &Path) -> String {
        let mut het = ETXRoaringGenotype::new("chr1:100:A:G".to_string());
        het.hets.add(0);
        het.encoded_homs.add(2);
        let mut hom = ETXRoaringGenotype::new("chr1:200:C:T".to_string());
        hom.encoded_homs.add(1);
        let path = dir.join("dataset.roar").to_str().unwrap().to_string();
        ParquetGenotypeRepository::build_dataset(
            &[het, hom],
            (0..4).map(|i| format!("S{i}")).collect(),
        )
        .output_path(&path)
        .description("variant-qc lifecycle fixture")
        .rows_per_batch(10)
        .batches_per_file(1)
        .build()
        .expect("build dataset");
        path
    }

    fn sidecar_bytes(out: &str) -> Vec<u8> {
        std::fs::read(sidecar_path(
            &LocalStorageBackend::new(),
            out,
            VARIANT_QC_RUN,
            "qc-1",
        ))
        .expect("sidecar exists")
    }

    #[test]
    fn rerun_with_the_same_run_id_is_refused_before_results_change() {
        let tmp = tempfile::tempdir().unwrap();
        let dataset = build_dataset(tmp.path());
        let out = tmp.path().join("qc");
        let out = out.to_str().unwrap();
        execute_variant_qc_analysis(test_config(&dataset, out)).unwrap();
        let results_path = Path::new(out)
            .join("sample_set_id=all_samples")
            .join("chrom=chr1");
        let results = std::fs::read(results_path.join("part-0.parquet")).unwrap();
        let sidecar = sidecar_bytes(out);

        let mut rerun = test_config(&dataset, out);
        rerun.hwe_enabled = false;
        let err = execute_variant_qc_analysis(rerun).unwrap_err();
        assert!(
            matches!(
                err.downcast_ref::<RunMetadataError>(),
                Some(RunMetadataError::SidecarExists { .. })
            ),
            "expected the session to refuse the repeated run id, got: {err}"
        );
        assert_eq!(
            std::fs::read(results_path.join("part-0.parquet")).unwrap(),
            results
        );
        assert_eq!(sidecar_bytes(out), sidecar);
    }

    #[test]
    fn missing_input_writes_a_failed_sidecar() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("qc");
        let out = out.to_str().unwrap();
        let missing = tmp.path().join("missing.roar");
        execute_variant_qc_analysis(test_config(missing.to_str().unwrap(), out)).unwrap_err();

        let doc =
            read_run_metadata(&LocalStorageBackend::new(), out, VARIANT_QC_RUN, "qc-1").unwrap();
        assert_eq!(doc["metadata_schema_version"], 3);
        assert!(
            doc.get("parameter_resolution")
                .and_then(|value| value.as_array())
                .is_some_and(|entries| !entries.is_empty()),
            "failed sidecar must carry parameter_resolution"
        );
        assert_eq!(doc["status"], "failed");
        assert_eq!(doc["run_id"], "qc-1");
        assert_eq!(doc["description"], "panel screen");
        assert_eq!(doc["tags"], serde_json::json!(["cohort"]));
        assert_eq!(doc["analysis_specific"]["parameters"]["hwe_enabled"], true);
        assert!(doc["analysis_specific"].get("summary").is_none());
    }
}

#[cfg(test)]
mod schema_tests {
    use empiroar_runtime::run_metadata::RunReport;

    use super::tests::test_config;
    use super::*;
    use crate::variant_qc::VariantQCMetrics;

    fn metric(sample_set_id: &str, variant_id: &str) -> VariantQCMetrics {
        VariantQCMetrics {
            sample_set_id: sample_set_id.to_string(),
            variant_id: variant_id.to_string(),
            chrom: "chr1".to_string(),
            n_het: 1,
            n_hom_alt: 1,
            n_hom_ref: 2,
            n_missing: 0,
            n_not_missing: 4,
            ac: 3,
            aaf: 0.375,
            maf: 0.375,
            mac: 3,
            hwe_pvalue: Some(0.5),
            het_sample_ids: None,
            hom_alt_sample_ids: None,
            missing_sample_ids: None,
            hom_ref_sample_ids: None,
        }
    }

    #[test]
    fn variant_qc_completed_session_is_schema_v3() {
        use std::sync::Arc;

        use empiroar_run_metadata_conformance::{assert_conforms, validator};
        use empiroar_runtime::run_metadata::{
            read_run_metadata, RunAnnotations, RunId, RunSession,
        };
        use empiroar_storage::{InMemoryStorageBackend, StorageBackend, WriteMode};

        let mut config = test_config("memory://cohort.roar", "memory://out");
        config.variant_list_file = Some("/data/panel.txt".to_string());
        config.regions = vec![empiroar_identity::variant_utils::RegionalInterval {
            chromosome: "chr1".to_string(),
            start_pos: 50,
            end_pos: 150,
        }];
        config.include_missing_sample_ids = true;
        config.sample_sets.push(SampleSetConfig {
            name: "EUR".to_string(),
            sample_file: Some("/data/eur.txt".to_string()),
            sample_indices: Some(vec![0, 2]),
            all_samples: false,
        });
        let results = VariantQCResults {
            metrics: vec![
                metric("all_samples", "chr1:100:A:G"),
                metric("EUR", "chr1:100:A:G"),
            ],
            total_variants_processed: 1,
            processing_time_ms: 42,
        };
        let write = QcWriteReport {
            rows_written: results.metrics.len(),
            skipped_partitions: 0,
        };
        let storage: Arc<dyn StorageBackend> = Arc::new(InMemoryStorageBackend::new());
        let report = crate::parameter_report::VariantQcInvocation::from_config(config.clone())
            .parameter_report()
            .expect("report");
        let session = RunSession::start(
            storage.clone(),
            VARIANT_QC_RUN,
            RunAnnotations {
                run_id: Some(RunId::parse("qc-v3").unwrap()),
                ..config.annotations.clone()
            },
            "memory://out",
            WriteMode::ErrorIfExists,
        )
        .unwrap()
        .with_parameter_report(report);
        session
            .run(
                |_| {
                    Ok::<_, empiroar_runtime::run_metadata::RunMetadataError>((
                        (),
                        RunReport::ok(variant_qc_payload(&config, Some((&results, &write)))),
                    ))
                },
                || unreachable!("work succeeded"),
            )
            .unwrap();
        let doc =
            read_run_metadata(storage.as_ref(), "memory://out", VARIANT_QC_RUN, "qc-v3").unwrap();
        assert_eq!(doc["metadata_schema_version"], 3);
        assert!(doc["parameter_resolution"].as_array().unwrap().len() > 0);
        assert_eq!(doc["analysis_specific"]["summary"]["n_metric_rows"], 2);
        assert_eq!(
            doc["analysis_specific"]["inputs"]["regions"],
            serde_json::json!(["chr1:50-150"])
        );
        assert_conforms(
            &validator(include_str!(
                "../../empiroar/schemas/variant_qc_run_metadata.schema.json"
            )),
            "completed",
            &doc,
        );

        let failed_storage: Arc<dyn StorageBackend> = Arc::new(InMemoryStorageBackend::new());
        let failed_report =
            crate::parameter_report::VariantQcInvocation::from_config(config.clone())
                .parameter_report()
                .expect("report");
        let failed_session = RunSession::start(
            failed_storage.clone(),
            VARIANT_QC_RUN,
            RunAnnotations {
                run_id: Some(RunId::parse("qc-v3-failed").unwrap()),
                ..config.annotations.clone()
            },
            "memory://out",
            WriteMode::ErrorIfExists,
        )
        .unwrap()
        .with_parameter_report(failed_report);
        let error: Result<(), Box<dyn std::error::Error>> = failed_session.run(
            |_| Err("input missing".into()),
            || variant_qc_payload(&config, None),
        );
        error.unwrap_err();
        let failed = read_run_metadata(
            failed_storage.as_ref(),
            "memory://out",
            VARIANT_QC_RUN,
            "qc-v3-failed",
        )
        .unwrap();
        assert_eq!(failed["status"], "failed");
        assert_eq!(failed["metadata_schema_version"], 3);
        assert!(failed["analysis_specific"].get("summary").is_none());
        assert!(failed["parameter_resolution"].as_array().unwrap().len() > 0);
    }

    /// The Python reader loads these documents. The payload matches the
    /// in-memory schema fixture; the report is the one that config produces.
    #[test]
    fn variant_qc_golden_sidecars() {
        use crate::run::SampleSetConfig;
        use empiroar_runtime::run_metadata::RunReport;

        let mut config = test_config("/data/cohort.roar", "/results/variant-qc");
        config.variant_list_file = Some("/data/panel.txt".to_string());
        config.regions = vec![empiroar_identity::variant_utils::RegionalInterval {
            chromosome: "chr1".to_string(),
            start_pos: 50,
            end_pos: 150,
        }];
        config.include_missing_sample_ids = true;
        config.sample_sets.push(SampleSetConfig {
            name: "EUR".to_string(),
            sample_file: Some("/data/eur.txt".to_string()),
            sample_indices: Some(vec![0, 2]),
            all_samples: false,
        });
        let results = VariantQCResults {
            metrics: vec![
                metric("all_samples", "chr1:100:A:G"),
                metric("EUR", "chr1:100:A:G"),
            ],
            total_variants_processed: 1,
            processing_time_ms: 42,
        };
        let write = QcWriteReport {
            rows_written: results.metrics.len(),
            skipped_partitions: 0,
        };
        let golden = empiroar_run_metadata_conformance::Golden::new(
            "variant-qc",
            VARIANT_QC_RUN,
            include_str!("../../empiroar/schemas/variant_qc_run_metadata.schema.json"),
        )
        .with_parameter_report(
            crate::parameter_report::VariantQcInvocation::from_config(config.clone())
                .parameter_report()
                .expect("variant-qc report"),
        );
        golden.completed(RunReport::ok(variant_qc_payload(
            &config,
            Some((&results, &write)),
        )));
        golden.failed(|| variant_qc_payload(&config, None));
    }
}

#[cfg(test)]
mod sample_qc_tests {
    use std::path::Path;

    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
    use empiroar_run_metadata_conformance::Golden;
    use empiroar_runtime::run_metadata::{
        read_run_metadata, RunAnnotations, RunId, RunMetadataError, RunReport,
    };
    use empiroar_storage::LocalStorageBackend;

    use super::*;
    use crate::run::execute_sample_qc_analysis;
    use crate::sample_qc::{BudgetSource, MemoryBudget, SlotPlan, VariantTotals};

    fn test_config(genetic_data_path: &str, output: &str) -> SampleQcConfig {
        SampleQcConfig {
            genetic_data_path: genetic_data_path.to_string(),
            output_path: output.to_string(),
            num_threads: 2,
            batch_size: 1000,
            sample_sets: vec![SampleSetConfig {
                name: "all_samples".to_string(),
                sample_file: None,
                sample_indices: None,
                all_samples: true,
            }],
            variant_list_file: None,
            chromosomes: Vec::new(),
            memory_mib: Some(64),
            write_mode: empiroar_storage::WriteMode::ErrorIfExists,
            annotations: RunAnnotations {
                run_id: Some(RunId::parse("sqc-1").unwrap()),
                description: Some("sample screen".to_string()),
                tags: vec!["cohort".to_string()],
            },
        }
    }

    fn build_dataset(dir: &Path) -> String {
        let mut het = ETXRoaringGenotype::new("chr1:100:A:G".to_string());
        het.hets.add(0);
        het.encoded_homs.add(2);
        let mut hom = ETXRoaringGenotype::new("chr1:200:C:T".to_string());
        hom.encoded_homs.add(1);
        let path = dir.join("dataset.roar").to_str().unwrap().to_string();
        ParquetGenotypeRepository::build_dataset(
            &[het, hom],
            (0..4).map(|i| format!("S{i}")).collect(),
        )
        .output_path(&path)
        .description("sample-qc lifecycle fixture")
        .rows_per_batch(10)
        .batches_per_file(1)
        .build()
        .expect("build dataset");
        path
    }

    #[test]
    fn completed_run_writes_rows_and_a_summary() {
        let tmp = tempfile::tempdir().unwrap();
        let dataset = build_dataset(tmp.path());
        let out = tmp.path().join("sqc");
        let out = out.to_str().unwrap();
        execute_sample_qc_analysis(test_config(&dataset, out)).unwrap();

        assert!(Path::new(out)
            .join("sample_set_id=all_samples")
            .join("part-0.parquet")
            .is_file());
        let doc =
            read_run_metadata(&LocalStorageBackend::new(), out, SAMPLE_QC_RUN, "sqc-1").unwrap();
        assert_eq!(doc["status"], "ok");
        let summary = &doc["analysis_specific"]["summary"];
        assert_eq!(summary["n_variants_processed"], 2);
        assert_eq!(summary["rows_written"], 4);
        assert_eq!(summary["memory_budget_source"], "explicit");
    }

    #[test]
    fn rerun_with_the_same_run_id_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let dataset = build_dataset(tmp.path());
        let out = tmp.path().join("sqc");
        let out = out.to_str().unwrap();
        execute_sample_qc_analysis(test_config(&dataset, out)).unwrap();
        let err = execute_sample_qc_analysis(test_config(&dataset, out)).unwrap_err();
        assert!(matches!(
            err.downcast_ref::<RunMetadataError>(),
            Some(RunMetadataError::SidecarExists { .. })
        ));
    }

    #[test]
    fn missing_input_writes_a_failed_sidecar() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("sqc");
        let out = out.to_str().unwrap();
        let missing = tmp.path().join("missing.roar");
        execute_sample_qc_analysis(test_config(missing.to_str().unwrap(), out)).unwrap_err();
        let doc =
            read_run_metadata(&LocalStorageBackend::new(), out, SAMPLE_QC_RUN, "sqc-1").unwrap();
        assert_eq!(doc["status"], "failed");
        assert!(doc["analysis_specific"].get("summary").is_none());
    }

    #[test]
    fn sample_qc_golden_sidecars() {
        let mut config = test_config("/data/cohort.roar", "/results/sample-qc");
        config.variant_list_file = Some("/data/panel.txt".to_string());
        config.chromosomes = vec!["chr1".to_string()];
        config.sample_sets.push(SampleSetConfig {
            name: "EUR".to_string(),
            sample_file: Some("/data/eur.txt".to_string()),
            sample_indices: None,
            all_samples: false,
        });
        let outcome = SampleQcOutcome::fixed(
            VariantTotals {
                n_variants: 10,
                per_bucket: [4, 2, 1, 1, 0, 2],
                complemented: [1, 0, 0, 1, 0, 0],
                n_without_alleles: 1,
            },
            SlotPlan {
                slots: 2,
                slot_bytes: 1040,
            },
            MemoryBudget {
                bytes: 64 * 1024 * 1024,
                source: BudgetSource::Explicit,
            },
            42,
        );
        let report = SampleQcWriteReport {
            rows_written: 30,
            skipped_sample_sets: 0,
        };
        let golden = Golden::new(
            "sample-qc",
            SAMPLE_QC_RUN,
            include_str!("../../empiroar/schemas/sample_qc_run_metadata.schema.json"),
        )
        .with_parameter_report(
            crate::sample_qc_report::sample_qc_parameter_report(
                &config,
                &std::collections::BTreeSet::new(),
                empiroar_runtime::parameter_report::ParameterSource::Cli,
                false,
            )
            .expect("sample-qc report"),
        );
        golden.completed(RunReport::ok(sample_qc_payload(
            &config,
            Some((Some(&outcome), &report)),
        )));
        let failed = golden.failed(|| sample_qc_payload(&config, None));
        assert!(failed["analysis_specific"].get("summary").is_none());
    }
}
