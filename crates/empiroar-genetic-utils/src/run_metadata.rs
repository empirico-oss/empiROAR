//! Run-metadata payloads for `pca`, `pca-project`, and `grm`.
//!
//! Engines keep writing result files and returning their in-memory results.
//! Each run is wrapped in a [`empiroar_runtime::run_metadata::RunSession`]
//! that stamps a compact summary of those results into
//! `{output}/metadata/{prefix}__{run_id}.jsonl`.

use std::sync::Arc;

use empiroar_identity::variant_source::{ResolvedVariantList, VariantListSourceProvenance};
use empiroar_runtime::run_metadata::RunKind;
use serde::Serialize;

use crate::entities::{MissingnessMode, PcaResult, PcaSolverKind, ScoreScaling};
use crate::grm::config::GrmConfig;
use crate::grm::entities::{GrmComputeMode, GrmOutputFormat, GrmResult};
use crate::projection::{ProjectionConfig, ProjectionResult};
use crate::PcaConfig;

pub const PCA_RUN: RunKind = RunKind::new("pca", "pca_run");
pub const PCA_PROJECT_RUN: RunKind = RunKind::new("pca-project", "pca_project_run");
pub const GRM_RUN: RunKind = RunKind::new("grm", "grm_run");

fn is_zero(count: &usize) -> bool {
    *count == 0
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct PcaInputs {
    pub genetic_data_path: String,
    pub output_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_list_path: Option<String>,
    #[serde(skip_serializing_if = "is_zero")]
    pub sample_list_count: usize,
    /// Chromosome allowlist. Empty means no chromosome filter.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub chromosomes: Vec<String>,
    #[serde(flatten)]
    pub variant_list: VariantListInputs,
}

/// The `--variants` inputs PCA and GRM record. Every key is omitted without a
/// list. `variant_list_path` and `variant_list_count` predate
/// `variant_list_sources` and repeat its `path` and `id_count`.
#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct VariantListInputs {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub variant_list_path: Option<String>,
    #[serde(skip_serializing_if = "is_zero")]
    pub variant_list_count: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub variant_list_sources: Vec<VariantListSourceProvenance>,
}

impl VariantListInputs {
    fn of(list: Option<&Arc<ResolvedVariantList>>) -> Self {
        let Some(list) = list else {
            return Self::default();
        };
        let provenance = list.provenance();
        Self {
            variant_list_path: Some(provenance.path.clone()),
            variant_list_count: provenance.id_count,
            variant_list_sources: vec![provenance.clone()],
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct PcaParameters {
    pub k: usize,
    pub sample_set_id: String,
    pub block_size: usize,
    pub solver: String,
    pub oversampling: usize,
    pub power_iterations: Option<usize>,
    pub missingness: String,
    pub score_scaling: String,
    pub loadings: bool,
    pub gram_free: Option<bool>,
    pub max_gram_gb: f64,
    pub seed: u64,
    pub num_threads: usize,
    /// Result-file write mode (`Display`), not the sidecar collision policy.
    pub write_mode: String,
}

/// Compact counters. Scores and loadings stay in the parquet tables.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct PcaSummary {
    pub n_samples: usize,
    pub n_components: usize,
    pub n_variants_used: usize,
    pub loadings_written: bool,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct PcaAnalysisMetadata {
    pub inputs: PcaInputs,
    pub parameters: PcaParameters,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<PcaSummary>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct PcaProjectInputs {
    pub genetic_data_path: String,
    pub loadings_path: String,
    pub output_path: String,
    pub reference_genetic_data_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_list_path: Option<String>,
    #[serde(skip_serializing_if = "is_zero")]
    pub sample_list_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_sample_list_path: Option<String>,
    #[serde(skip_serializing_if = "is_zero")]
    pub reference_sample_list_count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct PcaProjectParameters {
    pub sample_set_id: String,
    pub block_size: usize,
    pub num_threads: usize,
    /// Result-file write mode (`Display`), not the sidecar collision policy.
    pub write_mode: String,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct PcaProjectSummary {
    pub n_query_samples: usize,
    pub n_components: usize,
    pub n_variants_used: usize,
    pub n_reference_variants: usize,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct PcaProjectAnalysisMetadata {
    pub inputs: PcaProjectInputs,
    pub parameters: PcaProjectParameters,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<PcaProjectSummary>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct GrmInputs {
    pub genetic_data_path: String,
    pub output_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_list_path: Option<String>,
    #[serde(skip_serializing_if = "is_zero")]
    pub sample_list_count: usize,
    /// Chromosome allowlist. Empty means no chromosome filter.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub chromosomes: Vec<String>,
    #[serde(flatten)]
    pub variant_list: VariantListInputs,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct GrmParameters {
    pub sample_set_id: String,
    pub block_size: usize,
    pub compute_mode: String,
    pub relatedness_cutoff: Option<f64>,
    pub min_maf: f64,
    #[serde(rename = "max_missing", alias = "max_missing_rate")]
    pub max_missing_rate: f64,
    pub num_screen_markers: usize,
    pub screen_seed: u64,
    pub band_size: usize,
    pub grm_band_rows: usize,
    pub grm_part: Option<usize>,
    pub grm_num_parts: Option<usize>,
    pub set_diagonal_one: bool,
    pub output_formats: Vec<String>,
    pub num_threads: usize,
    /// Result-file write mode (`Display`), not the sidecar collision policy.
    pub write_mode: String,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct GrmSummary {
    pub kind: String,
    pub n_samples: Option<usize>,
    pub m_markers: usize,
    pub n_entries: Option<usize>,
    pub part: Option<usize>,
    pub num_parts: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct GrmAnalysisMetadata {
    pub inputs: GrmInputs,
    pub parameters: GrmParameters,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<GrmSummary>,
}

/// Sidecar root for a result `output_path`.
pub(crate) fn output_root(path: &str) -> &str {
    path.trim_end_matches('/')
}

pub(crate) fn pca_payload(
    config: &PcaConfig,
    num_threads: usize,
    result: Option<&PcaResult>,
) -> PcaAnalysisMetadata {
    PcaAnalysisMetadata {
        inputs: PcaInputs {
            genetic_data_path: config.genetic_data_path.clone(),
            output_path: config.output_path.clone(),
            sample_list_path: config.sample_list.as_ref().map(|list| list.path.clone()),
            sample_list_count: config
                .sample_list
                .as_ref()
                .map(|list| list.count)
                .unwrap_or(0),
            chromosomes: config.chromosomes.clone(),
            variant_list: VariantListInputs::of(config.variant_list.as_ref()),
        },
        parameters: PcaParameters {
            k: config.k,
            sample_set_id: config.sample_set_id.clone(),
            block_size: config.block_size,
            solver: solver_name(config.solver).to_string(),
            oversampling: config.oversampling,
            power_iterations: config.q_iterations,
            missingness: missingness_name(config.missingness_mode).to_string(),
            score_scaling: score_scaling_name(config.score_scaling).to_string(),
            loadings: config.compute_loadings,
            gram_free: config.gram_free,
            max_gram_gb: config.max_gram_gb,
            seed: config.random_seed,
            num_threads,
            write_mode: config.write_mode.to_string(),
        },
        summary: result.map(|result| PcaSummary {
            n_samples: result.sample_ids.len(),
            n_components: result.eigenvalues.len(),
            n_variants_used: result.n_variants_used,
            loadings_written: result.loadings.is_some(),
        }),
    }
}

pub(crate) fn project_payload(
    config: &ProjectionConfig,
    num_threads: usize,
    result: Option<&ProjectionResult>,
) -> PcaProjectAnalysisMetadata {
    PcaProjectAnalysisMetadata {
        inputs: PcaProjectInputs {
            genetic_data_path: config.genetic_data_path.clone(),
            loadings_path: config.loadings_path.clone(),
            output_path: config.output_path.clone(),
            reference_genetic_data_path: config.reference_genetic_data_path.clone(),
            sample_list_path: config.sample_list.as_ref().map(|list| list.path.clone()),
            sample_list_count: config
                .sample_list
                .as_ref()
                .map(|list| list.count)
                .unwrap_or(0),
            reference_sample_list_path: config
                .reference_sample_list
                .as_ref()
                .map(|list| list.path.clone()),
            reference_sample_list_count: config
                .reference_sample_list
                .as_ref()
                .map(|list| list.count)
                .unwrap_or(0),
        },
        parameters: PcaProjectParameters {
            sample_set_id: config.sample_set_id.clone(),
            block_size: config.block_size,
            num_threads,
            write_mode: config.write_mode.to_string(),
        },
        summary: result.map(|result| PcaProjectSummary {
            n_query_samples: result.sample_ids.len(),
            n_components: result.k,
            n_variants_used: result.n_variants_used,
            n_reference_variants: result.n_reference_variants,
        }),
    }
}

pub(crate) fn grm_payload(
    config: &GrmConfig,
    num_threads: usize,
    result: Option<&GrmResult>,
) -> GrmAnalysisMetadata {
    let (part, num_parts) = config
        .grm_part
        .map(|(part, num_parts)| (Some(part), Some(num_parts)))
        .unwrap_or((None, None));
    GrmAnalysisMetadata {
        inputs: GrmInputs {
            genetic_data_path: config.genetic_data_path.clone(),
            output_path: config.output_path.clone(),
            sample_list_path: config.sample_list.as_ref().map(|list| list.path.clone()),
            sample_list_count: config
                .sample_list
                .as_ref()
                .map(|list| list.count)
                .unwrap_or(0),
            chromosomes: config.chromosomes.clone(),
            variant_list: VariantListInputs::of(config.variant_list.as_ref()),
        },
        parameters: GrmParameters {
            sample_set_id: config.sample_set_id.clone(),
            block_size: config.block_size,
            compute_mode: compute_mode_name(config.compute_mode).to_string(),
            relatedness_cutoff: config.relatedness_cutoff,
            min_maf: config.min_maf,
            max_missing_rate: config.max_missing_rate,
            num_screen_markers: config.num_screen_markers,
            screen_seed: config.screen_seed,
            band_size: config.band_size,
            grm_band_rows: config.grm_band_rows,
            grm_part: part,
            grm_num_parts: num_parts,
            set_diagonal_one: config.set_diagonal_one,
            output_formats: config
                .output_formats
                .iter()
                .map(|format| output_format_name(*format).to_string())
                .collect(),
            num_threads,
            write_mode: config.write_mode.to_string(),
        },
        summary: result.map(grm_summary),
    }
}

fn grm_summary(result: &GrmResult) -> GrmSummary {
    match result {
        GrmResult::Sparse(sparse) => GrmSummary {
            kind: "sparse".to_string(),
            n_samples: Some(sparse.n_samples()),
            m_markers: sparse.m_markers,
            n_entries: Some(sparse.nnz()),
            part: None,
            num_parts: None,
        },
        GrmResult::Dense(dense) => GrmSummary {
            kind: "dense".to_string(),
            n_samples: Some(dense.sample_ids.len()),
            m_markers: dense.m_markers,
            n_entries: None,
            part: None,
            num_parts: None,
        },
        GrmResult::Tiled(summary) => GrmSummary {
            kind: "tiled".to_string(),
            n_samples: None,
            m_markers: summary.m_markers,
            n_entries: None,
            part: Some(summary.part),
            num_parts: Some(summary.num_parts),
        },
        GrmResult::TiledSparse(summary) => GrmSummary {
            kind: "tiled-sparse".to_string(),
            n_samples: None,
            m_markers: summary.m_markers,
            n_entries: Some(summary.entries_written),
            part: Some(summary.part),
            num_parts: Some(summary.num_parts),
        },
    }
}

fn solver_name(kind: PcaSolverKind) -> &'static str {
    match kind {
        PcaSolverKind::Exact => "exact",
        PcaSolverKind::Randomized => "randomized",
    }
}

fn missingness_name(mode: MissingnessMode) -> &'static str {
    match mode {
        MissingnessMode::MeanImpute => "mean-impute",
        MissingnessMode::PerPair => "per-pair",
    }
}

fn score_scaling_name(scaling: ScoreScaling) -> &'static str {
    match scaling {
        ScoreScaling::Scaled => "scaled",
        ScoreScaling::RawEigenvectors => "raw",
    }
}

fn compute_mode_name(mode: GrmComputeMode) -> &'static str {
    match mode {
        GrmComputeMode::ScreenRefine => "screen-refine",
        GrmComputeMode::Dense => "dense",
    }
}

fn output_format_name(format: GrmOutputFormat) -> &'static str {
    match format {
        GrmOutputFormat::Parquet => "parquet",
        GrmOutputFormat::SaigeMtx => "saige-mtx",
        GrmOutputFormat::GctaSp => "gcta-sp",
        GrmOutputFormat::GctaBin => "gcta-bin",
    }
}

#[cfg(test)]
mod lifecycle_tests;

/// `value` resolved for `--variants` on a fresh in-memory backend holding
/// `files`.
#[cfg(test)]
fn resolve_in_memory(value: &str, files: &[(&str, String)]) -> Arc<ResolvedVariantList> {
    use empiroar_identity::variant_source::{InlineIds, SampleSetBinding, VariantSourceResolver};
    use empiroar_storage::{InMemoryStorageBackend, StorageBackend};

    let storage = Arc::new(InMemoryStorageBackend::new());
    for (path, body) in files {
        storage
            .write_file(path, body.clone().into_bytes())
            .expect("in-memory write");
    }
    VariantSourceResolver::new(storage)
        .resolve(
            value,
            &SampleSetBinding::Cohort,
            InlineIds::Rejected,
            "--variants",
        )
        .expect("the list resolves")
}

#[cfg(test)]
fn variant_list_file(path: &str, ids: &[&str]) -> Arc<ResolvedVariantList> {
    resolve_in_memory(path, &[(path, ids.join("\n"))])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::IdListProvenance;
    use crate::parameter_report::PcaInvocation;
    use empiroar_storage::WriteMode;

    fn test_report() -> empiroar_runtime::parameter_report::ParameterReport {
        PcaInvocation::from_config(PcaConfig::with_required_paths("/g.roar", "/out"))
            .parameter_report()
            .expect("test report")
    }

    /// Error-if-exists still refuses a second write when the first sidecar is
    /// not failed. A successful document must not be replaced by a retry that
    /// reuses the same run id.
    #[test]
    fn sidecar_rejects_a_second_write_when_the_first_is_not_failed() {
        use empiroar_runtime::run_metadata::{
            read_run_metadata, RunAnnotations, RunMetadataError, RunReport, RunSession,
        };
        use empiroar_storage::LocalStorageBackend;

        let root = tempfile::tempdir().unwrap();
        let root_path = root.path().to_str().unwrap();
        let config = PcaConfig::with_required_paths("/g.roar", root_path);
        let annotations = RunAnnotations::from_cli(Some("pca-ok"), None, None).unwrap();
        let write_ok = |annotations: RunAnnotations| {
            RunSession::open(
                PCA_RUN,
                annotations,
                output_root(root_path),
                WriteMode::ErrorIfExists,
            )
            .unwrap()
            .with_parameter_report(test_report())
            .run(
                |_| {
                    Ok::<((), RunReport<PcaAnalysisMetadata>), RunMetadataError>((
                        (),
                        RunReport::ok(pca_payload(&config, 2, None)),
                    ))
                },
                || pca_payload(&config, 2, None),
            )
        };
        write_ok(annotations.clone()).unwrap();
        let original =
            read_run_metadata(&LocalStorageBackend::new(), root_path, PCA_RUN, "pca-ok").unwrap();

        // Error-if-exists refuses at start, before the second write.
        let err = match RunSession::open(
            PCA_RUN,
            annotations,
            output_root(root_path),
            WriteMode::ErrorIfExists,
        ) {
            Err(err) => err,
            Ok(_) => panic!("error-if-exists must refuse a non-failed sidecar"),
        };
        assert!(
            matches!(err, RunMetadataError::SidecarExists { .. }),
            "refusal must name the existing sidecar, got {err}"
        );
        assert!(
            err.to_string().contains("already exists"),
            "refusal must name the existing sidecar, got {err}"
        );
        assert_eq!(
            read_run_metadata(&LocalStorageBackend::new(), root_path, PCA_RUN, "pca-ok").unwrap(),
            original,
            "a refused write must leave the original sidecar bytes in place"
        );
    }

    fn filtered_pca(sample_list: &str, count: usize, write_mode: WriteMode) -> PcaConfig {
        let mut config = PcaConfig::with_required_paths("/g.roar", "/out");
        config.sample_ids = Some(vec!["sample-a".to_string(), "sample-b".to_string()]);
        config.sample_list = Some(IdListProvenance::new(sample_list, count));
        config.chromosomes = vec!["chr1".to_string(), "chr2".to_string()];
        config.variant_list = Some(variant_list_file("/variants.txt", &["rs1"]));
        config.write_mode = write_mode;
        config
    }

    #[test]
    fn same_k_and_solver_with_different_sample_lists_are_distinct() {
        let cohort_a = pca_payload(
            &filtered_pca("/cohort-a.txt", 2, WriteMode::Overwrite),
            4,
            None,
        );
        let cohort_b = pca_payload(
            &filtered_pca("/cohort-b.txt", 9, WriteMode::Overwrite),
            4,
            None,
        );
        assert_eq!(cohort_a.parameters.k, cohort_b.parameters.k);
        assert_eq!(cohort_a.parameters.solver, cohort_b.parameters.solver);

        let json_a = serde_json::to_value(&cohort_a).unwrap();
        let json_b = serde_json::to_value(&cohort_b).unwrap();
        assert_ne!(json_a, json_b);
        assert_eq!(json_a["inputs"]["sample_list_path"], "/cohort-a.txt");
        assert_eq!(json_a["inputs"]["sample_list_count"], 2);
        assert_eq!(json_b["inputs"]["sample_list_count"], 9);
        assert_eq!(json_a["inputs"]["chromosomes"][0], "chr1");
        assert_eq!(json_a["inputs"]["variant_list_path"], "/variants.txt");
        assert_eq!(json_a["inputs"]["variant_list_count"], 1);
        assert_eq!(json_a["inputs"]["variant_list_sources"][0]["kind"], "file");
        assert_eq!(
            json_a["inputs"]["variant_list_sources"][0]["path"],
            "/variants.txt"
        );
        assert_eq!(json_a["parameters"]["write_mode"], "overwrite");

        let rendered = serde_json::to_string(&json_a).unwrap();
        assert!(
            !rendered.contains("sample-a") && !rendered.contains("rs1"),
            "the sidecar must not expand sample or variant id lists, got: {rendered}"
        );
    }

    #[test]
    fn unfiltered_payloads_omit_list_paths_and_zero_counts() {
        let pca = pca_payload(&PcaConfig::with_required_paths("/g.roar", "/out"), 1, None);
        let json = serde_json::to_value(&pca).unwrap();
        assert!(json["inputs"].get("sample_list_path").is_none());
        assert!(json["inputs"].get("sample_list_count").is_none());
        assert!(json["inputs"].get("chromosomes").is_none());
        assert!(json["inputs"].get("variant_list_path").is_none());
        assert!(json["inputs"].get("variant_list_count").is_none());
        assert!(json["inputs"].get("variant_list_sources").is_none());
        assert_eq!(json["parameters"]["write_mode"], "error-if-exists");

        let project = project_payload(
            &crate::ProjectionConfig::with_required_paths("/q.roar", "/loadings", "/out"),
            1,
            None,
        );
        let project_json = serde_json::to_value(&project).unwrap();
        assert!(project_json["inputs"].get("sample_list_path").is_none());
        assert!(project_json["inputs"]
            .get("reference_sample_list_path")
            .is_none());
        assert!(project_json["inputs"].get("sample_list_count").is_none());
        assert!(project_json["inputs"]
            .get("reference_sample_list_count")
            .is_none());
        assert_eq!(project_json["parameters"]["write_mode"], "error-if-exists");

        let grm = grm_payload(
            &crate::GrmConfig::with_required_paths("/g.roar", "/out"),
            1,
            None,
        );
        let grm_json = serde_json::to_value(&grm).unwrap();
        assert!(grm_json["inputs"].get("sample_list_path").is_none());
        assert!(grm_json["inputs"].get("variant_list_count").is_none());
        assert!(grm_json["inputs"].get("variant_list_sources").is_none());
        assert_eq!(grm_json["parameters"]["write_mode"], "error-if-exists");
    }

    #[test]
    fn project_and_grm_filters_distinguish_otherwise_identical_runs() {
        let mut project_a =
            crate::ProjectionConfig::with_required_paths("/q.roar", "/loadings", "/out");
        project_a.sample_ids = Some(vec!["hidden-query".to_string()]);
        project_a.sample_list = Some(IdListProvenance::new("/query-a.txt", 1));
        project_a.reference_sample_ids = Some(vec!["hidden-ref".to_string()]);
        project_a.reference_sample_list = Some(IdListProvenance::new("/ref-a.txt", 4));
        project_a.write_mode = WriteMode::AppendSkipExisting;
        let mut project_b = project_a.clone();
        project_b.reference_sample_list = Some(IdListProvenance::new("/ref-b.txt", 7));

        let json_a = serde_json::to_value(project_payload(&project_a, 2, None)).unwrap();
        let json_b = serde_json::to_value(project_payload(&project_b, 2, None)).unwrap();
        assert_ne!(json_a, json_b);
        assert_eq!(json_a["inputs"]["sample_list_path"], "/query-a.txt");
        assert_eq!(json_a["inputs"]["sample_list_count"], 1);
        assert_eq!(json_a["inputs"]["reference_sample_list_path"], "/ref-a.txt");
        assert_eq!(json_a["inputs"]["reference_sample_list_count"], 4);
        assert_eq!(json_b["inputs"]["reference_sample_list_count"], 7);
        assert_eq!(json_a["parameters"]["write_mode"], "append-skip-existing");
        let rendered = serde_json::to_string(&json_a).unwrap();
        assert!(
            !rendered.contains("hidden-query") && !rendered.contains("hidden-ref"),
            "query and reference id lists must stay off the sidecar, got: {rendered}"
        );

        let mut grm_a = crate::GrmConfig::with_required_paths("/g.roar", "/out");
        grm_a.sample_ids = Some(vec!["hidden-sample".to_string()]);
        grm_a.sample_list = Some(IdListProvenance::new("/samples-a.txt", 3));
        grm_a.chromosomes = vec!["chr21".to_string()];
        grm_a.variant_list = Some(variant_list_file("/vars-a.txt", &["hidden-variant", "v2"]));
        grm_a.write_mode = WriteMode::Overwrite;
        let mut grm_b = grm_a.clone();
        grm_b.variant_list = Some(variant_list_file("/vars-b.txt", &["hidden-variant", "v3"]));

        let grm_json_a = serde_json::to_value(grm_payload(&grm_a, 2, None)).unwrap();
        let grm_json_b = serde_json::to_value(grm_payload(&grm_b, 2, None)).unwrap();
        assert_ne!(grm_json_a, grm_json_b);
        assert_eq!(grm_json_a["inputs"]["sample_list_count"], 3);
        assert_eq!(grm_json_a["inputs"]["chromosomes"][0], "chr21");
        assert_eq!(grm_json_a["inputs"]["variant_list_path"], "/vars-a.txt");
        assert_eq!(grm_json_a["inputs"]["variant_list_count"], 2);
        assert_eq!(grm_json_a["parameters"]["write_mode"], "overwrite");
        let grm_rendered = serde_json::to_string(&grm_json_a).unwrap();
        assert!(
            !grm_rendered.contains("hidden-sample") && !grm_rendered.contains("hidden-variant"),
            "GRM id lists must stay off the sidecar, got: {grm_rendered}"
        );
    }
}

#[cfg(test)]
mod schema_tests {
    //! Written sidecars must match the published OpenAPI schemas and the
    //! golden fixtures the Python readers load.

    use std::error::Error;
    use std::sync::Arc;

    use super::*;
    use crate::config::IdListProvenance;
    use empiroar_run_metadata_conformance::{assert_conforms, validator};
    use empiroar_runtime::run_metadata::{
        read_run_metadata, RunAnnotations, RunId, RunReport, RunSession,
    };
    use empiroar_storage::{InMemoryStorageBackend, StorageBackend, WriteMode};

    const ROOT: &str = "memory://out";
    const PCA_SCHEMA: &str = include_str!("../../empiroar/schemas/pca_run_metadata.schema.json");
    const PROJECT_SCHEMA: &str =
        include_str!("../../empiroar/schemas/pca_project_run_metadata.schema.json");
    const GRM_SCHEMA: &str = include_str!("../../empiroar/schemas/grm_run_metadata.schema.json");

    fn schema_report(kind: RunKind) -> empiroar_runtime::parameter_report::ParameterReport {
        use crate::parameter_report::{GrmInvocation, PcaInvocation, PcaProjectInvocation};
        if kind == PCA_RUN {
            PcaInvocation::from_config(crate::PcaConfig::with_required_paths("g.roar", ROOT))
                .parameter_report()
                .expect("pca report")
        } else if kind == PCA_PROJECT_RUN {
            PcaProjectInvocation::from_config(crate::ProjectionConfig::with_required_paths(
                "query.roar",
                "loadings",
                ROOT,
            ))
            .parameter_report()
            .expect("project report")
        } else {
            GrmInvocation::from_config(crate::GrmConfig::with_required_paths("g.roar", ROOT))
                .parameter_report()
                .expect("grm report")
        }
    }

    /// Terminal document for `run_id`. `failed` routes `payload` through the
    /// work-error path, as a run that failed after id assignment would.
    fn written<P: Serialize + 'static>(
        storage: &Arc<dyn StorageBackend>,
        kind: RunKind,
        run_id: &str,
        payload: P,
        failed: bool,
    ) -> serde_json::Value {
        let annotations = RunAnnotations {
            run_id: Some(RunId::parse(run_id).unwrap()),
            description: Some("desc".into()),
            tags: vec!["cohort".into(), "wave-1".into()],
        };
        let session = RunSession::start(
            storage.clone(),
            kind,
            annotations,
            ROOT,
            WriteMode::ErrorIfExists,
        )
        .unwrap()
        .with_parameter_report(schema_report(kind));
        if failed {
            let result: Result<(), Box<dyn Error>> =
                session.run(|_| Err("input missing".into()), move || payload);
            result.unwrap_err();
        } else {
            session
                .run(
                    |_| Ok::<_, Box<dyn Error>>(((), RunReport::ok(payload))),
                    || unreachable!("work succeeded"),
                )
                .unwrap();
        }
        read_run_metadata(storage.as_ref(), ROOT, kind, run_id).unwrap()
    }

    #[test]
    fn written_pca_project_and_grm_envelopes_match_openapi_schemas() {
        let storage: Arc<dyn StorageBackend> = Arc::new(InMemoryStorageBackend::new());
        let pca = crate::PcaConfig::with_required_paths("g.roar", ROOT);
        let project = crate::ProjectionConfig::with_required_paths("query.roar", "loadings", ROOT);
        let grm = crate::GrmConfig::with_required_paths("g.roar", ROOT);
        let cases = [
            (
                PCA_SCHEMA,
                written(
                    &storage,
                    PCA_RUN,
                    "schema-pca",
                    pca_payload(&pca, 2, None),
                    true,
                ),
                "failed",
            ),
            (
                PROJECT_SCHEMA,
                written(
                    &storage,
                    PCA_PROJECT_RUN,
                    "schema-project",
                    project_payload(&project, 2, None),
                    false,
                ),
                "ok",
            ),
            (
                GRM_SCHEMA,
                written(
                    &storage,
                    GRM_RUN,
                    "schema-grm",
                    grm_payload(&grm, 2, None),
                    false,
                ),
                "ok",
            ),
        ];
        for (schema_text, doc, status) in cases {
            assert_eq!(doc["metadata_schema_version"], 3);
            assert!(
                doc.get("parameter_resolution")
                    .and_then(|value| value.as_array())
                    .is_some_and(|entries| !entries.is_empty()),
                "v3 sidecar must carry parameter_resolution"
            );
            assert_eq!(doc["status"], status);
            assert!(doc["analysis_specific"].get("summary").is_none());
            assert_conforms(&validator(schema_text), status, &doc);
        }
    }

    #[test]
    fn pca_golden_sidecars() {
        let mut pca = crate::PcaConfig::with_required_paths("/data/cohort.roar", "/results/pca");
        pca.sample_ids = Some(vec!["must-not-appear".to_string()]);
        pca.sample_list = Some(IdListProvenance::new("/data/unrelated.txt", 2));
        pca.chromosomes = vec!["chr1".to_string(), "chr2".to_string()];
        pca.variant_list = Some(pruned_list());
        pca.q_iterations = Some(3);
        pca.gram_free = Some(false);
        pca.write_mode = WriteMode::Overwrite;
        let result = crate::PcaResult {
            eigenvalues: ndarray::Array1::from(vec![1.0, 0.5]),
            scores: ndarray::Array2::from_shape_vec((2, 2), vec![0.1, 0.2, 0.3, 0.4]).unwrap(),
            loadings: None,
            sample_ids: vec!["s0".to_string(), "s1".to_string()],
            variant_ids: None,
            loadings_af: None,
            n_variants_used: 8,
        };
        let completed = write_completed(
            PCA_RUN,
            PCA_SCHEMA,
            "pca-completed",
            RunReport::ok(pca_payload(&pca, 2, Some(&result))),
        );
        let failed = write_failed(
            PCA_RUN,
            PCA_SCHEMA,
            "pca-failed",
            pca_payload(&pca, 2, None),
        );
        assert_eq!(completed["analysis_specific"]["summary"]["n_samples"], 2);
        assert!(failed["analysis_specific"].get("summary").is_none());
        assert!(!completed.to_string().contains("must-not-appear"));
        assert_eq!(completed["metadata_schema_version"], 3);
        assert!(completed["parameter_resolution"].as_array().unwrap().len() > 0);
    }

    #[test]
    fn pca_project_golden_sidecars() {
        let mut project = crate::ProjectionConfig::with_required_paths(
            "/data/query.roar",
            "/results/pca/loadings",
            "/results/pca-project",
        );
        project.reference_genetic_data_path = Some("/data/cohort.roar".to_string());
        project.sample_list = Some(IdListProvenance::new("/data/query.txt", 3));
        project.reference_sample_list = Some(IdListProvenance::new("/data/reference.txt", 6));
        project.write_mode = WriteMode::ErrorIfExists;
        let result = crate::ProjectionResult {
            scores: ndarray::Array2::zeros((2, 1)),
            sample_ids: vec!["q0".to_string(), "q1".to_string()],
            k: 1,
            n_variants_used: 4,
            n_reference_variants: 9,
        };
        let completed = write_completed(
            PCA_PROJECT_RUN,
            PROJECT_SCHEMA,
            "project-completed",
            RunReport::ok(project_payload(&project, 2, Some(&result))),
        );
        let failed = write_failed(
            PCA_PROJECT_RUN,
            PROJECT_SCHEMA,
            "project-failed",
            project_payload(&project, 2, None),
        );
        assert_eq!(completed["metadata_schema_version"], 3);
        assert_eq!(failed["status"], "failed");
        assert!(failed["parameter_resolution"].as_array().unwrap().len() > 0);
    }

    #[test]
    fn grm_golden_sidecars() {
        let mut grm = crate::GrmConfig::with_required_paths("/data/cohort.roar", "/results/grm");
        grm.sample_list = Some(IdListProvenance::new("/data/grm-samples.txt", 4));
        grm.chromosomes = vec!["chr22".to_string()];
        grm.variant_list = Some(grm_variant_list());
        grm.relatedness_cutoff = Some(0.05);
        grm.write_mode = WriteMode::AppendSkipExisting;
        let result = crate::GrmResult::Sparse(crate::SparseGrmResult {
            entries: vec![crate::grm::entities::SparseGrmEntry {
                i: 1,
                j: 0,
                value: 0.25,
            }],
            diagonal: vec![1.0, 1.0],
            sample_ids: vec!["g0".to_string(), "g1".to_string()],
            m_markers: 12,
            cutoff: 0.05,
        });
        let completed = write_completed(
            GRM_RUN,
            GRM_SCHEMA,
            "grm-completed",
            RunReport::ok(grm_payload(&grm, 2, Some(&result))),
        );
        let failed = write_failed(
            GRM_RUN,
            GRM_SCHEMA,
            "grm-failed",
            grm_payload(&grm, 2, None),
        );
        assert_eq!(completed["analysis_specific"]["summary"]["n_samples"], 2);
        assert_eq!(completed["metadata_schema_version"], 3);
        assert!(failed["parameter_resolution"].as_array().unwrap().len() > 0);
    }

    /// A five-id `--variants` file.
    fn pruned_list() -> Arc<ResolvedVariantList> {
        variant_list_file(
            "/data/pruned.txt",
            &[
                "chr1:1:A:G",
                "chr1:9:C:T",
                "chr2:4:G:A",
                "chr2:7:T:C",
                "chr2:8:A:C",
            ],
        )
    }

    /// One partition of an `ld-prune` root that two runs wrote: `prune-b`
    /// resumed `prune-a` with `chr22`.
    fn grm_variant_list() -> Arc<ResolvedVariantList> {
        let envelope = |run_id: &str, created_at: &str, chrom: &str| {
            serde_json::json!({
                "analysis_type": "ld-prune",
                "run_id": run_id,
                "created_at": created_at,
                "status": "ok",
                "analysis_specific": {
                    "sample_sets": [{
                        "sample_set_id": "EUR",
                        "per_chromosome": [[chrom, {
                            "prune_in_path": format!("sample_set_id=EUR/chrom={chrom}/prune.in"),
                        }]],
                    }],
                },
            })
            .to_string()
        };
        resolve_in_memory(
            "/data/prune/sample_set_id=EUR",
            &[
                (
                    "/data/prune/metadata/ld_prune_run__prune-a.jsonl",
                    envelope("prune-a", "2026-01-01T00:00:00Z", "chr21"),
                ),
                (
                    "/data/prune/metadata/ld_prune_run__prune-b.jsonl",
                    envelope("prune-b", "2026-01-02T00:00:00Z", "chr22"),
                ),
                (
                    "/data/prune/sample_set_id=EUR/chrom=chr21/prune.in",
                    "chr21:5:A:G\nchr21:9:C:T\n".to_string(),
                ),
                (
                    "/data/prune/sample_set_id=EUR/chrom=chr22/prune.in",
                    "chr22:3:G:A\n".to_string(),
                ),
            ],
        )
    }

    #[test]
    fn prune_partition_sidecar_records_its_source() {
        let mut grm = crate::GrmConfig::with_required_paths("/data/cohort.roar", "/results/grm");
        grm.variant_list = Some(grm_variant_list());
        let completed = write_completed(
            GRM_RUN,
            GRM_SCHEMA,
            "grm-prune-partition",
            RunReport::ok(grm_payload(&grm, 2, None)),
        );
        let inputs = &completed["analysis_specific"]["inputs"];
        assert_eq!(inputs["variant_list_path"], "/data/prune/sample_set_id=EUR");
        assert_eq!(inputs["variant_list_count"], 3);
        assert_eq!(
            inputs["variant_list_sources"],
            serde_json::json!([{
                "kind": "prune_partition",
                "path": "/data/prune/sample_set_id=EUR",
                "partition_sample_set_id": "EUR",
                "owner_run_ids": ["prune-a", "prune-b"],
                "resolved_file_count": 2,
                "id_count": 3,
                "id_digest": grm.variant_list.as_ref().unwrap().provenance().id_digest,
            }])
        );
    }

    #[test]
    fn a_sidecar_without_variant_list_sources_still_validates() {
        let mut pca = crate::PcaConfig::with_required_paths("/data/cohort.roar", "/results/pca");
        pca.variant_list = Some(pruned_list());
        let mut doc = write_completed(
            PCA_RUN,
            PCA_SCHEMA,
            "pca-pre-sources",
            RunReport::ok(pca_payload(&pca, 2, None)),
        );
        let inputs = doc["analysis_specific"]["inputs"]
            .as_object_mut()
            .expect("inputs");
        assert!(inputs.remove("variant_list_sources").is_some());
        assert_conforms(&validator(PCA_SCHEMA), "pre-sources pca", &doc);

        doc["analysis_specific"]["inputs"]["variant_list_sources"] =
            serde_json::json!([{ "kind": "glob", "path": "/data/pruned.txt" }]);
        assert!(
            !empiroar_run_metadata_conformance::schema_errors(&validator(PCA_SCHEMA), &doc)
                .is_empty(),
            "an entry outside the envelope def must not validate"
        );
    }

    fn pinned_golden(
        dir: &'static str,
        kind: RunKind,
        schema: &str,
        report: empiroar_runtime::parameter_report::ParameterReport,
    ) -> empiroar_run_metadata_conformance::Golden {
        empiroar_run_metadata_conformance::Golden::new(dir, kind, schema)
            .with_parameter_report(report)
    }

    /// The Python reader loads these documents. They are the same payloads the
    /// in-memory schema tests write, plus the report that payload's config
    /// produces. `num_threads` is the value already stored in the payload.
    #[test]
    fn pinned_pca_grm_sidecars_carry_the_config_report() {
        use crate::parameter_report::{GrmInvocation, PcaInvocation, PcaProjectInvocation};
        use empiroar_runtime::run_metadata::RunReport;

        let mut pca = crate::PcaConfig::with_required_paths("/data/cohort.roar", "/results/pca");
        pca.sample_list = Some(IdListProvenance::new("/data/unrelated.txt", 2));
        pca.chromosomes = vec!["chr1".to_string(), "chr2".to_string()];
        pca.variant_list = Some(pruned_list());
        pca.q_iterations = Some(3);
        pca.gram_free = Some(false);
        pca.write_mode = WriteMode::Overwrite;
        let pca_result = crate::PcaResult {
            eigenvalues: ndarray::Array1::from(vec![1.0, 0.5]),
            scores: ndarray::Array2::from_shape_vec((2, 2), vec![0.1, 0.2, 0.3, 0.4]).unwrap(),
            loadings: None,
            sample_ids: vec!["s0".to_string(), "s1".to_string()],
            variant_ids: None,
            loadings_af: None,
            n_variants_used: 8,
        };
        let pca_golden = pinned_golden(
            "pca",
            PCA_RUN,
            PCA_SCHEMA,
            PcaInvocation::from_config(pca.clone())
                .parameter_report_with_threads(2)
                .expect("pca report"),
        );
        pca_golden.completed(RunReport::ok(pca_payload(&pca, 2, Some(&pca_result))));
        pca_golden.failed(|| pca_payload(&pca, 2, None));

        let mut project = crate::ProjectionConfig::with_required_paths(
            "/data/query.roar",
            "/results/pca/loadings",
            "/results/pca-project",
        );
        project.reference_genetic_data_path = Some("/data/cohort.roar".to_string());
        project.sample_list = Some(IdListProvenance::new("/data/query.txt", 3));
        project.reference_sample_list = Some(IdListProvenance::new("/data/reference.txt", 6));
        project.write_mode = WriteMode::ErrorIfExists;
        let project_result = crate::ProjectionResult {
            scores: ndarray::Array2::zeros((2, 1)),
            sample_ids: vec!["q0".to_string(), "q1".to_string()],
            k: 1,
            n_variants_used: 4,
            n_reference_variants: 9,
        };
        let project_golden = pinned_golden(
            "pca-project",
            PCA_PROJECT_RUN,
            PROJECT_SCHEMA,
            PcaProjectInvocation::from_config(project.clone())
                .parameter_report_with_threads(2)
                .expect("project report"),
        );
        project_golden.completed(RunReport::ok(project_payload(
            &project,
            2,
            Some(&project_result),
        )));
        project_golden.failed(|| project_payload(&project, 2, None));

        let mut grm = crate::GrmConfig::with_required_paths("/data/cohort.roar", "/results/grm");
        grm.sample_list = Some(IdListProvenance::new("/data/grm-samples.txt", 4));
        grm.chromosomes = vec!["chr22".to_string()];
        grm.variant_list = Some(grm_variant_list());
        grm.relatedness_cutoff = Some(0.05);
        grm.write_mode = WriteMode::AppendSkipExisting;
        let grm_result = crate::GrmResult::Sparse(crate::grm::entities::SparseGrmResult {
            entries: vec![crate::grm::entities::SparseGrmEntry {
                i: 1,
                j: 0,
                value: 0.25,
            }],
            diagonal: vec![1.0, 1.0],
            sample_ids: vec!["g0".to_string(), "g1".to_string()],
            m_markers: 12,
            cutoff: 0.05,
        });
        let grm_golden = pinned_golden(
            "grm",
            GRM_RUN,
            GRM_SCHEMA,
            GrmInvocation::from_config(grm.clone())
                .parameter_report_with_threads(2)
                .expect("grm report"),
        );
        grm_golden.completed(RunReport::ok(grm_payload(&grm, 2, Some(&grm_result))));
        grm_golden.failed(|| grm_payload(&grm, 2, None));
    }

    /// Write one completed v3 sidecar and check it against the published schema.
    fn write_completed<P: Serialize + 'static>(
        kind: RunKind,
        schema: &str,
        run_id: &str,
        report: RunReport<P>,
    ) -> serde_json::Value {
        let storage: Arc<dyn StorageBackend> = Arc::new(InMemoryStorageBackend::new());
        let annotations = RunAnnotations {
            run_id: Some(RunId::parse(run_id).unwrap()),
            description: Some("desc".into()),
            tags: vec!["cohort".into()],
        };
        let session = RunSession::start(
            storage.clone(),
            kind,
            annotations,
            ROOT,
            WriteMode::ErrorIfExists,
        )
        .unwrap()
        .with_parameter_report(schema_report(kind));
        session
            .run(
                |_| Ok::<_, Box<dyn Error>>(((), report)),
                || unreachable!("work succeeded"),
            )
            .unwrap();
        let doc = read_run_metadata(storage.as_ref(), ROOT, kind, run_id).unwrap();
        assert_conforms(&validator(schema), run_id, &doc);
        doc
    }

    fn write_failed<P: Serialize + 'static>(
        kind: RunKind,
        schema: &str,
        run_id: &str,
        payload: P,
    ) -> serde_json::Value {
        let storage: Arc<dyn StorageBackend> = Arc::new(InMemoryStorageBackend::new());
        let doc = written(&storage, kind, run_id, payload, true);
        assert_conforms(&validator(schema), run_id, &doc);
        doc
    }
}
