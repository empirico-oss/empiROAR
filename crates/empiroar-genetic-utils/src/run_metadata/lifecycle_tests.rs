//! Run lifecycle through the real `pca`, `pca-project`, and `grm` engines:
//! a repeated run id is refused before any work, overwrite replaces results
//! and sidecar together, and a failure after id assignment is recorded.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_runtime::run_metadata::{
    read_run_metadata, sidecar_path, RunAnnotations, RunId, RunKind, RunMetadataError, METADATA_DIR,
};
use empiroar_storage::{LocalStorageBackend, WriteMode};

use super::{GRM_RUN, PCA_PROJECT_RUN, PCA_RUN};
use crate::{pc_project, run_grm, run_pca, GrmConfig, PcaConfig, ProjectionConfig};

const N_SAMPLES: usize = 12;
const N_VARIANTS: usize = 24;

fn build_dataset(dir: &Path) -> String {
    let sample_ids: Vec<String> = (0..N_SAMPLES).map(|i| format!("S{i:02}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> = (0..N_VARIANTS)
        .map(|v| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 1000 + v));
            for s in 0..N_SAMPLES {
                match (s * 3 + v * 7) % 5 {
                    0 | 1 => {}
                    2 | 3 => {
                        g.hets.add(s as u32);
                    }
                    _ => {
                        g.encoded_homs.add(s as u32);
                    }
                }
            }
            g
        })
        .collect();
    let path = dir.join("dataset.roar").to_str().unwrap().to_string();
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(&path)
        .description("run lifecycle fixture")
        .rows_per_batch(8)
        .batches_per_file(1)
        .build()
        .expect("build dataset");
    path
}

fn annotations(run_id: &str) -> RunAnnotations {
    RunAnnotations {
        run_id: Some(RunId::parse(run_id).unwrap()),
        description: Some("lifecycle".to_string()),
        tags: vec!["cohort".to_string()],
    }
}

fn subset() -> Option<Vec<String>> {
    Some((0..8).map(|i| format!("S{i:02}")).collect())
}

/// Every result file under `root` except the sidecar directory, with bytes.
fn result_files(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn walk(dir: &Path, root: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path == root.join(METADATA_DIR) {
                continue;
            }
            if path.is_dir() {
                walk(&path, root, out);
            } else {
                let bytes = std::fs::read(&path).unwrap();
                out.insert(path.strip_prefix(root).unwrap().to_path_buf(), bytes);
            }
        }
    }
    let mut files = BTreeMap::new();
    walk(root, root, &mut files);
    assert!(
        !files.is_empty(),
        "no result files under {}",
        root.display()
    );
    files
}

fn sidecar_bytes(root: &Path, kind: RunKind, run_id: &str) -> Vec<u8> {
    let path = sidecar_path(
        &LocalStorageBackend::new(),
        root.to_str().unwrap(),
        kind,
        run_id,
    );
    std::fs::read(path).expect("sidecar exists")
}

fn sidecar(root: &Path, kind: RunKind, run_id: &str) -> serde_json::Value {
    read_run_metadata(
        &LocalStorageBackend::new(),
        root.to_str().unwrap(),
        kind,
        run_id,
    )
    .unwrap()
}

fn assert_refused_before_work(err: Box<dyn std::error::Error>) {
    assert!(
        matches!(
            err.downcast_ref::<RunMetadataError>(),
            Some(RunMetadataError::SidecarExists { .. })
        ),
        "expected the session to refuse the repeated run id, got: {err}"
    );
}

fn assert_failed_sidecar(root: &Path, kind: RunKind, run_id: &str) {
    let doc = sidecar(root, kind, run_id);
    assert_eq!(doc["metadata_schema_version"], 3);
    assert!(
        doc.get("parameter_resolution")
            .and_then(|value| value.as_array())
            .is_some_and(|entries| !entries.is_empty()),
        "failed sidecar must carry parameter_resolution"
    );
    assert_eq!(doc["status"], "failed");
    assert_eq!(doc["run_id"], run_id);
    assert_eq!(doc["description"], "lifecycle");
    assert_eq!(doc["tags"], serde_json::json!(["cohort"]));
    assert!(doc["analysis_specific"].get("summary").is_none());
}

fn pca_config(dataset: &str, out: &Path, k: usize) -> PcaConfig {
    let mut config = PcaConfig::with_required_paths(dataset, out.to_str().unwrap());
    config.k = k;
    config.block_size = 8;
    config.compute_loadings = true;
    config.annotations = annotations("pca-1");
    config
}

fn project_config(dataset: &str, loadings: &Path, out: &Path) -> ProjectionConfig {
    let mut config = ProjectionConfig::with_required_paths(
        dataset,
        loadings.to_str().unwrap(),
        out.to_str().unwrap(),
    );
    config.block_size = 8;
    config.annotations = annotations("project-1");
    config
}

fn grm_config(dataset: &str, out: &Path) -> GrmConfig {
    let mut config = GrmConfig::with_required_paths(dataset, out.to_str().unwrap());
    config.block_size = 8;
    config.min_maf = 0.0;
    config.num_screen_markers = N_VARIANTS;
    config.band_size = 8;
    config.annotations = annotations("grm-1");
    config
}

/// Reference PCA whose loadings feed the projection tests.
fn reference_loadings(tmp: &Path, dataset: &str) -> PathBuf {
    let out = tmp.join("reference");
    let mut config = pca_config(dataset, &out, 2);
    config.annotations = RunAnnotations::default();
    run_pca(config).expect("reference pca");
    out.join("loadings")
}

#[test]
fn pca_rerun_with_the_same_run_id_is_refused_before_results_change() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let out = tmp.path().join("pca");
    run_pca(pca_config(&dataset, &out, 2)).unwrap();
    let results = result_files(&out);
    let sidecar_before = sidecar_bytes(&out, PCA_RUN, "pca-1");

    assert_refused_before_work(run_pca(pca_config(&dataset, &out, 3)).unwrap_err());
    assert_eq!(result_files(&out), results);
    assert_eq!(sidecar_bytes(&out, PCA_RUN, "pca-1"), sidecar_before);
}

#[test]
fn pca_overwrite_replaces_results_and_sidecar_together() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let out = tmp.path().join("pca");
    run_pca(pca_config(&dataset, &out, 2)).unwrap();
    let results = result_files(&out);

    let mut rerun = pca_config(&dataset, &out, 3);
    rerun.write_mode = WriteMode::Overwrite;
    run_pca(rerun).unwrap();

    assert_ne!(result_files(&out), results);
    let doc = sidecar(&out, PCA_RUN, "pca-1");
    assert_eq!(doc["status"], "ok");
    assert_eq!(doc["analysis_specific"]["parameters"]["k"], 3);
    assert_eq!(doc["analysis_specific"]["summary"]["n_components"], 3);
}

#[test]
fn pca_missing_input_writes_a_failed_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("pca");
    let missing = tmp.path().join("missing.roar");
    run_pca(pca_config(missing.to_str().unwrap(), &out, 2)).unwrap_err();
    assert_failed_sidecar(&out, PCA_RUN, "pca-1");
}

#[test]
fn projection_rerun_with_the_same_run_id_is_refused_before_results_change() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let loadings = reference_loadings(tmp.path(), &dataset);
    let out = tmp.path().join("project");
    pc_project(project_config(&dataset, &loadings, &out)).unwrap();
    let results = result_files(&out);
    let sidecar_before = sidecar_bytes(&out, PCA_PROJECT_RUN, "project-1");

    assert_refused_before_work(pc_project(project_config(&dataset, &loadings, &out)).unwrap_err());
    assert_eq!(result_files(&out), results);
    assert_eq!(
        sidecar_bytes(&out, PCA_PROJECT_RUN, "project-1"),
        sidecar_before
    );
}

#[test]
fn projection_overwrite_replaces_results_and_sidecar_together() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let loadings = reference_loadings(tmp.path(), &dataset);
    let out = tmp.path().join("project");
    pc_project(project_config(&dataset, &loadings, &out)).unwrap();
    let results = result_files(&out);

    let mut rerun = project_config(&dataset, &loadings, &out);
    rerun.sample_ids = subset();
    rerun.write_mode = WriteMode::Overwrite;
    pc_project(rerun).unwrap();

    assert_ne!(result_files(&out), results);
    let doc = sidecar(&out, PCA_PROJECT_RUN, "project-1");
    assert_eq!(doc["status"], "ok");
    assert_eq!(
        doc["analysis_specific"]["parameters"]["write_mode"],
        "overwrite"
    );
    assert_eq!(doc["analysis_specific"]["summary"]["n_query_samples"], 8);
}

#[test]
fn projection_missing_loadings_writes_a_failed_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let out = tmp.path().join("project");
    let missing = tmp.path().join("missing_loadings");
    pc_project(project_config(&dataset, &missing, &out)).unwrap_err();
    assert_failed_sidecar(&out, PCA_PROJECT_RUN, "project-1");
}

#[test]
fn grm_rerun_with_the_same_run_id_is_refused_before_results_change() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let out = tmp.path().join("grm");
    run_grm(grm_config(&dataset, &out)).unwrap();
    let results = result_files(&out);
    let sidecar_before = sidecar_bytes(&out, GRM_RUN, "grm-1");

    assert_refused_before_work(run_grm(grm_config(&dataset, &out)).unwrap_err());
    assert_eq!(result_files(&out), results);
    assert_eq!(sidecar_bytes(&out, GRM_RUN, "grm-1"), sidecar_before);
}

#[test]
fn grm_overwrite_replaces_results_and_sidecar_together() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = build_dataset(tmp.path());
    let out = tmp.path().join("grm");
    run_grm(grm_config(&dataset, &out)).unwrap();
    let results = result_files(&out);

    let mut rerun = grm_config(&dataset, &out);
    rerun.sample_ids = subset();
    rerun.write_mode = WriteMode::Overwrite;
    run_grm(rerun).unwrap();

    assert_ne!(result_files(&out), results);
    let doc = sidecar(&out, GRM_RUN, "grm-1");
    assert_eq!(doc["status"], "ok");
    assert_eq!(doc["analysis_specific"]["summary"]["n_samples"], 8);
}

#[test]
fn grm_missing_input_writes_a_failed_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("grm");
    let missing = tmp.path().join("missing.roar");
    run_grm(grm_config(missing.to_str().unwrap(), &out)).unwrap_err();
    assert_failed_sidecar(&out, GRM_RUN, "grm-1");
}
