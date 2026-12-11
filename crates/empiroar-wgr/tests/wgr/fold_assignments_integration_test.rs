//! Integration tests for the WGR fold-assignment emit/load workflow.
//!
//! These tests exercise the refactored `src/wgr/fold_io.rs` helpers together
//! with `DefaultWgrRunner::export_partitioned_loco_offsets`, using the
//! `InMemoryStorageBackend` so the `gs://` path shape is exercised without
//! touching a real object store.

use empiroar_genotype_io::genetic_entity_repo::{BlockMetadata, GenotypeRepository};
use empiroar_repos::covariate_repo::{CovariateRepository, CovariateValidationResult};
use empiroar_repos::phenotype_repo::PhenotypeRepository;
use empiroar_repos::sample_intersection::{GlobalSampleIntersection, InputSampleCounts};
use empiroar_storage::{InMemoryStorageBackend, LocalStorageBackend, WriteMode};
use empiroar_wgr::entities::*;
use empiroar_wgr::fold_io::{
    fold_assignments_rel_path, load_per_phenotype_fold_assignments, render_fold_assignments_tsv,
    write_fold_assignments_tsv, FOLD_ASSIGNMENTS_HEADER,
};
use empiroar_wgr::loco_generator::{PhenotypeFoldMetadata, PhenotypeValidSamples};
use empiroar_wgr::runner::DefaultWgrRunner;
use empiroar_wgr::traits::LocoExporter;
use ndarray::Array1;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tempfile::TempDir;

// ---------------------------------------------------------------------------
// Minimal mock repositories (sample_count = N_SAMPLES, covariates = PC1, PC2)
// ---------------------------------------------------------------------------

const N_SAMPLES: usize = 12;

fn sample_id(i: usize) -> String {
    format!("S{:03}", i)
}

struct MockGenotypeRepo;

impl GenotypeRepository for MockGenotypeRepo {
    fn plan_blocks(
        &self,
        _: &empiroar_genotype_io::genetic_entity_repo::BlockPlanRequest<'_>,
    ) -> empiroar_genotype_io::genetic_entity_repo::GenericResult<Vec<BlockMetadata>> {
        Ok(Vec::new())
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn get_by_variant_id(
        &self,
        _: &str,
    ) -> Result<Option<empiroar_core::genetic_utils::ETXRoaringGenotype>, Box<dyn std::error::Error>>
    {
        Ok(None)
    }
    fn get_by_variant_ids(
        &self,
        _: &[String],
    ) -> Result<
        Box<
            dyn Iterator<
                    Item = Result<
                        Vec<empiroar_core::genetic_utils::ETXRoaringGenotype>,
                        Box<dyn std::error::Error>,
                    >,
                > + '_,
        >,
        Box<dyn std::error::Error>,
    > {
        Ok(Box::new(std::iter::empty()))
    }
    fn stream_by_position(
        &self,
        _: &str,
        _: u64,
        _: u64,
    ) -> Result<
        Box<
            dyn Iterator<
                    Item = Result<
                        Vec<empiroar_core::genetic_utils::ETXRoaringGenotype>,
                        Box<dyn std::error::Error>,
                    >,
                > + '_,
        >,
        Box<dyn std::error::Error>,
    > {
        Ok(Box::new(std::iter::empty()))
    }
    fn stream_variants(
        &self,
        _: usize,
        _: Option<&[String]>,
    ) -> Result<
        Box<
            dyn Iterator<
                    Item = Result<
                        Vec<empiroar_core::genetic_utils::ETXRoaringGenotype>,
                        Box<dyn std::error::Error>,
                    >,
                > + '_,
        >,
        Box<dyn std::error::Error>,
    > {
        Ok(Box::new(std::iter::empty()))
    }
}

struct MockPhenotypeRepo;
impl PhenotypeRepository for MockPhenotypeRepo {
    fn get_binary_phenotypes(
        &self,
    ) -> Result<Vec<empiroar_core::phenotype::PhenotypeBitmap>, Box<dyn std::error::Error>> {
        Ok(vec![])
    }
    fn get_binary_phenotypes_by_ids(
        &self,
        _: &[String],
    ) -> Result<Vec<empiroar_core::phenotype::PhenotypeBitmap>, Box<dyn std::error::Error>> {
        Ok(vec![])
    }
    fn get_binary_non_null_sample_ids(
        &self,
        _: &[String],
    ) -> Result<Vec<String>, Box<dyn std::error::Error>> {
        Ok(vec![])
    }
    fn get_original_sample_ids(&self) -> &[String] {
        &[]
    }
}

struct MockCovariateRepo;
impl CovariateRepository for MockCovariateRepo {
    fn get_covariates(&self) -> Result<polars::prelude::DataFrame, Box<dyn std::error::Error>> {
        use polars::prelude::*;
        let ids: Vec<String> = (0..N_SAMPLES).map(sample_id).collect();
        let pc1 = Series::new("PC1".into(), vec![1.0f64; N_SAMPLES]);
        let pc2 = Series::new("PC2".into(), vec![2.0f64; N_SAMPLES]);
        let eid = Series::new("eid".into(), ids);
        Ok(DataFrame::new_infer_height(vec![
            eid.into(),
            pc1.into(),
            pc2.into(),
        ])?)
    }
    fn get_aligned_covariates(
        &self,
        sample_ids: &[String],
    ) -> Result<polars::prelude::DataFrame, Box<dyn std::error::Error>> {
        use polars::prelude::*;
        let n = sample_ids.len();
        let pc1 = Series::new("PC1".into(), vec![1.0f64; n]);
        let pc2 = Series::new("PC2".into(), vec![2.0f64; n]);
        let eid = Series::new("eid".into(), sample_ids.to_vec());
        Ok(DataFrame::new_infer_height(vec![
            eid.into(),
            pc1.into(),
            pc2.into(),
        ])?)
    }
    fn get_original_sample_ids(&self) -> &[String] {
        &[]
    }
    fn get_available_sample_ids(&self) -> Result<Vec<String>, Box<dyn std::error::Error>> {
        Ok((0..N_SAMPLES).map(sample_id).collect())
    }
    fn validate_covariates(&self) -> Result<CovariateValidationResult, Box<dyn std::error::Error>> {
        Ok(CovariateValidationResult {
            found: vec!["PC1".to_string(), "PC2".to_string()],
            missing: Vec::new(),
        })
    }
    fn sample_id_column(&self) -> &str {
        "eid"
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn make_runner() -> DefaultWgrRunner {
    let sample_ids: Vec<String> = (0..N_SAMPLES).map(sample_id).collect();
    DefaultWgrRunner::new().with_repositories(
        Arc::new(MockGenotypeRepo),
        Arc::new(MockPhenotypeRepo),
        Arc::new(MockCovariateRepo),
        sample_ids,
    )
}

fn make_config(sample_set_id: &str, write_mode: WriteMode, emit: bool) -> WgrConfig {
    WgrConfig {
        sample_set_id: sample_set_id.to_string(),
        write_mode,
        emit_fold_assignments: emit,
        cv_folds: 3,
        variants_per_block: 500,
        num_threads: 2,
        ..WgrConfig::default()
    }
}

fn make_timing_with_folds(folds: HashMap<String, Vec<Vec<String>>>) -> WgrTiming {
    WgrTiming {
        total_time_seconds: 1.0,
        loco_time_seconds: 0.0,
        data_loading_time_seconds: 0.0,
        duration_level_0_seconds: 0.0,
        duration_level_1_seconds: 0.0,
        level0_block_duration_seconds_min: 0.0,
        level0_block_duration_seconds_max: 0.0,
        level0_block_duration_seconds_avg: 0.0,
        per_phenotype_cpu_time_level0_seconds: HashMap::new(),
        per_phenotype_cpu_time_gram_matrix_seconds: HashMap::new(),
        per_phenotype_cpu_time_preprocess_seconds: HashMap::new(),
        per_phenotype_level1_seconds: HashMap::new(),
        shared_preprocess_time_seconds: 0.0,
        shared_gram_time_seconds: 0.0,
        n_blocks: 0,
        per_phenotype_fold_info: HashMap::new(),
        per_phenotype_fold_sample_ids: folds,
    }
}

fn make_export_context() -> WgrExportContext {
    WgrExportContext {
        global_sample_intersection: GlobalSampleIntersection {
            before_intersection: InputSampleCounts {
                genotype: N_SAMPLES,
                covariate: N_SAMPLES,
            },
            per_phenotype: Vec::new(),
            intersected_count: N_SAMPLES,
        },
        sample_set_phenotype_counts: Vec::new(),
        genotype_file_sample_count: N_SAMPLES,
        per_phenotype_counts: HashMap::new(),
        covariate_missingness: None,
    }
}

fn make_loco_offsets(phenotype: &str) -> LocoOffsets {
    let mut predictions = HashMap::new();
    let mut chr = HashMap::new();
    chr.insert(
        "chr1".to_string(),
        Array1::from_vec(vec![0.0f64; N_SAMPLES]),
    );
    predictions.insert(phenotype.to_string(), chr);
    LocoOffsets::new(predictions, HashSet::new())
}

/// Build per-phenotype fold sample IDs covering all 12 master samples.
/// P1: [0..4][4..8][8..12] — balanced folds.
/// P2: drops S004 + S009, three folds with slightly different populations.
fn representative_fold_map() -> HashMap<String, Vec<Vec<String>>> {
    let ids: Vec<String> = (0..N_SAMPLES).map(sample_id).collect();
    let p1 = vec![ids[0..4].to_vec(), ids[4..8].to_vec(), ids[8..12].to_vec()];
    let p2 = vec![
        vec![ids[0].clone(), ids[1].clone(), ids[2].clone()],
        vec![ids[3].clone(), ids[5].clone(), ids[6].clone()],
        vec![
            ids[7].clone(),
            ids[8].clone(),
            ids[10].clone(),
            ids[11].clone(),
        ],
    ];
    HashMap::from([("P1".to_string(), p1), ("P2".to_string(), p2)])
}

// ---------------------------------------------------------------------------
// 4a. Runner-level export via InMemoryStorageBackend under gs:// root
// ---------------------------------------------------------------------------

#[test]
fn test_export_writes_fold_assignments_tsv_to_gcs_style_backend() {
    let runner = make_runner();
    let folds = representative_fold_map();
    let timing = make_timing_with_folds(folds.clone());
    let config = make_config("pop1", WriteMode::Overwrite, true);
    let loco_offsets = make_loco_offsets("P1");

    let backend = InMemoryStorageBackend::new();
    let root = "gs://test-bucket/out";

    let record = runner
        .export_partitioned_loco_offsets(
            &loco_offsets,
            "pop1",
            root,
            &config,
            &timing,
            &backend,
            &[],
            &std::collections::HashMap::new(),
            &make_export_context(),
        )
        .expect("export should succeed against in-memory gs:// backend");

    // Locate the emitted TSV. The rel_path is stable modulo run_id; filter
    // by the known prefix and suffix.
    let snapshot = backend.snapshot();
    let tsv_entry = snapshot
        .iter()
        .find(|(k, _)| {
            k.starts_with("gs://test-bucket/out/fold_assignments/fold_assignments__")
                && k.ends_with(".tsv")
        })
        .expect("fold assignments TSV should exist in backend");

    let tsv_bytes = &tsv_entry.1;
    let expected = render_fold_assignments_tsv(&folds);
    assert_eq!(
        std::str::from_utf8(tsv_bytes).unwrap(),
        expected,
        "emitted TSV bytes should equal render_fold_assignments_tsv"
    );
    assert!(
        tsv_bytes.starts_with(FOLD_ASSIGNMENTS_HEADER.as_bytes()),
        "TSV must begin with the canonical header"
    );

    // The cohort record should advertise the same rel_path.
    let rel_path_from_metadata = record
        .sample_set
        .fold_assignments_rel_path
        .as_deref()
        .expect("fold_assignments_rel_path should be recorded");

    let tsv_key = &tsv_entry.0;
    let expected_rel_suffix = tsv_key
        .strip_prefix("gs://test-bucket/out/")
        .expect("TSV key must live under root");
    assert_eq!(rel_path_from_metadata, expected_rel_suffix);
    assert!(rel_path_from_metadata.starts_with("fold_assignments/fold_assignments__"));
    assert!(rel_path_from_metadata.ends_with(".tsv"));
}

#[test]
fn test_export_skips_fold_tsv_when_map_empty() {
    let runner = make_runner();
    let timing = make_timing_with_folds(HashMap::new());
    let config = make_config("pop1", WriteMode::Overwrite, true);
    let loco_offsets = make_loco_offsets("P1");

    let backend = InMemoryStorageBackend::new();
    let root = "gs://test-bucket/out";

    runner
        .export_partitioned_loco_offsets(
            &loco_offsets,
            "pop1",
            root,
            &config,
            &timing,
            &backend,
            &[],
            &std::collections::HashMap::new(),
            &make_export_context(),
        )
        .expect("export should succeed");

    let tsv_present = backend.snapshot().into_iter().any(|(k, _)| {
        k.starts_with("gs://test-bucket/out/fold_assignments/") && k.ends_with(".tsv")
    });
    assert!(
        !tsv_present,
        "no fold assignments TSV should be written when per_phenotype_fold_sample_ids is empty"
    );
}

// ---------------------------------------------------------------------------
// 4b. Round-trip: emit -> parse -> from_loaded_fold_data
// ---------------------------------------------------------------------------

fn valid_samples_from_ids(
    all: &[String],
    retained: &[String],
) -> (Array1<f64>, PhenotypeValidSamples) {
    let mut values = vec![f64::NAN; all.len()];
    let retained_set: std::collections::HashSet<&str> =
        retained.iter().map(|s| s.as_str()).collect();
    for (i, id) in all.iter().enumerate() {
        if retained_set.contains(id.as_str()) {
            values[i] = 1.0;
        }
    }
    let arr = Array1::from_vec(values);
    let vs = PhenotypeValidSamples::from_phenotype(&arr);
    (arr, vs)
}

#[test]
fn test_round_trip_emit_load_reconstructs_fold_metadata() {
    let folds = representative_fold_map();
    let dir = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();
    let run_id = "unit_test_run";

    let rel = write_fold_assignments_tsv(
        &storage,
        dir.path().to_str().unwrap(),
        run_id,
        "all_samples",
        &folds,
    )
    .unwrap()
    .expect("fold map is non-empty");
    assert_eq!(rel, fold_assignments_rel_path(run_id, "all_samples"));

    let tsv_path = dir.path().join(&rel);
    let current_ids: Vec<String> = (0..N_SAMPLES).map(sample_id).collect();
    let loaded = load_per_phenotype_fold_assignments(tsv_path.to_str().unwrap(), &current_ids)
        .expect("parse should succeed");

    assert_eq!(loaded.phenotype_folds.len(), folds.len());

    for (phenotype_id, original_folds) in &folds {
        let retained_ids: Vec<String> = original_folds.iter().flatten().cloned().collect();
        let (_pheno_vec, vs) = valid_samples_from_ids(&current_ids, &retained_ids);
        let loaded_data = &loaded.phenotype_folds[phenotype_id];
        assert_eq!(
            loaded_data.cv_sizes,
            original_folds.iter().map(|f| f.len()).collect::<Vec<_>>()
        );

        let meta = PhenotypeFoldMetadata::from_loaded_fold_data(
            phenotype_id,
            &loaded_data.valid_indices_per_fold,
            &loaded_data.cv_sizes,
            &vs,
            N_SAMPLES,
        )
        .expect("loaded folds align with this run's valid mask");
        assert!(meta.direct_fold_grams);

        // Every original sample ID must land in the correct fold after
        // emit -> parse -> metadata reconstruction.
        for (fold_k, ids) in original_folds.iter().enumerate() {
            for sid in ids {
                let union_idx = current_ids
                    .iter()
                    .position(|x| x == sid)
                    .expect("master sample ids must contain every emitted id");
                assert_eq!(
                    meta.sample_to_fold[union_idx] as usize, fold_k,
                    "sample {} should land in fold {} for phenotype {}",
                    sid, fold_k, phenotype_id
                );
            }
        }

        // Samples retained by the phenotype that are not missing must be in
        // exactly one fold; samples missing from this phenotype map to u16::MAX.
        for (i, sid) in current_ids.iter().enumerate() {
            if retained_ids.contains(sid) {
                assert_ne!(meta.sample_to_fold[i], u16::MAX);
            } else {
                assert_eq!(meta.sample_to_fold[i], u16::MAX);
            }
        }
    }
}

#[test]
fn test_round_trip_hard_fails_when_samples_absent_from_current_intersection() {
    // Sample-set drift between emit and load is a silent corruption hazard: the
    // loader that drops missing IDs without warning would produce subtly
    // wrong per-phenotype validity masks downstream. The strict loader must
    // hard-fail instead so the operator notices the drift immediately.
    let folds = representative_fold_map();
    let dir = TempDir::new().unwrap();
    let storage = LocalStorageBackend::new();
    let rel = write_fold_assignments_tsv(
        &storage,
        dir.path().to_str().unwrap(),
        "rid",
        "all_samples",
        &folds,
    )
    .unwrap()
    .unwrap();
    let tsv_path = dir.path().join(&rel);

    let shrunken: Vec<String> = (1..N_SAMPLES).map(sample_id).collect();
    let err = load_per_phenotype_fold_assignments(tsv_path.to_str().unwrap(), &shrunken)
        .expect_err("dropping S000 from current intersection must hard-fail");
    let msg = format!("{}", err);
    assert!(
        msg.contains("sample set drifted"),
        "expected drift error, got: {}",
        msg
    );
    assert!(
        msg.contains("S000"),
        "expected dropped id example, got: {}",
        msg
    );
}
