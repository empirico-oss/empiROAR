//! WGR LOCO offsets against REGENIE step 1 on the missingness snapshot.
//!
//! The snapshot is `tests/loco_oracle/fixtures/missingness/`. REGENIE step 1
//! drops a sample whose phenotype is missing and writes no offset for it.
//! Empiroar's exporter does the same: a non-finite offset is omitted so the
//! row count matches an independent per-phenotype run. This test compares the
//! samples REGENIE kept and asserts that an omitted sample has no row.
//!
//! The comparison is REGENIE's default above 5,000 analyzed samples, which
//! is 5-fold CV. qt1 and bt1 are both above that line. A trait at or below
//! it is not compared: a binary step 1 would force leave-one-out, and the
//! quantitative default is not the procedure this test claims. The refresh
//! records `# CV folds : [5]` for both traits and refuses a LOOCV log.
//!
//! qt1 and bt1 both use the same affine gate: `|a| <= 1e-4`, `|b - 1| <= 0.001`,
//! residual `<= 0.01`. The two samples whose binary offsets pin a logistic
//! null stay in this comparison. GWAS excludes them. WGR does not.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use empiroar_storage::WriteMode;
use empiroar_variant_ops::VariantQcCliPolicy;
use empiroar_wgr::run::run_simple_wgr_loco_generation;
use empiroar_wgr::SimpleWgrConfig;
use polars::prelude::*;
use serde::Deserialize;
use tempfile::TempDir;

const B_TOLERANCE: f64 = 0.001;
const A_TOLERANCE: f64 = 1e-4;
const MAX_RESIDUAL: f64 = 0.01;
/// REGENIE's default above this analyzed count is 5-fold CV. At or below it
/// a binary step 1 forces leave-one-out. The comparison requires the default.
const REGENIE_FIVE_FOLD_FLOOR: usize = 5000;

#[derive(Debug, Deserialize)]
struct LocoFile {
    tool: String,
    tool_version: String,
    dosage_sha256: String,
    rows: Vec<LocoRow>,
    n_samples: usize,
    traits: Vec<String>,
    chromosomes: Vec<String>,
    omitted_missing_phenotype: BTreeMap<String, usize>,
    tolerance: LocoTolerance,
}

#[derive(Debug, Deserialize)]
struct LocoTolerance {
    affine_a_abs: f64,
    affine_b_abs: f64,
    max_residual: f64,
}

#[derive(Debug, Deserialize)]
struct LocoRow {
    phenotype_id: String,
    chrom: String,
    sample_id: String,
    loco_offset: f64,
}

#[derive(Debug, Deserialize)]
struct Planted {
    dosage_sha256: String,
    sample_ids: Vec<String>,
    covariate: Vec<f64>,
    traits: Vec<String>,
    phenotypes: BTreeMap<String, Vec<Option<f64>>>,
}

fn repo_root() -> PathBuf {
    let mut root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    root.pop();
    root.pop();
    root
}

fn load_json<T: for<'de> Deserialize<'de>>(name: &str) -> T {
    let path = repo_root()
        .join("tests/loco_oracle/fixtures/missingness")
        .join(name);
    let text = fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!(
            "{name} is absent at {}: {err}. A missing fixture is a failure, not a skip.",
            path.display()
        )
    });
    serde_json::from_str(&text).unwrap_or_else(|err| panic!("{name} must parse: {err}"))
}

fn affine(x: &[f64], y: &[f64]) -> (f64, f64, f64) {
    let n = x.len() as f64;
    let mean_x = x.iter().sum::<f64>() / n;
    let mean_y = y.iter().sum::<f64>() / n;
    let mut var_x = 0.0;
    let mut cov = 0.0;
    for (left, right) in x.iter().zip(y) {
        let dx = left - mean_x;
        var_x += dx * dx;
        cov += dx * (right - mean_y);
    }
    assert!(var_x > 0.0, "REGENIE offsets are constant");
    let b = cov / var_x;
    let a = mean_y - b * mean_x;
    let residual = x
        .iter()
        .zip(y)
        .map(|(left, right)| (right - (a + b * left)).abs())
        .fold(0.0, f64::max);
    (a, b, residual)
}

fn read_wgr(output: &Path) -> BTreeMap<(String, String, String), Option<f64>> {
    let mut found = BTreeMap::new();
    for entry in walkdir_parquet(output) {
        let rel = entry.strip_prefix(output).unwrap();
        let mut chrom = None;
        let mut phenotype = None;
        for part in rel.components() {
            let text = part.as_os_str().to_string_lossy();
            if let Some(id) = text.strip_prefix("chrom=") {
                chrom = Some(id.to_string());
            }
            if let Some(id) = text.strip_prefix("phenotype_id=") {
                phenotype = Some(id.to_string());
            }
        }
        let frame = ParquetReader::new(fs::File::open(&entry).unwrap())
            .finish()
            .unwrap();
        let ids = frame.column("sample_id").unwrap().str().unwrap();
        let offsets = frame.column("loco_offset").unwrap().f64().unwrap();
        for (id, offset) in ids.iter().zip(offsets.iter()) {
            found.insert(
                (
                    phenotype.clone().expect("phenotype"),
                    chrom.clone().expect("chrom"),
                    id.unwrap().to_string(),
                ),
                offset,
            );
        }
    }
    found
}

fn walkdir_parquet(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if !dir.exists() {
        return out;
    }
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.starts_with(dir.join("metadata")) {
            continue;
        }
        if path.is_dir() {
            out.extend(walkdir_parquet(&path));
        } else if path.extension().is_some_and(|ext| ext == "parquet") {
            out.push(path);
        }
    }
    out
}

fn wgr_config(
    roar: &Path,
    pheno: &Path,
    covar: &Path,
    output: &Path,
    batch: Option<usize>,
) -> SimpleWgrConfig {
    SimpleWgrConfig {
        genetic_data_path: roar.to_str().unwrap().to_string(),
        phenotype_data_path: pheno.to_str().unwrap().to_string(),
        covariate_data_path: covar.to_str().unwrap().to_string(),
        output_path: output.to_str().unwrap().to_string(),
        num_threads: 1,
        target_phenotypes: vec!["qt1".to_string(), "bt1".to_string()],
        chromosomes: vec!["chr1".to_string(), "chr2".to_string()],
        block_size: 10,
        prefetch_depth: 0,
        phenotype_batch_size: batch.map(|n| NonZeroUsize::new(n).unwrap()),
        enable_level0_caching: false,
        level0_cache_dir: None,
        force_recompute_level0: false,
        trait_type: None,
        sample_set_id: "all_samples".to_string(),
        sample_set_config: None,
        sample_sets: Vec::new(),
        variants: None,
        variant_qc: VariantQcCliPolicy::default(),
        covariate_list: Some(vec!["cov".to_string()]),
        allow_missing_covariates: false,
        write_mode: WriteMode::Overwrite,
        annotations: Default::default(),
        gram_strategy: empiroar_wgr::GramStrategy::default(),
        emit_fold_assignments: false,
        load_fold_assignments_path: None,
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
        sample_id_column: "person_id".to_string(),
        level0_schedule: empiroar_wgr::Level0Schedule::InMemory,
        quantitative_sample_floor: empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(
        ),
    }
}

#[test]
fn missingness_loco_offsets_match_regenie_on_analyzed_samples() {
    let loco: LocoFile = load_json("expected_loco.json");
    let planted: Planted = load_json("planted_cohort.json");
    assert_eq!(loco.tool, "regenie");
    assert!(loco.tool_version.contains("v4.1"));
    assert_eq!(loco.dosage_sha256, planted.dosage_sha256);
    assert_eq!(loco.tolerance.affine_a_abs, A_TOLERANCE);
    assert_eq!(loco.tolerance.affine_b_abs, B_TOLERANCE);
    assert_eq!(loco.tolerance.max_residual, MAX_RESIDUAL);
    assert_eq!(loco.n_samples, 25_000);
    assert!(loco.traits.contains(&"qt1".to_string()));
    assert!(loco.traits.contains(&"bt1".to_string()));
    for (trait_id, omitted) in &loco.omitted_missing_phenotype {
        assert!(*omitted > 0, "{trait_id} omitted no missing phenotype");
    }
    // qt1 and bt1 are the comparison. Both must sit in the regime where
    // REGENIE's default is 5-fold. qt2 is in the snapshot for the GWAS
    // width-2 slice and may sit below the line.
    for phenotype in ["qt1", "bt1"] {
        let omitted = loco.omitted_missing_phenotype[phenotype];
        let analyzed = loco.n_samples - omitted;
        assert!(
            analyzed > REGENIE_FIVE_FOLD_FLOOR,
            "{phenotype} analyzed N {analyzed} is not above {REGENIE_FIVE_FOLD_FLOOR}; REGENIE's default there is not 5-fold"
        );
    }

    let roar = repo_root().join("tests/loco_oracle/fixtures/missingness/cohort.roar");
    let regenie: BTreeMap<(String, String, String), f64> = loco
        .rows
        .iter()
        .map(|row| {
            (
                (
                    row.phenotype_id.clone(),
                    row.chrom.clone(),
                    row.sample_id.clone(),
                ),
                row.loco_offset,
            )
        })
        .collect();
    let kept: BTreeSet<(String, String)> = regenie
        .keys()
        .map(|(phenotype, _chrom, sample)| (phenotype.clone(), sample.clone()))
        .collect();

    for batch in [None, Some(1usize), Some(2usize)] {
        let work = TempDir::new().expect("temp dir");
        let pheno = work.path().join("pheno.parquet");
        let covar = work.path().join("covar.parquet");
        let mut columns = vec![Column::new("person_id".into(), planted.sample_ids.clone())];
        for trait_id in &planted.traits {
            columns.push(Column::new(
                trait_id.into(),
                planted.phenotypes[trait_id].clone(),
            ));
        }
        let mut frame = DataFrame::new(planted.sample_ids.len(), columns).unwrap();
        ParquetWriter::new(fs::File::create(&pheno).unwrap())
            .finish(&mut frame)
            .unwrap();
        let mut covar_frame = df! {
            "person_id" => planted.sample_ids.clone(),
            "cov" => planted.covariate.clone(),
        }
        .unwrap();
        ParquetWriter::new(fs::File::create(&covar).unwrap())
            .finish(&mut covar_frame)
            .unwrap();
        let output = work.path().join("wgr");
        run_simple_wgr_loco_generation(wgr_config(&roar, &pheno, &covar, &output, batch))
            .unwrap_or_else(|err| panic!("WGR batch {batch:?} failed: {err}"));
        let wgr = read_wgr(&output);

        // The run requests qt1 and bt1. qt2 and bt2 are in the snapshot so
        // the GWAS width-2 slice is a real slice; they are not this comparison.
        for phenotype in ["qt1".to_string(), "bt1".to_string()] {
            for chrom in &loco.chromosomes {
                let mut pairs = Vec::new();
                for sample in &planted.sample_ids {
                    let key = (phenotype.clone(), chrom.clone(), sample.clone());
                    let written = wgr.get(&key).copied();
                    if kept.contains(&(phenotype.clone(), sample.clone())) {
                        let regenie_value = regenie[&key];
                        let wgr_value = written.flatten().unwrap_or_else(|| {
                            panic!(
                                "WGR batch {batch:?} has no offset for {phenotype} {chrom} {sample}"
                            )
                        });
                        pairs.push((regenie_value, wgr_value));
                    } else {
                        // The exporter skips a non-finite offset so the file
                        // matches an independent per-phenotype run. A finite
                        // value here would be a filled-in miss.
                        assert!(
                            written.is_none(),
                            "WGR batch {batch:?} wrote an offset for omitted {phenotype} {chrom} {sample}: {written:?}"
                        );
                    }
                }
                let (a, b, residual) = affine(
                    &pairs.iter().map(|pair| pair.0).collect::<Vec<_>>(),
                    &pairs.iter().map(|pair| pair.1).collect::<Vec<_>>(),
                );
                eprintln!(
                    "{phenotype} {chrom} batch {batch:?} n={} a={a:.6} b={b:.6} residual={residual:.6}",
                    pairs.len()
                );
                assert!(
                    a.abs() <= A_TOLERANCE
                        && (b - 1.0).abs() <= B_TOLERANCE
                        && residual <= MAX_RESIDUAL,
                    "{phenotype} {chrom} batch {batch:?} a={a} b={b} residual={residual}"
                );
            }
        }
    }
}
