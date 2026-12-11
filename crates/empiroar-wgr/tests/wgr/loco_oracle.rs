//! REGENIE step-1 LOCO oracle for the 5,200-sample cohort.
//!
//! `tests/loco_oracle/fixtures/expected_loco.json` is observed output of
//! REGENIE v4.1 (`--step 1 --bsize 10`, quantitative and binary) on the
//! planted cohort. Refresh with `tests/loco_oracle/refresh_expected.py`.
//! This test reads that file and does not invoke REGENIE.
//!
//! The per-sample gate is `wgr ≈ a + b * regenie` with `|b - 1| <= 0.02`,
//! `|a| <= 0.01`, and max residual `<= 0.5`. Overlap equals analyzed N on both
//! traits. Pearson r is computed and printed. It is not the gate.
//!
//! The cohort is 5,200 samples so REGENIE binary step 1 stays on 5-fold CV.
//! Below 5,000 samples REGENIE forces leave-one-out and the binary slope is
//! not this comparison.
//!
//! The WGR vector is produced in this test by `run_simple_wgr_loco_generation`
//! at block size 10, on the checked-in ROAR at
//! `tests/loco_oracle/fixtures/cohort.roar`. Phenotypes come from
//! `fixtures/planted_cohort.json`. CI does not import `empiroar.simulation`
//! and does not re-plant. Refresh (`tests/loco_oracle/refresh_expected.py`)
//! is what re-plants; if the dosage hash changes, the ROAR and planted JSON
//! must be regenerated with the same planter and checked in together.
//! Rebuilding bitmaps here flips the seven reference-swapped sites. The vector
//! is not checked in. A missing fixture or a failed WGR run fails the test.
//! The per-sample gate is always enforced.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use empiroar_storage::WriteMode;
use empiroar_variant_ops::VariantQcCliPolicy;
use empiroar_wgr::run::run_simple_wgr_loco_generation;
use empiroar_wgr::SimpleWgrConfig;
use polars::prelude::*;
use serde::Deserialize;
use tempfile::TempDir;

/// Affine gate on `wgr ≈ a + b * regenie`. Measured 2026-10-05 on the
/// 5,200-sample cohort, where REGENIE stays on 5-fold CV: slopes 1.005, 1.000,
/// 1.001, and 1.000. The 200-sample binary slope of 0.33 was REGENIE's
/// leave-one-out switch below 5,000 samples, which this cohort does not hit.
const B_TOLERANCE: f64 = 0.02;
/// Shift gate: intercept near 0 on the affine fit.
const A_TOLERANCE: f64 = 0.01;
/// Max |wgr - (a + b * regenie)| after the affine fit. Measured max is 0.243
/// on binary chr2; the other three chromosomes are below 0.022.
const MAX_RESIDUAL: f64 = 0.5;

#[derive(Debug, Deserialize)]
struct Expected {
    tool: String,
    tool_version: String,
    command: Vec<String>,
    dosage_sha256: String,
    columns: Vec<String>,
    rows: Vec<LocoRow>,
    tolerance: Tolerance,
    n_samples: usize,
    chromosomes: Vec<String>,
    block_size: usize,
    traits: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Tolerance {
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
struct PlantedDump {
    dosage_sha256: String,
    sample_ids: Vec<String>,
    quantitative: Vec<f64>,
    /// JSON from the planter writes `0.0` / `1.0`, not integers.
    #[serde(deserialize_with = "binary_cases")]
    binary: Vec<i32>,
    covariate: Vec<f64>,
}

fn binary_cases<'de, D>(deserializer: D) -> Result<Vec<i32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let values = Vec::<f64>::deserialize(deserializer)?;
    values
        .into_iter()
        .map(|value| {
            if value == 0.0 || value == 1.0 {
                Ok(value as i32)
            } else {
                Err(serde::de::Error::custom(format!(
                    "binary phenotype {value} is not 0 or 1"
                )))
            }
        })
        .collect()
}

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/loco_oracle/fixtures/expected_loco.json")
}

fn load_expected() -> Expected {
    let path = fixture_path();
    let text = fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!(
            "expected_loco.json is absent at {}: {err}. Refresh with \
             tests/loco_oracle/refresh_expected.py. A missing file is a failure, not a skip.",
            path.display()
        )
    });
    serde_json::from_str(&text).expect("expected_loco.json must parse")
}

fn repo_root() -> PathBuf {
    let mut root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    root.pop();
    root.pop();
    root
}

fn assert_regenie_invariants(expected: &Expected) {
    assert_eq!(expected.tool, "regenie");
    assert!(
        expected.tool_version.contains("v4.1"),
        "tool_version {}",
        expected.tool_version
    );
    assert!(
        expected
            .command
            .windows(2)
            .any(|pair| pair == ["--bsize", "10"]),
        "command must pass --bsize 10, got {:?}",
        expected.command
    );
    assert_eq!(expected.block_size, 10);
    assert_eq!(expected.n_samples, 5200);
    assert_eq!(
        expected.chromosomes,
        vec!["chr1".to_string(), "chr2".to_string()]
    );
    assert_eq!(expected.traits, vec!["qt".to_string(), "bt".to_string()]);
    assert_eq!(expected.tolerance.affine_a_abs, A_TOLERANCE);
    assert_eq!(expected.tolerance.affine_b_abs, B_TOLERANCE);
    assert_eq!(expected.tolerance.max_residual, MAX_RESIDUAL);
    assert_eq!(expected.dosage_sha256.len(), 64);
    for column in ["phenotype_id", "chrom", "sample_id", "loco_offset"] {
        assert!(expected.columns.iter().any(|name| name == column));
    }
    assert_eq!(
        expected.rows.len(),
        expected.n_samples * expected.chromosomes.len() * expected.traits.len(),
        "REGENIE LOCO row count"
    );

    let mut seen = BTreeSet::new();
    let mut by_key: BTreeMap<(String, String), Vec<f64>> = BTreeMap::new();
    for row in &expected.rows {
        assert!(
            expected
                .traits
                .iter()
                .any(|trait_id| trait_id == &row.phenotype_id),
            "unexpected phenotype {}",
            row.phenotype_id
        );
        assert!(
            expected.chromosomes.iter().any(|chrom| chrom == &row.chrom),
            "unexpected chromosome {}",
            row.chrom
        );
        assert!(
            row.loco_offset.is_finite(),
            "{} {} {} offset is not finite",
            row.phenotype_id,
            row.chrom,
            row.sample_id
        );
        let inserted = seen.insert((
            row.phenotype_id.clone(),
            row.chrom.clone(),
            row.sample_id.clone(),
        ));
        assert!(inserted, "duplicate LOCO key");
        by_key
            .entry((row.phenotype_id.clone(), row.chrom.clone()))
            .or_default()
            .push(row.loco_offset);
    }
    for ((phenotype, chrom), values) in &by_key {
        assert_eq!(values.len(), expected.n_samples, "{phenotype} {chrom} N");
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let variance = values
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / values.len() as f64;
        assert!(
            variance > 1e-6,
            "{phenotype} {chrom} offsets are constant (variance {variance})"
        );
    }
}

type OffsetKey = (String, String, String);

fn regenie_offsets(expected: &Expected) -> BTreeMap<OffsetKey, f64> {
    expected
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
        .collect()
}

fn read_wgr_offsets(output: &Path) -> BTreeMap<OffsetKey, f64> {
    let mut files = Vec::new();
    collect_parquet(output, &mut files);
    assert!(
        !files.is_empty(),
        "no WGR offset parquet under {}",
        output.display()
    );
    let mut found = BTreeMap::new();
    for path in files {
        let rel = path.strip_prefix(output).unwrap();
        let mut chrom = None;
        for part in rel.components() {
            let text = part.as_os_str().to_string_lossy();
            if let Some(id) = text.strip_prefix("chrom=") {
                chrom = Some(id.to_string());
            }
        }
        let chrom = chrom.expect("chrom partition");
        let mut phenotype = None;
        for part in rel.components() {
            let text = part.as_os_str().to_string_lossy();
            if let Some(id) = text.strip_prefix("phenotype_id=") {
                phenotype = Some(id.to_string());
            }
        }
        let phenotype = phenotype.expect("phenotype_id partition");
        let frame = ParquetReader::new(fs::File::open(&path).unwrap())
            .finish()
            .unwrap();
        let ids = frame.column("sample_id").unwrap().str().unwrap();
        let offsets = frame.column("loco_offset").unwrap().f64().unwrap();
        for (id, offset) in ids.iter().zip(offsets.iter()) {
            found.insert(
                (phenotype.clone(), chrom.clone(), id.unwrap().to_string()),
                offset.unwrap(),
            );
        }
    }
    found
}

fn collect_parquet(dir: &Path, out: &mut Vec<PathBuf>) {
    if !dir.exists() {
        return;
    }
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.starts_with(dir.join("metadata")) {
            continue;
        }
        if path.is_dir() {
            collect_parquet(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "parquet") {
            out.push(path);
        }
    }
}

/// Ordinary least squares `y = a + b x`. Returns `(a, b, max |residual|, pearson r)`.
fn affine(x: &[f64], y: &[f64]) -> (f64, f64, f64, f64) {
    let n = x.len() as f64;
    let mean_x = x.iter().sum::<f64>() / n;
    let mean_y = y.iter().sum::<f64>() / n;
    let mut var_x = 0.0;
    let mut var_y = 0.0;
    let mut cov = 0.0;
    for (left, right) in x.iter().zip(y) {
        let dx = left - mean_x;
        let dy = right - mean_y;
        var_x += dx * dx;
        var_y += dy * dy;
        cov += dx * dy;
    }
    assert!(
        var_x > 0.0,
        "REGENIE offsets are constant; no slope is defined"
    );
    let b = cov / var_x;
    let a = mean_y - b * mean_x;
    let residual = x
        .iter()
        .zip(y)
        .map(|(left, right)| (right - (a + b * left)).abs())
        .fold(0.0, f64::max);
    let r = cov / var_x.sqrt() / var_y.sqrt();
    (a, b, residual, r)
}

struct AffineReport {
    phenotype: String,
    chrom: String,
    a: f64,
    b: f64,
    residual: f64,
    r: f64,
    mean_wgr: f64,
    mean_regenie: f64,
}

fn report_affine(
    phenotype: &str,
    chrom: &str,
    regenie: &[f64],
    wgr: &[f64],
    n_samples: usize,
) -> AffineReport {
    assert_eq!(regenie.len(), n_samples, "{phenotype} {chrom} overlap");
    assert_eq!(wgr.len(), n_samples, "{phenotype} {chrom} overlap");
    let (a, b, residual, r) = affine(regenie, wgr);
    let mean_wgr = wgr.iter().sum::<f64>() / wgr.len() as f64;
    let mean_regenie = regenie.iter().sum::<f64>() / regenie.len() as f64;
    eprintln!(
        "loco oracle: {phenotype} {chrom} a={a:.6} b={b:.6} max_residual={residual:.6} pearson_r={r:.6} mean_wgr={mean_wgr:.6} mean_regenie={mean_regenie:.6}"
    );
    AffineReport {
        phenotype: phenotype.to_string(),
        chrom: chrom.to_string(),
        a,
        b,
        residual,
        r,
        mean_wgr,
        mean_regenie,
    }
}

fn write_table(path: &Path, frame: &mut DataFrame) {
    let file = fs::File::create(path).unwrap();
    ParquetWriter::new(file).finish(frame).expect("parquet");
}

fn load_planted(expected_sha: &str, n_samples: usize) -> PlantedDump {
    let path = repo_root().join("tests/loco_oracle/fixtures/planted_cohort.json");
    let text = fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!(
            "planted_cohort.json is absent at {}: {err}. A missing fixture is a \
             failure, not a skip. Refresh with tests/loco_oracle/refresh_expected.py \
             and check the ROAR and planted JSON in together.",
            path.display()
        )
    });
    let planted: PlantedDump = serde_json::from_str(&text).expect("planted_cohort.json must parse");
    assert_eq!(
        planted.dosage_sha256, expected_sha,
        "planted_cohort.json dosage hash drifted from the snapshot"
    );
    assert_eq!(
        planted.sample_ids.len(),
        n_samples,
        "planted sample count does not match expected.n_samples"
    );
    assert_eq!(planted.quantitative.len(), n_samples);
    assert_eq!(planted.binary.len(), n_samples);
    assert_eq!(planted.covariate.len(), n_samples);
    planted
}

fn wgr_config(roar: &Path, pheno: &Path, covar: &Path, output: &Path) -> SimpleWgrConfig {
    SimpleWgrConfig {
        genetic_data_path: roar.to_str().unwrap().to_string(),
        phenotype_data_path: pheno.to_str().unwrap().to_string(),
        covariate_data_path: covar.to_str().unwrap().to_string(),
        output_path: output.to_str().unwrap().to_string(),
        num_threads: 1,
        target_phenotypes: vec!["qt".to_string(), "bt".to_string()],
        chromosomes: vec!["chr1".to_string(), "chr2".to_string()],
        block_size: 10,
        prefetch_depth: 0,
        phenotype_batch_size: None,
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

fn try_wgr(work: &Path, expected: &Expected) -> Result<BTreeMap<OffsetKey, f64>, String> {
    let planted = load_planted(&expected.dosage_sha256, expected.n_samples);
    let roar = repo_root().join("tests/loco_oracle/fixtures/cohort.roar");
    if !roar.is_dir() {
        return Err(format!(
            "checked-in ROAR is missing at {}. A missing fixture is a failure, not a skip. \
             Do not rebuild bitmaps here: encoded_allele_is_alt lives in the parquet.",
            roar.display()
        ));
    }
    let pheno = work.join("pheno.parquet");
    let covar = work.join("covar.parquet");
    let mut pheno_frame = df! {
        "person_id" => planted.sample_ids.clone(),
        "qt" => planted.quantitative.clone(),
        "bt" => planted.binary.clone(),
    }
    .unwrap();
    write_table(&pheno, &mut pheno_frame);
    let mut covar_frame = df! {
        "person_id" => planted.sample_ids.clone(),
        "cov" => planted.covariate.clone(),
    }
    .unwrap();
    write_table(&covar, &mut covar_frame);
    let output = work.join("wgr");
    run_simple_wgr_loco_generation(wgr_config(&roar, &pheno, &covar, &output))
        .map_err(|err| format!("run_simple_wgr_loco_generation failed: {err}"))?;
    Ok(read_wgr_offsets(&output))
}

#[test]
fn loco_offsets_match_regenie_after_affine_fit() {
    let expected = load_expected();
    assert_regenie_invariants(&expected);

    let work = TempDir::new().expect("temp dir");
    let wgr = try_wgr(work.path(), &expected).unwrap_or_else(|err| {
        panic!(
            "WGR LOCO was not produced ({err}). A missing fixture or a failed WGR run \
             is a failure, not a skip. The per-sample affine gate is not optional."
        )
    });

    let regenie = regenie_offsets(&expected);
    let mut reports = Vec::new();
    for phenotype in &expected.traits {
        for chrom in &expected.chromosomes {
            let mut pairs: Vec<(f64, f64)> = Vec::new();
            for ((trait_id, row_chrom, sample), regenie_value) in &regenie {
                if trait_id != phenotype || row_chrom != chrom {
                    continue;
                }
                let key = (phenotype.clone(), chrom.clone(), sample.clone());
                let wgr_value = wgr.get(&key).unwrap_or_else(|| {
                    panic!("WGR has no offset for {phenotype} {chrom} {sample}")
                });
                pairs.push((*regenie_value, *wgr_value));
            }
            assert_eq!(
                pairs.len(),
                expected.n_samples,
                "{phenotype} {chrom} overlap is not analyzed N"
            );
            let regenie_values: Vec<f64> = pairs.iter().map(|pair| pair.0).collect();
            let wgr_values: Vec<f64> = pairs.iter().map(|pair| pair.1).collect();
            reports.push(report_affine(
                phenotype,
                chrom,
                &regenie_values,
                &wgr_values,
                expected.n_samples,
            ));
        }
    }
    let failures: Vec<String> = reports
        .iter()
        .filter(|report| {
            report.a.abs() > A_TOLERANCE
                || (report.b - 1.0).abs() > B_TOLERANCE
                || report.residual > MAX_RESIDUAL
        })
        .map(|report| {
            format!(
                "{} {} a={:.6} b={:.6} max_residual={:.6} pearson_r={:.6} mean_wgr={:.6} mean_regenie={:.6}",
                report.phenotype,
                report.chrom,
                report.a,
                report.b,
                report.residual,
                report.r,
                report.mean_wgr,
                report.mean_regenie
            )
        })
        .collect();
    assert!(
        failures.is_empty(),
        "affine gate failed (|a| <= {A_TOLERANCE}, |b-1| <= {B_TOLERANCE}, max residual <= {MAX_RESIDUAL}):\n{}",
        failures.join("\n")
    );
}
