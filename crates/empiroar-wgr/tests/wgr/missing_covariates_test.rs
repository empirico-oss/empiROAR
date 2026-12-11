//! WGR wiring for covariate completeness and `--allow-missing-covariates`.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_storage::WriteMode;
use empiroar_wgr::run::run_simple_wgr_loco_generation;
use empiroar_wgr::{GramStrategy, SimpleWgrConfig};
use polars::polars_utils::pl_path::PlRefPath;
use polars::prelude::*;
use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

const N_SAMPLES: usize = 20;
const N_DROPPED: usize = 2;
const PHENOTYPE_ID: &str = "height";
const SAMPLE_SET_ID: &str = "all_samples";

fn sample_id(i: usize) -> String {
    format!("S{i:02}")
}

fn write_parquet(path: &Path, mut df: DataFrame) -> Result<(), Box<dyn Error>> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let file = fs::File::create(path)?;
    ParquetWriter::new(file).finish(&mut df)?;
    Ok(())
}

fn make_variant(variant_id: &str, n_samples: usize, seed: u32) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(variant_id.to_string());
    for i in 0..n_samples {
        // Nonlinear in sample index so genotypes are not collinear with age/PC1.
        let mixed = seed.wrapping_mul(0x9E3779B9)
            ^ ((i as u32).wrapping_mul(0x85EBCA6B))
            ^ seed.rotate_left((i as u32 % 31) + 1);
        match mixed.count_ones() % 3 {
            1 => {
                g.hets.add(i as u32);
            }
            2 => {
                g.encoded_homs.add(i as u32);
            }
            _ => {}
        }
    }
    g
}

fn write_genotype(dir: &Path, n_samples: usize) -> Result<(), Box<dyn Error>> {
    let sample_ids: Vec<String> = (0..n_samples).map(sample_id).collect();
    let mut genotypes = Vec::new();
    for chrom in [1u32, 2] {
        for v in 0..16u32 {
            let id = format!("chr{chrom}:{}:A:T", 1000 + v * 100);
            genotypes.push(make_variant(&id, n_samples, chrom * 100 + v));
        }
    }
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(dir.to_str().expect("utf8 genotype path"))
        .description("missing-covariates WGR fixture")
        .build()?;
    Ok(())
}

fn write_phenotypes(path: &Path, n_samples: usize) -> Result<(), Box<dyn Error>> {
    let ids: Vec<String> = (0..n_samples).map(sample_id).collect();
    // Not a linear function of sample index: residualizing on age/PC1 must
    // leave usable phenotype signal for Level 0/L1.
    let height: Vec<f64> = (0..n_samples)
        .map(|i| 160.0 + ((i * 13 + 7) % 17) as f64 + if i % 2 == 0 { 2.5 } else { -1.0 })
        .collect();
    let df = df! {
        "person_id" => ids,
        "height" => height,
    }?;
    write_parquet(path, df)
}

fn write_covariates_incomplete(path: &Path) -> Result<(), Box<dyn Error>> {
    // Last complete index is N_SAMPLES - N_DROPPED - 1. Sample N-2 has a null
    // age cell; sample N-1 is omitted entirely (missing covariate row).
    let n_rows = N_SAMPLES - 1;
    let ids: Vec<String> = (0..n_rows).map(sample_id).collect();
    let mut age: Vec<Option<f64>> = (0..n_rows).map(|i| Some(20.0 + i as f64)).collect();
    age[N_SAMPLES - N_DROPPED] = None;
    let pc1: Vec<f64> = (0..n_rows).map(|i| i as f64 * 0.1).collect();
    let df = df! {
        "person_id" => ids,
        "age" => age,
        "PC1" => pc1,
    }?;
    write_parquet(path, df)
}

fn write_covariates_complete(path: &Path, n_samples: usize) -> Result<(), Box<dyn Error>> {
    let ids: Vec<String> = (0..n_samples).map(sample_id).collect();
    let age: Vec<f64> = (0..n_samples).map(|i| 20.0 + i as f64).collect();
    let pc1: Vec<f64> = (0..n_samples).map(|i| i as f64 * 0.1).collect();
    let df = df! {
        "person_id" => ids,
        "age" => age,
        "PC1" => pc1,
    }?;
    write_parquet(path, df)
}

fn wgr_config(
    genetic: &Path,
    pheno: &Path,
    cov: &Path,
    output: &Path,
    allow_missing: bool,
) -> SimpleWgrConfig {
    SimpleWgrConfig {
        genetic_data_path: genetic.to_str().unwrap().to_string(),
        phenotype_data_path: pheno.to_str().unwrap().to_string(),
        covariate_data_path: cov.to_str().unwrap().to_string(),
        output_path: output.to_str().unwrap().to_string(),
        num_threads: 1,
        target_phenotypes: vec![PHENOTYPE_ID.to_string()],
        chromosomes: vec!["chr1".to_string(), "chr2".to_string()],
        block_size: 100,
        prefetch_depth: 0,
        phenotype_batch_size: None,
        enable_level0_caching: false,
        level0_cache_dir: None,
        force_recompute_level0: false,
        trait_type: Some("quantitative".to_string()),
        sample_set_id: SAMPLE_SET_ID.to_string(),
        sample_set_config: None,
        sample_sets: Vec::new(),
        variants: None,
        variant_qc: empiroar_variant_ops::VariantQcCliPolicy::default(),
        covariate_list: Some(vec!["age".to_string(), "PC1".to_string()]),
        allow_missing_covariates: allow_missing,
        write_mode: WriteMode::Overwrite,
        annotations: empiroar_runtime::run_metadata::RunAnnotations::default(),
        gram_strategy: GramStrategy::Independent,
        emit_fold_assignments: false,
        load_fold_assignments_path: None,
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 1.0,
        resource_profile_output_timeseries: None,
        sample_id_column: "person_id".to_string(),
        level0_schedule: empiroar_wgr::Level0Schedule::InMemory,
        quantitative_sample_floor: empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(
        ),
    }
}

fn collect_parquet_files(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    fn rec(dir: &Path, files: &mut Vec<PathBuf>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                rec(&path, files);
            } else if path.extension().and_then(|e| e.to_str()) == Some("parquet") {
                files.push(path);
            }
        }
    }
    rec(root, &mut files);
    files
}

fn hive_value<'a>(path: &'a Path, key: &str) -> Option<&'a str> {
    path.iter()
        .filter_map(|c| c.to_str())
        .find_map(|c| c.strip_prefix(&format!("{key}=")))
}

fn read_loco_offsets(output: &Path) -> Result<HashMap<(String, String), f64>, Box<dyn Error>> {
    let mut offsets = HashMap::new();
    for path in collect_parquet_files(output) {
        if path
            .components()
            .any(|c| c.as_os_str().to_str() == Some("metadata"))
        {
            continue;
        }
        let Some(chrom) = hive_value(&path, "chrom").map(str::to_string) else {
            continue;
        };
        let pl_path = PlRefPath::try_from_path(&path).map_err(|e| Box::new(e) as Box<dyn Error>)?;
        let lf = LazyFrame::scan_parquet(pl_path, ScanArgsParquet::default())?;
        let df = lf
            .select([col("sample_id"), col("loco_offset")])
            .collect()?;
        let ids = df.column("sample_id")?.str()?;
        let values = df.column("loco_offset")?.f64()?;
        for (id, value) in ids.iter().zip(values.iter()) {
            let (Some(id), Some(value)) = (id, value) else {
                continue;
            };
            offsets.insert((id.to_string(), chrom.clone()), value);
        }
    }
    Ok(offsets)
}

fn write_id_list(path: &Path, ids: &[String]) -> Result<(), Box<dyn Error>> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, ids.join("\n") + "\n")?;
    Ok(())
}

fn sample_set_entry<'a>(
    metadata: &'a serde_json::Value,
    sample_set_id: &str,
) -> &'a serde_json::Value {
    metadata["analysis_specific"]["sample_sets"]
        .as_array()
        .expect("sample_sets")
        .iter()
        .find(|entry| entry["sample_set_id"].as_str() == Some(sample_set_id))
        .unwrap_or_else(|| panic!("missing sample set {sample_set_id}"))
}

fn read_wgr_metadata(output: &Path) -> Result<serde_json::Value, Box<dyn Error>> {
    let metadata_dir = output.join("metadata");
    let mut files: Vec<PathBuf> = fs::read_dir(&metadata_dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("wgr_run__") && n.ends_with(".jsonl"))
        })
        .collect();
    files.sort();
    let path = files.first().ok_or("no WGR run metadata jsonl written")?;
    let text = fs::read_to_string(path)?;
    let line = text.lines().next().ok_or("empty WGR metadata file")?;
    Ok(serde_json::from_str(line)?)
}

fn assert_offsets_close(a: &HashMap<(String, String), f64>, b: &HashMap<(String, String), f64>) {
    assert_eq!(
        a.len(),
        b.len(),
        "LOCO offset maps differ in size: {} vs {}",
        a.len(),
        b.len()
    );
    for (key, &va) in a {
        let vb = b
            .get(key)
            .unwrap_or_else(|| panic!("missing LOCO offset for {:?}", key));
        let denom = va.abs().max(1.0);
        let rel = (va - vb).abs() / denom;
        assert!(
            rel < 1e-8 || (va - vb).abs() < 1e-8,
            "LOCO mismatch for {:?}: {va} vs {vb} (rel={rel})",
            key
        );
    }
}

#[test]
fn missing_covariates_default_errors_on_null_or_missing_row() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let geno = tmp.path().join("geno.roar");
    let pheno = tmp.path().join("pheno").join("phenotypes.parquet");
    let cov = tmp.path().join("cov").join("covariates.parquet");
    let output = tmp.path().join("out");

    write_genotype(&geno, N_SAMPLES)?;
    write_phenotypes(&pheno, N_SAMPLES)?;
    write_covariates_incomplete(&cov)?;

    let err = run_simple_wgr_loco_generation(wgr_config(
        &geno,
        pheno.parent().unwrap(),
        cov.parent().unwrap(),
        &output,
        false,
    ))
    .expect_err("incomplete covariates must error without --allow-missing-covariates");
    let msg = err.to_string();
    assert!(
        msg.contains("--allow-missing-covariates"),
        "error should mention --allow-missing-covariates: {msg}"
    );
    assert!(
        msg.contains(&format!("{N_DROPPED} incomplete samples")),
        "error should count incomplete samples: {msg}"
    );
    Ok(())
}

#[test]
fn duplicate_covariate_sample_id_errors_wgr() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let geno = tmp.path().join("geno.roar");
    let pheno = tmp.path().join("pheno").join("phenotypes.parquet");
    let cov = tmp.path().join("cov").join("covariates.parquet");
    write_genotype(&geno, N_SAMPLES)?;
    write_phenotypes(&pheno, N_SAMPLES)?;
    let mut ids: Vec<String> = (0..N_SAMPLES).map(sample_id).collect();
    ids.push(sample_id(3));
    let age: Vec<f64> = (0..ids.len()).map(|i| 20.0 + i as f64).collect();
    let pc1: Vec<f64> = (0..ids.len()).map(|i| i as f64 * 0.1).collect();
    write_parquet(
        &cov,
        df! { "person_id" => ids, "age" => age, "PC1" => pc1 }?,
    )?;

    let err = run_simple_wgr_loco_generation(wgr_config(
        &geno,
        pheno.parent().unwrap(),
        cov.parent().unwrap(),
        &tmp.path().join("out"),
        false,
    ))
    .expect_err("a sample on two covariate rows must error");
    let msg = err.to_string();
    assert!(
        msg.contains("1 duplicated sample ID(s)") && msg.contains(&format!("\"{}\"", sample_id(3))),
        "error should name the duplicated sample: {msg}"
    );
    assert!(
        !msg.contains("INTERNAL ERROR"),
        "a duplicate is a user input error: {msg}"
    );
    Ok(())
}

fn write_covariates_with_sex(path: &Path, sex: Series) -> Result<(), Box<dyn Error>> {
    let ids: Vec<String> = (0..N_SAMPLES).map(sample_id).collect();
    let age: Vec<f64> = (0..N_SAMPLES).map(|i| 20.0 + i as f64).collect();
    let mut df = df! {
        "person_id" => ids,
        "age" => age,
    }?;
    df.with_column(sex.into())?;
    write_parquet(path, df)
}

#[test]
fn boolean_covariate_matches_zero_one_encoding() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let geno = tmp.path().join("geno.roar");
    let pheno = tmp.path().join("pheno").join("phenotypes.parquet");
    write_genotype(&geno, N_SAMPLES)?;
    write_phenotypes(&pheno, N_SAMPLES)?;

    let is_male: Vec<bool> = (0..N_SAMPLES).map(|i| (i * 7) % 3 == 0).collect();
    let as_f64: Vec<f64> = is_male.iter().map(|&m| f64::from(u8::from(m))).collect();
    let run =
        |label: &str, sex: Series| -> Result<HashMap<(String, String), f64>, Box<dyn Error>> {
            let cov = tmp.path().join(label).join("covariates.parquet");
            write_covariates_with_sex(&cov, sex)?;
            let output = tmp.path().join(format!("out_{label}"));
            let mut config = wgr_config(
                &geno,
                pheno.parent().unwrap(),
                cov.parent().unwrap(),
                &output,
                false,
            );
            config.covariate_list = Some(vec!["age".to_string(), "Sex".to_string()]);
            run_simple_wgr_loco_generation(config)?;
            read_loco_offsets(&output)
        };

    let boolean = run("bool", Series::new("Sex".into(), is_male))?;
    let numeric = run("f64", Series::new("Sex".into(), as_f64))?;
    assert_eq!(boolean.len(), N_SAMPLES * 2);
    assert_offsets_close(&boolean, &numeric);
    Ok(())
}

#[test]
fn sample_missing_phenotype_and_covariates_does_not_error() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let geno = tmp.path().join("geno.roar");
    let pheno = tmp.path().join("pheno").join("phenotypes.parquet");
    let cov = tmp.path().join("cov").join("covariates.parquet");
    let output = tmp.path().join("out");

    write_genotype(&geno, N_SAMPLES)?;
    write_phenotypes(&pheno, N_SAMPLES - 1)?;
    write_covariates_complete(&cov, N_SAMPLES - 1)?;

    run_simple_wgr_loco_generation(wgr_config(
        &geno,
        pheno.parent().unwrap(),
        cov.parent().unwrap(),
        &output,
        false,
    ))?;
    let offsets = read_loco_offsets(&output)?;
    assert!(!offsets.is_empty(), "WGR should write LOCO offsets");
    Ok(())
}

/// Planted-signal comparison of the flag against a sample-set omission.
///
/// 200 samples, one causal variant on chr1 with dosage effect 1.5, and noise
/// small enough that the leave-one-chromosome-out prediction still carries that
/// variant. Sample 198 has a null age cell and sample 199 has no covariate row.
/// The flag-on run must match a 198-sample rewrite that never included them,
/// and the kept LOCO offsets must actually move with the causal dosage.
const SIGNAL_N_SAMPLES: usize = 200;
const SIGNAL_N_DROPPED: usize = 2;
const SIGNAL_CAUSAL_BETA: f64 = 1.5;
const SIGNAL_NOISE_SD: f64 = 0.15;
const SIGNAL_CAUSAL_VARIANT: &str = "chr1:1000:A:T";

fn signal_sample_id(i: usize) -> String {
    format!("S{i:03}")
}

fn signal_dosage(variant_index: u32, sample_index: usize) -> u32 {
    // A linear stride modulo 3 collapses every variant onto the causal dosage
    // or its reflection. Mix in the variant index so background variants are
    // independent of chr1:1000, and independent of age (20 + index).
    let mixed = (sample_index as u32).wrapping_mul(0x9E3779B9)
        ^ variant_index.wrapping_mul(0x85EBCA6B)
        ^ variant_index.rotate_left((sample_index as u32 % 17) + 1);
    mixed % 3
}

fn signal_variant(variant_id: &str, n_samples: usize, variant_index: u32) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(variant_id.to_string());
    for i in 0..n_samples {
        match signal_dosage(variant_index, i) {
            1 => {
                g.hets.add(i as u32);
            }
            2 => {
                g.encoded_homs.add(i as u32);
            }
            _ => {}
        }
    }
    g
}

fn write_signal_genotype(dir: &Path, n_samples: usize) -> Result<(), Box<dyn Error>> {
    let sample_ids: Vec<String> = (0..n_samples).map(signal_sample_id).collect();
    let mut genotypes = Vec::new();
    for (chrom, chrom_index) in [(1u32, 0u32), (2u32, 1u32)] {
        for v in 0..24u32 {
            let id = format!("chr{chrom}:{}:A:T", 1000 + v * 100);
            genotypes.push(signal_variant(&id, n_samples, chrom_index * 24 + v));
        }
    }
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(dir.to_str().expect("utf8 genotype path"))
        .description("planted-signal missing-covariates WGR fixture")
        .build()?;
    Ok(())
}

fn write_signal_phenotypes(path: &Path, n_samples: usize) -> Result<(), Box<dyn Error>> {
    let ids: Vec<String> = (0..n_samples).map(signal_sample_id).collect();
    // y = 100 + 1.5 * dosage(chr1:1000) + 0.4 * age + noise. Age is a covariate,
    // so the residual the ridge sees is the causal dosage plus noise.
    let height: Vec<f64> = (0..n_samples)
        .map(|i| {
            let dosage = signal_dosage(0, i) as f64;
            let age = 20.0 + i as f64;
            let noise = SIGNAL_NOISE_SD * (((i * 17 + 3) % 11) as f64 - 5.0);
            100.0 + SIGNAL_CAUSAL_BETA * dosage + 0.4 * age + noise
        })
        .collect();
    let df = df! {
        "person_id" => ids,
        "height" => height,
    }?;
    write_parquet(path, df)
}

fn write_signal_covariates_incomplete(path: &Path) -> Result<(), Box<dyn Error>> {
    // Sample N-2 has a null age cell; sample N-1 has no covariate row.
    let n_rows = SIGNAL_N_SAMPLES - 1;
    let ids: Vec<String> = (0..n_rows).map(signal_sample_id).collect();
    let mut age: Vec<Option<f64>> = (0..n_rows).map(|i| Some(20.0 + i as f64)).collect();
    age[SIGNAL_N_SAMPLES - SIGNAL_N_DROPPED] = None;
    let pc1: Vec<f64> = (0..n_rows).map(|i| i as f64 * 0.1).collect();
    let df = df! {
        "person_id" => ids,
        "age" => age,
        "PC1" => pc1,
    }?;
    write_parquet(path, df)
}

fn assert_loco_tracks_causal_dosage(offsets: &HashMap<(String, String), f64>) {
    // chr2 is left out of the chr1 block, so its LOCO prediction includes the
    // causal variant. Group the kept samples by that variant's dosage.
    let mut by_dosage: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for i in 0..(SIGNAL_N_SAMPLES - SIGNAL_N_DROPPED) {
        let id = signal_sample_id(i);
        let value = offsets
            .get(&(id.clone(), "chr2".to_string()))
            .unwrap_or_else(|| panic!("missing chr2 LOCO offset for {id}"));
        by_dosage[signal_dosage(0, i) as usize].push(*value);
    }
    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    for (dosage, values) in by_dosage.iter().enumerate() {
        assert!(
            values.len() >= 40,
            "dosage {dosage} needs enough kept samples to estimate a mean, got {}",
            values.len()
        );
    }
    let gap_01 = mean(&by_dosage[1]) - mean(&by_dosage[0]);
    let gap_12 = mean(&by_dosage[2]) - mean(&by_dosage[1]);
    assert!(
        gap_01 > 0.5 && gap_12 > 0.5,
        "chr2 LOCO offsets must rise with dosage of {SIGNAL_CAUSAL_VARIANT} \
         (planted beta {SIGNAL_CAUSAL_BETA}); mean gaps {gap_01} and {gap_12}"
    );
}

#[test]
fn allow_missing_covariates_matches_planted_signal_complete_case() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let n_complete = SIGNAL_N_SAMPLES - SIGNAL_N_DROPPED;

    // Null age is S198; missing covariate row is S199. Both arms fit the same
    // full genotype, phenotype, and covariate files.
    let geno_full = tmp.path().join("geno_full.roar");
    let pheno_full = tmp.path().join("pheno_full").join("phenotypes.parquet");
    let cov_full = tmp.path().join("cov_full").join("covariates.parquet");
    write_signal_genotype(&geno_full, SIGNAL_N_SAMPLES)?;
    write_signal_phenotypes(&pheno_full, SIGNAL_N_SAMPLES)?;
    write_signal_covariates_incomplete(&cov_full)?;

    let out_a = tmp.path().join("out_a");
    let mut config_a = wgr_config(
        &geno_full,
        pheno_full.parent().unwrap(),
        cov_full.parent().unwrap(),
        &out_a,
        true,
    );
    config_a.sample_sets = Vec::new();
    run_simple_wgr_loco_generation(config_a)?;

    let kept: Vec<String> = (0..n_complete).map(signal_sample_id).collect();
    let members = tmp.path().join("complete.txt");
    write_id_list(&members, &kept)?;
    let out_b = tmp.path().join("out_b");
    let mut config_b = wgr_config(
        &geno_full,
        pheno_full.parent().unwrap(),
        cov_full.parent().unwrap(),
        &out_b,
        false,
    );
    config_b.sample_sets = vec![format!("complete={}", members.to_str().expect("utf8"))];
    run_simple_wgr_loco_generation(config_b)?;

    let offsets_a = read_loco_offsets(&out_a)?;
    let offsets_b = read_loco_offsets(&out_b)?;
    assert_eq!(
        offsets_a.len(),
        n_complete * 2,
        "flag-on run must keep one LOCO offset per kept sample per chromosome"
    );
    assert_offsets_close(&offsets_a, &offsets_b);
    assert_loco_tracks_causal_dosage(&offsets_a);

    let metadata_a = read_wgr_metadata(&out_a)?;
    let cohort_a = sample_set_entry(&metadata_a, SAMPLE_SET_ID);
    assert_eq!(
        cohort_a["intersected_sample_count"].as_u64(),
        Some(n_complete as u64)
    );
    assert_eq!(
        cohort_a["covariate_missingness"]["n_samples_dropped_missing_covariates"].as_u64(),
        Some(SIGNAL_N_DROPPED as u64)
    );

    let metadata_b = read_wgr_metadata(&out_b)?;
    let cohort_b = sample_set_entry(&metadata_b, "complete");
    assert_eq!(
        cohort_b["intersected_sample_count"].as_u64(),
        Some(n_complete as u64)
    );
    assert_eq!(
        cohort_b["covariate_missingness"]["n_samples_dropped_missing_covariates"].as_u64(),
        Some(0)
    );
    assert_eq!(
        cohort_a["phenotype_sample_counts"], cohort_b["phenotype_sample_counts"],
        "sidecar phenotype counts must exclude samples dropped for incomplete covariates"
    );
    assert_eq!(
        metadata_a["analysis_specific"]["global_sample_intersection"]["intersected_count"].as_u64(),
        Some(n_complete as u64)
    );
    assert_eq!(
        metadata_a["analysis_specific"]["global_sample_intersection"]["before_intersection"]
            ["covariate"]
            .as_u64(),
        Some((SIGNAL_N_SAMPLES - 1) as u64),
        "before_intersection.covariate is the number of samples with a covariate row"
    );
    Ok(())
}

#[test]
fn incomplete_sample_in_one_cohort_is_attributed_to_that_cohort() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let geno = tmp.path().join("geno.roar");
    let pheno = tmp.path().join("pheno").join("phenotypes.parquet");
    let cov = tmp.path().join("cov").join("covariates.parquet");
    write_genotype(&geno, N_SAMPLES)?;
    write_phenotypes(&pheno, N_SAMPLES)?;
    write_covariates_incomplete(&cov)?;

    // The incomplete samples are the last two, so only cohort B holds them.
    let half = N_SAMPLES / 2;
    let cohort_a = tmp.path().join("a.txt");
    let cohort_b = tmp.path().join("b.txt");
    write_id_list(&cohort_a, &(0..half).map(sample_id).collect::<Vec<_>>())?;
    write_id_list(
        &cohort_b,
        &(half..N_SAMPLES).map(sample_id).collect::<Vec<_>>(),
    )?;
    let config = |output: &Path, allow_missing: bool| {
        let mut config = wgr_config(
            &geno,
            pheno.parent().unwrap(),
            cov.parent().unwrap(),
            output,
            allow_missing,
        );
        config.sample_sets = vec![
            format!("A={}", cohort_a.to_str().expect("utf8")),
            format!("B={}", cohort_b.to_str().expect("utf8")),
        ];
        config
    };

    let strict_out = tmp.path().join("strict");
    let err = run_simple_wgr_loco_generation(config(&strict_out, false))
        .expect_err("cohort B has incomplete covariates");
    assert!(
        err.to_string().contains("sample set 'B'"),
        "error must name cohort B: {err}"
    );
    assert!(
        collect_parquet_files(&strict_out).is_empty(),
        "the completeness error must precede any cohort's output"
    );

    let lenient_out = tmp.path().join("lenient");
    run_simple_wgr_loco_generation(config(&lenient_out, true))?;
    let metadata = read_wgr_metadata(&lenient_out)?;
    let dropped = |id: &str| {
        sample_set_entry(&metadata, id)["covariate_missingness"]
            ["n_samples_dropped_missing_covariates"]
            .as_u64()
    };
    assert_eq!(dropped("A"), Some(0));
    assert_eq!(dropped("B"), Some(N_DROPPED as u64));
    let non_null = |id: &str| {
        sample_set_entry(&metadata, id)["phenotype_sample_counts"][0]["non_null_count"].as_u64()
    };
    assert_eq!(non_null("A"), Some(half as u64));
    assert_eq!(non_null("B"), Some((N_SAMPLES - half - N_DROPPED) as u64));
    Ok(())
}

#[test]
fn incomplete_outside_sample_set_does_not_error_wgr() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let geno = tmp.path().join("geno.roar");
    let pheno = tmp.path().join("pheno").join("phenotypes.parquet");
    let cov = tmp.path().join("cov").join("covariates.parquet");
    let output = tmp.path().join("out");

    write_genotype(&geno, N_SAMPLES)?;
    write_phenotypes(&pheno, N_SAMPLES)?;
    write_covariates_incomplete(&cov)?;

    let kept: Vec<String> = (0..N_SAMPLES - N_DROPPED).map(sample_id).collect();
    let members = tmp.path().join("complete.txt");
    write_id_list(&members, &kept)?;
    let mut config = wgr_config(
        &geno,
        pheno.parent().unwrap(),
        cov.parent().unwrap(),
        &output,
        false,
    );
    config.sample_sets = vec![format!("complete={}", members.to_str().expect("utf8"))];
    run_simple_wgr_loco_generation(config)?;

    let metadata = read_wgr_metadata(&output)?;
    let cohort = sample_set_entry(&metadata, "complete");
    assert_eq!(
        cohort["covariate_missingness"]["n_samples_dropped_missing_covariates"].as_u64(),
        Some(0),
        "an incomplete ID absent from the only sample set must not be counted as dropped"
    );
    assert_eq!(
        cohort["intersected_sample_count"].as_u64(),
        Some(kept.len() as u64)
    );
    Ok(())
}
