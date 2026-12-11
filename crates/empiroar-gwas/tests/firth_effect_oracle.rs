//! Checked-in Firth effect oracle.
//!
//! expected_firth_effects.json is observed output of REGENIE 4.1
//! on this planted cohort. Refresh with tests/gwas_field_oracle/refresh_firth_effects.py.
//!
//! This test reads that JSON and replays the planted dosages. It does not
//! invoke an external association binary and does not require one on `PATH`.
//! The JSON is statistics per variant. A missing file is a failure, not a
//! skip: refresh it with the script above and check the written numbers in.
//! Do not invent them. The planted cohort is also replayed in process. Every
//! converged Firth row stores the LRT width. A disagreement with the
//! checked-in file fails the test.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use empiroar_gwas::run::{execute_gwas_analysis, GwasConfig};
use empiroar_gwas::vectorized_batch_processor::FeScoreRowMode;
use empiroar_gwas::{AssociationResult, GwasOutputSchema, PhenotypePlan, RegressionType};
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_storage::WriteMode;
use polars::prelude::{df, ParquetWriter};
use serde::Deserialize;
use tempfile::TempDir;

use empiroar_gwas::binary_correction::BinaryCorrection;

#[path = "support/empiroar_bin.rs"]
mod empiroar_bin;
use empiroar_bin::{empiroar_bin, ensure_convert_binary};

const N_SAMPLES: usize = 2000;
const MIN_CELL_COUNT_THRESHOLD: u32 = 25;
/// External beta and SE comparison. Not the in-process invariant.
const EXTERNAL_REL: f64 = 1e-2;
/// In-process invariant on the stored f32 pair.
const INVARIANT_REL: f64 = 1e-6;

#[derive(Debug, Deserialize)]
struct ExpectedFile {
    dosage_sha256: String,
    n_samples: usize,
    variants: Vec<ExpectedVariant>,
}

#[derive(Debug, Deserialize)]
struct ExpectedVariant {
    variant_id: String,
    #[serde(rename = "ref")]
    reference: String,
    alt: String,
    tested_allele: String,
    beta: Option<f64>,
    se: Option<f64>,
    wald_se: Option<f64>,
    chi_square: Option<f64>,
    log10_p: Option<f64>,
    failed: bool,
}

struct Planted {
    sample_ids: Vec<String>,
    binary: Vec<i32>,
    covariate: Vec<f64>,
    sites: Vec<PlantedSite>,
    dosage_sha256: String,
}

struct PlantedSite {
    variant_id: String,
    reference: String,
    alt: String,
    dosages: Vec<u8>,
    reference_swapped: bool,
}

fn fixture_json() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gwas_field_oracle/expected_firth_effects.json")
}

fn load_expected(path: &Path) -> ExpectedFile {
    let text = fs::read_to_string(path).unwrap_or_else(|err| {
        panic!(
            "expected_firth_effects.json at {path} could not be read: {err}. \
             Refresh with tests/gwas_field_oracle/refresh_firth_effects.py. \
             Do not invent the expected numbers.",
            path = path.display()
        )
    });
    serde_json::from_str(&text).expect("expected_firth_effects.json must parse")
}

fn repo_root() -> PathBuf {
    let mut root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    root.pop();
    root.pop();
    root
}

/// Replay dosages written by `plant_firth_cohort.py`. The Rust test does not
/// reimplement the planter, so the hash and the calls cannot drift.
fn plant() -> Planted {
    let path = repo_root()
        .join("crates/empiroar-gwas/tests/fixtures/gwas_field_oracle/planted_firth_cohort.json");
    let text = fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!(
            "planted cohort missing at {} ({err}). Write it with \
             tests/gwas_field_oracle/plant_firth_cohort.py; that script does not \
             invoke an external association binary.",
            path.display()
        )
    });
    let value: serde_json::Value = serde_json::from_str(&text).expect("planted cohort JSON");
    let sites = value["sites"]
        .as_array()
        .expect("sites")
        .iter()
        .map(|site| PlantedSite {
            variant_id: site["variant_id"].as_str().expect("variant_id").to_string(),
            reference: site["ref"].as_str().expect("ref").to_string(),
            alt: site["alt"].as_str().expect("alt").to_string(),
            dosages: site["dosages"]
                .as_array()
                .expect("dosages")
                .iter()
                .map(|dosage| dosage.as_u64().expect("dosage") as u8)
                .collect(),
            reference_swapped: site["reference_swapped"].as_bool().expect("swapped"),
        })
        .collect();
    Planted {
        sample_ids: json_strings(&value, "sample_ids"),
        binary: value["binary"]
            .as_array()
            .expect("binary")
            .iter()
            .map(|label| label.as_i64().expect("phenotype") as i32)
            .collect(),
        covariate: value["covariate"]
            .as_array()
            .expect("covariate")
            .iter()
            .map(|value| value.as_f64().expect("covariate"))
            .collect(),
        sites,
        dosage_sha256: value["dosage_sha256"].as_str().expect("hash").to_string(),
    }
}

fn json_strings(value: &serde_json::Value, key: &str) -> Vec<String> {
    value[key]
        .as_array()
        .unwrap_or_else(|| panic!("{key}"))
        .iter()
        .map(|item| item.as_str().expect("string").to_string())
        .collect()
}

fn bed_code(dosage: u8) -> u8 {
    match dosage {
        0 => 0b11,
        1 => 0b10,
        2 => 0b00,
        other => panic!("dosage {other} is not a hard call"),
    }
}

fn write_plink(dir: &Path, planted: &Planted) -> PathBuf {
    let bytes_per = N_SAMPLES.div_ceil(4);
    let mut payload = Vec::new();
    let mut fasta = vec![
        b'N';
        planted
            .sites
            .iter()
            .map(|site| position_of(site))
            .max()
            .unwrap_or(1)
    ];
    let mut bim = String::new();
    for site in &planted.sites {
        let mut raw = vec![0xFFu8; bytes_per];
        for (sample, dosage) in site.dosages.iter().enumerate() {
            let counted = if site.reference_swapped {
                2 - dosage
            } else {
                *dosage
            };
            let byte_index = sample / 4;
            let shift = (sample % 4) * 2;
            let code = bed_code(counted);
            raw[byte_index] = (raw[byte_index] & !(0x3 << shift)) | (code << shift);
        }
        payload.extend(raw);
        let position = position_of(site);
        fasta[position - 1] = site.reference.as_bytes()[0];
        let (counted, other) = if site.reference_swapped {
            (site.reference.as_str(), site.alt.as_str())
        } else {
            (site.alt.as_str(), site.reference.as_str())
        };
        bim.push_str(&format!(
            "1\t{}\t0\t{position}\t{counted}\t{other}\n",
            site.variant_id
        ));
    }
    fs::create_dir_all(dir).expect("plink dir");
    let mut bed = vec![0x6C, 0x1B, 0x01];
    bed.extend(payload);
    fs::write(dir.join("cohort.bed"), bed).expect("bed");
    fs::write(dir.join("cohort.bim"), bim).expect("bim");
    let fam: String = planted
        .sample_ids
        .iter()
        .map(|sample_id| format!("0\t{sample_id}\t0\t0\t0\t-9\n"))
        .collect();
    fs::write(dir.join("cohort.fam"), fam).expect("fam");
    let sequence = String::from_utf8(fasta).expect("fasta");
    let width = sequence.len();
    let header = ">1\n";
    fs::write(dir.join("ref.fa"), format!("{header}{sequence}\n")).expect("fasta");
    fs::write(
        dir.join("ref.fa.fai"),
        format!("1\t{width}\t{}\t{width}\t{}\n", header.len(), width + 1),
    )
    .expect("fai");
    dir.to_path_buf()
}

fn position_of(site: &PlantedSite) -> usize {
    site.variant_id
        .split(':')
        .nth(1)
        .and_then(|text| text.parse().ok())
        .unwrap_or_else(|| panic!("{} has no position", site.variant_id))
}

fn convert_inputs(dir: &Path, work: &Path) -> PathBuf {
    ensure_convert_binary();
    let roar = work.join("roar");
    let status = Command::new(empiroar_bin())
        .args([
            "convert",
            "--from",
            "plink",
            "--to",
            "roar",
            "--bed",
            dir.join("cohort.bed").to_str().expect("utf8"),
            "--bim",
            dir.join("cohort.bim").to_str().expect("utf8"),
            "--fam",
            dir.join("cohort.fam").to_str().expect("utf8"),
            "--reference",
            dir.join("ref.fa").to_str().expect("utf8"),
            "--output",
            roar.to_str().expect("utf8"),
            "--threads",
            "1",
            "--write-mode",
            "overwrite",
        ])
        .status()
        .expect("spawn convert");
    assert!(status.success(), "convert --from plink --reference failed");
    roar
}

fn write_tables(dir: &Path, planted: &Planted) -> (PathBuf, PathBuf) {
    let pheno = dir.join("phenotypes.parquet");
    let mut frame = df! {
        "person_id" => planted.sample_ids.clone(),
        "bt" => planted.binary.clone(),
    }
    .expect("phenotype frame");
    let file = fs::File::create(&pheno).expect("phenotype parquet");
    ParquetWriter::new(file)
        .finish(&mut frame)
        .expect("write phenotype parquet");
    let cov = dir.join("covariates.parquet");
    let mut covariates = df! {
        "person_id" => planted.sample_ids.clone(),
        "cov" => planted.covariate.clone(),
    }
    .expect("covariate frame");
    let file = fs::File::create(&cov).expect("covariate parquet");
    ParquetWriter::new(file)
        .finish(&mut covariates)
        .expect("write covariate parquet");
    (pheno, cov)
}

fn gwas_config(roar: &Path, pheno: &Path, cov: &Path, work: &Path) -> GwasConfig {
    GwasConfig {
        genetic_data_path: roar.to_str().expect("utf8").to_string(),
        phenotype_data_path: pheno.to_str().expect("utf8").to_string(),
        covariate_data_path: Some(cov.to_str().expect("utf8").to_string()),
        output_path: work.join("out").to_str().expect("utf8").to_string(),
        num_threads: 1,
        phenotype_plan: PhenotypePlan::from_requested(Some(vec!["bt".to_string()])),
        block_size: 16,
        phenotype_slicing: empiroar_gwas::run::PhenotypeSlicing::OnePass,
        variant_list: None,
        variant_list_sources: Vec::new(),
        loco_root_config: empiroar_gwas::loco_offset_repo::LocoRootConfig::default(),
        firth_threshold: 1.0,
        firth_sparse_mac_threshold: 50,
        sample_set_config_file: None,
        cli_sample_sets: Vec::new(),
        min_cell_count_threshold: MIN_CELL_COUNT_THRESHOLD,
        chromosomes: vec!["chr1".to_string()],
        regional_analyses: Vec::new(),
        covariate_list: Some(vec!["cov".to_string()]),
        trait_type: Some("binary".to_string()),
        write_mode: WriteMode::Overwrite,
        annotations: RunAnnotations::default(),
        working_dir: work.join("staging").to_str().expect("utf8").to_string(),
        consistent_test_type_across_sample_sets: false,
        consistent_test_type_mcc_threshold: 5,
        consistent_test_type_mac_threshold: 100,
        consistent_test_type_p_threshold: 0.0,
        consistent_test_type_trigger_mcc: MIN_CELL_COUNT_THRESHOLD,
        fe_score_row_mode: FeScoreRowMode::Off,
        binary_correction: BinaryCorrection::Firth,
        covariate_preflight_auto_remediate: false,
        allow_missing_covariates: false,
        allow_missing_loco_offsets: false,
        spa_pthresh: 0.0,
        spa_z_threshold: 0.0,
        fet_max_mac: 100,
        fet_max_emcc: 3.0,
        min_effective_mac_filter: None,
        max_effective_mac_filter: None,
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
        sample_id_column: "person_id".to_string(),
        variant_qc_cli_policy: empiroar_gwas::run::VariantQcCliPolicy::default(),
        num_compaction_workers: None,
        meta_output_dir: None,
        meta_method: String::new(),
        meta_min_cohorts: 0,
        meta_min_cohort_mcc: 5,
        meta_cohort_admission: empiroar_gwas::meta::CohortAdmission::new(0, 100),
        meta_regression_types: empiroar_gwas::meta::RegressionAllowlist::DEFAULT,
        meta_require_all_cohorts: false,
        meta_compaction_workers: 1,
        conditioning_covariates: Vec::new(),
        return_results_in_memory: true,
        output_schema: GwasOutputSchema::all(),
        prefetch_depth: 0,
        prefetch_read_concurrency: 0,
        case_count_gate: empiroar_core::phenotype::CaseCountGate::off(),
        quantitative_sample_floor: empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(
        ),
        common_carrier_threshold: 1000,
    }
}

fn run_gwas(config: &GwasConfig) -> Vec<AssociationResult> {
    execute_gwas_analysis(config.clone())
        .expect("gwas")
        .expect("in-memory rows")
}

fn by_id(rows: &[AssociationResult]) -> std::collections::HashMap<&str, &AssociationResult> {
    rows.iter()
        .map(|row| (row.variant_phenotype_pair.variant_id.as_str(), row))
        .collect()
}

/// `|stored_f32_beta| / stored_f32_se` versus `sqrt(chi_square)`, relative 1e-6.
///
/// `firth_lrt_standard_error` is `pub(crate)` in `headline_effect.rs`. An
/// integration test cannot call it, and this file does not make it public.
/// The predicate is the same formula on the stored f32 pair.
fn lrt_invariant(beta: f32, standard_error: f32, chi_square: f64) -> bool {
    if !(chi_square.is_finite() && chi_square > 1e-8) {
        return standard_error.is_finite() && standard_error > 0.0;
    }
    if !(beta.is_finite() && standard_error.is_finite() && standard_error > 0.0) {
        return false;
    }
    let z = f64::from(beta).abs() / f64::from(standard_error);
    let target = chi_square.sqrt();
    (z - target).abs() / target.max(1.0) <= INVARIANT_REL
}

fn relative_close(ours: f64, expected: f64) -> bool {
    let scale = expected.abs().max(ours.abs()).max(1e-12);
    (ours - expected).abs() / scale <= EXTERNAL_REL
}

#[test]
fn firth_effect_oracle_replays_planted_dosages() {
    let expected_path = fixture_json();
    assert!(
        expected_path.is_file(),
        "expected_firth_effects.json is absent at {}. A missing file is a \
         failure, not a skip. Refresh with \
         tests/gwas_field_oracle/refresh_firth_effects.py against a real \
         REGENIE 4.1 and check in the file it writes. Do not invent the numbers.",
        expected_path.display()
    );
    let expected = load_expected(&expected_path);
    let planted = plant();
    assert_eq!(planted.sample_ids.len(), N_SAMPLES);
    assert_eq!(
        planted.binary.iter().filter(|label| **label == 1).count(),
        80,
        "v1 case fraction is 4%"
    );
    assert_eq!(
        planted.dosage_sha256.len(),
        64,
        "dosage-content hash is SHA-256 hex"
    );
    assert!(
        planted
            .dosage_sha256
            .chars()
            .all(|ch| ch.is_ascii_hexdigit()),
        "dosage-content hash must be hex"
    );
    assert_eq!(expected.n_samples, N_SAMPLES);
    assert_eq!(
        expected.dosage_sha256, planted.dosage_sha256,
        "expected file dosage hash does not match the replayed calls"
    );

    let tmp = TempDir::new().expect("tempdir");
    let plink = write_plink(&tmp.path().join("plink"), &planted);
    let roar = convert_inputs(&plink, tmp.path());
    let (pheno, cov) = write_tables(tmp.path(), &planted);
    let config = gwas_config(&roar, &pheno, &cov, tmp.path());
    let rows = run_gwas(&config);
    let by_variant = by_id(&rows);

    for site in &planted.sites {
        let lrt_row = by_variant
            .get(site.variant_id.as_str())
            .unwrap_or_else(|| panic!("missing {}", site.variant_id));
        let finite = lrt_row.regression_type == RegressionType::FirthRegression
            && lrt_row.beta.is_some()
            && lrt_row.standard_error.is_some()
            && lrt_row.chi_square.is_some();
        if finite {
            let beta = lrt_row.beta.expect("beta");
            let se = lrt_row.standard_error.expect("se");
            let chi = lrt_row.chi_square.expect("chi");
            assert!(
                lrt_invariant(beta, se, chi),
                "{} stored f32 pair does not satisfy |beta|/se ~= sqrt(chi_square) \
                 (relative {INVARIANT_REL})",
                site.variant_id
            );
        }
        let want = expected
            .variants
            .iter()
            .find(|row| row.variant_id == site.variant_id)
            .unwrap_or_else(|| panic!("expected file missing {}", site.variant_id));
        assert_eq!(want.reference, site.reference);
        assert_eq!(want.alt, site.alt);
        // Production min-cell (25) routes a rare site to Fisher before Firth.
        // That is the gate, not a Firth non-convergence. REGENIE `--minMAC 0.5`
        // still reports a Firth row for it. Compare only the sites that stayed
        // on Firth; a Fisher row must not be scored as a failed Firth fit.
        if lrt_row.regression_type == RegressionType::FisherExact {
            assert!(
                !want.failed,
                "{} was routed to Fisher, but REGENIE marked the Firth row failed",
                site.variant_id
            );
            eprintln!(
                "{} regression=FisherExact; production min_cell {} skipped Firth. \
                 Not compared to REGENIE beta/se/chi_square.",
                site.variant_id, MIN_CELL_COUNT_THRESHOLD
            );
            continue;
        }
        let ours_failed = lrt_row.beta.is_none() || !lrt_row.p_value.is_finite();
        assert_eq!(
            want.failed, ours_failed,
            "{} failure status disagreed: expected failed={} empiroar non-convergence={} regression={}",
            site.variant_id,
            want.failed,
            ours_failed,
            lrt_row.regression_type.label()
        );
        assert_eq!(
            lrt_row.regression_type,
            RegressionType::FirthRegression,
            "{} expected Firth, got {}",
            site.variant_id,
            lrt_row.regression_type.label()
        );
        if want.failed || ours_failed {
            continue;
        }
        // REGENIE reports A1. The checked-in beta stays on that allele.
        // `sign` maps it onto parquet ALT. A flipped fit fails this gate:
        // the opposite sign is relative delta 2, above EXTERNAL_REL.
        assert_eq!(
            lrt_row.effect_allele(),
            Some(site.alt.as_str()),
            "{} Firth beta must be on stored ALT",
            site.variant_id
        );
        assert_eq!(
            lrt_row.other_allele(),
            Some(site.reference.as_str()),
            "{} other allele must be stored REF",
            site.variant_id
        );
        let beta = f64::from(lrt_row.beta.expect("beta"));
        let sign = if want.tested_allele == site.alt {
            1.0
        } else {
            -1.0
        };
        if let Some(expected_beta) = want.beta {
            let adjusted = sign * expected_beta;
            assert!(
                relative_close(beta, adjusted),
                "{} beta {beta} vs sign-adjusted expected {adjusted} (relative {EXTERNAL_REL})",
                site.variant_id
            );
        }
        if let (Some(se), Some(expected_se)) = (lrt_row.standard_error, want.se) {
            assert!(
                relative_close(f64::from(se), expected_se),
                "{} lrt se {} vs expected {} (relative {EXTERNAL_REL})",
                site.variant_id,
                se,
                expected_se
            );
        }
        if let Some(expected_chi) = want.chi_square {
            let chi = lrt_row.chi_square.expect("lrt chi_square");
            assert!(
                relative_close(chi, expected_chi),
                "{} chi_square {chi} vs expected {expected_chi} (relative {EXTERNAL_REL})",
                site.variant_id
            );
        }
        // log10_p stays uncompared: the row p is the LRT p, and the expected
        // log10_p is an external tail that is not invertible at the floor.
        let _ = want.log10_p;
    }
}
