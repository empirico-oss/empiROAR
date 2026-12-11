//! Checked-in SPA effect summary.
//!
//! `expected_spa_effects.json` is observed output of REGENIE 4.1 on the
//! planted cohorts, including the six `swapped_pos_maf05_r*` rows. On an
//! earlier SPA support center those rows failed SPA and the oracle compared only
//! `beta == score_beta`, so the stored REGENIE SPA beta was never checked.
//! The ALT-major fast path then disagreed with REGENIE by 0.1–1.9% in beta.
//! Solving SPA on the cohort minor allele closed that gap,
//! so every row is an ordinary REGENIE comparison. This test reads that
//! file and replays the planted dosages. It does not invoke the association
//! binary and does not use the network.
//!
//! Dosages are read from the checked-in `planted_spa_cohorts.json`.
//! `plant_spa_cohort.py` writes that file when refreshing. The test
//! asserts the dosage hash and does not invoke Python: Rust Test does
//! not install `uv`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use arrow::array::{Array, Float32Array, StringArray};
use empiroar_gwas::results_repo::gwas_results_schema;
use empiroar_gwas::run::{execute_gwas_analysis, GwasConfig};
use empiroar_gwas::vectorized_batch_processor::FeScoreRowMode;
use empiroar_gwas::{
    spa_beta_magnitude_matches_chi_square, AssociationResult, GwasOutputSchema, PhenotypePlan,
    RegressionType,
};
use empiroar_results::ArrowResultRecord;
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_storage::WriteMode;
use polars::prelude::{df, ParquetWriter};
use serde::Deserialize;
use tempfile::TempDir;

use empiroar_gwas::binary_correction::BinaryCorrection;

#[path = "support/empiroar_bin.rs"]
mod empiroar_bin;
use empiroar_bin::{empiroar_bin, ensure_convert_binary};

const REL: f64 = 1e-4;
/// Default SPA p threshold. Rows below the matching z gate stay score tests.
const SPA_PTHRESH: f64 = 0.05;

#[derive(Debug, Deserialize)]
struct Expected {
    cohorts: Vec<Cohort>,
}

#[derive(Debug, Deserialize)]
struct Cohort {
    #[allow(dead_code)]
    case_fraction: f64,
    n: usize,
    seed: u64,
    dosage_hash: String,
    sites: Vec<Site>,
}

#[derive(Debug, Deserialize)]
struct Site {
    variant_id: String,
    alt: String,
    tested_allele: Option<String>,
    beta: Option<f64>,
    se: Option<f64>,
    /// REGENIE saddlepoint CHISQ. Not compared: the written chi_square is
    /// the 1-df chi-square whose tail is the SPA p.
    #[allow(dead_code)]
    chi_square: Option<f64>,
    /// REGENIE `LOG10P`. Required on every compared row.
    log10_p: Option<f64>,
    score_beta: Option<f64>,
    failed: bool,
    role: String,
}

#[derive(Debug, Deserialize)]
struct Plant {
    dosage_hash: String,
    bed: String,
    bim: String,
    fam: String,
    #[allow(dead_code)]
    pheno: String,
    #[allow(dead_code)]
    covar: String,
    fasta: String,
    sample_ids: Vec<String>,
    phenotype: Vec<i32>,
    covariate: Vec<f64>,
}

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gwas_field_oracle/expected_spa_effects.json")
}

fn planted_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gwas_field_oracle/planted_spa_cohorts.json")
}

fn plant(cohort: &Cohort, work: &Path) -> Plant {
    let text = fs::read_to_string(planted_path()).expect("planted_spa_cohorts.json");
    let planted: PlantedFile = serde_json::from_str(&text).expect("planted json");
    let match_cohort = planted
        .cohorts
        .into_iter()
        .find(|item| item.seed == cohort.seed)
        .unwrap_or_else(|| panic!("no planted cohort for seed {}", cohort.seed));
    assert_eq!(match_cohort.dosage_hash, cohort.dosage_hash);
    let out = work.join(format!("plant_{}", cohort.seed));
    fs::create_dir_all(&out).expect("plant dir");
    write_plink(&out, &match_cohort);
    write_fasta(&out, &match_cohort);
    let prefix = out.join("geno");
    Plant {
        dosage_hash: match_cohort.dosage_hash,
        bed: prefix.with_extension("bed").display().to_string(),
        bim: prefix.with_extension("bim").display().to_string(),
        fam: prefix.with_extension("fam").display().to_string(),
        pheno: String::new(),
        covar: String::new(),
        fasta: out.join("ref.fa").display().to_string(),
        sample_ids: match_cohort.sample_ids,
        phenotype: match_cohort.phenotype,
        covariate: match_cohort.covariate,
    }
}

#[derive(Debug, Deserialize)]
struct PlantedFile {
    cohorts: Vec<PlantedCohort>,
}

#[derive(Debug, Deserialize)]
struct PlantedCohort {
    seed: u64,
    dosage_hash: String,
    sample_ids: Vec<String>,
    phenotype: Vec<i32>,
    covariate: Vec<f64>,
    dosages: Vec<Vec<i8>>,
    sites: Vec<PlantedSite>,
}

#[derive(Debug, Deserialize)]
struct PlantedSite {
    bim_id: String,
    position: usize,
    bim_a1: String,
    bim_a2: String,
    #[serde(rename = "ref")]
    reference: String,
}

fn bed_code(dosage: i8) -> u8 {
    match dosage {
        -1 => 0b01,
        0 => 0b11,
        1 => 0b10,
        2 => 0b00,
        other => panic!("dosage {other} is not 0, 1, 2, or missing"),
    }
}

fn set_call(variant: &mut [u8], sample: usize, code: u8) {
    let byte_index = sample / 4;
    let shift = (sample % 4) * 2;
    variant[byte_index] = (variant[byte_index] & !(0x3 << shift)) | (code << shift);
}

fn write_plink(dir: &Path, cohort: &PlantedCohort) {
    let n = cohort.sample_ids.len();
    let bytes_per = n.div_ceil(4);
    let mut payload = Vec::new();
    for row in &cohort.dosages {
        assert_eq!(row.len(), n);
        let mut raw = vec![0xFFu8; bytes_per];
        for (sample, dosage) in row.iter().enumerate() {
            set_call(&mut raw, sample, bed_code(*dosage));
        }
        payload.extend(raw);
    }
    let mut bed = vec![0x6C, 0x1B, 0x01];
    bed.extend(payload);
    fs::write(dir.join("geno.bed"), bed).expect("bed");
    let bim: String = cohort
        .sites
        .iter()
        .map(|site| {
            format!(
                "1\t{}\t0\t{}\t{}\t{}\n",
                site.bim_id, site.position, site.bim_a1, site.bim_a2
            )
        })
        .collect();
    fs::write(dir.join("geno.bim"), bim).expect("bim");
    let fam: String = cohort
        .sample_ids
        .iter()
        .map(|sample_id| format!("0\t{sample_id}\t0\t0\t0\t-9\n"))
        .collect();
    fs::write(dir.join("geno.fam"), fam).expect("fam");
}

fn write_fasta(dir: &Path, cohort: &PlantedCohort) {
    let length = cohort
        .sites
        .iter()
        .map(|site| site.position)
        .max()
        .unwrap_or(0);
    let mut sequence = vec![b'N'; length];
    for site in &cohort.sites {
        let bytes = site.reference.as_bytes();
        let start = site.position - 1;
        sequence[start..start + bytes.len()].copy_from_slice(bytes);
    }
    let mut fasta = String::from(">1\n");
    fasta.push_str(std::str::from_utf8(&sequence).expect("fasta"));
    fasta.push('\n');
    fs::write(dir.join("ref.fa"), &fasta).expect("fasta");
    let header_len = ">1\n".len();
    fs::write(
        dir.join("ref.fa.fai"),
        format!("1\t{length}\t{header_len}\t{length}\t{}\n", length + 1),
    )
    .expect("fai");
}

fn convert(plant: &Plant, roar: &Path) {
    ensure_convert_binary();
    let status = Command::new(empiroar_bin())
        .args([
            "convert",
            "--from",
            "plink",
            "--bed",
            &plant.bed,
            "--bim",
            &plant.bim,
            "--fam",
            &plant.fam,
            "--reference",
            &plant.fasta,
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
}

fn write_parquet(path: &Path, ids: &[String], phenotype: &[i32], covariate: &[f64]) {
    let mut pheno = df! {
        "person_id" => ids.to_vec(),
        "bt" => phenotype.to_vec(),
    }
    .expect("phenotype frame");
    let pheno_file = fs::File::create(path.join("pheno.parquet")).expect("pheno file");
    ParquetWriter::new(pheno_file)
        .finish(&mut pheno)
        .expect("write pheno");
    let mut cov = df! {
        "person_id" => ids.to_vec(),
        "c1" => covariate.to_vec(),
    }
    .expect("covariate frame");
    let cov_file = fs::File::create(path.join("covar.parquet")).expect("covar file");
    ParquetWriter::new(cov_file)
        .finish(&mut cov)
        .expect("write covar");
}

fn gwas_config(roar: &Path, work: &Path, spa_z_threshold: f64) -> GwasConfig {
    GwasConfig {
        genetic_data_path: roar.to_str().expect("utf8").to_string(),
        phenotype_data_path: work
            .join("pheno.parquet")
            .to_str()
            .expect("utf8")
            .to_string(),
        covariate_data_path: Some(
            work.join("covar.parquet")
                .to_str()
                .expect("utf8")
                .to_string(),
        ),
        output_path: work.join("out").to_str().expect("utf8").to_string(),
        num_threads: 1,
        phenotype_plan: PhenotypePlan::from_requested(Some(vec!["bt".to_string()])),
        block_size: 64,
        phenotype_slicing: empiroar_gwas::run::PhenotypeSlicing::OnePass,
        prefetch_depth: 0,
        prefetch_read_concurrency: 0,
        common_carrier_threshold: 1000,
        variant_list: None,
        variant_list_sources: Vec::new(),
        loco_root_config: empiroar_gwas::loco_offset_repo::LocoRootConfig::default(),
        firth_threshold: 0.0,
        firth_sparse_mac_threshold: 50,
        sample_set_config_file: None,
        cli_sample_sets: Vec::new(),
        min_cell_count_threshold: 25,
        chromosomes: vec!["chr1".to_string()],
        regional_analyses: Vec::new(),
        covariate_list: Some(vec!["c1".to_string()]),
        trait_type: Some("binary".to_string()),
        write_mode: WriteMode::Overwrite,
        annotations: RunAnnotations::default(),
        working_dir: work.join("staging").to_str().expect("utf8").to_string(),
        consistent_test_type_across_sample_sets: false,
        consistent_test_type_mcc_threshold: 5,
        consistent_test_type_mac_threshold: 100,
        consistent_test_type_p_threshold: 0.0,
        consistent_test_type_trigger_mcc: 25,
        fe_score_row_mode: FeScoreRowMode::Off,
        binary_correction: BinaryCorrection::Spa,
        covariate_preflight_auto_remediate: false,
        allow_missing_covariates: false,
        allow_missing_loco_offsets: false,
        spa_pthresh: SPA_PTHRESH,
        spa_z_threshold,
        fet_max_mac: 0,
        fet_max_emcc: 0.0,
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
        case_count_gate: empiroar_core::phenotype::CaseCountGate::off(),
        quantitative_sample_floor: empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(
        ),
    }
}

fn relative_close(got: f64, expected: f64) -> bool {
    if !got.is_finite() || !expected.is_finite() {
        return false;
    }
    (got - expected).abs() / expected.abs().max(1.0) <= REL
}

fn sign_adjusted(expected: f64, tested_allele: &str, alt: &str) -> f64 {
    if tested_allele == alt {
        expected
    } else {
        -expected
    }
}

fn index_rows(rows: &[AssociationResult]) -> HashMap<&str, &AssociationResult> {
    rows.iter()
        .map(|row| (row.variant_phenotype_pair.variant_id.as_str(), row))
        .collect()
}

/// Written `(beta, odds_ratio, score_odds_ratio, neg_log10_p_value)` per
/// variant, from the production record-batch path. `neg_log10_p_value` is
/// `pub(crate)` on the row, so the written column is the one this test reads.
fn written_effects(
    rows: &[AssociationResult],
) -> HashMap<String, (f32, f32, Option<f32>, Option<f64>)> {
    let batch = AssociationResult::populate_record_batch(rows, &gwas_results_schema())
        .expect("materialize written columns");
    let f32_column = |name: &str| {
        batch
            .column_by_name(name)
            .unwrap_or_else(|| panic!("missing column {name}"))
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap_or_else(|| panic!("{name} is not f32"))
            .clone()
    };
    let ids = batch
        .column_by_name("genetic_entity_id")
        .expect("genetic_entity_id")
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("utf8 ids")
        .clone();
    let beta = f32_column("beta");
    let odds_ratio = f32_column("odds_ratio");
    let score_odds_ratio = f32_column("score_odds_ratio");
    let neg_log10_p = batch
        .column_by_name("neg_log10_p_value")
        .expect("neg_log10_p_value")
        .as_any()
        .downcast_ref::<arrow::array::Float64Array>()
        .expect("neg_log10_p_value is f64")
        .clone();
    (0..batch.num_rows())
        .filter(|&i| beta.is_valid(i) && odds_ratio.is_valid(i))
        .map(|i| {
            let score = score_odds_ratio
                .is_valid(i)
                .then(|| score_odds_ratio.value(i));
            let log10p = neg_log10_p.is_valid(i).then(|| neg_log10_p.value(i));
            (
                ids.value(i).to_string(),
                (beta.value(i), odds_ratio.value(i), score, log10p),
            )
        })
        .collect()
}

fn assert_written_odds_ratio(
    written: &HashMap<String, (f32, f32, Option<f32>, Option<f64>)>,
    row: &AssociationResult,
    role: &str,
) {
    let (beta, odds_ratio, score_odds_ratio, _) = written
        .get(&row.variant_phenotype_pair.variant_id)
        .unwrap_or_else(|| panic!("{role} has no written beta / odds_ratio"));
    if row.regression_type == RegressionType::SPA {
        let expected = f64::from(*beta).exp();
        assert!(
            (f64::from(*odds_ratio) - expected).abs() <= 1e-6 * expected,
            "{role} odds_ratio {odds_ratio} vs exp(beta) {expected}"
        );
    } else {
        assert_eq!(
            Some(*odds_ratio),
            *score_odds_ratio,
            "{role} score row keeps exp(U/V)"
        );
    }
}

fn assert_cohort(cohort: &Cohort, work: &Path) {
    let planted = plant(cohort, work);
    assert_eq!(
        planted.dosage_hash, cohort.dosage_hash,
        "dosage hash drifted from the checked-in summary; regenerate with refresh_spa_effects.py"
    );
    assert_eq!(planted.sample_ids.len(), cohort.n);
    let roar = work.join(format!("roar_{}", cohort.seed));
    convert(&planted, &roar);
    write_parquet(
        work,
        &planted.sample_ids,
        &planted.phenotype,
        &planted.covariate,
    );
    let z_gate = empiroar_gwas::vectorized_batch_processor::z_threshold_from_pvalue(SPA_PTHRESH);
    let rows = execute_gwas_analysis(gwas_config(&roar, work, z_gate))
        .expect("gwas")
        .expect("in-memory rows");
    let by_id = index_rows(&rows);
    let written = written_effects(&rows);

    let mut null_p = Vec::new();
    let mut null_from_beta = Vec::new();
    let mut compared_divergent_log10p = false;
    for site in &cohort.sites {
        if site.failed {
            // v1 recorded no accepted disagreements. A future failed row is
            // listed in tests/gwas_field_oracle/README.md and skipped here.
            continue;
        }
        let row = by_id
            .get(site.variant_id.as_str())
            .unwrap_or_else(|| panic!("missing {}", site.variant_id));
        if row.regression_type == RegressionType::FisherExact {
            // Production min-cell gate at 4% cases. A new Fisher route is a
            // fixture change, not a silent skip.
            assert!(
                matches!(
                    site.role.as_str(),
                    "neg_maf05_r1" | "null_maf05_r2" | "neg_maf05_r2"
                ),
                "{} routed to Fisher (min_cell {}); update the accepted list",
                site.role,
                row.table.min_cell_count
            );
            continue;
        }
        assert_written_odds_ratio(&written, row, &site.role);
        let tested = site
            .tested_allele
            .as_deref()
            .unwrap_or_else(|| panic!("{} has no tested allele", site.role));
        let expected_beta_raw = site.beta.expect("expected beta");
        let expected_score_raw = site.score_beta.expect("expected score beta");
        let expected_se = site.se.expect("expected se");
        let expected_log10p = site.log10_p.expect("expected LOG10P");
        let expected_beta = sign_adjusted(expected_beta_raw, tested, &site.alt);
        let expected_score = sign_adjusted(expected_score_raw, tested, &site.alt);
        let (Some(got_beta_f), Some(got_se_f), Some(got_score_f)) =
            (row.beta, row.standard_error, row.score_beta)
        else {
            panic!(
                "{} missing score fields type={:?} kind={:?} beta={:?} se={:?} score={:?} p={} err={:?}",
                site.role,
                row.regression_type,
                row.error_kind,
                row.beta,
                row.standard_error,
                row.score_beta,
                row.p_value,
                row.error_details
            );
        };
        let got_beta = f64::from(got_beta_f);
        let got_se = f64::from(got_se_f);
        let got_score = f64::from(got_score_f);

        let score_z = (got_score / got_se).abs();
        if score_z < z_gate {
            assert_eq!(
                row.regression_type,
                RegressionType::ScoreTest,
                "{} below the default gate",
                site.role
            );
            assert_eq!(row.beta, row.score_beta);
            assert!(
                relative_close(got_se, expected_se),
                "{} se {got_se} vs {expected_se}",
                site.role
            );
            assert!(
                relative_close(got_score, expected_score),
                "{} score_beta {got_score} vs {expected_score}",
                site.role
            );
            assert!(
                relative_close(expected_beta, expected_score),
                "{} expected beta must be the score beta below the gate",
                site.role
            );
            continue;
        }

        assert!(
            relative_close(got_se, expected_se),
            "{} se {got_se} vs {expected_se} type={:?} p={}",
            site.role,
            row.regression_type,
            row.p_value
        );
        assert!(
            relative_close(got_score, expected_score),
            "{} score_beta {got_score} vs {expected_score}",
            site.role
        );
        if row.regression_type == RegressionType::ScoreTest {
            // score_z is already at or above the SPA gate. A ScoreTest row
            // here is an SPA fallback. Comparing beta to score_beta let the
            // earlier support-center bug pass this oracle.
            panic!(
                "{} above the SPA gate but stayed ScoreTest: kind={:?} details={:?}",
                site.role, row.error_kind, row.error_details
            );
        }
        assert_eq!(row.regression_type, RegressionType::SPA, "{}", site.role);
        assert!(
            relative_close(got_beta, expected_beta),
            "{} beta {got_beta} vs {expected_beta} (tested {tested}) type={:?} chi={:?}",
            site.role,
            row.regression_type,
            row.chi_square
        );
        // REGENIE CHISQ is the saddlepoint statistic. The written chi_square
        // is the 1-df chi-square whose tail is the SPA p, so that column is
        // not the comparison. LOG10P is.
        let got_log10p = written
            .get(site.variant_id.as_str())
            .and_then(|(_, _, _, log10p)| *log10p)
            .unwrap_or_else(|| panic!("{} has no written neg_log10_p_value", site.role));
        assert!(
            relative_close(got_log10p, expected_log10p),
            "{} neg_log10_p_value {got_log10p} vs LOG10P {expected_log10p}",
            site.role
        );
        if (expected_beta_raw - expected_score_raw).abs() > 0.0 {
            compared_divergent_log10p = true;
        }
        if row.regression_type == RegressionType::SPA {
            let chi = row.chi_square.expect("chi_square");
            assert!(
                spa_beta_magnitude_matches_chi_square(
                    row.beta.unwrap(),
                    chi,
                    row.standard_error.unwrap()
                ),
                "{} row invariant",
                site.role
            );
            if site.role.starts_with("null_") {
                null_p.push(row.p_value);
                let z = (got_beta / got_se).abs();
                null_from_beta.push(libm::erfc(z / std::f64::consts::SQRT_2).max(1e-308));
            }
        }
    }
    assert!(
        compared_divergent_log10p,
        "seed {} compared no SPA LOG10P on a site whose stored beta and score_beta differ",
        cohort.seed
    );
    if null_p.len() >= 4 {
        let lambda_p = lambda_gc(&null_p);
        let lambda_beta = lambda_gc(&null_from_beta);
        let rel = (lambda_p - lambda_beta).abs() / lambda_beta.abs().max(1.0);
        assert!(
            rel <= 0.05,
            "null lambda from p ({lambda_p}) and from beta/SE ({lambda_beta}) diverged"
        );
    }
}

fn lambda_gc(p_values: &[f64]) -> f64 {
    let mut chi: Vec<f64> = p_values
        .iter()
        .filter(|p| p.is_finite() && **p > 0.0 && **p < 1.0)
        .map(|p| {
            let z = empiroar_gwas::vectorized_batch_processor::z_threshold_from_pvalue(*p);
            z * z
        })
        .collect();
    chi.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = chi[chi.len() / 2];
    mid / 0.454936423119572
}

#[test]
fn spa_effect_oracle_matches_checked_in_summary() {
    let text = fs::read_to_string(fixture_path()).expect("expected_spa_effects.json");
    let expected: Expected = serde_json::from_str(&text).expect("parse");
    assert_eq!(expected.cohorts.len(), 2);
    let work = TempDir::new().expect("temp");
    for cohort in &expected.cohorts {
        assert_cohort(cohort, work.path());
    }
}
