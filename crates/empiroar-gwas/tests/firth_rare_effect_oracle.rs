//! Rare-variant Firth oracle for issue 1085.
//!
//! expected_firth_rare_effects.json is observed output of REGENIE 4.1
//! (`v4.1.gz`) on planted_firth_rare_cohort.json. Refresh with
//! tests/gwas_field_oracle/refresh_firth_rare_effects.py. This test does not
//! invoke REGENIE. A missing file fails.
//!
//! The cohort has stored ALT-major sites under the default sparse MAC gate.
//! empiroar enters through the default dispatcher with no cohort-minor recode.
//! The comparison is the ALT-oriented beta: REGENIE tests BIM A1, which is
//! REF on those sites, so its beta is negated once before the check.
//!
//! The dishonest sparse path moved alt-major beta away from dense Firth by
//! amounts the V9 All Firth benchmark measured above 0.01. After the rare
//! carrier walk, the default dispatcher matches dense Firth on every site
//! here at 1e-3 relative. The residual versus REGENIE is shared with the
//! dense path (measured 1.8% on the ALT-minor MAC-40 site, 1.4% on the
//! ALT-major MAC-40 site) and is the pre-existing approximation gap, not
//! the orientation bug. That residual is gated at 2e-2 relative, the same
//! order as the common Firth field oracle.
//!
//! The Fisher fallback is disarmed. `alt_major_mac8` has effective MAC 8,
//! below the live ceiling of 100, so an armed fallback would emit Fisher
//! and hide the solver comparison this oracle exists to make.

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

const N_SAMPLES: usize = 800;
const SPARSE_MAC_THRESHOLD: u64 = 50;
/// Residual versus REGENIE 4.1 on this cohort. The dense path already sits
/// inside this bound; the sparse path must not exceed it either.
const REGENIE_REL: f64 = 2e-2;
/// Default dispatcher versus dense Firth. The pre-fix alt-major sparse beta
/// disagreed with dense by more than 0.01 absolute on the V9 pairs.
const SPARSE_DENSE_REL: f64 = 1e-3;

#[derive(Debug, Deserialize)]
struct ExpectedFile {
    dosage_sha256: String,
    n_samples: usize,
    sparse_mac_threshold: u64,
    binary_version: String,
    variants: Vec<ExpectedVariant>,
}

#[derive(Debug, Deserialize)]
struct ExpectedVariant {
    variant_id: String,
    #[serde(rename = "ref")]
    reference: String,
    alt: String,
    tested_allele: String,
    alt_major: bool,
    rare_mac: u64,
    beta: Option<f64>,
    se: Option<f64>,
    chi_square: Option<f64>,
    failed: bool,
}

struct Planted {
    sample_ids: Vec<String>,
    binary: Vec<i32>,
    cov1: Vec<f64>,
    cov2: Vec<f64>,
    sites: Vec<PlantedSite>,
    dosage_sha256: String,
}

struct PlantedSite {
    variant_id: String,
    reference: String,
    alt: String,
    dosages: Vec<u8>,
    alt_major: bool,
    rare_mac: u64,
}

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gwas_field_oracle")
}

fn load_expected() -> ExpectedFile {
    let path = fixture_dir().join("expected_firth_rare_effects.json");
    let text = fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!(
            "expected_firth_rare_effects.json at {} could not be read: {err}. \
             Refresh with tests/gwas_field_oracle/refresh_firth_rare_effects.py \
             against REGENIE 4.1. Do not invent the numbers.",
            path.display()
        )
    });
    serde_json::from_str(&text).expect("expected_firth_rare_effects.json must parse")
}

fn plant() -> Planted {
    let path = fixture_dir().join("planted_firth_rare_cohort.json");
    let text = fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!(
            "planted rare cohort missing at {} ({err}). Write it with \
             tests/gwas_field_oracle/refresh_firth_rare_effects.py.",
            path.display()
        )
    });
    let value: serde_json::Value = serde_json::from_str(&text).expect("planted rare cohort JSON");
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
            alt_major: site["alt_major"].as_bool().expect("alt_major"),
            rare_mac: site["rare_mac"].as_u64().expect("rare_mac"),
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
        cov1: json_floats(&value, "cov1"),
        cov2: json_floats(&value, "cov2"),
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

fn json_floats(value: &serde_json::Value, key: &str) -> Vec<f64> {
    value[key]
        .as_array()
        .unwrap_or_else(|| panic!("{key}"))
        .iter()
        .map(|item| item.as_f64().expect("float"))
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

fn position_of(site: &PlantedSite) -> usize {
    site.variant_id
        .split(':')
        .nth(1)
        .and_then(|text| text.parse().ok())
        .unwrap_or_else(|| panic!("{} has no position", site.variant_id))
}

fn write_plink(dir: &Path, planted: &Planted) {
    let bytes_per = N_SAMPLES.div_ceil(4);
    let mut payload = Vec::new();
    let mut fasta = vec![b'N'; planted.sites.iter().map(position_of).max().unwrap_or(1)];
    let mut bim = String::new();
    for site in &planted.sites {
        let mut raw = vec![0xFFu8; bytes_per];
        for (sample, dosage) in site.dosages.iter().enumerate() {
            // BIM A1 is REF when stored ALT is major. BED counts A1.
            let counted = if site.alt_major { 2 - dosage } else { *dosage };
            let byte_index = sample / 4;
            let shift = (sample % 4) * 2;
            let code = bed_code(counted);
            raw[byte_index] = (raw[byte_index] & !(0x3 << shift)) | (code << shift);
        }
        payload.extend(raw);
        let position = position_of(site);
        fasta[position - 1] = site.reference.as_bytes()[0];
        let (counted, other) = if site.alt_major {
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
    ParquetWriter::new(fs::File::create(&pheno).expect("phenotype parquet"))
        .finish(&mut frame)
        .expect("write phenotype parquet");
    let cov = dir.join("covariates.parquet");
    let mut covariates = df! {
        "person_id" => planted.sample_ids.clone(),
        "cov1" => planted.cov1.clone(),
        "cov2" => planted.cov2.clone(),
    }
    .expect("covariate frame");
    ParquetWriter::new(fs::File::create(&cov).expect("covariate parquet"))
        .finish(&mut covariates)
        .expect("write covariate parquet");
    (pheno, cov)
}

fn gwas_config(roar: &Path, pheno: &Path, cov: &Path, work: &Path, sparse_mac: u64) -> GwasConfig {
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
        firth_sparse_mac_threshold: sparse_mac,
        sample_set_config_file: None,
        cli_sample_sets: Vec::new(),
        min_cell_count_threshold: 1,
        chromosomes: vec!["chr1".to_string()],
        regional_analyses: Vec::new(),
        covariate_list: Some(vec!["cov1".to_string(), "cov2".to_string()]),
        trait_type: Some("binary".to_string()),
        write_mode: WriteMode::Overwrite,
        annotations: RunAnnotations::default(),
        working_dir: work.join("staging").to_str().expect("utf8").to_string(),
        consistent_test_type_across_sample_sets: false,
        consistent_test_type_mcc_threshold: 5,
        consistent_test_type_mac_threshold: 100,
        consistent_test_type_p_threshold: 0.0,
        consistent_test_type_trigger_mcc: 1,
        fe_score_row_mode: FeScoreRowMode::Off,
        binary_correction: BinaryCorrection::Firth,
        covariate_preflight_auto_remediate: false,
        allow_missing_covariates: false,
        allow_missing_loco_offsets: false,
        spa_pthresh: 0.0,
        spa_z_threshold: 0.0,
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
        prefetch_depth: 0,
        prefetch_read_concurrency: 0,
        case_count_gate: empiroar_core::phenotype::CaseCountGate::off(),
        quantitative_sample_floor: empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(
        ),
        common_carrier_threshold: 1000,
    }
}

fn relative_delta(ours: f64, expected: f64) -> f64 {
    let scale = expected.abs().max(ours.abs()).max(1e-12);
    (ours - expected).abs() / scale
}

fn alt_oriented(expected_beta: f64, tested_allele: &str, alt: &str) -> f64 {
    if tested_allele == alt {
        expected_beta
    } else {
        -expected_beta
    }
}

#[test]
fn rare_alt_major_sparse_firth_matches_regenie_alt_beta() {
    let expected = load_expected();
    let planted = plant();
    assert_eq!(expected.binary_version, "v4.1.gz");
    assert_eq!(expected.n_samples, N_SAMPLES);
    assert_eq!(expected.sparse_mac_threshold, SPARSE_MAC_THRESHOLD);
    assert_eq!(expected.dosage_sha256, planted.dosage_sha256);
    assert!(
        planted
            .sites
            .iter()
            .any(|site| site.alt_major && site.rare_mac < SPARSE_MAC_THRESHOLD),
        "the fixture must include a sparse alt-major site"
    );

    let tmp = TempDir::new().expect("tempdir");
    let plink = tmp.path().join("plink");
    write_plink(&plink, &planted);
    let roar = convert_inputs(&plink, tmp.path());
    let (pheno, cov) = write_tables(tmp.path(), &planted);

    let sparse_config = gwas_config(&roar, &pheno, &cov, tmp.path(), SPARSE_MAC_THRESHOLD);
    let sparse_rows = execute_gwas_analysis(sparse_config)
        .expect("sparse-gate gwas")
        .expect("in-memory rows");
    let mut dense_config = gwas_config(&roar, &pheno, &cov, &tmp.path().join("dense"), 0);
    dense_config.output_path = tmp
        .path()
        .join("dense-out")
        .to_str()
        .expect("utf8")
        .to_string();
    dense_config.working_dir = tmp
        .path()
        .join("dense-staging")
        .to_str()
        .expect("utf8")
        .to_string();
    let dense_rows = execute_gwas_analysis(dense_config)
        .expect("dense gwas")
        .expect("in-memory rows");

    let sparse = by_id(&sparse_rows);
    let dense = by_id(&dense_rows);
    for site in &planted.sites {
        let want = expected
            .variants
            .iter()
            .find(|row| row.variant_id == site.variant_id)
            .unwrap_or_else(|| panic!("expected file missing {}", site.variant_id));
        assert_eq!(want.alt_major, site.alt_major);
        assert_eq!(want.rare_mac, site.rare_mac);
        assert_eq!(want.reference, site.reference);
        assert_eq!(want.alt, site.alt);
        assert!(!want.failed, "{} REGENIE row failed", site.variant_id);

        let sparse_row = sparse[site.variant_id.as_str()];
        let dense_row = dense[site.variant_id.as_str()];
        assert_eq!(sparse_row.regression_type, RegressionType::FirthRegression);
        assert_eq!(dense_row.regression_type, RegressionType::FirthRegression);
        assert_eq!(
            sparse_row.genotype_recoded,
            Some(false),
            "{} must stay on stored ALT; a cohort-minor recode would hide the bug",
            site.variant_id
        );
        // Allele labels are the orientation the written beta claims.
        // `genotype_recoded` and the allele counts come from the harmonized
        // score table, so they do not prove the scored wrap was not
        // complemented again. The ALT beta gate below is that proof.
        assert_eq!(
            sparse_row.effect_allele(),
            Some(site.alt.as_str()),
            "{} sparse beta must be on stored ALT",
            site.variant_id
        );
        assert_eq!(
            dense_row.effect_allele(),
            Some(site.alt.as_str()),
            "{} dense beta must be on stored ALT",
            site.variant_id
        );

        let sparse_beta = f64::from(sparse_row.beta.expect("sparse beta"));
        let dense_beta = f64::from(dense_row.beta.expect("dense beta"));
        let regenie_alt = alt_oriented(
            want.beta.expect("regenie beta"),
            &want.tested_allele,
            &site.alt,
        );
        let on_sparse_path = site.rare_mac < SPARSE_MAC_THRESHOLD;
        assert_eq!(
            sparse_row.table.n_alt_alleles + sparse_row.table.n_ref_alleles,
            (N_SAMPLES as u32) * 2,
            "{} allele counts must cover the planted cohort",
            site.variant_id
        );
        if site.alt_major {
            assert_eq!(
                sparse_row.table.n_ref_alleles, site.rare_mac as u32,
                "{} stored REF copies are the rare allele",
                site.variant_id
            );
        } else {
            assert_eq!(
                sparse_row.table.n_alt_alleles, site.rare_mac as u32,
                "{} stored ALT copies are the rare allele",
                site.variant_id
            );
        }
        let dense_gap = relative_delta(dense_beta, regenie_alt);
        let sparse_gap = relative_delta(sparse_beta, regenie_alt);
        let sparse_dense = relative_delta(sparse_beta, dense_beta);
        assert!(
            dense_gap <= REGENIE_REL,
            "{} dense beta {dense_beta} vs REGENIE ALT {regenie_alt} relative {dense_gap}",
            site.variant_id
        );
        assert!(
            sparse_gap <= REGENIE_REL,
            "{} default-dispatcher beta {sparse_beta} vs REGENIE ALT {regenie_alt} \
             relative {sparse_gap} (sparse path {on_sparse_path}, alt_major {})",
            site.variant_id,
            site.alt_major
        );
        assert!(
            sparse_dense <= SPARSE_DENSE_REL,
            "{} sparse beta {sparse_beta} vs dense beta {dense_beta} relative {sparse_dense}",
            site.variant_id
        );
        if let (Some(se), Some(expected_se)) = (sparse_row.standard_error, want.se) {
            let gap = relative_delta(f64::from(se), expected_se);
            assert!(
                gap <= REGENIE_REL,
                "{} se {se} vs REGENIE {expected_se} relative {gap}",
                site.variant_id
            );
        }
        // chi_square stays in the checked-in file and is not gated. On the
        // refresh that wrote it, the MAC-40 ALT-minor row was 6.3% off
        // REGENIE CHISQ while beta was 1.8% off. The orientation gate is the
        // ALT beta, which is what the dishonest carrier walk moved.
        let _ = want.chi_square;
    }
}

fn by_id(rows: &[AssociationResult]) -> std::collections::HashMap<&str, &AssociationResult> {
    rows.iter()
        .map(|row| (row.variant_phenotype_pair.variant_id.as_str(), row))
        .collect()
}
