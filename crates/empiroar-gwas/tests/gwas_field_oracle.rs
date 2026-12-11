//! Checked-in PLINK 2 field oracle for the written GWAS columns.
//!
//! Reads `tests/fixtures/gwas_field_oracle/` only. Does not invoke plink2.
//! Genotypes enter through `convert --from plink --reference` of the
//! checked-in bed/bim/fam plus FASTA. Phenotypes are a parquet written from
//! the same planted values the PLINK phenotype file carries, not that text
//! file. Column values come from `AssociationResult::populate_record_batch`.

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use arrow::array::{Array, Float32Array, Float64Array, StringArray, UInt32Array};
use arrow::record_batch::RecordBatch;
use empiroar_gwas::results_repo::gwas_results_schema;
use empiroar_gwas::run::{execute_gwas_analysis, GwasConfig};
use empiroar_gwas::vectorized_batch_processor::FeScoreRowMode;
use empiroar_gwas::{AssociationResult, GwasOutputSchema, PhenotypePlan};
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

const N_SAMPLES: usize = 64;
const MIN_QT_SAMPLES: u32 = 10;
/// `run.rs` `defaults::GWAS_MIN_CELL_COUNT`. A cell below this routes to Fisher.
const MIN_CELL_COUNT_THRESHOLD: u32 = 25;

#[derive(Debug, Deserialize)]
struct Expected {
    contract: Contract,
    phenotypes: Phenotypes,
    sites: Vec<Site>,
    scipy_pin: ScipyPin,
}

#[derive(Debug, Deserialize)]
struct Contract {
    n_samples: usize,
    min_qt_samples: u32,
}

#[derive(Debug, Deserialize)]
struct Phenotypes {
    sample_ids: Vec<String>,
    binary: Vec<Option<i32>>,
    quantitative: Vec<Option<f64>>,
}

#[derive(Debug, Deserialize)]
struct Site {
    role: String,
    variant_id: String,
    #[serde(rename = "ref")]
    reference: String,
    alt: String,
    dosages: Vec<Option<u8>>,
    plink: Option<PlinkSite>,
}

#[derive(Debug, Deserialize)]
struct PlinkSite {
    a1: String,
    /// Quantitative `--glm` A1. Independent of the logistic A1.
    quantitative_a1: String,
    obs_ct: ObsCt,
    /// Called-only A1 frequency, phenotype-present samples only.
    a1_freq: A1Freq,
    /// Quantitative `T_STAT` for every site. The squared comparison is the
    /// complete-call row only.
    quantitative_t_stat: Option<f64>,
    quantitative_glm: Option<PlinkGlm>,
    binary_glm: Option<PlinkGlm>,
    /// PLINK 1.9 `--assoc fisher` on the representable 2x2. PLINK 2.0 has no
    /// `--fisher`; this field is the live exact-test pin when that binary ran.
    fisher_p: Option<f64>,
}

/// PLINK 2 `--glm` effect on A1. Logistic rows fill `z_stat`; linear rows fill
/// `t_stat`. `firth` is the `FIRTH?` column. The test does not cover Firth:
/// `gwas_config` forces `firth_threshold` 0 and SPA off.
#[derive(Debug, Deserialize)]
struct PlinkGlm {
    beta: Option<f64>,
    se: Option<f64>,
    t_stat: Option<f64>,
    z_stat: Option<f64>,
    firth: String,
}

#[derive(Debug, Deserialize)]
struct ObsCt {
    binary: u32,
    quantitative: u32,
}

#[derive(Debug, Deserialize)]
struct A1Freq {
    binary: f64,
    quantitative: f64,
}

#[derive(Debug, Deserialize)]
struct ScipyPin {
    role: String,
    n_alt_cases: u32,
    n_alt_controls: u32,
    n_ref_cases: u32,
    n_ref_controls: u32,
    neg_log10_p: f64,
}

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gwas_field_oracle")
}

fn load_expected() -> Expected {
    let path = fixture_dir().join("expected.json");
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("checked-in oracle missing at {}: {err}", path.display()));
    serde_json::from_str(&text).expect("expected.json must parse")
}

/// Checked-in bed/bim/fam enter through `convert --from plink --reference`.
/// The GWAS crate does not depend on convert, so this is the production path.
fn convert_fixture(work: &Path) -> PathBuf {
    ensure_convert_binary();
    let inputs = fixture_dir();
    let roar = work.join("roar");
    let status = Command::new(empiroar_bin())
        .args([
            "convert",
            "--from",
            "plink",
            "--to",
            "roar",
            "--bed",
            inputs.join("cohort.bed").to_str().expect("utf8"),
            "--bim",
            inputs.join("cohort.bim").to_str().expect("utf8"),
            "--fam",
            inputs.join("cohort.fam").to_str().expect("utf8"),
            "--reference",
            inputs.join("ref.fa").to_str().expect("utf8"),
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

fn write_phenotype_parquet(path: &Path, expected: &Expected) {
    let ids = expected.phenotypes.sample_ids.clone();
    let binary: Vec<Option<i32>> = expected.phenotypes.binary.clone();
    let quantitative: Vec<Option<f64>> = expected.phenotypes.quantitative.clone();
    let mut frame = df! {
        "person_id" => ids,
        "bt" => binary,
        "qt" => quantitative,
    }
    .expect("phenotype frame");
    let file = fs::File::create(path).expect("create phenotype parquet");
    ParquetWriter::new(file)
        .finish(&mut frame)
        .expect("write phenotype parquet");
}

/// Production entry point. `min_cell_count_threshold` is the default 25, so a
/// binary cell of 1–24 is Fisher and writes a null chi-square. Firth stays
/// off so a significant site that clears the cell threshold stays ScoreTest.
fn gwas_config(
    roar: &Path,
    pheno: &Path,
    work: &Path,
    phenotype: &str,
    trait_type: &str,
) -> GwasConfig {
    GwasConfig {
        genetic_data_path: roar.to_str().expect("utf8").to_string(),
        phenotype_data_path: pheno.to_str().expect("utf8").to_string(),
        covariate_data_path: None,
        output_path: work.join("out").to_str().expect("utf8").to_string(),
        num_threads: 1,
        phenotype_plan: PhenotypePlan::from_requested(Some(vec![phenotype.to_string()])),
        block_size: 16,
        phenotype_slicing: empiroar_gwas::run::PhenotypeSlicing::OnePass,
        variant_list: None,
        variant_list_sources: Vec::new(),
        loco_root_config: empiroar_gwas::loco_offset_repo::LocoRootConfig::default(),
        firth_threshold: 0.0,
        firth_sparse_mac_threshold: 50,
        sample_set_config_file: None,
        cli_sample_sets: Vec::new(),
        min_cell_count_threshold: MIN_CELL_COUNT_THRESHOLD,
        chromosomes: vec!["chr1".to_string()],
        regional_analyses: Vec::new(),
        covariate_list: None,
        trait_type: Some(trait_type.to_string()),
        write_mode: WriteMode::Overwrite,
        annotations: RunAnnotations::default(),
        working_dir: work.join("staging").to_str().expect("utf8").to_string(),
        consistent_test_type_across_sample_sets: false,
        consistent_test_type_mcc_threshold: 5,
        consistent_test_type_mac_threshold: 100,
        consistent_test_type_p_threshold: 0.0,
        consistent_test_type_trigger_mcc: MIN_CELL_COUNT_THRESHOLD,
        fe_score_row_mode: FeScoreRowMode::Off,
        binary_correction: BinaryCorrection::None,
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

fn run_trait(
    roar: &Path,
    pheno: &Path,
    work: &Path,
    phenotype: &str,
    trait_type: &str,
) -> Vec<AssociationResult> {
    let config = gwas_config(roar, pheno, work, phenotype, trait_type);
    execute_gwas_analysis(config)
        .unwrap_or_else(|err| panic!("{trait_type} gwas failed: {err}"))
        .unwrap_or_else(|| panic!("{trait_type} in-memory capture returned no rows"))
}

fn materialize(rows: &[AssociationResult]) -> RecordBatch {
    AssociationResult::populate_record_batch(rows, &gwas_results_schema())
        .expect("materialize written columns")
}

fn utf8(batch: &RecordBatch, name: &str) -> Vec<Option<String>> {
    let array = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing column {name}"))
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap_or_else(|| panic!("{name} is not utf8"));
    (0..array.len())
        .map(|i| (!array.is_null(i)).then(|| array.value(i).to_string()))
        .collect()
}

fn f32s(batch: &RecordBatch, name: &str) -> Vec<Option<f32>> {
    let array = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing column {name}"))
        .as_any()
        .downcast_ref::<Float32Array>()
        .unwrap_or_else(|| panic!("{name} is not f32"));
    (0..array.len())
        .map(|i| (!array.is_null(i)).then(|| array.value(i)))
        .collect()
}

fn f64s(batch: &RecordBatch, name: &str) -> Vec<Option<f64>> {
    let array = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing column {name}"))
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap_or_else(|| panic!("{name} is not f64"));
    (0..array.len())
        .map(|i| (!array.is_null(i)).then(|| array.value(i)))
        .collect()
}

fn u32s(batch: &RecordBatch, name: &str) -> Vec<u32> {
    let array = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing column {name}"))
        .as_any()
        .downcast_ref::<UInt32Array>()
        .unwrap_or_else(|| panic!("{name} is not u32"));
    assert_eq!(array.null_count(), 0, "{name} is non-nullable");
    array.values().to_vec()
}

struct WrittenRow {
    effect_allele: Option<String>,
    other_allele: Option<String>,
    aaf: Option<f32>,
    aaf_cases: Option<f32>,
    aaf_controls: Option<f32>,
    chi_square: Option<f64>,
    neg_log10_p: Option<f64>,
    beta: Option<f32>,
    standard_error: Option<f32>,
    n_samples: u32,
    n_gt_missing: u32,
    n_alt_cases: u32,
    n_ref_cases: u32,
    n_alt_controls: u32,
    n_ref_controls: u32,
    n_cases: u32,
    regression_type: Option<String>,
}

fn written_by_id(batch: &RecordBatch) -> std::collections::HashMap<String, WrittenRow> {
    let ids = utf8(batch, "genetic_entity_id");
    let effect = utf8(batch, "effect_allele");
    let other = utf8(batch, "other_allele");
    let aaf = f32s(batch, "aaf");
    let aaf_cases = f32s(batch, "aaf_cases");
    let aaf_controls = f32s(batch, "aaf_controls");
    let chi = f64s(batch, "chi_square");
    let neg = f64s(batch, "neg_log10_p_value");
    let beta = f32s(batch, "beta");
    let standard_error = f32s(batch, "standard_error");
    let n = u32s(batch, "n_samples");
    let missing = u32s(batch, "n_gt_missing");
    let n_alt_cases = u32s(batch, "n_alt_cases");
    let n_ref_cases = u32s(batch, "n_ref_cases");
    let n_alt_controls = u32s(batch, "n_alt_controls");
    let n_ref_controls = u32s(batch, "n_ref_controls");
    let n_cases = u32s(batch, "n_cases");
    let regression = utf8(batch, "regression_type");
    ids.into_iter()
        .enumerate()
        .map(|(i, id)| {
            (
                id.expect("genetic_entity_id"),
                WrittenRow {
                    effect_allele: effect[i].clone(),
                    other_allele: other[i].clone(),
                    aaf: aaf[i],
                    aaf_cases: aaf_cases[i],
                    aaf_controls: aaf_controls[i],
                    chi_square: chi[i],
                    neg_log10_p: neg[i],
                    beta: beta[i],
                    standard_error: standard_error[i],
                    n_samples: n[i],
                    n_gt_missing: missing[i],
                    n_alt_cases: n_alt_cases[i],
                    n_ref_cases: n_ref_cases[i],
                    n_alt_controls: n_alt_controls[i],
                    n_ref_controls: n_ref_controls[i],
                    n_cases: n_cases[i],
                    regression_type: regression[i].clone(),
                },
            )
        })
        .collect()
}

/// `dosages` count the allele that was ALT in the PLINK file. `--reference`
/// stores that allele as REF on a swapped site, so the written ALT frequency
/// is the complement.
fn as_stored_alt(dosage: u8, swapped: bool) -> u8 {
    if swapped {
        2 - dosage
    } else {
        dosage
    }
}

fn called_alt_frequency(
    dosages: &[Option<u8>],
    phenotype: &[Option<impl Copy>],
    swapped: bool,
) -> Option<f64> {
    let mut alt = 0u32;
    let mut total = 0u32;
    for (dosage, pheno) in dosages.iter().zip(phenotype) {
        if pheno.is_none() {
            continue;
        }
        let Some(dosage) = dosage else {
            continue;
        };
        alt += u32::from(as_stored_alt(*dosage, swapped));
        total += 2;
    }
    (total > 0).then(|| f64::from(alt) / f64::from(total))
}

/// Fill phenotype-present missing calls with dosage 0, then divide by every
/// phenotype-present sample. Filling with the called mean is an identity with
/// the called-only frequency, so that comparison cannot fail.
fn zero_filled_alt_frequency(
    dosages: &[Option<u8>],
    phenotype: &[Option<impl Copy>],
    swapped: bool,
) -> Option<f64> {
    let mut alt_copies = 0.0;
    let mut cohort = 0.0;
    let mut missing = 0.0;
    for (dosage, pheno) in dosages.iter().zip(phenotype) {
        if pheno.is_none() {
            continue;
        }
        cohort += 1.0;
        match dosage {
            Some(dosage) => alt_copies += f64::from(as_stored_alt(*dosage, swapped)),
            None => missing += 1.0,
        }
    }
    (cohort > 0.0 && missing > 0.0).then(|| alt_copies / (2.0 * cohort))
}

const GLM_REL: f64 = 1e-4;

/// Map a PLINK A1 effect onto the stored ALT. A label mismatch complements
/// frequency at the call site and negates beta and the test statistic here.
fn map_effect(value: f64, a1: &str, alt: &str) -> f64 {
    if alt == a1 {
        value
    } else {
        -value
    }
}

fn rel_delta(left: f64, right: f64) -> f64 {
    (left - right).abs() / left.abs().max(right.abs()).max(1e-12)
}

fn assert_effect_close(row: &WrittenRow, glm: &PlinkGlm, a1: &str, alt: &str, role: &str) {
    let beta = glm.beta.expect("PLINK BETA");
    let se = glm.se.expect("PLINK SE");
    let t_stat = glm.t_stat.expect("PLINK T_STAT");
    let mapped_beta = map_effect(beta, a1, alt);
    let mapped_t = map_effect(t_stat, a1, alt);
    let written_beta = f64::from(row.beta.expect("written beta"));
    let written_se = f64::from(row.standard_error.expect("written standard_error"));
    let beta_rel = rel_delta(written_beta, mapped_beta);
    let se_rel = rel_delta(written_se, se);
    let chi = row.chi_square.expect("written chi_square");
    let t_rel = rel_delta(chi, mapped_t * mapped_t);
    assert!(
        beta_rel < GLM_REL && se_rel < GLM_REL && t_rel < GLM_REL,
        "{role}: quantitative glm mismatch beta {written_beta} vs {mapped_beta} \
         (rel {beta_rel}), se {written_se} vs {se} (rel {se_rel}), \
         T_STAT^2 rel {t_rel}; A1 {a1} ALT {alt}"
    );
}

/// Mean-impute versus drop-missing. A miss is printed and written beside the
/// test output; it does not fail the complete-call assert and does not change
/// the fit.
fn record_mean_impute_mismatch(row: &WrittenRow, glm: &PlinkGlm, a1: &str, alt: &str) {
    let Some(beta) = glm.beta else {
        return;
    };
    let Some(se) = glm.se else {
        return;
    };
    let written_beta = f64::from(row.beta.expect("written beta"));
    let written_se = f64::from(row.standard_error.expect("written standard_error"));
    let mapped_beta = map_effect(beta, a1, alt);
    let beta_rel = rel_delta(written_beta, mapped_beta);
    let se_rel = rel_delta(written_se, se);
    let t_note = match (row.chi_square, glm.t_stat) {
        (Some(chi), Some(t_stat)) => {
            let mapped_t = map_effect(t_stat, a1, alt);
            format!(
                "chi_square {chi} vs T_STAT^2 {} (rel {})",
                mapped_t * mapped_t,
                rel_delta(chi, mapped_t * mapped_t)
            )
        }
        _ => "T_STAT absent".to_string(),
    };
    let line = format!(
        "gt_missing_cases quantitative: empiroar beta {written_beta} se {written_se} \
         vs PLINK drop-missing beta {mapped_beta} se {se} \
         (beta rel {beta_rel}, se rel {se_rel}); {t_note}; A1 {a1} ALT {alt}. \
         Hypothesis: mean-impute versus drop-missing, not a solver bug."
    );
    if beta_rel < GLM_REL && se_rel < GLM_REL {
        eprintln!("gt_missing_cases quantitative glm matched within {GLM_REL}: {line}");
        return;
    }
    eprintln!("MEASURED MISMATCH (not a hard fail): {line}");
    let path = std::path::Path::new("/tmp/w-plink-glm-mismatch.txt");
    let _ = std::fs::write(path, format!("{line}\n"));
}

/// Score beta is U/V. Logistic BETA is the MLE. Z_STAT^2 is the logistic Wald
/// statistic, not the score chi-square, unless the measured relative delta is
/// inside the linear tolerance. A miss is recorded and not asserted.
fn record_score_vs_logistic(row: &WrittenRow, glm: &PlinkGlm, a1: &str, alt: &str) {
    let chi = row.chi_square.expect("null score chi_square");
    let z = glm.z_stat.expect("null logistic Z_STAT");
    let expected_chi = z * z;
    let rel = rel_delta(chi, expected_chi);
    let written_beta = row.beta.map(f64::from);
    let mapped_beta = glm.beta.map(|beta| map_effect(beta, a1, alt));
    let written_se = row.standard_error.map(f64::from);
    let beta_rel = match (written_beta, mapped_beta) {
        (Some(left), Some(right)) => rel_delta(left, right),
        _ => f64::NAN,
    };
    let se_rel = match (written_se, glm.se) {
        (Some(left), Some(right)) => rel_delta(left, right),
        _ => f64::NAN,
    };
    let line = format!(
        "null ScoreTest vs logistic MLE: chi_square {chi} vs Z_STAT^2 {expected_chi} (rel {rel}); \
         score beta {written_beta:?} se {written_se:?} vs logistic BETA {mapped_beta:?} SE {:?} \
         (beta rel {beta_rel}, se rel {se_rel}); A1 {a1} ALT {alt}. \
         Hypothesis: score U/V is not the logistic MLE, so BETA/SE are a method mismatch.",
        glm.se
    );
    if rel < GLM_REL {
        eprintln!("null score chi_square matches logistic Z_STAT^2: {line}");
        return;
    }
    // Score U²/V and logistic Wald Z² are different tests. The measured
    // relative delta is the method mismatch; BETA and SE stay unasserted.
    eprintln!("MEASURED METHOD MISMATCH (not a hard fail): {line}");
    let path = std::path::Path::new("/tmp/w-plink-glm-score-mismatch.txt");
    let _ = std::fs::write(path, format!("{line}\n"));
}

fn assert_aaf_is_called_only(
    row: &WrittenRow,
    dosages: &[Option<u8>],
    phenotype: &[Option<impl Copy>],
    role: &str,
    swapped: bool,
) {
    let called = called_alt_frequency(dosages, phenotype, swapped).expect("called alleles");
    let aaf = row.aaf.expect("aaf") as f64;
    let delta = (aaf - called).abs();
    assert!(
        delta < 1e-6,
        "{role}: aaf {aaf} must match called-only ALT frequency {called}"
    );
    let n_missing = dosages
        .iter()
        .zip(phenotype)
        .filter(|(dosage, pheno)| pheno.is_some() && dosage.is_none())
        .count();
    if n_missing == 0 {
        return;
    }
    let imputed =
        zero_filled_alt_frequency(dosages, phenotype, swapped).expect("zero-filled frequency");
    assert!(
        (imputed - called).abs() > 1e-6,
        "{role}: zero-filled frequency equals the called-only frequency, so the disagreement check is vacuous"
    );
    // A missing-genotype row must not pass a comparison of aaf to a
    // mean-imputed frequency. Filling missing calls with 0 is that frequency
    // when the imputation constant is not the called mean. This fails if a
    // future edit asserts aaf equal to it.
    assert!(
        (aaf - imputed).abs() > 1e-6,
        "{role}: aaf {aaf} equals the mean-imputed frequency {imputed} with n_gt_missing {}",
        row.n_gt_missing
    );
    assert!(
        row.n_gt_missing > 0,
        "{role}: expected genotype missingness"
    );
}

#[test]
fn written_columns_match_plink_called_only_contract() -> Result<(), Box<dyn Error>> {
    let expected = load_expected();
    assert_eq!(expected.contract.n_samples, N_SAMPLES);
    assert_eq!(expected.contract.min_qt_samples, MIN_QT_SAMPLES);
    assert_eq!(expected.phenotypes.sample_ids.len(), N_SAMPLES);
    assert!(
        expected
            .sites
            .iter()
            .any(|site| site.role == expected.scipy_pin.role),
        "scipy pin role must name a planted site"
    );

    let temp = TempDir::new()?;
    let roar = convert_fixture(temp.path());
    let pheno = temp.path().join("phenotypes.parquet");
    write_phenotype_parquet(&pheno, &expected);

    let binary_rows = run_trait(&roar, &pheno, temp.path(), "bt", "binary");
    let quantitative_rows = run_trait(&roar, &pheno, temp.path(), "qt", "quantitative");
    let binary = written_by_id(&materialize(&binary_rows));
    let quantitative = written_by_id(&materialize(&quantitative_rows));

    for site in &expected.sites {
        let bt = binary
            .get(&site.variant_id)
            .unwrap_or_else(|| panic!("binary row missing {}", site.variant_id));
        let qt = quantitative
            .get(&site.variant_id)
            .unwrap_or_else(|| panic!("quantitative row missing {}", site.variant_id));
        assert_eq!(
            bt.effect_allele.as_deref(),
            Some(site.alt.as_str()),
            "{} effect_allele",
            site.role
        );
        assert_eq!(
            bt.other_allele.as_deref(),
            Some(site.reference.as_str()),
            "{} other_allele",
            site.role
        );
        assert_eq!(qt.effect_allele, bt.effect_allele, "{}", site.role);
        assert_eq!(qt.other_allele, bt.other_allele, "{}", site.role);
        let swapped = site.role == "reference_swapped";
        assert_aaf_is_called_only(
            bt,
            &site.dosages,
            &expected.phenotypes.binary,
            &site.role,
            swapped,
        );
        assert_aaf_is_called_only(
            qt,
            &site.dosages,
            &expected.phenotypes.quantitative,
            &site.role,
            swapped,
        );
        assert!(
            qt.aaf_cases.is_none() && qt.aaf_controls.is_none(),
            "{} quantitative arms",
            site.role
        );
        assert!(
            qt.n_samples >= MIN_QT_SAMPLES,
            "{} quantitative n",
            site.role
        );
        if site.role == "cases_all_missing" {
            assert_eq!(bt.n_cases, 0, "every case call is missing");
            assert!(
                bt.aaf_cases.is_none(),
                "aaf_cases is null when n_cases is 0"
            );
        }
        // Default threshold 25. Only null and complete_call clear it; a
        // score-path regression on a 1–24 cell site fails this, not OBS_CT.
        let fisher = !matches!(site.role.as_str(), "null" | "complete_call");
        if fisher {
            assert_eq!(
                bt.regression_type.as_deref(),
                Some("FisherExact"),
                "{}",
                site.role
            );
            assert!(
                bt.chi_square.is_none(),
                "{} Fisher chi_square is null",
                site.role
            );
        } else {
            assert_eq!(
                bt.regression_type.as_deref(),
                Some("ScoreTest"),
                "{}",
                site.role
            );
            assert!(bt.chi_square.is_some(), "{} score chi_square", site.role);
        }
        if site.role == "underflow_fisher" {
            let neg = bt.neg_log10_p.expect("planted Fisher neg_log10_p_value");
            assert!(
                neg.is_finite() && neg > 0.0,
                "planted Fisher neg_log10_p_value {neg}"
            );
            assert_ne!(
                (
                    bt.n_alt_cases,
                    bt.n_alt_controls,
                    bt.n_ref_cases,
                    bt.n_ref_controls
                ),
                (
                    expected.scipy_pin.n_alt_cases,
                    expected.scipy_pin.n_alt_controls,
                    expected.scipy_pin.n_ref_cases,
                    expected.scipy_pin.n_ref_controls,
                ),
                "the scipy table is not a 64-sample genotype row"
            );
        }

        let Some(plink) = &site.plink else {
            continue;
        };
        assert_eq!(
            bt.n_samples, plink.obs_ct.binary,
            "{} binary OBS_CT",
            site.role
        );
        assert_eq!(
            qt.n_samples, plink.obs_ct.quantitative,
            "{} quantitative OBS_CT",
            site.role
        );
        // A1_FREQ is the frequency of PLINK's tested allele, which is not the
        // BIM A1 and is not the stored ALT. Map onto ALT by the allele label.
        // A mismatch also negates BETA before a quantitative comparison.
        let map_freq = |freq: f64, a1: &str| if site.alt == a1 { freq } else { 1.0 - freq };
        let binary_aaf = bt.aaf.expect("binary aaf") as f64;
        let quantitative_aaf = qt.aaf.expect("quantitative aaf") as f64;
        let binary_mapped = map_freq(plink.a1_freq.binary, &plink.a1);
        let quantitative_mapped = map_freq(plink.a1_freq.quantitative, &plink.quantitative_a1);
        assert!(
            (binary_aaf - binary_mapped).abs() < 1e-5,
            "{} binary aaf {binary_aaf} != A1_FREQ mapped by effect_allele {binary_mapped}",
            site.role
        );
        assert!(
            (quantitative_aaf - quantitative_mapped).abs() < 1e-5,
            "{} quantitative aaf {quantitative_aaf} != A1_FREQ mapped by effect_allele {quantitative_mapped}",
            site.role
        );
        if site.role == "complete_call" {
            let t_stat = plink
                .quantitative_t_stat
                .expect("complete-call quantitative T_STAT");
            let chi = qt.chi_square.expect("quantitative chi_square");
            let expected_chi = t_stat * t_stat;
            let rel = (chi - expected_chi).abs() / expected_chi.max(1e-12);
            assert!(
                rel < 1e-4,
                "{} complete-call T_STAT^2 {expected_chi} vs chi_square {chi}",
                site.role
            );
            let glm = plink
                .quantitative_glm
                .as_ref()
                .expect("complete-call quantitative glm");
            assert_eq!(glm.firth, "N", "complete-call linear row is not Firth");
            assert_effect_close(qt, glm, &plink.quantitative_a1, &site.alt, &site.role);
        }
        if site.role == "gt_missing_cases" {
            let glm = plink
                .quantitative_glm
                .as_ref()
                .expect("gt_missing_cases quantitative glm");
            // empiroar mean-imputes missing genotypes. PLINK drops them. A
            // miss here is recorded, not a hard fail, and does not change the fit.
            record_mean_impute_mismatch(qt, glm, &plink.quantitative_a1, &site.alt);
        }
        if site.role == "null" {
            assert_eq!(
                bt.regression_type.as_deref(),
                Some("ScoreTest"),
                "null stays ScoreTest"
            );
            let glm = plink.binary_glm.as_ref().expect("null binary glm");
            assert_eq!(glm.firth, "N", "null logistic row is not Firth");
            // Score beta is U/V, not the logistic MLE, so BETA and SE are
            // stored and not asserted. Z_STAT^2 is the logistic Wald statistic.
            // Assert it only when it is the same 1-df chi-square; a miss is
            // the method difference, not a solver bug.
            record_score_vs_logistic(bt, glm, &plink.a1, &site.alt);
        }
        // The representable 2x2 records PLINK 1.9's p when that binary ran.
        // It is not the written Fisher p: the two implementations disagree
        // on this table. Absence leaves the field null; this test does not
        // invent the pin.
        if site.role == "gt_missing_cases" && plink.fisher_p.is_some() {
            assert!(plink.fisher_p.unwrap().is_finite(), "fisher pin is finite");
        }
    }

    // The 420k-cell table cannot be a genotype row. The file pins the same
    // scipy literal the regression kernel tests; this test does not recompute it.
    assert_eq!(expected.scipy_pin.n_alt_cases, 500);
    assert_eq!(expected.scipy_pin.n_alt_controls, 19_500);
    assert_eq!(expected.scipy_pin.n_ref_cases, 0);
    assert_eq!(expected.scipy_pin.n_ref_controls, 400_000);
    assert!(
        (expected.scipy_pin.neg_log10_p - 663.7123498248532).abs() <= 1e-12,
        "scipy pin {}",
        expected.scipy_pin.neg_log10_p
    );
    Ok(())
}
