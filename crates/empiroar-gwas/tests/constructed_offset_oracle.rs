//! Constructed LOCO-offset subtraction oracle.
//!
//! Fifty samples, one dosage-0/1/2 variant, a hand-written offset parquet.
//! No tree sequence and no REGENIE. The quantitative claim is that
//! `execute_gwas_analysis` moves beta by the amount ordinary least squares
//! on the offset-adjusted phenotype predicts. The binary claim is that the
//! score numerator moves by the offset's independent score contribution.
//!
//! Quantitative production does not regress the raw phenotype. It first
//! residualizes an intercept-only design, standardizes those residuals
//! (sample sd, ddof = 1), subtracts the LOCO offset from the standardized
//! residual, then rescales the unit-variance slope by that same sd. The
//! expected beta below is that algebra, computed here, not a second GWAS.

use std::fs;
use std::path::{Path, PathBuf};

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_gwas::run::{execute_gwas_analysis, GwasConfig};
use empiroar_gwas::vectorized_batch_processor::FeScoreRowMode;
use empiroar_gwas::{AssociationResult, GwasOutputSchema, PhenotypePlan, RegressionType};
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_storage::partition_encoding::build_partition_segment;
use empiroar_storage::WriteMode;
use ndarray::{Array1, Array2};
use polars::prelude::{df, ParquetWriter};
use tempfile::TempDir;

use empiroar_gwas::binary_correction::BinaryCorrection;

const N_SAMPLES: usize = 50;
const PHENOTYPE: &str = "trait";
const SAMPLE_SET: &str = "cohort";
const CHROM: &str = "chr1";
const VARIANT_ID: &str = "chr1:100001:A:T";
/// Written `beta` is f32. 1e-4 still fails a 1% error on a slope near 1.5.
const BETA_ABS_TOL: f64 = 1e-4;
/// Score numerator is f64. A wrong offset must move U by more than this.
const SCORE_DELTA_FLOOR: f64 = 1e-3;

struct Cohort {
    sample_ids: Vec<String>,
    dosage: Vec<f64>,
    quantitative: Vec<f64>,
    binary: Vec<i32>,
    offset: Vec<f64>,
}

fn cohort() -> Cohort {
    let mut sample_ids = Vec::with_capacity(N_SAMPLES);
    let mut dosage = Vec::with_capacity(N_SAMPLES);
    let mut quantitative = Vec::with_capacity(N_SAMPLES);
    let mut binary = Vec::with_capacity(N_SAMPLES);
    let mut offset = Vec::with_capacity(N_SAMPLES);
    for i in 0..N_SAMPLES {
        let g = (i % 3) as f64;
        // 1.5 * dosage plus a fixed, non-collinear perturbation. The same
        // series is the y vector in the independent OLS.
        let noise = ((i * 17) % 11) as f64 * 0.05 - 0.2;
        let y = 1.5 * g + noise;
        sample_ids.push(format!("s{i:02}"));
        dosage.push(g);
        quantitative.push(y);
        // Cases are not a function of dosage alone, so the null is not separated.
        binary.push(if (i % 5) < 2 { 1 } else { 0 });
        // Partly aligned with dosage, plus a sample-varying term so it is
        // not a pure dosage column. Subtracting it after standardization
        // must move the dosage slope by a tenth of a phenotype unit.
        offset.push(0.8 * g + ((i * 3) % 7) as f64 * 0.11 - 0.3);
    }
    Cohort {
        sample_ids,
        dosage,
        quantitative,
        binary,
        offset,
    }
}

fn write_roar(dir: &Path, cohort: &Cohort) -> PathBuf {
    let mut genotype = ETXRoaringGenotype::new(VARIANT_ID.to_string());
    for (i, &g) in cohort.dosage.iter().enumerate() {
        match g as u8 {
            0 => {}
            1 => {
                genotype.hets.add(i as u32);
            }
            2 => {
                genotype.encoded_homs.add(i as u32);
            }
            other => panic!("dosage {other} is not 0, 1, or 2"),
        }
    }
    let roar = dir.join("geno.roar");
    ParquetGenotypeRepository::build_dataset(&[genotype], cohort.sample_ids.clone())
        .output_path(roar.to_str().expect("utf8"))
        .description("constructed offset oracle")
        .rows_per_batch(1)
        .batches_per_file(1)
        .threads(1)
        .build()
        .expect("write roar");
    roar
}

fn write_phenotype(dir: &Path, cohort: &Cohort, quantitative: bool) -> PathBuf {
    let path = dir.join("pheno.parquet");
    let mut frame = if quantitative {
        df! {
            "person_id" => cohort.sample_ids.clone(),
            PHENOTYPE => cohort.quantitative.clone(),
        }
        .expect("quantitative phenotype frame")
    } else {
        df! {
            "person_id" => cohort.sample_ids.clone(),
            PHENOTYPE => cohort.binary.clone(),
        }
        .expect("binary phenotype frame")
    };
    let file = fs::File::create(&path).expect("create phenotype parquet");
    ParquetWriter::new(file)
        .finish(&mut frame)
        .expect("write phenotype parquet");
    path
}

/// Hive layout the production loader scans:
/// `<root>/sample_set_id=<ID>/chrom=<CHR>/phenotype_id=<PHE>/*.parquet`.
fn write_offset_parquet(dir: &Path, cohort: &Cohort) -> PathBuf {
    let root = dir.join("loco");
    let sample_set = build_partition_segment("sample_set_id", SAMPLE_SET).expect("sample set");
    let chrom = build_partition_segment("chrom", CHROM).expect("chrom");
    let phenotype = build_partition_segment("phenotype_id", PHENOTYPE).expect("phenotype");
    let part = root.join(sample_set).join(chrom).join(phenotype);
    fs::create_dir_all(&part).expect("offset partition");
    let path = part.join("offsets.parquet");
    let mut frame = df! {
        "sample_id" => cohort.sample_ids.clone(),
        "loco_offset" => cohort.offset.clone(),
    }
    .expect("offset frame");
    let file = fs::File::create(&path).expect("create offset parquet");
    ParquetWriter::new(file)
        .finish(&mut frame)
        .expect("write offset parquet");
    root
}

fn gwas_config(
    roar: &Path,
    pheno: &Path,
    work: &Path,
    trait_type: &str,
    sample_ids: &[String],
    loco_root: Option<&Path>,
) -> GwasConfig {
    fs::create_dir_all(work).expect("work dir");
    let sample_set = work.join("cohort.txt");
    fs::write(&sample_set, sample_ids.join("\n") + "\n").expect("sample set");
    let mut config = GwasConfig {
        genetic_data_path: roar.to_str().expect("utf8").to_string(),
        phenotype_data_path: pheno.to_str().expect("utf8").to_string(),
        covariate_data_path: None,
        output_path: work.join("out").to_str().expect("utf8").to_string(),
        num_threads: 1,
        phenotype_plan: PhenotypePlan::from_requested(Some(vec![PHENOTYPE.to_string()])),
        block_size: 8,
        phenotype_slicing: empiroar_gwas::run::PhenotypeSlicing::OnePass,
        variant_list: None,
        variant_list_sources: Vec::new(),
        loco_root_config: empiroar_gwas::loco_offset_repo::LocoRootConfig::default(),
        firth_threshold: 0.0,
        firth_sparse_mac_threshold: 50,
        sample_set_config_file: None,
        cli_sample_sets: vec![format!(
            "{SAMPLE_SET}={}",
            sample_set.to_str().expect("utf8")
        )],
        min_cell_count_threshold: 1,
        chromosomes: vec![CHROM.to_string()],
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
        consistent_test_type_trigger_mcc: 1,
        fe_score_row_mode: FeScoreRowMode::Off,
        binary_correction: BinaryCorrection::None,
        covariate_preflight_auto_remediate: false,
        allow_missing_covariates: false,
        allow_missing_loco_offsets: false,
        spa_pthresh: 0.0,
        spa_z_threshold: 0.0,
        fet_max_mac: 100,
        fet_max_emcc: 3.0,
        min_effective_mac_filter: Some(0),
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
    };
    if let Some(root) = loco_root {
        config.loco_root_config = config
            .loco_root_config
            .with_global_default(root.to_str().expect("utf8").to_string());
    }
    config
}

fn run_gwas(
    roar: &Path,
    pheno: &Path,
    work: &Path,
    trait_type: &str,
    sample_ids: &[String],
    loco_root: Option<&Path>,
) -> AssociationResult {
    let config = gwas_config(roar, pheno, work, trait_type, sample_ids, loco_root);
    let rows = execute_gwas_analysis(config)
        .unwrap_or_else(|err| panic!("{trait_type} gwas failed: {err}"))
        .unwrap_or_else(|| panic!("{trait_type} in-memory capture returned no rows"));
    let matched: Vec<_> = rows
        .into_iter()
        .filter(|row| row.variant_phenotype_pair.variant_id == VARIANT_ID)
        .collect();
    assert_eq!(
        matched.len(),
        1,
        "{trait_type} must emit exactly the constructed variant, got {}",
        matched.len()
    );
    matched.into_iter().next().expect("one row")
}

/// Sample standard deviation, ddof = 1, matching `Array1::std(1.0)`.
fn sample_sd(values: &[f64]) -> f64 {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    var.sqrt()
}

/// Intercept-only residualization, then unit-variance scaling. This is the
/// quantitative null the runner subtracts the offset from.
fn standardized_residuals(y: &[f64]) -> (Vec<f64>, f64) {
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let raw: Vec<f64> = y.iter().map(|value| value - mean).collect();
    let scale = sample_sd(&raw);
    assert!(scale > 1e-8, "residual scale collapsed: {scale}");
    let standardized = raw.iter().map(|value| value / scale).collect();
    (standardized, scale)
}

/// Ordinary least squares of `y` on dosage plus intercept.
/// Returns the dosage slope in the units of `y`.
fn ols_dosage_slope(y: &[f64], dosage: &[f64]) -> f64 {
    assert_eq!(y.len(), dosage.len());
    let n = y.len() as f64;
    let mut sum_g = 0.0;
    let mut sum_y = 0.0;
    let mut sum_gg = 0.0;
    let mut sum_gy = 0.0;
    for (&g, &yi) in dosage.iter().zip(y) {
        sum_g += g;
        sum_y += yi;
        sum_gg += g * g;
        sum_gy += g * yi;
    }
    let mean_g = sum_g / n;
    let mean_y = sum_y / n;
    let s_gg = sum_gg - n * mean_g * mean_g;
    let s_gy = sum_gy - n * mean_g * mean_y;
    assert!(s_gg > 1e-12, "dosage has no variance");
    s_gy / s_gg
}

/// Production quantitative beta: OLS on standardized residuals, times the
/// residual sd. `offset` is subtracted after standardization, which is where
/// `residuals[master] - offsets[master]` happens.
fn expected_quantitative_beta(y: &[f64], dosage: &[f64], offset: Option<&[f64]>) -> f64 {
    let (standardized, scale) = standardized_residuals(y);
    let adjusted = match offset {
        Some(offsets) => standardized
            .iter()
            .zip(offsets)
            .map(|(residual, off)| residual - off)
            .collect(),
        None => standardized,
    };
    ols_dosage_slope(&adjusted, dosage) * scale
}

fn assert_close(label: &str, got: f64, expected: f64) {
    let delta = (got - expected).abs();
    assert!(
        delta <= BETA_ABS_TOL,
        "{label}: got {got:.10} expected {expected:.10} abs {delta:.3e} tol {BETA_ABS_TOL:.1e}"
    );
}

#[test]
fn quantitative_offset_moves_beta_by_the_independent_ols_amount() {
    let cohort = cohort();
    let temp = TempDir::new().expect("temp");
    let roar = write_roar(temp.path(), &cohort);
    let pheno = write_phenotype(temp.path(), &cohort, true);
    let loco = write_offset_parquet(temp.path(), &cohort);

    let without = run_gwas(
        &roar,
        &pheno,
        &temp.path().join("without"),
        "quantitative",
        &cohort.sample_ids,
        None,
    );
    let with = run_gwas(
        &roar,
        &pheno,
        &temp.path().join("with"),
        "quantitative",
        &cohort.sample_ids,
        Some(&loco),
    );

    assert_eq!(without.regression_type, RegressionType::LinearRegression);
    assert_eq!(with.regression_type, RegressionType::LinearRegression);
    let beta_without = f64::from(without.beta.expect("beta without offset"));
    let beta_with = f64::from(with.beta.expect("beta with offset"));

    let expected_without = expected_quantitative_beta(&cohort.quantitative, &cohort.dosage, None);
    let expected_with =
        expected_quantitative_beta(&cohort.quantitative, &cohort.dosage, Some(&cohort.offset));
    let raw_adjusted: Vec<f64> = cohort
        .quantitative
        .iter()
        .zip(&cohort.offset)
        .map(|(y, off)| y - off)
        .collect();
    let raw_with = ols_dosage_slope(&raw_adjusted, &cohort.dosage);

    assert_close(
        "quantitative beta without offset",
        beta_without,
        expected_without,
    );
    assert_close("quantitative beta with offset", beta_with, expected_with);
    assert!(
        (expected_with - expected_without).abs() > 0.1,
        "constructed offset must move the independent slope: without {expected_without:.6} with {expected_with:.6}"
    );
    assert!(
        (beta_with - beta_without - (expected_with - expected_without)).abs() <= BETA_ABS_TOL,
        "beta movement {:+.6} must match independent OLS movement {:+.6}",
        beta_with - beta_without,
        expected_with - expected_without
    );
    // An intercept-only residualization does not change a dosage slope.
    // Subtracting the offset before that residualization does. The two
    // expected values must not collapse into one another.
    assert!(
        (expected_with - raw_with).abs() > 0.01 * raw_with.abs().max(1.0),
        "offset-then-OLS ({raw_with:.6}) is not the production subtraction ({expected_with:.6})"
    );
}

/// Intercept-only logistic null, `eta = a + offset`, matching
/// `fit_logistic_null` on a one-column design. Newton steps use the same
/// `(X'WX)^-1 X'(y - p)` update. Returns `(mu, weight)`.
fn logistic_null(y: &[f64], offset: &[f64]) -> (Vec<f64>, Vec<f64>) {
    assert_eq!(y.len(), offset.len());
    let n = y.len() as f64;
    let n_ones = y.iter().filter(|&&yi| yi > 0.5).count() as f64;
    let prop = n_ones / n;
    let logit_mean = (prop / (1.0 - prop)).ln();
    let offset_mean = offset.iter().sum::<f64>() / n;
    let mut alpha = logit_mean - offset_mean;
    for _ in 0..50 {
        let mut score = 0.0;
        let mut xtwx = 0.0;
        for (&yi, &off) in y.iter().zip(offset) {
            let eta = alpha + off;
            let p = 1.0 / (1.0 + (-eta).exp());
            let w = p * (1.0 - p);
            score += yi - p;
            xtwx += w;
        }
        if score.abs() < 1e-8 {
            break;
        }
        alpha += score / xtwx;
    }
    let mut mu = Vec::with_capacity(y.len());
    let mut weight = Vec::with_capacity(y.len());
    for &off in offset {
        let p = 1.0 / (1.0 + (-(alpha + off)).exp());
        mu.push(p);
        weight.push(p * (1.0 - p));
    }
    (mu, weight)
}

/// Score numerator and information on an intercept-only null:
/// `U = sum (g - g_bar_w) * (y - mu)`, `V = sum w * (g - g_bar_w)^2`.
fn intercept_score(y: &[f64], dosage: &[f64], mu: &[f64], weight: &[f64]) -> (f64, f64) {
    let mut sum_w = 0.0;
    let mut sum_wg = 0.0;
    for (&g, &w) in dosage.iter().zip(weight) {
        sum_w += w;
        sum_wg += w * g;
    }
    let g_bar = sum_wg / sum_w;
    let mut score_u = 0.0;
    let mut information = 0.0;
    for i in 0..y.len() {
        let gres = dosage[i] - g_bar;
        score_u += gres * (y[i] - mu[i]);
        information += weight[i] * gres * gres;
    }
    (score_u, information)
}

/// `independent_binary_score` over explicit slices, so any subset of the
/// cohort (one configured sample set, one chromosome's offsets) can be
/// scored by the same algebra without copying the whole-cohort helper.
fn independent_binary_score_for(y: &[f64], dosage: &[f64], offset: &[f64]) -> (f64, f64) {
    let (mu, weight) = logistic_null(y, offset);
    intercept_score(y, dosage, &mu, &weight)
}

/// Production binary subtraction is inside the logistic null, not a residual
/// subtract. `eta = X beta + offset`, so the offset's score contribution is
/// the change in `g_res' (y - mu)` between the two independently fit nulls.
fn independent_binary_score(cohort: &Cohort, with_offset: bool) -> (f64, f64) {
    let y: Vec<f64> = cohort.binary.iter().map(|&v| f64::from(v)).collect();
    let offset = if with_offset {
        cohort.offset.clone()
    } else {
        vec![0.0; cohort.offset.len()]
    };
    let (mu, weight) = logistic_null(&y, &offset);
    intercept_score(&y, &cohort.dosage, &mu, &weight)
}

/// Same null, but through the production fitter, so a hand Newton loop cannot
/// be the only definition of "independent".
fn production_fitter_score(cohort: &Cohort, with_offset: bool) -> f64 {
    let y = Array1::from_vec(cohort.binary.iter().map(|&v| f64::from(v)).collect());
    let x = Array2::from_elem((cohort.binary.len(), 1), 1.0);
    let offset = Array1::from_vec(if with_offset {
        cohort.offset.clone()
    } else {
        vec![0.0; cohort.offset.len()]
    });
    let fit =
        empiroar_gwas::fit_logistic_null(&y, &x, Some(&offset)).expect("production logistic null");
    let mu: Vec<f64> = y
        .iter()
        .zip(fit.residuals.iter())
        .map(|(yi, residual)| yi - residual)
        .collect();
    let weight: Vec<f64> = fit.weights.iter().copied().collect();
    intercept_score(
        y.as_slice().expect("contiguous"),
        &cohort.dosage,
        &mu,
        &weight,
    )
    .0
}

#[test]
fn binary_offset_moves_score_by_the_independent_contribution() {
    let cohort = cohort();
    let temp = TempDir::new().expect("temp");
    let roar = write_roar(temp.path(), &cohort);
    let pheno = write_phenotype(temp.path(), &cohort, false);
    let loco = write_offset_parquet(temp.path(), &cohort);

    let without = run_gwas(
        &roar,
        &pheno,
        &temp.path().join("without"),
        "binary",
        &cohort.sample_ids,
        None,
    );
    let with = run_gwas(
        &roar,
        &pheno,
        &temp.path().join("with"),
        "binary",
        &cohort.sample_ids,
        Some(&loco),
    );

    assert_eq!(without.regression_type, RegressionType::ScoreTest);
    assert_eq!(with.regression_type, RegressionType::ScoreTest);
    let u_without = without.score_statistic.expect("U without offset");
    let u_with = with.score_statistic.expect("U with offset");
    let chi_without = without.chi_square.expect("chi-square without offset");
    let chi_with = with.chi_square.expect("chi-square with offset");

    let (expected_u_without, _) = independent_binary_score(&cohort, false);
    let (expected_u_with, _) = independent_binary_score(&cohort, true);
    let fitter_without = production_fitter_score(&cohort, false);
    let fitter_with = production_fitter_score(&cohort, true);

    assert!(
        (expected_u_without - fitter_without).abs() < 1e-6,
        "hand null must match fit_logistic_null: hand {expected_u_without:.10} fitter {fitter_without:.10}"
    );
    assert!(
        (expected_u_with - fitter_with).abs() < 1e-6,
        "hand offset null must match fit_logistic_null: hand {expected_u_with:.10} fitter {fitter_with:.10}"
    );
    assert!(
        (u_with - u_without).abs() > SCORE_DELTA_FLOOR,
        "offset must move U by more than {SCORE_DELTA_FLOOR}: without {u_without:.6} with {u_with:.6}"
    );
    assert!(
        (chi_with - chi_without).abs() > SCORE_DELTA_FLOOR
            || (u_with - u_without).abs() > SCORE_DELTA_FLOOR,
        "offset must move chi-square or U: chi {chi_without:.6} -> {chi_with:.6}, U {u_without:.6} -> {u_with:.6}"
    );
    assert_close("binary U without offset", u_without, expected_u_without);
    assert_close("binary U with offset", u_with, expected_u_with);
    assert!(
        (u_with - u_without - (expected_u_with - expected_u_without)).abs() <= BETA_ABS_TOL,
        "U movement {:+.6} must match independent score contribution {:+.6}",
        u_with - u_without,
        expected_u_with - expected_u_without
    );
}

// ===========================================================================
// Effective-chromosome-scope parity
// ===========================================================================
//
// The runner resolves the LOCO load scope at the shared preparation boundary:
// an empty `--target-chromosomes` request takes the dataset's chromosomes
// from the roar file map, and an explicit request is already resolved
// against the dataset, so the LOCO scope is that list. A request naming
// nothing in the dataset is an error before any load. These tests pin that
// the association output does not depend on which of those spelled the
// scope: inferred and explicit requests must produce identical result
// identities,
// identical counts, and identical numerical fields, must never open LOCO
// partitions outside the scope (poisoned decoy partitions fail any open, so
// a succeeding run is direct proof they were untouched), and must match the
// hand-computed oracle algebra above per chromosome and per sample set.

use std::collections::BTreeMap;

/// Chromosomes written into the scope-parity roar dataset.
const SCOPE_DATASET_CHROMS: [&str; 2] = ["chr1", "chr2"];
/// Chromosomes that exist only as poisoned LOCO decoy partitions: invalid
/// bytes, so any open fails the load. A run that succeeds proves the decoys
/// were never opened.
const SCOPE_DECOY_BYTES: &[u8] = b"decoy partition: not a parquet file";

/// A two-chromosome, one-phenotype cohort for scope-parity runs.
struct ScopeCohort {
    sample_ids: Vec<String>,
    /// `dosage[i]` / `offset[i]` belong to `SCOPE_DATASET_CHROMS[i]`.
    dosage: Vec<Vec<f64>>,
    offset: Vec<Vec<f64>>,
    quantitative: Vec<f64>,
    binary: Vec<i32>,
}

/// The per-chromosome variant id for `chrom` in the scope-parity roar.
fn scope_variant_id(chrom: &str) -> String {
    format!("{chrom}:100001:A:T")
}

fn scope_cohort() -> ScopeCohort {
    let mut sample_ids = Vec::with_capacity(N_SAMPLES);
    let mut dosage = vec![Vec::with_capacity(N_SAMPLES); SCOPE_DATASET_CHROMS.len()];
    let mut offset = vec![Vec::with_capacity(N_SAMPLES); SCOPE_DATASET_CHROMS.len()];
    let mut quantitative = Vec::with_capacity(N_SAMPLES);
    let mut binary = Vec::with_capacity(N_SAMPLES);
    for i in 0..N_SAMPLES {
        // Distinct dosage pattern per chromosome so the two variants carry
        // different information; the phenotype depends on both.
        let g1 = (i % 3) as f64;
        let g2 = ((i + 1) % 3) as f64;
        let noise = ((i * 17) % 11) as f64 * 0.05 - 0.2;
        sample_ids.push(format!("s{i:02}"));
        dosage[0].push(g1);
        dosage[1].push(g2);
        quantitative.push(1.4 * g1 + 0.9 * g2 + noise);
        // Cases are not a function of dosage alone, so the null is not
        // separated (same pattern as the single-chrom cohort above).
        binary.push(if (i % 5) < 2 { 1 } else { 0 });
        // A different offset series per chromosome: a run that loaded one
        // chromosome's offsets for every variant would fail the
        // per-chromosome hand-computed expectations below.
        offset[0].push(0.8 * g1 + ((i * 3) % 7) as f64 * 0.11 - 0.3);
        offset[1].push(0.6 * g2 + ((i * 5) % 9) as f64 * 0.13 - 0.25);
    }
    ScopeCohort {
        sample_ids,
        dosage,
        offset,
        quantitative,
        binary,
    }
}

fn write_scope_roar(dir: &Path, cohort: &ScopeCohort) -> PathBuf {
    let genotypes: Vec<_> = SCOPE_DATASET_CHROMS
        .iter()
        .enumerate()
        .map(|(chrom_idx, chrom)| {
            let mut genotype = ETXRoaringGenotype::new(scope_variant_id(chrom));
            for (i, &g) in cohort.dosage[chrom_idx].iter().enumerate() {
                match g as u8 {
                    0 => {}
                    1 => {
                        genotype.hets.add(i as u32);
                    }
                    2 => {
                        genotype.encoded_homs.add(i as u32);
                    }
                    other => panic!("dosage {other} is not 0, 1, or 2"),
                }
            }
            genotype
        })
        .collect();
    let roar = dir.join("scope_geno.roar");
    ParquetGenotypeRepository::build_dataset(&genotypes, cohort.sample_ids.clone())
        .output_path(roar.to_str().expect("utf8"))
        .description("constructed scope parity oracle")
        .rows_per_batch(1)
        .batches_per_file(1)
        .threads(1)
        .build()
        .expect("write scope roar");
    roar
}

fn write_scope_phenotype(dir: &Path, cohort: &ScopeCohort, quantitative: bool) -> PathBuf {
    let path = dir.join("scope_pheno.parquet");
    let mut frame = if quantitative {
        df! {
            "person_id" => cohort.sample_ids.clone(),
            PHENOTYPE => cohort.quantitative.clone(),
        }
        .expect("quantitative scope phenotype frame")
    } else {
        df! {
            "person_id" => cohort.sample_ids.clone(),
            PHENOTYPE => cohort.binary.clone(),
        }
        .expect("binary scope phenotype frame")
    };
    let file = fs::File::create(&path).expect("create scope phenotype parquet");
    ParquetWriter::new(file)
        .finish(&mut frame)
        .expect("write scope phenotype parquet");
    path
}

/// One LOCO partition leaf: real offset parquet over `ids`, or poisoned
/// decoy bytes when `poisoned` (any open fails the load).
fn write_scope_partition(
    root: &Path,
    sample_set: &str,
    chrom: &str,
    ids: &[String],
    offsets: &[f64],
    poisoned: bool,
) {
    let part = root
        .join(build_partition_segment("sample_set_id", sample_set).expect("sample set segment"))
        .join(build_partition_segment("chrom", chrom).expect("chrom segment"))
        .join(build_partition_segment("phenotype_id", PHENOTYPE).expect("phenotype segment"));
    fs::create_dir_all(&part).expect("scope offset partition");
    let path = part.join("offsets.parquet");
    if poisoned {
        fs::write(&path, SCOPE_DECOY_BYTES).expect("write decoy partition");
        return;
    }
    assert_eq!(
        ids.len(),
        offsets.len(),
        "offset rows must match sample ids"
    );
    let mut frame = df! {
        "sample_id" => ids.to_vec(),
        "loco_offset" => offsets.to_vec(),
    }
    .expect("scope offset frame");
    let file = fs::File::create(&path).expect("create scope offset parquet");
    ParquetWriter::new(file)
        .finish(&mut frame)
        .expect("write scope offset parquet");
}

/// The partitioned LOCO root for one sample set: valid `offsets.parquet` for
/// every dataset chromosome over that set's members, plus poisoned decoy
/// partitions for `decoys` (chromosomes that exist in the root but must
/// never be opened by a scoped run).
fn write_scope_loco_root(
    dir: &Path,
    sample_set: &str,
    cohort: &ScopeCohort,
    member_indices: &[usize],
    decoys: &[&str],
) -> PathBuf {
    let root = dir.join(format!("loco-{sample_set}"));
    for (chrom_idx, chrom) in SCOPE_DATASET_CHROMS.iter().enumerate() {
        let ids: Vec<String> = member_indices
            .iter()
            .map(|&i| cohort.sample_ids[i].clone())
            .collect();
        let offsets: Vec<f64> = member_indices
            .iter()
            .map(|&i| cohort.offset[chrom_idx][i])
            .collect();
        write_scope_partition(&root, sample_set, chrom, &ids, &offsets, false);
    }
    for chrom in decoys {
        write_scope_partition(&root, sample_set, chrom, &[], &[], true);
    }
    root
}

/// Write one sample-list file per configured set under `work` and return the
/// `--sample-set` CLI entries for them.
fn scope_sample_set_entries(
    work: &Path,
    cohort: &ScopeCohort,
    sets: &[(&str, &[usize])],
) -> Vec<String> {
    sets.iter()
        .map(|(name, indices)| {
            let path = work.join(format!("{name}.txt"));
            let ids: Vec<String> = indices
                .iter()
                .map(|&i| cohort.sample_ids[i].clone())
                .collect();
            fs::write(&path, ids.join("\n") + "\n").expect("scope sample set file");
            format!("{name}={}", path.display())
        })
        .collect()
}

/// A scope-parity config: same shape as [`gwas_config`] but with the
/// requested chromosome list, the configured sample sets, and (set by the
/// caller after this returns) the LOCO roots under test.
fn scope_gwas_config(
    roar: &Path,
    pheno: &Path,
    work: &Path,
    trait_type: &str,
    chromosomes: Vec<String>,
    cohort: &ScopeCohort,
    sets: &[(&str, &[usize])],
) -> GwasConfig {
    let all_ids: Vec<String> = sets
        .iter()
        .flat_map(|(_, indices)| indices.iter().map(|&i| cohort.sample_ids[i].clone()))
        .collect();
    let mut config = gwas_config(roar, pheno, work, trait_type, &all_ids, None);
    config.chromosomes = chromosomes;
    config.cli_sample_sets = scope_sample_set_entries(work, cohort, sets);
    config
}

fn run_scope_gwas(config: GwasConfig, label: &str) -> Vec<AssociationResult> {
    execute_gwas_analysis(config)
        .unwrap_or_else(|err| panic!("{label} gwas failed: {err}"))
        .unwrap_or_else(|| panic!("{label} in-memory capture returned no rows"))
}

/// The numerical fields that must not depend on how the effective scope was
/// spelled. Keyed by `(variant_id, sample_set_id)`; result identities and
/// material counts are asserted on the key set itself.
#[derive(Debug, Clone, PartialEq)]
struct ScopeRow {
    chromosome: String,
    position: u32,
    regression_type: RegressionType,
    p_value: f64,
    score_p_value: Option<f64>,
    beta: Option<f32>,
    standard_error: Option<f32>,
    score_statistic: Option<f64>,
    chi_square: Option<f64>,
    score_beta: Option<f32>,
}

fn scope_digest(rows: &[AssociationResult], label: &str) -> BTreeMap<(String, String), ScopeRow> {
    let mut map = BTreeMap::new();
    for row in rows {
        let key = (
            row.variant_phenotype_pair.variant_id.to_string(),
            row.sample_set_id.to_string(),
        );
        let digest = ScopeRow {
            chromosome: row.chromosome.to_string(),
            position: row.position,
            regression_type: row.regression_type.clone(),
            p_value: row.p_value,
            score_p_value: row.score_p_value,
            beta: row.beta,
            standard_error: row.standard_error,
            score_statistic: row.score_statistic,
            chi_square: row.chi_square,
            score_beta: row.score_beta,
        };
        let existing = map.insert(key.clone(), digest);
        assert!(
            existing.is_none(),
            "{label}: duplicate result row for {key:?}"
        );
    }
    map
}

/// Slice `values` by cohort row index (sample-set membership).
fn scope_slice(values: &[f64], indices: &[usize]) -> Vec<f64> {
    indices.iter().map(|&i| values[i]).collect()
}

/// Run the quantitative scope-parity matrix over one configured sample set:
/// inferred scope (empty request), explicit scope, and explicit scope spelled
/// without the `chr` prefix must all produce identical rows. Every run loads
/// the same two valid partitions; any opening of a decoy (chr3, chr21, which
/// the dataset lacks) fails the run.
#[test]
fn quantitative_scope_parity_inferred_explicit_and_bare_spelled() {
    let cohort = scope_cohort();
    let temp = TempDir::new().expect("temp");
    let roar = write_scope_roar(temp.path(), &cohort);
    let pheno = write_scope_phenotype(temp.path(), &cohort, true);
    let all_indices: Vec<usize> = (0..N_SAMPLES).collect();
    let loco = write_scope_loco_root(
        temp.path(),
        SAMPLE_SET,
        &cohort,
        &all_indices,
        &["chr3", "chr21"],
    );

    let cases: [(&str, Vec<String>); 3] = [
        ("inferred", Vec::new()),
        (
            "explicit",
            SCOPE_DATASET_CHROMS.iter().map(|c| c.to_string()).collect(),
        ),
        (
            "bare-spelled",
            SCOPE_DATASET_CHROMS
                .iter()
                .map(|c| c.trim_start_matches("chr").to_string())
                .collect(),
        ),
    ];

    let mut digests: Vec<(&str, BTreeMap<(String, String), ScopeRow>)> = Vec::new();
    for (label, chromosomes) in &cases {
        let work = temp.path().join(format!("qt-{label}"));
        let mut config = scope_gwas_config(
            &roar,
            &pheno,
            &work,
            "quantitative",
            chromosomes.clone(),
            &cohort,
            &[(SAMPLE_SET, &all_indices)],
        );
        config.loco_root_config = empiroar_gwas::loco_offset_repo::LocoRootConfig::default()
            .with_global_default(loco.to_str().expect("utf8").to_string());
        let rows = run_scope_gwas(config, label);
        // Material counts: exactly one row per dataset chromosome, one
        // phenotype, one sample set.
        assert_eq!(rows.len(), SCOPE_DATASET_CHROMS.len(), "{label} row count");
        digests.push((label, scope_digest(&rows, label)));
    }

    let (_, inferred) = digests[0].clone();
    let (_, explicit) = digests[1].clone();
    let (_, bare_spelled) = digests[2].clone();
    assert_eq!(
        inferred, explicit,
        "inferred and explicit scopes must agree"
    );
    assert_eq!(
        explicit, bare_spelled,
        "bare chromosome spellings must select the same rows as their chr-prefixed names"
    );

    // Per-chromosome hand-computed expectations: the beta for a variant on
    // chrK is the OLS slope on the offset-adjusted standardized residuals
    // with chrK's own offsets.
    let mut expected_betas = Vec::new();
    for (chrom_idx, chrom) in SCOPE_DATASET_CHROMS.iter().enumerate() {
        let row = inferred
            .get(&(scope_variant_id(chrom), SAMPLE_SET.to_string()))
            .unwrap_or_else(|| panic!("no {chrom} row: {:?}", inferred.keys().collect::<Vec<_>>()));
        assert_eq!(row.regression_type, RegressionType::LinearRegression);
        let beta = f64::from(row.beta.expect("quantitative beta"));
        let expected = expected_quantitative_beta(
            &cohort.quantitative,
            &cohort.dosage[chrom_idx],
            Some(&cohort.offset[chrom_idx]),
        );
        expected_betas.push(expected);
        assert_close(&format!("quantitative beta for {chrom}"), beta, expected);
        assert!(
            row.standard_error.expect("quantitative SE").is_finite(),
            "{chrom} SE"
        );
    }
    // The two chromosomes' offsets differ, so their expected betas must too;
    // this guards against a scope bug that loads one chromosome's offsets
    // for every variant and still passes per-row equality.
    assert!(
        (expected_betas[0] - expected_betas[1]).abs() > BETA_ABS_TOL,
        "per-chromosome expectations must differ: {:?}",
        expected_betas
    );
}

/// The binary counterpart: inferred, explicit, and bare-spelled scopes must
/// produce identical score-test rows over the same decoy-laden root, and
/// the score numerator for a variant on chrK must match the independent
/// null fit with chrK's offsets.
#[test]
fn binary_scope_parity_inferred_explicit_and_bare_spelled() {
    let cohort = scope_cohort();
    let temp = TempDir::new().expect("temp");
    let roar = write_scope_roar(temp.path(), &cohort);
    let pheno = write_scope_phenotype(temp.path(), &cohort, false);
    let all_indices: Vec<usize> = (0..N_SAMPLES).collect();
    let loco = write_scope_loco_root(
        temp.path(),
        SAMPLE_SET,
        &cohort,
        &all_indices,
        &["chr3", "chr21"],
    );

    let cases: [(&str, Vec<String>); 3] = [
        ("inferred", Vec::new()),
        (
            "explicit",
            SCOPE_DATASET_CHROMS.iter().map(|c| c.to_string()).collect(),
        ),
        (
            "bare-spelled",
            SCOPE_DATASET_CHROMS
                .iter()
                .map(|c| c.trim_start_matches("chr").to_string())
                .collect(),
        ),
    ];

    let mut digests: Vec<(&str, BTreeMap<(String, String), ScopeRow>)> = Vec::new();
    for (label, chromosomes) in &cases {
        let work = temp.path().join(format!("bt-{label}"));
        let mut config = scope_gwas_config(
            &roar,
            &pheno,
            &work,
            "binary",
            chromosomes.clone(),
            &cohort,
            &[(SAMPLE_SET, &all_indices)],
        );
        config.loco_root_config = empiroar_gwas::loco_offset_repo::LocoRootConfig::default()
            .with_global_default(loco.to_str().expect("utf8").to_string());
        let rows = run_scope_gwas(config, label);
        assert_eq!(rows.len(), SCOPE_DATASET_CHROMS.len(), "{label} row count");
        digests.push((label, scope_digest(&rows, label)));
    }

    let (_, inferred) = digests[0].clone();
    let (_, explicit) = digests[1].clone();
    let (_, bare_spelled) = digests[2].clone();
    assert_eq!(
        inferred, explicit,
        "inferred and explicit scopes must agree"
    );
    assert_eq!(
        explicit, bare_spelled,
        "bare chromosome spellings must select the same rows as their chr-prefixed names"
    );

    let y: Vec<f64> = cohort.binary.iter().map(|&v| f64::from(v)).collect();
    let mut expected_us = Vec::new();
    for (chrom_idx, chrom) in SCOPE_DATASET_CHROMS.iter().enumerate() {
        let row = inferred
            .get(&(scope_variant_id(chrom), SAMPLE_SET.to_string()))
            .unwrap_or_else(|| panic!("no {chrom} row: {:?}", inferred.keys().collect::<Vec<_>>()));
        assert_eq!(row.regression_type, RegressionType::ScoreTest);
        let u = row.score_statistic.expect("score U");
        let (expected_u, _) =
            independent_binary_score_for(&y, &cohort.dosage[chrom_idx], &cohort.offset[chrom_idx]);
        expected_us.push(expected_u);
        assert_close(&format!("binary U for {chrom}"), u, expected_u);
        assert!(
            row.chi_square.expect("chi-square").is_finite(),
            "{chrom} chi-square"
        );
    }
    assert!(
        (expected_us[0] - expected_us[1]).abs() > SCORE_DELTA_FLOOR,
        "per-chromosome score expectations must differ: {:?}",
        expected_us
    );
}

/// Parity across two configured sample sets with per-set LOCO roots (the
/// `--loco-root-override` path): the inferred scope and the explicit scope
/// must produce identical rows for every `(variant, sample set)` pair, and
/// the per-set numerical fields must match the hand-computed algebra over
/// that set's own samples and offsets.
#[test]
fn multiple_sample_sets_scope_parity_quantitative() {
    let cohort = scope_cohort();
    let temp = TempDir::new().expect("temp");
    let roar = write_scope_roar(temp.path(), &cohort);
    let pheno = write_scope_phenotype(temp.path(), &cohort, true);
    let set_a: Vec<usize> = (0..N_SAMPLES / 2).collect();
    let set_b: Vec<usize> = (N_SAMPLES / 2..N_SAMPLES).collect();
    // Each set's own root carries both decoy chromosomes: an unscoped load
    // of either root fails on them.
    let root_a = write_scope_loco_root(temp.path(), "setA", &cohort, &set_a, &["chr3", "chr21"]);
    let root_b = write_scope_loco_root(temp.path(), "setB", &cohort, &set_b, &["chr3", "chr21"]);
    let sets: [(&str, &[usize]); 2] = [("setA", &set_a), ("setB", &set_b)];

    let cases: [(&str, Vec<String>); 2] = [
        ("inferred", Vec::new()),
        (
            "explicit",
            SCOPE_DATASET_CHROMS.iter().map(|c| c.to_string()).collect(),
        ),
    ];

    let mut digests: Vec<(&str, BTreeMap<(String, String), ScopeRow>)> = Vec::new();
    for (label, chromosomes) in &cases {
        let work = temp.path().join(format!("qt-multi-{label}"));
        let mut config = scope_gwas_config(
            &roar,
            &pheno,
            &work,
            "quantitative",
            chromosomes.clone(),
            &cohort,
            &sets,
        );
        config.loco_root_config = empiroar_gwas::loco_offset_repo::LocoRootConfig::default()
            .add_override(
                "setA".to_string(),
                root_a.to_str().expect("utf8").to_string(),
            )
            .add_override(
                "setB".to_string(),
                root_b.to_str().expect("utf8").to_string(),
            );
        let rows = run_scope_gwas(config, label);
        // Material counts: 2 chromosomes x 2 configured sample sets.
        assert_eq!(rows.len(), 4, "{label} row count");
        digests.push((label, scope_digest(&rows, label)));
    }

    let (_, inferred) = digests[0].clone();
    let (_, explicit) = digests[1].clone();
    assert_eq!(
        inferred, explicit,
        "inferred and explicit scopes must agree"
    );

    for (set_name, indices) in &sets {
        let y = scope_slice(&cohort.quantitative, indices);
        for (chrom_idx, chrom) in SCOPE_DATASET_CHROMS.iter().enumerate() {
            let row = inferred
                .get(&(scope_variant_id(chrom), set_name.to_string()))
                .unwrap_or_else(|| panic!("no {chrom}/{set_name} row"));
            let beta = f64::from(row.beta.expect("quantitative beta"));
            let expected = expected_quantitative_beta(
                &y,
                &scope_slice(&cohort.dosage[chrom_idx], indices),
                Some(&scope_slice(&cohort.offset[chrom_idx], indices)),
            );
            assert_close(
                &format!("quantitative beta for {chrom}/{set_name}"),
                beta,
                expected,
            );
        }
    }
}

/// The binary counterpart of the multi-set parity test: two configured
/// sample sets, per-set LOCO roots, inferred vs explicit scope, and the
/// per-set score numerator against the independent null fit.
#[test]
fn multiple_sample_sets_scope_parity_binary() {
    let cohort = scope_cohort();
    let temp = TempDir::new().expect("temp");
    let roar = write_scope_roar(temp.path(), &cohort);
    let pheno = write_scope_phenotype(temp.path(), &cohort, false);
    let set_a: Vec<usize> = (0..N_SAMPLES / 2).collect();
    let set_b: Vec<usize> = (N_SAMPLES / 2..N_SAMPLES).collect();
    let root_a = write_scope_loco_root(temp.path(), "setA", &cohort, &set_a, &["chr3", "chr21"]);
    let root_b = write_scope_loco_root(temp.path(), "setB", &cohort, &set_b, &["chr3", "chr21"]);
    let sets: [(&str, &[usize]); 2] = [("setA", &set_a), ("setB", &set_b)];

    let cases: [(&str, Vec<String>); 2] = [
        ("inferred", Vec::new()),
        (
            "explicit",
            SCOPE_DATASET_CHROMS.iter().map(|c| c.to_string()).collect(),
        ),
    ];

    let mut digests: Vec<(&str, BTreeMap<(String, String), ScopeRow>)> = Vec::new();
    for (label, chromosomes) in &cases {
        let work = temp.path().join(format!("bt-multi-{label}"));
        let mut config = scope_gwas_config(
            &roar,
            &pheno,
            &work,
            "binary",
            chromosomes.clone(),
            &cohort,
            &sets,
        );
        config.loco_root_config = empiroar_gwas::loco_offset_repo::LocoRootConfig::default()
            .add_override(
                "setA".to_string(),
                root_a.to_str().expect("utf8").to_string(),
            )
            .add_override(
                "setB".to_string(),
                root_b.to_str().expect("utf8").to_string(),
            );
        let rows = run_scope_gwas(config, label);
        assert_eq!(rows.len(), 4, "{label} row count");
        digests.push((label, scope_digest(&rows, label)));
    }

    let (_, inferred) = digests[0].clone();
    let (_, explicit) = digests[1].clone();
    assert_eq!(
        inferred, explicit,
        "inferred and explicit scopes must agree"
    );

    let y_all: Vec<f64> = cohort.binary.iter().map(|&v| f64::from(v)).collect();
    for (set_name, indices) in &sets {
        let y = scope_slice(&y_all, indices);
        for (chrom_idx, chrom) in SCOPE_DATASET_CHROMS.iter().enumerate() {
            let row = inferred
                .get(&(scope_variant_id(chrom), set_name.to_string()))
                .unwrap_or_else(|| panic!("no {chrom}/{set_name} row"));
            let u = row.score_statistic.expect("score U");
            let (expected_u, _) = independent_binary_score_for(
                &y,
                &scope_slice(&cohort.dosage[chrom_idx], indices),
                &scope_slice(&cohort.offset[chrom_idx], indices),
            );
            assert_close(&format!("binary U for {chrom}/{set_name}"), u, expected_u);
        }
    }
}

/// A request naming nothing in the dataset is refused at the preflight,
/// before the LOCO load: the requested chromosome exists in the root as a
/// poisoned partition, so a load that reached it would fail with a LOCO
/// loader error instead.
#[test]
fn absent_named_request_is_refused_before_touching_the_loco_root() {
    let cohort = scope_cohort();
    let temp = TempDir::new().expect("temp");
    let roar = write_scope_roar(temp.path(), &cohort);
    let pheno = write_scope_phenotype(temp.path(), &cohort, true);
    let all_indices: Vec<usize> = (0..N_SAMPLES).collect();
    let loco = write_scope_loco_root(temp.path(), SAMPLE_SET, &cohort, &all_indices, &["chr9"]);

    let work = temp.path().join("qt-known-empty");
    let mut config = scope_gwas_config(
        &roar,
        &pheno,
        &work,
        "quantitative",
        vec!["chr9".to_string()],
        &cohort,
        &[(SAMPLE_SET, &all_indices)],
    );
    config.loco_root_config = empiroar_gwas::loco_offset_repo::LocoRootConfig::default()
        .with_global_default(loco.to_str().expect("utf8").to_string());

    let error = execute_gwas_analysis(config)
        .expect_err("a request naming nothing in the dataset must fail the run");
    let message = error.to_string();
    assert!(
        message.contains("--target-chromosomes: 'chr9'"),
        "the preflight refusal must surface, got: {message}"
    );
    assert!(
        !message.contains("LOCO"),
        "the refusal must precede the LOCO loader, got: {message}"
    );
}
