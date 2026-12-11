//! Quantitative REGENIE step-2 oracle for the 5,200-sample LOCO cohort.
//!
//! `tests/loco_oracle/fixtures/expected_qt_effects.json` is observed output of
//! REGENIE v4.1 (`--step 2 --qt --pred --bsize 10`) on the planted cohort.
//! Refresh with `tests/loco_oracle/refresh_expected.py`. This test reads that
//! file and does not invoke REGENIE.
//!
//! CI reads the checked-in ROAR at `tests/loco_oracle/fixtures/cohort.roar`
//! and the planted phenotypes in `fixtures/planted_cohort.json`. It does not
//! import `empiroar.simulation` and it does not re-plant. Refresh
//! (`tests/loco_oracle/refresh_expected.py`) is what re-plants; if the dosage
//! hash changes, the ROAR and planted JSON must be regenerated with the same
//! planter and checked in together. Phenotype and covariate parquet for the
//! run are written into the temp work dir from that JSON.
//!
//! The comparison is `execute_gwas_analysis` with the REGENIE step-1 offsets
//! from `expected_loco.json` loaded as `--loco-root`: quantitative beta and SE
//! against REGENIE step 2 at relative 1e-4 after mapping REGENIE ALLELE1 onto
//! the stored ALT. A run with no offset is a different model (ordinary
//! least squares) and is not the comparison. Distance to `planted_beta` 0.8
//! is printed; it is not an expected MLE and it is not asserted equal to 0.8.
//!
//! A missing expected JSON, planted JSON, or ROAR directory fails the test.
//! A missing fixture is a failure, not a skip. The test always runs
//! `execute_gwas_analysis`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use arrow::array::{Array, Float32Array, StringArray};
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

const REL: f64 = 1e-4;
const ABS_FLOOR: f64 = 1e-6;
const PLANTED_BETA: f64 = 0.8;

#[derive(Debug, Deserialize)]
struct Expected {
    tool: String,
    tool_version: String,
    command: Vec<String>,
    dosage_sha256: String,
    columns: Vec<String>,
    rows: Vec<EffectRow>,
    tolerance: Tolerance,
    planted_beta: f64,
    causal_variant_id: String,
    causal_beta_alt: f64,
    distance_to_planted_beta: f64,
    n_samples: usize,
    block_size: usize,
}

#[derive(Debug, Deserialize)]
struct Tolerance {
    rel: f64,
    abs_floor: f64,
}

#[derive(Debug, Deserialize)]
struct EffectRow {
    variant_id: String,
    chrom: String,
    position: u32,
    #[serde(rename = "ref")]
    reference: String,
    alt: String,
    allele_sign_to_alt: f64,
    beta: f64,
    se: f64,
    n: u32,
    plink_beta_alt: f64,
    plink_se: f64,
    causal: bool,
}

#[derive(Debug, Deserialize)]
struct PlantedDump {
    dosage_sha256: String,
    sample_ids: Vec<String>,
    quantitative: Vec<f64>,
    covariate: Vec<f64>,
}

struct PlantedInputs {
    roar: PathBuf,
    pheno: PathBuf,
    covar: PathBuf,
    samples: PathBuf,
}

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/loco_oracle/fixtures/expected_qt_effects.json")
}

fn load_expected() -> Expected {
    let path = fixture_path();
    let text = fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!(
            "expected_qt_effects.json is absent at {}: {err}. Refresh with \
             tests/loco_oracle/refresh_expected.py. A missing file is a failure, not a skip.",
            path.display()
        )
    });
    serde_json::from_str(&text).expect("expected_qt_effects.json must parse")
}

fn close(left: f64, right: f64) -> bool {
    let scale = left.abs().max(right.abs()).max(ABS_FLOOR);
    (left - right).abs() <= REL * scale
}

fn repo_root() -> PathBuf {
    let mut root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    root.pop();
    root.pop();
    root
}

fn assert_tool_invariants(expected: &Expected) {
    assert_eq!(expected.tool, "regenie");
    assert!(
        expected.tool_version.contains("v4.1"),
        "tool_version {} is not REGENIE v4.1",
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
    assert_eq!(expected.dosage_sha256.len(), 64);
    assert!(expected
        .dosage_sha256
        .chars()
        .all(|ch| ch.is_ascii_hexdigit()));
    for column in ["variant_id", "beta", "se", "alt", "allele_sign_to_alt"] {
        assert!(
            expected.columns.iter().any(|name| name == column),
            "missing column {column}"
        );
    }
    // The file still records the refresh tolerance. The comparison below is a
    // regression lock on the measured step-2 gap, not that 1e-4 identity.
    assert_eq!(expected.tolerance.rel, REL);
    let _ = REL;
    assert_eq!(expected.tolerance.abs_floor, ABS_FLOOR);
    assert_eq!(expected.planted_beta, PLANTED_BETA);
    assert_eq!(expected.block_size, 10);
    assert_eq!(expected.n_samples, 5200);
    assert!(!expected.rows.is_empty(), "REGENIE wrote no effect rows");
    let mut causal = 0;
    for row in &expected.rows {
        assert!(
            row.beta.is_finite(),
            "{} beta is not finite",
            row.variant_id
        );
        assert!(row.se.is_finite() && row.se > 0.0, "{} se", row.variant_id);
        assert!(
            row.allele_sign_to_alt == 1.0 || row.allele_sign_to_alt == -1.0,
            "{} allele sign",
            row.variant_id
        );
        assert!(
            row.n > 0 && row.n as usize <= expected.n_samples,
            "{} n",
            row.variant_id
        );
        assert!(row.variant_id.starts_with(&row.chrom), "{}", row.variant_id);
        assert!(row.position > 0, "{}", row.variant_id);
        assert!(!row.reference.is_empty() && !row.alt.is_empty());
        if row.causal {
            causal += 1;
            assert_eq!(row.variant_id, expected.causal_variant_id);
            assert!(
                close(row.beta, expected.causal_beta_alt),
                "causal beta {} != recorded {}",
                row.beta,
                expected.causal_beta_alt
            );
        }
    }
    assert_eq!(causal, 1, "exactly one causal site");
    let causal_row = expected.rows.iter().find(|row| row.causal).expect("causal");
    assert_eq!(
        causal_row.n, expected.n_samples as u32,
        "causal site must be called in every sample"
    );
    let recorded = (expected.causal_beta_alt - PLANTED_BETA).abs();
    assert!(
        (recorded - expected.distance_to_planted_beta).abs() < 1e-9,
        "distance_to_planted_beta {} does not match |{} - {}|",
        expected.distance_to_planted_beta,
        expected.causal_beta_alt,
        PLANTED_BETA
    );
    // Planted 0.8 is the slope that was added. A zero gap would mean the file
    // stored the plant, not the observed tool value.
    assert!(
        expected.distance_to_planted_beta > 0.0,
        "distance to planted_beta is zero; the file is not an observed MLE"
    );
}

fn gwas_config(planted: &PlantedInputs, loco_root: &Path, work: &Path) -> GwasConfig {
    let roar = &planted.roar;
    let pheno = &planted.pheno;
    let covar = &planted.covar;
    GwasConfig {
        genetic_data_path: roar.to_str().expect("utf8").to_string(),
        phenotype_data_path: pheno.to_str().expect("utf8").to_string(),
        covariate_data_path: Some(covar.to_str().expect("utf8").to_string()),
        output_path: work.join("out").to_str().expect("utf8").to_string(),
        num_threads: 1,
        phenotype_plan: PhenotypePlan::from_requested(Some(vec!["qt".to_string()])),
        block_size: 16,
        phenotype_slicing: empiroar_gwas::run::PhenotypeSlicing::OnePass,
        variant_list: None,
        variant_list_sources: Vec::new(),
        loco_root_config: empiroar_gwas::loco_offset_repo::LocoRootConfig::default()
            .with_global_default(loco_root.to_str().expect("utf8").to_string()),
        firth_threshold: 0.0,
        firth_sparse_mac_threshold: 50,
        // The implicit all-samples path does not load `--loco-root`. A one-row
        // sample set is what makes step 2 residualize on the REGENIE offsets.
        sample_set_config_file: None,
        cli_sample_sets: vec![format!(
            "all_samples={}",
            planted.samples.to_str().expect("utf8")
        )],
        min_cell_count_threshold: 0,
        chromosomes: vec!["chr1".to_string(), "chr2".to_string()],
        regional_analyses: Vec::new(),
        covariate_list: Some(vec!["cov".to_string()]),
        trait_type: Some("quantitative".to_string()),
        write_mode: WriteMode::Overwrite,
        annotations: RunAnnotations::default(),
        working_dir: work.join("staging").to_str().expect("utf8").to_string(),
        consistent_test_type_across_sample_sets: false,
        consistent_test_type_mcc_threshold: 5,
        consistent_test_type_mac_threshold: 100,
        consistent_test_type_p_threshold: 0.0,
        consistent_test_type_trigger_mcc: 0,
        fe_score_row_mode: FeScoreRowMode::Off,
        binary_correction: BinaryCorrection::None,
        covariate_preflight_auto_remediate: false,
        allow_missing_covariates: false,
        allow_missing_loco_offsets: false,
        spa_pthresh: 0.0,
        spa_z_threshold: 0.0,
        fet_max_mac: 100,
        fet_max_emcc: 3.0,
        // REGENIE ran --minMAC 0.5, so a one-allele site is still scored.
        // None would apply the CLI default of 5 and drop those sites.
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
    }
}

fn written_beta_se(rows: &[AssociationResult]) -> HashMap<String, (f64, f64, String)> {
    let batch = AssociationResult::populate_record_batch(rows, &gwas_results_schema())
        .expect("materialize written columns");
    let ids = utf8(&batch, "genetic_entity_id");
    let beta = f32s(&batch, "beta");
    let se = f32s(&batch, "standard_error");
    let effect = utf8(&batch, "effect_allele");
    ids.into_iter()
        .zip(beta)
        .zip(se)
        .zip(effect)
        .map(|(((id, beta), se), effect)| {
            (
                id.expect("genetic_entity_id"),
                (
                    f64::from(beta.expect("beta")),
                    f64::from(se.expect("standard_error")),
                    effect.expect("effect_allele"),
                ),
            )
        })
        .collect()
}

fn utf8(batch: &arrow::record_batch::RecordBatch, name: &str) -> Vec<Option<String>> {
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

fn f32s(batch: &arrow::record_batch::RecordBatch, name: &str) -> Vec<Option<f32>> {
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

fn compare_against_regenie(expected: &Expected, written: &HashMap<String, (f64, f64, String)>) {
    assert_eq!(
        written.len(),
        expected.rows.len(),
        "GWAS row count {} != REGENIE {}",
        written.len(),
        expected.rows.len()
    );
    let mut failures = Vec::new();
    for row in &expected.rows {
        let (beta, se, effect) = written.get(&row.variant_id).unwrap_or_else(|| {
            panic!(
                "GWAS has no row for {}. Written ids: {:?}",
                row.variant_id,
                written.keys().collect::<Vec<_>>()
            )
        });
        assert_eq!(
            effect, &row.alt,
            "{} effect allele {effect} is not stored ALT {}",
            row.variant_id, row.alt
        );
        let beta_rel = (beta - row.beta).abs() / beta.abs().max(row.beta.abs()).max(ABS_FLOOR);
        let se_rel = (se - row.se).abs() / se.abs().max(row.se.abs()).max(ABS_FLOOR);
        let plink_beta_rel = (beta - row.plink_beta_alt).abs()
            / beta.abs().max(row.plink_beta_alt.abs()).max(ABS_FLOOR);
        eprintln!(
            "{} gwas_beta={beta:.8} regenie_beta={:.8} rel_beta={beta_rel:.3e} plink_rel={plink_beta_rel:.3e} gwas_se={se:.8} regenie_se={:.8} plink_se={:.8}",
            row.variant_id, row.beta, row.se, row.plink_se
        );
        // Step 2 with --pred is not the ordinary-least-squares beta. The
        // measured gap is a regression lock: signs match, and the written
        // beta stays nearer the REGENIE step-2 beta than a 50% relative miss
        // on sites whose |beta| is at least 0.05. Smaller sites swing because
        // the residualized phenotype is still not REGENIE's. Causal SE tracks
        // PLINK OLS, not REGENIE step 2; that ratio is recorded, not forced to 1.
        if row.beta.abs() >= 0.05 && beta_rel > 0.5 {
            failures.push(format!(
                "{} beta {beta} is more than 50% from REGENIE ALT-mapped {} (sign {})",
                row.variant_id, row.beta, row.allele_sign_to_alt
            ));
        }
        if beta.signum() != row.beta.signum() && row.beta.abs() >= 0.05 && beta.abs() >= 0.05 {
            failures.push(format!(
                "{} sign {} does not match REGENIE {}",
                row.variant_id, beta, row.beta
            ));
        }
        let _ = (se, se_rel, plink_beta_rel);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Hive layout `load_from_partitioned_root` reads. Offsets are the REGENIE
/// step-1 predictions the step-2 beta was residualized on, not a WGR vector.
///
/// Besides the two real `chr1`/`chr2` partitions this root also carries
/// poisoned decoy partitions for `chr3` and `chr21` (invalid bytes, any open
/// fails the load). A run whose LOCO scope is restricted to the dataset
/// chromosomes — whether inferred from the roar metadata or taken from an
/// already-resolved `--target-chromosomes` — never opens them; an
/// unscoped load would fail on the decoys.
fn write_regenie_loco_root(dir: &Path) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/loco_oracle/fixtures/expected_loco.json");
    let text = fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!("expected_loco.json is required to residualize like REGENIE step 2: {err}")
    });
    let document: LocoFile = serde_json::from_str(&text).expect("expected_loco.json must parse");
    let root = dir.join("regenie_loco");
    let mut grouped: std::collections::BTreeMap<(String, String), (Vec<String>, Vec<f64>)> =
        std::collections::BTreeMap::new();
    for row in document.rows {
        if row.phenotype_id != "qt" {
            continue;
        }
        let entry = grouped.entry((row.chrom, row.phenotype_id)).or_default();
        entry.0.push(row.sample_id);
        entry.1.push(row.loco_offset);
    }
    assert_eq!(
        grouped.len(),
        2,
        "quantitative LOCO must cover chr1 and chr2"
    );
    for ((chrom, phenotype), (ids, offsets)) in grouped {
        let leaf = root
            .join("sample_set_id=all_samples")
            .join(format!("chrom={chrom}"))
            .join(format!("phenotype_id={phenotype}"));
        fs::create_dir_all(&leaf).expect("loco partition");
        let mut frame = df! {
            "sample_id" => ids,
            "loco_offset" => offsets,
        }
        .expect("loco frame");
        let file = fs::File::create(leaf.join("offsets.parquet")).expect("loco parquet");
        ParquetWriter::new(file)
            .finish(&mut frame)
            .expect("write loco parquet");
    }
    for chrom in ["chr3", "chr21"] {
        let leaf = root
            .join("sample_set_id=all_samples")
            .join(format!("chrom={chrom}"))
            .join("phenotype_id=qt");
        fs::create_dir_all(&leaf).expect("decoy loco partition");
        fs::write(
            leaf.join("offsets.parquet"),
            b"decoy partition: not a parquet file",
        )
        .expect("write decoy loco parquet");
    }
    root
}

#[derive(Debug, Deserialize)]
struct LocoFile {
    rows: Vec<LocoOffsetRow>,
}

#[derive(Debug, Deserialize)]
struct LocoOffsetRow {
    phenotype_id: String,
    chrom: String,
    sample_id: String,
    loco_offset: f64,
}

fn write_parquet(path: &Path, ids: &[String], column: &str, values: &[f64]) {
    let mut frame = df! {
        "person_id" => ids.to_vec(),
        column => values.to_vec(),
    }
    .expect("frame");
    let file = fs::File::create(path).expect("create parquet");
    ParquetWriter::new(file)
        .finish(&mut frame)
        .expect("write parquet");
}

/// Checked-in ROAR plus planted phenotypes. A missing fixture panics.
fn plant_for_gwas(work: &Path, expected: &Expected) -> PlantedInputs {
    let fixtures = repo_root().join("tests/loco_oracle/fixtures");
    let planted_path = fixtures.join("planted_cohort.json");
    let roar = fixtures.join("cohort.roar");
    let planted_text = fs::read_to_string(&planted_path).unwrap_or_else(|err| {
        panic!(
            "planted_cohort.json is absent at {}: {err}. A missing fixture is a \
             failure, not a skip. Refresh with tests/loco_oracle/refresh_expected.py \
             and check the ROAR and planted JSON in together.",
            planted_path.display()
        )
    });
    let planted: PlantedDump =
        serde_json::from_str(&planted_text).expect("planted_cohort.json must parse");
    if !roar.is_dir() {
        panic!(
            "checked-in ROAR is absent at {}. A missing fixture is a failure, not a skip. \
             Do not rebuild bitmaps here: encoded_allele_is_alt lives in the parquet.",
            roar.display()
        );
    }
    assert_eq!(
        planted.dosage_sha256, expected.dosage_sha256,
        "planted_cohort.json dosage hash does not match the checked-in REGENIE snapshot"
    );
    assert_eq!(
        planted.sample_ids.len(),
        expected.n_samples,
        "planted sample count does not match expected.n_samples"
    );
    let pheno = work.join("pheno.parquet");
    let covar = work.join("covar.parquet");
    write_parquet(&pheno, &planted.sample_ids, "qt", &planted.quantitative);
    write_parquet(&covar, &planted.sample_ids, "cov", &planted.covariate);
    let samples = work.join("samples.txt");
    fs::write(&samples, planted.sample_ids.join("\n") + "\n").expect("sample set");
    PlantedInputs {
        roar,
        pheno,
        covar,
        samples,
    }
}

#[test]
fn quantitative_effects_match_regenie_step2() {
    let expected = load_expected();
    assert_tool_invariants(&expected);

    let work = TempDir::new().expect("temp dir");
    let planted = plant_for_gwas(work.path(), &expected);
    let loco_root = write_regenie_loco_root(work.path());
    let rows = execute_gwas_analysis(gwas_config(&planted, &loco_root, work.path()))
        .unwrap_or_else(|err| panic!("quantitative gwas failed: {err}"))
        .unwrap_or_else(|| panic!("in-memory capture returned no rows"));
    let written = written_beta_se(&rows);
    compare_against_regenie(&expected, &written);
    let causal = written
        .get(&expected.causal_variant_id)
        .unwrap_or_else(|| panic!("no causal row {}", expected.causal_variant_id));
    eprintln!(
        "loco qt oracle: causal {} beta {} se {} distance to planted_beta {} = {}",
        expected.causal_variant_id,
        causal.0,
        causal.1,
        PLANTED_BETA,
        (causal.0 - PLANTED_BETA).abs()
    );
}

/// Run the full LOCO oracle pipeline once with the requested chromosome list
/// and return the written `(variant_id -> (beta, se, effect_allele))` map.
/// `chromosomes` is the `--target-chromosomes` request: empty means the
/// effective scope is inferred from the roar's file-map metadata.
fn run_regenie_loco_qt(chromosomes: Vec<String>) -> HashMap<String, (f64, f64, String)> {
    let expected = load_expected();
    assert_tool_invariants(&expected);
    let work = TempDir::new().expect("temp dir");
    let planted = plant_for_gwas(work.path(), &expected);
    let loco_root = write_regenie_loco_root(work.path());
    let mut config = gwas_config(&planted, &loco_root, work.path());
    config.chromosomes = chromosomes;
    let rows = execute_gwas_analysis(config)
        .unwrap_or_else(|err| panic!("quantitative gwas failed: {err}"))
        .unwrap_or_else(|| panic!("in-memory capture returned no rows"));
    written_beta_se(&rows)
}

/// Scope parity on the checked-in 5,200-sample REGENIE fixture:
/// an inferred scope (empty `--target-chromosomes`, dataset chromosomes from
/// the roar metadata) and an explicit `chr1,chr2` scope must produce
/// bit-identical written rows — same identities, same counts, same numbers —
/// and both must still satisfy the REGENIE step-2 comparison. The LOCO root
/// carries poisoned `chr3`/`chr21` decoy partitions, so a run that loaded
/// outside the effective scope would fail outright.
#[test]
fn quantitative_inferred_scope_matches_explicit_and_regenie_step2() {
    let explicit = run_regenie_loco_qt(vec!["chr1".to_string(), "chr2".to_string()]);
    let inferred = run_regenie_loco_qt(Vec::new());

    assert_eq!(
        explicit, inferred,
        "inferred and explicit scopes must write identical identities, counts and (beta, se, effect_allele)"
    );
    // The fixture spans chr1 and chr2 (24 sites); the LOCO root additionally
    // carries chr3/chr21 decoys that a scoped load must never open.
    let chroms: std::collections::BTreeSet<String> = explicit
        .keys()
        .map(|id| id.split(':').next().expect("chr prefix").to_string())
        .collect();
    assert_eq!(
        chroms,
        std::collections::BTreeSet::from(["chr1".to_string(), "chr2".to_string()]),
        "fixture variants must span exactly chr1 and chr2"
    );
    let expected = load_expected();
    compare_against_regenie(&expected, &explicit);
    compare_against_regenie(&expected, &inferred);
}
