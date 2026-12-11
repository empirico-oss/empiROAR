//! REGENIE v4.1 oracle on a cohort with genotype and phenotype missingness.
//!
//! `tests/loco_oracle/fixtures/missingness/` is a second snapshot. It does not
//! share a dosage hash with `fixtures/cohort.roar`. Refresh with
//! `tests/loco_oracle/refresh_missingness.py`. This test reads the snapshot
//! and does not invoke REGENIE.
//!
//! Both programs mean-impute a missing genotype to the called mean and write
//! `n_samples` as that called count. N is asserted on every site. Unmasked
//! effects are compared. Each phenotype still has its own missing mask, so a
//! sliced run is a different sample set per phenotype.
//!
//! `design_differences` records three definition differences. They are not a
//! missing-genotype fit difference, and the 0.001 gate is not loosened:
//! quantitative full-model SE versus REGENIE's null score SE, Firth
//! likelihood-ratio SE versus REGENIE's curvature SE (beta relative 0.0014),
//! and the SPA statistic on the causal site. That site's saddlepoint tail is
//! below the f64 range. Empiroar writes it as an SPA row with p at the 1e-308
//! floor and the log-space `neg_log10_p_value`, which this test pins.
//! REGENIE writes an adjusted chi-square of 1404.
//!
//! The effect comparison is the score beta and its standard error on an
//! unmasked site, for quantitative, Firth, and SPA. Both must stay within
//! 0.001 relative of REGENIE (`|a - b| / max(|a|, |b|) <= 0.001`). Masked
//! sites stay an N assertion.
//!
//! Two samples are excluded from the GWAS sample set: `tsk_013851` and
//! `tsk_009156`. Their binary LOCO offsets are 729 to 854, which pins the
//! logistic null so the scan writes no beta. They stay in the LOCO file.
//! The expected effects are REGENIE step 2 with the same `--keep`.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use empiroar_gwas::run::{execute_gwas_analysis, GwasConfig, PhenotypeSlicing};
use empiroar_gwas::vectorized_batch_processor::FeScoreRowMode;
use empiroar_gwas::{GwasOutputSchema, PhenotypePlan};
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_storage::WriteMode;
use polars::prelude::{df, ParquetReader, ParquetWriter, SerReader};
use serde::Deserialize;
use serde_json::Value;
use tempfile::TempDir;

use empiroar_gwas::binary_correction::BinaryCorrection;

const REL: f64 = 1e-3;
const ABS_FLOOR: f64 = 1e-6;
/// Unmasked score beta and SE must agree to 0.001 relative. A value of 0.999
/// on the smaller number is the same bound: `|a - b| / max(|a|, |b|) <= 0.001`.
const EFFECT_REL: f64 = 1e-3;
/// `stats::P_FLOOR`, the smallest p the GWAS writer reports.
const P_FLOOR: f64 = 1e-308;
const CAUSAL_SITE: &str = "chr1:23692:T:C";
/// The SPA run's `neg_log10_p_value` on [`CAUSAL_SITE`] at full precision,
/// the same at every slicing width. `expected_effects.json` records it to two
/// decimals in the SPA design difference. The tail is below the f64 range, so
/// `p_value` is [`P_FLOOR`].
const CAUSAL_SPA_NEG_LOG10_P: [(&str, f64); 2] =
    [("bt1", 684.742_726_077_234_6), ("bt2", 670.184_922_862_801)];

#[derive(Debug, Deserialize)]
struct Effects {
    tool: String,
    tool_version: String,
    dosage_sha256: String,
    tolerance: Tolerance,
    runs: BTreeMap<String, Vec<EffectRow>>,
    design_differences: Vec<Value>,
    n_samples: usize,
    block_size: usize,
}

#[derive(Debug, Deserialize)]
struct Tolerance {
    rel: f64,
    abs_floor: f64,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct EffectRow {
    phenotype_id: String,
    variant_id: String,
    alt: String,
    beta: f64,
    se: f64,
    n: u32,
    genotype_handling: String,
    role: String,
}

#[derive(Debug, Deserialize)]
struct Planted {
    dosage_sha256: String,
    sample_ids: Vec<String>,
    covariate: Vec<f64>,
    traits: Vec<String>,
    phenotypes: BTreeMap<String, Vec<Option<f64>>>,
    phenotype_missing_counts: BTreeMap<String, usize>,
    genotype_missingness: GenotypeMissingness,
    n_samples: usize,
}

#[derive(Debug, Deserialize)]
struct GenotypeMissingness {
    n_sites_with_missing: usize,
    sites: Vec<MissingSite>,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct MissingSite {
    role: String,
    chrom: String,
    n_missing: usize,
}

#[derive(Debug, Deserialize)]
struct LocoFile {
    dosage_sha256: String,
    rows: Vec<LocoRow>,
    n_samples: usize,
    traits: Vec<String>,
    omitted_missing_phenotype: BTreeMap<String, usize>,
}

#[derive(Debug, Deserialize)]
struct LocoRow {
    phenotype_id: String,
    chrom: String,
    sample_id: String,
    loco_offset: f64,
}

fn repo_root() -> PathBuf {
    let mut root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    root.pop();
    root.pop();
    root
}

fn fixtures() -> PathBuf {
    repo_root().join("tests/loco_oracle/fixtures/missingness")
}

fn load_json<T: for<'de> Deserialize<'de>>(name: &str) -> T {
    let path = fixtures().join(name);
    let text = fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!(
            "{name} is absent at {}: {err}. Refresh with \
             tests/loco_oracle/refresh_missingness.py. A missing file is a failure, not a skip.",
            path.display()
        )
    });
    serde_json::from_str(&text).unwrap_or_else(|err| panic!("{name} must parse: {err}"))
}

fn assert_snapshot_contract(effects: &Effects, planted: &Planted) {
    assert_eq!(effects.tool, "regenie");
    assert!(
        effects.tool_version.contains("v4.1"),
        "tool_version {}",
        effects.tool_version
    );
    assert_eq!(effects.dosage_sha256, planted.dosage_sha256);
    assert_eq!(effects.tolerance.rel, REL);
    assert_eq!(effects.tolerance.abs_floor, ABS_FLOOR);
    assert_eq!(effects.n_samples, 25_000);
    assert_eq!(planted.n_samples, 25_000);
    assert_eq!(effects.block_size, 10);
    assert!(
        planted.genotype_missingness.n_sites_with_missing >= 8,
        "snapshot planted {} masked sites",
        planted.genotype_missingness.n_sites_with_missing
    );
    let chroms: std::collections::BTreeSet<&str> = planted
        .genotype_missingness
        .sites
        .iter()
        .map(|site| site.chrom.as_str())
        .collect();
    assert_eq!(chroms, ["chr1", "chr2"].into_iter().collect());
    for role in [
        "spread",
        "heavy",
        "rare",
        "differential_cases",
        "differential_controls",
        "called_monomorphic",
        "cases_all_missing",
        "half_cohort",
        "causal",
    ] {
        assert!(
            planted
                .genotype_missingness
                .sites
                .iter()
                .any(|site| site.role == role),
            "snapshot has no {role} site"
        );
    }
    for (trait_id, count) in &planted.phenotype_missing_counts {
        assert!(*count > 0, "{trait_id} has no missing phenotype");
    }
    let scopes: Vec<&str> = effects
        .design_differences
        .iter()
        .filter_map(|entry| entry.get("scope").and_then(Value::as_str))
        .collect();
    for scope in [
        "quantitative standard error",
        "Firth standard error",
        "SPA tail underflow",
    ] {
        assert!(
            scopes.contains(&scope),
            "design_differences is missing {scope}: {scopes:?}"
        );
    }
    let existing = repo_root().join("tests/loco_oracle/fixtures/planted_cohort.json");
    let existing_text = fs::read_to_string(&existing).expect("existing planted cohort");
    let existing_doc: Value = serde_json::from_str(&existing_text).expect("existing planted json");
    assert_ne!(
        existing_doc["dosage_sha256"].as_str(),
        Some(planted.dosage_sha256.as_str()),
        "the missingness snapshot must not reuse the existing cohort hash"
    );
}

fn write_inputs(work: &Path, planted: &Planted) -> (PathBuf, PathBuf, PathBuf) {
    let pheno = work.join("pheno.parquet");
    let covar = work.join("covar.parquet");
    let samples = work.join("samples.txt");
    let mut columns: Vec<polars::prelude::Column> = vec![polars::prelude::Column::new(
        "person_id".into(),
        planted.sample_ids.clone(),
    )];
    for trait_id in &planted.traits {
        let values = &planted.phenotypes[trait_id];
        let series: Vec<Option<f64>> = values.clone();
        columns.push(polars::prelude::Column::new(trait_id.into(), series));
    }
    let mut frame = polars::prelude::DataFrame::new(planted.sample_ids.len(), columns)
        .expect("phenotype frame");
    let file = fs::File::create(&pheno).expect("pheno parquet");
    ParquetWriter::new(file)
        .finish(&mut frame)
        .expect("write pheno");
    let mut covar_frame = df! {
        "person_id" => planted.sample_ids.clone(),
        "cov" => planted.covariate.clone(),
    }
    .expect("covar frame");
    let covar_file = fs::File::create(&covar).expect("covar parquet");
    ParquetWriter::new(covar_file)
        .finish(&mut covar_frame)
        .expect("write covar");
    let excluded = ["tsk_013851", "tsk_009156"];
    let kept: Vec<&str> = planted
        .sample_ids
        .iter()
        .filter(|sample| !excluded.contains(&sample.as_str()))
        .map(String::as_str)
        .collect();
    assert_eq!(kept.len(), planted.sample_ids.len() - excluded.len());
    fs::write(&samples, kept.join("\n") + "\n").expect("samples");
    (pheno, covar, samples)
}

fn gwas_config(
    work: &Path,
    roar: &Path,
    pheno: &Path,
    covar: &Path,
    samples: &Path,
    loco_root: &Path,
    phenotypes: Vec<String>,
    trait_type: &str,
    correction: BinaryCorrection,
    batch: Option<usize>,
) -> GwasConfig {
    GwasConfig {
        genetic_data_path: roar.to_str().expect("utf8").to_string(),
        phenotype_data_path: pheno.to_str().expect("utf8").to_string(),
        covariate_data_path: Some(covar.to_str().expect("utf8").to_string()),
        output_path: work
            .join(format!("out-{trait_type}-{batch:?}"))
            .to_str()
            .expect("utf8")
            .to_string(),
        num_threads: 1,
        phenotype_plan: PhenotypePlan::from_requested(Some(phenotypes)),
        block_size: 16,
        phenotype_slicing: PhenotypeSlicing::width(
            batch.map(|n| NonZeroUsize::new(n).expect("batch")),
        ),
        variant_list: None,
        variant_list_sources: Vec::new(),
        loco_root_config: empiroar_gwas::loco_offset_repo::LocoRootConfig::default()
            .with_global_default(loco_root.to_str().expect("utf8").to_string()),
        firth_threshold: 0.05,
        firth_sparse_mac_threshold: 50,
        sample_set_config_file: None,
        cli_sample_sets: vec![format!("all_samples={}", samples.to_str().expect("utf8"))],
        min_cell_count_threshold: 0,
        chromosomes: vec!["chr1".to_string(), "chr2".to_string()],
        regional_analyses: Vec::new(),
        covariate_list: Some(vec!["cov".to_string()]),
        trait_type: Some(trait_type.to_string()),
        write_mode: WriteMode::Overwrite,
        annotations: RunAnnotations::default(),
        working_dir: work.join("staging").to_str().expect("utf8").to_string(),
        consistent_test_type_across_sample_sets: false,
        consistent_test_type_mcc_threshold: 5,
        consistent_test_type_mac_threshold: 100,
        consistent_test_type_p_threshold: 0.0,
        consistent_test_type_trigger_mcc: 0,
        fe_score_row_mode: FeScoreRowMode::Off,
        binary_correction: correction,
        covariate_preflight_auto_remediate: false,
        allow_missing_covariates: false,
        allow_missing_loco_offsets: false,
        spa_pthresh: 0.05,
        // REGENIE --pThresh 0.05. A site above that p keeps the score beta
        // in REGENIE's BETA column. z=0 would SPA-correct every site and
        // compare a different statistic.
        spa_z_threshold: empiroar_gwas::vectorized_batch_processor::z_threshold_from_pvalue(0.05),
        fet_max_mac: 0,
        fet_max_emcc: 0.0,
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
        // The comparison reads the parquet the scan writes. The in-memory
        // capture returns no rows for the binary scan on this snapshot.
        return_results_in_memory: false,
        output_schema: GwasOutputSchema::all(),
        prefetch_depth: 0,
        prefetch_read_concurrency: 0,
        case_count_gate: empiroar_core::phenotype::CaseCountGate::off(),
        quantitative_sample_floor: empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(
        ),
        common_carrier_threshold: 1000,
    }
}

struct WrittenEffect {
    beta: Option<f64>,
    se: Option<f64>,
    score_beta: Option<f64>,
    n_samples: u32,
    error_kind: Option<String>,
    regression_type: Option<String>,
    p_value: Option<f64>,
    neg_log10_p_value: Option<f64>,
}

fn written_from_output(output: &Path) -> HashMap<(String, String), WrittenEffect> {
    let mut out = HashMap::new();
    for path in walk_parquet(output) {
        let mut phenotype = None;
        for part in path.components() {
            let text = part.as_os_str().to_string_lossy();
            if let Some(id) = text.strip_prefix("phenotype_id=") {
                phenotype = Some(id.to_string());
            }
        }
        let phenotype = phenotype.expect("phenotype partition");
        let frame = ParquetReader::new(fs::File::open(&path).expect("parquet"))
            .finish()
            .expect("read parquet");
        let ids = frame.column("genetic_entity_id").unwrap().str().unwrap();
        let beta = frame.column("beta").unwrap().f32().unwrap();
        let se = frame.column("standard_error").unwrap().f32().unwrap();
        let score = frame.column("score_beta").unwrap().f32().unwrap();
        let n_samples = frame.column("n_samples").unwrap().u32().unwrap();
        let errors = frame.column("error_kind").unwrap().str().unwrap();
        let regression_types = frame.column("regression_type").unwrap().str().unwrap();
        let p_values = frame.column("p_value").unwrap().f64().unwrap();
        let neg_log10_p_values = frame.column("neg_log10_p_value").unwrap().f64().unwrap();
        for index in 0..frame.height() {
            let Some(id) = ids.get(index) else {
                continue;
            };
            out.insert(
                (phenotype.clone(), id.to_string()),
                WrittenEffect {
                    beta: beta.get(index).map(f64::from),
                    se: se.get(index).map(f64::from),
                    score_beta: score.get(index).map(f64::from),
                    n_samples: n_samples.get(index).unwrap_or(0),
                    error_kind: errors.get(index).map(str::to_string),
                    regression_type: regression_types.get(index).map(str::to_string),
                    p_value: p_values.get(index),
                    neg_log10_p_value: neg_log10_p_values.get(index),
                },
            );
        }
    }
    out
}

fn walk_parquet(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if !dir.exists() {
        return out;
    }
    for entry in fs::read_dir(dir).expect("read output") {
        let path = entry.expect("entry").path();
        if path.starts_with(dir.join("metadata")) {
            continue;
        }
        if path.is_dir() {
            out.extend(walk_parquet(&path));
        } else if path.extension().is_some_and(|ext| ext == "parquet") {
            out.push(path);
        }
    }
    out
}

fn relative(left: f64, right: f64) -> f64 {
    (left - right).abs() / left.abs().max(right.abs()).max(ABS_FLOOR)
}

fn write_loco_root(work: &Path, loco: &LocoFile) -> PathBuf {
    let root = work.join("regenie_loco");
    let mut grouped: BTreeMap<(String, String), (Vec<String>, Vec<f64>)> = BTreeMap::new();
    for row in &loco.rows {
        let entry = grouped
            .entry((row.chrom.clone(), row.phenotype_id.clone()))
            .or_default();
        entry.0.push(row.sample_id.clone());
        entry.1.push(row.loco_offset);
    }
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
    root
}

fn compare_run(
    label: &str,
    expected: &[EffectRow],
    written: &HashMap<(String, String), WrittenEffect>,
) {
    let asserted: Vec<&EffectRow> = expected
        .iter()
        .filter(|row| row.genotype_handling == "mean_impute")
        .collect();
    assert!(
        !asserted.is_empty(),
        "{label} has no mean-imputed site to assert"
    );
    let mut failures = Vec::new();
    for row in expected {
        if row.genotype_handling != "mean_impute" && row.genotype_handling != "drop_missing" {
            failures.push(format!(
                "{label} {} {} handling {} is neither mean_impute nor drop_missing",
                row.phenotype_id, row.variant_id, row.genotype_handling
            ));
        }
    }
    for row in expected {
        let key = (row.phenotype_id.clone(), row.variant_id.clone());
        let Some(written_row) = written.get(&key) else {
            failures.push(format!(
                "{label} {} {} has no written row",
                row.phenotype_id, row.variant_id
            ));
            continue;
        };
        // Written n_samples is the called count. REGENIE's N is the same
        // number: both mean-impute the missing dosage and report N from the
        // called samples. A slice that reused another phenotype's mask would
        // change it. A failed score still writes N.
        if written_row.n_samples != row.n {
            failures.push(format!(
                "{label} {} {} n_samples {} is not REGENIE N {}",
                row.phenotype_id, row.variant_id, written_row.n_samples, row.n
            ));
        }
        if row.genotype_handling != "mean_impute" {
            continue;
        }
        // REGENIE's BETA on a site that did not cross --pThresh is the score
        // beta. Empiroar keeps that in score_beta and puts the SPA-adjusted
        // effect in beta once the gate fires. Compare the score beta. No
        // unmasked site in this snapshot crossed the gate.
        let compared = written_row.score_beta.or(written_row.beta);
        let (Some(beta), Some(se)) = (compared, written_row.se) else {
            failures.push(format!(
                "{label} {} {} wrote a null effect (beta {:?} score {:?} se {:?}, error {:?}); REGENIE scored it",
                row.phenotype_id,
                row.variant_id,
                written_row.beta,
                written_row.score_beta,
                written_row.se,
                written_row.error_kind
            ));
            continue;
        };
        let beta_rel = relative(beta, row.beta);
        let se_rel = relative(se, row.se);
        // Both programs see the same called dosages on an unmasked site.
        // 0.001 relative is the agreement bound for the score beta and SE.
        if beta_rel > EFFECT_REL {
            failures.push(format!(
                "{label} {} {} beta {beta} is more than 0.001 relative from REGENIE {} (rel {beta_rel})",
                row.phenotype_id, row.variant_id, row.beta
            ));
        }
        if se_rel > EFFECT_REL {
            failures.push(format!(
                "{label} {} {} se {se} is more than 0.001 relative from REGENIE {} (rel {se_rel})",
                row.phenotype_id, row.variant_id, row.se
            ));
        }
        eprintln!(
            "{label} {} {} beta {beta:.6} regenie {:.6} rel {beta_rel:.3e} se {se:.6} regenie {:.6}",
            row.phenotype_id, row.variant_id, row.beta, row.se
        );
    }
    let recorded = expected
        .iter()
        .filter(|row| row.genotype_handling == "drop_missing")
        .count();
    assert!(recorded > 0, "{label} recorded no drop-missing site");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn assert_causal_spa_tail(label: &str, written: &HashMap<(String, String), WrittenEffect>) {
    for (phenotype, expected_neg_log10_p) in CAUSAL_SPA_NEG_LOG10_P {
        let row = written
            .get(&(phenotype.to_string(), CAUSAL_SITE.to_string()))
            .unwrap_or_else(|| panic!("{label} {phenotype} has no {CAUSAL_SITE} row"));
        assert_eq!(
            (row.regression_type.as_deref(), row.p_value),
            (Some("SPA"), Some(P_FLOOR)),
            "{label} {phenotype} {CAUSAL_SITE} error {:?}",
            row.error_kind
        );
        let neg_log10_p = row
            .neg_log10_p_value
            .unwrap_or_else(|| panic!("{label} {phenotype} {CAUSAL_SITE} neg_log10_p_value"));
        assert!(
            (neg_log10_p - expected_neg_log10_p).abs() <= 1e-6 * expected_neg_log10_p,
            "{label} {phenotype} {CAUSAL_SITE} neg_log10_p_value {neg_log10_p} vs recorded \
             {expected_neg_log10_p}"
        );
    }
}

#[test]
fn missingness_snapshot_matches_regenie_on_unmasked_sites_at_every_width() {
    let effects: Effects = load_json("expected_effects.json");
    let planted: Planted = load_json("planted_cohort.json");
    let loco: LocoFile = load_json("expected_loco.json");
    assert_snapshot_contract(&effects, &planted);
    assert_eq!(loco.dosage_sha256, planted.dosage_sha256);
    assert_eq!(loco.n_samples, planted.n_samples);
    assert!(loco.traits.iter().any(|trait_id| trait_id == "qt1"));
    assert!(loco.traits.iter().any(|trait_id| trait_id == "bt1"));
    assert!(!loco.omitted_missing_phenotype.is_empty());

    let roar = fixtures().join("cohort.roar");
    assert!(
        roar.is_dir(),
        "missingness ROAR is absent at {}",
        roar.display()
    );

    let runs = [
        (
            "qt",
            "quantitative",
            BinaryCorrection::None,
            vec!["qt1".to_string(), "qt2".to_string()],
        ),
        (
            "firth",
            "binary",
            BinaryCorrection::Firth,
            vec!["bt1".to_string(), "bt2".to_string()],
        ),
        (
            "spa",
            "binary",
            BinaryCorrection::Spa,
            vec!["bt1".to_string(), "bt2".to_string()],
        ),
    ];
    for (label, trait_type, correction, phenotypes) in runs {
        for batch in [None, Some(1usize), Some(2usize)] {
            let work = TempDir::new().expect("temp dir");
            let (pheno, covar, samples) = write_inputs(work.path(), &planted);
            let loco_root = write_loco_root(work.path(), &loco);
            let config = gwas_config(
                work.path(),
                &roar,
                &pheno,
                &covar,
                &samples,
                &loco_root,
                phenotypes.clone(),
                trait_type,
                correction,
                batch,
            );
            let output = work.path().join(format!("out-{trait_type}-{batch:?}"));
            execute_gwas_analysis(config)
                .unwrap_or_else(|err| panic!("{label} batch {batch:?} failed: {err}"));
            let n_files = walk_parquet(&output).len();
            if n_files == 0 {
                panic!(
                    "{label} batch {batch:?} wrote no parquet under {}",
                    output.display()
                );
            }
            let written = written_from_output(&output);
            for phenotype in &phenotypes {
                let key = format!("{label}:{phenotype}");
                let expected = effects
                    .runs
                    .get(&key)
                    .unwrap_or_else(|| panic!("no {key} rows"));
                compare_run(&format!("{key} batch {batch:?}"), expected, &written);
            }
            if correction == BinaryCorrection::Spa {
                assert_causal_spa_tail(&format!("{label} batch {batch:?}"), &written);
            }
        }
    }
}
