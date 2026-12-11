//! Binary case-count gate: skip a detected-binary phenotype before Level 0.
//!
//! The fixture is small on purpose. Every assertion reads the published
//! sidecar -- the diagnostics array and each kept phenotype's
//! `cpu_time_level_0_seconds` -- rather than the numeric offsets, so no
//! library-side test hook is needed to prove a gated pair did no Level 0 work.
//!
//! The counting and gate-resolution units these runs exercise are covered
//! without a genotype panel in `empiroar_wgr::runner::case_count_tests`, which
//! is what keeps the gate under test on hosts whose BLAS cannot run Level 0.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::phenotype::CaseCountGate;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_identity::sample_utils::SampleSet;
use empiroar_repos::covariate_repo::ParquetCovariateRepository;
use empiroar_repos::phenotype_repo::ParquetWidePhenotypeRepo;
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_storage::WriteMode;
use empiroar_wgr::cohort::WgrCohort;
use empiroar_wgr::entities::{GramStrategy, WgrConfig, WgrErrorKind, WgrPhenotypeRunStatus};
use empiroar_wgr::run::{run_simple_wgr_loco_generation, run_simple_wgr_with_case_count_gate};
use empiroar_wgr::runner::DefaultWgrRunner;
use empiroar_wgr::traits::{LocoExporter, WgrRunner};
use empiroar_wgr::SimpleWgrConfig;
use polars::prelude::*;

const N_SAMPLES: usize = 80;
const N_VARIANTS: usize = 24;
const BLOCK_SIZE: usize = 8;
/// EUR is the first half. AFR is the second.
const EUR_END: usize = 40;
/// Sixteen rare_afr cases in EUR (every other sample), then eight in AFR.
/// The first five AFR cases have a missing covariate, so AFR analyzes three.
/// EUR's sixteen are spread across the half so a 5-fold fit has cases in
/// every fold when the override test keeps that cohort.
const RARE_AFR_END: usize = 48;
const AFR_MISSING_END: usize = 45;
const COMMON: &str = "common";
const RARE_AFR: &str = "rare_afr";
const QT: &str = "qt";
const EMPTY: &str = "empty";

fn sample_id(index: usize) -> String {
    format!("S{index:03}")
}

fn sample_ids() -> Vec<String> {
    (0..N_SAMPLES).map(sample_id).collect()
}

fn eur_ids() -> Vec<String> {
    (0..EUR_END).map(sample_id).collect()
}

fn afr_ids() -> Vec<String> {
    (EUR_END..N_SAMPLES).map(sample_id).collect()
}

fn sample_index(id: &str) -> usize {
    id[1..].parse().unwrap()
}

/// Two chromosomes, with dosages that vary inside each cohort.
fn dosage(variant: usize, sample: usize) -> u8 {
    match (variant.wrapping_mul(3) + sample) % 4 {
        0 => 0,
        3 => 2,
        _ => 1,
    }
}

fn genotypes(ids: &[String]) -> Vec<ETXRoaringGenotype> {
    (0..N_VARIANTS)
        .map(|variant| {
            let chrom = if variant < N_VARIANTS / 2 {
                "chr1"
            } else {
                "chr2"
            };
            let mut genotype = ETXRoaringGenotype::new(format!("{chrom}:{}:A:T", 1000 + variant));
            for (idx, id) in ids.iter().enumerate() {
                let sample = sample_index(id);
                match dosage(variant, sample) {
                    1 => genotype.hets.add(idx as u32),
                    2 => genotype.encoded_homs.add(idx as u32),
                    _ => {}
                }
            }
            genotype
        })
        .collect()
}

fn write_table(path: &Path, frame: &mut DataFrame) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let mut file = fs::File::create(path).unwrap();
    ParquetWriter::new(&mut file).finish(frame).unwrap();
}

fn write_id_file(path: &Path, ids: &[String]) {
    fs::write(path, ids.join("\n") + "\n").unwrap();
}

/// Phenotype values in master-index order.
///
/// `rare_afr` has 24 ones in the raw table (16 EUR, 8 AFR). Five of the
/// eight AFR cases have a missing covariate, so the analyzed AFR count is 3.
fn phenotype_column(name: &str, ids: &[String]) -> Series {
    let values: Vec<f64> = ids
        .iter()
        .map(|id| {
            let sample = sample_index(id);
            match name {
                COMMON => {
                    if sample % 2 == 0 {
                        1.0
                    } else {
                        0.0
                    }
                }
                RARE_AFR => {
                    if (sample < EUR_END && sample % 2 == 0)
                        || (EUR_END..RARE_AFR_END).contains(&sample)
                    {
                        1.0
                    } else {
                        0.0
                    }
                }
                QT => sample as f64 * 0.1 + 0.3,
                _ => 0.0,
            }
        })
        .collect();
    Series::new(name.into(), values)
}

struct Fixture {
    dir: PathBuf,
    roar: PathBuf,
    phenotype: PathBuf,
    covariate: PathBuf,
    eur_file: PathBuf,
    afr_file: PathBuf,
    ids: Vec<String>,
    _tmp: tempfile::TempDir,
}

impl Fixture {
    fn write() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().to_path_buf();
        let ids = sample_ids();
        let roar = dir.join("genotypes.roar");
        let variants = genotypes(&ids);
        ParquetGenotypeRepository::build_dataset(&variants, ids.clone())
            .output_path(roar.to_str().unwrap())
            .description("case-count gate fixture")
            .rows_per_batch(4)
            .threads(1)
            .build()
            .expect("roar dataset");

        let phenotype = dir.join("pheno.parquet");
        let mut pheno = DataFrame::new_infer_height(vec![
            Series::new("person_id".into(), ids.clone()).into(),
            phenotype_column(COMMON, &ids).into(),
            phenotype_column(RARE_AFR, &ids).into(),
            phenotype_column(QT, &ids).into(),
            phenotype_column(EMPTY, &ids).into(),
        ])
        .unwrap();
        write_table(&phenotype, &mut pheno);

        let covariate = dir.join("cov.parquet");
        let pc1: Vec<Option<f64>> = ids
            .iter()
            .map(|id| {
                let sample = sample_index(id);
                // The first five AFR rare_afr cases are incomplete, so they
                // leave the analyzed cohort and the remaining AFR case count
                // is below the threshold the raw table clears.
                if (EUR_END..AFR_MISSING_END).contains(&sample) {
                    None
                } else {
                    Some((sample as f64) * 0.01)
                }
            })
            .collect();
        let mut cov = DataFrame::new_infer_height(vec![
            Series::new("person_id".into(), ids.clone()).into(),
            Series::new("PC1".into(), pc1).into(),
        ])
        .unwrap();
        write_table(&covariate, &mut cov);

        let eur_file = dir.join("eur.txt");
        let afr_file = dir.join("afr.txt");
        write_id_file(&eur_file, &eur_ids());
        write_id_file(&afr_file, &afr_ids());

        Self {
            dir,
            roar,
            phenotype,
            covariate,
            eur_file,
            afr_file,
            ids,
            _tmp: tmp,
        }
    }

    fn output(&self, name: &str) -> PathBuf {
        self.dir.join("out").join(name)
    }

    fn simple_config(&self, output_name: &str, sample_sets: Vec<String>) -> SimpleWgrConfig {
        SimpleWgrConfig {
            genetic_data_path: self.roar.to_str().unwrap().to_string(),
            phenotype_data_path: self.phenotype.to_str().unwrap().to_string(),
            covariate_data_path: self.covariate.to_str().unwrap().to_string(),
            output_path: self.output(output_name).to_str().unwrap().to_string(),
            num_threads: 1,
            target_phenotypes: vec![COMMON.to_string(), RARE_AFR.to_string(), QT.to_string()],
            chromosomes: vec!["chr1".to_string(), "chr2".to_string()],
            block_size: BLOCK_SIZE,
            prefetch_depth: 0,
            phenotype_batch_size: None,
            enable_level0_caching: false,
            level0_cache_dir: None,
            force_recompute_level0: false,
            trait_type: None,
            sample_set_id: "all_samples".to_string(),
            sample_set_config: None,
            sample_sets,
            variants: None,
            variant_qc: empiroar_variant_ops::VariantQcCliPolicy::default(),
            covariate_list: Some(vec!["PC1".to_string()]),
            allow_missing_covariates: true,
            write_mode: WriteMode::ErrorIfExists,
            annotations: RunAnnotations::default(),
            gram_strategy: GramStrategy::Independent,
            emit_fold_assignments: false,
            load_fold_assignments_path: None,
            resource_profile_enabled: false,
            resource_profile_interval_seconds: 10.0,
            resource_profile_output_timeseries: None,
            sample_id_column: "person_id".to_string(),
            level0_schedule: empiroar_wgr::Level0Schedule::InMemory,
            quantitative_sample_floor:
                empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(),
        }
    }
}

fn gate(min_cases: Option<u32>, overrides: &[(&str, u32)]) -> CaseCountGate {
    CaseCountGate {
        min_cases,
        case_overrides: overrides
            .iter()
            .map(|(id, value)| ((*id).to_string(), *value))
            .collect(),
        ..CaseCountGate::off()
    }
}

fn read_sidecar(output: &Path) -> serde_json::Value {
    let metadata = output.join("metadata");
    let file = fs::read_dir(&metadata)
        .unwrap_or_else(|_| panic!("sidecar dir {}", metadata.display()))
        .find_map(|entry| {
            let path = entry.ok()?.path();
            let name = path.file_name()?.to_str()?.to_string();
            name.starts_with("wgr_run__").then_some(path)
        })
        .expect("wgr sidecar");
    let line = fs::read_to_string(file).unwrap();
    serde_json::from_str(line.lines().next().unwrap()).unwrap()
}

fn insufficient_cases(sidecar: &serde_json::Value) -> Vec<serde_json::Value> {
    sidecar["analysis_specific"]["error_summary"]["diagnostics"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter(|record| record["kind"] == "insufficient_cases")
        .collect()
}

fn phenotype_results(sidecar: &serde_json::Value, sample_set: &str) -> Vec<serde_json::Value> {
    let sets = sidecar["analysis_specific"]["sample_sets"]
        .as_array()
        .unwrap();
    let set = sets
        .iter()
        .find(|set| set["sample_set_id"] == sample_set)
        .unwrap_or_else(|| panic!("missing sample set {sample_set}"));
    set["phenotype_results"].as_array().cloned().unwrap()
}

fn ids_of(rows: &[serde_json::Value]) -> Vec<String> {
    rows.iter()
        .map(|row| row["phenotype_id"].as_str().unwrap().to_string())
        .collect()
}

/// Level 0 CPU time for one (sample set, phenotype) pair as the sidecar
/// publishes it. `None` means the pair never reached Level 0. A skip still
/// has a phenotype-result row; its CPU time field is absent. Using the
/// published field keeps the assertion off any library-side test hook.
fn level0_seconds(
    sidecar: &serde_json::Value,
    sample_set: &str,
    phenotype_id: &str,
) -> Option<f64> {
    phenotype_results(sidecar, sample_set)
        .iter()
        .find(|row| row["phenotype_id"] == phenotype_id)
        .and_then(|row| row["cpu_time_level_0_seconds"].as_f64())
}

fn entered_level0(sidecar: &serde_json::Value, sample_set: &str, phenotype_id: &str) -> bool {
    level0_seconds(sidecar, sample_set, phenotype_id).is_some()
}

/// The distinct `trait_type` values across one (sample set, phenotype)'s
/// offsets files on both chromosomes. Every row must carry one.
fn offsets_trait_types(output: &Path, sample_set: &str, phenotype_id: &str) -> Vec<String> {
    let mut found = std::collections::BTreeSet::new();
    for chrom in ["chr1", "chr2"] {
        let leaf = output
            .join(format!("sample_set_id={sample_set}"))
            .join(format!("chrom={chrom}"))
            .join(format!("phenotype_id={phenotype_id}"));
        let files: Vec<PathBuf> = fs::read_dir(&leaf)
            .unwrap_or_else(|err| panic!("{}: {err}", leaf.display()))
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "parquet"))
            .collect();
        assert!(!files.is_empty(), "no offsets under {}", leaf.display());
        for path in files {
            let frame = ParquetReader::new(fs::File::open(&path).unwrap())
                .finish()
                .unwrap();
            let column = frame.column("trait_type").unwrap().str().unwrap();
            for value in column.iter() {
                let value =
                    value.unwrap_or_else(|| panic!("null trait_type in {}", path.display()));
                found.insert(value.to_string());
            }
        }
    }
    found.into_iter().collect()
}

#[cfg_attr(
    all(target_arch = "x86_64", target_os = "linux"),
    ignore = "MKL 2020.1 mkl_blas_def_dgemm_kernel_bdz, AMD FMA4 encoding c4 e3 95 69 c0 c0, SIGILL on the Zen CI host."
)]
#[test]
fn the_gated_phenotype_skips_level0_and_its_sibling_does_not() {
    let fixture = Fixture::write();
    let mut config =
        fixture.simple_config("spy", vec![format!("AFR={}", fixture.afr_file.display())]);
    // qt is quantitative and is not gated. It is also not a sibling this
    // fixture can fit: Level 1 rejects it. common is the kept binary sibling.
    config.target_phenotypes = vec![COMMON.to_string(), RARE_AFR.to_string()];
    run_simple_wgr_with_case_count_gate(config, gate(Some(5), &[])).expect("gated AFR run");

    let sidecar = read_sidecar(&fixture.output("spy"));
    assert!(
        !entered_level0(&sidecar, "AFR", RARE_AFR),
        "gated phenotype must not enter Level 0"
    );
    assert!(
        entered_level0(&sidecar, "AFR", COMMON),
        "kept sibling must enter Level 0"
    );
    assert_eq!(
        sidecar["status"], "ok",
        "failures={:?}",
        sidecar["analysis_specific"]["error_summary"]["failures"]
    );
    let diagnostics = insufficient_cases(&sidecar);
    assert_eq!(diagnostics.len(), 1);
    let record = &diagnostics[0];
    assert_eq!(record["work_unit"]["phenotype_id"], RARE_AFR);
    assert_eq!(record["work_unit"]["sample_set_id"], "AFR");
    assert!(
        record["example_detail"]
            .as_str()
            .unwrap()
            .starts_with("Insufficient cases (n_cases="),
        "{}",
        record["example_detail"]
    );
    assert_eq!(record["payload"]["payload_kind"], "case_count_gate");
    assert_eq!(record["payload"]["threshold_source"], "global");
    assert_eq!(record["payload"]["n_cases"], 3);
    let rows = phenotype_results(&sidecar, "AFR");
    let rare = rows
        .iter()
        .find(|row| row["phenotype_id"] == RARE_AFR)
        .expect("a skip is a phenotype-result row");
    assert_eq!(rare["status"], "insufficient_cases");
    assert_eq!(rare["n_cases"], 3);
    assert_eq!(rare["error_stage"], "insufficient_cases");
    assert!(rare["offsets_rel_paths"].as_object().unwrap().is_empty());
    assert!(ids_of(&rows).contains(&COMMON.to_string()));
}

#[cfg_attr(
    all(target_arch = "x86_64", target_os = "linux"),
    ignore = "MKL 2020.1 mkl_blas_def_dgemm_kernel_bdz, AMD FMA4 encoding c4 e3 95 69 c0 c0, SIGILL on the Zen CI host."
)]
#[test]
fn post_intersection_count_uses_analyzed_samples_not_the_raw_table() {
    let fixture = Fixture::write();
    let mut config =
        fixture.simple_config("post", vec![format!("AFR={}", fixture.afr_file.display())]);
    config.target_phenotypes = vec![RARE_AFR.to_string()];
    run_simple_wgr_with_case_count_gate(config, gate(Some(5), &[])).expect("post-intersection");

    let sidecar = read_sidecar(&fixture.output("post"));
    let diagnostics = insufficient_cases(&sidecar);
    let record = &diagnostics[0];
    let n_cases = record["payload"]["n_cases"].as_u64().unwrap();
    assert_eq!(
        n_cases, 3,
        "raw table has 24 cases; AFR analyzes 3 after the missing-covariate drop"
    );
    assert!(record["payload"]["n_controls"].as_u64().unwrap() > 0);
    assert!(
        !entered_level0(&sidecar, "AFR", RARE_AFR),
        "diagnostics={diagnostics:?}"
    );
}

#[cfg_attr(
    all(target_arch = "x86_64", target_os = "linux"),
    ignore = "MKL 2020.1 mkl_blas_def_dgemm_kernel_bdz, AMD FMA4 encoding c4 e3 95 69 c0 c0, SIGILL on the Zen CI host."
)]
#[test]
fn override_last_wins_and_keeps_a_phenotype_the_global_threshold_would_skip() {
    let fixture = Fixture::write();
    let mut config = fixture.simple_config(
        "override",
        vec![
            format!("EUR={}", fixture.eur_file.display()),
            format!("AFR={}", fixture.afr_file.display()),
        ],
    );
    config.target_phenotypes = vec![RARE_AFR.to_string()];
    // The default AFR rare_afr column has three cases clustered at the start
    // of the analyzed list, which cannot fill five CV folds. Rewrite it so
    // EUR stays under the global threshold and AFR has one case in each fold.
    let mut spread = DataFrame::new_infer_height(vec![
        Series::new("person_id".into(), fixture.ids.clone()).into(),
        Series::new(
            RARE_AFR.into(),
            fixture
                .ids
                .iter()
                .map(|id| {
                    let sample = sample_index(id);
                    let eur_case = sample < EUR_END && sample % 4 == 0;
                    let afr_case = sample >= AFR_MISSING_END && (sample - AFR_MISSING_END) % 7 == 0;
                    if eur_case || afr_case {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect::<Vec<f64>>(),
        )
        .into(),
    ])
    .unwrap();
    write_table(&fixture.phenotype, &mut spread);
    // EUR has 10 cases. Global 20 skips EUR. The parser's last AFR pair is 0,
    // which disables the gate there. An unknown id is stored and never matches.
    let active = CaseCountGate::from_pairs(
        Some(20),
        [
            ("AFR".to_string(), 5),
            ("AFR".to_string(), 0),
            ("UNKNOWN".to_string(), 1),
        ],
    );
    assert_eq!(active.case_overrides.get("AFR"), Some(&0));
    run_simple_wgr_with_case_count_gate(config, active).expect("override run");

    let sidecar = read_sidecar(&fixture.output("override"));
    assert_eq!(sidecar["status"], "ok");
    let diagnostics = insufficient_cases(&sidecar);
    assert!(
        diagnostics.iter().any(|record| {
            record["work_unit"]["sample_set_id"] == "EUR"
                && record["payload"]["threshold_source"] == "global"
        }),
        "{diagnostics:?}"
    );
    assert!(diagnostics
        .iter()
        .any(|record| record["work_unit"]["sample_set_id"] == "EUR"));
    assert!(diagnostics
        .iter()
        .all(|record| record["work_unit"]["sample_set_id"] != "AFR"));
    assert!(
        entered_level0(&sidecar, "AFR", RARE_AFR),
        "AFR override of 0 must keep the phenotype"
    );
    assert!(
        !entered_level0(&sidecar, "EUR", RARE_AFR),
        "EUR stays under the global threshold"
    );
    assert_eq!(
        sidecar["analysis_specific"]["parameters"]["min_case_count"],
        20
    );
    assert_eq!(
        sidecar["analysis_specific"]["parameters"]["min_case_count_overrides"]["AFR"],
        0
    );
}

#[cfg_attr(
    all(target_arch = "x86_64", target_os = "linux"),
    ignore = "MKL 2020.1 mkl_blas_def_dgemm_kernel_bdz, AMD FMA4 encoding c4 e3 95 69 c0 c0, SIGILL on the Zen CI host."
)]
#[test]
fn zero_threshold_and_equality_keep_the_phenotype() {
    let fixture = Fixture::write();
    let config = fixture.simple_config("zero", vec![]);
    run_simple_wgr_with_case_count_gate(config, gate(Some(0), &[])).expect("N=0");
    let sidecar = read_sidecar(&fixture.output("zero"));
    // N = 0 gates nothing. `rare_afr` is in the pooled cohort, so both
    // phenotypes stay analyzed work.
    let ids = ids_of(&phenotype_results(&sidecar, "all_samples"));
    assert!(ids.contains(&COMMON.to_string()), "{ids:?}");
    assert!(ids.contains(&RARE_AFR.to_string()), "{ids:?}");
    assert!(entered_level0(&sidecar, "all_samples", COMMON));
    assert!(insufficient_cases(&sidecar).is_empty());
    assert!(sidecar["analysis_specific"]["parameters"]
        .get("min_case_count")
        .is_some());

    let equal = fixture.simple_config("equal", vec![format!("EUR={}", fixture.eur_file.display())]);
    // EUR common has 20 cases (even indices in 0..40). Equality keeps it.
    run_simple_wgr_with_case_count_gate(equal, gate(Some(20), &[])).expect("equality");
    let sidecar = read_sidecar(&fixture.output("equal"));
    assert!(
        entered_level0(&sidecar, "EUR", COMMON),
        "n_cases == N is kept"
    );
    assert!(insufficient_cases(&sidecar)
        .iter()
        .all(|record| record["work_unit"]["phenotype_id"] != COMMON));
}

#[test]
fn all_gated_cohort_returns_ok_without_planning_variants() {
    let fixture = Fixture::write();
    let ids = fixture.ids.clone();
    let genotype_repo = Arc::new(
        ParquetGenotypeRepository::new_with_config(fixture.roar.to_str().unwrap(), 1).unwrap(),
    );
    let mut rare_only = DataFrame::new_infer_height(vec![
        Series::new("person_id".into(), ids.clone()).into(),
        phenotype_column(RARE_AFR, &ids).into(),
    ])
    .unwrap();
    let rare_path = fixture.dir.join("rare_only.parquet");
    write_table(&rare_path, &mut rare_only);
    let phenotype_repo = Arc::new(ParquetWidePhenotypeRepo::new(
        rare_path.to_str().unwrap(),
        ids.clone(),
        Some("person_id".to_string()),
    ));
    let covariate_repo = Arc::new(ParquetCovariateRepository::new_with_covariates(
        fixture.covariate.to_str().unwrap(),
        ids.clone(),
        Some("person_id".to_string()),
        Some(vec!["PC1".to_string()]),
    ));
    // The runner counts the master list it was given. Production restricts
    // that list to the cohort, so this direct call does the same: AFR
    // samples that still have PC1. The three remaining cases are below N.
    let analyzed: Vec<String> = ids
        .iter()
        .filter(|id| {
            let sample = sample_index(id);
            sample >= AFR_MISSING_END
        })
        .cloned()
        .collect();
    let mut runner = DefaultWgrRunner::new().with_repositories(
        genotype_repo,
        phenotype_repo,
        covariate_repo,
        analyzed.clone(),
    );
    let mut samples = croaring::Bitmap::new();
    for (idx, id) in analyzed.iter().enumerate() {
        if sample_index(id) >= EUR_END {
            samples.add(idx as u32);
        }
    }
    let sample_set = SampleSet::new(samples, "AFR".to_string());
    let cohort = WgrCohort {
        sample_set,
        source_path: None,
        variant_qc: empiroar_identity::sample_set_config::SampleSetVariantQcConfig {
            min_mac: Some(1),
            ..Default::default()
        },
        variant_allowlist: None,
        variant_list_filter_source: None,
        variant_list_source: None,
    };
    runner = runner.with_variant_filter(empiroar_wgr::cohort::CohortVariantFilter::from_cohort(
        &cohort,
    ));

    let config = WgrConfig {
        phenotype_ids: vec![RARE_AFR.to_string()],
        sample_set_id: "AFR".to_string(),
        variants_per_block: BLOCK_SIZE,
        case_count_gate: gate(Some(5), &[]),
        phenotype_file_path: Some(rare_path.display().to_string()),
        genotype_file_path: Some(fixture.roar.display().to_string()),
        covariate_file_path: Some(fixture.covariate.display().to_string()),
        write_mode: WriteMode::ErrorIfExists,
        ..WgrConfig::default()
    };
    let results = runner.run_loco_generation(&config).expect("all-gated Ok");
    assert!(results.loco_offsets.predictions.is_empty());
    assert!(results.failed_phenotypes.is_empty());
    assert_eq!(results.gated_phenotypes.len(), 1);
    // The planning-pass counters and the survivor id set are populated in the
    // same step, so absent counters mean the filtered cohort never made its
    // extra pass over the panel.
    assert!(runner.variant_filter_stats().is_none());
    assert!(results
        .timing
        .per_phenotype_cpu_time_level0_seconds
        .is_empty());

    let storage = empiroar_storage::LocalStorageBackend::new();
    let output = fixture.output("all-gated");
    let record = runner
        .export_partitioned_loco_offsets_with(
            &results.loco_offsets,
            "AFR",
            output.to_str().unwrap(),
            &config,
            &results.timing,
            &storage,
            &results.failed_phenotypes,
            &results.per_phenotype_convergence,
            &export_context(&results),
            &empiroar_wgr::traits::LocoExportOptions {
                gated_phenotypes: results.gated_phenotypes.clone(),
                ..Default::default()
            },
        )
        .expect("all-gated export");
    assert!(record.phenotype_ids_processed.is_empty());
    assert_eq!(record.sample_set.phenotype_results.len(), 1);
    let skip = &record.sample_set.phenotype_results[0];
    assert_eq!(skip.phenotype_id, RARE_AFR);
    assert_eq!(skip.status, WgrPhenotypeRunStatus::InsufficientCases);
    assert_eq!(skip.error_stage.as_deref(), Some("insufficient_cases"));
    assert!(skip.offsets_rel_paths.is_empty());
    assert_eq!(skip.n_cases, Some(3));
    let summary = record.reporting.error_summary.expect("diagnostic summary");
    assert_eq!(summary.diagnostics.len(), 1);
    assert_eq!(summary.diagnostics[0].kind, WgrErrorKind::InsufficientCases);
    assert!(summary.failures.is_empty());
    assert_eq!(summary.totals.work_units_planned, 1);
    assert_eq!(summary.totals.work_units_with_results, 0);
}

#[cfg_attr(
    all(target_arch = "x86_64", target_os = "linux"),
    ignore = "MKL 2020.1 mkl_blas_def_dgemm_kernel_bdz, AMD FMA4 encoding c4 e3 95 69 c0 c0, SIGILL on the Zen CI host."
)]
#[test]
fn mixed_gated_and_failed_cohort_returns_ok_and_flips_sidecar_status() {
    const NO_CONTROLS: &str = "no_controls";
    let fixture = Fixture::write();
    let mut config =
        fixture.simple_config("mixed", vec![format!("AFR={}", fixture.afr_file.display())]);
    // Binary across the table, with 35 cases and no controls in analyzed AFR.
    // It clears the case gate, then fails as a degenerate null model before
    // Level 0. A quantitative column empty in AFR would instead be a sample-
    // floor diagnostic, not the genuine failure this mixed outcome needs.
    config.target_phenotypes = vec![RARE_AFR.to_string(), NO_CONTROLS.to_string()];
    let no_controls_values: Vec<f64> = fixture
        .ids
        .iter()
        .map(|id| {
            if sample_index(id) >= EUR_END {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let mut with_no_controls = DataFrame::new_infer_height(vec![
        Series::new("person_id".into(), fixture.ids.clone()).into(),
        phenotype_column(RARE_AFR, &fixture.ids).into(),
        Series::new(NO_CONTROLS.into(), no_controls_values).into(),
    ])
    .unwrap();
    write_table(&fixture.phenotype, &mut with_no_controls);
    run_simple_wgr_with_case_count_gate(config, gate(Some(5), &[])).expect("mixed Ok");

    let sidecar = read_sidecar(&fixture.output("mixed"));
    assert_eq!(
        sidecar["status"],
        "completed_with_failures",
        "failures={:?} diagnostics={:?} totals={:?}",
        sidecar["analysis_specific"]["error_summary"]["failures"],
        sidecar["analysis_specific"]["error_summary"]["diagnostics"],
        sidecar["error_totals"]
    );
    let summary = &sidecar["analysis_specific"]["error_summary"];
    let diagnostics = insufficient_cases(&sidecar);
    assert_eq!(diagnostics.len(), 1);
    assert_eq!(summary["diagnostics"].as_array().unwrap().len(), 1);
    assert_eq!(diagnostics[0]["work_unit"]["phenotype_id"], RARE_AFR);
    assert_eq!(diagnostics[0]["work_unit"]["sample_set_id"], "AFR");
    assert_eq!(diagnostics[0]["payload"]["n_cases"], 3);
    assert_eq!(diagnostics[0]["payload"]["n_controls"], 32);
    let failures = sidecar["analysis_specific"]["error_summary"]["failures"]
        .as_array()
        .unwrap();
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0]["work_unit"]["phenotype_id"], NO_CONTROLS);
    assert_eq!(failures[0]["work_unit"]["sample_set_id"], "AFR");
    assert_eq!(failures[0]["kind"], "degenerate_null_model");
    assert_eq!(
        failures[0]["example_detail"],
        "Degenerate null model: no controls among 35 analyzed samples (n_cases=35, n_controls=0)"
    );
    assert_eq!(sidecar["error_totals"]["work_units_with_failures"], 1);
    let rows = phenotype_results(&sidecar, "AFR");
    assert_eq!(rows.len(), 2);
    let failed = rows
        .iter()
        .find(|row| row["phenotype_id"] == NO_CONTROLS)
        .expect("a failure is a phenotype-result row");
    assert_eq!(failed["status"], "failed");
    assert_eq!(failed["error_stage"], "preprocessing");
    assert!(failed["offsets_rel_paths"].as_object().unwrap().is_empty());
    let rare = rows
        .iter()
        .find(|row| row["phenotype_id"] == RARE_AFR)
        .expect("a skip is a phenotype-result row");
    assert_eq!(rare["status"], "insufficient_cases");
    assert_eq!(rare["n_cases"], 3);
    assert_eq!(rare["n_controls"], 32);
    assert!(rare["offsets_rel_paths"].as_object().unwrap().is_empty());
    assert!(!entered_level0(&sidecar, "AFR", RARE_AFR));
    assert!(!entered_level0(&sidecar, "AFR", NO_CONTROLS));
}

#[cfg_attr(
    all(target_arch = "x86_64", target_os = "linux"),
    ignore = "MKL 2020.1 mkl_blas_def_dgemm_kernel_bdz, AMD FMA4 encoding c4 e3 95 69 c0 c0, SIGILL on the Zen CI host."
)]
#[test]
fn an_all_zero_column_is_a_gate_skip_and_leaves_status_alone() {
    for trait_type in [None, Some("binary")] {
        all_zero_column_is_a_gate_skip(trait_type);
    }
}

fn all_zero_column_is_a_gate_skip(trait_type: Option<&str>) {
    let fixture = Fixture::write();
    let mut config = fixture.simple_config(
        "all-zero",
        vec![format!("AFR={}", fixture.afr_file.display())],
    );
    config.trait_type = trait_type.map(str::to_string);
    config.target_phenotypes = vec![EMPTY.to_string(), COMMON.to_string()];
    let mut pheno = DataFrame::new_infer_height(vec![
        Series::new("person_id".into(), fixture.ids.clone()).into(),
        phenotype_column(COMMON, &fixture.ids).into(),
        phenotype_column(RARE_AFR, &fixture.ids).into(),
        phenotype_column(QT, &fixture.ids).into(),
        phenotype_column(EMPTY, &fixture.ids).into(),
    ])
    .unwrap();
    write_table(&fixture.phenotype, &mut pheno);
    run_simple_wgr_with_case_count_gate(config, gate(Some(5), &[]))
        .unwrap_or_else(|err| panic!("{trait_type:?}: {err}"));

    let sidecar = read_sidecar(&fixture.output("all-zero"));
    // An all-zero column is binary under auto-detection (values all 0, 1
    // or 2) and under --trait-type binary, so in AFR it has no cases.
    // Under an active gate that is the skip the caller asked for: one
    // `insufficient_cases` diagnostic, no `degenerate_null_model` failure,
    // and no change to sidecar status.
    let skipped: Vec<serde_json::Value> = insufficient_cases(&sidecar)
        .into_iter()
        .filter(|record| record["work_unit"]["phenotype_id"] == EMPTY)
        .collect();
    assert_eq!(skipped.len(), 1, "diagnostics={skipped:?}");
    assert_eq!(skipped[0]["payload"]["n_cases"], 0);
    let failures = sidecar["analysis_specific"]["error_summary"]["failures"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        failures
            .iter()
            .all(|record| record["work_unit"]["phenotype_id"] != EMPTY),
        "failures={failures:?}"
    );
    assert_eq!(sidecar["status"], "ok");
    let rows = phenotype_results(&sidecar, "AFR");
    let empty = rows
        .iter()
        .find(|row| row["phenotype_id"] == EMPTY)
        .expect("an all-zero skip is a phenotype-result row");
    assert_eq!(empty["status"], "insufficient_cases");
    assert_eq!(empty["n_cases"], 0);
    assert!(entered_level0(&sidecar, "AFR", COMMON));
}

/// `--trait-type` reaches every cohort's fit: in both
/// EUR and AFR the 0/1 `common` column is fitted as binary (a phenotype
/// result with `n_cases`) under auto-detection and as values under
/// `quantitative`, and `binary` refuses the continuous `qt` column by
/// name. Every offsets row records the type its phenotype was fitted as.
#[cfg_attr(
    all(target_arch = "x86_64", target_os = "linux"),
    ignore = "MKL 2020.1 mkl_blas_def_dgemm_kernel_bdz, AMD FMA4 encoding c4 e3 95 69 c0 c0, SIGILL on the Zen CI host."
)]
#[test]
fn the_trait_type_flag_decides_the_fitted_type() {
    let fixture = Fixture::write();
    let cohorts = || {
        vec![
            format!("EUR={}", fixture.eur_file.display()),
            format!("AFR={}", fixture.afr_file.display()),
        ]
    };
    let fitted_with_cases = |flag: Option<&str>, output: &str| -> Vec<bool> {
        let mut config = fixture.simple_config(output, cohorts());
        config.trait_type = flag.map(str::to_string);
        config.target_phenotypes = vec![COMMON.to_string(), QT.to_string()];
        run_simple_wgr_with_case_count_gate(config, CaseCountGate::off())
            .unwrap_or_else(|err| panic!("{flag:?}: {err}"));
        let sidecar = read_sidecar(&fixture.output(output));
        ["EUR", "AFR"]
            .iter()
            .map(|set| {
                let rows = phenotype_results(&sidecar, set);
                let common = rows
                    .iter()
                    .find(|row| row["phenotype_id"] == COMMON)
                    .unwrap_or_else(|| panic!("{flag:?} {set}: {rows:?}"));
                let fitted_binary = common.get("n_cases").is_some_and(|cases| !cases.is_null());
                let fitted_as = if fitted_binary {
                    "binary"
                } else {
                    "quantitative"
                };
                assert_eq!(
                    offsets_trait_types(&fixture.output(output), set, COMMON),
                    [fitted_as],
                    "{flag:?} {set}"
                );
                fitted_binary
            })
            .collect()
    };
    assert_eq!(fitted_with_cases(None, "detect"), [true, true]);
    assert_eq!(
        fitted_with_cases(Some("quantitative"), "quantitative"),
        [false, false]
    );
    let mut config = fixture.simple_config("binary", cohorts());
    config.trait_type = Some("binary".to_string());
    config.target_phenotypes = vec![COMMON.to_string(), QT.to_string()];
    let error = run_simple_wgr_with_case_count_gate(config, CaseCountGate::off())
        .expect_err("a continuous column is refused under --trait-type binary")
        .to_string();
    assert!(
        error.contains("'qt'") && error.contains("not 0, 1 or 2"),
        "{error}"
    );
}

/// A resumed run over a table split by columns fits a requested phenotype
/// held only by a later file, and still leaves out an id no file holds.
#[cfg_attr(
    all(target_arch = "x86_64", target_os = "linux"),
    ignore = "MKL 2020.1 mkl_blas_def_dgemm_kernel_bdz, AMD FMA4 encoding c4 e3 95 69 c0 c0, SIGILL on the Zen CI host."
)]
#[test]
fn a_resume_fits_a_phenotype_held_only_by_a_later_file() {
    let fixture = Fixture::write();
    let split = fixture.dir.join("split");
    fs::create_dir_all(&split).unwrap();
    let alt: Vec<f64> = fixture
        .ids
        .iter()
        .map(|id| f64::from(u8::from(sample_index(id).is_multiple_of(3))))
        .collect();
    for (file, column) in [
        ("a.parquet", phenotype_column(COMMON, &fixture.ids)),
        ("b.parquet", Series::new("alt".into(), alt)),
    ] {
        let mut frame = DataFrame::new_infer_height(vec![
            Series::new("person_id".into(), fixture.ids.clone()).into(),
            column.into(),
        ])
        .unwrap();
        write_table(&split.join(file), &mut frame);
    }
    let run = |targets: &[&str], write_mode: WriteMode| {
        let mut config = fixture.simple_config("split", Vec::new());
        config.phenotype_data_path = split.display().to_string();
        config.target_phenotypes = targets.iter().map(|id| id.to_string()).collect();
        config.write_mode = write_mode;
        run_simple_wgr_with_case_count_gate(config, CaseCountGate::off()).unwrap();
    };
    let partition = |phenotype: &str| {
        fixture
            .output("split")
            .join("sample_set_id=all_samples")
            .join("chrom=chr1")
            .join(format!("phenotype_id={phenotype}"))
    };
    run(&[COMMON], WriteMode::ErrorIfExists);
    assert!(partition(COMMON).exists() && !partition("alt").exists());
    run(&[COMMON, "alt", "absent"], WriteMode::AppendSkipExisting);
    assert!(
        partition("alt").exists(),
        "the later file's phenotype is fitted"
    );
    assert!(!partition("absent").exists());
}

#[test]
fn explicit_quantitative_plus_active_gate_fails_before_any_repository_opens() {
    let missing = PathBuf::from("/no/such/case-count-gate-repo");
    let config = SimpleWgrConfig {
        genetic_data_path: missing.display().to_string(),
        phenotype_data_path: missing.display().to_string(),
        covariate_data_path: missing.display().to_string(),
        output_path: missing.display().to_string(),
        num_threads: 1,
        target_phenotypes: Vec::new(),
        chromosomes: Vec::new(),
        block_size: 8,
        prefetch_depth: 0,
        phenotype_batch_size: None,
        enable_level0_caching: false,
        level0_cache_dir: None,
        force_recompute_level0: false,
        trait_type: Some("quantitative".to_string()),
        sample_set_id: "all_samples".to_string(),
        sample_set_config: None,
        sample_sets: Vec::new(),
        variants: None,
        variant_qc: empiroar_variant_ops::VariantQcCliPolicy::default(),
        covariate_list: None,
        allow_missing_covariates: false,
        write_mode: WriteMode::ErrorIfExists,
        annotations: RunAnnotations::default(),
        gram_strategy: GramStrategy::Independent,
        emit_fold_assignments: false,
        load_fold_assignments_path: None,
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
        sample_id_column: "person_id".to_string(),
        level0_schedule: empiroar_wgr::Level0Schedule::InMemory,
        quantitative_sample_floor: empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(
        ),
    };
    let err = run_simple_wgr_with_case_count_gate(config, gate(Some(5), &[]))
        .expect_err("quantitative plus an active gate");
    assert_eq!(
        err.to_string(),
        "--min-case-count and --min-control-count require a binary trait; --trait-type quantitative was set"
    );
    assert!(!missing.exists());
}

#[test]
fn an_off_gate_allows_explicit_quantitative_trait_type() {
    let missing = PathBuf::from("/no/such/case-count-gate-repo");
    let config = SimpleWgrConfig {
        genetic_data_path: missing.display().to_string(),
        phenotype_data_path: missing.display().to_string(),
        covariate_data_path: missing.display().to_string(),
        output_path: missing.display().to_string(),
        num_threads: 1,
        target_phenotypes: Vec::new(),
        chromosomes: Vec::new(),
        block_size: 8,
        prefetch_depth: 0,
        phenotype_batch_size: None,
        enable_level0_caching: false,
        level0_cache_dir: None,
        force_recompute_level0: false,
        trait_type: Some("quantitative".to_string()),
        sample_set_id: "all_samples".to_string(),
        sample_set_config: None,
        sample_sets: Vec::new(),
        variants: None,
        variant_qc: empiroar_variant_ops::VariantQcCliPolicy::default(),
        covariate_list: None,
        allow_missing_covariates: false,
        write_mode: WriteMode::ErrorIfExists,
        annotations: RunAnnotations::default(),
        gram_strategy: GramStrategy::Independent,
        emit_fold_assignments: false,
        load_fold_assignments_path: None,
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
        sample_id_column: "person_id".to_string(),
        level0_schedule: empiroar_wgr::Level0Schedule::InMemory,
        quantitative_sample_floor: empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(
        ),
    };
    let err = run_simple_wgr_loco_generation(config).expect_err("off gate still opens the repo");
    assert!(
        !err.to_string().contains("--min-case-count"),
        "an off gate must not reject quantitative: {err}"
    );
}

fn export_context(results: &empiroar_wgr::WgrResults) -> empiroar_wgr::entities::WgrExportContext {
    empiroar_wgr::entities::WgrExportContext {
        global_sample_intersection: Default::default(),
        sample_set_phenotype_counts: Vec::new(),
        genotype_file_sample_count: N_SAMPLES,
        per_phenotype_counts: results.per_phenotype_counts.clone(),
        covariate_missingness: None,
    }
}
