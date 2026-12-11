//! Shared fixture for the GWAS storage-policy contract tests.
//!
//! Each policy test binary is its own integration-test process (the same
//! isolation rule the storage lifecycle suites apply), so this module is
//! `#[path]`-included per binary rather than shared through a `#[cfg(test)]`
//! in-crate helper: a process-global owner record cannot be asserted from
//! two processes at once, and one binary may only accept a policy once.
//!
//! The fixture builds the smallest dataset a full streaming GWAS run accepts
//! — a two-chromosome roar dataset (32 variants, 20 samples) plus a wide
//! quantitative phenotype parquet — and a [`GwasConfig`] literal mirroring
//! `test_support::minimal_gwas_config` (which is `#[cfg(test)]` and therefore
//! not visible to integration tests). The config carries **no storage
//! budget**: remote I/O consumes the policy the test's own composition root
//! accepts, and there is no budget argument a caller could forward.

use std::error::Error;
use std::path::{Path, PathBuf};

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_gwas::run::{defaults, GwasConfig};
use empiroar_gwas::{FeScoreRowMode, PhenotypePlan};
use empiroar_settings::{Source, Sourced};
use empiroar_storage::{StorageWorkers, WriteMode};
use polars::prelude::*;

pub const N_SAMPLES: usize = 20;

fn sample_id(i: usize) -> String {
    format!("S{i:02}")
}

fn make_variant(variant_id: &str, n_samples: usize, seed: u32) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(variant_id.to_string());
    for i in 0..n_samples {
        // Nonlinear in sample index so genotypes are not collinear with the
        // phenotype values.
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

/// A tiny valid roar dataset plus phenotype parquet under one temp root.
pub struct BudgetFixture {
    pub root: PathBuf,
    pub genetic: PathBuf,
    pub phenotype: PathBuf,
    pub working_dir: PathBuf,
}

fn write_parquet(path: &Path, mut df: DataFrame) -> Result<(), Box<dyn Error>> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::fs::File::create(path)?;
    ParquetWriter::new(file).finish(&mut df)?;
    Ok(())
}

impl BudgetFixture {
    pub fn build(tag: &str) -> Result<Self, Box<dyn Error>> {
        let root = std::env::temp_dir().join(format!(
            "empiroar-gwas-policy-{}-{}",
            tag,
            std::process::id()
        ));
        std::fs::create_dir_all(&root)?;

        let genetic = root.join("geno");
        let sample_ids: Vec<String> = (0..N_SAMPLES).map(sample_id).collect();
        let mut genotypes = Vec::new();
        // Sized so the run reliably outlives the resource-profiler's initial
        // sampling warm-up (~200 ms): the policy tests must observe an
        // actual time-series write, and a too-fast run collects no samples.
        for chrom in [1u32, 2] {
            for v in 0..25_000u32 {
                let id = format!("chr{chrom}:{}:A:T", 1000 + v);
                genotypes.push(make_variant(&id, N_SAMPLES, chrom * 100 + v));
            }
        }
        ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
            .output_path(genetic.to_str().expect("utf8 genotype path"))
            .description("GWAS policy fixture")
            .build()?;

        // A quantitative phenotype no test covariate-adjusts: the run only
        // needs fittable designs, not signal.
        let phenotype = root.join("pheno.parquet");
        let values: Vec<f64> = (0..N_SAMPLES)
            .map(|i| 160.0 + ((i * 13 + 7) % 17) as f64 + if i % 2 == 0 { 2.5 } else { -1.0 })
            .collect();
        let ids: Vec<String> = (0..N_SAMPLES).map(sample_id).collect();
        let df = df! {
            "person_id" => ids,
            "qt" => values,
        }?;
        write_parquet(&phenotype, df)?;

        let working_dir = root.join("work");
        std::fs::create_dir_all(&working_dir)?;

        Ok(BudgetFixture {
            root,
            genetic,
            phenotype,
            working_dir,
        })
    }
}

/// A policy request shaped like the resolver's `runtime.storage_workers`
/// output, so the accepted record is exactly what an entry point would
/// have accepted.
pub fn settings_budget(count: u32, source: Source) -> StorageWorkers {
    StorageWorkers::from_settings(&Sourced::new(count, source))
}

/// A [`GwasConfig`] for the fixture dataset with the caller's output root
/// and thread count. There is no storage-budget argument to pass: the
/// config describes the analysis, and remote I/O consumes the policy the
/// composition root accepted.
pub fn gwas_config(fixture: &BudgetFixture, output: &str, num_threads: usize) -> GwasConfig {
    let mut config = minimal_gwas_config(output);
    config.genetic_data_path = fixture.genetic.to_string_lossy().into_owned();
    config.phenotype_data_path = fixture.phenotype.to_string_lossy().into_owned();
    config.working_dir = fixture.working_dir.to_string_lossy().into_owned();
    config.num_threads = num_threads;
    config
}

/// Mirror of `test_support::minimal_gwas_config` (in-crate, `#[cfg(test)]`
/// only): a structurally complete, semantically inert [`GwasConfig`]. The
/// policy tests mutate the fields they are about.
pub fn minimal_gwas_config(output_path: &str) -> GwasConfig {
    GwasConfig {
        genetic_data_path: String::new(),
        phenotype_data_path: String::new(),
        covariate_data_path: None,
        output_path: output_path.to_string(),
        num_threads: 1,
        phenotype_plan: PhenotypePlan::from_requested(Some(vec!["qt".to_string()])),
        block_size: defaults::GWAS_BLOCK_SIZE,
        variant_list: None,
        variant_list_sources: Vec::new(),
        loco_root_config: empiroar_gwas::loco_offset_repo::LocoRootConfig::default(),
        firth_threshold: defaults::GWAS_FIRTH_THRESHOLD,
        firth_sparse_mac_threshold: defaults::GWAS_FIRTH_SPARSE_MAC_THRESHOLD,
        sample_set_config_file: None,
        cli_sample_sets: Vec::new(),
        min_cell_count_threshold: defaults::GWAS_MIN_CELL_COUNT,
        chromosomes: Vec::new(),
        regional_analyses: Vec::new(),
        covariate_list: None,
        trait_type: None,
        write_mode: WriteMode::Overwrite,
        annotations: Default::default(),
        output_schema: Default::default(),
        working_dir: defaults::GWAS_WORKING_DIR.to_string(),
        consistent_test_type_across_sample_sets: false,
        consistent_test_type_mcc_threshold: defaults::GWAS_CONSISTENT_TEST_TYPE_MCC,
        consistent_test_type_mac_threshold: defaults::GWAS_CONSISTENT_TEST_TYPE_MAC,
        consistent_test_type_p_threshold: 0.0,
        consistent_test_type_trigger_mcc: defaults::GWAS_CONSISTENT_TEST_TYPE_TRIGGER_MCC,
        fe_score_row_mode: FeScoreRowMode::Off,
        binary_correction: empiroar_gwas::binary_correction::BinaryCorrection::Firth,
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
        resource_profile_interval_seconds: 1.0,
        resource_profile_output_timeseries: None,
        sample_id_column: defaults::GWAS_SAMPLE_ID_COLUMN.to_string(),
        variant_qc_cli_policy: Default::default(),
        num_compaction_workers: None,
        prefetch_depth: 0,
        prefetch_read_concurrency: 0,
        case_count_gate: empiroar_core::phenotype::CaseCountGate::off(),
        quantitative_sample_floor: empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(
        ),
        common_carrier_threshold: 1000,
        meta_output_dir: None,
        meta_method: String::new(),
        meta_min_cohorts: 0,
        meta_min_cohort_mcc: 5,
        meta_cohort_admission: empiroar_gwas::meta::CohortAdmission::new(0, 100),
        meta_regression_types: empiroar_gwas::meta::RegressionAllowlist::DEFAULT,
        meta_require_all_cohorts: false,
        meta_compaction_workers: 1,
        conditioning_covariates: Vec::new(),
        phenotype_slicing: empiroar_gwas::run::PhenotypeSlicing::OnePass,
        return_results_in_memory: false,
    }
}
