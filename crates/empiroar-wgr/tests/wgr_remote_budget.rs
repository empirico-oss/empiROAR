//! Composition-root storage-policy acceptance tests for the WGR run paths.
//!
//! WGR's configs and helpers carry no storage budget. Remote storage creation
//! (the run session's output backend (opened on the output root before any
//! work), the genotype dataset open, the per-site preflight/export output
//! backends, the resource-profile time series, and the fold-assignments
//! input read) consumes the policy a
//! composition root accepted (`configure_storage_policy`), and no WGR code
//! selects or installs a policy. This binary is its own integration-test
//! process (the same isolation rule the storage lifecycle suites apply)
//! and runs one serial test against the real process-global owner:
//!
//! - **local setup-free** — a full local WGR LOCO run succeeds with
//!   *nothing* accepted and no runtime constructed, with no budget
//!   argument to pass and no dummy value to invent;
//! - **unconfigured remote paths fail before side effects** — the run
//!   session's output root, the remote genotype dataset, the
//!   resource-profile time series, and the fold-assignments input all
//!   fail with the named `PolicyNotAccepted` diagnosis (naming the
//!   composition-root remedy) rather than the empty-bucket store error,
//!   proving the refusal happens before any store/client construction,
//!   and each leaves the owner `Unconfigured`;
//! - after this test's own composition root **accepts a policy**, the
//!   same remote sites proceed past the owner and die on the named
//!   empty-bucket store error, with the runtime built lazily from the
//!   accepted policy (`RuntimeAvailable`) — never a conflict, because a
//!   WGR run makes no policy request of its own;
//! - a **differing later acceptance** at the root is refused with the
//!   typed conflict naming both counts and both source labels, and the
//!   first accepted record survives it.
//!
//! Every remote step uses an empty-bucket `gs:///` URI: the owner check
//! precedes store construction, and the empty bucket fails construction
//! with a named error before any request is issued, so the whole test is
//! hermetic (no credentials, no network).

use std::error::Error;
use std::path::{Path, PathBuf};

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_settings::{Source, Sourced};
use empiroar_storage::{
    configure_storage_policy, storage_runtime_state, StorageRuntimeState, StorageWorkers, WriteMode,
};
use empiroar_wgr::run::run_simple_wgr_loco_generation;
use empiroar_wgr::SimpleWgrConfig;
use polars::prelude::*;

const N_SAMPLES: usize = 20;
const SAMPLE_SET_ID: &str = "all_samples";

fn sample_id(i: usize) -> String {
    format!("S{i:02}")
}

/// A policy request shaped like the resolver's `runtime.storage_workers`
/// output, so the accepted record is exactly what an entry point would
/// have accepted.
fn settings_budget(count: u32, source: Source) -> StorageWorkers {
    StorageWorkers::from_settings(&Sourced::new(count, source))
}

/// The named missing-setup diagnosis: the message names the
/// composition-root remedy and never falls back to a default runtime.
fn assert_policy_not_accepted(error: &dyn std::error::Error, site: &str) {
    let message = error.to_string();
    assert!(
        message.contains("storage policy not accepted"),
        "{site} fails with the named missing-policy diagnosis: {message}"
    );
    assert!(
        message.contains("configure_storage_policy"),
        "{site} names the composition-root remedy: {message}"
    );
    assert!(
        !message.contains("Missing bucket"),
        "{site} is refused before store construction, so the empty-bucket \
          store error must not surface: {message}"
    );
}

/// The owner must still be `Unconfigured`: nothing the failed step did may
/// accept a policy or build a runtime.
fn assert_owner_unconfigured(site: &str) {
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "{site} must leave the owner unconfigured"
    );
}

fn write_parquet(path: &Path, mut df: DataFrame) -> Result<(), Box<dyn Error>> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::fs::File::create(path)?;
    ParquetWriter::new(file).finish(&mut df)?;
    Ok(())
}

fn make_variant(variant_id: &str, n_samples: usize, seed: u32) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(variant_id.to_string());
    for i in 0..n_samples {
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

/// The smallest dataset a full WGR LOCO run accepts: a two-chromosome roar
/// dataset, a quantitative phenotype parquet, and a covariate parquet.
struct WgrFixture {
    root: PathBuf,
    genetic: PathBuf,
    phenotype: PathBuf,
    covariate: PathBuf,
}

impl WgrFixture {
    fn build(tag: &str) -> Result<Self, Box<dyn Error>> {
        let root = std::env::temp_dir().join(format!(
            "empiroar-wgr-policy-{}-{}",
            tag,
            std::process::id()
        ));
        std::fs::create_dir_all(&root)?;

        let genetic = root.join("geno");
        let sample_ids: Vec<String> = (0..N_SAMPLES).map(sample_id).collect();
        let mut genotypes = Vec::new();
        // Sized so the run reliably outlives the resource-profiler's
        // initial sampling warm-up (~200 ms): the time-series step must
        // observe an actual write attempt, and a too-fast run collects no
        // samples.
        for chrom in [1u32, 2] {
            for v in 0..250u32 {
                let id = format!("chr{chrom}:{}:A:T", 1000 + v);
                genotypes.push(make_variant(&id, N_SAMPLES, chrom * 100 + v));
            }
        }
        ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
            .output_path(genetic.to_str().expect("utf8 genotype path"))
            .description("WGR policy fixture")
            .build()?;

        // A quantitative phenotype plus one covariate column: WGR requires
        // a covariate source with at least one valid column.
        let phenotype = root.join("pheno.parquet");
        let height: Vec<f64> = (0..N_SAMPLES)
            .map(|i| 160.0 + ((i * 13 + 7) % 17) as f64 + if i % 2 == 0 { 2.5 } else { -1.0 })
            .collect();
        let age: Vec<f64> = (0..N_SAMPLES).map(|i| 30.0 + i as f64).collect();
        let ids: Vec<String> = (0..N_SAMPLES).map(sample_id).collect();
        let df = df! {
            "person_id" => ids.clone(),
            "height" => height,
        }?;
        write_parquet(&phenotype, df)?;
        let covariate = root.join("cov.parquet");
        let df = df! {
            "person_id" => ids,
            "age" => age,
        }?;
        write_parquet(&covariate, df)?;

        Ok(WgrFixture {
            root,
            genetic,
            phenotype,
            covariate,
        })
    }

    /// A [`SimpleWgrConfig`] for the fixture dataset with the caller's
    /// output root and thread count. There is no storage-budget argument
    /// to pass: the config describes the analysis, and remote I/O consumes
    /// the policy the composition root accepted.
    fn config(&self, output: &str, num_threads: usize) -> SimpleWgrConfig {
        SimpleWgrConfig {
            genetic_data_path: self.genetic.to_string_lossy().into_owned(),
            phenotype_data_path: self.phenotype.to_string_lossy().into_owned(),
            covariate_data_path: self.covariate.to_string_lossy().into_owned(),
            output_path: output.to_string(),
            num_threads,
            target_phenotypes: vec!["height".to_string()],
            chromosomes: Vec::new(),
            block_size: 100,
            phenotype_batch_size: None,
            prefetch_depth: 0,
            enable_level0_caching: false,
            level0_cache_dir: None,
            force_recompute_level0: false,
            trait_type: Some("quantitative".to_string()),
            sample_set_id: SAMPLE_SET_ID.to_string(),
            sample_set_config: None,
            sample_sets: Vec::new(),
            variants: None,
            variant_qc: Default::default(),
            covariate_list: Some(vec!["age".to_string()]),
            allow_missing_covariates: false,
            write_mode: WriteMode::Overwrite,
            // Run identity travels on the annotations (merged API); this
            // contract test lets the session generate one.
            annotations: RunAnnotations::default(),
            gram_strategy: Default::default(),
            emit_fold_assignments: false,
            load_fold_assignments_path: None,
            resource_profile_enabled: false,
            resource_profile_interval_seconds: 1.0,
            resource_profile_output_timeseries: None,
            sample_id_column: "person_id".to_string(),
            level0_schedule: empiroar_wgr::Level0Schedule::InMemory,
            quantitative_sample_floor:
                empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(),
        }
    }
}

/// A remote root that fails store construction with a named error after
/// the owner has accepted a policy: an empty `gs` bucket.
const REMOTE_ROOT: &str = "gs:///missing-bucket/root";

#[test]
fn wgr_remote_paths_consume_the_accepted_policy() {
    let fixture = WgrFixture::build("main").expect("fixture dataset");
    let selected = settings_budget(
        5,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );

    // ------------------------------------------------------------------
    // Local setup-free: a full local WGR run succeeds with nothing
    // accepted and no runtime constructed. There is no budget argument to
    // pass — a local run cannot consult a policy it was never handed.
    // ------------------------------------------------------------------
    let local_output = fixture.root.join("out_local");
    let config = fixture.config(local_output.to_str().expect("utf8"), 8);
    run_simple_wgr_loco_generation(config).expect("the local fixture run must succeed");
    assert_owner_unconfigured("the local WGR run");

    // ------------------------------------------------------------------
    // Unconfigured remote paths: every site fails with the named
    // PolicyNotAccepted diagnosis — naming the composition-root remedy —
    // before any store is constructed (the empty-bucket store error must
    // not surface), and installs nothing.
    // ------------------------------------------------------------------
    // The run session's output backend: `run_simple_wgr_loco_generation`
    // opens its `RunSession` on the output root before any work, so a
    // remote output is refused at the session's own backend creation. The
    // per-site preflight/export backends sit behind it and are never
    // reached in this shape.
    let config = fixture.config(REMOTE_ROOT, 8);
    let error = run_simple_wgr_loco_generation(config)
        .expect_err("an unconfigured remote output must fail before the run");
    assert_policy_not_accepted(&*error, "the WGR run-session output backend");

    // The remote genotype dataset: a remote input open behind an otherwise
    // local run, refused before the store is constructed.
    let local_output = fixture.root.join("out_remote_input");
    let mut config = fixture.config(local_output.to_str().expect("utf8"), 8);
    config.genetic_data_path = "gs:///missing-bucket/dataset.roar".to_string();
    let error = run_simple_wgr_loco_generation(config)
        .expect_err("an unconfigured remote genotype input must fail at the open");
    assert_policy_not_accepted(&*error, "the WGR genotype dataset open");

    // The resource-profile time series: a remote sink behind an otherwise
    // local run. WGR propagates a failed time-series write, so the run
    // fails with the named refusal. The fixture is sized so the profiler
    // collects samples and the time-series path is actually reached.
    let local_output = fixture.root.join("out_remote_ts");
    let mut config = fixture.config(local_output.to_str().expect("utf8"), 8);
    config.resource_profile_enabled = true;
    config.resource_profile_interval_seconds = 0.1;
    config.resource_profile_output_timeseries =
        Some("gs:///missing-bucket/timeseries.parquet".to_string());
    let error = run_simple_wgr_loco_generation(config)
        .expect_err("an unconfigured remote time-series write fails the WGR run");
    assert_policy_not_accepted(&*error, "the WGR resource-profile time series");

    // The fold-assignments input read: a remote fold source behind an
    // otherwise local run, refused at the read before any fold is parsed.
    let local_output = fixture.root.join("out_remote_folds");
    let mut config = fixture.config(local_output.to_str().expect("utf8"), 8);
    config.load_fold_assignments_path = Some("gs:///missing-bucket/folds.tsv".to_string());
    let error = run_simple_wgr_loco_generation(config)
        .expect_err("an unconfigured remote fold input must fail at the read");
    assert_policy_not_accepted(&*error, "the WGR fold-assignments input read");

    assert_owner_unconfigured("the refused remote WGR sites");

    // ------------------------------------------------------------------
    // Composition-root acceptance: this test is the process's composition
    // root, so it accepts the selected policy once — creating no runtime
    // by itself — and the same remote sites then proceed past the owner
    // and die on the named empty-bucket store error, with the runtime
    // built lazily from the accepted policy. No WGR call can conflict any
    // more: it makes no policy request at all.
    // ------------------------------------------------------------------
    configure_storage_policy(&selected).expect("the composition root accepts the policy");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(selected.clone()),
        "acceptance alone must not construct the runtime"
    );

    // The run session's output backend under the accepted policy.
    let config = fixture.config(REMOTE_ROOT, 8);
    let error = run_simple_wgr_loco_generation(config)
        .expect_err("under the accepted policy the empty bucket fails store construction");
    let message = error.to_string();
    assert!(
        message.contains("Missing bucket"),
        "under the accepted policy the remote output proceeds to the named \
          empty-bucket store error: {message}"
    );
    assert!(
        !message.contains("storage policy not accepted"),
        "a configured remote output is not a policy refusal: {message}"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected.clone()),
        "the first remote acquisition builds the runtime from the accepted policy"
    );

    // The fold-assignments input under the same accepted policy: the read
    // proceeds to the same named store error.
    let local_output = fixture.root.join("out_remote_folds_configured");
    let mut config = fixture.config(local_output.to_str().expect("utf8"), 8);
    config.load_fold_assignments_path = Some("gs:///missing-bucket/folds.tsv".to_string());
    let error = run_simple_wgr_loco_generation(config)
        .expect_err("under the accepted policy the fold read fails at store construction");
    let message = error.to_string();
    assert!(
        message.contains("Missing bucket"),
        "the configured fold read proceeds to the named empty-bucket store error: {message}"
    );

    // The accepted record and its provenance survived every consumed run.
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected.clone()),
        "the accepted record keeps the composition root's policy and provenance"
    );

    // ------------------------------------------------------------------
    // A differing later acceptance at the root is refused with the typed
    // conflict naming both counts and both source labels — the root-level
    // guard this contract pins beside the per-site consumption above — and
    // the first accepted record survives the refusal untouched.
    // ------------------------------------------------------------------
    let differing = settings_budget(
        7,
        Source::Yaml {
            path: None,
            key: "runtime.storage_workers",
        },
    );
    let conflict = configure_storage_policy(&differing)
        .expect_err("a differing count must conflict at the root");
    let message = conflict.to_string();
    assert!(
        message.contains("storage runtime conflict"),
        "the differing acceptance surfaces the typed conflict: {message}"
    );
    assert!(
        message.contains("7 worker(s) from yaml(runtime.storage_workers)"),
        "the conflict names the requested count and its settings label: {message}"
    );
    assert!(
        message.contains("5 worker(s) from env(EMPIROAR_STORAGE_WORKERS)"),
        "the conflict names the accepted count and its settings label: {message}"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected),
        "the refused request left the first accepted record in place"
    );
}
