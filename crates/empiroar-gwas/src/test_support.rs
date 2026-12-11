//! Test-only constructors for this crate's configuration types.
//!
//! [`GwasConfig`] has no `Default`, deliberately: every field is `pub` and most
//! of them have no safe zero (an empty `genetic_data_path` is not a sensible
//! default, it is an unconfigured run), so `..Default::default()` would let a
//! caller build a config that compiles and then fails deep inside the engine.
//! Tests still need one, though, and a test that only exercises a *validation*
//! path needs every field set for reasons that have nothing to do with what it
//! asserts.
//!
//! This module is the single place that pays that cost. It is `#[cfg(test)]`, so
//! nothing here reaches a built artifact and the "no `Default`" guarantee holds
//! for real callers.

use std::path::Path;

use empiroar_storage::{LocalStorageBackend, StorageBackend, WriteMode};

use crate::run::{defaults, GwasConfig, VariantQcCliPolicy};
use crate::FeScoreRowMode;

/// A backend whose listing always fails, delegating everything else to a
/// real local backend. Shared by test modules that must prove a caller
/// treats "the listing failed" as an error rather than as "nothing exists"
/// (a scan answer a missed conflict or a rewritten partition would silently
/// depend on).
pub(crate) struct FailingListBackend(pub(crate) LocalStorageBackend);

type StorageResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

impl StorageBackend for FailingListBackend {
    fn list_all_objects_with_prefix(&self, _prefix: &str) -> StorageResult<Vec<String>> {
        Err("simulated durable listing failure".into())
    }
    fn exists(&self, path: &str) -> StorageResult<bool> {
        self.0.exists(path)
    }
    fn list_directory(&self, path: &str) -> StorageResult<Vec<String>> {
        self.0.list_directory(path)
    }
    fn is_directory(&self, path: &str) -> StorageResult<bool> {
        self.0.is_directory(path)
    }
    fn create_dir_all(&self, path: &str) -> StorageResult<()> {
        self.0.create_dir_all(path)
    }
    fn remove_dir_all(&self, path: &str) -> StorageResult<()> {
        self.0.remove_dir_all(path)
    }
    fn remove_file(&self, path: &str) -> StorageResult<()> {
        self.0.remove_file(path)
    }
    fn supports_exact_file_removal(&self) -> bool {
        self.0.supports_exact_file_removal()
    }
    fn write_file(&self, path: &str, data: Vec<u8>) -> StorageResult<()> {
        self.0.write_file(path, data)
    }
    fn read_file(&self, path: &str) -> StorageResult<Vec<u8>> {
        self.0.read_file(path)
    }
    fn copy_file_to_local(&self, src: &str, dest: &std::path::Path) -> StorageResult<()> {
        self.0.copy_file_to_local(src, dest)
    }
    fn file_exists(&self, path: &str) -> StorageResult<bool> {
        self.0.file_exists(path)
    }
    fn has_parquet_files(&self, path: &str) -> StorageResult<bool> {
        self.0.has_parquet_files(path)
    }
    fn join_path(&self, base: &str, component: &str) -> String {
        self.0.join_path(base, component)
    }
}

/// A [`GwasConfig`] that is structurally complete and semantically inert.
///
/// Paths other than `output_path` are empty and every optional feature is off,
/// so a test that runs this config gets as far as the first thing it configures
/// and no further. Mutate the fields the test is about -- they are all `pub`.
pub(crate) fn minimal_gwas_config(output_path: &str) -> GwasConfig {
    GwasConfig {
        genetic_data_path: String::new(),
        phenotype_data_path: String::new(),
        covariate_data_path: None,
        output_path: output_path.to_string(),
        num_threads: 1,
        phenotype_plan: empiroar_core::PhenotypePlan::default(),
        block_size: defaults::GWAS_BLOCK_SIZE,
        phenotype_slicing: crate::run::PhenotypeSlicing::OnePass,
        variant_list: None,
        variant_list_sources: Vec::new(),
        loco_root_config: crate::loco_offset_repo::LocoRootConfig::default(),
        firth_threshold: defaults::GWAS_FIRTH_THRESHOLD,
        firth_sparse_mac_threshold: defaults::GWAS_FIRTH_SPARSE_MAC_THRESHOLD,
        sample_set_config_file: None,
        cli_sample_sets: Vec::new(),
        min_cell_count_threshold: defaults::GWAS_MIN_CELL_COUNT,
        chromosomes: Vec::new(),
        regional_analyses: Vec::new(),
        covariate_list: None,
        trait_type: None,
        write_mode: WriteMode::default(),
        annotations: empiroar_runtime::run_metadata::RunAnnotations::default(),
        working_dir: defaults::GWAS_WORKING_DIR.to_string(),
        consistent_test_type_across_sample_sets: false,
        consistent_test_type_mcc_threshold: defaults::GWAS_CONSISTENT_TEST_TYPE_MCC,
        consistent_test_type_mac_threshold: defaults::GWAS_CONSISTENT_TEST_TYPE_MAC,
        consistent_test_type_p_threshold: 0.0,
        consistent_test_type_trigger_mcc: defaults::GWAS_CONSISTENT_TEST_TYPE_TRIGGER_MCC,
        fe_score_row_mode: FeScoreRowMode::Off,
        binary_correction: crate::binary_correction::BinaryCorrection::Firth,
        covariate_preflight_auto_remediate: false,
        allow_missing_covariates: false,
        allow_missing_loco_offsets: false,
        spa_pthresh: 0.0,
        spa_z_threshold: 0.0,
        fet_max_mac: defaults::GWAS_FET_MAX_MAC,
        fet_max_emcc: defaults::GWAS_FET_MAX_EMCC,
        min_effective_mac_filter: None,
        max_effective_mac_filter: None,
        resource_profile_enabled: false,
        resource_profile_interval_seconds: defaults::GWAS_RESOURCE_PROFILE_INTERVAL,
        resource_profile_output_timeseries: None,
        sample_id_column: defaults::GWAS_SAMPLE_ID_COLUMN.to_string(),
        variant_qc_cli_policy: VariantQcCliPolicy::default(),
        num_compaction_workers: None,
        meta_output_dir: None,
        meta_method: String::new(),
        meta_min_cohorts: 0,
        meta_min_cohort_mcc: 5,
        // The 30-sample cohorts in `runnable_gwas_config` cannot reach MAC
        // 100, and several callers assert that inline meta still emits.
        // Production clap defaults stay 100 / 0.05; this helper is the
        // pre-gate fixture.
        meta_cohort_admission: crate::meta::CohortAdmission::OFF,
        meta_regression_types: crate::meta::RegressionAllowlist::DEFAULT,
        meta_require_all_cohorts: false,
        meta_compaction_workers: 1,
        conditioning_covariates: Vec::new(),
        return_results_in_memory: false,
        output_schema: crate::results_repo::GwasOutputSchema::all(),
        prefetch_depth: 0,
        prefetch_read_concurrency: 0,
        case_count_gate: empiroar_core::phenotype::CaseCountGate::off(),
        quantitative_sample_floor: empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(
        ),
        common_carrier_threshold: 1000,
    }
}

/// Accept the one storage policy every in-crate test shares.
///
/// Remote object-store I/O -- an `ObjectStoreBackend`, even over an
/// in-memory store -- refuses to run until the process storage policy is
/// accepted. That record is process-global, and libtest runs this crate's
/// tests in one process, in parallel, in an order a filter changes, so a
/// test that reaches remote I/O must accept the policy itself rather than
/// rely on another test having done so. Equal worker counts are idempotent
/// whatever their source. A different count conflicts, the first record
/// wins, and this helper panics with both counts and both sources.
pub(crate) fn accept_test_storage_policy() {
    let requested = empiroar_storage::StorageWorkers::from_call_site(2)
        .expect("the shared in-crate storage budget is a positive count");
    empiroar_storage::configure_storage_policy(&requested).unwrap_or_else(|error| {
        panic!(
            "in-crate tests share one storage policy of {} worker(s) from {}; \
             a different count conflicts and the first record wins: {error:#}",
            requested.workers, requested.source
        )
    });
}

const FRESH_PROCESS_MARKER: &str = "EMPIROAR_GWAS_TEST_FRESH_PROCESS";
const FRESH_PROCESS_PARENT: &str = "EMPIROAR_GWAS_TEST_FRESH_PROCESS_PARENT";

/// Environment the fresh child may keep. Everything else is dropped, including
/// a pre-set [`FRESH_PROCESS_MARKER`], AWS endpoint settings, cloud credentials, and
/// libtest format or thread flags. Coverage vars are forwarded so a child body
/// still lands in an llvm-cov profile.
const FRESH_PROCESS_ENV_ALLOW: &[&str] = &[
    "PATH",
    "HOME",
    "TMPDIR",
    "TMP",
    "TEMP",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "RUST_BACKTRACE",
    "RUST_LIB_BACKTRACE",
    "CARGO_MANIFEST_DIR",
];

/// Run the calling test again in a fresh copy of this test binary, alone.
///
/// Returns `true` inside that copy, where the caller runs its body. In the
/// original process it waits for the copy, requires that exactly the named
/// test ran and passed, and returns `false`; the caller then returns.
///
/// For a test that must observe or mutate process-global state no other test
/// may share: a storage policy that is *not* accepted, which no in-process
/// test can rely on once any sibling has called
/// [`accept_test_storage_policy`], or the process cancellation flag, which
/// would cancel every sibling running beside the test that raises it.
///
/// A marker inherited from the parent environment is not this child. The body
/// runs only when the marker names this process as its parent. Any other
/// marker still re-execs, and the child starts from a cleared environment.
///
/// `module` is the caller's `module_path!()` and `test` its function name.
pub(crate) fn rerun_in_fresh_process(module: &str, test: &str) -> bool {
    if fresh_process_child() {
        return true;
    }
    let module = module.split_once("::").map_or("", |(_, rest)| rest);
    let name = format!("{module}::{test}");
    let output = spawn_fresh_process(&name);
    assert_one_test_passed(&name, &output);
    false
}

/// This process is the child [`spawn_fresh_process`] started.
///
/// The marker alone is not enough: a parent that already has it must still
/// re-exec, or the body runs beside siblings that share the process-global
/// storage policy and cancellation flag.
fn fresh_process_child() -> bool {
    is_fresh_child(
        std::env::var(FRESH_PROCESS_MARKER).ok().as_deref(),
        std::env::var(FRESH_PROCESS_PARENT).ok().as_deref(),
        std::os::unix::process::parent_id(),
    )
}

/// The body runs only in the process [`spawn_fresh_process`] started.
///
/// A marker with no parent pid, or a parent pid that is not this process's
/// parent, is an inherited leak. That process must still re-exec.
fn is_fresh_child(marker: Option<&str>, parent: Option<&str>, parent_pid: u32) -> bool {
    let Some(expected) = parent.and_then(|value| value.parse::<u32>().ok()) else {
        return false;
    };
    marker == Some("1") && expected == parent_pid
}

fn spawn_fresh_process(name: &str) -> std::process::Output {
    let mut command =
        std::process::Command::new(std::env::current_exe().expect("test binary path"));
    command
        .env_clear()
        .envs(fresh_process_env())
        .env(FRESH_PROCESS_MARKER, "1")
        .env(FRESH_PROCESS_PARENT, std::process::id().to_string())
        .args([
            "--exact",
            name,
            "--test-threads=1",
            "--format",
            "pretty",
            "--color",
            "never",
        ]);
    command.output().expect("spawn the fresh test process")
}

fn fresh_process_env() -> Vec<(String, String)> {
    std::env::vars()
        .filter(|(key, _)| {
            FRESH_PROCESS_ENV_ALLOW.contains(&key.as_str())
                || key.starts_with("LLVM_PROFILE")
                || key.starts_with("CARGO_LLVM_COV")
        })
        .collect()
}

fn assert_one_test_passed(name: &str, output: &std::process::Output) {
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("test result: ok. 1 passed"),
        "{name} in a fresh process:\n{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(test)]
mod fresh_process_tests {
    use super::{
        assert_one_test_passed, is_fresh_child, rerun_in_fresh_process, FRESH_PROCESS_MARKER,
        FRESH_PROCESS_PARENT,
    };

    #[test]
    fn a_marker_without_this_parent_is_not_the_child() {
        assert!(!is_fresh_child(None, None, 10));
        assert!(!is_fresh_child(Some("1"), None, 10));
        assert!(!is_fresh_child(Some("1"), Some("not-a-pid"), 10));
        assert!(!is_fresh_child(Some("1"), Some("99"), 10));
        assert!(is_fresh_child(Some("1"), Some("10"), 10));
    }

    fn this_process_is_the_spawned_child() -> bool {
        is_fresh_child(
            std::env::var(FRESH_PROCESS_MARKER).ok().as_deref(),
            std::env::var(FRESH_PROCESS_PARENT).ok().as_deref(),
            std::os::unix::process::parent_id(),
        )
    }

    fn spawn_this_test_with(extra: &[(&str, &str)]) -> std::process::ExitStatus {
        let mut command =
            std::process::Command::new(std::env::current_exe().expect("test binary path"));
        let thread = std::thread::current();
        let name = thread.name().expect("libtest names the running test");
        command.args(["--exact", name, "--test-threads=1"]);
        for (key, value) in extra {
            command.env(key, value);
        }
        command.status().expect("spawn the probe parent")
    }

    #[test]
    fn a_pre_set_fresh_process_marker_still_re_execs() {
        const LEAK: &str = "EMPIROAR_GWAS_FRESH_PROCESS_LEAK_PROBE";
        if this_process_is_the_spawned_child() {
            assert_eq!(
                std::env::var(FRESH_PROCESS_PARENT).expect("parent pid recorded"),
                std::os::unix::process::parent_id().to_string()
            );
            return;
        }
        if std::env::var_os(LEAK).is_some() {
            assert!(
                !this_process_is_the_spawned_child(),
                "a marker with no parent pid must not run the body in place"
            );
            let in_body = rerun_in_fresh_process(
                module_path!(),
                "a_pre_set_fresh_process_marker_still_re_execs",
            );
            assert!(!in_body, "a leaked marker must still re-exec");
            return;
        }
        let status = spawn_this_test_with(&[(FRESH_PROCESS_MARKER, "1"), (LEAK, "1")]);
        assert!(
            status.success(),
            "a leaked marker failed to re-exec: {status}"
        );
    }

    #[test]
    #[should_panic(expected = "in a fresh process")]
    fn a_missing_fresh_process_target_fails_the_parent() {
        let _ = rerun_in_fresh_process(module_path!(), "this_test_does_not_exist");
    }

    #[test]
    fn a_pretty_one_passed_summary_is_accepted() {
        let status = std::process::Command::new("true")
            .status()
            .expect("true exits 0");
        let output = std::process::Output {
            status,
            stdout: b"test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n"
                .to_vec(),
            stderr: Vec::new(),
        };
        assert_one_test_passed("demo::test", &output);
    }

    #[test]
    fn a_zero_passed_summary_is_rejected() {
        let status = std::process::Command::new("true")
            .status()
            .expect("true exits 0");
        let output = std::process::Output {
            status,
            stdout: b"test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out\n"
                .to_vec(),
            stderr: Vec::new(),
        };
        let rejected = std::panic::catch_unwind(|| assert_one_test_passed("demo::test", &output));
        assert!(rejected.is_err(), "a 0 passed summary must fail the parent");
    }
}

const FIXTURE_SAMPLES: u32 = 60;

/// A [`GwasConfig`] that completes a real run: a 60-sample, 3-variant chr1
/// dataset with one quantitative phenotype, split into two 30-sample cohorts
/// so `meta_output_dir` can be set. Inputs are written under `dir`, the output
/// root is `dir/out`, and staging stays inside `dir`.
pub(crate) fn runnable_gwas_config(dir: &Path) -> GwasConfig {
    runnable_gwas_config_with_chroms(dir, &[("chr1", 100)])
}

/// [`runnable_gwas_config`] whose genotype dataset spans `chroms`.
///
/// Each entry is `(chrom, first position)`. Three variants are written per
/// chromosome, so a later overwrite of one chromosome has a sibling partition
/// whose row count must stay put.
pub(crate) fn runnable_gwas_config_with_chroms(dir: &Path, chroms: &[(&str, u32)]) -> GwasConfig {
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
    use polars::prelude::*;

    let sample_ids: Vec<String> = (0..FIXTURE_SAMPLES).map(|i| format!("S{i}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> = chroms
        .iter()
        .flat_map(|(chrom, origin)| {
            [(0, 3u32), (100, 4), (200, 5)]
                .into_iter()
                .map(move |(offset, stride)| (chrom, origin + offset, stride))
        })
        .map(|(chrom, position, stride)| {
            let mut genotype = ETXRoaringGenotype::new(format!("{chrom}:{position}:A:G"));
            for sample in 0..FIXTURE_SAMPLES {
                match sample % stride {
                    0 => genotype.encoded_homs.add(sample),
                    1 => genotype.hets.add(sample),
                    _ => {}
                }
            }
            genotype
        })
        .collect();
    let genetic_data_path = dir.join("dataset.roar");
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids.clone())
        .output_path(genetic_data_path.to_str().unwrap())
        .description("gwas lifecycle fixture")
        .rows_per_batch(10)
        .batches_per_file(1)
        .threads(1)
        .build()
        .expect("build fixture dataset");

    let phenotype_dir = dir.join("phenotypes");
    std::fs::create_dir_all(&phenotype_dir).unwrap();
    let qt: Vec<f64> = (0..FIXTURE_SAMPLES)
        .map(|i| f64::from(i % 3) * 0.7 + f64::from((i * 7) % 11) * 0.1)
        .collect();
    let mut frame = df!(
        defaults::GWAS_SAMPLE_ID_COLUMN => sample_ids.clone(),
        "qt" => qt,
    )
    .unwrap();
    let mut file = std::fs::File::create(phenotype_dir.join("phenotypes.parquet")).unwrap();
    ParquetWriter::new(&mut file).finish(&mut frame).unwrap();

    let cli_sample_sets = ["pop1", "pop2"]
        .into_iter()
        .zip(sample_ids.chunks(sample_ids.len() / 2))
        .map(|(name, ids)| {
            let path = dir.join(format!("{name}.txt"));
            std::fs::write(&path, ids.join("\n")).unwrap();
            format!("{name}={}", path.display())
        })
        .collect();

    let output = dir.join("out");
    GwasConfig {
        genetic_data_path: genetic_data_path.to_string_lossy().into_owned(),
        phenotype_data_path: phenotype_dir.to_string_lossy().into_owned(),
        cli_sample_sets,
        working_dir: dir.join("staging").to_string_lossy().into_owned(),
        consistent_test_type_p_threshold: defaults::GWAS_FIRTH_THRESHOLD,
        spa_pthresh: 0.05,
        meta_method: crate::meta::IVW_FE_METHOD_DESCRIPTOR.method_id.to_string(),
        meta_min_cohorts: 2,
        ..minimal_gwas_config(output.to_str().unwrap())
    }
}

/// Every second sample of [`runnable_gwas_config`]'s sixty is a case, so
/// both 30-sample sets hold cases and controls.
pub(crate) fn alternating_cases() -> Vec<f64> {
    (0..FIXTURE_SAMPLES)
        .map(|i| f64::from(u8::from(i % 2 == 0)))
        .collect()
}

/// Replace [`runnable_gwas_config`]'s phenotype table with `columns` over its
/// samples.
pub(crate) fn write_phenotype_columns(config: &GwasConfig, columns: &[(&str, Vec<f64>)]) {
    use polars::prelude::*;
    let ids: Vec<String> = (0..FIXTURE_SAMPLES).map(|i| format!("S{i}")).collect();
    let mut frame_columns = vec![Column::new(defaults::GWAS_SAMPLE_ID_COLUMN.into(), ids)];
    frame_columns.extend(
        columns
            .iter()
            .map(|(name, values)| Column::new((*name).into(), values.clone())),
    );
    let mut frame = DataFrame::new_infer_height(frame_columns).unwrap();
    let path = Path::new(&config.phenotype_data_path).join("phenotypes.parquet");
    let mut file = std::fs::File::create(path).unwrap();
    ParquetWriter::new(&mut file).finish(&mut frame).unwrap();
}

/// Four variants in two parquet row groups. `block_size` is 2 so the metadata
/// plan yields two blocks; prefetch depth 2 has a next block to decode.
pub(crate) fn two_row_group_gwas_config(dir: &Path) -> GwasConfig {
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
    use polars::prelude::*;

    let n_samples = 40u32;
    let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("S{i}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> = (0..4u32)
        .map(|i| {
            let position = 100 + i * 100;
            let mut genotype = ETXRoaringGenotype::new(format!("chr1:{position}:A:G"));
            for sample in 0..n_samples {
                match sample % (3 + i) {
                    0 => genotype.encoded_homs.add(sample),
                    1 => genotype.hets.add(sample),
                    _ => {}
                }
            }
            genotype
        })
        .collect();
    let genetic_data_path = dir.join("dataset.roar");
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids.clone())
        .output_path(genetic_data_path.to_str().unwrap())
        .description("two row-group prefetch fixture")
        .rows_per_batch(1)
        .batches_per_file(4)
        .threads(1)
        .build()
        .expect("build two row-group fixture");

    let phenotype_dir = dir.join("phenotypes");
    std::fs::create_dir_all(&phenotype_dir).unwrap();
    let qt: Vec<f64> = (0..n_samples)
        .map(|i| f64::from(i % 3) * 0.7 + f64::from((i * 7) % 11) * 0.1)
        .collect();
    let mut frame = df!(
        defaults::GWAS_SAMPLE_ID_COLUMN => sample_ids,
        "qt" => qt,
    )
    .unwrap();
    let mut file = std::fs::File::create(phenotype_dir.join("phenotypes.parquet")).unwrap();
    ParquetWriter::new(&mut file).finish(&mut frame).unwrap();

    let output = dir.join("out");
    let mut config = minimal_gwas_config(output.to_str().unwrap());
    config.genetic_data_path = genetic_data_path.to_string_lossy().into_owned();
    config.phenotype_data_path = phenotype_dir.to_string_lossy().into_owned();
    config.working_dir = dir.join("staging").to_string_lossy().into_owned();
    config.phenotype_plan =
        empiroar_core::PhenotypePlan::from_requested(Some(vec!["qt".to_string()]));
    config.trait_type = Some("quantitative".to_string());
    config.chromosomes = vec!["chr1".to_string()];
    config.block_size = 2;
    config.min_cell_count_threshold = 0;
    config.min_effective_mac_filter = None;
    config.write_mode = WriteMode::Overwrite;
    config
}

/// Case-count gate fixture constants. The expected diagnostic numbers are
/// these literals, not a recount by the function under test.
pub(crate) const CASE_COUNT_N: u32 = 5;
pub(crate) const CASE_COUNT_SAMPLES: u32 = 80;
/// `EUR` is samples `0..40`. `AFR` is samples `40..80`. Each set is large
/// enough for a null-model fit (the fit refuses fewer than 10 samples).
pub(crate) const CASE_COUNT_EUR_END: u32 = 40;
/// Raw `rare_afr` cases: eight in `EUR` (`i < 40 && i % 5 == 0`) and six in
/// `AFR` (`40..46`). Four of those `AFR` case rows have a missing
/// covariate, so the analyzed `AFR` count is `4`, which is below
/// [`CASE_COUNT_N`]. The raw table still has `14`, and `EUR` analyzes all
/// eight. The remaining `AFR` controls keep a kept pair above the
/// null-model sample minimum.
pub(crate) const CASE_COUNT_RARE_AFR_CASES_EUR: u32 = 8;
pub(crate) const CASE_COUNT_RARE_AFR_CASES_AFR_RAW: u32 = 6;
pub(crate) const CASE_COUNT_RARE_AFR_CASES_AFR_ANALYZED: u32 = 4;

/// A [`GwasConfig`] for the binary case-count gate.
///
/// Eighty samples, one chromosome, four variants. `EUR` is samples `0..40`
/// and `AFR` is samples `40..80`. The phenotype table has `common`,
/// `rare_afr`, quantitative `qt`, quantitative `qt_unoffset` (the same
/// values, used by the WGR-then-GWAS proof as the column with no offsets),
/// and `empty`. `rare_afr` has at
/// least [`CASE_COUNT_N`] ones in the raw table and among analyzed `EUR`
/// samples, and [`CASE_COUNT_RARE_AFR_CASES_AFR_ANALYZED`] among `AFR`
/// samples that survive the covariate intersection. Two `AFR` case rows
/// have a missing `PC1`, so four analyzed cases remain: below N, and
/// enough of the cohort that a kept pair is not a collapsed intercept.
/// The returned config has the gate set to [`CASE_COUNT_N`], both sample-set
/// paths filled, and `--allow-missing-covariates` on so that drop is the
/// analyzed count.
///
/// This is not [`runnable_gwas_config`]. That helper stays the quantitative
/// lifecycle fixture.
pub(crate) fn case_count_gate_fixture(dir: &Path) -> GwasConfig {
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
    use polars::prelude::*;

    let n = CASE_COUNT_SAMPLES;
    let sample_ids: Vec<String> = (0..n).map(|i| format!("S{i}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> = [100u32, 200, 300, 400]
        .into_iter()
        .map(|position| {
            let mut genotype = ETXRoaringGenotype::new(format!("chr1:{position}:A:G"));
            for sample in 0..n {
                // Vary dosage inside each sample set so a score test has a
                // non-constant predictor. The gate does not read dosages.
                match (sample + position / 100) % 3 {
                    0 => genotype.encoded_homs.add(sample),
                    1 => genotype.hets.add(sample),
                    _ => {}
                }
            }
            genotype
        })
        .collect();
    let genetic_data_path = dir.join("dataset.roar");
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids.clone())
        .output_path(genetic_data_path.to_str().unwrap())
        .description("case-count gate fixture")
        .rows_per_batch(4)
        .batches_per_file(1)
        .threads(1)
        .build()
        .expect("build case-count fixture dataset");

    let phenotype_path = dir.join("phenotypes.parquet");
    let common: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i % 2 == 0))).collect();
    let rare_afr: Vec<f64> = (0..n)
        .map(|i| {
            let eur_case = i < CASE_COUNT_EUR_END && i % 5 == 0;
            let afr_case = (CASE_COUNT_EUR_END
                ..CASE_COUNT_EUR_END + CASE_COUNT_RARE_AFR_CASES_AFR_RAW)
                .contains(&i);
            f64::from(u8::from(eur_case || afr_case))
        })
        .collect();
    let qt: Vec<f64> = (0..n).map(|i| f64::from(i) * 0.1 + 0.3).collect();
    // Four controls in each ancestry (indices 0..4 and 40..44). The rest are
    // cases, so a control threshold of 5 skips both ancestries and a
    // threshold of 30 skips neither. The case side is not involved.
    let sparse_controls: Vec<f64> = (0..n)
        .map(|i| {
            let control = i < 4 || (CASE_COUNT_EUR_END..CASE_COUNT_EUR_END + 4).contains(&i);
            f64::from(u8::from(!control))
        })
        .collect();
    // Zeros and one 3.0: the value outside {0, 1, 2} makes auto-detect read
    // the column as quantitative, and `--trait-type binary` refuses it.
    let mut empty: Vec<f64> = vec![0.0; n as usize];
    empty[0] = 3.0;
    let mut phenotypes = df!(
        defaults::GWAS_SAMPLE_ID_COLUMN => sample_ids.clone(),
        "common" => common,
        "rare_afr" => rare_afr,
        "qt" => qt.clone(),
        "qt_unoffset" => qt,
        "empty" => empty,
        "sparse_controls" => sparse_controls,
    )
    .unwrap();
    let mut phenotype_file = std::fs::File::create(&phenotype_path).unwrap();
    ParquetWriter::new(&mut phenotype_file)
        .finish(&mut phenotypes)
        .unwrap();

    // Two of the six AFR rare_afr case rows have no PC1. The four survivors
    // are the analyzed count: below N, and enough of the 36-sample cohort
    // that a kept pair's null model is not a collapsed intercept. The AFR
    // controls keep their covariates.
    let afr_case_drop_end = CASE_COUNT_EUR_END
        + (CASE_COUNT_RARE_AFR_CASES_AFR_RAW - CASE_COUNT_RARE_AFR_CASES_AFR_ANALYZED);
    let pc1: Vec<Option<f64>> = (0..n)
        .map(|i| {
            if (CASE_COUNT_EUR_END..afr_case_drop_end).contains(&i) {
                None
            } else {
                // Period 3, not a sample-index ramp. A ramp puts every AFR
                // case at the low end of PC1 and the null model separates
                // them. A constant column is collinear with the intercept.
                Some(f64::from(i % 3) * 0.1)
            }
        })
        .collect();
    let covariate_path = dir.join("covariates.parquet");
    let mut covariates = df!(
        defaults::GWAS_SAMPLE_ID_COLUMN => sample_ids.clone(),
        "PC1" => pc1,
    )
    .unwrap();
    let mut covariate_file = std::fs::File::create(&covariate_path).unwrap();
    ParquetWriter::new(&mut covariate_file)
        .finish(&mut covariates)
        .unwrap();

    let eur_path = dir.join("EUR.txt");
    let afr_path = dir.join("AFR.txt");
    std::fs::write(
        &eur_path,
        sample_ids[..CASE_COUNT_EUR_END as usize].join("\n") + "\n",
    )
    .unwrap();
    std::fs::write(
        &afr_path,
        sample_ids[CASE_COUNT_EUR_END as usize..].join("\n") + "\n",
    )
    .unwrap();

    let output = dir.join("out");
    GwasConfig {
        genetic_data_path: genetic_data_path.to_string_lossy().into_owned(),
        phenotype_data_path: phenotype_path.to_string_lossy().into_owned(),
        covariate_data_path: Some(covariate_path.to_string_lossy().into_owned()),
        cli_sample_sets: vec![
            format!("EUR={}", eur_path.display()),
            format!("AFR={}", afr_path.display()),
        ],
        working_dir: dir.join("staging").to_string_lossy().into_owned(),
        covariate_list: Some(vec!["PC1".to_string()]),
        allow_missing_covariates: true,
        allow_missing_loco_offsets: false,
        chromosomes: vec!["chr1".to_string()],
        block_size: 4,
        min_cell_count_threshold: 0,
        min_effective_mac_filter: Some(0),
        case_count_gate: empiroar_core::phenotype::CaseCountGate::from_pairs(
            Some(CASE_COUNT_N),
            [],
        ),
        ..minimal_gwas_config(output.to_str().unwrap())
    }
}
