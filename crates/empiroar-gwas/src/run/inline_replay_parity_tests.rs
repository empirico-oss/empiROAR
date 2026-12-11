//! A quantitative GWAS that writes inline meta, replayed from the parquet
//! that run wrote, emits the same meta rows and the same sidecar counters.
//!
//! Proven: the writer-plus-replay path on a new quantitative tree, driven
//! through `MetaReplayDriver::with_schedule` with two phenotypes in flight
//! and a writer pool of 2. Dosage and phenotype are closed-form, so the
//! planted variant is a real signal and not a noise match. One cohort's
//! compacted leaf is split into two parquet files of the same schema before
//! replay, with the later file holding the lower position, so that cohort
//! is the production unsorted re-read. Compared fields include direction,
//! heterogeneity, cell and allele totals, and the sidecar counters
//! `MetaAnalysisMetadata` writes, including the ones a quantitative fixture
//! leaves at 0. `n_unrecognized_regression_type` is not among them: the
//! sink counts it and the completion log prints it, but the sidecar payload
//! does not copy it. Not proven: the production meta MAC default (both 30-sample
//! cohorts fail MAC 100, so admission is off), the production per-cohort
//! cell-count default (a quantitative row can store `min_cell_count` 0, so
//! that gate is 0), Firth standard-error pooling (a quantitative trait
//! never enters Firth), or row order (replay position order and inline block
//! order may differ).
//!
//! Inline meta under an explicit phenotype slice width writes the meta rows
//! of the unbatched run, bit for bit, at widths 1, 7 and all. That pins the
//! slicing (every slice pools every cohort of its phenotypes), not when a
//! partition is published or committed; the runner and SIGTERM tests
//! pin that.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{Array, AsArray, RecordBatch, UInt32Array};
use arrow::datatypes::{DataType, Float32Type, Float64Type, UInt16Type, UInt32Type};
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_runtime::parameter_report::ParameterSource;
use empiroar_runtime::run_metadata::{RunAnnotations, RunId, RunSession};
use empiroar_storage::{LocalStorageBackend, StorageBackend, WriteMode};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use polars::prelude::*;

use super::execute_gwas_analysis;
use crate::meta::aggregator::lookup_meta_method_descriptor;
use crate::meta::replay_driver::MetaReplayDriver;
use crate::meta::replay_schedule::ReplaySchedule;
use crate::meta::{MetaSinkBuilder, ParquetGwasResultsSource};
use crate::results_repo::default_gwas_writer_props;
use crate::run::defaults;

const N_PER_COHORT: u32 = 30;
const COHORTS: [&str; 2] = ["pop1", "pop2"];
const PHENOTYPES: [&str; 2] = ["qt", "qt2"];
const CHROM: &str = "chr1";
const RUN_ID: &str = "inline-replay-parity";
/// Replay schedule the CLI would install for `--threads 2`. Two groups share
/// a writer pool of 2; a finished group waits on the other group's ticket.
const REPLAY_THREADS: usize = 2;
const REPLAY_GROUPS_IN_FLIGHT: usize = 2;
const REPLAY_WRITER_POOL: usize = 2;
const REPLAY_COMPACTION_WORKERS: usize = 1;
/// `phenotype = 0.5 * dosage + 0.2 * ((sample % 4) - 1.5) + cohort_offset`.
/// The period-4 term is orthogonal to the planted dosage inside a cohort,
/// so the slope stays 0.5, and it is large enough that the residual is not
/// zero. A perfect line writes SE 0, and meta drops that row.
const PLANTED_SLOPE: f64 = 0.5;
const RESIDUAL_SCALE: f64 = 0.2;
const COHORT_OFFSET: [f64; 2] = [0.0, 1.25];
/// Floor under the planted |meta_beta|. The slope is 0.5; a both-sides-zero
/// match, or a run that dropped the signal, fails this without needing the
/// other side.
const SIGNAL_BETA_FLOOR: f32 = 0.05;

const SIGNAL: &str = "chr1:100:A:G";
const NULL_VARIANTS: [&str; 3] = ["chr1:200:A:G", "chr1:300:A:G", "chr1:400:A:G"];

/// Sidecar names, not the in-memory counter names. `n_skipped_min_cohorts`
/// is written as `n_variants_skipped_min_cohorts`; `n_dropped_bad_se` is
/// written as `n_variants_dropped_bad_se`. These are the counters
/// [`crate::meta::metadata::MetaAnalysisMetadata`] copies. Timing fields are
/// omitted: inline records a worker clock and replay does not.
/// `n_unrecognized_regression_type` is a sink counter the completion log
/// prints, but `MetaRunContext::payload` does not copy it, so it is not a
/// sidecar field and cannot be compared here.
const COUNTERS: [&str; 20] = [
    "n_meta_records",
    "n_variants_skipped_min_cohorts",
    "n_variants_dropped_bad_se",
    "n_dropped_duplicate_cohort",
    "n_duplicate_cohort_divergent",
    "n_dropped_no_usable_se",
    "n_dropped_saturated_fisher_exact",
    "n_dropped_null_headline",
    "n_heterogeneity_computed",
    "n_heterogeneity_undefined_low_k",
    "n_heterogeneity_undefined_invalid_numeric",
    "n_firth_se_recomputed",
    "n_firth_se_wald_fallback",
    "n_firth_se_stored_wald",
    "n_firth_se_dropped",
    "n_excluded_low_mcc",
    "n_dropped_fisher_se_from_p",
    "n_dropped_min_mcc",
    "n_dropped_min_mac",
    "n_dropped_regression_type",
];

#[derive(Debug)]
struct MetaRow {
    meta_beta: f32,
    meta_se: f32,
    meta_z: f32,
    meta_p_value: f64,
    meta_q: f64,
    meta_i2: f64,
    n_studies: u16,
    direction: String,
    cohorts_included: String,
    regression_types: String,
    meta_mcc: u32,
    meta_mac: u32,
    n_samples_total: u32,
    n_cases_total: u32,
    n_controls_total: u32,
    n_alt_alleles_total: u32,
    n_ref_alleles_total: u32,
}

fn dosage(variant_id: &str, sample: u32) -> u32 {
    let within = sample % N_PER_COHORT;
    match variant_id {
        // 0,1,2,0,1,2,... in each cohort. Both cohorts vary, and the mean
        // ALT dosage is 1, so the fit stays on stored ALT.
        SIGNAL => within % 3,
        // Null: not the planted index (`within % 3`) and not the period-4
        // residual, so neither moves with the phenotype.
        "chr1:200:A:G" => u32::from(within % 5 < 2),
        "chr1:300:A:G" => u32::from(within % 7 < 3),
        "chr1:400:A:G" => u32::from(within % 11 < 6),
        _ => panic!("unplanted variant {variant_id}"),
    }
}

/// `0.5 * dosage(SIGNAL) + 0.2 * ((within % 4) - 1.5) + COHORT_OFFSET[cohort]`.
fn phenotype(sample: u32) -> f64 {
    let within = sample % N_PER_COHORT;
    let cohort = usize::from(sample >= N_PER_COHORT);
    PLANTED_SLOPE * f64::from(dosage(SIGNAL, sample))
        + RESIDUAL_SCALE * (f64::from(within % 4) - 1.5)
        + COHORT_OFFSET[cohort]
}

fn plant(genotype: &mut ETXRoaringGenotype, sample: u32, dosage: u32) {
    match dosage {
        0 => {}
        1 => genotype.hets.add(sample),
        2 => genotype.encoded_homs.add(sample),
        _ => panic!("dosage {dosage} is not 0, 1, or 2"),
    }
}

fn write_dataset(dir: &Path) -> (PathBuf, Vec<String>) {
    let n = N_PER_COHORT * 2;
    let sample_ids: Vec<String> = (0..n).map(|i| format!("S{i}")).collect();
    let variant_ids = [SIGNAL, NULL_VARIANTS[0], NULL_VARIANTS[1], NULL_VARIANTS[2]];
    let genotypes: Vec<ETXRoaringGenotype> = variant_ids
        .into_iter()
        .map(|variant_id| {
            let mut genotype = ETXRoaringGenotype::new(variant_id.to_string());
            for sample in 0..n {
                plant(&mut genotype, sample, dosage(variant_id, sample));
            }
            genotype
        })
        .collect();
    let path = dir.join("dataset.roar");
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids.clone())
        .output_path(path.to_str().unwrap())
        .description("inline replay parity fixture")
        .rows_per_batch(4)
        .batches_per_file(1)
        .threads(1)
        .build()
        .expect("build fixture dataset");
    (path, sample_ids)
}

fn write_phenotypes(dir: &Path, sample_ids: &[String]) -> PathBuf {
    let values: Vec<f64> = (0..sample_ids.len() as u32).map(phenotype).collect();
    let mut columns = vec![Column::new(
        defaults::GWAS_SAMPLE_ID_COLUMN.into(),
        sample_ids.to_vec(),
    )];
    for phenotype_id in PHENOTYPES {
        columns.push(Column::new(phenotype_id.into(), values.clone()));
    }
    let mut frame = DataFrame::new_infer_height(columns).unwrap();
    let path = dir.join("phenotypes.parquet");
    let mut file = std::fs::File::create(&path).unwrap();
    ParquetWriter::new(&mut file).finish(&mut frame).unwrap();
    path
}

fn quantitative_config(dir: &Path) -> crate::run::GwasConfig {
    let (genetic, sample_ids) = write_dataset(dir);
    let phenotype_path = write_phenotypes(dir, &sample_ids);
    let cli_sample_sets = COHORTS
        .into_iter()
        .enumerate()
        .map(|(cohort, name)| {
            let start = cohort * N_PER_COHORT as usize;
            let end = start + N_PER_COHORT as usize;
            let path = dir.join(format!("{name}.txt"));
            std::fs::write(&path, sample_ids[start..end].join("\n") + "\n").unwrap();
            format!("{name}={}", path.display())
        })
        .collect();
    let output = dir.join("gwas");
    let mut config = crate::test_support::minimal_gwas_config(output.to_str().unwrap());
    config.genetic_data_path = genetic.to_string_lossy().into_owned();
    config.phenotype_data_path = phenotype_path.to_string_lossy().into_owned();
    config.cli_sample_sets = cli_sample_sets;
    config.working_dir = dir.join("staging").to_string_lossy().into_owned();
    config.phenotype_plan = empiroar_core::PhenotypePlan::from_requested(Some(
        PHENOTYPES.iter().map(|name| (*name).to_string()).collect(),
    ));
    config.trait_type = Some("quantitative".to_string());
    config.chromosomes = vec![CHROM.to_string()];
    config.num_threads = 1;
    config.block_size = 2;
    // A quantitative row has no 2x2. The production cell-count default would
    // drop every row before meta sees it.
    config.min_cell_count_threshold = 0;
    // The planted dosages have MAC well above 2. Pin the bound so a default
    // change cannot drop the signal without this test saying so.
    config.min_effective_mac_filter = Some(2);
    config.write_mode = WriteMode::ErrorIfExists;
    config.meta_output_dir = Some(dir.join("meta").to_string_lossy().into_owned());
    config.meta_method = crate::meta::IVW_FE_METHOD_DESCRIPTOR.method_id.to_string();
    config.meta_min_cohorts = 2;
    // A quantitative row stores `min_cell_count` 0. The production default
    // of 5 excludes every QT row before the pool, so the signal would never
    // be written. This does not prove that default.
    config.meta_min_cohort_mcc = 0;
    // Production `--meta-min-mac` is 100. A 30-sample cohort has at most 60
    // alleles, so both cohorts would be dropped and the signal check would
    // be vacuous. This does not prove the production MAC default.
    config.meta_cohort_admission = crate::meta::CohortAdmission::OFF;
    config.annotations.run_id = Some(RunId::parse(RUN_ID).unwrap());
    config
}

fn parquet_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|ext| ext == "parquet") {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

fn hive_value(path: &Path, key: &str) -> String {
    let prefix = format!("{key}=");
    path.components()
        .filter_map(|component| component.as_os_str().to_str())
        .find_map(|component| component.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("{path:?} has no {key} partition"))
        .to_string()
}

fn u32_column(batch: &RecordBatch, name: &str) -> arrow::array::PrimitiveArray<UInt32Type> {
    batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("{name} missing"))
        .as_primitive::<UInt32Type>()
        .clone()
}

fn string_column<'a>(
    batch: &'a RecordBatch,
    name: &str,
) -> &'a arrow::array::GenericStringArray<i32> {
    batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("{name} missing"))
        .as_string::<i32>()
}

fn read_meta_rows(root: &Path) -> BTreeMap<(String, String, String), MetaRow> {
    let mut rows = BTreeMap::new();
    for path in parquet_files(root) {
        let phenotype_id = hive_value(&path, "phenotype_id");
        let chrom = hive_value(&path, "chrom");
        let file = std::fs::File::open(&path).unwrap();
        for batch in ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .build()
            .unwrap()
        {
            let batch = batch.unwrap();
            let variants = string_column(&batch, "genetic_entity_id");
            let beta = batch
                .column_by_name("meta_beta")
                .unwrap()
                .as_primitive::<Float32Type>();
            let se = batch
                .column_by_name("meta_se")
                .unwrap()
                .as_primitive::<Float32Type>();
            let z = batch
                .column_by_name("meta_z")
                .unwrap()
                .as_primitive::<Float32Type>();
            let p = batch
                .column_by_name("meta_p_value")
                .unwrap()
                .as_primitive::<Float64Type>();
            let q = batch
                .column_by_name("meta_q")
                .unwrap()
                .as_primitive::<Float64Type>();
            let i2 = batch
                .column_by_name("meta_i2")
                .unwrap()
                .as_primitive::<Float64Type>();
            let n_studies = batch
                .column_by_name("n_studies")
                .unwrap()
                .as_primitive::<UInt16Type>();
            let direction = string_column(&batch, "direction");
            let cohorts = string_column(&batch, "cohorts_included");
            let regression_types = string_column(&batch, "regression_types");
            let meta_mcc = u32_column(&batch, "meta_mcc");
            let meta_mac = u32_column(&batch, "meta_mac");
            let n_samples_total = u32_column(&batch, "n_samples_total");
            let n_cases_total = u32_column(&batch, "n_cases_total");
            let n_controls_total = u32_column(&batch, "n_controls_total");
            let n_alt_alleles_total = u32_column(&batch, "n_alt_alleles_total");
            let n_ref_alleles_total = u32_column(&batch, "n_ref_alleles_total");
            assert_eq!(beta.data_type(), &DataType::Float32);
            assert_eq!(p.data_type(), &DataType::Float64);
            assert_eq!(q.data_type(), &DataType::Float64);
            for i in 0..batch.num_rows() {
                let key = (
                    phenotype_id.clone(),
                    chrom.clone(),
                    variants.value(i).to_string(),
                );
                let inserted = rows.insert(
                    key.clone(),
                    MetaRow {
                        meta_beta: beta.value(i),
                        meta_se: se.value(i),
                        meta_z: z.value(i),
                        meta_p_value: p.value(i),
                        meta_q: q.value(i),
                        meta_i2: i2.value(i),
                        n_studies: n_studies.value(i),
                        direction: direction.value(i).to_string(),
                        cohorts_included: cohorts.value(i).to_string(),
                        regression_types: regression_types.value(i).to_string(),
                        meta_mcc: meta_mcc.value(i),
                        meta_mac: meta_mac.value(i),
                        n_samples_total: n_samples_total.value(i),
                        n_cases_total: n_cases_total.value(i),
                        n_controls_total: n_controls_total.value(i),
                        n_alt_alleles_total: n_alt_alleles_total.value(i),
                        n_ref_alleles_total: n_ref_alleles_total.value(i),
                    },
                );
                assert!(inserted.is_none(), "duplicate meta row {key:?}");
            }
        }
    }
    rows
}

fn replay_schedule() -> ReplaySchedule {
    ReplaySchedule {
        groups_in_flight: REPLAY_GROUPS_IN_FLIGHT,
        unresolved_cap: crate::meta::replay_window::DEFAULT_UNRESOLVED_CAP,
        emit_chunk: crate::meta::replay_window::DEFAULT_EMIT_CHUNK,
        read_batch: crate::meta::replay_schedule::DEFAULT_READ_BATCH,
        inflight_gets: crate::meta::replay_schedule::DEFAULT_INFLIGHT_GETS,
    }
}

fn replay_report(
    config: &crate::run::GwasConfig,
    gwas_root: &Path,
    replay_dir: &Path,
    schedule: ReplaySchedule,
) -> empiroar_runtime::parameter_report::ParameterReport {
    crate::meta::parameter_report::parameter_report(
        &crate::meta::MetaReportConfig {
            gwas_output: gwas_root.display().to_string(),
            output: replay_dir.display().to_string(),
            cohorts: None,
            meta_method: config.meta_method.clone(),
            min_cohorts: config.meta_min_cohorts,
            min_cohort_mcc: config.meta_min_cohort_mcc,
            min_mcc: config.meta_cohort_admission.min_mcc(),
            min_mac: config.meta_cohort_admission.min_mac(),
            regression_types: config.meta_regression_types.as_csv(),
            require_all_cohorts: config.meta_require_all_cohorts,
            allow_missing_headline_columns: false,
            compaction_workers: REPLAY_COMPACTION_WORKERS,
            target_chromosomes: config.chromosomes.clone(),
            phenotypes: PHENOTYPES.iter().map(|name| (*name).to_string()).collect(),
            working_dir: replay_dir.join("staging").display().to_string(),
            write_mode: WriteMode::ErrorIfExists.to_string(),
            resource_profile: false,
            resource_profile_interval: config.resource_profile_interval_seconds,
            resource_profile_output_timeseries: None,
            num_threads: REPLAY_THREADS,
            replay_groups_in_flight: schedule.groups_in_flight,
            replay_unresolved_cap: schedule.unresolved_cap,
            replay_inflight_gets: schedule.inflight_gets,
            replay_writer_pool: REPLAY_WRITER_POOL,
        },
        &std::collections::BTreeSet::new(),
        ParameterSource::Cli,
        false,
    )
    .expect("replay parameter report")
}

fn replay_context(
    config: &crate::run::GwasConfig,
    method: crate::meta::MetaMethodDescriptor,
    cohorts: Vec<String>,
    firth_se: crate::meta::FirthSeProvenance,
) -> crate::meta::MetaRunContext {
    crate::meta::MetaRunContext {
        method,
        cohorts,
        min_cohorts: config.meta_min_cohorts,
        require_all_cohorts: config.meta_require_all_cohorts,
        firth_se,
        min_cohort_mcc: config.meta_min_cohort_mcc,
        min_mcc: config.meta_cohort_admission.min_mcc(),
        min_mac: config.meta_cohort_admission.min_mac(),
        regression_types: config.meta_regression_types.as_csv(),
        warnings: Vec::new(),
    }
}

/// Drive replay through the same session the CLI uses, so the sidecar is the
/// one `RunSession` writes rather than a hand-built document. Gates are the
/// GWAS config's, not a hardcoded allowlist. The schedule and writer-pool
/// size are the CLI's `with_schedule` path, not `MetaReplayDriver::new`.
fn replay(config: &crate::run::GwasConfig, gwas_root: &Path, replay_dir: &Path) {
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let output = replay_dir.display().to_string();
    let method = lookup_meta_method_descriptor(&config.meta_method)
        .unwrap_or_else(|| panic!("unknown meta method {}", config.meta_method));
    let schedule = replay_schedule();
    let annotations = RunAnnotations {
        run_id: Some(RunId::parse(RUN_ID).unwrap()),
        ..RunAnnotations::default()
    };
    let session = RunSession::start(
        Arc::clone(&storage),
        method.run_kind(),
        annotations,
        output.clone(),
        WriteMode::ErrorIfExists,
    )
    .expect("replay session")
    .with_parameter_report(replay_report(config, gwas_root, replay_dir, schedule));
    let staging = replay_dir.join("staging");
    std::fs::create_dir_all(&staging).unwrap();
    let failed = replay_context(
        config,
        method,
        COHORTS.iter().map(|name| (*name).to_string()).collect(),
        crate::meta::FirthSeProvenance::default(),
    )
    .without_results();
    session
        .run(
            |session| {
                let listed = ParquetGwasResultsSource::list_for_headline_policy(
                    gwas_root.to_str().unwrap(),
                    Arc::clone(&storage),
                    None,
                    false,
                    &[],
                    &[],
                    false,
                )?;
                let planned = listed.listed_partitions().to_vec();
                let source = listed.finish(&[])?;
                let firth_se = source.firth_se_provenance().clone();
                let resolver = source.resolver().clone();
                let sink = MetaSinkBuilder::new(
                    staging.to_str().unwrap(),
                    session.run_id().as_str(),
                    session.run_id().as_str(),
                    &output,
                    Arc::clone(&storage),
                    Arc::clone(&resolver),
                )
                .method(method)
                .min_cohorts(config.meta_min_cohorts)
                .min_cohort_mcc(config.meta_min_cohort_mcc)
                .cohort_admission(config.meta_cohort_admission)
                .regression_types(config.meta_regression_types.clone())
                .require_all_cohorts(config.meta_require_all_cohorts)
                .write_mode(WriteMode::ErrorIfExists)
                .planned_partitions(planned)
                .compaction_workers(REPLAY_COMPACTION_WORKERS)
                .writer_pool_size(REPLAY_WRITER_POOL)
                .build()?;
                let outcome = MetaReplayDriver::new(source, sink)
                    .with_schedule(schedule)
                    .run();
                let message = outcome.error_message.clone();
                let report = replay_context(config, method, resolver.cohorts().to_vec(), firth_se)
                    .report(outcome);
                match message {
                    Some(message) => Err(message.into()),
                    None => Ok(((), report)),
                }
            },
            || failed,
        )
        .unwrap_or_else(|err: Box<dyn std::error::Error>| panic!("replay session: {err}"));
}

/// Read every row of one result leaf. The file schema is kept, including
/// `p_value`, `error_kind`, and `chi_square` when the GWAS writer emitted them.
fn read_gwas_batches(path: &Path) -> Vec<RecordBatch> {
    let file =
        std::fs::File::open(path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap_or_else(|err| panic!("footer {}: {err}", path.display()))
        .build()
        .unwrap_or_else(|err| panic!("reader {}: {err}", path.display()))
        .map(|batch| batch.unwrap_or_else(|err| panic!("batch {}: {err}", path.display())))
        .collect()
}

fn write_gwas_leaf(path: &Path, batches: &[RecordBatch]) {
    let schema = batches
        .first()
        .unwrap_or_else(|| panic!("{} has no batches", path.display()))
        .schema();
    let file = std::fs::File::create(path)
        .unwrap_or_else(|err| panic!("create {}: {err}", path.display()));
    let mut writer = ArrowWriter::try_new(file, schema, Some(default_gwas_writer_props()))
        .unwrap_or_else(|err| panic!("writer {}: {err}", path.display()));
    for batch in batches {
        writer
            .write(batch)
            .unwrap_or_else(|err| panic!("write {}: {err}", path.display()));
        // Production writer properties buffer a row group. Flush each batch
        // so a one-row leaf is a finished row group, not an empty file.
        writer
            .flush()
            .unwrap_or_else(|err| panic!("flush {}: {err}", path.display()));
    }
    writer
        .close()
        .unwrap_or_else(|err| panic!("close {}: {err}", path.display()));
}

fn gwas_result_leaves(root: &Path) -> Vec<PathBuf> {
    parquet_files(root)
        .into_iter()
        .filter(|path| super::is_result_leaf(root, path))
        .collect()
}

/// Split one cohort's compacted leaf into two files under the same hive path.
///
/// Inline GWAS merge-compacts each partition to one file, so a block-size
/// change does not leave two leaves. The later file holds the lowest
/// position and the early file holds the rest, which is the production
/// concatenated-file case that forces the unsorted re-read. Every row is
/// kept. The other cohort, and this cohort's other phenotype, stay one
/// file. Schema, including nullable `p_value` / `error_kind` /
/// `chi_square`, is the file's own.
fn split_one_cohort_leaf(gwas_root: &Path) -> String {
    let leaves = gwas_result_leaves(gwas_root);
    let pop1: Vec<_> = leaves
        .iter()
        .filter(|path| {
            path.components()
                .any(|component| component.as_os_str().to_str() == Some("sample_set_id=pop1"))
        })
        .cloned()
        .collect();
    assert!(
        !pop1.is_empty(),
        "pop1 wrote no result leaf under {}",
        gwas_root.display()
    );
    let source = pop1
        .iter()
        .find(|path| {
            path.components()
                .any(|component| component.as_os_str().to_str() == Some("phenotype_id=qt"))
        })
        .cloned()
        .unwrap_or_else(|| pop1[0].clone());
    let batches = read_gwas_batches(&source);
    let combined = arrow::compute::concat_batches(&batches[0].schema(), &batches)
        .unwrap_or_else(|err| panic!("concat {}: {err}", source.display()));
    assert!(
        combined.num_rows() >= 2,
        "{} has {} rows; a two-leaf split needs at least 2",
        source.display(),
        combined.num_rows()
    );
    let positions = combined
        .column_by_name("position")
        .unwrap_or_else(|| panic!("{} has no position", source.display()))
        .as_primitive::<UInt32Type>();
    let mut order: Vec<usize> = (0..combined.num_rows()).collect();
    order.sort_by_key(|&row| positions.value(row));
    let low = order[0];
    let rest: Vec<usize> = order[1..].iter().rev().copied().collect();
    assert!(
        positions.value(rest[0]) > positions.value(low),
        "the later leaf must hold a lower position than the early leaf"
    );
    let indices = |rows: &[usize]| {
        UInt32Array::from(
            rows.iter()
                .map(|row| u32::try_from(*row).unwrap())
                .collect::<Vec<_>>(),
        )
    };
    let early_batch = arrow::compute::take_record_batch(&combined, &indices(&rest))
        .unwrap_or_else(|err| panic!("take early rows: {err}"));
    let late_batch = arrow::compute::take_record_batch(&combined, &indices(&[low]))
        .unwrap_or_else(|err| panic!("take late row: {err}"));
    let parent = source.parent().unwrap();
    let stem = source.file_stem().unwrap().to_str().unwrap();
    let early = parent.join(format!("{stem}-leaf-a.parquet"));
    let late = parent.join(format!("{stem}-leaf-b.parquet"));
    write_gwas_leaf(&early, &[early_batch]);
    write_gwas_leaf(&late, &[late_batch]);
    std::fs::remove_file(&source)
        .unwrap_or_else(|err| panic!("remove {}: {err}", source.display()));
    let relative = source
        .strip_prefix(gwas_root)
        .unwrap()
        .parent()
        .unwrap()
        .display()
        .to_string();
    let leaves_after = gwas_result_leaves(gwas_root)
        .into_iter()
        .filter(|path| path.starts_with(parent))
        .count();
    assert_eq!(
        leaves_after, 2,
        "{relative} must hold exactly the two split leaves"
    );
    relative
}

fn sidecar(dir: &Path, prefix: &str) -> serde_json::Value {
    let path = dir
        .join("metadata")
        .join(format!("{prefix}__{RUN_ID}.jsonl"));
    let bytes = std::fs::read(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    serde_json::from_slice(&bytes)
        .unwrap_or_else(|err| panic!("{} is not json: {err}", path.display()))
}

fn analysis<'a>(doc: &'a serde_json::Value, what: &str) -> &'a serde_json::Value {
    doc.get("analysis_specific")
        .unwrap_or_else(|| panic!("{what} has no analysis_specific: {doc}"))
}

fn counter(doc: &serde_json::Value, name: &str) -> u64 {
    doc[name]
        .as_u64()
        .unwrap_or_else(|| panic!("{name} missing from {doc}"))
}

fn parameter<'a>(doc: &'a serde_json::Value, name: &str) -> &'a serde_json::Value {
    doc["parameters"]
        .get(name)
        .unwrap_or_else(|| panic!("{name} missing from parameters {}", doc["parameters"]))
}

fn assert_f32_bits(field: &str, inline: f32, replay: f32, key: &(String, String, String)) {
    let (phenotype, chrom, variant) = key;
    assert_eq!(
        inline.to_bits(),
        replay.to_bits(),
        "{phenotype} {chrom} {variant}: {field} inline {inline} replay {replay}"
    );
}

fn assert_f64_bits(field: &str, inline: f64, replay: f64, key: &(String, String, String)) {
    let (phenotype, chrom, variant) = key;
    assert_eq!(
        inline.to_bits(),
        replay.to_bits(),
        "{phenotype} {chrom} {variant}: {field} inline {inline} replay {replay}"
    );
}

fn assert_u32_equal(field: &str, inline: u32, replay: u32, key: &(String, String, String)) {
    let (phenotype, chrom, variant) = key;
    assert_eq!(
        inline, replay,
        "{phenotype} {chrom} {variant}: {field} inline {inline} replay {replay}"
    );
}

fn assert_bits_equal(inline: &MetaRow, replay: &MetaRow, key: &(String, String, String)) {
    let (phenotype, chrom, variant) = key;
    assert_f32_bits("meta_beta", inline.meta_beta, replay.meta_beta, key);
    assert_f32_bits("meta_se", inline.meta_se, replay.meta_se, key);
    assert_f32_bits("meta_z", inline.meta_z, replay.meta_z, key);
    assert_f64_bits(
        "meta_p_value",
        inline.meta_p_value,
        replay.meta_p_value,
        key,
    );
    assert_f64_bits("meta_q", inline.meta_q, replay.meta_q, key);
    assert_f64_bits("meta_i2", inline.meta_i2, replay.meta_i2, key);
    assert_eq!(
        inline.n_studies, replay.n_studies,
        "{phenotype} {chrom} {variant}: n_studies"
    );
    assert_eq!(
        inline.direction, replay.direction,
        "{phenotype} {chrom} {variant}: direction"
    );
    assert_eq!(
        inline.cohorts_included, replay.cohorts_included,
        "{phenotype} {chrom} {variant}: cohorts_included"
    );
    assert_eq!(
        inline.regression_types, replay.regression_types,
        "{phenotype} {chrom} {variant}: regression_types"
    );
    assert_u32_equal("meta_mcc", inline.meta_mcc, replay.meta_mcc, key);
    assert_u32_equal("meta_mac", inline.meta_mac, replay.meta_mac, key);
    assert_u32_equal(
        "n_samples_total",
        inline.n_samples_total,
        replay.n_samples_total,
        key,
    );
    assert_u32_equal(
        "n_cases_total",
        inline.n_cases_total,
        replay.n_cases_total,
        key,
    );
    assert_u32_equal(
        "n_controls_total",
        inline.n_controls_total,
        replay.n_controls_total,
        key,
    );
    assert_u32_equal(
        "n_alt_alleles_total",
        inline.n_alt_alleles_total,
        replay.n_alt_alleles_total,
        key,
    );
    assert_u32_equal(
        "n_ref_alleles_total",
        inline.n_ref_alleles_total,
        replay.n_ref_alleles_total,
        key,
    );
}

/// Planting is `phenotype = 0.5 * dosage + 0.2 * ((within % 4) - 1.5) +
/// cohort_offset`. The period-4 term is orthogonal to the planted dosage
/// inside a cohort, and QT regresses on stored ALT, so the pooled beta has
/// the sign of 0.5. Removing the `0.5 * dosage` term leaves that residual;
/// its slope on the planted dosage is 0, and `|meta_beta| > 0.05` fails on
/// its own.
fn assert_planted_signal(rows: &BTreeMap<(String, String, String), MetaRow>) {
    for phenotype in PHENOTYPES {
        let signal = rows
            .get(&(phenotype.to_string(), CHROM.to_string(), SIGNAL.to_string()))
            .unwrap_or_else(|| panic!("{phenotype} {SIGNAL} missing from meta rows {rows:?}"));
        assert_eq!(
            signal.n_studies, 2,
            "{phenotype} {SIGNAL} must pool both cohorts"
        );
        assert_eq!(signal.direction.len(), COHORTS.len());
        assert!(
            signal.meta_beta.is_finite() && signal.meta_beta > SIGNAL_BETA_FLOOR,
            "{phenotype} {SIGNAL}: phenotype = {PLANTED_SLOPE} * dosage + {RESIDUAL_SCALE} * ((within % 4) - 1.5) + cohort_offset, so meta_beta must be finite and > {SIGNAL_BETA_FLOOR}; got {}",
            signal.meta_beta
        );
        assert!(
            signal.n_samples_total >= N_PER_COHORT,
            "{phenotype} {SIGNAL} n_samples_total {}",
            signal.n_samples_total
        );
        for variant in NULL_VARIANTS {
            let null = rows
                .get(&(
                    phenotype.to_string(),
                    CHROM.to_string(),
                    variant.to_string(),
                ))
                .unwrap_or_else(|| panic!("null {phenotype} {variant} missing from meta rows"));
            assert!(
                null.meta_beta.abs() < signal.meta_beta.abs(),
                "{phenotype} {variant} |meta_beta| {} is not below the planted |meta_beta| {}",
                null.meta_beta.abs(),
                signal.meta_beta.abs()
            );
        }
    }
}

fn resolved_parameter<'a>(doc: &'a serde_json::Value, name: &str) -> &'a serde_json::Value {
    doc["parameter_resolution"]
        .as_array()
        .unwrap_or_else(|| panic!("parameter_resolution is not an array: {doc}"))
        .iter()
        .find(|entry| entry["name"] == name)
        .unwrap_or_else(|| panic!("{name} missing from parameter_resolution"))
        .get("value")
        .unwrap_or_else(|| panic!("{name} has no value"))
}

#[test]
fn inline_gwas_meta_matches_replay_of_its_output() {
    let temp = tempfile::tempdir().unwrap();
    let config = quantitative_config(temp.path());
    execute_gwas_analysis(config.clone())
        .unwrap_or_else(|err| panic!("inline quantitative meta run: {err:#}"));

    let gwas_root = PathBuf::from(&config.output_path);
    let meta_dir = PathBuf::from(config.meta_output_dir.as_ref().unwrap());
    let inline_rows = read_meta_rows(&meta_dir);
    let split_partition = split_one_cohort_leaf(&gwas_root);
    assert!(
        split_partition.contains("sample_set_id=pop1"),
        "split the wrong cohort: {split_partition}"
    );
    let replay_dir = temp.path().join("replay");
    replay(&config, &gwas_root, &replay_dir);
    let replay = read_meta_rows(&replay_dir);

    let groups: std::collections::BTreeSet<_> = inline_rows
        .keys()
        .map(|(phenotype, chrom, _)| (phenotype.clone(), chrom.clone()))
        .collect();
    assert_eq!(
        groups.len(),
        PHENOTYPES.len(),
        "expected one group per phenotype, got {groups:?}"
    );
    assert_eq!(
        inline_rows.keys().collect::<Vec<_>>(),
        replay.keys().collect::<Vec<_>>(),
        "inline and replay key sets differ"
    );
    assert!(!inline_rows.is_empty(), "meta wrote no rows");
    for key in inline_rows.keys() {
        assert_bits_equal(&inline_rows[key], &replay[key], key);
    }
    assert_planted_signal(&inline_rows);

    let inline_sidecar = sidecar(&meta_dir, "meta_ivw_fe");
    let replay_sidecar = sidecar(&replay_dir, "meta_ivw_fe");
    let inline_doc = analysis(&inline_sidecar, "inline meta");
    let replay_doc = analysis(&replay_sidecar, "replay meta");
    for name in COUNTERS {
        assert_eq!(
            counter(inline_doc, name),
            counter(replay_doc, name),
            "{name}"
        );
    }
    assert!(counter(inline_doc, "n_meta_records") > 0);
    assert_eq!(counter(inline_doc, "n_firth_se_stored_wald"), 0);
    assert_eq!(inline_doc["firth_se_policy"], "lrt_recomputed");
    assert_eq!(replay_doc["firth_se_policy"], inline_doc["firth_se_policy"]);
    // Replay does not read the GWAS sidecar, so a quantitative cohort
    // with `chi_square` or `p_value` is recorded. Inline still leaves the
    // list empty: it never had a per-cohort source. Neither writes
    // `stored_wald`.
    let replay_sources = replay_doc["firth_se_sources"]
        .as_array()
        .unwrap_or_else(|| panic!("replay firth_se_sources is not an array: {replay_doc}"));
    let mut recorded: Vec<_> = replay_sources
        .iter()
        .map(|entry| {
            (
                entry["cohort"].as_str().unwrap_or("").to_string(),
                entry["source"].as_str().unwrap_or("").to_string(),
            )
        })
        .collect();
    recorded.sort();
    assert_eq!(
        recorded,
        vec![
            ("pop1".to_string(), "chi_square".to_string()),
            ("pop2".to_string(), "chi_square".to_string()),
        ],
        "quantitative replay records the recovery column, not an empty list"
    );
    assert_eq!(inline_doc["firth_se_sources"], serde_json::json!([]));
    // The split keeps identical rows, so the duplicate collapse stays quiet.
    // A quantitative fixture also cannot trip the blank-type counter, and
    // that counter is not copied into the sidecar.
    assert_eq!(counter(inline_doc, "n_dropped_duplicate_cohort"), 0);
    assert_eq!(counter(replay_doc, "n_dropped_no_usable_se"), 0);
    assert!(inline_doc.get("n_unrecognized_regression_type").is_none());
    assert!(replay_doc.get("n_unrecognized_regression_type").is_none());

    let gwas_sidecar = sidecar(&gwas_root, "gwas_run");
    let gwas = analysis(&gwas_sidecar, "gwas");
    assert_eq!(parameter(gwas, "trait_type"), "quantitative");
    assert_eq!(parameter(gwas, "firth_se"), "lrt");
    // Inline stays on one thread. Only the replay report names the schedule
    // `with_schedule` actually ran.
    assert_eq!(resolved_parameter(&replay_sidecar, "num_threads"), 2);
    assert_eq!(
        resolved_parameter(&replay_sidecar, "replay_groups_in_flight"),
        2
    );
    assert_eq!(resolved_parameter(&replay_sidecar, "replay_writer_pool"), 2);
    assert_eq!(resolved_parameter(&inline_sidecar, "num_threads"), 1);
}
