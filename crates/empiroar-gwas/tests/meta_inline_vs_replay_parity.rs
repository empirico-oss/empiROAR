//! Parity test: streaming inline meta vs offline replay meta.
//!
//! Both modes consume the same rows and must write the same partitioned
//! `MetaResult` values (including bit-equal floats) and report equal counters.
//!
//! Inline deliberately visits the cohorts in reverse replay order. An
//! order-sensitive variant makes the shared pivot's cohort sort observable.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{
    BooleanArray, Float32Array, Float64Array, StringArray, UInt16Array, UInt32Array,
};
use arrow::record_batch::RecordBatch;
use empiroar_gwas::block_observer::BlockObserver;
use empiroar_gwas::entities::{
    AssociationResult, BinaryContingencyTable, RegressionType, ResultStatus, VariantPhenotypePair,
};
use empiroar_gwas::meta::{
    all_meta_method_descriptors, CohortAdmission, CohortResolver, MetaBlockObserver, MetaCounters,
    MetaMethodDescriptor, MetaReplayDriver, MetaResult, MetaSinkBuilder, ParquetGwasResultsSource,
    IVW_FE_METHOD_DESCRIPTOR, IVW_RE_DL_METHOD_DESCRIPTOR,
};
use empiroar_gwas::results_repo::ResultsRepository;
use empiroar_gwas::PartitionConfig;
use empiroar_results::StagingResultsRepository;
use empiroar_storage::{partition_columns, LocalStorageBackend, StorageBackend, WriteMode};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use tempfile::tempdir;

const COHORTS: &[&str] = &["pop1", "pop2", "pop3"];

#[test]
fn inline_and_replay_meta_outputs_are_bit_equal() {
    let mut fixture = build_fixture();
    for row in &mut fixture {
        let phenotype = row.variant_phenotype_pair.phenotype_id.as_ref();
        let variant = row.variant_phenotype_pair.variant_id.as_str();
        let cohort = row.sample_set_id.as_ref();
        match (phenotype, variant, cohort) {
            // Null and empty alleles are non-contributors on both paths, but
            // a row already rejected by an earlier gate is only counted there.
            ("pheA", "chr21:1:A:G", "pop2") => row.alleles = None,
            ("pheA", "chr22:10:A:G", "pop2") => {
                row.alleles = Some(Arc::new(
                    empiroar_core::variant_alleles::VariantAlleles::new(
                        Arc::from("A"),
                        Arc::from(""),
                    ),
                ));
            }
            ("pheA", "chr21:4:A:G", "pop2") => {
                row.alleles = None;
                row.regression_type = RegressionType::FisherExact;
            }
            ("pheB", "chr22:11:A:G", "pop2") => {
                row.alleles = None;
                row.p_value = f64::NAN;
            }
            // Replay must recover the LRT width from the row just as inline
            // does, and keep the stored width below the chi-square floor.
            ("pheB", "chr21:1:A:G" | "chr22:10:A:G", _) => {
                row.regression_type = RegressionType::FirthRegression;
                row.chi_square = Some(if row.position == 1 { 12.0 } else { 1e-12 });
            }
            // With equal widths, the two large terms cancel. In canonical
            // cohort order the tiny term survives; added first, it rounds away.
            ("pheB", "chr21:4:A:G", _) => {
                row.standard_error = Some(0.125);
                row.beta = Some(match cohort {
                    "pop1" => 0.25,
                    "pop2" => -0.25,
                    "pop3" => 1e-20,
                    _ => unreachable!("unexpected fixture cohort {cohort}"),
                });
            }
            _ => {}
        }
    }
    let counters = run_parity(&fixture);
    assert_eq!(counters.n_dropped_no_allele, 2);
    assert_eq!(counters.n_dropped_regression_type, 1);
    assert_eq!(counters.n_dropped_null_headline, 1);
    assert_eq!(counters.n_allele_mismatch, 0);
    assert_eq!(counters.n_firth_se_recomputed, 3);
    assert_eq!(counters.n_firth_se_wald_fallback, 3);
    assert_eq!(counters.n_firth_se_dropped, 0);
}

/// Two meta runs that share a `working_dir` and a staging id must not
/// cross-contaminate each other's final output.
///
/// Regression for the meta staging-id collision: `empiroar meta` derived
/// `staging_run_id` from a wall-clock millisecond timestamp, so a fixed-effect
/// and a random-effects replay launched within the same millisecond (common
/// when a pipeline runs both arms back-to-back) shared
/// `working_dir/<staging_run_id>/`. The staging repo stages batch files under
/// `working_dir/<staging_run_id>/<partition>/` and finalize compacts every
/// parquet file it finds there into the run's own final directory. When two
/// method-distinct runs interleave under one staging id, each finalize sees
/// both methods' staged batches and writes the union into its own output.
///
/// The two runs are staged (accept + flush + chrom_complete) *before* either
/// finalizes, so the shared staging tree holds both methods' batch files when
/// each finalize scans it. This is the deterministic analogue of the
/// same-millisecond production race; with distinct staging ids each run owns a
/// private staging subtree and the outputs stay single-method.
#[test]
fn shared_staging_id_does_not_cross_contaminate_methods() {
    let fixture = build_fixture();
    let gwas_dir = tempdir().unwrap();
    let gwas_staging = tempdir().unwrap();
    write_simulated_gwas(&fixture, gwas_staging.path(), gwas_dir.path());

    let shared_working_dir = tempdir().unwrap();
    let collision_id = "identical-staging-id";
    let fe_final = tempdir().unwrap();
    let re_final = tempdir().unwrap();
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());

    let build_sink = |final_dir: &Path, method: MetaMethodDescriptor| {
        let source = ParquetGwasResultsSource::discover(
            gwas_dir.path().to_str().unwrap(),
            storage.clone(),
            None,
        )
        .expect("discover source");
        let resolver = source.resolver().clone();
        let sink = MetaSinkBuilder::new(
            shared_working_dir.path().to_str().unwrap(),
            collision_id,
            // The two arms are two runs: their published leaves carry their
            // own session ids, while the staging id stays deliberately
            // shared to prove the per-process staging isolation.
            &format!("{collision_id}-{}", method.method_id),
            final_dir.to_str().unwrap(),
            storage.clone(),
            resolver,
        )
        .method(method)
        .min_cohorts(2)
        .min_cohort_mcc(0)
        // Keep cohort admission out of the staging regression.
        .cohort_admission(CohortAdmission::OFF)
        .write_mode(WriteMode::Overwrite)
        .build()
        .expect("sink build");
        (source, sink)
    };

    let (fe_source, mut fe_sink) = build_sink(fe_final.path(), IVW_FE_METHOD_DESCRIPTOR);
    let (re_source, mut re_sink) = build_sink(re_final.path(), IVW_RE_DL_METHOD_DESCRIPTOR);

    // Stage both arms into the shared staging tree before either finalizes,
    // mirroring the same-millisecond production race where both replays share
    // one `working_dir/<staging_run_id>/`.
    ParquetGwasResultsSource::drive(fe_source, &mut fe_sink).expect("fe drive");
    ParquetGwasResultsSource::drive(re_source, &mut re_sink).expect("re drive");

    fe_sink.finalize().expect("fe finalize");
    re_sink.finalize().expect("re finalize");

    assert_single_method(fe_final.path(), IVW_FE_METHOD_DESCRIPTOR.method_id);
    assert_single_method(re_final.path(), IVW_RE_DL_METHOD_DESCRIPTOR.method_id);
}

fn assert_single_method(final_dir: &Path, expected_method: &str) {
    let partitions = collect_partitions(final_dir);
    assert!(
        !partitions.is_empty(),
        "expected at least one meta partition under {:?}",
        final_dir
    );
    for partition in &partitions {
        let rows = read_meta_rows(&final_dir.join(partition));
        assert!(
            !rows.is_empty(),
            "partition {} under {:?} produced no rows",
            partition,
            final_dir
        );
        let methods: std::collections::BTreeSet<&str> =
            rows.iter().map(|r| r.meta_method).collect();
        assert_eq!(
            methods,
            std::collections::BTreeSet::from([expected_method]),
            "final dir {:?} partition {} must contain only method {:?}, got {:?}",
            final_dir,
            partition,
            expected_method,
            methods
        );
    }
}

/// Compare fixed-effect output and counters over the same rows and cohort slots.
fn run_parity(fixture: &[AssociationResult]) -> MetaCounters {
    let workspace = tempdir().expect("workspace tempdir");
    let workspace = workspace.path();

    // INLINE: drive MetaBlockObserver directly, write meta_inline/.
    let inline_meta_dir = workspace.join("meta_inline");
    let inline_staging = workspace.join("inline_staging");
    let inline_counters = run_inline(fixture, &inline_staging, &inline_meta_dir);

    // SIMULATE GWAS PARQUET: write the same rows into a partitioned Parquet
    // tree mimicking what `empiroar gwas` writes. Replay assigns slots by
    // alphabetical cohort name, matching `COHORTS`.
    let gwas_simulated = workspace.join("gwas_simulated");
    let gwas_staging = workspace.join("gwas_staging");
    write_simulated_gwas(fixture, &gwas_staging, &gwas_simulated);

    // REPLAY: drive ParquetGwasResultsSource against gwas_simulated/, write
    // meta_replay/.
    let replay_meta_dir = workspace.join("meta_replay");
    let replay_staging = workspace.join("replay_staging");
    let replay_counters = run_replay(&gwas_simulated, &replay_staging, &replay_meta_dir);

    // 1. Counter parity (excludes run_id, durations, status, timestamps -- these
    //    differ by construction).
    assert_eq!(
        inline_counters.n_meta_records,
        replay_counters.n_meta_records
    );
    assert_eq!(
        inline_counters.n_skipped_min_cohorts,
        replay_counters.n_skipped_min_cohorts
    );
    assert_eq!(
        inline_counters.n_dropped_bad_se,
        replay_counters.n_dropped_bad_se
    );
    assert_eq!(
        inline_counters.n_heterogeneity_computed,
        replay_counters.n_heterogeneity_computed
    );
    assert_eq!(
        inline_counters.n_heterogeneity_undefined_low_k,
        replay_counters.n_heterogeneity_undefined_low_k
    );
    assert_eq!(
        inline_counters.n_heterogeneity_undefined_invalid_numeric,
        replay_counters.n_heterogeneity_undefined_invalid_numeric
    );
    assert_eq!(
        inline_counters.n_firth_se_recomputed,
        replay_counters.n_firth_se_recomputed
    );
    assert_eq!(
        inline_counters.n_firth_se_wald_fallback,
        replay_counters.n_firth_se_wald_fallback
    );
    assert_eq!(
        inline_counters.n_firth_se_dropped,
        replay_counters.n_firth_se_dropped
    );
    assert_eq!(
        inline_counters.n_dropped_null_headline,
        replay_counters.n_dropped_null_headline
    );
    assert_eq!(
        inline_counters.n_dropped_regression_type,
        replay_counters.n_dropped_regression_type
    );
    assert_eq!(
        inline_counters.n_allele_mismatch,
        replay_counters.n_allele_mismatch
    );
    assert_eq!(
        inline_counters.n_dropped_no_allele,
        replay_counters.n_dropped_no_allele
    );
    assert!(
        inline_counters.n_meta_records > 0,
        "fixture must produce at least one meta row"
    );

    // 2. Partition shape parity.
    let inline_partitions = collect_partitions(&inline_meta_dir);
    let replay_partitions = collect_partitions(&replay_meta_dir);
    assert_eq!(
        inline_partitions, replay_partitions,
        "partition shape diverged between inline and replay outputs"
    );

    // 3. Row content parity (bit-equal floats).
    for partition_key in &inline_partitions {
        let inline_rows = read_meta_rows(&inline_meta_dir.join(partition_key));
        let replay_rows = read_meta_rows(&replay_meta_dir.join(partition_key));
        assert_meta_rows_bit_equal(partition_key, inline_rows, replay_rows);
    }
    inline_counters
}

// ---- Fixture ------------------------------------------------------------

/// Multi-cohort, multi-chrom, multi-phenotype fixture. Designed to exercise:
///   - variants present in all cohorts
///   - variants present in only a subset of cohorts (min-cohorts gate)
///   - both chromosomes (chrom_complete fires)
///   - multiple phenotypes (per-phenotype flush in inline path; per-(chrom,
///     phenotype) flush in replay path)
fn build_fixture() -> Vec<AssociationResult> {
    let phenotypes = ["pheA", "pheB"];
    let chrom_variants: &[(&str, &[(u32, &str)])] = &[
        (
            "chr21",
            &[(1, "all"), (2, "first_two"), (3, "single"), (4, "all")],
        ),
        (
            "chr22",
            &[
                (10, "all"),
                (11, "all"),
                (12, "first_and_last"),
                (13, "single"),
            ],
        ),
    ];

    let mut rows = Vec::new();
    for (chrom, variants) in chrom_variants {
        for (pos, presence) in *variants {
            let variant_id = format!("{}:{}:A:G", chrom, pos);
            for phenotype in &phenotypes {
                for (cohort_idx, cohort) in COHORTS.iter().enumerate() {
                    let present_in_cohort = match *presence {
                        "all" => true,
                        "first_two" => cohort_idx < 2,
                        "first_and_last" => cohort_idx == 0 || cohort_idx + 1 == COHORTS.len(),
                        "single" => cohort_idx == 0,
                        _ => true,
                    };
                    if !present_in_cohort {
                        continue;
                    }
                    let beta = 0.05 + 0.01 * (cohort_idx as f32) + 0.001 * (*pos as f32);
                    let se = 0.05 + 0.001 * (cohort_idx as f32);
                    rows.push(make_ar(
                        cohort,
                        phenotype,
                        &variant_id,
                        Some(beta),
                        Some(se),
                    ));
                }
            }
        }
    }
    // Stable order so the simulated GWAS Parquet partition layout is
    // deterministic across runs of the test.
    rows.sort_by(|a, b| {
        a.sample_set_id
            .as_ref()
            .cmp(b.sample_set_id.as_ref())
            .then_with(|| {
                a.variant_phenotype_pair
                    .phenotype_id
                    .as_ref()
                    .cmp(b.variant_phenotype_pair.phenotype_id.as_ref())
            })
            .then_with(|| a.chromosome.as_ref().cmp(b.chromosome.as_ref()))
            .then_with(|| a.position.cmp(&b.position))
    });
    rows
}

fn make_ar(
    sample_set: &str,
    phenotype: &str,
    variant_id: &str,
    beta: Option<f32>,
    se: Option<f32>,
) -> AssociationResult {
    make_ar_with_regression(
        sample_set,
        phenotype,
        variant_id,
        beta,
        se,
        RegressionType::ScoreTest,
    )
}

fn make_ar_with_regression(
    sample_set: &str,
    phenotype: &str,
    variant_id: &str,
    beta: Option<f32>,
    se: Option<f32>,
    regression_type: RegressionType,
) -> AssociationResult {
    let chrom = empiroar_core::chromosome::from_variant_id(variant_id)
        .map(|c| c.into_owned())
        .unwrap_or_else(|| "unknown".to_string());
    let position = empiroar_core::variant_id::extract_position(variant_id).unwrap_or(0);
    AssociationResult {
        variant_phenotype_pair: VariantPhenotypePair {
            variant_id: variant_id.to_string(),
            phenotype_id: Arc::from(phenotype),
        },
        sample_set_id: Arc::from(sample_set),
        chromosome: Arc::from(chrom),
        position,
        p_value: 0.5,
        score_p_value: None,
        firth_p_value: None,
        spa_p_value: None,
        fe_p_value: None,
        error_details: None,
        error_kind: None,
        result_status: ResultStatus::Ok,
        score_beta: None,
        firth_beta: None,
        score_odds_ratio: None,
        firth_odds_ratio: None,
        contingency_odds_ratio: None,
        beta,
        standard_error: se,
        chi_square: None,
        score_statistic: None,
        score_variance: None,
        regression_type,
        table: BinaryContingencyTable {
            n_alt_cases: 0,
            n_alt_controls: 0,
            n_ref_cases: 0,
            n_ref_controls: 0,
            n: 1000,
            n_cases: 100,
            n_controls: 900,
            n_alt_alleles: 500,
            n_ref_alleles: 1500,
            min_cell_count: 0,
            n_gt_missing: 0,
        },
        forced_firth: None,
        forced_firth_attempted: None,
        genotype_recoded: None,
        reoriented: false,
        fisher_route: None,
        alleles: fixture_alleles(variant_id),
    }
}

/// ALT the fixture id already names. Not a production parser.
fn fixture_alleles(
    variant_id: &str,
) -> Option<Arc<empiroar_core::variant_alleles::VariantAlleles>> {
    let alt = variant_id.rsplit(':').next().unwrap_or("G");
    let reference = variant_id.split(':').nth(2).unwrap_or("A");
    Some(Arc::new(
        empiroar_core::variant_alleles::VariantAlleles::new(Arc::from(reference), Arc::from(alt)),
    ))
}

// ---- INLINE driver ------------------------------------------------------

fn run_inline(fixture: &[AssociationResult], staging_dir: &Path, final_dir: &Path) -> MetaCounters {
    std::fs::create_dir_all(staging_dir).unwrap();
    std::fs::create_dir_all(final_dir).unwrap();
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let resolver = Arc::new(CohortResolver::new(
        COHORTS.iter().map(|s| s.to_string()).collect(),
    ));
    let sink = MetaSinkBuilder::new(
        staging_dir.to_str().unwrap(),
        "inline-run",
        "inline-run",
        final_dir.to_str().unwrap(),
        storage,
        resolver,
    )
    .method(IVW_FE_METHOD_DESCRIPTOR)
    .min_cohorts(2)
    .min_cohort_mcc(0)
    .cohort_admission(CohortAdmission::OFF)
    .write_mode(WriteMode::Overwrite)
    .build()
    .expect("inline sink build");
    let observer = MetaBlockObserver::start(sink).expect("observer start");

    emit_one_block_per_phenotype(&observer, fixture);
    observer.on_run_complete().unwrap();
    observer
        .outcome()
        .expect("outcome captured at run-complete")
        .counters
}

/// Emit one block per `(chrom, phenotype)` and visit its cohorts in reverse
/// slot order so equal bits depend on the pivot sort, not matching arrival.
fn emit_one_block_per_phenotype(observer: &MetaBlockObserver, fixture: &[AssociationResult]) {
    let mut blocks: BTreeMap<_, BTreeMap<_, Vec<_>>> = BTreeMap::new();
    for row in fixture {
        let key = (
            row.chromosome.as_ref(),
            row.variant_phenotype_pair.phenotype_id.as_ref(),
        );
        blocks
            .entry(key)
            .or_default()
            .entry(row.sample_set_id.as_ref())
            .or_default()
            .push(row.clone());
    }
    let mut last_chrom = None;
    for (block_id, ((chrom, _), cohort_batches)) in blocks.into_iter().enumerate() {
        if last_chrom != Some(chrom) {
            if let Some(prev) = last_chrom.replace(chrom) {
                observer.on_chrom_complete(prev).unwrap();
            }
        }
        for rows in cohort_batches.values().rev() {
            observer.on_results(rows).unwrap();
        }
        observer.on_block_complete(block_id as u64).unwrap();
    }
    if let Some(prev) = last_chrom {
        observer.on_chrom_complete(prev).unwrap();
    }
}

// ---- Simulated GWAS Parquet ---------------------------------------------

fn write_simulated_gwas(fixture: &[AssociationResult], staging_dir: &Path, final_dir: &Path) {
    std::fs::create_dir_all(staging_dir).unwrap();
    std::fs::create_dir_all(final_dir).unwrap();
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    // Declared with `chrom` before `phenotype_id`, unlike production GWAS: the
    // path order is a property of the table, while the in-file schema is the
    // same order-preserving filter either way, so this exercises a non-canonical
    // nesting against the same record type.
    let partition_config = PartitionConfig::new(
        empiroar_parquet::PartitionedSchema::from_logical(
            std::sync::Arc::new(empiroar_gwas::results_repo::gwas_results_schema()),
            &[
                partition_columns::SAMPLE_SET_ID,
                partition_columns::CHROM,
                partition_columns::PHENOTYPE_ID,
            ],
        )
        .unwrap(),
    )
    .unwrap();
    let repo = StagingResultsRepository::<AssociationResult>::new(
        staging_dir.to_str().unwrap(),
        "gwas-sim",
        final_dir.to_str().unwrap(),
        storage,
        partition_config,
        2,
    )
    .expect("simulated GWAS staging repo");
    repo.store_batch(fixture).expect("store_batch");
    repo.finalize().expect("finalize simulated GWAS repo");
}

// ---- REPLAY driver ------------------------------------------------------

fn run_replay(gwas_root: &Path, staging_dir: &Path, final_dir: &Path) -> MetaCounters {
    std::fs::create_dir_all(staging_dir).unwrap();
    std::fs::create_dir_all(final_dir).unwrap();
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let source =
        ParquetGwasResultsSource::discover(gwas_root.to_str().unwrap(), storage.clone(), None)
            .expect("discover replay source");
    let resolver = source.resolver().clone();
    let sink = MetaSinkBuilder::new(
        staging_dir.to_str().unwrap(),
        "replay-run",
        "replay-run",
        final_dir.to_str().unwrap(),
        storage,
        resolver,
    )
    .method(IVW_FE_METHOD_DESCRIPTOR)
    .min_cohorts(2)
    .min_cohort_mcc(0)
    .cohort_admission(CohortAdmission::OFF)
    .write_mode(WriteMode::Overwrite)
    .build()
    .expect("replay sink build");
    let outcome = MetaReplayDriver::new(source, sink).run();
    assert!(
        outcome.error_message.is_none(),
        "replay must succeed; got error: {:?}",
        outcome.error_message
    );
    outcome.counters
}

// ---- Comparison helpers --------------------------------------------------

/// Walk a meta output tree and return the sorted set of partition keys
/// `phenotype_id=*/chrom=*` that contain at least one `*.parquet` file.
fn collect_partitions(root: &Path) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let phen_iter = match std::fs::read_dir(root) {
        Ok(it) => it,
        Err(_) => return out,
    };
    for phen_entry in phen_iter.flatten() {
        let phen_path = phen_entry.path();
        let phen_name = phen_entry.file_name().to_string_lossy().to_string();
        if !phen_name.starts_with("phenotype_id=") {
            continue;
        }
        let chrom_iter = match std::fs::read_dir(&phen_path) {
            Ok(it) => it,
            Err(_) => continue,
        };
        for chrom_entry in chrom_iter.flatten() {
            let chrom_path = chrom_entry.path();
            let chrom_name = chrom_entry.file_name().to_string_lossy().to_string();
            if !chrom_name.starts_with("chrom=") {
                continue;
            }
            let has_parquet = std::fs::read_dir(&chrom_path)
                .map(|it| {
                    it.flatten()
                        .any(|e| e.path().extension().is_some_and(|x| x == "parquet"))
                })
                .unwrap_or(false);
            if has_parquet {
                out.push(format!("{}/{}", phen_name, chrom_name));
            }
        }
    }
    out.sort();
    out
}

/// Extract `(phenotype_id, chrom)` from a `.../phenotype_id=<P>/chrom=<C>` path.
fn partition_values_from_path(dir: &Path) -> (String, String) {
    let mut phenotype_id = None;
    let mut chrom = None;
    for comp in dir.components() {
        let seg = comp.as_os_str().to_string_lossy();
        if let Some(v) = seg.strip_prefix("phenotype_id=") {
            phenotype_id = Some(v.to_string());
        } else if let Some(v) = seg.strip_prefix("chrom=") {
            chrom = Some(v.to_string());
        }
    }
    (
        phenotype_id.unwrap_or_else(|| panic!("no phenotype_id= segment in {:?}", dir)),
        chrom.unwrap_or_else(|| panic!("no chrom= segment in {:?}", dir)),
    )
}

fn read_meta_rows(partition_dir: &Path) -> Vec<MetaResult> {
    let mut rows = Vec::new();
    // Physical part files do not carry the partition columns
    // (`phenotype_id`, `chrom`); reconstruct them from the
    // Hive-style directory path and supply them to the decoder as the values a
    // real Hive reader would inject.
    let (phenotype_id, chrom) = partition_values_from_path(partition_dir);
    let entries: Vec<PathBuf> = std::fs::read_dir(partition_dir)
        .unwrap_or_else(|e| panic!("read_dir {:?}: {}", partition_dir, e))
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "parquet"))
        .collect();
    for path in &entries {
        let file = std::fs::File::open(path).unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .build()
            .unwrap();
        for batch in reader {
            let batch = batch.unwrap();
            decode_meta_batch(&batch, &phenotype_id, &chrom, &mut rows);
        }
    }
    rows.sort_by(|a, b| {
        a.phenotype_id
            .as_ref()
            .cmp(b.phenotype_id.as_ref())
            .then_with(|| a.variant_id.cmp(&b.variant_id))
    });
    rows
}

fn decode_meta_batch(
    batch: &RecordBatch,
    partition_phenotype_id: &str,
    partition_chrom: &str,
    out: &mut Vec<MetaResult>,
) {
    use empiroar_gwas::meta::HeterogeneityStatus;

    let schema = batch.schema();
    let col = |name: &str| -> &arrow::array::ArrayRef {
        let idx = schema
            .index_of(name)
            .unwrap_or_else(|e| panic!("missing column '{}': {}", name, e));
        batch.column(idx)
    };
    let s =
        |name: &str| -> &StringArray { col(name).as_any().downcast_ref::<StringArray>().unwrap() };
    let f32a = |name: &str| -> &Float32Array {
        col(name).as_any().downcast_ref::<Float32Array>().unwrap()
    };
    let f64a = |name: &str| -> &Float64Array {
        col(name).as_any().downcast_ref::<Float64Array>().unwrap()
    };
    let u32a =
        |name: &str| -> &UInt32Array { col(name).as_any().downcast_ref::<UInt32Array>().unwrap() };
    let u16a =
        |name: &str| -> &UInt16Array { col(name).as_any().downcast_ref::<UInt16Array>().unwrap() };
    let boola = |name: &str| -> &BooleanArray {
        col(name).as_any().downcast_ref::<BooleanArray>().unwrap()
    };

    let variant_id = s("genetic_entity_id");
    let position = u32a("position");
    let meta_method = s("meta_method");
    let meta_beta = f32a("meta_beta");
    let meta_se = f32a("meta_se");
    let meta_z = f32a("meta_z");
    let meta_p_value = f64a("meta_p_value");
    let meta_q = f64a("meta_q");
    let meta_i2 = f64a("meta_i2");
    let n_studies = u16a("n_studies");
    let direction = s("direction");
    let cohorts_included = s("cohorts_included");
    let regression_types = s("regression_types");
    let consistent_test_type = boola("consistent_test_type");
    let meta_mcc = u32a("meta_mcc");
    let meta_mac = u32a("meta_mac");
    let n_samples_total = u32a("n_samples_total");
    let n_cases_total = u32a("n_cases_total");
    let n_controls_total = u32a("n_controls_total");
    let n_alt_alleles_total = u32a("n_alt_alleles_total");
    let n_ref_alleles_total = u32a("n_ref_alleles_total");

    for i in 0..batch.num_rows() {
        out.push(MetaResult {
            variant_id: Arc::from(variant_id.value(i)),
            phenotype_id: Arc::from(partition_phenotype_id),
            chrom: Arc::from(partition_chrom),
            position: position.value(i),
            meta_method: resolve_method(meta_method.value(i)),
            meta_beta: meta_beta.value(i),
            meta_se: meta_se.value(i),
            meta_z: meta_z.value(i),
            meta_p_value: meta_p_value.value(i),
            meta_q: meta_q.value(i),
            meta_i2: meta_i2.value(i),
            n_studies: n_studies.value(i),
            heterogeneity_status: HeterogeneityStatus::Computed,
            direction: direction.value(i).to_string(),
            cohorts_included: cohorts_included.value(i).to_string(),
            regression_types: regression_types.value(i).to_string(),
            consistent_test_type: consistent_test_type.value(i),
            meta_mcc: meta_mcc.value(i),
            meta_mac: meta_mac.value(i),
            n_samples_total: n_samples_total.value(i),
            n_cases_total: n_cases_total.value(i),
            n_controls_total: n_controls_total.value(i),
            n_alt_alleles_total: n_alt_alleles_total.value(i),
            n_ref_alleles_total: n_ref_alleles_total.value(i),
        });
    }
}

/// Resolve either method's on-disk label to the static id `MetaResult` holds.
fn resolve_method(s: &str) -> &'static str {
    all_meta_method_descriptors()
        .iter()
        .find(|m| m.method_id == s)
        .map(|m| m.method_id)
        .unwrap_or_else(|| panic!("unknown method id in parquet output: {s}"))
}

fn assert_meta_rows_bit_equal(
    partition_key: &str,
    inline_rows: Vec<MetaResult>,
    replay_rows: Vec<MetaResult>,
) {
    assert_eq!(
        inline_rows.len(),
        replay_rows.len(),
        "row count diverged for partition {}: inline={} replay={}",
        partition_key,
        inline_rows.len(),
        replay_rows.len()
    );
    for (i, (a, b)) in inline_rows.iter().zip(replay_rows.iter()).enumerate() {
        let ctx = format!("partition={} row={}", partition_key, i);
        // Strings + ints exact.
        assert_eq!(a.variant_id, b.variant_id, "variant_id at {}", ctx);
        assert_eq!(
            a.phenotype_id.as_ref(),
            b.phenotype_id.as_ref(),
            "phenotype_id at {}",
            ctx
        );
        assert_eq!(a.chrom.as_ref(), b.chrom.as_ref(), "chrom at {}", ctx);
        assert_eq!(a.position, b.position, "position at {}", ctx);
        assert_eq!(a.meta_method, b.meta_method, "meta_method at {}", ctx);
        assert_eq!(a.n_studies, b.n_studies, "n_studies at {}", ctx);
        assert_eq!(a.direction, b.direction, "direction at {}", ctx);
        assert_eq!(
            a.cohorts_included, b.cohorts_included,
            "cohorts_included at {}",
            ctx
        );
        assert_eq!(
            a.regression_types, b.regression_types,
            "regression_types at {}",
            ctx
        );
        assert_eq!(
            a.consistent_test_type, b.consistent_test_type,
            "consistent_test_type at {}",
            ctx
        );
        assert_eq!(a.meta_mcc, b.meta_mcc, "meta_mcc at {}", ctx);
        assert_eq!(a.meta_mac, b.meta_mac, "meta_mac at {}", ctx);
        assert_eq!(
            a.n_samples_total, b.n_samples_total,
            "n_samples_total at {}",
            ctx
        );
        assert_eq!(a.n_cases_total, b.n_cases_total, "n_cases_total at {}", ctx);
        assert_eq!(
            a.n_controls_total, b.n_controls_total,
            "n_controls_total at {}",
            ctx
        );
        assert_eq!(
            a.n_alt_alleles_total, b.n_alt_alleles_total,
            "n_alt_alleles_total at {}",
            ctx
        );
        assert_eq!(
            a.n_ref_alleles_total, b.n_ref_alleles_total,
            "n_ref_alleles_total at {}",
            ctx
        );
        // Floats bit-equal. The deterministic-pivot sort hands the
        // aggregators the contributions in the same order in both modes, so
        // every pooled value is a pure function of the contribution set;
        // bit-equality across modes is the contract that pins it.
        assert_eq!(
            a.meta_beta.to_bits(),
            b.meta_beta.to_bits(),
            "meta_beta at {}: inline={} replay={}",
            ctx,
            a.meta_beta,
            b.meta_beta
        );
        assert_eq!(
            a.meta_se.to_bits(),
            b.meta_se.to_bits(),
            "meta_se at {}",
            ctx
        );
        assert_eq!(a.meta_z.to_bits(), b.meta_z.to_bits(), "meta_z at {}", ctx);
        assert_eq!(
            a.meta_p_value.to_bits(),
            b.meta_p_value.to_bits(),
            "meta_p_value at {}",
            ctx
        );
        assert_eq!(
            a.meta_q.to_bits(),
            b.meta_q.to_bits(),
            "meta_q at {}: inline={} replay={}",
            ctx,
            a.meta_q,
            b.meta_q
        );
        assert_eq!(
            a.meta_i2.to_bits(),
            b.meta_i2.to_bits(),
            "meta_i2 at {}",
            ctx
        );
    }
}

/// End-to-end regression test for the replay `regression_type` round-trip.
///
/// The GWAS writer serializes `RegressionType::SPA` to the string `"SPA"`
/// (via `RegressionType::label`). Offline replay reads that column back with
/// `parse_regression_type`; before the fix that function had no `"SPA"` arm,
/// so SPA cohorts silently became `RegressionType::None` and the meta output's
/// `regression_types` column read `"None"` — diverging from the inline path
/// (which renders `"SPA"`) for the identical run. This test writes a real
/// SPA-typed GWAS parquet, replays it, and asserts the output preserves `"SPA"`.
#[test]
fn replay_preserves_spa_regression_type() {
    let workspace = tempdir().expect("workspace tempdir");
    let workspace = workspace.path();

    // Two SPA cohorts contributing the same variant so the min-cohorts gate
    // (2) is satisfied and a meta row is emitted.
    let fixture = vec![
        make_ar_with_regression(
            "pop1",
            "pheA",
            "chr21:100:A:G",
            Some(0.10),
            Some(0.05),
            RegressionType::SPA,
        ),
        make_ar_with_regression(
            "pop2",
            "pheA",
            "chr21:100:A:G",
            Some(0.20),
            Some(0.05),
            RegressionType::SPA,
        ),
    ];

    let gwas_simulated = workspace.join("gwas_simulated");
    let gwas_staging = workspace.join("gwas_staging");
    write_simulated_gwas(&fixture, &gwas_staging, &gwas_simulated);

    let replay_meta_dir = workspace.join("meta_replay");
    let replay_staging = workspace.join("replay_staging");
    let counters = run_replay(&gwas_simulated, &replay_staging, &replay_meta_dir);
    assert_eq!(
        counters.n_meta_records, 1,
        "expected one pooled SPA variant"
    );

    let partitions = collect_partitions(&replay_meta_dir);
    assert_eq!(partitions.len(), 1, "one (phenotype, chrom) partition");
    let rows = read_meta_rows(&replay_meta_dir.join(&partitions[0]));
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].regression_types, "SPA",
        "replay must preserve the SPA regression type, not map it to None"
    );
}
