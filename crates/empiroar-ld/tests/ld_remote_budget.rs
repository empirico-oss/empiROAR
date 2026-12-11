//! Composition-root storage-policy acceptance tests for the LD engines.
//!
//! The LD configs and helpers take no `runtime.storage_workers` budget. Every
//! remote storage creation — the ld-clump sumstats discovery backend, the
//! ld-clump / ld-prune / window-LD output backends, and the remote dataset
//! open behind the `calculate_ld_from_parquet` convenience wrapper —
//! consumes the policy a composition root accepted
//! (`configure_storage_policy`), and no LD code selects or installs a
//! policy. This binary is its own integration-test process (the same
//! isolation rule the storage lifecycle suites apply) and runs one serial
//! test against the real process-global owner:
//!
//! - **local setup-free** — full local clump, prune, and window-LD runs
//!   succeed with *nothing* accepted and no runtime constructed, with no
//!   budget argument to pass and no dummy value to invent;
//! - **unconfigured remote paths fail before side effects** — the clump
//!   discovery backend, the clump / prune / window-LD output backends,
//!   and the remote dataset open all fail with the named
//!   `PolicyNotAccepted` diagnosis (naming the composition-root remedy)
//!   rather than the empty-bucket store error, proving the refusal
//!   happens before any store/client construction, and each leaves the
//!   owner `Unconfigured`;
//! - after this test's own composition root **accepts a policy**, the same
//!   remote sites proceed past the owner and die on the named
//!   empty-bucket store error, with the runtime built lazily from the
//!   accepted policy (`RuntimeAvailable`) — never a conflict, because an
//!   LD run makes no policy request at all;
//! - a **differing later acceptance** at the root is refused with the
//!   typed conflict naming both counts and both source labels, and the
//!   first accepted record survives it.
//!
//! Every remote step uses an empty-bucket `gs:///` URI: the owner check
//! precedes store construction, and the empty bucket fails construction
//! with a named error before any request is issued, so the whole test is
//! hermetic (no credentials, no network).

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use arrow::array::{Float64Array, StringArray, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_writer::ArrowWriter;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_ld::ld_clump::{
    run_ld_clump, ClumpConfig, ClumpMode, ClumpOutputLayout, DelimitedTextPValueSource,
    ParquetColumns, ParquetPValueSource,
};
use empiroar_ld::ld_prune::{run_ld_prune, LdPruneConfig, LdPruneSampleSet, PruneMode};
use empiroar_ld::parquet_ld::{calculate_ld_from_parquet, LDConfig, LdMetrics};
use empiroar_settings::Source;
use empiroar_storage::{configure_storage_policy, storage_runtime_state, StorageRuntimeState};

/// A remote root that fails store construction with a named error after
/// the owner has accepted a policy: an empty `gs` bucket.
const REMOTE_ROOT: &str = "gs:///missing-bucket/root";

const TOTAL_SAMPLES: u32 = 120;

/// A policy request shaped like the resolver's `runtime.storage_workers`
/// output, so the accepted record this test's composition root installs
/// is exactly what an entry point would accept.
fn settings_policy(count: u32, source: Source) -> empiroar_storage::StorageWorkers {
    empiroar_storage::StorageWorkers::from_settings(&empiroar_settings::Sourced::new(count, source))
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

/// The owner must still be `Unconfigured`: nothing the failed step did
/// may accept a policy or build a runtime.
fn assert_owner_unconfigured(site: &str) {
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "{site} must leave the owner unconfigured"
    );
}

// ---------------------------------------------------------------------------
// Fixture: a small local roar dataset with two LD blocks, plus a local
// delimited association file and a local partitioned association parquet
// rooted on the same variant ids.
// ---------------------------------------------------------------------------

fn genotype(id: &str, alt_homs: &[u32]) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(id.to_string());
    for &a in alt_homs {
        g.encoded_homs.add(a);
    }
    g
}

/// Build the roar fixture: two carrier blocks plus an isolated variant, all on
/// one chromosome, with p-values chosen so a p2 of 1e-2 keeps a working set.
fn build_dataset(tag: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::Builder::new()
        .prefix(&format!("ld-remote-budget-{}", tag))
        .tempdir()
        .expect("fixture tempdir");
    let block1: Vec<u32> = (0..80).collect();
    let block2: Vec<u32> = (40..120).collect();
    let variants = [
        genotype("chr21:100000:A:T", &block1),
        genotype("chr21:100100:A:T", &block1),
        genotype("chr21:100200:A:T", &block1),
        genotype("chr21:100300:A:T", &block2),
        genotype("chr21:100400:A:T", &block2),
    ];
    let sample_ids: Vec<String> = (0..TOTAL_SAMPLES).map(|i| format!("s{i}")).collect();
    let dataset_path = dir.path().join("dataset.roar");
    ParquetGenotypeRepository::build_dataset(&variants, sample_ids)
        .output_path(dataset_path.to_str().expect("fixture path is UTF-8"))
        .description("ld remote-budget fixture")
        .rows_per_batch(4)
        .batches_per_file(2)
        .threads(1)
        .build()
        .expect("fixture dataset builds");
    (dir, dataset_path)
}

/// Write a PLINK-style `SNP P` association table beside the dataset.
fn write_delimited_assoc(dir: &Path) -> PathBuf {
    let path = dir.join("assoc.tsv");
    let mut f = File::create(&path).expect("assoc file");
    writeln!(f, "SNP\tP").expect("assoc header");
    for (id, p) in [
        ("chr21:100000:A:T", 1e-9),
        ("chr21:100100:A:T", 1e-5),
        ("chr21:100200:A:T", 2e-3),
        ("chr21:100300:A:T", 1e-8),
        ("chr21:100400:A:T", 5e-4),
    ] {
        writeln!(f, "{id}\t{p}").expect("assoc row");
    }
    drop(f);
    path
}

/// Write a one-partition association parquet the
/// [`ParquetPValueSource`] can discover, with the column mapping the
/// discovery steps use.
fn write_assoc_parquet(root: &Path) {
    let dir = root.join("phenotype_id=phenoA").join("chrom=chr21");
    fs::create_dir_all(&dir).expect("assoc partition dir");
    let schema = Schema::new(vec![
        Field::new("snp", DataType::Utf8, false),
        Field::new("contig", DataType::Utf8, false),
        Field::new("bp", DataType::UInt32, false),
        Field::new("pval", DataType::Float64, false),
    ]);
    let rows: [(&str, u32, f64); 5] = [
        ("chr21:100000:A:T", 100_000, 1e-9),
        ("chr21:100100:A:T", 100_100, 1e-5),
        ("chr21:100200:A:T", 100_200, 2e-3),
        ("chr21:100300:A:T", 100_300, 1e-8),
        ("chr21:100400:A:T", 100_400, 5e-4),
    ];
    let batch = RecordBatch::try_new(
        schema.clone().into(),
        vec![
            std::sync::Arc::new(StringArray::from(
                rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            )),
            std::sync::Arc::new(StringArray::from(
                rows.iter().map(|_| "chr21").collect::<Vec<_>>(),
            )),
            std::sync::Arc::new(UInt32Array::from(
                rows.iter().map(|r| r.1).collect::<Vec<_>>(),
            )),
            std::sync::Arc::new(Float64Array::from(
                rows.iter().map(|r| r.2).collect::<Vec<_>>(),
            )),
        ],
    )
    .expect("assoc batch");
    let file = File::create(dir.join("data.parquet")).expect("assoc parquet");
    let mut w = ArrowWriter::try_new(file, schema.into(), None).expect("assoc writer");
    w.write(&batch).expect("assoc write");
    w.finish().expect("assoc finish");
}

/// The column mapping shared by every parquet discovery step.
fn assoc_columns() -> ParquetColumns {
    ParquetColumns {
        variant_id_field: Some("snp".to_string()),
        p_field: "pval".to_string(),
        chrom_field: "contig".to_string(),
        pos_field: "bp".to_string(),
        ..Default::default()
    }
}

fn clump_config(dataset: &Path, output_dir: PathBuf) -> ClumpConfig {
    ClumpConfig {
        genetic_data_path: dataset.to_string_lossy().into_owned(),
        output_dir,
        p1: 1e-4,
        p2: 1e-2,
        r2_threshold: 0.5,
        clump_kb: 250,
        clump_mode: ClumpMode::Parallel,
        r2_bound_skip: empiroar_ld::R2BoundSkip::Exact,
        target_chromosomes: vec![],
        output_layout: ClumpOutputLayout::Flat,
        sample_sets: vec![],
        default_sample_ids: None,
        variant_qc: SampleSetVariantQcConfig::default(),
        write_mode: empiroar_storage::WriteMode::Overwrite,
    }
}

fn prune_config(dataset: &Path, output_dir: PathBuf) -> LdPruneConfig {
    LdPruneConfig {
        genetic_data_path: dataset.to_string_lossy().into_owned(),
        output_dir,
        r2_threshold: 0.1,
        window_kb: 1000,
        window_variants: 1024,
        prune_mode: PruneMode::Greedy,
        prune_batch_size: 0,
        prune_prefetch_depth: 0,
        prune_decode_width: 0,
        prune_tile_blocks: 0,
        prune_tile_halo_blocks: 0,
        prune_wave_blocks: 0,
        debug_decisions_path: None,
        target_chromosomes: vec![],
        variant_list_allowlist: None,
        sample_sets: vec![LdPruneSampleSet {
            sample_set_id: "all_samples".to_string(),
            sample_ids: None,
            variant_qc: SampleSetVariantQcConfig::default(),
        }],
        dense_fast_path: Default::default(),
        pack_mode: Default::default(),
        r2_bound_skip: empiroar_ld::R2BoundSkip::Exact,
        write_mode: empiroar_storage::WriteMode::Overwrite,
    }
}

fn window_ld_config(num_threads: usize) -> LDConfig {
    LDConfig {
        window_kb: 1000,
        ld_window: 100,
        window_r2: Some(0.0),
        metrics: LdMetrics::R2,
        num_threads,
        variant_qc: SampleSetVariantQcConfig::default(),
        r2_bound_skip: empiroar_ld::R2BoundSkip::Exact,
        ..LDConfig::default()
    }
}

#[test]
fn ld_remote_paths_consume_the_accepted_policy() {
    let (dir, dataset) = build_dataset("main");
    let assoc = write_delimited_assoc(dir.path());
    let assoc_root = dir.path().join("assoc_parquet");
    write_assoc_parquet(&assoc_root);

    let selected = settings_policy(
        5,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );
    // Deliberately different from the storage policy: the analysis thread
    // count must never size remote I/O, and this value makes any such
    // forwarder observable as a mismatch rather than a coincidence.
    let thread_count = 8;

    // ------------------------------------------------------------------
    // Local setup-free: full local clump, prune, and window-LD runs
    // succeed with nothing accepted and no runtime constructed. There is
    // no budget argument to pass — a local run cannot consult a policy
    // it was never handed.
    // ------------------------------------------------------------------
    let source = DelimitedTextPValueSource::new(
        assoc.to_str().expect("assoc path is UTF-8"),
        1e-2,
        "all_samples".to_string(),
        "phenoA".to_string(),
        Default::default(),
    );
    let repo = ParquetGenotypeRepository::new(&dataset).expect("fixture repo opens");
    let total = repo.metadata.total_sample_count as u32;
    run_ld_clump(
        &repo,
        total,
        &source,
        &clump_config(&dataset, dir.path().join("clump_local")),
    )
    .expect("the local clump run must succeed");
    assert_owner_unconfigured("the local ld-clump run");

    run_ld_prune(
        &repo,
        total,
        &prune_config(&dataset, dir.path().join("prune_local")),
    )
    .expect("the local prune run must succeed");
    assert_owner_unconfigured("the local ld-prune run");

    let ld_out = dir.path().join("ld_local.parquet");
    calculate_ld_from_parquet(&dataset, window_ld_config(thread_count), &ld_out)
        .expect("the local window-LD run must succeed");
    assert_owner_unconfigured("the local window-LD run");

    // ------------------------------------------------------------------
    // Unconfigured remote paths: every site fails with the named
    // PolicyNotAccepted diagnosis — naming the composition-root remedy —
    // before any store is constructed (the empty-bucket store error must
    // not surface), and accepts nothing.
    // ------------------------------------------------------------------
    // The clump discovery backend: a remote `--parquet-results` root
    // consumed at the source's own backend creation.
    let error = ParquetPValueSource::new(
        REMOTE_ROOT,
        1e-2,
        assoc_columns(),
        "all_samples".to_string(),
        "default_pheno".to_string(),
        None,
        None,
        None,
    )
    .err()
    .expect("an unconfigured remote discovery must fail before the store is built");
    assert_policy_not_accepted(&*error, "the ld-clump discovery backend");

    // The clump output backend: `open_clump_output_storage` runs before the
    // unit discovery, so a local delimited source keeps every other step
    // local and the refusal happens at the output creation.
    let error = run_ld_clump(
        &repo,
        total,
        &source,
        &clump_config(&dataset, PathBuf::from(REMOTE_ROOT)),
    )
    .expect_err("an unconfigured remote clump output must fail before the run");
    assert_policy_not_accepted(&*error, "the ld-clump output backend");

    // The prune output backend: `open_output_storage` runs before any
    // decoding, so the refusal happens before work starts.
    let error = run_ld_prune(
        &repo,
        total,
        &prune_config(&dataset, PathBuf::from(REMOTE_ROOT)),
    )
    .expect_err("an unconfigured remote prune output must fail before the run");
    assert_policy_not_accepted(&*error, "the ld-prune output backend");

    // The window-LD output backend: `calculate_ld_from_parquet` opens the
    // local repository first and then creates the output backend.
    let error = calculate_ld_from_parquet(
        &dataset,
        window_ld_config(thread_count),
        &PathBuf::from(format!("{REMOTE_ROOT}/ld.parquet")),
    )
    .expect_err("an unconfigured remote window-LD output must fail at the backend creation");
    assert_policy_not_accepted(&error, "the window-LD output backend");

    // The remote dataset open behind the window-LD convenience wrapper: a
    // remote input with a local output is refused at the repository open.
    let error = calculate_ld_from_parquet(
        Path::new(&format!("{REMOTE_ROOT}/dataset.roar")),
        window_ld_config(thread_count),
        &dir.path().join("ld_remote_input.parquet"),
    )
    .expect_err("an unconfigured remote dataset open must fail at the repository open");
    assert_policy_not_accepted(&error, "the window-LD remote dataset open");

    assert_owner_unconfigured("the refused remote LD sites");

    // ------------------------------------------------------------------
    // Composition-root acceptance: this test is the process's composition
    // root, so it accepts the selected policy once — creating no runtime
    // by itself — and the same remote sites then proceed past the owner
    // and die on the named empty-bucket store error, with the runtime
    // built lazily from the accepted policy. No LD call can conflict any
    // more: it makes no policy request at all.
    // ------------------------------------------------------------------
    configure_storage_policy(&selected).expect("the composition root accepts the policy");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(selected.clone()),
        "acceptance alone must not construct the runtime"
    );

    // The discovery backend under the accepted policy: proceeds to the
    // named empty-bucket store error.
    let error = ParquetPValueSource::new(
        REMOTE_ROOT,
        1e-2,
        assoc_columns(),
        "all_samples".to_string(),
        "default_pheno".to_string(),
        None,
        None,
        None,
    )
    .err()
    .expect("under the accepted policy the empty bucket fails store construction");
    let message = error.to_string();
    assert!(
        message.contains("Missing bucket"),
        "under the accepted policy the remote discovery proceeds to the named \
          empty-bucket store error: {message}"
    );
    assert!(
        !message.contains("storage policy not accepted"),
        "a configured remote discovery is not a policy refusal: {message}"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected.clone()),
        "the first remote acquisition builds the runtime from the accepted policy"
    );

    // The clump output backend under the same accepted policy: proceeds to
    // the same named store error, never a conflict.
    let error = run_ld_clump(
        &repo,
        total,
        &source,
        &clump_config(&dataset, PathBuf::from(REMOTE_ROOT)),
    )
    .expect_err("under the accepted policy the empty bucket fails the clump output");
    let message = error.to_string();
    assert!(
        message.contains("Missing bucket"),
        "the configured clump output proceeds to the named empty-bucket \
          store error: {message}"
    );
    assert!(
        !message.contains("storage runtime conflict"),
        "an LD run makes no policy request, so it can never conflict: {message}"
    );

    // The prune output backend under the same accepted policy.
    let error = run_ld_prune(
        &repo,
        total,
        &prune_config(&dataset, PathBuf::from(REMOTE_ROOT)),
    )
    .expect_err("under the accepted policy the empty bucket fails the prune output");
    assert!(
        error.to_string().contains("Missing bucket"),
        "the configured prune output proceeds to the named empty-bucket \
          store error: {error}"
    );

    // The window-LD output backend under the same accepted policy.
    let error = calculate_ld_from_parquet(
        &dataset,
        window_ld_config(thread_count),
        &PathBuf::from(format!("{REMOTE_ROOT}/ld.parquet")),
    )
    .expect_err("under the accepted policy the empty bucket fails the window-LD output");
    assert!(
        error.to_string().contains("Missing bucket"),
        "the configured window-LD output proceeds to the named empty-bucket \
          store error: {error}"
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
    let differing = settings_policy(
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
