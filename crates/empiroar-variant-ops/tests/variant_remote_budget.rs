//! Composition-root storage-policy acceptance tests for the variant-ops
//! run paths.
//!
//! Every remote storage creation a variant-filter or sample run makes —
//! the output backend (validation and execution), the remote list-file
//! reads, the resource-profile time series, the run-metrics metadata
//! write — take no `runtime.storage_workers` budget. Remote paths consume the
//! policy a composition root accepted (`configure_storage_policy`), and no variant-ops code selects
//! or installs a policy. The variant-QC entry point opens its `RunSession`
//! on the output root before any work, so its first remote creation is
//! the run session's own output backend — consumed through the same
//! accepted policy. This binary is its own integration-test process (the
//! same isolation rule the storage lifecycle suites apply) and runs one
//! serial test against the real process-global owner:
//!
//! - **local setup-free** — a full local variant-filter run succeeds with
//!   *nothing* accepted and no runtime constructed, with no budget
//!   argument to pass and no dummy value to invent;
//! - **unconfigured remote paths fail before side effects** — the output
//!   backend, the include-samples and variant-list reads, the run-metrics
//!   metadata write, and the variant-QC run session's output backend all
//!   fail with the named `PolicyNotAccepted` diagnosis (naming the
//!   composition-root remedy) rather than the empty-bucket store error,
//!   proving the refusal happens before any store/client construction,
//!   and leave the owner `Unconfigured`;
//! - a **remote resource-profile time series** behind an otherwise local
//!   run stays best-effort under the unconfigured owner (the run
//!   succeeds, the owner accepts nothing), with a fixture sized to
//!   outlive the profiler's sampling warm-up so the time-series path is
//!   actually reached;
//! - after this test's own composition root **accepts a policy**, the
//!   same remote sites proceed past the owner and die on the named
//!   empty-bucket store error, with the runtime built lazily from the
//!   accepted policy (`RuntimeAvailable`) — never a conflict, because a
//!   variant-ops run makes no policy request at all.
//!
//! Every remote step uses an empty-bucket `gs:///` URI: the owner check
//! precedes store construction, and the empty bucket fails construction
//! with a named error before any request is issued, so the whole test is
//! hermetic (no credentials, no network).

use std::error::Error;
use std::path::PathBuf;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_settings::{Source, Sourced};
use empiroar_storage::{
    configure_storage_policy, storage_runtime_state, StorageRuntimeState, StorageWorkers, WriteMode,
};

use empiroar_variant_ops::run::{
    execute_variant_filter, execute_variant_qc_analysis, SampleSetConfig, VariantQcConfig,
};
use empiroar_variant_ops::variant_filter::{
    write_filtered_metadata_run_metrics, VariantFilterConfig,
};

/// A remote root that fails store construction with a named error after
/// the owner has accepted a policy: an empty `gs` bucket.
const REMOTE_ROOT: &str = "gs:///missing-bucket/root";

const N_SAMPLES: usize = 20;

fn sample_id(i: usize) -> String {
    format!("S{i:02}")
}

fn make_variant(variant_id: &str, n_samples: usize, seed: u32) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(variant_id.to_string());
    for i in 0..n_samples {
        // Nonlinear in sample index so genotypes are not collinear with the
        // variant order.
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

/// A tiny-but-sized roar dataset under one temp root: two chromosomes, and
/// enough variants that the filter run reliably outlives the
/// resource-profiler's initial sampling warm-up (~200 ms) — the time-series
/// step must be actually reached, and a too-fast run collects no samples.
struct Fixture {
    root: PathBuf,
    genetic: String,
}

impl Fixture {
    fn build(tag: &str) -> Result<Self, Box<dyn Error>> {
        let root = std::env::temp_dir().join(format!(
            "empiroar-variant-ops-policy-{}-{}",
            tag,
            std::process::id()
        ));
        std::fs::create_dir_all(&root)?;
        let genetic = root.join("geno");
        let sample_ids: Vec<String> = (0..N_SAMPLES).map(sample_id).collect();
        let mut genotypes = Vec::new();
        for chrom in [1u32, 2] {
            for v in 0..25_000u32 {
                let id = format!("chr{chrom}:{}:A:T", 1000 + v);
                genotypes.push(make_variant(&id, N_SAMPLES, chrom * 100 + v));
            }
        }
        ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
            .output_path(genetic.to_str().expect("utf8 genotype path"))
            .description("variant-ops storage-policy fixture")
            .build()?;
        Ok(Fixture {
            root,
            genetic: genetic.to_string_lossy().into_owned(),
        })
    }
}

/// A budget request shaped like the resolver's `runtime.storage_workers`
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

/// A structurally complete filter config with the caller's paths and
/// thread count. There is no storage-budget argument to pass: the config
/// describes the filter, and remote I/O consumes the policy the
/// composition root accepted.
fn filter_config(fixture: &Fixture, output: &str, num_threads: usize) -> VariantFilterConfig {
    VariantFilterConfig {
        input_path: fixture.genetic.clone(),
        output_path: output.to_string(),
        include_samples_file: None,
        exclude_samples_file: None,
        variant_list_file: None,
        regions: Vec::new(),
        min_mac: None,
        max_mac: None,
        min_maf: None,
        max_maf: None,
        max_missingness: None,
        min_hwe_pvalue: None,
        qc_samples_file: None,
        num_threads,
        description: "variant-ops storage-policy fixture".to_string(),
        rows_per_batch: 1000,
        batches_per_file: 10,
        genotype_compression: Default::default(),
        write_mode: WriteMode::Overwrite,
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 0.1,
        resource_profile_output_timeseries: None,
        variant_ids: None,
        sample_provenance: None,
    }
}

/// A structurally complete variant-QC config over the fixture dataset.
fn qc_config(fixture: &Fixture, output: &str) -> VariantQcConfig {
    VariantQcConfig {
        genetic_data_path: fixture.genetic.clone(),
        output_path: output.to_string(),
        num_threads: 4,
        hwe_enabled: false,
        batch_size: 1000,
        sample_sets: vec![SampleSetConfig {
            name: "all_samples".to_string(),
            sample_file: None,
            sample_indices: None,
            all_samples: true,
        }],
        include_sample_ids: false,
        include_missing_sample_ids: false,
        include_ref_sample_ids: false,
        variant_list_file: None,
        regions: Vec::new(),
        chromosomes: Vec::new(),
        write_mode: WriteMode::Overwrite,
        annotations: RunAnnotations::default(),
    }
}

#[test]
fn variant_ops_remote_paths_consume_the_accepted_policy() {
    let fixture = Fixture::build("main").expect("fixture dataset");
    let selected = settings_budget(
        5,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );

    // ------------------------------------------------------------------
    // Local setup-free: a full local variant-filter run succeeds with
    // nothing accepted and no runtime constructed. There is no budget
    // argument to pass and no dummy value an ordinary local caller needs.
    // ------------------------------------------------------------------
    let local_output = fixture.root.join("out_local");
    let config = filter_config(&fixture, local_output.to_str().expect("utf8"), 8);
    execute_variant_filter(config).expect("the local fixture run must succeed");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "a local-only variant-filter run must leave the owner unconfigured"
    );

    // ------------------------------------------------------------------
    // A remote resource-profile time series behind an otherwise local run:
    // the write is best-effort, so the run still succeeds, and with
    // nothing accepted the owner stays Unconfigured — the time-series
    // backend creation is refused before it could accept or install
    // anything. The fixture is sized so the profiler collects samples and
    // the time-series path is actually reached.
    // ------------------------------------------------------------------
    let local_output = fixture.root.join("out_local_remote_ts");
    let mut config = filter_config(&fixture, local_output.to_str().expect("utf8"), 8);
    config.resource_profile_enabled = true;
    config.resource_profile_interval_seconds = 0.1;
    config.resource_profile_output_timeseries =
        Some("gs:///missing-bucket/timeseries.parquet".to_string());
    execute_variant_filter(config)
        .expect("the local run succeeds; the failed time-series write is best-effort");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "the refused remote time-series write must leave the owner unconfigured"
    );

    // ------------------------------------------------------------------
    // Unconfigured remote paths: every site fails with the named
    // PolicyNotAccepted diagnosis — naming the composition-root remedy —
    // before any store is constructed (the empty-bucket store error must
    // not surface), and installs nothing.
    // ------------------------------------------------------------------
    // The output backend (execution; the validation backend shares the same
    // path and runs after it). The input path is irrelevant: the output
    // backend is created before the input dataset is opened.
    let config = filter_config(&fixture, REMOTE_ROOT, 8);
    let error = execute_variant_filter(config)
        .expect_err("an unconfigured remote output must fail before the run");
    assert_policy_not_accepted(&*error, "the variant-filter output backend");

    // The include-samples file read: a remote list file behind an
    // otherwise local run, refused at the read (before any filter work).
    let local_output = fixture.root.join("out_remote_include");
    let mut config = filter_config(&fixture, local_output.to_str().expect("utf8"), 8);
    config.include_samples_file = Some("gs:///missing-bucket/samples.txt".to_string());
    let error = execute_variant_filter(config)
        .expect_err("an unconfigured remote include-samples read must fail at the read");
    assert_policy_not_accepted(&*error, "the include-samples file read");

    // The variant-list file read, same shape.
    let local_output = fixture.root.join("out_remote_list");
    let mut config = filter_config(&fixture, local_output.to_str().expect("utf8"), 8);
    config.variant_list_file = Some("gs:///missing-bucket/variants.txt".to_string());
    let error = execute_variant_filter(config)
        .expect_err("an unconfigured remote variant-list read must fail at the read");
    assert_policy_not_accepted(&*error, "the variant-list file read");

    // The run-metrics metadata write: a public path of its own, called with
    // a remote output root.
    let error = write_filtered_metadata_run_metrics(REMOTE_ROOT, 1.0, None)
        .expect_err("an unconfigured remote metadata write must fail before the write");
    assert_policy_not_accepted(&*error, "the run-metrics metadata write");

    // The variant-QC run session's output backend:
    // `execute_variant_qc_analysis` opens its `RunSession` on the remote
    // output root before any work, so the refusal surfaces at the
    // session's own backend creation — through the same accepted-policy
    // consumption. The per-site QC results backend sits behind the session
    // and is never reached in this shape, so what this case pins is the
    // session boundary's consumption, not the per-site's.
    let error = execute_variant_qc_analysis(qc_config(&fixture, REMOTE_ROOT))
        .expect_err("an unconfigured QC output must fail at the run session's backend");
    assert_policy_not_accepted(&*error, "the variant-QC run-session output backend");

    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "the refused remote variant-ops sites must leave the owner unconfigured"
    );

    // ------------------------------------------------------------------
    // Composition-root acceptance: this test is the process's composition
    // root, so it accepts the selected policy once — creating no runtime
    // by itself — and the same remote sites then proceed past the owner
    // and die on the named empty-bucket store error, with the runtime
    // built lazily from the accepted policy. No variant-ops call can
    // conflict any more: it makes no policy request at all.
    // ------------------------------------------------------------------
    configure_storage_policy(&selected).expect("the composition root accepts the policy");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(selected.clone()),
        "acceptance alone must not construct the runtime"
    );

    // The output backend under the accepted policy.
    let config = filter_config(&fixture, REMOTE_ROOT, 8);
    let error = execute_variant_filter(config)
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

    // The run-metrics metadata write under the same accepted policy.
    let error = write_filtered_metadata_run_metrics(REMOTE_ROOT, 1.0, None)
        .expect_err("under the accepted policy the metadata write fails at store construction");
    let message = error.to_string();
    assert!(
        message.contains("Missing bucket"),
        "the configured metadata write proceeds to the named empty-bucket \
          store error: {message}"
    );

    // The variant-QC run session's output backend under the same accepted
    // policy: the session open proceeds past the owner to the named store
    // error.
    let error = execute_variant_qc_analysis(qc_config(&fixture, REMOTE_ROOT))
        .expect_err("under the accepted policy the QC session fails at store construction");
    let message = error.to_string();
    assert!(
        message.contains("Missing bucket"),
        "the configured QC session proceeds to the named empty-bucket \
          store error: {message}"
    );

    // The accepted record and its provenance survived every consumed run.
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected),
        "the accepted record keeps the composition root's policy and provenance"
    );
}
