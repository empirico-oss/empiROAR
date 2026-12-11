//! Composition-root storage-policy acceptance tests for the pairwise-MR
//! stage.
//!
//! The MR run config carries no storage budget. Remote storage creation
//! (the run session's output backend, the sink's write-mode preflight, and
//! the two output-table backends) consumes the policy a composition root
//! accepted (`configure_storage_policy`), and no MR code selects or
//! installs a policy. This binary is its own integration-test process (the same
//! isolation rule the storage lifecycle suites apply) and runs one serial
//! test against the real process-global owner:
//!
//! - **local setup-free** — a full local run over fake sources and a real
//!   filesystem succeeds with *nothing* accepted and no runtime
//!   constructed (the sink's table backends, the compaction fan-out, and
//!   the metadata sidecar writer are all local), with no budget argument
//!   to pass and no dummy value to invent;
//! - the **unconfigured remote output root** fails with the named
//!   `PolicyNotAccepted` diagnosis (naming the composition-root remedy)
//!   at the run session's backend creation — before the sink's preflight,
//!   before any repository is constructed, and before a single source is
//!   read — and leaves the owner `Unconfigured`;
//! - after this test's own composition root **accepts a policy**, the
//!   same remote root proceeds past the owner and dies on the named
//!   empty-bucket store error, with the runtime built lazily from the
//!   accepted policy (`RuntimeAvailable`) — never a conflict, because an
//!   MR run makes no policy request of its own (the sink's preflight and
//!   table backends consume the same accepted policy under the same root,
//!   behind the session's backend);
//! - a **differing later acceptance** at the root is refused with the
//!   typed conflict naming both counts and both source labels, and the
//!   first accepted record survives it.
//!
//! The metadata sidecar writer's consumption of the same accepted policy
//! is additionally pinned by the in-crate test in `runner/metadata.rs`
//! (its input struct names a summary type the crate does not re-export,
//! so an integration binary cannot construct it — the same crate-internal
//! allowance the pheno metadata writers use).
//!
//! Every remote step uses an empty-bucket `gs:///` URI: the owner check
//! precedes store construction, and the empty bucket fails construction
//! with a named error before any request is issued, so the whole test is
//! hermetic (no credentials, no network).

use std::sync::Arc;

use empiroar_causal_inference::runner::{
    run_pairwise_mr, CausalRunConfig, PairwiseMrConfig, PairwiseMrInputs,
};
use empiroar_causal_inference::{AlleleHarmonizer, CausalError, IdentityLdSource, SelectorChain};
use empiroar_settings::Source;
use empiroar_storage::{configure_storage_policy, storage_runtime_state, StorageRuntimeState};
use empiroar_sumstats::{
    Allele, AllelePair, SumstatError, SumstatRow, SumstatSource, TestType, VariantFilter,
    VariantPValue,
};

/// A remote root that fails store construction with a named error after
/// the owner has accepted a policy: an empty `gs` bucket.
const REMOTE_ROOT: &str = "gs:///missing-bucket/out";

/// A budget request shaped like the resolver's `runtime.storage_workers`
/// output, so the composition-root acceptance is exactly what an entry
/// funnel would accept.
fn settings_budget(count: u32, source: Source) -> empiroar_storage::StorageWorkers {
    empiroar_storage::StorageWorkers::from_settings(&empiroar_settings::Sourced::new(count, source))
}

/// One weightable instrument row: `beta`/`se` pair a p1 of 5e-8 admits, so
/// the discovery scan finds it and the IVW fit has real work.
fn row(variant_id: &str, position: u32, beta: f64) -> SumstatRow {
    SumstatRow {
        variant_id: Arc::from(variant_id),
        chrom: Arc::from("1"),
        position,
        alleles: AllelePair::new(Allele::new("A"), Allele::new("G")),
        beta,
        se: 0.02,
        p_value: 1e-12,
        eaf: Some(0.3),
        n_samples: 10_000,
        n_cases: None,
        n_controls: None,
        test_type: TestType::LinearRegression,
        effect_orientation: Default::default(),
    }
}

/// A minimal real source: the two-trait panel every step below runs over.
/// The rows are real so the *local* run completes and writes its tables;
/// the remote steps never read them (the run session's backend creation
/// runs before `load_inputs`).
struct PanelSource {
    trait_id: &'static str,
    rows: Vec<SumstatRow>,
}

impl SumstatSource for PanelSource {
    fn trait_id(&self) -> &str {
        self.trait_id
    }

    fn load(&self, filter: &VariantFilter) -> Result<Vec<SumstatRow>, SumstatError> {
        Ok(self
            .rows
            .iter()
            .filter(|row| filter.admits(&row.variant_id, &row.chrom, row.position, row.p_value))
            .cloned()
            .collect())
    }

    fn scan(&self, filter: &VariantFilter) -> Result<Vec<VariantPValue>, SumstatError> {
        Ok(self
            .rows
            .iter()
            .filter(|row| filter.admits(&row.variant_id, &row.chrom, row.position, row.p_value))
            .map(|row| VariantPValue {
                variant_id: row.variant_id.clone(),
                chrom: row.chrom.clone(),
                position: row.position,
                p_value: row.p_value,
                effect_size: None,
            })
            .collect())
    }
}

fn panel() -> Vec<Arc<dyn SumstatSource>> {
    let rows = vec![
        row("1:100:A:G", 100, 0.10),
        row("1:200:A:G", 200, -0.05),
        row("1:300:A:G", 300, 0.20),
    ];
    vec![
        Arc::new(PanelSource {
            trait_id: "exposure",
            rows: rows.clone(),
        }),
        Arc::new(PanelSource {
            trait_id: "outcome",
            rows,
        }),
    ]
}

/// Run the stage over the panel under one run config. The config carries
/// no storage budget: remote roots consume the policy a composition root
/// accepted.
fn run_mr(run: &CausalRunConfig, sources: &[Arc<dyn SumstatSource>]) -> Result<(), String> {
    let config = PairwiseMrConfig {
        methods: vec!["ivw_fe".to_string()],
        ..PairwiseMrConfig::default()
    };
    let harmonizer = AlleleHarmonizer::default();
    let ld = IdentityLdSource;
    let selectors = SelectorChain::keep_all();
    let inputs = PairwiseMrInputs {
        sources,
        ld: &ld,
        harmonizer: &harmonizer,
        selectors: &selectors,
        pair_selector: None,
        trait_correlation: None,
        instrument_allowlist: None,
    };
    run_pairwise_mr(run, &config, || Ok::<_, CausalError>(inputs))
        .map(|_| ())
        .map_err(|e| e.to_string())
}

fn run_config(
    output_path: String,
    staging_dir: Option<String>,
    num_threads: usize,
) -> CausalRunConfig {
    CausalRunConfig {
        output_path,
        staging_dir,
        annotations: Default::default(),
        write_mode: empiroar_storage::WriteMode::Overwrite,
        // Deliberately different from any accepted policy so a
        // thread-count-derived sizing cannot pass by coincidence; the
        // thread budget stays the genuine fan-out/compaction budget.
        num_threads,
        ..CausalRunConfig::default()
    }
}

#[test]
fn mr_remote_paths_consume_the_accepted_policy() {
    let tmp = tempfile::tempdir().expect("fixture tempdir");
    let sources = panel();

    let selected = settings_budget(
        5,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );

    // ------------------------------------------------------------------
    // Local setup-free: a full local run succeeds with nothing accepted
    // and no runtime constructed — the sink's table backends, the
    // compaction fan-out, and the metadata sidecar writer are all local.
    // There is no budget argument to pass.
    // ------------------------------------------------------------------
    let run = run_config(
        tmp.path().join("out_local").to_string_lossy().into_owned(),
        Some(
            tmp.path()
                .join("staging_local")
                .to_string_lossy()
                .into_owned(),
        ),
        8,
    );
    run_mr(&run, &sources).expect("the local fixture run must succeed");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "a local-only MR run must leave the owner unconfigured"
    );

    // ------------------------------------------------------------------
    // Unconfigured remote output root: `run_pairwise_mr` opens its run
    // session on the output root before `load_inputs`, so the session's
    // backend creation is the run's first remote site — refused with the
    // named PolicyNotAccepted diagnosis before any store is constructed
    // (the empty-bucket store error must not surface), before the sink's
    // preflight, and before a single source is read.
    // ------------------------------------------------------------------
    let run = run_config(
        REMOTE_ROOT.to_string(),
        Some(
            tmp.path()
                .join("staging_remote")
                .to_string_lossy()
                .into_owned(),
        ),
        8,
    );
    let error = run_mr(&run, &sources).expect_err("an unconfigured remote output must fail");
    assert!(
        error.contains("storage policy not accepted"),
        "the remote output fails with the named missing-policy diagnosis: {error}"
    );
    assert!(
        error.contains("configure_storage_policy"),
        "the refusal names the composition-root remedy: {error}"
    );
    assert!(
        !error.contains("Missing bucket"),
        "the refusal happens before store construction: {error}"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "the refused remote MR run must leave the owner unconfigured"
    );

    // ------------------------------------------------------------------
    // Composition-root acceptance: this test is the process's composition
    // root, so it accepts the selected policy once — creating no runtime
    // by itself — and the same remote root then proceeds past the owner
    // and dies on the named empty-bucket store error, with the runtime
    // built lazily from the accepted policy. The sink's write-mode
    // preflight and table backends consume the same accepted policy
    // under the same root, behind the session's backend. No MR call can
    // conflict any more: it makes no policy request at all.
    // ------------------------------------------------------------------
    configure_storage_policy(&selected).expect("the composition root accepts the policy");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(selected.clone()),
        "acceptance alone must not construct the runtime"
    );

    let run = run_config(
        REMOTE_ROOT.to_string(),
        Some(
            tmp.path()
                .join("staging_remote")
                .to_string_lossy()
                .into_owned(),
        ),
        8,
    );
    let error = run_mr(&run, &sources)
        .expect_err("under the accepted policy the empty bucket fails store construction");
    assert!(
        error.contains("Missing bucket"),
        "under the accepted policy the remote output proceeds to the named \
          empty-bucket store error: {error}"
    );
    assert!(
        !error.contains("storage policy not accepted"),
        "a configured remote output is not a policy refusal: {error}"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected.clone()),
        "the first remote acquisition builds the runtime from the accepted policy"
    );

    // The accepted record and its provenance survived the consumed run.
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
