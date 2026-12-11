//! Composition-root storage-policy acceptance tests for the GWAS run
//! paths.
//!
//! GWAS's configs and helpers carry no storage budget. Remote storage creation
//! (the run session's output backend, the inline-meta sidecar session, the
//! genotype dataset open, the conditional/conditional-loci output and
//! discovery backends, and the resource-profile time series) consumes the
//! policy a composition root accepted, so the config carries no budget at
//! all, remote paths consume the policy a composition root accepted
//! (`configure_storage_policy`), and no GWAS code selects or installs a
//! policy. This binary is its own integration-test process (the same
//! isolation rule the storage lifecycle suites apply) and runs one serial
//! test against the real process-global owner:
//!
//! - **local setup-free** — a full local GWAS run succeeds with *nothing*
//!   accepted and no runtime constructed, with no budget argument to
//!   pass and no dummy value to invent;
//! - **unconfigured remote paths fail before side effects** — the output
//!   root, the inline-meta output, the remote genotype dataset, the
//!   conditional output, and the conditional-loci output and discovery
//!   backends all fail with the named `PolicyNotAccepted` diagnosis
//!   (naming the composition-root remedy) rather than the empty-bucket
//!   store error, proving the refusal happens before any store/client
//!   construction, and each leaves the owner `Unconfigured`;
//! - a **remote resource-profile time series** behind an otherwise local
//!   run stays best-effort under the unconfigured owner (the run
//!   succeeds, the owner accepts nothing), with a fixture sized to
//!   outlive the profiler's sampling warm-up so the time-series path is
//!   actually reached;
//! - after this test's own composition root **accepts a policy**, the same
//!   remote sites proceed past the owner and die on the named
//!   empty-bucket store error, with the runtime built lazily from the
//!   accepted policy (`RuntimeAvailable`) — never a conflict, because a
//!   GWAS run makes no policy request of its own;
//! - a **differing later acceptance** at the root is refused with the
//!   typed conflict naming both counts and both source labels, and the
//!   first accepted record survives it.
//!
//! Every remote step uses an empty-bucket `gs:///` URI: the owner check
//! precedes store construction, and the empty bucket fails construction
//! with a named error before any request is issued, so the whole test is
//! hermetic (no credentials, no network).

#[path = "support/gwas_budget_fixture.rs"]
mod fixture;

use empiroar_settings::Source;
use empiroar_storage::{configure_storage_policy, storage_runtime_state, StorageRuntimeState};
use fixture::*;

use empiroar_gwas::run::execute_gwas_analysis;

/// A remote root that fails store construction with a named error after
/// the owner has accepted a policy: an empty `gs` bucket.
const REMOTE_ROOT: &str = "gs:///missing-bucket/root";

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

#[test]
fn gwas_remote_paths_consume_the_accepted_policy() {
    let fixture = BudgetFixture::build("main").expect("fixture dataset");
    let selected = settings_budget(
        5,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );

    // ------------------------------------------------------------------
    // Local setup-free: a full local GWAS run succeeds with nothing
    // accepted and no runtime constructed. There is no budget argument to
    // pass — a local run cannot consult a policy it was never handed.
    // ------------------------------------------------------------------
    let local_output = fixture.root.join("out_local");
    let config = gwas_config(&fixture, local_output.to_str().expect("utf8"), 8);
    execute_gwas_analysis(config).expect("the local fixture run must succeed");
    assert_owner_unconfigured("the local GWAS run");

    // ------------------------------------------------------------------
    // A remote resource-profile time series behind an otherwise local
    // run: the write is best-effort, so the run still succeeds, and with
    // nothing accepted the owner stays Unconfigured — the time-series
    // backend creation is refused before it could accept anything. The
    // fixture is sized so the profiler collects samples and the
    // time-series path is actually reached.
    // ------------------------------------------------------------------
    let local_output = fixture.root.join("out_local_remote_ts");
    let mut config = gwas_config(&fixture, local_output.to_str().expect("utf8"), 8);
    config.resource_profile_enabled = true;
    config.resource_profile_interval_seconds = 0.1;
    config.resource_profile_output_timeseries =
        Some("gs:///missing-bucket/timeseries.parquet".to_string());
    execute_gwas_analysis(config)
        .expect("the local run succeeds; the failed time-series write is best-effort");
    assert_owner_unconfigured("the refused remote time-series write");

    // ------------------------------------------------------------------
    // Unconfigured remote paths: every site fails with the named
    // PolicyNotAccepted diagnosis — naming the composition-root remedy —
    // before any store is constructed (the empty-bucket store error must
    // not surface), and installs nothing.
    // ------------------------------------------------------------------
    // The run session's output backend: `execute_gwas_analysis` opens its
    // `RunSession` on the output root before any work.
    let config = gwas_config(&fixture, REMOTE_ROOT, 8);
    let error = execute_gwas_analysis(config)
        .expect_err("an unconfigured remote output must fail before the run");
    assert_policy_not_accepted(&*error, "the GWAS run-session output backend");

    // The inline-meta sidecar session: a remote `--meta-output-dir`
    // beside an otherwise local run, refused at the meta session's own
    // backend creation.
    let local_output = fixture.root.join("out_local_remote_meta");
    let mut config = gwas_config(&fixture, local_output.to_str().expect("utf8"), 8);
    config.meta_output_dir = Some(REMOTE_ROOT.to_string());
    config.meta_method = "IVW_FE".to_string();
    config.meta_min_cohorts = 1;
    let error = execute_gwas_analysis(config)
        .expect_err("an unconfigured remote meta output must fail at the session open");
    assert_policy_not_accepted(&*error, "the inline-meta sidecar session");

    // The remote genotype dataset: a remote input open behind an otherwise
    // local run, refused before the store is constructed.
    let local_output = fixture.root.join("out_remote_input");
    let mut config = gwas_config(&fixture, local_output.to_str().expect("utf8"), 8);
    config.genetic_data_path = "gs:///missing-bucket/dataset.roar".to_string();
    let error = execute_gwas_analysis(config)
        .expect_err("an unconfigured remote genotype input must fail at the open");
    assert_policy_not_accepted(&*error, "the GWAS genotype dataset open");

    // The conditional analysis output backend.
    let conditional = empiroar_gwas::ConditionalGwasConfig {
        base: {
            let mut base = gwas_config(&fixture, REMOTE_ROOT, 8);
            base.return_results_in_memory = true;
            base
        },
        regions: vec![empiroar_gwas::ConditionalRegionSpec::Interval(
            empiroar_identity::variant_utils::RegionalInterval {
                chromosome: "chr1".to_string(),
                start_pos: 1000,
                end_pos: 2000,
            },
        )],
        p_stop_threshold: 1e-8,
        max_rounds: 1,
        emit_per_round: false,
        emit_per_round_parquet: false,
        label_ld: false,
        output_dir: REMOTE_ROOT.to_string(),
        region_label: None,
        variants_of_interest: Vec::new(),
    };
    let error = empiroar_gwas::run_gwas_conditional(conditional)
        .expect_err("an unconfigured conditional output must fail at the backend creation");
    assert_policy_not_accepted(&*error, "the conditional output backend");

    // The conditional-loci run creates its backends in a fixed order — the
    // output root first (it names the run root and sidecar), the prior-GWAS
    // discovery root second — so each is pinned by its own shape:
    //
    // (a) a remote `--output` is refused at the output backend, before the
    // sidecar session or any discovery read;
    let loci = empiroar_gwas::ConditionalLociConfig {
        base: gwas_config(&fixture, REMOTE_ROOT, 8),
        gwas_output: "/unused-local-gwas-root".to_string(),
        sample_set_id: "eur".to_string(),
        phenotype_id: "qt".to_string(),
        target_chromosomes: Vec::new(),
        strategy: empiroar_gwas::LocusStrategy::FixedMerge,
        buffer_bp: 0,
        extend_gap_bp: 0,
        max_locus_span_bp: 0,
        locus_p_threshold: 1e-6,
        p_stop_threshold: 1e-8,
        max_rounds: 1,
        label_ld: false,
        region_label: None,
        output_dir: REMOTE_ROOT.to_string(),
    };
    let error = empiroar_gwas::run_gwas_conditional_loci(loci)
        .expect_err("an unconfigured remote loci output must fail at the backend creation");
    assert_policy_not_accepted(&*error, "the conditional-loci output backend");

    // (b) a local `--output` with a remote `--gwas-output` is refused at
    // the discovery backend, the run's one remote creation in that shape.
    let loci_discovery = empiroar_gwas::ConditionalLociConfig {
        base: gwas_config(&fixture, "/unused-local-output", 8),
        gwas_output: REMOTE_ROOT.to_string(),
        sample_set_id: "eur".to_string(),
        phenotype_id: "qt".to_string(),
        target_chromosomes: Vec::new(),
        strategy: empiroar_gwas::LocusStrategy::FixedMerge,
        buffer_bp: 0,
        extend_gap_bp: 0,
        max_locus_span_bp: 0,
        locus_p_threshold: 1e-6,
        p_stop_threshold: 1e-8,
        max_rounds: 1,
        label_ld: false,
        region_label: None,
        output_dir: "/unused-local-output".to_string(),
    };
    let error = empiroar_gwas::run_gwas_conditional_loci(loci_discovery)
        .expect_err("an unconfigured loci discovery root must fail at the backend creation");
    assert_policy_not_accepted(&*error, "the conditional-loci discovery backend");

    assert_owner_unconfigured("the refused remote GWAS sites");

    // ------------------------------------------------------------------
    // Composition-root acceptance: this test is the process's composition
    // root, so it accepts the selected policy once — creating no runtime
    // by itself — and the same remote sites then proceed past the owner
    // and die on the named empty-bucket store error, with the runtime
    // built lazily from the accepted policy. No GWAS call can conflict
    // any more: it makes no policy request at all.
    // ------------------------------------------------------------------
    configure_storage_policy(&selected).expect("the composition root accepts the policy");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(selected.clone()),
        "acceptance alone must not construct the runtime"
    );

    // The run session's output backend under the accepted policy.
    let config = gwas_config(&fixture, REMOTE_ROOT, 8);
    let error = execute_gwas_analysis(config)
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

    // The conditional analysis output backend under the same accepted
    // policy: proceeds to the same named store error.
    let conditional = empiroar_gwas::ConditionalGwasConfig {
        base: {
            let mut base = gwas_config(&fixture, REMOTE_ROOT, 8);
            base.return_results_in_memory = true;
            base
        },
        regions: vec![empiroar_gwas::ConditionalRegionSpec::Interval(
            empiroar_identity::variant_utils::RegionalInterval {
                chromosome: "chr1".to_string(),
                start_pos: 1000,
                end_pos: 2000,
            },
        )],
        p_stop_threshold: 1e-8,
        max_rounds: 1,
        emit_per_round: false,
        emit_per_round_parquet: false,
        label_ld: false,
        output_dir: REMOTE_ROOT.to_string(),
        region_label: None,
        variants_of_interest: Vec::new(),
    };
    let error = empiroar_gwas::run_gwas_conditional(conditional)
        .expect_err("under the accepted policy the conditional output fails at store construction");
    let message = error.to_string();
    assert!(
        message.contains("Missing bucket"),
        "the configured conditional output proceeds to the named empty-bucket \
          store error: {message}"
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
