//! Composition-root storage-policy acceptance tests for the pheno-assoc
//! engine.
//!
//! The pheno-assoc config takes no `runtime.storage_workers` budget. Every
//! remote storage creation — the run session's output backend (and the
//! staging/output backend plus the profile-distribution writer sharing that
//! root) — consumes the policy a composition root accepted
//! (`configure_storage_policy`), and no pheno-assoc code selects or
//! installs a policy. This binary is its own integration-test process
//! (the same isolation rule the storage lifecycle suites apply) and runs
//! one serial test against the real process-global owner:
//!
//! - **local setup-free** — a full local run over a synthetic predictor /
//!   response pair succeeds with *nothing* accepted and no runtime
//!   constructed, with no budget argument to pass and no dummy value to
//!   invent;
//! - the **unconfigured remote output** fails with the named
//!   `PolicyNotAccepted` diagnosis (naming the composition-root remedy)
//!   at the run session's own backend creation — before the store is
//!   constructed, before any analysis work — and leaves the owner
//!   `Unconfigured`;
//! - after this test's own composition root **accepts a policy**, the
//!   same remote output proceeds past the owner and dies on the named
//!   empty-bucket store error, with the runtime built lazily from the
//!   accepted policy (`RuntimeAvailable`) — never a conflict, because a
//!   pheno-assoc run makes no policy request at all;
//! - a **differing later acceptance** at the root is refused with the
//!   typed conflict naming both counts and both source labels, and the
//!   first accepted record survives it.
//!
//! Every remote step uses an empty-bucket `gs:///` URI: the owner check
//! precedes store construction, and the empty bucket fails construction
//! with a named error before any request is issued, so the whole test is
//! hermetic (no credentials, no network).

use std::path::Path;

use empiroar_pheno_analysis::{run_pheno_assoc, PhenoAssocConfig};
use empiroar_settings::Source;
use empiroar_storage::{
    configure_storage_policy, storage_runtime_state, StorageRuntimeState, StorageWorkers, WriteMode,
};
use polars::prelude::*;

/// A remote root that fails store construction with a named error after
/// the owner has accepted a policy: an empty `gs` bucket.
const REMOTE_ROOT: &str = "gs:///missing-bucket/out";

const N: usize = 60;

/// A policy request shaped like the resolver's `runtime.storage_workers`
/// output, so the accepted record this test's composition root installs
/// is exactly what an entry point would accept.
fn settings_policy(count: u32, source: Source) -> StorageWorkers {
    StorageWorkers::from_settings(&empiroar_settings::Sourced::new(count, source))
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

fn write_parquet(
    dir: &Path,
    file: &str,
    mut df: DataFrame,
) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(dir)?;
    let mut f = std::fs::File::create(dir.join(file))?;
    ParquetWriter::new(&mut f).finish(&mut df)?;
    Ok(())
}

/// A minimal wide phenotype parquet: `person_id` plus one quantitative
/// predictor and one quantitative response with a planted linear effect, so
/// the fit loop has real work and the run reaches staging.
fn write_phenotype_axes(root: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let ids = Series::new(
        "person_id".into(),
        (0..N).map(|i| format!("s{i}")).collect::<Vec<_>>(),
    );
    let signal: Vec<f64> = (0..N).map(|i| (i as f64) / 10.0).collect();
    let response: Vec<f64> = (0..N)
        .map(|i| 1.0 + 2.0 * (i as f64 / 10.0) + 0.01 * ((i * 7 % 13) as f64 - 6.0))
        .collect();

    let predictors = DataFrame::new_infer_height(vec![
        ids.clone().into(),
        Series::new("pred_signal".into(), signal).into(),
    ])?;
    write_parquet(&root.join("predictors"), "predictors.parquet", predictors)?;

    let responses = DataFrame::new_infer_height(vec![
        ids.into(),
        Series::new("resp_qt".into(), response).into(),
    ])?;
    write_parquet(&root.join("responses"), "responses.parquet", responses)?;
    Ok(())
}

fn pheno_config(
    predictor_dir: &Path,
    response_dir: &Path,
    output: &str,
    num_threads: usize,
) -> PhenoAssocConfig {
    PhenoAssocConfig {
        predictor_data_path: predictor_dir.to_string_lossy().into_owned(),
        response_data_path: response_dir.to_string_lossy().into_owned(),
        covariate_data_path: None,
        output_path: output.to_string(),
        predictors: Some(vec!["pred_signal".to_string()]),
        responses: Some(vec!["resp_qt".to_string()]),
        covariate_list: None,
        sample_id_column: "person_id".to_string(),
        sample_set_id: "all_samples".to_string(),
        block_size: 64,
        min_samples: Some(10),
        normalize_predictors: false,
        normalize_responses: false,
        logistic_ols_fallback: true,
        covariate_preflight_auto_remediate: false,
        allow_missing_covariates: false,
        output_min_p: None,
        correlation_gate_adjusted_p: None,
        correlation_gate_unadjusted_p: None,
        correlation_gate_fisher_p: None,
        write_mode: WriteMode::Overwrite,
        num_threads,
        annotations: Default::default(),
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
    }
}

#[test]
fn pheno_remote_paths_consume_the_accepted_policy() {
    let tmp = tempfile::tempdir().expect("fixture tempdir");
    write_phenotype_axes(tmp.path()).expect("fixture axes write");

    let selected = settings_policy(
        5,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );
    // Deliberately different from the storage policy: the clamped
    // compaction-worker count must never size remote I/O, and this value
    // makes any such forwarder observable as a mismatch rather than a
    // coincidence.
    let thread_count = 8;

    // ------------------------------------------------------------------
    // Local setup-free: a full local run succeeds with nothing accepted
    // and no runtime constructed. There is no budget argument to pass — a
    // local run cannot consult a policy it was never handed. The absurd
    // thread count is irrelevant; the point is that the clamped
    // compaction count is never a storage policy.
    // ------------------------------------------------------------------
    run_pheno_assoc(pheno_config(
        &tmp.path().join("predictors"),
        &tmp.path().join("responses"),
        tmp.path()
            .join("out_local")
            .to_str()
            .expect("local path is UTF-8"),
        thread_count,
    ))
    .expect("the local fixture run must succeed");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "a local-only pheno-assoc run must leave the owner unconfigured"
    );

    // ------------------------------------------------------------------
    // Unconfigured remote output: local inputs, remote `gs:///` output
    // root. The run session's backend creation is the first remote path,
    // so the run is refused with the named PolicyNotAccepted diagnosis —
    // before the store is constructed, before any analysis work — and
    // accepts nothing.
    // ------------------------------------------------------------------
    let error = run_pheno_assoc(pheno_config(
        &tmp.path().join("predictors"),
        &tmp.path().join("responses"),
        REMOTE_ROOT,
        thread_count,
    ))
    .expect_err("an unconfigured remote output must fail at the session open");
    assert_policy_not_accepted(&*error, "the pheno-assoc run-session output backend");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "the refused remote pheno-assoc run must leave the owner unconfigured"
    );

    // ------------------------------------------------------------------
    // Composition-root acceptance: this test is the process's composition
    // root, so it accepts the selected policy once — creating no runtime
    // by itself — and the same remote output then proceeds past the owner
    // and dies on the named empty-bucket store error, with the runtime
    // built lazily from the accepted policy. No pheno-assoc call can
    // conflict any more: it makes no policy request at all.
    // ------------------------------------------------------------------
    configure_storage_policy(&selected).expect("the composition root accepts the policy");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(selected.clone()),
        "acceptance alone must not construct the runtime"
    );

    let error = run_pheno_assoc(pheno_config(
        &tmp.path().join("predictors"),
        &tmp.path().join("responses"),
        REMOTE_ROOT,
        thread_count,
    ))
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
    assert!(
        !message.contains("storage runtime conflict"),
        "a pheno-assoc run makes no policy request, so it can never conflict: {message}"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected.clone()),
        "the first remote acquisition builds the runtime from the accepted policy"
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
