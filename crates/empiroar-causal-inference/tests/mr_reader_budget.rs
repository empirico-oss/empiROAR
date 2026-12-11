//! Composition-root storage-policy acceptance tests for the MR stage's
//! parquet *readers*.
//!
//! The instrument allowlist and the trait-correlation matrix are read
//! through genotype-io's `ParquetFileLoader`. Before the storage-policy
//! owner change, these readers *forwarded* a resolved
//! `runtime.storage_workers` budget into the loader, so the first remote
//! caller installed whatever it was handed; the migration removes that
//! transport entirely — the readers carry no budget argument at all, a
//! remote path consumes the policy a composition root accepted
//! (`configure_storage_policy`), and no reader code selects or installs a
//! policy. This binary is its own integration-test process (the same
//! isolation rule the storage lifecycle suites apply) and runs one serial
//! test against the real process-global owner:
//!
//! - **local setup-free** — real local fixture parquets read through the
//!   same readers succeed with *nothing* accepted and no runtime
//!   constructed, with no budget argument to pass and no dummy value to
//!   invent;
//! - **unconfigured remote reads fail before side effects** — a remote
//!   allowlist read and a remote trait-correlation read both fail with
//!   the named `PolicyNotAccepted` diagnosis (naming the
//!   composition-root remedy) rather than the empty-bucket store error,
//!   proving the refusal happens before any store/client construction,
//!   and each leaves the owner `Unconfigured`;
//! - after this test's own composition root **accepts a policy**, the
//!   same remote reads proceed past the owner and die on the named
//!   empty-bucket store error, with the runtime built lazily from the
//!   accepted policy (`RuntimeAvailable`) — never a conflict, because a
//!   reader makes no policy request at all;
//! - a **differing later acceptance** at the root is refused with the
//!   typed conflict naming both counts and both source labels, and the
//!   first accepted record survives it.
//!
//! Every remote step uses an empty-bucket `gs:///` URI: the owner check
//! precedes store construction, and the empty bucket fails construction
//! with a named error before any request is issued, so the whole test is
//! hermetic (no credentials, no network).

use std::fs;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{Float64Builder, StringBuilder};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_writer::ArrowWriter;

use empiroar_causal_inference::{
    InstrumentAllowlist, ParquetTraitCorrelationSource, TraitCorrelationSource,
};
use empiroar_settings::Source;
use empiroar_storage::{configure_storage_policy, storage_runtime_state, StorageRuntimeState};

/// A remote root that fails store construction with a named error after
/// the owner has accepted a policy: an empty `gs` bucket.
const REMOTE_ROOT: &str = "gs:///missing-bucket/mr-readers";

/// A budget request shaped like the resolver's `runtime.storage_workers`
/// output, so the composition-root acceptance is exactly what an entry
/// funnel would accept.
fn settings_budget(count: u32, source: Source) -> empiroar_storage::StorageWorkers {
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

/// Write the fixture parquet shared by both readers: `n` rows with the
/// caller's column names, so one helper serves the two-column allowlist
/// schema and the three-column correlation schema.
fn write_parquet(path: &Path, columns: &[(&str, DataType, Vec<String>)]) {
    let fields: Vec<Field> = columns
        .iter()
        .map(|(name, ty, _)| Field::new(*name, ty.clone(), true))
        .collect();
    let mut arrays: Vec<Arc<dyn arrow::array::Array>> = Vec::new();
    for (_, ty, values) in columns {
        match ty {
            DataType::Float64 => {
                let mut b = Float64Builder::new();
                for v in values {
                    b.append_value(v.parse::<f64>().expect("fixture float"));
                }
                arrays.push(Arc::new(b.finish()));
            }
            _ => {
                let mut b = StringBuilder::new();
                for v in values {
                    b.append_value(v);
                }
                arrays.push(Arc::new(b.finish()));
            }
        }
    }
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(schema.clone(), arrays).expect("fixture batch");
    let file = fs::File::create(path).expect("fixture file");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("fixture writer");
    writer.write(&batch).expect("fixture batch writes");
    writer.close().expect("fixture parquet closes");
}

#[test]
fn mr_parquet_readers_consume_the_accepted_policy() {
    let tmp = tempfile::tempdir().expect("fixture tempdir");

    let selected = settings_budget(
        5,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );

    // ------------------------------------------------------------------
    // Local setup-free: real local fixture parquets through the same
    // readers succeed with nothing accepted and no runtime constructed.
    // There is no budget argument to pass.
    // ------------------------------------------------------------------
    let allowlist_local = tmp.path().join("allowlist.parquet");
    // The allowlist's column names are crate-private consts, so the strings
    // are spelled out here; the reader rejects any other spelling, which is
    // itself the contract pin.
    write_parquet(
        &allowlist_local,
        &[
            ("exposure_id", DataType::Utf8, vec!["bmi".to_string()]),
            (
                "variant_id",
                DataType::Utf8,
                vec!["chr1:100:A:T".to_string()],
            ),
        ],
    );
    let allowlist = InstrumentAllowlist::read(allowlist_local.to_str().expect("utf8 path"))
        .expect("local allowlist read");
    assert!(allowlist.admits("bmi", "chr1:100:A:T"));

    let correlations_local = tmp.path().join("correlations.parquet");
    // The correlation reader's column names are module-level consts behind
    // the crate boundary, so the strings are spelled out here; the reader
    // rejects any other spelling, which is itself the contract pin.
    write_parquet(
        &correlations_local,
        &[
            ("trait_a", DataType::Utf8, vec!["bmi".to_string()]),
            ("trait_b", DataType::Utf8, vec!["ldl".to_string()]),
            ("correlation", DataType::Float64, vec!["0.3".to_string()]),
        ],
    );
    let correlations =
        ParquetTraitCorrelationSource::read(correlations_local.to_str().expect("utf8 path"))
            .expect("local correlation read");
    let ids: Vec<Arc<str>> = vec![Arc::from("bmi"), Arc::from("ldl")];
    let matrix = correlations
        .correlation(&ids)
        .expect("fixture correlation assembles");
    assert_eq!(matrix.n_traits(), 2);
    assert!((matrix.get(0, 1) - 0.3).abs() < 1e-12);

    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "local-only MR reader paths must leave the owner unconfigured"
    );

    // ------------------------------------------------------------------
    // Unconfigured remote reads: both readers fail with the named
    // PolicyNotAccepted diagnosis — naming the composition-root remedy —
    // before any store is constructed, and install nothing.
    // ------------------------------------------------------------------
    let error = InstrumentAllowlist::read(&format!("{REMOTE_ROOT}/allowlist.parquet"))
        .expect_err("an unconfigured remote allowlist read must fail at the backend");
    assert_policy_not_accepted(&error, "the remote instrument-allowlist read");

    let error = ParquetTraitCorrelationSource::read(&format!("{REMOTE_ROOT}/correlations.parquet"))
        .expect_err("an unconfigured remote correlation read must fail at the backend");
    assert_policy_not_accepted(&error, "the remote trait-correlation read");

    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "the refused remote reads must leave the owner unconfigured"
    );

    // ------------------------------------------------------------------
    // Composition-root acceptance: this test is the process's composition
    // root, so it accepts the selected policy once — creating no runtime
    // by itself — and the same remote reads then proceed past the owner
    // and die on the named empty-bucket store error, with the runtime
    // built lazily from the accepted policy. No reader can conflict any
    // more: it makes no policy request at all.
    // ------------------------------------------------------------------
    configure_storage_policy(&selected).expect("the composition root accepts the policy");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(selected.clone()),
        "acceptance alone must not construct the runtime"
    );

    let error = InstrumentAllowlist::read(&format!("{REMOTE_ROOT}/allowlist.parquet"))
        .expect_err("under the accepted policy the empty bucket fails the allowlist read");
    let message = error.to_string();
    assert!(
        message.contains("Missing bucket"),
        "under the accepted policy the remote allowlist read proceeds to the named \
          empty-bucket store error: {message}"
    );
    assert!(
        !message.contains("storage policy not accepted"),
        "a configured remote read is not a policy refusal: {message}"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected.clone()),
        "the first remote acquisition builds the runtime from the accepted policy"
    );

    // The remote trait-correlation read under the same accepted policy:
    // proceeds to the same named store error, never a conflict.
    let error = ParquetTraitCorrelationSource::read(&format!("{REMOTE_ROOT}/correlations.parquet"))
        .expect_err("under the accepted policy the empty bucket fails the correlation read");
    let message = error.to_string();
    assert!(
        message.contains("Missing bucket"),
        "the configured correlation read proceeds to the named empty-bucket \
          store error: {message}"
    );
    assert!(
        !message.contains("storage runtime conflict"),
        "an MR reader makes no policy request, so it can never conflict: {message}"
    );

    // The accepted record and its provenance survived every consumed read.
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
