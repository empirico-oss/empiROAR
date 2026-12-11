//! Composition-root storage-policy acceptance tests for identity's
//! list/read helpers (transitional adapters deleted).
//!
//! Identity's sample-set, phenotype-id, and variant-list readers take no
//! `storage_workers` budget, so a remote input cannot install one as the
//! process's first remote caller. Policy is accepted once at a composition
//! root, and every identity read consumes the accepted policy
//! through the budget-free storage helpers — a remote input before any
//! policy is accepted fails with the named missing-setup diagnosis before
//! any store or client is constructed, and a local input needs no setup
//! and no dummy budget argument at all.
//!
//! This binary is its own integration-test process (the same isolation
//! rule the storage lifecycle suites apply) and runs one serial test
//! against the real process-global owner:
//!
//! - **local setup-free** — every list/read/resolve helper over local
//!   fixtures succeeds with *nothing* accepted and no runtime constructed;
//! - **unconfigured remote inputs fail before side effects** — each
//!   helper handed a remote `gs://` path fails with the named
//!   `PolicyNotAccepted` diagnosis (naming the composition-root remedy)
//!   rather than the empty-bucket store error, proving the refusal
//!   happens before store construction, and leaves the owner
//!   `Unconfigured`;
//! - after the test's own composition root **accepts a policy**, the same
//!   remote read proceeds past the owner and dies on the named
//!   empty-bucket store error, with the runtime built lazily from the
//!   accepted policy.
//!
//! `parse_variant_targets_from_arg_source` shares the exact
//! `file_exists`/`read_text_file` consumption of `SampleSetAllowlists::load`
//! and `variant_list_filter_source_marker` (covered here), so it is not
//! separately driven against a remote root.

use std::io::Write;

use empiroar_identity::phenotype_io::read_phenotype_ids_from_file;
use empiroar_identity::sample_set_config::read_sample_ids_from_file;
use empiroar_identity::sample_set_config::resolve_sample_set_configs;
use empiroar_identity::sample_set_config::{
    parse_cli_sample_set_overrides, SampleSetVariantQcConfig,
};
use empiroar_identity::variant_source::SampleSetBinding;
use empiroar_identity::variant_utils::{variant_list_filter_source_marker, SampleSetAllowlists};

use empiroar_storage::{
    configure_storage_policy, storage_runtime_state, StorageRuntimeState, StorageWorkers,
};

/// A remote root that fails store construction with a named error after
/// the owner has accepted a policy: an empty `gs` bucket.
const REMOTE_ROOT: &str = "gs:///missing-bucket";

/// The named missing-setup diagnosis: the message names the
/// composition-root remedy and never falls back to a default runtime.
fn assert_policy_not_accepted(site: &str, error: &dyn std::error::Error) {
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

/// Write a FAM-style sample file (whitespace columns; the second column is
/// the individual ID) and return its path as a UTF-8 string.
fn write_fam(dir: &std::path::Path, name: &str) -> String {
    let path = dir.join(name);
    let mut file = std::fs::File::create(&path).expect("fixture fam file");
    writeln!(file, "fam1 sampleA 0 0 1").expect("fixture fam line");
    writeln!(file, "fam2 sampleB 0 0 2").expect("fixture fam line");
    path.to_str().expect("fixture path is UTF-8").to_string()
}

#[test]
fn identity_remote_reads_consume_the_accepted_policy() {
    let tmp = tempfile::tempdir().expect("fixture tempdir");

    // ------------------------------------------------------------------
    // Local setup-free: every identity list/read/resolve helper works on
    // local fixtures with nothing accepted and no dummy budget argument
    // to pass.
    // ------------------------------------------------------------------
    let fam = write_fam(tmp.path(), "samples.fam");

    let phenotype_list = tmp.path().join("phenotypes.txt");
    std::fs::write(&phenotype_list, "height\nbmi\n").expect("fixture phenotype list");
    let phenotype_ids =
        read_phenotype_ids_from_file(phenotype_list.to_str().expect("utf8 phenotype path"))
            .expect("local phenotype list reads without storage setup");
    assert_eq!(phenotype_ids, vec!["height".to_string(), "bmi".to_string()]);

    let variant_list = tmp.path().join("variants.txt");
    std::fs::write(&variant_list, "chr1:1000:A:G\n").expect("fixture variant list");
    let variant_ids = SampleSetAllowlists::new(&[], &[], None)
        .load(
            variant_list.to_str().expect("utf8 variant path"),
            &SampleSetBinding::Cohort,
            "--variant-list",
        )
        .expect("local variant list reads without storage setup");
    assert!(variant_ids.ids.contains("chr1:1000:A:G"));

    let marker =
        variant_list_filter_source_marker(variant_list.to_str().expect("utf8 variant path"))
            .expect("local source marker resolves without storage setup");
    assert_eq!(marker, variant_list.to_str().expect("utf8 variant path"));

    let sample_ids = read_sample_ids_from_file(&fam).expect("local sample file reads");
    assert_eq!(
        sample_ids,
        vec!["sampleA".to_string(), "sampleB".to_string()]
    );

    let jsonl = tmp.path().join("sets.jsonl");
    {
        let mut file = std::fs::File::create(&jsonl).expect("fixture jsonl");
        writeln!(
            file,
            "{{\"sample_set_id\":\"pop1\",\"sample_set_ids\":\"{}\"}}",
            fam
        )
        .expect("fixture jsonl line");
    }
    let resolved = resolve_sample_set_configs(Some(jsonl.to_str().expect("utf8 jsonl path")), &[])
        .expect("local sample-set config resolves without storage setup");
    assert_eq!(resolved.len(), 1);
    assert_eq!(resolved[0].sample_set_id, "pop1");

    let overrides = parse_cli_sample_set_overrides(&[format!("pop2={}", fam)])
        .expect("local CLI overrides parse without storage setup");
    assert_eq!(overrides.len(), 1);
    assert_eq!(overrides[0].sample_set_id, "pop2");

    let qc = SampleSetVariantQcConfig {
        variant_list_filter: Some(
            variant_list
                .to_str()
                .expect("utf8 variant path")
                .to_string(),
        ),
        ..SampleSetVariantQcConfig::default()
    };
    qc.validate("pop1").expect("local QC validate passes");

    assert_owner_unconfigured("the local identity reads");

    // ------------------------------------------------------------------
    // Unconfigured remote inputs: each helper handed a remote root fails
    // with the named PolicyNotAccepted diagnosis — before any store is
    // constructed (the empty-bucket store error must not surface) — and
    // installs nothing.
    // ------------------------------------------------------------------
    let error = read_phenotype_ids_from_file(&format!("{REMOTE_ROOT}/phenotypes.txt"))
        .expect_err("an unconfigured remote phenotype list must fail");
    assert_policy_not_accepted("the remote phenotype list read", &error);

    let error = read_sample_ids_from_file(&format!("{REMOTE_ROOT}/samples.fam"))
        .err()
        .expect("an unconfigured remote sample file must fail");
    assert_policy_not_accepted("the remote sample file read", &*error);

    let error = SampleSetAllowlists::new(&[], &[], None)
        .load(
            &format!("{REMOTE_ROOT}/variants.txt"),
            &SampleSetBinding::Cohort,
            "--variant-list",
        )
        .expect_err("an unconfigured remote variant list must fail");
    assert_policy_not_accepted("the remote variant list read", &*error);

    let error = variant_list_filter_source_marker(&format!("{REMOTE_ROOT}/variants.txt"))
        .expect_err("an unconfigured remote source marker must fail");
    assert_policy_not_accepted("the remote source marker check", &*error);

    let error = resolve_sample_set_configs(Some(&format!("{REMOTE_ROOT}/sets.jsonl")), &[])
        .expect_err("an unconfigured remote sample-set config must fail");
    assert_policy_not_accepted("the remote sample-set config resolve", &*error);

    let error = parse_cli_sample_set_overrides(&[format!("pop3={REMOTE_ROOT}/samples.fam")])
        .expect_err("an unconfigured remote CLI override must fail");
    assert_policy_not_accepted("the remote CLI sample-set override", &*error);

    let remote_qc = SampleSetVariantQcConfig {
        variant_list_filter: Some(format!("{REMOTE_ROOT}/variants.txt")),
        ..SampleSetVariantQcConfig::default()
    };
    let error = remote_qc
        .validate("pop1")
        .expect_err("an unconfigured remote QC filter must fail");
    assert_policy_not_accepted("the remote QC filter check", &*error);

    assert_owner_unconfigured("the refused remote identity reads");

    // ------------------------------------------------------------------
    // Composition-root acceptance: this test is the process's composition
    // root, so it accepts a policy once — creating no runtime by itself —
    // and the same remote read then proceeds past the owner and dies on
    // the named empty-bucket store error, with the runtime built lazily
    // from the accepted policy.
    // ------------------------------------------------------------------
    let selected = StorageWorkers::from_settings(&empiroar_settings::Sourced::new(
        3,
        empiroar_settings::Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    ));
    configure_storage_policy(&selected).expect("the composition root accepts the policy");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(selected.clone()),
        "acceptance alone must not construct the runtime"
    );

    let error = read_sample_ids_from_file(&format!("{REMOTE_ROOT}/samples.fam"))
        .err()
        .expect("the remote sample read under the accepted policy reaches the store");
    let message = error.to_string();
    assert!(
        message.contains("Missing bucket"),
        "under the accepted policy the remote read proceeds to the named \
         empty-bucket store error: {message}"
    );
    assert!(
        !message.contains("storage policy not accepted"),
        "a configured remote read is not a policy refusal: {message}"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected),
        "the first remote read builds the runtime from the accepted policy"
    );
}
