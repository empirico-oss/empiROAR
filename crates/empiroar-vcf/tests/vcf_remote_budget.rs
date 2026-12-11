//! Composition-root storage-policy acceptance tests for the VCF crate's
//! own remote creations.
//!
//! Two remote paths live in this crate and are reached from `convert`: the
//! ingest plan's shard-glob listing, and the export sink's spooled upload.
//! Neither takes a `runtime.storage_workers` budget: the plan builder and the
//! sink both consume the policy a
//! composition root accepted (`configure_storage_policy`) lazily — no
//! VCF API selects or installs a policy. This binary is its own
//! integration-test process (the same isolation rule the storage
//! lifecycle suites apply) and runs one serial test against the real
//! process-global owner:
//!
//! - **local setup-free** — a local sink opens, writes, and finishes, and
//!   a local glob plans a real shard, with *nothing* accepted and no
//!   runtime constructed, with no budget argument to pass;
//! - **unconfigured remote paths fail before side effects** — the remote
//!   glob listing and the spooled remote upload both fail with the named
//!   `PolicyNotAccepted` diagnosis (naming the composition-root remedy)
//!   rather than the empty-bucket store error, proving the refusal
//!   happens before any store/client construction, and leave the owner
//!   `Unconfigured`;
//! - after this test's own composition root **accepts a policy**, the same
//!   remote sites proceed past the owner and die on the named
//!   empty-bucket store error, with the runtime built lazily from the
//!   accepted policy (`RuntimeAvailable`).
//!
//! Every remote step uses an empty-bucket `gs:///` URI: the owner check
//! precedes store construction, and the empty bucket fails construction
//! with a named error before any request is issued, so the whole test is
//! hermetic (no credentials, no network).

use std::sync::Arc;

use empiroar_genotype_io::parquet_utils::{ChromosomeFileMapping, ParquetDatasetMetadata};
use empiroar_settings::{Source, Sourced};
use empiroar_storage::{
    configure_storage_policy, storage_runtime_state, LocalStorageBackend, StorageBackend,
    StorageRuntimeState, StorageWorkers,
};
use empiroar_vcf::plan::{VcfIngestPlan, VcfPlanOptions};
use empiroar_vcf::write::{create_variant_sink, header_from_dataset, VcfWriteOptions};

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

fn local_storage() -> Arc<dyn StorageBackend> {
    // The plan's shard indexing goes through the caller-supplied backend;
    // the listing is the plan's own remote creation, so a local backend keeps
    // the fixture hermetic while the remote glob exercises the owner.
    Arc::new(LocalStorageBackend::new())
}

fn mapping(chrom: &str, file_path: &str) -> ChromosomeFileMapping {
    ChromosomeFileMapping {
        chrom: chrom.to_string(),
        min_pos: 100,
        max_pos: 200,
        file_path: file_path.to_string(),
        row_count: 1,
    }
}

/// The smallest metadata a header can be built from: the sink test needs a
/// real header (the upload happens at `finish`, after the header is written
/// to the spool), and `header_from_dataset` is the production way to make
/// one.
fn dataset_metadata() -> ParquetDatasetMetadata {
    ParquetDatasetMetadata {
        total_sample_count: 2,
        total_entity_count: 1,
        sample_ids: vec!["s0".to_string(), "s1".to_string()],
        description: "vcf storage-policy fixture".to_string(),
        file_mappings: vec![mapping("chr1", "chrom=chr1/part-0.parquet")],
        roar_format_version: empiroar_core::CURRENT_ROAR_FORMAT_VERSION,
        package_version: "test".to_string(),
        last_updated_utc: String::new(),
        duration_seconds: None,
        resource_profile: None,
        reference_used: false,
        minor_allele_encoded: false,
        reference_unaligned_variants: None,
        genetic_entity_type: empiroar_core::genetic_entity_type::GeneticEntityType::Variant,
        hard_calls: None,
    }
}

/// A one-record plain-text VCF shard the local planning step can index.
/// The point here is the glob and the shard open under the default plan
/// options, not the decode.
fn write_local_shard(dir: &std::path::Path) -> String {
    let path = dir.join("cohort.vcf");
    std::fs::write(
        &path,
        concat!(
            "##fileformat=VCFv4.2\n",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts0\ts1\n",
            "chr1\t100\tv1\tA\tG\t.\tPASS\t.\tGT\t0/0\t0/1\n",
        ),
    )
    .expect("write local VCF shard");
    path.to_str().expect("fixture path is UTF-8").to_owned()
}

#[test]
fn vcf_remote_paths_consume_the_accepted_policy() {
    let tmp = tempfile::tempdir().expect("fixture tempdir");
    let selected = settings_budget(
        5,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );

    // ------------------------------------------------------------------
    // Local setup-free: a local sink opens, writes a header, and finishes,
    // and a local glob plans a real shard — all with nothing accepted and
    // no runtime constructed. There is no budget argument to pass and no
    // dummy value an ordinary local caller needs.
    // ------------------------------------------------------------------
    let local_out = tmp.path().join("local.vcf");
    let header = header_from_dataset(
        &dataset_metadata(),
        &["s0".to_string(), "s1".to_string()],
        &VcfWriteOptions::default(),
    )
    .expect("header");
    let mut sink = create_variant_sink(
        local_out.to_str().expect("utf8 output path"),
        &VcfWriteOptions::default(),
    )
    .expect("a local sink opens without any storage setup");
    sink.write_header(&header).expect("the local header writes");
    sink.finish().expect("the local sink finishes");
    assert!(local_out.exists(), "the local VCF was written");

    let shard = write_local_shard(tmp.path());
    let _plan = VcfIngestPlan::build(&shard, &VcfPlanOptions::default(), &local_storage())
        .expect("a local glob plans without any storage setup");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "the local sink and planning must leave the owner unconfigured"
    );

    // ------------------------------------------------------------------
    // Unconfigured remote paths: the glob listing and the spooled upload
    // both fail with the named PolicyNotAccepted diagnosis — naming the
    // composition-root remedy — before any store is constructed (the
    // empty-bucket store error must not surface), and install nothing.
    // ------------------------------------------------------------------
    let error = VcfIngestPlan::build(
        "gs:///missing-bucket/prefix-*.vcf",
        &VcfPlanOptions::default(),
        &local_storage(),
    )
    .expect_err("an unconfigured remote glob must fail before the listing");
    assert_policy_not_accepted(&error, "the remote glob listing");

    let mut sink = create_variant_sink("gs:///missing-bucket/out.vcf", &VcfWriteOptions::default())
        .expect("the remote sink opens by spooling locally, before any policy is consulted");
    sink.write_header(&header)
        .expect("the header is written to the local spool");
    let error = sink
        .finish()
        .expect_err("an unconfigured upload must fail before store construction");
    assert_policy_not_accepted(&error, "the spooled VCF export upload");

    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "the refused remote VCF sites must leave the owner unconfigured"
    );

    // ------------------------------------------------------------------
    // Composition-root acceptance: this test is the process's composition
    // root, so it accepts the selected policy once — creating no runtime
    // by itself — and the same remote sites then proceed past the owner
    // and die on the named empty-bucket store error, with the runtime
    // built lazily from the accepted policy.
    // ------------------------------------------------------------------
    configure_storage_policy(&selected).expect("the composition root accepts the policy");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(selected.clone()),
        "acceptance alone must not construct the runtime"
    );

    let error = VcfIngestPlan::build(
        "gs:///missing-bucket/prefix-*.vcf",
        &VcfPlanOptions::default(),
        &local_storage(),
    )
    .expect_err("under the accepted policy the empty bucket fails store construction");
    let message = error.to_string();
    assert!(
        message.contains("Missing bucket"),
        "under the accepted policy the remote glob proceeds to the named \
          empty-bucket store error: {message}"
    );
    assert!(
        !message.contains("storage policy not accepted"),
        "a configured remote glob is not a policy refusal: {message}"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected.clone()),
        "the first remote acquisition builds the runtime from the accepted policy"
    );

    // The spooled upload under the same accepted policy: the upload at
    // `finish` proceeds to the same named store error.
    let mut sink = create_variant_sink(
        "gs:///missing-bucket/out-configured.vcf",
        &VcfWriteOptions::default(),
    )
    .expect("the remote sink opens by spooling locally");
    sink.write_header(&header)
        .expect("the header is written to the local spool");
    let error = sink
        .finish()
        .expect_err("under the accepted policy the upload fails at store construction");
    let message = error.to_string();
    assert!(
        message.contains("Missing bucket"),
        "the configured spooled upload proceeds to the named empty-bucket \
          store error: {message}"
    );

    // The accepted record and its provenance survived every consumed run.
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected),
        "the accepted record keeps the composition root's policy and provenance"
    );
}
