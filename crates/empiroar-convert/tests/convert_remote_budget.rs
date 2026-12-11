//! Composition-root storage-policy acceptance tests for convert's run
//! paths.
//!
//! Convert's configs and helpers take no `runtime.storage_workers` budget.
//! Every remote storage creation — the staged PLINK legs and the `--bed-glob`
//! listing, each ingest's input pattern, the output roots, the
//! resource-profile time series, and every export's output backend and
//! spooled upload — consumes the policy a composition root accepted
//! (`configure_storage_policy`), and no convert code selects or installs a
//! policy. This binary is its own integration-test process (the same
//! isolation rule the storage lifecycle suites apply) and runs one serial
//! test against the real process-global owner:
//!
//! - **local setup-free** — a full local PLINK→roar run, whose output
//!   doubles as the input for the roar-family steps below, succeeds with
//!   *nothing* accepted and no runtime constructed, with no budget
//!   argument to pass and no dummy value to invent;
//! - **unconfigured remote paths fail before side effects** — the
//!   `--bed-glob` listing, the remote staging of the PLINK legs, the
//!   VCF/BGEN/PGEN ingest input backends, the roar→roar output root, the
//!   BGEN/PGEN export output roots, and the spooled VCF upload all fail
//!   with the named `PolicyNotAccepted` diagnosis (naming the
//!   composition-root remedy) rather than the empty-bucket store error,
//!   proving the refusal happens before any store/client construction,
//!   and each leaves the owner `Unconfigured`;
//! - a **remote resource-profile time series** behind an otherwise local
//!   run stays best-effort under the unconfigured owner (the run
//!   succeeds, the owner accepts nothing), with a fixture sized to
//!   outlive the profiler's sampling warm-up so the time-series path is
//!   actually reached;
//! - after this test's own composition root **accepts a policy**, the same
//!   remote sites proceed past the owner and die on the named
//!   empty-bucket store error, with the runtime built lazily from the
//!   accepted policy (`RuntimeAvailable`) — never a conflict, because a
//!   convert run makes no policy request at all.
//!
//! Every remote step uses an empty-bucket `gs:///` URI: the owner check
//! precedes store construction, and the empty bucket fails construction
//! with a named error before any request is issued, so the whole test is
//! hermetic (no credentials, no network).

use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;

use empiroar_convert::bgen_export::execute_roar_to_bgen_export;
use empiroar_convert::bgen_ingest::{execute_bgen_conversion, BgenIngestSettings};
use empiroar_convert::execute_plink_conversion;
use empiroar_convert::pgen_export::execute_roar_to_pgen_export;
use empiroar_convert::pgen_ingest::{execute_pgen_conversion, PgenIngestSettings};
use empiroar_convert::run::{
    execute_roar_conversion, execute_roar_to_vcf_export, ConvertConfig, ConvertInputFormat,
    ConvertOutputFormat,
};
use empiroar_convert::vcf_ingest::{execute_vcf_conversion, VcfIngestSettings};
use empiroar_genotype_io::genotype_parquet_write::GenotypeColumnCompression;
use empiroar_settings::{Source, Sourced};
use empiroar_storage::{
    configure_storage_policy, storage_runtime_state, StorageRuntimeState, StorageWorkers, WriteMode,
};

/// A remote root that fails store construction with a named error after
/// the owner has accepted a policy: an empty `gs` bucket.
const REMOTE_ROOT: &str = "gs:///missing-bucket/root";

const N_SAMPLES: usize = 20;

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

/// The owner must still be `Unconfigured`: nothing the failed step did may
/// accept a policy or build a runtime.
fn assert_owner_unconfigured(site: &str) {
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "{site} must leave the owner unconfigured"
    );
}

// ---------------------------------------------------------------------------
// Fixture: a synthetic PLINK triplet large enough to outlive the resource
// profiler's sampling warm-up, so the time-series step observes an actual
// write attempt (a too-fast run collects no samples and skips it).
// ---------------------------------------------------------------------------

struct PlinkFixture {
    root: PathBuf,
    bed: String,
    bim: String,
    fam: String,
    working_dir: String,
}

/// `.bed` packs 2 bits per sample, sample `i` in bits `2i..2i+1`, LSB-first,
/// with PLINK's codes `0b00` hom-A1, `0b01` missing, `0b10` het, `0b11`
/// hom-A2 (A1 = ALT under the default no-reference orientation).
fn pack_variant(codes: &[u8; N_SAMPLES]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(N_SAMPLES.div_ceil(4));
    for chunk in codes.chunks(4) {
        let mut byte = 0u8;
        for (i, code) in chunk.iter().enumerate() {
            byte |= code << (2 * i);
        }
        bytes.push(byte);
    }
    bytes
}

impl PlinkFixture {
    fn build(tag: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "empiroar-convert-policy-{}-{}",
            tag,
            std::process::id()
        ));
        fs::create_dir_all(&root).expect("fixture root");

        let bed_path = root.join("fixture.bed");
        let bim_path = root.join("fixture.bim");
        let fam_path = root.join("fixture.fam");

        let mut bed = File::create(&bed_path).expect("bed");
        bed.write_all(&[0x6c, 0x1b, 0x01]).expect("bed magic");
        for v in 0..50_000u32 {
            let mut codes = [0u8; N_SAMPLES];
            for (i, code) in codes.iter_mut().enumerate() {
                // Nonlinear in sample index so genotypes are not collinear
                // with the variant order; every call class appears.
                let mixed = v.wrapping_mul(0x9E3779B9) ^ ((i as u32).wrapping_mul(0x85EBCA6B));
                *code = match mixed.count_ones() % 4 {
                    0 => 0b00,
                    1 => 0b10,
                    2 => 0b11,
                    _ => 0b01,
                };
            }
            bed.write_all(&pack_variant(&codes)).expect("bed row");
        }
        drop(bed);

        let mut bim = File::create(&bim_path).expect("bim");
        for v in 0..50_000u32 {
            let chrom = if v < 25_000 { "chr1" } else { "chr2" };
            let pos = 1000 + v % 25_000;
            writeln!(bim, "{chrom}\t{chrom}:{pos}:A:G\t0\t{pos}\tG\tA").expect("bim row");
        }
        drop(bim);

        let mut fam = File::create(&fam_path).expect("fam");
        for i in 0..N_SAMPLES {
            writeln!(fam, "FAM1\tS{i:02}\t0\t0\t0\t-9").expect("fam row");
        }
        drop(fam);

        let working_dir = root.join("work");
        fs::create_dir_all(&working_dir).expect("working dir");

        PlinkFixture {
            bed: bed_path.to_string_lossy().into_owned(),
            bim: bim_path.to_string_lossy().into_owned(),
            fam: fam_path.to_string_lossy().into_owned(),
            working_dir: working_dir.to_string_lossy().into_owned(),
            root,
        }
    }
}

/// A structurally complete [`ConvertConfig`] with the caller's paths and
/// thread count. There is no storage-budget argument to pass: the config
/// describes the conversion, and remote I/O consumes the policy the
/// composition root accepted.
fn convert_config(
    fixture: &PlinkFixture,
    from: ConvertInputFormat,
    to: ConvertOutputFormat,
    output: &str,
    num_threads: usize,
) -> ConvertConfig {
    ConvertConfig {
        input_path: None,
        concat_samples: Vec::new(),
        concat_outer: false,
        bed_path: Some(fixture.bed.clone()),
        bim_path: Some(fixture.bim.clone()),
        fam_path: Some(fixture.fam.clone()),
        bed_glob: None,
        from,
        to,
        output_path: output.to_string(),
        chromosomes: None,
        num_threads,
        rows_per_batch: 1000,
        batches_per_file: 4,
        genotype_compression: GenotypeColumnCompression::default(),
        description: "convert storage-policy fixture".to_string(),
        write_mode: WriteMode::Overwrite,
        backup_metadata: false,
        variant_list_file: None,
        min_mac: None,
        max_mac: None,
        min_maf: None,
        max_maf: None,
        max_missingness: None,
        min_hwe_pvalue: None,
        filter_sample_set_file: None,
        exclude_sample_set_file: None,
        working_dir: fixture.working_dir.clone(),
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 0.1,
        resource_profile_output_timeseries: None,
        layout_optimization: empiroar_convert::optimize_layout::LayoutOptimization::Disabled,
        reference_path: None,
        reference_unaligned_variants: empiroar_core::ReferenceUnalignedVariants::Keep,
        bim_ref_allele: empiroar_core::BimRefAllele::Unknown,
        ref_from_id: false,
        embed_variant_qc: false,
        embed_variant_qc_hwe: false,
        hard_calls: None,
        vcf: VcfIngestSettings::default(),
        bgen: BgenIngestSettings::default(),
        bgen_export: Default::default(),
        pgen: PgenIngestSettings::default(),
        trees: Default::default(),
    }
}

/// Overwrite the triplet legs/glob/format fields a step is actually about;
/// every other field keeps the shared inert shape.
fn with_plink_inputs(mut config: ConvertConfig, bed: &str, bim: &str, fam: &str) -> ConvertConfig {
    config.bed_path = Some(bed.to_string());
    config.bim_path = Some(bim.to_string());
    config.fam_path = Some(fam.to_string());
    config
}

#[test]
fn convert_remote_paths_consume_the_accepted_policy() {
    let fixture = PlinkFixture::build("main");
    let selected = settings_budget(
        5,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );

    // ------------------------------------------------------------------
    // Local setup-free: a full local PLINK→roar run succeeds with nothing
    // accepted and no runtime constructed. Its output doubles as the local
    // input of the roar-family steps below.
    // ------------------------------------------------------------------
    let local_output = fixture.root.join("out_local");
    let config = convert_config(
        &fixture,
        ConvertInputFormat::Plink,
        ConvertOutputFormat::Roar,
        local_output.to_str().expect("utf8"),
        8,
    );
    execute_plink_conversion(config).expect("the local fixture run must succeed");
    assert_owner_unconfigured("the local convert run");
    let roar_input = local_output.to_string_lossy().into_owned();

    // ------------------------------------------------------------------
    // A remote resource-profile time series behind an otherwise local run:
    // the write is best-effort, so the run still succeeds, and with
    // nothing accepted the owner stays Unconfigured — the time-series
    // backend creation is refused before it could accept or install
    // anything. The fixture is sized so the profiler collects samples and
    // the time-series path is actually reached.
    // ------------------------------------------------------------------
    let local_output = fixture.root.join("out_local_remote_ts");
    let mut config = convert_config(
        &fixture,
        ConvertInputFormat::Plink,
        ConvertOutputFormat::Roar,
        local_output.to_str().expect("utf8"),
        8,
    );
    config.resource_profile_enabled = true;
    config.resource_profile_interval_seconds = 0.1;
    config.resource_profile_output_timeseries =
        Some("gs:///missing-bucket/timeseries.parquet".to_string());
    execute_plink_conversion(config)
        .expect("the local run succeeds; the failed time-series write is best-effort");
    assert_owner_unconfigured("the refused remote time-series write");

    // ------------------------------------------------------------------
    // Unconfigured remote paths: every site fails with the named
    // PolicyNotAccepted diagnosis — naming the composition-root remedy —
    // before any store is constructed (the empty-bucket store error must
    // not surface), and installs nothing.
    // ------------------------------------------------------------------
    // The `--bed-glob` listing.
    let mut config = convert_config(
        &fixture,
        ConvertInputFormat::Plink,
        ConvertOutputFormat::Roar,
        "/unused-local-output",
        8,
    );
    config.bed_path = None;
    config.bim_path = None;
    config.fam_path = None;
    config.bed_glob = Some("gs:///missing-bucket/*.bed".to_string());
    let error = execute_plink_conversion(config)
        .expect_err("an unconfigured bed-glob listing must fail before the run");
    assert_policy_not_accepted(&*error, "the --bed-glob listing");

    // The remote staging of the PLINK legs.
    let config = with_plink_inputs(
        convert_config(
            &fixture,
            ConvertInputFormat::Plink,
            ConvertOutputFormat::Roar,
            "/unused-local-output",
            8,
        ),
        "gs:///missing-bucket/x.bed",
        "gs:///missing-bucket/x.bim",
        "gs:///missing-bucket/x.fam",
    );
    let error = execute_plink_conversion(config)
        .expect_err("unconfigured remote staging must fail before the run");
    assert_policy_not_accepted(&*error, "the remote PLINK leg staging");

    // The VCF ingest input backend.
    let mut config = convert_config(
        &fixture,
        ConvertInputFormat::Vcf,
        ConvertOutputFormat::Roar,
        "/unused-local-output",
        8,
    );
    config.vcf = VcfIngestSettings {
        input: Some("gs:///missing-bucket/prefix-*.vcf".to_string()),
        ..Default::default()
    };
    let error = execute_vcf_conversion(config)
        .expect_err("an unconfigured VCF input must fail at the backend creation");
    assert_policy_not_accepted(&*error, "the VCF ingest input backend");

    // The BGEN ingest input backend, same shape.
    let mut config = convert_config(
        &fixture,
        ConvertInputFormat::Bgen,
        ConvertOutputFormat::Roar,
        "/unused-local-output",
        8,
    );
    config.bgen = BgenIngestSettings {
        input: Some("gs:///missing-bucket/prefix-*.bgen".to_string()),
        ..Default::default()
    };
    config.hard_calls = Some(empiroar_core::hard_call_rule::HardCallChoice::Probability {
        min_probability: 0.9,
    });
    let error = execute_bgen_conversion(config)
        .expect_err("an unconfigured BGEN input must fail at the backend creation");
    assert_policy_not_accepted(&*error, "the BGEN ingest input backend");

    // The PGEN ingest input backend, same shape.
    let mut config = convert_config(
        &fixture,
        ConvertInputFormat::Pgen,
        ConvertOutputFormat::Roar,
        "/unused-local-output",
        8,
    );
    config.pgen = PgenIngestSettings {
        input: Some("gs:///missing-bucket/prefix-*.pgen".to_string()),
        ..Default::default()
    };
    let error = execute_pgen_conversion(config)
        .expect_err("an unconfigured PGEN input must fail at the backend creation");
    assert_policy_not_accepted(&*error, "the PGEN ingest input backend");

    // The roar→roar output backend.
    let mut config = convert_config(
        &fixture,
        ConvertInputFormat::Roar,
        ConvertOutputFormat::Roar,
        REMOTE_ROOT,
        8,
    );
    config.input_path = Some(roar_input.clone());
    config.bed_path = None;
    config.bim_path = None;
    config.fam_path = None;
    let error = execute_roar_conversion(config)
        .expect_err("an unconfigured roar->roar output must fail before the run");
    assert_policy_not_accepted(&*error, "the roar->roar output backend");

    // The BGEN export output backend.
    let mut config = convert_config(
        &fixture,
        ConvertInputFormat::Roar,
        ConvertOutputFormat::Bgen,
        REMOTE_ROOT,
        8,
    );
    config.input_path = Some(roar_input.clone());
    config.bed_path = None;
    config.bim_path = None;
    config.fam_path = None;
    let error = execute_roar_to_bgen_export(config)
        .expect_err("an unconfigured BGEN export output must fail before the run");
    assert_policy_not_accepted(&*error, "the BGEN export output backend");

    // The PGEN export output backend, same shape.
    let mut config = convert_config(
        &fixture,
        ConvertInputFormat::Roar,
        ConvertOutputFormat::Pgen,
        REMOTE_ROOT,
        8,
    );
    config.input_path = Some(roar_input.clone());
    config.bed_path = None;
    config.bim_path = None;
    config.fam_path = None;
    let error = execute_roar_to_pgen_export(config)
        .expect_err("an unconfigured PGEN export output must fail before the run");
    assert_policy_not_accepted(&*error, "the PGEN export output backend");

    // The spooled VCF export upload: the export itself runs locally (the
    // spool is a temp file), and the upload at `finish` is the one remote
    // creation — refused before the store is constructed, after every
    // record was written.
    let mut config = convert_config(
        &fixture,
        ConvertInputFormat::Roar,
        ConvertOutputFormat::Vcf,
        "gs:///missing-bucket/export.vcf",
        8,
    );
    config.input_path = Some(roar_input.clone());
    config.bed_path = None;
    config.bim_path = None;
    config.fam_path = None;
    let error = execute_roar_to_vcf_export(config)
        .expect_err("an unconfigured VCF export upload must fail at the spooled upload");
    assert_policy_not_accepted(&*error, "the spooled VCF export upload");

    assert_owner_unconfigured("the refused remote convert sites");

    // ------------------------------------------------------------------
    // Composition-root acceptance: this test is the process's composition
    // root, so it accepts the selected policy once — creating no runtime
    // by itself — and the same remote sites then proceed past the owner and
    // die on the named empty-bucket store error, with the runtime built
    // lazily from the accepted policy. No convert call can conflict any
    // more: it makes no policy request at all.
    // ------------------------------------------------------------------
    configure_storage_policy(&selected).expect("the composition root accepts the policy");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(selected.clone()),
        "acceptance alone must not construct the runtime"
    );

    // The roar→roar output backend under the accepted policy.
    let mut config = convert_config(
        &fixture,
        ConvertInputFormat::Roar,
        ConvertOutputFormat::Roar,
        REMOTE_ROOT,
        8,
    );
    config.input_path = Some(roar_input.clone());
    config.bed_path = None;
    config.bim_path = None;
    config.fam_path = None;
    let error = execute_roar_conversion(config)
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

    // The spooled VCF export upload under the same accepted policy: the
    // upload at `finish` proceeds to the same named store error.
    let mut config = convert_config(
        &fixture,
        ConvertInputFormat::Roar,
        ConvertOutputFormat::Vcf,
        "gs:///missing-bucket/export-configured.vcf",
        8,
    );
    config.input_path = Some(roar_input);
    config.bed_path = None;
    config.bim_path = None;
    config.fam_path = None;
    let error = execute_roar_to_vcf_export(config)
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
