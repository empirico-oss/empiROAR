//! Error-path tests for PLINK parsing and export.
//!
//! Covers malformed/truncated `.bed` inputs, missing companion files, invalid
//! phenotype values, and the export config's local-only guard. Every fixture is
//! a tempfile or raw bytes; no network or external services.

use std::io::Write;
use std::path::Path;

use empiroar_genotype_io::plink_export::{PlinkExportConfig, PlinkExporter};
use empiroar_genotype_io::plink_utils::{
    convert_phenotype_to_bitmaps, parse_bim_file, process_plink_specific_variants,
    process_plink_variant_batches, read_fam_file, PLINK_MAGIC,
};
use tempfile::tempdir;

fn write_bytes(path: &Path, bytes: &[u8]) {
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(bytes).unwrap();
}

#[test]
fn process_plink_variant_batches_rejects_bad_magic() {
    let dir = tempdir().unwrap();
    let bed = dir.path().join("bad.bed");
    // Wrong magic bytes, followed by one variant block for 4 individuals.
    write_bytes(&bed, &[0x00, 0x00, 0x00, 0x00]);

    let individuals = vec!["i0".to_string(), "i1".to_string()];
    let variants = vec!["v0".to_string()];
    let called = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let called_cb = std::sync::Arc::clone(&called);
    let mut cb = move |_: &[u8], _: &[String], _: &[String]| {
        called_cb.store(true, std::sync::atomic::Ordering::SeqCst);
    };
    let err = process_plink_variant_batches(&bed, &individuals, &variants, 1, &mut cb)
        .expect_err("bad magic must error");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    assert!(err.to_string().contains("Invalid PLINK file header"));
    assert!(
        !called.load(std::sync::atomic::Ordering::SeqCst),
        "callback must not run when the header is invalid"
    );
}

#[test]
fn process_plink_specific_variants_rejects_bad_magic() {
    let dir = tempdir().unwrap();
    let bed = dir.path().join("bad.bed");
    write_bytes(&bed, &[0xFF, 0xFF, 0xFF, 0x00]);

    let individuals = vec!["i0".to_string(), "i1".to_string()];
    let variants = vec!["v0".to_string()];
    let mut cb = |_: &[u8], _: &[String], _: &[String]| {};
    let err = process_plink_specific_variants(&bed, &individuals, &variants, &[0], &mut cb)
        .expect_err("bad magic must error");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    assert!(err
        .to_string()
        .contains("Invalid BED file format (wrong magic bytes)"));
}

#[test]
fn process_plink_variant_batches_truncated_body_errors() {
    let dir = tempdir().unwrap();
    let bed = dir.path().join("trunc.bed");
    // Valid magic, but zero genotype bytes for a claimed variant.
    let mut bytes = PLINK_MAGIC.to_vec();
    bytes.truncate(3);
    write_bytes(&bed, &bytes);

    // 5 individuals -> 2 bytes/variant; the file has 0 body bytes -> EOF.
    let individuals: Vec<String> = (0..5).map(|i| format!("i{i}")).collect();
    let variants = vec!["v0".to_string()];
    let mut cb = |_: &[u8], _: &[String], _: &[String]| {};
    let err = process_plink_variant_batches(&bed, &individuals, &variants, 1, &mut cb)
        .expect_err("truncated body must error");
    assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
}

#[test]
fn process_plink_specific_variants_truncated_body_errors() {
    let dir = tempdir().unwrap();
    let bed = dir.path().join("trunc2.bed");
    // Valid magic + one byte of body, but we request a variant needing 2 bytes.
    let mut bytes = PLINK_MAGIC.to_vec();
    bytes.push(0x00);
    write_bytes(&bed, &bytes);

    let individuals: Vec<String> = (0..5).map(|i| format!("i{i}")).collect();
    let variants = vec!["v0".to_string(), "v1".to_string()];
    let mut cb = |_: &[u8], _: &[String], _: &[String]| {};
    // Seek to variant index 1 (past the single body byte) -> EOF.
    let err = process_plink_specific_variants(&bed, &individuals, &variants, &[1], &mut cb)
        .expect_err("truncated body must error");
    assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
}

#[test]
fn read_fam_file_missing_file_errors() {
    let err =
        read_fam_file(Path::new("/no/such/empiroar/file.fam")).expect_err("missing fam must error");
    assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
}

#[test]
fn parse_bim_file_missing_file_errors() {
    let err = parse_bim_file(Path::new("/no/such/empiroar/file.bim"))
        .expect_err("missing bim must error");
    assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
}

#[test]
fn convert_phenotype_to_bitmaps_rejects_unexpected_value() {
    let dir = tempdir().unwrap();
    let fam = dir.path().join("data.fam");
    // FAM: FID IID PID MID SEX PHENO — read_fam_file uses column 2 (IID).
    write_bytes(&fam, b"F1 sample1 0 0 1 -9\nF2 sample2 0 0 2 -9\n");

    let pheno = dir.path().join("pheno.tsv");
    // Header + rows of "FID IID VALUE"; value 3 is out of {-9,0,1,2}.
    write_bytes(&pheno, b"FID IID PHENO\nF1 sample1 3\n");

    let err = convert_phenotype_to_bitmaps(&pheno, &fam)
        .expect_err("unexpected phenotype value must error");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    assert!(
        err.to_string().contains("Unexpected phenotype value"),
        "unexpected error: {err}"
    );
}

#[test]
fn convert_phenotype_to_bitmaps_classifies_valid_values() {
    // Positive control so the error test above is falsifiable, not vacuous.
    let dir = tempdir().unwrap();
    let fam = dir.path().join("data.fam");
    write_bytes(
        &fam,
        b"F1 sample1 0 0 1 -9\nF2 sample2 0 0 2 -9\nF3 sample3 0 0 1 -9\n",
    );
    let pheno = dir.path().join("pheno.tsv");
    // sample1 case (2), sample2 control (1), sample3 missing (0).
    write_bytes(
        &pheno,
        b"FID IID PHENO\nF1 sample1 2\nF2 sample2 1\nF3 sample3 0\n",
    );

    let bitmap = convert_phenotype_to_bitmaps(&pheno, &fam).expect("valid values must parse");
    assert!(bitmap.cases.contains(0), "sample1 (index 0) is a case");
    assert!(!bitmap.cases.contains(1), "sample2 is a control");
    assert!(bitmap.missing.contains(2), "sample3 (index 2) is missing");
}

#[test]
fn convert_phenotype_to_bitmaps_missing_fam_errors() {
    let dir = tempdir().unwrap();
    let pheno = dir.path().join("pheno.tsv");
    write_bytes(&pheno, b"FID IID PHENO\nF1 sample1 2\n");
    let err = convert_phenotype_to_bitmaps(&pheno, Path::new("/no/such/empiroar.fam"))
        .expect_err("missing fam must error");
    assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
}

#[test]
fn plink_export_rejects_gcs_output() {
    let config = PlinkExportConfig {
        input_path: "/tmp/does-not-matter".to_string(),
        output_prefix: "gs://bucket/out".to_string(),
        num_threads: 1,
        variant_list_file: None,
        min_mac: None,
        max_mac: None,
        min_maf: None,
        max_maf: None,
        max_missingness: None,
        min_hwe_pvalue: None,
        filter_sample_set_file: None,
        chromosomes: None,
    };
    let err = PlinkExporter::new(config)
        .execute()
        .expect_err("gs:// output must be rejected before any I/O");
    assert!(
        err.to_string()
            .contains("PLINK export currently supports local filesystem output only"),
        "unexpected error: {err}"
    );
}

#[test]
fn plink_export_missing_input_dataset_errors() {
    let dir = tempdir().unwrap();
    let empty = dir.path().join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    let config = PlinkExportConfig {
        input_path: empty.to_string_lossy().to_string(),
        output_prefix: dir.path().join("out").to_string_lossy().to_string(),
        num_threads: 1,
        variant_list_file: None,
        min_mac: None,
        max_mac: None,
        min_maf: None,
        max_maf: None,
        max_missingness: None,
        min_hwe_pvalue: None,
        filter_sample_set_file: None,
        chromosomes: None,
    };
    let err = PlinkExporter::new(config)
        .execute()
        .expect_err("missing input dataset must error");
    // Opening the repository fails because metadata.json is absent.
    assert!(
        err.to_string().to_lowercase().contains("metadata"),
        "unexpected error: {err}"
    );
}
