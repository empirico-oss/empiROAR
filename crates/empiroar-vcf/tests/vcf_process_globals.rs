//! `--to vcf` behaviour that depends on process-global state: the cancel flag
//! and the working directory.
//!
//! Its own integration-test process, so a cancel request or a `chdir` here
//! cannot reach a test in the main `vcf` binary. Neither test below reads the
//! state the other changes: the cancel test uses absolute paths, and the
//! working-directory test never reaches a cancel checkpoint.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_genotype_io::parquet_utils::{ChromosomeFileMapping, ParquetDatasetMetadata};
use empiroar_vcf::export::{VcfExportConfig, VcfExporter};
use empiroar_vcf::write::{create_variant_sink, header_from_dataset, VcfWriteOptions};

/// The flag is raised before the run. The first checkpoint is the Parquet
/// file open in the record loop, which runs after the sink has been opened and
/// its header written, so the staged file exists and the unwind must remove it.
#[test]
fn a_cancelled_export_returns_cancelled_and_leaves_no_output_or_staging_file() {
    let tmp = tempfile::tempdir().unwrap();
    let roar = tmp.path().join("in.roar");
    let mut genotype = ETXRoaringGenotype::new("chr1:100:A:G".to_string());
    genotype.hets.add(0);
    ParquetGenotypeRepository::build_dataset(&[genotype], vec!["S0".into(), "S1".into()])
        .output_path(roar.to_str().unwrap())
        .build()
        .expect("build roar dataset");
    let out_dir = tmp.path().join("out");
    std::fs::create_dir(&out_dir).unwrap();

    empiroar_core::cancel::request_cancel();
    let result = VcfExporter::new(VcfExportConfig {
        input_path: roar.to_str().unwrap().to_string(),
        output_path: out_dir.join("x.vcf.gz").to_str().unwrap().to_string(),
        num_threads: 1,
        ..Default::default()
    })
    .execute();
    empiroar_core::cancel::reset_cancel();

    let err = result.expect_err("a cancelled export must fail");
    assert!(
        empiroar_core::cancel::is_cancelled_message(&err.to_string()),
        "{err}"
    );
    assert_eq!(std::fs::read_dir(&out_dir).unwrap().count(), 0);
}

/// A bare file name has an empty parent; the staging file must land in the
/// working directory, the same filesystem as the output.
#[test]
fn a_bare_file_name_is_staged_and_published_in_the_working_directory() {
    let tmp = tempfile::tempdir().unwrap();
    std::env::set_current_dir(tmp.path()).unwrap();
    let metadata = ParquetDatasetMetadata {
        total_sample_count: 1,
        total_entity_count: 1,
        sample_ids: vec!["S0".to_string()],
        description: "test".to_string(),
        file_mappings: vec![ChromosomeFileMapping {
            chrom: "chr1".to_string(),
            min_pos: 100,
            max_pos: 100,
            file_path: "chrom=chr1/part-0.parquet".to_string(),
            row_count: 1,
        }],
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
    };
    let header =
        header_from_dataset(&metadata, &metadata.sample_ids, &VcfWriteOptions::default()).unwrap();

    let mut sink = create_variant_sink("bare.vcf", &VcfWriteOptions::default()).unwrap();
    sink.write_header(&header).unwrap();
    sink.finish().unwrap();

    let names: Vec<_> = std::fs::read_dir(tmp.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(names, ["bare.vcf"]);
}
