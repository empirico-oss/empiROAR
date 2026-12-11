//! End-to-end round-trip tests for the layout optimizer.
//!
//! Builds a synthetic `.roar` dataset, runs the convert pipeline with
//! `--optimize-layout`, then asserts that per-ancestry `and_cardinality`
//! counts on the output match the input under appropriately remapped
//! sample-set bitmaps. The optimization is a layout-only operation; bit
//! counts (which carriers exist in which sets) must be invariant.

use std::fs;

use croaring::Bitmap;
use empiroar::cli::args::{ConvertArgs, InputFormat};
use empiroar_genotype_io::genetic_entity_repo::{GenotypeRepository, ParquetGenotypeRepository};
use empiroar_genotype_io::genotype_parquet_write::GenotypeShardWriteOptions;
use empiroar_genotype_io::parquet_utils::{
    make_genotypes_schema, write_all_partitions, DatasetCodingMetadata, ParquetSerializingSource,
    SimulatedGenotypeSource,
};
use empiroar_storage::WriteMode;
use tempfile::TempDir;

use empiroar::cli::{Source, Sourced};

/// An explicit-tier resolved thread budget (the mappings take the resolved
/// `runtime.threads` shape).
fn budget(count: u32) -> Sourced<u32> {
    Sourced::new(count, Source::Explicit)
}

fn build_fixture_dataset() -> (TempDir, String) {
    let tmp = TempDir::new().expect("tmp");
    let path = tmp.path().to_str().expect("utf8").to_string();
    let source = ParquetSerializingSource::new(SimulatedGenotypeSource);
    let schema = make_genotypes_schema();
    let write_options = GenotypeShardWriteOptions {
        rows_per_batch: 5,
        batches_per_file: 2,
        ..Default::default()
    };
    write_all_partitions(
        &path,
        schema,
        &source,
        &write_options,
        1,
        "fixture",
        DatasetCodingMetadata::TIER_C,
    )
    .expect("write fixture");
    (tmp, path)
}

/// Collect the carriers-by-bitmap counts for every variant in `repo`.
/// Returns a Vec of (variant_id, hets_carriers_in_set, alt_homs_in_set,
/// missings_in_set).
fn collect_variant_counts(
    repo: &ParquetGenotypeRepository,
    sample_set: &Bitmap,
) -> Vec<(String, u64, u64, u64)> {
    let mut out = Vec::new();
    for chunk in repo.stream_variants(2048, None).expect("stream") {
        let variants = chunk.expect("decode");
        for v in variants {
            out.push((
                v.variant_id.clone(),
                v.hets.and_cardinality(sample_set),
                v.encoded_homs.and_cardinality(sample_set),
                v.missings.and_cardinality(sample_set),
            ));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// Build a bitmap of sample positions in `dataset_sample_ids` that match
/// the IDs in `sample_set_ids`. Used to express "this conceptual set of
/// individuals" in the bitmap index space of a particular dataset.
fn sample_set_bitmap(dataset_sample_ids: &[String], sample_set_ids: &[String]) -> Bitmap {
    let target: std::collections::HashSet<&str> =
        sample_set_ids.iter().map(String::as_str).collect();
    let mut b = Bitmap::new();
    for (idx, id) in dataset_sample_ids.iter().enumerate() {
        if target.contains(id.as_str()) {
            b.add(idx as u32);
        }
    }
    b
}

fn write_sample_id_file(path: &std::path::Path, ids: &[&str]) {
    let mut contents = String::new();
    for id in ids {
        contents.push_str(id);
        contents.push('\n');
    }
    fs::write(path, contents).expect("write sample-id file");
}

#[test]
fn convert_from_roar_with_optimize_layout_preserves_per_ancestry_counts() {
    let (_input_tmp, input_path) = build_fixture_dataset();

    // Define 3 ancestries by splitting the 100 simulated samples into
    // chunks of 50 / 30 / 20.
    let ancestries: Vec<(&str, Vec<String>)> = vec![
        (
            "ancA",
            (1..=50).map(|i| format!("sample_{i}")).collect::<Vec<_>>(),
        ),
        (
            "ancB",
            (51..=80).map(|i| format!("sample_{i}")).collect::<Vec<_>>(),
        ),
        (
            "ancC",
            (81..=100)
                .map(|i| format!("sample_{i}"))
                .collect::<Vec<_>>(),
        ),
    ];

    let sample_set_tmp = TempDir::new().expect("tmp");
    let jsonl_path = sample_set_tmp.path().join("ancestries.jsonl");
    let mut jsonl_lines = Vec::new();
    for (name, ids) in &ancestries {
        let fam_path = sample_set_tmp.path().join(format!("{name}.fam"));
        let id_refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        write_sample_id_file(&fam_path, &id_refs);
        jsonl_lines.push(format!(
            r#"{{"sample_set_id":"{name}","sample_set_ids":"{}"}}"#,
            fam_path.to_str().expect("utf8")
        ));
    }
    fs::write(&jsonl_path, jsonl_lines.join("\n")).expect("write jsonl");

    let output_tmp = TempDir::new().expect("tmp");
    let output_path = output_tmp.path().to_str().expect("utf8").to_string();

    let mut args = ConvertArgs::for_plink_bed_triplet("placeholder", "b", "i", "f");
    args.bed = None;
    args.bim = None;
    args.fam = None;
    args.from = InputFormat::Roar;
    args.input = Some(input_path.clone());
    args.output = output_path.clone();
    args.optimize_layout = true;
    args.sample_set_config = Some(jsonl_path.to_str().expect("utf8").to_string());
    args.write_mode = WriteMode::Overwrite;

    let config = empiroar::cli::commands::convert_config_from_args(args, &budget(1))
        .expect("convert config");
    empiroar::cli::commands::execute_roar_conversion(config).expect("convert roar");

    // Open input and output and compare per-ancestry counts.
    let input_repo = ParquetGenotypeRepository::new(&input_path).expect("input open");
    let output_repo = ParquetGenotypeRepository::new(&output_path).expect("output open");

    // After optimization the output samples are reordered. Per the ancestry
    // assignment, samples 1..=50 sit in the first block, then 51..=80,
    // then 81..=100. Sanity-check the output sample_ids look like the
    // expected concatenation.
    let expected_output_ids: Vec<String> =
        ancestries.iter().flat_map(|(_, ids)| ids.clone()).collect();
    assert_eq!(
        output_repo.metadata.sample_ids, expected_output_ids,
        "output sample_ids must equal the concatenated ancestry blocks"
    );

    for (anc_name, anc_ids) in &ancestries {
        let in_bitmap = sample_set_bitmap(&input_repo.metadata.sample_ids, anc_ids);
        let out_bitmap = sample_set_bitmap(&output_repo.metadata.sample_ids, anc_ids);

        let in_counts = collect_variant_counts(&input_repo, &in_bitmap);
        let out_counts = collect_variant_counts(&output_repo, &out_bitmap);

        assert_eq!(
            in_counts.len(),
            out_counts.len(),
            "variant count drift for ancestry {anc_name}"
        );
        for (i, o) in in_counts.iter().zip(out_counts.iter()) {
            assert_eq!(i.0, o.0, "variant_id drift for {anc_name}");
            assert_eq!(i.1, o.1, "hets count drift for {anc_name} {}", i.0);
            assert_eq!(i.2, o.2, "alt_homs count drift for {anc_name} {}", i.0);
            assert_eq!(i.3, o.3, "missings count drift for {anc_name} {}", i.0);
        }
    }
}

/// Roar-path sibling of
/// `convert_from_plink_optimize_layout_appends_into_optimized_root`.
///
/// The roar path (`execute_roar_conversion`) has no early sample-order guard;
/// it relies solely on the CAS guard in `merge_metadata_state`. That guard
/// compares the persisted (permuted) order against the order this run is about
/// to write, so appending a second chromosome with `--optimize-layout` into an
/// already-optimized root must succeed and preserve the single permuted order.
/// A regression that started passing the raw (input) order instead of the
/// permuted order on the roar path would fail this test at the CAS guard.
#[test]
fn convert_from_roar_optimize_layout_appends_into_optimized_root() {
    let (_input_tmp, input_path) = build_fixture_dataset();

    // Two ancestries whose concatenation reorders the 100 samples: samples
    // 51..=100 precede 1..=50, guaranteeing a non-identity permutation so the
    // persisted order differs from the raw input order.
    let ancestries: Vec<(&str, Vec<String>)> = vec![
        ("late", (51..=100).map(|i| format!("sample_{i}")).collect()),
        ("early", (1..=50).map(|i| format!("sample_{i}")).collect()),
    ];

    let sample_set_tmp = TempDir::new().expect("tmp");
    let jsonl_path = sample_set_tmp.path().join("ancestries.jsonl");
    let mut jsonl_lines = Vec::new();
    for (name, ids) in &ancestries {
        let fam_path = sample_set_tmp.path().join(format!("{name}.fam"));
        let id_refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        write_sample_id_file(&fam_path, &id_refs);
        jsonl_lines.push(format!(
            r#"{{"sample_set_id":"{name}","sample_set_ids":"{}"}}"#,
            fam_path.to_str().expect("utf8")
        ));
    }
    fs::write(&jsonl_path, jsonl_lines.join("\n")).expect("write jsonl");

    let output_tmp = TempDir::new().expect("tmp");
    let output_path = output_tmp.path().to_str().expect("utf8").to_string();

    let make_config = |chromosomes: &str, write_mode: WriteMode| {
        let mut args = ConvertArgs::for_plink_bed_triplet("placeholder", "b", "i", "f");
        args.bed = None;
        args.bim = None;
        args.fam = None;
        args.from = InputFormat::Roar;
        args.input = Some(input_path.clone());
        args.output = output_path.clone();
        args.optimize_layout = true;
        args.sample_set_config = Some(jsonl_path.to_str().expect("utf8").to_string());
        args.chromosomes = Some(chromosomes.to_string());
        args.write_mode = write_mode;
        empiroar::cli::commands::convert_config_from_args(args, &budget(1)).expect("convert config")
    };

    // First writer creates the optimized root with chr1 only.
    empiroar::cli::commands::execute_roar_conversion(make_config("chr1", WriteMode::ErrorIfExists))
        .expect("convert chr1");

    // Second writer appends chr2 into the already-optimized root. The CAS guard
    // must accept the append because the persisted order equals the permuted
    // order this run writes.
    empiroar::cli::commands::execute_roar_conversion(make_config(
        "chr2",
        WriteMode::AppendSkipExisting,
    ))
    .expect("append chr2 into optimized root must succeed");

    let output_repo = ParquetGenotypeRepository::new(&output_path).expect("output open");
    let expected_opt_ids: Vec<String> =
        ancestries.iter().flat_map(|(_, ids)| ids.clone()).collect();
    assert_eq!(
        output_repo.metadata.sample_ids, expected_opt_ids,
        "appended root must retain the single permuted sample order"
    );

    let chroms: std::collections::HashSet<&str> = output_repo
        .metadata
        .file_mappings
        .iter()
        .map(|m| m.chrom.as_str())
        .collect();
    assert!(
        chroms.contains("chr1") && chroms.contains("chr2"),
        "both the initial and appended chromosomes must be present, got {chroms:?}"
    );
}

#[test]
fn convert_from_roar_optimize_layout_false_preserves_input_sample_order() {
    let (_input_tmp, input_path) = build_fixture_dataset();
    let output_tmp = TempDir::new().expect("tmp");
    let output_path = output_tmp.path().to_str().expect("utf8").to_string();

    let mut args = ConvertArgs::for_plink_bed_triplet("placeholder", "b", "i", "f");
    args.bed = None;
    args.bim = None;
    args.fam = None;
    args.from = InputFormat::Roar;
    args.input = Some(input_path.clone());
    args.output = output_path.clone();
    args.optimize_layout = false;
    args.write_mode = WriteMode::Overwrite;

    let config = empiroar::cli::commands::convert_config_from_args(args, &budget(1))
        .expect("convert config");
    empiroar::cli::commands::execute_roar_conversion(config).expect("convert roar");

    let input_repo = ParquetGenotypeRepository::new(&input_path).expect("input open");
    let output_repo = ParquetGenotypeRepository::new(&output_path).expect("output open");

    assert_eq!(
        input_repo.metadata.sample_ids, output_repo.metadata.sample_ids,
        "--optimize-layout=false must preserve the input sample order byte-for-byte"
    );
}
