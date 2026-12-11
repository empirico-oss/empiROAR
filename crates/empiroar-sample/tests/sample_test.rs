//! End-to-end tests for `empiroar experimental sample` (ROAR -> sampled ROAR).
//!
//! Builds a multi-chromosome ROAR fixture, runs `run_sample` in both modes,
//! and asserts reproducibility, exact/approximate counts, genome-wide
//! chromosome coverage, and the recorded `SampleProvenance`.

use std::collections::HashSet;
use std::error::Error;

use croaring::Bitmap;
use tempfile::TempDir;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_genotype_io::genotype_parquet_write::GenotypeColumnCompression;
use empiroar_sample::{run_sample, SampleConfig};
use empiroar_storage::WriteMode;
use empiroar_variant_ops::variant_filter::FilteredDatasetMetadata;

/// A minimal genotype with a couple of carriers so QC-style stats are non-empty.
fn genotype(variant_id: &str) -> ETXRoaringGenotype {
    let mut hets = Bitmap::new();
    hets.add(0);
    hets.add(1);
    let mut hom_alt = Bitmap::new();
    hom_alt.add(2);
    ETXRoaringGenotype::from_bitmaps(
        variant_id.to_string(),
        hets,
        hom_alt,
        Bitmap::new(),
        empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
    )
}

/// Build a ROAR fixture with `per_chrom` variants on each of chr1 and chr2.
fn build_fixture(per_chrom: usize) -> Result<(TempDir, String), Box<dyn Error>> {
    let sample_ids: Vec<String> = (0..8).map(|i| format!("s{i}")).collect();
    let mut genotypes = Vec::new();
    for chrom in ["chr1", "chr2"] {
        for i in 0..per_chrom {
            let pos = (i + 1) * 100;
            genotypes.push(genotype(&format!("{chrom}:{pos}:A:G")));
        }
    }
    let temp_dir = TempDir::new()?;
    let dataset_path = temp_dir.path().join("input.roar");
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(dataset_path.to_str().unwrap())
        .description("sample fixture")
        .rows_per_batch(16)
        .batches_per_file(4)
        .threads(1)
        .build()?;
    Ok((temp_dir, dataset_path.to_string_lossy().to_string()))
}

fn base_config(input: &str, output: &str) -> SampleConfig {
    SampleConfig {
        input_path: input.to_string(),
        output_path: output.to_string(),
        count: None,
        fraction: None,
        seed: 0,
        num_threads: 2,
        description: "sampled".to_string(),
        rows_per_batch: 16,
        batches_per_file: 4,
        genotype_compression: GenotypeColumnCompression::default(),
        write_mode: WriteMode::ErrorIfExists,
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
    }
}

/// Read the persisted variant ids from a sampled ROAR output.
fn output_variant_ids(path: &str) -> Result<HashSet<String>, Box<dyn Error>> {
    let repo = ParquetGenotypeRepository::new(path)?;
    let genotypes = repo.query().all_variants(1000).collect_all()?;
    Ok(genotypes.into_iter().map(|g| g.variant_id).collect())
}

fn read_provenance(path: &str) -> Result<FilteredDatasetMetadata, Box<dyn Error>> {
    let bytes = std::fs::read(std::path::Path::new(path).join("metadata.json"))?;
    Ok(serde_json::from_slice(&bytes)?)
}

#[test]
fn count_mode_selects_exact_count_reproducibly() {
    let (input_dir, input) = build_fixture(50).expect("fixture");
    let out_a = input_dir.path().join("out_a.roar");
    let out_b = input_dir.path().join("out_b.roar");

    let mut cfg = base_config(&input, out_a.to_str().unwrap());
    cfg.count = Some(30);
    cfg.seed = 7;
    run_sample(cfg).expect("count run a");

    let mut cfg_b = base_config(&input, out_b.to_str().unwrap());
    cfg_b.count = Some(30);
    cfg_b.seed = 7;
    run_sample(cfg_b).expect("count run b");

    let ids_a = output_variant_ids(out_a.to_str().unwrap()).expect("ids a");
    let ids_b = output_variant_ids(out_b.to_str().unwrap()).expect("ids b");
    assert_eq!(ids_a.len(), 30, "exact count");
    assert_eq!(ids_a, ids_b, "same seed must reproduce the same selection");
}

#[test]
fn count_mode_different_seed_differs() {
    let (input_dir, input) = build_fixture(50).expect("fixture");
    let out_a = input_dir.path().join("seed1.roar");
    let out_b = input_dir.path().join("seed2.roar");

    let mut cfg = base_config(&input, out_a.to_str().unwrap());
    cfg.count = Some(30);
    cfg.seed = 1;
    run_sample(cfg).expect("seed1");

    let mut cfg_b = base_config(&input, out_b.to_str().unwrap());
    cfg_b.count = Some(30);
    cfg_b.seed = 2;
    run_sample(cfg_b).expect("seed2");

    let ids_a = output_variant_ids(out_a.to_str().unwrap()).expect("ids a");
    let ids_b = output_variant_ids(out_b.to_str().unwrap()).expect("ids b");
    assert_ne!(ids_a, ids_b, "different seeds should differ");
}

#[test]
fn count_mode_covers_all_chromosomes_and_records_provenance() {
    let (input_dir, input) = build_fixture(100).expect("fixture");
    let out = input_dir.path().join("cov.roar");

    let mut cfg = base_config(&input, out.to_str().unwrap());
    cfg.count = Some(60);
    cfg.seed = 42;
    run_sample(cfg).expect("count run");

    let metadata = read_provenance(out.to_str().unwrap()).expect("metadata");
    let provenance = metadata
        .sample_provenance
        .expect("sample provenance present");
    assert_eq!(provenance.mode, "count");
    assert_eq!(provenance.seed, 42);
    assert_eq!(provenance.requested_count, Some(60));
    assert_eq!(provenance.selected_count, 60);
    assert_eq!(provenance.total_variants, 200);
    // Both chromosomes must be represented in a genome-wide random draw.
    assert!(provenance.selected_by_chrom.contains_key("chr1"));
    assert!(provenance.selected_by_chrom.contains_key("chr2"));
    let sum: usize = provenance.selected_by_chrom.values().sum();
    assert_eq!(sum, 60, "per-chrom counts sum to the selected total");
}

#[test]
fn count_mode_caps_at_total_when_requested_exceeds_available() {
    let (input_dir, input) = build_fixture(10).expect("fixture");
    let out = input_dir.path().join("all.roar");

    let mut cfg = base_config(&input, out.to_str().unwrap());
    cfg.count = Some(1000);
    run_sample(cfg).expect("count run");

    let ids = output_variant_ids(out.to_str().unwrap()).expect("ids");
    assert_eq!(ids.len(), 20, "cannot select more than the 20 available");
}

#[test]
fn fraction_mode_is_reproducible_and_roughly_calibrated() {
    let (input_dir, input) = build_fixture(500).expect("fixture");
    let out_a = input_dir.path().join("frac_a.roar");
    let out_b = input_dir.path().join("frac_b.roar");

    let mut cfg = base_config(&input, out_a.to_str().unwrap());
    cfg.fraction = Some(0.3);
    cfg.seed = 11;
    run_sample(cfg).expect("frac a");

    let mut cfg_b = base_config(&input, out_b.to_str().unwrap());
    cfg_b.fraction = Some(0.3);
    cfg_b.seed = 11;
    run_sample(cfg_b).expect("frac b");

    let ids_a = output_variant_ids(out_a.to_str().unwrap()).expect("ids a");
    let ids_b = output_variant_ids(out_b.to_str().unwrap()).expect("ids b");
    assert_eq!(ids_a, ids_b, "same seed reproduces the fraction sample");

    let rate = ids_a.len() as f64 / 1000.0;
    assert!(
        (rate - 0.3).abs() < 0.05,
        "empirical keep rate {rate} far from p=0.3"
    );

    let metadata = read_provenance(out_a.to_str().unwrap()).expect("metadata");
    let provenance = metadata.sample_provenance.expect("provenance");
    assert_eq!(provenance.mode, "fraction");
    assert_eq!(provenance.requested_fraction, Some(0.3));
    assert_eq!(provenance.total_variants, 1000);
    assert_eq!(provenance.selected_count, ids_a.len());
}
