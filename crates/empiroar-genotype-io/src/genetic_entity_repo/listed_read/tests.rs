//! `ParquetGenotypeRepository::read_listed_variants`: the planned read the row
//! exporters share when `--variant-list` is given.
//!
//! The fixture is one chromosome in one parquet file of one-variant row groups,
//! plus a second chromosome in its own file, so that file pruning, row-group
//! pruning and the id `RowFilter` can each be told apart from a full scan.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use empiroar_core::genetic_utils::ETXRoaringGenotype;

use super::ParquetGenotypeRepository;

const SAMPLES: usize = 4;

fn variant_ids() -> Vec<String> {
    let mut ids: Vec<String> = (1..=6).map(|i| format!("chr1:{}:A:G", i * 100)).collect();
    ids.push("chr2:50:C:T".to_string());
    ids
}

/// Variant `i` is het in sample `i % SAMPLES`, so a row's genotype identifies it.
fn build_roar(dir: &Path) -> String {
    let ids = variant_ids();
    let genotypes: Vec<ETXRoaringGenotype> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| {
            let mut genotype = ETXRoaringGenotype::new(id.clone());
            genotype.hets.add((i % SAMPLES) as u32);
            genotype
        })
        .collect();
    let roar = dir.join("listed.roar");
    // One row group per variant, all of chr1 in one file.
    ParquetGenotypeRepository::build_dataset(
        &genotypes,
        (0..SAMPLES).map(|i| format!("S{i}")).collect(),
    )
    .output_path(roar.to_str().unwrap())
    .description("listed read test")
    .rows_per_batch(1)
    .batches_per_file(100)
    .build()
    .expect("build roar dataset");
    roar.to_str().unwrap().to_string()
}

fn set(ids: &[&str]) -> HashSet<String> {
    ids.iter().map(|id| id.to_string()).collect()
}

fn read(repo: &ParquetGenotypeRepository, ids: &HashSet<String>) -> Vec<(String, u32)> {
    repo.read_listed_variants(ids)
        .expect("plan the listed read")
        .flat_map(|rows| rows.expect("decode a planned row group"))
        .map(|row| {
            let het = row.genotype().hets.iter().next().expect("one het sample");
            (row.metadata().id.clone(), het)
        })
        .collect()
}

#[test]
fn a_listed_read_returns_only_the_listed_rows_with_their_genotypes() {
    let dir = tempfile::tempdir().unwrap();
    let repo = ParquetGenotypeRepository::new(build_roar(dir.path())).unwrap();

    let got = read(
        &repo,
        &set(&["chr1:500:A:G", "chr1:200:A:G", "chr2:50:C:T"]),
    );

    // Dataset order, not list order, and the genotype is the stored one.
    assert_eq!(
        got,
        vec![
            ("chr1:200:A:G".to_string(), 1),
            ("chr1:500:A:G".to_string(), 0),
            ("chr2:50:C:T".to_string(), 2),
        ]
    );
}

#[test]
fn a_listed_read_carries_the_stored_locus_and_alleles() {
    let dir = tempfile::tempdir().unwrap();
    let repo = ParquetGenotypeRepository::new(build_roar(dir.path())).unwrap();

    let rows: Vec<_> = repo
        .read_listed_variants(&set(&["chr1:300:A:G"]))
        .unwrap()
        .flat_map(|rows| rows.unwrap())
        .collect();

    let metadata = rows[0].metadata();
    assert_eq!(
        (
            metadata.chrom.as_str(),
            metadata.pos,
            metadata.ref_allele.as_str(),
            metadata.alt_allele.as_str()
        ),
        ("chr1", 300, "A", "G")
    );
}

/// The point of the change: a lone lead variant must cost one row group, not the
/// partition it lives in.
#[test]
fn a_single_listed_variant_plans_a_single_row_group() {
    let dir = tempfile::tempdir().unwrap();
    let repo = ParquetGenotypeRepository::new(build_roar(dir.path())).unwrap();

    let ids = set(&["chr1:400:A:G"]);
    let reader = repo.read_listed_variants(&ids).unwrap();

    assert_eq!(reader.blocks.len(), 1);
}

#[test]
fn a_list_naming_nothing_the_dataset_holds_plans_no_read() {
    let dir = tempfile::tempdir().unwrap();
    let repo = ParquetGenotypeRepository::new(build_roar(dir.path())).unwrap();

    // `1:100:A:G` is the right variant in the wrong chromosome spelling.
    let ids = set(&["1:100:A:G", "chr9:1:A:G"]);
    let reader = repo.read_listed_variants(&ids).unwrap();

    assert_eq!(reader.blocks.len(), 0);
    assert_eq!(reader.count(), 0);
}

/// A listed position that holds a different variant must not be exported: the
/// plan prunes by position, the id decides.
#[test]
fn a_listed_locus_with_other_alleles_is_not_returned() {
    let dir = tempfile::tempdir().unwrap();
    let repo = ParquetGenotypeRepository::new(build_roar(dir.path())).unwrap();

    assert!(read(&repo, &set(&["chr1:300:A:T"])).is_empty());
}

#[test]
fn an_id_without_a_position_does_not_disable_partition_pruning() {
    let dir = tempfile::tempdir().unwrap();
    let roar = build_roar(dir.path());
    let repo = ParquetGenotypeRepository::new(&roar).unwrap();
    for mapping in repo
        .metadata
        .file_mappings
        .iter()
        .filter(|m| m.chrom == "chr2")
    {
        fs::write(Path::new(&roar).join(&mapping.file_path), b"not parquet").unwrap();
    }

    let ids = set(&["rs12345", "chr1:100:A:G"]);
    let mut reader = repo.read_listed_variants(&ids).unwrap();
    let got: Vec<_> = reader.by_ref().flat_map(|rows| rows.unwrap()).collect();

    assert_eq!(got.len(), 1);
    assert_eq!(got[0].metadata().id, "chr1:100:A:G");
    assert_eq!(reader.warn_unmatched(), 1);
}

#[test]
fn the_first_variant_id_is_the_first_of_the_first_partition() {
    let dir = tempfile::tempdir().unwrap();
    let repo = ParquetGenotypeRepository::new(build_roar(dir.path())).unwrap();

    assert_eq!(
        repo.first_variant_id().unwrap().as_deref(),
        Some("chr1:100:A:G")
    );
}
