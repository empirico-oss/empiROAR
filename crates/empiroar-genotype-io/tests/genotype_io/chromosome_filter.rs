// Included into `genetic_entity_repo_test`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.
/// chr1 twice, chr2 and chr3 once each, one parquet file per variant, so chr1
/// spans two partitions.
fn build_three_chromosome_dataset() -> (TempDir, String) {
    let temp_dir = TempDir::new().expect("Failed to create temp dir");
    let path = temp_dir.path().join("three_chrom.roar");
    let genotypes: Vec<ETXRoaringGenotype> =
        ["chr1:100:A:G", "chr1:200:C:T", "chr2:50:G:A", "chr3:10:T:C"]
            .iter()
            .map(|id| ETXRoaringGenotype::new(id.to_string()))
            .collect();
    let sample_ids: Vec<String> = (0..4).map(|i| format!("S{i}")).collect();
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(path.to_str().unwrap())
        .description("chromosome subset test")
        .rows_per_batch(1)
        .batches_per_file(1)
        .build()
        .expect("build dataset");
    (temp_dir, path.to_str().unwrap().to_string())
}

fn streamed_variant_ids(repo: &ParquetGenotypeRepository) -> Vec<String> {
    let mut ids: Vec<String> = repo
        .stream_variants(0, None)
        .expect("stream")
        .flat_map(|batch| batch.expect("batch"))
        .map(|g| g.variant_id)
        .collect();
    ids.sort();
    ids
}

#[test]
fn retain_chromosomes_keeps_every_partition_of_each_requested_chromosome() {
    let (_tmp, path) = build_three_chromosome_dataset();
    let mut repo = ParquetGenotypeRepository::new(&path).expect("open");

    repo.retain_chromosomes(Some(&["chr1".to_string(), "chr3".to_string()]))
        .expect("retain");

    let mut chroms: Vec<&str> = repo
        .metadata
        .file_mappings
        .iter()
        .map(|m| m.chrom.as_str())
        .collect();
    chroms.sort();
    assert_eq!(chroms, vec!["chr1", "chr1", "chr3"]);
    let mut map_keys: Vec<&String> = repo.chrom_file_map.keys().collect();
    map_keys.sort();
    assert_eq!(map_keys, vec!["chr1", "chr3"]);
    assert_eq!(repo.metadata.total_entity_count, 3);
    assert_eq!(
        streamed_variant_ids(&repo),
        vec!["chr1:100:A:G", "chr1:200:C:T", "chr3:10:T:C"]
    );
}

#[test]
fn retain_chromosomes_without_a_subset_keeps_the_whole_dataset() {
    let (_tmp, path) = build_three_chromosome_dataset();
    let mut repo = ParquetGenotypeRepository::new(&path).expect("open");
    let before = repo.metadata.file_mappings.clone();

    repo.retain_chromosomes(None).expect("no subset");
    repo.retain_chromosomes(Some(&[])).expect("empty subset");

    assert_eq!(repo.metadata.file_mappings, before);
    assert_eq!(repo.metadata.total_entity_count, 4);
}

#[test]
fn retain_chromosomes_matching_nothing_names_requested_and_available() {
    let (_tmp, path) = build_three_chromosome_dataset();
    let mut repo = ParquetGenotypeRepository::new(&path).expect("open");

    let err = repo
        .retain_chromosomes(Some(&["chrY".to_string()]))
        .expect_err("no requested chromosome is present")
        .to_string();

    assert_eq!(
        err,
        "--chromosomes: 'chrY' is not in the dataset. \
         Dataset chromosomes: chr1, chr2, chr3."
    );
}

#[test]
fn retain_chromosomes_errors_when_any_requested_chromosome_is_absent() {
    let (_tmp, path) = build_three_chromosome_dataset();
    let mut repo = ParquetGenotypeRepository::new(&path).expect("open");
    let before = repo.metadata.file_mappings.clone();

    let err = repo
        .retain_chromosomes(Some(&["chr1".to_string(), "chrY".to_string()]))
        .expect_err("chrY is absent")
        .to_string();

    assert!(err.contains("'chrY'"), "{err}");
    assert_eq!(repo.metadata.file_mappings, before, "repo left untouched");
}

#[test]
fn retain_chromosomes_accepts_bare_spellings() {
    let (_tmp, path) = build_three_chromosome_dataset();
    let mut repo = ParquetGenotypeRepository::new(&path).expect("open");

    repo.retain_chromosomes(Some(&["3".to_string()]))
        .expect("bare 3 names chr3");

    assert_eq!(streamed_variant_ids(&repo), vec!["chr3:10:T:C"]);
}
