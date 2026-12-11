fn write_chrom_dir_metadata(temp_dir: &TempDir) -> PathBuf {
    let metadata_path = temp_dir.path().join("metadata.json");
    let mut file = File::create(&metadata_path).unwrap();
    file.write_all(
        br#"{
        "total_sample_count": 100,
        "total_entity_count": 10,
        "sample_ids": ["sample_1", "sample_2", "sample_3"],
        "description": "chrom= overlap fixture",
        "file_mappings": [
            {
                "chrom": "chr1",
                "file_path": "chrom=chr1/part-0000.parquet",
                "min_pos": 1000,
                "max_pos": 2000
            }
        ]
    }"#,
    )
    .unwrap();
    metadata_path
}

/// Sharded overwrite of the genotype root deletes `chrom=<C>/` before that
/// chromosome is decoded. The run must refuse and leave the shard bytes.
#[test]
fn sharded_overwrite_of_the_genotype_root_leaves_shard_bytes() {
    let temp_dir = tempfile::Builder::new()
        .prefix("test_ld_overlap")
        .tempdir()
        .unwrap();
    let chrom_dir = temp_dir.path().join("chrom=chr1");
    std::fs::create_dir(&chrom_dir).unwrap();
    let _part = create_test_parquet_file_at(&chrom_dir, "part-0000.parquet");
    let metadata = write_chrom_dir_metadata(&temp_dir);
    let root = temp_dir.path();
    let before_meta = std::fs::read(&metadata).unwrap();
    let before_part = std::fs::read(chrom_dir.join("part-0000.parquet")).unwrap();

    let config = LDConfig {
        window_kb: 100,
        ld_window: 10,
        window_r2: Some(0.1),
        num_threads: 1,
        metrics: LdMetrics::R2,
        partition_shard_rows: 1_000,
        write_mode: WriteMode::Overwrite,
        ..LDConfig::default()
    };
    let error = calculate_ld_from_parquet(root, config, root)
        .expect_err("an output that is the genotype root must be refused");
    let message = error.to_string();
    assert!(
        message.starts_with("refusing to write output onto the input tree at "),
        "{message}"
    );
    assert!(
        !message.contains("failed to resolve"),
        "{message}"
    );
    assert_eq!(std::fs::read(&metadata).unwrap(), before_meta);
    assert_eq!(
        std::fs::read(chrom_dir.join("part-0000.parquet")).unwrap(),
        before_part
    );
}

/// A single-file output that names a genotype part deletes that part before
/// decode. The part bytes must survive the refusal.
#[test]
fn single_file_overwrite_of_a_genotype_part_leaves_part_bytes() {
    let temp_dir = tempfile::Builder::new()
        .prefix("test_ld_overlap_file")
        .tempdir()
        .unwrap();
    let part = create_test_parquet_file(&temp_dir, "chr1.parquet");
    let metadata_path = temp_dir.path().join("metadata.json");
    std::fs::write(
        &metadata_path,
        r#"{
        "total_sample_count": 100,
        "total_entity_count": 10,
        "sample_ids": ["sample_1", "sample_2", "sample_3"],
        "description": "flat overlap fixture",
        "file_mappings": [
            {
                "chrom": "1",
                "file_path": "chr1.parquet",
                "min_pos": 1000,
                "max_pos": 2000
            }
        ]
    }"#,
    )
    .unwrap();
    let before = std::fs::read(&part).unwrap();

    let config = LDConfig {
        window_kb: 100,
        ld_window: 10,
        window_r2: Some(0.1),
        num_threads: 1,
        metrics: LdMetrics::R2,
        write_mode: WriteMode::Overwrite,
        ..LDConfig::default()
    };
    let error = calculate_ld_from_parquet(temp_dir.path(), config, &part)
        .expect_err("an output that is a genotype part must be refused");
    let message = error.to_string();
    assert!(
        message.starts_with("refusing to write output onto the input tree at "),
        "{message}"
    );
    assert!(!message.contains("failed to resolve"), "{message}");
    assert_eq!(std::fs::read(&part).unwrap(), before);
}

/// Existing reporters write `dataset/ld.parquet`. That file is not a genotype
/// part, so the refuse must not treat "inside the dataset" as an overlap.
#[test]
fn single_file_inside_the_dataset_is_not_an_overlap_refusal() {
    let temp_dir = tempfile::Builder::new()
        .prefix("test_ld_inside")
        .tempdir()
        .unwrap();
    let _part = create_test_parquet_file(&temp_dir, "chr1.parquet");
    std::fs::write(
        temp_dir.path().join("metadata.json"),
        r#"{
        "total_sample_count": 100,
        "total_entity_count": 10,
        "sample_ids": ["sample_1", "sample_2", "sample_3"],
        "description": "inside-dataset fixture",
        "file_mappings": [
            {
                "chrom": "1",
                "file_path": "chr1.parquet",
                "min_pos": 1000,
                "max_pos": 2000
            }
        ]
    }"#,
    )
    .unwrap();
    let output = temp_dir.path().join("ld.parquet");
    let config = LDConfig {
        window_kb: 100,
        ld_window: 10,
        window_r2: Some(0.1),
        num_threads: 1,
        metrics: LdMetrics::R2,
        write_mode: WriteMode::Overwrite,
        ..LDConfig::default()
    };
    calculate_ld_from_parquet(temp_dir.path(), config, &output)
        .expect("a new file inside the dataset is not an overlap");
    assert!(output.is_file(), "the report file is written");
    assert!(temp_dir.path().join("chr1.parquet").is_file());
    assert!(temp_dir.path().join("metadata.json").is_file());
}
