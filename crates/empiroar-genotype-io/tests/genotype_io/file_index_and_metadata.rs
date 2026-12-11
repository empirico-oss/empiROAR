// Included into `parquet_utils_test`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

// ============================================================================
// NEW TESTS FOR MULTI-PLINK CONVERSION FUNCTIONALITY
// ============================================================================

#[test]
fn test_get_next_file_index_empty_dir() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let temp_path = temp_dir.path().to_str().unwrap();

    // Test with non-existent chromosome directory
    let next_index = parquet_utils::get_next_file_index(temp_path, "chr1")?;
    assert_eq!(
        next_index, 0,
        "Should return 0 when directory doesn't exist"
    );

    Ok(())
}

#[test]
fn test_get_next_file_index_with_existing_files() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let temp_path = temp_dir.path().to_str().unwrap();

    // Create chromosome directory
    let chrom_dir = PathBuf::from(temp_path).join("chrom=chr1");
    fs::create_dir_all(&chrom_dir)?;

    // Create some existing parquet files
    File::create(chrom_dir.join("part-0.parquet"))?;
    File::create(chrom_dir.join("part-1.parquet"))?;
    File::create(chrom_dir.join("part-2.parquet"))?;

    // Test getting next index
    let next_index = parquet_utils::get_next_file_index(temp_path, "chr1")?;
    assert_eq!(next_index, 3, "Should return 3 for next available index");

    Ok(())
}

#[test]
fn test_get_next_file_index_non_contiguous() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let temp_path = temp_dir.path().to_str().unwrap();

    // Create chromosome directory
    let chrom_dir = PathBuf::from(temp_path).join("chrom=chr1");
    fs::create_dir_all(&chrom_dir)?;

    // Create non-contiguous files (0, 2, 5)
    File::create(chrom_dir.join("part-0.parquet"))?;
    File::create(chrom_dir.join("part-2.parquet"))?;
    File::create(chrom_dir.join("part-5.parquet"))?;

    // Should return max + 1 = 6
    let next_index = parquet_utils::get_next_file_index(temp_path, "chr1")?;
    assert_eq!(next_index, 6);

    Ok(())
}

#[test]
fn test_get_next_file_index_with_other_files() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let temp_path = temp_dir.path().to_str().unwrap();

    // Create chromosome directory
    let chrom_dir = PathBuf::from(temp_path).join("chrom=chr1");
    fs::create_dir_all(&chrom_dir)?;

    // Create some parquet files and some other files
    File::create(chrom_dir.join("part-0.parquet"))?;
    File::create(chrom_dir.join("part-1.parquet"))?;
    File::create(chrom_dir.join("metadata.json"))?; // Should be ignored
    File::create(chrom_dir.join("temp.txt"))?; // Should be ignored

    let next_index = parquet_utils::get_next_file_index(temp_path, "chr1")?;
    assert_eq!(next_index, 2, "Should ignore non-parquet files");

    Ok(())
}

#[test]
fn test_read_existing_metadata_not_exists() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let temp_path = temp_dir.path().to_str().unwrap();

    // Try to read metadata that doesn't exist
    let metadata = parquet_utils::read_existing_metadata(temp_path)?;
    assert!(
        metadata.is_none(),
        "Should return None when metadata.json doesn't exist"
    );

    Ok(())
}

#[test]
fn test_read_existing_metadata_exists() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let temp_path = temp_dir.path().to_str().unwrap();

    // Create a simple metadata file
    let metadata_path = PathBuf::from(temp_path).join("metadata.json");
    let sample_metadata = parquet_utils::ParquetDatasetMetadata {
        total_sample_count: 100,
        total_entity_count: 1000,
        sample_ids: vec!["sample_1".to_string(), "sample_2".to_string()],
        description: "Test dataset".to_string(),
        file_mappings: vec![],
        roar_format_version: empiroar_core::CURRENT_ROAR_FORMAT_VERSION,
        package_version: "0.1.0".to_string(),
        last_updated_utc: "2024-01-01T00:00:00Z".to_string(),
        duration_seconds: None,
        resource_profile: None,
        reference_used: false,
        minor_allele_encoded: false,
        reference_unaligned_variants: None,
        genetic_entity_type: Default::default(),
        hard_calls: None,
    };

    let metadata_file = File::create(metadata_path)?;
    serde_json::to_writer(metadata_file, &sample_metadata).map_err(io::Error::other)?;

    // Read it back
    let loaded = parquet_utils::read_existing_metadata(temp_path)?;
    assert!(loaded.is_some());

    let metadata = loaded.unwrap();
    assert_eq!(metadata.total_sample_count, 100);
    assert_eq!(metadata.total_entity_count, 1000);
    assert_eq!(metadata.description, "Test dataset");

    Ok(())
}

fn pre_branch_metadata() -> serde_json::Value {
    serde_json::json!({
        "total_sample_count": 1,
        "total_entity_count": 0,
        "sample_ids": ["s1"],
        "description": "pre-branch",
        "file_mappings": [],
        "package_version": "0.1.0",
        "last_updated_utc": "2024-01-01T00:00:00Z"
    })
}

const LEGACY_CONVERSION_REPORT: &str = r#"{"reference_path":"ref.fa","package_version":"0.1.0","created_at_utc":"2024-01-01T00:00:00Z","report":{"kept_by_status":{},"skip_counts":{},"skipped_variants":[],"total_input":0,"total_kept":0,"total_skipped":0}}"#;

#[test]
fn test_parse_pre_branch_metadata_with_optional_fields_omitted() -> io::Result<()> {
    let cases = [
        ("default without a report", None, false, false),
        ("infer from a report", None, true, true),
        ("explicit false wins", Some(false), true, false),
    ];
    let storage = LocalStorageBackend::new();

    for (case, reference_used, has_report, expected) in cases {
        let temp_dir = tempdir()?;
        let mut json = pre_branch_metadata();
        if let Some(reference_used) = reference_used {
            json["reference_used"] = reference_used.into();
        }
        if has_report {
            fs::write(
                temp_dir.path().join("conversion_report.json"),
                LEGACY_CONVERSION_REPORT,
            )?;
        }

        let parsed = parquet_utils::parse_parquet_dataset_metadata(
            serde_json::to_vec(&json)?,
            temp_dir.path().to_str().unwrap(),
            &storage,
        )
        .unwrap_or_else(|err| panic!("{case}: {err}"));
        assert_eq!(parsed.reference_used, expected, "{case}");
        assert_eq!(parsed.duration_seconds, None, "{case}");
        assert!(parsed.resource_profile.is_none(), "{case}");
    }
    Ok(())
}

#[test]
fn test_parquet_genotype_repository_infers_reference_used_on_open() -> io::Result<()> {
    use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;

    let temp_dir = tempdir()?;
    fs::write(
        temp_dir.path().join("metadata.json"),
        serde_json::to_vec(&pre_branch_metadata())?,
    )?;
    fs::write(
        temp_dir.path().join("conversion_report.json"),
        LEGACY_CONVERSION_REPORT,
    )?;

    let repo = ParquetGenotypeRepository::new(temp_dir.path()).expect("open legacy dataset");
    assert!(
        repo.metadata.reference_used,
        "repository open path should apply reference_used inference"
    );
    Ok(())
}

#[test]
fn test_backup_metadata() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let temp_path = temp_dir.path().to_str().unwrap();

    // Create a metadata file
    let metadata_path = PathBuf::from(temp_path).join("metadata.json");
    let mut metadata_file = File::create(&metadata_path)?;
    writeln!(metadata_file, "{{\"test\": \"data\"}}")?;

    // Backup the metadata
    parquet_utils::backup_metadata(temp_path)?;

    // Check that a backup file was created
    let entries = fs::read_dir(temp_path)?;
    let backup_files: Vec<_> = entries
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.file_name().to_string_lossy().starts_with("metadata-")
                && e.file_name().to_string_lossy().ends_with(".json")
        })
        .collect();

    assert_eq!(backup_files.len(), 1, "Should have created one backup file");

    Ok(())
}

#[test]
fn test_backup_metadata_no_existing_file() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let temp_path = temp_dir.path().to_str().unwrap();

    // Backup when no metadata exists should not error
    parquet_utils::backup_metadata(temp_path)?;

    // No backup file should be created
    let entries = fs::read_dir(temp_path)?;
    let backup_files: Vec<_> = entries
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with("metadata-"))
        .collect();

    assert_eq!(
        backup_files.len(),
        0,
        "Should not create backup when original doesn't exist"
    );

    Ok(())
}

#[test]
fn test_check_position_overlaps_no_overlap() {
    // Create metadata with existing file mappings
    let metadata = parquet_utils::ParquetDatasetMetadata {
        total_sample_count: 100,
        total_entity_count: 1000,
        sample_ids: vec![],
        description: "Test".to_string(),
        file_mappings: vec![
            parquet_utils::ChromosomeFileMapping {
                chrom: "chr1".to_string(),
                min_pos: 1000,
                max_pos: 2000,
                file_path: "file1.parquet".to_string(),
                row_count: 0,
            },
            parquet_utils::ChromosomeFileMapping {
                chrom: "chr1".to_string(),
                min_pos: 3000,
                max_pos: 4000,
                file_path: "file2.parquet".to_string(),
                row_count: 0,
            },
        ],
        roar_format_version: empiroar_core::CURRENT_ROAR_FORMAT_VERSION,
        package_version: "0.1.0".to_string(),
        last_updated_utc: "2024-01-01T00:00:00Z".to_string(),
        duration_seconds: None,
        resource_profile: None,
        reference_used: false,
        minor_allele_encoded: false,
        reference_unaligned_variants: None,
        genetic_entity_type: Default::default(),
        hard_calls: None,
    };

    // Check non-overlapping range
    let has_overlap = parquet_utils::check_position_overlaps(&metadata, "chr1", 2500, 2800);
    assert!(
        !has_overlap,
        "Should not detect overlap for non-overlapping range"
    );
}

#[test]
fn test_check_position_overlaps_with_overlap() {
    // Create metadata with existing file mappings
    let metadata = parquet_utils::ParquetDatasetMetadata {
        total_sample_count: 100,
        total_entity_count: 1000,
        sample_ids: vec![],
        description: "Test".to_string(),
        file_mappings: vec![parquet_utils::ChromosomeFileMapping {
            chrom: "chr1".to_string(),
            min_pos: 1000,
            max_pos: 2000,
            file_path: "file1.parquet".to_string(),
            row_count: 0,
        }],
        roar_format_version: empiroar_core::CURRENT_ROAR_FORMAT_VERSION,
        package_version: "0.1.0".to_string(),
        last_updated_utc: "2024-01-01T00:00:00Z".to_string(),
        duration_seconds: None,
        resource_profile: None,
        reference_used: false,
        minor_allele_encoded: false,
        reference_unaligned_variants: None,
        genetic_entity_type: Default::default(),
        hard_calls: None,
    };

    // Check overlapping range
    let has_overlap = parquet_utils::check_position_overlaps(&metadata, "chr1", 1500, 2500);
    assert!(has_overlap, "Should detect overlap for overlapping range");
}

#[test]
fn test_check_position_overlaps_different_chromosome() {
    // Create metadata with chr1 mappings
    let metadata = parquet_utils::ParquetDatasetMetadata {
        total_sample_count: 100,
        total_entity_count: 1000,
        sample_ids: vec![],
        description: "Test".to_string(),
        file_mappings: vec![parquet_utils::ChromosomeFileMapping {
            chrom: "chr1".to_string(),
            min_pos: 1000,
            max_pos: 2000,
            file_path: "file1.parquet".to_string(),
            row_count: 0,
        }],
        roar_format_version: empiroar_core::CURRENT_ROAR_FORMAT_VERSION,
        package_version: "0.1.0".to_string(),
        last_updated_utc: "2024-01-01T00:00:00Z".to_string(),
        duration_seconds: None,
        resource_profile: None,
        reference_used: false,
        minor_allele_encoded: false,
        reference_unaligned_variants: None,
        genetic_entity_type: Default::default(),
        hard_calls: None,
    };

    // Check range on different chromosome
    let has_overlap = parquet_utils::check_position_overlaps(&metadata, "chr2", 1500, 2500);
    assert!(
        !has_overlap,
        "Should not detect overlap on different chromosome"
    );
}

#[test]
fn test_metadata_extended_fields() -> io::Result<()> {
    let temp_dir = tempdir()?;

    // Use simulated source to write a dataset
    let source =
        parquet_utils::ParquetSerializingSource::new(parquet_utils::SimulatedGenotypeSource);
    let schema = parquet_utils::make_genotypes_schema();

    parquet_utils::write_all_partitions(
        temp_dir.path().to_str().unwrap(),
        schema,
        &source,
        &test_write_options(5, 1),
        1,
        "Test with version",
        parquet_utils::DatasetCodingMetadata::TIER_C,
    )?;

    // Read the metadata
    let metadata_path = temp_dir.path().join("metadata.json");
    let metadata_file = File::open(metadata_path)?;
    let metadata: parquet_utils::ParquetDatasetMetadata =
        serde_json::from_reader(metadata_file).map_err(io::Error::other)?;

    // Verify extended fields are populated
    assert!(
        !metadata.package_version.is_empty(),
        "package_version should be set"
    );
    assert!(
        !metadata.last_updated_utc.is_empty(),
        "last_updated_utc should be set"
    );

    // Verify the UTC timestamp format
    assert!(
        metadata.last_updated_utc.contains("T"),
        "Should be ISO 8601 format"
    );
    assert!(
        metadata.last_updated_utc.contains("Z") || metadata.last_updated_utc.contains("+"),
        "Should include timezone info"
    );

    Ok(())
}

#[test]
fn test_write_chrom_partitions() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let temp_path = temp_dir.path().to_str().unwrap();

    // Create a simulated source
    let source =
        parquet_utils::ParquetSerializingSource::new(parquet_utils::SimulatedGenotypeSource);
    let schema = parquet_utils::make_genotypes_schema();

    // Write partitions for chr1 only, starting at index 0
    let (rows_written, files_written) = parquet_utils::write_chrom_partitions(
        temp_path,
        "chr1",
        0,
        schema.clone(),
        &source,
        &test_write_options(5, 1),
    )?;

    // Should write 10 variants for chr1
    assert_eq!(rows_written, 10);
    assert_eq!(files_written, 2); // 10 variants / 5 per batch = 2 files

    // Verify files exist
    let chrom_dir = PathBuf::from(temp_path).join("chrom=chr1");
    assert!(chrom_dir.exists());
    assert!(chrom_dir.join("part-0.parquet").exists());
    assert!(chrom_dir.join("part-1.parquet").exists());

    Ok(())
}

#[test]
fn test_write_chrom_partitions_with_offset() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let temp_path = temp_dir.path().to_str().unwrap();

    // Create chromosome directory with existing files
    let chrom_dir = PathBuf::from(temp_path).join("chrom=chr1");
    fs::create_dir_all(&chrom_dir)?;
    File::create(chrom_dir.join("part-0.parquet"))?;
    File::create(chrom_dir.join("part-1.parquet"))?;

    // Write partitions starting at index 2
    let source =
        parquet_utils::ParquetSerializingSource::new(parquet_utils::SimulatedGenotypeSource);
    let schema = parquet_utils::make_genotypes_schema();

    let (_rows, files) = parquet_utils::write_chrom_partitions(
        temp_path,
        "chr1",
        2, // Start at index 2
        schema.clone(),
        &source,
        &test_write_options(5, 1),
    )?;

    // Should create part-2.parquet and part-3.parquet
    assert!(chrom_dir.join("part-2.parquet").exists());
    assert!(chrom_dir.join("part-3.parquet").exists());
    assert_eq!(files, 2);

    Ok(())
}

#[test]
fn test_write_chrom_partitions_multiple_sources() -> io::Result<()> {
    use std::io::Write;

    let temp_dir = tempdir()?;
    let temp_path = temp_dir.path().to_str().unwrap();

    let chunk1_dir = temp_dir.path().join("chunk1");
    let chunk2_dir = temp_dir.path().join("chunk2");
    fs::create_dir_all(&chunk1_dir)?;
    fs::create_dir_all(&chunk2_dir)?;

    let bed1 = chunk1_dir.join("chunk1.bed");
    let bim1 = chunk1_dir.join("chunk1.bim");
    let fam1 = chunk1_dir.join("chunk1.fam");

    let bed2 = chunk2_dir.join("chunk2.bed");
    let bim2 = chunk2_dir.join("chunk2.bim");
    let fam2 = chunk2_dir.join("chunk2.fam");

    {
        let mut bim_file = File::create(&bim1)?;
        writeln!(bim_file, "21\tchr21:1000:A:T\t0\t1000\tA\tT")?;
        writeln!(bim_file, "21\tchr21:2000:G:C\t0\t2000\tG\tC")?;
        writeln!(bim_file, "21\tchr21:3000:C:G\t0\t3000\tC\tG")?;
    }

    {
        let mut bim_file = File::create(&bim2)?;
        writeln!(bim_file, "21\tchr21:4000:T:A\t0\t4000\tT\tA")?;
        writeln!(bim_file, "21\tchr21:5000:A:G\t0\t5000\tA\tG")?;
        writeln!(bim_file, "21\tchr21:6000:G:T\t0\t6000\tG\tT")?;
    }

    {
        let mut fam_file = File::create(&fam1)?;
        for i in 0..10 {
            writeln!(fam_file, "FAM{}\tIND{}\t0\t0\t1\t-9", i, i)?;
        }
    }

    {
        let mut fam_file = File::create(&fam2)?;
        for i in 0..10 {
            writeln!(fam_file, "FAM{}\tIND{}\t0\t0\t1\t-9", i, i)?;
        }
    }

    {
        let mut bed_file = File::create(&bed1)?;
        bed_file.write_all(&[0x6c, 0x1b, 0x01])?;
        let variant_bytes = vec![0u8; 3];
        for _ in 0..3 {
            bed_file.write_all(&variant_bytes)?;
        }
    }

    {
        let mut bed_file = File::create(&bed2)?;
        bed_file.write_all(&[0x6c, 0x1b, 0x01])?;
        let variant_bytes = vec![0u8; 3];
        for _ in 0..3 {
            bed_file.write_all(&variant_bytes)?;
        }
    }

    let schema = parquet_utils::make_genotypes_schema();

    let source1 = parquet_utils::ParquetSerializingSource::new(
        parquet_utils::PlinkGenotypeSource::new(&bed1, &bim1, &fam1)?,
    );
    let source2 = parquet_utils::ParquetSerializingSource::new(
        parquet_utils::PlinkGenotypeSource::new(&bed2, &bim2, &fam2)?,
    );

    let (rows1, files1) = parquet_utils::write_chrom_partitions(
        temp_path,
        "chr21",
        0,
        schema.clone(),
        &source1,
        &test_write_options(10, 1),
    )?;

    let next_index = parquet_utils::get_next_file_index(temp_path, "chr21")?;

    let (rows2, files2) = parquet_utils::write_chrom_partitions(
        temp_path,
        "chr21",
        next_index,
        schema.clone(),
        &source2,
        &test_write_options(10, 1),
    )?;

    assert_eq!(rows1, 3, "Chunk 1 should write 3 variants");
    assert_eq!(rows2, 3, "Chunk 2 should write 3 variants");
    assert!(files1 > 0, "Chunk 1 should create files");
    assert!(files2 > 0, "Chunk 2 should create files");

    let chrom_dir = PathBuf::from(temp_path).join("chrom=chr21");
    assert!(chrom_dir.exists(), "Chromosome directory should exist");

    let part_files: Vec<_> = fs::read_dir(&chrom_dir)?
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".parquet"))
        .collect();

    assert!(
        !part_files.is_empty(),
        "Should have at least one parquet file"
    );

    Ok(())
}
