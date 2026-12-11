// Included into `parquet_utils_test`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

#[test]
fn test_write_metadata_file_incremental_merges_without_rescan() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let base_path = temp_dir.path().to_str().unwrap();

    let sample_ids = vec!["s1".to_string(), "s2".to_string()];
    let initial_mappings = vec![parquet_utils::ChromosomeFileMapping {
        chrom: "chr1".to_string(),
        min_pos: 100,
        max_pos: 200,
        file_path: "chrom=chr1/part-0.parquet".to_string(),
        row_count: 0,
    }];
    parquet_utils::write_metadata_file_incremental(
        base_path,
        sample_ids.clone(),
        10,
        "initial",
        initial_mappings,
        WriteMode::AppendSkipExisting,
        None,
        None,
        parquet_utils::DatasetCodingMetadata::TIER_C,
    )?;

    let appended_mappings = vec![parquet_utils::ChromosomeFileMapping {
        chrom: "chr1".to_string(),
        min_pos: 210,
        max_pos: 300,
        file_path: "chrom=chr1/part-1.parquet".to_string(),
        row_count: 0,
    }];
    parquet_utils::write_metadata_file_incremental(
        base_path,
        sample_ids.clone(),
        15,
        "append",
        appended_mappings,
        WriteMode::AppendSkipExisting,
        None,
        None,
        parquet_utils::DatasetCodingMetadata::TIER_C,
    )?;

    let metadata = parquet_utils::read_existing_metadata(base_path)?.unwrap();
    assert_eq!(metadata.total_sample_count, 2);
    assert_eq!(metadata.total_entity_count, 25);
    assert_eq!(metadata.file_mappings.len(), 2);
    assert_eq!(
        metadata.file_mappings[0].file_path,
        "chrom=chr1/part-0.parquet"
    );
    assert_eq!(
        metadata.file_mappings[1].file_path,
        "chrom=chr1/part-1.parquet"
    );
    Ok(())
}

#[test]
fn test_write_metadata_file_incremental_dedupes_file_path() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let base_path = temp_dir.path().to_str().unwrap();
    let sample_ids = vec!["s1".to_string()];

    let mappings = vec![parquet_utils::ChromosomeFileMapping {
        chrom: "chr21".to_string(),
        min_pos: 1000,
        max_pos: 2000,
        file_path: "chrom=chr21/part-0.parquet".to_string(),
        row_count: 0,
    }];
    parquet_utils::write_metadata_file_incremental(
        base_path,
        sample_ids.clone(),
        5,
        "first",
        mappings.clone(),
        WriteMode::AppendSkipExisting,
        None,
        None,
        parquet_utils::DatasetCodingMetadata::TIER_C,
    )?;
    parquet_utils::write_metadata_file_incremental(
        base_path,
        sample_ids,
        7,
        "second",
        mappings,
        WriteMode::AppendSkipExisting,
        None,
        None,
        parquet_utils::DatasetCodingMetadata::TIER_C,
    )?;

    let metadata = parquet_utils::read_existing_metadata(base_path)?.unwrap();
    assert_eq!(metadata.file_mappings.len(), 1);
    assert_eq!(metadata.total_entity_count, 12);
    Ok(())
}

#[test]
fn test_write_metadata_file_incremental_overwrite_resets_entity_count() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let base_path = temp_dir.path().to_str().unwrap();
    let sample_ids = vec!["s1".to_string()];

    parquet_utils::write_metadata_file_incremental(
        base_path,
        sample_ids.clone(),
        40,
        "first",
        vec![parquet_utils::ChromosomeFileMapping {
            chrom: "chr1".to_string(),
            min_pos: 10,
            max_pos: 20,
            file_path: "chrom=chr1/part-0.parquet".to_string(),
            row_count: 0,
        }],
        WriteMode::AppendSkipExisting,
        None,
        None,
        parquet_utils::DatasetCodingMetadata::TIER_C,
    )?;

    parquet_utils::write_metadata_file_incremental(
        base_path,
        sample_ids,
        12,
        "overwrite",
        vec![parquet_utils::ChromosomeFileMapping {
            chrom: "chr2".to_string(),
            min_pos: 100,
            max_pos: 120,
            file_path: "chrom=chr2/part-0.parquet".to_string(),
            row_count: 0,
        }],
        WriteMode::Overwrite,
        None,
        None,
        parquet_utils::DatasetCodingMetadata::new(false, true, None),
    )?;

    let metadata = parquet_utils::read_existing_metadata(base_path)?.unwrap();
    assert_eq!(metadata.total_entity_count, 12);
    assert_eq!(metadata.file_mappings.len(), 1);
    assert_eq!(metadata.file_mappings[0].chrom, "chr2");
    assert!(
        metadata.minor_allele_encoded,
        "overwrite may change the coding"
    );
    Ok(())
}

#[test]
fn test_incremental_metadata_perf_smoke() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let base_path = temp_dir.path().to_str().unwrap();
    let sample_ids = vec!["s1".to_string(), "s2".to_string()];

    let mappings: Vec<parquet_utils::ChromosomeFileMapping> = (0..5000)
        .map(|i| parquet_utils::ChromosomeFileMapping {
            chrom: "chr1".to_string(),
            min_pos: i * 10,
            max_pos: i * 10 + 9,
            file_path: format!("chrom=chr1/part-{}.parquet", i),
            row_count: 0,
        })
        .collect();

    let started = std::time::Instant::now();
    parquet_utils::write_metadata_file_incremental(
        base_path,
        sample_ids,
        5000,
        "perf",
        mappings,
        WriteMode::AppendSkipExisting,
        None,
        None,
        parquet_utils::DatasetCodingMetadata::TIER_C,
    )?;
    let elapsed = started.elapsed();
    assert!(
        elapsed < std::time::Duration::from_secs(10),
        "Incremental metadata write took too long: {:?}",
        elapsed
    );
    Ok(())
}

#[test]
fn test_incremental_metadata_omits_run_metrics_when_unset() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let base_path = temp_dir.path().to_str().unwrap();
    parquet_utils::write_metadata_file_incremental(
        base_path,
        vec!["s1".to_string()],
        1,
        "test",
        vec![parquet_utils::ChromosomeFileMapping {
            chrom: "chr1".to_string(),
            min_pos: 10,
            max_pos: 20,
            file_path: "chrom=chr1/part-0.parquet".to_string(),
            row_count: 0,
        }],
        WriteMode::AppendSkipExisting,
        None,
        None,
        parquet_utils::DatasetCodingMetadata::TIER_C,
    )?;
    let metadata_path = PathBuf::from(base_path).join("metadata.json");
    let raw = fs::read_to_string(metadata_path)?;
    assert!(
        !raw.contains("\"duration_seconds\""),
        "duration_seconds should be omitted when unset"
    );
    assert!(
        !raw.contains("\"resource_profile\""),
        "resource_profile should be omitted when unset"
    );
    Ok(())
}

#[test]
fn test_write_metadata_run_metrics_with_null_profile() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let base_path = temp_dir.path().to_str().unwrap();
    parquet_utils::write_metadata_file_incremental(
        base_path,
        vec!["s1".to_string()],
        1,
        "test",
        vec![parquet_utils::ChromosomeFileMapping {
            chrom: "chr1".to_string(),
            min_pos: 10,
            max_pos: 20,
            file_path: "chrom=chr1/part-0.parquet".to_string(),
            row_count: 0,
        }],
        WriteMode::AppendSkipExisting,
        None,
        None,
        parquet_utils::DatasetCodingMetadata::TIER_C,
    )?;
    parquet_utils::write_metadata_run_metrics_with_storage(
        base_path,
        12.5,
        None,
        &LocalStorageBackend::new(),
    )?;
    let metadata = parquet_utils::read_existing_metadata(base_path)?.expect("metadata");
    assert_eq!(metadata.duration_seconds, Some(12.5));
    assert!(metadata.resource_profile.is_none());
    Ok(())
}

#[test]
fn test_write_metadata_run_metrics_with_profile_summary() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let base_path = temp_dir.path().to_str().unwrap();
    parquet_utils::write_metadata_file_incremental(
        base_path,
        vec!["s1".to_string()],
        1,
        "test",
        vec![parquet_utils::ChromosomeFileMapping {
            chrom: "chr1".to_string(),
            min_pos: 10,
            max_pos: 20,
            file_path: "chrom=chr1/part-0.parquet".to_string(),
            row_count: 0,
        }],
        WriteMode::AppendSkipExisting,
        None,
        None,
        parquet_utils::DatasetCodingMetadata::TIER_C,
    )?;
    let summary = ResourceProfileSummary {
        mem_resident_min_gib: 1.0,
        mem_resident_max_gib: 2.0,
        mem_resident_mean_gib: 1.5,
        cpu_min_pct: 10.0,
        cpu_max_pct: 80.0,
        cpu_mean_pct: 35.0,
    };
    parquet_utils::write_metadata_run_metrics_with_storage(
        base_path,
        4.25,
        Some(summary.clone()),
        &LocalStorageBackend::new(),
    )?;
    let metadata = parquet_utils::read_existing_metadata(base_path)?.expect("metadata");
    assert_eq!(metadata.duration_seconds, Some(4.25));
    let saved = metadata.resource_profile.expect("resource profile");
    assert_eq!(saved.mem_resident_max_gib, summary.mem_resident_max_gib);
    assert_eq!(saved.cpu_mean_pct, summary.cpu_mean_pct);
    Ok(())
}

#[test]
fn test_legacy_metadata_without_entity_type_reads_as_variant() -> io::Result<()> {
    use empiroar_core::genetic_entity_type::GeneticEntityType;

    // A metadata.json predating the field must deserialize to Variant.
    let json = r#"{
        "total_sample_count": 1,
        "total_entity_count": 1,
        "sample_ids": ["s1"],
        "description": "legacy",
        "file_mappings": [],
        "roar_format_version": 2,
        "package_version": "0.0.0",
        "last_updated_utc": "2024-01-01T00:00:00Z"
    }"#;
    let metadata: parquet_utils::ParquetDatasetMetadata =
        serde_json::from_str(json).map_err(io::Error::other)?;
    assert_eq!(metadata.genetic_entity_type, GeneticEntityType::Variant);
    Ok(())
}

#[test]
fn legacy_metadata_without_version_field_reads_as_v1() {
    let json = r#"{
  "total_sample_count": 1,
  "total_entity_count": 0,
  "sample_ids": ["s0"],
  "description": "legacy",
  "file_mappings": [],
  "package_version": "0.1.0",
  "last_updated_utc": "2024-01-01T00:00:00Z"
}"#;
    let meta = parquet_utils::parse_parquet_dataset_metadata(
        json.as_bytes().to_vec(),
        "/tmp/legacy.roar",
        &empiroar_storage::LocalStorageBackend::new(),
    )
    .expect("legacy metadata parses");
    assert_eq!(
        meta.roar_format_version,
        empiroar_core::LEGACY_ROAR_FORMAT_VERSION
    );
}

#[test]
fn legacy_file_mapping_without_row_count_defaults_to_zero() {
    // A mapping written before the row_count field existed must still parse,
    // with row_count defaulting to 0 (the value the GWAS row-group heuristic
    // already tolerates).
    let json = r#"{
  "total_sample_count": 1,
  "total_entity_count": 0,
  "sample_ids": ["s0"],
  "description": "legacy",
  "file_mappings": [
    {"chrom": "chr1", "min_pos": 100, "max_pos": 200, "file_path": "chrom=chr1/part-0.parquet"}
  ],
  "package_version": "0.1.0",
  "last_updated_utc": "2024-01-01T00:00:00Z"
}"#;
    let meta = parquet_utils::parse_parquet_dataset_metadata(
        json.as_bytes().to_vec(),
        "/tmp/legacy.roar",
        &empiroar_storage::LocalStorageBackend::new(),
    )
    .expect("legacy metadata with row_count-less mapping parses");
    assert_eq!(meta.file_mappings.len(), 1);
    assert_eq!(meta.file_mappings[0].row_count, 0);
}

#[test]
fn file_mapping_row_count_round_trips_through_serde() {
    let mapping = parquet_utils::ChromosomeFileMapping {
        chrom: "chr1".to_string(),
        min_pos: 100,
        max_pos: 200,
        file_path: "chrom=chr1/part-0.parquet".to_string(),
        row_count: 4242,
    };
    let json = serde_json::to_string(&mapping).expect("serialize");
    assert!(
        json.contains("\"row_count\":4242"),
        "row_count must serialize, got: {json}"
    );
    let back: parquet_utils::ChromosomeFileMapping =
        serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back, mapping);
}

#[test]
fn open_rejects_dataset_newer_than_reader() {
    let too_new = empiroar_core::READER_MAX_ROAR_FORMAT_VERSION + 1;
    let json = format!(
        r#"{{
  "roar_format_version": {too_new},
  "total_sample_count": 1,
  "total_entity_count": 0,
  "sample_ids": ["s0"],
  "description": "future",
  "file_mappings": [],
  "package_version": "9.9.9",
  "last_updated_utc": "2030-01-01T00:00:00Z"
}}"#
    );
    let result = parquet_utils::parse_parquet_dataset_metadata(
        json.into_bytes(),
        "/tmp/future.roar",
        &empiroar_storage::LocalStorageBackend::new(),
    );
    let err = match result {
        Ok(_) => panic!("reader must reject too-new dataset"),
        Err(e) => e,
    };
    assert_eq!(
        err.kind(),
        io::ErrorKind::Unsupported,
        "format-version incompatibility must surface as Unsupported, got: {err}"
    );
    let typed = err
        .get_ref()
        .and_then(|e| e.downcast_ref::<empiroar_core::IncompatibleRoarFormatVersion>())
        .expect("typed IncompatibleRoarFormatVersion must be preserved as the error source");
    assert_eq!(typed.found, too_new);
    assert_eq!(
        typed.reader_max,
        empiroar_core::READER_MAX_ROAR_FORMAT_VERSION
    );
    assert!(
        err.to_string()
            .contains("incompatible .roar format version"),
        "unexpected error: {err}"
    );
}

#[test]
fn new_convert_stamps_current_format_version() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let base_path = temp_dir.path().to_str().unwrap();

    parquet_utils::write_metadata_file_incremental(
        base_path,
        vec!["s1".to_string()],
        3,
        "fresh",
        vec![parquet_utils::ChromosomeFileMapping {
            chrom: "chr1".to_string(),
            min_pos: 1,
            max_pos: 2,
            file_path: "chrom=chr1/part-0.parquet".to_string(),
            row_count: 0,
        }],
        WriteMode::Overwrite,
        None,
        None,
        parquet_utils::DatasetCodingMetadata::TIER_C,
    )?;

    let metadata = parquet_utils::read_existing_metadata(base_path)?.unwrap();
    assert_eq!(
        metadata.roar_format_version,
        empiroar_core::CURRENT_ROAR_FORMAT_VERSION
    );
    Ok(())
}

#[test]
fn append_rejects_format_version_mismatch() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let base_path = temp_dir.path().to_str().unwrap();

    // Seed a legacy v1 dataset by hand (no version field).
    let legacy = r#"{
  "total_sample_count": 1,
  "total_entity_count": 5,
  "sample_ids": ["s1"],
  "description": "legacy",
  "file_mappings": [{"chrom": "chr1", "min_pos": 1, "max_pos": 2, "file_path": "chrom=chr1/part-0.parquet"}],
  "package_version": "0.1.0",
  "last_updated_utc": "2024-01-01T00:00:00Z"
}"#;
    let metadata_path = temp_dir.path().join("metadata.json");
    fs::write(&metadata_path, legacy)?;

    // Appending with the current writer onto a v1 dataset must fail.
    let err = parquet_utils::write_metadata_file_incremental(
        base_path,
        vec!["s1".to_string()],
        3,
        "append",
        vec![parquet_utils::ChromosomeFileMapping {
            chrom: "chr2".to_string(),
            min_pos: 1,
            max_pos: 2,
            file_path: "chrom=chr2/part-0.parquet".to_string(),
            row_count: 0,
        }],
        WriteMode::AppendSkipExisting,
        None,
        None,
        parquet_utils::DatasetCodingMetadata::TIER_C,
    )
    .expect_err("append must reject format-version mismatch");
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    // The message must name both versions and steer the user to re-convert /
    // overwrite rather than silently mixing incompatible on-disk layouts.
    let msg = err.to_string();
    assert!(msg.contains("format version 1"), "existing version: {msg}");
    assert!(
        msg.contains(&format!(
            "format version {}",
            empiroar_core::CURRENT_ROAR_FORMAT_VERSION
        )),
        "writer version: {msg}"
    );
    assert!(msg.contains("re-convert"), "guidance: {msg}");
    // Reading the older dataset must remain supported.
    assert!(msg.to_lowercase().contains("reading"), "read note: {msg}");
    assert_eq!(fs::read_to_string(metadata_path)?, legacy);
    Ok(())
}

#[test]
fn overwrite_may_bump_format_version() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let base_path = temp_dir.path().to_str().unwrap();

    // Seed a legacy v1 dataset.
    let legacy = r#"{
  "total_sample_count": 1,
  "total_entity_count": 5,
  "sample_ids": ["s1"],
  "description": "legacy",
  "file_mappings": [],
  "package_version": "0.1.0",
  "last_updated_utc": "2024-01-01T00:00:00Z"
}"#;
    std::fs::write(temp_dir.path().join("metadata.json"), legacy)?;

    parquet_utils::write_metadata_file_incremental(
        base_path,
        vec!["s1".to_string()],
        3,
        "overwrite",
        vec![parquet_utils::ChromosomeFileMapping {
            chrom: "chr1".to_string(),
            min_pos: 1,
            max_pos: 2,
            file_path: "chrom=chr1/part-0.parquet".to_string(),
            row_count: 0,
        }],
        WriteMode::Overwrite,
        None,
        None,
        parquet_utils::DatasetCodingMetadata::TIER_C,
    )?;

    let metadata = parquet_utils::read_existing_metadata(base_path)?.unwrap();
    assert_eq!(
        metadata.roar_format_version,
        empiroar_core::CURRENT_ROAR_FORMAT_VERSION
    );
    Ok(())
}
