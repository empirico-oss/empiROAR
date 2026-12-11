// ============================================================================
// OUTPUT SHARDING (rows_per_batch / batches_per_file)
// ============================================================================

#[test]
fn test_output_multiple_part_files_per_chromosome() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(20, "sample");
    let genotypes: Vec<ETXRoaringGenotype> = (0..5)
        .map(|i| create_test_genotype(&format!("chr1:{}:A:T", 1000 + i), 2, 1, 0, 20))
        .collect();

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "shard test")?;
    let output_path = temp_dir.path().join("filtered_shards");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        rows_per_batch: 2,
        batches_per_file: 1,
        description: "Small batches for multi-part output".to_string(),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    runner.execute()?;

    let chrom_dir = output_path.join("chrom=chr1");
    let n_parts = fs::read_dir(&chrom_dir)?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "parquet"))
        .count();

    assert!(
        n_parts >= 3,
        "expected multiple part-*.parquet with rows_per_batch=2 and 5 variants, got {}",
        n_parts
    );

    Ok(())
}

/// A pre-existing `.claim` marker for a chromosome (as a concurrent writer
/// would leave) makes an `AppendSkipExisting` filter run over that chromosome
/// fail loud before writing any part file, with an operator-facing message
/// naming the chromosome.
#[test]
fn test_append_skip_existing_rejects_claimed_chromosome() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(20, "sample");
    let genotypes: Vec<ETXRoaringGenotype> = (0..3)
        .map(|i| create_test_genotype(&format!("chr1:{}:A:T", 3000 + i), 2, 1, 0, 20))
        .collect();
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "claimed")?;
    let output_path = temp_dir.path().join("filtered_claimed");

    // Simulate a concurrent writer that already staked chr1 by creating the
    // marker the shared claim writes: chrom=chr1/.claim.
    let chrom_dir = output_path.join("chrom=chr1");
    fs::create_dir_all(&chrom_dir)?;
    fs::write(chrom_dir.join(".claim"), b"held by another process\n")?;

    let cfg = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        write_mode: WriteMode::AppendSkipExisting,
        rows_per_batch: 1,
        batches_per_file: 1,
        ..Default::default()
    };
    let err = VariantFilterRunner::new(cfg)
        .execute()
        .expect_err("second writer must fail when the chromosome is already claimed");
    let msg = err.to_string();
    assert!(
        msg.contains("chr1") && msg.contains("another process"),
        "error must name the claimed chromosome and cause, got: {msg}"
    );

    // No part file was written under the claimed chromosome.
    let part_count = fs::read_dir(&chrom_dir)?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "parquet"))
        .count();
    assert_eq!(
        part_count, 0,
        "claim must abort before any part file is written"
    );
    Ok(())
}

#[test]
fn test_append_skip_existing_skips_existing_chromosome_partitions() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(20, "sample");
    let genotypes: Vec<ETXRoaringGenotype> = (0..3)
        .map(|i| create_test_genotype(&format!("chr1:{}:A:T", 1000 + i), 2, 1, 0, 20))
        .collect();
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "append skip")?;
    let output_path = temp_dir.path().join("filtered_append_skip");

    let first_cfg = VariantFilterConfig {
        input_path: input_path.clone(),
        output_path: output_path.to_string_lossy().to_string(),
        rows_per_batch: 1,
        batches_per_file: 1,
        ..Default::default()
    };
    VariantFilterRunner::new(first_cfg).execute()?;

    let chrom_dir = output_path.join("chrom=chr1");
    let initial_parts = fs::read_dir(&chrom_dir)?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "parquet"))
        .count();

    let second_cfg = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        write_mode: WriteMode::AppendSkipExisting,
        rows_per_batch: 1,
        batches_per_file: 1,
        ..Default::default()
    };
    let second_result = VariantFilterRunner::new(second_cfg).execute()?;
    assert_eq!(second_result.total_variants_output, 3);

    let final_parts = fs::read_dir(&chrom_dir)?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "parquet"))
        .count();
    assert_eq!(final_parts, initial_parts);
    Ok(())
}

#[test]
fn test_append_skip_existing_writes_new_chromosome_only() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(20, "sample");
    let initial_genotypes: Vec<ETXRoaringGenotype> = vec![
        create_test_genotype("chr1:1000:A:T", 2, 1, 0, 20),
        create_test_genotype("chr1:1001:A:T", 2, 1, 0, 20),
    ];
    let (temp_dir, input_path_1) = create_test_roar_dataset(
        &sample_ids,
        &initial_genotypes,
        "append skip multi chrom base",
    )?;
    let output_path = temp_dir.path().join("filtered_append_skip_multichrom");
    let first_result = VariantFilterRunner::new(VariantFilterConfig {
        input_path: input_path_1,
        output_path: output_path.to_string_lossy().to_string(),
        rows_per_batch: 1,
        batches_per_file: 1,
        min_mac: Some(1),
        ..Default::default()
    })
    .execute()?;
    assert_eq!(first_result.total_variants_output, initial_genotypes.len());

    let chr1_dir = output_path.join("chrom=chr1");
    let chr1_before = collect_parquet_file_snapshots(&chr1_dir)?;
    let second_genotypes: Vec<ETXRoaringGenotype> = vec![
        create_test_genotype("chr1:1000:A:T", 2, 1, 0, 20),
        create_test_genotype("chr1:1001:A:T", 2, 1, 0, 20),
        create_test_genotype("chr1:4000:C:G", 2, 1, 0, 20),
        create_test_genotype("chr2:2000:G:C", 2, 1, 0, 20),
    ];
    let second_input_count = second_genotypes.len();
    let (_temp_dir_2, input_path_2) = create_test_roar_dataset(
        &sample_ids,
        &second_genotypes,
        "append skip multi chrom second",
    )?;
    let second_result = VariantFilterRunner::new(VariantFilterConfig {
        input_path: input_path_2,
        output_path: output_path.to_string_lossy().to_string(),
        write_mode: WriteMode::AppendSkipExisting,
        rows_per_batch: 1,
        batches_per_file: 1,
        min_mac: Some(1),
        ..Default::default()
    })
    .execute()?;

    let chr1_after = collect_parquet_file_snapshots(&chr1_dir)?;
    assert_eq!(
        chr1_before, chr1_after,
        "append-skip-existing must not modify existing chromosome files"
    );
    let chr1_parts = fs::read_dir(output_path.join("chrom=chr1"))?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "parquet"))
        .count();
    let chr2_parts = fs::read_dir(output_path.join("chrom=chr2"))?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "parquet"))
        .count();
    assert_eq!(
        chr1_parts, 2,
        "existing chr1 partition should be skipped entirely"
    );
    assert_eq!(chr2_parts, 1, "new chr2 partition should still be written");

    assert_eq!(
        second_result.total_variants_output,
        first_result.total_variants_output + 1,
        "running total reflects only the chr2 variant added in this append"
    );
    let stats = second_result
        .filter_stats
        .expect("filter_stats present because QC filters are configured");
    assert_eq!(
        stats.total_input, second_input_count,
        "every input row is counted by the QC filter; skipped chromosomes still pass through stats"
    );
    assert_eq!(
        stats.passed, second_input_count,
        "all four inputs pass min_mac=1; chromosome-skip happens after stat accumulation"
    );
    Ok(())
}

#[test]
fn append_summary_counts_this_runs_rejections_separately_from_dataset_size() -> Result<(), Box<dyn Error>> {
    use std::sync::Mutex;

    struct VariantSummaryLog(Mutex<Vec<String>>);

    impl log::Log for VariantSummaryLog {
        fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
            metadata.target() == "empiroar_variant_ops::run"
        }

        fn log(&self, record: &log::Record<'_>) {
            if self.enabled(record.metadata()) {
                self.0.lock().unwrap().push(record.args().to_string());
            }
        }

        fn flush(&self) {}
    }

    static SUMMARY: VariantSummaryLog = VariantSummaryLog(Mutex::new(Vec::new()));
    log::set_logger(&SUMMARY).expect("install the variant summary log capture");
    log::set_max_level(log::LevelFilter::Info);

    let samples = create_sample_ids(20, "sample");
    let existing = (1000..1003)
        .map(|pos| create_test_genotype(&format!("chr1:{pos}:A:T"), 2, 1, 0, 20))
        .collect::<Vec<_>>();
    let (dir, input_path) = create_test_roar_dataset(&samples, &existing, "first input")?;
    let output_path = dir.path().join("appended").to_str().unwrap().to_owned();
    VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.clone(),
        ..Default::default()
    })
    .execute()?;

    let incoming = [
        create_test_genotype("chr2:2000:A:T", 2, 1, 0, 20),
        create_test_genotype("chr2:2001:A:T", 0, 0, 0, 20),
    ];
    let (_dir, input_path) = create_test_roar_dataset(&samples, &incoming, "append input")?;
    empiroar_variant_ops::run::execute_variant_filter(VariantFilterConfig {
        input_path,
        output_path,
        min_mac: Some(1),
        write_mode: WriteMode::AppendSkipExisting,
        ..Default::default()
    })?;

    let logs = SUMMARY.0.lock().unwrap().join("\n");
    assert!(logs.contains("Variants: 2 -> 1 (1 filtered)"), "{logs}");
    assert!(logs.contains("Variants in output dataset: 4"), "{logs}");
    Ok(())
}

#[test]
fn test_non_cpra_id_that_passes_mac_is_kept() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(10, "sample");
    let genotypes = vec![
        create_test_genotype("chr1:1000:A:T", 2, 1, 0, 10),
        create_test_genotype("chr1:bad:A:T", 2, 1, 0, 10),
    ];
    let (temp_dir, input_path) =
        create_test_roar_dataset(&sample_ids, &genotypes, "invalid id drop")?;
    let output_path = temp_dir.path().join("filtered_invalid_id");

    let result = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        min_mac: Some(1),
        ..Default::default()
    })
    .execute()?;

    assert_eq!(
        result.total_variants_output, 2,
        "a non-CPRA id that passes MAC is kept"
    );
    let stats = result
        .filter_stats
        .expect("filter stats should be present when QC filters are enabled");
    assert_eq!(stats.rejected_by_invalid_id, 0);
    assert_eq!(stats.rejected_by_mac, 0);

    let output_repo = ParquetGenotypeRepository::new(&output_path)?;
    let mut ids: Vec<String> = output_repo
        .query()
        .all_variants(1000)
        .collect_all()?
        .into_iter()
        .map(|row| row.variant_id)
        .collect();
    ids.sort();
    assert_eq!(ids, vec!["chr1:1000:A:T", "chr1:bad:A:T"]);
    Ok(())
}

#[test]
fn test_alt_with_colon_roundtrip() -> Result<(), Box<dyn Error>> {
    use arrow::array::StringArray;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let sample_ids = create_sample_ids(6, "sample");
    let genotypes = vec![create_test_genotype("chr1:1000:C:T:sub", 2, 1, 0, 6)];
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "colon alt")?;
    let output_path = temp_dir.path().join("filtered_colon_alt");

    VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        ..Default::default()
    })
    .execute()?;

    let part_path = output_path.join("chrom=chr1").join("part-0.parquet");
    let file = File::open(part_path)?;
    let mut reader = ParquetRecordBatchReaderBuilder::try_new(file)?.build()?;
    let batch = reader.next().expect("batch exists")?;
    let ref_col = batch
        .column_by_name("ref")
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        .expect("ref column");
    let alt_col = batch
        .column_by_name("alt")
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        .expect("alt column");
    assert_eq!(ref_col.value(0), "C");
    assert_eq!(alt_col.value(0), "T:sub");
    Ok(())
}

#[test]
fn test_existing_metadata_parse_error_is_explicit() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(4, "sample");
    let genotypes = vec![create_test_genotype("chr1:1000:A:T", 1, 1, 0, 4)];
    let (temp_dir, input_path) =
        create_test_roar_dataset(&sample_ids, &genotypes, "metadata parse")?;
    let output_path = temp_dir.path().join("filtered_bad_metadata");
    fs::create_dir_all(&output_path)?;
    fs::write(
        output_path.join("metadata.json"),
        r#"{"total_entity_count":1}"#,
    )?;

    let err = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        write_mode: WriteMode::AppendSkipExisting,
        ..Default::default()
    })
    .execute()
    .expect_err("append mode should fail on non-filtered metadata schema");
    assert!(
        err.to_string().contains("FilteredDatasetMetadata"),
        "error should mention required FilteredDatasetMetadata schema"
    );
    Ok(())
}

#[test]
fn test_existing_metadata_parse_error_on_garbage_input() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(4, "sample");
    let genotypes = vec![create_test_genotype("chr1:1000:A:T", 1, 1, 0, 4)];
    let (temp_dir, input_path) =
        create_test_roar_dataset(&sample_ids, &genotypes, "metadata garbage")?;
    let output_path = temp_dir.path().join("filtered_garbage_metadata");
    fs::create_dir_all(&output_path)?;
    fs::write(output_path.join("metadata.json"), b"not even json")?;

    let err = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        write_mode: WriteMode::AppendSkipExisting,
        ..Default::default()
    })
    .execute()
    .expect_err("non-JSON metadata must surface as a structured error");
    let msg = err.to_string();
    assert!(
        msg.contains("metadata.json"),
        "error should cite metadata.json for operator readability; got: {msg}"
    );
    assert!(
        msg.contains("FilteredDatasetMetadata"),
        "error should mention the expected schema; got: {msg}"
    );
    Ok(())
}

#[test]
fn test_append_mode_rejects_mismatched_sample_ids_skip_existing() -> Result<(), Box<dyn Error>> {
    let first_sample_ids = create_sample_ids(6, "sample");
    let second_sample_ids = create_sample_ids(6, "other");
    let genotypes = vec![create_test_genotype("chr1:1000:A:T", 2, 1, 0, 6)];

    let (temp_dir, first_input_path) = create_test_roar_dataset(
        &first_sample_ids,
        &genotypes,
        "append-skip sample mismatch first",
    )?;
    let (_temp_dir_2, second_input_path) = create_test_roar_dataset(
        &second_sample_ids,
        &genotypes,
        "append-skip sample mismatch second",
    )?;
    let output_path = temp_dir.path().join("filtered_append_skip_sample_mismatch");

    VariantFilterRunner::new(VariantFilterConfig {
        input_path: first_input_path,
        output_path: output_path.to_string_lossy().to_string(),
        ..Default::default()
    })
    .execute()?;

    let err = VariantFilterRunner::new(VariantFilterConfig {
        input_path: second_input_path,
        output_path: output_path.to_string_lossy().to_string(),
        write_mode: WriteMode::AppendSkipExisting,
        ..Default::default()
    })
    .execute()
    .expect_err("append-skip-existing should reject mismatched sample IDs");
    assert!(
        err.to_string().contains("sample_ids"),
        "error should explicitly mention sample_ids mismatch"
    );
    Ok(())
}

#[test]
fn test_no_filters_non_cpra_id_row_is_kept() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(6, "sample");
    let genotypes = vec![
        create_test_genotype("chr1:1000:A:T", 2, 1, 0, 6),
        create_test_genotype("chr1:bad:A:T", 2, 1, 0, 6),
    ];
    let (temp_dir, input_path) =
        create_test_roar_dataset(&sample_ids, &genotypes, "no-filter invalid id")?;
    let output_path = temp_dir.path().join("filtered_no_filter_invalid_id");

    let result = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        ..Default::default()
    })
    .execute()?;

    assert_eq!(
        result.total_variants_output, 2,
        "a no-QC pass keeps a colon BIM id that is not CPRA"
    );
    assert!(
        result.filter_stats.is_none(),
        "filter_stats only present when QC filters are configured"
    );

    let output_repo = ParquetGenotypeRepository::new(&output_path)?;
    let mut ids: Vec<String> = output_repo
        .query()
        .all_variants(1000)
        .collect_all()?
        .into_iter()
        .map(|row| row.variant_id)
        .collect();
    ids.sort();
    assert_eq!(ids, vec!["chr1:1000:A:T", "chr1:bad:A:T"]);
    Ok(())
}

#[test]
fn test_non_cpra_allowlist_fails_instead_of_writing_empty_chrom() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(6, "sample");
    let genotypes = vec![
        create_test_genotype("chr1:1000:A:T", 2, 1, 0, 6),
        create_test_genotype("chr1:bad:A:T", 2, 1, 0, 6),
    ];
    let (temp_dir, input_path) =
        create_test_roar_dataset(&sample_ids, &genotypes, "non-cpra allowlist")?;
    let variant_file = write_variant_file(&temp_dir, "ids.txt", &["chr1:bad:A:T"]);
    let output_path = temp_dir.path().join("filtered_non_cpra_allowlist");

    let err = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        variant_list_file: Some(variant_file),
        ..Default::default()
    })
    .execute()
    .expect_err("a non-CPRA allowlist has no planned chromosome and must not write chrom=");

    let message = err.to_string();
    assert!(
        message.contains("chr1:bad:A:T"),
        "the error names the id the stream fallback cannot place, got: {message}"
    );
    assert!(
        message.contains("no chromosome"),
        "the error says the id has no chromosome, got: {message}"
    );
    assert!(
        !output_path.join("chrom=").exists(),
        "the failed run must not leave a nameless chromosome partition"
    );
    Ok(())
}

#[test]
fn test_overwrite_full_run_replaces_dataset() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(8, "sample");
    let dataset_a: Vec<ETXRoaringGenotype> = (0..3)
        .map(|i| create_test_genotype(&format!("chr1:{}:A:T", 1000 + i), 2, 1, 0, 8))
        .collect();
    let (temp_dir, input_path_a) =
        create_test_roar_dataset(&sample_ids, &dataset_a, "overwrite dataset a")?;
    let output_path = temp_dir.path().join("filtered_overwrite_run");

    VariantFilterRunner::new(VariantFilterConfig {
        input_path: input_path_a,
        output_path: output_path.to_string_lossy().to_string(),
        rows_per_batch: 1,
        batches_per_file: 1,
        ..Default::default()
    })
    .execute()?;

    let dataset_b: Vec<ETXRoaringGenotype> = (0..2)
        .map(|i| create_test_genotype(&format!("chr2:{}:G:C", 9000 + i), 2, 1, 0, 8))
        .collect();
    let (_temp_dir_2, input_path_b) =
        create_test_roar_dataset(&sample_ids, &dataset_b, "overwrite dataset b")?;
    let result = VariantFilterRunner::new(VariantFilterConfig {
        input_path: input_path_b,
        output_path: output_path.to_string_lossy().to_string(),
        write_mode: WriteMode::Overwrite,
        rows_per_batch: 1,
        batches_per_file: 1,
        ..Default::default()
    })
    .execute()?;

    assert_eq!(result.total_variants_output, dataset_b.len());
    assert!(
        !output_path.join("chrom=chr1").exists(),
        "overwrite must clear stale chromosome partitions from the previous run"
    );

    let metadata_path = output_path.join("metadata.json");
    let metadata: FilteredDatasetMetadata =
        serde_json::from_slice(&fs::read(&metadata_path)?).expect("filtered metadata");
    assert!(
        metadata.file_mappings.iter().all(|m| m.chrom == "chr2"),
        "metadata file_mappings must only contain entries from the new dataset"
    );
    let output_repo = ParquetGenotypeRepository::new(&output_path)?;
    let all_output: Vec<ETXRoaringGenotype> =
        output_repo.query().all_variants(1000).collect_all()?;
    let observed_ids: HashSet<String> = all_output.iter().map(|g| g.variant_id.clone()).collect();
    let expected_ids: HashSet<String> = dataset_b.iter().map(|g| g.variant_id.clone()).collect();
    assert_eq!(observed_ids, expected_ids);
    Ok(())
}

#[test]
fn test_writer_produces_one_row_group_per_batch() -> Result<(), Box<dyn Error>> {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let rows_per_batch = 3usize;
    let batches_per_file = 2usize;
    let rows_per_file = rows_per_batch * batches_per_file;
    let num_variants = rows_per_file * 3 + rows_per_batch / 2;

    let sample_ids = create_sample_ids(6, "sample");
    let genotypes: Vec<ETXRoaringGenotype> = (0..num_variants)
        .map(|i| create_test_genotype(&format!("chr1:{}:A:T", 100_000 + i as u32), 2, 1, 0, 6))
        .collect();
    let (temp_dir, input_path) =
        create_test_roar_dataset(&sample_ids, &genotypes, "row-group invariant")?;
    let output_path = temp_dir.path().join("filtered_row_group_invariant");

    VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        rows_per_batch,
        batches_per_file,
        ..Default::default()
    })
    .execute()?;

    let chrom_dir = output_path.join("chrom=chr1");
    let mut part_files: Vec<_> = fs::read_dir(&chrom_dir)?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "parquet"))
        .map(|e| e.path())
        .collect();
    part_files.sort();

    let expected_part_count = num_variants.div_ceil(rows_per_file);
    assert_eq!(
        part_files.len(),
        expected_part_count,
        "part file count must equal ceil(variants / rows_per_file)"
    );

    let mut total_rows = 0usize;
    for (idx, part_path) in part_files.iter().enumerate() {
        let file = File::open(part_path)?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
        let metadata = builder.metadata();
        let num_rows: i64 = (0..metadata.num_row_groups())
            .map(|i| metadata.row_group(i).num_rows())
            .sum();
        total_rows += num_rows as usize;
        let is_last = idx == part_files.len() - 1;
        if !is_last {
            assert_eq!(
                metadata.num_row_groups(),
                batches_per_file,
                "non-final part file must report exactly batches_per_file row groups"
            );
        } else {
            assert!(
                metadata.num_row_groups() <= batches_per_file,
                "final part file may have fewer than batches_per_file row groups"
            );
        }
        for row_group_idx in 0..metadata.num_row_groups() {
            let row_group_rows = metadata.row_group(row_group_idx).num_rows() as usize;
            assert!(
                row_group_rows <= rows_per_batch,
                "row group {} of part {} reported {} rows; max_row_group_size invariant requires <= {}",
                row_group_idx,
                idx,
                row_group_rows,
                rows_per_batch
            );
        }
    }
    assert_eq!(
        total_rows, num_variants,
        "all variants must round-trip into the part files"
    );
    Ok(())
}

#[test]
fn test_write_filtered_metadata_run_metrics_updates_fields() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(10, "sample");
    let genotypes = vec![
        create_test_genotype("chr1:1000:A:T", 1, 1, 0, 10),
        create_test_genotype("chr1:1001:A:T", 1, 1, 0, 10),
    ];
    let (temp_dir, input_path) =
        create_test_roar_dataset(&sample_ids, &genotypes, "run metrics update")?;
    let output_path = temp_dir.path().join("filtered_metrics_update");
    VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        ..Default::default()
    })
    .execute()?;

    write_filtered_metadata_run_metrics(&output_path.to_string_lossy(), 8.75, None)?;
    let metadata_path = output_path.join("metadata.json");
    let metadata: FilteredDatasetMetadata =
        serde_json::from_slice(&fs::read(&metadata_path)?).expect("filtered metadata");
    assert_eq!(metadata.duration_seconds, Some(8.75));
    assert!(metadata.resource_profile.is_none());
    let source_path = metadata.filter_provenance.source_path.clone();

    let profile = ResourceProfileSummary {
        mem_resident_min_gib: 0.5,
        mem_resident_max_gib: 1.0,
        mem_resident_mean_gib: 0.8,
        cpu_min_pct: 5.0,
        cpu_max_pct: 55.0,
        cpu_mean_pct: 22.0,
    };
    write_filtered_metadata_run_metrics(
        &output_path.to_string_lossy(),
        9.25,
        Some(profile.clone()),
    )?;
    let metadata: FilteredDatasetMetadata =
        serde_json::from_slice(&fs::read(&metadata_path)?).expect("filtered metadata");
    assert_eq!(metadata.duration_seconds, Some(9.25));
    let saved = metadata.resource_profile.clone().expect("resource profile");
    assert_eq!(saved.mem_resident_max_gib, profile.mem_resident_max_gib);
    assert_eq!(saved.cpu_mean_pct, profile.cpu_mean_pct);
    assert_eq!(
        metadata.filter_provenance.source_path, source_path,
        "run-metrics updates must preserve existing provenance fields"
    );
    Ok(())
}

#[test]
fn test_filtered_dataset_metadata_backward_compatible_without_run_metrics_fields(
) -> Result<(), Box<dyn Error>> {
    let old_shape = serde_json::json!({
        "total_sample_count": 2,
        "total_entity_count": 1,
        "sample_ids": ["s1", "s2"],
        "description": "old filtered metadata",
        "file_mappings": [{
            "chrom": "chr1",
            "min_pos": 10,
            "max_pos": 20,
            "file_path": "chrom=chr1/part-0.parquet"
        }],
        "package_version": "0.1.0",
        "last_updated_utc": "2024-01-01T00:00:00Z",
        "filter_provenance": {
            "source_path": "input_dataset",
            "original_sample_count": 2,
            "filtered_sample_count": 2,
            "include_samples_file": null,
            "include_samples_count": null,
            "exclude_samples_file": null,
            "exclude_samples_count": null,
            "variant_qc_criteria": null,
            "qc_samples_file": null,
            "variant_filter_stats": null,
            "filtered_at_utc": "2024-01-01T00:00:00Z",
            "package_version": "0.1.0"
        }
    });
    let metadata: FilteredDatasetMetadata =
        serde_json::from_value(old_shape).expect("old metadata shape should deserialize");
    assert_eq!(metadata.duration_seconds, None);
    assert!(metadata.resource_profile.is_none());
    Ok(())
}
