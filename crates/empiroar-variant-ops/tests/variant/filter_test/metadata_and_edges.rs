// ============================================================================
// METADATA TESTS
// ============================================================================

#[test]
fn test_output_metadata_contains_provenance() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(10, "sample");
    let genotypes = vec![create_test_genotype("chr1:1000:A:T", 5, 2, 1, 10)];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "Test dataset")?;
    let output_path = temp_dir.path().join("filtered_output");

    let config = VariantFilterConfig {
        input_path: input_path.clone(),
        output_path: output_path.to_string_lossy().to_string(),
        min_mac: Some(5),
        description: "With provenance".to_string(),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    runner.execute()?;

    // Read metadata.json and verify provenance
    let metadata_path = output_path.join("metadata.json");
    let metadata_content = fs::read_to_string(&metadata_path)?;
    let metadata: serde_json::Value = serde_json::from_str(&metadata_content)?;

    // Check filter_provenance exists
    assert!(metadata.get("filter_provenance").is_some());

    let provenance = &metadata["filter_provenance"];
    assert!(provenance.get("source_path").is_some());
    assert!(provenance.get("filtered_at_utc").is_some());
    assert!(provenance.get("package_version").is_some());
    assert!(provenance.get("variant_qc_criteria").is_some());

    Ok(())
}

#[test]
fn test_output_sample_ids_match_filter() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(10, "sample");
    let genotypes = vec![create_test_genotype("chr1:1000:A:T", 5, 2, 1, 10)];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "Test dataset")?;

    let include_file = write_sample_file(
        &temp_dir,
        "include.txt",
        &["sample_0", "sample_5", "sample_9"],
    );
    let output_path = temp_dir.path().join("filtered_output");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        include_samples_file: Some(include_file),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    runner.execute()?;

    // Read metadata and verify sample IDs
    let metadata_path = output_path.join("metadata.json");
    let metadata_content = fs::read_to_string(&metadata_path)?;
    let metadata: serde_json::Value = serde_json::from_str(&metadata_content)?;

    let output_sample_ids: Vec<String> = metadata["sample_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();

    // Verify order preserved and content matches
    assert_eq!(output_sample_ids, vec!["sample_0", "sample_5", "sample_9"]);

    Ok(())
}

// ============================================================================
// EDGE CASES
// ============================================================================

#[test]
fn test_no_filters_copies_dataset() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(10, "sample");
    let genotypes = vec![
        create_test_genotype("chr1:1000:A:T", 5, 2, 1, 10),
        create_test_genotype("chr1:2000:G:C", 3, 3, 0, 10),
    ];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "Test dataset")?;
    let output_path = temp_dir.path().join("filtered_output");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        description: "No filters".to_string(),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    let result = runner.execute()?;

    // Should copy all samples and variants
    assert_eq!(result.total_samples_input, result.total_samples_output);
    assert_eq!(result.total_variants_input, result.total_variants_output);
    assert!(result.filter_stats.is_none()); // No QC filters applied

    Ok(())
}

#[test]
fn test_all_variants_filtered_error() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(100, "sample");
    let genotypes = vec![
        // All variants have low MAC
        create_test_genotype("chr1:1000:A:T", 1, 0, 0, 100),
        create_test_genotype("chr1:2000:G:C", 1, 0, 0, 100),
    ];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "Test dataset")?;
    let output_path = temp_dir.path().join("filtered_output");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        min_mac: Some(100), // Very high threshold
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    let result = runner.execute();

    // Should error when all variants are filtered
    assert!(result.is_err());
    let err_msg = result.unwrap_err().to_string();
    assert!(err_msg.contains("No variants remain"));

    Ok(())
}

#[test]
fn test_all_samples_filtered_error() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(10, "sample");
    let genotypes = vec![create_test_genotype("chr1:1000:A:T", 5, 2, 1, 10)];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "Test dataset")?;

    // Include samples that don't exist
    let include_file = write_sample_file(&temp_dir, "include.txt", &["nonexistent_sample"]);
    let output_path = temp_dir.path().join("filtered_output");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        include_samples_file: Some(include_file),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    let result = runner.execute();

    // Should error when all samples are filtered
    assert!(result.is_err());
    let err_msg = result.unwrap_err().to_string();
    assert!(err_msg.contains("No samples remain"));

    Ok(())
}

#[test]
fn test_sample_order_preserved_in_metadata() -> Result<(), Box<dyn Error>> {
    // Create dataset with specific sample order
    let sample_ids: Vec<String> = vec!["zebra", "apple", "mango", "banana", "orange", "grape"]
        .into_iter()
        .map(String::from)
        .collect();

    let genotypes = vec![create_test_genotype("chr1:1000:A:T", 3, 2, 0, 6)];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "Test dataset")?;

    // Include samples in different order than they appear in source
    let include_file = write_sample_file(
        &temp_dir,
        "include.txt",
        &["banana", "grape", "zebra", "mango"], // Different order
    );
    let output_path = temp_dir.path().join("filtered_output");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        include_samples_file: Some(include_file),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    runner.execute()?;

    // Verify order preserved from SOURCE, not from include file
    let output_repo = ParquetGenotypeRepository::new(&output_path)?;
    assert_eq!(
        output_repo.metadata.sample_ids,
        vec!["zebra", "mango", "banana", "grape"] // Source order preserved
    );

    Ok(())
}

// ============================================================================
// QC SAMPLES SUBSET (metrics evaluated on --qc-samples only)
// ============================================================================

#[test]
fn test_qc_samples_file_metrics_subset() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(100, "sample");
    // Carriers only in low indices: no alt alleles among sample_50..sample_99
    let outside_qc_window = create_test_genotype("chr1:1000:A:T", 5, 5, 0, 100);
    // Carriers only in high indices: alt alleles in QC window (sample_50..sample_59)
    let mut inside_qc_window = ETXRoaringGenotype::new("chr1:2000:G:C".to_string());
    for i in 50..55 {
        inside_qc_window.hets.add(i);
    }
    for i in 55..60 {
        inside_qc_window.encoded_homs.add(i);
    }

    let genotypes = vec![outside_qc_window, inside_qc_window];
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "QC subset")?;

    let qc_file_path = temp_dir.path().join("qc_subset.txt");
    let mut qc_writer = File::create(&qc_file_path)?;
    for i in 50..100 {
        writeln!(qc_writer, "sample_{}", i)?;
    }
    let qc_file = qc_file_path.to_string_lossy().to_string();
    let output_path = temp_dir.path().join("filtered_qc_subset");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        qc_samples_file: Some(qc_file),
        min_mac: Some(5),
        description: "QC subset MAC".to_string(),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    let result = runner.execute()?;

    assert_eq!(result.total_variants_input, 2);
    assert_eq!(result.total_variants_output, 1);
    let stats = result.filter_stats.unwrap();
    assert_eq!(stats.rejected_by_mac, 1);

    Ok(())
}

// ============================================================================
// HWE AND BOUNDING QC (max_mac / max_maf) THROUGH THE RUNNER
// ============================================================================

#[test]
fn test_hwe_filter_integration() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(100, "sample");
    // Strong HWE departure: no heterozygotes, equal hom splits
    let hwe_skewed = create_test_genotype("chr1:1000:A:T", 0, 50, 0, 100);
    // Counts close to HWE for p ~ 0.45: 50 het, 30 hom_alt, 20 hom_ref
    let hwe_mild = create_test_genotype("chr1:2000:G:C", 50, 30, 0, 100);

    let genotypes = vec![hwe_skewed, hwe_mild];
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "HWE filter")?;
    let output_path = temp_dir.path().join("filtered_hwe");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        min_hwe_pvalue: Some(0.05),
        description: "HWE >= 0.05".to_string(),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    let result = runner.execute()?;

    assert_eq!(result.total_variants_input, 2);
    assert_eq!(result.total_variants_output, 1);
    let stats = result.filter_stats.unwrap();
    assert_eq!(stats.rejected_by_hwe, 1);
    assert_eq!(stats.passed, 1);

    Ok(())
}

/// An all-missing variant has no called allele count. `--min-mac 1` counts
/// it in `rejected_by_mac`. It is kept unless `--max-missing` rejects it.
/// `--min-hwe` is skipped for the same reason.
#[test]
fn all_missing_variant_is_kept_under_min_mac_and_min_hwe() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(10, "sample");
    let all_missing = create_test_genotype("chr1:1000:A:T", 0, 0, 10, 10);
    let (temp_dir, input_path) =
        create_test_roar_dataset(&sample_ids, &[all_missing], "all missing")?;
    let output_path = temp_dir.path().join("kept_all_missing");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        min_mac: Some(1),
        min_hwe_pvalue: Some(1e-6),
        description: "all-missing kept".to_string(),
        ..Default::default()
    };
    let result = VariantFilterRunner::new(config).execute()?;
    assert_eq!(result.total_variants_output, 1);
    let stats = result.filter_stats.unwrap();
    assert_eq!(stats.rejected_by_mac, 0);
    assert_eq!(stats.rejected_by_hwe, 0);
    assert_eq!(stats.passed, 1);
    Ok(())
}

#[test]
fn test_max_mac_filter_integration() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(100, "sample");
    let genotypes = vec![
        create_test_genotype("chr1:1000:A:T", 2, 1, 0, 100), // MAC 4
        create_test_genotype("chr1:2000:G:C", 5, 5, 0, 100), // MAC 15
        create_test_genotype("chr1:3000:C:G", 10, 10, 0, 100), // MAC 30
    ];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "max MAC")?;
    let output_path = temp_dir.path().join("filtered_max_mac");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        max_mac: Some(20),
        description: "MAC <= 20".to_string(),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    let result = runner.execute()?;

    assert_eq!(result.total_variants_output, 2);
    let stats = result.filter_stats.unwrap();
    assert_eq!(stats.rejected_by_mac, 1);

    Ok(())
}

#[test]
fn test_max_maf_filter_integration() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(100, "sample");
    let genotypes = vec![
        create_test_genotype("chr1:1000:A:T", 2, 1, 0, 100), // low MAF
        create_test_genotype("chr1:2000:G:C", 40, 30, 0, 100), // high MAF (~0.5)
    ];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "max MAF")?;
    let output_path = temp_dir.path().join("filtered_max_maf");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        max_maf: Some(0.2),
        description: "MAF <= 0.2".to_string(),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    let result = runner.execute()?;

    assert_eq!(result.total_variants_output, 1);
    let stats = result.filter_stats.unwrap();
    assert_eq!(stats.rejected_by_maf, 1);

    Ok(())
}

