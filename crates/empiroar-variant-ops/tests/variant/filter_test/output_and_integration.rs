// ============================================================================
// OUTPUT PATH VALIDATION TESTS
// ============================================================================

#[test]
fn test_validate_output_path_new_directory() {
    let temp_dir = TempDir::new().unwrap();
    let output_path = temp_dir.path().join("new_output");

    let config = VariantFilterConfig {
        input_path: "/fake/input".to_string(),
        output_path: output_path.to_string_lossy().to_string(),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    assert!(runner.validate_output_path().is_ok());
}

#[test]
fn test_validate_output_path_existing_metadata() {
    let temp_dir = TempDir::new().unwrap();
    let output_path = temp_dir.path().join("existing_dataset");
    fs::create_dir_all(&output_path).unwrap();

    // Create existing metadata.json
    let metadata_path = output_path.join("metadata.json");
    File::create(&metadata_path).unwrap();

    let config = VariantFilterConfig {
        input_path: "/fake/input".to_string(),
        output_path: output_path.to_string_lossy().to_string(),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    let result = runner.validate_output_path();

    assert!(result.is_err());
    let err_msg = result.unwrap_err().to_string();
    assert!(err_msg.contains("metadata.json"));
}

#[test]
fn test_validate_output_path_overwrite_mode_allows_existing_metadata() {
    let temp_dir = TempDir::new().unwrap();
    let output_path = temp_dir.path().join("existing_dataset");
    fs::create_dir_all(&output_path).unwrap();
    let metadata_path = output_path.join("metadata.json");
    File::create(&metadata_path).unwrap();
    let stale_chrom_dir = output_path.join("chrom=chr1");
    fs::create_dir_all(&stale_chrom_dir).unwrap();
    File::create(stale_chrom_dir.join("part-0.parquet")).unwrap();

    let config = VariantFilterConfig {
        input_path: "/fake/input".to_string(),
        output_path: output_path.to_string_lossy().to_string(),
        write_mode: WriteMode::Overwrite,
        ..Default::default()
    };
    let runner = VariantFilterRunner::new(config);
    assert!(runner.validate_output_path().is_ok());
    assert!(
        !metadata_path.exists(),
        "overwrite validation should clear stale metadata"
    );
    assert!(
        !stale_chrom_dir.exists(),
        "overwrite validation should clear stale chromosome directories"
    );
}

/// Bytes of `metadata.json` and every `chrom=` shard under a ROAR root.
fn roar_source_bytes(root: &Path) -> Vec<(String, Vec<u8>)> {
    let mut files = Vec::new();
    files.push((
        "metadata.json".to_string(),
        fs::read(root.join("metadata.json")).expect("source metadata"),
    ));
    let mut shards: Vec<_> = fs::read_dir(root)
        .expect("source root")
        .filter_map(Result::ok)
        .filter(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .starts_with("chrom=")
        })
        .collect();
    shards.sort_by_key(|entry| entry.file_name());
    for shard_dir in shards {
        let mut parts: Vec<_> = fs::read_dir(shard_dir.path())
            .expect("chromosome directory")
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .path()
                    .extension()
                    .is_some_and(|extension| extension == "parquet")
            })
            .collect();
        parts.sort_by_key(|entry| entry.file_name());
        for part in parts {
            let name = format!(
                "{}/{}",
                shard_dir.file_name().to_string_lossy(),
                part.file_name().to_string_lossy()
            );
            files.push((name, fs::read(part.path()).expect("source shard")));
        }
    }
    assert!(files.len() > 1, "fixture must contain a shard");
    files
}

fn assert_source_bytes_unchanged(root: &Path, before: &[(String, Vec<u8>)]) {
    let after = roar_source_bytes(root);
    assert_eq!(after.len(), before.len(), "a refused run must not add or drop source files");
    for ((before_name, before_bytes), (after_name, after_bytes)) in before.iter().zip(after.iter())
    {
        assert_eq!(before_name, after_name);
        assert_eq!(
            before_bytes, after_bytes,
            "{before_name} bytes must survive a refused overwrite"
        );
    }
}

/// Issue #1972: overwrite of the input root deleted `metadata.json` and the
/// only shard before the reader opened them.
#[test]
fn overwrite_of_the_input_root_refuses_before_clearing_source_bytes() {
    let sample_ids = create_sample_ids(4, "sample");
    let genotypes = vec![create_test_genotype("chr1:1000:A:T", 2, 1, 0, 4)];
    let (temp_dir, input_path) =
        create_test_roar_dataset(&sample_ids, &genotypes, "scratch-roar").unwrap();
    let root = Path::new(&input_path);
    let before = roar_source_bytes(root);

    let config = VariantFilterConfig {
        input_path: input_path.clone(),
        output_path: input_path.clone(),
        min_mac: Some(1),
        write_mode: WriteMode::Overwrite,
        ..Default::default()
    };
    let error = VariantFilterRunner::new(config)
        .execute()
        .expect_err("an overlapping overwrite must be refused");

    let message = error.to_string();
    assert!(
        message.contains("refusing to write output onto the input tree"),
        "{message}"
    );
    assert_source_bytes_unchanged(root, &before);
    drop(temp_dir);
}

/// A symlink to the input root is the same tree. Overwrite must refuse it
/// before `clear_analysis_output` follows the link and deletes the source.
#[test]
fn overwrite_through_a_symlink_to_the_input_root_leaves_source_bytes() {
    let sample_ids = create_sample_ids(4, "sample");
    let genotypes = vec![create_test_genotype("chr1:1000:A:T", 2, 1, 0, 4)];
    let (_temp_dir, input_path) =
        create_test_roar_dataset(&sample_ids, &genotypes, "scratch-roar").unwrap();
    let root = Path::new(&input_path);
    let before = roar_source_bytes(root);
    let alias = _temp_dir.path().join("alias-roar");
    std::os::unix::fs::symlink(root, &alias).unwrap();

    let config = VariantFilterConfig {
        input_path: input_path.clone(),
        output_path: alias.to_string_lossy().to_string(),
        write_mode: WriteMode::Overwrite,
        ..Default::default()
    };
    let error = VariantFilterRunner::new(config)
        .execute()
        .expect_err("a symlink to the input root must be refused");
    assert!(
        error
            .to_string()
            .contains("refusing to write output onto the input tree"),
        "{error}"
    );
    assert_source_bytes_unchanged(root, &before);
}

/// `./dataset` and `dataset/.` are the same root once `.` is dropped.
#[test]
fn overwrite_of_a_lexical_alias_of_the_input_root_leaves_source_bytes() {
    let sample_ids = create_sample_ids(4, "sample");
    let genotypes = vec![create_test_genotype("chr1:1000:A:T", 2, 1, 0, 4)];
    let (_temp_dir, input_path) =
        create_test_roar_dataset(&sample_ids, &genotypes, "scratch-roar").unwrap();
    let root = Path::new(&input_path);
    let before = roar_source_bytes(root);
    let dotted = root.join(".");

    let config = VariantFilterConfig {
        input_path: input_path.clone(),
        output_path: dotted.to_string_lossy().to_string(),
        write_mode: WriteMode::Overwrite,
        ..Default::default()
    };
    let error = VariantFilterRunner::new(config)
        .execute()
        .expect_err("a lexical alias of the input root must be refused");
    assert!(
        error
            .to_string()
            .contains("refusing to write output onto the input tree"),
        "{error}"
    );
    assert_source_bytes_unchanged(root, &before);
}

/// A child of the input root sits inside the source tree. A run would create
/// that nested dataset under the source; it must refuse before creating it.
#[test]
fn overwrite_into_a_child_of_the_input_root_leaves_source_bytes() {
    let sample_ids = create_sample_ids(4, "sample");
    let genotypes = vec![create_test_genotype("chr1:1000:A:T", 2, 1, 0, 4)];
    let (_temp_dir, input_path) =
        create_test_roar_dataset(&sample_ids, &genotypes, "scratch-roar").unwrap();
    let root = Path::new(&input_path);
    let before = roar_source_bytes(root);
    let nested = root.join("nested-out");

    let config = VariantFilterConfig {
        input_path: input_path.clone(),
        output_path: nested.to_string_lossy().to_string(),
        write_mode: WriteMode::Overwrite,
        ..Default::default()
    };
    let error = VariantFilterRunner::new(config)
        .execute()
        .expect_err("a nested overwrite must be refused");
    assert!(
        error
            .to_string()
            .contains("refusing to write output onto the input tree"),
        "{error}"
    );
    assert!(!nested.exists(), "refusal must not create the nested output");
    assert_source_bytes_unchanged(root, &before);
}

/// Output set to the parent of the input still deletes the source tree,
/// because `clear_analysis_output` removes every child of that parent.
#[test]
fn overwrite_of_the_input_parent_leaves_source_bytes() {
    let sample_ids = create_sample_ids(4, "sample");
    let genotypes = vec![create_test_genotype("chr1:1000:A:T", 2, 1, 0, 4)];
    let (_temp_dir, input_path) =
        create_test_roar_dataset(&sample_ids, &genotypes, "scratch-roar").unwrap();
    let root = Path::new(&input_path);
    let before = roar_source_bytes(root);
    let parent = root.parent().expect("dataset has a parent").to_path_buf();

    let config = VariantFilterConfig {
        input_path: input_path.clone(),
        output_path: parent.to_string_lossy().to_string(),
        write_mode: WriteMode::Overwrite,
        ..Default::default()
    };
    let error = VariantFilterRunner::new(config)
        .execute()
        .expect_err("an output that contains the input must be refused");
    assert!(
        error
            .to_string()
            .contains("refusing to write output onto the input tree"),
        "{error}"
    );
    assert_source_bytes_unchanged(root, &before);
}

/// The refuse sits above the write-mode match. Default and append must not
/// reach the source either.
#[test]
fn non_overwrite_modes_also_refuse_an_overlapping_input_root() {
    for mode in [WriteMode::ErrorIfExists, WriteMode::AppendSkipExisting] {
        let sample_ids = create_sample_ids(4, "sample");
        let genotypes = vec![create_test_genotype("chr1:1000:A:T", 2, 1, 0, 4)];
        let (_temp_dir, input_path) =
            create_test_roar_dataset(&sample_ids, &genotypes, "scratch-roar").unwrap();
        let root = Path::new(&input_path);
        let before = roar_source_bytes(root);

        let config = VariantFilterConfig {
            input_path: input_path.clone(),
            output_path: input_path.clone(),
            write_mode: mode,
            ..Default::default()
        };
        let error = VariantFilterRunner::new(config)
            .execute()
            .expect_err("every write mode must refuse an overlapping root");
        assert!(
            error
                .to_string()
                .contains("refusing to write output onto the input tree"),
            "{mode:?}: {error}"
        );
        assert_source_bytes_unchanged(root, &before);
    }
}

// ============================================================================
// FULL FILTERING INTEGRATION TESTS
// ============================================================================

#[test]
fn test_variant_filter_preserves_reference_used_metadata() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(4, "sample");
    let genotypes = vec![create_test_genotype("chr1:1000:A:T", 2, 1, 0, 4)];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "Test dataset")?;
    patch_metadata_reference_used(Path::new(&input_path), true)?;

    let output_path = temp_dir.path().join("filtered_reference_used");
    let config = VariantFilterConfig {
        input_path: input_path.clone(),
        output_path: output_path.to_string_lossy().to_string(),
        ..Default::default()
    };

    VariantFilterRunner::new(config).execute()?;

    let output_repo = ParquetGenotypeRepository::new(&output_path)?;
    assert!(
        output_repo.metadata.reference_used,
        "variant_filter must copy reference_used=true from input metadata"
    );
    Ok(())
}

#[test]
fn test_variant_filter_preserves_inferred_reference_used_from_conversion_report(
) -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(4, "sample");
    let genotypes = vec![create_test_genotype("chr1:1000:A:T", 2, 1, 0, 4)];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "Test dataset")?;
    strip_reference_used_from_metadata(Path::new(&input_path))?;
    write_minimal_conversion_report(Path::new(&input_path))?;

    let input_repo = ParquetGenotypeRepository::new(&input_path)?;
    assert!(
        input_repo.metadata.reference_used,
        "input open should infer reference_used from conversion_report.json"
    );

    let output_path = temp_dir.path().join("filtered_inferred_reference_used");
    let config = VariantFilterConfig {
        input_path: input_path.clone(),
        output_path: output_path.to_string_lossy().to_string(),
        ..Default::default()
    };

    VariantFilterRunner::new(config).execute()?;

    let output_repo = ParquetGenotypeRepository::new(&output_path)?;
    assert!(
        output_repo.metadata.reference_used,
        "variant_filter must preserve inferred reference_used through the filter path"
    );
    Ok(())
}

#[test]
fn test_include_samples_only_integration() -> Result<(), Box<dyn Error>> {
    // Create test dataset with 10 samples
    let sample_ids = create_sample_ids(10, "sample");
    let genotypes = vec![
        create_test_genotype("chr1:1000:A:T", 5, 2, 1, 10),
        create_test_genotype("chr1:2000:G:C", 3, 3, 0, 10),
        create_test_genotype("chr2:1000:C:G", 4, 1, 2, 10),
    ];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "Test dataset")?;

    // Create include samples file with subset
    let include_file = write_sample_file(
        &temp_dir,
        "include.txt",
        &["sample_0", "sample_2", "sample_5", "sample_9"],
    );

    let output_path = temp_dir.path().join("filtered_output");

    let config = VariantFilterConfig {
        input_path: input_path.clone(),
        output_path: output_path.to_string_lossy().to_string(),
        include_samples_file: Some(include_file),
        description: "Filtered to 4 samples".to_string(),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    let result = runner.execute()?;

    assert_eq!(result.total_samples_input, 10);
    assert_eq!(result.total_samples_output, 4);
    assert_eq!(result.total_variants_output, 3); // All variants should pass

    // Verify output dataset
    let output_repo = ParquetGenotypeRepository::new(&output_path)?;
    assert_eq!(output_repo.metadata.sample_ids.len(), 4);

    // Verify sample order preserved from source
    assert_eq!(output_repo.metadata.sample_ids[0], "sample_0");
    assert_eq!(output_repo.metadata.sample_ids[1], "sample_2");
    assert_eq!(output_repo.metadata.sample_ids[2], "sample_5");
    assert_eq!(output_repo.metadata.sample_ids[3], "sample_9");

    Ok(())
}

#[test]
fn test_exclude_samples_only_integration() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(10, "sample");
    let genotypes = vec![
        create_test_genotype("chr1:1000:A:T", 5, 2, 1, 10),
        create_test_genotype("chr1:2000:G:C", 3, 3, 0, 10),
    ];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "Test dataset")?;

    // Exclude some samples
    let exclude_file = write_sample_file(
        &temp_dir,
        "exclude.txt",
        &["sample_1", "sample_3", "sample_5"],
    );

    let output_path = temp_dir.path().join("filtered_output");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        exclude_samples_file: Some(exclude_file),
        description: "Excluded 3 samples".to_string(),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    let result = runner.execute()?;

    assert_eq!(result.total_samples_input, 10);
    assert_eq!(result.total_samples_output, 7);

    // Verify excluded samples are not in output
    let output_repo = ParquetGenotypeRepository::new(&output_path)?;
    let output_ids: HashSet<_> = output_repo.metadata.sample_ids.iter().collect();
    assert!(!output_ids.contains(&"sample_1".to_string()));
    assert!(!output_ids.contains(&"sample_3".to_string()));
    assert!(!output_ids.contains(&"sample_5".to_string()));

    Ok(())
}

#[test]
fn test_include_then_exclude_samples_integration() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(10, "sample");
    let genotypes = vec![create_test_genotype("chr1:1000:A:T", 5, 2, 1, 10)];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "Test dataset")?;

    // Include 6 samples, then exclude 2 of them
    let include_file = write_sample_file(
        &temp_dir,
        "include.txt",
        &[
            "sample_0", "sample_1", "sample_2", "sample_3", "sample_4", "sample_5",
        ],
    );
    let exclude_file = write_sample_file(&temp_dir, "exclude.txt", &["sample_1", "sample_4"]);

    let output_path = temp_dir.path().join("filtered_output");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        include_samples_file: Some(include_file),
        exclude_samples_file: Some(exclude_file),
        description: "Include then exclude".to_string(),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    let result = runner.execute()?;

    assert_eq!(result.total_samples_output, 4); // 6 included - 2 excluded

    let output_repo = ParquetGenotypeRepository::new(&output_path)?;
    // Verify order preserved
    assert_eq!(
        output_repo.metadata.sample_ids,
        vec!["sample_0", "sample_2", "sample_3", "sample_5"]
    );

    Ok(())
}

#[test]
fn test_mac_filter_integration() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(100, "sample");
    let genotypes = vec![
        // MAC = 4 (2 het + 1 hom_alt = 2*1 + 1*2 = 4)
        create_test_genotype("chr1:1000:A:T", 2, 1, 0, 100),
        // MAC = 15 (5 het + 5 hom_alt = 5*1 + 5*2 = 15)
        create_test_genotype("chr1:2000:G:C", 5, 5, 0, 100),
        // MAC = 30 (10 het + 10 hom_alt = 10*1 + 10*2 = 30)
        create_test_genotype("chr1:3000:C:G", 10, 10, 0, 100),
    ];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "Test dataset")?;
    let output_path = temp_dir.path().join("filtered_output");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        min_mac: Some(10),
        description: "MAC >= 10".to_string(),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    let result = runner.execute()?;

    assert_eq!(result.total_variants_input, 3);
    assert_eq!(result.total_variants_output, 2); // Only MAC >= 10 pass

    // Verify filter stats
    let stats = result.filter_stats.unwrap();
    assert_eq!(stats.rejected_by_mac, 1); // One variant rejected

    Ok(())
}

#[test]
fn test_maf_filter_integration() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(100, "sample");
    let genotypes = vec![
        // MAF = 0.02 (4 alleles / 200 = 0.02)
        create_test_genotype("chr1:1000:A:T", 2, 1, 0, 100),
        // MAF = 0.075 (15 alleles / 200 = 0.075)
        create_test_genotype("chr1:2000:G:C", 5, 5, 0, 100),
        // MAF = 0.15 (30 alleles / 200 = 0.15)
        create_test_genotype("chr1:3000:C:G", 10, 10, 0, 100),
    ];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "Test dataset")?;
    let output_path = temp_dir.path().join("filtered_output");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        min_maf: Some(0.05),
        description: "MAF >= 0.05".to_string(),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    let result = runner.execute()?;

    assert_eq!(result.total_variants_input, 3);
    assert_eq!(result.total_variants_output, 2); // MAF 0.075 and 0.15 pass

    Ok(())
}

#[test]
fn test_missingness_filter_integration() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(100, "sample");
    let genotypes = vec![
        // 2% missing
        create_test_genotype("chr1:1000:A:T", 10, 5, 2, 100),
        // 10% missing
        create_test_genotype("chr1:2000:G:C", 10, 5, 10, 100),
        // 5% missing
        create_test_genotype("chr1:3000:C:G", 10, 5, 5, 100),
    ];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "Test dataset")?;
    let output_path = temp_dir.path().join("filtered_output");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        max_missingness: Some(0.05),
        description: "Missingness <= 5%".to_string(),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    let result = runner.execute()?;

    assert_eq!(result.total_variants_output, 2); // 2% and 5% pass, 10% fails

    let stats = result.filter_stats.unwrap();
    assert_eq!(stats.rejected_by_missingness, 1);

    Ok(())
}

#[test]
fn test_combined_qc_filters_integration() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(100, "sample");
    let genotypes = vec![
        // Fails MAC (MAC = 4)
        create_test_genotype("chr1:1000:A:T", 2, 1, 0, 100),
        // Passes all (MAC = 15, MAF = 0.075, missingness = 0%)
        create_test_genotype("chr1:2000:G:C", 5, 5, 0, 100),
        // Fails missingness (10%)
        create_test_genotype("chr1:3000:C:G", 10, 10, 10, 100),
        // Passes all (MAC = 30, MAF = 0.15, missingness = 2%)
        create_test_genotype("chr2:1000:A:G", 10, 10, 2, 100),
    ];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "Test dataset")?;
    let output_path = temp_dir.path().join("filtered_output");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        min_mac: Some(10),
        min_maf: Some(0.05),
        max_missingness: Some(0.05),
        description: "Combined filters".to_string(),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    let result = runner.execute()?;

    assert_eq!(result.total_variants_input, 4);
    assert_eq!(result.total_variants_output, 2); // Only chr1:2000 and chr2:1000 pass

    Ok(())
}

#[test]
fn test_sample_and_variant_filtering_combined() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(100, "sample");
    let genotypes = vec![
        create_test_genotype("chr1:1000:A:T", 5, 5, 0, 100),
        create_test_genotype("chr1:2000:G:C", 5, 5, 0, 100),
    ];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "Test dataset")?;

    // Include only 50 samples
    let include_samples: Vec<&str> = (0..50)
        .map(|i| {
            // This is a workaround to create static strings
            let s = format!("sample_{}", i);
            Box::leak(s.into_boxed_str()) as &str
        })
        .collect();
    let include_file = write_sample_file(&temp_dir, "include.txt", &include_samples);

    let output_path = temp_dir.path().join("filtered_output");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        include_samples_file: Some(include_file),
        min_mac: Some(5),
        description: "Sample and variant filter".to_string(),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    let result = runner.execute()?;

    assert_eq!(result.total_samples_output, 50);
    // Note: The MAC will be recalculated on the 50 filtered samples

    Ok(())
}

#[test]
fn test_variant_list_filter_integration() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(100, "sample");
    let genotypes = vec![
        create_test_genotype("chr1:1000:A:T", 10, 5, 0, 100),
        create_test_genotype("chr1:2000:G:C", 10, 5, 0, 100),
        create_test_genotype("chr1:3000:C:G", 10, 5, 0, 100),
    ];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "Test dataset")?;

    // Only include 2 of 3 variants
    let variant_file = write_variant_file(
        &temp_dir,
        "variants.txt",
        &["chr1:1000:A:T", "chr1:3000:C:G"],
    );

    let output_path = temp_dir.path().join("filtered_output");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        variant_list_file: Some(variant_file),
        description: "Variant list filter".to_string(),
        ..Default::default()
    };

    let runner = VariantFilterRunner::new(config);
    let result = runner.execute()?;

    assert_eq!(result.total_variants_input, 3);
    assert_eq!(result.total_variants_output, 2);

    let stats = result.filter_stats.unwrap();
    assert_eq!(stats.rejected_by_variant_list, 1);

    Ok(())
}

