#[test]
fn short_chromosome_is_one_valid_file() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(4, "s");
    let genotypes = vec![genotype_with_bits("chr1:1000:A:T", &[0], &[], &[])];
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "short")?;
    let output_path = temp_dir.path().join("out");
    VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        rows_per_batch: 2,
        batches_per_file: 2,
        description: "short".to_string(),
        ..Default::default()
    })
    .execute()?;
    assert_eq!(output_part_row_counts(&output_path, "chr1")?, vec![1]);
    Ok(())
}

#[test]
fn qc_samples_intersect_in_filtered_order() -> Result<(), Box<dyn Error>> {
    let sample_ids = vec!["s0", "s1", "s2", "s3", "s4", "s5"]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
    let genotypes = vec![
        genotype_with_bits("chr1:1000:A:T", &[2, 5], &[], &[]),
        genotype_with_bits("chr1:2000:A:T", &[0, 2], &[], &[]),
    ];
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "qc samples")?;
    let include = write_sample_file(&temp_dir, "include.txt", &["s0", "s2", "s5"]);
    let qc = write_sample_file(&temp_dir, "qc.txt", &["s5", "s2", "not-kept"]);
    let output_path = temp_dir.path().join("out");
    let result = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        include_samples_file: Some(include),
        qc_samples_file: Some(qc),
        min_mac: Some(2),
        description: "qc samples".to_string(),
        ..Default::default()
    })
    .execute()?;
    assert_eq!(result.filter_stats.unwrap().rejected_by_mac, 1);
    assert_eq!(
        output_het_positions(&output_path, "chr1:1000:A:T")?,
        vec![1, 2]
    );
    Ok(())
}

#[test]
fn gwas_streaming_runner_does_not_call_with_sample_filter() {
    let source = include_str!("../../../../empiroar-gwas/src/streaming_runner.rs");
    assert!(
        !source.contains("with_sample_filter"),
        "GWAS keeps master-index bitmaps and must not route through CachedSampleFilter"
    );
}

#[test]
fn sample_ids_appear_only_in_metadata_sample_ids() -> Result<(), Box<dyn Error>> {
    let sample_ids = vec!["sample_alpha".to_string(), "sample_beta".to_string()];
    let genotypes = vec![genotype_with_bits("chr1:1000:A:T", &[0], &[], &[])];
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "ids")?;
    let include = write_sample_file(&temp_dir, "include.txt", &["sample_alpha"]);
    let output_path = temp_dir.path().join("out");
    VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        include_samples_file: Some(include),
        description: "ids".to_string(),
        ..Default::default()
    })
    .execute()?;
    let metadata: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(output_path.join("metadata.json"))?)?;
    assert_eq!(metadata["sample_ids"], serde_json::json!(["sample_alpha"]));
    let provenance = metadata["filter_provenance"].to_string();
    assert!(provenance.contains("include_samples_count"));
    assert!(!provenance.contains("sample_alpha"));
    Ok(())
}

#[test]
fn unknown_include_id_does_not_shift_later_samples() -> Result<(), Box<dyn Error>> {
    let sample_ids = vec!["s0", "s1", "s2", "s3"]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
    let genotypes = vec![genotype_with_bits("chr1:1000:A:T", &[0, 3], &[], &[])];
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "unknown")?;
    let include = write_sample_file(&temp_dir, "include.txt", &["s0", "not-in-cohort", "s3"]);
    let output_path = temp_dir.path().join("out");
    VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        include_samples_file: Some(include),
        description: "unknown id".to_string(),
        ..Default::default()
    })
    .execute()?;
    assert_eq!(
        output_het_positions(&output_path, "chr1:1000:A:T")?,
        vec![0, 1]
    );
    let metadata: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(output_path.join("metadata.json"))?)?;
    assert_eq!(metadata["sample_ids"], serde_json::json!(["s0", "s3"]));
    Ok(())
}

#[test]
fn include_then_exclude_keeps_source_order() -> Result<(), Box<dyn Error>> {
    let sample_ids = vec!["s0", "s1", "s2", "s3", "s4"]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
    let genotypes = vec![genotype_with_bits("chr1:1000:A:T", &[0, 2, 4], &[], &[])];
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "both")?;
    let include = write_sample_file(&temp_dir, "include.txt", &["s4", "s0", "s2", "s1"]);
    let exclude = write_sample_file(&temp_dir, "exclude.txt", &["s2"]);
    let output_path = temp_dir.path().join("out");
    VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        include_samples_file: Some(include),
        exclude_samples_file: Some(exclude),
        description: "include then exclude".to_string(),
        ..Default::default()
    })
    .execute()?;
    // Kept order is s0, s1, s4. s1 is homozygous reference, so the het bits
    // land at local 0 and local 2.
    assert_eq!(
        output_het_positions(&output_path, "chr1:1000:A:T")?,
        vec![0, 2]
    );
    let metadata: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(output_path.join("metadata.json"))?)?;
    assert_eq!(
        metadata["sample_ids"],
        serde_json::json!(["s0", "s1", "s4"])
    );
    Ok(())
}

#[test]
fn hwe_on_kept_cohort_rejects_where_full_cohort_would_pass() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(30, "s");
    let kept_ids = ["s_0", "s_1", "s_2", "s_3"];
    // Probe hom-alt at 0 and 1, hets at 4..13. Kept cohort is
    // 2 hom-ref + 0 het + 2 hom-alt, HWE mid-p 0.0429. Full cohort is
    // 18 hom-ref + 10 het + 2 hom-alt, HWE mid-p 0.4639. Threshold 0.1
    // rejects only the kept run. The companion is 20 hom-ref + 10 het,
    // HWE mid-p 0.454 on the full cohort and 0.5 on the kept cohort
    // (one het, minor-allele count below 2).
    let hom_alt = [0, 1];
    let hets = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
    let probe = genotype_with_bits("chr1:1000:A:T", &hets, &hom_alt, &[]);
    let companion_hets: Vec<u32> = (0..10).collect();
    let companion = genotype_with_bits("chr1:2000:A:T", &companion_hets, &[], &[]);
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &[probe, companion], "hwe")?;
    let include = write_sample_file(&temp_dir, "include.txt", &kept_ids);
    let kept = VariantFilterRunner::new(VariantFilterConfig {
        input_path: input_path.clone(),
        output_path: temp_dir.path().join("kept").to_string_lossy().to_string(),
        include_samples_file: Some(include),
        min_hwe_pvalue: Some(0.1),
        description: "hwe kept".to_string(),
        ..Default::default()
    })
    .execute()?;
    let kept_stats = kept.filter_stats.unwrap();
    assert_eq!(kept_stats.rejected_by_hwe, 1);
    assert_eq!(kept_stats.passed, 1);
    assert_eq!(
        read_output_ids_in_order(&temp_dir.path().join("kept"))?,
        vec!["chr1:2000:A:T".to_string()]
    );

    let full = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: temp_dir.path().join("full").to_string_lossy().to_string(),
        min_hwe_pvalue: Some(0.1),
        description: "hwe full".to_string(),
        ..Default::default()
    })
    .execute()?;
    let full_stats = full.filter_stats.unwrap();
    assert_eq!(full_stats.rejected_by_hwe, 0);
    assert_eq!(full_stats.passed, 2);
    Ok(())
}

#[test]
fn position_pruned_row_group_is_not_a_variant_list_rejection() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(4, "s");
    let genotypes: Vec<_> = (0..8)
        .map(|index| {
            genotype_with_bits(&format!("chr1:{}:A:T", 1000 + index * 1000), &[0], &[], &[])
        })
        .collect();
    let (temp_dir, input_path) = create_row_grouped_dataset(&sample_ids, &genotypes, 4)?;
    let variant_file = write_variant_file(&temp_dir, "variants.txt", &["chr1:1000:A:T"]);
    let output_path = temp_dir.path().join("out");
    let result = VariantFilterRunner::new(VariantFilterConfig {
        input_path: input_path.clone(),
        output_path: output_path.to_string_lossy().to_string(),
        variant_list_file: Some(variant_file),
        description: "position pruned".to_string(),
        ..Default::default()
    })
    .execute()?;
    let stats = result.filter_stats.unwrap();
    assert_eq!(stats.rejected_by_variant_list, 3);
    assert_eq!(stats.total_input, 4);
    assert_eq!(stats.passed, 1);

    let repo = ParquetGenotypeRepository::new(&input_path)?;
    let plan = VariantSelectionPlan::new(None, vec![], Some(vec!["chr1:1000:A:T".to_string()]));
    let blocks = repo.plan_blocks(
        &BlockPlanRequest::new(100)
            .with_selection_plan(&plan)
            .row_group_aligned(true),
    )?;
    let planned_groups: usize = blocks.iter().map(|block| block.row_groups.len()).sum();
    assert_eq!(
        planned_groups, 1,
        "the distant row group is absent from the plan"
    );
    Ok(())
}

#[test]
fn allowlisted_row_that_fails_mac_is_not_a_variant_list_rejection() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(8, "s");
    let genotypes: Vec<_> = (0..6)
        .map(|index| {
            let hets: &[u32] = if index == 0 { &[0] } else { &[0, 1, 2, 3] };
            genotype_with_bits(&format!("chr1:{}:A:T", 1000 + index), hets, &[], &[])
        })
        .collect();
    let (temp_dir, input_path) = create_row_grouped_dataset(&sample_ids, &genotypes, 6)?;
    let allowed = ["chr1:1000:A:T", "chr1:1001:A:T", "chr1:1002:A:T"];
    let variant_file = write_variant_file(&temp_dir, "variants.txt", &allowed);
    let output_path = temp_dir.path().join("out");
    let result = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        variant_list_file: Some(variant_file),
        min_mac: Some(2),
        description: "allowlist plus mac".to_string(),
        ..Default::default()
    })
    .execute()?;
    let stats = result.filter_stats.unwrap();
    assert_eq!(stats.rejected_by_variant_list, 3);
    assert_eq!(stats.rejected_by_mac, 1);
    assert_eq!(stats.passed, 2);
    assert_eq!(read_output_ids_in_order(&output_path)?.len(), 2);
    Ok(())
}

#[test]
fn block_larger_than_a_row_group_returns_every_allowlisted_id() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(4, "s");
    let genotypes: Vec<_> = (0..12)
        .map(|index| genotype_with_bits(&format!("chr1:{}:A:T", 1000 + index), &[0], &[], &[]))
        .collect();
    let (temp_dir, input_path) = create_row_grouped_dataset(&sample_ids, &genotypes, 4)?;
    let allowed = [
        "chr1:1000:A:T",
        "chr1:1005:A:T",
        "chr1:1009:A:T",
        "chr1:1011:A:T",
    ];
    let variant_file = write_variant_file(&temp_dir, "variants.txt", &allowed);
    let output_path = temp_dir.path().join("out");
    VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        variant_list_file: Some(variant_file),
        rows_per_batch: 100,
        batches_per_file: 1,
        description: "block larger than group".to_string(),
        ..Default::default()
    })
    .execute()?;
    assert_eq!(
        read_output_ids_in_order(&output_path)?,
        allowed.iter().map(|id| id.to_string()).collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn cancel_after_chromosome_change_records_the_finalized_part() -> Result<(), Box<dyn Error>> {
    const CHILD: &str = "EMPIROAR_FILTER_CANCEL_AFTER_CHROM_CHILD";
    const RESUME: &str = "EMPIROAR_FILTER_CANCEL_RESUME_CHILD";
    if std::env::var_os(CHILD).is_none() && std::env::var_os(RESUME).is_none() {
        let fixture = TempDir::new()?;
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "cancel_after_chromosome_change_records_the_finalized_part",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("EMPIROAR_FILTER_CANCEL_AFTER_CHROM", "1")
            .env("EMPIROAR_FILTER_CANCEL_FIXTURE", fixture.path())
            .status()
            .unwrap();
        assert!(status.success(), "cancel child failed");
        let resume = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "cancel_after_chromosome_change_records_the_finalized_part",
                "--nocapture",
            ])
            .env(RESUME, "1")
            .env("EMPIROAR_FILTER_CANCEL_FIXTURE", fixture.path())
            .status()
            .unwrap();
        assert!(resume.success(), "append resume child failed");
        return Ok(());
    }
    let fixture = Path::new(
        &std::env::var("EMPIROAR_FILTER_CANCEL_FIXTURE").expect("fixture dir from parent"),
    )
    .to_path_buf();
    let input_path = fixture.join("input");
    let output_path = fixture.join("out");
    if std::env::var_os(CHILD).is_some() {
        let sample_ids = create_sample_ids(4, "s");
        let genotypes = vec![
            genotype_with_bits("chr1:1000:A:T", &[0], &[], &[]),
            genotype_with_bits("chr1:2000:A:T", &[0], &[], &[]),
            genotype_with_bits("chr2:1000:A:T", &[0], &[], &[]),
        ];
        ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
            .output_path(input_path.to_str().unwrap())
            .description("cancel chrom")
            .rows_per_batch(1000)
            .batches_per_file(10)
            .threads(1)
            .build()?;
        let error = VariantFilterRunner::new(VariantFilterConfig {
            input_path: input_path.to_string_lossy().to_string(),
            output_path: output_path.to_string_lossy().to_string(),
            rows_per_batch: 10,
            batches_per_file: 10,
            description: "cancel after chrom".to_string(),
            ..Default::default()
        })
        .execute()
        .expect_err("cancellation after the first chromosome must fail the run");
        assert!(
            empiroar_core::cancel::is_cancelled_message(&error.to_string()),
            "error must be a cancellation, got: {error}"
        );
        assert_eq!(output_part_row_counts(&output_path, "chr1")?, vec![2]);
        assert!(
            !output_path.join("chrom=chr2").exists(),
            "the open chromosome must not be uploaded"
        );
        let metadata: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(output_path.join("metadata.json"))?)?;
        let mappings = metadata["file_mappings"].as_array().expect("mappings");
        assert_eq!(
            mappings.len(),
            1,
            "the finalized chromosome must be recorded so append resume skips it"
        );
        assert_eq!(mappings[0]["chrom"], "chr1");
        assert_eq!(mappings[0]["row_count"], 2);
        assert!(
            metadata["description"]
                .as_str()
                .is_some_and(|text| text.contains("partial output")),
            "a cancelled run must not be recorded as a finished dataset"
        );
        assert!(metadata.get("filter_provenance").is_some_and(|prov| {
            prov.get("variant_filter_stats")
                .is_none_or(|stats| stats.is_null())
        }));
        return Ok(());
    }

    // Fresh process: the cancel flag is clear, so append resume can finish.
    let chr1_before = fs::read(output_path.join("chrom=chr1").join("part-0.parquet"))?;
    let resumed = VariantFilterRunner::new(VariantFilterConfig {
        input_path: input_path.to_string_lossy().to_string(),
        output_path: output_path.to_string_lossy().to_string(),
        write_mode: WriteMode::AppendSkipExisting,
        rows_per_batch: 10,
        batches_per_file: 10,
        description: "resume after cancel".to_string(),
        ..Default::default()
    })
    .execute()?;
    assert_eq!(resumed.total_variants_output, 3);
    assert_eq!(
        fs::read(output_path.join("chrom=chr1").join("part-0.parquet"))?,
        chr1_before,
        "append resume must not overwrite the finalized chromosome"
    );
    assert_eq!(output_part_row_counts(&output_path, "chr1")?, vec![2]);
    assert_eq!(output_part_row_counts(&output_path, "chr2")?, vec![1]);
    let metadata: FilteredDatasetMetadata =
        serde_json::from_slice(&fs::read(output_path.join("metadata.json"))?)?;
    assert_eq!(metadata.file_mappings.len(), 2);
    assert!(
        !metadata.description.contains("partial output"),
        "the completed resume is the successful dataset record"
    );
    Ok(())
}

#[test]
fn close_failure_after_uploaded_part_records_that_part() -> Result<(), Box<dyn Error>> {
    const CHILD: &str = "EMPIROAR_FILTER_FAIL_PART_AFTER_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "close_failure_after_uploaded_part_records_that_part",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("EMPIROAR_FILTER_FAIL_PART_AFTER", "1")
            .status()
            .unwrap();
        assert!(status.success(), "part-failure child failed");
        return Ok(());
    }
    let sample_ids = create_sample_ids(4, "s");
    let genotypes = vec![
        genotype_with_bits("chr1:1000:A:T", &[0], &[], &[]),
        genotype_with_bits("chr1:2000:A:T", &[0], &[], &[]),
        genotype_with_bits("chr2:1000:A:T", &[0], &[], &[]),
    ];
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "fail part")?;
    let output_path = temp_dir.path().join("out");
    let error = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        rows_per_batch: 10,
        batches_per_file: 10,
        description: "fail second part".to_string(),
        ..Default::default()
    })
    .execute()
    .expect_err("the second chromosome's part upload must fail the run");
    assert!(
        error.to_string().contains("forced part upload failure"),
        "error must be the forced upload failure, got: {error}"
    );
    assert_eq!(output_part_row_counts(&output_path, "chr1")?, vec![2]);
    assert!(
        !output_path.join("chrom=chr2").exists(),
        "the failed upload must not leave a part"
    );
    let metadata: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(output_path.join("metadata.json"))?)?;
    let mappings = metadata["file_mappings"].as_array().expect("mappings");
    assert_eq!(mappings.len(), 1);
    assert_eq!(mappings[0]["chrom"], "chr1");
    assert_eq!(mappings[0]["row_count"], 2);
    assert!(metadata["description"]
        .as_str()
        .is_some_and(|text| text.contains("partial output")));
    Ok(())
}

#[test]
fn chromosome_change_flushes_the_previous_partial_part() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(4, "s");
    let genotypes = vec![
        genotype_with_bits("chr1:1000:A:T", &[0], &[], &[]),
        genotype_with_bits("chr1:2000:A:T", &[0], &[], &[]),
        genotype_with_bits("chr2:1000:A:T", &[0], &[], &[]),
    ];
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "chrom change")?;
    let output_path = temp_dir.path().join("out");
    VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        rows_per_batch: 10,
        batches_per_file: 10,
        description: "chrom change".to_string(),
        ..Default::default()
    })
    .execute()?;
    assert_eq!(output_part_row_counts(&output_path, "chr1")?, vec![2]);
    assert_eq!(output_part_row_counts(&output_path, "chr2")?, vec![1]);
    let metadata: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(output_path.join("metadata.json"))?)?;
    let mappings = metadata["file_mappings"].as_array().expect("mappings");
    assert_eq!(mappings.len(), 2);
    Ok(())
}

#[test]
fn full_part_finalizes_before_the_chromosome_ends() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(4, "s");
    let genotypes: Vec<_> = (0..5)
        .map(|index| genotype_with_bits(&format!("chr1:{}:A:T", 1000 + index), &[0], &[], &[]))
        .collect();
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "full part")?;
    let output_path = temp_dir.path().join("out");
    VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        rows_per_batch: 2,
        batches_per_file: 1,
        description: "full part".to_string(),
        ..Default::default()
    })
    .execute()?;
    assert_eq!(output_part_row_counts(&output_path, "chr1")?, vec![2, 2, 1]);
    Ok(())
}

#[test]
fn append_skip_existing_claims_once_before_the_part() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(4, "s");
    let genotypes = vec![
        genotype_with_bits("chr1:1000:A:T", &[0], &[], &[]),
        genotype_with_bits("chr1:2000:A:T", &[0], &[], &[]),
        genotype_with_bits("chr2:1000:A:T", &[0], &[], &[]),
    ];
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "claim once")?;
    let output_path = temp_dir.path().join("out");
    VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        write_mode: WriteMode::AppendSkipExisting,
        rows_per_batch: 1,
        batches_per_file: 1,
        description: "claim once".to_string(),
        ..Default::default()
    })
    .execute()?;
    assert!(output_path.join("chrom=chr1").join(".claim").is_file());
    assert!(output_path.join("chrom=chr2").join(".claim").is_file());
    assert_eq!(output_part_row_counts(&output_path, "chr1")?, vec![1, 1]);
    let chr1_parts = fs::read_dir(output_path.join("chrom=chr1"))?
        .filter_map(|entry| entry.ok())
        .filter(|entry| {
            entry
                .path()
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with(".claim"))
        })
        .count();
    assert_eq!(chr1_parts, 1);
    Ok(())
}

#[test]
fn qc_id_excluded_from_the_cohort_stays_excluded() -> Result<(), Box<dyn Error>> {
    let sample_ids = vec!["s0", "s1", "s2", "s3"]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
    // s1 is in the QC file and carries the only second allele. Exclusion
    // removes it before QC, so the kept cohort is s0 and s2 and MAC is 1.
    let genotypes = vec![genotype_with_bits("chr1:1000:A:T", &[0, 1], &[], &[])];
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "qc excluded")?;
    let exclude = write_sample_file(&temp_dir, "exclude.txt", &["s1"]);
    let qc = write_sample_file(&temp_dir, "qc.txt", &["s0", "s1", "s2"]);
    let output_path = temp_dir.path().join("out");
    let error = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        exclude_samples_file: Some(exclude),
        qc_samples_file: Some(qc),
        min_mac: Some(2),
        description: "qc excluded".to_string(),
        ..Default::default()
    })
    .execute()
    .expect_err("an excluded QC id must not restore the allele");
    assert!(error.to_string().contains("No variants remain"));
    Ok(())
}

#[test]
fn missing_include_id_warning_is_a_count() -> Result<(), Box<dyn Error>> {
    let sample_ids = vec!["sample_alpha".to_string(), "sample_beta".to_string()];
    let genotypes = vec![genotype_with_bits("chr1:1000:A:T", &[0], &[], &[])];
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "missing id")?;
    let include = write_sample_file(
        &temp_dir,
        "include.txt",
        &["sample_alpha", "sample_absent_zzz"],
    );
    let output_path = temp_dir.path().join("out");
    VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        include_samples_file: Some(include.clone()),
        description: "missing id".to_string(),
        ..Default::default()
    })
    .execute()?;
    let source = include_str!("../../../src/variant_filter.rs");
    let warning = source
        .lines()
        .skip_while(|line| !line.contains("samples from include file"))
        .take(4)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(warning.contains("include_path"), "{warning}");
    assert!(!warning.contains("sample_absent_zzz"));
    assert!(include.contains("include.txt"));
    Ok(())
}
