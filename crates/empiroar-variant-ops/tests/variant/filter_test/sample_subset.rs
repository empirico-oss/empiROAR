/// Regression for the orientation round-trip: a panel row written with
/// `encoded_allele_flip=true` must survive variant-filter. The write path
/// deserializes the genotype blob (which carries no orientation, so it defaults
/// to PROVISIONAL_PLINK flip=false) and must re-apply the authoritative sidecar
/// orientation rather than strict-validate against the provisional default.
/// Before the fix this returned `Err("orientation mismatch on write ...")`.
#[test]
fn variant_filter_preserves_allele_flipped_rows() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(100, "sample");
    let mut flipped = create_test_genotype("chr1:800:A:G", 10, 5, 0, 100);
    flipped.set_encoded_allele_flip(true);
    let genotypes = vec![flipped, create_test_genotype("chr1:900:C:T", 10, 5, 0, 100)];

    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "flip fixture")?;

    // Allowlist keeps the flipped row (and the flat row, to prove mixed batches work).
    let variant_file = write_variant_file(&temp_dir, "ids.txt", &["chr1:800:A:G", "chr1:900:C:T"]);
    let output_path = temp_dir.path().join("filtered_flip");

    let config = VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        variant_list_file: Some(variant_file),
        description: "flip round-trip".to_string(),
        write_mode: WriteMode::Overwrite,
        ..Default::default()
    };

    // The bug is that this errors on the flipped row; the fix makes it succeed.
    let result = VariantFilterRunner::new(config).execute()?;
    assert_eq!(result.total_variants_output, 2);

    // The flip flag must survive the round-trip (guards a fix that drops it).
    let flags = read_output_flip_flags(&output_path);
    assert!(
        flags.contains(&true),
        "the encoded_allele_flip=true row must be preserved through variant-filter, got {flags:?}"
    );

    Ok(())
}
/// End-to-end coverage of the decode-ahead pipeline: a multi-chromosome dataset
/// large enough to span many decode blocks (block_size = rows_per_batch *
/// batches_per_file = 2) is filtered with `min_mac`. Because blocks decode
/// concurrently and complete out of order, this asserts the ordered prefetch
/// still delivers per-chromosome position-monotone output equal to the expected
/// passing subset, and that the filter stats match.
#[test]
fn test_pipelined_multiblock_preserves_order_and_parity() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(100, "sample");
    let mut genotypes = Vec::new();
    let mut expected_pass = Vec::new();
    // Two chromosomes, strictly increasing positions. Even index -> MAC 30
    // (passes min_mac=10); odd index -> MAC 1 (rejected).
    for chrom in ["chr1", "chr2"] {
        for i in 0..24u32 {
            let pos = 1000 + i * 10;
            let id = format!("{chrom}:{pos}:A:T");
            let (het, hom_alt) = if i % 2 == 0 { (10, 10) } else { (1, 0) };
            genotypes.push(create_test_genotype(&id, het, hom_alt, 0, 100));
            if i % 2 == 0 {
                expected_pass.push(id);
            }
        }
    }
    let total = genotypes.len();

    let (temp_dir, input_path) =
        create_test_roar_dataset(&sample_ids, &genotypes, "multiblock pipeline")?;
    let output_path = temp_dir.path().join("filtered_multiblock");

    let result = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        min_mac: Some(10),
        // Small block_size so the plan spans many decode blocks.
        rows_per_batch: 2,
        batches_per_file: 1,
        description: "multiblock".to_string(),
        ..Default::default()
    })
    .execute()?;

    assert_eq!(result.total_variants_input, total);
    assert_eq!(result.total_variants_output, expected_pass.len());
    let stats = result
        .filter_stats
        .expect("filter stats present with min_mac");
    assert_eq!(stats.rejected_by_mac, total - expected_pass.len());

    let observed = read_output_ids_in_order(&output_path)?;
    assert_eq!(
        observed, expected_pass,
        "decode-ahead output must equal the expected passing subset in per-chromosome position order"
    );

    // Explicitly assert per-chromosome position monotonicity.
    let mut last_by_chrom: std::collections::HashMap<String, u32> =
        std::collections::HashMap::new();
    for id in &observed {
        let parts: Vec<&str> = id.split(':').collect();
        let chrom = parts[0].to_string();
        let pos: u32 = parts[1].parse().unwrap();
        if let Some(prev) = last_by_chrom.get(&chrom) {
            assert!(
                pos >= *prev,
                "positions must be non-decreasing within {chrom}: {pos} after {prev}"
            );
        }
        last_by_chrom.insert(chrom, pos);
    }

    Ok(())
}
#[test]
fn mac_failure_on_kept_samples_writes_no_row() -> Result<(), Box<dyn Error>> {
    let sample_ids = vec!["s0", "s1", "s2", "s3", "s4", "s5"]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
    let genotypes = vec![genotype_with_bits("chr1:1000:A:T", &[0], &[], &[])];
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "mac fail")?;
    let include = write_sample_file(&temp_dir, "include.txt", &["s0", "s2", "s5"]);
    let output_path = temp_dir.path().join("out");
    let error = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        include_samples_file: Some(include),
        min_mac: Some(2),
        description: "mac fail".to_string(),
        ..Default::default()
    })
    .execute()
    .expect_err("kept MAC 1 must reject the only variant");
    assert!(error.to_string().contains("No variants remain"));
    Ok(())
}

#[test]
fn passing_mac_writes_remapped_kept_indices() -> Result<(), Box<dyn Error>> {
    let sample_ids = vec!["s0", "s1", "s2", "s3", "s4", "s5"]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
    let genotypes = vec![genotype_with_bits("chr1:1000:A:T", &[0, 2], &[], &[])];
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "mac pass")?;
    let include = write_sample_file(&temp_dir, "include.txt", &["s0", "s2", "s5"]);
    let output_path = temp_dir.path().join("out");
    VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        include_samples_file: Some(include),
        min_mac: Some(2),
        description: "mac pass".to_string(),
        ..Default::default()
    })
    .execute()?;
    assert_eq!(
        output_het_positions(&output_path, "chr1:1000:A:T")?,
        vec![0, 1]
    );
    Ok(())
}

#[test]
fn mac_counted_on_full_cohort_would_wrongly_pass() -> Result<(), Box<dyn Error>> {
    let sample_ids = vec!["s0", "s1", "s2", "s3"]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
    let genotypes = vec![genotype_with_bits("chr1:1000:A:T", &[0, 2], &[], &[])];
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "wrong cohort")?;
    let include = write_sample_file(&temp_dir, "include.txt", &["s0", "s1"]);
    let output_path = temp_dir.path().join("out");
    let result = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        include_samples_file: Some(include),
        min_mac: Some(2),
        description: "wrong cohort".to_string(),
        ..Default::default()
    })
    .execute();
    let error = result.expect_err("kept MAC 1 must reject the only variant");
    assert!(error.to_string().contains("No variants remain"));
    Ok(())
}

#[test]
fn missingness_uses_the_kept_denominator() -> Result<(), Box<dyn Error>> {
    let sample_ids = vec!["s0", "s1", "s2", "s3"]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
    let genotypes = vec![
        genotype_with_bits("chr1:1000:A:T", &[0], &[], &[1]),
        genotype_with_bits("chr1:2000:A:T", &[0], &[], &[1, 2]),
    ];
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "missing")?;
    let include = write_sample_file(&temp_dir, "include.txt", &["s0", "s1", "s2"]);
    let output_path = temp_dir.path().join("out");
    let result = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        include_samples_file: Some(include),
        max_missingness: Some(0.4),
        description: "missing".to_string(),
        ..Default::default()
    })
    .execute()?;
    assert_eq!(result.filter_stats.unwrap().rejected_by_missingness, 1);
    assert_eq!(
        read_output_ids_in_order(&output_path)?,
        vec!["chr1:1000:A:T".to_string()]
    );
    Ok(())
}

#[test]
fn no_sample_subset_keeps_input_bits() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(8, "s");
    let mut missings = Bitmap::new();
    missings.add_range(2..6);
    let genotype = ETXRoaringGenotype::from_bitmaps(
        "chr1:1000:A:T".to_string(),
        Bitmap::of(&[0, 1]),
        Bitmap::new(),
        missings,
        empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
    );
    let failing = genotype_with_bits("chr1:2000:A:T", &[], &[], &[]);
    let (temp_dir, input_path) =
        create_test_roar_dataset(&sample_ids, &[genotype, failing], "identity")?;
    let output_path = temp_dir.path().join("out");
    let result = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        min_mac: Some(1),
        description: "identity".to_string(),
        ..Default::default()
    })
    .execute()?;
    assert_eq!(result.filter_stats.unwrap().rejected_by_mac, 1);
    assert_eq!(
        output_het_positions(&output_path, "chr1:1000:A:T")?,
        vec![0, 1]
    );
    Ok(())
}

#[test]
fn first_matching_rejection_leaves_later_counters_zero() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(10, "s");
    let filter = ConvertVariantFilter::new(
        None, qc_thresholds(
        Some(2),
        None,
        Some(0.2),
        None,
        Some(0.2)),
        None,
        None,
        &sample_ids,
    )?
    .expect("thresholds are set");
    // 10 samples. Row 1: MAC 1, MAF 0.125, missingness 0.6 — min_mac wins.
    // Row 2: MAC 2, MAF 0.1, missingness 0 — min_maf wins. Missingness stays 0.
    let mac_row = genotype_with_bits("chr1:1000:A:T", &[0], &[], &[1, 2, 3, 4, 5, 6]);
    let maf_row = genotype_with_bits("chr1:2000:A:T", &[0, 1], &[], &[]);
    let (mac_passes, mac_stats) = filter.passes_filter(&mac_row);
    let (maf_passes, maf_stats) = filter.passes_filter(&maf_row);
    assert!(!mac_passes);
    assert!(!maf_passes);
    assert_eq!(mac_stats.rejected_by_mac, 1);
    assert_eq!(mac_stats.rejected_by_maf, 0);
    assert_eq!(mac_stats.rejected_by_missingness, 0);
    assert_eq!(maf_stats.rejected_by_mac, 0);
    assert_eq!(maf_stats.rejected_by_maf, 1);
    assert_eq!(maf_stats.rejected_by_missingness, 0);

    // The runner refuses a run that writes nothing, so the same two rows ride
    // with one variant that clears every threshold.
    let passing = genotype_with_bits("chr1:3000:A:T", &[0, 1, 2, 3, 4], &[], &[]);
    let (temp_dir, input_path) =
        create_test_roar_dataset(&sample_ids, &[mac_row, maf_row, passing], "first")?;
    let output_path = temp_dir.path().join("out");
    let result = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        min_mac: Some(2),
        min_maf: Some(0.2),
        max_missingness: Some(0.2),
        description: "first".to_string(),
        ..Default::default()
    })
    .execute()?;
    let stats = result.filter_stats.unwrap();
    assert_eq!(stats.rejected_by_mac, 1);
    assert_eq!(stats.rejected_by_maf, 1);
    assert_eq!(stats.rejected_by_missingness, 0);
    assert_eq!(stats.passed, 1);
    Ok(())
}

#[test]
fn opened_row_group_with_many_misses_counts_each_skipped_row() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(4, "s");
    let genotypes: Vec<_> = (0..20)
        .map(|index| genotype_with_bits(&format!("chr1:{}:A:T", 1000 + index), &[0], &[], &[]))
        .collect();
    let (temp_dir, input_path) = create_row_grouped_dataset(&sample_ids, &genotypes, 20)?;
    let variant_file = write_variant_file(
        &temp_dir,
        "variants.txt",
        &["chr1:1000:A:T", "chr1:1007:A:T", "chr1:1019:A:T"],
    );
    let output_path = temp_dir.path().join("out");
    let result = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        variant_list_file: Some(variant_file),
        description: "many misses".to_string(),
        ..Default::default()
    })
    .execute()?;
    let stats = result.filter_stats.unwrap();
    assert_eq!(stats.rejected_by_variant_list, 17);
    assert_eq!(stats.total_input, 20);
    assert_eq!(stats.passed, 3);
    Ok(())
}

#[test]
fn opened_row_group_partial_allowlist_counts_skipped_rows() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(4, "s");
    let genotypes: Vec<_> = (0..8)
        .map(|index| genotype_with_bits(&format!("chr1:{}:A:T", 1000 + index), &[0], &[], &[]))
        .collect();
    let (temp_dir, input_path) = create_row_grouped_dataset(&sample_ids, &genotypes, 8)?;
    let variant_file = write_variant_file(
        &temp_dir,
        "variants.txt",
        &["chr1:1000:A:T", "chr1:1002:A:T", "chr1:1004:A:T"],
    );
    let output_path = temp_dir.path().join("out");
    let result = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        variant_list_file: Some(variant_file),
        description: "partial allowlist".to_string(),
        ..Default::default()
    })
    .execute()?;
    assert_eq!(result.filter_stats.unwrap().rejected_by_variant_list, 5);
    assert_eq!(
        read_output_ids_in_order(&output_path)?,
        vec![
            "chr1:1000:A:T".to_string(),
            "chr1:1002:A:T".to_string(),
            "chr1:1004:A:T".to_string()
        ]
    );
    Ok(())
}

#[test]
fn duplicate_variant_list_lines_count_once() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(4, "s");
    let genotypes = vec![
        genotype_with_bits("chr1:1000:A:T", &[0], &[], &[]),
        genotype_with_bits("chr1:2000:A:T", &[0], &[], &[]),
        genotype_with_bits("chr1:3000:A:T", &[0], &[], &[]),
    ];
    let (temp_dir, input_path) = create_test_roar_dataset(&sample_ids, &genotypes, "dup")?;
    let variant_file = write_variant_file(
        &temp_dir,
        "variants.txt",
        &["chr1:1000:A:T", "chr1:1000:A:T", "chr1:3000:A:T"],
    );
    let output_path = temp_dir.path().join("out");
    let result = VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        variant_list_file: Some(variant_file),
        description: "dup".to_string(),
        ..Default::default()
    })
    .execute()?;
    assert_eq!(result.filter_stats.unwrap().rejected_by_variant_list, 1);
    assert_eq!(
        read_output_ids_in_order(&output_path)?,
        vec!["chr1:1000:A:T".to_string(), "chr1:3000:A:T".to_string()]
    );
    Ok(())
}

#[test]
fn part_size_is_not_the_row_group_size() -> Result<(), Box<dyn Error>> {
    let sample_ids = create_sample_ids(4, "s");
    let genotypes: Vec<_> = (0..6)
        .map(|index| genotype_with_bits(&format!("chr1:{}:A:T", 1000 + index * 10), &[0], &[], &[]))
        .collect();
    let (temp_dir, input_path) = create_row_grouped_dataset(&sample_ids, &genotypes, 3)?;
    let keep = [
        "chr1:1000:A:T",
        "chr1:1010:A:T",
        "chr1:1020:A:T",
        "chr1:1030:A:T",
        "chr1:1040:A:T",
    ];
    let variant_file = write_variant_file(&temp_dir, "variants.txt", &keep);
    let output_path = temp_dir.path().join("out");
    VariantFilterRunner::new(VariantFilterConfig {
        input_path,
        output_path: output_path.to_string_lossy().to_string(),
        variant_list_file: Some(variant_file),
        rows_per_batch: 2,
        batches_per_file: 2,
        description: "part size".to_string(),
        ..Default::default()
    })
    .execute()?;
    assert_eq!(output_part_row_counts(&output_path, "chr1")?, vec![4, 1]);
    Ok(())
}
