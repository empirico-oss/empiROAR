// Included into `parquet_utils_test`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

// ============================================================================
// FILTERED CONVERSION INTEGRATION TESTS
// ============================================================================

use empiroar_variant_ops::convert_filters::{
    qc_thresholds, ConvertVariantFilter, FilterStatsAccumulator,
};

// Helper to create PLINK files with known QC properties
fn create_controlled_plink_files(dir: &Path) -> io::Result<(PathBuf, PathBuf, PathBuf)> {
    let bed_path = dir.join("test.bed");
    let bim_path = dir.join("test.bim");
    let fam_path = dir.join("test.fam");

    // Create BIM file with variants having different MAC/MAF values
    // We'll create 100 samples, so we can control MAC precisely
    {
        let mut bim_file = File::create(&bim_path)?;
        // Low MAC variants (MAC = 2)
        writeln!(bim_file, "1\tchr1:1000:A:T\t0\t1000\tA\tT")?;
        writeln!(bim_file, "1\tchr1:1100:G:C\t0\t1100\tG\tC")?;
        // Medium MAC variants (MAC = 10)
        writeln!(bim_file, "1\tchr1:2000:A:G\t0\t2000\tA\tG")?;
        writeln!(bim_file, "1\tchr1:2100:T:C\t0\t2100\tT\tC")?;
        // High MAC variants (MAC = 50)
        writeln!(bim_file, "1\tchr1:3000:C:G\t0\t3000\tC\tG")?;
        writeln!(bim_file, "1\tchr1:3100:A:T\t0\t3100\tA\tT")?;
        // High missingness variant
        writeln!(bim_file, "1\tchr1:4000:G:C\t0\t4000\tG\tC")?;
        // Good variant that should pass all filters
        writeln!(bim_file, "1\tchr1:5000:A:G\t0\t5000\tA\tG")?;
    }

    // Create FAM file with 100 individuals
    {
        let mut fam_file = File::create(&fam_path)?;
        for i in 0..100 {
            writeln!(fam_file, "FAM{}\tIND{}\t0\t0\t1\t-9", i, i)?;
        }
    }

    // Create BED file
    // Each variant needs 25 bytes (100 individuals / 4 per byte)
    {
        let mut bed_file = File::create(&bed_path)?;
        bed_file.write_all(&[0x6c, 0x1b, 0x01])?; // Magic header

        // Helper to create genotype bytes for a variant
        fn create_variant_bytes(n_het: usize, n_hom_alt: usize, n_missing: usize) -> Vec<u8> {
            let mut bytes = vec![0u8; 25]; // 100 individuals / 4 per byte = 25 bytes
            let mut sample_idx = 0;

            // Heterozygous (10)
            for _ in 0..n_het {
                let byte_idx = sample_idx / 4;
                let bit_offset = (sample_idx % 4) * 2;
                bytes[byte_idx] |= 0b10 << bit_offset;
                sample_idx += 1;
            }

            // Homozygous alternate (00)
            for _ in 0..n_hom_alt {
                let byte_idx = sample_idx / 4;
                let bit_offset = (sample_idx % 4) * 2;
                bytes[byte_idx] |= 0b00 << bit_offset;
                sample_idx += 1;
            }

            // Missing (01)
            for _ in 0..n_missing {
                let byte_idx = sample_idx / 4;
                let bit_offset = (sample_idx % 4) * 2;
                bytes[byte_idx] |= 0b01 << bit_offset;
                sample_idx += 1;
            }

            // Rest are homozygous reference (11) - already default
            while sample_idx < 100 {
                let byte_idx = sample_idx / 4;
                let bit_offset = (sample_idx % 4) * 2;
                bytes[byte_idx] |= 0b11 << bit_offset;
                sample_idx += 1;
            }

            bytes
        }

        // Low MAC: 1 het = MAC 1
        bed_file.write_all(&create_variant_bytes(1, 0, 0))?;
        bed_file.write_all(&create_variant_bytes(1, 0, 0))?;

        // Medium MAC: 5 het + 2 hom_alt = 5*1 + 2*2 = 9 alleles (close to 10)
        bed_file.write_all(&create_variant_bytes(5, 2, 0))?;
        bed_file.write_all(&create_variant_bytes(5, 2, 0))?;

        // High MAC: 25 het = MAC 25
        bed_file.write_all(&create_variant_bytes(25, 0, 0))?;
        bed_file.write_all(&create_variant_bytes(25, 0, 0))?;

        // High missingness: 20 missing
        bed_file.write_all(&create_variant_bytes(5, 2, 20))?;

        // Good variant: 10 het = MAC 10, low missingness
        bed_file.write_all(&create_variant_bytes(10, 0, 1))?;
    }

    Ok((bed_path, bim_path, fam_path))
}

#[test]
fn test_filtered_conversion_with_mac_filter() -> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempdir()?;
    let plink_dir = temp_dir.path().join("plink");
    let parquet_dir = temp_dir.path().join("parquet");
    fs::create_dir_all(&plink_dir)?;
    fs::create_dir_all(&parquet_dir)?;

    let (bed_path, bim_path, fam_path) = create_controlled_plink_files(&plink_dir)?;

    // Get sample IDs
    let sample_ids: Vec<String> = (0..100).map(|i| format!("IND{}", i)).collect();

    // Create filter with min MAC = 5
    let filter = ConvertVariantFilter::new(
        None, qc_thresholds(
        Some(5), // min MAC
        None,
        None,
        None,
        None),
        None,
        None,
        &sample_ids,
    )?;

    assert!(filter.is_some(), "Filter should be created");
    let filter = filter.unwrap();
    let filter_stats = FilterStatsAccumulator::new();

    // Create variant source with filter
    let source = parquet_utils::ParquetSerializingSource::new(
        parquet_utils::PlinkGenotypeSource::new_with_filter(
            &bed_path,
            &bim_path,
            &fam_path,
            std::sync::Arc::new(filter),
            std::sync::Arc::new(filter_stats.clone()),
        )?,
    );

    let schema = parquet_utils::make_genotypes_schema();

    // Write parquet files
    let total_rows = parquet_utils::write_all_partitions(
        parquet_dir.to_str().unwrap(),
        schema,
        &source,
        &test_write_options(5, 1),
        1,
        "Filtered test",
        parquet_utils::DatasetCodingMetadata::TIER_C,
    )?;

    // Should only write variants with MAC >= 5
    // Expected: 2 low MAC (rejected) + 2 medium MAC + 2 high MAC + 1 high missing + 1 good = 6 passing
    assert!(
        total_rows <= 6,
        "Should filter out low MAC variants, got {} rows",
        total_rows
    );

    // Check filter statistics
    let final_stats = filter_stats.get();
    assert!(
        final_stats.total_input > 0,
        "Should have processed some variants"
    );
    assert!(
        final_stats.rejected_by_mac > 0,
        "Should have rejected some variants by MAC"
    );

    Ok(())
}

#[test]
fn test_filtered_conversion_with_variant_list() -> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempdir()?;
    let plink_dir = temp_dir.path().join("plink");
    let parquet_dir = temp_dir.path().join("parquet");
    let variant_list_path = temp_dir.path().join("variants.txt");
    fs::create_dir_all(&plink_dir)?;
    fs::create_dir_all(&parquet_dir)?;

    // Create variant list with only 2 specific variants
    {
        let mut file = File::create(&variant_list_path)?;
        writeln!(file, "chr1:1000:A:T")?;
        writeln!(file, "chr1:5000:A:G")?;
    }

    let (bed_path, bim_path, fam_path) = create_controlled_plink_files(&plink_dir)?;
    let sample_ids: Vec<String> = (0..100).map(|i| format!("IND{}", i)).collect();

    // Create filter with variant list
    let filter = ConvertVariantFilter::new(
        Some(variant_list_path.to_str().unwrap()), qc_thresholds(
        None,
        None,
        None,
        None,
        None),
        None,
        None,
        &sample_ids,
    )?
    .unwrap();

    let filter_stats = FilterStatsAccumulator::new();
    let source = parquet_utils::ParquetSerializingSource::new(
        parquet_utils::PlinkGenotypeSource::new_with_filter(
            &bed_path,
            &bim_path,
            &fam_path,
            std::sync::Arc::new(filter),
            std::sync::Arc::new(filter_stats.clone()),
        )?,
    );

    let schema = parquet_utils::make_genotypes_schema();
    let total_rows = parquet_utils::write_all_partitions(
        parquet_dir.to_str().unwrap(),
        schema,
        &source,
        &test_write_options(5, 1),
        1,
        "Variant list test",
        parquet_utils::DatasetCodingMetadata::TIER_C,
    )?;

    // Should only write the 2 variants in the list
    assert_eq!(total_rows, 2, "Should only include variants from list");

    let final_stats = filter_stats.get();
    assert_eq!(final_stats.passed, 2, "Should pass exactly 2 variants");

    Ok(())
}

#[test]
fn test_filtered_conversion_with_combined_filters() -> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = tempdir()?;
    let plink_dir = temp_dir.path().join("plink");
    let parquet_dir = temp_dir.path().join("parquet");
    fs::create_dir_all(&plink_dir)?;
    fs::create_dir_all(&parquet_dir)?;

    let (bed_path, bim_path, fam_path) = create_controlled_plink_files(&plink_dir)?;
    let sample_ids: Vec<String> = (0..100).map(|i| format!("IND{}", i)).collect();

    // Create filter with multiple criteria
    let filter = ConvertVariantFilter::new(
        None, qc_thresholds(
        Some(5), // min MAC
        None,
        None,
        None,
        Some(0.15)), // max missingness (15%)
        None,
        None,
        &sample_ids,
    )?
    .unwrap();

    let filter_stats = FilterStatsAccumulator::new();
    let source = parquet_utils::ParquetSerializingSource::new(
        parquet_utils::PlinkGenotypeSource::new_with_filter(
            &bed_path,
            &bim_path,
            &fam_path,
            std::sync::Arc::new(filter),
            std::sync::Arc::new(filter_stats.clone()),
        )?,
    );

    let schema = parquet_utils::make_genotypes_schema();
    let total_rows = parquet_utils::write_all_partitions(
        parquet_dir.to_str().unwrap(),
        schema,
        &source,
        &test_write_options(5, 1),
        1,
        "Combined filters test",
        parquet_utils::DatasetCodingMetadata::TIER_C,
    )?;

    // Should filter out low MAC AND high missingness variants
    assert!(total_rows < 8, "Should filter out some variants");

    let final_stats = filter_stats.get();
    assert!(
        final_stats.rejected_by_mac > 0 || final_stats.rejected_by_missingness > 0,
        "Should reject variants by MAC or missingness"
    );

    Ok(())
}

#[test]
fn test_filtered_metadata_json() -> io::Result<()> {
    use empiroar_genotype_io::parquet_utils::{write_filtered_metadata, FilteredMetadata};
    use empiroar_variant_ops::convert_filters::{FilterCriteria, FilterStats};

    let temp_dir = tempdir()?;
    let temp_path = temp_dir.path().to_str().unwrap();

    // Create filter stats
    let stats = FilterStats {
        total_input: 100,
        passed: 70,
        rejected_by_invalid_id: 0,
        rejected_by_variant_list: 5,
        rejected_by_mac: 10,
        rejected_by_maf: 8,
        rejected_by_missingness: 5,
        rejected_by_hwe: 2,
        rejected_by_region: 0,
    };

    // Create filter criteria
    let criteria = FilterCriteria {
        min_mac: Some(10),
        max_mac: None,
        min_maf: Some(0.01),
        max_maf: None,
        max_missingness: Some(0.05),
        min_hwe_pvalue: Some(1e-6),
        variant_list_file: None,
        variant_list_count: None,
        regions: None,
    };

    // Write filtered metadata
    write_filtered_metadata(temp_path, &stats, criteria, Some("all_samples".to_string()))?;

    // Read back and verify
    let metadata_path = PathBuf::from(temp_path).join("filtered_metadata.json");
    assert!(
        metadata_path.exists(),
        "filtered_metadata.json should be created"
    );

    let metadata_file = File::open(metadata_path)?;
    let metadata: FilteredMetadata =
        serde_json::from_reader(metadata_file).map_err(io::Error::other)?;

    assert!(metadata.filter_applied);
    assert_eq!(metadata.total_variants_input, 100);
    assert_eq!(metadata.variants_passed, 70);
    assert_eq!(metadata.variants_filtered, 30);
    assert_eq!(metadata.filter_sample_set, Some("all_samples".to_string()));

    // Verify filter criteria
    assert_eq!(metadata.filters.min_mac, Some(10));
    assert_eq!(metadata.filters.min_maf, Some(0.01));

    // Verify breakdown
    assert_eq!(metadata.filter_breakdown.get("variant_list"), Some(&5));
    assert_eq!(metadata.filter_breakdown.get("mac"), Some(&10));

    // Verify version and timestamp are populated
    assert!(!metadata.package_version.is_empty());
    assert!(!metadata.filtered_at_utc.is_empty());

    Ok(())
}

#[test]
fn test_no_filtering_no_filtered_metadata() -> io::Result<()> {
    let temp_dir = tempdir()?;
    let plink_dir = temp_dir.path().join("plink");
    let parquet_dir = temp_dir.path().join("parquet");
    fs::create_dir_all(&plink_dir)?;
    fs::create_dir_all(&parquet_dir)?;

    let (bed_path, bim_path, fam_path) = create_test_plink_files(&plink_dir)?;

    // Create variant source WITHOUT filter
    let source = parquet_utils::ParquetSerializingSource::new(
        parquet_utils::PlinkGenotypeSource::new(&bed_path, &bim_path, &fam_path)?,
    );
    let schema = parquet_utils::make_genotypes_schema();

    parquet_utils::write_all_partitions(
        parquet_dir.to_str().unwrap(),
        schema,
        &source,
        &test_write_options(5, 1),
        1,
        "No filter test",
        parquet_utils::DatasetCodingMetadata::TIER_C,
    )?;

    // Should have regular metadata.json
    let metadata_path = parquet_dir.join("metadata.json");
    assert!(metadata_path.exists());

    // Should NOT have filtered_metadata.json
    let filtered_metadata_path = parquet_dir.join("filtered_metadata.json");
    assert!(
        !filtered_metadata_path.exists(),
        "Should not create filtered_metadata.json when no filtering"
    );

    Ok(())
}
