// Included into `parquet_ld_test`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

#[test]
fn test_extract_position() {
    assert_eq!(extract_position("chr1:12345:A:T"), Some(12345));
    assert_eq!(extract_position("chr2:67890:G:C"), Some(67890));
    assert_eq!(extract_position("invalid_format"), None);
    assert_eq!(extract_position("chr1:abc:A:T"), None);
}

#[test]
fn test_make_ld_schema() {
    let schema = make_ld_schema(LdMetrics::R2Dprime);
    assert_eq!(schema.fields().len(), 4);
    assert_eq!(schema.field(0).name(), "variant1");
    assert_eq!(schema.field(1).name(), "variant2");
    assert_eq!(schema.field(2).name(), "r2");
    assert_eq!(schema.field(3).name(), "dprime");
}

#[test]
fn test_calculate_ld_from_parquet() {
    let temp_dir = tempfile::Builder::new()
        .prefix("test_ld")
        .tempdir()
        .unwrap();

    let _file1_path = create_test_parquet_file(&temp_dir, "chr1.parquet");
    let _file2_path = create_test_parquet_file(&temp_dir, "chr1_part2.parquet");

    let _metadata_path = create_test_metadata(&temp_dir);

    let output_path = temp_dir.path().join("ld_results.txt");

    let config = LDConfig {
        window_kb: 100,
        ld_window: 10,
        window_r2: Some(0.1),
        num_threads: 2,
        metrics: LdMetrics::R2Dprime,
        ..LDConfig::default()
    };

    let result = calculate_ld_from_parquet(temp_dir.path(), config, &output_path);

    assert!(
        result.is_ok(),
        "LD calculation failed with error: {:?}",
        result.err()
    );

    assert!(output_path.exists());
}

#[test]
fn test_calculate_ld_with_report_progress_enabled_runs_cleanly() {
    // Opting into progress tracking must not change the run outcome: the scan
    // completes and emits the same output. Progress lines are a log side
    // channel (asserted directly in the crate's unit tests); here we guard the
    // end-to-end path when the flag is set.
    let temp_dir = tempfile::Builder::new()
        .prefix("test_ld_progress")
        .tempdir()
        .unwrap();

    let _f1 = create_test_parquet_file(&temp_dir, "chr1.parquet");
    let _f2 = create_test_parquet_file(&temp_dir, "chr1_part2.parquet");
    let _meta = create_test_metadata(&temp_dir);

    let output_path = temp_dir.path().join("ld_progress_results.txt");

    let config = LDConfig {
        window_kb: 100,
        ld_window: 10,
        window_r2: Some(0.1),
        num_threads: 2,
        report_progress: true,
        progress_interval_secs: 1,
        ..LDConfig::default()
    };

    let result = calculate_ld_from_parquet(temp_dir.path(), config, &output_path);
    assert!(
        result.is_ok(),
        "LD calculation with report_progress failed: {:?}",
        result.err()
    );
    assert!(output_path.exists());
}

#[test]
fn calculate_ld_rejects_gene_burden_dataset() {
    // A dataset stamped as gene_burden is not positional; LD must refuse it at
    // the entry point.
    let temp_dir = tempfile::Builder::new()
        .prefix("test_ld_burden")
        .tempdir()
        .unwrap();

    let _file1_path = create_test_parquet_file(&temp_dir, "chr1.parquet");

    let metadata_path = temp_dir.path().join("metadata.json");
    let metadata = r#"{
        "total_sample_count": 100,
        "total_entity_count": 1000,
        "sample_ids": ["sample_1", "sample_2", "sample_3"],
        "description": "Burden dataset",
        "file_mappings": [
            { "chrom": "1", "file_path": "chr1.parquet", "min_pos": 1000, "max_pos": 2000 }
        ],
        "genetic_entity_type": "gene_burden"
    }"#;
    File::create(&metadata_path)
        .unwrap()
        .write_all(metadata.as_bytes())
        .unwrap();

    let output_path = temp_dir.path().join("ld_results.txt");
    let config = LDConfig {
        window_kb: 100,
        ld_window: 10,
        window_r2: Some(0.1),
        num_threads: 2,
        metrics: LdMetrics::R2Dprime,
        ..LDConfig::default()
    };

    let err = calculate_ld_from_parquet(temp_dir.path(), config, &output_path)
        .expect_err("LD must reject a non-positional (gene-burden) dataset");
    assert!(
        err.to_string().contains("positional"),
        "error should explain the non-positional entity type: {err}"
    );
    assert!(!output_path.exists(), "no output should be produced");
}

/// Minimal `GenotypeRepository` that only reports its entity type. Every other
/// method is unreachable because the positional guard in `calculate_ld` runs
/// before any decode/plan work, so a `GeneBurden` repo must be rejected up
/// front. This exercises the CLI path (`calculate_ld` directly), which
/// `calculate_ld_rejects_gene_burden_dataset` does not cover.
struct EntityTypeOnlyRepo(GeneticEntityType);

impl GenotypeRepository for EntityTypeOnlyRepo {
    fn get_by_variant_id(&self, _variant_id: &str) -> GenericResult<Option<ETXRoaringGenotype>> {
        unreachable!("guard rejects before any read")
    }

    fn get_by_variant_ids(
        &self,
        _variant_ids: &[String],
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        unreachable!("guard rejects before any read")
    }

    fn stream_by_position(
        &self,
        _chromosome: &str,
        _start_pos: u64,
        _end_pos: u64,
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        unreachable!("guard rejects before any read")
    }

    fn stream_variants(
        &self,
        _chunk_size: usize,
        _sample_filter: Option<&[String]>,
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        unreachable!("guard rejects before any read")
    }

    fn plan_blocks(&self, _request: &BlockPlanRequest<'_>) -> GenericResult<Vec<BlockMetadata>> {
        unreachable!("guard rejects before plan_blocks")
    }

    fn genetic_entity_type(&self) -> GeneticEntityType {
        self.0
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[test]
fn calculate_ld_rejects_gene_burden_repo() {
    // The `ld` CLI subcommand opens a repository and calls `calculate_ld`
    // directly (not `calculate_ld_from_parquet`), so the positional guard must
    // live in `calculate_ld` itself. A `GeneBurden` repo is refused before any
    // block planning or decode work.
    let temp_dir = tempfile::Builder::new()
        .prefix("test_ld_burden_repo")
        .tempdir()
        .unwrap();
    let output_path = temp_dir.path().join("ld_results.parquet");

    let repo = EntityTypeOnlyRepo(GeneticEntityType::GeneBurden);
    let uri = output_path.to_string_lossy();
    // Local output path: setup-free — no storage policy needed.
    let storage = empiroar_storage::create_storage_backend(&uri).expect("storage");
    let err = calculate_ld(&repo, 100, LDConfig::default(), &uri, storage)
        .expect_err("calculate_ld must reject a non-positional (gene-burden) repo");
    assert!(
        err.to_string().contains("positional"),
        "error should explain the non-positional entity type: {err}"
    );
    assert!(!output_path.exists(), "no output should be produced");
}

#[test]
fn test_calculate_ld_from_parquet_to_parquet() {
    let temp_dir = tempfile::Builder::new()
        .prefix("test_ld")
        .tempdir()
        .unwrap();

    let _file1_path = create_test_parquet_file(&temp_dir, "chr1.parquet");
    let _file2_path = create_test_parquet_file(&temp_dir, "chr1_part2.parquet");

    let _metadata_path = create_test_metadata(&temp_dir);

    let output_path = temp_dir.path().join("ld_results.parquet");

    let config = LDConfig {
        window_kb: 100,
        ld_window: 10,
        window_r2: Some(0.1),
        num_threads: 2,
        metrics: LdMetrics::R2Dprime,
        ..LDConfig::default()
    };

    let result = calculate_ld_from_parquet(temp_dir.path(), config, &output_path);

    assert!(
        result.is_ok(),
        "LD calculation failed with error: {:?}",
        result.err()
    );

    assert!(output_path.exists());

    // Schema regression guard: the on-disk parquet must expose exactly the four
    // documented columns. If a future change adds or removes a column without
    // updating the schema contract, this test fails.
    let written = File::open(&output_path).unwrap();
    let reader_builder = ParquetRecordBatchReaderBuilder::try_new(written).unwrap();
    let written_schema = reader_builder.schema();
    let written_field_names: Vec<&str> = written_schema
        .fields()
        .iter()
        .map(|f| f.name().as_str())
        .collect();
    assert_eq!(
        written_field_names,
        vec!["variant1", "variant2", "r2", "dprime"],
        "LD parquet schema drift"
    );
}

#[test]
fn test_pipeline_writes_correct_r2_and_dprime_for_perfect_ld_pair() {
    // Numerical round-trip: two identical alt-hom variants -> r2 = 1.0 and
    // d' = 1.0. We assert the column NAMES carry the right VALUES, which the
    // schema-only check above cannot. A column-order swap in
    // `write_pair_metrics_to_parquet` (e.g. accidentally writing dprime into
    // the r2 slot) would still satisfy the schema test but fail this one.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_roundtrip")
        .tempdir()
        .unwrap();

    let variants = perfect_ld_pair("chr1:1000:A:T", 1000, "chr1:1100:G:C", 1100);
    write_variants_parquet(&temp_dir, "chr1.parquet", &variants);
    write_metadata(
        &temp_dir,
        100,
        &[FileMappingSpec {
            chrom: "1",
            file_path: "chr1.parquet",
            min_pos: 1000,
            max_pos: 1100,
        }],
    );

    let output_path = temp_dir.path().join("ld_results.parquet");
    let config = LDConfig {
        window_kb: 1,
        ld_window: 10,
        window_r2: Some(0.0),
        num_threads: 1,
        metrics: LdMetrics::R2Dprime,
        ..LDConfig::default()
    };
    calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    let rows = read_ld_parquet_rows(&output_path);
    assert_eq!(
        rows.len(),
        1,
        "perfect-LD pair should yield exactly one row"
    );
    let row = &rows[0];
    assert_eq!(row.variant1, "chr1:1000:A:T");
    assert_eq!(row.variant2, "chr1:1100:G:C");
    assert_eq!(row.r2, 1.0, "r2 column did not contain the expected value");
    assert_eq!(
        row.dprime, 1.0,
        "dprime column did not contain the expected value"
    );
}

#[test]
fn test_pipeline_window_kb_excludes_pairs_outside_physical_window() {
    // Three variants at 1000, 1500, 200000 bp on the same chromosome.
    // window_kb = 10 -> 10_000 bp threshold. Only the (1000, 1500) pair
    // survives the physical-distance filter; (1000, 200000) and
    // (1500, 200000) must be pruned by the `(v2.pos - v1.pos) > window_bp`
    // early-break.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_window_kb")
        .tempdir()
        .unwrap();

    let alt: Vec<u32> = (0..50).collect();
    let variants = vec![
        VariantSpec::new("chr1:1000:A:T", 1000, [], alt.clone(), []),
        VariantSpec::new("chr1:1500:G:C", 1500, [], alt.clone(), []),
        VariantSpec::new("chr1:200000:A:G", 200_000, [], alt, []),
    ];
    write_variants_parquet(&temp_dir, "chr1.parquet", &variants);
    write_metadata(
        &temp_dir,
        100,
        &[FileMappingSpec {
            chrom: "1",
            file_path: "chr1.parquet",
            min_pos: 1000,
            max_pos: 200_000,
        }],
    );

    let output_path = temp_dir.path().join("ld_results.parquet");
    let config = LDConfig {
        window_kb: 10,
        ld_window: 10,
        window_r2: Some(0.0),
        num_threads: 1,
        metrics: LdMetrics::R2Dprime,
        ..LDConfig::default()
    };
    calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    let rows = read_ld_parquet_rows(&output_path);
    assert_eq!(
        rows.len(),
        1,
        "expected exactly the in-window pair, got: {:?}",
        rows
    );
    assert_eq!(rows[0].variant1, "chr1:1000:A:T");
    assert_eq!(rows[0].variant2, "chr1:1500:G:C");
}

#[test]
fn test_pipeline_window_r2_threshold_filters_low_correlation_pairs() {
    // Hand-derived r²: variant1 alt = [0..50], variant2 alt = [0..25] (subset).
    // n=100, sx=100, sxx=200, sy=50, syy=100, sxy=4*25=100.
    // cov_n = 100*100 - 100*50 = 5000; var_x_n = 10000; var_y_n = 7500.
    // r² = 5000² / (10000*7500) = 25_000_000 / 75_000_000 = 1/3.
    let temp_dir_strict = tempfile::Builder::new()
        .prefix("ld_window_r2_strict")
        .tempdir()
        .unwrap();

    let v1_alt: Vec<u32> = (0..50).collect();
    let v2_alt: Vec<u32> = (0..25).collect();
    let variants = vec![
        VariantSpec::new("chr1:1000:A:T", 1000, [], v1_alt.clone(), []),
        VariantSpec::new("chr1:1100:G:C", 1100, [], v2_alt.clone(), []),
    ];
    write_variants_parquet(&temp_dir_strict, "chr1.parquet", &variants);
    write_metadata(
        &temp_dir_strict,
        100,
        &[FileMappingSpec {
            chrom: "1",
            file_path: "chr1.parquet",
            min_pos: 1000,
            max_pos: 1100,
        }],
    );

    // Threshold above the true r² of 1/3 -> the pair must be excluded.
    let strict_path = temp_dir_strict.path().join("ld_strict.parquet");
    let strict_config = LDConfig {
        window_kb: 1,
        ld_window: 10,
        window_r2: Some(0.5),
        num_threads: 1,
        metrics: LdMetrics::R2Dprime,
        ..LDConfig::default()
    };
    calculate_ld_from_parquet(temp_dir_strict.path(), strict_config, &strict_path).unwrap();
    let strict_rows = read_ld_parquet_rows(&strict_path);
    assert!(
        strict_rows.is_empty(),
        "window_r2=0.5 must drop the r²=1/3 pair, got: {:?}",
        strict_rows
    );

    // Same fixture, threshold below the true r² -> the pair must be included
    // and the recorded r² must equal 1/3.
    let temp_dir_loose = tempfile::Builder::new()
        .prefix("ld_window_r2_loose")
        .tempdir()
        .unwrap();
    write_variants_parquet(&temp_dir_loose, "chr1.parquet", &variants);
    write_metadata(
        &temp_dir_loose,
        100,
        &[FileMappingSpec {
            chrom: "1",
            file_path: "chr1.parquet",
            min_pos: 1000,
            max_pos: 1100,
        }],
    );
    let loose_path = temp_dir_loose.path().join("ld_loose.parquet");
    let loose_config = LDConfig {
        window_kb: 1,
        ld_window: 10,
        window_r2: Some(0.1),
        num_threads: 1,
        metrics: LdMetrics::R2Dprime,
        ..LDConfig::default()
    };
    calculate_ld_from_parquet(temp_dir_loose.path(), loose_config, &loose_path).unwrap();
    let loose_rows = read_ld_parquet_rows(&loose_path);
    assert_eq!(
        loose_rows.len(),
        1,
        "window_r2=0.1 must keep the r²=1/3 pair"
    );
    assert!(
        (loose_rows[0].r2 - (1.0 / 3.0)).abs() < 1e-12,
        "expected r² = 1/3, got {}",
        loose_rows[0].r2
    );
}

#[test]
fn test_pipeline_keeps_chromosomes_separate() {
    // Two chromosomes, each with its own perfect-LD pair. The output must
    // contain exactly one row per chromosome and never mix variant IDs across
    // chromosomes. Guards against a regression that would dissolve the
    // per-chromosome partitioning in `process_chromosome_ld`.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_multichrom")
        .tempdir()
        .unwrap();

    let chr1 = perfect_ld_pair("chr1:1000:A:T", 1000, "chr1:1100:G:C", 1100);
    let chr2 = perfect_ld_pair("chr2:5000:A:T", 5000, "chr2:5100:G:C", 5100);
    write_variants_parquet(&temp_dir, "chr1.parquet", &chr1);
    write_variants_parquet(&temp_dir, "chr2.parquet", &chr2);
    write_metadata(
        &temp_dir,
        100,
        &[
            FileMappingSpec {
                chrom: "1",
                file_path: "chr1.parquet",
                min_pos: 1000,
                max_pos: 1100,
            },
            FileMappingSpec {
                chrom: "2",
                file_path: "chr2.parquet",
                min_pos: 5000,
                max_pos: 5100,
            },
        ],
    );

    let output_path = temp_dir.path().join("ld_multichrom.parquet");
    let config = LDConfig {
        window_kb: 1,
        ld_window: 10,
        window_r2: Some(0.0),
        num_threads: 1,
        metrics: LdMetrics::R2Dprime,
        ..LDConfig::default()
    };
    calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    let rows = read_ld_parquet_rows(&output_path);
    assert_eq!(rows.len(), 2, "expected one pair per chromosome");
    for row in &rows {
        let prefix1 = row.variant1.split(':').next().unwrap();
        let prefix2 = row.variant2.split(':').next().unwrap();
        assert_eq!(
            prefix1, prefix2,
            "cross-chromosome pair leaked into output: {row:?}",
        );
    }
}

#[test]
fn test_pipeline_ld_window_caps_pair_count_per_index() {
    // Five variants 100 bp apart, all within the kb window. With ld_window=2
    // each index i scans only j in (i+1)..(i+3), so the total emitted pair
    // count is 2+2+2+1+0 = 7. A regression that ignored `ld_window` would
    // emit the full 5*4/2 = 10 pairs.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_window_count")
        .tempdir()
        .unwrap();

    let alt: Vec<u32> = (0..50).collect();
    let variants: Vec<VariantSpec> = (0..5)
        .map(|i| {
            VariantSpec::new(
                &format!("chr1:{}:A:T", 1000 + i * 100),
                1000 + i * 100,
                [],
                alt.clone(),
                [],
            )
        })
        .collect();
    write_variants_parquet(&temp_dir, "chr1.parquet", &variants);
    write_metadata(
        &temp_dir,
        100,
        &[FileMappingSpec {
            chrom: "1",
            file_path: "chr1.parquet",
            min_pos: 1000,
            max_pos: 1400,
        }],
    );

    let output_path = temp_dir.path().join("ld_capped.parquet");
    let config = LDConfig {
        window_kb: 1,
        ld_window: 2,
        window_r2: Some(0.0),
        num_threads: 1,
        metrics: LdMetrics::R2Dprime,
        ..LDConfig::default()
    };
    calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    let rows = read_ld_parquet_rows(&output_path);
    assert_eq!(
        rows.len(),
        7,
        "ld_window=2 should cap pair count to 7 (got {}): {:?}",
        rows.len(),
        rows
    );
}
