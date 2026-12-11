// Included into `parquet_ld_test`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

#[test]
fn test_index_variant_emits_only_pairs_touching_index() {
    // Index on the middle variant. Within the window the all-by-all scan would
    // emit C(5,2)=10 pairs; index mode must emit only the 4 pairs that touch
    // chr1:1200:A:T and never a neighbor-vs-neighbor pair.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_index_only")
        .tempdir()
        .unwrap();
    write_varied_five(&temp_dir);

    let index_id = "chr1:1200:A:T".to_string();
    let output_path = temp_dir.path().join("ld_index.parquet");
    let config = LDConfig {
        window_kb: 1000,
        ld_window: 100,
        window_r2: Some(0.0),
        num_threads: 1,
        metrics: LdMetrics::R2Dprime,
        index_targets: Some(IndexTargets {
            variant_ids: vec![index_id.clone()],
            region: None,
            ..Default::default()
        }),
        ..LDConfig::default()
    };
    let summary = calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    let rows = read_ld_parquet_rows(&output_path);
    assert_eq!(
        rows.len(),
        4,
        "expected 4 pairs touching index, got: {rows:?}"
    );
    for row in &rows {
        assert!(
            row.variant1 == index_id || row.variant2 == index_id,
            "emitted a pair that does not touch the index: {row:?}"
        );
    }
    // A concrete neighbor-vs-neighbor pair must be absent.
    assert!(
        !rows
            .iter()
            .any(|r| r.variant1 == "chr1:1000:A:T" && r.variant2 == "chr1:1100:A:T"),
        "neighbor-vs-neighbor pair leaked into index-mode output"
    );

    assert_eq!(summary.index_variants_requested, 1);
    assert_eq!(summary.index_variants_matched, 1);
    assert!(summary.index_variants_missing.is_empty());

    // Index mode emits only pairs that touch the index, so unique_variants is
    // the distinct endpoints of that subset — not every QC-pass variant.
    let distinct_endpoints: std::collections::HashSet<&str> = rows
        .iter()
        .flat_map(|r| [r.variant1.as_str(), r.variant2.as_str()])
        .collect();
    assert_eq!(summary.total_unique_variants, distinct_endpoints.len());
    assert!(summary.total_unique_variants <= summary.total_qc_pass);
}

#[test]
fn test_index_variant_matches_all_by_all_rows() {
    // Index-mode results for a variant must be bit-identical to the subset of
    // the all-by-all report rows that touch that variant.
    let index_id = "chr1:1200:A:T".to_string();

    let all_by_all = {
        let temp_dir = tempfile::Builder::new()
            .prefix("ld_parity_full")
            .tempdir()
            .unwrap();
        write_varied_five(&temp_dir);
        let output_path = temp_dir.path().join("ld_full.parquet");
        let config = LDConfig {
            window_kb: 1000,
            ld_window: 100,
            window_r2: Some(0.0),
            num_threads: 1,
            metrics: LdMetrics::R2Dprime,
            ..LDConfig::default()
        };
        calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();
        read_ld_parquet_rows(&output_path)
    };

    let index_mode = {
        let temp_dir = tempfile::Builder::new()
            .prefix("ld_parity_index")
            .tempdir()
            .unwrap();
        write_varied_five(&temp_dir);
        let output_path = temp_dir.path().join("ld_index.parquet");
        let config = LDConfig {
            window_kb: 1000,
            ld_window: 100,
            window_r2: Some(0.0),
            num_threads: 1,
            metrics: LdMetrics::R2Dprime,
            index_targets: Some(IndexTargets {
                variant_ids: vec![index_id.clone()],
                region: None,
                ..Default::default()
            }),
            ..LDConfig::default()
        };
        calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();
        read_ld_parquet_rows(&output_path)
    };

    let mut expected: Vec<LDRow> = all_by_all
        .into_iter()
        .filter(|r| r.variant1 == index_id || r.variant2 == index_id)
        .collect();
    let mut actual = index_mode;
    let key = |r: &LDRow| (r.variant1.clone(), r.variant2.clone());
    expected.sort_by(|a, b| key(a).cmp(&key(b)));
    actual.sort_by(|a, b| key(a).cmp(&key(b)));

    assert_eq!(
        actual.len(),
        expected.len(),
        "index mode emitted a different pair count than the all-by-all subset"
    );
    for (a, e) in actual.iter().zip(expected.iter()) {
        assert_eq!(a.variant1, e.variant1);
        assert_eq!(a.variant2, e.variant2);
        assert_eq!(a.r2.to_bits(), e.r2.to_bits(), "r2 differs: {a:?} vs {e:?}");
        assert_eq!(
            a.dprime.to_bits(),
            e.dprime.to_bits(),
            "dprime differs: {a:?} vs {e:?}"
        );
    }
}

#[test]
fn test_index_variant_missing_id_skipped() {
    // A requested index ID that is not present must be reported as missing and
    // must not abort the run; with no other index variant, no pairs are emitted.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_index_missing")
        .tempdir()
        .unwrap();
    write_varied_five(&temp_dir);

    let output_path = temp_dir.path().join("ld_missing.parquet");
    let config = LDConfig {
        window_kb: 1000,
        ld_window: 100,
        window_r2: Some(0.0),
        num_threads: 1,
        metrics: LdMetrics::R2,
        index_targets: Some(IndexTargets {
            variant_ids: vec!["chr1:99999:A:T".to_string()],
            region: None,
            ..Default::default()
        }),
        ..LDConfig::default()
    };
    let summary = calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    let rows = read_ld_parquet_r2(&output_path);
    assert!(
        rows.is_empty(),
        "missing index must emit no pairs: {rows:?}"
    );
    assert_eq!(summary.index_variants_requested, 1);
    assert_eq!(summary.index_variants_matched, 0);
    assert_eq!(summary.index_variants_missing, vec!["chr1:99999:A:T"]);
}

#[test]
fn test_index_region_bounds_respected() {
    // Variants at 1000, 1500, 2000, 2500, 3000 (perfect LD). Index at 2000 with
    // an explicit region [1400, 2600]: only neighbors inside the region form a
    // pair, so exactly (1500,2000) and (2000,2500) are emitted. The out-of-
    // region neighbors at 1000 and 3000 must be excluded even though they would
    // be inside the default symmetric window.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_index_region")
        .tempdir()
        .unwrap();

    let alt: Vec<u32> = (0..50).collect();
    let variants: Vec<VariantSpec> = [1000u32, 1500, 2000, 2500, 3000]
        .iter()
        .map(|&pos| VariantSpec::new(&format!("chr1:{pos}:A:T"), pos, [], alt.clone(), []))
        .collect();
    write_variants_parquet(&temp_dir, "chr1.parquet", &variants);
    write_metadata(
        &temp_dir,
        100,
        &[FileMappingSpec {
            chrom: "1",
            file_path: "chr1.parquet",
            min_pos: 1000,
            max_pos: 3000,
        }],
    );

    let index_id = "chr1:2000:A:T".to_string();
    let output_path = temp_dir.path().join("ld_region.parquet");
    let config = LDConfig {
        window_kb: 1000,
        ld_window: 100,
        window_r2: Some(0.0),
        num_threads: 1,
        metrics: LdMetrics::R2,
        index_targets: Some(IndexTargets {
            variant_ids: vec![index_id.clone()],
            region: Some((1400, 2600)),
            ..Default::default()
        }),
        ..LDConfig::default()
    };
    calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    let mut rows = read_ld_parquet_r2(&output_path);
    rows.sort_by(|a, b| (a.0.clone(), a.1.clone()).cmp(&(b.0.clone(), b.1.clone())));
    assert_eq!(
        rows.len(),
        2,
        "region [1400,2600] must keep exactly the two in-region pairs, got: {rows:?}"
    );
    assert_eq!(rows[0].0, "chr1:1500:A:T");
    assert_eq!(rows[0].1, index_id);
    assert_eq!(rows[1].0, index_id);
    assert_eq!(rows[1].1, "chr1:2500:A:T");
}

#[test]
fn test_index_variant_multi_wave_multi_thread_matches_all_by_all() {
    // Exercises the two paths the single-block tests do not: (1) an index
    // variant whose backward neighbors live in a previous wave (the right-halo
    // must carry the index into the earlier wave's scan), and (2) the parallel
    // scan (num_threads > 1). Two blocks (one parquet file each) forced into
    // separate waves via wave_blocks=1; the index is the first variant of the
    // second block, so all three of its backward neighbors sit in block 0.
    //
    // Correctness oracle: index-mode output must equal, bit-identically, the
    // subset of a single-wave all-by-all run that touches the index.
    let file1: Vec<VariantSpec> = [(1000u32, 10u32), (1100, 17), (1200, 24)]
        .iter()
        .map(|&(pos, k)| {
            VariantSpec::new(
                &format!("chr1:{pos}:A:T"),
                pos,
                [],
                (0..k).collect::<Vec<_>>(),
                [],
            )
        })
        .collect();
    let file2: Vec<VariantSpec> = [(1300u32, 31u32), (1400, 38), (1500, 45)]
        .iter()
        .map(|&(pos, k)| {
            VariantSpec::new(
                &format!("chr1:{pos}:A:T"),
                pos,
                [],
                (0..k).collect::<Vec<_>>(),
                [],
            )
        })
        .collect();

    let write_fixture = |temp_dir: &TempDir| {
        write_variants_parquet(temp_dir, "chr1.parquet", &file1);
        write_variants_parquet(temp_dir, "chr1_part2.parquet", &file2);
        write_metadata(
            temp_dir,
            100,
            &[
                FileMappingSpec {
                    chrom: "1",
                    file_path: "chr1.parquet",
                    min_pos: 1000,
                    max_pos: 1200,
                },
                FileMappingSpec {
                    chrom: "1",
                    file_path: "chr1_part2.parquet",
                    min_pos: 1300,
                    max_pos: 1500,
                },
            ],
        );
    };

    let index_id = "chr1:1300:A:T".to_string();

    // Single-wave all-by-all baseline.
    let all_by_all = {
        let temp_dir = tempfile::Builder::new()
            .prefix("ld_mw_full")
            .tempdir()
            .unwrap();
        write_fixture(&temp_dir);
        let output_path = temp_dir.path().join("ld_full.parquet");
        let config = LDConfig {
            window_kb: 1000,
            ld_window: 100,
            window_r2: Some(0.0),
            num_threads: 1,
            metrics: LdMetrics::R2Dprime,
            ..LDConfig::default()
        };
        calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();
        read_ld_parquet_rows(&output_path)
    };

    // Index mode across two waves, scanned in parallel.
    let index_mode = {
        let temp_dir = tempfile::Builder::new()
            .prefix("ld_mw_index")
            .tempdir()
            .unwrap();
        write_fixture(&temp_dir);
        let output_path = temp_dir.path().join("ld_index.parquet");
        let config = LDConfig {
            window_kb: 1000,
            ld_window: 100,
            window_r2: Some(0.0),
            num_threads: 4,
            wave_blocks: 1,
            metrics: LdMetrics::R2Dprime,
            index_targets: Some(IndexTargets {
                variant_ids: vec![index_id.clone()],
                region: None,
                ..Default::default()
            }),
            ..LDConfig::default()
        };
        calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();
        read_ld_parquet_rows(&output_path)
    };

    let mut expected: Vec<LDRow> = all_by_all
        .into_iter()
        .filter(|r| r.variant1 == index_id || r.variant2 == index_id)
        .collect();
    let mut actual = index_mode;
    let key = |r: &LDRow| (r.variant1.clone(), r.variant2.clone());
    expected.sort_by(|a, b| key(a).cmp(&key(b)));
    actual.sort_by(|a, b| key(a).cmp(&key(b)));

    // The index has 3 backward neighbors (block 0) and 2 forward neighbors
    // (block 1): 5 pairs total, all touching the index, none dropped at the
    // wave boundary.
    assert_eq!(
        actual.len(),
        5,
        "expected 5 pairs touching the cross-wave index, got: {actual:?}"
    );
    assert_eq!(
        actual.len(),
        expected.len(),
        "multi-wave index mode diverged from the all-by-all subset"
    );
    for (a, e) in actual.iter().zip(expected.iter()) {
        assert_eq!(a.variant1, e.variant1);
        assert_eq!(a.variant2, e.variant2);
        assert_eq!(a.r2.to_bits(), e.r2.to_bits(), "r2 differs: {a:?} vs {e:?}");
        assert_eq!(
            a.dprime.to_bits(),
            e.dprime.to_bits(),
            "dprime differs: {a:?} vs {e:?}"
        );
    }
}
