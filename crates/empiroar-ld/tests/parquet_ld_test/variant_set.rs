// Included into `parquet_ld_test`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

#[test]
fn test_variant_set_all_by_all_matches_filtered_all_by_all() {
    // All-by-all among an explicit set must equal the subset of the full
    // all-by-all report whose BOTH endpoints are in the set (bit-identical
    // r2/dprime). Use a 3-member subset of the varied-five fixture.
    let set: Vec<String> = ["chr1:1000:A:T", "chr1:1200:A:T", "chr1:1400:A:T"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let set_lookup: std::collections::HashSet<&str> = set.iter().map(String::as_str).collect();

    let all_by_all = {
        let temp_dir = tempfile::Builder::new()
            .prefix("ld_set_parity_full")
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

    let set_mode = {
        let temp_dir = tempfile::Builder::new()
            .prefix("ld_set_parity_set")
            .tempdir()
            .unwrap();
        write_varied_five(&temp_dir);
        let output_path = temp_dir.path().join("ld_set.parquet");
        let config = within_set_config(Vec::new(), set.clone());
        calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();
        read_ld_parquet_rows(&output_path)
    };

    let mut expected: Vec<LDRow> = all_by_all
        .into_iter()
        .filter(|r| {
            set_lookup.contains(r.variant1.as_str()) && set_lookup.contains(r.variant2.as_str())
        })
        .collect();
    let mut actual = set_mode;
    let key = |r: &LDRow| (r.variant1.clone(), r.variant2.clone());
    expected.sort_by(|a, b| key(a).cmp(&key(b)));
    actual.sort_by(|a, b| key(a).cmp(&key(b)));

    // C(3,2) = 3 within-set pairs.
    assert_eq!(
        actual.len(),
        3,
        "expected 3 within-set pairs, got {actual:?}"
    );
    assert_eq!(
        actual.len(),
        expected.len(),
        "within-set mode emitted a different pair count than the filtered all-by-all subset"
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
fn test_variant_set_far_apart_pairs_emitted() {
    // Two set members separated by far more than window_kb must still be paired:
    // the set kernel bypasses the sliding window. Place them 5 Mb apart with a
    // 1 kb window that would normally exclude them.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_set_far")
        .tempdir()
        .unwrap();

    let alt: Vec<u32> = (0..50).collect();
    let variants: Vec<VariantSpec> = [1_000u32, 5_001_000]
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
            min_pos: 1_000,
            max_pos: 5_001_000,
        }],
    );

    let set: Vec<String> = variants.iter().map(|v| v.id.clone()).collect();
    let output_path = temp_dir.path().join("ld_far.parquet");
    // window_kb = 1 (1000 bp) is far smaller than the 5 Mb gap.
    let config = LDConfig {
        window_kb: 1,
        ld_window: 100,
        ..within_set_config(Vec::new(), set)
    };
    let summary = calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    let rows = read_ld_parquet_rows(&output_path);
    assert_eq!(
        rows.len(),
        1,
        "far-apart set members must still yield their pair: {rows:?}"
    );
    assert_eq!(rows[0].variant1, "chr1:1000:A:T");
    assert_eq!(rows[0].variant2, "chr1:5001000:A:T");
    assert_eq!(summary.total_input, 2);
    assert_eq!(summary.total_qc_pass, 2);
    assert_eq!(summary.total_dropped_qc, 0);
    assert_eq!(summary.total_unique_variants, 2);
}

#[test]
fn test_single_pair_via_variant_set() {
    // A set of exactly two variants emits exactly one row -- the ergonomic
    // "LD of one pair" case.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_set_single")
        .tempdir()
        .unwrap();
    write_varied_five(&temp_dir);

    let set: Vec<String> = ["chr1:1100:A:T", "chr1:1300:A:T"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let output_path = temp_dir.path().join("ld_single.parquet");
    let config = within_set_config(Vec::new(), set);
    calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    let rows = read_ld_parquet_rows(&output_path);
    assert_eq!(
        rows.len(),
        1,
        "a 2-variant set must emit one pair: {rows:?}"
    );
    assert_eq!(rows[0].variant1, "chr1:1100:A:T");
    assert_eq!(rows[0].variant2, "chr1:1300:A:T");
}

#[test]
fn test_variant_set_plus_index_restricts_to_index_vs_set() {
    // With an index anchor plus a candidate set, only anchor-vs-set pairs are
    // emitted: set-vs-set and anchor-vs-anchor pairs must be absent.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_set_index")
        .tempdir()
        .unwrap();
    write_varied_five(&temp_dir);

    let index_id = "chr1:1000:A:T".to_string();
    let set: Vec<String> = ["chr1:1200:A:T", "chr1:1400:A:T"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let output_path = temp_dir.path().join("ld_index_set.parquet");
    let config = within_set_config(vec![index_id.clone()], set.clone());
    calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    let rows = read_ld_parquet_rows(&output_path);
    // index vs 2 set members = 2 pairs.
    assert_eq!(rows.len(), 2, "expected 2 index-vs-set pairs, got {rows:?}");
    for row in &rows {
        assert!(
            row.variant1 == index_id || row.variant2 == index_id,
            "index-vs-set pair must touch the anchor: {row:?}"
        );
    }
    // The set-vs-set pair (1200,1400) must never appear.
    assert!(
        !rows
            .iter()
            .any(|r| r.variant1 == "chr1:1200:A:T" && r.variant2 == "chr1:1400:A:T"),
        "set-vs-set pair leaked into index-vs-set output"
    );
}

#[test]
fn test_variant_set_missing_member_reported() {
    // An absent set member is reported as missing (via the shared index
    // reconciliation) and does not abort the run.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_set_missing")
        .tempdir()
        .unwrap();
    write_varied_five(&temp_dir);

    let set: Vec<String> = ["chr1:1000:A:T", "chr1:1200:A:T", "chr1:99999:A:T"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let output_path = temp_dir.path().join("ld_set_missing.parquet");
    let config = within_set_config(Vec::new(), set);
    let summary = calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    let rows = read_ld_parquet_rows(&output_path);
    // Only the two resident members pair (1 pair); the bogus member is dropped.
    assert_eq!(
        rows.len(),
        1,
        "expected 1 pair among resident members: {rows:?}"
    );
    assert_eq!(summary.index_variants_requested, 3);
    assert_eq!(summary.index_variants_matched, 2);
    assert_eq!(
        summary.index_variants_missing,
        vec!["chr1:99999:A:T".to_string()],
        "the absent set member must be reported as missing"
    );
}

#[test]
fn test_variant_set_r2_gate() {
    // A named set with an r2 gate keeps only within-set pairs whose r2 >= t.
    // Parity target: the ungated within-set output post-filtered at t.
    let set: Vec<String> = ["chr1:1000:A:T", "chr1:1200:A:T", "chr1:1400:A:T"]
        .iter()
        .map(|s| s.to_string())
        .collect();

    let ungated = {
        let temp_dir = tempfile::Builder::new()
            .prefix("ld_set_gate_ungated")
            .tempdir()
            .unwrap();
        write_varied_five(&temp_dir);
        let output_path = temp_dir.path().join("ld_ungated.parquet");
        let config = within_set_config(Vec::new(), set.clone());
        calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();
        read_ld_parquet_rows(&output_path)
    };

    // Pick a threshold strictly between the min and max emitted r2 so the gate
    // actually removes at least one pair (guards against a vacuous assertion).
    let mut r2s: Vec<f64> = ungated.iter().map(|r| r.r2).collect();
    r2s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert!(r2s.len() >= 2, "need >=2 pairs to exercise the gate");
    let threshold = (r2s[0] + r2s[r2s.len() - 1]) / 2.0;

    let gated = {
        let temp_dir = tempfile::Builder::new()
            .prefix("ld_set_gate_r2")
            .tempdir()
            .unwrap();
        write_varied_five(&temp_dir);
        let output_path = temp_dir.path().join("ld_gated.parquet");
        let config = LDConfig {
            window_r2: Some(threshold),
            ..within_set_config(Vec::new(), set.clone())
        };
        calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();
        read_ld_parquet_rows(&output_path)
    };

    let expected: Vec<LDRow> = ungated.into_iter().filter(|r| r.r2 >= threshold).collect();
    assert!(
        gated.len() < 3 && !gated.is_empty(),
        "gate should remove some but not all pairs (got {})",
        gated.len()
    );
    assert_eq!(
        sorted_pair_keys(&gated),
        sorted_pair_keys(&expected),
        "r2-gated set output must equal the post-filtered ungated set output"
    );
    for row in &gated {
        assert!(
            row.r2 >= threshold,
            "emitted a pair below the r2 gate: {row:?}"
        );
    }
}

#[test]
fn test_variant_set_dprime_gate() {
    // A named set with a D' gate keeps only within-set pairs clearing |D'| >= t.
    let set: Vec<String> = ["chr1:1000:A:T", "chr1:1200:A:T", "chr1:1400:A:T"]
        .iter()
        .map(|s| s.to_string())
        .collect();

    let ungated = {
        let temp_dir = tempfile::Builder::new()
            .prefix("ld_set_dp_ungated")
            .tempdir()
            .unwrap();
        write_varied_five(&temp_dir);
        let output_path = temp_dir.path().join("ld_ungated.parquet");
        let config = within_set_config(Vec::new(), set.clone());
        calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();
        read_ld_parquet_rows(&output_path)
    };

    let mut dps: Vec<f64> = ungated.iter().map(|r| r.dprime.abs()).collect();
    dps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let threshold = (dps[0] + dps[dps.len() - 1]) / 2.0;

    let gated = {
        let temp_dir = tempfile::Builder::new()
            .prefix("ld_set_dp_gated")
            .tempdir()
            .unwrap();
        write_varied_five(&temp_dir);
        let output_path = temp_dir.path().join("ld_gated.parquet");
        // D' gate only: no r2 gate (window_r2 = None).
        let config = LDConfig {
            window_r2: None,
            window_dprime: Some(threshold),
            ..within_set_config(Vec::new(), set.clone())
        };
        calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();
        read_ld_parquet_rows(&output_path)
    };

    let expected: Vec<LDRow> = ungated
        .into_iter()
        .filter(|r| r.dprime.abs() >= threshold)
        .collect();
    assert_eq!(
        sorted_pair_keys(&gated),
        sorted_pair_keys(&expected),
        "D'-gated set output must equal the post-filtered ungated set output"
    );
    for row in &gated {
        assert!(
            row.dprime.abs() >= threshold,
            "emitted a pair below the D' gate: {row:?}"
        );
    }
}

#[test]
fn test_variant_set_plus_index_gated() {
    // index-vs-set combined with an r2 gate: only anchor-vs-set pairs clearing
    // the gate are emitted.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_set_index_gated")
        .tempdir()
        .unwrap();
    write_varied_five(&temp_dir);

    let index_id = "chr1:1000:A:T".to_string();
    let set: Vec<String> = ["chr1:1200:A:T", "chr1:1400:A:T"]
        .iter()
        .map(|s| s.to_string())
        .collect();

    // Ungated index-vs-set to establish the two anchor pairs and their r2s.
    let ungated = {
        let output_path = temp_dir.path().join("ld_ungated.parquet");
        let config = within_set_config(vec![index_id.clone()], set.clone());
        calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();
        read_ld_parquet_rows(&output_path)
    };
    assert_eq!(ungated.len(), 2, "expected 2 ungated index-vs-set pairs");

    let mut r2s: Vec<f64> = ungated.iter().map(|r| r.r2).collect();
    r2s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let threshold = (r2s[0] + r2s[1]) / 2.0;

    let gated_path = temp_dir.path().join("ld_gated.parquet");
    let config = LDConfig {
        window_r2: Some(threshold),
        ..within_set_config(vec![index_id.clone()], set.clone())
    };
    calculate_ld_from_parquet(temp_dir.path(), config, &gated_path).unwrap();
    let gated = read_ld_parquet_rows(&gated_path);

    let expected: Vec<LDRow> = ungated.into_iter().filter(|r| r.r2 >= threshold).collect();
    assert_eq!(
        sorted_pair_keys(&gated),
        sorted_pair_keys(&expected),
        "gated index-vs-set output must equal the post-filtered ungated output"
    );
    for row in &gated {
        assert!(
            row.variant1 == index_id || row.variant2 == index_id,
            "gated index-vs-set pair must touch the anchor: {row:?}"
        );
        assert!(row.r2 >= threshold, "pair below the r2 gate: {row:?}");
    }
}

#[test]
fn test_index_variant_within_window() {
    // Capability check (bugfix unblocks this): an index variant with a symmetric
    // window and the all-by-all emit gate (window_r2 = Some(0.0)) emits only the
    // in-window pairs touching the index, never neighbor-vs-neighbor. This is
    // the Touching path, exercised to confirm it composes with the all-by-all
    // gate the pyo3 constructor now leaves as window_r2=None + all_by_all.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_index_in_window")
        .tempdir()
        .unwrap();
    write_varied_five(&temp_dir);

    let index_id = "chr1:1200:A:T".to_string();
    let output_path = temp_dir.path().join("ld_index_window.parquet");
    let config = LDConfig {
        window_kb: 1000,
        ld_window: 100,
        window_r2: Some(0.0),
        num_threads: 1,
        metrics: LdMetrics::R2Dprime,
        index_targets: Some(IndexTargets {
            variant_ids: vec![index_id.clone()],
            region: None,
            pairing: IndexPairing::Touching,
            set_ids: Vec::new(),
        }),
        ..LDConfig::default()
    };
    calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    let rows = read_ld_parquet_rows(&output_path);
    // 5 variants all within the 1000 kb window -> index touches the other 4.
    assert_eq!(rows.len(), 4, "expected 4 in-window index pairs: {rows:?}");
    for row in &rows {
        assert!(
            row.variant1 == index_id || row.variant2 == index_id,
            "index-window pair must touch the index: {row:?}"
        );
    }
}
