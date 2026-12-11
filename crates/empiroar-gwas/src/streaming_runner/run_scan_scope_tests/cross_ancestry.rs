// Cross-ancestry Firth reprocess: the score pass's projections, block size, and the in-memory sink.

fn cross_ancestry_config(dir: &Path, id: &str, loco: bool) -> GwasConfig {
    // In `pop1` the cases are the carriers of the stride-3 variant, so its
    // rows trigger; `pop2`'s cases do not track it, so its score rows are
    // the targets.
    let cases: Vec<f64> = (0..60u32)
        .map(|i| match i < SAMPLES_PER_SET as u32 {
            true => f64::from(u8::from(i % 3 != 2)),
            false => f64::from(u8::from((i * 7) % 5 < 2)),
        })
        .collect();
    cross_ancestry_config_over(dir, &CHROMS, id, cases, loco)
}

/// The cross-ancestry Firth config for `cases` over a dataset storing
/// `chroms`.
fn cross_ancestry_config_over(
    dir: &Path,
    chroms: &[(&str, u32)],
    id: &str,
    cases: Vec<f64>,
    loco: bool,
) -> GwasConfig {
    let mut config = config_over(dir, chroms, &[(id, cases)], loco);
    config.firth_threshold = 0.05;
    config.consistent_test_type_across_sample_sets = true;
    config.consistent_test_type_p_threshold = 0.05;
    config.consistent_test_type_mcc_threshold = 0;
    config.consistent_test_type_mac_threshold = 0;
    config
}

/// The cross-ancestry Firth pass reprocesses a block's rows after every
/// sample set of the block is scored, so it reads projections the score
/// pass built. Every target reprocesses, with or without LOCO, and one block
/// per variant writes the rows one block per chromosome writes.
#[test]
fn cross_ancestry_firth_reprocess_reads_the_blocks_projections() {
    for loco in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let config = cross_ancestry_config(temp.path(), "reprocess_bt", loco);
        let order = ordered(&CHROMS);
        let per_variant = scan(streamed_in_order(config.clone(), &order, 1)).sorted_rows();
        let per_chromosome = scan(streamed_in_order(config, &order, 3)).sorted_rows();

        let reprocessed: Vec<&String> = per_variant
            .iter()
            .filter(|row| row.starts_with("pop2/") && row.contains("/FirthRegression/"))
            .collect();
        assert!(!reprocessed.is_empty(), "loco={loco}: {per_variant:#?}");
        assert!(
            per_variant
                .iter()
                .all(|row| !row.contains("FirthReprocess")),
            "loco={loco}: {per_variant:#?}"
        );
        assert_eq!(per_chromosome, per_variant, "loco={loco}");
    }
}

/// Two variants per block over the ordered stream block chr1's last variant
/// apart from chr2's first, so the `pop2` chr2 reprocess target reads chr2's
/// projection and null fit, with or without LOCO, and every row equals the
/// one-variant-per-block scan's.
#[test]
fn blocks_of_two_reprocess_every_target_as_blocks_of_one_do() {
    for loco in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let config = cross_ancestry_config(temp.path(), "span_bt", loco);
        let order = ordered(&CHROMS);
        let per_variant = scan(streamed_in_order(config.clone(), &order, 1)).sorted_rows();
        let paired = scan(streamed_in_order(config, &order, 2)).sorted_rows();

        let target = "pop2/span_bt/chr2/chr2:100:A:G/";
        let row = |rows: &[String]| rows.iter().find(|row| row.starts_with(target)).cloned();
        let expected = row(&per_variant).expect("target row");
        assert!(expected.contains("/FirthRegression/") && expected.ends_with("/None"));
        assert_rows_close(&paired, &per_variant, &format!("loco={loco}"));
    }
}

/// A run that returns its rows stores them through the same scan as one that
/// writes them, so the cross-ancestry Firth reprocess applies to both.
#[test]
fn an_in_memory_run_returns_the_rows_a_repository_stores() {
    for loco in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let config = cross_ancestry_config(temp.path(), "memory_bt", loco);
        let stored = scan(prepared_runner(config.clone())).sorted_rows();
        assert!(
            stored.iter().any(|row| row.contains("/Some(true)/")),
            "loco={loco}: a target is reprocessed: {stored:#?}"
        );
        let mut returned: Vec<String> = prepared_runner(config)
            .with_result_capture()
            .run()
            .expect("in-memory run")
            .into_rows()
            .expect("rows")
            .iter()
            .map(row_line)
            .collect();
        returned.sort();
        assert_rows_close(&returned, &stored, &format!("loco={loco}"));
    }
}
