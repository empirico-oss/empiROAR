// Included into `parquet_ld_test`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

#[test]
fn inter_chrom_emits_only_cross_chromosome_pairs() {
    // Two chromosomes. chr1 carries A and B in perfect intra-chromosomal LD;
    // chr2 carries C (perfect LD with both A and B) and D (uncorrelated with
    // A/B). Inter-chromosomal mode must emit ONLY cross-chromosome pairs, so
    // the intra-chromosomal A-B pair never appears; the r² gate additionally
    // drops the uncorrelated cross pairs A-D / B-D, leaving exactly A-C and
    // B-C.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_inter_chrom")
        .tempdir()
        .unwrap();
    let alt: Vec<u32> = (0..50).collect();
    let alt_shift: Vec<u32> = (25..75).collect();
    write_variants_parquet(
        &temp_dir,
        "chr1.parquet",
        &[
            VariantSpec::new("chr1:1000:A:T", 1000, [], alt.clone(), []),
            VariantSpec::new("chr1:1100:G:C", 1100, [], alt.clone(), []),
        ],
    );
    write_variants_parquet(
        &temp_dir,
        "chr2.parquet",
        &[
            VariantSpec::new("chr2:2000:A:T", 2000, [], alt.clone(), []),
            VariantSpec::new("chr2:2100:G:C", 2100, [], alt_shift, []),
        ],
    );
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
                min_pos: 2000,
                max_pos: 2100,
            },
        ],
    );

    let output_path = temp_dir.path().join("icld.parquet");
    let config = LDConfig {
        window_r2: Some(0.5),
        metrics: LdMetrics::R2,
        inter_chrom: true,
        ..LDConfig::default()
    };
    let summary = calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    let rows = read_ld_parquet_r2(&output_path);

    // Every emitted pair spans two different chromosomes.
    for (v1, v2, _) in &rows {
        let c1 = v1.split(':').next().unwrap();
        let c2 = v2.split(':').next().unwrap();
        assert_ne!(
            c1, c2,
            "inter-chrom mode must never emit an intra-chromosomal pair: {v1} {v2}"
        );
    }

    let pairs: std::collections::HashSet<(&str, &str)> = rows
        .iter()
        .map(|(a, b, _)| (a.as_str(), b.as_str()))
        .collect();
    // The two perfect-LD cross-chromosome pairs are present (variant1 is the
    // lower global seq, i.e. the chr1 endpoint).
    assert!(
        pairs.contains(&("chr1:1000:A:T", "chr2:2000:A:T")),
        "{pairs:?}"
    );
    assert!(
        pairs.contains(&("chr1:1100:G:C", "chr2:2000:A:T")),
        "{pairs:?}"
    );
    // The intra-chromosomal chr1 pair is absent.
    assert!(
        !pairs.contains(&("chr1:1000:A:T", "chr1:1100:G:C")),
        "{pairs:?}"
    );
    assert_eq!(
        rows.len(),
        2,
        "only the two perfect-LD cross pairs pass the gate"
    );
    assert_eq!(summary.total_pairs, 2);
    // Four cross-chromosome candidate pairs (2 chr1 × 2 chr2) reached the
    // kernel; all four MAFs are 0.5, so none were MAF-skipped.
    assert_eq!(summary.total_comparisons, 4);
    assert_eq!(summary.total_r2_bound_skipped, 0);
}

#[test]
fn inter_chrom_tiling_is_invariant_to_tranche_size() {
    // Tiling invariance: the streamed cross-chromosome result must be identical
    // whether chr1 is scanned as one big tranche or cut into many small ones.
    // chr1 spans more than one block (> LD_BLOCK_VARIANTS), with two planted
    // variants — one in the first block, one in the last — that are in perfect
    // LD with both chr2 variants. Everything else is decorrelated noise that
    // the strict r² gate drops. Forcing tranche_variants=1 (a tranche per
    // block) must emit exactly the same pairs as a single whole-chromosome
    // tranche.
    const N_CHR1: usize = 4200; // > 4096 => at least two blocks
    const PLANTED_A: usize = 5; // in the first block
    const PLANTED_B: usize = 4150; // in the last block
    let carriers_s: Vec<u32> = (0..50).collect();

    let mut chr1: Vec<VariantSpec> = Vec::with_capacity(N_CHR1);
    for i in 0..N_CHR1 {
        let pos = 1000 + i as u32;
        let id = format!("chr1:{pos}:A:T");
        if i == PLANTED_A || i == PLANTED_B {
            chr1.push(VariantSpec::new(&id, pos, [], carriers_s.clone(), []));
        } else {
            // 40 contiguous alt-homozygotes at a rotating offset: never equal to
            // the 50-carrier planted set, and its best-case overlap gives
            // r² < 0.7, well under the 0.99 gate.
            let off = (i % 50) as u32;
            let noise: Vec<u32> = (off..off + 40).collect();
            chr1.push(VariantSpec::new(&id, pos, [], noise, []));
        }
    }

    let planted_a_id = format!("chr1:{}:A:T", 1000 + PLANTED_A as u32);
    let planted_b_id = format!("chr1:{}:A:T", 1000 + PLANTED_B as u32);

    let run = |force_tranche: &str| -> Vec<(String, String)> {
        let temp_dir = tempfile::Builder::new()
            .prefix("ld_icld_tiling")
            .tempdir()
            .unwrap();
        write_variants_parquet(&temp_dir, "chr1.parquet", &chr1);
        write_variants_parquet(
            &temp_dir,
            "chr2.parquet",
            &[
                VariantSpec::new("chr2:2000:A:T", 2000, [], carriers_s.clone(), []),
                VariantSpec::new("chr2:2100:A:T", 2100, [], carriers_s.clone(), []),
            ],
        );
        write_metadata(
            &temp_dir,
            100,
            &[
                FileMappingSpec {
                    chrom: "1",
                    file_path: "chr1.parquet",
                    min_pos: 1000,
                    max_pos: 1000 + (N_CHR1 as u32) - 1,
                },
                FileMappingSpec {
                    chrom: "2",
                    file_path: "chr2.parquet",
                    min_pos: 2000,
                    max_pos: 2100,
                },
            ],
        );
        let output_path = temp_dir.path().join("icld.parquet");
        let config = LDConfig {
            window_r2: Some(0.99),
            metrics: LdMetrics::R2,
            inter_chrom: true,
            ..LDConfig::default()
        };
        std::env::set_var("EMPIROAR_ICLD_TRANCHE_VARIANTS", force_tranche);
        let _summary = calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();
        let mut pairs: Vec<(String, String)> = read_ld_parquet_r2(&output_path)
            .into_iter()
            .map(|(a, b, _)| (a, b))
            .collect();
        pairs.sort();
        pairs
    };

    // Guard the process-global env override so a concurrent test does not see a
    // half-applied value (a forced tranche size is correctness-invariant, but
    // this keeps the two runs cleanly ordered).
    let pairs_single;
    let pairs_many;
    {
        let _guard = ICLD_TRANCHE_ENV_LOCK.lock().unwrap();
        pairs_many = run("1"); // one tranche per block
        pairs_single = run("100000000"); // one whole-chromosome tranche
        std::env::remove_var("EMPIROAR_ICLD_TRANCHE_VARIANTS");
    }

    let mut expected = vec![
        (planted_a_id.clone(), "chr2:2000:A:T".to_string()),
        (planted_a_id.clone(), "chr2:2100:A:T".to_string()),
        (planted_b_id.clone(), "chr2:2000:A:T".to_string()),
        (planted_b_id.clone(), "chr2:2100:A:T".to_string()),
    ];
    expected.sort();

    assert_eq!(
        pairs_many, pairs_single,
        "many-tranche and single-tranche runs must emit identical pairs"
    );
    assert_eq!(
        pairs_single, expected,
        "only the four planted perfect-LD cross pairs pass the 0.99 gate"
    );
}
