// Included into `parquet_ld_test`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

#[test]
fn test_metrics_r2_only_omits_dprime_column() {
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_r2_only")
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

    let output_path = temp_dir.path().join("ld_r2_only.parquet");
    let config = LDConfig {
        window_kb: 1,
        ld_window: 10,
        window_r2: Some(0.0),
        metrics: LdMetrics::R2,
        ..LDConfig::default()
    };
    calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    // Schema must be exactly the three r2-only columns (no dprime).
    let written = File::open(&output_path).unwrap();
    let schema = ParquetRecordBatchReaderBuilder::try_new(written)
        .unwrap()
        .schema()
        .clone();
    let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    assert_eq!(
        names,
        vec!["variant1", "variant2", "r2"],
        "r2-only schema drift"
    );

    let rows = read_ld_parquet_r2(&output_path);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].2, 1.0);
}

#[test]
fn target_chromosomes_scopes_report_to_requested_chromosome() {
    // Regression: the window-LD reporter must push `target_chromosomes` into
    // the block plan so `plan_blocks` skips parquet footers for non-target
    // chromosomes (a serialized per-file round trip on remote datasets), rather
    // than planning the whole genome and discarding the rest afterward. Behavior
    // is asserted at the output boundary: a chr2-targeted run over a two-
    // chromosome dataset must emit only chr2 pairs.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_target_chrom")
        .tempdir()
        .unwrap();
    write_variants_parquet(
        &temp_dir,
        "chr1.parquet",
        &perfect_ld_pair("chr1:1000:A:T", 1000, "chr1:1100:G:C", 1100),
    );
    write_variants_parquet(
        &temp_dir,
        "chr2.parquet",
        &perfect_ld_pair("chr2:2000:A:T", 2000, "chr2:2100:G:C", 2100),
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

    let output_path = temp_dir.path().join("ld_chr2.parquet");
    let config = LDConfig {
        window_kb: 1,
        ld_window: 10,
        window_r2: Some(0.0),
        metrics: LdMetrics::R2,
        target_chromosomes: vec!["2".to_string()],
        ..LDConfig::default()
    };
    calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    let rows = read_ld_parquet_r2(&output_path);
    assert_eq!(rows.len(), 1, "chr2-only run should emit exactly one pair");
    let (v1, v2, _) = &rows[0];
    assert!(
        v1.starts_with("chr2:") && v2.starts_with("chr2:"),
        "targeted run leaked non-chr2 pair: {v1} / {v2}"
    );
}

#[test]
fn target_chromosomes_prune_non_target_blocks_at_planning() {
    // Planning-level guard for the S3 short-circuit that
    // `target_chromosomes_scopes_report_to_requested_chromosome` cannot see.
    // The reporter pushes `target_chromosomes` into the
    // block plan so `plan_blocks` skips non-target files *before* reading their
    // parquet footers (a serialized remote round trip each). Two code paths
    // both yield "only chr2 in the output": (a) the fast path -- prune chr1
    // during planning; (b) the slow regression -- plan the whole genome then
    // discard chr1 downstream. They are output-identical, so a chr2-only pair
    // assertion passes either way and cannot catch a reintroduced full-genome
    // plan. This asserts one layer earlier -- the *plan* itself must contain
    // only chr2 blocks -- so the footer-skip cannot silently regress without
    // AWS. Mirrors the `with_selection_plan_opt` pushdown in `calculate_ld`.
    use std::collections::HashSet;

    let temp_dir = tempfile::Builder::new()
        .prefix("ld_plan_prune")
        .tempdir()
        .unwrap();
    write_variants_parquet(
        &temp_dir,
        "chr1.parquet",
        &perfect_ld_pair("chr1:1000:A:T", 1000, "chr1:1100:G:C", 1100),
    );
    write_variants_parquet(
        &temp_dir,
        "chr2.parquet",
        &perfect_ld_pair("chr2:2000:A:T", 2000, "chr2:2100:G:C", 2100),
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

    let repo = ParquetGenotypeRepository::new(temp_dir.path()).unwrap();

    // Baseline: with no selection plan the planner sees every file, so both
    // chromosomes appear in the plan. This anchors the pruning assertion --
    // it proves the fixture really does contain chr1 blocks to be skipped.
    let unfiltered = repo
        .plan_blocks(&BlockPlanRequest::new(4096))
        .expect("unfiltered plan");
    // Block chromosomes carry the raw metadata label ("1"/"2"); the reporter
    // applies the `chr` prefix downstream, so assert on the raw values here.
    let unfiltered_chroms: HashSet<&str> =
        unfiltered.iter().map(|b| b.chromosome.as_str()).collect();
    assert!(
        unfiltered_chroms.contains("1") && unfiltered_chroms.contains("2"),
        "unfiltered plan should span both chromosomes, saw {unfiltered_chroms:?}"
    );

    // Pushed-down chr2 allowlist: the plan must contain chr2 blocks and *zero*
    // chr1 blocks. A chr1 block here means the planner opened a chr1 file it
    // should have skipped -- the full-genome-plan regression.
    let plan = VariantSelectionPlan::new(Some(HashSet::from(["2".to_string()])), Vec::new(), None);
    let request = BlockPlanRequest::new(4096).with_selection_plan(&plan);
    let scoped = repo.plan_blocks(&request).expect("scoped plan");
    assert!(!scoped.is_empty(), "chr2-scoped plan should not be empty");
    assert!(
        scoped.iter().all(|b| b.chromosome == "2"),
        "chr2-scoped plan leaked non-chr2 blocks: {:?}",
        scoped
            .iter()
            .map(|b| b.chromosome.as_str())
            .collect::<Vec<_>>()
    );
}

#[test]
fn serial_outer_loop_emits_all_chromosomes_on_auto_wave() {
    // The window reporter iterates chromosomes serially (one resident wave at a
    // time) and, on the auto path (`wave_blocks == 0`, the default), sizes the
    // wave from a RAM budget. Neither change may alter output: a two-chromosome
    // run must still emit every in-window pair on both chromosomes, exactly
    // once each. Asserted at the output boundary so it is agnostic to the
    // internal loop structure and the resolved wave size.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_serial_outer")
        .tempdir()
        .unwrap();
    write_variants_parquet(
        &temp_dir,
        "chr1.parquet",
        &perfect_ld_pair("chr1:1000:A:T", 1000, "chr1:1100:G:C", 1100),
    );
    write_variants_parquet(
        &temp_dir,
        "chr2.parquet",
        &perfect_ld_pair("chr2:2000:A:T", 2000, "chr2:2100:G:C", 2100),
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

    let output_path = temp_dir.path().join("ld_all.parquet");
    let config = LDConfig {
        window_kb: 1,
        ld_window: 10,
        window_r2: Some(0.0),
        metrics: LdMetrics::R2,
        // No target filter: both chromosomes scan, exercising the serial outer
        // loop over more than one chromosome.
        wave_blocks: 0, // auto path -> auto_wave_blocks / budget sizing
        ..LDConfig::default()
    };
    calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    let mut rows = read_ld_parquet_r2(&output_path);
    rows.sort_by(|a, b| (a.0.as_str(), a.1.as_str()).cmp(&(b.0.as_str(), b.1.as_str())));
    let pairs: Vec<(&str, &str)> = rows
        .iter()
        .map(|(a, b, _)| (a.as_str(), b.as_str()))
        .collect();
    assert_eq!(
        pairs,
        vec![
            ("chr1:1000:A:T", "chr1:1100:G:C"),
            ("chr2:2000:A:T", "chr2:2100:G:C"),
        ],
        "serial outer loop over two chromosomes must emit exactly one pair per chromosome"
    );
}

#[test]
fn test_dense_fast_path_on_equals_off() {
    // The packed (dense fast path on) kernels must produce byte-identical
    // r²/D' to the canonical croaring path (dense off) for the same input,
    // mirroring the contract the prune engine enforces.
    let run = |dense: DenseFastPath| -> Vec<LDRow> {
        let temp_dir = tempfile::Builder::new()
            .prefix("ld_dense_ab")
            .tempdir()
            .unwrap();
        write_variants_parquet(&temp_dir, "chr1.parquet", &mixed_fixture());
        write_metadata(
            &temp_dir,
            100,
            &[FileMappingSpec {
                chrom: "1",
                file_path: "chr1.parquet",
                min_pos: 1000,
                max_pos: 1300,
            }],
        );
        let output_path = temp_dir.path().join("ld.parquet");
        let config = LDConfig {
            window_kb: 1000,
            ld_window: 10,
            window_r2: Some(0.0),
            metrics: LdMetrics::R2Dprime,
            dense_fast_path: dense,
            ..LDConfig::default()
        };
        calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();
        let mut rows = read_ld_parquet_rows(&output_path);
        rows.sort_by(|a, b| {
            (a.variant1.clone(), a.variant2.clone()).cmp(&(b.variant1.clone(), b.variant2.clone()))
        });
        rows
    };

    let on = run(DenseFastPath::On);
    let off = run(DenseFastPath::Off);
    assert_eq!(
        on.len(),
        off.len(),
        "dense on/off emitted different pair counts"
    );
    for (a, b) in on.iter().zip(off.iter()) {
        assert_eq!(a.variant1, b.variant1);
        assert_eq!(a.variant2, b.variant2);
        assert_eq!(
            a.r2.to_bits(),
            b.r2.to_bits(),
            "r2 differs dense on vs off: {a:?} {b:?}"
        );
        assert_eq!(
            a.dprime.to_bits(),
            b.dprime.to_bits(),
            "dprime differs dense on vs off: {a:?} {b:?}"
        );
    }
}

/// Missing-free, non-HWE variants for the r² bound skip. The first two are the
/// hom-alt-vs-het shape: one hom-alt carrier against one het carrier on the same
/// sample, so r² = 1 while the old haplotype MAF bound (~0.4975) skipped the
/// pair at `--r2 0.5`. The common variants against the singletons are
/// what the genotype bound can legitimately skip.
fn r2_bound_skip_fixture() -> Vec<VariantSpec> {
    vec![
        VariantSpec::new("chr1:1000:A:T", 1000, [], [7], []),
        VariantSpec::new("chr1:1100:G:C", 1100, [7], [], []),
        VariantSpec::new("chr1:1200:A:G", 1200, 0..50, [], []),
        VariantSpec::new("chr1:1300:C:T", 1300, 10..60, 60..70, []),
    ]
}

type SkipRun = (LdReportSummary, Vec<(String, String, f64)>);

fn run_r2_bound_skip(variants: &[VariantSpec], mode: R2BoundSkip) -> SkipRun {
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_r2_bound_skip")
        .tempdir()
        .unwrap();
    write_variants_parquet(&temp_dir, "chr1.parquet", variants);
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
    let output_path = temp_dir.path().join(format!("ld_{mode}.parquet"));
    let config = LDConfig {
        window_kb: 1000,
        ld_window: 10,
        window_r2: Some(0.5),
        metrics: LdMetrics::R2,
        r2_bound_skip: mode,
        ..LDConfig::default()
    };
    let summary = calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();
    let mut rows = read_ld_parquet_r2(&output_path);
    rows.sort_by(|a, b| (a.0.clone(), a.1.clone()).cmp(&(b.0.clone(), b.1.clone())));
    (summary, rows)
}

#[test]
fn test_r2_bound_skip_exact_same_pairs_fewer_comparisons() {
    let fixture = r2_bound_skip_fixture();
    let (summary_on, rows_on) = run_r2_bound_skip(&fixture, R2BoundSkip::Exact);
    let (summary_off, rows_off) = run_r2_bound_skip(&fixture, R2BoundSkip::Off);

    assert_eq!(
        rows_on, rows_off,
        "exact r2 bound skip changed emitted pairs"
    );
    let hom_alt_vs_het = rows_on
        .iter()
        .find(|(v1, v2, _)| v1 == "chr1:1000:A:T" && v2 == "chr1:1100:G:C")
        .expect("hom-alt vs het pair (r2 = 1) must be emitted with the skip on");
    assert!((hom_alt_vs_het.2 - 1.0).abs() < 1e-12);
    assert!(
        summary_on.total_r2_bound_skipped > 0,
        "expected r2_bound_skipped > 0 with the skip on"
    );
    assert_eq!(summary_off.total_r2_bound_skipped, 0);
    assert!(
        summary_on.total_comparisons < summary_off.total_comparisons,
        "skip on should compare fewer pairs: on={} off={}",
        summary_on.total_comparisons,
        summary_off.total_comparisons,
    );
    assert_eq!(summary_on.r2_bound_skip, R2BoundSkip::Exact);
    assert_eq!(summary_off.r2_bound_skip, R2BoundSkip::Off);
}

/// `exact` never skips a pair with a missing call; `fast` bounds those pairs
/// over every placement of the missing calls. The pairs it adds here are far
/// below the threshold, so the emitted set matches `off`.
#[test]
fn test_r2_bound_skip_fast_skips_pairs_with_missing_calls() {
    let mut fixture = r2_bound_skip_fixture();
    fixture.push(VariantSpec::new("chr1:1400:G:T", 1400, 0..45, [], 90..95));
    let (exact, rows_exact) = run_r2_bound_skip(&fixture, R2BoundSkip::Exact);
    let (fast, rows_fast) = run_r2_bound_skip(&fixture, R2BoundSkip::Fast);
    let (_, rows_off) = run_r2_bound_skip(&fixture, R2BoundSkip::Off);

    assert_eq!(rows_exact, rows_off);
    assert_eq!(rows_fast, rows_off);
    assert!(
        rows_fast
            .iter()
            .any(|(v1, v2, _)| v1 == "chr1:1200:A:G" && v2 == "chr1:1400:G:T"),
        "the high-r2 pair with missing calls must still be emitted"
    );
    assert!(
        fast.total_r2_bound_skipped > exact.total_r2_bound_skipped,
        "fast={} exact={}",
        fast.total_r2_bound_skipped,
        exact.total_r2_bound_skipped
    );
    assert_eq!(fast.r2_bound_skip, R2BoundSkip::Fast);
}

/// Structural missingness: `chr1:1350` is missing on samples 10..60, exactly
/// where `chr1:1400` carries its extra hets. Over the jointly called samples the
/// two are identical (r² = 1), while frequencies over each variant's own called
/// samples give r² ≈ 0.17. `fast` must still emit the pair and match `off`.
#[test]
fn test_r2_bound_skip_fast_matches_off_with_structural_missing_calls() {
    let mut fixture = r2_bound_skip_fixture();
    fixture.push(VariantSpec::new("chr1:1350:A:C", 1350, 0..10, [], 10..60));
    fixture.push(VariantSpec::new("chr1:1400:G:T", 1400, 0..60, [], []));
    let (_, rows_off) = run_r2_bound_skip(&fixture, R2BoundSkip::Off);
    let (fast, rows_fast) = run_r2_bound_skip(&fixture, R2BoundSkip::Fast);

    assert_eq!(rows_fast, rows_off);
    let structural = rows_fast
        .iter()
        .find(|(v1, v2, _)| v1 == "chr1:1350:A:C" && v2 == "chr1:1400:G:T")
        .expect("the structurally missing pair (r2 = 1) must be emitted under fast");
    assert!((structural.2 - 1.0).abs() < 1e-12);
    assert!(fast.total_r2_bound_skipped > 0);
}

#[test]
fn test_all_by_all_emits_every_in_window_pair() {
    // The all-by-all path is `window_r2 = Some(0.0)`: no gate filters anything,
    // so every in-window pair is emitted. Compare against a strict r² gate that
    // must drop at least one pair on the same fixture.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_all_by_all")
        .tempdir()
        .unwrap();
    write_variants_parquet(&temp_dir, "chr1.parquet", &mixed_fixture());
    write_metadata(
        &temp_dir,
        100,
        &[FileMappingSpec {
            chrom: "1",
            file_path: "chr1.parquet",
            min_pos: 1000,
            max_pos: 1300,
        }],
    );

    let run = |window_r2: f64| -> Vec<LDRow> {
        let output_path = temp_dir
            .path()
            .join(format!("ld_{}.parquet", (window_r2 * 100.0) as i64));
        let config = LDConfig {
            window_kb: 1000,
            ld_window: 10,
            window_r2: Some(window_r2),
            metrics: LdMetrics::R2Dprime,
            ..LDConfig::default()
        };
        calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();
        read_ld_parquet_rows(&output_path)
    };

    let all_by_all = run(0.0);
    let gated = run(0.5);
    assert!(
        !all_by_all.is_empty(),
        "all-by-all must emit every in-window pair"
    );
    assert!(
        gated.len() < all_by_all.len(),
        "a strict r² gate should drop at least one of the {} all-by-all pairs",
        all_by_all.len()
    );
}

/// The summary must account for every variant: `input` is the pre-QC decoded
/// count, `qc_pass` the survivors, and `dropped_qc` their difference. A
/// `min_mac` filter that removes exactly one fixture variant must show up as
/// `dropped_qc == 1`, and the distinct-variant count of emitted pairs must not
/// exceed the survivors or twice the pair count.
#[test]
fn test_summary_accounts_for_qc_filtered_and_unique_variants() {
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_qc_accounting")
        .tempdir()
        .unwrap();
    // mixed_fixture over 100 samples has MACs {100, 40, 10, 50}; a min_mac of
    // 25 drops the single mac=10 variant (chr1:1200) and keeps the other three.
    write_variants_parquet(&temp_dir, "chr1.parquet", &mixed_fixture());
    write_metadata(
        &temp_dir,
        100,
        &[FileMappingSpec {
            chrom: "1",
            file_path: "chr1.parquet",
            min_pos: 1000,
            max_pos: 1300,
        }],
    );

    let output_path = temp_dir.path().join("ld_qc_accounting.parquet");
    let config = LDConfig {
        window_kb: 1000,
        ld_window: 10,
        window_r2: Some(0.0),
        metrics: LdMetrics::R2Dprime,
        variant_qc: empiroar_identity::sample_set_config::SampleSetVariantQcConfig {
            min_mac: Some(25),
            ..Default::default()
        },
        ..LDConfig::default()
    };
    let summary = calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    assert_eq!(summary.total_input, 4, "four variants decoded pre-QC");
    assert_eq!(summary.total_qc_pass, 3, "min_mac=25 keeps three variants");
    assert_eq!(summary.total_dropped_qc, 1, "the mac=10 variant is dropped");
    assert_eq!(
        summary.total_input,
        summary.total_qc_pass + summary.total_dropped_qc
    );

    let chrom = &summary.per_chromosome[0];
    assert_eq!(chrom.input, 4);
    assert_eq!(chrom.qc_pass, 3);
    assert_eq!(chrom.dropped_qc, 1);

    // With an open r² gate every in-window pair among the three survivors is
    // emitted, so all three are distinct endpoints.
    assert!(summary.total_pairs > 0);
    assert_eq!(summary.total_unique_variants, 3);
    assert!(summary.total_unique_variants <= summary.total_qc_pass);
    assert!(summary.total_unique_variants <= 2 * summary.total_pairs);
    assert_eq!(chrom.unique_variants, summary.total_unique_variants);
}

/// A pair with complete disequilibrium (D'=1) but low r², produced when the
/// rarer variant's minor allele is a strict subset of the other's carriers.
/// `chr1:1000` carries ALT on samples 0..10 (freq 0.1); `chr1:1100` carries
/// ALT on samples 0..2 (freq 0.02). ALT is the minor allele at both loci, so
/// the composite sign is positive under both ALT and minor referencing.
fn low_r2_high_dprime_pair() -> Vec<VariantSpec> {
    vec![
        VariantSpec::new("chr1:1000:A:T", 1000, [], (0..10).collect::<Vec<_>>(), []),
        VariantSpec::new("chr1:1100:G:C", 1100, [], (0..2).collect::<Vec<_>>(), []),
    ]
}

/// A positively-associated pair where ALT is the *major* allele at the first
/// locus. `chr1:2000` carries ALT on samples 0..90 (freq 0.9 -> ALT major,
/// minor = REF); `chr1:2100` carries ALT on samples 0..10 (freq 0.1 -> ALT
/// minor). Their ALT dosages are positively correlated (alt_sign = +), but the
/// minor alleles (REF at locus 1, ALT at locus 2) are in repulsion, so
/// minor_sign = -. This is the case that distinguishes `window_dprime_minor`
/// from `window_dprime_signed`.
fn alt_major_positive_pair() -> Vec<VariantSpec> {
    vec![
        VariantSpec::new("chr1:2000:A:T", 2000, [], (0..90).collect::<Vec<_>>(), []),
        VariantSpec::new("chr1:2100:G:C", 2100, [], (0..10).collect::<Vec<_>>(), []),
    ]
}

/// The `window_dprime*` gates are OR-combined with `window_r2`: a pair below
/// the r² bound is still emitted when it clears a D' gate.
#[test]
fn test_window_dprime_or_combination_emits_low_r2_pair() {
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_window_dprime_or")
        .tempdir()
        .unwrap();
    write_variants_parquet(&temp_dir, "chr1.parquet", &low_r2_high_dprime_pair());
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

    let run = |label: &str, mutate: &dyn Fn(&mut LDConfig)| -> Vec<LDRow> {
        let output_path = temp_dir.path().join(format!("ld_{label}.parquet"));
        let mut config = LDConfig {
            window_kb: 1000,
            ld_window: 10,
            // A strict r² bound the low-r² pair cannot clear on its own.
            window_r2: Some(0.5),
            metrics: LdMetrics::R2Dprime,
            ..LDConfig::default()
        };
        mutate(&mut config);
        calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();
        read_ld_parquet_rows(&output_path)
    };

    // r²-only gate: the pair's r² is below 0.5, so nothing is emitted.
    let r2_only = run("r2_only", &|_c| {});
    assert!(
        r2_only.is_empty(),
        "expected the low-r² pair to be dropped by window_r2=0.5, got {r2_only:?}"
    );

    // Unsigned D' OR gate rescues it: D' = 1.0 clears window_dprime.
    let unsigned = run("unsigned", &|c| c.window_dprime = Some(0.99));
    assert_eq!(
        unsigned.len(),
        1,
        "window_dprime OR gate should emit the D'=1 pair despite low r²"
    );
    assert!(
        unsigned[0].r2 < 0.5,
        "sanity: the rescued pair is below window_r2"
    );
    assert!(
        unsigned[0].dprime >= 0.99,
        "rescued pair should have high D'"
    );

    // Minor-referenced signed gate: both minor alleles coupled (positive), so a
    // positive threshold keeps it; a threshold above 1.0 is impossible, but a
    // threshold that requires strong repulsion drops it.
    let minor_attraction = run("minor_pos", &|c| c.window_dprime_minor = Some(0.5));
    assert_eq!(
        minor_attraction.len(),
        1,
        "minor alleles are coupled (positive), so window_dprime_minor=0.5 keeps the pair"
    );
    let minor_repulsion = run("minor_neg", &|c| c.window_dprime_minor = Some(-0.5));
    // A pair with minor_sign*D' = +1.0 trivially satisfies >= -0.5, so it is
    // still emitted; verify the gate does not spuriously drop attraction pairs.
    assert_eq!(
        minor_repulsion.len(),
        1,
        "minor_sign*D' = +1 satisfies the -0.5 lower bound"
    );
}

/// `window_dprime_minor` and `window_dprime_signed` diverge on a pair whose ALT
/// alleles are coupled but whose minor alleles are in repulsion (ALT major at
/// one locus).
#[test]
fn test_window_dprime_minor_vs_signed_divergence() {
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_dprime_minor_vs_signed")
        .tempdir()
        .unwrap();
    write_variants_parquet(&temp_dir, "chr1.parquet", &alt_major_positive_pair());
    write_metadata(
        &temp_dir,
        100,
        &[FileMappingSpec {
            chrom: "1",
            file_path: "chr1.parquet",
            min_pos: 2000,
            max_pos: 2100,
        }],
    );

    let try_run = |label: &str, mutate: &dyn Fn(&mut LDConfig)| -> std::io::Result<Vec<LDRow>> {
        let output_path = temp_dir.path().join(format!("ld_{label}.parquet"));
        let mut config = LDConfig {
            window_kb: 1000,
            ld_window: 10,
            // No r² gate (window_r2 = None), so only the D' gates decide
            // emission — the modes are independent, no fragile r²=1.01 sentinel.
            window_r2: None,
            metrics: LdMetrics::R2Dprime,
            ..LDConfig::default()
        };
        mutate(&mut config);
        calculate_ld_from_parquet(temp_dir.path(), config, &output_path)?;
        Ok(read_ld_parquet_rows(&output_path))
    };
    let run = |label: &str, mutate: &dyn Fn(&mut LDConfig)| -> Vec<LDRow> {
        try_run(label, mutate).unwrap()
    };

    // Sanity: with no r² gate and no D' gate, no gate is active, so the run is
    // rejected up front rather than silently emitting nothing.
    let err = try_run("none", &|_c| {}).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

    // ALT alleles are positively coupled: the ALT-referenced signed gate keeps
    // the pair.
    let alt_pos = run("alt_pos", &|c| c.window_dprime_signed = Some(0.5));
    assert_eq!(
        alt_pos.len(),
        1,
        "ALT alleles coupled (alt_sign +), so window_dprime_signed=0.5 keeps the pair"
    );

    // Minor alleles are in complete repulsion: minor_sign * D' = -1.0. The
    // gate is a signed *lower bound* on minor_sign*D', so a positive threshold
    // drops it (strong repulsion is far below the bound).
    let minor_pos = run("minor_pos", &|c| c.window_dprime_minor = Some(0.5));
    assert!(
        minor_pos.is_empty(),
        "minor alleles in repulsion (minor_sign*D' = -1), so window_dprime_minor=0.5 must drop the pair, got {minor_pos:?}"
    );

    // A lower bound of -0.5 still excludes -1.0, so it is also dropped: only a
    // bound at or below the signed value admits it.
    let minor_mid = run("minor_mid", &|c| c.window_dprime_minor = Some(-0.5));
    assert!(
        minor_mid.is_empty(),
        "minor_sign*D' = -1 is below the -0.5 lower bound, so the pair is dropped"
    );

    // A lower bound of -1.0 admits the fully-repulsed pair.
    let minor_neg = run("minor_neg", &|c| c.window_dprime_minor = Some(-1.0));
    assert_eq!(
        minor_neg.len(),
        1,
        "window_dprime_minor=-1.0 admits the fully-repulsed pair"
    );
}
