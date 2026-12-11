/// Per-unit position pruning must not footer or decode panel files outside the
/// unit's loci. The association is confined to chr21, and the chr22 panel file
/// is poisoned (invalid parquet). A clean run over the chr21-only allowlist
/// proves the chr22 file was pruned before any footer/decode — the fix for the
/// whole-genome decode that dominated wall time.
#[test]
fn clump_prunes_panel_files_outside_the_unit_loci() {
    let (temp_dir, dataset_path) = build_two_chrom_fixture();

    // Association: only chr21 variants (the canonical fixture significances).
    let assoc_root = temp_dir.path().join("assoc_parquet");
    write_partitioned_assoc(
        &assoc_root,
        "phenoA",
        "chr21",
        &[
            ("chr21:100000:A:T", 100_000, 1e-9, 0.7),
            ("chr21:100100:A:T", 100_100, 1e-5, 0.3),
            ("chr21:5000000:A:T", 5_000_000, 1e-8, -0.5),
            ("chr21:8000000:A:T", 8_000_000, 1e-7, 0.9),
        ],
    );

    // Poison chr22 AFTER building the dataset: the run must never touch it.
    poison_chromosome_files(&dataset_path, "chr22");

    let columns = ParquetColumns {
        variant_id_field: Some("snp".to_string()),
        p_field: "pval".to_string(),
        chrom_field: "contig".to_string(),
        pos_field: "bp".to_string(),
        effect_size_field: Some("beta".to_string()),
        phenotype_field: Some("phenotype_id".to_string()),
        ..Default::default()
    };
    let source = ParquetPValueSource::new(
        assoc_root.to_str().unwrap(),
        1e-2,
        columns,
        "all_samples".to_string(),
        "default_pheno".to_string(),
        None,
        None,
        None,
    )
    .expect("source");

    let repo = ParquetGenotypeRepository::new(&dataset_path).unwrap();
    let total = repo.metadata.total_sample_count as u32;
    let out = temp_dir.path().join("pruned_out");
    let summaries = run_ld_clump(
        &repo,
        total,
        &source,
        &phenome_config(&dataset_path, out, ClumpOutputLayout::Flat),
    )
    .expect("run must succeed without touching the poisoned chr22 file");

    // Leads are the chr21 clumps; chr22 contributed nothing (never read).
    let summary = &summaries[0];
    assert_eq!(summary.phenotype_id, "phenoA");
    assert_eq!(summary.num_clumps, 3, "v1, v4, v7 leads on chr21");
    assert_eq!(summary.panel_matched_variants, 4);

    // Direct plan-level evidence: a chr21-confined position plan selects strictly
    // fewer blocks than the unfiltered full-panel plan (which spans chr22 too).
    // Build the plan over a valid repo view (reuse the same dataset before it
    // matters that chr22 is poisoned — planning the scoped plan never footers
    // chr22, and the full plan is only used for the block-count upper bound on a
    // fresh non-poisoned dataset).
    let (_fresh_dir, fresh_dataset) = build_two_chrom_fixture();
    let fresh_repo = ParquetGenotypeRepository::new(&fresh_dataset).unwrap();
    let full = planned_block_count(&fresh_repo, None);
    let scoped_plan = VariantSelectionPlan::new(
        None,
        Vec::new(),
        Some(vec![
            "chr21:100000:A:T".to_string(),
            "chr21:5000000:A:T".to_string(),
            "chr21:8000000:A:T".to_string(),
        ]),
    )
    .pruning_hint();
    let scoped = planned_block_count(&fresh_repo, Some(&scoped_plan));
    assert!(
        scoped < full,
        "position-scoped plan ({scoped} blocks) must prune vs the full panel ({full} blocks)"
    );
}

/// Pruning must change only which panel blocks are decoded, never the clump
/// output. Clumping the same chr21 association against (a) a chr21-only panel
/// (nothing to prune) and (b) a chr21+chr22 panel (chr22 pruned away) must
/// yield byte-identical `.clumps.tsv`. This is the determinism guard: the
/// pruned path and the full-panel path agree on leads, members, and counts.
#[test]
fn pruned_and_full_panel_clumps_are_identical() {
    let rows: [(&str, u32, f64, f64); 7] = [
        ("chr21:100000:A:T", 100_000, 1e-9, 0.7),
        ("chr21:100100:A:T", 100_100, 1e-5, 0.3),
        ("chr21:100200:A:T", 100_200, 2e-3, 0.1),
        ("chr21:5000000:A:T", 5_000_000, 1e-8, -0.5),
        ("chr21:5000100:A:T", 5_000_100, 5e-4, -0.2),
        ("chr21:100300:A:T", 100_300, 0.5, 0.0),
        ("chr21:8000000:A:T", 8_000_000, 1e-7, 0.9),
    ];
    let columns = ParquetColumns {
        variant_id_field: Some("snp".to_string()),
        p_field: "pval".to_string(),
        chrom_field: "contig".to_string(),
        pos_field: "bp".to_string(),
        effect_size_field: Some("beta".to_string()),
        phenotype_field: Some("phenotype_id".to_string()),
        ..Default::default()
    };

    let run = |dataset_path: &Path, tmp: &Path, tag: &str| -> String {
        let assoc_root = tmp.join(format!("assoc_{tag}"));
        write_partitioned_assoc(&assoc_root, "phenoA", "chr21", &rows);
        let source = ParquetPValueSource::new(
            assoc_root.to_str().unwrap(),
            1e-2,
            columns.clone(),
            "all_samples".to_string(),
            "default_pheno".to_string(),
            None,
            None,
            None,
        )
        .expect("source");
        let repo = ParquetGenotypeRepository::new(dataset_path).unwrap();
        let total = repo.metadata.total_sample_count as u32;
        let out = tmp.join(format!("out_{tag}"));
        run_ld_clump(
            &repo,
            total,
            &source,
            &phenome_config(dataset_path, out.clone(), ClumpOutputLayout::Flat),
        )
        .expect("run");
        std::fs::read_to_string(out.join("all_samples__phenoA.clumps.tsv")).unwrap()
    };

    // (a) chr21-only panel: no chr22 to prune.
    let (single_dir, single_dataset, _v) = build_clump_fixture();
    let single_tsv = run(&single_dataset, single_dir.path(), "single");

    // (b) chr21+chr22 panel: chr22 must be pruned, output unchanged.
    let (two_dir, two_dataset) = build_two_chrom_fixture();
    let two_tsv = run(&two_dataset, two_dir.path(), "two");

    assert_eq!(
        single_tsv, two_tsv,
        "pruning an off-target chromosome must not change the clump output"
    );
}

/// Build a single-chromosome dense panel: `n_variants` on chr21 at 100 bp
/// spacing, all packed into row groups of `rows_per_batch`. This mirrors the
/// real regime the RowFilter targets — a row group holds thousands of panel
/// variants of which a clump unit wants only a sparse allowlist. Returns the
/// temp dir, dataset path, and the ordered variant ids.
fn build_dense_rowgroup_fixture(
    n_variants: usize,
    rows_per_batch: usize,
) -> (tempfile::TempDir, PathBuf, Vec<String>) {
    let ids: Vec<String> = (0..n_variants)
        .map(|i| format!("chr21:{}:A:T", 100_000 + i as u32 * 100))
        .collect();
    // Give every variant a distinct, non-degenerate carrier set so decode +
    // QC does real work (deterministic, seed-free pseudo-random spread).
    let genotypes: Vec<ETXRoaringGenotype> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| {
            let carriers: Vec<u32> = (0..TOTAL_SAMPLES)
                .filter(|s| (s.wrapping_mul(31).wrapping_add(i as u32)) % 5 == 0)
                .collect();
            genotype(id, &carriers)
        })
        .collect();

    let temp_dir = tempfile::Builder::new()
        .prefix("ld_clump_dense_rg")
        .tempdir()
        .unwrap();
    let dataset_path = temp_dir.path().join("dataset.roar");
    let sample_ids: Vec<String> = (0..TOTAL_SAMPLES).map(|i| format!("s{i}")).collect();
    // Pack all variants into one file as `rows_per_batch`-sized row groups.
    let batches_per_file = n_variants.div_ceil(rows_per_batch).max(1);
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(dataset_path.to_str().unwrap())
        .description("ld-clump dense row-group fixture")
        .rows_per_batch(rows_per_batch)
        .batches_per_file(batches_per_file)
        .threads(1)
        .build()
        .expect("dense dataset should build");

    (temp_dir, dataset_path, ids)
}

/// Decode every block of a plan through the public repo API and return the set
/// of decoded variant ids. With the strict plan a parquet `RowFilter` skips
/// non-allowlist rows during decode; with `pruning_hint()` the whole row group
/// is decoded and the caller must filter afterwards.
fn decoded_ids(blocks: &[BlockMetadata]) -> HashSet<String> {
    let mut ids = HashSet::new();
    for block in blocks {
        for g in
            ParquetGenotypeRepository::process_block_from_metadata(block).expect("decode block")
        {
            ids.insert(g.variant_id);
        }
    }
    ids
}

/// The RowFilter path must decode exactly the allowlist variants, and the
/// resulting variant set must be identical to decoding the full row group under
/// `pruning_hint()` and filtering to the allowlist in memory. This is the
/// determinism guard for the pushdown: it changes which rows are deserialized,
/// never which variants the clumper sees.
///
/// Id-convention invariant: the RowFilter matches the panel identity column
/// (`genetic_entity_id` v3+ / legacy `id`) against the sumstats-derived
/// allowlist ids — the same `chr:pos:ref:alt` match the post-decode
/// `Some(allowlist)` filter in `clump_chromosome` already relies on, so if ids
/// align for clumping they align for the RowFilter.
#[test]
fn strict_row_filter_decodes_same_variants_as_full_decode() {
    let (_dir, dataset_path, ids) = build_dense_rowgroup_fixture(400, 400);
    let repo = ParquetGenotypeRepository::new(&dataset_path).unwrap();

    // Sparse allowlist: a handful of variants scattered through the dense group.
    let allowlist: Vec<String> = [0usize, 37, 128, 255, 399]
        .iter()
        .map(|&i| ids[i].clone())
        .collect();
    let allow_set: HashSet<String> = allowlist.iter().cloned().collect();

    let strict = VariantSelectionPlan::new(None, Vec::new(), Some(allowlist.clone()));
    let audit = strict.pruning_hint();

    let strict_blocks = repo
        .plan_blocks(&BlockPlanRequest::new(4096).with_selection_plan(&strict))
        .expect("strict plan");
    let audit_blocks = repo
        .plan_blocks(&BlockPlanRequest::new(4096).with_selection_plan(&audit))
        .expect("audit plan");

    let strict_ids = decoded_ids(&strict_blocks);
    let audit_ids: HashSet<String> = decoded_ids(&audit_blocks)
        .into_iter()
        .filter(|id| allow_set.contains(id))
        .collect();

    assert_eq!(
        strict_ids, allow_set,
        "strict RowFilter must decode exactly the allowlist variants"
    );
    assert_eq!(
        strict_ids, audit_ids,
        "strict-pushdown and full-decode-then-filter must yield identical variant sets"
    );
}

/// Timing harness (ignored by default; run with `--ignored --nocapture`).
/// Compares decode wall time for the strict RowFilter path vs the
/// `pruning_hint()` full-decode path over a dense row group with a sparse
/// allowlist — the regime that matches a real biobank panel. Prints both times so
/// the perf gate can be evaluated; asserts only that strict is not a gross
/// regression, since exact timing is machine-dependent.
#[test]
#[ignore = "timing harness; run explicitly with --ignored --nocapture"]
fn bench_strict_vs_full_decode_dense_rowgroup() {
    // Row-group size must be <= the ld-clump block size (LD_CLUMP_BLOCK_VARIANTS
    // = 4096) so each block segment covers a whole row group; only then does
    // `process_block_*_from_metadata` apply the parquet RowFilter (partial
    // segments suppress it, since the post-decode slice math needs every row).
    // The default panel row-group size is 1000 (parquet_utils.rs), which fits.
    const N_VARIANTS: usize = 40_000;
    const ROWS_PER_BATCH: usize = 1_000;
    const N_ALLOW: usize = 200;
    const REPEATS: usize = 5;

    let (_dir, dataset_path, ids) = build_dense_rowgroup_fixture(N_VARIANTS, ROWS_PER_BATCH);
    let repo = ParquetGenotypeRepository::new(&dataset_path).unwrap();

    let allowlist: Vec<String> = (0..N_ALLOW)
        .map(|k| ids[(k * N_VARIANTS / N_ALLOW).min(N_VARIANTS - 1)].clone())
        .collect();
    let allow_set: HashSet<String> = allowlist.iter().cloned().collect();

    let strict = VariantSelectionPlan::new(None, Vec::new(), Some(allowlist.clone()));
    let audit = strict.pruning_hint();

    let time_path = |plan: &VariantSelectionPlan, filter_after: bool| -> (f64, usize) {
        let blocks = repo
            .plan_blocks(&BlockPlanRequest::new(4096).with_selection_plan(plan))
            .expect("plan");
        let mut last = 0usize;
        let start = std::time::Instant::now();
        for _ in 0..REPEATS {
            let mut kept = 0usize;
            for block in &blocks {
                for g in
                    ParquetGenotypeRepository::process_block_from_metadata(block).expect("decode")
                {
                    if !filter_after || allow_set.contains(&g.variant_id) {
                        kept += 1;
                    }
                }
            }
            last = kept;
        }
        (start.elapsed().as_secs_f64() / REPEATS as f64, last)
    };

    // strict: rows the RowFilter materializes (>= allowlist; boundary row
    // groups split by the block size decode fully because a partial segment
    // suppresses the RowFilter). audit: full decode then in-memory filter.
    let (strict_s, strict_kept) = time_path(&strict, true);
    let (audit_s, audit_kept) = time_path(&audit, true);

    eprintln!(
        "bench dense row group: n_variants={N_VARIANTS} rows_per_batch={ROWS_PER_BATCH} \
         allow={N_ALLOW} block_size=4096\n  strict RowFilter: {strict_s:.6}s/iter \
         (allowlist rows kept {strict_kept})\n  full decode+filter: {audit_s:.6}s/iter \
         (kept {audit_kept})\n  speedup: {:.2}x",
        audit_s / strict_s.max(f64::MIN_POSITIVE)
    );

    // Both paths must surface exactly the allowlist to the clumper.
    assert_eq!(strict_kept, N_ALLOW, "strict path surfaces the allowlist");
    assert_eq!(
        audit_kept, N_ALLOW,
        "full decode + filter yields the allowlist"
    );
    assert!(
        strict_s <= audit_s * 3.0,
        "strict RowFilter should not be a gross regression vs full decode \
         (strict={strict_s:.6}s, audit={audit_s:.6}s)"
    );
}

#[test]
fn greedy_and_parallel_produce_identical_clumps() {
    let (temp_dir, dataset_path, variants) = build_clump_fixture();
    let assoc = temp_dir.path().join("assoc.tsv");
    write_assoc(&assoc, &variants);

    let (greedy_dir, greedy_summaries) = run_mode(
        &dataset_path,
        &assoc,
        temp_dir.path().join("greedy"),
        ClumpMode::Greedy,
    );
    let (parallel_dir, _) = run_mode(
        &dataset_path,
        &assoc,
        temp_dir.path().join("parallel"),
        ClumpMode::Parallel,
    );

    for fname in [
        "all_samples__pheno.clumped",
        "all_samples__pheno.clumps.tsv",
    ] {
        let g = std::fs::read_to_string(greedy_dir.join(fname)).unwrap();
        let p = std::fs::read_to_string(parallel_dir.join(fname)).unwrap();
        assert_eq!(g, p, "greedy vs parallel differ in {fname}");
    }

    // Hand-constructed expectation: leads = {v1, v4, v7}.
    let leads: HashSet<String> =
        lead_ids_from_tsv(&greedy_dir.join("all_samples__pheno.clumps.tsv"))
            .into_iter()
            .collect();
    let expected: HashSet<String> = ["chr21:100000:A:T", "chr21:5000000:A:T", "chr21:8000000:A:T"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    assert_eq!(leads, expected, "unexpected lead set");

    // Summary counters: 3 clumps, 3 members (v2, v3, v5), nothing unassigned,
    // working set of 6 (v6 with p>p2 is never loaded).
    let summary = &greedy_summaries[0];
    assert_eq!(summary.num_clumps, 3);
    assert_eq!(summary.num_members, 3);
    assert_eq!(summary.num_unassigned, 0);
    assert_eq!(summary.working_set_variants, 6);

    // The recorded parquet path is relative (flat layout) and points at the
    // file this unit actually wrote, so a reader can load back exactly this run.
    let clumped = std::fs::read_to_string(greedy_dir.join("all_samples__pheno.clumped")).unwrap();
    let mut total_members = 0usize;
    for row in clumped.lines().skip(1).filter(|line| !line.is_empty()) {
        let fields: Vec<&str> = row.split('\t').collect();
        assert_eq!(fields.len(), 12, "{row}");
        // TOTAL is this lead's assigned-member count. SP2 is `variant_id(1)`:
        // the `(1)` is the file number, not an r².
        let total: usize = fields[5].parse().unwrap();
        let sp2 = fields[11];
        let listed = if sp2 == "NONE" {
            0
        } else {
            sp2.split(',').count()
        };
        assert_eq!(total, listed, "TOTAL must equal the SP2 list: {row}");
        assert!(
            sp2 == "NONE" || (sp2.contains("(1)") && !sp2.contains("(0.")),
            "SP2 must be id(1), not id(r2): {row}"
        );
        total_members += total;
    }
    assert_eq!(total_members, 3, "{clumped}");

    assert_eq!(summary.parquet_path, "all_samples__pheno.clumps.parquet");
    assert!(
        greedy_dir.join(&summary.parquet_path).is_file(),
        "recorded parquet_path must resolve under the output dir"
    );
}

#[test]
fn lead_set_matches_plink2_clump() {
    let Some(plink2) = which("plink2") else {
        eprintln!("lead_set_matches_plink2_clump: `plink2` not on PATH — skipping comparison.");
        return;
    };

    let (temp_dir, dataset_path, variants) = build_clump_fixture();
    let assoc = temp_dir.path().join("assoc.tsv");
    write_assoc(&assoc, &variants);

    // empiroar leads.
    let (emp_dir, _) = run_mode(
        &dataset_path,
        &assoc,
        temp_dir.path().join("emp"),
        ClumpMode::Parallel,
    );
    let emp_leads: HashSet<String> =
        lead_ids_from_tsv(&emp_dir.join("all_samples__pheno.clumps.tsv"))
            .into_iter()
            .collect();

    // Export to PLINK bed/bim/fam and run plink2 --clump.
    let plink_prefix = temp_dir.path().join("exported");
    PlinkExporter::new(PlinkExportConfig {
        input_path: dataset_path.to_str().unwrap().to_string(),
        output_prefix: plink_prefix.to_str().unwrap().to_string(),
        num_threads: 1,
        variant_list_file: None,
        min_mac: None,
        max_mac: None,
        min_maf: None,
        max_maf: None,
        max_missingness: None,
        min_hwe_pvalue: None,
        filter_sample_set_file: None,
        chromosomes: None,
    })
    .execute()
    .expect("PLINK export");

    let out_prefix = temp_dir.path().join("plink_clump");
    let status = std::process::Command::new(&plink2)
        .args(["--bfile", plink_prefix.to_str().unwrap()])
        .args(["--clump", assoc.to_str().unwrap()])
        .arg("--clump-unphased")
        .args(["--clump-p1", "1e-4"])
        .args(["--clump-p2", "1e-2"])
        .args(["--r2", "0.5"])
        .args(["--clump-kb", "250"])
        .args(["--clump-field", "P"])
        .args(["--clump-id-field", "SNP"])
        .args(["--out", out_prefix.to_str().unwrap()])
        .status()
        .expect("spawn plink2");
    assert!(status.success(), "plink2 --clump failed");

    let plink_leads = parse_plink2_clump_leads(&out_prefix);
    assert_eq!(
        emp_leads, plink_leads,
        "empiroar lead set must equal plink2 --clump lead set"
    );
}

/// Parse the lead (index) variant ids from a `plink2 --clump` output. plink2
/// writes `<out>.clumps`; the lead id is in the `ID` column (header detected
/// dynamically to tolerate column-order changes across plink2 versions).
fn parse_plink2_clump_leads(out_prefix: &Path) -> HashSet<String> {
    let path = PathBuf::from(format!("{}.clumps", out_prefix.to_str().unwrap()));
    let content =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut lines = content.lines();
    let header = lines.next().expect("plink2 .clumps header");
    let cols: Vec<&str> = header.split_whitespace().collect();
    let id_col = cols
        .iter()
        .position(|c| *c == "ID" || *c == "SNP")
        .expect("plink2 .clumps has an ID/SNP column");
    lines
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| l.split_whitespace().nth(id_col).map(|s| s.to_string()))
        .collect()
}

fn which(bin: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for p in std::env::split_paths(&path_var) {
        let candidate = p.join(bin);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}
