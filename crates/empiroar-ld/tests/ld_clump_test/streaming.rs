// ---- genome-wide / phenome-wide streaming + layouts ------------------
//
// End-to-end coverage of the mega-run path: a Hive-partitioned association
// parquet (phenotype_id=/chrom=) over the shared genotype fixture, run through
// `run_ld_clump` for both output layouts, validating multi-phenotype grouping,
// the flat-vs-hive equivalence of the clumps, compose-id, and coverage counts.

/// A partitioned parquet with two phenotypes sharing the genotype fixture's
/// ids, clumped through both layouts, must produce the same per-phenotype lead
/// sets and carry the effect size and coverage counts.
#[test]
fn phenome_wide_partitioned_parquet_streams_and_writes_both_layouts() {
    let (temp_dir, dataset_path, _variants) = build_clump_fixture();
    let assoc_root = temp_dir.path().join("assoc_parquet");

    // phenoA: the canonical fixture significances (leads v1, v4, v7).
    write_partitioned_assoc(
        &assoc_root,
        "phenoA",
        "chr21",
        &[
            ("chr21:100000:A:T", 100_000, 1e-9, 0.7),
            ("chr21:100100:A:T", 100_100, 1e-5, 0.3),
            ("chr21:100200:A:T", 100_200, 2e-3, 0.1),
            ("chr21:5000000:A:T", 5_000_000, 1e-8, -0.5),
            ("chr21:5000100:A:T", 5_000_100, 5e-4, -0.2),
            ("chr21:100300:A:T", 100_300, 0.5, 0.0), // p > p2, dropped
            ("chr21:8000000:A:T", 8_000_000, 1e-7, 0.9),
        ],
    );
    // phenoB: only the isolated variant is significant -> one clump, lead v7.
    write_partitioned_assoc(
        &assoc_root,
        "phenoB",
        "chr21",
        &[
            ("chr21:8000000:A:T", 8_000_000, 1e-6, 0.4),
            ("chr21:100000:A:T", 100_000, 0.4, 0.0), // dropped
        ],
    );

    let columns = ParquetColumns {
        variant_id_field: Some("snp".to_string()),
        p_field: "pval".to_string(),
        chrom_field: "contig".to_string(),
        pos_field: "bp".to_string(),
        effect_size_field: Some("beta".to_string()),
        phenotype_field: Some("phenotype_id".to_string()),
        ..Default::default()
    };
    let make_source = || {
        ParquetPValueSource::new(
            assoc_root.to_str().unwrap(),
            1e-2,
            columns.clone(),
            "all_samples".to_string(),
            "default_pheno".to_string(),
            None,
            None,
            None,
        )
        .expect("source")
    };

    let repo = ParquetGenotypeRepository::new(&dataset_path).unwrap();
    let total = repo.metadata.total_sample_count as u32;

    // Flat layout.
    let flat_out = temp_dir.path().join("flat");
    let flat_summaries = run_ld_clump(
        &repo,
        total,
        &make_source(),
        &phenome_config(&dataset_path, flat_out.clone(), ClumpOutputLayout::Flat),
    )
    .expect("flat run");

    // Hive layout.
    let hive_out = temp_dir.path().join("hive");
    let hive_summaries = run_ld_clump(
        &repo,
        total,
        &make_source(),
        &phenome_config(&dataset_path, hive_out.clone(), ClumpOutputLayout::Hive),
    )
    .expect("hive run");

    // A second hive run under append-skip-existing leaves the finished unit
    // and records no written path for it.
    let mut skip_config = phenome_config(&dataset_path, hive_out.clone(), ClumpOutputLayout::Hive);
    skip_config.write_mode = empiroar_storage::WriteMode::AppendSkipExisting;
    let skipped = run_ld_clump(&repo, total, &make_source(), &skip_config).expect("skip run");
    assert!(
        skipped.iter().all(|unit| unit.parquet_path.is_empty()),
        "a skipped unit must not report a written parquet path: {skipped:?}"
    );
    assert_eq!(skipped.skipped_units, skipped.len());
    assert!(hive_partition_bytes_unchanged(&hive_out));

    // Flat units share one directory. error-if-exists refuses only the
    // phenotype whose own unnumbered parquet is already there.
    assert!(flat_out
        .join("all_samples__phenoA.clumps.parquet")
        .is_file());
    assert!(flat_out
        .join("all_samples__phenoB.clumps.parquet")
        .is_file());

    assert_eq!(flat_summaries.len(), 2, "one unit per phenotype");
    assert_eq!(hive_summaries.len(), 2);

    // phenoA flat lead set.
    let phenoa_leads: HashSet<String> =
        lead_ids_from_tsv(&flat_out.join("all_samples__phenoA.clumps.tsv"))
            .into_iter()
            .collect();
    let expected_a: HashSet<String> =
        ["chr21:100000:A:T", "chr21:5000000:A:T", "chr21:8000000:A:T"]
            .iter()
            .map(|s| s.to_string())
            .collect();
    assert_eq!(phenoa_leads, expected_a, "phenoA lead set");

    // phenoB flat lead set: only v7.
    let phenob_leads: HashSet<String> =
        lead_ids_from_tsv(&flat_out.join("all_samples__phenoB.clumps.tsv"))
            .into_iter()
            .collect();
    assert_eq!(
        phenob_leads,
        ["chr21:8000000:A:T"]
            .iter()
            .map(|s| s.to_string())
            .collect()
    );

    // Effect size carried through to the flat tsv lead rows: v7's beta 0.9
    // renders as `9.000000e-1` in the `lead_effect_size` column.
    let tsv = std::fs::read_to_string(flat_out.join("all_samples__phenoA.clumps.tsv")).unwrap();
    let v7_line = tsv
        .lines()
        .find(|l| l.starts_with("chr21\tchr21:8000000:A:T"))
        .expect("phenoA lead v7 row");
    assert!(
        v7_line.contains("9.000000e-1"),
        "phenoA lead v7 effect size 0.9 must appear in the tsv row: {v7_line}"
    );

    // Hive layout wrote per-partition parquet. Counters live on the returned
    // summaries.
    let hive_partition = hive_out
        .join("sample_set_id=all_samples")
        .join("phenotype_id=phenoA");
    assert!(
        hive_partition.join("clumps.parquet").exists(),
        "hive clumps.parquet must exist under the partition"
    );

    // Each summary records its own parquet path, relative to the output dir and
    // resolving to the file it wrote, for the layout it ran under. This is what
    // lets a reader load back exactly one run's units from a shared directory.
    for s in flat_summaries.iter() {
        assert_eq!(
            s.parquet_path,
            format!("all_samples__{}.clumps.parquet", s.phenotype_id)
        );
        assert!(flat_out.join(&s.parquet_path).is_file());
    }
    for s in hive_summaries.iter() {
        assert_eq!(
            s.parquet_path,
            format!(
                "sample_set_id=all_samples/phenotype_id={}/clumps.parquet",
                s.phenotype_id
            )
        );
        assert!(hive_out.join(&s.parquet_path).is_file());
    }

    // Coverage counts: phenoA has 6 significant records (v6 dropped by p2), all
    // 6 present in the panel.
    let summary_a = flat_summaries
        .iter()
        .find(|s| s.phenotype_id == "phenoA")
        .unwrap();
    assert_eq!(summary_a.significant_records, 6);
    assert_eq!(summary_a.panel_matched_variants, 6);
    assert_eq!(summary_a.working_set_variants, 6);
}

/// `append-skip-existing` keys off the unnumbered parquet. A leftover
/// `clumps.part-0.parquet` — the numbered layout only a legacy `append-naive`
/// run wrote — is not the unit, so the run writes `clumps.parquet`.
#[test]
fn hive_skip_writes_unnumbered_parquet_when_only_a_part_exists() {
    let (temp_dir, dataset_path, _variants) = build_clump_fixture();
    let assoc_root = temp_dir.path().join("assoc_parquet");
    write_partitioned_assoc(
        &assoc_root,
        "phenoA",
        "chr21",
        &[("chr21:8000000:A:T", 8_000_000, 1e-7, 0.9)],
    );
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
    let hive_out = temp_dir.path().join("hive");
    let mut config = phenome_config(&dataset_path, hive_out.clone(), ClumpOutputLayout::Hive);
    run_ld_clump(&repo, total, &source, &config).expect("unnumbered seed");
    // Seed the numbered part directly: no surviving mode writes one, so the
    // leftover shape exists only as legacy `append-naive` output.
    let partition = phenoa_partition(&hive_out);
    std::fs::write(partition.join("clumps.part-0.parquet"), b"legacy part").unwrap();
    std::fs::remove_file(partition.join("clumps.parquet")).expect("drop unnumbered parquet");
    assert!(partition.join("clumps.part-0.parquet").is_file());

    config.write_mode = empiroar_storage::WriteMode::AppendSkipExisting;
    let skipped = run_ld_clump(&repo, total, &source, &config).expect("skip against a part file");
    assert_eq!(skipped.skipped_units, 0);
    let unit = skipped
        .iter()
        .find(|unit| unit.phenotype_id == "phenoA")
        .expect("phenoA");
    assert_eq!(
        unit.parquet_path,
        "sample_set_id=all_samples/phenotype_id=phenoA/clumps.parquet"
    );
    assert!(!unit.parquet_path.is_empty());
    assert!(partition.join("clumps.parquet").is_file());
}

/// Overwrite removes this stem's numbered companions — the `.part-<n>` files
/// only a legacy `append-naive` run wrote — then writes the unnumbered trio.
/// It does not `remove_dir_all` a shared partition directory.
#[test]
fn hive_overwrite_removes_legacy_part_companions() {
    let (temp_dir, dataset_path, _variants) = build_clump_fixture();
    let assoc_root = temp_dir.path().join("assoc_parquet");
    write_partitioned_assoc(
        &assoc_root,
        "phenoA",
        "chr21",
        &[("chr21:8000000:A:T", 8_000_000, 1e-7, 0.9)],
    );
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
    let hive_out = temp_dir.path().join("hive");
    let mut config = phenome_config(&dataset_path, hive_out.clone(), ClumpOutputLayout::Hive);
    run_ld_clump(&repo, total, &source, &config).expect("unnumbered seed");
    // Seed the numbered trio directly: no surviving mode writes it, so the
    // shape exists on disk only as legacy `append-naive` output.
    let partition = phenoa_partition(&hive_out);
    std::fs::write(partition.join("clumps.part-0.parquet"), b"legacy parquet").unwrap();
    std::fs::write(partition.join("clumps.part-0.tsv"), b"legacy tsv").unwrap();
    std::fs::write(partition.join("clumps.part-0.clumped"), b"legacy clumped").unwrap();

    let foreign = partition.join("notes.txt");
    std::fs::write(&foreign, b"keep").unwrap();
    assert!(partition.join("clumps.part-0.parquet").is_file());

    config.write_mode = empiroar_storage::WriteMode::Overwrite;
    let overwritten = run_ld_clump(&repo, total, &source, &config).expect("overwrite");
    let unit = overwritten
        .iter()
        .find(|unit| unit.phenotype_id == "phenoA")
        .expect("phenoA");
    assert_eq!(
        unit.parquet_path,
        "sample_set_id=all_samples/phenotype_id=phenoA/clumps.parquet"
    );
    assert!(partition.join("clumps.parquet").is_file());
    assert!(partition.join("clumps.tsv").is_file());
    assert!(partition.join("clumps.clumped").is_file());
    assert!(!partition.join("clumps.part-0.parquet").exists());
    assert!(!partition.join("clumps.part-0.tsv").exists());
    assert!(!partition.join("clumps.part-0.clumped").exists());
    assert_eq!(std::fs::read(&foreign).unwrap(), b"keep");
}

/// `error-if-exists` refuses the unnumbered parquet and does not rewrite it.
#[test]
fn hive_error_if_exists_leaves_unnumbered_parquet_unchanged() {
    let (temp_dir, dataset_path, _variants) = build_clump_fixture();
    let assoc_root = temp_dir.path().join("assoc_parquet");
    write_partitioned_assoc(
        &assoc_root,
        "phenoA",
        "chr21",
        &[("chr21:8000000:A:T", 8_000_000, 1e-7, 0.9)],
    );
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
    let hive_out = temp_dir.path().join("hive");
    let mut config = phenome_config(&dataset_path, hive_out.clone(), ClumpOutputLayout::Hive);
    run_ld_clump(&repo, total, &source, &config).expect("seed");

    let parquet = phenoa_partition(&hive_out).join("clumps.parquet");
    let before = std::fs::read(&parquet).expect("seed parquet");
    config.write_mode = empiroar_storage::WriteMode::ErrorIfExists;
    let err = run_ld_clump(&repo, total, &source, &config).expect_err("existing unit parquet");
    assert!(
        err.to_string().contains("already exists"),
        "error should name the existing unit file: {err}"
    );
    assert_eq!(std::fs::read(&parquet).unwrap(), before);
}

/// The compose-id path (`ref`/`alt` columns, no id column) forms
/// `chrom:pos:ref:alt` matching the panel ids, so clumping finds the same
/// working set as an explicit id column would.
#[test]
fn compose_id_from_ref_alt_matches_panel() {
    let (temp_dir, dataset_path, _variants) = build_clump_fixture();
    let assoc_root = temp_dir.path().join("assoc_refalt");
    let dir = assoc_root.join("phenotype_id=phenoA").join("chrom=chr21");
    std::fs::create_dir_all(&dir).unwrap();

    // ref/alt columns instead of a pre-formed id; positions/alleles chosen to
    // compose the fixture's ids.
    let schema = Arc::new(Schema::new(vec![
        Field::new("contig", DataType::Utf8, false),
        Field::new("bp", DataType::UInt32, false),
        Field::new("ref", DataType::Utf8, false),
        Field::new("alt", DataType::Utf8, false),
        Field::new("pval", DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["chr21", "chr21"])),
            Arc::new(UInt32Array::from(vec![100_000u32, 8_000_000])),
            Arc::new(StringArray::from(vec!["A", "A"])),
            Arc::new(StringArray::from(vec!["T", "T"])),
            Arc::new(Float64Array::from(vec![1e-9f64, 1e-7])),
        ],
    )
    .unwrap();
    let file = std::fs::File::create(dir.join("data.parquet")).unwrap();
    let mut w = ArrowWriter::try_new(file, schema, None).unwrap();
    w.write(&batch).unwrap();
    w.finish().unwrap();

    let columns = ParquetColumns {
        ref_field: Some("ref".to_string()),
        alt_field: Some("alt".to_string()),
        p_field: "pval".to_string(),
        chrom_field: "contig".to_string(),
        pos_field: "bp".to_string(),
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

    let units = load_all_units(&source).expect("load");
    assert_eq!(units.len(), 1);
    let ids = sorted_ids(&units[0]);
    assert_eq!(ids, vec!["chr21:100000:A:T", "chr21:8000000:A:T"]);

    // And it clumps: both are leads (isolated), so 2 clumps.
    let repo = ParquetGenotypeRepository::new(&dataset_path).unwrap();
    let total = repo.metadata.total_sample_count as u32;
    let out = temp_dir.path().join("refalt_out");
    let summaries = run_ld_clump(
        &repo,
        total,
        &source,
        &phenome_config(&dataset_path, out, ClumpOutputLayout::Flat),
    )
    .expect("run");
    assert_eq!(summaries[0].num_clumps, 2);
    assert_eq!(summaries[0].panel_matched_variants, 2);
}

/// Eager-vs-streaming equivalence: the invariant the streaming rework must hold
/// is that every row for a `(sample_set, phenotype, chrom)` partition is
/// presented to the clumper together, no matter how many files it is split
/// across. Writing the identical rows as (a) one file and (b) several files
/// under the same partition must therefore yield byte-identical `.clumps.tsv`
/// output. This guards against a per-file (rather than per-partition) grouping
/// regression.
#[test]
fn single_file_and_multi_file_partition_produce_identical_clumps() {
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

    let run = |assoc_root: &Path, out: PathBuf, dataset_path: &Path| -> String {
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
        run_ld_clump(
            &repo,
            total,
            &source,
            &phenome_config(dataset_path, out.clone(), ClumpOutputLayout::Flat),
        )
        .expect("run");
        std::fs::read_to_string(out.join("all_samples__phenoA.clumps.tsv")).unwrap()
    };

    // (a) one file holding every row.
    let (single_dir, single_dataset, _v1) = build_clump_fixture();
    let single_root = single_dir.path().join("assoc_single");
    write_partitioned_assoc(&single_root, "phenoA", "chr21", &rows);
    let single_tsv = run(
        &single_root,
        single_dir.path().join("single_out"),
        &single_dataset,
    );

    // (b) the same rows split across three files in the same partition.
    let (multi_dir, multi_dataset, _v2) = build_clump_fixture();
    let multi_root = multi_dir.path().join("assoc_multi");
    write_partitioned_assoc_file(
        &multi_root,
        "phenoA",
        "chr21",
        "part-000.parquet",
        &rows[0..3],
    );
    write_partitioned_assoc_file(
        &multi_root,
        "phenoA",
        "chr21",
        "part-001.parquet",
        &rows[3..5],
    );
    write_partitioned_assoc_file(
        &multi_root,
        "phenoA",
        "chr21",
        "part-002.parquet",
        &rows[5..7],
    );
    let multi_tsv = run(
        &multi_root,
        multi_dir.path().join("multi_out"),
        &multi_dataset,
    );

    assert_eq!(
        single_tsv, multi_tsv,
        "a partition split across files must clump identically to one file"
    );
}
