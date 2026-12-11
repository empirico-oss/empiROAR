// ---- GwasParquetPValueSource ----------------------------------------
//
// `ParquetPValueSource` is the production parquet p-value source:
// it walks an empiroar GWAS-results parquet tree, filters rows to
// `p <= clump_p2`, and groups them into `(sample_set, phenotype)` units.
// These tests write minimal GWAS-results parquet files in both shapes the
// reader must handle: the legacy body-column fixture (canonical
// `sample_set_id / phenotype_id / chrom / variant_id / position / p_value`
// in-file columns) and the physical Hive layout the current GWAS writer
// emits (all three partition columns only as `…=` path segments), and
// assert the load/filter/grouping/allowlist behaviour.

struct GwasRow {
    sample_set_id: &'static str,
    phenotype_id: &'static str,
    chrom: &'static str,
    variant_id: &'static str,
    position: u32,
    p_value: f64,
}

/// Write one GWAS-results parquet file with the canonical columns.
fn write_gwas_parquet(path: &Path, rows: &[GwasRow]) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("sample_set_id", DataType::Utf8, false),
        Field::new("phenotype_id", DataType::Utf8, false),
        Field::new("chrom", DataType::Utf8, false),
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("p_value", DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(
                rows.iter().map(|r| r.sample_set_id).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter().map(|r| r.phenotype_id).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter().map(|r| r.chrom).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter().map(|r| r.variant_id).collect::<Vec<_>>(),
            )),
            Arc::new(UInt32Array::from(
                rows.iter().map(|r| r.position).collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                rows.iter().map(|r| r.p_value).collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();
    let file = std::fs::File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
}

/// Write one GWAS-results leaf in the physical layout the current GWAS
/// writer produces. This minimal fixture includes the physical
/// columns needed by clumping: `genetic_entity_id` (Utf8, non-null),
/// `position` (UInt32, non-null) and `p_value` (Float64, nullable), with `sample_set_id` /
/// `phenotype_id` / `chrom` carried by the Hive path alone.
fn write_gwas_physical_parquet(
    root: &Path,
    sample_set_id: &str,
    phenotype_id: &str,
    chrom: &str,
    rows: &[(&str, u32, f64)],
) {
    let dir = root
        .join(format!("sample_set_id={sample_set_id}"))
        .join(format!("phenotype_id={phenotype_id}"))
        .join(format!("chrom={chrom}"));
    std::fs::create_dir_all(&dir).unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("p_value", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(
                rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            )),
            Arc::new(UInt32Array::from(
                rows.iter().map(|r| r.1).collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                rows.iter().map(|r| r.2).collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();
    let file = std::fs::File::create(dir.join("data.parquet")).unwrap();
    let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
}

/// The physical-layout tree shared by the `gwas_parquet_source_*physical*`
/// tests: two units, three leaves across two chromosomes, one above-p2 row.
fn write_physical_gwas_tree(root: &Path) {
    write_gwas_physical_parquet(
        root,
        "ssA",
        "phenoX",
        "chr1",
        &[
            ("chr1:100:A:T", 100, 1e-6),
            ("chr1:300:A:T", 300, 0.9), // above p2, dropped
        ],
    );
    write_gwas_physical_parquet(root, "ssA", "phenoX", "chr2", &[("chr2:50:C:G", 50, 1e-4)]);
    write_gwas_physical_parquet(
        root,
        "ssB",
        "phenoY",
        "chr1",
        &[("chr1:200:A:T", 200, 5e-3)],
    );
}

fn sorted_ids(input: &empiroar_ld::ld_clump::ClumpInput) -> Vec<String> {
    let mut v: Vec<String> = input.records.iter().map(|r| r.variant_id.clone()).collect();
    v.sort();
    v
}

/// Column mapping for the empiroar GWAS-results schema written by
/// [`write_gwas_parquet`]: id / p / chrom / position by their canonical names,
/// grouping by the in-file `sample_set_id` / `phenotype_id` columns.
fn gwas_columns() -> ParquetColumns {
    ParquetColumns {
        variant_id_field: Some("genetic_entity_id".to_string()),
        p_field: "p_value".to_string(),
        chrom_field: "chrom".to_string(),
        pos_field: "position".to_string(),
        phenotype_field: Some("phenotype_id".to_string()),
        sample_set_field: Some("sample_set_id".to_string()),
        ..Default::default()
    }
}

/// Build a [`ParquetPValueSource`] over the GWAS-schema fixture, with optional
/// phenotype / sample-set allowlists.
fn gwas_source(
    root: &Path,
    p2: f64,
    phenotype_filter: Option<Vec<String>>,
    sample_set_filter: Option<Vec<String>>,
) -> Result<ParquetPValueSource, Box<dyn std::error::Error>> {
    ParquetPValueSource::new(
        root.to_str().unwrap(),
        p2,
        gwas_columns(),
        "default_ss".to_string(),
        "default_pheno".to_string(),
        phenotype_filter,
        sample_set_filter,
        None,
    )
}

#[test]
fn gwas_parquet_source_filters_p2_and_groups_by_unit() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("data.parquet");
    write_gwas_parquet(
        &file,
        &[
            // ssA/phenoX: two below p2, one above (dropped).
            GwasRow {
                sample_set_id: "ssA",
                phenotype_id: "phenoX",
                chrom: "chr1",
                variant_id: "chr1:100:A:T",
                position: 100,
                p_value: 1e-6,
            },
            GwasRow {
                sample_set_id: "ssA",
                phenotype_id: "phenoX",
                chrom: "chr1",
                variant_id: "chr1:200:A:T",
                position: 200,
                p_value: 5e-3,
            },
            GwasRow {
                sample_set_id: "ssA",
                phenotype_id: "phenoX",
                chrom: "chr1",
                variant_id: "chr1:300:A:T",
                position: 300,
                p_value: 0.9,
            },
            // ssB/phenoY: one below p2.
            GwasRow {
                sample_set_id: "ssB",
                phenotype_id: "phenoY",
                chrom: "chr2",
                variant_id: "chr2:50:C:G",
                position: 50,
                p_value: 1e-4,
            },
        ],
    );

    // p2 = 1e-2 -> the p=0.9 row is dropped; two units emitted.
    let source = gwas_source(dir.path(), 1e-2, None, None).expect("source");
    let mut units = load_all_units(&source).expect("load should succeed");
    units.sort_by(|a, b| {
        (a.sample_set_id.clone(), a.phenotype_id.clone())
            .cmp(&(b.sample_set_id.clone(), b.phenotype_id.clone()))
    });

    assert_eq!(units.len(), 2, "one unit per (sample_set, phenotype)");
    assert_eq!(units[0].sample_set_id, "ssA");
    assert_eq!(units[0].phenotype_id, "phenoX");
    assert_eq!(sorted_ids(&units[0]), vec!["chr1:100:A:T", "chr1:200:A:T"]);
    assert_eq!(units[1].sample_set_id, "ssB");
    assert_eq!(sorted_ids(&units[1]), vec!["chr2:50:C:G"]);
}

#[test]
fn gwas_parquet_source_phenotype_filter_restricts_units() {
    let dir = tempfile::tempdir().unwrap();
    write_gwas_parquet(
        &dir.path().join("data.parquet"),
        &[
            GwasRow {
                sample_set_id: "ssA",
                phenotype_id: "keep",
                chrom: "chr1",
                variant_id: "chr1:100:A:T",
                position: 100,
                p_value: 1e-6,
            },
            GwasRow {
                sample_set_id: "ssA",
                phenotype_id: "drop",
                chrom: "chr1",
                variant_id: "chr1:200:A:T",
                position: 200,
                p_value: 1e-6,
            },
        ],
    );

    let source =
        gwas_source(dir.path(), 1e-2, Some(vec!["keep".to_string()]), None).expect("source");
    let units = load_all_units(&source).unwrap();
    assert_eq!(units.len(), 1);
    assert_eq!(units[0].phenotype_id, "keep");
    assert_eq!(sorted_ids(&units[0]), vec!["chr1:100:A:T"]);
}

#[test]
fn gwas_parquet_source_sample_set_filter_restricts_units() {
    let dir = tempfile::tempdir().unwrap();
    write_gwas_parquet(
        &dir.path().join("data.parquet"),
        &[
            GwasRow {
                sample_set_id: "keep",
                phenotype_id: "p",
                chrom: "chr1",
                variant_id: "chr1:100:A:T",
                position: 100,
                p_value: 1e-6,
            },
            GwasRow {
                sample_set_id: "drop",
                phenotype_id: "p",
                chrom: "chr1",
                variant_id: "chr1:200:A:T",
                position: 200,
                p_value: 1e-6,
            },
        ],
    );

    let source =
        gwas_source(dir.path(), 1e-2, None, Some(vec!["keep".to_string()])).expect("source");
    let units = load_all_units(&source).unwrap();
    assert_eq!(units.len(), 1);
    assert_eq!(units[0].sample_set_id, "keep");
}

#[test]
fn gwas_parquet_source_path_partition_pruning_skips_excluded_dirs() {
    // Hive-style partition dirs: the phenotype_id=... path token lets the
    // source skip a whole file before opening it. The kept file's rows must
    // still load; the pruned file's rows must not appear.
    let dir = tempfile::tempdir().unwrap();
    let keep_dir = dir.path().join("phenotype_id=keep");
    let drop_dir = dir.path().join("phenotype_id=drop");
    std::fs::create_dir_all(&keep_dir).unwrap();
    std::fs::create_dir_all(&drop_dir).unwrap();
    write_gwas_parquet(
        &keep_dir.join("data.parquet"),
        &[GwasRow {
            sample_set_id: "ssA",
            phenotype_id: "keep",
            chrom: "chr1",
            variant_id: "chr1:100:A:T",
            position: 100,
            p_value: 1e-6,
        }],
    );
    write_gwas_parquet(
        &drop_dir.join("data.parquet"),
        &[GwasRow {
            sample_set_id: "ssA",
            phenotype_id: "drop",
            chrom: "chr1",
            variant_id: "chr1:200:A:T",
            position: 200,
            p_value: 1e-6,
        }],
    );

    let source =
        gwas_source(dir.path(), 1e-2, Some(vec!["keep".to_string()]), None).expect("source");
    let units = load_all_units(&source).unwrap();
    assert_eq!(units.len(), 1);
    assert_eq!(units[0].phenotype_id, "keep");
}

#[test]
fn gwas_parquet_source_missing_root_errors() {
    // Discovery over a nonexistent root finds no partitions, which is an error.
    let source = gwas_source(Path::new("/nonexistent/gwas/results"), 1e-2, None, None);
    assert!(source.is_err(), "a nonexistent root must error");
}

#[test]
fn gwas_parquet_source_malformed_file_is_a_hard_error_naming_the_column() {
    // A file missing a required column is a hard error that names the column,
    // rather than a silent skip: the shared sumstats reader treats schema drift
    // as a configuration mistake to surface, not attrition to hide.
    let dir = tempfile::tempdir().unwrap();
    write_gwas_parquet(
        &dir.path().join("good.parquet"),
        &[GwasRow {
            sample_set_id: "ssA",
            phenotype_id: "p",
            chrom: "chr1",
            variant_id: "chr1:100:A:T",
            position: 100,
            p_value: 1e-6,
        }],
    );
    // A parquet with the wrong schema (no p_value etc.).
    let bad_schema = Arc::new(Schema::new(vec![Field::new("junk", DataType::Utf8, false)]));
    let bad_batch = RecordBatch::try_new(
        bad_schema.clone(),
        vec![Arc::new(StringArray::from(vec!["x"]))],
    )
    .unwrap();
    let bad_file = std::fs::File::create(dir.path().join("bad.parquet")).unwrap();
    let mut w = ArrowWriter::try_new(bad_file, bad_schema, None).unwrap();
    w.write(&bad_batch).unwrap();
    w.finish().unwrap();

    let source = gwas_source(dir.path(), 1e-2, None, None).expect("source");
    let err = load_all_units(&source).expect_err("missing required column must error");
    let message = err.to_string();
    assert!(
        message.contains("p_value") || message.contains("genetic_entity_id"),
        "error should name a missing required column: {message}"
    );
    assert!(
        message.contains("--output-schema"),
        "error should point at --output-schema: {message}"
    );
}

#[test]
fn gwas_parquet_source_reads_physical_hive_layout() {
    // The tree the current GWAS writer emits (`chrom` only in the
    // `chrom=` path segment, `sample_set_id`/`phenotype_id` likewise) must
    // load through the same mapping the CLI's `--gwas-results` uses.
    let dir = tempfile::tempdir().unwrap();
    write_physical_gwas_tree(dir.path());

    let source = gwas_source(dir.path(), 1e-2, None, None).expect("source");
    let mut units = load_all_units(&source).expect("physical Hive layout must load");
    units.sort_by(|a, b| {
        (a.sample_set_id.clone(), a.phenotype_id.clone())
            .cmp(&(b.sample_set_id.clone(), b.phenotype_id.clone()))
    });

    assert_eq!(units.len(), 2, "one unit per (sample_set, phenotype)");
    assert_eq!(units[0].sample_set_id, "ssA");
    assert_eq!(units[0].phenotype_id, "phenoX");
    assert_eq!(sorted_ids(&units[0]), vec!["chr1:100:A:T", "chr2:50:C:G"]);
    assert_eq!(units[1].sample_set_id, "ssB");
    assert_eq!(units[1].phenotype_id, "phenoY");
    assert_eq!(sorted_ids(&units[1]), vec!["chr1:200:A:T"]);
    // Each record's chromosome is the prefix of its id, proving it came from
    // the `chrom=` path segment rather than a body column (there is none).
    for unit in &units {
        for r in &unit.records {
            let prefix = r.variant_id.split(':').next().unwrap();
            assert_eq!(r.chrom, prefix, "chrom must come from the path segment");
        }
    }
}

#[test]
fn gwas_parquet_source_physical_layout_prunes_by_target_chromosome() {
    // Target chromosomes restrict the load: discovery plans units from the
    // path labels (both units), but the `chrom=chr1` leaves are pruned by
    // their path segment before being opened, so ssB/phenoY — whose only
    // leaf is chr1 — loads empty and ssA/phenoX loads only its chr2 record.
    let dir = tempfile::tempdir().unwrap();
    write_physical_gwas_tree(dir.path());

    let source = ParquetPValueSource::new(
        dir.path().to_str().unwrap(),
        1e-2,
        gwas_columns(),
        "default_ss".to_string(),
        "default_pheno".to_string(),
        None,
        None,
        Some(vec!["chr2".to_string()]),
    )
    .expect("source");
    let mut units = load_all_units(&source).unwrap();
    units.sort_by(|a, b| {
        (a.sample_set_id.clone(), a.phenotype_id.clone())
            .cmp(&(b.sample_set_id.clone(), b.phenotype_id.clone()))
    });

    assert_eq!(units.len(), 2);
    assert_eq!(units[0].sample_set_id, "ssA");
    assert_eq!(units[0].phenotype_id, "phenoX");
    assert_eq!(sorted_ids(&units[0]), vec!["chr2:50:C:G"]);
    assert_eq!(units[1].sample_set_id, "ssB");
    assert_eq!(units[1].phenotype_id, "phenoY");
    // The chr1 leaf was pruned: this unit carries no records at all.
    assert!(units[1].records.is_empty());
}

/// Minimal `GenotypeRepository` that only reports its entity type. The
/// positional guard in `run_ld_clump` runs before any decode/plan work, so a
/// `GeneBurden` repo must be rejected up front and every other method is
/// unreachable.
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
fn run_ld_clump_rejects_gene_burden_repo() {
    // ld-clump is positional; a GeneBurden dataset must be refused before any
    // block planning or output directory creation.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_clump_burden")
        .tempdir()
        .unwrap();
    let assoc = temp_dir.path().join("assoc.tsv");
    write_assoc(&assoc, &[]);
    let output_dir = temp_dir.path().join("clump_out");

    let source = DelimitedTextPValueSource::new(
        &assoc,
        1e-2,
        "all_samples".to_string(),
        "pheno".to_string(),
        TextColumns::default(),
    );
    let config = base_config(temp_dir.path(), output_dir.clone(), ClumpMode::default());

    let repo = EntityTypeOnlyRepo(GeneticEntityType::GeneBurden);
    let err = run_ld_clump(&repo, 100, &source, &config)
        .expect_err("ld-clump must reject a non-positional (gene-burden) repo");
    assert!(
        err.to_string().contains("positional"),
        "error should explain the non-positional entity type: {err}"
    );
    assert!(
        !output_dir.exists(),
        "no output directory should be created before the guard"
    );
}
