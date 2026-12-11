// ---- ParquetColumnMappedPValueSource --------------------------------
//
// The column-mapped source reads arbitrary parquet with user-supplied
// column names, optionally grouping by in-file phenotype / sample-set
// columns and carrying an effect-size column through to the records.

struct MappedRow {
    rsid: &'static str,
    contig: &'static str,
    bp: u32,
    pval: f64,
    beta: Option<f64>,
    trait_col: Option<&'static str>,
    cohort: Option<&'static str>,
}

/// Write one parquet file with non-canonical column names. Grouping columns
/// (`trait`, `cohort`) and the effect column (`beta`) are included only when
/// at least one row supplies them.
fn write_mapped_parquet(path: &Path, rows: &[MappedRow], with_group: bool, with_effect: bool) {
    let mut fields = vec![
        Field::new("rsid", DataType::Utf8, false),
        Field::new("contig", DataType::Utf8, false),
        Field::new("bp", DataType::UInt32, false),
        Field::new("pval", DataType::Float64, false),
    ];
    if with_effect {
        fields.push(Field::new("beta", DataType::Float64, true));
    }
    if with_group {
        fields.push(Field::new("trait", DataType::Utf8, false));
        fields.push(Field::new("cohort", DataType::Utf8, false));
    }
    let schema = Arc::new(Schema::new(fields));

    let mut columns: Vec<arrow::array::ArrayRef> = vec![
        Arc::new(StringArray::from(
            rows.iter().map(|r| r.rsid).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            rows.iter().map(|r| r.contig).collect::<Vec<_>>(),
        )),
        Arc::new(UInt32Array::from(
            rows.iter().map(|r| r.bp).collect::<Vec<_>>(),
        )),
        Arc::new(Float64Array::from(
            rows.iter().map(|r| r.pval).collect::<Vec<_>>(),
        )),
    ];
    if with_effect {
        columns.push(Arc::new(Float64Array::from(
            rows.iter().map(|r| r.beta).collect::<Vec<_>>(),
        )));
    }
    if with_group {
        columns.push(Arc::new(StringArray::from(
            rows.iter()
                .map(|r| r.trait_col.unwrap())
                .collect::<Vec<_>>(),
        )));
        columns.push(Arc::new(StringArray::from(
            rows.iter().map(|r| r.cohort.unwrap()).collect::<Vec<_>>(),
        )));
    }

    let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
    let file = std::fs::File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
}

fn base_mapped_columns() -> ParquetColumns {
    ParquetColumns {
        variant_id_field: Some("rsid".to_string()),
        p_field: "pval".to_string(),
        chrom_field: "contig".to_string(),
        pos_field: "bp".to_string(),
        ..Default::default()
    }
}

fn mapped_source(
    root: &Path,
    p2: f64,
    columns: ParquetColumns,
    default_sample_set: &str,
    default_phenotype: &str,
) -> Result<ParquetPValueSource, Box<dyn std::error::Error>> {
    ParquetPValueSource::new(
        root.to_str().unwrap(),
        p2,
        columns,
        default_sample_set.to_string(),
        default_phenotype.to_string(),
        None,
        None,
        None,
    )
}

/// `load_unit` for one phenotype must open only that phenotype's partition, not
/// re-scan the whole corpus. Sibling partitions are written as invalid parquet:
/// if `load_unit` ever opens them it errors, so a clean single-phenotype result
/// proves the per-unit path pruning (the fix for the O(units x files) re-scan
/// that OOMed phenome-wide runs).
#[test]
fn load_unit_opens_only_its_phenotype_partition() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();

    // Target phenotype: a valid mapped parquet under its Hive partition.
    let target_leaf = root
        .join("phenotype_field_name=C0003289")
        .join("part.parquet");
    std::fs::create_dir_all(target_leaf.parent().unwrap()).unwrap();
    write_mapped_parquet(
        &target_leaf,
        &[
            MappedRow {
                rsid: "chr1:100:A:T",
                contig: "chr1",
                bp: 100,
                pval: 1e-6,
                beta: None,
                trait_col: None,
                cohort: None,
            },
            MappedRow {
                rsid: "chr1:200:A:T",
                contig: "chr1",
                bp: 200,
                pval: 1e-4,
                beta: None,
                trait_col: None,
                cohort: None,
            },
        ],
        false,
        false,
    );

    // Sibling phenotypes: bytes that are not valid parquet.
    for pheno in ["C3537250", "C3653720"] {
        let leaf = root
            .join(format!("phenotype_field_name={pheno}"))
            .join("part.parquet");
        std::fs::create_dir_all(leaf.parent().unwrap()).unwrap();
        std::fs::write(&leaf, b"not a parquet file").unwrap();
    }

    let columns = ParquetColumns {
        phenotype_field: Some("phenotype_field_name".to_string()),
        ..base_mapped_columns()
    };
    let source = mapped_source(root, 1e-3, columns, "all_samples", "default_pheno")
        .expect("discovery must succeed");

    // Discovery enumerates all three partitions (a cheap listing, no reads).
    let keys = source.discover_units().expect("discover units");
    let phenotypes: HashSet<&str> = keys.iter().map(|k| k.phenotype_id.as_str()).collect();
    assert!(phenotypes.contains("C0003289"));
    assert!(phenotypes.contains("C3537250"));
    assert!(phenotypes.contains("C3653720"));

    // Loading the target opens only its partition; the poisoned siblings are
    // never read, so this succeeds and returns exactly the target's rows.
    let target_key = keys
        .iter()
        .find(|k| k.phenotype_id == "C0003289")
        .expect("target unit discovered")
        .clone();
    let unit = source
        .load_unit(&target_key)
        .expect("load_unit must not open sibling partitions");
    assert_eq!(unit.phenotype_id, "C0003289");
    let mut ids: Vec<&str> = unit.records.iter().map(|r| r.variant_id.as_str()).collect();
    ids.sort();
    assert_eq!(ids, vec!["chr1:100:A:T", "chr1:200:A:T"]);
}

#[test]
fn mapped_parquet_source_uses_default_labels_when_ungrouped() {
    let dir = tempfile::tempdir().unwrap();
    write_mapped_parquet(
        &dir.path().join("data.parquet"),
        &[
            MappedRow {
                rsid: "chr1:100:A:T",
                contig: "chr1",
                bp: 100,
                pval: 1e-6,
                beta: None,
                trait_col: None,
                cohort: None,
            },
            // Above p2: dropped.
            MappedRow {
                rsid: "chr1:200:A:T",
                contig: "chr1",
                bp: 200,
                pval: 0.9,
                beta: None,
                trait_col: None,
                cohort: None,
            },
        ],
        false,
        false,
    );

    let source =
        mapped_source(dir.path(), 1e-2, base_mapped_columns(), "EUR", "height").expect("source");
    let units = load_all_units(&source).expect("load should succeed");
    assert_eq!(units.len(), 1, "one unit under the fixed labels");
    assert_eq!(units[0].sample_set_id, "EUR");
    assert_eq!(units[0].phenotype_id, "height");
    assert_eq!(sorted_ids(&units[0]), vec!["chr1:100:A:T"]);
    assert!(units[0].records.iter().all(|r| r.effect_size.is_none()));
}

#[test]
fn mapped_parquet_source_groups_by_columns_and_carries_effect() {
    let dir = tempfile::tempdir().unwrap();
    write_mapped_parquet(
        &dir.path().join("data.parquet"),
        &[
            MappedRow {
                rsid: "chr1:100:A:T",
                contig: "1", // non-canonical chrom, must canonicalize to chr1
                bp: 100,
                pval: 1e-6,
                beta: Some(0.42),
                trait_col: Some("height"),
                cohort: Some("EUR"),
            },
            MappedRow {
                rsid: "chr2:50:C:G",
                contig: "2",
                bp: 50,
                pval: 1e-4,
                beta: Some(-0.15),
                trait_col: Some("bmi"),
                cohort: Some("EUR"),
            },
        ],
        true,
        true,
    );

    let columns = ParquetColumns {
        effect_size_field: Some("beta".to_string()),
        phenotype_field: Some("trait".to_string()),
        sample_set_field: Some("cohort".to_string()),
        ..base_mapped_columns()
    };
    let source = mapped_source(dir.path(), 1e-2, columns, "unused", "unused").expect("source");
    let mut units = load_all_units(&source).expect("load should succeed");
    units.sort_by(|a, b| {
        (a.sample_set_id.clone(), a.phenotype_id.clone())
            .cmp(&(b.sample_set_id.clone(), b.phenotype_id.clone()))
    });

    assert_eq!(units.len(), 2, "one unit per (cohort, trait)");
    // EUR/bmi
    assert_eq!(units[0].sample_set_id, "EUR");
    assert_eq!(units[0].phenotype_id, "bmi");
    assert_eq!(units[0].records[0].variant_id, "chr2:50:C:G");
    assert_eq!(units[0].records[0].chrom, "chr2", "chrom canonicalized");
    assert_eq!(units[0].records[0].effect_size, Some(-0.15));
    // EUR/height
    assert_eq!(units[1].phenotype_id, "height");
    assert_eq!(units[1].records[0].chrom, "chr1", "chrom canonicalized");
    assert_eq!(units[1].records[0].effect_size, Some(0.42));
}

#[test]
fn mapped_parquet_source_errors_on_missing_required_column() {
    let dir = tempfile::tempdir().unwrap();
    write_mapped_parquet(
        &dir.path().join("data.parquet"),
        &[MappedRow {
            rsid: "chr1:100:A:T",
            contig: "chr1",
            bp: 100,
            pval: 1e-6,
            beta: None,
            trait_col: None,
            cohort: None,
        }],
        false,
        false,
    );

    let columns = ParquetColumns {
        p_field: "does_not_exist".to_string(),
        ..base_mapped_columns()
    };
    let source = mapped_source(dir.path(), 1e-2, columns, "EUR", "height").expect("source");
    let err = load_all_units(&source).expect_err("missing required column must be a hard error");
    assert!(
        err.to_string().contains("does_not_exist"),
        "error should name the missing column: {err}"
    );
}
