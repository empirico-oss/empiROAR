/// It delegates materialization to `TestRecord`, so it must still satisfy
/// the record contract: what it omits is a *partition value*, not a column.
#[test]
fn missing_column_record_batch_matches_its_declared_schema() {
    crate::record::verify_schema_alignment(&[MissingColumnRecord {
        sample_set_id: "eur".to_string(),
        chrom: "chr1".to_string(),
        position: 1,
    }])
    .expect("MissingColumnRecord must materialize its declared schema");
}

/// A record whose materialization always fails. `store_batch` only queues
/// the rows; the error is raised on the writer thread, which must not log and
/// continue.
#[derive(Clone)]
struct FailingMaterializeRecord {
    inner: TestRecord,
}

impl ArrowResultRecord for FailingMaterializeRecord {
    fn schema() -> Arc<Schema> {
        TestRecord::schema()
    }

    fn writer_props() -> parquet::file::properties::WriterProperties {
        TestRecord::writer_props()
    }

    fn populate_record_batch(
        _records: &[Self],
        _schema: &Schema,
    ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
        Err("populate_record_batch refused this batch".into())
    }

    fn partition_value(&self, column: &str) -> Option<&str> {
        self.inner.partition_value(column)
    }
}

fn failing_materialize_repo(
    temp_dir: &TempDir,
) -> StagingResultsRepository<FailingMaterializeRecord> {
    let staging_dir = temp_dir.path().join("staging");
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();
    StagingResultsRepository::new(
        staging_dir.to_str().unwrap(),
        "writer-error",
        final_dir.to_str().unwrap(),
        Arc::new(LocalStorageBackend::new()),
        make_partition_config(),
        1,
    )
    .unwrap()
}

fn published_data_parquet(final_dir: &Path) -> Vec<PathBuf> {
    walk_parquet_files(final_dir)
        .into_iter()
        .filter(|path| path.ends_with("data.parquet"))
        .collect()
}

/// A batch the writer cannot materialize must fail `finalize`, and must
/// not publish a `data.parquet` for that partition.
#[test]
fn writer_error_fails_finalize_and_publishes_no_data_parquet() {
    let temp_dir = TempDir::new().unwrap();
    let final_dir = temp_dir.path().join("final");
    let repo = failing_materialize_repo(&temp_dir);
    repo.store_batch(&[FailingMaterializeRecord {
        inner: TestRecord::new("pheno1", "eur", "chr1", 1),
    }])
    .unwrap();

    let err = repo
        .finalize()
        .expect_err("a materialize failure must fail the run");
    let rendered = err.to_string();
    assert!(
        rendered.contains("populate_record_batch refused this batch"),
        "{rendered}"
    );
    assert!(
        err.downcast_ref::<Cancelled>().is_none(),
        "a writer error with the cancel flag unset is not Cancelled: {rendered}"
    );
    assert!(
        published_data_parquet(&final_dir).is_empty(),
        "a failed batch must not be published"
    );
}

/// A cancel around a failing write stays a cancel. The populate error must
/// not replace `Cancelled`, and the cancel must not be reported as the
/// write error.
#[test]
fn writer_error_during_cancel_is_cancelled_not_the_write_error() {
    let temp_dir = TempDir::new().unwrap();
    let repo = failing_materialize_repo(&temp_dir);
    repo.store_batch(&[FailingMaterializeRecord {
        inner: TestRecord::new("pheno1", "eur", "chr1", 1),
    }])
    .unwrap();
    repo.cancel().expect("cancel around a failing write");

    let err = repo
        .finalize()
        .expect_err("a cancelled repository must not report success");
    assert!(
        err.downcast_ref::<Cancelled>().is_some(),
        "cancel must stay Cancelled, got: {err}"
    );
    assert!(
        !err.to_string()
            .contains("populate_record_batch refused this batch"),
        "a cancel must not surface the write error: {err}"
    );
}

/// A record that does not populate a configured partition column must fail
/// loudly at write time rather than landing in a `col=unknown` partition.
#[test]
fn store_batch_errors_on_missing_configured_partition_column() {
    let temp_dir = TempDir::new().unwrap();
    let staging_dir = temp_dir.path().join("staging");
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();

    let storage = Arc::new(LocalStorageBackend::new());
    // phenotype_id is configured but MissingColumnRecord never provides it.
    let repo = StagingResultsRepository::<MissingColumnRecord>::new(
        staging_dir.to_str().unwrap(),
        "test-run",
        final_dir.to_str().unwrap(),
        storage,
        make_partition_config(),
        TEST_COMPACTION_WORKERS,
    )
    .unwrap();

    let err = repo
        .store_batch(&[MissingColumnRecord {
            sample_set_id: "eur".to_string(),
            chrom: "chr1".to_string(),
            position: 1,
        }])
        .expect_err("missing configured partition column must error");
    assert!(
        err.to_string().contains(partition_columns::PHENOTYPE_ID),
        "error should name the missing column: {}",
        err
    );
}

/// A config built from another record type's table names partition columns
/// for a file schema this repository will never write. Reject it at
/// construction rather than emitting paths that disagree with the files.
#[test]
fn a_config_for_a_different_file_schema_is_rejected() {
    let temp_dir = TempDir::new().unwrap();
    use arrow::datatypes::{DataType, Field};
    let other_file_schema = Arc::new(Schema::new(vec![
        Field::new("position", DataType::UInt32, false),
        Field::new("extra", DataType::Utf8, false),
    ]));
    let config = PartitionConfig::new(
        empiroar_parquet::PartitionedSchema::from_file(
            other_file_schema,
            &[partition_columns::SAMPLE_SET_ID],
        )
        .unwrap(),
    )
    .unwrap();

    let err = match StagingResultsRepository::<TestRecord>::new(
        temp_dir.path().join("staging").to_str().unwrap(),
        "test-run",
        temp_dir.path().join("final").to_str().unwrap(),
        Arc::new(LocalStorageBackend::new()),
        config,
        TEST_COMPACTION_WORKERS,
    ) {
        Ok(_) => panic!("a table for a different file schema must not be accepted"),
        Err(e) => e,
    };

    assert!(
        err.to_string().contains("extra"),
        "error should show the mismatching column sets: {err}"
    );
}

/// Two file columns, materialized by field name. The only test record that
/// opts into a subset, so a subset config can be proven to write exactly
/// those columns rather than the full table.
#[derive(Clone, Debug)]
struct ProjectingRecord {
    sample_set_id: String,
    phenotype_id: String,
    chrom: String,
    label: String,
    position: u32,
}

impl ArrowResultRecord for ProjectingRecord {
    const SUPPORTS_COLUMN_SUBSET: bool = true;

    fn schema() -> Arc<Schema> {
        use arrow::datatypes::{DataType, Field};
        Arc::new(Schema::new(vec![
            Field::new("label", DataType::Utf8, false),
            Field::new("position", DataType::UInt32, false),
        ]))
    }

    fn writer_props() -> parquet::file::properties::WriterProperties {
        TestRecord::writer_props()
    }

    fn populate_record_batch(
        records: &[Self],
        schema: &Schema,
    ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
        use arrow::array::{StringBuilder, UInt32Builder};
        let mut columns = Vec::with_capacity(schema.fields().len());
        for field in schema.fields() {
            let array: ArrayRef = match field.name().as_str() {
                "label" => {
                    let mut builder = StringBuilder::with_capacity(records.len(), 0);
                    for record in records {
                        builder.append_value(&record.label);
                    }
                    Arc::new(builder.finish())
                }
                "position" => {
                    let mut builder = UInt32Builder::with_capacity(records.len());
                    for record in records {
                        builder.append_value(record.position);
                    }
                    Arc::new(builder.finish())
                }
                other => {
                    return Err(format!("unknown projecting column `{other}`").into());
                }
            };
            columns.push(array);
        }
        Ok(RecordBatch::try_new(Arc::new(schema.clone()), columns)?)
    }

    fn partition_value(&self, column: &str) -> Option<&str> {
        match column {
            c if c == partition_columns::SAMPLE_SET_ID => Some(&self.sample_set_id),
            c if c == partition_columns::PHENOTYPE_ID => Some(&self.phenotype_id),
            c if c == partition_columns::CHROM => Some(&self.chrom),
            _ => None,
        }
    }
}

#[test]
fn a_subset_config_writes_only_its_columns() {
    use arrow::datatypes::{DataType, Field};
    let temp_dir = TempDir::new().unwrap();
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();
    let file_schema = Arc::new(Schema::new(vec![Field::new(
        "position",
        DataType::UInt32,
        false,
    )]));
    let config = PartitionConfig::new(
        empiroar_parquet::PartitionedSchema::from_file(
            file_schema,
            &[
                partition_columns::SAMPLE_SET_ID,
                partition_columns::PHENOTYPE_ID,
                partition_columns::CHROM,
            ],
        )
        .unwrap(),
    )
    .unwrap();
    let repo = StagingResultsRepository::<ProjectingRecord>::new(
        temp_dir.path().join("staging").to_str().unwrap(),
        "subset-run",
        final_dir.to_str().unwrap(),
        Arc::new(LocalStorageBackend::new()),
        config,
        1,
    )
    .expect("an opted-in record accepts an ordered subset");
    repo.store_batch(&[ProjectingRecord {
        sample_set_id: "eur".to_string(),
        phenotype_id: "pheno1".to_string(),
        chrom: "chr1".to_string(),
        label: "kept-out".to_string(),
        position: 7,
    }])
    .unwrap();
    repo.finalize().unwrap();

    let path = final_dir
        .join("sample_set_id=eur/phenotype_id=pheno1/chrom=chr1")
        .join("data.parquet");
    let file = std::fs::File::open(&path).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap();
    let batches: Vec<_> = reader.map(|batch| batch.unwrap()).collect();
    assert_eq!(batches.len(), 1);
    let produced = batches[0].schema();
    let names: Vec<&str> = produced
        .fields()
        .iter()
        .map(|field| field.name().as_str())
        .collect();
    assert_eq!(names, ["position"]);
}

#[test]
fn a_reordered_config_is_rejected() {
    use arrow::datatypes::{DataType, Field};
    let temp_dir = TempDir::new().unwrap();
    let file_schema = Arc::new(Schema::new(vec![
        Field::new("position", DataType::UInt32, false),
        Field::new("label", DataType::Utf8, false),
    ]));
    let config = PartitionConfig::new(
        empiroar_parquet::PartitionedSchema::from_file(
            file_schema,
            &[partition_columns::SAMPLE_SET_ID],
        )
        .unwrap(),
    )
    .unwrap();
    let constructed = StagingResultsRepository::<ProjectingRecord>::new(
        temp_dir.path().join("staging").to_str().unwrap(),
        "reordered",
        temp_dir.path().join("final").to_str().unwrap(),
        Arc::new(LocalStorageBackend::new()),
        config,
        1,
    );
    let err = match constructed {
        Ok(_) => panic!("a reordered file schema is not an ordered subset"),
        Err(err) => err,
    };
    assert!(
        err.to_string().contains("position"),
        "error should name the configured columns: {err}"
    );
}

/// `TestRecord` does not opt in. A proper subset that passes the ordered
/// subset check must still fail here, naming the type, rather than reach
/// the writer thread.
#[test]
fn a_subset_is_rejected_when_the_record_does_not_opt_in() {
    use arrow::datatypes::{DataType, Field};
    let temp_dir = TempDir::new().unwrap();
    // Empty file schema: still an ordered subset of `position`, and
    // `from_file` accepts it. Construction is what must refuse it.
    let file_schema = Arc::new(Schema::empty());
    let config = PartitionConfig::new(
        empiroar_parquet::PartitionedSchema::from_file(
            file_schema,
            &[partition_columns::SAMPLE_SET_ID],
        )
        .unwrap(),
    )
    .unwrap();
    let constructed = StagingResultsRepository::<TestRecord>::new(
        temp_dir.path().join("staging").to_str().unwrap(),
        "no-opt-in",
        temp_dir.path().join("final").to_str().unwrap(),
        Arc::new(LocalStorageBackend::new()),
        config,
        1,
    );
    let err = match constructed {
        Ok(_) => panic!("TestRecord does not support a column subset"),
        Err(err) => err,
    };
    let message = err.to_string();
    assert!(
        message.contains("TestRecord"),
        "error should name the record type: {message}"
    );
    assert!(
        message.contains("does not support"),
        "error should say the subset is unsupported: {message}"
    );

    // Same name and type, different nullability. That is not the same
    // field, so it fails the subset check before the opt-in guard.
    let nullable_position = Arc::new(Schema::new(vec![Field::new(
        "position",
        DataType::UInt32,
        true,
    )]));
    let nullable_config = PartitionConfig::new(
        empiroar_parquet::PartitionedSchema::from_file(
            nullable_position,
            &[partition_columns::SAMPLE_SET_ID],
        )
        .unwrap(),
    )
    .unwrap();
    let nullability = StagingResultsRepository::<TestRecord>::new(
        temp_dir.path().join("staging-null").to_str().unwrap(),
        "nullability",
        temp_dir.path().join("final-null").to_str().unwrap(),
        Arc::new(LocalStorageBackend::new()),
        nullable_config,
        1,
    );
    let nullability = match nullability {
        Ok(_) => panic!("a nullability change is not the canonical field"),
        Err(err) => err,
    };
    assert!(
        nullability.to_string().contains("position"),
        "error should name the redeclared field: {nullability}"
    );
    assert!(
        !nullability.to_string().contains("does not support"),
        "nullability must fail the subset check, not the opt-in guard: {nullability}"
    );
}

/// `num_compaction_workers = 0` must yield a usable repository via the
/// coordinator's internal clamp.
#[test]
fn staging_repository_clamps_zero_workers() {
    let temp_dir = TempDir::new().unwrap();
    let staging_dir = temp_dir.path().join("staging");
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();

    let storage = Arc::new(LocalStorageBackend::new());
    let repo = StagingResultsRepository::<TestRecord>::new(
        staging_dir.to_str().unwrap(),
        "test-run",
        final_dir.to_str().unwrap(),
        storage,
        make_partition_config(),
        0,
    )
    .expect("zero workers must be clamped, not rejected");

    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 1)])
        .unwrap();
    repo.finalize()
        .expect("finalize must succeed with the clamped pool");

    let final_file = final_dir
        .join("sample_set_id=eur")
        .join("phenotype_id=pheno1")
        .join("chrom=chr1")
        .join("data.parquet");
    assert!(
        final_file.exists(),
        "compaction must still produce a final file with clamped pool"
    );
}

/// The single-partition fast path validates only the first record's key, on
/// the grounds that every record in the batch has identical partition values.
/// A record whose values *differ* must therefore be routed by the general
/// path — including when the difference is a missing value, which must still
/// error rather than being swept into the first record's group.
#[test]
fn a_mixed_batch_still_errors_on_a_record_missing_a_partition_value() {
    let temp_dir = TempDir::new().unwrap();
    let staging_dir = temp_dir.path().join("staging");
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();

    let storage = Arc::new(LocalStorageBackend::new());
    let repo = StagingResultsRepository::<PartlyMissingRecord>::new(
        staging_dir.to_str().unwrap(),
        "test-run",
        final_dir.to_str().unwrap(),
        storage,
        make_partition_config(),
        TEST_COMPACTION_WORKERS,
    )
    .unwrap();

    // First record is fully routable; the second omits phenotype_id. The
    // batch is therefore multi-partition, so the fast path must decline it
    // and the general path must surface the missing column.
    let err = repo
        .store_batch(&[
            PartlyMissingRecord::routable("pheno1"),
            PartlyMissingRecord::missing_phenotype(),
        ])
        .expect_err("a record missing a configured partition column must error");
    assert!(
        err.to_string().contains(partition_columns::PHENOTYPE_ID),
        "error should name the missing column: {err}"
    );
}

#[test]
fn hive_null_partition_value_is_excluded_from_compaction_counts() {
    assert_eq!(
        StagingResultsRepository::<TestRecord>::partition_value_from_key(
            "sample_set_id=__HIVE_DEFAULT_PARTITION__/phenotype_id=pheno1/chrom=chr1",
            empiroar_storage::partition_columns::SAMPLE_SET_ID
        ),
        None,
        "a NULL sentinel must not be counted under a synthetic name"
    );
}

/// The grouping column is a parameter, so the same engine can report by
/// whichever column the record type actually partitions on.
#[test]
fn partition_value_is_read_for_the_requested_column() {
    let key = "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1";
    for (column, expected) in [
        ("sample_set_id", Some("eur")),
        ("phenotype_id", Some("pheno1")),
        ("chrom", Some("chr1")),
        // A column this key is not partitioned by yields nothing rather
        // than a wrong answer.
        ("response_id", None),
    ] {
        assert_eq!(
            StagingResultsRepository::<TestRecord>::partition_value_from_key(key, column),
            expected.map(|v| v.to_string()),
            "column {column}"
        );
    }
}

/// Mixed batches differing in each partition column must remain disjoint in
/// the published files, preserving every row without empty-batch artifacts.
#[test]
fn parallel_compaction_across_disjoint_partitions_preserves_all_rows() {
    let temp_dir = TempDir::new().unwrap();
    let staging_dir = temp_dir.path().join("staging");
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();

    let storage = Arc::new(LocalStorageBackend::new());
    let repo = StagingResultsRepository::<TestRecord>::new(
        staging_dir.to_str().unwrap(),
        "test-run",
        final_dir.to_str().unwrap(),
        storage,
        make_partition_config(),
        TEST_COMPACTION_WORKERS,
    )
    .unwrap();

    repo.store_batch(&[]).unwrap();
    // Each batch differs in only one column, so a single-partition shortcut
    // that overlooks any configured column will misroute observable rows.
    for (phenotype, sample_set, chrom, positions) in [
        ("p2", "eur", "chr1", [30, 20, 10, 0]),
        ("p1", "amr", "chr1", [60, 50, 40, 35]),
        ("p1", "eur", "chr2", [90, 80, 70, 65]),
    ] {
        repo.store_batch(&[
            TestRecord::new("p1", "eur", "chr1", positions[0]),
            TestRecord::new(phenotype, sample_set, chrom, positions[1]),
            TestRecord::new("p1", "eur", "chr1", positions[2]),
            TestRecord::new(phenotype, sample_set, chrom, positions[3]),
        ])
        .unwrap();
        repo.store_batch(&[]).unwrap();
    }

    repo.finalize().unwrap();

    for (key, expected) in [
        (
            "sample_set_id=eur/phenotype_id=p1/chrom=chr1",
            vec![30, 10, 60, 40, 90, 70],
        ),
        ("sample_set_id=eur/phenotype_id=p2/chrom=chr1", vec![20, 0]),
        ("sample_set_id=amr/phenotype_id=p1/chrom=chr1", vec![50, 35]),
        ("sample_set_id=eur/phenotype_id=p1/chrom=chr2", vec![80, 65]),
    ] {
        assert_eq!(read_partition_positions(&final_dir, key), expected, "{key}");
    }
    assert_eq!(published_data_parquet(&final_dir).len(), 4);
    assert_eq!(repo.get_compacted_file_count(), 4);
    assert_eq!(
        repo.finalize_profile().staged_files_written,
        6,
        "only the two nonempty partitions in each mixed batch stage a file"
    );
}

/// Within a partition, compaction preserves nonsorted submission order both
/// within each homogeneous batch and across staged-file boundaries.
#[test]
fn compaction_preserves_within_partition_row_order() {
    let temp_dir = TempDir::new().unwrap();
    let staging_dir = temp_dir.path().join("staging");
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();

    let storage = Arc::new(LocalStorageBackend::new());
    let repo = StagingResultsRepository::<TestRecord>::new(
        staging_dir.to_str().unwrap(),
        "serial",
        final_dir.to_str().unwrap(),
        storage,
        make_partition_config(),
        TEST_COMPACTION_WORKERS,
    )
    .unwrap();

    for positions in [[30, 10, 20, 0], [130, 110, 120, 100], [230, 210, 220, 200]] {
        let batch: Vec<_> = positions
            .into_iter()
            .map(|position| TestRecord::new("p1", "eur", "chr1", position))
            .collect();
        repo.store_batch(&batch).unwrap();
    }
    repo.finalize().unwrap();

    let key = "sample_set_id=eur/phenotype_id=p1/chrom=chr1";
    let positions = read_partition_positions(&final_dir, key);
    assert_eq!(
        positions,
        vec![30, 10, 20, 0, 130, 110, 120, 100, 230, 210, 220, 200],
        "compaction must preserve submission order, not sort the rows"
    );
}

/// An in-progress staged write is a `.parquet.tmp`. Compaction lists only
/// `*.parquet`, so a leftover tmp sibling must not fail the partition or
/// be renamed to `.consumed`.
#[test]
fn compaction_ignores_in_progress_tmp_siblings() {
    let temp_dir = TempDir::new().unwrap();
    let staging_dir = temp_dir.path().join("staging");
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();
    let storage = Arc::new(LocalStorageBackend::new());

    let repo = StagingResultsRepository::<TestRecord>::new(
        staging_dir.to_str().unwrap(),
        "test-run",
        final_dir.to_str().unwrap(),
        storage,
        make_partition_config(),
        TEST_COMPACTION_WORKERS,
    )
    .unwrap();

    repo.store_batch(&[TestRecord::new("p1", "eur", "chr1", 1)])
        .unwrap();
    wait_for_staged_files(&repo, 1);

    let staged = walk_parquet_files(&staging_dir)
        .into_iter()
        .next()
        .expect("a staged parquet file must appear");
    let tmp_path = {
        let mut tmp = staged.as_os_str().to_owned();
        tmp.push(".tmp");
        PathBuf::from(tmp)
    };
    std::fs::write(&tmp_path, []).unwrap();

    repo.trigger_compaction_for_chromosome("chr1").unwrap();
    repo.wait_for_compactions();

    assert!(
        tmp_path.exists(),
        "compaction must not consume an in-progress tmp sibling"
    );
    assert_eq!(
        count_partition_rows(&final_dir, "sample_set_id=eur/phenotype_id=p1/chrom=chr1"),
        1
    );

    repo.finalize().unwrap();
}

/// Orphaned files (written after a compaction pass) are recovered on
/// finalize without duplicates.
#[test]
fn orphaned_files_are_recovered_without_duplicates() {
    let temp_dir = TempDir::new().unwrap();
    let staging_dir = temp_dir.path().join("staging");
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();
    let storage = Arc::new(LocalStorageBackend::new());

    let repo = StagingResultsRepository::<TestRecord>::new(
        staging_dir.to_str().unwrap(),
        "test-run",
        final_dir.to_str().unwrap(),
        storage,
        make_partition_config(),
        TEST_COMPACTION_WORKERS,
    )
    .unwrap();

    for i in 0..3u32 {
        repo.store_batch(&[TestRecord::new("p1", "eur", "chr1", i)])
            .unwrap();
    }
    wait_for_staged_files(&repo, 3);
    repo.trigger_compaction_for_chromosome("chr1").unwrap();
    repo.wait_for_compactions();

    for i in 3..6u32 {
        repo.store_batch(&[TestRecord::new("p1", "eur", "chr1", i)])
            .unwrap();
    }

    repo.finalize().unwrap();

    let key = "sample_set_id=eur/phenotype_id=p1/chrom=chr1";
    let positions = read_partition_positions(&final_dir, key);
    assert_eq!(positions.len(), 6);
    let unique: HashSet<u32> = positions.iter().copied().collect();
    assert_eq!(unique.len(), 6);
}

/// A record type without a chromosome dimension (partitioned only by
/// sample_set_id + response-like column) still compacts correctly via the
/// orphan rescan path. This mirrors the pheno-assoc partition layout.
#[test]
fn two_level_partition_without_chromosome_compacts() {
    let temp_dir = TempDir::new().unwrap();
    let staging_dir = temp_dir.path().join("staging");
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();

    let storage = Arc::new(LocalStorageBackend::new());
    // Partition by sample_set_id + phenotype_id only (no chrom), like pheno-assoc.
    let config = PartitionConfig::new(TestRecord::table(&[
        partition_columns::SAMPLE_SET_ID,
        partition_columns::PHENOTYPE_ID,
    ]))
    .unwrap();
    let repo = StagingResultsRepository::<TestRecord>::new(
        staging_dir.to_str().unwrap(),
        "test-run",
        final_dir.to_str().unwrap(),
        storage,
        config,
        TEST_COMPACTION_WORKERS,
    )
    .unwrap();

    for p in ["p1", "p2"] {
        for i in 0..3u32 {
            repo.store_batch(&[TestRecord::new(p, "eur", "chr1", i)])
                .unwrap();
        }
    }
    // No chromosome trigger is issued; finalize's orphan rescan must catch
    // every partition.
    repo.finalize().unwrap();

    for p in ["p1", "p2"] {
        let key = format!("sample_set_id=eur/phenotype_id={}", p);
        assert_eq!(count_partition_rows(&final_dir, &key), 3);
    }
    assert_eq!(repo.get_compacted_file_count(), 2);
}
