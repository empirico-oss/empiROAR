// Included into `genetic_entity_repo::tests`.

/// A data GET for one requested row group is a range, not the object.
///
/// `open_builder` still downloads the whole object. This path must not.
#[test]
fn open_row_group_reader_requests_a_range_not_the_whole_object() {
    use arrow::array::{Int32Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use object_store::ObjectStoreExt;
    use parquet::arrow::ProjectionMask;
    use parquet::basic::Compression;
    use parquet::file::properties::WriterProperties;

    ensure_object_store_runtime();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("value", DataType::Int32, false),
    ]));
    let props = WriterProperties::builder()
        .set_compression(Compression::UNCOMPRESSED)
        .set_max_row_group_row_count(Some(1))
        .build();
    let mut cursor = std::io::Cursor::new(Vec::new());
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut cursor, Arc::clone(&schema), Some(props))
            .expect("writer");
    for value in [1, 2] {
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(vec![format!("row-{value}")])),
                Arc::new(Int32Array::from(vec![value])),
            ],
        )
        .expect("batch");
        writer.write(&batch).expect("write row group");
    }
    writer.finish().expect("finish");
    drop(writer);
    let bytes = cursor.into_inner();
    let object_len = bytes.len() as u64;
    let relative = "cohort/data.parquet";

    let store = RecordingObjectStore::new();
    ensure_object_store_runtime()
        .block_on(ObjectStoreExt::put(
            store.as_ref(),
            &ObjectPath::from(relative),
            bytes::Bytes::from(bytes).into(),
        ))
        .expect("stage object");
    let loader = ParquetFileLoader::new_remote(store.clone() as Arc<dyn ObjectStore>);
    let cached = loader.parquet_footer(relative).expect("footer");
    store.reset();

    let mask = ProjectionMask::leaves(
        cached.metadata().file_metadata().schema_descr(),
        vec![0, 1],
    );
    let mut reader = loader
        .open_row_group_reader(relative, 0, Some(cached.metadata()), mask, 1_024)
        .expect("row group reader");
    let batch = reader.next_batch().expect("batch").expect("one batch");
    assert_eq!(batch.num_rows(), 1);
    drop(batch);
    drop(reader);

    let gets = store.observed_gets();
    assert!(!gets.is_empty(), "one row group must issue a data GET");
    assert!(
        gets.iter().all(|get| !get.is_whole_object()),
        "a row-group data GET must not be the whole object: {gets:?}"
    );
    assert!(
        gets.iter().all(|get| get.bytes() < object_len),
        "a row-group data GET must be smaller than the {object_len}-byte object: {gets:?}"
    );
}

#[test]
fn cancelled_remote_parquet_footers_return_the_cancel_per_path() {
    run_isolated_child("cancelled_remote_parquet_footers_child");
}

#[test]
#[ignore = "runs through an isolated parent test"]
fn cancelled_remote_parquet_footers_child() {
    ensure_object_store_runtime();
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = stage_single_column_files(&store, &["a.parquet", "b.parquet"]);
    let loader = ParquetFileLoader::new_remote(store);
    empiroar_core::cancel::request_cancel();
    let _reset = CheckpointTestGuard;
    let footers = loader.parquet_footers(&paths, 4).expect("footers");
    assert_eq!(footers.len(), 2);
    for slot in footers {
        assert_eq!(slot.err().as_deref(), Some(Cancelled.to_string().as_str()));
    }
}

/// Holds each GET for its path's delay, so footer reads finish out of
/// input order.
#[derive(Debug)]
struct DelayedStore {
    inner: InMemory,
    delays: std::collections::HashMap<String, std::time::Duration>,
}

impl std::fmt::Display for DelayedStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DelayedStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for DelayedStore {
    async fn put_opts(
        &self,
        location: &ObjectPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> ObjectStoreResult<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjectPath,
        opts: PutMultipartOptions,
    ) -> ObjectStoreResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &ObjectPath,
        options: GetOptions,
    ) -> ObjectStoreResult<GetResult> {
        if let Some(delay) = self.delays.get(location.as_ref()) {
            tokio::time::sleep(*delay).await;
        }
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, ObjectStoreResult<ObjectPath>>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&ObjectPath>) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> ObjectStoreResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &ObjectPath,
        to: &ObjectPath,
        options: CopyOptions,
    ) -> ObjectStoreResult<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

/// Remote reads finish in reverse input order and one object is missing.
/// Each slot still matches its input path, and the missing path's slot
/// carries its own read error.
#[test]
fn remote_parquet_footers_keep_input_order_and_each_error_in_its_slot() {
    ensure_object_store_runtime();
    let names = ["a.parquet", "b.parquet", "c.parquet"];
    let delays = names
        .iter()
        .zip([60u64, 30, 0])
        .map(|(name, ms)| (name.to_string(), std::time::Duration::from_millis(ms)))
        .collect();
    let store: Arc<dyn ObjectStore> = Arc::new(DelayedStore {
        inner: InMemory::new(),
        delays,
    });
    stage_single_column_files(&store, &names);
    let loader = ParquetFileLoader::new_remote(store);
    let paths: Vec<String> = ["a.parquet", "missing.parquet", "b.parquet", "c.parquet"]
        .map(String::from)
        .to_vec();

    let footers = loader.parquet_footers(&paths, 4).expect("footers");

    assert_eq!(footers.len(), paths.len());
    let column = |slot: &Result<crate::genetic_entity_repo::CachedParquetFooter, String>| {
        slot.as_ref().expect("readable footer").arrow_schema().field(0).name().clone()
    };
    assert_eq!(column(&footers[0]), "a.parquet");
    assert_eq!(column(&footers[2]), "b.parquet");
    assert_eq!(column(&footers[3]), "c.parquet");
    let missing = footers[1].as_ref().err().expect("the missing object fails");
    assert!(missing.contains("missing.parquet"), "{missing}");
}

/// Writes one single-column parquet object per name. Returns the names.
fn stage_single_column_files(store: &Arc<dyn ObjectStore>, names: &[&str]) -> Vec<String> {
    use arrow::array::Int32Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;

    for name in names {
        let schema = Arc::new(Schema::new(vec![Field::new(*name, DataType::Int32, false)]));
        let mut bytes = Vec::new();
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(&mut bytes, Arc::clone(&schema), None)
                .expect("writer");
        writer
            .write(
                &RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(vec![1]))])
                    .expect("batch"),
            )
            .expect("write");
        writer.close().expect("close");
        ensure_object_store_runtime()
            .block_on(store.put(&ObjectPath::from(*name), Bytes::from(bytes).into()))
            .expect("stage object");
    }
    names.iter().map(|name| name.to_string()).collect()
}

/// Local `parquet_footers` keeps input order. A missing path's slot is its
/// open error. An empty list returns before any open. Concurrency 0 still
/// reads.
#[test]
fn parquet_footers_keeps_order_and_reports_a_missing_file() {
    use arrow::array::Int32Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;

    let dir = tempfile::tempdir().expect("tempdir");
    for (name, column) in [("a.parquet", "alpha"), ("b.parquet", "beta")] {
        let schema = Arc::new(Schema::new(vec![Field::new(column, DataType::Int32, false)]));
        let file = std::fs::File::create(dir.path().join(name)).expect("create");
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(file, Arc::clone(&schema), None).expect("writer");
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(vec![1]))],
        )
        .expect("batch");
        writer.write(&batch).expect("write");
        writer.close().expect("close");
    }
    let loader = ParquetFileLoader::from_root_path(dir.path().to_str().unwrap()).expect("loader");
    assert!(loader
        .parquet_footers(&[], 16)
        .expect("empty")
        .is_empty());
    let paths = vec![
        "b.parquet".to_string(),
        "missing.parquet".to_string(),
        "a.parquet".to_string(),
    ];
    let footers = loader.parquet_footers(&paths, 0).expect("footers");
    assert_eq!(footers.len(), 3);
    let missing = footers[1].as_ref().err().expect("the missing file fails");
    assert!(missing.contains("missing.parquet"), "{missing}");
    let column_of = |footer: &Result<crate::genetic_entity_repo::CachedParquetFooter, String>| {
        footer
            .as_ref()
            .expect("readable footer")
            .arrow_schema()
            .field(0)
            .name()
            .clone()
    };
    assert_eq!(column_of(&footers[0]), "beta");
    assert_eq!(column_of(&footers[2]), "alpha");
}
