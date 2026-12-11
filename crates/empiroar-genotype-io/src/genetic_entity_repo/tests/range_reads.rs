// Included into `genetic_entity_repo::tests`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names, including the S3 baseline and the cancellation children, would move.
// ------------------------------------------------------------------
// Row-group range reads: request shape and equivalence
// ------------------------------------------------------------------

/// One `get_opts` call observed by [`RecordingObjectStore`].
#[derive(Clone, Debug)]
struct ObservedGet {
    path: String,
    requested: Option<GetRange>,
    served: Range<u64>,
}

impl ObservedGet {
    /// A GET that asked for no range, i.e. the whole object. This is the
    /// strategy the id and interval read paths exist to avoid.
    fn is_whole_object(&self) -> bool {
        self.requested.is_none()
    }

    fn bytes(&self) -> u64 {
        self.served.end - self.served.start
    }
}

/// `ObjectStore` decorator that records the byte range of every read.
///
/// The trait's default `get`, `get_range` and `get_ranges` all funnel into
/// `get_opts`, so overriding that single method observes every read the
/// parquet reader issues, whatever shape it asks for. HEAD requests are
/// deliberately not recorded: `object_store` spells a HEAD as a rangeless
/// `get_opts` with `head: true`, which must not be counted as a whole-object
/// download.
#[derive(Debug)]
struct RecordingObjectStore {
    inner: Arc<InMemory>,
    gets: Mutex<Vec<ObservedGet>>,
}

impl RecordingObjectStore {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(InMemory::new()),
            gets: Mutex::new(Vec::new()),
        })
    }

    fn observed_gets(&self) -> Vec<ObservedGet> {
        self.gets.lock().expect("recording lock").clone()
    }

    fn reset(&self) {
        self.gets.lock().expect("recording lock").clear();
    }

    fn whole_object_gets(&self) -> usize {
        self.observed_gets()
            .iter()
            .filter(|get| get.is_whole_object())
            .count()
    }

    fn bytes_fetched(&self) -> u64 {
        self.observed_gets().iter().map(ObservedGet::bytes).sum()
    }
}

impl std::fmt::Display for RecordingObjectStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RecordingObjectStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for RecordingObjectStore {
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
        let requested = options.range.clone();
        let is_head = options.head;
        let result = self.inner.get_opts(location, options).await?;
        if !is_head {
            self.gets.lock().expect("recording lock").push(ObservedGet {
                path: location.to_string(),
                requested,
                served: result.range.clone(),
            });
        }
        Ok(result)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, ObjectStoreResult<ObjectPath>>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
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

/// Holds every read until a second remote footer future has started.
///
/// Footer reads run on `OBJECT_STORE_RUNTIME` workers, and an `InMemory`
/// read can finish before `buffer_unordered` polls the next future. The
/// first completion requests cancellation, so on a busy host only one
/// footer would have started. Holding reads makes "several futures were
/// in flight when the first completed" true by construction.
#[derive(Debug)]
struct HeldUntilConcurrentStore {
    inner: Arc<dyn ObjectStore>,
}

impl HeldUntilConcurrentStore {
    fn wrap(inner: Arc<dyn ObjectStore>) -> Arc<dyn ObjectStore> {
        Arc::new(Self { inner })
    }
}

impl std::fmt::Display for HeldUntilConcurrentStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HeldUntilConcurrentStore({})", self.inner)
    }
}

#[async_trait::async_trait]
impl ObjectStore for HeldUntilConcurrentStore {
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
        while checkpoint_testing::count(TestCheckpoint::RemoteFooterStarted) < 2 {
            tokio::task::yield_now().await;
        }
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, ObjectStoreResult<ObjectPath>>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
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

/// Byte extent of each row group in a parquet file: from the first byte of
/// its first column chunk to the last byte of its last one. Read from the
/// local copy of the fixture so the measurement itself costs no store
/// traffic.
fn row_group_byte_extents(path: &Path) -> Vec<Range<u64>> {
    let file = std::fs::File::open(path).expect("open fixture parquet");
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("read parquet footer");
    builder
        .metadata()
        .row_groups()
        .iter()
        .map(|group| {
            group
                .columns()
                .iter()
                .map(|column| {
                    let (offset, length) = column.byte_range();
                    offset..offset + length
                })
                .reduce(|left, right| left.start.min(right.start)..left.end.max(right.end))
                .expect("row group has at least one column chunk")
        })
        .collect()
}

/// A staged parquet file and the byte extents of its row groups.
struct StagedFile {
    path: String,
    size: u64,
    row_groups: Vec<Range<u64>>,
}

/// A dense fixture staged in an in-memory object store behind
/// [`RecordingObjectStore`], read through a repository wired to that store,
/// i.e. exercising the remote branch of every read path.
struct StagedDataset {
    _tmp: TempDir,
    store: Arc<RecordingObjectStore>,
    repo: ParquetGenotypeRepository,
    files: Vec<StagedFile>,
    ids: Vec<String>,
    objects: Vec<(String, Bytes)>,
}

impl StagedDataset {
    fn object_bytes(&self) -> u64 {
        self.files.iter().map(|file| file.size).sum()
    }

    fn single_file_path(&self) -> String {
        assert_eq!(self.files.len(), 1, "fixture must be a single-file dataset");
        self.files[0].path.clone()
    }

    /// Bytes fetched that landed inside some row group's column-chunk
    /// extent, i.e. the payload the read actually wanted.
    ///
    /// Separated from the footer because the two answer different questions:
    /// column-chunk bytes measure whether row-group pruning works, while
    /// footer bytes measure fixed per-file overhead that amortises away on
    /// real genotype files but dominates a small fixture.
    fn column_chunk_bytes(&self) -> u64 {
        let mut total = 0;
        for get in self.store.observed_gets() {
            for file in &self.files {
                if get.path != file.path {
                    continue;
                }
                for extent in &file.row_groups {
                    let start = get.served.start.max(extent.start);
                    let end = get.served.end.min(extent.end);
                    total += end.saturating_sub(start);
                }
            }
        }
        total
    }

    /// Size of the trailing region no column chunk occupies: the footer plus
    /// any page index. The cost of reading a file's metadata exactly once.
    fn footer_region_bytes(&self) -> u64 {
        self.files
            .iter()
            .map(|file| {
                let last_chunk_end = file
                    .row_groups
                    .iter()
                    .map(|extent| extent.end)
                    .max()
                    .expect("fixture file has row groups");
                file.size - last_chunk_end
            })
            .sum()
    }

    /// Bytes fetched outside every column-chunk extent: the footer, and any
    /// page index stored alongside it.
    fn footer_bytes(&self) -> u64 {
        self.store.bytes_fetched() - self.column_chunk_bytes()
    }

    /// The `(file, row group)` pairs whose column-chunk extent one of the
    /// recorded reads overlapped. Footer and page-index reads live past the
    /// last column chunk of the file, so they register as no row group.
    fn touched_row_groups(&self) -> Vec<(String, usize)> {
        let gets = self.store.observed_gets();
        let mut touched = Vec::new();
        for file in &self.files {
            for (index, extent) in file.row_groups.iter().enumerate() {
                let overlapped = gets.iter().any(|get| {
                    get.path == file.path
                        && get.served.start < extent.end
                        && extent.start < get.served.end
                });
                if overlapped {
                    touched.push((file.path.clone(), index));
                }
            }
        }
        touched
    }
}

/// Positions the dense fixture assigns: 10bp apart, so an interval can name
/// individual variants and the gaps between them.
fn dense_position(index: usize) -> u64 {
    1000 + index as u64 * 10
}

/// Build and stage a dense single-chromosome fixture of
/// `rows_per_group * groups_per_file * files` variants.
///
/// Density is what makes the byte-fraction assertions meaningful: a roaring
/// bitmap's serialized size tracks its cardinality, not the sample count, so
/// a fixture with one carrier per variant produces genotype cells so small
/// that parquet's fixed per-file overhead dominates the object and no
/// reduction is measurable. Every variant here carries a few hundred calls,
/// with disjoint het and homozygous ranges keyed off the variant index so a
/// decoded genotype's content is checkable against its id.
fn stage_dense_dataset(
    rows_per_group: usize,
    groups_per_file: usize,
    files: usize,
) -> StagedDataset {
    let tmp = tempfile::tempdir().expect("tempdir");
    let roar_dir = tmp.path().join("dataset.roar");
    let sample_ids: Vec<String> = (0..512).map(|i| format!("S{:04}", i)).collect();
    let n_variants = rows_per_group * groups_per_file * files;
    let ids: Vec<String> = (0..n_variants)
        .map(|i| format!("chr1:{}:A:G", dense_position(i)))
        .collect();
    let genotypes: Vec<ETXRoaringGenotype> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| {
            let mut genotype = ETXRoaringGenotype::new(id.clone());
            let het_start = (i % 4) as u32 * 16;
            genotype.hets.add_range(het_start..het_start + 200);
            genotype.encoded_homs.add_range(300..400);
            genotype
        })
        .collect();
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().expect("roar dir path"))
        .description("row-group range read fixture")
        .rows_per_batch(rows_per_group)
        .batches_per_file(groups_per_file)
        .threads(1)
        .build()
        .expect("build dense dataset");

    let store = RecordingObjectStore::new();
    let staging = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
        .expect("repo open for staging");
    let mut staged: Vec<StagedFile> = Vec::new();
    let mut objects: Vec<(String, Bytes)> = Vec::new();
    for mappings in staging.chrom_file_map.values() {
        for mapping in mappings {
            let local_path = roar_dir.join(&mapping.file_path);
            let bytes = std::fs::read(&local_path).expect("read fixture parquet bytes");
            staged.push(StagedFile {
                path: mapping.file_path.clone(),
                size: bytes.len() as u64,
                row_groups: row_group_byte_extents(&local_path),
            });
            objects.push((mapping.file_path.clone(), Bytes::from(bytes.clone())));
            ensure_object_store_runtime()
                .block_on(store.put(
                    &ObjectPath::from(mapping.file_path.clone()),
                    Bytes::from(bytes).into(),
                ))
                .expect("stage fixture object");
        }
    }
    staged.sort_by(|left, right| left.path.cmp(&right.path));
    assert_eq!(staged.len(), files, "fixture file count");

    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
        .expect("repo open")
        .with_object_store_for_test(Arc::clone(&store) as Arc<dyn ObjectStore>);
    store.reset();
    StagedDataset {
        _tmp: tmp,
        store,
        repo,
        files: staged,
        ids,
        objects,
    }
}

/// GETs whose served range overlaps a column-chunk extent. Footer and
/// page-index reads live past the last column chunk and do not count.
fn column_chunk_overlapping_gets(fixture: &StagedDataset) -> usize {
    fixture
        .store
        .observed_gets()
        .iter()
        .filter(|get| {
            fixture.files.iter().any(|file| {
                file.path == get.path
                    && file.row_groups.iter().any(|extent| {
                        get.served.start < extent.end && extent.start < get.served.end
                    })
            })
        })
        .count()
}

fn remote_block(fixture: &StagedDataset, block_size: usize) -> BlockMetadata {
    let planned = fixture
        .repo
        .plan_blocks(&BlockPlanRequest::new(block_size))
        .expect("plan remote blocks");
    planned
        .into_iter()
        .find(|block| block.row_groups.len() >= 2)
        .expect("fixture must yield a multi-segment block")
}

/// The combined read must issue half the column-chunk-overlapping GETs of
/// the two-pass read. Not 1 per segment: parquet also reads the footer and
/// may split a column chunk.
#[test]
fn combined_read_halves_column_chunk_gets_against_the_two_pass_path() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let fixture = stage_dense_dataset(8, 4, 1);
    let block = remote_block(&fixture, 12);
    fixture.store.reset();
    let two_pass_genotypes =
        ParquetGenotypeRepository::process_block_from_metadata(&block).expect("genotypes");
    let two_pass_identities = ParquetGenotypeRepository::process_block_identities_from_metadata(
        &block,
        IdentityColumns::LocusAndAlleles,
    )
    .expect("identities");
    let two_pass_gets = column_chunk_overlapping_gets(&fixture);
    fixture.store.reset();
    let (combined_genotypes, combined_identities) =
        ParquetGenotypeRepository::process_block_with_identities_from_metadata(
            &block,
            IdentityColumns::LocusAndAlleles,
            true,
        )
        .expect("combined");
    let combined_gets = column_chunk_overlapping_gets(&fixture);
    assert!(
        two_pass_gets >= 2,
        "two-pass path must issue column-chunk GETs, got {two_pass_gets}"
    );
    assert_eq!(
        combined_gets * 2,
        two_pass_gets,
        "combined column-chunk GETs {combined_gets} must be half of {two_pass_gets}"
    );
    assert_genotypes_match(&two_pass_genotypes, &combined_genotypes);
    assert_identities_match(&two_pass_identities, &combined_identities);
    let first_id = &combined_genotypes[0].variant_id;
    let later = combined_genotypes
        .iter()
        .find(|row| row.variant_id != *first_id)
        .expect("multi-segment block has more than one variant");
    let first = combined_identities
        .get(first_id)
        .and_then(|row| row.alleles.as_ref())
        .expect("dense fixture carries alleles");
    let later_alleles = combined_identities
        .get(&later.variant_id)
        .and_then(|row| row.alleles.as_ref())
        .expect("later variant carries alleles");
    assert!(
        Arc::ptr_eq(first.reference_arc(), later_alleles.reference_arc()),
        "merge-thread re-intern must share allele Arcs across remote segments"
    );

    // Allowlist plus a partial tail, on the same remote block shape.
    let mut filtered = block.clone();
    let last = filtered.row_groups.len() - 1;
    filtered.row_groups[last].start_offset = 1;
    filtered.row_groups[last].variant_count -= 1;
    filtered.total_variants -= 1;
    let allow = Arc::new({
        let mut ids = AHashSet::new();
        ids.insert(Arc::<str>::from(fixture.ids[0].as_str()));
        ids.insert(Arc::<str>::from(fixture.ids[fixture.ids.len() / 2].as_str()));
        ids.insert(Arc::<str>::from(fixture.ids[fixture.ids.len() - 1].as_str()));
        ids
    });
    for segment in &mut filtered.row_groups {
        segment.metadata.row_filter_ids = Some(RowGroupIdFilter {
            ids: Arc::clone(&allow),
            offsets_count_selected: false,
        });
    }
    let expected = two_pass(&filtered, IdentityColumns::LocusAndAlleles);
    let filtered_combined = ParquetGenotypeRepository::process_block_with_identities_from_metadata(
        &filtered,
        IdentityColumns::LocusAndAlleles,
        true,
    )
    .expect("filtered combined read");
    assert_genotypes_match(&expected.0, &filtered_combined.0);
    assert_identities_match(&expected.1, &filtered_combined.1);
    assert!(
        filtered_combined.0.len() < two_pass_genotypes.len(),
        "allowlist plus partial tail must drop rows"
    );
}

/// Holds a bounded column-chunk GET until `needed` such ranges are in
/// flight, then releases them. Footer suffix reads are not counted: with
/// the test runtime at 2 workers, two segments' footers alone reach N=2
/// and would release the hold before any column chunk.
#[derive(Debug)]
struct HeldUntilNGets {
    inner: Arc<dyn ObjectStore>,
    needed: usize,
    inflight: std::sync::atomic::AtomicUsize,
    peak: std::sync::atomic::AtomicUsize,
    release: std::sync::atomic::AtomicBool,
}

impl HeldUntilNGets {
    fn wrap(inner: Arc<dyn ObjectStore>, needed: usize) -> Arc<Self> {
        Arc::new(Self {
            inner,
            needed,
            inflight: std::sync::atomic::AtomicUsize::new(0),
            peak: std::sync::atomic::AtomicUsize::new(0),
            release: std::sync::atomic::AtomicBool::new(false),
        })
    }

    fn as_store(self: &Arc<Self>) -> Arc<dyn ObjectStore> {
        Arc::clone(self) as Arc<dyn ObjectStore>
    }

    fn note_peak(&self, n: usize) {
        self.peak.fetch_max(n, std::sync::atomic::Ordering::SeqCst);
    }
}

impl std::fmt::Display for HeldUntilNGets {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HeldUntilNGets({})", self.needed)
    }
}

#[async_trait::async_trait]
impl ObjectStore for HeldUntilNGets {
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
        let holds = matches!(options.range, Some(GetRange::Bounded(_)));
        if !holds {
            return self.inner.get_opts(location, options).await;
        }
        let n = self
            .inflight
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            + 1;
        self.note_peak(n);
        if n >= self.needed {
            self.release
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
        while !self.release.load(std::sync::atomic::Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
        let result = self.inner.get_opts(location, options).await;
        self.inflight
            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        result
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, ObjectStoreResult<ObjectPath>>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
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

fn fresh_memory_store(fixture: &StagedDataset) -> Arc<InMemory> {
    let memory = Arc::new(InMemory::new());
    for (path, bytes) in &fixture.objects {
        ensure_object_store_runtime()
            .block_on(memory.put(&ObjectPath::from(path.clone()), bytes.clone().into()))
            .expect("stage held-store object");
    }
    memory
}

fn retarget(block: &BlockMetadata, store: Arc<dyn ObjectStore>) -> BlockMetadata {
    let mut block = block.clone();
    for segment in &mut block.row_groups {
        segment.metadata.store = Some(Arc::clone(&store));
        // Keep the footer plan_blocks already loaded. Clearing it makes
        // each segment re-fetch a suffix, and two of those reach N=2
        // before any column chunk.
    }
    block
}

fn spawn_read(
    pool: rayon::ThreadPool,
    block: BlockMetadata,
    fan_out: bool,
) -> std::sync::mpsc::Receiver<Result<usize, String>> {
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        pool.install(move || {
            let result = ParquetGenotypeRepository::process_block_with_identities_from_metadata(
                &block,
                IdentityColumns::Locus,
                fan_out,
            );
            let _ = done_tx.send(
                result
                    .map(|(rows, _)| rows.len())
                    .map_err(|err| err.to_string()),
            );
        });
    });
    done_rx
}

/// `fan_out: true` inside an N-thread install reaches N in-flight
/// column-chunk GETs. `fan_out: false` on the same store never does,
/// including when the caller is already inside a rayon pool. One segment
/// cannot release an N=2 hold; a third segment is not required.
#[test]
fn fan_out_reaches_n_inflight_gets_and_serial_does_not() {
    let _guard = DECODE_LOCK.lock().expect("decode lock");
    const N: usize = 2;
    let fixture = stage_dense_dataset(8, 4, 1);
    let planned = remote_block(&fixture, 12);
    assert!(
        planned.row_groups.len() >= 2,
        "fan-out needs two segments, not three"
    );
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(N)
        .build()
        .expect("install pool");

    let held = HeldUntilNGets::wrap(fresh_memory_store(&fixture), N);
    let fan_out_block = retarget(&planned, held.as_store());
    let rows = pool.install(|| {
        ParquetGenotypeRepository::process_block_with_identities_from_metadata(
            &fan_out_block,
            IdentityColumns::Locus,
            true,
        )
        .map(|(genotypes, _)| genotypes.len())
        .map_err(|err| err.to_string())
    });
    let rows = rows.expect("fan_out read");
    assert!(rows > 0, "fan_out read returned no rows");
    assert!(
        held.peak.load(std::sync::atomic::Ordering::SeqCst) >= N,
        "fan_out must overlap N bounded column-chunk GETs, not footer suffixes"
    );

    let one_segment = {
        let mut block = planned.clone();
        block.row_groups.truncate(1);
        block.total_variants = block.row_groups[0].variant_count;
        block
    };
    let held_one = HeldUntilNGets::wrap(fresh_memory_store(&fixture), N);
    let pool_one = rayon::ThreadPoolBuilder::new()
        .num_threads(N)
        .build()
        .expect("one-segment pool");
    let done_rx = spawn_read(pool_one, retarget(&one_segment, held_one.as_store()), true);
    assert!(
        done_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .is_err(),
        "one segment must not release an N=2 column-chunk hold"
    );
    assert!(
        held_one.peak.load(std::sync::atomic::Ordering::SeqCst) < N,
        "one segment's peak column-chunk GETs must stay below N"
    );

    let held_serial = HeldUntilNGets::wrap(fresh_memory_store(&fixture), N);
    let pool_serial = rayon::ThreadPoolBuilder::new()
        .num_threads(N)
        .build()
        .expect("serial pool");
    let done_rx = spawn_read(
        pool_serial,
        retarget(&planned, held_serial.as_store()),
        false,
    );
    assert!(
        done_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .is_err(),
        "fan_out false must not reach N in-flight column-chunk GETs, even inside a pool"
    );
    assert!(
        held_serial.peak.load(std::sync::atomic::Ordering::SeqCst) < N,
        "serial peak column-chunk GETs must stay below N"
    );
}

