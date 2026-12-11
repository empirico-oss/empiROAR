//! Composition-root storage-policy acceptance tests for genotype-io's
//! public SDK surface.
//!
//! This crate's roar reads take no budget of their own. Policy is accepted once at a composition root
//! (`configure_storage_policy`), and every remote path consumes the
//! accepted policy lazily — no genotype-io API selects or installs a
//! budget of its own. This binary is its own integration-test process
//! (the same isolation rule the storage lifecycle suites apply) and runs
//! one serial test against the real process-global owner:
//!
//! - **local setup-free** — the budget-free dataset/loader/source opens
//!   and a full local burden aggregation all succeed with *nothing*
//!   accepted and no runtime constructed; no dummy budget argument
//!   exists to pass;
//! - **unconfigured remote direct paths fail before side effects** —
//!   every budget-free remote open and the budget-free burden
//!   aggregation fail with the named `PolicyNotAccepted` diagnosis
//!   (naming the composition-root remedy) rather than the empty-bucket
//!   store error, proving the refusal happens before any store/client
//!   construction, and leave the owner `Unconfigured`;
//! - an **externally supplied object store** rides the same lazy owner:
//!   an unconfigured download fails `PolicyNotAccepted` with the store
//!   observing zero requests;
//! - after the test's own composition root **accepts a policy**, the
//!   same remote open proceeds past the owner and dies on the named
//!   empty-bucket store error, with the runtime built lazily from the
//!   accepted policy (`RuntimeAvailable`).
//!
//! Every remote step uses an empty-bucket `gs://` URI: the owner check
//! precedes store construction, and the empty bucket fails construction
//! with a named error before any request is issued, so the whole test is
//! hermetic (no credentials, no network).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use empiroar_settings::{Source, Sourced};
use empiroar_storage::{
    configure_storage_policy, storage_runtime_state, StorageRuntimeState, StorageWorkers, WriteMode,
};

use empiroar_genotype_io::agg_burdens::process_gene_burdens;
use empiroar_genotype_io::genetic_entity_repo::{ParquetFileLoader, ParquetGenotypeRepository};
use empiroar_genotype_io::parquet_utils::RoarGenotypeSource;

/// A remote root that fails store construction with a named error after
/// the owner has accepted a policy: an empty `gs` bucket.
const REMOTE_ROOT: &str = "gs:///missing-bucket/dataset.roar";

/// A budget request shaped like the resolver's `runtime.storage_workers`
/// output, so the accepted record is exactly what an entry point would
/// have accepted.
fn settings_budget(count: u32, source: Source) -> StorageWorkers {
    StorageWorkers::from_settings(&Sourced::new(count, source))
}

/// The named missing-setup diagnosis: the message names the
/// composition-root remedy and never falls back to a default runtime.
fn assert_policy_not_accepted(error: &dyn std::error::Error, site: &str) {
    let message = error.to_string();
    assert!(
        message.contains("storage policy not accepted"),
        "{site} fails with the named missing-policy diagnosis: {message}"
    );
    assert!(
        message.contains("configure_storage_policy"),
        "{site} names the composition-root remedy: {message}"
    );
    assert!(
        !message.contains("Missing bucket"),
        "{site} is refused before store construction, so the empty-bucket \
         store error must not surface: {message}"
    );
}

/// `expect_err` needs the Ok type to be `Debug`, and the loader/repository
/// types are deliberately not (they hold parquet state with no useful
/// rendering), so errors are extracted by matching — the same shape the
/// storage lifecycle suite uses where it cannot `expect_err` either.
fn failure<T>(
    result: Result<T, Box<dyn std::error::Error>>,
    what: &str,
) -> Box<dyn std::error::Error> {
    match result {
        Ok(_) => panic!("{what} must fail"),
        Err(e) => e,
    }
}

/// The owner must still be `Unconfigured`: nothing the failed step did may
/// accept a policy or build a runtime.
fn assert_owner_unconfigured(site: &str) {
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::Unconfigured,
        "{site} must leave the owner unconfigured"
    );
}

/// Build a tiny local roar dataset: the same fixture shape the in-crate
/// suites use, sized so the burden aggregation has real member variants
/// to fold when run locally.
fn build_local_dataset(dir: &std::path::Path) -> String {
    use empiroar_core::genetic_utils::ETXRoaringGenotype;

    let sample_ids: Vec<String> = (0..6).map(|i| format!("s{i}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> = (0..4)
        .map(|v| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 1000 + v));
            for s in 0..6 {
                if (s + v) % 2 == 0 {
                    g.hets.add(s as u32);
                }
            }
            g
        })
        .collect();
    let path = dir.join("local.roar");
    let path_str = path.to_str().expect("fixture path is UTF-8").to_string();
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(&path_str)
        .description("genotype-io storage-policy fixture")
        .rows_per_batch(2)
        .batches_per_file(1)
        .build()
        .expect("fixture dataset builds");
    path_str
}

/// Write a burden-definition parquet with one mask over one variant id:
/// the smallest definitions file `process_gene_burdens` accepts, with the
/// member present in the local fixture dataset so the local aggregation
/// run folds a real burden.
fn write_burden_definitions(path: &std::path::Path) {
    use arrow::array::{ArrayRef, Float64Array, ListArray, StringArray};
    use arrow::buffer::OffsetBuffer;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use std::sync::Arc;

    let schema = Arc::new(Schema::new(vec![
        Field::new("gene", DataType::Utf8, false),
        Field::new("burden_id", DataType::Utf8, false),
        Field::new("transcript_id", DataType::Utf8, false),
        Field::new("freq", DataType::Float64, false),
        Field::new(
            "burden_positions_list",
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, false))),
            false,
        ),
    ]));

    let members: Vec<&str> = vec!["chr1:1000:A:G"];
    let offsets: Vec<i32> = vec![0, members.len() as i32];
    let positions = ListArray::try_new(
        Arc::new(Field::new("item", DataType::Utf8, false)),
        OffsetBuffer::new(offsets.into()),
        Arc::new(StringArray::from(members)),
        None,
    )
    .expect("positions list");

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["GENE1"])) as ArrayRef,
            Arc::new(StringArray::from(vec!["MASK"])) as ArrayRef,
            Arc::new(StringArray::from(vec!["TX"])) as ArrayRef,
            Arc::new(Float64Array::from(vec![0.01])) as ArrayRef,
            Arc::new(positions) as ArrayRef,
        ],
    )
    .expect("fixture batch");

    let file = std::fs::File::create(path).expect("fixture file");
    let mut writer = parquet::arrow::arrow_writer::ArrowWriter::try_new(file, schema, None)
        .expect("fixture writer");
    writer.write(&batch).expect("fixture batch writes");
    writer.close().expect("fixture parquet closes");
}

/// An object store that counts every request that reaches it, so a refusal
/// that happens *before* store I/O is observable as a zero count — the
/// externally-supplied-store form of the no-side-effects ordering proof.
/// The counting wraps a working in-memory store (the same
/// `RecordingObjectStore` delegation shape the in-crate remote tests use)
/// so a configured follow-up request would be servable, not just counted.
#[derive(Debug)]
struct CountingStore {
    inner: object_store::memory::InMemory,
    requests: AtomicUsize,
}

impl CountingStore {
    fn new() -> Self {
        Self {
            inner: object_store::memory::InMemory::new(),
            requests: AtomicUsize::new(0),
        }
    }
}

impl std::fmt::Display for CountingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CountingStore")
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for CountingStore {
    async fn put_opts(
        &self,
        location: &object_store::path::Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.requests.fetch_add(1, Ordering::SeqCst);
        self.inner.put_opts(location, payload, opts).await
    }
    async fn put_multipart_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.requests.fetch_add(1, Ordering::SeqCst);
        self.inner.put_multipart_opts(location, opts).await
    }
    async fn get_opts(
        &self,
        location: &object_store::path::Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        self.requests.fetch_add(1, Ordering::SeqCst);
        self.inner.get_opts(location, options).await
    }
    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<
            'static,
            object_store::Result<object_store::path::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>> {
        self.requests.fetch_add(1, Ordering::SeqCst);
        self.inner.delete_stream(locations)
    }
    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.requests.fetch_add(1, Ordering::SeqCst);
        self.inner.list(prefix)
    }
    async fn list_with_delimiter(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.requests.fetch_add(1, Ordering::SeqCst);
        self.inner.list_with_delimiter(prefix).await
    }
    async fn copy_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        options: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.requests.fetch_add(1, Ordering::SeqCst);
        self.inner.copy_opts(from, to, options).await
    }
}

#[test]
fn genotype_io_remote_paths_consume_the_accepted_policy() {
    let tmp = tempfile::tempdir().expect("fixture tempdir");
    let dataset = build_local_dataset(tmp.path());

    let selected = settings_budget(
        5,
        Source::Env {
            name: "EMPIROAR_STORAGE_WORKERS",
        },
    );

    // ------------------------------------------------------------------
    // Local setup-free: the budget-free forms open a local dataset, a
    // local loader root, and a streaming source, and a full local burden
    // aggregation runs end-to-end — all with nothing accepted and no
    // runtime constructed. There is no budget argument to pass and no
    // dummy value an ordinary local caller needs.
    // ------------------------------------------------------------------
    let repo = ParquetGenotypeRepository::new(&dataset).expect("local open");
    let _total = repo.metadata.total_entity_count;
    let _loader = ParquetFileLoader::from_root_path(&dataset).expect("local loader root opens");
    let _source = RoarGenotypeSource::new(&dataset, 4).expect("local source opens");

    let burden_defs = tmp.path().join("burdens.parquet");
    write_burden_definitions(&burden_defs);
    let local_output = tmp.path().join("burden_out");
    let summary = process_gene_burdens(
        &dataset,
        burden_defs.to_str().expect("utf8 burden path"),
        local_output.to_str().expect("utf8 output path"),
        0,
        WriteMode::ErrorIfExists,
    )
    .expect("local burden aggregation runs without any storage setup");
    assert_eq!(summary.definitions_loaded, 1);
    assert_eq!(summary.burdens_written, 1);
    assert_eq!(summary.sample_count, 6);
    assert_owner_unconfigured("the local budget-free opens and aggregation");

    // ------------------------------------------------------------------
    // Unconfigured remote direct paths: every budget-free remote open
    // fails with the named PolicyNotAccepted diagnosis — naming the
    // composition-root remedy — before any store is constructed (the
    // empty-bucket store error must not surface), and installs nothing.
    // ------------------------------------------------------------------
    let error = failure(
        ParquetGenotypeRepository::new(REMOTE_ROOT),
        "a remote repo open with nothing accepted",
    );
    assert_policy_not_accepted(&*error, "the remote repo open");

    let error = failure(
        ParquetFileLoader::from_root_path(REMOTE_ROOT),
        "a remote loader with nothing accepted",
    );
    assert_policy_not_accepted(&*error, "the remote loader open");

    let error = failure(
        RoarGenotypeSource::new(REMOTE_ROOT, 64),
        "a remote streaming source with nothing accepted",
    );
    assert_policy_not_accepted(&*error, "the remote streaming source open");

    let remote_output = tmp.path().join("burden_out_remote");
    let error = process_gene_burdens(
        REMOTE_ROOT,
        burden_defs.to_str().expect("utf8 burden path"),
        remote_output.to_str().expect("utf8 output path"),
        0,
        WriteMode::ErrorIfExists,
    )
    .expect_err("an unconfigured remote burden aggregation must fail");
    assert_policy_not_accepted(&*error, "the remote burden aggregation");

    assert_owner_unconfigured("the refused budget-free remote opens");

    // ------------------------------------------------------------------
    // An externally supplied object store rides the same lazy owner: the
    // download behind `open_builder` acquires the runtime before any
    // request, so an unconfigured process fails PolicyNotAccepted with
    // the store observing zero requests.
    // ------------------------------------------------------------------
    let counting = Arc::new(CountingStore::new());
    let loader = ParquetFileLoader::new_remote(counting.clone());
    let error = failure(
        loader.open_builder("some.parquet"),
        "an unconfigured external store",
    );
    assert_policy_not_accepted(&*error, "the externally supplied store's download");
    assert_eq!(
        counting.requests.load(Ordering::SeqCst),
        0,
        "the externally supplied store must observe no requests while the \
         policy is unaccepted"
    );
    assert_owner_unconfigured("the externally supplied store's refused download");

    // ------------------------------------------------------------------
    // Composition-root acceptance: this test is the process's composition
    // root, so it accepts the selected budget once — creating no runtime
    // by itself — and the same remote open then proceeds past the owner
    // and dies on the named empty-bucket store error, with the runtime
    // built lazily from the accepted policy.
    // ------------------------------------------------------------------
    configure_storage_policy(&selected).expect("the composition root accepts the policy");
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::AcceptedOnly(selected.clone()),
        "acceptance alone must not construct the runtime"
    );

    let error = failure(
        ParquetGenotypeRepository::new(REMOTE_ROOT),
        "the remote repo open under the accepted policy",
    );
    let message = error.to_string();
    assert!(
        message.contains("Missing bucket"),
        "under the accepted policy the remote open proceeds to the named \
         empty-bucket store error: {message}"
    );
    assert!(
        !message.contains("storage policy not accepted"),
        "a configured remote open is not a policy refusal: {message}"
    );
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected.clone()),
        "the first remote acquisition builds the runtime from the accepted policy"
    );

    // The refused steps left the accepted record untouched: the first
    // accepted policy and its provenance survive.
    assert_eq!(
        storage_runtime_state(),
        StorageRuntimeState::RuntimeAvailable(selected),
        "the accepted record keeps the composition root's policy and provenance"
    );
}
