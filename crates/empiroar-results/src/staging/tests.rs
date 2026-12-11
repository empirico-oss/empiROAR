use std::error::Error;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Mutex};

use arrow::array::ArrayRef;
use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;

use super::*;
use crate::test_record::TestRecord;
use empiroar_core::cancel::{self, Cancelled, CANCELLED_MESSAGE};
use empiroar_storage::{partition_columns, InMemoryStorageBackend, LocalStorageBackend};
use parquet::basic::ZstdLevel;
use std::sync::atomic::AtomicUsize;
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::Condvar;
use std::time::Duration;
use tempfile::TempDir;

const CANCEL_CHILD: &str = "EMPIROAR_RESULTS_CANCEL_CHILD";

fn isolate_global_cancellation_test(test_name: &str) -> bool {
    if std::env::var_os(CANCEL_CHILD).is_some() {
        return false;
    }
    // libtest uses the module path without the crate-name prefix.
    let (_, module) = module_path!().split_once("::").unwrap();
    let qualified_name = format!("{module}::{test_name}");
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &qualified_name, "--nocapture", "--color=never"])
        .env(CANCEL_CHILD, "1")
        .output()
        .expect("global cancellation child test must start");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success()
            && stdout
                .lines()
                .any(|line| line.starts_with("test result: ok. 1 passed;")),
        "global cancellation child must run exactly {qualified_name}:\n{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr),
    );
    true
}

struct ResetGlobalCancellation;

impl Drop for ResetGlobalCancellation {
    fn drop(&mut self) {
        cancel::reset_cancel();
    }
}

const TEST_COMPACTION_WORKERS: usize = 4;

fn make_partition_config() -> PartitionConfig {
    PartitionConfig::new(TestRecord::table(&[
        partition_columns::SAMPLE_SET_ID,
        partition_columns::PHENOTYPE_ID,
        partition_columns::CHROM,
    ]))
    .expect("the canonical three-level GWAS-shaped partition set")
}

/// Every `.parquet` file under `root`, recursively. Staged files live under a
/// run/process/partition path this test does not need to reconstruct.
fn walk_parquet_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(root) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            out.extend(walk_parquet_files(&path));
        } else if path.extension().is_some_and(|e| e == "parquet") {
            out.push(path);
        }
    }
    out
}

/// Block until the background writer has *finished* writing at least
/// `expected` staged files.
///
/// `store_batch` returns as soon as the write is queued. Mid-run compaction
/// that runs before the writer publishes sees an empty partition directory
/// and no-ops, so tests that assert on a compaction *before* `finalize`
/// wait here. `staged_files_written` is incremented only after the staged
/// parquet is renamed into place, which is a happens-after edge on a
/// complete, readable file. Finalize joins the writer thread itself.
fn wait_for_staged_files(repo: &StagingResultsRepository<TestRecord>, expected: u64) {
    for _ in 0..200 {
        if repo.finalize_profile().staged_files_written >= expected {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    panic!(
        "background writer did not complete {} staged file(s) within 2s (saw {})",
        expected,
        repo.finalize_profile().staged_files_written
    );
}

fn read_leaf_positions(final_dir: &Path, partition_key: &str, leaf_name: &str) -> Vec<u32> {
    use arrow::array::Array;
    let path = final_dir.join(partition_key).join(leaf_name);
    assert!(
        path.exists(),
        "expected leaf {} at {}",
        leaf_name,
        path.display()
    );
    let file = std::fs::File::open(&path).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap();
    let mut out = Vec::new();
    for batch in reader {
        let batch = batch.unwrap();
        let idx = batch.schema().index_of("position").unwrap();
        let arr = batch
            .column(idx)
            .as_any()
            .downcast_ref::<arrow::array::UInt32Array>()
            .expect("position column is UInt32");
        for i in 0..arr.len() {
            out.push(arr.value(i));
        }
    }
    out
}

/// The default-constructed repository publishes `data.parquet`; callers
/// asserting on that layout keep reading it by name.
fn read_partition_positions(final_dir: &Path, partition_key: &str) -> Vec<u32> {
    read_leaf_positions(final_dir, partition_key, "data.parquet")
}

fn count_partition_rows(final_dir: &Path, partition_key: &str) -> usize {
    read_partition_positions(final_dir, partition_key).len()
}

fn memory_partition_positions(storage: &InMemoryStorageBackend, path: &str) -> Vec<u32> {
    use arrow::array::Array;
    let bytes = storage.read_file(path).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes))
        .unwrap()
        .build()
        .unwrap();
    let mut out = Vec::new();
    for batch in reader {
        let batch = batch.unwrap();
        let idx = batch.schema().index_of("position").unwrap();
        let arr = batch
            .column(idx)
            .as_any()
            .downcast_ref::<arrow::array::UInt32Array>()
            .expect("position column is UInt32");
        for i in 0..arr.len() {
            out.push(arr.value(i));
        }
    }
    out
}

/// Write a `data.parquet` into a partition's final directory using a
/// schema that deliberately diverges from `TestRecord::schema()` (here
/// `position` is Int64 instead of the canonical UInt32). Used to exercise
/// the re-compaction cast path.
fn seed_divergent_final_file(final_dir: &Path, partition_key: &str, positions: &[i64]) {
    use arrow::array::{Int64Builder, StringBuilder};
    use arrow::datatypes::{DataType, Field, Schema};

    let divergent_schema = Arc::new(Schema::new(vec![
        Field::new(partition_columns::PHENOTYPE_ID, DataType::Utf8, false),
        Field::new(partition_columns::SAMPLE_SET_ID, DataType::Utf8, false),
        Field::new(partition_columns::CHROM, DataType::Utf8, false),
        Field::new("position", DataType::Int64, false),
    ]));

    let mut phenotype = StringBuilder::new();
    let mut sample_set = StringBuilder::new();
    let mut chrom = StringBuilder::new();
    let mut position = Int64Builder::new();
    for p in positions {
        phenotype.append_value("pheno1");
        sample_set.append_value("eur");
        chrom.append_value("chr1");
        position.append_value(*p);
    }
    let batch = RecordBatch::try_new(
        divergent_schema.clone(),
        vec![
            Arc::new(phenotype.finish()),
            Arc::new(sample_set.finish()),
            Arc::new(chrom.finish()),
            Arc::new(position.finish()),
        ],
    )
    .unwrap();

    let partition_dir = final_dir.join(partition_key);
    std::fs::create_dir_all(&partition_dir).unwrap();
    let file = std::fs::File::create(partition_dir.join("data.parquet")).unwrap();
    let mut writer = ArrowWriter::try_new(file, divergent_schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

/// Write a `data.parquet` into a partition's final directory that is
/// MISSING the canonical `position` column, to exercise the cast path's
/// behavior when an existing file lacks a canonical column.
fn seed_final_file_missing_column(final_dir: &Path, partition_key: &str) {
    use arrow::array::StringBuilder;
    use arrow::datatypes::{DataType, Field, Schema};

    let partial_schema = Arc::new(Schema::new(vec![
        Field::new(partition_columns::PHENOTYPE_ID, DataType::Utf8, false),
        Field::new(partition_columns::SAMPLE_SET_ID, DataType::Utf8, false),
        Field::new(partition_columns::CHROM, DataType::Utf8, false),
    ]));

    let mut phenotype = StringBuilder::new();
    let mut sample_set = StringBuilder::new();
    let mut chrom = StringBuilder::new();
    phenotype.append_value("pheno1");
    sample_set.append_value("eur");
    chrom.append_value("chr1");
    let batch = RecordBatch::try_new(
        partial_schema.clone(),
        vec![
            Arc::new(phenotype.finish()),
            Arc::new(sample_set.finish()),
            Arc::new(chrom.finish()),
        ],
    )
    .unwrap();

    let partition_dir = final_dir.join(partition_key);
    std::fs::create_dir_all(&partition_dir).unwrap();
    let file = std::fs::File::create(partition_dir.join("data.parquet")).unwrap();
    let mut writer = ArrowWriter::try_new(file, partial_schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

#[derive(Clone)]
struct BlockingRecord {
    inner: TestRecord,
    gate: Option<Arc<(Mutex<bool>, Condvar)>>,
    started: Option<Sender<()>>,
}

impl BlockingRecord {
    fn new(position: u32) -> Self {
        Self {
            inner: TestRecord::new("pheno1", "eur", "chr1", position),
            gate: None,
            started: None,
        }
    }

    fn blocked(position: u32, gate: Arc<(Mutex<bool>, Condvar)>, started: Sender<()>) -> Self {
        Self {
            inner: TestRecord::new("pheno1", "eur", "chr1", position),
            gate: Some(gate),
            started: Some(started),
        }
    }
}

impl ArrowResultRecord for BlockingRecord {
    fn schema() -> Arc<Schema> {
        TestRecord::schema()
    }

    fn writer_props() -> WriterProperties {
        TestRecord::writer_props()
    }

    fn populate_record_batch(
        records: &[Self],
        schema: &Schema,
    ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
        if let Some(first) = records.first() {
            if let Some(started) = &first.started {
                let _ = started.send(());
            }
            if let Some(gate) = &first.gate {
                let (lock, cvar) = &**gate;
                let mut released = lock.lock().unwrap();
                while !*released {
                    released = cvar.wait(released).unwrap();
                }
            }
        }
        let inner = records.iter().map(|r| r.inner.clone()).collect::<Vec<_>>();
        TestRecord::populate_record_batch(&inner, schema)
    }

    fn partition_value(&self, column: &str) -> Option<&str> {
        self.inner.partition_value(column)
    }
}

#[derive(Default)]
struct BlockingUploadStorage {
    inner: InMemoryStorageBackend,
    upload_pause: Mutex<Option<StoragePause>>,
    before_image_pause: Mutex<Option<StoragePause>>,
    fail_upload_after_write: AtomicBool,
    fail_remove_path: Mutex<Option<String>>,
    write_invocations: AtomicUsize,
    disable_exact_removal: bool,
}

impl BlockingUploadStorage {
    fn pause_next_upload(&self) -> (mpsc::Receiver<()>, Sender<()>) {
        let (pause, entered, resume) = StoragePause::pair();
        assert!(self.upload_pause.lock().unwrap().replace(pause).is_none());
        (entered, resume)
    }
}

/// A one-shot rendezvous inside a storage operation. Dropping the test's
/// release sender also unblocks the worker if a test unwinds.
struct StoragePause {
    reached: Sender<()>,
    release: mpsc::Receiver<()>,
}

impl StoragePause {
    fn pair() -> (Self, mpsc::Receiver<()>, Sender<()>) {
        let (reached, entered) = mpsc::channel();
        let (resume, release) = mpsc::channel();
        (Self { reached, release }, entered, resume)
    }

    fn block(self) {
        let _ = self.reached.send(());
        assert_ne!(
            self.release.recv_timeout(Duration::from_secs(5)),
            Err(RecvTimeoutError::Timeout),
            "test did not release the blocked storage operation"
        );
    }
}

fn await_condition(description: &str, mut ready: impl FnMut() -> bool) {
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while !ready() {
        assert!(std::time::Instant::now() < deadline, "{description}");
        std::thread::yield_now();
    }
}

impl StorageBackend for BlockingUploadStorage {
    fn exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        self.inner.exists(path)
    }

    fn list_directory(&self, path: &str) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
        self.inner.list_directory(path)
    }

    fn is_directory(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        self.inner.is_directory(path)
    }

    fn create_dir_all(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.inner.create_dir_all(path)
    }

    fn remove_dir_all(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.inner
            .remove_dir_all(&format!("{}/", path.trim_end_matches('/')))
    }

    fn remove_file(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
        if self.fail_remove_path.lock().unwrap().as_deref() == Some(path) {
            return Err("induced rollback failure".into());
        }
        self.inner.remove_file(path)
    }

    fn supports_exact_file_removal(&self) -> bool {
        !self.disable_exact_removal
    }

    fn write_file(&self, path: &str, data: Vec<u8>) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.inner.write_file(path, data)
    }

    fn read_file(&self, path: &str) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
        self.inner.read_file(path)
    }

    fn copy_file_to_local(
        &self,
        source_path: &str,
        destination_path: &Path,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.inner
            .copy_file_to_local(source_path, destination_path)?;
        let pause = self.before_image_pause.lock().unwrap().take();
        if let Some(pause) = pause {
            pause.block();
        }
        Ok(())
    }

    fn copy_file_from_local(
        &self,
        source_path: &Path,
        destination_path: &str,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.write_invocations.fetch_add(1, Ordering::Relaxed);
        self.inner
            .copy_file_from_local(source_path, destination_path)?;
        let pause = self.upload_pause.lock().unwrap().take();
        if let Some(pause) = pause {
            pause.block();
        }
        if self.fail_upload_after_write.swap(false, Ordering::Relaxed) {
            return Err("induced ambiguous upload failure".into());
        }
        Ok(())
    }

    fn file_exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        self.inner.file_exists(path)
    }

    fn has_parquet_files(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        self.inner.has_parquet_files(path)
    }

    fn join_path(&self, base: &str, component: &str) -> String {
        self.inner.join_path(base, component)
    }

    fn list_all_objects_with_prefix(
        &self,
        prefix: &str,
    ) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
        self.inner.list_all_objects_with_prefix(prefix)
    }
}

struct SlowDropRecord {
    inner: TestRecord,
    gate: Option<Arc<(Mutex<bool>, Condvar)>>,
    drop_gate: Option<Arc<(Mutex<bool>, Condvar)>>,
    started: Option<Sender<()>>,
    dropped: Sender<()>,
    slow_drop: bool,
}

impl SlowDropRecord {
    fn queued(position: u32, dropped: Sender<()>, drop_gate: Arc<(Mutex<bool>, Condvar)>) -> Self {
        Self {
            inner: TestRecord::new("pheno1", "eur", "chr1", position),
            gate: None,
            drop_gate: Some(drop_gate),
            started: None,
            dropped,
            slow_drop: false,
        }
    }

    fn blocked(
        dropped: Sender<()>,
        gate: Arc<(Mutex<bool>, Condvar)>,
        started: Sender<()>,
    ) -> Self {
        Self {
            inner: TestRecord::new("pheno1", "eur", "chr1", 0),
            gate: Some(gate),
            drop_gate: None,
            started: Some(started),
            dropped,
            slow_drop: false,
        }
    }
}

impl Clone for SlowDropRecord {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            gate: self.gate.clone(),
            drop_gate: self.drop_gate.clone(),
            started: self.started.clone(),
            dropped: self.dropped.clone(),
            slow_drop: true,
        }
    }
}

impl Drop for SlowDropRecord {
    fn drop(&mut self) {
        if self.slow_drop {
            if let Some(gate) = &self.drop_gate {
                drop(
                    gate.1
                        .wait_timeout_while(
                            gate.0.lock().unwrap(),
                            Duration::from_secs(5),
                            |released| !*released,
                        )
                        .unwrap(),
                );
            }
            let _ = self.dropped.send(());
        }
    }
}

impl ArrowResultRecord for SlowDropRecord {
    fn schema() -> Arc<Schema> {
        TestRecord::schema()
    }

    fn writer_props() -> WriterProperties {
        TestRecord::writer_props()
    }

    fn populate_record_batch(
        records: &[Self],
        schema: &Schema,
    ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
        if let Some(first) = records.first() {
            if let Some(started) = &first.started {
                let _ = started.send(());
            }
            if let Some(gate) = &first.gate {
                let mut released = gate.0.lock().unwrap();
                while !*released {
                    released = gate.1.wait(released).unwrap();
                }
            }
        }
        let records = records.iter().map(|r| r.inner.clone()).collect::<Vec<_>>();
        TestRecord::populate_record_batch(&records, schema)
    }

    fn partition_value(&self, column: &str) -> Option<&str> {
        self.inner.partition_value(column)
    }
}

fn encoded_test_record(position: u32) -> Vec<u8> {
    let schema = TestRecord::schema();
    let batch = TestRecord::populate_record_batch(
        &[TestRecord::new("pheno1", "eur", "chr1", position)],
        &schema,
    )
    .unwrap();
    let mut bytes = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut bytes, schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    bytes
}

/// Record type that omits a configured partition column (returns `None`
/// for `phenotype_id`), used to prove that a missing configured column
/// errors at write time instead of routing into a `col=unknown` bucket.
#[derive(Debug, Clone)]
struct MissingColumnRecord {
    sample_set_id: String,
    chrom: String,
    position: u32,
}

impl ArrowResultRecord for MissingColumnRecord {
    fn schema() -> Arc<Schema> {
        TestRecord::schema()
    }

    fn writer_props() -> parquet::file::properties::WriterProperties {
        TestRecord::writer_props()
    }

    fn populate_record_batch(
        records: &[Self],
        schema: &Schema,
    ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
        let mapped: Vec<TestRecord> = records
            .iter()
            .map(|r| TestRecord::new("", &r.sample_set_id, &r.chrom, r.position))
            .collect();
        TestRecord::populate_record_batch(&mapped, schema)
    }

    fn partition_value(&self, column: &str) -> Option<&str> {
        match column {
            c if c == partition_columns::SAMPLE_SET_ID => Some(&self.sample_set_id),
            c if c == partition_columns::CHROM => Some(&self.chrom),
            _ => None,
        }
    }
}

/// A record that populates every partition column on *some* instances and
/// omits one on others, so a single batch can be partly routable.
///
/// `MissingColumnRecord` omits `phenotype_id` unconditionally, which means
/// every batch of it is uniform and takes the single-partition fast path. That
/// cannot exercise the case the fast path has to decline: a batch where only
/// *some* records are missing a value.
#[derive(Clone)]
struct PartlyMissingRecord {
    sample_set_id: String,
    phenotype_id: Option<String>,
    chrom: String,
    position: u32,
}

impl PartlyMissingRecord {
    fn routable(phenotype_id: &str) -> Self {
        Self {
            sample_set_id: "eur".to_string(),
            phenotype_id: Some(phenotype_id.to_string()),
            chrom: "chr1".to_string(),
            position: 1,
        }
    }

    fn missing_phenotype() -> Self {
        Self {
            sample_set_id: "eur".to_string(),
            phenotype_id: None,
            chrom: "chr1".to_string(),
            position: 2,
        }
    }
}

impl ArrowResultRecord for PartlyMissingRecord {
    fn schema() -> Arc<Schema> {
        TestRecord::schema()
    }

    fn writer_props() -> parquet::file::properties::WriterProperties {
        TestRecord::writer_props()
    }

    fn populate_record_batch(
        records: &[Self],
        schema: &Schema,
    ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
        let mapped: Vec<TestRecord> = records
            .iter()
            .map(|r| {
                TestRecord::new(
                    r.phenotype_id.as_deref().unwrap_or(""),
                    &r.sample_set_id,
                    &r.chrom,
                    r.position,
                )
            })
            .collect();
        TestRecord::populate_record_batch(&mapped, schema)
    }

    fn partition_value(&self, column: &str) -> Option<&str> {
        match column {
            c if c == partition_columns::SAMPLE_SET_ID => Some(&self.sample_set_id),
            c if c == partition_columns::PHENOTYPE_ID => self.phenotype_id.as_deref(),
            c if c == partition_columns::CHROM => Some(&self.chrom),
            _ => None,
        }
    }
}

include!("tests/cancel.rs");
include!("tests/journal.rs");
include!("tests/named_leaves.rs");
include!("tests/schema.rs");

#[test]
fn concurrent_store_batch_with_writer_pool_publishes_every_partition() {
    let temp_dir = TempDir::new().unwrap();
    let staging_dir = temp_dir.path().join("staging");
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();

    let repo = Arc::new(
        StagingResultsRepository::<TestRecord>::new_with_writer_pool(
            staging_dir.to_str().unwrap(),
            "writer-pool",
            final_dir.to_str().unwrap(),
            Arc::new(LocalStorageBackend::new()),
            make_partition_config(),
            TEST_COMPACTION_WORKERS,
            4,
        )
        .unwrap(),
    );

    let phenotypes = ["p1", "p2", "p3", "p4"];
    let rows_per_partition = 8u32;
    let barrier = Arc::new(Barrier::new(phenotypes.len()));
    let mut handles = Vec::new();
    for phenotype in phenotypes {
        let repo = Arc::clone(&repo);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            for position in 0..rows_per_partition {
                repo.store_batch(&[TestRecord::new(phenotype, "eur", "chr1", position)])
                    .unwrap();
            }
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }

    wait_for_staged_files(
        &repo,
        (phenotypes.len() as u64) * u64::from(rows_per_partition),
    );
    let staged = walk_parquet_files(&staging_dir);
    assert_eq!(staged.len(), phenotypes.len() * rows_per_partition as usize);
    for path in &staged {
        let name = path.file_name().unwrap().to_string_lossy();
        assert!(
            name.starts_with("batch-") && name.ends_with(".parquet") && !name.ends_with(".tmp"),
            "staged name must stay batch-{{num}}-{{process_id}}.parquet, got {name}"
        );
        assert!(
            std::fs::metadata(path).unwrap().len() > 0,
            "compaction must never observe a 0-byte parquet: {}",
            path.display()
        );
    }
    assert!(
        walk_tmp_siblings(&staging_dir).is_empty(),
        "a finished write leaves no .tmp sibling for the scan to mistake"
    );

    for phenotype in phenotypes {
        let key = format!("sample_set_id=eur/phenotype_id={phenotype}/chrom=chr1");
        repo.on_partition_complete(&key).unwrap();
    }
    repo.wait_for_compactions();

    for phenotype in phenotypes {
        let key = format!("sample_set_id=eur/phenotype_id={phenotype}/chrom=chr1");
        assert_eq!(
            count_partition_rows(&final_dir, &key),
            rows_per_partition as usize,
            "partition {key} must land every concurrently staged row"
        );
    }
    repo.finalize().unwrap();
}

fn local_repo(temp_dir: &TempDir, run_id: &str) -> StagingResultsRepository<TestRecord> {
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();
    StagingResultsRepository::<TestRecord>::new(
        temp_dir.path().join("staging").to_str().unwrap(),
        run_id,
        final_dir.to_str().unwrap(),
        Arc::new(LocalStorageBackend::new()),
        make_partition_config(),
        1,
    )
    .unwrap()
}

/// One writer publishes in order, so `kept` is on disk once `dropped`'s
/// writes are. Discarding `dropped` removes only its files; numbering, the
/// chromosome index, and the profile then count `kept` and the restaged
/// batch, and finalize publishes only those rows.
#[test]
fn discard_partition_removes_only_that_partition_and_its_counts() {
    let temp_dir = TempDir::new().unwrap();
    let repo = local_repo(&temp_dir, "discard");
    let kept = "sample_set_id=eur/phenotype_id=kept/chrom=chr1";
    let dropped = "sample_set_id=eur/phenotype_id=dropped/chrom=chr1";
    repo.store_batch(&[TestRecord::new("kept", "eur", "chr1", 1)])
        .unwrap();
    repo.store_batch(&[
        TestRecord::new("dropped", "eur", "chr1", 2),
        TestRecord::new("dropped", "eur", "chr1", 3),
    ])
    .unwrap();
    repo.store_batch(&[TestRecord::new("dropped", "eur", "chr1", 4)])
        .unwrap();

    repo.discard_partition(dropped).unwrap();

    let staged = repo.staging_dir().to_path_buf();
    assert!(walk_parquet_files(&staged.join(dropped)).is_empty());
    assert_eq!(walk_parquet_files(&staged.join(kept)).len(), 1);
    let profile = repo.finalize_profile();
    assert_eq!(
        (profile.staged_files_written, profile.staged_rows_written),
        (1, 1)
    );
    assert_eq!(
        repo.chromosome_partitions.lock().unwrap()["chr1"],
        HashSet::from([kept.to_string()])
    );

    repo.store_batch(&[TestRecord::new("dropped", "eur", "chr1", 5)])
        .unwrap();
    wait_for_staged_files(&repo, 2);
    let restaged = walk_parquet_files(&staged.join(dropped));
    assert_eq!(restaged.len(), 1);
    assert!(
        restaged[0]
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("batch-00000000-"),
        "numbering restarts after a discard: {restaged:?}"
    );
    repo.finalize().unwrap();
    let final_dir = temp_dir.path().join("final");
    assert_eq!(read_partition_positions(&final_dir, dropped), [5]);
    assert_eq!(read_partition_positions(&final_dir, kept), [1]);
}

fn gated_repo(temp_dir: &TempDir, run_id: &str) -> StagingResultsRepository<GatedRecord> {
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();
    StagingResultsRepository::<GatedRecord>::new_with_writer_pool(
        temp_dir.path().join("staging").to_str().unwrap(),
        run_id,
        final_dir.to_str().unwrap(),
        Arc::new(LocalStorageBackend::new()),
        make_partition_config(),
        1,
        2,
    )
    .unwrap()
}

/// The partition's only write is still encoding on a two-writer pool when
/// discard starts. Discard waits for that ticket, then deletes the file it
/// published; no `.parquet` or `.tmp` turns up afterwards.
#[test]
fn discard_partition_waits_for_an_in_flight_write_then_deletes_it() {
    let temp_dir = TempDir::new().unwrap();
    let gate = Arc::new(EncodeGate::default());
    let repo = Arc::new(gated_repo(&temp_dir, "discard-in-flight"));
    let key = "sample_set_id=eur/phenotype_id=dropped/chrom=chr1";
    repo.store_batch(&[gate.record("dropped", 1)]).unwrap();
    assert!(gate.wait_entered(1, Duration::from_secs(2)));

    let discarding = {
        let repo = Arc::clone(&repo);
        std::thread::spawn(move || repo.discard_partition(key).map_err(|e| e.to_string()))
    };
    std::thread::sleep(Duration::from_millis(50));
    assert!(
        !discarding.is_finished(),
        "discard must wait for the write still encoding"
    );
    gate.open();
    discarding
        .join()
        .unwrap()
        .expect("discard once the write publishes");

    std::thread::sleep(Duration::from_millis(50));
    let dir = repo.staging_dir().join(key);
    assert!(walk_parquet_files(&dir).is_empty(), "a late file survived");
    assert!(walk_tmp_siblings(&dir).is_empty());
    let profile = repo.finalize_profile();
    assert_eq!(
        (profile.staged_files_written, profile.staged_rows_written),
        (0, 0)
    );
}

/// The partition holds one published batch, and a second write is encoding
/// when discard starts. That encode then fails. Discard returns the writer
/// error and leaves the published batch in place.
#[test]
fn discard_partition_returns_a_writer_error_recorded_during_its_wait() {
    let temp_dir = TempDir::new().unwrap();
    let gate = Arc::new(EncodeGate::default());
    let repo = Arc::new(gated_repo(&temp_dir, "discard-writer-error"));
    let key = "sample_set_id=eur/phenotype_id=dropped/chrom=chr1";
    gate.release("dropped");
    repo.store_batch(&[gate.record("dropped", 1)]).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while repo.finalize_profile().staged_files_written < 1 {
        assert!(
            std::time::Instant::now() < deadline,
            "batch 1 never published"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    repo.store_batch(&[gate.refused_record("dropped", 2)])
        .unwrap();
    assert!(gate.wait_entered(2, Duration::from_secs(2)));

    let discarding = {
        let repo = Arc::clone(&repo);
        std::thread::spawn(move || repo.discard_partition(key).map_err(|e| e.to_string()))
    };
    std::thread::sleep(Duration::from_millis(50));
    assert!(!discarding.is_finished(), "discard must wait for ticket 2");
    gate.release("refused");
    let message = discarding
        .join()
        .unwrap()
        .expect_err("the failed encode must surface");
    assert!(
        message.contains("gated encode refused this batch"),
        "{message}"
    );
    assert_eq!(
        walk_parquet_files(&repo.staging_dir().join(key)).len(),
        1,
        "a failed discard must not delete staged batches"
    );
}

/// Other writes keep publishing for longer than the bound before this
/// partition's ticket does. Each publish is progress, so the wait succeeds.
#[test]
fn partition_wait_outlasts_its_bound_while_writes_keep_publishing() {
    let temp_dir = TempDir::new().unwrap();
    let repo = Arc::new(local_repo(&temp_dir, "progress"));
    let key = "sample_set_id=eur/phenotype_id=slow/chrom=chr1";
    repo.partition_admission
        .lock()
        .unwrap()
        .tickets
        .insert(key.to_string(), vec![1_000]);
    let bound = Duration::from_millis(200);
    let publisher = {
        let repo = Arc::clone(&repo);
        std::thread::spawn(move || {
            for ticket in 2_000..2_010 {
                std::thread::sleep(bound / 4);
                repo.finalize_profile.lock().unwrap().note_published(ticket);
            }
            repo.finalize_profile.lock().unwrap().note_published(1_000);
        })
    };
    let started = std::time::Instant::now();
    repo.settle_partition_tickets(key, bound)
        .map(drop)
        .expect("publishing writes keep the wait open");
    assert!(started.elapsed() > 2 * bound, "{:?}", started.elapsed());
    publisher.join().unwrap();
}

/// No write publishes, so the wait fails once the bound passes.
#[test]
fn partition_wait_fails_after_its_bound_without_progress() {
    let temp_dir = TempDir::new().unwrap();
    let repo = local_repo(&temp_dir, "stalled");
    let key = "sample_set_id=eur/phenotype_id=stalled/chrom=chr1";
    repo.partition_admission
        .lock()
        .unwrap()
        .tickets
        .insert(key.to_string(), vec![1_000]);
    let message = repo
        .settle_partition_tickets(key, Duration::from_millis(50))
        .map(drop)
        .expect_err("a stalled writer must fail the wait")
        .to_string();
    assert!(message.contains("[1000]"), "{message}");
}

/// A dispatcher that drops a write records the writer error and then
/// retires the ticket. Both can land after the waiter's first error read,
/// so the ticket check passes, and the wait must still return the error
/// rather than let `on_partition_complete` compact a partition whose write
/// was dropped.
///
/// The waiter cannot be observed between its first error read and the
/// ticket check without a production hook, so this guard is probabilistic.
/// Each attempt holds the profile lock, so a waiter past its first read
/// blocks on the ticket check. The error and the retire land under that
/// lock. A waiter that read the error on its first check returns without
/// the lock, so one still running before the lock is released was parked
/// on the ticket check, or was descheduled for the whole grace period.
/// Every attempt must fail the wait, and at least one must have parked.
#[test]
fn partition_wait_rereads_writer_error_after_the_tickets_clear() {
    const ATTEMPTS: usize = 20;
    let mut parked = 0;
    for attempt in 0..ATTEMPTS {
        let (was_parked, outcome) = wait_with_error_recorded_under_the_profile_lock();
        let rendered = outcome.unwrap_or_else(|()| {
            panic!(
                "attempt {attempt} (parked: {was_parked}): an error recorded before the retire must fail the wait"
            )
        });
        assert!(
            rendered.contains("inbox closed before ticket 1"),
            "{rendered}"
        );
        parked += usize::from(was_parked);
    }
    assert!(
        parked > 0,
        "no attempt of {ATTEMPTS} parked the waiter on the ticket check, so the re-read was not exercised"
    );
}

/// One attempt on a fresh repository: hold the profile lock, start the
/// waiter on a single outstanding ticket, then record the writer error and
/// retire the ticket while the lock is still held. Returns whether the
/// waiter was still running when the lock was released, and the wait's
/// error, or `Err(())` if the wait succeeded.
fn wait_with_error_recorded_under_the_profile_lock() -> (bool, Result<String, ()>) {
    let temp_dir = TempDir::new().unwrap();
    let repo = local_repo(&temp_dir, "late-error");
    let key = "sample_set_id=eur/phenotype_id=late/chrom=chr1";
    let ticket = 1;
    repo.partition_admission
        .lock()
        .unwrap()
        .tickets
        .insert(key.to_string(), vec![ticket]);

    std::thread::scope(|scope| {
        let mut profile = repo.finalize_profile.lock().unwrap();
        let (started_tx, started_rx) = mpsc::channel();
        let repo = &repo;
        let waiter = scope.spawn(move || {
            started_tx.send(()).unwrap();
            repo.settle_partition_tickets(key, PARTITION_WAIT_BOUND)
                .map(drop)
                .map_err(|e| e.to_string())
        });
        started_rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(10));
        writer::record_writer_error(
            &repo.writer_error,
            format!("staging writer inbox closed before ticket {ticket} was published"),
        );
        profile.note_retired(ticket);
        std::thread::sleep(Duration::from_millis(10));
        let parked = !waiter.is_finished();
        drop(profile);
        let outcome = match waiter.join().unwrap() {
            Ok(()) => Err(()),
            Err(rendered) => Ok(rendered),
        };
        (parked, outcome)
    })
}

/// A later accepted write that finishes first must not close a missing
/// earlier ticket.
#[test]
fn published_tickets_ignores_a_later_published_ticket() {
    let mut profile = StagingFinalizeProfile::default();
    profile.note_published(2);
    assert!(!profile.published_tickets(&[1]));
    assert!(!profile.published_tickets(&[1, 2]));
    assert!(profile.published_tickets(&[2]));
    profile.note_published(1);
    assert!(profile.published_tickets(&[1, 2]));
}

/// Holds each staged encode of a phenotype until the test releases that
/// phenotype or opens the gate.
#[derive(Default)]
struct EncodeGate {
    state: Mutex<EncodeGateState>,
    changed: Condvar,
}

#[derive(Default)]
struct EncodeGateState {
    entered: usize,
    released: HashSet<String>,
    open: bool,
}

impl EncodeGate {
    fn record(self: &Arc<Self>, phenotype: &str, position: u32) -> GatedRecord {
        GatedRecord {
            inner: TestRecord::new(phenotype, "eur", "chr1", position),
            gate: Arc::clone(self),
            gate_key: phenotype.to_string(),
            refuse: false,
        }
    }

    /// A record of `phenotype` held under the gate key `refused`, whose
    /// encode then fails.
    fn refused_record(self: &Arc<Self>, phenotype: &str, position: u32) -> GatedRecord {
        GatedRecord {
            gate_key: "refused".to_string(),
            refuse: true,
            ..self.record(phenotype, position)
        }
    }

    fn hold(&self, key: &str) {
        let mut state = self.state.lock().unwrap();
        state.entered += 1;
        self.changed.notify_all();
        while !state.open && !state.released.contains(key) {
            state = self.changed.wait(state).unwrap();
        }
    }

    /// Whether `count` encodes have entered the gate within `bound`.
    fn wait_entered(&self, count: usize, bound: Duration) -> bool {
        let state = self.state.lock().unwrap();
        let (state, _) = self
            .changed
            .wait_timeout_while(state, bound, |state| state.entered < count)
            .unwrap();
        state.entered >= count
    }

    fn release(&self, phenotype: &str) {
        self.state
            .lock()
            .unwrap()
            .released
            .insert(phenotype.to_string());
        self.changed.notify_all();
    }

    fn open(&self) {
        self.state.lock().unwrap().open = true;
        self.changed.notify_all();
    }
}

/// A [`TestRecord`] whose staged encode waits on its [`EncodeGate`] key.
#[derive(Clone)]
struct GatedRecord {
    inner: TestRecord,
    gate: Arc<EncodeGate>,
    gate_key: String,
    refuse: bool,
}

impl ArrowResultRecord for GatedRecord {
    fn schema() -> Arc<Schema> {
        TestRecord::schema()
    }

    fn writer_props() -> WriterProperties {
        TestRecord::writer_props()
    }

    fn populate_record_batch(
        records: &[Self],
        schema: &Schema,
    ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
        if let Some(first) = records.first() {
            first.gate.hold(&first.gate_key);
            if first.refuse {
                return Err("gated encode refused this batch".into());
            }
        }
        let inner: Vec<TestRecord> = records.iter().map(|record| record.inner.clone()).collect();
        TestRecord::populate_record_batch(&inner, schema)
    }

    fn partition_value(&self, column: &str) -> Option<&str> {
        self.inner.partition_value(column)
    }
}

/// Ticket 1 is held inside the first encode. Ticket 2 publishes. Completing
/// A's partition must not submit compaction until A's rename lands: the
/// wait is on A's own ticket, not "some later ticket exists".
#[test]
fn on_partition_complete_waits_for_the_slow_partition_not_a_later_ticket() {
    let temp_dir = TempDir::new().unwrap();
    let staging_dir = temp_dir.path().join("staging");
    let storage = Arc::new(BlockingUploadStorage::default());
    let (upload_started_rx, release_upload) = storage.pause_next_upload();
    let gate = Arc::new(EncodeGate::default());
    let repo = StagingResultsRepository::<GatedRecord>::new_with_writer_pool(
        staging_dir.to_str().unwrap(),
        "slow-a",
        "memory://final",
        storage.clone(),
        make_partition_config(),
        1,
        2,
    )
    .unwrap();
    repo.store_batch(&[gate.record("slow", 1)]).unwrap();
    assert!(
        gate.wait_entered(1, Duration::from_secs(2)),
        "the first encode must enter the gate"
    );
    repo.store_batch(&[gate.record("fast", 2)]).unwrap();
    assert!(
        gate.wait_entered(2, Duration::from_secs(2)),
        "the later encode must also be inside the gate, so neither file is renamed yet"
    );
    let fast_key = "sample_set_id=eur/phenotype_id=fast/chrom=chr1";
    let slow_key = "sample_set_id=eur/phenotype_id=slow/chrom=chr1";
    let staged_root = repo.staging_dir().to_path_buf();
    assert!(
        walk_parquet_files(&staged_root.join(fast_key)).is_empty()
            && walk_parquet_files(&staged_root.join(slow_key)).is_empty(),
        "neither ticket may publish while the encode gate is held"
    );

    let repo = Arc::new(repo);
    let completing = Arc::clone(&repo);
    let started = Arc::new(Barrier::new(2));
    let started_worker = Arc::clone(&started);
    let worker = std::thread::spawn(move || {
        started_worker.wait();
        completing
            .on_partition_complete(slow_key)
            .map_err(|error| error.to_string())
    });
    started.wait();
    std::thread::sleep(Duration::from_millis(50));
    assert!(
        upload_started_rx.try_recv().is_err(),
        "compaction of the slow partition must not start while its ticket is unpublished"
    );
    assert_eq!(storage.write_invocations.load(Ordering::SeqCst), 0);

    // Ticket 2 is the later write. Release only that ticket. Ticket 1 stays
    // inside the gate, so a wait that treats "ticket 2 published" as "the
    // prefix is closed" submits compaction of the slow partition too early.
    gate.release("fast");
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while walk_parquet_files(&staged_root.join(fast_key)).is_empty() {
        assert!(
            walk_parquet_files(&staged_root.join(slow_key)).is_empty(),
            "releasing ticket 2 must not publish ticket 1"
        );
        assert!(
            std::time::Instant::now() < deadline,
            "ticket 2 must publish while ticket 1 stays held"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    std::thread::sleep(Duration::from_millis(30));
    assert!(
        upload_started_rx.try_recv().is_err(),
        "compaction must still be waiting after the later ticket publishes"
    );
    gate.open();
    worker
        .join()
        .expect("partition-complete thread")
        .expect("partition-complete after the slow rename");
    upload_started_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("compaction submits only after the slow file is renamed");
    assert_eq!(storage.write_invocations.load(Ordering::SeqCst), 1);
    release_upload.send(()).unwrap();
    repo.wait_for_compactions();
    repo.finalize().unwrap();
}

/// Ticket 1 is held inside its encode. Ticket 2's partition publishes.
/// Completing ticket 2's key must not wait on the global prefix `1..=2`:
/// that prefix stays open while ticket 1 is inside the gate, and the finished
/// partition's own file is already renamed. Compaction of the fast key must
/// start while ticket 1 stays held. Releasing ticket 1 then completes the
/// slow key.
#[test]
fn on_partition_complete_does_not_wait_for_a_sibling_ticket() {
    let temp_dir = TempDir::new().unwrap();
    let staging_dir = temp_dir.path().join("staging");
    let storage = Arc::new(BlockingUploadStorage::default());
    let (upload_started_rx, release_upload) = storage.pause_next_upload();
    let gate = Arc::new(EncodeGate::default());
    let repo = StagingResultsRepository::<GatedRecord>::new_with_writer_pool(
        staging_dir.to_str().unwrap(),
        "sibling-ticket",
        "memory://final",
        storage.clone(),
        make_partition_config(),
        1,
        2,
    )
    .unwrap();

    repo.store_batch(&[gate.record("slow", 1)]).unwrap();
    assert!(
        gate.wait_entered(1, Duration::from_secs(2)),
        "ticket 1 must enter the gate"
    );
    repo.store_batch(&[gate.record("fast", 2)]).unwrap();
    assert!(
        gate.wait_entered(2, Duration::from_secs(2)),
        "ticket 2 must also enter the gate before either file is renamed"
    );
    let fast_key = "sample_set_id=eur/phenotype_id=fast/chrom=chr1";
    let slow_key = "sample_set_id=eur/phenotype_id=slow/chrom=chr1";
    let staged_root = repo.staging_dir().to_path_buf();

    gate.release("fast");
    let published = std::time::Instant::now();
    while walk_parquet_files(&staged_root.join(fast_key)).is_empty() {
        assert!(
            published.elapsed() < Duration::from_secs(2),
            "ticket 2 must publish while ticket 1 stays inside the gate"
        );
        assert!(
            walk_parquet_files(&staged_root.join(slow_key)).is_empty(),
            "releasing ticket 2 must not publish ticket 1"
        );
        std::thread::sleep(Duration::from_millis(5));
    }

    let started = std::time::Instant::now();
    repo.on_partition_complete(fast_key)
        .expect("the fast partition's own file is already renamed");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "a sibling still inside the encode gate must not hold this partition's wait"
    );
    upload_started_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("compaction of the fast key starts while ticket 1 is still held");
    assert!(
        walk_parquet_files(&staged_root.join(slow_key)).is_empty(),
        "the slow partition must still be unpublished"
    );

    // The recv above is the fast key's upload. Release that blocked write
    // before waiting for compaction, or the wait never returns.
    release_upload.send(()).unwrap();
    repo.wait_for_compactions();

    gate.open();
    repo.on_partition_complete(slow_key)
        .expect("the slow partition completes once its own ticket publishes");
    repo.wait_for_compactions();

    let fast_path = format!("memory://final/{fast_key}/data.parquet");
    let slow_path = format!("memory://final/{slow_key}/data.parquet");
    assert_eq!(
        memory_partition_positions(&storage.inner, &fast_path),
        vec![2]
    );
    assert_eq!(
        memory_partition_positions(&storage.inner, &slow_path),
        vec![1]
    );
    repo.finalize().unwrap();
}

/// A ticket taken before a failed send is dropped from its partition and
/// retired, so completing that partition does not wait out the publish
/// bound for a hole that will not close.
#[test]
fn failed_send_retires_its_ticket_and_does_not_stall_partition_complete() {
    let temp_dir = TempDir::new().unwrap();
    let repo = local_repo(&temp_dir, "send-fail");
    let key = "sample_set_id=eur/phenotype_id=lost/chrom=chr1";

    repo.shutdown_writer().unwrap();
    let error = repo
        .store_batch(&[TestRecord::new("lost", "eur", "chr1", 1)])
        .expect_err("a closed writer channel must refuse the send");
    assert!(
        error.to_string().contains("Writer channel already closed"),
        "{error}"
    );
    assert!(repo.partition_admission.lock().unwrap().tickets.is_empty());
    assert!(repo
        .finalize_profile
        .lock()
        .unwrap()
        .published_tickets(&[1]));

    let started = std::time::Instant::now();
    repo.on_partition_complete(key)
        .expect("a retired ticket is not outstanding");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "a failed send must not make partition-complete wait out the bound"
    );
}

/// A record whose encode panics for phenotype `boom`, killing the pooled
/// writer that received it. Other phenotypes encode as [`TestRecord`].
#[derive(Clone)]
struct PanicOnBoomRecord(TestRecord);

impl ArrowResultRecord for PanicOnBoomRecord {
    fn schema() -> Arc<Schema> {
        TestRecord::schema()
    }

    fn writer_props() -> WriterProperties {
        TestRecord::writer_props()
    }

    fn populate_record_batch(
        records: &[Self],
        schema: &Schema,
    ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
        assert!(
            records.iter().all(|record| record.0.phenotype_id != "boom"),
            "staging writer encode panicked"
        );
        let inner: Vec<TestRecord> = records.iter().map(|record| record.0.clone()).collect();
        TestRecord::populate_record_batch(&inner, schema)
    }

    fn partition_value(&self, column: &str) -> Option<&str> {
        self.0.partition_value(column)
    }
}

/// A pooled writer that panicked has dropped its inbox. The dispatcher's
/// next `Write` to that inbox must retire the ticket and record
/// `writer_error`, so a later partition returns that error instead of
/// waiting out the partition bound.
#[test]
fn closed_dispatcher_inbox_does_not_stall_a_later_partition_complete() {
    let temp_dir = TempDir::new().unwrap();
    let staging_dir = temp_dir.path().join("staging");
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();
    let repo = StagingResultsRepository::<PanicOnBoomRecord>::new_with_writer_pool(
        staging_dir.to_str().unwrap(),
        "inbox-closed",
        final_dir.to_str().unwrap(),
        Arc::new(LocalStorageBackend::new()),
        make_partition_config(),
        1,
        2,
    )
    .unwrap();
    let record = |phenotype: &str, position| {
        [PanicOnBoomRecord(TestRecord::new(
            phenotype, "eur", "chr1", position,
        ))]
    };
    repo.store_batch(&record("boom", 1))
        .expect("store_batch accepts the ticket before the writer panics");
    // Round-robin sends every other write to the dead writer's inbox. A send
    // that lands before that inbox closes is lost, so keep writing until the
    // dispatcher has recorded the closed inbox or stopped accepting writes.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    for position in 2.. {
        if repo.store_batch(&record("dropped", position)).is_err()
            || repo.writer_error.lock().unwrap().is_some()
        {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the dispatcher never observed the dead writer's inbox"
        );
        std::thread::sleep(Duration::from_millis(5));
    }

    let started = std::time::Instant::now();
    let error = repo
        .on_partition_complete("sample_set_id=eur/phenotype_id=dropped/chrom=chr1")
        .expect_err("a dropped write must surface as a writer error");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "a closed inbox must retire its ticket so partition-complete does not wait out the bound"
    );
    let rendered = error.to_string();
    assert!(
        rendered.contains("inbox closed before ticket"),
        "{rendered}"
    );
    assert!(
        !rendered.contains("timed out"),
        "the wait must not time out on the dropped ticket: {rendered}"
    );
    repo.finalize()
        .expect_err("the recorded writer error must still fail finalize");
}

/// An encode that records `writer_error` and returns without publishing must
/// retire its ticket. A later partition's `on_partition_complete` then must
/// not wait out the bound for that hole. Finalize still fails on the writer
/// error, and the failed batch publishes nothing.
#[test]
fn encode_failure_does_not_stall_a_later_partition_complete() {
    let temp_dir = TempDir::new().unwrap();
    let final_dir = temp_dir.path().join("final");
    let repo = failing_materialize_repo(&temp_dir);
    repo.store_batch(&[FailingMaterializeRecord {
        inner: TestRecord::new("lost", "eur", "chr1", 1),
    }])
    .unwrap();
    repo.store_batch(&[FailingMaterializeRecord {
        inner: TestRecord::new("later", "eur", "chr1", 2),
    }])
    .unwrap();

    let started = std::time::Instant::now();
    let error = repo
        .on_partition_complete("sample_set_id=eur/phenotype_id=later/chrom=chr1")
        .expect_err("the encode failure must surface instead of a publish timeout");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "a failed encode must retire its ticket so a later partition does not wait out the bound"
    );
    let rendered = error.to_string();
    assert!(
        rendered.contains("populate_record_batch refused this batch"),
        "{rendered}"
    );
    assert!(
        !rendered.contains("1..="),
        "the wait must not time out on the global prefix: {rendered}"
    );
    assert!(
        published_data_parquet(&final_dir).is_empty(),
        "a failed encode must not publish a final object"
    );

    let finalize_error = repo
        .finalize()
        .expect_err("the recorded writer error must still fail finalize");
    assert!(
        finalize_error
            .to_string()
            .contains("populate_record_batch refused this batch"),
        "{finalize_error}"
    );
}

/// Submit one partition's compaction without publishing it, as a chromosome
/// trigger does.
fn compact_unpublished(repo: &StagingResultsRepository<TestRecord>, key: &str) {
    repo.submit_compaction_request(CompactionRequest {
        chromosome: key.to_string(),
        partition_keys: vec![key.to_string()],
    })
    .unwrap();
}

/// A second worker may publish a sibling submitted after the repeated requests,
/// but not reenter the key whose first upload is still blocked. Its eventual
/// rerun picks up the new row without merging the first batch twice.
#[test]
fn overlapping_compactions_serialize_per_partition_but_not_across_partitions() {
    let temp_dir = TempDir::new().unwrap();
    let storage = Arc::new(BlockingUploadStorage::default());
    let repo = memory_repo(&temp_dir, "parallel-compaction", storage.clone(), 2);
    let first = "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1";
    let second = "sample_set_id=eur/phenotype_id=pheno2/chrom=chr1";
    let second_path = format!("memory://final/{second}/data.parquet");
    repo.store_batch(&[
        TestRecord::new("pheno1", "eur", "chr1", 1),
        TestRecord::new("pheno2", "eur", "chr1", 3),
    ])
    .unwrap();
    wait_for_staged_files(&repo, 2);

    let (first_entered, first_resume) = storage.pause_next_upload();
    compact_unpublished(&repo, first);
    first_entered.recv_timeout(Duration::from_secs(2)).unwrap();
    let (second_entered, second_resume) = storage.pause_next_upload();
    repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 2)])
        .unwrap();
    wait_for_staged_files(&repo, 3);
    for _ in 0..8 {
        compact_unpublished(&repo, first);
    }
    repo.on_partition_complete(second).unwrap();
    second_entered
        .recv_timeout(Duration::from_secs(2))
        .expect("the second partition must publish before the first call returns");
    assert_eq!(
        memory_partition_positions(&storage.inner, &second_path),
        vec![3]
    );
    assert_eq!(
        memory_partition_positions(&storage.inner, MEMORY_FINAL_FILE),
        vec![1]
    );
    second_resume.send(()).unwrap();
    first_resume.send(()).unwrap();
    repo.wait_for_compactions();
    assert_eq!(
        memory_partition_positions(&storage.inner, MEMORY_FINAL_FILE),
        vec![1, 2]
    );
    repo.finalize().unwrap();
    assert_eq!(storage.write_invocations.load(Ordering::Relaxed), 3);
}

/// A published partition accepts no more rows. The refused store stages
/// nothing, a sibling partition still accepts rows, and the published
/// object keeps exactly the rows stored before publication.
#[test]
fn a_store_into_a_published_partition_is_refused() {
    let temp_dir = TempDir::new().unwrap();
    let final_dir = temp_dir.path().join("final");
    let repo = local_repo(&temp_dir, "store-after-publish").with_partition_commits();
    let key = "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1";
    repo.store_batch(&[
        TestRecord::new("pheno1", "eur", "chr1", 1),
        TestRecord::new("pheno1", "eur", "chr1", 2),
    ])
    .unwrap();
    repo.on_partition_complete(key).unwrap();

    let error = repo
        .store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 3)])
        .expect_err("a published partition must refuse a store");
    assert!(error.to_string().contains("already published"), "{error}");
    repo.store_batch(&[TestRecord::new("pheno2", "eur", "chr1", 4)])
        .unwrap();
    repo.finalize().unwrap();

    assert_eq!(repo.finalize_profile().staged_files_written, 2);
    let mut positions = read_partition_positions(&final_dir, key);
    positions.sort_unstable();
    assert_eq!(positions, vec![1, 2]);
}

/// With several pooled writers, a partition's batches can land out of
/// order. Publication still waits for all of them, and a store after it is
/// refused without staging anything.
#[test]
fn a_store_into_a_published_partition_is_refused_with_a_writer_pool() {
    let temp_dir = TempDir::new().unwrap();
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();
    let repo = StagingResultsRepository::<TestRecord>::new_with_writer_pool(
        temp_dir.path().join("staging").to_str().unwrap(),
        "pool-store-after-publish",
        final_dir.to_str().unwrap(),
        Arc::new(LocalStorageBackend::new()),
        make_partition_config(),
        2,
        3,
    )
    .unwrap()
    .with_partition_commits();
    let key = "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1";
    for position in 1..=6 {
        repo.store_batch(&[TestRecord::new("pheno1", "eur", "chr1", position)])
            .unwrap();
    }
    repo.on_partition_complete(key).unwrap();

    let error = repo
        .store_batch(&[TestRecord::new("pheno1", "eur", "chr1", 7)])
        .expect_err("a published partition must refuse a store");
    assert!(error.to_string().contains("already published"), "{error}");
    repo.finalize().unwrap();

    assert_eq!(repo.finalize_profile().staged_files_written, 6);
    let mut positions = read_partition_positions(&final_dir, key);
    positions.sort_unstable();
    assert_eq!(positions, (1..=6).collect::<Vec<_>>());
}

/// `abort` after a writer-pool `store_batch` joins every writer before
/// removing staging, and publishes nothing.
#[test]
fn abort_after_writer_pool_store_batch_leaves_no_staging_and_no_final_output() {
    let temp_dir = TempDir::new().unwrap();
    let staging_dir = temp_dir.path().join("staging");
    let final_dir = temp_dir.path().join("final");
    std::fs::create_dir_all(&final_dir).unwrap();

    let repo = StagingResultsRepository::<TestRecord>::new_with_writer_pool(
        staging_dir.to_str().unwrap(),
        "pool-abort",
        final_dir.to_str().unwrap(),
        Arc::new(LocalStorageBackend::new()),
        make_partition_config(),
        TEST_COMPACTION_WORKERS,
        4,
    )
    .unwrap();

    for phenotype_idx in 0..4u32 {
        let phenotype = format!("p{phenotype_idx}");
        for position in 0..16u32 {
            repo.store_batch(&[TestRecord::new(&phenotype, "eur", "chr1", position)])
                .unwrap();
        }
    }

    repo.abort().expect("abort drains the writer pool");

    assert!(
        !repo.staging_dir().exists(),
        "abort must remove the staging directory after joining the pool"
    );
    assert!(
        walk_parquet_files(&staging_dir).is_empty(),
        "every writer was joined first, so no staged file can be left behind"
    );
    assert!(
        walk_parquet_files(&final_dir).is_empty(),
        "abort must not compact a partial run into the final output"
    );
}

fn walk_tmp_siblings(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(root) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            out.extend(walk_tmp_siblings(&path));
        } else if path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().ends_with(".parquet.tmp"))
        {
            out.push(path);
        }
    }
    out
}
