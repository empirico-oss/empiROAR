//! What a chromosome's scan publishes when it finishes, and when.

use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use empiroar_results::{ArrowResultRecord, PartitionConfig, StagingResultsRepository};
use parquet::file::properties::WriterProperties;

use crate::block_observer::BlockObserver;
use crate::entities::AssociationResult;
use crate::results_repo::{gwas_partitioned_schema, ResultsRepository};
use crate::run::GwasConfig;
use crate::streaming_runner::StreamingGwasRunner;

fn quantitative(scale: f64) -> Vec<f64> {
    (0..60u32)
        .map(|i| f64::from(i % 3) * scale + f64::from((i * 7) % 11) * 0.1)
        .collect()
}

/// Two sample sets, quantitative `qt_a` and `qt_b`, and one block per
/// variant, so each partition is stored in three batches.
fn config(dir: &Path, chroms: &[(&str, u32)]) -> GwasConfig {
    let mut config = crate::test_support::runnable_gwas_config_with_chroms(dir, chroms);
    crate::test_support::write_phenotype_columns(
        &config,
        &[("qt_a", quantitative(0.7)), ("qt_b", quantitative(0.4))],
    );
    config.block_size = 1;
    config
}

fn prepared_runner(config: GwasConfig) -> StreamingGwasRunner {
    let write_mode = config.write_mode;
    crate::run::prepare_gwas_pipeline(
        config,
        crate::run::SharedRunHandles::default(),
        None,
        None,
        write_mode,
    )
    .expect("fixture prepares")
    .into_run()
    .expect("a fresh output root is not skipped")
    .streaming_runner
}

fn partition_config() -> PartitionConfig {
    PartitionConfig::new(gwas_partitioned_schema()).unwrap()
}

#[derive(Debug, Clone, PartialEq)]
enum Event {
    Store(String),
    Publish(String),
}

/// Records each stored row's partition key and each publication, in order.
struct KeyLog {
    events: Arc<Mutex<Vec<Event>>>,
    config: PartitionConfig,
}

impl ResultsRepository<AssociationResult> for KeyLog {
    fn store_batch(&self, results: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
        let mut events = self.events.lock().unwrap();
        for row in results {
            events.push(Event::Store(self.config.extract_partition_key(row)?));
        }
        Ok(())
    }

    fn on_partition_complete(&self, partition_key: &str) -> Result<(), Box<dyn Error>> {
        self.events
            .lock()
            .unwrap()
            .push(Event::Publish(partition_key.to_string()));
        Ok(())
    }

    fn finalize(&self) -> Result<(), Box<dyn Error>> {
        Ok(())
    }
}

/// Runs `runner` into a [`KeyLog`] and checks what the scans published:
/// every partition that stored rows is published exactly once, after its
/// last store, and nothing is stored into it afterwards. Returns the stored
/// partition keys.
fn published_once_after_last_store(case: &str, runner: StreamingGwasRunner) -> Vec<String> {
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut runner = runner.with_results_repository(Box::new(KeyLog {
        events: Arc::clone(&events),
        config: partition_config(),
    }));
    runner.run().expect("run");

    let events = events.lock().unwrap().clone();
    let mut published: HashMap<&str, usize> = HashMap::new();
    for (at, event) in events.iter().enumerate() {
        match event {
            Event::Publish(key) => *published.entry(key.as_str()).or_default() += 1,
            Event::Store(key) => assert!(
                !events[..at].contains(&Event::Publish(key.clone())),
                "{case}: {key} stored after it was published"
            ),
        }
    }
    let mut stored: Vec<String> = events
        .iter()
        .filter_map(|event| match event {
            Event::Store(key) => Some(key.clone()),
            Event::Publish(_) => None,
        })
        .collect();
    stored.sort_unstable();
    stored.dedup();
    let mut published_keys: Vec<&str> = published.keys().copied().collect();
    published_keys.sort_unstable();
    assert_eq!(published_keys, stored, "{case}");
    assert!(
        published.values().all(|&count| count == 1),
        "{case}: {published:?}"
    );
    stored
}

/// A dataset storing `1` and `2` publishes the keys its rows are staged
/// under, and a batched run publishes each slice's partitions in that
/// slice's pass.
#[test]
fn each_stored_partition_is_published_once_after_its_last_store() {
    const PREFIXED: [(&str, u32); 2] = [("chr1", 100), ("chr2", 100)];
    const UNPREFIXED: [(&str, u32); 2] = [("1", 100), ("2", 100)];
    for chroms in [PREFIXED, UNPREFIXED] {
        for width in [None, std::num::NonZeroUsize::new(1)] {
            let case = format!("{chroms:?} width={width:?}");
            let temp = tempfile::tempdir().unwrap();
            let mut config = config(temp.path(), &chroms);
            config.phenotype_slicing = crate::run::PhenotypeSlicing::width(width);
            let stored = published_once_after_last_store(&case, prepared_runner(config));
            assert_eq!(stored.len(), 8, "{case}: {stored:?}");
        }
    }
}

/// A dataset storing chromosome 1 as both `chr1` and `1`, at interleaved
/// positions, scans blocks that alternate between the spellings. Neither
/// spelling completes the chromosome early, and both spellings' partitions
/// are published once the scan leaves chromosome 1.
#[test]
fn alternating_spellings_of_one_chromosome_publish_once_it_is_left() {
    let temp = tempfile::tempdir().unwrap();
    let config = config(temp.path(), &[("chr1", 100), ("1", 150), ("chr2", 100)]);
    let stored = published_once_after_last_store("mixed spellings", prepared_runner(config));
    let chromosomes: std::collections::BTreeSet<&str> = stored
        .iter()
        .map(|key| key.rsplit("chrom=").next().unwrap())
        .collect();
    assert_eq!(chromosomes, ["1", "chr1", "chr2"].into(), "{stored:?}");
}

/// A metadata-free stream in blocks of seven is blocked one chromosome at a
/// time, so chr2, shorter than a block, is scanned and published on its
/// own rather than inside a block that starts on chr1.
#[test]
fn a_chromosome_shorter_than_a_block_is_published_on_its_own() {
    const THREE: [(&str, u32); 3] = [("chr1", 100), ("chr2", 100), ("chr3", 100)];
    let temp = tempfile::tempdir().unwrap();
    let mut runner = super::scope_tests::streamed_in_order(
        config(temp.path(), &THREE),
        &super::scope_tests::ordered(&THREE),
        7,
    );
    // Metadata-free discovery samples only the first chunks; plan all three.
    runner.target_chromosomes = Some(THREE.map(|(chrom, _)| chrom.to_string()).to_vec());
    let stored = published_once_after_last_store("short chromosome", runner);
    assert_eq!(stored.len(), 12, "{stored:?}");
}

/// An interleaved metadata-free stream is scanned one chromosome at a time.
/// Against a staging repository that commits, each chromosome's partitions
/// are published when its scan finishes, no store is refused, and every row
/// the chromosome-ordered scan publishes is published, in one pass or one
/// phenotype per pass.
#[test]
fn an_interleaved_scan_stores_every_row_into_a_committing_repository() {
    const CHROMS: [(&str, u32); 2] = [("chr1", 100), ("chr2", 100)];
    let published_rows = |order: Vec<String>,
                          width: Option<std::num::NonZeroUsize>|
     -> Vec<(String, usize)> {
        let temp = tempfile::tempdir().unwrap();
        let final_dir = temp.path().join("published");
        let staging = Arc::new(
            StagingResultsRepository::<AssociationResult>::new(
                temp.path().join("staging").to_str().unwrap(),
                "committing",
                final_dir.to_str().unwrap(),
                Arc::new(empiroar_storage::LocalStorageBackend::new()),
                partition_config(),
                2,
            )
            .unwrap()
            .with_partition_commits(),
        );
        let mut config = config(temp.path(), &CHROMS);
        config.phenotype_slicing = crate::run::PhenotypeSlicing::width(width);
        let mut runner = super::scope_tests::streamed_in_order(config, &order, 1)
            .with_results_repository(Box::new(Arc::clone(&staging)));
        runner.target_chromosomes = Some(CHROMS.map(|(chrom, _)| chrom.to_string()).to_vec());
        runner.run().expect("no store is refused");
        let mut rows = Vec::new();
        for set in ["pop1", "pop2"] {
            for phenotype in ["qt_a", "qt_b"] {
                for (chrom, _) in CHROMS {
                    let key = format!("sample_set_id={set}/phenotype_id={phenotype}/chrom={chrom}");
                    let leaf = final_dir.join(&key).join("data.parquet");
                    rows.push((key, parquet_rows(&leaf)));
                }
            }
        }
        rows
    };
    let ordered = published_rows(super::scope_tests::ordered(&CHROMS), None);
    assert!(ordered.iter().all(|(_, rows)| *rows == 3), "{ordered:?}");
    for width in [None, std::num::NonZeroUsize::new(1)] {
        for (name, order) in [
            ("ordered", super::scope_tests::ordered(&CHROMS)),
            ("interleaved", super::scope_tests::interleaved(&CHROMS)),
        ] {
            assert_eq!(
                published_rows(order, width),
                ordered,
                "{name} width={width:?}"
            );
        }
    }
}

/// Opened by the test; holds every staged encode of the last chr1 variant
/// until then, so that write is still in flight at the chr1 boundary.
#[derive(Default)]
struct LastChr1Write {
    open: Mutex<bool>,
    opened: Condvar,
}

impl LastChr1Write {
    fn hold(&self, row: &AssociationResult) {
        if &*row.chromosome != "chr1" || row.position != 300 {
            return;
        }
        let open = self.open.lock().unwrap();
        let _ = self
            .opened
            .wait_timeout_while(open, Duration::from_secs(10), |open| !*open)
            .unwrap();
    }

    fn open(&self) {
        *self.open.lock().unwrap() = true;
        self.opened.notify_all();
    }
}

/// An [`AssociationResult`] whose staged encode waits on [`LastChr1Write`].
#[derive(Clone)]
struct HeldRow {
    row: AssociationResult,
    gate: Arc<LastChr1Write>,
}

impl ArrowResultRecord for HeldRow {
    fn schema() -> Arc<Schema> {
        AssociationResult::schema()
    }

    fn writer_props() -> WriterProperties {
        AssociationResult::writer_props()
    }

    fn populate_record_batch(
        records: &[Self],
        schema: &Schema,
    ) -> Result<RecordBatch, Box<dyn Error + Send + Sync>> {
        if let Some(first) = records.first() {
            first.gate.hold(&first.row);
        }
        let rows: Vec<AssociationResult> = records.iter().map(|held| held.row.clone()).collect();
        AssociationResult::populate_record_batch(&rows, schema)
    }

    fn partition_value(&self, column: &str) -> Option<&str> {
        self.row.partition_value(column)
    }
}

/// Staging whose last chr1 writes are held until a partition publication
/// releases them; the publication must still wait for them.
struct HeldWrites {
    staging: Arc<StagingResultsRepository<HeldRow>>,
    gate: Arc<LastChr1Write>,
    stored_rows: Arc<Mutex<HashMap<String, usize>>>,
    config: PartitionConfig,
}

impl ResultsRepository<AssociationResult> for HeldWrites {
    fn store_batch(&self, results: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
        let mut stored_rows = self.stored_rows.lock().unwrap();
        for row in results {
            *stored_rows
                .entry(self.config.extract_partition_key(row)?)
                .or_default() += 1;
        }
        drop(stored_rows);
        let held: Vec<HeldRow> = results
            .iter()
            .map(|row| HeldRow {
                row: row.clone(),
                gate: Arc::clone(&self.gate),
            })
            .collect();
        self.staging.store_batch(&held)
    }

    fn on_partition_complete(&self, partition_key: &str) -> Result<(), Box<dyn Error>> {
        self.gate.open();
        self.staging.on_partition_complete(partition_key)
    }

    fn finalize(&self) -> Result<(), Box<dyn Error>> {
        self.staging.finalize()
    }

    fn abort(&self) -> Result<(), Box<dyn Error>> {
        self.staging.abort()
    }
}

/// Reads every chr1 partition's published rows when chr1 completes.
struct PublishedAtChr1 {
    staging: Arc<StagingResultsRepository<HeldRow>>,
    final_dir: std::path::PathBuf,
    stored_rows: Arc<Mutex<HashMap<String, usize>>>,
    /// `(partition key, published rows, stored rows, uncommitted)`.
    readings: Mutex<Vec<(String, usize, usize, bool)>>,
}

impl BlockObserver for PublishedAtChr1 {
    fn on_results(&self, _: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn on_block_complete(&self, _: u64) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn on_chrom_complete(&self, chrom: &str) -> Result<(), Box<dyn Error>> {
        if chrom != "chr1" {
            return Ok(());
        }
        self.staging.wait_for_compactions();
        let uncommitted = uncommitted_journal_paths(self.staging.staging_dir());
        let stored_rows = self.stored_rows.lock().unwrap();
        let mut readings = self.readings.lock().unwrap();
        for (key, &stored) in stored_rows.iter() {
            if key.ends_with("chrom=chr1") {
                let leaf = self.final_dir.join(key).join("data.parquet");
                let pending = uncommitted.contains(&leaf.to_string_lossy().into_owned());
                readings.push((key.clone(), parquet_rows(&leaf), stored, pending));
            }
        }
        Ok(())
    }

    fn on_run_complete(&self) -> Result<(), Box<dyn Error>> {
        Ok(())
    }
}

/// The final paths of the uncommitted publications in a staging
/// repository's journal: the `path` of each `entry-<N>` directory.
fn uncommitted_journal_paths(staging_dir: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(staging_dir.join("_publication_journal")) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter(|entry| entry.file_name().to_string_lossy().starts_with("entry-"))
        .map(|entry| std::fs::read_to_string(entry.path().join("path")).unwrap())
        .collect()
}

/// Every `.parquet` file under `root`.
fn parquet_files(root: &Path) -> Vec<std::path::PathBuf> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|ext| ext == "parquet") {
                files.push(path);
            }
        }
    }
    files
}

/// Rows in the parquet file at `path`, or zero when nothing is published.
fn parquet_rows(path: &Path) -> usize {
    use parquet::file::reader::{FileReader, SerializedFileReader};
    match std::fs::File::open(path) {
        Ok(file) => SerializedFileReader::new(file)
            .unwrap()
            .metadata()
            .file_metadata()
            .num_rows() as usize,
        Err(_) => 0,
    }
}

/// The last chr1 write of each partition is still encoding when chr1's scan
/// finishes. What it publishes must already hold that write: a published
/// partition never has fewer rows than were stored into it, and it is
/// committed by the time its compactions are done.
#[test]
fn a_partition_published_at_its_boundary_holds_every_stored_row() {
    let temp = tempfile::tempdir().unwrap();
    let config = config(temp.path(), &[("chr1", 100), ("chr2", 100)]);
    let final_dir = temp.path().join("published");
    let staging = Arc::new(
        StagingResultsRepository::<HeldRow>::new(
            temp.path().join("held-staging").to_str().unwrap(),
            "held-writes",
            final_dir.to_str().unwrap(),
            Arc::new(empiroar_storage::LocalStorageBackend::new()),
            partition_config(),
            2,
        )
        .unwrap()
        .with_partition_commits(),
    );
    let stored_rows = Arc::new(Mutex::new(HashMap::new()));
    let observer = Arc::new(PublishedAtChr1 {
        staging: Arc::clone(&staging),
        final_dir: final_dir.clone(),
        stored_rows: Arc::clone(&stored_rows),
        readings: Mutex::new(Vec::new()),
    });
    let mut runner = prepared_runner(config).with_results_repository(Box::new(HeldWrites {
        staging: Arc::clone(&staging),
        gate: Arc::new(LastChr1Write::default()),
        stored_rows: Arc::clone(&stored_rows),
        config: partition_config(),
    }));
    runner.add_block_observer(observer.clone());
    runner.run().expect("run");

    let readings = observer.readings.lock().unwrap().clone();
    assert_eq!(readings.len(), 4, "{readings:?}");
    for (key, published, stored, uncommitted) in &readings {
        assert_eq!(stored, &3, "{key}: one row per chr1 variant");
        assert_eq!(published, stored, "{key} published short at its boundary");
        assert!(!uncommitted, "{key} is not committed at its boundary");
    }
}

/// Requests cancellation when it stores the first chr2 row, and records
/// publications and the abort.
struct CancelOnChr2 {
    events: Arc<Mutex<Vec<String>>>,
}

impl ResultsRepository<AssociationResult> for CancelOnChr2 {
    fn store_batch(&self, results: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
        if results.iter().any(|row| &*row.chromosome == "chr2") {
            empiroar_core::cancel::request_cancel();
        }
        Ok(())
    }

    fn on_partition_complete(&self, partition_key: &str) -> Result<(), Box<dyn Error>> {
        self.events.lock().unwrap().push(partition_key.to_string());
        Ok(())
    }

    fn finalize(&self) -> Result<(), Box<dyn Error>> {
        self.events.lock().unwrap().push("finalize".to_string());
        Ok(())
    }

    fn abort(&self) -> Result<(), Box<dyn Error>> {
        self.events.lock().unwrap().push("abort".to_string());
        Ok(())
    }
}

/// A cancel requested while a block is scored surfaces from the next
/// sample set's block as a string error carrying the cancel message. The
/// runner still aborts the repository, after chr1's partitions were
/// published, so the abort rolls back only what was not. Runs in its own
/// process: the cancel flag is process-global.
#[test]
fn a_cancel_raised_inside_a_block_aborts_after_the_earlier_publications() {
    if !crate::test_support::rerun_in_fresh_process(
        module_path!(),
        "a_cancel_raised_inside_a_block_aborts_after_the_earlier_publications",
    ) {
        return;
    }
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            empiroar_core::cancel::reset_cancel();
        }
    }
    let _reset = Reset;
    let temp = tempfile::tempdir().unwrap();
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut runner = prepared_runner(config(temp.path(), &[("chr1", 100), ("chr2", 100)]))
        .with_results_repository(Box::new(CancelOnChr2 {
            events: Arc::clone(&events),
        }));

    let error = runner.run().expect_err("cancelled");
    assert!(
        empiroar_core::cancel::is_cancelled_message(&error.to_string()),
        "{error}"
    );
    let events = events.lock().unwrap().clone();
    let (abort, published) = events.split_last().expect("events");
    assert_eq!(abort, "abort", "{events:?}");
    assert_eq!(published.len(), 4, "{events:?}");
    assert!(
        published.iter().all(|key| key.ends_with("chrom=chr1")),
        "{events:?}"
    );
}

/// A planned repository whose plan labels every block `chr1` while the
/// blocks it lists alternate between chr1's and chr2's row groups, so the
/// decoded chromosomes return to chr1 although the block order says one
/// chromosome.
struct MislabeledPlan {
    inner: Arc<dyn empiroar_genotype_io::genetic_entity_repo::GenotypeRepository>,
}

impl empiroar_genotype_io::genetic_entity_repo::GenotypeRepository for MislabeledPlan {
    fn get_by_variant_id(
        &self,
        variant_id: &str,
    ) -> empiroar_genotype_io::genetic_entity_repo::GenericResult<
        Option<empiroar_core::genetic_utils::ETXRoaringGenotype>,
    > {
        self.inner.get_by_variant_id(variant_id)
    }

    fn get_by_variant_ids(
        &self,
        variant_ids: &[String],
    ) -> empiroar_genotype_io::genetic_entity_repo::GenericResult<
        empiroar_genotype_io::genetic_entity_repo::GeneticEntityIterator<'_>,
    > {
        self.inner.get_by_variant_ids(variant_ids)
    }

    fn stream_by_position(
        &self,
        chromosome: &str,
        start_pos: u64,
        end_pos: u64,
    ) -> empiroar_genotype_io::genetic_entity_repo::GenericResult<
        empiroar_genotype_io::genetic_entity_repo::GeneticEntityIterator<'_>,
    > {
        self.inner
            .stream_by_position(chromosome, start_pos, end_pos)
    }

    fn stream_variants(
        &self,
        chunk_size: usize,
        sample_filter: Option<&[String]>,
    ) -> empiroar_genotype_io::genetic_entity_repo::GenericResult<
        empiroar_genotype_io::genetic_entity_repo::GeneticEntityIterator<'_>,
    > {
        self.inner.stream_variants(chunk_size, sample_filter)
    }

    fn plan_blocks(
        &self,
        request: &empiroar_genotype_io::genetic_entity_repo::BlockPlanRequest<'_>,
    ) -> empiroar_genotype_io::genetic_entity_repo::GenericResult<
        Vec<empiroar_genotype_io::genetic_entity_repo::BlockMetadata>,
    > {
        let (chr1, chr2): (Vec<_>, Vec<_>) = self
            .inner
            .plan_blocks(request)?
            .into_iter()
            .partition(|block| block.chromosome == "chr1");
        let mut interleaved = Vec::new();
        for (a, b) in chr1.into_iter().zip(chr2) {
            interleaved.extend([a, b]);
        }
        for (index, block) in interleaved.iter_mut().enumerate() {
            block.block_index = index;
            block.chromosome = "chr1".to_string();
        }
        Ok(interleaved)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A planned block whose decoded chromosome differs from the chromosome its
/// plan names would make the scan store into a chromosome it already
/// published. Against a committing staging repository the run fails at that
/// block, naming the chromosome and the invariant, before any chromosome
/// publishes: nothing is committed or published, so no partition is left
/// short.
#[test]
fn a_block_off_its_planned_chromosome_fails_the_run_before_anything_publishes() {
    let temp = tempfile::tempdir().unwrap();
    let mut runner = prepared_runner(config(temp.path(), &[("chr1", 100), ("chr2", 100)]));
    runner.genotype_repository = Arc::new(MislabeledPlan {
        inner: Arc::clone(&runner.genotype_repository),
    });
    let published = temp.path().join("published");
    let staging = Arc::new(
        StagingResultsRepository::<AssociationResult>::new(
            temp.path().join("staging").to_str().unwrap(),
            "off-plan",
            published.to_str().unwrap(),
            Arc::new(empiroar_storage::LocalStorageBackend::new()),
            partition_config(),
            2,
        )
        .unwrap()
        .with_partition_commits(),
    );
    let mut runner = runner.with_results_repository(Box::new(Arc::clone(&staging)));

    let error = runner
        .run()
        .expect_err("a block off its plan fails the run")
        .to_string();
    staging.wait_for_compactions();
    assert_eq!(parquet_files(&published), Vec::<std::path::PathBuf>::new());
    assert!(
        error.contains("decodes chromosome chr2, but the block plan places it on chr1"),
        "{error}"
    );
    assert!(
        error.contains("each file mapping holds one chromosome"),
        "{error}"
    );
}

/// The same layout scores every row when nothing seals: an in-memory run
/// (a conditional round), and a staging repository without commits. The
/// off-plan chr2 rows are scored in chr1's scope
/// as a block spanning a boundary. With LOCO they read chr2's offsets there,
/// so with or without LOCO every row equals the correctly planned run's.
#[test]
fn a_block_off_its_planned_chromosome_scores_when_nothing_seals() {
    for loco in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let runner = |name: &str, mislabel: bool| {
            let dir = temp.path().join(name);
            std::fs::create_dir_all(&dir).unwrap();
            let mut config = config(&dir, &CHR1_CHR2);
            if loco {
                let ids = ["qt_a".to_string(), "qt_b".to_string()];
                config.loco_root_config = crate::loco_offset_repo::LocoRootConfig::default()
                    .with_global_default(
                        super::scope_tests::write_loco_root(&dir, &CHR1_CHR2, &ids)
                            .to_string_lossy()
                            .into_owned(),
                    );
            }
            let mut runner = prepared_runner(config);
            if mislabel {
                runner.genotype_repository = Arc::new(MislabeledPlan {
                    inner: Arc::clone(&runner.genotype_repository),
                });
            }
            runner
        };
        let rows = |runner: StreamingGwasRunner| -> Vec<String> {
            let mut rows: Vec<String> = runner
                .with_result_capture()
                .run()
                .expect("an in-memory run does not seal")
                .into_rows()
                .expect("in-memory rows")
                .iter()
                .map(super::scope_tests::row_line)
                .collect();
            rows.sort();
            rows
        };
        let expected = rows(runner("planned", false));
        assert_eq!(expected.len(), 24, "loco={loco}");
        super::scope_tests::assert_rows_close(
            &rows(runner("memory", true)),
            &expected,
            &format!("loco={loco}"),
        );

        let published = temp.path().join("staged-out");
        let staging = Arc::new(
            StagingResultsRepository::<AssociationResult>::new(
                temp.path().join("staged-staging").to_str().unwrap(),
                "off-plan-unsealed",
                published.to_str().unwrap(),
                Arc::new(empiroar_storage::LocalStorageBackend::new()),
                partition_config(),
                2,
            )
            .unwrap(),
        );
        runner("staged", true)
            .with_results_repository(Box::new(Arc::clone(&staging)))
            .run()
            .expect("a repository without commits does not seal");
        let written: usize = parquet_files(&published)
            .iter()
            .map(|leaf| parquet_rows(leaf))
            .sum();
        assert_eq!(written, 24, "loco={loco}");
    }
}

const CHR1_CHR2: [(&str, u32); 2] = [("chr1", 100), ("chr2", 100)];

/// Returns a cancel from its first publication and records the abort.
struct CancelledPublication {
    aborted: Arc<Mutex<bool>>,
}

impl ResultsRepository<AssociationResult> for CancelledPublication {
    fn store_batch(&self, _: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn on_partition_complete(&self, _: &str) -> Result<(), Box<dyn Error>> {
        Err(Box::new(empiroar_core::cancel::Cancelled))
    }

    fn finalize(&self) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn abort(&self) -> Result<(), Box<dyn Error>> {
        *self.aborted.lock().unwrap() = true;
        Ok(())
    }
}

/// A publication that reports a cancel ends the chromosome's publication and
/// the run as a cancel, and the runner aborts the repository.
#[test]
fn a_cancel_reported_by_a_publication_aborts_the_run() {
    let temp = tempfile::tempdir().unwrap();
    let aborted = Arc::new(Mutex::new(false));
    let mut runner = prepared_runner(config(temp.path(), &CHR1_CHR2)).with_results_repository(
        Box::new(CancelledPublication {
            aborted: Arc::clone(&aborted),
        }),
    );
    let error = runner.run().expect_err("cancelled");
    assert!(error.is::<empiroar_core::cancel::Cancelled>(), "{error}");
    assert!(*aborted.lock().unwrap());
}
