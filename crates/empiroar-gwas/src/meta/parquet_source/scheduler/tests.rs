use super::fold_open_joins;
use crate::meta::result_record::MetaResult;
use crate::meta::sink::MetaSink;
use crate::results_repo::ResultsRepository;
use empiroar_genotype_io::genetic_entity_repo::ParquetFileLoader;
use empiroar_storage::LocalStorageBackend;
use std::sync::Arc;

struct PanickingRepo;

impl ResultsRepository<MetaResult> for PanickingRepo {
    fn store_batch(&self, _: &[MetaResult]) -> Result<(), Box<dyn std::error::Error>> {
        panic!("replay sink panicked");
    }
    fn finalize(&self) -> Result<(), Box<dyn std::error::Error>> {
        Ok(())
    }
}

/// One resident worker's sink panics on the first of three groups.
/// Channel capacity is 1, so the drive must stop sending once that group
/// fails. A deadline fails the test if a send never returns.
#[test]
fn a_single_panicking_worker_returns_instead_of_blocking_the_sender() {
    let root = tempfile::tempdir().unwrap();
    let positions: Vec<u32> = (1..=4).map(|i| i * 100).collect();
    for phenotype in ["p-first", "p-second", "p-third"] {
        write_leaf(root.path(), "c0", phenotype, &positions, 2);
        write_leaf(root.path(), "c1", phenotype, &positions, 2);
    }
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let root_path = root.path().to_path_buf();
    let driver = std::thread::spawn(move || {
        let error = drive_root(
            &root_path,
            Arc::new(PanickingRepo),
            serial(4, 65_536, 8_192),
        );
        let _ = done_tx.send(error.map(|_| ()).map_err(|error| error.to_string()));
    });
    let error = done_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap_or_else(|_| {
            panic!("a dead worker must fail the send within 5s, not fill the channel")
        });
    driver
        .join()
        .expect("the drive thread must return once send fails");
    let message = error.expect_err("the panicking worker must fail the drive");
    assert!(
        message.contains("replay sink panicked"),
        "payload must be the panic string, got {message}"
    );
    assert!(
        !message.contains("Any {"),
        "payload must not be the Any debug form, got {message}"
    );
}

struct RecordingRepo(std::sync::Mutex<Vec<Vec<crate::meta::result_record::MetaResult>>>);

impl crate::results_repo::ResultsRepository<crate::meta::result_record::MetaResult>
    for RecordingRepo
{
    fn store_batch(
        &self,
        results: &[crate::meta::result_record::MetaResult],
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.0.lock().unwrap().push(results.to_vec());
        Ok(())
    }
    fn finalize(&self) -> Result<(), Box<dyn std::error::Error>> {
        Ok(())
    }
}

/// One `chrom=chr1/phenotype_id={phenotype}` leaf, ids `chr1:{position}:A:G`, in
/// file order. Returns its path relative to `root`.
fn write_leaf(
    root: &std::path::Path,
    cohort: &str,
    phenotype: &str,
    positions: &[u32],
    rows_per_group: usize,
) -> String {
    let groups: Vec<&[u32]> = positions.chunks(rows_per_group).collect();
    write_leaf_groups(
        root,
        cohort,
        phenotype,
        &groups,
        parquet::file::properties::WriterProperties::builder().build(),
    )
}

/// [`write_leaf`] with one row group per slice of `groups`, in order. An
/// empty slice is an empty row group.
fn write_leaf_groups(
    root: &std::path::Path,
    cohort: &str,
    phenotype: &str,
    groups: &[&[u32]],
    props: parquet::file::properties::WriterProperties,
) -> String {
    use parquet::arrow::arrow_writer::compute_leaves;

    let relative = format!("sample_set_id={cohort}/chrom=chr1/phenotype_id={phenotype}");
    let dir = root.join(&relative);
    std::fs::create_dir_all(&dir).unwrap();
    let schema = leaf_batch(&[]).schema();
    let file = std::fs::File::create(dir.join("part.parquet")).unwrap();
    let (mut writer, factory) =
        parquet::arrow::ArrowWriter::try_new(file, schema.clone(), Some(props))
            .unwrap()
            .into_serialized_writer()
            .unwrap();
    for (index, positions) in groups.iter().enumerate() {
        let batch = leaf_batch(positions);
        let mut columns = factory.create_column_writers(index).unwrap();
        for ((column, field), array) in columns.iter_mut().zip(schema.fields()).zip(batch.columns())
        {
            for leaf in compute_leaves(field, array).unwrap() {
                column.write(&leaf).unwrap();
            }
        }
        let mut group = writer.next_row_group().unwrap();
        for column in columns {
            column
                .close()
                .unwrap()
                .append_to_row_group(&mut group)
                .unwrap();
        }
        group.close().unwrap();
    }
    writer.close().unwrap();
    format!("{relative}/part.parquet")
}

fn leaf_batch(positions: &[u32]) -> arrow::record_batch::RecordBatch {
    use arrow::array::{ArrayRef, Float32Array, Float64Array, StringArray, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;

    let n = positions.len();
    let ids: Vec<String> = positions.iter().map(|p| format!("chr1:{p}:A:G")).collect();
    let mut fields = vec![
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("p_value", DataType::Float64, true),
        Field::new("error_kind", DataType::Utf8, true),
        Field::new("beta", DataType::Float32, true),
        Field::new("standard_error", DataType::Float32, true),
        Field::new("regression_type", DataType::Utf8, false),
        Field::new("effect_allele", DataType::Utf8, false),
    ];
    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(ids)),
        Arc::new(UInt32Array::from(positions.to_vec())),
        Arc::new(Float64Array::from(vec![Some(0.5); n])),
        Arc::new(StringArray::from(vec![None::<&str>; n])),
        Arc::new(Float32Array::from(vec![Some(0.1); n])),
        Arc::new(Float32Array::from(vec![Some(0.05); n])),
        Arc::new(StringArray::from(vec!["ScoreTest"; n])),
        Arc::new(StringArray::from(vec!["G"; n])),
    ];
    for name in [
        "n_samples",
        "n_cases",
        "n_controls",
        "n_alt_alleles",
        "n_ref_alleles",
        "n_alt_cases",
        "n_alt_controls",
        "n_ref_cases",
        "n_ref_controls",
        "min_cell_count",
    ] {
        fields.push(Field::new(name, DataType::UInt32, false));
        columns.push(Arc::new(UInt32Array::from(vec![20u32; n])));
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

type Batches = Vec<Vec<crate::meta::result_record::MetaResult>>;

/// One worker, one resident group, one GET.
fn serial(
    unresolved_cap: usize,
    emit_chunk: usize,
    read_batch: usize,
) -> crate::meta::replay_schedule::ReplaySchedule {
    crate::meta::replay_schedule::ReplaySchedule {
        groups_in_flight: 1,
        unresolved_cap,
        emit_chunk,
        read_batch,
        inflight_gets: 1,
    }
}

/// Replay of `root` into a repo that records every `store_batch`.
fn drive_recorded(
    root: &std::path::Path,
    schedule: crate::meta::replay_schedule::ReplaySchedule,
) -> (super::DriveStats, Batches) {
    let repo = Arc::new(RecordingRepo(std::sync::Mutex::new(Vec::new())));
    let stats = drive_root(root, repo.clone(), schedule).expect("drive");
    let batches = std::mem::take(&mut *repo.0.lock().unwrap());
    (stats, batches)
}

/// Pooled values in stored order.
fn pooled_rows(batches: &[Vec<MetaResult>]) -> Vec<(u32, String, u16, u32)> {
    batches
        .iter()
        .flatten()
        .map(|row| {
            (
                row.position,
                row.variant_id.to_string(),
                row.n_studies,
                row.meta_beta.to_bits(),
            )
        })
        .collect()
}

/// A full-group drain: one row group per file, fed as one batch, so
/// nothing leaves the merge before every file has finished.
fn full_group_drain(root: &std::path::Path) -> Vec<(u32, String, u16, u32)> {
    let (stats, batches) = drive_recorded(root, serial(usize::MAX, usize::MAX, 1 << 20));
    assert_eq!(stats.fallback_groups, 0);
    assert_eq!(stats.spill_runs, 0);
    pooled_rows(&batches)
}

/// Replay of `root` into `repo`.
fn drive_root(
    root: &std::path::Path,
    repo: Arc<dyn ResultsRepository<MetaResult>>,
    schedule: crate::meta::replay_schedule::ReplaySchedule,
) -> Result<super::DriveStats, Box<dyn std::error::Error>> {
    let storage: Arc<dyn empiroar_storage::StorageBackend> = Arc::new(LocalStorageBackend::new());
    let source =
        crate::meta::ParquetGwasResultsSource::discover(root.to_str().unwrap(), storage, None)
            .expect("discover");
    let mut sink = meta_sink(source.resolver(), repo);
    let spill = tempfile::tempdir().unwrap();
    source.drive_with_schedule(&mut sink, schedule, spill.path().to_path_buf())
}

/// Production geometry in miniature: row groups of 2,000 rows against a
/// cap of 64, fed 16 rows at a time. c2 is a quarter as dense, so a feed
/// that ignored positions would run c2 ahead and hold its rows. The
/// window never holds more than one batch per file, so the 6,000 rows
/// left it while the files were read, and reached the sink in 100-row
/// chunks.
#[test]
fn row_groups_far_above_the_cap_stream_one_batch_at_a_time() {
    const CAP: usize = 64;
    const BATCH: usize = 16;
    const CHUNK: usize = 100;
    let dense: Vec<u32> = (1..=6_000).map(|i| i * 10).collect();
    let sparse: Vec<u32> = dense.iter().copied().step_by(4).collect();
    let split = tempfile::tempdir().unwrap();
    let whole = tempfile::tempdir().unwrap();
    for (root, rows_per_group) in [(&split, 2_000), (&whole, dense.len())] {
        write_leaf(root.path(), "c0", "ldl", &dense, rows_per_group);
        write_leaf(root.path(), "c1", "ldl", &dense, rows_per_group);
        write_leaf(root.path(), "c2", "ldl", &sparse, rows_per_group);
    }

    let (stats, batches) = drive_recorded(split.path(), serial(CAP, CHUNK, BATCH));

    assert_eq!(stats.fallback_groups, 0);
    assert_eq!(stats.spill_runs, 0, "a sorted group must not spill");
    assert!(
        stats.peak_unresolved <= 3 * BATCH,
        "peak_unresolved {} is wider than one batch per file",
        stats.peak_unresolved
    );
    let sizes: Vec<usize> = batches.iter().map(Vec::len).collect();
    assert!(sizes.len() >= dense.len() / CHUNK, "{sizes:?}");
    assert!(sizes.iter().all(|&size| size <= CHUNK), "{sizes:?}");
    assert_eq!(pooled_rows(&batches), full_group_drain(whole.path()));
}

/// c0's middle row group is empty and the footer has no statistics. The
/// empty group is not the end of c0: its last group still pools.
#[test]
fn an_empty_row_group_mid_file_does_not_end_the_file() {
    let no_stats = || {
        parquet::file::properties::WriterProperties::builder()
            .set_statistics_enabled(parquet::file::properties::EnabledStatistics::None)
            .build()
    };
    let positions: Vec<u32> = (1..=8).map(|i| i * 100).collect();
    let (head, tail) = positions.split_at(4);
    let split = tempfile::tempdir().unwrap();
    write_leaf_groups(split.path(), "c0", "ldl", &[head, &[], tail], no_stats());
    write_leaf_groups(split.path(), "c1", "ldl", &[&positions], no_stats());
    let whole = tempfile::tempdir().unwrap();
    write_leaf(whole.path(), "c0", "ldl", &positions, positions.len());
    write_leaf(whole.path(), "c1", "ldl", &positions, positions.len());

    let (stats, batches) = drive_recorded(split.path(), serial(1_000, 65_536, 2));

    assert_eq!(stats.fallback_groups, 0);
    let rows = pooled_rows(&batches);
    assert_eq!(rows.len(), positions.len(), "{rows:?}");
    assert_eq!(rows, full_group_drain(whole.path()));
}

/// One row group whose second batch starts behind the first batch's
/// greatest position. Order inside a batch is free; across batches it is
/// the unsorted signal.
#[test]
fn a_row_group_unsorted_across_batches_falls_back_once_and_matches() {
    let unsorted = [100u32, 400, 300, 200, 500, 600];
    let sorted: Vec<u32> = (1..=6).map(|i| i * 100).collect();
    let root = tempfile::tempdir().unwrap();
    write_leaf(root.path(), "c0", "ldl", &unsorted, unsorted.len());
    write_leaf(root.path(), "c1", "ldl", &sorted, sorted.len());

    let (stats, batches) = drive_recorded(root.path(), serial(1_000, 65_536, 2));

    assert_eq!(stats.fallback_groups, 1);
    assert_eq!(pooled_rows(&batches), full_group_drain(root.path()));
}

/// c0 is descending, so its first footer is behind the first row group
/// and the group falls back before anything streams. Cap 3 spills every
/// re-read band, so the tail is the spill merge.
#[test]
fn a_fallback_group_with_spill_runs_stores_its_tail_in_chunks() {
    let root = tempfile::tempdir().unwrap();
    let ascending: Vec<u32> = (1..=20).map(|i| i * 100).collect();
    let descending: Vec<u32> = ascending.iter().rev().copied().collect();
    write_leaf(root.path(), "c0", "ldl", &descending, 2);
    write_leaf(root.path(), "c1", "ldl", &ascending, 2);

    let (stats, chunked) = drive_recorded(root.path(), serial(3, 4, 8_192));
    let (_, whole) = drive_recorded(root.path(), serial(3, usize::MAX, 8_192));

    assert_eq!(stats.fallback_groups, 1);
    let sizes: Vec<usize> = chunked.iter().map(Vec::len).collect();
    assert_eq!(sizes, [4, 4, 4, 4, 4], "store_batch sizes");
    let rows = |batches: &[Vec<crate::meta::result_record::MetaResult>]| {
        batches
            .iter()
            .flatten()
            .map(|row| (row.position, row.n_studies, row.meta_beta.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(rows(&chunked), rows(&whole));
    assert_eq!(
        rows(&chunked).iter().map(|row| row.0).collect::<Vec<_>>(),
        ascending
    );
    assert_eq!(stats.rows_emitted, 20);
}

/// Replays whose sink has no staging directory, eight at once, of the same
/// chromosome and phenotype, each spilling (c0 is descending, cap 3): every
/// replay stores every row. Spill runs once went under a directory shared by
/// every such replay, which one replay's cleanup removed under another.
#[test]
fn concurrent_replays_of_one_partition_keep_their_own_spill_runs() {
    let root = tempfile::tempdir().unwrap();
    let ascending: Vec<u32> = (1..=20).map(|i| i * 100).collect();
    let descending: Vec<u32> = ascending.iter().rev().copied().collect();
    write_leaf(root.path(), "c0", "ldl", &descending, 2);
    write_leaf(root.path(), "c1", "ldl", &ascending, 2);
    let replay = || -> Result<Vec<u32>, String> {
        let repo = Arc::new(RecordingRepo(std::sync::Mutex::new(Vec::new())));
        let storage: Arc<dyn empiroar_storage::StorageBackend> =
            Arc::new(LocalStorageBackend::new());
        let source = crate::meta::ParquetGwasResultsSource::discover(
            root.path().to_str().unwrap(),
            storage,
            None,
        )
        .expect("discover");
        let sink = meta_sink(source.resolver(), repo.clone());
        assert!(sink.staging_repo().is_none());
        let outcome = crate::meta::replay_driver::MetaReplayDriver::new(source, sink)
            .with_schedule(serial(3, 4, 8_192))
            .run();
        if let Some(error) = outcome.error_message {
            return Err(error);
        }
        let batches = std::mem::take(&mut *repo.0.lock().unwrap());
        Ok(pooled_rows(&batches).into_iter().map(|row| row.0).collect())
    };
    for round in 0..10 {
        let barrier = std::sync::Barrier::new(8);
        let replays: Vec<Result<Vec<u32>, String>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        replay()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        });
        for replayed in replays {
            assert_eq!(replayed.as_ref(), Ok(&ascending), "round {round}");
        }
    }
}

/// Drives given one spill root, eight at once, each spilling the same
/// partition: each spills in a directory of its own under the root, so all
/// store every row, and the root is left empty.
#[test]
fn drives_sharing_a_spill_root_spill_apart_and_clean_up() {
    let root = tempfile::tempdir().unwrap();
    let ascending: Vec<u32> = (1..=20).map(|i| i * 100).collect();
    let descending: Vec<u32> = ascending.iter().rev().copied().collect();
    write_leaf(root.path(), "c0", "ldl", &descending, 2);
    write_leaf(root.path(), "c1", "ldl", &ascending, 2);
    let spill = tempfile::tempdir().unwrap();
    let drive = || -> Vec<u32> {
        let repo = Arc::new(RecordingRepo(std::sync::Mutex::new(Vec::new())));
        let storage: Arc<dyn empiroar_storage::StorageBackend> =
            Arc::new(LocalStorageBackend::new());
        let source = crate::meta::ParquetGwasResultsSource::discover(
            root.path().to_str().unwrap(),
            storage,
            None,
        )
        .expect("discover");
        let mut sink = meta_sink(source.resolver(), repo.clone());
        let stats = source
            .drive_with_schedule(&mut sink, serial(3, 4, 8_192), spill.path().to_path_buf())
            .expect("drive");
        assert!(stats.spill_runs > 0, "the drive spilled");
        let batches = std::mem::take(&mut *repo.0.lock().unwrap());
        pooled_rows(&batches).into_iter().map(|row| row.0).collect()
    };
    let barrier = std::sync::Barrier::new(8);
    let drives: Vec<Vec<u32>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    barrier.wait();
                    drive()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect()
    });
    for rows in drives {
        assert_eq!(rows, ascending);
    }
    assert_eq!(std::fs::read_dir(spill.path()).unwrap().count(), 0);
}

/// Six cohorts, two resident groups, a budget of two. Each file is two
/// row groups of four one-row batches, so every stream stays open
/// across feeds. Every data GET is held long enough that reads outside
/// a permit overlap. Footer reads are outside the budget and are not
/// counted.
#[test]
fn concurrent_row_group_range_reads_stay_within_the_get_budget() {
    crate::test_support::accept_test_storage_policy();
    const BUDGET: usize = 2;
    let root = tempfile::tempdir().unwrap();
    let store = super::super::recording_store::RecordingObjectStore::holding(
        std::time::Duration::from_millis(25),
    );
    let loader = ParquetFileLoader::new_remote(store.clone_store());
    let cohorts: Vec<String> = (0..6).map(|i| format!("c{i}")).collect();
    let partitions = remote_partitions(&store, root.path(), &cohorts, &["p1", "p2"], 4);
    let resolver = Arc::new(crate::meta::cohort_resolver::CohortResolver::new(cohorts));
    let mut sink = meta_sink(
        &resolver,
        Arc::new(RecordingRepo(std::sync::Mutex::new(Vec::new()))),
    );
    let spill = tempfile::tempdir().unwrap();
    let stats = super::drive_scheduled(
        loader,
        partitions,
        &mut sink,
        crate::meta::replay_schedule::ReplaySchedule {
            groups_in_flight: 2,
            unresolved_cap: 1_000,
            emit_chunk: 65_536,
            read_batch: 1,
            inflight_gets: BUDGET,
        },
        spill.path().to_path_buf(),
    )
    .expect("drive");

    assert_eq!(stats.rows_emitted, 16);
    assert!(
        store.peak_data_gets() <= BUDGET,
        "{} concurrent data GETs exceed a budget of {BUDGET}",
        store.peak_data_gets()
    );
    assert!(stats.peak_gets <= BUDGET, "peak_gets {}", stats.peak_gets);
}

/// One leaf per cohort and phenotype, positions 100..=800, staged in
/// `store`, as sorted drive entries.
fn remote_partitions(
    store: &super::super::recording_store::RecordingObjectStore,
    root: &std::path::Path,
    cohorts: &[String],
    phenotypes: &[&str],
    rows_per_group: usize,
) -> Vec<super::PartitionEntry> {
    let positions: Vec<u32> = (1..=8).map(|i| i * 100).collect();
    let columns = super::ColumnPresence::of(&leaf_batch(&[]).schema());
    let mut partitions = Vec::new();
    for phenotype in phenotypes {
        for (cohort_idx, cohort) in cohorts.iter().enumerate() {
            let relative = write_leaf(root, cohort, phenotype, &positions, rows_per_group);
            let bytes = std::fs::read(root.join(&relative)).unwrap();
            empiroar_storage::storage_runtime()
                .expect("accepted policy")
                .block_on(object_store::ObjectStoreExt::put(
                    store.inner.as_ref(),
                    &object_store::path::Path::from(relative.as_str()),
                    bytes::Bytes::from(bytes).into(),
                ))
                .expect("stage object");
            partitions.push(super::PartitionEntry {
                cohort_idx: cohort_idx as u16,
                chrom: Arc::from("chr1"),
                phenotype_id: Arc::from(*phenotype),
                parquet_relative_path: relative,
                columns,
            });
        }
    }
    partitions
}

/// The dispatcher's footer read for p2 panics. p2 fails as a group
/// error, p1 has already stored, and the drive returns the panic
/// instead of unwinding.
#[test]
fn a_footer_read_that_panics_fails_its_group() {
    crate::test_support::accept_test_storage_policy();
    let root = tempfile::tempdir().unwrap();
    let store = super::super::recording_store::RecordingObjectStore::new();
    let cohorts = vec!["c0".to_string(), "c1".to_string()];
    let partitions = remote_partitions(&store, root.path(), &cohorts, &["p1", "p2"], 2);
    store.panic_on_reads_of("sample_set_id=c1/chrom=chr1/phenotype_id=p2/part.parquet");
    let resolver = Arc::new(crate::meta::cohort_resolver::CohortResolver::new(cohorts));
    let repo = Arc::new(RecordingRepo(std::sync::Mutex::new(Vec::new())));
    let mut sink = meta_sink(&resolver, repo.clone());
    let spill = tempfile::tempdir().unwrap();

    let message = super::drive_scheduled(
        ParquetFileLoader::new_remote(store.clone_store()),
        partitions,
        &mut sink,
        serial(1_000, 65_536, 8_192),
        spill.path().to_path_buf(),
    )
    .expect_err("p2's footer read panicked")
    .to_string();

    assert!(message.contains("footer read panicked"), "{message}");
    assert!(message.contains("injected read panic"), "{message}");
    assert!(message.contains("phenotype_id=p2"), "{message}");
    let stored = repo.0.lock().unwrap();
    assert!(!stored.is_empty(), "p1 must store before p2 fails");
    assert!(stored
        .iter()
        .flatten()
        .all(|row| row.phenotype_id.as_ref() == "p1"));
}

/// Twelve groups of two files, one resident group. Discover reads all
/// 24 footers and keeps none. The drive holds one group being read, one
/// queued, and one running: 6 footers, not the tree's 24.
#[test]
fn resident_footers_are_bounded_by_the_queue_not_the_tree() {
    let root = tempfile::tempdir().unwrap();
    let positions: Vec<u32> = (1..=4).map(|i| i * 100).collect();
    for phenotype in 0..12 {
        for cohort in ["c0", "c1"] {
            write_leaf(
                root.path(),
                cohort,
                &format!("p{phenotype:02}"),
                &positions,
                2,
            );
        }
    }

    let (stats, batches) = drive_recorded(root.path(), serial(1_000, 65_536, 8_192));

    assert_eq!(pooled_rows(&batches).len(), 12 * positions.len());
    assert!(
        stats.peak_footers_held <= 3 * 2,
        "{} of 24 footers held at once",
        stats.peak_footers_held
    );
}

/// p2's c1 leaf becomes unreadable after discover. Its footer read at
/// open fails p2 with the path and cause; p1 already stored.
#[test]
fn a_footer_that_fails_at_open_fails_its_group() {
    let root = two_phenotype_tree(["p1", "p2"]);
    let storage: Arc<dyn empiroar_storage::StorageBackend> = Arc::new(LocalStorageBackend::new());
    let source = crate::meta::ParquetGwasResultsSource::discover(
        root.path().to_str().unwrap(),
        storage,
        None,
    )
    .expect("discover");
    let broken = "sample_set_id=c1/chrom=chr1/phenotype_id=p2/part.parquet";
    std::fs::write(root.path().join(broken), b"not parquet").unwrap();
    let repo = Arc::new(RecordingRepo(std::sync::Mutex::new(Vec::new())));
    let mut sink = meta_sink(source.resolver(), repo.clone());
    let spill = tempfile::tempdir().unwrap();

    let message = source
        .drive_with_schedule(
            &mut sink,
            serial(1_000, 65_536, 8_192),
            spill.path().to_path_buf(),
        )
        .expect_err("p2 cannot open")
        .to_string();

    assert!(
        message.contains(&format!("failed to read the parquet footer of '{broken}'")),
        "{message}"
    );
    assert!(
        message.contains("Failed to create parquet reader"),
        "{message}"
    );
    let stored = repo.0.lock().unwrap();
    assert!(stored
        .iter()
        .flatten()
        .all(|row| row.phenotype_id.as_ref() == "p1"));
    assert!(!stored.is_empty(), "p1 must store before p2 fails");
}

/// IVW fixed-effect sink over `resolver`, at least two cohorts, every
/// regression type, no cell-count gate.
fn meta_sink(
    resolver: &Arc<crate::meta::cohort_resolver::CohortResolver>,
    repo: Arc<dyn ResultsRepository<MetaResult>>,
) -> MetaSink {
    MetaSink::new(
        Arc::new(crate::meta::aggregator::InverseVarianceFE::new(Arc::clone(
            resolver,
        ))),
        Arc::clone(resolver),
        crate::meta::sink::MinCohortFilter {
            min_cohorts: 2,
            require_all_cohorts: false,
            n_cohorts: resolver.len(),
        },
        repo,
        crate::meta::regression_allowlist::RegressionAllowlist::ALL,
    )
    .with_min_cohort_mcc(0)
}

#[test]
fn open_join_panic_on_ordinal_1_is_not_reported_as_ordinal_0() {
    let panic_at_1: Result<
        (usize, Result<&'static str, String>),
        (usize, Box<dyn std::any::Any + Send>),
    > = Err((1, Box::new("open thread panicked")));
    let folded = fold_open_joins([
        Ok((0usize, Ok("cursor-0"))),
        panic_at_1,
        Ok((2usize, Err("open failed for file 2".to_string()))),
    ]);
    let message = folded.expect_err("a join panic is a failure").to_string();
    assert!(
        message.contains("ordinal 1"),
        "panic must name its own ordinal, got {message}"
    );
    assert!(
        !message.contains("ordinal 0"),
        "a successful ordinal 0 must not be reported as the panic, got {message}"
    );
    assert!(
        message.contains("open thread panicked"),
        "payload must be kept, got {message}"
    );
    assert!(
        !message.contains("open failed for file 2"),
        "a later open error must not replace the first panic, got {message}"
    );
}

#[test]
fn open_join_keeps_an_earlier_error_ahead_of_a_later_panic() {
    let later_panic: Result<
        (usize, Result<&'static str, String>),
        (usize, Box<dyn std::any::Any + Send>),
    > = Err((1, Box::new("open thread panicked")));
    let folded = fold_open_joins([
        Ok((0usize, Err("open failed for file 0".to_string()))),
        later_panic,
    ]);
    let message = folded.expect_err("first failure wins").to_string();
    assert!(
        message.contains("open failed for file 0"),
        "an earlier open error is the first failure, got {message}"
    );
    assert!(
        !message.contains("panicked"),
        "a later panic must not replace the earlier error, got {message}"
    );
}

/// A sibling has published `failed` but not yet recorded its error. A
/// group that stops on that flag without a global cancel must not record
/// `Cancelled` ahead of the sibling's real error.
#[test]
fn a_group_stopped_by_a_sibling_failure_does_not_replace_its_error() {
    let failure = super::DriveFailure::default();
    failure
        .failed
        .store(true, std::sync::atomic::Ordering::Release);
    failure.note_cancel();
    failure.fail(super::cancelled());
    failure.fail(super::err("sibling's real error"));
    assert_eq!(
        failure.first_error().as_deref(),
        Some("sibling's real error")
    );
}

/// What a [`StagingProbe`] hook does with one `store_batch`.
enum StoreStep {
    Delegate,
    Fail(String),
    /// The hook already stored the rows itself.
    Stored,
}

type OnStore = dyn Fn(usize, &[MetaResult], &StagingProbe) -> StoreStep + Send + Sync;

/// Delegates to a real staging repository. `on_store` sees the `n`th
/// `store_batch` (0-based) first and decides what the store does.
struct StagingProbe {
    staging: Arc<empiroar_results::StagingResultsRepository<MetaResult>>,
    stores: std::sync::atomic::AtomicUsize,
    on_store: Box<OnStore>,
    read_only: std::sync::Mutex<Option<std::path::PathBuf>>,
}

impl StagingProbe {
    /// Staging directory of one `(phenotype, chr1)` partition.
    fn partition_dir(&self, phenotype: &str) -> std::path::PathBuf {
        self.staging
            .staging_dir()
            .join(crate::meta::sink_builder::meta_partition_key(phenotype, "chr1").unwrap())
    }

    /// Staged parquet files of the partition.
    fn staged(&self, phenotype: &str) -> usize {
        std::fs::read_dir(self.partition_dir(phenotype))
            .into_iter()
            .flatten()
            .filter(|entry| {
                entry
                    .as_ref()
                    .unwrap()
                    .path()
                    .extension()
                    .is_some_and(|ext| ext == "parquet")
            })
            .count()
    }

    /// Wait until `done` holds for the partition's staged file count.
    fn wait_for(&self, phenotype: &str, done: impl Fn(usize) -> bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while std::time::Instant::now() < deadline {
            if done(self.staged(phenotype)) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        panic!(
            "{} staged batches under {}",
            self.staged(phenotype),
            self.partition_dir(phenotype).display()
        );
    }

    fn wait_for_staged(&self, phenotype: &str) {
        self.wait_for(phenotype, |staged| staged > 0);
    }

    /// Make the partition's staged files undeletable until
    /// [`Self::restore`].
    #[cfg(unix)]
    fn make_read_only(&self, phenotype: &str) {
        use std::os::unix::fs::PermissionsExt;
        let dir = self.partition_dir(phenotype);
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).unwrap();
        *self.read_only.lock().unwrap() = Some(dir);
    }

    fn restore(&self) {
        #[cfg(unix)]
        if let Some(dir) = self.read_only.lock().unwrap().take() {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
    }
}

/// Finalize and abort run with the staged files deletable again, so
/// only the discard saw the failure.
impl ResultsRepository<MetaResult> for StagingProbe {
    fn store_batch(&self, rows: &[MetaResult]) -> Result<(), Box<dyn std::error::Error>> {
        let n = self
            .stores
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        match (self.on_store)(n, rows, self) {
            StoreStep::Delegate => self.staging.store_batch(rows),
            StoreStep::Fail(error) => Err(error.into()),
            StoreStep::Stored => Ok(()),
        }
    }
    fn finalize(&self) -> Result<(), Box<dyn std::error::Error>> {
        self.restore();
        ResultsRepository::finalize(self.staging.as_ref())
    }
    fn abort(&self) -> Result<(), Box<dyn std::error::Error>> {
        self.restore();
        ResultsRepository::abort(self.staging.as_ref())
    }
}

/// Run `root` through [`crate::meta::MetaReplayDriver`] into a staging
/// sink whose stores go through a [`StagingProbe`]. Returns the outcome
/// and every published parquet path relative to the output.
fn run_probed(
    root: &std::path::Path,
    working: &std::path::Path,
    on_store: impl Fn(usize, &[MetaResult], &StagingProbe) -> StoreStep + Send + Sync + 'static,
) -> (crate::meta::MetaRunOutcome, Vec<String>, Arc<StagingProbe>) {
    run_probed_with(root, working, serial(1_000, 2, 2), |_| {}, on_store)
}

/// [`run_probed`] with `schedule`, and `after_discover` run on `root`
/// between discover and the drive.
fn run_probed_with(
    root: &std::path::Path,
    working: &std::path::Path,
    schedule: crate::meta::replay_schedule::ReplaySchedule,
    after_discover: impl FnOnce(&std::path::Path),
    on_store: impl Fn(usize, &[MetaResult], &StagingProbe) -> StoreStep + Send + Sync + 'static,
) -> (crate::meta::MetaRunOutcome, Vec<String>, Arc<StagingProbe>) {
    let storage: Arc<dyn empiroar_storage::StorageBackend> = Arc::new(LocalStorageBackend::new());
    let source = crate::meta::ParquetGwasResultsSource::discover(
        root.to_str().unwrap(),
        Arc::clone(&storage),
        None,
    )
    .expect("discover");
    after_discover(root);
    let out = tempfile::tempdir().unwrap();
    let staging = Arc::new(
        empiroar_results::StagingResultsRepository::<MetaResult>::new_with_writer_pool(
            working.to_str().unwrap(),
            "probe",
            out.path().to_str().unwrap(),
            storage,
            empiroar_results::PartitionConfig::new(
                crate::meta::result_record::meta_partitioned_schema(),
            )
            .unwrap(),
            1,
            1,
        )
        .unwrap(),
    );
    let probe = Arc::new(StagingProbe {
        staging: Arc::clone(&staging),
        stores: std::sync::atomic::AtomicUsize::new(0),
        on_store: Box::new(on_store),
        read_only: std::sync::Mutex::new(None),
    });
    let sink = meta_sink(source.resolver(), probe.clone()).with_staging_repo(staging);
    let outcome = crate::meta::MetaReplayDriver::new(source, sink)
        .with_schedule(schedule)
        .run();
    let published = published_parquet(out.path());
    (outcome, published, probe)
}

fn published_parquet(out: &std::path::Path) -> Vec<String> {
    let mut found = Vec::new();
    let mut pending = vec![out.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|ext| ext == "parquet") {
                found.push(path.strip_prefix(out).unwrap().display().to_string());
            }
        }
    }
    found.sort();
    found
}

fn two_phenotype_tree(phenotypes: [&str; 2]) -> tempfile::TempDir {
    let root = tempfile::tempdir().unwrap();
    let positions: Vec<u32> = (1..=8).map(|i| i * 100).collect();
    for phenotype in phenotypes {
        write_leaf(root.path(), "c0", phenotype, &positions, 2);
        write_leaf(root.path(), "c1", phenotype, &positions, 2);
    }
    root
}

/// p1 stages its first 2-row chunk, then the sink panics. The panic
/// discards p1's staged rows like any other group error, so finalize
/// does not publish a truncated p1, and p2 never starts.
#[test]
fn a_panicking_group_discards_its_staged_rows_and_stops_the_drive() {
    let root = two_phenotype_tree(["p1", "p2"]);
    let working = tempfile::tempdir().unwrap();
    let (outcome, published, probe) = run_probed(root.path(), working.path(), |n, _, _| {
        if n == 1 {
            panic!("replay sink panicked on the second store");
        }
        StoreStep::Delegate
    });
    let message = outcome.error_message.expect("the panic fails the run");
    assert!(
        message.contains("replay sink panicked on the second store"),
        "{message}"
    );
    assert_eq!(
        published,
        Vec::<String>::new(),
        "a partial p1 was published"
    );
    assert_eq!(
        probe.stores.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "p2 must not run after p1 panicked"
    );
}

/// p0 finishes. p1 stages a chunk, then fails, and the discard cannot
/// delete that file. Finalize would compact it as a truncated p1, so the
/// driver aborts instead, which also rolls back p0.
#[cfg(unix)]
#[test]
fn a_failed_discard_aborts_the_run_instead_of_publishing() {
    let root = two_phenotype_tree(["p0", "p1"]);
    let working = tempfile::tempdir().unwrap();
    let p1_stores = std::sync::atomic::AtomicUsize::new(0);
    let (outcome, published, _) = run_probed(root.path(), working.path(), move |_, rows, probe| {
        if rows[0].phenotype_id.as_ref() != "p1"
            || p1_stores.fetch_add(1, std::sync::atomic::Ordering::SeqCst) != 1
        {
            return StoreStep::Delegate;
        }
        probe.wait_for_staged("p1");
        probe.make_read_only("p1");
        StoreStep::Fail("injected store failure".to_string())
    });
    let message = outcome.error_message.expect("p1 fails the run");
    assert!(message.contains("injected store failure"), "{message}");
    assert!(
        message.contains("discarding its staged rows also failed"),
        "{message}"
    );
    assert_eq!(published, Vec::<String>::new());
}

/// p1 stages a chunk, then the run is interrupted. p1's discard is
/// refused because the run is cancelled; the cancel path aborts the sink,
/// so p1 is not reported as undiscarded and nothing publishes.
#[test]
fn an_interrupt_does_not_report_resident_groups_as_undiscarded() {
    if !crate::test_support::rerun_in_fresh_process(
        module_path!(),
        "an_interrupt_does_not_report_resident_groups_as_undiscarded",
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
    let root = two_phenotype_tree(["p1", "p2"]);
    let working = tempfile::tempdir().unwrap();
    let (outcome, published, _) = run_probed(root.path(), working.path(), |n, _, probe| {
        if n == 1 {
            probe.wait_for_staged("p1");
            empiroar_core::cancel::request_cancel();
        }
        StoreStep::Delegate
    });
    let message = outcome.error_message.expect("the interrupt fails the run");
    assert!(
        empiroar_core::cancel::is_cancelled_message(&message),
        "{message}"
    );
    assert!(!message.contains("could not be discarded"), "{message}");
    assert_eq!(published, Vec::<String>::new());
}

/// p1 and p2 are resident together, and p2 has staged two chunks. p1
/// fails and discards its rows; then the run is interrupted, so p2's
/// discard is refused. The first error is p1's, so the driver finalizes
/// rather than aborts, and the staging finalize sees the cancel and rolls
/// p2 back: nothing publishes and staging is removed.
#[test]
fn an_interrupt_after_a_real_failure_rolls_back_through_finalize() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    use std::sync::mpsc::{channel, Receiver};
    use std::sync::Mutex;

    if !crate::test_support::rerun_in_fresh_process(
        module_path!(),
        "an_interrupt_after_a_real_failure_rolls_back_through_finalize",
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
    let root = two_phenotype_tree(["p1", "p2"]);
    let working = tempfile::tempdir().unwrap();
    let (p1_ready, p1_waiting) = channel::<()>();
    let (p1_go, p1_released) = channel::<()>();
    let (p1_waiting, p1_released) = (Mutex::new(p1_waiting), Mutex::new(p1_released));
    let recv = |rx: &Mutex<Receiver<()>>| {
        rx.lock()
            .unwrap()
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("handshake");
    };
    let (p1_stores, p2_stores) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let schedule = crate::meta::replay_schedule::ReplaySchedule {
        groups_in_flight: 2,
        unresolved_cap: 1_000,
        emit_chunk: 2,
        read_batch: 2,
        inflight_gets: 2,
    };
    let (outcome, published, probe) = run_probed_with(
        root.path(),
        working.path(),
        schedule,
        |_| {},
        move |_, rows, probe| match rows[0].phenotype_id.as_ref() {
            "p1" if p1_stores.fetch_add(1, SeqCst) == 1 => {
                probe.wait_for_staged("p1");
                p1_ready.send(()).unwrap();
                recv(&p1_released);
                StoreStep::Fail("injected store failure in p1".to_string())
            }
            "p2" if p2_stores.fetch_add(1, SeqCst) == 1 => {
                probe.staging.store_batch(rows).unwrap();
                probe.wait_for("p2", |staged| staged == 2);
                recv(&p1_waiting);
                p1_go.send(()).unwrap();
                probe.wait_for("p1", |staged| staged == 0);
                // p1 records its error just after its discard returns.
                std::thread::sleep(std::time::Duration::from_millis(50));
                empiroar_core::cancel::request_cancel();
                StoreStep::Stored
            }
            _ => StoreStep::Delegate,
        },
    );
    let message = outcome.error_message.expect("p1 fails the run");
    assert!(
        message.contains("injected store failure in p1"),
        "{message}"
    );
    assert!(
        !empiroar_core::cancel::is_cancelled_message(&message),
        "p1's error must be first so the driver finalizes, got {message}"
    );
    assert!(!message.contains("could not be discarded"), "{message}");
    assert_eq!(published, Vec::<String>::new());
    assert!(
        !probe.staging.staging_dir().exists(),
        "{} survived the run",
        probe.staging.staging_dir().display()
    );
}

/// Rewrite `relative` under `root` with `positions`, without `p_value`
/// and `error_kind`.
fn rewrite_without_headline_columns(root: &std::path::Path, relative: &str, positions: &[u32]) {
    let full = leaf_batch(positions);
    let schema = full.schema();
    let kept: Vec<usize> = (0..schema.fields().len())
        .filter(|&i| !matches!(schema.field(i).name().as_str(), "p_value" | "error_kind"))
        .collect();
    let batch = full.project(&kept).unwrap();
    let file = std::fs::File::create(root.join(relative)).unwrap();
    let mut writer = parquet::arrow::ArrowWriter::try_new(file, batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

/// p2's c1 leaf loses `p_value` and `error_kind` between discover and
/// the drive. Discover's headline gate never saw that schema, so p2 is
/// refused by path before it stages anything, and only p1 publishes.
#[test]
fn a_leaf_rewritten_after_discover_fails_its_group() {
    let root = two_phenotype_tree(["p1", "p2"]);
    let working = tempfile::tempdir().unwrap();
    let rewritten = "sample_set_id=c1/chrom=chr1/phenotype_id=p2/part.parquet";
    let positions: Vec<u32> = (1..=8).map(|i| i * 100).collect();
    let (outcome, published, _) = run_probed_with(
        root.path(),
        working.path(),
        serial(1_000, 2, 2),
        |root| rewrite_without_headline_columns(root, rewritten, &positions),
        |_, _, _| StoreStep::Delegate,
    );
    let message = outcome.error_message.expect("p2 is refused");
    assert!(
        message.contains(&format!("'{rewritten}' changed after discover")),
        "{message}"
    );
    assert!(!published.is_empty(), "p1 must publish");
    assert!(
        published
            .iter()
            .all(|path| path.contains("phenotype_id=p1")),
        "{published:?}"
    );
}

/// p0 and p1 are resident together. p1 stages two chunks and its staged
/// directory turns read-only; then p0 fails. p1 stops as a cancelled
/// sibling and cannot discard. The run aborts, and the message carries
/// p0's error and names p1's partition.
#[cfg(unix)]
#[test]
fn the_abort_message_names_an_undiscarded_sibling_partition() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    use std::sync::mpsc::{channel, Receiver};
    use std::sync::Mutex;

    let root = two_phenotype_tree(["p0", "p1"]);
    let working = tempfile::tempdir().unwrap();
    let (p0_ready, p0_waiting) = channel::<()>();
    let (p0_go, p0_released) = channel::<()>();
    let (p0_waiting, p0_released) = (Mutex::new(p0_waiting), Mutex::new(p0_released));
    let recv = |rx: &Mutex<Receiver<()>>| {
        rx.lock()
            .unwrap()
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("handshake");
    };
    let (p0_stores, p1_stores) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let schedule = crate::meta::replay_schedule::ReplaySchedule {
        groups_in_flight: 2,
        unresolved_cap: 1_000,
        emit_chunk: 2,
        read_batch: 2,
        inflight_gets: 2,
    };
    let (outcome, published, _) = run_probed_with(
        root.path(),
        working.path(),
        schedule,
        |_| {},
        move |_, rows, probe| match rows[0].phenotype_id.as_ref() {
            "p0" if p0_stores.fetch_add(1, SeqCst) == 1 => {
                probe.wait_for_staged("p0");
                p0_ready.send(()).unwrap();
                recv(&p0_released);
                StoreStep::Fail("injected store failure in p0".to_string())
            }
            "p1" if p1_stores.fetch_add(1, SeqCst) == 1 => {
                probe.staging.store_batch(rows).unwrap();
                probe.wait_for("p1", |staged| staged == 2);
                probe.make_read_only("p1");
                recv(&p0_waiting);
                p0_go.send(()).unwrap();
                probe.wait_for("p0", |staged| staged == 0);
                StoreStep::Stored
            }
            _ => StoreStep::Delegate,
        },
    );
    let message = outcome.error_message.expect("p0 fails the run");
    assert!(
        message.contains("injected store failure in p0"),
        "{message}"
    );
    assert!(
        message.contains(
            "staged rows of chrom=chr1 phenotype_id=p1 could not be discarded; run aborted"
        ),
        "{message}"
    );
    assert_eq!(published, Vec::<String>::new());
}
