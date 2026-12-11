// Included into `genetic_entity_repo::tests`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names, including the S3 baseline and the cancellation children, would move.
/// The instrumentation must attribute the two remote read strategies to
/// different phases with the right request shape: footer planning reads
/// byte ranges, `download_remote` fetches whole objects. Unit tests of
/// `s3_io_profiling` alone cannot catch a call site that was never wired up,
/// or one wired to the wrong phase.
///
/// Counters are process-wide, so increases are asserted as lower bounds --
/// another test running concurrently can only add to them. The assertion
/// that carries the weight is the exact zero: nothing but a rangeless GET on
/// the footer phase can raise its whole-object count, so if planning ever
/// regresses to whole-object downloads this fails.
#[cfg(feature = "s3-io-profiling")]
#[test]
fn instrumentation_separates_range_reads_from_whole_object_downloads() {
    use empiroar_storage::s3_io_profiling::PhaseIo;

    fn phase(profiler: &S3IoProfiler, name: &str) -> PhaseIo {
        profiler
            .snapshot()
            .into_iter()
            .find(|(recorded, _)| *recorded == name)
            .map(|(_, io)| io)
            .unwrap_or_default()
    }

    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let tmp = build_large_dataset(1024);
    let roar_dir = tmp.path().join("dataset.roar");
    let local = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
        .expect("local repo open");
    let request = BlockPlanRequest::new(256);
    let local_blocks = local.plan_blocks(&request).expect("local plan blocks");

    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut file_sizes: Vec<(String, u64)> = Vec::new();
    let mut seen = HashSet::<String>::new();
    for block in &local_blocks {
        for segment in &block.row_groups {
            let file_path = segment.metadata.file_path.clone();
            if seen.insert(file_path.clone()) {
                let bytes = std::fs::read(roar_dir.join(&file_path))
                    .expect("read local parquet fixture bytes");
                file_sizes.push((file_path.clone(), bytes.len() as u64));
                ensure_object_store_runtime()
                    .block_on(store.put(&ObjectPath::from(file_path), Bytes::from(bytes).into()))
                    .expect("populate in-memory object store");
            }
        }
    }

    let profiler = S3IoProfiler::global();
    let footer_before = phase(&profiler, s3_phases::PLAN_BLOCKS_FOOTER);
    let download_before = phase(&profiler, s3_phases::GENOTYPE_WHOLE_FILE);

    let remote = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
        .expect("remote repo open")
        .with_object_store_for_test(Arc::clone(&store));
    let remote_blocks = remote.plan_blocks(&request).expect("remote plan blocks");
    assert!(!remote_blocks.is_empty(), "fixture must plan some blocks");

    let footer_after = phase(&profiler, s3_phases::PLAN_BLOCKS_FOOTER);
    assert!(
        footer_after.range_gets > footer_before.range_gets,
        "footer planning must be recorded as range GETs"
    );
    assert!(
        footer_after.range_bytes > footer_before.range_bytes,
        "footer planning must be recorded as bytes fetched"
    );
    assert_eq!(
        footer_after.whole_object_gets, footer_before.whole_object_gets,
        "footer planning must never fetch a whole object"
    );

    // The strategy this initiative exists to displace: one GET per file, the
    // whole file, regardless of what the caller goes on to decode.
    let (file_path, file_len) = file_sizes.first().cloned().expect("fixture file");
    let loader = ParquetFileLoader::new_remote(Arc::clone(&store));
    loader
        .open_builder(&file_path)
        .expect("remote open_builder");

    let download_after = phase(&profiler, s3_phases::GENOTYPE_WHOLE_FILE);
    assert!(
        download_after.whole_object_gets > download_before.whole_object_gets,
        "download_remote must be recorded as a whole-object GET"
    );
    assert!(
        download_after.whole_object_bytes - download_before.whole_object_bytes >= file_len,
        "a whole-object GET must be charged the entire file: {} bytes expected",
        file_len
    );

    profiler.report("instrumentation_separates_range_reads_from_whole_object_downloads");
}
/// Phase-0 baseline: the request shape and byte cost of the conditional
/// read path, as it stands today, over an S3-like store.
///
/// This is the deliverable the later read-path phases report their delta
/// against. It exists as an in-process harness rather than a CLI benchmark
/// because the quantity being measured is object-store traffic, and the only
/// store that can be pointed at a synthetic dataset with no credentials and
/// no network is an `InMemory` one -- wrapped here in `ThrottledStore` with a
/// per-GET wait so that trading bytes for requests, which is exactly what
/// row-group pruning does, shows up in wall clock as well as in byte counts.
///
/// The pattern reproduced is one locus over `ROUNDS` stepwise rounds, twice:
/// without `--label-ld` and with it.
/// - `get_by_variant_id` for the round's lead dosage
///   (`conditional/dosage.rs:73`),
/// - `get_by_variant_id` once per already-selected lead, which is the
///   singular-getter loop at `conditional/dosage.rs:96-113`,
/// - and, in the `--label-ld` arm, `stream_by_position` over the locus
///   (`conditional/runner.rs:710`, `compute_region_r2`).
///
/// Numbers are printed as JSON between markers for
/// an out-of-tree S3 I/O benchmark, which
/// records them under `baselines/` and diffs later runs against them. Only
/// invariants that must hold in *any* implementation are asserted here, so
/// that a phase which improves the numbers does not fail this test -- the
/// recorded baseline is the artifact that must be updated, deliberately.
///
/// Counters are process-wide, so the arm totals are only exact when this test
/// has the profiler to itself; the driver runs it alone with
/// `--test-threads=1` for that reason, and `DECODE_LOCK` keeps the other
/// remote-path tests out in a full run.
#[cfg(feature = "s3-io-profiling")]
#[test]
fn s3_io_baseline_for_the_conditional_read_pattern() {
    use empiroar_storage::s3_io_profiling::{PhaseIo, S3IoProfiler};
    use object_store::throttle::{ThrottleConfig, ThrottledStore};

    /// Rounds a stepwise conditional locus typically runs.
    const ROUNDS: usize = 4;
    /// Per-GET latency, matching the existing latency-sensitivity harness.
    const GET_LATENCY: std::time::Duration = std::time::Duration::from_millis(20);
    /// Per-byte cost, i.e. modelled bandwidth: 10 ns/byte is 100 MB/s, the
    /// order of a single-connection S3 GET.
    ///
    /// Without this the harness cannot express the trade-off it exists to
    /// measure. `wait_get_per_call` alone makes wall clock a pure function of
    /// request count, so row-group range reads -- which by construction swap
    /// bytes for requests -- can only ever look *worse* in time no matter how
    /// many bytes they avoid. With both terms charged, wall clock is
    /// `requests * GET_LATENCY + bytes * GET_BYTE_COST`, and which side wins
    /// depends on object size, which is the real answer.
    const GET_BYTE_COST: std::time::Duration = std::time::Duration::from_nanos(10);

    fn json_phases(rows: &[(&'static str, PhaseIo)]) -> String {
        rows.iter()
            .map(|(name, io)| {
                format!(
                    "{{\"phase\":\"{}\",\"bytes\":{},\"gets\":{},\"range_gets\":{},\
                         \"whole_object_gets\":{},\"range_bytes\":{},\"whole_object_bytes\":{},\
                         \"lists\":{},\"listed_objects\":{},\"heads\":{}}}",
                    name,
                    io.bytes(),
                    io.gets(),
                    io.range_gets,
                    io.whole_object_gets,
                    io.range_bytes,
                    io.whole_object_bytes,
                    io.lists,
                    io.listed_objects,
                    io.heads
                )
            })
            .collect::<Vec<_>>()
            .join(",")
    }

    let _guard = DECODE_LOCK.lock().expect("decode lock");
    let variant_count = 4096usize;
    let (tmp, sample_count) = build_s3_baseline_dataset(variant_count);
    let roar_dir = tmp.path().join("dataset.roar");
    let local = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
        .expect("local repo open");

    // Stage every file of the fixture in an in-memory store, then throttle it.
    let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut object_bytes = 0u64;
    let mut object_count = 0u64;
    for mappings in local.chrom_file_map.values() {
        for mapping in mappings {
            let bytes = std::fs::read(roar_dir.join(&mapping.file_path))
                .expect("read local parquet fixture bytes");
            object_bytes += bytes.len() as u64;
            object_count += 1;
            ensure_object_store_runtime()
                .block_on(inner.put(
                    &ObjectPath::from(mapping.file_path.clone()),
                    Bytes::from(bytes).into(),
                ))
                .expect("populate in-memory object store");
        }
    }
    assert!(
        object_count > 1,
        "the baseline needs a multi-file dataset to be representative"
    );
    let store: Arc<dyn ObjectStore> = Arc::new(ThrottledStore::new(
        inner,
        ThrottleConfig {
            wait_get_per_call: GET_LATENCY,
            wait_get_per_byte: GET_BYTE_COST,
            ..Default::default()
        },
    ));

    // A locus narrow enough that a pruning read path would touch one row
    // group: the first 8 variants of the fixture's first file.
    let locus_leads: Vec<String> = (0..ROUNDS)
        .map(|round| format!("chr1:{}:A:G", 1000 + round as u32))
        .collect();
    let locus_start = 1000u64;
    let locus_end = 1008u64;

    let repo = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
        .expect("remote repo open")
        .with_object_store_for_test(Arc::clone(&store));

    let profiler = S3IoProfiler::global();
    let mut arms: Vec<String> = Vec::new();
    for label_ld in [false, true] {
        profiler.reset();
        let started = std::time::Instant::now();
        for round in 0..ROUNDS {
            // The already-selected leads are re-read per round, one whole
            // object each, by the singular-getter loop in dosage.rs.
            for conditioned in &locus_leads[..round] {
                let genotype = repo
                    .get_by_variant_id(conditioned)
                    .expect("conditioning dosage read");
                assert!(
                    genotype.is_some(),
                    "conditioning variant {conditioned} must be present in the fixture"
                );
            }
            let lead = repo
                .get_by_variant_id(&locus_leads[round])
                .expect("lead dosage read");
            assert!(lead.is_some(), "round lead must be present in the fixture");
            if label_ld {
                let mut region_variants = 0usize;
                for chunk in repo
                    .stream_by_position("chr1", locus_start, locus_end)
                    .expect("region stream")
                {
                    region_variants += chunk.expect("region chunk").len();
                }
                assert!(
                    region_variants > 0,
                    "the locus stream must return the region's variants"
                );
            }
        }
        let elapsed_ms = started.elapsed().as_millis();
        let rows = profiler.snapshot();
        let total_bytes: u64 = rows.iter().map(|(_, io)| io.bytes()).sum();
        let total_whole: u64 = rows.iter().map(|(_, io)| io.whole_object_gets).sum();
        let total_gets: u64 = rows.iter().map(|(_, io)| io.gets()).sum();
        assert!(
            total_gets > 0 && total_bytes > 0,
            "the arm must have issued instrumented reads"
        );
        profiler.report(if label_ld {
            "baseline conditional locus, --label-ld"
        } else {
            "baseline conditional locus"
        });
        arms.push(format!(
            "{{\"arm\":\"{}\",\"rounds\":{},\"elapsed_ms\":{},\"total_bytes\":{},\
                 \"total_gets\":{},\"total_whole_object_gets\":{},\
                 \"bytes_as_multiple_of_dataset\":{:.2},\"phases\":[{}]}}",
            if label_ld { "label_ld" } else { "plain" },
            ROUNDS,
            elapsed_ms,
            total_bytes,
            total_gets,
            total_whole,
            total_bytes as f64 / object_bytes as f64,
            json_phases(&rows)
        ));
    }
    profiler.reset();

    println!("S3_IO_BASELINE_JSON_BEGIN");
    println!(
        "{{\"harness\":\"s3_io_baseline_for_the_conditional_read_pattern\",\
             \"store\":\"ThrottledStore<InMemory>\",\"get_latency_ms\":{},\
             \"get_byte_cost_ns\":{},\
             \"dataset\":{{\"objects\":{},\"object_bytes\":{},\"variants\":{},\"samples\":{}}},\
             \"arms\":[{}]}}",
        GET_LATENCY.as_millis(),
        GET_BYTE_COST.as_nanos(),
        object_count,
        object_bytes,
        variant_count,
        sample_count,
        arms.join(",")
    );
    println!("S3_IO_BASELINE_JSON_END");
}

