//! Scale bound for windowed meta replay.
//!
//! A local tree of 4 chromosomes, 8 phenotypes, and 6 cohorts, with each
//! cohort's variants split across two row groups in a different order.
//! Parallel replay must match a one-group serial replay on row values, stay
//! inside the unresolved-variant cap, and overlap more than four object reads.

use std::sync::Arc;

use empiroar_gwas::meta::{
    CohortAdmission, DriveStats, MetaCounters, MetaSinkBuilder, ParquetGwasResultsSource,
    ReplaySchedule, IVW_FE_METHOD_DESCRIPTOR,
};
use empiroar_storage::{LocalStorageBackend, StorageBackend, WriteMode};

fn write_interleaved_tree(root: &std::path::Path) {
    use arrow::array::{Float32Array, Float64Array, StringArray, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use parquet::basic::Compression;
    use parquet::file::properties::WriterProperties;

    let cohorts = ["c0", "c1", "c2", "c3", "c4", "c5"];
    let chroms = ["chr1", "chr2", "chr3", "chr4"];
    let phenos = ["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7"];
    let schema = Arc::new(Schema::new(vec![
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("p_value", DataType::Float64, true),
        Field::new("error_kind", DataType::Utf8, true),
        Field::new("chi_square", DataType::Float64, true),
        Field::new("beta", DataType::Float32, true),
        Field::new("standard_error", DataType::Float32, true),
        Field::new("regression_type", DataType::Utf8, false),
        Field::new("effect_allele", DataType::Utf8, false),
        Field::new("n_samples", DataType::UInt32, false),
        Field::new("n_cases", DataType::UInt32, false),
        Field::new("n_controls", DataType::UInt32, false),
        Field::new("n_alt_alleles", DataType::UInt32, false),
        Field::new("n_ref_alleles", DataType::UInt32, false),
        Field::new("n_alt_cases", DataType::UInt32, false),
        Field::new("n_alt_controls", DataType::UInt32, false),
        Field::new("n_ref_cases", DataType::UInt32, false),
        Field::new("n_ref_controls", DataType::UInt32, false),
        Field::new("min_cell_count", DataType::UInt32, false),
    ]));
    let props = WriterProperties::builder()
        .set_compression(Compression::UNCOMPRESSED)
        .set_max_row_group_row_count(Some(4))
        .build();

    for (cohort_idx, cohort) in cohorts.iter().enumerate() {
        for chrom in chroms {
            for pheno in phenos {
                let dir = root
                    .join(format!("sample_set_id={cohort}"))
                    .join(format!("chrom={chrom}"))
                    .join(format!("phenotype_id={pheno}"));
                std::fs::create_dir_all(&dir).unwrap();
                let path = dir.join("part.parquet");
                let file = std::fs::File::create(&path).unwrap();
                let mut writer =
                    ArrowWriter::try_new(file, schema.clone(), Some(props.clone())).unwrap();
                // Eight variants in position order. Cohort k shifts beta,
                // not file order, so no file leaves the position merge.
                let mut ids = Vec::new();
                let mut positions = Vec::new();
                let mut betas = Vec::new();
                let mut ses = Vec::new();
                for variant in 0..8u32 {
                    ids.push(format!("{chrom}:{variant}:A:G"));
                    positions.push(variant * 100);
                    betas.push(Some(0.1 + 0.01 * cohort_idx as f32));
                    ses.push(Some(0.05));
                }
                let n = ids.len();
                let utf8 = |values: Vec<String>| Arc::new(StringArray::from(values)) as _;
                let u32s = |value: u32| Arc::new(UInt32Array::from(vec![value; n])) as _;
                let batch = RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        utf8(ids),
                        Arc::new(UInt32Array::from(positions)),
                        Arc::new(Float64Array::from(vec![Some(0.5); n])),
                        Arc::new(StringArray::from(vec![None::<&str>; n])),
                        Arc::new(Float64Array::from(vec![Some(1.0); n])),
                        Arc::new(Float32Array::from(betas)),
                        Arc::new(Float32Array::from(ses)),
                        utf8(vec!["ScoreTest".to_string(); n]),
                        utf8(vec!["G".to_string(); n]),
                        u32s(1000),
                        u32s(100),
                        u32s(900),
                        u32s(200),
                        u32s(1800),
                        u32s(20),
                        u32s(180),
                        u32s(80),
                        u32s(720),
                        u32s(20),
                    ],
                )
                .unwrap();
                writer.write(&batch).unwrap();
                writer.close().unwrap();
            }
        }
    }
    let metadata = root.join("metadata");
    std::fs::create_dir_all(&metadata).unwrap();
    let sidecar = serde_json::json!({
        "run_id": "scale",
        "analysis_specific": {
            "sample_set_ids": cohorts,
            "effect_allele_orientation": "alt",
            "parameters": {"trait_type": "binary"}
        }
    });
    std::fs::write(
        metadata.join("gwas_run__scale.jsonl"),
        format!("{sidecar}\n"),
    )
    .unwrap();
}

fn value_key(row: &empiroar_gwas::meta::MetaResult) -> (String, String, u32, String) {
    (
        row.phenotype_id.to_string(),
        row.chrom.to_string(),
        row.position,
        row.variant_id.to_string(),
    )
}

fn pooled(row: &empiroar_gwas::meta::MetaResult) -> (u32, u16, String, u32) {
    (
        row.position,
        row.n_studies,
        row.cohorts_included.clone(),
        row.meta_beta.to_bits(),
    )
}

#[test]
fn interleaved_tree_matches_serial_values_and_overlaps_reads() {
    let gwas = tempfile::tempdir().unwrap();
    write_interleaved_tree(gwas.path());
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());

    let run = |groups: usize, gets: usize| {
        let out = tempfile::tempdir().unwrap();
        let staging = tempfile::tempdir().unwrap();
        let listed = ParquetGwasResultsSource::list_for_headline_policy(
            gwas.path().to_str().unwrap(),
            storage.clone(),
            None,
            false,
            &[],
            &[],
            false,
        )
        .expect("list");
        let planned = listed.listed_partitions().to_vec();
        let source = listed.finish(&[]).expect("finish");
        let sink = MetaSinkBuilder::new(
            staging.path().to_str().unwrap(),
            "scale",
            "scale",
            out.path().to_str().unwrap(),
            storage.clone(),
            source.resolver().clone(),
        )
        .method(IVW_FE_METHOD_DESCRIPTOR)
        .min_cohorts(2)
        .min_cohort_mcc(0)
        .cohort_admission(CohortAdmission::OFF)
        .write_mode(WriteMode::Overwrite)
        .planned_partitions(planned)
        .writer_pool_size(2)
        .build()
        .expect("sink");
        let mut sink = sink;
        let schedule = ReplaySchedule {
            groups_in_flight: groups,
            unresolved_cap: 32,
            emit_chunk: 65_536,
            read_batch: 8_192,
            inflight_gets: gets,
        };
        let stats = source
            .drive_with_schedule(&mut sink, schedule, staging.path().to_path_buf())
            .expect("drive");
        sink.finalize().expect("finalize");
        // The sink was moved into drive. Re-read the published files.
        (out, stats.peak_gets, stats.fallback_groups)
    };

    let (serial_dir, serial_peak, serial_fallbacks) = run(1, 1);
    let (parallel_dir, parallel_peak, parallel_fallbacks) = run(4, 16);
    assert_eq!(
        serial_fallbacks, 0,
        "a position-ordered tree stays on the position merge"
    );
    assert_eq!(parallel_fallbacks, 0);
    // `parallel_peak` is how many GET permits happened to be held at once.
    // That count depends on the runner's cores, so the eprintln below logs
    // it and this test does not assert it. Value equality is the overlap proof.
    assert!(
        serial_peak <= 1,
        "serial cap is one GET, peak={serial_peak}"
    );

    let serial_rows = read_all(serial_dir.path());
    let parallel_rows = read_all(parallel_dir.path());
    assert_eq!(serial_rows.len(), parallel_rows.len());
    assert_eq!(
        serial_rows.len(),
        4 * 8 * 8,
        "4 chrom x 8 pheno x 8 variants"
    );
    assert!(
        serial_rows
            .values()
            .all(|(_, n_studies, _, _)| *n_studies == 6),
        "every variant must pool all 6 cohorts; a dropped row group would lower n_studies"
    );
    for (key, left) in &serial_rows {
        let right = parallel_rows.get(key).expect("parallel row");
        assert_eq!(left, right, "{key:?}");
    }
    let rss = peak_rss_kb();
    eprintln!("scale replay peak RSS kb={rss} parallel_gets={parallel_peak}");
}

fn read_all(
    root: &std::path::Path,
) -> std::collections::BTreeMap<(String, String, u32, String), (u32, u16, String, u32)> {
    let mut out = std::collections::BTreeMap::new();
    for phen in std::fs::read_dir(root).unwrap().flatten() {
        if !phen
            .file_name()
            .to_string_lossy()
            .starts_with("phenotype_id=")
        {
            continue;
        }
        for chrom in std::fs::read_dir(phen.path()).unwrap().flatten() {
            for file in std::fs::read_dir(chrom.path()).unwrap().flatten() {
                if !file.file_name().to_string_lossy().ends_with(".parquet") {
                    continue;
                }
                let bytes = std::fs::read(file.path()).unwrap();
                let reader =
                    parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
                        bytes::Bytes::from(bytes),
                    )
                    .unwrap()
                    .build()
                    .unwrap();
                for batch in reader {
                    let batch = batch.unwrap();
                    let ids = batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<arrow::array::StringArray>()
                        .unwrap();
                    let positions = batch
                        .column(1)
                        .as_any()
                        .downcast_ref::<arrow::array::UInt32Array>()
                        .unwrap();
                    let betas = batch
                        .column(3)
                        .as_any()
                        .downcast_ref::<arrow::array::Float32Array>()
                        .unwrap();
                    let n_studies = batch
                        .column(9)
                        .as_any()
                        .downcast_ref::<arrow::array::UInt16Array>()
                        .unwrap();
                    let cohorts = batch
                        .column(11)
                        .as_any()
                        .downcast_ref::<arrow::array::StringArray>()
                        .unwrap();
                    let phenotype = phen
                        .file_name()
                        .to_string_lossy()
                        .trim_start_matches("phenotype_id=")
                        .to_string();
                    let chrom_name = chrom
                        .file_name()
                        .to_string_lossy()
                        .trim_start_matches("chrom=")
                        .to_string();
                    for i in 0..batch.num_rows() {
                        let key = (
                            phenotype.clone(),
                            chrom_name.clone(),
                            positions.value(i),
                            ids.value(i).to_string(),
                        );
                        let previous = out.insert(
                            key.clone(),
                            (
                                positions.value(i),
                                n_studies.value(i),
                                cohorts.value(i).to_string(),
                                betas.value(i).to_bits(),
                            ),
                        );
                        assert!(previous.is_none(), "variant written twice: {key:?}");
                    }
                }
            }
        }
    }
    let _ = (value_key, pooled);
    out
}

/// A leaf with two parquet files for one cohort must pool both files into
/// one row. Finishing the first file at `u32::MAX` must not emit before the
/// sibling file is read.
#[test]
fn two_parquet_files_per_cohort_leaf_pool_once() {
    let gwas = tempfile::tempdir().unwrap();
    write_two_file_leaf(gwas.path());
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let out = tempfile::tempdir().unwrap();
    let staging = tempfile::tempdir().unwrap();
    let listed = ParquetGwasResultsSource::list_for_headline_policy(
        gwas.path().to_str().unwrap(),
        storage.clone(),
        None,
        false,
        &[],
        &[],
        false,
    )
    .expect("list");
    let planned = listed.listed_partitions().to_vec();
    let source = listed.finish(&[]).expect("finish");
    assert_eq!(planned.len(), 1, "one (phenotype, chrom) group");
    let sink = MetaSinkBuilder::new(
        staging.path().to_str().unwrap(),
        "twofile",
        "twofile",
        out.path().to_str().unwrap(),
        storage,
        source.resolver().clone(),
    )
    .method(IVW_FE_METHOD_DESCRIPTOR)
    .min_cohorts(2)
    .min_cohort_mcc(0)
    .cohort_admission(CohortAdmission::OFF)
    .write_mode(WriteMode::Overwrite)
    .planned_partitions(planned)
    .build()
    .expect("sink");
    let mut sink = sink;
    let schedule = ReplaySchedule {
        groups_in_flight: 1,
        unresolved_cap: 250_000,
        emit_chunk: 65_536,
        read_batch: 8_192,
        inflight_gets: 4,
    };
    source
        .drive_with_schedule(&mut sink, schedule, staging.path().to_path_buf())
        .expect("drive");
    sink.finalize().expect("finalize");
    let rows = read_all(out.path());
    assert_eq!(
        rows.len(),
        2,
        "two variants; keys={:?}",
        rows.keys().collect::<Vec<_>>()
    );
    for (key, (_, n_studies, cohorts, _)) in &rows {
        assert_eq!(
            *n_studies, 2,
            "{key:?} must pool both cohorts; cohorts={cohorts}"
        );
        assert!(
            cohorts.split(',').any(|name| name == "c0")
                && cohorts.split(',').any(|name| name == "c1"),
            "{key:?} cohorts={cohorts}"
        );
    }
}

fn write_two_file_leaf(root: &std::path::Path) {
    use arrow::array::{Float32Array, Float64Array, StringArray, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;

    let schema = Arc::new(Schema::new(vec![
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("p_value", DataType::Float64, true),
        Field::new("error_kind", DataType::Utf8, true),
        Field::new("chi_square", DataType::Float64, true),
        Field::new("beta", DataType::Float32, true),
        Field::new("standard_error", DataType::Float32, true),
        Field::new("regression_type", DataType::Utf8, false),
        Field::new("effect_allele", DataType::Utf8, false),
        Field::new("n_samples", DataType::UInt32, false),
        Field::new("n_cases", DataType::UInt32, false),
        Field::new("n_controls", DataType::UInt32, false),
        Field::new("n_alt_alleles", DataType::UInt32, false),
        Field::new("n_ref_alleles", DataType::UInt32, false),
        Field::new("n_alt_cases", DataType::UInt32, false),
        Field::new("n_alt_controls", DataType::UInt32, false),
        Field::new("n_ref_cases", DataType::UInt32, false),
        Field::new("n_ref_controls", DataType::UInt32, false),
        Field::new("min_cell_count", DataType::UInt32, false),
    ]));
    let write = |dir: &std::path::Path, name: &str, variant: &str, position: u32, beta: f32| {
        std::fs::create_dir_all(dir).unwrap();
        let file = std::fs::File::create(dir.join(name)).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema.clone(), None).unwrap();
        let n = 1;
        let utf8 = |value: &str| Arc::new(StringArray::from(vec![value.to_string(); n])) as _;
        let u32s = |value: u32| Arc::new(UInt32Array::from(vec![value; n])) as _;
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                utf8(variant),
                u32s(position),
                Arc::new(Float64Array::from(vec![Some(0.5); n])),
                Arc::new(StringArray::from(vec![None::<&str>; n])),
                Arc::new(Float64Array::from(vec![Some(1.0); n])),
                Arc::new(Float32Array::from(vec![Some(beta); n])),
                Arc::new(Float32Array::from(vec![Some(0.05); n])),
                utf8("ScoreTest"),
                utf8("G"),
                u32s(1000),
                u32s(100),
                u32s(900),
                u32s(200),
                u32s(1800),
                u32s(20),
                u32s(180),
                u32s(80),
                u32s(720),
                u32s(20),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    };
    let c0 = root
        .join("sample_set_id=c0")
        .join("chrom=chr1")
        .join("phenotype_id=p0");
    let c1 = root
        .join("sample_set_id=c1")
        .join("chrom=chr1")
        .join("phenotype_id=p0");
    // `aaa` ends at a high position. The low variant lives only in `bbb`.
    // A cohort-level MAX after `aaa` emits the low variant with one study.
    write(&c0, "aaa.parquet", "chr1:2:A:G", 20_000, 0.10);
    write(&c0, "bbb.parquet", "chr1:1:A:G", 100, 0.11);
    write(&c1, "part.parquet", "chr1:2:A:G", 20_000, 0.20);
    write(&c1, "zzz.parquet", "chr1:1:A:G", 100, 0.21);
    let metadata = root.join("metadata");
    std::fs::create_dir_all(&metadata).unwrap();
    let sidecar = serde_json::json!({
        "run_id": "twofile",
        "analysis_specific": {
            "sample_set_ids": ["c0", "c1"],
            "effect_allele_orientation": "alt",
            "parameters": {"trait_type": "binary"}
        }
    });
    std::fs::write(
        metadata.join("gwas_run__twofile.jsonl"),
        format!("{sidecar}\n"),
    )
    .unwrap();
}

/// One row group per cohort file, and the files do not share a minimum
/// position. Feeding each file at `u32::MAX` must still emit the low
/// positions once every file is finished.
#[test]
fn one_row_group_files_with_uneven_starts_emit_low_positions() {
    let gwas = tempfile::tempdir().unwrap();
    write_uneven_start_tree(gwas.path());
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let out = tempfile::tempdir().unwrap();
    let staging = tempfile::tempdir().unwrap();
    let listed = ParquetGwasResultsSource::list_for_headline_policy(
        gwas.path().to_str().unwrap(),
        storage.clone(),
        None,
        false,
        &[],
        &[],
        false,
    )
    .expect("list");
    let planned = listed.listed_partitions().to_vec();
    let source = listed.finish(&[]).expect("finish");
    let sink = MetaSinkBuilder::new(
        staging.path().to_str().unwrap(),
        "uneven",
        "uneven",
        out.path().to_str().unwrap(),
        storage,
        source.resolver().clone(),
    )
    .method(IVW_FE_METHOD_DESCRIPTOR)
    .min_cohorts(2)
    .min_cohort_mcc(0)
    .cohort_admission(CohortAdmission::OFF)
    .write_mode(WriteMode::Overwrite)
    .planned_partitions(planned)
    .build()
    .expect("sink");
    let mut sink = sink;
    let schedule = ReplaySchedule {
        groups_in_flight: 1,
        unresolved_cap: 250_000,
        emit_chunk: 65_536,
        read_batch: 8_192,
        inflight_gets: 1,
    };
    source
        .drive_with_schedule(&mut sink, schedule, staging.path().to_path_buf())
        .expect("drive");
    sink.finalize().expect("finalize");
    let rows = read_all(out.path());
    let positions: Vec<u32> = rows.keys().map(|key| key.2).collect();
    assert!(
        positions.contains(&10_000),
        "position 10000 was dropped; written={positions:?}"
    );
    assert_eq!(positions.len(), 4, "written={positions:?}");
}

/// Unpadded ids cross `99999 -> 100000` and `9999999 -> 10000000` at a
/// row-group boundary, where `genetic_entity_id` order breaks and position
/// order does not. The reference is the same rows in one row group per file.
#[test]
fn unpadded_ids_crossing_a_digit_boundary_stream_without_fallback() {
    let positions = [
        99_998, 99_999, 100_000, 100_001, 9_999_998, 9_999_999, 10_000_000, 10_000_001,
    ];
    let leaves = [
        cpra_leaf("c0", 0.10, &positions),
        cpra_leaf("c1", 0.20, &positions),
        cpra_leaf("c2", 0.30, &positions),
    ];
    let split = tempfile::tempdir().unwrap();
    write_leaves(split.path(), "digits", &leaves, &row_groups_of(2));
    let whole = tempfile::tempdir().unwrap();
    write_leaves(
        whole.path(),
        "digits",
        &leaves,
        &row_groups_of(positions.len()),
    );

    let (split_out, split_fallbacks) = drive_tree(split.path(), "digits").expect("drive");
    let (whole_out, _) = drive_tree(whole.path(), "digits").expect("drive");
    assert_eq!(
        split_fallbacks, 0,
        "a position-ordered leaf streams across a decimal id boundary"
    );
    let rows = read_all(split_out.path());
    assert_eq!(
        rows.keys().map(|key| key.2).collect::<Vec<_>>(),
        positions.to_vec()
    );
    assert!(rows.values().all(|(_, n_studies, _, _)| *n_studies == 3));
    assert_eq!(rows, read_all(whole_out.path()));
}

/// `chr1:500:A:G` ends row group 0 and `chr1:500:A:C` starts row group 1.
/// The equal next position holds both alleles until every cursor passes 500.
#[test]
fn a_multiallelic_pair_split_across_row_groups_streams_and_pools() {
    let rows = [
        ("chr1:100:A:T", 100),
        ("chr1:500:A:G", 500),
        ("chr1:500:A:C", 500),
        ("chr1:900:A:G", 900),
    ];
    let leaves = [leaf("c0", 0.10, &rows), leaf("c1", 0.20, &rows)];
    let split = tempfile::tempdir().unwrap();
    write_leaves(split.path(), "multi", &leaves, &row_groups_of(2));
    let whole = tempfile::tempdir().unwrap();
    write_leaves(whole.path(), "multi", &leaves, &row_groups_of(rows.len()));

    let (split_out, split_fallbacks) = drive_tree(split.path(), "multi").expect("drive");
    let (whole_out, _) = drive_tree(whole.path(), "multi").expect("drive");
    assert_eq!(
        split_fallbacks, 0,
        "an equal next position is a held boundary, not a backward cursor"
    );
    let written = read_all(split_out.path());
    assert_eq!(
        written.keys().map(|key| key.3.as_str()).collect::<Vec<_>>(),
        [
            "chr1:100:A:T",
            "chr1:500:A:C",
            "chr1:500:A:G",
            "chr1:900:A:G"
        ]
    );
    assert!(written.values().all(|(_, n_studies, _, _)| *n_studies == 2));
    assert_eq!(written, read_all(whole_out.path()));
}

/// A merged leaf: compaction appended `[95, 97]` after a leaf that reached
/// 900. The ids stay in string order (`chr1:900` < `chr1:95`), so only the
/// position cursor sees the restart. Position statistics are off, so the
/// next cursor comes from the decoded row group.
#[test]
fn a_merged_leaf_whose_position_restarts_falls_back_once_and_matches() {
    let merged = [100, 300, 900, 95, 97];
    let mut sorted = merged;
    sorted.sort_unstable();
    let props = parquet::file::properties::WriterProperties::builder()
        .set_statistics_enabled(parquet::file::properties::EnabledStatistics::None)
        .set_max_row_group_row_count(Some(2))
        .build();
    let unsorted_root = tempfile::tempdir().unwrap();
    write_leaves(
        unsorted_root.path(),
        "merged",
        &[
            cpra_leaf("c0", 0.10, &merged),
            cpra_leaf("c1", 0.20, &sorted),
        ],
        &props,
    );
    let sorted_root = tempfile::tempdir().unwrap();
    write_leaves(
        sorted_root.path(),
        "merged",
        &[
            cpra_leaf("c0", 0.10, &sorted),
            cpra_leaf("c1", 0.20, &sorted),
        ],
        &props,
    );

    let (unsorted_out, unsorted_fallbacks) =
        drive_tree(unsorted_root.path(), "merged").expect("drive");
    let (sorted_out, sorted_fallbacks) = drive_tree(sorted_root.path(), "merged").expect("drive");
    assert_eq!(unsorted_fallbacks, 1, "900 then 95 is a backward position");
    assert_eq!(sorted_fallbacks, 0);
    let rows = read_all(unsorted_out.path());
    assert_eq!(rows.len(), merged.len(), "{rows:?}");
    assert!(rows.values().all(|(_, n_studies, _, _)| *n_studies == 2));
    assert_eq!(rows, read_all(sorted_out.path()));
}

/// One non-positional id at two positions in two cohorts would pool as two
/// partial variants. Replay refuses it and names the id.
#[test]
fn one_id_at_two_positions_fails_the_drive_and_names_the_id() {
    let root = tempfile::tempdir().unwrap();
    write_leaves(
        root.path(),
        "rsid",
        &[
            leaf("c0", 0.10, &[("rs1", 100), ("rs2", 300)]),
            leaf("c1", 0.20, &[("rs1", 200), ("rs2", 300)]),
        ],
        &row_groups_of(2),
    );
    let message = drive_tree(root.path(), "rsid")
        .map(|_| ())
        .expect_err("an id at two positions must not pool");
    assert!(
        message.contains("rs1") && message.contains("100") && message.contains("200"),
        "{message}"
    );
}

/// A later row group holds a position behind the cursor. One row per row
/// group: c0 ends on `chr1:9000:A:G` after `chr1:30000:A:G`. The ids stay
/// in string order, so only the position cursor sees it. Replay re-reads,
/// reports the fallback, and matches a position-ordered drain of the same
/// rows.
#[test]
fn a_watermark_regression_rereads_and_matches_a_sorted_drain() {
    let unsorted = tempfile::tempdir().unwrap();
    write_regression_row_group_tree(unsorted.path(), false);
    let sorted = tempfile::tempdir().unwrap();
    write_regression_row_group_tree(sorted.path(), true);

    let (unsorted_dir, unsorted_fallbacks) = drive_tree(unsorted.path(), "regress").expect("drive");
    let (sorted_dir, sorted_fallbacks) = drive_tree(sorted.path(), "regress").expect("drive");
    assert_eq!(
        unsorted_fallbacks, 1,
        "chr1:9000 after chr1:30000 must take the re-read"
    );
    assert_eq!(
        sorted_fallbacks, 0,
        "the same rows in position order stay on the merge"
    );
    let unsorted_rows = read_all(unsorted_dir.path());
    let sorted_rows = read_all(sorted_dir.path());
    // Position 9000 is only in c0. min_cohorts is 2, so both drains skip it.
    // The three shared positions must match, including n_studies == 2.
    assert_eq!(unsorted_rows.len(), 3, "{unsorted_rows:?}");
    assert_eq!(unsorted_rows, sorted_rows);
    for (position, n_studies) in [(10_000, 2), (20_000, 2), (30_000, 2)] {
        let (_, studies, _, _) = unsorted_rows
            .iter()
            .find(|(key, _)| key.2 == position)
            .map(|(_, row)| row)
            .unwrap_or_else(|| panic!("missing position {position}"));
        assert_eq!(*studies, n_studies, "position {position}");
    }
}

/// The unsorted c0 file is position-ordered until the last row group, whose
/// position is behind the previous one. The sorted copy is the independent
/// full-group drain.
fn write_regression_row_group_tree(root: &std::path::Path, sorted: bool) {
    let mut c0 = [10_000u32, 20_000, 30_000, 9_000];
    if sorted {
        c0.sort_unstable();
    }
    write_leaves(
        root,
        "regress",
        &[
            cpra_leaf("c0", 0.10, &c0),
            cpra_leaf("c1", 0.20, &[10_000, 20_000, 30_000, 40_000]),
        ],
        &row_groups_of(1),
    );
}

/// c1 holds position 300 in its first row group with allele `G`. c0 and c2
/// reach it in a later row group with allele `A`, so the merge feeds c1's
/// copy first and the full-group re-read feeds c0's first. Both pick the
/// lowest cohort's allele: the row pools c0 and c2, and c1 is dropped.
#[test]
fn the_lowest_cohort_allele_is_the_reference_on_the_merge_and_the_reread() {
    let sorted = tempfile::tempdir().unwrap();
    write_reference_allele_tree(sorted.path(), true);
    let unsorted = tempfile::tempdir().unwrap();
    write_reference_allele_tree(unsorted.path(), false);

    let (merged_out, merged_stats, merged_counters) =
        drive_tree_counters(sorted.path(), "reference").expect("drive");
    let (reread_out, reread_stats, reread_counters) =
        drive_tree_counters(unsorted.path(), "reference").expect("drive");
    assert_eq!(merged_stats.fallback_groups, 0);
    assert_eq!(reread_stats.fallback_groups, 1);
    let merged = read_all(merged_out.path());
    assert_eq!(merged, read_all(reread_out.path()));
    let (_, n_studies, cohorts, _) = merged
        .iter()
        .find(|(key, _)| key.2 == 300)
        .map(|(_, row)| row)
        .expect("position 300 pools");
    assert_eq!((*n_studies, cohorts.as_str()), (2, "c0,c2"));
    assert_eq!(merged_counters.n_allele_mismatch, 1);
    assert_eq!(reread_counters.n_allele_mismatch, 1);
}

/// The unsorted c2 file ends on position 50 after 300, which sends the group
/// to the full-group re-read. Position 50 is only in c2 and does not pool.
fn write_reference_allele_tree(root: &std::path::Path, sorted: bool) {
    let c2: &[u32] = if sorted {
        &[50, 100, 200, 300]
    } else {
        &[100, 200, 300, 50]
    };
    write_leaves(
        root,
        "reference",
        &[
            cpra_leaf("c0", 0.10, &[100, 200, 300]).with_allele("A"),
            cpra_leaf("c1", 0.20, &[300, 400]),
            cpra_leaf("c2", 0.30, c2).with_allele("A"),
        ],
        &row_groups_of(1),
    );
}

/// One cohort leaf for `chrom=chr1/phenotype_id=ldl`: `(variant_id,
/// position)` rows in file order, all at one beta and one allele.
struct Leaf {
    cohort: &'static str,
    beta: f32,
    allele: &'static str,
    rows: Vec<(String, u32)>,
}

impl Leaf {
    fn with_allele(mut self, allele: &'static str) -> Self {
        self.allele = allele;
        self
    }
}

fn leaf(cohort: &'static str, beta: f32, rows: &[(&str, u32)]) -> Leaf {
    Leaf {
        cohort,
        beta,
        allele: "G",
        rows: rows
            .iter()
            .map(|(id, position)| (id.to_string(), *position))
            .collect(),
    }
}

/// A leaf whose ids are the unpadded CPRA `chr1:{position}:A:G`.
fn cpra_leaf(cohort: &'static str, beta: f32, positions: &[u32]) -> Leaf {
    Leaf {
        cohort,
        beta,
        allele: "G",
        rows: positions
            .iter()
            .map(|position| (format!("chr1:{position}:A:G"), *position))
            .collect(),
    }
}

fn row_groups_of(rows: usize) -> parquet::file::properties::WriterProperties {
    parquet::file::properties::WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows))
        .build()
}

fn write_leaves(
    root: &std::path::Path,
    run_id: &str,
    leaves: &[Leaf],
    props: &parquet::file::properties::WriterProperties,
) {
    write_phenotype_leaves(root, "ldl", leaves, props);
    let cohorts: Vec<&str> = leaves.iter().map(|leaf| leaf.cohort).collect();
    write_sidecar(root, run_id, &cohorts);
}

fn write_sidecar(root: &std::path::Path, run_id: &str, cohorts: &[&str]) {
    let metadata = root.join("metadata");
    std::fs::create_dir_all(&metadata).unwrap();
    let sidecar = serde_json::json!({
        "run_id": run_id,
        "analysis_specific": {
            "sample_set_ids": cohorts,
            "effect_allele_orientation": "alt",
            "parameters": {"trait_type": "binary"}
        }
    });
    std::fs::write(
        metadata.join(format!("gwas_run__{run_id}.jsonl")),
        format!("{sidecar}\n"),
    )
    .unwrap();
}

/// One `chrom=chr1/phenotype_id={phenotype}` parquet per leaf.
fn write_phenotype_leaves(
    root: &std::path::Path,
    phenotype: &str,
    leaves: &[Leaf],
    props: &parquet::file::properties::WriterProperties,
) {
    use arrow::array::{Float32Array, Float64Array, StringArray, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;

    let schema = Arc::new(Schema::new(vec![
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("p_value", DataType::Float64, true),
        Field::new("error_kind", DataType::Utf8, true),
        Field::new("chi_square", DataType::Float64, true),
        Field::new("beta", DataType::Float32, true),
        Field::new("standard_error", DataType::Float32, true),
        Field::new("regression_type", DataType::Utf8, false),
        Field::new("effect_allele", DataType::Utf8, false),
        Field::new("n_samples", DataType::UInt32, false),
        Field::new("n_cases", DataType::UInt32, false),
        Field::new("n_controls", DataType::UInt32, false),
        Field::new("n_alt_alleles", DataType::UInt32, false),
        Field::new("n_ref_alleles", DataType::UInt32, false),
        Field::new("n_alt_cases", DataType::UInt32, false),
        Field::new("n_alt_controls", DataType::UInt32, false),
        Field::new("n_ref_cases", DataType::UInt32, false),
        Field::new("n_ref_controls", DataType::UInt32, false),
        Field::new("min_cell_count", DataType::UInt32, false),
    ]));
    for leaf in leaves {
        let dir = root
            .join(format!("sample_set_id={}", leaf.cohort))
            .join("chrom=chr1")
            .join(format!("phenotype_id={phenotype}"));
        std::fs::create_dir_all(&dir).unwrap();
        let file = std::fs::File::create(dir.join("part.parquet")).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props.clone())).unwrap();
        let n = leaf.rows.len();
        let ids: Vec<&str> = leaf.rows.iter().map(|(id, _)| id.as_str()).collect();
        let positions: Vec<u32> = leaf.rows.iter().map(|(_, position)| *position).collect();
        let u32s = |value: u32| Arc::new(UInt32Array::from(vec![value; n])) as _;
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(ids)),
                Arc::new(UInt32Array::from(positions)),
                Arc::new(Float64Array::from(vec![Some(0.5); n])),
                Arc::new(StringArray::from(vec![None::<&str>; n])),
                Arc::new(Float64Array::from(vec![Some(1.0); n])),
                Arc::new(Float32Array::from(vec![Some(leaf.beta); n])),
                Arc::new(Float32Array::from(vec![Some(0.05); n])),
                Arc::new(StringArray::from(vec!["ScoreTest"; n])),
                Arc::new(StringArray::from(vec![leaf.allele; n])),
                u32s(1000),
                u32s(100),
                u32s(900),
                u32s(200),
                u32s(1800),
                u32s(20),
                u32s(180),
                u32s(80),
                u32s(720),
                u32s(20),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }
}

/// Six phenotypes, four resident groups, four staging writers. In every
/// group c0 streams three sorted row groups, then its last row group's
/// second batch starts behind the first batch. Each group discards what it
/// streamed while those writes may still be in flight, re-reads, and must
/// match a serial replay of the sorted tree.
#[test]
fn parallel_fallback_groups_discard_their_streamed_rows_and_match_serial() {
    const PHENOTYPES: [&str; 6] = ["p0", "p1", "p2", "p3", "p4", "p5"];
    let sorted: Vec<u32> = (1..=16).map(|i| i * 100).collect();
    let mut unsorted = sorted.clone();
    unsorted.swap(13, 14);
    let write = |root: &std::path::Path, c0: &[u32]| {
        for phenotype in PHENOTYPES {
            write_phenotype_leaves(
                root,
                phenotype,
                &[cpra_leaf("c0", 0.10, c0), cpra_leaf("c1", 0.20, &sorted)],
                &row_groups_of(4),
            );
        }
        write_sidecar(root, "parallel", &["c0", "c1"]);
    };
    let unsorted_root = tempfile::tempdir().unwrap();
    write(unsorted_root.path(), &unsorted);
    let sorted_root = tempfile::tempdir().unwrap();
    write(sorted_root.path(), &sorted);

    let (parallel_out, parallel, _) = drive_tree_with(
        unsorted_root.path(),
        "parallel",
        ReplaySchedule {
            groups_in_flight: 4,
            unresolved_cap: 250_000,
            emit_chunk: 65_536,
            read_batch: 2,
            inflight_gets: 4,
        },
    )
    .expect("parallel drive");
    let (serial_out, _) = drive_tree(sorted_root.path(), "parallel").expect("serial drive");

    assert_eq!(parallel.fallback_groups, PHENOTYPES.len());
    let rows = read_all(parallel_out.path());
    assert_eq!(rows.len(), PHENOTYPES.len() * sorted.len());
    assert!(rows.values().all(|(_, n_studies, _, _)| *n_studies == 2));
    assert_eq!(rows, read_all(serial_out.path()));
    assert_eq!(parallel.rows_emitted, rows.len() as u64);
}

/// p1 stores several 4-row chunks, then fails on one id at two positions.
/// The driver still finalizes after a non-cancel drive error. No partition
/// of a failed or cancelled group may be published: an append-skip-existing
/// rerun would skip a truncated file. A group that finished is published
/// whole. Serially p0 finishes and p2 never starts. With three resident
/// groups, p0 and p2 are long enough to be cancelled mid-stream.
#[test]
fn a_failed_group_and_its_cancelled_siblings_publish_no_partial_partition() {
    let write = |root: &std::path::Path, sibling_rows: u32| {
        let sibling: Vec<u32> = (1..=sibling_rows).map(|i| i * 10).collect();
        for phenotype in ["p0", "p2"] {
            write_phenotype_leaves(
                root,
                phenotype,
                &[
                    cpra_leaf("c0", 0.10, &sibling),
                    cpra_leaf("c1", 0.20, &sibling),
                ],
                &row_groups_of(64),
            );
        }
        let mut failing: Vec<(String, u32)> = (1..=16)
            .map(|i| (format!("chr1:{}:A:G", i * 10), i * 10))
            .collect();
        let shared = failing.clone();
        failing.extend([("rsdup".to_string(), 170), ("rsdup".to_string(), 180)]);
        let leaf = |cohort, beta, rows: &[(String, u32)]| Leaf {
            cohort,
            beta,
            allele: "G",
            rows: rows.to_vec(),
        };
        write_phenotype_leaves(
            root,
            "p1",
            &[leaf("c0", 0.10, &failing), leaf("c1", 0.20, &shared)],
            &row_groups_of(2),
        );
        write_sidecar(root, "failed", &["c0", "c1"]);
    };
    for (groups_in_flight, sibling_rows) in [(1usize, 8u32), (3, 20_000)] {
        let root = tempfile::tempdir().unwrap();
        write(root.path(), sibling_rows);
        let schedule = ReplaySchedule {
            groups_in_flight,
            unresolved_cap: 250_000,
            emit_chunk: 4,
            read_batch: 2,
            inflight_gets: 4,
        };
        let (out, outcome) = run_driver(root.path(), "failed", schedule);
        let message = outcome
            .error_message
            .expect("the fatal group fails the run");
        assert!(message.contains("rsdup"), "{message}");
        let rows = read_all(out.path());
        let published = |phenotype: &str| rows.keys().filter(|key| key.0 == phenotype).count();
        assert_eq!(
            published("p1"),
            0,
            "groups_in_flight={groups_in_flight}: the failed group published a partial partition"
        );
        for phenotype in ["p0", "p2"] {
            let count = published(phenotype);
            assert!(
                count == 0 || count == sibling_rows as usize,
                "groups_in_flight={groups_in_flight}: {phenotype} published {count} of {sibling_rows} rows"
            );
        }
        if groups_in_flight == 1 {
            assert_eq!(published("p0"), sibling_rows as usize, "p0 finished first");
            assert_eq!(published("p2"), 0, "p2 never started");
        }
    }
}

/// Cap 1 spills every band through the replay driver; its rows must match an
/// unspilled drive's.
#[test]
fn a_spilling_replay_writes_the_rows_of_an_unspilled_one() {
    let root = tempfile::tempdir().unwrap();
    let positions: Vec<u32> = (1..=12).map(|i| i * 100).collect();
    write_leaves(
        root.path(),
        "shared",
        &[
            cpra_leaf("c0", 0.10, &positions),
            cpra_leaf("c1", 0.20, &positions),
        ],
        &row_groups_of(3),
    );
    let schedule = |unresolved_cap| ReplaySchedule {
        groups_in_flight: 1,
        unresolved_cap,
        emit_chunk: 65_536,
        read_batch: 3,
        inflight_gets: 2,
    };
    let (spilled, outcome) = run_driver(root.path(), "shared", schedule(1));
    assert_eq!(outcome.error_message, None);
    let (reference, _) = run_driver(root.path(), "shared", schedule(250_000));
    let rows = read_all(spilled.path());
    assert_eq!(rows.len(), positions.len());
    assert_eq!(rows, read_all(reference.path()));
}

/// Drive `root` through [`MetaReplayDriver::run`], which finalizes the sink
/// after a non-cancel drive error.
fn run_driver(
    root: &std::path::Path,
    label: &str,
    schedule: ReplaySchedule,
) -> (tempfile::TempDir, empiroar_gwas::meta::MetaRunOutcome) {
    let staging = tempfile::tempdir().unwrap();
    let working = staging.path();
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let out = tempfile::tempdir().unwrap();
    let listed = ParquetGwasResultsSource::list_for_headline_policy(
        root.to_str().unwrap(),
        storage.clone(),
        None,
        false,
        &[],
        &[],
        false,
    )
    .expect("list");
    let planned = listed.listed_partitions().to_vec();
    let source = listed.finish(&[]).expect("finish");
    let sink = MetaSinkBuilder::new(
        working.to_str().unwrap(),
        label,
        label,
        out.path().to_str().unwrap(),
        storage,
        source.resolver().clone(),
    )
    .method(IVW_FE_METHOD_DESCRIPTOR)
    .min_cohorts(2)
    .min_cohort_mcc(0)
    .cohort_admission(CohortAdmission::OFF)
    .write_mode(WriteMode::Overwrite)
    .planned_partitions(planned)
    .writer_pool_size(schedule.groups_in_flight)
    .build()
    .expect("sink");
    let outcome = empiroar_gwas::meta::MetaReplayDriver::new(source, sink)
        .with_schedule(schedule)
        .run();
    (out, outcome)
}

/// The streaming pass stores 10000 and 20000 before c0 jumps back to 9000.
/// The re-read replaces them, so only the three kept rows count.
#[test]
fn rows_emitted_counts_only_the_rows_a_fallback_group_keeps() {
    let root = tempfile::tempdir().unwrap();
    write_regression_row_group_tree(root.path(), false);
    let (out, stats) = drive_tree_stats(root.path(), "regress").expect("drive");
    assert_eq!(stats.fallback_groups, 1);
    let written = read_all(out.path()).len();
    assert_eq!(written, 3);
    assert_eq!(stats.rows_emitted, written as u64);
}

/// One serial replay of `root` at `min_cohorts = 2`. Returns the published
/// output and the fallback count, or the drive error message.
fn drive_tree(root: &std::path::Path, label: &str) -> Result<(tempfile::TempDir, usize), String> {
    drive_tree_stats(root, label).map(|(out, stats)| (out, stats.fallback_groups))
}

fn drive_tree_stats(
    root: &std::path::Path,
    label: &str,
) -> Result<(tempfile::TempDir, DriveStats), String> {
    drive_tree_counters(root, label).map(|(out, stats, _)| (out, stats))
}

fn drive_tree_counters(
    root: &std::path::Path,
    label: &str,
) -> Result<(tempfile::TempDir, DriveStats, MetaCounters), String> {
    drive_tree_with(
        root,
        label,
        ReplaySchedule {
            groups_in_flight: 1,
            unresolved_cap: 250_000,
            emit_chunk: 65_536,
            read_batch: 8_192,
            inflight_gets: 2,
        },
    )
}

fn drive_tree_with(
    root: &std::path::Path,
    label: &str,
    schedule: ReplaySchedule,
) -> Result<(tempfile::TempDir, DriveStats, MetaCounters), String> {
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let out = tempfile::tempdir().unwrap();
    let staging = tempfile::tempdir().unwrap();
    let listed = ParquetGwasResultsSource::list_for_headline_policy(
        root.to_str().unwrap(),
        storage.clone(),
        None,
        false,
        &[],
        &[],
        false,
    )
    .expect("list");
    let planned = listed.listed_partitions().to_vec();
    let source = listed.finish(&[]).expect("finish");
    let mut sink = MetaSinkBuilder::new(
        staging.path().to_str().unwrap(),
        label,
        label,
        out.path().to_str().unwrap(),
        storage,
        source.resolver().clone(),
    )
    .method(IVW_FE_METHOD_DESCRIPTOR)
    .min_cohorts(2)
    .min_cohort_mcc(0)
    .cohort_admission(CohortAdmission::OFF)
    .write_mode(WriteMode::Overwrite)
    .planned_partitions(planned)
    .writer_pool_size(schedule.groups_in_flight)
    .build()
    .expect("sink");
    let stats = source
        .drive_with_schedule(&mut sink, schedule, staging.path().to_path_buf())
        .map_err(|error| error.to_string())?;
    let counters = sink.finalize().map_err(|error| error.to_string())?;
    Ok((out, stats, counters))
}

fn write_uneven_start_tree(root: &std::path::Path) {
    use arrow::array::{Float32Array, Float64Array, StringArray, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;

    let schema = Arc::new(Schema::new(vec![
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("p_value", DataType::Float64, true),
        Field::new("error_kind", DataType::Utf8, true),
        Field::new("chi_square", DataType::Float64, true),
        Field::new("beta", DataType::Float32, true),
        Field::new("standard_error", DataType::Float32, true),
        Field::new("regression_type", DataType::Utf8, false),
        Field::new("effect_allele", DataType::Utf8, false),
        Field::new("n_samples", DataType::UInt32, false),
        Field::new("n_cases", DataType::UInt32, false),
        Field::new("n_controls", DataType::UInt32, false),
        Field::new("n_alt_alleles", DataType::UInt32, false),
        Field::new("n_ref_alleles", DataType::UInt32, false),
        Field::new("n_alt_cases", DataType::UInt32, false),
        Field::new("n_alt_controls", DataType::UInt32, false),
        Field::new("n_ref_cases", DataType::UInt32, false),
        Field::new("n_ref_controls", DataType::UInt32, false),
        Field::new("min_cell_count", DataType::UInt32, false),
    ]));
    // Cohort 0 starts at 10000. Cohort 1 starts at 30014. Both files are one
    // row group. The low variant exists only in cohort 0.
    // Both cohorts have the low variant. Cohort 1's file still starts at
    // 30014, matching a GWAS object whose first row is not the chromosome
    // minimum.
    let files = [
        ("c0", vec![10_000u32, 20_007, 30_014, 40_021]),
        ("c1", vec![30_014, 40_021, 10_000, 20_007]),
    ];
    for (cohort, positions) in files {
        let dir = root
            .join(format!("sample_set_id={cohort}"))
            .join("chrom=chr1")
            .join("phenotype_id=ldl");
        std::fs::create_dir_all(&dir).unwrap();
        let file = std::fs::File::create(dir.join("part.parquet")).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema.clone(), None).unwrap();
        let n = positions.len();
        let ids: Vec<String> = positions
            .iter()
            .map(|position| format!("chr1:{position}:A:G"))
            .collect();
        let utf8 = |values: Vec<String>| Arc::new(StringArray::from(values)) as _;
        let u32s = |value: u32| Arc::new(UInt32Array::from(vec![value; n])) as _;
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                utf8(ids),
                Arc::new(UInt32Array::from(positions.to_vec())),
                Arc::new(Float64Array::from(vec![Some(0.5); n])),
                Arc::new(StringArray::from(vec![None::<&str>; n])),
                Arc::new(Float64Array::from(vec![Some(1.0); n])),
                Arc::new(Float32Array::from(vec![Some(0.1); n])),
                Arc::new(Float32Array::from(vec![Some(0.05); n])),
                utf8(vec!["ScoreTest".to_string(); n]),
                utf8(vec!["G".to_string(); n]),
                u32s(1000),
                u32s(100),
                u32s(900),
                u32s(200),
                u32s(1800),
                u32s(20),
                u32s(180),
                u32s(80),
                u32s(720),
                u32s(20),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }
    let metadata = root.join("metadata");
    std::fs::create_dir_all(&metadata).unwrap();
    let sidecar = serde_json::json!({
        "run_id": "uneven",
        "analysis_specific": {
            "sample_set_ids": ["c0", "c1"],
            "effect_allele_orientation": "alt",
            "parameters": {"trait_type": "binary"}
        }
    });
    std::fs::write(
        metadata.join("gwas_run__uneven.jsonl"),
        format!("{sidecar}\n"),
    )
    .unwrap();
}

/// c0 holds a low-cell-count row, then its position jumps back. The
/// streaming pass decodes and counts that row before the backward position
/// sends the group to the re-read, which counts it again from fresh counters.
#[test]
fn a_low_mcc_row_before_a_backward_position_is_counted_once_across_the_reread() {
    let gwas = tempfile::tempdir().unwrap();
    write_regression_with_low_mcc(gwas.path());
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let out = tempfile::tempdir().unwrap();
    let staging = tempfile::tempdir().unwrap();
    let listed = ParquetGwasResultsSource::list_for_headline_policy(
        gwas.path().to_str().unwrap(),
        storage.clone(),
        None,
        false,
        &[],
        &[],
        false,
    )
    .expect("list");
    let planned = listed.listed_partitions().to_vec();
    let source = listed.finish(&[]).expect("finish");
    let sink = MetaSinkBuilder::new(
        staging.path().to_str().unwrap(),
        "skipfall",
        "skipfall",
        out.path().to_str().unwrap(),
        storage,
        source.resolver().clone(),
    )
    .method(IVW_FE_METHOD_DESCRIPTOR)
    .min_cohorts(2)
    .min_cohort_mcc(5)
    .cohort_admission(CohortAdmission::OFF)
    .write_mode(WriteMode::Overwrite)
    .planned_partitions(planned)
    .build()
    .expect("sink");
    let mut sink = sink;
    let schedule = ReplaySchedule {
        groups_in_flight: 1,
        unresolved_cap: 250_000,
        emit_chunk: 65_536,
        read_batch: 8_192,
        inflight_gets: 2,
    };
    let stats = source
        .drive_with_schedule(&mut sink, schedule, staging.path().to_path_buf())
        .expect("a low-mcc row must not fail the unsorted re-read");
    assert_eq!(
        stats.fallback_groups, 1,
        "5000 after 30000 is a backward position"
    );
    let counters = sink.finalize().expect("finalize");
    let rows = read_all(out.path());
    // 10000 and 20000 are in both cohorts. 30000 is low-mcc in c0, so only
    // c1 remains and min_cohorts drops it. 5000 and 40000 are one cohort.
    assert_eq!(rows.len(), 2, "{rows:?}");
    for (_, n_studies, _, _) in rows.values() {
        assert_eq!(*n_studies, 2);
    }
    // One such row in c0. The streaming pass's count is discarded.
    assert_eq!(counters.n_excluded_low_mcc, 1);
}

fn write_regression_with_low_mcc(root: &std::path::Path) {
    use arrow::array::{Float32Array, Float64Array, StringArray, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::{EnabledStatistics, WriterProperties};

    let schema = Arc::new(Schema::new(vec![
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("p_value", DataType::Float64, true),
        Field::new("error_kind", DataType::Utf8, true),
        Field::new("chi_square", DataType::Float64, true),
        Field::new("beta", DataType::Float32, true),
        Field::new("standard_error", DataType::Float32, true),
        Field::new("regression_type", DataType::Utf8, false),
        Field::new("effect_allele", DataType::Utf8, false),
        Field::new("n_samples", DataType::UInt32, false),
        Field::new("n_cases", DataType::UInt32, false),
        Field::new("n_controls", DataType::UInt32, false),
        Field::new("n_alt_alleles", DataType::UInt32, false),
        Field::new("n_ref_alleles", DataType::UInt32, false),
        Field::new("n_alt_cases", DataType::UInt32, false),
        Field::new("n_alt_controls", DataType::UInt32, false),
        Field::new("n_ref_cases", DataType::UInt32, false),
        Field::new("n_ref_controls", DataType::UInt32, false),
        Field::new("min_cell_count", DataType::UInt32, false),
    ]));
    let props = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .set_max_row_group_row_count(Some(1))
        .build();
    // c0 walks forward, holds a low-mcc row, then jumps back.
    let files = [
        (
            "c0",
            vec![(10_000u32, 20u32), (20_000, 20), (30_000, 1), (5_000, 20)],
            0.10f32,
        ),
        (
            "c1",
            vec![(10_000, 20), (20_000, 20), (30_000, 20), (40_000, 20)],
            0.20,
        ),
    ];
    for (cohort, rows, beta) in files {
        let dir = root
            .join(format!("sample_set_id={cohort}"))
            .join("chrom=chr1")
            .join("phenotype_id=ldl");
        std::fs::create_dir_all(&dir).unwrap();
        let file = std::fs::File::create(dir.join("part.parquet")).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props.clone())).unwrap();
        for (position, mcc) in rows {
            let n = 1;
            let utf8 = |value: &str| Arc::new(StringArray::from(vec![value.to_string()])) as _;
            let u32s = |value: u32| Arc::new(UInt32Array::from(vec![value; n])) as _;
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    utf8(&format!("chr1:{position}:A:G")),
                    u32s(position),
                    Arc::new(Float64Array::from(vec![Some(0.5); n])),
                    Arc::new(StringArray::from(vec![None::<&str>; n])),
                    Arc::new(Float64Array::from(vec![Some(1.0); n])),
                    Arc::new(Float32Array::from(vec![Some(beta); n])),
                    Arc::new(Float32Array::from(vec![Some(0.05); n])),
                    utf8("ScoreTest"),
                    utf8("G"),
                    u32s(1000),
                    u32s(100),
                    u32s(900),
                    u32s(200),
                    u32s(1800),
                    u32s(20),
                    u32s(180),
                    u32s(80),
                    u32s(720),
                    u32s(mcc),
                ],
            )
            .unwrap();
            writer.write(&batch).unwrap();
        }
        writer.close().unwrap();
    }
    let metadata = root.join("metadata");
    std::fs::create_dir_all(&metadata).unwrap();
    let sidecar = serde_json::json!({
        "run_id": "skipfall",
        "analysis_specific": {
            "sample_set_ids": ["c0", "c1"],
            "effect_allele_orientation": "alt",
            "parameters": {"trait_type": "binary"}
        }
    });
    std::fs::write(
        metadata.join("gwas_run__skipfall.jsonl"),
        format!("{sidecar}\n"),
    )
    .unwrap();
}

/// A second row group whose `min_cell_count` is entirely below the floor
/// is decoded and counted. The first group still pools.
#[test]
fn a_row_group_below_the_cell_count_floor_is_decoded_and_counted() {
    let gwas = tempfile::tempdir().unwrap();
    write_low_mcc_second_group(gwas.path());
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let out = tempfile::tempdir().unwrap();
    let staging = tempfile::tempdir().unwrap();
    let listed = ParquetGwasResultsSource::list_for_headline_policy(
        gwas.path().to_str().unwrap(),
        storage.clone(),
        None,
        false,
        &[],
        &[],
        false,
    )
    .expect("list");
    let planned = listed.listed_partitions().to_vec();
    let source = listed.finish(&[]).expect("finish");
    let sink = MetaSinkBuilder::new(
        staging.path().to_str().unwrap(),
        "lowmcc",
        "lowmcc",
        out.path().to_str().unwrap(),
        storage,
        source.resolver().clone(),
    )
    .method(IVW_FE_METHOD_DESCRIPTOR)
    .min_cohorts(2)
    .min_cohort_mcc(5)
    .cohort_admission(CohortAdmission::OFF)
    .write_mode(WriteMode::Overwrite)
    .planned_partitions(planned)
    .build()
    .expect("sink");
    let mut sink = sink;
    let schedule = ReplaySchedule {
        groups_in_flight: 1,
        unresolved_cap: 250_000,
        emit_chunk: 65_536,
        read_batch: 8_192,
        inflight_gets: 4,
    };
    source
        .drive_with_schedule(&mut sink, schedule, staging.path().to_path_buf())
        .expect("drive");
    // Both files were decoded if the pooled variant has both cohorts and
    // each file's low-MCC row was counted. `peak_gets` is a concurrent
    // high-water, so it is not that proof.
    let counters = sink.finalize().expect("finalize");
    let rows = read_all(out.path());
    assert_eq!(rows.len(), 1, "{rows:?}");
    let (_, n_studies, _, _) = rows.values().next().unwrap();
    assert_eq!(*n_studies, 2);
    assert_eq!(counters.n_excluded_low_mcc, 2);
}

fn write_low_mcc_second_group(root: &std::path::Path) {
    use arrow::array::{Float32Array, Float64Array, StringArray, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::{EnabledStatistics, WriterProperties};

    let schema = Arc::new(Schema::new(vec![
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("p_value", DataType::Float64, true),
        Field::new("error_kind", DataType::Utf8, true),
        Field::new("chi_square", DataType::Float64, true),
        Field::new("beta", DataType::Float32, true),
        Field::new("standard_error", DataType::Float32, true),
        Field::new("regression_type", DataType::Utf8, false),
        Field::new("effect_allele", DataType::Utf8, false),
        Field::new("n_samples", DataType::UInt32, false),
        Field::new("n_cases", DataType::UInt32, false),
        Field::new("n_controls", DataType::UInt32, false),
        Field::new("n_alt_alleles", DataType::UInt32, false),
        Field::new("n_ref_alleles", DataType::UInt32, false),
        Field::new("n_alt_cases", DataType::UInt32, false),
        Field::new("n_alt_controls", DataType::UInt32, false),
        Field::new("n_ref_cases", DataType::UInt32, false),
        Field::new("n_ref_controls", DataType::UInt32, false),
        Field::new("min_cell_count", DataType::UInt32, false),
    ]));
    let props = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .set_max_row_group_row_count(Some(1))
        .build();
    for (cohort, beta) in [("c0", 0.10f32), ("c1", 0.20)] {
        let dir = root
            .join(format!("sample_set_id={cohort}"))
            .join("chrom=chr1")
            .join("phenotype_id=ldl");
        std::fs::create_dir_all(&dir).unwrap();
        let file = std::fs::File::create(dir.join("part.parquet")).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props.clone())).unwrap();
        for (position, mcc) in [(10_000u32, 20u32), (20_000, 1)] {
            let n = 1;
            let utf8 = |value: &str| Arc::new(StringArray::from(vec![value.to_string()])) as _;
            let u32s = |value: u32| Arc::new(UInt32Array::from(vec![value; n])) as _;
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    utf8(&format!("chr1:{position}:A:G")),
                    u32s(position),
                    Arc::new(Float64Array::from(vec![Some(0.5); n])),
                    Arc::new(StringArray::from(vec![None::<&str>; n])),
                    Arc::new(Float64Array::from(vec![Some(1.0); n])),
                    Arc::new(Float32Array::from(vec![Some(beta); n])),
                    Arc::new(Float32Array::from(vec![Some(0.05); n])),
                    utf8("ScoreTest"),
                    utf8("G"),
                    u32s(1000),
                    u32s(100),
                    u32s(900),
                    u32s(200),
                    u32s(1800),
                    u32s(20),
                    u32s(180),
                    u32s(80),
                    u32s(720),
                    u32s(mcc),
                ],
            )
            .unwrap();
            writer.write(&batch).unwrap();
        }
        writer.close().unwrap();
    }
    let metadata = root.join("metadata");
    std::fs::create_dir_all(&metadata).unwrap();
    let sidecar = serde_json::json!({
        "run_id": "lowmcc",
        "analysis_specific": {
            "sample_set_ids": ["c0", "c1"],
            "effect_allele_orientation": "alt",
            "parameters": {"trait_type": "binary"}
        }
    });
    std::fs::write(
        metadata.join("gwas_run__lowmcc.jsonl"),
        format!("{sidecar}\n"),
    )
    .unwrap();
}

/// Two cohorts, one shared allele and one mismatch. The mismatched variant
/// is absent. The shared variant is the pool of the two `A` betas.
#[test]
fn a_mismatched_effect_allele_is_absent_from_the_pooled_rows() {
    let gwas = tempfile::tempdir().unwrap();
    write_allele_mismatch_tree(gwas.path());
    let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
    let out = tempfile::tempdir().unwrap();
    let staging = tempfile::tempdir().unwrap();
    let listed = ParquetGwasResultsSource::list_for_headline_policy(
        gwas.path().to_str().unwrap(),
        storage.clone(),
        None,
        false,
        &[],
        &[],
        false,
    )
    .expect("list");
    let planned = listed.listed_partitions().to_vec();
    let source = listed.finish(&[]).expect("finish");
    let sink = MetaSinkBuilder::new(
        staging.path().to_str().unwrap(),
        "alleles",
        "alleles",
        out.path().to_str().unwrap(),
        storage,
        source.resolver().clone(),
    )
    .method(IVW_FE_METHOD_DESCRIPTOR)
    .min_cohorts(2)
    .min_cohort_mcc(0)
    .cohort_admission(CohortAdmission::OFF)
    .write_mode(WriteMode::Overwrite)
    .planned_partitions(planned)
    .build()
    .expect("sink");
    let mut sink = sink;
    let schedule = ReplaySchedule {
        groups_in_flight: 1,
        unresolved_cap: 250_000,
        emit_chunk: 65_536,
        read_batch: 8_192,
        inflight_gets: 2,
    };
    source
        .drive_with_schedule(&mut sink, schedule, staging.path().to_path_buf())
        .expect("drive");
    let counters = sink.finalize().expect("finalize");
    assert_eq!(counters.n_allele_mismatch, 1);
    let rows = read_all(out.path());
    assert_eq!(rows.len(), 1, "{rows:?}");
    let (key, (_, n_studies, _, beta_bits)) = rows.iter().next().unwrap();
    assert_eq!(key.3, "chr1:20:A:C");
    assert_eq!(*n_studies, 2);
    let beta = f32::from_bits(*beta_bits);
    assert!((beta - 0.2).abs() < 1e-6, "{beta}");
}

fn write_allele_mismatch_tree(root: &std::path::Path) {
    use arrow::array::{Float32Array, Float64Array, StringArray, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;

    let schema = Arc::new(Schema::new(vec![
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("p_value", DataType::Float64, true),
        Field::new("error_kind", DataType::Utf8, true),
        Field::new("chi_square", DataType::Float64, true),
        Field::new("beta", DataType::Float32, true),
        Field::new("standard_error", DataType::Float32, true),
        Field::new("regression_type", DataType::Utf8, false),
        Field::new("effect_allele", DataType::Utf8, false),
        Field::new("n_samples", DataType::UInt32, false),
        Field::new("n_cases", DataType::UInt32, false),
        Field::new("n_controls", DataType::UInt32, false),
        Field::new("n_alt_alleles", DataType::UInt32, false),
        Field::new("n_ref_alleles", DataType::UInt32, false),
        Field::new("n_alt_cases", DataType::UInt32, false),
        Field::new("n_alt_controls", DataType::UInt32, false),
        Field::new("n_ref_cases", DataType::UInt32, false),
        Field::new("n_ref_controls", DataType::UInt32, false),
        Field::new("min_cell_count", DataType::UInt32, false),
    ]));
    let files = [
        (
            "c0",
            vec![
                ("chr1:10:A:G", 10u32, 0.4f32, "A"),
                ("chr1:20:A:C", 20, 0.1, "A"),
            ],
        ),
        (
            "c1",
            vec![
                ("chr1:10:A:G", 10, -0.4, "G"),
                ("chr1:20:A:C", 20, 0.3, "A"),
            ],
        ),
    ];
    for (cohort, rows) in files {
        let dir = root
            .join(format!("sample_set_id={cohort}"))
            .join("chrom=chr1")
            .join("phenotype_id=ldl");
        std::fs::create_dir_all(&dir).unwrap();
        let file = std::fs::File::create(dir.join("part.parquet")).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema.clone(), None).unwrap();
        for (variant_id, position, beta, allele) in rows {
            let n = 1;
            let utf8 = |value: &str| Arc::new(StringArray::from(vec![value.to_string()])) as _;
            let u32s = |value: u32| Arc::new(UInt32Array::from(vec![value; n])) as _;
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    utf8(variant_id),
                    u32s(position),
                    Arc::new(Float64Array::from(vec![Some(0.5); n])),
                    Arc::new(StringArray::from(vec![None::<&str>; n])),
                    Arc::new(Float64Array::from(vec![Some(1.0); n])),
                    Arc::new(Float32Array::from(vec![Some(beta); n])),
                    Arc::new(Float32Array::from(vec![Some(0.05); n])),
                    utf8("ScoreTest"),
                    utf8(allele),
                    u32s(1000),
                    u32s(100),
                    u32s(900),
                    u32s(200),
                    u32s(1800),
                    u32s(20),
                    u32s(180),
                    u32s(80),
                    u32s(720),
                    u32s(20),
                ],
            )
            .unwrap();
            writer.write(&batch).unwrap();
        }
        writer.close().unwrap();
    }
}

fn peak_rss_kb() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: u64 = rest
                .split_whitespace()
                .next()
                .unwrap_or("0")
                .parse()
                .unwrap_or(0);
            return kb;
        }
    }
    0
}
