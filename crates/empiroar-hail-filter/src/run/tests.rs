use super::*;
use crate::decode::DecodedRow;
use crate::encode::{encode_globals_layout, encode_rows, encode_rows_layout};
use crate::list::list_glob;
use crate::spec::TableLayout;
use empiroar_runtime::parameter_report::ParameterSource;
use empiroar_storage::WriteMode;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

fn gzip_json(path: &Path, value: &Value) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir");
    }
    let file = fs::File::create(path).expect("create");
    let mut encoder = GzEncoder::new(file, Compression::default());
    encoder
        .write_all(serde_json::to_string(value).unwrap().as_bytes())
        .expect("gzip");
    encoder.finish().expect("finish gzip");
}

fn row(marker: &str, chr: &str, pos: i32, pvalue: f64) -> DecodedRow {
    DecodedRow {
        contig: Some(chr.into()),
        position: Some(pos),
        ref_allele: "T".into(),
        alt_allele: "C".into(),
        phenoname: "1740555".into(),
        chr: Some(chr.into()),
        pos: Some(pos),
        marker_id: Some(marker.into()),
        ac: Some(4),
        af: Some(1.5e-4),
        missing_rate: Some(0.0),
        beta: Some(0.3),
        se: Some(0.05),
        tstat: Some(1.0),
        var: Some(0.01),
        pvalue: Some(pvalue),
        pvalue_log10: Some(8.0),
        pvalue_na: Some(0.0),
        is_spa: Some(false),
        af_case: Some(2e-4),
        af_ctrl: Some(1e-4),
        het_q: None,
        ac_case: None,
        ac_ctrl: None,
        pvalue_log: None,
    }
}

fn bound(contig: &str, start: i64, end: i64) -> Value {
    serde_json::json!({
        "start": {
            "locus": {"contig": contig, "position": start},
            "alleles": ["T", "C"],
            "phenoname": "1740555"
        },
        "end": {
            "locus": {"contig": contig, "position": end},
            "alleles": ["T", "C"],
            "phenoname": "1740555"
        },
        "includeStart": true,
        "includeEnd": true
    })
}

fn write_table_parts_at(
    root: &Path,
    ancestry: &str,
    parts: &[(&str, &str, &[DecodedRow])],
) -> std::path::PathBuf {
    write_layout_at(
        root,
        ancestry,
        "1740555",
        TableLayout::Ancestry,
        None,
        parts,
    )
}

/// Emit either layout. `globals_phenoname` is written only for META.
fn write_layout_at(
    root: &Path,
    ancestry: &str,
    phenotype_id: &str,
    layout: TableLayout,
    globals_phenoname: Option<&str>,
    parts: &[(&str, &str, &[DecodedRow])],
) -> std::path::PathBuf {
    let table = root.join(format!(
        "exome/{ancestry}/phenotype_{phenotype_id}_exome_results.ht"
    ));
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/table.json.gz");
    fs::create_dir_all(table.join("rows/parts")).unwrap();
    fs::create_dir_all(table.join("globals/parts")).unwrap();
    fs::copy(fixture, table.join("metadata.json.gz")).unwrap();
    let rows_meta = serde_json::json!({
        "name": "IndexedRVDSpec2",
        "_key": match layout {
            TableLayout::Ancestry => vec!["locus", "alleles", "phenoname"],
            TableLayout::Meta => vec!["locus", "alleles"],
        },
        "_codecSpec": {
            "name": "TypedCodecSpec",
            "_eType": layout.row_etype(),
            "_vType": "Locus(GRCh38)",
            "_bufferSpec": {
                "name": "LEB128BufferSpec",
                "child": {
                    "name": "BlockingBufferSpec",
                    "blockSize": 65536,
                    "child": {
                        "name": "ZstdBlockBufferSpec",
                        "blockSize": 65536,
                        "child": {"name": "StreamBlockBufferSpec"}
                    }
                }
            }
        },
        "_partFiles": parts.iter().map(|(name, _, _)| *name).collect::<Vec<_>>(),
        "_jRangeBounds": parts
            .iter()
            .map(|(_, contig, _)| bound(contig, 1, 1_000_000))
            .collect::<Vec<_>>()
    });
    gzip_json(&table.join("rows/metadata.json.gz"), &rows_meta);
    let globals_meta = serde_json::json!({
        "name": "OrderedRVDSpec2",
        "_codecSpec": {
            "name": "TypedCodecSpec",
            "_eType": layout.globals_etype(),
            "_bufferSpec": {
                "name": "LEB128BufferSpec",
                "child": {
                    "name": "BlockingBufferSpec",
                    "blockSize": 65536,
                    "child": {
                        "name": "ZstdBlockBufferSpec",
                        "blockSize": 65536,
                        "child": {"name": "StreamBlockBufferSpec"}
                    }
                }
            }
        },
        "_partFiles": ["part-0"]
    });
    gzip_json(&table.join("globals/metadata.json.gz"), &globals_meta);
    for (name, _, rows) in parts {
        fs::write(
            table.join("rows/parts").join(name),
            encode_rows_layout(rows, layout),
        )
        .unwrap();
    }
    fs::write(
        table.join("globals/parts/part-0"),
        encode_globals_layout(
            &HailGlobals {
                heritability: Some(0.2),
                saige_version: "1.1.6".into(),
                inv_normalized: "TRUE".into(),
                n_cases: Some(10),
                n_controls: Some(90),
                n: Some(100),
                phenoname: globals_phenoname.map(str::to_string),
            },
            layout,
        ),
    )
    .unwrap();
    table
}

fn write_table_parts(root: &Path, parts: &[(&str, &str, &[DecodedRow])]) -> std::path::PathBuf {
    write_table_parts_at(root, "EUR", parts)
}

fn write_table(root: &Path) -> std::path::PathBuf {
    let chr1 = vec![
        row("keep", "chr1", 10, 1e-10),
        row("drop-p", "chr1", 20, 0.5),
        row("drop-nan", "chr1", 30, f64::NAN),
    ];
    let chr2 = vec![row("keep-2", "chr2", 40, 1e-9)];
    write_table_parts(
        root,
        &[("part-chr1", "chr1", &chr1), ("part-chr2", "chr2", &chr2)],
    )
}

fn parquet_files(root: &Path) -> Vec<std::path::PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(_) => continue,
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|ext| ext == "parquet") {
                found.push(path);
            }
        }
    }
    found
}

fn request(
    table: &Path,
    output: &Path,
    chromosomes: Option<&str>,
    where_expr: Option<&str>,
    mode: WriteMode,
) -> HailFilterRequest {
    HailFilterRequest {
        hail_tables: table.to_string_lossy().into_owned(),
        output: output.to_string_lossy().into_owned(),
        p_threshold: 5e-8,
        sample_set_id: "EUR".into(),
        callset: String::new(),
        phenotype_id: String::new(),
        chromosomes: chromosomes.map(str::to_string),
        where_expr: where_expr.map(str::to_string),
        gwas_results: String::new(),
        gwas_sample_set: String::new(),
        partition_by: "phenotype_id".into(),
        write_mode: mode,
        threads: 2,
        annotations: RunAnnotations::default(),
        explicit: BTreeSet::new(),
        source: ParameterSource::Cli,
        mac_min: crate::schema::DEFAULT_MAC_MIN,
        hit_thresholds: crate::schema::DEFAULT_HIT_THRESHOLDS.into(),
    }
}

fn parquet_batch(output: &Path) -> arrow::record_batch::RecordBatch {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use std::fs::File;
    let file = File::open(parquet_files(output).remove(0)).unwrap();
    ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
}

fn sidecars(output: &Path) -> Vec<std::path::PathBuf> {
    let dir = output.join("metadata");
    if !dir.exists() {
        return Vec::new();
    }
    fs::read_dir(dir)
        .unwrap()
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| {
                    name.starts_with("hail_filter_run__") && name.ends_with(".jsonl")
                })
        })
        .collect()
}

#[test]
fn filters_a_local_table_and_skips_on_append() {
    let tmp = tempfile::tempdir().unwrap();
    let table = write_table(tmp.path());
    let output = tmp.path().join("out");
    let summary = run_hail_filter(request(
        &table,
        &output,
        None,
        None,
        WriteMode::ErrorIfExists,
    ))
    .unwrap();
    assert_eq!(summary.rows_written, 2);
    assert_eq!(summary.rows_read, 4);
    assert_eq!(summary.tables_opened, 1);
    assert_eq!(summary.tables_missing, 0);
    assert_eq!(summary.parts_scanned, 2);
    assert!(output.join("phenotype_id=1740555").exists());
    let files = sidecars(&output);
    assert_eq!(files.len(), 1, "one success sidecar");
    let text = fs::read_to_string(&files[0]).unwrap();
    assert!(text.contains("hail_filter"), "{text}");
    assert!(
        text.contains("\"status\":\"ok\"") || text.contains("\"status\": \"ok\""),
        "{text}"
    );

    let again = run_hail_filter(request(
        &table,
        &output,
        None,
        None,
        WriteMode::AppendSkipExisting,
    ))
    .unwrap();
    assert_eq!(again.rows_written, 0);
}

#[test]
fn unknown_where_writes_no_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let table = write_table(tmp.path());
    let output = tmp.path().join("out");
    let err = run_hail_filter(request(
        &table,
        &output,
        None,
        Some("not_a_column > 0"),
        WriteMode::ErrorIfExists,
    ))
    .expect_err("unknown column");
    assert!(err.to_string().contains("not_a_column"), "{err}");
    assert!(sidecars(&output).is_empty());
    assert!(!output.join("metadata").exists());
}

#[test]
fn chromosome_two_prunes_chr1() {
    let tmp = tempfile::tempdir().unwrap();
    let table = write_table(tmp.path());
    let output = tmp.path().join("out");
    let summary = run_hail_filter(request(
        &table,
        &output,
        Some("2"),
        None,
        WriteMode::ErrorIfExists,
    ))
    .unwrap();
    assert!(summary.parts_pruned >= 1);
    assert_eq!(summary.parts_scanned, 1);
    assert_eq!(summary.rows_written, 1);
}

#[test]
fn glob_opens_the_matching_table_and_an_empty_glob_does_not() {
    let tmp = tempfile::tempdir().unwrap();
    let table = write_table(tmp.path());
    let parent = table.parent().unwrap();
    let glob = parent.join("phenotype_*_exome_results.ht");
    let output = tmp.path().join("out");
    let mut req = request(&table, &output, None, None, WriteMode::ErrorIfExists);
    req.hail_tables = glob.to_string_lossy().into_owned();
    let summary = run_hail_filter(req).unwrap();
    assert_eq!(summary.tables_opened, 1);
    assert_eq!(summary.rows_written, 2);

    let empty = tmp.path().join("empty-out");
    let mut miss = request(&table, &empty, None, None, WriteMode::ErrorIfExists);
    miss.hail_tables = parent
        .join("phenotype_*_missing.ht")
        .to_string_lossy()
        .into_owned();
    let summary = run_hail_filter(miss).expect("empty glob");
    assert_eq!(summary.tables_opened, 0);
    assert!(summary.missing.is_empty(), "a glob names no path");
    let text = fs::read_to_string(&sidecars(&empty)[0]).unwrap();
    assert!(
        text.contains("\"status\":\"ok\"") || text.contains("\"status\": \"ok\""),
        "{text}"
    );
    assert!(text.contains("\"tables_opened\":0"), "{text}");
}

#[test]
fn glob_skips_a_matching_file_and_keeps_a_table() {
    let tmp = tempfile::tempdir().unwrap();
    let parent = tmp.path().join("exome/EUR");
    let table = write_table(tmp.path());
    fs::write(
        parent.join("phenotype_999_exome_results.ht"),
        b"not a directory",
    )
    .unwrap();
    fs::create_dir_all(parent.join("phenotype_empty_exome_results.ht")).unwrap();

    let storage = empiroar_storage::LocalStorageBackend::new();
    let parent_uri = parent.to_string_lossy();
    let selected =
        list_glob(&storage, &parent_uri, "phenotype_*_exome_results.ht").expect("one table");
    assert_eq!(selected.len(), 1);
    assert!(selected[0]
        .uri
        .ends_with("phenotype_1740555_exome_results.ht"));

    fs::remove_dir_all(&table).unwrap();
    // A glob that matches no table is an empty list. The run fails only
    // when that list is the whole selection.
    let selected = list_glob(&storage, &parent_uri, "phenotype_*_exome_results.ht")
        .expect("stray file is not a table");
    assert!(selected.is_empty());
}

#[test]
fn a_missing_named_table_is_recorded_and_the_present_one_is_written() {
    let tmp = tempfile::tempdir().unwrap();
    let table = write_table(tmp.path());
    let missing = table.parent().unwrap().join("phenotype_9_exome_results.ht");
    let output = tmp.path().join("out");
    let mut req = request(&table, &output, None, None, WriteMode::ErrorIfExists);
    req.hail_tables = format!("{},{}", table.to_string_lossy(), missing.to_string_lossy());
    let summary = run_hail_filter(req).unwrap();
    assert_eq!(summary.tables_opened, 1);
    assert_eq!(summary.tables_missing, 1);
    assert_eq!(summary.missing[0].phenotype_id, "9");
    assert_eq!(
        summary.tables_skipped,
        vec![missing.to_string_lossy().into_owned()]
    );
    assert_eq!(summary.rows_written, 2);
    let text = fs::read_to_string(&sidecars(&output)[0]).unwrap();
    assert!(text.contains("\"tables_missing\":1"), "{text}");
    assert!(
        text.contains("\"status\":\"ok\"") || text.contains("\"status\": \"ok\""),
        "{text}"
    );
    assert!(text.contains("phenotype_9_exome_results.ht"), "{text}");
    assert!(text.contains("tables_skipped"), "{text}");
}

#[test]
fn every_named_table_missing_writes_a_success_sidecar_and_no_parquet() {
    let tmp = tempfile::tempdir().unwrap();
    let output = tmp.path().join("out");
    let missing = tmp.path().join("exome/EUR/phenotype_9_exome_results.ht");
    let req = request(&missing, &output, None, None, WriteMode::ErrorIfExists);
    let logger = capturing_logger();
    let owner = std::thread::current().id();
    let summary = run_hail_filter(req).expect("all missing is a skip");
    assert_eq!(summary.tables_opened, 0);
    assert_eq!(summary.tables_missing, 1);
    assert!(!summary.run_id.is_empty(), "sidecar run_id is empty");
    assert!(summary.globals.is_empty());
    assert_eq!(
        summary.tables_skipped,
        vec![missing.to_string_lossy().into_owned()]
    );
    assert!(
        parquet_files(&output).is_empty(),
        "all-missing run created parquet: {:?}",
        parquet_files(&output)
    );
    let files = sidecars(&output);
    assert_eq!(files.len(), 1, "one success sidecar");
    let text = fs::read_to_string(&files[0]).unwrap();
    assert!(
        text.contains("\"status\":\"ok\"") || text.contains("\"status\": \"ok\""),
        "{text}"
    );
    assert!(text.contains("\"tables_opened\":0"), "{text}");
    assert!(text.contains("\"tables_missing\":1"), "{text}");
    assert!(
        text.contains(&format!("\"run_id\":\"{}\"", summary.run_id))
            || text.contains(&format!("\"run_id\": \"{}\"", summary.run_id)),
        "{text}"
    );
    let warns: Vec<_> = logger
        .records
        .lock()
        .expect("log records")
        .iter()
        .filter(|record| record.level == log::Level::Warn && record.thread == owner)
        .map(|record| record.body.clone())
        .collect();
    assert!(
        warns
            .iter()
            .any(|body| body
                == &format!("hail table missing, skipped: {}", missing.to_string_lossy())),
        "{warns:?}"
    );
}

#[test]
fn phenotype_mismatch_after_flush_leaves_no_parquet() {
    let tmp = tempfile::tempdir().unwrap();
    let mut mismatch = row("mismatch", "chr1", 20, 1e-10);
    mismatch.phenoname = "999".into();
    // The decoder does not split a row across a zstd window, so each part
    // stays under that window. The kept rows fill one batch and flush
    // before the mismatched row is read.
    let sample = encode_rows(&[row("keep", "chr1", 10, 1e-10)]);
    let per_part = (crate::decode::BLOCK_SIZE / sample.len().max(1)).max(1);
    assert!(per_part < SCAN_BATCH_ROWS, "one part would not flush early");
    let kept = vec![row("keep", "chr1", 10, 1e-10); SCAN_BATCH_ROWS];
    let bad = [mismatch];
    let names: Vec<String> = (0..kept.chunks(per_part).len())
        .map(|index| format!("part-keep-{index}"))
        .collect();
    let mut parts: Vec<(&str, &str, &[DecodedRow])> = kept
        .chunks(per_part)
        .enumerate()
        .map(|(index, chunk)| (names[index].as_str(), "chr1", chunk))
        .collect();
    parts.push(("part-bad", "chr1", &bad));
    let table = write_table_parts(tmp.path(), &parts);
    let output = tmp.path().join("out");
    let err = run_hail_filter(request(
        &table,
        &output,
        None,
        None,
        WriteMode::ErrorIfExists,
    ))
    .expect_err("phenoname");
    assert!(
        matches!(err, HailError::PhenotypeMismatch { .. }),
        "{err:?}"
    );
    assert!(
        parquet_files(&output).is_empty(),
        "failed attempt left parquet: {:?}",
        parquet_files(&output)
    );
}

/// A sibling that finishes before the failing table returns keeps its
/// partitions. The good table is one short batch, so it flushes as soon
/// as it runs. The bad table flushes a full batch and only then sees the
/// phenoname mismatch. Separate sample-set directories so the two sinks
/// do not share a part path. A retry under `error-if-exists` will refuse
/// the finished partition.
#[test]
fn sibling_finish_before_phenotype_mismatch_keeps_the_finished_partition() {
    let tmp = tempfile::tempdir().unwrap();
    let good = write_table_parts_at(
        tmp.path(),
        "EUR",
        &[("part-chr1", "chr1", &[row("keep-eur", "chr1", 10, 1e-10)])],
    );
    let mut mismatch = row("mismatch", "chr1", 20, 1e-10);
    mismatch.phenoname = "999".into();
    let sample = encode_rows(&[row("keep", "chr1", 10, 1e-10)]);
    let per_part = (crate::decode::BLOCK_SIZE / sample.len().max(1)).max(1);
    assert!(per_part < SCAN_BATCH_ROWS, "one part would not flush early");
    let kept = vec![row("keep", "chr1", 10, 1e-10); SCAN_BATCH_ROWS];
    let bad = [mismatch];
    let names: Vec<String> = (0..kept.chunks(per_part).len())
        .map(|index| format!("part-keep-{index}"))
        .collect();
    let mut parts: Vec<(&str, &str, &[DecodedRow])> = kept
        .chunks(per_part)
        .enumerate()
        .map(|(index, chunk)| (names[index].as_str(), "chr1", chunk))
        .collect();
    parts.push(("part-bad", "chr1", &bad));
    let _afr = write_table_parts_at(tmp.path(), "AFR", &parts);
    let output = tmp.path().join("out");
    let mut req = request(&good, &output, None, None, WriteMode::ErrorIfExists);
    req.hail_tables = tmp
        .path()
        .join("exome/{sample_set_id}/phenotype_*_exome_results.ht")
        .to_string_lossy()
        .into_owned();
    req.sample_set_id = "EUR,AFR".into();
    req.partition_by = "sample_set_id,phenotype_id".into();
    req.threads = 2;
    let err = run_hail_filter(req).expect_err("phenoname");
    assert!(
        matches!(err, HailError::PhenotypeMismatch { .. }),
        "{err:?}"
    );
    let published = parquet_files(&output);
    assert!(
        published
            .iter()
            .any(|path| path.to_string_lossy().contains("sample_set_id=EUR")),
        "finished sibling was discarded: {published:?}"
    );
    assert!(
        published
            .iter()
            .all(|path| !path.to_string_lossy().contains("sample_set_id=AFR")),
        "failed table left parquet: {published:?}"
    );
    let failed = fs::read_to_string(&sidecars(&output)[0]).unwrap();
    assert!(
        failed.contains("\"status\":\"failed\"") || failed.contains("\"status\": \"failed\""),
        "{failed}"
    );
}

/// A row part named in metadata and then absent is a miss. The sibling
/// that finished stays. Named paths, so the miss is recorded.
#[test]
fn a_row_part_listed_and_absent_is_a_miss_and_the_sibling_stays() {
    let tmp = tempfile::tempdir().unwrap();
    let good = write_table_parts_at(
        tmp.path(),
        "EUR",
        &[("part-chr1", "chr1", &[row("keep-eur", "chr1", 10, 1e-10)])],
    );
    let bad = write_table_parts_at(
        tmp.path(),
        "AFR",
        &[("part-chr1", "chr1", &[row("keep-afr", "chr1", 20, 1e-10)])],
    );
    fs::remove_file(bad.join("rows/parts/part-chr1")).unwrap();
    let output = tmp.path().join("out");
    let mut req = request(&good, &output, None, None, WriteMode::ErrorIfExists);
    req.hail_tables = format!("{},{}", good.to_string_lossy(), bad.to_string_lossy());
    req.sample_set_id = "EUR".into();
    req.partition_by = "phenotype_id".into();
    let summary = run_hail_filter(req).expect("listed part miss");
    assert_eq!(summary.tables_opened, 1);
    assert_eq!(summary.tables_missing, 1);
    assert!(summary.missing[0]
        .path
        .ends_with("phenotype_1740555_exome_results.ht"));
    let published = parquet_files(&output);
    assert_eq!(published.len(), 1, "{published:?}");
    let text = fs::read_to_string(&sidecars(&output)[0]).unwrap();
    assert!(
        text.contains("\"status\":\"ok\"") || text.contains("\"status\": \"ok\""),
        "{text}"
    );
}

/// A README-only prefix is a named miss. The readable sibling is written.
#[test]
fn a_readme_prefix_is_skipped_and_the_sibling_is_written() {
    let tmp = tempfile::tempdir().unwrap();
    let good = write_table(tmp.path());
    let parent = good.parent().unwrap();
    let incomplete = parent.join("phenotype_19_exome_results.ht");
    fs::create_dir_all(&incomplete).unwrap();
    fs::write(incomplete.join("README.txt"), b"partial export").unwrap();
    let output = tmp.path().join("out");
    let mut req = request(&good, &output, None, None, WriteMode::ErrorIfExists);
    req.hail_tables = format!(
        "{},{}",
        good.to_string_lossy(),
        incomplete.to_string_lossy()
    );
    let summary = run_hail_filter(req).expect("readme prefix");
    assert_eq!(summary.tables_opened, 1);
    assert_eq!(summary.tables_missing, 1);
    assert!(
        summary.missing[0].phenotype_id.contains("19")
            || summary.missing[0].path.contains("phenotype_19")
    );
    assert!(!parquet_files(&output).is_empty());
}

#[test]
fn zero_threshold_is_invalid_and_writes_no_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let output = tmp.path().join("out");
    let mut request = request(
        tmp.path().join("missing.ht").as_path(),
        &output,
        None,
        None,
        WriteMode::ErrorIfExists,
    );
    request.p_threshold = 0.0;
    let err = run_hail_filter(request).expect_err("threshold");
    assert!(
        matches!(err, HailError::InvalidThreshold { value } if value == 0.0),
        "{err}"
    );
    assert!(sidecars(&output).is_empty());
    assert!(!output.join("metadata").exists());
}

#[test]
fn mixed_contig_part_keeps_only_the_requested_chromosome() {
    let tmp = tempfile::tempdir().unwrap();
    let mixed = vec![
        row("keep-1", "chr1", 10, 1e-10),
        row("drop-2", "chr2", 40, 1e-9),
    ];
    let table = write_table_parts(tmp.path(), &[("part-mixed", "chr1", &mixed)]);
    let output = tmp.path().join("out");
    let summary = run_hail_filter(request(
        &table,
        &output,
        Some("1"),
        None,
        WriteMode::ErrorIfExists,
    ))
    .unwrap();
    assert_eq!(summary.rows_read, 2);
    assert_eq!(summary.rows_written, 1);
}

#[test]
fn two_sample_sets_without_a_sample_set_partition_write_no_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let eur = write_table_parts_at(tmp.path(), "EUR", &[]);
    // The rejection happens before any table is opened. An empty parts
    // list is enough to prove no sidecar was written.
    let _ = eur;
    let output = tmp.path().join("out");
    let mut req = request(
        &tmp.path()
            .join("exome/EUR/phenotype_1740555_exome_results.ht"),
        &output,
        None,
        None,
        WriteMode::ErrorIfExists,
    );
    req.sample_set_id = "AFR,EUR".into();
    let err = run_hail_filter(req).expect_err("shared phenotype directory");
    assert!(matches!(err, HailError::InvalidPartitionBy { .. }), "{err}");
    assert!(
        err.to_string().contains("sample_set_id,phenotype_id"),
        "{err}"
    );
    assert!(sidecars(&output).is_empty());
    assert!(!output.join("metadata").exists());
}

#[test]
fn a_partition_value_outside_the_hive_charset_writes_no_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let table = write_table_parts_at(tmp.path(), "EUR", &[]);
    let output = tmp.path().join("out");
    let mut req = request(&table, &output, None, None, WriteMode::ErrorIfExists);
    req.sample_set_id = "RE 479".into();
    req.partition_by = "sample_set_id,phenotype_id".into();
    let err = run_hail_filter(req).expect_err("space in sample set id");
    assert!(matches!(err, HailError::InvalidPartitionBy { .. }), "{err}");
    assert!(err.to_string().contains("RE 479"), "{err}");
    assert!(sidecars(&output).is_empty());
    assert!(!output.join("metadata").exists());
}

#[test]
fn the_hive_null_sentinel_writes_no_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let table = write_table_parts_at(tmp.path(), "EUR", &[]);
    let output = tmp.path().join("out");
    let mut req = request(&table, &output, None, None, WriteMode::ErrorIfExists);
    req.sample_set_id = "__HIVE_DEFAULT_PARTITION__".into();
    req.partition_by = "sample_set_id,phenotype_id".into();
    let err = run_hail_filter(req).expect_err("null sentinel");
    assert!(matches!(err, HailError::InvalidPartitionBy { .. }), "{err}");
    assert!(
        err.to_string().contains("__HIVE_DEFAULT_PARTITION__"),
        "{err}"
    );
    assert!(sidecars(&output).is_empty());
    assert!(!output.join("metadata").exists());
}

#[test]
fn an_illegal_partition_value_on_a_missing_table_writes_no_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let output = tmp.path().join("out");
    let mut req = request(
        &tmp.path().join("missing.ht"),
        &output,
        None,
        None,
        WriteMode::ErrorIfExists,
    );
    req.sample_set_id = "RE 479".into();
    req.partition_by = "sample_set_id,phenotype_id".into();
    let err = run_hail_filter(req).expect_err("illegal missing label");
    assert!(matches!(err, HailError::InvalidPartitionBy { .. }), "{err}");
    assert!(sidecars(&output).is_empty());
    assert!(!output.join("metadata").exists());
}

#[test]
fn two_sample_sets_write_sibling_directories_and_a_later_sample_set_lands_beside_them() {
    let tmp = tempfile::tempdir().unwrap();
    let eur = write_table_parts_at(
        tmp.path(),
        "EUR",
        &[("part-chr1", "chr1", &[row("keep-eur", "chr1", 10, 1e-10)])],
    );
    let afr = write_table_parts_at(
        tmp.path(),
        "AFR",
        &[("part-chr1", "chr1", &[row("keep-afr", "chr1", 11, 1e-10)])],
    );
    let output = tmp.path().join("out");
    let mut first = request(&eur, &output, None, None, WriteMode::ErrorIfExists);
    first.hail_tables = tmp
        .path()
        .join("exome/{sample_set_id}/phenotype_*_exome_results.ht")
        .to_string_lossy()
        .into_owned();
    first.sample_set_id = "EUR".into();
    first.partition_by = "sample_set_id,phenotype_id".into();
    let summary = run_hail_filter(first).unwrap();
    assert_eq!(summary.tables_opened, 1);
    assert_eq!(summary.rows_written, 1);
    assert!(output
        .join("sample_set_id=EUR/phenotype_id=1740555")
        .exists());
    assert!(!output.join("sample_set_id=AFR").exists());

    let mut second = request(&afr, &output, None, None, WriteMode::ErrorIfExists);
    second.hail_tables = tmp
        .path()
        .join("exome/{sample_set_id}/phenotype_*_exome_results.ht")
        .to_string_lossy()
        .into_owned();
    second.sample_set_id = "AFR".into();
    second.partition_by = "sample_set_id,phenotype_id".into();
    let again = run_hail_filter(second).unwrap();
    assert_eq!(again.tables_opened, 1);
    assert_eq!(again.rows_written, 1);
    assert!(output
        .join("sample_set_id=EUR/phenotype_id=1740555")
        .exists());
    assert!(output
        .join("sample_set_id=AFR/phenotype_id=1740555")
        .exists());
}

#[test]
fn meta_layout_keeps_the_finite_pvalue_and_writes_the_directory_id() {
    let tmp = tempfile::tempdir().unwrap();
    let phenotype_id = "RE_479.3";
    let mut keep = row("keep", "chr1", 10, 1e-10);
    keep.phenoname.clear();
    keep.beta = Some(0.3);
    keep.se = Some(0.05);
    keep.pvalue_log = Some(-10.0);
    keep.het_q = Some(19.52);
    keep.ac = Some(4);
    keep.ac_case = Some(3.0);
    keep.ac_ctrl = Some(1.0);
    let mut drop_p = row("drop-p", "chr1", 20, 0.5);
    drop_p.phenoname.clear();
    drop_p.beta = Some(0.1);
    drop_p.se = Some(0.2);
    drop_p.pvalue_log = Some(-0.3);
    let rows = vec![keep, drop_p];
    let table = write_layout_at(
        tmp.path(),
        "META",
        phenotype_id,
        TableLayout::Meta,
        Some(phenotype_id),
        &[("part-chr1", "chr1", &rows)],
    );
    let output = tmp.path().join("out");
    let mut req = request(&table, &output, None, None, WriteMode::ErrorIfExists);
    req.sample_set_id = "META".into();
    let summary = run_hail_filter(req).expect("meta layout");
    assert_eq!(summary.rows_read, 2);
    assert_eq!(summary.rows_written, 1);
    assert_eq!(summary.globals[0].n, Some(100));
    assert_eq!(summary.globals[0].n_cases, Some(10));
    assert!(summary.globals[0].heritability.is_none());
    let batch = parquet_batch(&output);
    let het = batch
        .column_by_name("het_q")
        .unwrap()
        .as_any()
        .downcast_ref::<arrow::array::Float64Array>()
        .unwrap();
    assert_eq!(het.value(0), 19.52);
    let ac_case = batch
        .column_by_name("ac_case")
        .unwrap()
        .as_any()
        .downcast_ref::<arrow::array::Float64Array>()
        .unwrap();
    assert_eq!(ac_case.value(0), 3.0);
    let n_alt = batch
        .column_by_name("n_alt_alleles")
        .unwrap()
        .as_any()
        .downcast_ref::<arrow::array::UInt32Array>()
        .unwrap();
    assert_eq!(n_alt.value(0), 4);
    assert_eq!(summary.tables_opened, 1);
    assert_eq!(summary.tables_missing, 0);
    assert!(summary.hail_version.starts_with("0.2."));
    assert!(output.join(format!("phenotype_id={phenotype_id}")).exists());

    let mut where_req = request(&table, &output, None, None, WriteMode::ErrorIfExists);
    where_req.sample_set_id = "META".into();
    where_req.output = tmp.path().join("where-out").to_string_lossy().into_owned();
    where_req.where_expr = Some(format!("phenoname = '{phenotype_id}'"));
    where_req.write_mode = WriteMode::ErrorIfExists;
    let filtered = run_hail_filter(where_req).expect("where phenoname");
    assert_eq!(filtered.rows_written, 1);

    let text = fs::read_to_string(&sidecars(&output)[0]).unwrap();
    assert!(
        text.contains("\"status\":\"ok\"") || text.contains("\"status\": \"ok\""),
        "{text}"
    );
}

#[test]
fn a_two_field_key_with_row_phenoname_is_rejected() {
    let mut rows = serde_json::json!({
        "name": "IndexedRVDSpec2",
        "_key": ["locus", "alleles"],
        "_codecSpec": {
            "name": "TypedCodecSpec",
            "_eType": crate::spec::ROW_ETYPE,
            "_vType": "Locus(GRCh38)",
            "_bufferSpec": {
                "name": "LEB128BufferSpec",
                "child": {
                    "name": "BlockingBufferSpec",
                    "blockSize": 65536,
                    "child": {
                        "name": "ZstdBlockBufferSpec",
                        "blockSize": 65536,
                        "child": {"name": "StreamBlockBufferSpec"}
                    }
                }
            }
        }
    });
    let err = crate::spec::check_row_spec(&rows).expect_err("row phenoname on meta key");
    assert!(matches!(err, HailError::SpecMismatch { .. }), "{err}");

    rows["_key"] = serde_json::json!(["locus", "alleles", "phenoname"]);
    rows["_codecSpec"]["_eType"] = serde_json::json!(crate::spec::META_ROW_ETYPE);
    let err = crate::spec::check_row_spec(&rows).expect_err("dropped phenoname on ancestry key");
    assert!(matches!(err, HailError::SpecMismatch { .. }), "{err}");
}

#[test]
fn meta_globals_phenoname_mismatch_writes_no_parquet() {
    let tmp = tempfile::tempdir().unwrap();
    let mut keep = row("keep", "chr1", 10, 1e-10);
    keep.phenoname.clear();
    keep.beta = Some(0.3);
    keep.se = Some(0.05);
    keep.pvalue_log = Some(-10.0);
    let table = write_layout_at(
        tmp.path(),
        "META",
        "RE_479.3",
        TableLayout::Meta,
        Some("OTHER"),
        &[("part-chr1", "chr1", &[keep])],
    );
    let output = tmp.path().join("out");
    let mut req = request(&table, &output, None, None, WriteMode::ErrorIfExists);
    req.sample_set_id = "META".into();
    let err = run_hail_filter(req).expect_err("globals phenoname");
    assert!(
        matches!(err, HailError::PhenotypeMismatch { .. }),
        "{err:?}"
    );
    assert!(
        parquet_files(&output).is_empty(),
        "mismatch left parquet: {:?}",
        parquet_files(&output)
    );
}

#[test]
fn unlisted_chry_errors_and_leaves_no_parquet() {
    let tmp = tempfile::tempdir().unwrap();
    let rows = vec![
        row("keep-1", "chr1", 10, 1e-10),
        row("drop-y", "chrY", 20, 1e-10),
    ];
    let table = write_table_parts(tmp.path(), &[("part-mixed", "chr1", &rows)]);
    let output = tmp.path().join("out");
    let mut req = request(&table, &output, None, None, WriteMode::ErrorIfExists);
    req.partition_by = "phenotype_id,chrom".into();
    let err = run_hail_filter(req).expect_err("chrY");
    assert!(
        err.to_string().contains("chrY") || err.to_string().contains('Y'),
        "{err}"
    );
    assert!(
        parquet_files(&output).is_empty(),
        "failed attempt left parquet: {:?}",
        parquet_files(&output)
    );
}

#[derive(Debug)]
struct CapturedRecord {
    level: log::Level,
    thread: std::thread::ThreadId,
    body: String,
}

struct CapturingLogger {
    records: Mutex<Vec<CapturedRecord>>,
}

impl log::Log for CapturingLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Warn
    }

    fn log(&self, record: &log::Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        self.records
            .lock()
            .expect("log records")
            .push(CapturedRecord {
                level: record.level(),
                thread: std::thread::current().id(),
                body: record.args().to_string(),
            });
    }

    fn flush(&self) {}
}

fn alleles(marker: &str, other: &str, effect: &str, pos: i32, pvalue: Option<f64>) -> DecodedRow {
    let mut row = row(marker, "chr1", pos, pvalue.unwrap_or(0.5));
    row.ref_allele = other.into();
    row.alt_allele = effect.into();
    row.pvalue = pvalue;
    row
}

fn write_id_parquet(dir: &Path, ids: &[&str]) {
    use arrow::array::StringArray;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    fs::create_dir_all(dir).unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new(
        "genetic_entity_id",
        DataType::Utf8,
        true,
    )]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(StringArray::from_iter_values(ids.iter().copied()))],
    )
    .unwrap();
    let file = fs::File::create(dir.join("part-0.parquet")).unwrap();
    let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn written_ids(output: &Path) -> Vec<String> {
    use arrow::array::{Array, AsArray};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let mut ids = Vec::new();
    for path in parquet_files(output) {
        let file = fs::File::open(&path).unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .build()
            .unwrap();
        for batch in reader {
            let batch = batch.unwrap();
            let column = batch.column_by_name("genetic_entity_id").unwrap();
            let values = column.as_string::<i32>();
            for index in 0..values.len() {
                ids.push(values.value(index).to_string());
            }
        }
    }
    ids.sort();
    ids
}

/// Key-only (null Pvalue), threshold-only, both, and neither. The first
/// three are written. The fourth is not.
#[test]
fn gwas_key_keeps_a_null_pvalue_and_still_keeps_threshold_hits() {
    let tmp = tempfile::tempdir().unwrap();
    let rows = vec![
        alleles("key-only", "A", "T", 100, None),
        alleles("threshold-only", "C", "G", 200, Some(1e-9)),
        alleles("both", "G", "A", 300, Some(1e-9)),
        alleles("neither", "T", "C", 400, Some(0.5)),
    ];
    let table = write_table_parts(tmp.path(), &[("part-chr1", "chr1", &rows)]);
    let gwas = tmp.path().join("gwas");
    write_id_parquet(
        &gwas.join("sample_set_id=EUR/phenotype_id=1740555/chrom=1"),
        &["1:100:A:T", "1:300:G:A"],
    );
    let output = tmp.path().join("out");
    let mut req = request(&table, &output, None, None, WriteMode::ErrorIfExists);
    req.gwas_results = gwas.to_string_lossy().into_owned();
    let summary = run_hail_filter(req).expect("key union");
    assert_eq!(summary.rows_written, 3);
    assert_eq!(summary.rows_kept_by_key, 2);
    assert_eq!(summary.rows_kept_by_threshold, 2);
    assert_eq!(summary.rows_kept_by_both, 1);
    assert_eq!(
        summary.rows_kept_by_key + summary.rows_kept_by_threshold - summary.rows_kept_by_both,
        summary.rows_written
    );
    assert_eq!(summary.funnel.len(), 1);
    assert_eq!(summary.funnel[0].rows_with_p, 3);
    assert_eq!(summary.funnel[0].rows_p_kept, 2);
    assert!(summary.funnel[0].rows_with_p >= summary.funnel[0].rows_p_kept);
    assert_eq!(summary.rows_read, 4);
    assert_eq!(
        written_ids(&output),
        vec![
            "1:100:A:T".to_string(),
            "1:200:C:G".to_string(),
            "1:300:G:A".to_string(),
        ]
    );
    assert_eq!(summary.gwas_keys.len(), 1);
    assert_eq!(summary.gwas_keys[0].keys_loaded, 2);
    assert!(!summary.gwas_keys[0].gwas_partition.is_empty());
}

/// A swapped GWAS id and a `chr` prefix both keep the Hail orientation.
#[test]
fn swapped_and_chr_prefixed_gwas_ids_keep_the_hail_row() {
    let tmp = tempfile::tempdir().unwrap();
    let rows = vec![
        alleles("swap", "A", "T", 100, None),
        alleles("prefixed", "C", "G", 200, Some(0.9)),
        alleles("miss", "G", "A", 300, Some(0.9)),
    ];
    let table = write_table_parts(tmp.path(), &[("part-chr1", "chr1", &rows)]);
    let gwas = tmp.path().join("gwas");
    write_id_parquet(
        &gwas.join("sample_set_id=EUR/phenotype_id=1740555/chrom=1"),
        &["1:100:T:A", "chr1:200:C:G", "not-four-fields"],
    );
    let output = tmp.path().join("out");
    let mut req = request(&table, &output, None, None, WriteMode::ErrorIfExists);
    req.gwas_results = gwas.to_string_lossy().into_owned();
    let summary = run_hail_filter(req).expect("orientation");
    assert_eq!(
        written_ids(&output),
        vec!["1:100:A:T".to_string(), "1:200:C:G".to_string()]
    );
    assert_eq!(summary.gwas_keys[0].ids_skipped, 1);
    assert_eq!(summary.rows_kept_by_key, 2);
    assert_eq!(summary.rows_kept_by_threshold, 0);
}

/// Phenotype A's keys do not keep a variant that exists only under B.
/// An unselected sibling phenotype's parquet is not opened.
#[test]
fn phenotype_keys_do_not_cross_and_sibling_parquet_is_not_read() {
    let tmp = tempfile::tempdir().unwrap();
    let mut a_rows = vec![alleles("a-only", "A", "T", 100, None)];
    a_rows[0].phenoname = "PHEA".into();
    let mut b_rows = vec![alleles("b-only", "C", "G", 200, Some(0.9))];
    b_rows[0].phenoname = "PHEB".into();
    let root = tmp.path();
    let table_a = write_layout_at(
        root,
        "EUR",
        "PHEA",
        TableLayout::Ancestry,
        None,
        &[("part-chr1", "chr1", &a_rows)],
    );
    let _table_b = write_layout_at(
        root,
        "EUR",
        "PHEB",
        TableLayout::Ancestry,
        None,
        &[("part-chr1", "chr1", &b_rows)],
    );
    let gwas = tmp.path().join("gwas/sample_set_id=EUR");
    write_id_parquet(&gwas.join("phenotype_id=PHEA/chrom=1"), &["1:50:C:G"]);
    write_id_parquet(&gwas.join("phenotype_id=PHEB/chrom=1"), &["1:100:A:T"]);
    write_id_parquet(&gwas.join("phenotype_id=PHEC/chrom=1"), &["1:200:C:G"]);
    let output = tmp.path().join("out");
    let parent = table_a.parent().unwrap();
    let mut req = request(&table_a, &output, None, None, WriteMode::ErrorIfExists);
    req.hail_tables = parent
        .join("phenotype_*_exome_results.ht")
        .to_string_lossy()
        .into_owned();
    req.gwas_results = tmp.path().join("gwas").to_string_lossy().into_owned();
    let (summary, trace) = run_hail_filter_traced(req).expect("two phenotypes");
    assert_eq!(summary.tables_opened, 2);
    assert_eq!(written_ids(&output), Vec::<String>::new());
    assert!(trace
        .parquet_read
        .iter()
        .any(|path| path.contains("phenotype_id=PHEA")));
    assert!(trace
        .parquet_read
        .iter()
        .any(|path| path.contains("phenotype_id=PHEB")));
    assert!(trace
        .parquet_read
        .iter()
        .all(|path| !path.contains("phenotype_id=PHEC")));
}

/// Parquet that sits directly under `phenotype_id=` is the key source when
/// the tree left `chrom` in the file. `--chromosomes` then filters the id.
#[test]
fn flat_phenotype_parquet_is_the_key_source() {
    let tmp = tempfile::tempdir().unwrap();
    let rows = vec![
        alleles("chr1", "A", "T", 100, None),
        alleles("chr2", "C", "G", 200, None),
    ];
    let mut chr2 = rows[1].clone();
    chr2.chr = Some("chr2".into());
    chr2.contig = Some("chr2".into());
    let table = write_table_parts(
        tmp.path(),
        &[
            ("part-chr1", "chr1", &[rows[0].clone()]),
            ("part-chr2", "chr2", &[chr2]),
        ],
    );
    let gwas = tmp
        .path()
        .join("gwas/sample_set_id=eur/phenotype_id=1740555");
    write_id_parquet(&gwas, &["1:100:A:T", "2:200:C:G"]);
    let output = tmp.path().join("out");
    let mut req = request(&table, &output, Some("1"), None, WriteMode::ErrorIfExists);
    req.gwas_results = tmp.path().join("gwas").to_string_lossy().into_owned();
    req.gwas_sample_set = "eur".into();
    let summary = run_hail_filter(req).expect("flat keys");
    assert_eq!(written_ids(&output), vec!["1:100:A:T".to_string()]);
    assert_eq!(summary.gwas_keys[0].keys_loaded, 1);
}

/// `chrom=chr1` matches `--chromosomes 1`. A selection that matches no
/// `chrom=` child does not fall through to parquet in the phenotype directory.
#[test]
fn chr_prefixed_chrom_directory_matches_a_bare_request() {
    let tmp = tempfile::tempdir().unwrap();
    let rows = vec![alleles("chr1", "A", "T", 100, None)];
    let table = write_table_parts(tmp.path(), &[("part-chr1", "chr1", &rows)]);
    let gwas = tmp
        .path()
        .join("gwas/sample_set_id=EUR/phenotype_id=1740555");
    write_id_parquet(&gwas.join("chrom=chr1"), &["1:100:A:T"]);
    write_id_parquet(&gwas, &["1:100:T:A"]);
    let output = tmp.path().join("out");
    let mut req = request(&table, &output, Some("1"), None, WriteMode::ErrorIfExists);
    req.gwas_results = tmp.path().join("gwas").to_string_lossy().into_owned();
    let (summary, trace) = run_hail_filter_traced(req).expect("chr prefix dir");
    assert_eq!(written_ids(&output), vec!["1:100:A:T".to_string()]);
    assert_eq!(summary.gwas_keys[0].keys_loaded, 1);
    assert!(trace
        .parquet_read
        .iter()
        .all(|path| path.contains("chrom=chr1")));
}

/// `--chromosomes 1` does not open `chrom=2` under the selected phenotype.
#[test]
fn chromosome_filter_does_not_open_other_gwas_chroms() {
    let tmp = tempfile::tempdir().unwrap();
    let mut chr2 = alleles("chr2-key", "A", "T", 100, None);
    chr2.chr = Some("chr2".into());
    chr2.contig = Some("chr2".into());
    let table = write_table_parts(
        tmp.path(),
        &[
            (
                "part-chr1",
                "chr1",
                &[alleles("chr1-key", "A", "T", 100, None)],
            ),
            ("part-chr2", "chr2", &[chr2]),
        ],
    );
    let gwas = tmp
        .path()
        .join("gwas/sample_set_id=EUR/phenotype_id=1740555");
    write_id_parquet(&gwas.join("chrom=1"), &["1:100:A:T"]);
    write_id_parquet(&gwas.join("chrom=2"), &["2:100:A:T"]);
    let output = tmp.path().join("out");
    let mut req = request(&table, &output, Some("1"), None, WriteMode::ErrorIfExists);
    req.gwas_results = tmp.path().join("gwas").to_string_lossy().into_owned();
    let (_summary, trace) = run_hail_filter_traced(req).expect("chrom filter");
    assert_eq!(written_ids(&output), vec!["1:100:A:T".to_string()]);
    assert!(trace
        .parquet_read
        .iter()
        .all(|path| !path.contains("chrom=2")));
}

#[test]
fn empty_key_set_still_writes_threshold_hits() {
    let tmp = tempfile::tempdir().unwrap();
    let rows = vec![
        alleles("threshold", "A", "T", 100, Some(1e-9)),
        alleles("key-miss", "C", "G", 200, None),
    ];
    let table = write_table_parts(tmp.path(), &[("part-chr1", "chr1", &rows)]);
    let gwas = tmp.path().join("gwas");
    write_id_parquet(
        &gwas.join("sample_set_id=EUR/phenotype_id=1740555/chrom=1"),
        &["1:999:G:A"],
    );
    let output = tmp.path().join("out");
    let mut req = request(&table, &output, None, None, WriteMode::ErrorIfExists);
    req.gwas_results = gwas.to_string_lossy().into_owned();
    let summary = run_hail_filter(req).expect("empty keys");
    assert_eq!(written_ids(&output), vec!["1:100:A:T".to_string()]);
    assert_eq!(summary.rows_kept_by_key, 0);
    assert_eq!(summary.rows_kept_by_threshold, 1);
    assert_eq!(summary.gwas_keys[0].keys_loaded, 1);
}

#[test]
fn missing_phenotype_directory_uses_the_threshold_rule() {
    let tmp = tempfile::tempdir().unwrap();
    let rows = vec![alleles("threshold", "A", "T", 100, Some(1e-9))];
    let table = write_table_parts(tmp.path(), &[("part-chr1", "chr1", &rows)]);
    let gwas = tmp.path().join("gwas");
    write_id_parquet(
        &gwas.join("sample_set_id=EUR/phenotype_id=OTHER/chrom=1"),
        &["1:100:A:T"],
    );
    let output = tmp.path().join("out");
    let mut req = request(&table, &output, None, None, WriteMode::ErrorIfExists);
    req.gwas_results = gwas.to_string_lossy().into_owned();
    let summary = run_hail_filter(req).expect("absent phenotype dir");
    assert_eq!(summary.rows_written, 1);
    assert_eq!(summary.gwas_keys[0].gwas_partition, "");
    assert_eq!(summary.gwas_keys[0].keys_loaded, 0);
    assert_eq!(sidecars(&output).len(), 1);
}

/// `--where` drops a threshold row and does not drop a key hit.
#[test]
fn where_does_not_drop_a_key_hit() {
    let tmp = tempfile::tempdir().unwrap();
    let mut key_only = alleles("key", "A", "T", 100, None);
    key_only.beta = Some(-1.0);
    let mut threshold = alleles("threshold", "C", "G", 200, Some(1e-9));
    threshold.beta = Some(-1.0);
    let rows = vec![key_only, threshold];
    let table = write_table_parts(tmp.path(), &[("part-chr1", "chr1", &rows)]);
    let gwas = tmp.path().join("gwas");
    write_id_parquet(
        &gwas.join("sample_set_id=EUR/phenotype_id=1740555/chrom=1"),
        &["1:100:A:T"],
    );
    let output = tmp.path().join("out");
    let mut req = request(
        &table,
        &output,
        None,
        Some("BETA > 0"),
        WriteMode::ErrorIfExists,
    );
    req.gwas_results = gwas.to_string_lossy().into_owned();
    let summary = run_hail_filter(req).expect("where and key");
    assert_eq!(written_ids(&output), vec!["1:100:A:T".to_string()]);
    assert_eq!(summary.rows_kept_by_key, 1);
    assert_eq!(summary.rows_kept_by_threshold, 0);
    assert_eq!(summary.funnel[0].rows_p_kept, 0);
    assert_eq!(summary.funnel[0].rows_mac_kept, 0);
    assert!(summary.funnel[0].hits_at.values().all(|count| *count == 0));
}

/// A meta tree's first level is `phenotype_id=`. `--gwas-sample-set` is an error.
#[test]
fn meta_tree_keys_match_without_a_sample_set() {
    let tmp = tempfile::tempdir().unwrap();
    let rows = vec![alleles("key", "A", "T", 100, None)];
    let table = write_table_parts(tmp.path(), &[("part-chr1", "chr1", &rows)]);
    let gwas = tmp.path().join("meta");
    write_id_parquet(&gwas.join("phenotype_id=1740555/chrom=1"), &["1:100:A:T"]);
    let output = tmp.path().join("out");
    let mut req = request(&table, &output, None, None, WriteMode::ErrorIfExists);
    req.gwas_results = gwas.to_string_lossy().into_owned();
    let summary = run_hail_filter(req).expect("meta keys");
    assert_eq!(written_ids(&output), vec!["1:100:A:T".to_string()]);
    assert!(summary.gwas_keys[0]
        .gwas_partition
        .ends_with("phenotype_id=1740555"));
    let rejected = tmp.path().join("rejected");
    let mut flagged = request(&table, &rejected, None, None, WriteMode::ErrorIfExists);
    flagged.gwas_results = gwas.to_string_lossy().into_owned();
    flagged.gwas_sample_set = "EUR".into();
    let err = run_hail_filter(flagged).expect_err("sample set on meta");
    assert!(err.to_string().contains("--gwas-sample-set"), "{err}");
    assert!(sidecars(&rejected).is_empty());
}

#[test]
fn ambiguous_sample_set_fails_before_a_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let rows = vec![alleles("threshold", "A", "T", 100, Some(1e-9))];
    let table = write_table_parts(tmp.path(), &[("part-chr1", "chr1", &rows)]);
    let gwas = tmp.path().join("gwas");
    write_id_parquet(
        &gwas.join("sample_set_id=EUR/phenotype_id=1740555/chrom=1"),
        &["1:100:A:T"],
    );
    write_id_parquet(
        &gwas.join("sample_set_id=AFR/phenotype_id=1740555/chrom=1"),
        &["1:100:A:T"],
    );
    let output = tmp.path().join("out");
    let mut req = request(&table, &output, None, None, WriteMode::ErrorIfExists);
    req.gwas_results = gwas.to_string_lossy().into_owned();
    let err = run_hail_filter(req).expect_err("two sample sets");
    assert!(err.to_string().contains("--gwas-sample-set"), "{err}");
    assert!(sidecars(&output).is_empty());
}

#[test]
fn unknown_sample_set_fails_before_a_sidecar() {
    let tmp = tempfile::tempdir().unwrap();
    let rows = vec![alleles("threshold", "A", "T", 100, Some(1e-9))];
    let table = write_table_parts(tmp.path(), &[("part-chr1", "chr1", &rows)]);
    let gwas = tmp.path().join("gwas");
    write_id_parquet(
        &gwas.join("sample_set_id=EUR/phenotype_id=1740555/chrom=1"),
        &["1:100:A:T"],
    );
    write_id_parquet(
        &gwas.join("sample_set_id=AFR/phenotype_id=1740555/chrom=1"),
        &["1:100:A:T"],
    );
    let output = tmp.path().join("out");
    let mut req = request(&table, &output, None, None, WriteMode::ErrorIfExists);
    req.gwas_results = gwas.to_string_lossy().into_owned();
    req.gwas_sample_set = "EAS".into();
    let err = run_hail_filter(req).expect_err("unknown sample set");
    let text = err.to_string();
    assert!(text.contains("--gwas-sample-set"), "{err}");
    assert!(text.contains("sample_set_id=AFR"), "{err}");
    assert!(text.contains("sample_set_id=EUR"), "{err}");
    assert!(sidecars(&output).is_empty());
}

/// Hail tasks pass EUR. The filtered GWAS tree stores eur.
#[test]
fn sample_set_case_fold_selects_the_one_matching_child() {
    let tmp = tempfile::tempdir().unwrap();
    let rows = vec![alleles("key", "A", "T", 100, None)];
    let table = write_table_parts(tmp.path(), &[("part-chr1", "chr1", &rows)]);
    let gwas = tmp.path().join("gwas");
    write_id_parquet(
        &gwas.join("sample_set_id=eur/phenotype_id=1740555/chrom=1"),
        &["1:100:A:T"],
    );
    write_id_parquet(
        &gwas.join("sample_set_id=afr/phenotype_id=1740555/chrom=1"),
        &["1:100:T:A"],
    );
    let output = tmp.path().join("out");
    let mut req = request(&table, &output, None, None, WriteMode::ErrorIfExists);
    req.gwas_results = gwas.to_string_lossy().into_owned();
    req.gwas_sample_set = "EUR".into();
    let summary = run_hail_filter(req).expect("case fold");
    assert_eq!(written_ids(&output), vec!["1:100:A:T".to_string()]);
    assert!(summary.gwas_keys[0]
        .gwas_partition
        .contains("sample_set_id=eur"));
}

fn capturing_logger() -> &'static CapturingLogger {
    use std::sync::OnceLock;
    static LOGGER: OnceLock<&'static CapturingLogger> = OnceLock::new();
    LOGGER.get_or_init(|| {
        let logger: &'static CapturingLogger = Box::leak(Box::new(CapturingLogger {
            records: Mutex::new(Vec::new()),
        }));
        // A sibling crate's tests may already have installed the process
        // logger. This binary's tests own it.
        let _ = log::set_logger(logger);
        log::set_max_level(log::LevelFilter::Warn);
        logger
    })
}
