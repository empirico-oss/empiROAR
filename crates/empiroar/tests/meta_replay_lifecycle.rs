//! Run-metadata lifecycle of `empiroar meta`: the sidecar session starts
//! before any input is opened, so every failure after id assignment records
//! `status=failed`, and a repeated `--run-id` is refused before any result
//! file changes.
//!
//! Result leaves are named after the session run id
//! (`<run-id>-part-001.parquet`), so these tests also pin the publication
//! contract: fixed and generated ids, both methods, the per-planned-partition
//! write-mode enforcement (`error-if-exists` refusing occupied partitions,
//! `append-skip-existing` skipping them), and overwrite cleanup of obsolete
//! run leaves.
#![cfg(feature = "gwas")]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use arrow::array::{ArrayRef, Float32Array, Float64Array, StringArray, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use clap::Parser;
use parquet::arrow::ArrowWriter;
use tempfile::TempDir;

use empiroar::cli::args::MetaArgs;

#[derive(Parser)]
struct MetaCli {
    #[command(flatten)]
    args: MetaArgs,
}

const COUNT_COLUMNS: [&str; 10] = [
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
];

struct Fixture {
    dir: TempDir,
}

impl Fixture {
    fn new() -> Self {
        Self {
            dir: tempfile::tempdir().unwrap(),
        }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn gwas(&self) -> PathBuf {
        self.path("gwas")
    }

    fn output(&self) -> PathBuf {
        self.path("meta")
    }

    fn sidecar(&self, run_id: &str) -> PathBuf {
        self.sidecar_of("meta_ivw_fe", run_id)
    }

    /// The sidecar path for a method's own file prefix
    /// (`meta_ivw_fe` / `meta_ivw_re_dl`).
    fn sidecar_of(&self, prefix: &str, run_id: &str) -> PathBuf {
        self.output()
            .join("metadata")
            .join(format!("{prefix}__{run_id}.jsonl"))
    }

    /// The one phenotype/chrom partition the fixture's replay writes.
    fn partition_dir(&self) -> PathBuf {
        self.output().join("phenotype_id=qt").join("chrom=chr1")
    }

    /// The run-named leaf a run publishes: `<run-id>-part-001.parquet`.
    fn leaf_of(&self, run_id: &str) -> PathBuf {
        self.partition_dir()
            .join(format!("{run_id}-part-001.parquet"))
    }

    /// Two cohorts sharing three chr1 variants, plus a GWAS sidecar. Replay
    /// does not read that sidecar; `pop1`, `pop2` is already alphabetical.
    fn write_gwas_tree(&self) {
        for (cohort, shift) in [("pop1", 0.0f32), ("pop2", 0.05)] {
            let leaf = self.leaf(cohort);
            fs::create_dir_all(&leaf).unwrap();
            write_gwas_parquet(&leaf.join("part-0.parquet"), shift);
        }
        let metadata = self.gwas().join("metadata");
        fs::create_dir_all(&metadata).unwrap();
        let envelope = serde_json::json!({
            "run_id": "gwas-1",
            "status": "ok",
            "analysis_specific": {
                "sample_set_ids": ["pop1", "pop2"],
                "effect_allele_orientation": "alt",
            },
        });
        fs::write(
            metadata.join("gwas_run__gwas-1.jsonl"),
            format!("{envelope}\n"),
        )
        .unwrap();
    }

    /// Rewrite `cohort`'s leaf with one id at two positions. Discover reads
    /// the file; the replay worker fails on it.
    fn fail_cohort_in_the_worker(&self, cohort: &str) {
        write_gwas_parquet_with_ids(
            &self.leaf(cohort).join("part-0.parquet"),
            0.0,
            ["rs1", "rs1", "chr1:300:A:G"],
        );
    }

    fn leaf(&self, cohort: &str) -> PathBuf {
        self.leaf_for(cohort, "qt")
    }

    /// `leaf` for an arbitrary phenotype, so a second phenotype can share the
    /// fixture's chr1 axis and a run can plan partitions disjoint from the
    /// first phenotype's.
    fn leaf_for(&self, cohort: &str, phenotype: &str) -> PathBuf {
        self.gwas()
            .join(format!("sample_set_id={cohort}"))
            .join(format!("phenotype_id={phenotype}"))
            .join("chrom=chr1")
    }

    /// Both cohorts' leaves for a second phenotype.
    fn write_gwas_phenotype(&self, phenotype: &str) {
        for (cohort, shift) in [("pop1", 0.0f32), ("pop2", 0.05)] {
            let leaf = self.leaf_for(cohort, phenotype);
            fs::create_dir_all(&leaf).unwrap();
            write_gwas_parquet(&leaf.join("part-0.parquet"), shift);
        }
    }

    /// Replace a leaf file with a directory of the same name. A footer open
    /// of that path fails; a skip that drops the leaf before the open does
    /// not see it.
    fn replace_leaf_with_directory(&self, cohort: &str, phenotype: &str) {
        let leaf = self.leaf_for(cohort, phenotype).join("part-0.parquet");
        fs::remove_file(&leaf).unwrap();
        fs::create_dir(&leaf).unwrap();
    }

    fn run(&self, extra: &[&str]) -> Result<(), Box<dyn std::error::Error>> {
        let gwas = self.gwas().display().to_string();
        let output = self.output().display().to_string();
        let working_dir = self.path("staging").display().to_string();
        let mut argv = vec![
            "meta",
            "--gwas-output",
            &gwas,
            "--output",
            &output,
            "--working-dir",
            &working_dir,
            "--compaction-workers",
            "1",
            // The fixture writes MAC 30. The production MAC default would
            // drop every row before the lifecycle claim.
            "--min-mac",
            "0",
        ];
        argv.extend_from_slice(extra);
        let args = MetaCli::try_parse_from(argv).unwrap().args;
        empiroar::cli::meta::run(
            &args,
            &empiroar_settings::Sourced::new(1, empiroar_settings::Source::Explicit),
        )
    }

    /// One successful replay under `run_id`, returning its published leaf.
    fn run_ok(&self, extra: &[&str]) -> PathBuf {
        let run_id = extra
            .iter()
            .position(|flag| *flag == "--run-id")
            .map(|at| extra[at + 1])
            .expect("every run_ok invocation pins --run-id");
        self.run(extra).expect("replay succeeds");
        let leaf = self.leaf_of(run_id);
        assert!(
            leaf.is_file(),
            "run {run_id} must publish {}",
            leaf.display()
        );
        leaf
    }
}

fn write_gwas_parquet(path: &Path, shift: f32) {
    write_gwas_parquet_with_ids(
        path,
        shift,
        ["chr1:100:A:G", "chr1:200:A:G", "chr1:300:A:G"],
    );
}

/// Positions 100, 200, 300 under `ids`.
fn write_gwas_parquet_with_ids(path: &Path, shift: f32, ids: [&str; 3]) {
    let mut fields = vec![
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("beta", DataType::Float32, true),
        Field::new("standard_error", DataType::Float32, true),
        Field::new("regression_type", DataType::Utf8, true),
        // Production GWAS files carry both headline columns. Replay refuses
        // a file that wrote neither, including a quantitative file.
        Field::new("p_value", DataType::Float64, true),
        Field::new("error_kind", DataType::Utf8, true),
        Field::new("effect_allele", DataType::Utf8, true),
    ];
    fields.extend(
        COUNT_COLUMNS
            .iter()
            .map(|name| Field::new(*name, DataType::UInt32, false)),
    );
    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(ids.to_vec())),
        Arc::new(UInt32Array::from(vec![100, 200, 300])),
        Arc::new(Float32Array::from(vec![
            0.10 + shift,
            -0.20 + shift,
            0.30 + shift,
        ])),
        Arc::new(Float32Array::from(vec![0.05, 0.06, 0.07])),
        Arc::new(StringArray::from(vec!["LinearRegression"; 3])),
        Arc::new(Float64Array::from(vec![Some(0.01); 3])),
        Arc::new(StringArray::from(vec![None::<&str>; 3])),
        Arc::new(StringArray::from(vec!["G"; 3])),
    ];
    columns.extend(
        COUNT_COLUMNS
            .iter()
            .map(|_| Arc::new(UInt32Array::from(vec![30; 3])) as ArrayRef),
    );
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    let mut writer =
        ArrowWriter::try_new(fs::File::create(path).unwrap(), batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn read_json(path: &Path) -> serde_json::Value {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_slice(&bytes).unwrap()
}

/// Every `.parquet` under `root`, sorted, with its bytes and mtime.
fn parquet_files(root: &Path) -> Vec<(PathBuf, Vec<u8>, SystemTime)> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "parquet") {
                let modified = entry.metadata().unwrap().modified().unwrap();
                out.push((path.clone(), fs::read(&path).unwrap(), modified));
            }
        }
    }
    out.sort();
    out
}

fn direction_of(path: &Path) -> String {
    use arrow::array::StringArray;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let file = fs::File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap_or_else(|e| panic!("footer {}: {e}", path.display()))
        .build()
        .expect("result leaf reader");
    let batch = reader
        .into_iter()
        .next()
        .expect("a pooled row")
        .expect("result leaf batch");
    let column = batch
        .column_by_name("direction")
        .expect("direction column")
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("direction is utf8");
    column.value(0).to_string()
}

fn parquet_row_count(path: &Path) -> usize {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let file = fs::File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap_or_else(|e| panic!("footer {}: {e}", path.display()))
        .build()
        .expect("result leaf reader");
    reader
        .map(|batch| batch.expect("result leaf batch").num_rows())
        .sum()
}

/// A second copy of every row group. Compaction reads parquet, so this is the
/// extra rows a merge keeps and an overwrite of the partition drops.
fn double_parquet_rows(path: &Path) {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::arrow::ArrowWriter;
    let file = fs::File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap_or_else(|e| panic!("footer {}: {e}", path.display()));
    let schema = builder.schema().clone();
    let batches: Vec<_> = builder
        .build()
        .expect("result leaf reader")
        .map(|batch| batch.expect("result leaf batch"))
        .collect();
    let mut writer = ArrowWriter::try_new(fs::File::create(path).unwrap(), schema, None).unwrap();
    for batch in batches.iter().chain(batches.iter()) {
        writer.write(batch).unwrap();
    }
    writer.close().unwrap();
}

#[test]
fn a_missing_cohort_is_skipped_and_recorded_on_an_ok_sidecar() {
    let fixture = Fixture::new();
    fixture.write_gwas_tree();
    fixture
        .run(&["--run-id", "meta-skip", "--cohorts", "pop1,mid,pop2,sas"])
        .expect("present cohorts are enough");
    let json = read_json(&fixture.sidecar("meta-skip"));
    assert_eq!(json["status"], "ok");
    assert_eq!(
        json["analysis_specific"]["cohorts"],
        serde_json::json!(["pop1", "mid", "pop2", "sas"])
    );
    assert_eq!(
        json["analysis_specific"]["warnings"],
        serde_json::json!([
            "--cohorts lists 2 cohort(s) absent from the GWAS output partitions: mid, sas"
        ])
    );
    assert!(
        json["analysis_specific"]["n_meta_records"]
            .as_u64()
            .unwrap()
            > 0
    );
    let direction = direction_of(&fixture.leaf_of("meta-skip"));
    assert_eq!(
        direction.len(),
        4,
        "direction width is the listed cohort count: {direction}"
    );
    assert!(
        direction.chars().nth(1) == Some('?') && direction.chars().nth(3) == Some('?'),
        "absent slots stay in place: {direction}"
    );
}

#[test]
fn a_cohort_list_with_no_present_id_writes_a_failed_sidecar() {
    let fixture = Fixture::new();
    fixture.write_gwas_tree();
    let err = fixture
        .run(&[
            "--run-id",
            "meta-m",
            "--cohorts",
            "mid,sas",
            "--description",
            "replay",
            "--tags",
            "a, b",
        ])
        .expect_err("a missing GWAS input must fail");
    let returned = err.to_string();
    assert!(
        returned.contains("none have a GWAS output partition"),
        "{returned}"
    );

    let json = read_json(&fixture.sidecar("meta-m"));
    assert_eq!(json["status"], "failed");
    assert_eq!(
        json["analysis_specific"]["error_message"].as_str().unwrap(),
        returned
    );
    assert_eq!(json["run_id"], "meta-m");
    assert_eq!(json["analysis_type"], "meta_ivw_fe");
    assert_eq!(json["description"], "replay");
    assert_eq!(json["tags"], serde_json::json!(["a", "b"]));
    // Discover fails before the resolved set exists, so the failed sidecar
    // still names the requested ids. `warnings` is the skip record, and this
    // path did not skip.
    assert_eq!(
        json["analysis_specific"]["cohorts"],
        serde_json::json!(["mid", "sas"])
    );
    assert!(json["analysis_specific"].get("warnings").is_none());
    assert_eq!(json["analysis_specific"]["n_meta_records"], 0);
}

/// `--require-all-cohorts` means every listed id contributes. An absent id
/// cannot, so the run fails and the sidecar still names the requested list.
#[test]
fn require_all_cohorts_fails_when_a_listed_id_is_absent() {
    let fixture = Fixture::new();
    fixture.write_gwas_tree();
    let err = fixture
        .run(&[
            "--run-id",
            "meta-all",
            "--cohorts",
            "pop1,mid,pop2",
            "--require-all-cohorts",
        ])
        .expect_err("require-all cannot accept a missing partition");
    let returned = err.to_string();
    let json = read_json(&fixture.sidecar("meta-all"));
    assert_eq!(json["status"], "failed");
    let message = json["analysis_specific"]["error_message"].as_str().unwrap();
    assert_eq!(returned, message);
    assert!(
        message.contains("--require-all-cohorts") && message.contains("mid"),
        "{message}"
    );
    assert_eq!(
        json["analysis_specific"]["cohorts"],
        serde_json::json!(["pop1", "mid", "pop2"])
    );
    assert!(json["analysis_specific"].get("warnings").is_none());
}

/// `pop3` wrote only `bmi`. Under `--phenotypes qt` it is present in the
/// output with no partition for the selection.
fn write_tree_with_a_cohort_missing_qt(fixture: &Fixture) {
    fixture.write_gwas_tree();
    let leaf = fixture.leaf_for("pop3", "bmi");
    fs::create_dir_all(&leaf).unwrap();
    write_gwas_parquet(&leaf.join("part-0.parquet"), 0.1);
}

/// A listed id present in the output with nothing for `--phenotypes` cannot
/// contribute, so `--require-all-cohorts` fails and names it.
#[test]
fn require_all_cohorts_fails_when_a_listed_id_has_no_selected_partition() {
    let fixture = Fixture::new();
    write_tree_with_a_cohort_missing_qt(&fixture);
    let err = fixture
        .run(&[
            "--run-id",
            "meta-all-sel",
            "--cohorts",
            "pop1,pop2,pop3",
            "--phenotypes",
            "qt",
            "--require-all-cohorts",
        ])
        .expect_err("require-all cannot accept a cohort with no qt partition");
    assert_eq!(
        err.to_string(),
        "--require-all-cohorts is set and --cohorts lists 1 cohort(s) with no GWAS \
         partition for the selected chromosome or phenotype: pop3"
    );
    let json = read_json(&fixture.sidecar("meta-all-sel"));
    assert_eq!(json["status"], "failed");
}

/// An absent id and an id with no partition for the selection are two
/// warnings on one ok sidecar, in that order.
#[test]
fn both_cohort_warning_kinds_are_recorded_on_one_sidecar() {
    let fixture = Fixture::new();
    write_tree_with_a_cohort_missing_qt(&fixture);
    fixture
        .run(&[
            "--run-id",
            "meta-two-warnings",
            "--cohorts",
            "pop1,gone,pop2,pop3",
            "--phenotypes",
            "qt",
        ])
        .expect("pop1 and pop2 are enough");
    let json = read_json(&fixture.sidecar("meta-two-warnings"));
    assert_eq!(json["status"], "ok");
    assert_eq!(
        json["analysis_specific"]["warnings"],
        serde_json::json!([
            "--cohorts lists 1 cohort(s) absent from the GWAS output partitions: gone",
            "--cohorts lists 1 cohort(s) with no GWAS partition for the selected \
             chromosome or phenotype: pop3",
        ])
    );
    let direction = direction_of(&fixture.leaf_of("meta-two-warnings"));
    assert_eq!(direction.len(), 4, "{direction}");
    assert_eq!(&direction[1..2], "?", "{direction}");
    assert_eq!(&direction[3..4], "?", "{direction}");
}

/// A phenotype listed twice is selected once, as on main.
#[test]
fn a_repeated_phenotype_is_selected_once() {
    let fixture = Fixture::new();
    fixture.write_gwas_tree();
    let leaf = fixture.run_ok(&["--run-id", "meta-dup", "--phenotypes", "qt,qt"]);
    assert_eq!(parquet_row_count(&leaf), POOLED_ROWS);
}

#[test]
fn a_rerun_under_error_if_exists_fails_before_meta_results_change() {
    let fixture = Fixture::new();
    fixture.write_gwas_tree();
    fixture
        .run(&["--run-id", "meta-r"])
        .expect("first replay succeeds");
    let first = read_json(&fixture.sidecar("meta-r"));
    assert_eq!(first["status"], "ok");
    assert_eq!(first["analysis_specific"]["n_meta_records"], 3);
    let sidecar_before = fs::read(fixture.sidecar("meta-r")).unwrap();
    let results_before = parquet_files(&fixture.output());
    assert!(!results_before.is_empty());

    let err = fixture
        .run(&["--run-id", "meta-r"])
        .expect_err("a repeated run id must fail");
    assert!(err.to_string().contains("already exists"), "{err}");
    assert_eq!(fs::read(fixture.sidecar("meta-r")).unwrap(), sidecar_before);
    assert_eq!(parquet_files(&fixture.output()), results_before);
}

/// The single `.parquet` leaf directly under
/// `phenotype_id=<phenotype>/chrom=chr1`, with its bytes. A partition
/// written by one replay run holds exactly one run-named leaf, so this
/// panics naming the candidates when the count is not one.
fn partition_file(files: &[(PathBuf, Vec<u8>, SystemTime)], phenotype: &str) -> (PathBuf, Vec<u8>) {
    let partition = format!("phenotype_id={phenotype}/chrom=chr1");
    let matches: Vec<(PathBuf, Vec<u8>, SystemTime)> = files
        .iter()
        .filter(|(path, _, _)| {
            path.parent()
                .is_some_and(|parent| parent.ends_with(&partition))
        })
        .cloned()
        .collect();
    assert_eq!(
        matches.len(),
        1,
        "expected exactly one result leaf for phenotype {phenotype}; found {:?}",
        matches
            .iter()
            .map(|(p, _, _)| p.display().to_string())
            .collect::<Vec<_>>()
    );
    let (path, bytes, _) = matches.into_iter().next().unwrap();
    (path, bytes)
}

/// Regression: the meta sink builder ignored `error-if-exists` and
/// `append-skip-existing`, so a replay under a **new** run id passed the
/// sidecar's same-run-id check, then merge-compacted its rows into the
/// existing result leaf (3 -> 6 rows) with exit code 0 -- the cross-run
/// append `append-naive` was being removed for, under the other mode names.
#[test]
fn a_rerun_with_a_new_run_id_under_error_if_exists_fails_before_meta_results_change() {
    let fixture = Fixture::new();
    fixture.write_gwas_tree();
    fixture
        .run(&["--run-id", "meta-e1"])
        .expect("first replay succeeds");
    let results_before = parquet_files(&fixture.output());
    let (qt_path, _) = partition_file(&results_before, "qt");
    assert_eq!(parquet_row_count(&qt_path), 3);

    let err = fixture
        .run(&["--run-id", "meta-e2"])
        .expect_err("a new run id must still refuse the existing partition");
    assert!(err.to_string().contains("error-if-exists"), "{err}");
    assert!(
        err.to_string().contains("phenotype_id=qt/chrom=chr1"),
        "the error must name the conflicting partition: {err}"
    );

    // Failed before compute: the partition bytes and row count are unchanged,
    // and the failed run still records its sidecar.
    assert_eq!(parquet_files(&fixture.output()), results_before);
    assert_eq!(parquet_row_count(&qt_path), 3);
    assert_eq!(read_json(&fixture.sidecar("meta-e2"))["status"], "failed");
}

/// Under `error-if-exists`, a run whose planned partitions are disjoint from
/// what the root already holds (a different phenotype) succeeds into the
/// same root: the refusal is per planned partition, not per output root.
#[test]
fn error_if_exists_accepts_disjoint_planned_partitions_into_one_root() {
    let fixture = Fixture::new();
    fixture.write_gwas_tree();
    fixture.write_gwas_phenotype("bmi");
    fixture
        .run(&["--run-id", "meta-j1", "--phenotypes", "qt"])
        .expect("qt replay succeeds");
    fixture
        .run(&["--run-id", "meta-j2", "--phenotypes", "bmi"])
        .expect("a disjoint phenotype replay must succeed into the same root");

    let results = parquet_files(&fixture.output());
    let (qt_path, _) = partition_file(&results, "qt");
    let (bmi_path, _) = partition_file(&results, "bmi");
    assert_eq!(parquet_row_count(&qt_path), 3);
    assert_eq!(parquet_row_count(&bmi_path), 3);
}

#[test]
fn append_skip_existing_preserves_existing_partitions_and_writes_missing_ones() {
    let fixture = Fixture::new();
    fixture.write_gwas_tree();
    fixture.write_gwas_phenotype("bmi");
    fixture
        .run(&["--run-id", "meta-k1", "--phenotypes", "qt"])
        .expect("first replay succeeds");
    let before = parquet_files(&fixture.output());
    let (qt_path, qt_bytes) = partition_file(&before, "qt");

    // No phenotype filter, so the resume plans both (qt, chr1) and
    // (bmi, chr1): the first exists and must stay byte-identical, the second
    // is missing and must be written.
    fixture
        .run(&[
            "--run-id",
            "meta-k2",
            "--write-mode",
            "append-skip-existing",
        ])
        .expect("resume replay succeeds");

    let after = parquet_files(&fixture.output());
    let (qt_path_after, qt_bytes_after) = partition_file(&after, "qt");
    assert_eq!(qt_path_after, qt_path);
    assert_eq!(
        qt_bytes_after, qt_bytes,
        "the skipped partition must stay byte-identical, not merge-compacted"
    );
    let (bmi_path, _) = partition_file(&after, "bmi");
    assert_eq!(parquet_row_count(&bmi_path), 3);
}

#[test]
fn append_skip_existing_does_not_read_skipped_group_inputs() {
    let fixture = Fixture::new();
    fixture.write_gwas_tree();
    fixture.write_gwas_phenotype("bmi");
    fixture
        .run(&["--run-id", "meta-n1", "--phenotypes", "qt"])
        .expect("first replay succeeds");
    let before = parquet_files(&fixture.output());
    let (qt_path, qt_bytes) = partition_file(&before, "qt");

    // The (qt, chr1) group is fully skipped, so its inputs must never be
    // opened, including the discover footer read. A directory standing in
    // for the leaf makes that open fail with "Is a directory"; an empty or
    // truncated file is tolerated by the footer scan.
    fixture.replace_leaf_with_directory("pop1", "qt");
    fixture.replace_leaf_with_directory("pop2", "qt");

    fixture
        .run(&[
            "--run-id",
            "meta-n2",
            "--write-mode",
            "append-skip-existing",
        ])
        .expect("the resume must not read the skipped group's inputs");

    let after = parquet_files(&fixture.output());
    let (qt_path_after, qt_bytes_after) = partition_file(&after, "qt");
    assert_eq!(qt_path_after, qt_path);
    assert_eq!(qt_bytes_after, qt_bytes);
    let (bmi_path, _) = partition_file(&after, "bmi");
    assert_eq!(parquet_row_count(&bmi_path), 3);
}

#[test]
fn append_skip_existing_with_every_partition_present_finishes_without_changes() {
    let fixture = Fixture::new();
    fixture.write_gwas_tree();
    fixture
        .run(&["--run-id", "meta-q1"])
        .expect("first replay succeeds");
    let before = parquet_files(&fixture.output());
    assert_eq!(before.len(), 1);

    // Every planned partition exists: the resume finishes ok without
    // compute, so the output bytes cannot change.
    fixture
        .run(&[
            "--run-id",
            "meta-q2",
            "--write-mode",
            "append-skip-existing",
        ])
        .expect("an all-exist resume succeeds without compute");

    assert_eq!(parquet_files(&fixture.output()), before);
    let json = read_json(&fixture.sidecar("meta-q2"));
    assert_eq!(json["status"], "ok");
    assert_eq!(json["analysis_specific"]["n_meta_records"], 0);
}

#[test]
fn an_overwrite_rerun_replaces_results_and_sidecar() {
    let fixture = Fixture::new();
    fixture.write_gwas_tree();
    let first_leaf = fixture.run_ok(&["--run-id", "meta-o", "--description", "first"]);
    let first = read_json(&fixture.sidecar("meta-o"));
    let first_rows = parquet_row_count(&first_leaf);

    // Seed the partition with obsolete leaves: a stale copy of the first
    // run's own leaf (rows doubled so a merge would be observable) and an
    // even older run's leaf. Overwrite must remove both.
    double_parquet_rows(&first_leaf);
    let older_leaf = fixture.leaf_of("meta-o-0");
    fs::copy(&first_leaf, &older_leaf).unwrap();
    let obsolete = [first_leaf.clone(), older_leaf.clone()];

    fixture
        .run(&[
            "--run-id",
            "meta-o-2",
            "--description",
            "second",
            "--write-mode",
            "overwrite",
        ])
        .expect("an overwrite rerun succeeds");

    let second = read_json(&fixture.sidecar("meta-o-2"));
    assert_eq!(second["status"], "ok");
    assert_eq!(second["description"], "second");
    assert_ne!(second["created_at"], first["created_at"]);
    for path in &obsolete {
        assert!(
            !path.is_file(),
            "overwrite must remove the obsolete leaf {}",
            path.display()
        );
    }
    let replacement = fixture.leaf_of("meta-o-2");
    assert!(
        replacement.is_file(),
        "the second run publishes {}",
        replacement.display()
    );
    assert_eq!(
        parquet_row_count(&replacement),
        first_rows,
        "the replacement leaf holds the second run's rows, not the seeded merge"
    );
    // Cleanup scope stays the planned partition: the first run's sidecar
    // survives an overwrite of its results.
    assert!(fixture.sidecar("meta-o").is_file());
    let leaves = parquet_files(&fixture.output());
    assert_eq!(leaves.len(), 1, "exactly the replacement leaf remains");
    assert_eq!(leaves[0].0, replacement);
}

#[test]
fn a_failed_worker_writes_a_failed_sidecar_and_exits_non_zero() {
    let fixture = Fixture::new();
    fixture.write_gwas_tree();
    fixture.fail_cohort_in_the_worker("pop2");

    let err = fixture
        .run(&["--run-id", "meta-w"])
        .expect_err("a failed replay worker must exit non-zero");

    let json = read_json(&fixture.sidecar("meta-w"));
    assert_eq!(json["status"], "failed");
    let message = json["analysis_specific"]["error_message"].as_str().unwrap();
    assert!(message.contains("replay drive failed"), "{message}");
    assert_eq!(err.to_string(), message);
    assert_eq!(
        json["analysis_specific"]["cohorts"],
        serde_json::json!(["pop1", "pop2"])
    );
    assert!(json["analysis_specific"].get("status").is_none());
}

/// The fixture's replay always writes this many pooled rows: three variants
/// shared by both cohorts.
const POOLED_ROWS: usize = 3;

#[test]
fn a_profiled_replay_writes_the_resource_profile_timeseries() {
    let fixture = Fixture::new();
    fixture.write_gwas_tree();
    let series = fixture.path("series.parquet");
    let series_arg = series.display().to_string();
    fixture.run_ok(&[
        "--run-id",
        "meta-profile",
        "--resource-profile",
        "--resource-profile-interval",
        "0.1",
        "--resource-profile-output-timeseries",
        &series_arg,
    ]);

    assert!(series.is_file(), "timeseries parquet must be written");
    let file = std::fs::File::open(&series).unwrap();
    let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap();
    let rows: usize = reader.map(|batch| batch.unwrap().num_rows()).sum();
    assert!(
        rows >= 1,
        "timeseries must contain at least one sample, got {rows}"
    );

    let json = read_json(&fixture.sidecar("meta-profile"));
    assert!(json["resource_profile"].is_object(), "{json}");
}

#[test]
fn a_pinned_run_id_names_the_published_leaf() {
    let fixture = Fixture::new();
    fixture.write_gwas_tree();
    let leaf = fixture.run_ok(&["--run-id", "meta-n"]);

    let json = read_json(&fixture.sidecar("meta-n"));
    assert_eq!(json["run_id"], "meta-n");
    assert_eq!(json["status"], "ok");
    assert_eq!(
        parquet_row_count(&leaf),
        POOLED_ROWS,
        "the run-named leaf carries the pooled rows"
    );
    // The Hive layout is unchanged: the leaf sits directly in the
    // phenotype/chrom partition directory.
    assert_eq!(leaf.parent().unwrap(), fixture.partition_dir());
}

#[test]
fn a_generated_run_id_names_the_leaf_after_the_sidecar_id() {
    let fixture = Fixture::new();
    fixture.write_gwas_tree();
    fixture.run(&[]).expect("a generated-id replay succeeds");

    let mut sidecars: Vec<PathBuf> = fs::read_dir(fixture.output().join("metadata"))
        .unwrap()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("meta_ivw_fe__"))
        })
        .collect();
    assert_eq!(sidecars.len(), 1, "one generated sidecar");
    let json = read_json(&sidecars.remove(0));
    let run_id = json["run_id"].as_str().unwrap().to_string();
    assert!(!run_id.is_empty(), "the sidecar carries its run id");

    let leaves = parquet_files(&fixture.output());
    assert_eq!(leaves.len(), 1);
    assert_eq!(
        leaves[0].0,
        fixture.leaf_of(&run_id),
        "the published leaf is named after the sidecar's own generated id"
    );
}

#[test]
fn a_random_effects_replay_also_names_leaves_after_its_sidecar_id() {
    let fixture = Fixture::new();
    fixture.write_gwas_tree();
    let leaf = fixture.run_ok(&["--run-id", "meta-re", "--meta-method", "IVW_RE_DL"]);

    let json = read_json(&fixture.sidecar_of("meta_ivw_re_dl", "meta-re"));
    assert_eq!(json["run_id"], "meta-re");
    assert_eq!(json["analysis_type"], "meta_ivw_re_dl");
    assert_eq!(
        parquet_row_count(&leaf),
        POOLED_ROWS,
        "the random-effects leaf carries the pooled rows"
    );
}
