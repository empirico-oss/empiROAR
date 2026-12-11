//! `run_multicombo` over a real roar dataset on disk: the composite dataset,
//! the manifest under `_empiroar/`, the sidecar, and the write modes.

use std::collections::BTreeSet;
use std::fs::File;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::ThreadId;

use arrow::array::{Array, AsArray, RecordBatch};
use arrow::datatypes::UInt32Type;
use croaring::Bitmap;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::Value;
use tempfile::TempDir;

use empiroar_core::genetic_entity_type::GeneticEntityType;
use empiroar_core::genotype_orientation::VariantOrientation;
use empiroar_core::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::{GenotypeRepository, ParquetGenotypeRepository};
use empiroar_genotype_io::parquet_utils::DatasetCodingMetadata;
use empiroar_genotype_io::synthetic_dataset::{
    OutputLabel, SyntheticDatasetOutput, SyntheticDatasetWriter, SyntheticHeader, SyntheticRow,
};
use empiroar_multicombo::{
    run_multicombo, MissingPolicy, MulticomboError, MulticomboRequest, OrientationPolicy,
};
use empiroar_run_metadata_conformance::{assert_conforms, validator};
use empiroar_runtime::parameter_report::ParameterSource;
use empiroar_runtime::run_metadata::{RunAnnotations, RunId};
use empiroar_storage::{LocalStorageBackend, WriteMode};

const N_SAMPLES: u32 = 8;

/// `(id, hets, encoded_homs, missings)` of one stored row.
type Slots<'a> = (&'a str, Vec<u32>, Vec<u32>, Vec<u32>);
const SCHEMA: &str = include_str!("../../empiroar/schemas/multicombo_run_metadata.schema.json");

fn row(
    id: &str,
    chrom: &str,
    pos: u32,
    hets: &[u32],
    homs: &[u32],
    missings: &[u32],
) -> SyntheticRow {
    SyntheticRow::new(
        id.to_owned(),
        chrom.to_owned(),
        pos,
        Bitmap::of(hets),
        Bitmap::of(homs),
        Bitmap::of(missings),
    )
    .unwrap()
}

/// A direct-coded (Tier C) dataset, one partition per distinct row `chrom`.
fn write_rows(path: &Path, rows: Vec<SyntheticRow>) {
    let label = OutputLabel {
        command: "fixture",
        scope: "a fixture dataset",
    };
    let admitted =
        SyntheticDatasetOutput::admit(path.to_str().unwrap(), WriteMode::ErrorIfExists, label)
            .unwrap();
    let header = SyntheticHeader {
        entity_type: GeneticEntityType::Variant,
        description: "multicombo fixture".to_owned(),
        sample_ids: (0..N_SAMPLES).map(|i| format!("s{i}")).collect(),
        ref_allele: "A",
        alt_allele: "G",
    };
    SyntheticDatasetWriter::survey(&admitted, Arc::new(LocalStorageBackend::new()))
        .unwrap()
        .write(header, rows)
        .unwrap();
}

/// Ids and partitions spelled `1`/`2`; specs below write `chr1`/`chr2`.
/// `1:150:T:C` is the swapped orientation of the spec's `chr1:150:C:T`.
fn source_rows() -> Vec<SyntheticRow> {
    vec![
        row("1:100:A:G", "1", 100, &[1, 2], &[3], &[7]),
        row("1:150:T:C", "1", 150, &[4], &[5], &[]),
        row("2:500:G:A", "2", 500, &[0, 5], &[], &[]),
    ]
}

const SINGLE: &str = r#"{"type":"multicombo","name":"single","default_value":0,"conditions":[{"output_value":1,"variant_calls":[{"variant":"chr1:100:A:G","call":[1,2]}]}]}"#;
const CROSS: &str = r#"{"type":"multicombo","name":"cross","default_value":0,"conditions":[{"output_value":2,"variant_calls":[{"variant":"chr2:500:G:A","call":1},{"variant":"chr1:100:A:G","call":0}]}]}"#;
const SWAPPED: &str = r#"{"type":"multicombo","name":"swapped","default_value":0,"conditions":[{"output_value":1,"variant_calls":[{"variant":"chr1:150:C:T","call":2}]}]}"#;
const ABSENT: &str = r#"{"type":"multicombo","name":"absent","default_value":0,"conditions":[{"output_value":1,"variant_calls":[{"variant":"chr2:900:A:G","call":1}]}]}"#;
/// Needs [`log_rows`]: `1:300:T:A` is the swapped orientation of an A/T SNV.
const PALINDROME: &str = r#"{"type":"multicombo","name":"palindrome","default_value":0,"conditions":[{"output_value":1,"variant_calls":[{"variant":"chr1:300:A:T","call":1}]}]}"#;
/// Condition 2 is shadowed by condition 1; the component is on chrX.
const SHADOW_X: &str = r#"{"type":"multicombo","name":"shadow_x","default_value":0,"conditions":[{"output_value":1,"variant_calls":[{"variant":"chrX:50:C:T","call":1}]},{"output_value":2,"variant_calls":[{"variant":"chrX:50:C:T","call":1},{"variant":"chr1:100:A:G","call":1}]}]}"#;

fn log_rows() -> Vec<SyntheticRow> {
    let mut rows = source_rows();
    rows.push(row("1:300:T:A", "1", 300, &[2], &[], &[]));
    rows.push(row("X:50:C:T", "X", 50, &[6], &[], &[]));
    rows
}

/// This crate's log records, by the thread that logged them, so parallel
/// tests read only their own run's lines.
struct CapturingLogger(Mutex<Vec<(ThreadId, log::Level, String)>>);

impl log::Log for CapturingLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.target().starts_with("empiroar_multicombo")
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            self.0.lock().unwrap().push((
                std::thread::current().id(),
                record.level(),
                record.args().to_string(),
            ));
        }
    }

    fn flush(&self) {}
}

/// `(level, line)` of every record `run` logged on this thread.
fn logged<T>(run: impl FnOnce() -> T) -> (T, Vec<(log::Level, String)>) {
    static LOGGER: OnceLock<&'static CapturingLogger> = OnceLock::new();
    let logger = *LOGGER.get_or_init(|| {
        let logger: &'static CapturingLogger =
            Box::leak(Box::new(CapturingLogger(Mutex::new(Vec::new()))));
        log::set_logger(logger).expect("this test binary installs the only logger");
        log::set_max_level(log::LevelFilter::Info);
        logger
    });
    let thread = std::thread::current().id();
    let value = run();
    let mut records = logger.0.lock().unwrap();
    let (mine, others) = records.drain(..).partition(|(t, _, _)| *t == thread);
    *records = others;
    let lines = mine
        .into_iter()
        .map(|(_, level, line): (ThreadId, log::Level, String)| (level, line))
        .collect();
    (value, lines)
}

struct Fixture {
    dir: TempDir,
    input: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        Self::with_rows(source_rows())
    }

    fn with_rows(rows: Vec<SyntheticRow>) -> Self {
        Self::with_input(|path| write_rows(path, rows))
    }

    fn with_input(write: impl FnOnce(&Path)) -> Self {
        let dir = TempDir::new().unwrap();
        let input = dir.path().join("source.roar");
        write(&input);
        Self { dir, input }
    }

    fn output(&self) -> PathBuf {
        self.dir.path().join("combos.roar")
    }

    fn request(&self, combos: &[&str], run_id: &str, mode: WriteMode) -> MulticomboRequest {
        let path = self.dir.path().join(format!("{run_id}.jsonl"));
        std::fs::write(&path, combos.join("\n")).unwrap();
        MulticomboRequest {
            input: self.input.to_str().unwrap().to_owned(),
            combos: path.to_str().unwrap().to_owned(),
            output: self.output().to_str().unwrap().to_owned(),
            missing_policy: MissingPolicy::NullIfAmbiguous,
            orientation: OrientationPolicy::RemapSwapped,
            block_size: NonZeroUsize::new(5000).unwrap(),
            write_mode: mode,
            num_threads: 2,
            annotations: RunAnnotations {
                run_id: Some(RunId::parse(run_id).unwrap()),
                ..RunAnnotations::default()
            },
            explicit: BTreeSet::new(),
            threads_explicit: false,
            source: ParameterSource::Cli,
        }
    }

    fn sidecar(&self, run_id: &str) -> Value {
        let path = self
            .output()
            .join("metadata")
            .join(format!("multicombo_run__{run_id}.jsonl"));
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    fn manifest(&self) -> RecordBatch {
        read_single_batch(&self.output().join("_empiroar/multicombo_manifest.parquet"))
    }
}

fn read_single_batch(path: &Path) -> RecordBatch {
    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap())
        .unwrap()
        .build()
        .unwrap();
    let batches: Vec<RecordBatch> = reader.map(Result::unwrap).collect();
    arrow::compute::concat_batches(&batches[0].schema(), &batches).unwrap()
}

fn strings(batch: &RecordBatch, column: &str) -> Vec<Option<String>> {
    batch
        .column_by_name(column)
        .unwrap()
        .as_string::<i32>()
        .iter()
        .map(|value| value.map(str::to_owned))
        .collect()
}

/// Every row of a dataset, by id.
fn composite_rows(dataset: &Path) -> Vec<ETXRoaringGenotype> {
    let repo = ParquetGenotypeRepository::new(dataset).unwrap();
    let mut rows: Vec<_> = repo
        .stream_variants(0, None)
        .unwrap()
        .flat_map(|batch| batch.unwrap())
        .collect();
    rows.sort_by(|a, b| a.variant_id.cmp(&b.variant_id));
    rows
}

fn slots(rows: &[ETXRoaringGenotype]) -> Vec<Slots<'_>> {
    rows.iter()
        .map(|row| {
            (
                row.variant_id.as_str(),
                row.hets.to_vec(),
                row.encoded_homs.to_vec(),
                row.missings.to_vec(),
            )
        })
        .collect()
}

/// `(id, chrom, pos)` of every row in the dataset's part files.
fn placements(dataset: &Path) -> Vec<(String, String, u32)> {
    let repo = ParquetGenotypeRepository::new(dataset).unwrap();
    let mut rows = Vec::new();
    for mapping in &repo.metadata.file_mappings {
        let batch = read_single_batch(&dataset.join(&mapping.file_path));
        let ids = strings(&batch, "genetic_entity_id");
        let chroms = strings(&batch, "chrom");
        let positions = batch
            .column_by_name("pos")
            .unwrap()
            .as_primitive::<UInt32Type>();
        for i in 0..batch.num_rows() {
            rows.push((
                ids[i].clone().unwrap(),
                chroms[i].clone().unwrap(),
                positions.value(i),
            ));
        }
    }
    rows.sort();
    rows
}

#[test]
fn writes_single_and_cross_chromosome_combos_and_skips_an_absent_one() {
    let fixture = Fixture::new();
    let request = fixture.request(
        &[SINGLE, CROSS, SWAPPED, ABSENT],
        "r1",
        WriteMode::ErrorIfExists,
    );

    let tally = run_multicombo(&request).expect("three combos are written");
    assert_eq!(
        tally.to_string(),
        "multicombo: wrote 3 of 4 combos; skipped 1; remapped 1; dropped 0 conditions; \
         1 combos >10% null"
    );

    let output = fixture.output();
    let repo = ParquetGenotypeRepository::new(&output).unwrap();
    assert_eq!(
        repo.metadata.genetic_entity_type,
        GeneticEntityType::Composite
    );
    drop(repo);
    let rows = composite_rows(&output);
    let slots = slots(&rows);
    assert_eq!(
        slots,
        [
            // chr2 het and chr1 hom-ref; sample 7's missing chr1 call cannot
            // match because its chr2 term is false.
            ("combo:cross", vec![], vec![0, 5], vec![]),
            // Sample 7 is missing at the only variant: null.
            ("combo:single", vec![1, 2, 3], vec![], vec![7]),
            // Spec ALT is the stored REF, so a spec call of 2 is a stored 0.
            ("combo:swapped", vec![0, 1, 2, 3, 6, 7], vec![], vec![]),
        ]
    );
    for row in &rows {
        assert!(!row.hets.intersect(&row.encoded_homs) && !row.hets.intersect(&row.missings));
        assert!(!row.encoded_homs.intersect(&row.missings));
    }
    assert_eq!(
        placements(&output),
        [
            ("combo:cross".to_owned(), "1".to_owned(), 100),
            ("combo:single".to_owned(), "1".to_owned(), 100),
            ("combo:swapped".to_owned(), "1".to_owned(), 150),
        ],
        "rows sit on the anchor chromosome in the dataset's own spelling"
    );

    let manifest = fixture.manifest();
    assert_eq!(
        strings(&manifest, "name"),
        ["single", "cross", "swapped", "absent"].map(|n| Some(n.to_owned()))
    );
    assert_eq!(
        strings(&manifest, "skip_reason"),
        [None, None, None, Some("absent_variant".to_owned())]
    );
    assert_eq!(
        strings(&manifest, "partition"),
        ["1", "1", "1", "2"].map(|p| Some(p.to_owned())),
        "the manifest names the stored partition, not the canonical anchor"
    );

    let sidecar = fixture.sidecar("r1");
    assert_conforms(&validator(SCHEMA), "multicombo sidecar", &sidecar);
    assert_eq!(sidecar["status"], "ok");
    let summary = &sidecar["analysis_specific"]["summary"];
    assert_eq!(summary["n_skipped_absent"], 1);
    assert_eq!(
        summary["skipped_absent_names"],
        serde_json::json!(["absent"])
    );
    assert_eq!(summary["remapped_names"], serde_json::json!(["swapped"]));
}

#[test]
fn reserved_and_sidecar_directories_do_not_change_what_a_dataset_open_sees() {
    let fixture = Fixture::new();
    run_multicombo(&fixture.request(&[SINGLE, CROSS], "r1", WriteMode::ErrorIfExists)).unwrap();
    let output = fixture.output();
    assert!(output
        .join("_empiroar/multicombo_manifest.parquet")
        .is_file());
    assert!(output.join("metadata").is_dir());

    let repo = ParquetGenotypeRepository::new(&output).unwrap();
    assert_eq!(repo.metadata.total_entity_count, 2);
    assert!(repo
        .metadata
        .file_mappings
        .iter()
        .all(|mapping| mapping.file_path.starts_with("chrom=")));
    assert_eq!(repo.chrom_file_map.keys().collect::<Vec<_>>(), ["1"]);
    let streamed: usize = repo
        .stream_variants(0, None)
        .unwrap()
        .map(|batch| batch.unwrap().len())
        .sum();
    assert_eq!(streamed, 2);
}

#[test]
fn all_skipped_writes_the_manifest_and_no_dataset_then_fails() {
    let fixture = Fixture::new();
    let error = run_multicombo(&fixture.request(&[ABSENT], "r1", WriteMode::ErrorIfExists))
        .expect_err("no combo produced a row");

    let output = fixture.output();
    let manifest_path = output.join("_empiroar/multicombo_manifest.parquet");
    assert!(matches!(error, MulticomboError::AllSkipped { .. }));
    let message = error.to_string();
    assert!(
        message.contains(manifest_path.to_str().unwrap()),
        "{message}"
    );
    assert!(
        message.contains("absent variant(s) chr2:900:A:G"),
        "{message}"
    );
    assert!(manifest_path.is_file());
    assert_holds_no_dataset(&output);

    let sidecar = fixture.sidecar("r1");
    assert_conforms(&validator(SCHEMA), "all-skipped sidecar", &sidecar);
    assert_eq!(sidecar["status"], "failed");
    assert_eq!(sidecar["analysis_specific"]["summary"]["n_written"], 0);
}

fn assert_holds_no_dataset(output: &Path) {
    assert!(!output.join("metadata.json").exists());
    assert!(!std::fs::read_dir(output).unwrap().any(|entry| entry
        .unwrap()
        .file_name()
        .to_string_lossy()
        .starts_with("chrom=")));
}

#[test]
fn overwrite_with_every_combo_skipped_removes_the_earlier_dataset() {
    let fixture = Fixture::new();
    run_multicombo(&fixture.request(&[SINGLE, CROSS], "r1", WriteMode::ErrorIfExists)).unwrap();

    let message = run_multicombo(&fixture.request(&[ABSENT], "r2", WriteMode::Overwrite))
        .expect_err("no combo produced a row")
        .to_string();

    let output = fixture.output();
    assert!(message.contains("holds no dataset"), "{message}");
    assert_holds_no_dataset(&output);
    assert!(ParquetGenotypeRepository::new(&output).is_err());
    assert_eq!(
        strings(&fixture.manifest(), "name"),
        [Some("absent".to_owned())]
    );
    assert_eq!(fixture.sidecar("r1")["status"], "ok");
    assert_eq!(fixture.sidecar("r2")["status"], "failed");

    run_multicombo(&fixture.request(&[SINGLE], "r3", WriteMode::ErrorIfExists))
        .expect("a rerun after the all-skipped run proceeds");
}

#[test]
fn overwrite_replaces_the_manifest_and_the_default_mode_refuses() {
    let fixture = Fixture::new();
    run_multicombo(&fixture.request(&[SINGLE], "r1", WriteMode::ErrorIfExists)).unwrap();

    let refused = run_multicombo(&fixture.request(&[CROSS], "r2", WriteMode::ErrorIfExists))
        .expect_err("an existing dataset is refused");
    assert!(
        refused.to_string().contains("--write-mode overwrite"),
        "{refused}"
    );
    assert!(
        !fixture
            .output()
            .join("metadata/multicombo_run__r2.jsonl")
            .exists(),
        "the refusal comes before the run session"
    );

    run_multicombo(&fixture.request(&[CROSS, SWAPPED], "r3", WriteMode::Overwrite)).unwrap();
    let manifest = fixture.manifest();
    assert_eq!(
        strings(&manifest, "name"),
        [Some("cross".to_owned()), Some("swapped".to_owned())]
    );
    assert_eq!(
        strings(&manifest, "run_id"),
        [Some("r3".to_owned()), Some("r3".to_owned())],
        "the manifest names the run that wrote it"
    );
    let ids: Vec<String> = placements(&fixture.output())
        .into_iter()
        .map(|(id, _, _)| id)
        .collect();
    assert_eq!(ids, ["combo:cross", "combo:swapped"]);
    assert!(
        !fixture
            .output()
            .join("_empiroar/.multicombo_manifest.parquet.pending")
            .exists(),
        "a finished run leaves no staged manifest"
    );
}

#[test]
fn a_failed_publish_leaves_the_previous_manifest() {
    let fixture = Fixture::new();
    run_multicombo(&fixture.request(&[SINGLE], "r1", WriteMode::ErrorIfExists)).unwrap();
    let reserved = fixture.output().join("_empiroar");
    let manifest = reserved.join("multicombo_manifest.parquet");
    let previous = std::fs::read(&manifest).expect("the first manifest");
    // Read-only after the first run: staging needs to create a sibling, so
    // the failure lands before the dataset commit. The previous manifest
    // must survive byte for byte, and the previous rows must still be the
    // dataset a reader opens.
    let permissions = std::fs::metadata(&reserved).unwrap().permissions();
    let mut locked = permissions.clone();
    locked.set_readonly(true);
    std::fs::set_permissions(&reserved, locked).unwrap();

    let error = run_multicombo(&fixture.request(&[CROSS], "r2", WriteMode::Overwrite))
        .expect_err("the reserved directory rejects the staged manifest");
    assert!(
        error.to_string().contains("could not write the manifest"),
        "{error}"
    );
    let mut permissions = permissions;
    permissions.set_readonly(false);
    std::fs::set_permissions(&reserved, permissions).unwrap();
    assert_eq!(
        std::fs::read(&manifest).unwrap(),
        previous,
        "a failed stage leaves the previous manifest byte for byte"
    );
    assert_eq!(
        placements(&fixture.output())
            .into_iter()
            .map(|(id, _, _)| id)
            .collect::<Vec<_>>(),
        ["combo:single"],
        "a failed stage leaves the previous dataset"
    );
}

#[test]
fn exact_only_counts_a_swapped_row_as_absent() {
    let fixture = Fixture::new();
    let mut request = fixture.request(&[SWAPPED], "r1", WriteMode::ErrorIfExists);
    request.orientation = OrientationPolicy::ExactOnly;
    let message = run_multicombo(&request)
        .expect_err("the only combo is skipped")
        .to_string();
    assert!(message.contains("--no-allele-swap-remap"), "{message}");
    let manifest = fixture.manifest();
    let remap = manifest
        .column_by_name("allele_swap_remap")
        .unwrap()
        .as_boolean();
    assert!(!remap.value(0));
    assert_eq!(
        strings(&manifest, "missing_policy"),
        [Some("null-if-ambiguous".to_owned())]
    );
}

#[test]
fn invalid_requests_are_refused_before_any_output_exists() {
    let fixture = Fixture::new();
    let mut request = fixture.request(&[SINGLE], "r1", WriteMode::AppendSkipExisting);
    let message = run_multicombo(&request).unwrap_err().to_string();
    assert!(
        message.starts_with("experimental multicombo: --write-mode append-skip-existing"),
        "{message}"
    );

    request.write_mode = WriteMode::ErrorIfExists;
    std::fs::write(&request.combos, "{\"type\":\"multicombo\"}\n").unwrap();
    let message = run_multicombo(&request).unwrap_err().to_string();
    assert!(message.contains("combos line 1"), "{message}");
    assert!(message.contains(&request.combos), "{message}");
    assert!(!fixture.output().exists());
}

#[test]
fn values_are_one_per_slot_with_column_types_the_reader_expects() {
    let fixture = Fixture::new();
    run_multicombo(&fixture.request(&[SINGLE], "r1", WriteMode::ErrorIfExists)).unwrap();
    let manifest = fixture.manifest();
    let counts = |column: &str| {
        manifest
            .column_by_name(column)
            .unwrap()
            .as_primitive::<arrow::datatypes::UInt64Type>()
            .value(0)
    };
    assert_eq!(
        (
            counts("n_value_0"),
            counts("n_value_1"),
            counts("n_value_2"),
            counts("n_null")
        ),
        (4, 3, 0, 1)
    );
    let freq = manifest
        .column_by_name("cohort_carrier_freq")
        .unwrap()
        .as_primitive::<arrow::datatypes::Float64Type>();
    assert!(!freq.is_null(0));
    assert!((freq.value(0) - 3.0 / 7.0).abs() < 1e-12);
}

#[test]
fn the_canonical_partition_wins_and_an_ambiguous_one_is_refused() {
    let canonical = Fixture::with_rows(vec![
        row("chrX:100:A:G", "chrX", 100, &[1], &[], &[]),
        row("X:200:A:G", "X", 200, &[2], &[], &[]),
    ]);
    let on_x = r#"{"type":"multicombo","name":"on_x","default_value":0,"conditions":[{"output_value":1,"variant_calls":[{"variant":"X:200:A:G","call":1}]}]}"#;
    run_multicombo(&canonical.request(&[on_x], "r1", WriteMode::ErrorIfExists)).unwrap();
    assert_eq!(
        placements(&canonical.output()),
        [("combo:on_x".to_owned(), "chrX".to_owned(), 200)]
    );
    assert_eq!(
        strings(&canonical.manifest(), "partition"),
        [Some("chrX".to_owned())]
    );

    let ambiguous = Fixture::with_rows(vec![
        row("X:100:A:G", "X", 100, &[1], &[], &[]),
        row("23:200:A:G", "23", 200, &[2], &[], &[]),
    ]);
    let message = run_multicombo(&ambiguous.request(&[on_x], "r1", WriteMode::ErrorIfExists))
        .expect_err("X and 23 are both X, and neither partition is spelled chrX")
        .to_string();
    assert!(
        message.starts_with(
            "experimental multicombo: combo \"on_x\" anchors on chrX, but --input stores chrX \
             under 2 partitions (23, X)"
        ),
        "{message}"
    );
    assert!(
        message.contains("Store chrX under one partition name"),
        "{message}"
    );
    assert!(!ambiguous.output().join("_empiroar").exists());
}

#[test]
fn an_x_row_and_a_par_row_at_one_position_do_not_share_a_partition() {
    let fixture = Fixture::with_rows(vec![
        row("chrX:100:A:G", "chrX", 100, &[1], &[], &[]),
        row("chrXY:100:A:G", "chrXY", 100, &[2], &[], &[]),
    ]);
    let term = r#"{"type":"multicombo","name":"on_x","default_value":0,"conditions":[{"output_value":1,"variant_calls":[{"variant":"chrX:100:A:G","call":1}]}]}"#;
    run_multicombo(&fixture.request(&[term], "r1", WriteMode::ErrorIfExists))
        .expect("chrXY is a different partition, not a second spelling of chrX");
    assert_eq!(
        placements(&fixture.output()),
        [("combo:on_x".to_owned(), "chrX".to_owned(), 100)]
    );
}

#[test]
fn an_x_term_does_not_read_a_pseudoautosomal_partition() {
    let fixture = Fixture::with_rows(vec![row("chrXY:100:A:G", "chrXY", 100, &[1], &[], &[])]);
    let term = r#"{"type":"multicombo","name":"on_x","default_value":0,"conditions":[{"output_value":1,"variant_calls":[{"variant":"chrX:100:A:G","call":1}]}]}"#;
    let message = run_multicombo(&fixture.request(&[term], "r1", WriteMode::ErrorIfExists))
        .expect_err("chrXY is not a spelling of chrX")
        .to_string();
    assert!(
        message.contains("absent variant(s) chrX:100:A:G"),
        "{message}"
    );
    assert_holds_no_dataset(&fixture.output());
}

#[test]
fn a_clean_run_logs_only_an_info_summary() {
    let fixture = Fixture::new();
    let (tally, lines) = logged(|| {
        run_multicombo(&fixture.request(&[SINGLE, CROSS], "r1", WriteMode::ErrorIfExists))
    });
    tally.unwrap();
    assert_eq!(
        lines,
        [(
            log::Level::Info,
            "multicombo: wrote 2 of 2 combos; skipped 0; remapped 0; dropped 0 conditions; \
             1 combos >10% null"
                .to_owned()
        )]
    );
}

#[test]
fn one_warn_per_skipped_or_remapped_combo_then_a_warn_summary() {
    let fixture = Fixture::with_rows(log_rows());
    let request = fixture.request(
        &[SINGLE, SWAPPED, ABSENT, PALINDROME, SHADOW_X],
        "r1",
        WriteMode::ErrorIfExists,
    );
    let (tally, lines) = logged(|| run_multicombo(&request));
    tally.unwrap();
    let manifest = fixture
        .output()
        .join("_empiroar/multicombo_manifest.parquet");
    let expected = [
        "multicombo: combo \"shadow_x\": condition 2 can never match because condition 1 always \
         matches first; it was dropped"
            .to_owned(),
        "multicombo: combo \"shadow_x\" reads chrX calls as diploid; there is no hemizygous \
         handling"
            .to_owned(),
        "multicombo: combo \"swapped\": 1 variant(s) are stored with REF and ALT swapped, so \
         their calls were mirrored (chr1:150:C:T as 1:150:T:C); pass --no-allele-swap-remap to \
         treat them as absent instead"
            .to_owned(),
        "multicombo: combo \"absent\" skipped: absent variant(s) chr2:900:A:G; it has no output \
         row"
        .to_owned(),
        "multicombo: combo \"palindrome\": 1 variant(s) are stored with REF and ALT swapped, so \
         their calls were mirrored (chr1:300:A:T as 1:300:T:A) (1 of them A/T or C/G, where a \
         swap cannot be told from a strand flip); pass --no-allele-swap-remap to treat them as \
         absent instead"
            .to_owned(),
        format!(
            "multicombo: wrote 4 of 5 combos; skipped 1; remapped 2; dropped 1 conditions; \
             1 combos >10% null; see {}",
            manifest.display()
        ),
    ];
    assert_eq!(
        lines,
        expected.map(|line| (log::Level::Warn, line)),
        "spec warnings, then one per skipped or remapped combo, then the summary"
    );
}

#[test]
fn spec_warnings_come_before_the_dataset_is_opened() {
    let fixture = Fixture::new();
    let mut request = fixture.request(&[SHADOW_X], "r1", WriteMode::ErrorIfExists);
    request.input = fixture
        .dir
        .path()
        .join("missing.roar")
        .display()
        .to_string();
    let (result, lines) = logged(|| run_multicombo(&request));
    let message = result.expect_err("--input does not exist").to_string();
    assert!(message.contains("cannot open --input"), "{message}");
    let warned: Vec<&str> = lines
        .iter()
        .filter(|(level, _)| *level == log::Level::Warn)
        .map(|(_, line)| line.as_str())
        .collect();
    assert_eq!(warned.len(), 2, "{warned:?}");
    assert!(warned[0].contains("condition 2 can never match"));
    assert!(warned[1].contains("reads chrX calls as diploid"));
}

/// How the source stores the ALT-coded truth of [`source_rows`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tier {
    /// Minor-allele encoded: a flipped row stores REF homs with `encoded_allele_flip`.
    A,
    /// Reference aligned: a swapped row stores REF homs with `encoded_allele_is_alt = false`.
    B,
    /// Direct ALT coding.
    C,
}

/// `(id, hets, encoded_homs, missings, stored flipped)` in ALT coding.
type Truth<'a> = (&'a str, &'a [u32], &'a [u32], &'a [u32], bool);

/// `1:100:A:G` and `1:150:T:C` are stored flipped in Tiers A and B, so a
/// reader that skipped the orientation decode would see REF homs as ALT homs.
fn write_tier(path: &Path, tier: Tier) {
    let truth: [Truth; 3] = [
        ("1:100:A:G", &[1, 2], &[3], &[7], true),
        ("1:150:T:C", &[4], &[5], &[], true),
        ("2:500:G:A", &[0, 5], &[], &[], false),
    ];
    let (coding, flipped) = match tier {
        Tier::A => (
            DatasetCodingMetadata::new(false, true, None),
            VariantOrientation::from_parquet_columns(true, true),
        ),
        Tier::B => (
            DatasetCodingMetadata::new(true, false, None),
            VariantOrientation::from_parquet_columns(false, false),
        ),
        Tier::C => (
            DatasetCodingMetadata::TIER_C,
            VariantOrientation::ALT_ENCODED,
        ),
    };
    let rows: Vec<ETXRoaringGenotype> = truth
        .iter()
        .map(|&(id, hets, homs, missings, flip)| {
            let (hets, homs, missings) = (Bitmap::of(hets), Bitmap::of(homs), Bitmap::of(missings));
            if flip && tier != Tier::C {
                let mut ref_homs = Bitmap::from_range(0..N_SAMPLES);
                ref_homs.andnot_inplace(&hets);
                ref_homs.andnot_inplace(&homs);
                ref_homs.andnot_inplace(&missings);
                ETXRoaringGenotype::from_bitmaps(id.to_owned(), hets, ref_homs, missings, flipped)
            } else {
                let direct = VariantOrientation::ALT_ENCODED;
                ETXRoaringGenotype::from_bitmaps(id.to_owned(), hets, homs, missings, direct)
            }
        })
        .collect();
    ParquetGenotypeRepository::build_dataset(
        &rows,
        (0..N_SAMPLES).map(|i| format!("s{i}")).collect(),
    )
    .output_path(path.to_str().unwrap())
    .description("multicombo tier fixture")
    .coding(coding)
    .build()
    .unwrap();
}

/// A call-0 term (`cross`), a `[1, 2]` term (`single`) and a swapped term
/// (`swapped`), read from flipped storage, give the Tier C twin's values.
#[test]
fn tier_a_and_tier_b_sources_give_the_tier_c_values() {
    let combos = [SINGLE, CROSS, SWAPPED];
    let run = |tier| {
        let fixture = Fixture::with_input(|path| write_tier(path, tier));
        run_multicombo(&fixture.request(&combos, "r1", WriteMode::ErrorIfExists)).unwrap();
        let rows = composite_rows(&fixture.output());
        let manifest = fixture.manifest();
        (fixture, rows, manifest)
    };
    let (_c, tier_c, _) = run(Tier::C);
    assert_eq!(
        slots(&tier_c),
        [
            ("combo:cross", vec![], vec![0, 5], vec![]),
            ("combo:single", vec![1, 2, 3], vec![], vec![7]),
            ("combo:swapped", vec![0, 1, 2, 3, 6, 7], vec![], vec![]),
        ]
    );
    for tier in [Tier::A, Tier::B] {
        let (_fixture, rows, manifest) = run(tier);
        assert_eq!(slots(&rows), slots(&tier_c), "{tier:?}");
        let terms = manifest.column_by_name("terms").unwrap().as_list::<i32>();
        let swapped = terms.value(2);
        let matched = swapped.as_struct().column_by_name("term_match").unwrap();
        assert_eq!(matched.as_string::<i32>().value(0), "swapped", "{tier:?}");
    }
}

#[test]
fn an_output_that_is_the_input_is_refused_and_the_source_survives() {
    let fixture = Fixture::new();
    let input = fixture.input.to_str().unwrap().to_owned();
    for output in [input.clone(), format!("{input}/")] {
        let mut request = fixture.request(&[ABSENT], "r1", WriteMode::Overwrite);
        request.output = output.clone();
        let message = run_multicombo(&request)
            .expect_err("--output is the --input dataset")
            .to_string();
        assert!(
            message.starts_with(&format!(
                "experimental multicombo: --output '{output}' is the --input dataset"
            )),
            "{message}"
        );
        assert_eq!(
            placements(&fixture.input).len(),
            3,
            "the source dataset is intact"
        );
        assert!(!fixture.input.join("_empiroar").exists());
        assert!(!fixture.input.join("metadata").exists());
    }
}

/// `chr1:400:A:G`, stored only swapped at the split site of [`split_site_rows`].
const SPLIT: &str = r#"{"type":"multicombo","name":"split","default_value":0,"conditions":[{"output_value":1,"variant_calls":[{"variant":"chr1:400:A:G","call":1}]}]}"#;

fn split_site_rows() -> Vec<SyntheticRow> {
    let mut rows = source_rows();
    rows.push(row("1:400:G:A", "1", 400, &[0], &[1], &[]));
    rows.push(row("1:400:G:T", "1", 400, &[2], &[], &[]));
    rows
}

/// A triallelic site split into `1:400:G:A` and `1:400:G:T`, so the spec's
/// `chr1:400:A:G` is stored only swapped beside another ALT.
#[test]
fn a_swap_at_a_split_multiallelic_site_is_skipped_not_remapped() {
    let fixture = Fixture::with_rows(split_site_rows());
    let split = SPLIT;
    let exact = r#"{"type":"multicombo","name":"exact","default_value":0,"conditions":[{"output_value":1,"variant_calls":[{"variant":"chr1:400:G:T","call":1}]}]}"#;
    let request = fixture.request(&[split, exact], "r1", WriteMode::ErrorIfExists);
    let (tally, lines) = logged(|| run_multicombo(&request));
    assert_eq!(
        tally.unwrap().to_string(),
        "multicombo: wrote 1 of 2 combos; skipped 1; remapped 0; dropped 0 conditions; \
         0 combos >10% null"
    );
    let summary = &fixture.sidecar("r1")["analysis_specific"]["summary"];
    assert_eq!(
        (
            &summary["n_skipped_absent"],
            &summary["n_skipped_multiallelic_swap"]
        ),
        (&serde_json::json!(0), &serde_json::json!(1))
    );
    let warning = &lines[0];
    assert_eq!(warning.0, log::Level::Warn);
    assert_eq!(
        warning.1,
        "multicombo: combo \"split\" skipped: REF/ALT swap at a multiallelic site, where \
         mirrored calls would be wrong: chr1:400:A:G is stored as 1:400:G:A beside 1:400:G:T, a \
         split multiallelic site, so its G count cannot be read from one stored row: carriers of \
         the other ALTs are in the other rows. Express the term over the site's stored rows, for \
         example G count 2 as 1:400:G:A call 0 AND 1:400:G:T call 0, with the matching \
         conditions for 1 and 0; it has no output row"
    );

    let manifest = fixture.manifest();
    assert_eq!(
        strings(&manifest, "skip_reason"),
        [Some("multiallelic_swap".to_owned()), None]
    );
    let terms = manifest.column_by_name("terms").unwrap().as_list::<i32>();
    let split_terms = terms.value(0);
    let split_terms = split_terms.as_struct();
    let field = |name: &str| {
        split_terms
            .column_by_name(name)
            .unwrap()
            .as_string::<i32>()
            .value(0)
            .to_owned()
    };
    assert_eq!(field("term_match"), "multiallelic_swap");
    assert_eq!(field("dataset_id"), "1:400:G:A");
    let ids: Vec<String> = placements(&fixture.output())
        .into_iter()
        .map(|(id, _, _)| id)
        .collect();
    assert_eq!(ids, ["combo:exact"], "an exact split row is used as stored");

    let alone = fixture.request(&[split], "r2", WriteMode::Overwrite);
    let message = run_multicombo(&alone)
        .expect_err("the other ALT is found without any combo reading it")
        .to_string();
    assert!(message.contains("beside 1:400:G:T"), "{message}");
}

/// Without remapping, a swapped row is never read, so the split site is not
/// examined: the term is absent, as any swapped row is under the flag.
#[test]
fn exact_only_counts_a_swap_at_a_split_site_as_absent() {
    let fixture = Fixture::with_rows(split_site_rows());
    let mut request = fixture.request(&[SPLIT], "r1", WriteMode::ErrorIfExists);
    request.orientation = OrientationPolicy::ExactOnly;
    run_multicombo(&request).expect_err("the only combo is skipped");

    let manifest = fixture.manifest();
    assert_eq!(
        strings(&manifest, "skip_reason"),
        [Some("absent_variant".to_owned())]
    );
    let terms = manifest.column_by_name("terms").unwrap().as_list::<i32>();
    let split_terms = terms.value(0);
    let term_match = split_terms
        .as_struct()
        .column_by_name("term_match")
        .unwrap()
        .as_string::<i32>()
        .value(0)
        .to_owned();
    assert_eq!(term_match, "absent");
    let summary = &fixture.sidecar("r1")["analysis_specific"]["summary"];
    assert_eq!(summary["n_skipped_absent"], 1);
    assert_eq!(summary["n_skipped_multiallelic_swap"], 0);
}
