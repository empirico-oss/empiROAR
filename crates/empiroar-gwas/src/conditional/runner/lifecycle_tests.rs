use super::{run_gwas_conditional, ConditionalGwasConfig, ConditionalRegionSpec};
use crate::conditional::run_metadata::GWAS_CONDITIONAL_RUN;
use crate::test_support::minimal_gwas_config;
use arrow::array::{Float64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::PhenotypePlan;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_identity::variant_utils::RegionalInterval;
use empiroar_runtime::run_metadata::{read_run_metadata, RunId};
use empiroar_storage::{LocalStorageBackend, WriteMode};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const RUN_ID: &str = "cond-1";
const N_SAMPLES: u32 = 60;

struct Fixture {
    dir: tempfile::TempDir,
}

impl Fixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let sample_ids: Vec<String> = (0..N_SAMPLES).map(|i| format!("S{i}")).collect();
        let genotypes = vec![
            genotype("chr1:100:A:G", |i| i % 3),
            genotype("chr1:200:C:T", |i| (i / 7) % 3),
            genotype("chr1:300:G:A", |i| (i / 3) % 2),
        ];
        ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids.clone())
            .output_path(dir.path().join("geno.roar").to_str().unwrap())
            .description("conditional lifecycle")
            .rows_per_batch(10)
            .batches_per_file(1)
            .build()
            .unwrap();
        write_phenotypes(&dir.path().join("pheno.parquet"), &sample_ids);
        Self { dir }
    }

    fn output(&self) -> PathBuf {
        self.dir.path().join("out")
    }

    fn config(&self, write_mode: WriteMode, description: &str) -> ConditionalGwasConfig {
        let output = self.output().to_str().unwrap().to_string();
        let mut base = minimal_gwas_config(&output);
        base.genetic_data_path = self.dir.path().join("geno.roar").to_str().unwrap().into();
        base.phenotype_data_path = self
            .dir
            .path()
            .join("pheno.parquet")
            .to_str()
            .unwrap()
            .into();
        base.phenotype_plan = PhenotypePlan::from_requested(Some(vec!["pheno".to_string()]));
        base.trait_type = Some("quantitative".to_string());
        base.write_mode = write_mode;
        base.annotations.run_id = Some(RunId::parse(RUN_ID).unwrap());
        base.annotations.description = Some(description.to_string());
        ConditionalGwasConfig {
            base,
            regions: vec![ConditionalRegionSpec::Interval(RegionalInterval {
                chromosome: "chr1".to_string(),
                start_pos: 1,
                end_pos: 1_000,
            })],
            p_stop_threshold: 5e-8,
            max_rounds: 1,
            emit_per_round: false,
            emit_per_round_parquet: false,
            label_ld: false,
            output_dir: output,
            region_label: Some("locus".to_string()),
            variants_of_interest: Vec::new(),
        }
    }

    fn sidecar(&self) -> serde_json::Value {
        read_run_metadata(
            &LocalStorageBackend::new(),
            self.output().to_str().unwrap(),
            GWAS_CONDITIONAL_RUN,
            RUN_ID,
        )
        .unwrap()
    }

    fn sidecar_path(&self) -> PathBuf {
        self.output()
            .join("metadata")
            .join(GWAS_CONDITIONAL_RUN.file_name(RUN_ID))
    }

    /// Every file the run wrote outside `metadata/`, keyed by path.
    fn result_files(&self) -> BTreeMap<PathBuf, Vec<u8>> {
        let mut files = BTreeMap::new();
        collect_files(&self.output(), &mut files);
        files.retain(|path, _| !path.starts_with(self.output().join("metadata")));
        files
    }
}

fn genotype(id: &str, dosage: impl Fn(u32) -> u32) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(id.to_string());
    for i in 0..N_SAMPLES {
        match dosage(i) {
            1 => g.hets.add(i),
            2 => g.encoded_homs.add(i),
            _ => {}
        }
    }
    g
}

fn write_phenotypes(path: &Path, sample_ids: &[String]) {
    let values: Vec<f64> = (0..N_SAMPLES)
        .map(|i| f64::from(i % 3) + 0.1 * f64::from((i * 7) % 5))
        .collect();
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            crate::run::defaults::GWAS_SAMPLE_ID_COLUMN,
            DataType::Utf8,
            false,
        ),
        Field::new("pheno", DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(sample_ids.to_vec())),
            Arc::new(Float64Array::from(values)),
        ],
    )
    .unwrap();
    let file = std::fs::File::create(path).unwrap();
    let mut writer = parquet::arrow::ArrowWriter::try_new(file, schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn collect_files(dir: &Path, files: &mut BTreeMap<PathBuf, Vec<u8>>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect_files(&path, files);
        } else {
            files.insert(path.clone(), std::fs::read(&path).unwrap());
        }
    }
}

#[test]
fn error_if_exists_rerun_fails_before_result_files_change() {
    let fixture = Fixture::new();
    run_gwas_conditional(fixture.config(WriteMode::ErrorIfExists, "first")).unwrap();
    let results = fixture.result_files();
    assert!(!results.is_empty(), "the first run writes region files");
    let sidecar = std::fs::read(fixture.sidecar_path()).unwrap();

    let err = run_gwas_conditional(fixture.config(WriteMode::ErrorIfExists, "second"))
        .expect_err("a finished run id must be refused under error-if-exists");

    assert!(err.to_string().contains("already exists"), "{err}");
    assert_eq!(fixture.result_files(), results);
    assert_eq!(std::fs::read(fixture.sidecar_path()).unwrap(), sidecar);
}

#[test]
fn overwrite_rerun_replaces_result_files_and_sidecar() {
    let fixture = Fixture::new();
    run_gwas_conditional(fixture.config(WriteMode::ErrorIfExists, "first")).unwrap();
    let results = fixture.result_files();
    for path in results.keys() {
        std::fs::write(path, b"stale").unwrap();
    }
    let first_created_at = fixture.sidecar()["created_at"].clone();
    std::thread::sleep(std::time::Duration::from_millis(1_100));

    run_gwas_conditional(fixture.config(WriteMode::Overwrite, "second")).unwrap();

    assert_eq!(fixture.result_files(), results);
    let doc = fixture.sidecar();
    assert_eq!(doc["status"], "ok");
    assert_eq!(doc["description"], "second");
    assert_ne!(doc["created_at"], first_created_at);
    assert_eq!(doc["analysis_specific"]["summary"]["n_regions"], 1);
}

#[test]
fn failure_after_id_assignment_writes_failed_sidecar_without_a_gwas_envelope() {
    let fixture = Fixture::new();
    let mut config = fixture.config(WriteMode::ErrorIfExists, "missing dataset");
    config.base.genetic_data_path = fixture
        .dir
        .path()
        .join("absent.roar")
        .to_str()
        .unwrap()
        .into();
    config.base.annotations.tags = vec!["cohort".to_string()];

    run_gwas_conditional(config).expect_err("a missing genotype dataset must fail the run");

    let doc = fixture.sidecar();
    assert_eq!(doc["analysis_type"], "gwas-conditional");
    assert_eq!(doc["status"], "failed");
    assert_eq!(doc["run_id"], RUN_ID);
    assert_eq!(doc["description"], "missing dataset");
    assert_eq!(doc["tags"], serde_json::json!(["cohort"]));
    assert!(doc["analysis_specific"].get("summary").is_none());
    let meta = fixture.output().join("metadata");
    assert!(!meta.join(format!("gwas_run__{RUN_ID}.jsonl")).exists());
    assert!(
        !meta.join(format!("gwas_run__{RUN_ID}-r0.jsonl")).exists(),
        "in-memory inner rounds must not write a GWAS sidecar"
    );
}

#[test]
fn retry_after_a_failed_run_replaces_the_failed_sidecar_under_error_if_exists() {
    let fixture = Fixture::new();
    let mut failing = fixture.config(WriteMode::ErrorIfExists, "failed");
    failing.base.genetic_data_path = fixture
        .dir
        .path()
        .join("absent.roar")
        .to_str()
        .unwrap()
        .into();
    run_gwas_conditional(failing).unwrap_err();
    assert_eq!(fixture.sidecar()["status"], "failed");

    run_gwas_conditional(fixture.config(WriteMode::ErrorIfExists, "retry")).unwrap();

    let doc = fixture.sidecar();
    assert_eq!(doc["status"], "ok");
    assert_eq!(doc["description"], "retry");
}

#[test]
fn unreadable_existing_sidecar_is_refused_as_live_under_error_if_exists() {
    let fixture = Fixture::new();
    std::fs::create_dir_all(fixture.output().join("metadata")).unwrap();
    std::fs::write(fixture.sidecar_path(), b"not json").unwrap();

    let err = run_gwas_conditional(fixture.config(WriteMode::ErrorIfExists, "blocked"))
        .expect_err("an unclassifiable sidecar is not a failed run");

    assert!(err.to_string().contains("already exists"), "{err}");
    assert!(fixture.result_files().is_empty());
    assert_eq!(std::fs::read(fixture.sidecar_path()).unwrap(), b"not json");
}

#[test]
fn append_skip_existing_is_refused_before_the_sidecar_or_any_input() {
    let fixture = Fixture::new();
    let mut config = fixture.config(WriteMode::AppendSkipExisting, "skip");
    let absent = fixture.dir.path().join("absent");
    config.base.genetic_data_path = absent.join("geno.roar").to_str().unwrap().into();
    config.base.phenotype_data_path = absent.join("pheno.parquet").to_str().unwrap().into();

    let err = run_gwas_conditional(config).expect_err("a conditional run has no unit to skip");

    assert_eq!(
        err.to_string(),
        "gwas-conditional: --write-mode append-skip-existing is not supported for a \
         conditional region run; supported: error-if-exists, overwrite"
    );
    assert!(
        !fixture.output().exists(),
        "a refused run writes no sidecar and no result"
    );
}

#[test]
fn per_round_tsvs_of_two_run_ids_both_survive_at_the_output_root() {
    let fixture = Fixture::new();
    for run_id in ["cond-a", "cond-b"] {
        let mut config = fixture.config(WriteMode::ErrorIfExists, run_id);
        config.emit_per_round = true;
        config.base.annotations.run_id = Some(RunId::parse(run_id).unwrap());
        run_gwas_conditional(config).unwrap();
    }

    let mut tsvs: Vec<String> = std::fs::read_dir(fixture.output())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with("per_round_") && name.ends_with(".tsv"))
        .collect();
    tsvs.sort();
    assert_eq!(
        tsvs,
        [
            "per_round_pheno_chr1_1_cond-a_round0.tsv",
            "per_round_pheno_chr1_1_cond-b_round0.tsv",
        ]
    );
}
