//! Run-metadata lifecycle of `run_simple_wgr_loco_generation`: the run id is
//! fixed before any input is opened and the sidecar follows `--write-mode`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use empiroar_runtime::run_metadata::RunId;
use empiroar_storage::WriteMode;
use empiroar_wgr::run::run_simple_wgr_loco_generation;
use empiroar_wgr::{GramStrategy, SimpleWgrConfig, WgrPhenotypeRunStatus};
use serde_json::Value;

use crate::multi_cohort_equality_test::{genotypes, sample_ids, Panel};

const RUN_ID: &str = "wgr-lifecycle-1";

struct Fixture {
    panel: Panel,
    _tmp: tempfile::TempDir,
}

impl Fixture {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let ids = sample_ids();
        let panel = Panel::write(tmp.path().join("panel"), &ids, &genotypes(&ids));
        Self { panel, _tmp: tmp }
    }

    fn config(&self, write_mode: WriteMode, description: &str) -> SimpleWgrConfig {
        let mut config = self.panel.config("run");
        config.write_mode = write_mode;
        config.annotations.run_id = Some(RunId::parse(RUN_ID).unwrap());
        config.annotations.description = Some(description.to_string());
        config
    }

    fn output(&self) -> PathBuf {
        self.panel.output("run")
    }

    fn sidecar_path(&self) -> PathBuf {
        self.output()
            .join("metadata")
            .join(format!("wgr_run__{RUN_ID}.jsonl"))
    }

    fn sidecar(&self) -> Value {
        serde_json::from_slice(&fs::read(self.sidecar_path()).unwrap()).unwrap()
    }

    /// Every file under the output root outside `metadata/`.
    fn result_files(&self) -> BTreeMap<PathBuf, Vec<u8>> {
        let mut files = BTreeMap::new();
        collect_files(&self.output(), &mut files);
        files.retain(|path, _| !path.starts_with(self.output().join("metadata")));
        files
    }
}

fn collect_files(dir: &Path, files: &mut BTreeMap<PathBuf, Vec<u8>>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect_files(&path, files);
        } else {
            files.insert(path.clone(), fs::read(&path).unwrap());
        }
    }
}

fn timestamp(value: &Value) -> DateTime<Utc> {
    DateTime::parse_from_rfc3339(value.as_str().unwrap())
        .unwrap()
        .with_timezone(&Utc)
}

#[test]
fn error_if_exists_rerun_fails_before_offsets_change() {
    let fixture = Fixture::new();
    run_simple_wgr_loco_generation(fixture.config(WriteMode::ErrorIfExists, "first")).unwrap();
    let results = fixture.result_files();
    assert!(
        !results.is_empty(),
        "the first run writes offset partitions"
    );
    let sidecar = fs::read(fixture.sidecar_path()).unwrap();

    let err = run_simple_wgr_loco_generation(fixture.config(WriteMode::ErrorIfExists, "second"))
        .expect_err("a finished run id must be refused under error-if-exists");

    assert!(
        err.to_string().contains("run metadata already exists"),
        "{err}"
    );
    assert_eq!(fixture.result_files(), results);
    assert_eq!(fs::read(fixture.sidecar_path()).unwrap(), sidecar);
}

#[test]
fn independent_sidecar_records_start_and_effective_settings() {
    let fixture = Fixture::new();
    let mut config = fixture.config(WriteMode::ErrorIfExists, "timed");
    config.gram_strategy = GramStrategy::Independent;
    let before = Utc::now();
    run_simple_wgr_loco_generation(config).unwrap();
    let after = Utc::now();

    let doc = fixture.sidecar();
    let created_at = timestamp(&doc["created_at"]);
    assert!(before <= created_at && created_at <= after, "{created_at}");
    assert!(
        created_at - before < after - created_at,
        "created_at {created_at} must sit at the start of [{before}, {after}]"
    );
    assert_eq!(doc["status"], "ok");
    assert_eq!(doc["run_id"], RUN_ID);
    assert_eq!(doc["description"], "timed");
    // The fixture omits --covariates. The sidecar records the columns used.
    assert_eq!(
        doc["analysis_specific"]["parameters"]["covariate_list"],
        serde_json::json!(["PC1", "PC2"])
    );
    let resolved = doc["parameter_resolution"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["name"] == "covariate_list")
        .expect("covariate_list entry");
    assert_eq!(resolved["value"], serde_json::json!(["PC1", "PC2"]));
    assert_eq!(resolved["origin"], "default");
    assert!(doc["duration_seconds"].as_f64().unwrap() > 0.0);
    assert_eq!(
        doc["analysis_specific"]["sample_set_ids"],
        serde_json::json!(["all_samples"])
    );

    // Independent runs must omit SharedCorrected-only keys, not write nulls.
    let analysis = &doc["analysis_specific"];
    assert_eq!(analysis["parameters"]["gram_strategy"], "Independent");
    for field in [
        "shared_preprocess_time_seconds",
        "shared_gram_time_seconds",
        "level0_dimensions",
    ] {
        assert!(analysis.get(field).is_none(), "unexpected {field}");
    }
    let status = &analysis["sample_sets"][0]["phenotype_results"][0]["status"];
    assert_eq!(status, "ok");
    assert_eq!(
        serde_json::from_value::<WgrPhenotypeRunStatus>(status.clone()).unwrap(),
        WgrPhenotypeRunStatus::Ok
    );
}

#[test]
fn overwrite_rerun_replaces_offsets_and_sidecar() {
    let fixture = Fixture::new();
    run_simple_wgr_loco_generation(fixture.config(WriteMode::ErrorIfExists, "first")).unwrap();
    let first = fixture.sidecar();

    run_simple_wgr_loco_generation(fixture.config(WriteMode::Overwrite, "second")).unwrap();

    let second = fixture.sidecar();
    assert_eq!(second["status"], "ok");
    assert_eq!(second["description"], "second");
    assert!(timestamp(&second["created_at"]) > timestamp(&first["created_at"]));
    let rel_paths = |doc: &Value| {
        doc["analysis_specific"]["sample_sets"][0]["phenotype_results"][0]["offsets_rel_paths"]
            .clone()
    };
    let on_disk = |doc: &Value| -> Vec<bool> {
        rel_paths(doc)
            .as_object()
            .unwrap()
            .values()
            .map(|p| fixture.output().join(p.as_str().unwrap()).is_file())
            .collect()
    };
    assert!(on_disk(&second).iter().all(|&exists| exists));
    assert!(
        on_disk(&first).iter().all(|&exists| !exists),
        "overwrite must replace the first run's offset files"
    );
}
