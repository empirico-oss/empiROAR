//! Pins `gwas_physical_schema()` to `tests/golden/gwas_physical_schema.json`.
//!
//! The end-to-end meta oracle (`tests/meta_reference_oracle/run_oracle.py`)
//! writes synthetic GWAS files for replay with a pyarrow transcription of this
//! schema and compares that transcription to the golden file before writing.
//! A schema change therefore fails here until the golden file is regenerated,
//! and the Python side then fails until its transcription follows.
//!
//! Regenerate with
//! `EMPIROAR_UPDATE_SCHEMA_GOLDEN=1 cargo test -p empiroar-gwas --lib meta::replay_schema_golden_tests`.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::results_repo::gwas_physical_schema;

const UPDATE_ENV: &str = "EMPIROAR_UPDATE_SCHEMA_GOLDEN";

fn golden_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/gwas_physical_schema.json")
}

fn rendered() -> String {
    let fields: Vec<Value> = gwas_physical_schema()
        .fields()
        .iter()
        .map(|f| {
            json!({
                "name": f.name(),
                "type": f.data_type().to_string(),
                "nullable": f.is_nullable(),
            })
        })
        .collect();
    let doc = json!({
        "source": "empiroar_gwas::results_repo::gwas_physical_schema()",
        "regenerate": format!(
            "{UPDATE_ENV}=1 cargo test -p empiroar-gwas --lib meta::replay_schema_golden_tests"
        ),
        "fields": fields,
    });
    serde_json::to_string_pretty(&doc).expect("schema renders as JSON") + "\n"
}

#[test]
fn gwas_physical_schema_matches_the_golden_file() {
    let path = golden_path();
    let current = rendered();
    if std::env::var_os(UPDATE_ENV).is_some() {
        std::fs::write(&path, &current)
            .unwrap_or_else(|e| panic!("cannot write {}: {e}", path.display()));
        return;
    }
    let golden = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("schema golden file missing at {}: {e}", path.display()));
    assert!(
        golden == current,
        "gwas_physical_schema() no longer matches {}. Regenerate it with \
         `{UPDATE_ENV}=1 cargo test -p empiroar-gwas --lib meta::replay_schema_golden_tests`, \
         then update PHYSICAL_SCHEMA in tests/meta_reference_oracle/meta_oracle/gwas_tree.py.\n\
         current:\n{current}",
        path.display()
    );
}
