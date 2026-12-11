//! Inline meta publishes leaves named after its own session id.
//!
//! The inline plan retains the meta session's run id separately from the
//! fresh GWAS staging UUID: the staging UUID keys the local scratch tree
//! while the session id names the published `<id>-part-001.parquet` leaf.
//! These tests pin that identity split through the real
//! [`super::execute_gwas_analysis`] path.

use std::path::Path;

use empiroar_runtime::run_metadata::RunId;
use empiroar_storage::WriteMode;

use super::execute_gwas_analysis;
use crate::test_support::case_count_gate_fixture;

/// Build the shared inline-meta GWAS config: both cohorts, the `common`
/// binary phenotype, one chromosome, inline meta into `meta_dir`.
fn inline_config(dir: &Path, meta_dir: &Path, run_id: &str) -> crate::run::GwasConfig {
    let mut config = case_count_gate_fixture(dir);
    config.phenotype_plan =
        empiroar_core::PhenotypePlan::from_requested(Some(vec!["common".to_string()]));
    config.meta_output_dir = Some(meta_dir.display().to_string());
    config.meta_method = crate::meta::IVW_FE_METHOD_DESCRIPTOR.method_id.to_string();
    config.meta_min_cohorts = 2;
    // The 40-sample cohorts cannot pass the production MAC default; the
    // claim here is naming, not admission.
    config.meta_cohort_admission = crate::meta::CohortAdmission::OFF;
    config.meta_min_cohort_mcc = 0;
    // `error-if-exists` into a fresh meta dir is the plain publish path;
    // the occupied-partition refusals are covered in `run.rs`.
    config.write_mode = WriteMode::ErrorIfExists;
    config.annotations.run_id = Some(RunId::parse(run_id).unwrap());
    config
}

/// Every `.parquet` leaf under `root`, as paths relative to it, sorted.
fn leaves(root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|ext| ext == "parquet") {
                out.push(
                    path.strip_prefix(root)
                        .unwrap()
                        .to_string_lossy()
                        .into_owned(),
                );
            }
        }
    }
    out.sort();
    out
}

fn sidecar_json(meta_dir: &Path, run_id: &str) -> serde_json::Value {
    let path = meta_dir
        .join("metadata")
        .join(format!("meta_ivw_fe__{run_id}.jsonl"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_slice(&bytes).unwrap()
}

/// The meta session's own id — read back from its sidecar — names every
/// published meta leaf, while GWAS leaves carry the GWAS session's run id.
#[test]
fn inline_meta_publishes_leaves_named_after_its_own_session() {
    let dir = tempfile::tempdir().unwrap();
    let meta_dir = dir.path().join("meta");
    let run_id = "inline-named";
    let config = inline_config(dir.path(), &meta_dir, run_id);
    execute_gwas_analysis(config.clone()).expect("inline meta run");

    let sidecar = sidecar_json(&meta_dir, run_id);
    assert_eq!(sidecar["run_id"], run_id);
    assert_eq!(sidecar["status"], "ok");

    assert_eq!(
        leaves(&meta_dir),
        vec![format!(
            "phenotype_id=common/chrom=chr1/{run_id}-part-001.parquet"
        )],
        "the meta leaf carries the meta session's own id"
    );

    let gwas_leaves = leaves(Path::new(&config.output_path));
    assert!(
        !gwas_leaves.is_empty()
            && gwas_leaves
                .iter()
                .all(|leaf| leaf.ends_with(&format!("/{run_id}-part-001.parquet"))),
        "the GWAS output carries its session run id: {gwas_leaves:?}"
    );
}

#[test]
fn inline_meta_accepts_one_sample_set_and_refuses_zero() {
    super::inline_meta_sample_set_requirement(1).expect("one sample set is enough");
    let err = super::inline_meta_sample_set_requirement(0).expect_err("zero sample sets");
    assert!(
        err.contains("at least 1 sample set"),
        "the reports path must not keep the two-set refusal: {err}"
    );
    assert!(
        !err.contains("at least 2 sample sets"),
        "old two-set refusal must be gone: {err}"
    );
}
