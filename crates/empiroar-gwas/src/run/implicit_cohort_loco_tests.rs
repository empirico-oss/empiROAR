//! A run with no configured sample set is the implicit `all_samples` set,
//! and loads its LOCO offsets from `sample_set_id=all_samples` exactly as an
//! explicit set of every sample does.

use std::error::Error;
use std::path::{Path, PathBuf};

use empiroar_runtime::run_metadata::RunId;
use polars::prelude::*;

use super::inputs::{OpenedCohort, OpenedInputs, PhenotypeTableOptions};
use super::slice_budget::slice_shape;
use super::{execute_gwas_analysis, is_result_leaf, GwasConfig};
use crate::loco_offset_repo::LocoRootConfig;
use crate::test_support::{
    alternating_cases, runnable_gwas_config_with_chroms, write_phenotype_columns,
};

const ALL_SAMPLES: &str = "all_samples";
const QT: &str = "qt";
const BT: &str = "bt";
const FIXTURE_SAMPLES: usize = 60;

fn sample_ids() -> Vec<String> {
    (0..FIXTURE_SAMPLES).map(|i| format!("S{i}")).collect()
}

/// `<root>/sample_set_id=all_samples/chrom=chr1/phenotype_id=<id>/part-0.parquet`
/// covering every sample, each phenotype recording `trait_type` when given.
fn write_all_samples_offsets(root: &Path, phenotypes: &[(&str, Option<&str>)]) {
    let ids = sample_ids();
    for (phenotype, trait_type) in phenotypes {
        let leaf = root
            .join(format!("sample_set_id={ALL_SAMPLES}"))
            .join("chrom=chr1")
            .join(format!("phenotype_id={phenotype}"));
        std::fs::create_dir_all(&leaf).unwrap();
        let offsets: Vec<f64> = (0..ids.len()).map(|i| 0.3 * (i % 7) as f64 - 0.9).collect();
        let mut frame = df!("sample_id" => ids.clone(), "loco_offset" => offsets).unwrap();
        if let Some(trait_type) = trait_type {
            frame
                .with_column(Column::new(
                    "trait_type".into(),
                    vec![*trait_type; ids.len()],
                ))
                .unwrap();
        }
        ParquetWriter::new(std::fs::File::create(leaf.join("part-0.parquet")).unwrap())
            .finish(&mut frame)
            .unwrap();
    }
}

/// `qt` and `bt` over the fixture's sixty samples with no sample set
/// configured, so the run is the implicit `all_samples` set.
fn implicit_config(dir: &Path, run_id: &str) -> GwasConfig {
    let mut config = runnable_gwas_config_with_chroms(dir, &[("chr1", 100)]);
    config.cli_sample_sets = Vec::new();
    let qt: Vec<f64> = (0..FIXTURE_SAMPLES)
        .map(|i| (i % 3) as f64 * 0.7 + ((i * 7) % 11) as f64 * 0.1)
        .collect();
    write_phenotype_columns(&config, &[(QT, qt), (BT, alternating_cases())]);
    config.phenotype_plan =
        empiroar_core::PhenotypePlan::from_requested(Some(vec![QT.to_string(), BT.to_string()]));
    config.annotations.run_id = Some(RunId::parse(run_id).unwrap());
    config
}

fn global_root(root: &Path) -> LocoRootConfig {
    LocoRootConfig::default().with_global_default(root.to_string_lossy().into_owned())
}

/// `config` with one explicit sample set named `all_samples` holding every
/// sample.
fn explicit_all_samples(dir: &Path, mut config: GwasConfig) -> GwasConfig {
    let path = dir.join("all_samples.txt");
    std::fs::write(&path, sample_ids().join("\n")).unwrap();
    config.cli_sample_sets = vec![format!("{ALL_SAMPLES}={}", path.display())];
    config
}

/// Every in-memory row, bit-exact on its statistics, sorted.
fn in_memory_rows(config: &GwasConfig) -> Result<Vec<String>, Box<dyn Error>> {
    let mut config = config.clone();
    config.return_results_in_memory = true;
    let mut rows: Vec<String> = execute_gwas_analysis(config)?
        .expect("in-memory rows")
        .iter()
        .map(|row| {
            format!(
                "{}|{}|{}|{:?}|{:?}|{:?}|{:?}",
                row.sample_set_id,
                row.variant_phenotype_pair.phenotype_id,
                row.variant_phenotype_pair.variant_id,
                row.p_value.to_bits(),
                row.beta.map(f32::to_bits),
                row.standard_error.map(f32::to_bits),
                row.regression_type,
            )
        })
        .collect();
    rows.sort();
    Ok(rows)
}

fn sidecar(config: &GwasConfig) -> serde_json::Value {
    let run_id = config.annotations.run_id.as_ref().expect("pinned run id");
    let path = Path::new(&config.output_path)
        .join("metadata")
        .join(format!("gwas_run__{run_id}.jsonl"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_slice(&bytes).expect("sidecar json")
}

fn has_result_leaf(root: &Path) -> bool {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for path in std::fs::read_dir(&dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|entry| entry.path())
        {
            if path.is_dir() {
                stack.push(path);
            } else if is_result_leaf(root, &path) {
                return true;
            }
        }
    }
    false
}

fn offsets_root(dir: &Path) -> PathBuf {
    let root = dir.join("loco");
    write_all_samples_offsets(&root, &[(QT, None), (BT, None)]);
    root
}

#[test]
fn implicit_all_samples_matches_an_explicit_set_of_every_sample() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let root = offsets_root(temp.path());
    let uncorrected = in_memory_rows(&implicit_config(temp.path(), "implicit-uncorrected"))?;
    let mut implicit = implicit_config(temp.path(), "implicit-loco");
    implicit.loco_root_config = global_root(&root);
    let explicit = explicit_all_samples(temp.path(), implicit.clone());

    let implicit_rows = in_memory_rows(&implicit)?;
    assert_eq!(implicit_rows, in_memory_rows(&explicit)?);
    assert_ne!(
        implicit_rows, uncorrected,
        "LOCO offsets must change the fit"
    );
    Ok(())
}

#[test]
fn implicit_all_samples_records_its_loco_root() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let root = offsets_root(temp.path());
    let mut config = implicit_config(temp.path(), "implicit-loco-metadata");
    config.loco_root_config = global_root(&root);
    execute_gwas_analysis(config.clone())?;

    let json = sidecar(&config);
    let sample_set = &json["analysis_specific"]["sample_sets"][0];
    assert_eq!(sample_set["sample_set_id"], ALL_SAMPLES, "{json}");
    assert_eq!(sample_set["loco_used"], true, "{json}");
    assert_eq!(
        sample_set["loco_root_resolved_path"],
        root.to_string_lossy().as_ref(),
        "{json}"
    );
    Ok(())
}

#[test]
fn an_override_for_all_samples_roots_the_implicit_run() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let root = offsets_root(temp.path());
    let mut global = implicit_config(temp.path(), "implicit-global");
    global.loco_root_config = global_root(&root);
    // A batch step of one set keeps its cohort's override for another set.
    let mut overridden = implicit_config(temp.path(), "implicit-override");
    overridden.loco_root_config = LocoRootConfig::default()
        .add_override(ALL_SAMPLES.to_string(), root.to_string_lossy().into_owned())
        .add_override("EUR".to_string(), "/elsewhere".to_string());

    assert_eq!(in_memory_rows(&overridden)?, in_memory_rows(&global)?);
    Ok(())
}

/// An override for a set the implicit run does not analyze would leave
/// `all_samples` uncorrected while the run reports LOCO.
#[test]
fn an_override_for_another_set_fails_the_implicit_run() {
    let temp = tempfile::tempdir().unwrap();
    let root = offsets_root(temp.path());
    let mut config = implicit_config(temp.path(), "implicit-override-unmatched");
    config.loco_root_config =
        LocoRootConfig::default().add_override("EUR".to_string(), root.to_string_lossy().into());

    let message = execute_gwas_analysis(config.clone())
        .expect_err("an override naming no run sample set is refused")
        .to_string();
    assert!(
        message.contains("none of its sample sets ('all_samples') has a LOCO root"),
        "{message}"
    );
    assert!(!has_result_leaf(Path::new(&config.output_path)));
}

/// Under `--allow-missing-loco-offsets` the same run records `all_samples`
/// as `loco_skip` and scores nothing, rather than scoring it uncorrected.
#[test]
fn an_override_for_another_set_is_loco_skip_under_the_flag() {
    let temp = tempfile::tempdir().unwrap();
    let root = offsets_root(temp.path());
    let mut config = implicit_config(temp.path(), "implicit-override-unmatched-allowed");
    config.loco_root_config =
        LocoRootConfig::default().add_override("EUR".to_string(), root.to_string_lossy().into());
    config.allow_missing_loco_offsets = true;
    execute_gwas_analysis(config.clone()).expect("allowed gaps do not fail the run");

    assert!(!has_result_leaf(Path::new(&config.output_path)));
    let json = sidecar(&config);
    let mut skipped: Vec<(String, String)> = json["analysis_specific"]["error_summary"]["failures"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .filter(|record| record["kind"] == "loco_skip")
        .map(|record| {
            assert_eq!(record["payload"]["cause"], "search_path_empty", "{record}");
            (
                record["work_unit"]["sample_set_id"]
                    .as_str()
                    .unwrap()
                    .to_string(),
                record["work_unit"]["phenotype_id"]
                    .as_str()
                    .unwrap()
                    .to_string(),
            )
        })
        .collect();
    skipped.sort();
    skipped.dedup();
    let pair = |phenotype: &str| (ALL_SAMPLES.to_string(), phenotype.to_string());
    assert_eq!(skipped, [pair(BT), pair(QT)], "{json}");
}

/// The refusal comes before overwrite replaces the planned partitions,
/// and applies to configured sample sets too.
#[test]
fn an_override_rooting_no_set_keeps_existing_results_and_names_configured_sets() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = implicit_config(temp.path(), "override-unrooted-seed");
    execute_gwas_analysis(config.clone()).expect("seed run");
    let output = Path::new(&config.output_path);
    assert!(has_result_leaf(output));

    config.write_mode = empiroar_storage::WriteMode::Overwrite;
    config.annotations.run_id = Some(RunId::parse("override-unrooted-overwrite").unwrap());
    config.loco_root_config = LocoRootConfig::default().add_override("EUR".into(), "/eur".into());
    execute_gwas_analysis(config.clone()).expect_err("no set of the run is rooted");
    assert!(has_result_leaf(output), "overwrite must not run");

    let sets_dir = temp.path().join("sets");
    std::fs::create_dir_all(&sets_dir).unwrap();
    let configured = runnable_gwas_config_with_chroms(&sets_dir, &[("chr1", 100)]);
    let message = execute_gwas_analysis(GwasConfig {
        loco_root_config: config.loco_root_config,
        ..configured
    })
    .expect_err("an override for neither pop1 nor pop2 is refused")
    .to_string();
    assert!(message.contains("('pop1', 'pop2')"), "{message}");
}

#[test]
fn implicit_all_samples_with_no_offsets_fails_the_run() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("empty-loco");
    std::fs::create_dir_all(&root).unwrap();
    let mut config = implicit_config(temp.path(), "implicit-loco-empty");
    config.loco_root_config = global_root(&root);

    let message = execute_gwas_analysis(config.clone())
        .expect_err("a LOCO root with no all_samples offsets must not run uncorrected")
        .to_string();
    for needle in ["'all_samples'", "--allow-missing-loco-offsets"] {
        assert!(message.contains(needle), "{needle} missing from: {message}");
    }
    assert!(!has_result_leaf(Path::new(&config.output_path)));
}

#[test]
fn implicit_all_samples_refuses_offsets_fitted_as_another_trait_type() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("loco");
    write_all_samples_offsets(&root, &[(QT, Some("binary")), (BT, Some("binary"))]);
    let mut config = implicit_config(temp.path(), "implicit-loco-trait-type");
    config.loco_root_config = global_root(&root);

    let message = execute_gwas_analysis(config)
        .expect_err("binary offsets cannot adjust a quantitative test")
        .to_string();
    assert!(
        message.contains("gwas loaded phenotype 'qt' for sample set 'all_samples' as quantitative"),
        "{message}"
    );
}

fn gate_every_binary_phenotype(config: &mut GwasConfig) {
    config.case_count_gate = empiroar_core::phenotype::CaseCountGate::from_pairs(Some(1_000), []);
}

/// WGR writes no offsets for a binary phenotype below `--min-case-count`,
/// so the pre-LOCO gate removes it from the search instead of failing on
/// its missing partition, and `qt` is still adjusted.
#[test]
fn a_gated_binary_phenotype_needs_no_implicit_offsets() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("loco");
    write_all_samples_offsets(&root, &[(QT, None)]);
    let mut uncorrected = implicit_config(temp.path(), "implicit-gated-uncorrected");
    gate_every_binary_phenotype(&mut uncorrected);
    let mut config = implicit_config(temp.path(), "implicit-loco-gated");
    gate_every_binary_phenotype(&mut config);
    config.loco_root_config = global_root(&root);

    let rows = in_memory_rows(&config)?;
    assert_eq!(
        rows,
        in_memory_rows(&explicit_all_samples(temp.path(), config.clone()))?
    );
    assert_ne!(rows, in_memory_rows(&uncorrected)?, "qt must be adjusted");
    execute_gwas_analysis(config.clone())?;

    let json = sidecar(&config);
    assert_eq!(
        json["analysis_specific"]["sample_sets"][0]["loco_used"],
        true
    );
    let gated = json["analysis_specific"]["gated_sample_sets"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        gated
            .iter()
            .any(|note| note["sample_set_id"] == ALL_SAMPLES),
        "{json}"
    );
    Ok(())
}

/// Without a root the implicit run is unchanged: no pre-LOCO gate note,
/// no LOCO in the sidecar or the slice budget.
#[test]
fn an_implicit_run_without_a_root_is_not_a_loco_run() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let mut config = implicit_config(temp.path(), "implicit-no-loco-gated");
    gate_every_binary_phenotype(&mut config);
    execute_gwas_analysis(config.clone())?;

    let json = sidecar(&config);
    assert_eq!(
        json["analysis_specific"]["sample_sets"][0]["loco_used"],
        false
    );
    assert!(
        json["analysis_specific"].get("gated_sample_sets").is_none(),
        "{json}"
    );
    assert!(!slice_budget_sees_loco(&config)?);
    Ok(())
}

fn slice_budget_sees_loco(config: &GwasConfig) -> Result<bool, Box<dyn Error>> {
    let inputs = OpenedInputs::open(
        config,
        super::SharedRunHandles::default(),
        PhenotypeTableOptions::default(),
    )?;
    let cohort = OpenedCohort::open(config, &inputs, None)?;
    Ok(slice_shape(config, &inputs, &cohort)?.loco)
}

#[test]
fn the_slice_budget_sees_loco_on_an_implicit_run() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let root = offsets_root(temp.path());
    let mut config = implicit_config(temp.path(), "implicit-loco-budget");
    config.loco_root_config = global_root(&root);
    assert!(slice_budget_sees_loco(&config)?);
    Ok(())
}
