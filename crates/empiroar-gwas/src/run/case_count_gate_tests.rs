use std::path::{Path, PathBuf};
use std::sync::Mutex;

use empiroar_core::phenotype::CaseCountGate;
use empiroar_runtime::run_metadata::RunId;

use super::{execute_gwas_analysis, is_result_leaf, GwasConfig};
use crate::test_support::{
    alternating_cases, case_count_gate_fixture, runnable_gwas_config_with_chroms,
    write_phenotype_columns, CASE_COUNT_EUR_END, CASE_COUNT_N,
    CASE_COUNT_RARE_AFR_CASES_AFR_ANALYZED, CASE_COUNT_RARE_AFR_CASES_AFR_RAW,
    CASE_COUNT_RARE_AFR_CASES_EUR, CASE_COUNT_SAMPLES,
};

const COMMON: &str = "common";
const RARE_AFR: &str = "rare_afr";
const QT: &str = "qt";
const EMPTY: &str = "empty";

/// The fit spy is process-wide. Parallel tests in this module would
/// otherwise leak calls into each other.
static SPY_LOCK: Mutex<()> = Mutex::new(());

fn pin(config: &mut GwasConfig, run_id: &str) {
    config.annotations.run_id = Some(RunId::parse(run_id).unwrap());
}

fn read_json(path: &Path) -> serde_json::Value {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_slice(&bytes).expect("sidecar json")
}

fn gwas_sidecar(config: &GwasConfig, run_id: &str) -> PathBuf {
    Path::new(&config.output_path)
        .join("metadata")
        .join(format!("gwas_run__{run_id}.jsonl"))
}

/// Every result leaf under `root`, sorted: the leaves a run published,
/// named after the run id that wrote them.
fn result_leaf_paths(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if is_result_leaf(root, &path) {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

/// Every `.parquet` under `root`, sorted, whatever its name. Meta probes
/// inspect all leaves rather than applying GWAS result-path exclusions.
fn parquet_paths(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|ext| ext == "parquet") {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

fn partition_pairs(root: &Path) -> Vec<(String, String)> {
    result_leaf_paths(root)
        .into_iter()
        .map(|path| {
            let mut sample_set = String::new();
            let mut phenotype = String::new();
            for component in path.components() {
                let text = component.as_os_str().to_string_lossy();
                if let Some(id) = text.strip_prefix("sample_set_id=") {
                    sample_set = id.to_string();
                } else if let Some(id) = text.strip_prefix("phenotype_id=") {
                    phenotype = id.to_string();
                }
            }
            (sample_set, phenotype)
        })
        .collect()
}

fn regression_types(path: &Path) -> Vec<String> {
    use polars::prelude::*;
    let mut file = std::fs::File::open(path).unwrap();
    let frame = ParquetReader::new(&mut file).finish().unwrap();
    frame
        .column("regression_type")
        .unwrap()
        .str()
        .unwrap()
        .iter()
        .map(|value| value.unwrap_or("").to_string())
        .collect()
}

fn insufficient_cases(json: &serde_json::Value) -> Vec<serde_json::Value> {
    json["analysis_specific"]["error_summary"]["diagnostics"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter(|record| record["kind"] == "insufficient_cases")
        .collect()
}

fn kinds_for(json: &serde_json::Value, bucket: &str) -> Vec<(String, String, String)> {
    json["analysis_specific"]["error_summary"][bucket]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|record| {
            (
                record["work_unit"]["sample_set_id"]
                    .as_str()
                    .unwrap()
                    .to_string(),
                record["work_unit"]["phenotype_id"]
                    .as_str()
                    .unwrap()
                    .to_string(),
                record["kind"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

fn raw_case_count(config: &GwasConfig, phenotype: &str) -> u32 {
    use polars::prelude::*;
    let mut file = std::fs::File::open(&config.phenotype_data_path).unwrap();
    let frame = ParquetReader::new(&mut file).finish().unwrap();
    frame
        .column(phenotype)
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .filter(|value| value == &Some(1.0))
        .count() as u32
}

fn fit_count(calls: &[(String, String)], phenotype: &str, sample_set: &str) -> usize {
    calls
        .iter()
        .filter(|(id, set)| id == phenotype && set == sample_set)
        .count()
}

fn reset_spy() -> std::sync::MutexGuard<'static, ()> {
    let guard = SPY_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let _ = crate::vectorized_batch_processor::null_model::take_null_model_fit_calls();
    guard
}

/// A filesystem regression for the shared leaf predicate through this
/// module's walker: an output root nested under a directory named
/// `metadata` must still discover its leaves, while a stray parquet in
/// the root's own `metadata/` subtree stays excluded. Under the old
/// absolute-path predicate the scan came back empty, so the emptiness
/// assertions in these suites could pass without testing anything.
#[test]
fn result_leaf_scan_stays_non_empty_under_a_metadata_named_ancestor() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("metadata").join("out");
    let partition = root.join("sample_set_id=pop1/phenotype_id=qt");
    std::fs::create_dir_all(&partition).unwrap();
    std::fs::create_dir_all(root.join("metadata")).unwrap();
    std::fs::write(
        partition.join("gwas-run__walker-part-001.parquet"),
        b"a walker regression tests names, not parquet bytes",
    )
    .unwrap();
    std::fs::write(root.join("metadata/stray.parquet"), b"stray").unwrap();

    let leaves = result_leaf_paths(&root);
    let names: Vec<String> = leaves
        .iter()
        .map(|path| path.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        names,
        vec!["gwas-run__walker-part-001.parquet".to_string()],
        "the leaf survives a metadata-named ancestor; the root-relative stray does not"
    );
}

/// `rare_afr` × `AFR` has no partition. The kept pairs do. The sidecar
/// records the analyzed count, which is below N, and stays `ok`.
#[test]
fn two_sample_sets_skip_the_pair_below_the_threshold() {
    let _spy = reset_spy();
    let temp = tempfile::tempdir().unwrap();
    let mut config = case_count_gate_fixture(temp.path());
    pin(&mut config, "case-count-pairs");
    execute_gwas_analysis(config.clone()).expect("a gated pair exits Ok");

    let pairs = partition_pairs(Path::new(&config.output_path));
    assert!(
        !pairs.iter().any(|(set, id)| set == "AFR" && id == RARE_AFR),
        "rare_afr x AFR must write no partition: {pairs:?}"
    );
    for (set, id) in [("EUR", RARE_AFR), ("EUR", COMMON), ("AFR", COMMON)] {
        assert!(
            pairs
                .iter()
                .any(|(written_set, written_id)| { written_set == set && written_id == id }),
            "kept pair {set}/{id} missing from {pairs:?}"
        );
    }
    assert!(
        pairs.iter().any(|(set, id)| set == "EUR" && id == QT),
        "auto-detect fits qt: {pairs:?}"
    );
    assert!(
        pairs.iter().any(|(_, id)| id == EMPTY),
        "auto-detect does not gate the all-zero column: {pairs:?}"
    );

    let json = read_json(&gwas_sidecar(&config, "case-count-pairs"));
    assert_eq!(json["status"], "ok", "{json}");
    let diagnostics = insufficient_cases(&json);
    assert_eq!(diagnostics.len(), 1, "{diagnostics:?}");
    let record = &diagnostics[0];
    assert_eq!(record["work_unit"]["sample_set_id"], "AFR");
    assert_eq!(record["work_unit"]["phenotype_id"], RARE_AFR);
    assert_eq!(record["work_unit"]["chromosome"], "chr1");
    assert_eq!(record["payload"]["payload_kind"], "case_count_gate");
    assert_eq!(
        record["payload"]["n_cases"],
        CASE_COUNT_RARE_AFR_CASES_AFR_ANALYZED
    );
    assert!(record["payload"]["n_controls"].as_u64().unwrap() > 0);
    assert_eq!(record["payload"]["threshold"], CASE_COUNT_N);
    assert_eq!(record["payload"]["threshold_source"], "global");
    assert!(kinds_for(&json, "failures")
        .iter()
        .all(|(_, _, kind)| kind != "no_results_emitted"));

    let calls = crate::vectorized_batch_processor::null_model::take_null_model_fit_calls();
    assert_eq!(
        fit_count(&calls, RARE_AFR, "AFR"),
        0,
        "the gated pair is not fit: {calls:?}"
    );
    assert!(
        fit_count(&calls, RARE_AFR, "EUR") > 0,
        "the kept sibling is fit under the configured sample-set id, not all_samples: {calls:?}"
    );
    assert!(
        !calls
            .iter()
            .any(|(id, set)| id == RARE_AFR && set == "all_samples"),
        "named sample sets skip the discarded all_samples warm-up: {calls:?}"
    );
}

/// `AFR` samples with a `PC1` value: every `AFR` row except the `rare_afr`
/// case rows the fixture leaves without one.
const AFR_COMPLETE_SAMPLES: u32 = CASE_COUNT_SAMPLES
    - CASE_COUNT_EUR_END
    - (CASE_COUNT_RARE_AFR_CASES_AFR_RAW - CASE_COUNT_RARE_AFR_CASES_AFR_ANALYZED);

/// A sample floor one above `AFR`'s complete count declines `AFR`'s three
/// quantitative columns. Neither those pairs nor the case-gated pair is
/// planned: 2 sample sets x 6 phenotypes, minus 1 gated, minus 3 declined.
#[test]
fn gated_and_floor_declined_pairs_are_not_planned() {
    let _spy = reset_spy();
    let temp = tempfile::tempdir().unwrap();
    let mut config = case_count_gate_fixture(temp.path());
    config.quantitative_sample_floor =
        empiroar_core::phenotype::QuantitativeSampleFloor::try_from_flag(AFR_COMPLETE_SAMPLES + 1)
            .unwrap();
    pin(&mut config, "case-count-floor");
    execute_gwas_analysis(config.clone()).expect("gated and declined pairs exit Ok");

    let json = read_json(&gwas_sidecar(&config, "case-count-floor"));
    assert_eq!(json["status"], "ok", "{json}");
    let mut declined: Vec<(String, String)> = kinds_for(&json, "diagnostics")
        .into_iter()
        .filter(|(_, _, kind)| kind == "quantitative_sample_floor")
        .map(|(set, phenotype, _)| (set, phenotype))
        .collect();
    declined.sort();
    assert_eq!(
        declined,
        [EMPTY, QT, "qt_unoffset"].map(|phenotype| ("AFR".to_string(), phenotype.to_string()))
    );
    assert_eq!(
        json["analysis_specific"]["error_summary"]["totals"]["work_units_planned"],
        2 * 6 - 1 - 3
    );
}

/// The raw table has at least N `rare_afr` cases. The diagnostic stores
/// the analyzed AFR count, which is below N.
#[test]
fn diagnostic_stores_the_analyzed_count_not_the_raw_table() {
    let _spy = reset_spy();
    let temp = tempfile::tempdir().unwrap();
    let mut config = case_count_gate_fixture(temp.path());
    pin(&mut config, "case-count-analyzed");
    let raw = raw_case_count(&config, RARE_AFR);
    assert!(
        raw >= CASE_COUNT_N,
        "the raw table must clear N independently of the gate: raw={raw}"
    );
    assert_eq!(
        raw,
        CASE_COUNT_RARE_AFR_CASES_EUR + CASE_COUNT_RARE_AFR_CASES_AFR_RAW
    );

    execute_gwas_analysis(config.clone()).expect("post-intersection run");
    let json = read_json(&gwas_sidecar(&config, "case-count-analyzed"));
    let record = insufficient_cases(&json)
        .into_iter()
        .find(|row| {
            row["work_unit"]["sample_set_id"] == "AFR"
                && row["work_unit"]["phenotype_id"] == RARE_AFR
        })
        .expect("rare_afr x AFR diagnostic");
    let record = &record;
    let analyzed = record["payload"]["n_cases"].as_u64().unwrap();
    assert!(
        analyzed < u64::from(CASE_COUNT_N) && analyzed < u64::from(raw),
        "diagnostic n_cases={analyzed} must be the analyzed count, not the raw {raw}"
    );
    assert_eq!(
        analyzed,
        u64::from(CASE_COUNT_RARE_AFR_CASES_AFR_ANALYZED),
        "sidecar sample sets: {}",
        json["analysis_specific"]["sample_sets"]
    );
    let sidecar_cases = json["analysis_specific"]["sample_sets"]
        .as_array()
        .unwrap()
        .iter()
        .find(|set| set["sample_set_id"] == "AFR")
        .unwrap()["phenotype_sample_counts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["phenotype_id"] == RARE_AFR)
        .unwrap()["n_cases"]
        .as_u64()
        .unwrap();
    assert_eq!(
        sidecar_cases,
        u64::from(CASE_COUNT_RARE_AFR_CASES_AFR_ANALYZED),
        "allow-missing drops the incomplete rows from phenotype_sample_counts too"
    );
}

/// An override that keeps AFR, while the global threshold skips EUR.
/// Last duplicate wins; that resolution is `CaseCountGate::from_pairs`.
#[test]
fn override_keeps_the_sample_set_the_global_threshold_skips() {
    let _spy = reset_spy();
    let temp = tempfile::tempdir().unwrap();
    let mut config = case_count_gate_fixture(temp.path());
    // EUR analyzes every rare_afr case. One above that count skips it.
    // AFR's last override is 0, which disables the gate there even
    // though the analyzed count is below the global threshold.
    config.case_count_gate = CaseCountGate::from_pairs(
        Some(CASE_COUNT_RARE_AFR_CASES_EUR + 1),
        [("AFR".to_string(), 5), ("AFR".to_string(), 0)],
    );
    assert_eq!(config.case_count_gate.case_overrides.get("AFR"), Some(&0));
    pin(&mut config, "case-count-override");
    execute_gwas_analysis(config.clone()).expect("override run");

    let pairs = partition_pairs(Path::new(&config.output_path));
    let override_json = read_json(&gwas_sidecar(&config, "case-count-override"));
    assert!(
        pairs.iter().any(|(set, id)| set == "AFR" && id == RARE_AFR),
        "AFR override of 0 keeps the phenotype: {pairs:?} diagnostics={} failures={}",
        override_json["analysis_specific"]["error_summary"]["diagnostics"],
        override_json["analysis_specific"]["error_summary"]["failures"]
    );
    assert!(
        !pairs.iter().any(|(set, id)| set == "EUR" && id == RARE_AFR),
        "EUR stays under the global threshold: {pairs:?}"
    );
    let json = read_json(&gwas_sidecar(&config, "case-count-override"));
    assert_eq!(json["status"], "ok", "{json}");
    let diagnostics = insufficient_cases(&json);
    assert!(
        diagnostics.iter().any(|record| {
            record["work_unit"]["sample_set_id"] == "EUR"
                && record["work_unit"]["phenotype_id"] == RARE_AFR
                && record["payload"]["threshold"] == CASE_COUNT_RARE_AFR_CASES_EUR + 1
                && record["payload"]["threshold_source"] == "global"
        }),
        "{diagnostics:?}"
    );
    assert!(diagnostics
        .iter()
        .all(|record| record["work_unit"]["sample_set_id"] != "AFR"));
}

/// `--trait-type binary` refuses the column whose one 3.0 is outside 0, 1
/// and 2 instead of truncating it to a control, and writes no partition.
/// Auto-detect leaves it quantitative, which the mixed run already wrote.
#[test]
fn explicit_binary_refuses_a_value_outside_zero_one_two() {
    let _spy = reset_spy();
    let temp = tempfile::tempdir().unwrap();
    let mut config = case_count_gate_fixture(temp.path());
    config.trait_type = Some("binary".to_string());
    config.phenotype_plan =
        empiroar_core::PhenotypePlan::from_requested(Some(vec![EMPTY.to_string()]));
    pin(&mut config, "case-count-empty");
    let error = execute_gwas_analysis(config.clone())
        .expect_err("a value outside 0, 1 and 2 is refused under --trait-type binary")
        .to_string();
    for part in ["'empty'", "1 value(s)", "not 0, 1 or 2", "for example 3"] {
        assert!(error.contains(part), "{error}");
    }
    assert!(partition_pairs(Path::new(&config.output_path)).is_empty());
}

/// `N = 0` skips nothing, including the pair the default fixture gates.
#[test]
fn zero_threshold_skips_nothing() {
    let _spy = reset_spy();
    let temp = tempfile::tempdir().unwrap();
    let mut config = case_count_gate_fixture(temp.path());
    config.case_count_gate = CaseCountGate::from_pairs(Some(0), []);
    pin(&mut config, "case-count-zero");
    execute_gwas_analysis(config.clone()).expect("N=0");

    let pairs = partition_pairs(Path::new(&config.output_path));
    let zero_json = read_json(&gwas_sidecar(&config, "case-count-zero"));
    assert!(
        pairs.iter().any(|(set, id)| set == "AFR" && id == RARE_AFR),
        "N=0 keeps the pair the default threshold skips: {pairs:?} diagnostics={} failures={}",
        zero_json["analysis_specific"]["error_summary"]["diagnostics"],
        zero_json["analysis_specific"]["error_summary"]["failures"]
    );
    let json = read_json(&gwas_sidecar(&config, "case-count-zero"));
    assert!(insufficient_cases(&json).is_empty(), "{json}");
    assert_eq!(json["status"], "ok", "{json}");
}

/// Equality is kept. One fewer analyzed case is skipped. The numbers are
/// literals, not a recount by `CaseCountGate::skips`.
#[test]
fn equality_is_kept_and_one_below_is_skipped() {
    let _spy = reset_spy();
    let temp = tempfile::tempdir().unwrap();
    let mut config = case_count_gate_fixture(temp.path());
    // EUR analyzes every rare_afr case (none of them have a missing
    // covariate). N equal to that count keeps the pair. N one above it
    // skips it. AFR is disabled so this assertion is only about EUR.
    config.case_count_gate = CaseCountGate::from_pairs(
        Some(CASE_COUNT_RARE_AFR_CASES_EUR),
        [("AFR".to_string(), 0)],
    );
    pin(&mut config, "case-count-equal");
    execute_gwas_analysis(config.clone()).expect("equality");
    let kept = partition_pairs(Path::new(&config.output_path));
    assert!(
        kept.iter().any(|(set, id)| set == "EUR" && id == RARE_AFR),
        "n_cases == N is kept: {kept:?}"
    );
    assert!(
        insufficient_cases(&read_json(&gwas_sidecar(&config, "case-count-equal")))
            .iter()
            .all(|record| record["work_unit"]["phenotype_id"] != RARE_AFR)
    );

    config.output_path = temp.path().join("out-below").display().to_string();
    config.case_count_gate = CaseCountGate::from_pairs(
        Some(CASE_COUNT_RARE_AFR_CASES_EUR + 1),
        [("AFR".to_string(), 0)],
    );
    pin(&mut config, "case-count-below");
    execute_gwas_analysis(config.clone()).expect("one below");
    let skipped = partition_pairs(Path::new(&config.output_path));
    assert!(
        !skipped
            .iter()
            .any(|(set, id)| set == "EUR" && id == RARE_AFR),
        "n_cases == N - 1 is skipped: {skipped:?}"
    );
    let diagnostics = insufficient_cases(&read_json(&gwas_sidecar(&config, "case-count-below")));
    assert!(
        diagnostics.iter().any(|record| {
            record["work_unit"]["sample_set_id"] == "EUR"
                && record["work_unit"]["phenotype_id"] == RARE_AFR
                && record["payload"]["n_cases"] == CASE_COUNT_RARE_AFR_CASES_EUR
                && record["payload"]["threshold"] == CASE_COUNT_RARE_AFR_CASES_EUR + 1
        }),
        "{diagnostics:?}"
    );
}

/// Every loaded binary pair is below the threshold. The run still exits
/// Ok, writes no partitions, and does not synthesize `no_results_emitted`.
#[test]
fn an_all_gated_run_exits_ok_without_no_results_emitted() {
    let _spy = reset_spy();
    let temp = tempfile::tempdir().unwrap();
    let mut config = case_count_gate_fixture(temp.path());
    config.phenotype_plan =
        empiroar_core::PhenotypePlan::from_requested(Some(vec![RARE_AFR.to_string()]));
    config.case_count_gate = CaseCountGate::from_pairs(Some(CASE_COUNT_SAMPLES), []);
    pin(&mut config, "case-count-all");
    execute_gwas_analysis(config.clone()).expect("all-gated exits Ok");

    assert!(partition_pairs(Path::new(&config.output_path)).is_empty());
    let json = read_json(&gwas_sidecar(&config, "case-count-all"));
    assert_eq!(json["status"], "ok");
    assert_eq!(json["analysis_specific"]["total_results_count"], 0);
    let diagnostics = insufficient_cases(&json);
    assert_eq!(diagnostics.len(), 2, "{diagnostics:?}");
    assert!(diagnostics.iter().all(|record| {
        record["payload"]["n_cases"].as_u64().unwrap() < u64::from(CASE_COUNT_SAMPLES)
    }));
    let failures = kinds_for(&json, "failures");
    assert!(
        failures
            .iter()
            .all(|(_, _, kind)| kind != "no_results_emitted"),
        "a gated pair is not planned, so drain must not synthesize no_results_emitted: {failures:?}"
    );
    assert!(
        !json
            .to_string()
            .contains("No phenotypes available for processing"),
        "the empty-phenotype error is a different path"
    );
}

/// The gate counts each phenotype slice as it loads. A pair gated in any
/// slice gets one `insufficient_cases` record per chromosome and is never
/// planned, so drain does not add `no_results_emitted`.
///
/// Without sample sets the precompute counts the first slice and each
/// reload counts its own; width 2 puts a gated pair beside a kept one. With
/// sample sets the pre-LOCO load counts every requested phenotype before
/// the first slice, and a later slice's recount adds nothing.
#[test]
fn a_batched_case_gate_records_insufficient_cases_for_every_slice() {
    let _spy = reset_spy();
    let temp = tempfile::tempdir().unwrap();
    let one_case_per_set = |first: usize| -> Vec<f64> {
        (0..60)
            .map(|i| f64::from(u8::from(i == first || i == first + 30)))
            .collect()
    };
    for (name, sample_sets, width) in [
        ("no-sets-width-1", &["all_samples"][..], 1usize),
        ("no-sets-width-2", &["all_samples"][..], 2),
        ("sets-width-1", &["pop1", "pop2"][..], 1),
    ] {
        let dir = temp.path().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let mut config = runnable_gwas_config_with_chroms(&dir, &[("chr1", 100), ("chr2", 100)]);
        write_phenotype_columns(
            &config,
            &[
                ("rare_first", one_case_per_set(0)),
                (COMMON, alternating_cases()),
                ("rare_late", one_case_per_set(1)),
            ],
        );
        if sample_sets == ["all_samples"] {
            config.cli_sample_sets.clear();
        }
        config.trait_type = Some("binary".to_string());
        config.phenotype_plan = empiroar_core::PhenotypePlan::from_requested(Some(
            ["rare_first", COMMON, "rare_late"]
                .map(str::to_string)
                .to_vec(),
        ));
        config.case_count_gate = CaseCountGate::from_pairs(Some(CASE_COUNT_N), []);
        config.phenotype_slicing =
            crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(width));
        pin(&mut config, name);
        execute_gwas_analysis(config.clone()).expect("a batched gated run exits Ok");

        let mut written = partition_pairs(Path::new(&config.output_path));
        written.sort();
        written.dedup();
        assert_eq!(
            written,
            sample_sets
                .iter()
                .map(|set| (set.to_string(), COMMON.to_string()))
                .collect::<Vec<_>>(),
            "{name}"
        );
        let json = read_json(&gwas_sidecar(&config, name));
        let errors = &json["analysis_specific"]["error_summary"];
        assert_eq!(
            json["status"], "ok",
            "{name}: a gated pair is not also no_results_emitted: {errors}"
        );
        let mut gated: Vec<String> = insufficient_cases(&json)
            .iter()
            .map(|record| {
                let unit = &record["work_unit"];
                format!(
                    "{}/{}/{}",
                    unit["sample_set_id"].as_str().unwrap(),
                    unit["phenotype_id"].as_str().unwrap(),
                    unit["chromosome"].as_str().unwrap()
                )
            })
            .collect();
        gated.sort();
        let mut expected: Vec<String> = sample_sets
            .iter()
            .flat_map(|set| {
                ["rare_first", "rare_late"]
                    .into_iter()
                    .flat_map(move |phenotype| {
                        ["chr1", "chr2"].map(|chrom| format!("{set}/{phenotype}/{chrom}"))
                    })
            })
            .collect();
        expected.sort();
        assert_eq!(gated, expected, "{name}");
        assert_eq!(
            errors["totals"]["work_units_planned"],
            sample_sets.len() * 2,
            "{name}: only common is planned, on both chromosomes"
        );
    }
}

/// `FeScoreRowMode::Always` writes no Fisher row for the gated pair.
/// That is the proof the block selector dropped it before
/// `resolve_logistic_fit`.
#[test]
fn always_fisher_writes_no_row_for_the_gated_pair() {
    let _spy = reset_spy();
    let temp = tempfile::tempdir().unwrap();
    let mut config = case_count_gate_fixture(temp.path());
    config.fe_score_row_mode = crate::FeScoreRowMode::Always;
    pin(&mut config, "case-count-fisher");
    execute_gwas_analysis(config.clone()).expect("always-fisher run");

    let gated: Vec<_> = result_leaf_paths(Path::new(&config.output_path))
        .into_iter()
        .filter(|path| {
            path.components().any(|component| {
                component.as_os_str().to_string_lossy() == format!("phenotype_id={RARE_AFR}")
            }) && path
                .components()
                .any(|component| component.as_os_str().to_string_lossy() == "sample_set_id=AFR")
        })
        .collect();
    assert!(
        gated.is_empty(),
        "Always must not emit a Fisher row for the gated pair: {gated:?}"
    );
    let kept = result_leaf_paths(Path::new(&config.output_path))
        .into_iter()
        .find(|path| {
            path.components().any(|component| {
                component.as_os_str().to_string_lossy() == format!("phenotype_id={RARE_AFR}")
            }) && path
                .components()
                .any(|component| component.as_os_str().to_string_lossy() == "sample_set_id=EUR")
        })
        .expect("the kept sibling still writes rows");
    let types = regression_types(&kept);
    assert!(
        types.iter().any(|kind| kind != "FisherExact"),
        "the kept sibling is scored, not reduced to Fisher-only: {types:?}"
    );
}

/// A phenotype gated in its only sample set stops a conditional round
/// with `StopReason::NoResults` and writes no Fisher row under `Always`.
#[test]
fn a_gated_conditional_round_stops_with_no_results_and_writes_no_fisher_row() {
    let _spy = reset_spy();
    let temp = tempfile::tempdir().unwrap();
    let mut base = case_count_gate_fixture(temp.path());
    base.phenotype_plan =
        empiroar_core::PhenotypePlan::from_requested(Some(vec![RARE_AFR.to_string()]));
    base.cli_sample_sets
        .retain(|entry| entry.starts_with("AFR="));
    base.fe_score_row_mode = crate::FeScoreRowMode::Always;
    base.output_path = temp.path().join("conditional-out").display().to_string();
    pin(&mut base, "case-count-conditional");

    let interval = empiroar_identity::variant_utils::RegionalInterval {
        chromosome: "chr1".to_string(),
        start_pos: 1,
        end_pos: 1_000,
    };
    let config = crate::conditional::ConditionalGwasConfig {
        base: base.clone(),
        regions: vec![crate::conditional::ConditionalRegionSpec::Interval(
            interval.clone(),
        )],
        p_stop_threshold: 5e-8,
        max_rounds: 2,
        emit_per_round: true,
        emit_per_round_parquet: true,
        label_ld: false,
        output_dir: temp.path().join("conditional-out").display().to_string(),
        region_label: Some("gated".to_string()),
        variants_of_interest: Vec::new(),
    };
    // The persisted conditional sidecar has no stop reason. The round
    // loop returns it on `RegionRoundData`, which is what a gated round
    // must set when the selector drops the phenotype before the fit.
    let repo = crate::run::open_genotype_repository(&base.genetic_data_path, base.block_size)
        .expect("open fixture genotypes");
    let dataset_sample_ids = repo.metadata.sample_ids.clone();
    let handles = crate::run::SharedRunHandles {
        genotype_repository: Some(repo),
        ..Default::default()
    };
    let mut sink = crate::conditional::NullPerRoundSink;
    let round = crate::conditional::run_region_core(
        &base,
        &handles,
        &dataset_sample_ids,
        &interval,
        None,
        RARE_AFR,
        &[],
        &crate::conditional::RegionRoundParams {
            p_stop_threshold: 5e-8,
            max_rounds: 2,
            label_ld: false,
            log_context: None,
        },
        "case-count-conditional-core",
        "AFR",
        "gated",
        &mut sink,
    )
    .expect("gated round");
    assert_eq!(round.stop_reason, crate::conditional::StopReason::NoResults);
    assert_eq!(round.rounds_run, 0);
    assert!(round.summary.rows.is_empty());

    let outcome = crate::conditional::run_gwas_conditional(config).expect("gated round exits Ok");
    assert_eq!(outcome.summaries.len(), 1);
    let (_key, summary) = &outcome.summaries[0];
    assert!(
        summary.rows.is_empty() && summary.rounds_emitted == 0,
        "a gated round writes no round rows: {summary:?}"
    );

    let calls = crate::vectorized_batch_processor::null_model::take_null_model_fit_calls();
    assert_eq!(
        fit_count(&calls, RARE_AFR, "AFR"),
        0,
        "the gated conditional pair is not fit: {calls:?}"
    );
    let conditional_files = result_leaf_paths(&temp.path().join("conditional-out"));
    assert!(
        conditional_files.iter().all(|path| {
            !regression_types(path)
                .iter()
                .any(|kind| kind == "FisherExact")
        }),
        "Always writes no Fisher row for the gated pair: {conditional_files:?}"
    );

    let metadata = temp.path().join("conditional-out").join("metadata");
    let sidecar = std::fs::read_dir(&metadata)
        .unwrap()
        .find_map(|entry| {
            let path = entry.ok()?.path();
            path.file_name()?
                .to_str()?
                .starts_with("gwas_conditional_run__")
                .then_some(path)
        })
        .expect("conditional sidecar");
    let json = read_json(&sidecar);
    assert_eq!(json["status"], "ok");
    assert_eq!(
        json["analysis_specific"]["summary"]["regions"][0]["rounds_emitted"],
        0
    );
    assert!(
        json["analysis_specific"].get("error_summary").is_none(),
        "the conditional sidecar does not record insufficient_cases"
    );
}

/// Inline meta keeps the configured cohort count. A gated sample set
/// contributes no rows, so `--meta-require-all-cohorts` emits none.
#[test]
fn inline_meta_does_not_shrink_n_cohorts_when_a_sample_set_is_gated() {
    let _spy = reset_spy();
    let temp = tempfile::tempdir().unwrap();
    let meta_dir = temp.path().join("meta");
    let mut config = case_count_gate_fixture(temp.path());
    config.phenotype_plan =
        empiroar_core::PhenotypePlan::from_requested(Some(vec![RARE_AFR.to_string()]));
    config.meta_output_dir = Some(meta_dir.display().to_string());
    config.meta_method = crate::meta::IVW_FE_METHOD_DESCRIPTOR.method_id.to_string();
    config.meta_min_cohorts = 2;
    config.meta_require_all_cohorts = true;
    pin(&mut config, "case-count-meta");
    execute_gwas_analysis(config.clone()).expect("inline meta run");

    let json = read_json(&gwas_sidecar(&config, "case-count-meta"));
    assert_eq!(json["status"], "ok");
    assert!(insufficient_cases(&json)
        .iter()
        .any(|record| record["work_unit"]["sample_set_id"] == "AFR"));
    let meta = read_json(
        &meta_dir
            .join("metadata")
            .join("meta_ivw_fe__case-count-meta.jsonl"),
    );
    assert_eq!(meta["status"], "ok");
    assert_eq!(
        meta["analysis_specific"]["cohorts"],
        serde_json::json!(["EUR", "AFR"])
    );
    assert_eq!(
        meta["analysis_specific"]["cohorts"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(meta["analysis_specific"]["n_meta_records"], 0);
    assert!(
        parquet_paths(&meta_dir).is_empty(),
        "require-all drops rare_afr because AFR contributed nothing"
    );

    // Replay of a fully gated sample set has no partition. A list whose
    // every id is absent is the total-miss error.
    let storage = empiroar_storage::create_storage_backend(&config.output_path).unwrap();
    let err = match crate::meta::ParquetGwasResultsSource::discover(
        &config.output_path,
        storage,
        Some(&[String::from("AFR")]),
    ) {
        Ok(_) => panic!("a fully gated sample set has no partition"),
        Err(err) => err,
    };
    let message = err.to_string();
    assert!(
        message.contains("AFR") && message.contains("none have a GWAS output partition"),
        "{message}"
    );
}

fn wgr_config(gwas: &GwasConfig, output: &Path) -> empiroar_wgr::SimpleWgrConfig {
    empiroar_wgr::SimpleWgrConfig {
        genetic_data_path: gwas.genetic_data_path.clone(),
        phenotype_data_path: gwas.phenotype_data_path.clone(),
        covariate_data_path: gwas
            .covariate_data_path
            .clone()
            .expect("fixture writes covariates"),
        output_path: output.to_string_lossy().into_owned(),
        num_threads: 1,
        // qt is fit so a fully gated AFR still has an offset partition
        // for the loader. qt_unoffset is the quantitative column GWAS
        // asks for and WGR never wrote.
        target_phenotypes: vec![RARE_AFR.to_string(), QT.to_string()],
        chromosomes: gwas.chromosomes.clone(),
        block_size: gwas.block_size,
        prefetch_depth: 0,
        phenotype_batch_size: None,
        enable_level0_caching: false,
        level0_cache_dir: None,
        force_recompute_level0: false,
        trait_type: None,
        sample_set_id: "all_samples".to_string(),
        sample_set_config: None,
        sample_sets: gwas.cli_sample_sets.clone(),
        variants: None,
        variant_qc: gwas.variant_qc_cli_policy.clone(),
        covariate_list: gwas.covariate_list.clone(),
        allow_missing_covariates: gwas.allow_missing_covariates,
        write_mode: gwas.write_mode,
        annotations: gwas.annotations.clone(),
        gram_strategy: empiroar_wgr::GramStrategy::Independent,
        emit_fold_assignments: false,
        load_fold_assignments_path: None,
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
        sample_id_column: gwas.sample_id_column.clone(),
        level0_schedule: empiroar_wgr::Level0Schedule::InMemory,
        quantitative_sample_floor: gwas.quantitative_sample_floor,
    }
}

fn named_sidecar(root: &Path, prefix: &str) -> PathBuf {
    std::fs::read_dir(root.join("metadata"))
        .unwrap_or_else(|err| panic!("metadata {}: {err}", root.display()))
        .find_map(|entry| {
            let path = entry.ok()?.path();
            path.file_name()?
                .to_str()?
                .starts_with(prefix)
                .then_some(path)
        })
        .unwrap_or_else(|| panic!("no {prefix} sidecar under {}", root.display()))
}

/// Same threshold, covariates, and sample sets. The shared binary pair
/// is `insufficient_cases` on both commands and is not rewritten as
/// `loco_skip`. `qt_unoffset` has no offsets, so GWAS, which allows the
/// gap, records `loco_skip`.
///
/// GWAS runs unbatched and at width 1. At width 1 `qt_unoffset` is planned
/// by the third slice's planning, after a reload, and still drains as
/// `no_results_emitted` because it never emits.
///
/// Level 0 ran on this host. A SIGILL from MKL 2020.1
/// `mkl_blas_def_dgemm_kernel_bdz` (AMD FMA4 encoding
/// `c4 e3 95 69 c0 c0`) is the pre-existing Zen CI kernel issue, not a
/// gate failure, and is not papered over by ignoring this test.
#[test]
fn wgr_then_gwas_records_insufficient_cases_and_not_loco_skip() {
    let _spy = reset_spy();
    let temp = tempfile::tempdir().unwrap();
    let gwas_inputs = case_count_gate_fixture(temp.path());
    let wgr_out = temp.path().join("wgr");
    let mut wgr = wgr_config(&gwas_inputs, &wgr_out);
    wgr.annotations.run_id = Some(RunId::parse("case-count-wgr").unwrap());
    empiroar_wgr::run_simple_wgr_with_case_count_gate(wgr, gwas_inputs.case_count_gate.clone())
        .expect("WGR with the same gate");

    let wgr_json = read_json(&named_sidecar(&wgr_out, "wgr_run__"));
    assert_eq!(wgr_json["status"], "ok", "{wgr_json}");
    assert!(
        kinds_for(&wgr_json, "diagnostics")
            .iter()
            .any(|(set, id, kind)| set == "AFR" && id == RARE_AFR && kind == "insufficient_cases"),
        "WGR gates the shared binary pair"
    );

    for (name, batch_size) in [
        ("unbatched", None),
        ("width-1", std::num::NonZeroUsize::new(1)),
    ] {
        let mut gwas = gwas_inputs.clone();
        gwas.output_path = temp.path().join(name).to_string_lossy().into_owned();
        gwas.working_dir = temp
            .path()
            .join(format!("{name}-staging"))
            .to_string_lossy()
            .into_owned();
        gwas.loco_root_config = crate::loco_offset_repo::LocoRootConfig::default()
            .with_global_default(wgr_out.to_string_lossy().into_owned());
        gwas.phenotype_plan = empiroar_core::PhenotypePlan::from_requested(Some(vec![
            RARE_AFR.to_string(),
            QT.to_string(),
            "qt_unoffset".to_string(),
        ]));
        gwas.phenotype_slicing = crate::run::PhenotypeSlicing::width(batch_size);
        gwas.allow_missing_loco_offsets = true;
        let run_id = format!("case-count-gwas-after-wgr-{name}");
        pin(&mut gwas, &run_id);
        execute_gwas_analysis(gwas.clone()).expect("GWAS after WGR");

        let json = read_json(&gwas_sidecar(&gwas, &run_id));
        // A score-test information exception on a kept pair is a fixture
        // numeric, not a gate outcome. The gate records stay diagnostics.
        assert!(
            insufficient_cases(&json)
                .iter()
                .any(|record| record["work_unit"]["sample_set_id"] == "AFR"
                    && record["work_unit"]["phenotype_id"] == RARE_AFR),
            "GWAS records insufficient_cases for the shared pair"
        );
        let failures = kinds_for(&json, "failures");
        assert!(
            failures
                .iter()
                .all(|(set, id, kind)| !(set == "AFR" && id == RARE_AFR && kind == "loco_skip")),
            "the gated pair is not rewritten as loco_skip: {failures:?}"
        );
        assert!(
            failures
                .iter()
                .any(|(set, id, kind)| set == "AFR" && id == "qt_unoffset" && kind == "loco_skip"),
            "qt has no offsets and stays loco_skip: {failures:?}"
        );
        for set in ["EUR", "AFR"] {
            assert!(
                failures.iter().any(|(failed_set, id, kind)| failed_set == set
                    && id == "qt_unoffset"
                    && kind == "no_results_emitted"),
                "the planned {set} qt_unoffset pair emits nothing and drains as no_results_emitted: {failures:?}"
            );
        }
        assert!(insufficient_cases(&json).iter().all(|record| {
            record["work_unit"]["phenotype_id"] != QT
                && record["work_unit"]["phenotype_id"] != "qt_unoffset"
        }));
        let pairs = partition_pairs(Path::new(&gwas.output_path));
        assert!(
            !pairs.iter().any(|(set, id)| set == "AFR" && id == RARE_AFR),
            "the gated pair writes no GWAS partition: {pairs:?}"
        );
        assert!(
            pairs.iter().any(|(set, id)| set == "EUR" && id == RARE_AFR),
            "the pair WGR kept produces GWAS results: {pairs:?}"
        );
    }
}

/// The default-policy twin of the test above: GWAS without the gate keeps
/// `rare_afr`, which WGR gated and wrote no AFR partition for, so the run
/// refuses it and names the thresholds to align.
#[test]
fn a_pair_wgr_gated_and_gwas_kept_fails_by_default() {
    let _spy = reset_spy();
    let temp = tempfile::tempdir().unwrap();
    let gwas_inputs = case_count_gate_fixture(temp.path());
    let wgr_out = temp.path().join("wgr");
    let mut wgr = wgr_config(&gwas_inputs, &wgr_out);
    wgr.annotations.run_id = Some(RunId::parse("case-count-wgr-default").unwrap());
    empiroar_wgr::run_simple_wgr_with_case_count_gate(wgr, gwas_inputs.case_count_gate.clone())
        .expect("WGR with the gate");

    let mut gwas = gwas_inputs.clone();
    gwas.case_count_gate = empiroar_core::phenotype::CaseCountGate::off();
    gwas.loco_root_config = crate::loco_offset_repo::LocoRootConfig::default()
        .with_global_default(wgr_out.to_string_lossy().into_owned());
    gwas.phenotype_plan =
        empiroar_core::PhenotypePlan::from_requested(Some(vec![RARE_AFR.to_string()]));
    pin(&mut gwas, "case-count-gwas-ungated");
    let message = execute_gwas_analysis(gwas)
        .expect_err("a pair WGR gated has no partition")
        .to_string();
    for needle in [
        "sample set 'AFR', phenotype 'rare_afr'",
        "--min-case-count",
        "--allow-missing-loco-offsets",
    ] {
        assert!(message.contains(needle), "{needle} missing from: {message}");
    }
}

/// WGR applied `--min-case-count` and wrote no AFR offset
/// partition for `rare_afr`. GWAS requests only that phenotype, for both
/// sample sets, with the same gate. AFR's scan then matches nothing.
///
/// The LOCO open returns `Failed to load LOCO offsets for 'AFR'`
/// before `compute_case_count_skip_set` runs, so the command exits 1 and
/// discards the EUR offsets it already loaded. The pair is below the
/// threshold and must be removed from AFR's search list first. The
/// command then exits `Ok`, writes the EUR association, and records AFR
/// as `insufficient_cases`. A missing file and a gated pair must not
/// share a message.
///
/// Requesting a sibling that WGR did write under AFR would make the scan
/// non-empty, and the load would succeed. That is not the AoU failure:
/// each failed job's ancestry matched none of the requested globs.
#[test]
fn gated_ancestry_with_no_offset_partition_does_not_abort_the_load() {
    let _spy = reset_spy();
    let temp = tempfile::tempdir().unwrap();
    let gwas_inputs = case_count_gate_fixture(temp.path());
    let wgr_out = temp.path().join("wgr");
    let mut wgr = wgr_config(&gwas_inputs, &wgr_out);
    wgr.target_phenotypes = vec![RARE_AFR.to_string()];
    wgr.annotations.run_id = Some(RunId::parse("case-count-wgr-993").unwrap());
    empiroar_wgr::run_simple_wgr_with_case_count_gate(wgr, gwas_inputs.case_count_gate.clone())
        .expect("WGR with the same gate");

    let afr_rare = wgr_out
        .join("sample_set_id=AFR")
        .join("chrom=chr1")
        .join(format!("phenotype_id={RARE_AFR}"));
    assert!(
        !afr_rare.exists(),
        "WGR must omit the gated AFR partition so the GWAS scan matches nothing"
    );
    assert!(
        wgr_out
            .join("sample_set_id=EUR")
            .join("chrom=chr1")
            .join(format!("phenotype_id={RARE_AFR}"))
            .exists(),
        "EUR kept the phenotype, so its offset partition exists"
    );

    let mut gwas = gwas_inputs;
    gwas.output_path = temp.path().join("gwas").to_string_lossy().into_owned();
    gwas.working_dir = temp
        .path()
        .join("gwas-staging")
        .to_string_lossy()
        .into_owned();
    gwas.loco_root_config = crate::loco_offset_repo::LocoRootConfig::default()
        .with_global_default(wgr_out.to_string_lossy().into_owned());
    gwas.phenotype_plan =
        empiroar_core::PhenotypePlan::from_requested(Some(vec![RARE_AFR.to_string()]));
    pin(&mut gwas, "case-count-gwas-993");
    execute_gwas_analysis(gwas.clone()).unwrap_or_else(|err| {
        panic!("a gated pair with no offset partition must not abort the LOCO load: {err}")
    });

    let json = read_json(&gwas_sidecar(&gwas, "case-count-gwas-993"));
    assert_eq!(json["status"], "ok", "{json}");
    assert!(
        insufficient_cases(&json)
            .iter()
            .any(|record| record["work_unit"]["sample_set_id"] == "AFR"
                && record["work_unit"]["phenotype_id"] == RARE_AFR),
        "the missing AFR partition is a case-count skip, not a missing file: {json}"
    );
    let rendered = json.to_string();
    assert!(
        !rendered.contains("No LOCO offset files found")
            && !rendered.contains("Failed to load LOCO offsets"),
        "a gated pair must not share the missing-file message: {rendered}"
    );
    let pairs = partition_pairs(Path::new(&gwas.output_path));
    assert!(
        pairs.iter().any(|(set, id)| set == "EUR" && id == RARE_AFR),
        "EUR was loaded and must still be scored: {pairs:?}"
    );
    assert!(
        !pairs.iter().any(|(set, id)| set == "AFR" && id == RARE_AFR),
        "the gated pair writes no association: {pairs:?}"
    );
    let notes = json["analysis_specific"]["gated_sample_sets"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        notes
            .iter()
            .any(|note| note["sample_set_id"] == "AFR" && note["n_pairs"] == 1),
        "AFR requested only the gated binary phenotype: {notes:?}"
    );
    assert!(
        notes.iter().all(|note| note["sample_set_id"] != "EUR"),
        "EUR kept the phenotype, so it is not a fully gated ancestry: {notes:?}"
    );
}

/// Add a column no sample has a value for to the fixture's phenotype table.
fn add_unobserved_column(config: &GwasConfig, name: &str) {
    use polars::prelude::*;
    let path = Path::new(&config.phenotype_data_path);
    let mut frame = ParquetReader::new(std::fs::File::open(path).unwrap())
        .finish()
        .unwrap();
    let empty = Column::full_null(name.into(), frame.height(), &DataType::Float64);
    frame.with_column(empty).unwrap();
    ParquetWriter::new(std::fs::File::create(path).unwrap())
        .finish(&mut frame)
        .unwrap();
}

/// A phenotype no sample has a value for is in no ancestry's offset search.
/// WGR writes no partition for it, so listing it beside AFR's gated
/// phenotype would leave AFR searching for nothing and abort the LOCO load.
/// GWAS reports it as missing input, gates nothing on it, and still scores
/// EUR, under auto-detection and `--trait-type binary`.
#[test]
fn an_unobserved_phenotype_is_not_searched_for_offsets() {
    const NO_VALUES: &str = "no_values";
    for trait_type in [None, Some("binary")] {
        let case = format!("{trait_type:?}");
        let _spy = reset_spy();
        let temp = tempfile::tempdir().unwrap();
        let gwas_inputs = case_count_gate_fixture(temp.path());
        add_unobserved_column(&gwas_inputs, NO_VALUES);
        let requested = vec![RARE_AFR.to_string(), NO_VALUES.to_string()];
        let wgr_out = temp.path().join("wgr");
        let mut wgr = wgr_config(&gwas_inputs, &wgr_out);
        wgr.target_phenotypes = requested.clone();
        wgr.trait_type = trait_type.map(str::to_string);
        wgr.annotations.run_id = Some(RunId::parse("unobserved-wgr").unwrap());
        empiroar_wgr::run_simple_wgr_with_case_count_gate(wgr, gwas_inputs.case_count_gate.clone())
            .unwrap_or_else(|err| panic!("{case}: WGR skips the unobserved phenotype: {err}"));

        let mut gwas = gwas_inputs;
        gwas.trait_type = trait_type.map(str::to_string);
        gwas.output_path = temp.path().join("gwas").to_string_lossy().into_owned();
        gwas.working_dir = temp
            .path()
            .join("gwas-staging")
            .to_string_lossy()
            .into_owned();
        gwas.loco_root_config = crate::loco_offset_repo::LocoRootConfig::default()
            .with_global_default(wgr_out.to_string_lossy().into_owned());
        gwas.phenotype_plan = empiroar_core::PhenotypePlan::from_requested(Some(requested));
        pin(&mut gwas, "unobserved-gwas");
        execute_gwas_analysis(gwas.clone()).unwrap_or_else(|err| {
            panic!("{case}: an unobserved phenotype must not abort the LOCO load: {err}")
        });

        let json = read_json(&gwas_sidecar(&gwas, "unobserved-gwas"));
        assert_eq!(json["status"], "completed_with_failures", "{case}: {json}");
        let failures = kinds_for(&json, "failures");
        assert!(
            failures
                .iter()
                .any(|(_, id, kind)| id == NO_VALUES && kind == "missing_phenotype_input"),
            "{case}: {failures:?}"
        );
        assert!(
            insufficient_cases(&json)
                .iter()
                .all(|record| record["work_unit"]["phenotype_id"] != NO_VALUES),
            "{case}: {json}"
        );
        let pairs = partition_pairs(Path::new(&gwas.output_path));
        assert!(
            pairs.iter().any(|(set, id)| set == "EUR" && id == RARE_AFR),
            "{case}: {pairs:?}"
        );
        assert!(
            pairs.iter().all(|(_, id)| id != NO_VALUES),
            "{case}: {pairs:?}"
        );
    }
}

/// WGR records the trait type it fitted each phenotype as in its offsets.
/// A `--trait-type quantitative` fit of a 0/1 phenotype is a ridge model, so
/// GWAS, auto-detecting the phenotype as binary, refuses its offsets. The
/// same flag on both commands runs.
#[test]
fn gwas_refuses_offsets_wgr_fitted_as_another_trait_type() {
    for (wgr_trait_type, gwas_trait_type, refused) in [
        (Some("quantitative"), None, true),
        (Some("quantitative"), Some("quantitative"), false),
        (None, None, false),
    ] {
        let case = format!("wgr {wgr_trait_type:?}, gwas {gwas_trait_type:?}");
        let _spy = reset_spy();
        let temp = tempfile::tempdir().unwrap();
        let mut gwas_inputs = case_count_gate_fixture(temp.path());
        // A case-count gate requires a binary trait on both commands.
        gwas_inputs.case_count_gate = CaseCountGate::default();
        let wgr_out = temp.path().join("wgr");
        let mut wgr = wgr_config(&gwas_inputs, &wgr_out);
        wgr.target_phenotypes = vec![COMMON.to_string()];
        wgr.trait_type = wgr_trait_type.map(str::to_string);
        wgr.annotations.run_id = Some(RunId::parse("trait-type-wgr").unwrap());
        empiroar_wgr::run_simple_wgr_with_case_count_gate(wgr, gwas_inputs.case_count_gate.clone())
            .unwrap_or_else(|err| panic!("{case}: WGR fits the phenotype: {err}"));

        let mut gwas = gwas_inputs;
        gwas.trait_type = gwas_trait_type.map(str::to_string);
        gwas.output_path = temp.path().join("gwas").to_string_lossy().into_owned();
        gwas.working_dir = temp
            .path()
            .join("gwas-staging")
            .to_string_lossy()
            .into_owned();
        gwas.loco_root_config = crate::loco_offset_repo::LocoRootConfig::default()
            .with_global_default(wgr_out.to_string_lossy().into_owned());
        gwas.phenotype_plan =
            empiroar_core::PhenotypePlan::from_requested(Some(vec![COMMON.to_string()]));
        pin(&mut gwas, "trait-type-gwas");
        let result = execute_gwas_analysis(gwas.clone());
        let pairs = partition_pairs(Path::new(&gwas.output_path));
        if refused {
            let error = result
                .err()
                .unwrap_or_else(|| panic!("{case}: GWAS must refuse the offsets"))
                .to_string();
            for expected in [
                "gwas loaded phenotype 'common' for sample set '",
                "as binary",
                &format!(
                    "wgr fitted its LOCO offsets under '{}' as quantitative",
                    wgr_out.display()
                ),
                "the same trait type (--trait-type",
            ] {
                assert!(
                    error.contains(expected),
                    "{case}: missing {expected:?} in: {error}"
                );
            }
            assert!(pairs.is_empty(), "{case}: nothing is scored: {pairs:?}");
        } else {
            result.unwrap_or_else(|err| panic!("{case}: matching trait types run: {err}"));
            for set in ["EUR", "AFR"] {
                assert!(
                    pairs.iter().any(|(s, id)| s == set && id == COMMON),
                    "{case}: {set} is scored: {pairs:?}"
                );
            }
        }
    }
}

/// `--min-control-count` uses the same predicate and the same pre-LOCO
/// path. A control-only skip omits the case threshold and does not
/// invent a case cutoff in the log line.
#[test]
fn control_count_below_the_threshold_skips_before_the_offset_load() {
    let _spy = reset_spy();
    let temp = tempfile::tempdir().unwrap();
    let mut config = case_count_gate_fixture(temp.path());
    config.case_count_gate = CaseCountGate::from_case_and_control_pairs(None, [], Some(5), []);
    config.phenotype_plan =
        empiroar_core::PhenotypePlan::from_requested(Some(vec!["sparse_controls".to_string()]));
    pin(&mut config, "control-count-pairs");
    execute_gwas_analysis(config.clone()).expect("a control-gated pair exits Ok");

    let pairs = partition_pairs(Path::new(&config.output_path));
    assert!(
        pairs.is_empty(),
        "both ancestries are below the control threshold: {pairs:?}"
    );
    let json = read_json(&gwas_sidecar(&config, "control-count-pairs"));
    assert_eq!(json["status"], "ok", "{json}");
    assert!(json["analysis_specific"]["parameters"]
        .get("min_case_count")
        .is_none());
    assert_eq!(
        json["analysis_specific"]["parameters"]["min_control_count"],
        5
    );
    let diagnostics = insufficient_cases(&json);
    assert!(
        diagnostics.len() >= 2,
        "one diagnostic per ancestry chromosome: {diagnostics:?}"
    );
    for record in &diagnostics {
        assert_eq!(record["work_unit"]["phenotype_id"], "sparse_controls");
        assert_eq!(record["payload"]["payload_kind"], "case_count_gate");
        assert_eq!(record["payload"]["gate"], "control");
        assert!(record["payload"].get("threshold").is_none());
        assert!(record["payload"].get("threshold_source").is_none());
        assert_eq!(record["payload"]["min_control_count"], 5);
        assert_eq!(record["payload"]["min_control_count_source"], "global");
        assert!(record["payload"]["n_controls"].as_u64().unwrap() < 5);
        let example = record["example_detail"].as_str().unwrap_or("");
        assert!(
            example.contains("min_control_count") && !example.contains("min_case_count"),
            "{record}"
        );
    }
    let notes = json["analysis_specific"]["gated_sample_sets"]
        .as_array()
        .expect("both ancestries are fully gated");
    assert_eq!(notes.len(), 2, "{notes:?}");
    let rendered = json.to_string();
    assert!(
        !rendered.contains("No LOCO offset files found")
            && !rendered.contains("Failed to load LOCO offsets"),
        "{rendered}"
    );
}
