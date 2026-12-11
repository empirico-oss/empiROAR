//! `--memory-budget`: the width a budget picks, the runs it refuses before
//! any output, and the rows it leaves unchanged.

use std::collections::BTreeMap;
use std::error::Error;
use std::path::Path;

use polars::prelude::*;

use super::inputs::{OpenedCohort, OpenedInputs, PhenotypeTableOptions};
use super::slice_budget::slice_shape;
use super::{execute_gwas_analysis, is_result_leaf, GwasConfig};
use crate::slice_cost_model::MemoryBudget;
use crate::slice_cost_model::SliceCostModel;
use crate::slice_cost_model::SliceShape;
use crate::test_support::{runnable_gwas_config, write_phenotype_columns};

/// A budget of `value` GiB, parsed as the CLI parses it.
fn gib(value: f64) -> MemoryBudget {
    value.to_string().parse().expect("a positive budget")
}

const PHENOTYPES: [&str; 3] = ["qt_a", "qt_b", "qt_c"];

/// [`runnable_gwas_config`] scoring three quantitative phenotypes over its
/// two sample sets.
fn three_phenotypes(dir: &Path) -> GwasConfig {
    std::fs::create_dir_all(dir).unwrap();
    let mut config = runnable_gwas_config(dir);
    let column = |k: u32| -> Vec<f64> {
        (0..60u32)
            .map(|i| f64::from((i * (k + 3)) % 7) * 0.3 + f64::from(i * k) * 0.01)
            .collect()
    };
    write_phenotype_columns(
        &config,
        &[
            (PHENOTYPES[0], column(1)),
            (PHENOTYPES[1], column(2)),
            (PHENOTYPES[2], column(3)),
        ],
    );
    config.phenotype_plan = empiroar_core::PhenotypePlan::from_requested(Some(
        PHENOTYPES.iter().map(|id| id.to_string()).collect(),
    ));
    config
}

/// The cost model's view of `config`'s run.
fn shape_of(config: &GwasConfig) -> Result<SliceShape, Box<dyn Error>> {
    shape_with(config, PhenotypeTableOptions::default())
}

fn shape_with(
    config: &GwasConfig,
    table: PhenotypeTableOptions,
) -> Result<SliceShape, Box<dyn Error>> {
    let inputs = OpenedInputs::open(config, super::SharedRunHandles::default(), table)?;
    let configs = super::cohort::resolve_configured_sample_sets(config)?;
    let cohort = OpenedCohort::open(config, &inputs, configs.as_deref())?;
    slice_shape(config, &inputs, &cohort)
}

/// A budget that fits `width` phenotypes per slice and not one more.
fn budget_for(model: &SliceCostModel, width: usize) -> MemoryBudget {
    let fits = model.scan(width).bytes();
    let next = model.scan(width + 1).bytes();
    gib((fits + (next - fits) / 2) as f64 / (1u64 << 30) as f64)
}

fn in_memory_rows(config: &GwasConfig) -> Result<Vec<String>, Box<dyn Error>> {
    let mut config = config.clone();
    config.return_results_in_memory = true;
    Ok(row_keys(
        &execute_gwas_analysis(config)?.expect("in-memory rows"),
    ))
}

/// Rows of an in-memory run from inputs the caller already opened.
fn in_memory_rows_from(
    config: &GwasConfig,
    inputs: super::RunInputs,
) -> Result<Vec<String>, Box<dyn Error>> {
    let mut config = config.clone();
    config.return_results_in_memory = true;
    let write_mode = config.write_mode;
    let prepared =
        super::prepare::prepare_gwas_pipeline_from(config, inputs, None, None, write_mode)?
            .into_run()
            .expect("work to scan");
    Ok(row_keys(
        &super::execute::run_in_memory(prepared)?.expect("in-memory rows"),
    ))
}

fn row_keys(results: &[crate::AssociationResult]) -> Vec<String> {
    let mut rows: Vec<String> = results
        .iter()
        .map(|row| {
            format!(
                "{}|{}|{}|{:?}|{:?}|{:?}|{:?}|{:?}",
                row.sample_set_id,
                row.variant_phenotype_pair.phenotype_id,
                row.variant_phenotype_pair.variant_id,
                row.p_value.to_bits(),
                row.beta,
                row.standard_error,
                row.chi_square,
                row.regression_type,
            )
        })
        .collect();
    rows.sort();
    rows
}

/// `(sample set, chrom, phenotype) -> rows` of every result leaf.
fn persisted_rows(root: &Path) -> BTreeMap<String, DataFrame> {
    let mut out = BTreeMap::new();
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
                let key = path
                    .parent()
                    .and_then(|parent| parent.strip_prefix(root).ok())
                    .expect("leaf under root")
                    .to_string_lossy()
                    .into_owned();
                let frame = ParquetReader::new(std::fs::File::open(&path).unwrap())
                    .finish()
                    .unwrap();
                out.insert(key, frame);
            }
        }
    }
    out
}

fn files_under(root: &Path) -> Vec<std::path::PathBuf> {
    let mut files = Vec::new();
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
            } else {
                files.push(path);
            }
        }
    }
    files
}

/// A budget picks the widest slice it fits; the rows equal the single-pass
/// run's at every width it picks.
#[test]
fn a_budget_picks_the_widest_slice_it_fits_with_unchanged_rows() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let config = three_phenotypes(temp.path());
    let single_pass = in_memory_rows(&config)?;
    assert_eq!(
        crate::streaming_runner::last_gwas_scan_counts().genotype_passes,
        1
    );
    assert_eq!(
        single_pass.len(),
        3 * 3 * 2,
        "3 variants x 3 phenotypes x 2 sets"
    );

    let shape = shape_of(&config)?;
    assert!(
        shape.blocks.stored_bytes() > 0,
        "the genotype footers size the decoded blocks"
    );
    let model = SliceCostModel::new(shape);
    for (budget, passes) in [
        (budget_for(&model, 1), 3),
        (budget_for(&model, 2), 2),
        (gib(1024.0), 1),
    ] {
        let mut budgeted = config.clone();
        budgeted.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(budget);
        assert_eq!(in_memory_rows(&budgeted)?, single_pass, "{budget}");
        assert_eq!(
            crate::streaming_runner::last_gwas_scan_counts().genotype_passes,
            passes,
            "{budget}"
        );
    }
    Ok(())
}

/// The shape plans the blocks the scan decodes: the fixture's three
/// variants on one chromosome form two blocks of at most two rows, or one
/// block of all three.
#[test]
fn the_shape_plans_the_blocks_the_scan_decodes() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    for (block_size, blocks, largest) in [(2, 2, 2), (20_000, 1, 3)] {
        let mut config = three_phenotypes(&temp.path().join(block_size.to_string()));
        config.block_size = block_size;
        let shape = shape_of(&config)?;
        assert_eq!(
            (shape.blocks.planned_blocks(), shape.blocks.block_variants()),
            (blocks, largest),
            "--block-size {block_size}"
        );
        in_memory_rows(&config)?;
        assert_eq!(
            crate::streaming_runner::last_gwas_scan_counts().blocks_decoded(),
            blocks as u32,
            "--block-size {block_size}"
        );
    }
    Ok(())
}

/// A persisted budgeted run opens its inputs before its session and writes
/// the same partitions as a single-pass run.
#[test]
fn a_budgeted_persisted_run_writes_the_single_pass_partitions() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let single = three_phenotypes(&temp.path().join("single"));
    execute_gwas_analysis(single.clone())?;

    let mut budgeted = three_phenotypes(&temp.path().join("budgeted"));
    budgeted.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(budget_for(
        &SliceCostModel::new(shape_of(&budgeted)?),
        1,
    ));
    execute_gwas_analysis(budgeted.clone())?;
    assert_eq!(
        crate::streaming_runner::last_gwas_scan_counts().genotype_passes,
        3
    );

    let expected = persisted_rows(Path::new(&single.output_path));
    let actual = persisted_rows(Path::new(&budgeted.output_path));
    assert_eq!(
        expected.len(),
        3 * 2,
        "one leaf per (set, phenotype) on chr1"
    );
    assert_eq!(
        actual.keys().collect::<Vec<_>>(),
        expected.keys().collect::<Vec<_>>()
    );
    for (key, frame) in &expected {
        assert!(actual[key].equals_missing(frame), "{key}");
    }
    let sidecars = files_under(&Path::new(&budgeted.output_path).join("metadata"));
    assert_eq!(sidecars.len(), 1, "{sidecars:?}");
    Ok(())
}

/// A budget below the scan baseline, or one between the baseline and one
/// phenotype per slice, is refused before any partition or sidecar is
/// written. The message names the budget and every component.
#[test]
fn a_budget_the_run_cannot_meet_writes_nothing() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let config = three_phenotypes(temp.path());
    let model = SliceCostModel::new(shape_of(&config)?);
    let below_width_one = gib((model.scan(1).bytes() - 1024) as f64 / (1u64 << 30) as f64);
    for (budget, refusal) in [
        (gib(0.01), "the scan state shared by every slice width"),
        (below_width_one, "one phenotype per slice"),
    ] {
        let mut refused = config.clone();
        refused.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(budget);
        let message = execute_gwas_analysis(refused)
            .expect_err("the budget is refused")
            .to_string();
        for part in [
            "--memory-budget",
            refusal,
            "allocator factor",
            "process",
            "kept phenotype footers",
            "covariates",
            "decoded blocks",
            "worker scratch",
            "control plane",
            "phenotype state",
            "LOCO offsets",
            "staged rows",
        ] {
            assert!(message.contains(part), "{part} missing from: {message}");
        }
        let written = files_under(Path::new(&config.output_path));
        assert!(written.is_empty(), "{budget}: {written:?}");
    }
    Ok(())
}

/// Metadata sidecars under `output`, parsed.
fn sidecars(output: &str) -> Vec<serde_json::Value> {
    files_under(&Path::new(output).join("metadata"))
        .iter()
        .map(|path| serde_json::from_slice(&std::fs::read(path).unwrap()).expect("sidecar json"))
        .collect()
}

/// The result partitions under `output`.
fn result_leaves(output: &str) -> Vec<std::path::PathBuf> {
    let root = Path::new(output);
    files_under(root)
        .into_iter()
        .filter(|path| is_result_leaf(root, path))
        .collect()
}

/// A budgeted run whose inputs cannot be opened is a failed run, not a
/// budget refusal: exactly one `status=failed` sidecar.
#[test]
fn a_budgeted_run_with_missing_genetic_data_writes_one_failed_sidecar() -> Result<(), Box<dyn Error>>
{
    let temp = tempfile::tempdir()?;
    let mut config = three_phenotypes(temp.path());
    config.genetic_data_path = temp.path().join("absent.roar").display().to_string();
    config.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(gib(64.0));
    execute_gwas_analysis(config.clone()).expect_err("no genotypes");
    let written = sidecars(&config.output_path);
    assert_eq!(written.len(), 1, "{written:?}");
    assert_eq!(written[0]["status"], "failed");
    assert!(result_leaves(&config.output_path).is_empty());
    // It failed before its budget was decided: no scheduling, but the
    // report still names the budget.
    assert_eq!(reported(&written[0], "memory_budget"), Some("64GiB".into()));
    assert!(written[0]["analysis_specific"].get("scheduling").is_none());
    Ok(())
}

/// Many phenotypes and one sample set: the availability pass holds more
/// than one phenotype's scan state, so a budget between them refuses the
/// run on the availability pass, before any output.
#[test]
fn a_budget_below_the_availability_pass_writes_nothing() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let mut config = runnable_gwas_config(temp.path());
    let columns: Vec<(String, Vec<f64>)> = (0..400u32)
        .map(|k| {
            let values = (0..60u32)
                .map(|i| f64::from((i * (k + 3)) % 11) * 0.2 + f64::from(i) * 0.01)
                .collect();
            (format!("qt_{k:03}"), values)
        })
        .collect();
    let borrowed: Vec<(&str, Vec<f64>)> = columns
        .iter()
        .map(|(name, values)| (name.as_str(), values.clone()))
        .collect();
    write_phenotype_columns(&config, &borrowed);
    config.phenotype_plan = empiroar_core::PhenotypePlan::default();
    config.cli_sample_sets.clear();
    config.trait_type = Some("quantitative".to_string());
    let model = SliceCostModel::new(shape_of(&config)?);
    let (scan, union) = (model.scan(1).bytes(), model.union_pass(0).bytes());
    assert!(
        union > scan,
        "fixture: union {union} must exceed scan {scan}"
    );

    let mut refused = config.clone();
    refused.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(gib(
        (scan + (union - scan) / 2) as f64 / (1u64 << 30) as f64,
    ));
    let message = execute_gwas_analysis(refused)
        .expect_err("the budget is refused")
        .to_string();
    for part in [
        "the phenotype availability pass",
        "held phenotype footers",
        "availability chunk",
        "availability counts",
    ] {
        assert!(message.contains(part), "{part} missing from: {message}");
    }
    let written = files_under(Path::new(&config.output_path));
    assert!(written.is_empty(), "{written:?}");
    Ok(())
}

/// The availability pass cap end to end. With no footer kept across loads, a budget whose room
/// is below the footers the availability pass would hold caps the pass
/// budget of the budgeted inputs' phenotype repository: a pass of one
/// phenotype per chunk over it reopens the shard that no longer fits, where
/// the unbudgeted repository opens each shard once. The run from those
/// inputs writes the unbudgeted run's rows.
#[test]
fn a_budget_that_caps_the_availability_pass_reopens_shards_with_unchanged_rows(
) -> Result<(), Box<dyn Error>> {
    use empiroar_repos::phenotype_repo::{ParquetWidePhenotypeRepo, PhenotypeRepository};

    let temp = tempfile::tempdir()?;
    let config = three_phenotypes(temp.path());
    shard_phenotypes(&config, 200);
    let unbudgeted_rows = in_memory_rows(&config)?;

    let keep_none = PhenotypeTableOptions {
        kept_scan_budget: 0,
    };
    let shape = shape_with(&config, keep_none)?;
    let demand: usize = shape.pass_footers.iter().sum();
    assert!(demand > 0, "no footer is kept, so the pass would hold some");
    let model = SliceCostModel::new(shape);
    let floor = model.scan(3).bytes().max(model.union_pass(0).bytes());
    let budget = floor + (model.union_pass(demand).bytes() - floor) / 2;
    let mut budgeted = config.clone();
    budgeted.phenotype_slicing =
        crate::run::PhenotypeSlicing::Budget(gib(budget as f64 / (1u64 << 30) as f64));

    let census = crate::log_census::CensusGuard::install_info();
    census.reset();
    let opened = {
        let _noted = crate::log_census::NotedCall::enter().expect("installed census");
        super::RunInputs::resolve(&budgeted, super::SharedRunHandles::default(), keep_none)
            .map_err(super::inputs::InputsError::into_error)?
    };
    let warnings = census.noted_warnings();
    assert!(
        warnings.iter().any(|line| line.starts_with(&format!(
            "--memory-budget {} caps the availability pass at",
            gib(budget as f64 / (1u64 << 30) as f64)
        )) && line.contains("1 of 2 phenotype shard(s) do not fit")
            && line.contains("at most 0 reopen(s)")),
        "{warnings:?}"
    );
    let super::RunInputs::Budgeted(budgeted_inputs) = &opened else {
        panic!("a budget opens its inputs before the session");
    };
    let unbudgeted = OpenedInputs::open(&config, super::SharedRunHandles::default(), keep_none)?;
    let ids: Vec<String> = PHENOTYPES.iter().map(|id| id.to_string()).collect();
    let pass_scans = |repo: &ParquetWidePhenotypeRepo| -> Result<usize, Box<dyn Error>> {
        let before = repo.scans_opened();
        repo.load_phenotype_chunks(&mut ids.chunks(1), None, &mut |_, _| Ok(()))?;
        Ok(repo.scans_opened() - before)
    };
    assert_eq!(
        pass_scans(&unbudgeted.phenotype_repo)?,
        2,
        "each shard once"
    );
    let capped = pass_scans(&budgeted_inputs.inputs.phenotype_repo)?;
    assert!(capped > 2, "the cap held every shard: {capped} scans");

    assert_eq!(in_memory_rows_from(&budgeted, opened)?, unbudgeted_rows);
    Ok(())
}

/// Rewrite the phenotype table as two row shards, each also holding
/// `filler` unused columns so their footers outweigh the scan state.
fn shard_phenotypes(config: &GwasConfig, filler: usize) {
    let dir = Path::new(&config.phenotype_data_path);
    let table = ParquetReader::new(std::fs::File::open(dir.join("phenotypes.parquet")).unwrap())
        .finish()
        .unwrap();
    std::fs::remove_file(dir.join("phenotypes.parquet")).unwrap();
    let rows = table.height();
    for (name, offset, length) in [
        ("a.parquet", 0, rows / 2),
        ("b.parquet", rows / 2, rows - rows / 2),
    ] {
        let mut shard = table.slice(offset as i64, length);
        for k in 0..filler {
            shard
                .with_column(Column::new(
                    format!("filler_{k:03}").into(),
                    vec![0.5f64; length],
                ))
                .unwrap();
        }
        ParquetWriter::new(std::fs::File::create(dir.join(name)).unwrap())
            .finish(&mut shard)
            .unwrap();
    }
}

/// `--memory-budget auto` with no detectable memory is a budget refusal,
/// which writes no sidecar, not a failed run; the shape is never read.
#[test]
fn auto_without_detectable_memory_is_a_budget_refusal() {
    use super::inputs::InputsError;
    use super::slice_budget::decide_budget;

    let refusal = decide_budget(
        "auto".parse().expect("auto"),
        3,
        || panic!("no shape without a budget size"),
        || None,
    )
    .expect_err("no memory to take a share of");
    match refusal {
        InputsError::Budget(error) => {
            assert!(error.to_string().contains("could not detect"), "{error}")
        }
        InputsError::Failed(error) => panic!("a failed run, not a refusal: {error}"),
    }
}

/// `auto` budgets its share of the detected memory and names itself the
/// source of the width it chose, with the estimates it was checked against.
#[test]
fn auto_records_its_source_and_the_share_it_budgeted() -> Result<(), Box<dyn Error>> {
    use super::slice_budget::decide_budget;
    use crate::metadata::{BudgetEstimate, SliceWidthSource};

    let temp = tempfile::tempdir()?;
    let config = three_phenotypes(temp.path());
    let model = SliceCostModel::new(shape_of(&config)?);
    let detected = 64u64 << 30;
    let budget_bytes = (detected as f64 * 0.9) as u64;
    let decision = decide_budget(
        "auto".parse().expect("auto"),
        PHENOTYPES.len(),
        || shape_of(&config),
        || Some(detected),
    )
    .map_err(super::inputs::InputsError::into_error)?;
    assert_eq!(decision.schedule.width.get(), PHENOTYPES.len());
    assert_eq!(
        decision.schedule.source,
        SliceWidthSource::Auto(BudgetEstimate {
            budget_bytes,
            baseline_bytes: model.scan(0).baseline_bytes(),
            per_phenotype_bytes: model.scan(0).per_phenotype_bytes(),
            availability_pass_bytes: model.plan(budget_bytes)?.union_pass.bytes(),
        })
    );
    Ok(())
}

/// `config` writing its sidecar as `run_id`.
fn named(mut config: GwasConfig, run_id: &str) -> GwasConfig {
    config.annotations.run_id =
        Some(empiroar_runtime::run_metadata::RunId::parse(run_id).expect("a valid run id"));
    config
}

/// The sidecar of `config`'s named run.
fn sidecar_of(config: &GwasConfig) -> serde_json::Value {
    let run_id = config.annotations.run_id.as_ref().expect("a named run");
    let path = Path::new(&config.output_path)
        .join("metadata")
        .join(format!("gwas_run__{}.jsonl", run_id.as_str()));
    serde_json::from_slice(&std::fs::read(path).expect("the sidecar")).expect("sidecar json")
}

/// The `analysis_specific.scheduling` object of the one sidecar under
/// `output`.
fn scheduling(output: &str) -> Option<serde_json::Value> {
    let written = sidecars(output);
    assert_eq!(written.len(), 1);
    written[0]["analysis_specific"].get("scheduling").cloned()
}

/// A budgeted run records the budget and the estimates it chose width 1
/// under, and the slices the scan logged. The scan estimate is exactly
/// `baseline + width * per_phenotype`.
#[test]
fn a_budgeted_run_records_its_decision_and_the_slices_it_logged() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let mut config = three_phenotypes(temp.path());
    let model = SliceCostModel::new(shape_of(&config)?);
    let budget = budget_for(&model, 1);
    let budget_bytes = budget.bytes(|| None)?;
    config.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(budget);
    let lines = slice_lines(&config)?;
    assert_eq!(
        lines.last().map(String::as_str),
        Some("Phenotype slice plan: width 1 over 3 phenotype(s) with work, 3 pass(es)"),
        "{lines:?}"
    );
    let scan = model.scan(1);
    assert_eq!(
        scan.baseline_bytes() + scan.per_phenotype_bytes(),
        scan.bytes()
    );
    assert_eq!(
        scheduling(&config.output_path),
        Some(serde_json::json!({
            "estimated": {
                "source": "budget",
                "budget_bytes": budget_bytes,
                "baseline_bytes": scan.baseline_bytes(),
                "per_phenotype_bytes": scan.per_phenotype_bytes(),
                "availability_pass_bytes": model.plan(budget_bytes)?.union_pass.bytes(),
                "width": 1,
            },
            "executed": { "width": 1, "slice_count": 3, "genotype_passes": 3 },
        }))
    );
    Ok(())
}

/// `auto` through a real run, with the memory this host reports. There is
/// no seam to inject detected memory into a run; a host that reports none
/// refuses the budget and writes no sidecar.
#[test]
fn an_auto_run_records_its_share_of_the_detected_memory() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let mut config = three_phenotypes(temp.path());
    let auto: MemoryBudget = "auto".parse()?;
    config.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(auto);
    let Ok(budget_bytes) = auto.bytes(empiroar_runtime::run_metadata::detect_usable_ram_bytes)
    else {
        assert!(execute_gwas_analysis(config.clone()).is_err());
        assert!(sidecars(&config.output_path).is_empty());
        return Ok(());
    };
    execute_gwas_analysis(config.clone())?;
    let scheduling = scheduling(&config.output_path).expect("scheduling");
    assert_eq!(scheduling["estimated"]["source"], "auto");
    assert_eq!(scheduling["estimated"]["budget_bytes"], budget_bytes);
    assert_eq!(scheduling["estimated"]["width"], 3);
    assert_eq!(
        scheduling["executed"],
        serde_json::json!({ "width": 3, "slice_count": 1, "genotype_passes": 1 })
    );
    Ok(())
}

/// An explicit width records its value, no budget or estimate, and the
/// slices it ran clamped to the phenotypes with work.
#[test]
fn an_explicit_width_records_its_value_and_the_clamped_slices() -> Result<(), Box<dyn Error>> {
    for (width, executed) in [
        (
            2,
            serde_json::json!({ "width": 2, "slice_count": 2, "genotype_passes": 2 }),
        ),
        (
            5,
            serde_json::json!({ "width": 3, "slice_count": 1, "genotype_passes": 1 }),
        ),
    ] {
        let temp = tempfile::tempdir()?;
        let mut config = three_phenotypes(temp.path());
        config.phenotype_slicing =
            crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(width));
        execute_gwas_analysis(config.clone())?;
        assert_eq!(
            scheduling(&config.output_path),
            Some(serde_json::json!({
                "estimated": { "source": "explicit", "width": width },
                "executed": executed,
            })),
            "width {width}"
        );
    }
    Ok(())
}

/// The phenotypes of [`three_phenotypes`] with `qt_c` holding no value.
fn with_an_empty_phenotype(dir: &Path) -> GwasConfig {
    let config = three_phenotypes(dir);
    let ids: Vec<String> = (0..60).map(|i| format!("S{i}")).collect();
    let values = |k: f64| -> Vec<Option<f64>> {
        (0..60u32)
            .map(|i| Some(f64::from(i % 7) * k + f64::from(i) * 0.01))
            .collect()
    };
    let mut frame = df!(
        "person_id" => ids,
        PHENOTYPES[0] => values(0.3),
        PHENOTYPES[1] => values(0.5),
        PHENOTYPES[2] => vec![None::<f64>; 60],
    )
    .unwrap();
    let path = Path::new(&config.phenotype_data_path).join("phenotypes.parquet");
    ParquetWriter::new(std::fs::File::create(path).unwrap())
        .finish(&mut frame)
        .unwrap();
    config
}

/// A slice whose phenotype loads no value is planned and decodes no block,
/// so the run records fewer genotype passes than slices.
#[test]
fn a_slice_that_loads_no_value_is_counted_but_not_passed() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let mut config = with_an_empty_phenotype(temp.path());
    config.phenotype_slicing = crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(1));
    execute_gwas_analysis(config.clone())?;
    assert_eq!(
        scheduling(&config.output_path).map(|scheduling| scheduling["executed"].clone()),
        Some(serde_json::json!({ "width": 1, "slice_count": 3, "genotype_passes": 2 }))
    );
    Ok(())
}

/// A resume records the width chosen over every resolved phenotype and the
/// slices it ran over those left to write; with none left, no `executed`.
#[test]
fn a_resume_records_the_chosen_width_and_the_slices_left() -> Result<(), Box<dyn Error>> {
    use empiroar_storage::partition_encoding::build_partition_segment;

    let temp = tempfile::tempdir()?;
    let mut config = three_phenotypes(temp.path());
    config.phenotype_slicing = crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(2));
    execute_gwas_analysis(named(config.clone(), "first"))?;
    config.write_mode = empiroar_storage::WriteMode::AppendSkipExisting;
    let estimated = serde_json::json!({ "source": "explicit", "width": 2 });

    let complete = named(config.clone(), "complete");
    execute_gwas_analysis(complete.clone())?;
    let written = sidecar_of(&complete);
    assert_eq!(written["status"], "ok");
    assert_eq!(
        written["analysis_specific"]["scheduling"],
        serde_json::json!({ "estimated": estimated })
    );

    let removed = build_partition_segment("phenotype_id", PHENOTYPES[0])?;
    for leaf in result_leaves(&config.output_path) {
        if leaf.to_string_lossy().contains(removed.as_str()) {
            std::fs::remove_file(&leaf)?;
        }
    }
    let partial = named(config, "partial");
    execute_gwas_analysis(partial.clone())?;
    assert_eq!(
        sidecar_of(&partial)["analysis_specific"]["scheduling"],
        serde_json::json!({
            "estimated": estimated,
            "executed": { "width": 1, "slice_count": 1, "genotype_passes": 1 },
        })
    );
    Ok(())
}

/// A budgeted run that fails after its budget decision still records the
/// decision on its failed sidecar.
#[test]
fn a_failed_budgeted_run_records_its_decision() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let mut config = three_phenotypes(temp.path());
    config.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(gib(64.0));
    execute_gwas_analysis(named(config.clone(), "first"))?;
    let refused = named(config, "refused");
    execute_gwas_analysis(refused.clone()).expect_err("the partitions exist");
    let written = sidecar_of(&refused);
    assert_eq!(written["status"], "failed");
    let scheduling = &written["analysis_specific"]["scheduling"];
    assert_eq!(scheduling["estimated"]["source"], "budget");
    assert_eq!(scheduling["estimated"]["budget_bytes"], 64u64 << 30);
    assert_eq!(scheduling["estimated"]["width"], 3);
    assert!(scheduling.get("executed").is_none(), "{scheduling}");
    assert!(scheduling.get("observed").is_none(), "{scheduling}");
    Ok(())
}

/// A parameter-report entry's name and value, by name.
fn reported(sidecar: &serde_json::Value, name: &str) -> Option<serde_json::Value> {
    sidecar["parameter_resolution"]
        .as_array()
        .expect("parameter_resolution")
        .iter()
        .find(|entry| entry["name"] == name)
        .map(|entry| entry["value"].clone())
}

/// An explicit width that fails before any input opens (an invalid trait
/// type) or while opening one (no genotypes) records only its decision.
#[test]
fn a_failed_explicit_width_run_records_only_its_decision() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let mut base = three_phenotypes(temp.path());
    base.phenotype_slicing = crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(2));
    let mut invalid = named(base.clone(), "invalid-trait");
    invalid.trait_type = Some("ordinal".to_string());
    let mut unreadable = named(base, "unreadable");
    unreadable.genetic_data_path = temp.path().join("absent.roar").display().to_string();
    for failed in [invalid, unreadable] {
        execute_gwas_analysis(failed.clone()).expect_err("the run fails");
        let written = sidecar_of(&failed);
        assert_eq!(written["status"], "failed");
        assert_eq!(reported(&written, "memory_budget"), None);
        assert_eq!(
            written["analysis_specific"]["scheduling"],
            serde_json::json!({ "estimated": { "source": "explicit", "width": 2 } })
        );
    }
    Ok(())
}

/// A profiled, budgeted resume with every partition written scans nothing:
/// it records its decision, and neither slices nor a sampled peak.
#[test]
fn a_profiled_budgeted_resume_with_nothing_left_records_only_its_decision(
) -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let mut config = three_phenotypes(temp.path());
    config.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(gib(64.0));
    execute_gwas_analysis(named(config.clone(), "first"))?;
    config.write_mode = empiroar_storage::WriteMode::AppendSkipExisting;
    config.resource_profile_enabled = true;
    let resume = named(config, "resume");
    execute_gwas_analysis(resume.clone())?;
    let written = sidecar_of(&resume);
    assert_eq!(written["status"], "ok");
    let scheduling = written["analysis_specific"]["scheduling"]
        .as_object()
        .expect("scheduling");
    assert_eq!(scheduling.keys().collect::<Vec<_>>(), ["estimated"]);
    assert_eq!(scheduling["estimated"]["source"], "budget");
    assert_eq!(scheduling["estimated"]["width"], 3);
    Ok(())
}

/// A profiled, sliced run whose selection leaves no block to decode plans
/// no slice: it records its decision, and neither slices nor a peak,
/// although the sampler ran.
#[test]
fn a_sliced_run_with_no_block_records_no_executed_slices() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let mut config = three_phenotypes(temp.path());
    config.phenotype_slicing = crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(2));
    config.variant_list = Some("chr1:999999999:A:G".to_string());
    config.resource_profile_enabled = true;
    execute_gwas_analysis(config.clone())?;
    let counts = crate::streaming_runner::last_gwas_scan_counts();
    assert_eq!(
        (
            counts.block_plans,
            counts.slices,
            counts.genotype_passes,
            counts.blocks_decoded()
        ),
        (1, 0, 0, 0),
        "this run planned its blocks once and scanned no slice: {counts:?}"
    );
    let written = sidecars(&config.output_path);
    assert_eq!(written.len(), 1, "{written:?}");
    assert!(
        written[0]["resource_profile"].is_object(),
        "the sampler ran"
    );
    assert_eq!(
        scheduling(&config.output_path),
        Some(serde_json::json!({ "estimated": { "source": "explicit", "width": 2 } }))
    );
    Ok(())
}

/// `observed` is the peak `--resource-profile` sampled, and is absent
/// without the flag (the runs above).
#[test]
fn a_profiled_sliced_run_records_the_sampled_peak() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let mut config = three_phenotypes(temp.path());
    config.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(gib(1024.0));
    config.resource_profile_enabled = true;
    execute_gwas_analysis(config.clone())?;
    let written = sidecars(&config.output_path);
    let peak = &written[0]["analysis_specific"]["scheduling"]["observed"]["peak_rss_bytes"];
    let peak = peak.as_u64().expect("an observed peak");
    let sampled_gib = written[0]["resource_profile"]["mem_resident_max_gib"]
        .as_f64()
        .expect("the resource profile");
    assert!(peak > 0);
    assert_eq!(peak, (sampled_gib * (1u64 << 30) as f64).round() as u64);
    Ok(())
}

/// The parameter names a run without slice flags records. `memory_budget`
/// is recorded only when given and the run writes no `scheduling`, so the
/// flags leave such a sidecar unchanged.
#[test]
fn a_run_without_slice_flags_records_the_pinned_parameter_names() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let config = three_phenotypes(temp.path());
    execute_gwas_analysis(config.clone())?;
    assert_eq!(scheduling(&config.output_path), None);
    let written = sidecars(&config.output_path);
    assert_eq!(written.len(), 1);
    let names: Vec<&str> = written[0]["parameter_resolution"]
        .as_array()
        .expect("parameter_resolution")
        .iter()
        .map(|entry| entry["name"].as_str().expect("name"))
        .collect();
    assert_eq!(names, PARAMETER_NAMES);
    Ok(())
}

const PARAMETER_NAMES: &[&str] = &[
    "genetic_data_path",
    "phenotype_data_path",
    "covariate_data_path",
    "output_path",
    "num_threads",
    "block_size",
    "min_cell_count_threshold",
    "firth_threshold",
    "trait_type",
    "partition_columns",
    "write_mode",
    "covariate_list",
    "chromosomes",
    "consistent_test_type_across_sample_sets",
    "consistent_test_type_mcc_threshold",
    "consistent_test_type_mac_threshold",
    "consistent_test_type_p_threshold",
    "consistent_test_type_trigger_mcc",
    "min_effective_mac_filter",
    "max_effective_mac_filter",
    "binary_correction",
    "spa_enabled",
    "spa_pthresh",
    "fet_max_mac",
    "fet_max_emcc",
    "common_carrier_threshold",
    "min_qt_samples",
    "allow_missing_covariates",
    "allow_missing_loco_offsets",
    "output_columns",
    "firth_se",
    "min_case_count",
    "min_case_count_overrides",
    "min_control_count",
    "min_control_count_overrides",
    "prefetch_depth",
    "prefetch_read_concurrency",
    "phenotype_batch_size",
    "phenotype_list",
    "loco_root",
    "loco_root_override",
    "firth_sparse_mac_threshold",
    "always_fisher_exact",
    "covariate_preflight_auto_remediate",
    "sample_set_config",
    "sample_set",
    "working_dir",
    "resource_profile",
    "resource_profile_interval",
    "resource_profile_output_timeseries",
    "sample_id_column",
    "num_compaction_workers",
    "min_mac",
    "max_mac",
    "min_maf",
    "max_maf",
    "max_missing",
    "variant_list",
    "min_mac_override",
    "max_mac_override",
    "min_maf_override",
    "max_maf_override",
    "max_missing_override",
    "variant_list_override",
    "meta_output_dir",
    "meta_method",
    "meta_min_cohorts",
    "meta_min_cohort_mcc",
    "meta_min_mcc",
    "meta_min_mac",
    "meta_regression_types",
    "meta_require_all_cohorts",
    "meta_compaction_workers",
    "variant_covariates",
    "output_schema_allow_partial",
];

/// [`three_phenotypes`] with a one-column covariate table.
fn with_covariates(dir: &Path) -> GwasConfig {
    let mut config = three_phenotypes(dir);
    let ids: Vec<String> = (0..60).map(|i| format!("S{i}")).collect();
    let ages: Vec<f64> = (0..60u32).map(|i| 30.0 + f64::from(i % 17)).collect();
    let path = dir.join("covariates.parquet");
    let mut frame = df!("person_id" => ids, "age" => ages).unwrap();
    ParquetWriter::new(std::fs::File::create(&path).unwrap())
        .finish(&mut frame)
        .unwrap();
    config.covariate_data_path = Some(path.display().to_string());
    config
}

/// A run without slice flags reads the cohort (sample-set members and
/// covariates) only after the partition preflight, as before the flags: a
/// completed rerun returns before reading them, and `error-if-exists`
/// reports the existing partitions rather than a cohort input.
#[test]
fn a_rerun_without_slice_flags_checks_partitions_before_reading_the_cohort(
) -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let config = with_covariates(temp.path());
    execute_gwas_analysis(config.clone())?;
    let leaves = result_leaves(&config.output_path).len();
    assert!(leaves > 0);
    std::fs::remove_file(config.covariate_data_path.as_deref().unwrap())?;

    let mut resume = config.clone();
    resume.write_mode = empiroar_storage::WriteMode::AppendSkipExisting;
    execute_gwas_analysis(resume)?;
    assert_eq!(result_leaves(&config.output_path).len(), leaves);

    let message = execute_gwas_analysis(config.clone())
        .expect_err("the partitions exist")
        .to_string();
    assert!(message.contains("Partitions already exist"), "{message}");
    Ok(())
}

/// A budgeted run whose planned genotype footer cannot be read is a failed
/// run, not a budget decision: one `status=failed` sidecar, and the error
/// names the file.
#[test]
fn a_budgeted_run_with_an_unreadable_genotype_footer_fails_with_one_sidecar(
) -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let mut config = crate::test_support::runnable_gwas_config_with_chroms(
        temp.path(),
        &[("chr1", 100), ("chr2", 100)],
    );
    let repo = super::open_genotype_repository(&config.genetic_data_path, config.block_size)?;
    let chr2 = repo
        .metadata
        .file_mappings
        .iter()
        .find(|mapping| mapping.chrom == "chr2")
        .expect("a chr2 file")
        .file_path
        .clone();
    std::fs::write(
        Path::new(&config.genetic_data_path).join(&chr2),
        b"not parquet",
    )?;
    config.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(gib(64.0));
    let message = execute_gwas_analysis(config.clone())
        .expect_err("unreadable footer")
        .to_string();
    assert!(
        message.contains(&chr2) && message.contains("sizing the decoded blocks"),
        "{message}"
    );
    let written = sidecars(&config.output_path);
    assert_eq!(written.len(), 1);
    assert_eq!(written[0]["status"], "failed");
    assert!(result_leaves(&config.output_path).is_empty());
    Ok(())
}

/// With no slice flag, an invalid auto-discovered phenotype id is reported
/// before the sample-set config is read, as before the flags.
#[test]
fn an_invalid_phenotype_id_is_reported_before_the_sample_set_config_is_read(
) -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let mut config = runnable_gwas_config(temp.path());
    write_phenotype_columns(&config, &[("bad id", vec![0.5; 60])]);
    config.phenotype_plan = empiroar_core::PhenotypePlan::default();
    config.cli_sample_sets.clear();
    config.sample_set_config_file = Some(temp.path().join("absent.jsonl").display().to_string());
    let message = execute_gwas_analysis(config)
        .expect_err("refused")
        .to_string();
    assert!(message.contains("bad id"), "{message}");
    assert!(!message.contains("absent.jsonl"), "{message}");
    Ok(())
}

/// An invalid trait type with inline meta records a failed run in both
/// sessions, the GWAS one and the meta one.
#[test]
fn an_invalid_trait_type_with_inline_meta_writes_two_failed_sidecars() -> Result<(), Box<dyn Error>>
{
    let temp = tempfile::tempdir()?;
    let mut config = three_phenotypes(temp.path());
    let meta_dir = temp.path().join("meta");
    config.meta_output_dir = Some(meta_dir.display().to_string());
    config.trait_type = Some("nonsense".to_string());
    crate::run_gwas(config.clone()).expect_err("invalid trait type");
    let gwas = sidecars(&config.output_path);
    let meta = sidecars(&meta_dir.display().to_string());
    assert_eq!((gwas.len(), meta.len()), (1, 1));
    assert_eq!(gwas[0]["status"], "failed");
    assert_eq!(meta[0]["status"], "failed");
    Ok(())
}

/// A budget with inline meta: refused, it writes neither sidecar; fitting,
/// it writes the meta partitions of the unbudgeted run.
#[test]
fn a_budget_with_inline_meta_refuses_without_sidecars_or_matches_the_meta_partitions(
) -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let with_meta = |name: &str| {
        let dir = temp.path().join(name);
        let mut config = three_phenotypes(&dir);
        config.meta_output_dir = Some(dir.join("meta").display().to_string());
        config
    };

    let mut refused = with_meta("refused");
    refused.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(gib(0.01));
    execute_gwas_analysis(refused.clone()).expect_err("below the baseline");
    let meta_dir = refused.meta_output_dir.clone().unwrap();
    assert!(files_under(Path::new(&refused.output_path)).is_empty());
    assert!(files_under(Path::new(&meta_dir)).is_empty());

    let single = with_meta("single");
    execute_gwas_analysis(single.clone())?;
    let mut budgeted = with_meta("budgeted");
    budgeted.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(budget_for(
        &SliceCostModel::new(shape_of(&budgeted)?),
        1,
    ));
    execute_gwas_analysis(budgeted.clone())?;
    assert_eq!(
        crate::streaming_runner::last_gwas_scan_counts().genotype_passes,
        3
    );
    let expected = arrow_leaves(Path::new(single.meta_output_dir.as_deref().unwrap()));
    let actual = arrow_leaves(Path::new(budgeted.meta_output_dir.as_deref().unwrap()));
    assert!(
        !expected.is_empty(),
        "the unbudgeted run writes meta partitions"
    );
    assert_eq!(actual, expected);
    assert_eq!(
        sidecars(budgeted.meta_output_dir.as_deref().unwrap()).len(),
        1
    );
    Ok(())
}

/// A block size of 0 is refused, naming the flag, by a run before it opens
/// any input and by both conditional bases.
#[test]
fn a_block_size_of_zero_is_refused() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = three_phenotypes(temp.path());
    config.block_size = 0;
    let refusal = execute_gwas_analysis(config.clone())
        .expect_err("refused")
        .to_string();
    assert!(
        refusal.contains("--block-size must be at least 1"),
        "{refusal}"
    );
    for command in ["gwas-conditional", "gwas-conditional-loci"] {
        let message = config
            .validate_stepwise_base(command)
            .expect_err("refused")
            .to_string();
        assert!(
            message.contains("--block-size must be at least 1"),
            "{message}"
        );
    }
}

/// Both conditional commands refuse a memory budget on their base config.
#[test]
fn conditional_bases_refuse_a_memory_budget() {
    let mut base = crate::test_support::minimal_gwas_config("/out");
    base.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(gib(48.0));
    for command in ["gwas-conditional", "gwas-conditional-loci"] {
        let message = base
            .validate_stepwise_base(command)
            .expect_err("refused")
            .to_string();
        assert!(
            message.contains(&format!(
                "--memory-budget is not supported by {command} yet"
            )),
            "{message}"
        );
    }
}

/// `partition dir -> rows` of every result leaf, each row its displayed
/// values, sorted: row order within a meta leaf is not part of the
/// contract. Read with arrow; the meta leaves hold types polars does not
/// read.
fn arrow_leaves(root: &Path) -> BTreeMap<String, Vec<String>> {
    use arrow::util::display::array_value_to_string;
    files_under(root)
        .into_iter()
        .filter(|path| is_result_leaf(root, path))
        .map(|path| {
            let key = path
                .parent()
                .and_then(|parent| parent.strip_prefix(root).ok())
                .expect("leaf under root")
                .to_string_lossy()
                .into_owned();
            let mut rows = Vec::new();
            for batch in parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
                std::fs::File::open(&path).unwrap(),
            )
            .unwrap()
            .build()
            .unwrap()
            {
                let batch = batch.unwrap();
                for row in 0..batch.num_rows() {
                    let values: Vec<String> = batch
                        .columns()
                        .iter()
                        .map(|column| array_value_to_string(column, row).unwrap())
                        .collect();
                    rows.push(values.join("|"));
                }
            }
            rows.sort();
            (key, rows)
        })
        .collect()
}

/// An explicit width is not sized. Its run logs the width and the pass
/// count, reads no genotype footer for an estimate, and warns about
/// no memory.
#[test]
fn an_explicit_width_run_reads_no_footer_for_an_estimate() -> Result<(), Box<dyn Error>> {
    use crate::log_census::{CensusGuard, NotedCall};

    let temp = tempfile::tempdir()?;
    let mut config = three_phenotypes(temp.path());
    config.phenotype_slicing = crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(2));
    let census = CensusGuard::install_info();
    census.reset();
    {
        let _noted = NotedCall::enter().expect("installed census");
        in_memory_rows(&config)?;
    }
    let info = census.noted_lines();
    let slices: Vec<&String> = info
        .iter()
        .filter(|line| line.starts_with("Phenotype slice"))
        .collect();
    assert_eq!(
        slices,
        ["Phenotype slice plan: width 2 over 3 phenotype(s) with work, 2 pass(es)"],
        "{info:?}"
    );
    assert!(
        !info.iter().any(|line| line.contains("genotype footer")),
        "{info:?}"
    );
    assert!(
        census.noted_warnings().is_empty(),
        "{:?}",
        census.noted_warnings()
    );

    // A budget is what sizes the blocks from the footers.
    let mut budgeted = config.clone();
    budgeted.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(gib(64.0));
    census.reset();
    {
        let _noted = NotedCall::enter().expect("installed census");
        in_memory_rows(&budgeted)?;
    }
    let info = census.noted_lines();
    assert!(
        info.iter()
            .any(|line| line == "Sizing decoded blocks from 1 genotype footer(s)"),
        "{info:?}"
    );
    Ok(())
}

/// The `Phenotype slice` lines a run of `config` logs, the budget's
/// decision line first.
fn slice_lines(config: &GwasConfig) -> Result<Vec<String>, Box<dyn Error>> {
    use crate::log_census::{CensusGuard, NotedCall};

    let census = CensusGuard::install_info();
    census.reset();
    {
        let _noted = NotedCall::enter().expect("installed census");
        execute_gwas_analysis(config.clone())?;
    }
    Ok(census
        .noted_lines()
        .into_iter()
        .filter(|line| line.starts_with("Phenotype slice") || line.contains("workers may idle"))
        .collect())
}

/// A budget logs one decision line, its width and at most its pass count
/// over every resolved phenotype; a width below min(P, 2 x threads) adds
/// the idle line; the scan logs the passes it plans.
#[test]
fn a_budget_logs_its_decision_and_an_idle_line_below_the_preferred_width(
) -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let mut config = three_phenotypes(temp.path());
    config.return_results_in_memory = true;
    let model = SliceCostModel::new(shape_of(&config)?);
    let preferred = model.preferred_min_width();
    assert!(preferred > 1, "the fixture prefers more than one phenotype");

    let narrow = budget_for(&model, 1);
    let mut budgeted = config.clone();
    budgeted.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(narrow);
    let lines = slice_lines(&budgeted)?;
    assert_eq!(lines.len(), 3, "{lines:?}");
    assert!(
        lines[0].starts_with(&format!(
            "Phenotype slices: width 1 over 3 phenotype(s), up to 3 pass(es), from \
             --memory-budget {narrow}; estimated peak "
        )) && lines[0].ends_with("(estimate not yet checked against measured peaks)"),
        "{lines:?}"
    );
    assert_eq!(
        lines[1..],
        [
            format!(
                "--memory-budget {narrow} fits 1 phenotype(s) per slice, below min(phenotypes, \
                 2 x threads) = {preferred}, so some workers may idle"
            ),
            "Phenotype slice plan: width 1 over 3 phenotype(s) with work, 3 pass(es)".to_string(),
        ]
    );

    budgeted.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(gib(1024.0));
    let lines = slice_lines(&budgeted)?;
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(
        lines[0].starts_with(
            "Phenotype slices: width 3 over 3 phenotype(s), up to 1 pass(es), from \
             --memory-budget 1024GiB; "
        ),
        "{lines:?}"
    );
    assert_eq!(
        lines[1],
        "Phenotype slice plan: width 3 over 3 phenotype(s) with work, 1 pass(es)"
    );
    Ok(())
}

/// A budgeted `append-skip-existing` resume decides the width over every
/// resolved phenotype, but plans its passes over the phenotypes still to
/// write, and rewrites exactly the partitions that were missing.
#[test]
fn a_budgeted_resume_plans_passes_over_the_phenotypes_left_to_write() -> Result<(), Box<dyn Error>>
{
    use empiroar_storage::partition_encoding::build_partition_segment;

    let temp = tempfile::tempdir()?;
    let mut config = three_phenotypes(temp.path());
    config.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(budget_for(
        &SliceCostModel::new(shape_of(&config)?),
        1,
    ));
    execute_gwas_analysis(config.clone())?;
    let complete = persisted_rows(Path::new(&config.output_path));
    let removed = [
        build_partition_segment("phenotype_id", PHENOTYPES[0])?,
        build_partition_segment("phenotype_id", PHENOTYPES[1])?,
    ];
    for leaf in result_leaves(&config.output_path) {
        let path = leaf.to_string_lossy();
        if removed
            .iter()
            .any(|segment| path.contains(segment.as_str()))
        {
            std::fs::remove_file(&leaf)?;
        }
    }

    config.write_mode = empiroar_storage::WriteMode::AppendSkipExisting;
    let lines = slice_lines(&config)?;
    assert!(
        lines[0].starts_with("Phenotype slices: width 1 over 3 phenotype(s), up to 3 pass(es)"),
        "{lines:?}"
    );
    assert_eq!(
        lines.last().map(String::as_str),
        Some("Phenotype slice plan: width 1 over 2 phenotype(s) with work, 2 pass(es)"),
        "{lines:?}"
    );
    let resumed = persisted_rows(Path::new(&config.output_path));
    assert_eq!(
        resumed.keys().collect::<Vec<_>>(),
        complete.keys().collect::<Vec<_>>()
    );
    for (key, frame) in &complete {
        assert!(resumed[key].equals_missing(frame), "{key}");
    }
    Ok(())
}

/// A budgeted rerun over a complete output: `append-skip-existing`
/// completes without a scan and leaves the partitions; `error-if-exists`
/// is one failed run.
#[test]
fn a_budgeted_rerun_over_complete_partitions_completes_or_fails_once() -> Result<(), Box<dyn Error>>
{
    let temp = tempfile::tempdir()?;
    let mut config = three_phenotypes(temp.path());
    config.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(gib(64.0));
    execute_gwas_analysis(config.clone())?;
    let complete = persisted_rows(Path::new(&config.output_path));
    assert_eq!(complete.len(), 3 * 2);
    let statuses = |output: &str| -> Vec<String> {
        let mut statuses: Vec<String> = sidecars(output)
            .iter()
            .map(|sidecar| sidecar["status"].as_str().unwrap_or_default().to_string())
            .collect();
        statuses.sort();
        statuses
    };

    let mut resume = config.clone();
    resume.write_mode = empiroar_storage::WriteMode::AppendSkipExisting;
    let lines = slice_lines(&resume)?;
    assert_eq!(lines.len(), 1, "a complete resume plans no pass: {lines:?}");
    assert_eq!(statuses(&config.output_path), ["ok", "ok"]);

    let message = execute_gwas_analysis(config.clone())
        .expect_err("the partitions exist")
        .to_string();
    assert!(message.contains("Partitions already exist"), "{message}");
    assert_eq!(statuses(&config.output_path), ["failed", "ok", "ok"]);
    let after = persisted_rows(Path::new(&config.output_path));
    assert_eq!(
        after.keys().collect::<Vec<_>>(),
        complete.keys().collect::<Vec<_>>()
    );
    Ok(())
}

/// `<dir>/loco/sample_set_id=<set>/chrom=chr1/phenotype_id=<p>/offsets.parquet`
/// for both of [`three_phenotypes`]' sets and every phenotype.
fn write_loco_root(dir: &Path) -> std::path::PathBuf {
    use empiroar_storage::partition_encoding::build_partition_segment;

    let root = dir.join("loco");
    for (set_index, set) in ["pop1", "pop2"].into_iter().enumerate() {
        let samples: Vec<String> = (0..30)
            .map(|i| format!("S{}", set_index * 30 + i))
            .collect();
        for (k, phenotype) in PHENOTYPES.iter().enumerate() {
            let leaf = root
                .join(build_partition_segment("sample_set_id", set).unwrap())
                .join(build_partition_segment("chrom", "chr1").unwrap())
                .join(build_partition_segment("phenotype_id", phenotype).unwrap());
            std::fs::create_dir_all(&leaf).unwrap();
            let offsets: Vec<f64> = (0..30)
                .map(|i| 0.05 * (((i + k) % 5) as f64 - 2.0))
                .collect();
            let mut frame = df!("sample_id" => samples.clone(), "loco_offset" => offsets).unwrap();
            ParquetWriter::new(std::fs::File::create(leaf.join("offsets.parquet")).unwrap())
                .finish(&mut frame)
                .unwrap();
        }
    }
    root
}

/// A budgeted LOCO run charges the offsets and writes the unbudgeted LOCO
/// run's rows, which the offsets change.
#[test]
fn a_budgeted_loco_run_writes_the_unbudgeted_loco_rows() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let plain = three_phenotypes(temp.path());
    let mut config = plain.clone();
    config.loco_root_config.global_default =
        Some(write_loco_root(temp.path()).display().to_string());
    let shape = shape_of(&config)?;
    assert!(shape.loco, "the cost model charges the offsets");
    let unbudgeted = in_memory_rows(&config)?;
    assert_ne!(unbudgeted, in_memory_rows(&plain)?, "the offsets apply");

    let mut budgeted = config.clone();
    budgeted.phenotype_slicing =
        crate::run::PhenotypeSlicing::Budget(budget_for(&SliceCostModel::new(shape), 1));
    assert_eq!(in_memory_rows(&budgeted)?, unbudgeted);
    assert_eq!(
        crate::streaming_runner::last_gwas_scan_counts().genotype_passes,
        3
    );
    Ok(())
}

/// A run without slice flags logs its setup in the order main's
/// `prepare.rs` does: the genotype load, the phenotype plan, the
/// sample-set configs, the partition preflight, the sample-set members,
/// the covariates and availability, then the multi-ancestry setup that
/// resolves each LOCO root. The first line of each message, through the
/// multi-ancestry setup, with the temp dir and run id normalised. The LOCO
/// listing walks directories in filesystem order, so each run of its
/// `Found parquet` lines is compared sorted.
#[test]
fn a_run_without_slice_flags_logs_its_setup_in_mains_order() {
    use crate::log_census::{CensusGuard, NotedCall};

    let temp = tempfile::tempdir().unwrap();
    let mut config = with_covariates(temp.path());
    config.loco_root_config.global_default =
        Some(write_loco_root(temp.path()).display().to_string());
    let census = CensusGuard::install_debug();
    census.reset();
    {
        let _noted = NotedCall::enter().expect("installed census");
        execute_gwas_analysis(config).expect("the run completes");
    }
    let dir = temp.path().display().to_string();
    let normalise = |line: &str| {
        let first = line
            .lines()
            .next()
            .unwrap_or_default()
            .replace(&dir, "<tmp>");
        match first.split_once("run_id=") {
            Some((head, tail)) if tail.len() >= 36 => {
                format!("{head}run_id=<run-id>{}", &tail[36..])
            }
            _ => first,
        }
    };
    let mut lines: Vec<String> = census
        .noted_lines()
        .iter()
        .map(|line| normalise(line))
        .collect();
    let listed = |line: &String| line.trim_start().starts_with("Found parquet: ");
    let mut at = 0;
    while at < lines.len() {
        let run = lines[at..].iter().take_while(|line| listed(line)).count();
        lines[at..at + run].sort();
        at += run.max(1);
    }
    let end = lines
        .iter()
        .position(|line| line == "Multi-ancestry sample sets configured successfully")
        .unwrap_or_else(|| panic!("no multi-ancestry setup in {lines:?}"));
    let expected = [
        "Creating object-store backend for path: <tmp>/out",
        "Creating local storage backend for path: <tmp>/out",
        "gwas parameters (run_id=<run-id>):",
        "GWAS resolved test strategy:",
        "Using the following data sources:",
        "  - Genetic data: <tmp>/dataset.roar",
        "  - Phenotype data: <tmp>/phenotypes (wide format)",
        "  - Covariate data: <tmp>/covariates.parquet",
        "  - Covariates: every non-id column",
        "  - Output path: <tmp>/out",
        "  - Number of threads: 1",
        "Loaded 60 sample IDs from genetic data",
        "Total variants in repository: 3",
        "Sample ID [0]: S0",
        "Sample ID [1]: S1",
        "Sample ID [2]: S2",
        "Sample ID [3]: S3",
        "Sample ID [4]: S4",
        "Filtering to 3 requested phenotypes (3 available after schema intersection)",
        "Setting up results export to: <tmp>/out",
        "Creating object-store backend for path: <tmp>/out",
        "Creating local storage backend for path: <tmp>/out",
        "Creating object-store backend for path: <tmp>/pop1.txt",
        "Creating local storage backend for path: <tmp>/pop1.txt",
        "Creating object-store backend for path: <tmp>/pop2.txt",
        "Creating local storage backend for path: <tmp>/pop2.txt",
        "Applying 2 CLI sample set overrides",
        "   + 'pop1' from CLI: <tmp>/pop1.txt",
        "   + 'pop2' from CLI: <tmp>/pop2.txt",
        "Final sample set configuration: 2 sample sets",
        "   'pop1': <tmp>/pop1.txt",
        "   'pop2': <tmp>/pop2.txt",
        "Created PartitionWorkFilter with 0 existing partitions and columns: [\"sample_set_id\", \"phenotype_id\", \"chrom\"]",
        "   'pop1': 30 samples",
        "   'pop2': 30 samples",
        "Loading covariates from: <tmp>/covariates.parquet",
        "Using 1 covariates: age",
        "Aligning covariates to 60 provided master sample IDs",
        "Using 1 covariates: age",
        "Reading covariate file: \"<tmp>/covariates.parquet\"",
        "Loaded columns: [\"person_id\", \"age\"]",
        "Aligning covariates to 60 master sample IDs",
        "Found 60 matching samples",
        "Aligned covariates DataFrame has shape: 60x3",
        "Phenotype availability over 3 phenotypes; phenotype scans opened: 1, kept across loads: 0 MiB (estimated)",
        "Multi-ancestry analysis mode: Configuring sample sets",
        "Using global CLI default for 'pop1': <tmp>/loco",
        "Using global CLI default for 'pop2': <tmp>/loco",
        "Effective LOCO chromosome scope: 1 chromosome(s) [\"chr1\"] (origin: genotype dataset metadata)",
        "Listing LOCO offsets under partitioned root: <tmp>/loco for ancestry 'pop1' (filtering: phenotypes=[\"qt_a\", \"qt_b\", \"qt_c\"], chromosomes=[\"chr1\"])",
        "   Using sample_set_id subdirectory: <tmp>/loco/sample_set_id=pop1",
        "      Found parquet: <tmp>/loco/sample_set_id=pop1/chrom=chr1/phenotype_id=qt_a/offsets.parquet (chrom=chr1, phenotype=qt_a)",
        "      Found parquet: <tmp>/loco/sample_set_id=pop1/chrom=chr1/phenotype_id=qt_b/offsets.parquet (chrom=chr1, phenotype=qt_b)",
        "      Found parquet: <tmp>/loco/sample_set_id=pop1/chrom=chr1/phenotype_id=qt_c/offsets.parquet (chrom=chr1, phenotype=qt_c)",
        "Found 3 parquet files in partitioned structure",
        "Listing LOCO offsets under partitioned root: <tmp>/loco for ancestry 'pop2' (filtering: phenotypes=[\"qt_a\", \"qt_b\", \"qt_c\"], chromosomes=[\"chr1\"])",
        "   Using sample_set_id subdirectory: <tmp>/loco/sample_set_id=pop2",
        "      Found parquet: <tmp>/loco/sample_set_id=pop2/chrom=chr1/phenotype_id=qt_a/offsets.parquet (chrom=chr1, phenotype=qt_a)",
        "      Found parquet: <tmp>/loco/sample_set_id=pop2/chrom=chr1/phenotype_id=qt_b/offsets.parquet (chrom=chr1, phenotype=qt_b)",
        "      Found parquet: <tmp>/loco/sample_set_id=pop2/chrom=chr1/phenotype_id=qt_c/offsets.parquet (chrom=chr1, phenotype=qt_c)",
        "Found 3 parquet files in partitioned structure",
        "LOCO on: 2 rooted sample set(s), 2 listed",
        "LOCO offsets set for streaming GWAS analysis",
        "Multi-ancestry sample sets configured successfully",
    ];
    assert_eq!(lines[..=end], expected, "{lines:#?}");
}

/// An invalid trait type is checked before a budget opens any input: with
/// a budget the run cannot meet, it is one failed run naming the trait,
/// and neither the genotype dataset nor its footers are read.
#[test]
fn an_invalid_trait_type_with_an_unmeetable_budget_is_one_failed_run() {
    use crate::log_census::{CensusGuard, NotedCall};

    let temp = tempfile::tempdir().unwrap();
    let mut config = three_phenotypes(temp.path());
    config.trait_type = Some("ordinal".to_string());
    config.phenotype_slicing = crate::run::PhenotypeSlicing::Budget(gib(0.01));
    let census = CensusGuard::install_info();
    census.reset();
    let message = {
        let _noted = NotedCall::enter().expect("installed census");
        execute_gwas_analysis(config.clone())
            .expect_err("an invalid trait type")
            .to_string()
    };
    assert!(
        message.contains("Invalid trait type 'ordinal'"),
        "{message}"
    );
    let written = sidecars(&config.output_path);
    assert_eq!(written.len(), 1, "{written:?}");
    assert_eq!(written[0]["status"], "failed");
    assert!(written[0].to_string().contains("ordinal"), "{}", written[0]);
    assert!(result_leaves(&config.output_path).is_empty());
    let lines = census.noted_lines();
    assert!(
        !lines
            .iter()
            .any(|line| line.contains("Sizing decoded blocks")
                || line.contains("sample IDs from genetic data")),
        "{lines:?}"
    );
}

/// `prepare_gwas_pipeline` reports an invalid trait type before it opens
/// a genotype dataset that does not exist.
#[test]
fn prepare_reports_an_invalid_trait_type_before_a_missing_genotype_dataset() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = three_phenotypes(temp.path());
    config.genetic_data_path = temp.path().join("absent.roar").display().to_string();
    config.trait_type = Some("ordinal".to_string());
    let Err(error) = super::prepare_gwas_pipeline(
        config,
        super::SharedRunHandles::default(),
        None,
        None,
        empiroar_storage::WriteMode::ErrorIfExists,
    ) else {
        panic!("prepared a run with an invalid trait type");
    };
    let message = error.to_string();
    assert!(
        message.contains("Invalid trait type 'ordinal'"),
        "{message}"
    );
}
