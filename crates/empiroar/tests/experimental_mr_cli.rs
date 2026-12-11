//! The `empiroar experimental mr` arc, from parsed args to written tables.
//!
//! # What this covers that the engine's own tests cannot
//!
//! `crates/empiroar-causal-inference/tests/causal_runner.rs` drives
//! `run_pairwise_mr` by constructing [`PairwiseMrInputs`] directly, which is the
//! right shape for pinning runner behaviour and says nothing about whether a CLI
//! can construct those inputs at all. Everything between a parsed `MrArgs` and the
//! runner is only exercised here: panel discovery from a GWAS root, the concrete
//! harmonizer and LD source, the trait-correlation read, and the pair policy.
//!
//! The Python end-to-end case launches the real binary through `subprocess` and is
//! the layer above this one; this file is what makes a failure attributable to the
//! mapping rather than to the process boundary.

#![cfg(feature = "causal-inference")]

use std::fs;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{ArrayRef, Float32Builder, Float64Builder, StringBuilder, UInt32Builder};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use clap::Parser;
use parquet::arrow::ArrowWriter;
use tempfile::TempDir;

use empiroar::cli::args::MrArgs;
use empiroar::cli::{Source, Sourced};
use empiroar::experimental::causal_inference::PairwiseMrSummary;

/// An explicit-tier resolved thread budget (the embed entry points take the
/// resolved `runtime.threads` shape).
fn budget(count: u32) -> Sourced<u32> {
    Sourced::new(count, Source::Explicit)
}

#[derive(Parser, Debug)]
struct MrTestCli {
    #[command(flatten)]
    a: MrArgs,
}

fn parse_mr(argv: &[&str]) -> MrArgs {
    let mut full = vec!["test"];
    full.extend_from_slice(argv);
    MrTestCli::parse_from(full).a
}

/// The embedder entry with `run_id` on the parsed args, as the Python binding sets it.
fn run_mr(
    args: &MrArgs,
    threads: u32,
    run_id: &str,
) -> Result<PairwiseMrSummary, Box<dyn std::error::Error>> {
    let mut args = args.clone();
    args.annotations.run_id = Some(run_id.to_string());
    empiroar::cli::run_mr(
        &args,
        &budget(threads),
        empiroar::cli::EmbedLogFlags::default(),
    )
}

/// A run refused while loading its inputs writes no result table, only its
/// `status=failed` sidecar. Dispatch also opens `{output}/logs/` for the run
/// log; that directory is not a result table.
fn assert_only_a_failed_sidecar(output: &Path, run_id: &str) -> serde_json::Value {
    let mut entries: Vec<String> = fs::read_dir(output)
        .expect("output root exists")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .to_string()
        })
        .filter(|name| name != "logs")
        .collect();
    entries.sort();
    assert_eq!(entries, ["metadata"], "no result table may be written");
    let sidecar = output
        .join("metadata")
        .join(format!("causal_pairwise_mr__{run_id}.jsonl"));
    let doc: serde_json::Value =
        serde_json::from_str(fs::read_to_string(&sidecar).expect("failed sidecar").trim())
            .expect("parseable sidecar");
    assert_eq!(doc["status"], "failed");
    assert_eq!(doc["run_id"], run_id);
    doc
}

#[test]
fn append_skip_existing_is_refused_before_loading_invalid_cli_inputs() {
    let dir = TempDir::new().expect("temp dir");
    let malformed = dir.path().join("malformed.parquet");
    fs::write(&malformed, b"not parquet").expect("malformed input");
    for (index, input) in [dir.path().join("missing-gwas"), malformed]
        .iter()
        .enumerate()
    {
        let output = dir.path().join(format!("out-{index}"));
        let args = parse_mr(&[
            "--gwas-results",
            input.to_str().expect("utf8"),
            "-o",
            output.to_str().expect("utf8"),
            "--sample-set-id",
            "all",
            "--write-mode",
            "append-skip-existing",
        ]);
        let err = run_mr(&args, 2, &format!("mr-skip-{index}"))
            .expect_err("unsupported mode must precede missing or malformed input errors");
        assert_eq!(
            err.to_string(),
            "experimental mr: --write-mode append-skip-existing is not supported for the \
             pairwise MR tables; supported: error-if-exists, overwrite"
        );
        // Generic dispatch may open its ordinary run log before engine entry;
        // MR itself must not open a session or create result/staging directories.
        if output.exists() {
            for entry in fs::read_dir(&output).expect("output entries") {
                assert_eq!(entry.expect("entry").file_name(), "logs");
            }
        }
    }
}

/// One GWAS fixture row. Only the columns the reader canonicalizes from are varied.
///
/// `alleles` is `(effect, other)` when the file should carry the allele
/// columns. `None` is an older file, which the reader falls back from.
struct Row {
    variant_id: &'static str,
    position: u32,
    beta: f32,
    alleles: Option<(Option<&'static str>, Option<&'static str>)>,
}

/// Write `<root>/sample_set_id=all/phenotype_id=<trait>/chrom=1/part-0.parquet`,
/// with the partition columns absent from the file body exactly as the real GWAS
/// writer leaves them — so this exercises the reader's path recovery rather than a
/// convenience the real layout does not offer.
fn write_gwas_leaf(root: &Path, trait_id: &str, rows: &[Row]) {
    use empiroar_sumstats::columns::gwas;

    let with_alleles = rows.iter().any(|row| row.alleles.is_some());
    let mut fields: Vec<Field> = gwas::LOAD_PROJECTION
        .iter()
        .map(|column| {
            let data_type = match column.name {
                gwas::GENETIC_ENTITY_ID | gwas::REGRESSION_TYPE => DataType::Utf8,
                gwas::P_VALUE => DataType::Float64,
                gwas::BETA | gwas::STANDARD_ERROR => DataType::Float32,
                _ => DataType::UInt32,
            };
            Field::new(column.name, data_type, true)
        })
        .collect();
    if with_alleles {
        for column in gwas::ALLELE_PROJECTION {
            fields.push(Field::new(column.name, column.data_type.clone(), true));
        }
    }
    let schema = Arc::new(Schema::new(fields));

    let mut columns: Vec<ArrayRef> = Vec::new();
    for column in gwas::LOAD_PROJECTION.iter() {
        match column.name {
            gwas::GENETIC_ENTITY_ID => {
                let mut b = StringBuilder::new();
                rows.iter().for_each(|r| b.append_value(r.variant_id));
                columns.push(Arc::new(b.finish()));
            }
            gwas::REGRESSION_TYPE => {
                let mut b = StringBuilder::new();
                rows.iter().for_each(|_| b.append_value("linear"));
                columns.push(Arc::new(b.finish()));
            }
            gwas::P_VALUE => {
                let mut b = Float64Builder::new();
                // Below the default 5e-8 discovery threshold, so every variant is a
                // candidate instrument.
                rows.iter().for_each(|_| b.append_value(1e-12));
                columns.push(Arc::new(b.finish()));
            }
            gwas::BETA => {
                let mut b = Float32Builder::new();
                rows.iter().for_each(|r| b.append_value(r.beta));
                columns.push(Arc::new(b.finish()));
            }
            gwas::STANDARD_ERROR => {
                let mut b = Float32Builder::new();
                rows.iter().for_each(|_| b.append_value(0.01));
                columns.push(Arc::new(b.finish()));
            }
            gwas::POSITION => {
                let mut b = UInt32Builder::new();
                rows.iter().for_each(|r| b.append_value(r.position));
                columns.push(Arc::new(b.finish()));
            }
            gwas::N_SAMPLES => {
                let mut b = UInt32Builder::new();
                rows.iter().for_each(|_| b.append_value(10_000));
                columns.push(Arc::new(b.finish()));
            }
            gwas::N_ALT_ALLELES => {
                let mut b = UInt32Builder::new();
                rows.iter().for_each(|_| b.append_value(4_000));
                columns.push(Arc::new(b.finish()));
            }
            gwas::N_REF_ALLELES => {
                let mut b = UInt32Builder::new();
                rows.iter().for_each(|_| b.append_value(16_000));
                columns.push(Arc::new(b.finish()));
            }
            _ => {
                let mut b = UInt32Builder::new();
                rows.iter().for_each(|_| b.append_value(0));
                columns.push(Arc::new(b.finish()));
            }
        }
    }
    if with_alleles {
        let mut effect = StringBuilder::new();
        let mut other = StringBuilder::new();
        for row in rows {
            let (effect_allele, other_allele) = row.alleles.unwrap_or((None, None));
            effect.append_option(effect_allele);
            other.append_option(other_allele);
        }
        columns.push(Arc::new(effect.finish()));
        columns.push(Arc::new(other.finish()));
    }

    let batch = RecordBatch::try_new(schema.clone(), columns).expect("fixture batch");
    let dir = root
        .join("sample_set_id=all")
        .join(format!("phenotype_id={trait_id}"))
        .join("chrom=1");
    fs::create_dir_all(&dir).expect("fixture directory");
    let file = fs::File::create(dir.join("part-0.parquet")).expect("fixture file");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("fixture writer");
    writer.write(&batch).expect("fixture batch writes");
    writer.close().expect("fixture parquet closes");
}

/// Two traits sharing three variants at an exact 2:1 effect ratio, so the IVW-FE
/// estimate of `exposure -> outcome` is 0.5 and an allele or orientation mistake
/// cannot pass unnoticed.
fn two_trait_tree(root: &Path) {
    write_gwas_leaf(
        root,
        "exposure",
        &[
            Row {
                variant_id: "1:100:A:G",
                position: 100,
                beta: 0.20,
                alleles: None,
            },
            Row {
                variant_id: "1:200:C:T",
                position: 200,
                beta: 0.40,
                alleles: None,
            },
            Row {
                variant_id: "1:300:A:G",
                position: 300,
                beta: 0.10,
                alleles: None,
            },
        ],
    );
    write_gwas_leaf(
        root,
        "outcome",
        &[
            Row {
                variant_id: "1:100:A:G",
                position: 100,
                beta: 0.10,
                alleles: None,
            },
            Row {
                variant_id: "1:200:C:T",
                position: 200,
                beta: 0.20,
                alleles: None,
            },
            Row {
                variant_id: "1:300:A:G",
                position: 300,
                beta: 0.05,
                alleles: None,
            },
        ],
    );
}

/// Count `.parquet` files under a directory tree.
fn parquet_files(root: &Path) -> Vec<std::path::PathBuf> {
    let mut found = Vec::new();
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
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

/// Read `(exposure_id, beta)` from an `mr_results` outcome partition.
///
/// The estimate is worth asserting through this path and not only in the engine's
/// tests: the harmonizer is constructed *here*, and a misconfigured one produces a
/// plausible wrong beta while every count stays correct.
fn mr_result_betas(partition_dir: &Path) -> Vec<(String, Option<f64>)> {
    use arrow::array::{Array, AsArray};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let mut found = Vec::new();
    for path in parquet_files(partition_dir) {
        let file = fs::File::open(&path).expect("result parquet opens");
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .expect("parquet metadata")
            .build()
            .expect("parquet reader");
        for batch in reader {
            let batch = batch.expect("batch reads");
            let exposures = batch
                .column_by_name("exposure_id")
                .expect("exposure_id column")
                .as_string::<i32>()
                .iter()
                .map(|v| v.expect("exposure id is not null").to_string())
                .collect::<Vec<_>>();
            let betas = batch
                .column_by_name("beta")
                .expect("beta column")
                .as_primitive::<arrow::datatypes::Float64Type>();
            for (index, exposure) in exposures.into_iter().enumerate() {
                found.push((
                    exposure,
                    if betas.is_null(index) {
                        None
                    } else {
                        Some(betas.value(index))
                    },
                ));
            }
        }
    }
    found
}

/// The headline: a run driven entirely through the CLI mapping writes the stage's
/// tables, with the panel discovered from the tree rather than enumerated.
#[test]
fn a_run_through_the_cli_mapping_discovers_the_panel_and_writes_the_stage_tables() {
    let dir = TempDir::new().expect("temp dir");
    let gwas_root = dir.path().join("gwas");
    two_trait_tree(&gwas_root);
    let output = dir.path().join("out");

    let args = parse_mr(&[
        "--gwas-results",
        gwas_root.to_str().expect("utf8"),
        "-o",
        output.to_str().expect("utf8"),
        "--sample-set-id",
        "all",
    ]);

    let summary = run_mr(&args, 2, "test-run").expect("the run succeeds");

    // Two traits, full grid, diagonal skipped: exposure->outcome and outcome->exposure.
    assert_eq!(summary.counts.estimates, 2, "{summary:?}");

    // The two tables the *pairwise* stage writes — `tables::PAIRWISE`. Not three:
    // `causal_network` belongs to the network stage, and a pairwise run leaving an
    // empty directory for a table it cannot write is what per-stage table sets exist
    // to prevent.
    for table in ["mr_results", "mr_instruments"] {
        let table_dir = output.join(table);
        assert!(table_dir.is_dir(), "{table} directory should exist");
        assert!(
            !parquet_files(&table_dir).is_empty(),
            "{table} should contain parquet"
        );
    }
    assert!(
        !output.join("causal_network").exists(),
        "the pairwise stage must not create a directory for the network stage's table"
    );

    // All three tables partition on the outcome alone, so the directory count is
    // O(K) in traits and not O(K²) in pairs. This is the write-amplification
    // regression guard restated at the CLI level.
    let outcome_dirs: Vec<_> = fs::read_dir(output.join("mr_instruments"))
        .expect("mr_instruments readable")
        .flatten()
        .filter(|e| e.path().is_dir())
        .collect();
    assert_eq!(
        outcome_dirs.len(),
        2,
        "one directory per outcome, not per pair"
    );

    // The fixture's outcome betas are exactly half its exposure betas at every
    // shared variant, so IVW-FE for exposure -> outcome is 0.5 and the reciprocal
    // direction is 2.0. An allele flip or a transposed pair would move these.
    let onto_outcome = mr_result_betas(&output.join("mr_results/outcome_id=outcome"));
    assert_eq!(onto_outcome.len(), 1, "{onto_outcome:?}");
    assert_eq!(onto_outcome[0].0, "exposure");
    let beta = onto_outcome[0].1.expect("an estimate was produced");
    assert!((beta - 0.5).abs() < 1e-9, "expected 0.5, got {beta}");

    let onto_exposure = mr_result_betas(&output.join("mr_results/outcome_id=exposure"));
    let reciprocal = onto_exposure[0].1.expect("an estimate was produced");
    assert!(
        (reciprocal - 2.0).abs() < 1e-9,
        "expected 2.0, got {reciprocal}"
    );
}

/// An RSID-keyed tree has no alleles in the id. The allele columns are what
/// make it harmonizable, and the IVW beta is the check that they were used.
#[test]
fn an_rsid_keyed_gwas_tree_is_harmonized_through_the_cli() {
    let dir = TempDir::new().expect("temp dir");
    let gwas_root = dir.path().join("gwas");
    let alleles = [
        (Some("G"), Some("A")),
        (Some("T"), Some("C")),
        (Some("G"), Some("A")),
    ];
    write_gwas_leaf(
        &gwas_root,
        "exposure",
        &[
            Row {
                variant_id: "rs1",
                position: 100,
                beta: 0.20,
                alleles: Some(alleles[0]),
            },
            Row {
                variant_id: "rs2",
                position: 200,
                beta: 0.40,
                alleles: Some(alleles[1]),
            },
            Row {
                variant_id: "rs3",
                position: 300,
                beta: 0.10,
                alleles: Some(alleles[2]),
            },
        ],
    );
    write_gwas_leaf(
        &gwas_root,
        "outcome",
        &[
            Row {
                variant_id: "rs1",
                position: 100,
                beta: 0.10,
                alleles: Some(alleles[0]),
            },
            Row {
                variant_id: "rs2",
                position: 200,
                beta: 0.20,
                alleles: Some(alleles[1]),
            },
            Row {
                variant_id: "rs3",
                position: 300,
                beta: 0.05,
                alleles: Some(alleles[2]),
            },
        ],
    );
    let output = dir.path().join("out");

    let args = parse_mr(&[
        "--gwas-results",
        gwas_root.to_str().expect("utf8"),
        "-o",
        output.to_str().expect("utf8"),
        "--sample-set-id",
        "all",
    ]);

    let summary = run_mr(&args, 2, "rsid-run").expect("an RSID tree harmonizes");
    assert_eq!(summary.counts.estimates, 2, "{summary:?}");

    let onto_outcome = mr_result_betas(&output.join("mr_results/outcome_id=outcome"));
    assert_eq!(onto_outcome.len(), 1, "{onto_outcome:?}");
    let beta = onto_outcome[0].1.expect("an estimate was produced");
    assert!((beta - 0.5).abs() < 1e-9, "expected 0.5, got {beta}");
}

/// The native tool-execution marker for `mr` — the PyO3-free contract
/// `Tool.run` dispatches through. The run id bound on the annotations before
/// dispatch is the one the engine stamps on the metadata sidecar, whose
/// envelope carries the run's accounting. The marker must also reach the
/// same engine path the CLI mapping does: the estimate count here is the one
/// the headline test above asserts.
#[test]
fn the_native_mr_marker_stamps_the_bound_id_on_the_sidecar() {
    use empiroar::cli::tool_execution::{Mr, ToolExecution};

    let dir = TempDir::new().expect("temp dir");
    let gwas_root = dir.path().join("gwas");
    two_trait_tree(&gwas_root);
    let output = dir.path().join("out");

    let mut args = parse_mr(&[
        "--gwas-results",
        gwas_root.to_str().expect("utf8"),
        "-o",
        output.to_str().expect("utf8"),
        "--sample-set-id",
        "all",
    ]);
    args.annotations.run_id = Some("native-marker-run".to_string());

    // The run-log slot is process-wide. Parallel tests in this binary also
    // open a session through `run_mr`.
    let _session = empiroar_runtime::run_log::logging_test_lock();
    Mr::execute(args, &budget(2), empiroar::cli::EmbedLogFlags::default())
        .expect("the marker drives the same engine path as the CLI mapping");

    let sidecar = output
        .join("metadata")
        .join("causal_pairwise_mr__native-marker-run.jsonl");
    let doc: serde_json::Value = serde_json::from_str(
        fs::read_to_string(&sidecar)
            .expect("the sidecar carries the assigned id")
            .trim(),
    )
    .expect("parseable sidecar");
    assert_eq!(doc["run_id"], "native-marker-run");
    assert_eq!(doc["analysis_specific"]["counts"]["estimates"], 2);
}

/// The trait selection is honoured and fixes the panel, so a subset run fits only
/// the pairs it named.
#[test]
fn an_explicit_trait_selection_bounds_the_panel() {
    let dir = TempDir::new().expect("temp dir");
    let gwas_root = dir.path().join("gwas");
    two_trait_tree(&gwas_root);
    write_gwas_leaf(
        &gwas_root,
        "bystander",
        &[Row {
            variant_id: "1:100:A:G",
            position: 100,
            beta: 0.9,
            alleles: None,
        }],
    );
    let output = dir.path().join("out");

    let args = parse_mr(&[
        "--gwas-results",
        gwas_root.to_str().expect("utf8"),
        "-o",
        output.to_str().expect("utf8"),
        "--sample-set-id",
        "all",
        "--traits",
        "exposure,outcome",
    ]);

    let summary = run_mr(&args, 2, "subset-run").expect("the run succeeds");
    // Three traits exist; only the two named are a panel, so 2 ordered pairs not 6.
    assert_eq!(summary.counts.estimates, 2, "{summary:?}");
    assert!(
        !output.join("mr_results/outcome_id=bystander").exists(),
        "a trait outside the selection must not appear in the output"
    );
}

/// A named trait that is not in the tree fails before any pair work, naming what
/// was missing — the operator mistake this is most likely to be.
#[test]
fn a_trait_absent_from_the_tree_fails_before_any_work() {
    let dir = TempDir::new().expect("temp dir");
    let gwas_root = dir.path().join("gwas");
    two_trait_tree(&gwas_root);
    let output = dir.path().join("out");

    let args = parse_mr(&[
        "--gwas-results",
        gwas_root.to_str().expect("utf8"),
        "-o",
        output.to_str().expect("utf8"),
        "--sample-set-id",
        "all",
        "--traits",
        "exposure,not_a_trait",
        "--description",
        "unresolvable panel",
    ]);

    let err = run_mr(&args, 1, "missing-run").expect_err("must reject");
    assert!(err.to_string().contains("not_a_trait"), "{err}");
    let doc = assert_only_a_failed_sidecar(&output, "missing-run");
    assert_eq!(doc["description"], "unresolvable panel");
}

/// The screen reaches the run through `--trait-correlation`, and a floor above the
/// supplied correlation declines every pair — which is what proves the matrix is
/// actually consulted rather than merely read.
#[test]
fn a_trait_correlation_floor_declines_pairs_through_the_cli() {
    let dir = TempDir::new().expect("temp dir");
    let gwas_root = dir.path().join("gwas");
    two_trait_tree(&gwas_root);

    // P states the pair at 0.10; the floor asks for 0.50.
    let p_path = dir.path().join("p.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("trait_a", DataType::Utf8, true),
        Field::new("trait_b", DataType::Utf8, true),
        Field::new("correlation", DataType::Float64, true),
    ]));
    let mut a = StringBuilder::new();
    let mut b = StringBuilder::new();
    let mut r = Float64Builder::new();
    a.append_value("exposure");
    b.append_value("outcome");
    r.append_value(0.10);
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(a.finish()) as ArrayRef,
            Arc::new(b.finish()),
            Arc::new(r.finish()),
        ],
    )
    .expect("fixture batch");
    let file = fs::File::create(&p_path).expect("fixture file");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("writer");
    writer.write(&batch).expect("writes");
    writer.close().expect("closes");

    let output = dir.path().join("out");
    let args = parse_mr(&[
        "--gwas-results",
        gwas_root.to_str().expect("utf8"),
        "-o",
        output.to_str().expect("utf8"),
        "--sample-set-id",
        "all",
        "--trait-correlation",
        p_path.to_str().expect("utf8"),
        "--trait-correlation-floor",
        "0.5",
    ]);

    let summary = run_mr(&args, 1, "screened-run").expect("the run succeeds");
    assert_eq!(
        summary.counts.estimates, 0,
        "a floor above the supplied correlation declines every pair: {summary:?}"
    );
    assert_eq!(
        summary.counts.declined, 2,
        "declines must be counted, not silently dropped: {summary:?}"
    );
}

/// Writes the fixture tree to `EMPIROAR_MR_FIXTURE_OUT` and exits, so a human (or a
/// later Python e2e case) can drive the real binary against it. Ignored by default:
/// it is a fixture generator, not an assertion.
#[test]
#[ignore]
fn write_fixture_tree_for_manual_binary_runs() {
    let out = std::env::var("EMPIROAR_MR_FIXTURE_OUT")
        .expect("set EMPIROAR_MR_FIXTURE_OUT to the directory to write");
    two_trait_tree(Path::new(&out));
    println!("wrote GWAS fixture to {out}");
}

/// The facade re-export resolves, not just the boundary crate's own.
///
/// `empiroar::experimental::causal_inference` is one `pub use` in `empiroar/src/lib.rs`
/// gated on the internal `_experimental-boundary` marker, and nothing else in the
/// workspace touches that path: `cli_config_tests` imports
/// `empiroar_experimental::causal_inference::*` (the crate directly), and the tests
/// above go through `empiroar::cli`. So the gate could regress -- wrong feature name,
/// or a prototype feature that forgets to enable the marker -- while the boundary
/// crate itself still wires up fine and every other test still passes.
///
/// Resolving a constant through the facade path is the assertion; if the gate breaks
/// this does not compile.
#[test]
fn the_facade_re_export_reaches_the_prototype() {
    let stages = empiroar::experimental::causal_inference::ALL_STAGES;
    assert!(
        !stages.is_empty(),
        "the pairwise-MR stage should be reachable as empiroar::experimental::causal_inference"
    );
}

/// Write a `(exposure_id, variant_id)` allowlist parquet and return its path.
fn write_allowlist(dir: &Path, entries: &[(&str, &str)]) -> std::path::PathBuf {
    let schema = Arc::new(Schema::new(vec![
        Field::new("exposure_id", DataType::Utf8, false),
        Field::new("variant_id", DataType::Utf8, false),
    ]));
    let mut exposures = StringBuilder::new();
    let mut variants = StringBuilder::new();
    for (exposure, variant) in entries {
        exposures.append_value(exposure);
        variants.append_value(variant);
    }
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(exposures.finish()) as ArrayRef,
            Arc::new(variants.finish()) as ArrayRef,
        ],
    )
    .expect("fixture batch");

    fs::create_dir_all(dir).expect("fixture directory");
    let path = dir.join("allowlist.parquet");
    let file = fs::File::create(&path).expect("fixture file");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("fixture writer");
    writer.write(&batch).expect("fixture batch writes");
    writer.close().expect("fixture parquet closes");
    path
}

/// A tree whose two variants imply *different* Wald ratios, so which instruments
/// survived is readable from the estimate.
///
/// `two_trait_tree`'s uniform 2:1 ratio cannot serve here: every subset of it estimates
/// 0.5, so an allowlist that silently did nothing would produce the expected number.
fn divergent_ratio_tree(root: &Path) {
    write_gwas_leaf(
        root,
        "exposure",
        &[
            Row {
                variant_id: "1:100:A:G",
                position: 100,
                beta: 0.10,
                alleles: None,
            },
            Row {
                variant_id: "1:200:C:T",
                position: 200,
                beta: 0.10,
                alleles: None,
            },
        ],
    );
    write_gwas_leaf(
        root,
        "outcome",
        &[
            Row {
                variant_id: "1:100:A:G",
                position: 100,
                beta: 0.05,
                alleles: None,
            },
            Row {
                variant_id: "1:200:C:T",
                position: 200,
                beta: 0.40,
                alleles: None,
            },
        ],
    );
}

/// The allowlist's effect, through the real CLI mapping: the fit uses the one variant
/// named and its estimate is that variant's own ratio.
///
/// Also covers the coverage rule's scope. The panel holds two traits but the policy
/// puts only `exposure` on the exposure axis, and the allowlist mentions only
/// `exposure` — so coverage is satisfied by the *plan's* exposures rather than the
/// whole panel, which is what stops an `--exposures` run from having to name entries
/// for traits it never fits.
#[cfg(feature = "causal-inference")]
#[test]
fn an_instrument_allowlist_narrows_the_fit_through_the_cli() {
    let dir = TempDir::new().expect("temp dir");
    let gwas_root = dir.path().join("gwas");
    divergent_ratio_tree(&gwas_root);

    // Unrestricted first, as the control: both variants, so the estimate is neither
    // variant's ratio.
    let unrestricted_output = dir.path().join("out-all");
    let args = parse_mr(&[
        "--gwas-results",
        gwas_root.to_str().expect("utf8"),
        "-o",
        unrestricted_output.to_str().expect("utf8"),
        "--sample-set-id",
        "all",
        "--exposures",
        "exposure",
        "--outcomes",
        "outcome",
    ]);
    run_mr(&args, 2, "control-run").expect("the control run succeeds");
    let control = mr_result_betas(&unrestricted_output.join("mr_results/outcome_id=outcome"));
    let control_beta = control[0].1.expect("an estimate was produced");
    assert!(
        (control_beta - 0.5).abs() > 1e-6 && (control_beta - 4.0).abs() > 1e-6,
        "the two-instrument fit must sit between the two ratios, got {control_beta}"
    );

    // Then the same run restricted to the first variant, whose ratio is 0.05/0.10.
    let allowlist = write_allowlist(&dir.path().join("lists"), &[("exposure", "1:100:A:G")]);
    let restricted_output = dir.path().join("out-allowlisted");
    let args = parse_mr(&[
        "--gwas-results",
        gwas_root.to_str().expect("utf8"),
        "-o",
        restricted_output.to_str().expect("utf8"),
        "--sample-set-id",
        "all",
        "--exposures",
        "exposure",
        "--outcomes",
        "outcome",
        "--instrument-allowlist",
        allowlist.to_str().expect("utf8"),
        "--instrument-p-threshold",
        "5e-8",
    ]);
    let summary = run_mr(&args, 2, "allowlist-run").expect("the allowlisted run succeeds");
    assert_eq!(summary.counts.estimates, 1, "{summary:?}");

    let restricted = mr_result_betas(&restricted_output.join("mr_results/outcome_id=outcome"));
    assert_eq!(restricted.len(), 1, "{restricted:?}");
    let beta = restricted[0].1.expect("an estimate was produced");
    assert!(
        (beta - 0.5).abs() < 1e-9,
        "the allowlisted variant's own ratio, not the two-instrument fit: got {beta}"
    );

    // The sidecar carries the provenance a reader needs to tell this run from the
    // control without re-deriving it from the rows.
    let sidecar = fs::read_to_string(
        restricted_output.join("metadata/causal_pairwise_mr__allowlist-run.jsonl"),
    )
    .expect("sidecar exists");
    let metadata: serde_json::Value =
        serde_json::from_str(sidecar.trim()).expect("parseable sidecar");
    let recorded = &metadata["analysis_specific"]["inputs"]["instrument_allowlist"];
    assert_eq!(recorded["n_entries"], 1, "{recorded}");
    assert_eq!(recorded["matches"]["variants_matched"], 1, "{recorded}");
}

/// A stale allowlist fails before the tree is read, naming what it does not cover —
/// the alternative being a run that quietly fits fewer pairs than were asked for.
#[cfg(feature = "causal-inference")]
#[test]
fn an_allowlist_that_misses_a_planned_exposure_fails_before_any_work() {
    let dir = TempDir::new().expect("temp dir");
    let gwas_root = dir.path().join("gwas");
    divergent_ratio_tree(&gwas_root);
    let output = dir.path().join("out");

    // A full grid, so both traits are exposures; the allowlist names one.
    let allowlist = write_allowlist(&dir.path().join("lists"), &[("exposure", "1:100:A:G")]);
    let args = parse_mr(&[
        "--gwas-results",
        gwas_root.to_str().expect("utf8"),
        "-o",
        output.to_str().expect("utf8"),
        "--sample-set-id",
        "all",
        "--instrument-allowlist",
        allowlist.to_str().expect("utf8"),
        "--instrument-p-threshold",
        "5e-8",
    ]);
    let err = run_mr(&args, 2, "stale-run").expect_err("an uncovered exposure axis is refused");
    let rendered = err.to_string();
    assert!(rendered.contains("outcome"), "{rendered}");
    assert!(rendered.contains("1 of 2"), "{rendered}");
    assert_only_a_failed_sidecar(&output, "stale-run");
}

/// The variant-id spelling trap, end to end. Every id is a legal CPRA and coverage is
/// complete, so nothing earlier can catch it — and a run that wrote two empty tables
/// and exited zero is exactly the outcome this check exists to replace.
#[cfg(feature = "causal-inference")]
#[test]
fn an_allowlist_spelled_for_another_tree_fails_rather_than_writing_nothing() {
    let dir = TempDir::new().expect("temp dir");
    let gwas_root = dir.path().join("gwas");
    divergent_ratio_tree(&gwas_root);
    let output = dir.path().join("out");

    // The tree spells its variants without the `chr` prefix.
    let allowlist = write_allowlist(
        &dir.path().join("lists"),
        &[("exposure", "chr1:100:A:G"), ("outcome", "chr1:100:A:G")],
    );
    let args = parse_mr(&[
        "--gwas-results",
        gwas_root.to_str().expect("utf8"),
        "-o",
        output.to_str().expect("utf8"),
        "--sample-set-id",
        "all",
        "--instrument-allowlist",
        allowlist.to_str().expect("utf8"),
        "--instrument-p-threshold",
        "5e-8",
    ]);
    let err = run_mr(&args, 2, "mismatch-run").expect_err("a whole-panel mismatch is a failed run");
    let rendered = err.to_string();
    assert!(rendered.contains("no exposure matched"), "{rendered}");
    assert!(rendered.contains("chr"), "{rendered}");
}
