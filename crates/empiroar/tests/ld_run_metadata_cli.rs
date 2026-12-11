//! Run-metadata lifecycle of `ld`, `ld-prune`, and `ld-clump` through the CLI
//! dispatch, on a PLINK fixture converted to roar in the test.
//!
//! LD has no result write mode, so each sidecar is error-if-exists: a rerun
//! with the same `--run-id` must fail before any result file is rewritten,
//! and a failure after the id is assigned must leave `status=failed`.
#![cfg(all(feature = "ld", feature = "convert"))]

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use clap::Parser;
use empiroar::cli::Cli;
use empiroar_ld::run_metadata::{LD_CLUMP_RUN, LD_PRUNE_RUN, LD_RUN};
use empiroar_runtime::run_metadata::{read_run_metadata, RunKind};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tempfile::TempDir;

const SAMPLES: usize = 40;
const VARIANTS: usize = 30;
const BLOCK: usize = 5;

struct Fixture {
    dir: TempDir,
    roar: String,
    assoc: String,
}

impl Fixture {
    fn path(&self, name: &str) -> String {
        self.dir.path().join(name).to_string_lossy().into_owned()
    }
}

fn run(argv: &[&str]) -> Result<(), Box<dyn Error>> {
    // The run-log slot is process-wide. Parallel tests in this binary would
    // otherwise lose the open and write no `{root}/logs/` file.
    let _session = empiroar_runtime::run_log::logging_test_lock();
    let argv: Vec<std::ffi::OsString> = std::iter::once("empiroar")
        .chain(argv.iter().copied())
        .map(Into::into)
        .collect();
    let mut cli = Cli::try_parse_from(argv.iter().cloned())?;
    // Mirrors `prepare_run_from_argv`, so the sidecar's parameter provenance
    // sees which flags were passed.
    empiroar::cli::attach_ld_occurrences(&mut cli, &argv);
    empiroar::cli::run(
        cli,
        &empiroar_settings::Sourced::new(1, empiroar_settings::Source::Explicit),
    )
}

/// Blocks of `BLOCK` variants share a base genotype; later variants in a block
/// re-draw more samples, so pairs span a range of r² and the kept set moves
/// with the prune threshold.
fn genotypes() -> Vec<[u8; SAMPLES]> {
    let mut rng = StdRng::seed_from_u64(7);
    let mut base = [0u8; SAMPLES];
    (0..VARIANTS)
        .map(|v| {
            if v % BLOCK == 0 {
                base.iter_mut().for_each(|g| *g = rng.gen_range(0..3));
            }
            let mut row = base;
            let redraw = 0.12 * (v % BLOCK) as f64;
            for g in row.iter_mut() {
                if rng.gen_bool(redraw) {
                    *g = rng.gen_range(0..3);
                }
            }
            row
        })
        .collect()
}

fn position(v: usize) -> usize {
    1000 + 100 * v
}

fn write_plink(dir: &Path) {
    let bim: String = (0..VARIANTS)
        .map(|v| {
            let pos = position(v);
            format!("1\t1:{pos}:A:G\t0\t{pos}\tG\tA\n")
        })
        .collect();
    let fam: String = (0..SAMPLES)
        .map(|s| format!("S{s}\tS{s}\t0\t0\t1\t-9\n"))
        .collect();
    let mut bed = vec![0x6c, 0x1b, 0x01];
    for row in genotypes() {
        for chunk in row.chunks(4) {
            let byte = chunk.iter().enumerate().fold(0u8, |acc, (i, g)| {
                let code = match g {
                    0 => 0b00,
                    1 => 0b10,
                    _ => 0b11,
                };
                acc | (code << (2 * i))
            });
            bed.push(byte);
        }
    }
    fs::write(dir.join("toy.bim"), bim).unwrap();
    fs::write(dir.join("toy.fam"), fam).unwrap();
    fs::write(dir.join("toy.bed"), bed).unwrap();
}

fn write_assoc(path: &str) {
    let rows: String = (0..VARIANTS)
        .map(|v| {
            let pos = position(v);
            let p = 10f64.powi(-((1 + (v * 7) % 9) as i32));
            format!("1:{pos}:A:G\t1\t{pos}\t{p:e}\n")
        })
        .collect();
    fs::write(path, format!("SNP\tCHR\tBP\tP\n{rows}")).unwrap();
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    write_plink(dir.path());
    let prefix = |ext: &str| {
        dir.path()
            .join(format!("toy.{ext}"))
            .to_string_lossy()
            .into_owned()
    };
    let roar = prefix("roar");
    run(&[
        "convert",
        "--bed",
        &prefix("bed"),
        "--bim",
        &prefix("bim"),
        "--fam",
        &prefix("fam"),
        "--output",
        &roar,
    ])
    .expect("convert fixture");
    let assoc = prefix("assoc");
    write_assoc(&assoc);
    Fixture { dir, roar, assoc }
}

fn prune(fx: &Fixture, output: &str, r2: &str, extra: &[&str]) -> Result<(), Box<dyn Error>> {
    let argv = [
        "ld-prune",
        "--genetic-data",
        &fx.roar,
        "--output",
        output,
        "--r2",
        r2,
    ];
    run(&[&argv[..], extra].concat())
}

fn report(fx: &Fixture, output: &str, r2: &str, extra: &[&str]) -> Result<(), Box<dyn Error>> {
    let argv = [
        "ld",
        "--genetic-data",
        &fx.roar,
        "--output",
        output,
        "--r2",
        r2,
    ];
    run(&[&argv[..], extra].concat())
}

fn clump(fx: &Fixture, output: &str, r2: &str, extra: &[&str]) -> Result<(), Box<dyn Error>> {
    let argv = [
        "ld-clump",
        "--genetic-data",
        &fx.roar,
        "--assoc",
        &fx.assoc,
        "--clump-chrom-field",
        "CHR",
        "--clump-pos-field",
        "BP",
        "--output",
        output,
        "--r2",
        r2,
    ];
    run(&[&argv[..], extra].concat())
}

/// Every result and sidecar file under `root`, with its bytes and mtime.
///
/// `{root}/logs/` is the run log. A refused rerun appends the terminal error
/// there after the collision check, so that directory is not part of the
/// "results unchanged" snapshot.
fn snapshot(root: &Path) -> BTreeMap<PathBuf, (Vec<u8>, SystemTime)> {
    let mut files = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if dir == root && path.file_name().and_then(|name| name.to_str()) == Some("logs") {
                continue;
            }
            if path.is_dir() {
                stack.push(path);
            } else {
                let mtime = fs::metadata(&path).unwrap().modified().unwrap();
                files.insert(path.clone(), (fs::read(&path).unwrap(), mtime));
            }
        }
    }
    files
}

fn sidecar(root: &str, kind: RunKind, run_id: &str) -> serde_json::Value {
    // Local roots are setup-free: no storage policy is needed.
    let storage = empiroar_storage::create_storage_backend(root).unwrap();
    read_run_metadata(storage.as_ref(), root, kind, run_id).unwrap()
}

fn assert_refused_as_existing(result: Result<(), Box<dyn Error>>) {
    let err = result
        .expect_err("a repeated --run-id must fail")
        .to_string();
    assert!(err.contains("already exists"), "{err}");
}

#[test]
fn prune_rerun_with_the_same_run_id_fails_before_prune_in_changes() {
    let fx = fixture();
    let out = fx.path("prune");
    prune(&fx, &out, "0.5", &["--run-id", "p1"]).unwrap();
    let before = snapshot(Path::new(&out));

    let other = fx.path("prune-other");
    prune(&fx, &other, "0.05", &[]).unwrap();
    let kept = |dir: &str| {
        fs::read(
            Path::new(dir)
                .join("sample_set_id=all_samples")
                .join("chrom=chr1")
                .join("prune.in"),
        )
        .unwrap()
    };
    assert_ne!(
        kept(&out),
        kept(&other),
        "fixture must make r2 change the kept set"
    );

    assert_refused_as_existing(prune(&fx, &out, "0.05", &["--run-id", "p1"]));
    assert_eq!(snapshot(Path::new(&out)), before);
    assert_eq!(
        sidecar(&out, LD_PRUNE_RUN, "p1")["analysis_specific"]["parameters"]["r2_threshold"],
        0.5
    );
}

#[test]
fn report_rerun_with_the_same_run_id_fails_before_the_parquet_changes() {
    let fx = fixture();
    let dir = fx.path("report");
    let pairs = format!("{dir}/pairs.parquet");
    report(&fx, &pairs, "0.2", &["--run-id", "r1"]).unwrap();
    assert!(
        Path::new(&pairs).is_file(),
        "a single-file report stays a parquet file"
    );
    assert!(
        Path::new(&dir)
            .join("logs")
            .join("ld_run__r1.log")
            .is_file(),
        "the run log is written beside the parquet, under the metadata root"
    );
    let before = snapshot(Path::new(&dir));

    assert_refused_as_existing(report(&fx, &pairs, "0.6", &["--run-id", "r1"]));
    assert_eq!(snapshot(Path::new(&dir)), before);
}

#[test]
fn clump_rerun_with_the_same_run_id_fails_before_clump_outputs_change() {
    let fx = fixture();
    let out = fx.path("clump");
    clump(&fx, &out, "0.5", &["--run-id", "c1"]).unwrap();
    let before = snapshot(Path::new(&out));
    assert!(
        before.len() > 1,
        "clump must write results beside the sidecar"
    );

    assert_refused_as_existing(clump(&fx, &out, "0.05", &["--run-id", "c1"]));
    assert_eq!(snapshot(Path::new(&out)), before);
}

#[test]
fn prune_with_a_missing_include_samples_file_writes_a_failed_sidecar() {
    let fx = fixture();
    let out = fx.path("prune");
    let missing = fx.path("missing-ids.txt");
    let annotations = ["--description", "d", "--tags", "a,b"];
    let result = prune(
        &fx,
        &out,
        "0.5",
        &[
            &["--include-samples", &missing, "--run-id", "x"][..],
            &annotations,
        ]
        .concat(),
    );
    assert!(result.unwrap_err().to_string().contains("missing-ids.txt"));

    let doc = sidecar(&out, LD_PRUNE_RUN, "x");
    assert_eq!(doc["status"], "failed");
    assert_eq!(doc["run_id"], "x");
    assert_eq!(doc["description"], "d");
    assert_eq!(doc["tags"], serde_json::json!(["a", "b"]));
    assert_eq!(
        doc["analysis_specific"]["parameters"]["sample_subset"],
        serde_json::json!({ "path": missing })
    );
}

#[test]
fn prune_success_records_the_include_samples_count_it_loaded() {
    let fx = fixture();
    let out = fx.path("prune");
    let ids = fx.path("ids.txt");
    let listed: String = (0..25).map(|s| format!("S{s}\n")).collect();
    fs::write(&ids, format!("# LD reference\n{listed}\n")).unwrap();
    prune(
        &fx,
        &out,
        "0.5",
        &["--include-samples", &ids, "--run-id", "k"],
    )
    .unwrap();

    let doc = sidecar(&out, LD_PRUNE_RUN, "k");
    assert_eq!(doc["status"], "ok");
    assert_eq!(
        doc["analysis_specific"]["parameters"]["sample_subset"],
        serde_json::json!({ "path": ids, "count": 25 })
    );
    assert_eq!(
        doc["analysis_specific"]["sample_sets"][0]["sample_count_for_ld"],
        25
    );
}

/// The per-chromosome stats row records the three files this run actually
/// wrote, relative to the envelope's `output_root`, in the default
/// (error-if-exists) write mode.
#[test]
fn prune_records_output_root_relative_receipts_for_written_partitions() {
    let fx = fixture();
    let out = fx.path("prune");
    prune(&fx, &out, "0.5", &["--run-id", "r"]).unwrap();

    let doc = sidecar(&out, LD_PRUNE_RUN, "r");
    let stats = &doc["analysis_specific"]["sample_sets"][0]["per_chromosome"][0][1];
    assert_eq!(
        stats["prune_in_path"],
        "sample_set_id=all_samples/chrom=chr1/prune.in"
    );
    assert_eq!(
        stats["prune_out_path"],
        "sample_set_id=all_samples/chrom=chr1/prune.out"
    );
    assert_eq!(
        stats["clusters_path"],
        "sample_set_id=all_samples/chrom=chr1/clusters.tsv"
    );
    // Each receipt joined onto the recorded output root is a real file.
    for key in ["prune_in_path", "prune_out_path", "clusters_path"] {
        let joined = Path::new(&out).join(stats[key].as_str().unwrap());
        assert!(joined.is_file(), "{key} -> {}", joined.display());
    }
}

/// `--write-mode append-naive` no longer parses: both historical
/// spellings fail in clap's value parser with the generic invalid-value
/// error, which lists the three surviving modes. The refusal is at parse, so
/// no run id is assigned, no sidecar is opened, and nothing is written.
#[test]
fn append_naive_write_mode_fails_at_parse_without_creating_output() {
    let fx = fixture();
    let out = fx.path("prune");

    for spelling in ["append-naive", "appendnaive"] {
        let err = prune(
            &fx,
            &out,
            "0.5",
            &["--write-mode", spelling, "--run-id", "n1"],
        )
        .expect_err("append-naive must fail at parse");
        let rendered = err.to_string();
        assert!(
            rendered.contains(&format!("Invalid write mode: '{spelling}'")),
            "{spelling}: {rendered}"
        );
        for mode in ["error-if-exists", "overwrite", "append-skip-existing"] {
            assert!(
                rendered.contains(mode),
                "{spelling}: the error must list {mode}: {rendered}"
            );
        }
    }

    assert!(
        !Path::new(&out).exists(),
        "a parse-level refusal must not create the output root"
    );
}

#[test]
fn report_failure_after_id_assignment_writes_a_failed_sidecar() {
    let fx = fixture();
    let dir = fx.path("report");
    let missing = fx.path("missing.roar");
    let argv = [
        "ld",
        "--genetic-data",
        &missing,
        "--output",
        &format!("{dir}/pairs.parquet"),
        "--r2",
        "0.2",
        "--run-id",
        "r-failed",
        "--tags",
        "t",
    ];
    run(&argv).unwrap_err();

    let doc = sidecar(&dir, LD_RUN, "r-failed");
    assert_eq!(doc["status"], "failed");
    assert_eq!(doc["run_id"], "r-failed");
    assert_eq!(doc["tags"], serde_json::json!(["t"]));
    assert_eq!(
        doc["analysis_specific"]["inputs"]["genetic_data_path"],
        missing
    );
    assert!(doc["analysis_specific"].get("summary").is_none());
}

#[test]
fn clump_failure_after_id_assignment_writes_a_failed_sidecar_from_its_arguments() {
    let fx = fixture();
    let out = fx.path("clump");
    let ids = fx.path("ids.txt");
    fs::write(&ids, "S1\nS2\n").unwrap();
    let missing = fx.path("missing.roar");
    let argv = [
        "ld-clump",
        "--genetic-data",
        &missing,
        "--assoc",
        &fx.assoc,
        "--output",
        &out,
        "--include-samples",
        &ids,
        "--target-chromosomes",
        "21,22",
        "--clump-p1",
        "1e-4",
        "--r2",
        "0.5",
        "--run-id",
        "clump-fail",
        "--description",
        "d",
    ];
    run(&argv).unwrap_err();

    let doc = sidecar(&out, LD_CLUMP_RUN, "clump-fail");
    assert_eq!(doc["status"], "failed");
    assert_eq!(doc["run_id"], "clump-fail");
    assert_eq!(doc["description"], "d");
    let payload = &doc["analysis_specific"];
    assert_eq!(
        payload["inputs"]["pvalue_source"],
        format!("assoc:{}", fx.assoc)
    );
    assert_eq!(payload["parameters"]["clump_p1"], 1e-4);
    assert_eq!(
        payload["parameters"]["target_chromosomes"],
        serde_json::json!(["chr21", "chr22"])
    );
    assert_eq!(
        payload["parameters"]["sample_subset"],
        serde_json::json!({ "path": ids })
    );
    assert!(payload["units"].as_array().unwrap().is_empty());
}

/// Result files under `root`, excluding the run sidecar and log directories.
fn result_files(root: &str) -> Vec<PathBuf> {
    if !Path::new(root).exists() {
        return Vec::new();
    }
    snapshot(Path::new(root))
        .into_keys()
        .filter(|path| {
            let relative = path.strip_prefix(root).unwrap();
            relative.components().next().map(|c| c.as_os_str()) != Some("metadata".as_ref())
        })
        .collect()
}

const ABSENT_CHROMOSOME: &str =
    "--target-chromosomes: 'chr2' is not in the dataset. Dataset chromosomes: chr1.";

/// The fixture dataset holds only `chr1`, so a bare `1` must select it and a
/// named chromosome the dataset lacks must be refused before any result is
/// written.
#[test]
fn prune_resolves_a_bare_chromosome_and_refuses_an_absent_one() {
    let fx = fixture();
    let out = fx.path("prune");
    prune(&fx, &out, "0.5", &["--target-chromosomes", "1"]).unwrap();
    assert!(Path::new(&out)
        .join("sample_set_id=all_samples/chrom=chr1/prune.in")
        .is_file());

    let refused = fx.path("prune-refused");
    let err = prune(&fx, &refused, "0.5", &["--target-chromosomes", "chr2"]).unwrap_err();
    assert_eq!(err.to_string(), ABSENT_CHROMOSOME);
    assert!(
        result_files(&refused).is_empty(),
        "{:?}",
        result_files(&refused)
    );
}

#[test]
fn report_resolves_a_bare_chromosome_and_refuses_an_absent_one() {
    let fx = fixture();
    let out = fx.path("pairs");
    let sharded = ["--partition-shard-rows", "1000", "--target-chromosomes"];
    report(&fx, &out, "0.5", &[&sharded[..], &["1"]].concat()).unwrap();
    assert!(result_files(&out)
        .iter()
        .all(|path| path.to_string_lossy().contains("chrom=chr1")));
    assert!(!result_files(&out).is_empty());

    let refused = fx.path("pairs-refused");
    let skip = ["--write-mode", "append-skip-existing"];
    let err = report(
        &fx,
        &refused,
        "0.5",
        &[&sharded[..], &["chr2"], &skip[..]].concat(),
    )
    .unwrap_err();
    assert_eq!(err.to_string(), ABSENT_CHROMOSOME);
    assert!(
        result_files(&refused).is_empty(),
        "{:?}",
        result_files(&refused)
    );
}

#[test]
fn clump_resolves_a_bare_chromosome_and_refuses_an_absent_one() {
    let fx = fixture();
    let out = fx.path("clump");
    clump(&fx, &out, "0.5", &["--target-chromosomes", "1"]).unwrap();
    assert!(!result_files(&out).is_empty());

    let refused = fx.path("clump-refused");
    let err = clump(&fx, &refused, "0.5", &["--target-chromosomes", "chr2"]).unwrap_err();
    assert_eq!(err.to_string(), ABSENT_CHROMOSOME);
    assert!(
        result_files(&refused).is_empty(),
        "{:?}",
        result_files(&refused)
    );
}

fn resolution_entry<'a>(doc: &'a serde_json::Value, name: &str) -> &'a serde_json::Value {
    doc["parameter_resolution"]
        .as_array()
        .expect("parameter_resolution")
        .iter()
        .find(|entry| entry["name"] == name)
        .unwrap_or_else(|| panic!("no parameter_resolution entry {name}"))
}

/// `prune.in`, `prune.out`, and `clusters.tsv` under one prune output root.
fn prune_result_bytes(root: &str) -> BTreeMap<PathBuf, Vec<u8>> {
    result_files(root)
        .into_iter()
        .filter(|path| {
            matches!(
                path.file_name().and_then(|name| name.to_str()),
                Some("prune.in" | "prune.out" | "clusters.tsv")
            )
        })
        .map(|path| {
            let bytes = fs::read(&path).unwrap();
            let relative = path.strip_prefix(root).unwrap().to_path_buf();
            (relative, bytes)
        })
        .collect()
}

/// With no mode flags, ld-prune runs the greedy engine with the
/// exact r² bound skip, and records both as defaults. The unflagged kept set
/// matches an explicit `--prune-mode parallel` run, including when the only
/// chromosome is selected with `--target-chromosomes`.
#[test]
fn prune_defaults_to_greedy_with_exact_r2_bound_skip() {
    let fx = fixture();
    let out = fx.path("prune");
    prune(&fx, &out, "0.5", &["--run-id", "d"]).unwrap();

    let doc = sidecar(&out, LD_PRUNE_RUN, "d");
    let parameters = &doc["analysis_specific"]["parameters"];
    assert_eq!(parameters["prune_mode"], "greedy");
    assert_eq!(parameters["r2_bound_skip"], "exact");
    assert_eq!(
        doc["analysis_specific"]["sample_sets"][0]["prune_mode"],
        "greedy"
    );
    for name in ["prune_mode", "r2_bound_skip"] {
        assert_eq!(resolution_entry(&doc, name)["origin"], "default", "{name}");
    }

    let parallel = fx.path("prune-parallel");
    prune(&fx, &parallel, "0.5", &["--prune-mode", "parallel"]).unwrap();
    let default_files = prune_result_bytes(&out);
    assert_eq!(default_files, prune_result_bytes(&parallel));
    assert!(default_files.keys().any(|path| path.ends_with("prune.in")));
    assert!(default_files.keys().any(|path| path.ends_with("prune.out")));
    assert!(default_files
        .keys()
        .any(|path| path.ends_with("clusters.tsv")));

    let targeted = fx.path("prune-targeted");
    prune(
        &fx,
        &targeted,
        "0.5",
        &["--target-chromosomes", "1", "--run-id", "t"],
    )
    .unwrap();
    let targeted_parallel = fx.path("prune-targeted-parallel");
    prune(
        &fx,
        &targeted_parallel,
        "0.5",
        &["--prune-mode", "parallel", "--target-chromosomes", "1"],
    )
    .unwrap();
    assert_eq!(
        prune_result_bytes(&targeted),
        prune_result_bytes(&targeted_parallel)
    );
    assert_eq!(
        sidecar(&targeted, LD_PRUNE_RUN, "t")["analysis_specific"]["parameters"]["prune_mode"],
        "greedy"
    );
}

/// The old disable flag named a provenance parent that had no
/// report entry, so all three commands failed before doing any work.
/// `--r2-bound-skip` is recorded under its own name with the requested mode.
#[test]
fn r2_bound_skip_runs_and_is_recorded_explicitly_for_every_ld_command() {
    let fx = fixture();
    for mode in ["off", "fast"] {
        let flag = ["--r2-bound-skip", mode, "--run-id", mode];

        let dir = fx.path(&format!("report_{mode}"));
        report(&fx, &format!("{dir}/pairs.parquet"), "0.2", &flag).unwrap();
        let out_prune = fx.path(&format!("prune_{mode}"));
        prune(&fx, &out_prune, "0.5", &flag).unwrap();
        let out_clump = fx.path(&format!("clump_{mode}"));
        clump(&fx, &out_clump, "0.5", &flag).unwrap();

        for (doc, command) in [
            (sidecar(&dir, LD_RUN, mode), "ld"),
            (sidecar(&out_prune, LD_PRUNE_RUN, mode), "ld-prune"),
            (sidecar(&out_clump, LD_CLUMP_RUN, mode), "ld-clump"),
        ] {
            assert_eq!(doc["status"], "ok", "{command} {mode}");
            assert_eq!(
                doc["analysis_specific"]["parameters"]["r2_bound_skip"], mode,
                "{command} {mode}"
            );
            let entry = resolution_entry(&doc, "r2_bound_skip");
            assert_eq!(entry["origin"], "explicit", "{command} {mode}");
            assert_eq!(entry["source"], "cli", "{command} {mode}");
        }
    }
}
