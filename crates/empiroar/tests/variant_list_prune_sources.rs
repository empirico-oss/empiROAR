//! `pca --variants`, `grm --variants`, `variant-filter --variant-list`,
//! `gwas --variant-list`, and `wgr --variants` read an `ld-prune` output
//! root, or one `sample_set_id=` partition of it, through the CLI dispatch.
//!
//! The roots are written by a real `ld-prune` run over
//! `tests/loco_oracle/fixtures/cohort.roar` (2 chromosomes, 24 variants). A
//! root must select exactly what `cat chrom=*/prune.in` selects, and each run
//! sidecar must record where its list came from.
#![cfg(all(
    feature = "ld",
    feature = "pca",
    feature = "variant-filter",
    feature = "gwas",
    feature = "wgr"
))]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use arrow::array::{Array, Float64Array, StringArray};
use clap::Parser;
use empiroar::cli::Cli;
use empiroar::pca::{GRM_RUN, PCA_RUN};
use empiroar_runtime::run_metadata::read_run_metadata;
use empiroar_storage::LocalStorageBackend;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{json, Value};
use tempfile::TempDir;

const COHORT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/loco_oracle/fixtures/cohort.roar"
);
const PRUNE_RUN_ID: &str = "prune-cohort";

fn run(argv: &[&str]) -> Result<(), Box<dyn Error>> {
    // The run-log slot is process-wide; parallel tests would otherwise race
    // for it.
    let _session = empiroar_runtime::run_log::logging_test_lock();
    let argv: Vec<std::ffi::OsString> = std::iter::once("empiroar")
        .chain(argv.iter().copied())
        .map(Into::into)
        .collect();
    let cli = Cli::try_parse_from(argv)?;
    empiroar::cli::run(
        cli,
        &empiroar_settings::Sourced::new(1, empiroar_settings::Source::Explicit),
    )
}

fn path_str(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// `ld-prune --r2 0.2` over the cohort into `{dir}/{name}`; returns the root.
fn prune(dir: &Path, name: &str, extra: &[&str]) -> String {
    let root = path_str(&dir.join(name));
    let mut argv = vec![
        "ld-prune",
        "--genetic-data",
        COHORT,
        "-o",
        &root,
        "--r2",
        "0.2",
        "--run-id",
        PRUNE_RUN_ID,
    ];
    argv.extend_from_slice(extra);
    run(&argv).expect("ld-prune runs");
    root
}

/// The user's workaround: every `chrom=*/prune.in` of one partition,
/// concatenated in chromosome order.
fn concatenated(root: &str, sample_set: &str, dir: &Path) -> String {
    let partition = Path::new(root).join(format!("sample_set_id={sample_set}"));
    let mut chromosomes: Vec<PathBuf> = fs::read_dir(&partition)
        .expect("partition exists")
        .map(|entry| entry.expect("entry").path())
        .collect();
    chromosomes.sort();
    let mut body = String::new();
    for chromosome in &chromosomes {
        body.push_str(&fs::read_to_string(chromosome.join("prune.in")).expect("prune.in"));
    }
    let path = dir.join(format!("concat_{sample_set}.txt"));
    fs::write(&path, body).expect("write concatenated list");
    path_str(&path)
}

fn id_lines(path: &str) -> Vec<String> {
    fs::read_to_string(path)
        .expect("list")
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(str::to_string)
        .collect()
}

fn parquet_files(dir: &Path, needle: &str, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("readable") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            parquet_files(&path, needle, out);
        } else if path.extension().is_some_and(|ext| ext == "parquet")
            && path.to_string_lossy().contains(needle)
        {
            out.push(path);
        }
    }
    out.sort();
}

fn column<A: Array + Clone + 'static>(dir: &Path, needle: &str, name: &str) -> Vec<A> {
    let mut files = Vec::new();
    parquet_files(dir, needle, &mut files);
    assert!(!files.is_empty(), "no {needle} parquet under {dir:?}");
    let mut arrays = Vec::new();
    for file in files {
        let reader = ParquetRecordBatchReaderBuilder::try_new(fs::File::open(file).unwrap())
            .unwrap()
            .build()
            .unwrap();
        for batch in reader {
            let batch = batch.unwrap();
            let array = batch.column_by_name(name).expect("column");
            arrays.push(array.as_any().downcast_ref::<A>().unwrap().clone());
        }
    }
    arrays
}

/// The variant ids a variant-filter output holds, sorted.
fn written_variant_ids(dataset: &Path) -> Vec<String> {
    let mut ids: Vec<String> = column::<StringArray>(dataset, "", "genetic_entity_id")
        .iter()
        .flat_map(|array| array.iter().map(|id| id.unwrap().to_string()))
        .collect();
    ids.sort();
    ids
}

fn eigenvalues(output: &Path) -> Vec<f64> {
    column::<Float64Array>(output, "eigenvalues", "eigenvalue")
        .iter()
        .flat_map(|array| array.values().to_vec())
        .collect()
}

fn sidecar(root: &str, kind: empiroar_runtime::run_metadata::RunKind, run_id: &str) -> Value {
    read_run_metadata(&LocalStorageBackend::new(), root, kind, run_id).expect("sidecar")
}

fn digest(ids: &[String]) -> String {
    let sum = ids.iter().fold(0u64, |acc, id| {
        let hash = id.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        });
        acc.wrapping_add(hash)
    });
    format!("{sum:016x}")
}

#[test]
fn variant_filter_on_a_prune_root_keeps_what_the_concatenated_lists_keep() {
    let dir = TempDir::new().unwrap();
    let root = prune(dir.path(), "prune", &[]);
    let concat = concatenated(&root, "all_samples", dir.path());
    let expected = id_lines(&concat);
    assert_eq!(expected.len(), 21, "the issue's 24 -> 21 reproduction");

    let from_root = dir.path().join("vf_root");
    let from_file = dir.path().join("vf_file");
    for (output, list) in [(&from_root, root.as_str()), (&from_file, concat.as_str())] {
        run(&[
            "variant-filter",
            "-i",
            COHORT,
            "-o",
            &path_str(output),
            "--variant-list",
            list,
        ])
        .expect("variant-filter runs");
    }

    let mut sorted = expected.clone();
    sorted.sort();
    assert_eq!(written_variant_ids(&from_root), sorted);
    assert_eq!(written_variant_ids(&from_file), sorted);
    let catalog = |dataset: &Path| -> Value {
        serde_json::from_str(&fs::read_to_string(dataset.join("metadata.json")).unwrap()).unwrap()
    };
    let (root_catalog, file_catalog) = (catalog(&from_root), catalog(&from_file));
    assert_eq!(root_catalog["total_entity_count"], 21);
    assert_eq!(
        root_catalog["filter_provenance"]["variant_filter_stats"],
        file_catalog["filter_provenance"]["variant_filter_stats"]
    );
    assert_eq!(
        root_catalog["filter_provenance"]["variant_qc_criteria"]["variant_list_file"],
        json!(root),
        "the catalog keeps the value the user passed"
    );
}

#[test]
fn pca_on_a_prune_root_matches_the_concatenated_lists_and_records_the_source() {
    let dir = TempDir::new().unwrap();
    let root = prune(dir.path(), "prune", &[]);
    let concat = concatenated(&root, "all_samples", dir.path());
    let expected = id_lines(&concat);

    let pca = |name: &str, list: &str| -> (PathBuf, Value) {
        let output = dir.path().join(name);
        run(&[
            "pca",
            "--genetic-data",
            COHORT,
            "-o",
            &path_str(&output),
            "--variants",
            list,
            "--k",
            "2",
            "--solver",
            "randomized",
            "--run-id",
            name,
        ])
        .expect("pca runs");
        let doc = sidecar(&path_str(&output), PCA_RUN, name);
        (output, doc)
    };
    let (root_out, root_doc) = pca("pca_root", &root);
    let (file_out, file_doc) = pca("pca_file", &concat);

    assert_eq!(root_doc["status"], "ok");
    assert_eq!(
        root_doc["analysis_specific"]["summary"]["n_variants_used"],
        21
    );
    assert_eq!(
        root_doc["analysis_specific"]["summary"]["n_variants_used"],
        file_doc["analysis_specific"]["summary"]["n_variants_used"]
    );
    // Parallel reductions reorder floating-point sums run to run, so the two
    // runs agree to rounding rather than bit for bit.
    let (from_root, from_file) = (eigenvalues(&root_out), eigenvalues(&file_out));
    assert_eq!(from_root.len(), 2);
    for (a, b) in from_root.iter().zip(&from_file) {
        assert!((a - b).abs() <= 1e-9 * b.abs(), "eigenvalue {a} vs {b}");
    }

    let inputs = &root_doc["analysis_specific"]["inputs"];
    assert_eq!(inputs["variant_list_path"], json!(root));
    assert_eq!(inputs["variant_list_count"], 21);
    assert_eq!(
        inputs["variant_list_sources"],
        json!([{
            "kind": "prune_root",
            "path": root,
            "partition_sample_set_id": "all_samples",
            "owner_run_ids": [PRUNE_RUN_ID],
            "resolved_file_count": 2,
            "id_count": 21,
            "id_digest": digest(&expected),
        }])
    );
    let file_sources = &file_doc["analysis_specific"]["inputs"]["variant_list_sources"];
    assert_eq!(
        file_sources,
        &json!([{
            "kind": "file",
            "path": concat,
            "resolved_file_count": 1,
            "id_count": 21,
            "id_digest": digest(&expected),
        }])
    );
}

/// Two sample sets of 2,600 samples each.
fn two_sample_sets(dir: &Path) -> Vec<String> {
    let catalog: Value =
        serde_json::from_str(&fs::read_to_string(Path::new(COHORT).join("metadata.json")).unwrap())
            .unwrap();
    let samples: Vec<&str> = catalog["sample_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_str().unwrap())
        .collect();
    let (first, second) = samples.split_at(samples.len() / 2);
    let mut args = Vec::new();
    for (name, ids) in [("AFR", first), ("EUR", second)] {
        let path = dir.join(format!("{name}.txt"));
        fs::write(&path, ids.join("\n")).unwrap();
        args.push(format!("{name}={}", path_str(&path)));
    }
    args
}

#[test]
fn a_root_with_two_sample_sets_is_refused_and_its_partitions_resolve() {
    let dir = TempDir::new().unwrap();
    let sets = two_sample_sets(dir.path());
    let root = prune(
        dir.path(),
        "prune_multi",
        &["--sample-set", &sets[0], "--sample-set", &sets[1]],
    );
    let refusal = |flag: &str| {
        format!(
            "{flag} '{root}' has sample sets AFR, EUR. Pass one of: \
             {root}/sample_set_id=AFR, {root}/sample_set_id=EUR"
        )
    };

    let pca_out = dir.path().join("pca_ambiguous");
    let err = run(&[
        "pca",
        "--genetic-data",
        COHORT,
        "-o",
        &path_str(&pca_out),
        "--variants",
        &root,
    ])
    .expect_err("pca must refuse an ambiguous root");
    assert_eq!(err.to_string(), refusal("--variants"));
    assert!(
        !pca_out.join("metadata").exists(),
        "the refusal comes before the run session opens"
    );

    let grm_out = dir.path().join("grm_ambiguous");
    let err = run(&[
        "grm",
        "--genetic-data",
        COHORT,
        "-o",
        &path_str(&grm_out),
        "--variants",
        &root,
    ])
    .expect_err("grm must refuse an ambiguous root");
    assert_eq!(err.to_string(), refusal("--variants"));

    let vf_out = dir.path().join("vf_ambiguous");
    let err = run(&[
        "variant-filter",
        "-i",
        COHORT,
        "-o",
        &path_str(&vf_out),
        "--variant-list",
        &root,
    ])
    .expect_err("variant-filter must refuse an ambiguous root");
    assert_eq!(err.to_string(), refusal("--variant-list"));
    assert!(
        !vf_out.join("metadata.json").exists(),
        "the refusal comes before any dataset is written"
    );

    let (pheno, cov) = phenotype_and_covariates(dir.path());
    let gwas_out = dir.path().join("gwas_ambiguous");
    let err = run(&[
        "gwas",
        "--genetic-data",
        COHORT,
        "--phenotype-data",
        &pheno,
        "--phenotypes",
        "qt",
        "-o",
        &path_str(&gwas_out),
        "--variant-list",
        &root,
    ])
    .expect_err("gwas must refuse an ambiguous root");
    assert_eq!(err.to_string(), refusal("--variant-list"));

    let wgr_out = dir.path().join("wgr_ambiguous");
    let err = run(&[
        "wgr",
        "--genetic-data",
        COHORT,
        "--phenotype-data",
        &pheno,
        "--covariate-data",
        &cov,
        "--phenotypes",
        "qt",
        "-o",
        &path_str(&wgr_out),
        "--variants",
        &root,
    ])
    .expect_err("wgr must refuse an ambiguous root");
    assert_eq!(err.to_string(), refusal("--variants"));

    let partition = format!("{root}/sample_set_id=EUR");
    let expected = id_lines(&concatenated(&root, "EUR", dir.path()));
    let samples = sets[1].split_once('=').unwrap().1.to_string();
    let grm_output = path_str(&dir.path().join("grm_eur"));
    run(&[
        "grm",
        "--genetic-data",
        COHORT,
        "-o",
        &grm_output,
        "--sample-list",
        &samples,
        "--sample-set-id",
        "EUR",
        "--variants",
        &partition,
        "--compute-mode",
        "dense",
        "--min-maf",
        "0",
        "--run-id",
        "grm-eur",
    ])
    .expect("grm on one partition runs");
    let doc = sidecar(&grm_output, GRM_RUN, "grm-eur");
    assert_eq!(doc["status"], "ok");
    let inputs = &doc["analysis_specific"]["inputs"];
    assert_eq!(inputs["variant_list_path"], json!(partition));
    assert_eq!(inputs["variant_list_count"], expected.len());
    assert_eq!(
        inputs["variant_list_sources"],
        json!([{
            "kind": "prune_partition",
            "path": partition,
            "partition_sample_set_id": "EUR",
            "owner_run_ids": [PRUNE_RUN_ID],
            "resolved_file_count": 2,
            "id_count": expected.len(),
            "id_digest": digest(&expected),
        }])
    );
    assert_eq!(
        doc["analysis_specific"]["summary"]["m_markers"],
        expected.len(),
        "every listed variant is polymorphic in EUR and used"
    );
}

fn sample_ids() -> Vec<String> {
    let catalog: Value =
        serde_json::from_str(&fs::read_to_string(Path::new(COHORT).join("metadata.json")).unwrap())
            .unwrap();
    catalog["sample_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_str().unwrap().to_string())
        .collect()
}

fn phenotype_and_covariates(dir: &Path) -> (String, String) {
    use polars::prelude::*;

    let ids = sample_ids();
    let n = ids.len();
    let qt: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
    let pc1: Vec<f64> = (0..n).map(|i| (i % 5) as f64).collect();
    let pheno = dir.join("pheno.parquet");
    let cov = dir.join("cov.parquet");
    let mut phenotypes = df!("person_id" => ids.clone(), "qt" => qt).unwrap();
    let mut covariates = df!("person_id" => ids, "PC1" => pc1).unwrap();
    ParquetWriter::new(fs::File::create(&pheno).unwrap())
        .finish(&mut phenotypes)
        .unwrap();
    ParquetWriter::new(fs::File::create(&cov).unwrap())
        .finish(&mut covariates)
        .unwrap();
    (path_str(&pheno), path_str(&cov))
}

fn gwas_variant_ids(output: &Path) -> Vec<String> {
    let mut ids: Vec<String> = column::<StringArray>(output, "", "genetic_entity_id")
        .iter()
        .flat_map(|array| array.iter().map(|id| id.unwrap().to_string()))
        .collect();
    ids.sort();
    ids.dedup();
    ids
}

/// A prune root and the concatenation of its `prune.in` files select the same
/// GWAS variants and record the same digest.
#[test]
fn gwas_on_a_prune_root_matches_the_concatenated_list_and_records_the_source() {
    let dir = TempDir::new().unwrap();
    let root = prune(dir.path(), "prune", &[]);
    let concat = concatenated(&root, "all_samples", dir.path());
    let expected = id_lines(&concat);
    let (pheno, _) = phenotype_and_covariates(dir.path());

    let gwas = |name: &str, list: &str| -> (PathBuf, Value) {
        let output = dir.path().join(name);
        run(&[
            "gwas",
            "--genetic-data",
            COHORT,
            "--phenotype-data",
            &pheno,
            "--phenotypes",
            "qt",
            "-o",
            &path_str(&output),
            "--variant-list",
            list,
            "--run-id",
            name,
            "--threads",
            "1",
        ])
        .unwrap_or_else(|err| panic!("gwas runs: {err}"));
        (
            output.clone(),
            sidecar(&path_str(&output), empiroar::gwas::metadata::GWAS_RUN, name),
        )
    };
    let (root_out, root_doc) = gwas("gwas_root", &root);
    let (file_out, file_doc) = gwas("gwas_file", &concat);

    assert_eq!(root_doc["status"], "ok");
    let from_root = gwas_variant_ids(&root_out);
    let from_file = gwas_variant_ids(&file_out);
    assert_eq!(from_root, from_file);
    assert!(
        from_root.len() <= expected.len() && !from_root.is_empty(),
        "the list selected {} of {} ids",
        from_root.len(),
        expected.len()
    );
    let inputs = &root_doc["analysis_specific"]["inputs"];
    assert_eq!(
        inputs["variant_list_sources"],
        json!([{
            "analysis_sample_set_id": "all_samples",
            "kind": "prune_root",
            "path": root,
            "partition_sample_set_id": "all_samples",
            "owner_run_ids": [PRUNE_RUN_ID],
            "resolved_file_count": 2,
            "id_count": expected.len(),
            "id_digest": digest(&expected),
        }])
    );
    assert_eq!(
        file_doc["analysis_specific"]["inputs"]["variant_list_sources"][0]["kind"],
        "file"
    );
    assert_eq!(
        file_doc["analysis_specific"]["inputs"]["variant_list_sources"][0]["id_digest"],
        digest(&expected)
    );
}

/// WGR Level 0 on a prune root records the same source as the concatenated list.
#[test]
fn wgr_on_a_prune_root_records_the_source() {
    let dir = TempDir::new().unwrap();
    let root = prune(dir.path(), "prune", &[]);
    let concat = concatenated(&root, "all_samples", dir.path());
    let expected = id_lines(&concat);
    let (pheno, cov) = phenotype_and_covariates(dir.path());
    let output = dir.path().join("wgr");
    run(&[
        "wgr",
        "--genetic-data",
        COHORT,
        "--phenotype-data",
        &pheno,
        "--covariate-data",
        &cov,
        "--phenotypes",
        "qt",
        "-o",
        &path_str(&output),
        "--variants",
        &root,
        "--target-chromosomes",
        "chr1",
        "--run-id",
        "wgr-root",
        "--threads",
        "1",
    ])
    .expect("wgr runs");
    let doc = sidecar(
        &path_str(&output),
        empiroar::wgr::metadata::WGR_RUN,
        "wgr-root",
    );
    assert_eq!(doc["status"], "ok");
    let inputs = &doc["analysis_specific"]["inputs"];
    assert_eq!(
        inputs["variant_list_sources"],
        json!([{
            "analysis_sample_set_id": "all_samples",
            "kind": "prune_root",
            "path": root,
            "partition_sample_set_id": "all_samples",
            "owner_run_ids": [PRUNE_RUN_ID],
            "resolved_file_count": 2,
            "id_count": expected.len(),
            "id_digest": digest(&expected),
        }])
    );
}

/// One multi-set root named by both sample sets' overrides, and the entry
/// each set must record: its own partition, not the first set's.
struct SharedRootOverride {
    dir: TempDir,
    sets: Vec<String>,
    overrides: Vec<String>,
    expected: Value,
}

impl SharedRootOverride {
    fn new() -> Self {
        let dir = TempDir::new().unwrap();
        let sets = two_sample_sets(dir.path());
        let root = prune(
            dir.path(),
            "prune_multi",
            &["--sample-set", &sets[0], "--sample-set", &sets[1]],
        );
        let ids = |set: &str| id_lines(&concatenated(&root, set, dir.path()));
        let (afr, eur) = (ids("AFR"), ids("EUR"));
        assert_ne!(
            digest(&afr),
            digest(&eur),
            "the partitions must differ for a mix-up to be visible"
        );
        let entry = |set: &str, ids: &[String]| {
            json!({
                "analysis_sample_set_id": set,
                "kind": "prune_root",
                "path": root,
                "partition_sample_set_id": set,
                "owner_run_ids": [PRUNE_RUN_ID],
                "resolved_file_count": 2,
                "id_count": ids.len(),
                "id_digest": digest(ids),
            })
        };
        let expected = json!([entry("AFR", &afr), entry("EUR", &eur)]);
        let overrides = ["AFR", "EUR"]
            .iter()
            .flat_map(|set| {
                [
                    "--variant-list-override".to_string(),
                    format!("{set}={root}"),
                ]
            })
            .collect();
        Self {
            dir,
            sets,
            overrides,
            expected,
        }
    }

    fn argv<'a>(&'a self, head: &[&'a str]) -> Vec<&'a str> {
        let mut argv = head.to_vec();
        for set in &self.sets {
            argv.extend(["--sample-set", set.as_str()]);
        }
        argv.extend(self.overrides.iter().map(String::as_str));
        argv
    }
}

#[test]
fn gwas_overrides_naming_one_root_read_each_sample_sets_partition() {
    let case = SharedRootOverride::new();
    let (pheno, _) = phenotype_and_covariates(case.dir.path());
    let output = path_str(&case.dir.path().join("gwas_multi"));
    let argv = case.argv(&[
        "gwas",
        "--genetic-data",
        COHORT,
        "--phenotype-data",
        &pheno,
        "--phenotypes",
        "qt",
        "-o",
        &output,
        "--run-id",
        "gwas-multi",
        "--threads",
        "1",
    ]);
    run(&argv).unwrap_or_else(|err| panic!("gwas runs: {err}"));
    let doc = sidecar(&output, empiroar::gwas::metadata::GWAS_RUN, "gwas-multi");
    assert_eq!(doc["status"], "ok");
    assert_eq!(
        doc["analysis_specific"]["inputs"]["variant_list_sources"],
        case.expected
    );
}

#[test]
fn wgr_overrides_naming_one_root_read_each_sample_sets_partition() {
    let case = SharedRootOverride::new();
    let (pheno, cov) = phenotype_and_covariates(case.dir.path());
    let output = path_str(&case.dir.path().join("wgr_multi"));
    let argv = case.argv(&[
        "wgr",
        "--genetic-data",
        COHORT,
        "--phenotype-data",
        &pheno,
        "--covariate-data",
        &cov,
        "--phenotypes",
        "qt",
        "-o",
        &output,
        "--target-chromosomes",
        "chr1",
        "--run-id",
        "wgr-multi",
        "--threads",
        "1",
    ]);
    run(&argv).expect("wgr runs");
    let doc = sidecar(&output, empiroar::wgr::metadata::WGR_RUN, "wgr-multi");
    assert_eq!(doc["status"], "ok");
    assert_eq!(
        doc["analysis_specific"]["inputs"]["variant_list_sources"],
        case.expected
    );
}
