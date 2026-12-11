use std::collections::BTreeSet;
use std::path::Path;

use super::{execute_gwas_analysis, is_result_leaf, GwasConfig};
use crate::test_support::runnable_gwas_config_with_chroms;

fn config_requesting(dir: &Path, dataset: &[(&str, u32)], requested: &[&str]) -> GwasConfig {
    let mut config = runnable_gwas_config_with_chroms(dir, dataset);
    config.phenotype_plan =
        empiroar_core::PhenotypePlan::from_requested(Some(vec!["qt".to_string()]));
    config.chromosomes = requested.iter().map(|value| (*value).to_string()).collect();
    config
}

fn files_under(root: &Path) -> Vec<std::path::PathBuf> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else {
                files.push(path);
            }
        }
    }
    files
}

/// Chromosome partitions that hold at least one result leaf.
fn written_chromosomes(root: &Path) -> BTreeSet<String> {
    files_under(root)
        .iter()
        .filter(|path| is_result_leaf(root, path))
        .flat_map(|path| {
            path.components()
                .filter_map(|part| {
                    part.as_os_str()
                        .to_string_lossy()
                        .strip_prefix("chrom=")
                        .map(str::to_string)
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

fn set(values: &[&str]) -> BTreeSet<String> {
    values.iter().map(|value| (*value).to_string()).collect()
}

#[test]
fn bare_token_selects_the_prefixed_dataset_chromosome() {
    let temp = tempfile::tempdir().unwrap();
    let config = config_requesting(temp.path(), &[("chr1", 100), ("chr21", 500)], &["21"]);
    execute_gwas_analysis(config.clone()).expect("21 must resolve to chr21");
    assert_eq!(
        written_chromosomes(Path::new(&config.output_path)),
        set(&["chr21"])
    );
}

#[test]
fn mixed_spellings_select_every_named_chromosome() {
    let temp = tempfile::tempdir().unwrap();
    let config = config_requesting(
        temp.path(),
        &[("chr1", 100), ("chr21", 500), ("chr2", 900)],
        &["chr1", "21"],
    );
    execute_gwas_analysis(config.clone()).expect("chr1,21 must resolve against chr1,chr21");
    assert_eq!(
        written_chromosomes(Path::new(&config.output_path)),
        set(&["chr1", "chr21"])
    );
}

/// chr2 is requested next to a present chromosome: the run must refuse
/// rather than analyze chr1 alone, and must do so before writing any
/// result or staging file.
#[test]
fn absent_named_chromosome_is_refused_before_any_output() {
    let temp = tempfile::tempdir().unwrap();
    let config = config_requesting(
        temp.path(),
        &[("chr1", 100), ("chr21", 500)],
        &["chr1", "chr2"],
    );
    let error = execute_gwas_analysis(config.clone())
        .expect_err("a named chromosome absent from the dataset must be refused")
        .to_string();
    assert!(
        error.contains("--target-chromosomes")
            && error.contains("'chr2'")
            && error.contains("Dataset chromosomes: chr1, chr21"),
        "{error}"
    );
    let parquet: Vec<_> = files_under(temp.path())
        .into_iter()
        .filter(|path| path.extension().is_some_and(|ext| ext == "parquet"))
        .filter(|path| {
            path.starts_with(&config.output_path) || path.starts_with(&config.working_dir)
        })
        .collect();
    assert!(
        parquet.is_empty(),
        "no result file may be written: {parquet:?}"
    );
}

/// Respell `from` as `to` in the dataset's metadata, as a legacy dataset
/// with bare partition labels would carry it.
fn respell_dataset_chromosome(config: &GwasConfig, from: &str, to: &str) {
    let path = Path::new(&config.genetic_data_path).join("metadata.json");
    let mut metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for mapping in metadata["file_mappings"].as_array_mut().unwrap() {
        if mapping["chrom"] == from {
            mapping["chrom"] = to.into();
        }
    }
    std::fs::write(&path, serde_json::to_vec(&metadata).unwrap()).unwrap();
}

/// A request for `chr2` against a dataset that spells the chromosome `2`
/// would select only the exact label and miss the alias partitions.
#[test]
fn alias_spelling_present_in_the_dataset_is_refused() {
    let temp = tempfile::tempdir().unwrap();
    let config = config_requesting(temp.path(), &[("chr1", 100), ("chr2", 500)], &["chr2"]);
    respell_dataset_chromosome(&config, "chr2", "2");
    let error = execute_gwas_analysis(config)
        .expect_err("an alias partition of a requested chromosome must be refused")
        .to_string();
    assert!(
        error.contains("--target-chromosomes") && error.contains("not canonical: 2."),
        "{error}"
    );
}

#[test]
fn empty_request_refuses_a_legacy_dataset_before_any_output() {
    let temp = tempfile::tempdir().unwrap();
    let config = config_requesting(temp.path(), &[("chr1", 100), ("chr2", 500)], &[]);
    respell_dataset_chromosome(&config, "chr2", "2");
    let error = execute_gwas_analysis(config.clone())
        .expect_err("an all-chromosome request must refuse a non-canonical partition")
        .to_string();
    assert!(error.contains("not canonical: 2."), "{error}");
    assert!(written_chromosomes(Path::new(&config.output_path)).is_empty());
}
