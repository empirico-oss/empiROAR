//! A run tests each phenotype against the trait type WGR recorded fitting
//! its LOCO offsets as, and refuses offsets from the other model.

use std::path::{Path, PathBuf};

use empiroar_runtime::run_metadata::RunId;
use polars::prelude::*;

use super::{execute_gwas_analysis, is_result_leaf, GwasConfig};
use crate::test_support::{
    alternating_cases, runnable_gwas_config_with_chroms, write_phenotype_columns,
};

/// Auto-detect loads `bt` as binary and `qt` as quantitative.
const BT: &str = "bt";
const QT: &str = "qt";
const SAMPLE_SETS: [&str; 2] = ["pop1", "pop2"];
const SAMPLES_PER_SET: usize = 30;

/// What one phenotype's offsets files hold in `trait_type`.
#[derive(Clone, Copy)]
enum Recorded<'a> {
    NoColumn,
    Null,
    Value(&'a str),
}

/// `<dir>/loco/sample_set_id=<set>/chrom=chr1/phenotype_id=<id>/part-0.parquet`
/// for both sample sets, covering every sample of the set.
fn write_loco_root(dir: &Path, phenotypes: &[(&str, Recorded<'_>)]) -> PathBuf {
    let root = dir.join("loco");
    for set in SAMPLE_SETS {
        write_set_offsets(&root, set, phenotypes);
    }
    root
}

/// `set`'s offsets of `phenotypes` under `root`, covering every sample of
/// the set.
fn write_set_offsets(root: &Path, set: &str, phenotypes: &[(&str, Recorded<'_>)]) {
    let set_index = SAMPLE_SETS
        .iter()
        .position(|known| *known == set)
        .expect("a fixture sample set");
    let ids: Vec<String> = (0..SAMPLES_PER_SET)
        .map(|i| format!("S{}", set_index * SAMPLES_PER_SET + i))
        .collect();
    for (phenotype, recorded) in phenotypes {
        let leaf = root
            .join(format!("sample_set_id={set}"))
            .join("chrom=chr1")
            .join(format!("phenotype_id={phenotype}"));
        std::fs::create_dir_all(&leaf).unwrap();
        let offsets: Vec<f64> = (0..ids.len()).map(|i| 0.05 * (i % 5) as f64).collect();
        let mut frame = df!("sample_id" => ids.clone(), "loco_offset" => offsets).unwrap();
        let column = match recorded {
            Recorded::NoColumn => None,
            Recorded::Null => Some(vec![None::<&str>; ids.len()]),
            Recorded::Value(value) => Some(vec![Some(*value); ids.len()]),
        };
        if let Some(values) = column {
            frame
                .with_column(Column::new("trait_type".into(), values))
                .unwrap();
        }
        ParquetWriter::new(std::fs::File::create(leaf.join("part-0.parquet")).unwrap())
            .finish(&mut frame)
            .unwrap();
    }
}

/// `qt` and `bt` over both sample sets, auto-detected, against offsets
/// recording `recorded_qt` and `recorded_bt`.
fn config(
    dir: &Path,
    run_id: &str,
    recorded_qt: Recorded<'_>,
    recorded_bt: Recorded<'_>,
) -> GwasConfig {
    let mut config = runnable_gwas_config_with_chroms(dir, &[("chr1", 100)]);
    let qt: Vec<f64> = (0..2 * SAMPLES_PER_SET)
        .map(|i| (i % 3) as f64 * 0.7 + ((i * 7) % 11) as f64 * 0.1)
        .collect();
    write_phenotype_columns(&config, &[(QT, qt), (BT, alternating_cases())]);
    config.phenotype_plan =
        empiroar_core::PhenotypePlan::from_requested(Some(vec![QT.to_string(), BT.to_string()]));
    let root = write_loco_root(dir, &[(QT, recorded_qt), (BT, recorded_bt)]);
    config.loco_root_config = crate::loco_offset_repo::LocoRootConfig::default()
        .with_global_default(root.to_string_lossy().into_owned());
    config.annotations.run_id = Some(RunId::parse(run_id).unwrap());
    config
}

/// The `(sample_set_id, phenotype_id)` pairs with a written result leaf.
fn result_pairs(config: &GwasConfig) -> Vec<(String, String)> {
    let root = Path::new(&config.output_path);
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
                let segment = |key: &str| {
                    path.components()
                        .filter_map(|component| component.as_os_str().to_str())
                        .find_map(|component| component.strip_prefix(key))
                        .unwrap_or_default()
                        .to_string()
                };
                out.push((segment("sample_set_id="), segment("phenotype_id=")));
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

fn assert_tests_every_pair(config: &GwasConfig) {
    let pairs = result_pairs(config);
    for set in SAMPLE_SETS {
        for phenotype in [QT, BT] {
            assert!(
                pairs.contains(&(set.to_string(), phenotype.to_string())),
                "{set}/{phenotype} must be tested: {pairs:?}"
            );
        }
    }
}

#[test]
fn offsets_recorded_as_the_tested_type_are_used() {
    let temp = tempfile::tempdir().unwrap();
    let config = config(
        temp.path(),
        "trait-type-match",
        Recorded::Value("quantitative"),
        Recorded::Value("binary"),
    );
    execute_gwas_analysis(config.clone())
        .unwrap_or_else(|error| panic!("matching trait types must run: {error}"));
    assert_tests_every_pair(&config);
}

#[test]
fn offsets_with_no_recorded_type_are_used_unchecked() {
    let temp = tempfile::tempdir().unwrap();
    let config = config(
        temp.path(),
        "trait-type-unknown",
        Recorded::NoColumn,
        Recorded::Null,
    );
    execute_gwas_analysis(config.clone())
        .unwrap_or_else(|error| panic!("offsets with no recorded type must run: {error}"));
    assert_tests_every_pair(&config);
}

#[test]
fn a_quantitative_phenotype_with_binary_offsets_fails_the_run() {
    let temp = tempfile::tempdir().unwrap();
    let config = config(
        temp.path(),
        "trait-type-qt-on-binary",
        Recorded::Value("binary"),
        Recorded::Value("binary"),
    );
    let error = execute_gwas_analysis(config.clone())
        .expect_err("binary offsets cannot adjust a quantitative test")
        .to_string();
    for expected in [
        "gwas loaded phenotype 'qt' for sample set 'pop1' as quantitative",
        "wgr fitted its LOCO offsets under",
        "as binary, so the offsets come from a different model",
        "Give wgr and gwas the same trait type (--trait-type, or trait_type= from Python), \
         or rerun wgr for this phenotype",
    ] {
        assert!(error.contains(expected), "missing {expected:?} in: {error}");
    }
    assert!(result_pairs(&config).is_empty(), "nothing is scored");
}

#[test]
fn a_binary_phenotype_with_quantitative_offsets_fails_the_run() {
    let temp = tempfile::tempdir().unwrap();
    let config = config(
        temp.path(),
        "trait-type-bt-on-quantitative",
        Recorded::Value("quantitative"),
        Recorded::Value("quantitative"),
    );
    let error = execute_gwas_analysis(config.clone())
        .expect_err("quantitative offsets cannot adjust a binary test")
        .to_string();
    for expected in [
        "gwas loaded phenotype 'bt' for sample set 'pop1' as binary",
        "as quantitative, so the offsets come from a different model",
        "--trait-type",
    ] {
        assert!(error.contains(expected), "missing {expected:?} in: {error}");
    }
    assert!(result_pairs(&config).is_empty(), "nothing is scored");
}

#[test]
fn an_offsets_file_with_an_unknown_type_fails_the_run_naming_the_file() {
    let temp = tempfile::tempdir().unwrap();
    let config = config(
        temp.path(),
        "trait-type-invalid",
        Recorded::Value("continuous"),
        Recorded::Value("binary"),
    );
    let error = execute_gwas_analysis(config)
        .expect_err("a type WGR never writes is refused")
        .to_string();
    let file = Path::new("chrom=chr1")
        .join("phenotype_id=qt")
        .join("part-0.parquet");
    assert!(
        error.contains(&file.display().to_string()),
        "the file is named: {error}"
    );
    assert!(
        error.contains("'continuous' is not a trait type"),
        "{error}"
    );
}

/// Every phenotype's loaded type is known before the first slice, and so is
/// every recorded type, so a mismatch in the later of two one-phenotype
/// slices fails the run before the earlier slice writes a partition.
#[test]
fn a_mismatch_in_a_later_slice_fails_before_any_partition_is_written() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = config(
        temp.path(),
        "trait-type-later-slice",
        Recorded::Value("quantitative"),
        Recorded::Value("quantitative"),
    );
    config.phenotype_slicing = crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(1));
    let error = execute_gwas_analysis(config.clone())
        .expect_err("the later slice's binary phenotype has quantitative offsets")
        .to_string();
    assert!(
        error.contains("gwas loaded phenotype 'bt' for sample set 'pop1' as binary"),
        "{error}"
    );
    let pairs = result_pairs(&config);
    assert!(pairs.is_empty(), "no slice is scored: {pairs:?}");
}

/// Each sample set is checked against its own root: pop1's offsets match,
/// pop2's were fitted as the other type.
#[test]
fn a_mismatch_in_one_sample_sets_root_names_that_set() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = config(
        temp.path(),
        "trait-type-per-set-root",
        Recorded::NoColumn,
        Recorded::NoColumn,
    );
    let pop1_root = temp.path().join("loco-pop1");
    let pop2_root = temp.path().join("loco-pop2");
    write_set_offsets(
        &pop1_root,
        "pop1",
        &[
            (QT, Recorded::Value("quantitative")),
            (BT, Recorded::Value("binary")),
        ],
    );
    write_set_offsets(
        &pop2_root,
        "pop2",
        &[
            (QT, Recorded::Value("binary")),
            (BT, Recorded::Value("binary")),
        ],
    );
    config.loco_root_config = crate::loco_offset_repo::LocoRootConfig::default()
        .add_override("pop1".to_string(), pop1_root.to_string_lossy().into_owned())
        .add_override("pop2".to_string(), pop2_root.to_string_lossy().into_owned());
    let error = execute_gwas_analysis(config.clone())
        .expect_err("pop2's quantitative phenotype has binary offsets")
        .to_string();
    for expected in [
        "gwas loaded phenotype 'qt' for sample set 'pop2' as quantitative",
        &format!(
            "wgr fitted its LOCO offsets under '{}' as binary",
            pop2_root.display()
        ),
    ] {
        assert!(error.contains(expected), "missing {expected:?} in: {error}");
    }
    assert!(!error.contains("'pop1'"), "pop1 matches: {error}");
    assert!(result_pairs(&config).is_empty(), "nothing is scored");
}
