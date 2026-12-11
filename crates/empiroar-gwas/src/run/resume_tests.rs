//! A resumed `append-skip-existing` run scans only what is left, and its
//! metadata reads as a clean run of the same request.

use std::collections::BTreeMap;
use std::path::Path;

use empiroar_core::PhenotypePlan;
use empiroar_runtime::run_metadata::RunId;
use empiroar_storage::WriteMode;

use super::{execute_gwas_analysis, is_result_leaf, GwasConfig};
use crate::test_support::{runnable_gwas_config_with_chroms, write_phenotype_columns};

const CHROMS: [(&str, u32); 3] = [("chr1", 100), ("chr2", 100), ("chr3", 100)];
const PHENOTYPES: [&str; 3] = ["qt", "qt2", "qt3"];

fn quantitative(a: usize, b: usize) -> Vec<f64> {
    (0..60)
        .map(|i| (i % a) as f64 * 0.7 + ((i * b) % 11) as f64 * 0.1)
        .collect()
}

/// What the resumed request adds to the plain fixture.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Request {
    Plain,
    /// A binary `rare` with one case per set, which the case-count gate
    /// declines in both sets: its partitions are never written.
    CaseGate,
    /// A binary `flat` with no case in pop2, declined there as degenerate.
    /// A seed writes its pop1 partitions.
    Degenerate,
    Loco,
    /// LOCO, with a quantitative `skip` that has no offsets on chr3. The run
    /// allows the gap, so its pairs are LOCO-skipped in both sets.
    LocoSkip,
    /// chr1 limited to 100-200, which splits its one row group.
    Region,
    /// A variant list without chr1:200.
    VariantList,
}

impl Request {
    /// Variants a clean run of the request keeps: three per chromosome, less
    /// chr1:300 or chr1:200 under a row-level filter.
    fn clean_variants(self) -> u64 {
        match self {
            Self::Region | Self::VariantList => 8,
            _ => 9,
        }
    }

    /// The phenotype whose remaining pairs never write a partition.
    fn declined(self) -> Option<&'static str> {
        match self {
            Self::CaseGate => Some("rare"),
            Self::Degenerate => Some("flat"),
            Self::LocoSkip => Some("skip"),
            _ => None,
        }
    }

    /// Work units the resume plans for the declined phenotype: a gated pair
    /// is not planned; a degenerate or LOCO-skipped pair is, on each
    /// chromosome.
    fn declined_units(self) -> u64 {
        match self {
            Self::Degenerate => 3,
            Self::LocoSkip => 6,
            _ => 0,
        }
    }
}

/// Three quantitative phenotypes over three chromosomes and both fixture
/// sample sets, one variant per block, writing under `dir/<name>`.
fn config(dir: &Path, name: &str, variant: Request) -> GwasConfig {
    let mut config = runnable_gwas_config_with_chroms(dir, &CHROMS);
    let mut columns = vec![
        ("qt", quantitative(3, 7)),
        ("qt2", quantitative(5, 3)),
        ("qt3", quantitative(7, 5)),
    ];
    match variant {
        Request::Plain => {}
        Request::CaseGate => {
            columns.push((
                "rare",
                (0..60).map(|i| f64::from(u8::from(i % 30 == 0))).collect(),
            ));
            config.case_count_gate =
                empiroar_core::phenotype::CaseCountGate::from_pairs(Some(5), []);
        }
        Request::Degenerate => {
            columns.push((
                "flat",
                (0..60)
                    .map(|i| f64::from(u8::from(i < 30 && i % 2 == 0)))
                    .collect(),
            ));
        }
        Request::Loco | Request::LocoSkip => {
            if variant == Request::LocoSkip {
                columns.push(("skip", quantitative(4, 9)));
                config.allow_missing_loco_offsets = true;
            }
            config.loco_root_config = crate::loco_offset_repo::LocoRootConfig::default()
                .with_global_default(write_loco_root(dir).display().to_string());
        }
        Request::Region => {
            config.regional_analyses = [("chr1", 100, 200), ("chr2", 100, 300), ("chr3", 100, 300)]
                .map(|(chromosome, start_pos, end_pos)| {
                    empiroar_identity::variant_utils::RegionalInterval {
                        chromosome: chromosome.to_string(),
                        start_pos,
                        end_pos,
                    }
                })
                .to_vec();
        }
        Request::VariantList => {
            let ids: Vec<String> = CHROMS
                .iter()
                .flat_map(|(chrom, _)| [100, 200, 300].map(|pos| format!("{chrom}:{pos}:A:G")))
                .filter(|id| id != "chr1:200:A:G")
                .collect();
            config.variant_list = Some(ids.join(","));
        }
    }
    let phenotypes: Vec<String> = columns.iter().map(|(id, _)| id.to_string()).collect();
    write_phenotype_columns(&config, &columns);
    config.block_size = 1;
    config.output_path = dir.join(name).display().to_string();
    config.working_dir = dir.join(format!("{name}-work")).display().to_string();
    config.phenotype_plan = PhenotypePlan::from_requested(Some(phenotypes));
    config
}

/// `<dir>/loco/sample_set_id=<set>/chrom=<c>/phenotype_id=<p>/offsets.parquet`
/// for every set, chromosome and quantitative phenotype, and for `skip` on
/// chr1 and chr2 only.
fn write_loco_root(dir: &Path) -> std::path::PathBuf {
    use empiroar_storage::partition_encoding::build_partition_segment;
    use polars::prelude::*;
    let root = dir.join("loco");
    for (set_idx, set) in ["pop1", "pop2"].into_iter().enumerate() {
        let samples: Vec<String> = (0..30).map(|i| format!("S{}", set_idx * 30 + i)).collect();
        for (c, (chrom, _)) in CHROMS.iter().enumerate() {
            let skip = (c < 2).then_some("skip");
            for (k, phenotype) in PHENOTYPES.iter().copied().chain(skip).enumerate() {
                let leaf = root
                    .join(build_partition_segment("sample_set_id", set).unwrap())
                    .join(build_partition_segment("chrom", chrom).unwrap())
                    .join(build_partition_segment("phenotype_id", phenotype).unwrap());
                std::fs::create_dir_all(&leaf).unwrap();
                let offsets: Vec<f64> = (0..30)
                    .map(|i| 0.05 * (((i + 2 * c + k) % 5) as f64 - 2.0))
                    .collect();
                let mut frame =
                    df!("sample_id" => samples.clone(), "loco_offset" => offsets).unwrap();
                let mut file = std::fs::File::create(leaf.join("offsets.parquet")).unwrap();
                ParquetWriter::new(&mut file).finish(&mut frame).unwrap();
            }
        }
    }
    root
}

fn run(config: &GwasConfig, run_id: &str) -> serde_json::Value {
    let mut config = config.clone();
    config.annotations.run_id = Some(RunId::parse(run_id).unwrap());
    execute_gwas_analysis(config.clone()).unwrap_or_else(|e| panic!("{run_id}: {e}"));
    let path = Path::new(&config.output_path)
        .join("metadata")
        .join(format!("gwas_run__{run_id}.jsonl"));
    serde_json::from_slice(&std::fs::read(&path).unwrap()).expect("sidecar json")
}

/// The first value under `key` anywhere in `json`.
fn find<'a>(json: &'a serde_json::Value, key: &str) -> Option<&'a serde_json::Value> {
    match json {
        serde_json::Value::Object(map) => map
            .get(key)
            .or_else(|| map.values().find_map(|value| find(value, key))),
        serde_json::Value::Array(items) => items.iter().find_map(|item| find(item, key)),
        _ => None,
    }
}

/// `(sample_set, phenotype, chrom) -> leaf bytes` of every result leaf.
fn leaves(root: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if is_result_leaf(root, &path) {
                let key: Vec<String> = path
                    .strip_prefix(root)
                    .unwrap()
                    .components()
                    .filter_map(|part| {
                        let text = part.as_os_str().to_string_lossy();
                        text.split_once('=').map(|(_, value)| value.to_string())
                    })
                    .collect();
                out.insert(key.join("/"), std::fs::read(&path).unwrap());
            }
        }
    }
    out
}

/// `(sample set, phenotype, chrom, kind)` of every error-summary record on
/// `phenotype`: exceptions, failures and diagnostics.
fn records_on(json: &serde_json::Value, phenotype: &str) -> Vec<String> {
    let summary = &json["analysis_specific"]["error_summary"];
    let mut found: Vec<String> = ["exceptions", "failures", "diagnostics"]
        .iter()
        .flat_map(|list| summary[*list].as_array().into_iter().flatten())
        .filter(|record| record["work_unit"]["phenotype_id"] == phenotype)
        .map(|record| {
            let unit = &record["work_unit"];
            format!(
                "{}/{}/{}/{}",
                unit["sample_set_id"], unit["phenotype_id"], unit["chromosome"], record["kind"]
            )
        })
        .collect();
    found.sort();
    found
}

/// A resume of three phenotypes over three chromosomes: `qt` is complete
/// everywhere, `qt2` on chr1 and chr2, `qt3` on chr1. `qt` is not loaded;
/// chr1, complete for every slice, is not decoded; chr2 is decoded by the
/// slice that holds `qt3` only. A pair that never writes a partition (gated,
/// degenerate or LOCO-skipped) stays in the manifest on every resume and is
/// the only remaining work of its phenotype's slice: that slice is loaded,
/// so its records repeat a clean run's, and decodes nothing. Each slice
/// writes its own remaining partitions, the others keep their bytes, the
/// run plans only the remaining work units, records no failure but the
/// declined pair's, and reports the variant counts of a clean run of the
/// same request, also under a region or a variant list that cuts into
/// chr1's row group.
#[test]
fn a_resume_scans_what_is_left_and_counts_like_a_clean_run() {
    for variant in [
        Request::Plain,
        Request::CaseGate,
        Request::Degenerate,
        Request::Loco,
        Request::LocoSkip,
        Request::Region,
        Request::VariantList,
    ] {
        for width in [None, Some(1)] {
            resume_case(variant, width);
        }
    }
}

fn resume_case(variant: Request, width: Option<usize>) {
    let case = format!("{variant:?} width={width:?}");
    let temp = tempfile::tempdir().unwrap();
    let mut clean = config(temp.path(), "clean", variant);
    clean.phenotype_slicing =
        crate::run::PhenotypeSlicing::width(width.and_then(std::num::NonZeroUsize::new));
    let clean_json = run(&clean, "resume-clean");
    let clean_scan = crate::streaming_runner::last_gwas_scan_counts();
    // One variant per block, three planned rows per chromosome.
    let blocks_per_chromosome = 3;
    assert_eq!(
        clean_scan.blocks_decoded(),
        clean_scan.slices * 3 * blocks_per_chromosome,
        "{case}: {clean_scan:?}"
    );
    let counts = |json: &serde_json::Value| {
        (
            find(json, "variants_considered_count").cloned(),
            find(json, "variants_processed_count").cloned(),
        )
    };
    let clean_counts = counts(&clean_json);
    let expected = Some(variant.clean_variants().into());
    assert_eq!(clean_counts, (expected.clone(), expected), "{case}");

    let mut seed = config(temp.path(), "resumed", variant);
    seed.write_mode = WriteMode::AppendSkipExisting;
    let mut seeds = vec![
        ("resume-seed-qt", "qt", vec![]),
        ("resume-seed-qt2", "qt2", vec!["chr1", "chr2"]),
        ("resume-seed-qt3", "qt3", vec!["chr1"]),
    ];
    if variant == Request::Degenerate {
        seeds.push(("resume-seed-flat", "flat", vec![]));
    }
    for (run_id, phenotype, chromosomes) in seeds {
        let mut config = seed.clone();
        config.phenotype_plan = PhenotypePlan::from_requested(Some(vec![phenotype.into()]));
        config.chromosomes = chromosomes.into_iter().map(str::to_string).collect();
        run(&config, run_id);
    }
    let root = Path::new(&seed.output_path).to_path_buf();
    let before = leaves(&root);
    let seeded = if variant == Request::Degenerate {
        15
    } else {
        12
    };
    assert_eq!(
        before.len(),
        seeded,
        "{case}: 6 partitions per set, and pop1's `flat`"
    );

    let mut resume = seed.clone();
    resume.phenotype_slicing = clean.phenotype_slicing;
    let resume_json = run(&resume, "resume-rest");
    let scanned = crate::streaming_runner::last_gwas_scan_counts();
    let b = blocks_per_chromosome;
    let decoded = match (variant, width) {
        (_, None) => vec![2 * b],
        (_, Some(_)) if variant.declined().is_some() => vec![b, 2 * b, 0],
        (_, Some(_)) => vec![b, 2 * b],
    };
    let slices = decoded.len() as u32;
    let passes = decoded.iter().filter(|&&n| n > 0).count() as u32;
    assert_eq!(
        (
            scanned.slices,
            scanned.genotype_passes,
            scanned.blocks_decoded_by_slice.clone()
        ),
        (slices, passes, decoded),
        "{case}: {scanned:?}"
    );
    // A run releases every scored slice except the last. Every slice of
    // these fixtures loads phenotypes (a declined one loads and decodes
    // nothing), so that is every planned slice except the last; the
    // completed phenotypes drop slices from the resume's plan.
    assert_eq!(
        clean_scan.released_slices,
        clean_scan.slices.saturating_sub(1),
        "{case}"
    );
    assert_eq!(
        scanned.released_slices,
        slices.saturating_sub(1),
        "{case}: {scanned:?}"
    );
    assert_eq!(counts(&resume_json), clean_counts, "{case}");
    if let Some(declined) = variant.declined() {
        let clean_records = records_on(&clean_json, declined);
        assert!(
            !clean_records.is_empty(),
            "{case}: a clean run records {declined}"
        );
        assert_eq!(records_on(&resume_json, declined), clean_records, "{case}");
    }

    let after = leaves(&root);
    for (key, bytes) in &before {
        assert_eq!(after.get(key), Some(bytes), "{case}: {key} keeps its bytes");
    }
    let written: Vec<&String> = after
        .keys()
        .filter(|key| !before.contains_key(*key))
        .collect();
    let expected: Vec<String> = ["pop1", "pop2"]
        .iter()
        .flat_map(|set| ["qt2/chr3", "qt3/chr2", "qt3/chr3"].map(|rest| format!("{set}/{rest}")))
        .collect();
    assert_eq!(written, expected.iter().collect::<Vec<_>>(), "{case}");
    assert_eq!(resume_json["status"], clean_json["status"], "{case}");
    let errors = &resume_json["analysis_specific"]["error_summary"];
    assert_eq!(
        errors["totals"]["work_units_planned"],
        6 + variant.declined_units(),
        "{case}: {errors}"
    );
    assert!(
        errors["failures"]
            .as_array()
            .into_iter()
            .flatten()
            .all(|record| variant
                .declined()
                .is_some_and(|declined| record["work_unit"]["phenotype_id"] == declined)),
        "{case}: only the declined pair fails: {errors}"
    );
}

/// The fixture's three quantitative phenotypes and an all-NaN `empty`,
/// which loads nothing, so its partitions stay in every resume's manifest.
fn config_with_empty(dir: &Path, name: &str, phenotypes: &[&str]) -> GwasConfig {
    let mut config = config(dir, name, Request::Plain);
    write_phenotype_columns(
        &config,
        &[
            ("qt", quantitative(3, 7)),
            ("qt2", quantitative(5, 3)),
            ("qt3", quantitative(7, 5)),
            ("empty", vec![f64::NAN; 60]),
        ],
    );
    config.phenotype_plan =
        PhenotypePlan::from_requested(Some(phenotypes.iter().map(|id| id.to_string()).collect()));
    config.write_mode = WriteMode::AppendSkipExisting;
    config
}

/// `(phenotype, kind, example_detail)` of every failure record on `phenotypes`.
fn failure_details(json: &serde_json::Value, phenotypes: &[&str]) -> Vec<(String, String, String)> {
    let mut found: Vec<(String, String, String)> = json["analysis_specific"]["error_summary"]
        ["failures"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|record| {
            let phenotype = record["work_unit"]["phenotype_id"].as_str()?;
            phenotypes.contains(&phenotype).then(|| {
                (
                    phenotype.to_string(),
                    record["kind"].as_str().unwrap_or_default().to_string(),
                    record["example_detail"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string(),
                )
            })
        })
        .collect();
    found.sort();
    found.dedup();
    found
}

/// A requested phenotype the input holds with no value is reported once per
/// set and chromosome as `missing_phenotype_input` with its own detail, and
/// only that record, under auto-detection, `--trait-type quantitative`, and
/// an active case-count gate, which does not also gate it; the observed
/// phenotype is scored and the empty one writes nothing.
#[test]
fn an_empty_phenotype_is_reported_with_its_own_detail() {
    for (trait_type, gate) in [(None, None), (Some("quantitative"), None), (None, Some(5))] {
        let case = format!("{trait_type:?} gate={gate:?}");
        let temp = tempfile::tempdir().unwrap();
        let mut config = config_with_empty(temp.path(), "out", &["empty", "qt"]);
        config.write_mode = WriteMode::ErrorIfExists;
        config.trait_type = trait_type.map(str::to_string);
        if let Some(n) = gate {
            config.case_count_gate =
                empiroar_core::phenotype::CaseCountGate::from_pairs(Some(n), []);
        }
        let json = run(&config, "empty-detail");
        assert_eq!(
            failure_details(&json, &["empty"]),
            [(
                "empty".to_string(),
                "missing_phenotype_input".to_string(),
                "No sample has a value in phenotype input data".to_string()
            )],
            "{case}"
        );
        assert_eq!(records_on(&json, "empty").len(), 6, "{case}");
        let written: Vec<String> = leaves(Path::new(&config.output_path)).into_keys().collect();
        assert_eq!(written.len(), 6, "{case}: {written:?}");
        assert!(written.iter().all(|leaf| leaf.contains("/qt/")), "{case}");
    }
}

/// A rerun of a finished request whose only remaining partitions belong to
/// a phenotype that loads nothing succeeds and writes nothing.
#[test]
fn a_rerun_whose_remaining_phenotype_loads_nothing_succeeds() {
    for width in [None, Some(1)] {
        let case = format!("width={width:?}");
        let temp = tempfile::tempdir().unwrap();
        let mut config = config_with_empty(temp.path(), "out", &["qt", "qt2", "qt3", "empty"]);
        config.phenotype_slicing =
            crate::run::PhenotypeSlicing::width(width.and_then(std::num::NonZeroUsize::new));
        run(&config, "empty-first");
        let root = Path::new(&config.output_path).to_path_buf();
        let written = leaves(&root);
        assert_eq!(
            written.len(),
            18,
            "{case}: 3 phenotypes x 3 chromosomes x 2 sets"
        );

        let rerun = run(&config, "empty-rerun");
        assert_eq!(leaves(&root), written, "{case}: nothing is rewritten");
        let scanned = crate::streaming_runner::last_gwas_scan_counts();
        assert_eq!(
            (scanned.slices, scanned.blocks_decoded()),
            (1, 0),
            "{case}: {scanned:?}"
        );
        assert_eq!(
            find(&rerun, "variants_considered_count"),
            Some(&9.into()),
            "{case}"
        );
    }
}

/// A resume whose first slice loads nothing still scores the slices after
/// it.
#[test]
fn a_slice_that_loads_nothing_does_not_stop_the_resume() {
    for width in [None, Some(1)] {
        let case = format!("width={width:?}");
        let temp = tempfile::tempdir().unwrap();
        let mut config = config_with_empty(temp.path(), "out", &["empty", "qt", "qt2", "qt3"]);
        config.phenotype_slicing =
            crate::run::PhenotypeSlicing::width(width.and_then(std::num::NonZeroUsize::new));
        let mut seed = config.clone();
        seed.phenotype_plan = PhenotypePlan::from_requested(Some(vec!["qt".to_string()]));
        run(&seed, "empty-seed");
        let root = Path::new(&config.output_path).to_path_buf();
        let before = leaves(&root);
        assert_eq!(before.len(), 6, "{case}");

        let resumed = run(&config, "empty-resume");
        let written: Vec<String> = leaves(&root)
            .into_keys()
            .filter(|key| !before.contains_key(key))
            .collect();
        let expected: Vec<String> = ["pop1", "pop2"]
            .iter()
            .flat_map(|set| {
                ["qt2", "qt3"].into_iter().flat_map(move |phenotype| {
                    ["chr1", "chr2", "chr3"].map(|chrom| format!("{set}/{phenotype}/{chrom}"))
                })
            })
            .collect();
        assert_eq!(written, expected, "{case}");
        assert_eq!(
            find(&resumed, "variants_considered_count"),
            Some(&9.into()),
            "{case}"
        );
    }
}

/// A run whose every requested phenotype loads nothing still fails with
/// "No phenotypes available for processing", fresh or as an
/// `append-skip-existing` run over an empty root, and writes no partition.
#[test]
fn a_run_whose_phenotypes_all_load_nothing_fails() {
    for write_mode in [WriteMode::ErrorIfExists, WriteMode::AppendSkipExisting] {
        let case = format!("{write_mode:?}");
        let temp = tempfile::tempdir().unwrap();
        let mut config = config(temp.path(), "out", Request::Plain);
        write_phenotype_columns(
            &config,
            &[
                ("empty", vec![f64::NAN; 60]),
                ("empty2", vec![f64::NAN; 60]),
            ],
        );
        config.phenotype_plan =
            PhenotypePlan::from_requested(Some(vec!["empty".to_string(), "empty2".to_string()]));
        config.phenotype_slicing =
            crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(1));
        config.write_mode = write_mode;
        config.annotations.run_id = Some(RunId::parse("all-empty").unwrap());
        let error = execute_gwas_analysis(config.clone()).expect_err("nothing to score");
        assert!(
            error
                .to_string()
                .contains("No phenotypes available for processing"),
            "{case}: {error}"
        );
        assert!(leaves(Path::new(&config.output_path)).is_empty(), "{case}");
    }
}

/// A fresh run of `["empty", "qt"]`, one phenotype per slice, skips the
/// slice that loads nothing and scores `qt`: its partitions are written,
/// the variant counts equal a clean run's, and `empty` is reported as an
/// unbatched run reports it, once per set and chromosome.
#[test]
fn a_fresh_run_skips_a_slice_that_loads_nothing() {
    let temp = tempfile::tempdir().unwrap();
    let mut batched = config_with_empty(temp.path(), "batched", &["empty", "qt"]);
    batched.write_mode = WriteMode::ErrorIfExists;
    batched.phenotype_slicing = crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(1));
    let mut unbatched = batched.clone();
    unbatched.output_path = temp.path().join("unbatched").display().to_string();
    unbatched.working_dir = temp.path().join("unbatched-work").display().to_string();
    unbatched.phenotype_slicing = crate::run::PhenotypeSlicing::width(None);

    let batched_json = run(&batched, "fresh-batched");
    let unbatched_json = run(&unbatched, "fresh-unbatched");
    let written: Vec<String> = leaves(Path::new(&batched.output_path))
        .into_keys()
        .collect();
    let expected: Vec<String> = ["pop1", "pop2"]
        .iter()
        .flat_map(|set| ["chr1", "chr2", "chr3"].map(|chrom| format!("{set}/qt/{chrom}")))
        .collect();
    assert_eq!(written, expected);
    assert_eq!(
        find(&batched_json, "variants_considered_count"),
        Some(&9.into())
    );
    assert_eq!(
        find(&batched_json, "variants_processed_count"),
        Some(&9.into())
    );
    let empty = records_on(&unbatched_json, "empty");
    assert_eq!(empty.len(), 6, "{empty:?}");
    assert!(
        empty
            .iter()
            .all(|record| record.ends_with("\"missing_phenotype_input\"")),
        "{empty:?}"
    );
    assert_eq!(records_on(&batched_json, "empty"), empty);
}

/// A pair a flagged run skipped wrote no partition, so a resume plans it
/// again. The policy is the resume's own: without the flag it refuses.
#[test]
fn a_resume_without_the_flag_refuses_the_pairs_a_flagged_run_skipped() {
    let temp = tempfile::tempdir().unwrap();
    let mut seeded = config(temp.path(), "resumed", Request::LocoSkip);
    seeded.write_mode = WriteMode::AppendSkipExisting;
    let seed = run(&seeded, "resume-flagged-seed");
    assert_eq!(
        seed["analysis_specific"]["parameters"]["allow_missing_loco_offsets"],
        true
    );

    seeded.allow_missing_loco_offsets = false;
    seeded.annotations.run_id = Some(RunId::parse("resume-unflagged").unwrap());
    let message = execute_gwas_analysis(seeded)
        .expect_err("the unflagged resume refuses the skipped pairs")
        .to_string();
    for needle in ["phenotype 'skip'", "'chr3'", "--allow-missing-loco-offsets"] {
        assert!(message.contains(needle), "{needle} missing from: {message}");
    }
}
