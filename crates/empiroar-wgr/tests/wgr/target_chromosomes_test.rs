//! `--target-chromosomes` selects LOCO partitions on the dataset's chromosomes.
//!
//! The panel is the multi-cohort equality fixture: chr1 and chr2, three Level
//! 0 blocks on each. A bare label (`1`) emits only `chrom=chr1`, bit-identical
//! to a `chr1` run and to the chr1 partition of an unfiltered run, and the
//! sidecar records that canonical list. A typed `chr1` and an unfiltered run
//! keep those lists; blank tokens are rewritten to `[]`. An append-skip-existing
//! rerun spelled `1` leaves the `chrom=chr1` file in place. A chromosome the
//! dataset does not contain is refused before any `chrom=` partition is written,
//! and the run sidecar is failed. Legacy bare partition names are refused the
//! same way, for an empty request and for `chr1`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use empiroar_core::phenotype::CaseCountGate;
use empiroar_runtime::parameter_report::ParameterSource;
use empiroar_storage::WriteMode;
use empiroar_wgr::run::run_simple_wgr_with_occurrences;
use polars::prelude::*;
use serde_json::Value;

use crate::multi_cohort_equality_test::{genotypes, read_metadata, sample_ids, Panel};

/// `(phenotype, chrom, sample) -> loco_offset.to_bits()`.
type OffsetBits = BTreeMap<(String, String, String), u64>;

fn write_panel() -> (tempfile::TempDir, Panel) {
    let tmp = tempfile::tempdir().expect("temp dir");
    let ids = sample_ids();
    let panel = Panel::write(tmp.path().join("panel"), &ids, &genotypes(&ids));
    (tmp, panel)
}

/// The dataset writer canonicalizes variant ids, so `file_mappings[].chrom`
/// cannot be a bare name at build time. Preflight reads that field. A legacy
/// dataset is the written panel with those partitions renamed.
fn rewrite_panel_partitions_as_legacy(panel: &Panel) {
    let dataset = PathBuf::from(&panel.config("legacy-layout").genetic_data_path);
    let metadata_path = dataset.join("metadata.json");
    let text = fs::read_to_string(&metadata_path).expect("dataset metadata");
    let mut metadata: Value = serde_json::from_str(&text).expect("dataset metadata json");
    let chroms: BTreeSet<String> = {
        let mappings = metadata["file_mappings"]
            .as_array_mut()
            .expect("file_mappings");
        let mut renamed = BTreeSet::new();
        for mapping in mappings.iter_mut() {
            let chrom = mapping["chrom"]
                .as_str()
                .expect("mapping chrom")
                .to_string();
            let Some(bare) = chrom.strip_prefix("chr").filter(|bare| !bare.is_empty()) else {
                continue;
            };
            let bare = bare.to_string();
            mapping["chrom"] = Value::String(bare.clone());
            if let Some(path) = mapping["file_path"].as_str() {
                let from = format!("chrom={chrom}");
                let to = format!("chrom={bare}");
                mapping["file_path"] = Value::String(path.replace(&from, &to));
            }
            if renamed.insert(chrom.clone()) {
                fs::rename(
                    dataset.join(format!("chrom={chrom}")),
                    dataset.join(format!("chrom={bare}")),
                )
                .unwrap_or_else(|err| panic!("rename chrom={chrom}: {err}"));
            }
        }
        mappings
            .iter()
            .filter_map(|mapping| mapping["chrom"].as_str().map(str::to_string))
            .collect()
    };
    assert_eq!(
        chroms,
        BTreeSet::from(["1".to_string(), "2".to_string()]),
        "legacy fixture chromosomes"
    );
    fs::write(
        &metadata_path,
        serde_json::to_vec_pretty(&metadata).expect("encode dataset metadata"),
    )
    .expect("write dataset metadata");
    assert!(dataset.join("chrom=1").is_dir());
    assert!(dataset.join("chrom=2").is_dir());
}

/// Run WGR into `name` under the panel, requesting `chromosomes` (`[]` is all).
///
/// The panel config writes with overwrite. An empty occurrence set records
/// every parameter as default, matching `run_simple_wgr_loco_generation`.
fn run_wgr(panel: &Panel, name: &str, chromosomes: &[&str]) -> Result<PathBuf, String> {
    run_wgr_with(panel, name, chromosomes, None, BTreeSet::new())
}

fn run_wgr_with(
    panel: &Panel,
    name: &str,
    chromosomes: &[&str],
    write_mode: Option<WriteMode>,
    explicit: BTreeSet<String>,
) -> Result<PathBuf, String> {
    let mut config = panel.config(name);
    config.chromosomes = chromosomes.iter().map(|chrom| chrom.to_string()).collect();
    if let Some(mode) = write_mode {
        config.write_mode = mode;
    }
    let output = PathBuf::from(&config.output_path);
    run_simple_wgr_with_occurrences(
        config,
        CaseCountGate::off(),
        explicit,
        ParameterSource::Cli,
        false,
    )
    .map(|()| output)
    .map_err(|err| err.to_string())
}

fn parameter<'a>(metadata: &'a Value, name: &str) -> &'a Value {
    metadata["parameter_resolution"]
        .as_array()
        .expect("parameter_resolution array")
        .iter()
        .find(|entry| entry["name"] == name)
        .unwrap_or_else(|| panic!("parameter_resolution has no {name}"))
}

/// Offsets under `output`, keyed by phenotype, chromosome, and sample.
fn read_offset_bits(output: &Path) -> OffsetBits {
    let mut files = Vec::new();
    collect_result_parquet(output, output, &mut files);
    let mut found = OffsetBits::new();
    for path in files {
        let (phenotype, chrom) = hive_pair(&path, output);
        let frame = ParquetReader::new(fs::File::open(&path).expect("open offsets"))
            .finish()
            .expect("read offsets");
        let ids = frame
            .column("sample_id")
            .expect("sample_id")
            .str()
            .expect("sample_id utf8");
        let offsets = frame
            .column("loco_offset")
            .expect("loco_offset")
            .f64()
            .expect("loco_offset f64");
        for (id, offset) in ids.iter().zip(offsets.iter()) {
            let key = (
                phenotype.clone(),
                chrom.clone(),
                id.expect("sample id").to_string(),
            );
            let bits = offset.expect("finite loco offset").to_bits();
            assert!(
                found.insert(key.clone(), bits).is_none(),
                "duplicate offset row {key:?}"
            );
        }
    }
    found
}

fn hive_pair(path: &Path, root: &Path) -> (String, String) {
    let mut phenotype = None;
    let mut chrom = None;
    for part in path.strip_prefix(root).expect("under output").components() {
        let text = part.as_os_str().to_string_lossy();
        if let Some(id) = text.strip_prefix("phenotype_id=") {
            phenotype = Some(id.to_string());
        } else if let Some(id) = text.strip_prefix("chrom=") {
            chrom = Some(id.to_string());
        }
    }
    (
        phenotype.expect("phenotype_id partition"),
        chrom.expect("chrom partition"),
    )
}

fn collect_result_parquet(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(_) => return,
    };
    for entry in entries {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            if path != root.join("metadata") {
                collect_result_parquet(root, &path, out);
            }
        } else if path.extension().is_some_and(|ext| ext == "parquet") {
            out.push(path);
        }
    }
}

fn chrom_partitions(root: &Path) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if let Some(name) = path.file_name().and_then(|name| name.to_str()) {
                if let Some(chrom) = name.strip_prefix("chrom=") {
                    found.insert(chrom.to_string());
                }
            }
            if path.is_dir() {
                stack.push(path);
            }
        }
    }
    found
}

/// Relative path and bytes of every `chrom=chr1` result parquet.
fn chr1_parquet(output: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut files = Vec::new();
    collect_result_parquet(output, output, &mut files);
    files
        .into_iter()
        .filter(|path| hive_pair(path, output).1 == "chr1")
        .map(|path| {
            let rel = path
                .strip_prefix(output)
                .expect("chr1 parquet under output")
                .to_path_buf();
            let bytes = fs::read(&path).expect("read chr1 parquet");
            (rel, bytes)
        })
        .collect()
}

fn chroms(bits: &OffsetBits) -> BTreeSet<String> {
    bits.keys().map(|(_, chrom, _)| chrom.clone()).collect()
}

fn only_chrom(bits: &OffsetBits, chrom: &str) -> OffsetBits {
    bits.iter()
        .filter(|((_, row_chrom, _), _)| row_chrom == chrom)
        .map(|(key, value)| (key.clone(), *value))
        .collect()
}

fn assert_same_bits(label: &str, left: &OffsetBits, right: &OffsetBits) {
    assert_eq!(
        left.len(),
        right.len(),
        "{label}: row count {} vs {}",
        left.len(),
        right.len()
    );
    for (key, bits) in left {
        assert_eq!(
            right.get(key).copied(),
            Some(*bits),
            "{label}: offset bits differ at {key:?}"
        );
    }
}

#[test]
fn bare_label_matches_canonical_and_unfiltered_chr1_offsets() {
    let (_tmp, panel) = write_panel();
    let bare = run_wgr_with(
        &panel,
        "bare",
        &["1"],
        None,
        BTreeSet::from(["target_chromosomes".to_string()]),
    )
    .expect("bare label 1 selects chr1");
    let canonical = run_wgr(&panel, "canonical", &["chr1"]).expect("canonical chr1 run");
    let unfiltered = run_wgr(&panel, "unfiltered", &[]).expect("all-chromosome run");

    let bare_bits = read_offset_bits(&bare);
    assert_eq!(chroms(&bare_bits), BTreeSet::from(["chr1".to_string()]));
    assert_eq!(bare_bits.len(), sample_ids().len());

    let canonical_bits = read_offset_bits(&canonical);
    assert_eq!(
        chroms(&canonical_bits),
        BTreeSet::from(["chr1".to_string()])
    );
    assert_same_bits("bare vs chr1", &bare_bits, &canonical_bits);

    let unfiltered_bits = read_offset_bits(&unfiltered);
    assert_eq!(
        chroms(&unfiltered_bits),
        BTreeSet::from(["chr1".to_string(), "chr2".to_string()])
    );
    assert_same_bits(
        "bare vs unfiltered chr1",
        &bare_bits,
        &only_chrom(&unfiltered_bits, "chr1"),
    );

    // The bare run passes an explicit occurrence set. The canonical and
    // unfiltered runs go through `run_wgr`, whose set is empty, so their
    // origin stays default. Blank tokens differ from the resolved `[]` and
    // take the rewrite branch; that run also uses the empty set.
    let metadata = read_metadata(&bare);
    let recorded = parameter(&metadata, "target_chromosomes");
    assert_eq!(recorded["value"], serde_json::json!(["chr1"]));
    assert_eq!(recorded["origin"], "explicit");

    let canonical_metadata = read_metadata(&canonical);
    let canonical_recorded = parameter(&canonical_metadata, "target_chromosomes");
    assert_eq!(canonical_recorded["value"], serde_json::json!(["chr1"]));
    assert_eq!(canonical_recorded["origin"], "default");

    let unfiltered_metadata = read_metadata(&unfiltered);
    let unfiltered_recorded = parameter(&unfiltered_metadata, "target_chromosomes");
    assert_eq!(unfiltered_recorded["value"], serde_json::json!([]));
    assert_eq!(unfiltered_recorded["origin"], "default");

    let blank = run_wgr(&panel, "blank", &["", " "]).expect("blank tokens mean all chromosomes");
    let blank_metadata = read_metadata(&blank);
    let blank_recorded = parameter(&blank_metadata, "target_chromosomes");
    assert_eq!(blank_recorded["value"], serde_json::json!([]));
    assert_eq!(blank_recorded["origin"], "default");
}

#[test]
fn legacy_dataset_is_refused_at_preflight() {
    let (_tmp, panel) = write_panel();
    rewrite_panel_partitions_as_legacy(&panel);

    for (name, chromosomes) in [("legacy-all", &[][..]), ("legacy-chr1", &["chr1"][..])] {
        let result = run_wgr(&panel, name, chromosomes);
        let output = panel.output(name);
        let written = chrom_partitions(&output);
        let err = result.expect_err(&format!(
            "{name} should refuse legacy partitions; chrom partitions written: {written:?}"
        ));
        assert!(err.contains("not canonical"), "{name}: {err}");
        assert!(
            written.is_empty(),
            "{name} wrote chrom partitions: {written:?}"
        );
        assert_eq!(read_metadata(&output)["status"], "failed");
    }
}

#[test]
fn skip_existing_bare_label_leaves_chr1_parquet_unchanged() {
    let (_tmp, panel) = write_panel();
    let output = run_wgr(&panel, "skip", &["chr1"]).expect("chr1 run");
    let before = chr1_parquet(&output);
    assert!(
        !before.is_empty(),
        "chr1 run wrote no parquet under {}",
        output.display()
    );

    // The skip manifest is keyed by the canonical chromosome. A raw `1` would
    // miss `chrom=chr1`, recompute, and fail the canonical export check.
    run_wgr_with(
        &panel,
        "skip",
        &["1"],
        Some(WriteMode::AppendSkipExisting),
        BTreeSet::new(),
    )
    .expect("bare label matches the existing chr1 partition");

    let after = chr1_parquet(&output);
    assert_eq!(
        before.keys().collect::<Vec<_>>(),
        after.keys().collect::<Vec<_>>(),
        "skip-existing changed the chr1 parquet paths"
    );
    for (path, bytes) in &before {
        assert!(
            after.get(path).is_some_and(|now| now == bytes),
            "skip-existing rewrote {}",
            path.display()
        );
    }
    assert_eq!(
        chrom_partitions(&output),
        BTreeSet::from(["chr1".to_string()])
    );
}

#[test]
fn absent_chromosome_is_refused_without_result_partitions() {
    let (_tmp, panel) = write_panel();
    let result = run_wgr(&panel, "absent", &["chrY"]);
    let output = panel.output("absent");
    let written = chrom_partitions(&output);
    let err = result.expect_err(&format!(
        "chrY is not in this dataset; chrom partitions written: {written:?}"
    ));
    assert!(err.contains("chrY"), "{err}");
    assert!(err.contains("chr1"), "{err}");
    assert!(
        written.is_empty(),
        "refused run wrote chrom partitions: {written:?}"
    );
    assert_eq!(read_metadata(&output)["status"], "failed");
}
