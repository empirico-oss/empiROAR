//! `--phenotype-batch-size` changes how many phenotypes share one Level 0
//! pass, never the offsets a phenotype receives.
//!
//! Three phenotypes over the two-chromosome fixture, run omitted (one pass),
//! at 1 (three passes), and at 2 (an uneven last slice). The comparison is
//! keyed on the phenotype partition, so a slice that scored the wrong
//! phenotype or dropped one fails on the key set before any value is read.

use std::collections::BTreeMap;
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_wgr::run::run_simple_wgr_loco_generation;
use empiroar_wgr::GramStrategy;
use polars::prelude::*;

use crate::multi_cohort_equality_test::{genotypes, sample_ids, Panel};

const PHENOTYPES: [&str; 3] = ["pheno", "pheno_b", "pheno_c"];
const MIN_OFFSET_SIGNAL: f64 = 1e-2;

/// Per-phenotype additive effects with distinct weights, so the three
/// phenotypes produce distinct offsets and a swapped slice cannot pass.
fn write_three_phenotypes(path: &Path, ids: &[String], variants: &[ETXRoaringGenotype]) {
    let mut columns = vec![Series::new("person_id".into(), ids.to_vec()).into()];
    for (p, name) in PHENOTYPES.iter().enumerate() {
        let values: Vec<f64> = (0..ids.len() as u32)
            .map(|sample| {
                let genetic: f64 = variants
                    .iter()
                    .enumerate()
                    .map(|(v, variant)| {
                        let dosage = if variant.encoded_homs.contains(sample) {
                            2.0
                        } else if variant.hets.contains(sample) {
                            1.0
                        } else {
                            0.0
                        };
                        ((v + p) % 5) as f64 * 0.2 * dosage
                    })
                    .sum();
                let noise =
                    ((sample as u64 * 2_654_435_761 + p as u64 * 97) % 1_000) as f64 / 500.0 - 1.0;
                genetic + noise
            })
            .collect();
        columns.push(Series::new((*name).into(), values).into());
    }
    let mut frame = DataFrame::new_infer_height(columns).unwrap();
    let mut file = fs::File::create(path).unwrap();
    ParquetWriter::new(&mut file).finish(&mut frame).unwrap();
}

type Offsets = BTreeMap<(String, String, String), f64>;

/// `(phenotype_id, chrom, sample_id) -> loco_offset`.
pub(crate) fn read_offsets(output: &Path) -> Offsets {
    let mut files = Vec::new();
    collect_parquet(output, output, &mut files);
    assert!(!files.is_empty(), "no offsets under {}", output.display());
    let mut found = BTreeMap::new();
    for path in files {
        let mut phenotype = None;
        let mut chrom = None;
        for part in path.strip_prefix(output).unwrap().components() {
            let text = part.as_os_str().to_string_lossy();
            if let Some(id) = text.strip_prefix("phenotype_id=") {
                phenotype = Some(id.to_string());
            } else if let Some(id) = text.strip_prefix("chrom=") {
                chrom = Some(id.to_string());
            }
        }
        let phenotype = phenotype.expect("phenotype_id partition");
        let chrom = chrom.expect("chrom partition");
        let frame = ParquetReader::new(fs::File::open(&path).unwrap())
            .finish()
            .unwrap();
        let ids = frame.column("sample_id").unwrap().str().unwrap();
        let offsets = frame.column("loco_offset").unwrap().f64().unwrap();
        for (id, offset) in ids.iter().zip(offsets.iter()) {
            found.insert(
                (phenotype.clone(), chrom.clone(), id.unwrap().to_string()),
                offset.unwrap(),
            );
        }
    }
    found
}

fn collect_parquet(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            if path != root.join("metadata") {
                collect_parquet(root, &path, out);
            }
        } else if path.extension().is_some_and(|ext| ext == "parquet") {
            out.push(path);
        }
    }
}

/// Agreement to 1e-9 of the largest offset, the tolerance the multi-cohort
/// equality test uses for runs over one ROAR.
fn assert_offsets_close(expected: &Offsets, actual: &Offsets, label: &str) {
    assert_eq!(
        expected.keys().collect::<Vec<_>>(),
        actual.keys().collect::<Vec<_>>(),
        "{label}: offset keys differ"
    );
    // Each phenotype is held to its own scale, so a phenotype whose offsets
    // collapsed to noise cannot hide behind a larger one.
    for phenotype in PHENOTYPES {
        let rows: Vec<_> = expected
            .iter()
            .filter(|(key, _)| key.0 == phenotype)
            .collect();
        assert!(!rows.is_empty(), "{label}: {phenotype} emitted no offsets");
        let scale = rows
            .iter()
            .fold(0.0_f64, |max, (_, value)| max.max(value.abs()));
        assert!(
            scale >= MIN_OFFSET_SIGNAL,
            "{label}: {phenotype} max |offset| {scale:.3e} means the fixture no longer exercises Level 0"
        );
        let tol = scale * 1e-9;
        for (key, want) in rows {
            let got = actual[key];
            assert!(
                (want - got).abs() <= tol,
                "{label}: offset mismatch at {key:?}: {want} vs {got} (tol {tol:.3e})"
            );
        }
    }
}

#[test]
fn phenotype_batch_size_does_not_change_offsets() {
    let tmp = tempfile::tempdir().unwrap();
    let ids = sample_ids();
    let variants = genotypes(&ids);
    let panel = Panel::write(tmp.path().join("panel"), &ids, &variants);
    write_three_phenotypes(panel.phenotype_path(), &ids, &variants);

    for strategy in [GramStrategy::Independent, GramStrategy::SharedCorrected] {
        let run = |name: &str, batch: Option<usize>| -> Offsets {
            let mut cfg = panel.config(&format!("{strategy:?}-{name}"));
            cfg.target_phenotypes = PHENOTYPES.iter().map(|p| p.to_string()).collect();
            cfg.gram_strategy = strategy;
            cfg.phenotype_batch_size = batch.map(|n| NonZeroUsize::new(n).unwrap());
            let output = PathBuf::from(&cfg.output_path);
            run_simple_wgr_loco_generation(cfg).expect("wgr run");
            read_offsets(&output)
        };
        let unbatched = run("all", None);
        assert_offsets_close(
            &unbatched,
            &run("one", Some(1)),
            &format!("{strategy:?} batch=1"),
        );
        assert_offsets_close(
            &unbatched,
            &run("two", Some(2)),
            &format!("{strategy:?} batch=2"),
        );
    }
}
