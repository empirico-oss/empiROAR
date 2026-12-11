//! A cached Level 0 entry is reused only by a run with the same inputs, and
//! only when it is complete.
//!
//! The sample universe is not the only input to Level 0. Each test here keeps
//! the universe fixed, warms the cache, changes one other input (or damages
//! the entry), and requires the next cached run to equal a fresh run. Each
//! first proves that reusing the warm blocks would be caught: it forces that
//! reuse on a copy of the cache and requires its offsets to differ from the
//! fresh run's.

use std::fs;
use std::path::Path;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_variant_ops::VariantQcCliPolicy;
use empiroar_wgr::{GramStrategy, SimpleWgrConfig};
use polars::prelude::*;
use serde_json::Value;

use crate::level0_cache_universe_test::{
    files_named, max_offset_gap, phenotype_files, run, scramble_level0_predictions, with_cache,
    write_complete_phenotypes, write_quantitative_phenotypes, write_table,
};
use crate::multi_cohort_equality_test::{
    assert_offsets_close, genotypes, sample_ids, write_id_file, Offsets, Panel,
};
use crate::phenotype_batch_equality_test::read_offsets;

/// Smallest gap between a stale reuse and a fresh run that proves a test
/// would catch the reuse; `assert_offsets_close` allows about 1e-9.
const STALE_SIGNAL: f64 = 1e-3;

fn p0(panel: &Panel, name: &str) -> SimpleWgrConfig {
    SimpleWgrConfig {
        target_phenotypes: vec!["p0".to_string()],
        ..panel.config(name)
    }
}

/// The panel with a complete `p0`.
fn p0_panel(tmp: &Path) -> Panel {
    let ids = sample_ids();
    let variants = genotypes(&ids);
    let panel = Panel::write(tmp.join("panel"), &ids, &variants);
    write_complete_phenotypes(panel.phenotype_path(), &ids, &variants, &[("p0", 0)]);
    panel
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn write_json(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let path = entry.unwrap().path();
        let target = to.join(path.file_name().unwrap());
        if path.is_dir() {
            copy_dir(&path, &target);
        } else {
            fs::copy(&path, &target).unwrap();
        }
    }
}

/// `stale` is what a run on the changed inputs produces when it reuses the
/// warm blocks. It must differ from `fresh`, or the test could not fail on
/// stale reuse; then `cached` must equal `fresh`.
fn assert_cached_equals_fresh(trigger: &str, stale: &Offsets, fresh: &Offsets, cached: &Offsets) {
    let gap = max_offset_gap(fresh, stale);
    eprintln!("{trigger}: max offset gap, stale reuse vs fresh {gap:.3e}");
    assert!(
        gap > STALE_SIGNAL,
        "{trigger}: reusing the warm blocks changes offsets by only {gap:.3e}"
    );
    assert_offsets_close(fresh, cached);
}

/// Warms `tmp/cache` with `warm`, then requires a cached run of `changed` to
/// equal a fresh one.
///
/// The stale baseline is a copy of the warm cache whose manifests carry the
/// inputs `changed` computes (taken from a probe run on its own cache), so a
/// cached run of `changed` on the copy reads the warm blocks as a hit.
fn assert_change_recomputes(
    trigger: &str,
    tmp: &Path,
    warm: SimpleWgrConfig,
    changed: impl Fn(&str) -> SimpleWgrConfig,
) {
    let cache = tmp.join("cache");
    let (probe, stale_cache) = (tmp.join("probe-cache"), tmp.join("stale-cache"));
    run(with_cache(warm, &cache));
    run(with_cache(changed("probe"), &probe));
    copy_dir(&cache, &stale_cache);
    let manifests = files_named(&stale_cache, "manifest.json");
    assert!(!manifests.is_empty(), "the warm run cached nothing");
    let mut relabelled = Vec::with_capacity(manifests.len());
    for path in manifests {
        let mut manifest = read_json(&path);
        let probed = probe.join(path.strip_prefix(&stale_cache).unwrap());
        assert!(
            probed.is_file(),
            "{trigger}: no probe manifest at {}; the change moved the universe",
            probed.display()
        );
        manifest["inputs"] = read_json(&probed)["inputs"].clone();
        write_json(&path, &manifest);
        relabelled.push((fs::read(&path).unwrap(), path));
    }

    let fresh = read_offsets(&run(changed("fresh")));
    let stale = read_offsets(&run(with_cache(changed("stale"), &stale_cache)));
    for (bytes, path) in &relabelled {
        assert_eq!(
            &fs::read(path).unwrap(),
            bytes,
            "{trigger}: the stale run rewrote {}, so it did not read the warm blocks",
            path.display()
        );
    }
    let cached = read_offsets(&run(with_cache(changed("cached"), &cache)));
    assert_cached_equals_fresh(trigger, &stale, &fresh, &cached);
}

/// Complete covariates `PC1`, `PC2`; `seed` picks their values.
fn write_covariates(path: &Path, ids: &[String], seed: u64) {
    let pc = |offset: u64| -> Vec<f64> {
        (0..ids.len() as u64)
            .map(|s| ((s * 40_503 + (seed + offset) * 7_919) % 997) as f64 / 498.5 - 1.0)
            .collect()
    };
    write_table(
        path,
        vec![
            Series::new("person_id".into(), ids.to_vec()).into(),
            Series::new("PC1".into(), pc(11)).into(),
            Series::new("PC2".into(), pc(23)).into(),
        ],
    );
}

#[test]
fn covariate_value_change_under_the_same_universe_recomputes() {
    let tmp = tempfile::tempdir().unwrap();
    let panel = p0_panel(tmp.path());
    let ids = sample_ids();
    let covariates = |seed: u64| {
        let path = tmp.path().join(format!("cov-{seed}.parquet"));
        write_covariates(&path, &ids, seed);
        path.to_str().unwrap().to_string()
    };
    let (before, after) = (covariates(0), covariates(1));
    let with_covariates = |name: &str, path: &str| SimpleWgrConfig {
        covariate_data_path: path.to_string(),
        ..p0(&panel, name)
    };

    assert_change_recomputes(
        "covariate values",
        tmp.path(),
        with_covariates("warm", &before),
        |name| with_covariates(name, &after),
    );
}

#[test]
fn phenotype_value_change_without_missingness_change_recomputes() {
    let tmp = tempfile::tempdir().unwrap();
    let panel = p0_panel(tmp.path());
    let ids = sample_ids();
    let variants = genotypes(&ids);
    let changed = tmp.path().join("pheno-seed-5.parquet");
    write_complete_phenotypes(&changed, &ids, &variants, &[("p0", 5)]);

    assert_change_recomputes("phenotype values", tmp.path(), p0(&panel, "warm"), |name| {
        SimpleWgrConfig {
            phenotype_data_path: changed.to_str().unwrap().to_string(),
            ..p0(&panel, name)
        }
    });
}

/// A forced rewrite at a larger block size replaces the entry; a later run at
/// the original block size must not read those wider blocks.
#[test]
fn block_size_change_after_a_forced_rewrite_recomputes() {
    let tmp = tempfile::tempdir().unwrap();
    let panel = p0_panel(tmp.path());
    let mut forced = p0(&panel, "forced");
    forced.block_size *= 2;
    forced.force_recompute_level0 = true;

    assert_change_recomputes("block size", tmp.path(), forced, |name| p0(&panel, name));
}

/// An entry that lost a block file, as after a truncated save or a
/// concurrent rewrite, is incomplete and must not be read. The stale
/// baseline is the same entry with the lost block dropped from its
/// manifest, which a cached run then reads as complete.
#[test]
fn entry_missing_a_block_file_recomputes() {
    let tmp = tempfile::tempdir().unwrap();
    let panel = p0_panel(tmp.path());
    let cache = tmp.path().join("cache");
    let stale_cache = tmp.path().join("stale-cache");

    run(with_cache(p0(&panel, "warm"), &cache));
    let mut blocks = phenotype_files(&cache, "p0", &|name| name.starts_with("level0_"));
    blocks.sort();
    assert!(blocks.len() > 1, "the fixture spans several blocks");
    let lost = blocks.last().unwrap().clone();
    fs::remove_file(&lost).unwrap();
    copy_dir(&cache, &stale_cache);
    let lost_name = lost.file_name().unwrap().to_str().unwrap();
    let manifests = files_named(&stale_cache, "manifest.json");
    assert_eq!(manifests.len(), 1, "one manifest");
    let manifest_path = &manifests[0];
    let mut manifest = read_json(manifest_path);
    manifest["blocks"]
        .as_array_mut()
        .unwrap()
        .retain(|name| name != lost_name);
    write_json(manifest_path, &manifest);
    let trimmed = fs::read(manifest_path).unwrap();

    let fresh = read_offsets(&run(p0(&panel, "fresh")));
    let stale = read_offsets(&run(with_cache(p0(&panel, "stale"), &stale_cache)));
    assert_eq!(
        fs::read(manifest_path).unwrap(),
        trimmed,
        "the stale run rewrote the trimmed entry, so it did not read it"
    );
    let cached = read_offsets(&run(with_cache(p0(&panel, "cached"), &cache)));
    assert_cached_equals_fresh("missing block file", &stale, &fresh, &cached);
}

/// Two allowlists of the same length that keep different variants: the
/// variant count, and so the lambda grid, is the same, but Level 0 is not.
#[test]
fn variant_selection_change_with_the_same_count_recomputes() {
    let tmp = tempfile::tempdir().unwrap();
    let panel = p0_panel(tmp.path());
    let variants = genotypes(&sample_ids());
    let allowlist = |name: &str, dropped: std::ops::Range<usize>| {
        let path = tmp.path().join(name);
        let kept: Vec<String> = variants
            .iter()
            .enumerate()
            .filter(|(v, _)| !dropped.contains(v))
            .map(|(_, variant)| variant.variant_id.clone())
            .collect();
        write_id_file(&path, &kept);
        path.to_str().unwrap().to_string()
    };
    let first = allowlist("first.txt", 0..4);
    let second = allowlist("second.txt", 4..8);
    let selecting = |name: &str, list: &str| SimpleWgrConfig {
        variants: Some(list.to_string()),
        ..p0(&panel, name)
    };

    assert_change_recomputes(
        "variant selection",
        tmp.path(),
        selecting("warm", &first),
        |name| selecting(name, &second),
    );
}

/// `p1` misses the first 40 samples, which `p0` keeps in the universe, so
/// the two gram strategies fit `p1` on different folds.
#[test]
fn gram_strategy_change_recomputes() {
    let tmp = tempfile::tempdir().unwrap();
    let ids = sample_ids();
    let variants = genotypes(&ids);
    let panel = Panel::write(tmp.path().join("panel"), &ids, &variants);
    write_quantitative_phenotypes(panel.phenotype_path(), &ids, &variants);
    let both = |name: &str, gram_strategy: GramStrategy| SimpleWgrConfig {
        target_phenotypes: vec!["p0".to_string(), "p1".to_string()],
        gram_strategy,
        ..panel.config(name)
    };
    assert_eq!(GramStrategy::default(), GramStrategy::Independent);

    assert_change_recomputes(
        "gram strategy",
        tmp.path(),
        both("warm", GramStrategy::Independent),
        |name| both(name, GramStrategy::SharedCorrected),
    );
}

/// A fold-assignments TSV for `p0` that puts sample `i` in fold `fold_of(i)`.
fn write_folds(path: &Path, ids: &[String], fold_of: impl Fn(usize) -> usize) {
    let mut text = "phenotype_id\tfold_k\tn_samples\tsample_ids\n".to_string();
    for fold in 0..5 {
        let members: Vec<&str> = (0..ids.len())
            .filter(|&i| fold_of(i) == fold)
            .map(|i| ids[i].as_str())
            .collect();
        text += &format!("p0\t{fold}\t{}\t{}\n", members.len(), members.join(","));
    }
    fs::write(path, text).unwrap();
}

#[test]
fn loaded_fold_assignment_change_recomputes() {
    let tmp = tempfile::tempdir().unwrap();
    let panel = p0_panel(tmp.path());
    let ids = sample_ids();
    let consecutive = tmp.path().join("consecutive.tsv");
    let round_robin = tmp.path().join("round_robin.tsv");
    write_folds(&consecutive, &ids, |i| i * 5 / ids.len());
    write_folds(&round_robin, &ids, |i| i % 5);
    let loading = |name: &str, folds: &Path| SimpleWgrConfig {
        load_fold_assignments_path: Some(folds.to_str().unwrap().to_string()),
        ..p0(&panel, name)
    };

    assert_change_recomputes(
        "loaded folds",
        tmp.path(),
        loading("warm", &consecutive),
        |name| loading(name, &round_robin),
    );
}

#[test]
fn covariate_subset_change_recomputes() {
    let tmp = tempfile::tempdir().unwrap();
    let panel = p0_panel(tmp.path());

    assert_change_recomputes("covariate subset", tmp.path(), p0(&panel, "warm"), |name| {
        SimpleWgrConfig {
            covariate_list: Some(vec!["PC1".to_string()]),
            ..p0(&panel, name)
        }
    });
}

/// Variant QC drops the fixture's rare sites (MAC 50) in both runs, and two
/// allowlists that skip different common sites keep the same survivor count.
#[test]
fn variant_qc_survivor_change_with_the_same_count_recomputes() {
    let tmp = tempfile::tempdir().unwrap();
    let panel = p0_panel(tmp.path());
    let variants = genotypes(&sample_ids());
    let allowlist = |name: &str, dropped: std::ops::Range<usize>| {
        let path = tmp.path().join(name);
        let kept: Vec<String> = variants
            .iter()
            .enumerate()
            .filter(|(v, _)| !dropped.contains(v))
            .map(|(_, variant)| variant.variant_id.clone())
            .collect();
        write_id_file(&path, &kept);
        path.to_str().unwrap().to_string()
    };
    let (first, second) = (allowlist("first.txt", 1..5), allowlist("second.txt", 7..11));
    let screened = |name: &str, list: &str| SimpleWgrConfig {
        variants: Some(list.to_string()),
        variant_qc: VariantQcCliPolicy {
            global_defaults: SampleSetVariantQcConfig {
                min_mac: Some(60),
                ..SampleSetVariantQcConfig::default()
            },
            ..VariantQcCliPolicy::default()
        },
        ..p0(&panel, name)
    };

    assert_change_recomputes(
        "variant QC survivors",
        tmp.path(),
        screened("warm", &first),
        |name| screened(name, &second),
    );
}

/// The same variants, ids, and samples with different genotypes, written as
/// a new dataset: only its `metadata.json` write time tells them apart.
#[test]
fn rewritten_genotype_dataset_recomputes() {
    let tmp = tempfile::tempdir().unwrap();
    let panel = p0_panel(tmp.path());
    let ids = sample_ids();
    let variants = genotypes(&ids);
    let rewritten: Vec<ETXRoaringGenotype> = variants
        .iter()
        .enumerate()
        .map(|(v, variant)| {
            let mut variant = variant.clone();
            if v % 3 == 0 {
                std::mem::swap(&mut variant.hets, &mut variant.encoded_homs);
            }
            variant
        })
        .collect();
    let other = Panel::write(tmp.path().join("rewritten"), &ids, &rewritten);
    write_complete_phenotypes(other.phenotype_path(), &ids, &variants, &[("p0", 0)]);

    assert_change_recomputes(
        "rewritten dataset",
        tmp.path(),
        p0(&panel, "warm"),
        |name| p0(&other, name),
    );
}

/// Positive control: with no input changed, the cached run reads the entry,
/// so the tests above fail only because their one change is noticed.
#[test]
fn unchanged_inputs_reuse_the_entry() {
    let tmp = tempfile::tempdir().unwrap();
    let panel = p0_panel(tmp.path());
    let cache = tmp.path().join("cache");

    run(with_cache(p0(&panel, "warm"), &cache));
    let fresh = read_offsets(&run(p0(&panel, "fresh")));
    assert!(scramble_level0_predictions(&cache, "p0") > 0);
    let cached = read_offsets(&run(with_cache(p0(&panel, "cached"), &cache)));

    assert!(
        max_offset_gap(&fresh, &cached) > 1e-3,
        "a run with unchanged inputs must read the cached blocks"
    );
}
