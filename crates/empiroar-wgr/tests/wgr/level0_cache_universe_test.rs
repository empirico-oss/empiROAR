//! The WGR Level 0 cache returns only blocks that belong to the run asking.
//!
//! Cached rows are addressed by index into the sample universe they were built
//! on, so a cache warmed under one universe must never feed a run whose
//! universe differs, including one of the same size. Within a universe, a
//! phenotype reads only its own blocks, and only when its manifest
//! (`manifest.json`) matches the run.

use std::fs;
use std::path::{Path, PathBuf};

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_wgr::run::run_simple_wgr_loco_generation;
use empiroar_wgr::SimpleWgrConfig;
use polars::prelude::*;

use crate::multi_cohort_equality_test::{
    assert_offsets_close, genotypes, sample_ids, write_id_file, Offsets, Panel,
};
use crate::phenotype_batch_equality_test::read_offsets;

/// Samples `S000`..`S039`: missing from `p1`, or from one covariate file.
const N_HEAD: usize = 40;

fn dosage(variant: &ETXRoaringGenotype, sample: u32) -> f64 {
    if variant.encoded_homs.contains(sample) {
        2.0
    } else if variant.hets.contains(sample) {
        1.0
    } else {
        0.0
    }
}

/// Additive genetic score with per-trait weights plus deterministic noise.
fn liability(variants: &[ETXRoaringGenotype], sample: usize, seed: usize) -> f64 {
    let genetic: f64 = variants
        .iter()
        .enumerate()
        .map(|(v, variant)| ((v + seed) % 5) as f64 * 0.2 * dosage(variant, sample as u32))
        .sum();
    let noise = ((sample as u64 * 2_654_435_761 + seed as u64 * 97) % 1_000) as f64 / 500.0 - 1.0;
    genetic + noise
}

pub(crate) fn write_table(path: &Path, columns: Vec<Column>) {
    let mut frame = DataFrame::new_infer_height(columns).unwrap();
    let mut file = fs::File::create(path).unwrap();
    ParquetWriter::new(&mut file).finish(&mut frame).unwrap();
}

/// Complete quantitative traits, one column per `(name, seed)`.
pub(crate) fn write_complete_phenotypes(
    path: &Path,
    ids: &[String],
    variants: &[ETXRoaringGenotype],
    traits: &[(&str, usize)],
) {
    let mut columns: Vec<Column> = vec![Series::new("person_id".into(), ids.to_vec()).into()];
    for &(name, seed) in traits {
        let values: Vec<f64> = (0..ids.len())
            .map(|s| liability(variants, s, seed))
            .collect();
        columns.push(Series::new(name.into(), values).into());
    }
    write_table(path, columns);
}

/// `p0` is complete; `p1` is missing for the first `N_HEAD` samples.
pub(crate) fn write_quantitative_phenotypes(
    path: &Path,
    ids: &[String],
    variants: &[ETXRoaringGenotype],
) {
    let p0: Vec<f64> = (0..ids.len()).map(|s| liability(variants, s, 0)).collect();
    let p1: Vec<Option<f64>> = (0..ids.len())
        .map(|s| (s >= N_HEAD).then(|| liability(variants, s, 1)))
        .collect();
    write_table(
        path,
        vec![
            Series::new("person_id".into(), ids.to_vec()).into(),
            Series::new("p0".into(), p0).into(),
            Series::new("p1".into(), p1).into(),
        ],
    );
}

/// A complete binary trait: cases are samples above the median liability.
fn write_binary_phenotype(path: &Path, ids: &[String], variants: &[ETXRoaringGenotype]) {
    let scores: Vec<f64> = (0..ids.len()).map(|s| liability(variants, s, 2)).collect();
    let mut sorted = scores.clone();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    let case: Vec<f64> = scores
        .iter()
        .map(|&score| f64::from(u8::from(score > median)))
        .collect();
    write_table(
        path,
        vec![
            Series::new("person_id".into(), ids.to_vec()).into(),
            Series::new("case".into(), case).into(),
        ],
    );
}

/// Covariates missing for the samples `missing` selects; under
/// `allow_missing_covariates` those samples leave the run's universe.
fn write_covariates(path: &Path, ids: &[String], missing: impl Fn(usize) -> bool) {
    let pc = |seed: u64| -> Vec<Option<f64>> {
        (0..ids.len())
            .map(|s| {
                (!missing(s))
                    .then(|| ((s as u64 * 40_503 + seed * 7_919) % 997) as f64 / 498.5 - 1.0)
            })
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

/// `cfg` with the Level 0 cache under `cache`. A build without a full commit never
/// reads or writes the cache, so every cache test would fail for that reason.
pub(crate) fn with_cache(mut cfg: SimpleWgrConfig, cache: &Path) -> SimpleWgrConfig {
    let commit = empiroar_runtime::run_metadata::get_git_commit_hash_full();
    assert!(
        commit.len() == 40 && commit.bytes().all(|b| b.is_ascii_hexdigit()),
        "this build has no full commit ({commit}), so the Level 0 cache is disabled; \
         build with GIT_COMMIT_HASH set to a 40-character SHA, or from a git checkout"
    );
    cfg.enable_level0_caching = true;
    cfg.level0_cache_dir = Some(cache.to_str().unwrap().to_string());
    cfg
}

pub(crate) fn run(cfg: SimpleWgrConfig) -> PathBuf {
    let output = PathBuf::from(&cfg.output_path);
    run_simple_wgr_loco_generation(cfg).expect("wgr run");
    output
}

/// The per-universe cache directories of the implicit cohort, sorted.
fn universe_dirs(cache: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = fs::read_dir(cache.join("all_samples"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.is_dir()
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("universe-"))
        })
        .collect();
    dirs.sort();
    dirs
}

/// The single universe directory holding `n` samples.
fn universe_dir_of_size(cache: &Path, n: usize) -> PathBuf {
    let prefix = format!("universe-{n}-");
    let matching: Vec<PathBuf> = universe_dirs(cache)
        .into_iter()
        .filter(|dir| {
            dir.file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .starts_with(&prefix)
        })
        .collect();
    assert_eq!(matching.len(), 1, "one {n}-sample universe: {matching:?}");
    matching.into_iter().next().unwrap()
}

/// The cache directory of `phenotype`: `phenotype-` plus the hex of its id.
fn phenotype_dir_name(phenotype: &str) -> String {
    let hex: String = phenotype.bytes().map(|b| format!("{b:02x}")).collect();
    format!("phenotype-{hex}")
}

/// Every file under `dir`, at any depth, whose parent is `phenotype`'s cache
/// directory and whose name satisfies `keep`.
pub(crate) fn phenotype_files(
    dir: &Path,
    phenotype: &str,
    keep: &dyn Fn(&str) -> bool,
) -> Vec<PathBuf> {
    let wanted = phenotype_dir_name(phenotype);
    let mut found = Vec::new();
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            found.extend(phenotype_files(&path, phenotype, keep));
        } else if path
            .parent()
            .and_then(Path::file_name)
            .and_then(|n| n.to_str())
            == Some(wanted.as_str())
            && path.file_name().and_then(|n| n.to_str()).is_some_and(keep)
        {
            found.push(path);
        }
    }
    found
}

/// Reverses the predictions of each cached block of `phenotype`, so every
/// sample reads another sample's values. The files stay valid cache files.
pub(crate) fn scramble_level0_predictions(dir: &Path, phenotype: &str) -> usize {
    let blocks = phenotype_files(dir, phenotype, &|name| name.starts_with("level0_"));
    for path in &blocks {
        let frame = ParquetReader::new(fs::File::open(path).unwrap())
            .finish()
            .unwrap();
        let mut frame = frame
            .lazy()
            .with_column(col("prediction_value").reverse())
            .collect()
            .unwrap();
        let mut file = fs::File::create(path).unwrap();
        ParquetWriter::new(&mut file).finish(&mut frame).unwrap();
    }
    blocks.len()
}

pub(crate) fn max_offset_gap(expected: &Offsets, actual: &Offsets) -> f64 {
    expected
        .iter()
        .map(|(key, value)| (value - actual[key]).abs())
        .fold(0.0, f64::max)
}

/// Run A on `[p1]` warms the cache under S040..S399. Run B on `[p0, p1]`
/// has universe S000..S399 and must not read p1's blocks back by index.
/// Run D repeats B's universe and must equal the reference; run E, after
/// p1's blocks in B's universe are scrambled, must differ, which proves the
/// repeated universe reads B's cache rather than recomputing.
#[test]
fn level0_cache_is_not_reused_under_a_larger_universe() {
    let tmp = tempfile::tempdir().unwrap();
    let ids = sample_ids();
    let variants = genotypes(&ids);
    let panel = Panel::write(tmp.path().join("panel"), &ids, &variants);
    write_quantitative_phenotypes(panel.phenotype_path(), &ids, &variants);
    let cache = tmp.path().join("cache");
    let both = |cfg: SimpleWgrConfig| SimpleWgrConfig {
        target_phenotypes: vec!["p0".to_string(), "p1".to_string()],
        ..cfg
    };

    let mut warm = with_cache(panel.config("a"), &cache);
    warm.target_phenotypes = vec!["p1".to_string()];
    run(warm);
    let reused = read_offsets(&run(both(with_cache(panel.config("b"), &cache))));
    let expected = read_offsets(&run(both(panel.config("c"))));

    assert_offsets_close(&expected, &reused);
    let dirs = universe_dirs(&cache);
    assert_eq!(dirs.len(), 2, "runs A and B each key their own universe");

    let rerun = read_offsets(&run(both(with_cache(panel.config("d"), &cache))));
    assert_offsets_close(&expected, &rerun);
    assert_eq!(universe_dirs(&cache), dirs, "run D reuses run B's universe");

    let full_universe = universe_dir_of_size(&cache, ids.len());
    assert!(scramble_level0_predictions(&full_universe, "p1") > 0);
    let scrambled = read_offsets(&run(both(with_cache(panel.config("e"), &cache))));
    assert!(
        max_offset_gap(
            &phenotype_offsets(&expected, "p1"),
            &phenotype_offsets(&scrambled, "p1")
        ) > 1e-3,
        "a run on B's universe must read B's cached blocks"
    );
}

/// Runs A and B fit 360 samples each, but A drops S360..S399 and B drops
/// S000..S039 for missing covariates. Run A's cache stays fully warm, so run B
/// must ignore a complete same-size cache and still equal a fresh run.
#[test]
fn binary_offsets_equal_a_fresh_run_under_a_same_size_universe() {
    let tmp = tempfile::tempdir().unwrap();
    let ids = sample_ids();
    let variants = genotypes(&ids);
    let panel = Panel::write(tmp.path().join("panel"), &ids, &variants);
    write_binary_phenotype(panel.phenotype_path(), &ids, &variants);
    let tail_missing = tmp.path().join("cov_tail_missing.parquet");
    let head_missing = tmp.path().join("cov_head_missing.parquet");
    write_covariates(&tail_missing, &ids, |s| s >= ids.len() - N_HEAD);
    write_covariates(&head_missing, &ids, |s| s < N_HEAD);
    let cache = tmp.path().join("cache");
    let binary = |name: &str, covariates: &Path| {
        let mut cfg = panel.config(name);
        cfg.target_phenotypes = vec!["case".to_string()];
        cfg.trait_type = Some("binary".to_string());
        cfg.covariate_data_path = covariates.to_str().unwrap().to_string();
        cfg.allow_missing_covariates = true;
        cfg
    };

    run(with_cache(binary("a", &tail_missing), &cache));
    let reused = read_offsets(&run(with_cache(binary("b", &head_missing), &cache)));
    let expected = read_offsets(&run(binary("c", &head_missing)));

    assert_offsets_close(&expected, &reused);
    assert_eq!(
        universe_dirs(&cache).len(),
        2,
        "two 360-sample universes must key two directories"
    );
}

/// `force_recompute_level0` ignores a valid but wrong cache and replaces it.
#[test]
fn force_recompute_writes_the_level0_cache_but_never_reads_it() {
    let tmp = tempfile::tempdir().unwrap();
    let ids = sample_ids();
    let variants = genotypes(&ids);
    let panel = Panel::write(tmp.path().join("panel"), &ids, &variants);
    write_quantitative_phenotypes(panel.phenotype_path(), &ids, &variants);
    let cache = tmp.path().join("cache");
    let both = |cfg: SimpleWgrConfig| SimpleWgrConfig {
        target_phenotypes: vec!["p0".to_string(), "p1".to_string()],
        ..cfg
    };

    run(both(with_cache(panel.config("warm"), &cache)));
    let expected = read_offsets(&run(both(panel.config("reference"))));
    let universe = universe_dir_of_size(&cache, ids.len());
    assert!(scramble_level0_predictions(&universe, "p1") > 0);

    let scrambled = read_offsets(&run(both(with_cache(panel.config("scrambled"), &cache))));
    assert!(
        max_offset_gap(&expected, &scrambled) > 1e-3,
        "a cached run must read the scrambled blocks, or this test proves nothing"
    );

    let mut forced = both(with_cache(panel.config("forced"), &cache));
    forced.force_recompute_level0 = true;
    assert_offsets_close(&expected, &read_offsets(&run(forced)));

    let after = read_offsets(&run(both(with_cache(panel.config("after"), &cache))));
    assert_offsets_close(&expected, &after);
}

fn phenotype_offsets(offsets: &Offsets, phenotype: &str) -> Offsets {
    offsets
        .iter()
        .filter(|(key, _)| key.0 == phenotype)
        .map(|(key, value)| (key.clone(), *value))
        .collect()
}

/// `bmi` is a prefix of `bmi_adj` up to `_`, which once separated the
/// phenotype from the chromosome in a cache file name. One warm run caches
/// both in the same universe; then `bmi_adj`'s blocks are scrambled. A cached
/// `bmi` run must still equal a fresh one, and a cached `bmi_adj` run must
/// differ, which proves both runs read the cache.
#[test]
fn cached_phenotype_reads_only_its_own_blocks_when_its_id_prefixes_another() {
    let tmp = tempfile::tempdir().unwrap();
    let ids = sample_ids();
    let variants = genotypes(&ids);
    let panel = Panel::write(tmp.path().join("panel"), &ids, &variants);
    write_complete_phenotypes(
        panel.phenotype_path(),
        &ids,
        &variants,
        &[("bmi", 3), ("bmi_adj", 4)],
    );
    let cache = tmp.path().join("cache");
    let only = |name: &str, phenotype: &str| SimpleWgrConfig {
        target_phenotypes: vec![phenotype.to_string()],
        ..panel.config(name)
    };
    let fresh = |phenotype: &str| {
        phenotype_offsets(
            &read_offsets(&run(only(&format!("{phenotype}-fresh"), phenotype))),
            phenotype,
        )
    };
    let cached = |phenotype: &str| {
        phenotype_offsets(
            &read_offsets(&run(with_cache(
                only(&format!("{phenotype}-cached"), phenotype),
                &cache,
            ))),
            phenotype,
        )
    };

    let mut warm = with_cache(panel.config("warm"), &cache);
    warm.target_phenotypes = vec!["bmi".to_string(), "bmi_adj".to_string()];
    run(warm);
    assert!(scramble_level0_predictions(&cache, "bmi_adj") > 0);

    assert_offsets_close(&fresh("bmi"), &cached("bmi"));
    assert!(
        max_offset_gap(&fresh("bmi_adj"), &cached("bmi_adj")) > 1e-3,
        "the cached bmi_adj run must read its scrambled blocks"
    );
}

/// Warms `p0`'s cache, scrambles its blocks, applies `edit` to its
/// manifest, and requires the next cached run to equal a fresh run: an entry
/// whose manifest is not valid must be recomputed.
fn assert_recomputed_after_manifest_edit(edit: impl Fn(&Path)) {
    let tmp = tempfile::tempdir().unwrap();
    let ids = sample_ids();
    let variants = genotypes(&ids);
    let panel = Panel::write(tmp.path().join("panel"), &ids, &variants);
    write_complete_phenotypes(panel.phenotype_path(), &ids, &variants, &[("p0", 0)]);
    let cache = tmp.path().join("cache");
    let p0 = |name: &str| SimpleWgrConfig {
        target_phenotypes: vec!["p0".to_string()],
        ..panel.config(name)
    };

    run(with_cache(p0("warm"), &cache));
    let expected = read_offsets(&run(p0("fresh")));
    assert!(scramble_level0_predictions(&cache, "p0") > 0);
    let markers = phenotype_files(&cache, "p0", &|name| name == "manifest.json");
    assert_eq!(markers.len(), 1, "one manifest: {markers:?}");
    edit(&markers[0]);

    assert_offsets_close(
        &expected,
        &read_offsets(&run(with_cache(p0("cached"), &cache))),
    );
}

#[test]
fn blocks_without_a_manifest_are_recomputed() {
    assert_recomputed_after_manifest_edit(|manifest| fs::remove_file(manifest).unwrap());
}

#[test]
fn blocks_with_an_unparsable_manifest_are_recomputed() {
    assert_recomputed_after_manifest_edit(|manifest| fs::write(manifest, "not json").unwrap());
}

/// The fixture's 48 variants spread over three chromosomes instead of two.
fn three_chromosome_genotypes(ids: &[String]) -> Vec<ETXRoaringGenotype> {
    let mut variants = genotypes(ids);
    let n = variants.len();
    for (v, variant) in variants.iter_mut().enumerate() {
        variant.variant_id = format!("chr{}:{}:A:T", 1 + v * 3 / n, 1000 + v);
    }
    variants
}

/// An unfiltered run caches chr1..chr3. Two runs follow with a `--variants`
/// allowlist that keeps only chr2..chr3, so Level 0 has fewer blocks. The
/// first filtered run rewrites the cache; the second must read only the
/// chr2..chr3 blocks, not the chr1 blocks the unfiltered run left behind.
/// Scrambling those blocks then changes the result, so the second run did
/// read the cache.
#[test]
fn rewrite_for_fewer_blocks_leaves_no_stale_blocks() {
    let tmp = tempfile::tempdir().unwrap();
    let ids = sample_ids();
    let variants = three_chromosome_genotypes(&ids);
    let panel = Panel::write(tmp.path().join("panel"), &ids, &variants);
    write_complete_phenotypes(panel.phenotype_path(), &ids, &variants, &[("p0", 0)]);
    let allowlist = tmp.path().join("chr2_chr3.txt");
    let kept: Vec<String> = variants
        .iter()
        .map(|variant| variant.variant_id.clone())
        .filter(|id| !id.starts_with("chr1:"))
        .collect();
    write_id_file(&allowlist, &kept);
    let cache = tmp.path().join("cache");
    let p0 = |name: &str, filtered: bool| SimpleWgrConfig {
        target_phenotypes: vec!["p0".to_string()],
        chromosomes: vec!["chr1".to_string(), "chr2".to_string(), "chr3".to_string()],
        variants: filtered.then(|| allowlist.to_str().unwrap().to_string()),
        ..panel.config(name)
    };

    run(with_cache(p0("unfiltered", false), &cache));
    run(with_cache(p0("filtered-rewrite", true), &cache));
    let expected = read_offsets(&run(p0("filtered-fresh", true)));
    let cached = read_offsets(&run(with_cache(p0("filtered-cached", true), &cache)));

    assert_offsets_close(&expected, &cached);
    assert!(scramble_level0_predictions(&cache, "p0") > 0);
    let scrambled = read_offsets(&run(with_cache(p0("filtered-scrambled", true), &cache)));
    assert!(
        max_offset_gap(&expected, &scrambled) > 1e-3,
        "the filtered cached run must read the rewritten blocks"
    );
}

/// `p0` is complete and `p1` is missing exactly the samples `missing` selects.
fn write_p0_and_p1(
    path: &Path,
    ids: &[String],
    variants: &[ETXRoaringGenotype],
    missing: impl Fn(usize) -> bool,
) {
    let p0: Vec<f64> = (0..ids.len()).map(|s| liability(variants, s, 0)).collect();
    let p1: Vec<Option<f64>> = (0..ids.len())
        .map(|s| (!missing(s)).then(|| liability(variants, s, 1)))
        .collect();
    write_table(
        path,
        vec![
            Series::new("person_id".into(), ids.to_vec()).into(),
            Series::new("p0".into(), p0).into(),
            Series::new("p1".into(), p1).into(),
        ],
    );
}

/// The universe is every sample any requested phenotype has, so `p0` keeps
/// S000..S039 in it whatever `p1` does. Changing which of those samples `p1`
/// has leaves the universe key unchanged; `p1`'s cached blocks were fitted on
/// another sample set and must not be reused.
fn assert_missingness_change_recomputes(
    before: impl Fn(usize) -> bool,
    after: impl Fn(usize) -> bool,
) {
    let tmp = tempfile::tempdir().unwrap();
    let ids = sample_ids();
    let variants = genotypes(&ids);
    let panel = Panel::write(tmp.path().join("panel"), &ids, &variants);
    let cache = tmp.path().join("cache");
    let both = |cfg: SimpleWgrConfig| SimpleWgrConfig {
        target_phenotypes: vec!["p0".to_string(), "p1".to_string()],
        ..cfg
    };

    write_p0_and_p1(panel.phenotype_path(), &ids, &variants, before);
    run(both(with_cache(panel.config("warm"), &cache)));
    write_p0_and_p1(panel.phenotype_path(), &ids, &variants, after);
    let expected = read_offsets(&run(both(panel.config("fresh"))));
    let cached = read_offsets(&run(both(with_cache(panel.config("cached"), &cache))));

    assert_offsets_close(
        &phenotype_offsets(&expected, "p1"),
        &phenotype_offsets(&cached, "p1"),
    );
    assert_eq!(
        universe_dirs(&cache).len(),
        1,
        "the universe did not change"
    );
}

#[test]
fn phenotype_gaining_samples_inside_an_unchanged_universe_is_recomputed() {
    assert_missingness_change_recomputes(|s| s < N_HEAD, |_| false);
}

#[test]
fn phenotype_losing_samples_inside_an_unchanged_universe_is_recomputed() {
    assert_missingness_change_recomputes(|_| false, |s| s < N_HEAD);
}

pub(crate) fn files_named(dir: &Path, name: &str) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            found.extend(files_named(&path, name));
        } else if path.file_name().and_then(|n| n.to_str()) == Some(name) {
            found.push(path);
        }
    }
    found
}

/// A cache directory that is a regular file cannot be read or written. The
/// run warns, computes Level 0 fresh, and leaves no manifest.
#[test]
fn cache_dir_that_is_a_regular_file_falls_back_to_a_fresh_run() {
    let tmp = tempfile::tempdir().unwrap();
    let ids = sample_ids();
    let variants = genotypes(&ids);
    let panel = Panel::write(tmp.path().join("panel"), &ids, &variants);
    write_complete_phenotypes(panel.phenotype_path(), &ids, &variants, &[("p0", 0)]);
    let not_a_dir = tmp.path().join("cache-file");
    fs::write(&not_a_dir, b"not a directory").unwrap();
    let p0 = |name: &str| SimpleWgrConfig {
        target_phenotypes: vec!["p0".to_string()],
        ..panel.config(name)
    };

    let expected = read_offsets(&run(p0("fresh")));
    let cached = read_offsets(&run(with_cache(p0("cached"), &not_a_dir)));

    assert_offsets_close(&expected, &cached);
    assert!(not_a_dir.is_file(), "the run must not replace the file");
    assert!(files_named(tmp.path(), "manifest.json").is_empty());
}
