//! Multi-cohort WGR equals the sequential single-cohort path.
//!
//! One invocation with two sample sets must emit the same LOCO offsets as two
//! invocations restricted to those same memberships. A sample-set subset must
//! match a ROAR physically reduced to those samples. A per-cohort variant
//! filter (MAC threshold or allowlist) must match a ROAR physically reduced
//! to the variants that cohort kept.
//!
//! The fixture spans two chromosomes. With one chromosome, the LOCO offset
//! for that chromosome subtracts every Level 0 block and is float noise, so
//! any two runs would compare equal.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_storage::WriteMode;
use empiroar_variant_ops::VariantQcCliPolicy;
use empiroar_wgr::run::run_simple_wgr_loco_generation;
use empiroar_wgr::SimpleWgrConfig;
use polars::prelude::*;
use serde_json::Value;

const PHENOTYPE: &str = "pheno";
const N_SAMPLES: usize = 400;
const N_VARIANTS: usize = 48;
const CHROMOSOMES: [&str; 2] = ["chr1", "chr2"];
/// Smaller than a block, so row groups split across block boundaries.
const ROWS_PER_ROW_GROUP: usize = 10;
const BLOCK_SIZE: usize = 8;
const MIN_MAC: u32 = 8;
/// Rare sites are carried only in the left half, so `MIN_MAC` drops all of
/// them from RIGHT and none from LEFT.
const N_RARE: u64 = 8;
/// Smallest max |offset| a meaningful run produces on this fixture.
const MIN_OFFSET_SIGNAL: f64 = 1e-2;

fn is_rare(v: usize) -> bool {
    v % 6 == 0
}

fn chromosome(v: usize) -> &'static str {
    CHROMOSOMES[v * CHROMOSOMES.len() / N_VARIANTS]
}

fn mix(a: u64, b: u64) -> u64 {
    let mut h = a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    h ^= h >> 31;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^ (h >> 29)
}

/// Deterministic value in `[-1, 1)`.
fn unit_noise(sample: usize, seed: u64) -> f64 {
    (mix(sample as u64, seed) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
}

/// Dosage of variant `v` for the sample with master index `sample`.
fn dosage(v: usize, sample: usize) -> u8 {
    if is_rare(v) {
        u8::from(sample < N_SAMPLES / 2 && sample % 4 == 0)
    } else {
        match mix(v as u64 + 1_000, sample as u64) % 4 {
            0 => 0,
            3 => 2,
            _ => 1,
        }
    }
}

pub(crate) fn sample_ids() -> Vec<String> {
    (0..N_SAMPLES).map(|i| format!("S{i:03}")).collect()
}

/// Master index encoded in a fixture sample id. Phenotypes and covariates are
/// keyed by it so a subsetted table keeps each sample's values.
fn master_index(id: &str) -> usize {
    id[1..].parse().unwrap()
}

pub(crate) fn genotypes(ids: &[String]) -> Vec<ETXRoaringGenotype> {
    (0..N_VARIANTS)
        .map(|v| {
            let mut genotype =
                ETXRoaringGenotype::new(format!("{}:{}:A:T", chromosome(v), 1000 + v));
            for (idx, id) in ids.iter().enumerate() {
                match dosage(v, master_index(id)) {
                    1 => genotype.hets.add(idx as u32),
                    2 => genotype.encoded_homs.add(idx as u32),
                    _ => {}
                }
            }
            genotype
        })
        .collect()
}

fn write_roar(dir: &Path, ids: &[String], variants: &[ETXRoaringGenotype]) -> PathBuf {
    let path = dir.join("genotypes.roar");
    ParquetGenotypeRepository::build_dataset(variants, ids.to_vec())
        .output_path(path.to_str().unwrap())
        .description("multi-cohort equality fixture")
        .rows_per_batch(ROWS_PER_ROW_GROUP)
        .threads(1)
        .build()
        .expect("roar dataset");
    path
}

fn write_table(path: &Path, frame: &mut DataFrame) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let mut file = fs::File::create(path).unwrap();
    ParquetWriter::new(&mut file)
        .finish(frame)
        .expect("parquet write");
}

/// Additive effects on both chromosomes plus noise, so neither LOCO
/// prediction is empty and Level 1 cannot interpolate the phenotype.
fn write_phenotype(path: &Path, ids: &[String]) {
    let values: Vec<f64> = ids
        .iter()
        .map(|id| {
            let sample = master_index(id);
            let genetic: f64 = (0..N_VARIANTS)
                .filter(|v| !is_rare(*v))
                .map(|v| ((v % 5) as f64 - 2.0) * 0.25 * dosage(v, sample) as f64)
                .sum();
            genetic + 2.0 * unit_noise(sample, 7)
        })
        .collect();
    let mut frame = DataFrame::new_infer_height(vec![
        Series::new("person_id".into(), ids.to_vec()).into(),
        Series::new(PHENOTYPE.into(), values).into(),
    ])
    .unwrap();
    write_table(path, &mut frame);
}

fn write_covariates(path: &Path, ids: &[String]) {
    let pc = |seed: u64| -> Vec<f64> {
        ids.iter()
            .map(|id| unit_noise(master_index(id), seed))
            .collect()
    };
    let mut frame = DataFrame::new_infer_height(vec![
        Series::new("person_id".into(), ids.to_vec()).into(),
        Series::new("PC1".into(), pc(11)).into(),
        Series::new("PC2".into(), pc(23)).into(),
    ])
    .unwrap();
    write_table(path, &mut frame);
}

pub(crate) fn write_id_file(path: &Path, ids: &[String]) {
    fs::write(path, ids.join("\n") + "\n").unwrap();
}

/// A panel on disk (genotypes, phenotypes, covariates) for some samples and
/// variants of the fixture.
pub(crate) struct Panel {
    dir: PathBuf,
    roar: PathBuf,
    phenotype: PathBuf,
    covariate: PathBuf,
}

impl Panel {
    pub(crate) fn write(dir: PathBuf, ids: &[String], variants: &[ETXRoaringGenotype]) -> Self {
        let roar = write_roar(&dir, ids, variants);
        let phenotype = dir.join("pheno.parquet");
        let covariate = dir.join("cov.parquet");
        write_phenotype(&phenotype, ids);
        write_covariates(&covariate, ids);
        Self {
            dir,
            roar,
            phenotype,
            covariate,
        }
    }

    pub(crate) fn config(&self, output_name: &str) -> SimpleWgrConfig {
        SimpleWgrConfig {
            genetic_data_path: self.roar.to_str().unwrap().to_string(),
            phenotype_data_path: self.phenotype.to_str().unwrap().to_string(),
            covariate_data_path: self.covariate.to_str().unwrap().to_string(),
            output_path: self.output(output_name).to_str().unwrap().to_string(),
            num_threads: 1,
            target_phenotypes: vec![PHENOTYPE.to_string()],
            chromosomes: CHROMOSOMES.iter().map(|c| c.to_string()).collect(),
            block_size: BLOCK_SIZE,
            prefetch_depth: 0,
            phenotype_batch_size: None,
            enable_level0_caching: false,
            level0_cache_dir: None,
            force_recompute_level0: false,
            trait_type: Some("quantitative".to_string()),
            sample_set_id: "all_samples".to_string(),
            sample_set_config: None,
            sample_sets: Vec::new(),
            variants: None,
            variant_qc: VariantQcCliPolicy::default(),
            covariate_list: None,
            allow_missing_covariates: false,
            write_mode: WriteMode::Overwrite,
            annotations: Default::default(),
            gram_strategy: empiroar_wgr::GramStrategy::default(),
            emit_fold_assignments: false,
            load_fold_assignments_path: None,
            resource_profile_enabled: false,
            resource_profile_interval_seconds: 10.0,
            resource_profile_output_timeseries: None,
            sample_id_column: "person_id".to_string(),
            level0_schedule: empiroar_wgr::Level0Schedule::InMemory,
            quantitative_sample_floor:
                empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(),
        }
    }

    pub(crate) fn output(&self, name: &str) -> PathBuf {
        self.dir.join("out").join(name)
    }

    pub(crate) fn phenotype_path(&self) -> &Path {
        &self.phenotype
    }
}

/// The full fixture panel plus LEFT/RIGHT cohort membership files.
struct Fixture {
    ids: Vec<String>,
    variants: Vec<ETXRoaringGenotype>,
    full: Panel,
    left: Vec<String>,
    right: Vec<String>,
    left_file: PathBuf,
    right_file: PathBuf,
    _tmp: tempfile::TempDir,
}

impl Fixture {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let ids = sample_ids();
        let variants = genotypes(&ids);
        let full = Panel::write(tmp.path().join("full"), &ids, &variants);
        let left = ids[..N_SAMPLES / 2].to_vec();
        let right = ids[N_SAMPLES / 2..].to_vec();
        let left_file = tmp.path().join("left.txt");
        let right_file = tmp.path().join("right.txt");
        write_id_file(&left_file, &left);
        write_id_file(&right_file, &right);
        Self {
            ids,
            variants,
            full,
            left,
            right,
            left_file,
            right_file,
            _tmp: tmp,
        }
    }

    fn both_cohorts(&self) -> Vec<String> {
        vec![self.cohort("LEFT"), self.cohort("RIGHT")]
    }

    fn cohort(&self, name: &str) -> String {
        let file = match name {
            "LEFT" => &self.left_file,
            "RIGHT" => &self.right_file,
            other => panic!("unknown cohort {other}"),
        };
        format!("{name}={}", file.display())
    }

    /// A panel physically reduced to `keep_samples` and the variants `keep_variant` admits.
    fn reduced(
        &self,
        name: &str,
        keep_samples: &[String],
        keep_variant: impl Fn(usize) -> bool,
    ) -> Panel {
        let (ids, variants) = subset_genotypes(&self.ids, keep_samples, &self.variants);
        let variants: Vec<_> = variants
            .into_iter()
            .enumerate()
            .filter(|(v, _)| keep_variant(*v))
            .map(|(_, variant)| variant)
            .collect();
        Panel::write(self.full.dir.parent().unwrap().join(name), &ids, &variants)
    }

    fn write_variant_list(&self, name: &str, keep_variant: impl Fn(usize) -> bool) -> PathBuf {
        let path = self.full.dir.parent().unwrap().join(name);
        let ids: Vec<String> = self
            .variants
            .iter()
            .enumerate()
            .filter(|(v, _)| keep_variant(*v))
            .map(|(_, variant)| variant.variant_id.clone())
            .collect();
        write_id_file(&path, &ids);
        path
    }
}

fn run(cfg: SimpleWgrConfig) -> std::time::Duration {
    let started = Instant::now();
    run_simple_wgr_loco_generation(cfg).expect("wgr run");
    started.elapsed()
}

pub(crate) type Offsets = BTreeMap<(String, String, String), f64>;

/// `(sample_set_id, chrom, sample_id) -> loco_offset`, read back from the
/// Hive layout. Phenotype is fixed by the fixture.
pub(crate) fn read_offsets(output: &Path) -> Offsets {
    let mut found = BTreeMap::new();
    let mut files = Vec::new();
    collect_parquet(output, &mut files);
    assert!(
        !files.is_empty(),
        "no offset parquet under {}",
        output.display()
    );
    for path in files {
        let rel = path.strip_prefix(output).unwrap();
        let mut sample_set_id = None;
        let mut chrom = None;
        for part in rel.components() {
            let text = part.as_os_str().to_string_lossy();
            if let Some(id) = text.strip_prefix("sample_set_id=") {
                sample_set_id = Some(id.to_string());
            } else if let Some(id) = text.strip_prefix("chrom=") {
                chrom = Some(id.to_string());
            }
        }
        let sample_set_id = sample_set_id.expect("sample_set_id partition");
        let chrom = chrom.expect("chrom partition");
        let frame = ParquetReader::new(fs::File::open(&path).unwrap())
            .finish()
            .unwrap();
        let ids = frame.column("sample_id").unwrap().str().unwrap();
        let offsets = frame.column("loco_offset").unwrap().f64().unwrap();
        for (id, offset) in ids.iter().zip(offsets.iter()) {
            found.insert(
                (
                    sample_set_id.clone(),
                    chrom.clone(),
                    id.unwrap().to_string(),
                ),
                offset.unwrap(),
            );
        }
    }
    found
}

fn collect_parquet(dir: &Path, out: &mut Vec<PathBuf>) {
    if !dir.exists() {
        return;
    }
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect_parquet(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "parquet")
            && !path.starts_with(dir.join("metadata"))
        {
            out.push(path);
        }
    }
}

pub(crate) fn cohort_offsets(offsets: &Offsets, sample_set_id: &str) -> Offsets {
    offsets
        .iter()
        .filter(|(key, _)| key.0 == sample_set_id)
        .map(|(key, value)| (key.clone(), *value))
        .collect()
}

/// Offsets agree to 1e-9 of the run's largest offset.
///
/// Bit-exact when both runs see the same samples and variants on one ROAR. A
/// sample filter reindexes bitmaps before the ridge, and BLAS then disagrees
/// in the last few ulps. The tolerance is relative to the run's scale, not
/// per element, so offsets near zero do not get a loose absolute floor.
pub(crate) fn assert_offsets_close(left: &Offsets, right: &Offsets) {
    assert_eq!(
        left.keys().collect::<Vec<_>>(),
        right.keys().collect::<Vec<_>>(),
        "offset keys differ"
    );
    let scale = left
        .values()
        .chain(right.values())
        .fold(0.0_f64, |max, value| max.max(value.abs()));
    assert!(
        scale >= MIN_OFFSET_SIGNAL,
        "max |offset| is {scale:.3e}; the fixture no longer exercises Level 0"
    );
    let tol = scale * 1e-9;
    let mut max_gap = 0.0_f64;
    for (key, left_value) in left {
        let right_value = right[key];
        let gap = (left_value - right_value).abs();
        max_gap = max_gap.max(gap);
        assert!(
            gap <= tol,
            "offset mismatch at {key:?}: {left_value} vs {right_value} (gap {gap:.3e}, tol {tol:.3e})"
        );
    }
    eprintln!(
        "max offset gap {max_gap:.3e} against scale {scale:.3e} across {} rows",
        left.len()
    );
}

pub(crate) fn read_metadata(output: &Path) -> Value {
    let dir = output.join("metadata");
    let mut files: Vec<_> = fs::read_dir(&dir)
        .unwrap_or_else(|_| panic!("metadata dir {}", dir.display()))
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "jsonl"))
        .collect();
    assert_eq!(
        files.len(),
        1,
        "expected one run metadata file, found {files:?}"
    );
    let text = fs::read_to_string(files.pop().unwrap()).unwrap();
    serde_json::from_str(text.lines().next().unwrap()).unwrap()
}

pub(crate) fn sample_set_metadata<'a>(metadata: &'a Value, sample_set_id: &str) -> &'a Value {
    metadata["analysis_specific"]["sample_sets"]
        .as_array()
        .unwrap()
        .iter()
        .find(|set| set["sample_set_id"] == sample_set_id)
        .unwrap_or_else(|| panic!("no sample set {sample_set_id} in metadata"))
}

fn subset_genotypes(
    ids: &[String],
    keep: &[String],
    variants: &[ETXRoaringGenotype],
) -> (Vec<String>, Vec<ETXRoaringGenotype>) {
    let keep_idx: Vec<usize> = keep
        .iter()
        .map(|id| ids.iter().position(|candidate| candidate == id).unwrap())
        .collect();
    let subset_variants = variants
        .iter()
        .map(|variant| {
            let mut next = ETXRoaringGenotype::new(variant.variant_id.clone());
            for (new_idx, old_idx) in keep_idx.iter().enumerate() {
                let old = *old_idx as u32;
                if variant.hets.contains(old) {
                    next.hets.add(new_idx as u32);
                }
                if variant.encoded_homs.contains(old) {
                    next.encoded_homs.add(new_idx as u32);
                }
                if variant.missings.contains(old) {
                    next.missings.add(new_idx as u32);
                }
            }
            next
        })
        .collect();
    (keep.to_vec(), subset_variants)
}

fn min_mac_policy() -> VariantQcCliPolicy {
    VariantQcCliPolicy {
        global_defaults: SampleSetVariantQcConfig {
            min_mac: Some(MIN_MAC),
            ..SampleSetVariantQcConfig::default()
        },
        ..VariantQcCliPolicy::default()
    }
}

/// Prefetch depth 1 (par_iter) and depth 2 (scanner + parallel compute) must
/// write the same LOCO parquet on a multi-block fixture.
#[test]
fn prefetch_depth_1_and_2_write_identical_loco_parquet() {
    let fixture = Fixture::new();
    assert!(
        N_VARIANTS / BLOCK_SIZE >= 2,
        "fixture must span multiple Level 0 blocks"
    );

    let mut depth1 = fixture.full.config("prefetch_d1");
    depth1.prefetch_depth = 1;
    depth1.num_threads = 2;
    run(depth1);

    let mut depth2 = fixture.full.config("prefetch_d2");
    depth2.prefetch_depth = 2;
    depth2.num_threads = 2;
    run(depth2);

    assert_offsets_close(
        &read_offsets(&fixture.full.output("prefetch_d1")),
        &read_offsets(&fixture.full.output("prefetch_d2")),
    );
}

#[test]
fn multi_cohort_offsets_equal_sequential_single_cohort_runs() {
    let fixture = Fixture::new();

    let run_multi = |trial| {
        let mut multi = fixture.full.config(&format!("multi_{trial}"));
        multi.sample_sets = fixture.both_cohorts();
        run(multi)
    };
    let run_singles = |trial| {
        let mut elapsed = std::time::Duration::ZERO;
        for name in ["LEFT", "RIGHT"] {
            let mut cfg = fixture.full.config(&format!("{name}_{trial}"));
            cfg.sample_set_id = name.to_string();
            cfg.sample_sets = vec![fixture.cohort(name)];
            elapsed += run(cfg);
        }
        elapsed
    };

    // A cold multi run followed by warm singles confounds initialization and
    // runner contention with performance under coverage. Warm both paths, then
    // use a fixed sample count (not retries until success), alternating order.
    // The median paired excess preserves the original 5% + 1s time budget.
    let mut excess_seconds = Vec::new();
    for trial in 0..=5 {
        let (multi_elapsed, single_elapsed) = if trial % 2 == 1 {
            let multi = run_multi(trial);
            (multi, run_singles(trial))
        } else {
            let singles = run_singles(trial);
            (run_multi(trial), singles)
        };
        let mut sequential = BTreeMap::new();
        for name in ["LEFT", "RIGHT"] {
            sequential.append(&mut read_offsets(
                &fixture.full.output(&format!("{name}_{trial}")),
            ));
        }
        let multi_output = fixture.full.output(&format!("multi_{trial}"));
        assert_offsets_close(&read_offsets(&multi_output), &sequential);
        let metadata = read_metadata(&multi_output);
        let sample_sets = metadata["analysis_specific"]["sample_sets"]
            .as_array()
            .unwrap();
        assert_eq!(sample_sets.len(), 2);
        assert_eq!(sample_sets[0]["sample_set_id"], "LEFT");
        assert_eq!(sample_sets[1]["sample_set_id"], "RIGHT");
        assert!(
            sample_sets[0].get("variant_qc").is_none(),
            "unfiltered cohorts omit variant_qc"
        );
        eprintln!(
            "trial {trial} (0 = warm-up): multi-cohort {:.3}s vs sum of singles {:.3}s",
            multi_elapsed.as_secs_f64(),
            single_elapsed.as_secs_f64()
        );
        if trial != 0 {
            excess_seconds.push(multi_elapsed.as_secs_f64() - single_elapsed.as_secs_f64() * 1.05);
        }
    }

    excess_seconds.sort_by(f64::total_cmp);
    let median_excess = excess_seconds[excess_seconds.len() / 2];
    assert!(
        median_excess <= 1.0,
        "multi-cohort median excess {median_excess:.3}s exceeded the 1s budget after \
         allowing 5% over the paired singles; sorted excesses: {excess_seconds:?}"
    );
}

/// One multi-set invocation on the full ROAR against two sequential runs,
/// each on a ROAR physically reduced to that cohort's samples.
///
/// The sequential side is the manual workflow this feature replaces: subset
/// the genotypes, phenotypes, and covariates, then run `wgr` with no
/// membership filter.
#[test]
fn multi_cohort_equals_sequential_runs_on_physically_subsetted_roars() {
    let fixture = Fixture::new();

    let mut multi = fixture.full.config("multi");
    multi.sample_sets = fixture.both_cohorts();
    run(multi);

    let mut sequential = BTreeMap::new();
    for (name, keep) in [("LEFT", &fixture.left), ("RIGHT", &fixture.right)] {
        let panel = fixture.reduced(name, keep, |_| true);
        let mut cfg = panel.config("out");
        cfg.sample_set_id = name.to_string();
        run(cfg);
        sequential.append(&mut read_offsets(&panel.output("out")));
    }

    assert_offsets_close(&read_offsets(&fixture.full.output("multi")), &sequential);
}

#[test]
fn sample_set_subset_equals_physically_subsetted_roar() {
    let fixture = Fixture::new();
    let keep: Vec<String> = fixture.ids.iter().step_by(2).cloned().collect();
    let keep_file = fixture.full.dir.join("keep.txt");
    write_id_file(&keep_file, &keep);

    let mut filtered = fixture.full.config("by_sample_set");
    filtered.sample_set_id = "KEEP".to_string();
    filtered.sample_sets = vec![format!("KEEP={}", keep_file.display())];
    run(filtered);

    let panel = fixture.reduced("KEEP", &keep, |_| true);
    let mut physical = panel.config("out");
    physical.sample_set_id = "KEEP".to_string();
    run(physical);

    assert_offsets_close(
        &read_offsets(&fixture.full.output("by_sample_set")),
        &read_offsets(&panel.output("out")),
    );
}

/// RIGHT drops the scattered rare sites; LEFT keeps every site. Each cohort
/// must match a run on a ROAR physically reduced to what it kept.
#[test]
fn per_cohort_mac_filter_equals_physically_filtered_roar() {
    let fixture = Fixture::new();

    let mut multi = fixture.full.config("filtered_multi");
    multi.sample_sets = fixture.both_cohorts();
    multi.variant_qc = min_mac_policy();
    run(multi);
    let filtered = read_offsets(&fixture.full.output("filtered_multi"));

    let dropped = fixture.reduced("dropped", &fixture.ids, |v| !is_rare(v));
    let mut physical = dropped.config("out");
    physical.sample_set_id = "RIGHT".to_string();
    physical.sample_sets = vec![fixture.cohort("RIGHT")];
    run(physical);
    assert_offsets_close(
        &cohort_offsets(&filtered, "RIGHT"),
        &read_offsets(&dropped.output("out")),
    );

    let mut unfiltered = fixture.full.config("left_unfiltered");
    unfiltered.sample_set_id = "LEFT".to_string();
    unfiltered.sample_sets = vec![fixture.cohort("LEFT")];
    run(unfiltered);
    assert_offsets_close(
        &cohort_offsets(&filtered, "LEFT"),
        &read_offsets(&fixture.full.output("left_unfiltered")),
    );

    let metadata = read_metadata(&fixture.full.output("filtered_multi"));
    let right = &sample_set_metadata(&metadata, "RIGHT")["variant_qc"]["stats"];
    assert_eq!(right["total_input"], N_VARIANTS as u64);
    assert_eq!(right["rejected_by_min_mac"], N_RARE);
    assert_eq!(right["passed"], N_VARIANTS as u64 - N_RARE);
    let left = &sample_set_metadata(&metadata, "LEFT")["variant_qc"]["stats"];
    assert_eq!(left["rejected_by_min_mac"], 0);
    assert_eq!(left["passed"], N_VARIANTS as u64);
}

/// A scattered allowlist must group the kept sites into blocks exactly as a
/// ROAR holding only those sites would, and must count every excluded site.
#[test]
fn allowlist_filter_equals_physically_reduced_roar() {
    let fixture = Fixture::new();
    let keep_variant = |v: usize| v % 3 == 0;
    let list = fixture.write_variant_list("keep_variants.txt", keep_variant);
    let n_kept = (0..N_VARIANTS).filter(|v| keep_variant(*v)).count() as u64;

    let mut filtered = fixture.full.config("allowlist");
    filtered.variant_qc = VariantQcCliPolicy {
        global_defaults: SampleSetVariantQcConfig {
            variant_list_filter: Some(list.to_str().unwrap().to_string()),
            ..SampleSetVariantQcConfig::default()
        },
        ..VariantQcCliPolicy::default()
    };
    run(filtered);

    let reduced = fixture.reduced("allowlisted", &fixture.ids, keep_variant);
    run(reduced.config("out"));

    assert_offsets_close(
        &read_offsets(&fixture.full.output("allowlist")),
        &read_offsets(&reduced.output("out")),
    );

    let metadata = read_metadata(&fixture.full.output("allowlist"));
    let stats = &sample_set_metadata(&metadata, "all_samples")["variant_qc"]["stats"];
    assert_eq!(stats["total_input"], N_VARIANTS as u64);
    assert_eq!(stats["passed"], n_kept);
    assert_eq!(stats["rejected_by_allowlist"], N_VARIANTS as u64 - n_kept);
}

#[test]
fn mac_override_replaces_jsonl_for_one_cohort_only() {
    let fixture = Fixture::new();
    let jsonl = fixture.full.dir.join("sets.jsonl");
    fs::write(
        &jsonl,
        format!(
            "{}\n{}\n",
            serde_json::json!({
                "sample_set_id": "LEFT",
                "sample_set_ids": fixture.left_file,
                "variant_qc": {"min_mac": MIN_MAC}
            }),
            serde_json::json!({
                "sample_set_id": "RIGHT",
                "sample_set_ids": fixture.right_file,
                "variant_qc": {"min_mac": MIN_MAC}
            }),
        ),
    )
    .unwrap();

    let mut policy = VariantQcCliPolicy::default();
    policy.sample_set_overrides.insert(
        "LEFT".to_string(),
        SampleSetVariantQcConfig {
            min_mac: Some(1),
            ..SampleSetVariantQcConfig::default()
        },
    );

    let mut cfg = fixture.full.config("override");
    cfg.sample_set_config = Some(jsonl.to_str().unwrap().to_string());
    cfg.variant_qc = policy;
    run(cfg);

    let metadata = read_metadata(&fixture.full.output("override"));
    let left = &sample_set_metadata(&metadata, "LEFT")["variant_qc"];
    let right = &sample_set_metadata(&metadata, "RIGHT")["variant_qc"];
    assert_eq!(left["configured_thresholds"]["min_mac"], 1);
    assert_eq!(left["stats"]["rejected_by_min_mac"], 0);
    assert_eq!(right["configured_thresholds"]["min_mac"], MIN_MAC);
    assert_eq!(right["stats"]["rejected_by_min_mac"], N_RARE);
}
