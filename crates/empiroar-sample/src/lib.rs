//! Random genome-wide variant sampling for ROAR datasets.
//!
//! `sample` draws a reproducible random subset of variants from an input ROAR
//! and writes a new, well-optimized ROAR through the shared `variant_filter`
//! write path. Two mutually exclusive selection modes are offered:
//!
//! - **`--count N`** — exactly `N` variants, uniform without replacement
//!   (PLINK `--thin-count N` semantics).
//! - **`--fraction p`** — each variant kept independently with probability `p`
//!   (Hail `sample_rows(p)` / PLINK `--thin p` semantics; ~`p * total`).
//!
//! Both modes share a single **stateless per-variant seeded hash**
//! `u_i = hash01(seed, genetic_entity_id)`. Because selection is a pure
//! function of `(seed, variant_id)` — never of block order, partitioning, or
//! thread scheduling — results are reproducible across layouts, machines, and
//! serial-vs-parallel runs, matching Hail's stateless RNG design.
//!
//! Both modes resolve their selection in an identity-only pass up front
//! (identity columns only, never the genotype blob). Count mode keeps the `N`
//! variants with the smallest hash (a bottom-`N` min-hash sketch); fraction
//! mode keeps every id whose Bernoulli draw accepts. Each mode then hands the
//! resulting variant-id allowlist to the shared `variant_filter` write path,
//! which prunes whole row groups by position before decoding — so neither mode
//! decodes a genotype block it is going to discard wholesale, and the cost of
//! both scales with how much is retained rather than the panel size.

use std::collections::{BinaryHeap, HashSet};
use std::error::Error;

use log::{info, warn};
use rayon::prelude::*;
use rayon::ThreadPoolBuilder;

use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, IdentityColumns, ParquetGenotypeRepository,
};
use empiroar_genotype_io::genotype_parquet_write::GenotypeColumnCompression;
use empiroar_storage::{WriteMode, WriteModeSupport};

use empiroar_variant_ops::variant_filter::{
    run_variant_filter, SampleProvenance, VariantFilterConfig,
};

mod sample_report;
pub use sample_report::{SampleInvocation, SAMPLE_REPORT_ALLOWLIST};

/// `2^64` as an `f64`, the upper end of the integer hash space. Used to turn a
/// probability into an integer keep-threshold on the full 64-bit hash.
const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0;

/// Target variants per read block during identity enumeration. Identity-only
/// decoding is cheap, so a large block keeps per-block planning overhead low.
const IDENTITY_BLOCK_SIZE: usize = 100_000;

/// Which selection law to apply.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SampleMode {
    /// Keep exactly `N` variants (uniform without replacement).
    Count(usize),
    /// Keep each variant independently with probability `p` in `(0, 1]`.
    Fraction(f64),
}

/// Catalog description of a sampled dataset when the operator gives none.
pub const DEFAULT_DESCRIPTION: &str = "Sampled dataset";

/// Configuration for a `sample` run.
#[derive(Debug, Clone)]
pub struct SampleConfig {
    pub input_path: String,
    pub output_path: String,
    /// Exact count (mutually exclusive with `fraction`).
    pub count: Option<usize>,
    /// Keep-probability (mutually exclusive with `count`).
    pub fraction: Option<f64>,
    pub seed: u64,
    pub num_threads: usize,
    pub description: String,
    pub rows_per_batch: usize,
    pub batches_per_file: usize,
    pub genotype_compression: GenotypeColumnCompression,
    pub write_mode: WriteMode,
    pub resource_profile_enabled: bool,
    pub resource_profile_interval_seconds: f64,
    pub resource_profile_output_timeseries: Option<String>,
}

impl SampleConfig {
    /// Resolve and validate the selection mode. Exactly one of `count`/`fraction`
    /// must be set; the CLI enforces this too, but validating here keeps the
    /// domain entry point safe for direct callers.
    pub fn resolve_mode(&self) -> Result<SampleMode, Box<dyn Error>> {
        match (self.count, self.fraction) {
            (Some(_), Some(_)) => {
                Err("Specify exactly one of --count or --fraction, not both".into())
            }
            (None, None) => Err("Specify one of --count or --fraction".into()),
            (Some(0), None) => Err("--count must be greater than 0".into()),
            (Some(n), None) => Ok(SampleMode::Count(n)),
            (None, Some(p)) if !(p > 0.0 && p <= 1.0) => {
                Err(format!("--fraction must be in (0, 1], got {p}").into())
            }
            (None, Some(p)) => Ok(SampleMode::Fraction(p)),
        }
    }
}

/// MurmurHash3 64-bit finalizer. Strong avalanche so structured ids (CPRA,
/// RSIDs) map to well-spread hashes.
#[inline]
fn fmix64(mut z: u64) -> u64 {
    z ^= z >> 33;
    z = z.wrapping_mul(0xff51afd7ed558ccd);
    z ^= z >> 33;
    z = z.wrapping_mul(0xc4ceb9fe1a85ec53);
    z ^= z >> 33;
    z
}

/// Stable, seeded 64-bit hash of a variant identity.
///
/// FNV-1a over the id bytes, with the offset basis perturbed by the finalized
/// seed so distinct seeds yield independent hash streams, then finalized with
/// `fmix64`. Deterministic across platforms and toolchains — it relies on no
/// `std::hash` implementation — which is what makes a sample reproducible
/// anywhere the same `(seed, id)` is known.
fn variant_hash_u64(seed: u64, id: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325 ^ fmix64(seed);
    for &b in id.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    fmix64(h)
}

/// Map a variant identity to a uniform draw in `[0, 1)` using the top 53 bits
/// (the f64 mantissa width) of its hash.
#[cfg(test)]
fn hash01(seed: u64, id: &str) -> f64 {
    let bits = variant_hash_u64(seed, id) >> 11;
    bits as f64 / (1u64 << 53) as f64
}

/// Bernoulli keep-decision at probability `p`: keep iff `hash < round(p * 2^64)`.
///
/// The comparison is on the full 64-bit integer hash against an integer
/// threshold rather than on `hash01`, avoiding rounding near the boundary.
pub fn keep_fraction(seed: u64, id: &str, probability: f64) -> bool {
    if probability >= 1.0 {
        return true;
    }
    if probability <= 0.0 {
        return false;
    }
    // f64 -> u64 `as` saturates, so p just under 1.0 maps near u64::MAX safely.
    let threshold = (probability * TWO_POW_64) as u64;
    variant_hash_u64(seed, id) < threshold
}

/// Bounded selector retaining the `capacity` variants with the smallest
/// `(hash, id)` key. `id` breaks hash ties deterministically.
struct BottomN {
    capacity: usize,
    // Max-heap: the largest kept `(hash, id)` sits on top, so a smaller
    // incoming key evicts it, converging on the `capacity` smallest keys.
    heap: BinaryHeap<(u64, String)>,
}

impl BottomN {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            heap: BinaryHeap::new(),
        }
    }

    fn offer(&mut self, key: u64, id: &str) {
        if self.capacity == 0 {
            return;
        }
        if self.heap.len() < self.capacity {
            self.heap.push((key, id.to_string()));
            return;
        }
        let top = self.heap.peek().expect("heap at capacity is non-empty");
        if (key, id) < (top.0, top.1.as_str()) {
            self.heap.pop();
            self.heap.push((key, id.to_string()));
        }
    }

    fn merge(mut self, other: BottomN) -> BottomN {
        for (key, id) in other.heap {
            self.offer(key, &id);
        }
        self
    }

    fn into_ids(self) -> HashSet<String> {
        self.heap.into_iter().map(|(_, id)| id).collect()
    }
}

/// Enumerate variant identities across the whole genome and return the `n`
/// variants with the smallest `hash01(seed, id)`.
///
/// Reads identity columns only (`process_block_identities_from_metadata` never
/// touches the genotype blob). Blocks are processed in parallel; the selection
/// is order-independent, so the parallel result equals the serial one for a
/// fixed `(seed, n)`.
pub fn select_bottom_n(
    repo: &ParquetGenotypeRepository,
    n: usize,
    seed: u64,
    num_threads: usize,
) -> Result<HashSet<String>, Box<dyn Error>> {
    let request = BlockPlanRequest::new(IDENTITY_BLOCK_SIZE);
    let blocks = repo.plan_blocks(&request)?;
    if blocks.is_empty() || n == 0 {
        return Ok(HashSet::new());
    }

    let pool = ThreadPoolBuilder::new()
        .num_threads(num_threads.max(1))
        .build()?;

    // `process_block_identities_from_metadata` yields `Box<dyn Error>` (not
    // `Send`); map to `String` so rayon can carry failures across threads.
    let selected: Result<BottomN, String> = pool.install(|| {
        blocks
            .par_iter()
            .try_fold(
                || BottomN::new(n),
                |mut acc, block| {
                    let identities =
                        ParquetGenotypeRepository::process_block_identities_from_metadata(
                            block,
                            IdentityColumns::Locus,
                        )
                        .map_err(|e| e.to_string())?;
                    for id in identities.keys() {
                        acc.offer(variant_hash_u64(seed, id), id);
                    }
                    Ok::<BottomN, String>(acc)
                },
            )
            .try_reduce(|| BottomN::new(n), |a, b| Ok(a.merge(b)))
    });

    Ok(selected?.into_ids())
}

/// Enumerate variant identities across the whole genome and return every id
/// kept by the Bernoulli draw `keep_fraction(seed, id, probability)`.
///
/// The fraction-mode counterpart to [`select_bottom_n`]: it reads identity
/// columns only (never the genotype blob) and evaluates the keep-predicate on
/// the id alone, so the kept set is a pure function of `(seed, id)` and is
/// independent of block order, partitioning, and thread count. Materializing
/// the set here lets fraction mode reuse the same allowlist write path as
/// count mode, gaining position-based row-group pruning instead of decoding
/// every block during the write pass.
pub fn select_fraction(
    repo: &ParquetGenotypeRepository,
    probability: f64,
    seed: u64,
    num_threads: usize,
) -> Result<HashSet<String>, Box<dyn Error>> {
    let request = BlockPlanRequest::new(IDENTITY_BLOCK_SIZE);
    let blocks = repo.plan_blocks(&request)?;
    if blocks.is_empty() {
        return Ok(HashSet::new());
    }

    let pool = ThreadPoolBuilder::new()
        .num_threads(num_threads.max(1))
        .build()?;

    // `process_block_identities_from_metadata` yields `Box<dyn Error>` (not
    // `Send`); map to `String` so rayon can carry failures across threads.
    let selected: Result<HashSet<String>, String> = pool.install(|| {
        blocks
            .par_iter()
            .try_fold(HashSet::new, |mut acc, block| {
                let identities = ParquetGenotypeRepository::process_block_identities_from_metadata(
                    block,
                    IdentityColumns::Locus,
                )
                .map_err(|e| e.to_string())?;
                for id in identities.keys() {
                    if keep_fraction(seed, id, probability) {
                        acc.insert(id.clone());
                    }
                }
                Ok::<HashSet<String>, String>(acc)
            })
            .try_reduce(HashSet::new, |mut a, b| {
                a.extend(b);
                Ok(a)
            })
    });

    Ok(selected?)
}

/// Run a `sample` operation end to end: select variants per the configured
/// mode, then write the sampled ROAR through the `variant_filter` writer.
pub fn run_sample(config: SampleConfig) -> Result<(), Box<dyn Error>> {
    let mode = config.resolve_mode()?;
    let write_mode = WriteModeSupport {
        overwrite: true,
        append_skip_existing: true,
    }
    .admit(
        (),
        config.write_mode,
        "experimental sample",
        "per-chromosome ROAR parts",
    )?
    .mode();

    let repo = ParquetGenotypeRepository::new(&config.input_path)?;
    let total_variants = repo.metadata.total_entity_count;
    info!(
        "Sampling from {} total variants (seed={})",
        total_variants, config.seed
    );

    let (variant_ids, requested_count, requested_fraction, mode_label) = match mode {
        SampleMode::Count(n) => {
            let selected = select_bottom_n(&repo, n, config.seed, config.num_threads)?;
            if selected.len() < n {
                warn!(
                    "Requested {} variants but only {} are available; sampling all",
                    n,
                    selected.len()
                );
            }
            info!(
                "Selected {} of {} variants (count mode)",
                selected.len(),
                total_variants
            );
            (Some(selected), Some(n), None, "count")
        }
        SampleMode::Fraction(p) => {
            let selected = select_fraction(&repo, p, config.seed, config.num_threads)?;
            info!(
                "Selected {} of {} variants (fraction mode, p={})",
                selected.len(),
                total_variants,
                p
            );
            (Some(selected), None, Some(p), "fraction")
        }
    };

    let provenance = SampleProvenance {
        mode: mode_label.to_string(),
        seed: config.seed,
        requested_count,
        requested_fraction,
        selected_count: 0,
        total_variants,
        selected_by_chrom: std::collections::BTreeMap::new(),
        sampled_at_utc: chrono::Utc::now().to_rfc3339(),
        package_version: empiroar_runtime::package_version().to_string(),
    };

    let vf_config = VariantFilterConfig {
        input_path: config.input_path,
        output_path: config.output_path,
        num_threads: config.num_threads,
        description: config.description,
        rows_per_batch: config.rows_per_batch,
        batches_per_file: config.batches_per_file,
        genotype_compression: config.genotype_compression,
        write_mode,
        resource_profile_enabled: config.resource_profile_enabled,
        resource_profile_interval_seconds: config.resource_profile_interval_seconds,
        resource_profile_output_timeseries: config.resource_profile_output_timeseries,
        variant_ids,
        sample_provenance: Some(provenance),
        ..VariantFilterConfig::default()
    };

    run_variant_filter(vf_config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash01_is_in_unit_interval() {
        for i in 0..10_000 {
            let u = hash01(7, &format!("chr1:{i}:A:G"));
            assert!((0.0..1.0).contains(&u), "hash01 out of range: {u}");
        }
    }

    #[test]
    fn hash_is_deterministic_for_seed_and_id() {
        assert_eq!(
            variant_hash_u64(42, "chr7:12345:A:T"),
            variant_hash_u64(42, "chr7:12345:A:T"),
        );
        assert_ne!(
            variant_hash_u64(42, "chr7:12345:A:T"),
            variant_hash_u64(43, "chr7:12345:A:T"),
            "distinct seeds should produce distinct hashes",
        );
    }

    fn ids(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("chr1:{i}:A:G")).collect()
    }

    /// Reference bottom-N over an in-memory id list, mirroring `select_bottom_n`
    /// without the parquet I/O so selection semantics are unit-testable.
    fn bottom_n(ids: &[String], n: usize, seed: u64) -> HashSet<String> {
        let mut selector = BottomN::new(n);
        for id in ids {
            selector.offer(variant_hash_u64(seed, id), id);
        }
        selector.into_ids()
    }

    #[test]
    fn bottom_n_selects_exact_count_and_is_seed_deterministic() {
        let ids = ids(1_000);
        let a = bottom_n(&ids, 100, 1);
        let b = bottom_n(&ids, 100, 1);
        assert_eq!(a.len(), 100);
        assert_eq!(a, b, "same seed must yield identical selection");
    }

    #[test]
    fn bottom_n_is_order_independent() {
        let forward = ids(1_000);
        let mut reversed = forward.clone();
        reversed.reverse();
        assert_eq!(
            bottom_n(&forward, 100, 5),
            bottom_n(&reversed, 100, 5),
            "selection must not depend on enumeration order",
        );
    }

    #[test]
    fn bottom_n_different_seed_differs() {
        let ids = ids(1_000);
        assert_ne!(bottom_n(&ids, 100, 1), bottom_n(&ids, 100, 2));
    }

    #[test]
    fn bottom_n_caps_at_available_when_n_exceeds_total() {
        let ids = ids(50);
        let selected = bottom_n(&ids, 100, 1);
        assert_eq!(selected.len(), 50, "cannot select more than available");
    }

    #[test]
    fn fraction_keep_is_deterministic_and_roughly_calibrated() {
        let ids = ids(20_000);
        let p = 0.25;
        let kept: Vec<&String> = ids.iter().filter(|id| keep_fraction(3, id, p)).collect();
        let kept_again: Vec<&String> = ids.iter().filter(|id| keep_fraction(3, id, p)).collect();
        assert_eq!(kept, kept_again, "same seed must be reproducible");
        let rate = kept.len() as f64 / ids.len() as f64;
        assert!(
            (rate - p).abs() < 0.02,
            "empirical keep rate {rate} deviates from p={p}"
        );
    }

    #[test]
    fn fraction_bounds_keep_all_or_none() {
        let id = "chr3:999:C:T";
        assert!(keep_fraction(0, id, 1.0));
        assert!(!keep_fraction(0, id, 0.0));
    }

    #[test]
    fn resolve_mode_rejects_ambiguous_or_empty_selection() {
        let base = SampleConfig {
            input_path: String::new(),
            output_path: String::new(),
            count: None,
            fraction: None,
            seed: 0,
            num_threads: 1,
            description: String::new(),
            rows_per_batch: 1000,
            batches_per_file: 10,
            genotype_compression: GenotypeColumnCompression::default(),
            write_mode: WriteMode::ErrorIfExists,
            resource_profile_enabled: false,
            resource_profile_interval_seconds: 10.0,
            resource_profile_output_timeseries: None,
        };
        assert!(base.resolve_mode().is_err(), "neither set");

        let both = SampleConfig {
            count: Some(10),
            fraction: Some(0.1),
            ..base.clone()
        };
        assert!(both.resolve_mode().is_err(), "both set");

        let zero = SampleConfig {
            count: Some(0),
            ..base.clone()
        };
        assert!(zero.resolve_mode().is_err(), "count zero");

        let bad_p = SampleConfig {
            fraction: Some(1.5),
            ..base.clone()
        };
        assert!(bad_p.resolve_mode().is_err(), "fraction out of range");

        assert_eq!(
            SampleConfig {
                count: Some(25),
                ..base.clone()
            }
            .resolve_mode()
            .unwrap(),
            SampleMode::Count(25),
        );
        assert_eq!(
            SampleConfig {
                fraction: Some(0.5),
                ..base
            }
            .resolve_mode()
            .unwrap(),
            SampleMode::Fraction(0.5),
        );
    }
}
