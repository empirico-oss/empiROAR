//! Inject a uniform missing-genotype fraction into an existing ROAR
//! dataset and write the result to a new ROAR.
//!
//! Used by the dense-missing LD-prune A/B benchmark (maintained outside this repository)
//! to materialise a benchmark fixture whose variants carry missings,
//! exercising the hybrid (has-missing) packed dense kernel in
//! [`empiroar_ld::packed_dense::calculate_r2_dense_missing`].
//!
//! Differs from `generate_missing50_fixture`
//! (`crates/empiroar-genotype-io/src/bin/generate_missing50_fixture.rs`) on
//! two points:
//!   - **No variant-list / FAM filtering**: every variant and every
//!     sample in the input ROAR is propagated to the output. The
//!     benchmark needs the original carrier density preserved so the
//!     dense-pack threshold gating decisions don't drift between
//!     the original and missing-injected fixtures.
//!   - **Tunable, much smaller missing rate** (default ~2 %): the
//!     benchmark target is "realistic post-QC missingness", not the
//!     stress case the existing missing50 binary targets.
//!
//! For each variant row we deterministically sample exactly
//! `ceil(rate * sample_count)` missing sample indices (minimum one
//! when `rate > 0`). This guarantees every variant row carries
//! missingness at the requested 1-5% scale while avoiding a prohibitive
//! full variant × sample scan on biobank-scale fixtures. Cells already
//! missing in the input stay missing (we don't ever *un*-miss);
//! het/alt cells that we mask transition from their carrier bitmap to
//! the missing bitmap.
//!
//! Determinism: the same (input, seed, rate) always produces the same
//! output, so benchmark runs are comparable across commits.

use std::collections::{hash_map::DefaultHasher, HashSet};
use std::error::Error;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::Path;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const DEFAULT_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
const DEFAULT_RATE: f64 = 0.02;
const DEFAULT_THREADS: usize = 8;
const DEFAULT_ROWS_PER_BATCH: usize = 1000;
const DEFAULT_BATCHES_PER_FILE: usize = 10;

struct Config {
    input_roar: String,
    output_roar: String,
    missing_rate: f64,
    seed: u64,
    threads: usize,
    rows_per_batch: usize,
    batches_per_file: usize,
    max_variants: Option<usize>,
}

fn parse_required_flag(args: &[String], key: &str) -> Result<String, Box<dyn Error>> {
    let mut i = 0usize;
    while i + 1 < args.len() {
        if args[i] == key {
            return Ok(args[i + 1].clone());
        }
        i += 1;
    }
    Err(format!("Missing required flag {key}").into())
}

fn parse_optional_flag<T: std::str::FromStr>(
    args: &[String],
    key: &str,
) -> Result<Option<T>, Box<dyn Error>>
where
    <T as std::str::FromStr>::Err: std::fmt::Display,
{
    let mut i = 0usize;
    while i + 1 < args.len() {
        if args[i] == key {
            let parsed = args[i + 1]
                .parse::<T>()
                .map_err(|e| format!("Failed to parse {} value '{}': {}", key, args[i + 1], e))?;
            return Ok(Some(parsed));
        }
        i += 1;
    }
    Ok(None)
}

fn parse_args() -> Result<Config, Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 1 || args.iter().any(|a| a == "-h" || a == "--help") {
        println!("Inject a uniform missing-genotype fraction into a ROAR dataset.");
        println!();
        println!("Usage:");
        println!(
            "  {bin} --input-roar IN.roar --output-roar OUT.roar [--missing-rate {rate}] \
             [--max-variants N] [--seed {seed}] [--threads {threads}] \
             [--rows-per-batch {rpb}] [--batches-per-file {bpf}]",
            bin = args
                .first()
                .map_or("generate_missing_injection_fixture", String::as_str),
            rate = DEFAULT_RATE,
            seed = DEFAULT_SEED,
            threads = DEFAULT_THREADS,
            rpb = DEFAULT_ROWS_PER_BATCH,
            bpf = DEFAULT_BATCHES_PER_FILE,
        );
        println!();
        println!("Output ROAR has the SAME variant set and sample order as the input;");
        println!("only the genotype state changes (additional cells flipped to missing).");
        std::process::exit(0);
    }

    let cfg = Config {
        input_roar: parse_required_flag(&args, "--input-roar")?,
        output_roar: parse_required_flag(&args, "--output-roar")?,
        missing_rate: parse_optional_flag::<f64>(&args, "--missing-rate")?.unwrap_or(DEFAULT_RATE),
        seed: parse_optional_flag::<u64>(&args, "--seed")?.unwrap_or(DEFAULT_SEED),
        threads: parse_optional_flag::<usize>(&args, "--threads")?.unwrap_or(DEFAULT_THREADS),
        rows_per_batch: parse_optional_flag::<usize>(&args, "--rows-per-batch")?
            .unwrap_or(DEFAULT_ROWS_PER_BATCH),
        batches_per_file: parse_optional_flag::<usize>(&args, "--batches-per-file")?
            .unwrap_or(DEFAULT_BATCHES_PER_FILE),
        max_variants: parse_optional_flag::<usize>(&args, "--max-variants")?,
    };
    if !(0.0..=1.0).contains(&cfg.missing_rate) {
        return Err(format!("--missing-rate must be in [0, 1], got {}", cfg.missing_rate).into());
    }
    Ok(cfg)
}

/// Stable per-variant RNG seed derived from the user seed and variant ID.
#[inline]
fn variant_seed(seed: u64, variant_id: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    seed.hash(&mut hasher);
    variant_id.hash(&mut hasher);
    hasher.finish()
}

/// Number of missing genotypes to force per variant row. Uses ceil so
/// a requested 1% missingness means each row has *at least* 1% missing
/// samples, and max(1) so every row carries missingness whenever the
/// requested rate is non-zero.
#[inline]
fn target_missing_count(sample_count: usize, rate: f64) -> usize {
    if rate <= 0.0 || sample_count == 0 {
        0
    } else {
        ((sample_count as f64 * rate).ceil() as usize)
            .max(1)
            .min(sample_count)
    }
}

fn sampled_missing_indices(
    seed: u64,
    variant_id: &str,
    sample_count: usize,
    target_count: usize,
) -> HashSet<u32> {
    let mut rng = StdRng::seed_from_u64(variant_seed(seed, variant_id));
    let mut out = HashSet::with_capacity(target_count);
    while out.len() < target_count {
        out.insert(rng.gen_range(0..sample_count) as u32);
    }
    out
}

fn main() -> Result<(), Box<dyn Error>> {
    let cfg = parse_args()?;

    let parent = Path::new(&cfg.output_roar)
        .parent()
        .ok_or("Could not resolve output parent directory")?;
    if !parent.as_os_str().is_empty() && !parent.exists() {
        fs::create_dir_all(parent)?;
    }

    if Path::new(&cfg.output_roar).exists() {
        fs::remove_dir_all(&cfg.output_roar)?;
    }

    let repo = ParquetGenotypeRepository::new(&cfg.input_roar)?;
    let sample_ids: Vec<String> = repo.metadata.sample_ids.clone();
    let sample_count = sample_ids.len();
    if sample_count == 0 {
        return Err("Input ROAR has no samples".into());
    }
    let target_missing_per_row = target_missing_count(sample_count, cfg.missing_rate);

    let mut output_genotypes: Vec<ETXRoaringGenotype> = Vec::new();
    let mut total_cells: u64 = 0;
    let mut input_missing_cells: u64 = 0;
    let mut forced_missing_cells: u64 = 0;

    let stream = repo.query().all_variants(cfg.rows_per_batch).stream()?;
    'chunks: for chunk in stream {
        let chunk = chunk?;
        for g in chunk {
            if cfg
                .max_variants
                .is_some_and(|max_variants| output_genotypes.len() >= max_variants)
            {
                break 'chunks;
            }
            total_cells += sample_count as u64;
            input_missing_cells += g.missings.cardinality();

            let mut out = g.clone();
            let mut sampled = sampled_missing_indices(
                cfg.seed,
                &g.variant_id,
                sample_count,
                target_missing_per_row,
            );

            // If the input row already has missing samples, preserve
            // them. If that makes the row exceed the target, leave it
            // alone; otherwise, force additional sampled non-missing
            // samples to missing until the target is met.
            for existing in g.missings.iter() {
                sampled.insert(existing);
            }

            for idx_u32 in sampled {
                if !g.missings.contains(idx_u32) {
                    forced_missing_cells += 1;
                }
                out.hets.remove(idx_u32);
                out.encoded_homs.remove(idx_u32);
                out.missings.add(idx_u32);
            }
            output_genotypes.push(out);
        }
    }

    if output_genotypes.is_empty() {
        return Err("Input ROAR produced no variants".into());
    }

    let variant_count = output_genotypes.len();
    ParquetGenotypeRepository::build_dataset(&output_genotypes, sample_ids)
        .output_path(&cfg.output_roar)
        .description(&format!(
            "missing-injected fixture from {} (missing_rate={:.4}, seed={})",
            cfg.input_roar, cfg.missing_rate, cfg.seed
        ))
        .rows_per_batch(cfg.rows_per_batch)
        .batches_per_file(cfg.batches_per_file)
        .threads(cfg.threads)
        .build()?;

    let total_missing = input_missing_cells + forced_missing_cells;
    let total_missing_rate = if total_cells == 0 {
        0.0
    } else {
        total_missing as f64 / total_cells as f64
    };
    let forced_rate = if total_cells == 0 {
        0.0
    } else {
        forced_missing_cells as f64 / total_cells as f64
    };
    println!("Fixture generated successfully");
    println!("  input_roar:         {}", cfg.input_roar);
    println!("  output_roar:        {}", cfg.output_roar);
    println!("  samples:            {}", sample_count);
    println!("  variants:           {}", variant_count);
    println!("  target_missing_row: {}", target_missing_per_row);
    println!("  total_cells:        {}", total_cells);
    println!("  input_missing:      {}", input_missing_cells);
    println!("  forced_missing:     {}", forced_missing_cells);
    println!("  total_missing:      {}", total_missing);
    println!("  forced_rate:        {:.6}", forced_rate);
    println!("  total_missing_rate: {:.6}", total_missing_rate);
    println!("  target_rate:        {:.6}", cfg.missing_rate);
    if let Some(max_variants) = cfg.max_variants {
        println!("  max_variants:       {}", max_variants);
    }
    println!("  seed:               {}", cfg.seed);

    Ok(())
}
