//! reads at biobank scale.
//!
//! For each variant the benchmark computes the per-variant subset counts
//!     (|hets ∩ S|, |alt_homs ∩ S|, |missings ∩ S|)
//! using two independent access paths over the **same** in-memory synthetic
//! genotype data:
//!
//!   - BED arm: scan the packed 2-bit row, decode each sample, apply the
//!     subset mask, accumulate counters.
//!   - Roar arm: intersect the three Roaring bitmaps with the subset bitmap
//!     and read the cardinality of each.
//!
//! Both arms must agree on every per-variant tuple of counts; the speedup is
//! measured on identical work.
//!
//! Run via the workspace runner:
//!     tests/end_to_end_tests/simulations/roar_bench/run_simulation.sh --smoke
//!
//! Or directly:
//!     cargo run --release --example sample_subset_simulation -- --help

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, ValueEnum};
use croaring::{Bitmap, Portable};
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use rand::rngs::SmallRng;
use rand::{RngCore, SeedableRng};
use serde::Serialize;
use serde_json::json;

#[derive(Parser, Debug, Clone)]
#[command(
    name = "sample_subset_simulation",
    about = "Compare .roar bitmap intersection vs PLINK BED full-row read for sample subsetting"
)]
struct Args {
    /// Number of samples in the synthetic cohort.
    #[arg(long, default_value_t = 500_000)]
    num_samples: usize,

    /// Total number of variants to process (streamed in batches).
    #[arg(long, default_value_t = 1_000_000)]
    num_variants: usize,

    /// Variants generated and processed together as one batch.
    #[arg(long, default_value_t = 10_000)]
    batch_size: usize,

    /// Fraction of `num_samples` to include in the subset (0 < f ≤ 1).
    #[arg(long, default_value_t = 0.10)]
    subset_fraction: f64,

    /// Minor allele frequency for synthetic genotypes.
    #[arg(long, default_value_t = 0.05)]
    maf: f64,

    /// Per-call missingness rate.
    #[arg(long, default_value_t = 0.01)]
    missing_rate: f64,

    /// Deterministic seed for synthetic data and subset selection.
    #[arg(long, default_value_t = 0xC0FFEE_u64)]
    seed: u64,

    /// Optional human label for the scenario subdirectory.
    #[arg(long)]
    label: Option<String>,

    /// Root directory under which `<label>/{metrics.json,summary.md}` are written.
    #[arg(
        long,
        default_value = "tests/end_to_end_tests/simulations/roar_bench/results"
    )]
    output_dir: PathBuf,

    /// Smoke-test mode: tiny cohort + few variants for fast correctness checks.
    #[arg(long, default_value_t = false)]
    smoke: bool,

    /// Which arm(s) to execute.
    #[arg(long, value_enum, default_value_t = RunMode::Combined)]
    run_mode: RunMode,

    /// Focus profiling on kernel loops by reusing one prepared batch and
    /// repeating only the kernel execution path.
    #[arg(long, default_value_t = false)]
    profile_kernel_only: bool,

    /// Number of kernel repetitions when `--profile-kernel-only` is enabled.
    #[arg(long, default_value_t = 50)]
    kernel_repetitions: usize,
}

#[derive(Debug, Clone, Copy, ValueEnum, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum RunMode {
    Combined,
    BedOnly,
    RoarOnly,
}

#[derive(Debug, Clone, Serialize)]
struct ScenarioConfig {
    label: String,
    num_samples: usize,
    num_variants: usize,
    batch_size: usize,
    subset_fraction: f64,
    maf: f64,
    missing_rate: f64,
    seed: u64,
}

#[derive(Debug, Clone, Serialize)]
struct ArmReport {
    arm: String,
    elapsed_secs: f64,
    variants_processed: u64,
    bytes_streamed: u64,
    throughput_variants_per_sec: f64,
    throughput_bytes_per_sec: f64,
    het_count: u64,
    alt_hom_count: u64,
    miss_count: u64,
}

fn apply_smoke_overrides(args: Args) -> Args {
    if !args.smoke {
        return args;
    }
    Args {
        num_samples: 10_000,
        num_variants: 1_000,
        batch_size: 500,
        ..args
    }
}

fn build_scenario(args: &Args) -> ScenarioConfig {
    let label = args.label.clone().unwrap_or_else(|| {
        format!(
            "n{}_v{}_b{}_s{:.2}_maf{:.3}",
            args.num_samples, args.num_variants, args.batch_size, args.subset_fraction, args.maf
        )
    });
    ScenarioConfig {
        label,
        num_samples: args.num_samples,
        num_variants: args.num_variants,
        batch_size: args.batch_size,
        subset_fraction: args.subset_fraction,
        maf: args.maf,
        missing_rate: args.missing_rate,
        seed: args.seed,
    }
}

/// Build the deterministic subset bitmap and an equivalent dense byte mask
/// (one bit per sample, low-order-first, the same packing PLINK uses for the
/// `.bed` row).
fn build_subset(scenario: &ScenarioConfig) -> (Bitmap, Vec<u8>) {
    let target = (scenario.num_samples as f64 * scenario.subset_fraction).round() as usize;
    let target = target.min(scenario.num_samples).max(1);
    let mut indices: Vec<u32> = (0..scenario.num_samples as u32).collect();

    let mut rng = SmallRng::seed_from_u64(scenario.seed ^ 0xDEADBEEF_u64);
    for i in (1..indices.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        indices.swap(i, j);
    }
    indices.truncate(target);
    indices.sort_unstable();

    let mut bitmap = Bitmap::new();
    let mut mask_bytes = vec![0u8; scenario.num_samples.div_ceil(8)];
    for &idx in &indices {
        bitmap.add(idx);
        let i = idx as usize;
        mask_bytes[i >> 3] |= 1 << (i & 7);
    }
    bitmap.run_optimize();
    (bitmap, mask_bytes)
}

/// Generate a batch of `num_variants` packed-2-bit BED rows for `num_samples`
/// samples drawn under (maf, missing_rate). PLINK encoding:
///   00 = hom alt, 01 = missing, 10 = het, 11 = hom ref.
fn generate_bed_batch(
    rng: &mut SmallRng,
    num_samples: usize,
    num_variants: usize,
    maf: f64,
    missing_rate: f64,
) -> Vec<u8> {
    let bytes_per_variant = num_samples.div_ceil(4);
    let mut bed = vec![0u8; bytes_per_variant * num_variants];

    let p_miss = missing_rate.clamp(0.0, 1.0);
    let p_eff = 1.0 - p_miss;
    let p_alt = p_eff * maf * maf;
    let p_het = p_eff * 2.0 * maf * (1.0 - maf);

    let scale = u32::MAX as f64;
    let t_miss = (p_miss * scale) as u32;
    let t_alt = ((p_miss + p_alt) * scale) as u32;
    let t_het = ((p_miss + p_alt + p_het) * scale) as u32;

    for v in 0..num_variants {
        let row = &mut bed[v * bytes_per_variant..(v + 1) * bytes_per_variant];
        let mut sample_idx = 0usize;
        for byte in row.iter_mut() {
            let mut packed: u8 = 0;
            for k in 0..4 {
                if sample_idx >= num_samples {
                    packed |= 0b11 << (k * 2);
                    sample_idx += 1;
                    continue;
                }
                let r = rng.next_u32();
                let code: u8 = if r < t_miss {
                    0b01
                } else if r < t_alt {
                    0b00
                } else if r < t_het {
                    0b10
                } else {
                    0b11
                };
                packed |= code << (k * 2);
                sample_idx += 1;
            }
            *byte = packed;
        }
    }
    bed
}

fn bed_to_roaring_genotypes(
    bed: &[u8],
    num_samples: usize,
    num_variants: usize,
) -> Vec<ETXRoaringGenotype> {
    let bytes_per_variant = num_samples.div_ceil(4);
    let mut out = Vec::with_capacity(num_variants);
    for v in 0..num_variants {
        let row = &bed[v * bytes_per_variant..(v + 1) * bytes_per_variant];
        let mut hets = Bitmap::new();
        let mut alt_homs = Bitmap::new();
        let mut miss = Bitmap::new();
        for i in 0..num_samples {
            let byte = row[i >> 2];
            let code = (byte >> ((i & 3) * 2)) & 0b11;
            match code {
                0b10 => hets.add(i as u32),
                0b00 => alt_homs.add(i as u32),
                0b01 => miss.add(i as u32),
                _ => {}
            }
        }
        hets.run_optimize();
        alt_homs.run_optimize();
        miss.run_optimize();
        out.push(ETXRoaringGenotype::from_bitmaps(
            format!("v{v}"),
            hets,
            alt_homs,
            miss,
            empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
        ));
    }
    out
}

/// Realistic BED-consumer kernel: scan the full row, apply the subset mask
/// bitwise, classify the 2-bit code per selected sample. Mirrors how a tool
/// reading raw `.bed` bytes with a `--keep` mask would access memory.
#[inline]
fn bed_count_in_subset(row: &[u8], subset_mask: &[u8], num_samples: usize) -> (u64, u64, u64) {
    let mut het = 0u64;
    let mut alt = 0u64;
    let mut miss = 0u64;
    for i in 0..num_samples {
        let mask_byte = subset_mask[i >> 3];
        if (mask_byte >> (i & 7)) & 1 == 0 {
            continue;
        }
        let geno_byte = row[i >> 2];
        let code = (geno_byte >> ((i & 3) * 2)) & 0b11;
        match code {
            0b10 => het += 1,
            0b00 => alt += 1,
            0b01 => miss += 1,
            _ => {}
        }
    }
    (het, alt, miss)
}

#[derive(Default, Debug)]
struct AccumulatedCounts {
    het: u64,
    alt: u64,
    miss: u64,
}

fn run_bed_arm(
    bed: &[u8],
    subset_mask: &[u8],
    num_samples: usize,
    num_variants: usize,
    counts: &mut AccumulatedCounts,
    bytes_per_variant: usize,
) -> u128 {
    let start = Instant::now();
    for v in 0..num_variants {
        let row = &bed[v * bytes_per_variant..(v + 1) * bytes_per_variant];
        let (h, a, m) = bed_count_in_subset(row, subset_mask, num_samples);
        counts.het += h;
        counts.alt += a;
        counts.miss += m;
    }
    start.elapsed().as_nanos()
}

fn run_roar_arm(
    genotypes: &[ETXRoaringGenotype],
    subset_bitmap: &Bitmap,
    counts: &mut AccumulatedCounts,
) -> (u128, u64) {
    let mut serialized_bytes_visited = 0u64;
    let start = Instant::now();
    for g in genotypes {
        counts.het += g.hets.and_cardinality(subset_bitmap);
        counts.alt += g.encoded_homs.and_cardinality(subset_bitmap);
        counts.miss += g.missings.and_cardinality(subset_bitmap);
        serialized_bytes_visited += g.hets.get_serialized_size_in_bytes::<Portable>() as u64;
        serialized_bytes_visited +=
            g.encoded_homs.get_serialized_size_in_bytes::<Portable>() as u64;
        serialized_bytes_visited += g.missings.get_serialized_size_in_bytes::<Portable>() as u64;
    }
    let elapsed = start.elapsed().as_nanos();
    (elapsed, serialized_bytes_visited)
}

fn ns_to_secs(ns: u128) -> f64 {
    ns as f64 / 1_000_000_000.0
}

fn make_arm_report(
    arm: &str,
    elapsed_secs: f64,
    variants_processed: u64,
    bytes_streamed: u64,
    counts: &AccumulatedCounts,
) -> ArmReport {
    ArmReport {
        arm: arm.to_string(),
        elapsed_secs,
        variants_processed,
        bytes_streamed,
        throughput_variants_per_sec: if elapsed_secs > 0.0 {
            variants_processed as f64 / elapsed_secs
        } else {
            0.0
        },
        throughput_bytes_per_sec: if elapsed_secs > 0.0 {
            bytes_streamed as f64 / elapsed_secs
        } else {
            0.0
        },
        het_count: counts.het,
        alt_hom_count: counts.alt,
        miss_count: counts.miss,
    }
}

fn write_single_arm_output(
    output_dir: &Path,
    scenario: &ScenarioConfig,
    run_mode: RunMode,
    subset_size: usize,
    arm: &ArmReport,
) -> Result<(), Box<dyn Error>> {
    let scenario_dir = output_dir.join(&scenario.label);
    fs::create_dir_all(&scenario_dir)?;

    let metrics = json!({
        "scenario": scenario,
        "host": host_environment(),
        "subset_size": subset_size,
        "run_mode": run_mode,
        "arm": arm,
    });
    fs::write(
        scenario_dir.join("metrics.json"),
        serde_json::to_string_pretty(&metrics)?,
    )?;

    let summary = format!(
        "# {label}\n\n\
         Run mode: {run_mode:?}\n\
         Subset size: {subset_size} of {num_samples} samples ({frac_pct:.2}%)\n\
         Variants processed: {variants}\n\
         MAF: {maf:.4}, missing rate: {miss_rate:.4}\n\n\
         | arm  | elapsed (s) | variants/s | bytes streamed | bytes/s |\n\
         |------|-------------|------------|----------------|---------|\n\
         | {arm} | {t:>11.4} | {v:>10.0} | {b:>14} | {bs:.2e} |\n\n\
         Counts: hets={het}, alt_homs={alt}, missings={miss_count}\n",
        label = scenario.label,
        run_mode = run_mode,
        subset_size = subset_size,
        num_samples = scenario.num_samples,
        frac_pct = 100.0 * subset_size as f64 / scenario.num_samples as f64,
        variants = scenario.num_variants,
        maf = scenario.maf,
        miss_rate = scenario.missing_rate,
        arm = arm.arm,
        t = arm.elapsed_secs,
        v = arm.throughput_variants_per_sec,
        b = arm.bytes_streamed,
        bs = arm.throughput_bytes_per_sec,
        het = arm.het_count,
        alt = arm.alt_hom_count,
        miss_count = arm.miss_count,
    );
    fs::write(scenario_dir.join("summary.md"), summary)?;

    eprintln!("results: {}", scenario_dir.display());
    println!("RESULTS_DIR={}", scenario_dir.display());
    Ok(())
}

fn host_environment() -> serde_json::Value {
    let arch = std::env::consts::ARCH;
    let os = std::env::consts::OS;
    let cpus_logical = num_cpus::get();
    let cpus_physical = num_cpus::get_physical();
    json!({
        "arch": arch,
        "os": os,
        "cpus_logical": cpus_logical,
        "cpus_physical": cpus_physical,
    })
}

fn write_outputs(
    output_dir: &Path,
    scenario: &ScenarioConfig,
    bed: &ArmReport,
    roar: &ArmReport,
    subset_size: usize,
) -> Result<(), Box<dyn Error>> {
    let scenario_dir = output_dir.join(&scenario.label);
    fs::create_dir_all(&scenario_dir)?;

    let bytes_ratio = if roar.bytes_streamed == 0 {
        f64::INFINITY
    } else {
        bed.bytes_streamed as f64 / roar.bytes_streamed as f64
    };
    let speedup = if roar.elapsed_secs == 0.0 {
        f64::INFINITY
    } else {
        bed.elapsed_secs / roar.elapsed_secs
    };

    let metrics = json!({
        "scenario": scenario,
        "host": host_environment(),
        "subset_size": subset_size,
        "bed_arm": bed,
        "roar_arm": roar,
        "summary": {
            "bed_bytes_per_roar_byte": bytes_ratio,
            "roar_speedup_vs_bed": speedup,
        }
    });

    let metrics_path = scenario_dir.join("metrics.json");
    fs::write(&metrics_path, serde_json::to_string_pretty(&metrics)?)?;

    let summary = format!(
        "# {label}\n\n\
         Subset size: {subset_size} of {num_samples} samples ({frac_pct:.2}%)\n\
         Variants processed: {variants}\n\
         MAF: {maf:.4}, missing rate: {miss_rate:.4}\n\n\
         | arm  | elapsed (s) | variants/s | bytes streamed | bytes/s |\n\
         |------|-------------|------------|----------------|---------|\n\
         | bed  | {bed_t:>11.4} | {bed_v:>10.0} | {bed_b:>14} | {bed_bs:.2e} |\n\
         | roar | {roar_t:>11.4} | {roar_v:>10.0} | {roar_b:>14} | {roar_bs:.2e} |\n\n\
         **roar speedup vs bed = {speedup:.2}x**  \n\
         **bed_bytes_per_roar_byte = {bytes_ratio:.2}**\n\n\
         Counts (must agree across arms): hets={het}, alt_homs={alt}, missings={miss_count}\n",
        label = scenario.label,
        subset_size = subset_size,
        num_samples = scenario.num_samples,
        frac_pct = 100.0 * subset_size as f64 / scenario.num_samples as f64,
        variants = scenario.num_variants,
        maf = scenario.maf,
        miss_rate = scenario.missing_rate,
        bed_t = bed.elapsed_secs,
        bed_v = bed.throughput_variants_per_sec,
        bed_b = bed.bytes_streamed,
        bed_bs = bed.throughput_bytes_per_sec,
        roar_t = roar.elapsed_secs,
        roar_v = roar.throughput_variants_per_sec,
        roar_b = roar.bytes_streamed,
        roar_bs = roar.throughput_bytes_per_sec,
        speedup = speedup,
        bytes_ratio = bytes_ratio,
        het = bed.het_count,
        alt = bed.alt_hom_count,
        miss_count = bed.miss_count,
    );
    fs::write(scenario_dir.join("summary.md"), summary)?;

    eprintln!("results: {}", scenario_dir.display());
    println!("RESULTS_DIR={}", scenario_dir.display());
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = apply_smoke_overrides(Args::parse());
    let run_mode = args.run_mode;
    let scenario = build_scenario(&args);

    if !(0.0 < scenario.subset_fraction && scenario.subset_fraction <= 1.0) {
        return Err(format!(
            "--subset-fraction must satisfy 0 < f <= 1 (got {})",
            scenario.subset_fraction
        )
        .into());
    }
    if !(0.0 <= scenario.maf && scenario.maf <= 0.5) {
        return Err(format!("--maf must satisfy 0 <= maf <= 0.5 (got {})", scenario.maf).into());
    }
    if scenario.batch_size == 0 || scenario.batch_size > scenario.num_variants {
        return Err("--batch-size must be in [1, num_variants]".into());
    }
    if args.profile_kernel_only && run_mode == RunMode::Combined {
        return Err("--profile-kernel-only requires --run-mode bed-only or roar-only".into());
    }
    if args.profile_kernel_only && args.kernel_repetitions == 0 {
        return Err(
            "--kernel-repetitions must be >= 1 when --profile-kernel-only is enabled".into(),
        );
    }

    eprintln!(
        "scenario {label}: N={num_samples} samples, M={num_variants} variants, batch={batch}, subset={frac:.3}, MAF={maf:.4}, miss={miss:.4}",
        label = scenario.label,
        num_samples = scenario.num_samples,
        num_variants = scenario.num_variants,
        batch = scenario.batch_size,
        frac = scenario.subset_fraction,
        maf = scenario.maf,
        miss = scenario.missing_rate
    );

    let (subset_bitmap, subset_mask) = build_subset(&scenario);
    let subset_size = subset_bitmap.cardinality() as usize;
    eprintln!("subset cardinality: {subset_size}");

    let bytes_per_variant = scenario.num_samples.div_ceil(4);
    let mask_bytes = subset_mask.len() as u64;

    let mut rng = SmallRng::seed_from_u64(scenario.seed);
    let mut bed_counts = AccumulatedCounts::default();
    let mut roar_counts = AccumulatedCounts::default();
    let mut bed_total_ns: u128 = 0;
    let mut roar_total_ns: u128 = 0;
    let mut bed_total_bytes: u64 = 0;
    let mut roar_total_bytes: u64 = 0;

    let run_bed = matches!(run_mode, RunMode::Combined | RunMode::BedOnly);
    let run_roar = matches!(run_mode, RunMode::Combined | RunMode::RoarOnly);

    let variants_processed_report: u64 = if args.profile_kernel_only {
        let variants_in_batch = scenario.batch_size.min(scenario.num_variants);
        let bed_batch = generate_bed_batch(
            &mut rng,
            scenario.num_samples,
            variants_in_batch,
            scenario.maf,
            scenario.missing_rate,
        );
        let roar_batch = if run_roar {
            Some(bed_to_roaring_genotypes(
                &bed_batch,
                scenario.num_samples,
                variants_in_batch,
            ))
        } else {
            None
        };

        for rep in 0..args.kernel_repetitions {
            if run_bed {
                bed_total_ns += run_bed_arm(
                    &bed_batch,
                    &subset_mask,
                    scenario.num_samples,
                    variants_in_batch,
                    &mut bed_counts,
                    bytes_per_variant,
                );
                bed_total_bytes +=
                    (variants_in_batch as u64) * (bytes_per_variant as u64 + mask_bytes);
            }
            if let Some(ref genotypes) = roar_batch {
                let (roar_ns, roar_bytes) =
                    run_roar_arm(genotypes, &subset_bitmap, &mut roar_counts);
                roar_total_ns += roar_ns;
                roar_total_bytes += roar_bytes;
            }
            eprint!(
                "\rkernel repetition {}/{}",
                rep + 1,
                args.kernel_repetitions
            );
        }
        eprintln!();
        (variants_in_batch * args.kernel_repetitions) as u64
    } else {
        let mut variants_processed = 0usize;
        let total_batches = scenario.num_variants.div_ceil(scenario.batch_size);
        for batch_idx in 0..total_batches {
            let variants_in_batch = scenario
                .batch_size
                .min(scenario.num_variants - variants_processed);

            let bed_batch = generate_bed_batch(
                &mut rng,
                scenario.num_samples,
                variants_in_batch,
                scenario.maf,
                scenario.missing_rate,
            );
            if run_bed {
                bed_total_ns += run_bed_arm(
                    &bed_batch,
                    &subset_mask,
                    scenario.num_samples,
                    variants_in_batch,
                    &mut bed_counts,
                    bytes_per_variant,
                );
                bed_total_bytes +=
                    (variants_in_batch as u64) * (bytes_per_variant as u64 + mask_bytes);
            }

            if run_roar {
                let roar_batch =
                    bed_to_roaring_genotypes(&bed_batch, scenario.num_samples, variants_in_batch);
                let (roar_ns, roar_bytes) =
                    run_roar_arm(&roar_batch, &subset_bitmap, &mut roar_counts);
                roar_total_ns += roar_ns;
                roar_total_bytes += roar_bytes;
            }

            if run_bed && run_roar && batch_idx == 0 {
                assert_eq!(
                    (bed_counts.het, bed_counts.alt, bed_counts.miss),
                    (roar_counts.het, roar_counts.alt, roar_counts.miss),
                    "BED and Roar arms disagree on first batch"
                );
            }

            variants_processed += variants_in_batch;
            eprint!(
                "\rbatch {}/{} ({} variants)",
                batch_idx + 1,
                total_batches,
                variants_processed
            );
        }
        eprintln!();
        scenario.num_variants as u64
    };

    if run_bed && run_roar {
        assert_eq!(
            (bed_counts.het, bed_counts.alt, bed_counts.miss),
            (roar_counts.het, roar_counts.alt, roar_counts.miss),
            "BED and Roar arms disagree at end of run"
        );
    }

    let bed_secs = ns_to_secs(bed_total_ns);
    let roar_secs = ns_to_secs(roar_total_ns);
    let bed_report = make_arm_report(
        "bed",
        bed_secs,
        variants_processed_report,
        bed_total_bytes,
        &bed_counts,
    );
    let roar_report = make_arm_report(
        "roar",
        roar_secs,
        variants_processed_report,
        roar_total_bytes,
        &roar_counts,
    );

    if run_bed {
        eprintln!(
            "bed:  {:.4}s  ({:.2e} bytes streamed)",
            bed_report.elapsed_secs, bed_report.bytes_streamed as f64
        );
    }
    if run_roar {
        eprintln!(
            "roar: {:.4}s  ({:.2e} bytes streamed)",
            roar_report.elapsed_secs, roar_report.bytes_streamed as f64
        );
    }
    if run_bed && run_roar {
        let speedup = bed_report.elapsed_secs / roar_report.elapsed_secs.max(1e-9);
        eprintln!("roar speedup vs bed: {speedup:.2}x");
        write_outputs(
            &args.output_dir,
            &scenario,
            &bed_report,
            &roar_report,
            subset_size,
        )?;
    } else if run_bed {
        write_single_arm_output(
            &args.output_dir,
            &scenario,
            run_mode,
            subset_size,
            &bed_report,
        )?;
    } else {
        write_single_arm_output(
            &args.output_dir,
            &scenario,
            run_mode,
            subset_size,
            &roar_report,
        )?;
    }

    Ok(())
}
