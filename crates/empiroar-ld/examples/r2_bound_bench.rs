//! Cost of the `--r2-bound-skip fast` bound per pair, against the r² kernel.
//!
//! Draws variant count profiles at a biobank-scale sample size, pairs
//! them (random partners, and partners with a similar minor allele count, the
//! pairs a bound has the hardest time refuting), and reports for each pair
//! set how `fast` settles pairs with missing calls: the share of each outcome
//! and the ns per pair of each outcome class (point gate, root bound, search).
//! The mean bound cost is compared with the measured cost of the production
//! r² kernel (`calculate_r2_cached`) on genotypes with the same missingness.
//! The search budget (`SEARCH_BUDGET`) should keep the mean cost well below
//! one kernel call.
//!
//! Run with:
//!   cargo run --release -p empiroar-ld --example r2_bound_bench -- \
//!     [--pairs 400000] [--threshold 0.5] [--seed 7]

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::roaring_bit_counts::calculate_r2_cached;
use empiroar_ld::R2BoundSkip;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Benchmark sample count, at biobank scale.
const N_SAMPLES: u32 = 500_000;

type Counts = (u64, u64, u64);

struct Args {
    pairs: usize,
    threshold: f64,
    seed: u64,
}

fn parse_args() -> Args {
    let mut args = Args {
        pairs: 400_000,
        threshold: 0.5,
        seed: 7,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let value = argv.get(i + 1).expect("flag needs a value");
        match argv[i].as_str() {
            "--pairs" => args.pairs = value.parse().expect("--pairs"),
            "--threshold" => args.threshold = value.parse().expect("--threshold"),
            "--seed" => args.seed = value.parse().expect("--seed"),
            other => panic!("unknown flag {other}"),
        }
        i += 2;
    }
    args
}

/// Missingness profile of a pair set.
#[derive(Clone, Copy)]
enum Missingness {
    /// Every variant missing on 2% of samples, as in the injected benchmark
    /// fixture (`generate_missing_injection_fixture`).
    Injected2Pct,
    /// Heavy-tailed per-variant rate (log-normal, median 0.05%, capped at
    /// 20%), as in WGS cohorts.
    WgsLike,
}

/// HWE genotype counts at a log-uniform minor allele count, then masked by
/// the profile's missing calls at random.
fn draw_counts(rng: &mut StdRng, mac: u64, missingness: Missingness) -> Counts {
    let n = f64::from(N_SAMPLES);
    let p = (mac as f64 / (2.0 * n)).min(0.5);
    let rate: f64 = match missingness {
        Missingness::Injected2Pct => 0.02,
        Missingness::WgsLike => {
            let (u1, u2): (f64, f64) = (rng.gen::<f64>().max(f64::MIN_POSITIVE), rng.gen());
            let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            ((5e-4f64).ln() + 1.6 * z).exp().min(0.2)
        }
    };
    let miss = ((rate * n).ceil() as u64).max(1);
    let keep = 1.0 - miss as f64 / n;
    let alt = (n * p * p * keep).round() as u64;
    let het = (n * 2.0 * p * (1.0 - p) * keep).round() as u64;
    (het, alt, miss)
}

fn log_uniform_mac(rng: &mut StdRng) -> u64 {
    let max = f64::from(N_SAMPLES).ln();
    (rng.gen::<f64>() * max).exp().round().max(1.0) as u64
}

fn draw_pairs(
    rng: &mut StdRng,
    pairs: usize,
    missingness: Missingness,
    matched: bool,
) -> Vec<(Counts, Counts)> {
    (0..pairs)
        .map(|_| {
            let mac_a = log_uniform_mac(rng);
            let mac_b = if matched {
                let factor = (rng.gen::<f64>() * 2.0 - 1.0) * std::f64::consts::LN_2;
                ((mac_a as f64) * factor.exp()).round().max(1.0) as u64
            } else {
                log_uniform_mac(rng)
            };
            (
                draw_counts(rng, mac_a, missingness),
                draw_counts(rng, mac_b, missingness),
            )
        })
        .collect()
}

/// ns per pair over `reps` passes of `pairs`.
fn time_bound(pairs: &[(Counts, Counts)], threshold: f64) -> f64 {
    if pairs.is_empty() {
        return 0.0;
    }
    let reps = (2_000_000 / pairs.len()).clamp(1, 1_000);
    let start = Instant::now();
    for _ in 0..reps {
        for &(a, b) in pairs {
            black_box(R2BoundSkip::Fast.bound_outcome(
                black_box(a),
                black_box(b),
                N_SAMPLES,
                threshold,
            ));
        }
    }
    start.elapsed().as_nanos() as f64 / (reps * pairs.len()) as f64
}

fn report_pair_set(label: &str, pairs: &[(Counts, Counts)], threshold: f64, kernel_ns: f64) {
    let mut by_outcome: BTreeMap<&'static str, Vec<(Counts, Counts)>> = BTreeMap::new();
    let mut skipped = 0usize;
    for &(a, b) in pairs {
        let (skip, outcome) = R2BoundSkip::Fast.bound_outcome(a, b, N_SAMPLES, threshold);
        skipped += usize::from(skip);
        by_outcome.entry(outcome).or_default().push((a, b));
    }
    let total = pairs.len() as f64;
    println!("\n[{label}] {} pairs, t = {threshold}", pairs.len());
    println!("  {:<22} {:>9} {:>10}", "outcome", "share", "ns/pair");
    let mut mean_ns = 0.0;
    for (outcome, group) in &by_outcome {
        let ns = time_bound(group, threshold);
        let share = group.len() as f64 / total;
        mean_ns += share * ns;
        println!("  {outcome:<22} {:>8.3}% {ns:>10.1}", 100.0 * share);
    }
    let kernel_calls = pairs.len() - skipped;
    println!(
        "  skipped {:.2}% | mean bound cost {mean_ns:.1} ns/pair | kernel ~{kernel_ns:.0} ns/pair",
        100.0 * skipped as f64 / total
    );
    println!(
        "  per pair: exact runs the kernel ({kernel_ns:.0} ns); fast spends {:.0} ns (bound + kernel on {:.2}%)",
        mean_ns + kernel_ns * kernel_calls as f64 / total,
        100.0 * kernel_calls as f64 / total
    );
}

/// A genotype at minor allele frequency `maf` (HWE), missing on 2% of
/// samples at random.
fn genotype(id: &str, maf: f64, rng: &mut StdRng) -> (ETXRoaringGenotype, Counts) {
    let mut g = ETXRoaringGenotype::new(id.to_string());
    let (mut hets, mut alts, mut miss) = (Bitmap::new(), Bitmap::new(), Bitmap::new());
    for s in 0..N_SAMPLES {
        let r: f64 = rng.gen();
        if rng.gen::<f64>() < 0.02 {
            miss.add(s);
        } else if r < maf * maf {
            alts.add(s);
        } else if r < maf * maf + 2.0 * maf * (1.0 - maf) {
            hets.add(s);
        }
    }
    g.hets = hets;
    g.encoded_homs = alts;
    g.missings = miss;
    let counts = (
        g.hets.cardinality(),
        g.encoded_homs.cardinality(),
        g.missings.cardinality(),
    );
    (g, counts)
}

/// ns per `calculate_r2_cached` call on independent genotypes at `maf`.
fn kernel_ns(maf: f64, rng: &mut StdRng) -> f64 {
    let (ga, a) = genotype("a", maf, rng);
    let (gb, b) = genotype("b", maf, rng);
    let reps = 2_000;
    let start = Instant::now();
    for _ in 0..reps {
        black_box(calculate_r2_cached(
            black_box(&ga),
            a.0,
            a.1,
            a.2,
            black_box(&gb),
            b.0,
            b.1,
            b.2,
            N_SAMPLES,
        ));
    }
    start.elapsed().as_nanos() as f64 / f64::from(reps)
}

fn main() {
    let args = parse_args();
    let mut rng = StdRng::seed_from_u64(args.seed);

    println!("r² kernel (calculate_r2_cached), N = {N_SAMPLES}, 2% missing:");
    let mut kernel_by_maf = Vec::new();
    for maf in [0.001, 0.01, 0.05, 0.3] {
        let ns = kernel_ns(maf, &mut rng);
        println!("  maf {maf:<6} {ns:>10.0} ns/pair");
        kernel_by_maf.push(ns);
    }
    let rare_kernel_ns = kernel_by_maf[0];

    for (label, missingness, matched) in [
        (
            "injected 2%, random partners",
            Missingness::Injected2Pct,
            false,
        ),
        (
            "injected 2%, MAC-matched partners",
            Missingness::Injected2Pct,
            true,
        ),
        ("WGS-like, random partners", Missingness::WgsLike, false),
        ("WGS-like, MAC-matched partners", Missingness::WgsLike, true),
    ] {
        let pairs = draw_pairs(&mut rng, args.pairs, missingness, matched);
        report_pair_set(label, &pairs, args.threshold, rare_kernel_ns);
    }
}
