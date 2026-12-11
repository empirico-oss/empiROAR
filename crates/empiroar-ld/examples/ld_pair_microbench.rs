//! Standalone per-pair LD kernel microbenchmark.
//!
//! Purpose: prove, independently of the prune engines, how expensive a
//! DENSE x DENSE `pair_r2` is versus a SPARSE x SPARSE one. It calls the
//! exact same kernel both engines use (`roaring_bit_counts::calculate_r2_cached`,
//! the function the profiler showed dominates: croaring
//! `container_and_cardinality`) on hand-built genotypes at the real
//! benchmark sample size (500,000), and times each pair class separately.
//!
//! This touches no engine code. Run with:
//!   cargo run --release -p empiroar --example ld_pair_microbench
//!
//! It also reports, for the measured dense/sparse costs, what fraction of
//! total time a given dense-pair fraction implies — the crux of why a
//! ~7% dense pair fraction can dominate an otherwise-cheap workload.

use std::hint::black_box;
use std::time::Instant;

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::roaring_bit_counts::calculate_r2_cached;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Benchmark sample count, at biobank scale.
const N_SAMPLES: u32 = 500_000;

/// One variant's cached per-variant aggregates (what the engines pass to
/// `calculate_r2_cached`). Computed once here, exactly like QC does.
struct Variant {
    geno: ETXRoaringGenotype,
    het_ct: u64,
    alt_ct: u64,
    miss_ct: u64,
}

impl Variant {
    fn new(id: &str, het_p: f64, alt_p: f64, rng: &mut StdRng) -> Self {
        // Assign each sample to alt-hom (prob alt_p), else het (prob
        // het_p), else ref. Disjoint and random -> realistic container
        // types: high MAF -> bitset containers; low MAF -> array.
        let mut hets = Bitmap::new();
        let mut alt = Bitmap::new();
        for s in 0..N_SAMPLES {
            let r: f64 = rng.gen();
            if r < alt_p {
                alt.add(s);
            } else if r < alt_p + het_p {
                hets.add(s);
            }
        }
        let mut geno = ETXRoaringGenotype::new(id.to_string());
        geno.hets = hets;
        geno.encoded_homs = alt;
        let het_ct = geno.hets.cardinality();
        let alt_ct = geno.encoded_homs.cardinality();
        let miss_ct = geno.missings.cardinality();
        Variant {
            geno,
            het_ct,
            alt_ct,
            miss_ct,
        }
    }
}

/// Build `count` variants with the given het/alt probabilities.
fn build_group(prefix: &str, count: usize, het_p: f64, alt_p: f64, seed: u64) -> Vec<Variant> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..count)
        .map(|i| Variant::new(&format!("{prefix}:{i}"), het_p, alt_p, &mut rng))
        .collect()
}

/// Container-type summary of a group's `hets` bitmap (proves dense=bitset).
fn container_summary(group: &[Variant]) -> String {
    let mut bitset = 0;
    let mut array = 0;
    let mut run = 0;
    for v in group {
        let s = v.geno.hets.statistics();
        bitset += s.n_bitset_containers;
        array += s.n_array_containers;
        run += s.n_run_containers;
    }
    format!("hets containers: bitset={bitset} array={array} run={run}")
}

/// Time every pair within (or across) groups and report ns/pair.
fn time_pairs(label: &str, a: &[Variant], b: &[Variant], cross: bool) -> f64 {
    // Warmup (touch caches / branch predictors) on a few pairs.
    let mut warm = 0.0f64;
    for x in a.iter().take(3) {
        for y in b.iter().take(3) {
            warm += calculate_r2_cached(
                &x.geno, x.het_ct, x.alt_ct, x.miss_ct, &y.geno, y.het_ct, y.alt_ct, y.miss_ct,
                N_SAMPLES,
            );
        }
    }
    black_box(warm);

    let t = Instant::now();
    let mut n: u64 = 0;
    let mut sink = 0.0f64;
    for (i, x) in a.iter().enumerate() {
        let start = if cross { 0 } else { i + 1 };
        for y in b.iter().skip(start) {
            sink += calculate_r2_cached(
                &x.geno, x.het_ct, x.alt_ct, x.miss_ct, &y.geno, y.het_ct, y.alt_ct, y.miss_ct,
                N_SAMPLES,
            );
            n += 1;
        }
    }
    let elapsed = t.elapsed();
    black_box(sink);
    let ns_per_pair = elapsed.as_nanos() as f64 / n.max(1) as f64;
    println!(
        "{label:<22} pairs={n:>9}  total={:>8.1} ms  {:>9.0} ns/pair",
        elapsed.as_secs_f64() * 1e3,
        ns_per_pair
    );
    ns_per_pair
}

fn main() {
    println!("LD per-pair kernel microbench (calculate_r2_cached, N={N_SAMPLES} samples)");
    println!("Same kernel both prune engines call. No engine code involved.\n");

    // DENSE: common variants (MAF ~0.25). het_p = 2*p*(1-p) ~ 0.375,
    // alt_p = p^2 ~ 0.0625. Both bitmaps become bitset containers.
    // SPARSE: rare variants (MAF ~0.0005). het_p ~ 0.001, alt ~ 0 ->
    // array containers (a few hundred carriers).
    let n_dense = 150usize;
    let n_sparse = 600usize;

    println!("Building {n_dense} dense (MAF~0.25) + {n_sparse} sparse (MAF~0.0005) variants...");
    let dense = build_group("dense", n_dense, 0.375, 0.0625, 0xD0E5);
    let sparse = build_group("sparse", n_sparse, 0.001, 0.0, 0x5A4E);

    println!(
        "  dense:  {} ; mean het_ct={}",
        container_summary(&dense),
        dense.iter().map(|v| v.het_ct).sum::<u64>() / dense.len() as u64
    );
    println!(
        "  sparse: {} ; mean het_ct={}",
        container_summary(&sparse),
        sparse.iter().map(|v| v.het_ct).sum::<u64>() / sparse.len() as u64
    );
    println!();

    let d = time_pairs("dense x dense", &dense, &dense, false);
    let s = time_pairs("sparse x sparse", &sparse, &sparse, false);
    let m = time_pairs("dense x sparse", &dense, &sparse, true);

    println!("\n--- ratios ---");
    println!("dense / sparse  per-pair cost ratio: {:.1}x", d / s);
    println!("dense / mixed   per-pair cost ratio: {:.1}x", d / m);

    println!("\n--- implication: time share for a given dense-pair fraction ---");
    println!("(using measured dense={d:.0} ns, sparse={s:.0} ns per pair)");
    for frac in [0.009_f64, 0.076] {
        // Treat non-dense as sparse cost (lower bound on dense dominance;
        // real mixed pairs cost more than sparse, so this is conservative).
        let dense_time = frac * d;
        let rest_time = (1.0 - frac) * s;
        let share = dense_time / (dense_time + rest_time);
        println!(
            "  dense fraction {:>5.1}%  ->  {:>5.1}% of total time is in dense pairs",
            frac * 100.0,
            share * 100.0
        );
    }
}
