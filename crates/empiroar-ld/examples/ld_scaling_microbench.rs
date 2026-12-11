//! Parallel-scaling microbenchmark for the per-pair LD kernel.
//!
//! Companion to `ld_pair_microbench`. That one proved dense x dense pairs
//! are ~30x more expensive than sparse x sparse. This one answers the
//! NEXT question: when we run a FIXED batch of `pair_r2` calls across
//! T threads, does throughput scale ~linearly with cores (=> the kernel
//! is ALU/compute-bound and parallelism is the right lever) or does it
//! flatten out (=> memory-bandwidth / cache / scheduling contention caps
//! us well below core count)?
//!
//! Method: build a fixed pool of variants, materialize a fixed Vec of
//! (i, j) index pairs, then run the SAME pair list under rayon pools of
//! size 1, 2, 4, 6, 8, 10. Each pair is independent, embarrassingly
//! parallel, no locks, no shared mutable state (each task returns a
//! partial sum). Pure kernel throughput. Reports wall time, pairs/sec,
//! and speedup vs the 1-thread run.
//!
//! Run with:
//!   cargo run --release -p empiroar --example ld_scaling_microbench
//!
//! We test three pair MIXES separately because the scaling story may
//! differ by density: all-dense, all-sparse, and a realistic ~8% dense
//! mix.

use std::hint::black_box;
use std::time::Instant;

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::roaring_bit_counts::calculate_r2_cached;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const N_SAMPLES: u32 = 500_000;

struct Variant {
    geno: ETXRoaringGenotype,
    het_ct: u64,
    alt_ct: u64,
    miss_ct: u64,
}

impl Variant {
    fn new(id: &str, het_p: f64, alt_p: f64, rng: &mut StdRng) -> Self {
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
        hets.run_optimize();
        alt.run_optimize();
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

fn build_group(prefix: &str, count: usize, het_p: f64, alt_p: f64, seed: u64) -> Vec<Variant> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..count)
        .map(|i| Variant::new(&format!("{prefix}:{i}"), het_p, alt_p, &mut rng))
        .collect()
}

#[inline]
fn eval(v: &[Variant], i: usize, j: usize) -> f64 {
    let a = &v[i];
    let b = &v[j];
    calculate_r2_cached(
        &a.geno, a.het_ct, a.alt_ct, a.miss_ct, &b.geno, b.het_ct, b.alt_ct, b.miss_ct, N_SAMPLES,
    )
}

/// Run the fixed `pairs` list across a rayon pool of `threads` threads.
/// Returns (elapsed_seconds, sink) where sink prevents dead-code elim.
fn run_at(threads: usize, variants: &[Variant], pairs: &[(usize, usize)]) -> (f64, f64) {
    use rayon::prelude::*;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool");
    // Warmup inside the pool so worker threads are spawned/pinned before timing.
    let warm: f64 = pool.install(|| {
        pairs
            .par_iter()
            .take(64)
            .map(|&(i, j)| eval(variants, i, j))
            .sum()
    });
    black_box(warm);

    let t = Instant::now();
    let sink: f64 = pool.install(|| pairs.par_iter().map(|&(i, j)| eval(variants, i, j)).sum());
    let elapsed = t.elapsed().as_secs_f64();
    (elapsed, sink)
}

fn scaling_report(label: &str, variants: &[Variant], pairs: &[(usize, usize)]) {
    println!("\n=== {label}  ({} pairs) ===", pairs.len());
    println!(
        "{:>8} {:>12} {:>14} {:>10} {:>12}",
        "threads", "wall_ms", "pairs/sec", "speedup", "ns/pair"
    );
    let mut base = 0.0f64;
    for &t in &[1usize, 2, 4, 6, 8, 10] {
        let (elapsed, sink) = run_at(t, variants, pairs);
        black_box(sink);
        if t == 1 {
            base = elapsed;
        }
        let pps = pairs.len() as f64 / elapsed;
        let speedup = base / elapsed;
        let ns_per_pair = elapsed * 1e9 / pairs.len() as f64;
        println!(
            "{t:>8} {:>12.1} {:>14.0} {:>9.2}x {:>12.0}",
            elapsed * 1e3,
            pps,
            speedup,
            ns_per_pair
        );
    }
}

fn main() {
    let phys = num_cpus::get_physical();
    let logical = num_cpus::get();
    println!("LD kernel parallel-scaling microbench (N={N_SAMPLES} samples)");
    println!("host cores: physical={phys} logical={logical}");
    println!("Each pair is independent; par_iter over a fixed pair list, no shared state.\n");

    // Pools: small variant counts, big pair lists (so per-thread work is
    // large enough to amortize scheduling). Dense is expensive so use fewer.
    let n_dense = 120usize;
    let n_sparse = 800usize;
    println!("Building {n_dense} dense (MAF~0.25) + {n_sparse} sparse (MAF~0.0005) variants...");
    let dense = build_group("dense", n_dense, 0.375, 0.0625, 0xD0E5);
    let sparse = build_group("sparse", n_sparse, 0.001, 0.0, 0x5A4E);

    // Build a single combined variant vec so a "mixed" pair list can index
    // both. Layout: [dense.. , sparse..].
    let mut all: Vec<Variant> = Vec::new();
    for v in dense {
        all.push(v);
    }
    let dense_end = all.len();
    for v in sparse {
        all.push(v);
    }
    let sparse_end = all.len();

    // ---- pair lists ----
    // All-dense: all pairs among [0, dense_end).
    let mut dense_pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..dense_end {
        for j in (i + 1)..dense_end {
            dense_pairs.push((i, j));
        }
    }
    // All-sparse: all pairs among [dense_end, sparse_end). Cap count to a
    // comparable wall time.
    let mut sparse_pairs: Vec<(usize, usize)> = Vec::new();
    'outer: for i in dense_end..sparse_end {
        for j in (i + 1)..sparse_end {
            sparse_pairs.push((i, j));
            if sparse_pairs.len() >= 400_000 {
                break 'outer;
            }
        }
    }
    // Realistic mix: ~8% dense-involved pairs. Deterministic interleave.
    let mut mix_pairs: Vec<(usize, usize)> = Vec::new();
    let mut rng = StdRng::seed_from_u64(0x_1A2B_5EED_u64.wrapping_add(7));
    for _ in 0..200_000 {
        let r: f64 = rng.gen();
        if r < 0.08 {
            // dense x (dense or sparse)
            let i = rng.gen_range(0..dense_end);
            let j = rng.gen_range(0..sparse_end);
            if i != j {
                mix_pairs.push((i.min(j), i.max(j)));
            }
        } else {
            let i = rng.gen_range(dense_end..sparse_end);
            let j = rng.gen_range(dense_end..sparse_end);
            if i != j {
                mix_pairs.push((i.min(j), i.max(j)));
            }
        }
    }

    scaling_report("ALL DENSE x DENSE", &all, &dense_pairs);
    scaling_report("ALL SPARSE x SPARSE", &all, &sparse_pairs);
    scaling_report("MIX (~8% dense-involved)", &all, &mix_pairs);
}
