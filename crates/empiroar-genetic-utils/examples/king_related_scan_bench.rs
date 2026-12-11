//! Stripe engine versus the hybrid triangle, in memory.
//!
//! Prints seconds, retained pairs, stripes, and resident genotype bytes.
//! Not a CI gate. This example does not shell out to plink2.
//!
//! `N` and `VARIANTS` override the built-in grid so a later run can time
//! 25k samples without editing this file.
//!
//! ```text
//! cargo run --release -p empiroar-genetic-utils --example king_related_scan_bench --features king-bench
//! N=25000 VARIANTS=256 cargo run --release -p empiroar-genetic-utils --example king_related_scan_bench --features king-bench
//! ```

use std::env;
use std::hint::black_box;
use std::time::Instant;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genetic_utils::{
    scan_stripes, HybridAccumulator, PairCountAccumulator, StripeEmit, STRIPE_RECORD_BYTES,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const FLOOR: f64 = 0.0442;
const SEED: u64 = 0x4B_49_4E_47;

fn geno(id: &str, codes: &[i8]) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(id.to_string());
    for (i, &c) in codes.iter().enumerate() {
        match c {
            1 => g.hets.add(i as u32),
            2 => g.encoded_homs.add(i as u32),
            3 => g.missings.add(i as u32),
            _ => {}
        }
    }
    g
}

fn variants(n: usize, n_variants: usize, rare_fraction: f64) -> Vec<ETXRoaringGenotype> {
    let mut rng = StdRng::seed_from_u64(SEED);
    (0..n_variants)
        .map(|v| {
            let rare = rng.gen::<f64>() < rare_fraction;
            let mut codes = vec![0i8; n];
            if rare {
                let k = (n / 50).max(1);
                for _ in 0..k {
                    let s = rng.gen_range(0..n);
                    codes[s] = if rng.gen_bool(0.5) { 1 } else { 2 };
                }
            } else {
                for c in &mut codes {
                    *c = match rng.gen_range(0..10) {
                        0..=6 => 0,
                        7..=8 => 1,
                        _ => 2,
                    };
                }
            }
            geno(&format!("v{v}"), &codes)
        })
        .collect()
}

fn env_usize(name: &str) -> Option<usize> {
    env::var(name).ok().and_then(|v| v.parse().ok())
}

fn main() {
    println!("path\tn\tvariants\trare_fraction\tseconds\tsec_per_variant\tretained\tstripes\tresident_bytes");
    let sizes: Vec<usize> = match env_usize("N") {
        Some(n) => vec![n],
        None => vec![256, 512, 1024],
    };
    let n_variants = env_usize("VARIANTS").unwrap_or(256);
    for &n in &sizes {
        for &rare in &[0.0f64, 0.9] {
            let vars = variants(n, n_variants, rare);
            let t0 = Instant::now();
            let mut acc = HybridAccumulator::new(n);
            for g in &vars {
                acc.accumulate_variant(g);
            }
            black_box(acc.finish());
            let hybrid_s = t0.elapsed().as_secs_f64();
            println!(
                "hybrid\t{n}\t{n_variants}\t{rare:.1}\t{hybrid_s:.4}\t{:.6}\t\t\t",
                hybrid_s / n_variants as f64
            );

            // Eight pair-rows of the last sample. Forces more than one stripe
            // once n is large enough that eight rows do not cover the triangle.
            let narrow = n.saturating_sub(1).saturating_mul(STRIPE_RECORD_BYTES) * 8;
            time_stripe(&vars, n, n_variants, rare, narrow, "stripe");

            let wide = n.saturating_sub(1).saturating_mul(STRIPE_RECORD_BYTES) * 64;
            time_stripe(&vars, n, n_variants, rare, wide, "stripe-wide");
        }
    }
}

fn time_stripe(
    vars: &[ETXRoaringGenotype],
    n: usize,
    n_variants: usize,
    rare: f64,
    budget: usize,
    label: &str,
) {
    let t = Instant::now();
    let out = scan_stripes(vars, n, FLOOR, budget, StripeEmit::Collect).expect("scan");
    let scan_s = t.elapsed().as_secs_f64();
    println!(
        "{label}\t{n}\t{n_variants}\t{rare:.1}\t{scan_s:.4}\t{:.6}\t{}\t{}\t{}",
        scan_s / n_variants as f64,
        out.retained,
        out.stripes,
        out.resident_bytes
    );
}
