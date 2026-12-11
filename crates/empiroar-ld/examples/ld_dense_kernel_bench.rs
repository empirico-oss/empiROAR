//! Dense-pair LD r² kernel proof-of-concept benchmark.
//!
//! Hypothesis under test: for the
//! DENSE × DENSE pair class — the one the
//! [`ld_pair_microbench`](./ld_pair_microbench.rs) measured at ~93 µs /
//! pair, ~30× a sparse pair, and which dominates real-workload runtime —
//! computing the four cross-counts (`hh, ha, ah, aa`) with a fused
//! popcount-AND over packed `Vec<u64>` bit-planes is bit-identical to
//! the production croaring kernel and meaningfully (≥2–3×) faster.
//!
//! Hard constraints (zero prod risk):
//! - Lives in ONE file under `examples/` (auto-discovered).
//! - No edits to `src/` and no `Cargo.toml` changes.
//! - Bit-identical to [`calculate_r2_cached`] (the production kernel)
//!   is the gating correctness check, asserted via `.to_bits()` equality
//!   before any timing is trusted.
//!
//! What's measured:
//! - K0 (baseline / oracle): the production `calculate_r2_cached`
//!   missing-free fast path.
//! - K1 (scalar fused): one pass over the four word arrays with four
//!   `count_ones()` accumulators; same f64 formula as K0.
//! - K2 (aarch64 NEON, when compiled for Apple Silicon / ARM64): the
//!   same fused four-way AND-popcount expressed as `vandq_u8 + vcntq_u8`
//!   + widening accumulation, dodging the GPR↔SIMD shuffles `count_ones`
//!   incurs on ARM.
//!
//! Decision gate (read after running):
//! - If K1 or K2 is ≥~2–3× faster than K0 with bit-identical r² across
//!   the validation sweep → idea is real; integrate as a dense fast path
//!   in a follow-up.
//! - If neither beats croaring meaningfully → croaring is near-optimal
//!   on this data; drop this lever and refocus on cutting dense-pair
//!   COUNT (MIS / dead-skip).
//!
//! Run with:
//!   cargo run --release -p empiroar --example ld_dense_kernel_bench

use std::hint::black_box;
use std::time::Instant;

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::roaring_bit_counts::calculate_r2_cached;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Benchmark sample count, at biobank scale.
/// Deliberately not a multiple of 64 — exercises the partial-tail-word
/// path in both kernels.
const N_SAMPLES: u32 = 500_000;

// =====================================================================
// Packed bit-plane representation
// =====================================================================

/// Packed `hets`/`alt_homs` as dense `Vec<u64>` bit-planes.
///
/// `het[i >> 6] & (1 << (i & 63)) == 1` iff sample `i` is a het. Trailing
/// bits past `N_SAMPLES` are zero in BOTH the het and alt planes, so an
/// AND-popcount over the full word vector is correct (the spurious tail
/// bits AND to zero).
///
/// Amortization model: this is the data structure a future dense
/// fast-path would build once per variant when it enters the window
/// (analogous to the cached `VariantAggregates`). The bench precomputes
/// it once and times only the per-pair pass, which is the apples-to-
/// apples comparison vs `calculate_r2_cached` (whose per-variant
/// cardinalities are also already cached on `WindowEntry`).
struct PackedDense {
    /// One bit per sample for `hets`, `ceil(N/64)` u64 words.
    het: Vec<u64>,
    /// Same layout for `encoded_homs`.
    alt: Vec<u64>,
}

impl PackedDense {
    fn from_genotype(g: &ETXRoaringGenotype, total_samples: u32) -> Self {
        let words = ((total_samples as usize) + 63) / 64;
        let mut het = vec![0u64; words];
        let mut alt = vec![0u64; words];
        for s in g.hets.iter() {
            if s < total_samples {
                het[(s as usize) >> 6] |= 1u64 << ((s as usize) & 63);
            }
        }
        for s in g.encoded_homs.iter() {
            if s < total_samples {
                alt[(s as usize) >> 6] |= 1u64 << ((s as usize) & 63);
            }
        }
        PackedDense { het, alt }
    }

    fn words(&self) -> usize {
        self.het.len()
    }
}

// =====================================================================
// Shared f64 formula (verbatim copy of calculate_r2_cached fast path)
// =====================================================================

/// Convert integer cross-counts `(hh, ha, ah, aa)` plus per-variant
/// aggregates into r².
///
/// This is a byte-for-byte transcription of the f64 sequence in
/// [`calculate_r2_cached`](empiroar_core::roaring_bit_maps::calculate_r2_cached)'s
/// missing-free fast path (lines 414-436 of
/// `crates/empiroar/src/roaring_bit_counts.rs`). The whole point is to
/// keep this arithmetic identical so the ONLY remaining variable is
/// HOW we produced `(hh, ha, ah, aa)`. If the four integers match, the
/// r² is bit-identical by construction.
#[allow(non_snake_case)]
#[inline]
fn r2_from_counts(
    hh: u64,
    ha: u64,
    ah: u64,
    aa: u64,
    h1: u64,
    a1: u64,
    h2: u64,
    a2: u64,
    total_samples: u32,
) -> f64 {
    let n_valid = total_samples as u64;
    if n_valid < 2 {
        return 0.0;
    }
    let n = n_valid as f64;
    let h1_v = h1 as f64;
    let a1_v = a1 as f64;
    let h2_v = h2 as f64;
    let a2_v = a2 as f64;

    let sx = h1_v + 2.0 * a1_v;
    let sxx = h1_v + 4.0 * a1_v;
    let sy = h2_v + 2.0 * a2_v;
    let syy = h2_v + 4.0 * a2_v;
    let sxy = (hh as f64) + 2.0 * (ha as f64) + 2.0 * (ah as f64) + 4.0 * (aa as f64);

    let cov_n = n * sxy - sx * sy;
    let var_x_n = n * sxx - sx * sx;
    let var_y_n = n * syy - sy * sy;
    let denom = var_x_n * var_y_n;

    if denom > 0.0 {
        ((cov_n * cov_n) / denom).min(1.0)
    } else {
        0.0
    }
}

// =====================================================================
// K1 — scalar fused 4-accumulator popcount-AND
// =====================================================================

/// One pass over `(h1, a1, h2, a2)` planes accumulating the four
/// cross-popcounts. Tail bits past `N` are zero in both operands, so
/// full-word ANDs are correct.
#[inline]
fn dense_counts_scalar(p1: &PackedDense, p2: &PackedDense) -> (u64, u64, u64, u64) {
    debug_assert_eq!(p1.words(), p2.words());
    let h1 = p1.het.as_slice();
    let a1 = p1.alt.as_slice();
    let h2 = p2.het.as_slice();
    let a2 = p2.alt.as_slice();
    let words = h1.len();
    let mut hh: u64 = 0;
    let mut ha: u64 = 0;
    let mut ah: u64 = 0;
    let mut aa: u64 = 0;
    for i in 0..words {
        let h1i = h1[i];
        let a1i = a1[i];
        let h2i = h2[i];
        let a2i = a2[i];
        hh += (h1i & h2i).count_ones() as u64;
        ha += (h1i & a2i).count_ones() as u64;
        ah += (a1i & h2i).count_ones() as u64;
        aa += (a1i & a2i).count_ones() as u64;
    }
    (hh, ha, ah, aa)
}

fn r2_dense_scalar(
    p1: &PackedDense,
    aggs1: (u64, u64),
    p2: &PackedDense,
    aggs2: (u64, u64),
    total_samples: u32,
) -> f64 {
    let (hh, ha, ah, aa) = dense_counts_scalar(p1, p2);
    let (h1, a1) = aggs1;
    let (h2, a2) = aggs2;
    r2_from_counts(hh, ha, ah, aa, h1, a1, h2, a2, total_samples)
}

// =====================================================================
// K2 — aarch64 NEON fused 4-accumulator popcount-AND
// =====================================================================
//
// Strategy: process 16 bytes (= 2 u64 words) per iteration with
// `vld1q_u8`. For each of the four AND-products compute `vcntq_u8`
// (per-byte popcount, range [0,8]), then widen-pair-accumulate into a
// `uint16x8_t` accumulator with `vpadalq_u8`. With N_SAMPLES=500,000,
// we have 7813 u64 words = 62,504 bytes = 3906 full 16-byte chunks + a
// possible 1-word (8-byte) tail handled scalar.
//
// u16x8 lane overflow check: each `vpadalq_u8` adds at most 8+8=16 per
// lane. With 3906 chunks that's ≤ 62,496 per lane — fits in u16
// (65,535). Safe to defer the u16→u64 widening to a single end-of-loop
// horizontal reduction.

#[cfg(target_arch = "aarch64")]
#[inline]
fn dense_counts_neon(p1: &PackedDense, p2: &PackedDense) -> (u64, u64, u64, u64) {
    use std::arch::aarch64::{
        uint16x8_t, vaddvq_u16, vandq_u8, vcntq_u8, vdupq_n_u16, vld1q_u8, vpadalq_u8,
    };

    debug_assert_eq!(p1.words(), p2.words());
    let words = p1.words();
    let bytes = words * 8;
    let chunks = bytes / 16; // full 16-byte (= 2 u64) iterations
    let tail_words = words - chunks * 2; // 0 or 1 trailing u64

    let p_h1 = p1.het.as_ptr() as *const u8;
    let p_a1 = p1.alt.as_ptr() as *const u8;
    let p_h2 = p2.het.as_ptr() as *const u8;
    let p_a2 = p2.alt.as_ptr() as *const u8;

    let mut acc_hh: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_ha: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_ah: uint16x8_t = unsafe { vdupq_n_u16(0) };
    let mut acc_aa: uint16x8_t = unsafe { vdupq_n_u16(0) };

    unsafe {
        let mut off = 0isize;
        for _ in 0..chunks {
            let vh1 = vld1q_u8(p_h1.offset(off));
            let va1 = vld1q_u8(p_a1.offset(off));
            let vh2 = vld1q_u8(p_h2.offset(off));
            let va2 = vld1q_u8(p_a2.offset(off));

            acc_hh = vpadalq_u8(acc_hh, vcntq_u8(vandq_u8(vh1, vh2)));
            acc_ha = vpadalq_u8(acc_ha, vcntq_u8(vandq_u8(vh1, va2)));
            acc_ah = vpadalq_u8(acc_ah, vcntq_u8(vandq_u8(va1, vh2)));
            acc_aa = vpadalq_u8(acc_aa, vcntq_u8(vandq_u8(va1, va2)));

            off += 16;
        }
    }

    // Horizontal reduction: u16x8 lane-sum to u64. `vaddvq_u16` returns
    // u16; with the overflow bound above (≤ 56,560 per lane × 8 lanes =
    // 452,480 max total per accumulator) we'd actually overflow at the
    // horizontal step. So widen first by splitting into two u32x4 halves
    // via vget_low / vget_high + vpaddlq_u16, sum those, then add as u64.
    use std::arch::aarch64::{vaddlvq_u16, vaddvq_u32, vget_high_u16, vget_low_u16, vpaddlq_u16};
    let _ = (vaddvq_u16, vget_high_u16, vget_low_u16, vaddvq_u32);

    let mut hh = unsafe { vaddlvq_u16(acc_hh) } as u64; // returns u32 sum of all 8 lanes
    let mut ha = unsafe { vaddlvq_u16(acc_ha) } as u64;
    let mut ah = unsafe { vaddlvq_u16(acc_ah) } as u64;
    let mut aa = unsafe { vaddlvq_u16(acc_aa) } as u64;

    // Tail: 0 or 1 trailing u64 not covered by the 16-byte loop.
    if tail_words > 0 {
        let i = words - 1;
        let h1i = p1.het[i];
        let a1i = p1.alt[i];
        let h2i = p2.het[i];
        let a2i = p2.alt[i];
        hh += (h1i & h2i).count_ones() as u64;
        ha += (h1i & a2i).count_ones() as u64;
        ah += (a1i & h2i).count_ones() as u64;
        aa += (a1i & a2i).count_ones() as u64;
    }

    let _ = vpaddlq_u16; // imported for documentation of the overflow analysis
    (hh, ha, ah, aa)
}

#[cfg(target_arch = "aarch64")]
fn r2_dense_neon(
    p1: &PackedDense,
    aggs1: (u64, u64),
    p2: &PackedDense,
    aggs2: (u64, u64),
    total_samples: u32,
) -> f64 {
    let (hh, ha, ah, aa) = dense_counts_neon(p1, p2);
    let (h1, a1) = aggs1;
    let (h2, a2) = aggs2;
    r2_from_counts(hh, ha, ah, aa, h1, a1, h2, a2, total_samples)
}

// =====================================================================
// Variant container with both representations
// =====================================================================

struct Variant {
    geno: ETXRoaringGenotype,
    packed: PackedDense,
    het_ct: u64,
    alt_ct: u64,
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
        // Match the engine's representation choices: roaring decides
        // bitset/array per container internally; we only `run_optimize`
        // to mirror what real loaded variants look like.
        hets.run_optimize();
        alt.run_optimize();
        let mut geno = ETXRoaringGenotype::new(id.to_string());
        geno.hets = hets;
        geno.encoded_homs = alt;
        let het_ct = geno.hets.cardinality();
        let alt_ct = geno.encoded_homs.cardinality();
        let packed = PackedDense::from_genotype(&geno, N_SAMPLES);
        Variant {
            geno,
            packed,
            het_ct,
            alt_ct,
        }
    }
}

fn build_group(prefix: &str, count: usize, het_p: f64, alt_p: f64, seed: u64) -> Vec<Variant> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..count)
        .map(|i| Variant::new(&format!("{prefix}:{i}"), het_p, alt_p, &mut rng))
        .collect()
}

// =====================================================================
// Validation — bit-identical r² across density classes
// =====================================================================

/// Compute K0's hh/ha/ah/aa via croaring `and_cardinality` so we can
/// compare integer counts directly (not just the final r²). Mirrors the
/// fast-path computation in `calculate_r2_cached`.
fn k0_counts(a: &ETXRoaringGenotype, b: &ETXRoaringGenotype) -> (u64, u64, u64, u64) {
    let hh = a.hets.and_cardinality(&b.hets);
    let ha = a.hets.and_cardinality(&b.encoded_homs);
    let ah = a.encoded_homs.and_cardinality(&b.hets);
    let aa = a.encoded_homs.and_cardinality(&b.encoded_homs);
    (hh, ha, ah, aa)
}

fn bits_eq(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

#[allow(clippy::too_many_arguments)]
fn validate_pair(label: &str, a: &Variant, b: &Variant) -> bool {
    let r2_k0 = calculate_r2_cached(
        &a.geno, a.het_ct, a.alt_ct, 0, &b.geno, b.het_ct, b.alt_ct, 0, N_SAMPLES,
    );
    let counts_k0 = k0_counts(&a.geno, &b.geno);
    let counts_k1 = dense_counts_scalar(&a.packed, &b.packed);
    let r2_k1 = r2_dense_scalar(
        &a.packed,
        (a.het_ct, a.alt_ct),
        &b.packed,
        (b.het_ct, b.alt_ct),
        N_SAMPLES,
    );

    let mut ok = true;
    if counts_k0 != counts_k1 {
        eprintln!(
            "VALIDATION FAIL [{label}]: K0 counts {:?} != K1 counts {:?}",
            counts_k0, counts_k1
        );
        ok = false;
    }
    if !bits_eq(r2_k0, r2_k1) {
        eprintln!(
            "VALIDATION FAIL [{label}]: K0 r2 bits=0x{:x} ({}) != K1 bits=0x{:x} ({})",
            r2_k0.to_bits(),
            r2_k0,
            r2_k1.to_bits(),
            r2_k1
        );
        ok = false;
    }

    #[cfg(target_arch = "aarch64")]
    {
        let counts_k2 = dense_counts_neon(&a.packed, &b.packed);
        let r2_k2 = r2_dense_neon(
            &a.packed,
            (a.het_ct, a.alt_ct),
            &b.packed,
            (b.het_ct, b.alt_ct),
            N_SAMPLES,
        );
        if counts_k0 != counts_k2 {
            eprintln!(
                "VALIDATION FAIL [{label} NEON]: K0 counts {:?} != K2 counts {:?}",
                counts_k0, counts_k2
            );
            ok = false;
        }
        if !bits_eq(r2_k0, r2_k2) {
            eprintln!(
                "VALIDATION FAIL [{label} NEON]: K0 r2 bits=0x{:x} ({}) != K2 bits=0x{:x} ({})",
                r2_k0.to_bits(),
                r2_k0,
                r2_k2.to_bits(),
                r2_k2,
            );
            ok = false;
        }
    }
    ok
}

/// Build a small per-density-class sweep + corner cases (constant
/// variant, fully-correlated pair). The bench refuses to run timings
/// unless every assertion passes — bit-identical r² is the load-bearing
/// invariant the production dispatch depends on.
fn run_validation() {
    println!("== Validation: bit-identical r² across density classes ==");
    // 1) Dense × dense — the target class.
    let dense = build_group("v_dense", 8, 0.375, 0.0625, 0xD0E5);
    let mut ok = true;
    for i in 0..dense.len() {
        for j in (i + 1)..dense.len() {
            ok &= validate_pair(&format!("dense[{i},{j}]"), &dense[i], &dense[j]);
        }
    }
    // 2) Medium × medium.
    let medium = build_group("v_med", 8, 0.05, 0.005, 0xBEE5);
    for i in 0..medium.len() {
        for j in (i + 1)..medium.len() {
            ok &= validate_pair(&format!("medium[{i},{j}]"), &medium[i], &medium[j]);
        }
    }
    // 3) Sparse × sparse.
    let sparse = build_group("v_sparse", 8, 0.001, 0.0, 0x5A4E);
    for i in 0..sparse.len() {
        for j in (i + 1)..sparse.len() {
            ok &= validate_pair(&format!("sparse[{i},{j}]"), &sparse[i], &sparse[j]);
        }
    }
    // 4) Cross density: dense × sparse, dense × medium.
    for i in 0..4 {
        for j in 0..4 {
            ok &= validate_pair(&format!("dense[{i}] x sparse[{j}]"), &dense[i], &sparse[j]);
            ok &= validate_pair(&format!("dense[{i}] x medium[{j}]"), &dense[i], &medium[j]);
        }
    }
    // 5) Corner: constant variant (all-zero hets+alt) -> denom==0 -> 0.0.
    let constant = Variant {
        geno: ETXRoaringGenotype::new("const".into()),
        packed: PackedDense {
            het: vec![0u64; ((N_SAMPLES as usize) + 63) / 64],
            alt: vec![0u64; ((N_SAMPLES as usize) + 63) / 64],
        },
        het_ct: 0,
        alt_ct: 0,
    };
    ok &= validate_pair("constant x dense[0]", &constant, &dense[0]);
    // 6) Self-pair: perfectly correlated -> r²==1.0 (or 0.0 if constant);
    // exercises max-popcount path.
    ok &= validate_pair("dense[0] x dense[0]", &dense[0], &dense[0]);
    // 7) Adjacent partially-correlated pair to exercise the tail-word
    // partial-bit path (N=500,000 ≠ multiple of 64).
    let mut sharp_a = build_group("v_sharp_a", 1, 0.4, 0.05, 0xFACE);
    let mut sharp_b = build_group("v_sharp_b", 1, 0.4, 0.05, 0xC0DE);
    ok &= validate_pair("tail-sharp pair", &sharp_a[0], &sharp_b[0]);
    // touch to silence dead-code lints in case the compiler complains
    sharp_a.clear();
    sharp_b.clear();

    if !ok {
        panic!("Dense kernel validation FAILED — refusing to run timings.");
    }
    println!(
        "  all validation pairs bit-identical (K0 = K1{}).\n",
        if cfg!(target_arch = "aarch64") {
            " = K2[NEON]"
        } else {
            ""
        }
    );
}

// =====================================================================
// Timing — single-thread and rayon-pool scaling
// =====================================================================

/// One timed pass over `pairs` calling `kernel`. Returns (elapsed_secs,
/// sink) where the sink prevents dead-code elimination.
fn time_serial(
    label: &str,
    pairs: &[(usize, usize)],
    mut kernel: impl FnMut(usize, usize) -> f64,
) -> f64 {
    // Warmup: a few iterations to settle caches / branch predictors.
    let mut warm = 0.0f64;
    for &(i, j) in pairs.iter().take(64) {
        warm += kernel(i, j);
    }
    black_box(warm);

    let t = Instant::now();
    let mut sink = 0.0f64;
    for &(i, j) in pairs {
        sink += kernel(i, j);
    }
    let elapsed = t.elapsed().as_secs_f64();
    black_box(sink);
    let ns_per_pair = elapsed * 1e9 / pairs.len() as f64;
    println!(
        "{label:<26} pairs={:>7} total={:>8.1} ms  {:>9.0} ns/pair",
        pairs.len(),
        elapsed * 1e3,
        ns_per_pair
    );
    ns_per_pair
}

fn pool_scaling<KFn>(label: &str, pairs: &[(usize, usize)], kernel: KFn)
where
    KFn: Fn(usize, usize) -> f64 + Send + Sync,
{
    use rayon::prelude::*;
    println!("\n  -- {label} : rayon-pool scaling --");
    println!(
        "  {:>8} {:>12} {:>14} {:>10} {:>12}",
        "threads", "wall_ms", "pairs/sec", "speedup", "ns/pair"
    );
    let mut base = 0.0f64;
    for &t in &[1usize, 2, 4, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build()
            .expect("pool");
        // Warmup inside the pool (spawns workers before timing).
        let warm: f64 =
            pool.install(|| pairs.par_iter().take(64).map(|&(i, j)| kernel(i, j)).sum());
        black_box(warm);

        let start = Instant::now();
        let sink: f64 = pool.install(|| pairs.par_iter().map(|&(i, j)| kernel(i, j)).sum());
        let elapsed = start.elapsed().as_secs_f64();
        black_box(sink);
        if t == 1 {
            base = elapsed;
        }
        let pps = pairs.len() as f64 / elapsed;
        let speedup = base / elapsed;
        let ns_per_pair = elapsed * 1e9 / pairs.len() as f64;
        println!(
            "  {t:>8} {:>12.1} {:>14.0} {:>9.2}x {:>12.0}",
            elapsed * 1e3,
            pps,
            speedup,
            ns_per_pair,
        );
    }
}

fn main() {
    let phys = num_cpus::get_physical();
    let logical = num_cpus::get();
    println!("Dense LD kernel POC (N={N_SAMPLES} samples)");
    println!("host cores: physical={phys} logical={logical}");
    #[cfg(target_arch = "aarch64")]
    println!("NEON kernel: ENABLED (cfg target_arch=aarch64)");
    #[cfg(not(target_arch = "aarch64"))]
    println!("NEON kernel: skipped (not aarch64); compare K0 vs K1 only");
    println!();

    run_validation();

    // Build a single dense pool used across all benches.
    let n_dense = 120usize;
    println!("Building {n_dense} dense (MAF~0.25) variants @ N={N_SAMPLES}...");
    let t_build = Instant::now();
    let dense = build_group("dense", n_dense, 0.375, 0.0625, 0xD0E5);
    let build_secs = t_build.elapsed().as_secs_f64();
    let mean_het: u64 = dense.iter().map(|v| v.het_ct).sum::<u64>() / dense.len() as u64;
    let words = dense[0].packed.words();
    let bytes_per_plane = words * 8;
    println!(
        "  built in {:.2}s; mean het_ct={mean_het}; packed planes: {words} u64 words = {bytes_per_plane} bytes / variant (×2 planes)",
        build_secs
    );

    // Estimate precompute cost per variant separately (build_group does
    // both bitmap generation AND packing). Time a clean "pack only" pass
    // so the amortization analysis isn't polluted by RNG cost.
    let t_pack = Instant::now();
    let _packs: Vec<PackedDense> = dense
        .iter()
        .map(|v| PackedDense::from_genotype(&v.geno, N_SAMPLES))
        .collect();
    let pack_ns_per_variant = t_pack.elapsed().as_nanos() as f64 / dense.len() as f64;
    println!(
        "  pack-only cost: {:.1} µs / variant (one-shot per variant on window entry)",
        pack_ns_per_variant / 1e3,
    );

    // Build the full lower-triangular dense pair list.
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..dense.len() {
        for j in (i + 1)..dense.len() {
            pairs.push((i, j));
        }
    }
    println!("\nPair list: {} dense×dense pairs", pairs.len());

    // -- Single-thread head-to-head --
    println!("\n== Single-thread per-pair cost ==");
    let ns_k0 = time_serial("K0  croaring (prod)", &pairs, |i, j| {
        let a = &dense[i];
        let b = &dense[j];
        calculate_r2_cached(
            &a.geno, a.het_ct, a.alt_ct, 0, &b.geno, b.het_ct, b.alt_ct, 0, N_SAMPLES,
        )
    });
    let ns_k1 = time_serial("K1  scalar fused", &pairs, |i, j| {
        let a = &dense[i];
        let b = &dense[j];
        r2_dense_scalar(
            &a.packed,
            (a.het_ct, a.alt_ct),
            &b.packed,
            (b.het_ct, b.alt_ct),
            N_SAMPLES,
        )
    });
    #[cfg(target_arch = "aarch64")]
    let ns_k2 = time_serial("K2  NEON fused", &pairs, |i, j| {
        let a = &dense[i];
        let b = &dense[j];
        r2_dense_neon(
            &a.packed,
            (a.het_ct, a.alt_ct),
            &b.packed,
            (b.het_ct, b.alt_ct),
            N_SAMPLES,
        )
    });

    println!("\n-- ratios (single-thread) --");
    println!(
        "  K0 / K1 = {:.2}x  (scalar fused vs croaring)",
        ns_k0 / ns_k1
    );
    #[cfg(target_arch = "aarch64")]
    {
        println!(
            "  K0 / K2 = {:.2}x  (NEON   fused vs croaring)",
            ns_k0 / ns_k2
        );
        println!(
            "  K1 / K2 = {:.2}x  (NEON   vs scalar fused)",
            ns_k1 / ns_k2
        );
    }

    // Amortization break-even: how many pairs per dense variant must we
    // run for the pack precompute to pay back vs K0?
    // pair_savings = (ns_k0 - ns_kX) per pair × pairs_per_variant
    // pack_cost     = pack_ns_per_variant
    let breakeven_k1 = if ns_k0 > ns_k1 {
        pack_ns_per_variant / (ns_k0 - ns_k1)
    } else {
        f64::INFINITY
    };
    println!(
        "  K1 break-even: ~{:.1} pairs/variant to recoup pack cost ({:.1} µs)",
        breakeven_k1,
        pack_ns_per_variant / 1e3
    );
    #[cfg(target_arch = "aarch64")]
    {
        let breakeven_k2 = if ns_k0 > ns_k2 {
            pack_ns_per_variant / (ns_k0 - ns_k2)
        } else {
            f64::INFINITY
        };
        println!(
            "  K2 break-even: ~{:.1} pairs/variant to recoup pack cost ({:.1} µs)",
            breakeven_k2,
            pack_ns_per_variant / 1e3
        );
    }

    // -- Pool-scaling: confirm the faster kernel still scales --
    println!("\n== Pool-scaling (does the faster kernel still scale?) ==");
    pool_scaling("K0  croaring (prod)", &pairs, |i, j| {
        let a = &dense[i];
        let b = &dense[j];
        calculate_r2_cached(
            &a.geno, a.het_ct, a.alt_ct, 0, &b.geno, b.het_ct, b.alt_ct, 0, N_SAMPLES,
        )
    });
    pool_scaling("K1  scalar fused", &pairs, |i, j| {
        let a = &dense[i];
        let b = &dense[j];
        r2_dense_scalar(
            &a.packed,
            (a.het_ct, a.alt_ct),
            &b.packed,
            (b.het_ct, b.alt_ct),
            N_SAMPLES,
        )
    });
    #[cfg(target_arch = "aarch64")]
    pool_scaling("K2  NEON fused", &pairs, |i, j| {
        let a = &dense[i];
        let b = &dense[j];
        r2_dense_neon(
            &a.packed,
            (a.het_ct, a.alt_ct),
            &b.packed,
            (b.het_ct, b.alt_ct),
            N_SAMPLES,
        )
    });

    println!("\n== Decision gate ==");
    println!("  Target: K1 or K2 ≥ ~2-3x K0 with bit-identical r² (validation above).");
    let ratio_k1 = ns_k0 / ns_k1;
    #[cfg(target_arch = "aarch64")]
    let ratio_k2 = ns_k0 / ns_k2;
    if ratio_k1 >= 2.0 {
        println!("  K1 (scalar fused): {:.2}x  -- PASS (>=2x).", ratio_k1);
    } else {
        println!("  K1 (scalar fused): {:.2}x  -- below threshold.", ratio_k1);
    }
    #[cfg(target_arch = "aarch64")]
    if ratio_k2 >= 2.0 {
        println!("  K2 (NEON fused):   {:.2}x  -- PASS (>=2x).", ratio_k2);
    } else {
        println!("  K2 (NEON fused):   {:.2}x  -- below threshold.", ratio_k2);
    }
    println!("  See bench output above for absolute ns/pair and scaling behaviour.");
}
