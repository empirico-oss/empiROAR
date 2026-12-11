//! Kernel microbenchmark for the layout-optimization decorator.
//!
//! Generates a synthetic batch of `ETXRoaringGenotype`s at biobank-shaped
//! scale (default 50k samples × 100k variants), builds a permutation
//! representing 5 synthetic ancestries (90 / 5 / 3 / 1.5 / 0.5 percent),
//! and times the per-variant remap kernel decomposed into three buckets
//! so the deferred-optimization triggers (radix-sort pre-add, AVX gather)
//! can be evaluated directly from the JSON without re-running:
//!
//! - `iter_and_gather_ns_per_variant`: time spent inside the
//!   `for old_idx in bitmap.iter() { let new_idx = mapping[old_idx]; if not sentinel push }` loop.
//! - `add_many_ns_per_variant`: time spent inside the
//!   `bitmap.clear(); bitmap.add_many(buffer)` rebuild step.
//! - `total_ns_per_variant`: end-to-end wall time of `apply_to_genotype`.
//!
//! Also measures the downstream `and_cardinality` speedup ratio: per
//! ancestry, the per-variant `|hets ∩ S|` cost before vs after the
//! permutation is applied.
//!
//! Run via:
//!     cargo run --release --example layout_optimization_simulation -- --help
//!
//! All results are emitted as `layout_metrics.json` next to the existing
//! `metrics.json` produced by `sample_subset_simulation`. Neither the
//! plan, the PR description, nor the docs quote a multiplier — only the
//! file this script writes.

use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use croaring::Bitmap;
use empiroar_convert::optimize_layout::SamplePermutation;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::CachedSampleFilter;
use empiroar_identity::sample_utils::SampleIndex;

#[derive(Parser, Debug)]
struct Args {
    /// Sample count (N).
    #[arg(long, default_value_t = 50_000)]
    n_samples: usize,

    /// Variant count (M).
    #[arg(long, default_value_t = 100_000)]
    n_variants: usize,

    /// Mean MAF for the synthetic fixture. Distribution is a beta-like
    /// scaling: a fraction `common_frac` of variants get this MAF, the
    /// rest are drawn from a much rarer distribution.
    #[arg(long, default_value_t = 0.05)]
    maf: f64,

    /// Fraction of variants that are "common" (use `--maf`). The rest
    /// are rare singletons-ish (MAC drawn from `[1, n_samples * 0.001]`).
    #[arg(long, default_value_t = 0.05)]
    common_frac: f64,

    /// Output directory for `layout_metrics.json`.
    #[arg(
        long,
        default_value = "tests/end_to_end_tests/simulations/roar_bench/results"
    )]
    output_dir: String,

    /// Deterministic seed for the synthetic fixture.
    #[arg(long, default_value_t = 0)]
    seed: u64,
}

/// Tiny xorshift PRNG. Deterministic, no external dep.
struct Xs64(u64);
impl Xs64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn gen_u32_below(&mut self, n: u32) -> u32 {
        ((self.next() as u128 * n as u128) >> 64) as u32
    }
}

fn build_synthetic_genotypes(args: &Args) -> Vec<ETXRoaringGenotype> {
    let mut rng = Xs64(args.seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
    let n = args.n_samples as u32;
    let common_cap = (args.n_variants as f64 * args.common_frac).round() as usize;
    let common_mac = (args.maf * 2.0 * args.n_samples as f64).round() as u32;
    let rare_mac_cap = ((args.n_samples as f64) * 0.001).round().max(1.0) as u32;
    // Initial missingness budget is 0.5% of samples (`as u32` truncates it to
    // zero below 200 samples). The clamp below reduces it when
    // `het + hom + miss_count > n`, so a missing index is never also a carrier.
    let miss_budget = (args.n_samples as f64 * 0.005) as u32;

    let mut pool: Vec<u32> = (0..n).collect();
    let mut out = Vec::with_capacity(args.n_variants);
    for v in 0..args.n_variants {
        let mac = if v < common_cap {
            common_mac
        } else {
            1 + rng.gen_u32_below(rare_mac_cap.max(1))
        };
        // After the clamp, `het + 2 * hom == min(mac, 2 * (n - miss_count))`
        // and `het + hom + miss_count <= n`. Convert het-pairs to hom-alt
        // first (frees a slot, keeps ALT alleles at `mac`); drop missingness
        // only after that; clamp alleles only when `mac > 2 * n`.
        // With-replacement `Bitmap::add` was a no-op on collision.
        let mut hom = ((mac as f64 * 0.1) as u32).min(mac / 2);
        let mut het = mac - 2 * hom;
        let mut miss_count = miss_budget;
        while het + hom + miss_count > n && het >= 2 {
            het -= 2;
            hom += 1;
        }
        while het + hom + miss_count > n && miss_count > 0 {
            miss_count -= 1;
        }
        if het + hom + miss_count > n {
            // `mac > 2 * n`: even all-hom-alt needs more than `n` carriers.
            miss_count = 0;
            hom = (mac / 2).min(n);
            het = (mac - 2 * hom).min(n - hom);
        }
        let carriers = (het + hom) as usize;
        // Partial Fisher-Yates: the prefix is a sample without replacement.
        // The untouched tail is the non-carrier pool for missingness.
        for k in 0..carriers {
            let j = k + rng.gen_u32_below(n - k as u32) as usize;
            pool.swap(k, j);
        }
        let miss = miss_count as usize;
        for k in 0..miss {
            let from = carriers + k;
            let j = from + rng.gen_u32_below(n - from as u32) as usize;
            pool.swap(from, j);
        }
        // `add_many` is cheaper on monotonic input. In-place sort of the
        // chosen ranges does not change which indexes were selected, and
        // the reused pool stays a permutation of `0..n`.
        pool[..het as usize].sort_unstable();
        pool[het as usize..carriers].sort_unstable();
        pool[carriers..carriers + miss].sort_unstable();
        let mut hets = Bitmap::new();
        hets.add_many(&pool[..het as usize]);
        let mut encoded_homs = Bitmap::new();
        encoded_homs.add_many(&pool[het as usize..carriers]);
        let mut missings = Bitmap::new();
        missings.add_many(&pool[carriers..carriers + miss]);
        // The three bitmaps are disjoint by construction. This debug_assert
        // guards the generator; it is not a serialize-time check.
        debug_assert!(
            hets.and_cardinality(&encoded_homs) == 0
                && hets.and_cardinality(&missings) == 0
                && encoded_homs.and_cardinality(&missings) == 0,
            "layout simulation genotype bitmaps must be disjoint"
        );
        out.push(ETXRoaringGenotype::from_bitmaps(
            format!("chr1:{}:A:T", 100_000 + v),
            hets,
            encoded_homs,
            missings,
            empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
        ));
    }
    out
}

/// Build a permutation that lays samples out as 5 ancestry blocks:
/// 90% / 5% / 3% / 1.5% / 0.5%.
fn five_ancestry_permutation(sample_ids: &[String]) -> SamplePermutation {
    let n = sample_ids.len();
    let cuts = [
        (n * 90) / 100,
        (n * 95) / 100,
        (n * 98) / 100,
        (n * 985) / 1000,
        n,
    ];
    let mut groups = Vec::with_capacity(5);
    let mut prev = 0usize;
    for cut in cuts {
        let mut g = Vec::with_capacity(cut - prev);
        for i in prev..cut {
            g.push(sample_ids[i].clone());
        }
        groups.push(g);
        prev = cut;
    }
    let master = SampleIndex::from_borrowed(sample_ids);
    SamplePermutation::from_groups(groups, &master).expect("permutation")
}

fn time_intersection(variants: &[ETXRoaringGenotype], subset: &Bitmap) -> u128 {
    let start = Instant::now();
    let mut acc = 0u64;
    for v in variants {
        acc += v.hets.and_cardinality(subset);
        acc += v.encoded_homs.and_cardinality(subset);
        acc += v.missings.and_cardinality(subset);
    }
    std::hint::black_box(acc);
    start.elapsed().as_nanos()
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    println!(
        "[layout-bench] n_samples={} n_variants={} maf={} common_frac={} seed={}",
        args.n_samples, args.n_variants, args.maf, args.common_frac, args.seed
    );

    let sample_ids: Vec<String> = (0..args.n_samples).map(|i| format!("s{i}")).collect();
    let master = SampleIndex::from_borrowed(&sample_ids);
    let permutation = five_ancestry_permutation(&sample_ids);
    let filter = CachedSampleFilter::new(permutation.ordered_ids(), &master);

    println!("[layout-bench] generating {} variants...", args.n_variants);
    let variants = build_synthetic_genotypes(&args);
    // Clone before remap so we have a "before" set for the
    // and_cardinality timing comparison below.
    let mut remapped = variants.clone();

    // -- Remap kernel timing (3 buckets, in-place using the production
    // CachedSampleFilter API). We time the entire `apply_to_genotype`
    // here for `total_ns`; the bucket breakdown re-runs the inner loop
    // separately to attribute time to gather vs add_many.
    println!("[layout-bench] timing remap (production apply_to_genotype)...");
    let start = Instant::now();
    for v in remapped.iter_mut() {
        filter.apply_to_genotype(v);
    }
    let total_ns_apply = start.elapsed().as_nanos();
    let total_ns_per_variant = total_ns_apply as f64 / args.n_variants as f64;

    println!("[layout-bench] timing bucket breakdown (recomputed on fresh batch)...");
    let mut fresh = variants.clone();
    // Build a mirror of the production mapping table (same encoding, same
    // contents) so the bucket loop times what CachedSampleFilter does
    // internally without piercing the production struct's encapsulation.
    let mirror_mapping = build_mirror_mapping(&master, permutation.ordered_ids());
    let (gather_ns, add_many_ns) = time_buckets_inline(&mut fresh, &mirror_mapping);
    let gather_ns_per_variant = gather_ns as f64 / args.n_variants as f64;
    let add_many_ns_per_variant = add_many_ns as f64 / args.n_variants as f64;

    // -- Downstream and_cardinality timing per ancestry, before vs after
    // applying the permutation. The "before" measurement uses a randomly
    // distributed subset bitmap (sampled from the FAM-order space); the
    // "after" measurement uses a contiguous subset bitmap matching the
    // first block of the permutation. This is the closest analog to the
    // contract the layout optimizer targets.
    println!("[layout-bench] timing downstream and_cardinality...");
    let ancestry_fracs = [0.90, 0.05, 0.03, 0.015, 0.005];
    let mut downstream = Vec::with_capacity(ancestry_fracs.len());

    let mut cursor = 0usize;
    for (i, frac) in ancestry_fracs.iter().enumerate() {
        let size = (args.n_samples as f64 * frac).round() as usize;
        // Random scatter (pre-optimization): sample `size` indices via
        // Fisher-Yates partial shuffle. Deterministic and O(size); avoids
        // the O(N log N) tail of `while card < size { add(rand) }` which
        // explodes as `frac → 1`.
        let mut rng = Xs64(args.seed.wrapping_add((i as u64) * 0x100));
        let mut pool: Vec<u32> = (0..args.n_samples as u32).collect();
        let pick = size.min(pool.len());
        for k in 0..pick {
            let j = k + (rng.gen_u32_below((pool.len() - k) as u32) as usize);
            pool.swap(k, j);
        }
        let mut scatter = Bitmap::new();
        scatter.add_many(&pool[..pick]);
        // Contiguous block (post-optimization): indices [cursor, cursor+size).
        let mut contiguous = Bitmap::new();
        for j in cursor..(cursor + size).min(args.n_samples) {
            contiguous.add(j as u32);
        }
        cursor += size;

        let scatter_ns = time_intersection(&variants, &scatter);
        let contig_ns = time_intersection(&remapped, &contiguous);
        let speedup = if contig_ns > 0 {
            scatter_ns as f64 / contig_ns as f64
        } else {
            f64::NAN
        };
        println!(
            "  ancestry_{i} ({:.1}%): scatter {} ns, contig {} ns, speedup {:.2}x",
            frac * 100.0,
            scatter_ns,
            contig_ns,
            speedup
        );
        downstream.push((frac, size, scatter_ns, contig_ns, speedup));
    }

    fs::create_dir_all(&args.output_dir)?;
    let out_path = PathBuf::from(&args.output_dir).join("layout_metrics.json");
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"n_samples\": {},\n", args.n_samples));
    json.push_str(&format!("  \"n_variants\": {},\n", args.n_variants));
    json.push_str(&format!("  \"maf\": {},\n", args.maf));
    json.push_str(&format!("  \"common_frac\": {},\n", args.common_frac));
    json.push_str("  \"remap_kernel\": {\n");
    json.push_str(&format!(
        "    \"iter_and_gather_ns_per_variant\": {:.3},\n",
        gather_ns_per_variant
    ));
    json.push_str(&format!(
        "    \"add_many_ns_per_variant\": {:.3},\n",
        add_many_ns_per_variant
    ));
    json.push_str(&format!(
        "    \"total_ns_per_variant\": {:.3}\n",
        total_ns_per_variant
    ));
    json.push_str("  },\n");
    json.push_str("  \"downstream_and_cardinality\": [\n");
    for (i, (frac, size, scatter_ns, contig_ns, speedup)) in downstream.iter().enumerate() {
        json.push_str(&format!(
            "    {{ \"ancestry_index\": {i}, \"frac\": {frac}, \"size\": {size}, \"scatter_ns\": {scatter_ns}, \"contiguous_ns\": {contig_ns}, \"speedup\": {speedup:.4} }}"
        ));
        if i + 1 < downstream.len() {
            json.push_str(",\n");
        } else {
            json.push('\n');
        }
    }
    json.push_str("  ]\n");
    json.push_str("}\n");
    fs::write(&out_path, json)?;
    println!("[layout-bench] wrote {}", out_path.display());

    println!("[layout-bench] remap kernel buckets (ns/variant):");
    println!("  iter_and_gather: {:.2}", gather_ns_per_variant);
    println!("  add_many       : {:.2}", add_many_ns_per_variant);
    println!("  total          : {:.2}", total_ns_per_variant);

    let gather_share = gather_ns_per_variant / total_ns_per_variant;
    let add_many_share = add_many_ns_per_variant / total_ns_per_variant;
    println!(
        "  shares: iter_and_gather={:.0}%  add_many={:.0}%",
        gather_share * 100.0,
        add_many_share * 100.0
    );
    if add_many_share > 0.10 {
        println!("  TRIGGER candidate: add_many > 10% — radix pre-sort follow-up may pay off");
    }
    if gather_share > 0.40 {
        println!("  TRIGGER candidate: iter_and_gather > 40% — SIMD gather follow-up may pay off");
    }

    Ok(())
}

/// Inline bucket timing using a parallel `Vec<u32>` mapping that mirrors
/// `CachedSampleFilter`'s production encoding. Lets us attribute remap
/// time to the iter+gather loop vs the add_many rebuild without piercing
/// the production struct's encapsulation (which would force a benchmark-
/// only public accessor).
fn time_buckets_inline(variants: &mut [ETXRoaringGenotype], mapping: &[u32]) -> (u128, u128) {
    let mut iter_gather_ns: u128 = 0;
    let mut add_many_ns: u128 = 0;
    let mut buf: Vec<u32> = Vec::with_capacity(10_000);

    for variant in variants.iter_mut() {
        for bitmap in [
            &mut variant.hets,
            &mut variant.encoded_homs,
            &mut variant.missings,
        ] {
            if bitmap.cardinality() == 0 {
                continue;
            }
            buf.clear();
            let start_gather = Instant::now();
            for old_idx in bitmap.iter() {
                let new_idx = mapping[old_idx as usize];
                if new_idx != CachedSampleFilter::DROPPED {
                    buf.push(new_idx);
                }
            }
            iter_gather_ns += start_gather.elapsed().as_nanos();

            let start_add = Instant::now();
            bitmap.clear();
            if !buf.is_empty() {
                bitmap.add_many(&buf);
            }
            add_many_ns += start_add.elapsed().as_nanos();
        }
    }
    (iter_gather_ns, add_many_ns)
}

#[cfg(test)]
mod disjoint_bitmap_tests {
    use super::{build_synthetic_genotypes, Args};
    use croaring::Bitmap;

    fn assert_disjoint(hets: &Bitmap, encoded_homs: &Bitmap, missings: &Bitmap, label: &str) {
        assert_eq!(
            hets.and_cardinality(encoded_homs),
            0,
            "{label}: het ∩ hom-alt"
        );
        assert_eq!(hets.and_cardinality(missings), 0, "{label}: het ∩ missing");
        assert_eq!(
            encoded_homs.and_cardinality(missings),
            0,
            "{label}: hom-alt ∩ missing"
        );
    }

    /// Independent draws of het, hom-alt, and missing indexes put one sample
    /// in more than one bitmap. The generator must not: the remap kernel and
    /// `and_cardinality` treat the three classes as exclusive.
    #[test]
    fn synthetic_genotypes_bitmaps_are_disjoint_and_classes_are_populated() {
        const N: usize = 2_000;
        let variants = build_synthetic_genotypes(&Args {
            n_samples: N,
            n_variants: 200,
            maf: 0.2,
            common_frac: 0.5,
            output_dir: String::new(),
            seed: 1,
        });
        assert_eq!(variants.len(), 200);
        let mut saw_het = false;
        let mut saw_hom = false;
        let mut saw_missing = false;
        for (variant, genotype) in variants.iter().enumerate() {
            assert_disjoint(
                &genotype.hets,
                &genotype.encoded_homs,
                &genotype.missings,
                &format!("variant {variant}"),
            );
            let carriers = genotype.hets.cardinality() + genotype.encoded_homs.cardinality();
            assert!(
                carriers + genotype.missings.cardinality() <= N as u64,
                "variant {variant}: carriers + missing exceeds n_samples"
            );
            if variant < 100 {
                // common_mac = round(0.2 * 2 * 2000) = 800; miss_budget = 10.
                // hom = min(80, 400) = 80, het = 640, slots = 730 <= 2000.
                assert_eq!(genotype.hets.cardinality(), 640, "variant {variant}");
                assert_eq!(genotype.encoded_homs.cardinality(), 80, "variant {variant}");
                assert_eq!(genotype.missings.cardinality(), 10, "variant {variant}");
                let alt_alleles =
                    genotype.hets.cardinality() + 2 * genotype.encoded_homs.cardinality();
                assert_eq!(alt_alleles, 800, "variant {variant}");
            }
            saw_het |= !genotype.hets.is_empty();
            saw_hom |= !genotype.encoded_homs.is_empty();
            saw_missing |= !genotype.missings.is_empty();
        }
        assert!(saw_het, "het class never placed");
        assert!(saw_hom, "hom-alt class never placed");
        assert!(saw_missing, "missing class never placed");
    }

    /// Slot overflow is absorbed by converting het-pairs into hom-alt so the
    /// allele target and the missing budget both survive.
    #[test]
    fn synthetic_genotypes_keep_allele_target_by_converting_het_pairs_to_hom_alt() {
        const N: usize = 2_000;
        let variants = build_synthetic_genotypes(&Args {
            n_samples: N,
            n_variants: 3,
            maf: 0.556,
            common_frac: 1.0,
            output_dir: String::new(),
            seed: 3,
        });
        assert_eq!(variants.len(), 3);
        for (variant, genotype) in variants.iter().enumerate() {
            assert_disjoint(
                &genotype.hets,
                &genotype.encoded_homs,
                &genotype.missings,
                &format!("variant {variant}"),
            );
            // common_mac = round(0.556 * 4000) = 2224. Initial hom=222,
            // het=1780, miss=10, slots=2012. Twelve het-pair conversions
            // yield het=1756, hom=234, miss=10, ALT=2224.
            assert_eq!(genotype.hets.cardinality(), 1756, "variant {variant}");
            assert_eq!(
                genotype.encoded_homs.cardinality(),
                234,
                "variant {variant}"
            );
            assert_eq!(genotype.missings.cardinality(), 10, "variant {variant}");
            let alt_alleles = genotype.hets.cardinality() + 2 * genotype.encoded_homs.cardinality();
            assert_eq!(alt_alleles, 2224, "variant {variant}");
            let placed = genotype.hets.cardinality()
                + genotype.encoded_homs.cardinality()
                + genotype.missings.cardinality();
            assert!(placed <= N as u64, "variant {variant}: placed {placed}");
        }
    }

    /// Carrier slots that exceed `n` with a zero missing budget are absorbed
    /// into hom-alt. This is not an allele-target drop.
    #[test]
    fn synthetic_genotypes_absorb_carrier_slot_overflow_into_hom_alt() {
        const N: usize = 20;
        let variants = build_synthetic_genotypes(&Args {
            n_samples: N,
            n_variants: 5,
            maf: 0.9,
            common_frac: 1.0,
            output_dir: String::new(),
            seed: 7,
        });
        assert_eq!(variants.len(), 5);
        for (variant, genotype) in variants.iter().enumerate() {
            assert_disjoint(
                &genotype.hets,
                &genotype.encoded_homs,
                &genotype.missings,
                &format!("variant {variant}"),
            );
            // common_mac = round(0.9 * 40) = 36. miss_budget = 0.
            // Initial hom=3, het=30, slots=33. Conversion stops when slots
            // fit, after 13 het-pairs: het=4, hom=16, ALT=36. Continuing to
            // het=0 would free slots that are no longer overflowing.
            assert_eq!(genotype.hets.cardinality(), 4, "variant {variant}");
            assert_eq!(genotype.encoded_homs.cardinality(), 16, "variant {variant}");
            assert_eq!(genotype.missings.cardinality(), 0, "variant {variant}");
            let alt_alleles = genotype.hets.cardinality() + 2 * genotype.encoded_homs.cardinality();
            assert_eq!(alt_alleles, 36, "variant {variant}");
        }
    }

    /// `mac` 12 cannot fit in 4 diploid samples, so the generator stops at 8.
    #[test]
    fn synthetic_genotypes_clamp_alleles_at_the_diploid_cap() {
        const N: usize = 4;
        let variants = build_synthetic_genotypes(&Args {
            n_samples: N,
            n_variants: 2,
            maf: 1.5,
            common_frac: 1.0,
            output_dir: String::new(),
            seed: 1,
        });
        assert_eq!(variants.len(), 2);
        for (variant, genotype) in variants.iter().enumerate() {
            assert_disjoint(
                &genotype.hets,
                &genotype.encoded_homs,
                &genotype.missings,
                &format!("variant {variant}"),
            );
            let placed = genotype.hets.cardinality()
                + genotype.encoded_homs.cardinality()
                + genotype.missings.cardinality();
            assert!(
                placed <= N as u64,
                "variant {variant}: placed {placed} indexes into {N} samples"
            );
            let alt_alleles = genotype.hets.cardinality() + 2 * genotype.encoded_homs.cardinality();
            assert_eq!(alt_alleles, 8, "variant {variant}");
        }
    }

    /// A truncated missing budget is zero missingness, not an overflow.
    #[test]
    fn synthetic_genotypes_leave_missingness_at_zero_when_the_budget_truncates() {
        let variants = build_synthetic_genotypes(&Args {
            n_samples: 100,
            n_variants: 2,
            maf: 0.05,
            common_frac: 1.0,
            output_dir: String::new(),
            seed: 1,
        });
        assert_eq!(variants.len(), 2);
        for (variant, genotype) in variants.iter().enumerate() {
            assert_disjoint(
                &genotype.hets,
                &genotype.encoded_homs,
                &genotype.missings,
                &format!("variant {variant}"),
            );
            assert_eq!(genotype.missings.cardinality(), 0, "variant {variant}");
            let alt_alleles = genotype.hets.cardinality() + 2 * genotype.encoded_homs.cardinality();
            assert_eq!(alt_alleles, 10, "variant {variant}");
        }
    }
}

/// Build a `Vec<u32>` mapping that mirrors `CachedSampleFilter::new`
/// internally for the same `(ordered_ids, master_index)` inputs.
fn build_mirror_mapping(master_index: &SampleIndex, ordered_ids: &[String]) -> Vec<u32> {
    let mut out = vec![CachedSampleFilter::DROPPED; master_index.len()];
    for (new_idx, id) in ordered_ids.iter().enumerate() {
        if let Some(old_idx) = master_index.get_index(id) {
            out[old_idx as usize] = new_idx as u32;
        }
    }
    out
}
