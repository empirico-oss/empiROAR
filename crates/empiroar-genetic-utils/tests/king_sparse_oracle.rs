//! Bit-identity oracle: hybrid (default) KING counts vs `force_dense`.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::king_counts::KingCounts;
use empiroar_genetic_utils::{run_king, KingConfig, KingResult};
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        self.0
    }

    fn next_usize(&mut self, n: usize) -> usize {
        (self.next() as usize) % n.max(1)
    }
}

fn roar_from_genotypes(
    dir: &std::path::Path,
    name: &str,
    n_samples: usize,
    genotypes: Vec<ETXRoaringGenotype>,
) -> String {
    let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("S{i:04}")).collect();
    let roar_dir = dir.join(name);
    let path = roar_dir.to_str().expect("roar path").to_string();
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(&path)
        .description("king sparse oracle fixture")
        .rows_per_batch(8)
        .batches_per_file(1)
        .build()
        .expect("build dataset");
    path
}

/// 90% of variants have 1–4 non-ref carriers; the rest are implicit hom-ref.
fn rare_heavy(n_samples: usize, n_variants: usize) -> Vec<ETXRoaringGenotype> {
    let mut rng = Lcg(0x4b1d_5ea1);
    (0..n_variants)
        .map(|v| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 1000 + v as u32));
            if v % 10 == 0 {
                for s in 0..n_samples {
                    match (s * 3 + v * 7) % 5 {
                        0 | 1 => {}
                        2 | 3 => {
                            g.hets.add(s as u32);
                        }
                        _ => {
                            g.encoded_homs.add(s as u32);
                        }
                    }
                }
            } else {
                let k = 1 + rng.next_usize(4);
                let mut used = vec![false; n_samples];
                let mut placed = 0usize;
                while placed < k {
                    let s = rng.next_usize(n_samples);
                    if used[s] {
                        continue;
                    }
                    used[s] = true;
                    placed += 1;
                    if rng.next_usize(2) == 0 {
                        g.hets.add(s as u32);
                    } else {
                        g.encoded_homs.add(s as u32);
                    }
                    if s == 0 {
                        if g.hets.contains(0) {
                            g.hets.add(1);
                        } else {
                            g.encoded_homs.add(1);
                        }
                    } else if s == 1 {
                        if g.hets.contains(1) {
                            g.hets.add(0);
                        } else {
                            g.encoded_homs.add(0);
                        }
                    }
                }
            }
            g
        })
        .collect()
}

/// Majority-missing variants with 1–4 jointly-called samples, plus a dense mix.
fn mixed_missing_common(n_samples: usize, n_variants: usize) -> Vec<ETXRoaringGenotype> {
    let mut rng = Lcg(0x51e5);
    (0..n_variants)
        .map(|v| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 2000 + v as u32));
            if v % 5 == 0 {
                for s in 0..n_samples {
                    match (s + v) % 4 {
                        0 => g.hets.add(s as u32),
                        1 => g.encoded_homs.add(s as u32),
                        2 => g.missings.add(s as u32),
                        _ => {}
                    }
                }
            } else {
                let k = 1 + rng.next_usize(4);
                let mut called = vec![false; n_samples];
                let mut placed = 0usize;
                while placed < k {
                    let s = rng.next_usize(n_samples);
                    if called[s] {
                        continue;
                    }
                    called[s] = true;
                    placed += 1;
                    match rng.next_usize(3) {
                        0 => g.hets.add(s as u32),
                        1 => g.encoded_homs.add(s as u32),
                        _ => {}
                    }
                }
                for (s, is_called) in called.iter().enumerate() {
                    if !is_called {
                        g.missings.add(s as u32);
                    }
                }
            }
            g
        })
        .collect()
}

/// `rare_fraction = 0`: every variant is a dense mix of classes.
fn all_dense(n_samples: usize, n_variants: usize) -> Vec<ETXRoaringGenotype> {
    (0..n_variants)
        .map(|v| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 3000 + v as u32));
            for s in 0..n_samples {
                match (s * 3 + v * 7) % 5 {
                    0 | 1 => {}
                    2 | 3 => {
                        g.hets.add(s as u32);
                    }
                    _ => {
                        g.encoded_homs.add(s as u32);
                    }
                }
            }
            g
        })
        .collect()
}

fn tiny_n4() -> Vec<ETXRoaringGenotype> {
    let mut variants = Vec::new();
    variants.push(ETXRoaringGenotype::new("chr1:4000:A:G".to_string()));
    let mut het = ETXRoaringGenotype::new("chr1:4001:A:G".to_string());
    het.hets.add(2);
    variants.push(het);
    let mut miss = ETXRoaringGenotype::new("chr1:4002:A:G".to_string());
    for s in 0..3u32 {
        miss.missings.add(s);
    }
    miss.hets.add(3);
    variants.push(miss);
    let mut opp = ETXRoaringGenotype::new("chr1:4003:A:G".to_string());
    opp.encoded_homs.add(0);
    variants.push(opp);
    let mut dense = ETXRoaringGenotype::new("chr1:4004:A:G".to_string());
    dense.hets.add(0);
    dense.hets.add(1);
    dense.encoded_homs.add(2);
    dense.missings.add(3);
    variants.push(dense);
    let mut both_het = ETXRoaringGenotype::new("chr1:4005:A:G".to_string());
    both_het.hets.add(0);
    both_het.hets.add(1);
    variants.push(both_het);
    variants
}

fn run_king_on(
    dataset: &str,
    out: &std::path::Path,
    force_dense: bool,
    block_size: usize,
) -> KingResult {
    let mut config = KingConfig::with_required_paths(dataset, out.to_str().unwrap().to_string());
    config.set_force_dense(force_dense);
    config.block_size = block_size;
    config.report_counts = true;
    config.retain_rows = true;
    config.num_threads = Some(1);
    run_king(config, None).expect("run king")
}

fn assert_counts_eq(pair: (usize, usize), dense: KingCounts, hybrid: KingCounts) {
    assert_eq!(dense.ibs0, hybrid.ibs0, "ibs0 pair {pair:?}");
    assert_eq!(dense.hethet, hybrid.hethet, "hethet pair {pair:?}");
    assert_eq!(dense.het1_hom2, hybrid.het1_hom2, "het1_hom2 pair {pair:?}");
    assert_eq!(dense.het2_hom1, hybrid.het2_hom1, "het2_hom1 pair {pair:?}");
    assert_eq!(dense.homhom, hybrid.homhom, "homhom pair {pair:?}");
    assert_eq!(
        dense.kinship().to_bits(),
        hybrid.kinship().to_bits(),
        "kinship bits pair {pair:?}"
    );
}

fn assert_hybrid_matches_dense(dense: &KingResult, hybrid: &KingResult) {
    assert_eq!(dense.sample_ids, hybrid.sample_ids);
    assert_eq!(dense.n_variants_used, hybrid.n_variants_used);
    assert_eq!(dense.rows.len(), hybrid.rows.len(), "pair set size");
    for (d, h) in dense.rows.iter().zip(&hybrid.rows) {
        assert_eq!((d.i, d.j), (h.i, h.j), "pair set order");
        assert_counts_eq((d.i, d.j), d.counts, h.counts);
    }
}

fn compare_fixture(
    tmp: &std::path::Path,
    name: &str,
    n_samples: usize,
    genotypes: Vec<ETXRoaringGenotype>,
    block_size: usize,
) {
    let dataset = roar_from_genotypes(tmp, &format!("{name}.roar"), n_samples, genotypes);
    let dense = run_king_on(
        &dataset,
        &tmp.join(format!("{name}_dense")),
        true,
        block_size,
    );
    let hybrid = run_king_on(
        &dataset,
        &tmp.join(format!("{name}_hybrid")),
        false,
        block_size,
    );
    assert_hybrid_matches_dense(&dense, &hybrid);
}

#[test]
fn rare_heavy_hybrid_matches_force_dense() {
    let tmp = tempfile::tempdir().expect("tempdir");
    compare_fixture(tmp.path(), "rare_heavy", 100, rare_heavy(100, 40), 16);
}

#[test]
fn mixed_missing_common_hybrid_matches_force_dense() {
    let tmp = tempfile::tempdir().expect("tempdir");
    compare_fixture(
        tmp.path(),
        "missing_common",
        80,
        mixed_missing_common(80, 30),
        10,
    );
}

#[test]
fn all_dense_hybrid_matches_force_dense() {
    let tmp = tempfile::tempdir().expect("tempdir");
    compare_fixture(tmp.path(), "all_dense", 16, all_dense(16, 24), 8);
}

#[test]
fn tiny_n4_hybrid_matches_force_dense() {
    let tmp = tempfile::tempdir().expect("tempdir");
    compare_fixture(tmp.path(), "tiny", 4, tiny_n4(), 8);
}

#[test]
fn multi_block_hybrid_matches_force_dense() {
    let tmp = tempfile::tempdir().expect("tempdir");
    compare_fixture(tmp.path(), "multiblock", 24, rare_heavy(24, 9), 3);
}
