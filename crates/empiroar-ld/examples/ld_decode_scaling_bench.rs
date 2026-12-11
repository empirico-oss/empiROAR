//! Decode-scaling probe: does ROAR block decode parallelize?
//!
//! ## Why this exists
//!
//! The LD-prune setup floor (decode + QC + pack + array build) dominates
//! the parallel/approx-mis wall once the r² scan is parallelized. The
//! production source ([`empiroar`'s `ld_prune::source`]) decodes blocks on
//! a SINGLE background thread (`run_prefetch_worker`), so decode does not
//! scale with `--threads`. The hypothesis: decode is CPU-bound roaring
//! deserialization, ROAR blocks are independent, so decoding them in
//! parallel would shrink the floor.
//!
//! This probe tests that hypothesis WITHOUT touching production code: it
//! uses only the public repo API
//! ([`ParquetGenotypeRepository::process_block_from_metadata`], the same
//! primitive `source.rs::decode_and_sort_block` calls) to decode every
//! block of a chromosome, sequentially and then in parallel at several
//! thread counts, and reports wall + speedup.
//!
//! It deliberately measures DECODE ONLY (no QC, no packing, no sort) so the
//! number is the pure decode floor — the thing the production single-thread
//! prefetch worker pays serially.
//!
//! Run with:
//!   cargo run --release -p empiroar --example ld_decode_scaling_bench -- \
//!     data/input/imputed_panel.chr21.roar

use std::hint::black_box;
use std::time::Instant;

use rayon::prelude::*;

use empiroar_genotype_io::genetic_entity_repo::{
    BlockMetadata, BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};

/// Matches `ld_prune::LD_PRUNE_BLOCK_VARIANTS` so the block shape mirrors
/// the production LD-prune plan.
const LD_PRUNE_BLOCK_VARIANTS: usize = 4096;

/// Decode one block and return a cheap, non-elidable summary (variant
/// count + total carrier cardinality) so the compiler can't optimize the
/// decode away.
fn decode_one(block: &BlockMetadata) -> (usize, u64) {
    let variants =
        ParquetGenotypeRepository::process_block_from_metadata(block).expect("decode block");
    let mut carriers: u64 = 0;
    for v in &variants {
        carriers += v.hets.cardinality() + v.encoded_homs.cardinality();
    }
    (variants.len(), carriers)
}

fn summarize(label: &str, blocks: &[BlockMetadata], wall_s: f64, variants: usize) {
    let per_s = variants as f64 / wall_s;
    println!(
        "{label:<22} wall={wall_s:7.2}s  blocks={:<5} variants={variants:<9} {:.0} variants/s",
        blocks.len(),
        per_s
    );
}

fn run_sequential(blocks: &[BlockMetadata]) -> (f64, usize) {
    let t = Instant::now();
    let mut variants = 0usize;
    let mut carriers = 0u64;
    for b in blocks {
        let (n, c) = decode_one(b);
        variants += n;
        carriers += c;
    }
    black_box(carriers);
    (t.elapsed().as_secs_f64(), variants)
}

fn run_parallel(blocks: &[BlockMetadata], threads: usize) -> (f64, usize) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("build pool");
    let t = Instant::now();
    let (variants, carriers): (usize, u64) = pool.install(|| {
        blocks
            .par_iter()
            .map(|b| decode_one(b))
            .reduce(|| (0usize, 0u64), |a, b| (a.0 + b.0, a.1 + b.1))
    });
    black_box(carriers);
    (t.elapsed().as_secs_f64(), variants)
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "data/input/imputed_panel.chr21.roar".to_string());
    let thread_counts: Vec<usize> = std::env::args()
        .nth(2)
        .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_else(|| vec![2, 4, 6]);

    println!("Decode-scaling probe on: {path}");

    let repo = ParquetGenotypeRepository::new(&path).expect("open repo");
    let request = BlockPlanRequest::new(LD_PRUNE_BLOCK_VARIANTS);
    let blocks = repo.plan_blocks(&request).expect("plan blocks");
    println!(
        "Planned {} blocks (block_size={LD_PRUNE_BLOCK_VARIANTS}).\n",
        blocks.len()
    );

    // Warm the page cache + JIT once (untimed) so the timed runs compare
    // steady-state decode, not first-touch I/O.
    let _ = decode_one(&blocks[0]);

    let (seq_wall, seq_variants) = run_sequential(&blocks);
    summarize("sequential (1 thread)", &blocks, seq_wall, seq_variants);

    for &t in &thread_counts {
        let (wall, variants) = run_parallel(&blocks, t);
        assert_eq!(
            variants, seq_variants,
            "variant count mismatch at threads={t}"
        );
        let speedup = seq_wall / wall;
        println!(
            "parallel ({t} threads)   wall={wall:7.2}s  blocks={:<5} variants={variants:<9} \
             {:.0} variants/s  speedup={speedup:.2}x",
            blocks.len(),
            variants as f64 / wall,
        );
    }

    println!(
        "\nInterpretation: near-linear speedup => decode is CPU-bound and parallelizable \
         (the single-thread prefetch worker is the floor, and a parallel decoder would shrink it). \
         A flat/plateaued speedup => decode is I/O- or bandwidth-bound and parallelizing won't help."
    );
}
