//! Flat-vs-nested decode parallelism probe on a real roar panel.
//!
//! ## Question
//!
//! The clump/prune decode path parallelizes at TWO nested rayon levels:
//!   * outer: `decode_block_range` runs `blocks.into_par_iter()`
//!   * inner: each block's `decode_batch_into_oriented` runs a per-row
//!     `into_par_iter().with_min_len(ROW_PAR_THRESHOLD=256)`
//!
//! On the real chr21 panel the block-level scaling probe plateaus at ~3x
//! (16 threads), and chr20 at ~5.9x — far from the ~10-14x a clean CPU-bound
//! decoder should hit. Two suspects: (a) too few outer tasks (chr21 = 55
//! blocks), and (b) nested rayon fan-out (outer par_iter already saturates the
//! pool, then each block spawns ~16 inner row tasks that only add scheduling
//! overhead / steal contention).
//!
//! ## What this measures
//!
//! It rebuilds the SAME work as one flat list of row-group segments (one job
//! per `(block, segment)`), then decodes that flat list two ways at each thread
//! count:
//!
//!   * `nested`  — call `process_block_from_metadata` per block (the shipping
//!     path: outer block par_iter is emulated here by a flat block par_iter,
//!     and each call still triggers the INNER row-level par_iter).
//!   * `flat`    — one single-level `par_iter` over all segments; each segment
//!     is decoded on ONE thread (no inner row par_iter contention) by wrapping
//!     the single segment in a one-segment `BlockMetadata`.
//!
//! If `flat` scales markedly better than `nested`, the nested row-level
//! `into_par_iter` is the serializer and the fix is to decode blocks/segments
//! at a single flat level (row decode serial within a segment).
//!
//! Run:
//!   cargo run --release -p empiroar-ld --example ld_decode_flat_probe -- \
//!     data/input/imputed_panel.chr21.roar 1,4,8,16

use std::hint::black_box;
use std::time::Instant;

use rayon::prelude::*;

// Global allocator A/B: build with `--features` unavailable for examples, so we
// gate on an env-independent compile switch. Default here is mimalloc so this
// probe measures the decode ceiling under a thread-caching allocator; compare
// its numbers against `ld_decode_scaling_bench` (system malloc) to isolate
// allocator contention.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use empiroar_genotype_io::genetic_entity_repo::{
    BlockMetadata, BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};

const LD_PRUNE_BLOCK_VARIANTS: usize = 4096;

fn decode_block(block: &BlockMetadata) -> (usize, u64) {
    let variants =
        ParquetGenotypeRepository::process_block_from_metadata(block).expect("decode block");
    let mut carriers: u64 = 0;
    for v in &variants {
        carriers += v.hets.cardinality() + v.encoded_homs.cardinality();
    }
    (variants.len(), carriers)
}

/// Explode every block into one single-segment `BlockMetadata` per row-group
/// segment. Decoding one of these touches exactly one row group and therefore
/// does NOT trigger the inner row-level par_iter across a large batch relative
/// to the outer level — it isolates single-level parallelism.
fn explode_to_segment_blocks(blocks: &[BlockMetadata]) -> Vec<BlockMetadata> {
    let mut out = Vec::new();
    for b in blocks {
        for seg in &b.row_groups {
            out.push(BlockMetadata {
                row_groups: vec![seg.clone()],
                block_index: b.block_index,
                total_variants: seg.variant_count,
                global_start_snp: 0,
                global_end_snp: 0,
                chromosome: b.chromosome.clone(),
            });
        }
    }
    out
}

fn run_in_pool<F: Fn() -> (usize, u64) + Sync + Send>(threads: usize, f: F) -> (f64, usize, u64) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool");
    let t = Instant::now();
    let (n, c) = pool.install(f);
    (t.elapsed().as_secs_f64(), n, c)
}

fn nested_decode(blocks: &[BlockMetadata]) -> (usize, u64) {
    blocks
        .par_iter()
        .map(decode_block)
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
}

fn flat_decode(segment_blocks: &[BlockMetadata]) -> (usize, u64) {
    segment_blocks
        .par_iter()
        .map(decode_block)
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "data/input/imputed_panel.chr21.roar".to_string());
    let thread_counts: Vec<usize> = std::env::args()
        .nth(2)
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![1, 4, 8, 16]);

    println!("Flat-vs-nested decode probe on: {path}");
    let repo = ParquetGenotypeRepository::new(&path).expect("open repo");
    let blocks = repo
        .plan_blocks(&BlockPlanRequest::new(LD_PRUNE_BLOCK_VARIANTS))
        .expect("plan blocks");
    let seg_blocks = explode_to_segment_blocks(&blocks);
    let total_segments: usize = blocks.iter().map(|b| b.row_groups.len()).sum();
    println!(
        "planned {} blocks, {} segments ({} single-segment jobs)\n",
        blocks.len(),
        total_segments,
        seg_blocks.len()
    );

    // Warm page cache once.
    let _ = nested_decode(&blocks);

    // Sequential baseline (nested path, 1 worker) for speedup reference.
    let (seq_wall, seq_variants, _) = run_in_pool(1, || nested_decode(&blocks));
    println!("baseline nested (1 thread)  wall={seq_wall:7.2}s  variants={seq_variants}\n");

    for &t in &thread_counts {
        let (nw, nn, nc) = run_in_pool(t, || nested_decode(&blocks));
        let (fw, fn_, fc) = run_in_pool(t, || flat_decode(&seg_blocks));
        assert_eq!(nn, seq_variants, "nested variant count drift at {t}");
        assert_eq!(fn_, seq_variants, "flat variant count drift at {t}");
        black_box((nc, fc));
        let nsp = seq_wall / nw;
        let fsp = seq_wall / fw;
        println!(
            "threads={t:>2}  nested wall={nw:6.2}s speedup={nsp:5.2}x ({:5.1}%)   \
             flat wall={fw:6.2}s speedup={fsp:5.2}x ({:5.1}%)   flat/nested={:.2}x",
            100.0 * nsp / t as f64,
            100.0 * fsp / t as f64,
            nw / fw,
        );
    }

    println!(
        "\nIf flat >> nested, the inner row-level par_iter (nested rayon) is throttling decode; \
         the fix is single-level flat decode. If flat ~= nested, the ceiling is block/segment \
         granularity or a shared serial cost (footer parse / allocator)."
    );
}
