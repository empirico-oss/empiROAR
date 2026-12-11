//! Time the identity pass with and without the allele projection.
//!
//! ```text
//! identity_projection_probe <dataset.roar> [block_size] [repeats]
//! ```
//!
//! Prints one line per projection: median milliseconds over `repeats` (default
//! 5) full-dataset identity passes at `block_size` (default 250_000). The
//! allele projection is what GWAS requests; `Locus` is what `variant-ops sample`
//! requests. Neither pass reads the genotype blob.

use std::env;
use std::time::Instant;

use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, IdentityColumns, ParquetGenotypeRepository,
};

fn main() {
    let mut args = env::args().skip(1);
    let dataset = args
        .next()
        .expect("usage: identity_projection_probe <dataset.roar> [block_size] [repeats]");
    let block_size = args
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(250_000);
    let repeats = args
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(5usize);

    let repo = ParquetGenotypeRepository::new(&dataset).expect("open dataset");
    let blocks = repo
        .plan_blocks(&BlockPlanRequest::new(block_size))
        .expect("plan blocks");
    let variants: usize = blocks.iter().map(|block| block.total_variants).sum();
    println!(
        "dataset={dataset} blocks={} variants={variants} block_size={block_size} repeats={repeats}",
        blocks.len()
    );

    for columns in [IdentityColumns::Locus, IdentityColumns::LocusAndAlleles] {
        let mut millis = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let started = Instant::now();
            let mut rows = 0usize;
            for block in &blocks {
                let identities = ParquetGenotypeRepository::process_block_identities_from_metadata(
                    block, columns,
                )
                .expect("identity pass");
                rows += identities.len();
            }
            assert_eq!(rows, variants, "{columns:?} dropped or duplicated rows");
            millis.push(started.elapsed().as_secs_f64() * 1_000.0);
        }
        millis.sort_by(|left, right| left.partial_cmp(right).unwrap());
        let median = millis[repeats / 2];
        println!("{columns:?}\tmedian_ms={median:.3}\tsamples_ms={millis:?}");
    }
}
