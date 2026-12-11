//! `GenotypeBatchSource` impl backed by an existing `.roar` dataset.
//!
//! Reuses the production read path (`ParquetGenotypeRepository::plan_blocks`
//! and `process_block_genotype_batch`) to stream variants on demand from each
//! chromosome's parquet files.
//!
//! `next_batch` is stateless random access: any `[start, start+count)` window
//! is served by decoding only the blocks that overlap it, with no shared
//! mutable cursor. This lets many rayon workers read different (possibly
//! out-of-order) windows of the *same* chromosome concurrently — the property
//! the convert writer relies on to parallelize within a single chromosome.

use std::collections::HashMap;
use std::io;

use empiroar_core::hard_call_rule::HardCallRule;

use crate::genetic_entity_repo::{
    BlockMetadata, BlockPlanRequest, GenericResult, GenotypeRepository, ParquetGenotypeRepository,
};
use crate::parquet_utils::genotype_source::{GenotypeBatch, GenotypeBatchSource};

/// One chromosome's decode plan: its blocks in ascending genomic order paired
/// with the chromosome-local variant offset at which each block begins.
///
/// Offsets are chromosome-local (not the dataset-global `global_start_snp`
/// carried on `BlockMetadata`) because `next_batch(chrom, start, count)` indexes
/// within a single chromosome.
struct ChromBlocks {
    blocks: Vec<BlockMetadata>,
    /// `block_starts[i]` is the local index of the first variant in `blocks[i]`;
    /// `block_starts[blocks.len()]` is the chromosome's total variant count.
    block_starts: Vec<usize>,
}

impl ChromBlocks {
    fn new(blocks: Vec<BlockMetadata>) -> Self {
        let mut block_starts = Vec::with_capacity(blocks.len() + 1);
        let mut acc = 0usize;
        for block in &blocks {
            block_starts.push(acc);
            acc += block.total_variants;
        }
        block_starts.push(acc);
        Self {
            blocks,
            block_starts,
        }
    }

    fn total_variants(&self) -> usize {
        *self.block_starts.last().unwrap_or(&0)
    }
}

/// Genotype source backed by an existing `.roar` dataset.
pub struct RoarGenotypeSource {
    repo: ParquetGenotypeRepository,
    blocks_by_chrom: HashMap<String, ChromBlocks>,
    chromosomes: Vec<String>,
    sample_ids: Vec<String>,
}

impl RoarGenotypeSource {
    /// Open the roar dataset at `input_path` (local path or remote
    /// `scheme://bucket/prefix`).
    ///
    /// A local dataset needs no setup; a remote dataset consumes the
    /// policy a composition root accepted through
    /// [`empiroar_storage::configure_storage_policy`], so an unconfigured
    /// process fails with the named missing-policy error before any store
    /// or client is constructed.
    pub fn new(input_path: &str, block_size: usize) -> GenericResult<Self> {
        Self::open(input_path, block_size)
    }

    /// The open core: the repository open and block planning consume the
    /// accepted policy on remote paths (a local path never touches the
    /// storage owner).
    fn open(input_path: &str, block_size: usize) -> GenericResult<Self> {
        let repo = ParquetGenotypeRepository::new(input_path)?;
        let sample_ids = repo.metadata.sample_ids.clone();

        let request = BlockPlanRequest::new(block_size.max(1));
        let all_blocks = repo.plan_blocks(&request)?;

        // `plan_blocks` returns blocks sorted by (chrom, min_position), so each
        // chromosome's blocks arrive in ascending genomic order; preserve that
        // when grouping so chromosome-local offsets are monotonic.
        let mut grouped: HashMap<String, Vec<BlockMetadata>> = HashMap::new();
        for block in all_blocks {
            grouped
                .entry(block.chromosome.clone())
                .or_default()
                .push(block);
        }

        let blocks_by_chrom: HashMap<String, ChromBlocks> = grouped
            .into_iter()
            .map(|(chrom, blocks)| (chrom, ChromBlocks::new(blocks)))
            .collect();

        let mut chromosomes: Vec<String> = blocks_by_chrom.keys().cloned().collect();
        chromosomes.sort_by_key(|c| empiroar_core::chromosome::sort_key(c));

        Ok(Self {
            repo,
            blocks_by_chrom,
            chromosomes,
            sample_ids,
        })
    }

    pub fn repository(&self) -> &ParquetGenotypeRepository {
        &self.repo
    }
}

impl GenotypeBatchSource for RoarGenotypeSource {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        if count == 0 {
            return Ok(GenotypeBatch::default());
        }
        let Some(chrom_blocks) = self.blocks_by_chrom.get(chrom) else {
            return Ok(GenotypeBatch::default());
        };

        let total = chrom_blocks.total_variants();
        if start >= total {
            return Ok(GenotypeBatch::default());
        }
        let end = (start + count).min(total);

        // Decode exactly the blocks whose local variant range overlaps
        // `[start, end)`. `block_starts` is monotonic, so the overlapping
        // blocks form a contiguous run; a window unaligned to block
        // boundaries decodes at most one extra adjacent block on each side.
        // The convert writer calls with file-aligned windows, so this is
        // bounded. No shared cursor: every call is independent, which is what
        // makes concurrent out-of-order reads of one chromosome safe.
        let mut rows = Vec::with_capacity(end - start);
        for (idx, block) in chrom_blocks.blocks.iter().enumerate() {
            let block_start = chrom_blocks.block_starts[idx];
            let block_end = chrom_blocks.block_starts[idx + 1];
            if block_end <= start {
                continue;
            }
            if block_start >= end {
                break;
            }
            // Not an empty batch: the writer would commit that as the end of the
            // chromosome and silently truncate the dataset.
            let mut batch = ParquetGenotypeRepository::process_block_genotype_batch(block)
                .map_err(|e| {
                    io::Error::other(format!(
                        "RoarGenotypeSource decode error on {chrom} block starting at local \
                         variant {block_start}: {e}"
                    ))
                })?;
            // Move the block's rows in the intersection with the request out of
            // the freshly-decoded (owned) batch rather than cloning them — the
            // batch is dropped at the end of this iteration, so cloning each
            // `OrientedVariantRow` (bitmaps + metadata) would be pure waste. With
            // block-aligned windows (the convert writer's case) this takes the
            // whole block.
            let take_start = start.saturating_sub(block_start);
            let take_end = (end - block_start).min(batch.rows.len());
            if take_start < take_end {
                rows.extend(batch.rows.drain(take_start..take_end));
            }
        }

        Ok(GenotypeBatch::new(rows))
    }

    fn get_chromosomes(&self) -> Vec<String> {
        self.chromosomes.clone()
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        self.blocks_by_chrom
            .get(chrom)
            .map_or(0, ChromBlocks::total_variants)
    }

    fn get_sample_ids(&self) -> Vec<String> {
        self.sample_ids.clone()
    }

    fn hard_calls(&self) -> Option<HardCallRule> {
        self.repo.metadata.hard_calls
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::genotype_parquet_write::GenotypeShardWriteOptions;
    use crate::parquet_utils::variant_info::RoarVariantInfo;
    use crate::parquet_utils::{
        make_genotypes_schema, write_all_partitions, ParquetSerializingSource,
        SimulatedGenotypeSource,
    };
    use tempfile::TempDir;

    #[test]
    fn roar_genotype_source_round_trips_a_simulated_dataset() {
        let tmp = TempDir::new().expect("temp dir");
        let path = tmp.path().to_str().expect("utf8 path").to_string();

        let source = ParquetSerializingSource::new(SimulatedGenotypeSource);
        let schema = make_genotypes_schema();
        let write_options = GenotypeShardWriteOptions {
            rows_per_batch: 5,
            batches_per_file: 2,
            ..Default::default()
        };
        write_all_partitions(
            &path,
            schema,
            &source,
            &write_options,
            1,
            "round-trip fixture",
            crate::parquet_utils::DatasetCodingMetadata::TIER_C,
        )
        .expect("write fixture");

        let roar = RoarGenotypeSource::new(&path, 5).expect("open roar");
        assert_eq!(
            roar.get_sample_ids(),
            SimulatedGenotypeSource.get_sample_ids(),
            "RoarGenotypeSource must surface the input dataset's sample order verbatim"
        );

        let chroms = roar.get_chromosomes();
        assert!(!chroms.is_empty(), "expected at least one chromosome");

        for chrom in &chroms {
            let total = roar.get_variants_per_chrom(chrom);
            assert!(total > 0, "chromosome {chrom} should have variants");

            let mut emitted = 0usize;
            while emitted < total {
                let want = (total - emitted).min(3);
                let batch = roar.next_batch(chrom, emitted, want).unwrap();
                assert!(!batch.is_empty(), "expected non-empty batch for {chrom}");
                for row in &batch.rows {
                    let md = row.metadata();
                    assert_eq!(md.chrom, *chrom);
                    assert_eq!(md.ref_allele, "A");
                    assert_eq!(md.alt_allele, "T");
                    assert!(row.orientation().encoded_allele_is_alt);
                    assert_eq!(md.info, RoarVariantInfo::empty());
                }
                emitted += batch.len();
            }
            assert_eq!(emitted, total, "chromosome {chrom} variant count drift");
        }
    }

    use crate::parquet_utils::genotype_source::VariantMetadata;
    use crate::parquet_utils::OrientedVariantRow;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::VariantOrientation;

    /// Deterministic multi-chromosome source with a caller-chosen variant
    /// count per chromosome, so fixtures span many read blocks. Variant `i`
    /// on `chrom` has pos `1000 + i` and a fixed carrier pattern.
    struct CountedSource {
        counts: Vec<(String, usize)>,
    }

    impl GenotypeBatchSource for CountedSource {
        fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
            let Some((_, total)) = self.counts.iter().find(|(c, _)| c == chrom) else {
                return Ok(GenotypeBatch::default());
            };
            let end = (start + count).min(*total);
            if start >= end {
                return Ok(GenotypeBatch::default());
            }
            let rows = (start..end)
                .map(|i| {
                    let pos = 1000 + i as u32;
                    let id = format!("{chrom}:{pos}:A:T");
                    OrientedVariantRow::new(
                        VariantMetadata {
                            chrom: chrom.to_string(),
                            pos,
                            id: id.clone(),
                            ref_allele: "A".to_string(),
                            alt_allele: "T".to_string(),
                            info: RoarVariantInfo::empty(),
                        },
                        VariantOrientation::PROVISIONAL_PLINK,
                        ETXRoaringGenotype::from_bitmaps(
                            id,
                            [((i % 5) as u32)].into_iter().collect(),
                            croaring::Bitmap::new(),
                            croaring::Bitmap::new(),
                            VariantOrientation::PROVISIONAL_PLINK,
                        ),
                    )
                })
                .collect();
            Ok(GenotypeBatch::new(rows))
        }

        fn get_chromosomes(&self) -> Vec<String> {
            self.counts.iter().map(|(c, _)| c.clone()).collect()
        }

        fn get_variants_per_chrom(&self, chrom: &str) -> usize {
            self.counts
                .iter()
                .find(|(c, _)| c == chrom)
                .map_or(0, |(_, n)| *n)
        }

        fn get_sample_ids(&self) -> Vec<String> {
            (0..10).map(|i| format!("s{i}")).collect()
        }
    }

    /// Write a roar fixture with `counts` variants per chromosome and open a
    /// `RoarGenotypeSource` over it with the given reader `block_size`.
    fn fixture(counts: Vec<(&str, usize)>, block_size: usize) -> (TempDir, RoarGenotypeSource) {
        let tmp = TempDir::new().expect("temp dir");
        let path = tmp.path().to_str().expect("utf8 path").to_string();
        let source = ParquetSerializingSource::new(CountedSource {
            counts: counts
                .into_iter()
                .map(|(c, n)| (c.to_string(), n))
                .collect(),
        });
        let write_options = GenotypeShardWriteOptions {
            rows_per_batch: 4,
            batches_per_file: 2,
            ..Default::default()
        };
        write_all_partitions(
            &path,
            make_genotypes_schema(),
            &source,
            &write_options,
            1,
            "random-access fixture",
            crate::parquet_utils::DatasetCodingMetadata::TIER_C,
        )
        .expect("write fixture");
        let roar = RoarGenotypeSource::new(&path, block_size).expect("open roar");
        (tmp, roar)
    }

    /// Full sequential read of one chromosome: the reference ordering that any
    /// random-access window must match a slice of.
    fn read_all_ids(roar: &RoarGenotypeSource, chrom: &str) -> Vec<String> {
        let total = roar.get_variants_per_chrom(chrom);
        let mut ids = Vec::with_capacity(total);
        let mut start = 0;
        while start < total {
            let batch = roar.next_batch(chrom, start, 3).unwrap();
            assert!(!batch.is_empty(), "sequential read stalled at {start}");
            for row in &batch.rows {
                ids.push(row.metadata().id.clone());
            }
            start += batch.len();
        }
        ids
    }

    #[test]
    fn random_windows_match_sequential_slice() {
        // 30 variants with block_size 7 spans ~5 read blocks, so windows must
        // cross block boundaries. Reference is the full sequential scan.
        let (_tmp, roar) = fixture(vec![("chr1", 30)], 7);
        let reference = read_all_ids(&roar, "chr1");
        assert_eq!(reference.len(), 30);

        // Exhaustively check every (start, count) window, including ones that
        // run past the end and start-at-or-beyond-end (must yield empty).
        for start in 0..=32 {
            for count in 0..=32 {
                let batch = roar.next_batch("chr1", start, count).unwrap();
                let expected_end = (start + count).min(reference.len());
                let expected: Vec<String> = if start >= reference.len() || count == 0 {
                    Vec::new()
                } else {
                    reference[start..expected_end].to_vec()
                };
                let got: Vec<String> = batch.rows.iter().map(|r| r.metadata().id.clone()).collect();
                assert_eq!(
                    got, expected,
                    "window mismatch at start={start} count={count}"
                );
            }
        }
    }

    #[test]
    fn concurrent_out_of_order_reads_match_sequential() {
        use rayon::prelude::*;

        let (_tmp, roar) = fixture(vec![("chr1", 40), ("chr2", 25)], 6);
        let ref1 = read_all_ids(&roar, "chr1");
        let ref2 = read_all_ids(&roar, "chr2");

        // Build many overlapping, deliberately out-of-order windows across both
        // chromosomes and read them concurrently through the shared &roar.
        // A per-position cursor would corrupt results under this access pattern;
        // stateless random access must return exactly the reference slice.
        let mut jobs: Vec<(&str, usize, usize)> = Vec::new();
        for start in (0..40).step_by(3) {
            jobs.push(("chr1", start, 5));
        }
        for start in (0..25).step_by(2) {
            jobs.push(("chr2", start, 7));
        }
        // Reversed and interleaved to stress out-of-order access.
        jobs.reverse();

        let results: Vec<(&str, usize, Vec<String>)> = jobs
            .par_iter()
            .map(|(chrom, start, count)| {
                let batch = roar.next_batch(chrom, *start, *count).unwrap();
                let ids = batch.rows.iter().map(|r| r.metadata().id.clone()).collect();
                (*chrom, *start, ids)
            })
            .collect();

        for (chrom, start, got) in results {
            let reference = if chrom == "chr1" { &ref1 } else { &ref2 };
            let count = got.len();
            let expected = reference[start..(start + count).min(reference.len())].to_vec();
            // `got` may be shorter than the requested count near the end; the
            // slice length equals what was returned, and must match.
            assert_eq!(
                got, expected,
                "concurrent window mismatch chrom={chrom} start={start}"
            );
        }
    }
}
