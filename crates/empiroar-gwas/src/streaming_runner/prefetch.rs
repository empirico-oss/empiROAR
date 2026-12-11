//! Planned-block decode source: the depth-1 versus prefetch pull.

use std::borrow::Cow;
use std::error::Error;

use empiroar_genotype_io::block_prefetch::{
    DecodeExecutor, PrefetchConfig, PrefetchingBlockScanner,
};
use empiroar_genotype_io::genetic_entity_repo::{
    BlockMetadata, IdentityColumns, ParquetGenotypeRepository, VariantIdentityMap,
};

use crate::block_consolidation::VariantBlock;

/// The chromosome and position a metadata-free variant id names, borrowed
/// from the id when it has the full `chrom:pos:ref:alt` form.
pub(super) fn fallback_locus(variant_id: &str) -> (Cow<'_, str>, u32) {
    if let Some((chrom, position)) = empiroar_core::variant_id::chrom_and_position(variant_id) {
        return (Cow::Borrowed(chrom), position);
    }
    let chrom =
        empiroar_core::chromosome::from_variant_id(variant_id).unwrap_or(Cow::Borrowed("unknown"));
    (chrom, 0)
}

type BlockWithIdentities = (VariantBlock, VariantIdentityMap);

/// Genotype decode and the id-keyed identity read run together so the join
/// cannot drift: genotype decode may drop rows whose payload fails to
/// deserialize, and a positional zip would then assign chrom/pos to the
/// wrong variant.
fn decode_planned_gwas_block(
    meta: &BlockMetadata,
    identity_columns: IdentityColumns,
    fan_out: bool,
) -> Result<BlockWithIdentities, Box<dyn Error + Send + Sync>> {
    let (variants, identities) =
        ParquetGenotypeRepository::process_block_with_identities_from_metadata(
            meta,
            identity_columns,
            fan_out,
        )
        .map_err(|err| -> Box<dyn Error + Send + Sync> { err.to_string().into() })?;
    Ok((VariantBlock::new(variants, meta.block_index), identities))
}

/// Depth 1 never fans segments out. A named constant so the call and the
/// test that pins it cannot drift.
const DEPTH_1_FAN_OUT: bool = false;

/// Blocks the prefetch worker decodes together. The memory budget's cost
/// model counts the blocks the worker holds, and the row groups decoding at
/// once (at most the decode pool's threads per block decode), from it.
pub(crate) const GWAS_DECODE_WIDTH: usize = 1;

/// The prefetch a GWAS scan decodes through at `depth >= 2`, on a dedicated
/// pool of `threads`.
fn gwas_prefetch_config(
    depth: usize,
    threads: usize,
) -> Result<PrefetchConfig, empiroar_genotype_io::block_prefetch::PrefetchConfigError> {
    PrefetchConfig::try_new(
        depth,
        GWAS_DECODE_WIDTH,
        DecodeExecutor::Dedicated { threads },
    )
}

pub(crate) fn resolved_gwas_prefetch_depth(prefetch_depth: usize) -> usize {
    if prefetch_depth == 0 {
        2
    } else {
        prefetch_depth
    }
}

/// Threads one block's segments decode on at once: the dedicated decode
/// pool when blocks are prefetched, the caller alone at depth 1.
pub(crate) fn resolved_gwas_decode_threads(
    prefetch_depth: usize,
    prefetch_read_concurrency: usize,
) -> usize {
    if resolved_gwas_prefetch_depth(prefetch_depth) <= 1 {
        1
    } else {
        resolved_gwas_prefetch_read_concurrency(prefetch_read_concurrency)
    }
}

/// Dedicated decode-pool size. `0` is 8 threads on top of `--threads`.
/// The number is a pool size, not a count of in-flight GETs.
fn resolved_gwas_prefetch_read_concurrency(prefetch_read_concurrency: usize) -> usize {
    if prefetch_read_concurrency == 0 {
        8
    } else {
        prefetch_read_concurrency
    }
}

/// A planned block's decode, told whether to fan its segments out.
pub(crate) type PlannedDecode<T> = std::sync::Arc<
    dyn Fn(&BlockMetadata, bool) -> Result<T, Box<dyn Error + Send + Sync>> + Send + Sync,
>;

pub(crate) enum PlannedBlockSource<T = BlockWithIdentities> {
    Sync {
        blocks: std::vec::IntoIter<BlockMetadata>,
        decode: PlannedDecode<T>,
    },
    Prefetch(PrefetchingBlockScanner<T>),
}

impl PlannedBlockSource {
    pub(super) fn start(
        blocks: Vec<BlockMetadata>,
        prefetch_depth: usize,
        prefetch_read_concurrency: usize,
        identity_columns: IdentityColumns,
    ) -> Result<Self, Box<dyn Error>> {
        Self::decoding(
            blocks,
            prefetch_depth,
            prefetch_read_concurrency,
            std::sync::Arc::new(move |meta, fan_out| {
                decode_planned_gwas_block(meta, identity_columns, fan_out)
            }),
        )
    }
}

impl<T: Send + 'static> PlannedBlockSource<T> {
    /// `blocks` through `decode`: on this thread at depth 1, through the
    /// GWAS prefetch beyond.
    pub(crate) fn decoding(
        blocks: Vec<BlockMetadata>,
        prefetch_depth: usize,
        prefetch_read_concurrency: usize,
        decode: PlannedDecode<T>,
    ) -> Result<Self, Box<dyn Error>> {
        let depth = resolved_gwas_prefetch_depth(prefetch_depth);
        if depth <= 1 {
            return Ok(Self::Sync {
                blocks: blocks.into_iter(),
                decode,
            });
        }
        let threads = resolved_gwas_prefetch_read_concurrency(prefetch_read_concurrency);
        let config = gwas_prefetch_config(depth, threads)?;
        Ok(Self::Prefetch(PrefetchingBlockScanner::spawn(
            blocks,
            config,
            move |meta| decode(meta, true),
        )))
    }

    pub(crate) fn next_block(&mut self) -> Result<Option<T>, Box<dyn Error>> {
        match self {
            Self::Sync { blocks, decode } => {
                let Some(meta) = blocks.next() else {
                    return Ok(None);
                };
                // Depth 1 stays on this thread and stays serial even when the
                // caller is already inside a rayon pool. The fan-out argument
                // is the signal; current_thread_index is not.
                decode(&meta, DEPTH_1_FAN_OUT)
                    .map(Some)
                    .map_err(|err| -> Box<dyn Error> { err })
            }
            Self::Prefetch(scanner) => match scanner.recv() {
                Ok(None) => Ok(None),
                Ok(Some(Ok(item))) => Ok(Some(item)),
                Ok(Some(Err(err))) => Err(err.message.into()),
                Err(cancelled) => Err(Box::new(cancelled)),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Depth 1 calls the combined read with fan-out false even when the
    /// caller is already inside a rayon pool. An empty block is enough: the
    /// argument is what the read consults before it looks at the segments.
    #[test]
    fn prefetch_depth_1_passes_fan_out_false_inside_a_pool() {
        assert!(!DEPTH_1_FAN_OUT);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .expect("caller pool");
        let meta = BlockMetadata {
            row_groups: Vec::new(),
            block_index: 0,
            total_variants: 0,
            global_start_snp: 0,
            global_end_snp: 0,
            chromosome: "chr1".to_string(),
        };
        pool.install(|| {
            assert!(rayon::current_thread_index().is_some());
            let mut source =
                PlannedBlockSource::start(vec![meta], 1, 8, IdentityColumns::Locus).expect("start");
            assert!(matches!(source, PlannedBlockSource::Sync { .. }));
            let block = source.next_block().expect("depth 1 read");
            assert!(block.is_some());
        });
    }
}
