//! Block Consolidation Engine
//!
//! This module implements the wgr-inspired block consolidation approach
//! for converting variable-sized streaming chunks into fixed-size processing blocks
//! for maximum parallelization and predictable memory patterns.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use log::{debug, info};

/// Fixed-size variant block optimized for parallel processing
///
/// Based on wgr's block-based architecture, this structure represents
/// a collection of variants that can be processed efficiently in parallel.
#[derive(Debug, Clone)]
pub struct VariantBlock {
    /// Block identifier for tracking
    pub block_id: usize,
    /// All variants in this block (fixed size except final block)
    pub variants: Vec<ETXRoaringGenotype>,
    /// Block processing statistics
    pub stats: BlockStats,
}

/// Statistics for monitoring block consolidation performance
#[derive(Debug, Clone)]
pub struct BlockStats {
    pub n_variants: usize,
    pub is_final_block: bool,
}

impl VariantBlock {
    /// Create a new variant block
    pub fn new(variants: Vec<ETXRoaringGenotype>, block_id: usize) -> Self {
        let stats = BlockStats {
            n_variants: variants.len(),
            is_final_block: false,
        };

        Self {
            block_id,
            variants,
            stats,
        }
    }

    /// Mark this as a final block (potentially smaller than target size)
    pub fn mark_as_final(mut self) -> Self {
        self.stats.is_final_block = true;
        self
    }
}

/// Block Consolidation Engine - converts streaming chunks into fixed-size blocks
///
/// This engine implements the wgr approach of accumulating variants from
/// variable-sized streaming chunks into predictable fixed-size blocks that can
/// be processed efficiently in parallel.
pub struct BlockConsolidationEngine {
    /// Target block size. The constructor takes the caller's size; GWAS passes
    /// `--block-size` (`GWAS_BLOCK_SIZE` is 20000).
    target_block_size: usize,
    /// Current accumulator for building blocks
    variant_accumulator: Vec<ETXRoaringGenotype>,
    /// Completed blocks ready for parallel processing
    completed_blocks: Vec<VariantBlock>,
    /// Block counter for IDs
    next_block_id: usize,
    /// Engine statistics
    total_variants_processed: usize,
    total_chunks_accumulated: usize,
}

impl BlockConsolidationEngine {
    /// Create a new block consolidation engine
    pub fn new(target_block_size: std::num::NonZeroUsize) -> Self {
        info!(
            "Block consolidation engine initialized (target: {} variants per block)",
            target_block_size
        );

        Self {
            target_block_size: target_block_size.get(),
            variant_accumulator: Vec::new(),
            completed_blocks: Vec::new(),
            next_block_id: 0,
            total_variants_processed: 0,
            total_chunks_accumulated: 0,
        }
    }

    /// Accumulate a streaming chunk into blocks
    ///
    /// This method processes chunks as they arrive from the streaming repository,
    /// accumulating variants until complete blocks of target_block_size are formed.
    pub fn accumulate_chunk(
        &mut self,
        chunk: Vec<ETXRoaringGenotype>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if chunk.is_empty() {
            return Ok(());
        }

        let chunk_size = chunk.len();
        debug!(
            "Accumulating chunk: {} variants (accumulator: {} variants)",
            chunk_size,
            self.variant_accumulator.len()
        );

        // Add chunk to accumulator
        self.variant_accumulator.extend(chunk);
        self.total_variants_processed += chunk_size;
        self.total_chunks_accumulated += 1;

        // Extract complete blocks of target_block_size
        while self.variant_accumulator.len() >= self.target_block_size {
            let block_variants: Vec<ETXRoaringGenotype> = self
                .variant_accumulator
                .drain(..self.target_block_size)
                .collect();

            let block = VariantBlock::new(block_variants, self.next_block_id);
            debug!(
                "Block {} completed: {} variants",
                block.block_id, block.stats.n_variants
            );

            self.completed_blocks.push(block);
            self.next_block_id += 1;
        }

        Ok(())
    }

    /// Get all completed blocks for parallel processing
    ///
    /// This method drains all completed blocks, preparing them for the
    /// full parallel processing phase (wgr approach).
    pub fn drain_completed_blocks(&mut self) -> Vec<VariantBlock> {
        let blocks = std::mem::take(&mut self.completed_blocks);
        debug!(
            "Draining {} completed blocks for parallel processing",
            blocks.len()
        );
        blocks
    }

    /// Finalize remaining variants as the final block
    ///
    /// When streaming is complete, any remaining variants in the accumulator
    /// are formed into a final block (potentially smaller than target size).
    pub fn finalize_remaining(&mut self) -> Option<VariantBlock> {
        if self.variant_accumulator.is_empty() {
            return None;
        }

        let remaining_variants = std::mem::take(&mut self.variant_accumulator);
        let final_block = VariantBlock::new(remaining_variants, self.next_block_id).mark_as_final();

        info!(
            "Final block created: {} variants (block {})",
            final_block.stats.n_variants, final_block.block_id
        );

        self.next_block_id += 1;
        Some(final_block)
    }

    /// Get consolidation statistics
    pub fn stats(&self) -> ConsolidationStats {
        ConsolidationStats {
            total_variants_processed: self.total_variants_processed,
            total_chunks_accumulated: self.total_chunks_accumulated,
        }
    }

    /// Get all blocks including any remaining partial block
    ///
    /// This method is used for the final collection phase where we want
    /// ALL blocks ready for full parallel processing.
    pub fn finalize_all_blocks(&mut self) -> Vec<VariantBlock> {
        let mut all_blocks = self.drain_completed_blocks();

        if let Some(final_block) = self.finalize_remaining() {
            all_blocks.push(final_block);
        }

        let stats = self.stats();
        info!("Block consolidation finished");
        info!(
            "   {} variants -> {} blocks (avg {:.1} variants/block)",
            stats.total_variants_processed,
            all_blocks.len(),
            stats.total_variants_processed as f64 / all_blocks.len().max(1) as f64
        );
        info!(
            "   {} streaming chunks -> {} fixed-size blocks",
            stats.total_chunks_accumulated,
            all_blocks.len()
        );

        all_blocks
    }
}

/// Statistics from the block consolidation process
#[derive(Debug)]
pub struct ConsolidationStats {
    pub total_variants_processed: usize,
    pub total_chunks_accumulated: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::VariantOrientation;

    fn create_test_variant(id: &str) -> ETXRoaringGenotype {
        use croaring::Bitmap;
        ETXRoaringGenotype::from_bitmaps(
            id.to_string(),
            Bitmap::new(),
            Bitmap::new(),
            Bitmap::new(),
            VariantOrientation::PROVISIONAL_PLINK,
        )
    }

    #[test]
    fn test_block_consolidation_basic() {
        let mut engine = BlockConsolidationEngine::new(std::num::NonZeroUsize::new(100).unwrap()); // Small blocks for testing

        // Add chunks that should form complete blocks
        let chunk1 = vec![create_test_variant("var1"), create_test_variant("var2")];
        engine.accumulate_chunk(chunk1).unwrap();

        // Should not have completed blocks yet (only 2 variants)
        assert_eq!(engine.drain_completed_blocks().len(), 0);

        // Add enough variants to complete a block
        let mut large_chunk = Vec::new();
        for i in 3..=101 {
            large_chunk.push(create_test_variant(&format!("var{}", i)));
        }
        engine.accumulate_chunk(large_chunk).unwrap();

        // Should now have 1 completed block
        let blocks = engine.drain_completed_blocks();
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].stats.n_variants, 100);
    }
}
