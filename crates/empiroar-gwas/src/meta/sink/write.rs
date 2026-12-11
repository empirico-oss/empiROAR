//! Write path of [`super::MetaSink`].
//!
//! [`flush_block`] drains the pivot and hands the batch to the staging
//! repository. [`publish_partitions`], [`finalize`], and [`abort`] are the
//! run-boundary calls that sit on that drain. Writer properties and
//! partition columns are not set here.

use std::error::Error;
use std::sync::Arc;

use super::MetaSink;
use crate::meta::sink_builder::meta_partition_key;

impl MetaSink {
    /// Drain the pivot through the aggregator and write the resulting
    /// `MetaResult`s. No-op when the pivot is empty.
    pub(crate) fn flush_block(&mut self) -> Result<(), Box<dyn Error>> {
        if self.pivot.is_empty() {
            return Ok(());
        }
        let total_g = self.debug_timer.start();
        let block_id = self.block_id;
        self.block_id = self.block_id.wrapping_add(1);

        self.out_batch.clear();
        // At most one output row per distinct pivot key; reserve up front so a
        // large block does not repeatedly grow-and-copy the batch. Rows below
        // the min-cohort gate simply leave slack, which the next clear reuses.
        self.out_batch.reserve(self.pivot.len());
        let fa_g = self.debug_timer.start();
        self.pivot.drain_into(
            &mut self.out_batch,
            self.aggregator.as_ref(),
            &self.filter,
            &mut self.counters,
        );
        self.debug_timer.stop("flush_block.filter_aggregate", fa_g);

        if self.out_batch.is_empty() {
            // Still record the total so flushes dominated by filter
            // rejections show up in the slow-block tracker.
            self.debug_timer
                .stop_block("flush_block.total", block_id, total_g);
            return Ok(());
        }

        // The production `StagingResultsRepository` offloads Parquet encode + IO
        // to its own background writer thread, so `store_batch` returns at the
        // pace of an in-memory group + channel send. This is what keeps meta
        // write latency from back-filling the inline observer's bounded channel
        // and throttling the GWAS compute thread. The timer here measures the
        // grouping + handoff cost, not encode/write.
        let store_g = self.debug_timer.start();
        self.repo.store_batch(&self.out_batch)?;
        self.debug_timer.stop("flush_block.store_batch", store_g);
        for row in &self.out_batch {
            self.counters.count_record(row);
        }

        self.debug_timer
            .stop_block("flush_block.total", block_id, total_g);
        Ok(())
    }

    /// Flush any pending block, then publish the `(phenotype, chrom)`
    /// partition of each of `phenotype_ids` through the repository, so a
    /// repository that commits partitions keeps it after a later abort. A
    /// partition this run must not write is skipped. The first error stops
    /// the publication.
    pub(crate) fn publish_partitions(
        &mut self,
        chrom: &str,
        phenotype_ids: &[Arc<str>],
    ) -> Result<(), Box<dyn Error>> {
        self.flush_block()?;
        for phenotype_id in phenotype_ids {
            if self.skip.contains(phenotype_id, chrom) {
                continue;
            }
            self.repo
                .on_partition_complete(&meta_partition_key(phenotype_id, chrom)?)?;
        }
        Ok(())
    }

    /// Flush any pending block, finalize the repository, and return the
    /// run-end counters. Consumes `self`: the sink is single-shot so callers
    /// cannot accidentally pivot more rows after finalize.
    ///
    /// Emits the diagnostic phase summary as a side effect (no-op when the
    /// `meta-debug-timing` feature is off).
    ///
    /// `pub` because the offline replay path exposes a manual
    /// drive-then-finalize seam (used to reproduce the shared-staging race in
    /// the parity integration test); the signature names only re-exported
    /// types.
    pub fn finalize(mut self) -> Result<super::MetaCounters, Box<dyn Error>> {
        self.flush_block()?;
        self.repo.finalize()?;
        self.debug_timer.report("meta_sink");
        Ok(self.counters)
    }

    /// Discard buffered rows and abort staged publication. A repository that
    /// commits partitions first lets the compactions of those already
    /// published finish, so they commit and stay; under a cancel that wait
    /// ends at once and they roll back with the rest.
    pub fn abort(self) -> Result<(), Box<dyn Error>> {
        if let Some(staging) = self
            .staging_repo
            .as_ref()
            .filter(|_| self.repo.seals_partitions())
        {
            staging.wait_for_compactions();
        }
        self.repo.abort()
    }
}
