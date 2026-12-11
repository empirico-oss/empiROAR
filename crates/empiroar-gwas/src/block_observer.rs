//! Block-level observer protocol for the streaming GWAS runner.
//!
//! [`BlockObserver`] is the seam used by downstream consumers (the GWAS staging
//! writer, the inline meta-analysis pipeline) to receive per-cohort batches of
//! [`AssociationResult`]s as the runner emits them, plus block / chromosome /
//! run lifecycle signals.
//!
//! Multiple observers can be registered. The runner fans out each batch to all
//! observers; ordering is the registration order. Each observer is responsible
//! for its own buffering, threading, and downstream I/O.

use std::error::Error;
use std::sync::Arc;

use crate::entities::AssociationResult;

/// Observer that receives the streaming runner's per-block lifecycle events.
///
/// Method invocation order within a run:
///
/// 1. `on_results` -- called once per cohort within a block (any number of
///    times per block). The slice is guaranteed to contain results from a
///    single sample set / cohort.
/// 2. `on_block_complete` -- called once per scored block, after all
///    `on_results` calls for that block.
/// 3. `on_chrom_complete` -- called once per phenotype slice for each
///    chromosome the slice scanned, after its last block there. A
///    phenotype-batched run calls it again for the same chromosome in every
///    slice that scans it.
/// 4. `on_phenotypes_published` -- called after `on_chrom_complete` for the
///    phenotypes of the slice whose partitions on that chromosome are
///    published.
/// 5. `on_run_complete` -- called once when the run finishes, after the
///    results repository is finalized, or `on_run_failed` once when it
///    returns an error instead. When an observer's `on_run_complete`
///    fails, every observer then hears `on_run_failed`, including those
///    that already completed.
pub trait BlockObserver: Send + Sync {
    /// Receive a per-cohort batch of association results.
    fn on_results(&self, results: &[AssociationResult]) -> Result<(), Box<dyn Error>>;

    /// Signal that all cohorts have finished processing a block. `block_id`
    /// counts the run's scored blocks from 1, across every phenotype slice.
    fn on_block_complete(&self, block_id: u64) -> Result<(), Box<dyn Error>>;

    /// Signal that the current pass has finished every block on the named
    /// chromosome.
    fn on_chrom_complete(&self, chrom: &str) -> Result<(), Box<dyn Error>>;

    /// Signal that, for each of `phenotype_ids`, every partition the run
    /// writes on `chrom` is published in every sample set, and no more rows
    /// of it will be emitted. `chrom` is spelled as the rows spell it. An
    /// error stops the run. The default does nothing.
    fn on_phenotypes_published(
        &self,
        _chrom: &str,
        _phenotype_ids: &[Arc<str>],
    ) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    /// Signal that the run is finished. Observers should drain pending work
    /// and finalize any state. An error fails the run.
    fn on_run_complete(&self) -> Result<(), Box<dyn Error>>;

    /// Signal that the run failed. Observers discard what they have not
    /// published. It can follow an `on_run_complete` (this observer's or
    /// another's that failed), so after a completed run it must do nothing.
    /// The default does nothing.
    fn on_run_failed(&self) {}
}
