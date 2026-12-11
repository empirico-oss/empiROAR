//! Block, chromosome, and run notifications for inline observers.

use std::error::Error;
use std::sync::Arc;

use crate::entities::AssociationResult;

use super::StreamingGwasRunner;

impl StreamingGwasRunner {
    pub(super) fn notify_observers_results(
        &self,
        results: &[AssociationResult],
    ) -> Result<(), Box<dyn Error>> {
        if results.is_empty() || self.block_observers.is_empty() {
            return Ok(());
        }
        for obs in &self.block_observers {
            obs.on_results(results)?;
        }
        Ok(())
    }

    pub(super) fn notify_observers_block_complete(
        &self,
        block_id: u64,
    ) -> Result<(), Box<dyn Error>> {
        if self.block_observers.is_empty() {
            return Ok(());
        }
        for obs in &self.block_observers {
            obs.on_block_complete(block_id)?;
        }
        Ok(())
    }

    pub(super) fn notify_observers_chrom_complete(
        &self,
        chrom: &str,
    ) -> Result<(), Box<dyn Error>> {
        for obs in &self.block_observers {
            obs.on_chrom_complete(chrom)?;
        }
        Ok(())
    }

    pub(super) fn notify_observers_phenotypes_published(
        &self,
        chrom: &str,
        phenotype_ids: &[Arc<str>],
    ) -> Result<(), Box<dyn Error>> {
        if phenotype_ids.is_empty() {
            return Ok(());
        }
        for obs in &self.block_observers {
            obs.on_phenotypes_published(chrom, phenotype_ids)?;
        }
        Ok(())
    }

    pub(super) fn notify_observers_run_complete(&self) -> Result<(), Box<dyn Error>> {
        for obs in &self.block_observers {
            obs.on_run_complete()?;
        }
        Ok(())
    }

    pub(super) fn notify_observers_run_failed(&self) {
        for obs in &self.block_observers {
            obs.on_run_failed();
        }
    }
}
