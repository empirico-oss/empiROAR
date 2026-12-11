//! The run: its block plan, built once, then the slice scan and finalize.

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::sync::Arc;
use std::time::Instant;

use log::{info, warn};

use empiroar_genotype_io::genetic_entity_repo::{BlockPlanRequest, VariantIdentityMap};
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;

use crate::block_consolidation::VariantBlock;
use crate::string_interner::StringInterner;
use crate::vectorized_batch_processor::VariantIdentity;

use super::orchestrator::{RunBlocks, ScanTally};
use super::{RunOutcome, StreamingGwasRunner};

impl StreamingGwasRunner {
    /// Score the run. A failure is also told to every observer, so none
    /// finalizes what the run did not complete.
    pub fn run(&mut self) -> Result<RunOutcome, Box<dyn Error>> {
        let outcome = self.run_to_completion();
        if outcome.is_err() {
            self.notify_observers_run_failed();
        }
        outcome
    }

    fn run_to_completion(&mut self) -> Result<RunOutcome, Box<dyn Error>> {
        info!(
            "Starting multi-ancestry GWAS analysis for {} sample sets",
            self.sample_sets.len()
        );
        let analysis_start = Instant::now();
        self.decode_io_at_start =
            empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot::capture();

        let tally = match self.plan_and_scan() {
            Ok(Some(tally)) => tally,
            Ok(None) => {
                #[cfg(test)]
                self.record_scan_counts(None);
                return Ok(RunOutcome::unscanned());
            }
            Err(err) => {
                self.abort_if_cancelled(err.as_ref());
                self.snapshot_phenotype_chunk_ns_if_processor();
                return Err(err);
            }
        };
        info!(
            "Multi-ancestry processing completed in {:.2?} ({} total results, {} blocks decoded, {} of {} phenotype slices decoded blocks)",
            analysis_start.elapsed(),
            tally.results_emitted,
            tally.blocks_decoded(),
            tally.genotype_passes,
            tally.slices
        );

        if let Some(results_repo) = self.results_repository() {
            // No slice may have loaded: a manifest can leave every requested
            // phenotype complete.
            if empiroar_core::cancel::is_cancelled() {
                let _ = results_repo.abort();
                self.snapshot_phenotype_chunk_ns_if_processor();
                return Err(Box::new(empiroar_core::cancel::Cancelled));
            }
            if let Err(err) = results_repo.finalize() {
                self.snapshot_phenotype_chunk_ns_if_processor();
                return Err(err);
            }
        }

        // Final lifecycle signal so inline observers (e.g. meta-analysis) can
        // flush and finalize their own sinks. A failure here is after scoring,
        // and the per-slice snapshot already cleared the processor counters, so
        // this copy is empty unless a counter was recorded after that snapshot.
        if let Err(err) = self.notify_observers_run_complete() {
            self.snapshot_phenotype_chunk_ns_if_processor();
            return Err(err);
        }

        let decode = empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot::capture()
            .delta(&self.decode_io_at_start);
        info!("{}", decode.summary_line());
        info!(
            "GWAS completed: {} results in {:.2?}",
            tally.results_emitted,
            analysis_start.elapsed()
        );
        self.variants_considered_count = tally.variants_considered;
        #[cfg(test)]
        self.record_scan_counts(Some(&tally));

        Ok(RunOutcome {
            rows: self.sink.as_ref().and_then(|sink| sink.take_captured()),
            slices: tally.slice_plan(),
        })
    }

    /// What this successful run scanned, for tests on this thread. No
    /// tally is a run with no block to scan: zero slices.
    #[cfg(test)]
    fn record_scan_counts(&self, tally: Option<&ScanTally>) {
        super::LAST_SCAN_COUNTS.with(|cell| {
            *cell.borrow_mut() = super::ScanCounts {
                block_plans: self.block_plans_built,
                slices: tally.map_or(0, |tally| tally.slices),
                genotype_passes: tally.map_or(0, |tally| tally.genotype_passes),
                blocks_decoded_by_slice: tally
                    .map(|tally| tally.blocks_decoded_by_slice.clone())
                    .unwrap_or_default(),
                released_slices: tally.map_or(0, |tally| tally.released_slices),
            }
        });
    }

    /// Plan the run's blocks once, then scan every phenotype slice over
    /// them. `None` when there is nothing to scan.
    fn plan_and_scan(&mut self) -> Result<Option<ScanTally>, Box<dyn Error>> {
        let phenotype_ids = self.requested_phenotype_ids()?;

        // STEP 0: Determine what chromosomes actually have genetic data
        info!("STEP 0: Analyzing genetic data structure");
        let genetic_data_chromosomes = self.discover_genetic_data_chromosomes()?;
        info!(
            "Found genetic data for {} chromosomes: {:?}",
            genetic_data_chromosomes.len(),
            genetic_data_chromosomes
        );
        let chromosomes = self
            .target_chromosomes
            .as_ref()
            .map(|v| v.iter().cloned().collect());
        let selection_plan = match self.variant_ids_filter.clone() {
            Some(allowlist) => VariantSelectionPlan::with_allowlist(
                chromosomes,
                self.regional_analyses.clone(),
                allowlist,
            ),
            None => VariantSelectionPlan::new(chromosomes, self.regional_analyses.clone(), None),
        };
        let effective_target_chromosomes =
            self.resolve_effective_target_chromosomes(&selection_plan, &genetic_data_chromosomes)?;

        // STEP 1: Build block plan from parquet metadata (footer-only reads for GCS).
        info!("STEP 1: Building block metadata plan");
        let blocks = self.plan_run_blocks(&selection_plan, effective_target_chromosomes)?;
        if blocks.is_empty() {
            warn!("No variant blocks to process");
            return Ok(None);
        }
        info!(
            "Processing {} variants in {} blocks on {} chromosomes across {} sample sets",
            blocks.total_variants(),
            blocks.total_blocks(),
            blocks.chromosome_count(),
            self.sample_sets.len()
        );

        // The CLI handlers compute and inject the manifest before constructing
        // the runner, so by this point `work_manifest` is either `None` (no
        // skip-existing) or a non-empty manifest. Direct callers (tests) may
        // still pass an empty manifest as a "skip everything" signal, so the
        // empty-manifest guard below remains as a defensive short-circuit.
        if self
            .work_manifest
            .as_ref()
            .is_some_and(|manifest| manifest.is_empty())
        {
            info!("{}", empiroar_storage::ALL_PARTITIONS_EXIST_LOG);
            return Ok(None);
        }

        self.scan_slices(
            &phenotype_ids,
            &blocks,
            &genetic_data_chromosomes,
            &selection_plan,
        )
        .map(Some)
    }

    /// The run's block plan, grouped by chromosome. Non-parquet
    /// repositories (e.g. mocks) may return an empty plan; the run then
    /// streams every variant once and blocks the ones the selection keeps.
    fn plan_run_blocks(
        &mut self,
        selection_plan: &VariantSelectionPlan,
        effective_target_chromosomes: Option<HashSet<String>>,
    ) -> Result<RunBlocks, Box<dyn Error>> {
        let planning_plan =
            if effective_target_chromosomes.is_none() && !selection_plan.has_any_filter() {
                None
            } else {
                Some(selection_plan.with_chromosome_override(effective_target_chromosomes.clone()))
            };
        // Containers the run can read: the union of the configured sample
        // sets. A subset whose samples sit in few containers then deserializes
        // those containers; a run that touches every container takes the plain
        // path. QC still counts the configured set, and each kernel intersects
        // its own mask after decode.
        //
        // A flipped minor-encoded row and a reference-swapped row complement
        // this union, not `0..master_n`. An index the decoder left absent
        // stays absent. A later ancestry mask is a subset of the union, so
        // the counted hom-alt class matches a full decode.
        let decode_scope = self.gwas_decode_scope();
        let request = BlockPlanRequest::new(self.chunk_size.get())
            .with_selection_plan_opt(planning_plan.as_ref())
            .with_decode_scope(&decode_scope);
        let block_metadata =
            self.genotype_repository
                .plan_blocks(&request)
                .map_err(|e| -> Box<dyn Error> {
                    format!("Failed to get block metadata: {}", e).into()
                })?;
        self.block_plans_built = self.block_plans_built.saturating_add(1);
        if !block_metadata.is_empty() {
            return Ok(RunBlocks::planned(block_metadata)?);
        }

        // This path has no block plan, so it cannot carry a decode scope.
        // A `.roar` dataset plans blocks and does not reach here. The
        // stream deserializes every container, then the ancestry mask
        // drops samples the run does not analyse.
        info!("No parquet block metadata available, falling back to stream_variants");
        let variant_stream = self
            .genotype_repository
            .stream_variants(self.chunk_size.get(), None)?;
        empiroar_core::cancel::check_cancelled()?;
        let interval_map = selection_plan.regional_interval_map();
        let mut variants = Vec::new();
        for chunk_result in variant_stream {
            let mut variant_chunk = chunk_result?;
            if let Some(ref target_chrs) = effective_target_chromosomes {
                variant_chunk.retain(|variant| {
                    empiroar_core::chromosome::from_variant_id(&variant.variant_id)
                        .is_some_and(|chrom| target_chrs.contains(chrom.as_ref()))
                });
            }
            variant_chunk.retain(|variant| {
                selection_plan.matches_variant_id(&variant.variant_id, interval_map)
            });
            variants.extend(variant_chunk);
        }
        Ok(RunBlocks::streamed(variants, self.chunk_size))
    }

    /// Abort the results repository when the run is cancelled: `err` is the
    /// cancel itself, or a layer reported it as some other error after the
    /// cancel flag was raised.
    fn abort_if_cancelled(&self, err: &(dyn Error + 'static)) {
        if err.is::<empiroar_core::cancel::Cancelled>() || empiroar_core::cancel::is_cancelled() {
            if let Some(repo) = self.results_repository() {
                let _ = repo.abort();
            }
        }
    }
}

/// The processor's per-block identity cache, and the block's distinct
/// chromosomes in order of first appearance. Every row must carry a decoded
/// identity: a burden or composite id names no chromosome, so parsing one
/// would key its LOCO offsets and null models on `"unknown"` and score
/// nothing.
pub(super) fn block_variant_identities(
    block: &VariantBlock,
    decoded: &VariantIdentityMap,
    interner: &StringInterner,
) -> Result<(HashMap<String, VariantIdentity>, Vec<Arc<str>>), String> {
    let mut identities = HashMap::with_capacity(block.variants.len());
    let mut chromosomes: Vec<Arc<str>> = Vec::new();
    for variant in &block.variants {
        let identity = decoded
            .get(&variant.variant_id)
            .ok_or_else(|| identity_join_mismatch(block, decoded, &variant.variant_id))?;
        let identity = VariantIdentity::from_decoded(identity, interner);
        // Interned, so a pointer comparison spots the next chromosome.
        if !chromosomes
            .last()
            .is_some_and(|last| Arc::ptr_eq(last, &identity.chrom))
            && !chromosomes.contains(&identity.chrom)
        {
            chromosomes.push(Arc::clone(&identity.chrom));
        }
        identities.insert(variant.variant_id.clone(), identity);
    }
    Ok((identities, chromosomes))
}

fn identity_join_mismatch(
    block: &VariantBlock,
    decoded: &VariantIdentityMap,
    first_missing: &str,
) -> String {
    let missing = block
        .variants
        .iter()
        .filter(|variant| !decoded.contains_key(&variant.variant_id))
        .count();
    format!(
        "identity/genotype join mismatch in block {}: {missing} of {} rows have no decoded \
         identity (first: '{first_missing}'), so their chromosome cannot be resolved. A genotype \
         row in this block that failed to decode shifts the window; check the log for \
         undecodable rows, then re-convert the dataset",
        block.block_id,
        block.variants.len(),
    )
}

#[cfg(test)]
#[path = "run_scan_scope_tests.rs"]
mod scope_tests;

#[cfg(test)]
#[path = "run_scan_publication_tests.rs"]
mod publication_tests;

#[cfg(test)]
mod tests {
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_genotype_io::genetic_entity_repo::DecodedVariantIdentity;

    use super::*;

    fn decoded(chrom: &str, position: u32) -> DecodedVariantIdentity {
        DecodedVariantIdentity {
            chrom: chrom.to_string(),
            position,
            alleles: None,
        }
    }

    fn block(ids: &[&str]) -> VariantBlock {
        let variants = ids
            .iter()
            .map(|id| ETXRoaringGenotype::new((*id).to_string()))
            .collect();
        VariantBlock::new(variants, 3)
    }

    #[test]
    fn a_burden_row_takes_its_decoded_chromosome() {
        let burden = "gene:GENE1:MASK:TX:0.01";
        let map = VariantIdentityMap::from([(burden.to_string(), decoded("chr7", 5001))]);
        let (identities, chromosomes) =
            block_variant_identities(&block(&[burden]), &map, &StringInterner::new())
                .expect("decoded identity");
        let identity = &identities[burden];
        assert_eq!(identity.chrom.as_ref(), "chr7");
        assert_eq!(identity.position, 5001);
        assert_eq!(chromosomes, [Arc::from("chr7")]);
    }

    #[test]
    fn rows_without_a_decoded_identity_are_refused_with_block_and_count() {
        let map = VariantIdentityMap::from([("chr1:1:A:T".to_string(), decoded("chr1", 1))]);
        let error = block_variant_identities(
            &block(&[
                "chr1:1:A:T",
                "gene:GENE1:MASK:TX:0.01",
                "gene:GENE2:MASK:TX:0.01",
            ]),
            &map,
            &StringInterner::new(),
        )
        .expect_err("no parse fallback");
        assert_eq!(
            error,
            "identity/genotype join mismatch in block 3: 2 of 3 rows have no decoded identity \
             (first: 'gene:GENE1:MASK:TX:0.01'), so their chromosome cannot be resolved. A \
             genotype row in this block that failed to decode shifts the window; check the log \
             for undecodable rows, then re-convert the dataset"
        );
    }
}
