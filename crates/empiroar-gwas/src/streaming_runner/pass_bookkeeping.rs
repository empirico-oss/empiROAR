//! Pass timing snapshots and per-block ledger records the runner writes.

use std::sync::Arc;

use empiroar_core::phenotype::PhenotypeBitmap;

use crate::block_consolidation::VariantBlock;
use crate::entities::GwasErrorKind;

use super::select::{
    select_binary_phenotypes_for_block, select_quantitative_phenotype_ids_for_block,
    ManifestSelection,
};
use super::StreamingGwasRunner;

impl StreamingGwasRunner {
    /// What the work manifest leaves to compute for `sample_set_id` on
    /// `chromosome`, in any spelling of it.
    pub(super) fn get_phenotypes_from_manifest(
        &self,
        sample_set_id: &str,
        chromosome: &str,
    ) -> ManifestSelection<'_> {
        let Some(manifest) = self.work_manifest.as_ref() else {
            return ManifestSelection::Unfiltered;
        };
        match manifest.get(sample_set_id).and_then(|chr_map| {
            chr_map.get(empiroar_core::chromosome::canonical_or_given(chromosome).as_ref())
        }) {
            Some(remaining) => ManifestSelection::Remaining(remaining),
            None => ManifestSelection::Complete,
        }
    }

    /// Whether the work manifest leaves `(sample_set_id, phenotype_id)` a
    /// partition to write on any chromosome. Without a manifest every pair
    /// has work.
    pub(super) fn has_remaining_work(&self, sample_set_id: &str, phenotype_id: &str) -> bool {
        let Some(manifest) = self.work_manifest.as_ref() else {
            return true;
        };
        manifest.get(sample_set_id).is_some_and(|by_chromosome| {
            by_chromosome
                .values()
                .any(|remaining| remaining.contains(phenotype_id))
        })
    }

    /// Resolve the binary phenotypes that this `(sample_set, chromosome)` block
    /// should actually process. Delegates to the pure
    /// [`select_binary_phenotypes_for_block`] helper after wiring in the
    /// runner's manifest and case-count skip set, so the gating logic stays
    /// unit testable without a full runner.
    pub(super) fn binary_phenotypes_for_block<'a>(
        &self,
        phenotypes: &'a [PhenotypeBitmap],
        sample_set_id: &str,
        chromosome: &str,
    ) -> std::borrow::Cow<'a, [PhenotypeBitmap]> {
        let manifest = self.get_phenotypes_from_manifest(sample_set_id, chromosome);
        let case_gate_active = self
            .case_count_skip_set
            .as_ref()
            .is_some_and(|skip| !skip.is_empty());
        select_binary_phenotypes_for_block(phenotypes, manifest, case_gate_active, |id| {
            self.is_case_gated(sample_set_id, id)
        })
    }

    /// Resolve the quantitative phenotype ID set that this
    /// `(sample_set, chromosome)` block should process.
    ///
    /// Returns `None` when no gate is active (manifest absent and the
    /// case-count gate off), signaling the downstream QT path to use all
    /// loaded quantitative phenotypes without allocating an allowlist. A
    /// manifest-complete pair returns an empty set.
    pub(super) fn quantitative_phenotype_ids_for_block(
        &self,
        quantitative_ids: &[String],
        sample_set_id: &str,
        chromosome: &str,
    ) -> Option<std::collections::HashSet<String>> {
        let manifest = self.get_phenotypes_from_manifest(sample_set_id, chromosome);
        let case_gate_active = self
            .case_count_skip_set
            .as_ref()
            .is_some_and(|skip| !skip.is_empty());
        select_quantitative_phenotype_ids_for_block(
            quantitative_ids.iter().map(String::as_str),
            manifest,
            case_gate_active,
            |id| self.is_case_gated(sample_set_id, id),
        )
    }

    /// Decoded chromosome of a block, read from its first row. Keys the
    /// work-manifest lookup and the block's ledger records, so it must match
    /// the chromosome the kernels score the block under. The runner skips
    /// empty blocks, so an empty one here is refused rather than keyed.
    pub(super) fn extract_chromosome_from_first_variant(
        &self,
        variants: &[empiroar_core::genetic_utils::ETXRoaringGenotype],
    ) -> Result<Arc<str>, String> {
        let first = variants
            .first()
            .ok_or_else(|| "internal error: an empty block has no chromosome".to_string())?;
        self.processor().variant_chromosome(&first.variant_id)
    }

    /// Copy phenotype-chunk counters into the runner map, then clear only those
    /// counters. Does not drop null models or other compute caches, so a
    /// mid-pass call leaves the next block's fits in place. A second call sees
    /// an empty processor map and does not increase the stored nanoseconds.
    /// A call before the processor exists is a no-op: setup errors have no
    /// scored chunks to keep.
    pub(super) fn snapshot_phenotype_chunk_ns_if_processor(&self) {
        if self.vectorized_processor.is_some() {
            self.snapshot_phenotype_chunk_ns();
        }
    }

    /// Copy phenotype-chunk counters into the runner map, then clear only those
    /// counters. Does not drop null models or other compute caches, so a
    /// mid-pass call leaves the next block's fits in place. A second call sees
    /// an empty processor map and does not increase the stored nanoseconds.
    pub(super) fn snapshot_phenotype_chunk_ns(&self) {
        for sample_set in &self.sample_sets {
            let sample_set_id = sample_set.sample_set_id.as_str();
            let chunk_ns = self.processor().phenotype_chunk_ns(sample_set_id);
            if !chunk_ns.is_empty() {
                let mut stored = self.phenotype_chunk_ns.lock().unwrap();
                let entry = stored.entry(sample_set_id.to_string()).or_default();
                for (phenotype_id, ns) in chunk_ns {
                    let slot = entry.entry(phenotype_id).or_insert(0);
                    *slot = slot.saturating_add(ns);
                }
            }
            self.processor().clear_phenotype_chunk_ns(sample_set_id);
        }
    }

    /// Drop compute caches for every configured sample set after a phenotype
    /// pass has finished scoring. Timing must already have been snapshotted:
    /// this also drops the test-timing accumulator.
    pub(super) fn clear_configured_sample_set_caches(&self) {
        for sample_set in &self.sample_sets {
            self.processor()
                .clear_sample_set_caches(sample_set.sample_set_id.as_str());
        }
    }

    /// Covariate-preflight outcomes per `(sample_set_id, phenotype_id)`, sorted
    /// and metadata-ready (dropped columns resolved to covariate names). Empty if
    /// the processor was never built or the preflight phase was off. A
    /// quantitative-only run still records a drop when the phase is on.
    pub fn covariate_preflight_remediations(
        &self,
    ) -> Vec<crate::covariate_preflight::PreflightRemediationView> {
        self.vectorized_processor
            .as_ref()
            .map(|p| p.preflight_remediation_views())
            .unwrap_or_default()
    }

    /// Add processing time for a sample set (internal use).
    ///
    /// Invariant: callers must add only non-overlapping elapsed intervals for a
    /// given sample set. This keeps `processing_time_seconds` interpretable and
    /// prevents additive double-accounting against run wall time.
    pub(super) fn record_sample_set_timing(&self, sample_set_id: &str, elapsed_seconds: f64) {
        let mut timings = self.sample_set_timings.lock().unwrap();
        *timings.entry(sample_set_id.to_string()).or_insert(0.0) += elapsed_seconds;
    }

    pub(super) fn record_empty_ancestry_intersection_for_block(
        &self,
        sample_set_id: &str,
        block: &VariantBlock,
        binary_phenotypes: &[PhenotypeBitmap],
    ) -> Result<(), String> {
        let interner = Arc::clone(&self.string_interner);
        let sample_set_arc = interner.intern(sample_set_id);
        let chromosome = self.extract_chromosome_from_first_variant(&block.variants)?;
        let chromosome_arc = interner.intern(&chromosome);

        let mut phenotype_arcs: Vec<Arc<str>> = Vec::with_capacity(binary_phenotypes.len());
        for phenotype in binary_phenotypes.iter() {
            phenotype_arcs.push(interner.intern(&phenotype.id));
        }
        if let Some(index) = self.processor().loaded_phenotypes() {
            for qt_id in index.quantitative_ids() {
                phenotype_arcs.push(interner.intern(qt_id));
            }
        }

        let chrom_slice = std::slice::from_ref(&chromosome_arc);
        for phenotype_arc in &phenotype_arcs {
            crate::error_ledger::record_chromosome_fanout(
                self.error_ledger.as_ref() as &crate::entities::GwasErrorRecorder,
                &sample_set_arc,
                phenotype_arc,
                chrom_slice,
                GwasErrorKind::EmptyAncestryIntersection,
                Some("Empty intersection of master, ancestry, and covariate-present samples"),
            );
        }
        Ok(())
    }

    /// Record `VariantQcDroppedAllInBlock` for every triplet covered by the
    /// block whose variants were entirely filtered out by the per-sample-set
    /// QC filter.
    pub(super) fn record_variant_qc_dropped_all_for_block(
        &self,
        sample_set_id: &str,
        chromosome: &str,
        binary_phenotype_ids: &[String],
        quantitative_phenotype_ids: Option<&std::collections::HashSet<String>>,
        all_quantitative_ids: &[String],
    ) {
        let interner = Arc::clone(&self.string_interner);
        let sample_set_arc = interner.intern(sample_set_id);
        let chromosome_arc = interner.intern(chromosome);
        let chrom_slice = std::slice::from_ref(&chromosome_arc);

        for phenotype_id in binary_phenotype_ids {
            let phenotype_arc = interner.intern(phenotype_id);
            crate::error_ledger::record_chromosome_fanout(
                self.error_ledger.as_ref() as &crate::entities::GwasErrorRecorder,
                &sample_set_arc,
                &phenotype_arc,
                chrom_slice,
                GwasErrorKind::VariantQcDroppedAllInBlock,
                Some("All variants in block failed sample-set variant QC"),
            );
        }

        let qt_ids_iter: Box<dyn Iterator<Item = &String>> = match quantitative_phenotype_ids {
            Some(set) => Box::new(set.iter()),
            None => Box::new(all_quantitative_ids.iter()),
        };
        let qt_ids_iter = qt_ids_iter.filter(|phenotype_id| {
            !self
                .processor()
                .is_pair_declined(sample_set_id, phenotype_id)
        });
        for phenotype_id in qt_ids_iter {
            let phenotype_arc = interner.intern(phenotype_id);
            crate::error_ledger::record_chromosome_fanout(
                self.error_ledger.as_ref() as &crate::entities::GwasErrorRecorder,
                &sample_set_arc,
                &phenotype_arc,
                chrom_slice,
                GwasErrorKind::VariantQcDroppedAllInBlock,
                Some("All variants in block failed sample-set variant QC"),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::streaming_runner::runner_tests::bitmap_runner;
    use crate::streaming_runner::select::ManifestSelection;

    /// The manifest lists remaining work only. A chromosome it omits for a
    /// listed set, and a sample set it omits entirely, both have every
    /// partition written.
    #[test]
    fn an_omitted_chromosome_or_sample_set_reads_as_complete() {
        let runner = bitmap_runner(1).with_work_manifest(
            [(
                "pop1".to_string(),
                [("chr1".to_string(), vec!["qt".to_string()])].into(),
            )]
            .into(),
        );
        assert!(runner
            .get_phenotypes_from_manifest("pop1", "chr1")
            .selects("qt"));
        for (sample_set, chrom) in [("pop1", "chr2"), ("pop2", "chr1")] {
            let selection = runner.get_phenotypes_from_manifest(sample_set, chrom);
            assert!(
                matches!(selection, ManifestSelection::Complete),
                "{sample_set}/{chrom}: {selection:?}"
            );
        }
    }

    /// Manifest keys and lookups share one canonical spelling: `X` and `XY`
    /// are both chromosome X, so either spelling reads both lists, and a
    /// contig without a canonical name keeps its own.
    #[test]
    fn manifest_lookups_canonicalize_chromosome_spellings() {
        let runner = bitmap_runner(1).with_work_manifest(
            [(
                "pop1".to_string(),
                [
                    ("X".to_string(), vec!["a".to_string()]),
                    ("XY".to_string(), vec!["b".to_string()]),
                    ("chrUn".to_string(), vec!["c".to_string()]),
                ]
                .into(),
            )]
            .into(),
        );
        let selected = |chrom: &str| -> Vec<&str> {
            ["a", "b", "c"]
                .into_iter()
                .filter(|id| {
                    runner
                        .get_phenotypes_from_manifest("pop1", chrom)
                        .selects(id)
                })
                .collect()
        };
        assert_eq!(selected("chrX"), ["a", "b"]);
        assert_eq!(selected("XY"), ["a", "b"]);
        assert_eq!(selected("chrUn"), ["c"]);
    }
}
