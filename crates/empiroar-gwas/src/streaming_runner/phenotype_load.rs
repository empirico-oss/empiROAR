//! Phenotype payload loading, null-model precompute, and slice reload.

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::sync::Arc;
use std::time::Instant;

use log::{debug, info, warn};

use empiroar_core::phenotype::PhenotypeBitmap;
use empiroar_repos::phenotype_repo::PhenotypeLoadResult;

use crate::case_count_gate::GatedBinaryPair;
use crate::entities::{GwasErrorKind, GwasErrorRecorder};

use super::block_index::CovariateDesign;
use super::StreamingGwasRunner;
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;

/// `MissingPhenotypeInput` details: the input has no such column, or the
/// column has no value for any listed sample.
const NOT_FOUND: &str = "Not found in phenotype input data";
const NO_VALUES: &str = "No sample has a value in phenotype input data";

impl StreamingGwasRunner {
    /// The binary phenotypes the `all_samples` warm-up fits: none when every
    /// configured set refits, else those not gated in every set and with a
    /// partition left to write.
    pub(super) fn phenotypes_for_all_samples_warmup(
        &self,
        binary: &[PhenotypeBitmap],
    ) -> Vec<PhenotypeBitmap> {
        if self.skips_all_samples_warmup() {
            return Vec::new();
        }
        let everywhere = self
            .case_count_skip_set
            .as_ref()
            .map(|skip| {
                skip.phenotypes_gated_in_every_sample_set(
                    self.sample_sets
                        .iter()
                        .map(|set| set.sample_set_id.as_str()),
                )
            })
            .unwrap_or_default();
        if everywhere.is_empty() && self.work_manifest.is_none() {
            return binary.to_vec();
        }
        binary
            .iter()
            .filter(|phenotype| {
                !everywhere.contains(phenotype.id.as_str())
                    && self.has_remaining_work("all_samples", &phenotype.id)
            })
            .cloned()
            .collect()
    }

    /// Decline a quantitative pair whose complete-sample count is below the
    /// configured floor, before residualization and before LOCO coverage.
    ///
    /// The count uses the same complete-sample rule as residualization:
    /// ancestry membership, a finite phenotype, and a finite covariate row.
    /// A pair at the floor is kept. A binary phenotype is not an input.
    pub(super) fn decline_quantitative_floor(
        &self,
        sample_set_id: &str,
        ancestry: &croaring::Bitmap,
        phenotype_ids: &[String],
    ) {
        if phenotype_ids.is_empty() {
            return;
        }
        let Some(index) = self.processor().loaded_phenotypes() else {
            return;
        };
        let floor = self.processor_config.min_qt_samples;
        let covariate_matrix = self.processor().covariates_or_intercept();
        for phenotype_id in phenotype_ids {
            let Some((values, missing)) = index.quantitative().get(phenotype_id) else {
                continue;
            };
            let mut observed = 0usize;
            ancestry.iter().for_each(|sample_idx| {
                let sample_idx = sample_idx as usize;
                if sample_idx < values.len()
                    && sample_idx < missing.len()
                    && !missing[sample_idx]
                    && values[sample_idx].is_finite()
                    && sample_idx < covariate_matrix.nrows()
                    && covariate_matrix
                        .row(sample_idx)
                        .iter()
                        .all(|value| value.is_finite())
                {
                    observed += 1;
                }
            });
            if observed < floor {
                self.processor().decline_quantitative_floor(
                    sample_set_id,
                    phenotype_id,
                    observed,
                    floor,
                );
            }
        }
    }

    /// One `quantitative_sample_floor` diagnostic per genetic chromosome.
    ///
    /// The runner ledger is the one that drains into the sidecar. The
    /// processor's recorder is still the no-op stand-in until the processor
    /// is built, so recording here is the same seam as the case-count gate.
    pub(super) fn record_quantitative_floor(
        &self,
        sample_set_id: &str,
        phenotype_id: &str,
        chromosomes: &[String],
        observed: usize,
        floor: usize,
    ) {
        if chromosomes.is_empty() {
            return;
        }
        let interner = Arc::clone(&self.string_interner);
        let chrom_arcs: Vec<Arc<str>> = chromosomes
            .iter()
            .map(|chromosome| interner.intern(chromosome))
            .collect();
        let observed = u32::try_from(observed).unwrap_or(u32::MAX);
        let floor = u32::try_from(floor).unwrap_or(u32::MAX);
        let payload = crate::entities::GwasErrorPayload::QuantitativeSampleFloor {
            n_complete: observed,
            min_qt_samples: floor,
        };
        let detail =
            empiroar_core::phenotype::QuantitativeSampleFloor::recorded_detail(floor, observed);
        crate::error_ledger::record_chromosome_fanout_with_payload(
            self.error_ledger.as_ref() as &crate::entities::GwasErrorRecorder,
            &interner.intern(sample_set_id),
            &interner.intern(phenotype_id),
            &chrom_arcs,
            GwasErrorKind::QuantitativeSampleFloor,
            &payload,
            Some(&detail),
        );
    }

    /// One warn per pair of `gated`, and one `insufficient_cases` diagnostic
    /// per genetic chromosome.
    fn record_case_count_diagnostics(&self, gated: &[GatedBinaryPair], chromosomes: &[Arc<str>]) {
        let interner = Arc::clone(&self.string_interner);
        for pair in gated {
            warn!("{}", pair.log_line());
            let payload = pair.payload();
            let detail = pair.detail();
            crate::error_ledger::record_chromosome_fanout_with_payload(
                self.error_ledger.as_ref() as &crate::entities::GwasErrorRecorder,
                &interner.intern(&pair.sample_set_id),
                &interner.intern(&pair.phenotype_id),
                chromosomes,
                GwasErrorKind::InsufficientCases,
                &payload,
                Some(&detail),
            );
        }
    }

    /// Seed the error ledger with the loaded slice's `(sample_set ×
    /// phenotype × chromosome)` triplets, then record the slice's
    /// diagnostics: the skip set's pairs not yet recorded as
    /// `insufficient_cases`, its quantitative floor declines, and the queued
    /// missing phenotype ids.
    ///
    /// With sample sets, the pre-LOCO gate counts every requested phenotype
    /// before the first slice loads, so the first planning records later
    /// slices' pairs too.
    ///
    /// Drain synthesises `NoResultsEmitted` for every planned unit that never
    /// emitted, so a triplet is planned only when this run will score it. A
    /// case-gated pair, a floor-declined quantitative pair, and a triplet the
    /// work manifest reports complete are not planned. A pair that the LOCO
    /// coverage filter later eliminates still resolves to `NoResultsEmitted`
    /// plus its cause record at drain time.
    ///
    /// Each slice plans only itself, after its load has gated and declined
    /// it, so a later slice's declined pair is a diagnostic and not also
    /// `no_results_emitted`.
    pub(super) fn plan_loaded_slice(&mut self, chromosomes: &std::collections::HashSet<String>) {
        let gated: Vec<GatedBinaryPair> = self
            .case_count_skip_set
            .as_mut()
            .map(|skip| skip.take_unrecorded().to_vec())
            .unwrap_or_default();
        let interner = Arc::clone(&self.string_interner);
        let chromosome_arcs: Vec<Arc<str>> =
            chromosomes.iter().map(|c| interner.intern(c)).collect();

        self.slice_partitions.clear();
        if let Some(index) = self.processor().loaded_phenotypes() {
            let mut planned: Vec<crate::entities::GwasWorkUnit> = Vec::new();
            for sample_set in &self.sample_sets {
                let sample_set_id = sample_set.sample_set_id.as_str();
                let sample_set_arc = interner.intern(sample_set_id);
                for phenotype_id in index.all_ids() {
                    if self.is_case_gated(sample_set_id, phenotype_id)
                        || self.is_quantitative_floor_declined(sample_set_id, phenotype_id)
                    {
                        continue;
                    }
                    let phenotype_arc = interner.intern(phenotype_id);
                    for chrom in &chromosome_arcs {
                        if !self
                            .get_phenotypes_from_manifest(sample_set_id, chrom)
                            .selects(phenotype_id)
                        {
                            continue;
                        }
                        planned.push(crate::entities::GwasWorkUnit::new(
                            Arc::clone(&sample_set_arc),
                            Arc::clone(&phenotype_arc),
                            Arc::clone(chrom),
                        ));
                    }
                }
            }
            for unit in &planned {
                self.slice_partitions
                    .entry(
                        empiroar_core::chromosome::canonical_or_given(&unit.chromosome)
                            .into_owned(),
                    )
                    .or_default()
                    .push((
                        Arc::clone(&unit.sample_set_id),
                        Arc::clone(&unit.phenotype_id),
                    ));
            }
            // Phenotype-major: a chromosome publishes each phenotype's
            // partitions in every sample set before the next phenotype's, so
            // a publication cut short leaves whole phenotypes published.
            for pairs in self.slice_partitions.values_mut() {
                pairs.sort_unstable_by(|(set_a, id_a), (set_b, id_b)| {
                    id_a.cmp(id_b).then_with(|| set_a.cmp(set_b))
                });
                pairs.dedup();
            }
            self.error_ledger.register_planned(planned);
        }
        self.record_case_count_diagnostics(&gated, &chromosome_arcs);
        self.record_quantitative_floor_diagnostics(&chromosome_arcs);
        self.fan_out_missing_phenotype_inputs(&chromosome_arcs);
    }

    /// Decline quantitative pairs below the configured floor before they are
    /// planned, so drain does not also synthesise `no_results_emitted`.
    pub(super) fn is_quantitative_floor_declined(
        &self,
        sample_set_id: &str,
        phenotype_id: &str,
    ) -> bool {
        self.processor()
            .is_pair_declined(sample_set_id, phenotype_id)
    }

    pub(super) fn record_quantitative_floor_diagnostics(&self, chromosomes: &[Arc<str>]) {
        if chromosomes.is_empty() {
            return;
        }
        let Some(index) = self.processor().loaded_phenotypes() else {
            return;
        };
        let chromosome_names: Vec<String> = chromosomes.iter().map(|c| c.to_string()).collect();
        for sample_set in &self.sample_sets {
            for phenotype_id in index.quantitative_ids() {
                let Some((observed, floor)) = self
                    .processor()
                    .quantitative_floor_count(&sample_set.sample_set_id, phenotype_id)
                else {
                    continue;
                };
                self.record_quantitative_floor(
                    &sample_set.sample_set_id,
                    phenotype_id,
                    &chromosome_names,
                    observed as usize,
                    floor as usize,
                );
            }
        }
    }

    /// Queue requested ids the load did not return, for
    /// [`Self::fan_out_missing_phenotype_inputs`].
    pub(super) fn note_missing_phenotype_inputs<V>(
        &self,
        requested: &[String],
        binary: &[PhenotypeBitmap],
        quantitative: &HashMap<String, V>,
    ) {
        let loaded_binary: HashSet<&str> = binary.iter().map(|p| p.id.as_str()).collect();
        for phenotype_id in requested {
            if !loaded_binary.contains(phenotype_id.as_str())
                && !quantitative.contains_key(phenotype_id)
            {
                warn!(
                    "Skipping phenotype '{}': not found in phenotype input data",
                    phenotype_id
                );
                self.missing_phenotype_input_ids
                    .lock()
                    .unwrap()
                    .push((phenotype_id.clone(), NOT_FOUND));
            }
        }
    }

    /// Remove loaded phenotypes that no listed sample has a value for, and
    /// queue them for [`Self::fan_out_missing_phenotype_inputs`]: there is
    /// nothing to test, so no null model is fitted and no genotype block is
    /// read for them.
    fn take_unobserved_phenotypes(&self, load: &mut PhenotypeLoadResult) {
        let n_samples = self.phenotype_repository.get_original_sample_ids().len();
        let unobserved = load.take_unobserved(n_samples);
        let mut queue = self.missing_phenotype_input_ids.lock().unwrap();
        for id in unobserved {
            warn!("Skipping phenotype '{id}': no sample has a value");
            queue.push((id, NO_VALUES));
        }
    }

    /// Record queued missing ids as `MissingPhenotypeInput` across every
    /// `(sample_set, chromosome)`. Drains the queue, so a later slice reports
    /// only its own missing ids.
    pub(super) fn fan_out_missing_phenotype_inputs(&self, chromosome_arcs: &[Arc<str>]) {
        let missing = std::mem::take(&mut *self.missing_phenotype_input_ids.lock().unwrap());
        if missing.is_empty() {
            return;
        }
        let interner = Arc::clone(&self.string_interner);
        for (phenotype_id, detail) in &missing {
            let phenotype_arc = interner.intern(phenotype_id);
            for sample_set in &self.sample_sets {
                let sample_set_arc = interner.intern(&sample_set.sample_set_id);
                crate::error_ledger::record_chromosome_fanout(
                    self.error_ledger.as_ref() as &crate::entities::GwasErrorRecorder,
                    &sample_set_arc,
                    &phenotype_arc,
                    chromosome_arcs,
                    GwasErrorKind::MissingPhenotypeInput,
                    Some(detail),
                );
            }
        }
    }

    /// Load phenotype payloads for `ids` from the repository, honouring the
    /// explicit trait type when one was given and auto-detecting otherwise.
    ///
    /// The single loading rule for both the initial precompute and each
    /// explicit phenotype batch.
    pub(super) fn load_phenotype_payloads(
        &self,
        ids: &[String],
    ) -> Result<empiroar_repos::phenotype_repo::PhenotypeLoadResult, Box<dyn Error>> {
        match &self.explicit_trait_type {
            Some(explicit_type) => {
                info!("Using explicit trait type from CLI: {:?}", explicit_type)
            }
            None => info!(
                "Processing {} phenotypes with automatic trait type detection",
                ids.len()
            ),
        }
        empiroar_repos::phenotype_repo::load_phenotypes(
            self.phenotype_repository.as_ref(),
            ids,
            self.explicit_trait_type.as_ref(),
        )
    }

    /// The phenotype ids the run scores: the requested list, or every
    /// phenotype the schema names (schema-only discovery, no data load).
    pub(super) fn requested_phenotype_ids(&self) -> Result<Vec<String>, Box<dyn Error>> {
        match &self.phenotype_ids_filter {
            Some(phenotype_ids) => Ok(phenotype_ids.clone()),
            None => self.phenotype_repository.get_available_phenotype_ids(),
        }
    }

    /// Load one phenotype slice into the processor, replacing the previous
    /// slice, then gate it and fit its warm-up null models. The first load
    /// builds the processor around the slice. A scored predecessor's caches
    /// and payloads are already released by `finish_slice`; a predecessor
    /// that loaded nothing was not torn down, and its empty index is
    /// replaced here.
    pub(super) fn load_phenotype_slice(&mut self, ids: &[String]) -> Result<(), Box<dyn Error>> {
        if ids.is_empty() {
            warn!("No phenotypes found to process");
            return Ok(());
        }
        let start_time = Instant::now();
        #[cfg(test)]
        slice_load_spy::before_load(self.vectorized_processor.as_ref());
        // A load queues its own missing ids; an earlier load of other ids
        // that was never planned does not report them.
        self.missing_phenotype_input_ids.lock().unwrap().clear();
        let mut load = self.load_phenotype_payloads(ids)?;
        self.note_missing_phenotype_inputs(
            ids,
            &load.binary_phenotypes,
            &load.quantitative_phenotypes,
        );
        self.take_unobserved_phenotypes(&mut load);
        let PhenotypeLoadResult {
            trait_types,
            binary_phenotypes,
            quantitative_phenotypes,
        } = load;
        for (phenotype_id, trait_type) in &trait_types {
            match trait_type {
                empiroar_repos::phenotype_repo::PhenotypeType::Binary => {
                    info!("   {phenotype_id}: Binary trait (will use logistic regression)");
                }
                empiroar_repos::phenotype_repo::PhenotypeType::Quantitative => {
                    info!("   {phenotype_id}: Quantitative trait (will use linear regression)");
                }
                empiroar_repos::phenotype_repo::PhenotypeType::Detect => {
                    warn!(
                        "   {phenotype_id}: Unresolved detection result - treating as binary (fallback)"
                    );
                }
            }
        }
        info!(
            "Loaded {} binary + {} quantitative phenotypes",
            binary_phenotypes.len(),
            quantitative_phenotypes.len()
        );

        // Align quantitative traits to the master sample index. The
        // residualization itself happens lazily per ancestry inside the
        // processor; here we only produce the aligned values that the index
        // will own.
        let aligned_quantitative = if quantitative_phenotypes.is_empty() {
            crate::vectorized_batch_processor::AlignedQuantitative::new()
        } else {
            let original_sample_ids = self.phenotype_repository.get_original_sample_ids();
            crate::vectorized_batch_processor::quantitative::align_quantitative_phenotypes(
                self.master_sample_ids.as_slice(),
                &quantitative_phenotypes,
                original_sample_ids,
            )?
        };
        let bt_count = binary_phenotypes.len();
        let qt_count = aligned_quantitative.len();
        let index = crate::vectorized_batch_processor::LoadedPhenotypeIndex::new(
            binary_phenotypes,
            aligned_quantitative,
            trait_types,
        );
        let built = match self.vectorized_processor.as_mut() {
            Some(processor) => {
                processor.replace_loaded_phenotypes(index);
                false
            }
            None => {
                self.build_processor(index)?;
                true
            }
        };
        let binary = self
            .processor()
            .loaded_phenotypes()
            .map(|index| index.binary())
            .unwrap_or_default();

        // The multi-ancestry load already counted on the complete-covariate
        // mask and dropped gated pairs from the offset search. Recounting
        // the first slice on the processor mask can put one of those pairs
        // back, and the coverage filter then records `loco_skip` for a pair
        // the load already declined. Keep that decision. A run with no
        // pre-LOCO count (no sample sets) still counts here, before the
        // warm-up fit. A later slice recounts itself only: the previous
        // slice's pairs are already planned and recorded, and replacing the
        // set would drop them from the selector.
        if !built || self.case_count_skip_set.is_none() {
            self.compute_case_count_skip_set(&binary);
        }
        let quantitative_ids: Vec<String> = self
            .processor()
            .loaded_phenotypes()
            .map(|index| index.quantitative_ids().map(str::to_owned).collect())
            .unwrap_or_default();
        // Decline below-floor quantitative pairs before planning, so drain
        // does not synthesise `no_results_emitted` for a pair that already
        // has a `quantitative_sample_floor` diagnostic.
        for sample_set in &self.sample_sets {
            self.decline_quantitative_floor(
                &sample_set.sample_set_id,
                &sample_set.samples,
                &quantitative_ids,
            );
        }

        // The warm-up input already excludes phenotypes the gate declined
        // in every configured sample set.
        let binary_for_warmup = self.phenotypes_for_all_samples_warmup(&binary);
        if !binary_for_warmup.is_empty() {
            info!("Precomputing binary trait null models using logistic regression");
            self.processor()
                .precompute_null_models(&binary_for_warmup)?;
        }

        if qt_count > 0 && bt_count > 0 {
            warn!("Mixed trait types detected - main processing pipeline needs updates for QT statistical tests");
        }
        info!(
            "Loaded and precomputed null models for {} phenotypes in {:.2?} ({} binary, {} quantitative)",
            bt_count + qt_count,
            start_time.elapsed(),
            bt_count,
            qt_count,
        );
        #[cfg(test)]
        slice_load_spy::loaded(self.processor());
        Ok(())
    }

    /// Build the processor around the first slice's `index`. This is the
    /// lifecycle transition point: setup-phase state (LOCO source,
    /// covariates) is consumed; the processor becomes `Some` and only its
    /// loaded slice changes thereafter.
    fn build_processor(
        &mut self,
        index: crate::vectorized_batch_processor::LoadedPhenotypeIndex,
    ) -> Result<(), Box<dyn Error>> {
        // Load covariates (if provided) so the design matrix is ready to feed
        // into the builder below. The runner's `master_sample_ids` field is the
        // source of truth for alignment; the processor doesn't exist yet.
        let covariate_design: Option<CovariateDesign> =
            if let Some(ref cov_repo) = self.covariate_repository {
                let df = cov_repo.get_aligned_covariates(self.master_sample_ids.as_slice())?;
                Some(super::block_index::dataframe_to_design_matrix(
                    &df,
                    self.master_sample_ids.as_slice(),
                    &self.sample_id_column,
                    self.complete_covariate_mask.as_ref(),
                )?)
            } else {
                None
            };
        let recorder: Arc<GwasErrorRecorder> = self.error_ledger.clone();
        let mut builder = crate::vectorized_batch_processor::VectorizedBatchProcessorBuilder::new(
            (*self.master_sample_ids).clone(),
            self.processor_config.clone(),
            recorder,
            self.genotype_coding,
        )
        .with_string_interner(Arc::clone(&self.string_interner))
        .with_loaded_phenotypes(index);
        if let Some(source) = self.loco_source.as_ref() {
            info!("Integrating LOCO offsets into vectorized processor");
            builder = builder.with_loco_source(Arc::clone(source));
        }
        if let Some(design) = covariate_design {
            builder = builder
                .with_covariates(design.matrix, design.present)
                .with_covariate_column_names(design.column_names);
        }
        self.vectorized_processor = Some(builder.build()?);
        Ok(())
    }

    /// Run GWAS with multi-ancestry processing
    ///
    /// This method processes multiple sample sets (ancestries) efficiently by:
    /// 1. Loading variants once into memory
    /// 2. Iterating over each sample set using the same variant data
    /// 3. Using optimized bitmap operations for sample filtering
    /// 4. Preserving all existing optimizations (vectorization, parallelization)
    ///
    /// Discover what chromosomes actually have genetic data and are targeted for analysis.
    /// This prevents computing unnecessary null models for chromosomes without data
    /// or chromosomes that are not in the target filter.
    pub(super) fn discover_genetic_data_chromosomes(
        &self,
    ) -> Result<std::collections::HashSet<String>, Box<dyn Error>> {
        use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;

        // For ParquetGenotypeRepository, we have complete chromosome metadata
        if let Some(parquet_repo) = self
            .genotype_repository
            .as_any()
            .downcast_ref::<ParquetGenotypeRepository>()
        {
            // Get chromosomes from file mappings (complete list)
            let mut chromosomes = std::collections::HashSet::new();
            for mapping in &parquet_repo.metadata.file_mappings {
                chromosomes.insert(mapping.chrom.clone());
            }

            // Apply target chromosome filter with validation (we have complete metadata)
            if let Some(ref target_chrs) = self.target_chromosomes {
                if chromosomes.is_empty() {
                    return Err("No genetic data found in parquet metadata".into());
                }

                let target_set: std::collections::HashSet<String> =
                    target_chrs.iter().cloned().collect();
                let filtered: std::collections::HashSet<String> =
                    chromosomes.intersection(&target_set).cloned().collect();

                if filtered.is_empty() {
                    return Err(format!(
                        "Target chromosomes {:?} not found in genetic data. Available chromosomes: {:?}",
                        target_chrs, chromosomes
                    ).into());
                }

                return Ok(filtered);
            }

            return Ok(chromosomes);
        }

        // Fallback path: non-parquet repositories
        // If target chromosomes are specified, trust them (we can't reliably validate by sampling)
        if let Some(ref target_chrs) = self.target_chromosomes {
            info!(
                "Using user-specified target chromosomes (fallback mode): {:?}",
                target_chrs
            );
            return Ok(target_chrs.iter().cloned().collect());
        }

        // No target specified: sample to discover chromosomes
        debug!("Using fallback chromosome discovery by sampling variants");
        let mut chromosomes = std::collections::HashSet::new();
        let sample_stream = self.genotype_repository.stream_variants(100, None)?;

        for chunk_result in sample_stream.take(5) {
            let variant_chunk = chunk_result?;
            for variant in variant_chunk {
                if let Some(chromosome) =
                    empiroar_core::chromosome::from_variant_id(&variant.variant_id)
                {
                    chromosomes.insert(chromosome.into_owned());
                }

                if chromosomes.len() >= 25 {
                    break;
                }
            }
        }

        Ok(chromosomes)
    }

    pub(super) fn resolve_effective_target_chromosomes(
        &self,
        selection_plan: &VariantSelectionPlan,
        available_chromosomes: &HashSet<String>,
    ) -> Result<Option<HashSet<String>>, Box<dyn Error>> {
        let Some(requested) = selection_plan.requested_chromosomes() else {
            return Ok(None);
        };
        if requested.is_empty() {
            return Err("No chromosomes remain after intersecting active variant filters".into());
        }
        let effective: HashSet<String> = requested
            .intersection(available_chromosomes)
            .cloned()
            .collect();
        if effective.is_empty() {
            return Err(format!(
                "Requested chromosomes {:?} not found in genetic data. Available chromosomes: {:?}",
                requested, available_chromosomes
            )
            .into());
        }
        Ok(Some(effective))
    }
}

/// Lifetime-test record of this thread's slice loads.
#[cfg(test)]
pub(crate) mod slice_load_spy {
    use std::cell::RefCell;
    use std::sync::Weak;

    use empiroar_core::phenotype::PhenotypeBitmap;

    use crate::vectorized_batch_processor::{SliceCacheCounts, VectorizedBatchProcessor};

    /// Whether one slice's loaded payloads are alive.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) struct Alive {
        pub(crate) binary: bool,
        pub(crate) quantitative: bool,
    }

    impl Alive {
        pub(crate) const DEAD: Self = Self {
            binary: false,
            quantitative: false,
        };
        pub(crate) const LIVE: Self = Self {
            binary: true,
            quantitative: true,
        };
    }

    /// The state a slice load starts from.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct LoadStart {
        /// Every earlier slice's payloads.
        pub(crate) earlier: Vec<Alive>,
        pub(crate) null_models: usize,
        /// Sample sets the LOCO fit plan holds.
        pub(crate) loco_planned_sets: usize,
        pub(crate) slice_caches: SliceCacheCounts,
    }

    #[derive(Default)]
    pub(crate) struct SliceLoads {
        payloads: Vec<(Weak<Vec<PhenotypeBitmap>>, Weak<()>)>,
        pub(crate) starts: Vec<LoadStart>,
        /// The processor's null-model count at the end of each load, after
        /// the warm-up fits.
        pub(crate) warmed_up: Vec<usize>,
    }

    impl SliceLoads {
        /// Every loaded slice's payloads now.
        pub(crate) fn alive(&self) -> Vec<Alive> {
            self.payloads
                .iter()
                .map(|(binary, quantitative)| Alive {
                    binary: binary.strong_count() > 0,
                    quantitative: quantitative.strong_count() > 0,
                })
                .collect()
        }
    }

    thread_local! {
        static LOADS: RefCell<SliceLoads> = RefCell::new(SliceLoads::default());
    }

    pub(super) fn before_load(processor: Option<&VectorizedBatchProcessor>) {
        LOADS.with(|loads| {
            let mut loads = loads.borrow_mut();
            let start = LoadStart {
                earlier: loads.alive(),
                null_models: processor.map_or(0, |p| p.null_model_count_for_test()),
                loco_planned_sets: processor.map_or(0, |p| p.loco_planned_set_count_for_test()),
                slice_caches: processor
                    .map(|p| p.slice_cache_counts_for_test())
                    .unwrap_or_default(),
            };
            loads.starts.push(start);
        });
    }

    pub(super) fn loaded(processor: &VectorizedBatchProcessor) {
        LOADS.with(|loads| {
            let mut loads = loads.borrow_mut();
            if let Some(index) = processor.loaded_phenotypes() {
                loads.payloads.push(index.payload_handles());
            }
            loads.warmed_up.push(processor.null_model_count_for_test());
        });
    }

    /// This thread's record so far, which starts a new one.
    pub(crate) fn take() -> SliceLoads {
        LOADS.with(|loads| std::mem::take(&mut *loads.borrow_mut()))
    }
}
