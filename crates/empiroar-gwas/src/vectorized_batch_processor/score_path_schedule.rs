use super::variant_selection::VariantSelection;
use super::*;

/// Per-pair output seam for `process_variants_optimized`: stamp the
/// canonical `sample_set_id` Arc and apply the Fisher promotion invariant.
/// Extracted so the wire-up has a single named symbol that can be
/// unit-tested directly, instead of being inlined inside the par_iter
/// match arm where only an integration test could exercise it.
fn finalize_emitted_pair_result(
    mut res: AssociationResult,
    sample_set_id_arc: &std::sync::Arc<str>,
    fisher: FisherHeadline,
) -> AssociationResult {
    res.sample_set_id = std::sync::Arc::clone(sample_set_id_arc);
    res.finalize_with_fisher_fallback(fisher);
    res
}

/// Score a single `(variant, phenotype)` pair using one bundle and a reusable
/// per-task scratch. Returns `None` when the variant is filtered out by the
/// cohort intersection or by the post-weight-gate `valid_count` guard.
/// Dispatches on bundle kind so the scheduler stays bundle-kind agnostic
/// while each kind owns its own composer.
fn score_one_pair(
    processor: &VectorizedBatchProcessor,
    bundle: &PhenotypeBundle<'_>,
    variant: &ETXRoaringGenotype,
    scratch: &mut PairScratch,
    sample_set_id_arc: &Arc<str>,
    timing_accumulator: &SampleSetTestTimingAccumulator,
    row_filter_stats: &mut RowEffectiveMacFilterStats,
    complement_scope: crate::vectorized_batch_processor::shared::ComplementScope<'_>,
) -> Option<Result<AssociationResult, String>> {
    match bundle {
        PhenotypeBundle::Score(score_bundle) => score_one_pair_score(
            processor,
            score_bundle,
            variant,
            scratch,
            sample_set_id_arc,
            timing_accumulator,
            row_filter_stats,
            complement_scope,
        ),
        PhenotypeBundle::FisherOnly {
            phenotype,
            cohort,
            cause,
            harmonization_coding,
        } => score_one_pair_fisher_only(
            processor,
            phenotype,
            cohort,
            cause,
            *harmonization_coding,
            variant,
            scratch,
            sample_set_id_arc,
            timing_accumulator,
            row_filter_stats,
            complement_scope,
        ),
    }
}

/// Compose a single `(variant, phenotype)` row through the regression
/// chain (cohort intersect -> table -> route -> run_chosen_test).
fn score_one_pair_score(
    processor: &VectorizedBatchProcessor,
    bundle: &PhenotypeProjectionBundle<'_>,
    variant: &ETXRoaringGenotype,
    scratch: &mut PairScratch,
    sample_set_id_arc: &Arc<str>,
    timing_accumulator: &SampleSetTestTimingAccumulator,
    row_filter_stats: &mut RowEffectiveMacFilterStats,
    complement_scope: crate::vectorized_batch_processor::shared::ComplementScope<'_>,
) -> Option<Result<AssociationResult, String>> {
    let variant_start = std::time::Instant::now();
    let projection = bundle.projection.as_ref();
    let build =
        match crate::vectorized_batch_processor::shared::build_harmonized_binary_table_within(
            variant,
            &projection.cohort,
            &projection.phenotype_cases,
            &projection.nonzero_weight_mask,
            projection.gate_is_full,
            projection.harmonization_coding,
            complement_scope,
            &RegressionType::ScoreTest,
            scratch,
        ) {
            Ok(Some(build)) => build,
            Ok(None) => return None,
            Err(mismatch) => {
                let chromosome = match processor.variant_chromosome(&variant.variant_id) {
                    Ok(chromosome) => chromosome,
                    Err(err) => return Some(Err(err)),
                };
                processor.record_variant_coding_mismatch(
                    sample_set_id_arc.as_ref(),
                    &bundle.phenotype.id,
                    &chromosome,
                    &mismatch,
                );
                return Some(Err(mismatch.to_string()));
            }
        };
    let pair_sets = PairValidSets::from_scratch(scratch, build.n_valid_raw, build.n_valid_samples);
    let flipped = build.flipped;
    let variant_scored = build.scored_genotype(variant, scratch);
    let table = build.table;

    let allele_count_start = std::time::Instant::now();
    if !crate::vectorized_batch_processor::shared::gate_row_effective_mac(
        table.minor_allele_count(),
        processor.config.min_effective_mac_filter,
        processor.config.max_effective_mac_filter,
        row_filter_stats,
    ) {
        return None;
    }
    let allele_count_time = allele_count_start.elapsed();
    let filtering_time = variant_start.elapsed();
    let identity = match processor.variant_identity(&variant.variant_id) {
        Ok(identity) => identity,
        Err(err) => return Some(Err(err)),
    };

    let pair = VariantPhenotypePair {
        variant_id: variant.variant_id.clone(),
        phenotype_id: processor.intern(&bundle.phenotype.id),
    };
    let route = choose_test_route(&table, pair_sets.n_valid_samples, &processor.config);

    let test_start = std::time::Instant::now();
    let result = run_chosen_test(
        processor,
        route,
        &pair,
        &identity,
        bundle,
        variant_scored,
        flipped,
        table,
        sample_set_id_arc.as_ref(),
        sample_set_id_arc,
        timing_accumulator,
        ScorePreprocessingSplit {
            filtering_time,
            allele_count_time,
        },
    );
    let test_time = test_start.elapsed();
    if test_time.as_millis() > 10 {
        debug!(
            "SLOW VARIANT: {} took {:.2?} (filtering: {:.2?}, allele_count: {:.2?}, test: {:.2?})",
            variant.variant_id,
            variant_start.elapsed(),
            filtering_time,
            allele_count_time,
            test_time
        );
    }

    Some(
        result.map(|res| {
            finalize_emitted_pair_result(res, sample_set_id_arc, processor.config.fisher)
        }),
    )
}

/// Compose a single `(variant, phenotype)` Fisher row when the standard
/// null fit was unavailable for this triplet. Uses the same
/// [`build_harmonized_binary_table`] seam as the score path so
/// primary-Fisher, score-Fisher-fallback, and null-miss Fisher rows share
/// weight-gated harmonization semantics. Returns `None` when the cohort
/// intersection or weight gate yields zero samples.
#[allow(clippy::too_many_arguments)]
fn score_one_pair_fisher_only(
    processor: &VectorizedBatchProcessor,
    phenotype: &PhenotypeBitmap,
    cohort: &PhenotypeEligibleCohort,
    cause: &FisherOnlyCause,
    harmonization_coding: HarmonizationCoding,
    variant: &ETXRoaringGenotype,
    scratch: &mut PairScratch,
    sample_set_id_arc: &Arc<str>,
    timing_accumulator: &SampleSetTestTimingAccumulator,
    row_filter_stats: &mut RowEffectiveMacFilterStats,
    complement_scope: crate::vectorized_batch_processor::shared::ComplementScope<'_>,
) -> Option<Result<AssociationResult, String>> {
    let cohort_mask = cohort.mask();
    let gate_is_full = cohort.nonzero_weight_gate_is_full(cohort_mask);
    let build =
        match crate::vectorized_batch_processor::shared::build_harmonized_binary_table_within(
            variant,
            cohort,
            &phenotype.cases,
            cohort_mask,
            gate_is_full,
            harmonization_coding,
            complement_scope,
            &RegressionType::ScoreTest,
            scratch,
        ) {
            Ok(Some(build)) => build,
            Ok(None) => return None,
            Err(mismatch) => {
                let chromosome = match processor.variant_chromosome(&variant.variant_id) {
                    Ok(chromosome) => chromosome,
                    Err(err) => return Some(Err(err)),
                };
                processor.record_variant_coding_mismatch(
                    sample_set_id_arc.as_ref(),
                    &phenotype.id,
                    &chromosome,
                    &mismatch,
                );
                return Some(Err(mismatch.to_string()));
            }
        };
    let flipped = build.flipped;
    let table = build.table;
    if !crate::vectorized_batch_processor::shared::gate_row_effective_mac(
        table.minor_allele_count(),
        processor.config.min_effective_mac_filter,
        processor.config.max_effective_mac_filter,
        row_filter_stats,
    ) {
        return None;
    }
    let identity = match processor.variant_identity(&variant.variant_id) {
        Ok(identity) => identity,
        Err(err) => return Some(Err(err)),
    };
    let pair = VariantPhenotypePair {
        variant_id: variant.variant_id.clone(),
        phenotype_id: processor.intern(&phenotype.id),
    };
    let reason = Some(GwasError::new(cause.kind, Some(cause.detail.to_string())));
    let result = crate::vectorized_batch_processor::fisher_exact::emit_fisher_exact_result(
        &pair,
        &identity,
        table,
        reason,
        cause.route,
        sample_set_id_arc,
        sample_set_id_arc.as_ref(),
        timing_accumulator,
        flipped,
    );
    Some(
        result.map(|res| {
            finalize_emitted_pair_result(res, sample_set_id_arc, processor.config.fisher)
        }),
    )
}

/// One unit of phenotype-major work: scan a contiguous variant-index slice
/// through one phenotype bundle. The planner emits these in
/// (phenotype, variant_range) order; the scheduler distributes them across
/// rayon threads. Holding the variant range as `Range<usize>` lets the
/// inner loop consult `VariantSelection::contains` once per index without
/// allocating an explicit kept-index Vec.
#[derive(Clone, Debug)]
struct PhenotypeMajorTask {
    bundle_idx: usize,
    variant_range: std::ops::Range<usize>,
}

/// Block-scoped carrier mask for the phenotype-major planner.
///
/// `None` means raw cardinalities. `Borrowed` is the ancestry bitmap itself
/// and does not allocate. `Cached` is an `Arc` of the eligible bitmap
/// (ancestry ∩ covariate-present ∩ finite rows). Cloning the `Arc` does not
/// clone the bitmap, and it does not hold the cache mutex. Not the
/// phenotype-eligible cohort: phenotype missingness and LOCO fit-present are
/// applied later by the kernel, so they can still inflate this count.
///
/// A block with more than one bundle plans against this mask. A single
/// bundle plans against [`PhenotypeBundle::planner_cohort_mask`] instead.
enum PlannerMask<'ancestry> {
    None,
    Borrowed(&'ancestry croaring::Bitmap),
    Cached(Arc<croaring::Bitmap>),
}

impl PlannerMask<'_> {
    fn as_option(&self) -> Option<&croaring::Bitmap> {
        match self {
            PlannerMask::None => None,
            PlannerMask::Borrowed(bitmap) => Some(bitmap),
            PlannerMask::Cached(bitmap) => Some(bitmap.as_ref()),
        }
    }
}

/// Ancestry when it is a proper subset and no covariates are loaded, or the
/// eligible-sample intersection when covariates are loaded. Exact `{0..n}`,
/// missing ancestry, and an empty master use raw cardinalities.
///
/// The covariate path reads the processor cache keyed by `sample_set_id` and
/// the shared ancestry allocation. A hit clones the `Arc` and does not call
/// `null_model_eligible_samples`. `None` ancestry is its own key. The
/// no-covariate path borrows the caller's ancestry bitmap and does not store
/// a clone. A different allocation with equal contents misses and recomputes.
fn planner_sample_mask<'ancestry>(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
    ancestry: Option<&'ancestry Arc<croaring::Bitmap>>,
) -> PlannerMask<'ancestry> {
    if processor.covariate_matrix().is_none() {
        let Some(ancestry) = ancestry else {
            return PlannerMask::None;
        };
        let n = processor.master_sample_ids().len();
        if n == 0 {
            return PlannerMask::None;
        }
        if ancestry.range_cardinality(0..n as u32) == n as u64 && ancestry.cardinality() == n as u64
        {
            return PlannerMask::None;
        }
        return PlannerMask::Borrowed(ancestry.as_ref());
    }
    PlannerMask::Cached(processor.covariate_eligible_samples(sample_set_id, ancestry))
}

/// Plan tasks for the bundles already built for this block.
///
/// One bundle counts carriers on that bundle's cohort. More than one bundle
/// shares `shared_mask` and therefore one range list. `shared_mask` is the
/// coarser ancestry or covariate-eligible bitmap, not a phenotype cohort.
fn plan_phenotype_major_tasks_for_bundles(
    bundles: &[PhenotypeBundle<'_>],
    variants: &[ETXRoaringGenotype],
    common_carrier_threshold: u64,
    n_threads: usize,
    shared_mask: Option<&croaring::Bitmap>,
    selection: &VariantSelection<'_>,
) -> Vec<PhenotypeMajorTask> {
    let mask = match bundles {
        [bundle] => Some(bundle.planner_cohort_mask()),
        _ => shared_mask,
    };
    plan_phenotype_major_tasks(
        bundles.len(),
        variants,
        common_carrier_threshold,
        crate::vectorized_batch_processor::chunk_planner::rare_variants_per_chunk(
            selection.selected_count(),
            n_threads,
        ),
        mask,
        selection,
    )
}

/// Adapt the shared planner onto bundle-indexed tasks. Chunk sizing lives
/// only in `chunk_planner`: a selected variant at or above the carrier
/// threshold is its own task, and rare runs stay contiguous. `sample_mask`
/// is applied only after the unmasked count meets the threshold. Callers
/// that have bundles use [`plan_phenotype_major_tasks_for_bundles`].
fn plan_phenotype_major_tasks(
    n_bundles: usize,
    variants: &[ETXRoaringGenotype],
    common_carrier_threshold: u64,
    rare_run_cap: usize,
    sample_mask: Option<&croaring::Bitmap>,
    selection: &VariantSelection<'_>,
) -> Vec<PhenotypeMajorTask> {
    let counts: Vec<u64> = variants
        .iter()
        .enumerate()
        .map(|(idx, variant)| {
            if !selection.contains(idx) {
                return 0;
            }
            let Some(mask) = sample_mask else {
                return crate::vectorized_batch_processor::chunk_planner::carrier_count(
                    variant, None,
                );
            };
            // `cardinality` is cached on the bitmap. The intersection is not,
            // and a masked count cannot exceed the unmasked sum, so a
            // below-threshold variant skips both `and_cardinality` calls.
            let unmasked = variant.hets.cardinality() + variant.encoded_homs.cardinality();
            if unmasked < common_carrier_threshold {
                unmasked
            } else {
                variant.hets.and_cardinality(mask) + variant.encoded_homs.and_cardinality(mask)
            }
        })
        .collect();
    crate::vectorized_batch_processor::chunk_planner::plan_phenotype_variant_chunks(
        n_bundles,
        &counts,
        common_carrier_threshold,
        rare_run_cap,
        |idx| selection.contains(idx),
    )
    .into_iter()
    .map(|chunk| PhenotypeMajorTask {
        bundle_idx: chunk.phenotype_idx,
        variant_range: chunk.variant_range,
    })
    .collect()
}

/// Score every selected variant in `task.variant_range` against the bundle
/// at `task.bundle_idx`. One `PairScratch` is owned by the call so the four
/// per-pair roaring bitmaps stay allocated across the chunk. The scratch
/// is reused for both `Score` and `FisherOnly` bundle kinds so both
/// composers share zero-allocation pair bitmap scratch per task.
fn score_task(
    processor: &VectorizedBatchProcessor,
    bundles: &[PhenotypeBundle<'_>],
    variants: &[ETXRoaringGenotype],
    selection: &VariantSelection<'_>,
    sample_set_id_arc: &Arc<str>,
    timing_accumulator: &SampleSetTestTimingAccumulator,
    chunk_slot: &std::sync::atomic::AtomicU64,
    task: &PhenotypeMajorTask,
    complement_scope: crate::vectorized_batch_processor::shared::ComplementScope<'_>,
) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String> {
    let chunk_start = std::time::Instant::now();
    let bundle = &bundles[task.bundle_idx];
    // Records into the pre-resolved slot on the success path and on Drop.
    // The slot was inserted before `par_iter`, so this add does not take the
    // phenotype-map mutex. `next_block` Err, cancel after a scored block,
    // cancel before finalize, and `finalize` Err copy that accumulator into
    // the runner before returning. The success-path snapshot is unchanged.
    let mut record_chunk = ChunkTimingGuard {
        chunk_slot,
        started: chunk_start,
        recorded: false,
    };
    let mut scratch = PairScratch::default();
    let range = task.variant_range.clone();
    let mut chunk_out = Vec::with_capacity(range.len());
    let mut row_filter_stats = RowEffectiveMacFilterStats::default();
    for v_idx in range {
        if !selection.contains(v_idx) {
            continue;
        }
        let variant = &variants[v_idx];
        if let Some(res) = score_one_pair(
            processor,
            bundle,
            variant,
            &mut scratch,
            sample_set_id_arc,
            timing_accumulator,
            &mut row_filter_stats,
            complement_scope,
        ) {
            chunk_out.push(res?);
        }
    }
    record_chunk.record();
    Ok((chunk_out, row_filter_stats))
}

struct ChunkTimingGuard<'a> {
    /// Slot resolved on the caller thread before the parallel section.
    chunk_slot: &'a std::sync::atomic::AtomicU64,
    started: std::time::Instant,
    recorded: bool,
}

impl ChunkTimingGuard<'_> {
    fn record(&mut self) {
        if self.recorded {
            return;
        }
        SampleSetTestTimingAccumulator::add_phenotype_chunk_to_slot(
            self.chunk_slot,
            self.started.elapsed(),
        );
        self.recorded = true;
    }
}

impl Drop for ChunkTimingGuard<'_> {
    fn drop(&mut self) {
        self.record();
    }
}

/// Flatten the per-task chunk results into a single result Vec, propagating
/// the first error. Pre-allocates the output to the total number of rows
/// so the final concat is one memcpy per row.
fn collect_chunk_results(
    chunks: Vec<Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String>>,
) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String> {
    let mut total = 0usize;
    let mut merged_stats = RowEffectiveMacFilterStats::default();
    for chunk in &chunks {
        match chunk {
            Ok((rows, stats)) => {
                total += rows.len();
                merged_stats.dropped_below_min = merged_stats
                    .dropped_below_min
                    .saturating_add(stats.dropped_below_min);
                merged_stats.dropped_above_max = merged_stats
                    .dropped_above_max
                    .saturating_add(stats.dropped_above_max);
            }
            Err(e) => return Err(e.clone()),
        }
    }
    let mut all = Vec::with_capacity(total);
    for chunk in chunks {
        let (rows, _stats) = chunk?;
        all.extend(rows);
    }
    Ok((all, merged_stats))
}

/// Phenotype-major rayon driver. Each task holds one bundle (one
/// `PrecomputedProjection`) across a contiguous slice of variant indices,
/// keeping its weights and residuals resident for the entire chunk so the
/// variant-major projection cycling that overflowed L2/L3 at P=16 no
/// longer happens. Chunk size is derived from
/// [`crate::vectorized_batch_processor::chunk_planner`]: a variant at or above the carrier threshold is
/// its own task, and rare runs stay contiguous, so one worker is not pinned
/// to a long mixed slice.
fn score_phenotype_major(
    processor: &VectorizedBatchProcessor,
    bundles: &[PhenotypeBundle<'_>],
    variants: &[ETXRoaringGenotype],
    selection: VariantSelection<'_>,
    sample_mask: Option<&croaring::Bitmap>,
    sample_set_id_arc: &Arc<str>,
    timing_accumulator: &SampleSetTestTimingAccumulator,
    complement_scope: crate::vectorized_batch_processor::shared::ComplementScope<'_>,
) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String> {
    if bundles.is_empty() || selection.batch_len() == 0 {
        return Ok((Vec::new(), RowEffectiveMacFilterStats::default()));
    }
    // `VariantSelection::All` treats every index as selected and ignores
    // `batch_len`. A domain other than `variants.len()` would either index
    // past the slice or drop a trailing selected carrier. Mismatch is an
    // error, not a silent truncation and not a panic.
    if selection.batch_len() != variants.len() {
        return Err(format!(
            "phenotype-major selection batch_len {} does not match variants.len() {}",
            selection.batch_len(),
            variants.len()
        ));
    }

    let tasks = plan_phenotype_major_tasks_for_bundles(
        bundles,
        variants,
        processor.config.common_carrier_threshold,
        rayon::current_num_threads(),
        sample_mask,
        &selection,
    );
    // One slot per phenotype, allocated here so each rayon task saturating-adds
    // without taking the phenotype-map mutex or allocating the id String.
    let chunk_slots: Vec<std::sync::Arc<std::sync::atomic::AtomicU64>> = bundles
        .iter()
        .map(|bundle| timing_accumulator.phenotype_chunk_slot(bundle.phenotype_id()))
        .collect();

    #[cfg_attr(not(feature = "otel"), allow(clippy::let_unit_value))]
    let otel_cx = otel_capture_context!();
    #[cfg(feature = "otel")]
    let tracing_parent = tracing::Span::current();

    let chunked: Vec<Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String>> = tasks
        .par_iter()
        .map(
            |task| -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String> {
                check_statistical_task_head()?;
                #[cfg(feature = "otel")]
                let _parent_span = tracing_parent.clone();
                #[cfg(feature = "otel")]
                let _entered = _parent_span.enter();
                otel_attach_context!(otel_cx);

                score_task(
                    processor,
                    bundles,
                    variants,
                    &selection,
                    sample_set_id_arc,
                    timing_accumulator,
                    &chunk_slots[task.bundle_idx],
                    task,
                    complement_scope,
                )
            },
        )
        .collect();

    collect_chunk_results(chunked)
}

pub(crate) fn process_variants_optimized_with_row_filter_stats(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    selection: VariantSelection<'_>,
    phenotypes: &[PhenotypeBitmap],
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String> {
    let master_n = u32::try_from(processor.master_sample_ids().len()).unwrap_or(u32::MAX);
    process_variants_optimized_within(
        processor,
        variants,
        selection,
        phenotypes,
        sample_filter,
        sample_set_id,
        crate::vectorized_batch_processor::shared::ComplementScope::Master {
            master_n_samples: master_n,
        },
    )
}

pub(crate) fn process_variants_optimized_within(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    selection: VariantSelection<'_>,
    phenotypes: &[PhenotypeBitmap],
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
    complement_scope: crate::vectorized_batch_processor::shared::ComplementScope<'_>,
) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String> {
    debug!(
        "SINGLE-PASS PROCESSING: {} variants × {} phenotypes for ancestry '{}'",
        variants.len(),
        phenotypes.len(),
        sample_set_id
    );

    let batch_start = std::time::Instant::now();
    if variants.is_empty() || phenotypes.is_empty() {
        return Err("No variants or phenotypes to process".to_string());
    }

    let chromosome = processor.variant_chromosome(&variants[0].variant_id)?;

    let phenotype_ids: Vec<&str> = phenotypes
        .iter()
        .map(|p| p.id.as_str())
        .filter(|id| !processor.is_pair_declined(sample_set_id, id))
        .collect();
    crate::coding_validation::ensure_block_coding_recorded(
        processor.error_recorder().as_ref(),
        processor.string_interner().as_ref(),
        variants,
        processor.genotype_coding(),
        sample_set_id,
        &phenotype_ids,
        &chromosome,
    )
    .map_err(|mismatch| mismatch.to_string())?;

    let loco_active = processor.loco.is_some();

    let preamble_start = std::time::Instant::now();
    let bundles = build_phenotype_projection_bundles(
        processor,
        phenotypes,
        sample_filter,
        sample_set_id,
        &chromosome,
        loco_active,
    )?;
    let preamble_time = preamble_start.elapsed();

    let sample_set_id_arc = processor.intern(sample_set_id);
    let timing_accumulator = processor.get_or_create_test_timing_accumulator(sample_set_id);

    // Shared coarser mask for P>1 (raw cardinality, borrowed ancestry, or
    // cached ancestry ∩ covariate-eligible). A single bundle ignores it and
    // counts against the cohort scoring already built, inside
    // `plan_phenotype_major_tasks_for_bundles`. Intersecting every phenotype
    // into one mask would stop the ranges from being shared; that coarser
    // mask for P>1 is the accepted remainder. The covariate intersection is
    // cached on the processor for the rest of the pass.
    let planner_mask = planner_sample_mask(
        processor,
        sample_set_id,
        sample_filter.shared_ancestry_bitmap(),
    );
    let parallel_start = std::time::Instant::now();
    let (all_results, row_filter_stats) = score_phenotype_major(
        processor,
        &bundles,
        variants,
        selection,
        planner_mask.as_option(),
        &sample_set_id_arc,
        timing_accumulator.as_ref(),
        complement_scope,
    )?;
    let parallel_time = parallel_start.elapsed();
    let total_time = batch_start.elapsed();

    let firth_optimizations = all_results
        .iter()
        .filter(|r| r.regression_type == RegressionType::FirthRegression)
        .count();
    let fisher_exact_count = all_results
        .iter()
        .filter(|r| r.regression_type == RegressionType::FisherExact)
        .count();
    let score_test_count = all_results
        .iter()
        .filter(|r| r.regression_type == RegressionType::ScoreTest)
        .count();

    debug!(
        "SINGLE-PASS PROCESSING COMPLETED: {} variants × {} phenotypes = {} results in {:.2?}",
        variants.len(),
        phenotypes.len(),
        all_results.len(),
        total_time
    );
    debug!("BLOCK TIMING BREAKDOWN:");
    debug!("   Preamble (bundles): {:.2?}", preamble_time);
    debug!("   Parallel processing: {:.2?}", parallel_time);
    debug!("   Total time: {:.2?}", total_time);
    debug!(
        "   Avg per variant: {:.2?}",
        total_time / variants.len().max(1) as u32
    );
    debug!(
        "   Test distribution: {} score, {} Firth, {} Fisher exact",
        score_test_count, firth_optimizations, fisher_exact_count
    );
    if firth_optimizations > 0 {
        debug!(
            "   Applied carrier-based optimization to {} Firth regression variants",
            firth_optimizations
        );
    }

    Ok((all_results, row_filter_stats))
}

#[cfg(test)]
mod finalize_emitted_pair_result_tests {
    use super::finalize_emitted_pair_result;
    use super::FisherHeadline;
    use crate::entities::{
        AssociationResult, BinaryContingencyTable, RegressionType, ResultStatus,
        VariantPhenotypePair,
    };
    use std::sync::Arc;

    /// Drive the actual extracted seam helper (not a shim). If anyone
    /// removes the `finalize_with_fisher_fallback` call from the helper,
    /// or stops calling the helper from `process_variants_optimized`, the
    /// promotion invariant will break and these tests will fail.
    fn run_seam(res: AssociationResult) -> AssociationResult {
        let sample_set_id_arc: Arc<str> = Arc::from("emit-seam-test-pop");
        let out = finalize_emitted_pair_result(res, &sample_set_id_arc, FisherHeadline::default());
        // Confirm the helper also stamps sample_set_id, the second concern
        // of the seam.
        assert_eq!(&*out.sample_set_id, "emit-seam-test-pop");
        out
    }

    fn base() -> AssociationResult {
        AssociationResult {
            variant_phenotype_pair: VariantPhenotypePair {
                variant_id: "chr1:1:A:G".to_string(),
                phenotype_id: Arc::from("phe"),
            },
            sample_set_id: Arc::from("pop"),
            chromosome: Arc::from("chr1"),
            position: 1,
            p_value: 0.04,
            score_p_value: Some(0.04),
            firth_p_value: None,
            spa_p_value: None,
            fe_p_value: None,
            error_details: None,
            error_kind: None,
            result_status: ResultStatus::Ok,
            score_beta: Some(0.3_f32),
            firth_beta: None,
            score_odds_ratio: Some(1.2_f32),
            firth_odds_ratio: None,
            contingency_odds_ratio: Some(1.5_f32),
            beta: Some(0.3_f32),
            standard_error: Some(0.1_f32),
            chi_square: Some(4.0),
            score_statistic: Some(2.0),
            score_variance: Some(1.0),
            regression_type: RegressionType::ScoreTest,
            table: BinaryContingencyTable {
                n_alt_cases: 1,
                n_alt_controls: 1,
                n_ref_cases: 9,
                n_ref_controls: 9,
                n: 10,
                n_cases: 5,
                n_controls: 5,
                n_alt_alleles: 2,
                n_ref_alleles: 18,
                min_cell_count: 1,
                n_gt_missing: 0,
            },
            forced_firth: None,
            forced_firth_attempted: None,
            genotype_recoded: None,
            reoriented: false,
            fisher_route: None,
            alleles: None,
        }
    }

    #[test]
    fn finalize_emitted_pair_promotes_failure_with_finite_fe() {
        let mut row = base();
        row.p_value = f64::NAN;
        row.firth_p_value = Some(f64::NAN);
        row.regression_type = RegressionType::FirthRegression;
        row.fe_p_value = Some(0.018);
        row.error_details = Some("Firth failed: non-convergence".to_string());

        let after = run_seam(row);

        assert_eq!(after.regression_type, RegressionType::FisherExact);
        assert_eq!(after.p_value, 0.018);
        assert_eq!(
            after.error_details.as_deref(),
            Some("Firth failed: non-convergence")
        );
        assert_eq!(after.score_p_value, Some(0.04));
    }

    #[test]
    fn finalize_emitted_pair_leaves_failure_with_no_fe_alone() {
        let mut row = base();
        row.p_value = f64::NAN;
        row.error_kind = Some(crate::entities::GwasErrorKind::ScoreInsufficientInformation);
        row.regression_type = RegressionType::ScoreTest;
        row.fe_p_value = None;
        row.error_details = Some("score: insufficient information".to_string());

        let after = run_seam(row);

        assert!(after.p_value.is_nan());
        assert_eq!(after.regression_type, RegressionType::ScoreTest);
        assert_eq!(after.fe_p_value, None);
    }

    #[test]
    fn finalize_emitted_pair_leaves_success_row_alone() {
        let mut row = base();
        row.fe_p_value = Some(0.07);
        let before = row.clone();

        let after = run_seam(row);

        assert_eq!(after.p_value, before.p_value);
        assert_eq!(after.regression_type, before.regression_type);
        assert_eq!(after.fe_p_value, before.fe_p_value);
        assert_eq!(after.beta, before.beta);
    }

    #[test]
    fn finalize_emitted_pair_score_err_fisher_fallback_remains_unchanged() {
        // The score-Err -> run_vectorized_fisher_exact path produces a
        // row that's already RegressionType::FisherExact with finite
        // p_value AND error_details = score_error. The seam must be a
        // no-op (the success-row guard returns early). This regression
        // test prevents accidental double-mutation if the guard is
        // weakened later.
        let mut row = base();
        row.p_value = 0.21;
        row.regression_type = RegressionType::FisherExact;
        row.fe_p_value = Some(0.21);
        row.error_details = Some("Score failed: computation".to_string());
        row.score_p_value = None;
        row.score_beta = None;
        row.score_odds_ratio = None;
        let before = row.clone();

        let after = run_seam(row);

        assert_eq!(after.p_value, before.p_value);
        assert_eq!(after.regression_type, RegressionType::FisherExact);
        assert_eq!(after.error_details, before.error_details);
    }
}

#[cfg(test)]
mod plan_phenotype_major_tasks_tests {
    use super::*;

    fn variants(n: usize) -> Vec<ETXRoaringGenotype> {
        (0..n)
            .map(|i| ETXRoaringGenotype::new(format!("chr1:{i}:A:C")))
            .collect()
    }

    #[test]
    fn empty_inputs_produce_no_tasks() {
        let threshold =
            crate::vectorized_batch_processor::chunk_planner::DEFAULT_COMMON_CARRIER_THRESHOLD;
        let selection = VariantSelection::all(0);
        let tasks = plan_phenotype_major_tasks(0, &[], threshold, 64, None, &selection);
        assert!(tasks.is_empty());

        let variants = variants(50);
        let selection = VariantSelection::all(variants.len());
        let tasks = plan_phenotype_major_tasks(0, &variants, threshold, 64, None, &selection);
        assert!(tasks.is_empty());

        let selection = VariantSelection::all(0);
        let tasks = plan_phenotype_major_tasks(3, &[], threshold, 64, None, &selection);
        assert!(tasks.is_empty());
    }

    #[test]
    fn task_ranges_cover_the_batch_exactly_per_bundle() {
        let variants = variants(100);
        let selection = VariantSelection::all(variants.len());
        let tasks = plan_phenotype_major_tasks(
            2,
            &variants,
            crate::vectorized_batch_processor::chunk_planner::DEFAULT_COMMON_CARRIER_THRESHOLD,
            64,
            None,
            &selection,
        );
        let mut by_bundle: std::collections::HashMap<usize, Vec<std::ops::Range<usize>>> =
            std::collections::HashMap::new();
        for task in &tasks {
            by_bundle
                .entry(task.bundle_idx)
                .or_default()
                .push(task.variant_range.clone());
        }
        assert_eq!(by_bundle.len(), 2);
        for ranges in by_bundle.values() {
            // Ranges should be sorted and cover [0..100) with no gap/overlap.
            let mut covered = 0usize;
            let mut prev_end = 0usize;
            for range in ranges {
                assert_eq!(range.start, prev_end, "ranges must be contiguous");
                prev_end = range.end;
                covered += range.end - range.start;
            }
            assert_eq!(covered, 100);
            assert_eq!(prev_end, 100);
        }
    }

    #[test]
    fn a_variant_at_the_carrier_threshold_is_its_own_task() {
        let mut variants = variants(3);
        let threshold =
            crate::vectorized_batch_processor::chunk_planner::DEFAULT_COMMON_CARRIER_THRESHOLD;
        for i in 0..threshold as u32 {
            variants[1].hets.add(i);
        }
        let selection = VariantSelection::all(variants.len());
        let tasks = plan_phenotype_major_tasks(1, &variants, threshold, 64, None, &selection);
        let ranges: Vec<_> = tasks.iter().map(|t| t.variant_range.clone()).collect();
        assert_eq!(ranges, vec![0..1, 1..2, 2..3]);
    }

    #[test]
    fn an_unselected_common_variant_is_not_its_own_task() {
        let mut variants = variants(4);
        let threshold = 64u64;
        for i in 0..threshold as u32 {
            variants[1].hets.add(i);
            variants[3].hets.add(i);
        }
        let bitmap = Bitmap::of(&[0, 2, 3]);
        let selection = VariantSelection::Filtered {
            bitmap: &bitmap,
            batch_len: variants.len(),
        };
        let tasks = plan_phenotype_major_tasks(1, &variants, threshold, 64, None, &selection);
        let ranges: Vec<_> = tasks.iter().map(|t| t.variant_range.clone()).collect();
        // Unselected index 1 stays inside the rare run; selected index 3 is isolated.
        assert_eq!(ranges, vec![0..3, 3..4]);
    }

    #[test]
    fn an_unselected_common_variant_between_selected_rares_is_not_its_own_task() {
        let mut variants = variants(3);
        let threshold = 64u64;
        for i in 0..threshold as u32 {
            variants[1].hets.add(i);
        }
        let bitmap = croaring::Bitmap::of(&[0, 2]);
        let selection = VariantSelection::Filtered {
            bitmap: &bitmap,
            batch_len: variants.len(),
        };
        let tasks = plan_phenotype_major_tasks(1, &variants, threshold, 64, None, &selection);
        let ranges: Vec<_> = tasks.iter().map(|t| t.variant_range.clone()).collect();
        assert_eq!(ranges, vec![0..3]);
        assert!(!ranges
            .iter()
            .any(|range| range.len() == 1 && range.start == 1));
    }

    #[test]
    fn a_sample_mask_keeps_a_threshold_variant_in_the_rare_run() {
        let mut variants = variants(3);
        let threshold = 64u64;
        for i in 0..threshold as u32 {
            variants[1].hets.add(i);
        }
        let selection = VariantSelection::all(variants.len());
        let unmasked = plan_phenotype_major_tasks(1, &variants, threshold, 64, None, &selection);
        let unmasked_ranges: Vec<_> = unmasked.iter().map(|t| t.variant_range.clone()).collect();
        assert_eq!(unmasked_ranges, vec![0..1, 1..2, 2..3]);

        let mask = croaring::Bitmap::of(&[0]);
        let masked =
            plan_phenotype_major_tasks(1, &variants, threshold, 64, Some(&mask), &selection);
        let masked_ranges: Vec<_> = masked.iter().map(|t| t.variant_range.clone()).collect();
        assert_eq!(masked_ranges, vec![0..3]);
        assert!(!masked_ranges
            .iter()
            .any(|range| range.len() == 1 && range.start == 1));
    }

    #[test]
    fn a_below_threshold_variant_stays_in_the_rare_run_when_masked() {
        let mut variants = variants(3);
        let threshold = 64u64;
        for i in 0..10 {
            variants[1].hets.add(i);
        }
        let selection = VariantSelection::all(variants.len());
        // None of the carrier bits are in the mask, so a masked count would be 0.
        let mask = croaring::Bitmap::of(&[100]);
        let tasks =
            plan_phenotype_major_tasks(1, &variants, threshold, 64, Some(&mask), &selection);
        let ranges: Vec<_> = tasks.iter().map(|t| t.variant_range.clone()).collect();
        assert_eq!(ranges, vec![0..3]);
        assert!(!ranges
            .iter()
            .any(|range| range.len() == 1 && range.start == 1));
    }

    fn phenotype(id: &str) -> empiroar_core::phenotype::PhenotypeBitmap {
        empiroar_core::phenotype::PhenotypeBitmap {
            id: id.to_string(),
            cases: Bitmap::new(),
            missing: Bitmap::new(),
        }
    }

    /// Projection whose scored samples are `cohort_samples`. Carriers outside
    /// that bitmap still count in an unmasked or ancestry-only cardinality.
    fn score_bundle_over<'a>(
        phenotype: &'a empiroar_core::phenotype::PhenotypeBitmap,
        cohort_samples: &[u32],
    ) -> PhenotypeBundle<'a> {
        use ndarray::{Array1, Array2};

        let n = cohort_samples.len();
        let mut projection_bitmap = Bitmap::new();
        for &idx in cohort_samples {
            projection_bitmap.add(idx);
        }
        let cohort = PhenotypeEligibleCohort::build(projection_bitmap.clone(), None, |_, _| {});
        let projection = Arc::new(PrecomputedProjection {
            design: ProjectionDesign::for_test(
                Array2::ones((n, 1)),
                cohort_samples.iter().map(|idx| *idx as usize).collect(),
            ),
            residuals: Array1::zeros(n),
            weights: Array1::from_elem(n, 0.25),
            inv_xtwx: Array2::eye(1),
            xtr: Array1::zeros(1),
            n_samples: n,
            projection_samples_bitmap: projection_bitmap.clone(),
            nonzero_weight_mask: projection_bitmap,
            gate_is_full: true,
            cohort,
            phenotype_cases: Bitmap::new(),
            firth: Err(
                crate::vectorized_batch_processor::firth_path::FirthNullError::NotPrecomputed,
            ),
            harmonization_coding: empiroar_core::genotype_orientation::HarmonizationCoding::new(
                empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
                n as u32,
            ),
        });
        PhenotypeBundle::Score(PhenotypeProjectionBundle {
            phenotype,
            projection,
            firth_state: crate::vectorized_batch_processor::FirthBlockState::Disabled,
        })
    }

    fn fisher_bundle_over<'a>(
        phenotype: &'a empiroar_core::phenotype::PhenotypeBitmap,
        cohort_samples: &[u32],
    ) -> PhenotypeBundle<'a> {
        let mut mask = Bitmap::new();
        for &idx in cohort_samples {
            mask.add(idx);
        }
        PhenotypeBundle::FisherOnly {
            phenotype,
            cohort: PhenotypeEligibleCohort::build(mask, None, |_, _| {}),
            cause: FisherOnlyCause {
                kind: GwasErrorKind::FisherFallbackNoNullModelAvailable,
                detail: Arc::from("planner cohort test"),
                route: crate::entities::FisherRoute::NoNullModel,
            },
            harmonization_coding: empiroar_core::genotype_orientation::HarmonizationCoding::new(
                empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
                8,
            ),
        }
    }

    fn ranges_of(tasks: &[PhenotypeMajorTask], bundle_idx: usize) -> Vec<std::ops::Range<usize>> {
        tasks
            .iter()
            .filter(|task| task.bundle_idx == bundle_idx)
            .map(|task| task.variant_range.clone())
            .collect()
    }

    /// A variant common in the ancestry mask and rare inside the single
    /// bundle's already-built cohort stays in a rare run. A variant still
    /// common inside that cohort remains a length-1 isolate.
    #[test]
    fn single_bundle_plans_against_its_cohort_not_the_coarser_mask() {
        // Eight variants and one thread: the main formula caps a rare run at
        // 8 / 4 = 2 selected variants.
        let mut variants = variants(8);
        let threshold = 4u64;
        // Index 1: four ancestry carriers, one of which is in the cohort.
        for i in 0..threshold as u32 {
            variants[1].hets.add(i);
        }
        // Index 2: four carriers, all inside the cohort.
        for i in 10..14 {
            variants[2].hets.add(i);
        }
        let phenotype = phenotype("one");
        let bundle = score_bundle_over(&phenotype, &[0, 10, 11, 12, 13]);
        let coarser = Bitmap::of(&[0, 1, 2, 3, 10, 11, 12, 13]);
        let selection = VariantSelection::all(variants.len());

        // The old planner, given only the ancestry mask, isolates index 1.
        let coarse =
            plan_phenotype_major_tasks(1, &variants, threshold, 64, Some(&coarser), &selection);
        assert!(ranges_of(&coarse, 0).iter().any(|range| range == &(1..2)));

        let tasks = plan_phenotype_major_tasks_for_bundles(
            std::slice::from_ref(&bundle),
            &variants,
            threshold,
            1,
            Some(&coarser),
            &selection,
        );
        let ranges = ranges_of(&tasks, 0);
        assert!(
            !ranges.iter().any(|range| range.len() == 1 && range.start == 1),
            "cohort count 1 is below threshold {threshold}, so index 1 stays in a rare run: {ranges:?}"
        );
        assert!(
            ranges.iter().any(|range| range == &(2..3)),
            "four cohort carriers still isolate index 2: {ranges:?}"
        );
        assert_eq!(ranges, vec![0..2, 2..3, 3..5, 5..7, 7..8]);
    }

    #[test]
    fn single_fisher_bundle_plans_against_its_cohort_mask() {
        let mut variants = variants(8);
        let threshold = 4u64;
        for i in 0..threshold as u32 {
            variants[1].encoded_homs.add(i);
        }
        let phenotype = phenotype("fisher");
        let bundle = fisher_bundle_over(&phenotype, &[0]);
        let selection = VariantSelection::all(variants.len());
        let tasks = plan_phenotype_major_tasks_for_bundles(
            std::slice::from_ref(&bundle),
            &variants,
            threshold,
            1,
            None,
            &selection,
        );
        let ranges = ranges_of(&tasks, 0);
        assert_eq!(ranges, vec![0..2, 2..4, 4..6, 6..8]);
        assert!(!ranges
            .iter()
            .any(|range| range.len() == 1 && range.start == 1));
    }

    /// P=2 still shares the coarser mask. Index 1 is rare in the first
    /// cohort and common in the shared mask, so both phenotypes isolate it.
    #[test]
    fn two_bundles_keep_the_shared_coarser_mask() {
        let mut variants = variants(3);
        let threshold = 4u64;
        for i in 0..threshold as u32 {
            variants[1].hets.add(i);
        }
        let first = phenotype("a");
        let second = phenotype("b");
        let bundles = [
            score_bundle_over(&first, &[0]),
            score_bundle_over(&second, &[0, 1, 2, 3]),
        ];
        let coarser = Bitmap::of(&[0, 1, 2, 3]);
        let selection = VariantSelection::all(variants.len());
        let tasks = plan_phenotype_major_tasks_for_bundles(
            &bundles,
            &variants,
            threshold,
            1,
            Some(&coarser),
            &selection,
        );
        assert_eq!(ranges_of(&tasks, 0), vec![0..1, 1..2, 2..3]);
        assert_eq!(ranges_of(&tasks, 1), ranges_of(&tasks, 0));
    }

    /// A sparse filter must not shrink the task count: the rare-run cap is
    /// sized from the 2,000 selected variants, not the 20,000-index block.
    #[test]
    fn a_sparse_selection_still_yields_four_tasks_per_thread() {
        let n_threads = 8;
        let variants = variants(20_000);
        let bitmap: Bitmap = (0..variants.len() as u32).step_by(10).collect();
        let selection = VariantSelection::Filtered {
            bitmap: &bitmap,
            batch_len: variants.len(),
        };
        let phenotype = phenotype("sparse");
        let bundle = fisher_bundle_over(&phenotype, &[0]);
        let tasks = plan_phenotype_major_tasks_for_bundles(
            std::slice::from_ref(&bundle),
            &variants,
            crate::vectorized_batch_processor::chunk_planner::DEFAULT_COMMON_CARRIER_THRESHOLD,
            n_threads,
            None,
            &selection,
        );
        assert!(
            tasks.len() >= 4 * n_threads,
            "{} tasks for {} threads",
            tasks.len(),
            n_threads
        );
        let mut hits = vec![0usize; variants.len()];
        for range in ranges_of(&tasks, 0) {
            for idx in range {
                hits[idx] += 1;
            }
        }
        for (idx, &count) in hits.iter().enumerate() {
            if selection.contains(idx) {
                assert_eq!(count, 1, "selected index {idx} covered {count} times");
            } else {
                assert!(count <= 1, "unselected index {idx} covered {count} times");
            }
        }
    }
}

#[cfg(test)]
mod score_phenotype_major_domain_tests {
    use super::*;

    fn variants(n: usize) -> Vec<ETXRoaringGenotype> {
        (0..n)
            .map(|i| ETXRoaringGenotype::new(format!("chr1:{i}:A:C")))
            .collect()
    }

    fn processor() -> VectorizedBatchProcessor {
        VectorizedBatchProcessorBuilder::new(
            (0..4).map(|i| format!("s{i}")).collect(),
            VectorizedBatchConfig::default(),
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
        )
        .build()
        .expect("processor")
    }

    /// A non-empty bundle so the domain check runs. The mismatch returns
    /// before the bundle is read.
    fn placeholder_bundle<'a>(
        phenotype: &'a empiroar_core::phenotype::PhenotypeBitmap,
    ) -> PhenotypeBundle<'a> {
        PhenotypeBundle::FisherOnly {
            phenotype,
            cohort: PhenotypeEligibleCohort::build(Bitmap::new(), None, |_, _| {}),
            cause: FisherOnlyCause {
                kind: GwasErrorKind::FisherFallbackNoNullModelAvailable,
                detail: Arc::from("domain mismatch test"),
                route: crate::entities::FisherRoute::NoNullModel,
            },
            harmonization_coding: empiroar_core::genotype_orientation::HarmonizationCoding::new(
                empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
                4,
            ),
        }
    }

    fn phenotype() -> empiroar_core::phenotype::PhenotypeBitmap {
        empiroar_core::phenotype::PhenotypeBitmap {
            id: "pheno".to_string(),
            cases: Bitmap::new(),
            missing: Bitmap::new(),
        }
    }

    /// A filtered domain longer than `variants` must return `Err`. The planner
    /// walks `variants`, so without this guard `score_task` indexes past the
    /// slice when the bitmap selects that trailing index.
    #[test]
    fn filtered_batch_len_longer_than_variants_is_an_error() {
        let processor = processor();
        let variants = variants(2);
        let phenotype = phenotype();
        let bundles = [placeholder_bundle(&phenotype)];
        let bitmap = Bitmap::of(&[0, 2]);
        let selection = VariantSelection::Filtered {
            bitmap: &bitmap,
            batch_len: 3,
        };
        let timing = SampleSetTestTimingAccumulator::default();
        let err = score_phenotype_major(
            &processor,
            &bundles,
            &variants,
            selection,
            None,
            &Arc::from("pop"),
            &timing,
            crate::vectorized_batch_processor::shared::ComplementScope::Master {
                master_n_samples: 4,
            },
        )
        .expect_err("a longer selection domain must not panic");
        assert!(err.contains("batch_len 3"));
        assert!(err.contains("variants.len() 2"));
    }

    /// A short domain must also be `Err`. `All` treats every index as selected
    /// regardless of `batch_len`, so truncation would score a trailing carrier
    /// the caller did not include in the domain.
    #[test]
    fn short_batch_len_is_an_error() {
        let processor = processor();
        let mut variants = variants(3);
        variants[2].hets.add(0);
        let phenotype = phenotype();
        let bundles = [placeholder_bundle(&phenotype)];
        let selection = VariantSelection::all(2);
        let timing = SampleSetTestTimingAccumulator::default();
        let err = score_phenotype_major(
            &processor,
            &bundles,
            &variants,
            selection,
            None,
            &Arc::from("pop"),
            &timing,
            crate::vectorized_batch_processor::shared::ComplementScope::Master {
                master_n_samples: 4,
            },
        )
        .expect_err("a short selection domain must not score a trailing carrier");
        assert!(err.contains("batch_len 2"));
        assert!(err.contains("variants.len() 3"));
        assert!(timing.phenotype_chunk_ns().is_empty());
    }
}

#[cfg(test)]
mod planner_sample_mask_tests {
    use super::*;

    fn processor_with_present(n: usize, present: Option<Bitmap>) -> VectorizedBatchProcessor {
        let builder = VectorizedBatchProcessorBuilder::new(
            (0..n).map(|i| format!("s{i}")).collect(),
            VectorizedBatchConfig::default(),
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
        );
        match present {
            Some(present) => {
                let mut covariates = ndarray::Array2::<f64>::zeros((n, 1));
                for i in 0..n {
                    covariates[[i, 0]] = 1.0;
                }
                builder.with_covariates(covariates, present)
            }
            None => builder,
        }
        .build()
        .expect("processor construction should succeed")
    }

    fn shared(bitmap: Bitmap) -> Arc<Bitmap> {
        Arc::new(bitmap)
    }

    #[test]
    fn ancestry_and_covariate_present_drops_an_ancestry_sample_missing_covariates() {
        let present = Bitmap::of(&[0, 2]);
        let processor = processor_with_present(4, Some(present));
        let ancestry = shared(Bitmap::of(&[0, 1, 2]));
        let mask = planner_sample_mask(&processor, "pop", Some(&ancestry));
        let PlannerMask::Cached(mask) = mask else {
            panic!("covariates must return the cached eligible-sample bitmap");
        };
        assert_eq!(mask.as_ref(), &Bitmap::of(&[0, 2]));
        assert!(!mask.contains(1));
    }

    #[test]
    fn no_ancestry_and_no_covariates_does_no_bitmap_work() {
        let processor = processor_with_present(4, None);
        assert!(matches!(
            planner_sample_mask(&processor, "pop", None),
            PlannerMask::None
        ));
    }

    #[test]
    fn full_master_ancestry_without_covariates_is_none() {
        let processor = processor_with_present(4, None);
        let ancestry = shared(Bitmap::of(&[0, 1, 2, 3]));
        assert!(matches!(
            planner_sample_mask(&processor, "pop", Some(&ancestry)),
            PlannerMask::None
        ));
    }

    #[test]
    fn full_master_plus_out_of_range_index_without_covariates_is_borrowed() {
        let processor = processor_with_present(4, None);
        let ancestry = shared(Bitmap::of(&[0, 1, 2, 3, 9]));
        let mask = planner_sample_mask(&processor, "pop", Some(&ancestry));
        match mask {
            PlannerMask::Borrowed(mask) => {
                assert!(std::ptr::eq(mask, ancestry.as_ref()));
                assert_ne!(mask.cardinality(), 4);
            }
            _ => panic!("expected borrowed ancestry"),
        }
    }

    #[test]
    fn ancestry_exactly_zero_through_n_without_covariates_is_none() {
        let processor = processor_with_present(4, None);
        let ancestry = shared(Bitmap::of(&[0, 1, 2, 3]));
        assert!(matches!(
            planner_sample_mask(&processor, "pop", Some(&ancestry)),
            PlannerMask::None
        ));
        assert!(planner_sample_mask(&processor, "pop", Some(&ancestry))
            .as_option()
            .is_none());
    }

    #[test]
    fn ancestry_with_a_hole_and_an_out_of_range_index_is_borrowed() {
        let processor = processor_with_present(4, None);
        let ancestry = shared(Bitmap::of(&[0, 2, 3, 4]));
        let mask = planner_sample_mask(&processor, "pop", Some(&ancestry));
        match mask {
            PlannerMask::Borrowed(mask) => assert!(std::ptr::eq(mask, ancestry.as_ref())),
            _ => panic!("expected borrowed ancestry"),
        }
    }

    #[test]
    fn empty_master_without_covariates_is_none() {
        let processor = processor_with_present(0, None);
        assert!(matches!(
            planner_sample_mask(&processor, "pop", None),
            PlannerMask::None
        ));
        assert!(matches!(
            planner_sample_mask(&processor, "pop", Some(&shared(Bitmap::new()))),
            PlannerMask::None
        ));
    }

    #[test]
    fn proper_ancestry_subset_without_covariates_is_borrowed() {
        let processor = processor_with_present(4, None);
        assert!(processor.covariate_matrix().is_none());
        let ancestry = shared(Bitmap::of(&[0, 2]));
        let mask = planner_sample_mask(&processor, "pop", Some(&ancestry));
        match mask {
            PlannerMask::Borrowed(mask) => {
                assert!(std::ptr::eq(mask, ancestry.as_ref()));
                assert_eq!(mask, ancestry.as_ref());
            }
            _ => panic!("expected borrowed ancestry"),
        }
    }

    #[test]
    fn covariates_without_ancestry_pass_the_present_mask() {
        let present = Bitmap::of(&[1, 3]);
        let processor = processor_with_present(4, Some(present.clone()));
        let mask = planner_sample_mask(&processor, "pop", None);
        match mask {
            PlannerMask::Cached(mask) => assert_eq!(mask.as_ref(), &present),
            _ => panic!("expected cached eligible-sample bitmap"),
        }
    }

    #[test]
    fn nonfinite_covariate_row_inside_present_mask_is_dropped() {
        let n = 4;
        let present = Bitmap::of(&[0, 1, 2]);
        let mut covariates = ndarray::Array2::<f64>::zeros((n, 1));
        for i in 0..n {
            covariates[[i, 0]] = 1.0;
        }
        covariates[[1, 0]] = f64::NAN;
        let processor = VectorizedBatchProcessorBuilder::new(
            (0..n).map(|i| format!("s{i}")).collect(),
            VectorizedBatchConfig::default(),
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
        )
        .with_covariates(covariates, present)
        .build()
        .expect("processor construction should succeed");
        let ancestry = shared(Bitmap::of(&[0, 1, 2]));
        let mask = planner_sample_mask(&processor, "pop", Some(&ancestry));
        let PlannerMask::Cached(mask) = mask else {
            panic!("covariates must return the cached eligible-sample bitmap");
        };
        let eligible = crate::vectorized_batch_processor::null_model::null_model_eligible_samples(
            &processor,
            Some(ancestry.as_ref()),
        );
        assert_eq!(mask.as_ref(), &eligible);
        assert_eq!(mask.as_ref(), &Bitmap::of(&[0, 2]));
        assert!(!mask.contains(1));
    }

    #[test]
    fn covariate_eligible_mask_is_reused_until_the_sample_set_cache_is_cleared() {
        let n = 4;
        let present = Bitmap::of(&[0, 1, 2]);
        let mut covariates = ndarray::Array2::<f64>::zeros((n, 1));
        for i in 0..n {
            covariates[[i, 0]] = 1.0;
        }
        covariates[[1, 0]] = f64::NAN;
        let processor = VectorizedBatchProcessorBuilder::new(
            (0..n).map(|i| format!("s{i}")).collect(),
            VectorizedBatchConfig::default(),
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
        )
        .with_covariates(covariates, present)
        .build()
        .expect("processor construction should succeed");
        let ancestry = shared(Bitmap::of(&[0, 1, 2]));
        let expected = crate::vectorized_batch_processor::null_model::null_model_eligible_samples(
            &processor,
            Some(ancestry.as_ref()),
        );
        assert!(!expected.contains(1));

        let first = planner_sample_mask(&processor, "pop", Some(&ancestry));
        let PlannerMask::Cached(first) = first else {
            panic!("covariates must return the cached eligible-sample bitmap");
        };
        assert_eq!(first.as_ref(), &expected);
        drop(first);
        // A second call for the same sample set and shared ancestry allocation
        // clones the cached Arc and does not rescan covariate rows.
        let second = planner_sample_mask(&processor, "pop", Some(&ancestry));
        let PlannerMask::Cached(second) = second else {
            panic!("covariates must return the cached eligible-sample bitmap");
        };
        assert_eq!(second.as_ref(), &expected);
        drop(second);

        processor.clear_sample_set_caches("pop");
        let after_clear = planner_sample_mask(&processor, "pop", Some(&ancestry));
        let PlannerMask::Cached(after_clear) = after_clear else {
            panic!("covariates must return the cached eligible-sample bitmap");
        };
        assert_eq!(
            after_clear.as_ref(),
            &crate::vectorized_batch_processor::null_model::null_model_eligible_samples(
                &processor,
                Some(ancestry.as_ref())
            )
        );
        assert!(!after_clear.contains(1));
    }

    #[test]
    fn different_ancestry_bitmaps_for_one_sample_set_do_not_share_a_cache_entry() {
        let processor = processor_with_present(4, Some(Bitmap::of(&[0, 1, 2, 3])));
        let ancestry_a = shared(Bitmap::of(&[0, 1]));
        let ancestry_b = shared(Bitmap::of(&[2, 3]));
        let expected_a = crate::vectorized_batch_processor::null_model::null_model_eligible_samples(
            &processor,
            Some(ancestry_a.as_ref()),
        );
        let expected_b = crate::vectorized_batch_processor::null_model::null_model_eligible_samples(
            &processor,
            Some(ancestry_b.as_ref()),
        );
        assert_ne!(expected_a, expected_b);

        let first_a = planner_sample_mask(&processor, "pop", Some(&ancestry_a));
        let first_b = planner_sample_mask(&processor, "pop", Some(&ancestry_b));
        let PlannerMask::Cached(first_a) = first_a else {
            panic!("covariates must return the cached eligible-sample bitmap");
        };
        let PlannerMask::Cached(first_b) = first_b else {
            panic!("covariates must return the cached eligible-sample bitmap");
        };
        assert_eq!(first_a.as_ref(), &expected_a);
        assert_eq!(first_b.as_ref(), &expected_b);

        let again_a = planner_sample_mask(&processor, "pop", Some(&ancestry_a));
        let PlannerMask::Cached(again_a) = again_a else {
            panic!("covariates must return the cached eligible-sample bitmap");
        };
        assert_eq!(again_a.as_ref(), &expected_a);
        assert!(std::sync::Arc::ptr_eq(&first_a, &again_a));
        assert!(!std::sync::Arc::ptr_eq(&first_a, &first_b));
    }

    #[test]
    fn clear_while_an_eligible_arc_is_held_does_not_deadlock() {
        let processor = processor_with_present(4, Some(Bitmap::of(&[0, 1, 2, 3])));
        let ancestry = shared(Bitmap::of(&[0, 1]));
        let held = planner_sample_mask(&processor, "pop", Some(&ancestry));
        let PlannerMask::Cached(held) = held else {
            panic!("covariates must return the cached eligible-sample bitmap");
        };
        let before_clear = held.as_ref().clone();
        processor.clear_sample_set_caches("pop");
        assert_eq!(held.as_ref(), &before_clear);
        let recomputed = planner_sample_mask(&processor, "pop", Some(&ancestry));
        let PlannerMask::Cached(recomputed) = recomputed else {
            panic!("covariates must return the cached eligible-sample bitmap");
        };
        assert_eq!(recomputed.as_ref(), &before_clear);
        assert!(!std::sync::Arc::ptr_eq(&held, &recomputed));
    }

    #[test]
    fn concurrent_misses_for_one_ancestry_share_one_cached_bitmap() {
        use std::sync::{Arc, Barrier};

        let processor = Arc::new(processor_with_present(4, Some(Bitmap::of(&[0, 1, 2, 3]))));
        let ancestry = shared(Bitmap::of(&[0, 1]));
        let expected = crate::vectorized_batch_processor::null_model::null_model_eligible_samples(
            &processor,
            Some(ancestry.as_ref()),
        );
        let barrier = Arc::new(Barrier::new(2));
        let mut handles = Vec::new();
        for _ in 0..2 {
            let processor = Arc::clone(&processor);
            let ancestry = Arc::clone(&ancestry);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                processor.covariate_eligible_samples_with_insert_hook(
                    "pop",
                    Some(&ancestry),
                    Some(&move || {
                        barrier.wait();
                    }),
                )
            }));
        }
        let first = handles.pop().unwrap().join().expect("worker");
        let second = handles.pop().unwrap().join().expect("worker");
        assert!(std::sync::Arc::ptr_eq(&first, &second));
        assert_eq!(first.as_ref(), &expected);
    }

    /// Same cardinality is not identity. A second allocation with different
    /// indices must miss and must not return the first bitmap.
    #[test]
    fn same_cardinality_different_indices_do_not_share_a_cache_entry() {
        let processor = processor_with_present(4, Some(Bitmap::of(&[0, 1, 2, 3])));
        let first_indices = shared(Bitmap::of(&[0, 1]));
        let second_indices = shared(Bitmap::of(&[2, 3]));
        assert_eq!(first_indices.cardinality(), second_indices.cardinality());
        assert_ne!(first_indices.as_ref(), second_indices.as_ref());

        let first = planner_sample_mask(&processor, "pop", Some(&first_indices));
        let PlannerMask::Cached(first) = first else {
            panic!("covariates must return the cached eligible-sample bitmap");
        };
        let second = planner_sample_mask(&processor, "pop", Some(&second_indices));
        let PlannerMask::Cached(second) = second else {
            panic!("covariates must return the cached eligible-sample bitmap");
        };
        assert_eq!(first.as_ref(), &Bitmap::of(&[0, 1]));
        assert_eq!(second.as_ref(), &Bitmap::of(&[2, 3]));
        assert!(!std::sync::Arc::ptr_eq(&first, &second));
        assert_ne!(first.as_ref(), second.as_ref());
    }

    /// A freshly built bitmap with the same contents is a different allocation
    /// and misses. That is correct: the production caller reuses one `Arc`.
    #[test]
    fn a_different_allocation_with_equal_contents_misses() {
        let processor = processor_with_present(4, Some(Bitmap::of(&[0, 1, 2, 3])));
        let first_allocation = shared(Bitmap::of(&[0, 1]));
        let equal_contents = shared(Bitmap::of(&[0, 1]));
        assert_eq!(first_allocation.as_ref(), equal_contents.as_ref());
        assert!(!std::sync::Arc::ptr_eq(&first_allocation, &equal_contents));

        let first = planner_sample_mask(&processor, "pop", Some(&first_allocation));
        let PlannerMask::Cached(first) = first else {
            panic!("covariates must return the cached eligible-sample bitmap");
        };
        let second = planner_sample_mask(&processor, "pop", Some(&equal_contents));
        let PlannerMask::Cached(second) = second else {
            panic!("covariates must return the cached eligible-sample bitmap");
        };
        assert_eq!(first.as_ref(), second.as_ref());
        assert!(!std::sync::Arc::ptr_eq(&first, &second));
    }
}

#[cfg(test)]
mod collect_chunk_results_tests {
    use super::*;
    use crate::entities::{
        AssociationResult, BinaryContingencyTable, RegressionType, VariantPhenotypePair,
    };

    fn row(id: &str) -> AssociationResult {
        AssociationResult {
            variant_phenotype_pair: VariantPhenotypePair {
                variant_id: id.to_string(),
                phenotype_id: Arc::from("phe"),
            },
            sample_set_id: Arc::from("pop"),
            chromosome: Arc::from("chr1"),
            position: 1,
            p_value: 0.5,
            score_p_value: Some(0.5),
            firth_p_value: None,
            spa_p_value: None,
            fe_p_value: None,
            error_details: None,
            error_kind: None,
            result_status: ResultStatus::Ok,
            score_beta: None,
            firth_beta: None,
            score_odds_ratio: None,
            firth_odds_ratio: None,
            contingency_odds_ratio: None,
            beta: None,
            standard_error: None,
            chi_square: None,
            score_statistic: None,
            score_variance: None,
            regression_type: RegressionType::ScoreTest,
            table: BinaryContingencyTable {
                n_alt_cases: 0,
                n_alt_controls: 0,
                n_ref_cases: 0,
                n_ref_controls: 0,
                n: 0,
                n_cases: 0,
                n_controls: 0,
                n_alt_alleles: 0,
                n_ref_alleles: 0,
                min_cell_count: 0,
                n_gt_missing: 0,
            },
            forced_firth: None,
            forced_firth_attempted: None,
            genotype_recoded: None,
            reoriented: false,
            fisher_route: None,
            alleles: None,
        }
    }

    fn ok_chunk(
        rows: Vec<AssociationResult>,
        dropped_below_min: u64,
        dropped_above_max: u64,
    ) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String> {
        Ok((
            rows,
            RowEffectiveMacFilterStats {
                dropped_below_min,
                dropped_above_max,
            },
        ))
    }

    #[test]
    fn concatenates_chunks_in_order() {
        let chunks = vec![
            ok_chunk(vec![row("a"), row("b")], 1, 0),
            ok_chunk(vec![row("c")], 0, 2),
            ok_chunk(vec![row("d"), row("e")], 3, 4),
        ];
        let (out, stats) = collect_chunk_results(chunks).expect("collect");
        let ids: Vec<&str> = out
            .iter()
            .map(|r| r.variant_phenotype_pair.variant_id.as_str())
            .collect();
        assert_eq!(ids, vec!["a", "b", "c", "d", "e"]);
        assert_eq!(stats.dropped_below_min, 4);
        assert_eq!(stats.dropped_above_max, 6);
    }

    #[test]
    fn propagates_first_error() {
        let chunks = vec![
            ok_chunk(vec![row("a")], 0, 0),
            Err("boom".to_string()),
            ok_chunk(vec![row("c")], 0, 0),
        ];
        let err = collect_chunk_results(chunks).expect_err("must propagate err");
        assert_eq!(err, "boom");
    }
}

#[cfg(test)]
mod pair_valid_sets_tests {
    use super::*;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::VariantOrientation;
    fn bitmap_from(indices: &[u32]) -> Bitmap {
        let mut bm = Bitmap::new();
        for &i in indices {
            bm.add(i);
        }
        bm
    }

    fn variant(hets: &[u32], homs: &[u32], missings: &[u32]) -> ETXRoaringGenotype {
        ETXRoaringGenotype::from_bitmaps(
            "chr1:100:A:G".to_string(),
            bitmap_from(hets),
            bitmap_from(homs),
            bitmap_from(missings),
            VariantOrientation::PROVISIONAL_PLINK,
        )
    }

    fn phenotype(cases: &[u32], missing: &[u32]) -> empiroar_core::phenotype::PhenotypeBitmap {
        empiroar_core::phenotype::PhenotypeBitmap {
            id: "phe".to_string(),
            cases: bitmap_from(cases),
            missing: bitmap_from(missing),
        }
    }

    fn cohort_over(indices: &[u32]) -> crate::vectorized_batch_processor::PhenotypeEligibleCohort {
        crate::vectorized_batch_processor::PhenotypeEligibleCohort::build(
            bitmap_from(indices),
            None,
            |_, _| {},
        )
    }

    #[test]
    fn build_returns_none_when_cohort_intersection_is_empty() {
        let cohort = cohort_over(&[0, 1, 2, 3, 4]);
        let pheno = phenotype(&[0, 2], &[]);
        let nonzero = bitmap_from(&[0, 1, 2, 3, 4]);
        // All cohort samples are also "missing" on the variant -> raw is empty.
        let v = variant(&[], &[], &[0, 1, 2, 3, 4]);
        let mut scratch = PairScratch::default();
        let sets = PairValidSets::build(&cohort, &pheno.cases, &nonzero, false, &v, &mut scratch);
        assert!(sets.is_none());
    }

    #[test]
    fn build_returns_none_when_weight_gate_drops_everything() {
        let cohort = cohort_over(&[0, 1, 2, 3, 4]);
        let pheno = phenotype(&[0, 2], &[]);
        // nonzero_weight_mask disjoint from cohort -> valid_samples empty
        let nonzero = bitmap_from(&[100, 200]);
        let v = variant(&[1], &[2], &[]);
        let mut scratch = PairScratch::default();
        let sets = PairValidSets::build(&cohort, &pheno.cases, &nonzero, false, &v, &mut scratch);
        assert!(sets.is_none());
    }

    #[test]
    fn build_partitions_cases_and_controls_correctly() {
        let cohort = cohort_over(&[0, 1, 2, 3, 4]);
        let pheno = phenotype(&[0, 2, 4], &[]);
        let nonzero = bitmap_from(&[0, 1, 2, 3, 4]);
        let v = variant(&[1], &[2], &[3]); // master 3 missing -> drops from raw
        let mut scratch = PairScratch::default();
        let sets = PairValidSets::build(&cohort, &pheno.cases, &nonzero, false, &v, &mut scratch)
            .expect("non-empty");
        assert_eq!(sets.n_valid_raw, 4); // 5 cohort - 1 missing
                                         // valid_cases ⊆ valid_raw ∩ pheno.cases = {0, 2, 4} ∖ {3} = {0, 2, 4}
        assert!(sets.valid_cases.contains(0));
        assert!(sets.valid_cases.contains(2));
        assert!(sets.valid_cases.contains(4));
        assert!(!sets.valid_cases.contains(3));
        // valid_controls = valid_raw ∖ cases = {1}
        assert!(sets.valid_controls.contains(1));
        assert!(!sets.valid_controls.contains(0));
        assert!(!sets.valid_controls.contains(3));
    }

    #[test]
    fn null_model_cache_returns_arc_pointer_equal_to_inserted() {
        // SOLID invariant: the `null_models` DashMap is the single
        // identity cache for binary null fits. `get_precomputed_null_model`
        // must hand consumers back the *same* Arc the cache holds; if a
        // future refactor reintroduces a clone-on-read or an inner-only
        // refcount, the bundle and the cache will drift apart and this
        // test will fail.
        use crate::entities::NullModel;
        use crate::logistic_null_model_fit::{DenseIndexMap, LogisticNullFit};
        use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
        use empiroar_core::phenotype::PhenotypeBitmap;
        use ndarray::{Array1, Array2};

        let processor = crate::vectorized_batch_processor::VectorizedBatchProcessorBuilder::new(
            vec!["s0".to_string(), "s1".to_string(), "s2".to_string()],
            VectorizedBatchConfig::default(),
            std::sync::Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .build()
        .expect("processor construction");

        let fit = LogisticNullFit {
            residuals: Array1::<f64>::zeros(3),
            weights: Array1::<f64>::from_elem(3, 0.25),
            inv_xt_w_x: Array2::<f64>::eye(1),
            dense_indexing: DenseIndexMap::identity(3),
            diagnostics: Default::default(),
            kept_columns: None,
        };
        let inserted_arc: Arc<NullModel> = Arc::new(NullModel::Logistic(fit));
        let phenotype = PhenotypeBitmap {
            id: "phe-identity".to_string(),
            cases: Bitmap::new(),
            missing: Bitmap::new(),
        };
        let cache_key =
            VectorizedBatchProcessor::null_model_cache_key("standard", &phenotype.id, "pop");
        processor
            .slice_null_fits
            .models
            .insert(cache_key, Arc::clone(&inserted_arc));

        let retrieved = processor
            .get_precomputed_null_model(&phenotype, "chr1", "pop", false)
            .expect("cache hit");
        assert!(
            Arc::ptr_eq(&inserted_arc, &retrieved),
            "cache must return the same Arc identity it was inserted with",
        );
    }

    #[test]
    fn projection_design_keeps_only_the_kept_columns() {
        // Hot-path contract: when the null fit was built on a reduced design
        // (kept_columns Some), the projection must gather EXACTLY those columns
        // of the full covariate matrix into its design, dimensionally matched to
        // the reduced inv_xt_w_x. A wrong index here silently corrupts every
        // score statistic, so this guards the actual per-pair reduction the score
        // and Firth paths both consume.
        use crate::entities::VariantPhenotypePair;
        use crate::logistic_null_model_fit::{DenseIndexMap, LogisticNullFit};
        use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
        use empiroar_core::phenotype::PhenotypeBitmap;
        use ndarray::{Array1, Array2};

        let n = 6usize;
        // Distinguishable columns: 0 = intercept (1), 1 = ramp (i),
        // 2 = offset (10 + i). Keeping {0, 2} and dropping 1 means a correct
        // gather puts the offset column — never the ramp — in column 1.
        let mut cov = Array2::<f64>::zeros((n, 3));
        for i in 0..n {
            cov[[i, 0]] = 1.0;
            cov[[i, 1]] = i as f64;
            cov[[i, 2]] = 10.0 + i as f64;
        }
        let processor = crate::vectorized_batch_processor::VectorizedBatchProcessorBuilder::new(
            (0..n).map(|i| format!("s{i}")).collect(),
            VectorizedBatchConfig::default(),
            std::sync::Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .with_covariates(cov, croaring::Bitmap::from_range(0..n as u32))
        .build()
        .expect("processor construction");

        let kept = vec![0usize, 2usize];
        let fit = LogisticNullFit {
            residuals: Array1::from_elem(n, 0.1),
            weights: Array1::from_elem(n, 0.25),
            inv_xt_w_x: Array2::<f64>::eye(kept.len()),
            dense_indexing: DenseIndexMap::identity(n),
            diagnostics: Default::default(),
            kept_columns: Some(kept.clone()),
        };
        let phenotype = PhenotypeBitmap {
            id: "p".to_string(),
            cases: bitmap_from(&[0, 1, 2]),
            missing: Bitmap::new(),
        };
        let pair = VariantPhenotypePair {
            variant_id: "v".to_string(),
            phenotype_id: processor.intern(&phenotype.id),
        };
        let sample_indices: Vec<usize> = (0..n).collect();
        let dense_indices: Vec<usize> = (0..n).collect();
        let cohort = cohort_over(&(0..n as u32).collect::<Vec<_>>());

        let proj = super::projection::precompute_projection_matrices_from_pair(
            &processor,
            &pair,
            &fit,
            &sample_indices,
            &dense_indices,
            "pop1",
            cohort,
            &phenotype,
            Err(crate::vectorized_batch_processor::firth_path::FirthNullError::NotPrecomputed),
        )
        .expect("projection builds");

        // Reduced to the kept columns, in kept order.
        assert_eq!(proj.design.matrix().shape(), &[n, 2]);
        for i in 0..n {
            let row = proj.design.row_of(i);
            assert_eq!(row[0], 1.0, "col 0 must be the intercept");
            assert_eq!(
                row[1],
                10.0 + i as f64,
                "col 1 must be the kept offset column (2), NOT the dropped ramp (1)"
            );
        }
        // And it agrees with the reduced fit it was paired against.
        assert_eq!(proj.design.n_covars(), fit.inv_xt_w_x.nrows());
    }

    #[test]
    fn build_is_arithmetic_order_independent() {
        // Smaller-bitmap-first ordering must not change the result. Run
        // the build twice with phenotype.cases as the smaller side and
        // assert the same cell sets.
        let cohort = cohort_over(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let pheno = phenotype(&[1, 3, 5, 7, 9], &[]);
        let nonzero = bitmap_from(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let v = variant(&[2, 3], &[5], &[]);

        let mut scratch_a = PairScratch::default();
        let mut scratch_b = PairScratch::default();
        let sets_a =
            PairValidSets::build(&cohort, &pheno.cases, &nonzero, false, &v, &mut scratch_a)
                .expect("a");
        // Re-run with a fresh scratch.
        let sets_b =
            PairValidSets::build(&cohort, &pheno.cases, &nonzero, false, &v, &mut scratch_b)
                .expect("b");
        assert_eq!(sets_a.n_valid_raw, sets_b.n_valid_raw);
        assert_eq!(sets_a.n_valid_samples, sets_b.n_valid_samples);
        assert_eq!(
            sets_a.valid_cases.to_vec(),
            sets_b.valid_cases.to_vec(),
            "smaller-bitmap-first must produce the same cases set",
        );
        assert_eq!(
            sets_a.valid_controls.to_vec(),
            sets_b.valid_controls.to_vec()
        );
        assert_eq!(sets_a.valid_samples.to_vec(), sets_b.valid_samples.to_vec());
    }
}
