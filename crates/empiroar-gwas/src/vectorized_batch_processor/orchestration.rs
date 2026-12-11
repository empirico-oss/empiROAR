use super::*;
use crate::entities::LocoSkipCause;
use crate::loco_offset_repo::{
    AbsentLocoOffsets, LocoCoverage, LocoCoverageError, MissingLocoOffsets,
};

pub(super) fn process_binary_within(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    selection: super::variant_selection::VariantSelection<'_>,
    phenotypes: &[PhenotypeBitmap],
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
    complement_scope: super::shared::ComplementScope<'_>,
) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String> {
    debug!(
        "Starting ancestry-specific binary trait processing for '{}' ({} variants, {} phenotypes)",
        sample_set_id,
        variants.len(),
        phenotypes.len()
    );
    super::score_path::process_variants_optimized_within(
        processor,
        variants,
        selection,
        phenotypes,
        sample_filter,
        sample_set_id,
        complement_scope,
    )
}

pub(super) fn process_batches_concurrent(
    processor: &VectorizedBatchProcessor,
    variant_batches: Vec<Vec<ETXRoaringGenotype>>,
    phenotypes: &[PhenotypeBitmap],
) -> Result<Vec<AssociationResult>, Box<dyn Error>> {
    let processing_start = Instant::now();
    #[cfg_attr(not(feature = "otel"), allow(clippy::let_unit_value))]
    let otel_cx = otel_capture_context!();
    #[cfg(feature = "otel")]
    let tracing_parent = tracing::Span::current();
    let results: Result<Vec<_>, String> = variant_batches
        .into_par_iter()
        .enumerate()
        .map(
            |(_batch_idx, variant_batch)| -> Result<Vec<AssociationResult>, String> {
                check_statistical_task_head()?;
                #[cfg(feature = "otel")]
                let _parent_span = tracing_parent.clone();
                #[cfg(feature = "otel")]
                let _entered = _parent_span.enter();
                otel_attach_context!(otel_cx);
                let batch_start = Instant::now();
                let batch_len = variant_batch.len();
                let batch_results = processor.process_variants_optimized(
                    &variant_batch,
                    super::variant_selection::VariantSelection::all(batch_len),
                    phenotypes,
                    &SampleFilterBuilder::new(processor.full_sample_set.clone()),
                    "all_samples",
                )?;
                let _batch_time = batch_start.elapsed();
                Ok(batch_results)
            },
        )
        .collect();

    let flattened_results: Vec<AssociationResult> = results
        .map_err(|e| Box::new(std::io::Error::other(e)) as Box<dyn Error>)?
        .into_iter()
        .flatten()
        .collect();

    let total_time = processing_start.elapsed();
    let firth_optimizations = flattened_results
        .iter()
        .filter(|r| r.regression_type == RegressionType::FirthRegression)
        .count();

    debug!(
        "BATCH PROCESSING COMPLETED: {} variants processed in {:.2?}",
        flattened_results.len(),
        total_time
    );
    if firth_optimizations > 0 {
        debug!(
            "   Applied carrier-based optimization to {} Firth regression variants",
            firth_optimizations
        );
    }

    Ok(flattened_results)
}

pub(super) fn process_variant_block_optimized(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    phenotypes: &[PhenotypeBitmap],
) -> Result<Vec<AssociationResult>, Box<dyn Error>> {
    if variants.is_empty() || phenotypes.is_empty() {
        return Ok(Vec::new());
    }

    let block_start = std::time::Instant::now();
    let common_valid_samples =
        compute_common_valid_samples_batch(variants, phenotypes, &processor.full_sample_set);

    let n_common_valid = common_valid_samples.cardinality() as usize;
    if n_common_valid < 10 {
        return Err("Insufficient common valid samples for variant block".into());
    }

    let sample_indices: Vec<usize> = common_valid_samples
        .iter()
        .map(|idx| idx as usize)
        .collect();
    let covariates_full = processor
        .covariate_matrix
        .as_ref()
        .map(|x| x.view().to_owned())
        .unwrap_or_else(|| Array2::ones((processor.master_sample_ids.len(), 1)));

    let contiguous_block = ContiguousBlock::from_variants_batch(
        variants,
        phenotypes,
        &covariates_full,
        &sample_indices,
    )?;
    debug!("{}", contiguous_block.memory_info());

    if !contiguous_block.verify_contiguity() {
        warn!("Block memory layout not optimal - may impact performance");
    }

    let _block_time = block_start.elapsed();
    Ok(Vec::new())
}

/// Outcome of the per-ancestry LOCO coverage filter. Skip counts are
/// reported alongside the surviving binary phenotype indices so the runner
/// can log the post-filter dimensions; the structured per-triplet skip
/// records flow through the processor's [`GwasErrorRecorder`] so
/// they are not duplicated here.
#[derive(Debug, Default)]
pub struct LocoCoverageFilterOutcome {
    pub valid_binary_indices: Vec<usize>,
    pub skipped_binary_count: usize,
    pub skipped_quantitative_count: usize,
}

/// Classify every binary and quantitative phenotype's LOCO coverage for
/// `sample_set_id`. Binary phenotypes that pass have their indices returned.
///
/// A pair with missing offsets ([`LocoSkipCause::is_missing_offset`]) fails
/// the call under
/// [`MissingLocoOffsets::Fail`] with [`LocoCoverageError::Absent`], naming
/// every such pair of the set; nothing is recorded or declined. Otherwise every failing pair (binary or QT) is
/// recorded once per `(sample_set, phenotype, chromosome)` triplet as
/// `loco_skip` with its [`LocoSkipCause`] via the run-shared
/// [`GwasErrorRecorder`] (one entry per chromosome in
/// `required_chromosomes`) and declined on the processor so downstream binary
/// and QT kernels share the same skip decision. A sparse partition
/// ([`LocoSkipCause::BelowMinSamples`]) is always recorded, never fatal.
///
/// Coverage is counted over the master indices in `ancestry`. When no LOCO
/// offsets are configured the filter is a no-op and returns every binary
/// index. Also fails when counting reads a file that cannot be read.
pub(crate) fn filter_phenotypes_with_loco_for_ancestry(
    processor: &VectorizedBatchProcessor,
    binary_phenotypes: &[&PhenotypeBitmap],
    quantitative_ids: &[String],
    sample_set_id: &str,
    required_chromosomes: &[String],
    ancestry: &Bitmap,
    min_samples: usize,
) -> Result<LocoCoverageFilterOutcome, LocoCoverageError> {
    let Some(source) = processor.loco.as_ref() else {
        return Ok(LocoCoverageFilterOutcome {
            valid_binary_indices: (0..binary_phenotypes.len()).collect(),
            skipped_binary_count: 0,
            skipped_quantitative_count: 0,
        });
    };
    let coverage = source
        .coverage(sample_set_id, ancestry)
        .map_err(LocoCoverageError::Read)?;
    let classify = |phenotype_id: &str| match coverage.classify(
        phenotype_id,
        required_chromosomes,
        min_samples,
    ) {
        LocoCoverage::Sufficient => None,
        LocoCoverage::Missing { cause, reason } => Some((cause, reason)),
    };
    let binary: Vec<Option<(LocoSkipCause, String)>> = binary_phenotypes
        .iter()
        .map(|phenotype| classify(&phenotype.id))
        .collect();
    let quantitative: Vec<Option<(LocoSkipCause, String)>> = quantitative_ids
        .iter()
        .map(|phenotype_id| classify(phenotype_id))
        .collect();
    let skipped = || {
        let binary = binary_phenotypes
            .iter()
            .map(|phenotype| phenotype.id.as_str())
            .zip(&binary);
        let quantitative = quantitative_ids
            .iter()
            .map(String::as_str)
            .zip(&quantitative);
        binary
            .chain(quantitative)
            .filter_map(|(phenotype_id, missing)| {
                missing
                    .as_ref()
                    .map(|(cause, reason)| (phenotype_id, *cause, reason.as_str()))
            })
    };
    if processor.config.missing_loco_offsets == MissingLocoOffsets::Fail {
        let phenotypes: Vec<(String, String)> = skipped()
            .filter(|(_, cause, _)| cause.is_missing_offset())
            .map(|(phenotype_id, _, reason)| (phenotype_id.to_string(), reason.to_string()))
            .collect();
        if !phenotypes.is_empty() {
            return Err(LocoCoverageError::Absent(AbsentLocoOffsets {
                sample_set_id: sample_set_id.to_string(),
                phenotypes,
            }));
        }
    }

    let recorder = processor.error_recorder().clone();
    let interner = processor.string_interner();
    let sample_set_arc = interner.intern(sample_set_id);
    let chrom_arcs: Vec<std::sync::Arc<str>> = required_chromosomes
        .iter()
        .map(|c| interner.intern(c))
        .collect();
    for (phenotype_id, cause, reason) in skipped() {
        warn!("Skipping phenotype '{phenotype_id}' for ancestry '{sample_set_id}': {reason}");
        processor.decline_pair(sample_set_id, phenotype_id);
        let detail = format!("Missing LOCO offsets: {reason}");
        crate::error_ledger::record_chromosome_fanout_with_payload(
            recorder.as_ref(),
            &sample_set_arc,
            &interner.intern(phenotype_id),
            &chrom_arcs,
            crate::entities::GwasErrorKind::LocoSkip,
            &crate::entities::GwasErrorPayload::LocoSkip { cause },
            Some(detail.as_str()),
        );
    }

    let valid_binary_indices: Vec<usize> = binary
        .iter()
        .enumerate()
        .filter_map(|(idx, missing)| missing.is_none().then_some(idx))
        .collect();
    let skipped_binary_count = binary_phenotypes.len() - valid_binary_indices.len();
    let skipped_quantitative_count = quantitative.iter().filter(|m| m.is_some()).count();
    debug!(
        "LOCO coverage filter for ancestry '{}': {} binary valid, {} quantitative checked, {} total skipped",
        sample_set_id,
        valid_binary_indices.len(),
        quantitative_ids.len(),
        skipped_binary_count + skipped_quantitative_count
    );

    Ok(LocoCoverageFilterOutcome {
        valid_binary_indices,
        skipped_binary_count,
        skipped_quantitative_count,
    })
}

/// Decline every binary phenotype that has no cases or no controls among the
/// samples its `sample_set_id` null model would be fit on, and return the
/// phenotypes left to fit.
///
/// A constant response has no finite logistic maximum-likelihood intercept, so
/// fitting it, consulting its LOCO coverage, or scoring its variants produces
/// only failures and, under `--always-fisher-exact`, Fisher rows for a test
/// with nothing to compare. Each declined pair is recorded once per
/// chromosome in `required_chromosomes` and declined on the processor, which
/// the block selectors consult.
///
/// One finite-covariate pass per sample set plus two bitmap cardinalities per
/// phenotype. Called once per ancestry per phenotype pass, before any fit.
pub(crate) fn decline_degenerate_binary_phenotypes<'a>(
    processor: &VectorizedBatchProcessor,
    binary_phenotypes: &'a [PhenotypeBitmap],
    sample_set_id: &str,
    ancestry_bitmap: Option<&Bitmap>,
    required_chromosomes: &[String],
) -> Vec<&'a PhenotypeBitmap> {
    if binary_phenotypes.is_empty() {
        return Vec::new();
    }
    let eligible = super::null_model::null_model_eligible_samples(processor, ancestry_bitmap);
    // An empty cohort is not a degenerate response; its own failure
    // (`empty_ancestry_intersection`, or a fit with too few samples) names it.
    if eligible.is_empty() {
        return binary_phenotypes.iter().collect();
    }
    let recorder = processor.error_recorder().clone();
    let interner = processor.string_interner();
    let sample_set_arc = interner.intern(sample_set_id);
    let chrom_arcs: Vec<std::sync::Arc<str>> = required_chromosomes
        .iter()
        .map(|c| interner.intern(c))
        .collect();

    let mut analyzable = Vec::with_capacity(binary_phenotypes.len());
    for phenotype in binary_phenotypes {
        let Some(degenerate) = phenotype
            .case_control_counts(&eligible)
            .degenerate_response()
        else {
            analyzable.push(phenotype);
            continue;
        };
        warn!(
            "Skipping binary phenotype '{}' for ancestry '{}': degenerate null model, {}",
            phenotype.id, sample_set_id, degenerate
        );
        processor.decline_pair(sample_set_id, &phenotype.id);
        let detail = format!("Degenerate null model: {degenerate}");
        crate::error_ledger::record_chromosome_fanout(
            recorder.as_ref(),
            &sample_set_arc,
            &interner.intern(&phenotype.id),
            &chrom_arcs,
            crate::entities::GwasErrorKind::DegenerateNullModel,
            Some(detail.as_str()),
        );
    }
    analyzable
}

pub(super) fn process_variants_with_sample_filter(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    selection: super::variant_selection::VariantSelection<'_>,
    phenotypes: &[PhenotypeBitmap],
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
) -> Result<Vec<AssociationResult>, String> {
    processor
        .process_variants_optimized_with_row_filter_stats(
            variants,
            selection,
            phenotypes,
            sample_filter,
            sample_set_id,
        )
        .map(|(rows, _stats)| rows)
}

#[inline]
pub(super) fn get_performance_stats(_processor: &VectorizedBatchProcessor) -> String {
    "Vectorized Processor: High-performance matrix-based GWAS processing enabled".to_string()
}

pub(super) fn log_data_shapes_for_ancestry(
    processor: &VectorizedBatchProcessor,
    sample_set_id: &str,
    phenotypes: &[PhenotypeBitmap],
    sample_filter: &SampleFilterBuilder,
) {
    debug!("=== ANCESTRY DATA SHAPES: {} ===", sample_set_id);
    debug!("   Binary phenotypes: {}", phenotypes.len());
    let qt_cache_opt = processor
        .loaded_phenotypes()
        .map(|index| index.quantitative());
    debug!(
        "   Quantitative phenotypes: {}",
        qt_cache_opt.map(|qt| qt.len()).unwrap_or(0)
    );
    debug!(
        "   Master sample IDs: {}",
        processor.master_sample_ids.len()
    );
    debug!(
        "   Valid samples for ancestry: {}",
        sample_filter.count_valid_samples()
    );

    if let Some(cov_matrix) = processor.covariate_matrix.as_ref() {
        debug!(
            "   Covariate matrix: {} × {}",
            cov_matrix.nrows(),
            cov_matrix.ncols()
        );
    }

    debug!(
        "   LOCO offsets: {}",
        if processor.loco.is_some() {
            "configured"
        } else {
            "not configured"
        }
    );

    for (idx, phenotype) in phenotypes.iter().enumerate() {
        let valid_cases = phenotype.cases.cardinality();
        let missing_samples = phenotype.missing.cardinality();
        debug!(
            "   Binary phenotype {}: '{}' - {} cases, {} missing",
            idx + 1,
            phenotype.id,
            valid_cases,
            missing_samples
        );
    }

    if let Some(qt_cache) = qt_cache_opt {
        for (idx, (phenotype_id, (_values, missing_mask))) in qt_cache.iter().enumerate() {
            let n_valid = missing_mask.iter().filter(|&&x| !x).count();
            let n_missing = missing_mask.iter().filter(|&&x| x).count();
            debug!(
                "   Quantitative phenotype {}: '{}' - {} valid, {} missing",
                idx + 1,
                phenotype_id,
                n_valid,
                n_missing,
            );
        }
    }

    debug!(
        "   POST-INTERSECTION DATA SHAPES for ancestry '{}':",
        sample_set_id
    );

    let ancestry_sample_indices: Vec<usize> =
        if let Some(ancestry_bitmap) = sample_filter.get_ancestry_bitmap() {
            ancestry_bitmap.iter().map(|idx| idx as usize).collect()
        } else {
            (0..processor.master_sample_ids.len()).collect()
        };
    let ancestry_sample_count = ancestry_sample_indices.len();

    if let Some(cov_matrix) = processor.covariate_matrix.as_ref() {
        let filtered_cov_shape = (ancestry_sample_count, cov_matrix.ncols());
        debug!(
            "     Filtered covariate matrix: {} × {} (after ancestry filter)",
            filtered_cov_shape.0, filtered_cov_shape.1
        );
    }

    for (idx, phenotype) in phenotypes.iter().enumerate() {
        let total_missing = phenotype.missing.cardinality();
        let total_valid = processor.master_sample_ids.len() as u64 - total_missing;

        let ancestry_valid_samples: Vec<usize> = ancestry_sample_indices
            .iter()
            .filter(|&&i| !phenotype.missing.contains(i as u32))
            .cloned()
            .collect();
        let ancestry_cases: usize = ancestry_valid_samples
            .iter()
            .filter(|&&i| phenotype.cases.contains(i as u32))
            .count();
        let ancestry_controls = ancestry_valid_samples.len() - ancestry_cases;

        debug!(
            "     Binary phenotype[{}] '{}': {} total -> {} ancestry ({} cases, {} controls)",
            idx + 1,
            phenotype.id,
            total_valid,
            ancestry_valid_samples.len(),
            ancestry_cases,
            ancestry_controls
        );
    }

    if let Some(qt_cache) = qt_cache_opt {
        for (idx, (phenotype_id, (values, missing_mask))) in qt_cache.iter().enumerate() {
            let total_valid = missing_mask.iter().filter(|&&x| !x).count();

            let ancestry_qt_valid: usize = ancestry_sample_indices
                .iter()
                .filter(|&&i| !missing_mask[i])
                .count();

            debug!(
                "     Quantitative phenotype[{}] '{}': {} total -> {} ancestry (values len: {})",
                idx + 1,
                phenotype_id,
                total_valid,
                ancestry_qt_valid,
                values.len()
            );

            let n_finite = values.iter().filter(|&&x| x.is_finite()).count();
            if n_finite < total_valid {
                debug!(
                    "        LOCO-aligned values: {} finite / {} total",
                    n_finite, total_valid
                );
            } else {
                debug!("        All values finite: {} / {}", n_finite, total_valid);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loco_offset_repo::LocoOffsetData;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
    use ndarray::{Array1, Array2};

    // -------------------------------------------------------------------------
    // LOCO skip-set lifecycle and unified filter coverage
    // -------------------------------------------------------------------------

    use empiroar_core::phenotype::PhenotypeBitmap;
    use empiroar_identity::sample_utils::SampleFilterBuilder;
    use std::collections::HashMap;

    fn empty_phenotype_bitmap(id: &str) -> PhenotypeBitmap {
        PhenotypeBitmap {
            id: id.to_string(),
            cases: Bitmap::new(),
            missing: Bitmap::new(),
        }
    }

    /// Builds a repo with one `(sample_set_id, phenotype_id)` pair carrying the
    /// given chromosomes, each populated with the same per-sample offsets.
    fn repo_with_pair(
        sample_set_id: &str,
        phenotype_id: &str,
        chromosomes: &[&str],
        sample_offsets: &[(&str, f64)],
    ) -> LocoOffsetRepository {
        let mut repo = LocoOffsetRepository::new();
        let mut chromosome_offsets: HashMap<String, HashMap<String, f64>> = HashMap::new();
        for chr in chromosomes {
            let mut chr_map = HashMap::new();
            for (sid, value) in sample_offsets {
                chr_map.insert((*sid).to_string(), *value);
            }
            chromosome_offsets.insert((*chr).to_string(), chr_map);
        }
        let master_sample_ids: Vec<String> = sample_offsets
            .iter()
            .map(|(sample_id, _)| (*sample_id).to_string())
            .collect();
        repo.insert_for_test(
            sample_set_id.to_string(),
            phenotype_id.to_string(),
            LocoOffsetData {
                chromosome_offsets,
                sample_ids: master_sample_ids.clone(),
            },
            &master_sample_ids,
        );
        repo
    }

    fn processor_with_repo(
        master_sample_ids: Vec<String>,
        repo: LocoOffsetRepository,
        missing_loco_offsets: MissingLocoOffsets,
    ) -> VectorizedBatchProcessor {
        VectorizedBatchProcessorBuilder::new(
            master_sample_ids,
            VectorizedBatchConfig {
                missing_loco_offsets,
                ..VectorizedBatchConfig::default()
            },
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .with_loco_offset_repository(Arc::new(repo))
        .build()
        .expect("processor construction should succeed")
    }

    #[test]
    fn test_decline_pair_is_idempotent_and_observable() {
        let processor = VectorizedBatchProcessorBuilder::new(
            vec!["s1".to_string()],
            VectorizedBatchConfig::default(),
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .build()
        .expect("processor construction should succeed");

        processor.decline_pair("pop1", "p1");
        processor.decline_pair("pop1", "p1");

        assert!(processor.is_pair_declined("pop1", "p1"));
        assert!(!processor.is_pair_declined("pop2", "p1"));
        assert!(!processor.is_pair_declined("pop1", "p2"));
        assert_eq!(
            processor.declined.pair_count(),
            1,
            "duplicate record calls must collapse to one entry"
        );
    }

    #[test]
    fn test_filter_declines_missing_pairs_for_both_trait_types() {
        // Repo only has offsets for `p_present`. The filter must decline both
        // `p_missing` (binary) and `p_missing_qt` (quantitative) in the same
        // registry, so the QT path's `is_pair_declined` consult and the BT
        // path's filter-level skip share one source of truth.
        let repo = repo_with_pair(
            "pop1",
            "p_present",
            &["chr1"],
            &[("s1", 0.1), ("s2", 0.2), ("s3", 0.3)],
        );
        let master = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];
        let processor = processor_with_repo(master.clone(), repo, MissingLocoOffsets::Skip);

        let present = empty_phenotype_bitmap("p_present");
        let missing = empty_phenotype_bitmap("p_missing");
        let quantitative_ids = vec!["p_missing_qt".to_string()];

        let outcome = processor
            .filter_phenotypes_with_loco_for_ancestry(
                &[&present, &missing],
                &quantitative_ids,
                "pop1",
                &["chr1".to_string()],
                &Bitmap::from_range(0..3),
                1,
            )
            .expect("resident offsets are counted");

        assert_eq!(
            outcome.valid_binary_indices,
            vec![0],
            "only p_present survives"
        );
        assert_eq!(outcome.skipped_binary_count, 1);
        assert_eq!(outcome.skipped_quantitative_count, 1);
        assert!(processor.is_pair_declined("pop1", "p_missing"));
        assert!(processor.is_pair_declined("pop1", "p_missing_qt"));
        assert!(!processor.is_pair_declined("pop1", "p_present"));
    }

    #[test]
    fn test_filter_refuses_absent_partitions_by_default_and_declines_nothing() {
        let repo = repo_with_pair("pop1", "p_present", &["chr1"], &[("s1", 0.1), ("s2", 0.2)]);
        let processor = processor_with_repo(
            vec!["s1".to_string(), "s2".to_string()],
            repo,
            MissingLocoOffsets::Fail,
        );
        let present = empty_phenotype_bitmap("p_present");
        let missing = empty_phenotype_bitmap("p_missing");

        let error = processor
            .filter_phenotypes_with_loco_for_ancestry(
                &[&present, &missing],
                &["qt_missing".to_string()],
                "pop1",
                &["chr1".to_string()],
                &Bitmap::from_range(0..2),
                1,
            )
            .expect_err("absent partitions fail by default");

        let LocoCoverageError::Absent(absent) = error else {
            panic!("expected an absent-offset refusal, got {error:?}");
        };
        assert_eq!(absent.sample_set_id, "pop1");
        let phenotypes: Vec<&str> = absent
            .phenotypes
            .iter()
            .map(|(id, _)| id.as_str())
            .collect();
        assert_eq!(phenotypes, ["p_missing", "qt_missing"]);
        assert!(!processor.is_pair_declined("pop1", "p_missing"));
    }

    #[test]
    fn test_a_refusal_names_only_the_absent_pairs_of_a_set_with_a_sparse_one() {
        let repo = repo_with_pair(
            "pop1",
            "p_sparse",
            &["chr1"],
            &[("s1", 0.1), ("s2", f64::NAN)],
        );
        let processor = processor_with_repo(
            vec!["s1".to_string(), "s2".to_string()],
            repo,
            MissingLocoOffsets::Fail,
        );
        let sparse = empty_phenotype_bitmap("p_sparse");
        let missing = empty_phenotype_bitmap("p_missing");

        let error = processor
            .filter_phenotypes_with_loco_for_ancestry(
                &[&sparse, &missing],
                &[],
                "pop1",
                &["chr1".to_string()],
                &Bitmap::from_range(0..2),
                2,
            )
            .expect_err("the absent pair fails the set");

        let LocoCoverageError::Absent(absent) = error else {
            panic!("expected an absent-offset refusal, got {error:?}");
        };
        let phenotypes: Vec<&str> = absent
            .phenotypes
            .iter()
            .map(|(id, _)| id.as_str())
            .collect();
        assert_eq!(phenotypes, ["p_missing"]);
        assert!(!processor.is_pair_declined("pop1", "p_sparse"));
    }

    #[test]
    fn test_filter_records_a_sparse_partition_under_the_default_policy() {
        let repo = repo_with_pair(
            "pop1",
            "p_sparse",
            &["chr1"],
            &[("s1", 0.1), ("s2", f64::NAN)],
        );
        let processor = processor_with_repo(
            vec!["s1".to_string(), "s2".to_string()],
            repo,
            MissingLocoOffsets::Fail,
        );
        let sparse = empty_phenotype_bitmap("p_sparse");

        let outcome = processor
            .filter_phenotypes_with_loco_for_ancestry(
                &[&sparse],
                &[],
                "pop1",
                &["chr1".to_string()],
                &Bitmap::from_range(0..2),
                2,
            )
            .expect("a sparse partition is not a missing offset");

        assert!(outcome.valid_binary_indices.is_empty());
        assert!(processor.is_pair_declined("pop1", "p_sparse"));
    }

    #[test]
    fn test_clear_sample_set_caches_clears_only_target_sample_set_skips() {
        let processor = VectorizedBatchProcessorBuilder::new(
            vec!["s1".to_string()],
            VectorizedBatchConfig::default(),
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .build()
        .expect("processor construction should succeed");

        processor.decline_pair("pop1", "p1");
        processor.decline_pair("pop1", "p2");
        processor.decline_pair("pop2", "p1");
        processor.decline_quantitative_floor("pop1", "qt", 2, 3);
        processor.decline_quantitative_floor("pop2", "qt", 4, 10);

        processor.clear_sample_set_caches("pop1");

        assert!(!processor.is_pair_declined("pop1", "p1"));
        assert!(!processor.is_pair_declined("pop1", "p2"));
        assert!(processor.quantitative_floor_count("pop1", "qt").is_none());
        assert!(
            processor.is_pair_declined("pop2", "p1"),
            "skips for other sample sets must persist after a targeted clear"
        );
        assert_eq!(
            processor.quantitative_floor_count("pop2", "qt"),
            Some((4, 10))
        );
    }

    // -------------------------------------------------------------------------
    // Hard-error propagation when LOCO lookup fails after the coverage filter
    // would have run. Both tests deliberately bypass the filter to simulate a
    // corruption signal (concurrent repo mutation, partial parquet, chromosome
    // mismatch between filter and fit time, etc.).
    // -------------------------------------------------------------------------

    fn build_test_processor_with_repo_for_pop1_pheno1_chr1() -> VectorizedBatchProcessor {
        let n_samples = 20usize;
        let master: Vec<String> = (0..n_samples).map(|i| format!("s{}", i)).collect();
        let sample_offsets: Vec<(&str, f64)> = (0..n_samples)
            .map(|i| (master[i].as_str(), 0.01 * i as f64))
            .collect();
        let repo = repo_with_pair("pop1", "pheno1", &["chr1"], &sample_offsets);

        let mut covariates = Array2::<f64>::zeros((n_samples, 1));
        for i in 0..n_samples {
            covariates[[i, 0]] = 1.0;
        }
        VectorizedBatchProcessorBuilder::new(
            master,
            VectorizedBatchConfig::default(),
            Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .with_loco_offset_repository(Arc::new(repo))
        .with_covariates(covariates, Bitmap::from_range(0..n_samples as u32))
        .build()
        .expect("processor construction should succeed")
    }

    #[test]
    fn test_null_model_propagates_error_when_loco_lookup_fails_post_filter() {
        let processor = build_test_processor_with_repo_for_pop1_pheno1_chr1();

        let mut cases = Bitmap::new();
        for i in 0..10u32 {
            cases.add(i);
        }
        let phenotype = PhenotypeBitmap {
            id: "pheno1".to_string(),
            cases,
            missing: Bitmap::new(),
        };

        let result = super::super::null_model::compute_null_model_on_demand(
            &processor, &phenotype, "chr3", "pop1", None, false, None,
        );

        let err = result
            .expect_err("must surface a hard error when chr3 is absent post-filter")
            .to_string();
        assert!(
            err.contains("unexpectedly unavailable after coverage filter"),
            "error must announce the filter-bypass corruption signal, got: {}",
            err
        );
        assert!(
            err.contains("pheno1"),
            "error must name the phenotype, got: {}",
            err
        );
        assert!(
            err.contains("pop1"),
            "error must name the sample set, got: {}",
            err
        );
        assert!(
            err.contains("chr3"),
            "error must name the chromosome, got: {}",
            err
        );
    }

    #[test]
    fn test_qt_path_propagates_error_when_loco_lookup_fails_post_filter() {
        let processor = build_test_processor_with_repo_for_pop1_pheno1_chr1();
        let n_samples = processor.master_sample_ids().len();

        let mut residuals = Array1::<f64>::zeros(n_samples);
        let missing_mask = vec![false; n_samples];
        for i in 0..n_samples {
            residuals[i] = (i as f64) * 0.05;
        }
        let mut qt_present = Bitmap::new();
        for idx in 0..n_samples {
            if !missing_mask[idx] {
                qt_present.add(idx as u32);
            }
        }
        let mut ancestry_residuals: HashMap<String, Arc<super::super::QtAncestryResidual>> =
            HashMap::new();
        ancestry_residuals.insert(
            "pheno1".to_string(),
            Arc::new(super::super::quantitative::intercept_residual(
                residuals, qt_present,
            )),
        );

        let variant = ETXRoaringGenotype::new("chr3:1000:A:G".to_string());
        let sample_filter = SampleFilterBuilder::from_sample_count(n_samples as u32);

        processor
            .open_chromosome_scope("chr3", |_, _| true)
            .expect("the scope opens");
        let result = super::super::quantitative::process_variants_with_ancestry_residuals(
            &processor,
            std::slice::from_ref(&variant),
            None,
            &ancestry_residuals,
            &sample_filter,
            "pop1",
            super::super::shared::ComplementScope::Master {
                master_n_samples: n_samples as u32,
            },
        );

        let err =
            result.expect_err("QT path must surface a hard error when chr3 is absent post-filter");
        assert!(
            err.contains("unexpectedly unavailable after coverage filter"),
            "error must announce the filter-bypass corruption signal, got: {}",
            err
        );
        assert!(
            err.contains("pheno1"),
            "error must name the phenotype, got: {}",
            err
        );
        assert!(
            err.contains("pop1"),
            "error must name the sample set, got: {}",
            err
        );
        assert!(
            err.contains("chr3"),
            "error must name the chromosome, got: {}",
            err
        );
    }
}
