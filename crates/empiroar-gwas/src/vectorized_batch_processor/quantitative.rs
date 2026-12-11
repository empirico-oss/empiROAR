use std::collections::HashMap;
use std::sync::Arc;

use ndarray::Array1;

use super::phenotype_index::AlignedQuantitative;
use super::*;
use crate::loco_offset_store::MasterToken;

fn align_quantitative_phenotype_on_demand(
    master_sample_ids: &[String],
    raw_values: &Array1<f64>,
    raw_missing_mask: &[bool],
    original_sample_ids: &[String],
) -> Result<(Array1<f64>, Vec<bool>), Box<dyn Error>> {
    let n_master_samples = master_sample_ids.len();
    let mut aligned_values = Array1::zeros(n_master_samples);
    let mut aligned_missing = vec![true; n_master_samples];

    let original_to_master =
        SampleSet::create_index_mapping(original_sample_ids, master_sample_ids);

    for (original_idx, &value) in raw_values.iter().enumerate() {
        if let Some(&master_idx) = original_to_master.get(&original_idx) {
            if raw_missing_mask[original_idx] {
                aligned_values[master_idx] = f64::NAN;
                aligned_missing[master_idx] = true;
            } else {
                aligned_values[master_idx] = value;
                aligned_missing[master_idx] = false;
            }
        }
    }

    Ok((aligned_values, aligned_missing))
}

/// Align raw quantitative phenotypes onto the master sample index. Pure
/// helper: depends only on `master_sample_ids`, not on any installable
/// processor state. The Builder and the Processor both delegate here so
/// the runner can align QT phenotypes before the processor is built.
pub(crate) fn align_quantitative_phenotypes(
    master_sample_ids: &[String],
    raw_quantitative_phenotypes: &std::collections::HashMap<String, (Array1<f64>, Vec<bool>)>,
    original_sample_ids: &[String],
) -> Result<AlignedQuantitative, Box<dyn Error>> {
    if raw_quantitative_phenotypes.is_empty() {
        return Ok(AlignedQuantitative::new());
    }

    let start_time = std::time::Instant::now();
    info!(
        "Aligning {} quantitative traits to master sample index",
        raw_quantitative_phenotypes.len()
    );

    let mut aligned: AlignedQuantitative =
        HashMap::with_capacity(raw_quantitative_phenotypes.len());

    for (phenotype_id, (raw_values, raw_missing_mask)) in raw_quantitative_phenotypes {
        let (aligned_values, aligned_missing) = align_quantitative_phenotype_on_demand(
            master_sample_ids,
            raw_values,
            raw_missing_mask,
            original_sample_ids,
        )?;

        aligned.insert(phenotype_id.clone(), (aligned_values, aligned_missing));
    }

    info!(
        "Aligned {} quantitative traits in {:.2?}",
        raw_quantitative_phenotypes.len(),
        start_time.elapsed()
    );

    Ok(aligned)
}

/// Master indices that have a finite LOCO offset.
///
/// Matches `get_valid_samples_for_null_model` and
/// `AlignedChromosomeOffsets::finite_count`: a missing row stays out, and a
/// present NaN or Inf stays out. A present finite `0.0` stays in.
fn finite_offset_presence(offsets: &Array1<f64>, has_offset: &Bitmap) -> Bitmap {
    let mut finite = Bitmap::new();
    for master_idx in has_offset.iter() {
        if offsets[master_idx as usize].is_finite() {
            finite.add(master_idx);
        }
    }
    finite
}

pub(super) fn process_quantitative_within(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    kept_variant_bitmap: Option<&Bitmap>,
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
    allowed_phenotype_ids: Option<&std::collections::HashSet<String>>,
    complement_scope: super::shared::ComplementScope<'_>,
) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String> {
    #[cfg(debug_assertions)]
    let qt_total_start = std::time::Instant::now();
    debug!(
        "Starting ancestry-specific residualization for '{}' ({} variants)",
        sample_set_id,
        variants.len()
    );

    let original_qt_phenotypes = match processor
        .loaded_phenotypes()
        .map(|index| index.quantitative())
    {
        Some(originals) if !originals.is_empty() => originals,
        Some(_) => {
            debug!("No quantitative phenotypes to process");
            return Ok((Vec::new(), RowEffectiveMacFilterStats::default()));
        }
        None => {
            debug!(
                "No original quantitative phenotypes available for ancestry-specific residualization"
            );
            return Ok((Vec::new(), RowEffectiveMacFilterStats::default()));
        }
    };

    if !variants.is_empty() {
        let chromosome = processor.variant_chromosome(&variants[0].variant_id)?;
        let phenotype_ids: Vec<&str> = original_qt_phenotypes.keys().map(String::as_str).collect();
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
    }

    #[cfg(debug_assertions)]
    let ancestry_index_start = std::time::Instant::now();
    let (ancestry_sample_indices, _ancestry_sample_id_strings) =
        if let Some(cached_indices) = processor.cached_ancestry_indices.get(sample_set_id) {
            let indices_arc = Arc::clone(cached_indices.value());
            let ids_arc = processor
                .cached_ancestry_sample_ids
                .get(sample_set_id)
                .map(|entry| Arc::clone(entry.value()))
                .unwrap_or_else(|| {
                    let ids: Vec<String> = indices_arc
                        .iter()
                        .filter_map(|&idx| processor.master_sample_ids.get(idx).cloned())
                        .collect();
                    let ids_arc = Arc::new(ids);
                    processor
                        .cached_ancestry_sample_ids
                        .insert(sample_set_id.to_string(), Arc::clone(&ids_arc));
                    ids_arc
                });
            (indices_arc, ids_arc)
        } else {
            let indices: Vec<usize> =
                if let Some(ancestry_bitmap) = sample_filter.get_ancestry_bitmap() {
                    ancestry_bitmap.iter().map(|idx| idx as usize).collect()
                } else {
                    (0..processor.master_sample_ids.len()).collect()
                };
            let ids: Vec<String> = indices
                .iter()
                .filter_map(|&idx| processor.master_sample_ids.get(idx).cloned())
                .collect();
            let indices_arc = Arc::new(indices);
            let ids_arc = Arc::new(ids);
            processor
                .cached_ancestry_indices
                .insert(sample_set_id.to_string(), Arc::clone(&indices_arc));
            processor
                .cached_ancestry_sample_ids
                .insert(sample_set_id.to_string(), Arc::clone(&ids_arc));
            (indices_arc, ids_arc)
        };
    #[cfg(debug_assertions)]
    let ancestry_index_elapsed_ms = ancestry_index_start.elapsed().as_secs_f64() * 1_000.0;
    debug!(
        "Ancestry '{}': Processing {} samples for residualization",
        sample_set_id,
        ancestry_sample_indices.len()
    );

    if ancestry_sample_indices.is_empty() {
        debug!("No valid samples for ancestry '{}'", sample_set_id);
        return Ok((Vec::new(), RowEffectiveMacFilterStats::default()));
    }

    let mut cached_count = 0usize;
    let mut computed_count = 0usize;
    #[cfg(debug_assertions)]
    let residual_prep_start = std::time::Instant::now();

    use rayon::prelude::*;
    let covariate_matrix = processor.covariates_or_intercept();

    check_statistical_task_head()?;
    let residual_rows: Vec<(String, Arc<QtAncestryResidual>, bool)> =
        original_qt_phenotypes
            .par_iter()
            .filter_map(|(phenotype_id, (original_values, original_missing_mask))| {
                if let Some(allowed_ids) = allowed_phenotype_ids {
                    if !allowed_ids.contains(phenotype_id) {
                        return None;
                    }
                }
                if processor.is_pair_declined(sample_set_id, phenotype_id) {
                    debug!(
                        "Skipping QT phenotype '{}' for ancestry '{}': flagged by unified LOCO coverage filter",
                        phenotype_id, sample_set_id
                    );
                    return None;
                }
                Some((phenotype_id, original_values, original_missing_mask))
            })
            .map(
                |(phenotype_id, original_values, original_missing_mask)| -> Result<
                    Option<(String, Arc<QtAncestryResidual>, bool)>,
                    String,
                > {
                    let cache_key = (phenotype_id.clone(), sample_set_id.to_string());
                    if let Some(cached_entry) = processor.cached_ancestry_residuals.get(&cache_key) {
                        return Ok(Some((
                            phenotype_id.clone(),
                            Arc::clone(cached_entry.value()),
                            true,
                        )));
                    }

                    let (valid_ancestry_samples, ancestry_phenotype_values, qt_present) =
                        super::shared::collect_quantitative_valid_samples(
                            &ancestry_sample_indices,
                            original_values,
                            original_missing_mask,
                            covariate_matrix,
                        );

                    if valid_ancestry_samples.len() < processor.config.min_qt_samples {
                        return Ok(None);
                    }

                    let residual_fit = compute_ancestry_specific_residuals(
                        processor,
                        covariate_matrix,
                        &ancestry_phenotype_values,
                        &valid_ancestry_samples,
                        phenotype_id,
                        sample_set_id,
                    )?;

                    // Expand the local valid-sample residuals back into master
                    // index space; unmapped master samples stay NaN.
                    let mut full_residuals =
                        ndarray::Array1::from_elem(processor.master_sample_ids.len(), f64::NAN);
                    for (local_idx, &master_idx) in valid_ancestry_samples.iter().enumerate() {
                        full_residuals[master_idx] = residual_fit.values[local_idx];
                    }

                    let residual_arc = Arc::new(QtAncestryResidual {
                        residuals: full_residuals,
                        residual_scale: residual_fit.scale,
                        covariate_transform: Arc::new(residual_fit.transform),
                        fit_rows: valid_ancestry_samples,
                        qt_present,
                    });
                    processor
                        .cached_ancestry_residuals
                        .insert(cache_key, Arc::clone(&residual_arc));
                    Ok(Some((phenotype_id.clone(), residual_arc, false)))
                },
            )
            .collect::<Result<Vec<_>, String>>()?
            .into_iter()
            .flatten()
            .collect();

    let mut ancestry_residuals_cache: HashMap<String, Arc<QtAncestryResidual>> =
        HashMap::with_capacity(residual_rows.len());
    for (phenotype_id, residual_arc, was_cached) in residual_rows {
        if was_cached {
            cached_count += 1;
        } else {
            computed_count += 1;
        }
        ancestry_residuals_cache.insert(phenotype_id, residual_arc);
    }

    if cached_count > 0 {
        debug!(
            "Used {} cached ancestry-specific residuals, computed {} new",
            cached_count, computed_count
        );
    }
    #[cfg(debug_assertions)]
    let residual_prep_elapsed_ms = residual_prep_start.elapsed().as_secs_f64() * 1_000.0;

    #[cfg(debug_assertions)]
    let variant_kernel_start = std::time::Instant::now();
    process_variants_with_ancestry_residuals(
        processor,
        variants,
        kept_variant_bitmap,
        &ancestry_residuals_cache,
        sample_filter,
        sample_set_id,
        complement_scope,
    )
    .map(|(rows, stats)| {
        #[cfg(debug_assertions)]
        debug!(
            "QT ancestry '{}' phase timing: index={:.2}ms residual_prep={:.2}ms variant_kernel={:.2}ms total={:.2}ms (rows={})",
            sample_set_id,
            ancestry_index_elapsed_ms,
            residual_prep_elapsed_ms,
            variant_kernel_start.elapsed().as_secs_f64() * 1_000.0,
            qt_total_start.elapsed().as_secs_f64() * 1_000.0,
            rows.len()
        );
        (rows, stats)
    })
}

#[path = "quantitative_fit.rs"]
mod quantitative_fit;
#[path = "quantitative_group.rs"]
mod quantitative_group;
#[path = "quantitative_loco.rs"]
mod quantitative_loco;
#[path = "quantitative_variant.rs"]
mod quantitative_variant;
#[path = "quantitative_walk.rs"]
mod quantitative_walk;

pub(super) use quantitative_fit::compute_ancestry_specific_residuals;
pub(super) use quantitative_fit::QtCovariateTransform;
pub(crate) use quantitative_group::QtTraitGroups;
use quantitative_group::{partition_cohorts, QtTraitFit, QtTraitGroupBuilder};
use quantitative_variant::process_qt_variant;

use quantitative_fit::QtMasterResponse;

/// An intercept-only residual fit on every master sample, with unit scale.
#[cfg(test)]
pub(super) fn intercept_residual(
    residuals: ndarray::Array1<f64>,
    qt_present: Bitmap,
) -> QtAncestryResidual {
    let n = residuals.len();
    let fit_rows: Vec<usize> = (0..n).collect();
    let transform =
        QtCovariateTransform::fit_for_test(&ndarray::Array2::ones((n, 1)), &fit_rows, &[0])
            .expect("intercept transform");
    QtAncestryResidual {
        residuals,
        residual_scale: 1.0,
        covariate_transform: Arc::new(transform),
        fit_rows,
        qt_present,
    }
}

/// One group build seen by the test spy, recorded for each phenotype it
/// includes. The groups are held weakly.
#[cfg(test)]
#[derive(Clone)]
pub(crate) struct QtGroupBuild {
    pub(crate) sample_set_id: String,
    pub(crate) chromosome: String,
    pub(crate) groups: std::sync::Weak<QtTraitGroups>,
}

#[cfg(test)]
static QT_GROUP_BUILDS: std::sync::LazyLock<dashmap::DashMap<String, Vec<QtGroupBuild>>> =
    std::sync::LazyLock::new(dashmap::DashMap::new);

/// Record the group builds that include `phenotype_id` until [`take_qt_group_builds`].
/// Unregistered phenotypes are not recorded, so each test uses its own ids.
#[cfg(test)]
pub(crate) fn spy_qt_group_builds(phenotype_id: &str) {
    QT_GROUP_BUILDS.insert(phenotype_id.to_string(), Vec::new());
}

#[cfg(test)]
pub(crate) fn qt_group_builds(phenotype_id: &str) -> Vec<QtGroupBuild> {
    QT_GROUP_BUILDS
        .get(phenotype_id)
        .map(|builds| builds.clone())
        .unwrap_or_default()
}

#[cfg(test)]
pub(crate) fn take_qt_group_builds(phenotype_id: &str) -> Vec<QtGroupBuild> {
    QT_GROUP_BUILDS
        .remove(phenotype_id)
        .map(|(_, builds)| builds)
        .unwrap_or_default()
}

/// One trait of a chromosome that cleared the cohort floor, before its
/// response is fitted.
struct QtTraitInput<'a> {
    phenotype_id: &'a str,
    residual: &'a Arc<QtAncestryResidual>,
    cohort: super::PhenotypeEligibleCohort,
    loco: Option<QtLocoSource>,
}

/// The slice's LOCO offsets on a chromosome, and the master they index.
struct QtLocoSource {
    offsets: Arc<LocoOffsetRepository>,
    master: MasterToken,
}

impl QtLocoSource {
    /// `phenotype_id`'s dense offsets and the master rows that have one.
    fn dense(
        &self,
        phenotype_id: &str,
        sample_set_id: &str,
        chromosome: &str,
    ) -> Result<(&Array1<f64>, &Bitmap), String> {
        self.offsets
            .dense_offsets(sample_set_id, phenotype_id, chromosome, self.master)
            .map_err(|e| {
                // When LOCO is configured, every phenotype that reaches this
                // point has already cleared the coverage filter, so a missing
                // pair here is a genuine corruption signal worth surfacing
                // (no silent fallback).
                format!(
                    "LOCO offsets unexpectedly unavailable after coverage filter for QT phenotype '{}' ancestry '{}' chromosome '{}': {}",
                    phenotype_id, sample_set_id, chromosome, e
                )
            })
    }
}

/// The eligible cohort of `phenotype_id` on `chromosome`, or `None` when it
/// is below the quantitative sample floor.
fn qt_trait_input<'a>(
    processor: &VectorizedBatchProcessor,
    phenotype_id: &'a str,
    sample_set_id: &str,
    chromosome: &str,
    residual: &'a Arc<QtAncestryResidual>,
    sample_filter: &SampleFilterBuilder,
) -> Result<Option<QtTraitInput<'a>>, String> {
    let loco = match processor.loco_master() {
        Some(master) => Some(QtLocoSource {
            offsets: processor.loco_offsets(chromosome).map_err(|e| {
                format!(
                    "LOCO offsets unexpectedly unavailable after coverage filter for QT phenotype '{}' ancestry '{}' chromosome '{}': {}",
                    phenotype_id, sample_set_id, chromosome, e
                )
            })?,
            master,
        }),
        None => None,
    };
    // `has_offset` is set before any finite check, so a present NaN
    // or Inf stays in the raw bitmap. The binary path drops those
    // rows (`has_offset && offsets[idx].is_finite()`). Intersect
    // the same rule here, before the cohort is stored, so
    // `count` and the finite master-indexed response exclude
    // the row instead of subtracting a non-finite value.
    let finite_loco_present = loco
        .as_ref()
        .map(|source| source.dense(phenotype_id, sample_set_id, chromosome))
        .transpose()?
        .map(|(offsets, has_offset)| finite_offset_presence(offsets, has_offset));
    let cohort = super::PhenotypeEligibleCohort::for_quantitative(
        sample_filter,
        &residual.qt_present,
        finite_loco_present.as_ref(),
        |n_before, n_after| {
            processor.record_loco_coverage_delta(
                sample_set_id,
                phenotype_id,
                chromosome,
                n_before,
                n_after,
            );
        },
    );
    let min_qt_samples = u32::try_from(processor.config.min_qt_samples).unwrap_or(u32::MAX);
    if cohort.count() < min_qt_samples {
        return Ok(None);
    }
    Ok(Some(QtTraitInput {
        phenotype_id,
        residual,
        cohort,
        loco,
    }))
}

/// Fits the trait's response. QT stays in master index space: residuals,
/// LOCO offsets, and genotype bitmaps are all keyed by master indices, and
/// NaN marks a master index outside the analysed cohort.
fn fit_qt_trait(
    processor: &VectorizedBatchProcessor,
    input: QtTraitInput<'_>,
    sample_set_id: &str,
    chromosome: &str,
) -> Result<QtTraitFit, String> {
    let loco_offsets = input
        .loco
        .as_ref()
        .map(|source| source.dense(input.phenotype_id, sample_set_id, chromosome))
        .transpose()?
        .map(|(offsets, _)| offsets.as_standard_layout());
    let loco_offsets = loco_offsets
        .as_ref()
        .map(|offsets| {
            offsets.as_slice().ok_or_else(|| {
                format!(
                    "LOCO offsets for QT phenotype '{}' ancestry '{}' chromosome '{}' are not contiguous",
                    input.phenotype_id, sample_set_id, chromosome
                )
            })
        })
        .transpose()?;
    let response = QtMasterResponse::from_cohort(
        &input.cohort,
        input.residual,
        loco_offsets,
        processor.covariates_or_intercept(),
    )?;
    Ok(QtTraitFit {
        pack: QtPrecomputedPack {
            phenotype_id: input.phenotype_id.to_string(),
            cohort: input.cohort,
            sum_yy: response.sum_yy,
            q_y: response.q_y,
            transform: response.transform,
            residual_scale: input.residual.residual_scale,
        },
        y_by_master: response.adjusted_y_by_master,
    })
}

/// The groups of `phenotype_ids` on `chromosome`, minus the phenotypes whose
/// eligible cohort is below the quantitative sample floor.
///
/// Each group's block is written once. Fits run `rayon::current_num_threads()`
/// at a time across all groups, in partition order, so the transient is one
/// response per worker thread, never one per trait, and a chromosome of many
/// small groups still fits in parallel.
fn build_qt_groups(
    processor: &VectorizedBatchProcessor,
    phenotype_ids: &[String],
    sample_set_id: &str,
    chromosome: &str,
    residuals: &HashMap<String, Arc<QtAncestryResidual>>,
    sample_filter: &SampleFilterBuilder,
) -> Result<QtTraitGroups, String> {
    let inputs = phenotype_ids
        .par_iter()
        .map(|phenotype_id| {
            let residual = residuals
                .get(phenotype_id)
                .expect("residual map contains every selected phenotype");
            qt_trait_input(
                processor,
                phenotype_id,
                sample_set_id,
                chromosome,
                residual,
                sample_filter,
            )
        })
        .collect::<Result<Vec<_>, String>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();

    let cohorts: Vec<&super::PhenotypeEligibleCohort> =
        inputs.iter().map(|input| &input.cohort).collect();
    let partition = partition_cohorts(&cohorts);
    let n_master = processor.master_sample_ids.len();
    let mut builders: Vec<QtTraitGroupBuilder> = partition
        .iter()
        .map(|members| QtTraitGroupBuilder::new(n_master, members.len()))
        .collect();
    // (group, input) pairs in partition order, so each builder sees its
    // members in order.
    let mut inputs: Vec<Option<QtTraitInput<'_>>> = inputs.into_iter().map(Some).collect();
    let pending: Vec<(usize, QtTraitInput<'_>)> = partition
        .iter()
        .enumerate()
        .flat_map(|(group, members)| members.iter().map(move |&i| (group, i)))
        .map(|(group, i)| {
            (
                group,
                inputs[i].take().expect("a trait belongs to one group"),
            )
        })
        .collect();
    let workers = rayon::current_num_threads().max(1);
    let mut pending = pending.into_iter().peekable();
    while pending.peek().is_some() {
        let chunk: Vec<(usize, QtTraitInput<'_>)> = pending.by_ref().take(workers).collect();
        let fits = chunk
            .into_par_iter()
            .map(|(group, input)| {
                fit_qt_trait(processor, input, sample_set_id, chromosome).map(|fit| (group, fit))
            })
            .collect::<Result<Vec<_>, String>>()?;
        for (group, fit) in fits {
            builders[group].push(fit);
        }
    }
    let groups = builders
        .into_iter()
        .map(QtTraitGroupBuilder::finish)
        .collect();
    let coding = processor.harmonization_coding(u32::try_from(n_master).unwrap_or(u32::MAX));
    Ok(QtTraitGroups::new(
        QtTraitGroups::set_key(phenotype_ids),
        coding,
        groups,
    ))
}

#[cfg(test)]
fn record_qt_group_build(groups: &Arc<QtTraitGroups>, sample_set_id: &str, chromosome: &str) {
    for group in groups.iter() {
        for pack in group.packs() {
            if let Some(mut builds) = QT_GROUP_BUILDS.get_mut(&pack.phenotype_id) {
                builds.push(QtGroupBuild {
                    sample_set_id: sample_set_id.to_string(),
                    chromosome: chromosome.to_string(),
                    groups: Arc::downgrade(groups),
                });
            }
        }
    }
}

pub(super) fn process_variants_with_ancestry_residuals(
    processor: &VectorizedBatchProcessor,
    variants: &[ETXRoaringGenotype],
    kept_variant_bitmap: Option<&Bitmap>,
    ancestry_residuals: &std::collections::HashMap<String, Arc<QtAncestryResidual>>,
    sample_filter: &SampleFilterBuilder,
    sample_set_id: &str,
    complement_scope: super::shared::ComplementScope<'_>,
) -> Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String> {
    if ancestry_residuals.is_empty() {
        return Ok((Vec::new(), RowEffectiveMacFilterStats::default()));
    }

    use rayon::prelude::*;

    let mut variants_by_chr: std::collections::HashMap<Arc<str>, Vec<&ETXRoaringGenotype>> =
        std::collections::HashMap::new();
    for (variant_idx, variant) in variants.iter().enumerate() {
        if let Some(bitmap) = kept_variant_bitmap {
            if !bitmap.contains(variant_idx as u32) {
                continue;
            }
        }
        let chromosome = processor.variant_chromosome(&variant.variant_id)?;
        variants_by_chr.entry(chromosome).or_default().push(variant);
    }

    let mut per_chr_groups: Vec<(Vec<&ETXRoaringGenotype>, Arc<QtTraitGroups>)> = Vec::new();

    // The phenotype set is identical across chromosomes, so sort it once and
    // reuse the order for every chromosome's groups. Groups held for a
    // different phenotype set of this sample set are replaced.
    let mut phenotype_ids: Vec<String> = ancestry_residuals.keys().cloned().collect();
    phenotype_ids.sort_unstable();
    let phenotype_set = QtTraitGroups::set_key(&phenotype_ids);

    check_statistical_task_head()?;
    for (chromosome, chr_variants) in &variants_by_chr {
        let home = processor.qt_group_home(chromosome)?;
        let groups = home.get_or_replace(
            QtTraitGroups::CACHE_NAME,
            sample_set_id,
            |held| held.scores(&phenotype_set),
            || {
                let groups = Arc::new(build_qt_groups(
                    processor,
                    &phenotype_ids,
                    sample_set_id,
                    chromosome,
                    ancestry_residuals,
                    sample_filter,
                )?);
                #[cfg(test)]
                record_qt_group_build(&groups, sample_set_id, chromosome);
                Ok(groups)
            },
        )?;
        per_chr_groups.push((chr_variants.clone(), groups));
    }

    let sample_set_id_arc = processor.intern(sample_set_id);
    let covariate_rows = RowsByMaster::new(
        processor.covariates_or_intercept(),
        processor.master_sample_ids.len(),
    )?;
    check_statistical_task_head()?;
    let chunks: Vec<Result<(Vec<AssociationResult>, RowEffectiveMacFilterStats), String>> =
        per_chr_groups
            .into_par_iter()
            .map(|(chr_variants, groups)| {
                let scope = complement_scope;
                chr_variants
                    .par_iter()
                    .try_fold(
                        || (Vec::new(), RowEffectiveMacFilterStats::default()),
                        |mut acc, variant| -> Result<_, String> {
                            process_qt_variant(
                                processor,
                                variant,
                                &groups,
                                covariate_rows,
                                &sample_set_id_arc,
                                &mut acc.0,
                                &mut acc.1,
                                scope,
                            )?;
                            Ok(acc)
                        },
                    )
                    .try_reduce(
                        || (Vec::new(), RowEffectiveMacFilterStats::default()),
                        |mut left, mut right| -> Result<_, String> {
                            left.0.append(&mut right.0);
                            left.1.dropped_below_min = left
                                .1
                                .dropped_below_min
                                .saturating_add(right.1.dropped_below_min);
                            left.1.dropped_above_max = left
                                .1
                                .dropped_above_max
                                .saturating_add(right.1.dropped_above_max);
                            Ok(left)
                        },
                    )
            })
            .collect();

    let mut total_rows = 0usize;
    let mut row_filter_stats = RowEffectiveMacFilterStats::default();
    for chunk in &chunks {
        match chunk {
            Ok((rows, stats)) => {
                total_rows += rows.len();
                row_filter_stats.dropped_below_min = row_filter_stats
                    .dropped_below_min
                    .saturating_add(stats.dropped_below_min);
                row_filter_stats.dropped_above_max = row_filter_stats
                    .dropped_above_max
                    .saturating_add(stats.dropped_above_max);
            }
            Err(message) => return Err(message.clone()),
        }
    }
    let mut results = Vec::with_capacity(total_rows);
    for chunk in chunks {
        let (rows, _) = chunk?;
        results.extend(rows);
    }

    // Parallel folding leaves rows in nondeterministic order. Sort on the
    // canonical (sample_set, phenotype, variant) key so repeated runs over the
    // same input emit identical row order for downstream consumers.
    results.sort_unstable_by(|a, b| {
        a.sample_set_id
            .as_ref()
            .cmp(b.sample_set_id.as_ref())
            .then_with(|| {
                a.variant_phenotype_pair
                    .phenotype_id
                    .as_ref()
                    .cmp(b.variant_phenotype_pair.phenotype_id.as_ref())
            })
            .then_with(|| {
                a.variant_phenotype_pair
                    .variant_id
                    .cmp(&b.variant_phenotype_pair.variant_id)
            })
    });

    Ok((results, row_filter_stats))
}

#[cfg(test)]
mod tests {
    use ndarray::Array2;

    use super::*;

    fn qt_processor_with_design(
        covariates: Array2<f64>,
        column_names: Vec<String>,
        preflight_on: bool,
        values: Array1<f64>,
        missing: Vec<bool>,
        recorder: Arc<crate::entities::GwasErrorRecorder>,
    ) -> VectorizedBatchProcessor {
        let n = covariates.nrows();
        let master: Vec<String> = (0..n).map(|i| format!("s{i}")).collect();
        let config = VectorizedBatchConfig {
            covariate_preflight_auto_remediate: preflight_on,
            min_qt_samples: 2,
            ..VectorizedBatchConfig::default()
        };
        let mut quantitative = std::collections::HashMap::new();
        quantitative.insert("qt".to_string(), (values, missing));
        let index = super::phenotype_index::LoadedPhenotypeIndex::new(
            Vec::new(),
            quantitative,
            std::collections::HashMap::new(),
        );
        VectorizedBatchProcessorBuilder::new(
            master,
            config,
            recorder,
            empiroar_core::genotype_orientation::DatasetGenotypeCoding::STANDARD,
        )
        .with_covariates(covariates, Bitmap::from_range(0..n as u32))
        .with_covariate_column_names(column_names)
        .with_loaded_phenotypes(index)
        .build()
        .expect("qt design processor")
    }

    /// Drive the residual cache through the ancestry kernel so the flag and
    /// the remediation ledger are the ones production records.
    fn run_qt_screen(
        covariates: Array2<f64>,
        column_names: Vec<String>,
        preflight_on: bool,
        present: &[usize],
        ledger: Arc<crate::entities::GwasErrorLedger>,
    ) -> (VectorizedBatchProcessor, Arc<QtAncestryResidual>) {
        let n = covariates.nrows();
        let mut values = Array1::from_elem(n, f64::NAN);
        let mut missing = vec![true; n];
        for (order, &idx) in present.iter().enumerate() {
            values[idx] = order as f64 + 0.25;
            missing[idx] = false;
        }
        let processor = qt_processor_with_design(
            covariates,
            column_names,
            preflight_on,
            values,
            missing,
            ledger,
        );
        let sample_filter =
            empiroar_identity::sample_utils::SampleFilterBuilder::from_sample_count(n as u32);
        let variant =
            empiroar_core::genetic_utils::ETXRoaringGenotype::new("chr1:1:A:C".to_string());
        processor
            .process_quantitative_within(
                std::slice::from_ref(&variant),
                None,
                &sample_filter,
                "pop1",
                None,
                super::shared::ComplementScope::Master {
                    master_n_samples: n as u32,
                },
            )
            .expect("qt screen path");
        let cached = processor
            .cached_ancestry_residuals
            .get(&("qt".to_string(), "pop1".to_string()))
            .expect("residual cached for this phenotype and ancestry")
            .clone();
        (processor, cached)
    }

    #[test]
    fn quantitative_flag_on_drops_sex_constant_after_phenotype_missingness() {
        use crate::covariate_preflight::PreflightFailureKind::LowContrast;
        use crate::covariate_preflight::RemediationOutcome::Remediated;
        let n = 20;
        let mut covariates = Array2::<f64>::zeros((n, 3));
        for i in 0..n {
            covariates[[i, 0]] = 1.0;
            covariates[[i, 1]] = if i < 4 { 1.0 } else { 0.0 };
            covariates[[i, 2]] = (i % 5) as f64;
        }
        let present: Vec<usize> = (4..n).collect();
        let ledger = Arc::new(crate::entities::GwasErrorLedger::new(None));
        let (processor, residual) = run_qt_screen(
            covariates,
            vec![
                "intercept".to_string(),
                "sex".to_string(),
                "cov2".to_string(),
            ],
            true,
            &present,
            ledger.clone(),
        );
        let views = processor.preflight_remediation_views();
        assert_eq!(views.len(), 1);
        assert_eq!(views[0].kind, LowContrast);
        assert_eq!(views[0].outcome, Remediated);
        assert_eq!(views[0].dropped_covariates, vec!["sex".to_string()]);
        // Unscreened design rank is 3 (intercept, sex, ramp). Sex is constant
        // on the fit cohort, so the cached basis loses that direction.
        assert_eq!(residual.covariate_transform.rank(), 2);
        assert!(
            ledger
                .drain_into_summary()
                .totals
                .failures_per_kind
                .is_empty(),
            "a low-contrast drop is a remediation, not a fit failure"
        );
    }

    #[test]
    fn quantitative_flag_on_drops_one_opposite_sex_sample() {
        let n = 20;
        let mut covariates = Array2::<f64>::zeros((n, 3));
        for i in 0..n {
            covariates[[i, 0]] = 1.0;
            covariates[[i, 1]] = if i < 4 { 1.0 } else { 0.0 };
            covariates[[i, 2]] = (i % 5) as f64;
        }
        let present: Vec<usize> = std::iter::once(0).chain(4..n).collect();
        let (processor, _) = run_qt_screen(
            covariates,
            vec![
                "intercept".to_string(),
                "sex".to_string(),
                "cov2".to_string(),
            ],
            true,
            &present,
            Arc::new(crate::entities::GwasErrorLedger::new(None)),
        );
        let views = processor.preflight_remediation_views();
        assert_eq!(views[0].dropped_covariates, vec!["sex".to_string()]);
    }

    #[test]
    fn quantitative_flag_on_keeps_two_opposite_sex_samples() {
        let n = 20;
        let mut covariates = Array2::<f64>::zeros((n, 3));
        for i in 0..n {
            covariates[[i, 0]] = 1.0;
            covariates[[i, 1]] = if i < 4 { 1.0 } else { 0.0 };
            covariates[[i, 2]] = (i % 5) as f64;
        }
        let present: Vec<usize> = [0, 1].into_iter().chain(4..n).collect();
        let (processor, residual) = run_qt_screen(
            covariates,
            vec![
                "intercept".to_string(),
                "sex".to_string(),
                "cov2".to_string(),
            ],
            true,
            &present,
            Arc::new(crate::entities::GwasErrorLedger::new(None)),
        );
        assert!(processor.preflight_remediations_sorted().is_empty());
        assert_eq!(residual.covariate_transform.rank(), 3);
    }

    #[test]
    fn quantitative_flag_off_one_opposite_sex_sample_records_nothing() {
        let n = 20;
        let mut covariates = Array2::<f64>::zeros((n, 3));
        for i in 0..n {
            covariates[[i, 0]] = 1.0;
            covariates[[i, 1]] = if i < 4 { 1.0 } else { 0.0 };
            covariates[[i, 2]] = (i % 5) as f64;
        }
        let present: Vec<usize> = std::iter::once(0).chain(4..n).collect();
        let (processor, _) = run_qt_screen(
            covariates,
            vec![
                "intercept".to_string(),
                "sex".to_string(),
                "cov2".to_string(),
            ],
            false,
            &present,
            Arc::new(crate::entities::GwasErrorLedger::new(None)),
        );
        assert!(processor.preflight_remediations_sorted().is_empty());
    }

    #[test]
    fn quantitative_flag_on_keeps_a_continuous_column_with_a_unique_value() {
        let n = 16;
        let mut covariates = Array2::<f64>::zeros((n, 2));
        for i in 0..n {
            covariates[[i, 0]] = 1.0;
            covariates[[i, 1]] = i as f64 + 0.1;
        }
        let present: Vec<usize> = (0..n).collect();
        let (processor, residual) = run_qt_screen(
            covariates,
            vec!["intercept".to_string(), "age".to_string()],
            true,
            &present,
            Arc::new(crate::entities::GwasErrorLedger::new(None)),
        );
        assert!(processor.preflight_remediations_sorted().is_empty());
        assert_eq!(residual.covariate_transform.rank(), 2);
    }
}
