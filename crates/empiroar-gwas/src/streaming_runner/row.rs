//! Compact cross-ancestry result row, Firth readiness, and buffer-fill markers.

use std::error::Error;
use std::sync::Arc;

use croaring::Bitmap;
use rayon::prelude::*;

#[cfg(test)]
use crate::entities::GwasErrorKind;
use crate::entities::{AssociationResult, GwasError, ResultStatus};
use crate::variant_qc_filter::VariantQcFilterStats;
use crate::vectorized_batch_processor::{VectorizedBatchConfig, VectorizedBatchProcessor};
use empiroar_genotype_io::genetic_entity_repo::IdentityColumns;

use super::block_index::BlockIndex;

#[derive(Debug, Clone)]
pub(crate) struct CompactResultRow {
    pub(super) variant_idx: u32,
    pub(super) phenotype_idx: u32,
    pub(super) sample_set_idx: u32,
    p_value: f64,
    score_p_value: Option<f64>,
    firth_p_value: Option<f64>,
    spa_p_value: Option<f64>,
    fe_p_value: Option<f64>,
    error_details: Option<String>,
    error_kind: Option<crate::entities::GwasErrorKind>,
    result_status: ResultStatus,
    score_beta: Option<f32>,
    firth_beta: Option<f32>,
    score_odds_ratio: Option<f32>,
    firth_odds_ratio: Option<f32>,
    contingency_odds_ratio: Option<f32>,
    beta: Option<f32>,
    standard_error: Option<f32>,
    chi_square: Option<f64>,
    score_statistic: Option<f64>,
    score_variance: Option<f64>,
    regression_type: crate::entities::RegressionType,
    table: crate::entities::BinaryContingencyTable,
    forced_firth: Option<bool>,
    forced_firth_attempted: Option<bool>,
    // Internal reorientation driver — round-tripped through the streaming
    // buffer so the cohort-minor flip flag survives to
    // `finalize_buffered_result`, where `reorient_to_alt` runs. Not an output
    // field (see `AssociationResult::genotype_recoded`).
    genotype_recoded: Option<bool>,
    reoriented: bool,
    fisher_route: Option<crate::entities::FisherRoute>,
}

#[derive(Debug, Default)]
pub(super) struct VariantQcFilterResult {
    pub(super) kept_bitmap: Option<Bitmap>,
    pub(super) stats: VariantQcFilterStats,
}

impl VariantQcFilterResult {
    pub(super) fn all() -> Self {
        Self::default()
    }

    pub(super) fn all_with_stats(stats: VariantQcFilterStats) -> Self {
        Self {
            kept_bitmap: None,
            stats,
        }
    }

    pub(super) fn from_bitmap(bitmap: Bitmap, stats: VariantQcFilterStats) -> Self {
        Self {
            kept_bitmap: Some(bitmap),
            stats,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.kept_bitmap
            .as_ref()
            .is_some_and(|bitmap| bitmap.is_empty())
    }
}

impl CompactResultRow {
    pub(super) fn from_result(
        result: AssociationResult,
        index: &BlockIndex<'_>,
    ) -> Result<Self, Box<dyn Error>> {
        let variant_idx = index
            .variant_index
            .get(result.variant_phenotype_pair.variant_id.as_str())
            .copied()
            .ok_or_else(|| {
                format!(
                    "Variant index missing for {}",
                    result.variant_phenotype_pair.variant_id
                )
            })?;
        let phenotype_idx = index
            .phenotype_index
            .get(&*result.variant_phenotype_pair.phenotype_id)
            .copied()
            .ok_or_else(|| {
                format!(
                    "Phenotype index missing for {}",
                    result.variant_phenotype_pair.phenotype_id
                )
            })?;
        let sample_set_idx = index
            .sample_set_index
            .get(&*result.sample_set_id)
            .copied()
            .ok_or_else(|| format!("Sample set index missing for {}", result.sample_set_id))?;

        Ok(Self {
            variant_idx,
            phenotype_idx,
            sample_set_idx,
            p_value: result.p_value,
            score_p_value: result.score_p_value,
            firth_p_value: result.firth_p_value,
            spa_p_value: result.spa_p_value,
            fe_p_value: result.fe_p_value,
            error_details: result.error_details,
            error_kind: result.error_kind,
            result_status: result.result_status,
            score_beta: result.score_beta,
            firth_beta: result.firth_beta,
            score_odds_ratio: result.score_odds_ratio,
            firth_odds_ratio: result.firth_odds_ratio,
            contingency_odds_ratio: result.contingency_odds_ratio,
            beta: result.beta,
            standard_error: result.standard_error,
            chi_square: result.chi_square,
            score_statistic: result.score_statistic,
            score_variance: result.score_variance,
            regression_type: result.regression_type,
            table: result.table,
            forced_firth: result.forced_firth,
            forced_firth_attempted: result.forced_firth_attempted,
            genotype_recoded: result.genotype_recoded,
            reoriented: result.reoriented,
            fisher_route: result.fisher_route,
        })
    }

    pub(super) fn into_result(
        self,
        index: &BlockIndex<'_>,
        processor: &VectorizedBatchProcessor,
    ) -> AssociationResult {
        let variant_idx = self.variant_idx as usize;
        let phenotype_idx = self.phenotype_idx as usize;
        let sample_set_idx = self.sample_set_idx as usize;

        let variant = &index.variants[variant_idx];
        let phenotype = &index.phenotypes[phenotype_idx];
        let sample_set = &index.sample_sets[sample_set_idx];

        AssociationResult {
            variant_phenotype_pair: crate::entities::VariantPhenotypePair {
                variant_id: variant.variant_id.clone(),
                phenotype_id: processor.intern(&phenotype.id),
            },
            sample_set_id: processor.intern(&sample_set.sample_set_id),
            chromosome: Arc::clone(&index.variant_chromosomes[variant_idx]),
            position: index.variant_positions[variant_idx],
            p_value: self.p_value,
            score_p_value: self.score_p_value,
            firth_p_value: self.firth_p_value,
            spa_p_value: self.spa_p_value,
            fe_p_value: self.fe_p_value,
            error_details: self.error_details,
            error_kind: self.error_kind,
            result_status: self.result_status,
            score_beta: self.score_beta,
            firth_beta: self.firth_beta,
            score_odds_ratio: self.score_odds_ratio,
            firth_odds_ratio: self.firth_odds_ratio,
            contingency_odds_ratio: self.contingency_odds_ratio,
            beta: self.beta,
            standard_error: self.standard_error,
            chi_square: self.chi_square,
            score_statistic: self.score_statistic,
            score_variance: self.score_variance,
            regression_type: self.regression_type,
            table: self.table,
            forced_firth: self.forced_firth,
            forced_firth_attempted: self.forced_firth_attempted,
            genotype_recoded: self.genotype_recoded,
            reoriented: self.reoriented,
            fisher_route: self.fisher_route,
            alleles: index.variant_alleles[variant_idx].clone(),
        }
    }

    pub(super) fn is_trigger(&self, p_threshold: f64, min_mcc_trigger: u32) -> bool {
        if self.table.min_cell_count < min_mcc_trigger {
            return false;
        }

        if let Some(firth_p) = self.firth_p_value {
            return firth_p < p_threshold;
        }

        if let Some(score_p) = self.score_p_value {
            return score_p < p_threshold;
        }

        false
    }

    pub(super) fn is_eligible(&self, mcc_eligible: u32, mac_eligible: u32) -> bool {
        self.firth_p_value.is_none()
            && self.table.min_cell_count >= mcc_eligible
            && self.table.minor_allele_count() >= mac_eligible
    }
}

/// Allele I/O follows the active write schema. Either allele column is
/// enough: the identity pass projects both labels together, and a row
/// that has one label has the other.
pub(crate) fn identity_columns_for_file_schema(
    file_schema: &arrow::datatypes::Schema,
) -> IdentityColumns {
    let wants_alleles = file_schema.field_with_name("effect_allele").is_ok()
        || file_schema.field_with_name("other_allele").is_ok();
    if wants_alleles {
        IdentityColumns::LocusAndAlleles
    } else {
        IdentityColumns::Locus
    }
}

pub(crate) fn preserve_original_test_fields(
    firth_result: &mut AssociationResult,
    original: &AssociationResult,
) {
    if firth_result.score_p_value.is_none() {
        firth_result.score_p_value = original.score_p_value;
    }
    if firth_result.spa_p_value.is_none() {
        firth_result.spa_p_value = original.spa_p_value;
    }
    if firth_result.score_beta.is_none() {
        firth_result.score_beta = original.score_beta;
    }
    if firth_result.score_odds_ratio.is_none() {
        firth_result.score_odds_ratio = original.score_odds_ratio;
    }
    if firth_result.contingency_odds_ratio.is_none() {
        firth_result.contingency_odds_ratio = original.contingency_odds_ratio;
    }
    if firth_result.fe_p_value.is_none() {
        firth_result.fe_p_value = original.fe_p_value;
    }
    if firth_result.score_statistic.is_none() {
        firth_result.score_statistic = original.score_statistic;
    }
    if firth_result.score_variance.is_none() {
        firth_result.score_variance = original.score_variance;
    }
}

/// Trigger and eligibility thresholds of the cross-ancestry consistent-test
/// pass.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CrossAncestryThresholds {
    pub(super) p_threshold: f64,
    pub(super) min_mcc_trigger: u32,
    pub(super) mcc_eligible: u32,
    pub(super) mac_eligible: u32,
}

impl CrossAncestryThresholds {
    pub(super) fn from_config(config: &VectorizedBatchConfig) -> Self {
        Self {
            p_threshold: config.consistent_test_type_p_threshold,
            min_mcc_trigger: config.consistent_test_type_trigger_mcc,
            mcc_eligible: config.consistent_test_type_mcc_threshold,
            mac_eligible: config.consistent_test_type_mac_threshold,
        }
    }
}

/// Per row, whether its `(sample set, phenotype, chromosome)` work can fit
/// Firth, asking `can_fit_firth(phenotype_idx, sample_set_idx, chromosome)`
/// once per work unit. Each `(sample set, phenotype)` slot remembers the last
/// chromosome by pointer, so a block's rows reuse one answer.
pub(super) fn firth_readiness(
    rows: &[CompactResultRow],
    phenotype_count: usize,
    variant_chromosomes: &[Arc<str>],
    mut can_fit_firth: impl FnMut(usize, usize, &str) -> bool,
) -> Vec<bool> {
    let sample_set_count = rows
        .iter()
        .map(|row| row.sample_set_idx as usize + 1)
        .max()
        .unwrap_or(0);
    let mut slots: Vec<Option<(Arc<str>, bool)>> = vec![None; sample_set_count * phenotype_count];
    rows.iter()
        .map(|row| {
            let chromosome = &variant_chromosomes[row.variant_idx as usize];
            let (phenotype_idx, sample_set_idx) =
                (row.phenotype_idx as usize, row.sample_set_idx as usize);
            let slot = &mut slots[sample_set_idx * phenotype_count + phenotype_idx];
            match slot {
                Some((cached, ready)) if Arc::ptr_eq(cached, chromosome) => *ready,
                _ => {
                    let ready = can_fit_firth(phenotype_idx, sample_set_idx, chromosome);
                    *slot = Some((Arc::clone(chromosome), ready));
                    ready
                }
            }
        })
        .collect()
}

/// Each cross-ancestry reprocess target row with the target it fits on,
/// resolved once per `(sample set, phenotype, chromosome)` work unit.
pub(super) struct ReprocessTargets<T> {
    /// Per target row: its index among the block's rows and its target's.
    rows: Vec<(usize, usize)>,
    targets: Vec<T>,
}

impl<T> ReprocessTargets<T> {
    /// Asks `resolve(phenotype_idx, sample_set_idx, chromosome)` once per
    /// work unit of the rows at `target_rows`. Chromosomes compare by
    /// pointer, as in [`firth_readiness`]; a block spanning a boundary has a
    /// slot table per chromosome.
    pub(super) fn resolve(
        rows: &[CompactResultRow],
        target_rows: &[usize],
        phenotype_count: usize,
        variant_chromosomes: &[Arc<str>],
        mut resolve: impl FnMut(usize, usize, &str) -> T,
    ) -> Self {
        let sample_set_count = rows
            .iter()
            .map(|row| row.sample_set_idx as usize + 1)
            .max()
            .unwrap_or(0);
        let mut slots: Vec<(&Arc<str>, Vec<Option<usize>>)> = Vec::new();
        let mut targets = Vec::new();
        let rows = target_rows
            .iter()
            .map(|&idx| {
                let row = &rows[idx];
                let chromosome = &variant_chromosomes[row.variant_idx as usize];
                let table = match slots
                    .iter()
                    .position(|(seen, _)| Arc::ptr_eq(seen, chromosome))
                {
                    Some(table) => table,
                    None => {
                        slots.push((chromosome, vec![None; sample_set_count * phenotype_count]));
                        slots.len() - 1
                    }
                };
                let (phenotype_idx, sample_set_idx) =
                    (row.phenotype_idx as usize, row.sample_set_idx as usize);
                let slot = &mut slots[table].1[sample_set_idx * phenotype_count + phenotype_idx];
                let target = *slot.get_or_insert_with(|| {
                    targets.push(resolve(phenotype_idx, sample_set_idx, chromosome));
                    targets.len() - 1
                });
                (idx, target)
            })
            .collect();
        Self { rows, targets }
    }

    /// Each target row's index among the block's rows, with its target.
    pub(super) fn par_iter(&self) -> impl ParallelIterator<Item = (usize, &T)>
    where
        T: Sync,
    {
        self.rows
            .par_iter()
            .map(|&(row, target)| (row, &self.targets[target]))
    }
}

/// A reprocess that returned a row: forced Firth succeeded only when the row
/// carries a Firth p-value. A failed Firth fit comes back `Ok` without one.
pub(super) fn mark_forced_firth_outcome(mut row: AssociationResult) -> AssociationResult {
    if row.firth_p_value.is_some() {
        row.mark_forced_firth_succeeded();
    } else {
        row.mark_forced_firth_failed_for_fisher_fallback();
    }
    row
}

#[inline]
pub(super) fn mark_firth_reprocess_failure(
    mut base: AssociationResult,
    failure: &GwasError,
) -> AssociationResult {
    base.mark_forced_firth_failed_for_fisher_fallback();
    base.regression_type = crate::entities::RegressionType::FirthRegression;
    base.p_value = f64::NAN;
    base.firth_p_value = None;
    base.error_kind = Some(failure.kind());
    base.error_details = Some(failure.to_error_details());
    base.refresh_result_status();
    base
}

/// Cross-ancestry buffer-fill seam: apply the Fisher promotion invariant
/// before pushing a row to the per-sample-set output buffer. Extracted
/// from the buffer-fill loop so the wire-up has a single named symbol
/// that can be unit-tested directly. If anyone removes the
/// `finalize_with_fisher_fallback` call here, the
/// `finalize_buffered_result_*` tests below fail.
#[inline]
pub(super) fn finalize_buffered_result(
    mut row: AssociationResult,
    fisher: crate::vectorized_batch_processor::FisherHeadline,
) -> AssociationResult {
    row.finalize_with_fisher_fallback(fisher);
    row
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::entities::{BinaryContingencyTable, RegressionType, VariantPhenotypePair};
    use crate::vectorized_batch_processor::FisherHeadline;
    use empiroar_core::genotype_orientation::{DatasetGenotypeCoding, VariantOrientation};
    use empiroar_core::phenotype::PhenotypeBitmap;
    use std::sync::Arc;

    fn build_compact_row(
        variant_idx: u32,
        phenotype_idx: u32,
        sample_set_idx: u32,
        score_p_value: Option<f64>,
        firth_p_value: Option<f64>,
        min_cell_count: u32,
        minor_allele_count: u32,
    ) -> CompactResultRow {
        CompactResultRow {
            variant_idx,
            phenotype_idx,
            sample_set_idx,
            p_value: firth_p_value.or(score_p_value).unwrap_or(1.0),
            score_p_value,
            firth_p_value,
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
                n_alt_alleles: minor_allele_count,
                n_ref_alleles: minor_allele_count,
                min_cell_count,
                n_gt_missing: 0,
            },
            forced_firth: None,
            forced_firth_attempted: None,
            genotype_recoded: None,
            reoriented: false,
            fisher_route: None,
        }
    }

    fn make_result() -> AssociationResult {
        AssociationResult {
            variant_phenotype_pair: VariantPhenotypePair {
                variant_id: "chr1:123:A:G".to_string(),
                phenotype_id: Arc::from("phe1"),
            },
            sample_set_id: Arc::from("pop1"),
            chromosome: Arc::from("chr1"),
            position: 123,
            p_value: 0.2,
            score_p_value: None,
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
                n_alt_cases: 2,
                n_alt_controls: 3,
                n_ref_cases: 8,
                n_ref_controls: 7,
                n: 10,
                n_cases: 5,
                n_controls: 5,
                n_alt_alleles: 5,
                n_ref_alleles: 15,
                min_cell_count: 2,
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

    fn test_thresholds() -> CrossAncestryThresholds {
        CrossAncestryThresholds {
            p_threshold: 0.005,
            min_mcc_trigger: 25,
            mcc_eligible: 5,
            mac_eligible: 100,
        }
    }

    /// Readiness is asked once per `(sample set, phenotype, chromosome)` and
    /// lands on the right rows: a slot mix-up would mark sample set 1's
    /// phenotype 0 instead of its phenotype 1.
    #[test]
    fn firth_readiness_asks_once_per_work_unit_and_maps_each_row() {
        let chr1: Arc<str> = Arc::from("chr1");
        let chromosomes = vec![Arc::clone(&chr1), Arc::clone(&chr1)];
        let rows = vec![
            build_compact_row(0, 0, 0, None, None, 30, 200),
            build_compact_row(0, 1, 0, None, None, 30, 200),
            build_compact_row(0, 0, 1, None, None, 30, 200),
            build_compact_row(0, 1, 1, None, None, 30, 200),
            build_compact_row(1, 1, 1, None, None, 30, 200),
        ];
        let mut asked = Vec::new();

        let ready = firth_readiness(&rows, 2, &chromosomes, |phenotype, sample_set, chr| {
            asked.push((phenotype, sample_set, chr.to_string()));
            !(phenotype == 1 && sample_set == 1)
        });

        assert_eq!(ready, vec![true, true, true, false, false]);
        assert_eq!(
            asked.len(),
            4,
            "the second chr1 row of (1, 1) reuses its slot"
        );
    }

    /// A reprocess target is resolved once per `(sample set, phenotype,
    /// chromosome)`, and every target row fits on its own work unit's
    /// target: rows of one pair on two chromosomes get two targets, and a
    /// pair repeated across variants of one chromosome shares one.
    #[test]
    fn reprocess_targets_resolve_once_per_work_unit_and_map_each_row() {
        let (chr1, chr2): (Arc<str>, Arc<str>) = (Arc::from("chr1"), Arc::from("chr2"));
        let chromosomes = vec![
            Arc::clone(&chr1),
            Arc::clone(&chr1),
            Arc::clone(&chr2),
            Arc::clone(&chr2),
        ];
        let rows = vec![
            build_compact_row(0, 0, 0, None, None, 30, 200),
            build_compact_row(1, 0, 0, None, None, 30, 200),
            build_compact_row(2, 0, 0, None, None, 30, 200),
            build_compact_row(0, 1, 1, None, None, 30, 200),
            build_compact_row(1, 1, 1, None, None, 30, 200),
            build_compact_row(3, 1, 1, None, None, 30, 200),
            build_compact_row(3, 0, 0, None, None, 30, 200),
            build_compact_row(1, 1, 0, None, None, 30, 200),
        ];
        let target_rows = [0, 1, 2, 3, 4, 5, 6];
        let mut asked = Vec::new();

        let targets = ReprocessTargets::resolve(
            &rows,
            &target_rows,
            2,
            &chromosomes,
            |phenotype, sample_set, chromosome| {
                let unit = (phenotype, sample_set, chromosome.to_string());
                asked.push(unit.clone());
                unit
            },
        );

        let unit = |row: &CompactResultRow| {
            (
                row.phenotype_idx as usize,
                row.sample_set_idx as usize,
                chromosomes[row.variant_idx as usize].to_string(),
            )
        };
        let mut mapped: Vec<(usize, (usize, usize, String))> = targets
            .par_iter()
            .map(|(idx, target)| (idx, target.clone()))
            .collect();
        mapped.sort();
        let expected: Vec<(usize, (usize, usize, String))> = target_rows
            .iter()
            .map(|&idx| (idx, unit(&rows[idx])))
            .collect();
        assert_eq!(mapped, expected);
        let mut units = asked.clone();
        units.sort();
        units.dedup();
        assert_eq!(asked.len(), units.len(), "asked twice: {asked:?}");
        assert_eq!(asked.len(), 4, "{asked:?}");
    }

    #[test]
    fn a_reprocess_without_a_firth_p_value_is_a_forced_firth_failure() {
        let mut failed = make_result();
        failed.firth_p_value = None;
        let failed = mark_forced_firth_outcome(failed);
        assert_eq!(failed.forced_firth, Some(false));
        assert_eq!(failed.forced_firth_attempted, Some(true));

        let mut succeeded = make_result();
        succeeded.firth_p_value = Some(0.01);
        let succeeded = mark_forced_firth_outcome(succeeded);
        assert_eq!(succeeded.forced_firth, Some(true));
        assert_eq!(succeeded.forced_firth_attempted, Some(true));
    }

    #[test]
    fn test_cross_ancestry_target_flags() {
        let rows = vec![
            build_compact_row(0, 0, 0, Some(0.2), Some(0.001), 30, 200),
            build_compact_row(0, 0, 1, Some(0.5), None, 30, 200),
            build_compact_row(0, 0, 2, Some(0.5), None, 2, 200),
        ];

        let targets = crate::streaming_runner::row_targets::compute_cross_ancestry_targets(
            &rows,
            &[true; 3],
            1,
            1,
            &test_thresholds(),
        );

        assert_eq!(targets, vec![false, true, false]);
    }

    /// Sample set 1's work cannot fit Firth (its Firth null precompute failed,
    /// or its standard fit was unusable), so its row is not targeted even
    /// though it would be eligible. Sample set 2 cannot fit Firth either, so
    /// its significant row cannot trigger the pass for sample set 0.
    #[test]
    fn work_that_cannot_fit_firth_neither_triggers_nor_is_targeted() {
        let not_targeted = vec![
            build_compact_row(0, 0, 0, Some(0.2), Some(0.001), 30, 200),
            build_compact_row(0, 0, 1, Some(0.5), None, 30, 200),
        ];
        let targets = crate::streaming_runner::row_targets::compute_cross_ancestry_targets(
            &not_targeted,
            &[true, false],
            1,
            1,
            &test_thresholds(),
        );
        assert_eq!(targets, vec![false, false]);

        let not_triggering = vec![
            build_compact_row(0, 0, 0, Some(0.5), None, 30, 200),
            build_compact_row(0, 0, 2, Some(1e-12), None, 30, 200),
        ];
        let targets = crate::streaming_runner::row_targets::compute_cross_ancestry_targets(
            &not_triggering,
            &[true, false],
            1,
            1,
            &test_thresholds(),
        );
        assert_eq!(targets, vec![false, false]);
    }

    #[test]
    fn test_compact_row_trigger_with_firth_only() {
        let row = build_compact_row(0, 0, 0, None, Some(0.004), 30, 150);
        assert!(row.is_trigger(0.005, 25));
    }

    #[test]
    fn test_compact_row_not_trigger_when_no_score_or_firth() {
        let row = build_compact_row(0, 0, 0, None, None, 30, 150);
        assert!(!row.is_trigger(0.005, 25));
    }

    /// A row the called-cell route sent to Fisher carries no score or Firth
    /// p-value, so it cannot trigger even when its min cell clears the
    /// trigger bound. The banner prints max(trigger, --fet-min-cell-count)
    /// because of this.
    #[test]
    fn a_fisher_routed_row_above_the_trigger_bound_does_not_trigger() {
        let fisher_routed = build_compact_row(0, 0, 0, None, None, 15, 150);
        assert!(!fisher_routed.is_trigger(0.005, 10));
        let scored = build_compact_row(0, 0, 0, Some(0.001), None, 15, 150);
        assert!(scored.is_trigger(0.005, 10));
    }

    /// `is_trigger` uses `<`, so a called min cell equal to the trigger fires.
    #[test]
    fn a_score_row_at_the_trigger_bound_triggers() {
        let trigger = 25;
        let row = build_compact_row(0, 0, 0, Some(0.001), None, trigger, 150);
        assert!(row.is_trigger(0.05, trigger));
    }

    #[test]
    fn a_score_row_one_below_the_trigger_bound_does_not_trigger() {
        let trigger = 25;
        let row = build_compact_row(0, 0, 0, Some(0.001), None, trigger - 1, 150);
        assert!(!row.is_trigger(0.05, trigger));
    }

    #[test]
    fn test_compact_row_not_eligible_when_firth_already_present() {
        let row = build_compact_row(0, 0, 0, None, Some(0.02), 30, 150);
        assert!(!row.is_eligible(5, 100));
    }

    #[test]
    fn test_preserve_original_test_fields_copies_values_when_missing() {
        let mut firth_result = make_result();
        firth_result.regression_type = RegressionType::FirthRegression;
        firth_result.firth_p_value = Some(0.001);
        firth_result.p_value = 0.001;

        let mut original = make_result();
        original.score_p_value = Some(0.02);
        original.spa_p_value = Some(0.015);
        original.score_beta = Some(0.4_f32);
        original.score_odds_ratio = Some(1.49_f32);
        original.contingency_odds_ratio = Some(1.51_f32);
        original.fe_p_value = Some(0.03);
        original.chi_square = Some(5.0);
        original.score_statistic = Some(2.0);
        original.score_variance = Some(0.8);

        preserve_original_test_fields(&mut firth_result, &original);

        assert_eq!(firth_result.score_p_value, Some(0.02));
        assert_eq!(firth_result.spa_p_value, Some(0.015));
        assert_eq!(firth_result.score_beta, Some(0.4_f32));
        assert_eq!(firth_result.score_odds_ratio, Some(1.49_f32));
        assert_eq!(firth_result.contingency_odds_ratio, Some(1.51_f32));
        assert_eq!(firth_result.fe_p_value, Some(0.03));
        assert_eq!(
            firth_result.chi_square, None,
            "chi_square belongs to the headline test and must not be back-filled"
        );
        assert_eq!(firth_result.score_statistic, Some(2.0));
        assert_eq!(firth_result.score_variance, Some(0.8));
        assert_eq!(firth_result.firth_p_value, Some(0.001));
    }

    #[test]
    fn test_preserve_original_test_fields_does_not_overwrite_existing_values() {
        let mut firth_result = make_result();
        firth_result.regression_type = RegressionType::FirthRegression;
        firth_result.score_p_value = Some(0.04);
        firth_result.spa_p_value = Some(0.045);
        firth_result.score_beta = Some(0.33_f32);
        firth_result.score_odds_ratio = Some(1.39_f32);
        firth_result.contingency_odds_ratio = Some(1.37_f32);
        firth_result.fe_p_value = Some(0.05);
        firth_result.chi_square = Some(7.0);
        firth_result.score_statistic = Some(3.0);
        firth_result.score_variance = Some(1.2);

        let mut original = make_result();
        original.score_p_value = Some(0.02);
        original.spa_p_value = Some(0.015);
        original.score_beta = Some(0.4_f32);
        original.score_odds_ratio = Some(1.49_f32);
        original.contingency_odds_ratio = Some(1.51_f32);
        original.fe_p_value = Some(0.03);
        original.chi_square = Some(5.0);
        original.score_statistic = Some(2.0);
        original.score_variance = Some(0.8);

        preserve_original_test_fields(&mut firth_result, &original);

        assert_eq!(firth_result.score_p_value, Some(0.04));
        assert_eq!(firth_result.spa_p_value, Some(0.045));
        assert_eq!(firth_result.score_beta, Some(0.33_f32));
        assert_eq!(firth_result.score_odds_ratio, Some(1.39_f32));
        assert_eq!(firth_result.contingency_odds_ratio, Some(1.37_f32));
        assert_eq!(firth_result.fe_p_value, Some(0.05));
        assert_eq!(firth_result.chi_square, Some(7.0));
        assert_eq!(firth_result.score_statistic, Some(3.0));
        assert_eq!(firth_result.score_variance, Some(1.2));
    }

    #[test]
    fn test_mark_firth_reprocess_failure_sets_nan_and_error_details() {
        let mut base = make_result();
        base.p_value = 1.0;
        base.regression_type = RegressionType::ScoreTest;
        base.forced_firth = None;
        base.error_details = None;
        base.error_kind = None;

        let failed = mark_firth_reprocess_failure(
            base,
            &GwasError::from_kind(GwasErrorKind::FirthReprocess),
        );

        assert!(failed.p_value.is_nan());
        assert!(
            failed.firth_p_value.is_none(),
            "firth_p_value must be None on a failed Firth row, not Some(NaN)"
        );
        assert_eq!(
            failed.error_details.as_deref(),
            Some("Firth failed: reprocess")
        );
        assert_eq!(failed.error_kind, Some(GwasErrorKind::FirthReprocess));
        assert_eq!(failed.result_status, ResultStatus::Failed);
        // The row is NOT a Firth result (Firth failed), but the
        // consistent-test-type feature WAS active when this row was
        // queued for forced reprocess. Tri-state: outcome = Some(false),
        // intent = Some(true).
        assert_eq!(failed.forced_firth, Some(false));
        assert_eq!(failed.forced_firth_attempted, Some(true));
        assert_eq!(failed.regression_type, RegressionType::FirthRegression);
    }

    #[test]
    fn test_mark_firth_reprocess_failure_preserves_original_context_fields() {
        let mut base = make_result();
        base.score_odds_ratio = Some(1.25_f32);
        base.contingency_odds_ratio = Some(1.30_f32);
        base.fe_p_value = Some(0.42);

        let failed = mark_firth_reprocess_failure(
            base,
            &GwasError::from_kind(GwasErrorKind::FirthReprocess),
        );

        assert_eq!(failed.score_odds_ratio, Some(1.25_f32));
        assert_eq!(failed.contingency_odds_ratio, Some(1.30_f32));
        assert_eq!(failed.fe_p_value, Some(0.42));
    }

    #[test]
    fn test_mark_firth_reprocess_failure_does_not_promote_even_when_fe_finite() {
        // The seam owns Fisher promotion. The failure helper must produce a
        // raw NaN row; promotion is the buffer-fill loop's job. Asserting
        // this here keeps the helper narrow if anyone tries to fold the
        // promotion call back into it.
        let mut base = make_result();
        base.fe_p_value = Some(0.01);

        let failed = mark_firth_reprocess_failure(
            base,
            &GwasError::from_kind(GwasErrorKind::FirthReprocess),
        );

        assert!(failed.p_value.is_nan());
        assert_eq!(failed.regression_type, RegressionType::FirthRegression);
    }

    /// Proves only that `finalize_buffered_result` honors a declined failed
    /// fit on the row `mark_firth_reprocess_failure` builds. No production-path
    /// test drives a cross-ancestry reprocess failure: that needs a Firth fit
    /// that fails on demand inside the rayon reprocess loop. No known data
    /// does, and the score path's thread-local failure hooks do not reach
    /// that loop.
    #[test]
    fn a_declined_failed_fit_keeps_a_forced_firth_failure_off_fisher() {
        let mut base = make_result();
        base.fe_p_value = Some(0.012);
        let failed = mark_firth_reprocess_failure(
            base,
            &GwasError::from_kind(GwasErrorKind::FirthReprocess),
        );

        let row = finalize_buffered_result(failed, FisherHeadline::default().declining_for_test());

        assert!(row.p_value.is_nan());
        assert_eq!(row.regression_type, RegressionType::FirthRegression);
        assert_eq!(row.fe_p_value, Some(0.012));
        assert_eq!(row.forced_firth_attempted, Some(true));
        assert_eq!(row.result_status, ResultStatus::Failed);
    }

    #[test]
    fn the_cross_ancestry_trigger_reads_its_own_threshold_not_the_fisher_route() {
        for (fisher_min_cell, trigger) in [(5, 30), (30, 5)] {
            let config = VectorizedBatchConfig {
                fisher: FisherHeadline::default().with_min_cell_count(fisher_min_cell),
                consistent_test_type_trigger_mcc: trigger,
                ..VectorizedBatchConfig::default()
            };
            assert_eq!(
                CrossAncestryThresholds::from_config(&config).min_mcc_trigger,
                trigger,
                "fisher min cell {fisher_min_cell}"
            );
        }
    }

    #[test]
    fn test_forced_firth_attempted_survives_fisher_promotion() {
        let mut base = make_result();
        base.fe_p_value = Some(0.012);
        base.chi_square = Some(5.0);

        let mut row = mark_firth_reprocess_failure(
            base,
            &GwasError::from_kind(GwasErrorKind::FirthReprocess),
        );
        row.finalize_with_fisher_fallback(
            crate::vectorized_batch_processor::FisherHeadline::default(),
        );

        assert_eq!(row.regression_type, RegressionType::FisherExact);
        assert_eq!(row.p_value, 0.012);
        assert_eq!(
            row.chi_square, None,
            "a forced-Firth failure promoted to Fisher must not keep the score statistic"
        );
        // Tri-state preserved through promotion: failure helper set
        // Some(false), finalize keeps Some(false) because the input was
        // Some(_).
        assert_eq!(row.forced_firth, Some(false));
        assert_eq!(row.forced_firth_attempted, Some(true));
        assert_eq!(
            row.error_details.as_deref(),
            Some("Firth failed: reprocess")
        );
    }

    #[test]
    fn test_non_forced_row_has_no_attempted_flag() {
        // A row that never went through the cross-ancestry forced-Firth
        // pipeline must carry both flags as None so consumers can
        // distinguish "regular result" from "forced Firth attempted".
        let row = make_result();
        assert_eq!(row.forced_firth, None);
        assert_eq!(row.forced_firth_attempted, None);
    }

    fn round_trip_block_index_inputs() -> (
        Vec<empiroar_core::genetic_utils::ETXRoaringGenotype>,
        Vec<PhenotypeBitmap>,
        Vec<empiroar_identity::sample_utils::SampleSet>,
        VectorizedBatchProcessor,
    ) {
        let variants = vec![
            empiroar_core::genetic_utils::ETXRoaringGenotype::from_bitmaps(
                "chr1:123:A:G".to_string(),
                croaring::Bitmap::new(),
                croaring::Bitmap::new(),
                croaring::Bitmap::new(),
                VariantOrientation::PROVISIONAL_PLINK,
            ),
        ];
        let phenotypes = vec![crate::streaming_runner::select::tests::pheno("phe1")];
        let sample_sets = vec![empiroar_identity::sample_utils::SampleSet::from_indices(
            &[0, 1],
            "pop1".to_string(),
        )];
        let processor = crate::vectorized_batch_processor::VectorizedBatchProcessorBuilder::new(
            vec!["s0".to_string(), "s1".to_string()],
            VectorizedBatchConfig::default(),
            std::sync::Arc::new(crate::error_ledger::NoOpGwasRecorder),
            DatasetGenotypeCoding::STANDARD,
        )
        .build()
        .expect("processor construction should succeed");
        (variants, phenotypes, sample_sets, processor)
    }

    fn round_trip_block_index<'a>(
        variants: &'a [empiroar_core::genetic_utils::ETXRoaringGenotype],
        phenotypes: &'a [PhenotypeBitmap],
        sample_sets: &'a [empiroar_identity::sample_utils::SampleSet],
    ) -> BlockIndex<'a> {
        let mut variant_index = std::collections::HashMap::new();
        let mut variant_chromosomes = Vec::new();
        let mut variant_key_chromosomes = Vec::new();
        let mut variant_positions = Vec::new();
        for (idx, variant) in variants.iter().enumerate() {
            variant_index.insert(variant.variant_id.as_str(), idx as u32);
            // A legacy spelling: rows keep the stored `1`, keys use `chr1`.
            variant_chromosomes.push(Arc::<str>::from("1"));
            variant_key_chromosomes.push(Arc::<str>::from("chr1"));
            variant_positions.push(123_u32);
        }
        let mut phenotype_index = std::collections::HashMap::new();
        for (idx, phenotype) in phenotypes.iter().enumerate() {
            phenotype_index.insert(phenotype.id.as_str(), idx as u32);
        }
        let mut sample_set_index = std::collections::HashMap::new();
        for (idx, sample_set) in sample_sets.iter().enumerate() {
            sample_set_index.insert(sample_set.sample_set_id.as_str(), idx as u32);
        }
        BlockIndex {
            variants,
            phenotypes,
            sample_sets,
            variant_index,
            phenotype_index,
            sample_set_index,
            variant_chromosomes,
            variant_key_chromosomes,
            variant_positions,
            variant_alleles: variants.iter().map(|_| None).collect(),
        }
    }

    #[test]
    fn forced_firth_attempted_round_trips_through_compact_result_row() {
        // Cross-ancestry compaction serialises every per-pair result into
        // CompactResultRow and rehydrates it via into_result before the
        // buffer-fill seam. If either side drops forced_firth_attempted,
        // the cross-ancestry forced-Firth row would silently lose its
        // intent flag at compaction time. This guards both directions of
        // the round-trip.
        let (variants, phenotypes, sample_sets, processor) = round_trip_block_index_inputs();
        let index = round_trip_block_index(&variants, &phenotypes, &sample_sets);

        let mut original = make_result();
        original.mark_forced_firth_succeeded();
        assert_eq!(original.forced_firth, Some(true));
        assert_eq!(original.forced_firth_attempted, Some(true));

        let compact = CompactResultRow::from_result(original.clone(), &index)
            .expect("from_result should succeed for a fixture matching the index");
        assert_eq!(compact.forced_firth, Some(true));
        assert_eq!(compact.forced_firth_attempted, Some(true));

        let restored = compact.into_result(&index, &processor);
        assert_eq!(restored.forced_firth, Some(true));
        assert_eq!(restored.forced_firth_attempted, Some(true));
        assert_eq!(
            restored.chromosome.as_ref(),
            "1",
            "rows take the stored spelling"
        );
    }

    #[test]
    fn forced_firth_attempted_round_trip_preserves_failure_state() {
        // The cross-ancestry pipeline can also queue a row where forced
        // Firth was attempted but failed (forced_firth=Some(false),
        // forced_firth_attempted=Some(true)). Verify the round-trip
        // preserves that state too, not just the success state.
        let (variants, phenotypes, sample_sets, processor) = round_trip_block_index_inputs();
        let index = round_trip_block_index(&variants, &phenotypes, &sample_sets);

        let mut original = make_result();
        original.mark_forced_firth_failed_for_fisher_fallback();
        assert_eq!(original.forced_firth, Some(false));
        assert_eq!(original.forced_firth_attempted, Some(true));

        let compact = CompactResultRow::from_result(original.clone(), &index)
            .expect("from_result should succeed for a fixture matching the index");
        let restored = compact.into_result(&index, &processor);

        assert_eq!(restored.forced_firth, Some(false));
        assert_eq!(restored.forced_firth_attempted, Some(true));
    }

    /// Cross-ancestry compaction rehydrates a row from the block index.
    /// The allele handle must survive that path; the compact row itself
    /// does not grow a field for it.
    #[test]
    fn identity_request_follows_the_write_schema() {
        use arrow::datatypes::{DataType, Field, Schema};

        let with_alleles = Schema::new(vec![
            Field::new("position", DataType::UInt32, false),
            Field::new("effect_allele", DataType::Utf8, true),
        ]);
        assert_eq!(
            identity_columns_for_file_schema(&with_alleles),
            IdentityColumns::LocusAndAlleles
        );

        let other_only = Schema::new(vec![Field::new("other_allele", DataType::Utf8, true)]);
        assert_eq!(
            identity_columns_for_file_schema(&other_only),
            IdentityColumns::LocusAndAlleles
        );

        let locus_only = Schema::new(vec![
            Field::new("position", DataType::UInt32, false),
            Field::new("beta", DataType::Float32, true),
        ]);
        assert_eq!(
            identity_columns_for_file_schema(&locus_only),
            IdentityColumns::Locus
        );

        let default_file = crate::results_repo::gwas_physical_schema();
        assert_eq!(
            identity_columns_for_file_schema(&default_file),
            IdentityColumns::LocusAndAlleles,
            "the default catalog includes both allele columns"
        );
    }

    #[test]
    fn alleles_round_trip_through_compact_result_row() {
        use empiroar_core::variant_alleles::VariantAlleles;

        let (variants, phenotypes, sample_sets, processor) = round_trip_block_index_inputs();
        let mut index = round_trip_block_index(&variants, &phenotypes, &sample_sets);
        let alleles = Arc::new(VariantAlleles::new(Arc::from("A"), Arc::from("G")));
        index.variant_alleles = vec![Some(Arc::clone(&alleles))];

        let original = make_result();
        let compact = CompactResultRow::from_result(original, &index)
            .expect("from_result should succeed for a fixture matching the index");
        let restored = compact.into_result(&index, &processor);

        let restored_alleles = restored
            .alleles
            .as_ref()
            .expect("alleles survive compaction");
        assert!(Arc::ptr_eq(&restored_alleles, &alleles));
        assert_eq!(restored.effect_allele(), Some("G"));
        assert_eq!(restored.other_allele(), Some("A"));
    }

    #[test]
    fn finalize_buffered_result_promotes_failure_with_finite_fe() {
        // Buffer-fill seam invariant: a NaN-headline row carrying a
        // finite fe_p_value must come out as RegressionType::FisherExact
        // with the Fisher value as the headline, after running through
        // the seam helper that the cross-ancestry buffer-fill loop calls.
        let mut row = make_result();
        row.p_value = f64::NAN;
        row.regression_type = RegressionType::FirthRegression;
        row.firth_p_value = Some(f64::NAN);
        row.fe_p_value = Some(0.018);
        row.error_details = Some("Firth failed: non-convergence".to_string());

        let after = finalize_buffered_result(
            row,
            crate::vectorized_batch_processor::FisherHeadline::default(),
        );

        assert_eq!(after.regression_type, RegressionType::FisherExact);
        assert_eq!(after.p_value, 0.018);
        assert_eq!(
            after.error_details.as_deref(),
            Some("Firth failed: non-convergence")
        );
    }

    #[test]
    fn finalize_buffered_result_leaves_success_row_alone() {
        // Buffer-fill seam invariant: success rows (finite p_value) must
        // pass through unchanged — the helper must rely on
        // finalize_with_fisher_fallback's success-row guard and not
        // mutate anything for them.
        let mut row = make_result();
        row.p_value = 0.04;
        row.fe_p_value = Some(0.07);
        let before = row.clone();

        let after = finalize_buffered_result(
            row,
            crate::vectorized_batch_processor::FisherHeadline::default(),
        );

        assert_eq!(after.p_value, before.p_value);
        assert_eq!(after.regression_type, before.regression_type);
        assert_eq!(after.fe_p_value, before.fe_p_value);
    }

    #[test]
    fn finalize_buffered_result_leaves_failure_with_no_fe_alone() {
        // Buffer-fill seam invariant: a NaN-headline row with no Fisher
        // value available must remain unrecoverable (NaN preserved) so
        // consumers can detect it. Ensures the seam doesn't fabricate a
        // Fisher value out of nowhere.
        let mut row = make_result();
        row.p_value = f64::NAN;
        row.regression_type = RegressionType::ScoreTest;
        row.error_kind = Some(crate::entities::GwasErrorKind::ScoreInsufficientInformation);
        row.fe_p_value = None;
        row.error_details = Some("score: insufficient information".to_string());

        let after = finalize_buffered_result(
            row,
            crate::vectorized_batch_processor::FisherHeadline::default(),
        );

        assert!(after.p_value.is_nan());
        assert_eq!(after.regression_type, RegressionType::ScoreTest);
        assert_eq!(after.fe_p_value, None);
    }
}
