//! Per-cohort row value object at the meta-sink boundary.
//!
//! [`MetaInputRow`] is the seam type the [`crate::meta::sink::MetaSink`] reads.
//! It carries only the fields the pivot, filter, and aggregator need; it never
//! names a GWAS-specific record type. The streaming and replay sources both
//! convert their native records to `MetaInputRow` immediately before
//! `sink.accept(...)`; the conversion is sink-local (constructed on the
//! caller's stack frame) and never crosses an mpsc channel.
//!
//! Borrowed fields keep construction allocation-free. Lifetimes are sink-local
//! by design: `accept` consumes the rows synchronously, so no borrowed value
//! escapes the call.

use std::sync::Arc;

use crate::entities::AssociationResult;
use crate::entities::{GwasErrorKind, RegressionType};

/// Minimal per-cohort row required by the meta pivot.
///
/// Decouples the meta core from any specific source schema. The borrowed
/// `Arc<str>` for `phenotype_id` and `chrom` lets the sink clone an existing
/// interned string into the per-variant pivot key with a single atomic
/// increment instead of a fresh allocation; producers (streaming or replay)
/// must intern those strings once per source group.
pub(crate) struct MetaInputRow<'a> {
    pub sample_set_id: &'a str,
    pub variant_id: &'a str,
    pub phenotype_id: &'a Arc<str>,
    pub chrom: &'a Arc<str>,
    pub position: u32,
    pub beta: Option<f32>,
    pub standard_error: Option<f32>,
    /// 1-df chi-square backing the headline. Firth meta recomputes SE from
    /// this and `beta`. `None` when the source omitted the column; a null
    /// cell is the same absence. Not a meta output column.
    pub chi_square: Option<f64>,
    pub regression_type: RegressionType,
    pub n_samples: u32,
    pub n_cases: u32,
    pub n_controls: u32,
    pub n_alt_alleles: u32,
    pub n_ref_alleles: u32,
    /// 2x2 contingency cell: alt allele in cases.
    pub n_alt_cases: u32,
    /// 2x2 contingency cell: alt allele in controls.
    pub n_alt_controls: u32,
    /// 2x2 contingency cell: ref allele in cases.
    pub n_ref_cases: u32,
    /// 2x2 contingency cell: ref allele in controls.
    pub n_ref_controls: u32,
    /// Smallest 2x2 cell count for this cohort; reduced across cohorts into the
    /// meta output `meta_mcc`.
    pub min_cell_count: u32,
    /// In-memory headline. Copied so [`crate::entities::emitted_headline_p_value`]
    /// can reject a row whose Parquet headline is null. A present value in
    /// `(0, 1)` is also the Fisher's exact p-arm weight when chi-square and
    /// the stored SE are missing. A present `1` has z of 0 and is not a
    /// weight. Not copied into meta output. A null Parquet cell is stored as
    /// NaN.
    pub p_value: f64,
    /// The source file omitted the `p_value` column. Replay then stores `1.0`
    /// in [`Self::p_value`] so a missing column is not a null headline. That
    /// stand-in is not a Fisher's exact statistic. Inline rows always observed
    /// the column.
    pub p_value_absent: bool,
    /// Kind recorded by the writer. Nulls a finite headline only when it
    /// describes the terminal test. `Copy`.
    pub error_kind: Option<GwasErrorKind>,
    /// Replay saw a non-null `error_kind` cell whose name did not parse.
    /// Not a clean row. Inline construction leaves this false.
    pub unrecognized_error_kind: bool,
    /// Replay saw a null, blank, or unknown `regression_type` cell. The row
    /// is [`RegressionType::None`]. Inline construction leaves this false:
    /// a computed result always has a known type.
    pub unrecognized_regression_type: bool,
    /// Allele `beta` is relative to. Replay borrows the parquet cell. Inline
    /// borrows the allele the result already stored. `None` is a null cell
    /// or no stored label. `None` and `""` both make the row a
    /// non-contributor, counted in `n_dropped_no_allele` once the earlier
    /// gates admit it.
    pub effect_allele: Option<&'a str>,
}

impl<'a> MetaInputRow<'a> {
    /// Borrow a streaming-path [`AssociationResult`] as a [`MetaInputRow`].
    /// Zero allocations: every field is either copied (numerics) or borrowed.
    ///
    /// `effect_allele` is the stored label the writer already oriented to
    /// ALT, or `None` when it was never stored (a legacy shard, or an RSID
    /// with no allele columns).
    pub(crate) fn from_association(rec: &'a AssociationResult) -> Self {
        Self {
            sample_set_id: rec.sample_set_id.as_ref(),
            variant_id: rec.variant_phenotype_pair.variant_id.as_str(),
            phenotype_id: &rec.variant_phenotype_pair.phenotype_id,
            chrom: &rec.chromosome,
            position: rec.position,
            beta: rec.beta,
            standard_error: rec.standard_error,
            chi_square: rec.chi_square,
            regression_type: rec.regression_type.clone(),
            n_samples: rec.table.n,
            n_cases: rec.table.n_cases,
            n_controls: rec.table.n_controls,
            n_alt_alleles: rec.table.n_alt_alleles,
            n_ref_alleles: rec.table.n_ref_alleles,
            n_alt_cases: rec.table.n_alt_cases,
            n_alt_controls: rec.table.n_alt_controls,
            n_ref_cases: rec.table.n_ref_cases,
            n_ref_controls: rec.table.n_ref_controls,
            min_cell_count: rec.table.min_cell_count,
            p_value: rec.p_value,
            p_value_absent: false,
            error_kind: rec.error_kind,
            unrecognized_error_kind: false,
            unrecognized_regression_type: false,
            effect_allele: rec.effect_allele(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entities::{
        BinaryContingencyTable, RegressionType, ResultStatus, VariantPhenotypePair,
    };

    fn empty_table() -> BinaryContingencyTable {
        BinaryContingencyTable {
            n_alt_cases: 20,
            n_alt_controls: 230,
            n_ref_cases: 180,
            n_ref_controls: 1988,
            n: 1234,
            n_cases: 100,
            n_controls: 1134,
            n_alt_alleles: 250,
            n_ref_alleles: 2218,
            min_cell_count: 20,
            n_gt_missing: 0,
        }
    }

    fn make_ar() -> AssociationResult {
        AssociationResult {
            variant_phenotype_pair: VariantPhenotypePair {
                variant_id: "chr1:42:A:G".to_string(),
                phenotype_id: Arc::from("pheno1"),
            },
            sample_set_id: Arc::from("pop1"),
            chromosome: Arc::from("chr1"),
            position: 42,
            p_value: 0.5,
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
            beta: Some(0.25),
            standard_error: Some(0.1),
            chi_square: None,
            score_statistic: None,
            score_variance: None,
            regression_type: RegressionType::ScoreTest,
            table: empty_table(),
            forced_firth: None,
            forced_firth_attempted: None,
            genotype_recoded: None,
            reoriented: false,
            fisher_route: None,
            alleles: None,
        }
    }

    fn alleles(
        reference: &str,
        alternate: &str,
    ) -> Option<Arc<empiroar_core::variant_alleles::VariantAlleles>> {
        Some(Arc::new(
            empiroar_core::variant_alleles::VariantAlleles::new(
                Arc::from(reference),
                Arc::from(alternate),
            ),
        ))
    }

    #[test]
    fn from_association_borrows_all_string_fields() {
        let mut ar = make_ar();
        ar.alleles = alleles("A", "G");
        let row = MetaInputRow::from_association(&ar);
        assert_eq!(row.sample_set_id, "pop1");
        assert_eq!(row.variant_id, "chr1:42:A:G");
        assert_eq!(row.phenotype_id.as_ref(), "pheno1");
        assert_eq!(row.chrom.as_ref(), "chr1");
        assert_eq!(row.position, 42);
        assert_eq!(row.effect_allele, Some("G"));
    }

    /// A row with no stored allele still reaches the sink, which counts it
    /// in `n_dropped_no_allele` like a null replay cell.
    #[test]
    fn from_association_keeps_a_row_with_no_stored_allele() {
        let ar = make_ar();
        assert!(ar.effect_allele().is_none());
        assert_eq!(MetaInputRow::from_association(&ar).effect_allele, None);
    }

    #[test]
    fn from_association_copies_numeric_fields_from_table() {
        let mut ar = make_ar();
        ar.alleles = alleles("A", "G");
        let row = MetaInputRow::from_association(&ar);
        assert_eq!(row.beta, Some(0.25));
        assert_eq!(row.standard_error, Some(0.1));
        assert_eq!(row.n_samples, 1234);
        assert_eq!(row.n_cases, 100);
        assert_eq!(row.n_controls, 1134);
        assert_eq!(row.n_alt_alleles, 250);
        assert_eq!(row.n_ref_alleles, 2218);
    }

    #[test]
    fn from_association_copies_contingency_cells_and_mcc() {
        let mut ar = make_ar();
        ar.alleles = alleles("A", "G");
        let row = MetaInputRow::from_association(&ar);
        assert_eq!(row.n_alt_cases, 20);
        assert_eq!(row.n_alt_controls, 230);
        assert_eq!(row.n_ref_cases, 180);
        assert_eq!(row.n_ref_controls, 1988);
        assert_eq!(row.min_cell_count, 20);
    }

    #[test]
    fn from_association_copies_headline_fields() {
        let mut ar = make_ar();
        ar.p_value = 0.04;
        ar.error_kind = Some(crate::entities::GwasErrorKind::FirthNullModelUnavailable);
        ar.alleles = alleles("A", "G");
        let row = MetaInputRow::from_association(&ar);
        assert_eq!(row.p_value, 0.04);
        assert_eq!(
            row.error_kind,
            Some(crate::entities::GwasErrorKind::FirthNullModelUnavailable)
        );
        assert!(!row.unrecognized_error_kind);
    }

    #[test]
    fn from_association_copies_none_and_does_not_mark_it_unrecognized() {
        let mut ar = make_ar();
        ar.regression_type = RegressionType::None;
        ar.alleles = alleles("A", "G");
        let row = MetaInputRow::from_association(&ar);
        assert_eq!(row.regression_type, RegressionType::None);
        assert!(!row.unrecognized_regression_type);
    }

    #[test]
    fn from_association_preserves_arc_identity_for_phenotype_and_chrom() {
        // A future caller could clone the borrowed Arc into VariantKey with
        // an atomic increment instead of a fresh allocation. Pin that the
        // borrowed Arc is the same pointer as the source.
        let mut ar = make_ar();
        ar.alleles = alleles("A", "G");
        let row = MetaInputRow::from_association(&ar);
        assert!(Arc::ptr_eq(
            row.phenotype_id,
            &ar.variant_phenotype_pair.phenotype_id
        ));
        assert!(Arc::ptr_eq(row.chrom, &ar.chromosome));
    }
}
