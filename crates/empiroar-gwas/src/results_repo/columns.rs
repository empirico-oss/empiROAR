//! Column catalog for the GWAS association-result table.
//!
//! Membership in [`GwasColumn::ALL`] is what publishes a column. A variant
//! that is only in the enum is neither in the schema nor written. The spec
//! and `build` matches are exhaustive over the enum, so a published column
//! cannot lack a type or a value.

use arrow::array::{
    ArrayRef, BooleanBuilder, PrimitiveBuilder, StringArray, StringBuilder, UInt32Array,
};
use arrow::datatypes::{ArrowPrimitiveType, DataType, Field, Float32Type, Float64Type};
use std::sync::Arc;

use crate::entities::{emitted_headline_p_value, GwasErrorKind, RegressionType};
use crate::AssociationResult;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum GwasColumn {
    GeneticEntityId,
    PhenotypeId,
    SampleSetId,
    Chrom,
    Position,
    EffectAllele,
    OtherAllele,
    PValue,
    ScorePValue,
    FirthPValue,
    SpaPValue,
    FePValue,
    ChiSquare,
    NegLog10PValue,
    ErrorDetails,
    ErrorKind,
    ScoreBeta,
    FirthBeta,
    ScoreOddsRatio,
    FirthOddsRatio,
    ContingencyOddsRatio,
    StandardError,
    RegressionType,
    NAltCases,
    NAltControls,
    NRefCases,
    NRefControls,
    NSamples,
    NCases,
    NControls,
    NAltAlleles,
    NRefAlleles,
    Aaf,
    AafCases,
    AafControls,
    MinCellCount,
    NGtMissing,
    ForcedFirth,
    ForcedFirthAttempted,
    OddsRatio,
    Beta,
}

struct Spec {
    name: &'static str,
    data_type: DataType,
    nullable: bool,
}

impl GwasColumn {
    pub(crate) const ALL: &'static [GwasColumn] = &[
        Self::GeneticEntityId,
        Self::PhenotypeId,
        Self::SampleSetId,
        Self::Chrom,
        Self::Position,
        Self::EffectAllele,
        Self::OtherAllele,
        Self::PValue,
        Self::ScorePValue,
        Self::FirthPValue,
        Self::SpaPValue,
        Self::FePValue,
        Self::ChiSquare,
        Self::NegLog10PValue,
        Self::ErrorDetails,
        Self::ErrorKind,
        Self::ScoreBeta,
        Self::FirthBeta,
        Self::ScoreOddsRatio,
        Self::FirthOddsRatio,
        Self::ContingencyOddsRatio,
        Self::StandardError,
        Self::RegressionType,
        Self::NAltCases,
        Self::NAltControls,
        Self::NRefCases,
        Self::NRefControls,
        Self::NSamples,
        Self::NCases,
        Self::NControls,
        Self::NAltAlleles,
        Self::NRefAlleles,
        Self::Aaf,
        Self::AafCases,
        Self::AafControls,
        Self::MinCellCount,
        Self::NGtMissing,
        Self::ForcedFirth,
        Self::ForcedFirthAttempted,
        Self::OddsRatio,
        Self::Beta,
    ];

    fn spec(self) -> Spec {
        match self {
            Self::GeneticEntityId => Spec {
                name: "genetic_entity_id",
                data_type: DataType::Utf8,
                nullable: false,
            },
            Self::PhenotypeId => Spec {
                name: "phenotype_id",
                data_type: DataType::Utf8,
                nullable: false,
            },
            Self::SampleSetId => Spec {
                name: "sample_set_id",
                data_type: DataType::Utf8,
                nullable: false,
            },
            Self::Chrom => Spec {
                name: "chrom",
                data_type: DataType::Utf8,
                nullable: false,
            },
            Self::Position => Spec {
                name: "position",
                data_type: DataType::UInt32,
                nullable: false,
            },
            Self::EffectAllele => Spec {
                name: "effect_allele",
                data_type: DataType::Utf8,
                nullable: true,
            },
            Self::OtherAllele => Spec {
                name: "other_allele",
                data_type: DataType::Utf8,
                nullable: true,
            },
            Self::PValue => Spec {
                name: "p_value",
                data_type: DataType::Float64,
                // Null when the in-memory headline is non-finite, and when
                // `error_kind` describes the terminal test. See
                // `emitted_headline_p_value`.
                nullable: true,
            },
            Self::ScorePValue => Spec {
                name: "score_p_value",
                data_type: DataType::Float64,
                nullable: true,
            },
            Self::FirthPValue => Spec {
                name: "firth_p_value",
                data_type: DataType::Float64,
                nullable: true,
            },
            Self::SpaPValue => Spec {
                name: "spa_p_value",
                data_type: DataType::Float64,
                nullable: true,
            },
            Self::FePValue => Spec {
                name: "fe_p_value",
                data_type: DataType::Float64,
                nullable: true,
            },
            Self::ChiSquare => Spec {
                name: "chi_square",
                data_type: DataType::Float64,
                nullable: true,
            },
            Self::NegLog10PValue => Spec {
                name: "neg_log10_p_value",
                data_type: DataType::Float64,
                nullable: true,
            },
            Self::ErrorDetails => Spec {
                name: "error_details",
                data_type: DataType::Utf8,
                nullable: true,
            },
            Self::ErrorKind => Spec {
                name: "error_kind",
                data_type: DataType::Utf8,
                nullable: true,
            },
            Self::ScoreBeta => Spec {
                name: "score_beta",
                data_type: DataType::Float32,
                nullable: true,
            },
            Self::FirthBeta => Spec {
                name: "firth_beta",
                data_type: DataType::Float32,
                nullable: true,
            },
            Self::ScoreOddsRatio => Spec {
                name: "score_odds_ratio",
                data_type: DataType::Float32,
                nullable: true,
            },
            Self::FirthOddsRatio => Spec {
                name: "firth_odds_ratio",
                data_type: DataType::Float32,
                nullable: true,
            },
            Self::ContingencyOddsRatio => Spec {
                name: "contingency_odds_ratio",
                data_type: DataType::Float32,
                nullable: true,
            },
            Self::StandardError => Spec {
                name: "standard_error",
                data_type: DataType::Float32,
                nullable: true,
            },
            Self::RegressionType => Spec {
                name: "regression_type",
                data_type: DataType::Utf8,
                nullable: false,
            },
            Self::NAltCases => Spec {
                name: "n_alt_cases",
                data_type: DataType::UInt32,
                nullable: false,
            },
            Self::NAltControls => Spec {
                name: "n_alt_controls",
                data_type: DataType::UInt32,
                nullable: false,
            },
            Self::NRefCases => Spec {
                name: "n_ref_cases",
                data_type: DataType::UInt32,
                nullable: false,
            },
            Self::NRefControls => Spec {
                name: "n_ref_controls",
                data_type: DataType::UInt32,
                nullable: false,
            },
            Self::NSamples => Spec {
                name: "n_samples",
                data_type: DataType::UInt32,
                nullable: false,
            },
            Self::NCases => Spec {
                name: "n_cases",
                data_type: DataType::UInt32,
                nullable: false,
            },
            Self::NControls => Spec {
                name: "n_controls",
                data_type: DataType::UInt32,
                nullable: false,
            },
            Self::NAltAlleles => Spec {
                name: "n_alt_alleles",
                data_type: DataType::UInt32,
                nullable: false,
            },
            Self::NRefAlleles => Spec {
                name: "n_ref_alleles",
                data_type: DataType::UInt32,
                nullable: false,
            },
            Self::Aaf => Spec {
                name: "aaf",
                data_type: DataType::Float32,
                nullable: true,
            },
            Self::AafCases => Spec {
                name: "aaf_cases",
                data_type: DataType::Float32,
                nullable: true,
            },
            Self::AafControls => Spec {
                name: "aaf_controls",
                data_type: DataType::Float32,
                nullable: true,
            },
            Self::MinCellCount => Spec {
                name: "min_cell_count",
                data_type: DataType::UInt32,
                nullable: false,
            },
            Self::NGtMissing => Spec {
                name: "n_gt_missing",
                data_type: DataType::UInt32,
                nullable: false,
            },
            Self::ForcedFirth => Spec {
                name: "forced_firth",
                data_type: DataType::Boolean,
                nullable: true,
            },
            Self::ForcedFirthAttempted => Spec {
                name: "forced_firth_attempted",
                data_type: DataType::Boolean,
                nullable: true,
            },
            Self::OddsRatio => Spec {
                name: "odds_ratio",
                data_type: DataType::Float32,
                nullable: true,
            },
            Self::Beta => Spec {
                name: "beta",
                data_type: DataType::Float32,
                nullable: true,
            },
        }
    }

    pub(crate) fn name(self) -> &'static str {
        self.spec().name
    }

    pub(crate) fn data_type(self) -> DataType {
        self.spec().data_type
    }

    pub(crate) fn nullable(self) -> bool {
        self.spec().nullable
    }

    pub(crate) fn field(self) -> Field {
        Field::new(self.name(), self.data_type(), self.nullable())
    }

    /// Linear scan. Resolved once per batch, not per row.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|column| column.name() == name)
    }

    pub(crate) fn build(self, rows: &[AssociationResult]) -> ArrayRef {
        match self {
            Self::GeneticEntityId => utf8_owned(rows, |row| {
                Some(row.variant_phenotype_pair.variant_id.as_str())
            }),
            Self::PhenotypeId => utf8(rows, |row| {
                Some(row.variant_phenotype_pair.phenotype_id.as_ref())
            }),
            Self::SampleSetId => utf8(rows, |row| Some(row.sample_set_id.as_ref())),
            Self::Chrom => utf8(rows, |row| Some(row.chromosome.as_ref())),
            Self::Position => u32s(rows, |row| row.position),
            Self::EffectAllele => allele_column(rows, AssociationResult::effect_allele),
            Self::OtherAllele => allele_column(rows, AssociationResult::other_allele),
            Self::PValue => f64_opts(rows, |row| {
                emitted_headline_p_value(row.p_value, &row.regression_type, row.error_kind)
            }),
            Self::ScorePValue => f64_opts(rows, |row| row.score_p_value),
            Self::FirthPValue => f64_opts(rows, |row| row.firth_p_value),
            Self::SpaPValue => f64_opts(rows, |row| row.spa_p_value),
            Self::FePValue => f64_opts(rows, |row| row.fe_p_value),
            Self::ChiSquare => f64_opts(rows, |row| row.chi_square),
            Self::NegLog10PValue => f64_opts(rows, AssociationResult::neg_log10_p_value),
            Self::ErrorDetails => utf8_owned(rows, |row| row.error_details.as_deref()),
            Self::ErrorKind => utf8(rows, |row| row.error_kind.map(GwasErrorKind::serde_name)),
            Self::ScoreBeta => f32_opts(rows, |row| row.score_beta),
            Self::FirthBeta => f32_opts(rows, |row| row.firth_beta),
            Self::ScoreOddsRatio => f32_opts(rows, |row| row.score_odds_ratio),
            Self::FirthOddsRatio => f32_opts(rows, |row| row.firth_odds_ratio),
            Self::ContingencyOddsRatio => f32_opts(rows, |row| row.contingency_odds_ratio),
            Self::StandardError => f32_opts(rows, |row| row.standard_error),
            Self::RegressionType => utf8(rows, |row| {
                Some(RegressionType::label(&row.regression_type))
            }),
            Self::NAltCases => u32s(rows, |row| row.table.n_alt_cases),
            Self::NAltControls => u32s(rows, |row| row.table.n_alt_controls),
            Self::NRefCases => u32s(rows, |row| row.table.n_ref_cases),
            Self::NRefControls => u32s(rows, |row| row.table.n_ref_controls),
            Self::NSamples => u32s(rows, |row| row.table.n),
            Self::NCases => u32s(rows, |row| row.table.n_cases),
            Self::NControls => u32s(rows, |row| row.table.n_controls),
            Self::NAltAlleles => u32s(rows, |row| row.table.n_alt_alleles),
            Self::NRefAlleles => u32s(rows, |row| row.table.n_ref_alleles),
            Self::Aaf => f32_opts(rows, |row| {
                row.table.allele_frequencies().overall.map(|v| v as f32)
            }),
            Self::AafCases => f32_opts(rows, |row| {
                row.table.allele_frequencies().cases.map(|v| v as f32)
            }),
            Self::AafControls => f32_opts(rows, |row| {
                row.table.allele_frequencies().controls.map(|v| v as f32)
            }),
            Self::MinCellCount => u32s(rows, |row| row.table.min_cell_count),
            Self::NGtMissing => u32s(rows, |row| row.table.n_gt_missing),
            Self::ForcedFirth => flags(rows, |row| row.forced_firth),
            Self::ForcedFirthAttempted => flags(rows, |row| row.forced_firth_attempted),
            Self::OddsRatio => f32_opts(rows, AssociationResult::odds_ratio),
            Self::Beta => f32_opts(rows, |row| match row.regression_type {
                RegressionType::FisherExact => row.beta,
                RegressionType::FirthRegression => row.firth_beta.or(row.beta),
                RegressionType::SPA
                | RegressionType::ScoreTest
                | RegressionType::LinearRegression => row.beta.or(row.score_beta),
                RegressionType::LogisticRegression | RegressionType::None => {
                    row.beta.or(row.firth_beta).or(row.score_beta)
                }
            }),
        }
    }
}

fn u32s(rows: &[AssociationResult], f: impl Fn(&AssociationResult) -> u32) -> ArrayRef {
    Arc::new(UInt32Array::from_iter_values(rows.iter().map(f)))
}

/// Nullable primitives go through a builder. `PrimitiveArray::from_iter` always
/// attaches a null buffer; builders attach one only after a null is appended,
/// which is what per-row builders do.
fn f64_opts(rows: &[AssociationResult], f: impl Fn(&AssociationResult) -> Option<f64>) -> ArrayRef {
    options::<Float64Type, _>(rows, f)
}

fn f32_opts(rows: &[AssociationResult], f: impl Fn(&AssociationResult) -> Option<f32>) -> ArrayRef {
    options::<Float32Type, _>(rows, f)
}

fn options<T, F>(rows: &[AssociationResult], f: F) -> ArrayRef
where
    T: ArrowPrimitiveType,
    F: Fn(&AssociationResult) -> Option<T::Native>,
{
    let mut builder = PrimitiveBuilder::<T>::with_capacity(rows.len());
    for row in rows {
        builder.append_option(f(row));
    }
    Arc::new(builder.finish())
}

fn flags(rows: &[AssociationResult], f: impl Fn(&AssociationResult) -> Option<bool>) -> ArrayRef {
    let mut builder = BooleanBuilder::with_capacity(rows.len());
    for row in rows {
        builder.append_option(f(row));
    }
    Arc::new(builder.finish())
}

fn allele_column(
    rows: &[AssociationResult],
    pick: fn(&AssociationResult) -> Option<&str>,
) -> ArrayRef {
    let mut builder = StringBuilder::with_capacity(rows.len(), rows.len() * 2);
    for row in rows {
        builder.append_option(pick(row));
    }
    Arc::new(builder.finish())
}

fn utf8<'a>(
    rows: &'a [AssociationResult],
    f: impl Fn(&'a AssociationResult) -> Option<&'a str>,
) -> ArrayRef {
    let all_present = rows.iter().all(|row| f(row).is_some());
    if all_present {
        let values: Vec<&str> = rows.iter().map(|row| f(row).unwrap()).collect();
        return Arc::new(StringArray::from(values));
    }
    let bytes: usize = rows.iter().map(|row| f(row).map_or(0, str::len)).sum();
    let mut builder = StringBuilder::with_capacity(rows.len(), bytes);
    for row in rows {
        builder.append_option(f(row));
    }
    Arc::new(builder.finish())
}

/// `variant_id` and `error_details` are owned `String`s. The value buffer is
/// sized from a header-only pass so the builder does not reallocate per row.
fn utf8_owned(
    rows: &[AssociationResult],
    f: impl Fn(&AssociationResult) -> Option<&str>,
) -> ArrayRef {
    let bytes: usize = rows.iter().map(|row| f(row).map_or(0, str::len)).sum();
    let mut builder = StringBuilder::with_capacity(rows.len(), bytes);
    for row in rows {
        builder.append_option(f(row));
    }
    Arc::new(builder.finish())
}

#[cfg(test)]
mod tests {
    use super::GwasColumn;
    use arrow::array::Array;

    #[test]
    fn all_follows_declaration_order() {
        assert_eq!(GwasColumn::ALL.len(), 41);
        for (i, column) in GwasColumn::ALL.iter().enumerate() {
            assert_eq!(
                *column as usize, i,
                "{column:?} is out of declaration order"
            );
        }
    }

    #[test]
    fn names_round_trip_through_from_name() {
        for column in GwasColumn::ALL {
            assert_eq!(GwasColumn::from_name(column.name()), Some(*column));
        }
    }

    #[test]
    fn chi_square_and_neg_log10_follow_fe_p_value_and_are_nullable_f64() {
        let all = GwasColumn::ALL;
        let fe = all
            .iter()
            .position(|column| *column == GwasColumn::FePValue)
            .expect("fe_p_value");
        assert_eq!(all[fe + 1], GwasColumn::ChiSquare);
        assert_eq!(all[fe + 2], GwasColumn::NegLog10PValue);
        for column in [GwasColumn::ChiSquare, GwasColumn::NegLog10PValue] {
            assert_eq!(column.data_type(), arrow::datatypes::DataType::Float64);
            assert!(column.nullable());
        }
    }

    #[test]
    fn from_name_rejects_an_unknown_name() {
        assert_eq!(GwasColumn::from_name("not_a_column"), None);
    }

    /// Values come from the row's own label, including a null for a row
    /// the identity pass could not label. The builder must not parse the id.
    #[test]
    fn allele_columns_build_values_and_nulls() {
        use crate::entities::{
            AssociationResult, BinaryContingencyTable, RegressionType, ResultStatus,
            VariantPhenotypePair,
        };
        use arrow::array::StringArray;
        use empiroar_core::variant_alleles::VariantAlleles;
        use std::sync::Arc;

        let alleles = Arc::new(VariantAlleles::new(Arc::from("A"), Arc::from("G")));
        let mut labeled = AssociationResult {
            variant_phenotype_pair: VariantPhenotypePair {
                variant_id: "rs1".to_string(),
                phenotype_id: Arc::from("height"),
            },
            sample_set_id: Arc::from("eur"),
            chromosome: Arc::from("chr1"),
            position: 9,
            p_value: 0.01,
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
            beta: Some(0.2),
            standard_error: None,
            chi_square: None,
            score_statistic: None,
            score_variance: None,
            regression_type: RegressionType::ScoreTest,
            table: BinaryContingencyTable {
                n_alt_cases: 1,
                n_alt_controls: 1,
                n_ref_cases: 1,
                n_ref_controls: 1,
                n: 4,
                n_cases: 2,
                n_controls: 2,
                n_alt_alleles: 2,
                n_ref_alleles: 2,
                min_cell_count: 1,
                n_gt_missing: 0,
            },
            forced_firth: None,
            forced_firth_attempted: None,
            genotype_recoded: Some(true),
            reoriented: true,
            fisher_route: None,
            alleles: Some(alleles),
        };
        let mut unlabeled = labeled.clone();
        unlabeled.alleles = None;
        unlabeled.variant_phenotype_pair.variant_id = "chr1:9:C:T".to_string();
        // Keep the labeled row's flip bits so a builder that ignored
        // finalization would report the reference instead of the alt.
        labeled.reoriented = true;

        let rows = [labeled, unlabeled];
        let effect = GwasColumn::EffectAllele.build(&rows);
        let other = GwasColumn::OtherAllele.build(&rows);
        let effect = effect.as_any().downcast_ref::<StringArray>().unwrap();
        let other = other.as_any().downcast_ref::<StringArray>().unwrap();

        assert_eq!(effect.value(0), "G");
        assert_eq!(other.value(0), "A");
        assert_eq!(effect.len(), 2);
        assert!(
            !effect.is_valid(1),
            "a CPRA id must not be parsed into alleles"
        );
        assert!(!other.is_valid(1));
    }

    #[test]
    fn names_are_unique() {
        let mut names: Vec<&str> = GwasColumn::ALL.iter().map(|c| c.name()).collect();
        let before = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), before);
    }

    fn frequency_row(table: crate::entities::BinaryContingencyTable) -> crate::AssociationResult {
        use crate::entities::{RegressionType, ResultStatus, VariantPhenotypePair};
        use std::sync::Arc;
        crate::AssociationResult {
            variant_phenotype_pair: VariantPhenotypePair {
                variant_id: "chr1:1:A:G".to_string(),
                phenotype_id: Arc::from("height"),
            },
            sample_set_id: Arc::from("eur"),
            chromosome: Arc::from("chr1"),
            position: 1,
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
            beta: None,
            standard_error: None,
            chi_square: None,
            score_statistic: None,
            score_variance: None,
            regression_type: RegressionType::ScoreTest,
            table,
            forced_firth: None,
            forced_firth_attempted: None,
            genotype_recoded: None,
            reoriented: false,
            fisher_route: None,
            alleles: None,
        }
    }

    fn frequency_table(
        cells: (u32, u32, u32, u32),
        n: u32,
        cases: u32,
        controls: u32,
        totals: (u32, u32),
    ) -> crate::entities::BinaryContingencyTable {
        crate::entities::BinaryContingencyTable {
            n_alt_cases: cells.0,
            n_alt_controls: cells.1,
            n_ref_cases: cells.2,
            n_ref_controls: cells.3,
            n,
            n_cases: cases,
            n_controls: controls,
            n_alt_alleles: totals.0,
            n_ref_alleles: totals.1,
            min_cell_count: 0,
            n_gt_missing: 0,
        }
    }

    /// BT, QT, an empty case arm, and a row with no observed alleles.
    #[test]
    fn allele_frequency_columns_match_hand_computed_rows() {
        use arrow::array::{Array, Float32Array};
        let rows = [
            frequency_row(frequency_table((3, 3, 3, 5), 7, 3, 4, (6, 8))),
            frequency_row(frequency_table((7, 11, 9, 13), 7, 0, 0, (6, 8))),
            frequency_row(frequency_table((0, 4, 0, 6), 5, 0, 5, (4, 6))),
            frequency_row(frequency_table((0, 0, 0, 0), 0, 0, 0, (0, 0))),
        ];
        let expected = [
            (Some(6.0_f32 / 14.0), Some(0.5), Some(3.0 / 8.0)),
            (Some(6.0 / 14.0), None, None),
            (Some(0.4), None, Some(0.4)),
            (None, None, None),
        ];
        for (column, arm) in [
            (GwasColumn::Aaf, 0),
            (GwasColumn::AafCases, 1),
            (GwasColumn::AafControls, 2),
        ] {
            let array = column.build(&rows);
            let values = array.as_any().downcast_ref::<Float32Array>().unwrap();
            for (i, row) in expected.iter().enumerate() {
                let want = [row.0, row.1, row.2][arm];
                if let Some(want) = want {
                    assert!(
                        !values.is_null(i),
                        "{} row {i} should be present",
                        column.name()
                    );
                    assert!(
                        (values.value(i) - want).abs() < 1e-6,
                        "{} row {i}: got {}, want {want}",
                        column.name(),
                        values.value(i)
                    );
                } else {
                    assert!(
                        values.is_null(i),
                        "{} row {i} should be null",
                        column.name()
                    );
                }
            }
        }
    }

    /// f32(k/N)*N recovers k for every boundary and a strided sweep at 8e6
    /// alleles (4e6 diploid samples). The first recovery failures are at 4e7.
    #[test]
    fn aaf_f32_recovers_allele_count_up_to_four_million_samples() {
        const N: u64 = 8_000_000;
        let mut ks = vec![0, 1, N / 2, N - 1, N];
        let mut k = 0u64;
        while k <= N {
            ks.push(k);
            k += 8_192;
        }
        for k in ks {
            // Same division as allele_frequency, on u64 so N can exceed u32::MAX.
            let frequency = (k as f64 / N as f64) as f32;
            let recovered = (f64::from(frequency) * N as f64).round() as u64;
            assert_eq!(recovered, k, "f32 lost allele count {k}/{N}");
        }
    }

    /// SPA rows come from the production writer, one of them reoriented to
    /// ALT, beside a score row that never reached SPA.
    #[test]
    fn odds_ratio_column_is_exp_beta_on_spa_rows_only() {
        use crate::entities::RegressionType;
        use arrow::array::Float32Array;

        let mut score = frequency_row(frequency_table((6, 2, 14, 18), 40, 20, 20, (8, 72)));
        let score_u = 2.5_f64;
        let information = 4.0_f64;
        score.score_statistic = Some(score_u);
        score.score_variance = Some(information);
        score.score_beta = Some((score_u / information) as f32);
        score.score_odds_ratio = Some((score_u / information).exp() as f32);
        score.contingency_odds_ratio = score.table.odds_ratio();
        score.beta = score.score_beta;
        score.standard_error = Some((1.0 / information.sqrt()) as f32);
        score.chi_square = Some(score_u * score_u / information);
        let spa_result = crate::spa::SpaResult::from_ln_p(0.02_f64.ln()).expect("valid p");
        let spa = crate::headline_effect::apply_spa_success(score.clone(), score_u, &spa_result);
        let mut reoriented = spa.clone();
        reoriented.genotype_recoded = Some(true);
        reoriented.finalize_with_fisher_fallback(
            crate::vectorized_batch_processor::FisherHeadline::default(),
        );
        assert_eq!(spa.regression_type, RegressionType::SPA);
        assert_eq!(reoriented.regression_type, RegressionType::SPA);
        assert!(reoriented.reoriented);

        let rows = [spa, reoriented, score];
        let odds_ratio = GwasColumn::OddsRatio.build(&rows);
        let odds_ratio = odds_ratio.as_any().downcast_ref::<Float32Array>().unwrap();
        let beta = GwasColumn::Beta.build(&rows);
        let beta = beta.as_any().downcast_ref::<Float32Array>().unwrap();
        let score_odds_ratio = GwasColumn::ScoreOddsRatio.build(&rows);
        let score_odds_ratio = score_odds_ratio
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();

        for i in 0..2 {
            let expected = f64::from(beta.value(i)).exp();
            let got = f64::from(odds_ratio.value(i));
            assert!(
                (got - expected).abs() <= 1e-6 * expected,
                "row {i}: odds_ratio {got} vs exp(beta) {expected}"
            );
            assert_ne!(odds_ratio.value(i), score_odds_ratio.value(i), "row {i}");
        }
        assert!(beta.value(1) == -beta.value(0));
        assert_eq!(odds_ratio.value(2), score_odds_ratio.value(2));
        assert_eq!(beta.value(2), rows[2].score_beta.unwrap());
    }

    /// A Fisher headline must not fall back to a leftover score beta. A
    /// bound skip keeps `score_beta` for audit and replaces headline `beta`.
    #[test]
    fn fisher_beta_column_does_not_fall_back_to_score_beta() {
        use crate::entities::RegressionType;
        use arrow::array::Float32Array;

        let mut row = frequency_row(frequency_table((1, 4, 19, 16), 40, 20, 20, (5, 35)));
        row.regression_type = RegressionType::FisherExact;
        row.score_beta = Some(0.37);
        row.score_odds_ratio = Some(0.37_f32.exp());
        row.contingency_odds_ratio = row.table.odds_ratio();
        row.beta = row.contingency_odds_ratio.map(|or| or.ln());
        row.standard_error = None;

        let rows = [row];
        let beta = GwasColumn::Beta.build(&rows);
        let beta = beta.as_any().downcast_ref::<Float32Array>().unwrap();
        let odds_ratio = GwasColumn::OddsRatio.build(&rows);
        let odds_ratio = odds_ratio.as_any().downcast_ref::<Float32Array>().unwrap();
        let standard_error = GwasColumn::StandardError.build(&rows);
        let standard_error = standard_error
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();

        assert_eq!(beta.value(0), rows[0].beta.unwrap());
        assert_ne!(beta.value(0), rows[0].score_beta.unwrap());
        assert_eq!(odds_ratio.value(0), rows[0].contingency_odds_ratio.unwrap());
        assert!(standard_error.is_null(0));
    }

    #[test]
    fn allele_frequency_columns_follow_n_ref_alleles() {
        let names: Vec<&str> = GwasColumn::ALL.iter().map(|column| column.name()).collect();
        let anchor = names
            .iter()
            .position(|name| *name == "n_ref_alleles")
            .expect("n_ref_alleles");
        assert_eq!(
            &names[anchor + 1..anchor + 4],
            ["aaf", "aaf_cases", "aaf_controls"]
        );
        for column in [
            GwasColumn::Aaf,
            GwasColumn::AafCases,
            GwasColumn::AafControls,
        ] {
            assert_eq!(column.data_type(), arrow::datatypes::DataType::Float32);
            assert!(column.nullable());
        }
    }
}
