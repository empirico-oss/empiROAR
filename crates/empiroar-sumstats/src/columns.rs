//! Column contracts for the empiroar result tables this crate reads.
//!
//! # Why these names live here as well as in `empiroar-gwas`
//!
//! This crate cannot depend on `empiroar-gwas` (see the crate-level docs), so
//! the column names and types it projects are declared here and pinned against
//! the writer's schema by a guard test in the `empiroar` facade — the lowest
//! point in the graph where both crates are visible.
//!
//! # The invariant that guard test exists to protect
//!
//! Every projected column must be in the **physical** schema, i.e. the columns
//! that actually land in the file. GWAS output strips `sample_set_id`,
//! `phenotype_id`, and `chrom` into the Hive path, so a reader that projects
//! them by name finds nothing. Readers here recover those three from the path
//! instead, and the guard test asserts the projection never drifts into them.
//!
//! [`gwas::LOAD_PROJECTION`] is every column a load requires. [`gwas::ALLELE_PROJECTION`]
//! is projected when a file has it and never required: an older file, or a
//! subset that dropped the allele columns, falls back to parsing ALT from a
//! CPRA id rather than failing the read.

use arrow::datatypes::DataType;

use crate::error::SumstatError;

/// Resolve `wanted` against a file's columns, reporting every miss at once.
///
/// `index_of` is the caller's lookup: an Arrow schema for a projected read, a
/// parquet leaf scan for a footer-indexed read. The returned indices follow
/// `wanted`, so a caller that projects by those indices keeps its own order.
pub fn resolve_columns<'a>(
    path: &str,
    wanted: impl IntoIterator<Item = &'a str>,
    index_of: impl Fn(&str) -> Option<usize>,
) -> Result<Vec<usize>, SumstatError> {
    let mut indices = Vec::new();
    let mut missing = Vec::new();
    for name in wanted {
        match index_of(name) {
            Some(index) => indices.push(index),
            None => missing.push(name.to_string()),
        }
    }
    if !missing.is_empty() {
        return Err(SumstatError::MissingColumns {
            path: path.to_string(),
            missing,
        });
    }
    Ok(indices)
}

/// One column a reader projects, with the type and nullability it expects.
///
/// Nullability is part of the contract, not incidental: `beta` and
/// `standard_error` are nullable in GWAS output, which is exactly why rows must
/// be admitted rather than assumed usable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedColumn {
    pub name: &'static str,
    pub data_type: DataType,
    pub nullable: bool,
}

impl ExpectedColumn {
    const fn new(name: &'static str, data_type: DataType, nullable: bool) -> Self {
        ExpectedColumn {
            name,
            data_type,
            nullable,
        }
    }
}

/// Columns of the GWAS association result table (`gwas_results_schema`).
pub mod gwas {
    use super::ExpectedColumn;
    use arrow::datatypes::DataType;

    pub const GENETIC_ENTITY_ID: &str = "genetic_entity_id";
    pub const POSITION: &str = "position";
    pub const P_VALUE: &str = "p_value";
    pub const BETA: &str = "beta";
    pub const STANDARD_ERROR: &str = "standard_error";
    pub const REGRESSION_TYPE: &str = "regression_type";
    pub const N_SAMPLES: &str = "n_samples";
    pub const N_CASES: &str = "n_cases";
    pub const N_CONTROLS: &str = "n_controls";
    pub const N_ALT_ALLELES: &str = "n_alt_alleles";
    pub const N_REF_ALLELES: &str = "n_ref_alleles";
    pub const N_ALT_CASES: &str = "n_alt_cases";
    pub const N_ALT_CONTROLS: &str = "n_alt_controls";
    pub const N_REF_CASES: &str = "n_ref_cases";
    pub const N_REF_CONTROLS: &str = "n_ref_controls";
    pub const MIN_CELL_COUNT: &str = "min_cell_count";
    pub const EFFECT_ALLELE: &str = "effect_allele";
    pub const OTHER_ALLELE: &str = "other_allele";

    /// The full projection for [`crate::SumstatSource::load`].
    ///
    /// Sixteen of the table's columns, and every one of them required. The four
    /// contingency cells and `min_cell_count` are here so a Fisher's-exact row —
    /// which has a null `standard_error` by construction — can still yield an
    /// inverse-variance weight via the log-odds-ratio SE from the 2x2 cells. `n_alt_alleles` /
    /// `n_ref_alleles` are here because effect-allele frequency is derived from
    /// the exact counts, not read from the `aaf` column, and palindromic
    /// variants cannot be resolved without them.
    ///
    /// Allele columns are **not** in this list. They are optional
    /// ([`ALLELE_PROJECTION`]): present on a current build, absent from an older
    /// file or a subset that dropped them. Putting them here would make that
    /// absence a missing-column error, and it would break the positional fixtures
    /// that walk this slice and assume every entry is required.
    pub const LOAD_PROJECTION: &[ExpectedColumn] = &[
        ExpectedColumn::new(GENETIC_ENTITY_ID, DataType::Utf8, false),
        ExpectedColumn::new(POSITION, DataType::UInt32, false),
        ExpectedColumn::new(P_VALUE, DataType::Float64, true),
        ExpectedColumn::new(BETA, DataType::Float32, true),
        ExpectedColumn::new(STANDARD_ERROR, DataType::Float32, true),
        ExpectedColumn::new(REGRESSION_TYPE, DataType::Utf8, false),
        ExpectedColumn::new(N_SAMPLES, DataType::UInt32, false),
        ExpectedColumn::new(N_CASES, DataType::UInt32, false),
        ExpectedColumn::new(N_CONTROLS, DataType::UInt32, false),
        ExpectedColumn::new(N_ALT_ALLELES, DataType::UInt32, false),
        ExpectedColumn::new(N_REF_ALLELES, DataType::UInt32, false),
        ExpectedColumn::new(N_ALT_CASES, DataType::UInt32, false),
        ExpectedColumn::new(N_ALT_CONTROLS, DataType::UInt32, false),
        ExpectedColumn::new(N_REF_CASES, DataType::UInt32, false),
        ExpectedColumn::new(N_REF_CONTROLS, DataType::UInt32, false),
        ExpectedColumn::new(MIN_CELL_COUNT, DataType::UInt32, false),
    ];

    /// Allele columns, projected when a file has both and never required.
    ///
    /// Kept out of [`LOAD_PROJECTION`] so a file without them falls back to the
    /// CPRA id parse. Nullable because a row whose genotype shard had no alleles
    /// writes nulls, and that row still falls back.
    pub const ALLELE_PROJECTION: &[ExpectedColumn] = &[
        ExpectedColumn::new(EFFECT_ALLELE, DataType::Utf8, true),
        ExpectedColumn::new(OTHER_ALLELE, DataType::Utf8, true),
    ];

    /// The three-column projection for [`crate::SumstatSource::scan`].
    pub const SCAN_PROJECTION: &[ExpectedColumn] = &[
        ExpectedColumn::new(GENETIC_ENTITY_ID, DataType::Utf8, false),
        ExpectedColumn::new(POSITION, DataType::UInt32, false),
        ExpectedColumn::new(P_VALUE, DataType::Float64, true),
    ];
}

/// Columns of the meta-analysis result table (`meta_results_schema`).
///
/// Meta output is a valid MR input — pooling cohorts before estimating is the
/// `metaMR` strategy — but its columns are `meta_`-prefixed and its totals are
/// `_total`-suffixed, so it needs its own projection rather than an alias of
/// [`gwas`].
pub mod meta {
    use super::ExpectedColumn;
    use arrow::datatypes::DataType;

    pub const GENETIC_ENTITY_ID: &str = "genetic_entity_id";
    pub const POSITION: &str = "position";
    pub const META_BETA: &str = "meta_beta";
    pub const META_SE: &str = "meta_se";
    pub const META_P_VALUE: &str = "meta_p_value";
    pub const REGRESSION_TYPES: &str = "regression_types";
    pub const CONSISTENT_TEST_TYPE: &str = "consistent_test_type";
    pub const N_SAMPLES_TOTAL: &str = "n_samples_total";
    pub const N_CASES_TOTAL: &str = "n_cases_total";
    pub const N_CONTROLS_TOTAL: &str = "n_controls_total";
    pub const N_ALT_ALLELES_TOTAL: &str = "n_alt_alleles_total";
    pub const N_REF_ALLELES_TOTAL: &str = "n_ref_alleles_total";

    /// The full projection for [`crate::SumstatSource::load`].
    ///
    /// `consistent_test_type` is projected because a pooled row assembled from
    /// mixed test types has no single effect scale, and MR must know that rather
    /// than assume one.
    pub const LOAD_PROJECTION: &[ExpectedColumn] = &[
        ExpectedColumn::new(GENETIC_ENTITY_ID, DataType::Utf8, false),
        ExpectedColumn::new(POSITION, DataType::UInt32, false),
        ExpectedColumn::new(META_BETA, DataType::Float32, false),
        ExpectedColumn::new(META_SE, DataType::Float32, false),
        ExpectedColumn::new(META_P_VALUE, DataType::Float64, false),
        ExpectedColumn::new(REGRESSION_TYPES, DataType::Utf8, false),
        ExpectedColumn::new(CONSISTENT_TEST_TYPE, DataType::Boolean, false),
        ExpectedColumn::new(N_SAMPLES_TOTAL, DataType::UInt32, false),
        ExpectedColumn::new(N_CASES_TOTAL, DataType::UInt32, false),
        ExpectedColumn::new(N_CONTROLS_TOTAL, DataType::UInt32, false),
        ExpectedColumn::new(N_ALT_ALLELES_TOTAL, DataType::UInt32, false),
        ExpectedColumn::new(N_REF_ALLELES_TOTAL, DataType::UInt32, false),
    ];

    /// The three-column projection for [`crate::SumstatSource::scan`].
    pub const SCAN_PROJECTION: &[ExpectedColumn] = &[
        ExpectedColumn::new(GENETIC_ENTITY_ID, DataType::Utf8, false),
        ExpectedColumn::new(POSITION, DataType::UInt32, false),
        ExpectedColumn::new(META_P_VALUE, DataType::Float64, false),
    ];
}

/// Partition columns readers must recover from the Hive path rather than
/// project, because the writer strips them from the file body.
///
/// Re-exported from `empiroar-storage` so a reader spells them the same way the
/// writer and the storage scanner do.
pub mod path_only {
    pub use empiroar_storage::partition_columns::{CHROM, PHENOTYPE_ID, SAMPLE_SET_ID};
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::SumstatError;

    /// The scan projection must be a strict subset of the load projection, so a
    /// source cannot need a column for discovery that it lacks for loading.
    #[test]
    fn scan_projections_are_subsets_of_load_projections() {
        for (scan, load) in [
            (gwas::SCAN_PROJECTION, gwas::LOAD_PROJECTION),
            (meta::SCAN_PROJECTION, meta::LOAD_PROJECTION),
        ] {
            for column in scan {
                assert!(
                    load.contains(column),
                    "{} is in a scan projection but not the matching load projection",
                    column.name
                );
            }
        }
    }

    /// Projecting a partition column by name finds nothing, because the writer
    /// puts it in the path instead. This is the defect class that makes
    /// `ld-clump --gwas-results` silently return zero units.
    #[test]
    fn no_projection_asks_for_a_path_only_column() {
        let path_only = [
            path_only::SAMPLE_SET_ID,
            path_only::PHENOTYPE_ID,
            path_only::CHROM,
        ];
        for projection in [
            gwas::LOAD_PROJECTION,
            gwas::SCAN_PROJECTION,
            gwas::ALLELE_PROJECTION,
            meta::LOAD_PROJECTION,
            meta::SCAN_PROJECTION,
        ] {
            for column in projection {
                assert!(
                    !path_only.contains(&column.name),
                    "{} lives in the Hive path, not the file body",
                    column.name
                );
            }
        }
    }

    /// Alleles are projected when a file has them and never required, so they
    /// stay out of [`gwas::LOAD_PROJECTION`]. Folding them in would make an older
    /// file, or a subset that dropped them, a missing-column error instead of a
    /// CPRA fallback.
    #[test]
    fn allele_projection_is_disjoint_from_load_projection() {
        let load: Vec<&str> = gwas::LOAD_PROJECTION.iter().map(|c| c.name).collect();
        for column in gwas::ALLELE_PROJECTION {
            assert!(
                !load.contains(&column.name),
                "{} belongs in ALLELE_PROJECTION, not LOAD_PROJECTION",
                column.name
            );
            assert!(column.nullable, "{} is optional", column.name);
            assert_eq!(column.data_type, DataType::Utf8, "{}", column.name);
        }
        assert_eq!(gwas::ALLELE_PROJECTION.len(), 2);
    }

    #[test]
    fn projections_have_no_duplicate_columns() {
        for projection in [
            gwas::LOAD_PROJECTION,
            gwas::SCAN_PROJECTION,
            gwas::ALLELE_PROJECTION,
            meta::LOAD_PROJECTION,
            meta::SCAN_PROJECTION,
        ] {
            let mut names: Vec<&str> = projection.iter().map(|c| c.name).collect();
            let total = names.len();
            names.sort_unstable();
            names.dedup();
            assert_eq!(names.len(), total, "duplicate column in projection");
        }
    }

    /// The two columns MR weights instruments by are nullable in GWAS output.
    /// If that ever changes the admission logic can be simplified, so pin it.
    #[test]
    fn resolve_columns_names_every_miss() {
        let err = super::resolve_columns("a/b.parquet", ["p_value", "beta", "position"], |name| {
            (name == "position").then_some(0)
        })
        .expect_err("two of three columns are absent");
        match err {
            SumstatError::MissingColumns {
                ref path,
                ref missing,
            } => {
                assert_eq!(path, "a/b.parquet");
                assert_eq!(missing, &vec!["p_value".to_string(), "beta".to_string()]);
            }
            other => panic!("expected MissingColumns, got {other:?}"),
        }
        let rendered = format!("{err}");
        assert!(rendered.contains("--output-schema"), "{rendered}");
    }

    #[test]
    fn gwas_effect_and_standard_error_are_nullable() {
        for name in [gwas::BETA, gwas::STANDARD_ERROR] {
            let column = gwas::LOAD_PROJECTION
                .iter()
                .find(|c| c.name == name)
                .expect("column in projection");
            assert!(column.nullable, "{name} is expected to be nullable");
            assert_eq!(column.data_type, DataType::Float32, "{name}");
        }
    }
}
