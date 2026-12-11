//! Guard test: `empiroar-sumstats`'s GWAS column constants against the real schema.
//!
//! # Why this test is here and not in either crate
//!
//! `empiroar-sumstats` reads GWAS result parquet but cannot depend on
//! `empiroar-gwas`: that crate sits in the domain layer and carries BLAS/MKL,
//! while the ingestion crate has to stay reachable from below it. The
//! consequence is that the column names and types the reader projects are
//! declared in `empiroar_sumstats::columns` as well as in
//! `gwas_results_schema()`, and nothing in either crate can compare them.
//!
//! This facade is the lowest point in the dependency graph where both are
//! visible, so the comparison lives here. It is the same discipline as
//! `empiroar_results::verify_schema_alignment` and the Python-side
//! `test_schema_alignment.py`: a contract that spans a boundary gets a test at
//! the boundary, rather than a comment asking people to remember.
//!
//! # What it protects against
//!
//! Two distinct failures, both silent without this test:
//!
//! 1. A column is renamed or retyped on the writer side, and the reader's
//!    projection stops resolving — or worse, resolves to a different type and
//!    reads garbage.
//! 2. A projection drifts into a **partition** column. Those are stripped from
//!    the file body into the Hive path, so projecting one by name finds nothing.
//!    This is not hypothetical: `ld-clump`'s p-value source requires
//!    `sample_set_id`, `phenotype_id`, and `chrom` as in-file columns and logs
//!    per-file failures at `warn!`, so clumping a real GWAS tree yields zero
//!    units with no error surfaced.

#![cfg(feature = "gwas")]

use arrow::datatypes::Schema;
use empiroar_gwas::results_repo::{gwas_physical_schema, gwas_results_schema};
use empiroar_sumstats::columns::{gwas, ExpectedColumn};

/// Every projection the sumstats reader declares for GWAS output.
fn projections() -> Vec<(&'static str, &'static [ExpectedColumn])> {
    vec![
        ("LOAD_PROJECTION", gwas::LOAD_PROJECTION),
        ("SCAN_PROJECTION", gwas::SCAN_PROJECTION),
        ("ALLELE_PROJECTION", gwas::ALLELE_PROJECTION),
    ]
}

fn assert_matches_schema(schema: &Schema, projection_name: &str, column: &ExpectedColumn) {
    let field = schema.field_with_name(column.name).unwrap_or_else(|_| {
        panic!(
            "gwas::{projection_name} declares column '{}', which is absent from the GWAS \
             schema; available columns: {}",
            column.name,
            schema
                .fields()
                .iter()
                .map(|f| f.name().as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )
    });

    assert_eq!(
        field.data_type(),
        &column.data_type,
        "gwas::{projection_name} expects '{}' to be {:?}, but the GWAS schema declares {:?}",
        column.name,
        column.data_type,
        field.data_type()
    );

    assert_eq!(
        field.is_nullable(),
        column.nullable,
        "gwas::{projection_name} expects '{}' nullable = {}, but the GWAS schema declares {}",
        column.name,
        column.nullable,
        field.is_nullable()
    );
}

/// Every declared column exists in the logical schema with the expected type and
/// nullability.
#[test]
fn every_projected_column_matches_the_gwas_logical_schema() {
    let schema = gwas_results_schema();
    for (name, projection) in projections() {
        for column in projection {
            assert_matches_schema(&schema, name, column);
        }
    }
}

/// Every declared column also exists in the **physical** schema, i.e. it really
/// lands in the file rather than in the Hive path.
///
/// This is the assertion that would have caught the `ld-clump` defect.
#[test]
fn every_projected_column_is_present_in_the_file_body() {
    let physical = gwas_physical_schema();
    for (name, projection) in projections() {
        for column in projection {
            assert!(
                physical.field_with_name(column.name).is_ok(),
                "gwas::{name} projects '{}', but it is a Hive-path partition column and is \
                 not written into the file body; a reader must recover it from the path",
                column.name
            );
        }
    }
}

/// The columns MR weights instruments by are nullable in GWAS output, which is
/// why rows have to be admitted rather than assumed usable. If that ever changes
/// on the writer side, the reader's admission logic can be simplified — so pin it
/// from this side too.
#[test]
fn the_effect_and_standard_error_columns_are_nullable_in_the_gwas_schema() {
    let schema = gwas_results_schema();
    for name in [gwas::BETA, gwas::STANDARD_ERROR] {
        let field = schema.field_with_name(name).expect("column exists");
        assert!(
            field.is_nullable(),
            "{name} is not nullable; the sumstats reader's row admission can be \
             simplified, and empiroar_sumstats::columns must be updated to match"
        );
    }
}

/// The three partition columns are exactly the ones absent from the file body.
/// Pinning the count catches a fourth partition column being added without the
/// readers learning to recover it from the path.
#[test]
fn exactly_the_declared_partition_columns_are_absent_from_the_file_body() {
    let logical = gwas_results_schema();
    let physical = gwas_physical_schema();

    let missing: Vec<&str> = logical
        .fields()
        .iter()
        .filter(|f| physical.field_with_name(f.name()).is_err())
        .map(|f| f.name().as_str())
        .collect();

    assert_eq!(
        missing,
        vec![
            empiroar_storage::partition_columns::PHENOTYPE_ID,
            empiroar_storage::partition_columns::SAMPLE_SET_ID,
            empiroar_storage::partition_columns::CHROM,
        ],
        "the set of Hive-path columns changed; every summary-statistic reader must \
         recover the new set from the path rather than projecting it"
    );
}
