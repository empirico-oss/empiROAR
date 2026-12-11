//! Summary-statistic ingestion: one canonical row model, one source trait.
//!
//! Three readers of GWAS result parquet already exist in this workspace — the
//! meta-analysis replay source, the stepwise-conditional locus discovery scan,
//! and `ld-clump`'s p-value source — each with its own projection list and its
//! own partition-path handling. This crate is the shared seam they converge on,
//! and the ingestion layer every causal-inference method reads through.
//!
//! # Layering
//!
//! This crate sits *below* the domain crates: it depends only on
//! `empiroar-core` and `empiroar-storage`, and deliberately **not** on
//! `empiroar-gwas` (which carries BLAS/MKL). The consequence is that the GWAS
//! result column names live here as well as there. [`columns`] declares them
//! with their expected Arrow types, and a guard test in the `empiroar` facade —
//! the lowest point where both crates are visible — pins them against
//! `gwas_results_schema()`. Same discipline as
//! `empiroar_results::verify_schema_alignment`: a cross-boundary contract gets
//! a test at the boundary rather than a comment asking people to be careful.
//!
//! # What a source owes its caller
//!
//! [`SumstatSource`] has two read paths because instrument discovery and
//! instrument loading have opposite shapes. Discovery is genome-wide but needs
//! three columns ([`SumstatSource::scan`]); loading is a few hundred variants
//! but needs every column ([`SumstatSource::load`]). Collapsing them into one
//! method would force a genome-wide scan to materialize effect sizes it is
//! about to discard.
//!
//! Rows a source hands back are already canonical: `f64`, explicit effect and
//! other allele, and a positive-finite standard error. Widening, allele
//! extraction, and admission are the reader's job precisely so that no
//! estimator has to re-litigate them.

mod alleles;
pub mod columns;
mod error;
mod mapped_source;
mod parquet_source;
mod row;
mod source;

pub use alleles::{Allele, AllelePair};
pub use error::SumstatError;
pub use mapped_source::{
    MappedColumns, MappedParquetSumstatSource, MappedUnit, PartitionKey, PartitionSelector,
};
pub use parquet_source::GwasParquetSumstatSource;
pub use row::{EffectOrientation, EffectScale, SumstatRow, TestType, VariantPValue};
pub use source::{SumstatSource, VariantFilter};
