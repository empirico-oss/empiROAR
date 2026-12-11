/// Backend-aware BLAS thread policy: the checked owner that applies and
/// verifies the resolved `blas.threads` policy on the actually linked
/// backend before a run's work starts. The resolver keeps
/// the policy; this module owns its application, verification, and the
/// applied-policy record.
pub mod blas;

pub mod cli;

#[cfg(feature = "otel")]
pub use empiroar_runtime::telemetry;
pub use empiroar_runtime::Citation;
pub use empiroar_runtime::{logging, run_log};

/// The VCF export entry points, reached through `empiroar-convert`'s re-export of
/// `empiroar-vcf` so an embedder needs one dependency rather than two. `vcf_export`
/// is the module alias the retired `export-vcf` subcommand's callers used.
#[cfg(feature = "convert")]
pub use empiroar_convert::vcf::export::{run_export, VcfExportConfig, VcfExporter};
#[cfg(feature = "convert")]
pub use empiroar_convert::{
    self as convert, bgen, convert_input_staging, optimize_layout, pgen, vcf,
    vcf::export as vcf_export,
};
/// Prototype analyses, off unless a consumer opts in. The prototypes are reached
/// as `empiroar::experimental::<analysis>`; nothing behind this boundary is
/// re-exported at the root, so the path a caller writes states the status. See
/// `empiroar_experimental`'s crate docs for the stability contract.
#[cfg(feature = "_experimental-boundary")]
pub use empiroar_experimental as experimental;
#[cfg(feature = "pca")]
pub use empiroar_genetic_utils as pca;
#[cfg(feature = "gwas")]
pub use empiroar_gwas::{self as gwas, results_repo};
#[cfg(feature = "ld")]
pub use empiroar_ld as ld;
#[cfg(feature = "pheno-analysis")]
pub use empiroar_pheno_analysis as pheno_analysis;
pub use empiroar_runtime::run_metadata::RunId;
#[cfg(any(feature = "variant-qc", feature = "variant-filter"))]
pub use empiroar_variant_ops::{convert_filters, variant_filter, variant_qc, variant_qc_timing};
#[cfg(feature = "wgr")]
pub use empiroar_wgr as wgr;

// pyo3 adapter surface (narrow re-exports)
pub use empiroar_genotype_io::genotype_parquet_write;

pub use empiroar_core::{BimRefAllele, ReferenceUnalignedVariants};

pub use empiroar_storage as storage;
