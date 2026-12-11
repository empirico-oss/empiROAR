//! Phenotype-phenotype analyses (family crate).
//!
//! Hosts the family of phenotype analyses. The first analysis is `pheno_assoc`
//! (protein/phenotype association: covariate-adjusted regression plus
//! correlation). Shared, analysis-agnostic machinery lives in `pheno_common`
//! (loading, normalization, sample intersection, error taxonomy, result
//! writing) and `correlation` (the correlation primitive), so future
//! analyses (e.g. a standalone pheno-correlation subcommand) reuse them.

mod correlation;
mod pheno_assoc;
mod pheno_common;

pub use pheno_assoc::metadata::{PhenoAssocAnalysisMetadata, PHENO_ASSOC_RUN};
pub use pheno_assoc::parameter_report::{
    parameter_report, PhenoAssocInvocation, DOCUMENTED_NON_CLAP as PHENO_ASSOC_DOCUMENTED_NON_CLAP,
    REPORT_ALLOWLIST as PHENO_ASSOC_REPORT_ALLOWLIST,
};
pub use pheno_assoc::{
    pheno_assoc_physical_schema, pheno_assoc_results_schema, run_pheno_assoc,
    run_pheno_assoc_with_occurrences, PhenoAssocConfig, PhenoAssocResult, PhenoAssocSummary,
};
