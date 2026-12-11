//! CLI command implementations: config builders from clap args.
//!
//! Domain orchestration lives in empiroar-gwas, empiroar-wgr, empiroar-convert, and
//! empiroar-variant-ops. This module maps CLI args to domain configs.

#[cfg(feature = "burden")]
mod burden;
#[cfg(feature = "convert")]
mod convert;
#[cfg(feature = "finemap")]
pub(crate) mod experimental_finemap_susiex;
#[cfg(feature = "gwas-filter")]
pub(crate) mod experimental_gwas_filter;
#[cfg(feature = "hail-filter")]
pub(crate) mod experimental_hail_filter;
#[cfg(feature = "causal-inference")]
mod experimental_mr;
#[cfg(feature = "multicombo")]
pub(crate) mod experimental_multicombo;
#[cfg(feature = "pca")]
mod grm;
#[cfg(feature = "gwas")]
mod gwas;
#[cfg(feature = "pca")]
mod king;
#[cfg(feature = "ld")]
mod ld;
#[cfg(feature = "gwas")]
mod meta;
#[cfg(feature = "pca")]
mod pca;
#[cfg(feature = "pheno-analysis")]
mod pheno_assoc;
#[cfg(feature = "pca")]
mod project;
#[cfg(feature = "sample")]
mod sample;
#[cfg(feature = "sample-qc")]
mod sample_qc;
#[cfg(feature = "variant-filter")]
mod variant_filter;
#[cfg(feature = "variant-qc")]
mod variant_qc;
#[cfg(feature = "wgr")]
mod wgr;

#[cfg(test)]
mod report_alignment;

#[cfg(feature = "burden")]
pub use burden::burden_config_from_args;
#[cfg(feature = "convert")]
pub use convert::{
    convert_config_from_args, execute_plink_conversion, execute_roar_conversion,
    execute_roar_to_plink_export, execute_roar_to_tsv_export, execute_roar_to_vcf_export,
    execute_vcf_conversion,
};
#[cfg(feature = "pca")]
pub(crate) use grm::grm_config_from_args;
#[cfg(feature = "gwas")]
pub(crate) use gwas::{
    gwas_conditional_config_from_args, gwas_conditional_loci_config_from_args,
    gwas_config_from_args, load_variant_covariate_dosages, refuse_width_with_budget,
    variant_covariate_ids, variant_list_source,
};
#[cfg(feature = "pca")]
pub(crate) use king::king_config_from_args;
#[cfg(feature = "gwas")]
pub(crate) use meta::{meta_config_from_args, MetaReplayConfig};
#[cfg(feature = "pca")]
pub(crate) use pca::pca_config_from_args;
#[cfg(feature = "pca")]
pub(crate) use project::projection_config_from_args;
#[cfg(feature = "sample")]
pub(crate) use sample::sample_config_from_args;
#[cfg(feature = "sample-qc")]
pub(crate) use sample_qc::sample_qc_config_from_args;
#[cfg(feature = "variant-filter")]
pub(crate) use variant_filter::variant_filter_config_from_args;
#[cfg(feature = "variant-qc")]
pub(crate) use variant_qc::variant_qc_config_from_args;
#[cfg(feature = "wgr")]
pub(crate) use wgr::wgr_config_from_args;

#[cfg(all(test, feature = "gwas", feature = "convert"))]
#[path = "../commands_tests.rs"]
mod tests;

#[cfg(all(
    test,
    feature = "wgr",
    feature = "ld",
    feature = "pca",
    feature = "variant-qc",
    feature = "sample-qc",
    feature = "variant-filter"
))]
#[path = "../cli_config_tests.rs"]
mod cli_config_tests;

// Every command mapping consumes the resolved `runtime.threads`
// budget (value and settings source) instead of a per-command `num_cpus`
// default, so domain parallelism cannot disagree with the pool sized from the
// same budget. These tests resolve env/YAML/explicit snapshots through the
// shared entry-point resolver and pin each mapping to the resolved budget.
#[cfg(all(
    test,
    feature = "gwas",
    feature = "wgr",
    feature = "convert",
    feature = "variant-qc",
    feature = "variant-filter",
    feature = "ld",
    feature = "pca",
    feature = "pheno-analysis"
))]
#[path = "../thread_budget_mapping_tests.rs"]
mod thread_budget_mapping_tests;

// What remains in the storage-mapping module is the LD handlers'
// consumption contract: unconfigured remote sites are refused by the named
// missing-setup diagnosis before store construction, and under a policy
// the module's own composition root accepts, they proceed to the named
// empty-bucket store error — the storage twin of the thread-mapping pins
// above.
#[cfg(all(test, feature = "convert", feature = "variant-filter", feature = "pca"))]
#[path = "no_sidecar_parameter_report.rs"]
mod no_sidecar_parameter_report;
#[cfg(all(
    test,
    feature = "gwas",
    feature = "wgr",
    feature = "convert",
    feature = "variant-qc",
    feature = "variant-filter",
    feature = "pca"
))]
#[path = "../storage_budget_mapping_tests.rs"]
mod storage_budget_mapping_tests;

#[cfg(feature = "causal-inference")]
pub(crate) use experimental_mr::{execute_experimental_mr, mr_configs_from_args, mr_input_paths};
#[cfg(feature = "ld")]
pub(crate) use ld::{
    execute_ld_prune, execute_ld_report, ld_parameter_report, ld_prune_config_from_args,
    ld_prune_parameter_report,
};
#[cfg(feature = "pheno-analysis")]
pub(crate) use pheno_assoc::{execute_pheno_assoc, pheno_assoc_config_from_args};
