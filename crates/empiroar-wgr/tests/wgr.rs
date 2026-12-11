//! WGR test module declarations
//!
//! This module organizes all tests related to WGR Step 1 LOCO generation,
//! including synthetic data generation, unit tests, and integration tests.

#[path = "wgr/wgr_test.rs"]
mod wgr_test;

#[path = "wgr/preprocessing_test.rs"]
mod preprocessing_test;

#[path = "wgr/synthetic_data.rs"]
mod synthetic_data;

#[path = "wgr/order_preservation_test.rs"]
mod order_preservation_test;

#[path = "wgr/missing_value_test.rs"]
mod missing_value_test;

#[path = "wgr/partitioned_export_test.rs"]
mod partitioned_export_test;

#[path = "wgr/wgr_write_mode_test.rs"]
mod wgr_write_mode_test;

#[path = "wgr/multi_phenotype_test.rs"]
mod multi_phenotype_test;

#[path = "wgr/eigendecomposition_solver_test.rs"]
mod eigendecomposition_solver_test;

#[path = "wgr/fold_assignments_integration_test.rs"]
mod fold_assignments_integration_test;

#[path = "wgr/regenie_cli_covariates_test.rs"]
mod regenie_cli_covariates_test;

#[path = "wgr/swapped_orientation_test.rs"]
mod swapped_orientation_test;

#[path = "wgr/minor_encoding_test.rs"]
mod minor_encoding_test;

#[path = "wgr/gene_burden_entity_test.rs"]
mod gene_burden_entity_test;

#[path = "wgr/multi_cohort_equality_test.rs"]
mod multi_cohort_equality_test;

#[path = "wgr/missing_covariates_test.rs"]
mod missing_covariates_test;

#[path = "wgr/run_lifecycle_test.rs"]
mod run_lifecycle_test;

#[path = "wgr/case_count_gate_test.rs"]
mod case_count_gate_test;

#[path = "wgr/phenotype_batch_equality_test.rs"]
mod phenotype_batch_equality_test;

#[path = "wgr/level0_cache_universe_test.rs"]
mod level0_cache_universe_test;

#[path = "wgr/level0_cache_fingerprint_test.rs"]
mod level0_cache_fingerprint_test;

// Re-export commonly used test utilities
pub use synthetic_data::*;

#[path = "wgr/degenerate_null_model_test.rs"]
mod degenerate_null_model_test;

#[path = "wgr/loco_oracle.rs"]
mod loco_oracle;

#[path = "wgr/missingness_loco_oracle.rs"]
mod missingness_loco_oracle;

#[path = "wgr/scoped_decode_wgr.rs"]
mod scoped_decode_wgr;

#[path = "wgr/target_chromosomes_test.rs"]
mod target_chromosomes_test;
