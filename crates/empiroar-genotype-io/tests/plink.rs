//! PLINK utilities and export integration tests (single binary).

#[path = "plink/plink_utils_test.rs"]
mod plink_utils_test;

#[path = "plink/plink_export_integration_test.rs"]
mod plink_export_integration_test;

#[path = "plink/plink_error_paths_test.rs"]
mod plink_error_paths_test;

#[path = "plink/plink_allele_count_oracle.rs"]
mod plink_allele_count_oracle;
