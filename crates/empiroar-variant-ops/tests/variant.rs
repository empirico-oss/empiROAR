//! Consolidated variant-related integration tests (single binary).

#[path = "variant/convert_filters_boundary_test.rs"]
mod convert_filters_boundary_test;

#[path = "variant/filter_test.rs"]
mod filter_test;

#[path = "variant/sample_qc_test.rs"]
mod sample_qc_test;

#[path = "variant/filtering_test.rs"]
mod filtering_test;

#[path = "variant/decode_counters.rs"]
mod decode_counters;

#[path = "variant/qc_integration.rs"]
mod qc_integration;
#[path = "variant/scoped_decode_qc.rs"]
mod scoped_decode_qc;

#[path = "variant/scoped_decode_filter.rs"]
mod scoped_decode_filter;

#[path = "variant/cli_policy_test.rs"]
mod cli_policy_test;

#[path = "variant/qc_boundary_test.rs"]
mod qc_boundary_test;

#[path = "variant/run_entry_test.rs"]
mod run_entry_test;

#[path = "variant/qc_pushdown.rs"]
mod qc_pushdown;

#[path = "variant/qc_test.rs"]
mod qc_test;

#[path = "variant/utils_test.rs"]
mod utils_test;

#[path = "variant/cell_count_accuracy_test.rs"]
mod cell_count_accuracy_test;

#[path = "variant/vcf_export_integration_test.rs"]
mod vcf_export_integration_test;
