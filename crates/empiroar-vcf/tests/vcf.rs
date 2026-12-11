//! `empiroar-vcf` integration tests.

#[path = "vcf/cursor_test.rs"]
mod cursor_test;

#[path = "vcf/index_test.rs"]
mod index_test;

#[path = "vcf/plan_test.rs"]
mod plan_test;

#[path = "vcf/reference_check_test.rs"]
mod reference_check_test;

#[path = "vcf/semantics_test.rs"]
mod semantics_test;

#[path = "vcf/source_test.rs"]
mod source_test;

#[path = "vcf/write_test.rs"]
mod write_test;
