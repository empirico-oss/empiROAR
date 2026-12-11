//! Convert pipeline tests that exercise the CLI driver (facade-only).

#[path = "convert_cli/convert_default_behavior_test.rs"]
mod convert_default_behavior_test;

#[path = "convert_cli/convert_plink_optimize_layout_test.rs"]
mod convert_plink_optimize_layout_test;

#[path = "convert_cli/optimize_layout_test.rs"]
mod optimize_layout_test;
