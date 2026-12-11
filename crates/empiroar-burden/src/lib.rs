//! Gene burden aggregation subcommand.
//!
//! Thin domain crate over `empiroar-genotype-io`'s `agg_burdens`: resolves a
//! [`BurdenConfig`] into the streaming aggregation + partitioned roar output.

mod parameter_report;
mod run;

pub use parameter_report::{parameter_report, BurdenInvocation, BURDEN_REPORT_ALLOWLIST};
pub use run::{run_burden, BurdenConfig};
