//! Resolved-parameter report for `burden`.
//!
//! Burden writes no sidecar. Provenance is the occurrence set captured at the
//! CLI or Python boundary. A value that equals a documented default is still
//! explicit when that name is in the set. An empty set records every entry as
//! default.
//!
//! Report names are the clap field ids. `run_id` is an annotation and is
//! absent. `num_threads` is included even though the aggregator ignores the
//! thread count: the extractor excludes `threads`, so the boundary sets
//! [`BurdenInvocation::threads_explicit`] beside the set. When the flag was
//! absent the recorded value is null.

use std::collections::BTreeSet;

use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterReportError, ParameterSource,
};
use serde_json::{json, Value};

use crate::run::BurdenConfig;

/// Clap field ids that are not independent report entries.
///
/// `run_id` is an annotation. `threads` is recorded as `num_threads`.
pub const BURDEN_REPORT_ALLOWLIST: &[&str] = &["run_id", "threads"];

/// A resolved burden config plus the boundary occurrence set.
///
/// `num_threads` is the value the operator passed. The engine does not consume
/// it. `None` means the flag was absent.
#[derive(Debug, Clone)]
pub struct BurdenInvocation {
    pub config: BurdenConfig,
    pub num_threads: Option<usize>,
    /// Canonical field names the operator passed. Not compared to defaults.
    pub explicit: BTreeSet<String>,
    pub source: ParameterSource,
    /// `--threads` / the Python `threads` keyword. The extractor excludes it.
    pub threads_explicit: bool,
}

impl BurdenInvocation {
    /// Rust-constructed config: every report entry is default.
    pub fn from_config(config: BurdenConfig) -> Self {
        Self {
            config,
            num_threads: None,
            explicit: BTreeSet::new(),
            source: ParameterSource::Cli,
            threads_explicit: false,
        }
    }

    pub fn parameter_report(&self) -> Result<ParameterReport, ParameterReportError> {
        parameter_report(self)
    }
}

/// Build the report. Membership in `explicit` decides origin.
pub fn parameter_report(
    invocation: &BurdenInvocation,
) -> Result<ParameterReport, ParameterReportError> {
    let config = &invocation.config;
    let explicit = &invocation.explicit;
    let source = invocation.source;
    let mut builder = ParameterReportBuilder::new();
    let p = ParameterKind::Parameter;
    builder = push(
        builder,
        "input",
        ParameterKind::Input,
        json!(config.dataset_path),
        explicit.contains("input"),
        source,
    )?;
    builder = push(
        builder,
        "burdens",
        ParameterKind::Input,
        json!(config.burden_path),
        explicit.contains("burdens"),
        source,
    )?;
    builder = push(
        builder,
        "output",
        ParameterKind::Input,
        json!(config.output_path),
        explicit.contains("output"),
        source,
    )?;
    builder = push(
        builder,
        "block_size",
        p,
        json!(config.block_size),
        explicit.contains("block_size"),
        source,
    )?;
    builder = push(
        builder,
        "write_mode",
        p,
        json!(config.write_mode.to_string()),
        explicit.contains("write_mode"),
        source,
    )?;
    builder = push(
        builder,
        "num_threads",
        p,
        match invocation.num_threads {
            Some(threads) => json!(threads),
            None => Value::Null,
        },
        invocation.threads_explicit,
        source,
    )?;
    let report = builder.build()?;
    report.with_active_mode(
        "burden",
        [
            "input",
            "burdens",
            "output",
            "block_size",
            "write_mode",
            "num_threads",
        ],
    )
}

fn push(
    builder: ParameterReportBuilder,
    name: &str,
    kind: ParameterKind,
    value: Value,
    occurred: bool,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    if occurred {
        builder.explicit(name, kind, value, source)
    } else {
        builder.defaulted(name, kind, value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_runtime::parameter_report::{ParameterOrigin, ParameterSource};
    use empiroar_storage::WriteMode;

    fn config() -> BurdenConfig {
        BurdenConfig {
            dataset_path: "in.roar".to_string(),
            burden_path: "burdens.parquet".to_string(),
            output_path: "out.roar".to_string(),
            block_size: 5000,
            write_mode: WriteMode::ErrorIfExists,
        }
    }

    fn entry<'a>(
        report: &'a ParameterReport,
        name: &str,
    ) -> &'a empiroar_runtime::parameter_report::ParameterEntry {
        report
            .entries()
            .iter()
            .find(|entry| entry.name() == name)
            .unwrap_or_else(|| panic!("missing {name}"))
    }

    #[test]
    fn empty_occurrence_set_is_default() {
        let report = BurdenInvocation::from_config(config())
            .parameter_report()
            .expect("report");
        for item in report.entries() {
            assert_eq!(item.origin(), ParameterOrigin::Default, "{}", item.name());
        }
        assert_eq!(entry(&report, "num_threads").value(), &Value::Null);
        assert_eq!(entry(&report, "block_size").value(), &json!(5000));
        assert!(report.entries().iter().all(|item| item.name() != "run_id"));
    }

    #[test]
    fn block_size_at_the_default_value_stays_explicit() {
        let mut invocation = BurdenInvocation::from_config(config());
        invocation.explicit.insert("block_size".to_string());
        invocation.source = ParameterSource::Cli;
        let report = invocation.parameter_report().expect("report");
        let block = entry(&report, "block_size");
        assert_eq!(block.origin(), ParameterOrigin::Explicit);
        assert_eq!(block.source(), Some(ParameterSource::Cli));
        assert_eq!(block.value(), &json!(5000));
        assert_eq!(
            entry(&report, "write_mode").origin(),
            ParameterOrigin::Default
        );
    }

    #[test]
    fn banner_names_burden_and_carries_no_run_id() {
        let report = BurdenInvocation::from_config(config())
            .parameter_report()
            .expect("report");
        let banner = report.format_banner("burden", None);
        assert!(banner.starts_with("burden parameters:"));
        assert!(banner.contains("burden inputs:"));
        assert!(!banner.contains("run_id="));
        assert!(banner.contains("block_size: 5000 [default]"));
    }

    #[test]
    fn active_banner_lists_explicit_block_size_under_options_in_effect() {
        let mut invocation = BurdenInvocation::from_config(config());
        invocation.explicit.insert("block_size".to_string());
        invocation.source = ParameterSource::Cli;
        let report = invocation.parameter_report().expect("report");
        assert_eq!(report.mode(), Some("burden"));
        for entry in report.entries() {
            assert!(report.is_active(entry.name()), "{}", entry.name());
        }
        let banner = report.format_active_banner("burden", None);
        let options = banner.find("Options in effect:").expect("options");
        let block = banner.find("block_size: 5000").expect("block_size");
        let defaults = banner.find("Active defaults:").expect("defaults");
        assert!(options < block && block < defaults, "{banner}");
        assert!(report.inactive_explicit_entries().is_empty());
    }

    #[test]
    fn threads_explicit_is_independent_of_the_occurrence_set() {
        let mut invocation = BurdenInvocation::from_config(config());
        invocation.threads_explicit = true;
        invocation.num_threads = Some(4);
        let report = invocation.parameter_report().expect("report");
        let threads = entry(&report, "num_threads");
        assert_eq!(threads.origin(), ParameterOrigin::Explicit);
        assert_eq!(threads.value(), &json!(4));
    }

    #[test]
    fn single_mode_keeps_every_entry_active() {
        let report = BurdenInvocation::from_config(config())
            .parameter_report()
            .expect("report");
        assert_eq!(report.mode(), Some("burden"));
        for item in report.entries() {
            assert!(report.is_active(item.name()), "{}", item.name());
        }
    }
}
