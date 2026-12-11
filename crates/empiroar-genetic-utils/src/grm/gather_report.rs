//! Resolved-parameter report for `grm-gather`.
//!
//! `grm-gather` writes no sidecar and is not in the occurrence codegen table.
//! The CLI captures occurrences by hand (`contains_id && value_source ==
//! CommandLine`) and passes that set here. A value that equals a documented
//! default is still explicit when that name is in the set. An empty set
//! records every entry as default.
//!
//! Report names are the clap field ids. `num_threads` is included; its
//! occurrence name is `threads`, which that hand capture also excludes, so
//! the boundary sets [`GrmGatherInvocation::threads_explicit`] beside the set.
//! When the flag was absent the recorded value is null. The engine fills
//! `num_cpus::get()` only after the report is built.

use std::collections::BTreeSet;

use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterReportError, ParameterSource,
};
use empiroar_storage::WriteMode;
use serde_json::{json, Value};

/// Clap field ids that are not independent report entries.
///
/// `threads` is recorded as `num_threads`.
pub const GRM_GATHER_REPORT_ALLOWLIST: &[&str] = &["threads"];

/// Operator values for one `grm-gather` invocation.
#[derive(Debug, Clone)]
pub struct GrmGatherInvocation {
    pub grm_input: String,
    pub genetic_data: String,
    pub output: String,
    pub sample_set_id: String,
    /// Comma-separated clap spelling, not the parsed format list.
    pub output_formats: String,
    pub write_mode: WriteMode,
    /// Value of `--threads` when the operator passed it.
    pub num_threads: Option<usize>,
    /// Canonical field names the operator passed. Not compared to defaults.
    pub explicit: BTreeSet<String>,
    pub source: ParameterSource,
    /// `--threads` was on the command line. There is no Python config.
    pub threads_explicit: bool,
}

impl GrmGatherInvocation {
    pub fn parameter_report(&self) -> Result<ParameterReport, ParameterReportError> {
        parameter_report(self)
    }
}

/// Build the report. Membership in `explicit` decides origin.
pub fn parameter_report(
    invocation: &GrmGatherInvocation,
) -> Result<ParameterReport, ParameterReportError> {
    let explicit = &invocation.explicit;
    let source = invocation.source;
    let mut builder = ParameterReportBuilder::new();
    builder = push(
        builder,
        "grm_input",
        ParameterKind::Input,
        json!(invocation.grm_input),
        explicit.contains("grm_input"),
        source,
    )?;
    builder = push(
        builder,
        "genetic_data",
        ParameterKind::Input,
        json!(invocation.genetic_data),
        explicit.contains("genetic_data"),
        source,
    )?;
    builder = push(
        builder,
        "output",
        ParameterKind::Input,
        json!(invocation.output),
        explicit.contains("output"),
        source,
    )?;
    builder = push(
        builder,
        "sample_set_id",
        ParameterKind::Parameter,
        json!(invocation.sample_set_id),
        explicit.contains("sample_set_id"),
        source,
    )?;
    builder = push(
        builder,
        "output_formats",
        ParameterKind::Parameter,
        json!(invocation.output_formats),
        explicit.contains("output_formats"),
        source,
    )?;
    builder = push(
        builder,
        "write_mode",
        ParameterKind::Parameter,
        json!(invocation.write_mode.to_string()),
        explicit.contains("write_mode"),
        source,
    )?;
    builder = push(
        builder,
        "num_threads",
        ParameterKind::Parameter,
        match invocation.num_threads {
            Some(threads) => json!(threads),
            None => Value::Null,
        },
        invocation.threads_explicit,
        source,
    )?;
    let report = builder.build()?;
    report.with_active_mode(
        "grm-gather",
        [
            "grm_input",
            "genetic_data",
            "output",
            "sample_set_id",
            "output_formats",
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

    fn invocation() -> GrmGatherInvocation {
        GrmGatherInvocation {
            grm_input: "parts".to_string(),
            genetic_data: "g.roar".to_string(),
            output: "out".to_string(),
            sample_set_id: "all_samples".to_string(),
            output_formats: "gcta-sp".to_string(),
            write_mode: WriteMode::ErrorIfExists,
            num_threads: None,
            explicit: BTreeSet::new(),
            source: ParameterSource::Cli,
            threads_explicit: false,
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
        let report = invocation().parameter_report().expect("report");
        for item in report.entries() {
            assert_eq!(item.origin(), ParameterOrigin::Default, "{}", item.name());
        }
        assert_eq!(entry(&report, "output_formats").value(), &json!("gcta-sp"));
        assert_eq!(entry(&report, "num_threads").value(), &Value::Null);
    }

    #[test]
    fn output_formats_at_the_default_value_stays_explicit() {
        let mut built = invocation();
        built.explicit.insert("output_formats".to_string());
        built.source = ParameterSource::Cli;
        let report = built.parameter_report().expect("report");
        let formats = entry(&report, "output_formats");
        assert_eq!(formats.origin(), ParameterOrigin::Explicit);
        assert_eq!(formats.source(), Some(ParameterSource::Cli));
        assert_eq!(formats.value(), &json!("gcta-sp"));
        assert_eq!(
            entry(&report, "sample_set_id").origin(),
            ParameterOrigin::Default
        );
    }

    #[test]
    fn banner_names_grm_gather_and_carries_no_run_id() {
        let report = invocation().parameter_report().expect("report");
        let banner = report.format_banner("grm-gather", None);
        assert!(banner.starts_with("grm-gather parameters:"));
        assert!(banner.contains("grm-gather inputs:"));
        assert!(!banner.contains("run_id="));
        assert!(banner.contains("output_formats: gcta-sp [default]"));
        assert!(
            banner.contains("write_mode: error-if-exists [default]"),
            "{banner}"
        );
        assert_eq!(
            entry(&report, "write_mode").value(),
            &json!("error-if-exists")
        );
    }

    #[test]
    fn threads_explicit_is_independent_of_the_occurrence_set() {
        let mut built = invocation();
        built.threads_explicit = true;
        built.num_threads = Some(3);
        let report = built.parameter_report().expect("report");
        let threads = entry(&report, "num_threads");
        assert_eq!(threads.origin(), ParameterOrigin::Explicit);
        assert_eq!(threads.value(), &json!(3));
    }

    #[test]
    fn single_mode_keeps_every_entry_active() {
        let report = invocation().parameter_report().expect("report");
        assert_eq!(report.mode(), Some("grm-gather"));
        for item in report.entries() {
            assert!(report.is_active(item.name()), "{}", item.name());
        }
    }
}
