//! Resolved-parameter report for `king`.
//!
//! KING writes no sidecar. Provenance is the occurrence set captured at the
//! CLI or Python boundary. A value that equals a documented default is still
//! explicit when that name is in the set. An empty set records every clap
//! entry as default. `pair_restriction` is derived only from the restriction
//! flags the operator passed. When neither `rel_check` nor
//! `concordance_check` occurred, the report records the config's restriction
//! as `default`, including a Rust caller that set `SameFamily`.
//!
//! Report names are the clap field ids, plus that derived restriction.
//! Run annotations (`run_id`, `tags`, ...) are absent. `num_threads` is
//! included; its occurrence name is `threads`, which the extractor excludes,
//! so the boundary sets [`KingInvocation::threads_explicit`] beside the set.
//! When the flag was absent the recorded value is null (`KingConfig` stores
//! `None` until the engine fills `num_cpus::get()`).
//!
//! `sample_list` and `variants` are the file paths the operator passed. The
//! domain config keeps the resolved id lists, so those paths live on the
//! invocation. Absent paths are JSON null.
//!
//! `force_dense` and `retain_rows` are internal and are not reported.

use std::collections::BTreeSet;

use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterReportError, ParameterSource,
};
use serde_json::{json, Value};

use crate::king::config::KingConfig;

/// Clap field ids that are not independent report entries.
///
/// `run_id` is an annotation. `threads` is recorded as `num_threads`.
pub const KING_REPORT_ALLOWLIST: &[&str] = &["run_id", "threads"];

/// Report names that are not clap fields.
///
/// `pair_restriction` is the engine's restriction. It is derived from the
/// restriction flags that occurred, and `default` when neither did.
pub const KING_DOCUMENTED_NON_CLAP: &[&str] = &["pair_restriction"];

/// A resolved KING config plus the boundary occurrence set.
#[derive(Debug, Clone)]
pub struct KingInvocation {
    pub config: KingConfig,
    /// `--sample-list` path. The domain config keeps the resolved ids.
    pub sample_list: Option<String>,
    /// `--variants` path. The domain config keeps the resolved ids.
    pub variants: Option<String>,
    /// Canonical field names the operator passed. Not compared to defaults.
    pub explicit: BTreeSet<String>,
    pub source: ParameterSource,
    /// `--threads` / the Python `threads` keyword. The extractor excludes it.
    pub threads_explicit: bool,
    /// `--rel-check` was set. Names a parent of the derived restriction.
    pub rel_check: bool,
    /// `--concordance-check` was set. Names a parent of the derived restriction.
    pub concordance_check: bool,
}

impl KingInvocation {
    /// Rust-constructed config: every entry is default or derived from an
    /// empty occurrence set. `pair_restriction` is default even when the
    /// config is `SameFamily` or `SameSample`. Derivation requires the
    /// boundary to have recorded `rel_check` or `concordance_check`.
    pub fn from_config(config: KingConfig) -> Self {
        Self {
            config,
            sample_list: None,
            variants: None,
            explicit: BTreeSet::new(),
            source: ParameterSource::Cli,
            threads_explicit: false,
            rel_check: false,
            concordance_check: false,
        }
    }

    pub fn parameter_report(&self) -> Result<ParameterReport, ParameterReportError> {
        parameter_report(self)
    }
}

/// Build the report. Membership in `explicit` decides origin.
pub fn parameter_report(
    invocation: &KingInvocation,
) -> Result<ParameterReport, ParameterReportError> {
    let config = &invocation.config;
    let explicit = &invocation.explicit;
    let source = invocation.source;
    let mut builder = ParameterReportBuilder::new();
    let p = ParameterKind::Parameter;
    builder = push(
        builder,
        "genetic_data",
        ParameterKind::Input,
        json!(config.genetic_data_path),
        explicit.contains("genetic_data"),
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
        "sample_set_id",
        p,
        json!(config.sample_set_id),
        explicit.contains("sample_set_id"),
        source,
    )?;
    builder = push_opt_input(
        builder,
        "sample_list",
        &invocation.sample_list,
        explicit,
        source,
    )?;
    builder = push(
        builder,
        "target_chromosomes",
        p,
        json!(config.chromosomes),
        explicit.contains("target_chromosomes"),
        source,
    )?;
    builder = push_opt_input(builder, "variants", &invocation.variants, explicit, source)?;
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
        "make_king_table",
        p,
        json!(config.make_table),
        explicit.contains("make_king_table"),
        source,
    )?;
    builder = push(
        builder,
        "make_king",
        p,
        json!(config.make_matrix),
        explicit.contains("make_king"),
        source,
    )?;
    builder = push_opt_param(builder, "king_cutoff", config.king_cutoff, explicit, source)?;
    builder = push_opt_param(
        builder,
        "king_table_filter",
        config.table_filter,
        explicit,
        source,
    )?;
    builder = push_opt_param(
        builder,
        "king_memory_mib",
        config.pair_budget_mib,
        explicit,
        source,
    )?;
    builder = push(
        builder,
        "counts",
        p,
        json!(config.report_counts),
        explicit.contains("counts"),
        source,
    )?;
    builder = push(
        builder,
        "rel_check",
        p,
        json!(invocation.rel_check),
        explicit.contains("rel_check"),
        source,
    )?;
    builder = push(
        builder,
        "concordance_check",
        p,
        json!(invocation.concordance_check),
        explicit.contains("concordance_check"),
        source,
    )?;
    let restriction_parents: Vec<&str> = ["rel_check", "concordance_check"]
        .into_iter()
        .filter(|name| explicit.contains(*name))
        .collect();
    builder = if restriction_parents.is_empty() {
        builder.defaulted(
            "pair_restriction",
            p,
            json!(config.pair_restriction.to_string()),
        )?
    } else {
        builder.derived(
            "pair_restriction",
            p,
            json!(config.pair_restriction.to_string()),
            restriction_parents,
        )?
    };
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
        match config.num_threads {
            Some(threads) => json!(threads),
            None => Value::Null,
        },
        invocation.threads_explicit,
        source,
    )?;
    let report = builder.build()?;
    let mode = if config.make_table && config.make_matrix {
        "king-robust (table + matrix)"
    } else if config.make_matrix {
        "king-robust (matrix)"
    } else {
        "king-robust (table)"
    };
    let mut active = vec![
        "genetic_data",
        "output",
        "sample_set_id",
        "sample_list",
        "target_chromosomes",
        "variants",
        "block_size",
        "make_king_table",
        "make_king",
        "king_cutoff",
        "counts",
        "rel_check",
        "concordance_check",
        "pair_restriction",
        "write_mode",
        "num_threads",
    ];
    if config.make_table {
        active.extend_from_slice(&["king_table_filter", "king_memory_mib"]);
    }
    report.with_active_mode(mode, active)
}

fn push_opt_input(
    builder: ParameterReportBuilder,
    name: &str,
    value: &Option<String>,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    push(
        builder,
        name,
        ParameterKind::Input,
        match value {
            Some(value) => json!(value),
            None => Value::Null,
        },
        explicit.contains(name),
        source,
    )
}

fn push_opt_param<T: serde::Serialize>(
    builder: ParameterReportBuilder,
    name: &str,
    value: Option<T>,
    explicit: &BTreeSet<String>,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    push(
        builder,
        name,
        ParameterKind::Parameter,
        match value {
            Some(value) => json!(value),
            None => Value::Null,
        },
        explicit.contains(name),
        source,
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
    use crate::king::entities::PairRestriction;
    use empiroar_runtime::parameter_report::{ParameterOrigin, ParameterSource};

    fn invocation() -> KingInvocation {
        KingInvocation::from_config(KingConfig::with_required_paths("g.roar", "out"))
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
    fn empty_occurrence_set_is_default_or_derived() {
        let report = invocation().parameter_report().expect("report");
        for item in report.entries() {
            assert_ne!(
                item.origin(),
                ParameterOrigin::Explicit,
                "{} must not be explicit without an occurrence",
                item.name()
            );
        }
        assert_eq!(
            entry(&report, "pair_restriction").origin(),
            ParameterOrigin::Default
        );
        assert!(entry(&report, "pair_restriction").derived_from().is_empty());
    }

    #[test]
    fn from_config_records_a_family_restriction_as_default() {
        let mut config = KingConfig::with_required_paths("g.roar", "out");
        config.pair_restriction = PairRestriction::SameFamily;
        let report = KingInvocation::from_config(config)
            .parameter_report()
            .expect("report");
        let restriction = entry(&report, "pair_restriction");
        assert_eq!(restriction.origin(), ParameterOrigin::Default);
        assert!(restriction.derived_from().is_empty());
        assert_eq!(restriction.value(), &json!("same-family"));
        assert_eq!(entry(&report, "rel_check").value(), &json!(false));
        assert_eq!(
            entry(&report, "rel_check").origin(),
            ParameterOrigin::Default
        );
        assert_eq!(entry(&report, "sample_list").value(), &Value::Null);
        assert_eq!(entry(&report, "num_threads").value(), &Value::Null);
        assert!(report.entries().iter().all(|item| item.name() != "tags"));
        assert!(report.entries().iter().all(|item| item.name() != "run_id"));
        assert!(report
            .entries()
            .iter()
            .all(|item| item.name() != "force_dense"));
    }

    #[test]
    fn block_size_at_the_default_value_stays_explicit() {
        let mut built = invocation();
        built.explicit.insert("block_size".to_string());
        built.source = ParameterSource::Cli;
        let report = built.parameter_report().expect("report");
        let block = entry(&report, "block_size");
        assert_eq!(block.origin(), ParameterOrigin::Explicit);
        assert_eq!(block.source(), Some(ParameterSource::Cli));
        assert_eq!(block.value(), &json!(10_000));
        assert_eq!(
            entry(&report, "make_king_table").origin(),
            ParameterOrigin::Default
        );
    }

    #[test]
    fn rel_check_derives_same_family() {
        let mut built = invocation();
        built.rel_check = true;
        built.config.pair_restriction = PairRestriction::SameFamily;
        built.explicit.insert("rel_check".to_string());
        let report = built.parameter_report().expect("report");
        assert_eq!(
            entry(&report, "rel_check").origin(),
            ParameterOrigin::Explicit
        );
        let restriction = entry(&report, "pair_restriction");
        assert_eq!(restriction.origin(), ParameterOrigin::Derived);
        assert_eq!(restriction.derived_from(), &["rel_check".to_string()]);
        assert_eq!(restriction.value(), &json!("same-family"));
    }

    #[test]
    fn neither_restriction_flag_records_all_as_default() {
        let report = invocation().parameter_report().expect("report");
        let restriction = entry(&report, "pair_restriction");
        assert_eq!(restriction.origin(), ParameterOrigin::Default);
        assert_eq!(restriction.value(), &json!("all"));
        assert!(restriction.derived_from().is_empty());
    }

    #[test]
    fn banner_names_king_and_carries_no_run_id() {
        let report = invocation().parameter_report().expect("report");
        let banner = report.format_banner("king", None);
        assert!(banner.starts_with("king parameters:"));
        assert!(banner.contains("king inputs:"));
        assert!(!banner.contains("run_id="));
        assert!(banner.contains("block_size: 10000 [default]"));
    }

    #[test]
    fn threads_explicit_is_independent_of_the_occurrence_set() {
        let mut built = invocation();
        built.threads_explicit = true;
        built.config.num_threads = Some(2);
        let report = built.parameter_report().expect("report");
        let threads = entry(&report, "num_threads");
        assert_eq!(threads.origin(), ParameterOrigin::Explicit);
        assert_eq!(threads.value(), &json!(2));
    }

    #[test]
    fn output_mode_matrix_pins_the_table_only_entries() {
        let table_only = vec!["king_memory_mib", "king_table_filter"];
        for (make_table, make_matrix, label, expected) in [
            (true, false, "king-robust (table)", vec![]),
            (false, true, "king-robust (matrix)", table_only),
            (true, true, "king-robust (table + matrix)", vec![]),
        ] {
            let mut built = invocation();
            built.config.make_table = make_table;
            built.config.make_matrix = make_matrix;
            let report = built.parameter_report().expect("report");
            assert_eq!(report.mode(), Some(label));
            let mut inert: Vec<&str> = report
                .entries()
                .iter()
                .map(|entry| entry.name())
                .filter(|name| !report.is_active(name))
                .collect();
            inert.sort_unstable();
            assert_eq!(inert, expected, "{label}");
        }
    }
}
