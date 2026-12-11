//! Resolved-parameter report stored on a run-metadata sidecar and logged by callers.
//!
//! [`ParameterReport`] is built only through [`ParameterReportBuilder`]. The
//! session stores the report; callers log it. This module does not write sidecars.

use std::collections::{HashMap, HashSet};
use std::fmt;

use serde::de::{self, Deserializer, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Whether an entry is a tunable or a path/input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParameterKind {
    Parameter,
    Input,
}

/// How the value was obtained. Explicit means the caller supplied it, even
/// when that value equals a documented default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParameterOrigin {
    Explicit,
    Default,
    Derived,
}

/// Where an explicit value came from. Present exactly when origin is explicit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParameterSource {
    Cli,
    Python,
}

/// One resolved parameter or input. Fields stay private; use the accessors.
#[derive(Debug, Clone, PartialEq)]
pub struct ParameterEntry {
    name: String,
    kind: ParameterKind,
    value: Value,
    origin: ParameterOrigin,
    source: Option<ParameterSource>,
    derived_from: Vec<String>,
}

impl ParameterEntry {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn kind(&self) -> ParameterKind {
        self.kind
    }

    pub fn value(&self) -> &Value {
        &self.value
    }

    pub fn origin(&self) -> ParameterOrigin {
        self.origin
    }

    pub fn source(&self) -> Option<ParameterSource> {
        self.source
    }

    pub fn derived_from(&self) -> &[String] {
        &self.derived_from
    }

    fn banner_line(&self) -> String {
        format!("{} {}", render_value(&self.value), self.origin_tag())
    }

    fn origin_tag(&self) -> String {
        match self.origin {
            ParameterOrigin::Default => "[default]".to_string(),
            ParameterOrigin::Explicit => match self.source {
                Some(ParameterSource::Cli) => "[explicit cli]".to_string(),
                Some(ParameterSource::Python) => "[explicit python]".to_string(),
                None => "[explicit]".to_string(),
            },
            ParameterOrigin::Derived => {
                format!("[derived from {}]", self.derived_from.join(", "))
            }
        }
    }
}

/// Numbers, bools, and null print as JSON. Strings print raw. Arrays and
/// objects print as compact JSON.
fn render_value(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Ordered resolved parameters and inputs for one run.
#[derive(Debug, Clone, PartialEq)]
pub struct ParameterReport {
    entries: Vec<ParameterEntry>,
    mode: Option<String>,
    active: Option<HashSet<String>>,
}

impl ParameterReport {
    pub fn entries(&self) -> &[ParameterEntry] {
        &self.entries
    }

    /// Resolved execution mode label when the command has opted into active-parameter filtering.
    pub fn mode(&self) -> Option<&str> {
        self.mode.as_deref()
    }

    /// Whether `name` applies to the resolved execution mode.
    pub fn is_active(&self, name: &str) -> bool {
        self.active.as_ref().is_none_or(|set| set.contains(name))
    }

    /// Attach a resolved mode label and the allowlist of parameter/input names active in that mode.
    ///
    /// Every name in `active_names` must exist in [`Self::entries`], so a typo in a command's
    /// mode matrix is rejected immediately rather than silently hiding an entry.
    pub fn with_active_mode<S, I>(
        mut self,
        mode: impl Into<String>,
        active_names: I,
    ) -> Result<Self, ParameterReportError>
    where
        S: AsRef<str>,
        I: IntoIterator<Item = S>,
    {
        let known: HashSet<&str> = self.entries.iter().map(|e| e.name.as_str()).collect();
        let mut set = HashSet::new();
        for name in active_names {
            let name_str = name.as_ref();
            if !known.contains(name_str) {
                return Err(ParameterReportError::UnknownName(name_str.to_string()));
            }
            set.insert(name_str.to_string());
        }
        self.mode = Some(mode.into());
        self.active = Some(set);
        Ok(self)
    }

    /// Entries the caller set explicitly that have no effect in the resolved mode, sorted by name.
    pub fn inactive_explicit_entries(&self) -> Vec<&ParameterEntry> {
        let mut inactive: Vec<&ParameterEntry> = self
            .entries
            .iter()
            .filter(|entry| {
                entry.origin == ParameterOrigin::Explicit && !self.is_active(&entry.name)
            })
            .collect();
        inactive.sort_by(|left, right| left.name.cmp(&right.name));
        inactive
    }

    /// Full banner text (all parameters, then all inputs; each group sorted by name).
    /// `to_json` keeps builder insertion order instead.
    pub fn format_banner(&self, tool: &str, run_id: Option<&str>) -> String {
        let mut lines = Vec::new();
        for kind in [ParameterKind::Parameter, ParameterKind::Input] {
            let mut group: Vec<&ParameterEntry> = self
                .entries
                .iter()
                .filter(|entry| entry.kind == kind)
                .collect();
            if group.is_empty() {
                continue;
            }
            group.sort_by(|left, right| left.name.cmp(&right.name));
            lines.push(heading(tool, kind, run_id));
            for entry in group {
                lines.push(format!("  {}: {}", entry.name, entry.banner_line()));
            }
        }
        lines.join("\n")
    }

    /// Active-only banner with user-set (`Explicit`) options at the top, followed by
    /// active non-empty defaults and active derived entries.
    pub fn format_active_banner(&self, tool: &str, run_id: Option<&str>) -> String {
        let mut lines = vec![heading(tool, ParameterKind::Parameter, run_id)];
        if let Some(mode) = &self.mode {
            lines.push(format!("  mode: {mode}"));
        }

        let mut explicit_entries: Vec<&ParameterEntry> = self
            .entries
            .iter()
            .filter(|entry| {
                entry.origin == ParameterOrigin::Explicit && self.is_active(&entry.name)
            })
            .collect();
        explicit_entries.sort_by(|left, right| left.name.cmp(&right.name));
        lines.push("  Options in effect:".to_string());
        if explicit_entries.is_empty() {
            lines.push("    (none — all defaults)".to_string());
        } else {
            for entry in explicit_entries {
                lines.push(format!("    {}: {}", entry.name, entry.banner_line()));
            }
        }

        let mut default_entries: Vec<&ParameterEntry> = self
            .entries
            .iter()
            .filter(|entry| {
                entry.origin == ParameterOrigin::Default
                    && self.is_active(&entry.name)
                    && !is_empty_default_value(&entry.value)
            })
            .collect();
        default_entries.sort_by(|left, right| left.name.cmp(&right.name));
        if !default_entries.is_empty() {
            lines.push("  Active defaults:".to_string());
            for entry in default_entries {
                lines.push(format!("    {}: {}", entry.name, entry.banner_line()));
            }
        }

        let mut derived_entries: Vec<&ParameterEntry> = self
            .entries
            .iter()
            .filter(|entry| entry.origin == ParameterOrigin::Derived && self.is_active(&entry.name))
            .collect();
        derived_entries.sort_by(|left, right| left.name.cmp(&right.name));
        if !derived_entries.is_empty() {
            lines.push("  Derived:".to_string());
            for entry in derived_entries {
                lines.push(format!("    {}: {}", entry.name, entry.banner_line()));
            }
        }

        lines.join("\n")
    }

    /// Replace one entry's value, keeping its origin, source, and parents.
    ///
    /// Used when a parameter is resolved from an input after the report was
    /// built, for example the covariate columns a file actually contributed.
    /// An unknown name is an error so a typo cannot silently leave the
    /// configured value in the sidecar.
    pub fn replace_value(
        &self,
        name: &str,
        value: impl Into<Value>,
    ) -> Result<Self, ParameterReportError> {
        let value = value.into();
        let mut found = false;
        let entries = self
            .entries
            .iter()
            .map(|entry| {
                if entry.name == name {
                    found = true;
                    ParameterEntry {
                        value: value.clone(),
                        ..entry.clone()
                    }
                } else {
                    entry.clone()
                }
            })
            .collect();
        if !found {
            return Err(ParameterReportError::UnknownName(name.to_string()));
        }
        Ok(Self {
            entries,
            mode: self.mode.clone(),
            active: self.active.clone(),
        })
    }

    /// Log the banner through the `log` facade. Callers invoke this; the session does not.
    ///
    /// When the report has opted into an active mode ([`Self::with_active_mode`]), logs
    /// [`Self::format_active_banner`] at INFO, the full [`Self::format_banner`] at DEBUG,
    /// and a WARN for each explicitly set option that is inactive in the resolved mode.
    pub fn log(&self, tool: &str, run_id: Option<&str>) {
        if self.mode.is_some() {
            log::info!("{}", self.format_active_banner(tool, run_id));
            log::debug!("{}", self.format_banner(tool, run_id));
            let mode_label = self.mode.as_deref().unwrap_or(tool);
            for entry in self.inactive_explicit_entries() {
                log::warn!(
                    "{tool}: '{}' was set explicitly ({}) but has no effect in mode '{mode_label}'",
                    entry.name(),
                    render_value(entry.value())
                );
            }
        } else {
            log::info!("{}", self.format_banner(tool, run_id));
        }
    }

    /// Sidecar array. Insertion order, not log sort order.
    ///
    /// `source` is omitted unless origin is explicit. `derived_from` is omitted
    /// unless origin is derived.
    pub fn to_json(&self) -> Value {
        Value::Array(
            self.entries
                .iter()
                .map(|entry| serde_json::to_value(entry).expect("parameter entry serializes"))
                .collect(),
        )
    }
}

fn is_empty_default_value(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Array(items) => items.is_empty(),
        _ => false,
    }
}

fn heading(tool: &str, kind: ParameterKind, run_id: Option<&str>) -> String {
    let group = match kind {
        ParameterKind::Parameter => "parameters",
        ParameterKind::Input => "inputs",
    };
    match run_id {
        Some(run_id) => format!("{tool} {group} (run_id={run_id}):"),
        None => format!("{tool} {group}:"),
    }
}

/// The only constructor for [`ParameterReport`].
#[derive(Debug, Default)]
pub struct ParameterReportBuilder {
    entries: Vec<ParameterEntry>,
}

impl ParameterReportBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn explicit(
        self,
        name: impl Into<String>,
        kind: ParameterKind,
        value: impl Into<Value>,
        source: ParameterSource,
    ) -> Result<Self, ParameterReportError> {
        self.push(ParameterEntry {
            name: name.into(),
            kind,
            value: value.into(),
            origin: ParameterOrigin::Explicit,
            source: Some(source),
            derived_from: Vec::new(),
        })
    }

    pub fn defaulted(
        self,
        name: impl Into<String>,
        kind: ParameterKind,
        value: impl Into<Value>,
    ) -> Result<Self, ParameterReportError> {
        self.push(ParameterEntry {
            name: name.into(),
            kind,
            value: value.into(),
            origin: ParameterOrigin::Default,
            source: None,
            derived_from: Vec::new(),
        })
    }

    pub fn derived(
        self,
        name: impl Into<String>,
        kind: ParameterKind,
        value: impl Into<Value>,
        derived_from: impl IntoIterator<Item = impl Into<String>>,
    ) -> Result<Self, ParameterReportError> {
        self.push(ParameterEntry {
            name: name.into(),
            kind,
            value: value.into(),
            origin: ParameterOrigin::Derived,
            source: None,
            derived_from: derived_from.into_iter().map(Into::into).collect(),
        })
    }

    pub(crate) fn push(mut self, entry: ParameterEntry) -> Result<Self, ParameterReportError> {
        validate_entry_shape(&entry)?;
        if self
            .entries
            .iter()
            .any(|existing| existing.name == entry.name)
        {
            return Err(ParameterReportError::DuplicateName(entry.name));
        }
        self.entries.push(entry);
        Ok(self)
    }

    pub fn build(self) -> Result<ParameterReport, ParameterReportError> {
        validate_graph(&self.entries)?;
        Ok(ParameterReport {
            entries: self.entries,
            mode: None,
            active: None,
        })
    }
}

fn validate_entry_shape(entry: &ParameterEntry) -> Result<(), ParameterReportError> {
    if entry.name.trim().is_empty() {
        return Err(ParameterReportError::EmptyName);
    }
    let explicit = entry.origin == ParameterOrigin::Explicit;
    if entry.source.is_some() != explicit {
        return Err(ParameterReportError::SourceMismatch {
            name: entry.name.clone(),
        });
    }
    let derived = entry.origin == ParameterOrigin::Derived;
    if derived != !entry.derived_from.is_empty() {
        return Err(ParameterReportError::DerivedFromMismatch {
            name: entry.name.clone(),
        });
    }
    if entry
        .derived_from
        .iter()
        .any(|parent| parent.trim().is_empty())
    {
        return Err(ParameterReportError::DerivedFromMismatch {
            name: entry.name.clone(),
        });
    }
    Ok(())
}

fn validate_graph(entries: &[ParameterEntry]) -> Result<(), ParameterReportError> {
    let names: HashSet<&str> = entries.iter().map(|entry| entry.name.as_str()).collect();
    for entry in entries {
        for parent in &entry.derived_from {
            if !names.contains(parent.as_str()) {
                return Err(ParameterReportError::MissingParent {
                    name: entry.name.clone(),
                    parent: parent.clone(),
                });
            }
        }
    }
    let parents: HashMap<&str, &[String]> = entries
        .iter()
        .map(|entry| (entry.name.as_str(), entry.derived_from.as_slice()))
        .collect();
    let mut state: HashMap<&str, Visit> = HashMap::new();
    for name in parents.keys().copied() {
        if visit(name, &parents, &mut state) {
            return Err(ParameterReportError::Cycle(name.to_string()));
        }
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Visit {
    Active,
    Done,
}

/// True when `name` is on a derivation cycle.
fn visit<'a>(
    name: &'a str,
    parents: &HashMap<&str, &'a [String]>,
    state: &mut HashMap<&'a str, Visit>,
) -> bool {
    match state.get(name).copied() {
        Some(Visit::Active) => return true,
        Some(Visit::Done) => return false,
        None => {}
    }
    state.insert(name, Visit::Active);
    if let Some(derived_from) = parents.get(name).copied() {
        for parent in derived_from {
            if visit(parent.as_str(), parents, state) {
                return true;
            }
        }
    }
    state.insert(name, Visit::Done);
    false
}

/// Why a report could not be built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParameterReportError {
    EmptyName,
    DuplicateName(String),
    UnknownName(String),
    SourceMismatch { name: String },
    DerivedFromMismatch { name: String },
    MissingParent { name: String, parent: String },
    Cycle(String),
}

impl fmt::Display for ParameterReportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyName => f.write_str("parameter name must be non-empty"),
            Self::DuplicateName(name) => write!(f, "duplicate parameter name '{name}'"),
            Self::UnknownName(name) => write!(f, "parameter '{name}' is not in the report"),
            Self::SourceMismatch { name } => {
                write!(f, "parameter '{name}' source does not match its origin")
            }
            Self::DerivedFromMismatch { name } => {
                write!(
                    f,
                    "parameter '{name}' derived_from does not match its origin"
                )
            }
            Self::MissingParent { name, parent } => {
                write!(f, "parameter '{name}' derives from unknown '{parent}'")
            }
            Self::Cycle(name) => write!(f, "parameter derivation cycle involving '{name}'"),
        }
    }
}

impl std::error::Error for ParameterReportError {}

impl Serialize for ParameterEntry {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("name", &self.name)?;
        map.serialize_entry("kind", &self.kind)?;
        map.serialize_entry("value", &self.value)?;
        map.serialize_entry("origin", &self.origin)?;
        if self.origin == ParameterOrigin::Explicit {
            map.serialize_entry("source", &self.source)?;
        }
        if self.origin == ParameterOrigin::Derived {
            map.serialize_entry("derived_from", &self.derived_from)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for ParameterEntry {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Wire {
            name: String,
            kind: ParameterKind,
            value: Value,
            origin: ParameterOrigin,
            #[serde(default)]
            source: Option<ParameterSource>,
            #[serde(default)]
            derived_from: Vec<String>,
        }

        let wire = Wire::deserialize(deserializer)?;
        let entry = ParameterEntry {
            name: wire.name,
            kind: wire.kind,
            value: wire.value,
            origin: wire.origin,
            source: wire.source,
            derived_from: wire.derived_from,
        };
        validate_entry_shape(&entry).map_err(de::Error::custom)?;
        Ok(entry)
    }
}

impl Serialize for ParameterReport {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.entries.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ParameterReport {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ReportVisitor;

        impl<'de> Visitor<'de> for ReportVisitor {
            type Value = ParameterReport;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("a parameter_resolution array")
            }

            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut builder = ParameterReportBuilder::new();
                while let Some(entry) = seq.next_element::<ParameterEntry>()? {
                    builder = builder.push(entry).map_err(de::Error::custom)?;
                }
                builder.build().map_err(de::Error::custom)
            }
        }

        deserializer.deserialize_seq(ReportVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample() -> ParameterReport {
        ParameterReportBuilder::new()
            .defaulted("block_size", ParameterKind::Parameter, 10000)
            .unwrap()
            .explicit(
                "firth_threshold",
                ParameterKind::Parameter,
                0.0001,
                ParameterSource::Cli,
            )
            .unwrap()
            .derived(
                "consistent_test_type_p_threshold",
                ParameterKind::Parameter,
                0.0001,
                ["firth_threshold"],
            )
            .unwrap()
            .explicit(
                "genetic_data",
                ParameterKind::Input,
                "/data/cohort.roar",
                ParameterSource::Cli,
            )
            .unwrap()
            .defaulted("covariate_data", ParameterKind::Input, Value::Null)
            .unwrap()
            .build()
            .unwrap()
    }

    #[test]
    fn replace_value_keeps_origin_and_writes_the_resolved_list() {
        let report = ParameterReportBuilder::new()
            .defaulted("covariate_list", ParameterKind::Parameter, Value::Null)
            .unwrap()
            .build()
            .unwrap();
        let resolved = json!(["BMI", "Sex"]);
        let replaced = report
            .replace_value("covariate_list", resolved.clone())
            .expect("covariate_list is in the report");
        let entry = replaced
            .entries()
            .iter()
            .find(|entry| entry.name() == "covariate_list")
            .expect("entry");
        assert_eq!(entry.value(), &resolved);
        assert_eq!(entry.origin(), ParameterOrigin::Default);
    }

    #[test]
    fn explicit_value_equal_to_a_default_constant_stays_explicit() {
        let report = ParameterReportBuilder::new()
            .explicit(
                "firth_threshold",
                ParameterKind::Parameter,
                0.0001,
                ParameterSource::Python,
            )
            .unwrap()
            .build()
            .unwrap();
        let entry = &report.entries()[0];
        assert_eq!(entry.value(), &json!(0.0001));
        assert_eq!(entry.origin(), ParameterOrigin::Explicit);
        assert_eq!(entry.source(), Some(ParameterSource::Python));
        assert!(entry.derived_from().is_empty());
    }

    #[test]
    fn omitted_default_has_origin_default_and_no_source() {
        let report = ParameterReportBuilder::new()
            .defaulted("block_size", ParameterKind::Parameter, 10000)
            .unwrap()
            .build()
            .unwrap();
        let entry = &report.entries()[0];
        assert_eq!(entry.origin(), ParameterOrigin::Default);
        assert_eq!(entry.source(), None);
        assert!(entry.derived_from().is_empty());
        assert_eq!(entry.kind(), ParameterKind::Parameter);
    }

    #[test]
    fn derived_with_missing_input_is_rejected() {
        let err = ParameterReportBuilder::new()
            .derived(
                "consistent_test_type_p_threshold",
                ParameterKind::Parameter,
                0.0001,
                ["firth_threshold"],
            )
            .unwrap()
            .build()
            .unwrap_err();
        assert_eq!(
            err,
            ParameterReportError::MissingParent {
                name: "consistent_test_type_p_threshold".into(),
                parent: "firth_threshold".into(),
            }
        );
    }

    #[test]
    fn duplicate_name_is_rejected() {
        let err = ParameterReportBuilder::new()
            .defaulted("block_size", ParameterKind::Parameter, 10000)
            .unwrap()
            .explicit(
                "block_size",
                ParameterKind::Parameter,
                1,
                ParameterSource::Cli,
            )
            .unwrap_err();
        assert_eq!(
            err,
            ParameterReportError::DuplicateName("block_size".into())
        );
    }

    #[test]
    fn empty_name_is_rejected() {
        let err = ParameterReportBuilder::new()
            .defaulted("  ", ParameterKind::Input, Value::Null)
            .unwrap_err();
        assert_eq!(err, ParameterReportError::EmptyName);
    }

    #[test]
    fn source_present_on_a_default_entry_is_rejected() {
        let err = ParameterReportBuilder::new()
            .push(ParameterEntry {
                name: "block_size".into(),
                kind: ParameterKind::Parameter,
                value: json!(10000),
                origin: ParameterOrigin::Default,
                source: Some(ParameterSource::Cli),
                derived_from: Vec::new(),
            })
            .unwrap_err();
        assert_eq!(
            err,
            ParameterReportError::SourceMismatch {
                name: "block_size".into()
            }
        );
    }

    #[test]
    fn derived_from_on_an_explicit_entry_is_rejected() {
        let err = ParameterReportBuilder::new()
            .push(ParameterEntry {
                name: "block_size".into(),
                kind: ParameterKind::Parameter,
                value: json!(1),
                origin: ParameterOrigin::Explicit,
                source: Some(ParameterSource::Cli),
                derived_from: vec!["other".into()],
            })
            .unwrap_err();
        assert_eq!(
            err,
            ParameterReportError::DerivedFromMismatch {
                name: "block_size".into()
            }
        );
    }

    #[test]
    fn cycle_is_rejected() {
        let err = ParameterReportBuilder::new()
            .derived("a", ParameterKind::Parameter, 1, ["b"])
            .unwrap()
            .derived("b", ParameterKind::Parameter, 2, ["a"])
            .unwrap()
            .build()
            .unwrap_err();
        assert!(matches!(err, ParameterReportError::Cycle(_)), "{err:?}");
    }

    #[test]
    fn banner_matches_the_contract_sample() {
        let banner = sample().format_banner("gwas", Some("run-1"));
        assert_eq!(
            banner,
            "\
gwas parameters (run_id=run-1):
  block_size: 10000 [default]
  consistent_test_type_p_threshold: 0.0001 [derived from firth_threshold]
  firth_threshold: 0.0001 [explicit cli]
gwas inputs (run_id=run-1):
  covariate_data: null [default]
  genetic_data: /data/cohort.roar [explicit cli]"
        );
    }

    #[test]
    fn banner_omits_the_parenthetical_without_a_run_id() {
        let banner = ParameterReportBuilder::new()
            .defaulted("block_size", ParameterKind::Parameter, 1)
            .unwrap()
            .build()
            .unwrap()
            .format_banner("gwas", None);
        assert!(banner.starts_with("gwas parameters:\n"), "{banner}");
        assert!(!banner.contains("run_id"), "{banner}");
    }

    #[test]
    fn to_json_keeps_insertion_order_and_omits_absent_fields() {
        let json = sample().to_json();
        assert_eq!(
            json,
            json!([
                {
                    "name": "block_size",
                    "kind": "parameter",
                    "value": 10000,
                    "origin": "default"
                },
                {
                    "name": "firth_threshold",
                    "kind": "parameter",
                    "value": 0.0001,
                    "origin": "explicit",
                    "source": "cli"
                },
                {
                    "name": "consistent_test_type_p_threshold",
                    "kind": "parameter",
                    "value": 0.0001,
                    "origin": "derived",
                    "derived_from": ["firth_threshold"]
                },
                {
                    "name": "genetic_data",
                    "kind": "input",
                    "value": "/data/cohort.roar",
                    "origin": "explicit",
                    "source": "cli"
                },
                {
                    "name": "covariate_data",
                    "kind": "input",
                    "value": null,
                    "origin": "default"
                }
            ])
        );
    }

    #[test]
    fn log_uses_the_banner_formatter() {
        let report = ParameterReportBuilder::new()
            .defaulted("block_size", ParameterKind::Parameter, true)
            .unwrap()
            .build()
            .unwrap();
        assert_eq!(
            report.format_banner("ld", Some("r")),
            "ld parameters (run_id=r):\n  block_size: true [default]"
        );
        report.log("ld", Some("r"));
    }

    #[test]
    fn deserialize_rejects_a_cycle_and_a_dangling_parent() {
        let cycle = json!([
            {"name": "a", "kind": "parameter", "value": 1, "origin": "derived", "derived_from": ["b"]},
            {"name": "b", "kind": "parameter", "value": 2, "origin": "derived", "derived_from": ["a"]}
        ]);
        let err = serde_json::from_value::<ParameterReport>(cycle).unwrap_err();
        assert!(err.to_string().contains("cycle"), "{err}");

        let dangling = json!([{
            "name": "a",
            "kind": "input",
            "value": null,
            "origin": "derived",
            "derived_from": ["missing"]
        }]);
        let err = serde_json::from_value::<ParameterReport>(dangling).unwrap_err();
        assert!(err.to_string().contains("unknown"), "{err}");
    }

    #[test]
    fn diamond_derivation_is_accepted() {
        let report = ParameterReportBuilder::new()
            .defaulted("root", ParameterKind::Parameter, 1)
            .unwrap()
            .derived("left", ParameterKind::Parameter, 2, ["root"])
            .unwrap()
            .derived("right", ParameterKind::Parameter, 3, ["root"])
            .unwrap()
            .derived("leaf", ParameterKind::Parameter, 4, ["left", "right"])
            .unwrap()
            .build()
            .unwrap();
        assert_eq!(
            report.entries()[3].derived_from(),
            ["left".to_string(), "right".to_string()]
        );
    }

    #[test]
    fn self_cycle_is_rejected() {
        let err = ParameterReportBuilder::new()
            .derived("a", ParameterKind::Parameter, 1, ["a"])
            .unwrap()
            .build()
            .unwrap_err();
        assert_eq!(err, ParameterReportError::Cycle("a".into()));
    }

    #[test]
    fn active_mode_filters_banner_and_tracks_inactive_explicit_entries() {
        let report = ParameterReportBuilder::new()
            .explicit("to", ParameterKind::Parameter, "pgen", ParameterSource::Cli)
            .unwrap()
            .defaulted("from", ParameterKind::Parameter, "plink")
            .unwrap()
            .explicit(
                "input",
                ParameterKind::Input,
                "/data/cohort.roar",
                ParameterSource::Cli,
            )
            .unwrap()
            .explicit(
                "output",
                ParameterKind::Input,
                "/out/pgen_prefix",
                ParameterSource::Cli,
            )
            .unwrap()
            .defaulted("variant_list", ParameterKind::Input, Value::Null)
            .unwrap()
            .defaulted("write_mode", ParameterKind::Parameter, "error-if-exists")
            .unwrap()
            .defaulted("pgen_remote_access", ParameterKind::Parameter, "range")
            .unwrap()
            .explicit(
                "bgen_bits",
                ParameterKind::Parameter,
                16,
                ParameterSource::Cli,
            )
            .unwrap()
            .build()
            .unwrap()
            .with_active_mode(
                "roar -> pgen export",
                ["to", "input", "output", "variant_list", "write_mode"],
            )
            .unwrap();

        let banner = report.format_active_banner("convert", Some("run-1"));
        assert_eq!(
            banner,
            "\
convert parameters (run_id=run-1):
  mode: roar -> pgen export
  Options in effect:
    input: /data/cohort.roar [explicit cli]
    output: /out/pgen_prefix [explicit cli]
    to: pgen [explicit cli]
  Active defaults:
    write_mode: error-if-exists [default]"
        );
        assert!(!banner.contains("pgen_remote_access"), "{banner}");
        assert!(!banner.contains("from:"), "{banner}");
        assert!(!banner.contains("variant_list"), "{banner}");

        let inactive: Vec<&str> = report
            .inactive_explicit_entries()
            .iter()
            .map(|e| e.name())
            .collect();
        assert_eq!(inactive, ["bgen_bits"]);
    }

    #[test]
    fn with_active_mode_rejects_unknown_entry_name() {
        let err = sample()
            .with_active_mode("test", ["block_size", "not_a_field"])
            .unwrap_err();
        assert_eq!(
            err,
            ParameterReportError::UnknownName("not_a_field".to_string())
        );
    }
}
