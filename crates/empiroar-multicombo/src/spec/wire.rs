//! The JSONL wire shape and its conversion into a [`Combo`].

use std::collections::BTreeSet;

use serde::{Deserialize, Deserializer};
use serde_json::{Number, Value};

use super::conditions::{normalize, prune_shadowed};
use super::{Combo, ComboValue};
use crate::call_set::CallSet;
use crate::variant_key::VariantKey;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireCombo {
    #[serde(rename = "type")]
    kind: String,
    name: String,
    /// Outer `None`: key missing. `Some(None)`: explicit null.
    #[serde(default, deserialize_with = "present")]
    default_value: Option<Option<Number>>,
    output_type: Option<String>,
    conditions: Vec<WireCondition>,
    phased: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireCondition {
    output_value: Number,
    variant_calls: Vec<WireTerm>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireTerm {
    variant: String,
    call: Value,
}

fn present<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Option<Number>>, D::Error> {
    Option::<Number>::deserialize(d).map(Some)
}

/// Parse and validate one JSONL line. The error explains the fix.
pub(super) fn parse_line(text: &str) -> Result<Combo, String> {
    let wire: WireCombo = serde_json::from_str(text).map_err(|e| {
        format!(
            "{} (column {}). Each line is one JSON object with keys type, name, \
             default_value and conditions, and optionally output_type and phased",
            without_location(&e),
            e.column()
        )
    })?;
    wire.into_combo()
}

/// serde_json's message without its " at line 1 column N" suffix, which
/// counts lines within the one line being parsed.
fn without_location(error: &serde_json::Error) -> String {
    let message = error.to_string();
    let suffix = format!(" at line {} column {}", error.line(), error.column());
    message
        .strip_suffix(&suffix)
        .map_or_else(|| message.clone(), str::to_string)
}

impl WireCombo {
    fn into_combo(self) -> Result<Combo, String> {
        if self.kind != "multicombo" {
            return Err(format!(
                "type must be \"multicombo\", got \"{}\"",
                self.kind
            ));
        }
        validate_name(&self.name)?;
        let default = self.default_value()?;
        self.validate_output_type()?;
        if self.phased == Some(true) {
            return Err(format!(
                "combo \"{}\": phased: true is not supported because ROAR stores unphased \
                 hard calls; remove phased",
                self.name
            ));
        }
        if self.conditions.is_empty() {
            return Err(format!(
                "combo \"{}\" has no conditions; add at least one (default_value covers samples \
                 that match none)",
                self.name
            ));
        }
        let conditions = self
            .conditions
            .into_iter()
            .enumerate()
            .map(|(index, condition)| condition.into_condition(index + 1))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("combo \"{}\": {e}", self.name))?;
        let referenced: BTreeSet<VariantKey> = conditions
            .iter()
            .flat_map(|c| c.terms.iter().map(|t| t.variant.clone()))
            .collect();
        let (conditions, dropped) = prune_shadowed(conditions);
        Ok(Combo {
            name: self.name,
            default,
            conditions,
            dropped,
            referenced: referenced.into_iter().collect(),
        })
    }

    fn default_value(&self) -> Result<Option<ComboValue>, String> {
        match &self.default_value {
            None => Err(format!(
                "combo \"{}\" has no default_value; it is required. Add \"default_value\": 0 \
                 (or 1, 2, or null to make unmatched samples missing)",
                self.name
            )),
            Some(None) => Ok(None),
            Some(Some(n)) => value_of(n)
                .map(Some)
                .ok_or_else(|| format!("default_value must be 0, 1, 2 or null; got {n}")),
        }
    }

    fn validate_output_type(&self) -> Result<(), String> {
        match self.output_type.as_deref() {
            None | Some("int") => Ok(()),
            Some("float") => Err(format!(
                "combo \"{}\": output_type \"float\" is not supported because a ROAR row \
                 stores only 0, 1, 2 or null; remove output_type or set it to \"int\"",
                self.name
            )),
            Some(other) => Err(format!(
                "combo \"{}\": output_type must be \"int\", got \"{other}\"",
                self.name
            )),
        }
    }
}

impl WireCondition {
    fn into_condition(self, index: usize) -> Result<super::Condition, String> {
        let value = value_of(&self.output_value).ok_or_else(|| {
            format!(
                "condition {index}: output_value must be 0, 1 or 2; got {}",
                self.output_value
            )
        })?;
        if self.variant_calls.is_empty() {
            return Err(format!(
                "condition {index} has no variant_calls; add at least one {{\"variant\": ..., \"call\": ...}}"
            ));
        }
        let terms = self
            .variant_calls
            .into_iter()
            .map(|term| term.parse())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("condition {index}: {e}"))?;
        normalize(index, value, terms)
    }
}

impl WireTerm {
    fn parse(self) -> Result<(VariantKey, CallSet), String> {
        let variant = VariantKey::parse(&self.variant)?;
        let calls = call_set_of(&self.call).ok_or_else(|| {
            format!(
                "call for {} must be 0, 1, 2 or a non-empty array of them such as [1, 2]; got {}",
                self.variant, self.call
            )
        })?;
        if calls.is_full() {
            return Err(format!(
                "call {calls} for {} accepts every ALT count, so the term is always true; \
                 remove it",
                self.variant
            ));
        }
        Ok((variant, calls))
    }
}

fn validate_name(name: &str) -> Result<(), String> {
    let valid = !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    if valid {
        Ok(())
    } else {
        Err(format!(
            "name \"{name}\" must be non-empty and use only letters, digits, '.', '_' and '-'"
        ))
    }
}

fn value_of(n: &Number) -> Option<ComboValue> {
    n.as_u64()
        .and_then(|v| u8::try_from(v).ok())
        .and_then(ComboValue::new)
}

fn call_of(value: &Value) -> Option<u8> {
    value
        .as_u64()
        .and_then(|v| u8::try_from(v).ok())
        .filter(|&v| v <= 2)
}

fn call_set_of(value: &Value) -> Option<CallSet> {
    match value {
        Value::Array(items) => {
            let calls = items.iter().map(call_of).collect::<Option<Vec<_>>>()?;
            CallSet::from_calls(calls)
        }
        single => CallSet::from_calls([call_of(single)?]),
    }
}
