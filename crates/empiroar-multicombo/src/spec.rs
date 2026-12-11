//! Combo definitions: JSONL parsed and validated before any genotype is read.

mod conditions;
#[cfg(test)]
mod tests;
mod wire;

use std::collections::HashMap;
use std::fmt;
use std::io::BufRead;

use crate::call_set::CallSet;
use crate::variant_key::VariantKey;

/// Every combo of a JSONL file, validated, with shadowed conditions dropped.
#[derive(Debug)]
pub(crate) struct ComboSpec {
    combos: Vec<Combo>,
}

impl ComboSpec {
    /// Parse one combo object per line. Blank lines are skipped. The first
    /// problem is returned with its 1-based line number.
    pub(crate) fn from_jsonl(reader: impl BufRead) -> Result<Self, SpecError> {
        let mut combos = Vec::new();
        let mut first_line_of: HashMap<String, usize> = HashMap::new();
        for (index, line) in reader.lines().enumerate() {
            let line_no = index + 1;
            let text =
                line.map_err(|e| SpecError::at(line_no, format!("cannot read line: {e}")))?;
            if text.trim().is_empty() {
                continue;
            }
            let combo =
                wire::parse_line(&text).map_err(|message| SpecError::at(line_no, message))?;
            if let Some(first) = first_line_of.insert(combo.name.clone(), line_no) {
                return Err(SpecError::at(
                    line_no,
                    format!(
                        "combo name \"{}\" is already defined on line {first}; give each combo a unique name",
                        combo.name
                    ),
                ));
            }
            combos.push(combo);
        }
        if combos.is_empty() {
            return Err(SpecError::Empty);
        }
        Ok(Self { combos })
    }

    pub(crate) fn combos(&self) -> &[Combo] {
        &self.combos
    }

    pub(crate) fn into_combos(self) -> Vec<Combo> {
        self.combos
    }
}

/// Why a combos file was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SpecError {
    Line { line: usize, message: String },
    Empty,
}

impl SpecError {
    fn at(line: usize, message: String) -> Self {
        Self::Line { line, message }
    }
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Line { line, message } => write!(f, "combos line {line}: {message}"),
            Self::Empty => {
                f.write_str("combos file has no combo definitions; write one JSON object per line")
            }
        }
    }
}

impl std::error::Error for SpecError {}

/// One validated combo. Conditions are in priority order, shadowed ones removed.
#[derive(Debug, Clone)]
pub(crate) struct Combo {
    name: String,
    default: Option<ComboValue>,
    conditions: Vec<Condition>,
    dropped: Vec<DroppedCondition>,
    /// Every variant the definition names, dropped conditions included, in
    /// chromosome-then-position order.
    referenced: Vec<VariantKey>,
}

impl Combo {
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn entity_id(&self) -> String {
        format!("combo:{}", self.name)
    }

    /// Lowest component chromosome and the minimum component position on it.
    pub(crate) fn anchor(&self) -> Anchor {
        let first = &self.referenced[0];
        Anchor {
            chrom: first.chrom(),
            position: first.position(),
        }
    }

    /// Component chromosomes in chromosome order.
    pub(crate) fn chromosomes(&self) -> Vec<&'static str> {
        let mut chroms: Vec<&'static str> = self.referenced.iter().map(VariantKey::chrom).collect();
        chroms.dedup();
        chroms
    }

    /// Conditions removed because an earlier condition always matches first.
    pub(crate) fn dropped_conditions(&self) -> &[DroppedCondition] {
        &self.dropped
    }

    pub(crate) fn default_value(&self) -> Option<ComboValue> {
        self.default
    }

    pub(crate) fn conditions(&self) -> &[Condition] {
        &self.conditions
    }

    pub(crate) fn referenced(&self) -> &[VariantKey] {
        &self.referenced
    }
}

/// Where a combo row is stored: its partition chromosome and position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Anchor {
    pub(crate) chrom: &'static str,
    pub(crate) position: u32,
}

/// A shadowed condition, by 1-based position in the definition as written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DroppedCondition {
    pub(crate) condition: u32,
    pub(crate) shadowed_by: u32,
}

/// A combo output value: 0, 1 or 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ComboValue(u8);

impl ComboValue {
    pub(crate) fn new(value: u8) -> Option<Self> {
        (value <= 2).then_some(Self(value))
    }

    pub(crate) fn get(self) -> u8 {
        self.0
    }
}

/// Terms ANDed, at most one per site: one orientation, one call set.
#[derive(Debug, Clone)]
pub(crate) struct Condition {
    pub(crate) value: ComboValue,
    pub(crate) terms: Vec<Term>,
}

#[derive(Debug, Clone)]
pub(crate) struct Term {
    pub(crate) variant: VariantKey,
    pub(crate) calls: CallSet,
}
