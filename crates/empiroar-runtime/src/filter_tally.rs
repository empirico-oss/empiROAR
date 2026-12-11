//! PLINK-style single-line filter accounting (`"N variants loaded; a excluded by X; R remaining"`).

use std::fmt;

/// Ordered filter exclusion tally for a cohort or variant stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilterTally {
    unit: String,
    initial: usize,
    steps: Vec<(String, usize)>,
    remaining: Option<usize>,
}

impl FilterTally {
    /// Start a tally over `initial` items of `unit` (e.g. `"variants"`, `"samples"`).
    pub fn new(unit: impl Into<String>, initial: usize) -> Self {
        Self {
            unit: unit.into(),
            initial,
            steps: Vec::new(),
            remaining: None,
        }
    }

    /// Record `count` items excluded by `reason`. Zero-count steps are omitted from display.
    pub fn excluded(mut self, reason: impl Into<String>, count: usize) -> Self {
        if count > 0 {
            self.steps.push((reason.into(), count));
        }
        self
    }

    /// Override the final remaining count when steps are not mutually exclusive or
    /// when a downstream total is authoritative.
    pub fn with_remaining(mut self, remaining: usize) -> Self {
        self.remaining = Some(remaining);
        self
    }

    /// Items remaining after all recorded exclusions (saturating at 0).
    pub fn remaining_count(&self) -> usize {
        self.remaining.unwrap_or_else(|| {
            let excluded_sum: usize = self.steps.iter().map(|(_, count)| *count).sum();
            self.initial.saturating_sub(excluded_sum)
        })
    }

    pub fn initial_count(&self) -> usize {
        self.initial
    }

    pub fn steps(&self) -> &[(String, usize)] {
        &self.steps
    }
}

impl fmt::Display for FilterTally {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let remaining = self.remaining_count();
        if self.steps.is_empty() {
            if remaining == self.initial {
                write!(f, "{} {} loaded", self.initial, self.unit)
            } else {
                write!(
                    f,
                    "{} {} loaded; {} remaining",
                    self.initial, self.unit, remaining
                )
            }
        } else {
            let breakdown: Vec<String> = self
                .steps
                .iter()
                .map(|(reason, count)| format!("{count} excluded by {reason}"))
                .collect();
            write!(
                f,
                "{} {} loaded; {}; {} remaining",
                self.initial,
                self.unit,
                breakdown.join(", "),
                remaining
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_exclusions_formats_compactly() {
        let tally = FilterTally::new("samples", 5000);
        assert_eq!(tally.to_string(), "5000 samples loaded");
    }

    #[test]
    fn active_exclusions_format_plink_style_chain() {
        let tally = FilterTally::new("variants", 572_245)
            .excluded("--variant-list", 556_281)
            .excluded("--min-maf", 0)
            .excluded("--max-missing", 964);
        assert_eq!(
            tally.to_string(),
            "572245 variants loaded; 556281 excluded by --variant-list, 964 excluded by --max-missing; 15000 remaining"
        );
    }

    #[test]
    fn explicit_remaining_overrides_saturating_subtraction() {
        let tally = FilterTally::new("variants", 100)
            .excluded("--min-maf", 20)
            .with_remaining(85);
        assert_eq!(tally.remaining_count(), 85);
        assert_eq!(
            tally.to_string(),
            "100 variants loaded; 20 excluded by --min-maf; 85 remaining"
        );
    }
}
