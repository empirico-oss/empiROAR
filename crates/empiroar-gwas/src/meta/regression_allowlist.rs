//! Which regression types may enter an IVW pool.
//!
//! Inverse-variance weighting treats every usable `(beta, se)` as the same
//! kind of estimate. A Fisher's exact row is not that estimate: its beta is
//! `ln(OR)` and its standard error is recovered after the fact. The default
//! list therefore excludes Fisher's exact and `None`. An operator who wants
//! the historical mix, or a narrower regression set, names the types on the flag.

use crate::entities::RegressionType;

/// Regression types a meta run will weight.
///
/// Decided once at startup. The pivot applies it after the null-headline,
/// cell-count, and MAC gates and before a pooling standard error is resolved,
/// so an excluded type never receives a weight and never increments an SE
/// counter. [`Self::DEFAULT`] is score, SPA, Firth, logistic, and linear.
/// It excludes `FisherExact` and `None`. The const list is the source of
/// truth; `default_excludes_fisher_exact_and_admits_the_regressions` pins it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegressionAllowlist {
    admitted: [bool; RegressionType::COUNT],
}

impl Default for RegressionAllowlist {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl RegressionAllowlist {
    /// Score, SPA, Firth, logistic, and linear. Fisher's exact and `None`
    /// stay out.
    pub const DEFAULT: Self = Self {
        admitted: regression_mask(&[
            RegressionType::ScoreTest,
            RegressionType::SPA,
            RegressionType::FirthRegression,
            RegressionType::LogisticRegression,
            RegressionType::LinearRegression,
        ]),
    };

    /// Every discriminant, including Fisher's exact and `None`. The
    /// historical pool, and the read of a sidecar that omitted the field.
    pub const ALL: Self = Self {
        admitted: [true; RegressionType::COUNT],
    };

    /// Parse comma-separated regression-type labels.
    ///
    /// Empty input is the default list. A repeated label is one entry. An
    /// unknown label is an error that names the token and the known labels.
    pub fn parse(text: &str) -> Result<Self, String> {
        let text = text.trim();
        if text.is_empty() {
            return Ok(Self::DEFAULT);
        }
        let mut admitted = [false; RegressionType::COUNT];
        for token in text.split(',') {
            let token = token.trim();
            if token.is_empty() {
                return Err(unknown_regression_type(""));
            }
            let kind =
                RegressionType::parse_label(token).ok_or_else(|| unknown_regression_type(token))?;
            admitted[kind.index()] = true;
        }
        Ok(Self { admitted })
    }

    /// Canonical comma-joined labels, in enum order.
    #[must_use]
    pub fn as_csv(&self) -> String {
        let mut out = String::new();
        for kind in RegressionType::ALL {
            if self.admits(&kind) {
                if !out.is_empty() {
                    out.push(',');
                }
                out.push_str(kind.label());
            }
        }
        out
    }

    #[inline]
    #[must_use]
    pub fn admits(&self, kind: &RegressionType) -> bool {
        self.admitted[kind.index()]
    }
}

const fn regression_mask(kinds: &[RegressionType]) -> [bool; RegressionType::COUNT] {
    let mut admitted = [false; RegressionType::COUNT];
    let mut i = 0;
    while i < kinds.len() {
        admitted[kinds[i].index()] = true;
        i += 1;
    }
    admitted
}

fn unknown_regression_type(token: &str) -> String {
    let known = RegressionType::ALL
        .iter()
        .map(RegressionType::label)
        .collect::<Vec<_>>()
        .join(", ");
    format!("unknown regression type '{token}'; known types: [{known}]")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_excludes_fisher_exact_and_admits_the_regressions() {
        let list = RegressionAllowlist::DEFAULT;
        assert!(!list.admits(&RegressionType::FisherExact));
        assert!(!list.admits(&RegressionType::None));
        for kind in [
            RegressionType::ScoreTest,
            RegressionType::SPA,
            RegressionType::FirthRegression,
            RegressionType::LogisticRegression,
            RegressionType::LinearRegression,
        ] {
            assert!(list.admits(&kind), "{}", kind.label());
        }
    }

    #[test]
    fn empty_text_is_the_default() {
        assert_eq!(
            RegressionAllowlist::parse("").unwrap(),
            RegressionAllowlist::DEFAULT
        );
        assert_eq!(
            RegressionAllowlist::parse("   ").unwrap(),
            RegressionAllowlist::DEFAULT
        );
    }

    #[test]
    fn a_named_set_is_exactly_those_types() {
        let list = RegressionAllowlist::parse("ScoreTest,FirthRegression").unwrap();
        assert!(list.admits(&RegressionType::ScoreTest));
        assert!(list.admits(&RegressionType::FirthRegression));
        assert!(!list.admits(&RegressionType::SPA));
        assert!(!list.admits(&RegressionType::FisherExact));
        assert_eq!(list.as_csv(), "FirthRegression,ScoreTest");
        assert_eq!(
            RegressionAllowlist::DEFAULT.as_csv(),
            "LogisticRegression,FirthRegression,ScoreTest,SPA,LinearRegression"
        );
    }

    #[test]
    fn a_repeated_label_is_one_entry() {
        let list = RegressionAllowlist::parse("ScoreTest,ScoreTest").unwrap();
        assert_eq!(list.as_csv(), "ScoreTest");
    }

    #[test]
    fn an_empty_token_is_an_error() {
        for text in ["ScoreTest,", "ScoreTest,,FirthRegression", ",ScoreTest"] {
            let error = RegressionAllowlist::parse(text).unwrap_err();
            assert!(
                error.contains("unknown regression type ''"),
                "{text}: {error}"
            );
        }
    }

    #[test]
    fn an_unknown_label_names_the_token_and_the_known_types() {
        let error = RegressionAllowlist::parse("ScoreTest,NotAType").unwrap_err();
        assert!(error.contains("NotAType"), "{error}");
        assert!(error.contains("FisherExact"), "{error}");
        assert!(error.contains("ScoreTest"), "{error}");
    }

    #[test]
    fn all_includes_fisher_exact() {
        assert!(RegressionAllowlist::ALL.admits(&RegressionType::FisherExact));
        assert!(RegressionAllowlist::ALL.admits(&RegressionType::None));
        assert_eq!(
            RegressionAllowlist::ALL.as_csv(),
            "LogisticRegression,FirthRegression,ScoreTest,SPA,FisherExact,LinearRegression,None"
        );
        assert!(RegressionAllowlist::parse(
            "FisherExact,ScoreTest,SPA,FirthRegression,LogisticRegression,LinearRegression,None"
        )
        .unwrap()
        .admits(&RegressionType::FisherExact));
    }
}
