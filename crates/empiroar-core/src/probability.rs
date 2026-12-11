//! Range validation for probability-valued knobs.
//!
//! # Why this is one place and not several
//!
//! Two ranges appear across the CLI and the Python config surfaces, and the
//! distinction between them is a real domain rule rather than a stylistic choice:
//!
//! - A p-value **floor** (`--output-min-p`) must reject `1.0`. A floor of 1.0 would
//!   clamp every p-value to significance.
//! - A **gate or screen threshold** must accept `1.0`. Every non-degenerate statistic
//!   is strictly below 1.0, so a threshold of 1.0 declines only an exactly-null one —
//!   which is how a candidate threshold's real-data loss gets measured before it is
//!   switched on.
//!
//! That rule is written out once rather than once per surface: the clap `value_parser`s in
//! `empiroar`'s CLI args, and again by hand in `pyo3-empiroar`'s config constructors.
//! Two independent encodings of the same rule drift, and the drift is nasty — a
//! Python caller is told a value is acceptable, then the same value is refused deeper
//! in the run by the other encoding.
//!
//! # Why `empiroar-core` and not the analysis crate
//!
//! These knobs belong to several analyses (`gwas`, `pheno-assoc`, and the experimental
//! MR stage), so homing the rule in any one analysis crate would make the others
//! depend on it. For the experimental stage in particular that would drag a prototype
//! crate into non-experimental CLI paths, which is the one arrangement the
//! `empiroar-experimental` boundary exists to prevent. This crate is dependency-free
//! and sits below all of them.

/// Validate a probability in the open interval `(0, 1)`.
///
/// For quantities where `1.0` is meaningless or actively harmful — see the module
/// docs for the p-value-floor case. `name` appears in the error so a caller with
/// several such knobs learns *which* one was wrong rather than that "a probability"
/// was.
pub fn validate_probability_exclusive(name: &str, value: f64) -> Result<f64, String> {
    if !value.is_finite() || value <= 0.0 || value >= 1.0 {
        return Err(format!(
            "{name} must be a finite probability in (0, 1), got {value}"
        ));
    }
    Ok(value)
}

/// Validate a probability in `(0, 1]`.
///
/// A sibling of [`validate_probability_exclusive`] rather than a relaxation of it:
/// accepting `1.0` is the point, and the two must not be collapsed into one function
/// with a flag, because the flag would be set by the caller who most needs the
/// distinction made for them.
pub fn validate_probability_inclusive_upper(name: &str, value: f64) -> Result<f64, String> {
    if !value.is_finite() || value <= 0.0 || value > 1.0 {
        return Err(format!(
            "{name} must be a finite probability in (0, 1], got {value}"
        ));
    }
    Ok(value)
}

/// Parse and validate a probability in `(0, 1)` from a string.
///
/// The clap `value_parser` shape: parse errors and range errors both surface as one
/// `String`, so a flag definition needs no wrapper of its own.
pub fn parse_probability_exclusive(name: &str, raw: &str) -> Result<f64, String> {
    let value = raw
        .parse::<f64>()
        .map_err(|_| format!("invalid float value '{raw}'"))?;
    validate_probability_exclusive(name, value)
}

/// Parse and validate a probability in `(0, 1]` from a string.
pub fn parse_probability_inclusive_upper(name: &str, raw: &str) -> Result<f64, String> {
    let value = raw
        .parse::<f64>()
        .map_err(|_| format!("invalid float value '{raw}'"))?;
    validate_probability_inclusive_upper(name, value)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The whole reason there are two functions: they must disagree on exactly one
    /// value, and agree everywhere else.
    #[test]
    fn the_two_ranges_differ_only_at_one() {
        assert!(validate_probability_exclusive("floor", 1.0).is_err());
        assert_eq!(
            validate_probability_inclusive_upper("threshold", 1.0),
            Ok(1.0)
        );

        for value in [0.5, 1e-300, 0.999_999] {
            assert_eq!(validate_probability_exclusive("floor", value), Ok(value));
            assert_eq!(
                validate_probability_inclusive_upper("threshold", value),
                Ok(value)
            );
        }
    }

    /// Zero, negatives, and non-finite values are refused by both.
    #[test]
    fn both_refuse_non_probabilities() {
        for value in [0.0, -0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.5] {
            assert!(
                validate_probability_exclusive("floor", value).is_err(),
                "exclusive accepted {value}"
            );
            assert!(
                validate_probability_inclusive_upper("threshold", value).is_err(),
                "inclusive accepted {value}"
            );
        }
    }

    /// The knob's name is in the message, because a caller with three thresholds
    /// needs to know which one it was.
    #[test]
    fn the_error_names_the_knob_and_the_value() {
        let err = validate_probability_exclusive("output_min_p", 2.0).expect_err("refused");
        assert!(err.contains("output_min_p"), "{err}");
        assert!(err.contains('2'), "{err}");
    }

    #[test]
    fn a_non_numeric_string_is_reported_as_such() {
        let err = parse_probability_exclusive("output_min_p", "abc").expect_err("refused");
        assert!(err.contains("invalid float value"), "{err}");
        assert!(err.contains("abc"), "{err}");
    }

    #[test]
    fn parsing_applies_the_range_rule() {
        assert!(parse_probability_exclusive("floor", "1.0").is_err());
        assert_eq!(
            parse_probability_inclusive_upper("threshold", "1.0"),
            Ok(1.0)
        );
    }
}
