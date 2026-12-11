//! Partition-value validation and Hive null-sentinel encoding.
//!
//! This module is the single source of truth for how partition **values** are
//! validated and how a missing/null value is represented on disk in Hive-style
//! partitioned output. It is deliberately dependency-free and pure-logic so it
//! can run on the per-record GWAS write path without pulling in heavier crates.
//!
//! Two locked decisions live here:
//!
//! - **Charset (reject-on-invalid).** A partition value may only contain the
//!   ASCII characters `[A-Za-z0-9._-]`. Empty and non-ASCII values are invalid.
//!   Values are *never* rewritten/escaped — an out-of-charset value is a hard
//!   error ([`validate_partition_value`]). Because we never escape, the on-disk
//!   segment is an exact, lossless representation of the value and needs no
//!   decode step when parsing back.
//! - **Null sentinel.** A null/absent value is rendered as the literal
//!   [`HIVE_DEFAULT_PARTITION`] segment value, matching the Hive/Spark
//!   convention. The sentinel itself is within the allowed charset, so it
//!   passes [`validate_partition_value`]; parsers map it back to
//!   [`PartitionValue::Null`] so a real value is always distinguishable from a
//!   null marker.
//!
//! Column-name identifiers live in [`crate::partition_columns`]; chromosome
//! canonical-form logic is intentionally *not* here.

use std::fmt;

/// Sentinel segment value used to represent a null / absent partition value,
/// matching the Hive/Spark `__HIVE_DEFAULT_PARTITION__` convention.
pub const HIVE_DEFAULT_PARTITION: &str = "__HIVE_DEFAULT_PARTITION__";

/// The allowed partition-value characters, as a human-readable string for use
/// in error messages.
const ALLOWED_CHARSET_DESC: &str = "A-Za-z0-9._-";

/// Error returned when a partition value or segment is malformed.
///
/// The variants are distinct so callers can react differently (e.g. an empty
/// value is a distinct programming/data error from an out-of-charset value),
/// and every message names the offending input so failures are actionable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PartitionValueError {
    /// The partition value was the empty string.
    Empty,
    /// The partition value contained a character outside `[A-Za-z0-9._-]`.
    DisallowedChar {
        /// The offending value, echoed back for an actionable message.
        value: String,
        /// The first disallowed character encountered.
        ch: char,
    },
    /// A segment passed to [`parse_partition_segment`] had no `=` delimiter.
    MissingDelimiter {
        /// The offending segment, echoed back for an actionable message.
        segment: String,
    },
    /// A concrete value equal to the reserved null sentinel
    /// ([`HIVE_DEFAULT_PARTITION`]) was passed to a builder. The sentinel is
    /// reserved for the null path; a real value equal to it would round-trip to
    /// [`PartitionValue::Null`] and lose information.
    ReservedValue {
        /// The reserved sentinel value, echoed back for an actionable message.
        value: String,
    },
}

impl fmt::Display for PartitionValueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "partition value must not be empty"),
            Self::DisallowedChar { value, ch } => write!(
                f,
                "partition value {value:?} contains disallowed character {ch:?} (allowed: {ALLOWED_CHARSET_DESC})"
            ),
            Self::MissingDelimiter { segment } => write!(
                f,
                "partition segment {segment:?} is missing a '=' delimiter (expected 'column=value')"
            ),
            Self::ReservedValue { value } => write!(
                f,
                "partition value {value:?} is reserved as the null sentinel and cannot be used as a concrete value"
            ),
        }
    }
}

impl std::error::Error for PartitionValueError {}

/// A parsed partition value, distinguishing a real value from the null marker.
///
/// Parsing [`HIVE_DEFAULT_PARTITION`] yields [`PartitionValue::Null`]; any other
/// (charset-valid) value yields [`PartitionValue::Value`] borrowing directly
/// from the input segment (no allocation, no decode).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartitionValue<'a> {
    /// A concrete, charset-valid partition value.
    Value(&'a str),
    /// The null / absent marker (on disk: [`HIVE_DEFAULT_PARTITION`]).
    Null,
}

/// Returns `true` if `c` is allowed in a partition value (`[A-Za-z0-9._-]`).
pub fn is_allowed_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-')
}

/// Validates that `value` is a legal partition value.
///
/// A legal value is non-empty and contains only `[A-Za-z0-9._-]` (ASCII). The
/// success path is allocation-free: it iterates the value in place and returns
/// without constructing any owned data. Allocation only happens on the error
/// path, when the offending value is captured for the message.
///
/// # Errors
///
/// Returns [`PartitionValueError::Empty`] for an empty value, or
/// [`PartitionValueError::DisallowedChar`] naming the first out-of-charset
/// character otherwise.
pub fn validate_partition_value(value: &str) -> Result<(), PartitionValueError> {
    if value.is_empty() {
        return Err(PartitionValueError::Empty);
    }
    // Allocation-free success path: iterate chars in place, only building an
    // owned String (for the message) on the error path.
    for ch in value.chars() {
        if !is_allowed_char(ch) {
            return Err(PartitionValueError::DisallowedChar {
                value: value.to_owned(),
                ch,
            });
        }
    }
    Ok(())
}

/// Builds a `column=value` Hive partition segment, validating `value` first.
///
/// A concrete `value` equal to [`HIVE_DEFAULT_PARTITION`] is rejected
/// ([`PartitionValueError::ReservedValue`]): the sentinel is reserved for the
/// null path (via [`build_partition_segment_opt`] with `None`), so that
/// build→parse is a total lossless round-trip for every value this builder
/// accepts. Use `build_partition_segment_opt(column, None)` to emit a null.
///
/// # Errors
///
/// Propagates any [`PartitionValueError`] from [`validate_partition_value`], or
/// returns [`PartitionValueError::ReservedValue`] if `value` equals the null
/// sentinel; an invalid value is never silently rewritten.
pub fn build_partition_segment(column: &str, value: &str) -> Result<String, PartitionValueError> {
    validate_partition_value(value)?;
    if value == HIVE_DEFAULT_PARTITION {
        return Err(PartitionValueError::ReservedValue {
            value: value.to_owned(),
        });
    }
    Ok(format!("{column}={value}"))
}

/// Builds a `column=value` segment, mapping `None` to the null sentinel.
///
/// This is the null-aware builder: pass `Some(v)` for a concrete value (which is
/// validated) or `None` for a null value, which renders
/// [`HIVE_DEFAULT_PARTITION`]. Callers that already hold a value can use
/// [`build_partition_segment`] directly.
///
/// # Errors
///
/// Propagates any [`PartitionValueError`] from validating `Some(v)`.
pub fn build_partition_segment_opt(
    column: &str,
    value: Option<&str>,
) -> Result<String, PartitionValueError> {
    match value {
        Some(v) => build_partition_segment(column, v),
        None => Ok(format!("{column}={HIVE_DEFAULT_PARTITION}")),
    }
}

/// Parses a `column=value` segment into its column and [`PartitionValue`].
///
/// Splits on the **first** `=`, validates the value against the charset, and
/// maps the [`HIVE_DEFAULT_PARTITION`] sentinel back to [`PartitionValue::Null`].
/// Because values are never escaped, this is an exact, lossless inverse of the
/// builders — `parse_partition_segment(&build_partition_segment(c, v)?)` recovers
/// `(c, PartitionValue::Value(v))` for every `v` the builder accepts (the builder
/// reserves the sentinel value, so no accepted `v` parses back to `Null`). The
/// column name is returned verbatim and is **not** charset-validated (column
/// identifiers are internal constants).
///
/// # Errors
///
/// Returns [`PartitionValueError::MissingDelimiter`] if there is no `=`, or a
/// [`PartitionValueError`] from [`validate_partition_value`] if the value is
/// out of charset.
pub fn parse_partition_segment(
    segment: &str,
) -> Result<(&str, PartitionValue<'_>), PartitionValueError> {
    let (column, value) =
        segment
            .split_once('=')
            .ok_or_else(|| PartitionValueError::MissingDelimiter {
                segment: segment.to_owned(),
            })?;
    validate_partition_value(value)?;
    let parsed = if value == HIVE_DEFAULT_PARTITION {
        PartitionValue::Null
    } else {
        PartitionValue::Value(value)
    };
    Ok((column, parsed))
}

#[cfg(test)]
mod tests {
    use super::*;

    // ----- validate_partition_value: accepted values -----

    #[test]
    fn validate_accepts_representative_values() {
        for value in [
            "all_samples",
            "EUR",
            "PHENO_1",
            "PHENO_1_20260316",
            "chr1",
            "1",
            "250.2",
            "a",
        ] {
            assert!(
                validate_partition_value(value).is_ok(),
                "expected {value:?} to be accepted"
            );
        }
    }

    #[test]
    fn validate_accepts_value_using_every_allowed_class() {
        // upper, lower, digit, dot, underscore, hyphen
        assert!(validate_partition_value("aZ9._-").is_ok());
    }

    #[test]
    fn validate_accepts_hive_default_partition_sentinel() {
        assert!(validate_partition_value(HIVE_DEFAULT_PARTITION).is_ok());
    }

    // ----- validate_partition_value: rejected values, one case per class -----

    #[test]
    fn validate_rejects_empty_with_distinct_variant() {
        assert_eq!(
            validate_partition_value(""),
            Err(PartitionValueError::Empty)
        );
    }

    #[test]
    fn validate_rejects_forward_slash() {
        assert_disallowed(validate_partition_value("foo/bar"), "foo/bar", '/');
    }

    #[test]
    fn validate_rejects_equals_sign() {
        assert_disallowed(validate_partition_value("a=b"), "a=b", '=');
    }

    #[test]
    fn validate_rejects_colon() {
        assert_disallowed(validate_partition_value("a:b"), "a:b", ':');
    }

    #[test]
    fn validate_rejects_space() {
        assert_disallowed(validate_partition_value("a b"), "a b", ' ');
    }

    #[test]
    fn validate_rejects_percent() {
        assert_disallowed(validate_partition_value("a%b"), "a%b", '%');
    }

    #[test]
    fn validate_rejects_newline_control_char() {
        assert_disallowed(validate_partition_value("a\nb"), "a\nb", '\n');
    }

    #[test]
    fn validate_rejects_tab_control_char() {
        assert_disallowed(validate_partition_value("a\tb"), "a\tb", '\t');
    }

    #[test]
    fn validate_rejects_non_ascii_accented_char() {
        assert_disallowed(validate_partition_value("café"), "café", 'é');
    }

    #[test]
    fn validate_rejects_non_ascii_symbol() {
        assert_disallowed(validate_partition_value("a€b"), "a€b", '€');
    }

    // ----- error messages are actionable -----

    #[test]
    fn disallowed_char_message_names_value_char_and_charset() {
        let err = validate_partition_value("foo/bar").unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("foo/bar"),
            "message should name the value: {msg}"
        );
        assert!(msg.contains('/'), "message should name the char: {msg}");
        assert!(
            msg.contains("A-Za-z0-9._-"),
            "message should list the allowed charset: {msg}"
        );
    }

    #[test]
    fn empty_message_is_distinct_and_mentions_empty() {
        let msg = PartitionValueError::Empty.to_string();
        assert!(msg.to_lowercase().contains("empty"), "message: {msg}");
    }

    // ----- is_allowed_char -----

    #[test]
    fn is_allowed_char_matches_charset() {
        for c in ['A', 'z', '0', '9', '.', '_', '-'] {
            assert!(is_allowed_char(c), "{c:?} should be allowed");
        }
        for c in ['/', '=', ':', ' ', '%', '\n', 'é', '€'] {
            assert!(!is_allowed_char(c), "{c:?} should be disallowed");
        }
    }

    // ----- build_partition_segment -----

    #[test]
    fn build_segment_formats_column_equals_value() {
        assert_eq!(
            build_partition_segment("sample_set_id", "EUR").unwrap(),
            "sample_set_id=EUR"
        );
    }

    #[test]
    fn build_segment_rejects_invalid_value_without_rewriting() {
        assert_disallowed(
            build_partition_segment("sample_set_id", "a/b").map(|_| ()),
            "a/b",
            '/',
        );
    }

    /// Every disallowed-character class (`/`, `:`, space, `%`, tab, NUL) is
    /// rejected at the write-time segment builder. Per-class coverage also
    /// lives above (`is_allowed_char_matches_charset`,
    /// `build_segment_rejects_invalid_value_without_rewriting`) and the
    /// config-boundary equivalent lives in the GWAS run's partition validation
    /// tests. This test pins the full set in one place against the write
    /// primitive itself.
    #[test]
    fn build_segment_rejects_every_disallowed_char() {
        for bad in ["a/b", "a:b", "a b", "a%b", "a\tb", "a\0b"] {
            assert!(
                build_partition_segment("sample_set_id", bad).is_err(),
                "expected {bad:?} to be rejected at write time",
            );
        }
    }

    #[test]
    fn build_segment_opt_some_matches_plain_build() {
        assert_eq!(
            build_partition_segment_opt("sample_set_id", Some("EUR")).unwrap(),
            "sample_set_id=EUR"
        );
    }

    #[test]
    fn build_segment_opt_none_renders_sentinel() {
        assert_eq!(
            build_partition_segment_opt("sample_set_id", None).unwrap(),
            "sample_set_id=__HIVE_DEFAULT_PARTITION__"
        );
    }

    #[test]
    fn build_segment_opt_some_invalid_returns_err() {
        assert!(build_partition_segment_opt("sample_set_id", Some("a b")).is_err());
    }

    #[test]
    fn build_segment_rejects_concrete_value_equal_to_sentinel() {
        // A concrete value equal to the reserved sentinel would round-trip to
        // Null (not Value), breaking the lossless guarantee. The builder rejects
        // it so the sentinel is reserved exclusively for the null path.
        let err = build_partition_segment("sample_set_id", HIVE_DEFAULT_PARTITION).unwrap_err();
        assert!(matches!(err, PartitionValueError::ReservedValue { .. }));
        assert!(err.to_string().contains(HIVE_DEFAULT_PARTITION));
    }

    #[test]
    fn build_segment_opt_some_sentinel_returns_err() {
        assert!(matches!(
            build_partition_segment_opt("sample_set_id", Some(HIVE_DEFAULT_PARTITION)),
            Err(PartitionValueError::ReservedValue { .. })
        ));
    }

    #[test]
    fn build_segment_opt_none_still_renders_sentinel() {
        // The reservation must not block the intended null path.
        assert_eq!(
            build_partition_segment_opt("sample_set_id", None).unwrap(),
            "sample_set_id=__HIVE_DEFAULT_PARTITION__"
        );
    }

    #[test]
    fn validate_still_accepts_sentinel_so_parse_round_trips() {
        // validate must keep accepting the sentinel (the parser relies on it);
        // only the *builder* reserves it against concrete values.
        assert!(validate_partition_value(HIVE_DEFAULT_PARTITION).is_ok());
    }

    // ----- parse_partition_segment -----

    #[test]
    fn parse_recovers_column_and_value() {
        let (col, value) = parse_partition_segment("sample_set_id=EUR").unwrap();
        assert_eq!(col, "sample_set_id");
        assert_eq!(value, PartitionValue::Value("EUR"));
    }

    #[test]
    fn parse_maps_sentinel_to_null() {
        let (col, value) =
            parse_partition_segment("sample_set_id=__HIVE_DEFAULT_PARTITION__").unwrap();
        assert_eq!(col, "sample_set_id");
        assert_eq!(value, PartitionValue::Null);
    }

    #[test]
    fn parse_splits_on_first_equals_only() {
        // A '=' in the value is itself disallowed, so a segment with two '='
        // must be rejected (the value part "b=c" contains '=').
        assert_disallowed(parse_partition_segment("a=b=c").map(|_| ()), "b=c", '=');
    }

    #[test]
    fn parse_rejects_missing_delimiter() {
        let err = parse_partition_segment("no_delimiter_here").unwrap_err();
        assert!(matches!(err, PartitionValueError::MissingDelimiter { .. }));
        assert!(err.to_string().contains("no_delimiter_here"));
    }

    #[test]
    fn parse_rejects_disallowed_char_in_value() {
        assert_disallowed(parse_partition_segment("col=a b").map(|_| ()), "a b", ' ');
    }

    // ----- round trips -----

    #[test]
    fn round_trip_recovers_value_exactly() {
        for value in ["all_samples", "PHENO_1_20260316", "chr1", "1", "250.2"] {
            let segment = build_partition_segment("phenotype_id", value).unwrap();
            let (col, parsed) = parse_partition_segment(&segment).unwrap();
            assert_eq!(col, "phenotype_id");
            assert_eq!(parsed, PartitionValue::Value(value));
        }
    }

    #[test]
    fn round_trip_null_recovers_null() {
        let segment = build_partition_segment_opt("chrom", None).unwrap();
        let (col, parsed) = parse_partition_segment(&segment).unwrap();
        assert_eq!(col, "chrom");
        assert_eq!(parsed, PartitionValue::Null);
    }

    /// Asserts a result is `Err(DisallowedChar { value, ch })` with the expected
    /// offending value and character.
    fn assert_disallowed(
        result: Result<(), PartitionValueError>,
        expected_value: &str,
        expected_ch: char,
    ) {
        match result {
            Err(PartitionValueError::DisallowedChar { value, ch }) => {
                assert_eq!(value, expected_value, "offending value");
                assert_eq!(ch, expected_ch, "offending char");
            }
            other => panic!(
                "expected DisallowedChar {{ {expected_value:?}, {expected_ch:?} }}, got {other:?}"
            ),
        }
    }
}
