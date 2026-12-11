//! Canonical chromosome naming for empiroar.
//!
//! Single source of truth for translating any supported chromosome spelling
//! (PLINK numeric `23`/`24`/`26`, bare letter `X`/`Y`/`M`/`MT`, `chr`-prefixed
//! forms, etc.) into one canonical string used throughout the codebase:
//!
//! - `chr1` .. `chr22`
//! - `chrX`  (absorbs `X`, `23`, `chr23`, `chrX`, plus pseudo-autosomal `XY` / `25`)
//! - `chrY`  (absorbs `Y`, `24`, `chr24`)
//! - `chrM`  (absorbs `M`, `MT`, `26`, `chr26`, `chrMT`)
//!
//! Any other input (including `0`, the PLINK "unknown" sentinel, and empty
//! strings) returns `None`. Callers that expect canonical input upstream
//! should treat `None` as a hard error.
//!
//! Performance: canonical branches return `Cow::Borrowed(&'static str)`, so
//! per-variant GWAS / WGR hot loops reading variant IDs from empiroar-produced
//! parquet (always canonical) perform zero heap allocations. Non-canonical
//! inputs (BIM ingestion) borrow the same `&'static str` as well; only an
//! `.into_owned()` by the caller allocates.

use std::borrow::Cow;

pub mod selection;

const CHR1: &str = "chr1";
const CHR2: &str = "chr2";
const CHR3: &str = "chr3";
const CHR4: &str = "chr4";
const CHR5: &str = "chr5";
const CHR6: &str = "chr6";
const CHR7: &str = "chr7";
const CHR8: &str = "chr8";
const CHR9: &str = "chr9";
const CHR10: &str = "chr10";
const CHR11: &str = "chr11";
const CHR12: &str = "chr12";
const CHR13: &str = "chr13";
const CHR14: &str = "chr14";
const CHR15: &str = "chr15";
const CHR16: &str = "chr16";
const CHR17: &str = "chr17";
const CHR18: &str = "chr18";
const CHR19: &str = "chr19";
const CHR20: &str = "chr20";
const CHR21: &str = "chr21";
const CHR22: &str = "chr22";
const CHR_X: &str = "chrX";
const CHR_Y: &str = "chrY";
const CHR_M: &str = "chrM";

/// Sort-key value for the unknown chromosome bucket. Chosen to place unknowns
/// after all supported entries under natural ordering.
pub const UNKNOWN_SORT_KEY: u32 = 99;

/// Map an arbitrary chromosome spelling to canonical form.
///
/// Returns `Cow::Borrowed(&'static str)` in every canonical branch, so
/// successful calls never allocate. `None` indicates an unrecognised value.
pub fn canonical(raw: &str) -> Option<Cow<'static, str>> {
    let stripped = raw.strip_prefix("chr").unwrap_or(raw);
    let chrom = match stripped {
        "1" => CHR1,
        "2" => CHR2,
        "3" => CHR3,
        "4" => CHR4,
        "5" => CHR5,
        "6" => CHR6,
        "7" => CHR7,
        "8" => CHR8,
        "9" => CHR9,
        "10" => CHR10,
        "11" => CHR11,
        "12" => CHR12,
        "13" => CHR13,
        "14" => CHR14,
        "15" => CHR15,
        "16" => CHR16,
        "17" => CHR17,
        "18" => CHR18,
        "19" => CHR19,
        "20" => CHR20,
        "21" => CHR21,
        "22" => CHR22,
        "X" | "23" => CHR_X,
        "Y" | "24" => CHR_Y,
        "XY" | "25" => CHR_X,
        "M" | "MT" | "26" => CHR_M,
        _ => return None,
    };
    Some(Cow::Borrowed(chrom))
}

/// `raw` in canonical spelling, or as given when it has none, so two
/// spellings of one chromosome compare equal and an unknown name still
/// compares to itself. Allocates nothing.
pub fn canonical_or_given(raw: &str) -> Cow<'_, str> {
    canonical(raw).unwrap_or(Cow::Borrowed(raw))
}

/// Extract the canonical chromosome from a variant ID of the form
/// `chrom:pos:ref:alt` (or any other colon-delimited form whose first token
/// is a chromosome spelling).
#[inline]
pub fn from_variant_id(variant_id: &str) -> Option<Cow<'static, str>> {
    variant_id.split(':').next().and_then(canonical)
}

/// Error returned by [`validate_canonical`] when a chromosome value is not
/// already in canonical form at a partition-write boundary.
///
/// Distinguishes an unrecognised chromosome ([`Unknown`](Self::Unknown)) from a
/// recognised-but-non-canonical spelling ([`NonCanonical`](Self::NonCanonical),
/// e.g. `1`, `X`, `chr23`) so callers can surface an actionable message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CanonicalChromError {
    /// The value is a recognised chromosome but spelled non-canonically.
    /// `expected` holds the canonical form it would collapse to.
    NonCanonical { value: String, expected: String },
    /// The value is not a recognised chromosome at all.
    Unknown { value: String },
}

impl std::fmt::Display for CanonicalChromError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CanonicalChromError::NonCanonical { value, expected } => write!(
                f,
                "Non-canonical chromosome partition value '{value}': expected canonical form '{expected}'. \
                 Chromosome values must be canonical (e.g. 'chr1', 'chrX') at the write boundary."
            ),
            CanonicalChromError::Unknown { value } => write!(
                f,
                "Unknown chromosome partition value '{value}': not a recognised chromosome. \
                 Chromosome values must be canonical (e.g. 'chr1', 'chrX') at the write boundary."
            ),
        }
    }
}

impl std::error::Error for CanonicalChromError {}

/// Enforces that `value` is already in canonical chromosome form.
///
/// A value `c` is canonical iff [`canonical`]`(c)` returns `Some(c)` — i.e. it
/// is a recognised chromosome *and* already spelled in the `chrN`/`chrX`
/// canonical form. Rejects both unknown chroms ([`canonical`] returns `None`)
/// and recognised-but-non-canonical spellings (`1`, `X`, `chr23`) that would
/// canonicalize to a *different* string.
///
/// This is the single source of truth for the "reject, never rewrite" canonical
/// gate enforced at every partition-write boundary (GWAS and WGR), guaranteeing
/// a Hive reader never sees a mix of int-looking (`chrom=1`) and string
/// (`chrom=chr1`) directories.
pub fn validate_canonical(value: &str) -> Result<(), CanonicalChromError> {
    match canonical(value) {
        Some(canon) if canon.as_ref() == value => Ok(()),
        Some(canon) => Err(CanonicalChromError::NonCanonical {
            value: value.to_owned(),
            expected: canon.into_owned(),
        }),
        None => Err(CanonicalChromError::Unknown {
            value: value.to_owned(),
        }),
    }
}

/// First unrecognised chromosome token in a user request.
///
/// `token` is the trimmed spelling. Empty and whitespace-only tokens are
/// dropped before this error is produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownChromosomeToken {
    token: String,
}

impl std::fmt::Display for UnknownChromosomeToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let token = &self.token;
        write!(
            f,
            "Unknown chromosome '{token}'. Accepted spellings: 1-22, X, Y, XY, M, MT, and PLINK codes 23-26 (XY and 25 map to chrX), each with or without a 'chr' prefix."
        )
    }
}

impl std::error::Error for UnknownChromosomeToken {}

/// Canonicalize user-requested chromosome tokens.
///
/// Trims each token, drops empty tokens, maps the rest through [`canonical`],
/// and de-duplicates in first-seen order. The error names the first token
/// [`canonical`] does not recognise.
pub(crate) fn canonicalize_requested<'a>(
    tokens: impl IntoIterator<Item = &'a str>,
) -> Result<Vec<String>, UnknownChromosomeToken> {
    let mut canonical_tokens = Vec::new();
    for token in tokens {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some(canon) = canonical(trimmed) else {
            return Err(UnknownChromosomeToken {
                token: trimmed.to_owned(),
            });
        };
        let canon = canon.into_owned();
        if !canonical_tokens.contains(&canon) {
            canonical_tokens.push(canon);
        }
    }
    Ok(canonical_tokens)
}

/// Compare two chromosome strings using natural sort order, then lexicographic tie-break.
pub fn compare(chrom_a: &str, chrom_b: &str) -> std::cmp::Ordering {
    sort_key(chrom_a)
        .cmp(&sort_key(chrom_b))
        .then_with(|| chrom_a.cmp(chrom_b))
}

/// Natural sort ordering key for a canonical chromosome string.
///
/// `chr1`..`chr22` map to 1..22, `chrX` -> 23, `chrY` -> 24, `chrM` -> 25.
/// Any other input (including non-canonical spellings) maps to
/// [`UNKNOWN_SORT_KEY`] so unknowns sort to the end.
pub fn sort_key(chrom: &str) -> u32 {
    let stripped = chrom.strip_prefix("chr").unwrap_or(chrom);
    match stripped {
        "1" => 1,
        "2" => 2,
        "3" => 3,
        "4" => 4,
        "5" => 5,
        "6" => 6,
        "7" => 7,
        "8" => 8,
        "9" => 9,
        "10" => 10,
        "11" => 11,
        "12" => 12,
        "13" => 13,
        "14" => 14,
        "15" => 15,
        "16" => 16,
        "17" => 17,
        "18" => 18,
        "19" => 19,
        "20" => 20,
        "21" => 21,
        "22" => 22,
        "X" | "23" => 23,
        "Y" | "24" => 24,
        "XY" | "25" => 23,
        "M" | "MT" | "26" => 25,
        _ => UNKNOWN_SORT_KEY,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_autosomes_round_trip() {
        for n in 1..=22u32 {
            let bare = n.to_string();
            let prefixed = format!("chr{}", n);
            let expected = format!("chr{}", n);
            assert_eq!(canonical(&bare).as_deref(), Some(expected.as_str()));
            assert_eq!(canonical(&prefixed).as_deref(), Some(expected.as_str()));
        }
    }

    #[test]
    fn canonical_sex_and_mito() {
        for input in ["X", "23", "chrX", "chr23"] {
            assert_eq!(canonical(input).as_deref(), Some("chrX"), "input={input}");
        }
        for input in ["Y", "24", "chrY", "chr24"] {
            assert_eq!(canonical(input).as_deref(), Some("chrY"), "input={input}");
        }
        for input in ["M", "MT", "26", "chrM", "chrMT", "chr26"] {
            assert_eq!(canonical(input).as_deref(), Some("chrM"), "input={input}");
        }
    }

    #[test]
    fn canonical_par_collapses_to_x() {
        for input in ["XY", "25", "chrXY", "chr25"] {
            assert_eq!(canonical(input).as_deref(), Some("chrX"), "input={input}");
        }
    }

    #[test]
    fn canonical_or_given_canonicalizes_known_and_keeps_unknown() {
        for (raw, expected) in [
            ("1", "chr1"),
            ("chrX", "chrX"),
            ("XY", "chrX"),
            ("25", "chrX"),
            ("MT", "chrM"),
            ("chrMT", "chrM"),
        ] {
            assert_eq!(canonical_or_given(raw), expected, "{raw}");
        }
        for unknown in ["chrUn", "scaffold_7", ""] {
            let given = canonical_or_given(unknown);
            assert_eq!(given, unknown);
            assert!(
                matches!(&given, Cow::Borrowed(s) if std::ptr::eq(*s, unknown)),
                "{unknown:?} must pass through borrowed, without allocating"
            );
        }
        assert!(matches!(canonical_or_given("chr1"), Cow::Borrowed(_)));
    }

    #[test]
    fn canonical_rejects_unknown() {
        for input in ["", "0", "chr0", "01", "chr01", "rs123", "foo", "chr", "27"] {
            assert_eq!(canonical(input).as_deref(), None, "input={input}");
        }
    }

    #[test]
    fn canonical_returns_borrowed_for_zero_alloc_hot_path() {
        // Lock in the zero-allocation guarantee: canonical must return
        // Cow::Borrowed against an &'static str so per-variant callers do
        // not allocate on the GWAS / WGR hot path.
        for input in ["chr1", "chr22", "chrX", "chrY", "chrM", "23", "X", "25"] {
            let out =
                canonical(input).unwrap_or_else(|| panic!("canonical({input}) returned None"));
            assert!(
                matches!(out, Cow::Borrowed(_)),
                "canonical({input}) should be Cow::Borrowed, got Owned"
            );
        }
    }

    #[test]
    fn from_variant_id_handles_common_shapes() {
        assert_eq!(from_variant_id("chr1:12345:A:T").as_deref(), Some("chr1"));
        assert_eq!(from_variant_id("23:100:A:G").as_deref(), Some("chrX"));
        assert_eq!(from_variant_id("chrX:100:A:G").as_deref(), Some("chrX"));
        assert_eq!(from_variant_id("X:100:A:G").as_deref(), Some("chrX"));
        assert_eq!(from_variant_id("rs12345").as_deref(), None);
        assert_eq!(from_variant_id("").as_deref(), None);
    }

    #[test]
    fn from_variant_id_returns_borrowed() {
        let out = from_variant_id("chrX:100:A:G").expect("canonical prefix");
        assert!(matches!(out, Cow::Borrowed(_)));
    }

    #[test]
    fn sort_key_natural_order() {
        let mut chromosomes = vec![
            "chr22", "chr2", "chr1", "chr10", "chrX", "chr3", "chrY", "chrM",
        ];
        chromosomes.sort_by_key(|c| sort_key(c));
        assert_eq!(
            chromosomes,
            vec!["chr1", "chr2", "chr3", "chr10", "chr22", "chrX", "chrY", "chrM"]
        );
    }

    #[test]
    fn validate_canonical_accepts_canonical_spellings() {
        for value in ["chr1", "chr9", "chr22", "chrX", "chrY", "chrM"] {
            assert_eq!(validate_canonical(value), Ok(()), "value={value}");
        }
    }

    #[test]
    fn validate_canonical_rejects_non_canonical_with_expected_form() {
        assert_eq!(
            validate_canonical("1"),
            Err(CanonicalChromError::NonCanonical {
                value: "1".to_string(),
                expected: "chr1".to_string(),
            })
        );
        assert_eq!(
            validate_canonical("X"),
            Err(CanonicalChromError::NonCanonical {
                value: "X".to_string(),
                expected: "chrX".to_string(),
            })
        );
        assert_eq!(
            validate_canonical("chr23"),
            Err(CanonicalChromError::NonCanonical {
                value: "chr23".to_string(),
                expected: "chrX".to_string(),
            })
        );
    }

    #[test]
    fn validate_canonical_rejects_unknown() {
        for value in ["0", "chr0", "rs123", "foo", ""] {
            assert_eq!(
                validate_canonical(value),
                Err(CanonicalChromError::Unknown {
                    value: value.to_string(),
                }),
                "value={value}"
            );
        }
    }

    #[test]
    fn sort_key_covers_legacy_and_canonical_spellings() {
        assert_eq!(sort_key("chrX"), 23);
        assert_eq!(sort_key("chr23"), 23);
        assert_eq!(sort_key("23"), 23);
        assert_eq!(sort_key("chrY"), 24);
        assert_eq!(sort_key("chrM"), 25);
        assert_eq!(sort_key("chrMT"), 25);
        assert_eq!(sort_key("chr26"), 25);
        assert_eq!(sort_key("chrXY"), 23);
        assert_eq!(sort_key("chr25"), 23);
        assert_eq!(sort_key("bogus"), UNKNOWN_SORT_KEY);
    }

    #[test]
    fn canonicalize_requested_collapses_spellings_and_preserves_order() {
        assert_eq!(
            canonicalize_requested(["1", "chr1", " X ", "23", ""]).unwrap(),
            vec!["chr1".to_string(), "chrX".to_string()]
        );
        assert_eq!(
            canonicalize_requested(["chr2", "1"]).unwrap(),
            vec!["chr2".to_string(), "chr1".to_string()]
        );
        assert_eq!(
            canonicalize_requested([] as [&str; 0]).unwrap(),
            Vec::<String>::new()
        );
        assert_eq!(
            canonicalize_requested(["", "   "]).unwrap(),
            Vec::<String>::new()
        );
    }

    #[test]
    fn canonicalize_requested_maps_each_accepted_spelling() {
        let cases: &[(&[&str], &[&str])] = &[
            (&["Y", "24", "chrY"], &["chrY"]),
            (&["M", "MT", "26", "chrM", "chrMT"], &["chrM"]),
            (&["XY", "25"], &["chrX"]),
            (&["chr23"], &["chrX"]),
            (&["23", "chrX"], &["chrX"]),
        ];
        for (tokens, expected) in cases {
            assert_eq!(
                canonicalize_requested(tokens.iter().copied()).unwrap(),
                *expected,
                "tokens={tokens:?}"
            );
        }
    }

    #[test]
    fn canonicalize_requested_rejects_unrecognised_tokens_naming_them() {
        for token in ["x", "Chr1", "chr", "chr0", "0", "foo"] {
            let err = canonicalize_requested(["chr1", token, "0"]).unwrap_err();
            assert!(
                err.to_string().contains(&format!("'{token}'")),
                "token={token}: {err}"
            );
        }
    }
}
