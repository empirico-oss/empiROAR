//! Ingestion error taxonomy.

use std::error::Error;
use std::fmt;

/// What can go wrong reading summary statistics.
///
/// Typed rather than `Box<dyn Error>` because callers act differently on
/// different variants: [`SumstatError::MissingColumns`] and
/// [`SumstatError::IncompatibleOrientation`] are configuration mistakes worth
/// naming precisely in a run summary, while [`SumstatError::Io`] is transient.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SumstatError {
    /// Storage or filesystem failure reaching the input.
    Io(String),
    /// The parquet reader rejected a file.
    Parquet(String),
    /// The projection asked for columns the file does not have. Carries every
    /// missing name, not just the first, so one run reports the whole gap.
    MissingColumns { path: String, missing: Vec<String> },
    /// A projected column had a type the reader cannot widen.
    UnexpectedColumnType {
        column: String,
        expected: String,
        actual: String,
    },
    /// No `sample_set_id=*/chrom=*/phenotype_id=*/*.parquet` files under the
    /// root. Almost always a wrong path rather than a genuinely empty run.
    NoPartitionsFound { root: String },
    /// The requested trait is not present in the input.
    TraitNotFound { trait_id: String, root: String },
    /// Requested traits absent from the input, when a whole panel was requested.
    ///
    /// Separate from [`SumstatError::TraitNotFound`] and carrying every missing id
    /// rather than the first, for the same reason
    /// [`SumstatError::MissingColumns`] does: an operator correcting a 200-trait
    /// list wants the whole set in one run, not 200 rounds of "and now this one".
    TraitsNotFound {
        trait_ids: Vec<String>,
        root: String,
    },
    /// A load kept no row, and at least one id was not CPRA on a file with no
    /// allele columns.
    ///
    /// Returned only for that empty load. A mixed file still yields its CPRA
    /// rows; the dropped RSID is counted, not failed.
    MissingAlleleColumns { variant_id: String },
    /// Effect-allele orientation is unusable or inconsistent across inputs.
    ///
    /// Orientation is run-level metadata (`effect_allele_orientation`), not a
    /// column, so this is the only guard standing between a `minor_legacy` run
    /// and silently sign-scrambled causal estimates. It is a hard error with no
    /// override, matching the meta-analysis replay source's policy.
    IncompatibleOrientation { detail: String },
}

impl fmt::Display for SumstatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SumstatError::Io(detail) => write!(f, "summary-statistic I/O failed: {detail}"),
            SumstatError::Parquet(detail) => write!(f, "parquet read failed: {detail}"),
            SumstatError::MissingColumns { path, missing } => write!(
                f,
                "'{path}' is missing required column(s): {}. If this is empiroar \
                 GWAS output, it was written with an --output-schema that left them \
                 out; re-run empiroar gwas with them in --output-schema, or without \
                 --output-schema.",
                missing.join(", ")
            ),
            SumstatError::UnexpectedColumnType {
                column,
                expected,
                actual,
            } => write!(
                f,
                "column '{column}' has type {actual}, expected {expected}"
            ),
            SumstatError::NoPartitionsFound { root } => write!(
                f,
                "no sample_set_id=*/chrom=*/phenotype_id=*/*.parquet files found under {root}"
            ),
            SumstatError::TraitNotFound { trait_id, root } => {
                write!(f, "trait '{trait_id}' not found under {root}")
            }
            SumstatError::TraitsNotFound { trait_ids, root } => write!(
                f,
                "{} requested trait(s) not found under {root}: {}",
                trait_ids.len(),
                trait_ids.join(", ")
            ),
            SumstatError::MissingAlleleColumns { variant_id } => write!(
                f,
                "variant id '{variant_id}' is not chr:pos:ref:alt and the file has no \
                 effect_allele / other_allele columns, so its alleles cannot be recovered"
            ),
            SumstatError::IncompatibleOrientation { detail } => {
                write!(f, "incompatible effect-allele orientation: {detail}")
            }
        }
    }
}

impl Error for SumstatError {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every missing column must appear, so one run reports the whole gap
    /// rather than making the operator fix them one at a time.
    #[test]
    fn missing_columns_names_all_of_them() {
        let err = SumstatError::MissingColumns {
            path: "a/b.parquet".to_string(),
            missing: vec!["beta".to_string(), "standard_error".to_string()],
        };
        let rendered = err.to_string();
        assert!(rendered.contains("beta"), "{rendered}");
        assert!(rendered.contains("standard_error"), "{rendered}");
    }

    /// The message must name the columns an operator would add, not only the id
    /// that failed to parse.
    #[test]
    fn missing_allele_columns_names_the_variant_and_the_columns() {
        let err = SumstatError::MissingAlleleColumns {
            variant_id: "rs12345".to_string(),
        };
        let rendered = err.to_string();
        assert!(rendered.contains("rs12345"), "{rendered}");
        assert!(rendered.contains("effect_allele"), "{rendered}");
        assert!(rendered.contains("other_allele"), "{rendered}");
    }
}
