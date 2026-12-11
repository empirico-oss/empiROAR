//! Validated column selection for a GWAS result write.
//!
//! The catalog in [`super::columns`] declares every column. This type is the
//! subset a run actually writes: canonical order, partition keys always
//! present, and the in-file columns a later reader needs to interpret a
//! p-value.

use std::error::Error;
use std::fmt;

use empiroar_parquet::PartitionedSchema;
use empiroar_storage::partition_columns;

use super::columns::GwasColumn;

/// In-file columns a GWAS output must carry. The Hive partition keys are
/// implied by the path and are not in this list.
///
/// Identity plus the columns a later reader needs to interpret a p-value:
/// which test, which allele, whether the headline was nulled, and the effect
/// the p-value belongs to. `--output-schema-allow-partial` is the only way
/// to omit the interpretability columns.
const REQUIRED_IN_FILE: &[&str] = &[
    "genetic_entity_id",
    "position",
    "regression_type",
    "effect_allele",
    "other_allele",
    "p_value",
    "error_kind",
    "beta",
    "standard_error",
];

/// Columns every output carries, including a partial schema: the three Hive
/// partition keys plus the identity columns. Interpretability columns live
/// on [`REQUIRED_IN_FILE`] and can be omitted with
/// `--output-schema-allow-partial`.
const REQUIRED: &[&str] = &[
    partition_columns::SAMPLE_SET_ID,
    partition_columns::PHENOTYPE_ID,
    partition_columns::CHROM,
    "genetic_entity_id",
    "position",
];

/// A validated GWAS output column set, in canonical catalog order.
///
/// Partition keys are always included, whether or not the caller listed them.
/// Input order is discarded: the writer and the readers agree on catalog order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GwasOutputSchema {
    columns: Vec<GwasColumn>,
}

impl Default for GwasOutputSchema {
    fn default() -> Self {
        Self::all()
    }
}

impl GwasOutputSchema {
    /// Every column the catalog publishes.
    pub fn all() -> Self {
        Self {
            columns: GwasColumn::ALL.to_vec(),
        }
    }

    /// Resolve `names` against the catalog.
    ///
    /// Tokens are trimmed. An empty list, a blank token, an unknown name, a
    /// duplicate, and a missing required column are each a distinct error.
    /// Partition keys may be listed; they are included either way.
    /// Interpretability columns are required; use
    /// [`Self::try_from_names_allowing_partial`] to omit them.
    pub fn try_from_names(names: &[String]) -> Result<Self, OutputSchemaError> {
        Self::resolve(names, false)
    }

    /// [`Self::try_from_names`] for a caller that passed
    /// `--output-schema-allow-partial`. Identity columns stay required.
    pub fn try_from_names_allowing_partial(names: &[String]) -> Result<Self, OutputSchemaError> {
        Self::resolve(names, true)
    }

    fn resolve(names: &[String], allow_partial: bool) -> Result<Self, OutputSchemaError> {
        if names.is_empty() {
            return Err(OutputSchemaError::Empty);
        }

        let mut selected = [false; GwasColumn::ALL.len()];
        for raw in names {
            let name = raw.trim();
            if name.is_empty() {
                return Err(OutputSchemaError::BlankName);
            }
            let Some(column) = GwasColumn::from_name(name) else {
                return Err(OutputSchemaError::UnknownColumn {
                    name: name.to_string(),
                    suggestion: suggest(name),
                });
            };
            let index = GwasColumn::ALL
                .iter()
                .position(|candidate| *candidate == column)
                .expect("from_name only returns a catalog column");
            if selected[index] {
                return Err(OutputSchemaError::DuplicateColumn {
                    name: name.to_string(),
                });
            }
            selected[index] = true;
        }

        for required in partition_keys() {
            let index = GwasColumn::ALL
                .iter()
                .position(|column| column.name() == required.name())
                .expect("partition keys are catalog columns");
            selected[index] = true;
        }

        let required = if allow_partial {
            &["genetic_entity_id", "position"][..]
        } else {
            REQUIRED_IN_FILE
        };
        let missing: Vec<&str> = required
            .iter()
            .copied()
            .filter(|name| {
                GwasColumn::from_name(name).is_some_and(|column| {
                    let index = GwasColumn::ALL
                        .iter()
                        .position(|candidate| *candidate == column)
                        .expect("required columns are catalog columns");
                    !selected[index]
                })
            })
            .collect();
        if !missing.is_empty() {
            return Err(OutputSchemaError::MissingRequired { missing });
        }

        Ok(Self {
            columns: GwasColumn::ALL
                .iter()
                .copied()
                .enumerate()
                .filter(|(index, _)| selected[*index])
                .map(|(_, column)| column)
                .collect(),
        })
    }

    /// Whether this is the full catalog, not a projection.
    pub fn is_all(&self) -> bool {
        self.columns.len() == GwasColumn::ALL.len()
    }

    /// Hive partition keys plus the identity columns every output carries,
    /// including a partial schema. Interpretability columns are
    /// [`Self::required_in_file_column_names`].
    pub fn required_column_names() -> &'static [&'static str] {
        REQUIRED
    }

    /// In-file columns a reader must find. The partition keys are recovered
    /// from the path, so a file that omits them is still a valid subset.
    pub fn required_in_file_column_names() -> &'static [&'static str] {
        REQUIRED_IN_FILE
    }

    /// The partitioned table this selection writes.
    pub fn partitioned_schema(&self) -> PartitionedSchema {
        let logical = arrow::datatypes::Schema::new(
            self.columns
                .iter()
                .map(|column| column.field())
                .collect::<Vec<_>>(),
        );
        PartitionedSchema::from_logical(
            std::sync::Arc::new(logical),
            partition_columns::GWAS_PARTITION_COLUMNS,
        )
        .expect("a validated GWAS output schema contains the Utf8 partition columns")
    }

    /// Logical names in canonical order, or `None` when this is the full catalog.
    ///
    /// Absent means "every column this empiroar version writes", so a default
    /// run stays comparable after a later catalog grows.
    pub fn recorded_columns(&self) -> Option<Vec<String>> {
        if self.is_all() {
            None
        } else {
            Some(
                self.columns
                    .iter()
                    .map(|column| column.name().to_string())
                    .collect(),
            )
        }
    }

    /// Refuse a projection. Conditional analyses write a fixed schema of their own.
    pub fn require_all(&self, analysis: &'static str) -> Result<(), OutputSchemaError> {
        if self.is_all() {
            Ok(())
        } else {
            Err(OutputSchemaError::UnsupportedByAnalysis { analysis })
        }
    }
}

fn partition_keys() -> impl Iterator<Item = GwasColumn> {
    partition_columns::GWAS_PARTITION_COLUMNS
        .iter()
        .filter_map(|name| GwasColumn::from_name(name))
}

fn suggest(name: &str) -> Option<&'static str> {
    let query = name.to_ascii_lowercase();
    let mut best: Option<(&'static str, usize)> = None;
    for column in GwasColumn::ALL {
        let candidate = column.name().to_ascii_lowercase();
        let distance = levenshtein(&query, &candidate);
        if distance > 3 {
            continue;
        }
        match best {
            Some((_, best_distance)) if best_distance <= distance => {}
            _ => best = Some((column.name(), distance)),
        }
    }
    best.map(|(name, _)| name)
}

/// Two-row Levenshtein. Catalog names are short and this runs once per bad flag.
fn levenshtein(left: &str, right: &str) -> usize {
    let right_chars: Vec<char> = right.chars().collect();
    let mut previous: Vec<usize> = (0..=right_chars.len()).collect();
    let mut current = vec![0; right_chars.len() + 1];
    for (i, left_char) in left.chars().enumerate() {
        current[0] = i + 1;
        for (j, right_char) in right_chars.iter().enumerate() {
            let substitution = previous[j] + usize::from(left_char != *right_char);
            current[j + 1] = substitution.min(current[j] + 1).min(previous[j + 1] + 1);
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[right_chars.len()]
}

/// Why a `--output-schema` value cannot be written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputSchemaError {
    Empty,
    BlankName,
    UnknownColumn {
        name: String,
        suggestion: Option<&'static str>,
    },
    DuplicateColumn {
        name: String,
    },
    MissingRequired {
        missing: Vec<&'static str>,
    },
    UnsupportedByAnalysis {
        analysis: &'static str,
    },
}

impl fmt::Display for OutputSchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => {
                write!(f, "--output-schema is empty; omit it to write every column")
            }
            Self::BlankName => write!(
                f,
                "--output-schema contains an empty column name (check for a doubled or trailing comma)"
            ),
            Self::UnknownColumn { name, suggestion } => {
                write!(f, "unknown --output-schema column '{name}'")?;
                if let Some(suggestion) = suggestion {
                    write!(f, " (did you mean '{suggestion}'?)")?;
                }
                let valid = GwasColumn::ALL
                    .iter()
                    .map(|column| column.name())
                    .collect::<Vec<_>>()
                    .join(", ");
                write!(f, ". Valid columns: {valid}")
            }
            Self::DuplicateColumn { name } => {
                write!(f, "--output-schema lists '{name}' more than once")
            }
            Self::MissingRequired { missing } => write!(
                f,
                "--output-schema must include {} (required in every GWAS output; sample_set_id, phenotype_id and chrom are implied by the partition path)",
                missing.join(", ")
            ),
            Self::UnsupportedByAnalysis { analysis } => write!(
                f,
                "--output-schema is not supported by {analysis}, which writes its own fixed schema; remove --output-schema"
            ),
        }
    }
}

impl Error for OutputSchemaError {}

#[cfg(test)]
mod tests {
    use super::{GwasOutputSchema, OutputSchemaError};
    use crate::results_repo::{gwas_partitioned_schema, gwas_results_schema};

    fn names(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_string()).collect()
    }

    /// In-file column names of `schema`, in catalog order — the projection a
    /// written `data.parquet` carries. Local to the tests since the merge
    /// preflight that consumed it in production was removed.
    fn physical_names(schema: &GwasOutputSchema) -> Vec<&'static str> {
        schema
            .columns
            .iter()
            .filter_map(|column| {
                let name = column.name();
                if empiroar_storage::partition_columns::GWAS_PARTITION_COLUMNS.contains(&name) {
                    None
                } else {
                    Some(name)
                }
            })
            .collect()
    }

    fn error(values: &[&str]) -> String {
        GwasOutputSchema::try_from_names(&names(values))
            .expect_err("must reject")
            .to_string()
    }

    #[test]
    fn unknown_column_suggests_closest_and_lists_valid() {
        let rendered = error(&["pvalue"]);
        assert_eq!(
            rendered,
            format!(
                "unknown --output-schema column 'pvalue' (did you mean 'p_value'?). Valid columns: {}",
                gwas_results_schema()
                    .fields()
                    .iter()
                    .map(|field| field.name().as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        );
    }

    #[test]
    fn unknown_column_without_a_close_name_omits_the_suggestion() {
        let rendered = error(&["not_a_column"]);
        assert!(
            rendered.starts_with("unknown --output-schema column 'not_a_column'. Valid columns: "),
            "{rendered}"
        );
        assert!(!rendered.contains("did you mean"), "{rendered}");
    }

    #[test]
    fn duplicate_is_rejected() {
        assert_eq!(
            error(&["beta", "genetic_entity_id", "position", "beta"]),
            "--output-schema lists 'beta' more than once"
        );
    }

    #[test]
    fn missing_required_names_both() {
        let rendered = error(&["p_value", "beta"]);
        assert!(rendered.contains("genetic_entity_id"), "{rendered}");
        assert!(rendered.contains("position"), "{rendered}");
        assert!(rendered.contains("regression_type"), "{rendered}");
        assert!(rendered.contains("effect_allele"), "{rendered}");
    }

    #[test]
    fn a_p_value_only_schema_is_refused_without_the_partial_opt_in() {
        let rendered = error(&["genetic_entity_id", "position", "p_value"]);
        for required in [
            "regression_type",
            "effect_allele",
            "other_allele",
            "error_kind",
            "beta",
            "standard_error",
        ] {
            assert!(
                rendered.contains(required),
                "missing {required} from {rendered}"
            );
        }
    }

    #[test]
    fn allow_partial_keeps_identity_and_the_requested_columns() {
        let schema = GwasOutputSchema::try_from_names_allowing_partial(&names(&[
            "genetic_entity_id",
            "position",
            "p_value",
        ]))
        .expect("partial opt-in");
        let physical = physical_names(&schema);
        assert_eq!(physical, vec!["genetic_entity_id", "position", "p_value"]);
    }

    #[test]
    fn missing_one_required_names_only_that_one() {
        let rendered = error(&[
            "genetic_entity_id",
            "position",
            "regression_type",
            "effect_allele",
            "other_allele",
            "p_value",
            "error_kind",
            "beta",
        ]);
        assert_eq!(
            rendered,
            "--output-schema must include standard_error (required in every GWAS output; sample_set_id, phenotype_id and chrom are implied by the partition path)"
        );
    }

    #[test]
    fn blank_and_empty_rejected() {
        assert_eq!(
            GwasOutputSchema::try_from_names(&[])
                .expect_err("empty")
                .to_string(),
            "--output-schema is empty; omit it to write every column"
        );
        assert_eq!(
            error(&["genetic_entity_id", "", "position"]),
            "--output-schema contains an empty column name (check for a doubled or trailing comma)"
        );
        assert_eq!(
            error(&["genetic_entity_id", ""]),
            "--output-schema contains an empty column name (check for a doubled or trailing comma)"
        );
    }

    #[test]
    fn order_is_canonical() {
        let schema = GwasOutputSchema::try_from_names(&names(&[
            "beta",
            "position",
            "p_value",
            "genetic_entity_id",
            "regression_type",
            "effect_allele",
            "other_allele",
            "error_kind",
            "standard_error",
        ]))
        .expect("valid subset");
        let recorded = schema.recorded_columns().expect("a subset is recorded");
        assert_eq!(
            recorded,
            vec![
                "genetic_entity_id",
                "phenotype_id",
                "sample_set_id",
                "chrom",
                "position",
                "effect_allele",
                "other_allele",
                "p_value",
                "error_kind",
                "standard_error",
                "regression_type",
                "beta",
            ]
        );
    }

    #[test]
    fn partition_keys_are_implied_and_accepted() {
        let implied = GwasOutputSchema::try_from_names(&names(&[
            "genetic_entity_id",
            "position",
            "regression_type",
            "effect_allele",
            "other_allele",
            "p_value",
            "error_kind",
            "beta",
            "standard_error",
        ]))
        .expect("implied partition keys");
        let listed = GwasOutputSchema::try_from_names(&names(&[
            "sample_set_id",
            "phenotype_id",
            "chrom",
            "genetic_entity_id",
            "position",
            "regression_type",
            "effect_allele",
            "other_allele",
            "p_value",
            "error_kind",
            "beta",
            "standard_error",
        ]))
        .expect("listed partition keys");
        assert_eq!(implied, listed);
        let physical = physical_names(&implied);
        assert_eq!(
            physical,
            vec![
                "genetic_entity_id",
                "position",
                "effect_allele",
                "other_allele",
                "p_value",
                "error_kind",
                "standard_error",
                "regression_type",
                "beta",
            ]
        );
    }

    #[test]
    fn all_equals_gwas_partitioned_schema() {
        let all = GwasOutputSchema::all();
        assert!(all.is_all());
        assert!(all.recorded_columns().is_none());
        assert_eq!(all.partitioned_schema(), gwas_partitioned_schema());
        assert!(all.require_all("gwas-conditional").is_ok());
    }

    #[test]
    fn an_explicit_full_list_is_the_default() {
        let names = gwas_results_schema()
            .fields()
            .iter()
            .map(|field| field.name().to_string())
            .collect::<Vec<_>>();
        let schema = GwasOutputSchema::try_from_names(&names).expect("full list");
        assert!(schema.is_all());
        assert!(schema.recorded_columns().is_none());
    }

    #[test]
    fn a_subset_is_refused_by_an_analysis_with_a_fixed_schema() {
        let schema = GwasOutputSchema::try_from_names_allowing_partial(&names(&[
            "genetic_entity_id",
            "position",
        ]))
        .expect("subset");
        let err = schema.require_all("gwas-conditional").expect_err("refused");
        assert_eq!(
            err,
            OutputSchemaError::UnsupportedByAnalysis {
                analysis: "gwas-conditional"
            }
        );
        assert_eq!(
            err.to_string(),
            "--output-schema is not supported by gwas-conditional, which writes its own fixed schema; remove --output-schema"
        );
    }

    #[test]
    fn tokens_are_trimmed() {
        let schema = GwasOutputSchema::try_from_names(&names(&[
            " genetic_entity_id ",
            "position",
            "regression_type",
            "effect_allele",
            "other_allele",
            " p_value",
            "error_kind",
            "beta",
            "standard_error",
        ]))
        .expect("trimmed");
        assert!(schema
            .recorded_columns()
            .expect("subset")
            .contains(&"p_value".to_string()));
    }
}
