use log::{debug, info};
use polars::prelude::*;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use empiroar_identity::sample_utils::extract_sample_ids;
use empiroar_identity::tabular::{
    cast_non_numeric_trait_columns, delimited_collect_error, schema_with_all_null_strings_as_float,
    TableContainer, TabularSource,
};

pub use crate::covariate_completeness::{
    CompleteCovariateCohort, CovariateColumnNullCount, CovariateMissingnessMetadata,
    CovariateSampleCompleteness, CovariateUniverse, IncompleteCovariatesError,
    MissingCovariatePolicy,
};
use crate::covariate_completeness::{SampleCompletenessEntry, SampleCompletenessKind};

/// Whether `dtype` can appear as a non-intercept column in the covariate design matrix.
///
/// Numeric and boolean columns qualify; a Float64 cast maps booleans to 0.0/1.0
/// and keeps nulls null. Strings, including numeric values stored as strings,
/// do not.
pub fn is_design_matrix_numeric_dtype(dtype: &DataType) -> bool {
    matches!(
        dtype,
        DataType::Boolean
            | DataType::Float64
            | DataType::Float32
            | DataType::Int64
            | DataType::Int32
            | DataType::Int16
            | DataType::Int8
            | DataType::UInt64
            | DataType::UInt32
            | DataType::UInt16
            | DataType::UInt8
    )
}

/// Names in `found` whose schema dtype is design-matrix numeric.
///
/// A requested column that exists but is neither numeric nor boolean is an
/// error: it must not be laundered into nulls by a Float64 cast, and it must
/// not be silently skipped when the design matrix is built.
pub fn require_numeric_covariate_columns(
    schema: &Schema,
    found: &[String],
) -> Result<Vec<String>, Box<dyn Error>> {
    let mut numeric = Vec::with_capacity(found.len());
    let mut non_numeric = Vec::new();
    for name in found {
        match schema_dtype(schema, name) {
            Some(dtype) if is_design_matrix_numeric_dtype(dtype) => numeric.push(name.clone()),
            Some(dtype) => non_numeric.push(format!("{name} ({dtype})")),
            None => numeric.push(name.clone()),
        }
    }
    if !non_numeric.is_empty() {
        return Err(format!(
            "Covariate column(s) are not numeric or boolean and cannot be used in the design matrix: {}. Encode categorical covariates as numeric before running, or pass --covariates to select the numeric columns.",
            non_numeric.join(", ")
        )
        .into());
    }
    Ok(numeric)
}

fn schema_dtype<'a>(schema: &'a Schema, name: &str) -> Option<&'a DataType> {
    schema.get(name)
}

/// Column names that are sample identifiers, never design-matrix covariates.
///
/// `--sample-id-column` is excluded separately. These aliases stay out even
/// when they are not the configured id column, so a FID/IID pair next to
/// `person_id` does not enter the model.
const COVARIATE_ID_COLUMNS: &[&str] = &[
    "eid",
    "person_id",
    "FID",
    "IID",
    "master_index",
    "master_idx",
    "sample_id",
    "id",
    "index",
];

/// Whether `name` is a sample-id alias that must not enter the design matrix.
pub fn is_covariate_id_column(name: &str) -> bool {
    COVARIATE_ID_COLUMNS.contains(&name)
}

/// Extract covariate column names from a DataFrame, excluding ID columns
pub fn extract_covariate_names(df: &DataFrame) -> Vec<String> {
    df.get_column_names()
        .iter()
        .filter(|col_name| !is_covariate_id_column(col_name.as_ref()))
        .map(|col_name| col_name.to_string())
        .collect()
}

/// Result of covariate validation, capturing which covariates were found vs missing
#[derive(Debug, Clone, Default)]
pub struct CovariateValidationResult {
    /// Covariates that were requested and found in the data
    pub found: Vec<String>,
    /// Covariates that were requested but not found in the data
    pub missing: Vec<String>,
}

impl CovariateValidationResult {
    /// Returns true if any covariates were missing
    pub fn has_missing(&self) -> bool {
        !self.missing.is_empty()
    }

    /// A requested column that is absent is an error: dropping it would
    /// silently change the design.
    pub fn require_all_found(&self) -> Result<(), Box<dyn Error>> {
        if self.missing.is_empty() {
            return Ok(());
        }
        Err(format!(
            "Requested covariate column(s) not found in covariate data: {}. Available columns do not include every name passed to --covariates.",
            self.missing.join(", ")
        )
        .into())
    }
}

/// Interface for accessing covariate data
pub trait CovariateRepository: Send + Sync {
    /// Get all covariates (automatically aligned to constructor sample IDs)
    fn get_covariates(&self) -> Result<DataFrame, Box<dyn Error>>;

    /// Get covariates aligned to specific master sample IDs.
    ///
    /// Each sample ID appears on at most one row.
    fn get_aligned_covariates(
        &self,
        master_sample_ids: &[String],
    ) -> Result<DataFrame, Box<dyn Error>>;

    /// Get the original sample IDs used to create the covariate data
    /// This is needed to map covariate indices to actual sample IDs
    fn get_original_sample_ids(&self) -> &[String];

    /// Get list of sample IDs that have covariate data available
    /// Used for computing sample intersections upfront in WGR
    fn get_available_sample_ids(&self) -> Result<Vec<String>, Box<dyn Error>>;

    /// Validate which covariates are available (for metadata/debugging)
    /// Returns which requested covariates were found vs missing in the data
    fn validate_covariates(&self) -> Result<CovariateValidationResult, Box<dyn Error>>;

    /// Column used to join covariate rows onto sample IDs.
    fn sample_id_column(&self) -> &str;

    /// Completeness of `universe` samples against `used_columns`.
    ///
    /// `universe` is the analysis cohort ([`CovariateUniverse`]).
    /// `get_available_sample_ids` remains “has a row”. Completeness additionally
    /// requires a finite value in every used column. Missing rows and
    /// null/NaN/Inf cells are disjoint drop reasons.
    fn sample_completeness(
        &self,
        universe: &[String],
        used_columns: &[String],
    ) -> Result<CovariateSampleCompleteness, Box<dyn Error>> {
        default_sample_completeness(self, universe, used_columns)
    }
}

/// Default [`CovariateRepository::sample_completeness`] implementation.
///
/// Joins aligned rows by [`CovariateRepository::sample_id_column`]. A cell is
/// null when the value is missing or not finite. An absent used column is null
/// for every present-row sample. A used column that is not a design-matrix
/// numeric dtype is an error.
fn default_sample_completeness<R: CovariateRepository + ?Sized>(
    repo: &R,
    universe: &[String],
    used_columns: &[String],
) -> Result<CovariateSampleCompleteness, Box<dyn Error>> {
    if universe.is_empty() {
        return Ok(CovariateSampleCompleteness::all_complete(
            universe,
            used_columns,
        ));
    }
    if used_columns.is_empty() {
        return Ok(CovariateSampleCompleteness::all_complete(
            universe,
            used_columns,
        ));
    }

    // A universe ID with no row in the aligned frame is a missing row.
    let df = match repo.get_aligned_covariates(universe) {
        Ok(df) => df,
        Err(e) => {
            if e.to_string()
                .contains("No matching sample IDs found in covariates")
            {
                return Ok(CovariateSampleCompleteness::all_missing_row(
                    universe,
                    used_columns,
                ));
            }
            return Err(e);
        }
    };

    let id_col_name = repo.sample_id_column();
    if !df.schema().contains(id_col_name) {
        return Err(
            format!("Sample ID column '{id_col_name}' not found in aligned covariates").into(),
        );
    }
    let ids = extract_sample_ids(df.column(id_col_name).map_err(|e| {
        format!("Failed to read sample ID column '{id_col_name}' from aligned covariates: {e}")
    })?)
    .map_err(|e| format!("Failed to read sample IDs from covariate column '{id_col_name}': {e}"))?;
    // An empty ID is never a covariate row, matching `get_available_sample_ids`.
    let id_to_row: HashMap<&str, usize> = ids
        .iter()
        .enumerate()
        .filter(|(_, id)| !id.is_empty())
        .map(|(idx, id)| (id.as_str(), idx))
        .collect();

    let mut col_values: Vec<Option<Vec<Option<f64>>>> = Vec::with_capacity(used_columns.len());
    for name in used_columns {
        match df.column(name) {
            Ok(col) => {
                if !is_design_matrix_numeric_dtype(col.dtype()) {
                    return Err(format!(
                        "Covariate column '{name}' has dtype {} and cannot be used in the design matrix; covariates must be numeric or boolean. Encode categorical covariates as numeric before running.",
                        col.dtype()
                    )
                    .into());
                }
                let casted = col.cast(&DataType::Float64).map_err(|e| {
                    format!("Failed to cast covariate column '{name}' to Float64: {e}")
                })?;
                let vals: Vec<Option<f64>> = casted
                    .f64()
                    .map_err(|e| {
                        format!("Failed to read covariate column '{name}' as Float64: {e}")
                    })?
                    .iter()
                    .collect();
                col_values.push(Some(vals));
            }
            Err(_) => col_values.push(None),
        }
    }

    let n_cols = used_columns.len();
    let mut samples = Vec::with_capacity(universe.len());
    for id in universe {
        match id_to_row.get(id.as_str()) {
            Some(&row) => {
                let mut column_null = vec![false; n_cols];
                let mut any_bad = false;
                for (cidx, col) in col_values.iter().enumerate() {
                    let is_null = match col {
                        None => true,
                        Some(vals) => cell_is_null(vals.get(row).copied().flatten()),
                    };
                    column_null[cidx] = is_null;
                    any_bad |= is_null;
                }
                samples.push(SampleCompletenessEntry {
                    id: id.clone(),
                    kind: if any_bad {
                        SampleCompletenessKind::NonFiniteValue
                    } else {
                        SampleCompletenessKind::Complete
                    },
                    column_null,
                });
            }
            _ => {
                samples.push(SampleCompletenessEntry {
                    id: id.clone(),
                    kind: SampleCompletenessKind::MissingRow,
                    column_null: vec![true; n_cols],
                });
            }
        }
    }

    Ok(CovariateSampleCompleteness::from_classified(
        samples,
        used_columns,
    ))
}

fn cell_is_null(value: Option<f64>) -> bool {
    match value {
        Some(v) => !v.is_finite(),
        None => true,
    }
}

const MAX_REPORTED_DUPLICATE_IDS: usize = 5;

/// Rejects a sample ID on more than one row of `df`, which spans every
/// covariate file. An empty or null ID is not a covariate row, so repeats of
/// it are not duplicates.
fn reject_duplicate_sample_ids(
    df: &DataFrame,
    sample_id_column: &str,
) -> Result<(), Box<dyn Error>> {
    let ids = df
        .column(sample_id_column)?
        .cast(&DataType::String)
        .map_err(|e| {
            format!("Failed to cast covariate sample ID column '{sample_id_column}' to string: {e}")
        })?;
    let ids = ids.str()?;
    let mut seen: HashSet<&str> = HashSet::with_capacity(ids.len());
    let mut duplicated: HashSet<&str> = HashSet::new();
    let mut examples: Vec<&str> = Vec::with_capacity(MAX_REPORTED_DUPLICATE_IDS);
    for id in ids.iter().flatten().filter(|id| !id.is_empty()) {
        if !seen.insert(id) && duplicated.insert(id) && examples.len() < MAX_REPORTED_DUPLICATE_IDS
        {
            examples.push(id);
        }
    }
    if duplicated.is_empty() {
        return Ok(());
    }
    Err(format!(
        "Covariate data has {} duplicated sample ID(s) in column '{sample_id_column}', e.g. {examples:?}. Each sample must appear on exactly one covariate row across all covariate files; deduplicate the covariate data before running.",
        duplicated.len()
    )
    .into())
}

/// A null implementation of CovariateRepository that returns empty DataFrames
/// Used for testing or cases where covariates aren't needed
pub struct NullCovariateRepository {
    /// Ordered list of sample IDs (for consistency with other repositories)
    ordered_sample_ids: Vec<String>,
    sample_id_column: String,
}

impl NullCovariateRepository {
    /// Create a new null covariate repository
    pub fn new(ordered_sample_ids: Vec<String>, sample_id_column: &str) -> Self {
        Self {
            ordered_sample_ids,
            sample_id_column: sample_id_column.to_string(),
        }
    }
}

impl CovariateRepository for NullCovariateRepository {
    fn get_covariates(&self) -> Result<DataFrame, Box<dyn Error>> {
        let n_samples = self.ordered_sample_ids.len();
        let intercept = Series::new("intercept".into(), vec![1.0f64; n_samples]);
        let master_index = Series::new(
            "master_index".into(),
            (0..n_samples as i32).collect::<Vec<i32>>(),
        );
        let sample_ids = Series::new(
            self.sample_id_column.clone().into(),
            self.ordered_sample_ids.clone(),
        );

        let df = DataFrame::new_infer_height(vec![
            intercept.into(),
            master_index.into(),
            sample_ids.into(),
        ])?;
        Ok(df)
    }

    fn get_aligned_covariates(
        &self,
        master_sample_ids: &[String],
    ) -> Result<DataFrame, Box<dyn Error>> {
        let n_samples = master_sample_ids.len();
        let intercept = Series::new("intercept".into(), vec![1.0f64; n_samples]);
        let master_index = Series::new(
            "master_index".into(),
            (0..n_samples as i32).collect::<Vec<i32>>(),
        );
        let sample_ids = Series::new(
            self.sample_id_column.clone().into(),
            master_sample_ids.to_vec(),
        );

        let df = DataFrame::new_infer_height(vec![
            intercept.into(),
            master_index.into(),
            sample_ids.into(),
        ])?;
        Ok(df)
    }

    fn get_original_sample_ids(&self) -> &[String] {
        &self.ordered_sample_ids
    }

    fn get_available_sample_ids(&self) -> Result<Vec<String>, Box<dyn Error>> {
        Ok(self.ordered_sample_ids.clone())
    }

    fn validate_covariates(&self) -> Result<CovariateValidationResult, Box<dyn Error>> {
        // NullCovariateRepository always provides intercept - no missing covariates
        Ok(CovariateValidationResult {
            found: vec!["intercept".to_string()],
            missing: Vec::new(),
        })
    }

    fn sample_id_column(&self) -> &str {
        &self.sample_id_column
    }

    fn sample_completeness(
        &self,
        universe: &[String],
        used_columns: &[String],
    ) -> Result<CovariateSampleCompleteness, Box<dyn Error>> {
        Ok(CovariateSampleCompleteness::all_complete(
            universe,
            used_columns,
        ))
    }
}

/// Implementation of CovariateRepository that loads data from Parquet files
pub struct ParquetCovariateRepository {
    directory_path: PathBuf,
    /// Ordered list of sample IDs (master ordering for automatic alignment)
    ordered_sample_ids: Vec<String>,
    sample_id_column: String,
    /// Explicit `--covariates` list. `None` means every non-id column.
    custom_covariates: Option<Vec<String>>,
    /// Sample ID plus validated covariate columns from every parquet file.
    /// Loaded once and resident for the repository's lifetime.
    projected: OnceLock<DataFrame>,
    /// The resolved path; a remote prefix is listed once.
    source: OnceLock<TabularSource>,
}

impl ParquetCovariateRepository {
    /// Create a new repository pointing to a Parquet file or directory of Parquet files
    ///
    /// # Arguments
    /// * `directory_path` - Parquet file or directory, or one local delimited file (.csv, .tsv, .txt, or extensionless)
    /// * `ordered_sample_ids` - Ordered list of sample IDs (master ordering for alignment) - must not be empty
    /// * `sample_id_column` - Name of the sample ID column [default: "person_id"]
    ///
    /// # Returns
    /// A new ParquetCovariateRepository that will automatically align all data to the provided sample IDs
    ///
    /// # Panics
    /// Panics if `ordered_sample_ids` is empty. Use `NullCovariateRepository` if no covariates are needed.
    pub fn new<P: AsRef<Path>>(
        directory_path: P,
        ordered_sample_ids: Vec<String>,
        sample_id_column: Option<String>,
    ) -> Self {
        Self::new_with_covariates(directory_path, ordered_sample_ids, sample_id_column, None)
    }

    /// Create a new repository with custom covariates list
    ///
    /// # Arguments
    /// * `directory_path` - Parquet file or directory, or one local delimited file (.csv, .tsv, .txt, or extensionless)
    /// * `ordered_sample_ids` - Ordered list of sample IDs (master ordering for alignment) - must not be empty
    /// * `sample_id_column` - Name of the sample ID column [default: "person_id"]
    /// * `custom_covariates` - Optional list of covariate names. `None` uses every column except the sample-id column and id aliases.
    ///
    /// # Returns
    /// A new ParquetCovariateRepository that will automatically align all data to the provided sample IDs
    ///
    /// # Panics
    /// Panics if `ordered_sample_ids` is empty. Use `NullCovariateRepository` if no covariates are needed.
    pub fn new_with_covariates<P: AsRef<Path>>(
        directory_path: P,
        ordered_sample_ids: Vec<String>,
        sample_id_column: Option<String>,
        custom_covariates: Option<Vec<String>>,
    ) -> Self {
        if ordered_sample_ids.is_empty() {
            panic!(
                "ordered_sample_ids cannot be empty. Use NullCovariateRepository if no covariates are needed."
            );
        }

        Self {
            directory_path: directory_path.as_ref().to_path_buf(),
            ordered_sample_ids,
            sample_id_column: sample_id_column.unwrap_or_else(|| "person_id".to_string()),
            custom_covariates,
            projected: OnceLock::new(),
            source: OnceLock::new(),
        }
    }

    fn source(&self) -> Result<&TabularSource, Box<dyn Error>> {
        if let Some(source) = self.source.get() {
            return Ok(source);
        }
        let source = TabularSource::open(&self.directory_path).map_err(|e| {
            format!(
                "Failed to resolve covariate path '{}': {}",
                self.directory_path.display(),
                e
            )
        })?;
        Ok(self.source.get_or_init(|| source))
    }

    /// Columns this repository will load. An explicit list is returned as
    /// given; an omitted list is every schema column except the sample-id
    /// column and the id aliases.
    fn resolve_requested_columns(&self, schema: &Schema) -> Vec<String> {
        if let Some(requested) = &self.custom_covariates {
            return requested.clone();
        }
        schema
            .iter_names()
            .map(|name| name.to_string())
            .filter(|name| name != &self.sample_id_column && !is_covariate_id_column(name))
            .collect()
    }

    fn validate_covariates_in_schema(
        &self,
        schema: &Schema,
    ) -> Result<CovariateValidationResult, Box<dyn Error>> {
        let mut validation = CovariateValidationResult::default();
        let mut id_columns = Vec::new();
        for col in self.resolve_requested_columns(schema) {
            if col == self.sample_id_column || is_covariate_id_column(&col) {
                id_columns.push(col);
                continue;
            }
            if schema.contains(col.as_str()) {
                validation.found.push(col);
            } else {
                validation.missing.push(col);
            }
        }
        if !id_columns.is_empty() {
            return Err(format!(
                "Requested covariate column(s) are sample identifiers and cannot enter the design matrix: {}. Omit them from --covariates.",
                id_columns.join(", ")
            )
            .into());
        }
        validation.require_all_found()?;
        require_numeric_covariate_columns(schema, &validation.found)?;
        Ok(validation)
    }

    fn projected_columns_from_validation(
        &self,
        validation: &CovariateValidationResult,
    ) -> Vec<String> {
        let mut columns = Vec::with_capacity(validation.found.len() + 1);
        columns.push(self.sample_id_column.clone());
        columns.extend(validation.found.iter().cloned());
        columns
    }

    fn load_covariates_for_samples(
        &self,
        master_sample_ids: &[String],
    ) -> Result<DataFrame, Box<dyn Error>> {
        self.align_to_master_ids(self.projected_covariates()?, master_sample_ids)
    }

    /// The cached projected frame, loading it on first use. A failed load is
    /// not cached, so the next call retries and reports the error again.
    fn projected_covariates(&self) -> Result<&DataFrame, Box<dyn Error>> {
        if let Some(df) = self.projected.get() {
            return Ok(df);
        }
        let df = self.load_projected_covariates()?;
        Ok(self.projected.get_or_init(|| df))
    }

    fn load_projected_covariates(&self) -> Result<DataFrame, Box<dyn Error>> {
        let source = self.source()?;
        let files = source.files().to_vec();
        let first_schema = self.read_table_schema(source, &files[0])?;

        if !first_schema.contains(self.sample_id_column.as_str()) {
            let schema_columns: Vec<&str> = first_schema.iter_names().map(|n| n.as_str()).collect();
            return Err(format!(
                "Sample ID column '{}' not found in covariate data. Available columns: {:?}",
                self.sample_id_column, schema_columns
            )
            .into());
        }

        let validation = if matches!(source.container(), TableContainer::Delimited { .. }) {
            self.validate_covariates_in_schema(
                &self.delimited_validation_schema(source, &files[0])?,
            )?
        } else {
            self.validate_covariates_in_schema(&first_schema)?
        };
        info!(
            "Using {} covariates: {}",
            validation.found.len(),
            validation.found.join(", ")
        );

        let projected_columns = self.projected_columns_from_validation(&validation);
        let mut dataframes = Vec::with_capacity(files.len());
        source.read_in_order(
            |file_path| {
                debug!("Reading covariate file: {:?}", file_path);
                self.read_table_file(source, file_path, &projected_columns)
                    .map_err(|e| std::io::Error::other(e.to_string()))
            },
            |_, df| {
                debug!("Loaded columns: {:?}", df.get_column_names());
                dataframes.push(df);
                Ok(())
            },
        )?;

        let combined = self.union_dataframes(dataframes)?;
        reject_duplicate_sample_ids(&combined, &self.sample_id_column)?;
        Ok(combined)
    }

    /// Read one resolved file into a DataFrame, projecting `selected_columns`.
    fn read_table_file(
        &self,
        source: &TabularSource,
        file_path: &Path,
        selected_columns: &[String],
    ) -> Result<DataFrame, Box<dyn Error>> {
        let delimited = matches!(source.container(), TableContainer::Delimited { .. });
        let mut lf = source
            .scan(file_path, &self.sample_id_column)
            .map_err(|e| e.to_string())?;

        let schema = lf.clone().collect_schema().map_err(|e| {
            format!(
                "Failed to collect covariate schema '{}': {}",
                file_path.display(),
                e
            )
        })?;

        let available_columns: Vec<String> = selected_columns
            .iter()
            .filter(|column| schema.contains(column.as_str()))
            .cloned()
            .collect();
        if available_columns.is_empty() {
            let schema_columns: Vec<String> = schema.iter_names().map(|n| n.to_string()).collect();
            return Err(format!(
                "None of the requested columns {:?} were found in covariate table '{}'. Available columns: {:?}",
                selected_columns, file_path.display(), schema_columns
            )
            .into());
        }

        let select_exprs: Vec<Expr> = available_columns
            .iter()
            .map(|column| col(column.as_str()))
            .collect();
        lf = lf.select(select_exprs);

        if delimited {
            // Non-numeric columns, including an all-null String column, become
            // Float64 here. Text fails the strict cast at collect. The numeric
            // gate has already rejected a String column that contains text.
            lf = cast_non_numeric_trait_columns(lf, &self.sample_id_column, &self.directory_path)?;
        }

        for column in &available_columns {
            if column.starts_with("PC") && column.len() <= 4 && schema.contains(column.as_str()) {
                lf = lf.with_column(col(column.as_str()).cast(DataType::Float64));
            }
        }

        lf.collect().map_err(|e| {
            if delimited {
                delimited_collect_error(&self.directory_path, e).into()
            } else {
                format!(
                    "Failed to collect covariate parquet '{}': {}",
                    file_path.display(),
                    e
                )
                .into()
            }
        })
    }

    /// Schema used by the numeric gate for a delimited file.
    ///
    /// An all-null column is inferred as `String`. That column is reported as
    /// `Float64` so a column of `NA` is missing data. A `String` column with
    /// any text cell stays `String` and the gate rejects it.
    fn delimited_validation_schema(
        &self,
        source: &TabularSource,
        file_path: &Path,
    ) -> Result<Schema, Box<dyn Error>> {
        let lf = source
            .scan(file_path, &self.sample_id_column)
            .map_err(|e| e.to_string())?;
        schema_with_all_null_strings_as_float(lf, &self.sample_id_column, &self.directory_path)
            .map_err(|e| e.into())
    }

    /// Read only the schema without loading rows.
    fn read_table_schema(
        &self,
        source: &TabularSource,
        file_path: &Path,
    ) -> Result<Schema, Box<dyn Error>> {
        let schema = source
            .scan(file_path, &self.sample_id_column)
            .map_err(|e| e.to_string())?
            .collect_schema()
            .map_err(|e| {
                format!(
                    "Failed to collect covariate schema '{}': {}",
                    file_path.display(),
                    e
                )
            })?;

        Ok((*schema).clone())
    }

    /// Vertically concatenate per-file frames into one single-chunk frame, so
    /// repeated alignment `take`s do not walk one chunk per file.
    fn union_dataframes(&self, dataframes: Vec<DataFrame>) -> Result<DataFrame, Box<dyn Error>> {
        let mut frames = dataframes.into_iter();
        let mut combined = frames.next().ok_or("No dataframes to union")?;
        for df in frames {
            combined.vstack_mut(&df)?;
        }
        combined.rechunk_mut_par();
        Ok(combined)
    }

    /// Align a DataFrame to match the order of master_sample_ids
    fn align_to_master_ids(
        &self,
        df: &DataFrame,
        master_sample_ids: &[String],
    ) -> Result<DataFrame, Box<dyn Error>> {
        // Check if sample ID column exists
        if !df.schema().contains(&self.sample_id_column) {
            return Err(format!("Sample ID column '{}' not found", self.sample_id_column).into());
        }

        debug!(
            "Aligning covariates to {} master sample IDs",
            master_sample_ids.len()
        );

        let id_column = df.column(&self.sample_id_column)?;
        let df_sample_ids = extract_sample_ids(id_column)?;
        let master_id_to_index: HashMap<&str, usize> = master_sample_ids
            .iter()
            .enumerate()
            .map(|(idx, sample_id)| (sample_id.as_str(), idx))
            .collect();
        let mut master_to_df_index: Vec<Option<u32>> = vec![None; master_sample_ids.len()];

        for (df_idx, sample_id) in df_sample_ids.iter().enumerate() {
            if let Some(&master_idx) = master_id_to_index.get(sample_id.as_str()) {
                master_to_df_index[master_idx] = Some(df_idx as u32);
            }
        }

        let indices_to_include: Vec<u32> = master_to_df_index.into_iter().flatten().collect();

        if indices_to_include.is_empty() {
            return Err("No matching sample IDs found in covariates".into());
        }

        debug!("Found {} matching samples", indices_to_include.len());

        // Use take() for efficient row selection in one operation
        // Create UInt32Chunked from indices (required for take)
        let idx_ca = UInt32Chunked::new("".into(), indices_to_include);
        let mut final_df = df.take(&idx_ca)?;
        let n_rows = final_df.height();
        let sequential_indices = Series::new(
            "master_index".into(),
            (0..n_rows as i32).collect::<Vec<i32>>(),
        );
        final_df.with_column(sequential_indices.into())?;

        Ok(final_df)
    }
}

impl CovariateRepository for ParquetCovariateRepository {
    fn get_covariates(&self) -> Result<DataFrame, Box<dyn Error>> {
        // Get covariates automatically aligned to stored sample IDs
        debug!(
            "Getting covariates automatically aligned to {} stored sample IDs",
            self.ordered_sample_ids.len()
        );

        let aligned_covariates = self.load_covariates_for_samples(&self.ordered_sample_ids)?;
        debug!(
            "Auto-aligned covariates DataFrame has shape: {}x{}",
            aligned_covariates.height(),
            aligned_covariates.width()
        );

        Ok(aligned_covariates)
    }

    fn get_aligned_covariates(
        &self,
        master_sample_ids: &[String],
    ) -> Result<DataFrame, Box<dyn Error>> {
        debug!(
            "Aligning covariates to {} provided master sample IDs",
            master_sample_ids.len()
        );
        let aligned_covariates = self.load_covariates_for_samples(master_sample_ids)?;
        debug!(
            "Aligned covariates DataFrame has shape: {}x{}",
            aligned_covariates.height(),
            aligned_covariates.width()
        );

        Ok(aligned_covariates)
    }

    fn get_original_sample_ids(&self) -> &[String] {
        &self.ordered_sample_ids
    }

    fn get_available_sample_ids(&self) -> Result<Vec<String>, Box<dyn Error>> {
        let id_column = self
            .projected_covariates()?
            .column(&self.sample_id_column)?;
        let mut available_sample_ids = extract_sample_ids(id_column)?;

        available_sample_ids.retain(|id| !id.is_empty());
        available_sample_ids.sort_unstable();

        Ok(available_sample_ids)
    }

    fn validate_covariates(&self) -> Result<CovariateValidationResult, Box<dyn Error>> {
        let source = self.source()?;
        let file = source
            .files()
            .first()
            .ok_or_else(|| format!("No files resolved for {}", self.directory_path.display()))?
            .clone();
        let schema = if matches!(source.container(), TableContainer::Delimited { .. }) {
            self.delimited_validation_schema(source, &file)?
        } else {
            self.read_table_schema(source, &file)?
        };
        self.validate_covariates_in_schema(&schema)
    }

    fn sample_id_column(&self) -> &str {
        &self.sample_id_column
    }
}
