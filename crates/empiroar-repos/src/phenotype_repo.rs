use empiroar_core::phenotype::PhenotypeBitmap;
use ndarray::Array1;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::error::Error;

/// Phenotype type enumeration
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PhenotypeType {
    /// Automatically detect based on data
    Detect,
    /// Binary phenotypes (0/1 or case/control)
    Binary,
    /// Quantitative/continuous phenotypes
    Quantitative,
}

/// A `--trait-type` value: `binary` or `quantitative`.
impl std::str::FromStr for PhenotypeType {
    type Err = String;

    fn from_str(flag: &str) -> Result<Self, Self::Err> {
        match flag {
            "binary" => Ok(PhenotypeType::Binary),
            "quantitative" => Ok(PhenotypeType::Quantitative),
            _ => Err(format!(
                "Invalid trait type '{flag}'. Use 'binary' or 'quantitative'"
            )),
        }
    }
}

/// Result of combined phenotype detection and loading operation
///
/// This struct holds both the detected trait types and the loaded phenotype data,
/// enabling a single-load optimization pattern.
#[derive(Debug, Default)]
pub struct PhenotypeLoadResult {
    /// Map of phenotype_id -> detected trait type
    pub trait_types: HashMap<String, PhenotypeType>,
    /// Binary phenotypes loaded as bitmaps
    pub binary_phenotypes: Vec<PhenotypeBitmap>,
    /// Quantitative phenotypes loaded as continuous values with missing masks
    pub quantitative_phenotypes: HashMap<String, (Array1<f64>, Vec<bool>)>,
}

impl PhenotypeLoadResult {
    /// Remove the phenotypes that none of the repository's `n_samples`
    /// samples has a value for, and return their ids in sorted order. A
    /// wide table returns such a column under every trait rule; each
    /// analysis decides how to report it.
    pub fn take_unobserved(&mut self, n_samples: usize) -> Vec<String> {
        let mut unobserved = Vec::new();
        self.binary_phenotypes.retain(|phenotype| {
            let observed = phenotype.missing.cardinality() < n_samples as u64;
            if !observed {
                unobserved.push(phenotype.id.clone());
            }
            observed
        });
        self.quantitative_phenotypes.retain(|id, (_, missing)| {
            let observed = missing.iter().any(|missing| !missing);
            if !observed {
                unobserved.push(id.clone());
            }
            observed
        });
        for id in &unobserved {
            self.trait_types.remove(id);
        }
        unobserved.sort();
        unobserved
    }
}

/// Detect phenotype type from continuous data
pub fn detect_phenotype_type(phenotype: &Array1<f64>) -> PhenotypeType {
    let mut first_value: Option<f64> = None;
    let mut second_value: Option<f64> = None;

    for &value in phenotype.iter() {
        if !value.is_finite() {
            continue;
        }

        match (first_value, second_value) {
            (None, None) => {
                first_value = Some(value);
            }
            (Some(first), None) => {
                if (value - first).abs() > 1e-10 {
                    second_value = Some(value);
                }
            }
            (Some(first), Some(second)) => {
                if (value - first).abs() > 1e-10 && (value - second).abs() > 1e-10 {
                    // Found a third unique value
                    return PhenotypeType::Quantitative;
                }
            }
            (None, Some(_)) => unreachable!(), // Impossible: can't have second without first
        }
    }

    match (first_value, second_value) {
        (Some(_), Some(_)) => PhenotypeType::Binary, // Exactly 2 unique values
        (Some(_), None) => PhenotypeType::Quantitative, // Only 1 unique value
        (None, None) => PhenotypeType::Quantitative, // No finite values
        (None, Some(_)) => unreachable!(),           // Impossible: can't have second without first
    }
}

/// Note: PhenotypeBitmap is specifically designed for Binary Traits (BTs)
/// - cases: bitmap of case samples (meaningful only for BTs)
/// - missing: bitmap of missing samples (used for both BTs and QTs)
///
/// For Quantitative Traits (QTs):
/// - Only the missing bitmap is meaningful
/// - Actual quantitative values must be stored separately as continuous data
/// - Cannot reliably detect trait type from bitmap structure alone
///
/// Interface for accessing phenotype data with explicit trait type support
///
/// This repository supports both Binary Traits (BTs) and Quantitative Traits (QTs):
/// - Binary traits: Use get_binary_phenotypes methods (returns PhenotypeBitmap with cases/controls as bitmaps)  
/// - Quantitative traits: Use get_quantitative_phenotypes methods (returns continuous Array1<f64> values)
/// - Trait type detection: Repository can auto-detect appropriate method based on data type
///
/// ARCHITECTURAL FIX: Method names now explicitly indicate trait type to prevent misuse
pub trait PhenotypeRepository: Send + Sync {
    /// Get all binary phenotypes as bitmaps (for binary traits only)
    ///
    /// Returns PhenotypeBitmap objects where:
    /// - cases bitmap contains sample indices with phenotype value = 1 (cases)
    /// - missing bitmap contains sample indices with missing/invalid data
    /// - Non-case samples (controls) are implied (not in either bitmap)
    fn get_binary_phenotypes(&self) -> Result<Vec<PhenotypeBitmap>, Box<dyn Error>>;

    /// Get specific binary phenotypes by ID as bitmaps (for binary traits only)
    ///
    /// Returns PhenotypeBitmap objects for the specified phenotype IDs.
    /// This method should only be called for phenotypes known to be binary.
    fn get_binary_phenotypes_by_ids(
        &self,
        ids: &[String],
    ) -> Result<Vec<PhenotypeBitmap>, Box<dyn Error>>;

    /// Get quantitative phenotype values by ID (preserves continuous values)
    ///
    /// Returns HashMap of phenotype_id -> (sample_values, missing_mask) where:
    /// - sample_values: Array1<f64> containing continuous phenotype values
    /// - missing_mask: Vec<bool> where missing_mask[i] = true if sample i has missing phenotype data
    ///
    /// This method should only be called for phenotypes known to be quantitative.
    fn get_quantitative_phenotypes(
        &self,
        ids: &[String],
    ) -> Result<std::collections::HashMap<String, (Array1<f64>, Vec<bool>)>, Box<dyn Error>> {
        // Default implementation: Not supported - repository only handles binary traits
        Err(format!(
            "Repository does not support quantitative trait loading. {} phenotypes requested",
            ids.len()
        )
        .into())
    }

    /// Check if repository supports quantitative trait loading
    fn supports_quantitative_traits(&self) -> bool {
        false
    }

    /// Auto-detect trait types for given phenotype IDs
    ///
    /// Returns HashMap of phenotype_id -> PhenotypeType (Binary/Quantitative/Detect)
    /// This allows callers to choose the appropriate loading method.
    ///
    /// Default implementation: Load as binary first, then apply detection logic
    fn detect_trait_types(
        &self,
        ids: &[String],
    ) -> Result<std::collections::HashMap<String, PhenotypeType>, Box<dyn Error>> {
        // Load phenotypes as binary first (this works for both BT and QT)
        let phenotype_bitmaps = self.get_binary_phenotypes_by_ids(ids)?;
        let mut result = std::collections::HashMap::new();

        for phenotype_bitmap in phenotype_bitmaps {
            // Convert bitmap to array for detection
            let phenotype_array = convert_phenotype_bitmap_to_array(&phenotype_bitmap)?;

            // Apply centralized detection logic
            let detected_type = detect_phenotype_type(&phenotype_array);

            result.insert(phenotype_bitmap.id, detected_type);
        }

        Ok(result)
    }

    /// Get available phenotype IDs without loading full data (schema-only)
    ///
    /// This is efficient for discovery when you only need to know which phenotypes exist.
    /// Default implementation falls back to loading all phenotypes (inefficient).
    fn get_available_phenotype_ids(&self) -> Result<Vec<String>, Box<dyn Error>> {
        // Default implementation: Load all phenotypes and extract IDs (inefficient)
        // Implementations should override with schema-only access
        let phenotypes = self.get_binary_phenotypes()?;
        Ok(phenotypes.into_iter().map(|p| p.id).collect())
    }

    /// Combined trait detection and data loading (single load operation)
    ///
    /// This method detects trait types and loads the appropriate data in a single pass,
    /// avoiding redundant data loading. Returns a PhenotypeLoadResult containing:
    /// - trait_types: detected type for each phenotype
    /// - binary_phenotypes: phenotypes detected as binary, loaded as bitmaps
    /// - quantitative_phenotypes: phenotypes detected as quantitative, loaded as continuous values
    ///
    /// Default implementation: Uses detect_trait_types + separate loading (2 loads, not optimized)
    fn detect_and_load_phenotypes(
        &self,
        ids: &[String],
    ) -> Result<PhenotypeLoadResult, Box<dyn Error>> {
        // Default implementation - not optimized, loads data twice
        // Repositories should override with single-load implementation
        let detected_trait_types = self.detect_trait_types(ids)?;

        let mut binary_ids = Vec::new();
        let mut quantitative_ids = Vec::new();

        // Check upfront if we can load quantitative traits
        let can_load_quantitative = self.supports_quantitative_traits();

        for (id, trait_type) in &detected_trait_types {
            match trait_type {
                PhenotypeType::Binary => binary_ids.push(id.clone()),
                PhenotypeType::Quantitative => {
                    if can_load_quantitative {
                        quantitative_ids.push(id.clone());
                    } else {
                        // Repository doesn't support QT loading - fall back to binary
                        binary_ids.push(id.clone());
                    }
                }
                PhenotypeType::Detect => binary_ids.push(id.clone()), // Fallback to binary
            }
        }

        let binary_phenotypes = if binary_ids.is_empty() {
            Vec::new()
        } else {
            self.get_binary_phenotypes_by_ids(&binary_ids)?
        };

        let quantitative_phenotypes = if quantitative_ids.is_empty() {
            HashMap::new()
        } else {
            self.get_quantitative_phenotypes(&quantitative_ids)?
        };

        // Build final trait_types to reflect actual loaded data types
        // If a phenotype was detected as Quantitative but loaded as Binary (due to lack of QT support),
        // update trait_types to reflect the actual loaded type for consistency
        let mut trait_types = HashMap::with_capacity(detected_trait_types.len());
        for (id, detected_type) in detected_trait_types {
            let actual_type = match detected_type {
                PhenotypeType::Quantitative if !can_load_quantitative => PhenotypeType::Binary,
                other => other,
            };
            trait_types.insert(id, actual_type);
        }

        Ok(PhenotypeLoadResult {
            trait_types,
            binary_phenotypes,
            quantitative_phenotypes,
        })
    }

    /// Get the original sample IDs used to create the phenotype bitmaps
    /// This is needed to map bitmap indices to actual sample IDs
    fn get_original_sample_ids(&self) -> &[String];

    /// Upper bound on the transient bytes one phenotype adds to a load.
    ///
    /// The default is a conservative guess for repositories that do not know
    /// their table's row count: 49 bytes per listed sample, as if the table
    /// held one row per sample. Repositories whose tables can hold more rows
    /// than listed samples override it.
    fn load_bytes_per_phenotype(&self) -> Result<usize, Box<dyn Error>> {
        Ok(self
            .get_original_sample_ids()
            .len()
            .saturating_mul(DEFAULT_LOAD_BYTES_PER_SAMPLE))
    }

    /// Bytes a load holds beside its phenotypes, whatever their number:
    /// for a wide table, the largest footer a load must parse.
    fn load_overhead_bytes(&self) -> Result<usize, Box<dyn Error>> {
        Ok(0)
    }

    /// Load `chunks` in order as one pass under [`load_phenotypes`]'s rule,
    /// handing each chunk's result to `visit` before the next load.
    fn load_phenotype_chunks(
        &self,
        chunks: &mut dyn Iterator<Item = &[String]>,
        explicit_trait_type: Option<&PhenotypeType>,
        visit: &mut dyn FnMut(&[String], PhenotypeLoadResult) -> Result<(), Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        load_chunks(self, chunks, explicit_trait_type, visit)
    }

    /// Note: PhenotypeBitmap is specifically for Binary Traits (BTs)
    /// If you have PhenotypeBitmap data, you already know it represents binary phenotypes.
    /// For Quantitative Traits (QTs), use detect_phenotype_type() with the original continuous data.
    /// Get non-null sample IDs (samples that have phenotype data - cases OR controls)
    /// Default implementation finds samples that have data in ANY of the specified phenotypes
    /// COMPATIBILITY NOTE: This method assumes binary traits for backward compatibility.
    /// For quantitative traits, implement a custom version that uses get_quantitative_phenotypes().
    fn get_binary_non_null_sample_ids(
        &self,
        ids: &[String],
    ) -> Result<Vec<String>, Box<dyn Error>> {
        let phenotypes = self.get_binary_phenotypes_by_ids(ids)?;
        let original_sample_ids = self.get_original_sample_ids();

        if phenotypes.is_empty() {
            return Ok(Vec::new());
        }

        // Find samples that are missing in ALL phenotypes (intersection of missing sets)
        let mut missing_in_all_phenotypes: Option<indexmap::IndexSet<usize>> = None;

        for phenotype in &phenotypes {
            let current_missing: indexmap::IndexSet<usize> =
                phenotype.missing.iter().map(|idx| idx as usize).collect();

            if let Some(ref mut intersection) = missing_in_all_phenotypes {
                // Keep only samples that are missing in both current and previous phenotypes
                intersection.retain(|idx| current_missing.contains(idx));
            } else {
                // First phenotype - initialize with its missing samples
                missing_in_all_phenotypes = Some(current_missing);
            }
        }

        let samples_missing_in_all = missing_in_all_phenotypes.unwrap_or_default();

        // Non-null samples = original samples - samples missing in ALL phenotypes
        let non_null_sample_ids = original_sample_ids
            .iter()
            .enumerate()
            .filter_map(|(idx, sample_id)| {
                if samples_missing_in_all.contains(&idx) {
                    None // Sample is missing in ALL phenotypes
                } else {
                    Some(sample_id.clone()) // Sample has data in at least one phenotype
                }
            })
            .collect();

        Ok(non_null_sample_ids)
    }
}

fn load_chunks(
    repo: &(impl PhenotypeRepository + ?Sized),
    chunks: &mut dyn Iterator<Item = &[String]>,
    explicit_trait_type: Option<&PhenotypeType>,
    visit: &mut dyn FnMut(&[String], PhenotypeLoadResult) -> Result<(), Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    for ids in chunks {
        visit(ids, load_phenotypes(repo, ids, explicit_trait_type)?)?;
    }
    Ok(())
}

/// Per-sample bytes of [`PhenotypeRepository::load_bytes_per_phenotype`]'s
/// default guess.
const DEFAULT_LOAD_BYTES_PER_SAMPLE: usize = 49;

/// Load `ids` under the trait-type rule every phenotype load shares.
///
/// `None` and `Detect` auto-detect through
/// [`PhenotypeRepository::detect_and_load_phenotypes`]. `Binary` loads
/// bitmaps. `Quantitative` loads values, or bitmaps from a repository that
/// holds binary traits only. `trait_types` names the loaded ids only.
///
/// A wide table applies one value rule under every trait type: a null, NaN
/// or +-inf cell is missing. Binary rows of one sample combine (present if
/// any row is, a case if any row is); quantitative rows of one sample must
/// agree. See [`WidePhenotypeTable::load`].
///
/// The availability stream and every phenotype slice load through this one
/// rule, so a phenotype is classified the same way by both.
pub fn load_phenotypes(
    repo: &(impl PhenotypeRepository + ?Sized),
    ids: &[String],
    explicit_trait_type: Option<&PhenotypeType>,
) -> Result<PhenotypeLoadResult, Box<dyn Error>> {
    let loaded_as_quantitative = match explicit_trait_type {
        None | Some(PhenotypeType::Detect) => return repo.detect_and_load_phenotypes(ids),
        Some(PhenotypeType::Binary) => false,
        Some(PhenotypeType::Quantitative) if repo.supports_quantitative_traits() => true,
        Some(PhenotypeType::Quantitative) => {
            log::warn!(
                "Repository doesn't support quantitative traits - falling back to binary loading"
            );
            false
        }
    };
    if loaded_as_quantitative {
        let quantitative_phenotypes = repo.get_quantitative_phenotypes(ids)?;
        return Ok(PhenotypeLoadResult {
            trait_types: quantitative_phenotypes
                .keys()
                .map(|id| (id.clone(), PhenotypeType::Quantitative))
                .collect(),
            binary_phenotypes: Vec::new(),
            quantitative_phenotypes,
        });
    }
    let binary_phenotypes = repo.get_binary_phenotypes_by_ids(ids)?;
    Ok(PhenotypeLoadResult {
        trait_types: binary_phenotypes
            .iter()
            .map(|phenotype| (phenotype.id.clone(), PhenotypeType::Binary))
            .collect(),
        binary_phenotypes,
        quantitative_phenotypes: HashMap::new(),
    })
}

/// Convert PhenotypeBitmap to Array1<f64> for trait type detection
///
/// This function reconstructs the original phenotype values from bitmap representation:
/// - Missing samples → f64::NAN
/// - Case samples → 1.0
/// - Control samples (not in cases, not missing) → 0.0
///
/// Note: This assumes the original sample IDs are in sequential order (0, 1, 2, ...)
fn convert_phenotype_bitmap_to_array(
    phenotype_bitmap: &PhenotypeBitmap,
) -> Result<Array1<f64>, Box<dyn Error>> {
    // Determine the maximum sample index to size the array
    let max_case_idx = phenotype_bitmap.cases.maximum().unwrap_or(0) as usize;
    let max_missing_idx = phenotype_bitmap.missing.maximum().unwrap_or(0) as usize;
    let n_samples = std::cmp::max(max_case_idx, max_missing_idx) + 1;

    if n_samples == 0 {
        return Ok(Array1::zeros(0));
    }

    let mut phenotype_array = Array1::zeros(n_samples);

    // Set missing values to NaN
    for sample_idx in phenotype_bitmap.missing.iter() {
        let sample_idx = sample_idx as usize;
        if sample_idx < n_samples {
            phenotype_array[sample_idx] = f64::NAN;
        }
    }

    // Set case values to 1.0
    for sample_idx in phenotype_bitmap.cases.iter() {
        let sample_idx = sample_idx as usize;
        if sample_idx < n_samples {
            phenotype_array[sample_idx] = 1.0;
        }
    }

    // Control values remain as 0.0 (default initialization)

    Ok(phenotype_array)
}

use empiroar_identity::phenotype_io;
use empiroar_identity::wide_phenotype_table::{
    TraitRule, WidePhenotypeTable, DEFAULT_KEPT_SCAN_BUDGET, DEFAULT_PASS_SCAN_BUDGET,
};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

/// Repository implementation for phenotype data stored in Parquet files
pub struct ParquetPhenotypeRepository {
    /// Directory containing phenotype parquet files
    parquet_dir: PathBuf,
    /// Ordered list of sample IDs (must match the order used in phenotype data)
    ordered_sample_ids: Vec<String>,
    /// Name of the sample ID column in parquet files
    sample_id_column: String,
}

impl ParquetPhenotypeRepository {
    /// Create a new ParquetPhenotypeRepository
    ///
    /// # Arguments
    /// * `parquet_dir` - Path to directory containing phenotype parquet files
    /// * `ordered_sample_ids` - Ordered list of sample IDs (must match the order used in phenotype data)
    /// * `sample_id_column` - Name of the sample ID column in the parquet files [default: "person_id"]
    ///
    /// # Returns
    /// A new ParquetPhenotypeRepository
    pub fn new<P: AsRef<Path>>(
        parquet_dir: P,
        ordered_sample_ids: Vec<String>,
        sample_id_column: Option<String>,
    ) -> Self {
        Self {
            parquet_dir: parquet_dir.as_ref().to_path_buf(),
            ordered_sample_ids,
            sample_id_column: sample_id_column.unwrap_or_else(|| "person_id".to_string()),
        }
    }
}

impl PhenotypeRepository for ParquetPhenotypeRepository {
    fn get_binary_phenotypes(&self) -> Result<Vec<PhenotypeBitmap>, Box<dyn Error>> {
        // Use the existing function to read all binary phenotypes from the directory
        let result = phenotype_io::phenotype_parquet_to_bitmaps_filtered(
            &self.parquet_dir,
            &self.ordered_sample_ids,
            None,
            &self.sample_id_column,
        )?;

        Ok(result)
    }

    fn get_binary_phenotypes_by_ids(
        &self,
        ids: &[String],
    ) -> Result<Vec<PhenotypeBitmap>, Box<dyn Error>> {
        // Use the existing function with filter to read only requested binary phenotypes
        let result = phenotype_io::phenotype_parquet_to_bitmaps_filtered(
            &self.parquet_dir,
            &self.ordered_sample_ids,
            Some(ids),
            &self.sample_id_column,
        )?;

        Ok(result)
    }

    fn get_original_sample_ids(&self) -> &[String] {
        &self.ordered_sample_ids
    }
}

/// Wide phenotype table: a parquet file or directory, or one local delimited file.
///
/// The type name stays `ParquetWidePhenotypeRepo`. Container detection is
/// `TabularSource`. Each file has a schema where:
/// - sample_id_column contains sample IDs (configurable column name)
/// - All other columns are phenotype values (column name = phenotype ID)
pub struct ParquetWidePhenotypeRepo {
    /// Phenotype table path: parquet file, parquet directory, or one local delimited file
    parquet_dir: PathBuf,
    /// The table, opened on first use and kept for every later load: each
    /// shard's sample-id column is read once, and scans within budget keep
    /// their parsed footers.
    table: OnceLock<WidePhenotypeTable>,
    /// Ordered list of sample IDs (must match the order used in phenotype data)
    ordered_sample_ids: Arc<[String]>,
    /// Name of the sample ID column
    sample_id_column: String,
    /// Estimated bytes of parsed footers kept across loads.
    kept_scan_budget: usize,
    /// Estimated bytes of parsed footers one availability pass may hold.
    pass_scan_budget: usize,
}

impl ParquetWidePhenotypeRepo {
    /// Create a new ParquetWidePhenotypeRepo
    ///
    /// # Arguments
    /// * `parquet_dir` - Parquet file or directory, or one local delimited file (.csv, .tsv, .txt, or extensionless)
    /// * `ordered_sample_ids` - Ordered list of sample IDs (must match the order used in phenotype data)
    /// * `sample_id_column` - Name of the sample ID column [default: "person_id"]
    ///
    /// # Returns
    /// A new ParquetWidePhenotypeRepo
    pub fn new<P: AsRef<Path>>(
        parquet_dir: P,
        ordered_sample_ids: Vec<String>,
        sample_id_column: Option<String>,
    ) -> Self {
        Self {
            parquet_dir: parquet_dir.as_ref().to_path_buf(),
            table: OnceLock::new(),
            ordered_sample_ids: ordered_sample_ids.into(),
            sample_id_column: sample_id_column.unwrap_or_else(|| "person_id".to_string()),
            kept_scan_budget: DEFAULT_KEPT_SCAN_BUDGET,
            pass_scan_budget: DEFAULT_PASS_SCAN_BUDGET,
        }
    }

    /// Keep parsed footers across loads up to `bytes` (estimated); zero
    /// opens each shard once per load that reads it. Set before the first
    /// load.
    pub fn with_kept_scan_budget(mut self, bytes: usize) -> Self {
        self.kept_scan_budget = bytes;
        self
    }

    /// Hold parsed footers during one [`Self::load_phenotype_chunks`] pass
    /// up to `bytes` (estimated); [`DEFAULT_PASS_SCAN_BUDGET`] unless set.
    /// May be set after the table is open.
    pub fn with_pass_scan_budget(mut self, bytes: usize) -> Self {
        self.pass_scan_budget = bytes;
        self
    }

    /// Estimated footer bytes of each shard a pass holds when its budget
    /// fits every shard that keeps no scan, in shard order.
    pub fn pass_scan_footers(&self) -> std::io::Result<Vec<usize>> {
        self.table()?.pass_scan_footers()
    }

    /// Table scans this repository has opened.
    pub fn scans_opened(&self) -> usize {
        self.table.get().map_or(0, WidePhenotypeTable::scans_opened)
    }

    /// Estimated bytes of the scans kept across loads.
    pub fn kept_scan_bytes(&self) -> usize {
        self.table
            .get()
            .map_or(0, WidePhenotypeTable::kept_scan_bytes)
    }

    fn table(&self) -> std::io::Result<&WidePhenotypeTable> {
        if let Some(table) = self.table.get() {
            return Ok(table);
        }
        let opened = WidePhenotypeTable::open_with_kept_scan_budget(
            &self.parquet_dir,
            Arc::clone(&self.ordered_sample_ids),
            &self.sample_id_column,
            self.kept_scan_budget,
        )?;
        Ok(self.table.get_or_init(|| opened))
    }
}

impl PhenotypeRepository for ParquetWidePhenotypeRepo {
    fn get_binary_phenotypes(&self) -> Result<Vec<PhenotypeBitmap>, Box<dyn Error>> {
        Ok(self.table()?.load(None, TraitRule::Binary)?.0)
    }

    fn get_binary_phenotypes_by_ids(
        &self,
        ids: &[String],
    ) -> Result<Vec<PhenotypeBitmap>, Box<dyn Error>> {
        Ok(self.table()?.load(Some(ids), TraitRule::Binary)?.0)
    }

    fn get_quantitative_phenotypes(
        &self,
        ids: &[String],
    ) -> Result<HashMap<String, (Array1<f64>, Vec<bool>)>, Box<dyn Error>> {
        Ok(self.table()?.load(Some(ids), TraitRule::Quantitative)?.1)
    }

    fn supports_quantitative_traits(&self) -> bool {
        true
    }

    /// Get phenotype IDs using schema-only access (no data loading).
    ///
    /// Discovery shares [`empiroar_identity::tabular::TabularSource`] with the
    /// wide data loaders so parquet, remote parquet, and local delimited
    /// inputs cannot drift on what counts as a table.
    fn get_available_phenotype_ids(&self) -> Result<Vec<String>, Box<dyn Error>> {
        Ok(self.table()?.phenotype_ids()?)
    }

    fn load_bytes_per_phenotype(&self) -> Result<usize, Box<dyn Error>> {
        Ok(self.table()?.load_bytes_per_phenotype()?)
    }

    fn load_overhead_bytes(&self) -> Result<usize, Box<dyn Error>> {
        Ok(self.table()?.transient_scan_bytes()?)
    }

    /// One pass: each shard's scan is opened once for every chunk, within
    /// the repository's pass budget.
    fn load_phenotype_chunks(
        &self,
        chunks: &mut dyn Iterator<Item = &[String]>,
        explicit_trait_type: Option<&PhenotypeType>,
        visit: &mut dyn FnMut(&[String], PhenotypeLoadResult) -> Result<(), Box<dyn Error>>,
    ) -> Result<(), Box<dyn Error>> {
        self.table()?.hold_scans_during(self.pass_scan_budget, || {
            load_chunks(self, chunks, explicit_trait_type, visit)
        })
    }

    /// Single-pass detection and data loading: each requested column is read
    /// once and classified from every shard. See [`WidePhenotypeTable::load`].
    fn detect_and_load_phenotypes(
        &self,
        ids: &[String],
    ) -> Result<PhenotypeLoadResult, Box<dyn Error>> {
        let (binary_phenotypes, quantitative_phenotypes) =
            self.table()?.load(Some(ids), TraitRule::Detect)?;

        let mut trait_types = HashMap::with_capacity(ids.len());
        for pheno in &binary_phenotypes {
            trait_types.insert(pheno.id.clone(), PhenotypeType::Binary);
        }
        for id in quantitative_phenotypes.keys() {
            trait_types.insert(id.clone(), PhenotypeType::Quantitative);
        }

        Ok(PhenotypeLoadResult {
            trait_types,
            binary_phenotypes,
            quantitative_phenotypes,
        })
    }

    fn get_original_sample_ids(&self) -> &[String] {
        &self.ordered_sample_ids
    }
}

#[cfg(test)]
mod tests {
    use super::PhenotypeType;

    #[test]
    fn trait_type_spellings_parse_to_one_rule() {
        for (flag, expected) in [
            ("binary", PhenotypeType::Binary),
            ("quantitative", PhenotypeType::Quantitative),
        ] {
            assert_eq!(flag.parse::<PhenotypeType>().unwrap(), expected, "{flag}");
        }
        for refused in [
            "",
            "bt",
            "qt",
            "Binary",
            "Quantitative",
            " binary",
            "detect",
            "auto",
        ] {
            let error = refused.parse::<PhenotypeType>().unwrap_err();
            assert!(error.contains(&format!("'{refused}'")), "{error}");
        }
    }
}
