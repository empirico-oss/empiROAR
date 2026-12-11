//! Phenotype and covariate load onto the intersected sample list.
//!
//! Binary columns come from the phenotype bitmap. Quantitative columns are
//! aligned, then mean-centered with NaN positions preserved.

use crate::entities::WgrError;
use empiroar_core::phenotype::PhenotypeBitmap;
use empiroar_identity::variant_utils::SampleSet;
use empiroar_repos::phenotype_repo::{load_phenotypes, PhenotypeLoadResult, PhenotypeType};
use log::{debug, info, warn};
use ndarray::{Array1, Array2};
use std::collections::{HashMap, HashSet};

use super::DefaultWgrRunner;

impl DefaultWgrRunner {
    /// Load phenotype data under `trait_type`, the rule the sample
    /// intersection and gwas use: `Detect` classifies each phenotype, and an
    /// explicit type loads every phenotype as that type.
    ///
    /// Returns the vectors on the intersected samples and the ids loaded as
    /// binary.
    pub(crate) fn load_phenotype_data(
        &self,
        phenotype_ids: Option<&[String]>,
        trait_type: &PhenotypeType,
    ) -> Result<(HashMap<String, Array1<f64>>, HashSet<String>), WgrError> {
        let phenotype_repo = self.phenotype_repository.as_ref().ok_or_else(|| {
            WgrError::IntegrationError("No phenotype repository configured".to_string())
        })?;

        info!(
            "Loading phenotype data for {} intersected samples",
            self.master_sample_ids.len()
        );

        let requested_ids: Vec<String> = if let Some(ids) = phenotype_ids {
            info!("Loading {} specific phenotypes", ids.len());
            ids.to_vec()
        } else {
            info!("Loading all phenotypes - discovering phenotype IDs via schema-only method");
            phenotype_repo.get_available_phenotype_ids().map_err(|e| {
                WgrError::IntegrationError(format!("Failed to discover phenotypes: {}", e))
            })?
        };

        if requested_ids.is_empty() {
            return Err(WgrError::InvalidInput("No phenotypes found".to_string()));
        }

        let expected_samples = self.master_sample_ids.len();
        let mut final_phenotypes = HashMap::new();

        let load_start = std::time::Instant::now();
        let mut load_result =
            load_phenotypes(phenotype_repo.as_ref(), &requested_ids, Some(trait_type)).map_err(
                |e| WgrError::IntegrationError(format!("Failed to load phenotypes: {}", e)),
            )?;
        let n_repo_samples = phenotype_repo.get_original_sample_ids().len();
        for phenotype_id in load_result.take_unobserved(n_repo_samples) {
            warn!("Skipping phenotype '{phenotype_id}': no sample has a value");
        }

        let PhenotypeLoadResult {
            trait_types,
            binary_phenotypes,
            quantitative_phenotypes,
        } = load_result;

        let binary_phenotype_ids: HashSet<String> =
            binary_phenotypes.iter().map(|p| p.id.clone()).collect();
        for phenotype_bitmap in &binary_phenotypes {
            info!("   Phenotype {}: Binary", phenotype_bitmap.id);
            let phenotype_array =
                self.convert_phenotype_bitmap_to_array_simple(phenotype_bitmap)?;
            final_phenotypes.insert(phenotype_bitmap.id.clone(), phenotype_array);
        }

        for (phenotype_id, (values, missing_mask)) in quantitative_phenotypes {
            info!(
                "   Phenotype {}: Quantitative (NaN-aware mean centering applied)",
                phenotype_id
            );
            let phenotype_array =
                self.align_quantitative_phenotype_to_samples(&values, &missing_mask)?;
            let mean_centered = Self::nan_aware_mean_center(&phenotype_array);
            final_phenotypes.insert(phenotype_id, mean_centered);
        }

        debug!("   Trait type classifications: {:?}", trait_types);
        info!(
            "   Phenotype load ({trait_type:?}) completed in {:.3}s",
            load_start.elapsed().as_secs_f64()
        );

        if !final_phenotypes.is_empty() {
            info!(
                "Loaded {} phenotypes for {} samples",
                final_phenotypes.len(),
                expected_samples
            );
            return Ok((final_phenotypes, binary_phenotype_ids));
        }

        Err(WgrError::InvalidInput(
            "No phenotypes could be loaded".to_string(),
        ))
    }

    /// Convert phenotype bitmap to array - INTERSECTION-BASED VERSION (using computed sample intersection)
    pub(crate) fn convert_phenotype_bitmap_to_array_simple(
        &self,
        phenotype_bitmap: &PhenotypeBitmap,
    ) -> Result<Array1<f64>, WgrError> {
        let n_intersected_samples = self.master_sample_ids.len();
        let mut phenotype_array = Array1::zeros(n_intersected_samples);

        debug!(
            "Converting phenotype bitmap for {} intersected samples",
            n_intersected_samples
        );

        // CRITICAL FIX: Map from full phenotype repo sample space to intersected sample space
        // Get the original sample IDs from the phenotype repository
        let phenotype_repo = self.phenotype_repository.as_ref().ok_or_else(|| {
            WgrError::IntegrationError("No phenotype repository configured".to_string())
        })?;
        let original_sample_ids = phenotype_repo.get_original_sample_ids();

        // Create mapping from original sample index to intersected sample index using SampleSet helper
        let original_to_intersected =
            SampleSet::create_index_mapping(original_sample_ids, &self.master_sample_ids);

        debug!(
            "Created sample mapping: {} original samples → {} intersected samples",
            original_sample_ids.len(),
            n_intersected_samples
        );

        // Process missing values (set to NaN) with proper index mapping
        for original_sample_idx in phenotype_bitmap.missing.iter() {
            let original_sample_idx = original_sample_idx as usize;
            if let Some(&intersected_idx) = original_to_intersected.get(&original_sample_idx) {
                phenotype_array[intersected_idx] = f64::NAN;
            }
            // Skip samples that are not in the intersection (this is expected)
        }

        // Process case values (set to 1.0) with proper index mapping
        for original_sample_idx in phenotype_bitmap.cases.iter() {
            let original_sample_idx = original_sample_idx as usize;
            if let Some(&intersected_idx) = original_to_intersected.get(&original_sample_idx) {
                phenotype_array[intersected_idx] = 1.0;
            }
            // Skip samples that are not in the intersection (this is expected)
        }

        Ok(phenotype_array)
    }

    /// Align quantitative phenotype data to intersected samples
    /// Takes continuous phenotype values and missing mask, returns aligned Array1<f64>
    pub(crate) fn align_quantitative_phenotype_to_samples(
        &self,
        values: &Array1<f64>,
        missing_mask: &[bool],
    ) -> Result<Array1<f64>, WgrError> {
        let n_intersected_samples = self.master_sample_ids.len();
        let mut phenotype_array = Array1::zeros(n_intersected_samples);

        debug!(
            "Aligning quantitative phenotype: {} original samples → {} intersected samples",
            values.len(),
            n_intersected_samples
        );

        // Get the original sample IDs from the phenotype repository
        let phenotype_repo = self.phenotype_repository.as_ref().ok_or_else(|| {
            WgrError::IntegrationError("No phenotype repository configured".to_string())
        })?;
        let original_sample_ids = phenotype_repo.get_original_sample_ids();

        if values.len() != original_sample_ids.len()
            || missing_mask.len() != original_sample_ids.len()
        {
            return Err(WgrError::InvalidInput(format!(
                "Quantitative phenotype data length mismatch: values={}, missing={}, sample_ids={}",
                values.len(),
                missing_mask.len(),
                original_sample_ids.len()
            )));
        }

        // Create mapping from original sample index to intersected sample index using SampleSet helper
        let original_to_intersected =
            SampleSet::create_index_mapping(original_sample_ids, &self.master_sample_ids);

        debug!(
            "Created sample mapping: {} original samples → {} intersected samples",
            original_sample_ids.len(),
            n_intersected_samples
        );

        // Align quantitative values to intersected sample space
        for (original_idx, &value) in values.iter().enumerate() {
            if let Some(&intersected_idx) = original_to_intersected.get(&original_idx) {
                if missing_mask[original_idx] {
                    phenotype_array[intersected_idx] = f64::NAN; // Missing value
                } else {
                    phenotype_array[intersected_idx] = value; // Preserve original quantitative value
                }
            }
        }

        Ok(phenotype_array)
    }

    /// Load covariate data - DYNAMIC ALIGNMENT VERSION (repositories handle alignment at runtime)
    pub(crate) fn load_covariate_data(&self) -> Result<Array2<f64>, WgrError> {
        let covariate_repo = self.covariate_repository.as_ref().ok_or_else(|| {
            WgrError::IntegrationError("No covariate repository configured".to_string())
        })?;

        info!(
            "Loading covariate data for {} samples",
            self.master_sample_ids.len()
        );

        // DYNAMIC ALIGNMENT: Use repository's dynamic alignment capability
        let covariates_df = covariate_repo
            .get_aligned_covariates(&self.master_sample_ids)
            .map_err(|e| {
                WgrError::IntegrationError(format!("Failed to load aligned covariates: {}", e))
            })?;

        debug!(
            "Covariate DataFrame shape: {}x{}",
            covariates_df.height(),
            covariates_df.width()
        );

        // Verify alignment was successful (defensive check - should always pass after proper intersection)
        if covariates_df.height() != self.master_sample_ids.len() {
            return Err(WgrError::InvalidInput(format!(
                "INTERNAL ERROR: Covariate alignment mismatch after sample intersection. \
            DataFrame has {} samples but {} master samples expected. \
            This indicates a bug in sample intersection logic - please report.",
                covariates_df.height(),
                self.master_sample_ids.len()
            )));
        }

        // The repository validates covariate dtypes; only ID columns are excluded here.
        let sample_id_column = covariate_repo.sample_id_column();
        let covariate_columns: Vec<String> =
            empiroar_repos::covariate_repo::extract_covariate_names(&covariates_df)
                .into_iter()
                .filter(|name| name != sample_id_column)
                .collect();

        if covariate_columns.is_empty() {
            return Err(WgrError::InvalidInput(
                "No covariate columns found".to_string(),
            ));
        }

        let n_samples = covariates_df.height();
        let n_covariates = covariate_columns.len();

        debug!(
            "Converting {} covariate columns for {} aligned samples",
            n_covariates, n_samples
        );

        // SIMPLIFIED: Direct conversion since samples are already aligned
        let mut covariate_matrix = Array2::zeros((n_samples, n_covariates));

        // Process each covariate column directly (no index remapping needed)
        for (col_idx, col_name) in covariate_columns.iter().enumerate() {
            let column = covariates_df.column(col_name).map_err(|e| {
                WgrError::IntegrationError(format!("Failed to get column {}: {}", col_name, e))
            })?;

            let casted = column
                .cast(&polars::prelude::DataType::Float64)
                .map_err(|e| {
                    WgrError::IntegrationError(format!("Failed to convert {col_name} to f64: {e}"))
                })?;
            let float_series = casted.f64().map_err(|e| {
                WgrError::IntegrationError(format!("Failed to read {col_name} as f64: {e}"))
            })?;
            let column_data: Vec<f64> = float_series
                .iter()
                .enumerate()
                .map(|(idx, opt_val)| match opt_val {
                    Some(v) if v.is_finite() => Ok(v),
                    Some(_) => Err(WgrError::InvalidInput(format!(
                        "Non-finite value in covariate '{col_name}' at sample index {idx}"
                    ))),
                    None => Err(WgrError::InvalidInput(format!(
                        "Null value in covariate '{col_name}' at sample index {idx}"
                    ))),
                })
                .collect::<Result<Vec<f64>, WgrError>>()?;

            // SIMPLIFIED: Direct assignment since order is already correct
            for (sample_idx, &value) in column_data.iter().enumerate() {
                if sample_idx < n_samples {
                    covariate_matrix[[sample_idx, col_idx]] = value;
                }
            }
        }

        debug!(
            "Covariate matrix loaded with aligned samples: {}x{}",
            covariate_matrix.nrows(),
            covariate_matrix.ncols()
        );

        info!("Loaded covariates matrix: {}x{}", n_samples, n_covariates);

        Ok(covariate_matrix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_repos::phenotype_repo::{ParquetWidePhenotypeRepo, PhenotypeRepository};
    use polars::prelude::*;
    use std::collections::BTreeMap;
    use std::path::Path;
    use std::sync::Arc;

    /// Row shards: `qt` holds a stored NaN for S1 and S3 twice with one
    /// value; `bt` is 0/1 and `bt12` 1/2-coded, each with a null; `amb`
    /// holds 0, 2 and a null, which no binary coding reads; `empty` has no
    /// value for any sample.
    fn write_row_shards(dir: &Path) {
        let shards = [
            (
                "a.parquet",
                df!(
                    "eid" => ["S0", "S1", "S2", "S3"],
                    "qt" => [Some(22.5), Some(f64::NAN), Some(31.0), Some(27.0)],
                    "bt" => [Some(0.0), Some(1.0), None, Some(1.0)],
                    "bt12" => [Some(1.0), Some(2.0), None, Some(2.0)],
                    "amb" => [Some(0.0), Some(2.0), None, Some(0.0)],
                    "empty" => [None::<f64>, None, None, None],
                ),
            ),
            (
                "b.parquet",
                df!(
                    "eid" => ["S3", "S4", "S5"],
                    "qt" => [Some(27.0), None, Some(19.5)],
                    "bt" => [Some(1.0), Some(0.0), Some(1.0)],
                    "bt12" => [Some(2.0), Some(1.0), Some(2.0)],
                    "amb" => [Some(0.0), Some(0.0), Some(2.0)],
                    "empty" => [None::<f64>, None, None],
                ),
            ),
        ];
        for (name, frame) in shards {
            let mut frame = frame.unwrap();
            ParquetWriter::new(std::fs::File::create(dir.join(name)).unwrap())
                .finish(&mut frame)
                .unwrap();
        }
    }

    /// Present flags per phenotype over the master samples, and case flags
    /// per binary phenotype.
    type Masks = (BTreeMap<String, Vec<bool>>, BTreeMap<String, Vec<bool>>);

    /// The masks of the phenotypes gwas loads: `load_phenotypes` under
    /// `rule`, without phenotypes no sample has a value for.
    fn gwas_masks(
        repo: &ParquetWidePhenotypeRepo,
        ids: &[String],
        rule: &PhenotypeType,
        master: &[String],
    ) -> Masks {
        let mut load = load_phenotypes(repo, ids, Some(rule)).unwrap();
        load.take_unobserved(repo.get_original_sample_ids().len());
        let index: HashMap<&str, u32> = repo
            .get_original_sample_ids()
            .iter()
            .enumerate()
            .map(|(i, id)| (id.as_str(), i as u32))
            .collect();
        let at = |id: &String| index[id.as_str()];
        let flags = |set: &croaring::Bitmap| -> Vec<bool> {
            master.iter().map(|id| set.contains(at(id))).collect()
        };
        let mut present = BTreeMap::new();
        let mut cases = BTreeMap::new();
        for bitmap in &load.binary_phenotypes {
            let missing = flags(&bitmap.missing);
            present.insert(bitmap.id.clone(), missing.iter().map(|m| !m).collect());
            cases.insert(bitmap.id.clone(), flags(&bitmap.cases));
        }
        for (id, (_, missing)) in &load.quantitative_phenotypes {
            let observed = master.iter().map(|s| !missing[at(s) as usize]).collect();
            present.insert(id.clone(), observed);
        }
        (present, cases)
    }

    /// The masks of wgr's fit vectors: present where a value is not NaN,
    /// and, for the ids fitted as binary, a case where the value is 1.
    fn wgr_masks(vectors: &HashMap<String, Array1<f64>>, binary: &HashSet<String>) -> Masks {
        let flags = |values: &Array1<f64>, keep: fn(f64) -> bool| -> Vec<bool> {
            values.iter().map(|&v| keep(v)).collect()
        };
        let present = vectors
            .iter()
            .map(|(id, values)| (id.clone(), flags(values, |v| !v.is_nan())))
            .collect();
        let cases = vectors
            .iter()
            .filter(|(id, _)| binary.contains(*id))
            .map(|(id, values)| (id.clone(), flags(values, |v| v == 1.0)))
            .collect();
        (present, cases)
    }

    /// wgr's model-fit load and gwas's load agree, under every rule, on
    /// which samples each phenotype has, on which phenotypes load as
    /// binary, and on skipping a phenotype no sample has a value for; and
    /// both refuse a non-0/1/2 column under `--trait-type binary`.
    #[test]
    fn wgr_fits_the_samples_and_types_gwas_loads() {
        let temp = tempfile::tempdir().unwrap();
        write_row_shards(temp.path());
        let all: Vec<String> = (0..6).map(|i| format!("S{i}")).collect();
        let repo = Arc::new(ParquetWidePhenotypeRepo::new(
            temp.path(),
            all,
            Some("eid".to_string()),
        ));
        let master: Vec<String> = ["S5", "S0", "S1", "S2", "S3"].map(String::from).to_vec();
        let runner = DefaultWgrRunner {
            phenotype_repository: Some(Arc::clone(&repo) as Arc<dyn PhenotypeRepository>),
            master_sample_ids: master.clone(),
            ..DefaultWgrRunner::new()
        };
        let ids = |names: &[&str]| -> Vec<String> { names.iter().map(|n| n.to_string()).collect() };
        for (rule, names) in [
            (
                PhenotypeType::Detect,
                ids(&["qt", "bt", "bt12", "amb", "empty"]),
            ),
            (
                PhenotypeType::Quantitative,
                ids(&["qt", "bt", "bt12", "amb", "empty"]),
            ),
            (PhenotypeType::Binary, ids(&["bt", "bt12", "empty"])),
        ] {
            let (vectors, wgr_binary) = runner.load_phenotype_data(Some(&names), &rule).unwrap();
            let (wgr_present, wgr_cases) = wgr_masks(&vectors, &wgr_binary);
            let (gwas_present, gwas_cases) = gwas_masks(&repo, &names, &rule, &master);
            assert_eq!(wgr_present, gwas_present, "{rule:?}: samples");
            assert_eq!(wgr_cases, gwas_cases, "{rule:?}: binary ids and cases");
            assert!(!wgr_present.contains_key("empty"), "{rule:?}");
        }
        let (present, cases) = gwas_masks(
            &repo,
            &ids(&["qt", "bt12"]),
            &PhenotypeType::Detect,
            &master,
        );
        assert_eq!(
            present["qt"],
            [true, true, false, true, true],
            "S1's NaN is missing; S3's repeat is one value"
        );
        assert_eq!(
            cases["bt12"],
            [true, false, true, false, true],
            "2 is a case under 1/2 coding"
        );
        let (_, binary) = runner
            .load_phenotype_data(Some(&ids(&["bt"])), &PhenotypeType::Quantitative)
            .unwrap();
        assert!(
            binary.is_empty(),
            "--trait-type quantitative fits bt as values"
        );
        for refused in ["qt", "amb"] {
            assert!(
                runner
                    .load_phenotype_data(Some(&ids(&[refused])), &PhenotypeType::Binary)
                    .is_err(),
                "{refused}"
            );
        }
        let (_, binary) = runner
            .load_phenotype_data(Some(&ids(&["amb"])), &PhenotypeType::Detect)
            .unwrap();
        assert!(
            binary.is_empty(),
            "0, 2 and a null auto-detect as quantitative"
        );
    }
}
