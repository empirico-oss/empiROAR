//! Basic unit tests for WGR module
//!
//! These tests verify the basic functionality of the WGR data structures
//! and synthetic data generation capabilities.

use super::synthetic_data::*;
use empiroar_wgr::entities::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_loco_offsets_creation() {
        let mut predictions = std::collections::HashMap::new();
        let mut chr_predictions = std::collections::HashMap::new();
        chr_predictions.insert(
            "chr1".to_string(),
            ndarray::Array1::from(vec![0.1, 0.2, 0.3]),
        );
        predictions.insert("height".to_string(), chr_predictions);

        let loco_offsets = LocoOffsets::new(predictions, std::collections::HashSet::new());

        assert_eq!(loco_offsets.phenotype_names().len(), 1);
        assert!(loco_offsets
            .phenotype_names()
            .contains(&"height".to_string()));
        assert_eq!(loco_offsets.chromosome_names("height").len(), 1);
        assert!(loco_offsets
            .chromosome_names("height")
            .contains(&"chr1".to_string()));

        let prediction = loco_offsets.get_prediction("height", "chr1");
        assert!(prediction.is_some());
        assert_eq!(prediction.unwrap().len(), 3);
    }

    #[test]
    fn test_synthetic_phenotype_generation() {
        let phenotypes = generate_test_phenotypes();

        assert_eq!(phenotypes.len(), 3); // height, disease, rare_disease
        assert!(phenotypes.contains_key("height"));
        assert!(phenotypes.contains_key("disease"));
        assert!(phenotypes.contains_key("rare_disease"));

        let height = &phenotypes["height"];
        assert_eq!(height.len(), 200);
        // Test that height values are reasonable (around 170cm base)
        assert!(height.iter().all(|&x| (165.0..=180.0).contains(&x)));

        let disease = &phenotypes["disease"];
        assert_eq!(disease.len(), 200);
        // Test that disease values are binary
        assert!(disease.iter().all(|&x| x == 0.0 || x == 1.0));
        // Test that we have some cases
        let case_count = disease.iter().filter(|&&x| x == 1.0).count();
        assert!(case_count > 0 && case_count < 200);

        let rare_disease = &phenotypes["rare_disease"];
        assert_eq!(rare_disease.len(), 200);
        // Test that rare_disease values are binary
        assert!(rare_disease.iter().all(|&x| x == 0.0 || x == 1.0));
        // Test that rare disease has fewer cases than main disease
        let rare_case_count = rare_disease.iter().filter(|&&x| x == 1.0).count();
        assert!(rare_case_count > 0 && rare_case_count < case_count);
    }

    #[test]
    fn test_synthetic_covariate_generation() {
        let covariates = generate_test_covariates();

        assert_eq!(covariates.nrows(), 200); // 200 samples
        assert_eq!(covariates.ncols(), 5); // 5 covariates: intercept, age, sex, pc1, pc2

        // Test intercept column (all 1.0)
        let intercept_col = covariates.column(0);
        assert!(intercept_col.iter().all(|&x| x == 1.0));

        // Test age column (reasonable values)
        let age_col = covariates.column(1);
        assert!(age_col.iter().all(|&x| (20.0..=80.0).contains(&x)));

        // Test sex column (binary 0/1)
        let sex_col = covariates.column(2);
        assert!(sex_col.iter().all(|&x| x == 0.0 || x == 1.0));

        // Test PC columns (reasonable range)
        let pc1_col = covariates.column(3);
        assert!(pc1_col.iter().all(|&x| (-3.0..=3.0).contains(&x)));

        let pc2_col = covariates.column(4);
        assert!(pc2_col.iter().all(|&x| (-3.0..=3.0).contains(&x)));
    }

    #[test]
    fn test_sample_id_generation() {
        let sample_ids = generate_test_sample_ids();

        assert_eq!(sample_ids.len(), 200);
        assert_eq!(sample_ids[0], "WGR_TEST_000000");
        assert_eq!(sample_ids[199], "WGR_TEST_000199");

        // Test uniqueness
        let mut unique_ids = std::collections::HashSet::new();
        for id in &sample_ids {
            assert!(unique_ids.insert(id.clone()), "Duplicate sample ID: {}", id);
        }
    }

    #[test]
    fn test_realistic_phenotype_generation() {
        let config = WgrSyntheticDataConfig {
            primary_phenotype_type: PrimaryPhenotypeType::Both, // height + disease
            ..Default::default()
        };
        let chromosome_data = generate_realistic_wgr_dataset(&config).unwrap();
        let (phenotypes, _genetic_architecture) =
            generate_realistic_phenotypes(&chromosome_data, &config).unwrap();

        assert!(phenotypes.contains_key("height"));
        assert!(phenotypes.contains_key("disease"));

        let height = &phenotypes["height"];
        assert_eq!(height.len(), config.n_samples);

        let disease = &phenotypes["disease"];
        assert_eq!(disease.len(), config.n_samples);
        assert!(disease.iter().all(|&x| x == 0.0 || x == 1.0));
    }

    #[test]
    fn test_genotype_repository_chromosome_filtering() {
        let dataset = WgrTestDataset::create_small_test_dataset().unwrap();

        // Test streaming by chromosome
        let chr1_variants = dataset
            .genotype_repo
            .stream_by_position("chr1", 0, u64::MAX)
            .unwrap();
        let chr2_variants = dataset
            .genotype_repo
            .stream_by_position("chr2", 0, u64::MAX)
            .unwrap();

        let mut chr1_count = 0;
        for batch_result in chr1_variants {
            let batch = batch_result.unwrap();
            for variant in &batch {
                assert!(variant.variant_id.starts_with("chr1:"));
                chr1_count += 1;
            }
        }

        let mut chr2_count = 0;
        for batch_result in chr2_variants {
            let batch = batch_result.unwrap();
            for variant in &batch {
                assert!(variant.variant_id.starts_with("chr2:"));
                chr2_count += 1;
            }
        }

        assert_eq!(chr1_count, 50);
        assert_eq!(chr2_count, 50);
    }

    #[test]
    fn test_phenotype_repository_filtering() {
        let dataset = WgrTestDataset::create_small_test_dataset().unwrap();

        // Test getting all phenotypes
        let all_phenotypes = dataset.phenotype_repo.get_binary_phenotypes().unwrap();
        assert!(all_phenotypes.len() >= 2);

        // Test getting specific phenotypes by ID
        let height_only = dataset
            .phenotype_repo
            .get_binary_phenotypes_by_ids(&["height".to_string()])
            .unwrap();
        assert_eq!(height_only.len(), 1);
        assert_eq!(height_only[0].id, "height");

        // Test getting multiple specific phenotypes
        let specific_phenotypes = dataset
            .phenotype_repo
            .get_binary_phenotypes_by_ids(&["height".to_string(), "disease".to_string()])
            .unwrap();
        assert!(specific_phenotypes.len() >= 2);
        let phenotype_ids: std::collections::HashSet<String> =
            specific_phenotypes.iter().map(|p| p.id.clone()).collect();
        assert!(phenotype_ids.contains("height"));
        assert!(phenotype_ids.contains("disease"));
    }

    #[test]
    fn test_covariate_repository_alignment() {
        let dataset = WgrTestDataset::create_small_test_dataset().unwrap();

        // Test that covariates are properly aligned with sample IDs
        let covariates_df = dataset.covariate_repo.get_covariates().unwrap();

        // Check that we have the expected columns
        let column_names: Vec<String> = covariates_df
            .get_column_names()
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(column_names.contains(&"eid".to_string()));
        assert!(column_names.contains(&"master_index".to_string()));
        assert!(column_names.contains(&"intercept".to_string()));
        assert!(column_names.contains(&"age".to_string()));
        assert!(column_names.contains(&"sex".to_string()));

        // Check that the number of rows matches sample count
        assert_eq!(covariates_df.height(), dataset.sample_ids.len());

        // Test master index alignment
        let master_indices = covariates_df.column("master_index").unwrap().i32().unwrap();
        for (idx, master_idx_opt) in master_indices.iter().enumerate() {
            let master_idx = master_idx_opt.unwrap();
            assert_eq!(master_idx, idx as i32);
        }
    }
}
