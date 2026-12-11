    // -----------------------------------------------------------------------
    // 6c. WgrFailedPhenotype carries the typed stage + error and flows
    // into WgrPhenotypeResult via error_message() / stage.serde_name().
    // -----------------------------------------------------------------------
    #[test]
    fn test_failed_phenotype_typed_construction() {
        use empiroar_wgr::entities::{WgrError, WgrFailedPhenotype, WgrStage};

        let fp = WgrFailedPhenotype {
            phenotype_id: "pheno_BT1".to_string(),
            stage: WgrStage::Preprocessing,
            error: WgrError::ComputationError("Singular covariate matrix".to_string()),
        };

        assert_eq!(fp.stage.serde_name(), "preprocessing");
        assert!(fp.error_message().contains("Singular covariate matrix"));
    }

    // -----------------------------------------------------------------------
    // 6d. WgrPhenotypeResult with failed status serializes correctly
    // -----------------------------------------------------------------------
    #[test]
    fn test_wgr_phenotype_result_with_failed_status() {
        use empiroar_wgr::{WgrPhenotypeResult, WgrPhenotypeRunStatus};

        let result = WgrPhenotypeResult {
            phenotype_id: "binary_rare".to_string(),
            status: WgrPhenotypeRunStatus::Failed,
            n_non_null_samples: 0,
            n_cases: None,
            n_controls: None,
            offsets_rel_paths: indexmap::IndexMap::new(),
            level0_cache_rel_paths: None,
            cpu_time_level_0_seconds: None,
            cpu_time_gram_matrix_seconds: None,
            cpu_time_preprocess_seconds: None,
            duration_level_1_seconds: None,
            error_message: Some("Numerical error in null model".to_string()),
            error_stage: Some("preprocessing".to_string()),
            missingness_rate: None,
            valid_per_fold: Vec::new(),
            missing_per_fold: Vec::new(),
            dimensions: None,
            convergence: None,
        };

        let json = serde_json::to_string(&result).unwrap();
        assert!(json.contains("\"status\":\"failed\""));
        assert!(json.contains("\"error_message\":\"Numerical error in null model\""));
        assert!(json.contains("\"error_stage\":\"preprocessing\""));

        let roundtrip: WgrPhenotypeResult = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip.status, WgrPhenotypeRunStatus::Failed);
        assert_eq!(
            roundtrip.error_message.as_deref(),
            Some("Numerical error in null model")
        );
        assert_eq!(roundtrip.error_stage.as_deref(), Some("preprocessing"));
        assert!(roundtrip.offsets_rel_paths.is_empty());
    }

    // -----------------------------------------------------------------------
    // 7a. LOCO generation rejects empty Level 0 results
    // -----------------------------------------------------------------------
    #[test]
    fn test_loco_generation_empty_level0_results() {
        let generator = LocoGenerator::new();
        let phenotype = make_qt_phenotype(100, 42);

        let result = generator.generate_loco_predictions_from_level0(
            vec![],
            &phenotype,
            TraitType::Quantitative,
            None,
            None,
            None,
            &Level1DiagContext::unknown(),
        );

        assert!(result.is_err(), "Should fail with empty Level 0 results");
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("No Level 0 results"), "Error: {}", err_msg);
    }

    // -----------------------------------------------------------------------
    // 7c. LOCO generation rejects binary trait missing original_binary_traits
    // -----------------------------------------------------------------------
    #[test]
    fn test_loco_generation_binary_missing_original_traits() {
        use empiroar_wgr::loco_generator::{Level0Block, Level0BlockResult};
        use ndarray::Array2;

        let generator = LocoGenerator::new();
        let phenotype = make_qt_phenotype(100, 42);

        let block_result = Level0BlockResult {
            block_info: Level0Block {
                chromosome: "chr1".to_string(),
                block_index: 0,
                start_snp: 0,
                end_snp: 10,
                n_snps: 10,
            },
            predictions: CompactPredictionBlock::new(
                (0u32..100).collect(),
                Array2::zeros((100, 5)),
                100,
            ),
            block_duration_ms: 0,
            phenotype_level0_time_ms: 0,
            gram_matrix_time_ms: 0,
            preprocess_time_ms: 0,
            shared_preprocess_time_ms: 0,
            shared_gram_time_ms: 0,
        };

        let result = generator.generate_loco_predictions_from_level0(
            vec![block_result],
            &phenotype,
            TraitType::Binary,
            None,
            None,
            None,
            &Level1DiagContext::unknown(),
        );

        assert!(
            result.is_err(),
            "Should fail when binary trait missing original_binary_traits"
        );
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("original_binary_traits not provided"),
            "Error: {}",
            err_msg
        );
    }

    // -----------------------------------------------------------------------
    // 7d. LOCO generation rejects sample size mismatch
    // -----------------------------------------------------------------------
    #[test]
    fn test_loco_generation_sample_size_mismatch() {
        use empiroar_wgr::loco_generator::{Level0Block, Level0BlockResult};
        use ndarray::Array2;

        let generator = LocoGenerator::new();
        let phenotype = make_qt_phenotype(100, 42);
        let wrong_size_binary = make_bt_phenotype(50, 99);

        let block_result = Level0BlockResult {
            block_info: Level0Block {
                chromosome: "chr1".to_string(),
                block_index: 0,
                start_snp: 0,
                end_snp: 10,
                n_snps: 10,
            },
            predictions: CompactPredictionBlock::new(
                (0u32..100).collect(),
                Array2::zeros((100, 5)),
                100,
            ),
            block_duration_ms: 0,
            phenotype_level0_time_ms: 0,
            gram_matrix_time_ms: 0,
            preprocess_time_ms: 0,
            shared_preprocess_time_ms: 0,
            shared_gram_time_ms: 0,
        };

        let result = generator.generate_loco_predictions_from_level0(
            vec![block_result],
            &phenotype,
            TraitType::Binary,
            Some(&wrong_size_binary),
            None,
            None,
            &Level1DiagContext::unknown(),
        );

        assert!(result.is_err(), "Should fail on sample size mismatch");
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("mismatch"), "Error: {}", err_msg);
    }

    // -----------------------------------------------------------------------
    // 8. WgrResults with failed phenotypes
    // -----------------------------------------------------------------------
    #[test]
    fn test_wgr_results_with_failed_phenotypes() {
        use empiroar_wgr::entities::WgrStage;
        use empiroar_wgr::{
            LocoOffsets, WgrError, WgrFailedPhenotype, WgrProcessingMetadata, WgrResults, WgrTiming,
        };
        use std::collections::HashMap;

        let mut predictions = HashMap::new();
        predictions.insert("qt1".to_string(), HashMap::new());
        predictions.insert("qt2".to_string(), HashMap::new());

        let failed = vec![WgrFailedPhenotype {
            phenotype_id: "binary_rare".to_string(),
            stage: WgrStage::Preprocessing,
            error: WgrError::ComputationError(
                "Singular covariate matrix for rare binary trait".to_string(),
            ),
        }];

        let results = WgrResults {
            loco_offsets: LocoOffsets::new(predictions, std::collections::HashSet::new()),
            timing: WgrTiming {
                total_time_seconds: 100.0,
                loco_time_seconds: 80.0,
                data_loading_time_seconds: 20.0,
                duration_level_0_seconds: 50.0,
                duration_level_1_seconds: 30.0,
                level0_block_duration_seconds_min: 0.1,
                level0_block_duration_seconds_max: 1.0,
                level0_block_duration_seconds_avg: 0.5,
                per_phenotype_cpu_time_level0_seconds: HashMap::new(),
                per_phenotype_cpu_time_gram_matrix_seconds: HashMap::new(),
                per_phenotype_cpu_time_preprocess_seconds: HashMap::new(),
                per_phenotype_level1_seconds: HashMap::new(),
                shared_preprocess_time_seconds: 0.0,
                shared_gram_time_seconds: 0.0,
                n_blocks: 0,
                per_phenotype_fold_info: HashMap::new(),
                per_phenotype_fold_sample_ids: HashMap::new(),
            },
            processing_metadata: WgrProcessingMetadata {
                data_loading_time_seconds: 20.0,
                loco_generation_time_seconds: 80.0,
                total_time_seconds: 100.0,
                n_chromosomes_processed: 22,
                n_phenotypes_processed: 2,
                n_phenotypes_failed: 1,
                target_chromosomes: vec!["chr1".to_string()],
            },
            failed_phenotypes: failed,
            per_phenotype_counts: HashMap::new(),
            per_phenotype_convergence: HashMap::new(),
            gated_phenotypes: Vec::new(),
            quantitative_floor_skips: Vec::new(),
        };

        assert_eq!(results.failed_phenotypes.len(), 1);
        assert_eq!(results.failed_phenotypes[0].phenotype_id, "binary_rare");
        assert_eq!(
            results.failed_phenotypes[0].stage,
            empiroar_wgr::entities::WgrStage::Preprocessing
        );
        assert!(results.failed_phenotypes[0]
            .error_message()
            .contains("Singular"));
        assert_eq!(results.processing_metadata.n_phenotypes_processed, 2);
        assert_eq!(results.processing_metadata.n_phenotypes_failed, 1);
        assert_eq!(results.loco_offsets.phenotype_names().len(), 2);
    }
