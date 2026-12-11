use super::{ConditionalGwasConfig, ConditionalRegionSpec};
use crate::binary_correction::BinaryCorrection;
use crate::conditional::ConditioningCovariate;
use crate::test_support::minimal_gwas_config;
use empiroar_identity::variant_utils::RegionalInterval;

fn config(dir: &std::path::Path) -> ConditionalGwasConfig {
    let mut base = minimal_gwas_config(dir.to_str().unwrap());
    base.genetic_data_path = "/does/not/exist.roar".to_string();
    ConditionalGwasConfig {
        base,
        regions: vec![ConditionalRegionSpec::Interval(RegionalInterval {
            chromosome: "chr1".to_string(),
            start_pos: 100,
            end_pos: 200,
        })],
        p_stop_threshold: 5e-8,
        max_rounds: 2,
        emit_per_round: false,
        emit_per_round_parquet: false,
        label_ld: false,
        output_dir: dir.to_str().unwrap().to_string(),
        region_label: None,
        variants_of_interest: Vec::new(),
    }
}

fn refusal(config: ConditionalGwasConfig, dir: &std::path::Path) -> String {
    let err = super::run_gwas_conditional(config).expect_err("refused");
    assert!(
        !dir.join("metadata").exists(),
        "refused before the session opened"
    );
    err.to_string()
}

#[test]
fn a_base_with_conditioning_covariates_is_refused_before_any_work() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = config(dir.path());
    config.base.conditioning_covariates = vec![ConditioningCovariate {
        variant_id: "chr1:150:A:G".to_string(),
        dosage: Vec::new(),
    }];
    let message = refusal(config, dir.path());
    assert!(message.contains("would drop them"), "{message}");
}

#[test]
fn spa_without_covariates_is_refused_before_any_work() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = config(dir.path());
    config.base.binary_correction = BinaryCorrection::Spa;
    config.base.spa_pthresh = 0.05;
    let message = refusal(config, dir.path());
    assert!(
        message.contains("--binary-correction spa requires"),
        "{message}"
    );
}

#[test]
fn a_base_with_a_memory_budget_is_refused_before_any_work() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = config(dir.path());
    config.base.phenotype_slicing = crate::run::PhenotypeSlicing::Budget("48".parse().unwrap());
    let message = refusal(config, dir.path());
    assert!(
        message.contains("--memory-budget is not supported by gwas-conditional yet"),
        "{message}"
    );
}

/// The base's checks report in a fixed order: trait type, memory budget,
/// conditioning covariates, then the binary correction.
#[test]
fn a_base_reports_the_first_failing_check_in_order() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = config(dir.path());
    config.base.trait_type = Some("ordinal".to_string());
    config.base.phenotype_slicing = crate::run::PhenotypeSlicing::Budget("48".parse().unwrap());
    config.base.conditioning_covariates = vec![ConditioningCovariate {
        variant_id: "chr1:150:A:G".to_string(),
        dosage: Vec::new(),
    }];
    config.base.binary_correction = BinaryCorrection::Spa;
    let first = |config: &ConditionalGwasConfig| refusal(config.clone(), dir.path());

    let message = first(&config);
    assert!(
        message.contains("Invalid trait type 'ordinal'"),
        "{message}"
    );
    config.base.trait_type = None;
    let message = first(&config);
    assert!(
        message.contains("--memory-budget is not supported by gwas-conditional yet"),
        "{message}"
    );
    config.base.phenotype_slicing = crate::run::PhenotypeSlicing::OnePass;
    let message = first(&config);
    assert!(message.contains("would drop them"), "{message}");
    config.base.conditioning_covariates.clear();
    let message = first(&config);
    assert!(
        message.contains("--binary-correction spa requires"),
        "{message}"
    );
}
