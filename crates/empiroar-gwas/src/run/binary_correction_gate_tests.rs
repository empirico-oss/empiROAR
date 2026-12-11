use super::execute_gwas_analysis;
use crate::binary_correction::BinaryCorrection;
use crate::test_support::minimal_gwas_config;

fn spa_without_covariates() -> super::GwasConfig {
    let mut config = minimal_gwas_config("/out");
    config.genetic_data_path = "/does/not/exist.roar".to_string();
    config.binary_correction = BinaryCorrection::Spa;
    config.spa_pthresh = 0.05;
    config
}

#[test]
fn execution_refuses_an_invalid_correction_before_opening_inputs() {
    let err = execute_gwas_analysis(spa_without_covariates()).expect_err("refused");
    assert!(
        err.to_string()
            .contains("--binary-correction spa requires covariates"),
        "{err}"
    );
}

#[test]
fn execution_reports_an_unknown_trait_before_the_correction() {
    let mut config = spa_without_covariates();
    config.trait_type = Some("nonsense".to_string());
    let err = execute_gwas_analysis(config).expect_err("refused");
    assert!(!err.to_string().contains("--binary-correction"), "{err}");
}
