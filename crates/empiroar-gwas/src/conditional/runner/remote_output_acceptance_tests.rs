use super::{ConditionalGwasConfig, ConditionalRegionSpec};
use crate::test_support::{minimal_gwas_config, rerun_in_fresh_process};
use empiroar_identity::variant_utils::RegionalInterval;

/// The phrase the deleted guard's message was built around.
const GUARD_PHRASE: &str = "does not support a remote --output";
/// The storage owner's refusal while no policy is accepted.
const POLICY_REFUSAL: &str = "storage policy not accepted";

fn config_with_output(output_dir: &str) -> ConditionalGwasConfig {
    ConditionalGwasConfig {
        base: minimal_gwas_config(output_dir),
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
        output_dir: output_dir.to_string(),
        region_label: None,
        variants_of_interest: Vec::new(),
    }
}

fn error_for(output_dir: &str) -> String {
    super::run_gwas_conditional(config_with_output(output_dir))
        .expect_err("an inert config must not complete a run")
        .to_string()
}

#[test]
fn remote_outputs_reach_remote_storage_setup() {
    if !rerun_in_fresh_process(module_path!(), "remote_outputs_reach_remote_storage_setup") {
        return;
    }
    // Empty buckets: a leaked policy fails in store construction with
    // "Missing bucket" and no client. A named bucket would build one.
    for output in ["s3:///conditional", "gs:///conditional"] {
        let msg = error_for(output);
        assert!(
            msg.contains(POLICY_REFUSAL)
                && !msg.contains(GUARD_PHRASE)
                && !msg.contains("Missing bucket")
                && !msg.contains("Failed to create"),
            "'{output}' must be the unconfigured-owner refusal, before store \
             construction, got: {msg}"
        );
        assert!(
            matches!(
                empiroar_storage::storage_runtime_state(),
                empiroar_storage::StorageRuntimeState::Unconfigured
            ),
            "'{output}' must leave the storage owner unconfigured"
        );
    }
    let local = "/tmp/empiroar-conditional-output-test";
    let msg = error_for(local);
    assert!(
        !msg.contains(GUARD_PHRASE),
        "'{local}' must reach the analysis, got: {msg}"
    );
}
