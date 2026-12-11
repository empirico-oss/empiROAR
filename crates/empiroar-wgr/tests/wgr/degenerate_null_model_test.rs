//! A binary phenotype with no cases or no controls inside one cohort is
//! declined before Level 0, and the other cohorts of the run are unaffected.
//!
//! The phenotype is binary over the whole table, so the loader classifies it
//! binary, and the one-class cohort vector stays binary rather than being
//! reclassified quantitative and run through Level 0 as a constant.

use std::fs;
use std::path::{Path, PathBuf};

use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_variant_ops::VariantQcCliPolicy;
use empiroar_wgr::run::run_simple_wgr_loco_generation;
use empiroar_wgr::SimpleWgrConfig;
use polars::prelude::*;
use serde_json::Value;

use crate::multi_cohort_equality_test::{
    assert_offsets_close, cohort_offsets, genotypes, read_metadata, read_offsets, sample_ids,
    sample_set_metadata, write_id_file, Panel,
};

struct Fixture {
    panel: Panel,
    ids: Vec<String>,
    left: PathBuf,
    right: PathBuf,
    tmp: tempfile::TempDir,
}

impl Fixture {
    /// LEFT is the first half of the samples, RIGHT the second.
    fn new(is_case: impl Fn(usize) -> bool) -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let ids = sample_ids();
        let panel = Panel::write(tmp.path().join("full"), &ids, &genotypes(&ids));
        write_binary_phenotype(panel.phenotype_path(), &ids, is_case);
        let half = ids.len() / 2;
        let left = tmp.path().join("left.txt");
        let right = tmp.path().join("right.txt");
        write_id_file(&left, &ids[..half]);
        write_id_file(&right, &ids[half..]);
        Self {
            panel,
            ids,
            left,
            right,
            tmp,
        }
    }

    fn config(&self, output: &str, cohorts: &[&str]) -> SimpleWgrConfig {
        let mut config = self.panel.config(output);
        config.trait_type = Some("binary".to_string());
        config.sample_sets = cohorts
            .iter()
            .map(|name| {
                let file = if *name == "LEFT" {
                    &self.left
                } else {
                    &self.right
                };
                format!("{name}={}", file.display())
            })
            .collect();
        config
    }

    fn half(&self) -> usize {
        self.ids.len() / 2
    }
}

fn write_binary_phenotype(path: &Path, ids: &[String], is_case: impl Fn(usize) -> bool) {
    let values: Vec<f64> = (0..ids.len())
        .map(|i| f64::from(u8::from(is_case(i))))
        .collect();
    let mut frame = DataFrame::new_infer_height(vec![
        Series::new("person_id".into(), ids.to_vec()).into(),
        Series::new("pheno".into(), values).into(),
    ])
    .unwrap();
    ParquetWriter::new(fs::File::create(path).unwrap())
        .finish(&mut frame)
        .unwrap();
}

/// `(kind, example_detail)` of each failure recorded for one sample set.
fn failures(metadata: &Value, sample_set_id: &str) -> Vec<(String, String)> {
    metadata["analysis_specific"]["error_summary"]["failures"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|record| record["work_unit"]["sample_set_id"] == sample_set_id)
        .map(|record| {
            (
                record["kind"].as_str().unwrap().to_string(),
                record["example_detail"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

#[test]
fn a_cohort_without_cases_is_declined_and_its_sibling_is_unchanged() {
    let fixture = Fixture::new(|i| i < sample_ids().len() / 2 && i % 4 == 0);

    run_simple_wgr_loco_generation(fixture.config("multi", &["LEFT", "RIGHT"]))
        .expect("a declined cohort does not fail the run");
    run_simple_wgr_loco_generation(fixture.config("left_only", &["LEFT"])).expect("LEFT run");

    let offsets = read_offsets(&fixture.panel.output("multi"));
    assert!(cohort_offsets(&offsets, "RIGHT").is_empty());
    assert_offsets_close(&offsets, &read_offsets(&fixture.panel.output("left_only")));

    let metadata = read_metadata(&fixture.panel.output("multi"));
    assert_eq!(metadata["status"], "completed_with_failures");
    assert_eq!(
        failures(&metadata, "RIGHT"),
        [(
            "degenerate_null_model".to_string(),
            format!(
                "Degenerate null model: no cases among {n} analyzed samples \
                 (n_cases=0, n_controls={n})",
                n = fixture.half()
            ),
        )]
    );
    assert!(failures(&metadata, "LEFT").is_empty());
    let right = &sample_set_metadata(&metadata, "RIGHT")["phenotype_results"][0];
    assert_eq!(right["status"], "failed");
    assert_eq!(right["error_stage"], "preprocessing");
}

/// A cohort whose only phenotype is declined returns before the variant
/// planning pass, so a configured allowlist is never evaluated for it.
#[test]
fn a_cohort_without_controls_returns_before_variant_planning() {
    let fixture = Fixture::new(|i| i >= sample_ids().len() / 2 || i % 4 == 0);
    let allowlist = fixture.tmp.path().join("keep_variants.txt");
    let variant_ids: Vec<String> = genotypes(&fixture.ids)
        .iter()
        .step_by(2)
        .map(|variant| variant.variant_id.clone())
        .collect();
    write_id_file(&allowlist, &variant_ids);

    let mut config = fixture.config("right_only", &["RIGHT"]);
    config.variant_qc = VariantQcCliPolicy {
        global_defaults: SampleSetVariantQcConfig {
            variant_list_filter: Some(allowlist.to_str().unwrap().to_string()),
            ..SampleSetVariantQcConfig::default()
        },
        ..VariantQcCliPolicy::default()
    };
    run_simple_wgr_loco_generation(config).expect("a declined cohort does not fail the run");

    let metadata = read_metadata(&fixture.panel.output("right_only"));
    assert_eq!(metadata["status"], "completed_with_failures");
    assert_eq!(
        failures(&metadata, "RIGHT"),
        [(
            "degenerate_null_model".to_string(),
            format!(
                "Degenerate null model: no controls among {n} analyzed samples \
                 (n_cases={n}, n_controls=0)",
                n = fixture.half()
            ),
        )]
    );
    let variant_qc = &sample_set_metadata(&metadata, "RIGHT")["variant_qc"];
    assert!(variant_qc.is_object(), "the allowlist is still recorded");
    assert!(
        variant_qc["stats"].is_null(),
        "the planning pass that fills variant_qc stats never ran: {variant_qc}"
    );
}
