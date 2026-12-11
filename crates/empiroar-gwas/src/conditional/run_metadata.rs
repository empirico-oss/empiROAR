//! Run-metadata payload for `gwas-conditional`.
//!
//! Distinct from `gwas-conditional-loci` (`conditional_loci_run__`) and from
//! the GWAS envelope (`gwas_run__`). Region summaries stay in their TSV and
//! parquet files. This module stamps inputs, stepwise parameters, and one
//! compact outcome per region into
//! `{output}/metadata/gwas_conditional_run__{run_id}.jsonl`.

use empiroar_runtime::run_metadata::RunKind;
use serde::Serialize;

use super::runner::{ConditionalGwasConfig, ConditionalRunOutcome};
use super::summary::ConditionalSummary;

pub const GWAS_CONDITIONAL_RUN: RunKind = RunKind::new("gwas-conditional", "gwas_conditional_run");

#[derive(Debug, Clone, Serialize)]
pub(crate) struct GwasConditionalInputs {
    pub genetic_data_path: String,
    pub phenotype_data_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub covariate_data_path: Option<String>,
    pub output_path: String,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct GwasConditionalRegionParameter {
    pub kind: String,
    pub chromosome: Option<String>,
    pub start_pos: Option<u32>,
    pub end_pos: Option<u32>,
    pub anchor_variant: Option<String>,
    pub flank_bp: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct GwasConditionalParameters {
    pub phenotype: String,
    pub p_stop_threshold: f64,
    pub max_rounds: usize,
    pub emit_per_round: bool,
    pub emit_per_round_parquet: bool,
    pub label_ld: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region_label: Option<String>,
    pub variants_of_interest: Vec<String>,
    pub regions: Vec<GwasConditionalRegionParameter>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct GwasConditionalRegionSummary {
    pub region_key: String,
    pub n_summary_rows: usize,
    pub n_leads: usize,
    pub rounds_emitted: usize,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct GwasConditionalSummary {
    pub n_regions: usize,
    pub regions: Vec<GwasConditionalRegionSummary>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct GwasConditionalAnalysisMetadata {
    pub inputs: GwasConditionalInputs,
    pub parameters: GwasConditionalParameters,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<GwasConditionalSummary>,
}

fn region_parameter(spec: &super::runner::ConditionalRegionSpec) -> GwasConditionalRegionParameter {
    match spec {
        super::runner::ConditionalRegionSpec::Interval(interval) => {
            GwasConditionalRegionParameter {
                kind: "interval".to_string(),
                chromosome: Some(interval.chromosome.clone()),
                start_pos: Some(interval.start_pos),
                end_pos: Some(interval.end_pos),
                anchor_variant: None,
                flank_bp: None,
            }
        }
        super::runner::ConditionalRegionSpec::AnchorWindow {
            anchor_variant,
            flank_bp,
        } => GwasConditionalRegionParameter {
            kind: "anchor-window".to_string(),
            chromosome: None,
            start_pos: None,
            end_pos: None,
            anchor_variant: Some(anchor_variant.clone()),
            flank_bp: Some(*flank_bp),
        },
    }
}

fn phenotype_label(config: &ConditionalGwasConfig) -> String {
    config
        .base
        .phenotype_plan
        .requested()
        .and_then(|ids| ids.first().cloned())
        .unwrap_or_else(|| "phenotype".to_string())
}

fn region_summary(key: &str, summary: &ConditionalSummary) -> GwasConditionalRegionSummary {
    let n_leads = summary.rows.iter().filter(|row| row.is_lead).count();
    GwasConditionalRegionSummary {
        region_key: key.to_string(),
        n_summary_rows: summary.rows.len(),
        n_leads,
        rounds_emitted: summary.rounds_emitted,
    }
}

pub fn gwas_conditional_analysis_json(config: &ConditionalGwasConfig) -> serde_json::Value {
    serde_json::to_value(gwas_conditional_payload(config, None)).expect("conditional payload")
}

pub(crate) fn gwas_conditional_payload(
    config: &ConditionalGwasConfig,
    outcome: Option<&ConditionalRunOutcome>,
) -> GwasConditionalAnalysisMetadata {
    GwasConditionalAnalysisMetadata {
        inputs: GwasConditionalInputs {
            genetic_data_path: config.base.genetic_data_path.clone(),
            phenotype_data_path: config.base.phenotype_data_path.clone(),
            covariate_data_path: config.base.covariate_data_path.clone(),
            output_path: config.output_dir.clone(),
        },
        parameters: GwasConditionalParameters {
            phenotype: phenotype_label(config),
            p_stop_threshold: config.p_stop_threshold,
            max_rounds: config.max_rounds,
            emit_per_round: config.emit_per_round,
            emit_per_round_parquet: config.emit_per_round_parquet,
            label_ld: config.label_ld,
            region_label: config.region_label.clone(),
            variants_of_interest: config.variants_of_interest.clone(),
            regions: config.regions.iter().map(region_parameter).collect(),
        },
        summary: outcome.map(|outcome| GwasConditionalSummary {
            n_regions: outcome.summaries.len(),
            regions: outcome
                .summaries
                .iter()
                .map(|(key, summary)| region_summary(key, summary))
                .collect(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conditional::runner::{ConditionalRegionSpec, ConditionalRunOutcome};
    use crate::conditional::summary::ConditionalSummary;
    use empiroar_identity::variant_utils::RegionalInterval;

    fn config(output: &str) -> ConditionalGwasConfig {
        ConditionalGwasConfig {
            base: crate::test_support::minimal_gwas_config(output),
            regions: vec![ConditionalRegionSpec::Interval(RegionalInterval {
                chromosome: "chr1".to_string(),
                start_pos: 100,
                end_pos: 200,
            })],
            p_stop_threshold: 5e-8,
            max_rounds: 3,
            emit_per_round: false,
            emit_per_round_parquet: false,
            label_ld: true,
            output_dir: output.to_string(),
            region_label: Some("locus".to_string()),
            variants_of_interest: vec!["chr1:150:A:G".to_string()],
        }
    }

    #[test]
    fn payload_records_region_parameters_and_omits_an_absent_summary() {
        let json = serde_json::to_value(gwas_conditional_payload(&config("/out"), None)).unwrap();
        assert_eq!(json["inputs"]["output_path"], "/out");
        assert_eq!(json["parameters"]["regions"][0]["kind"], "interval");
        assert_eq!(json["parameters"]["region_label"], "locus");
        assert!(json.get("summary").is_none());
    }

    #[test]
    fn payload_summarizes_each_region_outcome() {
        let outcome = ConditionalRunOutcome {
            summaries: vec![("chr1:100-200".to_string(), ConditionalSummary::new())],
        };
        let json = serde_json::to_value(gwas_conditional_payload(&config("/out"), Some(&outcome)))
            .unwrap();
        assert_eq!(json["summary"]["n_regions"], 1);
        assert_eq!(json["summary"]["regions"][0]["region_key"], "chr1:100-200");
    }

    pub(super) fn lead_row() -> crate::conditional::summary::ConditionalSummaryRow {
        crate::conditional::summary::ConditionalSummaryRow {
            sample_set_id: String::new(),
            locus_id: String::new(),
            variant_id: "chr1:100:A:G".to_string(),
            rsid: String::new(),
            p_value: 1e-8,
            beta: 0.1,
            standard_error: 0.02,
            phenotype_name: "bmi".to_string(),
            condition_num: 3,
            is_lead: true,
            is_variant_of_interest: false,
            lead_round: Some(0),
            z: 5.0,
            z_abs: 5.0,
            index_variant: "chr1:100:A:G".to_string(),
            regression_type: "ScoreTest".to_string(),
            r2: None,
            aaf_gt: None,
            maf_gt: None,
            n_hom_alt_gt: 0,
            n_het_gt: 0,
            n_non_ref_gt: 0,
        }
    }

    #[test]
    fn rounds_emitted_uses_the_runner_count_not_the_highest_index() {
        let mut summary = ConditionalSummary::new();
        summary.rounds_emitted = 2;
        summary.push(lead_row());
        let recorded = region_summary("locus", &summary);
        assert_eq!(recorded.rounds_emitted, 2);
        assert_eq!(recorded.n_leads, 1);
        assert_eq!(recorded.n_summary_rows, 1);
    }
}

#[cfg(test)]
mod schema_tests {
    use super::tests::lead_row;
    use super::*;
    use crate::conditional::runner::{ConditionalRegionSpec, ConditionalRunOutcome};
    use crate::conditional::summary::ConditionalSummary;
    use empiroar_identity::variant_utils::RegionalInterval;
    use empiroar_run_metadata_conformance::Golden;
    use empiroar_runtime::run_metadata::RunReport;

    #[test]
    fn gwas_conditional_golden_sidecars() {
        let output = "/results/gwas-conditional";
        let config = ConditionalGwasConfig {
            base: crate::test_support::minimal_gwas_config(output),
            regions: vec![
                ConditionalRegionSpec::Interval(RegionalInterval {
                    chromosome: "chr1".to_string(),
                    start_pos: 100,
                    end_pos: 200,
                }),
                ConditionalRegionSpec::AnchorWindow {
                    anchor_variant: "chr4:100:A:G".to_string(),
                    flank_bp: 250_000,
                },
            ],
            p_stop_threshold: 5e-8,
            max_rounds: 3,
            emit_per_round: true,
            emit_per_round_parquet: false,
            label_ld: true,
            output_dir: output.to_string(),
            region_label: Some("locus".to_string()),
            variants_of_interest: vec!["chr1:150:A:G".to_string()],
        };
        let mut summary = ConditionalSummary::new();
        summary.rounds_emitted = 2;
        summary.push(lead_row());
        let outcome = ConditionalRunOutcome {
            summaries: vec![
                ("locus_chr1_100_200".to_string(), summary),
                ("locus_chr4_1_250100".to_string(), ConditionalSummary::new()),
            ],
        };
        let golden = Golden::new(
            "gwas-conditional",
            GWAS_CONDITIONAL_RUN,
            include_str!("../../../empiroar/schemas/gwas_conditional_run_metadata.schema.json"),
        )
        .with_parameter_report(
            crate::conditional::ConditionalInvocation::from_config(config.clone())
                .parameter_report()
                .expect("conditional report"),
        );
        let completed = golden.completed(RunReport::ok(gwas_conditional_payload(
            &config,
            Some(&outcome),
        )));
        let failed = golden.failed(|| gwas_conditional_payload(&config, None));
        assert_eq!(completed["analysis_specific"]["summary"]["n_regions"], 2);
        assert!(failed["analysis_specific"].get("summary").is_none());
    }
}
