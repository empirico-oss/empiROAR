//! The run sidecar payload and the resolved-parameter report.
//!
//! Report names are the clap field ids; `num_threads` stands for `threads`,
//! which the occurrence extractor excludes, so the caller passes
//! [`MulticomboRequest::threads_explicit`] beside the set.

use serde::Serialize;
use serde_json::{json, Value};

use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterReportError, ParameterSource,
};
use empiroar_runtime::run_metadata::RunKind;

use super::output::manifest_path;
use super::{MulticomboRequest, RunTally};
use crate::OrientationPolicy;

/// Sidecar identity: `metadata/multicombo_run__{run_id}.jsonl`.
pub const MULTICOMBO_RUN: RunKind = RunKind::new("multicombo", "multicombo_run");

#[derive(Debug, Serialize)]
pub(super) struct MulticomboPayload<'r> {
    inputs: Inputs<'r>,
    parameters: Parameters,
    /// Absent when the run failed before every combo was evaluated.
    #[serde(skip_serializing_if = "Option::is_none")]
    summary: Option<RunTally>,
}

#[derive(Debug, Serialize)]
struct Inputs<'r> {
    input_path: &'r str,
    combos_path: &'r str,
    output_path: &'r str,
    manifest_path: String,
}

#[derive(Debug, Serialize)]
struct Parameters {
    missing_policy: String,
    allele_swap_remap: bool,
    block_size: usize,
    write_mode: String,
    num_threads: usize,
}

pub(super) fn payload(
    request: &MulticomboRequest,
    summary: Option<RunTally>,
) -> MulticomboPayload<'_> {
    MulticomboPayload {
        inputs: Inputs {
            input_path: &request.input,
            combos_path: &request.combos,
            output_path: &request.output,
            manifest_path: manifest_path(&request.output),
        },
        parameters: Parameters {
            missing_policy: request.missing_policy.to_string(),
            allele_swap_remap: request.orientation == OrientationPolicy::RemapSwapped,
            block_size: request.block_size.get(),
            write_mode: request.write_mode.to_string(),
            num_threads: request.num_threads,
        },
        summary,
    }
}

/// Build the report. Membership in `request.explicit` decides origin.
pub fn parameter_report(
    request: &MulticomboRequest,
) -> Result<ParameterReport, ParameterReportError> {
    let explicit = |name: &str| request.explicit.contains(name);
    let entries: [(&str, ParameterKind, Value, bool); 8] = [
        (
            "input",
            ParameterKind::Input,
            json!(request.input),
            explicit("input"),
        ),
        (
            "combos",
            ParameterKind::Input,
            json!(request.combos),
            explicit("combos"),
        ),
        (
            "output",
            ParameterKind::Input,
            json!(request.output),
            explicit("output"),
        ),
        (
            "missing_policy",
            ParameterKind::Parameter,
            json!(request.missing_policy.to_string()),
            explicit("missing_policy"),
        ),
        (
            "no_allele_swap_remap",
            ParameterKind::Parameter,
            json!(request.orientation == OrientationPolicy::ExactOnly),
            explicit("no_allele_swap_remap"),
        ),
        (
            "block_size",
            ParameterKind::Parameter,
            json!(request.block_size),
            explicit("block_size"),
        ),
        (
            "write_mode",
            ParameterKind::Parameter,
            json!(request.write_mode.to_string()),
            explicit("write_mode"),
        ),
        (
            "num_threads",
            ParameterKind::Parameter,
            json!(request.num_threads),
            request.threads_explicit,
        ),
    ];
    entries
        .into_iter()
        .try_fold(
            ParameterReportBuilder::new(),
            |builder, (name, kind, value, occurred)| {
                push(builder, name, kind, value, occurred, request.source)
            },
        )?
        .build()
}

fn push(
    builder: ParameterReportBuilder,
    name: &str,
    kind: ParameterKind,
    value: Value,
    occurred: bool,
    source: ParameterSource,
) -> Result<ParameterReportBuilder, ParameterReportError> {
    if occurred {
        builder.explicit(name, kind, value, source)
    } else {
        builder.defaulted(name, kind, value)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::num::NonZeroUsize;

    use empiroar_run_metadata_conformance::Golden;
    use empiroar_runtime::parameter_report::ParameterOrigin;
    use empiroar_runtime::run_metadata::{RunAnnotations, RunReport};
    use empiroar_storage::WriteMode;

    use super::*;
    use crate::run::evaluate::evaluate_all;
    use crate::test_cohort::{call_table, plan, resolve, Geno};
    use crate::{ConditionWalk, MissingPolicy};

    const SCHEMA: &str =
        include_str!("../../../empiroar/schemas/multicombo_run_metadata.schema.json");

    fn request() -> MulticomboRequest {
        MulticomboRequest {
            input: "/data/cohort.roar".to_string(),
            combos: "/data/combos.jsonl".to_string(),
            output: "/results/combos.roar".to_string(),
            missing_policy: MissingPolicy::NullIfAmbiguous,
            orientation: OrientationPolicy::RemapSwapped,
            block_size: NonZeroUsize::new(5000).unwrap(),
            write_mode: WriteMode::ErrorIfExists,
            num_threads: 8,
            annotations: RunAnnotations::default(),
            explicit: BTreeSet::new(),
            threads_explicit: false,
            source: ParameterSource::Cli,
        }
    }

    const COHORT: [(&str, &[Geno]); 2] = [
        ("chr1:100:A:G", &[Some(0), Some(1), Some(2), None]),
        ("chr2:200:T:C", &[Some(0), Some(1), Some(1), Some(0)]),
    ];

    /// One written combo with a swapped term, one skipped for an absent variant.
    fn tally() -> RunTally {
        tally_of(
            concat!(
                r#"{"type":"multicombo","name":"pair","default_value":0,"conditions":[{"output_value":1,"variant_calls":[{"variant":"chr1:100:A:G","call":[1,2]},{"variant":"chr2:200:C:T","call":[1,2]}]}]}"#,
                "\n",
                r#"{"type":"multicombo","name":"gone","default_value":0,"conditions":[{"output_value":1,"variant_calls":[{"variant":"chr3:300:A:G","call":1}]}]}"#,
            ),
            &COHORT,
        )
    }

    /// Two combos reference a variant the cohort lacks; `split` reads a
    /// swapped row at a site that also stores another ALT.
    fn all_skipped_tally() -> RunTally {
        let split_site: [(&str, &[Geno]); 3] = [
            COHORT[0],
            COHORT[1],
            ("chr2:200:T:G", &[Some(1), Some(0), Some(0), Some(0)]),
        ];
        tally_of(
            concat!(
                r#"{"type":"multicombo","name":"gone","default_value":0,"conditions":[{"output_value":1,"variant_calls":[{"variant":"chr3:300:A:G","call":1}]}]}"#,
                "\n",
                r#"{"type":"multicombo","name":"lost","default_value":0,"conditions":[{"output_value":1,"variant_calls":[{"variant":"chr1:100:A:G","call":1},{"variant":"chr4:400:C:T","call":2}]}]}"#,
                "\n",
                r#"{"type":"multicombo","name":"split","default_value":0,"conditions":[{"output_value":1,"variant_calls":[{"variant":"chr2:200:C:T","call":1}]}]}"#,
            ),
            &split_site,
        )
    }

    fn tally_of(jsonl: &str, cohort: &[(&str, &[Geno])]) -> RunTally {
        let policy = OrientationPolicy::RemapSwapped;
        let plan = plan(jsonl, policy);
        let table = call_table(cohort);
        let resolution = resolve(&plan, &table, policy);
        let outcomes = evaluate_all(
            &plan,
            &resolution,
            &table,
            ConditionWalk::new(MissingPolicy::NullIfAmbiguous),
        );
        RunTally::new(&outcomes)
    }

    #[test]
    fn the_skipped_count_is_the_sum_of_the_skip_reasons() {
        let tally = all_skipped_tally();
        assert_eq!(
            tally.to_string(),
            "multicombo: wrote 0 of 3 combos; skipped 3; remapped 0; dropped 0 conditions; \
             0 combos >10% null"
        );
        let summary = serde_json::to_value(&tally).unwrap();
        let count = |name: &str| summary[name].as_u64().unwrap();
        assert_eq!(
            count("n_skipped_absent") + count("n_skipped_multiallelic_swap"),
            count("n_combos") - count("n_written")
        );
    }

    #[test]
    fn tally_counts_writes_skips_and_remaps() {
        assert_eq!(
            tally().to_string(),
            "multicombo: wrote 1 of 2 combos; skipped 1; remapped 1; dropped 0 conditions; \
             1 combos >10% null"
        );
    }

    #[test]
    fn report_records_every_flag_and_marks_explicit_ones() {
        let mut request = request();
        request.explicit.insert("no_allele_swap_remap".to_string());
        request.orientation = OrientationPolicy::ExactOnly;
        let report = parameter_report(&request).expect("report");
        let names: Vec<&str> = report.entries().iter().map(|e| e.name()).collect();
        assert_eq!(
            names,
            [
                "input",
                "combos",
                "output",
                "missing_policy",
                "no_allele_swap_remap",
                "block_size",
                "write_mode",
                "num_threads"
            ]
        );
        let remap = &report.entries()[4];
        assert_eq!(remap.origin(), ParameterOrigin::Explicit);
        assert_eq!(remap.value(), &json!(true));
        assert_eq!(report.entries()[3].origin(), ParameterOrigin::Default);
    }

    #[test]
    fn golden_sidecars_conform_to_the_schema() {
        let request = request();
        let golden = Golden::new("multicombo", MULTICOMBO_RUN, SCHEMA)
            .with_parameter_report(parameter_report(&request).expect("report"));
        let completed = golden.completed(RunReport::ok(payload(&request, Some(tally()))));
        assert_eq!(completed["analysis_specific"]["summary"]["n_written"], 1);
        assert_eq!(
            completed["analysis_specific"]["inputs"]["manifest_path"],
            "/results/combos.roar/_empiroar/multicombo_manifest.parquet"
        );
        let failed = golden.failed(|| payload(&request, None));
        assert!(failed["analysis_specific"].get("summary").is_none());
    }

    /// An all-skipped run fails after evaluating every combo, so its failed
    /// sidecar still carries the summary.
    #[test]
    fn all_skipped_golden_records_the_summary() {
        let request = request();
        let golden = Golden::new("multicombo", MULTICOMBO_RUN, SCHEMA)
            .with_parameter_report(parameter_report(&request).expect("report"));
        let tally = all_skipped_tally();
        assert!(tally.all_skipped());
        let failed = golden.failed_as("fixture-failed-all-skipped", || {
            payload(&request, Some(tally))
        });
        assert_eq!(failed["status"], "failed");
        let summary = &failed["analysis_specific"]["summary"];
        assert_eq!(summary["n_written"], 0);
        assert_eq!(summary["n_combos"], 3);
        assert_eq!(summary["n_skipped_absent"], 2);
        assert_eq!(summary["n_skipped_multiallelic_swap"], 1);
    }
}
