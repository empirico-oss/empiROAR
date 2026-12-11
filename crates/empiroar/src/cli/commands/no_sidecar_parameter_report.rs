//! Clap drift and no-sidecar checks for convert, variant-filter, sample,
//! burden, king, and grm-gather.
//!
//! These analysis crates do not depend on the CLI, except convert's
//! dev-dependency. The drift tests live here so a new clap field without a
//! report entry fails in the facade. Convert's own crate still owns the
//! origin tests and the logged-banner / no-`metadata/` check.

use std::collections::BTreeSet;
use std::error::Error;

use clap::{CommandFactory, Parser};

use super::report_alignment::assert_alignment;
use crate::cli::args::{ConvertArgs, GrmGatherArgs, KingArgs, VariantFilterArgs};
#[cfg(feature = "burden")]
use crate::cli::{burden, BurdenArgs};
use crate::cli::{convert, grm_gather, king, variant_filter};
#[cfg(feature = "sample")]
use crate::cli::{sample, SampleArgs};

fn budget() -> empiroar_settings::Sourced<u32> {
    empiroar_settings::Sourced::new(1, empiroar_settings::Source::Explicit)
}

/// Every tool flattens `RunAnnotationArgs`. These clap ids are run identity,
/// not analysis parameters, so no report carries them.
const RUN_ANNOTATION_IDS: &[&str] = &["run_id", "description", "tags"];

fn with_run_annotations(domain: &[&'static str]) -> Vec<&'static str> {
    domain.iter().chain(RUN_ANNOTATION_IDS).copied().collect()
}

fn names(report: &empiroar_runtime::parameter_report::ParameterReport) -> BTreeSet<&str> {
    report.entries().iter().map(|entry| entry.name()).collect()
}

#[derive(Parser)]
struct ConvertTestCli {
    #[command(flatten)]
    args: ConvertArgs,
}

#[derive(Parser)]
struct VariantFilterTestCli {
    #[command(flatten)]
    args: VariantFilterArgs,
}

#[cfg(feature = "sample")]
#[derive(Parser)]
struct SampleTestCli {
    #[command(flatten)]
    args: SampleArgs,
}

#[cfg(feature = "burden")]
#[derive(Parser)]
struct BurdenTestCli {
    #[command(flatten)]
    args: BurdenArgs,
}

#[derive(Parser)]
struct KingTestCli {
    #[command(flatten)]
    args: KingArgs,
}

#[derive(Parser)]
struct GrmGatherTestCli {
    #[command(flatten)]
    args: GrmGatherArgs,
}

#[test]
fn convert_clap_fields_have_a_report_entry_or_an_allowlist_entry() {
    let parsed = ConvertTestCli::try_parse_from([
        "convert", "--bed", "a.bed", "--bim", "a.bim", "--fam", "a.fam", "--output", "out",
    ])
    .expect("parse");
    let report = convert::parameter_report(&parsed.args, &budget()).expect("report");
    let allowlist = with_run_annotations(empiroar_convert::REPORT_ALLOWLIST);
    assert_alignment(
        &ConvertTestCli::command(),
        &report,
        &[("threads", "num_threads")],
        &allowlist,
        &[],
        "ConvertArgs",
    );
}

/// Build the convert report the way the CLI does: parse, copy clap's
/// command-line occurrences onto the args, then report. Occurrences are what
/// separate an explicit `--to` from the clap default.
fn convert_report_for(argv: &[&str]) -> empiroar_runtime::parameter_report::ParameterReport {
    let parsed = ConvertTestCli::try_parse_from(argv).expect("parse");
    let matches = ConvertTestCli::command()
        .try_get_matches_from(argv)
        .expect("matches");
    let mut args = parsed.args;
    args.set_occurrences(&matches, false);
    convert::parameter_report(&args, &budget()).expect("report")
}

/// `--to-plink` and `--append-mode` are retired, so a new run must not emit
/// report entries for them (old sidecars keep theirs; nothing rewrites those).
#[test]
fn convert_report_has_no_entries_for_the_retired_flags() {
    for argv in [
        &[
            "convert", "--from", "roar", "--input", "in.roar", "--output", "out",
        ][..],
        &[
            "convert", "--to", "plink", "--input", "in.roar", "--output", "out",
        ][..],
    ] {
        let report = convert_report_for(argv);
        let reported = names(&report);
        // Collect every leak so one failure cannot hide the other entry.
        let leaked: Vec<&str> = ["to_plink", "append_mode"]
            .into_iter()
            .filter(|retired| reported.contains(retired))
            .collect();
        assert!(
            leaked.is_empty(),
            "{argv:?}: report still names retired entries {leaked:?}"
        );
    }
}

/// Canonical `to` provenance: an absent `--to` is a default, a passed `--to` is
/// explicit even when it repeats the default value, and neither is derived from
/// any alias.
#[test]
fn convert_report_to_is_explicit_when_passed_and_default_otherwise() {
    use empiroar_runtime::parameter_report::{ParameterOrigin, ParameterSource};

    let to_entry = |argv: &[&str]| {
        let report = convert_report_for(argv);
        report
            .entries()
            .iter()
            .find(|entry| entry.name() == "to")
            .expect("report names `to`")
            .clone()
    };

    let absent = to_entry(&[
        "convert", "--from", "roar", "--input", "in.roar", "--output", "out",
    ]);
    assert_eq!(absent.origin(), ParameterOrigin::Default);
    assert_eq!(absent.value(), &serde_json::json!("roar"));
    assert!(absent.derived_from().is_empty(), "{absent:?}");

    let plink = to_entry(&[
        "convert", "--to", "plink", "--input", "in.roar", "--output", "out",
    ]);
    assert_eq!(plink.origin(), ParameterOrigin::Explicit);
    assert_eq!(plink.source(), Some(ParameterSource::Cli));
    assert_eq!(plink.value(), &serde_json::json!("plink"));
    assert!(plink.derived_from().is_empty(), "{plink:?}");

    let default_spelled_out = to_entry(&[
        "convert", "--from", "roar", "--to", "roar", "--input", "in.roar", "--output", "out",
    ]);
    assert_eq!(default_spelled_out.origin(), ParameterOrigin::Explicit);
    assert_eq!(default_spelled_out.value(), &serde_json::json!("roar"));
    assert!(default_spelled_out.derived_from().is_empty());
}

#[test]
fn variant_filter_clap_fields_have_a_report_entry_or_an_allowlist_entry() {
    let parsed = VariantFilterTestCli::try_parse_from([
        "variant-filter",
        "--input",
        "in.roar",
        "--output",
        "out",
    ])
    .expect("parse");
    let report = variant_filter::parameter_report(&parsed.args, &budget()).expect("report");
    let allowlist = with_run_annotations(empiroar_variant_ops::VARIANT_FILTER_REPORT_ALLOWLIST);
    assert_alignment(
        &VariantFilterTestCli::command(),
        &report,
        &[("threads", "num_threads")],
        &allowlist,
        &[],
        "VariantFilterArgs",
    );
}

#[test]
#[cfg(feature = "sample")]
fn sample_clap_fields_have_a_report_entry_or_an_allowlist_entry() {
    let parsed = SampleTestCli::try_parse_from([
        "sample", "--input", "in.roar", "--output", "out", "--count", "10",
    ])
    .expect("parse");
    let report = sample::parameter_report(&parsed.args, &budget()).expect("report");
    let allowlist = with_run_annotations(empiroar_experimental::sample::SAMPLE_REPORT_ALLOWLIST);
    assert_alignment(
        &SampleTestCli::command(),
        &report,
        &[("threads", "num_threads")],
        &allowlist,
        &[],
        "SampleArgs",
    );
}

#[test]
#[cfg(feature = "burden")]
fn burden_clap_fields_have_a_report_entry_or_an_allowlist_entry() {
    let parsed = BurdenTestCli::try_parse_from([
        "burden",
        "--input",
        "in.roar",
        "--burdens",
        "b.parquet",
        "--output",
        "out",
    ])
    .expect("parse");
    let report = burden::parameter_report(&parsed.args, &budget()).expect("report");
    let allowlist = with_run_annotations(empiroar_experimental::burden::BURDEN_REPORT_ALLOWLIST);
    assert_alignment(
        &BurdenTestCli::command(),
        &report,
        &[("threads", "num_threads")],
        &allowlist,
        &[],
        "BurdenArgs",
    );
}

#[test]
fn king_clap_fields_have_a_report_entry_or_an_allowlist_entry() {
    let parsed =
        KingTestCli::try_parse_from(["king", "--genetic-data", "g.roar", "--output", "out"])
            .expect("parse");
    let report = king::parameter_report(&parsed.args, &budget()).expect("report");
    let allowlist = with_run_annotations(empiroar_genetic_utils::KING_REPORT_ALLOWLIST);
    assert_alignment(
        &KingTestCli::command(),
        &report,
        &[("threads", "num_threads")],
        &allowlist,
        empiroar_genetic_utils::KING_DOCUMENTED_NON_CLAP,
        "KingArgs",
    );
}

#[test]
fn grm_gather_clap_fields_have_a_report_entry_or_an_allowlist_entry() {
    let parsed = GrmGatherTestCli::try_parse_from([
        "grm-gather",
        "--grm-input",
        "parts",
        "--genetic-data",
        "g.roar",
        "--output",
        "out",
    ])
    .expect("parse");
    let report = grm_gather::parameter_report(&parsed.args, &budget()).expect("report");
    let allowlist = with_run_annotations(empiroar_genetic_utils::GRM_GATHER_REPORT_ALLOWLIST);
    assert_alignment(
        &GrmGatherTestCli::command(),
        &report,
        &[("threads", "num_threads")],
        &allowlist,
        &[],
        "GrmGatherArgs",
    );
}

fn assert_no_metadata(
    output: &std::path::Path,
    log_report: impl FnOnce() -> Result<(), Box<dyn Error>>,
) {
    let report_error = log_report();
    assert!(
        !output.join("metadata").exists(),
        "no-sidecar command created {}",
        output.join("metadata").display()
    );
    let _ = report_error;
}

#[test]
fn logging_the_report_does_not_create_a_metadata_directory() {
    let root = tempfile::tempdir().expect("tempdir");
    let output = root.path().join("out");

    let convert_args = ConvertArgs::for_plink_bed_triplet(
        output.to_str().expect("utf8"),
        "a.bed",
        "a.bim",
        "a.fam",
    );
    assert_no_metadata(&output, || {
        convert::parameter_report(&convert_args, &budget())?.log("convert", None);
        Ok(())
    });

    let filter = VariantFilterTestCli::try_parse_from([
        "variant-filter",
        "--input",
        "in.roar",
        "--output",
        output.to_str().expect("utf8"),
    ])
    .expect("parse")
    .args;
    assert_no_metadata(&output, || {
        variant_filter::parameter_report(&filter, &budget())?.log("variant-filter", None);
        Ok(())
    });

    #[cfg(feature = "sample")]
    assert_no_metadata(&output, || {
        let sampled = SampleTestCli::try_parse_from([
            "sample",
            "--input",
            "in.roar",
            "--output",
            output.to_str().expect("utf8"),
            "--count",
            "1",
        ])
        .expect("parse")
        .args;
        sample::parameter_report(&sampled, &budget())?.log("sample", None);
        Ok(())
    });

    #[cfg(feature = "burden")]
    assert_no_metadata(&output, || {
        let burden_args = BurdenArgs::for_dataset(
            "in.roar".to_string(),
            "b.parquet".to_string(),
            output.to_str().expect("utf8").to_string(),
        );
        burden::parameter_report(&burden_args, &budget())?.log("burden", None);
        Ok(())
    });

    let king_args = KingArgs::with_required_paths("g.roar", output.to_str().expect("utf8"));
    assert_no_metadata(&output, || {
        king::parameter_report(&king_args, &budget())?.log("king", None);
        Ok(())
    });

    let gather =
        GrmGatherArgs::with_required_paths("parts", "g.roar", output.to_str().expect("utf8"));
    assert_no_metadata(&output, || {
        grm_gather::parameter_report(&gather, &budget())?.log("grm-gather", None);
        Ok(())
    });
}
