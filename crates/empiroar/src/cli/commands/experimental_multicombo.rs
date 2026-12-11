//! CLI arg mapping for `empiroar experimental multicombo`.

use std::error::Error;
use std::num::NonZeroUsize;

use empiroar_experimental::multicombo::{MulticomboRequest, OrientationPolicy};
use empiroar_runtime::parameter_report::ParameterSource;
use empiroar_runtime::run_metadata::RunAnnotations;

use super::super::args::MulticomboArgs;
use super::super::embed_defaults::MULTICOMBO_BLOCK_SIZE;

const DEFAULT_BLOCK_SIZE: NonZeroUsize = match NonZeroUsize::new(MULTICOMBO_BLOCK_SIZE) {
    Some(size) => size,
    None => panic!("MULTICOMBO_BLOCK_SIZE must be positive"),
};

/// Map the CLI arguments onto the run request. `threads` is the resolved
/// worker count; the global rayon pool already has it.
pub(crate) fn multicombo_request_from_args(
    args: &MulticomboArgs,
    threads: usize,
) -> Result<MulticomboRequest, Box<dyn Error>> {
    Ok(MulticomboRequest {
        input: args.input.clone(),
        combos: args.combos.clone(),
        output: args.output.clone(),
        missing_policy: args.missing_policy,
        orientation: if args.no_allele_swap_remap {
            OrientationPolicy::ExactOnly
        } else {
            OrientationPolicy::RemapSwapped
        },
        block_size: NonZeroUsize::new(args.block_size).unwrap_or(DEFAULT_BLOCK_SIZE),
        write_mode: args.write_mode,
        num_threads: threads,
        annotations: RunAnnotations::try_from(&args.annotations)?,
        explicit: args.occurrences.clone(),
        threads_explicit: args.threads_explicit,
        source: if args.from_python {
            ParameterSource::Python
        } else {
            ParameterSource::Cli
        },
    })
}

#[cfg(test)]
mod tests {
    use clap::{Args, CommandFactory, Parser};

    use empiroar_experimental::multicombo::MissingPolicy;

    use super::*;
    use crate::cli::args::RunAnnotationArgs;
    use crate::cli::commands::report_alignment::assert_alignment;

    #[derive(Parser)]
    struct MulticomboParser {
        #[command(flatten)]
        args: MulticomboArgs,
    }

    #[test]
    fn every_clap_field_has_a_report_entry() {
        let args = MulticomboParser::try_parse_from([
            "multicombo",
            "--input",
            "in.roar",
            "--combos",
            "c.jsonl",
            "--output",
            "out.roar",
        ])
        .unwrap()
        .args;
        let request = multicombo_request_from_args(&args, 4).unwrap();
        let report = empiroar_experimental::multicombo::parameter_report(&request).unwrap();
        let annotation_args = RunAnnotationArgs::augment_args(clap::Command::new("annotations"));
        let annotations: Vec<&str> = annotation_args
            .get_arguments()
            .map(|arg| arg.get_id().as_str())
            .collect();
        assert_alignment(
            &MulticomboParser::command(),
            &report,
            &[],
            &annotations,
            &["num_threads"],
            "MulticomboArgs",
        );
        assert!(report
            .entries()
            .iter()
            .any(|entry| entry.name() == "num_threads"));
    }

    #[test]
    fn flags_map_onto_the_request() {
        let args = MulticomboParser::try_parse_from([
            "multicombo",
            "-i",
            "in.roar",
            "-c",
            "c.jsonl",
            "-o",
            "out.roar",
            "--missing-policy",
            "default-if-any-missing",
            "--no-allele-swap-remap",
        ])
        .unwrap()
        .args;
        let request = multicombo_request_from_args(&args, 4).unwrap();
        assert_eq!(request.missing_policy, MissingPolicy::DefaultIfAnyMissing);
        assert_eq!(request.orientation, OrientationPolicy::ExactOnly);
        assert_eq!(request.block_size, DEFAULT_BLOCK_SIZE);
    }

    #[test]
    fn a_zero_block_size_uses_the_default_like_burden() {
        let args = MulticomboParser::try_parse_from([
            "multicombo",
            "-i",
            "in.roar",
            "-c",
            "c.jsonl",
            "-o",
            "out.roar",
            "--block-size",
            "0",
        ])
        .unwrap()
        .args;
        let request = multicombo_request_from_args(&args, 4).unwrap();
        assert_eq!(request.block_size, DEFAULT_BLOCK_SIZE);
    }

    #[test]
    fn missing_policy_offers_every_policy_as_a_possible_value() {
        let command = MulticomboParser::command();
        let arg = command
            .get_arguments()
            .find(|arg| arg.get_id() == "missing_policy")
            .unwrap();
        let offered: Vec<String> = arg
            .get_possible_values()
            .iter()
            .map(|value| value.get_name().to_string())
            .collect();
        assert_eq!(offered, MissingPolicy::ALL.map(|policy| policy.to_string()));
    }
}
