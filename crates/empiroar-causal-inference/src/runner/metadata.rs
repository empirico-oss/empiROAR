//! The pairwise-MR stage's run metadata payload.
//!
//! The run's [`RunSession`](empiroar_runtime::run_metadata::RunSession) wraps it in the
//! shared envelope: one JSON document, one line, written to
//! `<output_root>/metadata/causal_pairwise_mr__{run_id}.jsonl`, with this payload
//! under `analysis_specific` so a consumer switches on `analysis_type` and parses the
//! rest knowing only the discriminant.
//!
//! # Why the payload is named for the stage and not the crate
//!
//! Every field below `inputs` and `parameters` is a pairwise fact: a pair policy, a
//! decline-recording mode, an instrument discovery threshold, a per-pair accounting
//! identity. A single crate-wide payload holding the union of every stage's parameters
//! would report zeros and nulls for whichever stage did not run, and a consumer could
//! not tell "this stage does not have that knob" from "that knob was left unset".
//!
//! So the envelope is shared — see [`super::stage`] — and each stage owns its payload
//! and its [`RunKind`](empiroar_runtime::run_metadata::RunKind), which fixes the
//! filename prefix and the discriminant. The generic parts a second stage reuses
//! verbatim are [`CausalErrorSummary`] and [`CausalTiming`].
//!
//! # What this file is for
//!
//! Every claim a run makes about itself that is not in a result row. Three of them are
//! load-bearing and would otherwise be unanswerable:
//!
//! - **Which parameters actually applied.** Read through the config's `effective_*`
//!   accessors, never the raw fields, so a rejected threshold records as the value the
//!   fits used rather than as the number an operator typed. That distinction is the
//!   whole reason those accessors exist.
//! - **What the screen cost and saved.** A declined pair has no row, so without
//!   `n_pairs_declined` the screen's effect is invisible — and a run that declined
//!   everything is indistinguishable from one that found nothing.
//! - **Whether staging amplified.** `staged_files` against the row counts is the one
//!   comparison that exposes the write-amplification class of bug pheno-assoc measured
//!   at 580 MB to produce 8.6 MB. It is on the sidecar so a reviewer does not have to
//!   count files.

use serde::{Deserialize, Serialize};

use super::config::{DeclineRecording, PairwiseMrConfig};
use super::run_config::CausalRunConfig;
use super::stage::{CausalErrorSummary, CausalTiming};
use super::tallies::{AllowlistMatches, CausalCounts};
use super::work_unit::CausalWorkUnit;

/// The error summary this stage drains into: [`CausalErrorSummary`] over the exposure.
pub type PairwiseMrErrorSummary = CausalErrorSummary<CausalWorkUnit>;

/// What the run read.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairwiseMrInputSummary {
    /// Exposure trait ids, in the order the run fanned them out.
    ///
    /// Separate from [`Self::outcome_ids`] because a
    /// [`PairPolicy`](super::PairPolicy) can make them different lists. Under the
    /// full grid they are the same list and `n_pairs_planned` is `n_traits^2`.
    ///
    /// These are the two *axes*, not the pairing. Under an
    /// [`ExplicitPairs`](super::PairPolicy::ExplicitPairs) policy their cross product
    /// is larger than `n_pairs_planned`, and which pairs were asked for is recoverable
    /// from the result rows rather than from here — the sidecar is a summary, and a
    /// pair list can be as large as the output it describes.
    pub exposure_ids: Vec<String>,
    /// Outcome trait ids, which are the partition values the run wrote.
    pub outcome_ids: Vec<String>,
    /// Traits the source list supplied, which is at least as many as the plan used.
    pub n_traits: usize,
    /// Ordered pairs the resolved policy asked for, self pairs included.
    ///
    /// The denominator `counts` reconciles against. On the sidecar because it cannot
    /// be recovered from the two axis lengths for a ragged explicit-pair plan, and
    /// because a reader comparing two runs needs to know the grid changed.
    pub n_pairs_planned: usize,
    pub output_path: String,
    /// True when a trait-correlation matrix was supplied.
    ///
    /// Distinguished from the screen being disabled, because they are different
    /// operator mistakes: a configured floor with no `P` screens nothing while looking
    /// configured, and this field is what tells the two apart.
    pub trait_correlation_supplied: bool,
    /// The LD source's effect, as the run resolved it: false when no configured method
    /// or selector reads `R`, so the source was never consulted.
    pub ld_consulted: bool,
    /// The instrument allowlist's size and how much of it the run found, when one was
    /// supplied.
    ///
    /// A nested object rather than a `supplied: bool` beside
    /// [`Self::trait_correlation_supplied`]: an allowlist that was read but matched
    /// almost nothing is the failure worth catching, and a bool cannot say so. `None`
    /// means the run was unrestricted, so every field inside is about a file that
    /// exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instrument_allowlist: Option<InstrumentAllowlistSummary>,
}

/// The supplied instrument allowlist, as the run used it.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct InstrumentAllowlistSummary {
    /// Distinct `(exposure, variant)` entries the file held.
    pub n_entries: usize,
    /// Exposures the file mentioned, which may exceed the panel the run fitted.
    pub n_exposures_covered: usize,
    /// What the run actually matched against its GWAS tree. Compare
    /// `matches.variants_matched` against `n_entries`: a large gap with a successful
    /// run means most of the allowlist named variants the tree does not have at the
    /// discovery threshold.
    pub matches: AllowlistMatches,
}

/// What the run was configured to do, as the fits actually saw it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairwiseMrParameters {
    pub methods: Vec<String>,
    /// Which pair-selection policy ran, by
    /// [`PairPolicy::kind`](super::PairPolicy::kind). With `n_pairs_planned` it is
    /// what makes a run's grid reconstructable from the sidecar alone.
    pub pair_policy: String,
    pub num_threads: usize,
    pub write_mode: String,
    /// The discovery threshold after validation. Differs from the configured value
    /// when that value was out of range.
    pub instrument_p_threshold: f64,
    pub chromosomes: Option<Vec<String>>,
    pub output_min_p: f64,
    pub weak_instrument_f_threshold: f64,
    /// The floor the screen actually gated on. `None` means the screen declined
    /// nothing, whether because none was configured or because the configured value
    /// was rejected — `trait_correlation_floor_rejected` is what separates those.
    pub trait_correlation_floor: Option<f64>,
    pub trait_correlation_floor_rejected: bool,
    pub decline_recording: DeclineRecording,
}

/// What the run produced.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairwiseMrOutputSummary {
    pub estimate_rows: usize,
    pub instrument_rows: usize,
    /// Staged files across this stage's two tables, read after `finalize`.
    ///
    /// Compare against the row counts: a run staging one file per row is the
    /// amplification bug reappearing. Expected shape is O(n_traits) — one file per
    /// outcome partition per table, per write group.
    pub staged_files: usize,
}

/// The analysis-specific payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairwiseMrAnalysisMetadata {
    pub inputs: PairwiseMrInputSummary,
    pub parameters: PairwiseMrParameters,
    pub outputs: PairwiseMrOutputSummary,
    /// Pair accounting. `inputs.n_pairs_planned` must equal the sum of the pair
    /// outcomes; see the `tallies` module.
    pub counts: CausalCounts,
    pub timing: CausalTiming,
    pub error_summary: PairwiseMrErrorSummary,
}

/// Everything the payload needs, as one value object.
///
/// A single typed argument rather than a dozen scalars: the runner captures these
/// once at run end and [`pairwise_mr_payload`] stays a single-responsibility
/// collaborator that shapes them.
#[derive(Debug, Clone)]
pub struct PairwiseMrMetadataInput<'a> {
    /// The plumbing half of the configuration: output root, threads, write mode.
    pub run: &'a CausalRunConfig,
    /// The pairwise stage's own knobs.
    pub config: &'a PairwiseMrConfig,
    /// Traits the source list supplied, which the plan may not have used all of.
    pub n_traits: usize,
    pub exposure_ids: Vec<String>,
    pub outcome_ids: Vec<String>,
    pub n_pairs_planned: usize,
    pub trait_correlation_supplied: bool,
    pub ld_consulted: bool,
    pub instrument_allowlist: Option<InstrumentAllowlistSummary>,
    pub outputs: PairwiseMrOutputSummary,
    pub counts: CausalCounts,
    pub timing: CausalTiming,
    pub error_summary: PairwiseMrErrorSummary,
}

/// Empty payload for a run that failed after the id was assigned.
///
/// Records the output root and write mode known at assignment. Trait axes and
/// counters stay empty because the failure may have happened before they were
/// resolved.
pub fn failed_pairwise_mr_payload(
    run: &CausalRunConfig,
    config: &PairwiseMrConfig,
) -> PairwiseMrAnalysisMetadata {
    PairwiseMrAnalysisMetadata {
        inputs: PairwiseMrInputSummary {
            exposure_ids: Vec::new(),
            outcome_ids: Vec::new(),
            n_traits: 0,
            n_pairs_planned: 0,
            output_path: run.output_path.clone(),
            trait_correlation_supplied: false,
            ld_consulted: false,
            instrument_allowlist: None,
        },
        parameters: parameters(run, config),
        outputs: PairwiseMrOutputSummary {
            estimate_rows: 0,
            instrument_rows: 0,
            staged_files: 0,
        },
        counts: CausalCounts::default(),
        timing: CausalTiming {
            total_seconds: 0.0,
            fit_seconds: 0.0,
            write_seconds: 0.0,
        },
        error_summary: PairwiseMrErrorSummary::default(),
    }
}

/// Shape the run-end facts into this stage's payload.
pub fn pairwise_mr_payload(input: PairwiseMrMetadataInput<'_>) -> PairwiseMrAnalysisMetadata {
    PairwiseMrAnalysisMetadata {
        inputs: PairwiseMrInputSummary {
            exposure_ids: input.exposure_ids,
            outcome_ids: input.outcome_ids,
            n_traits: input.n_traits,
            n_pairs_planned: input.n_pairs_planned,
            output_path: input.run.output_path.clone(),
            trait_correlation_supplied: input.trait_correlation_supplied,
            ld_consulted: input.ld_consulted,
            instrument_allowlist: input.instrument_allowlist,
        },
        parameters: parameters(input.run, input.config),
        outputs: input.outputs,
        counts: input.counts,
        timing: input.timing,
        error_summary: input.error_summary,
    }
}

pub(crate) fn parameters(run: &CausalRunConfig, config: &PairwiseMrConfig) -> PairwiseMrParameters {
    let screen = config.effective_pair_screen();
    PairwiseMrParameters {
        methods: config.methods.clone(),
        pair_policy: config.pairs.kind().to_string(),
        // The resolved count, not the configured `0`, so the sidecar reports the
        // parallelism the run had rather than the request for one.
        num_threads: run.effective_num_threads(),
        write_mode: run.write_mode.to_string(),
        instrument_p_threshold: config.effective_instrument_p_threshold(),
        chromosomes: config.chromosomes.clone(),
        output_min_p: config.method_params.effective_p_value_floor().min_p(),
        weak_instrument_f_threshold: config.method_params.weak_instrument_f_threshold,
        trait_correlation_floor: screen.trait_correlation_floor(),
        trait_correlation_floor_rejected: config.pair_screen_floor_was_rejected(),
        decline_recording: config.decline_recording,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_input<'a>(
        run: &'a CausalRunConfig,
        config: &'a PairwiseMrConfig,
    ) -> PairwiseMrMetadataInput<'a> {
        PairwiseMrMetadataInput {
            run,
            config,
            n_traits: 2,
            exposure_ids: vec!["ldl".to_string(), "cad".to_string()],
            outcome_ids: vec!["ldl".to_string(), "cad".to_string()],
            n_pairs_planned: 4,
            trait_correlation_supplied: true,
            ld_consulted: false,
            instrument_allowlist: None,
            outputs: PairwiseMrOutputSummary {
                estimate_rows: 2,
                instrument_rows: 6,
                staged_files: 2,
            },
            counts: CausalCounts {
                estimates: 2,
                self_pairs_skipped: 2,
                ..CausalCounts::default()
            },
            timing: CausalTiming {
                total_seconds: 1.5,
                fit_seconds: 1.0,
                write_seconds: 0.25,
            },
            error_summary: PairwiseMrErrorSummary::default(),
        }
    }

    #[test]
    fn the_payload_round_trips() {
        let run = CausalRunConfig {
            output_path: "/tmp/out/".to_string(),
            ..CausalRunConfig::default()
        };
        let config = PairwiseMrConfig {
            methods: vec!["ivw_fe".to_string()],
            ..PairwiseMrConfig::default()
        };
        let payload = pairwise_mr_payload(sample_input(&run, &config));

        let json = serde_json::to_string(&payload).expect("serializable");
        let back: PairwiseMrAnalysisMetadata = serde_json::from_str(&json).expect("deserializable");
        assert_eq!(back.inputs.n_traits, 2);
        assert_eq!(back.inputs.n_pairs_planned, 4);
        assert_eq!(back.outputs.staged_files, 2);
        assert_eq!(back.counts.estimates, 2);
        assert_eq!(
            back.parameters.pair_policy, "full_grid",
            "the grid a run fitted must be reconstructable from the sidecar alone"
        );
    }

    /// A narrowed grid must be visible in the sidecar: the policy that ran, the two
    /// axes, and the pair count it implies. Without them a run that fitted 6 pairs of a
    /// 5-trait panel is indistinguishable from one whose sources went missing.
    #[test]
    fn a_narrowed_policy_is_reported_with_both_axes_and_the_pair_count() {
        let run = CausalRunConfig::default();
        let config = PairwiseMrConfig {
            pairs: crate::runner::PairPolicy::ExposuresVsOutcomes {
                exposures: vec!["ldl".to_string()],
                outcomes: vec!["cad".to_string(), "t2d".to_string()],
            },
            ..PairwiseMrConfig::default()
        };
        let mut input = sample_input(&run, &config);
        input.n_traits = 5;
        input.exposure_ids = vec!["ldl".to_string()];
        input.outcome_ids = vec!["cad".to_string(), "t2d".to_string()];
        input.n_pairs_planned = 2;

        let payload = pairwise_mr_payload(input);
        let inputs = &payload.inputs;
        assert_eq!(payload.parameters.pair_policy, "exposures_vs_outcomes");
        assert_eq!(inputs.n_traits, 5, "the panel is still five sources");
        assert_eq!(inputs.exposure_ids, ["ldl"]);
        assert_eq!(inputs.outcome_ids, ["cad", "t2d"]);
        assert_eq!(
            inputs.n_pairs_planned, 2,
            "not the panel's 25; the counts reconcile against this"
        );
    }

    /// The reason the payload reads `effective_*` and never the raw fields: an operator
    /// who typed a nonsense threshold must be able to see which number the fits used.
    #[test]
    fn parameters_report_the_effective_values_not_the_configured_ones() {
        let run = CausalRunConfig {
            output_path: "/tmp/out".to_string(),
            num_threads: 0,
            ..CausalRunConfig::default()
        };
        let config = PairwiseMrConfig {
            // Out of range on both knobs.
            instrument_p_threshold: 42.0,
            trait_correlation_floor: Some(10.0),
            ..PairwiseMrConfig::default()
        };
        let payload = pairwise_mr_payload(sample_input(&run, &config));
        let parameters = &payload.parameters;

        assert_eq!(parameters.instrument_p_threshold, 5e-8);
        assert_eq!(
            parameters.trait_correlation_floor, None,
            "a rejected floor must read as no floor, not as the rejected number"
        );
        assert!(
            parameters.trait_correlation_floor_rejected,
            "and the rejection has to be visible, or a run that screened nothing looks \
             like one that was never asked to"
        );
        assert!(parameters.num_threads >= 1);
    }

    /// A configured floor with no `P` screens nothing while looking configured. The two
    /// fields together are what distinguish that from a disabled screen.
    #[test]
    fn a_missing_correlation_matrix_is_distinguishable_from_a_disabled_screen() {
        let run = CausalRunConfig {
            output_path: "/tmp/out".to_string(),
            ..CausalRunConfig::default()
        };
        let config = PairwiseMrConfig {
            trait_correlation_floor: Some(0.05),
            ..PairwiseMrConfig::default()
        };
        let mut input = sample_input(&run, &config);
        input.trait_correlation_supplied = false;
        let payload = pairwise_mr_payload(input);

        assert!(!payload.inputs.trait_correlation_supplied);
        assert_eq!(
            payload.parameters.trait_correlation_floor,
            Some(0.05),
            "the floor was accepted; what was missing was the matrix to read"
        );
        assert!(!payload.parameters.trait_correlation_floor_rejected);
    }

    #[test]
    fn pairwise_mr_golden_sidecars() {
        use crate::error::CausalErrorKind;
        use crate::runner::tallies::AllowlistMatches;
        use empiroar_runtime::run_errors::SummaryBuilder;
        use empiroar_runtime::run_metadata::{EnvelopeErrorTotals, RunReport};

        let run = CausalRunConfig {
            output_path: "/results/mr".to_string(),
            num_threads: 4,
            write_mode: empiroar_storage::WriteMode::Overwrite,
            ..CausalRunConfig::default()
        };
        let config = PairwiseMrConfig {
            methods: vec!["ivw_fe".to_string()],
            chromosomes: Some(vec!["1".to_string(), "21".to_string()]),
            trait_correlation_floor: Some(0.05),
            ..PairwiseMrConfig::default()
        };
        let mut builder = SummaryBuilder::<CausalWorkUnit, CausalErrorKind, ()>::new();
        builder.record_failure(
            CausalWorkUnit::new("cad"),
            CausalErrorKind::InsufficientInstruments,
            Some("2 instruments at p <= 5e-8".to_string()),
        );
        builder.record_exception(
            CausalWorkUnit::new("ldl"),
            CausalErrorKind::WeakInstruments,
            1,
            Some("mean F = 4.2".to_string()),
        );
        let error_summary = builder
            .with_work_units_planned(3)
            .with_work_units_with_results(2)
            .finish();
        let totals = EnvelopeErrorTotals::from(&error_summary.totals);
        let mut input = sample_input(&run, &config);
        input.n_traits = 3;
        input.exposure_ids = vec!["ldl".to_string(), "cad".to_string(), "t2d".to_string()];
        input.outcome_ids = input.exposure_ids.clone();
        input.n_pairs_planned = 9;
        input.ld_consulted = true;
        input.instrument_allowlist = Some(InstrumentAllowlistSummary {
            n_entries: 40,
            n_exposures_covered: 3,
            matches: AllowlistMatches {
                variants_matched: 31,
                exposures_with_matches: 2,
                exposures_with_zero_matches: 1,
            },
        });
        input.counts = CausalCounts {
            estimates: 2,
            failed_fits: 1,
            caveated_fits: 1,
            declined: 1,
            self_pairs_skipped: 3,
            failed_exposures: 0,
            exposures_without_instruments: 1,
            pairs_abandoned: 2,
        };
        input.error_summary = error_summary;
        let report = RunReport::ok(pairwise_mr_payload(input)).with_error_totals(Some(totals));
        let golden = empiroar_run_metadata_conformance::Golden::new(
            "mr",
            crate::runner::stage::PAIRWISE_MR_STAGE,
            empiroar_run_metadata_conformance::ENVELOPE_SCHEMA,
        )
        .with_parameter_report(
            crate::runner::parameter_report::parameter_report(
                &run,
                &config,
                &crate::runner::parameter_report::MrInputPaths::default(),
            )
            .expect("mr report"),
        );
        let completed = golden.completed(report);
        let failed = golden.failed(|| failed_pairwise_mr_payload(&run, &config));
        assert_eq!(completed["status"], "completed_with_failures");
        assert_eq!(failed["analysis_specific"]["parameters"]["num_threads"], 4);
    }

    /// The sidecar writer's run session consumes the storage policy the
    /// composition root accepted, never a worker budget a config could forward.
    ///
    /// In-crate because [`PairwiseMrMetadataInput`] names a
    /// [`PairwiseMrOutputSummary`] the crate does not re-export, so an
    /// integration binary cannot construct the input — the same
    /// crate-internal allowance the pheno metadata writers recorded in 12d.
    /// This is the only owner-accepting test in the lib test process (every
    /// sibling writes local paths), and it serializes its observations
    /// inside one `#[test]` fn for that reason.
    ///
    /// The remote root is an empty-bucket `gs:///` URI: the session's
    /// backend creation consumes the accepted policy *before* store
    /// construction fails with a named error, and the observation is
    /// hermetic (no credentials, no network). A local session first pins
    /// that the local path stays setup-free with the owner unconfigured,
    /// and an unconfigured remote session is refused with the named
    /// missing-policy diagnosis before any store is constructed.
    #[test]
    fn run_session_consumes_the_accepted_policy() {
        use crate::CausalError;
        use empiroar_runtime::run_metadata::{RunAnnotations, RunSession};
        use empiroar_settings::{Source, Sourced};
        use empiroar_storage::WriteMode;
        use empiroar_storage::{
            configure_storage_policy, storage_runtime_state, StorageRuntimeState, StorageWorkers,
        };

        let selected = StorageWorkers::from_settings(&Sourced::new(
            5,
            Source::Env {
                name: "EMPIROAR_STORAGE_WORKERS",
            },
        ));
        let stage = crate::runner::stage::PAIRWISE_MR_STAGE;

        // Local setup-free: a local session needs no accepted policy at all.
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_string_lossy().into_owned();
        let annotations = RunAnnotations::default();
        let run = CausalRunConfig {
            output_path: root.clone(),
            ..CausalRunConfig::default()
        };
        let config = PairwiseMrConfig::default();
        RunSession::open(stage, annotations.clone(), &root, WriteMode::ErrorIfExists)
            .expect("local session open")
            .with_parameter_report(
                crate::runner::parameter_report::parameter_report(
                    &run,
                    &config,
                    &crate::runner::parameter_report::MrInputPaths::default(),
                )
                .expect("mr report"),
            )
            .run(
                |_| {
                    Ok::<_, CausalError>((
                        (),
                        empiroar_runtime::run_metadata::RunReport::ok(pairwise_mr_payload(
                            sample_input(&run, &config),
                        )),
                    ))
                },
                || panic!("the local body must not fail"),
            )
            .expect("local run");
        assert_eq!(
            storage_runtime_state(),
            StorageRuntimeState::Unconfigured,
            "a local session must not construct a storage runtime"
        );

        // Unconfigured remote session: refused with the named
        // missing-policy diagnosis before any store is constructed, and
        // the owner stays Unconfigured.
        let error = match RunSession::open(
            stage,
            annotations,
            "gs:///missing-bucket/md",
            WriteMode::ErrorIfExists,
        ) {
            Err(error) => error,
            Ok(session) => {
                drop(session);
                panic!("an unconfigured remote session must be refused")
            }
        };
        let message = error.to_string();
        assert!(
            message.contains("storage policy not accepted"),
            "the unconfigured session fails with the named missing-policy \
              diagnosis: {message}"
        );
        assert!(
            message.contains("configure_storage_policy"),
            "the refusal names the composition-root remedy: {message}"
        );
        assert!(
            !message.contains("Missing bucket"),
            "the refusal happens before store construction: {message}"
        );
        assert_eq!(
            storage_runtime_state(),
            StorageRuntimeState::Unconfigured,
            "the refused remote session must leave the owner unconfigured"
        );

        // Composition-root acceptance: accept the selected policy once
        // (no runtime built); the remote session then proceeds past the
        // owner and dies on the named empty-bucket store error, with the
        // runtime built lazily from the accepted policy. The session makes
        // no policy request.
        configure_storage_policy(&selected).expect("the composition root accepts the policy");
        assert_eq!(
            storage_runtime_state(),
            StorageRuntimeState::AcceptedOnly(selected.clone()),
            "acceptance alone must not construct the runtime"
        );

        let error = match RunSession::open(
            stage,
            RunAnnotations::default(),
            "gs:///missing-bucket/md",
            WriteMode::ErrorIfExists,
        ) {
            Err(error) => error,
            Ok(session) => {
                drop(session);
                panic!("the empty bucket must fail store construction")
            }
        };
        let message = error.to_string();
        assert!(
            message.contains("Missing bucket"),
            "the session failure is the named empty-bucket error: {message}"
        );
        assert!(
            !message.contains("storage runtime conflict"),
            "the session under the accepted policy is not a conflict: {message}"
        );
        assert_eq!(
            storage_runtime_state(),
            StorageRuntimeState::RuntimeAvailable(selected),
            "the session consumes the accepted policy and builds the runtime lazily"
        );
    }
}
