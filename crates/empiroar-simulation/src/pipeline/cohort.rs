//! `simulate_cohort_to_roar`: the three operations in order, over one plan.
//!
//! This is the entry point a caller who wants "a simulated cohort as a ROAR
//! dataset" reaches for. It runs the reference pass, then the ingest, then the
//! optional missingness rewrite, and returns each step's own result alongside a
//! merged timing breakdown.
//!
//! # One plan, not two that agree
//!
//! The reference pass and the ingest pass must walk identical rows. Run
//! separately, each builds its own [`empiroar_trees::plan::chrom_plan::ChromPlan`]
//! and the
//! fingerprint in the reference report is what catches a divergence after the fact.
//! Here the plan is built *once* and the same [`std::sync::Arc`] is handed to both
//! passes, so there is nothing to diverge: a bug that made two builds disagree
//! cannot express itself through one object. The fingerprint check still runs
//! inside [`super::trees_to_roar::ingest`] — it is not skipped for being redundant,
//! because the day it stops passing here is the day the report and the plan have
//! stopped meaning the same thing, and that is worth failing on.
//!
//! # What the timings look like
//!
//! `load_trees` and `plan` are recorded once, unprefixed: they are shared work and
//! attributing them to either pass would be a lie. Each step's own breakdown is
//! folded in under its name (`reference.write_reference`, `ingest.write_chroms`,
//! `missingness.commit_metadata`) via [`StepTimings::extend_prefixed`]. The same
//! numbers also appear, unprefixed, inside each nested result — those results are
//! standalone records of their step, and a caller reading only
//! [`SimulateCohortResult::timings`] gets the whole run in execution order.
//!
//! `total_seconds` is the call's own wall clock and is *not* the sum of the steps:
//! chromosomes are written concurrently, so the per-chromosome entries overlap.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use empiroar_convert::convert::ReferenceUnalignedVariants;

use crate::error::Result;
use empiroar_trees::plan::chrom_plan::PlanSummary;
use empiroar_trees::plan::{ChromLayout, PlanPolicy, PlannedCohort, RunIrregularities};
use empiroar_trees::StepTimings;

use super::dataset::WriteTuning;
use super::missingness::{
    mask, AddMissingnessConfig, AddMissingnessResult, DEFAULT_MISSINGNESS_SEED,
};
use super::reference::{require_path, storage_for, write_for, ReferenceFromTreeResult};
use super::trees_to_roar::{ingest, TreesToRoarResult};

/// The optional masking step of an orchestrated run.
///
/// A separate output path rather than an in-place rewrite: both datasets are worth
/// keeping, since the unmasked one is the ground truth a test compares a
/// missingness-aware analysis against.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MissingnessStep {
    /// Where the masked dataset goes. Required when this step is present.
    pub output_path: String,
    pub variant_rate: f64,
    pub sample_rate: f64,
    pub seed: u64,
}

impl Default for MissingnessStep {
    fn default() -> Self {
        Self {
            output_path: String::new(),
            variant_rate: 0.0,
            sample_rate: 0.0,
            seed: DEFAULT_MISSINGNESS_SEED,
        }
    }
}

impl MissingnessStep {
    pub fn new(output_path: impl Into<String>, variant_rate: f64) -> Self {
        Self {
            output_path: output_path.into(),
            variant_rate,
            ..Default::default()
        }
    }
}

/// Inputs to [`simulate_cohort_to_roar`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SimulateCohortConfig {
    /// Path to the `.trees` file. Required.
    pub trees_path: String,
    /// Where the ingested dataset goes. Required.
    pub output_path: String,
    pub chroms: ChromLayout,
    pub policy: PlanPolicy,
    /// `Some` runs the reference pass first and aligns the ingest against what it
    /// wrote. `None` skips it and writes a Tier C dataset.
    pub reference_fasta: Option<String>,
    pub unaligned_variants: ReferenceUnalignedVariants,
    /// `Some` rewrites the ingested dataset with a seeded mask.
    pub missingness: Option<MissingnessStep>,
    pub memory_ceiling_bytes: Option<usize>,
    pub tuning: WriteTuning,
    pub description: Option<String>,
}

impl SimulateCohortConfig {
    pub fn new(trees_path: impl Into<String>, output_path: impl Into<String>) -> Self {
        Self {
            trees_path: trees_path.into(),
            output_path: output_path.into(),
            ..Default::default()
        }
    }

    pub fn with_reference(mut self, fasta_path: impl Into<String>) -> Self {
        self.reference_fasta = Some(fasta_path.into());
        self
    }

    pub fn with_missingness(mut self, step: MissingnessStep) -> Self {
        self.missingness = Some(step);
        self
    }

    /// Reject the whole run before anything is opened.
    ///
    /// Every sub-config is built and validated here rather than at the step that
    /// consumes it, so a bad missingness rate fails before a multi-hour ingest runs
    /// rather than after it.
    pub fn validate(&self) -> Result<()> {
        require_path("trees_path", &self.trees_path)?;
        require_path("output_path", &self.output_path)?;
        self.ingest_config().validate()?;
        if let Some(step) = &self.missingness {
            self.missingness_config(step).validate()?;
        }
        Ok(())
    }

    /// The standalone ingest config this run is equivalent to, so validation and
    /// the request are derived from one projection rather than two.
    fn ingest_config(&self) -> super::trees_to_roar::TreesToRoarConfig {
        super::trees_to_roar::TreesToRoarConfig {
            trees_path: self.trees_path.clone(),
            output_path: self.output_path.clone(),
            chroms: self.chroms.clone(),
            policy: self.policy,
            reference_fasta: self.reference_fasta.clone(),
            unaligned_variants: self.unaligned_variants,
            memory_ceiling_bytes: self.memory_ceiling_bytes,
            tuning: self.tuning,
            description: self.description.clone(),
        }
    }

    fn missingness_config(&self, step: &MissingnessStep) -> AddMissingnessConfig {
        AddMissingnessConfig {
            input_path: self.output_path.clone(),
            output_path: step.output_path.clone(),
            variant_rate: step.variant_rate,
            sample_rate: step.sample_rate,
            seed: step.seed,
            tuning: self.tuning,
            description: self.description.clone(),
        }
    }
}

/// What [`simulate_cohort_to_roar`] produced.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulateCohortResult {
    pub trees_path: String,
    /// The dataset a caller should read: the masked one when missingness ran, the
    /// ingested one otherwise. Named so a caller does not have to re-derive which
    /// of the two output paths is the answer.
    pub dataset_path: String,
    pub reference: Option<ReferenceFromTreeResult>,
    pub ingest: TreesToRoarResult,
    pub missingness: Option<AddMissingnessResult>,
    /// Diploid individuals, from the shared plan.
    pub individuals: usize,
    /// The shared plan, one entry per chromosome. Both passes walked exactly these
    /// rows; there is no second plan for them to be compared against.
    pub plans: Vec<PlanSummary>,
    pub irregularities: RunIrregularities,
    /// Every step of every pass, in execution order, prefixed by pass.
    pub timings: StepTimings,
    /// The call's own wall clock. Not the sum of `timings`, which overlap.
    pub total_seconds: f64,
}

/// Run the reference pass, the ingest and the optional mask over one shared plan.
///
/// Every remote creation of the orchestrated run — the reference FASTA
/// write, the ingest's output, and the masked rewrite — consumes the
/// process's accepted storage policy, so all three passes share one
/// policy. Local outputs never consult the storage owner.
pub fn simulate_cohort_to_roar(config: &SimulateCohortConfig) -> Result<SimulateCohortResult> {
    config.validate()?;
    let started = Instant::now();
    let mut timings = StepTimings::new();

    let cohort = PlannedCohort::load(
        &config.trees_path,
        &config.chroms,
        &config.policy,
        &mut timings,
    )?;

    let reference = match &config.reference_fasta {
        Some(fasta) => {
            let reference_storage = storage_for(fasta)?;
            let mut step_timings = StepTimings::new();
            let result = write_for(
                &cohort,
                fasta,
                reference_storage.as_ref(),
                &mut step_timings,
            )?;
            timings.extend_prefixed("reference", step_timings);
            Some(result)
        }
        None => None,
    };

    // The ingest is `empiroar-convert`'s `--from trees`, driven over the plan the
    // reference pass just used rather than over a second one built from the same
    // file. It records its own breakdown, which is folded in under `ingest.`.
    let ingest_result = ingest(&cohort, &config.ingest_config())?;
    timings.extend_prefixed("ingest", ingest_result.timings.clone());

    let missingness = match &config.missingness {
        Some(step) => {
            let masked_config = config.missingness_config(step);
            let masked_storage = storage_for(&masked_config.output_path)?;
            let mut step_timings = StepTimings::new();
            let result = mask(&masked_config, masked_storage.as_ref(), &mut step_timings);
            timings.extend_prefixed("missingness", step_timings);
            Some(result?)
        }
        None => None,
    };

    let dataset_path = missingness.as_ref().map_or_else(
        || ingest_result.output_path.clone(),
        |m| m.output_path.clone(),
    );

    Ok(SimulateCohortResult {
        trees_path: cohort.handle().origin().display().to_string(),
        dataset_path,
        reference,
        ingest: ingest_result,
        missingness,
        individuals: cohort.individuals(),
        plans: cohort.summaries(),
        irregularities: cohort.irregularities(),
        timings,
        total_seconds: started.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::SimulationError;

    #[test]
    fn a_bad_missingness_rate_fails_before_the_ingest_runs() {
        let config = SimulateCohortConfig::new("/tmp/x.trees", "/tmp/out.roar")
            .with_missingness(MissingnessStep::new("/tmp/masked.roar", 1.5));
        assert!(matches!(
            config.validate(),
            Err(SimulationError::Config { .. })
        ));
    }

    /// The masked output cannot be the ingested one: the rewrite overwrites its
    /// destination before reading its source.
    #[test]
    fn masking_into_the_ingest_output_is_rejected() {
        let config = SimulateCohortConfig::new("/tmp/x.trees", "/tmp/out.roar")
            .with_missingness(MissingnessStep::new("/tmp/out.roar", 0.1));
        assert!(config.validate().is_err());
    }

    #[test]
    fn a_remote_reference_is_rejected_by_the_orchestrator_too() {
        let config = SimulateCohortConfig::new("/tmp/x.trees", "/tmp/out.roar")
            .with_reference("s3://bucket/ref.fasta");
        assert!(config.validate().is_err());
    }

    #[test]
    fn the_config_round_trips_through_json() {
        let config = SimulateCohortConfig::new("/tmp/x.trees", "/tmp/out.roar")
            .with_reference("/tmp/ref.fasta")
            .with_missingness(MissingnessStep::new("/tmp/masked.roar", 0.05));
        let json = serde_json::to_string(&config).expect("serialise");
        let back: SimulateCohortConfig = serde_json::from_str(&json).expect("deserialise");
        assert_eq!(back, config);
    }
}
