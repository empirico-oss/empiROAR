//! `add_missingness`: a ROAR dataset in, the same dataset with a seeded mask out.
//!
//! No tree sequence is read. The input is a written `.roar` dataset and the only
//! thing that changes is which genotypes are missing, injected by
//! [`crate::missingness::MissingnessInjectingSource`] as the rows stream out of the
//! reader. That is what makes this operation usable against a dataset produced
//! anywhere — including by `empiroar convert` — rather than only against one this
//! crate has just written.
//!
//! # What this operation contributes, and what it borrows
//!
//! Only the mask and the input dataset's coding claims. The stack itself is
//! [`crate::align::WriteStack::for_roar_rewrite`], and the chromosome fan-out and
//! the single metadata commit are [`write_dataset`], so the one thing this module
//! decides is what to read out of the input's `metadata.json` and hand forward:
//! whether its bitmaps are already minor-encoded, and the tier claim a mask does
//! not change. Both are facts of the input dataset that no stack can derive for
//! itself — see that constructor for what goes wrong when either is guessed.

use serde::{Deserialize, Serialize};

use empiroar_storage::StorageBackend;

use crate::align::WriteStack;
use crate::error::{Result, SimulationError};
use crate::missingness::masked_roar_source;
use crate::missingness::table::MissingnessRates;
use empiroar_trees::StepTimings;

use super::dataset::{write_dataset, ChromWriteSummary, DatasetWrite, WriteTuning};
use super::reference::{require_path, storage_for};

/// Seed used when the caller names none.
///
/// Fixed rather than drawn from the clock: a masked dataset must be reproducible
/// from its config alone, and a default that changed per run would make two
/// otherwise identical invocations produce different data with no record of why.
pub const DEFAULT_MISSINGNESS_SEED: u64 = 0x4D49_5353_494E_4700;

/// Inputs to [`add_missingness`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AddMissingnessConfig {
    /// The `.roar` dataset to read. Required.
    pub input_path: String,
    /// Where the masked dataset goes. Required, and must differ from
    /// `input_path`: the output is overwritten before it is written, so writing in
    /// place would delete the input.
    pub output_path: String,
    /// Per-variant missing rate, in `[0, 1]`.
    pub variant_rate: f64,
    /// Additional per-sample rate, in `[0, 1]`. The two combine as
    /// `1 - (1 - variant_rate)(1 - sample_rate)`; leaving this at `0` gives exactly
    /// the uniform per-variant model.
    pub sample_rate: f64,
    pub seed: u64,
    pub tuning: WriteTuning,
    /// `metadata.json:description`. Defaults to a line naming the input and rate.
    pub description: Option<String>,
}

impl Default for AddMissingnessConfig {
    fn default() -> Self {
        Self {
            input_path: String::new(),
            output_path: String::new(),
            variant_rate: 0.0,
            sample_rate: 0.0,
            seed: DEFAULT_MISSINGNESS_SEED,
            tuning: WriteTuning::default(),
            description: None,
        }
    }
}

impl AddMissingnessConfig {
    pub fn new(
        input_path: impl Into<String>,
        output_path: impl Into<String>,
        variant_rate: f64,
    ) -> Self {
        Self {
            input_path: input_path.into(),
            output_path: output_path.into(),
            variant_rate,
            ..Default::default()
        }
    }

    /// The rates, with each value range-checked by [`MissingnessRates`] rather than
    /// here — one definition of what a valid rate is.
    pub fn rates(&self) -> Result<MissingnessRates> {
        MissingnessRates::new(self.variant_rate, self.sample_rate)
    }

    pub fn validate(&self) -> Result<()> {
        require_path("input_path", &self.input_path)?;
        require_path("output_path", &self.output_path)?;
        if self.input_path == self.output_path {
            return Err(SimulationError::Config {
                detail: format!(
                    "output_path {} is the input dataset; the output is overwritten before it \
                     is written, so an in-place rewrite would delete the rows it is about to \
                     read",
                    self.output_path
                ),
            });
        }
        let rates = self.rates()?;
        if rates.is_vacuous() {
            return Err(SimulationError::Config {
                detail: "both missingness rates are zero, which would copy the dataset \
                         unchanged at the cost of a full rewrite"
                    .to_owned(),
            });
        }
        Ok(())
    }
}

/// What [`add_missingness`] wrote.
///
/// The three rate fields are flat `f64`s rather than a nested
/// [`MissingnessRates`]: that type keeps its fields private behind accessors,
/// and `genotype_probability` — the combined per-genotype probability the mask
/// actually draws against — is the number a caller checks a realised missing
/// fraction against, so it is reported rather than left to be re-derived.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AddMissingnessResult {
    pub input_path: String,
    pub output_path: String,
    pub variant_rate: f64,
    pub sample_rate: f64,
    /// `1 - (1 - variant_rate)(1 - sample_rate)`: the probability any one genotype
    /// is masked.
    pub genotype_probability: f64,
    pub seed: u64,
    /// Genotype columns, carried through from the input unchanged.
    pub individuals: usize,
    /// One entry per written Hive partition, in write order.
    pub chroms: Vec<ChromWriteSummary>,
    pub rows_written: u64,
    pub files_written: usize,
    /// The input's tier claim, carried forward. A mask changes no label, so this is
    /// the input's value and not a fresh derivation.
    pub reference_used: bool,
    pub minor_allele_encoded: bool,
    pub timings: StepTimings,
}

/// Rewrite a ROAR dataset with a seeded missingness mask.
///
/// The backend the masked dataset is written through consumes the
/// process's accepted storage policy when `output_path` is remote — the
/// same policy the input reader consumes when `input_path` is remote —
/// while a run that is local on both sides never consults the storage
/// owner.
pub fn add_missingness(config: &AddMissingnessConfig) -> Result<AddMissingnessResult> {
    config.validate()?;
    let mut timings = StepTimings::new();
    let storage = storage_for(&config.output_path)?;
    mask(config, storage.as_ref(), &mut timings)
}

/// The half of [`add_missingness`] that takes a caller's storage backend, so the
/// orchestrator can drive it with the one it already opened.
///
/// # Arguments
///
/// * `config` — validated missingness operation inputs.
/// * `storage` — output backend already selected by the composition root.
/// * `timings` — shared timing collector updated by each rewrite phase.
pub fn mask(
    config: &AddMissingnessConfig,
    storage: &dyn StorageBackend,
    timings: &mut StepTimings,
) -> Result<AddMissingnessResult> {
    config.validate()?;
    let rates = config.rates()?;
    let options = config.tuning.shard_options();

    // The reader's block size is the write's batch width, so one `next_batch` call
    // decodes roughly one block: a smaller block would decode the same rows several
    // times over, a larger one would decode rows the window does not want.
    let stack = timings.time("open_input", || {
        // The stack's input reader: a remote input consumes the accepted
        // storage policy, like every other roar consumer.
        let masked = masked_roar_source(
            &config.input_path,
            options.rows_per_batch,
            rates,
            config.seed,
        )?;
        // Read before the source is boxed: these are the input dataset's own facts,
        // and once it is a `dyn GenotypeBatchSource` there is no typed handle left
        // to ask. `minor_allele_encoded` is the input's value as written, not the
        // one this run will commit, because that is the question minor encoding is
        // asking.
        let input_coding = masked.inner().repository().metadata.coding();
        Ok::<_, SimulationError>(WriteStack::for_roar_rewrite(Box::new(masked), input_coding))
    })?;

    let description = config.description.clone().unwrap_or_else(|| {
        format!(
            "empiroar-simulation add_missingness over {} at p={:.6} (seed {})",
            config.input_path,
            rates.genotype_probability(),
            config.seed
        )
    });
    let write = DatasetWrite {
        output_path: &config.output_path,
        description: &description,
        options,
    };
    let outcome = config
        .tuning
        .install(|| write_dataset(&stack, &write, storage, timings))?;

    Ok(AddMissingnessResult {
        input_path: config.input_path.clone(),
        output_path: outcome.output_path,
        variant_rate: rates.variant_rate(),
        sample_rate: rates.sample_rate(),
        genotype_probability: rates.genotype_probability(),
        seed: config.seed,
        individuals: outcome.sample_count,
        chroms: outcome.chroms,
        rows_written: outcome.rows_written,
        files_written: outcome.files_written,
        reference_used: outcome.reference_used,
        minor_allele_encoded: outcome.minor_allele_encoded,
        timings: timings.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_in_place_rewrite_is_rejected() {
        let config = AddMissingnessConfig::new("/tmp/a.roar", "/tmp/a.roar", 0.1);
        let err = config.validate().expect_err("same path");
        assert!(err.to_string().contains("in-place"), "got {err}");
    }

    #[test]
    fn a_vacuous_rate_pair_is_rejected_rather_than_copying_the_dataset() {
        let config = AddMissingnessConfig::new("/tmp/a.roar", "/tmp/b.roar", 0.0);
        assert!(matches!(
            config.validate(),
            Err(SimulationError::Config { .. })
        ));
    }

    #[test]
    fn an_out_of_range_rate_is_rejected_by_the_rate_type() {
        let config = AddMissingnessConfig::new("/tmp/a.roar", "/tmp/b.roar", 1.5);
        assert!(config.validate().is_err());
    }

    #[test]
    fn the_combined_probability_is_reported_not_left_to_be_rederived() {
        let mut config = AddMissingnessConfig::new("/tmp/a.roar", "/tmp/b.roar", 0.1);
        config.sample_rate = 0.2;
        let rates = config.rates().expect("valid rates");
        assert!((rates.genotype_probability() - (1.0 - 0.9 * 0.8)).abs() < 1e-12);
    }

    /// A tree sequence stores only hard calls, and a mask makes none, so both the
    /// ingested and the masked dataset record `file` over the genotypes.
    #[test]
    fn a_masked_dataset_records_the_hard_call_rule_of_its_input() {
        use crate::pipeline::trees_to_roar::{trees_to_roar, TreesToRoarConfig};
        use empiroar_core::hard_call_rule::{HardCallRule, SourceField};
        use empiroar_genotype_io::parquet_utils::read_existing_metadata;

        let dir = tempfile::tempdir().expect("tempdir");
        let path = |name: &str| dir.path().join(name).to_str().unwrap().to_owned();
        let trees = path("cohort.trees");
        crate::fixtures::dump(&crate::fixtures::three_tree_diploid_cohort(), &trees)
            .expect("dump fixture");
        let (ingested, masked) = (path("cohort.roar"), path("masked.roar"));

        trees_to_roar(&TreesToRoarConfig::new(&trees, &ingested)).expect("ingest");
        add_missingness(&AddMissingnessConfig::new(&ingested, &masked, 0.5)).expect("mask");

        let expected = Some(HardCallRule::file(SourceField::Genotypes));
        for dataset in [&ingested, &masked] {
            let metadata = read_existing_metadata(dataset)
                .expect("read")
                .expect("metadata exists");
            assert_eq!(metadata.hard_calls, expected, "{dataset}");
        }
    }

    #[test]
    fn the_seed_default_is_fixed_so_a_run_is_reproducible_from_its_config() {
        let config: AddMissingnessConfig =
            serde_json::from_str(r#"{"input_path":"a","output_path":"b","variant_rate":0.1}"#)
                .expect("deserialise");
        assert_eq!(config.seed, DEFAULT_MISSINGNESS_SEED);
    }
}
