//! GWAS config, defaults, Firth standard-error parsing, and MAC-filter resolution.

use std::error::Error;

use empiroar_core::PhenotypePlan;
use empiroar_identity::variant_utils::RegionalInterval;
use empiroar_repos::phenotype_repo::PhenotypeType;
use empiroar_storage::WriteMode;

use crate::FeScoreRowMode;

pub mod defaults {

    pub const GWAS_BLOCK_SIZE: usize = 20_000;
    pub const GWAS_FIRTH_THRESHOLD: f64 = 0.05;
    pub const GWAS_FIRTH_SPARSE_MAC_THRESHOLD: u64 = 50;
    /// The called-cell Fisher route is opt-in.
    pub const GWAS_MIN_CELL_COUNT: u32 = 0;
    pub const GWAS_MIN_EFFECTIVE_MAC_FILTER: u32 = 1;
    /// Inclusive effective minor allele count ceiling of the sparse-correction
    /// Fisher route. The count is `min(ALT, REF)` on the emitted table.
    pub const GWAS_FET_MAX_MAC: u32 = 100;
    /// Inclusive expected-min-cell ceiling of the sparse-correction Fisher
    /// route.
    pub const GWAS_FET_MAX_EMCC: f64 = 3.0;
    pub const GWAS_CONSISTENT_TEST_TYPE_MCC: u32 = 5;
    pub const GWAS_CONSISTENT_TEST_TYPE_MAC: u32 = 100;
    /// A row triggers the cross-ancestry consistent-test-type pass only when its
    /// called min cell count is at least this.
    pub const GWAS_CONSISTENT_TEST_TYPE_TRIGGER_MCC: u32 = 25;
    pub const GWAS_RESOURCE_PROFILE_INTERVAL: f64 = 10.0;
    pub const GWAS_WORKING_DIR: &str = "/tmp/empiroar/gwas";
    pub const GWAS_SAMPLE_ID_COLUMN: &str = "person_id";
}

#[derive(Debug, Clone)]
pub struct GwasConfig {
    pub genetic_data_path: String,
    pub phenotype_data_path: String,
    pub covariate_data_path: Option<String>,
    pub output_path: String,
    pub num_threads: usize,
    /// Unresolved phenotype selection; call [`PhenotypePlan::resolve`] once the
    /// phenotype repository schema is available.
    pub phenotype_plan: PhenotypePlan,
    pub block_size: usize,
    /// Phenotypes held at once during the genotype scan.
    pub phenotype_slicing: PhenotypeSlicing,
    /// Raw `--variant-list` argument. `None` when the flag is absent.
    ///
    /// Prepare resolves this once. It is not the materialized id vec: a file
    /// path, an inline list, and a regional interval all stay the source
    /// string the operator passed.
    pub variant_list: Option<String>,
    /// Provenance of every variant list this run resolved, one entry per
    /// analysis sample set. Empty when no list was supplied. Prepare fills
    /// it from the one load; a Rust-constructed config leaves it empty.
    pub variant_list_sources: Vec<empiroar_identity::variant_source::VariantListSourceProvenance>,
    pub loco_root_config: crate::loco_offset_repo::LocoRootConfig,
    pub firth_threshold: f64,
    pub firth_sparse_mac_threshold: u64,
    pub sample_set_config_file: Option<String>,
    /// Raw `--sample-set NAME=PATH` CLI values; parsed via the shared
    /// `parse_cli_sample_set_overrides` helper at the call sites that need
    /// typed configs. Storing the raw strings keeps the GWAS config a thin
    /// data container and avoids duplicating the typed shape with
    /// `MultiAncestrySampleSetConfig`.
    pub cli_sample_sets: Vec<String>,
    pub min_cell_count_threshold: u32,
    pub chromosomes: Vec<String>,
    pub regional_analyses: Vec<RegionalInterval>,
    pub covariate_list: Option<Vec<String>>,
    pub trait_type: Option<String>,
    pub write_mode: WriteMode,
    /// Operator/agent annotations. Parsed once at the CLI/Python boundary.
    pub annotations: empiroar_runtime::run_metadata::RunAnnotations,
    pub working_dir: String,
    pub consistent_test_type_across_sample_sets: bool,
    pub consistent_test_type_mcc_threshold: u32,
    pub consistent_test_type_mac_threshold: u32,
    pub consistent_test_type_p_threshold: f64,
    /// A row whose called min cell count is below this cannot trigger the
    /// cross-ancestry pass. Set apart from `min_cell_count_threshold`, but a
    /// row that route sends to Fisher cannot trigger either, so the bound in
    /// effect is the larger of the two.
    pub consistent_test_type_trigger_mcc: u32,
    pub fe_score_row_mode: FeScoreRowMode,
    /// `--binary-correction`. [`Self::runs_firth`] and [`Self::runs_spa`]
    /// combine it with `trait_type`; nothing else switches SPA or Firth.
    pub binary_correction: crate::binary_correction::BinaryCorrection,
    /// Run the covariate preflight phase (classify + skip unfittable
    /// covariate-only designs) before null-model precompute. Default false →
    /// preflight never runs and behavior is unchanged.
    pub covariate_preflight_auto_remediate: bool,
    /// Allow samples with a missing covariate row or a non-finite used covariate
    /// value to be dropped from the analysis cohort. Default false: error if any
    /// sample in the sample set is incomplete on the used covariates.
    pub allow_missing_covariates: bool,
    /// Record a requested `(sample set, phenotype, chromosome)` with missing
    /// LOCO offsets (no partition, or none of the set's samples in it) as a
    /// `loco_skip` and analyze the rest. Default false: any such gap fails
    /// the run before the slice is scored.
    pub allow_missing_loco_offsets: bool,
    pub spa_pthresh: f64,
    pub spa_z_threshold: f64,
    /// Fisher replaces a triggered SPA or Firth correction when the row's
    /// effective minor allele count, `min(ALT, REF)` on the emitted table, is
    /// at most this and its expected min cell is at most `fet_max_emcc`. `0`
    /// on either disables the route.
    pub fet_max_mac: u32,
    /// Inclusive expected-min-cell ceiling paired with `fet_max_mac`.
    pub fet_max_emcc: f64,
    pub min_effective_mac_filter: Option<u32>,
    pub max_effective_mac_filter: Option<u32>,
    pub resource_profile_enabled: bool,
    pub resource_profile_interval_seconds: f64,
    pub resource_profile_output_timeseries: Option<String>,
    pub sample_id_column: String,
    pub variant_qc_cli_policy: VariantQcCliPolicy,
    /// Operator override for the compaction worker pool. `None` selects the
    /// default `min(num_threads, DEFAULT_COMPACTION_WORKER_CAP)`; `Some(n)`
    /// bypasses the cap.
    pub num_compaction_workers: Option<usize>,
    /// If set, run streaming IVW meta-analysis across the configured sample
    /// sets and write meta Parquet to this directory (independent of
    /// `output_path`). `None` disables inline meta-analysis.
    pub meta_output_dir: Option<String>,
    /// Meta aggregator method id (e.g. `IVW_FE`, `IVW_RE_DL`); only consulted
    /// when `meta_output_dir` is set.
    pub meta_method: String,
    /// Minimum number of cohorts a variant must contribute to before a meta
    /// row is emitted.
    pub meta_min_cohorts: usize,
    /// Per-cohort minimum cell count for a row to enter the pool. `0` admits
    /// every row.
    pub meta_min_cohort_mcc: u32,
    /// Row gates for an otherwise poolable cohort. Production wiring always
    /// passes the configured policy; the sink builder default is off.
    pub meta_cohort_admission: crate::meta::CohortAdmission,
    /// Regression types that may enter the inline pool. Production wiring
    /// parses `--meta-regression-types`. The default excludes Fisher's exact.
    pub meta_regression_types: crate::meta::RegressionAllowlist,
    /// Require every cohort to contribute a usable beta/SE pair before a meta
    /// row is emitted.
    pub meta_require_all_cohorts: bool,
    /// Compaction worker pool size for the inline meta sink.
    pub meta_compaction_workers: usize,
    /// Additional per-sample dosage columns appended to the covariate design
    /// matrix, used by stepwise conditional analysis to condition on already
    /// selected lead variants. Empty for a standard GWAS run. Each entry's
    /// dosage vector must be aligned to the genotype dataset's sample order.
    pub conditioning_covariates: Vec<crate::conditional::ConditioningCovariate>,
    /// When true, `execute_gwas_analysis` skips the partitioned/staged output
    /// sink and instead captures association results in memory, returning them
    /// to the caller. Used by the stepwise conditional orchestrator to inspect
    /// per-round region results without a parquet round-trip.
    pub return_results_in_memory: bool,
    /// Columns this run writes. The default is the full catalog, which is what
    /// a run that never saw `--output-schema` writes.
    pub output_schema: crate::results_repo::GwasOutputSchema,
    /// Background block-decode prefetch queue depth. `0` is auto (depth 2).
    /// `1` is synchronous. `>= 2` is that channel capacity.
    pub prefetch_depth: usize,
    /// Dedicated decode-pool size used when `prefetch_depth` resolves above 1.
    /// `0` is 8, on top of `num_threads`. Depth 1 ignores it and stays one row
    /// group at a time. A pool size, not a count of in-flight GETs, and not
    /// recorded in run metadata.
    pub prefetch_read_concurrency: usize,
    /// Binary case-count gate. [`empiroar_core::phenotype::CaseCountGate::off`]
    /// is an unset run. An override of 0 disables the gate for that sample set.
    pub case_count_gate: empiroar_core::phenotype::CaseCountGate,
    /// Quantitative complete-sample floor. Omitted flag is 3. Also the LOCO
    /// coverage floor, so a pair that cannot fit is rejected up front.
    pub quantitative_sample_floor: empiroar_core::phenotype::QuantitativeSampleFloor,
    /// Carrier count (hets + alternate homozygotes, not MAC) at or above which
    /// a binary phenotype-major task is one variant. One phenotype counts its
    /// cohort; two or more share the block mask. Default 1000.
    pub common_carrier_threshold: u64,
}

/// How many phenotypes each genotype pass scores.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum PhenotypeSlicing {
    /// One pass over every resolved phenotype.
    #[default]
    OnePass,
    /// `--phenotype-batch-size`: rescan the genotypes once per slice of this
    /// many phenotypes, so only that slice's payloads and null models stay
    /// live.
    Width(std::num::NonZeroUsize),
    /// `--memory-budget`: the widest slice the budget fits. A budget the run
    /// cannot meet at one phenotype per slice is refused before any
    /// partition or run-metadata sidecar is written.
    Budget(crate::slice_cost_model::MemoryBudget),
}

impl PhenotypeSlicing {
    /// An explicit width, or one pass for `None`.
    pub fn width(width: Option<std::num::NonZeroUsize>) -> Self {
        width.map_or(Self::OnePass, Self::Width)
    }

    /// The width `--phenotype-batch-size` asked for.
    pub(crate) fn explicit_width(self) -> Option<std::num::NonZeroUsize> {
        match self {
            Self::Width(width) => Some(width),
            Self::OnePass | Self::Budget(_) => None,
        }
    }
}

/// Default upper bound on the compaction worker pool when no operator
/// override is supplied. Sized to fit comfortably under typical GCS
/// per-bucket QPS limits and to avoid `Arc<Mutex<Receiver>>` worker-fan-out
/// contention; operators on large boxes can pass `--num-compaction-workers`
/// to exceed this cap.
pub const DEFAULT_COMPACTION_WORKER_CAP: usize = 16;

/// Resolve the effective compaction worker count from CLI inputs.
///
/// Pure function so callers (CLI plumbing, tests) get the same answer.
pub fn resolve_compaction_workers(num_threads: usize, override_workers: Option<usize>) -> usize {
    match override_workers {
        Some(n) => n.max(1),
        None => num_threads.clamp(1, DEFAULT_COMPACTION_WORKER_CAP),
    }
}
impl GwasConfig {
    /// Replace the quantitative complete-sample floor. Functional so a
    /// constructed config and the CLI share one assignment. The floor is also
    /// the LOCO coverage floor.
    pub fn with_quantitative_sample_floor(
        mut self,
        floor: empiroar_core::phenotype::QuantitativeSampleFloor,
    ) -> Self {
        self.quantitative_sample_floor = floor;
        self
    }

    /// Firth null precompute and the per-variant Firth gate run. Never on a
    /// quantitative trait.
    pub fn runs_firth(&self) -> bool {
        self.applies_binary_correction() && self.binary_correction.runs_firth()
    }

    /// SPA runs on binary score rows. Never on a quantitative trait.
    pub fn runs_spa(&self) -> bool {
        self.applies_binary_correction() && self.binary_correction.runs_spa()
    }

    /// Refuse a selected correction that cannot run: a Firth threshold
    /// outside `(0, 1]`, or SPA on an intercept-only design. Every execution
    /// path checks this, not only the CLI and Python boundary.
    pub fn validate_binary_correction(
        &self,
    ) -> Result<(), crate::binary_correction::BinaryCorrectionError> {
        crate::binary_correction::CorrectionInvocation {
            correction: self.binary_correction,
            trait_type: self.trait_type.as_deref(),
            firth_threshold: self.firth_threshold,
            spa_pthresh: self.spa_pthresh,
            has_covariates: self.covariate_data_path.is_some()
                || !self.conditioning_covariates.is_empty(),
        }
        .validate()
    }

    /// The base of a stepwise-conditional run. Each round replaces
    /// `conditioning_covariates` with the leads it selects, so a base that
    /// already carries some would lose them; the correction is checked
    /// against the covariates round 0 will actually have.
    pub(crate) fn validate_stepwise_base(&self, command: &str) -> Result<(), Box<dyn Error>> {
        self.validate_trait_type()?;
        self.validate_block_size()?;
        if matches!(self.phenotype_slicing, PhenotypeSlicing::Budget(_)) {
            return Err(format!(
                "--memory-budget is not supported by {command} yet: it scores one phenotype \
                 per region round. Omit --memory-budget."
            )
            .into());
        }
        if !self.conditioning_covariates.is_empty() {
            return Err(format!(
                "{command} conditions each round on the leads it selects; \
                 a base config with conditioning covariates would drop them"
            )
            .into());
        }
        self.validate_binary_correction()?;
        Ok(())
    }

    /// Refuse a config no run can start from: an unknown trait type, a
    /// block size of 0, or a binary correction that cannot run. Both run
    /// entry points check it before any input is opened.
    pub(crate) fn validate_run(&self) -> Result<(), Box<dyn Error>> {
        self.validate_trait_type()?;
        self.validate_block_size()?;
        self.validate_binary_correction()?;
        Ok(())
    }

    fn validate_block_size(&self) -> Result<(), Box<dyn Error>> {
        if self.block_size == 0 {
            return Err(
                "--block-size must be at least 1: a block holds at least one variant".into(),
            );
        }
        Ok(())
    }

    fn validate_trait_type(&self) -> Result<(), Box<dyn Error>> {
        if let Some(trait_type) = self.trait_type.as_deref() {
            trait_type.parse::<PhenotypeType>()?;
        }
        Ok(())
    }

    fn applies_binary_correction(&self) -> bool {
        !crate::binary_correction::is_quantitative(self.trait_type.as_deref())
    }
}

pub use empiroar_variant_ops::VariantQcCliPolicy;

/// Sidecar token for the standard error a Firth row stored.
///
/// `lrt` is the LRT width: `|beta| / sqrt(chi_square)` when chi-square is
/// above `1e-8` and that width is a positive finite f32. At or below that
/// floor the stored value is the curvature SE when that SE is positive and
/// finite. `wald` is the curvature SE when it is positive and finite. A new
/// GWAS sidecar writes `lrt`. This parser still accepts `wald` so an existing
/// sidecar opens. An absent field is not a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirthSe {
    Wald,
    Lrt,
}

impl FirthSe {
    pub const DEFAULT: Self = Self::Lrt;

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wald => "wald",
            Self::Lrt => "lrt",
        }
    }

    /// Parse a sidecar token. Exact match on [`Self::as_str`]: `"wald"` and
    /// `"lrt"`. `LRT`, `Wald`, and any other token are rejected. An absent
    /// field is not a token.
    pub fn from_str(value: &str) -> Result<Self, String> {
        match value {
            "wald" => Ok(Self::Wald),
            "lrt" => Ok(Self::Lrt),
            other => Err(format!(
                "unrecognized firth_se {other:?}; expected \"wald\" or \"lrt\""
            )),
        }
    }
}

impl Default for FirthSe {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl TryFrom<&str> for FirthSe {
    type Error = String;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Self::from_str(value)
    }
}

/// Resolve the row-level min effective MAC bound.
///
/// `None` input applies [`defaults::GWAS_MIN_EFFECTIVE_MAC_FILTER`]; `Some(0)` disables
/// the lower bound.
pub fn resolve_min_effective_mac_filter(explicit: Option<u32>) -> (Option<u32>, bool) {
    match explicit {
        None => (Some(defaults::GWAS_MIN_EFFECTIVE_MAC_FILTER), false),
        Some(0) => (None, true),
        Some(value) => (Some(value), true),
    }
}
