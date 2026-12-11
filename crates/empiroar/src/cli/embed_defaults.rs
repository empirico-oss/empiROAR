//! Canonical defaults for CLI flags and embed-time `*Args` construction.
//! `args.rs` references these from `#[arg(default_value_t = …)]` / `default_value = …`
//! so clap and `*Args::with_*` builders stay aligned.

// --- GWAS ---
pub const GWAS_BLOCK_SIZE: usize = 20_000;
pub const GWAS_FIRTH_THRESHOLD: f64 = 0.05;
pub const GWAS_FIRTH_SPARSE_MAC_THRESHOLD: u64 = 50;
/// The called-cell Fisher route is opt-in.
pub const GWAS_MIN_CELL_COUNT: u32 = 0;
/// Omitted `--min-qt-samples`. Matches intercept-only PLINK linear regression
/// (more samples than the intercept and the genotype).
pub const MIN_QT_SAMPLES: u32 = 3;
pub const GWAS_MIN_EFFECTIVE_MAC_FILTER: u32 = 1;
/// Inclusive effective minor allele count ceiling of the sparse-correction
/// Fisher route. The count is `min(ALT, REF)` on the emitted contingency table,
/// the same count as `--min-effective-mac-filter`.
pub const GWAS_FET_MAX_MAC: u32 = 100;
/// Inclusive expected-min-cell ceiling of the sparse-correction Fisher route.
pub const GWAS_FET_MAX_EMCC: f64 = 3.0;
pub const GWAS_CONSISTENT_TEST_TYPE_MCC: u32 = 5;
pub const GWAS_CONSISTENT_TEST_TYPE_MAC: u32 = 100;
/// A row triggers the cross-ancestry consistent-test-type pass only when its
/// called min cell count is at least this.
pub const GWAS_CONSISTENT_TEST_TYPE_TRIGGER_MCC: u32 = 25;
pub const GWAS_RESOURCE_PROFILE_INTERVAL: f64 = 10.0;
pub const GWAS_WORKING_DIR: &str = "/tmp/empiroar/gwas";
pub const GWAS_SAMPLE_ID_COLUMN: &str = "person_id";
/// Clap default for `--regression-types` and `--meta-regression-types`.
///
/// Spelled here because codegen resolves a `default_value` expression only
/// against the consts in this file. `RegressionAllowlist::DEFAULT` is the
/// value the sink applies; `regression_type_clap_defaults_parse_as_the_allowlist_default`
/// pins this string to that list. Declaration order, not alphabetical.
pub const META_REGRESSION_TYPES: &str =
    "LogisticRegression,FirthRegression,ScoreTest,SPA,LinearRegression";

// --- convert ---
pub const CONVERT_ROWS_PER_BATCH: usize = 1000;
pub const CONVERT_BATCHES_PER_FILE: usize = 10;
pub const CONVERT_DESCRIPTION: &str = "Converted from PLINK files";
pub const CONVERT_WORKING_DIR: &str = "/tmp/empiroar/convert";

// VCF ingest. Spelled out here rather than referencing `empiroar_vcf`'s constants
// because codegen resolves a `default_value_t` expression only against the consts
// in this file; `vcf_defaults_match_the_vcf_crate` in `args.rs` pins them equal.
pub const CONVERT_VCF_READ_BLOCK_SIZE: usize = 4_194_304;

// BGEN ingest and export. Spelled out here for the same reason as the VCF
// constants above: codegen resolves a `default_value_t` expression only against
// the consts in this file.
pub const CONVERT_BGEN_READ_BLOCK_SIZE: usize = 4_194_304;
pub const CONVERT_BGEN_BITS: u8 = 8;
pub const CONVERT_PGEN_READ_BLOCK_SIZE: usize = 4_194_304;

// --- burden ---
pub const BURDEN_BLOCK_SIZE: usize = 5000;

// --- experimental multicombo ---
pub const MULTICOMBO_BLOCK_SIZE: usize = 5000;

// --- WGR ---
pub const WGR_BLOCK_SIZE: usize = 1000;
pub const WGR_SAMPLE_SET_ID: &str = "all_samples";
pub const WGR_RESOURCE_PROFILE_INTERVAL: f64 = 10.0;
pub const WGR_SAMPLE_ID_COLUMN: &str = "person_id";

// --- PCA (empiroar-genetic-utils) ---
pub const PCA_BLOCK_SIZE: usize = 10_000;
pub const PCA_SAMPLE_SET_ID: &str = "all_samples";
pub const PCA_K: usize = 10;
pub const PCA_OVERSAMPLING: usize = 20;
// Engine-aware power-iteration defaults are resolved at run time in
// `empiroar-genetic-utils` (`DENSE_POWER_ITERATIONS` / `STREAMING_POWER_ITERATIONS`);
// `--power-iterations` is left unset (`None`) so the engine picks the default.
// The dense count is generous (iterations are nearly free once the Gram is
// built); the streaming count is low (each iteration re-streams every block).
pub const PCA_POWER_ITERATIONS: usize = 10;
pub const PCA_STREAMING_POWER_ITERATIONS: usize = 3;

// --- GRM (empiroar-genetic-utils) ---
// Defaults mirror `GrmConfig::with_required_paths` (SAIGE-style sparse GRM).
pub const GRM_BLOCK_SIZE: usize = 10_000;
pub const GRM_SAMPLE_SET_ID: &str = "all_samples";
pub const GRM_RELATEDNESS_CUTOFF: f64 = 0.05;
pub const GRM_MIN_MAF: f64 = 0.01;
pub const GRM_MAX_MISSING_RATE: f64 = 0.15;
pub const GRM_NUM_SCREEN_MARKERS: usize = 2000;
pub const GRM_SCREEN_SEED: u64 = 1;
pub const GRM_BAND_SIZE: usize = 2048;
pub const GRM_BAND_ROWS: usize = 8192;
pub const GRM_COMPUTE_MODE: &str = "screen-refine";
pub const GRM_OUTPUT_FORMATS: &str = "parquet";

// --- KING (empiroar-genetic-utils) ---
pub const KING_BLOCK_SIZE: usize = 10_000;
pub const KING_SAMPLE_SET_ID: &str = "all_samples";

// --- pheno-assoc ---
/// Threshold each bare `--correlation-gate-*` flag means, shared with the pyo3
/// layer so the CLI and Python cannot disagree about what a bare flag is.
///
/// Every term is **off** unless asked for; these are only what asking without a
/// value gets you.
///
/// # Why the same number for all three
///
/// The three statistics are on the same scale (a two-sided p) and the gate's OR
/// semantics mean the loosest available term governs, so a shared bare value keeps
/// "add another term" from silently changing how strict the terms already in play
/// are. Nothing prevents different values; they are simply not what a bare flag
/// should imply.
///
/// # Why 0.10, and why it is not a safe default at every scale
///
/// It is the threshold the retained A/B arms were measured at, so the loss figures
/// quoted in the user guide describe exactly this value. Measured **lossless on two
/// disjoint response slices of a 10,240-pair grid**.
///
/// It is **not** lossless at production width. On the full 8,234-predictor axis
/// (82,330 pairs, same responses) it discards 7 findings, and the zero-loss
/// threshold moves to `> 0.2315`. The gate is unchanged; the population is not — a
/// wider predictor axis surfaces proportionally more real associations (findings
/// among gateable pairs 41.8% -> 45.7%), so there is less null mass to decline.
/// **A lossless threshold is a property of the grid, not of the method.** The user
/// guide recommends 0.20-0.25 for a production-width run.
///
/// This stays 0.10 because the bare flag should mean "the value the documented
/// measurements describe", and raising it would silently change what every existing
/// `--correlation-gate-adjusted-p` invocation means. Anyone gating a large grid
/// should pass a threshold explicitly after sweeping their own ungated run — every
/// statistic needed for that sweep is already an output column.
///
/// Do not move it without re-running the A/B: the relationship between threshold and
/// loss is not monotone in the direction intuition suggests. For the Fisher term
/// measured alone, *tightening* to 0.01 lost more findings (30.4%) than 0.10 did
/// (6.1%), because the pairs at risk are the ones whose marginal table looks null;
/// and for the adjusted term, tightening from 0.10 to 0.06 cost 5 findings while
/// running 21 s *slower*.
pub const PHENO_ASSOC_CORRELATION_GATE_ADJUSTED_P: f64 = 0.1;
/// The same value as clap needs it — `default_missing_value` takes a string.
/// Pinned equal to its `f64` form by
/// `the_two_spellings_of_each_recommended_gate_threshold_agree`.
pub const PHENO_ASSOC_CORRELATION_GATE_ADJUSTED_P_STR: &str = "0.1";

/// Threshold the bare `--correlation-gate-unadjusted-p` flag means. See
/// [`PHENO_ASSOC_CORRELATION_GATE_ADJUSTED_P`] for why the three share a value.
pub const PHENO_ASSOC_CORRELATION_GATE_UNADJUSTED_P: f64 = 0.1;
/// String form, pinned equal to the `f64` by the same alignment test.
pub const PHENO_ASSOC_CORRELATION_GATE_UNADJUSTED_P_STR: &str = "0.1";

/// Threshold the bare `--correlation-gate-fisher-p` flag means. See
/// [`PHENO_ASSOC_CORRELATION_GATE_ADJUSTED_P`] for why the three share a value.
///
/// This term **alone** is the lossy configuration the correlation gate replaced:
/// measured at this threshold on a large biobank-scale binary-trait matrix, 6.1% of `p < 0.05` findings
/// discarded, because it reads the marginal 2x2 while the fit it gates is
/// covariate-adjusted. Combine it with a correlation term rather than running it by
/// itself.
pub const PHENO_ASSOC_CORRELATION_GATE_FISHER_P: f64 = 0.1;
/// String form, pinned equal to the `f64` by the same alignment test.
pub const PHENO_ASSOC_CORRELATION_GATE_FISHER_P_STR: &str = "0.1";
