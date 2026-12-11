//! Clap-derived CLI: root options, subcommands, and per-command argument structs.

use std::path::PathBuf;

use crate::cli::validate;
use clap::{Args, Parser, Subcommand};

#[cfg(test)]
mod validate_tests {
    use crate::cli::validate;

    #[test]
    fn closed_unit_accepts_endpoints_and_rejects_out_of_range_values() {
        assert_eq!(validate::parse_closed_unit("0"), Ok(0.0));
        assert_eq!(validate::parse_closed_unit("1"), Ok(1.0));
        assert!(validate::parse_closed_unit("-0.1").is_err());
        assert!(validate::parse_closed_unit("1.1").is_err());
    }

    #[test]
    fn positive_window_parsers_reject_values_that_would_fail_after_parsing() {
        assert!(validate::parse_positive_u32("0").is_err());
        assert!(validate::parse_window_variants("1").is_err());
        assert_eq!(validate::parse_positive_u32("1"), Ok(1));
        assert_eq!(validate::parse_window_variants("2"), Ok(2));
    }
}

/// Shared MAC/MAF/missingness flags.
///
/// Flattened into convert, variant-filter, ld, ld-prune, gwas, and wgr.
/// `--min-hwe` stays on convert and variant-filter: those are the only
/// commands that compute it. GRM keeps its own `--min-maf` and
/// `--max-missing` because those flags carry defaults and are required
/// `f64`s, not optional thresholds.
///
/// The cohort each command evaluates is named in the field docs: convert
/// uses `--filter-samples`, GWAS and WGR use each sample set, and LD uses
/// the LD sample subset.
#[derive(Args, Debug, Clone, Default, PartialEq)]
pub struct VariantQcThresholdArgs {
    /// Minimum minor allele count, inclusive. A variant at this count is kept.
    ///
    /// Convert computes this over `--filter-samples`, or over the whole
    /// input when that flag is omitted. GWAS and WGR compute it inside each
    /// sample set. LD and ld-prune compute it over the LD sample subset.
    /// Convert honours this flag for `--from plink` and `--to plink`.
    #[arg(long = "min-mac")]
    pub min_mac: Option<u32>,
    /// Maximum minor allele count, inclusive. Same cohort as `--min-mac`.
    /// Convert honours this flag for `--from plink` and `--to plink`.
    #[arg(long = "max-mac")]
    pub max_mac: Option<u32>,
    /// Minimum minor allele frequency, inclusive, in [0.0, 0.5]. Same cohort as `--min-mac`.
    /// Convert honours this flag for `--from plink` and `--to plink`.
    #[arg(long = "min-maf")]
    pub min_maf: Option<f64>,
    /// Maximum minor allele frequency, inclusive, in [0.0, 0.5]. Same cohort as `--min-mac`.
    /// Convert honours this flag for `--from plink` and `--to plink`.
    #[arg(long = "max-maf")]
    pub max_maf: Option<f64>,
    /// Maximum missing-genotype fraction, inclusive, in [0.0, 1.0]. Same cohort as `--min-mac`.
    ///
    /// When no sample in that cohort is called, this is the only bound that applies.
    /// Convert honours this flag for `--from plink` and `--to plink`.
    #[arg(long = "max-missing")]
    pub max_missing: Option<f64>,
}

impl VariantQcThresholdArgs {
    /// The shared threshold value. Validation of the numeric ranges stays
    /// with `VariantQcThresholds::validate`, which the command builders call.
    pub fn thresholds(&self) -> empiroar_identity::variant_qc_thresholds::VariantQcThresholds {
        empiroar_identity::variant_qc_thresholds::VariantQcThresholds {
            min_mac: self.min_mac,
            max_mac: self.max_mac,
            min_maf: self.min_maf,
            max_maf: self.max_maf,
            max_missingness: self.max_missing,
        }
    }
}

/// Per-sample-set overrides of the shared variant-QC flags.
///
/// Flattened into gwas and wgr. Each value is `SAMPLE_SET=VALUE`. The last
/// duplicate for a sample set wins. `--variant-list-override` replaces the
/// command's `--variant-list` for that sample set.
#[derive(Args, Debug, Clone, Default, PartialEq)]
pub struct SampleSetQcOverrideArgs {
    /// Override `--min-mac` for one sample set. Repeatable.
    #[arg(long = "min-mac-override", value_name = "SAMPLE_SET=VALUE", action = clap::ArgAction::Append)]
    pub min_mac_override: Vec<String>,
    /// Override `--max-mac` for one sample set. Repeatable.
    #[arg(long = "max-mac-override", value_name = "SAMPLE_SET=VALUE", action = clap::ArgAction::Append)]
    pub max_mac_override: Vec<String>,
    /// Override `--min-maf` for one sample set. Repeatable.
    #[arg(long = "min-maf-override", value_name = "SAMPLE_SET=VALUE", action = clap::ArgAction::Append)]
    pub min_maf_override: Vec<String>,
    /// Override `--max-maf` for one sample set. Repeatable.
    #[arg(long = "max-maf-override", value_name = "SAMPLE_SET=VALUE", action = clap::ArgAction::Append)]
    pub max_maf_override: Vec<String>,
    /// Override `--max-missing` for one sample set. Repeatable.
    #[arg(long = "max-missing-override", value_name = "SAMPLE_SET=VALUE", action = clap::ArgAction::Append)]
    pub max_missing_override: Vec<String>,
    /// Replace `--variant-list` for one sample set. Repeatable.
    /// Format: SAMPLE_SET=FILE_OR_IDS. Accepts a file, inline ids, an
    /// `ld-prune` output directory, or one `sample_set_id=` partition of it.
    #[arg(long = "variant-list-override", value_name = "SAMPLE_SET=FILE_OR_IDS", action = clap::ArgAction::Append)]
    pub variant_list_override: Vec<String>,
}

#[cfg(any(
    feature = "gwas",
    feature = "convert",
    feature = "wgr",
    feature = "pca",
    feature = "burden",
    feature = "pheno-analysis",
    feature = "multicombo"
))]
use super::embed_defaults;
#[cfg(feature = "convert")]
// Reached through the facade's re-export rather than a direct dependency: only
// `empiroar-convert` links `empiroar-vcf`, and the generated config code names
// these types by the same path (`empiroar::vcf::…`).
use crate::bgen::SymbolicAllelePolicy;
use crate::vcf::{
    HalfCallPolicy, MultiallelicPolicy, PloidyPolicy, RemoteAccess, SidecarPolicy,
    SymbolicAltPolicy, UnknownContigPolicy,
};
#[cfg(feature = "convert")]
pub use empiroar_core::hard_call_rule::HardCallRuleName;
#[cfg(feature = "convert")]
use empiroar_core::{BimRefAllele, ReferenceUnalignedVariants};
#[cfg(any(feature = "convert", feature = "variant-filter", feature = "sample"))]
use empiroar_genotype_io::genotype_parquet_write::GenotypeColumnCompression;
#[cfg(feature = "ld")]
use empiroar_ld::ld_prune::{DenseFastPath, PackMode, PruneMode, R2BoundSkip};
#[cfg(any(
    feature = "gwas",
    feature = "convert",
    feature = "wgr",
    feature = "variant-filter",
    feature = "variant-qc",
    feature = "sample-qc",
    feature = "sample",
    feature = "pca",
    feature = "burden",
    feature = "pheno-analysis",
    feature = "multicombo"
))]
use empiroar_storage::WriteMode;

/// Run identity and operator annotations, flattened into every tool's args.
///
/// The run id names `{output}/logs/{command}_run__{run_id}.log` and, where the
/// tool writes one, the run record `{output}/metadata/{prefix}__{run_id}.jsonl`.
#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct RunAnnotationArgs {
    /// Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no
    /// leading `-` or `.`). Names the run log and, where the tool writes one,
    /// the run record. Default is a UUID v4. Where the tool writes a run
    /// record, a repeated id under `--write-mode error-if-exists` fails before
    /// any work.
    #[arg(long = "run-id", hide = true)]
    pub run_id: Option<String>,
    /// Operator description, stored on the run record where the tool writes
    /// one. A tool that writes a dataset catalog also stores it there.
    #[arg(short, long = "description")]
    pub description: Option<String>,
    /// Comma-separated free-form tags, stored on the run record where the
    /// tool writes one.
    #[arg(long = "tags")]
    pub tags: Option<String>,
}

impl TryFrom<&RunAnnotationArgs> for empiroar_runtime::run_metadata::RunAnnotations {
    type Error = empiroar_runtime::run_metadata::RunIdError;

    fn try_from(args: &RunAnnotationArgs) -> Result<Self, Self::Error> {
        Self::from_cli(
            args.run_id.as_deref(),
            args.description.as_deref(),
            args.tags.as_deref(),
        )
    }
}

/// Every tool's args expose their [`RunAnnotationArgs`], so the shared drive
/// binds one run id per dispatch without knowing the tool.
pub trait RunAnnotated {
    fn annotations_mut(&mut self) -> &mut RunAnnotationArgs;
}

macro_rules! run_annotated_by_field {
    ($($(#[$gate:meta])* $args:ty),* $(,)?) => {
        $(
            $(#[$gate])*
            impl RunAnnotated for $args {
                fn annotations_mut(&mut self) -> &mut RunAnnotationArgs {
                    &mut self.annotations
                }
            }
        )*
    };
}

run_annotated_by_field!(
    #[cfg(feature = "pheno-analysis")]
    PhenoAssocArgs,
    #[cfg(feature = "causal-inference")]
    MrArgs,
    #[cfg(feature = "gwas-filter")]
    GwasFilterArgs,
    #[cfg(feature = "hail-filter")]
    HailFilterArgs,
    #[cfg(feature = "finemap")]
    FinemapSusiexArgs,
    #[cfg(feature = "multicombo")]
    MulticomboArgs,
    #[cfg(feature = "gwas")]
    GwasArgs,
    #[cfg(feature = "gwas")]
    MetaArgs,
    #[cfg(feature = "convert")]
    ConvertArgs,
    #[cfg(feature = "wgr")]
    WgrArgs,
    #[cfg(feature = "pca")]
    PcaArgs,
    #[cfg(feature = "pca")]
    ProjectArgs,
    #[cfg(feature = "pca")]
    GrmArgs,
    #[cfg(feature = "pca")]
    GrmGatherArgs,
    #[cfg(feature = "pca")]
    KingArgs,
    #[cfg(feature = "variant-qc")]
    VariantQcArgs,
    #[cfg(feature = "sample-qc")]
    SampleQcArgs,
    #[cfg(feature = "variant-filter")]
    VariantFilterArgs,
    #[cfg(feature = "sample")]
    SampleArgs,
    #[cfg(feature = "ld")]
    LdPruneArgs,
    #[cfg(feature = "ld")]
    LdClumpArgs,
    #[cfg(feature = "ld")]
    LdArgs,
    #[cfg(feature = "burden")]
    BurdenArgs,
);

#[cfg(feature = "gwas")]
impl RunAnnotated for GwasConditionalArgs {
    fn annotations_mut(&mut self) -> &mut RunAnnotationArgs {
        self.gwas.annotations_mut()
    }
}

#[cfg(feature = "gwas")]
impl RunAnnotated for GwasConditionalLociArgs {
    fn annotations_mut(&mut self) -> &mut RunAnnotationArgs {
        self.gwas.annotations_mut()
    }
}

impl RunAnnotationArgs {
    /// The id the run log and run record share: the caller's override, or a
    /// generated id when it is unset or blank. The canonical id is written
    /// back so every later reader of the args sees the same one. On `Err` the
    /// raw string stays on the args and no path may be joined with it.
    pub fn assign_run_id(&mut self) -> Result<String, empiroar_runtime::run_metadata::RunIdError> {
        let id = empiroar_runtime::run_metadata::RunId::from_optional(self.run_id.as_deref())?
            .to_string();
        self.run_id = Some(id.clone());
        Ok(id)
    }

    /// The dataset-catalog description: the operator's trimmed
    /// `--description`, or the tool's own default when it is unset or blank —
    /// the same rule the run record applies to the description.
    #[cfg(any(feature = "convert", feature = "variant-filter", feature = "sample"))]
    pub(crate) fn catalog_description(&self, default: &str) -> String {
        self.description
            .as_deref()
            .map(str::trim)
            .filter(|description| !description.is_empty())
            .unwrap_or(default)
            .to_string()
    }
}

/// A probability in `(0, 1)`, for clap.
///
/// Delegates to [`empiroar_core`]'s probability validators, the single home for the
/// open-versus-inclusive-upper rule. The rule lives in one leaf crate shared with
/// `pyo3-empiroar`'s config constructors; see that module's docs for why
/// it lives there rather than in whichever analysis owns the knob.
#[cfg(feature = "causal-inference")]
fn parse_probability_open_0_1(raw: &str) -> Result<f64, String> {
    empiroar_core::parse_probability_exclusive("value", raw)
}

/// A probability in `(0, 1]` — as [`parse_probability_open_0_1`] but accepting
/// exactly `1.0`.
///
/// A sibling rather than a relaxation of that parser, for the reason
/// [`empiroar_core`]'s probability validators sets out: a p-value *floor* of 1.0 would clamp
/// every p-value to significance, while a gate *threshold* of 1.0 declines only an
/// exactly-null statistic, which is how a candidate threshold's loss gets measured
/// before it is switched on.
#[cfg(any(
    feature = "causal-inference",
    feature = "gwas-filter",
    feature = "hail-filter"
))]
fn parse_probability_open_0_1_inclusive_upper(raw: &str) -> Result<f64, String> {
    empiroar_core::parse_probability_inclusive_upper("value", raw)
}

/// A clap parser over `all`'s `Display` spellings, parsed back through `FromStr`,
/// so `--help` and shell completion list the accepted values.
#[cfg(feature = "multicombo")]
fn listed_values<T>(all: &[T]) -> impl clap::builder::TypedValueParser<Value = T>
where
    T: std::fmt::Display + std::str::FromStr<Err = String> + Clone + Send + Sync + 'static,
{
    use clap::builder::{PossibleValue, PossibleValuesParser, TypedValueParser};
    PossibleValuesParser::new(
        all.iter()
            .map(|value| PossibleValue::new(value.to_string())),
    )
    .try_map(|raw| raw.parse::<T>())
}

/// empiROAR — genome-wide association and related pipelines.
#[derive(Parser, Debug, PartialEq)]
#[command(
    name = "empiroar",
    version = empiroar_runtime::package_version(),
    about = "empiROAR: a high-performance genetic analysis toolkit",
    arg_required_else_help = false,
    disable_help_subcommand = true
)]
pub struct Cli {
    /// Number of Rayon worker threads (global; may appear before or after the subcommand)
    #[arg(short, long, global = true)]
    pub threads: Option<usize>,

    /// Explicitly select the process settings file (YAML, version 1); no file is
    /// discovered implicitly (global; may appear before or after the subcommand)
    #[arg(long, global = true, value_name = "FILE")]
    pub settings: Option<PathBuf>,

    /// Print the effective process settings (every value and its source) and exit
    /// without initializing logging, thread pools, storage, or BLAS
    #[arg(long, global = true)]
    pub show_effective_settings: bool,

    /// Also append every formatted log line to this local file. The explicit
    /// tier of `logging.file`: takes precedence over `EMPIROAR_LOG_FILE`.
    /// A remote URI is refused by name; a file that cannot be opened fails the
    /// logging init by name. Conflicts with `--no-log`.
    #[arg(long, global = true, conflicts_with = "no_log", value_name = "PATH")]
    pub log: Option<String>,

    /// Write no per-run log under `logs/`. The run id is still assigned for
    /// the metadata sidecar. Conflicts with `--log`.
    #[arg(long, global = true, conflicts_with = "log")]
    pub no_log: bool,

    /// Select the quiet logging profile (`warn` when no level input is set,
    /// `--quiet`'s fallback tier) for this process.
    #[arg(long, global = true)]
    pub quiet: bool,

    #[command(subcommand)]
    pub command: Option<Commands>,
}

impl Cli {
    /// Global log flags stored on this parse, for argv round-trips.
    pub fn log_flags(&self) -> crate::cli::argv::GlobalLogFlags<'_> {
        crate::cli::argv::GlobalLogFlags {
            log: self.log.as_deref(),
            no_log: self.no_log,
            quiet: self.quiet,
        }
    }
}

#[cfg(test)]
mod log_flag_tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn log_flags_parse_before_or_after_the_subcommand() {
        let before =
            Cli::try_parse_from(["empiroar", "--log", "/tmp/run.log", "--quiet", "help"]).unwrap();
        assert_eq!(before.log.as_deref(), Some("/tmp/run.log"));
        assert!(before.quiet);
        assert!(!before.no_log);
        assert!(matches!(before.command, Some(Commands::Help)));

        let after = Cli::try_parse_from(["empiroar", "help", "--no-log", "--quiet"]).unwrap();
        assert!(after.log.is_none());
        assert!(after.no_log);
        assert!(after.quiet);
    }

    #[test]
    fn log_conflicts_with_no_log() {
        let error = Cli::try_parse_from(["empiroar", "--log", "/tmp/run.log", "--no-log", "help"])
            .unwrap_err();
        assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn log_flags_round_trip_through_argv_tokens() {
        let parsed = Cli::try_parse_from([
            "empiroar",
            "--threads",
            "2",
            "--log",
            "/tmp/run.log",
            "--quiet",
            "help",
        ])
        .unwrap();
        let rendered = parsed
            .command
            .as_ref()
            .unwrap()
            .to_argv_tokens(parsed.threads, parsed.log_flags())
            .unwrap();
        let mut reparsed_argv = vec!["empiroar".to_string()];
        reparsed_argv.extend(rendered);
        let reparsed = Cli::try_parse_from(&reparsed_argv).unwrap();
        assert_eq!(reparsed, parsed);

        let no_log = Cli::try_parse_from(["empiroar", "--no-log", "help"]).unwrap();
        let rendered = no_log
            .command
            .as_ref()
            .unwrap()
            .to_argv_tokens(no_log.threads, no_log.log_flags())
            .unwrap();
        assert!(rendered.windows(2).any(|pair| pair == ["--no-log", "help"]));
        assert!(!rendered.iter().any(|token| token == "--log"));
    }
}

#[derive(Subcommand, Debug, PartialEq)]
pub enum Commands {
    /// Run GWAS analysis
    #[cfg(feature = "gwas")]
    Gwas(GwasArgs),
    /// Run stepwise conditional GWAS analysis within a region
    #[cfg(feature = "gwas")]
    #[command(name = "gwas-conditional")]
    GwasConditional(GwasConditionalArgs),
    /// Discover genome-wide loci from an existing GWAS output, then run stepwise
    /// conditional analysis within each locus
    #[cfg(feature = "gwas")]
    #[command(name = "gwas-conditional-loci")]
    GwasConditionalLoci(GwasConditionalLociArgs),
    /// Run IVW meta-analysis on existing GWAS Parquet output
    #[cfg(feature = "gwas")]
    Meta(MetaArgs),
    /// Ingest PLINK, VCF/BCF, BGEN, PGEN, trees, or Roar, or export with `--to`
    /// to PLINK, VCF, BGEN, PGEN, or TSV. `--from trees` needs the `trees` feature.
    #[cfg(feature = "convert")]
    Convert(ConvertArgs),
    /// Run WGR analysis (LOCO offset generation)
    #[cfg(feature = "wgr")]
    Wgr(WgrArgs),
    /// Run principal component analysis (Hail hwe_normalized_pca-equivalent)
    #[cfg(feature = "pca")]
    Pca(PcaArgs),
    /// Project genotypes onto a reference PCA's loadings (Hail pc_project-equivalent)
    #[cfg(feature = "pca")]
    #[command(name = "pca-project")]
    Project(ProjectArgs),
    /// Build a standardized genetic relationship matrix (GCTA `--make-grm-alg 0`
    /// / SAIGE): a scalable sparse GRM (screen + refine) or a full dense matrix,
    /// emitted as native parquet and/or SAIGE / GCTA compatibility formats.
    #[cfg(feature = "pca")]
    Grm(GrmArgs),
    /// Gather a scattered screen-refine GRM (grm_part=* parquet) into a single
    /// sorted GCTA sparse (`.grm.sp`) / SAIGE (`.mtx`) file for fastGWA/GCTA.
    #[cfg(feature = "pca")]
    #[command(name = "grm-gather")]
    GrmGather(GrmGatherArgs),
    /// KING-robust pairwise kinship (Manichaikul et al. 2010), written as
    /// sample_set_id-partitioned parquet (table / matrix / cutoff).
    #[cfg(feature = "pca")]
    King(KingArgs),
    /// Run variant quality control analysis
    #[cfg(feature = "variant-qc")]
    #[command(name = "variant-qc")]
    VariantQc(VariantQcArgs),
    /// Per-sample quality control metrics (Hail sample_qc parity)
    #[cfg(feature = "sample-qc")]
    #[command(name = "sample-qc")]
    SampleQc(SampleQcArgs),
    /// Filter variants and samples from roar dataset
    #[cfg(feature = "variant-filter")]
    #[command(name = "variant-filter")]
    VariantFilter(VariantFilterArgs),
    /// LD-pruning (variant-list output): emit per-sample-set retained /
    /// pruned variant lists and clustering relationships. Streams blocks
    /// from the input Roar; writing a pruned Roar dataset is a separate
    /// follow-up command.
    #[cfg(feature = "ld")]
    #[command(name = "ld-prune")]
    LdPrune(LdPruneArgs),
    /// LD-clumping: group correlated significant variants around
    /// independent lead signals from GWAS p-values + genotype LD.
    /// `--clump-mode greedy` and `parallel` agree exactly (the lead set is
    /// an exact maximal independent set). The `.clumped` companion uses the
    /// PLINK 1.9 header. Each `SP2` entry is `variant_id(1)`: `(1)` is the
    /// file number, not an r². `TOTAL` and the histogram count only assigned
    /// members with `p < --clump-p2`, so the file is not a PLINK drop-in.
    #[cfg(feature = "ld")]
    #[command(name = "ld-clump")]
    LdClump(LdClumpArgs),
    /// Window-based pairwise LD report: emit per-pair r² (and optionally
    /// D') for every variant pair inside a genomic window to a parquet
    /// dataset. Shares the streaming / QC / dense-sparse-packed kernel
    /// pipeline with `ld-prune`.
    #[cfg(feature = "ld")]
    Ld(LdArgs),
    /// Phenotype-phenotype association: regress continuous or binary
    /// predictors (e.g. Olink proteins) against binary/quantitative responses
    /// with covariate adjustment, emitting regression + correlation on each row.
    #[cfg(feature = "pheno-analysis")]
    #[command(name = "pheno-assoc")]
    PhenoAssoc(PhenoAssocArgs),
    /// Prototype analyses. Unstable: result schemas, method ids, and flags may
    /// change or be withdrawn without a deprecation cycle.
    #[cfg(any(
        feature = "finemap",
        feature = "multicombo",
        feature = "causal-inference",
        feature = "gwas-filter",
        feature = "hail-filter",
        feature = "burden",
        feature = "sample"
    ))]
    Experimental(ExperimentalArgs),
    /// Print the citation for this build
    Citation(CitationArgs),
    /// Show top-level command list (same as running with no subcommand)
    Help,
    #[cfg(feature = "otel")]
    /// Send traces in a loop (for OTLP testing)
    #[command(name = "otel-trace")]
    OtelTrace(OtelTraceArgs),
}

/// Arguments for `empiroar citation`.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct CitationArgs {
    /// Print a BibTeX entry instead of one sentence
    #[arg(long)]
    pub bibtex: bool,
}

#[cfg(feature = "otel")]
#[derive(Args, Debug, Clone, PartialEq)]
pub struct OtelTraceArgs {
    /// Iteration count (0 = infinite)
    #[arg(short = 'n', long = "iterations")]
    pub iterations: Option<u64>,
}

/// Arguments for the `pheno-assoc` subcommand.
#[cfg(feature = "pheno-analysis")]
#[derive(Args, Debug, Clone)]
pub struct PhenoAssocArgs {
    /// Wide predictor table: a parquet file or directory, or a local .csv, .tsv, .txt, or extensionless delimited file.
    #[arg(long = "predictor-data")]
    pub predictor_data: String,
    /// Wide response table: a parquet file or directory, or a local .csv, .tsv, .txt, or extensionless delimited file.
    #[arg(long = "response-data")]
    pub response_data: String,
    /// Output root for partitioned result parquet.
    #[arg(short, long)]
    pub output: String,
    /// Covariate table: a parquet file or directory, or a local .csv, .tsv, .txt, or extensionless delimited file. Omitted => intercept-only design.
    #[arg(long = "covariate-data")]
    pub covariate_data: Option<String>,
    /// Comma-separated predictor column subset; default = all non-id columns.
    #[arg(long = "predictors")]
    pub predictors: Option<String>,
    /// File of predictor ids (one per line); alternative to --predictors.
    #[arg(long = "predictor-list")]
    pub predictor_list: Option<String>,
    /// Comma-separated response column subset; default = all non-id columns.
    #[arg(long = "responses")]
    pub responses: Option<String>,
    /// File of response ids (one per line); alternative to --responses.
    #[arg(long = "response-list")]
    pub response_list: Option<String>,
    /// Comma-separated covariate columns. Omit to use every column except the
    /// sample-id column and id aliases (`eid`, `person_id`, `FID`, `IID`,
    /// `master_index`, `master_idx`, `sample_id`, `id`, `index`). A
    /// non-numeric column is an error; name the numeric columns here to leave
    /// it out. A name absent from the file, or a sample-id alias, is an error.
    #[arg(long = "covariates")]
    pub covariates: Option<String>,
    /// Shared sample id column across all inputs.
    #[arg(long = "sample-id-column", default_value = "person_id")]
    pub sample_id_column: String,
    /// Sample-set identifier for the analyzed cohort.
    #[arg(long = "sample-set-id", default_value = "all_samples")]
    pub sample_set_id: String,
    /// Predictor columns streamed per block (memory bound).
    #[arg(long = "block-size", default_value_t = 512)]
    pub block_size: usize,
    /// Minimum per-pair complete-case cohort size; smaller pairs emit an
    /// error row.
    #[arg(long = "min-samples")]
    pub min_samples: Option<usize>,
    /// z-score quantitative predictor columns (default on). Binary columns are
    /// never z-scored.
    #[arg(
        long = "normalize-predictors",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    pub normalize_predictors: bool,
    /// z-score quantitative response columns (default on). Only this axis puts
    /// `beta` in SD units.
    #[arg(
        long = "normalize-responses",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    pub normalize_responses: bool,
    /// Fall back to OLS on the 0/1 response when logistic IRLS fails
    /// (default on).
    #[arg(
        long = "logistic-ols-fallback",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    pub logistic_ols_fallback: bool,
    /// Screen the covariate design per response column and drop the columns
    /// that make it unfittable (a covariate level seen once, rank deficiency,
    /// and separation for a binary response) instead of failing every pair
    /// with `singular_design`. Default off → no screening, behavior unchanged.
    #[arg(long = "covariate-preflight-auto-remediate")]
    pub covariate_preflight_auto_remediate: bool,
    /// Allow samples with a missing covariate row or a non-finite used covariate
    /// value to be dropped from the analysis cohort. Default: error if any sample
    /// in the sample set is incomplete on the used covariates.
    #[arg(long = "allow-missing-covariates")]
    pub allow_missing_covariates: bool,
    /// Smallest p-value to report; tail probabilities below this are reported
    /// as this value. Mirrors PLINK 2's `--output-min-p`. Estimates and test
    /// statistics are never floored, so the true p-value stays recoverable.
    /// Defaults to the smallest normal f64 (~2.225e-308).
    #[arg(long = "output-min-p", value_parser = validate::parse_probability_open_0_1)]
    pub output_min_p: Option<f64>,
    /// Preflight gate on the **covariate-adjusted** correlation p: skip the
    /// regression for a pair whose adjusted `p >= T`, emitting a
    /// `preflight_screened` row that records what declined it. Omitted = term off.
    /// Bare flag = 0.10.
    ///
    /// The strongest of the three gate terms: measured Spearman rho against the
    /// logistic `p` it gates is 0.9930, versus 0.9049 for the unadjusted correlation
    /// and 0.8845 for Fisher's exact. At a matched 3,564 declines it loses 2
    /// findings where Fisher's exact loses 152.
    ///
    /// Unavailable on a run with **no covariates**, where there is nothing to adjust
    /// for. This term alone on such a run declines nothing at all; pair it with
    /// `--correlation-gate-unadjusted-p` if the run may be covariate-free.
    #[arg(
        long = "correlation-gate-adjusted-p",
        num_args = 0..=1,
        default_missing_value = embed_defaults::PHENO_ASSOC_CORRELATION_GATE_ADJUSTED_P_STR,
        value_parser = validate::parse_probability_open_0_1_inclusive_upper
    )]
    pub correlation_gate_adjusted_p: Option<f64>,
    /// Preflight gate on the unadjusted Pearson correlation p. Omitted = term off.
    /// Bare flag = 0.10.
    ///
    /// The term that still works without covariates: the unadjusted correlation
    /// needs only the raw cohort vectors. Weaker than the adjusted term when both
    /// are available (rho 0.9049 vs 0.9930), because it cannot see through
    /// confounding.
    #[arg(
        long = "correlation-gate-unadjusted-p",
        num_args = 0..=1,
        default_missing_value = embed_defaults::PHENO_ASSOC_CORRELATION_GATE_UNADJUSTED_P_STR,
        value_parser = validate::parse_probability_open_0_1_inclusive_upper
    )]
    pub correlation_gate_unadjusted_p: Option<f64>,
    /// Preflight gate on the 2x2 Fisher's exact p, for binary-on-binary pairs only.
    /// Omitted = term off. Bare flag = 0.10.
    ///
    /// The weakest term (rho 0.8845) and, on its own, a **lossy** gate: it reads the
    /// marginal table while the fit it gates is covariate-adjusted, so a confounded
    /// pair can look null marginally and be highly significant adjusted. Measured
    /// alone at 0.10 on a large biobank-scale binary-trait matrix: 6.1% of `p < 0.05` findings discarded,
    /// and a *lower* threshold loses more (30% at 0.01). Combine it with one of the
    /// correlation terms rather than running it alone -- the OR semantics mean any
    /// dissenting term keeps the pair.
    ///
    /// Retained as a term because it is exact on small cell counts, where the
    /// normal-theory correlation p is least trustworthy.
    #[arg(
        long = "correlation-gate-fisher-p",
        num_args = 0..=1,
        default_missing_value = embed_defaults::PHENO_ASSOC_CORRELATION_GATE_FISHER_P_STR,
        value_parser = validate::parse_probability_open_0_1_inclusive_upper
    )]
    pub correlation_gate_fisher_p: Option<f64>,
    /// Output write mode.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Sample resident-memory / CPU during the run and record the summary in
    /// run metadata (required for perf-vs-baseline comparisons).
    #[arg(long = "resource-profile", default_value_t = false)]
    pub resource_profile: bool,
    /// Resource profiling sample interval (seconds).
    #[arg(long = "resource-profile-interval", default_value_t = 10.0)]
    pub resource_profile_interval: f64,
    /// Path to write the resource profile time series (parquet).
    #[arg(long = "resource-profile-output-timeseries")]
    pub resource_profile_output_timeseries: Option<String>,
    /// Canonical field names present on the command line. Not a clap parameter.
    ///
    /// Filled by [`Self::set_occurrences`] from `pheno_assoc_occurrences`
    /// before `pheno_assoc::run`. Empty for a constructed `PhenoAssocArgs`
    /// (Python `into_args`, tests): those callers have no `ArgMatches`.
    /// Python passes `PhenoAssocConfig::explicit_parameters()` beside the args
    /// instead of through this field. [`PartialEq`] ignores this field so the
    /// generated clap round-trip stays green. The default expression lets
    /// generated `into_args` omit the field.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`; the
    /// report still records `num_threads`.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config. CLI parses leave
    /// it false. [`PartialEq`] ignores it, with the occurrence fields.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "pheno-analysis")]
impl PartialEq for PhenoAssocArgs {
    fn eq(&self, other: &Self) -> bool {
        self.predictor_data == other.predictor_data
            && self.response_data == other.response_data
            && self.output == other.output
            && self.covariate_data == other.covariate_data
            && self.predictors == other.predictors
            && self.predictor_list == other.predictor_list
            && self.responses == other.responses
            && self.response_list == other.response_list
            && self.covariates == other.covariates
            && self.sample_id_column == other.sample_id_column
            && self.sample_set_id == other.sample_set_id
            && self.block_size == other.block_size
            && self.min_samples == other.min_samples
            && self.normalize_predictors == other.normalize_predictors
            && self.normalize_responses == other.normalize_responses
            && self.logistic_ols_fallback == other.logistic_ols_fallback
            && self.covariate_preflight_auto_remediate == other.covariate_preflight_auto_remediate
            && self.allow_missing_covariates == other.allow_missing_covariates
            && self.output_min_p == other.output_min_p
            && self.correlation_gate_adjusted_p == other.correlation_gate_adjusted_p
            && self.correlation_gate_unadjusted_p == other.correlation_gate_unadjusted_p
            && self.correlation_gate_fisher_p == other.correlation_gate_fisher_p
            && self.write_mode == other.write_mode
            && self.annotations == other.annotations
            && self.resource_profile == other.resource_profile
            && self.resource_profile_interval == other.resource_profile_interval
            && self.resource_profile_output_timeseries == other.resource_profile_output_timeseries
    }
}

#[cfg(feature = "pheno-analysis")]
impl PhenoAssocArgs {
    /// Copy the occurrence set onto these args. `matches` is the `pheno-assoc`
    /// subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::pheno_assoc_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

/// Prototype analyses, opted into rather than inherited.
///
/// A nested command group rather than top-level subcommands, and that is the whole
/// point: `empiroar-cli` ships the experimental boundary in its *default* features,
/// so `--help` is the only place a user learns that these analyses make none of the
/// promises `gwas` and `ld` do. See `empiroar-experimental`'s crate docs.
///
/// The group is present when any experimental CLI prototype is compiled. Each
/// arm stays behind its own feature, so building one prototype does not pull
/// the other's dependencies.
#[cfg(any(
    feature = "finemap",
    feature = "multicombo",
    feature = "causal-inference",
    feature = "gwas-filter",
    feature = "hail-filter",
    feature = "burden",
    feature = "sample"
))]
#[derive(Args, Debug, Clone, PartialEq)]
pub struct ExperimentalArgs {
    #[command(subcommand)]
    pub command: ExperimentalCommands,
}

#[cfg(any(
    feature = "finemap",
    feature = "multicombo",
    feature = "causal-inference",
    feature = "gwas-filter",
    feature = "hail-filter",
    feature = "burden",
    feature = "sample"
))]
#[derive(Subcommand, Debug, Clone, PartialEq)]
pub enum ExperimentalCommands {
    /// Pairwise Mendelian randomization over a panel of GWAS results.
    ///
    /// Fits one estimate per ordered (exposure, outcome) trait pair from empiroar
    /// GWAS summary statistics, writing `mr_results` and `mr_instruments`
    /// partitioned on the outcome. (`causal_network` is the network stage's table
    /// and is not written here.)
    #[cfg(feature = "causal-inference")]
    Mr(MrArgs),
    /// Rewrite a GWAS result tree into encodings old Spark can read.
    ///
    /// Keeps rows whose headline `p_value` is non-null and at most
    /// `--p-threshold`. Omitting `--phenotypes` and `--phenotype-list` scans
    /// every phenotype partition.
    #[cfg(feature = "gwas-filter")]
    #[command(name = "gwas-filter")]
    GwasFilter(GwasFilterArgs),
    /// Filter an AoU Hail Table GWAS by Pvalue into a Spark-readable parquet tree.
    ///
    /// Experimental. The codec is pinned to Hail 0.2 file version 67328 IndexedRVDSpec2.
    #[cfg(feature = "hail-filter")]
    #[command(name = "hail-filter")]
    HailFilter(HailFilterArgs),
    /// Multi-ancestry fine-mapping of GWAS regions with a port of SuSiEx.
    ///
    /// Experimental. Reads one phenotype's GWAS summary statistics per sample
    /// set and computes in-sample LD from the genotype dataset.
    #[cfg(feature = "finemap")]
    #[command(name = "finemap-susiex")]
    FinemapSusiex(FinemapSusiexArgs),
    /// Build composite genotypes from ordered conditions over several variants.
    ///
    /// Each JSONL combo becomes one row `combo:{name}` of a new roar dataset that
    /// `empiroar gwas --genetic-data` reads like any other. A combo whose
    /// variants are not all in `--input` is skipped and listed in
    /// `{output}/_empiroar/multicombo_manifest.parquet`.
    #[cfg(feature = "multicombo")]
    #[command(name = "multicombo")]
    Multicombo(MulticomboArgs),
    /// Aggregate gene burdens into pseudo-variants (partitioned roar output)
    #[cfg(feature = "burden")]
    Burden(BurdenArgs),
    /// Draw a reproducible random genome-wide subset of variants into a new roar
    #[cfg(feature = "sample")]
    Sample(SampleArgs),
}

/// `empiroar experimental mr`.
#[cfg(feature = "causal-inference")]
#[derive(Args, Debug, Clone)]
pub struct MrArgs {
    /// Root of an empiroar GWAS parquet tree
    /// (`sample_set_id=*/phenotype_id=*/chrom=*/*.parquet`).
    #[arg(long = "gwas-results")]
    pub gwas_results: String,
    /// Output root for the stage's partitioned result tables (`mr_results`,
    /// `mr_instruments`) and its `metadata/` sidecar.
    #[arg(short, long)]
    pub output: String,
    /// Sample set within the GWAS tree whose phenotypes form the trait panel.
    #[arg(long = "sample-set-id", default_value = "all_samples")]
    pub sample_set_id: String,
    /// Comma-separated trait subset; default = every phenotype in the sample set.
    ///
    /// Order is preserved and is the panel's order.
    #[arg(long = "traits")]
    pub traits: Option<String>,
    /// File of trait ids (one per line); alternative to --traits.
    #[arg(long = "trait-list")]
    pub trait_list: Option<String>,
    /// Comma-separated MR method ids. `ivw_fe` is the only one implemented today.
    #[arg(long = "methods", default_value = "ivw_fe")]
    pub methods: String,
    /// Significance threshold for the per-exposure instrument discovery scan.
    /// Omitted = 5e-8. Must be stated explicitly with --instrument-allowlist.
    ///
    /// The scan runs before the allowlist is consulted, so the default would drop
    /// allowlisted variants selected under a looser threshold. Pass the p-value the
    /// allowlist was built at, or 1.0 to defer entirely to the list.
    // Optional rather than clap-defaulted so the allowlist check can tell an explicit
    // 5e-8 from an unconsidered one — a `default_value_t` is indistinguishable from a
    // stated value by the time `mr_configs_from_args` sees it. The default itself stays
    // the engine's own constant, applied there, so the two cannot drift.
    #[arg(
        long = "instrument-p-threshold",
        value_parser = parse_probability_open_0_1
    )]
    pub instrument_p_threshold: Option<f64>,
    /// Comma-separated chromosomes to restrict every read to; default = all.
    ///
    /// Prunes whole Hive partitions before a file is opened, so it is the cheapest
    /// way to scope a run.
    #[arg(long = "chromosomes")]
    pub chromosomes: Option<String>,
    /// Comma-separated exposure subset. With --outcomes, fits their cross product
    /// instead of the full grid.
    #[arg(long = "exposures")]
    pub exposures: Option<String>,
    /// Comma-separated outcome subset. Pairs with --exposures.
    #[arg(long = "outcomes")]
    pub outcomes: Option<String>,
    /// File of explicit `exposure_id,outcome_id` pairs (one per line), instead of
    /// a grid or cross product.
    #[arg(long = "pair-list")]
    pub pair_list: Option<String>,
    /// Parquet file of `(trait_a, trait_b, correlation)` rows supplying `P`.
    ///
    /// Required by --trait-correlation-floor. An absent pair reads as
    /// uncorrelated, so a partial `P` shrinks a screened run rather than failing it.
    #[arg(long = "trait-correlation")]
    pub trait_correlation: Option<String>,
    /// Parquet file of `(exposure_id, variant_id)` rows naming which variants may
    /// instrument which exposure. Omitted = every discovered variant is eligible.
    ///
    /// The way an externally computed instrument selection gets in — `empiroar
    /// ld-clump` output, most usefully, since nothing in `mr` measures LD. Requires
    /// an explicit --instrument-p-threshold, must cover every panel exposure, and
    /// every variant id must be `chr:pos:ref:alt` spelled as the GWAS tree spells it.
    #[arg(long = "instrument-allowlist")]
    pub instrument_allowlist: Option<String>,
    /// Decline a pair whose `|P[exposure, outcome]|` is below this floor, before
    /// its outcome is loaded. Omitted = no screening.
    ///
    /// Deliberately has no default: no threshold here has been measured against a
    /// real unscreened arm, and this initiative already shipped one unmeasured
    /// number that was wrong by ~100x.
    #[arg(
        long = "trait-correlation-floor",
        value_parser = parse_probability_open_0_1_inclusive_upper
    )]
    pub trait_correlation_floor: Option<f64>,
    /// How declined pairs are recorded: `counts` (default) or `per-pair`.
    ///
    /// `per-pair` is the calibration mode and is only affordable at small K — one
    /// 30-column row per declined pair re-spends what the screen saved.
    /// Parsed through `DeclineRecording`'s own `FromStr`, the single home for the
    /// accepted spellings — clap derives a `value_parser` from it, so this interface
    /// needs no parser of its own.
    #[arg(
        long = "decline-recording",
        default_value = "counts",
        value_parser = clap::value_parser!(
            empiroar_experimental::causal_inference::DeclineRecording
        )
    )]
    pub decline_recording: empiroar_experimental::causal_inference::DeclineRecording,
    /// Smallest p-value to report; tail probabilities below this are reported as
    /// this value. Defaults to the smallest normal f64.
    #[arg(long = "output-min-p", value_parser = parse_probability_open_0_1)]
    pub output_min_p: Option<f64>,
    /// Mean instrument F below which a fit is flagged as weakly instrumented.
    #[arg(long = "weak-instrument-f-threshold")]
    pub weak_instrument_f_threshold: Option<f64>,
    /// Local directory rows are staged to before compaction; default = system temp.
    #[arg(long = "staging-dir")]
    pub staging_dir: Option<String>,
    /// Output write mode.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Sample resident-memory / CPU during the run and record the summary in
    /// run metadata.
    #[arg(long = "resource-profile", default_value_t = false)]
    pub resource_profile: bool,
    /// Resource profiling sample interval (seconds).
    #[arg(long = "resource-profile-interval", default_value_t = 10.0)]
    pub resource_profile_interval: f64,
    /// Path to write the resource profile time series (parquet).
    #[arg(long = "resource-profile-output-timeseries")]
    pub resource_profile_output_timeseries: Option<String>,
    /// Canonical field names present on the command line. Not a clap parameter.
    ///
    /// Filled by [`Self::set_occurrences`] from `mr_occurrences` before
    /// `experimental_mr::run`. Empty for a constructed `MrArgs` (Python
    /// `into_args`, tests): those callers have no `ArgMatches`. Python passes
    /// `MrConfig::explicit_parameters()` beside the args instead of through
    /// this field. [`PartialEq`] ignores this field so the generated clap
    /// round-trip stays green. The default expression lets generated
    /// `into_args` omit the field.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`; the
    /// report still records `num_threads`.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config. CLI parses leave
    /// it false. [`PartialEq`] ignores it, with the occurrence fields.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "causal-inference")]
impl PartialEq for MrArgs {
    fn eq(&self, other: &Self) -> bool {
        self.gwas_results == other.gwas_results
            && self.output == other.output
            && self.sample_set_id == other.sample_set_id
            && self.traits == other.traits
            && self.trait_list == other.trait_list
            && self.methods == other.methods
            && self.instrument_p_threshold == other.instrument_p_threshold
            && self.chromosomes == other.chromosomes
            && self.exposures == other.exposures
            && self.outcomes == other.outcomes
            && self.pair_list == other.pair_list
            && self.trait_correlation == other.trait_correlation
            && self.instrument_allowlist == other.instrument_allowlist
            && self.trait_correlation_floor == other.trait_correlation_floor
            && self.decline_recording == other.decline_recording
            && self.output_min_p == other.output_min_p
            && self.weak_instrument_f_threshold == other.weak_instrument_f_threshold
            && self.staging_dir == other.staging_dir
            && self.write_mode == other.write_mode
            && self.annotations == other.annotations
            && self.resource_profile == other.resource_profile
            && self.resource_profile_interval == other.resource_profile_interval
            && self.resource_profile_output_timeseries == other.resource_profile_output_timeseries
    }
}

/// `--zscore-source`. Mirrors `empiroar_finemap::susiex::assemble::ZScoreSource`.
#[cfg(feature = "finemap")]
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SusiexZScoreSource {
    #[default]
    BetaSe,
    SignedP,
}

/// `--sample-size`. Mirrors `empiroar_finemap::susiex::assemble::SampleSizeMode`.
#[cfg(feature = "finemap")]
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SusiexSampleSize {
    #[default]
    Max,
    Effective,
}

/// `empiroar experimental finemap-susiex`.
#[cfg(feature = "finemap")]
#[derive(Args, Debug, Clone)]
pub struct FinemapSusiexArgs {
    /// Root of an empiroar GWAS output tree (`sample_set_id=*/phenotype_id=*/chrom=*`).
    #[arg(long = "gwas-output")]
    pub gwas_output: String,
    /// Phenotype id to fine-map.
    #[arg(long = "phenotype")]
    pub phenotype: String,
    /// Roar dataset the GWAS ran on. LD is computed in-sample from it.
    #[arg(long = "genetic-data")]
    pub genetic_data: String,
    /// JSONL sample-set config, the same file the GWAS used. Omit this and
    /// `--sample-set` to fine-map one implicit `all_samples` set.
    #[arg(long = "sample-set-config")]
    pub sample_set_config: Option<String>,
    /// Repeatable cohort file `NAME=PATH` (FAM or one id per line). Each set is
    /// one ancestry: its GWAS rows and its LD panel.
    #[arg(long = "sample-set", value_name = "SAMPLE_SET=PATH", action = clap::ArgAction::Append)]
    pub sample_set: Vec<String>,
    /// Repeatable region `CHROM:START-END`, 1-based and inclusive.
    #[arg(long = "region", value_name = "CHROM:START-END", action = clap::ArgAction::Append)]
    pub region: Vec<String>,
    /// File of regions, one per line: `CHROM:START-END` or tab-delimited
    /// `CHROM START END` (1-based, inclusive; extra columns, `#` comments and a
    /// header row are ignored). Combined with `--region`. Results are written
    /// in this order; `--region-concurrency` regions are fitted at once.
    #[arg(long = "region-file")]
    pub region_file: Option<String>,
    /// Output root for the credible-set tables and the `metadata/` sidecar.
    #[arg(short, long)]
    pub output: String,
    /// Number of single effects L. Ignored under `--mult-step`, as in SuSiEx.
    #[arg(long = "n-sig", default_value_t = 5)]
    pub n_sig: u32,
    /// Credible-set coverage.
    #[arg(long = "level", default_value_t = 0.95)]
    pub level: f64,
    /// Drop credible sets whose purity (largest per-ancestry minimum |r|) is below this.
    #[arg(long = "min-purity", default_value_t = 0.5)]
    pub min_purity: f64,
    /// Drop credible sets whose smallest member p-value is above this in every ancestry.
    #[arg(long = "pval-thresh", default_value_t = 1e-5)]
    pub pval_thresh: f64,
    /// Iteration limit per fit. A fit that reaches it is reported, not written.
    #[arg(long = "max-iter", default_value_t = 100)]
    pub max_iter: u32,
    /// ELBO convergence tolerance.
    #[arg(long = "tol", default_value_t = 1e-4)]
    pub tol: f64,
    /// SuSiEx's adaptive L schedule. Fits L = 5. If that converges with all
    /// five effects kept, restarts at L = 10; otherwise steps down from L = 4.
    /// A non-converged restart continues down through L = 5. `--n-sig` is ignored.
    #[arg(long = "mult-step")]
    pub mult_step: bool,
    /// Per-ancestry minor-allele frequency floor, from the LD panel.
    #[arg(long = "maf", default_value_t = 0.005)]
    pub maf: f64,
    /// z-score per row: `beta-se` (beta / se) or `signed-p` (the p-value's
    /// normal quantile with beta's sign). The two agree except on Fisher's
    /// exact rows.
    #[arg(long = "zscore-source", value_enum, default_value_t = SusiexZScoreSource::BetaSe)]
    pub zscore_source: SusiexZScoreSource,
    /// The single N per ancestry: `max` (largest row `n`) or `effective`
    /// (largest `4 / (1/cases + 1/controls)` for binary traits).
    #[arg(long = "sample-size", value_enum, default_value_t = SusiexSampleSize::Max)]
    pub sample_size: SusiexSampleSize,
    /// Binary traits: estimated case minor-allele count (case EMAC,
    /// `2 * n_cases * MAF`) under which a variant is counted in the low-count
    /// warning. Not the GWAS `min_cell_count`. Does not filter.
    #[arg(long = "low-case-emac", default_value_t = 10.0)]
    pub low_case_emac: f64,
    /// Refuse a region whose model has more variants than this, counted after
    /// `--maf`: those in some sample set's panel with GWAS rows there.
    #[arg(long = "max-region-variants", default_value_t = 20_000)]
    pub max_region_variants: u32,
    /// Regions loaded and fitted at once; they share `--threads`. Does not
    /// change results. Peak memory grows with it: each region in flight holds
    /// one dense LD matrix per sample set.
    #[arg(long = "region-concurrency", default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..))]
    pub region_concurrency: u32,
    /// Also write each region's inputs in the SuSiEx binary's precomputed-LD
    /// format under this directory, for running the reference on them.
    #[arg(long = "export-susiex-inputs")]
    pub export_susiex_inputs: Option<String>,
    /// Output write mode.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    #[arg(skip = false)]
    pub threads_explicit: bool,
    #[arg(skip = false)]
    pub from_python: bool,
}
/// `empiroar experimental multicombo`.
#[cfg(feature = "multicombo")]
#[derive(Args, Debug, Clone)]
pub struct MulticomboArgs {
    /// Source roar genotype dataset (directory with metadata.json).
    #[arg(short, long = "input")]
    pub input: String,
    /// Combo definitions: JSONL, one `{"type": "multicombo", ...}` object per
    /// line. Variants are `chr:pos:ref:alt`; `1` and `chr1` both match.
    #[arg(short, long = "combos")]
    pub combos: String,
    /// Destination directory for the composite roar output. The per-combo
    /// manifest is written to `{output}/_empiroar/multicombo_manifest.parquet`.
    #[arg(short, long)]
    pub output: String,
    /// How a missing call at a referenced variant affects a sample's value.
    ///
    /// `null-if-ambiguous` makes a sample null when the conditions it could
    /// still match disagree, so a value is never wrong. `default-if-any-missing`
    /// gives `default_value` whenever any referenced variant is missing (Glow
    /// parity).
    #[arg(
        long = "missing-policy",
        default_value = "null-if-ambiguous",
        value_parser = listed_values(&empiroar_experimental::multicombo::MissingPolicy::ALL)
    )]
    pub missing_policy: empiroar_experimental::multicombo::MissingPolicy,
    /// Count a variant the input stores with REF and ALT swapped
    /// (`chr:pos:ALT:REF`) as absent, skipping its combos. By default such a
    /// row is matched and its calls are mirrored (k becomes 2 - k), except at
    /// a split multiallelic site (another id at the same chr:pos), where the
    /// combo is skipped as `multiallelic_swap`. With this flag such a term is
    /// absent like any other swapped row.
    #[arg(long = "no-allele-swap-remap", default_value_t = false)]
    pub no_allele_swap_remap: bool,
    /// Target variants per decode block (streaming granularity). 0 uses the
    /// default.
    #[arg(long = "block-size", default_value_t = embed_defaults::MULTICOMBO_BLOCK_SIZE)]
    pub block_size: usize,
    /// Output write mode. Multicombo supports `error-if-exists` (default),
    /// which refuses an existing output dataset before any input is read, and
    /// `overwrite`, which replaces the dataset and its manifest whole.
    /// `append-skip-existing` is refused: a multicombo dataset has no unit to
    /// skip.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Canonical field names present on the command line. Not a clap
    /// parameter. [`PartialEq`] ignores this field.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "finemap")]
impl PartialEq for FinemapSusiexArgs {
    fn eq(&self, other: &Self) -> bool {
        self.gwas_output == other.gwas_output
            && self.phenotype == other.phenotype
            && self.genetic_data == other.genetic_data
            && self.sample_set_config == other.sample_set_config
            && self.sample_set == other.sample_set
            && self.region == other.region
            && self.region_file == other.region_file
            && self.output == other.output
            && self.n_sig == other.n_sig
            && self.level == other.level
            && self.min_purity == other.min_purity
            && self.pval_thresh == other.pval_thresh
            && self.max_iter == other.max_iter
            && self.tol == other.tol
            && self.mult_step == other.mult_step
            && self.maf == other.maf
            && self.zscore_source == other.zscore_source
            && self.sample_size == other.sample_size
            && self.low_case_emac == other.low_case_emac
            && self.max_region_variants == other.max_region_variants
            && self.region_concurrency == other.region_concurrency
            && self.export_susiex_inputs == other.export_susiex_inputs
            && self.write_mode == other.write_mode
            && self.annotations == other.annotations
    }
}
#[cfg(feature = "multicombo")]
impl PartialEq for MulticomboArgs {
    fn eq(&self, other: &Self) -> bool {
        self.input == other.input
            && self.combos == other.combos
            && self.output == other.output
            && self.missing_policy == other.missing_policy
            && self.no_allele_swap_remap == other.no_allele_swap_remap
            && self.block_size == other.block_size
            && self.write_mode == other.write_mode
            && self.annotations == other.annotations
    }
}

#[cfg(feature = "finemap")]
impl FinemapSusiexArgs {
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::finemap_susiex_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}
#[cfg(feature = "multicombo")]
impl MulticomboArgs {
    /// Copy the occurrence set onto these args. `matches` is the `multicombo`
    /// subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::multicombo_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

/// `empiroar experimental gwas-filter`.
#[cfg(feature = "gwas-filter")]
#[derive(Args, Debug, Clone)]
pub struct GwasFilterArgs {
    /// Root of an empiroar GWAS tree (`sample_set_id=*/phenotype_id=*/chrom=*`)
    /// or meta tree (`phenotype_id=*/chrom=*`). The first Hive level decides.
    /// A local path, `s3://`, or `gs://`.
    #[arg(long = "gwas-results")]
    pub gwas_results: String,
    /// Output root for the rewritten tree and its `metadata/` sidecar. A local path, `s3://`, or `gs://`.
    #[arg(short, long)]
    pub output: String,
    /// Keep rows whose headline p-value is non-null and at most this value.
    ///
    /// The column is `p_value` on a GWAS tree and `meta_p_value` on a meta tree.
    /// Open interval `(0, 1]`. A row equal to the threshold is kept.
    #[arg(long = "p-threshold", value_parser = parse_probability_open_0_1_inclusive_upper)]
    pub p_threshold: f64,
    /// Comma-separated phenotype ids to read. Omit this and `--phenotype-list`
    /// to scan every phenotype partition.
    #[arg(long = "phenotypes")]
    pub phenotypes: Option<String>,
    /// File of phenotype ids, one per line. Combined with `--phenotypes`.
    /// Omit both to scan every phenotype partition.
    #[arg(long = "phenotype-list")]
    pub phenotype_list: Option<String>,
    /// Comma-separated sample-set ids to read. Omit to scan every sample set.
    /// A meta tree has no sample-set partition, so setting this is an error.
    #[arg(long = "sample-set-id")]
    pub sample_set_id: Option<String>,
    /// Comma-separated chromosomes to read. Omit to scan every chromosome.
    #[arg(long = "chromosomes")]
    pub chromosomes: Option<String>,
    /// Comparison grammar, not a Polars expression: `column <op> literal` (`= != < <= > >=`; numbers, quoted strings, true, false), `column is null`, `column is not null`, joined by `and` / `or`, with parentheses. `pl.col`, method calls, `is_in`, and `= null` are rejected before any file opens.
    ///
    /// Column names are the logical columns of the detected tree. The expression
    /// is ANDed with the headline p-value threshold.
    #[arg(long = "where")]
    pub where_expr: Option<String>,
    /// Comma-separated Hive path columns, in the order given. A GWAS tree accepts
    /// `sample_set_id`, `phenotype_id`, and `chrom`. A meta tree accepts
    /// `phenotype_id` and `chrom`.
    ///
    /// Default `phenotype_id`. An empty string writes a flat directory. Columns
    /// left out of the path are written into the file.
    #[arg(long = "partition-by", default_value = "phenotype_id")]
    pub partition_by: String,
    /// Output write mode.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    /// MAC bound written onto `passes_mac` (`mac >=` this value). Does not drop rows.
    #[arg(long = "mac-min", default_value_t = 20)]
    pub mac_min: u32,
    /// Cell-count bound written onto `passes_mcc` (`min_cell_count >` this value).
    ///
    /// GWAS rows only. Meta rows always have `passes_mcc` false. Does not drop rows.
    #[arg(long = "mcc-min", default_value_t = 10)]
    pub mcc_min: u32,
    /// Comma-separated extra p-value bounds counted in the funnel after the MAC flag.
    ///
    /// Each value must lie in `(0, 1]`. Default `0.05,1e-3,1e-5,5e-8`. These
    /// counts do not change which rows are written.
    #[arg(long = "hit-thresholds")]
    pub hit_thresholds: Option<String>,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Canonical field names present on the command line. Not a clap parameter.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "gwas-filter")]
impl PartialEq for GwasFilterArgs {
    fn eq(&self, other: &Self) -> bool {
        self.gwas_results == other.gwas_results
            && self.output == other.output
            && self.p_threshold == other.p_threshold
            && self.phenotypes == other.phenotypes
            && self.phenotype_list == other.phenotype_list
            && self.sample_set_id == other.sample_set_id
            && self.chromosomes == other.chromosomes
            && self.where_expr == other.where_expr
            && self.partition_by == other.partition_by
            && self.write_mode == other.write_mode
            && self.mac_min == other.mac_min
            && self.mcc_min == other.mcc_min
            && self.hit_thresholds == other.hit_thresholds
            && self.annotations == other.annotations
    }
}

#[cfg(feature = "gwas-filter")]
impl GwasFilterArgs {
    /// Copy the occurrence set onto these args. `matches` is the `gwas-filter`
    /// subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::gwas_filter_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

/// `empiroar experimental hail-filter`.
#[cfg(feature = "hail-filter")]
#[derive(Args, Debug, Clone)]
pub struct HailFilterArgs {
    /// Storage URI, comma-separated URIs, or a last-segment glob of `.ht`
    /// directories. `{sample_set_id}`, `{callset}`, and `{phenotype_id}` are
    /// substituted from the matching flags before any table is opened.
    /// Empiroar does not insert a path segment the template left out. `**`,
    /// an unknown `{token}`, and an unclosed `{` are rejected.
    #[arg(long = "hail-tables")]
    pub hail_tables: String,
    /// Output root for the rewritten parquet tree and its `metadata/` sidecar.
    #[arg(short, long)]
    pub output: String,
    /// Keep rows whose Hail `Pvalue` is non-null and at most this value.
    ///
    /// Open interval `(0, 1]`. A row equal to the threshold is kept.
    #[arg(
        long = "p-threshold",
        value_parser = parse_probability_open_0_1_inclusive_upper
    )]
    pub p_threshold: f64,
    /// Sample-set labels substituted for `{sample_set_id}`.
    ///
    /// Repeat the flag or pass a comma-separated list. Required when the
    /// template contains `{sample_set_id}`. Several values without that token
    /// are an error. One value without the token labels a concrete URI for the
    /// Hive path and does not rewrite it. Not a row filter.
    #[arg(long = "sample-set-id", value_delimiter = ',')]
    pub sample_set_id: Option<Vec<String>>,
    /// Callset label substituted for `{callset}`.
    ///
    /// Required when the template contains `{callset}`. Set without that token
    /// is an error: the value would otherwise be ignored. Not a row filter.
    #[arg(long = "callset")]
    pub callset: Option<String>,
    /// Phenotype ids substituted for `{phenotype_id}`.
    ///
    /// Repeat the flag or pass a comma-separated list. Required when the
    /// template contains `{phenotype_id}`. Set without that token is an error.
    /// Not a row filter. A concrete path still takes its id from the directory
    /// name.
    #[arg(long = "phenotype-id", value_delimiter = ',')]
    pub phenotype_id: Option<Vec<String>>,
    /// Comma-separated chromosomes to read. Omit to scan every chromosome.
    #[arg(long = "chromosomes")]
    pub chromosomes: Option<String>,
    /// Comparison grammar, not a Polars expression: `column <op> literal` (`= != < <= > >=`; numbers, quoted strings, true, false), `column is null`, `column is not null`, joined by `and` / `or`, with parentheses. `pl.col`, method calls, `is_in`, and `= null` are rejected before any file opens.
    ///
    /// Column names are Hail row fields (`Pvalue`, `BETA`, `AF_Allele2`,
    /// `Is.SPA`, `locus.contig`, `locus.position`). The expression is ANDed
    /// with the p-value threshold. It does not drop a row whose variant is in
    /// the `--gwas-results` key set.
    #[arg(long = "where")]
    pub where_expr: Option<String>,
    /// Filtered empiroar GWAS tree (`sample_set_id=*/phenotype_id=*/chrom=*`)
    /// or meta tree (`phenotype_id=*/chrom=*`). A row whose phenotype and
    /// variant id are in this tree is kept even when `Pvalue` is missing or
    /// above `--p-threshold`. Omit to keep the p-value rule only. A local
    /// path, `s3://`, or `gs://`.
    #[arg(long = "gwas-results")]
    pub gwas_results: Option<String>,
    /// Sample-set directory to open under `--gwas-results`.
    ///
    /// Required when that tree's first level is `sample_set_id=` and more than
    /// one child exists. A meta tree has no sample-set level, so setting this
    /// is an error. One `sample_set_id=` child does not need the flag.
    #[arg(long = "gwas-sample-set")]
    pub gwas_sample_set: Option<String>,
    /// Comma-separated Hive path columns, a subset of
    /// `sample_set_id,callset,phenotype_id,chrom`, in the order given.
    ///
    /// Default `phenotype_id`. An empty string writes a flat directory. These
    /// names are path keys only and are not parquet columns. Columns omitted
    /// from `--partition-by` are dropped, not written into the file. The value
    /// written for `sample_set_id` is the template value for that URI. More
    /// than one `--sample-set-id` requires `sample_set_id` in `--partition-by`,
    /// for example `sample_set_id,phenotype_id`, because the label is not
    /// recovered from the file. An empty `sample_set_id` partition value is an
    /// error: pass `--sample-set-id` or `{sample_set_id}`.
    #[arg(long = "partition-by", default_value = "phenotype_id")]
    pub partition_by: String,
    /// Output write mode.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    /// MAC bound written onto `passes_mac` (`mac >=` this value). Does not drop rows.
    ///
    /// Default 20.
    #[arg(long = "mac-min", default_value_t = 20)]
    pub mac_min: u32,
    /// Comma-separated extra p-value bounds counted in the funnel after the MAC flag.
    ///
    /// Each value must lie in `(0, 1]`. Default `0.05,1e-3,1e-5,5e-8`. These
    /// counts do not change which rows are written. `--p-threshold` is the
    /// retention bound.
    #[arg(long = "hit-thresholds")]
    pub hit_thresholds: Option<String>,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Canonical field names present on the command line. Not a clap parameter.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "hail-filter")]
impl PartialEq for HailFilterArgs {
    fn eq(&self, other: &Self) -> bool {
        self.hail_tables == other.hail_tables
            && self.output == other.output
            && self.p_threshold == other.p_threshold
            && self.sample_set_id == other.sample_set_id
            && self.callset == other.callset
            && self.phenotype_id == other.phenotype_id
            && self.chromosomes == other.chromosomes
            && self.where_expr == other.where_expr
            && self.gwas_results == other.gwas_results
            && self.gwas_sample_set == other.gwas_sample_set
            && self.partition_by == other.partition_by
            && self.write_mode == other.write_mode
            && self.mac_min == other.mac_min
            && self.hit_thresholds == other.hit_thresholds
            && self.annotations == other.annotations
    }
}

#[cfg(feature = "hail-filter")]
impl HailFilterArgs {
    /// Copy the occurrence set onto these args. `matches` is the `hail-filter`
    /// subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::hail_filter_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

#[cfg(feature = "causal-inference")]
impl MrArgs {
    /// Copy the occurrence set onto these args. `matches` is the `mr`
    /// subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::mr_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

/// `--help` section for flags that remove rows or work units. A filter never
/// changes a surviving row's statistics.
#[cfg(feature = "gwas")]
const ROW_FILTERS: &str = "Row filters";
/// `--help` section for flags that choose the test for a row that is emitted
/// either way. A test-selection flag never removes a row.
#[cfg(feature = "gwas")]
const TEST_SELECTION: &str = "Test selection";
/// Clap ids of the flattened variant-QC flags, filed under [`ROW_FILTERS`]
/// by [`row_filter_heading`]. The heading is set from `GwasArgs` because
/// `next_help_heading` on a flatten field is never reset and would file every
/// later flag, and those of the conditional commands, under it.
#[cfg(feature = "gwas")]
const VARIANT_QC_IDS: &[&str] = &[
    "min_mac",
    "max_mac",
    "min_maf",
    "max_maf",
    "max_missing",
    "min_mac_override",
    "max_mac_override",
    "min_maf_override",
    "max_maf_override",
    "max_missing_override",
    "variant_list_override",
];

#[cfg(feature = "gwas")]
fn row_filter_heading(arg: clap::Arg) -> clap::Arg {
    if VARIANT_QC_IDS.contains(&arg.get_id().as_str()) {
        arg.help_heading(ROW_FILTERS)
    } else {
        arg
    }
}

#[cfg(feature = "gwas")]
#[derive(Args, Debug, Clone)]
#[command(mut_args(row_filter_heading))]
pub struct GwasArgs {
    /// Roar genotype dataset to test (local path or `gs://`).
    #[arg(long = "genetic-data")]
    pub genetic_data: String,
    /// Wide phenotype table: a parquet file or directory, or a local .csv, .tsv, .txt, or extensionless delimited file.
    #[arg(long = "phenotype-data")]
    pub phenotype_data: String,
    /// Covariate table: a parquet file or directory, or a local .csv, .tsv, .txt, or extensionless delimited file.
    #[arg(long = "covariate-data")]
    pub covariate_data: Option<String>,
    /// Directory for the partitioned GWAS parquet and its metadata sidecar.
    #[arg(short, long)]
    pub output: String,
    /// Phenotype ids to score, one per line. Omit to score every phenotype
    /// column, unless `--phenotypes` names a subset.
    #[arg(long = "phenotype-list", short = 'P')]
    pub phenotype_list: Option<String>,
    /// Comma-separated phenotype ids. Omit to score every phenotype column.
    #[arg(short, long = "phenotypes")]
    pub phenotypes: Option<String>,
    /// Rows per association block, at least 1
    #[arg(
        long = "block-size",
        default_value_t = embed_defaults::GWAS_BLOCK_SIZE,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..)
    )]
    pub block_size: usize,
    /// Capacity of the background block-decode prefetch queue, in blocks.
    /// `0` (default) is auto: depth 2. `1` is synchronous (no extra thread).
    /// `>= 2` uses that channel capacity.
    #[arg(long = "prefetch-depth", default_value_t = 0)]
    pub prefetch_depth: usize,
    /// Threads in the dedicated block-decode pool, on top of `--threads`.
    /// `0` (default) is 8. Used only when `--prefetch-depth` resolves above 1;
    /// depth 1 stays on the caller thread, one row group at a time.
    /// A pool size, not a count of in-flight GETs.
    #[arg(long = "prefetch-read-concurrency", default_value_t = 0)]
    pub prefetch_read_concurrency: usize,
    /// Phenotypes scored together in one genotype pass.
    ///
    /// Omit to score every selected phenotype in one pass. An explicit size
    /// rescans the genotype blocks once per slice. With `--meta-output-dir`,
    /// each slice's meta partitions are published as its GWAS partitions are.
    #[arg(long = "phenotype-batch-size")]
    pub phenotype_batch_size: Option<usize>,
    /// Pick the phenotype batch size from a memory budget: a size in GiB
    /// (`48`, `12.5`, `48G` or `48GiB`), or `auto` for 90% of the detected
    /// memory (the cgroup limit when set).
    ///
    /// The widest batch whose estimated peak fits is used. A budget that
    /// cannot fit one phenotype per batch fails before any partition or
    /// run-metadata sidecar is written; the run log records the refusal.
    /// `gwas-conditional` and `gwas-conditional-loci` refuse this flag. Omit,
    /// with no `--phenotype-batch-size`, to score every phenotype in one
    /// pass.
    #[arg(long = "memory-budget", conflicts_with = "phenotype_batch_size")]
    pub memory_budget: Option<empiroar_gwas::run::MemoryBudget>,
    /// LOCO offset root from a prior `wgr` run. Omit to fit without LOCO offsets.
    #[arg(long = "loco-root")]
    pub loco_root: Option<String>,
    /// Per-sample-set LOCO root, `SAMPLE_SET=PATH` (repeatable). Overrides
    /// `--loco-root` for that set; without configured sample sets the run's
    /// set is `all_samples`. Overrides that leave no set of the run with a
    /// root fail the run; with `--allow-missing-loco-offsets` those sets
    /// are recorded as `loco_skip` instead.
    #[arg(long = "loco-root-override", value_name = "SAMPLE_SET=PATH", action = clap::ArgAction::Append)]
    pub loco_root_override: Vec<String>,
    /// Record a requested (sample set, phenotype, chromosome) with no LOCO
    /// offset partition, whose partition holds none of the set's samples, or
    /// whose sample set has no LOCO root while LOCO is configured for another
    /// set, as `loco_skip` and analyze the other pairs and sample sets. Default:
    /// such a gap fails the run before that phenotype batch is scored, and
    /// the error lists the missing pairs. A partition with fewer finite
    /// offsets than `--min-qt-samples` is `loco_skip` either way.
    #[arg(long = "allow-missing-loco-offsets")]
    pub allow_missing_loco_offsets: bool,
    /// Corrections applied to a binary score test.
    ///
    /// `firth` (default) refits with Firth logistic regression when the score
    /// p is below `--firth-threshold`. `spa` applies the saddlepoint
    /// approximation when the score `|z|` meets `--spa-pthresh`. `none` keeps
    /// the score test. `spa` needs `--covariate-data` or
    /// `--variant-covariates`; `--covariates` alone does not count.
    /// Quantitative traits apply neither correction. Thresholds only tune a
    /// selected correction: an explicit `--firth-*` or `--spa-*` flag for a
    /// correction that does not run is reported as inert.
    #[arg(
        long = "binary-correction", help_heading = TEST_SELECTION,
        value_enum,
        default_value_t = BinaryCorrection::Firth
    )]
    pub binary_correction: BinaryCorrection,
    /// Score p-value below which Firth logistic regression refits a binary
    /// row, in `(0, 1]`.
    ///
    /// Read only when `--binary-correction` is `firth`. To run without Firth,
    /// choose `--binary-correction none` or `spa`; `0` is rejected.
    #[arg(
        long = "firth-threshold", help_heading = TEST_SELECTION,
        default_value_t = embed_defaults::GWAS_FIRTH_THRESHOLD,
        value_parser = validate::parse_firth_threshold
    )]
    pub firth_threshold: f64,
    /// P-value threshold at which SPA correction is attempted, in `(0, 1)`.
    ///
    /// Read only when `--binary-correction` is `spa`. SPA is
    /// attempted when the score `|z|` meets this threshold. If that
    /// correction fails and `score_p_value` is strictly below this threshold,
    /// the row stays `ScoreTest`, the headline is blank, and the score p
    /// stays in `score_p_value`. Equality at the threshold keeps the headline.
    /// Fisher replaces SPA only when both ceilings skip the solver before it
    /// runs.
    #[arg(
        long = "spa-pthresh", help_heading = TEST_SELECTION,
        default_value_t = 0.05,
        value_parser = validate::parse_probability_open_0_1
    )]
    pub spa_pthresh: f64,
    /// Fisher's exact replaces a triggered Firth or SPA correction when the
    /// row's effective minor allele count, `min(ALT, REF)` on the emitted
    /// contingency table (the count `--min-effective-mac-filter` uses), is at
    /// most this and its expected min cell is at most `--fet-max-emcc`. A
    /// row equal to either ceiling takes Fisher's exact. A failed Firth fit
    /// inside both ceilings is relabelled `FisherExact` with Fisher's exact
    /// computed for that row, with or without `--always-fisher-exact`. `0`
    /// disables both. Called min cell count is not part of this decision.
    #[arg(
        long = "fet-max-mac", help_heading = TEST_SELECTION,
        value_name = "N",
        default_value_t = embed_defaults::GWAS_FET_MAX_MAC
    )]
    pub fet_max_mac: u32,
    /// Inclusive expected-min-cell ceiling paired with `--fet-max-mac`.
    /// Expected min cell is `min(cases, controls) * min(ALT alleles, REF
    /// alleles) / genotyped samples`. The check is `numerator <= bound * n`.
    /// An integer bound such as 3 has no rounding, so a row at exactly 3
    /// takes Fisher's exact. A fractional bound rounds `bound * n` once.
    /// `0` disables the route.
    #[arg(
        long = "fet-max-emcc", help_heading = TEST_SELECTION,
        value_name = "X",
        default_value_t = embed_defaults::GWAS_FET_MAX_EMCC,
        value_parser = validate::parse_non_negative_f64
    )]
    pub fet_max_emcc: f64,
    /// Carrier count (hets + alternate homozygotes, not MAC) at or above which
    /// a binary phenotype-major task is one variant. One phenotype in the
    /// block counts carriers in that phenotype's cohort. Two or more share the
    /// block mask: ancestry, or ancestry intersected with covariate-present
    /// rows when covariates are loaded. Variants below the threshold stay in a
    /// contiguous run of at most `selected / (threads * 4)` selected variants,
    /// where `selected` counts the selected variants in the block, and at
    /// least 1. `0` isolates every variant. Quantitative scans ignore
    /// this flag.
    #[arg(long = "common-carrier-threshold", default_value_t = 1000)]
    pub common_carrier_threshold: u64,
    /// MAC threshold for sparse Firth (binary traits)
    #[arg(
        long = "firth-sparse-mac-threshold", help_heading = TEST_SELECTION,
        default_value_t = embed_defaults::GWAS_FIRTH_SPARSE_MAC_THRESHOLD
    )]
    pub firth_sparse_mac_threshold: u64,
    /// Minimum complete samples for a quantitative (sample set, phenotype)
    /// pair, and minimum called samples for a quantitative variant row.
    /// Default 3, matching intercept-only PLINK linear regression: more
    /// samples than the intercept and the genotype. Residual degrees of
    /// freedom of `y ~ Q + g` can still require more. `0` is rejected.
    /// Binary association kernels ignore this flag. The same value is the
    /// LOCO coverage floor for binary and quantitative pairs: a pair with
    /// fewer finite offsets is `loco_skip`. Pass `10` for the previous
    /// hardcoded floor. A quantitative pair below the floor is recorded as
    /// `quantitative_sample_floor` and writes no partition.
    #[arg(
        long = "min-qt-samples", help_heading = ROW_FILTERS,
        value_name = "N",
        default_value_t = embed_defaults::MIN_QT_SAMPLES
    )]
    pub min_qt_samples: u32,
    /// A binary row whose called 2x2 table has a cell below N takes Fisher's
    /// exact test as its headline and skips score, Firth, and SPA. The row is
    /// still emitted. `0` turns this route off. Quantitative traits ignore it.
    #[arg(
        long = "fet-min-cell-count", help_heading = TEST_SELECTION,
        value_name = "N",
        default_value_t = embed_defaults::GWAS_MIN_CELL_COUNT
    )]
    pub fet_min_cell_count: u32,
    /// Fills the companion Fisher's exact p-value in `fe_p_value` on every
    /// score and Firth row. That number does not become the headline. A failed
    /// fit is relabelled `FisherExact` only inside both `--fet-max-mac` and
    /// `--fet-max-emcc`; outside the ceilings, or with either ceiling at `0`,
    /// the reported test stays the one that failed. The written headline stays
    /// blank. Without this flag a failed Firth fit inside the ceilings is still
    /// relabelled, with Fisher's exact computed for that row only. A score
    /// computation error (`score_computation`) is always relabelled
    /// `FisherExact`.
    #[arg(long = "always-fisher-exact", help_heading = TEST_SELECTION)]
    pub always_fisher_exact: bool,
    /// Run the covariate preflight phase before null-model precompute: classify
    /// each (sample_set, phenotype[, chromosome]) covariate-only design for
    /// separation / rank deficiency and skip the unfittable pairs (recording
    /// them as `covariate_preflight_skipped` rather than letting them fail in
    /// precompute). Screening is per phenotype on the fit cohort, for binary
    /// and quantitative traits, and a covariate level seen once is dropped.
    /// Default off → no preflight, behavior unchanged.
    #[arg(long = "covariate-preflight-auto-remediate")]
    pub covariate_preflight_auto_remediate: bool,
    /// Allow samples with a missing covariate row or a non-finite used covariate
    /// value to be dropped from the analysis cohort. Default: error if any sample
    /// in the sample set is incomplete on the used covariates.
    #[arg(long = "allow-missing-covariates")]
    pub allow_missing_covariates: bool,
    /// JSONL sample-set config. Omit to analyze one implicit `all_samples` set.
    #[arg(long = "sample-set-config")]
    pub sample_set_config: Option<String>,
    /// Repeatable cohort file `NAME=PATH` (FAM, column 2, or one id per line).
    /// Omit to analyze one implicit `all_samples` set.
    #[arg(long = "sample-set", value_name = "SAMPLE_SET=PATH", action = clap::ArgAction::Append)]
    pub sample_set: Vec<String>,
    /// Comma-separated covariate columns. Omit to use every column except the
    /// sample-id column and id aliases (`eid`, `person_id`, `FID`, `IID`,
    /// `master_index`, `master_idx`, `sample_id`, `id`, `index`). A
    /// non-numeric column is an error; name the numeric columns here to leave
    /// it out. A name absent from the file, or a sample-id alias, is an error.
    #[arg(short, long = "covariates")]
    pub covariates: Option<String>,
    /// How an existing output partition is handled. Default: `error-if-exists`.
    /// `gwas-conditional` and `gwas-conditional-loci` refuse
    /// `append-skip-existing`: neither has a unit it can skip.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    /// Variant selector input for GWAS. Accepts a file with one variant ID
    /// per line, an inline comma-separated list of variant IDs, an `ld-prune`
    /// output directory, or one `sample_set_id=` partition of that directory.
    #[arg(long = "variant-list", help_heading = ROW_FILTERS, short = 'L', value_name = "FILE_OR_IDS")]
    pub variant_list: Option<String>,
    /// Comma-separated chromosomes to test. Omit to test every chromosome.
    #[arg(long = "target-chromosomes", help_heading = ROW_FILTERS)]
    pub target_chromosomes: Option<String>,
    /// `binary` (values 0, 1, 2; any other value, or 0, 2 and missing cells
    /// together, is an error) or `quantitative`. Omit to detect each
    /// phenotype's type from all of its rows. wgr and gwas apply the same
    /// rule; pass both the same value.
    #[arg(long = "trait-type", short = 'T', value_parser = ["binary", "quantitative"])]
    pub trait_type: Option<String>,
    /// Local directory for staging. Default: `/tmp/empiroar/gwas`.
    #[arg(long = "working-dir", default_value = embed_defaults::GWAS_WORKING_DIR)]
    pub working_dir: String,
    /// Use one test type for a phenotype across sample sets. Default: off.
    #[arg(long = "consistent-test-type-across-sample-sets", help_heading = TEST_SELECTION)]
    pub consistent_test_type_across_sample_sets: bool,
    /// Target side of the consistent-test-type pass: a row in another sample
    /// set is refit with Firth only when its called min cell count is at
    /// least this.
    #[arg(
        long = "consistent-test-type-across-sample-sets-mcc", help_heading = TEST_SELECTION,
        default_value_t = embed_defaults::GWAS_CONSISTENT_TEST_TYPE_MCC
    )]
    pub consistent_test_type_mcc: u32,
    /// Target side of the consistent-test-type pass: a row in another sample
    /// set is refit with Firth only when its effective minor allele count,
    /// `min(ALT, REF)`, is at least this.
    #[arg(
        long = "consistent-test-type-across-sample-sets-mac", help_heading = TEST_SELECTION,
        default_value_t = embed_defaults::GWAS_CONSISTENT_TEST_TYPE_MAC
    )]
    pub consistent_test_type_mac: u32,
    /// Trigger side of the consistent-test-type pass: a row triggers when its
    /// Firth p-value, or its score p-value when Firth did not run, is below
    /// this. Default: `--firth-threshold`.
    #[arg(long = "consistent-test-type-p-threshold", help_heading = TEST_SELECTION)]
    pub consistent_test_type_p_threshold: Option<f64>,
    /// Trigger side of the consistent-test-type pass: a binary row triggers
    /// only when its called min cell count is at least this. Set apart from
    /// `--fet-min-cell-count`, but a row that route sends to Fisher has no score
    /// or Firth p-value, so the bound that applies is the larger of the two.
    /// Read only with `--consistent-test-type-across-sample-sets`.
    #[arg(
        long = "consistent-test-type-trigger-mcc", help_heading = TEST_SELECTION,
        value_name = "N",
        default_value_t = embed_defaults::GWAS_CONSISTENT_TEST_TYPE_TRIGGER_MCC
    )]
    pub consistent_test_type_trigger_mcc: u32,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    #[arg(long = "resource-profile")]
    pub resource_profile: bool,
    #[arg(
        long = "resource-profile-interval",
        default_value_t = embed_defaults::GWAS_RESOURCE_PROFILE_INTERVAL
    )]
    pub resource_profile_interval: f64,
    #[arg(long = "resource-profile-output-timeseries")]
    pub resource_profile_output_timeseries: Option<String>,
    #[arg(
        long = "sample-id-column",
        default_value = embed_defaults::GWAS_SAMPLE_ID_COLUMN
    )]
    pub sample_id_column: String,
    /// Override the parallel compaction worker pool size. Defaults to
    /// `min(--threads, 16)` to keep the per-process pool aligned with GCS
    /// per-bucket QPS limits and tokio mpsc receive contention. Operators on
    /// large boxes can pass a higher value to bypass the cap.
    #[arg(long = "num-compaction-workers")]
    pub num_compaction_workers: Option<usize>,
    /// MAC, MAF, and missingness bounds, evaluated inside each sample set.
    #[command(flatten)]
    pub variant_qc: VariantQcThresholdArgs,
    /// Row-level minimum effective MAC filter applied to emitted GWAS rows.
    /// Omitted on the CLI defaults to [`embed_defaults::GWAS_MIN_EFFECTIVE_MAC_FILTER`];
    /// pass `0` to disable the lower bound.
    #[arg(long = "min-effective-mac-filter", help_heading = ROW_FILTERS)]
    pub min_effective_mac_filter: Option<u32>,
    /// Row-level maximum effective MAC filter applied to emitted GWAS rows.
    #[arg(long = "max-effective-mac-filter", help_heading = ROW_FILTERS)]
    pub max_effective_mac_filter: Option<u32>,
    /// Skip a binary phenotype in a sample set when its analyzed case count is
    /// below this value. Quantitative phenotypes are not gated. Combining this
    /// flag with `--trait-type quantitative` is an error. `0` skips nothing
    /// and still marks the gate active. Omitting the flag, or an override of
    /// `0`, disables that side.
    #[arg(long = "min-case-count", help_heading = ROW_FILTERS, value_name = "N")]
    pub min_case_count: Option<u32>,
    /// Per-sample-set case-count threshold. Repeatable. Format: SAMPLE_SET=VALUE.
    /// Overrides `--min-case-count` for that sample set, including a value of 0
    /// which disables the gate for that sample set. Last duplicate wins.
    #[arg(long = "min-case-count-override", help_heading = ROW_FILTERS, value_name = "SAMPLE_SET=VALUE", action = clap::ArgAction::Append)]
    pub min_case_count_override: Vec<String>,
    /// Skip a binary phenotype in a sample set when its analyzed control count
    /// is below this value. Quantitative phenotypes are not gated. Combining
    /// this flag with `--trait-type quantitative` is an error. `0` skips
    /// nothing and still marks the gate active. Omitting the flag, or an
    /// override of `0`, disables that side. The predicate matches
    /// `--min-case-count`.
    #[arg(long = "min-control-count", help_heading = ROW_FILTERS, value_name = "N")]
    pub min_control_count: Option<u32>,
    /// Per-sample-set control-count threshold. Repeatable. Format: SAMPLE_SET=VALUE.
    /// Overrides `--min-control-count` for that sample set, including a value
    /// of 0 which disables the control gate for that sample set. Last
    /// duplicate wins.
    #[arg(long = "min-control-count-override", help_heading = ROW_FILTERS, value_name = "SAMPLE_SET=VALUE", action = clap::ArgAction::Append)]
    pub min_control_count_override: Vec<String>,
    /// Per-sample-set overrides of the variant-QC bounds and `--variant-list`.
    #[command(flatten)]
    pub variant_qc_overrides: SampleSetQcOverrideArgs,
    /// If set, run streaming IVW meta-analysis across the configured sample
    /// sets and write meta Parquet to this directory. The meta output is
    /// independent of `--output` and partitioned by `phenotype_id` and
    /// `chrom`. Requires the run to have at least 1 sample set.
    #[arg(long = "meta-output-dir")]
    pub meta_output_dir: Option<String>,
    /// Meta aggregator method id (e.g. `IVW_FE`, `IVW_RE_DL`).
    /// Unknown ids are rejected at startup.
    #[arg(long = "meta-method", default_value = "IVW_FE")]
    pub meta_method: String,
    /// Minimum number of cohorts a variant must contribute to before a meta
    /// row is emitted. Minimum 1. Defaults to 2.
    #[arg(
        long = "meta-min-cohorts",
        default_value_t = 2,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..)
    )]
    pub meta_min_cohorts: usize,
    /// Require every cohort to contribute a usable beta/SE pair before a
    /// meta row is emitted.
    #[arg(long = "meta-require-all-cohorts")]
    pub meta_require_all_cohorts: bool,
    /// Minimum `min_cell_count` for a cohort row to enter the meta pool.
    /// Applies to every regression type, including quantitative rows. `0`
    /// admits every row. A row below the threshold is absent from the pool,
    /// the cohort list, and `meta_mcc`.
    #[arg(long = "meta-min-cohort-mcc", default_value_t = 5)]
    pub meta_min_cohort_mcc: u32,
    /// Minimum `min_cell_count` for an otherwise poolable cohort row to
    /// enter the inline meta pool. Inclusive: a row with
    /// `min_cell_count >= N` passes this gate. `0` (the default) admits
    /// every non-negative cell count. This is not `--fet-min-cell-count`, which
    /// routes a variant before a GWAS row exists.
    #[arg(long = "meta-min-mcc", default_value_t = 0)]
    pub meta_min_mcc: u32,
    /// Minimum minor allele count for an otherwise poolable cohort row to
    /// enter the inline meta pool. MAC is `min(n_alt_alleles, n_ref_alleles)`.
    /// Inclusive: a row with MAC `>= N` passes. `0` disables the gate. The
    /// default is `100`. This is not `--min-mac`, which drops a
    /// variant before a GWAS row exists.
    #[arg(long = "meta-min-mac", default_value_t = 100)]
    pub meta_min_mac: u32,
    /// Which GWAS tests may enter the inline meta pool. Comma-separated.
    /// The default pools score, SPA, Firth, logistic, and linear rows, and
    /// leaves Fisher's exact out. A Fisher's exact beta is a log odds ratio
    /// and its standard error is filled in afterwards, so it is not the same
    /// kind of estimate as those regressions. Add `FisherExact` to this list
    /// to pool those rows. `None` means no regression was run. A computed
    /// result is never a blank cell, so the unrecognized count stays zero.
    /// Naming `None` admits a computed `None` row only when it also has a
    /// finite beta and a finite positive SE. No usable SE is
    /// `n_dropped_no_usable_se`. No finite beta is not pooled and increments
    /// no drop counter. The default excludes it. A name that is not a
    /// regression type stops the run at startup and prints the names it
    /// does know.
    #[arg(
        long = "meta-regression-types",
        default_value = embed_defaults::META_REGRESSION_TYPES
    )]
    pub meta_regression_types: String,
    /// Override the parallel compaction worker pool size for the meta sink.
    /// Defaults to 2 workers, mirroring the GWAS staging repository contract
    /// while keeping per-chromosome compaction cheap relative to the GWAS
    /// pool. Operators with very large meta runs can raise this.
    #[arg(long = "meta-compaction-workers", default_value_t = 2)]
    pub meta_compaction_workers: usize,
    /// Condition the association tests on one or more fixed variants by
    /// injecting each variant's per-sample ALT dosage as an additional
    /// covariate column. Repeatable and/or comma-separated variant IDs
    /// (`chr:pos:ref:alt`, e.g. `chr1:100:A:T,chr1:10002:C:T`). Variants may
    /// span multiple chromosomes. Every variant must exist in
    /// `--genetic-data`; a missing variant is a hard error. Unlike
    /// `gwas-conditional`, no lead is selected automatically: the tests are
    /// conditioned on exactly the variants provided.
    #[arg(long = "variant-covariates", value_name = "VARIANT_IDS", action = clap::ArgAction::Append)]
    pub variant_covariates: Vec<String>,
    /// Columns to write, comma-separated. Omit to write every column. Partition
    /// keys (`sample_set_id`, `phenotype_id`, `chrom`) are always implied by the
    /// path. `genetic_entity_id`, `position`, `regression_type`, `effect_allele`,
    /// `other_allele`, `p_value`, `error_kind`, `beta`, and `standard_error` are
    /// required unless `--output-schema-allow-partial` is also set.
    #[arg(long = "output-schema", value_delimiter = ',')]
    pub output_schema: Option<Vec<String>>,
    /// Allow `--output-schema` to omit the columns a later reader needs to
    /// interpret a p-value. Identity columns stay required. A file written
    /// this way can carry a p-value with no test, allele, or effect.
    #[arg(long = "output-schema-allow-partial")]
    pub output_schema_allow_partial: bool,
    /// Canonical field names present on the command line. Not a clap parameter.
    ///
    /// Filled by [`Self::set_occurrences`] from `gwas_occurrences` before
    /// `gwas::run`. Empty for a constructed `GwasArgs` (tests,
    /// `with_required_paths`) that never saw `ArgMatches`. Python's
    /// `tool_dispatch` writes `GwasConfig::explicit_parameters()` here after
    /// `into_args()`, which projects values only. [`PartialEq`] ignores this
    /// field so the generated clap round-trip stays green.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`; the
    /// report still records `num_threads`.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config. CLI parses leave
    /// it false. [`PartialEq`] ignores it, with the occurrence fields.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "gwas")]
impl PartialEq for GwasArgs {
    fn eq(&self, other: &Self) -> bool {
        self.genetic_data == other.genetic_data
            && self.phenotype_data == other.phenotype_data
            && self.covariate_data == other.covariate_data
            && self.output == other.output
            && self.phenotype_list == other.phenotype_list
            && self.phenotypes == other.phenotypes
            && self.block_size == other.block_size
            && self.prefetch_depth == other.prefetch_depth
            && self.prefetch_read_concurrency == other.prefetch_read_concurrency
            && self.phenotype_batch_size == other.phenotype_batch_size
            && self.memory_budget == other.memory_budget
            && self.loco_root == other.loco_root
            && self.loco_root_override == other.loco_root_override
            && self.allow_missing_loco_offsets == other.allow_missing_loco_offsets
            && self.binary_correction == other.binary_correction
            && self.firth_threshold == other.firth_threshold
            && self.spa_pthresh == other.spa_pthresh
            && self.fet_max_mac == other.fet_max_mac
            && self.fet_max_emcc.to_bits() == other.fet_max_emcc.to_bits()
            && self.common_carrier_threshold == other.common_carrier_threshold
            && self.firth_sparse_mac_threshold == other.firth_sparse_mac_threshold
            && self.fet_min_cell_count == other.fet_min_cell_count
            && self.min_qt_samples == other.min_qt_samples
            && self.always_fisher_exact == other.always_fisher_exact
            && self.covariate_preflight_auto_remediate == other.covariate_preflight_auto_remediate
            && self.allow_missing_covariates == other.allow_missing_covariates
            && self.sample_set_config == other.sample_set_config
            && self.sample_set == other.sample_set
            && self.covariates == other.covariates
            && self.write_mode == other.write_mode
            && self.variant_list == other.variant_list
            && self.target_chromosomes == other.target_chromosomes
            && self.trait_type == other.trait_type
            && self.working_dir == other.working_dir
            && self.consistent_test_type_across_sample_sets
                == other.consistent_test_type_across_sample_sets
            && self.consistent_test_type_mcc == other.consistent_test_type_mcc
            && self.consistent_test_type_mac == other.consistent_test_type_mac
            && self.consistent_test_type_p_threshold == other.consistent_test_type_p_threshold
            && self.consistent_test_type_trigger_mcc == other.consistent_test_type_trigger_mcc
            && self.annotations == other.annotations
            && self.resource_profile == other.resource_profile
            && self.resource_profile_interval == other.resource_profile_interval
            && self.resource_profile_output_timeseries == other.resource_profile_output_timeseries
            && self.sample_id_column == other.sample_id_column
            && self.num_compaction_workers == other.num_compaction_workers
            && self.variant_qc == other.variant_qc
            && self.min_effective_mac_filter == other.min_effective_mac_filter
            && self.max_effective_mac_filter == other.max_effective_mac_filter
            && self.min_case_count == other.min_case_count
            && self.min_case_count_override == other.min_case_count_override
            && self.min_control_count == other.min_control_count
            && self.min_control_count_override == other.min_control_count_override
            && self.variant_qc_overrides == other.variant_qc_overrides
            && self.meta_output_dir == other.meta_output_dir
            && self.meta_method == other.meta_method
            && self.meta_min_cohorts == other.meta_min_cohorts
            && self.meta_min_cohort_mcc == other.meta_min_cohort_mcc
            && self.meta_min_mcc == other.meta_min_mcc
            && self.meta_min_mac == other.meta_min_mac
            && self.meta_regression_types == other.meta_regression_types
            && self.meta_require_all_cohorts == other.meta_require_all_cohorts
            && self.meta_compaction_workers == other.meta_compaction_workers
            && self.variant_covariates == other.variant_covariates
            && self.output_schema == other.output_schema
            && self.output_schema_allow_partial == other.output_schema_allow_partial
    }
}

/// Arguments for stepwise conditional analysis. Reuses every GWAS argument
/// (genetic data, phenotype, covariates, QC, trait type, etc.) and adds the
/// region definition plus stepwise stop/emission controls.
#[cfg(feature = "gwas")]
#[derive(Args, Debug, Clone)]
pub struct GwasConditionalArgs {
    #[command(flatten)]
    pub gwas: GwasArgs,
    /// Explicit analysis region(s), comma-separated `chr:start-end`. May be
    /// combined with `--anchor-variant`.
    #[arg(long = "region")]
    pub region: Option<String>,
    /// Anchor/seed variant(s) (`chr:pos:ref:alt`), comma-separated. Each is
    /// expanded to a window of `--flank-bp` on each side.
    #[arg(long = "anchor-variant")]
    pub anchor_variant: Option<String>,
    /// Flanking window size (base pairs) applied on each side of every anchor
    /// variant.
    #[arg(long = "flank-bp", default_value_t = 250_000)]
    pub flank_bp: u32,
    /// Stop conditioning once the round's lead p-value exceeds this threshold.
    #[arg(long = "p-stop-threshold", default_value_t = 5e-8)]
    pub p_stop_threshold: f64,
    /// Maximum number of conditioning rounds per region (round 0 included).
    #[arg(long = "max-rounds", default_value_t = 10)]
    pub max_rounds: usize,
    /// Emit the full per-round region GWAS statistics labeled by round and
    /// index variant.
    #[arg(long = "emit-per-round")]
    pub emit_per_round: bool,
    /// Emit the full per-round region GWAS statistics as a single flat Parquet
    /// file keyed by a `condition_num` column (one row group per round, not a
    /// directory partition), written alongside the summary. Independent of
    /// `--emit-per-round`.
    #[arg(long = "emit-per-round-parquet")]
    pub emit_per_round_parquet: bool,
    /// Label every region variant with its LD r2 to the round's lead.
    #[arg(long = "label-ld")]
    pub label_ld: bool,
    /// Optional gene/region label used in output file names.
    #[arg(long = "region-label")]
    pub region_label: Option<String>,
    /// Variants of interest (`chr:pos:ref:alt`), comma-separated. These are
    /// tracked and marked in the stepwise summary alongside the selected leads
    /// so their per-round p-value decay and LD `R2` to each round's lead can be
    /// inspected (e.g. a high-impact coding variant that sits just below a
    /// nearby non-coding lead). They are never auto-conditioned unless
    /// independently selected as a lead.
    #[arg(long = "variants-of-interest")]
    pub variants_of_interest: Option<String>,
    /// Canonical field names present on this command, including the flattened
    /// `gwas` flags. Not a clap parameter.
    ///
    /// Filled by [`Self::set_occurrences`] from the `gwas-conditional`
    /// subcommand matches before `run_conditional`. Empty for a constructed
    /// value (tests, the Python bridge before dispatch copies the sets).
    /// [`PartialEq`] ignores this field and the two beside it so the generated
    /// clap round-trip stays green.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config. CLI parses leave
    /// it false.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "gwas")]
impl PartialEq for GwasConditionalArgs {
    fn eq(&self, other: &Self) -> bool {
        self.gwas == other.gwas
            && self.region == other.region
            && self.anchor_variant == other.anchor_variant
            && self.flank_bp == other.flank_bp
            && self.p_stop_threshold == other.p_stop_threshold
            && self.max_rounds == other.max_rounds
            && self.emit_per_round == other.emit_per_round
            && self.emit_per_round_parquet == other.emit_per_round_parquet
            && self.label_ld == other.label_ld
            && self.region_label == other.region_label
            && self.variants_of_interest == other.variants_of_interest
    }
}

#[cfg(feature = "gwas")]
impl GwasConditionalArgs {
    /// Copy the occurrence set onto these args. `matches` is the
    /// `gwas-conditional` subcommand's `ArgMatches`, not the top-level parse.
    /// Flattened `gwas` ids live on that same matches object.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = gwas_family_occurrences(matches, CONDITIONAL_FIELD_IDS);
        self.gwas.occurrences.clone_from(&self.occurrences);
        self.threads_explicit = threads_explicit;
        self.gwas.threads_explicit = threads_explicit;
    }
}

/// Clap ids of the fields `GwasConditionalArgs` adds on top of `GwasArgs`.
#[cfg(feature = "gwas")]
const CONDITIONAL_FIELD_IDS: &[&str] = &[
    "region",
    "anchor_variant",
    "flank_bp",
    "p_stop_threshold",
    "max_rounds",
    "emit_per_round",
    "emit_per_round_parquet",
    "label_ld",
    "region_label",
    "variants_of_interest",
];

/// Clap ids of the fields `GwasConditionalLociArgs` adds on top of `GwasArgs`.
#[cfg(feature = "gwas")]
const CONDITIONAL_LOCI_FIELD_IDS: &[&str] = &[
    "gwas_output",
    "locus_strategy",
    "buffer_bp",
    "extend_gap_bp",
    "max_locus_span_bp",
    "locus_p_threshold",
    "p_stop_threshold",
    "max_rounds",
    "label_ld",
    "region_label",
];

/// `gwas_occurrences` plus the extra ids this command owns.
///
/// `gwas-conditional` and `gwas-conditional-loci` are not TOOLS rows, so
/// codegen emits no extractor for them. The flattened GWAS flags use the
/// generated extractor; the extra ids use the same command-line predicate.
#[cfg(feature = "gwas")]
fn gwas_family_occurrences(
    matches: &clap::ArgMatches,
    extra: &[&str],
) -> std::collections::BTreeSet<String> {
    let mut set: std::collections::BTreeSet<String> = crate::cli::argv::gwas_occurrences(matches)
        .into_iter()
        .map(str::to_string)
        .collect();
    for id in extra {
        if crate::cli::argv::command_line_occurrence(matches, id) {
            set.insert((*id).to_string());
        }
    }
    set
}

/// Arguments for genome-wide stepwise conditional loci analysis. Reuses every
/// GWAS argument (genetic data, phenotype, covariates, QC, trait type, etc.)
/// and adds the discovery source plus locus-shaping and stepwise controls.
///
/// Discovers independent association loci from an existing GWAS Parquet output
/// (per chromosome, for one sample-set/phenotype target), then runs the
/// stepwise-conditional decomposition inside each locus. Requires exactly one
/// phenotype and one sample set (same contract as `gwas-conditional`).
#[cfg(feature = "gwas")]
#[derive(Args, Debug, Clone)]
pub struct GwasConditionalLociArgs {
    #[command(flatten)]
    pub gwas: GwasArgs,
    /// Existing GWAS Parquet output root used for locus discovery. Local path
    /// or `gs://`. Must contain the target
    /// `sample_set_id=*/phenotype_id=*/chrom=*/*.parquet` partitions.
    #[arg(long = "gwas-output")]
    pub gwas_output: String,
    /// Locus-shaping strategy: `fixed-merge` (fixed +/- buffer window per lead,
    /// then interval-merge overlaps) or `adaptive` (fixed window as a floor,
    /// then grow outward while contiguous significant signal remains near a
    /// boundary; captures very broad peaks as single large loci).
    #[arg(long = "locus-strategy", default_value = "fixed-merge", value_parser = ["fixed-merge", "adaptive"])]
    pub locus_strategy: String,
    /// Half-window (base pairs) opened on each side of a discovered lead.
    #[arg(long = "buffer-bp", default_value_t = 500_000)]
    pub buffer_bp: u32,
    /// Adaptive only: keep extending a locus boundary while a significant
    /// variant lies within this gap (base pairs) of it.
    #[arg(long = "extend-gap-bp", default_value_t = 500_000)]
    pub extend_gap_bp: u32,
    /// Adaptive only: hard cap on total locus span (base pairs), bounding the
    /// cost of conditioning a very broad peak.
    #[arg(long = "max-locus-span-bp", default_value_t = 10_000_000)]
    pub max_locus_span_bp: u32,
    /// Keep variants with `p_value <= locus_p_threshold` during discovery.
    #[arg(long = "locus-p-threshold", default_value_t = 5e-8)]
    pub locus_p_threshold: f64,
    /// Stop conditioning once a locus round's lead p-value exceeds this
    /// threshold.
    #[arg(long = "p-stop-threshold", default_value_t = 5e-8)]
    pub p_stop_threshold: f64,
    /// Maximum number of conditioning rounds per locus (round 0 included).
    #[arg(long = "max-rounds", default_value_t = 10)]
    pub max_rounds: usize,
    /// Label every locus variant with its LD `r2` to the round's lead.
    #[arg(long = "label-ld")]
    pub label_ld: bool,
    /// Optional label prefixed onto every `locus_id` and used in output names.
    #[arg(long = "region-label")]
    pub region_label: Option<String>,
    /// Canonical field names present on this command, including the flattened
    /// `gwas` flags. Not a clap parameter. See [`GwasConditionalArgs::occurrences`].
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "gwas")]
impl PartialEq for GwasConditionalLociArgs {
    fn eq(&self, other: &Self) -> bool {
        self.gwas == other.gwas
            && self.gwas_output == other.gwas_output
            && self.locus_strategy == other.locus_strategy
            && self.buffer_bp == other.buffer_bp
            && self.extend_gap_bp == other.extend_gap_bp
            && self.max_locus_span_bp == other.max_locus_span_bp
            && self.locus_p_threshold == other.locus_p_threshold
            && self.p_stop_threshold == other.p_stop_threshold
            && self.max_rounds == other.max_rounds
            && self.label_ld == other.label_ld
            && self.region_label == other.region_label
    }
}

#[cfg(feature = "gwas")]
impl GwasConditionalLociArgs {
    /// Copy the occurrence set onto these args. `matches` is the
    /// `gwas-conditional-loci` subcommand's `ArgMatches`.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = gwas_family_occurrences(matches, CONDITIONAL_LOCI_FIELD_IDS);
        self.gwas.occurrences.clone_from(&self.occurrences);
        self.threads_explicit = threads_explicit;
        self.gwas.threads_explicit = threads_explicit;
    }
}

#[cfg(feature = "gwas")]
impl GwasArgs {
    /// GWAS flags set to the same values clap applies when only `--genetic-data`,
    /// `--phenotype-data`, and `--output` are provided (embed / Python path).
    pub fn with_required_paths(
        genetic_data: impl Into<String>,
        phenotype_data: impl Into<String>,
        output: impl Into<String>,
    ) -> Self {
        Self {
            genetic_data: genetic_data.into(),
            phenotype_data: phenotype_data.into(),
            covariate_data: None,
            output: output.into(),
            phenotype_list: None,
            phenotypes: None,
            block_size: embed_defaults::GWAS_BLOCK_SIZE,
            prefetch_depth: 0,
            prefetch_read_concurrency: 0,
            phenotype_batch_size: None,
            memory_budget: None,
            loco_root: None,
            loco_root_override: Vec::new(),
            allow_missing_loco_offsets: false,
            binary_correction: BinaryCorrection::Firth,
            firth_threshold: embed_defaults::GWAS_FIRTH_THRESHOLD,
            spa_pthresh: 0.05,
            fet_max_mac: embed_defaults::GWAS_FET_MAX_MAC,
            fet_max_emcc: embed_defaults::GWAS_FET_MAX_EMCC,
            common_carrier_threshold: 1000,
            firth_sparse_mac_threshold: embed_defaults::GWAS_FIRTH_SPARSE_MAC_THRESHOLD,
            fet_min_cell_count: embed_defaults::GWAS_MIN_CELL_COUNT,
            min_qt_samples: embed_defaults::MIN_QT_SAMPLES,
            always_fisher_exact: false,
            covariate_preflight_auto_remediate: false,
            allow_missing_covariates: false,
            sample_set_config: None,
            sample_set: Vec::new(),
            covariates: None,
            write_mode: WriteMode::default(),
            variant_list: None,
            target_chromosomes: None,
            trait_type: None,
            working_dir: embed_defaults::GWAS_WORKING_DIR.to_string(),
            consistent_test_type_across_sample_sets: false,
            consistent_test_type_mcc: embed_defaults::GWAS_CONSISTENT_TEST_TYPE_MCC,
            consistent_test_type_mac: embed_defaults::GWAS_CONSISTENT_TEST_TYPE_MAC,
            consistent_test_type_p_threshold: None,
            consistent_test_type_trigger_mcc: embed_defaults::GWAS_CONSISTENT_TEST_TYPE_TRIGGER_MCC,
            annotations: RunAnnotationArgs::default(),
            resource_profile: false,
            resource_profile_interval: embed_defaults::GWAS_RESOURCE_PROFILE_INTERVAL,
            resource_profile_output_timeseries: None,
            sample_id_column: embed_defaults::GWAS_SAMPLE_ID_COLUMN.to_string(),
            num_compaction_workers: None,
            variant_qc: VariantQcThresholdArgs::default(),
            min_effective_mac_filter: None,
            max_effective_mac_filter: None,
            min_case_count: None,
            min_case_count_override: Vec::new(),
            min_control_count: None,
            min_control_count_override: Vec::new(),
            variant_qc_overrides: SampleSetQcOverrideArgs::default(),
            meta_output_dir: None,
            meta_method: "IVW_FE".to_string(),
            meta_min_cohorts: 2,
            meta_min_cohort_mcc: 5,
            meta_min_mcc: 0,
            meta_min_mac: 100,
            meta_regression_types: embed_defaults::META_REGRESSION_TYPES.to_string(),
            meta_require_all_cohorts: false,
            meta_compaction_workers: 2,
            variant_covariates: Vec::new(),
            output_schema: None,
            output_schema_allow_partial: false,
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        }
    }

    /// Copy the occurrence set onto these args. `matches` is the `gwas`
    /// subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::gwas_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

/// `--binary-correction`. Mirrors `empiroar_gwas::binary_correction::BinaryCorrection`.
#[cfg(feature = "gwas")]
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BinaryCorrection {
    #[default]
    Firth,
    Spa,
    None,
}

/// Input format for `convert`. `Plink` (the default) reads a BED/BIM/FAM
/// triplet; `Roar` reads an existing `.roar` dataset (use it to
/// re-emit with a different layout via `--optimize-layout`, or simply to
/// rewrite without layout changes via `--optimize-layout=false`); `Vcf` reads
/// one or more VCF/BCF shards of a single cohort via `--vcf` / `--vcf-glob`;
/// `Trees` reads an msprime/tskit tree sequence via `--trees`.
///
/// `Trees` is deliberately **not** feature-gated even though the ingest behind it
/// is (`empiroar-convert/trees`, off by default so the shipped binary carries no
/// tskit). A variant that came and went with a feature would make the generated
/// CLI surface -- the PyO3 configs, the `.pyi` stubs and the argv renderers --
/// depend on which features the generating build enabled, so
/// `cargo xtask codegen --check` would pass or fail by build configuration. A
/// build without the reader accepts the value and refuses the run by name, which
/// is a better answer than an unknown-value parse error either way.
#[cfg(feature = "convert")]
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default)]
#[clap(rename_all = "lowercase")]
pub enum InputFormat {
    #[default]
    Plink,
    Roar,
    Vcf,
    Bgen,
    Pgen,
    Trees,
}

/// Output format for `convert`. `Roar` (the default) ingests into a `.roar`
/// dataset and is the only value for which `--from` is meaningful. Every other
/// value is an *export*: it reads the `.roar` dataset at `--input` and writes the
/// named format.
///
/// `Tsv` is not an interchange container like the other three. It is an
/// inspection view — one line per (variant, sample) as
/// `genomic_entity_id`/`sample_id`/`gt` — for eyeballing the carriers of a
/// handful of sites, and nothing reads it back into a dataset. Because its row
/// count is `variants * samples` it is bounded to fewer than 20 selected
/// variants and writes to a local path only.
#[cfg(feature = "convert")]
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default)]
#[clap(rename_all = "lowercase")]
pub enum OutputFormat {
    #[default]
    Roar,
    Plink,
    Vcf,
    Bgen,
    Pgen,
    Tsv,
}

/// Arguments for the offline `empiroar meta` replay command, which aggregates
/// existing GWAS Parquet output into a meta-analysis dataset.
#[cfg(feature = "gwas")]
#[derive(Args, Debug, Clone)]
pub struct MetaArgs {
    /// GWAS output root: contains `sample_set_id=*/chrom=*/phenotype_id=*/*.parquet`
    /// produced by a prior `empiroar gwas` invocation. Local path or `gs://`.
    #[arg(long = "gwas-output")]
    pub gwas_output: String,
    /// Meta output root (mirrors `--output` on `gwas`). Partitioned by
    /// `(phenotype_id, chrom)` to match the inline path.
    #[arg(short, long)]
    pub output: String,
    /// Cohorts to pool, in `direction` slot order. When omitted, slots are the
    /// discovered `sample_set_id` partitions in alphabetical order. A listed
    /// id with no partition keeps its slot, is logged, and is recorded in the
    /// sidecar `warnings`. The run fails when the list is empty, repeats an id,
    /// every listed id is absent, or no listed id has a replay parquet, and
    /// under `--require-all-cohorts` when any listed id has no partition for
    /// the selection. Comma-separated. Replay
    /// does not read GWAS sidecars for this order.
    #[arg(long = "cohorts", value_delimiter = ',')]
    pub cohorts: Option<Vec<String>>,
    /// Aggregator method id (e.g. `IVW_FE`, `IVW_RE_DL`). Looked up in the meta method
    /// descriptor table; unknown ids are a startup error.
    #[arg(long = "meta-method", default_value = "IVW_FE")]
    pub meta_method: String,
    /// Minimum contributing cohorts before a meta row is emitted. Minimum 1.
    /// Default: 2.
    #[arg(
        long = "min-cohorts",
        default_value_t = 2,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..)
    )]
    pub min_cohorts: usize,
    /// Require every configured cohort to contribute before a row is emitted.
    /// A `--cohorts` id with no GWAS partition fails the run: that id cannot
    /// contribute. Default: off.
    #[arg(long = "require-all-cohorts")]
    pub require_all_cohorts: bool,
    /// Minimum `min_cell_count` for a cohort row to enter the pool. Applies
    /// to every regression type, including quantitative rows. `0` admits
    /// every row.
    #[arg(long = "min-cohort-mcc", default_value_t = 5)]
    pub min_cohort_mcc: u32,
    /// Minimum `min_cell_count` for an otherwise poolable cohort row to
    /// enter the pool. Inclusive: a row with `min_cell_count >= N` passes
    /// this gate. `0` (the default) admits every non-negative cell count.
    /// This is not `--min-cohort-mcc`, which excludes a row before it is
    /// classified as poolable.
    #[arg(long = "min-mcc", default_value_t = 0)]
    pub min_mcc: u32,
    /// Minimum minor allele count for an otherwise poolable cohort row to
    /// enter the pool. MAC is `min(n_alt_alleles, n_ref_alleles)`. Inclusive:
    /// a row with MAC `>= N` passes. `0` disables the gate. The default is
    /// `100`.
    #[arg(long = "min-mac", default_value_t = 100)]
    pub min_mac: u32,
    /// Which GWAS tests may enter the pool. Comma-separated. The default
    /// pools score, SPA, Firth, logistic, and linear rows, and leaves
    /// Fisher's exact out. A Fisher's exact beta is a log odds ratio and
    /// its standard error is filled in afterwards, so it is not the same
    /// kind of estimate as those regressions. Add `FisherExact` to this list
    /// to pool those rows. `None` is a known label for a blank or unknown
    /// replay cell. The default excludes it. Naming `None` pools that row
    /// when it has a finite beta and a finite positive SE. A row that clears
    /// the earlier gates but has no usable SE is counted in
    /// `n_dropped_no_usable_se` and is not pooled. A row that clears those
    /// gates but has no finite beta is not pooled and increments no drop
    /// counter. A name that is not a
    /// regression type stops the run at startup and prints the names it
    /// does know.
    #[arg(
        long = "regression-types",
        default_value = embed_defaults::META_REGRESSION_TYPES
    )]
    pub regression_types: String,
    /// Pool a GWAS file that wrote neither `p_value` nor `error_kind`.
    /// Without this flag, replay refuses that file: a salvage beta would
    /// enter the pool as a finished headline. A file that kept either column
    /// is read as usual.
    #[arg(long = "allow-missing-headline-columns")]
    pub allow_missing_headline_columns: bool,
    /// Parallel per-chromosome compaction workers. Omit for `min(8, threads)`
    /// (`ReplaySchedule::from_threads`); an explicit value wins, including `2`.
    #[arg(long = "compaction-workers", default_value_t = 2)]
    pub compaction_workers: usize,
    /// Comma-separated chromosomes to replay. Omit to replay every chromosome.
    #[arg(long = "target-chromosomes")]
    pub target_chromosomes: Option<String>,
    /// Comma-separated phenotype ids. Omit to replay every phenotype.
    #[arg(long = "phenotypes")]
    pub phenotypes: Option<String>,
    /// Phenotype ids to replay, one per line. A non-empty `--phenotypes` wins.
    #[arg(long = "phenotype-list", short = 'P')]
    pub phenotype_list: Option<String>,
    /// Local directory for pre-compaction parquet. Default: `/tmp/empiroar/meta`.
    #[arg(long = "working-dir", default_value = "/tmp/empiroar/meta")]
    pub working_dir: String,
    /// How an existing output partition is handled. Default: `error-if-exists`.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Sample resident-memory / CPU during the run and record the summary in
    /// run metadata. Default: off.
    #[arg(long = "resource-profile")]
    pub resource_profile: bool,
    /// Resource profiling sample interval (seconds). Default: 10.
    #[arg(long = "resource-profile-interval", default_value_t = 10.0)]
    pub resource_profile_interval: f64,
    /// Path for the resource-profile time series (parquet).
    #[arg(long = "resource-profile-output-timeseries")]
    pub resource_profile_output_timeseries: Option<String>,
    /// Canonical field names present on the command line. Not a clap parameter.
    ///
    /// Filled by [`Self::set_occurrences`] from `meta_occurrences` before
    /// `meta::run`. Empty for a constructed `MetaArgs`. Python's dispatch
    /// writes `MetaConfig::explicit_parameters()` here after `into_args()`.
    /// [`PartialEq`] ignores this field and the two beside it.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "gwas")]
impl PartialEq for MetaArgs {
    fn eq(&self, other: &Self) -> bool {
        self.gwas_output == other.gwas_output
            && self.output == other.output
            && self.cohorts == other.cohorts
            && self.meta_method == other.meta_method
            && self.min_cohorts == other.min_cohorts
            && self.min_cohort_mcc == other.min_cohort_mcc
            && self.min_mcc == other.min_mcc
            && self.min_mac == other.min_mac
            && self.regression_types == other.regression_types
            && self.require_all_cohorts == other.require_all_cohorts
            && self.allow_missing_headline_columns == other.allow_missing_headline_columns
            && self.compaction_workers == other.compaction_workers
            && self.target_chromosomes == other.target_chromosomes
            && self.phenotypes == other.phenotypes
            && self.phenotype_list == other.phenotype_list
            && self.working_dir == other.working_dir
            && self.write_mode == other.write_mode
            && self.annotations == other.annotations
            && self.resource_profile == other.resource_profile
            && self.resource_profile_interval == other.resource_profile_interval
            && self.resource_profile_output_timeseries == other.resource_profile_output_timeseries
    }
}

#[cfg(feature = "gwas")]
impl MetaArgs {
    /// Copy the occurrence set onto these args. `matches` is the `meta`
    /// subcommand's `ArgMatches`.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::meta_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

#[cfg(feature = "convert")]
#[derive(Args, Debug, Clone)]
pub struct ConvertArgs {
    /// Output format. Defaults to roar (ingest). Use plink to write the dataset
    /// at --input to a PLINK1 bed/bim/fam triplet, vcf to write it to VCF/BCF --
    /// the container follows the --output extension (`.vcf`, `.vcf.gz`, `.bcf`)
    /// -- bgen to write a layout-2 BGEN, pgen to write a PLINK 2 fileset (--output
    /// names the *prefix*: `X` produces `X.pgen`, `X.pvar` and `X.psam`), or tsv to
    /// write a local long-format
    /// genomic_entity_id/sample_id/gt inspection table (fewer than 20 variants;
    /// pair with --variant-list).
    #[arg(long = "to", value_enum, default_value_t = OutputFormat::Roar)]
    pub to: OutputFormat,
    /// Input format: `plink` (default), `roar`, `vcf`, `bgen`, `pgen`, or
    /// `trees`. `--from trees` needs the `trees` feature.
    #[arg(long = "from", value_enum, default_value_t = InputFormat::Plink)]
    pub from: InputFormat,
    /// Existing Roar dataset for `--from roar` and for every `--to` export.
    ///
    /// With `--concat-samples`, this path is the first cohort. Additional
    /// cohorts are named only by `--concat-samples`; `--input` stays singular
    /// so existing callers are unchanged.
    #[arg(short, long = "input")]
    pub input: Option<String>,
    /// Additional cohorts to concatenate on the sample axis.
    ///
    /// Valid for `--from roar --to roar` (each path is a roar dataset) and
    /// `--from bgen --to roar` (each path is one BGEN sample set, not a shard
    /// of `--bgen`). The ordered cohort list is `--input` or `--bgen` (when
    /// present) followed by each `--concat-samples` path in flag order. Sample
    /// ids must be disjoint. At least two paths are required. Without
    /// `--concat-outer`, every cohort must share the same variant rows.
    #[arg(long = "concat-samples", value_name = "PATH", action = clap::ArgAction::Append)]
    pub concat_samples: Vec<String>,
    /// Full outer join of variant sites during `--concat-samples`.
    ///
    /// A site present in only some cohorts is kept. Every sample from a cohort
    /// that lacks that site, including a cohort that lacks the whole
    /// chromosome, is stored as missing. The run log says this at start and
    /// reports how many sites each cohort filled as missing. Default is the
    /// inner join: a private site or a chromosome present in only one input
    /// is an error.
    #[arg(long = "concat-outer", action = clap::ArgAction::SetTrue)]
    pub concat_outer: bool,
    /// Glob of PLINK `.bed` files (companions share each stem).
    #[arg(long = "bed-glob")]
    pub bed_glob: Option<String>,
    /// PLINK `.bed` for a single triplet. Pair with `--bim` and `--fam`.
    #[arg(long = "bed")]
    pub bed: Option<String>,
    /// PLINK `.bim` paired with `--bed`.
    #[arg(long = "bim")]
    pub bim: Option<String>,
    /// PLINK `.fam` paired with `--bed`.
    #[arg(long = "fam")]
    pub fam: Option<String>,
    /// Roar output directory, or the export path / fileset prefix for `--to`.
    #[arg(short, long)]
    pub output: String,
    /// Comma-separated chromosome subset this process should convert (e.g.
    /// `chr1,chr2`). When set, only these chromosomes are processed, letting N
    /// concurrent converts split a disjoint chromosome set across the same
    /// output prefix (#128). Every listed chromosome must be in the input;
    /// `21` and `chr21` name the same chromosome. Omit to convert all
    /// chromosomes in the input.
    #[arg(long = "chromosomes")]
    pub chromosomes: Option<String>,
    /// How an existing output partition is handled. Default: `error-if-exists`.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    /// Variant rows per parquet batch. Default: 1000.
    #[arg(
        long = "rows-per-batch",
        default_value_t = embed_defaults::CONVERT_ROWS_PER_BATCH
    )]
    pub rows_per_batch: usize,
    /// Batches written to each parquet file. Default: 10.
    #[arg(
        long = "batches-per-file",
        default_value_t = embed_defaults::CONVERT_BATCHES_PER_FILE
    )]
    pub batches_per_file: usize,
    /// Compression for the genotype column: `zstd` (default), `uncompressed`, or `snappy`.
    #[arg(
        long = "genotype-compression",
        value_parser = clap::value_parser!(GenotypeColumnCompression),
        default_value_t = GenotypeColumnCompression::default()
    )]
    pub genotype_compression: GenotypeColumnCompression,
    /// Copy an existing output `metadata.json` aside before this run mutates the
    /// root. Default: off.
    #[arg(long = "backup-metadata")]
    pub backup_metadata: bool,
    /// File of variant ids to keep, one per line. Honoured by `--from plink`
    /// and every `--to` export; filter a roar dataset with `variant-filter`.
    #[arg(long = "variant-list")]
    pub variant_list: Option<String>,
    /// MAC, MAF, and missingness bounds.
    /// Computed over `--filter-samples`, or over the whole input when that flag is omitted.
    /// Convert names the modes that honour them in each flag's help.
    #[command(flatten)]
    pub variant_qc: VariantQcThresholdArgs,
    /// Drop variants whose HWE p-value is below this threshold. Honoured by `--from plink` and `--to plink`.
    #[arg(long = "min-hwe")]
    pub min_hwe: Option<f64>,
    /// File of sample ids to keep: FAM (column 2, the individual id) or one
    /// id per line. Honoured by `--from plink` and every `--to` export.
    ///
    /// The listed samples are the written cohort, and the
    /// MAC/MAF/missingness/HWE thresholds above are computed over them rather
    /// than over the whole dataset. Dataset order is preserved, not the file's
    /// order.
    #[arg(long = "filter-samples")]
    pub filter_samples: Option<String>,
    /// Sample ids to drop, applied after --filter-samples: FAM (column 2, the
    /// individual id) or one id per line. Honoured by `--to vcf`, `--to bgen`,
    /// `--to pgen` and `--to tsv`, which write one record per variant over a
    /// cohort they can renumber.
    #[arg(long = "exclude-samples")]
    pub exclude_samples: Option<String>,
    /// Local scratch directory. Default: `/tmp/empiroar/convert`.
    #[arg(
        long = "working-dir",
        default_value = embed_defaults::CONVERT_WORKING_DIR
    )]
    pub working_dir: String,
    /// Sample resident-memory / CPU during the run and record the summary in
    /// run metadata. Default: off.
    #[arg(long = "resource-profile")]
    pub resource_profile: bool,
    /// Resource profiling sample interval (seconds). Default: 10.
    #[arg(long = "resource-profile-interval", default_value_t = 10.0)]
    pub resource_profile_interval: f64,
    /// Path for the resource-profile time series (parquet).
    #[arg(long = "resource-profile-output-timeseries")]
    pub resource_profile_output_timeseries: Option<String>,

    /// Reorder samples in the output to optimize downstream queries (default).
    /// Primary key: sample-set membership (one contiguous block per --sample-set,
    /// in declaration order). Secondary key: covariate-similarity within each
    /// block (see --ordering-strategy and --similarity-covariates). Requires
    /// --sample-set-config / --sample-set and/or --covariate-data; with no
    /// optimization inputs the output preserves source order and a one-line
    /// warning is emitted. Set `--optimize-layout=false` to silence the
    /// warning when the no-op behavior is intentional.
    #[arg(
        long = "optimize-layout",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    pub optimize_layout: bool,

    /// JSONL with one `MultiAncestrySampleSetConfig` per line declaring the
    /// primary sample-set blocks used by --optimize-layout. Same format and
    /// semantics as the GWAS flag of the same name.
    #[arg(long = "sample-set-config")]
    pub sample_set_config: Option<String>,

    /// Repeatable sample-set override `NAME=PATH` (FAM, column 2, or one id
    /// per line). The order of `--sample-set` flags on the
    /// command line defines the primary block order in the output. Same
    /// format as the GWAS flag of the same name.
    #[arg(long = "sample-set", value_name = "SAMPLE_SET=PATH", action = clap::ArgAction::Append)]
    pub sample_set: Vec<String>,

    /// Covariate table used for the secondary (within-group) ordering: a
    /// parquet file or directory, or a local .csv, .tsv, .txt, or
    /// extensionless delimited file. Optional; without it the optimizer
    /// falls back to identity order within each sample-set block.
    #[arg(long = "covariate-data")]
    pub covariate_data: Option<String>,

    /// Comma-separated covariate column names used by the ordering
    /// strategy (default `PC1,PC2,PC3,PC4`). Only consulted when
    /// --covariate-data is supplied.
    #[arg(long = "similarity-covariates", default_value = "PC1,PC2,PC3,PC4")]
    pub similarity_covariates: String,

    /// Name of the sample-ID column in --covariate-data. Defaults to
    /// `person_id` for parity with the GWAS subcommand. Only consulted
    /// when --covariate-data is supplied.
    #[arg(long = "sample-id-column", default_value = "person_id")]
    pub sample_id_column: String,

    /// Within-group ordering strategy. Default `hilbert` (Hilbert curve
    /// over --similarity-covariates). `single:NAME` sorts ascending by the
    /// named covariate. Future strategies plug in here.
    #[arg(long = "ordering-strategy", default_value = "hilbert")]
    pub ordering_strategy: String,

    /// Indexed FASTA for reference-aware PLINK allele alignment (requires `.fai`).
    #[arg(long = "reference")]
    pub reference: Option<String>,

    /// How to handle variants that cannot be oriented against `--reference`
    /// (`Mismatch` when the reference matches neither allele or a declaration
    /// conflicts; `Ambiguous` when both A1/A2 orders match the reference span,
    /// e.g. a homopolymer, or no reference is available under `--bim-ref-allele
    /// unknown`). Palindromic SNVs are oriented by the reference base, not
    /// treated as unaligned. Default: keep.
    #[arg(long = "reference-unaligned-variants", default_value = "keep")]
    pub reference_unaligned_variants: ReferenceUnalignedVariants,

    /// Which BIM column is the reference allele. PLINK BIM does not record
    /// REF/ALT, so column order alone cannot orient variants. `a1`/`a2` assert
    /// the given column is REF (a supplied `--reference` FASTA validates it);
    /// `unknown` (default) resolves orientation by matching each allele against
    /// the FASTA reference span, which — unlike allele length — distinguishes a
    /// deletion (`CT->C`) from an insertion (`C->CT`) at the same site.
    #[arg(long = "bim-ref-allele", value_enum, default_value_t = BimRefAllele::Unknown)]
    pub bim_ref_allele: BimRefAllele,

    /// Parse REF/ALT from the `chrom:pos:ref:alt` variant id and orient by it,
    /// validating against the BIM alleles and (when supplied) the `--reference`
    /// FASTA. Takes precedence over `--bim-ref-allele`. Use when source ids are
    /// already reference-normalized (e.g. biobank exports).
    #[arg(long = "ref-from-id", default_value_t = false)]
    pub ref_from_id: bool,

    /// Rejected: inline variant QC embedding is not implemented. Default: off.
    #[arg(long = "embed-variant-qc", default_value_t = false)]
    pub embed_variant_qc: bool,

    /// Rejected: inline HWE embedding is not implemented. Default: off.
    #[arg(long = "embed-variant-qc-hwe", default_value_t = false)]
    pub embed_variant_qc_hwe: bool,

    /// How genotype probabilities or dosages become hard calls; empiroar stores
    /// hard calls only. `file` keeps the hard calls stored in the input.
    /// `probability` calls the most probable genotype if its probability is at
    /// least `--hard-call-min-probability`, otherwise missing. `dosage` calls the
    /// whole genotype nearest the expected ALT dosage if it is within
    /// `--hard-call-max-dosage-distance` of it, otherwise missing. Required for
    /// `--from bgen` (`probability` or `dosage`), for `--from vcf` when a header
    /// declares `FORMAT/DS` or `FORMAT/GP`, and for `--from pgen` when any record
    /// of a storage mode 0x10/0x11 fileset carries a dosage track (`file` only,
    /// which reads the hard-call track and skips the dosages; the fixed-width
    /// dosage modes 0x03/0x04 stay refused). No default.
    #[arg(long = "hard-calls", value_enum)]
    pub hard_calls: Option<HardCallRuleName>,

    /// The probability the most probable genotype must reach under `--hard-calls
    /// probability`; below it the sample is missing. Between 0 and 1. Default:
    /// 0.9.
    #[arg(long = "hard-call-min-probability")]
    pub hard_call_min_probability: Option<f64>,

    /// The farthest the expected ALT dosage `d` (0 to 2) may be from a whole
    /// genotype under `--hard-calls dosage`, as `t`: het when `1 - t <= d <= 1 +
    /// t`, else hom-ref when `d <= t`, else hom-alt when `d >= 2 - t`, else
    /// missing. Between 0 and 0.5. Default: 0.1.
    #[arg(long = "hard-call-max-dosage-distance")]
    pub hard_call_max_dosage_distance: Option<f64>,

    /// Single VCF/BCF shard to ingest under `--from vcf`. Local path, `gs://`, or
    /// `s3://`; plain, bgzipped, or BCF, chosen by extension. Mutually exclusive
    /// with `--vcf-glob`.
    #[arg(long = "vcf")]
    pub vcf: Option<String>,

    /// Glob over VCF/BCF shards of **one** cohort, e.g.
    /// `s3://bucket/cohort/chr*.vcf.gz`. Every shard must declare the same sample
    /// IDs in the same order, and no two may cover overlapping positions on a
    /// chromosome; both are checked before anything is written. The shards
    /// concatenate into a single roar dataset.
    #[arg(long = "vcf-glob")]
    pub vcf_glob: Option<String>,

    /// Multiallelic-site handling. `split` (default) emits one row per ALT with the
    /// other ALTs folded to REF, matching `bcftools norm -m-any`. `first-alt-only`
    /// keeps ALT 1 and counts the rest in the conversion report. `error` refuses.
    #[arg(long = "vcf-multiallelic", value_enum, default_value_t = MultiallelicPolicy::default())]
    pub vcf_multiallelic: MultiallelicPolicy,

    /// Symbolic/structural ALT handling (`<DEL>`, `<*>`, a breakend). Roar stores
    /// literal alleles only, so these cannot be represented: `error` (default)
    /// refuses, `skip` drops them and counts them.
    #[arg(long = "vcf-symbolic-alt", value_enum, default_value_t = SymbolicAltPolicy::default())]
    pub vcf_symbolic_alt: SymbolicAltPolicy,

    /// What to do with a record on a contig name that does not canonicalize.
    /// `error` (default) refuses; `skip` drops the record and counts it.
    #[arg(long = "vcf-unknown-contig", value_enum, default_value_t = UnknownContigPolicy::default())]
    pub vcf_unknown_contig: UnknownContigPolicy,

    /// Non-diploid `GT` handling. `collapse` (default) reads a haploid call as the
    /// diploid homozygote of the same allele; `haploid-as-missing` drops it;
    /// `diploid-only` refuses any ploidy but 2.
    #[arg(long = "vcf-ploidy", value_enum, default_value_t = PloidyPolicy::default())]
    pub vcf_ploidy: PloidyPolicy,

    /// Half-call (`./1`) handling. `missing` (default) treats the sample as
    /// missing; `reference` reads the absent allele as REF; `error` refuses.
    #[arg(long = "vcf-half-call", value_enum, default_value_t = HalfCallPolicy::default())]
    pub vcf_half_call: HalfCallPolicy,

    /// Row-anchor sidecar (`<shard>.roaridx`) caching. `auto` (default) reuses a
    /// fingerprint-matching sidecar and writes one when it can, warning if it
    /// cannot; `write` behaves the same but fails the run when the sidecar cannot
    /// be written; `read-only` reuses but never writes; `off` never touches
    /// sidecars, for filesystems whose mtime granularity is too coarse to trust.
    #[arg(long = "vcf-index-cache", value_enum, default_value_t = SidecarPolicy::default())]
    pub vcf_index_cache: SidecarPolicy,

    /// How remote shard bytes are obtained. `range` (default) fetches bgzf blocks
    /// with ranged GETs and needs no local scratch; `stage` copies each whole shard
    /// to `--working-dir` first, for a network too slow for per-batch round trips.
    #[arg(long = "vcf-remote-access", value_enum, default_value_t = RemoteAccess::default())]
    pub vcf_remote_access: RemoteAccess,

    /// Readahead window, in bytes, for ranged reads of a remote shard.
    #[arg(
        long = "vcf-read-block-size",
        default_value_t = embed_defaults::CONVERT_VCF_READ_BLOCK_SIZE
    )]
    pub vcf_read_block_size: usize,

    /// Compare each record's REF against `--reference` and report disagreements.
    /// Report-only: unlike the PLINK path this never relabels, flips, or drops a
    /// row, because VCF REF/ALT are already authoritative. It catches a GRCh37
    /// cohort ingested against GRCh38, or a lifted-over file whose REF was not
    /// updated. Requires `--reference`.
    #[arg(long = "vcf-reference-check", default_value_t = false)]
    pub vcf_reference_check: bool,

    /// Single BGEN shard to ingest under `--from bgen`. Local path, `gs://`, or
    /// `s3://`. Mutually exclusive with `--bgen-glob`.
    #[arg(long = "bgen")]
    pub bgen: Option<String>,

    /// Glob over BGEN shards of **one** cohort, e.g.
    /// `s3://bucket/cohort/chr*.bgen`. Every shard must carry the same samples in
    /// the same order, and no two may cover overlapping positions on a
    /// chromosome; both are checked before anything is written.
    #[arg(long = "bgen-glob")]
    pub bgen_glob: Option<String>,

    /// Oxford `.sample` file naming the cohort, for a BGEN written with
    /// `SampleIdentifiers=0` (UK Biobank ships this shape). When the shards do
    /// embed identifiers this is optional and, if given, must agree with them.
    ///
    /// With an external `.sample` the cross-shard sample **order is assumed, not
    /// verified**: the shards carry no identifiers to check against.
    #[arg(long = "bgen-sample")]
    pub bgen_sample: Option<String>,

    /// Alleles roar cannot store as base strings (symbolic or structural).
    /// `error` (default) refuses the file naming the variant; `skip` drops the
    /// ALT and counts it in the ingest report.
    #[arg(long = "bgen-symbolic-allele", value_enum, default_value_t = SymbolicAllelePolicy::default())]
    pub bgen_symbolic_allele: SymbolicAllelePolicy,

    /// Row-anchor sidecar (`<shard>.roaridx`) caching for BGEN shards. Same four
    /// behaviours as `--vcf-index-cache`.
    #[arg(long = "bgen-index-cache", value_enum, default_value_t = SidecarPolicy::default())]
    pub bgen_index_cache: SidecarPolicy,

    /// How remote BGEN shard bytes are obtained. `range` (default) seeks variant
    /// blocks with ranged GETs and needs no local scratch; `stage` copies each
    /// whole shard to `--working-dir` first.
    #[arg(long = "bgen-remote-access", value_enum, default_value_t = RemoteAccess::default())]
    pub bgen_remote_access: RemoteAccess,

    /// Readahead window, in bytes, for ranged reads of a remote BGEN shard.
    #[arg(
        long = "bgen-read-block-size",
        default_value_t = embed_defaults::CONVERT_BGEN_READ_BLOCK_SIZE
    )]
    pub bgen_read_block_size: usize,

    /// Bits per stored probability for `--to bgen`, 1 to 32. Eight is exact for
    /// hard calls, which is all a roar dataset holds.
    #[arg(
        long = "bgen-bits",
        default_value_t = embed_defaults::CONVERT_BGEN_BITS
    )]
    pub bgen_bits: u8,

    /// Payload compression for `--to bgen`. `zlib` (default) is the most widely
    /// read; `zstd` is smaller and faster where readers support it; `none` is
    /// for debugging.
    #[arg(long = "bgen-compression", value_enum, default_value_t = crate::bgen::Compression::Zlib)]
    pub bgen_compression: crate::bgen::Compression,

    /// Single PLINK 2 `.pgen` to ingest under `--from pgen`. Local path, `gs://`,
    /// or `s3://`. Its `.pvar` and `.psam` are taken from the same stem unless
    /// `--pgen-pvar` / `--pgen-psam` say otherwise. Mutually exclusive with
    /// `--pgen-glob`.
    #[arg(long = "pgen")]
    pub pgen: Option<String>,

    /// Glob over the `.pgen` files of **one** cohort, e.g.
    /// `s3://bucket/cohort/chr*.pgen`. Each one's companions are taken from its
    /// own stem. Every shard must carry the same samples in the same order, and
    /// no two may cover overlapping positions on a chromosome; both are checked
    /// before anything is written.
    #[arg(long = "pgen-glob")]
    pub pgen_glob: Option<String>,

    /// The `.pvar` for `--pgen`, when it does not share the `.pgen`'s stem. Only
    /// valid for a single shard: a glob's shards each need their own.
    #[arg(long = "pgen-pvar")]
    pub pgen_pvar: Option<String>,

    /// The `.psam` for `--pgen`, when it does not share the `.pgen`'s stem. Only
    /// valid for a single shard.
    #[arg(long = "pgen-psam")]
    pub pgen_psam: Option<String>,

    /// How remote PGEN bytes are obtained. `range` (default) seeks variant
    /// records with ranged GETs and needs no local scratch; `stage` copies each
    /// whole fileset to `--working-dir` first, which is worth it on a link too
    /// slow for per-batch round trips.
    #[arg(long = "pgen-remote-access", value_enum, default_value_t = RemoteAccess::default())]
    pub pgen_remote_access: RemoteAccess,

    /// Readahead window, in bytes, for ranged reads of a remote `.pgen`.
    #[arg(
        long = "pgen-read-block-size",
        default_value_t = embed_defaults::CONVERT_PGEN_READ_BLOCK_SIZE
    )]
    pub pgen_read_block_size: usize,

    /// The msprime/tskit `.trees` file to ingest under `--from trees`. Local path
    /// only; there is no glob spelling, because a tree sequence is one cohort in
    /// one file. Pair with `--reference` to align against a synthetic reference
    /// FASTA written from the same tree sequence; without one the dataset keeps
    /// the decoder's provisional REF/ALT labels.
    #[arg(long = "trees")]
    pub trees: Option<String>,

    /// How the tree sequence's single coordinate space is divided into
    /// chromosomes. A bare canonical name (`chr21`) makes one chromosome spanning
    /// the whole space; a value containing `:` is a breakpoint specification,
    /// `NAME:START-END[,...]` in tree-sequence coordinates
    /// (`chr1:0-1000000,chr2:1000000-2500000`). Omitted, the whole space is
    /// `chr1`.
    ///
    /// This is how a whole-genome cohort is built: one `.trees` file per
    /// chromosome, one process per file, each naming its own chromosome and
    /// appending into the same dataset with `--write-mode append-skip-existing`.
    /// Those runs are safe to run concurrently as long as no two name the same
    /// chromosome — see `empiroar_convert::trees_ingest` for the full conditions.
    #[arg(long = "trees-chroms")]
    pub trees_chroms: Option<String>,

    /// What to do with allele states that are not single nucleotides:
    /// `require-nucleotide` (the default) refuses such a site;
    /// `relabel-non-nucleotide` maps the site's states onto nucleotides
    /// positionally. A binary mutation model (`0`/`1`) needs the second — but the
    /// REF/ALT it produces are arbitrary rather than biological, which is why it
    /// has to be asked for rather than assumed.
    #[arg(long = "trees-allele-labelling")]
    pub trees_allele_labelling: Option<String>,

    /// Target fraction of positions the synthetic reference wrote alt-major. Set
    /// it only to *match* the reference report the reference pass wrote; the plan
    /// fingerprint compares the two and a mismatch is a hard error.
    #[arg(long = "trees-alt-major-fraction")]
    pub trees_alt_major_fraction: Option<f64>,

    /// Seed for that alt-major draw, matched against the reference report for the
    /// same reason as `--trees-alt-major-fraction`.
    #[arg(long = "trees-alt-major-seed")]
    pub trees_alt_major_seed: Option<u64>,

    /// Decode memory ceiling in bytes, divided across readers to size one decode
    /// window, which is also the parquet row-group size. Omitted, the reader's
    /// own default ceiling applies.
    #[arg(long = "trees-memory-ceiling-bytes")]
    pub trees_memory_ceiling_bytes: Option<usize>,

    /// The reference report to verify this run's plan against. Omitted, the one
    /// beside the `--reference` FASTA is used, which is where the pass that wrote
    /// it puts it; name it explicitly only when the two have been separated.
    #[arg(long = "trees-reference-report")]
    pub trees_reference_report: Option<String>,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Canonical field names present on the command line. Not a clap parameter.
    ///
    /// Filled by [`Self::set_occurrences`] from `convert_occurrences` before
    /// `convert::run`. Empty for a constructed `ConvertArgs` (Python
    /// `into_args`, tests, `for_plink_bed_triplet`). Python passes
    /// `ConvertConfig::explicit_parameters()` beside the args. [`PartialEq`]
    /// ignores this field so the generated clap round-trip stays green. The
    /// default expression lets generated `into_args` omit the field.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`; the
    /// report still records `num_threads`.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config. CLI parses leave
    /// it false. [`PartialEq`] ignores it, with the occurrence fields.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "convert")]
impl PartialEq for ConvertArgs {
    fn eq(&self, other: &Self) -> bool {
        self.to == other.to
            && self.from == other.from
            && self.input == other.input
            && self.concat_samples == other.concat_samples
            && self.concat_outer == other.concat_outer
            && self.bed_glob == other.bed_glob
            && self.bed == other.bed
            && self.bim == other.bim
            && self.fam == other.fam
            && self.output == other.output
            && self.chromosomes == other.chromosomes
            && self.write_mode == other.write_mode
            && self.rows_per_batch == other.rows_per_batch
            && self.batches_per_file == other.batches_per_file
            && self.genotype_compression == other.genotype_compression
            && self.backup_metadata == other.backup_metadata
            && self.variant_list == other.variant_list
            && self.variant_qc == other.variant_qc
            && self.min_hwe == other.min_hwe
            && self.filter_samples == other.filter_samples
            && self.exclude_samples == other.exclude_samples
            && self.working_dir == other.working_dir
            && self.resource_profile == other.resource_profile
            && self.resource_profile_interval == other.resource_profile_interval
            && self.resource_profile_output_timeseries == other.resource_profile_output_timeseries
            && self.optimize_layout == other.optimize_layout
            && self.sample_set_config == other.sample_set_config
            && self.sample_set == other.sample_set
            && self.covariate_data == other.covariate_data
            && self.similarity_covariates == other.similarity_covariates
            && self.sample_id_column == other.sample_id_column
            && self.ordering_strategy == other.ordering_strategy
            && self.reference == other.reference
            && self.reference_unaligned_variants == other.reference_unaligned_variants
            && self.bim_ref_allele == other.bim_ref_allele
            && self.ref_from_id == other.ref_from_id
            && self.embed_variant_qc == other.embed_variant_qc
            && self.embed_variant_qc_hwe == other.embed_variant_qc_hwe
            && self.hard_calls == other.hard_calls
            && self.hard_call_min_probability == other.hard_call_min_probability
            && self.hard_call_max_dosage_distance == other.hard_call_max_dosage_distance
            && self.vcf == other.vcf
            && self.vcf_glob == other.vcf_glob
            && self.vcf_multiallelic == other.vcf_multiallelic
            && self.vcf_symbolic_alt == other.vcf_symbolic_alt
            && self.vcf_unknown_contig == other.vcf_unknown_contig
            && self.vcf_ploidy == other.vcf_ploidy
            && self.vcf_half_call == other.vcf_half_call
            && self.vcf_index_cache == other.vcf_index_cache
            && self.vcf_remote_access == other.vcf_remote_access
            && self.vcf_read_block_size == other.vcf_read_block_size
            && self.vcf_reference_check == other.vcf_reference_check
            && self.bgen == other.bgen
            && self.bgen_glob == other.bgen_glob
            && self.bgen_sample == other.bgen_sample
            && self.bgen_symbolic_allele == other.bgen_symbolic_allele
            && self.bgen_index_cache == other.bgen_index_cache
            && self.bgen_remote_access == other.bgen_remote_access
            && self.bgen_read_block_size == other.bgen_read_block_size
            && self.bgen_bits == other.bgen_bits
            && self.bgen_compression == other.bgen_compression
            && self.pgen == other.pgen
            && self.pgen_glob == other.pgen_glob
            && self.pgen_pvar == other.pgen_pvar
            && self.pgen_psam == other.pgen_psam
            && self.pgen_remote_access == other.pgen_remote_access
            && self.pgen_read_block_size == other.pgen_read_block_size
            && self.trees == other.trees
            && self.trees_chroms == other.trees_chroms
            && self.trees_allele_labelling == other.trees_allele_labelling
            && self.trees_alt_major_fraction == other.trees_alt_major_fraction
            && self.trees_alt_major_seed == other.trees_alt_major_seed
            && self.trees_memory_ceiling_bytes == other.trees_memory_ceiling_bytes
            && self.trees_reference_report == other.trees_reference_report
            && self.annotations == other.annotations
    }
}

#[cfg(feature = "convert")]
impl ConvertArgs {
    /// PLINK → roar ingest using explicit `--bed/--bim/--fam` (same defaults clap applies).
    pub fn for_plink_bed_triplet(
        output: impl Into<String>,
        bed: impl Into<String>,
        bim: impl Into<String>,
        fam: impl Into<String>,
    ) -> Self {
        Self {
            to: OutputFormat::Roar,
            from: InputFormat::Plink,
            input: None,
            concat_samples: Vec::new(),
            concat_outer: false,
            bed_glob: None,
            bed: Some(bed.into()),
            bim: Some(bim.into()),
            fam: Some(fam.into()),
            output: output.into(),
            chromosomes: None,
            write_mode: WriteMode::default(),
            rows_per_batch: embed_defaults::CONVERT_ROWS_PER_BATCH,
            batches_per_file: embed_defaults::CONVERT_BATCHES_PER_FILE,
            genotype_compression: GenotypeColumnCompression::default(),
            backup_metadata: false,
            variant_list: None,
            variant_qc: VariantQcThresholdArgs::default(),
            min_hwe: None,
            filter_samples: None,
            exclude_samples: None,
            working_dir: embed_defaults::CONVERT_WORKING_DIR.to_string(),
            resource_profile: false,
            resource_profile_interval: 10.0,
            resource_profile_output_timeseries: None,
            optimize_layout: true,
            sample_set_config: None,
            sample_set: Vec::new(),
            covariate_data: None,
            similarity_covariates: "PC1,PC2,PC3,PC4".to_string(),
            sample_id_column: "person_id".to_string(),
            ordering_strategy: "hilbert".to_string(),
            reference: None,
            reference_unaligned_variants: ReferenceUnalignedVariants::Keep,
            bim_ref_allele: BimRefAllele::Unknown,
            ref_from_id: false,
            embed_variant_qc: false,
            embed_variant_qc_hwe: false,
            hard_calls: None,
            hard_call_min_probability: None,
            hard_call_max_dosage_distance: None,
            vcf: None,
            vcf_glob: None,
            vcf_multiallelic: MultiallelicPolicy::default(),
            vcf_symbolic_alt: SymbolicAltPolicy::default(),
            vcf_unknown_contig: UnknownContigPolicy::default(),
            vcf_ploidy: PloidyPolicy::default(),
            vcf_half_call: HalfCallPolicy::default(),
            vcf_index_cache: SidecarPolicy::default(),
            vcf_remote_access: RemoteAccess::default(),
            vcf_read_block_size: embed_defaults::CONVERT_VCF_READ_BLOCK_SIZE,
            vcf_reference_check: false,
            bgen: None,
            bgen_glob: None,
            bgen_sample: None,
            bgen_symbolic_allele: SymbolicAllelePolicy::default(),
            bgen_index_cache: SidecarPolicy::default(),
            bgen_remote_access: RemoteAccess::default(),
            bgen_read_block_size: embed_defaults::CONVERT_BGEN_READ_BLOCK_SIZE,
            bgen_bits: embed_defaults::CONVERT_BGEN_BITS,
            bgen_compression: crate::bgen::Compression::Zlib,
            pgen: None,
            pgen_glob: None,
            pgen_pvar: None,
            pgen_psam: None,
            pgen_remote_access: RemoteAccess::default(),
            pgen_read_block_size: embed_defaults::CONVERT_PGEN_READ_BLOCK_SIZE,
            trees: None,
            trees_chroms: None,
            trees_allele_labelling: None,
            trees_alt_major_fraction: None,
            trees_alt_major_seed: None,
            trees_memory_ceiling_bytes: None,
            trees_reference_report: None,
            annotations: RunAnnotationArgs::default(),
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        }
    }

    /// Copy the occurrence set onto these args. `matches` is the `convert`
    /// subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::convert_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }

    /// PLINK → roar ingest using `--bed-glob` (same defaults clap applies).
    pub fn for_bed_glob(output: impl Into<String>, bed_glob: impl Into<String>) -> Self {
        Self {
            to: OutputFormat::Roar,
            from: InputFormat::Plink,
            input: None,
            concat_samples: Vec::new(),
            concat_outer: false,
            bed_glob: Some(bed_glob.into()),
            bed: None,
            bim: None,
            fam: None,
            output: output.into(),
            chromosomes: None,
            write_mode: WriteMode::default(),
            rows_per_batch: embed_defaults::CONVERT_ROWS_PER_BATCH,
            batches_per_file: embed_defaults::CONVERT_BATCHES_PER_FILE,
            genotype_compression: GenotypeColumnCompression::default(),
            backup_metadata: false,
            variant_list: None,
            variant_qc: VariantQcThresholdArgs::default(),
            min_hwe: None,
            filter_samples: None,
            exclude_samples: None,
            working_dir: embed_defaults::CONVERT_WORKING_DIR.to_string(),
            resource_profile: false,
            resource_profile_interval: 10.0,
            resource_profile_output_timeseries: None,
            optimize_layout: true,
            sample_set_config: None,
            sample_set: Vec::new(),
            covariate_data: None,
            similarity_covariates: "PC1,PC2,PC3,PC4".to_string(),
            sample_id_column: "person_id".to_string(),
            ordering_strategy: "hilbert".to_string(),
            reference: None,
            reference_unaligned_variants: ReferenceUnalignedVariants::Keep,
            bim_ref_allele: BimRefAllele::Unknown,
            ref_from_id: false,
            embed_variant_qc: false,
            embed_variant_qc_hwe: false,
            hard_calls: None,
            hard_call_min_probability: None,
            hard_call_max_dosage_distance: None,
            vcf: None,
            vcf_glob: None,
            vcf_multiallelic: MultiallelicPolicy::default(),
            vcf_symbolic_alt: SymbolicAltPolicy::default(),
            vcf_unknown_contig: UnknownContigPolicy::default(),
            vcf_ploidy: PloidyPolicy::default(),
            vcf_half_call: HalfCallPolicy::default(),
            vcf_index_cache: SidecarPolicy::default(),
            vcf_remote_access: RemoteAccess::default(),
            vcf_read_block_size: embed_defaults::CONVERT_VCF_READ_BLOCK_SIZE,
            vcf_reference_check: false,
            bgen: None,
            bgen_glob: None,
            bgen_sample: None,
            bgen_symbolic_allele: SymbolicAllelePolicy::default(),
            bgen_index_cache: SidecarPolicy::default(),
            bgen_remote_access: RemoteAccess::default(),
            bgen_read_block_size: embed_defaults::CONVERT_BGEN_READ_BLOCK_SIZE,
            bgen_bits: embed_defaults::CONVERT_BGEN_BITS,
            bgen_compression: crate::bgen::Compression::Zlib,
            pgen: None,
            pgen_glob: None,
            pgen_pvar: None,
            pgen_psam: None,
            pgen_remote_access: RemoteAccess::default(),
            pgen_read_block_size: embed_defaults::CONVERT_PGEN_READ_BLOCK_SIZE,
            trees: None,
            trees_chroms: None,
            trees_allele_labelling: None,
            trees_alt_major_fraction: None,
            trees_alt_major_seed: None,
            trees_memory_ceiling_bytes: None,
            trees_reference_report: None,
            annotations: RunAnnotationArgs::default(),
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        }
    }
}

#[cfg(feature = "wgr")]
#[derive(Args, Debug, Clone)]
pub struct WgrArgs {
    /// Roar genotype dataset used to fit LOCO offsets (local path or `gs://`).
    #[arg(long = "genetic-data")]
    pub genetic_data: String,
    /// Wide phenotype table: a parquet file or directory, or a local .csv, .tsv, .txt, or extensionless delimited file.
    #[arg(long = "phenotype-data")]
    pub phenotype_data: String,
    /// Covariate table: a parquet file or directory, or a local .csv, .tsv, .txt, or extensionless delimited file.
    #[arg(long = "covariate-data")]
    pub covariate_data: String,
    /// Directory for the LOCO offset partitions and the metadata sidecar.
    #[arg(short, long)]
    pub output: String,
    /// Comma-separated chromosomes whose offsets to emit. Omit to emit all.
    /// Level 0 still fits the whole genome. Tokens are canonicalized (`1`,
    /// `chr1`, `X`, and `23` are all accepted; `XY` and `25` are treated as
    /// `chrX`). A chromosome that is not in the dataset is an error before any
    /// fit.
    #[arg(long = "target-chromosomes")]
    pub target_chromosomes: Option<String>,
    /// Variant ids to restrict Level 0 to: a file (one id per line), inline
    /// comma-separated ids, an `ld-prune` output directory, or one
    /// `sample_set_id=` partition of that directory. A cohort's own variant
    /// list (`--variant-list-override`, JSONL `variant_qc.variant_list`)
    /// replaces this list for that cohort; the two are not intersected.
    /// Cannot be combined with `--variant-list`.
    #[arg(long = "variants")]
    pub variants: Option<String>,
    /// Phenotype ids to fit, one per line. Required unless `--phenotypes` is set.
    #[arg(long = "phenotype-list", short = 'P')]
    pub phenotype_list: Option<String>,
    /// Comma-separated phenotype ids. Required unless `--phenotype-list` is set.
    #[arg(long = "phenotypes")]
    pub phenotypes: Option<String>,
    /// Variants per level-0 block, at least 1.
    #[arg(
        long = "block-size",
        default_value_t = embed_defaults::WGR_BLOCK_SIZE,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..)
    )]
    pub block_size: usize,
    /// Level 0 block-decode schedule. `0` (default) is auto: the parallel block
    /// schedule (`par_iter`). `1` is that same schedule explicitly.
    /// `>= 2` opts into a bounded decode-ahead producer feeding parallel
    /// compute, using that channel depth.
    #[arg(long = "prefetch-depth", default_value_t = 0)]
    pub prefetch_depth: usize,
    /// Phenotypes fit together in one Level 0 pass. Omit to fit every selected
    /// phenotype in one pass.
    #[arg(long = "phenotype-batch-size")]
    pub phenotype_batch_size: Option<usize>,
    /// One genotype pass over every requested phenotype. Level 0 for each
    /// trait is appended to a spill file and freed before the next block.
    /// One dense genotype block is live. The block loop is sequential.
    /// Shared-corrected computes the block gram on the run's threads, then
    /// fits traits on those same threads inside that block. Independent fits
    /// traits one at a time. Fold grams accumulate through a reused tile.
    /// Does not
    /// force a phenotype batch width. Cannot be combined with
    /// `--phenotype-batch-size` or `--enable-level0-caching`.
    #[arg(long = "low-mem")]
    pub low_mem: bool,
    /// Reuse a Level 0 cache across runs. Default: off.
    #[arg(long = "enable-level0-caching", short = 'C')]
    pub enable_level0_caching: bool,
    /// Directory for the Level 0 cache. Required for `--enable-level0-caching`
    /// to reuse anything.
    #[arg(long = "level0-cache-dir", short = 'D')]
    pub level0_cache_dir: Option<String>,
    /// Recompute Level 0 even when a cache hit exists. Default: off.
    #[arg(long = "force-recompute-level0", short = 'R')]
    pub force_recompute_level0: bool,
    /// `binary` (values 0, 1, 2; any other value, or 0, 2 and missing cells
    /// together, is an error) or `quantitative`. Omit to detect each
    /// phenotype's type from all of its rows. wgr and gwas apply the same
    /// rule; pass both the same value.
    #[arg(long = "trait-type", short = 'T', value_parser = ["binary", "quantitative"])]
    pub trait_type: Option<String>,
    /// Comma-separated covariate columns. Omit to use every column except the
    /// sample-id column and id aliases (`eid`, `person_id`, `FID`, `IID`,
    /// `master_index`, `master_idx`, `sample_id`, `id`, `index`). A
    /// non-numeric column is an error; name the numeric columns here to leave
    /// it out. A name absent from the file, or a sample-id alias, is an error.
    #[arg(short, long = "covariates")]
    pub covariates: Option<String>,
    /// Allow samples with a missing covariate row or a non-finite used covariate
    /// value to be dropped from the analysis cohort. Default: error if any sample
    /// in the sample set is incomplete on the used covariates.
    #[arg(long = "allow-missing-covariates")]
    pub allow_missing_covariates: bool,
    /// Name of the implicit cohort when no sample sets are configured.
    /// Default: `all_samples`.
    #[arg(
        long = "sample-set-id",
        default_value = embed_defaults::WGR_SAMPLE_SET_ID
    )]
    pub sample_set_id: String,
    /// JSONL sample-set config. Applies to every WGR cohort unless overridden.
    #[arg(long = "sample-set-config")]
    pub sample_set_config: Option<String>,
    /// Repeatable `SAMPLE_SET=PATH` cohort file (FAM, column 2, or one id per
    /// line). Applies to every WGR cohort unless overridden.
    #[arg(long = "sample-set", value_name = "SAMPLE_SET=PATH", action = clap::ArgAction::Append)]
    pub sample_set: Vec<String>,
    /// MAC, MAF, and missingness bounds, evaluated inside each WGR cohort.
    #[command(flatten)]
    pub variant_qc: VariantQcThresholdArgs,
    /// Minimum complete samples for a quantitative phenotype. Default 3,
    /// matching intercept-only PLINK linear regression. Residual degrees of
    /// freedom can still require more. `0` is rejected. Binary phenotypes
    /// ignore this flag. A quantitative phenotype below the floor is skipped
    /// before Level 0 and recorded as `quantitative_sample_floor`.
    #[arg(
        long = "min-qt-samples",
        value_name = "N",
        default_value_t = embed_defaults::MIN_QT_SAMPLES
    )]
    pub min_qt_samples: u32,
    /// Skip a binary phenotype in a sample set when its analyzed case count is
    /// below this value. Quantitative phenotypes are not gated. Combining this
    /// flag with `--trait-type quantitative` is an error. `0` skips nothing
    /// and still marks the gate active. Omitting the flag, or an override of
    /// `0`, disables that side.
    #[arg(long = "min-case-count", value_name = "N")]
    pub min_case_count: Option<u32>,
    /// Per-sample-set case-count threshold. Repeatable. Format: SAMPLE_SET=VALUE.
    /// Overrides `--min-case-count` for that sample set, including a value of 0
    /// which disables the gate for that sample set. Last duplicate wins.
    #[arg(long = "min-case-count-override", value_name = "SAMPLE_SET=VALUE", action = clap::ArgAction::Append)]
    pub min_case_count_override: Vec<String>,
    /// Skip a binary phenotype in a sample set when its analyzed control count
    /// is below this value. Quantitative phenotypes are not gated. Combining
    /// this flag with `--trait-type quantitative` is an error. `0` skips
    /// nothing and still marks the gate active. Omitting the flag, or an
    /// override of `0`, disables that side. The predicate matches
    /// `--min-case-count`.
    #[arg(long = "min-control-count", value_name = "N")]
    pub min_control_count: Option<u32>,
    /// Per-sample-set control-count threshold. Repeatable. Format: SAMPLE_SET=VALUE.
    /// Overrides `--min-control-count` for that sample set, including a value
    /// of 0 which disables the control gate for that sample set. Last
    /// duplicate wins.
    #[arg(long = "min-control-count-override", value_name = "SAMPLE_SET=VALUE", action = clap::ArgAction::Append)]
    pub min_control_count_override: Vec<String>,
    /// Variant selector used as the default across WGR cohorts. Accepts a
    /// file path, inline comma-separated ids, an `ld-prune` output directory,
    /// or one `sample_set_id=` partition of that directory. Cannot be combined
    /// with `--variants`.
    #[arg(long = "variant-list", value_name = "FILE_OR_IDS")]
    pub variant_list: Option<String>,
    /// Per-sample-set overrides of the variant-QC bounds and `--variant-list`.
    #[command(flatten)]
    pub variant_qc_overrides: SampleSetQcOverrideArgs,
    /// How an existing output partition is handled. Default: `error-if-exists`.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Multi-phenotype gram strategy. Default: `independent`.
    #[arg(long = "gram-strategy", value_parser = ["independent", "shared-corrected"])]
    pub gram_strategy: Option<String>,
    #[arg(long = "emit-fold-assignments")]
    pub emit_fold_assignments: bool,
    #[arg(long = "load-fold-assignments")]
    pub load_fold_assignments: Option<String>,
    #[arg(long = "resource-profile")]
    pub resource_profile: bool,
    #[arg(
        long = "resource-profile-interval",
        default_value_t = embed_defaults::WGR_RESOURCE_PROFILE_INTERVAL
    )]
    pub resource_profile_interval: f64,
    #[arg(long = "resource-profile-output-timeseries")]
    pub resource_profile_output_timeseries: Option<String>,
    #[arg(
        long = "sample-id-column",
        default_value = embed_defaults::WGR_SAMPLE_ID_COLUMN
    )]
    pub sample_id_column: String,
    /// Canonical field names present on the command line. Not a clap parameter.
    ///
    /// Filled by [`Self::set_occurrences`] from `wgr_occurrences` before
    /// `wgr::run`. Empty for a constructed `WgrArgs` (Python `into_args`,
    /// tests, `with_required_paths`): those callers have no `ArgMatches`.
    /// Python passes `WgrConfig::explicit_parameters()` beside the args
    /// instead of through this field. [`PartialEq`] ignores this field so the
    /// generated clap round-trip stays green.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`; the
    /// report still records `num_threads`.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config. CLI parses leave
    /// it false. [`PartialEq`] ignores it, with the occurrence fields.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "wgr")]
impl PartialEq for WgrArgs {
    fn eq(&self, other: &Self) -> bool {
        self.genetic_data == other.genetic_data
            && self.phenotype_data == other.phenotype_data
            && self.covariate_data == other.covariate_data
            && self.output == other.output
            && self.target_chromosomes == other.target_chromosomes
            && self.variants == other.variants
            && self.phenotype_list == other.phenotype_list
            && self.phenotypes == other.phenotypes
            && self.block_size == other.block_size
            && self.prefetch_depth == other.prefetch_depth
            && self.phenotype_batch_size == other.phenotype_batch_size
            && self.low_mem == other.low_mem
            && self.enable_level0_caching == other.enable_level0_caching
            && self.level0_cache_dir == other.level0_cache_dir
            && self.force_recompute_level0 == other.force_recompute_level0
            && self.trait_type == other.trait_type
            && self.covariates == other.covariates
            && self.allow_missing_covariates == other.allow_missing_covariates
            && self.sample_set_id == other.sample_set_id
            && self.sample_set_config == other.sample_set_config
            && self.sample_set == other.sample_set
            && self.variant_qc == other.variant_qc
            && self.min_qt_samples == other.min_qt_samples
            && self.min_case_count == other.min_case_count
            && self.min_case_count_override == other.min_case_count_override
            && self.min_control_count == other.min_control_count
            && self.min_control_count_override == other.min_control_count_override
            && self.variant_list == other.variant_list
            && self.variant_qc_overrides == other.variant_qc_overrides
            && self.write_mode == other.write_mode
            && self.annotations == other.annotations
            && self.gram_strategy == other.gram_strategy
            && self.emit_fold_assignments == other.emit_fold_assignments
            && self.load_fold_assignments == other.load_fold_assignments
            && self.resource_profile == other.resource_profile
            && self.resource_profile_interval == other.resource_profile_interval
            && self.resource_profile_output_timeseries == other.resource_profile_output_timeseries
            && self.sample_id_column == other.sample_id_column
    }
}

#[cfg(feature = "wgr")]
impl WgrArgs {
    /// WGR flags set to the same values clap applies when only `--genetic-data`,
    /// `--phenotype-data`, `--covariate-data`, and `--output` are provided.
    pub fn with_required_paths(
        genetic_data: impl Into<String>,
        phenotype_data: impl Into<String>,
        covariate_data: impl Into<String>,
        output: impl Into<String>,
    ) -> Self {
        Self {
            genetic_data: genetic_data.into(),
            phenotype_data: phenotype_data.into(),
            covariate_data: covariate_data.into(),
            output: output.into(),
            target_chromosomes: None,
            variants: None,
            phenotype_list: None,
            phenotypes: None,
            block_size: embed_defaults::WGR_BLOCK_SIZE,
            prefetch_depth: 0,
            phenotype_batch_size: None,
            low_mem: false,
            enable_level0_caching: false,
            level0_cache_dir: None,
            force_recompute_level0: false,
            trait_type: None,
            covariates: None,
            allow_missing_covariates: false,
            sample_set_id: embed_defaults::WGR_SAMPLE_SET_ID.to_string(),
            sample_set_config: None,
            sample_set: Vec::new(),
            variant_qc: VariantQcThresholdArgs::default(),
            min_qt_samples: embed_defaults::MIN_QT_SAMPLES,
            min_case_count: None,
            min_case_count_override: Vec::new(),
            min_control_count: None,
            min_control_count_override: Vec::new(),
            variant_list: None,
            variant_qc_overrides: SampleSetQcOverrideArgs::default(),
            write_mode: WriteMode::default(),
            annotations: RunAnnotationArgs::default(),
            gram_strategy: None,
            emit_fold_assignments: false,
            load_fold_assignments: None,
            resource_profile: false,
            resource_profile_interval: embed_defaults::WGR_RESOURCE_PROFILE_INTERVAL,
            resource_profile_output_timeseries: None,
            sample_id_column: embed_defaults::WGR_SAMPLE_ID_COLUMN.to_string(),
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        }
    }

    /// Copy the occurrence set onto these args. `matches` is the `wgr`
    /// subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::wgr_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

#[cfg(feature = "pca")]
#[derive(Args, Debug, Clone)]
pub struct PcaArgs {
    /// Roar genotype dataset to decompose (local path or `gs://`).
    #[arg(long = "genetic-data")]
    pub genetic_data: String,
    /// Directory for the PCA tables and the metadata sidecar.
    #[arg(short, long)]
    pub output: String,
    /// Number of principal components to retain
    #[arg(long = "k", default_value_t = embed_defaults::PCA_K, value_parser = validate::parse_pca_k)]
    pub k: usize,
    /// Hive partition label written into every output. Default: `all_samples`.
    #[arg(long = "sample-set-id", default_value = embed_defaults::PCA_SAMPLE_SET_ID)]
    pub sample_set_id: String,
    /// File of sample ids to restrict the analysis to: FAM (column 2, the
    /// individual id) or one id per line.
    #[arg(long = "sample-list")]
    pub sample_list: Option<String>,
    /// Comma-separated chromosomes to include. Omit to use every chromosome.
    #[arg(long = "target-chromosomes")]
    pub target_chromosomes: Option<String>,
    /// Variant ids to restrict the analysis to: a file (one id per line), an
    /// `ld-prune` output root, or one `sample_set_id=` partition of it.
    #[arg(long = "variants")]
    pub variants: Option<String>,
    /// Variants per streaming block.
    #[arg(long = "block-size", default_value_t = embed_defaults::PCA_BLOCK_SIZE)]
    pub block_size: usize,
    /// Decomposition kernel: exact | randomized
    #[arg(long = "solver", default_value = "exact", value_parser = ["exact", "randomized"])]
    pub solver: String,
    /// Extra randomized-solver dimensions beyond `--k`.
    #[arg(long = "oversampling", default_value_t = embed_defaults::PCA_OVERSAMPLING)]
    pub oversampling: usize,
    /// Randomized-solver subspace power iterations. When unset the default is
    /// engine-aware: the dense Gram engine uses a generous count (iterations are
    /// nearly free once the Gram is built), while the Gram-free streaming engine
    /// uses a low count because each iteration re-streams every variant block.
    #[arg(long = "power-iterations")]
    pub power_iterations: Option<usize>,
    /// Missingness denominator: mean-impute | per-pair
    #[arg(long = "missingness", default_value = "mean-impute", value_parser = ["mean-impute", "per-pair"])]
    pub missingness: String,
    /// Score scaling: scaled | raw
    #[arg(long = "score-scaling", default_value = "scaled", value_parser = ["scaled", "raw"])]
    pub score_scaling: String,
    /// Emit per-variant loadings (second streaming pass)
    #[arg(long = "loadings", default_value_t = false)]
    pub loadings: bool,
    /// Gram-free streaming randomized engine (O(n·L) memory; biobank-scale).
    /// Implies the randomized solver + mean-impute. Without it, streaming is
    /// auto-selected when the n×n Gram would exceed --max-gram-gb.
    #[arg(long = "gram-free", default_value_t = false)]
    pub gram_free: bool,
    /// Force the dense in-memory Gram even when auto-streaming would trigger
    /// (escape hatch; lets `--solver exact` run at large n at the cost of
    /// `O(n²)` memory). Mutually exclusive with --gram-free.
    #[arg(
        long = "no-gram-free",
        default_value_t = false,
        conflicts_with = "gram_free"
    )]
    pub no_gram_free: bool,
    /// Auto-stream when the n×n Gram would exceed this many GB.
    #[arg(long = "max-gram-gb", default_value_t = 8.0)]
    pub max_gram_gb: f64,
    /// Seed for the randomized solver. Default: 0.
    #[arg(long = "seed", default_value_t = 0)]
    pub seed: u64,
    /// How an existing output partition is handled. Default: `error-if-exists`.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Canonical field names present on the command line. Not a clap parameter.
    ///
    /// Filled by [`Self::set_occurrences`] before `pca::run`. Empty for a
    /// constructed `PcaArgs` (Python `into_args` before dispatch fills it,
    /// tests, `with_required_paths`). [`PartialEq`] ignores this field so the
    /// generated clap round-trip stays green. The default expression lets
    /// generated `into_args` omit the field.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config. CLI parses leave
    /// it false. [`PartialEq`] ignores it, with the occurrence fields.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "pca")]
impl PartialEq for PcaArgs {
    fn eq(&self, other: &Self) -> bool {
        self.genetic_data == other.genetic_data
            && self.output == other.output
            && self.k == other.k
            && self.sample_set_id == other.sample_set_id
            && self.sample_list == other.sample_list
            && self.target_chromosomes == other.target_chromosomes
            && self.variants == other.variants
            && self.block_size == other.block_size
            && self.solver == other.solver
            && self.oversampling == other.oversampling
            && self.power_iterations == other.power_iterations
            && self.missingness == other.missingness
            && self.score_scaling == other.score_scaling
            && self.loadings == other.loadings
            && self.gram_free == other.gram_free
            && self.no_gram_free == other.no_gram_free
            && self.max_gram_gb == other.max_gram_gb
            && self.seed == other.seed
            && self.write_mode == other.write_mode
            && self.annotations == other.annotations
    }
}

#[cfg(feature = "pca")]
impl PcaArgs {
    pub fn with_required_paths(genetic_data: impl Into<String>, output: impl Into<String>) -> Self {
        Self {
            genetic_data: genetic_data.into(),
            output: output.into(),
            k: embed_defaults::PCA_K,
            sample_set_id: embed_defaults::PCA_SAMPLE_SET_ID.to_string(),
            sample_list: None,
            target_chromosomes: None,
            variants: None,
            block_size: embed_defaults::PCA_BLOCK_SIZE,
            solver: "exact".to_string(),
            oversampling: embed_defaults::PCA_OVERSAMPLING,
            power_iterations: None,
            missingness: "mean-impute".to_string(),
            score_scaling: "scaled".to_string(),
            loadings: false,
            gram_free: false,
            no_gram_free: false,
            max_gram_gb: 8.0,
            seed: 0,
            write_mode: WriteMode::default(),
            annotations: RunAnnotationArgs::default(),
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        }
    }

    /// Copy the occurrence set onto these args. `matches` is the `pca`
    /// subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::pca_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

#[cfg(feature = "pca")]
#[derive(Args, Debug, Clone)]
pub struct ProjectArgs {
    /// Query Roar dataset to project onto the reference PCs.
    #[arg(long = "genetic-data")]
    pub genetic_data: String,
    /// Reference PCA `loadings` output (root or a single partition directory).
    #[arg(long = "loadings")]
    pub loadings: String,
    /// Directory for the projected scores and the metadata sidecar.
    #[arg(short, long)]
    pub output: String,
    /// Hive partition label written into every output. Default: `all_samples`.
    #[arg(long = "sample-set-id", default_value = embed_defaults::PCA_SAMPLE_SET_ID)]
    pub sample_set_id: String,
    /// File of query sample ids to restrict the projection to: FAM (column 2,
    /// the individual id) or one id per line.
    #[arg(long = "sample-list")]
    pub sample_list: Option<String>,
    /// Variants per streaming block.
    #[arg(long = "block-size", default_value_t = embed_defaults::PCA_BLOCK_SIZE)]
    pub block_size: usize,
    /// Reference Roar dataset; used only to recompute allele frequency when the
    /// loadings parquet predates the `af` column.
    #[arg(long = "reference-genetic-data")]
    pub reference_genetic_data: Option<String>,
    /// File of the sample ids the reference PCA ran on: FAM (column 2, the
    /// individual id) or one id per line. Used only by the `af` recompute
    /// fallback so it reproduces the reference's sample-set-dependent allele
    /// frequency.
    #[arg(long = "reference-sample-list")]
    pub reference_sample_list: Option<String>,
    /// How an existing output partition is handled. Default: `error-if-exists`.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Canonical field names present on the command line. Not a clap parameter.
    /// See [`PcaArgs::occurrences`]. [`PartialEq`] ignores this field. The
    /// default expression lets generated `into_args` omit the field.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "pca")]
impl PartialEq for ProjectArgs {
    fn eq(&self, other: &Self) -> bool {
        self.genetic_data == other.genetic_data
            && self.loadings == other.loadings
            && self.output == other.output
            && self.sample_set_id == other.sample_set_id
            && self.sample_list == other.sample_list
            && self.block_size == other.block_size
            && self.reference_genetic_data == other.reference_genetic_data
            && self.reference_sample_list == other.reference_sample_list
            && self.write_mode == other.write_mode
            && self.annotations == other.annotations
    }
}

#[cfg(feature = "pca")]
impl ProjectArgs {
    pub fn with_required_paths(
        genetic_data: impl Into<String>,
        loadings: impl Into<String>,
        output: impl Into<String>,
    ) -> Self {
        Self {
            genetic_data: genetic_data.into(),
            loadings: loadings.into(),
            output: output.into(),
            sample_set_id: embed_defaults::PCA_SAMPLE_SET_ID.to_string(),
            sample_list: None,
            block_size: embed_defaults::PCA_BLOCK_SIZE,
            reference_genetic_data: None,
            reference_sample_list: None,
            write_mode: WriteMode::default(),
            annotations: RunAnnotationArgs::default(),
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        }
    }

    /// Copy the occurrence set onto these args. `matches` is the `pca-project`
    /// subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::pca_project_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

#[cfg(feature = "pca")]
#[derive(Args, Debug, Clone)]
pub struct GrmArgs {
    /// Input Roar (parquet) genotype dataset.
    #[arg(long = "genetic-data")]
    pub genetic_data: String,
    /// Output root for the GRM files.
    #[arg(short, long)]
    pub output: String,
    /// Partition / file label written into every output.
    #[arg(long = "sample-set-id", default_value = embed_defaults::GRM_SAMPLE_SET_ID)]
    pub sample_set_id: String,
    /// File of sample ids to restrict the GRM to: FAM (column 2, the
    /// individual id) or one id per line.
    #[arg(long = "sample-list")]
    pub sample_list: Option<String>,
    /// Chromosome allowlist, e.g. `chr21,chr22`.
    #[arg(long = "target-chromosomes")]
    pub target_chromosomes: Option<String>,
    /// Variant ids to restrict the GRM to: a file (one id per line), an
    /// `ld-prune` output root, or one `sample_set_id=` partition of it.
    #[arg(long = "variants")]
    pub variants: Option<String>,
    /// Variants per streaming block.
    #[arg(long = "block-size", default_value_t = embed_defaults::GRM_BLOCK_SIZE)]
    pub block_size: usize,
    /// Compute strategy: `screen-refine` (scalable sparse; default) | `dense`
    /// (full n×n matrix).
    #[arg(long = "compute-mode", default_value = embed_defaults::GRM_COMPUTE_MODE, value_parser = ["screen-refine", "dense"])]
    pub compute_mode: String,
    /// Relatedness cutoff: keep off-diagonal entries `>= c`. Required for
    /// `screen-refine`; in `dense` mode, omit (`--no-cutoff`) to emit the full
    /// dense matrix.
    #[arg(long = "relatedness-cutoff", default_value_t = embed_defaults::GRM_RELATEDNESS_CUTOFF)]
    pub relatedness_cutoff: f64,
    /// Emit the full dense matrix with no thresholding (dense mode only).
    /// Overrides `--relatedness-cutoff`.
    #[arg(long = "no-cutoff", default_value_t = false)]
    pub no_cutoff: bool,
    /// Minor-allele-frequency floor for markers used in the GRM.
    #[arg(long = "min-maf", default_value_t = embed_defaults::GRM_MIN_MAF)]
    pub min_maf: f64,
    /// Maximum per-marker missing rate.
    #[arg(long = "max-missing", default_value_t = embed_defaults::GRM_MAX_MISSING_RATE)]
    pub max_missing: f64,
    /// Number of random markers used by the screening pass (screen-refine mode).
    #[arg(long = "screen-markers", default_value_t = embed_defaults::GRM_NUM_SCREEN_MARKERS)]
    pub screen_markers: usize,
    /// Seed for the screen's random marker selection.
    #[arg(long = "screen-seed", default_value_t = embed_defaults::GRM_SCREEN_SEED)]
    pub screen_seed: u64,
    /// Sample-axis tile size for the banded GEMM screen kernel.
    #[arg(long = "band-size", default_value_t = embed_defaults::GRM_BAND_SIZE)]
    pub band_size: usize,
    /// Dense mode: sample-axis band height. Each band materializes a `band × n`
    /// accumulator (`8·band·n` bytes) instead of the full `n×n`, bounding peak
    /// memory. Markers are re-streamed once per band.
    #[arg(long = "grm-band-rows", default_value_t = embed_defaults::GRM_BAND_ROWS)]
    pub grm_band_rows: usize,
    /// Scatter/gather: compute only part `P` of `K` (format `P/K`, 1-based),
    /// writing partitioned parquet under `grm_part=<P>/`; run `K` independent
    /// jobs and readers union the parts. In `dense` mode a part owns a
    /// contiguous, balanced subset of sample rows; in `screen-refine` (sparse)
    /// mode a part owns a disjoint slice of the lower-triangle sample-band-pair
    /// grid (bounding screen memory to the bands it touches). Parquet-only and a
    /// relatedness cutoff are required for `K>1`. Omit to compute the whole
    /// matrix in one part.
    #[arg(long = "grm-part")]
    pub grm_part: Option<String>,
    /// Force the diagonal to exactly `1.0` (SAIGE's `isDiagofKinSetAsOne`).
    #[arg(long = "diagonal-one", default_value_t = false)]
    pub diagonal_one: bool,
    /// Output formats (comma-separated): `parquet`, `saige-mtx`, `gcta-sp`,
    /// `gcta-bin` (dense only). Default: `parquet`.
    #[arg(long = "output-formats", default_value = embed_defaults::GRM_OUTPUT_FORMATS, value_parser = validate::parse_grm_output_formats)]
    pub output_formats: String,
    /// How existing output is handled. Default: `error-if-exists`, which
    /// refuses any existing planned output before compute. Whole-result
    /// parquet supports all three modes. Whole-result `saige-mtx`, `gcta-sp`
    /// and `gcta-bin` files, alone or mixed with parquet, support
    /// `error-if-exists` and `overwrite` only. `--grm-part` parts, parquet or
    /// GCTA, support all three; `append-skip-existing` keeps a part only when it
    /// finished (a parquet part's `_part_complete.json`, or every GCTA file
    /// present with consistent sizes) and refuses a partial one.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Canonical field names present on the command line. Not a clap parameter.
    /// See [`PcaArgs::occurrences`]. [`PartialEq`] ignores this field. The
    /// default expression lets generated `into_args` omit the field.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "pca")]
impl PartialEq for GrmArgs {
    fn eq(&self, other: &Self) -> bool {
        self.genetic_data == other.genetic_data
            && self.output == other.output
            && self.sample_set_id == other.sample_set_id
            && self.sample_list == other.sample_list
            && self.target_chromosomes == other.target_chromosomes
            && self.variants == other.variants
            && self.block_size == other.block_size
            && self.compute_mode == other.compute_mode
            && self.relatedness_cutoff == other.relatedness_cutoff
            && self.no_cutoff == other.no_cutoff
            && self.min_maf == other.min_maf
            && self.max_missing == other.max_missing
            && self.screen_markers == other.screen_markers
            && self.screen_seed == other.screen_seed
            && self.band_size == other.band_size
            && self.grm_band_rows == other.grm_band_rows
            && self.grm_part == other.grm_part
            && self.diagonal_one == other.diagonal_one
            && self.output_formats == other.output_formats
            && self.write_mode == other.write_mode
            && self.annotations == other.annotations
    }
}

#[cfg(feature = "pca")]
impl GrmArgs {
    pub fn with_required_paths(genetic_data: impl Into<String>, output: impl Into<String>) -> Self {
        Self {
            genetic_data: genetic_data.into(),
            output: output.into(),
            sample_set_id: embed_defaults::GRM_SAMPLE_SET_ID.to_string(),
            sample_list: None,
            target_chromosomes: None,
            variants: None,
            block_size: embed_defaults::GRM_BLOCK_SIZE,
            compute_mode: embed_defaults::GRM_COMPUTE_MODE.to_string(),
            relatedness_cutoff: embed_defaults::GRM_RELATEDNESS_CUTOFF,
            no_cutoff: false,
            min_maf: embed_defaults::GRM_MIN_MAF,
            max_missing: embed_defaults::GRM_MAX_MISSING_RATE,
            screen_markers: embed_defaults::GRM_NUM_SCREEN_MARKERS,
            screen_seed: embed_defaults::GRM_SCREEN_SEED,
            band_size: embed_defaults::GRM_BAND_SIZE,
            grm_band_rows: embed_defaults::GRM_BAND_ROWS,
            grm_part: None,
            diagonal_one: false,
            output_formats: embed_defaults::GRM_OUTPUT_FORMATS.to_string(),
            write_mode: WriteMode::default(),
            annotations: RunAnnotationArgs::default(),
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        }
    }

    /// Copy the occurrence set onto these args. `matches` is the `grm`
    /// subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::grm_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

/// Gather a scattered screen-refine GRM into a single flat sparse file.
///
/// A screen-refine `--grm-part P/K` scatter writes `grm_part=<P>/` parquet
/// partitions that a reader unions natively, but external tools (GCTA fastGWA,
/// SAIGE) consume a single `.grm.sp` / `.mtx`. This gathers the parts, unions +
/// sorts the cells by `(i, j)`, and writes one flat file. The authoritative
/// ordered sample-id list is read from `--genetic-data` (the source dataset).
#[cfg(feature = "pca")]
#[derive(Args, Debug, Clone)]
pub struct GrmGatherArgs {
    /// Scatter output root written by `grm --grm-part P/K` (the directory
    /// containing `grm/sample_set_id=<id>/grm_part=*/`).
    #[arg(long = "grm-input")]
    pub grm_input: String,
    /// Source Roar (parquet) genotype dataset, for the authoritative ordered
    /// sample-id list used to emit `.grm.id`.
    #[arg(long = "genetic-data")]
    pub genetic_data: String,
    /// Output root; the flat file(s) are written under `<output>/grm/`.
    #[arg(short, long)]
    pub output: String,
    /// Sample-set id whose partitions to gather (Hive `sample_set_id=<id>/`).
    #[arg(long = "sample-set-id", default_value = embed_defaults::GRM_SAMPLE_SET_ID)]
    pub sample_set_id: String,
    /// Comma-separated flat formats to emit: `gcta-sp`, `saige-mtx`.
    #[arg(long = "output-formats", default_value = "gcta-sp", value_parser = validate::parse_grm_gather_output_formats)]
    pub output_formats: String,
    /// How existing gathered files are handled: `error-if-exists` (default)
    /// refuses any of them before a part is read; `overwrite` replaces every
    /// file of each requested format. `append-skip-existing` is refused: a
    /// gathered fileset has no unit to skip.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Canonical field names present on the command line. Not a clap parameter.
    ///
    /// `grm-gather` is not in the occurrence codegen table. Filled by
    /// [`Self::set_occurrences`] with the same `CommandLine` predicate the
    /// generated extractors use. [`PartialEq`] ignores this field. The default
    /// expression lets a constructed value omit it.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line. The occurrence extractor
    /// excludes `threads`; the report still records `num_threads`.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config. `grm-gather` has
    /// no Python config; CLI parses leave this false.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "pca")]
impl PartialEq for GrmGatherArgs {
    fn eq(&self, other: &Self) -> bool {
        self.grm_input == other.grm_input
            && self.genetic_data == other.genetic_data
            && self.output == other.output
            && self.sample_set_id == other.sample_set_id
            && self.output_formats == other.output_formats
            && self.write_mode == other.write_mode
            && self.annotations == other.annotations
    }
}

#[cfg(feature = "pca")]
impl GrmGatherArgs {
    pub fn with_required_paths(
        grm_input: impl Into<String>,
        genetic_data: impl Into<String>,
        output: impl Into<String>,
    ) -> Self {
        Self {
            grm_input: grm_input.into(),
            genetic_data: genetic_data.into(),
            output: output.into(),
            sample_set_id: embed_defaults::GRM_SAMPLE_SET_ID.to_string(),
            output_formats: "gcta-sp".to_string(),
            write_mode: WriteMode::ErrorIfExists,
            annotations: RunAnnotationArgs::default(),
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        }
    }

    /// Copy command-line occurrences onto these args.
    ///
    /// `grm-gather` is not in the generated occurrence table. Presence uses the
    /// same predicate as the generated extractors: `contains_id` and
    /// `ValueSource::CommandLine`.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        const IDS: &[&str] = &[
            "grm_input",
            "genetic_data",
            "output",
            "sample_set_id",
            "output_formats",
            "write_mode",
        ];
        self.occurrences = IDS
            .iter()
            .copied()
            .filter(|id| crate::cli::argv::command_line_occurrence(matches, id))
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

/// KING-robust kinship (Manichaikul et al. 2010) over a Roar dataset.
#[cfg(feature = "pca")]
#[derive(Args, Debug, Clone)]
pub struct KingArgs {
    /// Input Roar (parquet) genotype dataset.
    #[arg(long = "genetic-data")]
    pub genetic_data: String,
    /// Output root for the KING parquet tables.
    #[arg(short, long)]
    pub output: String,
    /// Partition / file label written into every output.
    #[arg(long = "sample-set-id", default_value = embed_defaults::KING_SAMPLE_SET_ID)]
    pub sample_set_id: String,
    /// File of sample ids to restrict the analysis to: FAM (column 2, the
    /// individual id) or one id per line.
    #[arg(long = "sample-list")]
    pub sample_list: Option<String>,
    /// Chromosome allowlist, e.g. `chr21,chr22`.
    #[arg(long = "target-chromosomes")]
    pub target_chromosomes: Option<String>,
    /// File of variant ids (one per line).
    #[arg(long = "variants")]
    pub variants: Option<String>,
    /// Variants per streaming block.
    #[arg(long = "block-size", default_value_t = embed_defaults::KING_BLOCK_SIZE)]
    pub block_size: usize,
    /// Write the pairwise table under `king/` (default on).
    #[arg(
        long = "make-king-table",
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set
    )]
    pub make_king_table: bool,
    /// Write the lower-triangle matrix under `king_matrix/`.
    #[arg(long = "make-king", default_value_t = false)]
    pub make_king: bool,
    /// Write greedy relatedness prune under `king_cutoff/`.
    #[arg(long = "king-cutoff")]
    pub king_cutoff: Option<f64>,
    /// Keep table rows with kinship >= this value.
    #[arg(long = "king-table-filter")]
    pub king_table_filter: Option<f64>,
    /// Cap on resident genotypes plus one pair stripe, in MiB.
    /// Omit to use a quarter of detected RAM, at least 2048 MiB. A finite
    /// `--king-table-filter` or a cutoff-only run refuses to start when the
    /// dense matrix plus one pair-row exceeds this budget.
    #[arg(long = "king-memory-mib")]
    pub king_memory_mib: Option<usize>,
    /// Emit raw genotype-class counts instead of proportions.
    #[arg(long = "counts", default_value_t = false)]
    pub counts: bool,
    /// Restrict the table to same-FID pairs.
    #[arg(long = "rel-check", conflicts_with = "concordance_check")]
    pub rel_check: bool,
    /// Restrict the table to same FID and IID.
    #[arg(long = "concordance-check", conflicts_with = "rel_check")]
    pub concordance_check: bool,
    /// How an existing output partition is handled. Default: `error-if-exists`.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Canonical field names present on the command line. Not a clap parameter.
    ///
    /// Filled by [`Self::set_occurrences`] from `king_occurrences` before
    /// `king::run`. Empty for a constructed `KingArgs`. Python passes
    /// `KingConfig::explicit_parameters()` beside the args. [`PartialEq`]
    /// ignores this field. The default expression lets generated `into_args`
    /// omit the field.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`; the
    /// report still records `num_threads`.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config. CLI parses leave
    /// it false. [`PartialEq`] ignores it, with the occurrence fields.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "pca")]
impl PartialEq for KingArgs {
    fn eq(&self, other: &Self) -> bool {
        self.genetic_data == other.genetic_data
            && self.output == other.output
            && self.sample_set_id == other.sample_set_id
            && self.sample_list == other.sample_list
            && self.target_chromosomes == other.target_chromosomes
            && self.variants == other.variants
            && self.block_size == other.block_size
            && self.make_king_table == other.make_king_table
            && self.make_king == other.make_king
            && self.king_cutoff == other.king_cutoff
            && self.king_table_filter == other.king_table_filter
            && self.king_memory_mib == other.king_memory_mib
            && self.counts == other.counts
            && self.rel_check == other.rel_check
            && self.concordance_check == other.concordance_check
            && self.write_mode == other.write_mode
            && self.annotations == other.annotations
    }
}

#[cfg(feature = "pca")]
impl KingArgs {
    pub fn with_required_paths(genetic_data: impl Into<String>, output: impl Into<String>) -> Self {
        Self {
            genetic_data: genetic_data.into(),
            output: output.into(),
            sample_set_id: embed_defaults::KING_SAMPLE_SET_ID.to_string(),
            sample_list: None,
            target_chromosomes: None,
            variants: None,
            block_size: embed_defaults::KING_BLOCK_SIZE,
            make_king_table: true,
            make_king: false,
            king_cutoff: None,
            king_table_filter: None,
            king_memory_mib: None,
            counts: false,
            rel_check: false,
            concordance_check: false,
            write_mode: WriteMode::default(),
            annotations: RunAnnotationArgs::default(),
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        }
    }

    /// Copy the occurrence set onto these args. `matches` is the `king`
    /// subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::king_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

#[cfg(feature = "variant-qc")]
#[derive(Args, Debug, Clone)]
pub struct VariantQcArgs {
    /// Roar genotype dataset to summarize (local path or `gs://`).
    #[arg(long = "genetic-data")]
    pub genetic_data: String,
    /// Directory for the variant-QC tables and the metadata sidecar.
    #[arg(short, long)]
    pub output: String,
    /// Also emit the implicit `all_samples` set. Default: on when no named set
    /// is given, off when `--sample-set` or `--sample-set-config` is set.
    #[arg(long = "all-samples")]
    pub all_samples: bool,
    /// Also compute Hardy-Weinberg exact p-values. Default: off.
    #[arg(long = "hwe")]
    pub hwe: bool,
    /// Variants decoded per batch, at least 1. Default: 10000.
    #[arg(
        long = "batch-size",
        default_value_t = 10_000,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..)
    )]
    pub batch_size: usize,
    /// Multi-ancestry JSONL config (same format as `gwas`). Each line's
    /// `sample_set_id` becomes the output `sample_set_id` partition.
    #[arg(long = "sample-set-config")]
    pub sample_set_config: Option<String>,
    /// Named sample set `NAME=PATH` (repeatable; same format as
    /// `gwas --sample-set`). `NAME` becomes the output `sample_set_id`.
    /// The file is FAM (column 2, the individual id) or one id per line.
    #[arg(long = "sample-set", value_name = "SAMPLE_SET=PATH", action = clap::ArgAction::Append)]
    pub sample_set: Vec<String>,
    /// Include the missing-call sample-id list on each row. Default: off.
    #[arg(long = "missing-sample-ids")]
    pub missing_sample_ids: bool,
    /// Include the hom-ref sample-id list on each row. Default: off.
    #[arg(long = "ref-sample-ids")]
    pub ref_sample_ids: bool,
    /// Include per-genotype sample-id lists on each row. Default: off.
    #[arg(long = "sample-ids")]
    pub sample_ids: bool,
    /// File of variant ids (one per line) to restrict the report to.
    #[arg(long = "variant-list")]
    pub variant_list: Option<String>,
    /// Comma-separated `chr:start-end` intervals (1-based, inclusive), or a
    /// file with one interval per line. Row groups outside every interval are
    /// not read. Combined with `--variant-list`, a variant must satisfy both.
    #[arg(long = "region", value_name = "REGIONS")]
    pub region: Option<String>,
    /// Comma-separated ROAR chromosome partitions to read (e.g. `chr21,chr22`).
    /// Omit to read every chromosome. A per-chromosome job uses this with
    /// `--write-mode append-skip-existing` so concurrent writers share one
    /// output without building a variant list.
    #[arg(long = "chromosomes")]
    pub chromosomes: Option<String>,
    /// How existing `sample_set_id`/`chrom` partitions are handled.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Canonical field names present on the command line. Not a clap parameter.
    ///
    /// Filled by [`Self::set_occurrences`] before `variant_qc::run`. Empty for
    /// a constructed value. [`PartialEq`] ignores this field so the generated
    /// clap round-trip stays green. The default expression lets generated
    /// `into_args` omit the field.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "variant-qc")]
impl PartialEq for VariantQcArgs {
    fn eq(&self, other: &Self) -> bool {
        self.genetic_data == other.genetic_data
            && self.output == other.output
            && self.all_samples == other.all_samples
            && self.hwe == other.hwe
            && self.batch_size == other.batch_size
            && self.sample_set_config == other.sample_set_config
            && self.sample_set == other.sample_set
            && self.missing_sample_ids == other.missing_sample_ids
            && self.ref_sample_ids == other.ref_sample_ids
            && self.sample_ids == other.sample_ids
            && self.variant_list == other.variant_list
            && self.region == other.region
            && self.chromosomes == other.chromosomes
            && self.write_mode == other.write_mode
            && self.annotations == other.annotations
    }
}

#[cfg(feature = "variant-qc")]
impl VariantQcArgs {
    /// Copy the occurrence set onto these args. `matches` is the `variant-qc`
    /// subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::variant_qc_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

#[cfg(feature = "sample-qc")]
#[derive(Args, Debug, Clone)]
pub struct SampleQcArgs {
    #[arg(long = "genetic-data")]
    pub genetic_data: String,
    #[arg(short, long)]
    pub output: String,
    /// Evaluate the whole stored cohort as a sample set named `all_samples`.
    /// Implied when no `--sample-set` is given.
    #[arg(long = "all-samples")]
    pub all_samples: bool,
    /// Named sample set `NAME=PATH` (repeatable). `NAME` becomes the output
    /// `sample_set_id`. The file is FAM (column 2, the individual id) or one
    /// id per line.
    #[arg(long = "sample-set", value_name = "SAMPLE_SET=PATH", action = clap::ArgAction::Append)]
    pub sample_set: Vec<String>,
    /// Restrict to the variant ids listed in this file.
    #[arg(long = "variant-list")]
    pub variant_list: Option<String>,
    /// Comma-separated ROAR chromosome partitions to read (e.g. `chr21,chr22`).
    /// Omit to read every chromosome.
    #[arg(long = "chromosomes")]
    pub chromosomes: Option<String>,
    /// Variants decoded per batch, at least 1.
    #[arg(
        long = "batch-size",
        default_value_t = 10_000,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..)
    )]
    pub batch_size: usize,
    /// Cap on per-sample accumulator memory, in MiB. Omit to use a quarter of
    /// usable RAM, at least 2048 MiB. The run refuses to start when one
    /// accumulator does not fit; fewer accumulators than threads only slows it.
    #[arg(long = "sample-qc-memory-mib")]
    pub sample_qc_memory_mib: Option<usize>,
    /// How existing `sample_set_id` partitions are handled.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Canonical field names present on the command line. Not a clap parameter.
    ///
    /// Filled by [`Self::set_occurrences`] before `sample_qc::run`. Empty for
    /// a constructed value. [`PartialEq`] ignores this field so the generated
    /// clap round-trip stays green. The default expression lets generated
    /// `into_args` omit the field.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "sample-qc")]
impl PartialEq for SampleQcArgs {
    fn eq(&self, other: &Self) -> bool {
        self.genetic_data == other.genetic_data
            && self.output == other.output
            && self.all_samples == other.all_samples
            && self.sample_set == other.sample_set
            && self.variant_list == other.variant_list
            && self.chromosomes == other.chromosomes
            && self.batch_size == other.batch_size
            && self.sample_qc_memory_mib == other.sample_qc_memory_mib
            && self.write_mode == other.write_mode
            && self.annotations == other.annotations
    }
}

#[cfg(feature = "sample-qc")]
impl SampleQcArgs {
    /// Copy the occurrence set onto these args. `matches` is the `sample-qc`
    /// subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::sample_qc_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

#[cfg(feature = "variant-filter")]
#[derive(Args, Debug, Clone)]
pub struct VariantFilterArgs {
    /// Source Roar dataset to filter.
    #[arg(short, long = "input")]
    pub input: String,
    /// Destination directory for the filtered Roar dataset.
    #[arg(short, long)]
    pub output: String,
    /// File of sample ids to keep: FAM (column 2, the individual id) or one
    /// id per line.
    #[arg(long = "include-samples")]
    pub include_samples: Option<String>,
    /// File of sample ids to drop, applied after `--include-samples`: FAM
    /// (column 2, the individual id) or one id per line.
    #[arg(long = "exclude-samples")]
    pub exclude_samples: Option<String>,
    /// Variant ids to keep: a file (one id per line), an `ld-prune` output
    /// root, or one `sample_set_id=` partition of it.
    #[arg(long = "variant-list")]
    pub variant_list: Option<String>,
    /// Comma-separated `chr:start-end` intervals (1-based, inclusive), or a
    /// file with one interval per line. Row groups outside every interval are
    /// not read. Combined with `--variant-list`, a variant must satisfy both.
    #[arg(long = "region", value_name = "REGIONS")]
    pub region: Option<String>,
    /// MAC, MAF, and missingness bounds. Computed over `--qc-samples`, or over
    /// the exported cohort when that flag is omitted.
    #[command(flatten)]
    pub variant_qc: VariantQcThresholdArgs,
    /// Drop variants whose HWE p-value is below this threshold.
    #[arg(long = "min-hwe")]
    pub min_hwe: Option<f64>,
    /// Sample-id file over which the MAC/MAF/missingness/HWE thresholds are
    /// computed: FAM (column 2, the individual id) or one id per line. Omit
    /// to compute them over the exported cohort.
    #[arg(long = "qc-samples")]
    pub qc_samples: Option<String>,
    /// Variant rows per parquet batch. Default: 1000.
    #[arg(long = "rows-per-batch", default_value_t = 1000)]
    pub rows_per_batch: usize,
    /// Batches written to each parquet file. Default: 10.
    #[arg(long = "batches-per-file", default_value_t = 10)]
    pub batches_per_file: usize,
    /// Compression for the genotype column: `zstd` (default), `uncompressed`, or `snappy`.
    #[arg(
        long = "genotype-compression",
        value_parser = clap::value_parser!(GenotypeColumnCompression),
        default_value_t = GenotypeColumnCompression::default()
    )]
    pub genotype_compression: GenotypeColumnCompression,
    /// How an existing output partition is handled. Default: `error-if-exists`.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    /// Sample resident-memory / CPU during the run. Default: off.
    #[arg(long = "resource-profile")]
    pub resource_profile: bool,
    /// Resource profiling sample interval (seconds). Default: 10.
    #[arg(long = "resource-profile-interval", default_value_t = 10.0)]
    pub resource_profile_interval: f64,
    /// Path for the resource-profile time series (parquet).
    #[arg(long = "resource-profile-output-timeseries")]
    pub resource_profile_output_timeseries: Option<String>,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Canonical field names present on the command line. Not a clap parameter.
    ///
    /// Filled by [`Self::set_occurrences`] from `variant_filter_occurrences`
    /// before `variant_filter::run`. Empty for a constructed value. Python
    /// passes `VariantFilterConfig::explicit_parameters()` beside the args.
    /// [`PartialEq`] ignores this field. The default expression lets generated
    /// `into_args` omit the field.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`; the
    /// report still records `num_threads`.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config. CLI parses leave
    /// it false. [`PartialEq`] ignores it, with the occurrence fields.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "variant-filter")]
impl PartialEq for VariantFilterArgs {
    fn eq(&self, other: &Self) -> bool {
        self.input == other.input
            && self.output == other.output
            && self.include_samples == other.include_samples
            && self.exclude_samples == other.exclude_samples
            && self.variant_list == other.variant_list
            && self.region == other.region
            && self.variant_qc == other.variant_qc
            && self.min_hwe == other.min_hwe
            && self.qc_samples == other.qc_samples
            && self.rows_per_batch == other.rows_per_batch
            && self.batches_per_file == other.batches_per_file
            && self.genotype_compression == other.genotype_compression
            && self.write_mode == other.write_mode
            && self.resource_profile == other.resource_profile
            && self.resource_profile_interval == other.resource_profile_interval
            && self.resource_profile_output_timeseries == other.resource_profile_output_timeseries
            && self.annotations == other.annotations
    }
}

#[cfg(feature = "variant-filter")]
impl VariantFilterArgs {
    /// Copy the occurrence set onto these args. `matches` is the
    /// `variant-filter` subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::variant_filter_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

/// Arguments for `empiroar experimental sample`.
///
/// Draws a reproducible random genome-wide subset of variants and writes a new
/// optimized ROAR. Exactly one of `--count`/`--fraction` selects the mode;
/// `--count` gives an exact uniform-without-replacement sample (PLINK
/// `--thin-count`), `--fraction` an independent Bernoulli keep per variant
/// (Hail `sample_rows` / PLINK `--thin`). Selection is a pure function of
/// `(seed, variant_id)`, so it is reproducible across layouts and machines.
#[cfg(feature = "sample")]
#[derive(Args, Debug, Clone)]
pub struct SampleArgs {
    /// Source Roar dataset to sample from.
    #[arg(short, long = "input")]
    pub input: String,
    /// Destination directory for the sampled Roar dataset.
    #[arg(short, long)]
    pub output: String,
    /// Keep exactly this many variants (uniform without replacement). Mutually
    /// exclusive with `--fraction`.
    #[arg(long = "count", conflicts_with = "fraction")]
    pub count: Option<usize>,
    /// Keep each variant independently with this probability in (0, 1].
    /// Mutually exclusive with `--count`.
    ///
    /// Like `--count`, selection is resolved in an identity-only pass (variant
    /// ids only, never genotypes) and the kept set drives the same
    /// position-pruned write path, so cost scales with how much is retained
    /// rather than the panel size.
    #[arg(long = "fraction")]
    pub fraction: Option<f64>,
    /// Seed keying the per-variant hash; fix it for reproducible samples.
    #[arg(long = "seed", default_value_t = 0)]
    pub seed: u64,
    /// Variant rows per parquet batch. Default: 1000.
    #[arg(long = "rows-per-batch", default_value_t = 1000)]
    pub rows_per_batch: usize,
    /// Batches written to each parquet file. Default: 10.
    #[arg(long = "batches-per-file", default_value_t = 10)]
    pub batches_per_file: usize,
    /// Compression for the genotype column: `zstd` (default), `uncompressed`, or `snappy`.
    #[arg(
        long = "genotype-compression",
        value_parser = clap::value_parser!(GenotypeColumnCompression),
        default_value_t = GenotypeColumnCompression::default()
    )]
    pub genotype_compression: GenotypeColumnCompression,
    /// How an existing output partition is handled. Default: `error-if-exists`.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    /// Sample resident-memory / CPU during the run. Default: off.
    #[arg(long = "resource-profile")]
    pub resource_profile: bool,
    /// Resource profiling sample interval (seconds). Default: 10.
    #[arg(long = "resource-profile-interval", default_value_t = 10.0)]
    pub resource_profile_interval: f64,
    /// Path for the resource-profile time series (parquet).
    #[arg(long = "resource-profile-output-timeseries")]
    pub resource_profile_output_timeseries: Option<String>,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Canonical field names present on the command line. Not a clap parameter.
    ///
    /// Filled by [`Self::set_occurrences`] from `sample_occurrences` before
    /// `sample::run`. Empty for a constructed value. Python passes
    /// `SampleConfig::explicit_parameters()` beside the args. [`PartialEq`]
    /// ignores this field. The default expression lets generated `into_args`
    /// omit the field.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`; the
    /// report still records `num_threads`.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config. CLI parses leave
    /// it false. [`PartialEq`] ignores it, with the occurrence fields.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "sample")]
impl PartialEq for SampleArgs {
    fn eq(&self, other: &Self) -> bool {
        self.input == other.input
            && self.output == other.output
            && self.count == other.count
            && self.fraction == other.fraction
            && self.seed == other.seed
            && self.rows_per_batch == other.rows_per_batch
            && self.batches_per_file == other.batches_per_file
            && self.genotype_compression == other.genotype_compression
            && self.write_mode == other.write_mode
            && self.resource_profile == other.resource_profile
            && self.resource_profile_interval == other.resource_profile_interval
            && self.resource_profile_output_timeseries == other.resource_profile_output_timeseries
            && self.annotations == other.annotations
    }
}

#[cfg(feature = "sample")]
impl SampleArgs {
    /// Copy the occurrence set onto these args. `matches` is the `sample`
    /// subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::sample_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

/// Arguments for `empiroar ld-prune`.
///
/// Per-sample-set output mode only (this iteration): for each configured
/// sample set, emit
/// `sample_set_id=<id>/chrom=<chrom>/{prune.in,prune.out,clusters.tsv}`
/// under `--output`. Run counters land in
/// `{output}/metadata/ld_prune_run__{run_id}.jsonl`. Writing a pruned Roar
/// dataset is deferred to a follow-up command.
#[cfg(feature = "ld")]
#[derive(Args, Debug, Clone)]
pub struct LdPruneArgs {
    /// Input Roar parquet directory (local or `gs://`).
    #[arg(long = "genetic-data")]
    pub genetic_data: String,
    /// Output directory. Each chromosome is written under
    /// `sample_set_id=<id>/chrom=<chrom>/`.
    #[arg(short, long)]
    pub output: String,
    /// Maximum r² between any retained pair within the window.
    #[arg(long = "r2", default_value_t = 0.1, value_parser = validate::parse_closed_unit)]
    pub r2: f64,
    /// Physical window in kilobases.
    #[arg(long = "window-kb", default_value_t = 10_000, value_parser = validate::parse_positive_u32)]
    pub window_kb: u32,
    /// Maximum number of in-window survivors to compare against each
    /// incoming variant (look-back cap).
    #[arg(long = "window-variants", default_value_t = 1024, value_parser = validate::parse_window_variants)]
    pub window_variants: usize,
    /// Per-chromosome scan strategy. `greedy` (default) is the sequential
    /// streaming scan, one chromosome per thread; `parallel` splits one
    /// chromosome across the thread pool. A one-chromosome run, including
    /// `--target-chromosomes` of a single chromosome, should pass
    /// `--prune-mode parallel` so that pool is used. These two are
    /// byte-identical and reproduce the `plink --indep-pairwise` kept set
    /// on the validation fixtures.
    /// `approx-mis` is a deterministic parallel true-MIS engine that
    /// deliberately does NOT: it keeps a maximal independent set (often a few
    /// more variants) and parallelizes within a chromosome even in
    /// variant-count mode.
    #[arg(long = "prune-mode", value_enum, default_value_t = PruneMode::default())]
    pub prune_mode: PruneMode,
    /// Anchors per Phase 1 / Phase 2 batch for `--prune-mode parallel`.
    /// `0` (default) selects a fixed 256, which is near-optimal across both
    /// window modes (smaller batches cut redundant `pair_r2` work and
    /// improve decode/compute overlap; below ~64 there is too little
    /// parallel width per batch). Override only for tuning experiments.
    /// Ignored when `--prune-mode greedy`.
    #[arg(long = "prune-batch-size", default_value_t = 0)]
    pub prune_batch_size: usize,
    /// Capacity of the background block-decode prefetch queue, in blocks.
    /// `0` (default) selects the strategy default: `parallel` -> 2, so
    /// decode overlaps with Phase 1 on a background thread; `greedy` -> 1
    /// (synchronous, no extra thread — greedy uses outer cross-chromosome
    /// parallelism). `1` forces synchronous decode for both. `>= 2`
    /// enables the prefetching source with that channel capacity.
    #[arg(long = "prune-prefetch-depth", default_value_t = 0)]
    pub prune_prefetch_depth: usize,
    /// How many blocks the prefetching source decodes concurrently
    /// (within-chrom engines `parallel` / `approx-mis` only). `0` (default)
    /// = auto (`min(threads, 8)`); `1` reproduces the serial single-thread
    /// decode baseline. Block decode is CPU-bound and parallelizes ~3x,
    /// shrinking the serial-decode part of the per-chromosome setup floor.
    /// No effect with `--prune-mode greedy` (it decodes synchronously and
    /// parallelizes across chromosomes). Mainly a tuning/benchmark knob.
    #[arg(long = "prune-decode-width", default_value_t = 0)]
    pub prune_decode_width: usize,
    /// Interior blocks per tile for `--prune-mode parallel-tiling`. `0`
    /// (default) selects an auto value. Smaller tiles bound peak memory
    /// (a wave holds ~threads x (tile + 2 halo) blocks) at the cost of
    /// more halo re-decode. Ignored by other modes.
    #[arg(long = "prune-tile-blocks", default_value_t = 0)]
    pub prune_tile_blocks: usize,
    /// Halo blocks on each side of a tile for `--prune-mode parallel-tiling`
    /// (cascade absorption + forward window). `0` (default) = auto (1
    /// block, > 2x window). The boundary verifier widens it if ever
    /// insufficient. Ignored by other modes.
    #[arg(long = "prune-tile-halo-blocks", default_value_t = 0)]
    pub prune_tile_halo_blocks: usize,
    /// Interior blocks per WAVE for `--prune-mode parallel-tiling`. `0`
    /// (default) = auto. This is the peak-MEMORY knob: one wave window of
    /// decoded genotypes is resident at a time (bounded, WGS-safe); within
    /// a wave many fine sub-tiles run over the shared resident cache.
    /// Larger waves = more memory, fewer wave boundaries. Ignored by other
    /// modes.
    #[arg(long = "prune-wave-blocks", default_value_t = 0)]
    pub prune_wave_blocks: usize,
    /// Hidden diagnostic: when set, append every conflicting pair the
    /// pruner decides to this TSV file. Schema: `chrom, scanner_seq,
    /// scanner_id, scanner_pos, scanner_maf, partner_seq, partner_id,
    /// partner_pos, partner_maf, r2, outcome`, where the scanner is the
    /// earlier seq and outcome is `scanner_dies` or `partner_dies`. Used
    /// to diff the decision sequence against another tool's observed
    /// output when kept sets drift. Off by default.
    #[arg(long = "debug-decisions", hide = true)]
    pub debug_decisions: Option<String>,
    /// Packed-bit-plane dense LD kernel policy.
    /// `auto` (default) — enabled on every supported target (NEON on
    ///   aarch64, runtime-detected AVX2 on x86_64, scalar fallback
    ///   elsewhere); see `crate::packed_dense` for the kernel.
    /// `on` — force enable (also useful for benchmarks).
    /// `off` — disable; every pair takes the canonical croaring kernel.
    /// All three modes produce byte-identical kept/pruned/cluster
    /// output, asserted at every test layer.
    #[arg(long = "dense-fast-path", value_enum, default_value_t = DenseFastPath::default())]
    pub dense_fast_path: DenseFastPath,
    /// Which variants get packed bit-planes when the dense fast path is
    /// on. `all` (default) packs every QC-passing variant; `gated` packs
    /// only dense or has-missing variants (skips sparse missing-free
    /// ones). Output-identical; `gated` trades a small no-missing
    /// packing/memory win and is identical to `all` whenever every
    /// variant is dense or carries missingness.
    #[arg(long = "ld-pack-mode", value_enum, default_value_t = PackMode::default())]
    pub ld_pack_mode: PackMode,
    /// Skip pairs whose genotype r² upper bound, computed from each
    /// variant's hom-ref / het / hom-alt counts, is below `--r2`.
    /// `exact` (default) skips only pairs where both variants are
    /// missing-free. `fast` also skips pairs with missing calls when a
    /// bound over the missing calls (from carrier counts for two rare
    /// variants, from genotype counts otherwise) shows the pair cannot reach
    /// the threshold, which is faster on cohorts with missing data. Both are guaranteed:
    /// output is identical to `off`, which computes every pair. Applies to
    /// every prune mode.
    #[arg(long = "r2-bound-skip", value_enum, default_value_t = R2BoundSkip::default())]
    pub r2_bound_skip: R2BoundSkip,
    /// MAC, MAF, and missingness bounds, evaluated on each sample set before
    /// pruning. A single-ancestry run uses `--include-samples`, or every
    /// sample when that flag is omitted.
    #[command(flatten)]
    pub variant_qc: VariantQcThresholdArgs,
    /// Multi-ancestry JSONL config (same format as `gwas`).
    #[arg(long = "sample-set-config")]
    pub sample_set_config: Option<String>,
    /// Per-sample-set override `NAME=PATH` (repeatable; FAM, column 2, or one
    /// id per line; same format as `gwas --sample-set`).
    #[arg(long = "sample-set", value_name = "SAMPLE_SET=PATH", action = clap::ArgAction::Append)]
    pub sample_set: Vec<String>,
    /// Single-ancestry shorthand: compute LD/QC on the samples in this
    /// file (FAM, column 2, or one id per line). Mutually exclusive with
    /// `--sample-set-config` / `--sample-set`.
    #[arg(long = "include-samples", conflicts_with_all = ["sample_set_config", "sample_set"])]
    pub include_samples: Option<String>,
    /// Restrict pruning candidates to variants in this file (one ID per
    /// line). Useful for comparing against externally pre-filtered sets.
    #[arg(long = "variant-list")]
    pub variant_list: Option<String>,
    /// Optional chromosome allowlist (CSV; e.g. `chr21,chr22`).
    #[arg(long = "target-chromosomes")]
    pub target_chromosomes: Option<String>,
    /// How an existing chromosome partition is handled.
    /// `append-skip-existing` claims the unoccupied chromosomes this run will
    /// write, under each `sample_set_id=` directory, before genotypes are read.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Enable resource profiling (RSS/CPU samples).
    #[arg(long = "resource-profile")]
    pub resource_profile: bool,
    /// Resource profiling sample interval (seconds).
    #[arg(long = "resource-profile-interval", default_value_t = 10.0)]
    pub resource_profile_interval: f64,
    /// Path to write the resource profile time series (parquet).
    #[arg(long = "resource-profile-output-timeseries")]
    pub resource_profile_output_timeseries: Option<String>,
    /// Canonical field names present on the command line. Not a clap parameter.
    ///
    /// Filled by [`Self::set_occurrences`] from `ld_prune_occurrences` before
    /// `ld_prune::run`. Empty for a constructed `LdPruneArgs` (Python
    /// `into_args`, tests): those callers have no `ArgMatches`. Python passes
    /// `LdPruneConfig::explicit_parameters()` beside the args instead of
    /// through this field. [`PartialEq`] ignores this field so the generated
    /// clap round-trip stays green.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`; the
    /// report still records `num_threads`.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config. CLI parses leave
    /// it false. [`PartialEq`] ignores it, with the occurrence fields.
    #[arg(skip = false)]
    pub from_python: bool,
}

/// Arguments for `empiroar ld-clump`.
///
/// Consumes association p-values (empiroar GWAS Parquet by default, or a
/// PLINK-style delimited table via `--assoc`) plus genotype LD. The lead
/// set is the lexicographically-first maximal independent set of the
/// per-chromosome conflict graph (`p <= clump_p1` vertices; edges within
/// `clump_kb` with `r2 > --r2`); `--clump-mode greedy` and `parallel`
/// produce identical clumps. Per `(sample_set, phenotype)` unit, writes
/// `<ss>__<pheno>` `.clumps.parquet`, `.clumps.tsv`, and `.clumped` under
/// `--output`. The `.clumped` file uses the PLINK 1.9 header. `SP2` is
/// `variant_id(1)` for the single p-value source. `TOTAL` and the
/// histogram count only assigned members with `p < --clump-p2`, not every
/// r² partner in the window, so the file is not a PLINK drop-in. Run
/// counters land in `{output}/metadata/ld_clump_run__{run_id}.jsonl`.
#[cfg(feature = "ld")]
#[derive(Args, Debug, Clone)]
pub struct LdClumpArgs {
    /// Input Roar parquet directory used as the LD reference (local or `gs://`).
    #[arg(long = "genetic-data")]
    pub genetic_data: String,
    /// empiroar GWAS results parquet root (hive-partitioned). Mutually
    /// exclusive with `--assoc`.
    #[arg(long = "gwas-results")]
    pub gwas_results: Option<String>,
    /// PLINK-style delimited association table (`.assoc`, `.glm`, …) as the
    /// p-value source. Mutually exclusive with `--gwas-results`.
    #[arg(long = "assoc")]
    pub assoc: Option<String>,
    /// Arbitrary (optionally Hive-partitioned) Parquet root as the p-value
    /// source, with user-mapped column names (`--parquet-*-field`). Accepts a
    /// local path or a remote object-store root (`s3://`, `gs://`); remote
    /// roots are listed in a single object-store call. Mutually exclusive with
    /// `--gwas-results` / `--assoc`.
    #[arg(long = "parquet-results")]
    pub parquet_results: Option<String>,
    /// Variant-id column in `--parquet-results` (must match the genotype
    /// Roar ids). Provide this OR `--parquet-ref-field`/`--parquet-alt-field`
    /// to compose the id from `chrom:pos:ref:alt`.
    #[arg(long = "parquet-variant-id-field")]
    pub parquet_variant_id_field: Option<String>,
    /// Reference-allele column in `--parquet-results`, used with
    /// `--parquet-alt-field` to compose the id when no
    /// `--parquet-variant-id-field` is given.
    #[arg(long = "parquet-ref-field")]
    pub parquet_ref_field: Option<String>,
    /// Alternate-allele column in `--parquet-results`, used with
    /// `--parquet-ref-field` to compose the id when no
    /// `--parquet-variant-id-field` is given.
    #[arg(long = "parquet-alt-field")]
    pub parquet_alt_field: Option<String>,
    /// P-value column in `--parquet-results`. Required with
    /// `--parquet-results`.
    #[arg(long = "parquet-p-field")]
    pub parquet_p_field: Option<String>,
    /// Chromosome column in `--parquet-results`. Required with
    /// `--parquet-results`.
    #[arg(long = "parquet-chrom-field")]
    pub parquet_chrom_field: Option<String>,
    /// Position (base-pair) column in `--parquet-results`. Required with
    /// `--parquet-results`.
    #[arg(long = "parquet-pos-field")]
    pub parquet_pos_field: Option<String>,
    /// Optional effect-size (beta/OR) column in `--parquet-results`, carried
    /// through to the clump output `lead_effect_size`.
    #[arg(long = "parquet-effect-size-field")]
    pub parquet_effect_size_field: Option<String>,
    /// Optional per-row phenotype grouping column in `--parquet-results`. When
    /// absent, all rows group under `--assoc-phenotype` (or the matching Hive
    /// path segment).
    #[arg(long = "parquet-phenotype-field")]
    pub parquet_phenotype_field: Option<String>,
    /// Optional per-row sample-set grouping column in `--parquet-results`.
    /// When absent, all rows group under `--assoc-sample-set` (or the
    /// matching Hive path segment).
    #[arg(long = "parquet-sample-set-field")]
    pub parquet_sample_set_field: Option<String>,
    /// Variant-id column in the `--assoc` table.
    #[arg(long = "clump-id-field", default_value = "SNP")]
    pub clump_id_field: String,
    /// P-value column in the `--assoc` table.
    #[arg(long = "clump-p-field", default_value = "P")]
    pub clump_p_field: String,
    /// Optional chromosome column in the `--assoc` table (otherwise parsed
    /// from the variant id).
    #[arg(long = "clump-chrom-field")]
    pub clump_chrom_field: Option<String>,
    /// Optional position column in the `--assoc` table (otherwise parsed
    /// from the variant id).
    #[arg(long = "clump-pos-field")]
    pub clump_pos_field: Option<String>,
    /// `sample_set_id` recorded for an `--assoc` run (text input has no
    /// partitioning). Also selects the matching `--sample-set` LD reference.
    #[arg(long = "assoc-sample-set", default_value = "all_samples")]
    pub assoc_sample_set: String,
    /// `phenotype_id` recorded for an `--assoc` run.
    #[arg(long = "assoc-phenotype", default_value = "phenotype")]
    pub assoc_phenotype: String,
    /// Output directory. Per-unit files are written with `<ss>__<pheno>`
    /// filename prefixes.
    #[arg(short, long)]
    pub output: String,
    /// Index (lead) significance threshold (PLINK `--clump-p1`).
    #[arg(long = "clump-p1", default_value_t = 1e-4, value_parser = validate::parse_closed_unit)]
    pub clump_p1: f64,
    /// Member / reporting significance threshold (PLINK `--clump-p2`).
    #[arg(long = "clump-p2", default_value_t = 1e-2, value_parser = validate::parse_closed_unit)]
    pub clump_p2: f64,
    /// Minimum genotypic r² for clump membership (PLINK `--clump-r2`).
    #[arg(long = "r2", default_value_t = 0.5, value_parser = validate::parse_closed_unit)]
    pub r2: f64,
    /// Clump window in kilobases (PLINK `--clump-kb`; radius `kb*1000-1`).
    #[arg(long = "clump-kb", default_value_t = 250, value_parser = validate::parse_positive_u32)]
    pub clump_kb: u32,
    /// Lead-selection strategy. `greedy` (default) is the documented
    /// single-threaded index sweep, which lets the runner clump a unit's
    /// chromosomes in parallel — best for phenome-wide runs. `parallel` is the
    /// deterministic parallel priority-MIS (parallel within a chromosome).
    /// Both produce identical clumps.
    #[arg(long = "clump-mode", value_enum, default_value_t = empiroar_ld::ld_clump::ClumpMode::default())]
    pub clump_mode: empiroar_ld::ld_clump::ClumpMode,
    /// Skip pairs whose genotype r² upper bound, computed from each
    /// variant's hom-ref / het / hom-alt counts, is below `--r2`.
    /// `exact` (default) skips only pairs where both variants are
    /// missing-free. `fast` also skips pairs with missing calls when a
    /// bound over the missing calls (from carrier counts for two rare
    /// variants, from genotype counts otherwise) shows the pair cannot reach
    /// the threshold, which is faster on cohorts with missing data. Both are guaranteed:
    /// output is identical to `off`, which computes every pair.
    #[arg(long = "r2-bound-skip", value_enum, default_value_t = R2BoundSkip::default())]
    pub r2_bound_skip: R2BoundSkip,
    /// Restrict to these phenotype ids (CSV; matches GWAS `phenotype_id`).
    /// Applied at discovery time, so unmatched partitions are never opened —
    /// the "run a small set first, then scale" lever for a mega-run.
    #[arg(long = "phenotype")]
    pub phenotype: Option<String>,
    /// Restrict to the phenotype ids listed in this file (one per line).
    /// Merged with `--phenotype`; use for large selections. Applied at
    /// discovery time.
    #[arg(long = "phenotype-list")]
    pub phenotype_list: Option<String>,
    /// Output layout: `flat` (default; one file set per unit) or `hive`
    /// (a `sample_set_id=…/phenotype_id=…/clumps.parquet` dataset for
    /// genome-wide / phenome-wide runs). The `.clumped` companion is not a
    /// PLINK 1.9 drop-in. Each `SP2` entry is `variant_id(1)`, and `(1)` is
    /// the file number, not an r². `TOTAL` and the histogram count only
    /// assigned members with `p < --clump-p2`.
    #[arg(long = "output-layout", value_enum, default_value_t = empiroar_ld::ld_clump::ClumpOutputLayout::default())]
    pub output_layout: empiroar_ld::ld_clump::ClumpOutputLayout,
    /// How an existing clump unit is handled. `append-skip-existing` leaves a
    /// unit whose unnumbered parquet already exists: `clumps.parquet` in hive,
    /// or `<sample_set>__<phenotype>.clumps.parquet` in the default flat layout.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    /// Multi-ancestry JSONL config defining per-`sample_set_id` LD reference
    /// subsets (same format as `gwas` / `ld-prune`). When set, only the
    /// configured sample sets are clumped.
    #[arg(long = "sample-set-config")]
    pub sample_set_config: Option<String>,
    /// Per-sample-set LD reference override `NAME=PATH` (repeatable; FAM,
    /// column 2, or one id per line; same format as `gwas --sample-set`).
    /// When set, only the named sample sets
    /// are clumped.
    #[arg(long = "sample-set", value_name = "SAMPLE_SET=PATH", action = clap::ArgAction::Append)]
    pub sample_set: Vec<String>,
    /// Single-ancestry shorthand: use the samples in this file (FAM, column 2,
    /// or one id per line) as the LD reference for every unit. Mutually
    /// exclusive with `--sample-set-config` / `--sample-set`.
    #[arg(long = "include-samples", conflicts_with_all = ["sample_set_config", "sample_set"])]
    pub include_samples: Option<String>,
    /// Optional chromosome allowlist (CSV; e.g. `chr21,chr22`).
    #[arg(long = "target-chromosomes")]
    pub target_chromosomes: Option<String>,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Canonical field names present on the command line. Not a clap parameter.
    ///
    /// Filled by [`Self::set_occurrences`] from `ld_clump_occurrences` before
    /// `ld_clump::run`. Empty for a constructed `LdClumpArgs`. Python passes
    /// `LdClumpConfig::explicit_parameters()` beside the args. [`PartialEq`]
    /// ignores this field so the generated clap round-trip stays green.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`.
    /// `ld-clump` has no `num_threads` sidecar field; the flag is still
    /// recorded so a passed thread count is not silent.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config. CLI parses leave
    /// it false. [`PartialEq`] ignores it, with the occurrence fields.
    #[arg(skip = false)]
    pub from_python: bool,
}

/// Arguments for `empiroar ld` (window-based pairwise LD report).
///
/// Writes one parquet dataset of in-window variant pairs to `--output`.
/// Run counters land in `{parent}/metadata/ld_run__{run_id}.jsonl` (the
/// parent of a single parquet file, or `--output` itself when sharded).
/// Operates on a single sample set (all samples by default, or the subset
/// in `--include-samples`).
#[cfg(feature = "ld")]
#[derive(Args, Debug, Clone)]
pub struct LdArgs {
    /// Input Roar parquet directory (local or `gs://`).
    #[arg(long = "genetic-data")]
    pub genetic_data: String,
    /// Output parquet path for the emitted pairs. When
    /// `--partition-shard-rows` is set this is a directory of shards.
    #[arg(short, long)]
    pub output: String,
    /// Physical window in kilobases (PLINK `--ld-window-kb`).
    #[arg(long = "window-kb", default_value_t = 1_000, value_parser = validate::parse_positive_u32)]
    pub window_kb: u32,
    /// Maximum number of QC-passing variants between candidate pairs
    /// (PLINK `--ld-window`). Defaults to 1000 so a physical-window
    /// (`--window-kb`) run is bounded by base pairs rather than a small count
    /// cap; lower it for PLINK `--ld-window 100`-style count-limited runs.
    #[arg(long = "window-variants", default_value_t = 1000, value_parser = validate::parse_window_variants)]
    pub window_variants: usize,
    /// Minimum r² for a pair to be emitted (PLINK `--ld-window-r2`). `0.0`
    /// emits every in-window pair. There is no default: at least one gate
    /// (`--r2` / `--window-dprime*`) or `--all-by-all` must be set, or
    /// the run errors. When a `--window-dprime*` gate is set without
    /// `--r2`, emission is decided by the D' gate(s) alone; pass
    /// `--r2` explicitly to OR-combine r² alongside a D' gate.
    #[arg(long = "r2", value_parser = validate::parse_closed_unit)]
    pub r2: Option<f64>,
    /// Emit every in-window pair (all-by-all). Explicit opt-in for unfiltered
    /// output, equivalent to `--r2 0.0`; use it deliberately since the
    /// output can be very large. Mutually exclusive with any gate flag.
    #[arg(long = "all-by-all", default_value_t = false)]
    pub all_by_all: bool,
    /// Which metrics to compute and emit per pair. `r2` (default) is
    /// cheapest and omits the `dprime` column; `r2,dprime` additionally
    /// computes composite-disequilibrium D'.
    #[arg(long = "metrics", value_enum, default_value_t = empiroar_ld::parquet_ld::LdMetrics::default())]
    pub metrics: empiroar_ld::parquet_ld::LdMetrics,
    /// Unsigned D' magnitude gate, `|D'| >= t` in `[0, 1]`. A pair is emitted
    /// if it passes any active gate (this D' gate OR the r² gate when
    /// `--r2` is set). Set only this to filter on D' alone. Requires
    /// `--metrics r2,dprime`.
    #[arg(long = "window-dprime", value_parser = validate::parse_closed_unit)]
    pub window_dprime: Option<f64>,
    /// Minor-allele-referenced signed D' gate, `minor_sign * |D'| >= t` in
    /// `[-1, 1]`. Positive t keeps pairs whose two minor alleles are coupled
    /// (attraction); negative t keeps repulsion. The minor allele is decided
    /// from each variant's ALT frequency over the analyzed subset (post-QC
    /// observed samples), so the reference follows the subset rather than the
    /// full-cohort or storage orientation and is stable under REF/ALT flips.
    /// OR-combined with `--r2` when that gate is also set. Requires
    /// `--metrics r2,dprime`.
    #[arg(long = "window-dprime-minor", value_parser = validate::parse_signed_unit)]
    pub window_dprime_minor: Option<f64>,
    /// ALT-allele-referenced signed D' gate, `alt_sign * |D'| >= t` in
    /// `[-1, 1]`. Positive t keeps pairs whose two ALT alleles are coupled.
    /// The sign is always referenced to the *original* ALT allele
    /// (`chr:pos:ref:alt`), even on a minor-allele-encoded dataset whose storage
    /// slot holds the minor allele -- storage orientation never leaks into the
    /// reported sign. Orientation-sensitive to the dataset's REF/ALT assignment
    /// itself. OR-combined with `--r2` when that gate is also set.
    /// Requires `--metrics r2,dprime`.
    #[arg(long = "window-dprime-signed", value_parser = validate::parse_signed_unit)]
    pub window_dprime_signed: Option<f64>,
    /// Skip pairs whose genotype r² upper bound, computed from each
    /// variant's hom-ref / het / hom-alt counts, is below `--r2`.
    /// `exact` (default) skips only pairs where both variants are
    /// missing-free. `fast` also skips pairs with missing calls when a
    /// bound over the missing calls (from carrier counts for two rare
    /// variants, from genotype counts otherwise) shows the pair cannot reach
    /// the threshold, which is faster on cohorts with missing data. Both are guaranteed:
    /// output is identical to `off`, which computes every pair. Applies only
    /// with `--metrics r2`; D' output computes every pair.
    #[arg(long = "r2-bound-skip", value_enum, default_value_t = R2BoundSkip::default())]
    pub r2_bound_skip: R2BoundSkip,
    /// Packed-bit-plane dense LD kernel policy (same semantics as
    /// `ld-prune --dense-fast-path`). `auto` / `on` / `off` produce
    /// byte-identical metrics.
    #[arg(long = "dense-fast-path", value_enum, default_value_t = DenseFastPath::default())]
    pub dense_fast_path: DenseFastPath,
    /// Which variants get packed bit-planes when the dense fast path is on
    /// (same semantics as `ld-prune --ld-pack-mode`).
    #[arg(long = "ld-pack-mode", value_enum, default_value_t = PackMode::default())]
    pub ld_pack_mode: PackMode,
    /// Concurrent block-decode width (`0` = auto: `min(threads, 8)`).
    #[arg(long = "decode-width", default_value_t = 0)]
    pub decode_width: usize,
    /// Background prefetch depth (reserved; the wave scan decodes in
    /// parallel directly). `0` = auto.
    #[arg(long = "prefetch-depth", default_value_t = 0)]
    pub prefetch_depth: usize,
    /// Interior blocks per memory-bounding wave (`0` = auto). Larger waves
    /// raise peak memory but cut wave boundaries; chromosomes smaller than
    /// the auto cap run as a single wave (max within-chrom parallelism).
    #[arg(long = "wave-blocks", default_value_t = 0)]
    pub wave_blocks: usize,
    /// MAC, MAF, and missingness bounds, evaluated over `--include-samples`,
    /// or over every sample when that flag is omitted.
    #[command(flatten)]
    pub variant_qc: VariantQcThresholdArgs,
    /// Compute LD on the samples in this file (FAM, column 2, or one id per
    /// line). Default: all samples in the input Roar.
    #[arg(long = "include-samples")]
    pub include_samples: Option<String>,
    /// Optional chromosome allowlist (CSV; e.g. `chr21,chr22`).
    #[arg(long = "target-chromosomes")]
    pub target_chromosomes: Option<String>,
    /// Restrict the run to LD between these index variants and their window
    /// neighbors instead of the all-by-all scan. Repeatable and/or comma-
    /// separated, e.g. `--index-variant chr21:11000:A:T,chr21:12000:C:G`.
    /// Combine with `--index-variant-list`. IDs are `chr:pos:ref:alt`.
    #[arg(long = "index-variant", value_delimiter = ',')]
    pub index_variant: Vec<String>,
    /// File of index variant IDs (one `chr:pos:ref:alt` per line; blanks and
    /// `#`/`//` comments ignored). Merged with any `--index-variant` values.
    #[arg(long = "index-variant-list")]
    pub index_variant_list: Option<String>,
    /// Optional inclusive base-pair region `START-END` (e.g. `10000-12000`)
    /// that replaces the symmetric window for the index variants. Requires at
    /// least one index variant, all on a single chromosome.
    #[arg(long = "index-region")]
    pub index_region: Option<String>,
    /// Restrict LD to pairs *within* this explicit set of variants, bypassing
    /// the sliding window entirely (set members may be arbitrarily far apart).
    /// With no `--index-variant`, emits all-by-all among the set; combined with
    /// `--index-variant`, emits index-vs-set pairs only. Repeatable and/or
    /// comma-separated. Combine with `--variant-set-list`. IDs are
    /// `chr:pos:ref:alt`. Emit gates (`--all-by-all` / `--r2` /
    /// `--window-dprime*`) still apply.
    #[arg(long = "variant-set", value_delimiter = ',')]
    pub variant_set: Vec<String>,
    /// File of variant-set IDs (one `chr:pos:ref:alt` per line; blanks and
    /// `#`/`//` comments ignored). Merged with any `--variant-set` values.
    #[arg(long = "variant-set-list")]
    pub variant_set_list: Option<String>,
    /// Emit a fuller per-pair report: signed composite correlation
    /// (`r_signed`), signed D' (`dprime_signed`, only with `--metrics
    /// r2,dprime`), the minor-referenced coupled-haplotype string (`phase`,
    /// PLINK `--r2 in-phase` parity), and the per-variant original-ALT subset
    /// frequencies (`aaf1` / `aaf2`). In index mode this also emits
    /// `index_variant` / `neighbor_variant`. Off by default (wider output; no
    /// extra kernel cost).
    #[arg(long = "extended-metrics", default_value_t = false)]
    pub extended_metrics: bool,
    /// Opt-in output sharding. `0` (default) writes a single flat parquet
    /// file at `--output`. When `> 0`, `--output` is treated as a directory
    /// and pairs are written as `chrom=<C>/part-NNNN.parquet` shards, rolling
    /// a new shard file every N emitted rows within each chromosome. Useful
    /// when an all-by-all window report would otherwise produce one very large
    /// file.
    #[arg(long = "partition-shard-rows", default_value_t = 0)]
    pub partition_shard_rows: u64,
    /// Inter-chromosomal (ICLD) mode. Emit only pairs whose two variants are on
    /// DIFFERENT chromosomes (cross-chrom), gated on r² (`--r2`) / D'.
    /// The window flags (`--window-kb` / `--window-variants`) and
    /// `--index-region` are ignored; `--variant-set` / `--index-variant`, when
    /// given, restrict the candidate panel (recommended to bound the O(n²)
    /// cross-product cost and memory). Intended for WGR-panel LD prep.
    #[arg(long = "inter-chrom", default_value_t = false)]
    pub inter_chrom: bool,
    /// Genotype-residency budget for `--inter-chrom`, in MiB. Omitted, auto:
    /// 60% of usable RAM (cgroup memory limit if set, else detected total),
    /// floored at 2048 MiB and never above that RAM. Set this under job memory
    /// limits if the probe is wrong. Ignored unless `--inter-chrom` is set.
    #[arg(long = "icld-mem-budget-mib")]
    pub icld_mem_budget_mib: Option<usize>,
    /// Emit throttled progress log lines (percent complete plus a linear
    /// time-remaining estimate) as the genome-wide window scan advances. Off by
    /// default.
    #[arg(long = "report-progress", default_value_t = false)]
    pub report_progress: bool,
    /// Minimum seconds between progress log lines when `--report-progress` is
    /// set.
    #[arg(long = "progress-interval-secs", default_value_t = 10)]
    pub progress_interval_secs: u64,
    /// How an existing output file or `chrom=` directory is handled.
    /// Sharded `append-skip-existing` claims the chromosomes this run will
    /// write, after leaving occupied `chrom=` directories unclaimed.
    /// Single-file output (no `--partition-shard-rows`) refuses
    /// `append-skip-existing`.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Canonical field names present on the command line. Not a clap parameter.
    ///
    /// Filled by [`Self::set_occurrences`] from `ld_occurrences` before
    /// `ld::run`. Empty for a constructed `LdArgs`. Python passes
    /// `LdConfig::explicit_parameters()` beside the args. [`PartialEq`]
    /// ignores this field so the generated clap round-trip stays green.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`; the
    /// report still records `num_threads`.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config. CLI parses leave
    /// it false. [`PartialEq`] ignores it, with the occurrence fields.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "ld")]
impl PartialEq for LdPruneArgs {
    fn eq(&self, other: &Self) -> bool {
        self.genetic_data == other.genetic_data
            && self.output == other.output
            && self.r2 == other.r2
            && self.window_kb == other.window_kb
            && self.window_variants == other.window_variants
            && self.prune_mode == other.prune_mode
            && self.prune_batch_size == other.prune_batch_size
            && self.prune_prefetch_depth == other.prune_prefetch_depth
            && self.prune_decode_width == other.prune_decode_width
            && self.prune_tile_blocks == other.prune_tile_blocks
            && self.prune_tile_halo_blocks == other.prune_tile_halo_blocks
            && self.prune_wave_blocks == other.prune_wave_blocks
            && self.debug_decisions == other.debug_decisions
            && self.dense_fast_path == other.dense_fast_path
            && self.ld_pack_mode == other.ld_pack_mode
            && self.r2_bound_skip == other.r2_bound_skip
            && self.variant_qc == other.variant_qc
            && self.sample_set_config == other.sample_set_config
            && self.sample_set == other.sample_set
            && self.include_samples == other.include_samples
            && self.variant_list == other.variant_list
            && self.target_chromosomes == other.target_chromosomes
            && self.write_mode == other.write_mode
            && self.annotations == other.annotations
            && self.resource_profile == other.resource_profile
            && self.resource_profile_interval == other.resource_profile_interval
            && self.resource_profile_output_timeseries == other.resource_profile_output_timeseries
    }
}

#[cfg(feature = "ld")]
impl PartialEq for LdClumpArgs {
    fn eq(&self, other: &Self) -> bool {
        self.genetic_data == other.genetic_data
            && self.gwas_results == other.gwas_results
            && self.assoc == other.assoc
            && self.parquet_results == other.parquet_results
            && self.parquet_variant_id_field == other.parquet_variant_id_field
            && self.parquet_ref_field == other.parquet_ref_field
            && self.parquet_alt_field == other.parquet_alt_field
            && self.parquet_p_field == other.parquet_p_field
            && self.parquet_chrom_field == other.parquet_chrom_field
            && self.parquet_pos_field == other.parquet_pos_field
            && self.parquet_effect_size_field == other.parquet_effect_size_field
            && self.parquet_phenotype_field == other.parquet_phenotype_field
            && self.parquet_sample_set_field == other.parquet_sample_set_field
            && self.clump_id_field == other.clump_id_field
            && self.clump_p_field == other.clump_p_field
            && self.clump_chrom_field == other.clump_chrom_field
            && self.clump_pos_field == other.clump_pos_field
            && self.assoc_sample_set == other.assoc_sample_set
            && self.assoc_phenotype == other.assoc_phenotype
            && self.output == other.output
            && self.clump_p1 == other.clump_p1
            && self.clump_p2 == other.clump_p2
            && self.r2 == other.r2
            && self.clump_kb == other.clump_kb
            && self.clump_mode == other.clump_mode
            && self.r2_bound_skip == other.r2_bound_skip
            && self.phenotype == other.phenotype
            && self.phenotype_list == other.phenotype_list
            && self.output_layout == other.output_layout
            && self.write_mode == other.write_mode
            && self.sample_set_config == other.sample_set_config
            && self.sample_set == other.sample_set
            && self.include_samples == other.include_samples
            && self.target_chromosomes == other.target_chromosomes
            && self.annotations == other.annotations
    }
}

#[cfg(feature = "ld")]
impl PartialEq for LdArgs {
    fn eq(&self, other: &Self) -> bool {
        self.genetic_data == other.genetic_data
            && self.output == other.output
            && self.window_kb == other.window_kb
            && self.window_variants == other.window_variants
            && self.r2 == other.r2
            && self.all_by_all == other.all_by_all
            && self.metrics == other.metrics
            && self.window_dprime == other.window_dprime
            && self.window_dprime_minor == other.window_dprime_minor
            && self.window_dprime_signed == other.window_dprime_signed
            && self.r2_bound_skip == other.r2_bound_skip
            && self.dense_fast_path == other.dense_fast_path
            && self.ld_pack_mode == other.ld_pack_mode
            && self.decode_width == other.decode_width
            && self.prefetch_depth == other.prefetch_depth
            && self.wave_blocks == other.wave_blocks
            && self.variant_qc == other.variant_qc
            && self.include_samples == other.include_samples
            && self.target_chromosomes == other.target_chromosomes
            && self.index_variant == other.index_variant
            && self.index_variant_list == other.index_variant_list
            && self.index_region == other.index_region
            && self.variant_set == other.variant_set
            && self.variant_set_list == other.variant_set_list
            && self.extended_metrics == other.extended_metrics
            && self.partition_shard_rows == other.partition_shard_rows
            && self.inter_chrom == other.inter_chrom
            && self.icld_mem_budget_mib == other.icld_mem_budget_mib
            && self.report_progress == other.report_progress
            && self.progress_interval_secs == other.progress_interval_secs
            && self.write_mode == other.write_mode
            && self.annotations == other.annotations
    }
}

#[cfg(feature = "ld")]
impl LdPruneArgs {
    /// Copy the occurrence set onto these args. `matches` is the `ld-prune`
    /// subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::ld_prune_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

#[cfg(feature = "ld")]
impl LdClumpArgs {
    /// Copy the occurrence set onto these args. `matches` is the `ld-clump`
    /// subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::ld_clump_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

#[cfg(feature = "ld")]
impl LdArgs {
    /// Copy the occurrence set onto these args. `matches` is the `ld`
    /// subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::ld_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

/// Arguments for `empiroar experimental burden`.
#[cfg(feature = "burden")]
#[derive(Args, Debug, Clone)]
pub struct BurdenArgs {
    /// Source roar genotype dataset (directory with metadata.json).
    #[arg(short, long = "input")]
    pub input: String,
    /// Burden-definition parquet file, directory, or glob pattern.
    #[arg(short, long = "burdens")]
    pub burdens: String,
    /// Destination directory for the partitioned roar output.
    #[arg(short, long)]
    pub output: String,
    /// Target variants per decode block (streaming granularity).
    #[arg(long = "block-size", default_value_t = embed_defaults::BURDEN_BLOCK_SIZE)]
    pub block_size: usize,
    /// Output write mode. Burden supports `error-if-exists` (default), which
    /// refuses an existing output dataset before any input is read, and
    /// `overwrite`, which replaces it whole. `append-skip-existing` is
    /// refused: a burden dataset has no unit to skip.
    #[arg(
        long = "write-mode",
        value_parser = clap::value_parser!(WriteMode),
        default_value_t = WriteMode::ErrorIfExists
    )]
    pub write_mode: WriteMode,
    #[command(flatten)]
    pub annotations: RunAnnotationArgs,
    /// Canonical field names present on the command line. Not a clap parameter.
    ///
    /// Filled by [`Self::set_occurrences`] from `burden_occurrences` before
    /// `burden::run`. Empty for a constructed `BurdenArgs`. Python passes
    /// `BurdenConfig::explicit_parameters()` beside the args. [`PartialEq`]
    /// ignores this field. The default expression lets generated `into_args`
    /// omit the field.
    #[arg(skip = std::collections::BTreeSet::new())]
    pub occurrences: std::collections::BTreeSet<String>,
    /// Whether `--threads` was on the command line, or the Python `threads`
    /// keyword was passed. The occurrence extractor excludes `threads`. Burden
    /// does not consume a thread count; the flag is still recorded so a passed
    /// value is not silent.
    #[arg(skip = false)]
    pub threads_explicit: bool,
    /// `true` when this args value came from a Python config. CLI parses leave
    /// it false. [`PartialEq`] ignores it, with the occurrence fields.
    #[arg(skip = false)]
    pub from_python: bool,
}

#[cfg(feature = "burden")]
impl PartialEq for BurdenArgs {
    fn eq(&self, other: &Self) -> bool {
        self.input == other.input
            && self.burdens == other.burdens
            && self.output == other.output
            && self.block_size == other.block_size
            && self.write_mode == other.write_mode
            && self.annotations == other.annotations
    }
}

#[cfg(feature = "burden")]
impl BurdenArgs {
    /// Embed-time constructor mirroring clap defaults (kept in parity by a unit test).
    pub fn for_dataset(input: String, burdens: String, output: String) -> Self {
        Self {
            input,
            burdens,
            output,
            block_size: embed_defaults::BURDEN_BLOCK_SIZE,
            write_mode: WriteMode::ErrorIfExists,
            annotations: RunAnnotationArgs::default(),
            occurrences: std::collections::BTreeSet::new(),
            threads_explicit: false,
            from_python: false,
        }
    }

    /// Copy the occurrence set onto these args. `matches` is the `burden`
    /// subcommand's `ArgMatches`, not the top-level parse.
    pub fn set_occurrences(&mut self, matches: &clap::ArgMatches, threads_explicit: bool) {
        self.occurrences = crate::cli::argv::burden_occurrences(matches)
            .into_iter()
            .map(str::to_string)
            .collect();
        self.threads_explicit = threads_explicit;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn ld_clump_help_does_not_call_the_clumped_file_a_plink_drop_in() {
        let mut command = Cli::command();
        let help = command
            .find_subcommand_mut("ld-clump")
            .expect("ld-clump subcommand")
            .render_long_help()
            .to_string();
        assert!(
            help.contains("not a PLINK drop-in"),
            "ld-clump --help must say the .clumped file is not a PLINK drop-in:\n{help}"
        );
        assert!(
            help.contains("variant_id(1)") && help.contains("file number"),
            "ld-clump --help must name the SP2 file-number form:\n{help}"
        );
        assert!(
            help.contains("p < --clump-p2"),
            "ld-clump --help must bound TOTAL and the histogram:\n{help}"
        );
        assert!(
            !help.contains("PLINK-compatible"),
            "ld-clump --help still claims PLINK-compatible clumps:\n{help}"
        );
        assert!(
            !help.contains("drop-in files"),
            "ld-clump --help still calls the flat files a PLINK drop-in:\n{help}"
        );
    }

    #[test]
    fn help_hides_run_id_but_shows_run_annotations() {
        fn check_help(command: &mut clap::Command) {
            let accepts_run_id = command
                .get_arguments()
                .any(|arg| arg.get_long() == Some("run-id"));
            for (flag, help) in [
                ("-h", command.render_help()),
                ("--help", command.render_long_help()),
            ] {
                let help = help.to_string();
                let name = command.get_name();
                assert!(!help.contains("--run-id"), "{name} {flag} shows --run-id");
                if accepts_run_id {
                    for annotation in ["--description", "--tags"] {
                        assert!(
                            help.contains(annotation),
                            "{name} {flag} omits {annotation}"
                        );
                    }
                }
            }
            for subcommand in command.get_subcommands_mut() {
                check_help(subcommand);
            }
        }

        check_help(&mut Cli::command());
    }

    #[cfg(all(feature = "gwas", feature = "wgr"))]
    #[test]
    fn cli_flag_cleanup_short_options_match_their_long_forms() {
        let gwas_options = [
            (
                &["-P", "traits.txt"][..],
                &["--phenotype-list", "traits.txt"][..],
            ),
            (
                &["-L", "chr1:1:A:T"][..],
                &["--variant-list", "chr1:1:A:T"][..],
            ),
            (&["-T", "binary"][..], &["--trait-type", "binary"][..]),
            (&["-p", "trait"][..], &["--phenotypes", "trait"][..]),
        ];
        let gwas_inputs = [
            "--genetic-data",
            "in.roar",
            "--phenotype-data",
            "traits.parquet",
            "-o",
            "out",
        ];
        let assert_equivalent = |command: &str, inputs: &[&str], short: &[&str], long: &[&str]| {
            let parse = |options: &[&str]| {
                Cli::try_parse_from(
                    ["empiroar", "--threads", "2", command]
                        .into_iter()
                        .chain(inputs.iter().copied())
                        .chain(options.iter().copied()),
                )
                .unwrap_or_else(|error| panic!("{command} {options:?}: {error}"))
            };
            assert_eq!(parse(short), parse(long), "{command}: {short:?}");
        };
        for (command, extra) in [
            ("gwas", &[][..]),
            ("gwas-conditional", &["--region", "chr1:1-1000"][..]),
            ("gwas-conditional-loci", &["--gwas-output", "prior"][..]),
        ] {
            let inputs = [&gwas_inputs[..], extra].concat();
            for (short, long) in gwas_options {
                assert_equivalent(command, &inputs, short, long);
            }
        }
        let (short, long) = gwas_options[0];
        assert_equivalent(
            "meta",
            &["--gwas-output", "prior", "-o", "out"],
            short,
            long,
        );
        let wgr_inputs = [
            &gwas_inputs[..],
            &["--covariate-data", "covariates.parquet"],
        ]
        .concat();
        for (short, long) in [
            gwas_options[0],
            gwas_options[2],
            (&["-C"], &["--enable-level0-caching"]),
            (&["-D", "cache"], &["--level0-cache-dir", "cache"]),
            (&["-R"], &["--force-recompute-level0"]),
        ] {
            assert_equivalent("wgr", &wgr_inputs, short, long);
        }
    }

    #[cfg(all(
        feature = "gwas",
        feature = "wgr",
        feature = "pca",
        feature = "variant-qc",
        feature = "ld"
    ))]
    #[test]
    fn cli_flag_cleanup_removed_options_are_unknown() {
        use clap::error::ErrorKind;

        for (commands, flags) in [
            (
                &["gwas", "gwas-conditional", "gwas-conditional-loci"][..],
                &[
                    "--vl",
                    "--tt",
                    "--variant-covariate",
                    "--min-cell-count",
                    "--mcc-threshold",
                    "--regression-min-cell-count-threshold",
                    "--min-n-alt-alleles-filter",
                    "--max-n-alt-alleles-filter",
                    "--low-mem",
                    "--results-buffer-size",
                    "--async-io",
                    "--fisher-exact-when-mcc",
                    "--loco-offsets",
                    "--loco",
                ][..],
            ),
            (
                &[
                    "gwas",
                    "gwas-conditional",
                    "gwas-conditional-loci",
                    "meta",
                    "wgr",
                ],
                &["--pl"],
            ),
            (&["wgr"], &["--tt", "--l0c", "--l0d", "--f0r"]),
            (&["wgr", "pca", "grm", "king"], &["--chromosomes"]),
            (
                &["pca", "pca-project", "grm", "king"],
                &["--include-samples"],
            ),
            (&["pca"], &["--q-iterations"]),
            (&["variant-qc"], &["--hardy-weinberg"]),
            (&["ld"], &["--ld-window", "--window-r2"]),
            (&["ld-clump"], &["--clump-r2"]),
        ] {
            for command in commands {
                for flag in flags {
                    let error = Cli::try_parse_from(["empiroar", command, flag]).unwrap_err();
                    assert_eq!(
                        error.kind(),
                        ErrorKind::UnknownArgument,
                        "{command} {flag}: {error}"
                    );
                }
            }
        }
    }

    #[cfg(feature = "ld")]
    #[test]
    fn cli_flag_cleanup_ld_threshold_renders_canonically() {
        for command in ["ld", "ld-prune", "ld-clump"] {
            let parsed = Cli::try_parse_from([
                "empiroar",
                command,
                "--genetic-data",
                "in.roar",
                "--output",
                "out",
                "--r2",
                "0.25",
            ])
            .unwrap_or_else(|error| panic!("{command}: {error}"));
            let log_flags = parsed.log_flags();
            let argv = parsed
                .command
                .as_ref()
                .unwrap()
                .to_argv_tokens(parsed.threads, log_flags)
                .unwrap();
            assert!(
                argv.windows(2).any(|pair| pair == ["--r2", "0.25"]),
                "{argv:?}"
            );
        }
    }

    /// `--help` sections by heading: each heading line maps to the long flag
    /// names listed under it.
    #[cfg(feature = "gwas")]
    fn help_sections(
        command: &mut clap::Command,
    ) -> std::collections::BTreeMap<String, Vec<String>> {
        let help = command.render_long_help().to_string();
        let mut sections = std::collections::BTreeMap::<String, Vec<String>>::new();
        let mut heading = String::new();
        for line in help.lines() {
            if !line.starts_with(' ') && line.ends_with(':') {
                heading = line.trim_end_matches(':').to_string();
            } else if let Some(flag) = line
                .trim_start()
                .split_whitespace()
                .find(|t| t.starts_with("--"))
            {
                if line.starts_with("  ") && !line.starts_with("          ") {
                    let flag = flag.trim_end_matches(',').split('=').next().unwrap_or(flag);
                    sections
                        .entry(heading.clone())
                        .or_default()
                        .push(flag.to_string());
                }
            }
        }
        sections
    }

    #[cfg(feature = "gwas")]
    #[test]
    fn gwas_help_files_filters_and_test_selection_under_their_own_headings() {
        let mut cli = Cli::command();
        for (command, plain) in [
            (
                "gwas",
                &[
                    "--meta-output-dir",
                    "--output-schema",
                    "--variant-covariates",
                ][..],
            ),
            (
                "gwas-conditional",
                &["--meta-output-dir", "--region", "--max-rounds"][..],
            ),
        ] {
            let sections = help_sections(cli.find_subcommand_mut(command).expect(command));
            let under = |heading: &str| sections.get(heading).cloned().unwrap_or_default();
            for flag in [
                "--min-mac",
                "--max-missing",
                "--min-mac-override",
                "--variant-list-override",
                "--variant-list",
                "--min-effective-mac-filter",
                "--min-case-count",
                "--min-qt-samples",
            ] {
                assert!(
                    under("Row filters").contains(&flag.to_string()),
                    "{command} {flag}: {sections:?}"
                );
            }
            for flag in [
                "--binary-correction",
                "--fet-min-cell-count",
                "--always-fisher-exact",
                "--consistent-test-type-trigger-mcc",
            ] {
                assert!(
                    under("Test selection").contains(&flag.to_string()),
                    "{command} {flag}: {sections:?}"
                );
            }
            for flag in plain {
                assert!(
                    under("Options").contains(&flag.to_string()),
                    "{command} {flag}: {sections:?}"
                );
            }
        }
    }

    #[cfg(feature = "gwas")]
    #[test]
    fn every_flattened_variant_qc_flag_is_a_row_filter() {
        let flattened = SampleSetQcOverrideArgs::augment_args(
            VariantQcThresholdArgs::augment_args(clap::Command::new("probe")),
        );
        let ids: Vec<&str> = flattened
            .get_arguments()
            .map(|arg| arg.get_id().as_str())
            .collect();
        assert_eq!(ids.len(), VARIANT_QC_IDS.len());
        for id in ids {
            assert!(
                VARIANT_QC_IDS.contains(&id),
                "{id} missing from VARIANT_QC_IDS"
            );
        }
    }

    /// `--help` is the user-facing contract for formats, defaults, and flags
    /// that parse but do not run.
    #[cfg(all(feature = "convert", feature = "gwas", feature = "pca"))]
    #[test]
    fn help_names_convert_formats_and_ignored_flags() {
        let mut convert = Cli::command()
            .find_subcommand("convert")
            .expect("convert")
            .clone();
        let about = convert.get_about().expect("about").to_string();
        for needle in ["VCF/BCF", "BGEN", "PGEN", "trees", "TSV", "`trees` feature"] {
            assert!(about.contains(needle), "{about}");
        }
        let help = convert.render_long_help().to_string();
        for needle in [
            "vcf",
            "bgen",
            "pgen",
            "trees",
            "--embed-variant-qc",
            "not implemented",
        ] {
            assert!(help.contains(needle), "missing {needle} in convert help");
        }
        // The retired aliases are unknown arguments, so `--help` must not
        // advertise them (not even as "removed" tombstones).
        for needle in ["--to-plink", "--append-mode", "rejects the run"] {
            assert!(
                !help.contains(needle),
                "retired {needle} still appears in convert help"
            );
        }

        let gwas = Cli::command()
            .find_subcommand_mut("gwas")
            .expect("gwas")
            .render_long_help()
            .to_string();
        for flag in ["--low-mem", "--results-buffer-size", "--async-io"] {
            assert!(!gwas.contains(flag), "retired {flag} in GWAS help");
        }
        assert!(gwas.contains("error-if-exists"), "{gwas}");
        assert!(
            gwas.contains("the headline is blank"),
            "missing blank-headline wording in gwas help: {gwas}"
        );
        assert!(
            !gwas.contains("emits Fisher only when both"),
            "stale SPA Fisher wording in gwas help: {gwas}"
        );
        assert!(
            gwas.contains("Naming `None` admits a computed `None` row only when"),
            "missing inline None wording in gwas help"
        );
        assert!(
            !gwas.contains("does not change the inline pool"),
            "stale inline None wording in gwas help"
        );

        let meta = Cli::command()
            .find_subcommand_mut("meta")
            .expect("meta")
            .render_long_help()
            .to_string();
        assert!(
            meta.contains("Naming `None` pools that row"),
            "missing replay None wording in meta help"
        );
        assert!(
            meta.contains("no finite beta is not pooled and increments no drop"),
            "missing no-beta fate in meta help"
        );
        assert!(
            !meta.contains("does not change the inline pool"),
            "inline None wording leaked into meta help"
        );
        assert!(
            meta.contains("Omit for `min(8, threads)`"),
            "omitted --compaction-workers must not claim the clap placeholder as the default: {meta}"
        );
        assert!(
            meta.contains("an explicit value wins, including `2`"),
            "explicit --compaction-workers must win, including 2: {meta}"
        );

        let king = Cli::command()
            .find_subcommand_mut("king")
            .expect("king")
            .render_long_help()
            .to_string();
        assert!(!king.contains("run-metadata envelope"), "{king}");
    }

    /// [`embed_defaults::META_REGRESSION_TYPES`] is the clap string. Parsing it
    /// must be [`RegressionAllowlist::DEFAULT`], in `as_csv` order. The gwas
    /// crate cannot name this const: the CLI crate is the one that depends on it.
    #[cfg(feature = "gwas")]
    #[test]
    fn regression_type_clap_defaults_parse_as_the_allowlist_default() {
        fn default_of(subcommand: &str, flag: &str) -> String {
            let command = Cli::command();
            let sub = command.find_subcommand(subcommand).expect(subcommand);
            let arg = sub
                .get_arguments()
                .find(|arg| arg.get_id().as_str() == flag)
                .unwrap_or_else(|| panic!("missing {flag} on {subcommand}"));
            arg.get_default_values()
                .iter()
                .map(|value| value.to_str().expect("utf-8 default"))
                .collect::<Vec<_>>()
                .join(",")
        }

        for (subcommand, flag) in [
            ("meta", "regression_types"),
            ("gwas", "meta_regression_types"),
        ] {
            let raw = default_of(subcommand, flag);
            let parsed = empiroar_gwas::meta::RegressionAllowlist::parse(&raw)
                .unwrap_or_else(|err| panic!("{subcommand} --{flag} default {raw:?}: {err}"));
            assert_eq!(raw, embed_defaults::META_REGRESSION_TYPES, "{subcommand}");
            assert_eq!(
                parsed,
                empiroar_gwas::meta::RegressionAllowlist::DEFAULT,
                "{subcommand} {flag}"
            );
            assert_eq!(
                parsed.as_csv(),
                embed_defaults::META_REGRESSION_TYPES,
                "{subcommand} {flag} order"
            );
        }
    }

    /// The `--vcf-*` defaults are spelled twice: once as a `CONVERT_VCF_*` const in
    /// `embed_defaults.rs`, because codegen resolves a `default_value_t` expression
    /// only against the consts in that one file, and once by the ingest that applies
    /// them. This is the pin that keeps the two spellings equal.
    ///
    /// Without it, a change to the ingest's default would leave the CLI still
    /// passing the old value explicitly on every run — so the library default would
    /// be dead code and the documented `--help` value would be a lie, with nothing
    /// failing anywhere.
    #[cfg(feature = "convert")]
    #[test]
    fn vcf_defaults_match_the_vcf_crate() {
        assert_eq!(
            crate::cli::embed_defaults::CONVERT_VCF_READ_BLOCK_SIZE,
            crate::vcf::DEFAULT_READ_BLOCK_BYTES
        );
    }

    /// The threshold defaults `--help` states are the ones core applies, and the
    /// three new flags describe their rules by formula alone.
    #[cfg(feature = "convert")]
    #[test]
    fn hard_call_help_states_the_core_defaults() {
        use empiroar_core::hard_call_rule::HardCallChoice;

        let command = Cli::command();
        let convert = command.find_subcommand("convert").expect("convert");
        let help = |id: &str| {
            convert
                .get_arguments()
                .find(|arg| arg.get_id().as_str() == id)
                .unwrap_or_else(|| panic!("missing {id}"))
                .get_long_help()
                .or_else(|| {
                    convert
                        .get_arguments()
                        .find(|arg| arg.get_id().as_str() == id)
                        .and_then(|arg| arg.get_help())
                })
                .expect("help")
                .to_string()
        };
        assert_eq!(
            HardCallChoice::from_parts(HardCallRuleName::Probability, None, None),
            Ok(HardCallChoice::Probability {
                min_probability: 0.9
            })
        );
        assert!(help("hard_call_min_probability").ends_with("Default: 0.9"));
        assert_eq!(
            HardCallChoice::from_parts(HardCallRuleName::Dosage, None, None),
            Ok(HardCallChoice::Dosage {
                max_dosage_distance: 0.1
            })
        );
        assert!(help("hard_call_max_dosage_distance").ends_with("Default: 0.1"));
        assert!(help("hard_calls").ends_with("No default"));
        for id in [
            "hard_calls",
            "hard_call_min_probability",
            "hard_call_max_dosage_distance",
        ] {
            assert!(!help(id).to_lowercase().contains("plink"), "{id}");
        }
    }

    /// `empiroar-vcf`'s ingest path swaps the PLINK-shaped default description for a
    /// VCF one, and it recognises the default by string equality against a literal
    /// it has to keep locally — `empiroar-convert` cannot name `embed_defaults`,
    /// which lives in the crate that depends on it. This is the pin.
    ///
    /// If it drifts, nothing errors: every VCF dataset just quietly claims in its
    /// `metadata.json` to have come from PLINK files.
    #[cfg(feature = "convert")]
    #[test]
    fn the_vcf_ingest_path_recognises_the_default_description() {
        assert_eq!(
            empiroar_convert::vcf_ingest::PLINK_DEFAULT_DESCRIPTION,
            embed_defaults::CONVERT_DESCRIPTION
        );
    }

    /// The CLI enum is the clap face of the engine's `BinaryCorrection`; the
    /// sidecar, the Python `Literal`, and `--help` must spell it the same way.
    #[cfg(feature = "gwas")]
    #[test]
    fn binary_correction_spellings_match_the_engine() {
        use clap::ValueEnum;
        let cli: Vec<String> = super::BinaryCorrection::value_variants()
            .iter()
            .map(|choice| choice.to_possible_value().unwrap().get_name().to_string())
            .collect();
        let engine: Vec<&str> = empiroar_gwas::binary_correction::BinaryCorrection::ALL
            .iter()
            .map(|choice| choice.as_str())
            .collect();
        assert_eq!(cli, engine);
    }

    /// Clap and the GWAS engine each own a copy of these defaults. Codegen
    /// resolves `default_value_t` only against `embed_defaults`, so the engine
    /// crate cannot be the clap source. A drift here changes the CLI without
    /// changing the engine, or the reverse.
    #[cfg(feature = "gwas")]
    #[test]
    fn gwas_embed_defaults_match_the_engine() {
        assert_eq!(
            super::embed_defaults::GWAS_FIRTH_THRESHOLD,
            empiroar_gwas::run::defaults::GWAS_FIRTH_THRESHOLD
        );
        assert_eq!(
            super::embed_defaults::GWAS_FIRTH_SPARSE_MAC_THRESHOLD,
            empiroar_gwas::run::defaults::GWAS_FIRTH_SPARSE_MAC_THRESHOLD
        );
        assert_eq!(
            super::embed_defaults::GWAS_MIN_CELL_COUNT,
            empiroar_gwas::run::defaults::GWAS_MIN_CELL_COUNT
        );
        assert_eq!(
            super::embed_defaults::GWAS_CONSISTENT_TEST_TYPE_TRIGGER_MCC,
            empiroar_gwas::run::defaults::GWAS_CONSISTENT_TEST_TYPE_TRIGGER_MCC
        );
        assert_eq!(
            super::embed_defaults::GWAS_MIN_EFFECTIVE_MAC_FILTER,
            empiroar_gwas::run::defaults::GWAS_MIN_EFFECTIVE_MAC_FILTER
        );
        assert_eq!(
            super::embed_defaults::GWAS_FET_MAX_MAC,
            empiroar_gwas::run::defaults::GWAS_FET_MAX_MAC
        );
        assert_eq!(
            super::embed_defaults::GWAS_FET_MAX_EMCC.to_bits(),
            empiroar_gwas::run::defaults::GWAS_FET_MAX_EMCC.to_bits()
        );
    }

    /// Every `--vcf-*` policy flag's clap default must be the enum's `Default`, so
    /// that `reject_vcf_flags` — which can only compare a parsed value against
    /// `Default::default()` — sees an untouched flag as untouched.
    #[cfg(feature = "convert")]
    #[test]
    fn vcf_policy_flag_defaults_are_the_enum_defaults() {
        let args = ConvertArgs::for_plink_bed_triplet("out.roar", "x.bed", "x.bim", "x.fam");
        assert_eq!(args.vcf_multiallelic, MultiallelicPolicy::default());
        assert_eq!(args.vcf_symbolic_alt, SymbolicAltPolicy::default());
        assert_eq!(args.vcf_unknown_contig, UnknownContigPolicy::default());
        assert_eq!(args.vcf_ploidy, PloidyPolicy::default());
        assert_eq!(args.vcf_half_call, HalfCallPolicy::default());
        assert_eq!(args.vcf_index_cache, SidecarPolicy::default());
        assert_eq!(args.vcf_remote_access, RemoteAccess::default());
    }

    /// The three-state UX of each gate flag, asserted through the real parser:
    /// omitted disables the term, the bare flag takes the recommended threshold,
    /// and an explicit value is honored.
    ///
    /// Worth pinning through clap rather than by inspecting the attribute, because
    /// `num_args = 0..=1` + `default_missing_value` is the only combination that
    /// produces all three, and a plausible-looking edit to either one collapses a
    /// state silently. Asserted for all three flags in one loop so a term added
    /// later without the pair of attributes is caught here.
    #[cfg(feature = "pheno-analysis")]
    #[test]
    fn each_gate_flag_is_off_omitted_and_recommended_when_bare() {
        fn parse(extra: &[&str]) -> PhenoAssocArgs {
            let mut argv = vec![
                "empiroar",
                "pheno-assoc",
                "--predictor-data",
                "p",
                "--response-data",
                "r",
                "--output",
                "o",
            ];
            argv.extend_from_slice(extra);
            let parsed = Cli::try_parse_from(argv).expect("parse should succeed");
            let Commands::PhenoAssoc(args) = parsed.command.expect("subcommand") else {
                panic!("expected pheno-assoc subcommand");
            };
            args
        }

        type Reader = fn(&PhenoAssocArgs) -> Option<f64>;
        let terms: [(&str, f64, Reader); 3] = [
            (
                "--correlation-gate-adjusted-p",
                embed_defaults::PHENO_ASSOC_CORRELATION_GATE_ADJUSTED_P,
                |a| a.correlation_gate_adjusted_p,
            ),
            (
                "--correlation-gate-unadjusted-p",
                embed_defaults::PHENO_ASSOC_CORRELATION_GATE_UNADJUSTED_P,
                |a| a.correlation_gate_unadjusted_p,
            ),
            (
                "--correlation-gate-fisher-p",
                embed_defaults::PHENO_ASSOC_CORRELATION_GATE_FISHER_P,
                |a| a.correlation_gate_fisher_p,
            ),
        ];

        for (flag, recommended, read) in terms {
            assert_eq!(
                read(&parse(&[])),
                None,
                "{flag}: a lossy gate term must be opt-in"
            );
            assert_eq!(
                read(&parse(&[flag])),
                Some(recommended),
                "{flag}: the bare flag must resolve to the shared recommended \
                 threshold, so the CLI and the pyo3 layer cannot disagree about \
                 what it is"
            );
            assert_eq!(read(&parse(&[flag, "0.25"])), Some(0.25), "{flag}");
            // 1.0 is accepted here and rejected by `--output-min-p`: it declines
            // only an exactly-null statistic, which is the measure-before-enabling
            // setting.
            assert_eq!(read(&parse(&[flag, "1.0"])), Some(1.0), "{flag}");
        }
    }

    /// Each term is independent: naming one must not enable the others, or the
    /// measured adjusted-only-vs-three-way comparison could not be expressed from
    /// the command line at all.
    #[cfg(feature = "pheno-analysis")]
    #[test]
    fn naming_one_gate_term_leaves_the_others_off() {
        let parsed = Cli::try_parse_from([
            "empiroar",
            "pheno-assoc",
            "--predictor-data",
            "p",
            "--response-data",
            "r",
            "--output",
            "o",
            "--correlation-gate-adjusted-p",
            "0.10",
        ])
        .expect("parse should succeed");
        let Commands::PhenoAssoc(args) = parsed.command.expect("subcommand") else {
            panic!("expected pheno-assoc subcommand");
        };
        assert_eq!(args.correlation_gate_adjusted_p, Some(0.10));
        assert_eq!(args.correlation_gate_unadjusted_p, None);
        assert_eq!(args.correlation_gate_fisher_p, None);
    }

    /// `default_missing_value` needs a `&str` while the config carries an `f64`,
    /// so each recommended threshold exists in two forms. They must be the same
    /// number, or the bare flag and the documented default diverge.
    #[cfg(feature = "pheno-analysis")]
    #[test]
    fn the_two_spellings_of_each_recommended_gate_threshold_agree() {
        for (text, value) in [
            (
                embed_defaults::PHENO_ASSOC_CORRELATION_GATE_ADJUSTED_P_STR,
                embed_defaults::PHENO_ASSOC_CORRELATION_GATE_ADJUSTED_P,
            ),
            (
                embed_defaults::PHENO_ASSOC_CORRELATION_GATE_UNADJUSTED_P_STR,
                embed_defaults::PHENO_ASSOC_CORRELATION_GATE_UNADJUSTED_P,
            ),
            (
                embed_defaults::PHENO_ASSOC_CORRELATION_GATE_FISHER_P_STR,
                embed_defaults::PHENO_ASSOC_CORRELATION_GATE_FISHER_P,
            ),
        ] {
            assert_eq!(
                text.parse::<f64>()
                    .expect("the string form must be a valid f64"),
                value
            );
        }
    }

    /// The floor and the gate threshold differ at exactly one point — whether
    /// `1.0` is in range — and that difference is load-bearing in both
    /// directions: a floor of 1.0 would clamp every p-value to significance,
    /// while a gate threshold of 1.0 is the useful compute-without-gating mode.
    #[cfg(feature = "pheno-analysis")]
    #[test]
    fn only_the_gate_threshold_parser_admits_exactly_one() {
        assert!(validate::parse_probability_open_0_1("1.0").is_err());
        assert_eq!(
            validate::parse_probability_open_0_1_inclusive_upper("1.0"),
            Ok(1.0),
            "1.0 gates nothing, which is a meaningful setting rather than an error"
        );
        // Everything outside (0, 1] is rejected by both.
        for bad in ["0", "0.0", "-0.5", "1.0001", "2", "nan", "inf"] {
            assert!(
                validate::parse_probability_open_0_1_inclusive_upper(bad).is_err(),
                "{bad} must be rejected"
            );
        }
    }

    #[cfg(feature = "burden")]
    #[test]
    fn clap_burden_matches_embed_template() {
        let parsed = Cli::try_parse_from([
            "empiroar",
            "experimental",
            "burden",
            "--input",
            "ds",
            "--burdens",
            "masks.parquet",
            "--output",
            "out",
        ])
        .expect("parse should succeed");
        let Commands::Experimental(ExperimentalArgs {
            command: ExperimentalCommands::Burden(args),
        }) = parsed.command.expect("subcommand")
        else {
            panic!("expected burden subcommand");
        };
        let template = BurdenArgs::for_dataset(
            "ds".to_string(),
            "masks.parquet".to_string(),
            "out".to_string(),
        );
        assert_eq!(args.input, template.input);
        assert_eq!(args.burdens, template.burdens);
        assert_eq!(args.output, template.output);
        assert_eq!(args.block_size, template.block_size);
        assert_eq!(args.write_mode, template.write_mode);
    }

    #[test]
    fn convert_optimize_layout_defaults_to_true() {
        let parsed = Cli::try_parse_from([
            "empiroar", "convert", "--bed", "data.bed", "--bim", "data.bim", "--fam", "data.fam",
            "--output", "out",
        ])
        .expect("parse should succeed");
        let Commands::Convert(args) = parsed.command.expect("subcommand") else {
            panic!("expected convert subcommand");
        };
        assert!(
            args.optimize_layout,
            "optimize-layout should default to true"
        );
    }

    #[test]
    fn convert_optimize_layout_accepts_explicit_false() {
        let parsed = Cli::try_parse_from([
            "empiroar",
            "convert",
            "--bed",
            "data.bed",
            "--bim",
            "data.bim",
            "--fam",
            "data.fam",
            "--output",
            "out",
            "--optimize-layout=false",
        ])
        .expect("parse should succeed");
        let Commands::Convert(args) = parsed.command.expect("subcommand") else {
            panic!("expected convert subcommand");
        };
        assert!(
            !args.optimize_layout,
            "optimize-layout=false should disable optimization"
        );
    }

    #[test]
    fn convert_optimize_layout_accepts_explicit_true() {
        let parsed = Cli::try_parse_from([
            "empiroar",
            "convert",
            "--bed",
            "data.bed",
            "--bim",
            "data.bim",
            "--fam",
            "data.fam",
            "--output",
            "out",
            "--optimize-layout=true",
        ])
        .expect("parse should succeed");
        let Commands::Convert(args) = parsed.command.expect("subcommand") else {
            panic!("expected convert subcommand");
        };
        assert!(
            args.optimize_layout,
            "optimize-layout=true should enable optimization"
        );
    }

    #[test]
    fn convert_bim_ref_allele_defaults_to_unknown() {
        let parsed = Cli::try_parse_from([
            "empiroar", "convert", "--bed", "data.bed", "--bim", "data.bim", "--fam", "data.fam",
            "--output", "out",
        ])
        .expect("parse should succeed");
        let Commands::Convert(args) = parsed.command.expect("subcommand") else {
            panic!("expected convert subcommand");
        };
        assert_eq!(
            args.bim_ref_allele,
            BimRefAllele::Unknown,
            "bim-ref-allele should default to unknown"
        );
        assert!(!args.ref_from_id, "ref-from-id should default to false");
    }

    #[test]
    fn convert_bim_ref_allele_parses_a1_and_a2() {
        let parse = |value: &str| {
            let parsed = Cli::try_parse_from([
                "empiroar",
                "convert",
                "--bed",
                "data.bed",
                "--bim",
                "data.bim",
                "--fam",
                "data.fam",
                "--output",
                "out",
                "--bim-ref-allele",
                value,
            ])
            .expect("parse should succeed");
            let Commands::Convert(args) = parsed.command.expect("subcommand") else {
                panic!("expected convert subcommand");
            };
            args.bim_ref_allele
        };
        assert_eq!(parse("a1"), BimRefAllele::A1);
        assert_eq!(parse("a2"), BimRefAllele::A2);
        assert_eq!(parse("unknown"), BimRefAllele::Unknown);
    }

    #[test]
    fn convert_ref_from_id_flag_sets_true() {
        let parsed = Cli::try_parse_from([
            "empiroar",
            "convert",
            "--bed",
            "data.bed",
            "--bim",
            "data.bim",
            "--fam",
            "data.fam",
            "--output",
            "out",
            "--ref-from-id",
        ])
        .expect("parse should succeed");
        let Commands::Convert(args) = parsed.command.expect("subcommand") else {
            panic!("expected convert subcommand");
        };
        assert!(
            args.ref_from_id,
            "--ref-from-id should set ref_from_id=true"
        );
    }

    #[test]
    fn gwas_fet_defaults_are_the_new_rule() {
        let parsed = Cli::try_parse_from([
            "empiroar",
            "gwas",
            "--genetic-data",
            "g.roar",
            "--phenotype-data",
            "p.parquet",
            "--output",
            "out",
        ])
        .expect("parse");
        let Commands::Gwas(args) = parsed.command.expect("subcommand") else {
            panic!("expected gwas");
        };
        assert_eq!(args.fet_min_cell_count, 0);
        assert_eq!(args.fet_max_mac, 100);
        assert_eq!(args.fet_max_emcc, 3.0);
    }

    #[test]
    fn gwas_fet_ceilings_parse_and_reject_a_negative_emcc() {
        let parse = |extra: &[&str]| {
            let mut argv = vec![
                "empiroar",
                "gwas",
                "--genetic-data",
                "g.roar",
                "--phenotype-data",
                "p.parquet",
                "--output",
                "out",
            ];
            argv.extend_from_slice(extra);
            Cli::try_parse_from(argv)
        };
        let Commands::Gwas(args) = parse(&["--fet-max-mac", "0", "--fet-max-emcc", "2.5"])
            .expect("parse")
            .command
            .expect("subcommand")
        else {
            panic!("expected gwas");
        };
        assert_eq!(args.fet_max_mac, 0);
        assert_eq!(args.fet_max_emcc, 2.5);
        assert!(parse(&["--fet-max-emcc", "-1"]).is_err());
        assert!(parse(&["--fet-max-emcc", "inf"]).is_err());
    }

    #[test]
    fn gwas_spa_pthresh_rejects_zero() {
        let parsed = Cli::try_parse_from([
            "empiroar",
            "gwas",
            "--genetic-data",
            "g.roar",
            "--phenotype-data",
            "p.parquet",
            "--output",
            "out",
            "--spa-pthresh",
            "0",
        ]);
        assert!(parsed.is_err(), "spa-pthresh=0 must be rejected");
    }

    #[test]
    fn gwas_spa_pthresh_rejects_one() {
        let parsed = Cli::try_parse_from([
            "empiroar",
            "gwas",
            "--genetic-data",
            "g.roar",
            "--phenotype-data",
            "p.parquet",
            "--output",
            "out",
            "--spa-pthresh",
            "1",
        ]);
        assert!(parsed.is_err(), "spa-pthresh=1 must be rejected");
    }

    #[test]
    fn gwas_spa_pthresh_accepts_strictly_between_zero_and_one() {
        let parsed = Cli::try_parse_from([
            "empiroar",
            "gwas",
            "--genetic-data",
            "g.roar",
            "--phenotype-data",
            "p.parquet",
            "--output",
            "out",
            "--spa-pthresh",
            "0.05",
        ])
        .expect("spa-pthresh in (0,1) should parse");
        let Commands::Gwas(args) = parsed.command.expect("subcommand") else {
            panic!("expected gwas subcommand");
        };
        assert!((args.spa_pthresh - 0.05).abs() < f64::EPSILON);
    }

    fn annotations_with(run_id: Option<&str>) -> RunAnnotationArgs {
        RunAnnotationArgs {
            run_id: run_id.map(str::to_string),
            ..RunAnnotationArgs::default()
        }
    }

    /// An unset or blank id is generated and written back, so the caller that
    /// opened the log with the returned value keeps reading the same id off
    /// the args afterwards.
    #[test]
    fn assign_run_id_generates_and_writes_back_for_none_and_blank() {
        let mut unset = annotations_with(None);
        let id = unset.assign_run_id().expect("a generated id parses");
        assert_eq!(unset.run_id.as_deref(), Some(id.as_str()));

        let mut blank = annotations_with(Some("  "));
        let id = blank.assign_run_id().expect("a generated id parses");
        assert_eq!(blank.run_id.as_deref(), Some(id.as_str()));
        assert_ne!(
            unset.run_id, blank.run_id,
            "two generated ids must be distinct"
        );
    }

    /// A valid override is trimmed, canonicalized, and written back.
    #[test]
    fn assign_run_id_trims_and_canonicalizes_a_valid_override() {
        let mut annotations = annotations_with(Some("  run-1  "));
        let id = annotations.assign_run_id().expect("run-1 parses");
        assert_eq!(id, "run-1");
        assert_eq!(annotations.run_id.as_deref(), Some("run-1"));
    }

    /// An override [`crate::RunId`] rejects is an `Err` and the raw string
    /// stays exactly where it was: do not join it into a path, and keep it
    /// visible to the caller.
    #[test]
    fn assign_run_id_rejects_invalid_overrides_and_keeps_the_raw_string() {
        for raw in ["../x", ".hidden", &"a".repeat(129), "bad id"] {
            let mut annotations = annotations_with(Some(raw));
            assert!(
                annotations.assign_run_id().is_err(),
                "{raw:?} must be rejected"
            );
            assert_eq!(
                annotations.run_id.as_deref(),
                Some(raw),
                "{raw:?} must stay on the args verbatim"
            );
        }
    }

    /// The dataset catalog takes the operator's trimmed description over the
    /// tool's default; unset and blank both fall back to the default.
    #[cfg(any(feature = "convert", feature = "variant-filter", feature = "sample"))]
    #[test]
    fn catalog_description_prefers_a_non_blank_operator_description() {
        let described = |description: Option<&str>| RunAnnotationArgs {
            description: description.map(str::to_string),
            ..RunAnnotationArgs::default()
        };
        for blank in [None, Some(""), Some("   ")] {
            assert_eq!(described(blank).catalog_description("default"), "default");
        }
        assert_eq!(
            described(Some("  operator text ")).catalog_description("default"),
            "operator text"
        );
    }
}
