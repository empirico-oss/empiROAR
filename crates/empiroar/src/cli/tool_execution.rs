//! Native tool execution contract: typed, statically dispatched, PyO3-free.
//!
//! # Why this lives in the facade
//!
//! The contract needs exactly what the `cli` module already owns: the typed
//! `*Args`, the `run_*` / `run_python_subcommand` entry points,
//! and the run-log upload hook those entry points perform. Homing it in a
//! domain crate would force an upward dependency on the facade (or duplicate
//! that assembly), and one domain crate legitimately backs several distinct
//! tools — `empiroar-ld` carries `ld`, `ld-prune`, and `ld-clump` — so the
//! contract's unit is the *tool*, not the crate. The experimental boundary
//! also stays intact: MR's assembly is reached only through the facade, and
//! its marker compiles only under `causal-inference`, exactly like
//! [`super::run_mr`].
//!
//! # Why registration stays explicit
//!
//! The tool set is closed by the generated `ToolKind` table, and the
//! exhaustive matches over that table (here and in the PyO3 adapter) are the
//! guard: a generated identity without a marker, or a marker the adapter does
//! not dispatch, is a compile error, not a runtime surprise. There is no
//! plugin discovery, no `inventory`/linker self-registration, and no string
//! registry — a dynamically registered tool could not carry a typed `Args`
//! pair through this boundary without type erasure, which is what this
//! contract exists to avoid.
//!
//! # The boundary itself
//!
//! Nothing in this module may depend on PyO3 or on Python value types. Run
//! identity is not an outcome: every tool's args carry
//! [`RunAnnotationArgs`](super::args::RunAnnotationArgs), the caller binds
//! the run id there before [`ToolExecution::execute`], and that id names the
//! run log and, where the tool writes one, the run record. Converting engine
//! types to Python value classes is a PyO3 concern and stays in the adapter.
//! The `Send` bound mirrors the adapter's worker thread: args are moved into
//! it.

use std::error::Error;

#[cfg(feature = "burden")]
use super::args::BurdenArgs;
#[cfg(feature = "convert")]
use super::args::ConvertArgs;
#[cfg(feature = "finemap")]
use super::args::FinemapSusiexArgs;
#[cfg(feature = "gwas-filter")]
use super::args::GwasFilterArgs;
#[cfg(feature = "hail-filter")]
use super::args::HailFilterArgs;
#[cfg(feature = "causal-inference")]
use super::args::MrArgs;
#[cfg(feature = "multicombo")]
use super::args::MulticomboArgs;
#[cfg(feature = "pheno-analysis")]
use super::args::PhenoAssocArgs;
use super::args::RunAnnotated;
#[cfg(feature = "sample")]
use super::args::SampleArgs;
#[cfg(feature = "sample-qc")]
use super::args::SampleQcArgs;
#[cfg(feature = "variant-filter")]
use super::args::VariantFilterArgs;
#[cfg(feature = "variant-qc")]
use super::args::VariantQcArgs;
#[cfg(feature = "wgr")]
use super::args::WgrArgs;
#[cfg(feature = "pca")]
use super::args::{GrmArgs, KingArgs, PcaArgs, ProjectArgs};
#[cfg(feature = "gwas")]
use super::args::{GwasArgs, MetaArgs};
#[cfg(feature = "ld")]
use super::args::{LdArgs, LdClumpArgs, LdPruneArgs};

/// One tool's native execution: typed args in, no Python.
///
/// Implemented by one zero-sized marker per supported tool — a marker per
/// *tool*, not per crate, so `ld`, `ld-prune`, and `ld-clump` each carry their
/// own marker. Implementations must call the existing `cli` facade entry
/// points ([`super::run_python_subcommand`], [`super::run_ld_report`], …)
/// rather than domain engines directly: those entry points own the run-log
/// upload hook, and calling it from two places would double-upload while
/// bypassing it would silently drop it.
///
/// The set of markers is closed and mirrors the generated `ToolKind` table;
/// the exhaustive matches in this module's tests and in the PyO3 adapter are
/// what keep a new generated identity from shipping without its marker.
///
/// # Examples
///
/// Static dispatch, the only way this contract is consumed — one generic
/// function over the marker, no registry lookup, no type erasure. The caller
/// binds the run id on the args' annotations before `execute`:
///
/// ```
/// use empiroar::cli::args::{RunAnnotated, RunAnnotationArgs};
/// use empiroar::cli::tool_execution::ToolExecution;
/// use empiroar::cli::EmbedLogFlags;
///
/// #[derive(Default)]
/// struct ProbeArgs {
///     annotations: RunAnnotationArgs,
/// }
///
/// impl RunAnnotated for ProbeArgs {
///     fn annotations_mut(&mut self) -> &mut RunAnnotationArgs {
///         &mut self.annotations
///     }
/// }
///
/// struct Probe;
///
/// impl ToolExecution for Probe {
///     type Args = ProbeArgs;
///     fn blas_operation(_: &ProbeArgs) -> empiroar::blas::BlasOperation {
///         empiroar::blas::BlasOperation::NoBlas
///     }
///     fn execute(
///         args: ProbeArgs,
///         _: &empiroar_settings::Sourced<u32>,
///         _: EmbedLogFlags,
///     ) -> Result<(), Box<dyn std::error::Error>> {
///         assert_eq!(args.annotations.run_id.as_deref(), Some("caller-assigned"));
///         Ok(())
///     }
/// }
///
/// let mut args = ProbeArgs::default();
/// args.annotations_mut().run_id = Some("caller-assigned".to_string());
/// let run_id = args.annotations_mut().assign_run_id()?;
/// let threads = empiroar_settings::Sourced::new(1, empiroar_settings::Source::Default);
/// Probe::execute(args, &threads, Default::default())?;
/// assert_eq!(run_id, "caller-assigned");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait ToolExecution {
    /// The tool's typed CLI args (the facade's own `*Args` struct). Moved
    /// onto the adapter's worker thread, so it must be `Send`; the caller
    /// binds the run id through [`RunAnnotated`] before dispatch.
    type Args: RunAnnotated + Send;

    /// The operation context this tool's runs claim for the checked BLAS
    /// policy. Only the tool knows whether its analysis calls BLAS, so the
    /// settings preflight asks the marker rather than guessing. `auto` is
    /// one inner thread for every BLAS-capable tool.
    ///
    /// # Arguments
    ///
    /// * `args` — the tool's parsed CLI arguments (the same value `execute`
    ///   receives, by reference here).
    fn blas_operation(args: &Self::Args) -> crate::blas::BlasOperation;

    /// Executes one run of this tool through the facade's entry point.
    ///
    /// Args:
    ///     args: the tool's parsed CLI arguments, by value (the worker
    ///         thread owns them for the run). Their annotations already
    ///         carry the bound run id.
    ///     threads: the resolved `runtime.threads` budget of the process,
    ///         the same typed value that sized the pool — the one execution
    ///         value the facade still transports. No worker budget is
    ///         carried: remote I/O consumes the storage policy the typed
    ///         runs' preflight accepted at the composition root.
    ///     flags: `log` / `no_log` / `quiet` from the typed config. The CLI
    ///         reads those from argv; `Tool.run` does not parse argv.
    ///
    /// Raises (as `Err`):
    ///     The facade entry point's error, unchanged — the PyO3 adapter
    ///     owns mapping it to the Python error surface.
    fn execute(
        args: Self::Args,
        threads: &empiroar_settings::Sourced<u32>,
        flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>>;
}

/// The `pheno-assoc` tool: covariate-adjusted phenotype-phenotype
/// association. The engine stamps the bound id on its metadata sidecar.
#[cfg(feature = "pheno-analysis")]
pub struct PhenoAssoc;

#[cfg(feature = "pheno-analysis")]
impl ToolExecution for PhenoAssoc {
    type Args = PhenoAssocArgs;

    fn blas_operation(_args: &PhenoAssocArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::PhenoAssoc
    }

    fn execute(
        args: PhenoAssocArgs,
        threads: &empiroar_settings::Sourced<u32>,
        flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::run_pheno_assoc(&args, threads, flags)?;
        Ok(())
    }
}

/// The `gwas-filter` tool. No BLAS: it reads and writes parquet.
#[cfg(feature = "gwas-filter")]
pub struct GwasFilter;

#[cfg(feature = "gwas-filter")]
impl ToolExecution for GwasFilter {
    type Args = GwasFilterArgs;

    fn blas_operation(_args: &GwasFilterArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::NoBlas
    }

    fn execute(
        args: GwasFilterArgs,
        threads: &empiroar_settings::Sourced<u32>,
        _flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::experimental_gwas_filter::run(&args, threads)
    }
}

/// The `mr` tool: pairwise Mendelian randomization — a tool behind the
/// experimental boundary. Gated by build feature only; no runtime gate
/// applies (the Python surface runs `Tool.run` ungated for `mr`). The
/// engine's pair accounting is persisted in the run's metadata envelope
/// (`analysis_specific.counts`, a `PairwiseMrCounts`).
#[cfg(feature = "causal-inference")]
pub struct Mr;

#[cfg(feature = "causal-inference")]
impl ToolExecution for Mr {
    type Args = MrArgs;

    /// Returns `BackendDefault` so Python `Tool.run` and the CLI table record
    /// the same BLAS policy. The shipped `ivw_fe` estimator is a scalar sum
    /// and does not call BLAS.
    ///
    /// # Arguments
    ///
    /// * `_args` — the parsed MR arguments; the BLAS operation is fixed.
    fn blas_operation(_args: &MrArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::BackendDefault
    }

    fn execute(
        args: MrArgs,
        threads: &empiroar_settings::Sourced<u32>,
        flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::run_mr(&args, threads, flags)?;
        Ok(())
    }
}

/// The `finemap-susiex` tool. No BLAS: LD comes from the bit-packed kernels.
#[cfg(feature = "finemap")]
pub struct FinemapSusiex;

#[cfg(feature = "finemap")]
impl ToolExecution for FinemapSusiex {
    type Args = FinemapSusiexArgs;

    fn blas_operation(_args: &FinemapSusiexArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::NoBlas
    }

    fn execute(
        args: FinemapSusiexArgs,
        threads: &empiroar_settings::Sourced<u32>,
        _flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::experimental_finemap_susiex::run(&args, threads)
    }
}
/// The `multicombo` tool. No BLAS: bitmap algebra over a roar dataset.
#[cfg(feature = "multicombo")]
pub struct Multicombo;

#[cfg(feature = "multicombo")]
impl ToolExecution for Multicombo {
    type Args = MulticomboArgs;

    fn blas_operation(_args: &MulticomboArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::NoBlas
    }

    fn execute(
        args: MulticomboArgs,
        threads: &empiroar_settings::Sourced<u32>,
        _flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::experimental_multicombo::run(&args, threads)
    }
}

/// The `hail-filter` tool. No BLAS: it reads Hail tables and writes parquet.
#[cfg(feature = "hail-filter")]
pub struct HailFilter;

#[cfg(feature = "hail-filter")]
impl ToolExecution for HailFilter {
    type Args = HailFilterArgs;

    fn blas_operation(_args: &HailFilterArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::NoBlas
    }

    fn execute(
        args: HailFilterArgs,
        threads: &empiroar_settings::Sourced<u32>,
        _flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::experimental_hail_filter::run(&args, threads)
    }
}

/// The `gwas` tool: streaming genome-wide association.
#[cfg(feature = "gwas")]
pub struct Gwas;

#[cfg(feature = "gwas")]
impl ToolExecution for Gwas {
    type Args = GwasArgs;

    fn blas_operation(_: &GwasArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::Gwas
    }

    fn execute(
        args: GwasArgs,
        threads: &empiroar_settings::Sourced<u32>,
        flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::run_python_subcommand(super::SupportedPythonCommand::Gwas(args), threads, flags)
    }
}

/// The `wgr` tool: whole-genome regression (LOCO offsets).
#[cfg(feature = "wgr")]
pub struct Wgr;

#[cfg(feature = "wgr")]
impl ToolExecution for Wgr {
    type Args = WgrArgs;

    fn blas_operation(_args: &WgrArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::Wgr
    }

    fn execute(
        args: WgrArgs,
        threads: &empiroar_settings::Sourced<u32>,
        flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::run_python_subcommand(super::SupportedPythonCommand::Wgr(args), threads, flags)
    }
}

/// The `meta` tool: IVW meta-analysis over existing GWAS output.
#[cfg(feature = "gwas")]
pub struct Meta;

#[cfg(feature = "gwas")]
impl ToolExecution for Meta {
    type Args = MetaArgs;

    fn blas_operation(_args: &MetaArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::NoBlas
    }

    fn execute(
        args: MetaArgs,
        threads: &empiroar_settings::Sourced<u32>,
        flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::run_python_subcommand(super::SupportedPythonCommand::Meta(args), threads, flags)
    }
}

/// The `pca` tool: genetic principal component analysis.
#[cfg(feature = "pca")]
pub struct Pca;

#[cfg(feature = "pca")]
impl ToolExecution for Pca {
    type Args = PcaArgs;

    fn blas_operation(args: &PcaArgs) -> crate::blas::BlasOperation {
        if args.gram_free {
            crate::blas::BlasOperation::PcaStreaming
        } else {
            crate::blas::BlasOperation::BackendDefault
        }
    }

    fn execute(
        args: PcaArgs,
        threads: &empiroar_settings::Sourced<u32>,
        flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::run_python_subcommand(super::SupportedPythonCommand::Pca(args), threads, flags)
    }
}

/// The `pca-project` tool: projecting samples onto existing PCA loadings.
#[cfg(feature = "pca")]
pub struct PcaProject;

#[cfg(feature = "pca")]
impl ToolExecution for PcaProject {
    type Args = ProjectArgs;

    fn blas_operation(_args: &ProjectArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::BackendDefault
    }

    fn execute(
        args: ProjectArgs,
        threads: &empiroar_settings::Sourced<u32>,
        flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::run_python_subcommand(super::SupportedPythonCommand::Project(args), threads, flags)
    }
}

/// The `grm` tool: standardized genetic relationship matrix.
#[cfg(feature = "pca")]
pub struct Grm;

#[cfg(feature = "pca")]
impl ToolExecution for Grm {
    type Args = GrmArgs;

    fn blas_operation(_args: &GrmArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::BackendDefault
    }

    fn execute(
        args: GrmArgs,
        threads: &empiroar_settings::Sourced<u32>,
        flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::run_python_subcommand(super::SupportedPythonCommand::Grm(args), threads, flags)
    }
}

/// The `king` tool: KING-robust pairwise kinship.
#[cfg(feature = "pca")]
pub struct King;

#[cfg(feature = "pca")]
impl ToolExecution for King {
    type Args = KingArgs;

    fn blas_operation(_args: &KingArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::NoBlas
    }

    fn execute(
        args: KingArgs,
        threads: &empiroar_settings::Sourced<u32>,
        flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::run_python_subcommand(super::SupportedPythonCommand::King(args), threads, flags)
    }
}

/// The `variant-qc` tool: per-variant, per-sample-set call statistics. The
/// engine stamps the bound id on its metadata sidecar
/// (`metadata/variant_qc_run__{run_id}.jsonl`).
#[cfg(feature = "variant-qc")]
pub struct VariantQc;

#[cfg(feature = "variant-qc")]
impl ToolExecution for VariantQc {
    type Args = VariantQcArgs;

    fn blas_operation(_args: &VariantQcArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::NoBlas
    }

    fn execute(
        args: VariantQcArgs,
        threads: &empiroar_settings::Sourced<u32>,
        flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::run_python_subcommand(
            super::SupportedPythonCommand::VariantQc(args),
            threads,
            flags,
        )
    }
}

/// The `convert` tool: dataset format conversion.
#[cfg(feature = "convert")]
pub struct Convert;

#[cfg(feature = "convert")]
impl ToolExecution for Convert {
    type Args = ConvertArgs;

    fn blas_operation(_args: &ConvertArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::NoBlas
    }

    fn execute(
        args: ConvertArgs,
        threads: &empiroar_settings::Sourced<u32>,
        flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::run_python_subcommand(super::SupportedPythonCommand::Convert(args), threads, flags)
    }
}

/// The `burden` tool: gene-burden aggregation.
#[cfg(feature = "burden")]
pub struct Burden;

#[cfg(feature = "burden")]
impl ToolExecution for Burden {
    type Args = BurdenArgs;

    fn blas_operation(_args: &BurdenArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::NoBlas
    }

    fn execute(
        args: BurdenArgs,
        threads: &empiroar_settings::Sourced<u32>,
        flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::run_python_subcommand(super::SupportedPythonCommand::Burden(args), threads, flags)
    }
}

/// The `sample-qc` tool: per-sample Hail `sample_qc` metrics.
#[cfg(feature = "sample-qc")]
pub struct SampleQc;

#[cfg(feature = "sample-qc")]
impl ToolExecution for SampleQc {
    type Args = SampleQcArgs;

    fn blas_operation(_args: &SampleQcArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::NoBlas
    }

    fn execute(
        args: SampleQcArgs,
        threads: &empiroar_settings::Sourced<u32>,
        flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::run_python_subcommand(
            super::SupportedPythonCommand::SampleQc(args),
            threads,
            flags,
        )
    }
}

/// The `variant-filter` tool: filtering variants and samples.
#[cfg(feature = "variant-filter")]
pub struct VariantFilter;

#[cfg(feature = "variant-filter")]
impl ToolExecution for VariantFilter {
    type Args = VariantFilterArgs;

    fn blas_operation(_args: &VariantFilterArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::NoBlas
    }

    fn execute(
        args: VariantFilterArgs,
        threads: &empiroar_settings::Sourced<u32>,
        flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::run_python_subcommand(
            super::SupportedPythonCommand::VariantFilter(args),
            threads,
            flags,
        )
    }
}

/// The `sample` tool: variant subsampling.
#[cfg(feature = "sample")]
pub struct Sample;

#[cfg(feature = "sample")]
impl ToolExecution for Sample {
    type Args = SampleArgs;

    fn blas_operation(_args: &SampleArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::NoBlas
    }

    fn execute(
        args: SampleArgs,
        threads: &empiroar_settings::Sourced<u32>,
        flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::run_python_subcommand(super::SupportedPythonCommand::Sample(args), threads, flags)
    }
}

// ---------------------------------------------------------------------------
// The LD family: their facade entry points still return typed summaries,
// but that payload is persisted in the run's metadata envelope, so the
// markers discard it.
// ---------------------------------------------------------------------------

/// The `ld` tool: the window LD report. The engine returns one
/// [`empiroar_ld::parquet_ld::LdReportSummary`], persisted in the run's
/// metadata envelope as `analysis_specific.summary`.
#[cfg(feature = "ld")]
pub struct Ld;

#[cfg(feature = "ld")]
impl ToolExecution for Ld {
    type Args = LdArgs;

    fn blas_operation(_args: &LdArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::NoBlas
    }

    fn execute(
        args: LdArgs,
        threads: &empiroar_settings::Sourced<u32>,
        flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::run_ld_report(&args, threads, flags)?;
        Ok(())
    }
}

/// The `ld-prune` tool: one
/// [`empiroar_ld::ld_prune::SampleSetSummary`] per sample set, persisted in
/// the run's metadata envelope as `analysis_specific.sample_sets`.
#[cfg(feature = "ld")]
pub struct LdPrune;

#[cfg(feature = "ld")]
impl ToolExecution for LdPrune {
    type Args = LdPruneArgs;

    fn blas_operation(_args: &LdPruneArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::NoBlas
    }

    fn execute(
        args: LdPruneArgs,
        threads: &empiroar_settings::Sourced<u32>,
        flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::run_ld_prune(&args, threads, flags)?;
        Ok(())
    }
}

/// The `ld-clump` tool: one
/// [`empiroar_ld::ld_clump::ClumpUnitSummary`] per analyzed
/// `(sample set, phenotype)` unit, persisted in the run's metadata envelope
/// as `analysis_specific.units`.
#[cfg(feature = "ld")]
pub struct LdClump;

#[cfg(feature = "ld")]
impl ToolExecution for LdClump {
    type Args = LdClumpArgs;

    fn blas_operation(_args: &LdClumpArgs) -> crate::blas::BlasOperation {
        crate::blas::BlasOperation::NoBlas
    }

    fn execute(
        args: LdClumpArgs,
        threads: &empiroar_settings::Sourced<u32>,
        flags: super::EmbedLogFlags,
    ) -> Result<(), Box<dyn Error>> {
        super::run_ld_clump(&args, threads, flags)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compiles only when `M` implements the contract with exactly this
    /// associated type — the wiring the PyO3 adapter's exhaustive dispatch
    /// instantiates, pinned at compile time rather than by a runtime lookup.
    fn assert_marker_contract<M, A>()
    where
        M: ToolExecution<Args = A>,
    {
    }

    /// The marker table: one row per generated `ToolKind` identity, the same
    /// pairing the PyO3 adapter's exhaustive match instantiates. A row that
    /// stops compiling is a marker whose `Args` drifted from the contract
    /// the adapter relies on; a missing row is a generated identity
    /// without a marker. The `Mr` row compiles only under `causal-inference`,
    /// mirroring the generated `ToolKind::Mr` variant.
    #[test]
    fn marker_wiring_matches_the_generated_tool_table() {
        #[cfg(feature = "gwas")]
        {
            assert_marker_contract::<Gwas, GwasArgs>();
            assert_marker_contract::<Meta, MetaArgs>();
        }
        #[cfg(feature = "wgr")]
        assert_marker_contract::<Wgr, WgrArgs>();
        #[cfg(feature = "pca")]
        {
            assert_marker_contract::<Pca, PcaArgs>();
            assert_marker_contract::<PcaProject, ProjectArgs>();
            assert_marker_contract::<Grm, GrmArgs>();
            assert_marker_contract::<King, KingArgs>();
        }
        #[cfg(feature = "convert")]
        assert_marker_contract::<Convert, ConvertArgs>();
        #[cfg(feature = "variant-qc")]
        assert_marker_contract::<VariantQc, VariantQcArgs>();
        #[cfg(feature = "variant-filter")]
        assert_marker_contract::<VariantFilter, VariantFilterArgs>();
        #[cfg(feature = "sample")]
        assert_marker_contract::<Sample, SampleArgs>();
        #[cfg(feature = "burden")]
        assert_marker_contract::<Burden, BurdenArgs>();
        #[cfg(feature = "sample-qc")]
        assert_marker_contract::<SampleQc, SampleQcArgs>();
        #[cfg(feature = "ld")]
        {
            assert_marker_contract::<Ld, LdArgs>();
            assert_marker_contract::<LdPrune, LdPruneArgs>();
            assert_marker_contract::<LdClump, LdClumpArgs>();
        }
        #[cfg(feature = "pheno-analysis")]
        assert_marker_contract::<PhenoAssoc, PhenoAssocArgs>();
        #[cfg(feature = "causal-inference")]
        assert_marker_contract::<Mr, MrArgs>();
        #[cfg(feature = "gwas-filter")]
        assert_marker_contract::<GwasFilter, GwasFilterArgs>();
        #[cfg(feature = "hail-filter")]
        assert_marker_contract::<HailFilter, HailFilterArgs>();
        #[cfg(feature = "finemap")]
        assert_marker_contract::<FinemapSusiex, FinemapSusiexArgs>();
        #[cfg(feature = "multicombo")]
        assert_marker_contract::<Multicombo, MulticomboArgs>();
    }

    /// The marker-table BLAS operation for the command a `Commands` value
    /// names, or `None` for the commands that are not `Tool.run` tools
    /// (conditional GWAS, gather/QC-only commands, help) — those have no
    /// marker, and the CLI table is their single BLAS owner.
    fn marker_blas_operation(command: &crate::cli::Commands) -> Option<crate::blas::BlasOperation> {
        match command {
            #[cfg(feature = "gwas")]
            crate::cli::Commands::Gwas(args) => Some(Gwas::blas_operation(args)),
            #[cfg(feature = "gwas")]
            crate::cli::Commands::Meta(args) => Some(Meta::blas_operation(args)),
            #[cfg(feature = "wgr")]
            crate::cli::Commands::Wgr(args) => Some(Wgr::blas_operation(args)),
            #[cfg(feature = "pca")]
            crate::cli::Commands::Pca(args) => Some(Pca::blas_operation(args)),
            #[cfg(feature = "pca")]
            crate::cli::Commands::Project(args) => Some(PcaProject::blas_operation(args)),
            #[cfg(feature = "pca")]
            crate::cli::Commands::Grm(args) => Some(Grm::blas_operation(args)),
            #[cfg(feature = "pca")]
            crate::cli::Commands::King(args) => Some(King::blas_operation(args)),
            #[cfg(feature = "convert")]
            crate::cli::Commands::Convert(args) => Some(Convert::blas_operation(args)),
            #[cfg(feature = "variant-filter")]
            crate::cli::Commands::VariantFilter(args) => Some(VariantFilter::blas_operation(args)),
            #[cfg(feature = "ld")]
            crate::cli::Commands::Ld(args) => Some(Ld::blas_operation(args)),
            #[cfg(feature = "ld")]
            crate::cli::Commands::LdPrune(args) => Some(LdPrune::blas_operation(args)),
            #[cfg(feature = "ld")]
            crate::cli::Commands::LdClump(args) => Some(LdClump::blas_operation(args)),
            #[cfg(feature = "pheno-analysis")]
            crate::cli::Commands::PhenoAssoc(args) => Some(PhenoAssoc::blas_operation(args)),
            // The exhaustive inner match mirrors the generated `ToolKind`
            // row set: a new experimental tool without a marker breaks this
            // compile, exactly like the wiring test above.
            #[cfg(any(
                feature = "causal-inference",
                feature = "gwas-filter",
                feature = "hail-filter",
                feature = "finemap",
                feature = "multicombo",
                feature = "burden",
                feature = "sample"
            ))]
            crate::cli::Commands::Experimental(experimental) => match &experimental.command {
                #[cfg(feature = "causal-inference")]
                super::super::args::ExperimentalCommands::Mr(args) => {
                    Some(Mr::blas_operation(args))
                }
                #[cfg(feature = "gwas-filter")]
                super::super::args::ExperimentalCommands::GwasFilter(args) => {
                    Some(GwasFilter::blas_operation(args))
                }
                #[cfg(feature = "hail-filter")]
                super::super::args::ExperimentalCommands::HailFilter(args) => {
                    Some(HailFilter::blas_operation(args))
                }
                #[cfg(feature = "finemap")]
                super::super::args::ExperimentalCommands::FinemapSusiex(args) => {
                    Some(FinemapSusiex::blas_operation(args))
                }
                #[cfg(feature = "multicombo")]
                super::super::args::ExperimentalCommands::Multicombo(args) => {
                    Some(Multicombo::blas_operation(args))
                }
                #[cfg(feature = "burden")]
                super::super::args::ExperimentalCommands::Burden(args) => {
                    Some(Burden::blas_operation(args))
                }
                #[cfg(feature = "sample")]
                super::super::args::ExperimentalCommands::Sample(args) => {
                    Some(Sample::blas_operation(args))
                }
            },
            // The commands with no marker: conditional GWAS, gather/QC-only
            // commands, `otel-trace`, citation, and help. They are listed
            // explicitly — no `_` catch-all — so a new `Commands` variant
            // fails this compile until it is classified as a marker row or
            // an explicit non-marker, the same guard the wiring test's
            // inner match gives the experimental group.
            #[cfg(feature = "gwas")]
            crate::cli::Commands::GwasConditional(_)
            | crate::cli::Commands::GwasConditionalLoci(_) => None,
            #[cfg(feature = "pca")]
            crate::cli::Commands::GrmGather(_) => None,
            #[cfg(feature = "variant-qc")]
            crate::cli::Commands::VariantQc(args) => Some(VariantQc::blas_operation(args)),
            #[cfg(feature = "sample-qc")]
            crate::cli::Commands::SampleQc(args) => Some(SampleQc::blas_operation(args)),
            #[cfg(feature = "otel")]
            crate::cli::Commands::OtelTrace(_) => None,
            crate::cli::Commands::Citation(_) | crate::cli::Commands::Help => None,
        }
    }

    /// One analysis must claim one checked-BLAS policy whichever entry point
    /// starts it: Python `Tool.run` asks the marker, argv dispatch asks the
    /// CLI table, and a drift means an explicit `blas.threads` is applied and
    /// recorded on one path while the other merely validates it. MR is the
    /// case that drifted after the merge (marker `NoBlas`, CLI
    /// `BackendDefault`). The marker returns `BackendDefault` so Python
    /// `Tool.run` and the CLI table record the same BLAS policy. The shipped
    /// `ivw_fe` estimator is a scalar sum and does not call BLAS.
    ///
    /// Each row is a minimal parseable argv for one marker tool, driven
    /// through the same `Cli` parse the CLI funnel uses. `pca` appears twice
    /// because its operation is the one data-dependent split (`--gram-free`
    /// selects the streaming engine before work starts).
    ///
    /// The rows cannot silently skip a tool: each row carries its clap
    /// token, and the completeness check at the end walks clap's own
    /// generated subcommand tree (built from the same `args.rs` definition
    /// `xtask` generates `ToolKind` from), so a new tool is a new
    /// subcommand that fails the test until a row names it — the drift the
    /// hand-listed rows alone could not catch.
    #[test]
    fn marker_blas_operations_agree_with_the_cli_table() {
        use clap::Parser;

        // Rows: (clap token, label, minimal parseable argv).
        let rows: &[(&str, &str, &[&str])] = &[
            #[cfg(feature = "gwas")]
            (
                "gwas",
                "gwas",
                &[
                    "gwas",
                    "--genetic-data",
                    "g",
                    "--phenotype-data",
                    "p",
                    "--output",
                    "o",
                ],
            ),
            #[cfg(feature = "gwas")]
            (
                "meta",
                "meta",
                &["meta", "--gwas-output", "s", "--output", "o"],
            ),
            #[cfg(feature = "wgr")]
            (
                "wgr",
                "wgr",
                &[
                    "wgr",
                    "--genetic-data",
                    "g",
                    "--phenotype-data",
                    "p",
                    "--covariate-data",
                    "c",
                    "--output",
                    "o",
                ],
            ),
            #[cfg(feature = "pca")]
            (
                "pca",
                "pca (dense)",
                &["pca", "--genetic-data", "g", "--output", "o"],
            ),
            #[cfg(feature = "pca")]
            (
                "pca",
                "pca (gram-free)",
                &["pca", "--genetic-data", "g", "--output", "o", "--gram-free"],
            ),
            #[cfg(feature = "pca")]
            (
                "pca-project",
                "pca-project",
                &[
                    "pca-project",
                    "--genetic-data",
                    "g",
                    "--loadings",
                    "l",
                    "--output",
                    "o",
                ],
            ),
            #[cfg(feature = "pca")]
            (
                "grm",
                "grm",
                &["grm", "--genetic-data", "g", "--output", "o"],
            ),
            #[cfg(feature = "pca")]
            (
                "king",
                "king",
                &["king", "--genetic-data", "g", "--output", "o"],
            ),
            #[cfg(feature = "convert")]
            ("convert", "convert", &["convert", "--output", "o"]),
            #[cfg(feature = "variant-qc")]
            (
                "variant-qc",
                "variant-qc",
                &["variant-qc", "--genetic-data", "g", "--output", "o"],
            ),
            #[cfg(feature = "sample-qc")]
            (
                "sample-qc",
                "sample-qc",
                &["sample-qc", "--genetic-data", "g", "--output", "o"],
            ),
            #[cfg(feature = "variant-filter")]
            (
                "variant-filter",
                "variant-filter",
                &["variant-filter", "--input", "i", "--output", "o"],
            ),
            #[cfg(feature = "sample")]
            (
                "sample",
                "sample",
                &["experimental", "sample", "--input", "i", "--output", "o"],
            ),
            #[cfg(feature = "burden")]
            (
                "burden",
                "burden",
                &[
                    "experimental",
                    "burden",
                    "--input",
                    "i",
                    "--burdens",
                    "b",
                    "--output",
                    "o",
                ],
            ),
            #[cfg(feature = "ld")]
            ("ld", "ld", &["ld", "--genetic-data", "g", "--output", "o"]),
            #[cfg(feature = "ld")]
            (
                "ld-prune",
                "ld-prune",
                &["ld-prune", "--genetic-data", "g", "--output", "o"],
            ),
            #[cfg(feature = "ld")]
            (
                "ld-clump",
                "ld-clump",
                &["ld-clump", "--genetic-data", "g", "--output", "o"],
            ),
            #[cfg(feature = "pheno-analysis")]
            (
                "pheno-assoc",
                "pheno-assoc",
                &[
                    "pheno-assoc",
                    "--predictor-data",
                    "p",
                    "--response-data",
                    "r",
                    "--output",
                    "o",
                ],
            ),
            #[cfg(feature = "causal-inference")]
            (
                "mr",
                "experimental mr",
                &["experimental", "mr", "--gwas-results", "s", "--output", "o"],
            ),
            #[cfg(feature = "gwas-filter")]
            (
                "gwas-filter",
                "experimental gwas-filter",
                &[
                    "experimental",
                    "gwas-filter",
                    "--gwas-results",
                    "s",
                    "--output",
                    "o",
                    "--p-threshold",
                    "0.05",
                ],
            ),
            #[cfg(feature = "hail-filter")]
            (
                "hail-filter",
                "experimental hail-filter",
                &[
                    "experimental",
                    "hail-filter",
                    "--hail-tables",
                    "tables",
                    "--output",
                    "o",
                    "--p-threshold",
                    "0.05",
                ],
            ),
            #[cfg(feature = "finemap")]
            (
                "finemap-susiex",
                "experimental finemap-susiex",
                &[
                    "experimental",
                    "finemap-susiex",
                    "--gwas-output",
                    "g",
                    "--phenotype",
                    "p",
                    "--genetic-data",
                    "d",
                    "--region",
                    "1:1-2",
                    "--output",
                    "o",
                ],
            ),
            #[cfg(feature = "multicombo")]
            (
                "multicombo",
                "experimental multicombo",
                &[
                    "experimental",
                    "multicombo",
                    "--input",
                    "i",
                    "--combos",
                    "c",
                    "--output",
                    "o",
                ],
            ),
        ];

        for (subcommand, label, argv) in rows {
            let cli = crate::cli::Cli::try_parse_from(
                std::iter::once("empiroar").chain(argv.iter().copied()),
            )
            .unwrap_or_else(|error| panic!("{label} argv must parse: {error}"));
            let command = cli.command.as_ref().expect("row carries a subcommand");
            // The row's declared token must be the command its argv parses
            // to: a copy-pasted argv under the wrong token would claim a
            // tool's coverage while never checking it, and the completeness
            // pass below (which only sees tokens) could not notice.
            assert_eq!(
                command_subcommand_token(command),
                *subcommand,
                "{label}: row token matches the parsed subcommand"
            );
            let marker = marker_blas_operation(command)
                .unwrap_or_else(|| panic!("{label} must map to a marker for the parity check"));
            let cli_operation = crate::cli::blas_operation(Some(command));
            assert_eq!(
                marker, cli_operation,
                "{label}: marker and CLI BLAS operations must agree"
            );
        }

        // Completeness, both directions, against clap's generated tree:
        // every leaf subcommand is either a marker row or an explicitly
        // listed non-marker command (a new tool without a row fails), and
        // every row and every non-marker entry names a subcommand that
        // clap actually generated (a rename or a typo fails instead of
        // leaving a stale list entry behind).
        let leaves = generated_leaf_subcommand_names();
        let non_markers = non_marker_subcommand_tokens();
        for name in &leaves {
            assert!(
                rows.iter().any(|(token, ..)| token == name)
                    || non_markers.contains(&name.as_str()),
                "subcommand {name} is neither a marker parity row nor a listed non-marker command; \
                 add the row (or classify it) so the BLAS parity check cannot skip it"
            );
        }
        for (token, ..) in rows {
            assert!(
                leaves.iter().any(|name| name == token),
                "parity row {token} is not a generated subcommand (renamed?)"
            );
        }
        for token in &non_markers {
            assert!(
                leaves.iter().any(|name| name == token),
                "non-marker entry {token} is not a generated subcommand (renamed?)"
            );
        }
    }

    /// The clap token of a parsed `Commands` value, for the row
    /// self-check above. `Commands` carries no accessor for its own
    /// subcommand name, so this re-derives it from the variant — the same
    /// spelling `ToolKind::name` persists. The nested experimental group
    /// resolves to its leaf token (`mr`), matching the row that drives
    /// it, with an exhaustive inner match so a new prototype under the
    /// group breaks this compile until it is classified here too.
    fn command_subcommand_token(command: &crate::cli::Commands) -> &'static str {
        match command {
            #[cfg(feature = "gwas")]
            crate::cli::Commands::Gwas(_) => "gwas",
            #[cfg(feature = "gwas")]
            crate::cli::Commands::GwasConditional(_) => "gwas-conditional",
            #[cfg(feature = "gwas")]
            crate::cli::Commands::GwasConditionalLoci(_) => "gwas-conditional-loci",
            #[cfg(feature = "gwas")]
            crate::cli::Commands::Meta(_) => "meta",
            #[cfg(feature = "convert")]
            crate::cli::Commands::Convert(_) => "convert",
            #[cfg(feature = "wgr")]
            crate::cli::Commands::Wgr(_) => "wgr",
            #[cfg(feature = "pca")]
            crate::cli::Commands::Pca(_) => "pca",
            #[cfg(feature = "pca")]
            crate::cli::Commands::Project(_) => "pca-project",
            #[cfg(feature = "pca")]
            crate::cli::Commands::Grm(_) => "grm",
            #[cfg(feature = "pca")]
            crate::cli::Commands::GrmGather(_) => "grm-gather",
            #[cfg(feature = "pca")]
            crate::cli::Commands::King(_) => "king",
            #[cfg(feature = "variant-qc")]
            crate::cli::Commands::VariantQc(_) => "variant-qc",
            #[cfg(feature = "sample-qc")]
            crate::cli::Commands::SampleQc(_) => "sample-qc",
            #[cfg(feature = "variant-filter")]
            crate::cli::Commands::VariantFilter(_) => "variant-filter",
            #[cfg(feature = "ld")]
            crate::cli::Commands::LdPrune(_) => "ld-prune",
            #[cfg(feature = "ld")]
            crate::cli::Commands::LdClump(_) => "ld-clump",
            #[cfg(feature = "ld")]
            crate::cli::Commands::Ld(_) => "ld",
            #[cfg(feature = "pheno-analysis")]
            crate::cli::Commands::PhenoAssoc(_) => "pheno-assoc",
            #[cfg(any(
                feature = "causal-inference",
                feature = "gwas-filter",
                feature = "hail-filter",
                feature = "finemap",
                feature = "multicombo",
                feature = "burden",
                feature = "sample"
            ))]
            crate::cli::Commands::Experimental(experimental) => match &experimental.command {
                #[cfg(feature = "causal-inference")]
                super::super::args::ExperimentalCommands::Mr(_) => "mr",
                #[cfg(feature = "gwas-filter")]
                super::super::args::ExperimentalCommands::GwasFilter(_) => "gwas-filter",
                #[cfg(feature = "hail-filter")]
                super::super::args::ExperimentalCommands::HailFilter(_) => "hail-filter",
                #[cfg(feature = "finemap")]
                super::super::args::ExperimentalCommands::FinemapSusiex(_) => "finemap-susiex",
                #[cfg(feature = "multicombo")]
                super::super::args::ExperimentalCommands::Multicombo(_) => "multicombo",
                #[cfg(feature = "burden")]
                super::super::args::ExperimentalCommands::Burden(_) => "burden",
                #[cfg(feature = "sample")]
                super::super::args::ExperimentalCommands::Sample(_) => "sample",
            },
            #[cfg(feature = "otel")]
            crate::cli::Commands::OtelTrace(_) => "otel-trace",
            crate::cli::Commands::Citation(_) => "citation",
            crate::cli::Commands::Help => "help",
        }
    }

    /// Every leaf subcommand name clap generates for the `Cli` definition,
    /// recursing into nested groups (`experimental` contributes its `mr`
    /// leaf, not itself). This is the generated tool surface: `args.rs` is
    /// the same definition `xtask` generates `ToolKind` from, so a new
    /// tool appears here with no hand-maintained step in this file.
    fn generated_leaf_subcommand_names() -> Vec<String> {
        use clap::CommandFactory;

        fn collect(command: &clap::Command, names: &mut Vec<String>) {
            let nested = command.get_subcommands().count();
            if nested == 0 {
                names.push(command.get_name().to_owned());
                return;
            }
            for child in command.get_subcommands() {
                collect(child, names);
            }
        }

        let mut names = Vec::new();
        collect(&crate::cli::Cli::command(), &mut names);
        names
    }

    /// The leaf subcommands that have no `Tool.run` marker, gated exactly
    /// like their `Commands` variants so the list stays exact under every
    /// feature combination: conditional GWAS, the GRM gather, `otel-trace`,
    /// citation, and help. The CLI table alone owns these commands, so
    /// they are absent from the parity rows; the completeness check still
    /// requires each to be a real generated subcommand.
    fn non_marker_subcommand_tokens() -> Vec<&'static str> {
        vec![
            #[cfg(feature = "gwas")]
            "gwas-conditional",
            #[cfg(feature = "gwas")]
            "gwas-conditional-loci",
            #[cfg(feature = "pca")]
            "grm-gather",
            #[cfg(feature = "otel")]
            "otel-trace",
            "citation",
            "help",
        ]
    }

    /// Holds the process-wide run-log slot and cancel flag for one drive.
    ///
    /// `cargo test -p empiroar --lib` runs these tests beside dispatch tests
    /// that open a session and call `request_cancel`. Without both locks a
    /// parallel test makes `open` console-only or the engine returns
    /// `Cancelled`. The guard clears the flag on drop so a set flag cannot
    /// leak into the next test.
    struct EngineDriveGuard {
        _log: std::sync::MutexGuard<'static, ()>,
        _cancel: std::sync::MutexGuard<'static, ()>,
    }

    impl Drop for EngineDriveGuard {
        fn drop(&mut self) {
            empiroar_core::cancel::reset_cancel();
        }
    }

    fn hold_engine_drive() -> EngineDriveGuard {
        let log = empiroar_runtime::run_log::logging_test_lock();
        let cancel = empiroar_core::cancel::cancel_test_lock();
        empiroar_core::cancel::reset_cancel();
        EngineDriveGuard {
            _log: log,
            _cancel: cancel,
        }
    }

    /// The generic drive the PyO3 adapter performs: assign the run id on the
    /// args' annotations (the explicit id, else a generated one), then
    /// execute the marker, statically dispatched. Returns the assigned id.
    fn drive<M: ToolExecution>(mut args: M::Args) -> Result<String, Box<dyn std::error::Error>> {
        let _guard = hold_engine_drive();
        let run_id = args.annotations_mut().assign_run_id()?;
        let threads = crate::cli::test_budget(1);
        M::execute(args, &threads, crate::cli::EmbedLogFlags::default())?;
        Ok(run_id)
    }

    /// `args` with `run_id` as the caller's explicit id.
    fn with_run_id<A: RunAnnotated>(mut args: A, run_id: &str) -> A {
        args.annotations_mut().run_id = Some(run_id.to_string());
        args
    }

    /// The marker `Tool.run` drives opens no run log, and the engine refuses
    /// an `--output` inside `--input` before writing anything, so the Python
    /// path leaves the input untouched too.
    #[test]
    #[cfg(feature = "multicombo")]
    fn multicombo_marker_refuses_an_output_in_the_input_and_writes_nothing() {
        use clap::Parser;
        let tmp = tempfile::TempDir::new().expect("tmp");
        let input = tmp.path().join("cohort.roar");
        std::fs::create_dir(&input).expect("input dir");
        let output = input.join("combos.roar");
        let cli = crate::cli::Cli::try_parse_from([
            "empiroar",
            "experimental",
            "multicombo",
            "--input",
            input.to_str().expect("utf-8"),
            "--combos",
            "/nonexistent/combos.jsonl",
            "--output",
            output.to_str().expect("utf-8"),
        ])
        .expect("parse");
        let Some(crate::cli::args::Commands::Experimental(experimental)) = cli.command else {
            panic!("expected experimental");
        };
        #[allow(irrefutable_let_patterns)]
        let crate::cli::args::ExperimentalCommands::Multicombo(args) = experimental.command
        else {
            panic!("expected multicombo");
        };
        let err = drive::<Multicombo>(args).expect_err("refused");
        assert!(
            err.to_string().contains("is inside the --input dataset"),
            "{err}"
        );
        assert_eq!(std::fs::read_dir(&input).expect("read_dir").count(), 0);
    }

    /// The facade entry points a marker must reach for its errors to be the
    /// engine's own: each smoke drives a marker against nonexistent inputs
    /// and asserts the engine's failure propagates as `Err` (the PyO3 adapter
    /// maps this to the Python error surface unchanged). A marker that
    /// fabricated success, or panicked, would fail here.
    #[test]
    #[cfg(feature = "gwas")]
    fn gwas_marker_propagates_engine_failure_on_missing_inputs() {
        let args =
            GwasArgs::with_required_paths("/nonexistent/g", "/nonexistent/p", "/nonexistent/o");
        assert!(
            drive::<Gwas>(args).is_err(),
            "the gwas marker must surface the engine's missing-input failure"
        );
    }

    #[test]
    #[cfg(feature = "gwas")]
    fn meta_marker_propagates_engine_failure_on_missing_inputs() {
        use clap::Parser;
        let cli = crate::cli::Cli::try_parse_from([
            "empiroar",
            "meta",
            "--gwas-output",
            "/nonexistent/meta-root",
            "--output",
            "/nonexistent/meta-out",
        ])
        .expect("meta args parse");
        let args = match cli.command {
            Some(crate::cli::Commands::Meta(args)) => args,
            other => panic!("expected meta, got {other:?}"),
        };
        assert!(
            drive::<Meta>(args).is_err(),
            "the meta marker must surface the engine's missing-input failure"
        );
    }

    #[test]
    #[cfg(feature = "variant-filter")]
    fn variant_filter_marker_propagates_engine_failure_on_missing_inputs() {
        use clap::Parser;
        let cli = crate::cli::Cli::try_parse_from([
            "empiroar",
            "variant-filter",
            "--input",
            "/nonexistent/in.roar",
            "--output",
            "/nonexistent/out.roar",
        ])
        .expect("variant-filter args parse");
        let args = match cli.command {
            Some(crate::cli::Commands::VariantFilter(args)) => args,
            other => panic!("expected variant-filter, got {other:?}"),
        };
        assert!(
            drive::<VariantFilter>(args).is_err(),
            "the variant-filter marker must surface the engine's missing-input failure"
        );
    }

    #[test]
    #[cfg(feature = "sample-qc")]
    fn sample_qc_marker_propagates_engine_failure_on_missing_inputs() {
        use clap::Parser;
        let out = tempfile::tempdir().unwrap();
        let cli = crate::cli::Cli::try_parse_from([
            "empiroar",
            "sample-qc",
            "--genetic-data",
            "/nonexistent/in.roar",
            "-o",
            out.path().to_str().unwrap(),
        ])
        .expect("sample-qc args parse");
        let args = match cli.command {
            Some(crate::cli::Commands::SampleQc(args)) => args,
            other => panic!("expected sample-qc, got {other:?}"),
        };
        assert!(
            drive::<SampleQc>(args).is_err(),
            "the sample-qc marker must surface the engine's missing-input failure"
        );
    }

    #[test]
    #[cfg(feature = "ld")]
    fn ld_marker_propagates_engine_failure_on_missing_inputs() {
        use clap::Parser;
        let cli = crate::cli::Cli::try_parse_from([
            "empiroar",
            "ld",
            "--genetic-data",
            "/nonexistent/ld.roar",
            "--output",
            "/nonexistent/ld-pairs.parquet",
            "--r2",
            "0.0",
        ])
        .expect("ld args parse");
        let args = match cli.command {
            Some(crate::cli::Commands::Ld(args)) => args,
            other => panic!("expected ld, got {other:?}"),
        };
        assert!(
            drive::<Ld>(args).is_err(),
            "the ld marker must surface the engine's missing-input failure"
        );
    }

    /// Real-engine runs over fixtures cheap enough to build inline. Python's
    /// `test_runs.py` pins the same identities end-to-end through `Tool.run`;
    /// these are the native-contract twins, so the high-cost engine fixtures
    /// are deliberately not duplicated.
    #[cfg(all(feature = "convert", feature = "ld", feature = "pheno-analysis"))]
    mod engine_runs {
        // `drive` is the generic dispatch helper from the parent test module;
        // the glob below pulls in the markers and the contract trait.
        use super::super::*;
        use super::{drive, with_run_id};

        use crate::cli::args::ConvertArgs;
        use clap::Parser;
        use empiroar_storage::WriteMode;
        use std::fs::{self, File};
        use std::io::{self, Write};
        use std::path::{Path, PathBuf};
        use tempfile::TempDir;

        use crate::cli::{Cli, Commands};

        /// A three-file PLINK trio small enough to convert in milliseconds:
        /// ten variants (five on chr1 within a 100 kb window, five on chr2)
        /// and four samples, laid out exactly like the convert CLI test
        /// fixture so the roar it produces is a real, loadable dataset.
        fn write_mini_plink(dir: &Path) -> io::Result<(PathBuf, PathBuf, PathBuf)> {
            let bed_path = dir.join("mini.bed");
            let bim_path = dir.join("mini.bim");
            let fam_path = dir.join("mini.fam");
            {
                let mut bim = File::create(&bim_path)?;
                for (chrom, pos) in [
                    ("1", 1000),
                    ("1", 1100),
                    ("1", 1200),
                    ("1", 1300),
                    ("1", 1400),
                    ("2", 2000),
                    ("2", 2100),
                    ("2", 2200),
                    ("2", 2300),
                    ("2", 2400),
                ] {
                    writeln!(bim, "{chrom}\tchr{chrom}:{pos}:A:T\t0\t{pos}\tA\tT")?;
                }
            }
            {
                let mut fam = File::create(&fam_path)?;
                writeln!(fam, "FAM1\tIND1\t0\t0\t1\t-9")?;
                writeln!(fam, "FAM1\tIND2\t0\t0\t2\t-9")?;
                writeln!(fam, "FAM2\tIND3\t0\t0\t1\t-9")?;
                writeln!(fam, "FAM2\tIND4\t0\t0\t2\t-9")?;
            }
            {
                let mut bed = File::create(&bed_path)?;
                bed.write_all(&[0x6c, 0x1b, 0x01])?;
                bed.write_all(&[
                    0b00_01_10_11,
                    0b00_00_00_00,
                    0b01_01_01_01,
                    0b10_10_10_10,
                    0b11_11_11_11,
                    0b00_01_10_11,
                    0b01_10_11_00,
                    0b10_11_00_01,
                    0b11_00_01_10,
                    0b00_01_10_11,
                ])?;
            }
            Ok((bed_path, bim_path, fam_path))
        }

        /// Parses a subcommand's args off the real `Cli`, the same surface
        /// the binary uses — no hand-built struct literals that could drift
        /// from the clap contract.
        fn parse_subcommand(argv: &[&str]) -> Cli {
            Cli::try_parse_from(std::iter::once("empiroar").chain(argv.iter().copied()))
                .expect("subcommand args parse")
        }

        /// Builds the convert args for the mini trio; each test that needs a
        /// roar dataset drives the Convert marker over them itself, so every
        /// assertion starts from a real, engine-written dataset.
        fn convert_args_for_mini_roar(dir: &TempDir) -> ConvertArgs {
            let (bed, bim, fam) = write_mini_plink(dir.path()).expect("plink fixture");
            let roar = dir.path().join("mini.roar");
            let mut args = ConvertArgs::for_plink_bed_triplet(
                roar.to_str().expect("utf8"),
                bed.to_str().expect("utf8"),
                bim.to_str().expect("utf8"),
                fam.to_str().expect("utf8"),
            );
            args.working_dir = dir.path().to_str().expect("utf8").to_string();
            args.write_mode = WriteMode::Overwrite;
            args
        }

        /// Without an explicit id a generated one is assigned, returned, and
        /// names the on-disk log.
        #[test]
        fn convert_marker_names_the_log_with_the_generated_id() {
            let tmp = TempDir::new().expect("tmp");
            let args = convert_args_for_mini_roar(&tmp);
            let run_id = drive::<Convert>(args).expect("the mini trio converts");
            assert!(
                tmp.path()
                    .join("mini.roar")
                    .join("logs")
                    .join(format!("convert_run__{run_id}.log"))
                    .is_file(),
                "the generated id names the on-disk log"
            );
        }

        /// A config-supplied `run_id` is the one identity: it names the log
        /// and is the id returned.
        #[test]
        fn convert_marker_keeps_the_explicit_id() {
            let tmp = TempDir::new().expect("tmp");
            let args = with_run_id(convert_args_for_mini_roar(&tmp), "wf-1");
            let run_id = drive::<Convert>(args).expect("the mini trio converts");
            assert_eq!(run_id, "wf-1");
            let logs = tmp.path().join("mini.roar").join("logs");
            assert!(logs.join("convert_run__wf-1.log").is_file());
        }

        fn catalog_description(roar: &Path) -> String {
            let catalog: serde_json::Value = serde_json::from_str(
                &fs::read_to_string(roar.join("metadata.json")).expect("catalog"),
            )
            .expect("catalog json");
            catalog["description"]
                .as_str()
                .expect("catalog description")
                .to_string()
        }

        /// The single annotation `--description` is the catalog description;
        /// without it the catalog keeps the convert default.
        #[test]
        fn convert_description_annotation_sets_the_catalog_description() {
            let tmp = TempDir::new().expect("tmp");
            let mut args = convert_args_for_mini_roar(&tmp);
            args.annotations.description = Some("operator text".to_string());
            drive::<Convert>(args).expect("the mini trio converts");
            assert_eq!(
                catalog_description(&tmp.path().join("mini.roar")),
                "operator text"
            );

            let tmp = TempDir::new().expect("tmp");
            drive::<Convert>(convert_args_for_mini_roar(&tmp)).expect("the mini trio converts");
            assert_eq!(
                catalog_description(&tmp.path().join("mini.roar")),
                crate::cli::embed_defaults::CONVERT_DESCRIPTION
            );
        }

        /// The burden marker's explicit id names the failed run's log. The
        /// engine's missing-input failure is the
        /// expected outcome here; the log session already existed by then.
        #[test]
        #[cfg(feature = "burden")]
        fn burden_marker_names_the_log_with_the_explicit_id() {
            let tmp = TempDir::new().expect("tmp");
            let out = tmp.path().join("burden-out");
            let mut args = crate::cli::args::BurdenArgs::for_dataset(
                "/nonexistent/in".to_string(),
                "/nonexistent/burden.parquet".to_string(),
                out.to_string_lossy().into_owned(),
            );
            args.annotations.run_id = Some("wf-1".to_string());
            let err = drive::<Burden>(args).expect_err("missing inputs fail the burden engine");
            assert!(!err.to_string().is_empty(), "the engine error is kept");
            assert!(
                out.join("logs").join("burden_run__wf-1.log").is_file(),
                "the explicit id names the burden log"
            );
        }

        /// KING writes no run record. The bound id still names the log.
        #[test]
        #[cfg(feature = "pca")]
        fn king_marker_names_the_log_with_the_explicit_id() {
            let tmp = TempDir::new().expect("tmp");
            let out = tmp.path().join("king-out");
            let mut args = crate::cli::args::KingArgs::with_required_paths(
                "/nonexistent/g",
                out.to_string_lossy().into_owned(),
            );
            args.annotations.run_id = Some("wf-king".to_string());
            let err = drive::<King>(args).expect_err("missing inputs fail the king engine");
            assert!(!err.to_string().is_empty(), "the engine error is kept");
            assert!(
                out.join("logs").join("king_run__wf-king.log").is_file(),
                "the explicit id names the king log"
            );
        }

        /// Sample reports its bound id after a real engine run, and that id
        /// names the run log.
        #[test]
        #[cfg(feature = "sample")]
        fn sample_marker_names_the_log_with_the_bound_id() {
            let tmp = TempDir::new().expect("tmp");
            let args = convert_args_for_mini_roar(&tmp);
            drive::<Convert>(args).expect("the mini trio converts");
            let roar = tmp.path().join("mini.roar");
            let out = tmp.path().join("sampled.roar");

            let cli = parse_subcommand(&[
                "experimental",
                "sample",
                "--input",
                roar.to_str().expect("utf8"),
                "--output",
                out.to_str().expect("utf8"),
                "--count",
                "2",
                "--seed",
                "5",
                "--run-id",
                "wf-1",
            ]);
            let args = match cli.command {
                Some(Commands::Experimental(crate::cli::ExperimentalArgs {
                    command: crate::cli::ExperimentalCommands::Sample(args),
                })) => args,
                other => panic!("expected sample, got {other:?}"),
            };
            let run_id = drive::<Sample>(args).expect("sampling the mini roar succeeds");
            assert_eq!(run_id, "wf-1");
            assert!(out.join("logs").join("sample_run__wf-1.log").is_file());
        }

        /// The variant-qc marker's bound id is the one the engine stamps on
        /// its sidecar, and named sample sets become the partitions. Driven
        /// in process, so the test binary's argv (which never names a
        /// sample-set flag) must not add an implicit `all_samples` set.
        #[test]
        #[cfg(feature = "variant-qc")]
        fn variant_qc_marker_stamps_the_bound_id_and_names_the_partitions() {
            let tmp = TempDir::new().expect("tmp");
            let args = convert_args_for_mini_roar(&tmp);
            drive::<Convert>(args).expect("the mini trio converts");
            let roar = tmp.path().join("mini.roar");
            let out = tmp.path().join("qc");
            let left = tmp.path().join("left.txt");
            let right = tmp.path().join("right.txt");
            fs::write(&left, "IND1\nIND2\n").expect("left ids");
            fs::write(&right, "IND3\nIND4\n").expect("right ids");
            let left_set = format!("LEFT={}", left.display());
            let right_set = format!("RIGHT={}", right.display());

            let cli = parse_subcommand(&[
                "variant-qc",
                "--genetic-data",
                roar.to_str().expect("utf8"),
                "--output",
                out.to_str().expect("utf8"),
                "--sample-set",
                &left_set,
                "--sample-set",
                &right_set,
                "--chromosomes",
                "chr1",
            ]);
            let args = match cli.command {
                Some(Commands::VariantQc(args)) => args,
                other => panic!("expected variant-qc, got {other:?}"),
            };
            let run_id = drive::<VariantQc>(with_run_id(args, "wf-qc"))
                .expect("variant-qc on the mini roar");
            assert_eq!(run_id, "wf-qc");

            let sidecar = out.join("metadata").join("variant_qc_run__wf-qc.jsonl");
            let envelope: serde_json::Value =
                serde_json::from_str(fs::read_to_string(&sidecar).expect("sidecar").trim())
                    .expect("sidecar json");
            assert_eq!(envelope["run_id"], "wf-qc");

            let mut partitions: Vec<String> = fs::read_dir(&out)
                .expect("output root")
                .filter_map(|entry| entry.ok())
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .filter(|name| name.starts_with("sample_set_id="))
                .collect();
            partitions.sort();
            assert_eq!(
                partitions,
                ["sample_set_id=LEFT", "sample_set_id=RIGHT"],
                "named sets only, no implicit all_samples"
            );
            assert!(out.join("sample_set_id=LEFT").join("chrom=chr1").is_dir());
        }

        /// Variant-filter reports its bound id after a real engine run, and
        /// that id names the run log.
        #[test]
        fn variant_filter_marker_names_the_log_with_the_bound_id() {
            let tmp = TempDir::new().expect("tmp");
            let args = convert_args_for_mini_roar(&tmp);
            drive::<Convert>(args).expect("the mini trio converts");
            let roar = tmp.path().join("mini.roar");
            let out = tmp.path().join("filtered.roar");
            let keep = tmp.path().join("keep.txt");
            std::fs::write(&keep, "chr1:1000:A:T\nchr1:1100:A:T\n").expect("variant list");

            let cli = parse_subcommand(&[
                "variant-filter",
                "--input",
                roar.to_str().expect("utf8"),
                "--output",
                out.to_str().expect("utf8"),
                "--variant-list",
                keep.to_str().expect("utf8"),
                "--run-id",
                "wf-1",
            ]);
            let args = match cli.command {
                Some(Commands::VariantFilter(args)) => args,
                other => panic!("expected variant-filter, got {other:?}"),
            };
            let run_id = drive::<VariantFilter>(args).expect("filtering the mini roar succeeds");
            assert_eq!(run_id, "wf-1");
            assert!(out
                .join("logs")
                .join("variant_filter_run__wf-1.log")
                .is_file());
        }

        /// The id bound on the ld annotations names the sidecar, and the
        /// engine's typed report summary is persisted in that envelope as
        /// `analysis_specific.summary`.
        #[test]
        fn ld_marker_reports_the_bound_id_and_stamps_the_sidecar() {
            let tmp = TempDir::new().expect("tmp");
            let args = convert_args_for_mini_roar(&tmp);
            drive::<Convert>(args).expect("the mini trio converts");
            let roar = tmp.path().join("mini.roar");
            let pairs = tmp.path().join("pairs.parquet");

            let cli = parse_subcommand(&[
                "ld",
                "--genetic-data",
                roar.to_str().expect("utf8"),
                "--output",
                pairs.to_str().expect("utf8"),
                "--r2",
                "0.0",
                "--window-kb",
                "100000",
            ]);
            let args = match cli.command {
                Some(Commands::Ld(args)) => args,
                other => panic!("expected ld, got {other:?}"),
            };
            let run_id = drive::<Ld>(with_run_id(args, "pre-assigned-ld-1"))
                .expect("the window report over the mini roar succeeds");
            assert_eq!(run_id, "pre-assigned-ld-1");
            let sidecar = tmp
                .path()
                .join("metadata")
                .join("ld_run__pre-assigned-ld-1.jsonl");
            let doc: serde_json::Value = serde_json::from_str(
                fs::read_to_string(&sidecar)
                    .expect("the sidecar carries the assigned id")
                    .trim(),
            )
            .expect("parseable sidecar");
            assert_eq!(doc["run_id"], "pre-assigned-ld-1");
            assert_eq!(doc["analysis_specific"]["summary"]["window_kb"], 100_000);
            assert_eq!(
                doc["analysis_specific"]["summary"]["sample_count_for_ld"],
                4
            );
        }

        /// The id bound on the ld-prune annotations names the sidecar, which
        /// carries one `sample_sets` row per sample set.
        #[test]
        fn ld_prune_marker_reports_the_bound_id_and_stamps_the_sidecar() {
            let tmp = TempDir::new().expect("tmp");
            let args = convert_args_for_mini_roar(&tmp);
            drive::<Convert>(args).expect("the mini trio converts");
            let roar = tmp.path().join("mini.roar");
            let out = tmp.path().join("pruned");

            let cli = parse_subcommand(&[
                "ld-prune",
                "--genetic-data",
                roar.to_str().expect("utf8"),
                "--output",
                out.to_str().expect("utf8"),
                "--window-kb",
                "100000",
            ]);
            let args = match cli.command {
                Some(Commands::LdPrune(args)) => args,
                other => panic!("expected ld-prune, got {other:?}"),
            };
            let run_id = drive::<LdPrune>(with_run_id(args, "pre-assigned-prune-1"))
                .expect("pruning the mini roar succeeds");
            assert_eq!(run_id, "pre-assigned-prune-1");
            let sidecar = out
                .join("metadata")
                .join("ld_prune_run__pre-assigned-prune-1.jsonl");
            let doc: serde_json::Value = serde_json::from_str(
                fs::read_to_string(&sidecar)
                    .expect("the sidecar carries the assigned id")
                    .trim(),
            )
            .expect("parseable sidecar");
            assert_eq!(doc["run_id"], "pre-assigned-prune-1");
            assert_eq!(
                doc["analysis_specific"]["sample_sets"][0]["sample_set_id"],
                "all_samples"
            );
        }

        /// The id bound on the pheno-assoc annotations names the sidecar,
        /// whose envelope carries the engine's `n_predictors` and
        /// `total_results_count`.
        #[test]
        fn pheno_assoc_marker_reports_the_bound_id_and_stamps_the_sidecar() {
            let tmp = TempDir::new().expect("tmp");

            // Two tiny delimited tables (the engine accepts csv/tsv inputs):
            // one predictor and one response over 80 samples.
            let predictors = tmp.path().join("predictors.tsv");
            let responses = tmp.path().join("responses.tsv");
            {
                let mut file = File::create(&predictors).expect("predictor table");
                writeln!(file, "person_id\tldl").expect("predictor header");
                for i in 0..80 {
                    writeln!(file, "s{i}\t{}", (i as f64) / 10.0).expect("predictor row");
                }
            }
            {
                let mut file = File::create(&responses).expect("response table");
                writeln!(file, "person_id\tt2d").expect("response header");
                for i in 0..80 {
                    writeln!(file, "s{i}\t{}", 0.5 * (i as f64) / 10.0).expect("response row");
                }
            }
            let out = tmp.path().join("pheno-out");

            let cli = parse_subcommand(&[
                "pheno-assoc",
                "--predictor-data",
                predictors.to_str().expect("utf8"),
                "--response-data",
                responses.to_str().expect("utf8"),
                "--output",
                out.to_str().expect("utf8"),
            ]);
            let args = match cli.command {
                Some(Commands::PhenoAssoc(args)) => args,
                other => panic!("expected pheno-assoc, got {other:?}"),
            };
            let run_id = drive::<PhenoAssoc>(with_run_id(args, "pheno-assigned-1"))
                .expect("the tiny pheno-assoc run succeeds");
            assert_eq!(run_id, "pheno-assigned-1");
            let sidecar = out
                .join("metadata")
                .join("pheno_assoc_run__pheno-assigned-1.jsonl");
            let doc: serde_json::Value = serde_json::from_str(
                fs::read_to_string(&sidecar)
                    .expect("the sidecar carries the assigned id")
                    .trim(),
            )
            .expect("parseable sidecar");
            assert_eq!(doc["run_id"], "pheno-assigned-1");
            assert_eq!(doc["analysis_specific"]["n_predictors"], 1);
            assert_eq!(doc["analysis_specific"]["total_results_count"], 1);
        }
    }
}
