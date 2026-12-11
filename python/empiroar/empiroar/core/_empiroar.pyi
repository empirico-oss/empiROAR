from collections.abc import Callable, Mapping
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    Protocol,
    SupportsIndex,
    TypeVar,
)

from obstore.store import ClientConfig

if TYPE_CHECKING:
    import pyarrow

    from empiroar.core.inputs import InputRef
    from empiroar.results.records.results import (
        GwasResultRecord,
        LdClumpRecord,
        LdPairRecord,
        MetaResultRecord,
        MrInstrumentRecord,
        MrResultRecord,
        PhenoAssocResultRecord,
        WgrResultRecord,
    )
    from empiroar.results.results import (
        GwasResults,
        LdClumpResults,
        LdPairsResults,
        LdPruneResults,
        MetaResults,
        MrResults,
        PhenoAssocResults,
        RoarDataset,
        SampleQcResults,
        SusiexResults,
        VariantQcResults,
        WgrResults,
    )

"""Type stubs for the PyO3 extension `empiroar.core._empiroar`."""

# The `Tool` descriptor's type parameters: `C` the config class the tool
# runs, `R` the results reader its output feeds (stub-only: the binding
# lives in `empiroar.results`). `R` exists only in this stub — the runtime
# class is generic so `Tool[...]` subscripts at runtime, but it carries
# no reader state. `C` is invariant (it appears in both `config_type`'s
# return and `output_path`'s parameter); `R` is covariant.
C = TypeVar("C")
R_co = TypeVar("R_co", covariant=True)

class Tool(Generic[C, R_co]):
    """Descriptor for one empiroar CLI tool.

    Reaches Python only through the generated `Config.tool()` classmethods and
    :func:`tool_by_name`; it is not constructible directly. Identity is the
    tool name: descriptors of the same tool compare equal, hash alike, and key
    one dict slot.
    """

    @property
    def name(self) -> str:
        """The tool's unique name: the clap token of its subcommand."""

    @property
    def config_type(self) -> type[C]:
        """The generated config class this tool runs."""

    def output_path(self, config: C) -> str:
        """The output path `config` will write.

        Args:
            config: a config of exactly this tool's `config_type`; anything
                else raises `TypeError`.
        """

    def run(self, config: C) -> RunHandle[C, R_co]:
        """Run `config` through this tool's engine, in process.

        One analysis at a time (a concurrent run raises), the
        GIL released while the engine runs, and a pending
        `KeyboardInterrupt` observed mid-run.

        Args:
            config: a config of exactly this tool's `config_type`; anything
                else raises `TypeError` before any engine work starts.

        Returns:
            The frozen run handle: the tool, the exact config, the run id
            bound before dispatch, and the output path. The run's
            tool-specific information is the persisted v2 metadata
            envelope.

        Raises:
            EmpiroarError: If the engine run fails.
            KeyboardInterrupt: If the run is cancelled or interrupted.
        """

class RunHandle(Generic[C, R_co]):
    """The typed result of one `Tool.run` call.

    Not constructible from Python: runs are the only source of handles.
    The run id is bound before dispatch: the config's `run_id`, or a
    generated one. It names the run log and, where the tool writes one,
    the run record. A handle carries identity only: the run's
    tool-specific information is the persisted v2 metadata envelope,
    read back through the results readers.
    """

    @property
    def tool(self) -> Tool[C, R_co]:
        """The tool descriptor that ran the config."""

    @property
    def config(self) -> C:
        """The exact config object the run consumed."""

    @property
    def run_id(self) -> str:
        """The run's id, bound before dispatch."""

    @property
    def output_path(self) -> str:
        """The output path the run wrote (the config's `output`)."""

class ToolConfig(Protocol[R_co]):
    """A config class that knows its tool.

    The protocol the generic workflow executor accepts: one config class whose
    `tool()` carries the results reader `R` its runs feed, plus the CLI and
    dict surfaces the executor persists per step.
    """

    @classmethod
    def tool(cls) -> Tool[Any, R_co]:
        """The tool descriptor, carrying the reader type `R`."""

    def to_cli_tokens(self) -> list[str]: ...
    def to_dict(self) -> dict[str, Any]: ...

def tool_by_name(name: str) -> Tool[Any, Any]:
    """Look up a tool by its unique name — the path persisted run state takes
    to reopen its tool.

    Args:
        name: a tool name as recorded by a run (the clap token of the tool's
            subcommand, e.g. `"gwas"` or `"pca-project"`).

    Returns:
        The `Tool` descriptor for that name.

    Raises:
        ValueError: If `name` is not a known tool name.
    """

class LdChromosomeStats:
    """Per-chromosome counters from a window LD report.

    A frozen value type converted from the engine's own summary struct.
    """

    chromosome: str
    qc_pass: int
    pairs_emitted: int
    comparisons: int
    dense_packed_pairs: int
    dense_packed_missing_pairs: int
    bitset_missing_pairs: int
    sparse_pairs: int
    r2_bound_skipped: int
    input: int
    """Pre-QC decoded variants; 0 on older payloads."""
    dropped_qc: int
    """Variants removed by QC; 0 on older payloads."""
    unique_variants: int
    """Distinct variants in at least one emitted pair; 0 on older payloads."""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LdChromosomeStats:
        """Build one per-chromosome record from a JSON-compatible mapping.

        Args:
            data: the mapping a run's metadata carries for this
                chromosome. Unknown keys are ignored; omitted fields
                fall back to the engine serde defaults.
        """

    def to_dict(self) -> dict[str, Any]:
        """The canonical serde wire shape, as a detached mapping."""

class LdReportSummary:
    """Aggregate summary of a window pairwise LD report (``empiroar ld``).

    Enum-valued fields (``metrics``, ``dense_fast_path``, ``pack_mode``,
    ``r2_bound_skip``)
    carry the Rust ``serde`` snake_case serialization, which is **not**
    always identical to the config kwarg / CLI-flag strings. In particular
    ``metrics="r2,dprime"`` (config) surfaces here as ``"r2_dprime"``.
    Single-word variants (``"r2"``, ``"auto"``, ``"on"``, ``"off"``,
    ``"all"``, ``"gated"``) coincide with the config strings.
    """

    window_kb: int
    window_variants: int
    window_r2: float | None
    metrics: str
    dense_fast_path: str
    dense_fast_path_enabled: bool
    pack_mode: str
    sample_count_for_ld: int
    total_pairs: int
    total_comparisons: int
    total_r2_bound_skipped: int
    r2_bound_skip: str
    per_chromosome: list[LdChromosomeStats]
    elapsed_seconds: float
    package_version: str
    index_variants_requested: int
    index_variants_matched: int
    index_variants_missing: list[str]
    total_input: int
    total_dropped_qc: int
    total_qc_pass: int
    total_unique_variants: int
    window_dprime: float | None
    window_dprime_minor: float | None
    window_dprime_signed: float | None

    @classmethod
    def from_json(cls, raw: str) -> LdReportSummary:
        """Parse one serialized engine ``LdReportSummary`` payload.

        Args:
            raw: the JSON object a run returns and records, including
                older payloads that predate the defaulted fields.
        """

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LdReportSummary:
        """Build the report summary from a JSON-compatible mapping.

        Args:
            data: the ``analysis_specific.summary`` mapping a run's
                metadata carries, including older payloads that
                predate the defaulted fields.
        """

    def to_dict(self) -> dict[str, Any]:
        """The canonical serde wire shape, as a detached mapping."""

class LdPruneChromosomeStats:
    """Per-chromosome counters from an LD pruning run.

    A frozen value type converted from the engine's own summary struct.
    """

    input: int
    qc_pass: int
    kept: int
    pruned: int
    comparisons: int
    skipped_dead: int
    dense_packed_variants: int
    dense_packed_pairs: int
    dense_packed_missing_pairs: int
    sparse_pairs: int
    miss_bitset_variants: int
    bitset_missing_pairs: int
    rounds: int
    r2_bound_skipped: int
    prune_in_path: str
    """The ``prune.in`` this run wrote for the chromosome,
    relative to the run's recorded ``output_root``; empty when
    this run wrote nothing here (write-time skips) and on older
    payloads."""
    prune_out_path: str
    """Same contract as ``prune_in_path``, for ``prune.out``."""
    clusters_path: str
    """Same contract as ``prune_in_path``, for ``clusters.tsv``."""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LdPruneChromosomeStats:
        """Build one per-chromosome record from a JSON-compatible
        mapping.

        Args:
            data: the chromosome's stats mapping inside a sample
                set's ``per_chromosome`` pair. Unknown keys are ignored;
                omitted counters fall back to the engine serde
                defaults.
        """

    def to_dict(self) -> dict[str, Any]:
        """The canonical serde wire shape, as a detached mapping."""

class LdPruneSampleSetSummary:
    """Per-sample-set summary of an LD pruning run (``empiroar ld-prune``).

    Enum-valued fields (``prune_mode``, ``dense_fast_path``, ``tie_break``)
    carry the Rust ``serde`` snake_case serialization, which is **not**
    always identical to the config kwarg / CLI-flag strings. In particular
    ``prune_mode="approx-mis"`` (config) surfaces here as ``"approx_mis"``,
    and ``"parallel-tiling"`` as ``"parallel_tiling"``. ``"parallel"``/
    ``"greedy"`` coincide.

    ``variant_qc`` is left as a plain mapping (the resolved QC thresholds)
    to stay forward-compatible with the Rust ``SampleSetVariantQcConfig``.
    """

    sample_set_id: str
    r2_threshold: float
    window_kb: int
    window_variants: int
    prune_mode: str
    prune_batch_size: int
    prune_prefetch_depth: int
    prune_decode_width: int
    prune_tile_blocks: int
    prune_tile_halo_blocks: int
    prune_wave_blocks: int
    dense_fast_path: str
    dense_fast_path_enabled: bool
    tie_break: str
    source_path: str
    sample_count_for_ld: int
    variant_qc: dict[str, Any]
    total_input: int
    total_qc_pass: int
    total_kept: int
    total_pruned: int
    per_chromosome: list[tuple[str, LdPruneChromosomeStats]]
    elapsed_seconds: float
    description: str | None
    package_version: str
    pruned_at_utc: str

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LdPruneSampleSetSummary:
        """Build one sample-set summary from a JSON-compatible mapping.

        Args:
            data: one entry of the ``analysis_specific.sample_sets``
                list a run's metadata carries. Unknown keys are
                ignored (a ``description`` key among them -- the
                envelope owns descriptions); omitted fields fall back
                to the engine serde defaults, including ``variant_qc``
                for older payloads.
        """

    def to_dict(self) -> dict[str, Any]:
        """The canonical serde wire shape, as a detached mapping.

        ``per_chromosome`` serializes as arrays of two-element
        arrays; no payload ``description`` key is ever emitted.
        """

class LdClumpUnitSummary:
    """Per-``(sample_set, phenotype)`` summary of a clumping run
    (``ld-clump``).

    A frozen value type converted from the engine's own summary struct.
    """

    sample_set_id: str
    phenotype_id: str
    clump_p1: float
    clump_p2: float
    clump_r2: float
    clump_kb: int
    clump_mode: str
    sample_count_for_ld: int
    significant_records: int
    panel_matched_variants: int
    working_set_variants: int
    num_clumps: int
    sum_in_window_candidates: int
    num_members: int
    num_unassigned: int
    total_comparisons: int
    r2_bound_skipped: int
    elapsed_seconds: float
    description: str | None
    package_version: str
    clumped_at_utc: str
    parquet_path: str
    """This unit's clump parquet path, relative to the run's
    recorded ``output_root``; empty on older runs, skipped units,
    and units that wrote nothing."""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LdClumpUnitSummary:
        """Build one clumping unit summary from a JSON-compatible
        mapping.

        Args:
            data: one entry of the ``analysis_specific.units`` list a
                run's metadata carries. Unknown keys are ignored; an
                absent ``parquet_path`` defaults to the engine's
                empty string (older runs did not record one).
        """

    def to_dict(self) -> dict[str, Any]:
        """The canonical serde wire shape, as a detached mapping."""

class PairwiseMrCounts:
    """Pair accounting from a pairwise-MR run.

    ``declined`` is the only measure of what a screen saved: a declined
    pair emits no result row, so it is otherwise indistinguishable from
    a pair never attempted.

    **A prototype payload.** A frozen value type converted from the
    engine's own summary struct.
    """

    estimates: int
    failed_fits: int
    caveated_fits: int
    declined: int
    self_pairs_skipped: int
    failed_exposures: int
    exposures_without_instruments: int
    pairs_abandoned: int

    @classmethod
    def from_json(cls, raw: str) -> PairwiseMrCounts:
        """Parse one serialized engine ``CausalCounts`` payload.

        Args:
            raw: the ``counts`` object of a ``PairwiseMrSummary``.
        """

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PairwiseMrCounts:
        """Build the pair accounting from a JSON-compatible mapping.

        Args:
            data: the ``analysis_specific.counts`` mapping a run's
                metadata carries; fully defaulted, so an empty
                mapping yields all-zero counters.
        """

    def to_dict(self) -> dict[str, Any]:
        """The canonical serde wire shape, as a detached mapping."""

class EmpiroarError(RuntimeError):
    """Raised when the native empiroar CLI path fails."""

class Scheme:
    """Storage scheme discriminant exposed by the native extension.

    Mirrors the Rust ``Scheme`` enum and is the single source of truth for
    scheme literals: dispatch on identity (``spec.scheme == Scheme.Gcs``) and
    read the ``scheme://`` prefix from :attr:`uri_prefix` rather than encoding
    ``"gs://"``/``"s3://"`` in Python.
    """

    Local: Scheme
    Gcs: Scheme
    S3: Scheme
    @property
    def uri_prefix(self) -> str | None:
        """Scheme URI prefix (``"gs://"``/``"s3://"``); ``None`` for local paths."""

class _FilesystemSpec:
    """Filesystem specification returned by extract_filesystem_spec.

    Describes the storage backend where empiroar writes its output.
    Python callers use this to open the same storage location with
    their own client (e.g. pyarrow, fsspec, obstore).
    """

    scheme: Scheme
    """Storage scheme; source of truth for dispatch and the scheme URI prefix."""
    bucket: str | None
    """Remote object-store bucket name; ``None`` for local paths."""
    root_prefix: str
    """Root prefix within the bucket, or the full local path."""
    client_options: ClientConfig | None
    """Client options, e.g. ``{"connect_timeout": "30s"}`` for remote stores."""

class GwasConfig:
    genetic_data: str
    """Roar genotype dataset to test (local path or `gs://`)."""
    phenotype_data: str
    """Wide phenotype table: a parquet file or directory, or a local .csv, .tsv, .txt, or extensionless delimited file."""
    covariate_data: str | None
    """Covariate table: a parquet file or directory, or a local .csv, .tsv, .txt, or extensionless delimited file."""
    output: str
    """Directory for the partitioned GWAS parquet and its metadata sidecar."""
    phenotype_list: str | None
    """Phenotype ids to score, one per line. Omit to score every phenotype column, unless `--phenotypes` names a subset."""
    phenotypes: list[str] | None
    """Comma-separated phenotype ids. Omit to score every phenotype column."""
    block_size: int
    """Rows per association block, at least 1"""
    prefetch_depth: int
    """Capacity of the background block-decode prefetch queue, in blocks. `0` (default) is auto: depth 2. `1` is synchronous (no extra thread). `>= 2` uses that channel capacity."""
    prefetch_read_concurrency: int
    """Threads in the dedicated block-decode pool, on top of `--threads`. `0` (default) is 8. Used only when `--prefetch-depth` resolves above 1; depth 1 stays on the caller thread, one row group at a time. A pool size, not a count of in-flight GETs."""
    phenotype_batch_size: int | None
    """Phenotypes scored together in one genotype pass."""
    memory_budget: str | None
    """Pick the phenotype batch size from a memory budget: a size in GiB (`48`, `12.5`, `48G` or `48GiB`), or `auto` for 90% of the detected memory (the cgroup limit when set)."""
    loco_root: str | None
    """LOCO offset root from a prior `wgr` run. Omit to fit without LOCO offsets."""
    loco_root_override: dict[str, str] | None
    """Per-sample-set LOCO root, `SAMPLE_SET=PATH` (repeatable). Overrides `--loco-root` for that set; without configured sample sets the run's set is `all_samples`. Overrides that leave no set of the run with a root fail the run; with `--allow-missing-loco-offsets` those sets are recorded as `loco_skip` instead."""
    allow_missing_loco_offsets: bool
    """Record a requested (sample set, phenotype, chromosome) with no LOCO offset partition, whose partition holds none of the set's samples, or whose sample set has no LOCO root while LOCO is configured for another set, as `loco_skip` and analyze the other pairs and sample sets. Default: such a gap fails the run before that phenotype batch is scored, and the error lists the missing pairs. A partition with fewer finite offsets than `--min-qt-samples` is `loco_skip` either way."""
    binary_correction: Literal["firth", "spa", "none"]
    """Corrections applied to a binary score test."""
    firth_threshold: float
    """Score p-value below which Firth logistic regression refits a binary row, in `(0, 1]`."""
    spa_pthresh: float
    """P-value threshold at which SPA correction is attempted, in `(0, 1)`."""
    fet_max_mac: int
    """Fisher's exact replaces a triggered Firth or SPA correction when the row's effective minor allele count, `min(ALT, REF)` on the emitted contingency table (the count `--min-effective-mac-filter` uses), is at most this and its expected min cell is at most `--fet-max-emcc`. A row equal to either ceiling takes Fisher's exact. A failed Firth fit inside both ceilings is relabelled `FisherExact` with Fisher's exact computed for that row, with or without `--always-fisher-exact`. `0` disables both. Called min cell count is not part of this decision."""
    fet_max_emcc: float
    """Inclusive expected-min-cell ceiling paired with `--fet-max-mac`. Expected min cell is `min(cases, controls) * min(ALT alleles, REF alleles) / genotyped samples`. The check is `numerator <= bound * n`. An integer bound such as 3 has no rounding, so a row at exactly 3 takes Fisher's exact. A fractional bound rounds `bound * n` once. `0` disables the route."""
    common_carrier_threshold: int
    """Carrier count (hets + alternate homozygotes, not MAC) at or above which a binary phenotype-major task is one variant. One phenotype in the block counts carriers in that phenotype's cohort. Two or more share the block mask: ancestry, or ancestry intersected with covariate-present rows when covariates are loaded. Variants below the threshold stay in a contiguous run of at most `selected / (threads * 4)` selected variants, where `selected` counts the selected variants in the block, and at least 1. `0` isolates every variant. Quantitative scans ignore this flag."""
    firth_sparse_mac_threshold: int
    """MAC threshold for sparse Firth (binary traits)"""
    min_qt_samples: int
    """Minimum complete samples for a quantitative (sample set, phenotype) pair, and minimum called samples for a quantitative variant row. Default 3, matching intercept-only PLINK linear regression: more samples than the intercept and the genotype. Residual degrees of freedom of `y ~ Q + g` can still require more. `0` is rejected. Binary association kernels ignore this flag. The same value is the LOCO coverage floor for binary and quantitative pairs: a pair with fewer finite offsets is `loco_skip`. Pass `10` for the previous hardcoded floor. A quantitative pair below the floor is recorded as `quantitative_sample_floor` and writes no partition."""
    fet_min_cell_count: int
    """A binary row whose called 2x2 table has a cell below N takes Fisher's exact test as its headline and skips score, Firth, and SPA. The row is still emitted. `0` turns this route off. Quantitative traits ignore it."""
    always_fisher_exact: bool
    """Fills the companion Fisher's exact p-value in `fe_p_value` on every score and Firth row. That number does not become the headline. A failed fit is relabelled `FisherExact` only inside both `--fet-max-mac` and `--fet-max-emcc`; outside the ceilings, or with either ceiling at `0`, the reported test stays the one that failed. The written headline stays blank. Without this flag a failed Firth fit inside the ceilings is still relabelled, with Fisher's exact computed for that row only. A score computation error (`score_computation`) is always relabelled `FisherExact`."""
    covariate_preflight_auto_remediate: bool
    """Run the covariate preflight phase before null-model precompute: classify each (sample_set, phenotype[, chromosome]) covariate-only design for separation / rank deficiency and skip the unfittable pairs (recording them as `covariate_preflight_skipped` rather than letting them fail in precompute). Screening is per phenotype on the fit cohort, for binary and quantitative traits, and a covariate level seen once is dropped. Default off → no preflight, behavior unchanged."""
    allow_missing_covariates: bool
    """Allow samples with a missing covariate row or a non-finite used covariate value to be dropped from the analysis cohort. Default: error if any sample in the sample set is incomplete on the used covariates."""
    sample_set_config: str | None
    """JSONL sample-set config. Omit to analyze one implicit `all_samples` set."""
    sample_set: dict[str, str] | None
    """Repeatable cohort file `NAME=PATH` (FAM, column 2, or one id per line). Omit to analyze one implicit `all_samples` set."""
    covariates: list[str] | None
    """Comma-separated covariate columns. Omit to use every column except the sample-id column and id aliases (`eid`, `person_id`, `FID`, `IID`, `master_index`, `master_idx`, `sample_id`, `id`, `index`). A non-numeric column is an error; name the numeric columns here to leave it out. A name absent from the file, or a sample-id alias, is an error."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """How an existing output partition is handled. Default: `error-if-exists`. `gwas-conditional` and `gwas-conditional-loci` refuse `append-skip-existing`: neither has a unit it can skip."""
    variant_list: str | None
    """Variant selector input for GWAS. Accepts a file with one variant ID per line, an inline comma-separated list of variant IDs, an `ld-prune` output directory, or one `sample_set_id=` partition of that directory."""
    target_chromosomes: list[str] | None
    """Comma-separated chromosomes to test. Omit to test every chromosome."""
    trait_type: Literal["binary", "quantitative"] | None
    """`binary` (values 0, 1, 2; any other value, or 0, 2 and missing cells together, is an error) or `quantitative`. Omit to detect each phenotype's type from all of its rows. wgr and gwas apply the same rule; pass both the same value."""
    working_dir: str
    """Local directory for staging. Default: `/tmp/empiroar/gwas`."""
    consistent_test_type_across_sample_sets: bool
    """Use one test type for a phenotype across sample sets. Default: off."""
    consistent_test_type_mcc: int
    """Target side of the consistent-test-type pass: a row in another sample set is refit with Firth only when its called min cell count is at least this."""
    consistent_test_type_mac: int
    """Target side of the consistent-test-type pass: a row in another sample set is refit with Firth only when its effective minor allele count, `min(ALT, REF)`, is at least this."""
    consistent_test_type_p_threshold: float | None
    """Trigger side of the consistent-test-type pass: a row triggers when its Firth p-value, or its score p-value when Firth did not run, is below this. Default: `--firth-threshold`."""
    consistent_test_type_trigger_mcc: int
    """Trigger side of the consistent-test-type pass: a binary row triggers only when its called min cell count is at least this. Set apart from `--fet-min-cell-count`, but a row that route sends to Fisher has no score or Firth p-value, so the bound that applies is the larger of the two. Read only with `--consistent-test-type-across-sample-sets`."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    resource_profile: bool
    resource_profile_interval: float
    resource_profile_output_timeseries: str | None
    sample_id_column: str
    min_mac: int | None
    """Minimum minor allele count, inclusive. A variant at this count is kept."""
    max_mac: int | None
    """Maximum minor allele count, inclusive. Same cohort as `--min-mac`. Convert honours this flag for `--from plink` and `--to plink`."""
    min_maf: float | None
    """Minimum minor allele frequency, inclusive, in [0.0, 0.5]. Same cohort as `--min-mac`. Convert honours this flag for `--from plink` and `--to plink`."""
    max_maf: float | None
    """Maximum minor allele frequency, inclusive, in [0.0, 0.5]. Same cohort as `--min-mac`. Convert honours this flag for `--from plink` and `--to plink`."""
    max_missing: float | None
    """Maximum missing-genotype fraction, inclusive, in [0.0, 1.0]. Same cohort as `--min-mac`."""
    min_effective_mac_filter: int | None
    """Row-level minimum effective MAC filter applied to emitted GWAS rows. Omitted on the CLI defaults to [`embed_defaults::GWAS_MIN_EFFECTIVE_MAC_FILTER`]; pass `0` to disable the lower bound."""
    max_effective_mac_filter: int | None
    """Row-level maximum effective MAC filter applied to emitted GWAS rows."""
    min_case_count: int | None
    """Skip a binary phenotype in a sample set when its analyzed case count is below this value. Quantitative phenotypes are not gated. Combining this flag with `--trait-type quantitative` is an error. `0` skips nothing and still marks the gate active. Omitting the flag, or an override of `0`, disables that side."""
    min_case_count_override: dict[str, int] | None
    """Per-sample-set case-count threshold. Repeatable. Format: SAMPLE_SET=VALUE. Overrides `--min-case-count` for that sample set, including a value of 0 which disables the gate for that sample set. Last duplicate wins."""
    min_control_count: int | None
    """Skip a binary phenotype in a sample set when its analyzed control count is below this value. Quantitative phenotypes are not gated. Combining this flag with `--trait-type quantitative` is an error. `0` skips nothing and still marks the gate active. Omitting the flag, or an override of `0`, disables that side. The predicate matches `--min-case-count`."""
    min_control_count_override: dict[str, int] | None
    """Per-sample-set control-count threshold. Repeatable. Format: SAMPLE_SET=VALUE. Overrides `--min-control-count` for that sample set, including a value of 0 which disables the control gate for that sample set. Last duplicate wins."""
    min_mac_override: dict[str, int] | None
    """Override `--min-mac` for one sample set. Repeatable."""
    max_mac_override: dict[str, int] | None
    """Override `--max-mac` for one sample set. Repeatable."""
    min_maf_override: dict[str, float] | None
    """Override `--min-maf` for one sample set. Repeatable."""
    max_maf_override: dict[str, float] | None
    """Override `--max-maf` for one sample set. Repeatable."""
    max_missing_override: dict[str, float] | None
    """Override `--max-missing` for one sample set. Repeatable."""
    variant_list_override: dict[str, str] | None
    """Replace `--variant-list` for one sample set. Repeatable. Format: SAMPLE_SET=FILE_OR_IDS. Accepts a file, inline ids, an `ld-prune` output directory, or one `sample_set_id=` partition of it."""
    meta_output_dir: str | None
    """If set, run streaming IVW meta-analysis across the configured sample sets and write meta Parquet to this directory. The meta output is independent of `--output` and partitioned by `phenotype_id` and `chrom`. Requires the run to have at least 1 sample set."""
    meta_method: str
    """Meta aggregator method id (e.g. `IVW_FE`, `IVW_RE_DL`). Unknown ids are rejected at startup."""
    meta_min_cohorts: int
    """Minimum number of cohorts a variant must contribute to before a meta row is emitted. Minimum 1. Defaults to 2."""
    meta_require_all_cohorts: bool
    """Require every cohort to contribute a usable beta/SE pair before a meta row is emitted."""
    meta_min_cohort_mcc: int
    """Minimum `min_cell_count` for a cohort row to enter the meta pool. Applies to every regression type, including quantitative rows. `0` admits every row. A row below the threshold is absent from the pool, the cohort list, and `meta_mcc`."""
    meta_min_mcc: int
    """Minimum `min_cell_count` for an otherwise poolable cohort row to enter the inline meta pool. Inclusive: a row with `min_cell_count >= N` passes this gate. `0` (the default) admits every non-negative cell count. This is not `--fet-min-cell-count`, which routes a variant before a GWAS row exists."""
    meta_min_mac: int
    """Minimum minor allele count for an otherwise poolable cohort row to enter the inline meta pool. MAC is `min(n_alt_alleles, n_ref_alleles)`. Inclusive: a row with MAC `>= N` passes. `0` disables the gate. The default is `100`. This is not `--min-mac`, which drops a variant before a GWAS row exists."""
    meta_regression_types: str
    """Which GWAS tests may enter the inline meta pool. Comma-separated. The default pools score, SPA, Firth, logistic, and linear rows, and leaves Fisher's exact out. A Fisher's exact beta is a log odds ratio and its standard error is filled in afterwards, so it is not the same kind of estimate as those regressions. Add `FisherExact` to this list to pool those rows. `None` means no regression was run. A computed result is never a blank cell, so the unrecognized count stays zero. Naming `None` admits a computed `None` row only when it also has a finite beta and a finite positive SE. No usable SE is `n_dropped_no_usable_se`. No finite beta is not pooled and increments no drop counter. The default excludes it. A name that is not a regression type stops the run at startup and prints the names it does know."""
    meta_compaction_workers: int
    """Override the parallel compaction worker pool size for the meta sink. Defaults to 2 workers, mirroring the GWAS staging repository contract while keeping per-chromosome compaction cheap relative to the GWAS pool. Operators with very large meta runs can raise this."""
    variant_covariates: list[str]
    """Condition the association tests on one or more fixed variants by injecting each variant's per-sample ALT dosage as an additional covariate column. Repeatable and/or comma-separated variant IDs (`chr:pos:ref:alt`, e.g. `chr1:100:A:T,chr1:10002:C:T`). Variants may span multiple chromosomes. Every variant must exist in `--genetic-data`; a missing variant is a hard error. Unlike `gwas-conditional`, no lead is selected automatically: the tests are conditioned on exactly the variants provided."""
    output_schema: list[str] | None
    """Columns to write, comma-separated. Omit to write every column. Partition keys (`sample_set_id`, `phenotype_id`, `chrom`) are always implied by the path. `genetic_entity_id`, `position`, `regression_type`, `effect_allele`, `other_allele`, `p_value`, `error_kind`, `beta`, and `standard_error` are required unless `--output-schema-allow-partial` is also set."""
    output_schema_allow_partial: bool
    """Allow `--output-schema` to omit the columns a later reader needs to interpret a p-value. Identity columns stay required. A file written this way can carry a p-value with no test, allele, or effect."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[GwasConfig, GwasResults]: ...
    def run(self) -> RunHandle[GwasConfig, GwasResults]: ...
    def __init__(
        self,
        genetic_data: str | RoarDataset,
        phenotype_data: str,
        output: str,
        *,
        covariate_data: str | None = None,
        phenotype_list: str | None = None,
        phenotypes: list[str] | None = None,
        block_size: int = 20000,
        prefetch_depth: int = 0,
        prefetch_read_concurrency: int = 0,
        phenotype_batch_size: int | None = None,
        memory_budget: float | str | None = None,
        loco_root: str | WgrResults | None = None,
        loco_root_override: dict[str, str] | None = None,
        allow_missing_loco_offsets: bool = False,
        binary_correction: Literal["firth", "spa", "none"] = "firth",
        firth_threshold: float = 0.05,
        spa_pthresh: float = 0.05,
        fet_max_mac: int = 100,
        fet_max_emcc: float = 3.0,
        common_carrier_threshold: int = 1000,
        firth_sparse_mac_threshold: int = 50,
        min_qt_samples: int = 3,
        fet_min_cell_count: int = 0,
        always_fisher_exact: bool = False,
        covariate_preflight_auto_remediate: bool = False,
        allow_missing_covariates: bool = False,
        sample_set_config: str | None = None,
        sample_set: dict[str, str] | None = None,
        covariates: list[str] | None = None,
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        variant_list: str | None = None,
        target_chromosomes: list[str] | None = None,
        trait_type: Literal["binary", "quantitative"] | None = None,
        working_dir: str = "/tmp/empiroar/gwas",
        consistent_test_type_across_sample_sets: bool = False,
        consistent_test_type_mcc: int = 5,
        consistent_test_type_mac: int = 100,
        consistent_test_type_p_threshold: float | None = None,
        consistent_test_type_trigger_mcc: int = 25,
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        resource_profile: bool = False,
        resource_profile_interval: float = 10.0,
        resource_profile_output_timeseries: str | None = None,
        sample_id_column: str = "person_id",
        min_mac: int | None = None,
        max_mac: int | None = None,
        min_maf: float | None = None,
        max_maf: float | None = None,
        max_missing: float | None = None,
        min_effective_mac_filter: int | None = None,
        max_effective_mac_filter: int | None = None,
        min_case_count: int | None = None,
        min_case_count_override: dict[str, int] | None = None,
        min_control_count: int | None = None,
        min_control_count_override: dict[str, int] | None = None,
        min_mac_override: dict[str, int] | None = None,
        max_mac_override: dict[str, int] | None = None,
        min_maf_override: dict[str, float] | None = None,
        max_maf_override: dict[str, float] | None = None,
        max_missing_override: dict[str, float] | None = None,
        variant_list_override: dict[str, str] | None = None,
        meta_output_dir: str | None = None,
        meta_method: str = "IVW_FE",
        meta_min_cohorts: int = 2,
        meta_require_all_cohorts: bool = False,
        meta_min_cohort_mcc: int = 5,
        meta_min_mcc: int = 0,
        meta_min_mac: int = 100,
        meta_regression_types: str = "LogisticRegression,FirthRegression,ScoreTest,SPA,LinearRegression",
        meta_compaction_workers: int = 2,
        variant_covariates: list[str] = [],
        output_schema: list[str] | None = None,
        output_schema_allow_partial: bool = False,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class GwasConditionalConfig:
    base: GwasConfig
    regions: list[str] | None
    anchor_variants: list[str] | None
    flank_bp: int
    p_stop_threshold: float
    max_rounds: int
    emit_per_round: bool
    emit_per_round_parquet: bool
    label_ld: bool
    region_label: str | None
    variants_of_interest: list[str] | None
    threads: int | None

    def __init__(
        self,
        base: GwasConfig,
        *,
        regions: list[str] | None = None,
        anchor_variants: list[str] | None = None,
        flank_bp: int = 250000,
        p_stop_threshold: float = 5e-8,
        max_rounds: int = 10,
        emit_per_round: bool = False,
        emit_per_round_parquet: bool = False,
        label_ld: bool = False,
        region_label: str | None = None,
        variants_of_interest: list[str] | None = None,
        threads: int | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class GwasConditionalLociConfig:
    base: GwasConfig
    gwas_output: str
    locus_strategy: Literal["fixed-merge", "adaptive"]
    buffer_bp: int
    extend_gap_bp: int
    max_locus_span_bp: int
    locus_p_threshold: float
    p_stop_threshold: float
    max_rounds: int
    label_ld: bool
    region_label: str | None
    threads: int | None

    def __init__(
        self,
        base: GwasConfig,
        gwas_output: str,
        *,
        locus_strategy: Literal["fixed-merge", "adaptive"] = "fixed-merge",
        buffer_bp: int = 500000,
        extend_gap_bp: int = 500000,
        max_locus_span_bp: int = 10000000,
        locus_p_threshold: float = 5e-8,
        p_stop_threshold: float = 5e-8,
        max_rounds: int = 10,
        label_ld: bool = False,
        region_label: str | None = None,
        threads: int | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class MetaConfig:
    gwas_output: str
    """GWAS output root: contains `sample_set_id=*/chrom=*/phenotype_id=*/*.parquet` produced by a prior `empiroar gwas` invocation. Local path or `gs://`."""
    output: str
    """Meta output root (mirrors `--output` on `gwas`). Partitioned by `(phenotype_id, chrom)` to match the inline path."""
    cohorts: list[str] | None
    """Cohorts to pool, in `direction` slot order. When omitted, slots are the discovered `sample_set_id` partitions in alphabetical order. A listed id with no partition keeps its slot, is logged, and is recorded in the sidecar `warnings`. The run fails when the list is empty, repeats an id, every listed id is absent, or no listed id has a replay parquet, and under `--require-all-cohorts` when any listed id has no partition for the selection. Comma-separated. Replay does not read GWAS sidecars for this order."""
    meta_method: str
    """Aggregator method id (e.g. `IVW_FE`, `IVW_RE_DL`). Looked up in the meta method descriptor table; unknown ids are a startup error."""
    min_cohorts: int
    """Minimum contributing cohorts before a meta row is emitted. Minimum 1. Default: 2."""
    require_all_cohorts: bool
    """Require every configured cohort to contribute before a row is emitted. A `--cohorts` id with no GWAS partition fails the run: that id cannot contribute. Default: off."""
    min_cohort_mcc: int
    """Minimum `min_cell_count` for a cohort row to enter the pool. Applies to every regression type, including quantitative rows. `0` admits every row."""
    min_mcc: int
    """Minimum `min_cell_count` for an otherwise poolable cohort row to enter the pool. Inclusive: a row with `min_cell_count >= N` passes this gate. `0` (the default) admits every non-negative cell count. This is not `--min-cohort-mcc`, which excludes a row before it is classified as poolable."""
    min_mac: int
    """Minimum minor allele count for an otherwise poolable cohort row to enter the pool. MAC is `min(n_alt_alleles, n_ref_alleles)`. Inclusive: a row with MAC `>= N` passes. `0` disables the gate. The default is `100`."""
    regression_types: str
    """Which GWAS tests may enter the pool. Comma-separated. The default pools score, SPA, Firth, logistic, and linear rows, and leaves Fisher's exact out. A Fisher's exact beta is a log odds ratio and its standard error is filled in afterwards, so it is not the same kind of estimate as those regressions. Add `FisherExact` to this list to pool those rows. `None` is a known label for a blank or unknown replay cell. The default excludes it. Naming `None` pools that row when it has a finite beta and a finite positive SE. A row that clears the earlier gates but has no usable SE is counted in `n_dropped_no_usable_se` and is not pooled. A row that clears those gates but has no finite beta is not pooled and increments no drop counter. A name that is not a regression type stops the run at startup and prints the names it does know."""
    allow_missing_headline_columns: bool
    """Pool a GWAS file that wrote neither `p_value` nor `error_kind`. Without this flag, replay refuses that file: a salvage beta would enter the pool as a finished headline. A file that kept either column is read as usual."""
    compaction_workers: int
    """Parallel per-chromosome compaction workers. Omit for `min(8, threads)` (`ReplaySchedule::from_threads`); an explicit value wins, including `2`."""
    target_chromosomes: list[str] | None
    """Comma-separated chromosomes to replay. Omit to replay every chromosome."""
    phenotypes: list[str] | None
    """Comma-separated phenotype ids. Omit to replay every phenotype."""
    phenotype_list: str | None
    """Phenotype ids to replay, one per line. A non-empty `--phenotypes` wins."""
    working_dir: str
    """Local directory for pre-compaction parquet. Default: `/tmp/empiroar/meta`."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """How an existing output partition is handled. Default: `error-if-exists`."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    resource_profile: bool
    """Sample resident-memory / CPU during the run and record the summary in run metadata. Default: off."""
    resource_profile_interval: float
    """Resource profiling sample interval (seconds). Default: 10."""
    resource_profile_output_timeseries: str | None
    """Path for the resource-profile time series (parquet)."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[MetaConfig, MetaResults]: ...
    def run(self) -> RunHandle[MetaConfig, MetaResults]: ...
    def __init__(
        self,
        gwas_output: str | GwasResults,
        output: str,
        *,
        cohorts: list[str] | None = None,
        meta_method: str = "IVW_FE",
        min_cohorts: int = 2,
        require_all_cohorts: bool = False,
        min_cohort_mcc: int = 5,
        min_mcc: int = 0,
        min_mac: int = 100,
        regression_types: str = "LogisticRegression,FirthRegression,ScoreTest,SPA,LinearRegression",
        allow_missing_headline_columns: bool = False,
        compaction_workers: int = 2,
        target_chromosomes: list[str] | None = None,
        phenotypes: list[str] | None = None,
        phenotype_list: str | None = None,
        working_dir: str = "/tmp/empiroar/meta",
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        resource_profile: bool = False,
        resource_profile_interval: float = 10.0,
        resource_profile_output_timeseries: str | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class WgrConfig:
    genetic_data: str
    """Roar genotype dataset used to fit LOCO offsets (local path or `gs://`)."""
    phenotype_data: str
    """Wide phenotype table: a parquet file or directory, or a local .csv, .tsv, .txt, or extensionless delimited file."""
    covariate_data: str
    """Covariate table: a parquet file or directory, or a local .csv, .tsv, .txt, or extensionless delimited file."""
    output: str
    """Directory for the LOCO offset partitions and the metadata sidecar."""
    target_chromosomes: list[str] | None
    """Comma-separated chromosomes whose offsets to emit. Omit to emit all. Level 0 still fits the whole genome. Tokens are canonicalized (`1`, `chr1`, `X`, and `23` are all accepted; `XY` and `25` are treated as `chrX`). A chromosome that is not in the dataset is an error before any fit."""
    variants: str | None
    """Variant ids to restrict Level 0 to: a file (one id per line), inline comma-separated ids, an `ld-prune` output directory, or one `sample_set_id=` partition of that directory. A cohort's own variant list (`--variant-list-override`, JSONL `variant_qc.variant_list`) replaces this list for that cohort; the two are not intersected. Cannot be combined with `--variant-list`."""
    phenotype_list: str | None
    """Phenotype ids to fit, one per line. Required unless `--phenotypes` is set."""
    phenotypes: list[str] | None
    """Comma-separated phenotype ids. Required unless `--phenotype-list` is set."""
    block_size: int
    """Variants per level-0 block, at least 1."""
    prefetch_depth: int
    """Level 0 block-decode schedule. `0` (default) is auto: the parallel block schedule (`par_iter`). `1` is that same schedule explicitly. `>= 2` opts into a bounded decode-ahead producer feeding parallel compute, using that channel depth."""
    phenotype_batch_size: int | None
    """Phenotypes fit together in one Level 0 pass. Omit to fit every selected phenotype in one pass."""
    low_mem: bool
    """One genotype pass over every requested phenotype. Level 0 for each trait is appended to a spill file and freed before the next block. One dense genotype block is live. The block loop is sequential. Shared-corrected computes the block gram on the run's threads, then fits traits on those same threads inside that block. Independent fits traits one at a time. Fold grams accumulate through a reused tile. Does not force a phenotype batch width. Cannot be combined with `--phenotype-batch-size` or `--enable-level0-caching`."""
    enable_level0_caching: bool
    """Reuse a Level 0 cache across runs. Default: off."""
    level0_cache_dir: str | None
    """Directory for the Level 0 cache. Required for `--enable-level0-caching` to reuse anything."""
    force_recompute_level0: bool
    """Recompute Level 0 even when a cache hit exists. Default: off."""
    trait_type: Literal["binary", "quantitative"] | None
    """`binary` (values 0, 1, 2; any other value, or 0, 2 and missing cells together, is an error) or `quantitative`. Omit to detect each phenotype's type from all of its rows. wgr and gwas apply the same rule; pass both the same value."""
    covariates: list[str] | None
    """Comma-separated covariate columns. Omit to use every column except the sample-id column and id aliases (`eid`, `person_id`, `FID`, `IID`, `master_index`, `master_idx`, `sample_id`, `id`, `index`). A non-numeric column is an error; name the numeric columns here to leave it out. A name absent from the file, or a sample-id alias, is an error."""
    allow_missing_covariates: bool
    """Allow samples with a missing covariate row or a non-finite used covariate value to be dropped from the analysis cohort. Default: error if any sample in the sample set is incomplete on the used covariates."""
    sample_set_id: str
    """Name of the implicit cohort when no sample sets are configured. Default: `all_samples`."""
    sample_set_config: str | None
    """JSONL sample-set config. Applies to every WGR cohort unless overridden."""
    sample_set: dict[str, str] | None
    """Repeatable `SAMPLE_SET=PATH` cohort file (FAM, column 2, or one id per line). Applies to every WGR cohort unless overridden."""
    min_mac: int | None
    """Minimum minor allele count, inclusive. A variant at this count is kept."""
    max_mac: int | None
    """Maximum minor allele count, inclusive. Same cohort as `--min-mac`. Convert honours this flag for `--from plink` and `--to plink`."""
    min_maf: float | None
    """Minimum minor allele frequency, inclusive, in [0.0, 0.5]. Same cohort as `--min-mac`. Convert honours this flag for `--from plink` and `--to plink`."""
    max_maf: float | None
    """Maximum minor allele frequency, inclusive, in [0.0, 0.5]. Same cohort as `--min-mac`. Convert honours this flag for `--from plink` and `--to plink`."""
    max_missing: float | None
    """Maximum missing-genotype fraction, inclusive, in [0.0, 1.0]. Same cohort as `--min-mac`."""
    min_qt_samples: int
    """Minimum complete samples for a quantitative phenotype. Default 3, matching intercept-only PLINK linear regression. Residual degrees of freedom can still require more. `0` is rejected. Binary phenotypes ignore this flag. A quantitative phenotype below the floor is skipped before Level 0 and recorded as `quantitative_sample_floor`."""
    min_case_count: int | None
    """Skip a binary phenotype in a sample set when its analyzed case count is below this value. Quantitative phenotypes are not gated. Combining this flag with `--trait-type quantitative` is an error. `0` skips nothing and still marks the gate active. Omitting the flag, or an override of `0`, disables that side."""
    min_case_count_override: dict[str, int] | None
    """Per-sample-set case-count threshold. Repeatable. Format: SAMPLE_SET=VALUE. Overrides `--min-case-count` for that sample set, including a value of 0 which disables the gate for that sample set. Last duplicate wins."""
    min_control_count: int | None
    """Skip a binary phenotype in a sample set when its analyzed control count is below this value. Quantitative phenotypes are not gated. Combining this flag with `--trait-type quantitative` is an error. `0` skips nothing and still marks the gate active. Omitting the flag, or an override of `0`, disables that side. The predicate matches `--min-case-count`."""
    min_control_count_override: dict[str, int] | None
    """Per-sample-set control-count threshold. Repeatable. Format: SAMPLE_SET=VALUE. Overrides `--min-control-count` for that sample set, including a value of 0 which disables the control gate for that sample set. Last duplicate wins."""
    variant_list: str | None
    """Variant selector used as the default across WGR cohorts. Accepts a file path, inline comma-separated ids, an `ld-prune` output directory, or one `sample_set_id=` partition of that directory. Cannot be combined with `--variants`."""
    min_mac_override: dict[str, int] | None
    """Override `--min-mac` for one sample set. Repeatable."""
    max_mac_override: dict[str, int] | None
    """Override `--max-mac` for one sample set. Repeatable."""
    min_maf_override: dict[str, float] | None
    """Override `--min-maf` for one sample set. Repeatable."""
    max_maf_override: dict[str, float] | None
    """Override `--max-maf` for one sample set. Repeatable."""
    max_missing_override: dict[str, float] | None
    """Override `--max-missing` for one sample set. Repeatable."""
    variant_list_override: dict[str, str] | None
    """Replace `--variant-list` for one sample set. Repeatable. Format: SAMPLE_SET=FILE_OR_IDS. Accepts a file, inline ids, an `ld-prune` output directory, or one `sample_set_id=` partition of it."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """How an existing output partition is handled. Default: `error-if-exists`."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    gram_strategy: Literal["independent", "shared-corrected"] | None
    """Multi-phenotype gram strategy. Default: `independent`."""
    emit_fold_assignments: bool
    load_fold_assignments: str | None
    resource_profile: bool
    resource_profile_interval: float
    resource_profile_output_timeseries: str | None
    sample_id_column: str
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[WgrConfig, WgrResults]: ...
    def run(self) -> RunHandle[WgrConfig, WgrResults]: ...
    def __init__(
        self,
        genetic_data: str | RoarDataset,
        phenotype_data: str,
        covariate_data: str,
        output: str,
        *,
        target_chromosomes: list[str] | None = None,
        variants: str | None = None,
        phenotype_list: str | None = None,
        phenotypes: list[str] | None = None,
        block_size: int = 1000,
        prefetch_depth: int = 0,
        phenotype_batch_size: int | None = None,
        low_mem: bool = False,
        enable_level0_caching: bool = False,
        level0_cache_dir: str | None = None,
        force_recompute_level0: bool = False,
        trait_type: Literal["binary", "quantitative"] | None = None,
        covariates: list[str] | None = None,
        allow_missing_covariates: bool = False,
        sample_set_id: str = "all_samples",
        sample_set_config: str | None = None,
        sample_set: dict[str, str] | None = None,
        min_mac: int | None = None,
        max_mac: int | None = None,
        min_maf: float | None = None,
        max_maf: float | None = None,
        max_missing: float | None = None,
        min_qt_samples: int = 3,
        min_case_count: int | None = None,
        min_case_count_override: dict[str, int] | None = None,
        min_control_count: int | None = None,
        min_control_count_override: dict[str, int] | None = None,
        variant_list: str | None = None,
        min_mac_override: dict[str, int] | None = None,
        max_mac_override: dict[str, int] | None = None,
        min_maf_override: dict[str, float] | None = None,
        max_maf_override: dict[str, float] | None = None,
        max_missing_override: dict[str, float] | None = None,
        variant_list_override: dict[str, str] | None = None,
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        gram_strategy: Literal["independent", "shared-corrected"] | None = None,
        emit_fold_assignments: bool = False,
        load_fold_assignments: str | None = None,
        resource_profile: bool = False,
        resource_profile_interval: float = 10.0,
        resource_profile_output_timeseries: str | None = None,
        sample_id_column: str = "person_id",
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class PcaConfig:
    genetic_data: str
    """Roar genotype dataset to decompose (local path or `gs://`)."""
    output: str
    """Directory for the PCA tables and the metadata sidecar."""
    k: int
    """Number of principal components to retain"""
    sample_set_id: str
    """Hive partition label written into every output. Default: `all_samples`."""
    sample_list: str | None
    """File of sample ids to restrict the analysis to: FAM (column 2, the individual id) or one id per line."""
    target_chromosomes: list[str] | None
    """Comma-separated chromosomes to include. Omit to use every chromosome."""
    variants: str | None
    """Variant ids to restrict the analysis to: a file (one id per line), an `ld-prune` output root, or one `sample_set_id=` partition of it."""
    block_size: int
    """Variants per streaming block."""
    solver: Literal["exact", "randomized"]
    """Decomposition kernel: exact | randomized"""
    oversampling: int
    """Extra randomized-solver dimensions beyond `--k`."""
    power_iterations: int | None
    """Randomized-solver subspace power iterations. When unset the default is engine-aware: the dense Gram engine uses a generous count (iterations are nearly free once the Gram is built), while the Gram-free streaming engine uses a low count because each iteration re-streams every variant block."""
    missingness: Literal["mean-impute", "per-pair"]
    """Missingness denominator: mean-impute | per-pair"""
    score_scaling: Literal["scaled", "raw"]
    """Score scaling: scaled | raw"""
    loadings: bool
    """Emit per-variant loadings (second streaming pass)"""
    gram_free: bool
    """Gram-free streaming randomized engine (O(n·L) memory; biobank-scale). Implies the randomized solver + mean-impute. Without it, streaming is auto-selected when the n×n Gram would exceed --max-gram-gb."""
    max_gram_gb: float
    """Auto-stream when the n×n Gram would exceed this many GB."""
    seed: int
    """Seed for the randomized solver. Default: 0."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """How an existing output partition is handled. Default: `error-if-exists`."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[PcaConfig, None]: ...
    def run(self) -> RunHandle[PcaConfig, None]: ...
    def __init__(
        self,
        genetic_data: str | RoarDataset,
        output: str,
        *,
        k: int = 10,
        sample_set_id: str = "all_samples",
        sample_list: str | None = None,
        target_chromosomes: list[str] | None = None,
        variants: str | None = None,
        block_size: int = 10000,
        solver: Literal["exact", "randomized"] = "exact",
        oversampling: int = 20,
        power_iterations: int | None = None,
        missingness: Literal["mean-impute", "per-pair"] = "mean-impute",
        score_scaling: Literal["scaled", "raw"] = "scaled",
        loadings: bool = False,
        gram_free: bool = False,
        max_gram_gb: float = 8.0,
        seed: int = 0,
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class ProjectionConfig:
    genetic_data: str
    """Query Roar dataset to project onto the reference PCs."""
    loadings: str
    """Reference PCA `loadings` output (root or a single partition directory)."""
    output: str
    """Directory for the projected scores and the metadata sidecar."""
    sample_set_id: str
    """Hive partition label written into every output. Default: `all_samples`."""
    sample_list: str | None
    """File of query sample ids to restrict the projection to: FAM (column 2, the individual id) or one id per line."""
    block_size: int
    """Variants per streaming block."""
    reference_genetic_data: str | None
    """Reference Roar dataset; used only to recompute allele frequency when the loadings parquet predates the `af` column."""
    reference_sample_list: str | None
    """File of the sample ids the reference PCA ran on: FAM (column 2, the individual id) or one id per line. Used only by the `af` recompute fallback so it reproduces the reference's sample-set-dependent allele frequency."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """How an existing output partition is handled. Default: `error-if-exists`."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[ProjectionConfig, None]: ...
    def run(self) -> RunHandle[ProjectionConfig, None]: ...
    def __init__(
        self,
        genetic_data: str | RoarDataset,
        loadings: str,
        output: str,
        *,
        sample_set_id: str = "all_samples",
        sample_list: str | None = None,
        block_size: int = 10000,
        reference_genetic_data: str | RoarDataset | None = None,
        reference_sample_list: str | None = None,
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class GrmConfig:
    genetic_data: str
    """Input Roar (parquet) genotype dataset."""
    output: str
    """Output root for the GRM files."""
    sample_set_id: str
    """Partition / file label written into every output."""
    sample_list: str | None
    """File of sample ids to restrict the GRM to: FAM (column 2, the individual id) or one id per line."""
    target_chromosomes: list[str] | None
    """Chromosome allowlist, e.g. `chr21,chr22`."""
    variants: str | None
    """Variant ids to restrict the GRM to: a file (one id per line), an `ld-prune` output root, or one `sample_set_id=` partition of it."""
    block_size: int
    """Variants per streaming block."""
    compute_mode: Literal["screen-refine", "dense"]
    """Compute strategy: `screen-refine` (scalable sparse; default) | `dense` (full n×n matrix)."""
    relatedness_cutoff: float
    """Relatedness cutoff: keep off-diagonal entries `>= c`. Required for `screen-refine`; in `dense` mode, omit (`--no-cutoff`) to emit the full dense matrix."""
    no_cutoff: bool
    """Emit the full dense matrix with no thresholding (dense mode only). Overrides `--relatedness-cutoff`."""
    min_maf: float
    """Minor-allele-frequency floor for markers used in the GRM."""
    max_missing: float
    """Maximum per-marker missing rate."""
    screen_markers: int
    """Number of random markers used by the screening pass (screen-refine mode)."""
    screen_seed: int
    """Seed for the screen's random marker selection."""
    band_size: int
    """Sample-axis tile size for the banded GEMM screen kernel."""
    grm_band_rows: int
    """Dense mode: sample-axis band height. Each band materializes a `band × n` accumulator (`8·band·n` bytes) instead of the full `n×n`, bounding peak memory. Markers are re-streamed once per band."""
    grm_part: str | None
    """Scatter/gather: compute only part `P` of `K` (format `P/K`, 1-based), writing partitioned parquet under `grm_part=<P>/`; run `K` independent jobs and readers union the parts. In `dense` mode a part owns a contiguous, balanced subset of sample rows; in `screen-refine` (sparse) mode a part owns a disjoint slice of the lower-triangle sample-band-pair grid (bounding screen memory to the bands it touches). Parquet-only and a relatedness cutoff are required for `K>1`. Omit to compute the whole matrix in one part."""
    diagonal_one: bool
    """Force the diagonal to exactly `1.0` (SAIGE's `isDiagofKinSetAsOne`)."""
    output_formats: str
    """Output formats (comma-separated): `parquet`, `saige-mtx`, `gcta-sp`, `gcta-bin` (dense only). Default: `parquet`."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """How existing output is handled. Default: `error-if-exists`, which refuses any existing planned output before compute. Whole-result parquet supports all three modes. Whole-result `saige-mtx`, `gcta-sp` and `gcta-bin` files, alone or mixed with parquet, support `error-if-exists` and `overwrite` only. `--grm-part` parts, parquet or GCTA, support all three; `append-skip-existing` keeps a part only when it finished (a parquet part's `_part_complete.json`, or every GCTA file present with consistent sizes) and refuses a partial one."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[GrmConfig, None]: ...
    def run(self) -> RunHandle[GrmConfig, None]: ...
    def __init__(
        self,
        genetic_data: str | RoarDataset,
        output: str,
        *,
        sample_set_id: str = "all_samples",
        sample_list: str | None = None,
        target_chromosomes: list[str] | None = None,
        variants: str | None = None,
        block_size: int = 10000,
        compute_mode: Literal["screen-refine", "dense"] = "screen-refine",
        relatedness_cutoff: float = 0.05,
        no_cutoff: bool = False,
        min_maf: float = 0.01,
        max_missing: float = 0.15,
        screen_markers: int = 2000,
        screen_seed: int = 1,
        band_size: int = 2048,
        grm_band_rows: int = 8192,
        grm_part: str | None = None,
        diagonal_one: bool = False,
        output_formats: str = "parquet",
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class KingConfig:
    genetic_data: str
    """Input Roar (parquet) genotype dataset."""
    output: str
    """Output root for the KING parquet tables."""
    sample_set_id: str
    """Partition / file label written into every output."""
    sample_list: str | None
    """File of sample ids to restrict the analysis to: FAM (column 2, the individual id) or one id per line."""
    target_chromosomes: list[str] | None
    """Chromosome allowlist, e.g. `chr21,chr22`."""
    variants: str | None
    """File of variant ids (one per line)."""
    block_size: int
    """Variants per streaming block."""
    make_king_table: bool
    """Write the pairwise table under `king/` (default on)."""
    make_king: bool
    """Write the lower-triangle matrix under `king_matrix/`."""
    king_cutoff: float | None
    """Write greedy relatedness prune under `king_cutoff/`."""
    king_table_filter: float | None
    """Keep table rows with kinship >= this value."""
    king_memory_mib: int | None
    """Cap on resident genotypes plus one pair stripe, in MiB. Omit to use a quarter of detected RAM, at least 2048 MiB. A finite `--king-table-filter` or a cutoff-only run refuses to start when the dense matrix plus one pair-row exceeds this budget."""
    counts: bool
    """Emit raw genotype-class counts instead of proportions."""
    rel_check: bool
    """Restrict the table to same-FID pairs."""
    concordance_check: bool
    """Restrict the table to same FID and IID."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """How an existing output partition is handled. Default: `error-if-exists`."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[KingConfig, None]: ...
    def run(self) -> RunHandle[KingConfig, None]: ...
    def __init__(
        self,
        genetic_data: str | RoarDataset,
        output: str,
        *,
        sample_set_id: str = "all_samples",
        sample_list: str | None = None,
        target_chromosomes: list[str] | None = None,
        variants: str | None = None,
        block_size: int = 10000,
        make_king_table: bool = True,
        make_king: bool = False,
        king_cutoff: float | None = None,
        king_table_filter: float | None = None,
        king_memory_mib: int | None = None,
        counts: bool = False,
        rel_check: bool = False,
        concordance_check: bool = False,
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class GenotypeColumnCompression:
    ZSTD: GenotypeColumnCompression
    UNCOMPRESSED: GenotypeColumnCompression
    SNAPPY: GenotypeColumnCompression

    @classmethod
    def from_str(cls, value: str) -> GenotypeColumnCompression: ...

    # Pickle hook. The enum has no constructor, so it rebuilds through
    # `getattr(GenotypeColumnCompression, "<VARIANT>")` rather than the
    # `__getnewargs_ex__` route the config classes use.
    def __reduce__(
        self,
    ) -> tuple[
        Callable[[type[GenotypeColumnCompression], str], GenotypeColumnCompression],
        tuple[type[GenotypeColumnCompression], str],
    ]: ...

class ConvertConfig:
    to: Literal["roar", "plink", "vcf", "bgen", "pgen", "tsv"]
    """Output format. Defaults to roar (ingest). Use plink to write the dataset at --input to a PLINK1 bed/bim/fam triplet, vcf to write it to VCF/BCF -- the container follows the --output extension (`.vcf`, `.vcf.gz`, `.bcf`) -- bgen to write a layout-2 BGEN, pgen to write a PLINK 2 fileset (--output names the *prefix*: `X` produces `X.pgen`, `X.pvar` and `X.psam`), or tsv to write a local long-format genomic_entity_id/sample_id/gt inspection table (fewer than 20 variants; pair with --variant-list)."""
    input: str | None
    """Existing Roar dataset for `--from roar` and for every `--to` export."""
    concat_samples: list[str]
    """Additional cohorts to concatenate on the sample axis."""
    concat_outer: bool
    """Full outer join of variant sites during `--concat-samples`."""
    bed_glob: str | None
    """Glob of PLINK `.bed` files (companions share each stem)."""
    bed: str | None
    """PLINK `.bed` for a single triplet. Pair with `--bim` and `--fam`."""
    bim: str | None
    """PLINK `.bim` paired with `--bed`."""
    fam: str | None
    """PLINK `.fam` paired with `--bed`."""
    output: str
    """Roar output directory, or the export path / fileset prefix for `--to`."""
    chromosomes: list[str] | None
    """Comma-separated chromosome subset this process should convert (e.g. `chr1,chr2`). When set, only these chromosomes are processed, letting N concurrent converts split a disjoint chromosome set across the same output prefix (#128). Every listed chromosome must be in the input; `21` and `chr21` name the same chromosome. Omit to convert all chromosomes in the input."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """How an existing output partition is handled. Default: `error-if-exists`."""
    rows_per_batch: int
    """Variant rows per parquet batch. Default: 1000."""
    batches_per_file: int
    """Batches written to each parquet file. Default: 10."""
    genotype_compression: (
        GenotypeColumnCompression | Literal["zstd", "uncompressed", "snappy"]
    )
    """Compression for the genotype column: `zstd` (default), `uncompressed`, or `snappy`."""
    backup_metadata: bool
    """Copy an existing output `metadata.json` aside before this run mutates the root. Default: off."""
    variant_list: str | None
    """File of variant ids to keep, one per line. Honoured by `--from plink` and every `--to` export; filter a roar dataset with `variant-filter`."""
    min_mac: int | None
    """Minimum minor allele count, inclusive. A variant at this count is kept."""
    max_mac: int | None
    """Maximum minor allele count, inclusive. Same cohort as `--min-mac`. Convert honours this flag for `--from plink` and `--to plink`."""
    min_maf: float | None
    """Minimum minor allele frequency, inclusive, in [0.0, 0.5]. Same cohort as `--min-mac`. Convert honours this flag for `--from plink` and `--to plink`."""
    max_maf: float | None
    """Maximum minor allele frequency, inclusive, in [0.0, 0.5]. Same cohort as `--min-mac`. Convert honours this flag for `--from plink` and `--to plink`."""
    max_missing: float | None
    """Maximum missing-genotype fraction, inclusive, in [0.0, 1.0]. Same cohort as `--min-mac`."""
    min_hwe: float | None
    """Drop variants whose HWE p-value is below this threshold. Honoured by `--from plink` and `--to plink`."""
    filter_samples: str | None
    """File of sample ids to keep: FAM (column 2, the individual id) or one id per line. Honoured by `--from plink` and every `--to` export."""
    exclude_samples: str | None
    """Sample ids to drop, applied after --filter-samples: FAM (column 2, the individual id) or one id per line. Honoured by `--to vcf`, `--to bgen`, `--to pgen` and `--to tsv`, which write one record per variant over a cohort they can renumber."""
    working_dir: str
    """Local scratch directory. Default: `/tmp/empiroar/convert`."""
    resource_profile: bool
    """Sample resident-memory / CPU during the run and record the summary in run metadata. Default: off."""
    resource_profile_interval: float
    """Resource profiling sample interval (seconds). Default: 10."""
    resource_profile_output_timeseries: str | None
    """Path for the resource-profile time series (parquet)."""
    optimize_layout: bool
    """Reorder samples in the output to optimize downstream queries (default). Primary key: sample-set membership (one contiguous block per --sample-set, in declaration order). Secondary key: covariate-similarity within each block (see --ordering-strategy and --similarity-covariates). Requires --sample-set-config / --sample-set and/or --covariate-data; with no optimization inputs the output preserves source order and a one-line warning is emitted. Set `--optimize-layout=false` to silence the warning when the no-op behavior is intentional."""
    sample_set_config: str | None
    """JSONL with one `MultiAncestrySampleSetConfig` per line declaring the primary sample-set blocks used by --optimize-layout. Same format and semantics as the GWAS flag of the same name."""
    sample_set: dict[str, str] | None
    """Repeatable sample-set override `NAME=PATH` (FAM, column 2, or one id per line). The order of `--sample-set` flags on the command line defines the primary block order in the output. Same format as the GWAS flag of the same name."""
    covariate_data: str | None
    """Covariate table used for the secondary (within-group) ordering: a parquet file or directory, or a local .csv, .tsv, .txt, or extensionless delimited file. Optional; without it the optimizer falls back to identity order within each sample-set block."""
    similarity_covariates: list[str]
    """Comma-separated covariate column names used by the ordering strategy (default `PC1,PC2,PC3,PC4`). Only consulted when --covariate-data is supplied."""
    sample_id_column: str
    """Name of the sample-ID column in --covariate-data. Defaults to `person_id` for parity with the GWAS subcommand. Only consulted when --covariate-data is supplied."""
    ordering_strategy: str
    """Within-group ordering strategy. Default `hilbert` (Hilbert curve over --similarity-covariates). `single:NAME` sorts ascending by the named covariate. Future strategies plug in here."""
    reference: str | None
    """Indexed FASTA for reference-aware PLINK allele alignment (requires `.fai`)."""
    reference_unaligned_variants: str
    """How to handle variants that cannot be oriented against `--reference` (`Mismatch` when the reference matches neither allele or a declaration conflicts; `Ambiguous` when both A1/A2 orders match the reference span, e.g. a homopolymer, or no reference is available under `--bim-ref-allele unknown`). Palindromic SNVs are oriented by the reference base, not treated as unaligned. Default: keep."""
    bim_ref_allele: str
    """Which BIM column is the reference allele. PLINK BIM does not record REF/ALT, so column order alone cannot orient variants. `a1`/`a2` assert the given column is REF (a supplied `--reference` FASTA validates it); `unknown` (default) resolves orientation by matching each allele against the FASTA reference span, which — unlike allele length — distinguishes a deletion (`CT->C`) from an insertion (`C->CT`) at the same site."""
    ref_from_id: bool
    """Parse REF/ALT from the `chrom:pos:ref:alt` variant id and orient by it, validating against the BIM alleles and (when supplied) the `--reference` FASTA. Takes precedence over `--bim-ref-allele`. Use when source ids are already reference-normalized (e.g. biobank exports)."""
    embed_variant_qc: bool
    """Rejected: inline variant QC embedding is not implemented. Default: off."""
    embed_variant_qc_hwe: bool
    """Rejected: inline HWE embedding is not implemented. Default: off."""
    hard_calls: str | None
    """How genotype probabilities or dosages become hard calls; empiroar stores hard calls only. `file` keeps the hard calls stored in the input. `probability` calls the most probable genotype if its probability is at least `--hard-call-min-probability`, otherwise missing. `dosage` calls the whole genotype nearest the expected ALT dosage if it is within `--hard-call-max-dosage-distance` of it, otherwise missing. Required for `--from bgen` (`probability` or `dosage`), for `--from vcf` when a header declares `FORMAT/DS` or `FORMAT/GP`, and for `--from pgen` when any record of a storage mode 0x10/0x11 fileset carries a dosage track (`file` only, which reads the hard-call track and skips the dosages; the fixed-width dosage modes 0x03/0x04 stay refused). No default."""
    hard_call_min_probability: float | None
    """The probability the most probable genotype must reach under `--hard-calls probability`; below it the sample is missing. Between 0 and 1. Default: 0.9."""
    hard_call_max_dosage_distance: float | None
    """The farthest the expected ALT dosage `d` (0 to 2) may be from a whole genotype under `--hard-calls dosage`, as `t`: het when `1 - t <= d <= 1 + t`, else hom-ref when `d <= t`, else hom-alt when `d >= 2 - t`, else missing. Between 0 and 0.5. Default: 0.1."""
    vcf: str | None
    """Single VCF/BCF shard to ingest under `--from vcf`. Local path, `gs://`, or `s3://`; plain, bgzipped, or BCF, chosen by extension. Mutually exclusive with `--vcf-glob`."""
    vcf_glob: str | None
    """Glob over VCF/BCF shards of **one** cohort, e.g. `s3://bucket/cohort/chr*.vcf.gz`. Every shard must declare the same sample IDs in the same order, and no two may cover overlapping positions on a chromosome; both are checked before anything is written. The shards concatenate into a single roar dataset."""
    vcf_multiallelic: Literal["split", "first-alt-only", "error"]
    """Multiallelic-site handling. `split` (default) emits one row per ALT with the other ALTs folded to REF, matching `bcftools norm -m-any`. `first-alt-only` keeps ALT 1 and counts the rest in the conversion report. `error` refuses."""
    vcf_symbolic_alt: str
    """Symbolic/structural ALT handling (`<DEL>`, `<*>`, a breakend). Roar stores literal alleles only, so these cannot be represented: `error` (default) refuses, `skip` drops them and counts them."""
    vcf_unknown_contig: str
    """What to do with a record on a contig name that does not canonicalize. `error` (default) refuses; `skip` drops the record and counts it."""
    vcf_ploidy: str
    """Non-diploid `GT` handling. `collapse` (default) reads a haploid call as the diploid homozygote of the same allele; `haploid-as-missing` drops it; `diploid-only` refuses any ploidy but 2."""
    vcf_half_call: str
    """Half-call (`./1`) handling. `missing` (default) treats the sample as missing; `reference` reads the absent allele as REF; `error` refuses."""
    vcf_index_cache: str
    """Row-anchor sidecar (`<shard>.roaridx`) caching. `auto` (default) reuses a fingerprint-matching sidecar and writes one when it can, warning if it cannot; `write` behaves the same but fails the run when the sidecar cannot be written; `read-only` reuses but never writes; `off` never touches sidecars, for filesystems whose mtime granularity is too coarse to trust."""
    vcf_remote_access: str
    """How remote shard bytes are obtained. `range` (default) fetches bgzf blocks with ranged GETs and needs no local scratch; `stage` copies each whole shard to `--working-dir` first, for a network too slow for per-batch round trips."""
    vcf_read_block_size: int
    """Readahead window, in bytes, for ranged reads of a remote shard."""
    vcf_reference_check: bool
    """Compare each record's REF against `--reference` and report disagreements. Report-only: unlike the PLINK path this never relabels, flips, or drops a row, because VCF REF/ALT are already authoritative. It catches a GRCh37 cohort ingested against GRCh38, or a lifted-over file whose REF was not updated. Requires `--reference`."""
    bgen: str | None
    """Single BGEN shard to ingest under `--from bgen`. Local path, `gs://`, or `s3://`. Mutually exclusive with `--bgen-glob`."""
    bgen_glob: str | None
    """Glob over BGEN shards of **one** cohort, e.g. `s3://bucket/cohort/chr*.bgen`. Every shard must carry the same samples in the same order, and no two may cover overlapping positions on a chromosome; both are checked before anything is written."""
    bgen_sample: str | None
    """Oxford `.sample` file naming the cohort, for a BGEN written with `SampleIdentifiers=0` (UK Biobank ships this shape). When the shards do embed identifiers this is optional and, if given, must agree with them."""
    bgen_symbolic_allele: str
    """Alleles roar cannot store as base strings (symbolic or structural). `error` (default) refuses the file naming the variant; `skip` drops the ALT and counts it in the ingest report."""
    bgen_index_cache: str
    """Row-anchor sidecar (`<shard>.roaridx`) caching for BGEN shards. Same four behaviours as `--vcf-index-cache`."""
    bgen_remote_access: str
    """How remote BGEN shard bytes are obtained. `range` (default) seeks variant blocks with ranged GETs and needs no local scratch; `stage` copies each whole shard to `--working-dir` first."""
    bgen_read_block_size: int
    """Readahead window, in bytes, for ranged reads of a remote BGEN shard."""
    bgen_bits: int
    """Bits per stored probability for `--to bgen`, 1 to 32. Eight is exact for hard calls, which is all a roar dataset holds."""
    bgen_compression: str
    """Payload compression for `--to bgen`. `zlib` (default) is the most widely read; `zstd` is smaller and faster where readers support it; `none` is for debugging."""
    pgen: str | None
    """Single PLINK 2 `.pgen` to ingest under `--from pgen`. Local path, `gs://`, or `s3://`. Its `.pvar` and `.psam` are taken from the same stem unless `--pgen-pvar` / `--pgen-psam` say otherwise. Mutually exclusive with `--pgen-glob`."""
    pgen_glob: str | None
    """Glob over the `.pgen` files of **one** cohort, e.g. `s3://bucket/cohort/chr*.pgen`. Each one's companions are taken from its own stem. Every shard must carry the same samples in the same order, and no two may cover overlapping positions on a chromosome; both are checked before anything is written."""
    pgen_pvar: str | None
    """The `.pvar` for `--pgen`, when it does not share the `.pgen`'s stem. Only valid for a single shard: a glob's shards each need their own."""
    pgen_psam: str | None
    """The `.psam` for `--pgen`, when it does not share the `.pgen`'s stem. Only valid for a single shard."""
    pgen_remote_access: str
    """How remote PGEN bytes are obtained. `range` (default) seeks variant records with ranged GETs and needs no local scratch; `stage` copies each whole fileset to `--working-dir` first, which is worth it on a link too slow for per-batch round trips."""
    pgen_read_block_size: int
    """Readahead window, in bytes, for ranged reads of a remote `.pgen`."""
    trees: str | None
    """The msprime/tskit `.trees` file to ingest under `--from trees`. Local path only; there is no glob spelling, because a tree sequence is one cohort in one file. Pair with `--reference` to align against a synthetic reference FASTA written from the same tree sequence; without one the dataset keeps the decoder's provisional REF/ALT labels."""
    trees_chroms: str | None
    """How the tree sequence's single coordinate space is divided into chromosomes. A bare canonical name (`chr21`) makes one chromosome spanning the whole space; a value containing `:` is a breakpoint specification, `NAME:START-END[,...]` in tree-sequence coordinates (`chr1:0-1000000,chr2:1000000-2500000`). Omitted, the whole space is `chr1`."""
    trees_allele_labelling: str | None
    """What to do with allele states that are not single nucleotides: `require-nucleotide` (the default) refuses such a site; `relabel-non-nucleotide` maps the site's states onto nucleotides positionally. A binary mutation model (`0`/`1`) needs the second — but the REF/ALT it produces are arbitrary rather than biological, which is why it has to be asked for rather than assumed."""
    trees_alt_major_fraction: float | None
    """Target fraction of positions the synthetic reference wrote alt-major. Set it only to *match* the reference report the reference pass wrote; the plan fingerprint compares the two and a mismatch is a hard error."""
    trees_alt_major_seed: int | None
    """Seed for that alt-major draw, matched against the reference report for the same reason as `--trees-alt-major-fraction`."""
    trees_memory_ceiling_bytes: int | None
    """Decode memory ceiling in bytes, divided across readers to size one decode window, which is also the parquet row-group size. Omitted, the reader's own default ceiling applies."""
    trees_reference_report: str | None
    """The reference report to verify this run's plan against. Omitted, the one beside the `--reference` FASTA is used, which is where the pass that wrote it puts it; name it explicitly only when the two have been separated."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[ConvertConfig, RoarDataset]: ...
    def run(self) -> RunHandle[ConvertConfig, RoarDataset]: ...
    def __init__(
        self,
        output: str,
        *,
        to: Literal["roar", "plink", "vcf", "bgen", "pgen", "tsv"] = "roar",
        input: str | RoarDataset | None = None,
        concat_samples: list[str] = [],
        concat_outer: bool = False,
        bed_glob: str | None = None,
        bed: str | None = None,
        bim: str | None = None,
        fam: str | None = None,
        chromosomes: list[str] | None = None,
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        rows_per_batch: int = 1000,
        batches_per_file: int = 10,
        genotype_compression: GenotypeColumnCompression
        | Literal["zstd", "uncompressed", "snappy"] = "zstd",
        backup_metadata: bool = False,
        variant_list: str | None = None,
        min_mac: int | None = None,
        max_mac: int | None = None,
        min_maf: float | None = None,
        max_maf: float | None = None,
        max_missing: float | None = None,
        min_hwe: float | None = None,
        filter_samples: str | None = None,
        exclude_samples: str | None = None,
        working_dir: str = "/tmp/empiroar/convert",
        resource_profile: bool = False,
        resource_profile_interval: float = 10.0,
        resource_profile_output_timeseries: str | None = None,
        optimize_layout: bool = True,
        sample_set_config: str | None = None,
        sample_set: dict[str, str] | None = None,
        covariate_data: str | None = None,
        similarity_covariates: list[str] = ["PC1", "PC2", "PC3", "PC4"],
        sample_id_column: str = "person_id",
        ordering_strategy: str = "hilbert",
        reference: str | None = None,
        reference_unaligned_variants: str = "keep",
        bim_ref_allele: str = "unknown",
        ref_from_id: bool = False,
        embed_variant_qc: bool = False,
        embed_variant_qc_hwe: bool = False,
        hard_calls: str | None = None,
        hard_call_min_probability: float | None = None,
        hard_call_max_dosage_distance: float | None = None,
        vcf: str | None = None,
        vcf_glob: str | None = None,
        vcf_multiallelic: Literal["split", "first-alt-only", "error"] = "split",
        vcf_symbolic_alt: str = "error",
        vcf_unknown_contig: str = "error",
        vcf_ploidy: str = "collapse",
        vcf_half_call: str = "missing",
        vcf_index_cache: str = "auto",
        vcf_remote_access: str = "range",
        vcf_read_block_size: int = 4194304,
        vcf_reference_check: bool = False,
        bgen: str | None = None,
        bgen_glob: str | None = None,
        bgen_sample: str | None = None,
        bgen_symbolic_allele: str = "error",
        bgen_index_cache: str = "auto",
        bgen_remote_access: str = "range",
        bgen_read_block_size: int = 4194304,
        bgen_bits: int = 8,
        bgen_compression: str = "zlib",
        pgen: str | None = None,
        pgen_glob: str | None = None,
        pgen_pvar: str | None = None,
        pgen_psam: str | None = None,
        pgen_remote_access: str = "range",
        pgen_read_block_size: int = 4194304,
        trees: str | None = None,
        trees_chroms: str | None = None,
        trees_allele_labelling: str | None = None,
        trees_alt_major_fraction: float | None = None,
        trees_alt_major_seed: int | None = None,
        trees_memory_ceiling_bytes: int | None = None,
        trees_reference_report: str | None = None,
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
        **kwargs: object,
    ) -> None: ...
    def __getattr__(self, name: Literal["from"]) -> str: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class BurdenConfig:
    input: str
    """Source roar genotype dataset (directory with metadata.json)."""
    burdens: str
    """Burden-definition parquet file, directory, or glob pattern."""
    output: str
    """Destination directory for the partitioned roar output."""
    block_size: int
    """Target variants per decode block (streaming granularity)."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """Output write mode. Burden supports `error-if-exists` (default), which refuses an existing output dataset before any input is read, and `overwrite`, which replaces it whole. `append-skip-existing` is refused: a burden dataset has no unit to skip."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[BurdenConfig, RoarDataset]: ...
    def run(self) -> RunHandle[BurdenConfig, RoarDataset]: ...
    def __init__(
        self,
        input: str | RoarDataset,
        burdens: str,
        output: str,
        *,
        block_size: int = 5000,
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class VariantQcConfig:
    genetic_data: str
    """Roar genotype dataset to summarize (local path or `gs://`)."""
    output: str
    """Directory for the variant-QC tables and the metadata sidecar."""
    all_samples: bool
    """Also emit the implicit `all_samples` set. Default: on when no named set is given, off when `--sample-set` or `--sample-set-config` is set."""
    hwe: bool
    """Also compute Hardy-Weinberg exact p-values. Default: off."""
    batch_size: int
    """Variants decoded per batch, at least 1. Default: 10000."""
    sample_set_config: str | None
    """Multi-ancestry JSONL config (same format as `gwas`). Each line's `sample_set_id` becomes the output `sample_set_id` partition."""
    sample_set: dict[str, str] | None
    """Named sample set `NAME=PATH` (repeatable; same format as `gwas --sample-set`). `NAME` becomes the output `sample_set_id`. The file is FAM (column 2, the individual id) or one id per line."""
    missing_sample_ids: bool
    """Include the missing-call sample-id list on each row. Default: off."""
    ref_sample_ids: bool
    """Include the hom-ref sample-id list on each row. Default: off."""
    sample_ids: bool
    """Include per-genotype sample-id lists on each row. Default: off."""
    variant_list: str | None
    """File of variant ids (one per line) to restrict the report to."""
    region: str | None
    """Comma-separated `chr:start-end` intervals (1-based, inclusive), or a file with one interval per line. Row groups outside every interval are not read. Combined with `--variant-list`, a variant must satisfy both."""
    chromosomes: list[str] | None
    """Comma-separated ROAR chromosome partitions to read (e.g. `chr21,chr22`). Omit to read every chromosome. A per-chromosome job uses this with `--write-mode append-skip-existing` so concurrent writers share one output without building a variant list."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """How existing `sample_set_id`/`chrom` partitions are handled."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[VariantQcConfig, VariantQcResults]: ...
    def run(self) -> RunHandle[VariantQcConfig, VariantQcResults]: ...
    def __init__(
        self,
        genetic_data: str | RoarDataset,
        output: str,
        *,
        all_samples: bool = False,
        hwe: bool = False,
        batch_size: int = 10000,
        sample_set_config: str | None = None,
        sample_set: dict[str, str] | None = None,
        missing_sample_ids: bool = False,
        ref_sample_ids: bool = False,
        sample_ids: bool = False,
        variant_list: str | None = None,
        region: str | None = None,
        chromosomes: list[str] | None = None,
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class VariantFilterConfig:
    input: str
    """Source Roar dataset to filter."""
    output: str
    """Destination directory for the filtered Roar dataset."""
    include_samples: str | None
    """File of sample ids to keep: FAM (column 2, the individual id) or one id per line."""
    exclude_samples: str | None
    """File of sample ids to drop, applied after `--include-samples`: FAM (column 2, the individual id) or one id per line."""
    variant_list: str | None
    """Variant ids to keep: a file (one id per line), an `ld-prune` output root, or one `sample_set_id=` partition of it."""
    region: str | None
    """Comma-separated `chr:start-end` intervals (1-based, inclusive), or a file with one interval per line. Row groups outside every interval are not read. Combined with `--variant-list`, a variant must satisfy both."""
    min_mac: int | None
    """Minimum minor allele count, inclusive. A variant at this count is kept."""
    max_mac: int | None
    """Maximum minor allele count, inclusive. Same cohort as `--min-mac`. Convert honours this flag for `--from plink` and `--to plink`."""
    min_maf: float | None
    """Minimum minor allele frequency, inclusive, in [0.0, 0.5]. Same cohort as `--min-mac`. Convert honours this flag for `--from plink` and `--to plink`."""
    max_maf: float | None
    """Maximum minor allele frequency, inclusive, in [0.0, 0.5]. Same cohort as `--min-mac`. Convert honours this flag for `--from plink` and `--to plink`."""
    max_missing: float | None
    """Maximum missing-genotype fraction, inclusive, in [0.0, 1.0]. Same cohort as `--min-mac`."""
    min_hwe: float | None
    """Drop variants whose HWE p-value is below this threshold."""
    qc_samples: str | None
    """Sample-id file over which the MAC/MAF/missingness/HWE thresholds are computed: FAM (column 2, the individual id) or one id per line. Omit to compute them over the exported cohort."""
    rows_per_batch: int
    """Variant rows per parquet batch. Default: 1000."""
    batches_per_file: int
    """Batches written to each parquet file. Default: 10."""
    genotype_compression: (
        GenotypeColumnCompression | Literal["zstd", "uncompressed", "snappy"]
    )
    """Compression for the genotype column: `zstd` (default), `uncompressed`, or `snappy`."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """How an existing output partition is handled. Default: `error-if-exists`."""
    resource_profile: bool
    """Sample resident-memory / CPU during the run. Default: off."""
    resource_profile_interval: float
    """Resource profiling sample interval (seconds). Default: 10."""
    resource_profile_output_timeseries: str | None
    """Path for the resource-profile time series (parquet)."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[VariantFilterConfig, RoarDataset]: ...
    def run(self) -> RunHandle[VariantFilterConfig, RoarDataset]: ...
    def __init__(
        self,
        input: str | RoarDataset,
        output: str,
        *,
        include_samples: str | None = None,
        exclude_samples: str | None = None,
        variant_list: str | None = None,
        region: str | None = None,
        min_mac: int | None = None,
        max_mac: int | None = None,
        min_maf: float | None = None,
        max_maf: float | None = None,
        max_missing: float | None = None,
        min_hwe: float | None = None,
        qc_samples: str | None = None,
        rows_per_batch: int = 1000,
        batches_per_file: int = 10,
        genotype_compression: GenotypeColumnCompression
        | Literal["zstd", "uncompressed", "snappy"] = "zstd",
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        resource_profile: bool = False,
        resource_profile_interval: float = 10.0,
        resource_profile_output_timeseries: str | None = None,
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class SampleConfig:
    input: str
    """Source Roar dataset to sample from."""
    output: str
    """Destination directory for the sampled Roar dataset."""
    count: int | None
    """Keep exactly this many variants (uniform without replacement). Mutually exclusive with `--fraction`."""
    fraction: float | None
    """Keep each variant independently with this probability in (0, 1]. Mutually exclusive with `--count`."""
    seed: int
    """Seed keying the per-variant hash; fix it for reproducible samples."""
    rows_per_batch: int
    """Variant rows per parquet batch. Default: 1000."""
    batches_per_file: int
    """Batches written to each parquet file. Default: 10."""
    genotype_compression: (
        GenotypeColumnCompression | Literal["zstd", "uncompressed", "snappy"]
    )
    """Compression for the genotype column: `zstd` (default), `uncompressed`, or `snappy`."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """How an existing output partition is handled. Default: `error-if-exists`."""
    resource_profile: bool
    """Sample resident-memory / CPU during the run. Default: off."""
    resource_profile_interval: float
    """Resource profiling sample interval (seconds). Default: 10."""
    resource_profile_output_timeseries: str | None
    """Path for the resource-profile time series (parquet)."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[SampleConfig, RoarDataset]: ...
    def run(self) -> RunHandle[SampleConfig, RoarDataset]: ...
    def __init__(
        self,
        input: str | RoarDataset,
        output: str,
        *,
        count: int | None = None,
        fraction: float | None = None,
        seed: int = 0,
        rows_per_batch: int = 1000,
        batches_per_file: int = 10,
        genotype_compression: GenotypeColumnCompression
        | Literal["zstd", "uncompressed", "snappy"] = "zstd",
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        resource_profile: bool = False,
        resource_profile_interval: float = 10.0,
        resource_profile_output_timeseries: str | None = None,
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class SampleQcConfig:
    genetic_data: str
    output: str
    all_samples: bool
    """Evaluate the whole stored cohort as a sample set named `all_samples`. Implied when no `--sample-set` is given."""
    sample_set: dict[str, str] | None
    """Named sample set `NAME=PATH` (repeatable). `NAME` becomes the output `sample_set_id`. The file is FAM (column 2, the individual id) or one id per line."""
    variant_list: str | None
    """Restrict to the variant ids listed in this file."""
    chromosomes: str | None
    """Comma-separated ROAR chromosome partitions to read (e.g. `chr21,chr22`). Omit to read every chromosome."""
    batch_size: int
    """Variants decoded per batch, at least 1."""
    sample_qc_memory_mib: int | None
    """Cap on per-sample accumulator memory, in MiB. Omit to use a quarter of usable RAM, at least 2048 MiB. The run refuses to start when one accumulator does not fit; fewer accumulators than threads only slows it."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """How existing `sample_set_id` partitions are handled."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[SampleQcConfig, SampleQcResults]: ...
    def run(self) -> RunHandle[SampleQcConfig, SampleQcResults]: ...
    def __init__(
        self,
        genetic_data: str | RoarDataset,
        output: str,
        *,
        all_samples: bool = False,
        sample_set: dict[str, str] | None = None,
        variant_list: str | None = None,
        chromosomes: str | None = None,
        batch_size: int = 10000,
        sample_qc_memory_mib: int | None = None,
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class LdConfig:
    genetic_data: str
    """Input Roar parquet directory (local or `gs://`)."""
    output: str
    """Output parquet path for the emitted pairs. When `--partition-shard-rows` is set this is a directory of shards."""
    window_kb: int
    """Physical window in kilobases (PLINK `--ld-window-kb`)."""
    window_variants: int
    """Maximum number of QC-passing variants between candidate pairs (PLINK `--ld-window`). Defaults to 1000 so a physical-window (`--window-kb`) run is bounded by base pairs rather than a small count cap; lower it for PLINK `--ld-window 100`-style count-limited runs."""
    r2: float | None
    """Minimum r² for a pair to be emitted (PLINK `--ld-window-r2`). `0.0` emits every in-window pair. There is no default: at least one gate (`--r2` / `--window-dprime*`) or `--all-by-all` must be set, or the run errors. When a `--window-dprime*` gate is set without `--r2`, emission is decided by the D' gate(s) alone; pass `--r2` explicitly to OR-combine r² alongside a D' gate."""
    all_by_all: bool
    """Emit every in-window pair (all-by-all). Explicit opt-in for unfiltered output, equivalent to `--r2 0.0`; use it deliberately since the output can be very large. Mutually exclusive with any gate flag."""
    metrics: Literal["r2", "r2,dprime"]
    """Which metrics to compute and emit per pair. `r2` (default) is cheapest and omits the `dprime` column; `r2,dprime` additionally computes composite-disequilibrium D'."""
    window_dprime: float | None
    """Unsigned D' magnitude gate, `|D'| >= t` in `[0, 1]`. A pair is emitted if it passes any active gate (this D' gate OR the r² gate when `--r2` is set). Set only this to filter on D' alone. Requires `--metrics r2,dprime`."""
    window_dprime_minor: float | None
    """Minor-allele-referenced signed D' gate, `minor_sign * |D'| >= t` in `[-1, 1]`. Positive t keeps pairs whose two minor alleles are coupled (attraction); negative t keeps repulsion. The minor allele is decided from each variant's ALT frequency over the analyzed subset (post-QC observed samples), so the reference follows the subset rather than the full-cohort or storage orientation and is stable under REF/ALT flips. OR-combined with `--r2` when that gate is also set. Requires `--metrics r2,dprime`."""
    window_dprime_signed: float | None
    """ALT-allele-referenced signed D' gate, `alt_sign * |D'| >= t` in `[-1, 1]`. Positive t keeps pairs whose two ALT alleles are coupled. The sign is always referenced to the *original* ALT allele (`chr:pos:ref:alt`), even on a minor-allele-encoded dataset whose storage slot holds the minor allele -- storage orientation never leaks into the reported sign. Orientation-sensitive to the dataset's REF/ALT assignment itself. OR-combined with `--r2` when that gate is also set. Requires `--metrics r2,dprime`."""
    r2_bound_skip: str
    """Skip pairs whose genotype r² upper bound, computed from each variant's hom-ref / het / hom-alt counts, is below `--r2`. `exact` (default) skips only pairs where both variants are missing-free. `fast` also skips pairs with missing calls when a bound over the missing calls (from carrier counts for two rare variants, from genotype counts otherwise) shows the pair cannot reach the threshold, which is faster on cohorts with missing data. Both are guaranteed: output is identical to `off`, which computes every pair. Applies only with `--metrics r2`; D' output computes every pair."""
    dense_fast_path: str
    """Packed-bit-plane dense LD kernel policy (same semantics as `ld-prune --dense-fast-path`). `auto` / `on` / `off` produce byte-identical metrics."""
    ld_pack_mode: str
    """Which variants get packed bit-planes when the dense fast path is on (same semantics as `ld-prune --ld-pack-mode`)."""
    decode_width: int
    """Concurrent block-decode width (`0` = auto: `min(threads, 8)`)."""
    prefetch_depth: int
    """Background prefetch depth (reserved; the wave scan decodes in parallel directly). `0` = auto."""
    wave_blocks: int
    """Interior blocks per memory-bounding wave (`0` = auto). Larger waves raise peak memory but cut wave boundaries; chromosomes smaller than the auto cap run as a single wave (max within-chrom parallelism)."""
    min_mac: int | None
    """Minimum minor allele count, inclusive. A variant at this count is kept."""
    max_mac: int | None
    """Maximum minor allele count, inclusive. Same cohort as `--min-mac`. Convert honours this flag for `--from plink` and `--to plink`."""
    min_maf: float | None
    """Minimum minor allele frequency, inclusive, in [0.0, 0.5]. Same cohort as `--min-mac`. Convert honours this flag for `--from plink` and `--to plink`."""
    max_maf: float | None
    """Maximum minor allele frequency, inclusive, in [0.0, 0.5]. Same cohort as `--min-mac`. Convert honours this flag for `--from plink` and `--to plink`."""
    max_missing: float | None
    """Maximum missing-genotype fraction, inclusive, in [0.0, 1.0]. Same cohort as `--min-mac`."""
    include_samples: str | None
    """Compute LD on the samples in this file (FAM, column 2, or one id per line). Default: all samples in the input Roar."""
    target_chromosomes: list[str] | None
    """Optional chromosome allowlist (CSV; e.g. `chr21,chr22`)."""
    index_variant: list[str]
    """Restrict the run to LD between these index variants and their window neighbors instead of the all-by-all scan. Repeatable and/or comma- separated, e.g. `--index-variant chr21:11000:A:T,chr21:12000:C:G`. Combine with `--index-variant-list`. IDs are `chr:pos:ref:alt`."""
    index_variant_list: str | None
    """File of index variant IDs (one `chr:pos:ref:alt` per line; blanks and `#`/`//` comments ignored). Merged with any `--index-variant` values."""
    index_region: tuple[int, int] | None
    """Optional inclusive base-pair region `START-END` (e.g. `10000-12000`) that replaces the symmetric window for the index variants. Requires at least one index variant, all on a single chromosome."""
    variant_set: list[str]
    """Restrict LD to pairs *within* this explicit set of variants, bypassing the sliding window entirely (set members may be arbitrarily far apart). With no `--index-variant`, emits all-by-all among the set; combined with `--index-variant`, emits index-vs-set pairs only. Repeatable and/or comma-separated. Combine with `--variant-set-list`. IDs are `chr:pos:ref:alt`. Emit gates (`--all-by-all` / `--r2` / `--window-dprime*`) still apply."""
    variant_set_list: str | None
    """File of variant-set IDs (one `chr:pos:ref:alt` per line; blanks and `#`/`//` comments ignored). Merged with any `--variant-set` values."""
    extended_metrics: bool
    """Emit a fuller per-pair report: signed composite correlation (`r_signed`), signed D' (`dprime_signed`, only with `--metrics r2,dprime`), the minor-referenced coupled-haplotype string (`phase`, PLINK `--r2 in-phase` parity), and the per-variant original-ALT subset frequencies (`aaf1` / `aaf2`). In index mode this also emits `index_variant` / `neighbor_variant`. Off by default (wider output; no extra kernel cost)."""
    partition_shard_rows: int
    """Opt-in output sharding. `0` (default) writes a single flat parquet file at `--output`. When `> 0`, `--output` is treated as a directory and pairs are written as `chrom=<C>/part-NNNN.parquet` shards, rolling a new shard file every N emitted rows within each chromosome. Useful when an all-by-all window report would otherwise produce one very large file."""
    inter_chrom: bool
    """Inter-chromosomal (ICLD) mode. Emit only pairs whose two variants are on DIFFERENT chromosomes (cross-chrom), gated on r² (`--r2`) / D'. The window flags (`--window-kb` / `--window-variants`) and `--index-region` are ignored; `--variant-set` / `--index-variant`, when given, restrict the candidate panel (recommended to bound the O(n²) cross-product cost and memory). Intended for WGR-panel LD prep."""
    icld_mem_budget_mib: int | None
    """Genotype-residency budget for `--inter-chrom`, in MiB. Omitted, auto: 60% of usable RAM (cgroup memory limit if set, else detected total), floored at 2048 MiB and never above that RAM. Set this under job memory limits if the probe is wrong. Ignored unless `--inter-chrom` is set."""
    report_progress: bool
    """Emit throttled progress log lines (percent complete plus a linear time-remaining estimate) as the genome-wide window scan advances. Off by default."""
    progress_interval_secs: int
    """Minimum seconds between progress log lines when `--report-progress` is set."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """How an existing output file or `chrom=` directory is handled. Sharded `append-skip-existing` claims the chromosomes this run will write, after leaving occupied `chrom=` directories unclaimed. Single-file output (no `--partition-shard-rows`) refuses `append-skip-existing`."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[LdConfig, LdPairsResults]: ...
    def run(self) -> RunHandle[LdConfig, LdPairsResults]: ...
    def __init__(
        self,
        genetic_data: str | RoarDataset,
        output: str,
        *,
        window_kb: int = 1000,
        window_variants: int = 1000,
        r2: float | None = None,
        all_by_all: bool = False,
        metrics: Literal["r2", "r2,dprime"] = "r2",
        window_dprime: float | None = None,
        window_dprime_minor: float | None = None,
        window_dprime_signed: float | None = None,
        r2_bound_skip: str = "exact",
        dense_fast_path: str = "auto",
        ld_pack_mode: str = "all",
        decode_width: int = 0,
        prefetch_depth: int = 0,
        wave_blocks: int = 0,
        min_mac: int | None = None,
        max_mac: int | None = None,
        min_maf: float | None = None,
        max_maf: float | None = None,
        max_missing: float | None = None,
        include_samples: str | None = None,
        target_chromosomes: list[str] | None = None,
        index_variant: list[str] = [],
        index_variant_list: str | None = None,
        index_region: tuple[int, int] | None = None,
        variant_set: list[str] = [],
        variant_set_list: str | None = None,
        extended_metrics: bool = False,
        partition_shard_rows: int = 0,
        inter_chrom: bool = False,
        icld_mem_budget_mib: int | None = None,
        report_progress: bool = False,
        progress_interval_secs: int = 10,
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class LdPruneConfig:
    genetic_data: str
    """Input Roar parquet directory (local or `gs://`)."""
    output: str
    """Output directory. Each chromosome is written under `sample_set_id=<id>/chrom=<chrom>/`."""
    r2: float
    """Maximum r² between any retained pair within the window."""
    window_kb: int
    """Physical window in kilobases."""
    window_variants: int
    """Maximum number of in-window survivors to compare against each incoming variant (look-back cap)."""
    prune_mode: str
    """Per-chromosome scan strategy. `greedy` (default) is the sequential streaming scan, one chromosome per thread; `parallel` splits one chromosome across the thread pool. A one-chromosome run, including `--target-chromosomes` of a single chromosome, should pass `--prune-mode parallel` so that pool is used. These two are byte-identical and reproduce the `plink --indep-pairwise` kept set on the validation fixtures. `approx-mis` is a deterministic parallel true-MIS engine that deliberately does NOT: it keeps a maximal independent set (often a few more variants) and parallelizes within a chromosome even in variant-count mode."""
    prune_batch_size: int
    """Anchors per Phase 1 / Phase 2 batch for `--prune-mode parallel`. `0` (default) selects a fixed 256, which is near-optimal across both window modes (smaller batches cut redundant `pair_r2` work and improve decode/compute overlap; below ~64 there is too little parallel width per batch). Override only for tuning experiments. Ignored when `--prune-mode greedy`."""
    prune_prefetch_depth: int
    """Capacity of the background block-decode prefetch queue, in blocks. `0` (default) selects the strategy default: `parallel` -> 2, so decode overlaps with Phase 1 on a background thread; `greedy` -> 1 (synchronous, no extra thread — greedy uses outer cross-chromosome parallelism). `1` forces synchronous decode for both. `>= 2` enables the prefetching source with that channel capacity."""
    prune_decode_width: int
    """How many blocks the prefetching source decodes concurrently (within-chrom engines `parallel` / `approx-mis` only). `0` (default) = auto (`min(threads, 8)`); `1` reproduces the serial single-thread decode baseline. Block decode is CPU-bound and parallelizes ~3x, shrinking the serial-decode part of the per-chromosome setup floor. No effect with `--prune-mode greedy` (it decodes synchronously and parallelizes across chromosomes). Mainly a tuning/benchmark knob."""
    prune_tile_blocks: int
    """Interior blocks per tile for `--prune-mode parallel-tiling`. `0` (default) selects an auto value. Smaller tiles bound peak memory (a wave holds ~threads x (tile + 2 halo) blocks) at the cost of more halo re-decode. Ignored by other modes."""
    prune_tile_halo_blocks: int
    """Halo blocks on each side of a tile for `--prune-mode parallel-tiling` (cascade absorption + forward window). `0` (default) = auto (1 block, > 2x window). The boundary verifier widens it if ever insufficient. Ignored by other modes."""
    prune_wave_blocks: int
    """Interior blocks per WAVE for `--prune-mode parallel-tiling`. `0` (default) = auto. This is the peak-MEMORY knob: one wave window of decoded genotypes is resident at a time (bounded, WGS-safe); within a wave many fine sub-tiles run over the shared resident cache. Larger waves = more memory, fewer wave boundaries. Ignored by other modes."""
    dense_fast_path: str
    """Packed-bit-plane dense LD kernel policy. `auto` (default) — enabled on every supported target (NEON on aarch64, runtime-detected AVX2 on x86_64, scalar fallback elsewhere); see `crate::packed_dense` for the kernel. `on` — force enable (also useful for benchmarks). `off` — disable; every pair takes the canonical croaring kernel. All three modes produce byte-identical kept/pruned/cluster output, asserted at every test layer."""
    ld_pack_mode: str
    """Which variants get packed bit-planes when the dense fast path is on. `all` (default) packs every QC-passing variant; `gated` packs only dense or has-missing variants (skips sparse missing-free ones). Output-identical; `gated` trades a small no-missing packing/memory win and is identical to `all` whenever every variant is dense or carries missingness."""
    r2_bound_skip: str
    """Skip pairs whose genotype r² upper bound, computed from each variant's hom-ref / het / hom-alt counts, is below `--r2`. `exact` (default) skips only pairs where both variants are missing-free. `fast` also skips pairs with missing calls when a bound over the missing calls (from carrier counts for two rare variants, from genotype counts otherwise) shows the pair cannot reach the threshold, which is faster on cohorts with missing data. Both are guaranteed: output is identical to `off`, which computes every pair. Applies to every prune mode."""
    min_mac: int | None
    """Minimum minor allele count, inclusive. A variant at this count is kept."""
    max_mac: int | None
    """Maximum minor allele count, inclusive. Same cohort as `--min-mac`. Convert honours this flag for `--from plink` and `--to plink`."""
    min_maf: float | None
    """Minimum minor allele frequency, inclusive, in [0.0, 0.5]. Same cohort as `--min-mac`. Convert honours this flag for `--from plink` and `--to plink`."""
    max_maf: float | None
    """Maximum minor allele frequency, inclusive, in [0.0, 0.5]. Same cohort as `--min-mac`. Convert honours this flag for `--from plink` and `--to plink`."""
    max_missing: float | None
    """Maximum missing-genotype fraction, inclusive, in [0.0, 1.0]. Same cohort as `--min-mac`."""
    sample_set_config: str | None
    """Multi-ancestry JSONL config (same format as `gwas`)."""
    sample_set: dict[str, str] | None
    """Per-sample-set override `NAME=PATH` (repeatable; FAM, column 2, or one id per line; same format as `gwas --sample-set`)."""
    include_samples: str | None
    """Single-ancestry shorthand: compute LD/QC on the samples in this file (FAM, column 2, or one id per line). Mutually exclusive with `--sample-set-config` / `--sample-set`."""
    variant_list: str | None
    """Restrict pruning candidates to variants in this file (one ID per line). Useful for comparing against externally pre-filtered sets."""
    target_chromosomes: list[str] | None
    """Optional chromosome allowlist (CSV; e.g. `chr21,chr22`)."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """How an existing chromosome partition is handled. `append-skip-existing` claims the unoccupied chromosomes this run will write, under each `sample_set_id=` directory, before genotypes are read."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[LdPruneConfig, LdPruneResults]: ...
    def run(self) -> RunHandle[LdPruneConfig, LdPruneResults]: ...
    def __init__(
        self,
        genetic_data: str | RoarDataset,
        output: str,
        *,
        r2: float = 0.1,
        window_kb: int = 10000,
        window_variants: int = 1024,
        prune_mode: str = "greedy",
        prune_batch_size: int = 0,
        prune_prefetch_depth: int = 0,
        prune_decode_width: int = 0,
        prune_tile_blocks: int = 0,
        prune_tile_halo_blocks: int = 0,
        prune_wave_blocks: int = 0,
        dense_fast_path: str = "auto",
        ld_pack_mode: str = "all",
        r2_bound_skip: str = "exact",
        min_mac: int | None = None,
        max_mac: int | None = None,
        min_maf: float | None = None,
        max_maf: float | None = None,
        max_missing: float | None = None,
        sample_set_config: str | None = None,
        sample_set: dict[str, str] | None = None,
        include_samples: str | None = None,
        variant_list: str | None = None,
        target_chromosomes: list[str] | None = None,
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class LdClumpConfig:
    genetic_data: str
    """Input Roar parquet directory used as the LD reference (local or `gs://`)."""
    gwas_results: str | None
    """empiroar GWAS results parquet root (hive-partitioned). Mutually exclusive with `--assoc`."""
    assoc: str | None
    """PLINK-style delimited association table (`.assoc`, `.glm`, …) as the p-value source. Mutually exclusive with `--gwas-results`."""
    parquet_results: str | None
    """Arbitrary (optionally Hive-partitioned) Parquet root as the p-value source, with user-mapped column names (`--parquet-*-field`). Accepts a local path or a remote object-store root (`s3://`, `gs://`); remote roots are listed in a single object-store call. Mutually exclusive with `--gwas-results` / `--assoc`."""
    parquet_variant_id_field: str | None
    """Variant-id column in `--parquet-results` (must match the genotype Roar ids). Provide this OR `--parquet-ref-field`/`--parquet-alt-field` to compose the id from `chrom:pos:ref:alt`."""
    parquet_ref_field: str | None
    """Reference-allele column in `--parquet-results`, used with `--parquet-alt-field` to compose the id when no `--parquet-variant-id-field` is given."""
    parquet_alt_field: str | None
    """Alternate-allele column in `--parquet-results`, used with `--parquet-ref-field` to compose the id when no `--parquet-variant-id-field` is given."""
    parquet_p_field: str | None
    """P-value column in `--parquet-results`. Required with `--parquet-results`."""
    parquet_chrom_field: str | None
    """Chromosome column in `--parquet-results`. Required with `--parquet-results`."""
    parquet_pos_field: str | None
    """Position (base-pair) column in `--parquet-results`. Required with `--parquet-results`."""
    parquet_effect_size_field: str | None
    """Optional effect-size (beta/OR) column in `--parquet-results`, carried through to the clump output `lead_effect_size`."""
    parquet_phenotype_field: str | None
    """Optional per-row phenotype grouping column in `--parquet-results`. When absent, all rows group under `--assoc-phenotype` (or the matching Hive path segment)."""
    parquet_sample_set_field: str | None
    """Optional per-row sample-set grouping column in `--parquet-results`. When absent, all rows group under `--assoc-sample-set` (or the matching Hive path segment)."""
    clump_id_field: str
    """Variant-id column in the `--assoc` table."""
    clump_p_field: str
    """P-value column in the `--assoc` table."""
    clump_chrom_field: str | None
    """Optional chromosome column in the `--assoc` table (otherwise parsed from the variant id)."""
    clump_pos_field: str | None
    """Optional position column in the `--assoc` table (otherwise parsed from the variant id)."""
    assoc_sample_set: str
    """`sample_set_id` recorded for an `--assoc` run (text input has no partitioning). Also selects the matching `--sample-set` LD reference."""
    assoc_phenotype: str
    """`phenotype_id` recorded for an `--assoc` run."""
    output: str
    """Output directory. Per-unit files are written with `<ss>__<pheno>` filename prefixes."""
    clump_p1: float
    """Index (lead) significance threshold (PLINK `--clump-p1`)."""
    clump_p2: float
    """Member / reporting significance threshold (PLINK `--clump-p2`)."""
    r2: float
    """Minimum genotypic r² for clump membership (PLINK `--clump-r2`)."""
    clump_kb: int
    """Clump window in kilobases (PLINK `--clump-kb`; radius `kb*1000-1`)."""
    clump_mode: str
    """Lead-selection strategy. `greedy` (default) is the documented single-threaded index sweep, which lets the runner clump a unit's chromosomes in parallel — best for phenome-wide runs. `parallel` is the deterministic parallel priority-MIS (parallel within a chromosome). Both produce identical clumps."""
    r2_bound_skip: str
    """Skip pairs whose genotype r² upper bound, computed from each variant's hom-ref / het / hom-alt counts, is below `--r2`. `exact` (default) skips only pairs where both variants are missing-free. `fast` also skips pairs with missing calls when a bound over the missing calls (from carrier counts for two rare variants, from genotype counts otherwise) shows the pair cannot reach the threshold, which is faster on cohorts with missing data. Both are guaranteed: output is identical to `off`, which computes every pair."""
    phenotype: list[str] | None
    """Restrict to these phenotype ids (CSV; matches GWAS `phenotype_id`). Applied at discovery time, so unmatched partitions are never opened — the "run a small set first, then scale" lever for a mega-run."""
    phenotype_list: str | None
    """Restrict to the phenotype ids listed in this file (one per line). Merged with `--phenotype`; use for large selections. Applied at discovery time."""
    output_layout: str
    """Output layout: `flat` (default; one file set per unit) or `hive` (a `sample_set_id=…/phenotype_id=…/clumps.parquet` dataset for genome-wide / phenome-wide runs). The `.clumped` companion is not a PLINK 1.9 drop-in. Each `SP2` entry is `variant_id(1)`, and `(1)` is the file number, not an r². `TOTAL` and the histogram count only assigned members with `p < --clump-p2`."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """How an existing clump unit is handled. `append-skip-existing` leaves a unit whose unnumbered parquet already exists: `clumps.parquet` in hive, or `<sample_set>__<phenotype>.clumps.parquet` in the default flat layout."""
    sample_set_config: str | None
    """Multi-ancestry JSONL config defining per-`sample_set_id` LD reference subsets (same format as `gwas` / `ld-prune`). When set, only the configured sample sets are clumped."""
    sample_set: dict[str, str] | None
    """Per-sample-set LD reference override `NAME=PATH` (repeatable; FAM, column 2, or one id per line; same format as `gwas --sample-set`). When set, only the named sample sets are clumped."""
    include_samples: str | None
    """Single-ancestry shorthand: use the samples in this file (FAM, column 2, or one id per line) as the LD reference for every unit. Mutually exclusive with `--sample-set-config` / `--sample-set`."""
    target_chromosomes: list[str] | None
    """Optional chromosome allowlist (CSV; e.g. `chr21,chr22`)."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[LdClumpConfig, LdClumpResults]: ...
    def run(self) -> RunHandle[LdClumpConfig, LdClumpResults]: ...
    def __init__(
        self,
        genetic_data: str | RoarDataset,
        output: str,
        *,
        gwas_results: str | GwasResults | None = None,
        assoc: str | None = None,
        parquet_results: str | None = None,
        parquet_variant_id_field: str | None = None,
        parquet_ref_field: str | None = None,
        parquet_alt_field: str | None = None,
        parquet_p_field: str | None = None,
        parquet_chrom_field: str | None = None,
        parquet_pos_field: str | None = None,
        parquet_effect_size_field: str | None = None,
        parquet_phenotype_field: str | None = None,
        parquet_sample_set_field: str | None = None,
        clump_id_field: str = "SNP",
        clump_p_field: str = "P",
        clump_chrom_field: str | None = None,
        clump_pos_field: str | None = None,
        assoc_sample_set: str = "all_samples",
        assoc_phenotype: str = "phenotype",
        clump_p1: float = 1e-4,
        clump_p2: float = 1e-2,
        r2: float = 0.5,
        clump_kb: int = 250,
        clump_mode: str = "greedy",
        r2_bound_skip: str = "exact",
        phenotype: list[str] | None = None,
        phenotype_list: str | None = None,
        output_layout: str = "flat",
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        sample_set_config: str | None = None,
        sample_set: dict[str, str] | None = None,
        include_samples: str | None = None,
        target_chromosomes: list[str] | None = None,
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class MrConfig:
    gwas_results: str
    """Root of an empiroar GWAS parquet tree (`sample_set_id=*/phenotype_id=*/chrom=*/*.parquet`)."""
    output: str
    """Output root for the stage's partitioned result tables (`mr_results`, `mr_instruments`) and its `metadata/` sidecar."""
    sample_set_id: str
    """Sample set within the GWAS tree whose phenotypes form the trait panel."""
    traits: list[str] | None
    """Comma-separated trait subset; default = every phenotype in the sample set."""
    trait_list: str | None
    """File of trait ids (one per line); alternative to --traits."""
    methods: list[str]
    """Comma-separated MR method ids. `ivw_fe` is the only one implemented today."""
    instrument_p_threshold: float | None
    """Significance threshold for the per-exposure instrument discovery scan. Omitted = 5e-8. Must be stated explicitly with --instrument-allowlist."""
    chromosomes: list[str] | None
    """Comma-separated chromosomes to restrict every read to; default = all."""
    exposures: list[str] | None
    """Comma-separated exposure subset. With --outcomes, fits their cross product instead of the full grid."""
    outcomes: list[str] | None
    """Comma-separated outcome subset. Pairs with --exposures."""
    pair_list: str | None
    """File of explicit `exposure_id,outcome_id` pairs (one per line), instead of a grid or cross product."""
    trait_correlation: str | None
    """Parquet file of `(trait_a, trait_b, correlation)` rows supplying `P`."""
    instrument_allowlist: str | None
    """Parquet file of `(exposure_id, variant_id)` rows naming which variants may instrument which exposure. Omitted = every discovered variant is eligible."""
    trait_correlation_floor: float | None
    """Decline a pair whose `|P[exposure, outcome]|` is below this floor, before its outcome is loaded. Omitted = no screening."""
    decline_recording: Literal["counts", "per-pair"]
    """How declined pairs are recorded: `counts` (default) or `per-pair`."""
    output_min_p: float | None
    """Smallest p-value to report; tail probabilities below this are reported as this value. Defaults to the smallest normal f64."""
    weak_instrument_f_threshold: float | None
    """Mean instrument F below which a fit is flagged as weakly instrumented."""
    staging_dir: str | None
    """Local directory rows are staged to before compaction; default = system temp."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """Output write mode."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    resource_profile: bool
    """Sample resident-memory / CPU during the run and record the summary in run metadata."""
    resource_profile_interval: float
    """Resource profiling sample interval (seconds)."""
    resource_profile_output_timeseries: str | None
    """Path to write the resource profile time series (parquet)."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[MrConfig, MrResults]: ...
    def run(self) -> RunHandle[MrConfig, MrResults]: ...
    def __init__(
        self,
        gwas_results: str,
        output: str,
        *,
        sample_set_id: str = "all_samples",
        traits: list[str] | None = None,
        trait_list: str | None = None,
        methods: list[str] = ["ivw_fe"],
        instrument_p_threshold: float | None = None,
        chromosomes: list[str] | None = None,
        exposures: list[str] | None = None,
        outcomes: list[str] | None = None,
        pair_list: str | None = None,
        trait_correlation: str | None = None,
        instrument_allowlist: str | None = None,
        trait_correlation_floor: float | None = None,
        decline_recording: Literal["counts", "per-pair"] = "counts",
        output_min_p: float | None = None,
        weak_instrument_f_threshold: float | None = None,
        staging_dir: str | None = None,
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        resource_profile: bool = False,
        resource_profile_interval: float = 10.0,
        resource_profile_output_timeseries: str | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class PhenoAssocConfig:
    predictor_data: str
    """Wide predictor table: a parquet file or directory, or a local .csv, .tsv, .txt, or extensionless delimited file."""
    response_data: str
    """Wide response table: a parquet file or directory, or a local .csv, .tsv, .txt, or extensionless delimited file."""
    output: str
    """Output root for partitioned result parquet."""
    covariate_data: str | None
    """Covariate table: a parquet file or directory, or a local .csv, .tsv, .txt, or extensionless delimited file. Omitted => intercept-only design."""
    predictors: list[str] | None
    """Comma-separated predictor column subset; default = all non-id columns."""
    responses: list[str] | None
    """Comma-separated response column subset; default = all non-id columns."""
    covariates: list[str] | None
    """Comma-separated covariate columns. Omit to use every column except the sample-id column and id aliases (`eid`, `person_id`, `FID`, `IID`, `master_index`, `master_idx`, `sample_id`, `id`, `index`). A non-numeric column is an error; name the numeric columns here to leave it out. A name absent from the file, or a sample-id alias, is an error."""
    sample_id_column: str
    """Shared sample id column across all inputs."""
    sample_set_id: str
    """Sample-set identifier for the analyzed cohort."""
    block_size: int
    """Predictor columns streamed per block (memory bound)."""
    min_samples: int | None
    """Minimum per-pair complete-case cohort size; smaller pairs emit an error row."""
    normalize_predictors: bool
    """z-score quantitative predictor columns (default on). Binary columns are never z-scored."""
    normalize_responses: bool
    """z-score quantitative response columns (default on). Only this axis puts `beta` in SD units."""
    logistic_ols_fallback: bool
    """Fall back to OLS on the 0/1 response when logistic IRLS fails (default on)."""
    covariate_preflight_auto_remediate: bool
    """Screen the covariate design per response column and drop the columns that make it unfittable (a covariate level seen once, rank deficiency, and separation for a binary response) instead of failing every pair with `singular_design`. Default off → no screening, behavior unchanged."""
    allow_missing_covariates: bool
    """Allow samples with a missing covariate row or a non-finite used covariate value to be dropped from the analysis cohort. Default: error if any sample in the sample set is incomplete on the used covariates."""
    output_min_p: float | None
    """Smallest p-value to report; tail probabilities below this are reported as this value. Mirrors PLINK 2's `--output-min-p`. Estimates and test statistics are never floored, so the true p-value stays recoverable. Defaults to the smallest normal f64 (~2.225e-308)."""
    correlation_gate_adjusted_p: float | None
    """Preflight gate on the **covariate-adjusted** correlation p: skip the regression for a pair whose adjusted `p >= T`, emitting a `preflight_screened` row that records what declined it. Omitted = term off. Bare flag = 0.10."""
    correlation_gate_unadjusted_p: float | None
    """Preflight gate on the unadjusted Pearson correlation p. Omitted = term off. Bare flag = 0.10."""
    correlation_gate_fisher_p: float | None
    """Preflight gate on the 2x2 Fisher's exact p, for binary-on-binary pairs only. Omitted = term off. Bare flag = 0.10."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """Output write mode."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    resource_profile: bool
    """Sample resident-memory / CPU during the run and record the summary in run metadata (required for perf-vs-baseline comparisons)."""
    resource_profile_interval: float
    """Resource profiling sample interval (seconds)."""
    resource_profile_output_timeseries: str | None
    """Path to write the resource profile time series (parquet)."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[PhenoAssocConfig, PhenoAssocResults]: ...
    def run(self) -> RunHandle[PhenoAssocConfig, PhenoAssocResults]: ...
    def __init__(
        self,
        predictor_data: str,
        response_data: str,
        output: str,
        *,
        covariate_data: str | None = None,
        predictors: list[str] | None = None,
        responses: list[str] | None = None,
        covariates: list[str] | None = None,
        sample_id_column: str = "person_id",
        sample_set_id: str = "all_samples",
        block_size: int = 512,
        min_samples: int | None = None,
        normalize_predictors: bool = True,
        normalize_responses: bool = True,
        logistic_ols_fallback: bool = True,
        covariate_preflight_auto_remediate: bool = False,
        allow_missing_covariates: bool = False,
        output_min_p: float | None = None,
        correlation_gate_adjusted_p: float | None = None,
        correlation_gate_unadjusted_p: float | None = None,
        correlation_gate_fisher_p: float | None = None,
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        resource_profile: bool = False,
        resource_profile_interval: float = 10.0,
        resource_profile_output_timeseries: str | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

def extract_filesystem_spec(path: str) -> _FilesystemSpec:
    """Construct a _FilesystemSpec from an output path string.

    For remote paths (``gs://bucket/prefix``, ``s3://bucket/prefix``):
    - ``scheme = Scheme.Gcs`` or ``Scheme.S3`` per the scheme
    - ``bucket`` = the bucket name
    - ``root_prefix`` = everything after the first ``/``
    - ``client_options = {"connect_timeout": "30s"}``

    For all other paths (treated as local):
    - ``scheme = Scheme.Local``
    - ``bucket = None``
    - ``root_prefix`` = the path as given
    - ``client_options = {}``

    Args:
        path: An output directory path string.

    Returns:
        A _FilesystemSpec describing the storage backend.
    """
    ...

def run_gwas_conditional(config: GwasConditionalConfig) -> str:
    """Execute stepwise conditional GWAS analysis and return the run ID.

    Runs region-scoped GWAS in rounds, selecting the lead variant each round
    and conditioning on it (cumulatively) in the next round, until the lead
    p-value exceeds the stop threshold or the maximum number of rounds is
    reached. Writes a per-region summary of independent leads.

    ``base.output_path`` may be a local directory, ``s3://...``, or
    ``gs://...``; every artifact is written through the shared storage backend.

    Args:
        config: A GwasConditionalConfig instance specifying the base GWAS
            parameters, region definition, and stepwise controls.

    Returns:
        The run ID string on success.

    Raises:
        EmpiroarError: If the analysis fails.
    """
    ...

def run_gwas_conditional_loci(config: GwasConditionalLociConfig) -> tuple[str, str]:
    """Execute genome-wide stepwise conditional loci analysis.

    Discovers independent association loci from an existing GWAS Parquet output
    (per chromosome, for one sample-set/phenotype target), then runs the
    stepwise-conditional decomposition inside each locus.

    All artifacts land under a per-run root
    ``<output>/conditional_loci/{label}_{phenotype}_{sample_set}_{run_id}/``:

    - ``per_round/sample_set_id=<id>/condition_num=<n>/part-*.parquet`` — the
      hive-partitioned per-round region statistics for every executed round
      (keyed inside by the ``locus_id`` column).
    - ``summary/sample_set_id=<id>/part-00000000.parquet`` — the trimmed
      independent-lead summary for all loci (keyed by ``locus_id``).

    The run-metadata JSONL envelope (full locus catalog, per-locus independent
    lead set, round count, stop reason, and residual p-value) is written
    separately at ``<output>/conditional_loci/metadata/``.

    ``base.output_path`` may be a local directory, ``s3://...``, or
    ``gs://...``; every artifact is written through the shared storage backend.
    ``gwas_output`` is resolved independently, so the discovery source and the
    output root may use different schemes.

    Args:
        config: A GwasConditionalLociConfig instance specifying the base GWAS
            parameters, the discovery source, and the locus-shaping and
            stepwise controls.

    Returns:
        A ``(run_id, run_root)`` tuple: the run ID string and the resolved
        per-run artifact root described above.

    Raises:
        EmpiroarError: If the analysis fails.
    """
    ...

def citation(bibtex: bool = False) -> str:
    """Return the citation for the build that is running.

    The plain form is one sentence naming the author, the software, the
    embedded version, and the commit URL. ``bibtex=True`` returns one
    ``@software`` entry with the same facts. A build with no commit points
    at the repository rather than a commit URL.

    Args:
        bibtex: Return a BibTeX entry instead of one sentence.

    Returns:
        The citation string.
    """
    ...

def run_cli() -> int:
    """Run the empiroar CLI using ``sys.argv`` (same behavior as the ``empiroar`` binary).

    Returns:
        Process exit code (0 on success).
    """
    ...

def variant_qc_results_schema_ipc() -> bytes:
    """Return the variant-qc results Arrow schema as an IPC stream."""
    ...

def run_metadata_file_names(run_id: str) -> dict[str, str]:
    """Sidecar file names keyed by analysis type."""
    ...

def ld_report_output_root(output: str, partitioned: bool) -> str:
    """Directory owning metadata for an LD report output."""
    ...

def resolve_run_log_location(config: ToolConfig[Any]) -> dict[str, str | bool | None]:
    """Run-log location of a generated config (Rust naming rules)."""
    ...

def sample_qc_results_schema_ipc() -> bytes:
    """Return the sample-qc results Arrow schema as an IPC stream."""
    ...

def multicombo_manifest_schema_ipc() -> bytes:
    """Return the multicombo manifest Arrow schema as an IPC stream."""
    ...

def canonical_chromosome(chrom: str) -> str | None:
    """Canonical chromosome name (``chr1``..``chrM``), or ``None`` if unrecognised.

    Args:
        chrom: Chromosome spelling such as ``"1"``, ``"chr1"``, ``"X"`` or ``"MT"``.
            Exact match: no whitespace trimming and no zero-padded digits.
    """
    ...

def chromosome_sort_key(chrom: str) -> int:
    """Natural-order key: 1..22, X=23, Y=24, M=25, unrecognised=99.

    Args:
        chrom: Chromosome spelling, with or without a ``chr`` prefix.
    """
    ...

def gwas_results_schema_ipc() -> bytes:
    """Return the GWAS results Arrow schema serialized as an IPC stream.

    Reconstruct in Python with::

        import io, pyarrow as pa
        schema = pa.ipc.open_stream(io.BytesIO(gwas_results_schema_ipc())).schema_arrow
    """
    ...

def wgr_schema_ipc() -> bytes:
    """Return the WGR results Arrow schema serialized as an IPC stream.

    Reconstruct in Python with::

        import io, pyarrow as pa
        schema = pa.ipc.open_stream(io.BytesIO(wgr_schema_ipc())).schema_arrow
    """
    ...

def translate_gwas_batch(batch: pyarrow.RecordBatch) -> list[GwasResultRecord]:
    """Translate a GWAS record batch to ``GwasResultRecord`` rows without ``to_pylist()``."""
    ...

def translate_wgr_batch(batch: pyarrow.RecordBatch) -> list[WgrResultRecord]:
    """Translate a WGR record batch to ``WgrResultRecord`` rows without ``to_pylist()``."""
    ...

def translate_meta_batch(batch: pyarrow.RecordBatch) -> list[MetaResultRecord]:
    """Translate a meta record batch to ``MetaResultRecord`` rows without ``to_pylist()``."""
    ...

def meta_results_schema_ipc() -> bytes:
    """Return the meta-analysis results Arrow schema serialized as an IPC stream."""
    ...

def ld_pairs_schema_ipc() -> bytes:
    """Return the window LD report (pairs) Arrow schema serialized as an IPC stream.

    Exposes the superset schema (``variant1, variant2, r2, dprime``); ``dprime``
    is only populated for ``metrics="r2,dprime"`` runs.
    """
    ...

def ld_clump_schema_ipc() -> bytes:
    """Return the LD clump results Arrow schema serialized as an IPC stream."""
    ...

def translate_ld_pair_batch(batch: pyarrow.RecordBatch) -> list[LdPairRecord]:
    """Translate a window LD report batch to ``LdPairRecord`` rows."""
    ...

def translate_ld_clump_batch(batch: pyarrow.RecordBatch) -> list[LdClumpRecord]:
    """Translate an LD clump batch to ``LdClumpRecord`` rows."""
    ...

def mr_results_schema_ipc() -> bytes:
    """Return the ``mr_results`` Arrow schema serialized as an IPC stream."""
    ...

def mr_instruments_results_schema_ipc() -> bytes:
    """Return the ``mr_instruments`` Arrow schema serialized as an IPC stream."""
    ...

def finemap_susiex_schema_ipc(table: str) -> bytes:
    """Return one ``finemap-susiex`` table's Arrow schema as an IPC stream."""
    ...

def translate_mr_batch(batch: pyarrow.RecordBatch) -> list[MrResultRecord]:
    """Translate an ``mr_results`` batch to ``MrResultRecord`` rows."""
    ...

def translate_mr_instruments_batch(
    batch: pyarrow.RecordBatch,
) -> list[MrInstrumentRecord]:
    """Translate an ``mr_instruments`` batch to ``MrInstrumentRecord`` rows."""
    ...

def pheno_assoc_results_schema_ipc() -> bytes:
    """Return the pheno-assoc results Arrow schema serialized as an IPC stream."""
    ...

def translate_pheno_assoc_batch(
    batch: pyarrow.RecordBatch,
) -> list[PhenoAssocResultRecord]:
    """Translate a pheno-assoc batch to ``PhenoAssocResultRecord`` rows."""
    ...

class GwasFilterConfig:
    gwas_results: str
    """Root of an empiroar GWAS tree (`sample_set_id=*/phenotype_id=*/chrom=*`) or meta tree (`phenotype_id=*/chrom=*`). The first Hive level decides. A local path, `s3://`, or `gs://`."""
    output: str
    """Output root for the rewritten tree and its `metadata/` sidecar. A local path, `s3://`, or `gs://`."""
    p_threshold: float
    """Keep rows whose headline p-value is non-null and at most this value."""
    phenotypes: str | None
    """Comma-separated phenotype ids to read. Omit this and `--phenotype-list` to scan every phenotype partition."""
    phenotype_list: str | None
    """File of phenotype ids, one per line. Combined with `--phenotypes`. Omit both to scan every phenotype partition."""
    sample_set_id: str | None
    """Comma-separated sample-set ids to read. Omit to scan every sample set. A meta tree has no sample-set partition, so setting this is an error."""
    chromosomes: str | None
    """Comma-separated chromosomes to read. Omit to scan every chromosome."""
    where_expr: str | None
    """Comparison grammar, not a Polars expression: `column <op> literal` (`= != < <= > >=`; numbers, quoted strings, true, false), `column is null`, `column is not null`, joined by `and` / `or`, with parentheses. `pl.col`, method calls, `is_in`, and `= null` are rejected before any file opens."""
    partition_by: str
    """Comma-separated Hive path columns, in the order given. A GWAS tree accepts `sample_set_id`, `phenotype_id`, and `chrom`. A meta tree accepts `phenotype_id` and `chrom`."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """Output write mode."""
    mac_min: int
    """MAC bound written onto `passes_mac` (`mac >=` this value). Does not drop rows."""
    mcc_min: int
    """Cell-count bound written onto `passes_mcc` (`min_cell_count >` this value)."""
    hit_thresholds: str | None
    """Comma-separated extra p-value bounds counted in the funnel after the MAC flag."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[GwasFilterConfig, None]: ...
    def run(self) -> RunHandle[GwasFilterConfig, None]: ...
    def __init__(
        self,
        gwas_results: str,
        output: str,
        p_threshold: float,
        *,
        phenotypes: str | None = None,
        phenotype_list: str | None = None,
        sample_set_id: str | None = None,
        chromosomes: str | None = None,
        where_expr: str | None = None,
        partition_by: str = "phenotype_id",
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        mac_min: int = 20,
        mcc_min: int = 10,
        hit_thresholds: str | None = None,
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class HailFilterConfig:
    hail_tables: str
    """Storage URI, comma-separated URIs, or a last-segment glob of `.ht` directories. `{sample_set_id}`, `{callset}`, and `{phenotype_id}` are substituted from the matching flags before any table is opened. Empiroar does not insert a path segment the template left out. `**`, an unknown `{token}`, and an unclosed `{` are rejected."""
    output: str
    """Output root for the rewritten parquet tree and its `metadata/` sidecar."""
    p_threshold: float
    """Keep rows whose Hail `Pvalue` is non-null and at most this value."""
    sample_set_id: list[str] | None
    """Sample-set labels substituted for `{sample_set_id}`."""
    callset: str | None
    """Callset label substituted for `{callset}`."""
    phenotype_id: list[str] | None
    """Phenotype ids substituted for `{phenotype_id}`."""
    chromosomes: str | None
    """Comma-separated chromosomes to read. Omit to scan every chromosome."""
    where_expr: str | None
    """Comparison grammar, not a Polars expression: `column <op> literal` (`= != < <= > >=`; numbers, quoted strings, true, false), `column is null`, `column is not null`, joined by `and` / `or`, with parentheses. `pl.col`, method calls, `is_in`, and `= null` are rejected before any file opens."""
    gwas_results: str | None
    """Filtered empiroar GWAS tree (`sample_set_id=*/phenotype_id=*/chrom=*`) or meta tree (`phenotype_id=*/chrom=*`). A row whose phenotype and variant id are in this tree is kept even when `Pvalue` is missing or above `--p-threshold`. Omit to keep the p-value rule only. A local path, `s3://`, or `gs://`."""
    gwas_sample_set: str | None
    """Sample-set directory to open under `--gwas-results`."""
    partition_by: str
    """Comma-separated Hive path columns, a subset of `sample_set_id,callset,phenotype_id,chrom`, in the order given."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """Output write mode."""
    mac_min: int
    """MAC bound written onto `passes_mac` (`mac >=` this value). Does not drop rows."""
    hit_thresholds: str | None
    """Comma-separated extra p-value bounds counted in the funnel after the MAC flag."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[HailFilterConfig, None]: ...
    def run(self) -> RunHandle[HailFilterConfig, None]: ...
    def __init__(
        self,
        hail_tables: str,
        output: str,
        p_threshold: float,
        *,
        sample_set_id: list[str] | None = None,
        callset: str | None = None,
        phenotype_id: list[str] | None = None,
        chromosomes: str | None = None,
        where_expr: str | None = None,
        gwas_results: str | None = None,
        gwas_sample_set: str | None = None,
        partition_by: str = "phenotype_id",
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        mac_min: int = 20,
        hit_thresholds: str | None = None,
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class FinemapSusiexConfig:
    gwas_output: str
    """Root of an empiroar GWAS output tree (`sample_set_id=*/phenotype_id=*/chrom=*`)."""
    phenotype: str
    """Phenotype id to fine-map."""
    genetic_data: str
    """Roar dataset the GWAS ran on. LD is computed in-sample from it."""
    sample_set_config: str | None
    """JSONL sample-set config, the same file the GWAS used. Omit this and `--sample-set` to fine-map one implicit `all_samples` set."""
    sample_set: dict[str, str] | None
    """Repeatable cohort file `NAME=PATH` (FAM or one id per line). Each set is one ancestry: its GWAS rows and its LD panel."""
    region: list[str]
    """Repeatable region `CHROM:START-END`, 1-based and inclusive."""
    region_file: str | None
    """File of regions, one per line: `CHROM:START-END` or tab-delimited `CHROM START END` (1-based, inclusive; extra columns, `#` comments and a header row are ignored). Combined with `--region`. Results are written in this order; `--region-concurrency` regions are fitted at once."""
    output: str
    """Output root for the credible-set tables and the `metadata/` sidecar."""
    n_sig: int
    """Number of single effects L. Ignored under `--mult-step`, as in SuSiEx."""
    level: float
    """Credible-set coverage."""
    min_purity: float
    """Drop credible sets whose purity (largest per-ancestry minimum |r|) is below this."""
    pval_thresh: float
    """Drop credible sets whose smallest member p-value is above this in every ancestry."""
    max_iter: int
    """Iteration limit per fit. A fit that reaches it is reported, not written."""
    tol: float
    """ELBO convergence tolerance."""
    mult_step: bool
    """SuSiEx's adaptive L schedule. Fits L = 5. If that converges with all five effects kept, restarts at L = 10; otherwise steps down from L = 4. A non-converged restart continues down through L = 5. `--n-sig` is ignored."""
    maf: float
    """Per-ancestry minor-allele frequency floor, from the LD panel."""
    zscore_source: Literal["beta-se", "signed-p"]
    """z-score per row: `beta-se` (beta / se) or `signed-p` (the p-value's normal quantile with beta's sign). The two agree except on Fisher's exact rows."""
    sample_size: Literal["max", "effective"]
    """The single N per ancestry: `max` (largest row `n`) or `effective` (largest `4 / (1/cases + 1/controls)` for binary traits)."""
    low_case_emac: float
    """Binary traits: estimated case minor-allele count (case EMAC, `2 * n_cases * MAF`) under which a variant is counted in the low-count warning. Not the GWAS `min_cell_count`. Does not filter."""
    max_region_variants: int
    """Refuse a region whose model has more variants than this, counted after `--maf`: those in some sample set's panel with GWAS rows there."""
    region_concurrency: int
    """Regions loaded and fitted at once; they share `--threads`. Does not change results. Peak memory grows with it: each region in flight holds one dense LD matrix per sample set."""
    export_susiex_inputs: str | None
    """Also write each region's inputs in the SuSiEx binary's precomputed-LD format under this directory, for running the reference on them."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """Output write mode."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[FinemapSusiexConfig, SusiexResults]: ...
    def run(self) -> RunHandle[FinemapSusiexConfig, SusiexResults]: ...
    def __init__(
        self,
        gwas_output: str,
        phenotype: str,
        genetic_data: str,
        output: str,
        *,
        sample_set_config: str | None = None,
        sample_set: dict[str, str] | None = None,
        region: list[str] = [],
        region_file: str | None = None,
        n_sig: int = 5,
        level: float = 0.95,
        min_purity: float = 0.5,
        pval_thresh: float = 1e-5,
        max_iter: int = 100,
        tol: float = 1e-4,
        mult_step: bool = False,
        maf: float = 0.005,
        zscore_source: Literal["beta-se", "signed-p"] = "beta-se",
        sample_size: Literal["max", "effective"] = "max",
        low_case_emac: float = 10.0,
        max_region_variants: int = 20000,
        region_concurrency: int = 4,
        export_susiex_inputs: str | None = None,
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

class MulticomboConfig:
    input: str
    """Source roar genotype dataset (directory with metadata.json)."""
    combos: str
    """Combo definitions: JSONL, one `{"type": "multicombo", ...}` object per line. Variants are `chr:pos:ref:alt`; `1` and `chr1` both match."""
    output: str
    """Destination directory for the composite roar output. The per-combo manifest is written to `{output}/_empiroar/multicombo_manifest.parquet`."""
    missing_policy: Literal["null-if-ambiguous", "default-if-any-missing"]
    """How a missing call at a referenced variant affects a sample's value."""
    no_allele_swap_remap: bool
    """Count a variant the input stores with REF and ALT swapped (`chr:pos:ALT:REF`) as absent, skipping its combos. By default such a row is matched and its calls are mirrored (k becomes 2 - k), except at a split multiallelic site (another id at the same chr:pos), where the combo is skipped as `multiallelic_swap`. With this flag such a term is absent like any other swapped row."""
    block_size: int
    """Target variants per decode block (streaming granularity). 0 uses the default."""
    write_mode: Literal["error-if-exists", "overwrite", "append-skip-existing"]
    """Output write mode. Multicombo supports `error-if-exists` (default), which refuses an existing output dataset before any input is read, and `overwrite`, which replaces the dataset and its manifest whole. `append-skip-existing` is refused: a multicombo dataset has no unit to skip."""
    run_id: str | None
    """Filesystem-safe run id (`[A-Za-z0-9._-]`, at most 128 bytes, no leading `-` or `.`). Names the run log and, where the tool writes one, the run record. Default is a UUID v4. Where the tool writes a run record, a repeated id under `--write-mode error-if-exists` fails before any work."""
    description: str | None
    """Operator description, stored on the run record where the tool writes one. A tool that writes a dataset catalog also stores it there."""
    tags: list[str] | None
    """Comma-separated free-form tags, stored on the run record where the tool writes one."""
    threads: int | None
    log: str | None
    no_log: bool
    quiet: bool
    input_provenance: dict[str, InputRef]

    @classmethod
    def tool(cls) -> Tool[MulticomboConfig, RoarDataset]: ...
    def run(self) -> RunHandle[MulticomboConfig, RoarDataset]: ...
    def __init__(
        self,
        input: str | RoarDataset,
        combos: str,
        output: str,
        *,
        missing_policy: Literal[
            "null-if-ambiguous", "default-if-any-missing"
        ] = "null-if-ambiguous",
        no_allele_swap_remap: bool = False,
        block_size: int = 5000,
        write_mode: Literal[
            "error-if-exists", "overwrite", "append-skip-existing"
        ] = "error-if-exists",
        run_id: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        threads: int | None = None,
        log: str | None = None,
        no_log: bool = False,
        quiet: bool = False,
        input_provenance: Mapping[str, InputRef] | None = None,
    ) -> None: ...
    def to_cli_tokens(self) -> list[str]: ...
    def to_cli_str(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def explicit_parameters(self) -> set[str]: ...
    def parameter_report(self) -> list[dict[str, Any]]: ...
    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]: ...
    def __getstate__(self) -> None: ...
    def __reduce_ex__(
        self, protocol: SupportsIndex
    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...
    def __setstate__(self, state: set[str]) -> None: ...

# @generated settings-stubs begin (source: GENERATED_SETTINGS_STUBS in xtask/src/main.rs)
# The typed process-settings surface: the hand-written
# PyO3 view, the narrow inspect/configure functions, and the get_logger
# level query, exposed to Python through the wrapper module
# ``empiroar.core.settings``. Unlike the config projections above, these are
# not clap-derived, so the stub text is one fixed generator-owned block
# rather than rendered from ``args.rs``.

class ProcessSettingsError(EmpiroarError):
    """Raised when process settings resolve or apply incorrectly.

    Covers the settings-shaped failures of the typed surface:
    an invalid typed explicit input, a missing or invalid selected settings
    document, an invalid typed environment value, an alias conflict, and
    every typed logging initialization failure raised by the typed run
    preflight (``config.run()``) — an unopenable or remote (URI) log
    file, an unmappable ``EMPIROAR_LOG_LEVEL=NOTSET``, and a later request
    conflicting with the process configuration already applied (refused by
    name). Never a process exit.
    """

class SourcedValue:
    """One resolved process-settings value plus its provenance label.

    ``value`` is the effective value (``int`` count, ``str`` level or policy
    spelling, or ``None`` for an unset ``logging.file``); ``source`` is the
    provenance grammar string: ``"explicit"``, ``"env(NAME)"``,
    ``"yaml(path, key)"``, ``"default"``, or ``"derived"``.
    """

    @property
    def value(self) -> int | str | None:
        """The effective value."""
    @property
    def source(self) -> str:
        """Where the value came from, in the provenance grammar."""

class RuntimeSettings:
    """The resolved ``runtime`` section of a process settings snapshot."""

    @property
    def threads(self) -> SourcedValue:
        """Effective ``runtime.threads`` and its source."""
    @property
    def storage_workers(self) -> SourcedValue:
        """Effective ``runtime.storage_workers`` and its source.

        The only ``derived`` field: ``max(1, effective threads)`` by default.
        """

class BlasSettings:
    """The resolved ``blas`` policy section of a process settings snapshot.

    The value is the policy — ``"auto"`` or an explicit count — not a backend
    promise; application and verification belong to the BLAS resource owner.
    """

    @property
    def threads(self) -> SourcedValue:
        """Effective ``blas.threads`` and its source."""

class LoggingSettings:
    """The resolved ``logging`` section of a process settings snapshot."""

    @property
    def level(self) -> SourcedValue:
        """Unified ``logging.level`` and source, using normalized spelling."""
    @property
    def format(self) -> SourcedValue:
        """Effective ``logging.format`` (``"plain"``/``"json"``) and source."""
    @property
    def target(self) -> SourcedValue:
        """Effective ``logging.target`` (``"stderr"``/``"stdout"``) and source."""
    @property
    def file(self) -> SourcedValue:
        """Effective ``logging.file`` and its source; ``None`` means unset."""

class ProcessSettings:
    """The immutable typed view of one resolved process settings snapshot.

    Built by :func:`inspect_process_settings` and
    :func:`configure_process_settings`; every field carries its effective
    value and source, including the ``"auto"`` BLAS policy and an unset
    ``logging.file``. :meth:`to_dict` renders the exact stable JSON the
    ``empiroar --show-effective-settings`` CLI prints.
    """

    @property
    def quiet(self) -> bool:
        """Echo of the resolution profile that shaped defaults and fallbacks."""
    @property
    def runtime(self) -> RuntimeSettings:
        """The resolved ``runtime`` section."""
    @property
    def blas(self) -> BlasSettings:
        """The resolved ``blas`` policy section."""
    @property
    def logging(self) -> LoggingSettings:
        """The resolved ``logging`` section."""
    def to_dict(self) -> dict[str, Any]:
        """The snapshot as the stable dict the CLI ``--show-effective-settings`` prints."""

def inspect_process_settings(
    *,
    settings_file: str | None = None,
    threads: int | None = None,
    storage_workers: int | None = None,
    blas_threads: int | Literal["auto"] | None = None,
    log_level: str | None = None,
    log_format: str | None = None,
    log_target: str | None = None,
    log_file: str | None = None,
) -> ProcessSettings:
    """Inspect the effective process settings without initializing a resource.

    Resolves the selected ``settings_file`` path plus the typed explicit
    process fields against the captured environment, layered
    ``explicit > env > YAML > default`` through the Rust resolver, and returns
    the immutable snapshot view. A pure query: no logger, Rayon pool,
    storage runtime, or BLAS policy is created, and the selection recorded by
    :func:`configure_process_settings` is neither read nor changed.

    Args:
        settings_file: Explicitly selected settings document (beats
            ``EMPIROAR_SETTINGS_FILE``; empty is an error, never "unset").
        threads: Explicit ``runtime.threads`` override (positive).
        storage_workers: Explicit ``runtime.storage_workers`` override.
        blas_threads: Explicit ``blas.threads`` policy: a positive int or
            the literal ``"auto"``.
        log_level: Unified level, case-insensitive: ``"OFF"``, ``"ERROR"``,
            ``"WARN"``/``"WARNING"``, ``"INFO"``, ``"DEBUG"``, ``"TRACE"``,
            or ``"CRITICAL"``/``"FATAL"``. ``"NOTSET"`` is not a process level.
        log_format: ``"plain"`` or ``"json"``.
        log_target: ``"stderr"`` or ``"stdout"``.
        log_file: Explicit log file path (non-empty, local; a URI is
            refused).

    Returns:
        The resolved snapshot view.

    Raises:
        ProcessSettingsError: Naming the offending input for an empty
            ``settings_file``, a missing or invalid selected document, an
            unknown YAML key, an invalid typed environment value, an alias
            conflict, or an invalid explicit value.
    """
    ...

def configure_process_settings(
    *,
    settings_file: str | None = None,
    threads: int | None = None,
    storage_workers: int | None = None,
    blas_threads: int | Literal["auto"] | None = None,
    log_level: str | None = None,
    log_format: str | None = None,
    log_target: str | None = None,
    log_file: str | None = None,
) -> ProcessSettings:
    """Record the explicit process selection for the typed runs.

    The typed run surface is ``config.run()`` (plus the two
    conditional-GWAS wrappers). Validates the same typed request as
    :func:`inspect_process_settings`
    first (a bad input raises immediately, before anything is recorded),
    records it as the process selection, and returns the resolved view of
    what was recorded. The environment is captured once here, so a later
    ``os.environ`` change cannot leak into the recorded selection; the next
    typed run applies it. Existing process-managed Python loggers update
    immediately; per-logger overrides are preserved. No native resource is
    initialized here, and a
    request conflicting with the process configuration already applied fails
    by name in the run preflight, before work. ``run_cli`` keeps the CLI
    resolution path (argv plus the current environment) and does not consult
    this selection; :func:`inspect_process_settings` is likewise a pure
    query.

    Args: as :func:`inspect_process_settings`.

    Returns:
        The resolved view of the recorded selection.

    Raises:
        ProcessSettingsError: As :func:`inspect_process_settings` — the
            request is validated before anything is recorded.
    """
    ...

def effective_python_log_level() -> str:
    """The Python translation of ``logging.level`` for ``get_logger``.

    Resolves the same request the typed run preflight (``config.run()``)
    would — the recorded process selection when present, otherwise the lazily
    captured environment (including ``EMPIROAR_SETTINGS_FILE``) — and returns
    the translated spelling (``"OFF"``, ``"DEBUG"``, ``"INFO"``, ``"WARNING"``,
    ``"ERROR"``, or ``"CRITICAL"``). ``TRACE`` translates to ``DEBUG``.
    A pure query: no logger, Rayon pool, storage runtime, or BLAS policy is
    initialized. Unrelated process fields are not resolved.

    Raises:
        ValueError: For an invalid or empty ``EMPIROAR_LOG_LEVEL`` value —
            the error ``get_logger`` has always raised for that input.
        ProcessSettingsError: Naming invalid selected YAML. A missing selected
            file is deferred to full inspection or native-run preflight.
    """
    ...

# @generated settings-stubs end
