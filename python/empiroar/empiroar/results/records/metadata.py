"""Typed run-metadata dataclasses (hand-written from OpenAPI specs).

Covers the shared v3 envelope for GWAS, WGR, meta, pheno-assoc, LD, pairwise
MR, PCA, pca-project, GRM, variant-qc, sample-qc, and gwas-conditional.

The LD/MR payload nests (``summary``, ``sample_sets``, ``units``,
``counts``) are the native PyO3 records from ``empiroar.core._empiroar``:
their serde-backed ``from_dict``/``to_dict`` is the single mapping
contract, so this module builds and serializes them through explicit hooks
rather than re-modeling the fields as dataclasses.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Literal, get_args, get_origin, get_type_hints

from empiroar.core._empiroar import (
    LdChromosomeStats,
    LdClumpUnitSummary,
    LdPruneChromosomeStats,
    LdPruneSampleSetSummary,
    LdReportSummary,
    PairwiseMrCounts,
)
from empiroar.core.experimental import experimental

_OMITTED_WHEN_NONE = "omitted_when_none"
_OMITTED_WHEN_EMPTY = "omitted_when_empty"

# The native PyO3 metadata records the envelope annotations name (plus their
# nested chromosome records): an explicit set, not a `hasattr` predicate, so
# the builder hooks below claim exactly the classes whose serde-backed
# ``from_dict``/``to_dict`` they call. Anything else stays a dataclass or a
# raw JSON value.
_NATIVE_RECORDS = (
    LdChromosomeStats,
    LdReportSummary,
    LdPruneChromosomeStats,
    LdPruneSampleSetSummary,
    LdClumpUnitSummary,
    PairwiseMrCounts,
)


BinaryCorrection = Literal["firth", "spa", "none"]
"""``--binary-correction``: the corrections a binary score row may receive."""


def _omitted() -> Any:
    """A field the Rust writer leaves out of the document when it has no
    value (``skip_serializing_if``). ``None`` means absent, so ``to_dict``
    omits it; any other optional field is written as an explicit ``null``."""
    return field(default=None, metadata={_OMITTED_WHEN_NONE: True})


def _omitted_when_empty() -> Any:
    """A sequence the Rust writer leaves out of the document when it is empty
    (``skip_serializing_if = "Vec::is_empty"``). Absent reads as ``()``, and
    ``to_dict`` omits an empty one."""
    return field(default=(), metadata={_OMITTED_WHEN_EMPTY: True})


def _to_dict(obj: object) -> Any:
    if isinstance(obj, _NATIVE_RECORDS):
        # The native records own their serialization: the canonical serde
        # wire shape, detached from the stored engine value.
        return obj.to_dict()
    if is_dataclass(obj) and not isinstance(obj, type):
        rendered: dict[str, object] = {}
        for f in fields(obj):
            value = getattr(obj, f.name)
            if f.name == "parameter_resolution":
                rendered[f.name] = [entry.to_dict() for entry in value]
                continue
            if value is None and f.metadata.get(_OMITTED_WHEN_NONE):
                continue
            if not value and f.metadata.get(_OMITTED_WHEN_EMPTY):
                continue
            rendered[f.name] = _to_dict(value)
        return rendered
    if isinstance(obj, list | tuple):
        return [_to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    return obj


_RESOLUTION_KINDS = frozenset({"parameter", "input"})
_RESOLUTION_ORIGINS = frozenset({"explicit", "default", "derived"})
_RESOLUTION_SOURCES = frozenset({"cli", "python"})


def _require_resolution_string(item: Mapping[str, object], key: str, index: int) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"parameter_resolution[{index}] {key} must be a non-empty string"
        )
    return value


def _validate_parameter_resolution(
    value: object,
) -> tuple[ParameterResolutionEntry, ...]:
    """Reject a resolution array the Rust report builder would not construct.

    The array is the only accepted shape. Each item needs kind, origin, source
    exactly when origin is explicit, and derived_from exactly when origin is
    derived. Names are unique. Every derived parent names another entry.
    """
    if not isinstance(value, list):
        raise ValueError("parameter_resolution must be an array")
    entries: list[ParameterResolutionEntry] = []
    seen: set[str] = set()
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ValueError(f"parameter_resolution[{index}] must be an object")
        name = _require_resolution_string(item, "name", index)
        if name in seen:
            raise ValueError(f"parameter_resolution duplicates name {name!r}")
        seen.add(name)
        kind = _require_resolution_string(item, "kind", index)
        if kind not in _RESOLUTION_KINDS:
            raise ValueError(
                f"parameter_resolution[{index}] kind must be 'parameter' or 'input'"
            )
        if "value" not in item:
            raise ValueError(f"parameter_resolution[{index}] value is required")
        origin = _require_resolution_string(item, "origin", index)
        if origin not in _RESOLUTION_ORIGINS:
            raise ValueError(
                f"parameter_resolution[{index}] origin must be explicit, default, or derived"
            )
        source = item.get("source")
        derived_from = item.get("derived_from")
        if origin == "explicit":
            if not isinstance(source, str) or source not in _RESOLUTION_SOURCES:
                raise ValueError(
                    f"parameter_resolution[{index}] explicit origin requires source cli or python"
                )
            if derived_from is not None:
                raise ValueError(
                    f"parameter_resolution[{index}] explicit origin forbids derived_from"
                )
            parent_names: tuple[str, ...] = ()
            recorded_source: str | None = source
        elif origin == "derived":
            if source is not None:
                raise ValueError(
                    f"parameter_resolution[{index}] derived origin forbids source"
                )
            if not isinstance(derived_from, list) or not derived_from:
                raise ValueError(
                    f"parameter_resolution[{index}] derived origin requires derived_from"
                )
            parent_names = tuple(
                parent if isinstance(parent, str) and parent else _bad_parent(index)
                for parent in derived_from
            )
            recorded_source = None
        else:
            if source is not None or derived_from is not None:
                raise ValueError(
                    f"parameter_resolution[{index}] default origin forbids source and derived_from"
                )
            parent_names = ()
            recorded_source = None
        entries.append(
            ParameterResolutionEntry(
                name=name,
                kind=kind,
                value=item["value"],
                origin=origin,
                source=recorded_source,
                derived_from=parent_names,
            )
        )
    known = {entry.name for entry in entries}
    for entry in entries:
        unknown = [parent for parent in entry.derived_from if parent not in known]
        if unknown:
            raise ValueError(
                f"parameter_resolution entry {entry.name!r} derived_from names unknown "
                f"entries {unknown}"
            )
    if _resolution_has_cycle(entries):
        raise ValueError("parameter_resolution contains a derivation cycle")
    return tuple(entries)


def _resolution_has_cycle(entries: list[ParameterResolutionEntry]) -> bool:
    parents = {entry.name: entry.derived_from for entry in entries}
    state: dict[str, str] = {}

    def visit(name: str) -> bool:
        mark = state.get(name)
        if mark == "active":
            return True
        if mark == "done":
            return False
        state[name] = "active"
        for parent in parents.get(name, ()):
            if visit(parent):
                return True
        state[name] = "done"
        return False

    return any(visit(name) for name in parents)


def _bad_parent(index: int) -> str:
    raise ValueError(
        f"parameter_resolution[{index}] derived_from entries must be non-empty strings"
    )


def _coerce(value: object, annotation: object) -> object:
    if annotation is tuple[ParameterResolutionEntry, ...] or (
        get_origin(annotation) is tuple
        and get_args(annotation)[:1] == (ParameterResolutionEntry,)
    ):
        return _validate_parameter_resolution(value)
    if value is None:
        return None
    origin = get_origin(annotation)
    if origin is Literal:
        allowed = get_args(annotation)
        if value not in allowed:
            raise ValueError(f"{value!r} is not one of {list(allowed)}")
        return value
    if origin is tuple:
        # tuple[T, ...] is (T, Ellipsis). A fixed pair such as
        # tuple[str, LdChromosomeStats] stays a raw sequence for the native
        # record that owns it.
        args = get_args(annotation)
        if len(args) == 2 and args[1] is Ellipsis and isinstance(value, list | tuple):
            return tuple(_coerce(v, args[0]) for v in value)
        return value
    if origin is list:
        (item_type,) = get_args(annotation)
        if not isinstance(value, list):
            return value
        return [_coerce(v, item_type) for v in value]
    if origin is dict:
        key_type, value_type = get_args(annotation)
        if not isinstance(value, Mapping):
            return value
        return {
            _coerce(key, key_type): _coerce(item, value_type)
            for key, item in value.items()
        }
    args = get_args(annotation)
    if args and type(None) in args:
        non_none = [a for a in args if a is not type(None)][0]
        return _coerce(value, non_none)
    # The native records: a mapping builds through the class's serde-backed
    # from_dict (unknown keys ignored, engine defaults applied), and an
    # already-typed instance passes through so a reader can hand the
    # envelope its own records back.
    if annotation in _NATIVE_RECORDS:
        if isinstance(value, _NATIVE_RECORDS):
            return value
        if isinstance(value, Mapping):
            return from_dict(annotation, value)
        return value
    if (
        is_dataclass(annotation)
        and isinstance(annotation, type)
        and isinstance(value, Mapping)
    ):
        return from_dict(annotation, value)
    return value


# Written keys renamed in the variant-QC vocabulary. Readers still accept the
# previous key so a v3 sidecar written before the rename loads. A present new
# key wins. ``to_dict`` writes only the new name.
_RENAMED_FIELD_KEYS: dict[str, str] = {
    "max_missing": "max_missingness",
    "variant_list": "variant_list_filter",
    "variant_list_present": "variant_list_filter_present",
    "variant_list_source": "variant_list_filter_source",
    "variant_list_variant_count": "variant_list_filter_variant_count",
    "rejected_by_max_missing": "rejected_by_max_missingness",
    "min_hwe": "min_hwe_pvalue",
}

# A written field can have more than one legacy key. ``max_missing`` replaced
# both the sample-set ``max_missingness`` key and GRM's ``max_missing_rate``.
_RENAMED_FIELD_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "max_missing": ("max_missingness", "max_missing_rate"),
}


def from_dict(cls: type, raw: Mapping[str, object]) -> object:
    """Create an object from a dictionary. Useful for converting raw JSON or dicts to dataclasses or other typed objects."""
    # The native records (and any class with its own from_dict) own their
    # nested shapes: the engine serde deserializes chromosome rows and pair
    # arrays that the generic field walk cannot express.
    own = getattr(cls, "from_dict", None)
    if own is not None and own is not from_dict:
        return own(raw)
    hints = get_type_hints(cls)
    kwargs: dict[str, object] = {}
    for f in fields(cls):
        if f.name in raw:
            value = raw[f.name]
        else:
            old_keys = _RENAMED_FIELD_KEY_ALIASES.get(
                f.name, (_RENAMED_FIELD_KEYS.get(f.name),)
            )
            old_key = next(
                (key for key in old_keys if key is not None and key in raw),
                None,
            )
            if old_key is None:
                continue
            value = raw[old_key]
        kwargs[f.name] = _coerce(value, hints[f.name])
    return cls(**kwargs)


@dataclass(frozen=True, slots=True)
class MachineInfo:
    os: str
    arch: str
    num_cpus: int
    cpu_info: str
    blas_backend: str
    total_ram_gb: float | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class InputSampleCounts:
    genotype: int
    covariate: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenotypeSampleCounts:
    phenotype_id: str
    non_null_count: int
    n_cases: int | None = _omitted()
    n_controls: int | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GlobalSampleIntersection:
    before_intersection: InputSampleCounts
    per_phenotype: list[PhenotypeSampleCounts]
    intersected_count: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class ParameterResolutionEntry:
    """One resolved parameter or input from the sidecar ``parameter_resolution`` array.

    ``source`` is present exactly when ``origin`` is ``explicit``. ``derived_from``
    is present exactly when ``origin`` is ``derived``. ``to_dict`` omits the
    absent one so a round trip matches the Rust writer.
    """

    name: str
    kind: str
    value: object
    origin: str
    source: str | None = None
    derived_from: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        document: dict[str, object] = {
            "name": self.name,
            "kind": self.kind,
            "value": _to_dict(self.value),
            "origin": self.origin,
        }
        if self.origin == "explicit":
            document["source"] = self.source
        if self.origin == "derived":
            document["derived_from"] = list(self.derived_from)
        return document


@dataclass(frozen=True, slots=True)
class ResourceProfileSummary:
    mem_resident_min_gib: float
    mem_resident_max_gib: float
    mem_resident_mean_gib: float
    cpu_min_pct: float
    cpu_max_pct: float
    cpu_mean_pct: float

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GwasInputs:
    genetic_data_path: str
    phenotype_data_path: str
    output_path: str
    covariate_data_path: str | None = None
    variant_list_sources: tuple[VariantListSourceProvenance, ...] = (
        _omitted_when_empty()
    )

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class CovariateColumnNullCount:
    name: str
    n_null: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class CovariateMissingnessMetadata:
    n_samples_dropped_missing_covariates: int
    n_samples_missing_covariate_row: int
    n_samples_nonfinite_covariate_values: int
    covariate_column_null_counts: list[CovariateColumnNullCount]

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GwasParameters:
    num_threads: int
    block_size: int
    min_cell_count_threshold: int
    firth_threshold: float
    write_mode: str
    chromosomes: list[str]
    consistent_test_type_across_sample_sets: bool
    consistent_test_type_mcc_threshold: int
    consistent_test_type_mac_threshold: int
    consistent_test_type_p_threshold: float
    trait_type: str | None = None
    partition_columns: list[str] | None = None
    covariate_list: list[str] | None = None
    allow_missing_covariates: bool | None = _omitted()
    # ``--allow-missing-loco-offsets``. Absent on a sidecar written before the
    # flag; those runs recorded every missing offset partition as loco_skip.
    allow_missing_loco_offsets: bool | None = _omitted()
    min_case_count: int | None = _omitted()
    min_case_count_overrides: dict[str, int] | None = _omitted()
    min_control_count: int | None = _omitted()
    min_control_count_overrides: dict[str, int] | None = _omitted()
    min_effective_mac_filter: int | None = _omitted()
    max_effective_mac_filter: int | None = _omitted()
    # ``--consistent-test-type-trigger-mcc``. Absent on a sidecar written
    # before the flag; that run's trigger was ``min_cell_count_threshold``.
    consistent_test_type_trigger_mcc: int | None = _omitted()
    spa_enabled: bool = False
    # ``--binary-correction``. Absent on a sidecar written before the flag;
    # read :meth:`applied_binary_correction` rather than this field.
    binary_correction: BinaryCorrection | None = _omitted()
    spa_pthresh: float = 0.05
    # Inclusive sparse-correction Fisher ceilings, shared by SPA and Firth
    # (``--fet-max-mac``, ``--fet-max-emcc``). 0 on either disables the route.
    # Absent on a sidecar written before the inclusive rule.
    fet_max_mac: int | None = _omitted()
    fet_max_emcc: float | None = _omitted()
    # Strict per-correction ceilings a sidecar written before the inclusive
    # rule recorded: Fisher replaced the correction only when MAC < ``*_mac``
    # and expected min cell < ``*_emcc``. Absent on newer sidecars.
    spa_fisher_below_mac: int | None = _omitted()
    spa_fisher_below_emcc: int | None = _omitted()
    firth_fisher_below_mac: int | None = _omitted()
    firth_fisher_below_emcc: int | None = _omitted()
    output_columns: list[str] | None = _omitted()
    # An absent field deserializes as the curvature token. A new document
    # writes ``"lrt"``: ``|beta| / sqrt(chi_square)`` when chi-square is above
    # ``1e-8`` and that width is a positive finite float32. At or below that
    # floor the row stays when the curvature standard error is positive and
    # finite. An inversion above the floor that is not a positive finite
    # float32 is a non-convergence: no Firth headline and no standard error.
    # A non-finite curvature standard error is a non-convergence.
    firth_se: str = "wald"
    # Carrier count (hets + alternate homozygotes, not MAC) at or above which
    # a binary phenotype-major task was one variant. One phenotype in the
    # block counted carriers in that phenotype's cohort. Two or more shared
    # the block mask. Absent means the sidecar predates the carrier-count
    # planner, which sliced each block uniformly and isolated no variant. A
    # new run records 1000 when the flag is omitted; the live flag default
    # lives on GwasConfig / the CLI.
    common_carrier_threshold: int | None = _omitted()
    # Complete-sample floor for a quantitative pair, and the LOCO coverage
    # floor for binary and quantitative pairs. Writers always emit it.
    # Absent means the document predates the field: that GWAS used a
    # hardcoded floor of 10.
    min_qt_samples: int | None = _omitted()

    def applied_binary_correction(self) -> BinaryCorrection:
        """The corrections this run applied to binary score rows.

        A quantitative run applied none. A sidecar written before
        ``--binary-correction`` applied SPA when ``spa_enabled`` and otherwise
        Firth when ``firth_threshold > 0``; never both.
        """
        if (self.trait_type or "").lower() in ("quantitative", "qt"):
            return "none"
        if self.binary_correction is not None:
            return self.binary_correction
        if self.spa_enabled:
            return "spa"
        return "firth" if self.firth_threshold > 0 else "none"

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class ResolvedGwasStrategy:
    """Statistical path a GWAS run resolved before work started.

    Absent on a sidecar written before this field. The startup log is a
    rendering of the same facts.
    """

    routing: str
    correction: str
    spa: str
    fisher_companion: str
    null_model_offsets: str
    inline_meta: str
    consistent_test_type: str
    firth_fallback_enabled: bool
    meta_enabled: bool
    loco_configured: bool
    inert_parameters: list[str]
    trait_type: str | None = None
    # Ordered binary test steps; absent for quantitative runs and older sidecars.
    binary_test_plan: tuple[str, ...] = _omitted_when_empty()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenotypeTiming:
    """One phenotype's summed chunk worker time inside one sample set.

    ``chunk_worker_seconds`` is the sum of per-task elapsed seconds over the
    binary phenotype-major scoring tasks across workers. It is neither CPU
    time nor wall time: each task's elapsed time includes preemption, lock
    waits, and page faults, and a phenotype that occupied every worker
    reports about ``num_threads`` times its wall time. Quantitative
    phenotypes, null-model fitting, and bundle construction are not
    included. Values above 1e12 are not written.
    """

    phenotype_id: str
    chunk_worker_seconds: float

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class FisherRouteCounts:
    """``n_fisher_exact`` split by the rule that chose Fisher's exact test.

    The fields sum to ``n_fisher_exact``.
    """

    few_samples: int
    called_cell: int
    sparse_correction: int
    failed_fit: int
    no_null_model: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class RegressionStatistics:
    n_score_tests: int
    n_firth_regressions: int
    n_fisher_exact: int
    n_linear_regressions: int
    processing_time_seconds: float
    n_spa_tests: int = 0
    # Absent on a sidecar written before the split.
    n_fisher_exact_by_route: FisherRouteCounts | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenotypeRegressionStats:
    """One phenotype's rows inside one sample set, by terminal regression type.

    ``results_count`` includes rows whose regression type has no counter here,
    so the counters can sum to less than it.
    """

    phenotype_id: str
    results_count: int
    n_score_tests: int
    n_spa_tests: int
    n_firth_regressions: int
    n_fisher_exact: int
    n_fisher_exact_by_route: FisherRouteCounts
    n_linear_regressions: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class SampleSetMetadata:
    sample_set_id: str
    sample_count: int
    intersected_sample_count: int
    phenotype_sample_counts: list[PhenotypeSampleCounts]
    results_count: int
    results_file_count: int
    output_partition_root: str
    loco_used: bool
    file_sample_count: int | None = _omitted()
    sample_set_source_path: str | None = None
    loco_root_resolved_path: str | None = None
    regression_stats: RegressionStatistics | None = _omitted()
    phenotype_timings: list[PhenotypeTiming] | None = _omitted()
    # Absent when the sample set wrote no rows, and on an older sidecar.
    phenotype_stats: list[PhenotypeRegressionStats] | None = _omitted()
    covariate_missingness: CovariateMissingnessMetadata | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class ErrorTotals:
    """Aggregate counters on a shared ``ErrorSummary``.

    Mirrors ``empiroar_runtime::run_errors::ErrorTotals``. Per-kind maps default
    to empty so a sidecar that omits them still parses.
    """

    n_rows_with_exceptions: int
    work_units_planned: int
    work_units_with_results: int
    work_units_with_exceptions: int
    work_units_with_failures: int
    work_units_with_diagnostics: int
    exceptions_per_kind: dict[str, int] | None = None
    failures_per_kind: dict[str, int] | None = None
    diagnostics_per_kind: dict[str, int] | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class ErrorRecord:
    """One disposition-bucketed record.

    ``work_unit`` is the operation's identity object (GWAS adds ``chromosome``;
    WGR is sample set plus phenotype). ``kind`` is the snake_case serde name.
    ``payload`` is the internally tagged object Rust writes, or ``None`` when
    the flat payload was omitted.
    """

    work_unit: dict[str, object]
    kind: str
    n_rows: int | None = _omitted()
    example_detail: str | None = _omitted()
    payload: dict[str, object] | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class ErrorSummary:
    """Shared run-level error report Rust writes as ``error_summary``.

    ``failures`` is the disposition array a failed WGR phenotype lands in.
    Empty arrays are omitted on the wire, so each list defaults to ``None``.
    """

    totals: ErrorTotals
    exceptions: list[ErrorRecord] | None = _omitted()
    failures: list[ErrorRecord] | None = _omitted()
    diagnostics: list[ErrorRecord] | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class VariantQcThresholdsMetadata:
    variant_list_present: bool
    min_mac: int | None = _omitted()
    max_mac: int | None = _omitted()
    min_maf: float | None = _omitted()
    max_maf: float | None = _omitted()
    max_missing: float | None = _omitted()
    variant_list_source: str | None = _omitted()
    variant_list_variant_count: int | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class VariantQcFilterStatsMetadata:
    total_input: int
    passed: int
    rejected_by_min_mac: int
    rejected_by_max_mac: int
    rejected_by_min_maf: int
    rejected_by_max_maf: int
    rejected_by_max_missing: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class SampleSetVariantQcMetadata:
    sample_set_id: str
    configured_thresholds: VariantQcThresholdsMetadata
    stats: VariantQcFilterStatsMetadata | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class RowEffectiveMacFilterStatsMetadata:
    sample_set_id: str
    dropped_below_min: int
    dropped_above_max: int
    total_dropped: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class VariantFilteringMetadata:
    variant_qc_active: bool
    variants_considered_count: int
    global_target_variants_present: bool
    global_target_variants_count: int | None = _omitted()
    sample_set_qc: list[SampleSetVariantQcMetadata] | None = _omitted()
    row_effective_mac_filter: list[RowEffectiveMacFilterStatsMetadata] | None = (
        _omitted()
    )

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class CovariatePreflightRemediation:
    sample_set_id: str
    phenotype_id: str
    outcome: str
    failure_kind: str
    dropped_covariates: list[str] | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class CovariatePreflightMetadata:
    auto_remediate: bool
    remediations: list[CovariatePreflightRemediation] | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GatedSampleSet:
    """An ancestry whose every requested binary phenotype was declined.

    Absent from a document when no ancestry was fully gated. The per-pair
    diagnostics stay under ``error_summary.diagnostics``.
    """

    sample_set_id: str
    n_pairs: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


SliceWidthSource = Literal["explicit", "budget", "auto"]
"""What chose a GWAS run's phenotype slice width: ``--phenotype-batch-size``,
``--memory-budget`` with a size, or ``--memory-budget auto``."""

_BUDGET_ESTIMATE_FIELDS = (
    "budget_bytes",
    "baseline_bytes",
    "per_phenotype_bytes",
    "availability_pass_bytes",
)


@dataclass(frozen=True, slots=True)
class SchedulingEstimate:
    """The width a run chose before its scan, and what chose it.

    ``width`` is the ``--phenotype-batch-size`` value or the widest slice the
    budget fits over every resolved phenotype, not clamped to what a resume
    has left. Only a budget carries an estimate: the four byte fields are set
    exactly when ``source`` is ``budget`` or ``auto``. They include the
    allocator factor. The estimated scan peak at ``width`` is exactly
    ``baseline_bytes + width * per_phenotype_bytes``, and the run's estimated
    peak is the larger of that and ``availability_pass_bytes``.
    """

    source: SliceWidthSource
    width: int
    budget_bytes: int | None = _omitted()
    baseline_bytes: int | None = _omitted()
    per_phenotype_bytes: int | None = _omitted()
    availability_pass_bytes: int | None = _omitted()

    def __post_init__(self) -> None:
        present = [
            name for name in _BUDGET_ESTIMATE_FIELDS if getattr(self, name) is not None
        ]
        if self.source == "explicit" and present:
            raise ValueError(f"an explicit width has no budget estimate: {present}")
        if self.source != "explicit" and len(present) != len(_BUDGET_ESTIMATE_FIELDS):
            missing = sorted(set(_BUDGET_ESTIMATE_FIELDS) - set(present))
            raise ValueError(f"a {self.source} width needs its estimate: {missing}")

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class SchedulingExecuted:
    """The slices a completed scan ran over the phenotypes with work.

    ``width`` is the chosen width clamped to those phenotypes.
    ``genotype_passes`` counts the slices that decoded a genotype block, and
    can be below ``slice_count``.
    """

    width: int
    slice_count: int
    genotype_passes: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class SchedulingObserved:
    """What ``--resource-profile`` sampled, from the end of setup (inputs
    opened, phenotype availability read, existing partitions checked) through
    the scan, compaction and inline meta replay; the availability pass is not
    sampled.

    Present only beside ``executed``, with ``--resource-profile``.
    ``peak_rss_bytes`` is
    ``resource_profile.mem_resident_max_gib`` in bytes: the largest sampled
    resident set, a lower bound on the true peak in that window.
    """

    peak_rss_bytes: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class SchedulingMetadata:
    """How a GWAS run scheduled its phenotype slices.

    Absent exactly when neither ``--phenotype-batch-size`` nor
    ``--memory-budget`` was given. ``estimated`` is always present otherwise,
    including on a failed run (except a budget that failed before it was
    decided); ``executed`` only after a completed scan; ``observed`` only
    beside ``executed``, with ``--resource-profile``.
    """

    estimated: SchedulingEstimate
    executed: SchedulingExecuted | None = _omitted()
    observed: SchedulingObserved | None = _omitted()

    def __post_init__(self) -> None:
        if self.observed is not None and self.executed is None:
            raise ValueError("an observed peak needs the executed slices it sampled")

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GwasAnalysisMetadata:
    global_sample_intersection: GlobalSampleIntersection
    inputs: GwasInputs
    parameters: GwasParameters
    total_results_count: int
    variants_processed_count: int
    phenotype_ids_processed: list[str]
    sample_set_ids: list[str]
    results_file_count: int
    sample_sets: list[SampleSetMetadata]
    error_summary: ErrorSummary | None = None
    gated_sample_sets: list[GatedSampleSet] | None = _omitted()
    dropped_covariates: list[str] | None = _omitted()
    variant_filtering: VariantFilteringMetadata | None = _omitted()
    covariate_preflight: CovariatePreflightMetadata | None = _omitted()
    effect_allele_orientation: str | None = None
    resolved_strategy: ResolvedGwasStrategy | None = _omitted()
    scheduling: SchedulingMetadata | None = _omitted()
    # Written only on a failed run.
    error_message: str | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GwasRunMetadata:
    run_id: str
    created_at: str
    duration_seconds: float
    tool_version: str
    git_commit_hash: str
    machine_info: MachineInfo
    analysis_type: str
    output_root: str
    tags: list[str]
    analysis_specific: GwasAnalysisMetadata
    metadata_schema_version: int = 3
    parameter_resolution: tuple[ParameterResolutionEntry, ...] = ()
    status: str = "ok"
    resource_profile: ResourceProfileSummary | None = _omitted()
    description: str | None = _omitted()
    notes: str | None = _omitted()
    error_totals: object | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenotypeCohorts:
    """How many of a meta run's cohorts contributed to one phenotype.

    A cohort contributed when one of its rows passed the per-row gates for a
    variant of the phenotype, counted before the ``min_cohorts`` gate.
    """

    phenotype_id: str
    n_cohorts_contributing: int
    cohorts_missing: list[str]

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class MetaAnalysisMetadata:
    cohorts: list[str]
    aggregator: str
    # A value of 1 emits a row from one usable contribution. 0 is rejected.
    min_cohorts: int
    require_all_cohorts: bool
    n_meta_records: int
    n_variants_skipped_min_cohorts: int
    n_variants_dropped_bad_se: int
    n_dropped_duplicate_cohort: int | None = None
    n_duplicate_cohort_divergent: int | None = None
    n_dropped_no_usable_se: int | None = None
    n_dropped_saturated_fisher_exact: int | None = None
    n_dropped_null_headline: int | None = None
    # An omitted sidecar predates the field. Readers fill ``lrt_recomputed``
    # so the document opens. That fill is not a record of the width the
    # historical pool used; the GWAS sidecar token is that record.
    firth_se_policy: str = "lrt_recomputed"
    min_cohort_mcc: int = 5
    n_excluded_low_mcc: int = 0
    n_dropped_fisher_se_from_p: int = 0
    # Serde defaults an omitted sidecar to gates off: MCC 0, MAC 0, and zero
    # drop counters. A new write always emits the four fields.
    min_mcc: int = 0
    min_mac: int = 0
    n_dropped_min_mcc: int = 0
    n_dropped_min_mac: int = 0
    # An omitted sidecar predates the allow-list and pooled every type,
    # including Fisher's exact and None. The string is RegressionType declaration
    # order, the same order Rust writes for that historical pool. A new
    # write emits RegressionAllowlist::DEFAULT, which excludes FisherExact and None.
    regression_types: str = (
        "LogisticRegression,FirthRegression,ScoreTest,SPA,FisherExact,"
        "LinearRegression,None"
    )
    n_dropped_regression_type: int = 0
    # Serde defaults an omitted sidecar to 0, as for the other drop counters.
    n_dropped_no_allele: int = 0
    n_allele_mismatch: int = 0
    # A replay that kept `--cohorts` ids with no partition writes up to two strings:
    # ids absent from the GWAS output, and ids with no partition for the selection
    # (or, with no axis selected, Hive directories but no leaf parquet).
    # An omitted sidecar, and a run with no warnings, leave the field out.
    warnings: tuple[str, ...] = _omitted_when_empty()
    firth_se_sources: list[dict[str, str]] | None = None
    # Rust serde defaults these to 0. A present None would serialize as JSON
    # null, which the integer schema rejects.
    n_firth_se_recomputed: int = 0
    n_firth_se_wald_fallback: int = 0
    n_firth_se_stored_wald: int = 0
    n_firth_se_dropped: int = 0
    n_heterogeneity_computed: int | None = None
    n_heterogeneity_undefined_low_k: int | None = None
    n_heterogeneity_undefined_invalid_numeric: int | None = None
    worker_active_seconds: float | None = _omitted()
    post_gwas_drain_seconds: float | None = _omitted()
    worker_recv_idle_seconds: float | None = _omitted()
    worker_send_blocked_seconds: float | None = _omitted()
    startup_to_first_results_seconds: float | None = _omitted()
    lifecycle_total_seconds: float | None = _omitted()
    # A worker failure and a discover failure that returns before a worker
    # outcome both write this. An omitted field is a sidecar from before the
    # field existed, or a successful run.
    error_message: str | None = _omitted()
    # Empty on a sidecar written before the field existed.
    per_phenotype: list[PhenotypeCohorts] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class LdReportInputs:
    genetic_data_path: str
    output_path: str
    partitioned: bool

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class LdVariantQcParameters:
    min_mac: int | None = _omitted()
    max_mac: int | None = _omitted()
    min_maf: float | None = _omitted()
    max_maf: float | None = _omitted()
    max_missing: float | None = _omitted()
    variant_list_path: str | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class LdSampleSubsetProvenance:
    path: str
    count: int | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class LdReportParameters:
    window_kb: int
    window_variants: int
    metrics: str
    dense_fast_path: str
    pack_mode: str
    r2_bound_skip: str
    inter_chrom: bool
    partition_shard_rows: int
    num_threads: int
    write_mode: str = "error-if-exists"
    window_r2: float | None = None
    window_dprime: float | None = None
    window_dprime_minor: float | None = None
    window_dprime_signed: float | None = None
    all_by_all: bool | None = None
    variant_qc: LdVariantQcParameters | None = None
    sample_subset: LdSampleSubsetProvenance | None = _omitted()
    target_chromosomes: list[str] | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class LdReportAnalysisMetadata:
    inputs: LdReportInputs
    parameters: LdReportParameters
    summary: LdReportSummary | None = _omitted()
    skipped_partitions: int | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class LdReportRunMetadata:
    analysis_type: str
    run_id: str
    created_at: str
    output_root: str
    duration_seconds: float
    tool_version: str
    git_commit_hash: str
    machine_info: MachineInfo
    tags: list[str]
    analysis_specific: LdReportAnalysisMetadata
    metadata_schema_version: int = 3
    parameter_resolution: tuple[ParameterResolutionEntry, ...] = ()
    status: str = "ok"
    description: str | None = _omitted()
    notes: str | None = _omitted()
    resource_profile: ResourceProfileSummary | None = _omitted()
    error_totals: object | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class LdPruneInputs:
    genetic_data_path: str
    output_dir: str

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class LdPruneParameters:
    r2_threshold: float
    window_kb: int
    window_variants: int
    prune_mode: str
    dense_fast_path: str
    pack_mode: str
    r2_bound_skip: str
    num_threads: int
    write_mode: str = "error-if-exists"
    variant_qc: LdVariantQcParameters | None = None
    sample_subset: LdSampleSubsetProvenance | None = _omitted()
    sample_set_files: list[LdSampleSubsetProvenance] | None = _omitted()
    target_chromosomes: list[str] | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class LdPruneAnalysisMetadata:
    inputs: LdPruneInputs
    parameters: LdPruneParameters
    sample_sets: list[LdPruneSampleSetSummary]
    skipped_partitions: int | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class LdPruneRunMetadata:
    analysis_type: str
    run_id: str
    created_at: str
    output_root: str
    duration_seconds: float
    tool_version: str
    git_commit_hash: str
    machine_info: MachineInfo
    tags: list[str]
    analysis_specific: LdPruneAnalysisMetadata
    metadata_schema_version: int = 3
    parameter_resolution: tuple[ParameterResolutionEntry, ...] = ()
    status: str = "ok"
    description: str | None = _omitted()
    notes: str | None = _omitted()
    resource_profile: ResourceProfileSummary | None = _omitted()
    error_totals: object | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class LdClumpInputs:
    genetic_data_path: str
    output_dir: str
    pvalue_source: str

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class LdClumpParameters:
    clump_p1: float
    clump_p2: float
    clump_r2: float
    clump_kb: int
    clump_mode: str
    output_layout: str
    r2_bound_skip: str
    write_mode: str = "error-if-exists"
    sample_subset: LdSampleSubsetProvenance | None = _omitted()
    sample_set_files: list[LdSampleSubsetProvenance] | None = _omitted()
    target_chromosomes: list[str] | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class LdClumpAnalysisMetadata:
    inputs: LdClumpInputs
    parameters: LdClumpParameters
    units: list[LdClumpUnitSummary]
    skipped_units: int | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class LdClumpRunMetadata:
    analysis_type: str
    run_id: str
    created_at: str
    output_root: str
    duration_seconds: float
    tool_version: str
    git_commit_hash: str
    machine_info: MachineInfo
    tags: list[str]
    analysis_specific: LdClumpAnalysisMetadata
    metadata_schema_version: int = 3
    parameter_resolution: tuple[ParameterResolutionEntry, ...] = ()
    status: str = "ok"
    description: str | None = _omitted()
    notes: str | None = _omitted()
    resource_profile: ResourceProfileSummary | None = _omitted()
    error_totals: object | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


VariantListSourceKind = Literal["file", "prune_root", "prune_partition", "inline"]
"""How a variant list was supplied: a file, an ld-prune root, one ld-prune
partition, or inline ids."""


@dataclass(frozen=True, slots=True)
class VariantListSourceProvenance:
    """One entry of a consumer's ``inputs.variant_list_sources``: the variant
    list one analysis sample set read.

    ``path`` is the value the user passed, ``"inline"`` for inline ids.
    ``id_digest`` is the lowercase 16-hex wrapping 64-bit sum of FNV-1a-64
    over each deduplicated id's UTF-8 bytes, independent of id order.
    """

    kind: VariantListSourceKind
    path: str
    resolved_file_count: int
    id_count: int
    id_digest: str
    analysis_sample_set_id: str | None = _omitted()
    partition_sample_set_id: str | None = _omitted()
    owner_run_ids: tuple[str, ...] = _omitted_when_empty()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PcaInputs:
    genetic_data_path: str
    output_path: str
    sample_list_path: str | None = _omitted()
    sample_list_count: int | None = _omitted()
    chromosomes: list[str] | None = _omitted()
    variant_list_path: str | None = _omitted()
    variant_list_count: int | None = _omitted()
    variant_list_sources: tuple[VariantListSourceProvenance, ...] = (
        _omitted_when_empty()
    )

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PcaParameters:
    k: int
    sample_set_id: str
    block_size: int
    solver: str
    oversampling: int
    missingness: str
    score_scaling: str
    loadings: bool
    max_gram_gb: float
    seed: int
    num_threads: int
    power_iterations: int | None = None
    gram_free: bool | None = None
    write_mode: str | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PcaSummary:
    n_samples: int
    n_components: int
    n_variants_used: int
    loadings_written: bool

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PcaAnalysisMetadata:
    inputs: PcaInputs
    parameters: PcaParameters
    summary: PcaSummary | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PcaRunMetadata:
    analysis_type: str
    run_id: str
    created_at: str
    output_root: str
    duration_seconds: float
    tool_version: str
    git_commit_hash: str
    machine_info: MachineInfo
    tags: list[str]
    analysis_specific: PcaAnalysisMetadata
    metadata_schema_version: int = 3
    parameter_resolution: tuple[ParameterResolutionEntry, ...] = ()
    status: str = "ok"
    description: str | None = _omitted()
    notes: str | None = _omitted()
    resource_profile: ResourceProfileSummary | None = _omitted()
    error_totals: object | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PcaProjectInputs:
    genetic_data_path: str
    loadings_path: str
    output_path: str
    reference_genetic_data_path: str | None = None
    sample_list_path: str | None = _omitted()
    sample_list_count: int | None = _omitted()
    reference_sample_list_path: str | None = _omitted()
    reference_sample_list_count: int | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PcaProjectParameters:
    sample_set_id: str
    block_size: int
    num_threads: int
    write_mode: str | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PcaProjectSummary:
    n_query_samples: int
    n_components: int
    n_variants_used: int
    n_reference_variants: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PcaProjectAnalysisMetadata:
    inputs: PcaProjectInputs
    parameters: PcaProjectParameters
    summary: PcaProjectSummary | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PcaProjectRunMetadata:
    analysis_type: str
    run_id: str
    created_at: str
    output_root: str
    duration_seconds: float
    tool_version: str
    git_commit_hash: str
    machine_info: MachineInfo
    tags: list[str]
    analysis_specific: PcaProjectAnalysisMetadata
    metadata_schema_version: int = 3
    parameter_resolution: tuple[ParameterResolutionEntry, ...] = ()
    status: str = "ok"
    description: str | None = _omitted()
    notes: str | None = _omitted()
    resource_profile: ResourceProfileSummary | None = _omitted()
    error_totals: object | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GrmInputs:
    genetic_data_path: str
    output_path: str
    sample_list_path: str | None = _omitted()
    sample_list_count: int | None = _omitted()
    chromosomes: list[str] | None = _omitted()
    variant_list_path: str | None = _omitted()
    variant_list_count: int | None = _omitted()
    variant_list_sources: tuple[VariantListSourceProvenance, ...] = (
        _omitted_when_empty()
    )

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GrmParameters:
    sample_set_id: str
    block_size: int
    compute_mode: str
    min_maf: float
    max_missing: float
    num_screen_markers: int
    screen_seed: int
    band_size: int
    grm_band_rows: int
    set_diagonal_one: bool
    output_formats: list[str]
    num_threads: int
    relatedness_cutoff: float | None = None
    grm_part: int | None = None
    grm_num_parts: int | None = None
    write_mode: str | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GrmSummary:
    kind: str
    m_markers: int
    n_samples: int | None = None
    n_entries: int | None = None
    part: int | None = None
    num_parts: int | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GrmAnalysisMetadata:
    inputs: GrmInputs
    parameters: GrmParameters
    summary: GrmSummary | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class VariantQcInputs:
    genetic_data_path: str
    output_path: str
    variant_list_file: str | None = _omitted()
    regions: list[str] | None = _omitted()
    chromosomes: list[str] | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class VariantQcSampleSetParameter:
    name: str
    all_samples: bool
    sample_file: str | None = _omitted()
    n_sample_indices: int | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class VariantQcParameters:
    num_threads: int
    hwe_enabled: bool
    batch_size: int
    include_sample_ids: bool
    include_missing_sample_ids: bool
    include_ref_sample_ids: bool
    write_mode: str
    sample_sets: list[VariantQcSampleSetParameter]

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class VariantQcSummary:
    n_variants_processed: int
    n_metric_rows: int
    n_sample_sets: int
    processing_time_ms: int
    rows_written: int
    skipped_partitions: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class VariantQcAnalysisMetadata:
    inputs: VariantQcInputs
    parameters: VariantQcParameters
    summary: VariantQcSummary | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class VariantQcRunMetadata:
    analysis_type: str
    run_id: str
    created_at: str
    output_root: str
    duration_seconds: float
    tool_version: str
    git_commit_hash: str
    machine_info: MachineInfo
    tags: list[str]
    analysis_specific: VariantQcAnalysisMetadata
    metadata_schema_version: int = 3
    parameter_resolution: tuple[ParameterResolutionEntry, ...] = ()
    status: str = "ok"
    description: str | None = _omitted()
    notes: str | None = _omitted()
    resource_profile: ResourceProfileSummary | None = _omitted()
    error_totals: object | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class SampleQcParameters:
    num_threads: int
    batch_size: int
    write_mode: str
    sample_sets: list[VariantQcSampleSetParameter]
    memory_mib: int | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class SampleQcAlleleTypeCounts:
    transition: int
    transversion: int
    insertion: int
    deletion: int
    star: int
    other: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class SampleQcSummary:
    n_variants_processed: int
    n_variants_complemented: int
    n_variants_without_alleles: int
    variants_by_allele_type: SampleQcAlleleTypeCounts
    n_sample_sets: int
    rows_written: int
    skipped_sample_sets: int
    processing_time_ms: int
    accumulator_slots: int
    accumulator_slot_bytes: int
    memory_budget_bytes: int
    memory_budget_source: str

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class SampleQcAnalysisMetadata:
    inputs: VariantQcInputs
    parameters: SampleQcParameters
    summary: SampleQcSummary | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class SampleQcRunMetadata:
    analysis_type: str
    run_id: str
    created_at: str
    output_root: str
    duration_seconds: float
    tool_version: str
    git_commit_hash: str
    machine_info: MachineInfo
    tags: list[str]
    analysis_specific: SampleQcAnalysisMetadata
    metadata_schema_version: int = 3
    parameter_resolution: tuple[ParameterResolutionEntry, ...] = ()
    status: str = "ok"
    description: str | None = _omitted()
    notes: str | None = _omitted()
    resource_profile: ResourceProfileSummary | None = _omitted()
    error_totals: object | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GwasConditionalInputs:
    genetic_data_path: str
    phenotype_data_path: str
    output_path: str
    covariate_data_path: str | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GwasConditionalRegionParameter:
    kind: str
    chromosome: str | None = None
    start_pos: int | None = None
    end_pos: int | None = None
    anchor_variant: str | None = None
    flank_bp: int | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GwasConditionalParameters:
    phenotype: str
    p_stop_threshold: float
    max_rounds: int
    emit_per_round: bool
    emit_per_round_parquet: bool
    label_ld: bool
    variants_of_interest: list[str]
    regions: list[GwasConditionalRegionParameter]
    region_label: str | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GwasConditionalRegionSummary:
    region_key: str
    n_summary_rows: int
    n_leads: int
    rounds_emitted: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GwasConditionalSummary:
    n_regions: int
    regions: list[GwasConditionalRegionSummary]

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GwasConditionalAnalysisMetadata:
    inputs: GwasConditionalInputs
    parameters: GwasConditionalParameters
    summary: GwasConditionalSummary | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GwasConditionalRunMetadata:
    analysis_type: str
    run_id: str
    created_at: str
    output_root: str
    duration_seconds: float
    tool_version: str
    git_commit_hash: str
    machine_info: MachineInfo
    tags: list[str]
    analysis_specific: GwasConditionalAnalysisMetadata
    metadata_schema_version: int = 3
    parameter_resolution: tuple[ParameterResolutionEntry, ...] = ()
    status: str = "ok"
    description: str | None = _omitted()
    notes: str | None = _omitted()
    resource_profile: ResourceProfileSummary | None = _omitted()
    error_totals: object | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GrmRunMetadata:
    analysis_type: str
    run_id: str
    created_at: str
    output_root: str
    duration_seconds: float
    tool_version: str
    git_commit_hash: str
    machine_info: MachineInfo
    tags: list[str]
    analysis_specific: GrmAnalysisMetadata
    metadata_schema_version: int = 3
    parameter_resolution: tuple[ParameterResolutionEntry, ...] = ()
    status: str = "ok"
    description: str | None = _omitted()
    notes: str | None = _omitted()
    resource_profile: ResourceProfileSummary | None = _omitted()
    error_totals: object | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class MetaRunMetadata:
    analysis_type: str
    run_id: str
    created_at: str
    output_root: str
    duration_seconds: float
    tool_version: str
    git_commit_hash: str
    machine_info: MachineInfo
    tags: list[str]
    analysis_specific: MetaAnalysisMetadata
    resource_profile: ResourceProfileSummary | None = _omitted()
    metadata_schema_version: int = 3
    parameter_resolution: tuple[ParameterResolutionEntry, ...] = ()
    status: str = "ok"
    description: str | None = _omitted()
    notes: str | None = _omitted()
    error_totals: object | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class WgrInputs:
    output_path: str
    genotype_file_path: str | None = None
    phenotype_file_path: str | None = None
    covariate_file_path: str | None = None
    variant_list_sources: tuple[VariantListSourceProvenance, ...] = (
        _omitted_when_empty()
    )

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class WgrParameters:
    cv_folds: int
    variants_per_block: int
    num_threads: int
    n_covariates: int
    write_mode: str
    covariate_list: list[str] | None = None
    gram_strategy: str | None = _omitted()
    emit_fold_assignments: bool | None = _omitted()
    allow_missing_covariates: bool | None = _omitted()
    min_case_count: int | None = _omitted()
    min_case_count_overrides: dict[str, int] | None = _omitted()
    min_control_count: int | None = _omitted()
    min_control_count_overrides: dict[str, int] | None = _omitted()
    # Complete-sample floor for a quantitative phenotype. Binary phenotypes
    # ignore it. Writers always emit it. Absent means the document predates
    # the field, which used no quantitative sample floor.
    min_qt_samples: int | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class L1ConvergenceMetadata:
    n_non_converged_cells: int
    n_step_halving_exhausted_cells: int
    total_irls_iters: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenotypeDimensions:
    n_valid_samples: int
    n_missing_samples: int
    projection_xt_shape: list[int]

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class WgrVariantQcThresholdsMetadata:
    variant_list_present: bool
    min_mac: int | None = _omitted()
    max_mac: int | None = _omitted()
    min_maf: float | None = _omitted()
    max_maf: float | None = _omitted()
    max_missing: float | None = _omitted()
    variant_list_source: str | None = _omitted()
    variant_list_variant_count: int | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class WgrVariantQcFilterStatsMetadata:
    total_input: int
    passed: int
    rejected_by_min_mac: int
    rejected_by_max_mac: int
    rejected_by_min_maf: int
    rejected_by_max_maf: int
    rejected_by_max_missing: int
    rejected_by_allowlist: int | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class WgrVariantQcMetadata:
    configured_thresholds: WgrVariantQcThresholdsMetadata
    stats: WgrVariantQcFilterStatsMetadata | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class WgrPhenotypeResult:
    phenotype_id: str
    status: str
    n_non_null_samples: int
    offsets_rel_paths: dict[str, str]
    n_cases: int | None = _omitted()
    n_controls: int | None = _omitted()
    level0_cache_rel_paths: dict[str, str] | None = _omitted()
    cpu_time_level_0_seconds: float | None = _omitted()
    cpu_time_gram_matrix_seconds: float | None = _omitted()
    cpu_time_preprocess_seconds: float | None = _omitted()
    duration_level_1_seconds: float | None = _omitted()
    error_message: str | None = _omitted()
    error_stage: str | None = _omitted()
    missingness_rate: float | None = _omitted()
    valid_per_fold: list[int] | None = _omitted()
    missing_per_fold: list[int] | None = _omitted()
    dimensions: PhenotypeDimensions | None = _omitted()
    convergence: L1ConvergenceMetadata | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class WgrSampleSetMetadata:
    sample_set_id: str
    sample_count: int
    intersected_sample_count: int
    phenotype_sample_counts: list[PhenotypeSampleCounts]
    phenotype_results: list[WgrPhenotypeResult]
    output_partition_root: str
    sample_set_source_path: str | None = _omitted()
    fold_assignments_rel_path: str | None = _omitted()
    variant_qc: WgrVariantQcMetadata | None = _omitted()
    covariate_missingness: CovariateMissingnessMetadata | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class Level0Dimensions:
    n_union_samples: int
    n_covariates: int
    n_folds: int
    n_lambdas: int
    n_blocks: int
    variants_per_block: int
    n_level0_features: int
    gram_matrix_shape: list[int]
    genotype_block_shape: list[int]
    projection_xt_shape: list[int]
    genotype_block_bytes: int
    gram_matrix_bytes: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocInputs:
    predictor_data_path: str
    response_data_path: str
    output_path: str
    covariate_data_path: str | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocGateParameters:
    """Per-term thresholds of the preflight gate a run used.

    Each term is ``None`` when it was not configured, so this reads as the list of
    statistics that could decline a pair -- which is what a consumer comparing two
    output sets needs, since the gate decides *which rows exist*.

    A configured term can be inert for a whole run: ``adjusted_p`` is unavailable
    for every pair of a covariate-free run, because there is nothing to adjust for,
    so an adjusted-only gate there declines nothing and its output is identical to
    an ungated run's. Recording what was asked for is what makes that case visible
    rather than only inferable from wall clock.
    """

    adjusted_p: float | None = _omitted()
    unadjusted_p: float | None = _omitted()
    fisher_p: float | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocParameters:
    num_threads: int
    block_size: int
    min_samples: int
    logistic_ols_fallback: bool
    write_mode: str
    sample_id_column: str
    # Whether each axis's quantitative columns were z-scored. The axes are
    # normalized independently, so a single value cannot describe a run that
    # standardized only one of them.
    #
    # Both are ``None`` when the sidecar records neither the per-axis keys nor
    # the superseded run-wide ``normalize`` flag. When only the legacy flag is
    # present, the translator resolves it onto both axes before construction (see
    # ``PhenoAssocMetadataTranslator``), which is what that flag meant. This
    # class therefore only ever holds already-resolved values and stays
    # genuinely immutable.
    normalize_predictors: bool | None = None
    normalize_responses: bool | None = None
    # The superseded run-wide flag, retained so a pre-split sidecar's value stays
    # visible rather than being silently dropped, and so a consumer can tell a
    # value synthesized from it apart from one the run recorded per axis: a
    # non-``None`` ``normalize`` alongside per-axis flags means those flags were
    # derived from it. Never written by the current engine.
    normalize: bool | None = _omitted()
    covariate_list: list[str] | None = _omitted()
    # Effective p-value reporting floor. A p-value exactly equal to this was
    # floored rather than computed; recover the true value from
    # ``test_statistic``. Optional so metadata written before the floor existed
    # still parses.
    output_min_p: float | None = None
    # Whether per-response covariate screening ran. Distinguishes "no covariate
    # was dropped" from "screening never ran", which an empty
    # ``covariate_remediations`` list alone cannot. Optional (and ``None`` rather
    # than ``False`` when absent) because a missing key keeps the field default,
    # so metadata written before screening existed still parses without claiming
    # the flag was explicitly off.
    covariate_preflight_auto_remediate: bool | None = None
    # Preflight gate in force, or ``None`` when no term was configured. A gated
    # run's result set is missing rows by design, so this is what makes the output
    # self-describing rather than silently incomplete.
    correlation_gate: PhenoAssocGateParameters | None = _omitted()
    allow_missing_covariates: bool | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocPairModelCounts:
    linear: int
    logistic: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocSampleSetMetadata:
    sample_set_id: str
    intersected_sample_count: int
    covariate_valid_sample_count: int
    n_predictors: int
    # Response columns *requested* on the response axis.
    n_responses: int
    n_covariates: int
    results_count: int
    output_partition_root: str
    pair_model_counts: PhenoAssocPairModelCounts
    # Response columns this run actually visited: ``n_responses`` less the
    # partitions ``append-skip-existing`` pruned. Equal to ``n_responses`` in
    # every other write mode. See
    # ``PhenoAssocAnalysisMetadata.n_responses_fit`` for the row-count identity
    # it anchors, and for why absent is ``None`` rather than ``n_responses``.
    n_responses_fit: int | None = None
    covariate_missingness: CovariateMissingnessMetadata | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocTiming:
    total_seconds: float
    load_seconds: float
    fit_seconds: float
    write_seconds: float

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocBlockIoProfile:
    """Per-axis block IO cost, separating overlapped load from real stall.

    ``*_load_seconds`` is measured on the prefetch helper thread, so it *overlaps*
    the fit it runs behind and must never be subtracted from ``fit_seconds``.
    ``*_stall_seconds`` is the part that did cost wall clock: the fit loop blocked
    waiting for the next block.

    ``*_columns_loaded`` exceeds the axis width when the axis is re-read once per
    outer block, which is the direct measure of block re-read cost.
    """

    predictor_load_seconds: float
    predictor_loads: int
    predictor_columns_loaded: int
    predictor_stall_seconds: float
    response_load_seconds: float
    response_loads: int
    response_columns_loaded: int
    response_stall_seconds: float

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocPairPhaseProfile:
    """The five phases of one pair fit, summed over all pairs and rayon workers.

    These are **aggregate CPU time**, not wall clock, so the sum is expected to
    exceed ``fit_seconds`` by up to the worker count.
    """

    cohort_seconds: float
    fill_seconds: float
    residualize_seconds: float
    correlation_seconds: float
    regression_seconds: float
    irls_iterations: int
    irls_step_halvings: int
    iteration_histogram: PhenoAssocIterationHistogram | None = _omitted()
    # Fisher preflight kernel time, kept out of ``regression_seconds``. Its cost is
    # not a per-table constant -- the kernel walks the hypergeometric support, so it
    # scales with the margins -- and it is paid on pairs the screen *passes* too,
    # where nothing is saved. ``fisher_seconds / fisher_support_total`` is the
    # ns-per-iteration figure that projects it to other cohort sizes. Both default
    # to ``None`` on a run recorded before the screen existed.
    fisher_seconds: float | None = None
    fisher_support_total: int | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocIterationBuckets:
    """IRLS iteration counts for one separation class.

    Bucket edges are fixed so runs stay comparable. ``iters_at_cap`` counts pairs
    that exhausted ``MAX_ITER`` rather than converging.
    """

    iters_1_5: int
    iters_6_10: int
    iters_11_20: int
    iters_21_49: int
    iters_at_cap: int
    pairs: int
    iterations: int
    # Pairs in this class the preflight gate declined. A subset of ``pairs``
    # rather than a separate class, since a declined pair still has a cross-tab
    # status. This cross-tab is what says whether the gate fires on ordinary pairs
    # (saving a real fit) or on quasi-separated ones IRLS would have abandoned
    # cheaply anyway.
    #
    # **Logistic pairs only** -- this whole histogram is bucketed by IRLS
    # iteration count. Declines on the quantitative path are in
    # ``PhenoAssocGateProfile``. Named for the mechanism rather than the statistic,
    # which is why it survived the Fisher screen it was introduced for.
    screened: int | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocIterationHistogram:
    """Iteration counts bucketed and cross-tabulated against separation status.

    The split is the actionable part: iterations spent on a ``separated`` pair are
    waste (no finite estimate exists, so the 2x2 pre-check can reject it for free),
    while iterations on an ``ordinary`` pair are the solver genuinely working and
    need a different intervention. ``unclassified`` covers logistic pairs with no
    2x2 table -- a quantitative axis, or a constant one.

    Logistic pairs only; OLS has no iteration to bucket.
    """

    ordinary: PhenoAssocIterationBuckets
    quasi_separated: PhenoAssocIterationBuckets
    separated: PhenoAssocIterationBuckets
    unclassified: PhenoAssocIterationBuckets

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocScreenProfile:
    """Covariate screening cost. Memoized per response, so ``screen_cache_hits``
    is what shows the memoization working."""

    screen_seconds: float
    screen_calls: int
    screen_cache_hits: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocFinalizeProfile:
    """The six steps behind ``PhenoAssocTiming.write_seconds``."""

    writer_join_seconds: float
    pending_compaction_seconds: float
    wait_for_compactions_seconds: float
    final_compaction_seconds: float
    coordinator_shutdown_seconds: float
    cleanup_seconds: float
    total_seconds: float

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocStagingProfile:
    """Staging write cost from both the engine and the staging repository.

    ``mean_rows_per_staged_file`` near ``1.0`` means every staged file holds a
    single row: the repository partitions a batch by ``response_id``, so a batch
    spanning many responses fans out into that many one-row parquet files, each
    written by a single background thread.
    """

    store_batch_seconds: float
    store_batch_calls: int
    store_batch_rows: int
    staged_files_written: int | None = _omitted()
    staged_rows_written: int | None = _omitted()
    mean_rows_per_staged_file: float | None = _omitted()
    finalize: PhenoAssocFinalizeProfile | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocSaturationProfile:
    """Observables for "were the workers actually busy?".

    A predictor block narrower than the pool cannot saturate it however fast the
    fits are, which separates a slow-fit problem from a starved-pool problem.
    """

    rayon_threads: int
    blocks_fit: int
    mean_predictor_block_columns: float
    min_predictor_block_columns: int
    mean_min_chunk: float

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocGateProfile:
    """Pairs the preflight gate declined, split by the model that would have run.

    The iteration histogram's ``screened`` column also counts declines, but only
    for **logistic** pairs -- it is bucketed by IRLS iteration count, and an OLS
    pair has none. Since the correlation gate covers the quantitative path (unlike
    the 2x2 screen it replaced), a linear decline would otherwise be counted
    nowhere.

    The split by kind is the actionable part: a logistic decline avoids up to
    ``MAX_ITER`` passes over the cohort, a linear one a single direct solve. Equal
    counts on the two axes are very unequal savings.
    """

    declined_logistic: int = 0
    declined_linear: int = 0

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocProfile:
    """Verbose cost attribution for one run.

    **Temporary and opt-in.** Only runs produced by a build with the
    ``pheno-assoc-profiling`` Cargo feature emit this; it is ``None`` everywhere
    else, and it is expected to be removed once the bottlenecks it was added to
    find are fixed. Do not build durable consumers on it.

    Mirrors the Rust ``PhenoAssocProfile``. See the per-section docstrings for
    what each group of numbers can and cannot attribute.
    """

    pairs_measured: int
    block_io: PhenoAssocBlockIoProfile
    pair_phases: PhenoAssocPairPhaseProfile
    screening: PhenoAssocScreenProfile
    staging: PhenoAssocStagingProfile
    saturation: PhenoAssocSaturationProfile
    # What the preflight gate declined, split by model kind. ``None`` when the
    # gate declined nothing -- which is not the same as "no gate ran"; the
    # parameters block's ``correlation_gate`` is where that lives.
    correlation_gate: PhenoAssocGateProfile | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocExceptionSummary:
    n_rows_with_exceptions: int
    work_units_with_failures: int
    exceptions_per_kind: dict[str, int] | None = _omitted()
    failures_per_kind: dict[str, int] | None = _omitted()
    # Pairs declined on purpose rather than attempted and failed (for example
    # ``preflight_screened``). Counted apart from ``work_units_with_failures`` so
    # a run that screens most of its grid does not read as a run that failed most
    # of it. ``None`` when absent, which includes every sidecar written before
    # diagnostics were recorded.
    work_units_with_diagnostics: int | None = _omitted()
    diagnostics_per_kind: dict[str, int] | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocCovariateRemediation:
    """One response whose covariate design was screened down before fitting.

    Mirrors the Rust ``PhenoAssocCovariateRemediation``. Only responses that
    actually lost a column appear, so an empty list alongside
    ``covariate_preflight_auto_remediate=True`` means every design was already
    fittable.
    """

    response_id: str
    dropped_covariates: list[str]
    # ``low_contrast``, ``rank_deficiency``, or ``separation``.
    reason: str
    # ``remediated`` if dropping the columns produced a fittable design,
    # ``unrescuable`` if it did not.
    outcome: str

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocAnalysisMetadata:
    inputs: PhenoAssocInputs
    parameters: PhenoAssocParameters
    total_results_count: int
    n_predictors: int
    # Response columns *requested* on the response axis.
    n_responses: int
    sample_set_ids: list[str]
    sample_sets: list[PhenoAssocSampleSetMetadata]
    timing: PhenoAssocTiming
    exception_summary: PhenoAssocExceptionSummary
    # Per-response covariate screening actions, sorted by ``response_id``.
    # Absent from the JSON when nothing was dropped.
    covariate_remediations: list[PhenoAssocCovariateRemediation] | None = _omitted()
    # Fitted column id -> the covariate name excluded whenever that column is the
    # pair's own predictor or response. Self-covariate exclusion is always on, so
    # this is the only run-level record of which columns had their design
    # narrowed; affected rows also carry ``error_kind="self_covariate_excluded"``.
    # Covers only columns this run actually fits, so it is not a restatement of
    # the covariate list. Absent from the JSON when nothing collided, and
    # ``None`` rather than ``{}`` when absent so metadata written before this
    # field existed still parses without claiming "checked, found nothing".
    self_covariate_exclusions: dict[str, str] | None = _omitted()
    # Pairs skipped because the predictor and the response are the same column;
    # a column regressed on itself has no model, so no row is emitted. The
    # row-count identity is
    #
    #     total_results_count == n_predictors * n_responses_fit
    #                            - n_self_pairs_skipped
    #
    # Absent from the JSON when zero, and ``None`` rather than ``0`` when absent
    # so metadata written before self-pair skipping existed still parses without
    # claiming "checked, skipped none" — the same reasoning as
    # ``covariate_preflight_auto_remediate``.
    n_self_pairs_skipped: int | None = _omitted()
    # Response columns this run actually visited: ``n_responses`` less the
    # partitions ``append-skip-existing`` pruned before any data was read. Equal
    # to ``n_responses`` in every other write mode.
    #
    # The identity above is anchored on this rather than ``n_responses`` because
    # both ``total_results_count`` and ``n_self_pairs_skipped`` range over
    # visited pairs only: on a resume, a pruned response contributes neither a
    # row nor a diagonal skip, so the requested axis over-counts the grid by
    # ``n_predictors * (n_responses - n_responses_fit)``.
    #
    # ``None`` rather than ``n_responses`` when absent: a sidecar written before
    # this field existed did not record the visited axis, and substituting the
    # requested one would restate the very falsehood the field exists to fix. A
    # consumer seeing ``None`` should treat the identity as unverifiable rather
    # than as verified.
    n_responses_fit: int | None = None
    # Verbose cost attribution. ``None`` unless the run was produced by a build
    # with the ``pheno-assoc-profiling`` Cargo feature, which is off by default.
    # Temporary; see ``PhenoAssocProfile``.
    profile: PhenoAssocProfile | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenoAssocRunMetadata:
    """Typed pheno-assoc run metadata (envelope + analysis payload).

    Mirrors the Rust ``RunMetadataEnvelope<PhenoAssocAnalysisMetadata>`` written
    under ``metadata/pheno_assoc_run__{run_id}.jsonl``. Field names match the
    envelope so :func:`from_dict` populates it directly.
    """

    analysis_type: str
    run_id: str
    created_at: str
    output_root: str
    duration_seconds: float
    tool_version: str
    git_commit_hash: str
    machine_info: MachineInfo
    analysis_specific: PhenoAssocAnalysisMetadata
    resource_profile: ResourceProfileSummary | None = _omitted()
    tags: list[str] | None = None
    metadata_schema_version: int = 3
    parameter_resolution: tuple[ParameterResolutionEntry, ...] = ()
    status: str = "ok"
    description: str | None = _omitted()
    notes: str | None = _omitted()
    error_totals: object | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class WgrAnalysisMetadata:
    global_sample_intersection: GlobalSampleIntersection
    inputs: WgrInputs
    parameters: WgrParameters
    phenotype_ids_processed: list[str]
    sample_set_ids: list[str]
    sample_sets: list[WgrSampleSetMetadata]
    dropped_covariates: list[str] | None = _omitted()
    data_loading_seconds: float | None = _omitted()
    duration_level_0_seconds: float | None = _omitted()
    duration_level_1_seconds: float | None = _omitted()
    level0_block_duration_seconds_min: float | None = _omitted()
    level0_block_duration_seconds_max: float | None = _omitted()
    level0_block_duration_seconds_avg: float | None = _omitted()
    shared_preprocess_time_seconds: float | None = _omitted()
    shared_gram_time_seconds: float | None = _omitted()
    level0_dimensions: Level0Dimensions | None = _omitted()
    error_summary: ErrorSummary | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class WgrRunMetadata:
    run_id: str
    created_at: str
    duration_seconds: float
    tool_version: str
    git_commit_hash: str
    machine_info: MachineInfo
    analysis_type: str
    output_root: str
    tags: list[str]
    analysis_specific: WgrAnalysisMetadata
    metadata_schema_version: int = 3
    parameter_resolution: tuple[ParameterResolutionEntry, ...] = ()
    status: str = "ok"
    resource_profile: ResourceProfileSummary | None = _omitted()
    description: str | None = _omitted()
    notes: str | None = _omitted()
    error_totals: object | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


# --- experimental: pairwise MR ------------------------------------------------
#
# A prototype payload. Field names mirror the Rust `PairwiseMr*` metadata types
# written under `metadata/causal_pairwise_mr__{run_id}.jsonl`, and may change
# without a deprecation cycle -- see `empiroar-experimental`'s crate docs.


@dataclass(frozen=True, slots=True)
class InstrumentAllowlistMatches:
    """How much of a supplied allowlist the run found in its GWAS tree.

    Reported because a mismatch is otherwise silent: variant ids are matched by string
    equality and empiroar does not normalize the ``chr`` prefix, so an allowlist written
    against a differently-spelled tree matches nothing while every id in it is valid.
    """

    variants_matched: int
    exposures_with_matches: int
    # Legitimate for one trait whose instruments are all absent; a whole panel means the
    # ids do not refer to this tree, and the run fails rather than reporting this.
    exposures_with_zero_matches: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class InstrumentAllowlistMetadata:
    """The supplied instrument allowlist, as the run used it.

    Compare ``matches.variants_matched`` against ``n_entries``: a large gap on a
    successful run means most of the allowlist named variants the tree does not carry at
    the discovery threshold.
    """

    n_entries: int
    n_exposures_covered: int
    matches: InstrumentAllowlistMatches

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PairwiseMrInputsMetadata:
    exposure_ids: list[str]
    outcome_ids: list[str]
    n_traits: int
    # Ordered pairs the resolved plan asked for, self pairs included. The
    # denominator the counts reconcile against, and not a product of the two axis
    # lengths for a ragged explicit-pair plan.
    n_pairs_planned: int
    output_path: str
    trait_correlation_supplied: bool
    # Whether any matrix was actually built, which is false unless a method or a
    # selector asked for LD.
    ld_consulted: bool
    # Absent, not zeroed, when the run supplied no allowlist -- so "unrestricted" cannot
    # be mistaken for "restricted and matched nothing".
    instrument_allowlist: InstrumentAllowlistMetadata | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PairwiseMrParameters:
    methods: list[str]
    pair_policy: str
    num_threads: int
    write_mode: str
    instrument_p_threshold: float
    chromosomes: list[str] | None
    output_min_p: float
    weak_instrument_f_threshold: float
    trait_correlation_floor: float | None
    # True when a floor was configured but no matrix was supplied, so the screen
    # declined nothing. Reported rather than folded into a null floor, because "I
    # asked for a floor and forgot the matrix" and "I asked for no floor" are
    # different operator mistakes with the same effect.
    trait_correlation_floor_rejected: bool
    decline_recording: str

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PairwiseMrOutputs:
    estimate_rows: int
    instrument_rows: int
    staged_files: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


# `PairwiseMrAnalysisMetadata.counts` names the native `PairwiseMrCounts`
# record imported above: the single PyO3 definition, marked experimental at
# its publication site in `empiroar.core.__init__` (the metadata-side
# dataclass duplicate was consolidated into it).


@dataclass(frozen=True, slots=True)
class PairwiseMrTiming:
    total_seconds: float
    fit_seconds: float
    write_seconds: float

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PairwiseMrAnalysisMetadata:
    inputs: PairwiseMrInputsMetadata
    parameters: PairwiseMrParameters
    outputs: PairwiseMrOutputs
    counts: PairwiseMrCounts
    timing: PairwiseMrTiming
    error_summary: ErrorSummary

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GwasFilterMissingPartition:
    """A requested Hive directory the filter skipped because it was absent.

    ``chrom`` is empty when the phenotype directory itself was absent.
    ``phenotype_id`` and ``chrom`` are empty when an explicit sample-set
    directory was absent. An omitted sample-set selection does not invent a
    sample set the input root does not contain.
    """

    sample_set_id: str
    phenotype_id: str
    chrom: str
    path: str

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GwasFilterAnalysisMetadata:
    """Payload of a `gwas_filter` sidecar. The writer stores `GwasFilterSummary` here.

    ``missing`` lists requested directories that were absent, sorted.
    ``missing_partitions`` is that count. ``partitions_scanned`` counts
    directories that were opened, not missing ones. A selection that matches
    nothing is an error and writes no success sidecar.
    """

    rows_kept: int
    files_written: int
    partitions_scanned: int
    missing: list[GwasFilterMissingPartition] = field(default_factory=list)
    missing_partitions: int = 0
    run_id: str | None = None
    mac_min: int = 20
    mcc_min: int = 10
    funnel: list[dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@experimental(emit_runtime_warning=False)
@dataclass(frozen=True, slots=True)
class GwasFilterRunMetadata:
    """Typed gwas-filter run metadata (envelope + analysis payload).

    Mirrors the Rust envelope written under
    ``metadata/gwas_filter_run__{run_id}.jsonl``. A prototype: the payload may
    change with no deprecation cycle.
    """

    analysis_type: str
    run_id: str
    created_at: str
    output_root: str
    duration_seconds: float
    tool_version: str
    git_commit_hash: str
    machine_info: MachineInfo
    analysis_specific: GwasFilterAnalysisMetadata
    resource_profile: ResourceProfileSummary | None = _omitted()
    tags: list[str] | None = None
    metadata_schema_version: int = 3
    parameter_resolution: tuple[ParameterResolutionEntry, ...] = ()
    status: str = "ok"
    description: str | None = _omitted()
    notes: str | None = _omitted()
    error_totals: object | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class SusiexAncestryReport:
    """One sample set's inputs to one region's fit.

    ``n_gwas`` is the single sample size N behind ``beta_std = z / sqrt(N)``.
    ``tau_sq`` is the fixed prior effect variance (largest squared standardized
    effect). ``n_low_case_emac`` counts present variants whose case EMAC
    (estimated case minor-allele count) is under ``low_case_emac`` (binary traits only).
    """

    sample_set_id: str
    n_gwas: int
    n_sumstat_rows: int
    n_panel: int
    n_maf_filtered: int
    n_present: int
    tau_sq: float
    sigma_sq: float | None
    n_low_case_emac: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class SusiexRegionReport:
    """One region's fit.

    Only ``status == "converged"`` writes credible sets. ``error`` is set when
    the region could not be assembled; ``n_sig`` is the final number of single
    effects (with ``mult_step``, where the schedule stopped).
    """

    region_id: str
    status: str
    error: str | None
    n_variants: int
    n_sig: int | None
    iterations: int | None
    n_credible_sets: int
    elbo: float | None
    ancestries: list[SusiexAncestryReport]

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class SusiexAnalysisMetadata:
    """Payload of a ``finemap_susiex`` sidecar.

    ``table_rows`` counts rows written per output table.
    """

    run_id: str
    gwas_output: str
    phenotype: str
    genetic_data: str
    sample_sets: list[str]
    zscore_source: str
    sample_size: str
    maf: float
    low_case_emac: float
    n_sig: int
    mult_step: bool
    level: float
    min_purity: float
    pval_thresh: float
    max_iter: int
    tol: float
    max_region_variants: int
    n_regions: int
    n_regions_converged: int
    n_credible_sets: int
    regions: list[SusiexRegionReport]
    table_rows: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@experimental(emit_runtime_warning=False)
@dataclass(frozen=True, slots=True)
class SusiexRunMetadata:
    """Typed ``experimental finemap-susiex`` run metadata (envelope + payload).

    Mirrors the Rust envelope written under
    ``metadata/finemap_susiex_run__{run_id}.jsonl``. A prototype: the payload
    may change with no deprecation cycle.
    """

    analysis_type: str
    run_id: str
    created_at: str
    output_root: str
    duration_seconds: float
    tool_version: str
    git_commit_hash: str
    machine_info: MachineInfo
    analysis_specific: SusiexAnalysisMetadata
    resource_profile: ResourceProfileSummary | None = _omitted()
    tags: list[str] | None = None
    metadata_schema_version: int = 3
    parameter_resolution: tuple[ParameterResolutionEntry, ...] = ()
    status: str = "ok"
    description: str | None = _omitted()
    notes: str | None = _omitted()
    error_totals: object | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class MulticomboInputs:
    input_path: str
    combos_path: str
    output_path: str
    manifest_path: str

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class MulticomboParameters:
    missing_policy: str
    allele_swap_remap: bool
    block_size: int
    write_mode: str
    num_threads: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class MulticomboSummary:
    """Counts over every combo of a ``multicombo`` run.

    Each skipped combo is counted under exactly one skip reason:
    ``n_skipped_absent`` (a referenced variant is not in the input) or
    ``n_skipped_multiallelic_swap`` (a variant stored only swapped at a split
    multiallelic site). Remap counts cover written combos only. A combo is
    high-null when more than 10% of its samples are null. Name lists hold at
    most the first 100 names; the counts are exact.
    """

    n_combos: int
    n_written: int
    n_skipped_absent: int
    n_skipped_multiallelic_swap: int
    n_remapped: int
    n_terms_swapped: int
    n_palindromic_swap: int
    n_conditions_dropped: int
    n_high_null: int
    skipped_absent_names: list[str]
    remapped_names: list[str]
    high_null_names: list[str]

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class MulticomboAnalysisMetadata:
    """Payload of a ``multicombo`` sidecar. ``summary`` is absent when the run
    failed before every combo was evaluated."""

    inputs: MulticomboInputs
    parameters: MulticomboParameters
    summary: MulticomboSummary | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@experimental(emit_runtime_warning=False)
@dataclass(frozen=True, slots=True)
class MulticomboRunMetadata:
    """Typed multicombo run metadata (envelope + analysis payload).

    Mirrors the Rust envelope written under
    ``metadata/multicombo_run__{run_id}.jsonl``. A prototype: the payload may
    change with no deprecation cycle.
    """

    analysis_type: str
    run_id: str
    created_at: str
    output_root: str
    duration_seconds: float
    tool_version: str
    git_commit_hash: str
    machine_info: MachineInfo
    tags: list[str]
    analysis_specific: MulticomboAnalysisMetadata
    metadata_schema_version: int = 3
    parameter_resolution: tuple[ParameterResolutionEntry, ...] = ()
    status: str = "ok"
    description: str | None = _omitted()
    notes: str | None = _omitted()
    resource_profile: ResourceProfileSummary | None = _omitted()
    error_totals: object | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@experimental(emit_runtime_warning=False)
@dataclass(frozen=True, slots=True)
class PairwiseMrRunMetadata:
    """Typed pairwise-MR run metadata (envelope + analysis payload).

    Mirrors the Rust envelope written under
    ``metadata/causal_pairwise_mr__{run_id}.jsonl``. The discriminant is
    ``causal_pairwise_mr`` -- named after the *topology*, not the crate, so it keeps
    discriminating once a multi-environment or network stage exists.
    """

    analysis_type: str
    run_id: str
    created_at: str
    output_root: str
    duration_seconds: float
    tool_version: str
    git_commit_hash: str
    machine_info: MachineInfo
    analysis_specific: PairwiseMrAnalysisMetadata
    resource_profile: ResourceProfileSummary | None = _omitted()
    tags: list[str] | None = None
    metadata_schema_version: int = 3
    parameter_resolution: tuple[ParameterResolutionEntry, ...] = ()
    status: str = "ok"
    description: str | None = _omitted()
    notes: str | None = _omitted()
    error_totals: object | None = _omitted()

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)
